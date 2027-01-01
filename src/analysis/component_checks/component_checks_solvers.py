"""Compare the classical solvers with COMSOL and a measured column, and check with them the mirror symmetry and what a model step loses.

Responsibilities:
  - Turn reference cases into solver problems
  - Tabulate solver error and wall time per case, of the flow on every training grid, of the drying per setting with its water-balance gap
  - Solve every case mirrored from left to right on every training grid and report the largest relative difference to the mirrored solution
  - Measure what a model step loses because it sees the inlet only as start value, end value and mean, from the start hours of
    training, and give full start hours apart from those between
  - Hold the measured moisture profile of one ventilated rapeseed column and solve that column with the present rapeseed record

Design principles:
  - Errors are taken on the stored grid after interpolation, so coarse solves pay for their resolution
  - Two inlets are compared from one state on the solver's own volumes, so no change of grid enters either change
  - The compared steps are a fixed even pick from the list of training transitions that keeps the share of full start hours
  - The measured column takes its material and fixed values from the resolved Generation record; nothing is fitted to the measurement
  - Wall times cover assembly, solve and interpolation, never reading a case; they are node-specific and not persisted

This module does NOT:
  - Contain any numerics of the solvers or choose a setting
"""

from __future__ import annotations

import time
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import pandas as pd
import torch
from scipy import optimize

from src import common, datasets, domain, generation
from src.analysis import classical_solvers
from src.domain.physics import domain_physics_transient_drying as physics

from . import component_checks_drying as drying
from . import component_checks_sources as sources
from . import component_checks_spectral as spectral
from . import component_checks_steady as steady

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .component_checks_sources import SteadyReference, TransientReferenceCase

MIRROR_HOURS: Final = 6.0
INLET_STRIDE: Final = 10
_FLOW_MIRROR_SIGNS: Final = np.array([1.0, -1.0, 1.0])[:, None, None]
_INLET_STEP_H: Final = 0.25
_INLET_STARTS: Final = 8
# Rapeseed test 4 of Sharma and Muir (1974, Canadian Agricultural Engineering 16(1), 41-44; ``rapeseed_column_sharma_muir_1974`` in sources.yaml):
# air and grain of Table I in K, m/s and kg/kg dry basis, hours of ventilation, and the height of the grain in m drawn in Figure 1. The paper
# states neither bulk density nor porosity nor air pressure. The grain stood inside an insulated guard ring of the same grain and air.
MEASURED_COLUMN: Final = MappingProxyType(
    {"T_in": 298.15, "rh_in": 0.55, "velocity": 2.44 / 60.0, "T_init": 296.75, "X_init": 0.171, "hours": 75.0, "height": 1.2192}
)
# The twelve measured points of its Figure 6: distance from the air inlet in cm and moisture in % dry basis, by oven drying. Read as the centres
# of the circles in the scan, bilinearly between the four corners of the axes (0 and 140 cm, 4 and 18 %; 4.2 pixels per cm, 42 per point).
# The printed ticks deviate from an even scale by up to 0.9 cm and 0.09 points, so the reading error is about 1 cm and 0.1 points.
MEASURED_MOISTURE: Final = (
    *((5.5, 5.98), (16.0, 6.28), (25.9, 6.98), (36.4, 8.84), (46.1, 12.92), (56.8, 16.96)),
    *((66.9, 17.20), (77.6, 17.32), (87.7, 17.31), (97.9, 17.29), (107.6, 17.22), (117.3, 17.25)),
)
_RAPESEED_PLAN: Final = "configs/02_datasets/transient_drying/lentil_chickpea_kidney_bean__ood_field_pea_rapeseed_sunflower_seed.yaml"
# Nodes 1 cm apart and steps of 3 h; half the distance and a twelfth of the step move the front by less than 0.1 cm.
_COLUMN_NODES: Final = 123
_COLUMN_STEP_H: Final = 3.0
_NO_WALL_LOSS: Final = 1e-9  # W/(m^2 K); the fixed values have to be positive
_COLUMN_SUPPORTS: Final = MappingProxyType({"r_surf_0": "surface rate {:.3g} 1/s", "rho_bu_dry_ref": "bulk density {:.3g} kg/m³"})


def flow_problem(reference: SteadyReference, case_index: int) -> classical_solvers.flow.FlowProblem:
    """Return the solver problem of one steady case."""
    inputs = reference.tensors(torch.float64)[0][case_index].numpy()
    return classical_solvers.flow.FlowProblem.from_inputs(dict(zip(reference.input_fields, inputs, strict=True)))


def drying_problem(case: TransientReferenceCase) -> classical_solvers.drying.DryingProblem:
    """Return the solver problem of one drying case on its stored velocity field."""
    return classical_solvers.drying.DryingProblem(
        x=case.static["x"][0],
        y=case.static["y"][:, 0],
        static={name: case.static[name] for name in ("u", "v", "p", "eps_bed", "rho_bu_dry")},
        scalars=case.scalars,
        T_amb=case.T_amb,
        schedule=case.inlet_schedule,
        fixed=physics.drying_fixed_values(case.constants),
        initial=np.stack([case.states[name][0] for name in ("T", "phi", "w_surf", "w_int")]).astype(np.float64),
    )


def _relative(value: np.ndarray, reference: np.ndarray) -> float:
    """Return the relative L2 difference of two fields."""
    return float(steady.relative_to(np.linalg.norm(value - reference), np.linalg.norm(reference)))


def flow_solver_errors(reference: SteadyReference) -> pd.DataFrame:
    """
    Solve every steady case on every training grid and mirrored.

    Returns
    -------
    pandas.DataFrame
        Rows with ``case``, ``stride``, ``seconds``, the relative L2 errors ``p`` and ``velocity`` (the vector) against COMSOL, and
        ``mirror``, the larger of the same two differences between the solution of the mirrored case and the mirrored solution.

    """
    rows: list[dict[str, object]] = []
    for index, case_id in enumerate(reference.case_ids):
        problem, target = flow_problem(reference, index), reference.outputs[index].numpy().astype(np.float64)
        for stride in sources.TRAINING_GRIDS:
            began = time.perf_counter()
            solution = classical_solvers.flow.solve_flow(problem, stride=stride)
            seconds = time.perf_counter() - began
            mirrored = classical_solvers.flow.solve_flow(problem.mirrored(), stride=stride)[..., ::-1] * _FLOW_MIRROR_SIGNS
            errors = {"p": _relative(solution[0], target[0]), "velocity": _relative(solution[1:], target[1:])}
            mirror = max(_relative(mirrored[0], solution[0]), _relative(mirrored[1:], solution[1:]))
            rows.append({"case": case_id, "stride": stride, "seconds": seconds, **errors, "mirror": mirror})
    return pd.DataFrame(rows)


def drying_solver_errors(case: TransientReferenceCase) -> pd.DataFrame:
    """
    Solve one drying case per setting.

    Returns
    -------
    pandas.DataFrame
        Rows with ``case``, the setting, ``seconds``, the RMSE of every state in physical units over all nodes and whole hours after
        the start, and ``balance_gap``.

    """
    problem = drying_problem(case)
    hourly = spectral.model_step_stride(case, 1.0)
    end_h = float((case.time_hours.size - 1) // hourly)
    target = np.stack([states[::hourly] for states in case.states.values()], axis=1)[1:].astype(np.float64)
    rows: list[dict[str, object]] = []
    for options in classical_solvers.drying.SETTINGS.values():
        began = time.perf_counter()
        solution = classical_solvers.drying.solve_drying(problem, end_h=end_h, **options)
        seconds = time.perf_counter() - began
        rmse = dict(zip(case.states, np.sqrt(np.square(solution.states[1:] - target).mean(axis=(0, 2, 3))).tolist(), strict=True))
        rows.append({"case": case.case_id, **options, "seconds": seconds, **rmse, "balance_gap": solution.balance_gap})
    return pd.DataFrame(rows)


def drying_mirror_differences(case: TransientReferenceCase) -> pd.DataFrame:
    """
    Solve the first hours of one drying case and of its mirror image on every training grid.

    Returns
    -------
    pandas.DataFrame
        Rows with ``case``, ``stride`` and ``mirror``, the largest L2 difference of a state between the solution of the mirrored case and the
        mirrored solution over the first :data:`MIRROR_HOURS` in steps of 1 h, :func:`component_checks_steady.relative_to` the state's
        variation. The solver returns float32, so a mirror difference below that resolution reads zero.

    """
    problem, end_h = drying_problem(case), min(MIRROR_HOURS, float(np.floor(case.time_hours[-1])))
    rows: list[dict[str, object]] = []
    for stride in sources.TRAINING_GRIDS:
        solutions = [classical_solvers.drying.solve_drying(item, end_h=end_h, stride=stride) for item in (problem, problem.mirrored())]
        straight, mirrored = (solution.states.astype(np.float64) for solution in solutions)
        parts = (mirrored[..., ::-1] - straight, straight - straight.mean(axis=(0, 2, 3), keepdims=True))
        difference, variation = (np.sqrt(np.square(part).sum(axis=(0, 2, 3))) for part in parts)
        rows.append({"case": case.case_id, "stride": stride, "mirror": float(steady.relative_to(difference, variation).max())})
    return pd.DataFrame(rows)


def _ramp_rows(schedule: domain.time_axis.PiecewiseLinearSchedule) -> np.ndarray:
    """Return the times of the start ramp, the evenly spaced first nodes before the first wider interval; the start alone without a ramp."""
    gaps = np.diff(schedule.times_h)
    wider = np.flatnonzero(gaps > gaps[0] + domain.time_axis.TIME_TOLERANCE_H)
    return schedule.times_h[: wider[0] + 1 if wider.size else 1]


def _step_inlet(
    schedule: domain.time_axis.PiecewiseLinearSchedule, start_h: float, step_h: float, *, pressure: float
) -> domain.time_axis.PiecewiseLinearSchedule | None:
    """
    Return the inlet of one model step rebuilt from its start value, end value and exact mean, with the time counted from its start.

    A first step without a knot after the start ramp has a known shape, as Generation builds it: on the ramp T and the relative humidity
    are linear and omega follows from them, after it T and omega are linear, and the mean gives the air at the end of the ramp. A later
    step that starts on a knot of the plan and holds one more has one unknown, which the mean gives, so it is exact. Every other step
    leaves knots open and is the parabola with the three numbers, whose mean is that of its nodes. None where Generation could not draw
    the rebuilt air: T and omega are positive and the relative humidity lies inside (0, 1), at the nodes and between them.
    """
    first, last = schedule.at(np.array([start_h, start_h + step_h]))
    mean, ramp_h, air = schedule.mean(start_h, start_h + step_h), _ramp_rows(schedule), generation.cases.schedule
    tolerance, offsets = domain.time_axis.TIME_TOLERANCE_H, schedule.times_h - start_h
    knots = offsets[(offsets > tolerance) & (offsets < step_h - tolerance)]
    if start_h == 0.0 and knots.size and np.isclose(knots[-1], ramp_h[-1], rtol=0.0, atol=tolerance):
        part, node = ramp_h / ramp_h[-1], 2.0 * mean[0] - (ramp_h[-1] * first[0] + (step_h - ramp_h[-1]) * last[0]) / step_h
        T = np.interp(part, [0.0, 1.0], [first[0], node])
        begun = float(air.humidity_ratio_to_relative_humidity(first[1], first[0], pressure=pressure))

        def rebuilt(humidity: float) -> domain.time_axis.PiecewiseLinearSchedule:
            """Return the inlet whose ramp ends at one relative humidity."""
            omega = air.relative_humidity_to_humidity_ratio(np.interp(part, [0.0, 1.0], [begun, humidity]), T, pressure=pressure)
            return domain.time_axis.PiecewiseLinearSchedule(np.append(ramp_h, step_h), np.vstack([np.stack([T, omega], axis=1), last]))

        def excess(humidity: float) -> float:
            """Return how far the mean omega of that inlet lies above the given one; it grows with the humidity."""
            return float(rebuilt(humidity).mean(0.0, step_h)[1] - mean[1])

        inlet = rebuilt(cast("float", optimize.brentq(excess, 0.0, 1.0)))
    elif (
        knots.size == 1
        # The network knows where the knot of such a step lies; from a start between two knots it does not.
        and np.isclose(schedule.times_h, start_h, rtol=0.0, atol=tolerance).any()
    ):
        knot = knots[0]
        node = 2.0 * mean - (knot * first + (step_h - knot) * last) / step_h
        inlet = domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, knot, step_h]), np.stack([first, node, last]))
    else:
        part = np.linspace(0.0, 1.0, 129)
        bow = part * (1.0 - part)
        values = first + np.outer(part, last - first) + np.outer(bow / np.trapezoid(bow, part), mean - 0.5 * (first + last))
        inlet = domain.time_axis.PiecewiseLinearSchedule(step_h * part, values)
    rows = inlet.at(inlet.times_h)
    # Positive rows have a positive relative humidity, whose upper bound has to hold between them as well.
    drawable = (rows > 0.0).all() and air.derived_relative_humidity_extrema(*rows.T, pressure=pressure)[1] < 1.0
    return inlet if drawable else None


def step_inlet_losses(case: TransientReferenceCase) -> pd.DataFrame:
    """
    Advance the solver's own states over single model steps with the full inlet and with the one :func:`_step_inlet` rebuilds.

    Returns
    -------
    pandas.DataFrame
        Rows with ``case``, ``step_h`` of :data:`component_checks_drying.MODEL_STEPS_H`, ``start_h``, whether that is a ``full_hour``,
        ``rebuilt``, whether the step has a physical rebuilt inlet, and ``loss``, the RMS difference at the end of the step
        :func:`component_checks_steady.relative_to` the RMS change over it, both over the solver's volumes, for the worst state (NaN without a
        rebuilt inlet). At most :data:`_INLET_STARTS` starts per step are evenly spaced over the
        :func:`component_checks_drying.training_transitions` in the order of the part of the hour, then of time.

    """
    problem, schedule, clock = drying_problem(case), case.inlet_schedule, domain.time_axis
    solver = classical_solvers.drying.VolumeSolver(problem, stride=INLET_STRIDE)
    hourly = clock.step_stride(1.0, case.stored_interval_h)
    # About a quarter of an hour per solver step, a whole number of them per stored interval, so that the solver passes every start.
    parts = max(round(case.stored_interval_h / _INLET_STEP_H), 1)

    def advance(begin: np.ndarray, inlet: domain.time_axis.PiecewiseLinearSchedule, end_h: float) -> list[np.ndarray]:
        """Return the states after every solver step from ``begin``; a new solver, so that no factorization of another run enters."""
        fresh = classical_solvers.drying.VolumeSolver(replace(problem, schedule=inlet), stride=INLET_STRIDE)
        return [state for state, _flows in fresh.run(begin, end_h=end_h, step_h=case.stored_interval_h / parts)]

    states = [solver.start(), *advance(solver.start(), schedule, float(case.time_hours[-1]))]
    rows: list[dict[str, object]] = []
    for step_h in drying.MODEL_STEPS_H:
        starts = drying.training_transitions(case, step_h)[:, 0]
        # With states closer than an hour, even picks in the order of time alone can take full hours only.
        starts = starts[np.argsort(starts % hourly, kind="stable")]
        for start in starts[np.linspace(0, starts.size - 1, min(_INLET_STARTS, starts.size)).round().astype(int)]:
            start_h, begin = float(case.time_hours[start]), states[start * parts]
            inlet = _step_inlet(schedule, start_h, step_h, pressure=case.constants["p_ref"])
            step = {"case": case.case_id, "step_h": step_h, "start_h": start_h, "full_hour": bool(start % hourly == 0)}
            rows.append({**step, "rebuilt": inlet is not None, "loss": np.nan})
            if inlet is None:
                continue
            inlets = (clock.PiecewiseLinearSchedule(schedule.times_h - start_h, schedule.values), inlet)
            full, rebuilt = (solver.nodal(advance(begin, given, step_h)[-1]) for given in inlets)
            missed, change = (np.sqrt(np.square(gap) @ solver.volume) for gap in (rebuilt - full, full - solver.nodal(begin)))
            rows[-1]["loss"] = float(steady.relative_to(missed, change).max())
    return pd.DataFrame(rows)


def inlet_loss_overview(losses: pd.DataFrame) -> pd.DataFrame:
    """Return median, 90 % quantile and number of the measured :func:`step_inlet_losses` per model step, for full and other start hours."""
    start = losses["full_hour"].map({True: "full hour", False: "other"}).rename("start")
    groups = losses["loss"].groupby([losses["step_h"], start])
    return pd.DataFrame({"median": groups.median(), "90 %": groups.quantile(0.9), "steps": groups.count()})


def left_out_steps(losses: pd.DataFrame) -> str:
    """Return how many steps of :func:`step_inlet_losses` have no measurement and why, empty where every step has one."""
    unphysical = int((~losses["rebuilt"]).sum())
    return f"{unphysical} of {len(losses)} steps left out, as no physical inlet of the assumed shape has their three numbers" if unphysical else ""


def _rapeseed_science() -> Mapping[str, Any]:
    """Return the resolved scientific values of one rapeseed case of the Dataset plan that holds this material."""
    path = common.paths.get_project_root() / _RAPESEED_PLAN
    authored = datasets.dataset_plan.authored_campaign(datasets.dataset_plan.load_dataset_plan(path))
    authored["materials"], authored["sampling"]["designs"] = ["rapeseed"], {"rapeseed": {"test": 1}}
    (batch,) = generation.cases.config.load_campaign_config(path, authored_value=authored).batches
    return batch.scientific_values


def _column_moisture(science: Mapping[str, Any], depth: np.ndarray, **changes: float) -> np.ndarray:
    """Return the moisture in % dry basis at the nodes ``depth`` in m of :data:`MEASURED_COLUMN`, from the nominal record with ``changes``."""
    column, material = MEASURED_COLUMN, science["material"]
    names = ("r_surf_0", "r_int_surf", "f_surf", "E_a", "k_gr", "cp_gr_dry", "rho_bu_dry_ref", "eps_bed_ref")
    scalars = {name: float(material["parameter_registry"][name]["nominal"]) for name in names} | changes
    density, porosity = scalars.pop("rho_bu_dry_ref"), scalars.pop("eps_bed_ref")
    oswin = material["atomic_records"]["oswin"]["components"]
    scalars |= {"A_osw": oswin["A_osw_ref"], "B_osw": oswin["B_osw_ref"], "C_osw": oswin["C_osw"]}
    fixed = physics.drying_fixed_values({**science["scientific_fixed_values"], "U_wall": _NO_WALL_LOSS})
    omega = generation.cases.schedule.relative_humidity_to_humidity_ratio(np.array(column["rh_in"]), np.array(column["T_in"]), pressure=fixed.p_ref)
    phi = domain.moisture.oswin_equilibrium_relative_humidity(
        np.array([column["X_init"]]), column["T_init"], a_osw=scalars["A_osw"], b_osw=scalars["B_osw"], c_osw=scalars["C_osw"]
    )
    x = np.linspace(0.0, 0.1, 3)  # nothing varies across the column, so its width does not matter
    ones, water = np.ones((depth.size, x.size)), density * column["X_init"]
    problem = classical_solvers.drying.DryingProblem(
        x=x,
        y=depth,
        static={"u": 0.0 * ones, "v": column["velocity"] * ones, "p": 0.0 * ones, "eps_bed": porosity * ones, "rho_bu_dry": density * ones},
        scalars=scalars,
        T_amb=column["T_init"],
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, column["hours"]]), np.array([[column["T_in"], float(omega)]] * 2)),
        fixed=fixed,
        initial=np.stack([value * ones for value in (column["T_init"], float(phi[0]), water, water)]),
    )
    solution = classical_solvers.drying.solve_drying(problem, end_h=column["hours"], step_h=_COLUMN_STEP_H, output_h=column["hours"])
    _, _, surface, internal = solution.states[-1][..., 1]
    return 100.0 * domain.moisture.granular_water_content(surface, internal, scalars["f_surf"]) / density


def measured_column() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Solve the measured rapeseed column with the present rapeseed record, and with either end of its rate and bulk density support.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        The moisture in % dry basis by ``depth_cm``, one column per solution, ``nominal`` first; and a row for the measurement and for
        every solution with ``bottom``, the moisture at the lowest measured point, ``front_cm``, the depth at which the moisture is
        midway between the start and the lowest measured value, and ``rms_difference`` over the twelve points in percentage points.

    """
    science, depth = _rapeseed_science(), np.linspace(0.0, MEASURED_COLUMN["height"], _COLUMN_NODES)
    changes: dict[str, dict[str, float]] = {"nominal": {}}
    for name, label in _COLUMN_SUPPORTS.items():
        ends = (float(science["material"]["parameter_registry"][name][end]) for end in ("lower", "upper"))
        changes |= {label.format(value): {name: value} for value in ends}
    solved = {label: _column_moisture(science, depth, **change) for label, change in changes.items()}
    points, measured = np.array(MEASURED_MOISTURE).T
    middle = 0.5 * (100.0 * MEASURED_COLUMN["X_init"] + measured.min())
    rows = {"measured": (measured[0], np.interp(middle, np.maximum.accumulate(measured), points), np.nan)}
    for label, moisture in solved.items():
        there = np.interp(points, 100.0 * depth, moisture)
        front = np.interp(middle, np.maximum.accumulate(moisture), 100.0 * depth)
        rows[label] = (there[0], front, np.sqrt(np.square(there - measured).mean()))
    profiles = pd.DataFrame(solved, index=pd.Index(100.0 * depth, name="depth_cm"))
    return profiles, pd.DataFrame.from_dict(rows, orient="index", columns=["bottom", "front_cm", "rms_difference"])
