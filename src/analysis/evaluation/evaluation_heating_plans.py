"""Plan the heating of drying loads anew while they dry, with the networks and with the project's solver, and judge the plans on COMSOL.

Responsibilities:
  - Draw the deadline of every load and, at every decision, the drafts that both methods get
  - Choose the cheapest admissible plan at every decision, full heating without one, and drive the bed on with the true weather up to the next
  - Find with the project's solver which loads are feasible and which simple rule is the best fixed plan per deadline
  - Keep plans and courses, write the driven plans as one replay configuration and turn COMSOL's results into the verdict

Design principles:
  - A decision knows the weather up to its hour alone; the weather it assumes also gives the temperature outside the side walls
  - Each method goes on from its own state on its own airflow; COMSOL's airflow and later states enter only the verdict
  - Feasible loads and fixed rules come from the project's solver, never from a network, and are stored as products of the Dataset
  - One comparison of energies serves the check with the project's solver and the verdict on COMSOL
  - The project's solver is a reference that chooses among the same drafts, not the best possible; loads of unseen materials get no outcome

This module does NOT:
  - Contain numerics of a network, a solver, the energy or the weather
  - Run COMSOL or start a job
"""

from __future__ import annotations

import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import torch
import yaml

from src import common, datasets, domain, experiments, generation, learning
from src.analysis import classical_solvers
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.artifacts.analysis_artifact_plan import SOURCE_SELECTOR_KEYS
from src.analysis.artifacts.analysis_artifact_transient import admit_airflow_cases
from src.datasets.packages import dataset_packages_generated_batch as generated_batch
from src.domain.physics import domain_physics_transient_drying as physics
from src.generation import generation_replay as replay
from src.generation.cases import generation_cases_schedule as schedule_service
from src.generation.cases import generation_cases_seeding as seeding
from src.generation.runtime import generation_runtime_node as runtime_node

from .evaluation_heating_methods import (
    HORIZON_H,
    HOURS,
    KEPT_STRIDE,
    CourseState,
    Forecast,
    Heating,
    HeatingCase,
    NetworkMethod,
    SolverMethod,
    Weather,
    meets_limits,
    solver_processes,
    with_airflow,
)
from .evaluation_score_runs import RoleCases, _dataset_product, code_identity, evaluated_role, role_identity, solver_airflow
from .evaluation_transient_artifact import STATIC_ORDER

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_FLOW: Final = "steady_flow"
_DRYING: Final = "transient_drying"
_SOURCE_ROOT: Final = Path(__file__).parents[2]
# Planning, the inlet tables and the draw of the plans, beside the code that a score binds.
_CODE: Final = (
    "analysis/evaluation/evaluation_heating_methods.py",
    "analysis/evaluation/evaluation_heating_plans.py",
    "domain/domain_heating_plan.py",
    "generation/cases/generation_cases_schedule.py",
    "generation/generation_replay.py",
)
_SEED: Final = 196
DEADLINES_H: Final = (96.0, 120.0, 144.0, 168.0)
SHORTEST_DEADLINE_H: Final = 72.0
UNSEEN: Final = "material_ood"  # the role whose materials no network has trained on
CHOOSING: Final = "confirmation"  # the half of the validation cases that chose no checkpoint, trial or full training
CASES: Final = {  # per material, None being all
    CHOOSING: None,
    "id_test": {"lentil": 20, "chickpea": 20, "kidney_bean": 20},
    UNSEEN: {"field_pea": 20, "rapeseed": 20, "sunflower_seed": 20},
}
RESERVE: Final = 0.1  # of a method without a named one
FEASIBILITY_DRAFTS: Final = 1000  # the drafts of hour 0 that decide whether a load is feasible, whatever number a method takes
_CASES_PER_VIOLATION: Final = 16  # one violated load is tolerated for so many feasible ones
_CLEAR: Final = 2.0  # standard errors between a clear mean and 0
_SHOWN_DRAFTS: Final = 20
METHODS: Final = ("network", "solver")
ROLES: Final = (*METHODS, "constant_10K", "fixed")
COMPARISONS: Final = (
    ("network", "fixed"),
    ("network", "constant_10K"),
    ("solver", "fixed"),
    ("solver", "constant_10K"),
    ("network", "solver"),
)


@dataclass(frozen=True, slots=True)
class Rule:
    """Heat by ``rise_K`` while the relative humidity of the outside air lies above ``humidity_above``; a rise of 0 never heats."""

    rise_K: float  # noqa: N815 -- the key of the plan file
    humidity_above: float

    def rises(self, case: HeatingCase) -> np.ndarray:
        """Return the hourly rise under the true weather of a case."""
        return domain.heating_plan.rule_rise(case.inlet.outside_temperature, case.inlet.humidity_ratio, **asdict(self), pressure=case.inlet.pressure)


_HUMIDITIES: Final = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# By ascending rise, so the first of several equal rules is the one with the smallest rise.
RULES: Final = (Rule(0.0, 0.0), *(Rule(float(rise), humidity) for rise in range(2, 15, 2) for humidity in _HUMIDITIES))
CONSTANT: Final = RULES.index(Rule(10.0, 0.0))


@dataclass(frozen=True, slots=True)
class Settings:
    """
    How the methods plan: hours between two decisions, drafts per decision, time reserve per method and weather knowledge.

    The drying network takes steps of ``step_h`` and predicts on every ``stride``-th node, the flow network on every ``flow_stride``-th;
    ``None`` is the grid of the training.
    """

    interval_h: int
    drafts: int
    reserve: Mapping[str, float]
    weather: str  # "so_far" or "known"
    step_h: float
    stride: int | None = None
    flow_stride: int | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Decision:
    """
    One decision: the assumed weather, the candidates with the running plan last and their forecasts, and the chosen plan with its own.

    ``order`` holds the admissible candidates, the chosen one first; it is empty where full heating was chosen.
    """

    hour: int
    weather: Weather
    rises: np.ndarray
    forecasts: list[Forecast]
    order: list[int]
    rise: np.ndarray
    chosen: Forecast

    @property
    def drafts(self) -> int:
        """Return the number of new drafts, which is also the position of the running plan from the second decision on."""
        return len(self.forecasts) - (self.hour > 0)

    def record(self, deadline_h: float) -> dict[str, Any]:
        """Return the decision for the plan file."""
        return {
            "hour": self.hour,
            "kept": self.order[:1] == [self.drafts],
            "end_h": self.chosen.end_h,
            "energy_kwh": self.chosen.energy_kwh,
            "mould_share": self.chosen.mould_share,
            "meets_limits": meets_limits(self.chosen.end_h, self.chosen.mould_share, deadline_h),
        }


def draw_deadlines(materials: Mapping[str, str], role: str) -> dict[str, float]:
    """Return one deadline per case from fixed seeds, within a material each of :data:`DEADLINES_H` equally often as far as its number allows."""
    deadlines: dict[str, float] = {}
    for material in dict.fromkeys(materials.values()):
        own = [case_id for case_id, other in materials.items() if other == material]
        random = np.random.default_rng(seeding.derive_seed(_SEED, "heating_deadlines", role, material))
        deadlines |= zip(own, random.permutation(np.resize(DEADLINES_H, len(own))).tolist(), strict=True)
    return deadlines


def draw_plans(case: HeatingCase, hour: int, count: int) -> np.ndarray:
    """Return ``count`` new heater plans ``[plan, hour]`` in K for the decision at ``hour``, the same for every method and settings."""
    random = np.random.default_rng(seeding.derive_seed(_SEED, "heating_drafts", case.case_id, str(hour)))
    options: dict[str, Any] = {"interval_h": 1.0, "size": HOURS.size}
    # A thousandth of a kelvin keeps the plan and replay files short.
    return np.stack([schedule_service.draw_heater_rise(case.inlet.parameter_registry, random, **options) for _ in range(count)]).round(3)


def rank(forecasts: Sequence[Forecast], *, running: bool) -> list[int]:
    """Return the positions of the admissible candidates by energy; with ``running`` the last candidate is the running plan, which wins a tie."""
    last = len(forecasts) - 1
    admissible = [position for position, own in enumerate(forecasts) if own.admissible]
    return sorted(admissible, key=lambda position: (forecasts[position].energy_kwh, not (running and position == last)))


def full_heating(case: HeatingCase) -> np.ndarray:
    """Return the largest mean rise of the plans in the data at every hour; the inlet table caps it like any other plan."""
    return np.full(HOURS.size, float(case.inlet.parameter_registry["heater.rise_mean"]["upper"]))


def plan_load(
    method: NetworkMethod | SolverMethod, case: HeatingCase, deadline_h: float, settings: Settings
) -> tuple[np.ndarray, list[Decision], CourseState]:
    """
    Plan and drive one load with one method and return the driven rise per hour, the decisions and the end of the driven bed.

    A plan is admissible by the method's own forecast with its reserve. Without an admissible candidate the bed gets full heating up to the
    next decision, and to the horizon once the method has lost its own course, which leaves it no forecast. After the end of the bed the
    running plan goes on, because the real bed may dry later than the predicted one.
    """
    truth, full = case.truth, full_heating(case)

    def known_at(hour: int) -> Weather:
        air = truth.temperature, truth.humidity_ratio
        if settings.weather == "so_far":
            air = domain.heating_plan.assumed_weather(*air, hour, start_hour=case.inlet.start_hour, pressure=case.inlet.pressure)
        return Weather(*air, float(air[0].mean()))

    state, decisions, hour, weather = method.beds[case.case_id].start, [], 0, known_at(0)
    rise = full
    while True:
        rises = draw_plans(case, hour, settings.drafts)
        if hour:
            rises = np.concatenate((rises, rise[None]))
            rises[:, : hour + 1] = rise[: hour + 1]  # what is driven stays
        latest_h = deadline_h - settings.reserve[method.name] * max(deadline_h - hour, 0.0)
        forecasts = method.foresee(case.case_id, state, weather, rises, latest_h=latest_h)
        if order := rank(forecasts, running=hour > 0):
            rise, chosen = rises[order[0]], forecasts[order[0]]
        else:
            rise = np.where(hour < HOURS, full, rise)
            (chosen,) = method.foresee(case.case_id, state, weather, rise[None], latest_h=latest_h)
        decisions.append(Decision(hour, weather, rises, forecasts, order, rise, chosen))
        hour = min(hour + settings.interval_h, HORIZON_H)
        weather = known_at(hour)  # it holds the true air of every hour that is driven now
        state = method.drive(case.case_id, state, weather, rise, stop_h=hour)
        if state.lost:
            return np.where(hour < HOURS, full, rise), decisions, state
        if math.isfinite(state.end_h) or hour == HORIZON_H:
            return rise, decisions, state


def _run_record(state: CourseState, heating: Heating, truth: Weather, rise: np.ndarray) -> dict[str, float]:
    """Return time, energy and mould share of a driven bed; a bed that is not dry has the time infinity and the energy up to the horizon."""
    energy = heating.energy(truth, heating.under(truth, rise))
    return {"time_h": state.end_h, "energy_kwh": float(energy(min(state.end_h, HORIZON_H))), "mould_share": state.mould_share}


# --- products of the Dataset ---------------------------------------------------


def _solve_known_weather(solver: SolverMethod, case: HeatingCase) -> dict[str, Any]:
    """Return time, energy and mould share of every rule under the true weather and the earliest end of any rule or draft within the mould limit."""
    forecasts = solver.full_forecasts(case.case_id, case.truth, np.stack([rule.rises(case) for rule in RULES]))
    earliest = min((forecast.end_h for forecast in forecasts if forecast.admissible), default=math.inf)
    earliest = solver.earliest_end(case.case_id, case.truth, draw_plans(case, 0, FEASIBILITY_DRAFTS), latest_h=earliest)
    return {"rules": [[own.end_h, own.energy_kwh, own.mould_share] for own in forecasts], "earliest_h": earliest}


def choose_rule(cases: Sequence[Mapping[str, Any]], deadline_h: float) -> dict[str, Any]:
    """
    Return the best fixed rule for one deadline with the number of feasible cases and of those whose limits it breaks.

    Among the rules that break a limit in at most one of :data:`_CASES_PER_VIOLATION` feasible cases it is the one with the least mean energy
    over that of the constant plan, whose energy a broken limit costs; without such a rule the one that breaks the fewest. Without a
    feasible case it is the constant plan.
    """
    feasible = [case["rules"] for case in cases if case["earliest_h"] <= deadline_h]

    def merit(index: int) -> tuple[bool, float, int]:
        kept = [meets_limits(time, share, deadline_h) for time, _energy, share in (runs[index] for runs in feasible)]
        cost = sum(runs[index][1] / runs[CONSTANT][1] if ok else 1.0 for runs, ok in zip(feasible, kept, strict=True))
        violated = kept.count(False)
        within = violated <= len(feasible) // _CASES_PER_VIOLATION
        return not within, cost if within else violated, violated

    best = min(range(len(RULES)), key=merit) if feasible else CONSTANT
    return {**asdict(RULES[best]), "violated": merit(best)[2], "feasible": len(feasible)}


# --- comparison --------------------------------------------------------------


def compare_loads(loads: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """
    Compare the runs of the feasible loads, each load with its material, deadline and one run per method.

    A run that breaks its deadline or the mould limit costs what the constant plan costs. A saving is the mean over loads of one minus the
    ratio of the energies, with its standard error, the range ``low`` to ``high`` of :data:`_CLEAR` of them around it, all three NaN for a
    single load, and the number of loads, over all and per deadline. ``share_of_solver`` is the energy that the networks save against the
    fixed rule over that of the solver with the same drafts, both summed over the loads; ``None`` where one is missing or the solver saves none.
    """
    feasible = [load for load in loads if load["feasible"]]
    roles = [role for role in ROLES if role in loads[0]["methods"]]
    kept, cost = [], []
    for load in feasible:
        runs = load["methods"]
        kept.append({role: meets_limits(runs[role]["time_h"], runs[role]["mould_share"], load["deadline_h"]) for role in roles})
        cost.append({role: runs[role if kept[-1][role] else "constant_10K"]["energy_kwh"] for role in roles})
    groups = {"all": list(range(len(feasible)))}
    for deadline in sorted({load["deadline_h"] for load in feasible}):
        groups[f"{deadline:g}"] = [index for index, load in enumerate(feasible) if load["deadline_h"] == deadline]

    def saving(role: str, other: str, rows: Sequence[int]) -> dict[str, Any]:
        saved = np.array([1.0 - cost[row][role] / cost[row][other] for row in rows])
        mean, error = float(saved.mean()), float(saved.std(ddof=1) / math.sqrt(saved.size)) if saved.size > 1 else math.nan
        return {"mean": mean, "standard_error": error, "low": mean - _CLEAR * error, "high": mean + _CLEAR * error, "loads": saved.size}

    pairs = [(role, other) for role, other in COMPARISONS if feasible and role in roles and other in roles]
    summed = {role: sum(own["fixed"] - own[role] for own in cost) for role in METHODS if role in roles}
    return {
        "savings": {f"{role}_against_{other}": {name: saving(role, other, rows) for name, rows in groups.items()} for role, other in pairs},
        "share_of_solver": summed["network"] / summed["solver"] if len(summed) == len(METHODS) and summed["solver"] > 0.0 else None,
        "violated": {role: sum(not own[role] for own in kept) for role in roles},
        "feasible": len(feasible),
    }


def reach_verdict(loads: Sequence[Mapping[str, Any]], role: str) -> dict[str, Any]:
    """
    Return :func:`compare_loads` with the outcome for the networks, or raise ``ValueError`` without a feasible load or without their plans.

    ``outcome`` is ``too many violations`` when they break a limit in more than one of :data:`_CASES_PER_VIOLATION` feasible loads, else
    ``saves`` when their mean saving against the fixed rule lies more than :data:`_CLEAR` standard errors above 0, else ``unclear``. The
    loads of :data:`UNSEEN` materials are described without an outcome.
    """
    compared = compare_loads(loads)
    if "network_against_fixed" not in compared["savings"]:
        message = f"A verdict needs plans of the networks for a feasible load, got {compared['feasible']} feasible loads."
        raise ValueError(message)
    if role == UNSEEN:
        return compared
    outcome = "saves" if compared["savings"]["network_against_fixed"]["all"]["low"] > 0.0 else "unclear"
    if compared["violated"]["network"] > compared["feasible"] // _CASES_PER_VIOLATION:
        outcome = "too many violations"
    return {**compared, "outcome": outcome}


# --- cases -------------------------------------------------------------------


def _replay_case(source: Mapping[str, Any]) -> str:
    """Return the name of a case in a replay file."""
    return f"{source['material_family']}/{source['case_id']}"


def _select_cases(sources: Mapping[str, Any], numbers: Mapping[str, int] | None) -> list[str]:
    """Return per material the first ``numbers`` cases by case number, all of them without numbers."""
    identities = {case_id: admitted.source_identity for case_id, admitted in sources.items()}
    ordered = sorted(identities, key=lambda case_id: int(identities[case_id]["case_id"].rpartition("_")[2]))
    if numbers is None:
        return ordered
    selected: list[str] = []
    for material, number in numbers.items():
        own = [case_id for case_id in ordered if identities[case_id]["material_family"] == material]
        if len(own) < number:
            message = f"The role has only {len(own)} of the {number} {material} cases."
            raise ValueError(message)
        selected += own[:number]
    return selected


def _open_cases(
    plan: artifact_plan.ArtifactRolePlan, sources: Mapping[str, Any], case_ids: Sequence[str], grid_shape: tuple[int, int], storage_root: Path
) -> list[HeatingCase]:
    """Read the start of the named cases of one role and solve their airflow with the project's flow solver, refused where it has none."""
    names = {case_id: _replay_case(sources[case_id].source_identity) for case_id in case_ids}
    inlets = replay.case_inlets(_source_name(sources, case_ids), list(names.values()), storage=storage_root)
    if any(not np.array_equal(inlet.hours, HOURS) for inlet in inlets.values()):
        message = f"Heating plans need hourly inlet knots from 0 to {HORIZON_H} h."
        raise ValueError(message)
    opened, cases = RoleCases(plan, grid_shape, storage_root), {}
    try:
        comsol, recorded = opened.comsol(), datasets.packages.reproduction.dataset_scientific_fixed_values
        fixed = {name: physics.drying_fixed_values(recorded(_DRYING, name, storage_root=storage_root)) for name in plan.source_dataset_ids}
        for spec in opened.specs:
            if (case_id := spec.package_case_id) in names:
                stored, rule, airflow = spec.dataset.read_stored_case(case_id), comsol[case_id], solver_airflow(sources[case_id], case_id)
                if airflow is None:
                    message = f"The flow solver has no airflow for {case_id}."
                    raise ValueError(message)
                # The copies let go of the later states.
                first: dict[str, Any] = {"states": stored.states[:1].copy(), "state_time": stored.state_time[:1].copy()}
                start = with_airflow(replace(stored, **first, exact_stop_time=None, exact_stop_state=None), airflow)
                target = rule["target_wet_basis"], rule["limit"]
                own = sources[case_id], start, inlets[names[case_id]], fixed[spec.dataset.dataset_id]
                cases[case_id] = HeatingCase(case_id, spec.material_family, *own, *target)
    finally:
        for dataset in opened.opened:
            dataset.close()
    return [cases[case_id] for case_id in case_ids]


def _source_name(sources: Mapping[str, Any], case_ids: Sequence[str]) -> str:
    """Return the one Source of the cases, which a replay file names."""
    names = {sources[case_id].source_identity["source_name"] for case_id in case_ids}
    if len(names) != 1:
        message = f"Heating plans need cases of one Source, because a replay file names one, got {sorted(names)}."
        raise ValueError(message)
    return names.pop()


def _network_airflows(steady: Any, cases: Sequence[HeatingCase], storage_root: Path) -> dict[str, np.ndarray]:
    """Return the predicted airflow per case; a prediction that is not finite is refused."""
    sources = {case.case_id: case.source for case in cases}
    admitted = admit_airflow_cases(steady, list(sources), generation_sources=sources, storage_root=storage_root)
    return {case_id: learning.inference.airflow.predict_admitted_airflow(steady, item).prediction.numpy() for case_id, item in admitted.items()}


def _run_identity(completed: Mapping[str, Any], task: str) -> dict[str, str]:
    """Return the identity of a completed run, which must be of ``task``."""
    if completed["config"]["task"] != task:
        message = f"Run {completed['scientific_run_name']} is no {task} run."
        raise ValueError(message)
    return {name: completed[name] for name in ("scientific_run_name", "effective_config_digest", "selected_checkpoint_sha256")}


# --- files -------------------------------------------------------------------


def _course_arrays(name: str, case: HeatingCase, heating: Heating, state: CourseState, rise: np.ndarray) -> dict[str, np.ndarray]:
    """Return the course of one driven plan for the viewer."""
    kept, table = {field: np.stack([view[field] for view in state.kept]) for field in state.kept[0]}, heating.under(case.truth, rise)
    kept["energy"] = heating.energy(case.truth, table)(np.minimum(kept["times"], state.end_h))  # the last state lies after the end of the drying
    kept["inlet_T"] = table.at(HOURS)[:, 0]
    return {f"{name}__{field}": values.astype(np.float32) for field, values in kept.items()}


def _decision_arrays(name: str, case: HeatingCase, heating: Heating, decisions: Sequence[Decision]) -> dict[str, np.ndarray]:
    """Return what the viewer shows of the decisions of one method, one row per decision."""
    rows: dict[str, list[np.ndarray]] = {}
    for decision in decisions:
        best = [plan for plan in decision.order if plan < decision.drafts][:_SHOWN_DRAFTS]
        planned, *shown = (heating.under(decision.weather, rise).at(HOURS)[:, 0] for rise in (decision.rise, *decision.rises[best]))
        # The first decision has no running plan, whose place then says nothing.
        candidates = [*decision.forecasts, Forecast(math.nan, math.nan, math.nan, False, np.empty(0))][: decision.drafts + 1]
        chosen = decision.chosen
        times, followed = np.linspace(0.0, HORIZON_H, chosen.wet_end.size), np.isfinite(chosen.wet_end)
        wet_end = np.interp(HOURS, times[followed], chosen.wet_end[followed], left=np.nan, right=np.nan)
        air = decision.weather.temperature, decision.weather.humidity_ratio
        row = {
            "forecast_T": air[0],
            "forecast_humidity": domain.heating_plan.relative_humidity(*air, pressure=case.inlet.pressure),
            "chosen_inlet_T": planned,
            "draft_inlet_T": np.stack([*shown, *[HOURS * np.nan] * (_SHOWN_DRAFTS - len(shown))]),
            "draft_end": np.array([forecast.end_h for forecast in candidates]),
            "draft_energy": np.array([forecast.energy_kwh for forecast in candidates]),
            "draft_admissible": np.array([forecast.admissible for forecast in candidates]),
            "chosen_wet_end": np.where(chosen.end_h >= HOURS, wet_end, np.nan),
        }
        for field, values in row.items():
            rows.setdefault(f"{name}__{field}", []).append(values if values.dtype == bool else values.astype(np.float32))
    return {field: np.stack(values) for field, values in rows.items()}


def _write_course(path: Path, case: HeatingCase, arrays: Mapping[str, np.ndarray]) -> None:
    """Write the course of one load for the viewer."""
    air, static = (case.inlet.outside_temperature, case.inlet.humidity_ratio), dict(zip(STATIC_ORDER, case.start.static, strict=True))
    common_arrays = {
        "hours": HOURS,
        "outside_T": air[0],
        "outside_humidity": domain.heating_plan.relative_humidity(*air, pressure=case.inlet.pressure),
        "x": static["x"][0, ::KEPT_STRIDE],
        "y": static["y"][::KEPT_STRIDE, 0],
    }
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **{name: values.astype(np.float32) for name, values in common_arrays.items()}, **dict[str, Any](arrays))
    common.serialization.atomic_write_bytes(path, buffer.getvalue())


# --- commands ----------------------------------------------------------------


def _require_settings(settings: Settings, methods: Sequence[str], deadline_h: float | None) -> None:
    """Refuse settings that no plan can follow."""
    reserves = set(settings.reserve) == set(methods) and all(0.0 <= share < 1.0 for share in settings.reserve.values())
    fits = 1 <= settings.interval_h <= HORIZON_H and settings.drafts >= 1 and reserves
    if not fits or not methods or not (deadline_h is None or SHORTEST_DEADLINE_H <= deadline_h <= HORIZON_H):
        message = (
            f"Heating plans need a method, an interval of 1 to {HORIZON_H} h, a draft, a reserve in [0, 1) for each method that plans and a "
            f"deadline of {SHORTEST_DEADLINE_H:g} to {HORIZON_H} h, got {settings} for {sorted(methods)} and {deadline_h}."
        )
        raise ValueError(message)
    for duration, label in ((settings.interval_h, "interval of the decisions"), (HORIZON_H, "horizon")):
        domain.time_axis.steps_in(duration, settings.step_h, label=label)


def _parallel[T](function: Callable[[HeatingCase], T], cases: Sequence[HeatingCase]) -> dict[str, T]:
    """Return the result per case; the threads wait for the solver processes, which so work on all cases at once."""
    with ThreadPoolExecutor(max_workers=len(cases)) as threads:
        return dict(zip([case.case_id for case in cases], threads.map(function, cases), strict=True))


def _load_network(
    completed: Mapping[str, Any], flow_run: Path | str, cases: Sequence[HeatingCase], settings: Settings, storage_root: Path, device_policy: str
) -> tuple[NetworkMethod, str | None]:
    """Return the drying network on the airflow that the flow network predicts for every case, and the name of its hardware."""
    resolution, inference = learning.device.resolve_device(device_policy, path="device_policy"), learning.inference
    steady = inference.context.load_steady_model(run_dir=flow_run, device_resolution=resolution, stride=settings.flow_stride)
    context = inference.transient.build_transient_inference_context(completed=completed, device=resolution.device, stride=settings.stride)
    network = NetworkMethod(context, cases, _network_airflows(steady, cases, storage_root), step_h=settings.step_h)
    on_gpu = resolution.device.type == "cuda"
    return network, torch.cuda.get_device_name(resolution.device) if on_gpu else runtime_node.read_cpu_model()


def _check_load(
    accurate: SolverMethod, case: HeatingCase, driven: Mapping[str, tuple[Any, ...]], fixed: Rule, deadline_h: float
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Return the record per method of one load, its driven plans solved again with the accurate setting, and the arrays for the viewer."""
    rises = {name: rise for name, (_planner, rise, *_) in driven.items()}
    rises |= {"constant_10K": RULES[CONSTANT].rises(case), "fixed": fixed.rises(case)}
    records: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    for name, rise in rises.items():
        own = accurate.beds[case.case_id]
        state, heating = accurate.drive(case.case_id, own.start, case.truth, rise, stop_h=HORIZON_H, record=True), own.heating
        records[name] = {"rise_K": rise.tolist(), "solver": _run_record(state, heating, case.truth, rise)}
        if name in driven:
            planner, _rise, decisions, end = driven[name]
            predicted = planner.beds[case.case_id].heating
            records[name]["decisions"] = [decision.record(deadline_h) for decision in decisions]
            records[name]["predicted"] = _run_record(end, predicted, case.truth, rise)
            arrays |= _decision_arrays(name, case, predicted, decisions)
            if name == "network":
                state, heating = end, predicted
        arrays |= _course_arrays(name, case, heating, state, rise)
    return records, arrays


def plan_heating(
    drying_run: Path | str,
    flow_run: Path | str,
    *,
    role: str,
    interval_h: int = 24,
    drafts: int = 1000,
    reserve: Mapping[str, float] | None = None,
    weather: str = "so_far",
    step_h: float | None = None,
    stride: int | None = None,
    flow_stride: int | None = None,
    methods: Sequence[str] = METHODS,
    deadline_h: float | None = None,
    numbers: Mapping[str, int] | None = None,
    device_policy: str = "auto",
) -> tuple[Path, dict[str, Any]]:
    """
    Plan the heating of every load of one role and return the plan file with its content, or the finished one of the same identity.

    Parameters
    ----------
    drying_run, flow_run : Path | str
        Completed runs of the two networks; the split of the drying run gives the cases.
    role : {"confirmation", "id_test", "material_ood"}
        Role of the loads; naming one of the last two evaluates these held-out cases.
    interval_h, drafts : int, int
        Hours between two decisions, a multiple of the network's step, and drafts per decision.
    reserve : Mapping[str, float] | None
        Share of the time left that a plan keeps in reserve, one for each of ``methods``; by default :data:`RESERVE` for each.
    weather : {"so_far", "known"}
        Whether a decision knows the weather up to its hour or all of it, which leaves one decision at hour 0.
    step_h : float | None
        Trained step of the drying network, by default its smallest.
    stride, flow_stride : int | None
        Let the drying and the flow network predict on every so many-th node of the full grid, by default on their training grids.
    methods : Sequence[str]
        Which of :data:`METHODS` plan; the constant plan and the fixed rule are always driven.
    deadline_h : float | None
        One deadline for every load instead of the drawn ones.
    numbers : Mapping[str, int] | None
        Cases per material, by default those of :data:`CASES`.
    device_policy : {"auto", "cuda", "cpu"}
        Device of the networks.

    Returns
    -------
    tuple[Path, dict[str, Any]]
        The JSON file and its content; the courses of the loads lie in the folder of the same name.

    Raises
    ------
    ValueError
        If a run has the wrong task, the role has too few cases, a method has no airflow or the settings do not fit the networks.

    """
    with experiments.run.evaluable_run_lease(drying_run) as completed, experiments.run.evaluable_run_lease(flow_run) as flow:
        storage_root = common.paths.get_storage_root().resolve()
        plans = {name: evaluated_role(completed, drying_run, name, step_h)[0] for name in dict.fromkeys((CHOOSING, role))}
        step = cast("artifact_plan.EvaluationStep", plans[role].evaluation_step).time_step_h
        strides = [learning.inference.grid.admit_stride(run, own) for run, own in ((completed, stride), (flow, flow_stride))]
        reserves = dict.fromkeys(methods, RESERVE) if reserve is None else dict(reserve)
        settings = Settings(HORIZON_H if weather == "known" else interval_h, drafts, reserves, weather, step, *strides)
        _require_settings(settings, methods, deadline_h)
        sources = {name: artifact_plan.generation_case_sources(plan, task=_DRYING, storage_root=storage_root) for name, plan in plans.items()}
        case_ids = _select_cases(sources[role], numbers or CASES[role])
        materials = {case_id: sources[role][case_id].source_identity["material_family"] for case_id in case_ids}
        deadlines = draw_deadlines(materials, role) if deadline_h is None else dict.fromkeys(case_ids, float(deadline_h))
        solver_settings = {name: dict(setting) for name, setting in classical_solvers.drying.SETTINGS.items()}
        code = {**code_identity(), "plans_sha256": common.serialization.python_implementation_sha256(_SOURCE_ROOT, _CODE)}
        identity = {
            "drying_run": _run_identity(completed, _DRYING),
            "flow_run": _run_identity(flow, _FLOW),
            "cases": {name: role_identity(plan) for name, plan in plans.items()},
            "deadlines_h": deadlines,
            "settings": asdict(settings),
            "methods": sorted(methods),
            "solver": solver_settings,
            "code": code,
        }
        key = common.serialization.canonical_json_sha256(identity)[:12]
        path = common.paths.resolve_heating_plans_dir(completed["run_dir"]) / f"plans-{key}.json"
        if path.is_file():
            return path, json.loads(path.read_text(encoding="utf-8"))

        scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(completed["normalizer_state"])
        shape = learning.inference.grid.training_grid(scaling).source_shape
        cases = _open_cases(plans[role], sources[role], case_ids, shape, storage_root)
        planners, hardware = dict[str, NetworkMethod | SolverMethod](), dict[str, Any]()
        if "network" in methods:
            planners["network"], hardware["network"] = _load_network(completed, flow_run, cases, settings, storage_root, device_policy)
        with solver_processes() as (pool, hardware["solver_processes"]):
            solver = SolverMethod(pool, cases, setting="fast")

            def known_weather(name: str) -> dict[str, dict[str, Any]]:
                """Return the product of the Dataset for all cases that choose, or for the loads of another role."""
                own_ids = _select_cases(sources[name], None) if name == CHOOSING else case_ids
                bound = {**role_identity(plans[name]), "case_ids": own_ids, "rules": [asdict(rule) for rule in RULES]}
                bound |= {"drafts": FEASIBILITY_DRAFTS, "solver": solver_settings["fast"], "code": code}

                def solve() -> dict[str, dict[str, Any]]:
                    opened = {case.case_id: case for case in cases}
                    if closed := [case_id for case_id in own_ids if case_id not in opened]:
                        others = _open_cases(plans[name], sources[name], closed, shape, storage_root)
                        solver.beds |= SolverMethod(pool, others, setting="fast").beds
                        opened |= {case.case_id: case for case in others}
                    return _parallel(lambda case: _solve_known_weather(solver, case), [opened[case_id] for case_id in own_ids])

                return _dataset_product(_DRYING, plans[name].dataset_name, f"{name}-heating", bound, storage_root, solve)

            products = {name: known_weather(name) for name in plans}
            rules = {deadline: choose_rule(list(products[CHOOSING].values()), deadline) for deadline in sorted(set(deadlines.values()))}

            driven, seconds = {}, {}
            if "solver" in methods:
                planners["solver"], began = solver, perf_counter()
                driven["solver"] = _parallel(lambda case: plan_load(solver, case, deadlines[case.case_id], settings), cases)
                seconds["solver"] = perf_counter() - began
            if "network" in methods:
                began = perf_counter()
                driven["network"] = {case.case_id: plan_load(planners["network"], case, deadlines[case.case_id], settings) for case in cases}
                seconds["network"] = perf_counter() - began

            accurate = SolverMethod(pool, cases, setting="accurate")

            def check(case: HeatingCase) -> dict[str, Any]:
                """Solve the driven plans of one load again, write its course and return its entry of the plan file."""
                deadline = deadlines[case.case_id]
                fixed = Rule(rules[deadline]["rise_K"], rules[deadline]["humidity_above"])
                own = {name: (planners[name], *runs[case.case_id]) for name, runs in driven.items()}
                records, arrays = _check_load(accurate, case, own, fixed, deadline)
                _write_course(path.with_suffix("") / f"{case.case_id}.npz", case, arrays)
                return {
                    "case_id": case.case_id,
                    "material": case.material,
                    "source": {name: case.source.source_identity[name] for name in SOURCE_SELECTOR_KEYS},
                    "deadline_h": deadline,
                    "feasible": products[role][case.case_id]["earliest_h"] <= deadline,
                    "methods": records,
                }

            loads = list(_parallel(check, cases).values())
        record = {
            "identity": identity,
            "source": _source_name(sources[role], case_ids),
            "role": role,
            "settings": asdict(settings),
            "seconds": seconds,
            "hardware": hardware,
            "rules": {f"{deadline:g}": rule for deadline, rule in rules.items()},
            "loads": loads,
        }
        common.serialization.atomic_write_json(path, record)
        return path, json.loads(path.read_text(encoding="utf-8"))


def _verdict_path(plans_file: Path | str) -> Path:
    """Return the path of the verdict beside a plan file."""
    return Path(plans_file).with_name(f"{Path(plans_file).stem}__verdict.json")


def checked_loads(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the loads of a plan file with the runs of the check with the project's solver, for :func:`compare_loads`."""
    return [{**load, "methods": {name: own["solver"] for name, own in load["methods"].items()}} for load in record["loads"]]


def compare_plans(drying_run: Path | str, role: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return every plan file of a run with one role in the order of the settings, with the comparison of its checked loads."""
    found = []
    for path in common.paths.resolve_heating_plans_dir(drying_run).glob("plans-*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("role") == role:  # a verdict has none
            found.append((record, compare_loads(checked_loads(record))))
    return sorted(found, key=lambda own: (sorted(own[0]["identity"]["deadlines_h"].values()), json.dumps(own[0]["settings"], sort_keys=True)))


def _variants(load: Mapping[str, Any]) -> dict[str, str]:
    """Return the replay of every method of a load; methods with the same series share that of the first one."""
    series = {role: load["methods"][role]["rise_K"] for role in ROLES if role in load["methods"]}
    return {role: next(other.lower() for other, values in series.items() if values == own) for role, own in series.items()}


def export_replays(plans_file: Path | str, destination: Path | str) -> replay.ReplayPlan:
    """Write the driven plans as a new replay configuration, equal plans of a load once; ``FileExistsError`` for an existing file."""
    target, record = Path(destination), json.loads(Path(plans_file).read_text(encoding="utf-8"))
    if target.exists():
        message = f"A replay configuration is never replaced, because results may belong to it: {target}"
        raise FileExistsError(message)
    runs = [
        {
            "cases": [_replay_case(load["source"])],
            "variants": {name: {"heating": {"rise_K": load["methods"][role]["rise_K"]}} for role, name in _variants(load).items()},
        }
        for load in record["loads"]
    ]
    content = yaml.safe_dump({"source": record["source"], "runs": runs}, sort_keys=False, default_flow_style=None)
    text = f"# Heating plans of {Path(plans_file).name}\n{content}"
    common.serialization.atomic_write_bytes(target, text.encode())
    return replay.load_replay_plan(target)


def judge_plans(plans_file: Path | str, replays: Path | str) -> tuple[Path, dict[str, Any]]:
    """
    Write the verdict from COMSOL's results of an exported configuration beside the plan file and return it.

    Raises
    ------
    ValueError
        If the configuration does not answer the plan file, a result is missing, or no load is feasible.

    """
    record, plan = json.loads(Path(plans_file).read_text(encoding="utf-8")), replay.load_replay_plan(replays)
    storage_root = common.paths.get_storage_root().resolve()
    needed = {
        f"{_replay_case(load['source'])}/{name}": {"heating": {"rise_K": load["methods"][role]["rise_K"]}}
        for load in record["loads"]
        for role, name in _variants(load).items()
    }
    states = replay.replay_states(plan, storage_root=storage_root)
    done = {state.run.label for state in states if state.state == "done" and state.run.settings == needed.get(state.run.label)}
    if plan.source != record["source"] or set(needed) - done:
        message = f"{replays} does not answer {plans_file}: Source {plan.source}, without a result {sorted(set(needed) - done)}."
        raise ValueError(message)
    folder = common.paths.resolve_generation_replay_directory(plan.name, storage_root=storage_root)
    inlets = replay.case_inlets(record["source"], [_replay_case(load["source"]) for load in record["loads"]], storage=storage_root)
    loads, task = [], domain.tasks.registry.get_task(_DRYING)
    for load in record["loads"]:
        name = _replay_case(load["source"])
        source = generation.publication.catalog.resolve_raw_case_reference(_DRYING, load["source"], storage_root=storage_root)
        start, inlet = generated_batch.interpret_admitted_transient_source_case(source, task=task)["stored_case"], inlets[name]
        truth, solved = Weather(inlet.outside_temperature, inlet.humidity_ratio, start.T_amb), {}
        for role, variant in _variants(load).items():
            if variant not in solved:
                arrays, result = replay.load_replay_result(folder / name / variant)
                airflow = np.stack([arrays[field] for field in learning.inference.airflow.AIRFLOW_FIELDS])
                end_h = result["drying_time_h"] if result["target_reached"] else result["simulated_end_h"]
                heating = Heating.of(source, inlet, with_airflow(start, airflow))
                energy = heating.energy(truth, heating.under(truth, np.asarray(load["methods"][role]["rise_K"])))
                used = domain.drying_measures.mould_lag_used(arrays["T"], arrays["phi"], arrays["times_h"], end_h)
                solved[variant] = {
                    "time_h": end_h if result["target_reached"] else math.inf,
                    "energy_kwh": float(energy(end_h)),
                    "mould_share": float(used.max()),
                }
                own = solved[variant]
                own["meets_limits"] = meets_limits(own["time_h"], own["mould_share"], load["deadline_h"])
        runs = {role: {**solved[variant], "variant": variant} for role, variant in _variants(load).items()}
        loads.append({key: load[key] for key in ("case_id", "material", "deadline_h", "feasible")} | {"methods": runs})
    digests = {label: common.serialization.file_sha256(folder / label / replay.RESULT_FILENAME) for label in needed}  # they hold those of the states
    verdict = {"loads": loads, **reach_verdict(loads, record["role"]), "results_sha256": digests}
    verdict |= {"plans_sha256": common.serialization.file_sha256(Path(plans_file)), "replays": plan.name}
    return common.serialization.atomic_write_json(_verdict_path(plans_file), verdict), verdict
