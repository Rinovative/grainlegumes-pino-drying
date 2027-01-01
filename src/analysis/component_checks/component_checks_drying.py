"""Measure what the drying references say about the physics loss, the input variants and the model step before any training.

Responsibilities:
  - Relate every physics term of the training loss on reference transitions to its response to a 1 % error, at the maintained setting
    on every transition that training forms and per interior crop, time scheme and derivative backend on a few of them
  - Split the boundary term into its edges and equations, evaluated at the end of a step and at both its ends
  - Hold the start hour of the physics loss per model step and tabulate from which start hour on each training grid sees the error
  - Compare input variants (water per dry mass, distance to equilibrium, sorption rates) with one pointwise surrogate
    fitted on Train cases of one material and tested on cases of the other
  - Tabulate the pressure share, the smallest grain water, the drying time read from longer steps and the change over two steps

Design principles:
  - The physics terms come from the training loss itself, never from a second implementation, and the parts of its boundary term
    from the residuals it reduces
  - The transitions come from the list of the training runtime, one definition for every loss term, never from a loop of a check:
    every stored start whose step ends inside its case, and none of a case that is too short for the step
  - The surrogate is fitted in closed form; its random numbers depend only on fixed seeds, the draw and the case, and the
    variants of one draw share case split, offsets and the weights of their common inputs
  - Every number is per case or per transition; medians over cases and thresholds belong to the summary

This module does NOT:
  - Train a network, choose a setting or load Datasets

Notes:
  Floor share: :func:`component_checks_steady.floor_share` of a term, F on the reference transition and L with a smooth low-mode
  error of the end state, whose peak is 1 % of the case's temperature range for T and 1 % of the local value for the others.
  Surrogate: ridge regression on the standardised inputs and a fixed random ReLU layer, predicting the change of T, phi,
  w_surf and w_int at single nodes from the node, two nodes upstream, the material and the inlet change. A quarter of the
  Train cases of its material is held out before anything is fitted, the scaling included; the ridge parameter is the largest whose
  error on them stays within 10 % of the lowest. The surrogate's error is the RMSE in physical units over the RMS change.

"""

from __future__ import annotations

import itertools
from dataclasses import fields, replace
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import numpy as np
import pandas as pd
import torch

from src import datasets, domain, learning
from src.domain.physics import domain_physics_transient_drying as physics
from src.learning.losses import learning_losses_warmup as warmup

from . import component_checks_sources as sources
from . import component_checks_spectral as spectral
from . import component_checks_steady as steady

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from .component_checks_sources import Membership, TransientReferenceCase

STATE: Final = tuple(field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.dynamic_state)
ERROR_AMPLITUDE: Final = 0.01
ERROR_SEEDS: Final = (0, 1)
# The hour from which the physics loss counts a transition, per model step in h; at 8 h it never counts, as no hour sees an error of 1 % there.
PHYSICS_START_H: Final = MappingProxyType({1.0: 3.0, 2.0: 4.0, 4.0: 12.0})
# The teacher-forced sampling of the normal part; the windows of the rollout part and whole trajectories hold the same transitions.
_PAIRS: Final = datasets.contracts.transient.TransientSamplingSpec(mode="one_step_transition")
_SPREAD_STARTS: Final = 5
# Stored times evaluated at once: more leave the processor cache, which takes up to twice as long and far more memory.
_BATCH: Final = 4


class PhysicsSetting(NamedTuple):
    """Name one evaluation of the physics terms: derivative backend label, time scheme and interior crop."""

    backend: str
    time_scheme: str
    crop: int


MAINTAINED: Final = PhysicsSetting("fd", "trapezoid", 2)
PHYSICS_SETTINGS: Final = (
    *(MAINTAINED._replace(crop=crop) for crop in steady.LOSS_CROPS),
    MAINTAINED._replace(time_scheme="backward_euler"),
    MAINTAINED._replace(backend="fc"),
)
# The terms the maintained physics-informed configurations weigh; vapour and total water have weight zero (decision 245).
WEIGHTED_TERMS: Final = ("heat", "surface_water", "internal_water", "boundary")
# The parts of the boundary term, which weighs them equally, and the times at which it can take them: the loss uses the first.
EDGE_TERMS: Final = tuple(item.name for item in fields(physics.DryingBoundaryResiduals))
BOUNDARY_FORMS: Final = ("end of step", "both ends")


class InputVariant(NamedTuple):
    """Name one change of the surrogate inputs against stored water, raw kinetics and no distance."""

    dry_basis: bool = False
    distance: bool = False
    rates: bool = False


INPUT_VARIANTS: Final = {
    "water per dry mass": InputVariant(dry_basis=True),
    "distance to equilibrium": InputVariant(distance=True),
    "sorption rates": InputVariant(rates=True),
}
SURROGATE_DRAWS: Final = 4
_TIMES_PER_DRAW: Final = 5
_NODES_PER_TIME: Final = 100
_UPSTREAM_NODES: Final = (0, 4, 16)
_SURROGATE_FEATURES: Final = 600
# About one over the root of the 24 plain inputs, the same for every variant so that common inputs keep their weights.
_WEIGHT_SCALE: Final = 0.2
_FEATURE_LIMIT: Final = 8.0
_HOLD_OUT: Final = 4
_RIDGE_TOLERANCE: Final = 0.10
_VELOCITY_FLOOR: Final = 1e-3
_CONSTANT_TOLERANCE: Final = 1e-9
CHANGE_START_H: Final = 4.0
# The model steps of the plan, at each of which the floors of the physics loss and the losses of the step are compared.
MODEL_STEPS_H: Final = (1.0, 2.0, 4.0, 8.0)


def physics_start_h(step_h: float) -> float:
    """Return the start hour of the physics loss at a model step; a step without one takes the latest one, as the starts grow with it."""
    return PHYSICS_START_H.get(step_h, max(PHYSICS_START_H.values()))


def _physics_loss(case: TransientReferenceCase, setting: PhysicsSetting) -> learning.losses.transient.TransientPhysicsLoss:
    """Return the training loss with weight one on every physics term from the first transition on."""
    x, y = case.static["x"], case.static["y"]
    return learning.losses.transient.TransientPhysicsLoss(
        data_loss=learning.losses.factory.build_data_loss(domain.tasks.registry.get_task("transient_drying")),
        data_weight=1.0,
        fixed=physics.drying_fixed_values(case.constants),
        derivatives=steady.backend_by_label(setting.backend).build(),
        grid_spacing=(float(y[1, 0] - y[0, 0]), float(x[0, 1] - x[0, 0])),
        interior_crop=setting.crop,
        time_scheme=setting.time_scheme,
        chi=1,
        start_h=dict.fromkeys(MODEL_STEPS_H, 0.0),
        weights={term: warmup.LinearWarmup(target=1.0, budget_share=0.0) for term in learning.losses.factory.TRANSIENT_PHYSICS_TERMS},
    )


@cache
def _error_shapes(grid: tuple[int, ...], seed: int) -> torch.Tensor:
    """Return one smooth error ``[state, y, x]`` per state with peak :data:`ERROR_AMPLITUDE`, the same at every transition on a uniform grid."""
    y, x = torch.meshgrid(*(torch.linspace(0.0, 1.0, size, dtype=torch.float64) for size in grid), indexing="ij")
    shapes = [steady.smooth_shape(x, y, generator=np.random.default_rng(np.random.SeedSequence([seed, channel]))) for channel in range(len(STATE))]
    return torch.stack([ERROR_AMPLITUDE * shape / shape.abs().max() for shape in shapes])


def training_transitions(case: TransientReferenceCase, time_step_h: float, *, start_h: float = 0.0) -> np.ndarray:
    """
    Return the stored start and end position ``[transition, 2]`` of every transition training forms on one case at a model step.

    The training runtime itself lists them: every stored start whose step ends inside the case, none for a case shorter than the step. With
    ``start_h`` only those from this hour on, as the physics loss counts them. Every loss term of the checks is measured on this list.
    """
    references = datasets.runtime.transient.expand_item_references(
        [(0, case.time_hours.size)], stored_interval_h=case.stored_interval_h, sampling=_PAIRS, time_steps_h=(time_step_h,), chain_view="every_offset"
    )
    pairs = np.array([reference.positions for reference in references], dtype=np.int64).reshape(-1, 2)
    return pairs[case.time_hours[pairs[:, 0]] >= start_h - domain.time_axis.TIME_TOLERANCE_H]


def _states_and_errors(case: TransientReferenceCase, picks: np.ndarray) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Return the stored states ``[time, state, y, x]`` in float64 and the same with the smooth error of every seed."""
    states = torch.from_numpy(np.stack([case.states[name][picks] for name in STATE], axis=1).astype(np.float64))
    size = states.clone()
    size[:, STATE.index("T")] = float(case.states["T"].max() - case.states["T"].min())
    return states, [states + _error_shapes(case.static["x"].shape, seed) * size for seed in ERROR_SEEDS]


def _edge_squares(case: TransientReferenceCase, states: torch.Tensor, hours: np.ndarray) -> np.ndarray:
    """Return the mean squared scaled residual ``[time, edge]`` of every :data:`EDGE_TERMS`, whose mean is the boundary term of the loss."""
    fixed, x, y = physics.drying_fixed_values(case.constants), case.static["x"], case.static["y"]
    bed_fields = {name: torch.from_numpy(case.static[name]).expand(hours.size, -1, -1) for name in ("eps_bed", "rho_bu_dry", "u", "v", "p")}
    values = {**case.scalars, "T_amb": case.T_amb}
    scalars = {name: torch.full((hours.size, 1, 1), value, dtype=torch.float64) for name, value in values.items()}
    T_in, omega_in = torch.from_numpy(case.inlet_schedule.at(hours))[:, :, None, None].unbind(1)
    spacing = (float(x[0, 1] - x[0, 0]), float(y[1, 0] - y[0, 0]))
    state, bed = physics.DryingState(*states.unbind(1)), physics.DryingCase(**bed_fields, **scalars)
    residuals = physics.boundary_residuals(state, bed, fixed, steady.backend_by_label("fd").build(), *spacing, T_in=T_in, omega_in=omega_in)
    scale = case.scalars["r_surf_0"] * float(case.static["rho_bu_dry"].mean()) * (y.shape[0] - 1) * spacing[1]
    scales = [scale * (fixed.h_fg if name.endswith("_heat") else 1.0) for name in EDGE_TERMS]
    return np.stack([(getattr(residuals, name) / size).square().mean(dim=1).numpy() for name, size in zip(EDGE_TERMS, scales, strict=True)], axis=1)


def _floor_rows(hours: np.ndarray, floor: np.ndarray, value: np.ndarray, column: str, names: Sequence[str], **labels: Any) -> pd.DataFrame:
    """Return floor, response and share ``[start, name]`` of one error as rows, for no start an empty table with the same typed columns."""
    keys = {"start_h": np.repeat(hours, len(names)), column: np.tile(names, hours.size)}
    measured = {"floor": floor.ravel(), "response": np.abs(value - floor).ravel(), "share": steady.floor_share(floor, value).ravel()}
    return pd.DataFrame({**keys, **measured}).assign(**labels)


def boundary_term_floors(case: TransientReferenceCase) -> pd.DataFrame:
    """
    Split the boundary term of the drying loss into its edges and equations, evaluated at the end of a step and at both its ends.

    Returns
    -------
    pandas.DataFrame
        Rows with ``case``, ``step_h`` of :data:`MODEL_STEPS_H`, ``form``, ``start_h`` of the :func:`training_transitions` from the
        :func:`physics_start_h` of the step on, ``seed``, ``edge``, one of :data:`EDGE_TERMS` or ``all`` for their mean, ``floor``,
        ``response``, its change by the error, and ``share``, their :func:`component_checks_steady.floor_share`; a step without such a
        transition has no row. The form ``end of step`` is that of the loss, ``both ends`` the mean of the squares at the start and the end,
        both states with the error, as in a self-fed rollout.

    """
    hours, evaluated, rows = case.time_hours, [], []
    for picks in np.split(np.arange(hours.size), range(_BATCH, hours.size, _BATCH)):
        states, perturbed = _states_and_errors(case, picks)
        evaluated.append(np.stack([_edge_squares(case, state, hours[picks]) for state in (states, *perturbed)]))
    squares = np.concatenate(evaluated, axis=1)
    squares = np.concatenate([squares, squares.mean(axis=2, keepdims=True)], axis=2)
    for step_h in MODEL_STEPS_H:
        starts, ends = training_transitions(case, step_h, start_h=physics_start_h(step_h)).T
        begin, end, labels = squares[:, starts], squares[:, ends], {"case": case.case_id, "step_h": step_h}
        for form, (floor, *values) in zip(BOUNDARY_FORMS, (end, 0.5 * (begin + end)), strict=True):
            for seed, value in zip(ERROR_SEEDS, values, strict=True):
                rows.append(_floor_rows(hours[starts], floor, value, "edge", [*EDGE_TERMS, "all"], **labels, form=form, seed=seed))
    return pd.concat(rows, ignore_index=True)


def physics_term_floors(case: TransientReferenceCase, *, time_step_h: float, settings: Sequence[PhysicsSetting] = PHYSICS_SETTINGS) -> pd.DataFrame:
    """
    Tabulate the floor of every physics term and its share of the response to a 1 % error on the :func:`training_transitions` of one case.

    Parameters
    ----------
    case : TransientReferenceCase
        Reference trajectory.
    time_step_h : float
        Model step in h.
    settings : Sequence[PhysicsSetting], optional
        Backend, time scheme and crop of every evaluation of the sample ``spread``.

    Returns
    -------
    pandas.DataFrame
        Rows with ``case``, ``step_h``, ``sample``, ``start_h``, the setting, ``term``, the error's ``seed``, ``floor``, ``response`` and ``share``,
        in float64. The sample ``every`` holds all these transitions at the maintained setting, ``spread`` at most five for every setting,
        evenly spaced over those from the :func:`physics_start_h` of the step on; a case shorter than the step has no row.

    """
    contract, terms = datasets.contracts.transient, learning.losses.factory.TRANSIENT_PHYSICS_TERMS
    every, late = (training_transitions(case, time_step_h, start_h=start_h) for start_h in (0.0, physics_start_h(time_step_h)))
    spread = late[np.unique(np.linspace(0, len(late) - 1, min(_SPREAD_STARTS, len(late))).round().astype(int))]
    static = torch.from_numpy(np.stack([case.static[field.name] for field in contract.TRANSIENT_STEP_CONTRACT.static_spatial_conditioning]))
    scalars = torch.tensor([case.scalars[field.name] for field in contract.TRANSIENT_STEP_CONTRACT.scalar_conditioning], dtype=torch.float64)
    # The loss takes no empty batch, so a case without a transition keeps the columns of its table from here.
    labels, none = {"case": case.case_id, "step_h": time_step_h}, np.empty(0)
    rows = [_floor_rows(none, none, none, "term", terms, **labels, sample="every", seed=0, **MAINTAINED._asdict())]
    samples = (("spread", spread, settings), ("every", every, (MAINTAINED,)))
    for sample, pairs, used in ((name, picks[at : at + _BATCH], used) for name, picks, used in samples for at in range(0, len(picks), _BATCH)):
        begin, stop = case.time_hours[pairs].T
        (current, _), (end, perturbed_ends) = (_states_and_errors(case, picks) for picks in pairs.T)
        current, end = current[:, None], end[:, None]
        inlet = torch.from_numpy(contract.boundary_rows(case.inlet_schedule, begin, stop, T_amb=case.T_amb))[:, None]
        step, clock = torch.from_numpy(stop - begin)[:, None], torch.from_numpy(begin)[:, None]
        grids, values = static.expand(begin.size, *static.shape), scalars.expand(begin.size, -1)
        inputs = learning.losses.transient.TransientPhysicsInputs(
            current=current, prediction=end, static=grids, scalars=values, boundary=inlet, dt_hours=step, start_hours=clock, stored_current=True
        )
        empty = torch.zeros(begin.size, 1, len(STATE), 1, 1, dtype=torch.float64)
        for setting in used:
            loss = _physics_loss(case, setting)
            evaluations = [inputs, *(replace(inputs, prediction=state[:, None]) for state in perturbed_ends)]
            with torch.no_grad():
                results = [loss.unit_components(empty, y=empty, x=evaluation) for evaluation in evaluations]
            floor, *perturbed = (np.stack([result[term].numpy() for term in terms], axis=1) for result in results)
            for seed, value in zip(ERROR_SEEDS, perturbed, strict=True):
                rows.append(_floor_rows(begin, floor, value, "term", terms, **labels, sample=sample, seed=seed, **setting._asdict()))
    return pd.concat(rows, ignore_index=True)


def case_shares(floors: pd.DataFrame) -> pd.DataFrame:
    """
    Return per case the floor share of every planned model step, setting and term, the median over the ``spread`` starts and the seeds.

    A step or setting without a sample keeps its empty columns, so that no number of another one stands for it.
    """
    names = ["step_h", *PhysicsSetting._fields, "term"]
    options = itertools.product(MODEL_STEPS_H, PHYSICS_SETTINGS, learning.losses.factory.TRANSIENT_PHYSICS_TERMS)
    planned = pd.MultiIndex.from_tuples([(step_h, *setting, term) for step_h, setting, term in options], names=names)
    spread = floors[floors["sample"] == "spread"]
    return spread.pivot_table(index="case", columns=names, values="share", aggfunc="median").reindex(columns=planned)


def start_shares(floors: pd.DataFrame) -> pd.DataFrame:
    """Return per case and full hour the largest floor share of a weighted term over the starts in it, each a median over the seeds."""
    every = floors[(floors["sample"] == "every") & floors["term"].isin(WEIGHTED_TERMS)]
    shares = every.pivot_table(index="case", columns=["start_h", "term"], values="share", aggfunc="median").T
    return shares.groupby(np.floor(shares.index.get_level_values("start_h") + domain.time_axis.TIME_TOLERANCE_H)).max().T


def start_table(floors: pd.DataFrame) -> pd.DataFrame:
    """
    Tabulate by start hour from which on the floor of the weighted terms stays below the response, per training grid.

    Parameters
    ----------
    floors : pandas.DataFrame
        :func:`physics_term_floors` of one model step, the ``stride`` of each training grid as the outer index level.

    Returns
    -------
    pandas.DataFrame
        Index ``start_h`` in full hours; one column per training grid with the median over the cases of their :func:`start_shares`,
        and ``cases``, how many cases have a transition in that hour.

    """
    strides = floors.index.get_level_values("stride")
    shares = {grid: start_shares(floors[strides == stride]) for stride, grid in sources.TRAINING_GRIDS.items()}
    table = pd.DataFrame({grid: part.median() for grid, part in shares.items()})
    return table.assign(cases=pd.concat([part.count() for part in shares.values()], axis=1).max(axis=1)).rename_axis("start_h")


def sample_nodes(case: TransientReferenceCase, *, time_step_h: float, draw: int, case_index: int) -> dict[str, np.ndarray]:
    """
    Draw random nodes and start times of one case for the input surrogate.

    Returns
    -------
    dict[str, numpy.ndarray]
        ``state`` ``[node, point, 4]`` and ``rho`` ``[node, point]`` at the node and upstream of it, the ``change`` ``[node, 4]``
        over the model step, the ``local`` inputs with the activation energy, the kinetic scalars ``rate``, ``ratio`` and ``fraction``, the isotherm
        ``oswin`` ``[node, 3]`` and the ``case`` index.

    """
    generator, pairs = np.random.default_rng([draw, case_index]), training_transitions(case, time_step_h, start_h=physics_start_h(time_step_h))
    times, ends = np.repeat(generator.choice(pairs, min(_TIMES_PER_DRAW, len(pairs)), replace=False), _NODES_PER_TIME, axis=0).T
    height, width = case.static["y"].shape
    row, column = generator.integers(_UPSTREAM_NODES[-1], height, times.size), generator.integers(0, width, times.size)
    rows = row[:, None] - np.asarray(_UPSTREAM_NODES)
    state = np.stack([case.states[name][times[:, None], rows, column[:, None]] for name in STATE], axis=-1).astype(np.float64)
    end = np.stack([case.states[name][ends, row, column] for name in STATE], axis=-1)
    inlet = case.inlet_schedule.at(case.time_hours[ends]) - case.inlet_schedule.at(case.time_hours[times])
    static = {name: field[row, column] for name, field in case.static.items()}
    scalars = {name: np.full(times.size, value) for name, value in case.scalars.items()}
    local = [static["rho_bu_dry"], static["eps_bed"], np.log(np.maximum(static["v"], _VELOCITY_FLOOR)), static["y"], *inlet.T, scalars["E_a"]]
    return {
        "state": state,
        "rho": case.static["rho_bu_dry"][rows, column[:, None]],
        "change": end - state[:, 0],
        "local": np.stack(local, axis=1),
        "rate": scalars["r_surf_0"] * time_step_h * 3600.0,
        "ratio": scalars["r_int_surf"],
        "fraction": scalars["f_surf"],
        "oswin": np.stack([scalars[name] for name in ("A_osw", "B_osw", "C_osw")], axis=1),
        "case": np.full(times.size, case_index),
    }


def _surrogate_inputs(sample: Mapping[str, np.ndarray], variant: InputVariant) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the inputs ``[node, feature]`` and the unit of every target in physical units ``[node, 4]``.

    The inputs all variants have come first, then the kinetics, then the distance, so a variant never moves a common column.
    """
    T, phi = sample["state"][..., 0], sample["state"][..., 1]
    A, B, C = (sample["oswin"][:, [column]] for column in range(3))
    equilibrium, _, _ = domain.moisture.equilibrium_water_fields(phi, T, sample["rho"], a_osw=A, b_osw=B, c_osw=C)
    unit = sample["rho"] if variant.dry_basis else np.ones_like(sample["rho"])
    surface, internal, equilibrium = (water / unit for water in (sample["state"][..., 2], sample["state"][..., 3], equilibrium))
    rate, ratio, fraction = sample["rate"], sample["ratio"], sample["fraction"]
    if variant.rates:
        kinetics = [rate * fraction, (1.0 - fraction) * ratio * rate]
    else:
        kinetics = [np.log(rate), np.log(ratio), np.log(fraction / (1.0 - fraction))]
    parts = [T, phi, surface, internal, equilibrium, sample["local"], np.stack(kinetics, axis=1)]
    if variant.distance:
        parts.append(surface - equilibrium)
    one = np.ones(T.shape[0])
    return np.concatenate(parts, axis=1), np.stack([one, one, unit[:, 0], unit[:, 0]], axis=1)


def _surrogate_error(train: Mapping[str, np.ndarray], test: Mapping[str, np.ndarray], variant: InputVariant, *, seed: int) -> np.ndarray:
    """Fit the surrogate on ``train`` and return its relative error on ``test`` per state."""
    inputs, unit = _surrogate_inputs(train, variant)
    target = train["change"] / unit
    # One stream each, the weights input by input, so that nothing a variant shares with the plain inputs depends on its input count.
    split, shift, weigh = (np.random.default_rng([seed, stream]) for stream in range(3))
    cases = np.unique(train["case"])
    held = np.isin(train["case"], split.choice(cases, max(cases.size // _HOLD_OUT, 1), replace=False))
    known = inputs[~held]
    centre, spread = known.mean(axis=0), known.std(axis=0)
    # An input that is constant over the fitted cases carries nothing the fit could use; an infinite scale switches it off.
    scale = np.where(spread > _CONSTANT_TOLERANCE * (1.0 + np.abs(known).max(axis=0)), spread, np.inf)
    directions = weigh.normal(scale=_WEIGHT_SCALE, size=(inputs.shape[1], _SURROGATE_FEATURES))
    offsets = shift.uniform(-2.0, 2.0, _SURROGATE_FEATURES)

    def lift(values: np.ndarray) -> np.ndarray:
        """Return the constant, the bounded standardised inputs and their random ReLU features."""
        bounded = np.clip((values - centre) / scale, -_FEATURE_LIMIT, _FEATURE_LIMIT)
        return np.concatenate([np.ones((len(bounded), 1)), bounded, np.maximum(bounded @ directions + offsets, 0.0)], axis=1)

    # The solution is linear in the target, so the targets need no scale of their own.
    features = lift(inputs)
    values, vectors = np.linalg.eigh(features[~held].T @ features[~held])
    values, projected = np.maximum(values, 0.0), vectors.T @ (features[~held].T @ target[~held])
    ridges = np.count_nonzero(~held) * 10.0 ** np.arange(-6, 2)
    solutions = np.stack([vectors @ (projected / (values + ridge)[:, None]) for ridge in ridges])
    error = np.square(features[held] @ solutions - target[held]).mean(axis=1)
    # The held-out error is flat around its minimum; the largest ridge close to it is not picked by noise, which would hide the input change.
    best = len(ridges) - 1 - (error <= (1.0 + _RIDGE_TOLERANCE) ** 2 * error.min(axis=0))[::-1].argmax(axis=0)
    coefficients = np.stack([solutions[choice, :, column] for column, choice in enumerate(best)], axis=1)
    test_inputs, test_unit = _surrogate_inputs(test, variant)
    prediction = lift(test_inputs) @ coefficients * test_unit
    missed, change = (np.square(part).mean(axis=0) for part in (prediction - test["change"], test["change"]))
    return np.sqrt(steady.relative_to(missed, change))


def input_variant_errors(samples: Mapping[tuple[str, str], Sequence[Mapping[str, np.ndarray]]], *, membership: Membership) -> pd.DataFrame:
    """
    Compare every input variant with the plain inputs, fitted on Train cases of one material and tested on cases of the other.

    Parameters
    ----------
    samples : Mapping[tuple[str, str], Sequence[Mapping[str, numpy.ndarray]]]
        Membership and material family to one pooled :func:`sample_nodes` mapping per draw.
    membership : {"train", "validation"}
        Membership of the cases the fit is tested on.

    Returns
    -------
    pandas.DataFrame
        Rows with ``variant``, ``train``, ``test``, ``draw``, ``state``, the plain ``error`` and the ``ratio`` of the
        variant's error to it; below one the variant helps, and where neither has an error it is one.

    """
    rows: list[dict[str, object]] = []
    for (role, train), (shown, test) in itertools.product(samples, repeat=2):
        if (role, shown) != ("train", membership) or train == test:
            continue
        for draw, (fitted, tested) in enumerate(zip(samples[role, train], samples[shown, test], strict=True)):
            plain = _surrogate_error(fitted, tested, InputVariant(), seed=draw)
            for name, variant in INPUT_VARIANTS.items():
                ratio = 1.0 + steady.relative_to(_surrogate_error(fitted, tested, variant, seed=draw) - plain, plain)
                row = {"variant": name, "train": train, "test": test, "draw": draw}
                rows.extend({**row, "state": state, "error": plain[index], "ratio": ratio[index]} for index, state in enumerate(STATE))
    return pd.DataFrame(rows)


def scan_inputs(cases: Iterable[TransientReferenceCase], *, membership: Membership, time_step_h: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return :func:`input_variant_errors` and the :func:`case_ranges` rows of one pass over ``cases``, holding one case at a time.

    ``cases`` holds the Train cases the surrogate is fitted on and, when ``membership`` is another one, also the cases of that. The fits
    are tested on the cases of ``membership``, and the ranges are those of the same cases.
    """
    ranges: list[dict[str, object]] = []
    draws: dict[tuple[str, str], list[list[dict[str, np.ndarray]]]] = {}
    for index, case in enumerate(cases):
        if case.membership == membership:
            ranges.append(case_ranges(case, time_step_h=time_step_h))
        material = draws.setdefault((case.membership, case.material_family), [[] for _draw in range(SURROGATE_DRAWS)])
        for draw, parts in enumerate(material):
            parts.append(sample_nodes(case, time_step_h=time_step_h, draw=draw, case_index=index))
    samples = {
        key: [{name: np.concatenate([part[name] for part in parts]) for name in parts[0]} for parts in material] for key, material in draws.items()
    }
    return input_variant_errors(samples, membership=membership), pd.DataFrame(ranges).set_index("case")


def variant_overview(errors: pd.DataFrame) -> pd.DataFrame:
    """Return the geometric mean, minimum and maximum error ratio over draws and directions per variant and state."""
    groups = errors.groupby(["variant", "state"], sort=False)["ratio"]
    return pd.DataFrame({"mean": groups.agg(lambda ratio: float(np.exp(np.log(ratio).mean()))), "min": groups.min(), "max": groups.max()})


def case_ranges(case: TransientReferenceCase, *, time_step_h: float) -> dict[str, object]:
    """
    Return the ranges of one case that bound the pressure input, a grain-water limit and the model step.

    Returns
    -------
    dict[str, object]
        ``case``; ``pressure_share``, the largest gauge pressure over the reference pressure; ``grain_water_min`` in kg/m^3 of both
        compartments and its share of the initial mean ``w_surf``; ``drying_time_loss_*h``, the error of the drying time read from
        states that many hours apart, the last stored one included, over the drying time of the stored series (NaN for a case that
        stays wet or is shorter than the step); and per state ``change_ratio_*``, the RMS change over two model steps divided by that
        over one, from :data:`CHANGE_START_H` on (zero for a state that does not change, NaN for a shorter case).

    """
    lowest = min(float(case.states[name].min()) for name in ("w_surf", "w_int"))
    row: dict[str, object] = {
        "case": case.case_id,
        "pressure_share": float(np.abs(case.static["p"]).max()) / case.constants["p_ref"],
        "grain_water_min": lowest,
        "grain_water_min_share": lowest / float(case.states["w_surf"][0].mean()),
    }
    axis, wet, limit, count = domain.time_axis, case.global_series["f_wet_dm"], case.constants["f_wet_dm_max"], case.time_hours.size
    dried, _, _ = axis.stored_series_crossing(case.time_hours, case.exact_stop_time, wet, limit)
    for step_h in MODEL_STEPS_H:
        apart = axis.step_stride(step_h, case.stored_interval_h)
        chain = slice((count - 1) % apart, count, apart)
        read, _ = axis.first_crossing(case.time_hours[chain], wet[chain], limit)
        lost = np.nan if read is None or dried is None or count <= apart else float(steady.relative_to(abs(read - dried), dried))
        row[f"drying_time_loss_{step_h:g}h"] = lost
    stride = spectral.model_step_stride(case, time_step_h)
    late = int(np.searchsorted(case.time_hours, CHANGE_START_H - axis.TIME_TOLERANCE_H))
    starts = max(count - late - 2 * stride, 0)
    for name, states in case.states.items():
        one, two = (np.square(states[late + lag : late + lag + starts] - states[late : late + starts]).sum() for lag in (stride, 2 * stride))
        row[f"change_ratio_{name}"] = float(np.sqrt(steady.relative_to(two, one))) if starts else np.nan
    return row
