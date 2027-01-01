"""Orchestrate transient-drying Evaluation through the public inference service.

Responsibilities:
  - Assemble one stored case on the zero-offset chain of the evaluated model step, its boundary rows from the shared
    contract function
  - Evaluate teacher-forced, autonomous and rolling-origin requests at that step, origins and horizons in hours
  - Roll one prepared case autonomously over its full chain, on COMSOL or external airflow, for Evaluation and condition C
  - Roll many cases of one step as one batch, block by block
  - Reduce states to the share of the dry mass above the target, the wet end of the bed and whether they leave the physical bounds,
    on the device the states lie on
  - Build validated sequence records and truthful unavailable origin and horizon evidence
  - Classify predicted target evidence on given samples with the first-crossing rule the Dataset reference uses
  - Continue a full rollout past the end of its reference until the prediction has reached the target and the reference's last full
    hour, turns non-finite or has no step left within the schedule and the network's time horizon, on either airflow
  - Admit the reference completion record with the Dataset's shared validator and carry it, exact as persisted, as the
    full rollout's reference target evidence
  - Evaluate the practical measures of a full rollout and of its stored reference, each up to its own end
  - Judge the moisture of the wettest grain as the run score does and count a full rollout's invalid states on the reference
  - Benchmark bounded full rollouts and validate the canonical Source stop against the stored clock

Design principles:
  - Each autonomous request resets from its explicit reference origin
  - Physical time, conditioning and reference trajectories remain case-bound
  - Reference states are the stored states at the chain's positions, never reconstructed from increments
  - A regular tail after the last chain position is support loss of the step, distinct from the exact stop
  - Generation-admitted target evidence remains distinct from prediction diagnostics
  - State errors, and every timing, end with the reference; the continuation gives only the drying time, its status, its call
    count, the practical measures and the moisture between the last common state and the reference's last full hour
  - A case that ends before one step has a chain of its initial state alone and takes its first call past the reference

This module does NOT:
  - Load checkpoints, construct models or fit scaling
  - Publish final artifacts or replace Dataset and Generation admission

Notes:
  Rolling origins:
    The origins are 0 h, the whole hour at or below half the last stored regular time, and the last whole hour with at
    least one hour left (``evaluation_transient_artifact.rolling_origin_times``); so they are identical for every step
    that divides one hour. An origin that is not a chain time of the step, or the chain's last time, is unavailable.

"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

import numpy as np
import torch

from src import domain
from src.analysis.artifacts.analysis_artifact_plan import STEP_MODES, StepMode
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.domain.tasks import domain_task_transient_drying as drying
from src.learning.inference import learning_inference_transient as inference
from src.learning.models import learning_models_factory as model_factory

from . import evaluation_transient_metrics as transient_metrics
from . import evaluation_transient_validity as transient_validity
from .evaluation_transient_artifact import (
    MOISTURE_ERROR,
    SCALAR_ORDER,
    STATE_ORDER,
    STATIC_ORDER,
    TARGET_CRITERION,
    DatasetRole,
    TransientSequenceRecord,
    UnavailableHorizon,
    course_evidence,
    measures_end_h,
    rolling_inventory,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

# A complete stored case with the conditions its practical measures need.
type _MeasuredSource = tuple[transient_contract.StoredTransientCase, domain.drying_measures.CaseConditions]
# One predicted state: its wet fraction, None where it is not finite, whether it holds negative grain water and whether it leaves the bounds.
type _StateRow = tuple[float | None, bool, bool]
_F_SURF_SCALAR_INDEX = SCALAR_ORDER.index("f_surf")
_RHO_BULK_DENSITY_STATIC_INDEX = STATIC_ORDER.index("rho_bu_dry")
_SURFACE_MOISTURE_STATE_INDEX = STATE_ORDER.index("w_surf")
_INTERNAL_MOISTURE_STATE_INDEX = STATE_ORDER.index("w_int")
_TOLERANCE_H = domain.time_axis.TIME_TOLERANCE_H


@dataclass(frozen=True, slots=True)
class TransientEvaluationCase:
    """Hold one stored case on the zero-offset chain of its evaluated model step, with its Source support."""

    case_id: str
    dataset_role: DatasetRole
    time_step_h: float
    step_mode: StepMode
    stored_interval_h: float
    stored_positions: np.ndarray
    physical_times: np.ndarray
    reference_states: np.ndarray
    static_conditioning: np.ndarray
    boundary_conditioning: np.ndarray
    scalar_conditioning: np.ndarray
    last_regular_time_h: float
    exact_stop_time_h: float | None
    horizon_times: np.ndarray  # the chain continued to the last time of the inlet schedule, its own times first
    horizon_boundary: np.ndarray
    metadata: Mapping[str, Any]

    @property
    def transition_count(self) -> int:
        """Return the number of model calls along the chain, none where the case ends before one step."""
        return int(self.reference_states.shape[0] - 1)

    @property
    def evaluation_step(self) -> dict[str, Any]:
        """Return the step evidence every record identity binds."""
        return {"time_step_h": self.time_step_h, "step_mode": self.step_mode, "stored_interval_h": self.stored_interval_h}


@dataclass(frozen=True, slots=True)
class PreparedTransientEvaluationCase:
    """Hold one case and its own copies of its inputs on the inference device."""

    case: TransientEvaluationCase
    horizon_request: inference.TransientPreparedRequest  # the chain continued to the horizon of the network's time input
    reference_states: torch.Tensor
    airflow_source: Literal["comsol_reference", "external"]

    @property
    def request(self) -> inference.TransientPreparedRequest:
        """Return the request over the chain on the reference alone, which refuses a step without a call there."""
        return inference.window_transient_prepared_request(self.horizon_request, origin=0, length=self.case.transition_count)


@dataclass(frozen=True, slots=True)
class TransientRolloutEvaluation:
    """Return sequence records, unsupported horizons, and exact case diagnostics."""

    records: tuple[TransientSequenceRecord, ...]
    unavailable_horizons: tuple[UnavailableHorizon, ...]
    prediction_validity: Mapping[str, Any]
    model_calls: int


@dataclass(frozen=True, slots=True)
class FullAutonomousRollout:
    """Return one full autonomous rollout: states from the initial reference state on, raw increments, availability and timing."""

    predicted: np.ndarray
    scaled_deltas: np.ndarray
    decoded_deltas: np.ndarray
    prediction_available: np.ndarray
    timing: inference.TransientTiming
    final_hidden: object | None


@dataclass(frozen=True, slots=True)
class TransientRolloutBenchmark:
    """Store cold and warmed model and prepared diagnostic-rollout wall clocks."""

    case_id: str
    warmup_passes: int
    repetitions: int
    model_clock: str
    wall_clock: str
    model_calls_per_repetition: int
    cold_model_seconds: float
    cold_prepared_rollout_wall_seconds: float
    warmed_model_seconds: tuple[float, ...]
    warmed_prepared_rollout_wall_seconds: tuple[float, ...]


def assemble_transient_evaluation_case(
    stored: transient_contract.StoredTransientCase,
    *,
    time_step_h: float,
    step_mode: StepMode,
    dataset_role: DatasetRole,
    metadata: Mapping[str, Any],
) -> TransientEvaluationCase:
    """
    Assemble one stored case on the zero-offset chain of the evaluated step.

    The references are the stored states at the chain's positions, the boundary rows come from
    :func:`dataset_contracts_transient.boundary_rows` on the stored schedule, and the stored clock's
    last regular time and exact stop stay the Source support the records are checked against. The horizon
    times and rows repeat the chain's steps up to the last time of the stored schedule, never past it, for a
    prediction that dries later than the reference. The chain of a case that ends before one step holds its initial
    state alone.

    Raises
    ------
    ValueError
        If the role or step mode is unknown, or the step is not a whole multiple of the stored interval.

    """
    if not isinstance(stored, transient_contract.StoredTransientCase):
        message = "Transient Evaluation assembly requires one admitted stored transient case."
        raise TypeError(message)
    if dataset_role not in get_args(DatasetRole) or step_mode not in STEP_MODES:
        message = f"Transient Evaluation needs a role of {list(get_args(DatasetRole))} and a step mode of {list(STEP_MODES)}."
        raise ValueError(message)
    clock = stored.clock
    stride, schedule_end = clock.stride(time_step_h), float(stored.schedule.times_h[-1])
    positions = np.arange(0, clock.count, stride, dtype=np.int64)
    times = np.ascontiguousarray(stored.state_time[positions], dtype=np.float64)
    later = np.arange(positions[-1] + stride, math.floor((schedule_end + _TOLERANCE_H) / clock.interval_h) + 1, stride)
    horizon_times = np.concatenate((times, later * clock.interval_h))
    rows = transient_contract.boundary_rows(stored.schedule, horizon_times[:-1], horizon_times[1:], T_amb=float(stored.T_amb))
    horizon_boundary = np.ascontiguousarray(rows, dtype=np.float32)
    return TransientEvaluationCase(
        case_id=stored.package_case_id,
        dataset_role=dataset_role,
        time_step_h=float(time_step_h),
        step_mode=step_mode,
        stored_interval_h=float(stored.stored_interval_h),
        stored_positions=np.ascontiguousarray(positions, dtype=np.int64),
        physical_times=times,
        reference_states=np.ascontiguousarray(stored.states[positions]),
        static_conditioning=np.ascontiguousarray(stored.static),
        boundary_conditioning=horizon_boundary[: times.size - 1],
        scalar_conditioning=np.ascontiguousarray(stored.scalars),
        last_regular_time_h=float(clock.extent_h),
        exact_stop_time_h=None if stored.exact_stop_time is None else float(stored.exact_stop_time),
        horizon_times=horizon_times,
        horizon_boundary=horizon_boundary,
        metadata=dict(metadata),
    )


def _tensor(value: np.ndarray, *, add_batch: bool = True) -> torch.Tensor:
    """Create one contiguous float32 CPU request tensor."""
    tensor = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
    return tensor.unsqueeze(0) if add_batch else tensor


def horizon_inputs(
    case: TransientEvaluationCase,
    *,
    calls: int,
    airflow_source: Literal["comsol_reference", "external"],
    external_airflow: np.ndarray | None,
) -> dict[str, torch.Tensor | str | None]:
    """Build one exact public-inference request over a case's first ``calls`` steps from its initial reference state."""
    times = case.horizon_times[: calls + 1]
    airflow = None
    if external_airflow is not None:
        admitted_airflow = np.asarray(external_airflow, dtype=np.float32)
        if admitted_airflow.shape != (3, *case.reference_states.shape[-2:]) or not np.isfinite(admitted_airflow).all():
            message = "External airflow must be finite [3,Y,X] evidence on the identical case grid."
            raise ValueError(message)
        airflow = _tensor(admitted_airflow)
    return {
        "state": _tensor(case.reference_states[0]),
        "static": _tensor(case.static_conditioning),
        "boundary": _tensor(case.horizon_boundary[:calls]),
        "scalars": _tensor(case.scalar_conditioning),
        "t_n": _tensor(times[:-1], add_batch=True),
        "t_next": _tensor(times[1:], add_batch=True),
        "dt": _tensor(np.diff(times), add_batch=True),
        "airflow_source": airflow_source,
        "external_airflow": airflow,
    }


def prepare_transient_evaluation_case(
    context: inference.TransientInferenceContext,
    case: TransientEvaluationCase,
    *,
    airflow_source: Literal["comsol_reference", "external"] = "comsol_reference",
    external_airflow: np.ndarray | None = None,
) -> PreparedTransientEvaluationCase:
    """
    Validate and move one complete case once for benchmark and record inference.

    The horizon request holds the calls of the chain, its ``request``, and those after it that fit into the schedule and into the time horizon
    the network was scaled for.
    """
    fitting = int(np.count_nonzero(case.horizon_times[1:] <= context.scaling.regular_horizon + _TOLERANCE_H))
    request = horizon_inputs(
        case,
        calls=max(fitting, case.transition_count),
        airflow_source=airflow_source,
        external_airflow=external_airflow,
    )
    prepared = inference.prepare_transient_request(
        context,
        **cast("dict[str, Any]", request),
        step_h=case.time_step_h,
        step_mode=case.step_mode,
    )
    return PreparedTransientEvaluationCase(
        case=case,
        horizon_request=prepared,
        reference_states=_tensor(case.reference_states).to(device=context.device, dtype=torch.float32, copy=True),
        airflow_source=airflow_source,
    )


def _prepared_evaluation_case(
    context: inference.TransientInferenceContext,
    case: TransientEvaluationCase,
    *,
    prepared_case: PreparedTransientEvaluationCase | None,
    airflow_source: Literal["comsol_reference", "external"],
) -> PreparedTransientEvaluationCase:
    """Prepare a case, or return the given prepared one, which must be of exactly this context, case and airflow policy."""
    if prepared_case is None:
        return prepare_transient_evaluation_case(context, case, airflow_source=airflow_source)
    if prepared_case.case is not case or prepared_case.horizon_request.context is not context or prepared_case.airflow_source != airflow_source:
        message = "Prepared transient case contradicts the requested context, case, or airflow policy."
        raise ValueError(message)
    return prepared_case


def _prepared_request(
    prepared_case: PreparedTransientEvaluationCase,
    *,
    origin: int,
    length: int,
) -> inference.TransientPreparedRequest:
    """Return one zero-copy request window with the exact reference current state."""
    return inference.window_transient_prepared_request(
        prepared_case.request,
        origin=origin,
        length=length,
        state=prepared_case.reference_states[:, origin],
    )


def benchmark_transient_full_rollout(
    context: inference.TransientInferenceContext,
    case: TransientEvaluationCase,
    *,
    airflow_source: Literal["comsol_reference", "external"] = "comsol_reference",
    prepared_case: PreparedTransientEvaluationCase | None = None,
    warmup_passes: int = 1,
    repetitions: int = 3,
) -> TransientRolloutBenchmark:
    """Measure model calls and prepared diagnostic-rollout wall time separately.

    Case materialization, context construction, case preparation and request-window
    construction occur before both clocks. The wall clock covers the complete
    prepared diagnostic rollout, including its non-model operations; it is not
    end-to-end inference latency. Cold and warmed refer to the first and repeated
    prepared rollout invocations, not process or model-loading cold starts.
    External airflow comes with its ``prepared_case``. A case without a call on the
    reference has zero calls and no warmed clocks.
    """
    model_clock = "torch.cuda.Event" if context.device.type == "cuda" else "time.perf_counter"
    if not case.transition_count:
        return TransientRolloutBenchmark(case.case_id, warmup_passes, repetitions, model_clock, "time.perf_counter", 0, 0.0, 0.0, (), ())
    runtime_case = _prepared_evaluation_case(context, case, prepared_case=prepared_case, airflow_source=airflow_source)
    request = _prepared_request(
        runtime_case,
        origin=0,
        length=case.transition_count,
    )

    def invoke() -> tuple[float, float, int]:
        """Run one independent diagnostic request and retain factual clocks/calls."""
        started = perf_counter()
        result = inference.rollout_prepared_transient_autonomous_diagnostic(
            context,
            request,
        )
        elapsed = perf_counter() - started
        model_seconds = float(result.timing.model_seconds)
        model_calls = int(result.timing.model_calls)
        if (
            not math.isfinite(model_seconds)
            or model_seconds < 0.0
            or not math.isfinite(elapsed)
            or elapsed <= 0.0
            or not 1 <= model_calls <= case.transition_count
        ):
            message = "Transient benchmark produced invalid model, wall-clock, or operation evidence."
            raise RuntimeError(message)
        return model_seconds, elapsed, model_calls

    cold_model, cold_wall, cold_calls = invoke()
    observed_calls = [cold_calls]
    for _ in range(warmup_passes):
        _model_seconds, _wall_seconds, model_calls = invoke()
        observed_calls.append(model_calls)
    warmed_model: list[float] = []
    warmed_wall: list[float] = []
    for _ in range(repetitions):
        model_seconds, wall_seconds, model_calls = invoke()
        warmed_model.append(model_seconds)
        warmed_wall.append(wall_seconds)
        observed_calls.append(model_calls)
    if len(set(observed_calls)) != 1:
        message = "Independent transient benchmark repetitions produced inconsistent model-call counts."
        raise RuntimeError(message)
    return TransientRolloutBenchmark(
        case_id=case.case_id,
        warmup_passes=warmup_passes,
        repetitions=repetitions,
        model_clock=model_clock,
        wall_clock="time.perf_counter",
        model_calls_per_repetition=cold_calls,
        cold_model_seconds=cold_model,
        cold_prepared_rollout_wall_seconds=cold_wall,
        warmed_model_seconds=tuple(warmed_model),
        warmed_prepared_rollout_wall_seconds=tuple(warmed_wall),
    )


def _admit_canonical_target_completion(value: Mapping[str, Any], *, expected_limit: float) -> transient_contract.TransientCompletionRecord:
    """Admit the Dataset completion record with the shared validator and bind its limit to the Evaluation request."""
    completion = transient_contract.admit_completion_record(value)
    if not math.isclose(completion.target_wet_fraction_limit, expected_limit, rel_tol=0.0, abs_tol=1.0e-12):
        message = "Canonical reference completion target limit contradicts the Evaluation request."
        raise ValueError(message)
    return completion


def _require_source_stop(case: TransientEvaluationCase, completion: transient_contract.TransientCompletionRecord) -> None:
    """
    Validate the canonical Generation stop against the stored clock, and the chain's regular tail against the step.

    The stop is the exact stop when one is stored, within one stored interval after the last stored regular time, and
    that last regular time otherwise; the chain ends less than one step minus one interval before it.
    """
    regular_end, exact, interval = case.last_regular_time_h, case.exact_stop_time_h, case.stored_interval_h
    expected_stop = regular_end if exact is None else exact
    tail = regular_end - float(case.physical_times[-1])
    if (
        abs(completion.physical_duration_hours - expected_stop) > _TOLERANCE_H
        or (exact is not None and not regular_end < exact <= regular_end + interval + _TOLERANCE_H)
        or not -_TOLERANCE_H <= tail <= case.time_step_h - interval + _TOLERANCE_H
    ):
        message = (
            f"Canonical Generation stop {completion.physical_duration_hours} h of case {case.case_id!r} contradicts its stored clock "
            f"(last regular time {regular_end} h, interval {interval} h, exact stop {exact}) or its chain at {case.time_step_h} h."
        )
        raise ValueError(message)


def _host(states: np.ndarray) -> torch.Tensor:
    """Return host states as a tensor, copied only where torch cannot share them."""
    return torch.from_numpy(np.require(states, requirements=("C", "W")))


@lru_cache(maxsize=1)  # every state of a score has one grid and device
def _judged_values(grid: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Return the values ``[4, Y, X]`` that have to lie within the physical bounds, named by the mask itself: -1 lies outside every bound."""
    outside = transient_validity.prediction_physical_invalid_mask(np.full((1, len(STATE_ORDER), *grid), -1.0))
    return torch.from_numpy(outside[0]).to(device)


def outside_bounds(states: torch.Tensor) -> torch.Tensor:
    """Return which finite states ``[time, 4, Y, X]`` hold a value outside the physical bounds of ``prediction_physical_invalid_mask``."""
    # The bounds are intervals, so the extremes decide, and only they leave the device; each is judged as a grid larger than its corners.
    judged = _judged_values(tuple(states.shape[-2:]), states.device)
    extremes = torch.stack((states.where(judged, math.inf).amin((2, 3)), states.where(judged, -math.inf).amax((2, 3))), dim=1)
    side = 2 * drying.EXCLUDED_CORNER_BLOCK + 1
    grids = np.broadcast_to(extremes.flatten(0, 1).cpu().numpy()[..., None, None], (2 * len(states), len(STATE_ORDER), side, side))
    outside = transient_validity.prediction_physical_invalid_mask(grids).any(axis=(1, 2, 3))
    return torch.from_numpy(outside.reshape(-1, 2).any(axis=1)).to(states.device)


def _grain_water(states: torch.Tensor, scalars: np.ndarray) -> torch.Tensor:
    """Return the signed grain water ``[time, Y, X]`` of ``states`` in float64, negative or non-finite where a prediction is."""
    f_surf = float(scalars[_F_SURF_SCALAR_INDEX])
    if not 0.0 <= f_surf <= 1.0:
        message = "f_surf must lie in [0, 1]."
        raise ValueError(message)
    surface, internal = (states[:, index].double() for index in (_SURFACE_MOISTURE_STATE_INDEX, _INTERNAL_MOISTURE_STATE_INDEX))
    return f_surf * surface + (1.0 - f_surf) * internal


class BedReduction:
    """Reduce the states ``[time, 4, Y, X]`` of one bed to numbers per state, in float64 on the ``device`` the states lie on."""

    def __init__(self, static: np.ndarray, scalars: np.ndarray, device: torch.device | str = "cpu") -> None:
        """Take the dry bulk density and the surface share of the grain water from the conditioning of the case."""
        rho = np.array(static[_RHO_BULK_DENSITY_STATIC_INDEX], dtype=np.float64)
        self.scalars = scalars
        if np.any(rho <= 0.0):
            message = "Packed-bed dry bulk density must be positive on the Evaluation grid."
            raise ValueError(message)
        mass = rho * transient_metrics.trapezoidal_cell_weights(rho.shape)
        self.rho, self.mass = torch.from_numpy(rho).to(device), torch.from_numpy(mass).to(device)
        self.total = self.mass.sum(-1).sum(-1)

    def wet_fractions(self, states: torch.Tensor, target_wet_basis: float) -> torch.Tensor:
        """Return the share of the dry mass above the target per state, NaN for a state that is not finite; negative water lies below the target."""
        dry_basis = (_grain_water(states, self.scalars) / self.rho).clamp(min=0.0)
        wet = dry_basis / (1.0 + dry_basis) > target_wet_basis  # as ``domain.moisture.wet_basis_moisture``, on the device
        # Rows first: a sum over all cells of a single state would depend in its last bit on the number of threads.
        fractions = (wet * self.mass).sum(-1).sum(-1) / self.total
        return fractions.where(states.isfinite().flatten(1).all(1), math.nan)

    def wet_ends(self, states: torch.Tensor, limit: float) -> torch.Tensor:
        """Return the wet end per state in points (:func:`wet_ends`), NaN for a state that is not finite; negative water keeps its sign."""
        ends = wet_ends((_grain_water(states, self.scalars) / self.rho).flatten(1), self.mass.flatten(), limit=limit)
        return ends.where(states.isfinite().flatten(1).all(1), math.nan)


def wet_fraction_series(
    states: np.ndarray,
    *,
    static: np.ndarray,
    scalars: np.ndarray,
    target_wet_basis: float,
) -> np.ndarray:
    """
    Return canonical dry-solid-mass fraction above the local wet-basis target over the full Evaluation grid.

    A cell with negative grain water lies below the target; only a state that is not finite has no fraction (NaN).
    """
    if not 0.0 < target_wet_basis < 1.0:
        message = "target_wet_basis must lie strictly inside (0, 1)."
        raise ValueError(message)
    return BedReduction(static, scalars).wet_fractions(_host(states), target_wet_basis).numpy()


def wet_ends(dry_basis: torch.Tensor, dry_mass: torch.Tensor, *, limit: float) -> torch.Tensor:
    """
    Return the wet end of every bed of a batch in points of wet-basis moisture, from the dry-basis moisture ``[batch, cell]``.

    It is the moisture that at most ``limit``, the target's fraction limit, of the ``dry_mass`` ``[cell]`` exceeds: the 95 % quantile at the
    limit of 5 %, so a bed is dry exactly when it is at the target or below. NaN where a cell is not finite or the wet end has no positive
    total mass.
    """
    ordered, wettest = dry_basis.sort(dim=1, descending=True)  # the dry basis orders the cells as the wet basis does, also without total mass
    through = dry_mass[wettest].cumsum(1)
    exceeding = torch.cat((torch.zeros_like(through[:, :1]), through[:, :-1]), dim=1) / dry_mass.sum()  # the share of the mass in wetter cells
    end = ordered.gather(1, (exceeding <= limit).sum(1, keepdim=True) - 1)[:, 0]
    return torch.where(dry_basis.isfinite().all(1) & (end > -1.0), 100.0 * end / (1.0 + end), math.nan)


def wet_end_points(state: np.ndarray, *, static: np.ndarray, scalars: np.ndarray, limit: float) -> float | None:
    """
    Return the wet end of the bed (:func:`wet_ends`) in one state ``[4, Y, X]`` in points, its cells weighted as in :func:`wet_fraction_series`.

    Negative water keeps its sign. ``None`` where the state is not finite or its wet end has no positive total mass.
    """
    end = float(BedReduction(static, scalars).wet_ends(_host(state[None]), limit))
    return None if math.isnan(end) else end


def _moisture_error(
    states: np.ndarray, hours: np.ndarray, stored: transient_contract.StoredTransientCase, *, target_wet_basis: float, limit: float
) -> dict[str, Any]:
    """Return ``MOISTURE_ERROR`` of a course against its stored reference at every full hour of it, by the functions of the run score."""
    from . import evaluation_scores as scores  # noqa: PLC0415 -- it imports this module

    bed: dict[str, Any] = {"static": stored.static, "scalars": stored.scalars, "limit": limit}
    wet_end = tuple(wet_end_points(stored.states[index], **bed) for index in scores.whole_hours(stored.state_time, stored.clock.extent_h))
    reference = scores.Course(tuple(range(len(wet_end))), wet_end, None)
    course = scores.reduce_course(states, hours, end_h=reference.hours[-1], target_wet_basis=target_wet_basis, **bed)
    row, _hourly = scores.score_case(course, reference)
    return {name: row[name] for name in MOISTURE_ERROR}


def _state_rows(states: np.ndarray, *, static: np.ndarray, scalars: np.ndarray, target_wet_basis: float) -> list[_StateRow]:
    """Return one row per state up to the first non-finite one, whose row has no wet fraction and ends the list."""
    finite = np.asarray(np.isfinite(states).all(axis=(1, 2, 3)))
    kept = len(finite) if finite.all() else int(np.argmin(finite))
    wet = wet_fraction_series(states[:kept], static=static, scalars=scalars, target_wet_basis=target_wet_basis)
    own = _host(states[:kept])
    negative = (_grain_water(own, scalars) < 0.0).flatten(1).any(1)
    rows: list[_StateRow] = list(zip(wet.tolist(), negative.tolist(), outside_bounds(own).tolist(), strict=True))
    return rows if kept == len(finite) else [*rows, (None, False, False)]


def _course_target(rows: Sequence[_StateRow], times: Sequence[float] | np.ndarray, *, calls: int, limit: float) -> dict[str, Any]:
    """Return the predicted target evidence and the course of the states of ``rows`` at ``times``, the reference ending after ``calls`` calls."""
    wet, negative, outside = (list(column) for column in zip(*rows, strict=True))
    hours = [float(time) for time in times[: len(rows)]]
    course = {
        "time_hours": hours,
        "f_wet_dm": wet,
        "outside_bounds_time": next((hour for hour, left in zip(hours[1:], outside[1:], strict=True) if left), None),
        "invalid_state_count": calls - sum(fraction is not None and not left for fraction, _negative, left in rows[1 : calls + 1]),
        "expected_state_count": calls,
    }
    evidence = course_evidence(course, calls=calls, limit=limit)
    crossed = next((index for index, fraction in enumerate(wet) if fraction is not None and fraction <= limit), len(wet))
    mark = evidence["predicted_available"] and any(negative[: crossed + 1])
    return {**evidence, "predicted_negative_water": mark, "predicted_course": course}


def predicted_target_evidence(
    predicted: np.ndarray,
    times: np.ndarray,
    *,
    static: np.ndarray,
    scalars: np.ndarray,
    target_wet_basis: float,
    target_fraction_limit: float,
) -> dict[str, Any]:
    """
    Classify predicted states at ``times`` (the origin first) against the target, on exactly these samples.

    The predicted time to target is ``domain.time_axis.first_crossing`` of the wet fraction at the given times through
    ``target_fraction_limit``, the rule of the Dataset reference; its final gap and final time are those of the last
    given time. ``predicted_negative_water`` marks a prediction with negative grain water in any cell of a state up to the
    crossing (its later bracketing sample included), or of any given state without one. A prediction with a non-finite
    value at any given time has no final gap and final time, and without a crossing before it is unavailable with that reason.
    ``predicted_course`` holds the times and wet fractions up to the first non-finite state, whose fraction is ``None``, the first
    time after the origin with a value outside the physical bounds, and how many of the states expected after the origin are
    invalid: outside these bounds, not finite or, after the first non-finite one, missing.
    """
    if not 0.0 < target_fraction_limit < 1.0:
        message = "target_fraction_limit must lie strictly inside (0, 1)."
        raise ValueError(message)
    rows = _state_rows(predicted, static=static, scalars=scalars, target_wet_basis=target_wet_basis)
    return _course_target(rows, times, calls=len(times) - 1, limit=target_fraction_limit)


def roll_window(
    prepared_case: PreparedTransientEvaluationCase, *, origin: int, calls: int, state: torch.Tensor, hidden: object | None
) -> inference.TransientRolloutResult:
    """Run ``calls`` autonomous calls from chain index ``origin``, also past the reference, up to the first non-finite state."""
    request = inference.window_transient_prepared_request(prepared_case.horizon_request, origin=origin, length=calls, state=state)
    return inference.rollout_prepared_transient_autonomous_diagnostic(request.context, request, initial_hidden=hidden)


def batch_request(
    context: inference.TransientInferenceContext,
    starts: Sequence[transient_contract.StoredTransientCase],
    airflows: Sequence[np.ndarray | None],
    *,
    step_h: float,
    horizon_h: float,
) -> tuple[inference.TransientPreparedRequest, list[np.ndarray]]:
    """
    Return one request of a trained step over cases that begin in the first states of ``starts``, and the times of each case.

    A case ends with its schedule or at ``horizon_h``; one with a shorter schedule repeats its last inlet up to the end of the batch, and its
    states after its own times mean nothing. An airflow ``None``, then for all cases, takes COMSOL's.
    """
    chains = [
        assemble_transient_evaluation_case(start, time_step_h=step_h, step_mode="trained_step", dataset_role="id", metadata={}) for start in starts
    ]
    times = [chain.horizon_times[chain.horizon_times <= horizon_h + _TOLERANCE_H] for chain in chains]
    longest = max(times, key=len)
    parts: list[dict[str, Any]] = []
    for chain, airflow in zip(chains, airflows, strict=True):
        rows = chain.horizon_boundary
        padded = np.concatenate((rows, np.repeat(rows[-1:], max(0, len(longest) - 1 - len(rows)), axis=0)))
        source: Literal["comsol_reference", "external"] = "comsol_reference" if airflow is None else "external"
        chain = replace(chain, horizon_times=longest, horizon_boundary=padded)  # noqa: PLW2901 -- the padded chain takes its place
        parts.append(horizon_inputs(chain, calls=len(longest) - 1, airflow_source=source, external_airflow=airflow))
    batch: dict[str, Any] = {name: torch.cat([part[name] for part in parts]) if torch.is_tensor(value) else value for name, value in parts[0].items()}
    return inference.prepare_transient_request(context, **batch, step_h=step_h), times


def roll_batch(
    context: inference.TransientInferenceContext, request: inference.TransientPreparedRequest, *, block: int, reset_every: int | None = None
) -> Iterator[torch.Tensor]:
    """
    Roll a batch out autonomously and yield its states ``[case, time, 4, Y, X]`` after every ``block`` of calls.

    The hidden state is dropped before every whole multiple of ``reset_every`` calls, where a block ends too. A request refuses the whole
    batch for one non-finite state, so a lost case goes on from its last finite one; its later states mean nothing.
    """
    state, hidden, origin, span = request.state, None, 0, reset_every or request.length
    while origin < request.length:
        stop = min(origin + block, origin - origin % span + span, request.length)
        window = inference.window_transient_prepared_request(request, origin=origin, length=stop - origin, state=state)
        result = inference.rollout_prepared_transient_autonomous_diagnostic(context, window, initial_hidden=hidden if origin % span else None)
        yield result.states
        last, hidden, origin = result.states[:, -1], result.final_hidden, stop
        state = torch.where(last.isfinite().flatten(1).all(1).view(-1, 1, 1, 1), last, state)
        del result  # its raw outputs would take room beside the next block


def predict_to_target(
    full: FullAutonomousRollout,
    times: np.ndarray,
    calls: Iterable[tuple[PreparedTransientEvaluationCase, int, bool]],
    *,
    stored: transient_contract.StoredTransientCase,
    target_wet_basis: float,
    target_fraction_limit: float,
    conditions: domain.drying_measures.CaseConditions,
) -> tuple[dict[str, Any], dict[str, float | None] | None]:
    """
    Continue a full autonomous rollout after the end of its reference until the prediction ends by itself, and evaluate its course.

    A finite prediction goes on from its last state and hidden state, one call at a time, until it has reached the target and has a
    state at or after the last full hour of the reference, turns non-finite or has no step left.

    Parameters
    ----------
    full : FullAutonomousRollout
        Rollout over the reference.
    times : numpy.ndarray
        Times of its states in h, the origin first.
    calls : Iterable[tuple[PreparedTransientEvaluationCase, int, bool]]
        Steps after ``times``: the prepared case of the step, the chain index it starts at and whether it starts without a
        hidden state.
    stored : StoredTransientCase
        Complete stored case, the reference of the moisture error.
    target_wet_basis, target_fraction_limit : float
        Target moisture and the limit of the dry-mass fraction above it.
    conditions : domain.drying_measures.CaseConditions
        Inlet air, airflow and bed of the case for its practical measures.

    Returns
    -------
    tuple[dict[str, Any], dict[str, float | None] | None]
        The predicted target evidence as :func:`predicted_target_evidence` gives it, but of the whole course up to the prediction's own
        end, with its ``moisture_error``; only its final gap and final time stay those of the last of ``times``, where the prediction is
        compared with the reference, whatever follows. Then the practical measures up to the drying time or that end, ``None`` for a
        prediction that turned non-finite before it reached the target.

    """
    bed: dict[str, Any] = {"static": stored.static, "scalars": stored.scalars, "target_wet_basis": target_wet_basis}
    states, hours, hidden = list(full.predicted), list(times), full.final_hidden
    rows, last_hour = _state_rows(full.predicted, **bed), math.floor(stored.clock.extent_h + _TOLERANCE_H)
    for prepared_case, origin, fresh in calls:
        fractions = [wet for wet, _negative, _outside in rows if wet is not None]
        if len(fractions) < len(rows) or (min(fractions) <= target_fraction_limit and hours[-1] >= last_hour - _TOLERANCE_H):
            break
        state = torch.from_numpy(states[-1][None]).to(prepared_case.horizon_request.context.device)
        result = roll_window(prepared_case, origin=origin, calls=1, state=state, hidden=None if fresh else hidden)
        hidden = result.final_hidden
        states.append(result.states[0, 0].cpu().numpy())
        hours.append(prepared_case.case.horizon_times[origin + 1])
        rows += _state_rows(states[-1][None], **bed)
    clock = np.asarray(hours, dtype=np.float64)
    error = _moisture_error(np.stack(states), clock, stored, target_wet_basis=target_wet_basis, limit=target_fraction_limit)
    target = {**_course_target(rows, hours, calls=len(times) - 1, limit=target_fraction_limit), "moisture_error": error}
    if not target["predicted_available"]:
        return target, None
    return target, domain.drying_measures.case_measures(states, clock, conditions, end_h=measures_end_h(target, "predicted"))


def _target_evidence(
    predicted_evidence: Mapping[str, Any],
    *,
    target_wet_basis: float,
    target_fraction_limit: float,
    reference_completion: transient_contract.TransientCompletionRecord | None,
) -> dict[str, Any]:
    """Join the canonical-reference and the prediction's target evidence; only a full rollout's holds a predicted course."""
    if reference_completion is None:
        reference = {
            "reference_evidence_scope": "unavailable_partial_interval",
            "reference_available": False,
            "reference_unavailable_reason": "canonical_completed_case_target_unavailable_for_partial_interval",
            "reference_reached": False,
            "reference_time_to_target": None,
            "reference_censored": False,
            "reference_final_gap": None,
            "reference_final_time": None,
        }
    else:
        reference = {
            "reference_evidence_scope": "canonical_completed_case",
            "reference_available": True,
            "reference_unavailable_reason": None,
            "reference_reached": reference_completion.target_reached,
            "reference_time_to_target": reference_completion.time_to_target_hours,
            "reference_censored": reference_completion.right_censored,
            "reference_final_gap": reference_completion.final_wet_fraction - reference_completion.target_wet_fraction_limit,
            "reference_final_time": reference_completion.physical_duration_hours,
        }
    return {
        "criterion": TARGET_CRITERION,
        "limit": float(target_fraction_limit),
        "target_moisture_wb": float(target_wet_basis),
        **reference,
        "measures": None,
        "moisture_error": None,
        **predicted_evidence,
    }


def _reference_measures(source: _MeasuredSource, completion: transient_contract.TransientCompletionRecord) -> dict[str, float | None]:
    """Return the practical measures of the stored reference over every state and the exact stop, up to its time to target, else its stop."""
    stored, conditions = source
    states, hours = list(stored.states), stored.state_time
    if stored.exact_stop_time is not None and stored.exact_stop_state is not None:
        states, hours = [*states, stored.exact_stop_state], np.append(hours, stored.exact_stop_time)
    end = completion.physical_duration_hours if completion.time_to_target_hours is None else completion.time_to_target_hours
    return domain.drying_measures.case_measures(states, hours, conditions, end_h=end)


def _record(
    *,
    case: TransientEvaluationCase,
    mode: Literal["teacher_forced_one_step", "autonomous_full", "rolling_origin"],
    origin: int,
    requested_horizon: float | Literal["full"],
    predicted: np.ndarray,
    scaled_model_outputs: np.ndarray,
    decoded_physical_increments: np.ndarray,
    prediction_available: np.ndarray,
    identity: Mapping[str, Any],
    timing: Mapping[str, Any],
    target_wet_basis: float,
    target_fraction_limit: float,
    reference_completion: transient_contract.TransientCompletionRecord | None,
    own_course: Mapping[str, Any] | None = None,
) -> TransientSequenceRecord:
    """
    Construct one artifact record, which the stager checks when it writes it.

    ``own_course`` is the predicted evidence of a full rollout, with its moisture error and the measures of both sides.
    """
    carries_completion = mode == "autonomous_full" and origin == 0 and requested_horizon == "full"
    if carries_completion is not (reference_completion is not None):
        message = "Only the full-autonomous record may carry canonical completed-case target evidence."
        raise ValueError(message)
    length = int(predicted.shape[0] - 1)
    stop = origin + length
    reference = np.ascontiguousarray(case.reference_states[origin : stop + 1])
    times = np.ascontiguousarray(case.physical_times[origin : stop + 1])
    state_outputs = np.ascontiguousarray(predicted[1:], dtype=np.float32)
    scaled_outputs = np.ascontiguousarray(scaled_model_outputs, dtype=np.float32)
    decoded_increments = np.ascontiguousarray(
        decoded_physical_increments,
        dtype=np.float32,
    )
    available = np.ascontiguousarray(prediction_available, dtype=bool)
    prediction_validity = transient_validity.build_prediction_validity(
        scaled_model_outputs=scaled_outputs,
        decoded_physical_increments=decoded_increments,
        reconstructed_states=state_outputs,
        prediction_available=available,
        physical_times=times,
        mode=mode,
        origin_index=origin,
    )
    predicted_evidence = own_course or {
        **predicted_target_evidence(
            predicted,
            times,
            static=case.static_conditioning,
            scalars=case.scalar_conditioning,
            target_wet_basis=target_wet_basis,
            target_fraction_limit=target_fraction_limit,
        ),
        "predicted_course": None,
    }
    target = _target_evidence(
        predicted_evidence, target_wet_basis=target_wet_basis, target_fraction_limit=target_fraction_limit, reference_completion=reference_completion
    )
    computed_mask = available[:, None, None, None]
    prediction_nonfinite = (~np.isfinite(state_outputs)) & computed_mask
    prediction_physical_invalid = transient_validity.prediction_physical_invalid_mask(predicted)[1:] & computed_mask
    return TransientSequenceRecord(
        mode=mode,
        case_id=case.case_id,
        dataset_role=case.dataset_role,
        origin_index=origin,
        requested_horizon=requested_horizon,
        available_horizon=length,
        trajectory_length=case.transition_count + 1,
        last_regular_time_h=case.last_regular_time_h,
        physical_times=times,
        stored_positions=np.ascontiguousarray(case.stored_positions[origin : stop + 1]),
        reference_states=reference,
        predicted_states=np.ascontiguousarray(predicted, dtype=np.float32),
        reference_increments=np.diff(reference, axis=0),
        predicted_increments=decoded_increments,
        scaled_model_outputs=scaled_outputs,
        prediction_available=available,
        prediction_nonfinite_mask=prediction_nonfinite,
        prediction_physical_invalid_mask=prediction_physical_invalid,
        prediction_validity=prediction_validity,
        temporal_mask=np.ones(length + 1, dtype=bool),
        static_conditioning=case.static_conditioning,
        boundary_conditioning=case.boundary_conditioning[origin:stop],
        scalar_conditioning=case.scalar_conditioning,
        identity=identity,
        target=target,
        timing=timing,
        exclusion={"excluded": False, "reason": None},
    )


def start_alone(prepared_case: PreparedTransientEvaluationCase) -> FullAutonomousRollout:
    """Return the rollout over a reference that ends before the first model call: the initial state, no increment and no model time."""
    case, device = prepared_case.case, str(prepared_case.horizon_request.context.device)
    none = np.empty((0, *case.reference_states.shape[1:]), dtype=np.float32)
    timing = inference.TransientTiming(0.0, device, "float32", "autonomous_rollout", 0, case.time_step_h, case.step_mode)
    return FullAutonomousRollout(case.reference_states[:1], none, none, np.empty(0, dtype=bool), timing, None)


def rollout_full_autonomous(
    context: inference.TransientInferenceContext,
    prepared_case: PreparedTransientEvaluationCase,
) -> FullAutonomousRollout:
    """Roll one prepared case autonomously from its initial reference state over all its transitions, if any, on its airflow policy."""
    case = prepared_case.case
    if not case.transition_count:
        return start_alone(prepared_case)
    result = inference.rollout_prepared_transient_autonomous_diagnostic(
        context,
        _prepared_request(prepared_case, origin=0, length=case.transition_count),
    )
    return FullAutonomousRollout(
        predicted=np.concatenate((case.reference_states[0:1], result.states.detach().cpu().numpy()[0]), axis=0),
        scaled_deltas=result.scaled_deltas.detach().cpu().numpy()[0],
        decoded_deltas=result.decoded_deltas.detach().cpu().numpy()[0],
        prediction_available=result.prediction_available.detach().cpu().numpy()[0],
        timing=result.timing,
        final_hidden=result.final_hidden,
    )


def _one_step_records(
    context: inference.TransientInferenceContext, prepared_case: PreparedTransientEvaluationCase, *, origins: Sequence[int], **shared: Any
) -> tuple[list[TransientSequenceRecord], Mapping[int, object | None]]:
    """Return the record of every one-step prediction from its reference state and the hidden state built up to each of ``origins``."""
    case = prepared_case.case
    warm = inference.teacher_forced_prepared_transient_diagnostic(
        context,
        _prepared_request(prepared_case, origin=0, length=case.transition_count),
        reference_states=prepared_case.reference_states[:, : case.transition_count],
        capture=origins if model_factory.carries_hidden_state(context.model_kind) else (),
    )
    states, scaled, decoded = (values.detach().cpu().numpy()[0] for values in (warm.next_states, warm.scaled_deltas, warm.decoded_deltas))
    timing = {"kind": "model_only_public_inference", "model_calls": 1, "device": warm.timing.device, "precision": warm.timing.precision}
    records = [
        _record(
            case=case,
            mode="teacher_forced_one_step",
            origin=origin,
            requested_horizon=case.time_step_h,
            predicted=np.concatenate((case.reference_states[origin : origin + 1], states[origin : origin + 1]), axis=0),
            scaled_model_outputs=scaled[origin : origin + 1],
            decoded_physical_increments=decoded[origin : origin + 1],
            prediction_available=np.ones(1, dtype=bool),
            timing={**timing, "seconds": seconds},
            reference_completion=None,
            **shared,
        )
        for origin, seconds in enumerate(warm.step_seconds)
    ]
    return records, warm.captured_hidden


def evaluate_transient_case(
    context: inference.TransientInferenceContext,
    case: TransientEvaluationCase,
    *,
    source: _MeasuredSource,
    identity: Mapping[str, Any],
    reference_completion: Mapping[str, Any],
    target_wet_basis: float,
    target_fraction_limit: float,
    airflow_source: Literal["comsol_reference", "external"] = "comsol_reference",
    prepared_case: PreparedTransientEvaluationCase | None = None,
) -> TransientRolloutEvaluation:
    """
    Evaluate all required modes of one case at its evaluated step.

    One teacher-forced pass predicts every one-step record from its reference
    state. For a recurrent model this pass also builds the hidden state over the reference
    prefix, so each one-step record and each rolling origin starts from the
    state the model reaches on the true trajectory up to that origin; the
    autonomous full rollout starts from the model's own initial state. Rolling
    origins and fixed horizons follow :func:`evaluation_transient_artifact.rolling_inventory`.
    The full rollout also carries the drying time of the prediction's own course (:func:`predict_to_target`) and the practical
    measures (``domain.drying_measures``) of the prediction and of the reference: ``source`` is the complete stored case the
    chain was assembled from, with its conditions. ``model_calls`` and every timing count the reference extent alone.
    External airflow comes with its ``prepared_case``.
    """
    canonical_completion = _admit_canonical_target_completion(
        reference_completion,
        expected_limit=target_fraction_limit,
    )
    _require_source_stop(case, canonical_completion)
    admitted_identity = dict(identity)
    if (
        admitted_identity.get("case_id") != case.case_id
        or admitted_identity.get("dataset_role") != case.dataset_role
        or admitted_identity.get("evaluation_step") != case.evaluation_step
    ):
        message = "Rollout identity must bind the exact case, Dataset role and evaluated step."
        raise ValueError(message)
    if admitted_identity.get("model_kind") != context.model_kind or admitted_identity.get("inference_airflow_source") != airflow_source:
        message = "Rollout identity contradicts the admitted model or airflow policy."
        raise ValueError(message)
    runtime_case = _prepared_evaluation_case(context, case, prepared_case=prepared_case, airflow_source=airflow_source)

    available, unavailable = rolling_inventory(
        case_id=case.case_id,
        dataset_role=case.dataset_role,
        evaluation_step=case.evaluation_step,
        trajectory_length=case.transition_count + 1,
        last_regular_time_h=case.last_regular_time_h,
    )
    origins = tuple(dict.fromkeys(ordinal for ordinal, _horizon, _calls in available))
    shared: dict[str, Any] = {
        "identity": admitted_identity,
        "target_wet_basis": target_wet_basis,
        "target_fraction_limit": target_fraction_limit,
    }
    records, hidden = _one_step_records(context, runtime_case, origins=origins, **shared) if case.transition_count else ([], {})

    full = rollout_full_autonomous(context, runtime_case)
    evidence, measures = predict_to_target(
        full,
        case.physical_times,
        ((runtime_case, index, False) for index in range(case.transition_count, runtime_case.horizon_request.length)),
        stored=source[0],
        target_wet_basis=target_wet_basis,
        target_fraction_limit=target_fraction_limit,
        conditions=source[1],
    )
    sides = {"reference": _reference_measures(source, canonical_completion), "predicted": measures}
    records.append(
        _record(
            case=case,
            mode="autonomous_full",
            origin=0,
            requested_horizon="full",
            predicted=full.predicted,
            scaled_model_outputs=full.scaled_deltas,
            decoded_physical_increments=full.decoded_deltas,
            prediction_available=full.prediction_available,
            timing={
                "kind": "model_only_public_inference",
                "seconds": full.timing.model_seconds,
                "model_calls": full.timing.model_calls,
                "device": full.timing.device,
                "precision": full.timing.precision,
            },
            reference_completion=canonical_completion,
            own_course={**evidence, "measures": sides},
            **shared,
        )
    )

    for origin in origins:
        remaining = case.transition_count - origin
        origin_request = _prepared_request(
            runtime_case,
            origin=origin,
            length=remaining,
        )
        origin_result = inference.rollout_prepared_transient_autonomous_diagnostic(
            context,
            origin_request,
            initial_hidden=hidden.get(origin),
        )
        origin_predicted = np.concatenate(
            (
                case.reference_states[origin : origin + 1],
                origin_result.states.detach().cpu().numpy()[0],
            ),
            axis=0,
        )
        origin_scaled = origin_result.scaled_deltas.detach().cpu().numpy()[0]
        origin_decoded = origin_result.decoded_deltas.detach().cpu().numpy()[0]
        origin_available = origin_result.prediction_available.detach().cpu().numpy()[0]
        for ordinal, horizon, calls in available:
            if ordinal != origin or horizon == "full":
                continue
            records.append(
                _record(
                    case=case,
                    mode="rolling_origin",
                    origin=origin,
                    requested_horizon=horizon,
                    predicted=origin_predicted[: calls + 1],
                    scaled_model_outputs=origin_scaled[:calls],
                    decoded_physical_increments=origin_decoded[:calls],
                    prediction_available=origin_available[:calls],
                    timing={
                        "kind": "shared_origin_rollout_prefix",
                        "seconds": None,
                        "model_calls": int(origin_available[:calls].sum()),
                        "device": origin_result.timing.device,
                        "precision": origin_result.timing.precision,
                        "source_full_request_seconds": origin_result.timing.model_seconds,
                        "source_full_request_model_calls": origin_result.timing.model_calls,
                    },
                    reference_completion=None,
                    **shared,
                )
            )
        records.append(
            _record(
                case=case,
                mode="rolling_origin",
                origin=origin,
                requested_horizon="full",
                predicted=origin_predicted,
                scaled_model_outputs=origin_scaled,
                decoded_physical_increments=origin_decoded,
                prediction_available=origin_available,
                timing={
                    "kind": "model_only_public_inference",
                    "seconds": origin_result.timing.model_seconds,
                    "model_calls": origin_result.timing.model_calls,
                    "device": origin_result.timing.device,
                    "precision": origin_result.timing.precision,
                },
                reference_completion=None,
                **shared,
            )
        )
    unique_chains = tuple(record for record in records if record.mode != "rolling_origin" or record.requested_horizon == "full")
    prediction_validity = transient_validity.aggregate_case_prediction_validity(
        case_id=case.case_id,
        records=tuple(record.prediction_validity for record in unique_chains),
    )
    model_calls = sum(int(record.timing["model_calls"]) for record in unique_chains)
    return TransientRolloutEvaluation(
        records=tuple(records),
        unavailable_horizons=unavailable,
        prediction_validity=prediction_validity,
        model_calls=model_calls,
    )
