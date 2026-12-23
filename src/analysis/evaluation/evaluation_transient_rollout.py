"""Orchestrate transient-drying Evaluation through the public inference service.

Responsibilities:
  - Assemble one stored case on the zero-offset chain of the evaluated model step, its boundary rows from the shared
    contract function
  - Evaluate teacher-forced, autonomous and rolling-origin requests at that step, origins and horizons in hours
  - Roll one prepared case autonomously over its full chain, on COMSOL or external airflow, for Evaluation and condition C
  - Build validated sequence records and truthful unavailable origin and horizon evidence
  - Classify predicted target evidence on given samples, the native chain of a record or the common times of a
    cross-step comparison, with the first-crossing rule the Dataset reference uses
  - Admit the reference completion record with the Dataset's shared validator and carry it, exact as persisted, as the
    full rollout's reference target evidence
  - Benchmark bounded full rollouts and validate the canonical Source stop against the stored clock

Design principles:
  - Each autonomous request resets from its explicit reference origin
  - Physical time, conditioning and reference trajectories remain case-bound
  - Reference states are the stored states at the chain's positions, never reconstructed from increments
  - A regular tail after the last chain position is support loss of the step, distinct from the exact stop
  - Generation-admitted target evidence remains distinct from prediction diagnostics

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
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

import numpy as np
import torch

from src import domain
from src.analysis.artifacts.analysis_artifact_plan import STEP_MODES, StepMode
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.learning.inference import learning_inference_transient as inference
from src.learning.models import learning_models_factory as model_factory

from . import evaluation_prediction_validity as validity_contract
from . import evaluation_transient_metrics as transient_metrics
from . import evaluation_transient_validity as transient_validity
from .evaluation_transient_artifact import (
    SCALAR_ORDER,
    STATE_ORDER,
    STATIC_ORDER,
    TARGET_CRITERION,
    DatasetRole,
    TransientSequenceRecord,
    UnavailableHorizon,
    rolling_inventory,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

_MAX_BENCHMARK_REPETITIONS = 32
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
    metadata: Mapping[str, Any]

    @property
    def transition_count(self) -> int:
        """Return the number of model calls along the chain."""
        return int(self.reference_states.shape[0] - 1)

    @property
    def evaluation_step(self) -> dict[str, Any]:
        """Return the step evidence every record identity binds."""
        return {"time_step_h": self.time_step_h, "step_mode": self.step_mode, "stored_interval_h": self.stored_interval_h}


@dataclass(frozen=True, slots=True)
class PreparedTransientEvaluationCase:
    """Hold one case and its immutable inputs on the inference device."""

    case: TransientEvaluationCase
    request: inference.TransientPreparedRequest
    reference_states: torch.Tensor
    _reference_states_version: int
    airflow_source: Literal["comsol_reference", "external"]
    external_airflow: np.ndarray | None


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
    last regular time and exact stop stay the Source support the records are checked against.

    Raises
    ------
    ValueError
        If the role or step mode is unknown, the step is not a whole multiple of the stored interval, or
        the case has no transition at the step.

    """
    if not isinstance(stored, transient_contract.StoredTransientCase):
        message = "Transient Evaluation assembly requires one admitted stored transient case."
        raise TypeError(message)
    if dataset_role not in get_args(DatasetRole) or step_mode not in STEP_MODES:
        message = f"Transient Evaluation needs a role of {list(get_args(DatasetRole))} and a step mode of {list(STEP_MODES)}."
        raise ValueError(message)
    clock = stored.clock
    chains = clock.chains(time_step_h)
    if not chains:
        message = f"Stored case {stored.package_case_id!r} ends at {clock.extent_h} h, before one model step of {time_step_h} h."
        raise ValueError(message)
    positions = chains[0]
    times = np.ascontiguousarray(stored.state_time[positions], dtype=np.float64)
    boundary = transient_contract.boundary_rows(stored.schedule, times[:-1], times[1:], T_amb=float(stored.T_amb))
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
        boundary_conditioning=np.ascontiguousarray(boundary, dtype=np.float32),
        scalar_conditioning=np.ascontiguousarray(stored.scalars),
        last_regular_time_h=float(clock.extent_h),
        exact_stop_time_h=None if stored.exact_stop_time is None else float(stored.exact_stop_time),
        metadata=dict(metadata),
    )


def _tensor(value: np.ndarray, *, add_batch: bool = True) -> torch.Tensor:
    """Create one contiguous float32 CPU request tensor."""
    tensor = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
    return tensor.unsqueeze(0) if add_batch else tensor


def _request(
    case: TransientEvaluationCase,
    *,
    origin: int,
    length: int,
    state: np.ndarray,
    airflow_source: Literal["comsol_reference", "external"],
    external_airflow: np.ndarray | None,
) -> dict[str, torch.Tensor | str | None]:
    """Build one exact public-inference request over a case-local interval."""
    stop = origin + length
    airflow = None
    if external_airflow is not None:
        admitted_airflow = np.asarray(external_airflow, dtype=np.float32)
        if admitted_airflow.shape != (3, *case.reference_states.shape[-2:]) or not np.isfinite(admitted_airflow).all():
            message = "External airflow must be finite [3,Y,X] evidence on the identical case grid."
            raise ValueError(message)
        airflow = _tensor(admitted_airflow)
    return {
        "state": _tensor(state),
        "static": _tensor(case.static_conditioning),
        "boundary": _tensor(case.boundary_conditioning[origin:stop]),
        "scalars": _tensor(case.scalar_conditioning),
        "t_n": _tensor(case.physical_times[origin:stop], add_batch=True),
        "t_next": _tensor(case.physical_times[origin + 1 : stop + 1], add_batch=True),
        "dt": _tensor(np.diff(case.physical_times[origin : stop + 1]), add_batch=True),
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
    """Validate and move one complete case once for benchmark and record inference."""
    if not isinstance(context, inference.TransientInferenceContext) or not isinstance(
        case,
        TransientEvaluationCase,
    ):
        message = "Transient preparation requires admitted inference context and case evidence."
        raise TypeError(message)
    request = _request(
        case,
        origin=0,
        length=case.transition_count,
        state=case.reference_states[0],
        airflow_source=airflow_source,
        external_airflow=external_airflow,
    )
    prepared = inference.prepare_transient_request(
        context,
        **cast("dict[str, Any]", request),
        step_h=case.time_step_h,
        step_mode=case.step_mode,
    )
    reference_states = _tensor(case.reference_states).to(
        device=context.device,
        dtype=torch.float32,
        copy=True,
    )
    admitted_airflow = None if external_airflow is None else np.array(external_airflow, dtype=np.float32, copy=True, order="C")
    return PreparedTransientEvaluationCase(
        case=case,
        request=prepared,
        reference_states=reference_states,
        _reference_states_version=reference_states._version,  # noqa: SLF001 -- PyTorch mutation evidence
        airflow_source=airflow_source,
        external_airflow=admitted_airflow,
    )


def _prepared_evaluation_case(
    context: inference.TransientInferenceContext,
    case: TransientEvaluationCase,
    *,
    prepared_case: PreparedTransientEvaluationCase | None,
    airflow_source: Literal["comsol_reference", "external"],
    external_airflow: np.ndarray | None,
) -> PreparedTransientEvaluationCase:
    """Create or admit one exact reusable case-runtime binding."""
    if prepared_case is None:
        return prepare_transient_evaluation_case(
            context,
            case,
            airflow_source=airflow_source,
            external_airflow=external_airflow,
        )
    if (
        not isinstance(prepared_case, PreparedTransientEvaluationCase)
        or prepared_case.case is not case
        or prepared_case.request.context is not context
        or prepared_case.airflow_source != airflow_source
    ):
        message = "Prepared transient case contradicts the requested context, case, or airflow policy."
        raise ValueError(message)
    if prepared_case.reference_states.device != context.device or prepared_case.reference_states.dtype != torch.float32:
        message = "Prepared transient reference-state placement drifted from its inference context."
        raise RuntimeError(message)
    if prepared_case.reference_states._version != prepared_case._reference_states_version:  # noqa: SLF001 -- owned mutation evidence
        message = "Prepared transient reference states were mutated after strict admission."
        raise RuntimeError(message)
    admitted_airflow = prepared_case.external_airflow
    if external_airflow is not None:
        candidate = np.asarray(external_airflow, dtype=np.float32)
        if admitted_airflow is None or not np.array_equal(candidate, admitted_airflow):
            message = "Prepared transient case contradicts external airflow evidence."
            raise ValueError(message)
    elif airflow_source == "external" and admitted_airflow is None:
        message = "Prepared external-airflow case lacks its airflow evidence."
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
    external_airflow: np.ndarray | None = None,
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
    """
    if not isinstance(context, inference.TransientInferenceContext) or not isinstance(case, TransientEvaluationCase):
        message = "Transient benchmark requires admitted inference context and case evidence."
        raise TypeError(message)
    if (
        isinstance(warmup_passes, bool)
        or not isinstance(warmup_passes, int)
        or warmup_passes < 0
        or isinstance(repetitions, bool)
        or not isinstance(repetitions, int)
        or not 1 <= repetitions <= _MAX_BENCHMARK_REPETITIONS
    ):
        message = "Transient benchmark requires non-negative warmup and 1..32 warmed repetitions."
        raise ValueError(message)
    runtime_case = _prepared_evaluation_case(
        context,
        case,
        prepared_case=prepared_case,
        airflow_source=airflow_source,
        external_airflow=external_airflow,
    )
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
        model_clock=("torch.cuda.Event" if context.device.type == "cuda" else "time.perf_counter"),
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


def _grain_water(states: np.ndarray, scalars: np.ndarray) -> np.ndarray:
    """Return the signed grain water ``[time, Y, X]`` of ``states``, negative or non-finite where a prediction is."""
    f_surf = float(scalars[_F_SURF_SCALAR_INDEX])
    if not 0.0 <= f_surf <= 1.0:
        message = "f_surf must lie in [0, 1]."
        raise ValueError(message)
    surface, internal = (np.asarray(states[:, index], dtype=np.float64) for index in (_SURFACE_MOISTURE_STATE_INDEX, _INTERNAL_MOISTURE_STATE_INDEX))
    return f_surf * surface + (1.0 - f_surf) * internal


def wet_fraction_series(
    states: np.ndarray,
    *,
    static: np.ndarray,
    scalars: np.ndarray,
    target_wet_basis: float,
) -> np.ndarray:
    """
    Return canonical dry-solid-mass fraction above the local wet-basis target over the full Evaluation grid.

    A cell with negative grain water lies below the target; only a state with non-finite grain water has no fraction (NaN).
    """
    if not 0.0 < target_wet_basis < 1.0:
        message = "target_wet_basis must lie strictly inside (0, 1)."
        raise ValueError(message)
    rho = np.asarray(static[_RHO_BULK_DENSITY_STATIC_INDEX], dtype=np.float64)
    if np.any(rho <= 0.0):
        message = "Packed-bed dry bulk density must be positive on the Evaluation grid."
        raise ValueError(message)
    cell_weights = transient_metrics.trapezoidal_cell_weights(rho.shape)
    values: list[float] = []
    dry_total = float(np.sum(rho * cell_weights, dtype=np.float64))
    for w_gr in _grain_water(states, scalars):
        if not bool(np.isfinite(w_gr).all()):
            values.append(math.nan)
            continue
        wet = w_gr >= 0.0
        wet[wet] = domain.moisture.wet_basis_moisture(w_gr[wet], rho[wet]) > target_wet_basis
        wet_dry_mass = float(np.sum(rho[wet] * cell_weights[wet], dtype=np.float64))
        values.append(wet_dry_mass / dry_total)
    return np.asarray(values, dtype=np.float64)


def unavailable_predicted_target_evidence(reason: str) -> dict[str, Any]:
    """Return the predicted target evidence of a prediction that cannot be classified, with ``reason``."""
    return {
        "predicted_available": False,
        "predicted_unavailable_reason": reason,
        "predicted_reached": False,
        "predicted_time_to_target": None,
        "predicted_censored": False,
        "predicted_final_gap": None,
        "predicted_final_time": None,
        "predicted_negative_water": False,
    }


def predicted_target_evidence(
    predicted: np.ndarray,
    times: np.ndarray,
    *,
    static: np.ndarray,
    scalars: np.ndarray,
    target_wet_basis: float,
    target_fraction_limit: float,
    prediction_status: validity_contract.PredictionValidityStatus,
) -> dict[str, Any]:
    """
    Classify predicted states at ``times`` (the origin first) against the target, on exactly these samples.

    The predicted time to target is ``domain.time_axis.first_crossing`` of the wet fraction at the given times through
    ``target_fraction_limit``, the rule of the Dataset reference; its final gap and final time are those of the last
    given time. ``predicted_negative_water`` marks a prediction with negative grain water in any cell of a state up to the
    crossing (its later bracketing sample included), or of any given state without one. A prediction whose validity status is
    non-finite, or with non-finite grain water at any given time, is unavailable with that reason. The keys exclude the
    evidence scope, which the caller names for the samples it passes.
    """
    if not 0.0 < target_fraction_limit < 1.0:
        message = "target_fraction_limit must lie strictly inside (0, 1)."
        raise ValueError(message)
    unavailable = unavailable_predicted_target_evidence("prediction_contains_nonfinite_model_output")
    if prediction_status == validity_contract.NONFINITE:  # before any arithmetic on its infinities
        return unavailable
    values = wet_fraction_series(predicted, static=static, scalars=scalars, target_wet_basis=target_wet_basis)
    if not bool(np.isfinite(values).all()):
        return unavailable
    time_to_target, reached = domain.time_axis.first_crossing(times, values, target_fraction_limit)
    considered = int(np.argmax(values <= target_fraction_limit)) + 1 if reached else len(values)
    return {
        "predicted_available": True,
        "predicted_unavailable_reason": None,
        "predicted_reached": reached,
        "predicted_time_to_target": time_to_target,
        "predicted_censored": not reached,
        "predicted_final_gap": float(values[-1] - target_fraction_limit),
        "predicted_final_time": float(times[-1]),
        "predicted_negative_water": bool((_grain_water(predicted[:considered], scalars) < 0.0).any()),
    }


def _target_evidence(
    predicted: np.ndarray,
    times: np.ndarray,
    *,
    static: np.ndarray,
    scalars: np.ndarray,
    target_wet_basis: float,
    target_fraction_limit: float,
    reference_completion: transient_contract.TransientCompletionRecord | None,
    prediction_status: validity_contract.PredictionValidityStatus,
) -> dict[str, Any]:
    """Build distinct canonical-reference and regular-grid prediction target evidence."""
    predicted_evidence = predicted_target_evidence(
        predicted,
        times,
        static=static,
        scalars=scalars,
        target_wet_basis=target_wet_basis,
        target_fraction_limit=target_fraction_limit,
        prediction_status=prediction_status,
    )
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
        "predicted_evidence_scope": "regular_sequence_grid",
        **predicted_evidence,
    }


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
) -> TransientSequenceRecord:
    """Construct one validated artifact record for an available interval."""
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
    target = _target_evidence(
        predicted,
        times,
        static=case.static_conditioning,
        scalars=case.scalar_conditioning,
        target_wet_basis=target_wet_basis,
        target_fraction_limit=target_fraction_limit,
        reference_completion=reference_completion,
        prediction_status=cast(
            "validity_contract.PredictionValidityStatus",
            prediction_validity["status"],
        ),
    )
    computed_mask = available[:, None, None, None]
    prediction_nonfinite = (~np.isfinite(state_outputs)) & computed_mask
    prediction_physical_invalid = transient_validity.prediction_physical_invalid_mask(state_outputs) & computed_mask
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
    ).validated()


def rollout_full_autonomous(
    context: inference.TransientInferenceContext,
    prepared_case: PreparedTransientEvaluationCase,
) -> FullAutonomousRollout:
    """Roll one prepared case autonomously from its initial reference state over all its transitions, on its airflow policy."""
    case = prepared_case.case
    result = inference.rollout_prepared_transient_autonomous_diagnostic(
        context,
        _prepared_request(prepared_case, origin=0, length=case.transition_count),
    )
    if result.decoded_deltas is None or result.prediction_available is None:
        message = "Diagnostic autonomous inference omitted raw availability evidence."
        raise RuntimeError(message)
    return FullAutonomousRollout(
        predicted=np.concatenate((case.reference_states[0:1], result.states.detach().cpu().numpy()[0]), axis=0),
        scaled_deltas=result.scaled_deltas.detach().cpu().numpy()[0],
        decoded_deltas=result.decoded_deltas.detach().cpu().numpy()[0],
        prediction_available=result.prediction_available.detach().cpu().numpy()[0],
        timing=result.timing,
    )


def evaluate_transient_case(
    context: inference.TransientInferenceContext,
    case: TransientEvaluationCase,
    *,
    identity: Mapping[str, Any],
    reference_completion: Mapping[str, Any],
    target_wet_basis: float,
    target_fraction_limit: float,
    airflow_source: Literal["comsol_reference", "external"] = "comsol_reference",
    external_airflow: np.ndarray | None = None,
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
    """
    if not isinstance(context, inference.TransientInferenceContext):
        message = "context must be one public TransientInferenceContext."
        raise TypeError(message)
    if context.model_kind not in model_factory.TRANSIENT_MODEL_KINDS:
        message = "Transient Evaluation supports only FNO, U-NO, RNO, and U-RNO contexts."
        raise ValueError(message)
    if airflow_source == "comsol_reference" and external_airflow is not None:
        message = "COMSOL-airflow Evaluation cannot accept external airflow fields."
        raise ValueError(message)
    if airflow_source == "external" and external_airflow is None:
        message = "External-airflow Evaluation requires explicit u, v, p fields."
        raise ValueError(message)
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
    runtime_case = _prepared_evaluation_case(
        context,
        case,
        prepared_case=prepared_case,
        airflow_source=airflow_source,
        external_airflow=external_airflow,
    )

    available, unavailable = rolling_inventory(
        case_id=case.case_id,
        dataset_role=case.dataset_role,
        evaluation_step=case.evaluation_step,
        trajectory_length=case.transition_count + 1,
        last_regular_time_h=case.last_regular_time_h,
    )
    origins = tuple(dict.fromkeys(ordinal for ordinal, _horizon, _calls in available))
    warm = inference.teacher_forced_prepared_transient_diagnostic(
        context,
        _prepared_request(runtime_case, origin=0, length=case.transition_count),
        reference_states=runtime_case.reference_states[:, : case.transition_count],
        capture=origins if model_factory.carries_hidden_state(context.model_kind) else (),
    )
    warm_states = warm.next_states.detach().cpu().numpy()[0]
    warm_scaled = warm.scaled_deltas.detach().cpu().numpy()[0]
    warm_decoded = warm.decoded_deltas.detach().cpu().numpy()[0]
    records: list[TransientSequenceRecord] = [
        _record(
            case=case,
            mode="teacher_forced_one_step",
            origin=origin,
            requested_horizon=case.time_step_h,
            predicted=np.concatenate((case.reference_states[origin : origin + 1], warm_states[origin : origin + 1]), axis=0),
            scaled_model_outputs=warm_scaled[origin : origin + 1],
            decoded_physical_increments=warm_decoded[origin : origin + 1],
            prediction_available=np.ones(1, dtype=bool),
            identity=admitted_identity,
            timing={
                "kind": "model_only_public_inference",
                "seconds": warm.step_seconds[origin],
                "model_calls": 1,
                "device": warm.timing.device,
                "precision": warm.timing.precision,
            },
            target_wet_basis=target_wet_basis,
            target_fraction_limit=target_fraction_limit,
            reference_completion=None,
        )
        for origin in range(case.transition_count)
    ]

    full = rollout_full_autonomous(context, runtime_case)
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
            identity=admitted_identity,
            timing={
                "kind": "model_only_public_inference",
                "seconds": full.timing.model_seconds,
                "model_calls": full.timing.model_calls,
                "device": full.timing.device,
                "precision": full.timing.precision,
            },
            target_wet_basis=target_wet_basis,
            target_fraction_limit=target_fraction_limit,
            reference_completion=canonical_completion,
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
            initial_hidden=warm.captured_hidden.get(origin),
        )
        if origin_result.decoded_deltas is None or origin_result.prediction_available is None:
            message = "Diagnostic rolling inference omitted raw availability evidence."
            raise RuntimeError(message)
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
                    identity=admitted_identity,
                    timing={
                        "kind": "shared_origin_rollout_prefix",
                        "seconds": None,
                        "model_calls": int(origin_available[:calls].sum()),
                        "device": origin_result.timing.device,
                        "precision": origin_result.timing.precision,
                        "source_full_request_seconds": origin_result.timing.model_seconds,
                        "source_full_request_model_calls": origin_result.timing.model_calls,
                    },
                    target_wet_basis=target_wet_basis,
                    target_fraction_limit=target_fraction_limit,
                    reference_completion=None,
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
                identity=admitted_identity,
                timing={
                    "kind": "model_only_public_inference",
                    "seconds": origin_result.timing.model_seconds,
                    "model_calls": origin_result.timing.model_calls,
                    "device": origin_result.timing.device,
                    "precision": origin_result.timing.precision,
                },
                target_wet_basis=target_wet_basis,
                target_fraction_limit=target_fraction_limit,
                reference_completion=None,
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
