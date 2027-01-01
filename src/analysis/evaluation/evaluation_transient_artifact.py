"""Persist and admit sequence-aware transient-drying Evaluation artifacts.

Responsibilities:
  - Check every sequence record once, before the stager writes it
  - Own the step-bound protocol: fixed horizons in hours, whole-hour rolling origins and each case's owed record and
    unavailable inventory
  - Stage deduplicated complete-case payloads; a stage continues only under its own resume identity and keeps a finished case
    whose payload still has its recorded digest
  - Bind completed manifests to payload digests and support lazy case loading
  - Keep the required non-identity timing block outside scientific artifact identity
  - Require the recorded analysis producer in scientific identity

Design principles:
  - Chain times are the stored clock's times at the positions k * stride, never multiples of the configured step
  - A record identity binds the evaluated step and mode, its first and last stored positions, its origin and elapsed time
    in hours; a chain identity binds the step, its mode and the origin position, so the prefixes of one chain share it
  - Only fixed horizons that are whole multiples of the evaluated step are evaluated; every other slot is recorded
  - Case bundles retain each distinct prediction chain once per origin, without its first state, and explicit horizon prefixes
  - Chain storage is verified before publication to rebuild every record bit for bit; the loader takes first states from the reference
  - Increments and invalid masks are rederived from persisted states on load (loaded increments are state differences, not decoded model
    increments); only a run that predicts the next state under the water bound stores its increments, because they lead to the state
    before that bound
  - Prediction IEEE values and validity evidence are preserved without numerical repair; a stored state must be the
    reconstruction of its increment under the run's own output form and water bound, which the sequence identity names
  - The writer checks the content: identity, chain, arrays, prediction validity and the target evidence, of which only the full rollout
    carries the completed reference, the prediction's own course and the practical measures. A reader checks the digests, that of a
    case payload when it is first opened, and the current schema with its target criterion
  - A prediction crosses the target on its finite part, by one rule for writer, readers and rollout variants: one that turns non-finite
    after its crossing keeps its status, time to target and measures, one that does before any crossing has none
  - Reading validates the recorded producer strictly and never compares it with the running analysis code

This module does NOT:
  - Reconstruct models, select Dataset membership or calculate scientific metrics
  - Publish a staged artifact target into a completed run
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import pandas as pd

from src import common, domain
from src.analysis.artifacts import contracts
from src.analysis.artifacts.analysis_artifact_plan import STEP_MODES
from src.analysis.evaluation import evaluation_transient_validity as transient_validity
from src.datasets.contracts import dataset_contracts_grid as grid_contract
from src.datasets.contracts import dataset_contracts_transient as transient_contract

TRANSIENT_SEQUENCE_SCHEMA_KIND: Final = "evaluation_transient_sequence"
TRANSIENT_ARTIFACT_KIND: Final = "transient_sequence"
_STEP_CONTRACT: Final = transient_contract.TRANSIENT_STEP_CONTRACT
STATE_ORDER: Final = tuple(field.name for field in _STEP_CONTRACT.dynamic_state)
STATE_UNITS: Final = tuple(field.unit for field in _STEP_CONTRACT.dynamic_state)
STATIC_ORDER: Final = tuple(field.name for field in _STEP_CONTRACT.static_spatial_conditioning)
BOUNDARY_ORDER: Final = tuple(field.name for field in _STEP_CONTRACT.step_boundary_conditioning)
SCALAR_ORDER: Final = tuple(field.name for field in _STEP_CONTRACT.scalar_conditioning)
FIXED_HORIZONS_H: Final = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
_TOLERANCE_H: Final = domain.time_axis.TIME_TOLERANCE_H
# Names the time to target too: the first linearly interpolated crossing, so a record of the former stop or first-sample
# times is refused at admission.
TARGET_CRITERION: Final = "first_linear_crossing_of_dry_solid_mass_fraction_with_local_X_wb_above_X_target_wb_to_f_wet_dm_max"
_CHAIN_FIELDS: Final = ("predicted_states", "prediction_available")
_RESUME_DESCRIPTOR_NAME: Final = ".transient-resume.json"
_CASE_MANIFEST_DIRECTORY_NAME: Final = ".transient-cases"

EvaluationMode = Literal["teacher_forced_one_step", "autonomous_full", "rolling_origin"]
DatasetRole = Literal["id", "material_ood", "parameter_ood", "validation"]
DATASET_ROLES: Final[tuple[DatasetRole, ...]] = ("id", "material_ood", "parameter_ood", "validation")
RequestedHorizon = float | Literal["full"]
EVALUATION_MODES: Final[tuple[EvaluationMode, ...]] = (
    "teacher_forced_one_step",
    "autonomous_full",
    "rolling_origin",
)
ROLLING_ORIGIN_POLICY: Final = "whole_hour_early_middle_late_unique"
# One-step records and rolling origins start a recurrent model from the hidden state built
# over the case's reference prefix; the autonomous full rollout starts cold.
RECURRENT_STATE_POLICY: Final = "teacher_forced_reference_prefix"

_IDENTITY_KEYS: Final = {
    "case_id",
    "dataset_identity",
    "dataset_role",
    "evaluation_assignment",
    "material_family",
    "simulation_identity",
    "model_kind",
    "model_parameters",
    "output_form",
    "nonnegative_water",
    "checkpoint_identity",
    "model_inputs",
    "boundary_representation",
    "scaling_identity",
    "spatial_representation",
    "training_airflow_source",
    "inference_airflow_source",
    "pt_payload_identity",
    "evaluation_config_identity",
    "timing_evidence_identity",
    "evaluation_step",
}
_EVALUATION_STEP_KEYS: Final = {"time_step_h", "step_mode", "stored_interval_h"}
_TARGET_KEYS: Final = {
    "criterion",
    "limit",
    "target_moisture_wb",
    "reference_evidence_scope",
    "predicted_evidence_scope",
    "reference_available",
    "predicted_available",
    "reference_unavailable_reason",
    "predicted_unavailable_reason",
    "reference_reached",
    "predicted_reached",
    "reference_time_to_target",
    "predicted_time_to_target",
    "reference_censored",
    "predicted_censored",
    "reference_final_gap",
    "predicted_final_gap",
    "reference_final_time",
    "predicted_final_time",
    "predicted_negative_water",
    "predicted_course",
    "measures",
    "moisture_error",
}
# What a full rollout keeps of its case row of the run score (``evaluation_scores.score_case``), whose drying times stand beside it.
MOISTURE_ERROR: Final = ("valid", "first_invalid_hour", "final", "mean", "signed_final")
# Why a case has no state errors at a step: its chain holds the initial state alone.
CASE_BEFORE_ONE_STEP: Final = "case_ends_before_one_model_step"
_FULL_GRID_STRIDE: Final = 1


class TransientSequenceArtifactError(ValueError):
    """Signal malformed or contradictory transient sequence evidence."""


def _json_copy(value: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    """Return a detached JSON-compatible mapping or fail with its semantic path."""
    if not isinstance(value, Mapping):
        message = f"{label} must be a mapping."
        raise TypeError(message)
    try:
        encoded = json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True)
        result = json.loads(encoded)
    except (TypeError, ValueError) as error:
        message = f"{label} must contain only finite JSON-compatible evidence."
        raise TypeError(message) from error
    if not isinstance(result, dict):
        message = f"{label} did not round-trip as a mapping."
        raise TypeError(message)
    return result


def validate_evaluation_step(value: Any) -> dict[str, Any]:
    """Admit the evaluated model step, its mode and the stored interval it strides over."""
    if not isinstance(value, Mapping) or set(value) != _EVALUATION_STEP_KEYS or value["step_mode"] not in STEP_MODES:
        message = f"Evaluated step evidence must be exactly {sorted(_EVALUATION_STEP_KEYS)} with a step mode of {list(STEP_MODES)}."
        raise TransientSequenceArtifactError(message)
    try:
        step = domain.time_axis.positive_hours(value["time_step_h"], label="evaluated step")
        interval = domain.time_axis.positive_hours(value["stored_interval_h"], label="stored interval")
        domain.time_axis.step_stride(step, interval)
    except ValueError as error:
        raise TransientSequenceArtifactError(str(error)) from error
    return {"time_step_h": step, "step_mode": value["step_mode"], "stored_interval_h": interval}


def horizon_applies(horizon_h: float, time_step_h: float) -> bool:
    """Return whether a horizon in hours is a whole multiple of the evaluated step, so that step evaluates it."""
    try:
        return domain.time_axis.steps_in(horizon_h, time_step_h) >= 1
    except ValueError:
        return False


def applicable_horizons_h(time_step_h: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Split the fixed horizons into the whole multiples of the evaluated step and the not applicable rest."""
    applicable = tuple(h for h in FIXED_HORIZONS_H if horizon_applies(h, time_step_h))
    return applicable, tuple(h for h in FIXED_HORIZONS_H if h not in applicable)


def rolling_origin_times(last_regular_time_h: float) -> tuple[float, ...]:
    """Return the unique early, middle and late whole-hour origins of a case whose last stored regular time is given."""
    end = float(last_regular_time_h)
    if not math.isfinite(end) or end < 0.0:
        message = "The last stored regular time must be a finite non-negative number of hours."
        raise ValueError(message)
    candidates = (0.0, float(math.floor(end / 2.0 + _TOLERANCE_H)), float(math.floor(end + _TOLERANCE_H) - 1))
    return tuple(sorted({origin for origin in candidates if origin >= 0.0}))


def rolling_inventory(
    *,
    case_id: str,
    dataset_role: DatasetRole,
    evaluation_step: Mapping[str, Any],
    trajectory_length: int,
    last_regular_time_h: float,
) -> tuple[tuple[tuple[int, RequestedHorizon, int], ...], tuple[UnavailableHorizon, ...]]:
    """
    Return the rolling-origin slots one case supports at its evaluated step and the unavailable rest.

    Every origin of :func:`rolling_origin_times` paired with every applicable fixed horizon and ``"full"`` is either an
    available ``(chain ordinal, requested horizon, model calls)`` slot or one :class:`UnavailableHorizon`. The chain's times
    are the stored clock's regular times at its positions ``k * stride``, never multiples of the evaluated step nor stored
    times within their tolerated drift, so a build and every later check of its evidence derive the same hours.
    """
    step = validate_evaluation_step(evaluation_step)
    time_step_h = step["time_step_h"]
    stride = domain.time_axis.step_stride(time_step_h, step["stored_interval_h"])
    times = np.arange(trajectory_length, dtype=np.int64) * stride * step["stored_interval_h"]
    applicable, _ = applicable_horizons_h(time_step_h)
    available: list[tuple[int, RequestedHorizon, int]] = []
    unavailable: list[UnavailableHorizon] = []
    for origin_time in rolling_origin_times(last_regular_time_h):
        matches = np.flatnonzero(np.abs(times - origin_time) <= _TOLERANCE_H)
        ordinal = int(matches[0]) if matches.size else None
        remaining = 0 if ordinal is None else times.size - 1 - ordinal
        origin_reason = "origin_not_on_evaluated_chain" if ordinal is None else "origin_without_future_support" if remaining < 1 else None
        requested: tuple[RequestedHorizon, ...] = (*applicable, "full")
        for horizon in requested:
            calls = remaining if horizon == "full" else domain.time_axis.steps_in(horizon, time_step_h)
            reason = origin_reason or (None if calls <= remaining else "requested_fixed_horizon_exceeds_case_future_support")
            if reason is None and ordinal is not None:
                available.append((ordinal, horizon, calls))
                continue
            # The hours left are the stored clock's extent of the remaining calls; an admitted step need not hit it exactly.
            left = 0.0 if ordinal is None else float(times[-1] - times[ordinal])
            unavailable.append(UnavailableHorizon(case_id, dataset_role, float(time_step_h), origin_time, horizon, left, remaining, str(reason)))
    return tuple(available), tuple(unavailable)


def case_inventory(
    *, case_id: str, dataset_role: DatasetRole, evaluation_step: Mapping[str, Any], trajectory_length: int, last_regular_time_h: float
) -> tuple[frozenset[tuple[str, int, RequestedHorizon, int]], tuple[UnavailableHorizon, ...]]:
    """
    Return the ``(mode, origin, requested horizon, calls)`` records and the unavailable rest one case owes at its evaluated step.

    The rolling-origin part is :func:`rolling_inventory`'s, on the chain of the stored clock's regular times.
    """
    step = validate_evaluation_step(evaluation_step)
    available, unavailable = rolling_inventory(
        case_id=case_id,
        dataset_role=dataset_role,
        evaluation_step=step,
        trajectory_length=trajectory_length,
        last_regular_time_h=last_regular_time_h,
    )
    slots: set[tuple[str, int, RequestedHorizon, int]] = {("autonomous_full", 0, "full", trajectory_length - 1)}
    slots.update(("teacher_forced_one_step", origin, step["time_step_h"], 1) for origin in range(trajectory_length - 1))
    slots.update(("rolling_origin", origin, horizon, calls) for origin, horizon, calls in available)
    return frozenset(slots), unavailable


def evaluation_protocol_identity(evaluation_config: Mapping[str, Any], *, evaluation_step: Mapping[str, Any]) -> str:
    """Return the exact transient Evaluation configuration, evaluated step and mode, and protocol digest."""
    evaluation = _json_copy(evaluation_config, label="transient evaluation configuration")
    if evaluation_step.get("step_mode") not in STEP_MODES:
        message = f"The evaluated step mode must be one of {list(STEP_MODES)}."
        raise TransientSequenceArtifactError(message)
    step = {
        "time_step_h": domain.time_axis.positive_hours(evaluation_step.get("time_step_h"), label="evaluated step"),
        "step_mode": evaluation_step["step_mode"],
    }
    return common.serialization.canonical_json_sha256(
        {
            "evaluation": evaluation,
            "evaluation_step": step,
            "modes": list(EVALUATION_MODES),
            "fixed_horizons_h": list(FIXED_HORIZONS_H),
            "applicable_horizons_h": list(applicable_horizons_h(step["time_step_h"])[0]),
            "rolling_origin_policy": ROLLING_ORIGIN_POLICY,
            "recurrent_state_policy": RECURRENT_STATE_POLICY,
        }
    )


def _nonempty_text(value: Any, *, label: str) -> str:
    """Return stripped non-empty text."""
    if not isinstance(value, str) or not value.strip():
        message = f"{label} must be non-blank text."
        raise TypeError(message)
    return value.strip()


def _nonnegative_int(value: Any, *, label: str) -> int:
    """Return a non-negative integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        message = f"{label} must be a non-negative integer."
        raise TypeError(message)
    return int(value)


def full_grid_representation(source_shape: tuple[int, int]) -> grid_contract.SpatialRepresentation:
    """Return the canonical full grid every artifact is built and read on."""
    return grid_contract.resolve_spatial_representation(source_shape, _FULL_GRID_STRIDE)


def build_transient_spatial_identity(static_conditioning: np.ndarray) -> dict[str, str]:
    """Return the one grid identity of a case, the digest of the shape and bytes of its x and y coordinate fields."""
    digest = hashlib.sha256()
    for axis in ("x", "y"):
        coordinates = np.ascontiguousarray(static_conditioning[STATIC_ORDER.index(axis)], dtype=np.float32)
        digest.update(f"{axis}:{coordinates.shape}:".encode("ascii"))
        digest.update(coordinates)
    return {"grid_identity_sha256": digest.hexdigest()}


def _require_evidence_schema(identity: Mapping[str, Any], target: Mapping[str, Any]) -> None:
    """Refuse a sequence identity or target evidence of another schema or target criterion."""
    for label, value, keys in (("Sequence identity", identity, _IDENTITY_KEYS), ("Target evidence", target, _TARGET_KEYS)):
        if set(value) != keys:
            message = f"{label} fields do not match the schema: missing {sorted(keys - set(value))}, unexpected {sorted(set(value) - keys)}."
            raise TransientSequenceArtifactError(message)
    if target["criterion"] != TARGET_CRITERION:
        message = (
            f"Target evidence criterion {target['criterion']!r} is not the current {TARGET_CRITERION!r}, whose time to target "
            "is the first linearly interpolated crossing; rebuild the artifact."
        )
        raise TransientSequenceArtifactError(message)


def measures_end_h(target: Mapping[str, Any], side: str) -> float:
    """Return the time in h at which ``side`` of a full rollout ended: its time to target, else its last time, also a non-finite one."""
    last = target["reference_final_time"] if side == "reference" else target["predicted_course"]["time_hours"][-1]
    crossing = target[f"{side}_time_to_target"]
    return last if crossing is None else crossing


def target_status(target: Mapping[str, Any], side: str) -> tuple[str, float]:
    """Return how ``side`` of a full rollout ended, ``reached``, ``not_reached`` or, without a crossing before, ``nonfinite``, and when in h."""
    finite = "reached" if target[f"{side}_reached"] else "not_reached"
    return finite if target[f"{side}_available"] else "nonfinite", measures_end_h(target, side)


def course_evidence(course: Mapping[str, Any], *, calls: int, limit: float) -> dict[str, Any]:
    """
    Return the predicted target evidence that the wet fractions of one course give, all of it but the negative-water mark.

    ``f_wet_dm`` holds one fraction per time of ``time_hours``, ``None`` for a non-finite last state. The crossing is searched before that
    state: a prediction lost after its crossing keeps its status and time to target, one lost before any has neither. The final gap and
    final time are those after ``calls`` calls, where the prediction is compared with the reference, whatever follows; a prediction
    non-finite by then has none, nor has one without a call on the reference.
    """
    hours, wet = course["time_hours"], course["f_wet_dm"]
    lost = wet[-1] is None
    crossing, reached = domain.time_axis.first_crossing(hours[: len(hours) - lost], wet[: len(wet) - lost], limit)
    available = reached or not lost
    compared = wet[calls] if 0 < calls < len(wet) else None
    return {
        "predicted_evidence_scope": "regular_sequence_grid",
        "predicted_available": available,
        "predicted_unavailable_reason": None if available else "prediction_contains_nonfinite_model_output",
        "predicted_reached": reached,
        "predicted_time_to_target": crossing,
        "predicted_censored": available and not reached,
        "predicted_final_gap": None if compared is None else compared - limit,
        "predicted_final_time": None if compared is None else hours[calls],
    }


def _increments_form_states(increments: np.ndarray, states: np.ndarray, identity: Mapping[str, Any]) -> bool:
    """
    Return whether increments ``[L,4,Y,X]`` lead along ``states [L+1,4,Y,X]`` as the run's output form defines them.

    An ``increment`` run adds each to the current state, and the sum meets the stored next state within 2e-5. A ``state`` run defines it as
    the next state before the water bound minus the current state in float32, so it equals the difference of the stored states exactly.
    The bound turns a finite next state of negative water into zero, which is minus the current state in that difference, and leaves a
    non-finite one. Only the increment tells how far below zero such a state was, so every increment to a negative one fits a stored zero.
    """
    current, following = states[:-1], states[1:]
    with np.errstate(invalid="ignore", over="ignore"):
        if identity["output_form"] == "state":
            formed, stored, at_zero, tolerance = increments, following - current, -current, 0.0
        else:
            formed, stored, at_zero, tolerance = current + increments, following, np.zeros_like(current), 2.0e-5
    if identity["nonnegative_water"]:
        bounded = np.isfinite(formed) & (formed < at_zero)
        bounded[:, : STATE_ORDER.index("w_surf")] = False
        formed = np.where(bounded, at_zero, formed)
    return np.allclose(formed, stored, rtol=0.0, atol=tolerance, equal_nan=True)


@dataclass(frozen=True, slots=True)
class TransientSequenceRecord:
    """Hold the prediction sequence of one case, origin, mode and horizon."""

    mode: EvaluationMode
    case_id: str
    dataset_role: DatasetRole
    origin_index: int
    requested_horizon: RequestedHorizon
    available_horizon: int
    trajectory_length: int
    last_regular_time_h: float
    physical_times: np.ndarray
    stored_positions: np.ndarray
    reference_states: np.ndarray
    predicted_states: np.ndarray
    reference_increments: np.ndarray | None
    predicted_increments: np.ndarray  # decoded when freshly built; when loaded, state differences or the stored ones (_chain_fields)
    scaled_model_outputs: np.ndarray | None  # None when loaded from a bundle
    prediction_available: np.ndarray
    prediction_nonfinite_mask: np.ndarray
    prediction_physical_invalid_mask: np.ndarray
    prediction_validity: Mapping[str, Any]
    temporal_mask: np.ndarray
    static_conditioning: np.ndarray
    boundary_conditioning: np.ndarray
    scalar_conditioning: np.ndarray
    identity: Mapping[str, Any]
    target: Mapping[str, Any]
    timing: Mapping[str, Any]
    exclusion: Mapping[str, Any]

    @property
    def record_id(self) -> str:
        """
        Return the semantic record identity: case, evaluated step, requested horizon, model and grid.

        It binds the record's first and last stored positions, its origin time and its elapsed time in hours, so a ``full``
        record of a chain with another endpoint is another record.
        """
        return common.serialization.canonical_json_sha256(
            {
                "mode": self.mode,
                "case_id": self.case_id,
                "dataset_role": self.dataset_role,
                "evaluation_step": self.identity["evaluation_step"],
                "stored_positions": [int(self.stored_positions[0]), int(self.stored_positions[-1])],
                "origin_time_h": float(self.physical_times[0]),
                "elapsed_time_h": self.elapsed_physical_time,
                "requested_horizon": self.requested_horizon,
                "inference_airflow_source": self.identity["inference_airflow_source"],
                "checkpoint_identity": self.identity["checkpoint_identity"],
                "spatial_grid_identity": self.identity["spatial_representation"]["grid_identity_sha256"],
            }
        )

    @property
    def elapsed_physical_time(self) -> float:
        """Return exact final minus origin time for this available sequence."""
        return float(self.physical_times[-1] - self.physical_times[0])

    def validate(self) -> None:
        """
        Check the record once, before it is written.

        Raises
        ------
        TransientSequenceArtifactError
            If the identity, the chain on the stored clock, the arrays, the prediction validity or the target evidence is not
            the record's own.

        """
        calls, origin = self.available_horizon, self.origin_index
        known = self.mode in EVALUATION_MODES and self.dataset_role in DATASET_ROLES
        if not known or origin < 0 or not min(1, self.trajectory_length - 1) <= calls < self.trajectory_length - origin:
            message = "A record needs a known mode and Dataset role and an interval in the complete trajectory, empty only where that has no call."
            raise TransientSequenceArtifactError(message)
        _require_evidence_schema(self.identity, self.target)
        self._require_arrays()
        self._require_identity()
        step = validate_evaluation_step(self.identity["evaluation_step"])
        requested = calls if self.requested_horizon == "full" else domain.time_axis.steps_in(self.requested_horizon, step["time_step_h"])
        if (
            requested != calls
            or (self.mode == "teacher_forced_one_step" and (calls != 1 or self.requested_horizon == "full"))
            or (self.mode == "autonomous_full" and self.requested_horizon != "full")
        ):
            message = "A record holds exactly its requested horizon: one step if teacher-forced, the full horizon if autonomous from the start."
            raise TransientSequenceArtifactError(message)
        # The chain lies on the stored clock: k * stride intervals, never k configured steps (P0 admits half the tolerance of drift).
        positions = (origin + np.arange(calls + 1)) * domain.time_axis.step_stride(step["time_step_h"], step["stored_interval_h"])
        times = positions * step["stored_interval_h"]
        if not np.array_equal(self.stored_positions, positions) or not np.allclose(self.physical_times, times, rtol=0.0, atol=_TOLERANCE_H):
            message = "Stored positions and physical times must follow the zero-offset chain of the evaluated step from the origin."
            raise TransientSequenceArtifactError(message)
        rebuilt = transient_validity.build_prediction_validity(
            scaled_model_outputs=self.scaled_model_outputs,
            decoded_physical_increments=self.predicted_increments,
            reconstructed_states=self.predicted_states[1:],
            prediction_available=self.prediction_available,
            physical_times=self.physical_times,
            mode=self.mode,
            origin_index=origin,
        )
        if self.prediction_validity != rebuilt:
            message = "Prediction validity evidence contradicts the predicted arrays."
            raise TransientSequenceArtifactError(message)
        computed = int(self.prediction_available.sum())
        if not np.isnan(self.predicted_states[computed + 1 :]).all():
            message = "Uncomputed prediction tails must contain only explicit NaN sentinels."
            raise TransientSequenceArtifactError(message)
        if not _increments_form_states(self.predicted_increments[:computed], self.predicted_states[: computed + 1], self.identity):
            message = "Decoded prediction increments contradict reconstructed prediction states."
            raise TransientSequenceArtifactError(message)
        self._require_target()

    def _require_arrays(self) -> None:
        """Require the shape and dtype of every stored array and finite values outside the prediction."""
        calls, grid = self.available_horizon, np.shape(self.static_conditioning)[1:]
        states, steps = (calls + 1, len(STATE_ORDER), *grid), (calls, len(STATE_ORDER), *grid)
        expected: dict[str, tuple[tuple[int, ...], type, bool]] = {
            "physical_times": ((calls + 1,), np.float64, True),
            "stored_positions": ((calls + 1,), np.int64, True),
            "temporal_mask": ((calls + 1,), np.bool_, True),
            "reference_states": (states, np.float32, True),
            "predicted_states": (states, np.float32, False),
            "predicted_increments": (steps, np.float32, False),
            "scaled_model_outputs": (steps, np.float32, False),
            "static_conditioning": ((len(STATIC_ORDER), *grid), np.float32, True),
            "boundary_conditioning": ((calls, len(BOUNDARY_ORDER)), np.float32, True),
            "scalar_conditioning": ((len(SCALAR_ORDER),), np.float32, True),
        }
        for name, (shape, dtype, finite) in expected.items():
            values = getattr(self, name)
            if not isinstance(values, np.ndarray) or values.shape != shape or values.dtype != dtype or (finite and not np.isfinite(values).all()):
                message = f"{name} must be one {'finite ' if finite else ''}{np.dtype(dtype)} array of shape {shape}."
                raise TransientSequenceArtifactError(message)

    def _require_identity(self) -> None:
        """Require the identity of this case, role and grid, the declared assignment of an OOD role and the inputs its scaling was fitted for."""
        identity, assignment = self.identity, self.identity["evaluation_assignment"]
        declared = None if self.dataset_role in {"id", "validation"} else (identity["dataset_identity"]["source_dataset_id"], self.dataset_role)
        if (
            (identity["case_id"], identity["dataset_role"]) != (self.case_id, self.dataset_role)
            or (assignment and (assignment["dataset_id"], assignment["role"])) != declared
            or identity["spatial_representation"] != build_transient_spatial_identity(self.static_conditioning)
        ):
            message = "Sequence identity contradicts its case, its Dataset role with the declared OOD assignment, or its grid."
            raise TransientSequenceArtifactError(message)
        if identity["model_inputs"] != identity["scaling_identity"]["tensorizer"]["model_inputs"]:
            message = "Sequence identity.model_inputs contradict those of the tensorizer its scaling was fitted for."
            raise TransientSequenceArtifactError(message)

    def _require_target(self) -> None:
        """
        Require the completed reference, the predicted course, the moisture error and the practical measures on the full rollout alone.

        The predicted evidence must be that of the stored states; on a full rollout its course goes on after them and gives that evidence.
        The completed reference ends at the last stored regular time or its exact stop, and the measures at the end of their side.
        """
        target, course, measures = self.target, self.target["predicted_course"], self.target["measures"]
        full = self.mode == "autonomous_full"
        if {target["reference_available"], *(value is not None for value in (course, measures, target["moisture_error"]))} != {full}:
            message = "Exactly the full-autonomous record carries the completed reference, the predicted course, the moisture error and the measures."
            raise TransientSequenceArtifactError(message)
        from src.analysis.evaluation import evaluation_transient_rollout as transient_rollout  # noqa: PLC0415 -- it imports this module

        stored = transient_rollout.predicted_target_evidence(
            self.predicted_states,
            self.physical_times,
            static=self.static_conditioning,
            scalars=self.scalar_conditioning,
            target_wet_basis=target["target_moisture_wb"],
            target_fraction_limit=target["limit"],
        )
        on_states = stored.pop("predicted_course")
        agrees = True
        if full:
            samples = len(on_states["time_hours"])
            agrees = all(course[name][:samples] == on_states[name] for name in ("time_hours", "f_wet_dm")) and all(
                course[name] == on_states[name] for name in ("invalid_state_count", "expected_state_count")
            )
            if len(course["time_hours"]) > samples:  # the states after the reference are not stored
                stored = course_evidence(course, calls=self.available_horizon, limit=target["limit"])
        if not agrees or any(target[name] != value for name, value in stored.items()):
            message = "The predicted course and target evidence must be those of the stored states."
            raise TransientSequenceArtifactError(message)
        if not full:
            return
        end, step = target["reference_final_time"], self.identity["evaluation_step"]["stored_interval_h"]
        if not -_TOLERANCE_H <= end - self.last_regular_time_h <= step + _TOLERANCE_H or any(
            values["end_h"] != measures_end_h(target, side) for side, values in measures.items() if values is not None
        ):
            message = "The reference must end at its last stored time or exact stop, and each side's measures at that side's own end."
            raise TransientSequenceArtifactError(message)


@dataclass(frozen=True, slots=True)
class UnavailableHorizon:
    """Describe one rolling origin and requested horizon that a case cannot support at the evaluated step, in hours and calls."""

    case_id: str
    dataset_role: DatasetRole
    time_step_h: float
    origin_time_h: float
    requested_horizon: RequestedHorizon
    available_horizon_h: float
    available_calls: int
    reason: str

    def as_dict(self) -> dict[str, Any]:
        """Return strict JSON-compatible availability evidence."""
        case_id = _nonempty_text(self.case_id, label="unavailable case_id")
        available = _nonnegative_int(self.available_calls, label="unavailable available_calls")
        hours_left = self.available_horizon_h
        try:
            step = domain.time_axis.positive_hours(self.time_step_h, label="unavailable time_step_h")
            requested = None if self.requested_horizon == "full" else domain.time_axis.steps_in(self.requested_horizon, step)
            origin = float(self.origin_time_h)
        except (TypeError, ValueError) as error:
            raise TransientSequenceArtifactError(str(error)) from error
        genuine = {
            "origin_not_on_evaluated_chain": available == 0,
            "origin_without_future_support": available == 0,
            "requested_fixed_horizon_exceeds_case_future_support": requested is not None and requested > available,
        }
        # The hours left are the stored clock's extent of the available calls: each call spans the clock's chain interval,
        # which an admitted step matches within the time tolerance (domain.time_axis.step_stride), so they agree with the
        # call count within that tolerance per call.
        admitted = (
            self.dataset_role in DATASET_ROLES
            and math.isfinite(origin)
            and origin >= 0.0
            and isinstance(hours_left, Real)
            and not isinstance(hours_left, bool)
            and abs(float(hours_left) - available * step) <= available * _TOLERANCE_H
        )
        if not admitted or not genuine.get(self.reason):
            message = "Unavailable horizon evidence must identify a genuinely unsupported origin or fixed horizon at the evaluated step."
            raise TransientSequenceArtifactError(message)
        return {
            "case_id": case_id,
            "dataset_role": self.dataset_role,
            "time_step_h": step,
            "origin_time_h": origin,
            "requested_horizon": self.requested_horizon if self.requested_horizon == "full" else float(self.requested_horizon),
            "available_horizon_h": float(self.available_horizon_h),
            "available_calls": available,
            "reason": self.reason,
        }


def _scientific_identity_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return artifact identity evidence without payload digests, runtime device facts or the operational timing block, as for steady."""
    return {key: value for key, value in document.items() if key not in {"outputs", "identity_sha256", "runtime", "timing"}}


def _chain_fields(identity: Mapping[str, Any]) -> tuple[str, ...]:
    """
    Return the record arrays a run stores per chain.

    A loaded increment is the difference of the stored states, which is what a ``state`` run reports unless the water bound changed the
    next state after it: such a run stores its increments too.
    """
    stores_increments = identity["output_form"] == "state" and identity["nonnegative_water"]
    return (*_CHAIN_FIELDS, "predicted_increments") if stores_increments else _CHAIN_FIELDS


def _chain_arrays(record: TransientSequenceRecord) -> dict[str, np.ndarray]:
    """Return the arrays stored for a record's chain, its states without the first one."""
    return {name: record.predicted_states[1:] if name == "predicted_states" else getattr(record, name) for name in _chain_fields(record.identity)}


def _chain_id(record: TransientSequenceRecord) -> str:
    """Return one case-local prediction-chain identity from mode, evaluated step and origin stored position, independent of fixed prefixes."""
    coordinates = {"mode": record.mode, "evaluation_step": record.identity["evaluation_step"], "origin_position": int(record.stored_positions[0])}
    return common.serialization.canonical_json_sha256(coordinates)[:24]


def _record_row(
    record: TransientSequenceRecord,
    *,
    payload_path: str,
    payload_sha256: str,
    chain_id: str,
    metric_statistics: Mapping[str, Mapping[str, object]] | None,
) -> dict[str, Any]:
    """Build one bounded Parquet row that refers to a case-local numerical bundle and its stored chain."""
    target = record.target
    return {
        "schema_kind": TRANSIENT_SEQUENCE_SCHEMA_KIND,
        "record_id": record.record_id,
        "case_id": record.case_id,
        "dataset_role": record.dataset_role,
        "mode": record.mode,
        "origin_index": record.origin_index,
        "origin_time": float(record.physical_times[0]),
        "time_step_h": record.identity["evaluation_step"]["time_step_h"],
        "step_mode": record.identity["evaluation_step"]["step_mode"],
        "requested_horizon": str(record.requested_horizon),
        "available_horizon": record.available_horizon,
        "trajectory_length": record.trajectory_length,
        "last_regular_time_h": record.last_regular_time_h,
        "elapsed_physical_time": record.elapsed_physical_time,
        "inference_airflow_source": record.identity["inference_airflow_source"],
        "model_kind": record.identity["model_kind"],
        "prediction_validity_status": record.prediction_validity["status"],
        "reference_reached": target["reference_reached"],
        "predicted_reached": target["predicted_reached"],
        "reference_censored": target["reference_censored"],
        "predicted_censored": target["predicted_censored"],
        "reference_time_to_target": target["reference_time_to_target"],
        "predicted_time_to_target": target["predicted_time_to_target"],
        "predicted_negative_water": target["predicted_negative_water"],
        "payload_path": payload_path,
        "payload_sha256": payload_sha256,
        "chain_id": chain_id,
        "metric_statistics_json": json.dumps(metric_statistics, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True)
        if metric_statistics is not None
        else None,
        "prediction_validity_json": json.dumps(
            record.prediction_validity,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
        "identity_json": json.dumps(record.identity, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True),
        "target_json": json.dumps(record.target, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True),
        "timing_json": json.dumps(record.timing, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True),
        "exclusion_json": json.dumps(record.exclusion, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True),
    }


def _case_payload_path(case_id: str) -> Path:
    """Return the bundle path named by one strict package case ID."""
    try:
        return Path("npz") / contracts.case_payload_filename(case_id)
    except ValueError as error:
        raise TransientSequenceArtifactError(str(error)) from error


def _prediction_arrays_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Compare raw prediction arrays while treating matching NaNs as evidence."""
    if left.dtype.kind == "f" and right.dtype.kind == "f":
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(np.array_equal(left, right))


def _chain_content_key(record: TransientSequenceRecord) -> bytes:
    """Return the grouping key of one chain: its origin and the arrays stored for it."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(record.origin_index.to_bytes(8, "little"))
    for values in _chain_arrays(record).values():
        digest.update(values)
    return digest.digest()


def _rebuild_chain_states(reference_states: np.ndarray, stored_states: np.ndarray) -> np.ndarray:
    """Return a chain's states: the reference state at its origin followed by the stored predicted states."""
    return np.concatenate((reference_states[:1], stored_states))


def _write_case_bundle(path: Path, records: Sequence[TransientSequenceRecord]) -> dict[str, str]:
    """Write one deduplicated complete-case bundle and return the stored chain id of each chain.

    Bit-identical chains share one stored chain; no chain stores its first state.
    """
    if not records:
        message = "Transient case bundle requires at least one record."
        raise ValueError(message)
    exemplar = records[0]
    trajectory_length = exemplar.trajectory_length
    shared_times = np.empty(trajectory_length, dtype=np.float64)
    shared_positions = np.empty(trajectory_length, dtype=np.int64)
    shared_reference = np.empty((trajectory_length, *exemplar.reference_states.shape[1:]), dtype=np.float32)
    shared_temporal = np.empty(trajectory_length, dtype=bool)
    shared_boundary = np.empty((trajectory_length - 1, *exemplar.boundary_conditioning.shape[1:]), dtype=np.float32)
    covered_states = np.zeros(trajectory_length, dtype=bool)
    covered_transitions = np.zeros(trajectory_length - 1, dtype=bool)
    payload: dict[str, np.ndarray] = {
        "static_conditioning": exemplar.static_conditioning,
        "scalar_conditioning": exemplar.scalar_conditioning,
        "state_order": np.asarray(STATE_ORDER, dtype="U16"),
        "state_units": np.asarray(STATE_UNITS, dtype="U16"),
        "static_order": np.asarray(STATIC_ORDER, dtype="U24"),
        "boundary_order": np.asarray(BOUNDARY_ORDER, dtype="U40"),
        "scalar_order": np.asarray(SCALAR_ORDER, dtype="U24"),
    }
    chains: dict[str, TransientSequenceRecord] = {}
    chain_increment_flags: dict[str, bool] = {}
    for record in records:
        if (
            record.case_id != exemplar.case_id
            or record.trajectory_length != trajectory_length
            or record.last_regular_time_h != exemplar.last_regular_time_h
            or record.identity["evaluation_step"] != exemplar.identity["evaluation_step"]
            or not np.array_equal(record.static_conditioning, exemplar.static_conditioning)
            or not np.array_equal(record.scalar_conditioning, exemplar.scalar_conditioning)
        ):
            message = "Case-local shared transient evidence is contradictory."
            raise TransientSequenceArtifactError(message)
        start = record.origin_index
        stop = start + record.available_horizon + 1
        transition_stop = stop - 1
        if covered_states[start:stop].any() and (
            not np.array_equal(shared_times[start:stop][covered_states[start:stop]], record.physical_times[covered_states[start:stop]])
            or not np.array_equal(shared_reference[start:stop][covered_states[start:stop]], record.reference_states[covered_states[start:stop]])
            or not np.array_equal(shared_temporal[start:stop][covered_states[start:stop]], record.temporal_mask[covered_states[start:stop]])
        ):
            message = "Case records contradict shared reference/time/mask evidence."
            raise TransientSequenceArtifactError(message)
        if covered_transitions[start:transition_stop].any() and not np.array_equal(
            shared_boundary[start:transition_stop][covered_transitions[start:transition_stop]],
            record.boundary_conditioning[covered_transitions[start:transition_stop]],
        ):
            message = "Case records contradict shared boundary evidence."
            raise TransientSequenceArtifactError(message)
        shared_times[start:stop] = record.physical_times
        shared_positions[start:stop] = record.stored_positions
        shared_reference[start:stop] = record.reference_states
        shared_temporal[start:stop] = record.temporal_mask
        shared_boundary[start:transition_stop] = record.boundary_conditioning
        covered_states[start:stop] = True
        covered_transitions[start:transition_stop] = True
        chain = _chain_id(record)
        increment_available = record.predicted_increments is not None
        prior_availability = chain_increment_flags.setdefault(
            chain,
            increment_available,
        )
        if prior_availability != increment_available:
            message = "One transient prediction chain disagrees on increment availability."
            raise TransientSequenceArtifactError(message)
        current = chains.get(chain)
        if current is None or record.available_horizon > current.available_horizon:
            chains[chain] = record
        elif record.available_horizon == current.available_horizon and any(
            not _prediction_arrays_equal(left, right)
            for left, right in zip(_chain_arrays(record).values(), _chain_arrays(current).values(), strict=True)
        ):
            message = "One transient prediction chain has contradictory duplicate evidence."
            raise TransientSequenceArtifactError(message)
    if not covered_states.all() or not covered_transitions.all():
        message = "Case bundle lacks complete shared trajectory evidence."
        raise TransientSequenceArtifactError(message)
    payload.update(
        {
            "physical_times": shared_times,
            "stored_positions": shared_positions,
            "reference_states": shared_reference,
            "temporal_mask": shared_temporal,
            "boundary_conditioning": shared_boundary,
        }
    )
    stored_chain: dict[str, str] = {}
    owners: dict[bytes, str] = {}
    for chain, record in chains.items():
        stored_chain[chain] = owners.setdefault(_chain_content_key(record), chain)
        if stored_chain[chain] == chain:
            payload.update({f"chain_{chain}_{name}": values for name, values in _chain_arrays(record).items()})
    for record in records:
        owner = f"chain_{stored_chain[_chain_id(record)]}_"
        horizon = record.available_horizon
        rebuilt = _rebuild_chain_states(shared_reference[record.origin_index :], payload[f"{owner}predicted_states"][:horizon])
        if not np.array_equal(rebuilt.view(np.uint32), record.predicted_states.view(np.uint32)) or any(
            not _prediction_arrays_equal(payload[f"{owner}{name}"][:horizon], getattr(record, name))
            for name in _chain_fields(record.identity)
            if name != "predicted_states"  # compared as rebuilt
        ):
            message = "Transient chain storage would not rebuild its record bit for bit."
            raise TransientSequenceArtifactError(message)
    cast("Any", np.savez)(path, **payload)
    return stored_chain


class TransientSequenceArtifactStager:
    """Stream case bundles into one stage, keeping the finished cases of a stage with the same resume identity."""

    def __init__(
        self,
        root: Path | str,
        *,
        dataset_name: str,
        dataset_role: DatasetRole,
        resume_identity: Mapping[str, Any],
    ) -> None:
        """Create an empty stage or continue the one started with this resume identity."""
        self.dataset_name = common.paths.validate_logical_name(dataset_name, label="dataset_name")
        if dataset_role not in DATASET_ROLES:
            message = f"dataset_role must be one of {list(DATASET_ROLES)}."
            raise ValueError(message)
        self.dataset_role: DatasetRole = dataset_role
        self.root = Path(root).expanduser().resolve()
        self._rows: list[dict[str, Any]] = []
        self._unavailable: list[dict[str, Any]] = []
        self._case_payloads: dict[str, tuple[str, str]] = {}
        self._case_evidence: dict[str, dict[str, Any]] = {}
        if contracts.artifact_provenance_path(self.root).exists():
            message = f"Transient artifact stage is already finalized: {self.root}"
            raise FileExistsError(message)
        identity = {"dataset_name": self.dataset_name, "dataset_role": dataset_role, **resume_identity}
        expected = _json_copy(identity, label="transient artifact resume identity")
        descriptor = self.root / _RESUME_DESCRIPTOR_NAME
        if not self.root.exists():
            (self.root / "npz").mkdir(parents=True)
            (self.root / _CASE_MANIFEST_DIRECTORY_NAME).mkdir()
            common.serialization.atomic_write_json(descriptor, expected)
            return
        recorded = json.loads(descriptor.read_text(encoding="utf-8")) if descriptor.is_file() else {}
        if changed := sorted(key for key in {*expected, *recorded} if expected.get(key) != recorded.get(key)):
            message = f"Partial transient artifact stage {self.root} was started with another {', '.join(changed)}; rerun with --rebuild."
            raise TransientSequenceArtifactError(message)
        for manifest in sorted((self.root / _CASE_MANIFEST_DIRECTORY_NAME).glob("*.json")):
            self._keep_case(json.loads(manifest.read_text(encoding="utf-8")))

    @property
    def completed_case_ids(self) -> frozenset[str]:
        """Return the cases the stage holds, kept or written."""
        return frozenset(self._case_payloads)

    def completed_case_evidence(self, case_id: str) -> dict[str, Any]:
        """Return the evidence the caller stored with one case of the stage, in its JSON form."""
        return self._case_evidence[case_id]

    def _keep_case(self, document: Mapping[str, Any]) -> None:
        """Hold one finished case by its manifest; one whose payload lost its recorded digest stays open and is written again."""
        relative, digest = document["payload"]["path"], document["payload"]["sha256"]
        payload = self.root / relative
        if not payload.is_file() or common.serialization.cached_file_sha256(payload) != digest:
            return
        self._case_payloads[document["case_id"]] = (relative, digest)
        self._case_evidence[document["case_id"]] = document["resume_evidence"]
        self._rows.extend(document["rows"])
        self._unavailable.extend(document["unavailable_horizons"])

    def write_case(
        self,
        records: Sequence[TransientSequenceRecord],
        *,
        unavailable_horizons: Sequence[UnavailableHorizon] = (),
        metric_statistics: Mapping[
            str,
            Mapping[str, Mapping[str, object]],
        ]
        | None = None,
        resume_evidence: Mapping[str, Any] | None = None,
    ) -> None:
        """Validate and atomically persist one case and its durable manifest."""
        for record in records:
            record.validate()
        case_ids = {record.case_id for record in records}
        record_ids = {record.record_id for record in records}
        if len(case_ids) != 1 or len(record_ids) != len(records):
            message = "Transient case staging requires one non-empty case with unique available records."
            raise ValueError(message)
        case_id = next(iter(case_ids))
        if case_id in self._case_payloads:
            message = f"Transient case {case_id!r} was already staged."
            raise ValueError(message)
        if any(record.dataset_role != self.dataset_role for record in records):
            message = "Transient sequence records do not share the artifact Dataset role."
            raise ValueError(message)
        if metric_statistics is not None and set(metric_statistics) != record_ids:
            message = "Transient metric statistics must cover every case record exactly when supplied."
            raise ValueError(message)
        unavailable = tuple(item.as_dict() for item in unavailable_horizons)
        if any(item["case_id"] != case_id or item["dataset_role"] != self.dataset_role for item in unavailable):
            message = "Transient unavailable horizons must belong to the staged case and role."
            raise ValueError(message)
        relative = _case_payload_path(case_id)
        payload_path = self.root / relative
        temporary_path = payload_path.with_name(f".{payload_path.stem}.partial{payload_path.suffix}")
        stored_chain = _write_case_bundle(temporary_path, records)
        temporary_path.replace(payload_path)
        payload_digest = common.serialization.cached_file_sha256(payload_path)
        payload = (relative.as_posix(), payload_digest)
        rows = [
            _record_row(
                record,
                payload_path=payload[0],
                payload_sha256=payload[1],
                chain_id=stored_chain[_chain_id(record)],
                metric_statistics=(None if metric_statistics is None else metric_statistics.get(record.record_id)),
            )
            for record in records
        ]
        evidence = _json_copy(
            resume_evidence or {},
            label="transient case resume evidence",
        )
        common.serialization.atomic_write_json(
            self.root / _CASE_MANIFEST_DIRECTORY_NAME / f"{case_id}.json",
            {
                "case_id": case_id,
                "payload": {
                    "path": payload[0],
                    "sha256": payload[1],
                },
                "rows": rows,
                "unavailable_horizons": list(unavailable),
                "resume_evidence": evidence,
            },
        )
        self._case_payloads[case_id] = payload
        self._case_evidence[case_id] = evidence
        self._rows.extend(rows)
        self._unavailable.extend(unavailable)

    def finalize(
        self,
        *,
        provenance: Mapping[str, Any],
        case_ids: Sequence[str],
    ) -> TransientSequenceArtifactIndex:
        """Write the summary table and, last, the completion marker of the staged cases, in the role's order ``case_ids`` also after a resume."""
        if not self._rows:
            message = "Transient sequence artifacts require at least one staged case."
            raise ValueError(message)
        order = {case_id: position for position, case_id in enumerate(case_ids)}
        unavailable = sorted(self._unavailable, key=lambda item: order[item["case_id"]])
        frame = pd.DataFrame.from_records(sorted(self._rows, key=lambda row: order[row["case_id"]]))
        parquet_path = self.root / common.paths.ANALYSIS_ARTIFACTS_FILENAME
        frame.to_parquet(parquet_path, index=False)
        outputs = {
            "parquet": {
                "path": parquet_path.relative_to(self.root).as_posix(),
                "sha256": common.serialization.cached_file_sha256(parquet_path),
            },
            "npz": [{"path": relative, "sha256": digest} for relative, digest in sorted(self._case_payloads.values())],
        }
        document = {
            "artifact_kind": TRANSIENT_ARTIFACT_KIND,
            "task": "transient_drying",
            **_json_copy(provenance, label="transient artifact provenance"),
            "availability": {
                "available_record_count": len(self._rows),
                "unavailable_horizon_count": len(unavailable),
                "unavailable_horizons": unavailable,
            },
            "outputs": outputs,
        }
        document["identity_sha256"] = common.serialization.canonical_json_sha256(_scientific_identity_document(document))
        index = _index_from_rows(self.root, provenance=document, frame=frame)
        common.serialization.atomic_write_json(
            contracts.artifact_provenance_path(self.root),
            document,
        )
        return index


def cleanup_transient_resume_metadata(root: Path | str) -> None:
    """Remove the resume descriptor and the case manifests of one completed stage."""
    manifests = Path(root) / _CASE_MANIFEST_DIRECTORY_NAME
    if manifests.is_dir():
        shutil.rmtree(manifests)
    (Path(root) / _RESUME_DESCRIPTOR_NAME).unlink(missing_ok=True)


class _TransientCasePayload(Mapping[str, np.ndarray]):
    """Own one open case bundle, whose digest is checked at opening, and materialize requested arrays on demand."""

    def __init__(self, path: Path, *, expected_sha256: str) -> None:
        changed = TransientSequenceArtifactError(f"Transient case payload digest changed: {path}")
        try:
            if common.serialization.cached_file_sha256(path) != expected_sha256:
                raise changed
            self._archive: Any = np.load(path, allow_pickle=False)
        except OSError as error:
            message = f"Transient case payload cannot be opened: {path}"
            raise TransientSequenceArtifactError(message) from error
        self._fields = frozenset(str(name) for name in self._archive.files)
        self._arrays: dict[str, np.ndarray] = {}
        self._chains: dict[tuple[str, int], np.ndarray] = {}
        self._closed = False

    def chain_states(self, chain: str, origin_index: int) -> np.ndarray:
        """Return one stored chain rebuilt once per open case: its reference origin state followed by its stored states.

        Records take views of the result, so records that share a stored chain share its memory.
        """
        rebuilt = self._chains.get((chain, origin_index))
        if rebuilt is None:
            name = f"chain_{chain}_predicted_states"
            rebuilt = _rebuild_chain_states(self["reference_states"][origin_index:], self[name])
            del self._arrays[name]  # only the rebuilt chain is kept
            rebuilt.flags.writeable = False
            self._chains[chain, origin_index] = rebuilt
        return rebuilt

    def __getitem__(self, key: str) -> np.ndarray:
        """Return one cached array, decompressing only its selected NPZ member."""
        if key not in self._fields:
            raise KeyError(key)
        if self._closed:
            message = "Transient case payload was accessed after cache eviction."
            raise RuntimeError(message)
        cached = self._arrays.get(key)
        if cached is not None:
            return cached
        try:
            value = np.asarray(self._archive[key])
        except (OSError, ValueError, KeyError) as error:
            message = f"Transient case payload member cannot be read: {key!r}"
            raise TransientSequenceArtifactError(message) from error
        value.flags.writeable = False  # records hold views of these shared arrays
        self._arrays[key] = value
        return value

    def __iter__(self) -> Iterator[str]:
        """Iterate payload field names without decompressing numerical arrays."""
        return iter(self._fields)

    def __len__(self) -> int:
        """Return the persisted field count without decompressing arrays."""
        return len(self._fields)

    def __contains__(self, key: object) -> bool:
        """Test field availability without materializing its array."""
        return isinstance(key, str) and key in self._fields

    def close(self) -> None:
        """Close the archive and release the bounded decompressed-array cache."""
        if self._closed:
            return
        self._archive.close()
        self._arrays.clear()
        self._chains.clear()
        self._closed = True


def _record_from_row(row: Mapping[str, Any], payload: _TransientCasePayload) -> TransientSequenceRecord:
    """Rebuild one record from its summary row and its prefix of the case bundle."""
    expected_orders = {
        "state_order": STATE_ORDER,
        "state_units": STATE_UNITS,
        "static_order": STATIC_ORDER,
        "boundary_order": BOUNDARY_ORDER,
        "scalar_order": SCALAR_ORDER,
    }
    for key, expected in expected_orders.items():
        if tuple(str(item) for item in payload[key].tolist()) != expected:
            message = f"Transient case bundle {key} contradicts the canonical contract."
            raise TransientSequenceArtifactError(message)
    chain = str(row["chain_id"])
    prefix = f"chain_{chain}_"
    identity = json.loads(str(row["identity_json"]))
    available = int(row["available_horizon"])
    origin = int(row["origin_index"])
    state_count = available + 1
    reference_states = payload["reference_states"][origin : origin + state_count]
    predicted_states = payload.chain_states(chain, origin)[:state_count]
    prediction_available = payload[f"{prefix}prediction_available"][:available]
    computed_mask = prediction_available[:, None, None, None]
    with np.errstate(invalid="ignore", over="ignore"):
        predicted_increments = (
            payload[f"{prefix}predicted_increments"][:available]
            if "predicted_increments" in _chain_fields(identity)
            else predicted_states[1:] - predicted_states[:-1]
        )
    return TransientSequenceRecord(
        mode=cast("EvaluationMode", row["mode"]),
        case_id=str(row["case_id"]),
        dataset_role=cast("DatasetRole", row["dataset_role"]),
        origin_index=origin,
        requested_horizon=_row_horizon(row),
        available_horizon=available,
        trajectory_length=int(row["trajectory_length"]),
        last_regular_time_h=float(row["last_regular_time_h"]),
        physical_times=payload["physical_times"][origin : origin + state_count],
        stored_positions=payload["stored_positions"][origin : origin + state_count],
        reference_states=reference_states,
        predicted_states=predicted_states,
        reference_increments=np.diff(reference_states, axis=0),
        predicted_increments=predicted_increments,
        scaled_model_outputs=None,
        prediction_available=prediction_available,
        prediction_nonfinite_mask=(~np.isfinite(predicted_states[1:])) & computed_mask,
        prediction_physical_invalid_mask=transient_validity.prediction_physical_invalid_mask(predicted_states)[1:] & computed_mask,
        prediction_validity=json.loads(str(row["prediction_validity_json"])),
        temporal_mask=payload["temporal_mask"][origin : origin + state_count],
        static_conditioning=payload["static_conditioning"],
        boundary_conditioning=payload["boundary_conditioning"][origin : origin + available],
        scalar_conditioning=payload["scalar_conditioning"],
        identity=identity,
        target=json.loads(str(row["target_json"])),
        timing=json.loads(str(row["timing_json"])),
        exclusion=json.loads(str(row["exclusion_json"])),
    )


def _row_horizon(row: Mapping[str, Any]) -> RequestedHorizon:
    """Return the requested horizon of one summary row."""
    return "full" if row["requested_horizon"] == "full" else float(row["requested_horizon"])


@dataclass(frozen=True, slots=True)
class TransientSequenceRecordSummary:
    """Describe one case-bundle record without opening numerical arrays."""

    record_id: str
    mode: EvaluationMode
    case_id: str
    dataset_role: DatasetRole
    origin_index: int
    requested_horizon: RequestedHorizon
    available_horizon: int
    trajectory_length: int
    origin_time: float
    time_step_h: float
    step_mode: str
    last_regular_time_h: float
    elapsed_physical_time: float
    payload_path: str
    payload_sha256: str
    chain_id: str
    metric_statistics: Mapping[str, Mapping[str, object]] | None
    prediction_validity: Mapping[str, Any]
    identity: Mapping[str, Any]
    target: Mapping[str, Any]
    timing: Mapping[str, Any]
    exclusion: Mapping[str, Any]

    @property
    def unavailable_reason(self) -> str | None:
        """Return why the record has no state errors, ``None`` where it has a state after its origin."""
        return None if self.available_horizon else CASE_BEFORE_ONE_STEP


@dataclass(slots=True)
class TransientSequenceArtifactIndex:
    """Hold the summaries and provenance of one artifact and load its records on demand, with one case bundle open at a time."""

    root: Path
    dataset_name: str
    dataset_role: DatasetRole
    summaries: tuple[TransientSequenceRecordSummary, ...]
    unavailable_horizons: tuple[dict[str, Any], ...]
    frame: pd.DataFrame
    provenance: Mapping[str, Any]
    identity_sha256: str
    _rows: dict[str, Mapping[str, Any]] = field(default_factory=dict, repr=False)
    _open_case: tuple[str, _TransientCasePayload] | None = field(default=None, init=False, repr=False)
    _record_cache: dict[str, TransientSequenceRecord] = field(default_factory=dict, init=False, repr=False)

    @property
    def record_ids(self) -> tuple[str, ...]:
        """Return persisted semantic record identities in manifest order."""
        return tuple(summary.record_id for summary in self.summaries)

    @property
    def case_ids(self) -> tuple[str, ...]:
        """Return exact case identities in first manifest appearance order."""
        return tuple(dict.fromkeys(summary.case_id for summary in self.summaries))

    @property
    def cache_size(self) -> int:
        """Return the number of currently open case bundles, at most one."""
        return 0 if self._open_case is None else 1

    def _payload(self, row: Mapping[str, Any]) -> _TransientCasePayload:
        case_id = str(row["case_id"])
        if self._open_case is None or self._open_case[0] != case_id:
            self.close()
            relative = _case_payload_path(case_id)
            if row["payload_path"] != relative.as_posix():
                message = f"Transient payload path must be exactly {relative.as_posix()!r}, got {row['payload_path']!r}."
                raise TransientSequenceArtifactError(message)
            self._open_case = (case_id, _TransientCasePayload(self.root / relative, expected_sha256=str(row["payload_sha256"])))
        return self._open_case[1]

    def record(self, record_id: str) -> TransientSequenceRecord:
        """Rebuild one record from its case bundle, whose digest is checked when the bundle is opened."""
        cached = self._record_cache.get(record_id)
        if cached is not None:
            return cached
        try:
            row = self._rows[record_id]
        except KeyError as error:
            message = f"Unknown transient sequence record {record_id!r}."
            raise KeyError(message) from error
        record = _record_from_row(row, self._payload(row))
        self._record_cache[record_id] = record
        return record

    def records(self, *, case_id: str | None = None) -> tuple[TransientSequenceRecord, ...]:
        """Return all records or one selected case without reopening its bundle."""
        if case_id is not None and case_id not in self.case_ids:
            message = f"Unknown transient artifact case {case_id!r}."
            raise KeyError(message)
        selected = self.summaries if case_id is None else tuple(summary for summary in self.summaries if summary.case_id == case_id)
        return tuple(self.record(summary.record_id) for summary in selected)

    def close(self) -> None:
        """Close the open case bundle and release its records."""
        if self._open_case is not None:
            self._open_case[1].close()
        self._open_case = None
        self._record_cache.clear()


_SUMMARY_COLUMNS = frozenset(
    {
        "schema_kind",
        "record_id",
        "case_id",
        "dataset_role",
        "mode",
        "origin_index",
        "origin_time",
        "time_step_h",
        "step_mode",
        "requested_horizon",
        "available_horizon",
        "trajectory_length",
        "last_regular_time_h",
        "elapsed_physical_time",
        "inference_airflow_source",
        "model_kind",
        "prediction_validity_status",
        "reference_reached",
        "predicted_reached",
        "reference_censored",
        "predicted_censored",
        "reference_time_to_target",
        "predicted_time_to_target",
        "predicted_negative_water",
        "payload_path",
        "payload_sha256",
        "chain_id",
        "metric_statistics_json",
        "prediction_validity_json",
        "identity_json",
        "target_json",
        "timing_json",
        "exclusion_json",
    }
)


def _summary_from_row(row: Mapping[str, Any], *, dataset_role: DatasetRole) -> TransientSequenceRecordSummary:
    """Return the summary of one digest-bound row of the current schema and the artifact's Dataset role."""
    if set(row) != _SUMMARY_COLUMNS or (row["schema_kind"], row["dataset_role"]) != (TRANSIENT_SEQUENCE_SCHEMA_KIND, dataset_role):
        message = "Transient summary columns, schema kind or Dataset role are not the current ones; rebuild this artifact role with --rebuild."
        raise TransientSequenceArtifactError(message)
    identity, target = json.loads(str(row["identity_json"])), json.loads(str(row["target_json"]))
    _require_evidence_schema(identity, target)
    statistics = row["metric_statistics_json"]
    return TransientSequenceRecordSummary(
        record_id=str(row["record_id"]),
        mode=cast("EvaluationMode", row["mode"]),
        case_id=str(row["case_id"]),
        dataset_role=dataset_role,
        origin_index=int(row["origin_index"]),
        requested_horizon=_row_horizon(row),
        available_horizon=int(row["available_horizon"]),
        trajectory_length=int(row["trajectory_length"]),
        origin_time=float(row["origin_time"]),
        time_step_h=identity["evaluation_step"]["time_step_h"],
        step_mode=identity["evaluation_step"]["step_mode"],
        last_regular_time_h=float(row["last_regular_time_h"]),
        elapsed_physical_time=float(row["elapsed_physical_time"]),
        payload_path=str(row["payload_path"]),
        payload_sha256=str(row["payload_sha256"]),
        chain_id=str(row["chain_id"]),
        metric_statistics=None if statistics is None else json.loads(str(statistics)),
        prediction_validity=json.loads(str(row["prediction_validity_json"])),
        identity=identity,
        target=target,
        timing=json.loads(str(row["timing_json"])),
        exclusion=json.loads(str(row["exclusion_json"])),
    )


def _index_from_rows(artifact_root: Path, *, provenance: Mapping[str, Any], frame: pd.DataFrame) -> TransientSequenceArtifactIndex:
    """Build the lazy index of one artifact from its provenance and its digest-bound summary rows."""
    dataset = provenance["dataset"]
    rows = tuple(cast("Mapping[str, Any]", row) for row in frame.to_dict(orient="records"))
    return TransientSequenceArtifactIndex(
        artifact_root,
        dataset["name"],
        dataset["role"],
        tuple(_summary_from_row(row, dataset_role=dataset["role"]) for row in rows),
        tuple(provenance["availability"]["unavailable_horizons"]),
        frame,
        provenance,
        str(provenance["identity_sha256"]),
        {str(row["record_id"]): row for row in rows},
    )


def load_transient_sequence_artifact_index(root: Path | str) -> TransientSequenceArtifactIndex:
    """
    Admit a complete sequence manifest without opening case numerical payloads.

    The marker's schema, producer and identity digest, the digest of the summary table and the names of the case payloads are
    checked here, the digest of a case payload when a record of that case is first read.
    """
    artifact_root = Path(root).expanduser().resolve(strict=True)
    marker = contracts.artifact_provenance_path(artifact_root)
    provenance = json.loads(marker.read_text(encoding="utf-8"))
    required = {
        "artifact_kind",
        "task",
        "producer",
        "run",
        "dataset",
        "evaluation",
        "spatial_representation",
        "runtime",
        "timing",
        "availability",
        "outputs",
        "identity_sha256",
    }
    if not isinstance(provenance, dict) or set(provenance) != required:
        message = "Transient artifact provenance fields do not match the schema."
        raise TransientSequenceArtifactError(message)
    # Recorded evidence only: a historical artifact is never compared with the running analysis code here.
    contracts.validate_analysis_producer(provenance["producer"])
    expected_static = {
        "artifact_kind": TRANSIENT_ARTIFACT_KIND,
        "task": "transient_drying",
    }
    if any(provenance[key] != value for key, value in expected_static.items()):
        message = "Transient artifact kind or task identity is unsupported."
        raise TransientSequenceArtifactError(message)
    contracts.require_output_structure(artifact_root, provenance["outputs"])
    identity_document = _scientific_identity_document(provenance)
    if provenance["identity_sha256"] != common.serialization.canonical_json_sha256(identity_document):
        message = "Transient artifact identity digest is invalid."
        raise TransientSequenceArtifactError(message)
    frame = pd.read_parquet(artifact_root / common.paths.ANALYSIS_ARTIFACTS_FILENAME)
    return _index_from_rows(artifact_root, provenance=provenance, frame=frame)
