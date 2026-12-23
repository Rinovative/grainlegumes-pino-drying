"""Persist and admit sequence-aware transient-drying Evaluation artifacts.

Responsibilities:
  - Validate variable-length sequence records and exact scientific identities
  - Own the step-bound protocol: fixed horizons in hours, whole-hour rolling origins and each case's owed record and
    unavailable inventory
  - Stage deduplicated complete-case payloads with explicit resumable work evidence; a kept case is reused only when its
    records, unavailable inventory and resume evidence are the work of the stage's evaluated step and mode on one clock support
  - Bind completed manifests to payload digests and support lazy case loading
  - Keep the required non-identity timing block outside scientific artifact identity
  - Require the recorded analysis producer in scientific identity and expose a partial stage's recorded resume identity

Design principles:
  - Chain times are the stored clock's times at the positions k * stride, never multiples of the configured step
  - A record identity binds the evaluated step and mode, its first and last stored positions, its origin and elapsed time
    in hours; a chain identity binds the step, its mode and the origin position, so the prefixes of one chain share it
  - Only fixed horizons that are whole multiples of the evaluated step are evaluated; every other slot is recorded
  - Case bundles retain each distinct prediction chain once per origin, without its first state, and explicit horizon prefixes
  - Chain storage is verified before publication to rebuild every record bit for bit; the loader takes first states from the reference
  - Increments and invalid masks are rederived from persisted states on load (loaded increments are state differences, not decoded model
    increments), and the negative-water mark of the predicted target evidence must equal the one recomputed from them
  - Prediction IEEE values and validity evidence are preserved without numerical repair; a stored state must be the
    reconstruction of its decoded increment under the run's own water bound, which the sequence identity names
  - Payload paths, manifest inventories and persisted identity fail closed
  - Reading validates the recorded producer strictly and never compares it with the running analysis code

This module does NOT:
  - Reconstruct models, select Dataset membership or calculate scientific metrics
  - Publish a staged artifact target into a completed run
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Final, Literal, NoReturn, cast

import numpy as np
import pandas as pd

from src import common, domain
from src.analysis.artifacts import contracts
from src.analysis.artifacts.analysis_artifact_plan import STEP_MODES
from src.analysis.evaluation import evaluation_transient_metrics as transient_metrics
from src.analysis.evaluation import evaluation_transient_validity as transient_validity
from src.datasets.contracts import dataset_contracts_grid as grid_contract
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.learning.models import learning_models_factory as model_factory

TRANSIENT_SEQUENCE_SCHEMA_KIND: Final = "evaluation_transient_sequence"
TRANSIENT_ARTIFACT_KIND: Final = "transient_sequence"
_STEP_CONTRACT: Final = transient_contract.TRANSIENT_STEP_CONTRACT
STATE_ORDER: Final = tuple(field.name for field in _STEP_CONTRACT.dynamic_state)
STATE_UNITS: Final = tuple(field.unit for field in _STEP_CONTRACT.dynamic_state)
STATIC_ORDER: Final = tuple(field.name for field in _STEP_CONTRACT.static_spatial_conditioning)
BOUNDARY_ORDER: Final = tuple(field.name for field in _STEP_CONTRACT.step_boundary_conditioning)
SCALAR_ORDER: Final = tuple(field.name for field in _STEP_CONTRACT.scalar_conditioning)
FIXED_HORIZONS_H: Final = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
UNAVAILABLE_REASONS: Final = (
    "origin_not_on_evaluated_chain",
    "origin_without_future_support",
    "requested_fixed_horizon_exceeds_case_future_support",
)
_TOLERANCE_H: Final = domain.time_axis.TIME_TOLERANCE_H
# Names the time to target too: the first linearly interpolated crossing, so a record of the former stop or first-sample
# times is refused at admission.
TARGET_CRITERION: Final = "first_linear_crossing_of_dry_solid_mass_fraction_with_local_X_wb_above_X_target_wb_to_f_wet_dm_max"
_MINIMUM_TRAJECTORY_STATES: Final = 2
_SPATIAL_AXIS_COUNT: Final = 2
_SPATIAL_STATE_RANK: Final = 4
_SHA256_HEX_LENGTH: Final = 64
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
    "nonnegative_water",
    "checkpoint_identity",
    "model_inputs",
    "boundary_representation",
    "scaling_identity",
    "spatial_representation",
    "training_airflow_source",
    "inference_airflow_source",
    "stage_identity",
    "training_strategy",
    "curriculum_identity",
    "parent_checkpoint",
    "stage_a_handoff",
    "matched_compute_manifest",
    "pt_payload_identity",
    "evaluation_config_identity",
    "timing_evidence_identity",
    "evaluation_step",
}
_EVALUATION_STEP_KEYS: Final = {"time_step_h", "step_mode", "stored_interval_h"}
_DATASET_IDENTITY_KEYS: Final = {"artifact_dataset_name", "source_dataset_id", "saved_membership_digests", "source_index_digest"}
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
}
_EXCLUSION_KEYS: Final = {"excluded", "reason"}
_FULL_GRID_STRIDE: Final = 1
_SPATIAL_IDENTITY_KEYS: Final = {
    "source_shape",
    "evaluation_shape",
    "axis_indices",
    "index_identity_sha256",
    "coordinate_identity",
    "physical_extent",
    "field_order",
    "representation_transformation",
    "grid_identity_sha256",
    "reference_grid_identity_sha256",
    "prediction_grid_identity_sha256",
}
_ARRAY_IDENTITY_KEYS: Final = {"shape", "dtype", "sha256"}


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


def _finite_array(
    value: Any,
    *,
    label: str,
    dtype: np.dtype[Any],
    ndim: int,
) -> np.ndarray:
    """Return one owned finite array with an exact rank."""
    array = np.asarray(value)
    if array.ndim != ndim:
        message = f"{label} must have rank {ndim}, got shape {array.shape}."
        raise TransientSequenceArtifactError(message)
    if array.dtype.kind not in {"f", "i", "u"}:
        message = f"{label} must be a real numeric array."
        raise TypeError(message)
    converted = np.asarray(array, dtype=dtype)
    if not np.isfinite(converted).all():
        message = f"{label} contains non-finite values."
        raise TransientSequenceArtifactError(message)
    return np.ascontiguousarray(converted)


def _prediction_array(
    value: Any,
    *,
    label: str,
    ndim: int,
) -> np.ndarray:
    """Return one owned float32 prediction array while preserving IEEE values."""
    array = np.asarray(value)
    if array.ndim != ndim:
        message = f"{label} must have rank {ndim}, got shape {array.shape}."
        raise TransientSequenceArtifactError(message)
    if array.dtype.kind != "f":
        message = f"{label} must be a real floating-point array."
        raise TypeError(message)
    return np.ascontiguousarray(array, dtype=np.float32)


def _mask_array(value: Any, *, label: str, ndim: int) -> np.ndarray:
    """Return one owned boolean mask without truth-value coercion."""
    array = np.asarray(value)
    if array.dtype != np.bool_ or array.ndim != ndim:
        message = f"{label} must be one rank-{ndim} boolean array."
        raise TypeError(message)
    return np.ascontiguousarray(array)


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


def _array_identity(value: Any, *, label: str) -> dict[str, Any]:
    """Return an exact dtype-, shape-, and byte-bound array identity."""
    array = np.asarray(value)
    if array.dtype.kind not in {"b", "f", "i", "u"} or not np.isfinite(array).all():
        message = f"{label} must contain finite real or boolean values."
        raise ValueError(message)
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(list(contiguous.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(contiguous.tobytes(order="C"))
    return {
        "shape": list(contiguous.shape),
        "dtype": str(contiguous.dtype),
        "sha256": digest.hexdigest(),
    }


def _validate_array_identity(
    value: Any,
    *,
    label: str,
    observed: np.ndarray | None = None,
) -> dict[str, Any]:
    """Admit one exact array identity and optionally compare current bytes."""
    if not isinstance(value, Mapping) or set(value) != _ARRAY_IDENTITY_KEYS:
        message = f"{label} must contain exactly shape, dtype, and sha256."
        raise TransientSequenceArtifactError(message)
    identity = dict(value)
    shape = identity["shape"]
    digest = identity["sha256"]
    if (
        not isinstance(shape, list)
        or any(isinstance(axis, bool) or not isinstance(axis, int) or axis < 1 for axis in shape)
        or not isinstance(identity["dtype"], str)
        or not identity["dtype"]
        or not isinstance(digest, str)
        or len(digest) != _SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        message = f"{label} contains malformed array identity evidence."
        raise TransientSequenceArtifactError(message)
    if observed is not None and identity != _array_identity(observed, label=label):
        message = f"{label} contradicts current artifact array bytes."
        raise TransientSequenceArtifactError(message)
    return identity


def full_grid_representation(source_shape: tuple[int, int]) -> grid_contract.SpatialRepresentation:
    """Return the canonical full grid every artifact is built and read on."""
    return grid_contract.resolve_spatial_representation(source_shape, _FULL_GRID_STRIDE)


def _validate_spatial_representation_identity(
    value: Any,
    *,
    expected_shape: tuple[int, int] | None = None,
    static_conditioning: np.ndarray | None = None,
) -> dict[str, Any]:
    """Admit exact source indices, coordinates, and shared ref/pred grid."""
    if not isinstance(value, Mapping) or set(value) != _SPATIAL_IDENTITY_KEYS:
        message = "Sequence spatial representation fields do not match the schema."
        raise TransientSequenceArtifactError(message)
    result = _json_copy(value, label="sequence spatial representation")
    source = result["source_shape"]
    evaluation = result["evaluation_shape"]
    if (
        not isinstance(source, list)
        or not isinstance(evaluation, list)
        or len(source) != _SPATIAL_AXIS_COUNT
        or len(evaluation) != _SPATIAL_AXIS_COUNT
        or any(isinstance(axis, bool) or not isinstance(axis, int) for axis in (*source, *evaluation))
    ):
        message = "Sequence spatial source and Evaluation shapes must contain two exact integers."
        raise TransientSequenceArtifactError(message)
    try:
        representation = full_grid_representation(cast("tuple[int, int]", tuple(source)))
    except (TypeError, ValueError) as error:
        message = f"Sequence spatial index representation is invalid: {error}"
        raise TransientSequenceArtifactError(message) from error
    serialized = representation.as_dict()
    if (
        evaluation != serialized["represented_shape"]
        or result["axis_indices"] != serialized["axis_indices"]
        or result["index_identity_sha256"] != serialized["index_identity_sha256"]
        or result["representation_transformation"] != serialized["representation_transformation"]
    ):
        message = "Sequence spatial identity contradicts its exact endpoint-preserving index map."
        raise TransientSequenceArtifactError(message)
    if expected_shape is not None and tuple(evaluation) != expected_shape:
        message = "Sequence spatial identity contradicts record array shapes."
        raise TransientSequenceArtifactError(message)
    field_order = result["field_order"]
    if field_order != {"dynamic": list(STATE_ORDER), "static": list(STATIC_ORDER)}:
        message = "Sequence spatial field order contradicts the transient data contract."
        raise TransientSequenceArtifactError(message)
    coordinate = result["coordinate_identity"]
    if not isinstance(coordinate, Mapping) or set(coordinate) != {"field_order", "x", "y", "combined_sha256"}:
        message = "Sequence coordinate identity fields do not match the schema."
        raise TransientSequenceArtifactError(message)
    if coordinate["field_order"] != ["x", "y"]:
        message = "Sequence coordinate identity must retain exact x, y field order."
        raise TransientSequenceArtifactError(message)
    observed_x = None if static_conditioning is None else static_conditioning[STATIC_ORDER.index("x")]
    observed_y = None if static_conditioning is None else static_conditioning[STATIC_ORDER.index("y")]
    x_identity = _validate_array_identity(coordinate["x"], label="sequence x coordinates", observed=observed_x)
    y_identity = _validate_array_identity(coordinate["y"], label="sequence y coordinates", observed=observed_y)
    coordinate_core = {"field_order": ["x", "y"], "x": x_identity, "y": y_identity}
    if coordinate["combined_sha256"] != common.serialization.canonical_json_sha256(coordinate_core):
        message = "Sequence combined coordinate identity digest is invalid."
        raise TransientSequenceArtifactError(message)
    extent = result["physical_extent"]
    if not isinstance(extent, Mapping) or set(extent) != {"x", "y"}:
        message = "Sequence physical extent must contain exactly x and y."
        raise TransientSequenceArtifactError(message)
    for axis in ("x", "y"):
        bounds = extent[axis]
        if (
            not isinstance(bounds, list)
            or len(bounds) != _SPATIAL_AXIS_COUNT
            or any(isinstance(bound, bool) or not isinstance(bound, Real) or not math.isfinite(float(bound)) for bound in bounds)
            or float(bounds[0]) > float(bounds[1])
        ):
            message = f"Sequence {axis} physical extent is invalid."
            raise TransientSequenceArtifactError(message)
    if observed_x is not None and observed_y is not None:
        expected_extent = {
            "x": [float(np.min(observed_x)), float(np.max(observed_x))],
            "y": [float(np.min(observed_y)), float(np.max(observed_y))],
        }
        if extent != expected_extent:
            message = "Sequence physical extent contradicts persisted coordinate fields."
            raise TransientSequenceArtifactError(message)
    core = {key: result[key] for key in _SPATIAL_IDENTITY_KEYS if not key.endswith("grid_identity_sha256")}
    grid_digest = common.serialization.canonical_json_sha256(core)
    if (
        result["grid_identity_sha256"] != grid_digest
        or result["reference_grid_identity_sha256"] != grid_digest
        or result["prediction_grid_identity_sha256"] != grid_digest
    ):
        message = "Reference and prediction must retain one exact valid grid identity."
        raise TransientSequenceArtifactError(message)
    return result


def build_transient_spatial_identity(
    representation: grid_contract.SpatialRepresentation,
    *,
    reference_states: np.ndarray,
    static_conditioning: np.ndarray,
) -> dict[str, Any]:
    """Build exact per-case Evaluation-grid identity from persisted scientific arrays."""
    if not isinstance(representation, grid_contract.SpatialRepresentation):
        message = "representation must be one admitted transient spatial representation."
        raise TypeError(message)
    reference = np.asarray(reference_states)
    static = np.asarray(static_conditioning)
    shape = representation.represented_shape
    if reference.ndim != _SPATIAL_STATE_RANK or reference.shape[1:] != (len(STATE_ORDER), *shape) or static.shape != (len(STATIC_ORDER), *shape):
        message = "Transient spatial identity inputs must share the represented dynamic/static grid."
        raise ValueError(message)
    x_coordinates = static[STATIC_ORDER.index("x")]
    y_coordinates = static[STATIC_ORDER.index("y")]
    coordinate_core = {
        "field_order": ["x", "y"],
        "x": _array_identity(x_coordinates, label="x coordinates"),
        "y": _array_identity(y_coordinates, label="y coordinates"),
    }
    serialized = representation.as_dict()
    core = {
        "source_shape": serialized["source_shape"],
        "evaluation_shape": serialized["represented_shape"],
        "axis_indices": serialized["axis_indices"],
        "index_identity_sha256": serialized["index_identity_sha256"],
        "coordinate_identity": {
            **coordinate_core,
            "combined_sha256": common.serialization.canonical_json_sha256(coordinate_core),
        },
        "physical_extent": {
            "x": [float(np.min(x_coordinates)), float(np.max(x_coordinates))],
            "y": [float(np.min(y_coordinates)), float(np.max(y_coordinates))],
        },
        "field_order": {"dynamic": list(STATE_ORDER), "static": list(STATIC_ORDER)},
        "representation_transformation": serialized["representation_transformation"],
    }
    digest = common.serialization.canonical_json_sha256(core)
    result = {
        **core,
        "grid_identity_sha256": digest,
        "reference_grid_identity_sha256": digest,
        "prediction_grid_identity_sha256": digest,
    }
    return _validate_spatial_representation_identity(
        result,
        expected_shape=shape,
        static_conditioning=static,
    )


def validate_sequence_identity(value: Mapping[str, Any], *, case_id: str, dataset_role: DatasetRole) -> dict[str, Any]:
    """Admit exact checkpoint, Dataset, tensorizer, lineage, and PT payload identity."""
    identity = _json_copy(value, label="sequence identity")
    if set(identity) != _IDENTITY_KEYS:
        missing = sorted(_IDENTITY_KEYS.difference(identity))
        unexpected = sorted(set(identity).difference(_IDENTITY_KEYS))
        message = f"Sequence identity fields mismatch: missing={missing}, unexpected={unexpected}."
        raise TransientSequenceArtifactError(message)
    if identity["case_id"] != case_id or identity["dataset_role"] != dataset_role:
        message = "Sequence identity contradicts its case or Dataset role."
        raise TransientSequenceArtifactError(message)
    dataset_identity = identity["dataset_identity"]
    if not isinstance(dataset_identity, dict) or set(dataset_identity) != _DATASET_IDENTITY_KEYS:
        message = f"Sequence Dataset identity must be exactly the mapping {sorted(_DATASET_IDENTITY_KEYS)}."
        raise TransientSequenceArtifactError(message)
    digests = dataset_identity["saved_membership_digests"]
    if not isinstance(digests, list) or not digests:
        message = "Sequence Dataset identity must name a non-empty list of saved membership digests."
        raise TransientSequenceArtifactError(message)
    for text in (*digests, *(dataset_identity[key] for key in _DATASET_IDENTITY_KEYS - {"saved_membership_digests"})):
        _nonempty_text(text, label="sequence Dataset identity entry")
    assignment = identity["evaluation_assignment"]
    if dataset_role in {"id", "validation"}:
        if assignment is not None:
            message = "ID-test or validation sequence cannot claim an OOD Evaluation assignment."
            raise TransientSequenceArtifactError(message)
    elif (
        not isinstance(assignment, dict)
        or set(assignment) != {"dataset_id", "role", "relation", "assumptions"}
        or assignment.get("dataset_id") != dataset_identity.get("source_dataset_id")
        or assignment.get("role") != dataset_role
        or not isinstance(assignment.get("relation"), str)
        or not assignment["relation"].strip()
        or not isinstance(assignment.get("assumptions"), list)
        or any(not isinstance(item, str) or not item.strip() for item in assignment["assumptions"])
    ):
        message = "OOD Evaluation sequence lacks its exact Dataset-declared assignment."
        raise TransientSequenceArtifactError(message)
    if identity["model_kind"] not in model_factory.TRANSIENT_MODEL_KINDS:
        message = f"Sequence model kind must be one of {sorted(model_factory.TRANSIENT_MODEL_KINDS)}."
        raise TransientSequenceArtifactError(message)
    if type(identity["nonnegative_water"]) is not bool:
        message = "Sequence identity.nonnegative_water must be the run's boolean model.nonnegative_water."
        raise TransientSequenceArtifactError(message)
    if identity["training_airflow_source"] != "comsol_reference":
        message = "Transient Evaluation requires Training airflow source 'comsol_reference'."
        raise TransientSequenceArtifactError(message)
    if identity["inference_airflow_source"] not in {"comsol_reference", "external"}:
        message = "Inference airflow source must be 'comsol_reference' or 'external'."
        raise TransientSequenceArtifactError(message)
    required_text = (
        "case_id",
        "material_family",
        "boundary_representation",
        "training_strategy",
        "pt_payload_identity",
        "evaluation_config_identity",
        "timing_evidence_identity",
    )
    for key in required_text:
        _nonempty_text(identity[key], label=f"sequence identity.{key}")
    for key in (
        "simulation_identity",
        "model_parameters",
        "checkpoint_identity",
        "scaling_identity",
        "spatial_representation",
        "stage_identity",
        "parent_checkpoint",
        "stage_a_handoff",
        "matched_compute_manifest",
    ):
        if not isinstance(identity[key], dict) or not identity[key]:
            message = f"Sequence identity.{key} must be a non-empty mapping."
            raise TransientSequenceArtifactError(message)
    # The network inputs a sequence claims are those of the tensorizer its scaling was fitted for.
    tensorizer = identity["scaling_identity"].get("tensorizer")
    admit = domain.tasks.transient_drying.ModelInputs.from_mapping
    try:
        claimed = admit(identity["model_inputs"])
        fitted = admit(tensorizer.get("model_inputs") if isinstance(tensorizer, dict) else None)
    except (TypeError, ValueError) as error:
        message = f"Sequence identity or its scaling tensorizer states no complete input selection: {error}"
        raise TransientSequenceArtifactError(message) from error
    if claimed != fitted:
        message = f"Sequence identity.model_inputs {claimed.as_dict()} contradict the scaling tensorizer's {fitted.as_dict()}."
        raise TransientSequenceArtifactError(message)
    # Only Stage B draws rollout horizons: its curriculum identity is a non-empty mapping, a Stage A's is null.
    curriculum = identity["curriculum_identity"]
    if not (isinstance(curriculum, dict) and bool(curriculum) if identity["stage_identity"].get("stage") == "b" else curriculum is None):
        message = "Sequence identity.curriculum_identity must be Stage B's non-empty mapping and null for Stage A."
        raise TransientSequenceArtifactError(message)
    _validate_spatial_representation_identity(identity["spatial_representation"])
    identity["evaluation_step"] = validate_evaluation_step(identity["evaluation_step"])
    if identity["parent_checkpoint"] != identity["stage_a_handoff"]:
        message = "Sequence parent checkpoint and Stage-A handoff identity disagree."
        raise TransientSequenceArtifactError(message)
    return identity


def _validate_target(value: Mapping[str, Any]) -> dict[str, Any]:
    """Admit distinct canonical-reference and regular-grid prediction evidence."""
    target = _json_copy(value, label="target evidence")
    if set(target) != _TARGET_KEYS:
        message = (
            "Target evidence fields do not match the transient sequence schema: "
            f"missing {sorted(_TARGET_KEYS - set(target))}, unexpected {sorted(set(target) - _TARGET_KEYS)}."
        )
        raise TransientSequenceArtifactError(message)
    if target["criterion"] != TARGET_CRITERION:
        message = (
            f"Target evidence criterion {target['criterion']!r} is not the current {TARGET_CRITERION!r}, whose time to target "
            "is the first linearly interpolated crossing; rebuild the artifact."
        )
        raise TransientSequenceArtifactError(message)
    for name, label in (("limit", "limit"), ("target_moisture_wb", "moisture (wet basis)")):
        number = target[name]
        if isinstance(number, bool) or not isinstance(number, Real) or not math.isfinite(float(number)) or not 0.0 < float(number) < 1.0:
            message = f"Target {label} must be finite and lie strictly inside (0, 1)."
            raise ValueError(message)
    scopes = {
        "reference": {"canonical_completed_case", "unavailable_partial_interval"},
        "predicted": {"regular_sequence_grid"},
    }
    for prefix, allowed_scopes in scopes.items():
        scope = target[f"{prefix}_evidence_scope"]
        if scope not in allowed_scopes:
            message = f"{prefix} target evidence scope is unsupported."
            raise TransientSequenceArtifactError(message)
        available = target[f"{prefix}_available"]
        unavailable_reason = target[f"{prefix}_unavailable_reason"]
        reached = target[f"{prefix}_reached"]
        censored = target[f"{prefix}_censored"]
        target_time = target[f"{prefix}_time_to_target"]
        final_time = target[f"{prefix}_final_time"]
        gap = target[f"{prefix}_final_gap"]
        if not isinstance(available, bool) or not isinstance(reached, bool) or not isinstance(censored, bool):
            message = f"{prefix} target availability, reached, and censoring states must be boolean."
            raise TransientSequenceArtifactError(message)
        if not available:
            _nonempty_text(unavailable_reason, label=f"{prefix} target unavailable reason")
            if reached or censored or target_time is not None or final_time is not None or gap is not None:
                message = f"Unavailable {prefix} target evidence must not fabricate status, time, censoring, or gap."
                raise TransientSequenceArtifactError(message)
            continue
        if unavailable_reason is not None:
            message = f"Available {prefix} target evidence must have a null unavailable reason."
            raise TransientSequenceArtifactError(message)
        if reached is censored:
            message = f"Available {prefix} reached and censored states must be complementary."
            raise TransientSequenceArtifactError(message)
        if isinstance(final_time, bool) or not isinstance(final_time, Real) or not math.isfinite(float(final_time)):
            message = f"Available {prefix} target evidence requires one finite final time."
            raise TransientSequenceArtifactError(message)
        if reached:
            if isinstance(target_time, bool) or not isinstance(target_time, Real) or not math.isfinite(float(target_time)):
                message = f"{prefix} reached target requires one finite time."
                raise TransientSequenceArtifactError(message)
            if float(target_time) > float(final_time):
                message = f"{prefix} target time cannot exceed its evidence endpoint."
                raise TransientSequenceArtifactError(message)
        elif target_time is not None:
            message = f"{prefix} censored target time must be null."
            raise TransientSequenceArtifactError(message)
        if isinstance(gap, bool) or not isinstance(gap, Real) or not math.isfinite(float(gap)):
            message = f"{prefix} final target gap must be finite."
            raise TransientSequenceArtifactError(message)
        # Reached is the first crossing (D1), so a reached case may end above the limit after becoming wet again; a censored
        # case never crossed it, so its final wet fraction lies above the limit.
        if censored and float(gap) <= 0.0:
            message = f"{prefix} censored target contradicts its signed final gap at or below zero."
            raise TransientSequenceArtifactError(message)
    negative_water = target["predicted_negative_water"]
    if not isinstance(negative_water, bool) or (negative_water and not target["predicted_available"]):
        message = "The predicted negative-water mark must be boolean, and false for unavailable predicted target evidence."
        raise TransientSequenceArtifactError(message)
    return target


def _validate_record_target_scope(
    target: Mapping[str, Any],
    *,
    times: np.ndarray,
    mode: EvaluationMode,
    origin_index: int,
    requested_horizon: RequestedHorizon,
    last_regular_time_h: float,
    stored_interval_h: float,
) -> None:
    """Bind target evidence scopes and endpoints to one exact sequence record."""
    predicted_time = target["predicted_time_to_target"]
    if predicted_time is not None and not float(times[0]) <= float(predicted_time) <= float(times[-1]):
        message = "Predicted target time must lie within the physical times of its regular sequence."
        raise TransientSequenceArtifactError(message)
    predicted_final_time = target["predicted_final_time"]
    if target["predicted_available"] and predicted_final_time != float(times[-1]):
        message = "Predicted target endpoint must equal the exact final regular sequence time."
        raise TransientSequenceArtifactError(message)

    full_autonomous = mode == "autonomous_full" and origin_index == 0 and requested_horizon == "full"
    if full_autonomous:
        reference_final_time = target["reference_final_time"]
        if target["reference_evidence_scope"] != "canonical_completed_case" or target["reference_available"] is not True:
            message = "Full-autonomous records require canonical completed-case reference target evidence."
            raise TransientSequenceArtifactError(message)
        # _validate_target already admitted an available reference's final time as one finite real number.
        if not last_regular_time_h - _TOLERANCE_H <= float(reference_final_time) <= last_regular_time_h + stored_interval_h + _TOLERANCE_H:
            message = "Canonical reference target endpoint contradicts the last stored regular time and its exact-stop interval."
            raise TransientSequenceArtifactError(message)
        return
    if target["reference_evidence_scope"] != "unavailable_partial_interval" or target["reference_available"] is not False:
        message = "Partial sequence records must keep completed-case reference target evidence unavailable."
        raise TransientSequenceArtifactError(message)


def _record_id(
    mode: str,
    case_id: str,
    dataset_role: str,
    *,
    stored_positions: tuple[int, int],
    origin_time_h: float,
    elapsed_time_h: float,
    requested_horizon: RequestedHorizon,
    identity: Mapping[str, Any],
) -> str:
    """
    Return the semantic record identity: case, evaluated step, requested horizon, model and grid.

    It binds the record's first and last stored positions, its origin time and its elapsed time in hours, so a ``full``
    record of a chain with another endpoint is another record.
    """
    return common.serialization.canonical_json_sha256(
        {
            "mode": mode,
            "case_id": case_id,
            "dataset_role": dataset_role,
            "evaluation_step": identity["evaluation_step"],
            "stored_positions": list(stored_positions),
            "origin_time_h": origin_time_h,
            "elapsed_time_h": elapsed_time_h,
            "requested_horizon": requested_horizon,
            "inference_airflow_source": identity["inference_airflow_source"],
            "checkpoint_identity": identity["checkpoint_identity"],
            "spatial_grid_identity": identity["spatial_representation"]["grid_identity_sha256"],
        }
    )


def _requested_horizon(value: Any, *, available: int, time_step_h: float, mode: str) -> RequestedHorizon:
    """Admit ``"full"`` or a fixed horizon in hours that the available model calls represent exactly at the step."""
    if value == "full":
        if mode == "teacher_forced_one_step":
            message = "Teacher-forced records request exactly one evaluated step."
            raise TransientSequenceArtifactError(message)
        return "full"
    try:
        hours = domain.time_axis.positive_hours(value, label="requested_horizon")
        calls = domain.time_axis.steps_in(hours, time_step_h, label="requested_horizon")
    except ValueError as error:
        raise TransientSequenceArtifactError(str(error)) from error
    if calls != available or (mode == "teacher_forced_one_step" and calls != 1):
        message = "Available records for a fixed horizon must retain the exact requested horizon in hours."
        raise TransientSequenceArtifactError(message)
    return hours


def _validate_exclusion(value: Mapping[str, Any]) -> dict[str, Any]:
    """Admit explicit inclusion or exclusion status."""
    exclusion = _json_copy(value, label="exclusion evidence")
    if set(exclusion) != _EXCLUSION_KEYS or not isinstance(exclusion["excluded"], bool):
        message = "Exclusion evidence requires exactly excluded and reason fields."
        raise TransientSequenceArtifactError(message)
    reason = exclusion["reason"]
    if exclusion["excluded"]:
        _nonempty_text(reason, label="exclusion reason")
    elif reason is not None:
        message = "Included sequence records must have a null exclusion reason."
        raise TransientSequenceArtifactError(message)
    return exclusion


@dataclass(frozen=True, slots=True)
class TransientSequenceRecord:
    """Hold one validated case, origin, mode, and horizon prediction sequence."""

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
    predicted_increments: np.ndarray  # decoded when freshly built; state differences when loaded from a bundle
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
        """Return a stable content-independent semantic record identifier."""
        return _record_id(
            self.mode,
            self.case_id,
            self.dataset_role,
            stored_positions=(int(self.stored_positions[0]), int(self.stored_positions[-1])),
            origin_time_h=float(self.physical_times[0]),
            elapsed_time_h=self.elapsed_physical_time,
            requested_horizon=self.requested_horizon,
            identity=self.identity,
        )

    @property
    def elapsed_physical_time(self) -> float:
        """Return exact final minus origin time for this available sequence."""
        return float(self.physical_times[-1] - self.physical_times[0])

    def validated(self) -> TransientSequenceRecord:  # noqa: C901, PLR0912, PLR0915
        """Return an owned, schema-normalized copy after fail-closed validation."""
        if self.mode not in {"teacher_forced_one_step", "autonomous_full", "rolling_origin"}:
            message = f"Unsupported transient Evaluation mode {self.mode!r}."
            raise TransientSequenceArtifactError(message)
        case_id = _nonempty_text(self.case_id, label="case_id")
        if self.dataset_role not in DATASET_ROLES:
            message = f"Dataset role must be one of {list(DATASET_ROLES)}."
            raise TransientSequenceArtifactError(message)
        origin_index = _nonnegative_int(self.origin_index, label="origin_index")
        available = _nonnegative_int(self.available_horizon, label="available_horizon")
        trajectory_length = _nonnegative_int(self.trajectory_length, label="trajectory_length")
        if available < 1 or trajectory_length < _MINIMUM_TRAJECTORY_STATES or origin_index + available >= trajectory_length:
            message = "Origin and available horizon must describe a non-empty interval within the complete trajectory."
            raise TransientSequenceArtifactError(message)
        identity = validate_sequence_identity(self.identity, case_id=case_id, dataset_role=self.dataset_role)
        step = identity["evaluation_step"]
        step_h, interval_h = step["time_step_h"], step["stored_interval_h"]
        stride = domain.time_axis.step_stride(step_h, interval_h)
        requested = _requested_horizon(self.requested_horizon, available=available, time_step_h=step_h, mode=self.mode)
        last_regular = float(self.last_regular_time_h)
        # The chain lies on the stored clock: k * stride intervals, never k configured steps (P0 admits half the tolerance of drift).
        tail = last_regular - (trajectory_length - 1) * stride * interval_h
        if not math.isfinite(last_regular) or not -_TOLERANCE_H <= tail <= (stride - 1) * interval_h + _TOLERANCE_H:
            message = "The chain of the evaluated step must end within one step before the last stored regular time."
            raise TransientSequenceArtifactError(message)

        times = _finite_array(self.physical_times, label="physical_times", dtype=np.dtype(np.float64), ndim=1)
        positions = np.asarray(self.stored_positions)
        if positions.ndim != 1 or positions.dtype.kind not in {"i", "u"}:
            message = "stored_positions must be one integer vector."
            raise TypeError(message)
        positions = np.ascontiguousarray(positions, dtype=np.int64)
        if times.shape != (available + 1,) or positions.shape != (available + 1,):
            message = "Time and stored-position axes do not match available_horizon."
            raise TransientSequenceArtifactError(message)
        expected_positions = (origin_index + np.arange(available + 1, dtype=np.int64)) * stride
        if not np.array_equal(positions, expected_positions) or not np.allclose(times, positions * interval_h, rtol=0.0, atol=_TOLERANCE_H):
            message = "Stored positions and physical times must follow the zero-offset chain of the evaluated step from the origin."
            raise TransientSequenceArtifactError(message)

        reference = _finite_array(self.reference_states, label="reference_states", dtype=np.dtype(np.float32), ndim=4)
        predicted = _prediction_array(self.predicted_states, label="predicted_states", ndim=4)
        if reference.shape != predicted.shape or reference.shape[0:2] != (available + 1, len(STATE_ORDER)):
            message = "Reference and predicted states must share [available+1,4,Y,X] shape."
            raise TransientSequenceArtifactError(message)
        if not np.array_equal(predicted[0], reference[0]):
            message = "Predicted sequences must begin from the exact finite reference source state."
            raise TransientSequenceArtifactError(message)
        height, width = reference.shape[-2:]
        if min(height, width) < 1:
            message = "Sequence state grids must be non-empty."
            raise TransientSequenceArtifactError(message)
        temporal_mask = _mask_array(self.temporal_mask, label="temporal_mask", ndim=1)
        if temporal_mask.shape != (available + 1,) or not temporal_mask.all():
            message = "Persisted available sequences require a fully valid temporal axis."
            raise TransientSequenceArtifactError(message)

        static = _finite_array(self.static_conditioning, label="static_conditioning", dtype=np.dtype(np.float32), ndim=3)
        boundary = _finite_array(self.boundary_conditioning, label="boundary_conditioning", dtype=np.dtype(np.float32), ndim=2)
        scalars = _finite_array(self.scalar_conditioning, label="scalar_conditioning", dtype=np.dtype(np.float32), ndim=1)
        if static.shape != (len(STATIC_ORDER), height, width):
            message = "Static conditioning must have [7,Y,X] shape."
            raise TransientSequenceArtifactError(message)
        if boundary.shape != (available, len(BOUNDARY_ORDER)):
            message = f"Boundary conditioning must hold the shared boundary rows as [L,{len(BOUNDARY_ORDER)}]."
            raise TransientSequenceArtifactError(message)
        if scalars.shape != (len(SCALAR_ORDER),):
            message = "Scalar conditioning must contain the exact eight material parameters."
            raise TransientSequenceArtifactError(message)

        reference_increments = None
        if self.reference_increments is not None:
            reference_increments = _finite_array(
                self.reference_increments,
                label="reference_increments",
                dtype=np.dtype(np.float32),
                ndim=4,
            )
            if reference_increments.shape != (available, len(STATE_ORDER), height, width):
                message = "reference_increments must have [available,4,Y,X] shape."
                raise TransientSequenceArtifactError(message)
        predicted_increments = _prediction_array(
            self.predicted_increments,
            label="predicted_increments",
            ndim=4,
        )
        scaled_outputs = (
            None if self.scaled_model_outputs is None else _prediction_array(self.scaled_model_outputs, label="scaled_model_outputs", ndim=4)
        )
        expected_prediction_shape = (available, len(STATE_ORDER), height, width)
        if predicted_increments.shape != expected_prediction_shape or (
            scaled_outputs is not None and scaled_outputs.shape != expected_prediction_shape
        ):
            message = "Prediction increments and raw scaled outputs must have [available,4,Y,X] shape."
            raise TransientSequenceArtifactError(message)
        prediction_available = _mask_array(
            self.prediction_available,
            label="prediction_available",
            ndim=1,
        )
        prediction_nonfinite = _mask_array(
            self.prediction_nonfinite_mask,
            label="prediction_nonfinite_mask",
            ndim=4,
        )
        prediction_physical_invalid = _mask_array(
            self.prediction_physical_invalid_mask,
            label="prediction_physical_invalid_mask",
            ndim=4,
        )
        if (
            prediction_available.shape != (available,)
            or prediction_nonfinite.shape != expected_prediction_shape
            or prediction_physical_invalid.shape != expected_prediction_shape
        ):
            message = "Prediction availability and invalid masks do not match the sequence prediction axes."
            raise TransientSequenceArtifactError(message)
        computed_steps = int(prediction_available.sum())
        if computed_steps < 1 or not np.array_equal(
            prediction_available,
            np.arange(available) < computed_steps,
        ):
            message = "Prediction availability must identify one non-empty computed prefix."
            raise TransientSequenceArtifactError(message)
        computed_mask = prediction_available[:, None, None, None]
        expected_nonfinite = (~np.isfinite(predicted[1:])) & computed_mask
        expected_physical_invalid = transient_validity.prediction_physical_invalid_mask(predicted[1:]) & computed_mask
        if not np.array_equal(prediction_nonfinite, expected_nonfinite):
            message = "Prediction non-finite mask contradicts reconstructed prediction values."
            raise TransientSequenceArtifactError(message)
        if not np.array_equal(prediction_physical_invalid, expected_physical_invalid):
            message = "Prediction physical-invalid mask contradicts reconstructed prediction values."
            raise TransientSequenceArtifactError(message)
        if not prediction_available.all() and any(
            not bool(np.isnan(values[~prediction_available]).all())
            for values in (predicted_increments, predicted[1:], *(() if scaled_outputs is None else (scaled_outputs,)))
        ):
            message = "Uncomputed prediction tails must contain only explicit NaN sentinels."
            raise TransientSequenceArtifactError(message)
        with np.errstate(invalid="ignore", over="ignore"):
            reconstructed = predicted[:-1] + predicted_increments
        if identity["nonnegative_water"]:
            # The run's own bound: finite negative water becomes zero, a non-finite value stays.
            water = reconstructed[:, STATE_ORDER.index("w_surf") :]
            water[np.isfinite(water) & (water < 0.0)] = 0.0
        if not np.allclose(
            reconstructed[prediction_available],
            predicted[1:][prediction_available],
            rtol=0.0,
            atol=2.0e-5,
            equal_nan=True,
        ):
            message = "Decoded prediction increments contradict reconstructed prediction states."
            raise TransientSequenceArtifactError(message)
        if reference_increments is not None and not np.allclose(reference_increments, np.diff(reference, axis=0), rtol=0.0, atol=2.0e-5):
            message = "Reference increments contradict reference absolute states."
            raise TransientSequenceArtifactError(message)
        validity_arguments: dict[str, Any] = {
            "decoded_physical_increments": predicted_increments,
            "reconstructed_states": predicted[1:],
            "prediction_available": prediction_available,
            "physical_times": times,
            "mode": self.mode,
            "origin_index": origin_index,
        }
        if scaled_outputs is not None:
            prediction_validity = transient_validity.validate_prediction_validity(
                self.prediction_validity, scaled_model_outputs=scaled_outputs, **validity_arguments
            )
        else:
            # Loaded records: raw scaled stages are not persisted, so only state-derived evidence is recomputed.
            validity_arguments.pop("decoded_physical_increments")
            prediction_validity = transient_validity.validate_persisted_state_prediction_validity(self.prediction_validity, **validity_arguments)

        _validate_spatial_representation_identity(
            identity["spatial_representation"],
            expected_shape=(height, width),
            static_conditioning=static,
        )
        target = _validate_target(self.target)
        _validate_record_target_scope(
            target,
            times=times,
            mode=self.mode,
            origin_index=origin_index,
            requested_horizon=requested,
            last_regular_time_h=last_regular,
            stored_interval_h=interval_h,
        )
        if scaled_outputs is None:
            # The negative-water mark of a loaded record is state-derived evidence too, recomputed by the rule that set it.
            from src.analysis.evaluation import evaluation_transient_rollout as transient_rollout  # noqa: PLC0415 -- it imports this module

            derived = transient_rollout.predicted_target_evidence(
                predicted,
                times,
                static=static,
                scalars=scalars,
                target_wet_basis=float(target["target_moisture_wb"]),
                target_fraction_limit=float(target["limit"]),
                prediction_status=prediction_validity["status"],
            )
            if target["predicted_negative_water"] != derived["predicted_negative_water"]:
                message = "The predicted negative-water mark contradicts the persisted predicted states."
                raise TransientSequenceArtifactError(message)
        timing = _json_copy(self.timing, label="timing evidence")
        exclusion = _validate_exclusion(self.exclusion)
        if exclusion["excluded"]:
            message = "Excluded horizons are availability records, not persisted sequence payloads."
            raise TransientSequenceArtifactError(message)
        return replace(
            self,
            case_id=case_id,
            origin_index=origin_index,
            requested_horizon=requested,
            available_horizon=available,
            trajectory_length=trajectory_length,
            last_regular_time_h=last_regular,
            physical_times=times,
            stored_positions=positions,
            reference_states=reference,
            predicted_states=predicted,
            reference_increments=reference_increments,
            predicted_increments=predicted_increments,
            scaled_model_outputs=scaled_outputs,
            prediction_available=prediction_available,
            prediction_nonfinite_mask=prediction_nonfinite,
            prediction_physical_invalid_mask=prediction_physical_invalid,
            prediction_validity=prediction_validity,
            temporal_mask=temporal_mask,
            static_conditioning=static,
            boundary_conditioning=boundary,
            scalar_conditioning=scalars,
            identity=identity,
            target=target,
            timing=timing,
            exclusion=exclusion,
        )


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


@dataclass(frozen=True, slots=True)
class LoadedTransientSequenceArtifact:
    """Return fully admitted sequence payloads and their compact summary table."""

    root: Path
    dataset_name: str
    dataset_role: DatasetRole
    records: tuple[TransientSequenceRecord, ...]
    unavailable_horizons: tuple[dict[str, Any], ...]
    frame: pd.DataFrame
    provenance: Mapping[str, Any]
    identity_sha256: str


def _scientific_identity_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return artifact identity evidence without payload digests, runtime device facts or the operational timing block, as for steady."""
    return {key: value for key, value in document.items() if key not in {"outputs", "identity_sha256", "runtime", "timing"}}


def _chain_id_from_coordinates(*, mode: str, evaluation_step: Mapping[str, Any], origin_position: int) -> str:
    """Return one case-local prediction-chain identity from its mode, evaluated step and mode, and origin stored position."""
    coordinates = {"mode": mode, "evaluation_step": dict(evaluation_step), "origin_position": origin_position}
    return common.serialization.canonical_json_sha256(coordinates)[:24]


def _chain_id(record: TransientSequenceRecord) -> str:
    """Return one case-local prediction-chain coordinate identity independent of fixed prefixes."""
    return _chain_id_from_coordinates(
        mode=record.mode, evaluation_step=record.identity["evaluation_step"], origin_position=int(record.stored_positions[0])
    )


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


def _validate_repository_evidence(
    value: Any,
    *,
    label: str,
    required: bool,
) -> dict[str, Any] | None:
    """Admit bounded Git commit and dirty-state evidence."""
    if value is None and not required:
        return None
    if not isinstance(value, dict) or set(value) != {"commit", "dirty"}:
        message = f"{label} must contain exactly commit and dirty evidence."
        raise TransientSequenceArtifactError(message)
    commit = value["commit"]
    dirty = value["dirty"]
    if commit is not None and (
        not isinstance(commit, str) or len(commit) not in {40, 64} or any(character not in "0123456789abcdef" for character in commit)
    ):
        message = f"{label} commit must be one Git object identity or null."
        raise TransientSequenceArtifactError(message)
    if dirty is not None and not isinstance(dirty, bool):
        message = f"{label} dirty state must be boolean or null."
        raise TransientSequenceArtifactError(message)
    return {"commit": commit, "dirty": dirty}


def _validate_parent_experiment_evidence(value: Any) -> dict[str, Any]:
    """Admit exact current parent Experiment evidence."""
    evidence = _json_copy(value, label="run parent_experiment")
    kind = evidence.get("kind")
    if kind == "grouped":
        required = {
            "kind",
            "parent_available",
            "parent_label",
            "parent_identity_sha256",
            "source_repository",
            "child_source_repository",
        }
        if set(evidence) != required or evidence["parent_available"] is not True:
            message = "Grouped parent experiment evidence is incomplete."
            raise TransientSequenceArtifactError(message)
        common.paths.validate_logical_label(
            evidence["parent_label"],
            label="parent experiment label",
        )
        digest = evidence["parent_identity_sha256"]
        if not isinstance(digest, str) or len(digest) != _SHA256_HEX_LENGTH or any(character not in "0123456789abcdef" for character in digest):
            message = "Grouped parent experiment identity digest is invalid."
            raise TransientSequenceArtifactError(message)
        evidence["source_repository"] = _validate_repository_evidence(
            evidence["source_repository"],
            label="parent source_repository",
            required=True,
        )
    elif kind == "independent":
        required = {"kind", "layout", "run_name", "semantic_config_sha256", "source_repository"}
        if set(evidence) != required:
            message = "Independent run identity evidence is incomplete."
            raise TransientSequenceArtifactError(message)
        layout = evidence["layout"]
        common.paths.resolve_config_run_dir({"run": {"layout": layout}, "paths": {"output_root": "."}})
        if layout["stage"] not in {"a0", "single"}:
            message = "Independent identity requires a shared A0 or single run."
            raise TransientSequenceArtifactError(message)
        common.paths.validate_logical_label(evidence["run_name"], label="independent run name")
        digest = evidence["semantic_config_sha256"]
        if not isinstance(digest, str) or len(digest) != _SHA256_HEX_LENGTH or any(character not in "0123456789abcdef" for character in digest):
            message = "Independent semantic config identity is invalid."
            raise TransientSequenceArtifactError(message)
        evidence["source_repository"] = _validate_repository_evidence(
            evidence["source_repository"],
            label="independent source_repository",
            required=False,
        )
        return evidence
    else:
        message = "Run parent Experiment evidence must be grouped or independent."
        raise TransientSequenceArtifactError(message)
    evidence["child_source_repository"] = _validate_repository_evidence(
        evidence["child_source_repository"],
        label="child source_repository",
        required=False,
    )
    return evidence


def _prediction_arrays_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Compare raw prediction arrays while treating matching NaNs as evidence."""
    if left.dtype.kind == "f" and right.dtype.kind == "f":
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(np.array_equal(left, right))


def _chain_content_key(record: TransientSequenceRecord) -> bytes:
    """Return the grouping key of one chain: its origin and the arrays stored for it (states after the origin, availability)."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(record.origin_index.to_bytes(8, "little"))
    digest.update(record.predicted_states[1:])
    digest.update(record.prediction_available)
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
            for left, right in (
                (record.predicted_states, current.predicted_states),
                (record.prediction_available, current.prediction_available),
            )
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
            payload[f"chain_{chain}_predicted_states"] = record.predicted_states[1:]
            payload[f"chain_{chain}_prediction_available"] = record.prediction_available
    for record in records:
        owner = f"chain_{stored_chain[_chain_id(record)]}_"
        horizon = record.available_horizon
        rebuilt = _rebuild_chain_states(shared_reference[record.origin_index :], payload[f"{owner}predicted_states"][:horizon])
        if not np.array_equal(rebuilt.view(np.uint32), record.predicted_states.view(np.uint32)) or not np.array_equal(
            payload[f"{owner}prediction_available"][:horizon], record.prediction_available
        ):
            message = "Transient chain storage would not rebuild its record bit for bit."
            raise TransientSequenceArtifactError(message)
    cast("Any", np.savez)(path, **payload)
    return stored_chain


class TransientSequenceArtifactStager:
    """Stream case bundles into an incomplete root, optionally resuming exact work."""

    _RESUME_DESCRIPTOR = _RESUME_DESCRIPTOR_NAME
    _CASE_MANIFEST_DIRECTORY = _CASE_MANIFEST_DIRECTORY_NAME

    def __init__(
        self,
        root: Path | str,
        *,
        dataset_name: str,
        dataset_role: DatasetRole,
        resume_identity: Mapping[str, Any] | None = None,
        resume_remedy: str = "rerun with --rebuild",
    ) -> None:
        """Create an empty stage or reopen one with an exact resume descriptor; ``resume_remedy`` ends every refusal of a damaged stage."""
        artifact_root = Path(root).expanduser()
        self._remedy = resume_remedy
        if artifact_root.is_symlink():
            message = f"Transient artifact staging root must not be symbolic: {artifact_root}"
            raise ValueError(message)
        self.dataset_name = common.paths.validate_logical_name(dataset_name, label="dataset_name")
        if dataset_role not in DATASET_ROLES:
            message = f"dataset_role must be one of {list(DATASET_ROLES)}."
            raise ValueError(message)
        self.dataset_role: DatasetRole = dataset_role
        self.root = artifact_root.resolve()
        self._rows: list[dict[str, Any]] = []
        self._unavailable: list[dict[str, Any]] = []
        self._case_payloads: dict[str, tuple[str, str]] = {}
        self._case_evidence: dict[str, dict[str, Any]] = {}
        self._record_ids: set[str] = set()
        self._finalized = False
        self._resume_identity = None if resume_identity is None else _json_copy(resume_identity, label="transient artifact resume identity")
        if self._resume_identity is None:
            if artifact_root.exists() and any(artifact_root.iterdir()):
                message = f"Transient artifact staging root must be empty: {artifact_root}"
                raise FileExistsError(message)
            artifact_root.mkdir(parents=True, exist_ok=True)
            (artifact_root / "npz").mkdir()
            return
        self._open_or_create_resumable_stage()

    @property
    def completed_case_ids(self) -> frozenset[str]:
        """Return exact completed cases admitted from durable manifests."""
        return frozenset(self._case_payloads)

    def completed_case_evidence(self, case_id: str) -> Mapping[str, Any] | None:
        """Return detached caller-owned resume evidence for one completed case."""
        evidence = self._case_evidence.get(case_id)
        return None if evidence is None else _json_copy(evidence, label="stored transient case resume evidence")

    def _resume_descriptor_path(self) -> Path:
        return self.root / self._RESUME_DESCRIPTOR

    def _manifest_path(self, case_id: str) -> Path:
        digest = common.serialization.canonical_json_sha256({"case_id": case_id})
        return self.root / self._CASE_MANIFEST_DIRECTORY / f"case-{digest}.json"

    def _open_or_create_resumable_stage(self) -> None:
        descriptor_path = self._resume_descriptor_path()
        expected = {
            "dataset_name": self.dataset_name,
            "dataset_role": self.dataset_role,
            "resume_identity": self._resume_identity,
        }
        if not self.root.exists():
            self.root.mkdir(parents=True)
            (self.root / "npz").mkdir()
            (self.root / self._CASE_MANIFEST_DIRECTORY).mkdir()
            common.serialization.atomic_write_json(descriptor_path, expected)
            return
        if contracts.artifact_provenance_path(self.root).exists():
            message = f"Transient resume stage is already finalized: {self.root}"
            raise FileExistsError(message)
        if not descriptor_path.is_file() or descriptor_path.is_symlink():
            message = f"Transient partial artifact is incompatible or corrupt; {self._remedy}: {self.root}"
            raise TransientSequenceArtifactError(message)
        try:
            descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            message = f"Transient partial artifact is corrupt; {self._remedy}: {self.root}"
            raise TransientSequenceArtifactError(message) from error
        if descriptor != expected:
            message = f"Transient partial artifact is incompatible; {self._remedy}: {self.root}"
            raise TransientSequenceArtifactError(message)
        manifest_directory = self.root / self._CASE_MANIFEST_DIRECTORY
        npz_directory = self.root / "npz"
        if not manifest_directory.is_dir() or manifest_directory.is_symlink() or not npz_directory.is_dir() or npz_directory.is_symlink():
            message = f"Transient partial artifact is corrupt; {self._remedy}: {self.root}"
            raise TransientSequenceArtifactError(message)
        manifests = sorted(manifest_directory.glob("case-*.json"))
        for manifest_path in manifests:
            self._restore_case_manifest(manifest_path)
        expected_payloads = {self.root / relative for relative, _digest in self._case_payloads.values()}
        observed_payloads = set(npz_directory.glob("*.npz"))
        missing_payloads = expected_payloads.difference(observed_payloads)
        if missing_payloads:
            message = f"Transient partial artifact payload inventory is corrupt; {self._remedy}: {self.root}"
            raise TransientSequenceArtifactError(message)
        for orphan in observed_payloads.difference(expected_payloads):
            if orphan.is_symlink() or not orphan.is_file():
                message = f"Transient partial artifact contains an unsafe orphan payload; {self._remedy}: {orphan}"
                raise TransientSequenceArtifactError(message)
            orphan.unlink()

    def _restore_case_manifest(self, manifest_path: Path) -> None:
        """Restore one strictly bound compact case manifest and payload digest."""

        def fail(detail: str) -> NoReturn:
            message = f"Transient case resume {detail}; {self._remedy}: {manifest_path}"
            raise TransientSequenceArtifactError(message)

        if manifest_path.is_symlink() or not manifest_path.is_file():
            fail("manifest is unsafe")
        try:
            document = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            message = f"Transient case resume manifest is corrupt; {self._remedy}: {manifest_path}"
            raise TransientSequenceArtifactError(message) from error
        if not isinstance(document, dict) or set(document) != {
            "case_id",
            "payload",
            "rows",
            "unavailable_horizons",
            "resume_evidence",
        }:
            fail("manifest is incompatible")
        case_id = document["case_id"]
        payload = document["payload"]
        rows = document["rows"]
        unavailable = document["unavailable_horizons"]
        if (
            not isinstance(case_id, str)
            or not case_id
            or manifest_path != self._manifest_path(case_id)
            or not isinstance(payload, dict)
            or set(payload) != {"path", "sha256"}
        ):
            fail("manifest identity is corrupt")
        relative = payload["path"]
        digest = payload["sha256"]
        if (
            not isinstance(relative, str)
            or relative != _case_payload_path(case_id).as_posix()
            or not isinstance(digest, str)
            or len(digest) != _SHA256_HEX_LENGTH
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            fail("payload identity is corrupt")
        try:
            payload_path = _require_relative_payload(self.root, relative)
        except (FileNotFoundError, OSError, ValueError) as error:
            message = f"Transient case resume payload is corrupt; {self._remedy}: {manifest_path}"
            raise TransientSequenceArtifactError(message) from error
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
            fail("summary rows are corrupt")
        summaries = tuple(
            _summary_from_row(
                self.root,
                cast("Mapping[str, Any]", row),
                dataset_role=self.dataset_role,
            )
            for row in rows
        )
        record_ids = {summary.record_id for summary in summaries}
        if len(record_ids) != len(rows) or any(
            summary.case_id != case_id or summary.payload_path != relative or summary.payload_sha256 != digest for summary in summaries
        ):
            fail("summary rows contradict the case")
        try:
            case_payload = _TransientCasePayload(
                payload_path,
                expected_sha256=digest,
                chain_lengths=_stored_chain_lengths(summaries),
            )
            try:
                for row in rows:
                    _record_from_row(cast("Mapping[str, Any]", row), case_payload)
            finally:
                case_payload.close()
        except (OSError, TypeError, ValueError) as error:
            message = f"Transient case resume payload semantics conflict; {self._remedy}: {manifest_path}"
            raise TransientSequenceArtifactError(message) from error
        evidence = _json_copy(
            document["resume_evidence"],
            label="stored transient case resume evidence",
        )
        if not isinstance(unavailable, list):
            fail("unavailable horizons are corrupt")
        unavailable_copy = [
            _json_copy(
                item,
                label="stored transient unavailable horizon",
            )
            for item in unavailable
        ]
        if any(item.get("case_id") != case_id or item.get("dataset_role") != self.dataset_role for item in unavailable_copy):
            fail("unavailable horizons are corrupt")
        if (detail := self._kept_case_step_conflict(case_id, summaries, unavailable_copy, evidence)) is not None:
            fail(detail)
        if case_id in self._case_payloads or self._record_ids.intersection(record_ids):
            fail("manifests conflict")
        self._case_payloads[case_id] = (relative, digest)
        self._case_evidence[case_id] = evidence
        self._record_ids.update(record_ids)
        self._rows.extend(cast("list[dict[str, Any]]", rows))
        self._unavailable.extend(unavailable_copy)

    def _kept_case_step_conflict(
        self,
        case_id: str,
        summaries: Sequence[TransientSequenceRecordSummary],
        unavailable: Sequence[Mapping[str, Any]],
        evidence: Mapping[str, Any],
    ) -> str | None:
        """Return why a kept case is not the work of the stage's evaluated step and mode on one clock support, or None."""
        stage_step = cast("Mapping[str, Any]", self._resume_identity).get("evaluation_step")
        first = summaries[0]
        digest = common.serialization.canonical_json_sha256
        supports = {(summary.trajectory_length, summary.last_regular_time_h, digest(summary.identity)) for summary in summaries}
        if (
            not isinstance(stage_step, Mapping)
            or len(supports) != 1
            or (first.time_step_h, first.step_mode) != (stage_step.get("time_step_h"), stage_step.get("step_mode"))
        ):
            return "records contradict the stage's evaluated step and mode or one clock support"
        _slots, owed = case_inventory(
            case_id=case_id,
            dataset_role=self.dataset_role,
            evaluation_step=first.identity["evaluation_step"],
            trajectory_length=first.trajectory_length,
            last_regular_time_h=first.last_regular_time_h,
        )
        if sorted(map(digest, unavailable)) != sorted(digest(item.as_dict()) for item in owed):
            return "unavailable horizons contradict the stage's evaluated step and the case's clock support"
        try:
            claimed = validate_sequence_identity(evidence.get("identity", {}), case_id=case_id, dataset_role=self.dataset_role)
        except (TypeError, ValueError):
            claimed = None
        return None if claimed == first.identity else "evidence names another sequence identity than its records"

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
        if self._finalized:
            message = "Transient artifact staging is already finalized."
            raise RuntimeError(message)
        if any(record.scaled_model_outputs is None for record in records):
            message = "Fresh transient records require raw scaled model outputs for write admission."
            raise TransientSequenceArtifactError(message)
        admitted = tuple(record.validated() for record in records)
        case_ids = {record.case_id for record in admitted}
        record_ids = {record.record_id for record in admitted}
        if not admitted or len(case_ids) != 1 or len(record_ids) != len(admitted):
            message = "Transient case staging requires one non-empty case with unique available records."
            raise ValueError(message)
        case_id = next(iter(case_ids))
        if case_id in self._case_payloads or self._record_ids.intersection(record_ids):
            message = f"Transient case {case_id!r} was already staged."
            raise ValueError(message)
        if any(record.dataset_role != self.dataset_role for record in admitted):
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
        stored_chain = _write_case_bundle(temporary_path, admitted)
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
            for record in admitted
        ]
        evidence = _json_copy(
            resume_evidence or {},
            label="transient case resume evidence",
        )
        if self._resume_identity is not None:
            common.serialization.atomic_write_json(
                self._manifest_path(case_id),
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
        self._record_ids.update(record_ids)
        self._rows.extend(rows)
        self._unavailable.extend(unavailable)

    def finalize(
        self,
        *,
        provenance: Mapping[str, Any],
    ) -> TransientSequenceArtifactIndex:
        """Validate final outputs, publish the marker last, and clean resume data."""
        if self._finalized:
            message = "Transient artifact staging is already finalized."
            raise RuntimeError(message)
        if not self._rows:
            message = "Transient sequence artifacts require at least one staged case."
            raise ValueError(message)
        frame = pd.DataFrame.from_records(self._rows)
        parquet_path = self.root / common.paths.ANALYSIS_ARTIFACTS_FILENAME
        frame.to_parquet(parquet_path, index=False)
        admitted_provenance = _json_copy(
            provenance,
            label="transient artifact provenance",
        )
        required_provenance = {
            "producer",
            "run",
            "dataset",
            "evaluation",
            "spatial_representation",
            "runtime",
            "lineage",
            "timing",
        }
        if set(admitted_provenance) != required_provenance:
            message = "Transient artifact provenance fields do not match the current role-level schema."
            raise ValueError(message)
        admitted_provenance["producer"] = contracts.validate_analysis_producer(admitted_provenance["producer"])
        spatial_representation = admitted_provenance["spatial_representation"]
        if not isinstance(spatial_representation, dict) or not spatial_representation:
            message = "Transient artifact role spatial representation must be a non-empty mapping."
            raise ValueError(message)
        run = admitted_provenance["run"]
        if not isinstance(run, dict) or "parent_experiment" not in run:
            message = "Transient artifact run provenance requires parent_experiment evidence."
            raise ValueError(message)
        run["parent_experiment"] = _validate_parent_experiment_evidence(run["parent_experiment"])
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
            **admitted_provenance,
            "availability": {
                "available_record_count": len(self._rows),
                "unavailable_horizon_count": len(self._unavailable),
                "unavailable_horizons": list(self._unavailable),
            },
            "outputs": outputs,
        }
        document["identity_sha256"] = common.serialization.canonical_json_sha256(_scientific_identity_document(document))
        index = _index_from_admitted_frame(
            self.root,
            provenance=document,
            frame=frame,
            cache_limit=1,
        )
        validate_transient_sequence_payload_inventory(index)
        common.serialization.atomic_write_json(
            contracts.artifact_provenance_path(self.root),
            document,
        )
        if self._resume_identity is not None:
            cleanup_transient_resume_metadata(self.root)
        self._finalized = True
        return index


def cleanup_transient_resume_metadata(root: Path | str) -> None:
    """Remove only exact resumable metadata from one completed artifact root."""
    candidate = Path(root).expanduser()
    if candidate.is_symlink():
        message = f"Completed transient artifact root must not be symbolic: {candidate}"
        raise ValueError(message)
    artifact_root = candidate.resolve(strict=True)
    marker = contracts.artifact_provenance_path(artifact_root)
    if marker.is_symlink() or not marker.is_file():
        message = "Transient resume metadata cleanup requires a regular completion marker."
        raise TransientSequenceArtifactError(message)
    manifest_directory = artifact_root / _CASE_MANIFEST_DIRECTORY_NAME
    if manifest_directory.is_symlink():
        message = f"Transient resume manifest directory must not be symbolic: {manifest_directory}"
        raise TransientSequenceArtifactError(message)
    if manifest_directory.exists():
        if not manifest_directory.is_dir():
            message = f"Transient resume manifest path must be a directory: {manifest_directory}"
            raise TransientSequenceArtifactError(message)
        manifests = tuple(manifest_directory.iterdir())
        if any(path.is_symlink() or not path.is_file() or not path.name.startswith("case-") or path.suffix != ".json" for path in manifests):
            message = f"Transient resume manifest directory contains unsafe evidence: {manifest_directory}"
            raise TransientSequenceArtifactError(message)
        for manifest in manifests:
            manifest.unlink()
        manifest_directory.rmdir()
    descriptor = artifact_root / _RESUME_DESCRIPTOR_NAME
    if descriptor.is_symlink():
        message = f"Transient resume descriptor must not be symbolic: {descriptor}"
        raise TransientSequenceArtifactError(message)
    if descriptor.exists():
        if not descriptor.is_file():
            message = f"Transient resume descriptor must be a regular file: {descriptor}"
            raise TransientSequenceArtifactError(message)
        descriptor.unlink()


def recorded_resume_identity(root: Path | str) -> Mapping[str, Any] | None:
    """Return the resume identity a partial stage recorded, or None without a readable regular descriptor, which the stager refuses."""
    descriptor_path = Path(root).expanduser() / _RESUME_DESCRIPTOR_NAME
    if descriptor_path.is_symlink() or not descriptor_path.is_file():
        return None
    try:
        descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    identity = descriptor.get("resume_identity") if isinstance(descriptor, dict) else None
    return identity if isinstance(identity, dict) else None


def write_transient_sequence_artifact(
    root: Path | str,
    *,
    dataset_name: str,
    dataset_role: DatasetRole,
    records: Sequence[TransientSequenceRecord],
    unavailable_horizons: Sequence[UnavailableHorizon] = (),
    provenance: Mapping[str, Any],
    metric_statistics: Mapping[str, Mapping[str, Mapping[str, object]]] | None = None,
) -> TransientSequenceArtifactIndex:
    """Write one artifact through the bounded case-staging owner."""
    admitted = tuple(records)
    grouped: dict[str, list[TransientSequenceRecord]] = {}
    for record in admitted:
        grouped.setdefault(record.case_id, []).append(record)
    stager = TransientSequenceArtifactStager(
        root,
        dataset_name=dataset_name,
        dataset_role=dataset_role,
    )
    unavailable_by_case: dict[str, list[UnavailableHorizon]] = {}
    for item in unavailable_horizons:
        unavailable_by_case.setdefault(item.case_id, []).append(item)
    for case_id, case_records in grouped.items():
        case_record_ids = {record.record_id for record in case_records}
        case_statistics = (
            None
            if metric_statistics is None
            else {record_id: metric_statistics[record_id] for record_id in case_record_ids if record_id in metric_statistics}
        )
        stager.write_case(
            case_records,
            unavailable_horizons=unavailable_by_case.pop(case_id, ()),
            metric_statistics=case_statistics,
        )
    if unavailable_by_case:
        message = "Transient unavailable horizons contain cases without staged records."
        raise ValueError(message)
    return stager.finalize(provenance=provenance)


def _require_relative_payload(root: Path, relative: Any) -> Path:
    """Resolve one safe regular NPZ file below the artifact root."""
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        message = "Transient artifact contains an unsafe payload path."
        raise TransientSequenceArtifactError(message)
    candidate = root / relative
    if candidate.is_symlink():
        message = "Transient payload must not use symbolic indirection."
        raise TransientSequenceArtifactError(message)
    path = candidate.resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.suffix != ".npz":
        message = "Transient payload must be one regular NPZ below the artifact root."
        raise TransientSequenceArtifactError(message)
    return path


class _TransientCasePayload(Mapping[str, np.ndarray]):
    """Own one open case bundle and materialize requested arrays on demand.

    ``chain_lengths`` gives the exact state count each stored chain must keep.
    """

    def __init__(self, path: Path, *, expected_sha256: str, chain_lengths: Mapping[str, int]) -> None:
        changed = TransientSequenceArtifactError(f"Transient case payload digest changed: {path}")
        with ExitStack() as stack:
            verified = stack.enter_context(common.serialization.open_verified_file(path, expected_sha256, changed))
            try:
                archive = np.load(verified.stream, allow_pickle=False)
                verified.require_unchanged()
            except (OSError, ValueError) as error:
                message = f"Transient case payload cannot be opened: {path}"
                raise TransientSequenceArtifactError(message) from error
            if not hasattr(archive, "files") or not hasattr(archive, "close"):
                close = getattr(archive, "close", None)
                if callable(close):
                    close()
                message = f"Transient case payload is not one NPZ archive: {path}"
                raise TransientSequenceArtifactError(message)
            self._handle = stack.pop_all()
        self._verified = verified
        self._archive: Any = archive
        self._fields = frozenset(str(name) for name in archive.files)
        self._arrays: dict[str, np.ndarray] = {}
        self._chain_lengths = chain_lengths
        self._chains: dict[tuple[str, int], np.ndarray] = {}
        self._closed = False

    def chain_states(self, chain: str, origin_index: int) -> np.ndarray:
        """Return one stored chain rebuilt once per open case: its reference origin state followed by its stored states.

        Records take views of the result, so records that share a stored chain share its memory.
        """
        rebuilt = self._chains.get((chain, origin_index))
        if rebuilt is None:
            name = f"chain_{chain}_predicted_states"
            expected = (self._chain_lengths.get(chain),)
            if self[name].shape[:1] != expected or self[f"chain_{chain}_prediction_available"].shape != expected:
                message = "Transient stored chain length contradicts the longest record that uses it."
                raise TransientSequenceArtifactError(message)
            rebuilt = _rebuild_chain_states(self["reference_states"][origin_index:], self._arrays.pop(name))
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
            # The archive reads lazily from the verified file; an in-place rewrite since the check would feed unverified bytes.
            self._verified.require_unchanged()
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
        self._handle.close()
        self._arrays.clear()
        self._chains.clear()
        self._closed = True


def _stored_chain_lengths(summaries: Sequence[TransientSequenceRecordSummary]) -> dict[str, int]:
    """Return the state count each stored chain of one case keeps: its longest record's available horizon."""
    lengths: dict[str, int] = {}
    for summary in summaries:
        lengths[summary.chain_id] = max(lengths.get(summary.chain_id, 0), summary.available_horizon)
    return lengths


def _load_case_payload(root: Path, row: Mapping[str, Any], chain_lengths: Mapping[str, int]) -> _TransientCasePayload:
    """Open one digest-validated case bundle without eagerly decompressing its fields."""
    path = _require_relative_payload(root, row["payload_path"])
    return _TransientCasePayload(path, expected_sha256=str(row["payload_sha256"]), chain_lengths=chain_lengths)


def _record_from_row(row: Mapping[str, Any], payload: _TransientCasePayload) -> TransientSequenceRecord:
    """Reconstruct one exact row record from its selected case bundle prefix."""
    required_common = {
        "physical_times",
        "stored_positions",
        "reference_states",
        "temporal_mask",
        "boundary_conditioning",
        "static_conditioning",
        "scalar_conditioning",
        "state_order",
        "state_units",
        "static_order",
        "boundary_order",
        "scalar_order",
    }
    if not required_common.issubset(payload):
        message = "Transient case bundle lacks shared evidence."
        raise TransientSequenceArtifactError(message)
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
    chain = _nonempty_text(row["chain_id"], label="summary chain_id")
    prefix = f"chain_{chain}_"
    needed = {f"{prefix}{suffix}" for suffix in _CHAIN_FIELDS}
    if not needed.issubset(payload):
        message = "Transient case bundle lacks the selected prediction chain."
        raise TransientSequenceArtifactError(message)
    available = int(row["available_horizon"])
    origin = int(row["origin_index"])
    state_count = available + 1
    reference_states = payload["reference_states"][origin : origin + state_count]
    predicted_states = payload.chain_states(chain, origin)[:state_count]
    prediction_available = payload[f"{prefix}prediction_available"][:available]
    computed_mask = prediction_available[:, None, None, None]
    with np.errstate(invalid="ignore", over="ignore"):
        predicted_increments = predicted_states[1:] - predicted_states[:-1]
    try:
        requested: RequestedHorizon = "full" if row["requested_horizon"] == "full" else float(row["requested_horizon"])
        record = TransientSequenceRecord(
            mode=cast("EvaluationMode", row["mode"]),
            case_id=str(row["case_id"]),
            dataset_role=cast("DatasetRole", row["dataset_role"]),
            origin_index=origin,
            requested_horizon=requested,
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
            prediction_physical_invalid_mask=transient_validity.prediction_physical_invalid_mask(predicted_states[1:]) & computed_mask,
            prediction_validity=json.loads(str(row["prediction_validity_json"])),
            temporal_mask=payload["temporal_mask"][origin : origin + state_count],
            static_conditioning=payload["static_conditioning"],
            boundary_conditioning=payload["boundary_conditioning"][origin : origin + available],
            scalar_conditioning=payload["scalar_conditioning"],
            identity=json.loads(str(row["identity_json"])),
            target=json.loads(str(row["target_json"])),
            timing=json.loads(str(row["timing_json"])),
            exclusion=json.loads(str(row["exclusion_json"])),
        ).validated()
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        message = f"Transient sequence summary row is invalid: {error}"
        raise TransientSequenceArtifactError(message) from error
    if record.record_id != row["record_id"]:
        message = "Transient sequence record identity contradicts its summary row."
        raise TransientSequenceArtifactError(message)
    return record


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


@dataclass(slots=True)
class TransientSequenceArtifactIndex:
    """Hold a validated manifest with bounded on-demand case-bundle loading."""

    root: Path
    dataset_name: str
    dataset_role: DatasetRole
    summaries: tuple[TransientSequenceRecordSummary, ...]
    unavailable_horizons: tuple[dict[str, Any], ...]
    frame: pd.DataFrame
    provenance: Mapping[str, Any]
    identity_sha256: str
    cache_limit: int = 1
    _rows: dict[str, Mapping[str, Any]] = field(default_factory=dict, repr=False)
    _case_cache: OrderedDict[str, _TransientCasePayload] = field(default_factory=OrderedDict, init=False, repr=False)
    _record_cache: dict[str, TransientSequenceRecord] = field(default_factory=dict, init=False, repr=False)
    _chain_lengths: dict[str, dict[str, int]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the bounded cache and manifest-record correspondence."""
        if isinstance(self.cache_limit, bool) or not isinstance(self.cache_limit, int) or self.cache_limit < 1:
            message = "Transient sequence cache_limit must be a positive integer."
            raise TypeError(message)
        record_ids = tuple(summary.record_id for summary in self.summaries)
        if not record_ids or len(record_ids) != len(set(record_ids)) or set(self._rows) != set(record_ids):
            message = "Transient sequence index rows contradict its summary inventory."
            raise TransientSequenceArtifactError(message)
        self._chain_lengths = {
            case_id: _stored_chain_lengths([summary for summary in self.summaries if summary.case_id == case_id]) for case_id in self.case_ids
        }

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
        """Return the number of currently decompressed case bundles."""
        return len(self._case_cache)

    def _payload(self, row: Mapping[str, Any]) -> _TransientCasePayload:
        case_id = str(row["case_id"])
        cached = self._case_cache.pop(case_id, None)
        if cached is not None:
            self._case_cache[case_id] = cached
            return cached
        payload = _load_case_payload(self.root, row, self._chain_lengths[case_id])
        self._case_cache[case_id] = payload
        while len(self._case_cache) > self.cache_limit:
            evicted, evicted_payload = self._case_cache.popitem(last=False)
            evicted_payload.close()
            for record_id, candidate in tuple(self._rows.items()):
                if str(candidate["case_id"]) == evicted:
                    self._record_cache.pop(record_id, None)
        return payload

    def record(self, record_id: str) -> TransientSequenceRecord:
        """Reconstruct one row from its bounded cached case bundle."""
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
        """Close cached NPZ handles and release reconstructed records."""
        for payload in self._case_cache.values():
            payload.close()
        self._case_cache.clear()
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


def _summary_from_row(  # noqa: C901
    root: Path, row: Mapping[str, Any], *, dataset_role: DatasetRole
) -> TransientSequenceRecordSummary:
    """Validate one compact record row without decompressing its case bundle."""
    if set(row) != _SUMMARY_COLUMNS:
        message = "Transient sequence summary columns do not match the current schema; rebuild this artifact role with --rebuild."
        raise TransientSequenceArtifactError(message)
    if row["schema_kind"] != TRANSIENT_SEQUENCE_SCHEMA_KIND or row["dataset_role"] != dataset_role:
        message = "Transient sequence summary schema kind or Dataset role is incompatible."
        raise TransientSequenceArtifactError(message)
    mode = row["mode"]
    if mode not in {"teacher_forced_one_step", "autonomous_full", "rolling_origin"}:
        message = "Transient sequence summary contains an unsupported mode."
        raise TransientSequenceArtifactError(message)
    case_id = _nonempty_text(row["case_id"], label="summary case_id")
    origin = _nonnegative_int(row["origin_index"], label="summary origin_index")
    available = _nonnegative_int(row["available_horizon"], label="summary available_horizon")
    trajectory_length = _nonnegative_int(row["trajectory_length"], label="summary trajectory_length")
    _require_relative_payload(root, row["payload_path"])
    payload_digest = _nonempty_text(
        row["payload_sha256"],
        label="summary payload_sha256",
    )
    try:
        identity = validate_sequence_identity(json.loads(str(row["identity_json"])), case_id=case_id, dataset_role=dataset_role)
        target = _validate_target(json.loads(str(row["target_json"])))
        timing = _json_copy(json.loads(str(row["timing_json"])), label="sequence timing")
        exclusion = _validate_exclusion(json.loads(str(row["exclusion_json"])))
        prediction_validity = transient_validity.validate_prediction_validity_document(json.loads(str(row["prediction_validity_json"])))
        step = identity["evaluation_step"]
        requested = _requested_horizon(
            "full" if row["requested_horizon"] == "full" else float(row["requested_horizon"]),
            available=available,
            time_step_h=step["time_step_h"],
            mode=mode,
        )
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        message = f"Transient sequence summary JSON is invalid: {error}"
        raise TransientSequenceArtifactError(message) from error
    origin_time = float(row["origin_time"])
    stride = domain.time_axis.step_stride(step["time_step_h"], step["stored_interval_h"])
    if (
        available < 1
        or trajectory_length < _MINIMUM_TRAJECTORY_STATES
        or origin + available >= trajectory_length
        or (row["time_step_h"], row["step_mode"]) != (step["time_step_h"], step["step_mode"])
        or abs(origin_time - origin * stride * step["stored_interval_h"]) > _TOLERANCE_H
    ):
        message = "Transient sequence summary horizon or evaluated-step evidence is contradictory."
        raise TransientSequenceArtifactError(message)
    record_id = _nonempty_text(row["record_id"], label="summary record_id")
    if record_id != _record_id(
        mode,
        case_id,
        dataset_role,
        stored_positions=(origin * stride, (origin + available) * stride),
        origin_time_h=origin_time,
        elapsed_time_h=float(row["elapsed_physical_time"]),
        requested_horizon=requested,
        identity=identity,
    ):
        message = "Transient sequence summary record identity is invalid."
        raise TransientSequenceArtifactError(message)
    if (
        row["inference_airflow_source"] != identity["inference_airflow_source"]
        or row["model_kind"] != identity["model_kind"]
        or row["predicted_negative_water"] != target["predicted_negative_water"]
        or row["prediction_validity_status"] != prediction_validity["status"]
        or prediction_validity["mode"] != mode
        or prediction_validity["origin_index"] != origin
        or prediction_validity["requested_step_count"] != available
    ):
        message = "Transient sequence summary duplicates contradict identity, target or prediction-validity JSON."
        raise TransientSequenceArtifactError(message)
    chain_id = _nonempty_text(row["chain_id"], label="summary chain_id")
    raw_statistics = row["metric_statistics_json"]
    metric_statistics: Mapping[str, Mapping[str, object]] | None = None
    if raw_statistics is not None:
        try:
            parsed_statistics = json.loads(str(raw_statistics))
        except json.JSONDecodeError as error:
            message = "Transient record metric statistics are not valid JSON."
            raise TransientSequenceArtifactError(message) from error
        if not isinstance(parsed_statistics, dict) or set(parsed_statistics) != {
            "cumulative",
            "endpoint",
            "diagnostics",
        }:
            message = "Transient record metric statistics are invalid."
            raise TransientSequenceArtifactError(message)
        metric_scope_fields = {
            "classification",
            "available",
            "unavailable_reason",
            "required_value_count",
            "computed_value_count",
            "finite_value_count",
            "nonfinite_value_count",
            "statistics",
        }
        for scope in ("cumulative", "endpoint"):
            state = parsed_statistics[scope]
            if (
                not isinstance(state, dict)
                or set(state) != metric_scope_fields
                or state["classification"] != "REQUIRES_ALL_FINITE_VALUES"
                or not isinstance(state["available"], bool)
            ):
                message = "Transient record metric availability evidence is invalid."
                raise TransientSequenceArtifactError(message)
            counts = tuple(
                state[name]
                for name in (
                    "required_value_count",
                    "computed_value_count",
                    "finite_value_count",
                    "nonfinite_value_count",
                )
            )
            if (
                any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts)
                or state["required_value_count"] < 1
                or state["computed_value_count"] > state["required_value_count"]
                or state["finite_value_count"] + state["nonfinite_value_count"] != state["computed_value_count"]
            ):
                message = "Transient record metric support counts are invalid."
                raise TransientSequenceArtifactError(message)
            metric_available = state["computed_value_count"] == state["required_value_count"] == state["finite_value_count"]
            if state["available"] is not metric_available:
                message = "Transient record metric status contradicts its exact support."
                raise TransientSequenceArtifactError(message)
            if metric_available:
                if state["unavailable_reason"] is not None or not isinstance(
                    state["statistics"],
                    dict,
                ):
                    message = "Available transient metrics require sufficient statistics."
                    raise TransientSequenceArtifactError(message)
                transient_metrics.TransientMetricAccumulator.from_state_dict(state["statistics"])
            elif not isinstance(state["unavailable_reason"], str) or not state["unavailable_reason"] or state["statistics"] is not None:
                message = "Unavailable transient metrics require one reason and null statistics."
                raise TransientSequenceArtifactError(message)
        diagnostics = parsed_statistics["diagnostics"]
        diagnostic_fields = {
            "plausibility": {
                "inspected_values",
                "nonfinite_values",
                "negative_moisture_values",
                "relative_humidity_bound_violations",
                "temperature_range_violations",
            },
            "stability": {
                "increment_count",
                "nonfinite_increment_count",
                "oscillatory_increment_count",
                "abnormal_growth_count",
            },
        }
        if (
            not isinstance(diagnostics, dict)
            or set(diagnostics) != {"classification", *diagnostic_fields}
            or diagnostics["classification"] != "PHYSICAL_VALIDITY_METRIC"
        ):
            message = "Transient record diagnostic statistics are invalid."
            raise TransientSequenceArtifactError(message)
        for label, fields in diagnostic_fields.items():
            values = diagnostics[label]
            if (
                not isinstance(values, dict)
                or set(values) != fields
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values.values())
            ):
                message = f"Transient record {label} statistics are invalid."
                raise TransientSequenceArtifactError(message)
        metric_statistics = cast(
            "Mapping[str, Mapping[str, object]]",
            parsed_statistics,
        )
    return TransientSequenceRecordSummary(
        record_id=record_id,
        mode=cast("EvaluationMode", mode),
        case_id=case_id,
        dataset_role=dataset_role,
        origin_index=origin,
        requested_horizon=requested,
        available_horizon=available,
        trajectory_length=trajectory_length,
        origin_time=origin_time,
        time_step_h=step["time_step_h"],
        step_mode=step["step_mode"],
        last_regular_time_h=float(row["last_regular_time_h"]),
        elapsed_physical_time=float(row["elapsed_physical_time"]),
        payload_path=str(row["payload_path"]),
        payload_sha256=payload_digest,
        chain_id=chain_id,
        metric_statistics=metric_statistics,
        prediction_validity=prediction_validity,
        identity=identity,
        target=target,
        timing=timing,
        exclusion=exclusion,
    )


def _validate_chain_storage(summaries: Sequence[TransientSequenceRecordSummary]) -> None:
    """Require each chain to be stored by an owner chain of its case with the same origin and at least its longest horizon."""
    stored: dict[tuple[str, str], str] = {}
    origin: dict[tuple[str, str], int] = {}
    longest: dict[tuple[str, str], int] = {}
    contradictory = False
    for summary in summaries:
        step = summary.identity["evaluation_step"]
        origin_position = summary.origin_index * domain.time_axis.step_stride(step["time_step_h"], step["stored_interval_h"])
        chain = _chain_id_from_coordinates(mode=summary.mode, evaluation_step=step, origin_position=origin_position)
        key = (summary.case_id, chain)
        contradictory |= stored.setdefault(key, summary.chain_id) != summary.chain_id
        origin[key] = summary.origin_index
        longest[key] = max(longest.get(key, 0), summary.available_horizon)
    if contradictory or any(
        stored.get((case_id, owner)) != owner or origin[case_id, owner] != origin[case_id, chain] or longest[case_id, owner] < longest[case_id, chain]
        for (case_id, chain), owner in stored.items()
    ):
        message = "Transient sequence prediction-chain identity is invalid."
        raise TransientSequenceArtifactError(message)


def validate_transient_sequence_payload_inventory(
    index: TransientSequenceArtifactIndex,
) -> None:
    """Validate case-bundle field inventories without decompressing numerical arrays."""
    if not isinstance(index, TransientSequenceArtifactIndex):
        message = "Transient payload inventory validation requires one admitted index."
        raise TypeError(message)
    common_fields = {
        "physical_times",
        "stored_positions",
        "reference_states",
        "temporal_mask",
        "boundary_conditioning",
        "static_conditioning",
        "scalar_conditioning",
        "state_order",
        "state_units",
        "static_order",
        "boundary_order",
        "scalar_order",
    }
    for case_id in index.case_ids:
        summaries = tuple(summary for summary in index.summaries if summary.case_id == case_id)
        path = _require_relative_payload(index.root, summaries[0].payload_path)
        chain_fields = {f"chain_{summary.chain_id}_{suffix}" for summary in summaries for suffix in _CHAIN_FIELDS}
        changed = TransientSequenceArtifactError(f"Transient case payload digest changed: {path}")
        with (
            common.serialization.open_verified_file(path, summaries[0].payload_sha256, changed) as verified,
            np.load(verified.stream, allow_pickle=False) as loaded,
        ):
            actual = set(loaded.files)
            try:
                verified.require_unchanged()
            except OSError as error:
                message = f"Transient case payload changed while it was read: {path}"
                raise TransientSequenceArtifactError(message) from error
        if actual != common_fields.union(chain_fields):
            message = f"Transient case payload field inventory contradicts its summary for case {case_id!r}."
            raise TransientSequenceArtifactError(message)


def _manifest_npz_digests(outputs: Any) -> dict[str, str]:
    """Return the recorded digest for each NPZ payload through the shared manifest contract."""
    try:
        return contracts.manifest_npz_digests(outputs)
    except ValueError as error:
        raise TransientSequenceArtifactError(str(error)) from error


def _require_output_structure(artifact_root: Path, outputs: Any) -> None:
    """Bind the on-disk payload set to the recorded manifest through the shared structure check."""
    try:
        contracts.require_output_structure(artifact_root, outputs)
    except ValueError as error:
        raise TransientSequenceArtifactError(str(error)) from error


def _validate_case_payload_manifest(
    root: Path,
    paths_by_case: Mapping[str, set[tuple[str, str]]],
    outputs: Any,
) -> None:
    """Bind each case summary payload digest to the already-verified output manifest."""
    manifest_npz_digests = _manifest_npz_digests(outputs)
    case_paths = {next(iter(values))[0] for values in paths_by_case.values()}
    if set(manifest_npz_digests) != case_paths:
        message = "Transient artifact output manifest does not match its case payload inventory."
        raise TransientSequenceArtifactError(message)
    for case_id, values in paths_by_case.items():
        payload_path, payload_digest = next(iter(values))
        if payload_path != _case_payload_path(case_id).as_posix():
            message = "Transient case payload path contradicts its exact case identity."
            raise TransientSequenceArtifactError(message)
        _require_relative_payload(root, payload_path)
        if manifest_npz_digests[payload_path] != payload_digest:
            message = "Transient case payload digest contradicts the output manifest."
            raise TransientSequenceArtifactError(message)


def _index_from_admitted_frame(
    artifact_root: Path,
    *,
    provenance: Mapping[str, Any],
    frame: pd.DataFrame,
    cache_limit: int,
) -> TransientSequenceArtifactIndex:
    """Build one strict lazy index from already-admitted output digests and rows."""
    dataset = provenance["dataset"]
    if not isinstance(dataset, Mapping):
        message = "Transient artifact Dataset provenance must be a mapping."
        raise TypeError(message)
    dataset_name = common.paths.validate_logical_name(
        dataset.get("name"),
        label="artifact dataset.name",
    )
    dataset_role = dataset.get("role")
    if dataset_role not in DATASET_ROLES:
        message = f"Transient artifact Dataset role must be one of {list(DATASET_ROLES)}."
        raise TransientSequenceArtifactError(message)
    if frame.empty or "record_id" not in frame or frame["record_id"].duplicated().any():
        message = "Transient artifact summary must contain unique non-empty records."
        raise TransientSequenceArtifactError(message)
    rows = tuple(cast("Mapping[str, Any]", row) for row in frame.to_dict(orient="records"))
    admitted_role = cast("DatasetRole", dataset_role)
    summaries = tuple(
        _summary_from_row(
            artifact_root,
            row,
            dataset_role=admitted_role,
        )
        for row in rows
    )
    _validate_chain_storage(summaries)
    paths_by_case: dict[str, set[tuple[str, str]]] = {}
    for summary in summaries:
        paths_by_case.setdefault(summary.case_id, set()).add(
            (summary.payload_path, summary.payload_sha256),
        )
    if any(len(paths) != 1 for paths in paths_by_case.values()):
        message = "One exact transient case must share exactly one case payload path and digest."
        raise TransientSequenceArtifactError(message)
    if len({summary.payload_path for summary in summaries}) != len(paths_by_case):
        message = "Transient case payload path is shared across distinct cases."
        raise TransientSequenceArtifactError(message)
    _validate_case_payload_manifest(
        artifact_root,
        paths_by_case,
        provenance["outputs"],
    )
    statistic_capabilities = {summary.metric_statistics is not None for summary in summaries}
    if len(statistic_capabilities) != 1:
        message = "Transient metric-statistic capability must be present for all records or none."
        raise TransientSequenceArtifactError(message)
    availability = provenance["availability"]
    if not isinstance(availability, Mapping) or set(availability) != {
        "available_record_count",
        "unavailable_horizon_count",
        "unavailable_horizons",
    }:
        message = "Transient artifact availability evidence is invalid."
        raise TransientSequenceArtifactError(message)
    unavailable = availability["unavailable_horizons"]
    if (
        availability["available_record_count"] != len(summaries)
        or not isinstance(unavailable, list)
        or availability["unavailable_horizon_count"] != len(unavailable)
    ):
        message = "Transient artifact availability counts contradict payload contents."
        raise TransientSequenceArtifactError(message)
    try:
        validated_unavailable = tuple(UnavailableHorizon(**item).as_dict() for item in unavailable)
    except TypeError as error:
        message = f"Transient unavailable-horizon evidence does not match the current schema; rebuild this artifact role with --rebuild: {error}"
        raise TransientSequenceArtifactError(message) from error
    return TransientSequenceArtifactIndex(
        artifact_root,
        dataset_name,
        admitted_role,
        summaries,
        validated_unavailable,
        frame,
        provenance,
        str(provenance["identity_sha256"]),
        cache_limit,
        {summary.record_id: row for summary, row in zip(summaries, rows, strict=True)},
    )


def load_transient_sequence_artifact_index(root: Path | str, *, cache_limit: int = 1) -> TransientSequenceArtifactIndex:
    """Admit a complete sequence manifest without opening case numerical payloads."""
    artifact_root = Path(root).expanduser().resolve(strict=True)
    marker = contracts.artifact_provenance_path(artifact_root)
    if not marker.is_file() or marker.is_symlink():
        message = f"Transient artifact completion marker is missing or unsafe: {marker}"
        raise FileNotFoundError(message)
    with marker.open("r", encoding="utf-8") as handle:
        provenance = json.load(handle)
    required = {
        "artifact_kind",
        "task",
        "producer",
        "run",
        "dataset",
        "evaluation",
        "spatial_representation",
        "runtime",
        "lineage",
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
    _require_output_structure(artifact_root, provenance["outputs"])
    identity_document = _scientific_identity_document(provenance)
    if provenance["identity_sha256"] != common.serialization.canonical_json_sha256(identity_document):
        message = "Transient artifact identity digest is invalid."
        raise TransientSequenceArtifactError(message)
    if not isinstance(provenance["spatial_representation"], dict) or not provenance["spatial_representation"]:
        message = "Transient artifact role spatial representation must be a non-empty mapping."
        raise TransientSequenceArtifactError(message)
    run = provenance["run"]
    if not isinstance(run, dict) or "parent_experiment" not in run:
        message = "Transient artifact run provenance lacks parent experiment evidence."
        raise TransientSequenceArtifactError(message)
    _validate_parent_experiment_evidence(run["parent_experiment"])
    dataset = provenance["dataset"]
    if not isinstance(dataset, dict):
        message = "Transient artifact Dataset provenance must be a mapping."
        raise TypeError(message)
    common.paths.validate_logical_name(dataset.get("name"), label="artifact dataset.name")
    if dataset.get("role") not in DATASET_ROLES:
        message = f"Transient artifact Dataset role must be one of {list(DATASET_ROLES)}."
        raise TransientSequenceArtifactError(message)
    parquet_files = sorted(artifact_root.glob("*.parquet"))
    if len(parquet_files) != 1 or parquet_files[0].name != common.paths.ANALYSIS_ARTIFACTS_FILENAME:
        message = f"Transient artifact Parquet must be exactly {common.paths.ANALYSIS_ARTIFACTS_FILENAME}."
        raise TransientSequenceArtifactError(message)
    frame = pd.read_parquet(parquet_files[0])
    return _index_from_admitted_frame(
        artifact_root,
        provenance=provenance,
        frame=frame,
        cache_limit=cache_limit,
    )


def load_transient_sequence_artifact(root: Path | str) -> LoadedTransientSequenceArtifact:
    """Read every record reconstructed from strict indexed case bundles."""
    index = load_transient_sequence_artifact_index(root)
    records = index.records()
    if any(record.dataset_role != index.dataset_role for record in records):
        message = "Transient artifact records contradict the role-level Dataset identity."
        raise TransientSequenceArtifactError(message)
    return LoadedTransientSequenceArtifact(
        index.root, index.dataset_name, index.dataset_role, records, index.unavailable_horizons, index.frame, index.provenance, index.identity_sha256
    )
