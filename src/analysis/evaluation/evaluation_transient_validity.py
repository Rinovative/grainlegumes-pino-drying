"""Classify transient artifact predictions without altering model output values.

Responsibilities:
  - Classify raw scaled outputs, physical increments and reconstructed states
  - Apply the task's physical-bound diagnostic to admitted reconstructed states
  - Locate invalid predictions and retain stage and channel denominators
  - Keep each channel's first physical-bound violation (step, transition and time) per record and per case
  - Aggregate the diagnostics of a case's unique prediction chains

Design principles:
  - Computed-prefix availability remains separate from raw numerical validity
  - Nonfinite and physical-domain violations remain explicit analysis evidence
  - Diagnostics are computed from the arrays without repairing their values

This module does NOT:
  - Relax Source, Dataset, reference, scaling or grid admission
  - Clamp predictions, run models or publish sequence payloads
  - Own the status vocabulary and channel count format shared with steady flow
"""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from src import common
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.domain.tasks import domain_task_transient_drying as drying

from . import evaluation_prediction_validity as validity_contract

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

STATE_ORDER: Final = tuple(field.name for field in transient_contract.TRANSIENT_STEP_CONTRACT.dynamic_state)
_STATUS_PRECEDENCE: Final[dict[str, int]] = {status: rank for rank, status in enumerate(validity_contract.PREDICTION_VALIDITY_STATUSES)}
_STAGE_NAMES: Final = (
    "raw_scaled_model_output",
    "decoded_physical_increment",
    "reconstructed_state",
)
_MINIMUM_PREDICTION_RANK: Final = 3


def _prediction_array(value: Any, *, label: str) -> np.ndarray:
    """Admit one real prediction-stage array while retaining IEEE values."""
    array = np.asarray(value)
    if array.dtype.kind != "f" or array.ndim != _MINIMUM_PREDICTION_RANK + 1 or array.shape[1] != len(STATE_ORDER) or min(array.shape[-2:]) < 1:
        message = f"{label} must be one real [L,4,Y,X] array."
        raise ValueError(message)
    return np.ascontiguousarray(array)


def _availability(value: Any, *, length: int) -> np.ndarray:
    """Admit one computed-prefix mask, empty only for a prediction without a step."""
    array = np.asarray(value)
    if array.dtype != np.bool_ or array.shape != (length,) or (length > 0 and not bool(array.any())):
        message = "prediction_available must be one boolean [L] mask with at least one computed step."
        raise ValueError(message)
    computed = int(array.sum())
    expected = np.arange(length) < computed
    if not np.array_equal(array, expected):
        message = "prediction_available must identify one exact computed prefix."
        raise ValueError(message)
    return np.ascontiguousarray(array)


def _times(value: Any, *, length: int) -> np.ndarray:
    """Admit exact finite ascending state times."""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (length + 1,) or not np.isfinite(array).all() or not bool(np.all(np.diff(array) > 0.0)):
        message = "prediction validity requires finite ascending [L+1] physical times."
        raise ValueError(message)
    return np.ascontiguousarray(array)


def prediction_physical_invalid_mask(states: Any) -> np.ndarray:
    """Return finite reconstructed values of one admitted [L,4,Y,X] array outside the task's field domains."""
    return drying.physical_invalid_mask(_prediction_array(states, label="reconstructed_states"))


def _physical_contract() -> dict[str, Any]:
    """Return the persisted physical-validity rule."""
    return {
        "T_kelvin_inclusive": list(drying.TEMPERATURE_RANGE_K),
        "phi_inclusive": list(drying.PHI_RANGE),
        "w_surf_minimum_inclusive": 0.0,
        "w_int_minimum_inclusive": 0.0,
        "excluded_corner_block": drying.EXCLUDED_CORNER_BLOCK,
    }


def _channel_counts(
    array: np.ndarray,
    available: np.ndarray,
    *,
    physical_invalid: np.ndarray | None,
) -> dict[str, dict[str, int]]:
    """Count exact computed values per state channel without filtering."""
    return validity_contract.channel_counts(
        array[available],
        STATE_ORDER,
        physical_invalid=None if physical_invalid is None else physical_invalid[available],
    )


def _first_invalid(
    *,
    stages: Sequence[tuple[str, np.ndarray]],
    physical_invalid: np.ndarray,
    available: np.ndarray,
    times: np.ndarray,
    mode: str,
    origin_index: int,
) -> dict[str, Any] | None:
    """Locate the first chronological raw or physical invalid value."""
    for step in range(len(available)):
        if not available[step]:
            break
        for stage_name, values in stages:
            locations = np.argwhere(~np.isfinite(values[step]))
            if locations.size:
                channel, y_index, x_index = (int(item) for item in locations[0])
                return {
                    "kind": validity_contract.NONFINITE,
                    "stage": stage_name,
                    "mode": mode,
                    "origin_index": origin_index,
                    "rollout_step": step + 1,
                    "transition_index": origin_index + step,
                    "physical_time": float(times[step + 1]),
                    "channel": STATE_ORDER[channel],
                    "channel_index": channel,
                    "spatial_index": [y_index, x_index],
                }
        locations = np.argwhere(physical_invalid[step])
        if locations.size:
            channel, y_index, x_index = (int(item) for item in locations[0])
            return {
                "kind": validity_contract.FINITE_BUT_PHYSICALLY_INVALID,
                "stage": "reconstructed_state",
                "mode": mode,
                "origin_index": origin_index,
                "rollout_step": step + 1,
                "transition_index": origin_index + step,
                "physical_time": float(times[step + 1]),
                "channel": STATE_ORDER[channel],
                "channel_index": channel,
                "spatial_index": [y_index, x_index],
            }
    return None


def _first_bound_violations(
    *,
    physical_invalid: np.ndarray,
    available: np.ndarray,
    times: np.ndarray,
    origin_index: int,
) -> dict[str, dict[str, Any] | None]:
    """Return each state channel's first computed step with a finite value outside its physical bounds."""
    computed = int(available.sum())
    result: dict[str, dict[str, Any] | None] = {}
    for channel_index, channel in enumerate(STATE_ORDER):
        steps = np.flatnonzero(physical_invalid[:computed, channel_index].any(axis=(-2, -1)))
        step = int(steps[0]) + 1 if steps.size else None
        result[channel] = (
            None if step is None else {"rollout_step": step, "transition_index": origin_index + step - 1, "physical_time": float(times[step])}
        )
    return result


def build_prediction_validity(
    *,
    scaled_model_outputs: Any,
    decoded_physical_increments: Any,
    reconstructed_states: Any,
    prediction_available: Any,
    physical_times: Any,
    mode: str,
    origin_index: int,
) -> dict[str, Any]:
    """Build exact JSON-safe prediction diagnostics for one sequence record."""
    if not isinstance(mode, str) or not mode:
        msg = "Prediction validity mode must be non-empty text."
        raise TypeError(msg)
    if isinstance(origin_index, bool) or not isinstance(origin_index, Integral) or origin_index < 0:
        msg = "Prediction validity origin_index must be non-negative."
        raise ValueError(msg)
    scaled = _prediction_array(
        scaled_model_outputs,
        label="scaled_model_outputs",
    )
    decoded = _prediction_array(
        decoded_physical_increments,
        label="decoded_physical_increments",
    )
    states = _prediction_array(
        reconstructed_states,
        label="reconstructed_states",
    )
    if scaled.shape != decoded.shape or scaled.shape != states.shape:
        message = "Prediction validity stage arrays must have one exact shared shape."
        raise ValueError(message)
    available = _availability(prediction_available, length=scaled.shape[0])
    times = _times(physical_times, length=scaled.shape[0])
    physical_invalid = prediction_physical_invalid_mask(states)
    stages = (
        ("raw_scaled_model_output", scaled),
        ("decoded_physical_increment", decoded),
        ("reconstructed_state", states),
    )
    nonfinite_count = sum(int((~np.isfinite(values[available])).sum()) for _name, values in stages)
    physical_invalid_count = int(physical_invalid[available].sum())
    if nonfinite_count:
        status: validity_contract.PredictionValidityStatus = validity_contract.NONFINITE
    elif physical_invalid_count:
        status = validity_contract.FINITE_BUT_PHYSICALLY_INVALID
    else:
        status = validity_contract.VALID
    computed_steps = int(available.sum())
    uncomputed_steps = len(available) - computed_steps
    if uncomputed_steps and not nonfinite_count:
        message = "An uncomputed prediction tail requires preserved non-finite model evidence."
        raise ValueError(message)
    stage_counts = {
        name: {
            "physical_validity_defined": name == "reconstructed_state",
            "channels": _channel_counts(
                values,
                available,
                physical_invalid=(physical_invalid if name == "reconstructed_state" else None),
            ),
        }
        for name, values in stages
    }
    result = {
        "status": status,
        "count_scope": "all_evaluation_grid_cells_in_computed_model_outputs",
        "mode": mode,
        "origin_index": int(origin_index),
        "requested_step_count": len(available),
        "computed_step_count": computed_steps,
        "uncomputed_step_count": uncomputed_steps,
        "uncomputed_value_count": (uncomputed_steps * len(STATE_ORDER) * scaled.shape[-2] * scaled.shape[-1]),
        "channels": stage_counts["reconstructed_state"]["channels"],
        "stages": stage_counts,
        "first_invalid": _first_invalid(
            stages=stages,
            physical_invalid=physical_invalid,
            available=available,
            times=times,
            mode=mode,
            origin_index=int(origin_index),
        ),
        "first_bound_violation": _first_bound_violations(
            physical_invalid=physical_invalid, available=available, times=times, origin_index=int(origin_index)
        ),
        "physical_contract": _physical_contract(),
    }
    common.serialization.canonical_json_sha256(result)
    return result


def _earliest_bound_violations(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any] | None]:
    """Return per channel the earliest first bound violation over a case's records, by physical time then transition."""
    result: dict[str, dict[str, Any] | None] = {}
    for channel in STATE_ORDER:
        entries = [
            cast("Mapping[str, Any]", entry) for entry in (record["first_bound_violation"][channel] for record in records) if entry is not None
        ]
        result[channel] = None if not entries else dict(min(entries, key=lambda item: (float(item["physical_time"]), int(item["transition_index"]))))
    return result


def aggregate_case_prediction_validity(
    *,
    case_id: str,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate unique-chain record diagnostics into one exact case summary."""
    if not isinstance(case_id, str) or not case_id or not records:
        msg = "Case prediction validity requires an ID and records."
        raise ValueError(msg)
    status = cast(
        "validity_contract.PredictionValidityStatus",
        max(
            (str(value["status"]) for value in records),
            key=_STATUS_PRECEDENCE.__getitem__,
        ),
    )

    def sum_channels(
        source: Sequence[Mapping[str, Any]],
    ) -> dict[str, dict[str, int]]:
        return {channel: {name: sum(int(item[channel][name]) for item in source) for name in sorted(source[0][channel])} for channel in STATE_ORDER}

    stage_summary = {
        stage: {
            "physical_validity_defined": records[0]["stages"][stage]["physical_validity_defined"],
            "channels": sum_channels([value["stages"][stage]["channels"] for value in records]),
        }
        for stage in _STAGE_NAMES
    }
    invalid = [cast("Mapping[str, Any]", value["first_invalid"]) for value in records if value["first_invalid"] is not None]
    first_invalid = (
        None
        if not invalid
        else dict(
            min(
                invalid,
                key=lambda item: (
                    float(item["physical_time"]),
                    int(item["transition_index"]),
                    int(item["channel_index"]),
                    tuple(int(index) for index in item["spatial_index"]),
                ),
            )
        )
    )
    result = {
        "case_id": case_id,
        "status": status,
        "unique_prediction_chain_count": len(records),
        "requested_step_count": sum(int(value["requested_step_count"]) for value in records),
        "computed_step_count": sum(int(value["computed_step_count"]) for value in records),
        "uncomputed_step_count": sum(int(value["uncomputed_step_count"]) for value in records),
        "uncomputed_value_count": sum(int(value["uncomputed_value_count"]) for value in records),
        "channels": sum_channels([cast("Mapping[str, Any]", value["channels"]) for value in records]),
        "stages": stage_summary,
        "first_invalid": first_invalid,
        "first_bound_violation": _earliest_bound_violations(records),
    }
    common.serialization.canonical_json_sha256(result)
    return result
