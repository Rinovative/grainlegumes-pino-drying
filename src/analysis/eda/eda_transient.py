"""Define semantic completed-output exploratory analysis for transient drying.

Responsibilities:
  - Summarize physical trajectories on exact physical-time support, or over the drying phase (``time_ui.phase_cohort``) from completion evidence
  - Report target attainment, censoring, supported schedules, and runtime evidence
  - Assemble backend-neutral scientific views from admitted stored cases on their stored clock, a case of one regular
    state before an early exact stop included, and admit a frame only when every case's stored times form a regular clock
    from zero at its declared stored interval

Design principles:
  - Canonical HDF5 remains the completed-case provenance and diagnostic authority
  - PT and HDF5 stored cases share one frame builder; frames hold no pairs or boundary rows,
    which derive at a named model step from the case's inlet schedule
  - Incompatible physical channels remain separate throughout every reduction
  - A completion record enters only through the Dataset validator Evaluation uses; one it refuses is omitted as invalid
    completion evidence and its case is unknown to the drying phase, counted but never pooled

This module does NOT:
  - Run Training or inference, calculate surrogate errors, or derive speedup
  - Parse Generation sidecars, solver logs, scheduler output, or source CSV files
  - Treat exact-stop diagnostic states as learned transitions or rollout targets
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Any, Final, cast

import numpy as np
import pandas as pd

from src import domain, generation
from src.analysis.presentation import analysis_presentation_tables as presentation_tables
from src.analysis.ui import analysis_ui_time as time_ui
from src.datasets.contracts import dataset_contracts_transient as transient_contract

from . import eda_tables as tables

_TRANSIENT_TASK_ID: Final = transient_contract.TRANSIENT_PROFILE_ID
_REQUIRED_COLUMNS: Final = (
    "state_trajectories",
    "static_fields",
    "scalar_conditioning",
    "time",
    "meta",
)
_TARGET_GAP_SIGN: Final = "positive_still_too_wet_negative_below_target"
# The canonical moisture context a case's completion evidence carries beside the Dataset completion record.
_COMPLETION_CONTEXT: Final = frozenset({"final_bulk_moisture_wb", "target_moisture_wb"})
_MINIMUM_SCHEDULE_NODE_COUNT: Final = 2
_SPATIAL_STATE_NDIM: Final = 3
_FRACTION_ROUNDOFF_TOLERANCE: Final = 4.0 * math.ulp(1.0)
_ACCOUNTING_FIELDS: Final = (
    "total_discovered_case_count",
    "failed_case_count",
    "incomplete_case_count",
    "exclusion_reasons",
    "case_accounting_scope",
)


def _finite_real_value(value: Any) -> float | None:
    """Return one finite real scalar without accepting booleans."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _within_unit_interval(value: float) -> bool:
    """Accept a physical fraction plus only machine-scale boundary roundoff."""
    lower_valid = value >= 0.0 or math.isclose(
        value,
        0.0,
        rel_tol=0.0,
        abs_tol=_FRACTION_ROUNDOFF_TOLERANCE,
    )
    upper_valid = value <= 1.0 or math.isclose(
        value,
        1.0,
        rel_tol=0.0,
        abs_tol=_FRACTION_ROUNDOFF_TOLERANCE,
    )
    return lower_valid and upper_valid


@dataclass(frozen=True, slots=True)
class SupportedScheduleSeries:
    """Hold one linearly evaluated schedule on exact simulated case support."""

    quantity: str
    unit: str
    physical_time_hours: np.ndarray
    values: np.ndarray
    final_time_hours: float

    def value_at(self, physical_time_hours: float) -> float:
        """Evaluate the maintained linear schedule without extrapolation."""
        if isinstance(physical_time_hours, bool):
            message = "Schedule evaluation time must be one finite scalar."
            raise TypeError(message)
        requested = float(physical_time_hours)
        if not math.isfinite(requested):
            message = "Schedule evaluation time must be one finite scalar."
            raise ValueError(message)
        lower = float(self.physical_time_hours[0])
        if requested < lower or requested > self.final_time_hours:
            message = f"Schedule evaluation time {requested:g} h is outside simulated support [{lower:g}, {self.final_time_hours:g}] h."
            raise ValueError(message)
        return float(
            np.interp(
                requested,
                self.physical_time_hours,
                self.values,
            )
        )


@dataclass(frozen=True, slots=True)
class TargetAttainmentDiagnostic:
    """Hold summary, case, reached-duration, group, and exclusion evidence."""

    summary: dict[str, Any]
    cases: pd.DataFrame
    reached_distribution: dict[str, Any]
    groups: pd.DataFrame
    exclusion_reasons: dict[str, int]


@dataclass(frozen=True, slots=True)
class CompletionTargetAnalysis:
    """Hold per-dataset outcome shares, exact cases, and omission accounting."""

    outcomes: pd.DataFrame
    cases: pd.DataFrame
    omissions: pd.DataFrame


def _state_contract() -> tuple[tuple[str, ...], dict[str, str]]:
    """Return canonical state order and units from the Dataset contract."""
    fields = transient_contract.TRANSIENT_STEP_CONTRACT.dynamic_state
    return tuple(field.name for field in fields), {field.name: field.unit for field in fields}


def _task_contract_digest() -> str:
    """Return the currently registered transient TaskSpec digest."""
    return domain.tasks.registry.get_task(_TRANSIENT_TASK_ID).contract_digest


def _semantic_mapping(value: object, *, label: str) -> Mapping[str, Any]:
    """Narrow one validated nested semantic value to a read-only mapping."""
    if not isinstance(value, Mapping):
        message = f"Transient EDA {label} must be a semantic mapping."
        raise TypeError(message)
    return value


def _require_case_accounting(metadata: tables.EDAMetadata) -> None:
    """Require the table's source to report its case accounting; a missing count is never read as zero."""
    missing = [key for key in _ACCOUNTING_FIELDS if getattr(metadata, key) is None]
    if missing:
        msg = f"Transient EDA frame from {metadata.dataset_backend or 'an unnamed source'!r} lacks case accounting {missing}."
        raise ValueError(msg)


def validate_transient_frame(frame: tables.EDATable) -> None:
    """Require one task-bound nested transient EDA table whose every case stores a regular clock at its declared interval."""
    if not isinstance(frame, presentation_tables.AnalysisTable):
        msg = "Transient EDA input must be an EDA table: a pandas DataFrame with its EDAMetadata."
        raise TypeError(msg)
    if frame.metadata.task_id != _TRANSIENT_TASK_ID:
        msg = "Transient EDA requires a transient_drying frame."
        raise ValueError(msg)
    if frame.metadata.task_contract_digest != _task_contract_digest():
        msg = "Transient EDA frame TaskSpec identity is stale or inconsistent."
        raise ValueError(msg)
    missing = [column for column in _REQUIRED_COLUMNS if column not in frame.rows.columns]
    if missing:
        msg = f"Transient EDA frame lacks required semantic columns: {missing}."
        raise ValueError(msg)
    state_names, _units = _state_contract()
    for case_id, row in frame.rows.iterrows():
        states = _semantic_mapping(
            row["state_trajectories"],
            label=f"case {case_id!r} state trajectories",
        )
        _semantic_mapping(row["static_fields"], label=f"case {case_id!r} static fields")
        _semantic_mapping(
            row["scalar_conditioning"],
            label=f"case {case_id!r} scalar conditioning",
        )
        time = _semantic_mapping(row["time"], label=f"case {case_id!r} time evidence")
        if tuple(states) != state_names:
            msg = f"Transient case {case_id!r} state order is not canonical."
            raise ValueError(msg)
        # A regular clock from zero at the declared interval; one state is admitted, as a case that stops within its first
        # stored interval holds no pair, but its states show.
        try:
            stored_clock(row)
        except ValueError as error:
            msg = f"Transient case {case_id!r} has an invalid physical-time axis: {error}"
            raise ValueError(msg) from error
        regular = np.asarray(time["regular_state_hours"], dtype=np.float64)
        valid_mask = np.asarray(time.get("valid_state_mask"))
        trajectory_length = time.get("trajectory_length")
        if valid_mask.dtype != np.dtype(bool) or valid_mask.shape != regular.shape or trajectory_length != int(np.count_nonzero(valid_mask)):
            msg = f"Transient case {case_id!r} has invalid trajectory-length or mask evidence."
            raise ValueError(msg)
        shapes = [np.asarray(states[name]).shape for name in state_names]
        if any(len(shape) != _SPATIAL_STATE_NDIM or shape[0] != regular.size for shape in shapes) or len(set(shapes)) != 1:
            msg = f"Transient case {case_id!r} state trajectories are not aligned."
            raise ValueError(msg)


def resolve_dynamic_channels(
    frame: tables.EDATable,
    channels: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Return a canonical ordered channel selection, defaulting to all states."""
    validate_transient_frame(frame)
    canonical, _units = _state_contract()
    if channels is None:
        return canonical
    if isinstance(channels, str):
        msg = "Dynamic channel selection must be a sequence, not one string."
        raise TypeError(msg)
    requested = tuple(channels)
    if not requested or len(requested) != len(set(requested)):
        msg = "Dynamic channel selection must be non-empty and unique."
        raise ValueError(msg)
    unknown = set(requested).difference(canonical)
    if unknown:
        msg = f"Unknown transient state channels: {sorted(unknown)}."
        raise ValueError(msg)
    requested_set = set(requested)
    return tuple(name for name in canonical if name in requested_set)


def _case_row(frame: tables.EDATable, case_id: str) -> pd.Series:
    """Return one exact case row by its public frame identity."""
    validate_transient_frame(frame)
    matches = np.flatnonzero(frame.rows.index.astype(str).to_numpy() == str(case_id))
    if matches.size != 1:
        msg = f"Transient EDA frame has no unique case {case_id!r}."
        raise KeyError(msg)
    return frame.rows.iloc[int(matches[0])]


def available_physical_times(
    frame: tables.EDATable,
    case_id: str,
    *,
    include_exact_stop: bool = True,
) -> tuple[float, ...]:
    """Return exact selectable state times without nearest-time synthesis."""
    row = _case_row(frame, case_id)
    values = [float(value) for value in np.asarray(row["time"]["regular_state_hours"])]
    exact_stop = row.get("exact_stop")
    if include_exact_stop and isinstance(exact_stop, Mapping) and isinstance(exact_stop.get("state"), Mapping):
        values.append(float(exact_stop["time_hours"]))
    return tuple(values)


def final_physical_time_hours(
    frame: tables.EDATable,
    case_id: str,
) -> float:
    """Return one case's exact authoritative final simulated physical time."""
    row = _case_row(frame, case_id)
    completion = _semantic_mapping(
        row.get("completion"),
        label=f"case {case_id!r} completion evidence",
    )
    final_time = _finite_real_value(completion.get("physical_duration_hours"))
    if final_time is None or final_time < 0.0:
        message = f"Transient case {case_id!r} lacks a valid final physical time."
        raise ValueError(message)
    available = available_physical_times(frame, case_id)
    time = _semantic_mapping(
        row["time"],
        label=f"case {case_id!r} time evidence",
    )
    tolerance = _finite_real_value(time.get("classification_tolerance_hours"))
    if tolerance is None or tolerance < 0.0:
        message = f"Transient case {case_id!r} lacks a valid time-classification tolerance."
        raise ValueError(message)
    if not math.isclose(
        final_time,
        available[-1],
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        message = f"Transient case {case_id!r} final duration disagrees with stored state support."
        raise ValueError(message)
    return final_time


def supported_schedule_series(
    frame: tables.EDATable,
    case_id: str,
    quantity: str,
) -> SupportedScheduleSeries:
    """Return one complete schedule clipped to exact simulated case support."""
    row = _case_row(frame, case_id)
    schedule = _semantic_mapping(
        row.get("schedule"),
        label=f"case {case_id!r} complete schedule",
    )
    profile = generation.contracts.get_profile_contract(_TRANSIENT_TASK_ID)
    fields = {field.name: field for field in profile.schedule_fields if field.name != "t"}
    try:
        field = fields[quantity]
    except KeyError as error:
        message = f"Unknown transient schedule quantity: {quantity!r}."
        raise ValueError(message) from error
    times = np.asarray(schedule.get("t"), dtype=np.float64)
    values = np.asarray(schedule.get(quantity), dtype=np.float64)
    if (
        times.ndim != 1
        or times.size < _MINIMUM_SCHEDULE_NODE_COUNT
        or values.shape != times.shape
        or not np.isfinite(times).all()
        or not np.isfinite(values).all()
        or np.any(np.diff(times) <= 0.0)
    ):
        message = f"Transient case {case_id!r} has invalid schedule evidence for {quantity!r}."
        raise ValueError(message)
    final_time = final_physical_time_hours(frame, case_id)
    if final_time < times[0] or final_time > times[-1]:
        message = (
            f"Transient case {case_id!r} final time {final_time:g} h is outside the configured schedule support [{times[0]:g}, {times[-1]:g}] h."
        )
        raise ValueError(message)
    stop = int(np.searchsorted(times, final_time, side="right"))
    supported_times = np.array(times[:stop], copy=True)
    supported_values = np.array(values[:stop], copy=True)
    if supported_times.size == 0 or supported_times[-1] != final_time:
        supported_times = np.append(supported_times, final_time)
        supported_values = np.append(
            supported_values,
            np.interp(final_time, times, values),
        )
    return SupportedScheduleSeries(
        quantity=quantity,
        unit=field.unit,
        physical_time_hours=np.ascontiguousarray(supported_times),
        values=np.ascontiguousarray(supported_values),
        final_time_hours=final_time,
    )


def aggregate_exact_series(
    times_by_case: Sequence[np.ndarray],
    values_by_case: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Summarize case values on the union of their exact physical times.

    Parameters
    ----------
    times_by_case, values_by_case : sequence of numpy.ndarray
        Aligned one-dimensional finite series, with strictly increasing times
        for each distinct case. Values are already full-grid case summaries.

    Returns
    -------
    tuple of numpy.ndarray
        Physical times, q10, median, q90, and contributing case counts. A
        one-case quantile is retained numerically; a dispersion band requires
        at least two contributors and must be hidden otherwise.

    Notes
    -----
    Only stored observations at the exact same time contribute. No trajectory
    is interpolated, extended, or weighted by its number of stored timestamps.
    Non-finite source values fail admission rather than disappearing from the
    aggregate support.

    """
    if not times_by_case or len(times_by_case) != len(values_by_case):
        message = "Trajectory aggregation requires aligned non-empty case series."
        raise ValueError(message)
    observations: dict[float, list[float]] = {}
    for times, values in zip(times_by_case, values_by_case, strict=True):
        if not isinstance(times, np.ndarray) or not isinstance(values, np.ndarray):
            message = "Trajectory aggregation requires one-dimensional numeric arrays."
            raise TypeError(message)
        if (
            times.ndim != 1
            or times.size == 0
            or values.shape != times.shape
            or not np.issubdtype(times.dtype, np.number)
            or not np.issubdtype(values.dtype, np.number)
            or np.iscomplexobj(times)
            or np.iscomplexobj(values)
            or not np.isfinite(times).all()
            or not np.isfinite(values).all()
            or np.any(times[1:] <= times[:-1])
        ):
            message = "Trajectory aggregation requires finite aligned values and strictly increasing physical times."
            raise ValueError(message)
        for time_value, value in zip(times, values, strict=True):
            observations.setdefault(float(time_value), []).append(float(value))
    physical_time = np.asarray(sorted(observations), dtype=np.float64)
    quantiles = np.asarray([np.quantile(observations[float(time)], (0.1, 0.5, 0.9)) for time in physical_time], dtype=np.float64)
    counts = np.asarray([len(observations[float(time)]) for time in physical_time], dtype=np.int64)
    return physical_time, quantiles[:, 0], quantiles[:, 1], quantiles[:, 2], counts


def has_completion_evidence(frame: tables.EDATable) -> bool:
    """Return whether every case of ``frame`` carries generated-output ``completion`` evidence, which a published Dataset lacks."""
    return "completion" in frame.rows.columns and all(isinstance(completion, Mapping) for completion in frame.rows["completion"])


def _admitted_completion(completion: Mapping[str, Any]) -> transient_contract.TransientCompletionRecord | None:
    """Return a case's completion record as the Dataset validator admits it, its moisture context left out; ``None`` if refused."""
    try:
        return transient_contract.admit_completion_record({name: value for name, value in completion.items() if name not in _COMPLETION_CONTEXT})
    except (TypeError, ValueError):
        return None


def case_completion(row: pd.Series) -> time_ui.Completion:
    """Return one case row's reference completion from its admitted completion record; without one, or refused, it is unknown."""
    completion = row.get("completion")
    record = _admitted_completion(completion) if isinstance(completion, Mapping) else None
    return time_ui.completion_status(available=record is not None, reached=None if record is None else record.target_reached)


def aggregate_phase_series(
    times_by_case: Sequence[np.ndarray],
    values_by_case: Sequence[np.ndarray],
    completion: Sequence[time_ui.Completion],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, time_ui.PhaseCohort]:
    """Return q10, median and q90 over ``time_ui.PHASE_GRID`` of the cases ``time_ui.phase_cohort`` pools (NaN without one) and the cohort."""
    cohort = time_ui.phase_cohort(times_by_case, completion)
    if not cohort.cases:
        missing = np.full(time_ui.PHASE_GRID.shape, np.nan)
        return missing, missing, missing, cohort
    q10, median, q90 = np.quantile(cohort.take(values_by_case), (0.1, 0.5, 0.9), axis=0)
    return q10, median, q90, cohort


def _distribution(values: np.ndarray, *, configured_horizon_hours: float | None) -> dict[str, Any]:
    """Return the required reached-only duration statistics."""
    if values.size == 0:
        return {
            "unit": "h",
            "count": 0,
            "mean": None,
            "median": None,
            "q10": None,
            "q25": None,
            "q75": None,
            "q90": None,
            "configured_horizon_hours": configured_horizon_hours,
        }
    return {
        "unit": "h",
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "q10": float(np.quantile(values, 0.10)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "q90": float(np.quantile(values, 0.90)),
        "configured_horizon_hours": configured_horizon_hours,
    }


def target_attainment_diagnostic(
    frame: tables.EDATable,
    *,
    group_by: str = "material_family",
) -> TargetAttainmentDiagnostic:
    """Report canonical target attainment, censoring, duration, and signed gap."""
    validate_transient_frame(frame)
    _require_case_accounting(frame.metadata)
    records: list[dict[str, Any]] = []
    metadata = frame.metadata  # its case accounting is complete: `_require_case_accounting` refused a missing count
    exclusions: dict[str, int] = dict(cast("Mapping[str, int]", metadata.exclusion_reasons))
    for case_id, row in frame.rows.iterrows():
        completion = row.get("completion")
        if not isinstance(completion, Mapping):
            exclusions["completion_evidence_unavailable"] = exclusions.get("completion_evidence_unavailable", 0) + 1
            continue
        record = _admitted_completion(completion)
        final_bulk_moisture_value = _finite_real_value(completion.get("final_bulk_moisture_wb"))
        target_moisture_value = _finite_real_value(completion.get("target_moisture_wb"))
        if (
            record is None
            or final_bulk_moisture_value is None
            or target_moisture_value is None
            or not _within_unit_interval(final_bulk_moisture_value)
            or not 0.0 < target_moisture_value < 1.0
        ):
            exclusions["invalid_completion_evidence"] = exclusions.get("invalid_completion_evidence", 0) + 1
            continue

        time = _semantic_mapping(row["time"], label="case time evidence")
        tolerance_value = _finite_real_value(time.get("classification_tolerance_hours", 0.0))
        if tolerance_value is None or tolerance_value < 0.0:
            exclusions["invalid_completion_evidence"] = exclusions.get("invalid_completion_evidence", 0) + 1
            continue
        reached, duration_value = record.target_reached, record.physical_duration_hours
        gap = record.final_wet_fraction - record.target_wet_fraction_limit
        meta = _semantic_mapping(row["meta"], label="case metadata")
        runtime_value = row.get("runtime")
        runtime = runtime_value if isinstance(runtime_value, Mapping) else None
        configured_horizon = _finite_real_value(time.get("configured_horizon_hours"))
        if reached:
            terminal_time_kind = "target_attainment_exact_stop" if isinstance(row.get("exact_stop"), Mapping) else "target_attainment"
        elif configured_horizon is not None and math.isclose(
            duration_value,
            configured_horizon,
            rel_tol=0.0,
            abs_tol=tolerance_value,
        ):
            terminal_time_kind = "configured_maximum_duration"
        else:
            terminal_time_kind = "right_censoring_time"
        records.append(
            {
                "case_id": str(case_id),
                "material_family": meta.get("material_family"),
                "completion_state": ("target_reached" if reached else "right_censored"),
                "terminal_time_kind": terminal_time_kind,
                "target_reached": reached,
                "right_censored": record.right_censored,
                "physical_duration_hours": duration_value,
                "time_to_target_hours": record.time_to_target_hours,
                "configured_horizon_hours": configured_horizon,
                "final_bulk_moisture_wb": final_bulk_moisture_value,
                "target_moisture_wb": target_moisture_value,
                "final_wet_fraction": record.final_wet_fraction,
                "target_wet_fraction_limit": record.target_wet_fraction_limit,
                "final_target_gap": gap,
                "final_target_gap_unit": "1",
                "final_target_gap_sign": _TARGET_GAP_SIGN,
                "stationary_airflow_solver_seconds": (None if runtime is None else runtime.get("stationary_airflow_solver_seconds")),
                "transient_drying_solver_seconds": (None if runtime is None else runtime.get("transient_drying_solver_seconds")),
                "scientific_solver_seconds": (None if runtime is None else runtime.get("scientific_solver_seconds")),
                "comsol_process_seconds": (None if runtime is None else runtime.get("comsol_process_seconds")),
                "queue_wait_seconds": (None if runtime is None else runtime.get("queue_wait_seconds")),
                "licence_wait_seconds": (None if runtime is None else runtime.get("licence_wait_seconds")),
                "generation_compute_end_to_end_seconds": (None if runtime is None else runtime.get("generation_compute_end_to_end_seconds")),
                "complete_execution_seconds": (None if runtime is None else runtime.get("complete_execution_seconds")),
            }
        )
    cases = pd.DataFrame.from_records(records)
    valid = len(cases)
    reached_count = int(cases["target_reached"].sum()) if valid else 0
    unreached_count = valid - reached_count
    total_discovered = cast("int", metadata.total_discovered_case_count)
    failed = cast("int", metadata.failed_case_count)
    incomplete = cast("int", metadata.incomplete_case_count)
    excluded = total_discovered - valid - failed - incomplete
    if excluded < 0:
        msg = "Transient case accounting exceeds the discovered-case count."
        raise ValueError(msg)
    accounted_exclusions = sum(exclusions.values())
    if accounted_exclusions < excluded:
        exclusions["bounded_or_unselected"] = excluded - accounted_exclusions
    denominator = valid
    omitted = total_discovered - denominator
    omission_reasons = dict(exclusions)
    if failed:
        omission_reasons["failed_simulation"] = failed
    if incomplete:
        omission_reasons["incomplete_output"] = incomplete
    if sum(omission_reasons.values()) != omitted:
        msg = "Transient omission reasons do not match the non-eligible case count."
        raise ValueError(msg)
    summary = {
        "total_discovered_cases": total_discovered,
        "case_accounting_scope": metadata.case_accounting_scope,
        "eligible_case_count": valid,
        "valid_completed_cases": valid,
        "outcome_percentage_denominator": "eligible_target_diagnostic_cases",
        "outcome_categories_mutually_exclusive": True,
        "reached_count": reached_count,
        "reached_percentage": None if denominator == 0 else 100.0 * reached_count / denominator,
        "reached_percentage_denominator": "eligible_target_diagnostic_cases",
        "unreached_count": unreached_count,
        "unreached_percentage": None if denominator == 0 else 100.0 * unreached_count / denominator,
        "unreached_percentage_denominator": "eligible_target_diagnostic_cases",
        "failed_count": failed,
        "incomplete_count": incomplete,
        "excluded_count": excluded,
        "omitted_count": omitted,
        "omission_reasons": omission_reasons,
        "final_target_gap_sign": _TARGET_GAP_SIGN,
        "physical_duration_unit": "h",
        "runtime_unit": "s",
    }
    horizons: set[float] = set()
    for _case_id, row in frame.rows.iterrows():
        time = _semantic_mapping(row["time"], label="case time evidence")
        value = time.get("configured_horizon_hours")
        if isinstance(value, (int, float)):
            horizons.add(float(value))
    configured_horizon = next(iter(horizons)) if len(horizons) == 1 else None
    reached_values = (
        cases.loc[cases["target_reached"], "time_to_target_hours"].to_numpy(dtype=np.float64) if valid else np.asarray([], dtype=np.float64)
    )
    if valid:
        group_values = cases[group_by] if group_by in cases.columns else pd.Series([None] * valid)
        group_frame = cases.assign(_group=group_values.fillna("unavailable"))
        groups = (
            group_frame.groupby("_group", sort=True, dropna=False)
            .agg(
                case_count=("case_id", "size"),
                reached_count=("target_reached", "sum"),
                right_censored_count=("right_censored", "sum"),
            )
            .reset_index()
            .rename(columns={"_group": group_by})
        )
    else:
        groups = pd.DataFrame(columns=[group_by, "case_count", "reached_count", "right_censored_count"])
    return TargetAttainmentDiagnostic(
        summary=summary,
        cases=cases,
        reached_distribution=_distribution(
            reached_values,
            configured_horizon_hours=configured_horizon,
        ),
        groups=groups,
        exclusion_reasons=exclusions,
    )


def completion_target_analysis(
    datasets: Mapping[str, tables.EDATable],
) -> CompletionTargetAnalysis:
    """Assemble independent-denominator outcomes and exact eligible-case details."""
    if not datasets:
        message = "Completion-target analysis requires at least one dataset."
        raise ValueError(message)
    outcome_records: list[dict[str, Any]] = []
    case_frames: list[pd.DataFrame] = []
    omission_records: list[dict[str, Any]] = []
    for label, frame in datasets.items():
        diagnostic = target_attainment_diagnostic(frame)
        summary = diagnostic.summary
        denominator = int(summary["eligible_case_count"])
        categories = (
            ("Reached target", int(summary["reached_count"])),
            ("Right-censored", int(summary["unreached_count"])),
        )
        for outcome, count in categories:
            outcome_records.append(
                {
                    "dataset": label,
                    "outcome": outcome,
                    "count": count,
                    "eligible_case_count": denominator,
                    "percentage": (None if denominator == 0 else 100.0 * count / denominator),
                }
            )
        if not diagnostic.cases.empty:
            case_frames.append(diagnostic.cases.assign(dataset=label).loc[:, ["dataset", *diagnostic.cases.columns]])
        omission_records.append(
            {
                "dataset": label,
                "eligible_case_count": denominator,
                "omitted_case_count": int(summary["omitted_count"]),
                "total_discovered_cases": int(summary["total_discovered_cases"]),
                "omission_reasons": dict(summary["omission_reasons"]),
            }
        )
    cases = (
        pd.concat(case_frames, ignore_index=True)
        if case_frames
        else pd.DataFrame(
            columns=(
                "dataset",
                "case_id",
                "completion_state",
                "terminal_time_kind",
                "physical_duration_hours",
                "time_to_target_hours",
                "configured_horizon_hours",
                "final_bulk_moisture_wb",
                "target_moisture_wb",
                "final_wet_fraction",
                "target_wet_fraction_limit",
                "final_target_gap",
                "stationary_airflow_solver_seconds",
                "transient_drying_solver_seconds",
                "scientific_solver_seconds",
                "comsol_process_seconds",
                "queue_wait_seconds",
                "licence_wait_seconds",
                "generation_compute_end_to_end_seconds",
                "complete_execution_seconds",
            )
        )
    )
    return CompletionTargetAnalysis(
        outcomes=pd.DataFrame.from_records(outcome_records),
        cases=cases,
        omissions=pd.DataFrame.from_records(omission_records),
    )


def stored_clock(row: pd.Series) -> domain.time_axis.RegularClock:
    """Return one frame case's regular stored clock, validated against its declared stored interval (frame admission's rule)."""
    time = _semantic_mapping(row["time"], label="case time evidence")
    interval = _finite_real_value(time.get("stored_interval_hours"))
    if interval is None or "regular_state_hours" not in time:
        message = "A transient EDA case must declare its stored times regular_state_hours and its stored interval stored_interval_hours."
        raise ValueError(message)
    return domain.time_axis.RegularClock.from_times_at(np.asarray(time["regular_state_hours"], dtype=np.float64), interval)


def frame_from_stored_cases(
    cases: Sequence[tuple[transient_contract.StoredTransientCase, Mapping[str, Any]]],
    *,
    backend: str,
    configured_horizon_hours: float,
) -> tables.EDATable:
    """
    Assemble backend-neutral EDA cases from admitted stored cases on their stored clock.

    Parameters
    ----------
    cases : Sequence[tuple[StoredTransientCase, Mapping[str, Any]]]
        Each stored case with its package provenance (``simulation_case_id``, ``case_input_id``,
        ``source_batch_id``, ``material_family``, ``source_simulation_profile``, ``dataset_id``).
    backend : str
        Storage backend label of the reader.
    configured_horizon_hours : float
        The Dataset's Generation-configured regular horizon.

    Returns
    -------
    EDATable
        One row per case with every stored regular state, its conditioning, and
        ``inlet_conditioning`` (the case's inlet schedule function and ``T_amb``), from which
        pair boundary rows at any model step derive; no pair or boundary row is stored. The metadata
        record carries the task, field and case-accounting facts of the stored-case selection.

    """
    if not cases or not isinstance(backend, str) or not backend:
        msg = "Stored-case EDA requires non-empty cases and a backend label."
        raise ValueError(msg)
    contract = transient_contract.TRANSIENT_STEP_CONTRACT
    state_names = tuple(field.name for field in contract.dynamic_state)
    static_names = tuple(field.name for field in contract.static_spatial_conditioning)
    scalar_names = tuple(field.name for field in contract.scalar_conditioning)
    rows: dict[str, dict[str, Any]] = {}
    for stored, metadata in cases:
        case_id = str(metadata["simulation_case_id"])
        if case_id in rows:
            msg = f"Stored-case EDA received case {case_id!r} twice."
            raise ValueError(msg)
        rows[case_id] = {
            "state_trajectories": {name: np.ascontiguousarray(stored.states[:, index]) for index, name in enumerate(state_names)},
            "static_fields": {name: np.ascontiguousarray(stored.static[index]) for index, name in enumerate(static_names)},
            "scalar_conditioning": {name: float(stored.scalars[index]) for index, name in enumerate(scalar_names)},
            "inlet_conditioning": {"schedule": stored.schedule, "T_amb": float(stored.T_amb)},
            "schedule": None,
            "time": {
                "regular_state_hours": stored.state_time.copy(),
                "valid_state_mask": np.ones(stored.state_time.shape, dtype=bool),
                "trajectory_length": int(stored.state_time.size),
                "stored_interval_hours": stored.stored_interval_h,
                "configured_horizon_hours": configured_horizon_hours,
                "classification_tolerance_hours": domain.time_axis.TIME_TOLERANCE_H,
                "unit": contract.time_unit,
            },
            "exact_stop": None,
            "global_series": None,
            "final_status": None,
            "completion": None,
            "runtime": None,
            "meta": {
                "case_id": case_id,
                "case_input_id": metadata.get("case_input_id"),
                "simulation_case_id": case_id,
                "material_family": metadata.get("material_family"),
                "simulation_profile": metadata.get("source_simulation_profile"),
            },
            "source": {
                "dataset_id": metadata.get("dataset_id"),
                "source_batch_id": metadata.get("source_batch_id"),
                "backend": backend,
                "state_evidence": "exact stored states",
            },
        }
    task = domain.tasks.registry.get_task(_TRANSIENT_TASK_ID)
    frame = pd.DataFrame(list(rows.values()), index=pd.Index(list(rows), name="sample_id")).sort_index()
    groups = {
        "dynamic_state": contract.dynamic_state,
        "static_spatial": contract.static_spatial_conditioning,
        "boundary_interval": contract.step_boundary_conditioning,
        "scalar_material": contract.scalar_conditioning,
    }
    categories = {category: tuple(field.name for field in fields) for category, fields in groups.items()}
    units = {field.name: field.unit for fields in groups.values() for field in fields}
    table = tables.EDATable(
        frame,
        tables.EDAMetadata(
            task_id=task.id,
            task_contract_digest=task.contract_digest,
            field_names=state_names,
            field_units=MappingProxyType(units),
            field_representations=MappingProxyType(dict.fromkeys(state_names, "absolute_physical_state")),
            field_roles=MappingProxyType({field: category for category, fields in categories.items() for field in fields}),
            field_categories=MappingProxyType(categories),
            spatial_shape=None if frame.empty else next(iter(frame.iloc[0]["state_trajectories"].values())).shape[1:],
            dataset_backend=backend,
            analysis_representation="transient_stored_case_semantics",
            complete_schedule_available=False,
            case_accounting_scope="validated_stored_case_selection",
            loaded_case_count=len(frame),
            available_case_count=len(frame),
            total_discovered_case_count=len(frame),
            failed_case_count=0,
            incomplete_case_count=0,
            exclusion_reasons=MappingProxyType({}),
        ),
    )
    validate_transient_frame(table)
    return table
