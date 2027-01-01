"""Build transient drying timing and speedup summaries.

Responsibilities:
  - Hold each case's raw timing repetitions with the surrogate and COMSOL solver hardware behind them
  - Require declared components and positive finite durations, once for the writer and the reader of the persisted cases
  - Derive per-case component-composed speedups of the surrogates and of the classical solver from named timing components
  - Aggregate speedups as ratios of summed paired durations

Design principles:
  - Missing timing inputs remain unavailable with a precise reason
  - Model-only and wall-clock components remain distinct
  - Aggregates never substitute arithmetic mean ratios for ratio-of-sums and are derived from the cases, never stored

This module does NOT:
  - Measure timings, parse logs, or access persisted artifacts
  - Infer unavailable timing components from unrelated measurements
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from src.analysis import classical_solvers

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# The component of the classical solver per setting: airflow solve plus drying solve on one CPU core.
CLASSICAL_COMPONENTS = {setting: f"classical_{setting}_end_to_end_seconds" for setting in classical_solvers.drying.SETTINGS}
TIMING_COMPONENTS = frozenset(
    {
        *CLASSICAL_COMPONENTS.values(),
        "airflow_no_model_seconds",
        "drying_no_rollout_model_seconds",
        "drying_no_prepared_rollout_wall_seconds",
        "surrogate_pipeline_end_to_end_seconds",
        "comsol_transient_drying_seconds",
        "comsol_scientific_solver_seconds",
        "comsol_stationary_airflow_seconds",
        "comsol_process_seconds",
        "generation_compute_end_to_end_seconds",
    }
)
_SPEEDUP_FORMULAS = {
    "drying_only_solver_speedup": ("comsol_transient_drying_seconds", ("drying_no_rollout_model_seconds",)),
    "full_pipeline_solver_speedup": ("comsol_scientific_solver_seconds", ("airflow_no_model_seconds", "drying_no_rollout_model_seconds")),
    "hybrid_component_speedup": ("comsol_scientific_solver_seconds", ("comsol_stationary_airflow_seconds", "drying_no_rollout_model_seconds")),
    "comsol_process_speedup": ("comsol_process_seconds", ("surrogate_pipeline_end_to_end_seconds",)),
    "generation_compute_end_to_end_speedup": ("generation_compute_end_to_end_seconds", ("surrogate_pipeline_end_to_end_seconds",)),
}
_SPEEDUP_BOUNDARIES = {
    "drying_only_solver_speedup": (
        "COMSOL transient study top-level Solution time from its solver log",
        "Warmed drying rollout model calls only; excludes preparation and reconstruction",
        "Solver-reported study time divided by isolated model-call time",
    ),
    "full_pipeline_solver_speedup": (
        "Sum of COMSOL stationary and transient top-level Solution times",
        "Sum of separately measured airflow and drying model-call times",
        "Solver-reported study times divided by component-composed model-call times",
    ),
    "hybrid_component_speedup": (
        "Sum of COMSOL stationary and transient top-level Solution times",
        "COMSOL stationary top-level Solution time plus drying model-call time",
        "Component-composed hybrid duration ratio; no full pipeline wall measurement",
    ),
    "comsol_process_speedup": (
        "Measured COMSOL process wall time; includes process overhead beyond solver studies",
        "Component-composed surrogate pipeline wall time: airflow prediction, drying request and prepared rollout, on the full grid",
        "Distinct process and surrogate pipeline boundaries; queue time is excluded",
    ),
    "generation_compute_end_to_end_speedup": (
        "Measured generation compute pipeline wall time, when explicitly available",
        "Component-composed surrogate pipeline wall time: airflow prediction, drying request and prepared rollout, on the full grid",
        "Distinct generation and surrogate pipeline boundaries; missing timings stay unavailable",
    ),
}
# The classical solver against the COMSOL clocks of the complete surrogate pipeline: solver and process time.
for _setting, _component in CLASSICAL_COMPONENTS.items():
    for _clock, _same_reference in (("solver", "full_pipeline_solver_speedup"), ("process", "comsol_process_speedup")):
        _SPEEDUP_FORMULAS[f"classical_{_setting}_{_clock}_speedup"] = (_SPEEDUP_FORMULAS[_same_reference][0], (_component,))
        _SPEEDUP_BOUNDARIES[f"classical_{_setting}_{_clock}_speedup"] = (
            _SPEEDUP_BOUNDARIES[_same_reference][0],
            f"Classical solver, {_setting} setting, on one CPU core: airflow solve plus drying solve; excludes reading the case",
            "Distinct boundaries on different core counts: a COMSOL clock divided by the wall time of the classical solver",
        )


@dataclass(frozen=True, slots=True)
class TransientTimingCase:
    """Store bounded raw timing repetitions and immutable disclosure for one case, including the COMSOL solver's host and cores."""

    case_id: str
    repetitions: Mapping[str, tuple[float, ...]]
    device: str
    precision: str
    pt_payload_identity: str
    warmup_passes: int
    solver_hostname: str
    solver_requested_cores: int
    batch_size: int = 1
    cpu: str = "unknown"
    gpu: str | None = None
    software_versions: Mapping[str, str] = field(default_factory=dict)
    cold_timings: Mapping[str, float] = field(default_factory=dict)
    unavailable_reasons: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SpeedupCaseValue:
    """Store one paired speedup value or its exact unavailable reason."""

    case_id: str
    reference_seconds: float | None
    surrogate_seconds: float | None
    speedup: float | None
    unavailable_reason: str | None


@dataclass(frozen=True, slots=True)
class SpeedupSummary:
    """Store ratios, their exact clock boundaries, and the ratio-of-sums aggregate."""

    name: str
    reference_components: tuple[str, ...]
    surrogate_components: tuple[str, ...]
    reference_boundary: str
    surrogate_boundary: str
    comparison_scope: str
    total_count: int
    available_count: int
    unavailable_count: int
    minimum: float | None
    median: float | None
    mean: float | None
    q10: float | None
    q25: float | None
    q75: float | None
    q90: float | None
    q95: float | None
    maximum: float | None
    ratio_of_sums: float | None
    cases: tuple[SpeedupCaseValue, ...]


@dataclass(frozen=True, slots=True)
class TransientTimingReport:
    """Store the timing cases with every speedup summary, those of the surrogates and of the classical solver."""

    cases: tuple[TransientTimingCase, ...]
    speedups: Mapping[str, SpeedupSummary]


def _case_component(case: TransientTimingCase, name: str) -> tuple[float | None, str | None]:
    """Return one warmed representative component duration or an unavailable reason."""
    raw = case.repetitions.get(name)
    if raw is None:
        reason = case.unavailable_reasons.get(name)
        return None, reason or f"not_recorded_in_timing_evidence:{name}"
    return float(np.median(np.asarray(raw, dtype=np.float64))), None


def component_case_medians(
    report: TransientTimingReport,
    component_name: str,
) -> Mapping[str, float]:
    """Return warmed per-case medians for one declared timing component."""
    if not isinstance(report, TransientTimingReport):
        msg = "Timing component selection requires one TransientTimingReport."
        raise TypeError(msg)
    if component_name not in TIMING_COMPONENTS:
        msg = f"Unknown transient timing component {component_name!r}."
        raise ValueError(msg)
    values: dict[str, float] = {}
    for case in report.cases:
        value, _reason = _case_component(case, component_name)
        if value is not None:
            values[case.case_id] = value
    return values


def _summary(name: str, cases: Sequence[TransientTimingCase]) -> SpeedupSummary:
    """Build one required speedup formula from paired case timing components."""
    reference_name, surrogate_names = _SPEEDUP_FORMULAS[name]
    values: list[SpeedupCaseValue] = []
    for case in cases:
        reference, reference_reason = _case_component(case, reference_name)
        surrogate_parts = [_case_component(case, component) for component in surrogate_names]
        reasons = [reason for _, reason in surrogate_parts if reason is not None]
        if reference_reason is not None:
            reasons.insert(0, reference_reason)
        if reasons:
            values.append(SpeedupCaseValue(case.case_id, reference, None, None, "; ".join(reasons)))
            continue
        if reference is None:
            msg = "Available timing formula unexpectedly lacks its reference component."
            raise RuntimeError(msg)
        admitted_surrogate_parts: list[float] = []
        for value, _reason in surrogate_parts:
            if value is None:
                msg = "Available timing formula unexpectedly lacks a surrogate component."
                raise RuntimeError(msg)
            admitted_surrogate_parts.append(value)
        surrogate = float(sum(admitted_surrogate_parts))
        values.append(SpeedupCaseValue(case.case_id, reference, surrogate, reference / surrogate, None))
    available = [item for item in values if item.speedup is not None]
    if not available:
        distribution: dict[str, float | None] = dict.fromkeys(("minimum", "median", "mean", "q10", "q25", "q75", "q90", "q95", "maximum"))
        ratio = None
    else:
        array = np.asarray([item.speedup for item in available], dtype=np.float64)
        distribution = {
            "minimum": float(np.min(array)),
            "median": float(np.median(array)),
            "mean": float(np.mean(array)),
            "q10": float(np.quantile(array, 0.10)),
            "q25": float(np.quantile(array, 0.25)),
            "q75": float(np.quantile(array, 0.75)),
            "q90": float(np.quantile(array, 0.90)),
            "q95": float(np.quantile(array, 0.95)),
            "maximum": float(np.max(array)),
        }
        ratio = float(
            sum(item.reference_seconds for item in available if item.reference_seconds is not None)
            / sum(item.surrogate_seconds for item in available if item.surrogate_seconds is not None)
        )
    reference_boundary, surrogate_boundary, comparison_scope = _SPEEDUP_BOUNDARIES[name]
    return SpeedupSummary(
        name=name,
        reference_components=(reference_name,),
        surrogate_components=surrogate_names,
        reference_boundary=reference_boundary,
        surrogate_boundary=surrogate_boundary,
        comparison_scope=comparison_scope,
        total_count=len(values),
        available_count=len(available),
        unavailable_count=len(values) - len(available),
        ratio_of_sums=ratio,
        cases=tuple(values),
        **distribution,
    )


def build_transient_timing_report(cases: Sequence[TransientTimingCase]) -> TransientTimingReport:
    """Return the cases with every speedup summary, after requiring unique cases, declared components and positive finite durations."""
    if not cases or len({case.case_id for case in cases}) != len(cases):
        msg = "Transient timing requires at least one case and unique case identifiers."
        raise ValueError(msg)
    for case in cases:
        if not {*case.repetitions, *case.cold_timings, *case.unavailable_reasons} <= TIMING_COMPONENTS or case.repetitions.keys() & (
            case.unavailable_reasons.keys()
        ):
            msg = "Timing evidence may contain only declared components and cannot be both available and unavailable."
            raise ValueError(msg)
        durations = {**case.repetitions, **{f"cold.{name}": (value,) for name, value in case.cold_timings.items()}}
        for name, values in durations.items():
            if not values or not all(math.isfinite(value) and value > 0.0 for value in values):
                msg = f"Timing durations of {case.case_id!r}/{name!r} must be finite, positive and at least one."
                raise ValueError(msg)
    ordered = tuple(cases)
    return TransientTimingReport(ordered, {name: _summary(name, ordered) for name in _SPEEDUP_FORMULAS})


def admit_transient_timing_report(value: Mapping[str, Any]) -> TransientTimingReport:
    """Return the timing report of its persisted cases; the speedups are derived here and never stored."""
    return build_transient_timing_report(
        [
            TransientTimingCase(**{**case, "repetitions": {name: tuple(values) for name, values in case["repetitions"].items()}})
            for case in value["cases"]
        ]
    )
