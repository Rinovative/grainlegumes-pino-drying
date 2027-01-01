"""Summarize validated transient sequence artifacts without refitting state.

Responsibilities:
  - Admit transient tables with their sequence sources and persisted scaling evidence, keeping each source apart from its
    table, an indexed table only with its own index's rows, root and provenance, and close each sequence index once when
    the session closes, after which every computation over the frames refuses
  - Refuse frames that do not record one common valid analysis producer, an input whose table and records name two Dataset
    roles, and validation frames beside held-out ones
  - Aggregate complete-dataset endpoint and cumulative error statistics
  - Rank frames by the selection objective of their complete autonomous rollouts
  - Reduce the relative norms of complete rollouts per physical time, or per drying-phase point of ``time_ui.phase_cohort``,
    of all a frame's cases or one dataset choice's, with their supported and non-finite case counts, and classify each full
    rollout's reference completion from its persisted target evidence
  - Expose bounded case and dataset views; a case's shown label is its generation case number (``case 48``)
  - Resolve the series styles of the comparison once over all loaded frames, for every transient view
  - Score the frames of one Dataset role evaluated at different model steps on the physical times they share, at the origins
    and horizons every step evaluates: every table, ranking and case row reduces their samples joined there, cumulative
    errors included; a record of any mode without a shared time after its origin, or without its counterpart in every frame
    that can hold one, is an unavailable case row with its reason and leaves its summary without field errors for that reason,
    and every view of field errors and ranking that would read it refuses
  - Average state errors over the cases that have one: a case that ends before one model step is counted as unavailable
  - Take the errors and case counts of pipeline condition D from its own evidence, and score its drying time beside B's
  - Report such frames' pipeline evidence with C and D unavailable and B/A on the shared times, since both persist only at the native
    step, while the time to target, its status, the practical measures of both sides and the count of invalid states stay those of
    each frame's own steps
  - Count and score the drying outcomes of full rollouts from their complete records, each side's censored cases on its own, and show
    them and the stored practical measures in tables and case rows, also where the compared frames share no later time

Design principles:
  - Persisted scaling is reconstructed exactly and never refitted
  - Origin states are excluded from every error reduction over hours; a drying-phase point may resolve to the origin
  - Fixed horizons remain exact semantic values, not display labels
  - The common-time join pairs ID frames with ID frames and each OOD role with itself, after their cases and grids are checked
    to pair, and matches each time, and each compared record's origin among its counterparts, to its nearest neighbours on the
    other sorted axis within ``domain.time_axis.TIME_TOLERANCE_H``, in linear memory; it reduces each case's records to
    sufficient statistics as it opens the case, so the session keeps no joined state array
  - A group with any non-finite prediction value reports support counts instead of error metrics; over time a non-finite
    predicted field voids that field's relative norm at that time only
  - The objective and the per-field RMSE, MAE and relative norms of every table, ranking, and B/A pipeline error come from
    learning.metrics.metrics and weigh the cases of a material and the materials equally, as checkpoint selection does;
    a horizon relative norm sums each case's energies over its states first; grain-water and bulk errors follow the
    same case-equal rule

This module does NOT:
  - Load files, run inference, mutate frames, or publish artifacts
  - Average finalized RMSE values across cases or batches
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import pandas as pd

from src import common, datasets, domain, learning
from src.analysis.artifacts import contracts
from src.analysis.presentation import analysis_display_labels as display_labels
from src.analysis.ui import analysis_ui_time as time_ui

from . import evaluation_prediction_validity as validity_contract
from . import evaluation_scores as scores
from . import evaluation_tables as tables
from . import evaluation_transient_artifact as sequence_artifact
from . import evaluation_transient_comparison as comparison
from . import evaluation_transient_metrics as metrics
from . import evaluation_transient_rollout as rollout
from . import evaluation_transient_timing as timing
from .evaluation_plot import evaluation_plot_series as series

_DEFAULT_MODES = ("teacher_forced_one_step", "autonomous_full", "rolling_origin")
_FIELD_METRIC_IDS = tuple(spec.id for spec in domain.tasks.spec.field_metric_specs(sequence_artifact.STATE_ORDER))
_RELATIVE_METRIC_IDS = tuple(metric_id for metric_id in _FIELD_METRIC_IDS if metric_id.startswith("physical_relative_"))
_NORMALIZED_COLUMNS = (metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE, *_FIELD_METRIC_IDS)
_SUMMARY_METRIC_COLUMNS = (
    "physical_w_gr_rmse",
    "physical_w_gr_mae",
    "bulk_dry_basis_rmse",
    "bulk_dry_basis_mae",
    "bulk_wet_basis_rmse",
    "bulk_wet_basis_mae",
    "predicted_bulk_dry_basis_mean",
    "reference_bulk_dry_basis_mean",
    "predicted_bulk_wet_basis_mean",
    "reference_bulk_wet_basis_mean",
    "bulk_moisture_valid_count",
    "bulk_moisture_unavailable_count",
    "bulk_moisture_negative_water_count",
)
_STATE_COUNTS = ("invalid_state_count", "expected_state_count")  # of a predicted course on the reference times, summed over cases
_MOISTURE_VALUES = ("cases", "invalid_cases", "mean_error", "share_within", "final_q95")  # of ``evaluation_scores.summarize_cases``
_ORIGIN_PLUS_TRANSITION_COUNT = 2
# Why a record of frames scored across steps has no row values: the frames share no physical time after its origin.
_NO_COMMON_TIME_REASON = "no_common_time_after_origin"
# Why a compared record of frames scored across steps has no row values: a frame that can hold its counterpart lacks it.
_COUNTERPART_MISSING_REASON = "counterpart_missing_in_frame"
# Why C is unavailable across steps: the artifact persists C/A and C/B only as statistics over each case's native-step chain.
_C_ACROSS_STEPS_REASON = "c_samples_not_persisted_for_common_times"
_RHO_BULK_DENSITY_INDEX = sequence_artifact.STATIC_ORDER.index("rho_bu_dry")
# The eager records of a catalog or focused fixture, or the admitted index that opens persisted payloads per case.
type _SequenceSource = sequence_artifact.TransientSequenceArtifactIndex | tuple[Any, ...]
_TransientMetricSummary = metrics.TransientMetricSummary
_TargetCensoringDiagnostics = metrics.TargetCensoringDiagnostics
_PlausibilityDiagnostics = metrics.PlausibilityDiagnostics
_StabilityDiagnostics = metrics.StabilityDiagnostics


@dataclass(frozen=True, slots=True)
class TransientSessionSummary:
    """Store one complete-dataset frame/material/mode/horizon/scope reduction."""

    frame: str
    material_family: str
    mode: str
    requested_horizon: float | str
    scope: str
    # ``None`` when any contributing value is non-finite or a record is a gap across steps: never reduced over the rest.
    metrics: _TransientMetricSummary | None
    # Physical field statistics of every case, summed over its records and states; empty with ``metrics`` ``None``.
    case_statistics: tuple[learning.metrics.metrics.CaseStatistics, ...]
    # The drying objective and every field metric id over ``case_statistics``, each case weighing equally; an unavailable
    # relative norm is ``None``. ``None`` with ``metrics``.
    field_metrics: Mapping[str, float | None] | None
    # Cases below the reference floor of every relative metric id; ``None`` with ``metrics``.
    relative_unavailable_cases: Mapping[str, int] | None
    metric_support: Mapping[str, Any]
    contributing_record_count: int
    contributing_case_count: int
    unavailable_case_count: int
    elapsed_physical_time_min: float
    elapsed_physical_time_median: float
    elapsed_physical_time_max: float
    origin_time_min: float
    origin_time_max: float
    target: _TargetCensoringDiagnostics
    # Records whose predicted target evidence rests on a state with negative grain water.
    predicted_target_negative_water_count: int
    target_time_error_count: int
    target_time_error_mean: float | None
    target_time_error_mae: float | None
    # The values of the run score over the moisture errors of the full rollouts (``evaluation_scores.summarize_cases``), empty without one.
    moisture: Mapping[str, Any]
    # States of the full rollouts on the reference times that are invalid or missing, and all states expected there.
    invalid_state_count: int
    expected_state_count: int
    target_gap_count: int
    predicted_final_target_gap_mean: float | None
    reference_final_target_gap_mean: float | None
    target_final_gap_error_mean: float | None
    target_final_gap_error_mae: float | None
    plausibility: _PlausibilityDiagnostics
    stability: _StabilityDiagnostics


@dataclass(frozen=True, slots=True)
class TransientCaseInventoryEntry:
    """Bind one exact case to its material, Dataset, and owning artifact."""

    frame_name: str
    case_id: str
    case_label: str
    material_family: str
    dataset_role: sequence_artifact.DatasetRole
    dataset_name: str
    source_dataset_ids: tuple[str, ...]
    membership_digests: tuple[str, ...]
    artifact_root: Path
    artifact_identity_sha256: str
    dataset_identity: Mapping[str, Any]
    evaluation_assignment: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class _ReducedRecord:
    """Hold one record reduced, like a persisted summary, to the statistics every summary reads: no state array."""

    mode: str
    case_id: str
    origin_index: int
    requested_horizon: float | str
    identity: Mapping[str, Any]
    target: Mapping[str, Any]
    origin_time: float
    elapsed_physical_time: float
    # ``None`` for a record without a state after its origin that every frame it is scored with has.
    metric_statistics: Mapping[str, Mapping[str, object]] | None
    # Why a record has no state errors: a gap across steps, or a case that ends before one step; ``None`` for a scored record.
    unavailable_reason: str | None = None
    # The frames without the counterpart of a ``_COUNTERPART_MISSING_REASON`` gap.
    missing_frames: tuple[str, ...] = ()


def _require_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    """Return one mapping or raise one contract-focused error."""
    if not isinstance(value, Mapping):
        message = f"{label} must be a mapping."
        raise TypeError(message)
    return value


def _record_value(record: Any, name: str) -> Any:
    """Read one record field from a validated object or mapping."""
    if isinstance(record, Mapping):
        try:
            return record[name]
        except KeyError as error:
            message = f"Transient sequence record lacks {name!r}."
            raise ValueError(message) from error
    try:
        return getattr(record, name)
    except AttributeError as error:
        message = f"Transient sequence record lacks {name!r}."
        raise ValueError(message) from error


def _sequence_records(source: _SequenceSource) -> tuple[Any, ...]:
    """Return the array-free records of one sequence source: the eager records, or the index's summaries."""
    return source.summaries if isinstance(source, sequence_artifact.TransientSequenceArtifactIndex) else source


def _admit_input(data: tables.TransientEvaluationInput) -> str | None:
    """
    Refuse an input that is no transient table with eager records or one non-empty validated index, without loading arrays.

    An indexed table must be the index's own: its rows, artifact root and provenance agree with the index, so no session reads
    the scaling of one artifact beside the summaries and records of another. The Dataset roles its table and records name must
    agree; that role is returned, ``None`` where none of them names one.
    """
    if not isinstance(data, tables.TransientEvaluationInput) or not isinstance(data.table.metadata, tables.TransientEvaluationMetadata):
        msg = "Transient session inputs must be TransientEvaluationInput envelopes of one transient table."
        raise TypeError(msg)
    source = data.source
    if not isinstance(source, tuple | sequence_artifact.TransientSequenceArtifactIndex) or not _sequence_records(source):
        msg = "Transient input requires eager records or one non-empty validated index."
        raise ValueError(msg)
    root = data.table.metadata.artifact_root
    if isinstance(source, sequence_artifact.TransientSequenceArtifactIndex) and not (
        data.table.rows.equals(source.frame)
        and root is not None
        and Path(root).resolve() == source.root.resolve()
        and data.table.metadata.artifact_provenance == source.provenance
    ):
        msg = "A transient table admitted with a sequence index must hold the rows, artifact root and provenance of its sequence index."
        raise ValueError(msg)
    # An eager table may lack its Dataset block; a record names its role itself and in its identity, which the figures read.
    named = [(data.table.metadata.artifact_provenance.get("dataset") or {}).get("role")]
    for record in _sequence_records(source):
        named.append(record.get("dataset_role") if isinstance(record, Mapping) else getattr(record, "dataset_role", None))
        named.append(_record_identity(record).get("dataset_role"))
    roles = {str(role) for role in named if role is not None}
    if len(roles) > 1:
        msg = f"One transient input holds one Dataset role, but its table and records name {sorted(roles)}."
        raise ValueError(msg)
    return next(iter(roles), None)


def _scale(metadata: tables.TransientEvaluationMetadata) -> datasets.preprocessing.normalization.TrainScaling:
    """Reconstruct one persisted train-only scale artifact on CPU."""
    state = _require_mapping(metadata.scaling_state, label="transient scaling_state")
    return datasets.preprocessing.normalization.TrainScaling.from_state_dict(state)


def _requested_horizon(record: Any) -> float | str:
    """Return one preserved fixed horizon in hours or ``"full"``."""
    value = _record_value(record, "requested_horizon")
    if value == "full":
        return "full"
    if isinstance(value, bool) or not isinstance(value, float) or not value > 0.0:
        msg = "Transient record requested_horizon must be positive hours or 'full'."
        raise ValueError(msg)
    return value


def _static_conditioning(record: Any, *, grid_shape: tuple[int, ...]) -> np.ndarray:
    """Return the record's finite canonical static fields on its state grid."""
    static = np.asarray(_record_value(record, "static_conditioning"), dtype=np.float64)
    if static.shape != (len(sequence_artifact.STATIC_ORDER), *grid_shape) or not np.isfinite(static).all():
        msg = "Transient record static_conditioning must match the canonical finite Dataset fields."
        raise ValueError(msg)
    return static


def _required_pipeline_metric(values: Mapping[str, Any], name: str) -> float:
    """Return one finite non-negative pipeline metric without filling absence."""
    value = values.get(name)
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = f"Pipeline metric {name!r} must be a real scalar."
        raise TypeError(msg)
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        msg = f"Pipeline metric {name!r} must be finite and non-negative."
        raise ValueError(msg)
    return result


def _drying_outcomes(records: Sequence[Any]) -> dict[str, Any]:
    """
    Return the drying outcomes of a group from the complete target evidence of its records, named as in :class:`TransientSessionSummary`.

    A gap across steps counts as every other record: only its field errors lack common times. A time error needs two reached targets, a
    gap error two final gaps at one time, also of a prediction that turned non-finite after them. Only full rollouts hold a moisture
    error and a course, whose invalid and expected states are summed over the cases.
    """
    targets = [_require_mapping(_record_value(record, "target"), label="record target") for record in records]

    def pairs(name: str) -> list[tuple[Any, Any]]:
        """Return one target value of prediction and reference per record."""
        return [(target.get(f"predicted_{name}"), target.get(f"reference_{name}")) for target in targets]

    def mean(values: Sequence[float]) -> float | None:
        """Return the mean of the values a group has, ``None`` without one."""
        return float(np.mean(values)) if values else None

    def attained(side: str) -> np.ndarray:
        """Return whether ``side`` reached the target per record, ``None`` without target evidence."""
        return np.asarray([target.get(f"{side}_reached") if target.get(f"{side}_available") is True else None for target in targets], dtype=object)

    gaps = pairs("final_gap")
    judged = [
        {**error, **{f"{side}_drying_time_h": target[f"{side}_time_to_target"] for side in ("reference", "predicted")}}
        for target in targets
        if (error := target.get("moisture_error")) is not None
    ]
    courses = [course for target in targets if (course := target.get("predicted_course")) is not None]
    time_errors = [predicted - reference for predicted, reference in pairs("time_to_target") if None not in (predicted, reference)]
    gap_errors = [
        predicted - reference
        for (predicted, reference), (end, stop) in zip(gaps, pairs("final_time"), strict=True)
        if None not in (predicted, reference) and end == stop
    ]
    return {
        "target": metrics.derive_target_censoring_diagnostics(predicted_reached=attained("predicted"), reference_reached=attained("reference")),
        "predicted_target_negative_water_count": sum(target.get("predicted_negative_water") is True for target in targets),
        "target_time_error_count": len(time_errors),
        "target_time_error_mean": mean(time_errors),
        "target_time_error_mae": mean([abs(error) for error in time_errors]),
        "moisture": scores.summarize_cases(pd.DataFrame(judged)) if judged else {},
        **{name: sum(course[name] for course in courses) for name in _STATE_COUNTS},
        "target_gap_count": len(gap_errors),
        "predicted_final_target_gap_mean": mean([predicted for predicted, _reference in gaps if predicted is not None]),
        "reference_final_target_gap_mean": mean([reference for _predicted, reference in gaps if reference is not None]),
        "target_final_gap_error_mean": mean(gap_errors),
        "target_final_gap_error_mae": mean([abs(error) for error in gap_errors]),
    }


def reference_completion(record: Any) -> time_ui.Completion:
    """Return a full rollout's reference completion from its persisted target evidence: reached, censored or unknown."""
    target = _require_mapping(_record_value(record, "target"), label="record target")
    return time_ui.completion_status(available=target.get("reference_available") is True, reached=target.get("reference_reached"))


def _drying_columns(record: Any) -> dict[str, float | str | None]:
    """
    Return the time to target and every practical measure of one full rollout, the reference, the prediction and their difference.

    The columns are ``reference_<name>``, ``predicted_<name>`` and ``error_<name>``, prediction minus reference; a value a side
    lacks, as a target it did not reach, is ``None`` there and in the difference, and ``<side>_target_status`` names why with its
    time ``<side>_target_status_h``. All are the stored ones of the frame's own steps up to each side's own end, also past the
    reference and in a comparison across steps. ``predicted_outside_bounds_h`` is the first time of the prediction outside the
    physical bounds, ``moisture_error_<name>`` the case row of the run score, taken at every full hour of the reference at any step.
    """
    target = _require_mapping(_record_value(record, "target"), label="record target")
    measures = target.get("measures") or {}
    sides = [{"time_to_target": target[f"{side}_time_to_target"], **(measures.get(side) or {})} for side in ("reference", "predicted")]
    columns: dict[str, float | str | None] = {"predicted_outside_bounds_h": target["predicted_course"]["outside_bounds_time"]}
    columns |= {f"moisture_error_{name}": value for name, value in target["moisture_error"].items()}
    for side in ("reference", "predicted"):
        columns[f"{side}_target_status"], columns[f"{side}_target_status_h"] = sequence_artifact.target_status(target, side)
    for name in ("time_to_target", *domain.drying_measures.MEASURES):
        reference, predicted = (side.get(name) for side in sides)
        error = None if reference is None or predicted is None else predicted - reference
        columns |= {f"reference_{name}": reference, f"predicted_{name}": predicted, f"error_{name}": error}
    return columns


def _empty_plausibility() -> metrics.PlausibilityDiagnostics:
    """Return zero diagnostics when a summary has no contributing records."""
    return metrics.PlausibilityDiagnostics(0, 0, 0, 0, 0)


def _empty_stability() -> metrics.StabilityDiagnostics:
    """Return zero stability diagnostics when a summary has no records."""
    return metrics.StabilityDiagnostics(0, 0, 0, 0)


def _persisted_diagnostics(
    value: Mapping[str, object],
) -> tuple[metrics.PlausibilityDiagnostics, metrics.StabilityDiagnostics]:
    """Reconstruct already-admitted integer diagnostics from one summary row."""
    plausibility = _require_mapping(
        value.get("plausibility"),
        label="metric_statistics.diagnostics.plausibility",
    )
    stability = _require_mapping(
        value.get("stability"),
        label="metric_statistics.diagnostics.stability",
    )
    return (
        metrics.PlausibilityDiagnostics(
            inspected_values=int(plausibility["inspected_values"]),
            nonfinite_values=int(plausibility["nonfinite_values"]),
            negative_moisture_values=int(plausibility["negative_moisture_values"]),
            relative_humidity_bound_violations=int(plausibility["relative_humidity_bound_violations"]),
            temperature_range_violations=int(plausibility["temperature_range_violations"]),
        ),
        metrics.StabilityDiagnostics(
            increment_count=int(stability["increment_count"]),
            nonfinite_increment_count=int(stability["nonfinite_increment_count"]),
            oscillatory_increment_count=int(stability["oscillatory_increment_count"]),
            abnormal_growth_count=int(stability["abnormal_growth_count"]),
        ),
    )


def _summary_row(summary: TransientSessionSummary) -> dict[str, Any]:
    """Flatten one summary into bounded scalar columns; unavailable error metrics keep only their support counts."""
    row: dict[str, Any] = {
        "frame": summary.frame,
        "material_family": summary.material_family,
        "mode": summary.mode,
        "requested_horizon": summary.requested_horizon,
        "scope": summary.scope,
        **{name: summary.metric_support[name] for name in validity_contract.SUPPORT_COUNT_FIELDS},
        "contributing_record_count": summary.contributing_record_count,
        "contributing_case_count": summary.contributing_case_count,
        "unavailable_case_count": summary.unavailable_case_count,
        "unavailable_reason": summary.metric_support["unavailable_reason"],
        "elapsed_physical_time_min": summary.elapsed_physical_time_min,
        "elapsed_physical_time_median": summary.elapsed_physical_time_median,
        "elapsed_physical_time_max": summary.elapsed_physical_time_max,
        "origin_time_min": summary.origin_time_min,
        "origin_time_max": summary.origin_time_max,
        "target_available_count": summary.target.available_count,
        "predicted_reached_count": summary.target.predicted_reached_count,
        "reference_reached_count": summary.target.reference_reached_count,
        "predicted_right_censored_count": summary.target.predicted_right_censored_count,
        "reference_right_censored_count": summary.target.reference_right_censored_count,
        "predicted_target_nonfinite_count": summary.target.predicted_nonfinite_count,
        "target_agreement_count": summary.target.agreement_count,
        "predicted_target_negative_water_count": summary.predicted_target_negative_water_count,
        "target_time_error_count": summary.target_time_error_count,
        "target_time_error_mean": summary.target_time_error_mean,
        "target_time_error_mae": summary.target_time_error_mae,
        **{f"moisture_{name}": summary.moisture.get(name) for name in _MOISTURE_VALUES},
        **{name: getattr(summary, name) for name in _STATE_COUNTS},
        "invalid_state_share": summary.invalid_state_count / summary.expected_state_count if summary.expected_state_count else None,
        "target_gap_count": summary.target_gap_count,
        "predicted_final_target_gap_mean": summary.predicted_final_target_gap_mean,
        "reference_final_target_gap_mean": summary.reference_final_target_gap_mean,
        "target_final_gap_error_mean": summary.target_final_gap_error_mean,
        "target_final_gap_error_mae": summary.target_final_gap_error_mae,
        "nonfinite_values": summary.plausibility.nonfinite_values,
        "negative_moisture_values": summary.plausibility.negative_moisture_values,
        "relative_humidity_bound_violations": summary.plausibility.relative_humidity_bound_violations,
        "temperature_range_violations": summary.plausibility.temperature_range_violations,
        "oscillatory_increment_count": summary.stability.oscillatory_increment_count,
        "abnormal_increment_growth_count": summary.stability.abnormal_growth_count,
    }
    for name in _NORMALIZED_COLUMNS:
        row[name] = None if summary.field_metrics is None else summary.field_metrics[name]
    for name in _RELATIVE_METRIC_IDS:
        row[f"{name}_unavailable_cases"] = None if summary.relative_unavailable_cases is None else summary.relative_unavailable_cases[name]
    result = None if summary.metrics is None else asdict(summary.metrics)
    for name in _SUMMARY_METRIC_COLUMNS:
        row[name] = None if result is None else result[name]
    return row


def _record_identity(record: Any) -> Mapping[str, Any]:
    """Return one admitted sequence-record identity mapping."""
    return _require_mapping(_record_value(record, "identity"), label="sequence record identity")


def _material_family(record: Any) -> str:
    """Return one authoritative material identity without parsing a case label."""
    material = _record_identity(record).get("material_family")
    if not isinstance(material, str) or not material:
        msg = "Transient sequence record identity requires material_family."
        raise ValueError(msg)
    return material


def _identity_step(identity: Mapping[str, Any]) -> float:
    """Return the model step in hours a record identity was evaluated at."""
    return float(_require_mapping(identity.get("evaluation_step"), label="record evaluation_step")["time_step_h"])


def _evaluated_step(source: _SequenceSource) -> float:
    """Return the one model step in hours all records of a frame were evaluated at."""
    steps = {_identity_step(_record_identity(record)) for record in _sequence_records(source)}
    if len(steps) != 1:
        msg = f"A transient frame's records must share one evaluated model step, got {sorted(steps)} h."
        raise ValueError(msg)
    return steps.pop()


class TransientEvaluationSession:
    """
    Hold bounded read-only reductions over one mapping of transient artifact frames.

    Parameters
    ----------
    frames : Mapping[str, TransientEvaluationInput]
        Named already-validated transient tables, each with its sequence source. Every table's
        record carries the persisted transient scaling state used to normalize absolute states.

    Notes
    -----
    The session keeps each table apart from its sequence source: inventory, steps,
    channels and grids read the array-free summaries, and arrays are opened only where a record
    or a case is requested. :meth:`close` closes each index once and drops every source; a computation
    over the frames of a closed session raises ``RuntimeError`` instead of returning an empty result.

    """

    def __init__(self, frames: Mapping[str, tables.TransientEvaluationInput]) -> None:
        """Validate input contracts and reconstruct their persisted scale artifacts."""
        if not isinstance(frames, Mapping) or not frames:
            msg = "Transient evaluation session requires one non-empty frame mapping."
            raise ValueError(msg)
        admitted: dict[str, tuple[tables.TransientTable, datasets.preprocessing.normalization.TrainScaling]] = {}
        roles: list[str | None] = []
        for name, data in frames.items():
            if not isinstance(name, str) or not name:
                msg = "Transient session frame names must be non-empty text."
                raise ValueError(msg)
            roles.append(_admit_input(data))
            admitted[name] = (data.table, _scale(data.table.metadata))
        # A panel draws every frame of the session, so validation frames and held-out ones, loaded apart, stay apart here too.
        contracts.refuse_validation_beside_held_out(roles)
        # Every session view compares its frames, so they must come from one recorded analysis implementation.
        contracts.require_common_analysis_producer({name: table.metadata.artifact_provenance for name, (table, _scale_state) in admitted.items()})
        self._frames = MappingProxyType(admitted)
        self._sources: Mapping[str, _SequenceSource] = MappingProxyType({name: data.source for name, data in frames.items()})
        self._case_dataframe_cache: dict[tuple[str, ...], pd.DataFrame] = {}
        self._summary_cache: dict[tuple[str, ...], tuple[TransientSessionSummary, ...]] = {}
        self._dataset_dataframe_cache: dict[tuple[str, ...], pd.DataFrame] = {}
        self._coordinate_records: dict[tuple[str, str], Any] = {}
        self._scored: dict[str, tuple[sequence_artifact.TransientSequenceRecordSummary | _ReducedRecord, ...]] | None = None
        self._gaps: dict[str, tuple[_ReducedRecord, ...]] = {}  # per frame scored across steps: its gaps, each with its reason

    @property
    def frame_names(self) -> tuple[str, ...]:
        """Return stable named frame order."""
        return tuple(self._frames)

    def _source(self, frame_name: str) -> _SequenceSource:
        """Return the sequence source of one named frame; a closed session refuses."""
        self._require_open()
        try:
            return self._sources[frame_name]
        except KeyError as error:
            msg = f"Unknown transient session frame {frame_name!r}."
            raise KeyError(msg) from error

    def _metadata(self, frame_name: str) -> tables.TransientEvaluationMetadata:
        """Return the metadata record of one named frame; a closed session refuses."""
        self._require_open()
        try:
            return self._frames[frame_name][0].metadata
        except KeyError as error:
            msg = f"Unknown transient session frame {frame_name!r}."
            raise KeyError(msg) from error

    def _require_open(self) -> None:
        """Refuse a computation over the frames of a closed session, which would otherwise return an empty result."""
        if not self._sources:  # a session is never built without sources: only close drops them
            msg = "This transient Evaluation session is closed; prepare the workflow again."
            raise RuntimeError(msg)

    def require_common_comparison_grids(self) -> None:
        """
        Compare every matched case's persisted exact grid without loading arrays, among the frames of one dataset role.

        A run has one frame per role (ID, material OOD), whose cases differ by design; frames of the same roles must hold the
        same exact cases on the same grids.
        """
        self._require_open()
        baselines: dict[frozenset[str], tuple[str, dict[tuple[str, str], Mapping[str, Any]]]] = {}
        for name, source in self._sources.items():
            grids: dict[tuple[str, str], Mapping[str, Any]] = {}
            for record in _sequence_records(source):
                key = (str(_record_value(record, "dataset_role")), str(_record_value(record, "case_id")))
                spatial = _record_identity(record).get("spatial_representation")
                if not isinstance(spatial, Mapping) or not spatial.get("grid_identity_sha256"):
                    msg = f"Transient model {name!r} case {key!r} lacks exact spatial identity."
                    raise ValueError(msg)
                if key in grids and grids[key] != spatial:
                    msg = f"Transient model {name!r} changes Evaluation grid within case {key!r}."
                    raise ValueError(msg)
                grids[key] = spatial
            roles = frozenset(role for role, _case_id in grids)
            if roles not in baselines:
                baselines[roles] = (name, grids)
                continue
            baseline_name, baseline = baselines[roles]
            if grids.keys() != baseline.keys():
                msg = f"Transient models {baseline_name!r} and {name!r} have different exact case memberships."
                raise ValueError(msg)
            for key, spatial in grids.items():
                if spatial != baseline[key]:
                    msg = f"Transient models {baseline_name!r} and {name!r} have incompatible Evaluation grids for case {key!r}."
                    raise ValueError(msg)

    @property
    def canonical_frames(self) -> Mapping[str, tables.TransientTable]:
        """Return the admitted table pairs, without their sequence sources or mutable session ownership."""
        return MappingProxyType({name: table for name, (table, _artifact) in self._frames.items()})

    @property
    def artifact_roots(self) -> tuple[Path, ...]:
        """Return exact artifact roots for report-output separation checks."""
        self._require_open()
        roots: list[Path] = []
        for table, _artifact in self._frames.values():
            value = table.metadata.artifact_root
            if not isinstance(value, str) or not value:
                msg = "Transient report rendering requires each table's artifact_root."
                raise ValueError(msg)
            roots.append(Path(value).resolve())
        return tuple(roots)

    def records(self, frame_name: str) -> tuple[Any, ...]:
        """Return admitted sequence records for one named frame."""
        source = self._source(frame_name)
        return source.records() if isinstance(source, sequence_artifact.TransientSequenceArtifactIndex) else source

    def material_families(self, frame_name: str) -> tuple[str, ...]:
        """Return exact material identities without opening indexed payloads."""
        return tuple(dict.fromkeys(_material_family(record) for record in _sequence_records(self._source(frame_name))))

    def dataset_role(self, frame_name: str) -> sequence_artifact.DatasetRole:
        """Return the exact run-relative Dataset role for one artifact frame."""
        source = self._source(frame_name)
        if isinstance(source, sequence_artifact.TransientSequenceArtifactIndex):
            return source.dataset_role
        dataset = self._metadata(frame_name).artifact_provenance.get("dataset")
        role = dataset.get("role") if isinstance(dataset, Mapping) else None
        if role in sequence_artifact.DATASET_ROLES:
            return cast("sequence_artifact.DatasetRole", role)
        roles = {_record_value(record, "dataset_role") for record in source}
        if len(roles) == 1 and (only := next(iter(roles))) in sequence_artifact.DATASET_ROLES:
            return cast("sequence_artifact.DatasetRole", only)
        msg = f"Transient artifact frame {frame_name!r} has inconsistent Dataset roles."
        raise ValueError(msg)

    def case_inventory(self) -> tuple[TransientCaseInventoryEntry, ...]:
        """Return every exact case with immutable owning-artifact provenance."""
        self._require_open()
        entries: list[TransientCaseInventoryEntry] = []
        for frame_name, (table, _artifact) in self._frames.items():
            source = self._sources[frame_name]
            if isinstance(source, sequence_artifact.TransientSequenceArtifactIndex):
                summaries = source.summaries
                case_ids = source.case_ids
                provenance = _require_mapping(source.provenance, label="transient artifact provenance")
                dataset_name = source.dataset_name
                artifact_root = source.root
                artifact_identity = source.identity_sha256
            else:
                summaries = source
                case_ids = tuple(dict.fromkeys(str(_record_value(summary, "case_id")) for summary in summaries))
                provenance = _require_mapping(table.metadata.artifact_provenance, label="transient artifact provenance")
                dataset_value = _require_mapping(
                    provenance.get("dataset"),
                    label="transient artifact Dataset provenance",
                )
                dataset_name_value = dataset_value.get("name")
                artifact_root_value = table.metadata.artifact_root
                if (
                    not isinstance(dataset_name_value, str)
                    or not dataset_name_value
                    or not isinstance(artifact_root_value, str)
                    or not artifact_root_value
                ):
                    msg = "Transient case inventory requires exact Dataset and artifact-root identity."
                    raise ValueError(msg)
                dataset_name = dataset_name_value
                artifact_root = Path(artifact_root_value).resolve()
                artifact_identity_value = provenance.get("identity_sha256")
                artifact_identity = (
                    artifact_identity_value
                    if isinstance(artifact_identity_value, str) and artifact_identity_value
                    else common.serialization.canonical_json_sha256(provenance)
                )
            dataset = _require_mapping(provenance.get("dataset"), label="transient artifact Dataset provenance")
            source_dataset_ids = dataset.get("source_dataset_ids")
            membership_digests = dataset.get("membership_digests")
            if (
                not isinstance(source_dataset_ids, list)
                or not source_dataset_ids
                or any(not isinstance(value, str) or not value for value in source_dataset_ids)
                or not isinstance(membership_digests, list)
                or not membership_digests
                or any(not isinstance(value, str) or not value for value in membership_digests)
            ):
                msg = "Transient case inventory requires exact Dataset source and membership identities."
                raise ValueError(msg)
            first_by_case = {str(_record_value(summary, "case_id")): summary for summary in summaries}
            for case_id in case_ids:
                summary = first_by_case[case_id]
                identity = _record_identity(summary)
                dataset_identity_value = identity.get("dataset_identity")
                dataset_identity = dataset_identity_value if isinstance(dataset_identity_value, Mapping) else {"artifact_dataset_name": dataset_name}
                simulation_identity = identity.get("simulation_identity")
                compact_case_id = simulation_identity.get("generation_case_id") if isinstance(simulation_identity, Mapping) else None
                if not isinstance(compact_case_id, str) or not compact_case_id:
                    compact_case_id = case_id
                entries.append(
                    TransientCaseInventoryEntry(
                        frame_name=frame_name,
                        case_id=case_id,
                        case_label=display_labels.case_display_label(compact_case_id),
                        material_family=_material_family(summary),
                        dataset_role=self.dataset_role(frame_name),
                        dataset_name=dataset_name,
                        source_dataset_ids=tuple(source_dataset_ids),
                        membership_digests=tuple(membership_digests),
                        artifact_root=artifact_root,
                        artifact_identity_sha256=artifact_identity,
                        dataset_identity=MappingProxyType(dict(dataset_identity)),
                        evaluation_assignment=(
                            MappingProxyType(dict(identity["evaluation_assignment"]))
                            if isinstance(identity.get("evaluation_assignment"), Mapping)
                            else None
                        ),
                    )
                )
        return tuple(entries)

    def partitioned_case_inventory(self) -> tuple[TransientCaseInventoryEntry, ...]:
        """Return a disjoint multi-artifact case union for one selected run."""
        inventory = self.case_inventory()
        case_ids = tuple(entry.case_id for entry in inventory)
        if not case_ids:
            msg = "Single-model Evaluation requires at least one exact case identity."
            raise ValueError(msg)
        if len(case_ids) != len(set(case_ids)):
            msg = "Single-model Evaluation artifact partitions contain duplicate exact case identities."
            raise ValueError(msg)
        return inventory

    def _frame_provenance(self, frame_name: str) -> dict[str, Any]:
        """Return exact artifact, Dataset, checkpoint, run, and protocol ownership."""
        index = self._source(frame_name)
        if not isinstance(index, sequence_artifact.TransientSequenceArtifactIndex):
            metadata = self._metadata(frame_name)
            provenance = metadata.artifact_provenance
            dataset_value = provenance.get("dataset")
            run_value = provenance.get("run")
            artifact_root = metadata.artifact_root
            if (
                not isinstance(dataset_value, Mapping)
                or dataset_value.get("role") not in sequence_artifact.DATASET_ROLES
                or not isinstance(artifact_root, str)
                or not artifact_root
            ):
                return {}
            run = run_value if isinstance(run_value, Mapping) else {}
            identity = _record_identity(index[0])
            identity_value = provenance.get("identity_sha256")
            artifact_identity = (
                identity_value if isinstance(identity_value, str) and identity_value else common.serialization.canonical_json_sha256(provenance)
            )
            return {
                "dataset_role": self.dataset_role(frame_name),
                "dataset_name": dataset_value.get("name"),
                "source_dataset_ids": tuple(dataset_value.get("source_dataset_ids", ())),
                "membership_digests": tuple(dataset_value.get("membership_digests", ())),
                "evaluation_assignments": tuple(dataset_value.get("evaluation_assignments", ())),
                "artifact_root": str(Path(artifact_root).resolve()),
                "artifact_identity_sha256": artifact_identity,
                "checkpoint_sha256": run.get("best_checkpoint_sha256"),
                "checkpoint_epoch": run.get("best_checkpoint_epoch"),
                "run_name": run.get("name"),
                "model_kind": identity.get("model_kind"),
                "time_step_h": _identity_step(identity),
                "evaluation_config_identity": identity.get("evaluation_config_identity"),
            }
        provenance = index.provenance
        dataset_value = provenance.get("dataset") if isinstance(provenance, Mapping) else None
        run_value = provenance.get("run") if isinstance(provenance, Mapping) else None
        dataset = dataset_value if isinstance(dataset_value, Mapping) else {}
        run = run_value if isinstance(run_value, Mapping) else {}
        identity = _record_identity(index.summaries[0])
        return {
            "dataset_role": self.dataset_role(frame_name),
            "dataset_name": index.dataset_name,
            "source_dataset_ids": tuple(dataset.get("source_dataset_ids", ())),
            "membership_digests": tuple(dataset.get("membership_digests", ())),
            "evaluation_assignments": tuple(dataset.get("evaluation_assignments", ())),
            "artifact_root": str(index.root),
            "artifact_identity_sha256": index.identity_sha256,
            "checkpoint_sha256": run.get("best_checkpoint_sha256"),
            "checkpoint_epoch": run.get("best_checkpoint_epoch"),
            "run_name": run.get("name"),
            "model_kind": identity.get("model_kind"),
            "time_step_h": _identity_step(identity),
            "evaluation_config_identity": identity.get("evaluation_config_identity"),
        }

    def case_ids(
        self,
        frame_name: str,
        *,
        material_family: str | None = None,
    ) -> tuple[str, ...]:
        """Return exact optionally material-filtered case IDs without opening payloads."""
        records = _sequence_records(self._source(frame_name))
        if material_family is not None:
            if not isinstance(material_family, str) or not material_family:
                msg = "material_family must be non-empty text or None."
                raise ValueError(msg)
            records = tuple(record for record in records if _material_family(record) == material_family)
        return tuple(dict.fromkeys(str(_record_value(record, "case_id")) for record in records))

    def record_summaries_for_case(
        self,
        frame_name: str,
        case_id: str,
    ) -> tuple[Any, ...]:
        """Return case-local sequence coordinates without opening numerical arrays."""
        records = _sequence_records(self._source(frame_name))
        selected = tuple(record for record in records if _record_value(record, "case_id") == case_id)
        if not selected:
            msg = f"Unknown transient artifact case {case_id!r}."
            raise KeyError(msg)
        return selected

    def record_for_coordinates(
        self,
        frame_name: str,
        case_id: str,
        *,
        mode: str,
        origin_index: int,
        requested_horizon: float | str,
    ) -> Any:
        """Load exactly one sequence selected from its compact case summary."""
        summaries = self.record_summaries_for_case(frame_name, case_id)
        matches = tuple(
            record
            for record in summaries
            if _record_value(record, "mode") == mode
            and _record_value(record, "origin_index") == origin_index
            and _requested_horizon(record) == requested_horizon
        )
        if len(matches) != 1:
            msg = "Transient protocol, origin, and horizon must identify exactly one sequence."
            raise ValueError(msg)
        summary = matches[0]
        index = self._source(frame_name)
        if isinstance(index, sequence_artifact.TransientSequenceArtifactIndex):
            return self._shared_record(frame_name, index, str(_record_value(summary, "record_id")))
        return summary

    def _shared_record(self, frame_name: str, index: sequence_artifact.TransientSequenceArtifactIndex, record_id: str) -> Any:
        """Return one record opened at most once per session from the frame's fixed index."""
        # Views of this session share each opened record; the index evicts per case and would reload it per view.
        key = (frame_name, record_id)
        if key not in self._coordinate_records:
            self._coordinate_records[key] = index.record(record_id)
        return self._coordinate_records[key]

    def full_autonomous_summaries(
        self,
        frame_name: str | None = None,
        *,
        material_family: str | None = None,
    ) -> tuple[Any, ...]:
        """Return compact complete-rollout summaries without opening case payloads."""
        frame_names = self.frame_names if frame_name is None else (frame_name,)
        selected: list[Any] = []
        case_keys: set[tuple[str, str]] = set()
        for name in frame_names:
            for summary in _sequence_records(self._source(name)):
                if _record_value(summary, "mode") != "autonomous_full" or _requested_horizon(summary) != "full":
                    continue
                if material_family is not None and _material_family(summary) != material_family:
                    continue
                case_id = _record_value(summary, "case_id")
                if not isinstance(case_id, str) or not case_id:
                    msg = "Full-autonomous transient summaries require non-empty case IDs."
                    raise ValueError(msg)
                key = (name, case_id)
                if key in case_keys:
                    msg = "Each transient case must have exactly one full-autonomous summary."
                    raise ValueError(msg)
                case_keys.add(key)
                selected.append(summary)
        if not selected:
            msg = "No full-autonomous transient summaries satisfy the requested context."
            raise ValueError(msg)
        return tuple(selected)

    def full_autonomous_records(
        self,
        frame_name: str | None = None,
        *,
        material_family: str | None = None,
    ) -> tuple[Any, ...]:
        """Return one optionally material-filtered full-autonomous record per case; a closed session refuses."""
        self._require_open()
        frame_names = self.frame_names if frame_name is None else (frame_name,)
        selected: list[Any] = []
        case_keys: set[tuple[str, str]] = set()
        for name in frame_names:
            index = self._source(name)
            for summary in _sequence_records(index):
                if _record_value(summary, "mode") != "autonomous_full" or _requested_horizon(summary) != "full":
                    continue
                if material_family is not None and _material_family(summary) != material_family:
                    continue
                case_id = _record_value(summary, "case_id")
                if not isinstance(case_id, str) or not case_id:
                    msg = "Full-autonomous transient records require non-empty case IDs."
                    raise ValueError(msg)
                key = (name, case_id)
                if key in case_keys:
                    msg = f"Transient frame {name!r} contains duplicate full-autonomous case {case_id!r}."
                    raise ValueError(msg)
                case_keys.add(key)
                selected.append(
                    self._shared_record(name, index, str(_record_value(summary, "record_id")))
                    if isinstance(index, sequence_artifact.TransientSequenceArtifactIndex)
                    else summary
                )
        if not selected:
            msg = "Transient target evidence requires full-autonomous, full-horizon records."
            raise ValueError(msg)
        return tuple(selected)

    def scaling_state(self, frame_name: str) -> Mapping[str, Any]:
        """Return the persisted train-only scaling state for one frame."""
        return _require_mapping(self._metadata(frame_name).scaling_state, label="transient scaling_state")

    def timing_report(self, frame_name: str) -> timing.TransientTimingReport:
        """Return one recomputed timing report from admitted artifact provenance."""
        provenance = _require_mapping(self._metadata(frame_name).artifact_provenance, label="artifact_provenance")
        timing_block = _require_mapping(provenance.get("timing"), label="artifact_provenance.timing")
        return timing.admit_transient_timing_report(_require_mapping(timing_block.get("report"), label="artifact_provenance.timing.report"))

    def pipeline_degradation(self) -> dict[str, comparison.AirflowDegradationMetrics]:
        """
        Return B/A evidence and truthful available or unavailable C evidence keyed by every frame whose B/A error is available.

        Without C the B/A drying-surrogate error is the frame's :meth:`selection_objective`, so it
        reduces cases exactly as checkpoint selection and the comparison ranking do, and a frame
        whose objective is unavailable has no entry. With C it is the artifact's B/A over the cases
        with both B and C rollouts, the support of C/A and C/B, so another case's incomplete B
        rollout leaves it available; it equals the objective when every case pairs. A frame whose
        role was evaluated at different steps scores on their common times, which the native-step C
        statistics cannot be cut to: its C is unavailable for that reason and its B/A is its objective.
        Condition D stands beside them from its own evidence (:meth:`_classical_evidence`), also where
        a frame has no B/A.
        """
        self._require_open()
        results: dict[str, comparison.AirflowDegradationMetrics] = {}
        metric_id = metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE
        across_steps = {name for names in self._step_groups() for name in names}
        for frame_name, (table, _artifact) in self._frames.items():
            provenance = _require_mapping(table.metadata.artifact_provenance, label="artifact_provenance")
            evaluation = _require_mapping(provenance.get("evaluation"), label="artifact_provenance.evaluation")
            pipeline = _require_mapping(evaluation.get("pipeline_analysis"), label="evaluation.pipeline_analysis")
            c_available = pipeline.get("c_available")
            if not isinstance(c_available, bool) or pipeline.get("fabricated_prediction_count") != 0:
                msg = "Pipeline provenance requires boolean C availability and zero fabricated predictions."
                raise ValueError(msg)
            upstream = pipeline.get("upstream_airflow_error")
            upstream_error = float(upstream) if isinstance(upstream, Real) and not isinstance(upstream, bool) else None
            if c_available and frame_name not in across_steps:
                raw_metrics = _require_mapping(pipeline.get("metrics"), label="evaluation.pipeline_analysis.metrics")
                raw_metric = _require_mapping(raw_metrics.get(metric_id), label=f"pipeline metric {metric_id}")
                results[frame_name] = comparison.build_airflow_degradation_metrics(
                    metric_id=metric_id,
                    # C/A and C/B cover only the cases with both rollouts, so B/A is taken over the same paired cases.
                    drying_surrogate_error=_required_pipeline_metric(raw_metric, "drying_surrogate_error"),
                    complete_pipeline_error=_required_pipeline_metric(raw_metric, "complete_pipeline_error"),
                    airflow_substitution_discrepancy=_required_pipeline_metric(raw_metric, "airflow_substitution_discrepancy"),
                    upstream_airflow_error=upstream_error,
                )
                continue
            reasons = [_C_ACROSS_STEPS_REASON] if c_available else pipeline.get("c_unavailable_reasons")
            if not isinstance(reasons, list) or not reasons or any(not isinstance(reason, str) or not reason for reason in reasons):
                msg = "Unavailable pipeline C requires exact non-empty reasons."
                raise ValueError(msg)
            surrogate_error = self.selection_objective(frame_name)
            if not math.isfinite(surrogate_error) and "classical" not in pipeline:
                continue
            results[frame_name] = comparison.build_airflow_degradation_metrics(
                metric_id=metric_id,
                drying_surrogate_error=surrogate_error if math.isfinite(surrogate_error) else None,
                complete_pipeline_error=None,
                airflow_substitution_discrepancy=None,
                upstream_airflow_error=upstream_error,
                unavailable_reason="; ".join(reasons),
            )
        return {name: replace(item, **self._classical_evidence(name, across_steps=name in across_steps)) for name, item in results.items()}

    def _classical_evidence(self, frame_name: str, *, across_steps: bool) -> dict[str, Any]:
        """
        Return the errors and case counts of condition D and the drying-time errors of B and D, or the reason a frame has none of D.

        The drying times are those of each side's own course, B's and COMSOL's from its record and D's from its own evidence, over the
        cases C pairs, as the field errors beside them. Across steps D is unavailable like C, whose statistics are of the native step too.
        """
        pipeline = self._metadata(frame_name).artifact_provenance["evaluation"]["pipeline_analysis"]
        if across_steps or "classical" not in pipeline:
            reason = _C_ACROSS_STEPS_REASON if "classical" in pipeline else pipeline.get("classical_unavailable_reason")
            return {"classical_unavailable_reason": reason}
        errors: defaultdict[str, list[tuple[str, float]]] = defaultdict(list)
        for record in self.full_autonomous_summaries(frame_name):
            case, target = pipeline["cases"][_record_value(record, "case_id")], _record_value(record, "target")
            courses = {"B/A": target, **{f"D/A {name}": solved["target"] or {} for name, solved in case["classical"].items()}}
            for stage, course in courses.items():
                times = course.get("predicted_time_to_target"), target["reference_time_to_target"]
                if case["status"] == "paired" and None not in times:
                    errors[stage].append((_material_family(record), abs(times[0] - times[1])))
        means = {stage: (learning.metrics.metrics.material_case_mean(cases), len(cases)) for stage, cases in errors.items()}
        return {"classical": pipeline["classical"], "drying_time_errors": means}

    def close(self) -> None:
        """Close each sequence index once and release table, source, scaling, payload, and derived-table references; computations then refuse."""
        for index in {id(source): source for source in self._sources.values()}.values():
            if isinstance(index, sequence_artifact.TransientSequenceArtifactIndex):
                index.close()
        self._frames = MappingProxyType({})
        self._sources = MappingProxyType({})
        self._case_dataframe_cache.clear()
        self._summary_cache.clear()
        self._dataset_dataframe_cache.clear()
        self._coordinate_records.clear()
        self._scored = None
        self._gaps = {}

    def _step_groups(self) -> dict[tuple[str, ...], tuple[float, ...]]:
        """Return the frame names of every Dataset role whose frames were evaluated at different model steps, with those steps."""
        tolerance = domain.time_axis.TIME_TOLERANCE_H
        steps = {name: _evaluated_step(source) for name, source in self._sources.items()} if len(self._sources) > 1 else {}
        if not steps or np.ptp(list(steps.values())) <= tolerance:
            return {}
        roles: dict[str, list[str]] = {}
        for name in steps:
            roles.setdefault(self.dataset_role(name), []).append(name)
        groups = {tuple(names): tuple(steps[name] for name in names) for names in roles.values()}
        return {names: group for names, group in groups.items() if np.ptp(group) > tolerance}

    def _scored_records(self, frame_name: str) -> tuple[sequence_artifact.TransientSequenceRecordSummary | _ReducedRecord, ...]:
        """
        Return the array-free records a frame's scores reduce: its persisted summaries, else its records reduced to statistics.

        When the frames of one Dataset role were evaluated at different model steps, their cases and grids must pair, and each
        of their records at an origin and a horizon every step evaluates is reduced on its samples at the physical times every
        frame of that role reaches (:func:`_join_case`). The join runs case by case: each case's payloads are opened once and
        only its reduced records are kept. Such a record without a common time after its origin, or without its counterpart in
        every frame that can hold one, stays a gap of its frame with its reason (``_gaps``), whatever its mode, never silently
        dropped.
        """
        if self._scored is None:
            scored: dict[str, tuple[sequence_artifact.TransientSequenceRecordSummary | _ReducedRecord, ...]] = {}
            gaps: dict[str, tuple[_ReducedRecord, ...]] = {}
            groups = self._step_groups()
            if groups:
                self.require_common_comparison_grids()
            for names, steps in groups.items():
                joined: dict[str, list[_ReducedRecord]] = {name: [] for name in names}
                frame_steps = dict(zip(names, steps, strict=True))
                for case_id in self.case_ids(names[0]):
                    for name, records in _join_case({name: self._case_records(name, case_id) for name in names}, frame_steps).items():
                        joined[name].extend(records)
                for name, reduced in joined.items():
                    scored[name] = tuple(record for record in reduced if record.unavailable_reason is None)
                    if missing := tuple(record for record in reduced if record.unavailable_reason is not None):
                        gaps[name] = missing
            for name, source in self._sources.items():
                if name not in scored:
                    scored[name] = tuple(
                        record if isinstance(record, sequence_artifact.TransientSequenceRecordSummary) else _reduced_record(record)
                        for record in _sequence_records(source)
                    )
            # Only a completed join is kept, so a refused pairing refuses every later score as well.
            self._scored, self._gaps = scored, gaps
        return self._scored[frame_name]

    def _case_records(self, frame_name: str, case_id: str) -> tuple[Any, ...]:
        """Return the full records of one case of a frame, opening an indexed artifact's case payload."""
        index = self._source(frame_name)
        if isinstance(index, sequence_artifact.TransientSequenceArtifactIndex):
            return index.records(case_id=case_id)
        return self.record_summaries_for_case(frame_name, case_id)

    def case_dataframe(self, *, modes: Sequence[str] = _DEFAULT_MODES) -> pd.DataFrame:
        """
        Return cached cumulative and endpoint rows for every available sequence, and for every record without common times.

        A gap of frames scored across steps, a record without a common time after its origin or without its counterpart in every
        frame that can hold one, keeps its rows without scores, one unavailable case each, with its origin in hours;
        ``unavailable_reason`` names why a row has none. The rows of every full rollout, a gap included, also hold its drying
        outcomes, its time to target and its stored practical measures (:func:`_drying_columns`). A view of the field errors takes
        :meth:`field_error_case_dataframe`, which refuses such a table.
        """
        self._require_open()
        selected = _validate_modes(modes)
        cached = self._case_dataframe_cache.get(selected)
        if cached is not None:
            return cached.copy(deep=True)
        rows: list[dict[str, Any]] = []
        for frame_name, (_frame, artifact) in self._frames.items():
            for record in (*self._scored_records(frame_name), *self._gaps.get(frame_name, ())):
                mode = _record_value(record, "mode")
                if mode not in selected:
                    continue
                horizon = _requested_horizon(record)
                for scope in ("cumulative", "endpoint"):
                    summary = _summarize_group(
                        (record,),
                        frame=frame_name,
                        material_family=_material_family(record),
                        artifact=artifact,
                        mode=mode,
                        horizon=horizon,
                        scope=scope,
                        unavailable_cases=(),
                    )
                    row = _summary_row(summary)
                    row.update(self._frame_provenance(frame_name))
                    identity = _record_identity(record)
                    assignment = identity.get("evaluation_assignment")
                    row["declared_evaluation_role"] = assignment["role"] if isinstance(assignment, Mapping) else row.get("dataset_role", "id")
                    row["evaluation_relation"] = assignment["relation"] if isinstance(assignment, Mapping) else None
                    row.update(
                        {
                            "case_id": _record_value(record, "case_id"),
                            "origin_index": _record_value(record, "origin_index"),
                        }
                    )
                    if mode == "autonomous_full" and horizon == "full":
                        row.update(_drying_columns(record))
                    rows.append(row)
        result = pd.DataFrame.from_records(rows)
        self._case_dataframe_cache[selected] = result
        return result.copy(deep=True)

    def selection_objective(self, frame_name: str) -> float:
        """Return the selection objective of one frame's complete autonomous rollouts, NaN when any case is unavailable."""
        return self.selection_errors(frame_name)[metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE]

    def selection_errors(self, frame_name: str) -> dict[str, float]:
        """
        Return the selection objective and every field metric of one frame's complete autonomous rollouts.

        Each case enters with its physical field statistics summed over its
        cumulative full rollout, as its material summary holds them; the errors
        average equally over the cases of a material and over the materials, as
        checkpoint selection does. A frame with any incomplete rollout returns NaN
        everywhere, so partial evidence never ranks; a case that ends before one
        step has no state error to enter, nor has a material of such cases alone;
        an unavailable relative norm is NaN.
        A full rollout without a common time after its origin refuses, naming it.
        """
        self._require_open()
        _frame, artifact = self._frames[frame_name]
        materials = [
            summary
            for summary in self.summaries(modes=("autonomous_full",))
            if summary.frame == frame_name
            and summary.requested_horizon == "full"
            and summary.scope == "cumulative"
            and summary.metric_support.get("unavailable_reason") != sequence_artifact.CASE_BEFORE_ONE_STEP
        ]
        self._refuse_gaps(("autonomous_full",))
        if not materials or any(summary.field_metrics is None for summary in materials):
            return dict.fromkeys(_NORMALIZED_COLUMNS, math.nan)
        values, _unavailable = _population_metrics([case for summary in materials for case in summary.case_statistics], artifact)
        return {name: math.nan if value is None else value for name, value in values.items()}

    def series_styles(self) -> series.SeriesStyles:
        """
        Return the fixed style of every series this comparison can draw, resolved once over all its loaded frames.

        Each frame contributes its run (model kind and selected checkpoint), Dataset role, evaluated step and materials from its
        provenance (``series.comparison_styles``); every transient view takes these styles, so a run keeps its colour in a view
        that holds evidence for only some runs, and its frames at several steps differ by line style. Each frame's whole series is
        also held under the frame name, for views drawn per frame.
        """
        self._require_open()
        members: dict[str, list[tuple[Any, ...]]] = {}
        for frame_name in self.frame_names:
            provenance = self._frame_provenance(frame_name)
            facts = (provenance.get("model_kind"), provenance.get("dataset_role"), provenance.get("checkpoint_sha256"), provenance.get("time_step_h"))
            members[frame_name] = [(facts[0], facts[1], material, facts[2], facts[3]) for material in self.material_families(frame_name)]
        styles = series.comparison_styles(member for frame_members in members.values() for member in frame_members)
        styles.update(series.select_styles(members, styles))
        return styles

    def relative_norm_curve(self, frame_name: str, *, time_axis: str = "hours", case_ids: Collection[str] | None = None) -> tables.RelativeNormCurve:
        """
        Return the relative L2 and H1 of one frame's complete autonomous rollouts at every exact physical time or phase point.

        At each post-origin time every case present enters the material-case mean of its per-case norm, as the horizon value
        does; ``case_ids`` restricts the cases to one dataset choice (one material, or a pooled role). A case whose predicted
        field at that time is non-finite voids that field's value there (NaN) and is counted in ``nonfinite_cases``; a case
        whose reference lies below the field's floor only lowers ``supported_cases``; both stay in ``cases`` and their other
        times and fields count. Row columns: ``physical_time``, ``metric_id``, ``value`` (also NaN when a material has no
        supported case), ``cases``, ``supported_cases`` and ``nonfinite_cases``. The record's ``members`` hold the entity facts
        (``series.ENTITY_COLUMNS``) of every material of the drawn cases, by which a view looks up the curve's style. With
        ``time_axis="phase"`` the clock column is ``phase``, every grid point of ``time_ui.phase_cohort``, and the record's
        ``phase_label`` names the cohort.
        """
        phase = time_ui.is_phase(time_axis)
        reduction = learning.metrics.metrics
        floors = {field: domain.tasks.registry.get_task("transient_drying").reference_floor(field) for field in sequence_artifact.STATE_ORDER}
        # Per exact time or phase point: (material, field statistics of the state, which fields of the predicted state are finite).
        by_time: dict[float, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        # Loaded artifacts hold array-free summaries; the full records carry the states.
        records = [record for record in self.full_autonomous_records(frame_name) if case_ids is None or _record_value(record, "case_id") in case_ids]
        # Each pooled record with the states it contributes: every post-origin state, or its phase states (the origin a candidate).
        pooled: list[tuple[Any, np.ndarray | slice]] = [(record, slice(1, None)) for record in records]
        phase_label: str | None = None
        if phase:
            completion: list[time_ui.Completion] = [reference_completion(record) for record in records]
            cohort = time_ui.phase_cohort([_record_value(record, "physical_times") for record in records], completion)
            pooled = [(records[case], states) for case, states in zip(cohort.cases, cohort.states, strict=True)]
            by_time, phase_label = {float(point): [] for point in time_ui.PHASE_GRID}, cohort.label()
        for record, states in pooled:
            prediction = np.asarray(_record_value(record, "predicted_states"), dtype=np.float64)[states]
            reference = np.asarray(_record_value(record, "reference_states"), dtype=np.float64)[states]
            spacing = metrics.grid_spacing(_static_conditioning(record, grid_shape=reference.shape[-2:]))
            rows = metrics.state_field_statistics(prediction, reference, spacing=spacing)
            times = time_ui.PHASE_GRID if phase else np.asarray(_record_value(record, "physical_times"), dtype=np.float64)[states]
            material = _material_family(record)
            for time, state, sums in zip(times, prediction, rows, strict=True):
                by_time.setdefault(float(time), []).append((material, sums, np.isfinite(state).all(axis=(-2, -1))))
        clock = "phase" if phase else "physical_time"
        result: list[dict[str, Any]] = []
        for time, cases in sorted(by_time.items()):
            for norm in reduction.RELATIVE_NORMS:
                for index, field in enumerate(sequence_artifact.STATE_ORDER):
                    finite = [(material, sums) for material, sums, fields in cases if fields[index]]
                    per_case = [(material, reduction.case_relative_norm(sums[index], norm=norm, floor=floors[field])) for material, sums in finite]
                    # A phase point of a frame without a reached case, or a field a case predicts non-finite there, has no value.
                    value = reduction.material_case_mean(per_case) if per_case and len(finite) == len(cases) else None
                    result.append(
                        {
                            clock: time,
                            "metric_id": f"physical_relative_{norm}_{field}",
                            "value": math.nan if value is None else value,
                            "cases": len(cases),
                            "supported_cases": sum(case_value is not None for _material, case_value in per_case),
                            "nonfinite_cases": len(cases) - len(finite),
                        }
                    )
        curve = pd.DataFrame.from_records(result, columns=[clock, "metric_id", "value", "cases", "supported_cases", "nonfinite_cases"])
        provenance = self._frame_provenance(frame_name)
        facts = (provenance.get("model_kind"), provenance.get("dataset_role"), provenance.get("checkpoint_sha256"), provenance.get("time_step_h"))
        members = tuple((facts[0], facts[1], material, facts[2], facts[3]) for material in sorted({_material_family(record) for record in records}))
        return tables.RelativeNormCurve(curve, tables.RelativeNormCurveMetadata(members=members, phase_label=phase_label))

    def _refuse_gaps(self, modes: Collection[str]) -> None:
        """Refuse the field errors of these modes while one of their records is a gap across steps, not a case too short for a step; name each."""
        short = sequence_artifact.CASE_BEFORE_ONE_STEP
        gaps = {name: [gap for gap in records if gap.mode in modes and gap.unavailable_reason != short] for name, records in self._gaps.items()}
        if any(gaps.values()):
            named = "; ".join(
                f"{name!r}: "
                + ", ".join(
                    f"{gap.case_id!r} at {gap.origin_time:g} h ({gap.mode}, {gap.requested_horizon})"
                    + (f" without its counterpart in {', '.join(map(repr, gap.missing_frames))}" if gap.missing_frames else "")
                    for gap in records
                )
                for name, records in gaps.items()
                if records
            )
            msg = (
                "Frames of one Dataset role evaluated at different steps hold records without a shared physical time after their "
                f"origin or without their counterpart in every frame ({named}); no view of field errors or ranking reduces "
                "an incomplete population. The summaries and case rows show them unavailable."
            )
            raise ValueError(msg)

    def _reduce_summaries(self, *, modes: tuple[str, ...]) -> tuple[TransientSessionSummary, ...]:
        """
        Reduce exact record groups per material, mode, and horizon.

        A gap across steps leaves its group without field errors, for its reason, but with the drying outcomes of all its records.
        """
        results: list[TransientSessionSummary] = []
        compared_steps = {name: steps for names, steps in self._step_groups().items() for name in names}
        for frame_name, (table, artifact) in self._frames.items():
            records = [*self._scored_records(frame_name), *self._gaps.get(frame_name, ())]
            groups: dict[tuple[str, str, float | str], list[sequence_artifact.TransientSequenceRecordSummary | _ReducedRecord]] = {}
            for record in records:
                mode = _record_value(record, "mode")
                if mode in modes:
                    groups.setdefault((_material_family(record), mode, _requested_horizon(record)), []).append(record)
            unavailable = table.metadata.unavailable_horizons
            # A frame scored across steps counts only the entries at an origin and a horizon its join compares, as for records.
            steps = compared_steps.get(frame_name, ())
            entries = [_require_mapping(item, label="transient unavailable horizon") for item in unavailable]
            entries = [entry for entry in entries if _compared(entry["requested_horizon"], entry.get("origin_time_h", math.nan), steps)]
            if "rolling_origin" in modes:
                # Every material shows each rolling horizon that any case reaches or requests, so its missing cases stay visible.
                horizons = {horizon for _material, mode, horizon in groups if mode == "rolling_origin"} | {
                    entry["requested_horizon"] for entry in entries if isinstance(entry["requested_horizon"], float)
                }
                for material in {_material_family(record) for record in records}:
                    for horizon in horizons:
                        groups.setdefault((material, "rolling_origin", horizon), [])
            for (material, mode, horizon), grouped in groups.items():
                unavailable_cases = _unavailable_cases(
                    entries,
                    mode=mode,
                    horizon=horizon,
                    case_ids=set(self.case_ids(frame_name, material_family=material)),
                )
                results.extend(
                    _summarize_group(
                        grouped,
                        frame=frame_name,
                        material_family=material,
                        artifact=artifact,
                        mode=mode,
                        horizon=horizon,
                        scope=scope,
                        unavailable_cases=unavailable_cases,
                    )
                    for scope in ("cumulative", "endpoint")
                )
        return tuple(results)

    def summaries(self, *, modes: Sequence[str] = _DEFAULT_MODES) -> tuple[TransientSessionSummary, ...]:
        """Return cached reductions per material, mode, and horizon group, one with a gap across steps without field errors but with its reason."""
        self._require_open()
        selected = _validate_modes(modes)
        cached = self._summary_cache.get(selected)
        if cached is not None:
            return cached
        resolved = self._reduce_summaries(modes=selected)
        self._summary_cache[selected] = resolved
        return resolved

    def field_error_dataframe(self) -> pd.DataFrame:
        """Return :meth:`dataset_dataframe` for a view of its field errors; refused while any record is a gap across steps."""
        table = self.dataset_dataframe()
        self._refuse_gaps(_DEFAULT_MODES)
        return table

    def field_error_case_dataframe(self) -> pd.DataFrame:
        """Return the full rollouts of :meth:`case_dataframe` for a view of their field errors; refused while one is a gap across steps."""
        table = self.case_dataframe(modes=("autonomous_full",))
        self._refuse_gaps(("autonomous_full",))
        return table

    def dataset_dataframe(self, *, modes: Sequence[str] = _DEFAULT_MODES) -> pd.DataFrame:
        """
        Return one cached scalar table of the summaries, which holds the drying outcomes of every full rollout.

        ``unavailable_reason`` marks a row without field errors, as a gap across steps leaves it. A view of the field errors takes
        :meth:`field_error_dataframe`, which refuses such a table.
        """
        self._require_open()
        selected = _validate_modes(modes)
        cached = self._dataset_dataframe_cache.get(selected)
        if cached is not None:
            return cached.copy(deep=True)
        result = pd.DataFrame.from_records([_summary_row(summary) for summary in self.summaries(modes=selected)])
        if not result.empty:
            provenance_by_frame = {frame_name: self._frame_provenance(frame_name) for frame_name in self.frame_names}
            for column in next(iter(provenance_by_frame.values())):
                result[column] = result["frame"].map(lambda frame_name, key=column: provenance_by_frame[str(frame_name)][key])
        self._dataset_dataframe_cache[selected] = result
        return result.copy(deep=True)


def _matched(times: np.ndarray, others: np.ndarray) -> np.ndarray:
    """
    Return which of ``times`` lie within ``domain.time_axis.TIME_TOLERANCE_H`` of one of the ascending ``others``.

    Each time is held against its nearest neighbour on either side of its sorted position, in memory linear in both axes;
    stored chain times lie at least a minute apart, far beyond twice the tolerance, so every match is one-to-one.
    """
    if not others.size:
        return np.zeros(times.shape, dtype=bool)
    above = np.minimum(np.searchsorted(others, times), others.size - 1)
    nearest = np.minimum(np.abs(times - others[np.maximum(above - 1, 0)]), np.abs(times - others[above]))
    return nearest <= domain.time_axis.TIME_TOLERANCE_H


def _compared(horizon: float | str, origin: float, steps: Collection[float]) -> bool:
    """
    Return whether frames scored across ``steps`` compare a record or unavailable entry at ``origin`` and ``horizon`` hours.

    The origin must lie on every step's chain, as 0 h does on each (an entry without an origin, NaN, lies on none), and the
    horizon must be ``full`` or one every step evaluates; without steps everything is compared.
    """
    return all(
        (origin == 0.0 or sequence_artifact.horizon_applies(origin, step))
        and (horizon == "full" or sequence_artifact.horizon_applies(float(horizon), step))
        for step in steps
    )


def _join_case(records_by_frame: Mapping[str, Sequence[Any]], steps: Mapping[str, float]) -> dict[str, tuple[_ReducedRecord, ...]]:
    """
    Return each frame's compared records of one case reduced on the physical times all frames' full rollouts of it reach.

    A time is common when every frame's full autonomous rollout holds a time within ``domain.time_axis.TIME_TOLERANCE_H`` of it
    after the origin, so a 0.25 h and a 1 h chain share their whole hours; without a full rollout in every frame no time is
    common. A record is compared when its origin lies on every frame's chain and its horizon is ``full`` or a whole multiple of
    every frame's step in ``steps`` (:func:`_compared`); another record (the finer step's one-step records, 0.25 and 0.5 h beside
    1 h, or a rolling origin at 3 h beside a 2 h chain) is not evaluated at every step and stays out, as a horizon not applicable
    at one step does. Each compared record is reduced on its origin and its later samples at the common times, so cumulative
    errors are taken over the common samples alone; one without a common later sample, of whatever mode, is a gap that holds no
    statistics. Every other compared record needs its counterpart, of its mode and horizon at its origin, in each other frame
    that can hold one: every frame, but for a one-step record, whose horizon is its frame's step, only the frames at that step.
    Without one it is a gap that names the frames lacking it. A case that ends before one step of a frame has no state error in any.
    """
    chains = {
        name: np.asarray(_record_value(record, "physical_times"), dtype=np.float64)[1:]
        for name, records in records_by_frame.items()
        for record in records
        if _record_value(record, "mode") == "autonomous_full" and _requested_horizon(record) == "full"
    }
    shared = next(iter(chains.values())) if chains.keys() == records_by_frame.keys() else np.empty(0)
    for times in chains.values():
        shared = shared[_matched(shared, times)]
    joined: dict[str, list[_ReducedRecord]] = {name: [] for name in records_by_frame}
    origins: dict[tuple[str, str, float | str], list[float]] = {}
    for name, records in records_by_frame.items():
        for record in records:
            times = np.asarray(_record_value(record, "physical_times"), dtype=np.float64)
            if _compared(_requested_horizon(record), float(times[0]), steps.values()):
                reduced = _reduced_record(record, np.concatenate(([0], 1 + np.flatnonzero(_matched(times[1:], shared)))))
                joined[name].append(reduced)
                origins.setdefault((name, reduced.mode, reduced.requested_horizon), []).append(reduced.origin_time)
    if any(not times.size for times in chains.values()):
        short = sequence_artifact.CASE_BEFORE_ONE_STEP
        return {name: tuple(replace(record, unavailable_reason=short) for record in records) for name, records in joined.items()}
    held = {key: np.sort(values) for key, values in origins.items()}
    tolerance = domain.time_axis.TIME_TOLERANCE_H
    for name, reduced_records in joined.items():
        for index, record in enumerate(reduced_records):
            # A one-step record's horizon is its frame's step, so only the frames at that step can hold its counterpart.
            one_step = record.mode == "teacher_forced_one_step"
            peers = [other for other in joined if other != name and (not one_step or abs(steps[other] - steps[name]) <= tolerance)]
            origin, key = np.asarray([record.origin_time]), (record.mode, record.requested_horizon)
            missing = tuple(other for other in peers if not _matched(origin, held.get((other, *key), np.empty(0)))[0])
            if missing:
                # A gap without a common time keeps that reason in its row, while its refusal still names the frames lacking it.
                reason = record.unavailable_reason or _COUNTERPART_MISSING_REASON
                reduced_records[index] = replace(record, unavailable_reason=reason, missing_frames=missing)
    return {name: tuple(records) for name, records in joined.items()}


def _reduced_record(record: Any, samples: np.ndarray | None = None) -> _ReducedRecord:
    """
    Reduce one record's states, or only its ``samples`` (its origin first), to the statistics every summary reads.

    The result holds no state array. ``samples`` select a record joined across steps: without a later state, of a record
    without a common time after its origin, they give a gap that holds no statistics and no final gap, as does a chain of the initial
    state alone. The final gap is read at the last common time and needs only a finite predicted state there; time to target, status,
    moisture error, measures and the count of invalid states stay the persisted ones of the record's own steps, so a comparison
    never cuts them off.
    """
    times = np.asarray(_record_value(record, "physical_times"), dtype=np.float64)
    prediction = np.asarray(_record_value(record, "predicted_states"), dtype=np.float32)
    reference = np.asarray(_record_value(record, "reference_states"), dtype=np.float32)
    target = _require_mapping(_record_value(record, "target"), label="record target")
    reason = sequence_artifact.CASE_BEFORE_ONE_STEP if times.size < _ORIGIN_PLUS_TRANSITION_COUNT else None
    if samples is not None:
        times, prediction, reference = times[samples], prediction[samples], reference[samples]
        reason = reason or (_NO_COMMON_TIME_REASON if samples.size < _ORIGIN_PLUS_TRANSITION_COUNT else None)
        final_gap = None
        if reason is None and np.isfinite(prediction[-1]).all():
            static = _static_conditioning(record, grid_shape=prediction.shape[-2:])
            scalars = np.asarray(_record_value(record, "scalar_conditioning"), dtype=np.float64)
            wet = rollout.wet_fraction_series(prediction[-1:], static=static, scalars=scalars, target_wet_basis=float(target["target_moisture_wb"]))
            final_gap = float(wet[0]) - float(target["limit"])
        final_time = None if final_gap is None else float(times[-1])
        target = {**target, "predicted_final_gap": final_gap, "predicted_final_time": final_time}
    return _ReducedRecord(
        mode=str(_record_value(record, "mode")),
        case_id=str(_record_value(record, "case_id")),
        origin_index=int(_record_value(record, "origin_index")),
        requested_horizon=_requested_horizon(record),
        identity=_record_identity(record),
        target=target,
        origin_time=float(times[0]),
        elapsed_physical_time=float(times[-1] - times[0]),
        metric_statistics=None if reason else _state_statistics(record, prediction, reference),
        unavailable_reason=reason,
    )


def _state_statistics(record: Any, prediction: np.ndarray, reference: np.ndarray) -> dict[str, Mapping[str, object]]:
    """
    Return the scope statistics and diagnostics of one record's selected predicted and reference states, its origin first.

    Each scope counts every selected predicted value as required and computed and accumulates them only when all are finite;
    the diagnostics inspect the selected states.
    """
    if prediction.shape != reference.shape or prediction.shape[0] < _ORIGIN_PLUS_TRANSITION_COUNT:
        msg = "Transient records require matching origin-plus-transition state arrays."
        raise ValueError(msg)
    scalar = np.asarray(_record_value(record, "scalar_conditioning"), dtype=np.float64)
    if scalar.shape != (len(sequence_artifact.SCALAR_ORDER),):
        msg = "Transient record scalar_conditioning must retain the canonical Dataset scalar fields."
        raise ValueError(msg)
    static = _static_conditioning(record, grid_shape=prediction.shape[-2:])
    statistics: dict[str, Mapping[str, object]] = {}
    for scope, rows in (("cumulative", slice(1, None)), ("endpoint", slice(-1, None))):
        selected = prediction[rows]
        support = validity_contract.support_evidence(required=selected.size, computed=selected.size, finite=int(np.isfinite(selected).sum()))
        accumulator = metrics.TransientMetricAccumulator(scope=scope)
        if support["available"]:
            accumulator.update(
                physical_prediction=selected,
                physical_reference=reference[rows],
                f_surf=np.asarray(scalar[2]),
                rho_bu_dry=static[_RHO_BULK_DENSITY_INDEX],
                spacing=metrics.grid_spacing(static),
            )
        statistics[scope] = {**support, "statistics": accumulator.state_dict() if support["available"] else None}
    statistics["diagnostics"] = {
        "plausibility": asdict(metrics.derive_plausibility_diagnostics(prediction[1:], temperature_range=metrics.TEMPERATURE_PLAUSIBILITY_RANGE_K)),
        "stability": asdict(metrics.derive_stability_diagnostics(prediction)),
    }
    return statistics


def _validate_modes(modes: Sequence[str]) -> tuple[str, ...]:
    """Return unique declared default or caller-selected evaluation modes."""
    result = tuple(modes)
    if not result or any(mode not in _DEFAULT_MODES for mode in result) or len(set(result)) != len(result):
        msg = "modes must be unique supported transient evaluation modes."
        raise ValueError(msg)
    return result


def _unavailable_cases(
    unavailable: Sequence[Any],
    *,
    mode: str,
    horizon: float | str,
    case_ids: set[str],
) -> set[str]:
    """
    Return the material's cases, whatever records exist at the horizon, with an explicit unsupported rolling origin or horizon.

    Of a frame scored across steps, ``unavailable`` holds only the entries its join compares (:func:`_compared`).
    """
    cases: set[str] = set()
    if mode != "rolling_origin":
        return cases
    for item in unavailable:
        mapping = _require_mapping(item, label="transient unavailable horizon")
        if mapping.get("requested_horizon") == horizon:
            case_id = mapping.get("case_id")
            if isinstance(case_id, str) and case_id in case_ids:
                cases.add(case_id)
    return cases


def _train_scales(artifact: datasets.preprocessing.normalization.TrainScaling) -> dict[str, float]:
    """Return the run's Train state scale of every canonical state field."""
    return contracts.output_scales(artifact, output_fields=sequence_artifact.STATE_ORDER)


def _population_metrics(
    cases: Sequence[learning.metrics.metrics.CaseStatistics],
    artifact: datasets.preprocessing.normalization.TrainScaling,
) -> tuple[dict[str, float | None], dict[str, int]]:
    """
    Return the drying objective and every field metric of one case population, with the unavailable counts.

    :mod:`learning.metrics.metrics` averages each case's statistics equally over the cases
    of a material and over the materials, as checkpoint selection does: RMSE takes its root
    after the means, a relative norm divides within each case first.
    """
    task = domain.tasks.registry.get_task("transient_drying")
    scales = _train_scales(artifact)
    objective = metrics.drying_objective(cases, train_scales=scales)
    floors = {field: task.reference_floor(field) for field in sequence_artifact.STATE_ORDER}
    values, unavailable = learning.metrics.metrics.field_metric_values(
        cases, train_scales=scales, reference_floors=floors, output_groups=task.output_groups
    )
    return {metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE: objective, **values}, unavailable


def _group_errors(
    case_states: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    material_family: str,
    artifact: datasets.preprocessing.normalization.TrainScaling,
) -> tuple[_TransientMetricSummary, tuple[learning.metrics.metrics.CaseStatistics, ...], dict[str, float | None], dict[str, int]]:
    """Return the moisture metrics, per-case field statistics, and field metrics of one material group, each case weighing equally."""
    merged = {case_id: metrics.TransientMetricAccumulator.merged(states) for case_id, states in case_states.items()}
    moisture = metrics.summarize_moisture((material_family, accumulator.case_moisture()) for accumulator in merged.values())
    cases = tuple(accumulator.case_statistics(case_id, material_family) for case_id, accumulator in merged.items())
    values, unavailable = _population_metrics(cases, artifact)
    return moisture, cases, values, unavailable


def _summarize_group(
    records: Sequence[sequence_artifact.TransientSequenceRecordSummary | _ReducedRecord],
    *,
    frame: str,
    material_family: str,
    artifact: datasets.preprocessing.normalization.TrainScaling,
    mode: str,
    horizon: float | str,
    scope: str,
    unavailable_cases: Collection[str],
) -> TransientSessionSummary:
    """
    Merge the sufficient statistics of one exact material/mode/horizon/scope group of array-free records.

    The drying outcomes are those of every record (:func:`_drying_outcomes`). A gap across steps has no field errors, so its group has
    none either, for the reason of the gap, and its case is unavailable, counted once with the ``unavailable_cases`` of the horizon. A
    case that ends before one step is counted there too, and the errors are those of the group's other cases, if it has any; a group
    without records has none because no record reaches its horizon.
    """
    if {_material_family(record) for record in records} - {material_family}:
        msg = "Transient summary group mixes material identities."
        raise ValueError(msg)
    scored = [record for record in records if record.unavailable_reason is None]
    missing = {record.case_id for record in records if record.unavailable_reason is not None}
    short = sequence_artifact.CASE_BEFORE_ONE_STEP
    gaps = (record.unavailable_reason for record in records if record.unavailable_reason not in {None, short})
    reason = next(gaps, None if scored else short if records else "no_records_at_horizon")
    case_states: dict[str, list[Mapping[str, object]]] = {}
    support = dict.fromkeys(("required", "computed", "finite"), 0)
    plausibility = _empty_plausibility()
    stability = _empty_stability()
    for record in scored:
        statistics = record.metric_statistics
        if statistics is None:
            message = "Indexed transient summaries require persisted metric statistics."
            raise ValueError(message)
        metric_evidence = _require_mapping(statistics[scope], label=f"metric_statistics.{scope}")
        for name in support:
            support[name] += int(metric_evidence[f"{name}_value_count"])
        if metric_evidence.get("available") is True:
            case_states.setdefault(record.case_id, []).append(
                _require_mapping(metric_evidence.get("statistics"), label=f"metric_statistics.{scope}.statistics")
            )
        current_plausibility, current_stability = _persisted_diagnostics(statistics["diagnostics"])
        plausibility = metrics.PlausibilityDiagnostics(
            plausibility.inspected_values + current_plausibility.inspected_values,
            plausibility.nonfinite_values + current_plausibility.nonfinite_values,
            plausibility.negative_moisture_values + current_plausibility.negative_moisture_values,
            plausibility.relative_humidity_bound_violations + current_plausibility.relative_humidity_bound_violations,
            plausibility.temperature_range_violations + current_plausibility.temperature_range_violations,
        )
        stability = metrics.StabilityDiagnostics(
            stability.increment_count + current_stability.increment_count,
            stability.nonfinite_increment_count + current_stability.nonfinite_increment_count,
            stability.oscillatory_increment_count + current_stability.oscillatory_increment_count,
            stability.abnormal_growth_count + current_stability.abnormal_growth_count,
        )
    metric_support = validity_contract.support_evidence(**support)
    if reason is not None:
        metric_support |= {"available": False, "unavailable_reason": reason}
    elapsed = [record.elapsed_physical_time for record in scored] or [math.nan]
    origins = [record.origin_time for record in records] or [math.nan]
    moisture, case_statistics, field_metrics, unavailable = (
        _group_errors(case_states, material_family=material_family, artifact=artifact) if metric_support["available"] else (None, (), None, None)
    )
    return TransientSessionSummary(
        frame=frame,
        material_family=material_family,
        mode=mode,
        requested_horizon=horizon,
        scope=scope,
        metrics=moisture,
        case_statistics=case_statistics,
        field_metrics=field_metrics,
        relative_unavailable_cases=unavailable,
        metric_support=metric_support,
        contributing_record_count=len(scored),
        contributing_case_count=len({record.case_id for record in scored}),
        unavailable_case_count=len(missing.union(unavailable_cases)),
        elapsed_physical_time_min=float(np.min(elapsed)),
        elapsed_physical_time_median=float(np.median(elapsed)),
        elapsed_physical_time_max=float(np.max(elapsed)),
        origin_time_min=float(np.min(origins)),
        origin_time_max=float(np.max(origins)),
        plausibility=plausibility,
        stability=stability,
        **_drying_outcomes(records),
    )
