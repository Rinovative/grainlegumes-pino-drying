"""Own the typed metadata records of evaluation tables and the transient runtime envelope.

Responsibilities:
  - Declare the steady, transient, relative-norm-curve and matched-performance records that travel beside evaluation rows
  - Name each evaluation table as the shared pair of rows and its record
  - Declare the runtime envelope that holds a transient table next to its sequence access

Design principles:
  - Records are immutable and never enter Parquet, provenance JSON or any other persisted artifact
  - A record holds its nested documents as read-only snapshots and its typed maps as read-only copies, whoever builds it
  - Optional fields cover actual producer omissions; a consumer that requires evidence still refuses its absence
  - The envelope is runtime state: its sequence source is either the admitted indexed artifact or an eager in-memory tuple

This module does NOT:
  - Build, admit, validate or persist evaluation tables or sequence artifacts
  - Open sequence arrays or own the sequence index
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.analysis.presentation import analysis_presentation_tables as tables

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import SimpleNamespace

    from .evaluation_transient_artifact import TransientSequenceArtifactIndex, TransientSequenceRecord


@dataclass(frozen=True, slots=True)
class SteadyEvaluationMetadata:
    """Task, field, provenance and optional admitted-run evidence of one steady evaluation table."""

    task_id: str
    output_fields: tuple[str, ...]
    output_units: tuple[str, ...]
    provenance_complete: bool
    artifact_root: str | None = None
    artifact_provenance: Mapping[str, Any] | None = None
    input_fields: tuple[str, ...] | None = None
    input_units: tuple[str, ...] | None = None
    output_groups: tuple[tuple[str, tuple[str, ...]], ...] | None = None
    train_scales: Mapping[str, float] | None = None
    reference_floors: Mapping[str, float] | None = None
    dataset_role: str | None = None
    normalized_group_macro_rmse: Mapping[str, Any] | None = None
    artifact_kind: Literal["steady_field"] | None = None
    artifact_scope: Literal["canonical"] | None = None
    completed_run_config: Mapping[str, Any] | None = None
    completed_run_summary: Mapping[str, Any] | None = None
    source_artifact_provenance: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        """Hold the documents as read-only snapshots and the typed maps as read-only copies, whoever builds the record."""
        tables.detach_record_fields(
            self,
            documents=(
                "artifact_provenance",
                "normalized_group_macro_rmse",
                "completed_run_config",
                "completed_run_summary",
                "source_artifact_provenance",
            ),
            maps=("train_scales", "reference_floors"),
        )


@dataclass(frozen=True, slots=True)
class TransientEvaluationMetadata:
    """Provenance, horizon availability, scaling and optional admitted-run evidence of one transient evaluation table."""

    artifact_provenance: Mapping[str, Any]
    unavailable_horizons: tuple[Mapping[str, Any], ...]
    scaling_state: Mapping[str, Any]
    artifact_root: str | None = None
    artifact_scope: Literal["canonical", "scoped_partial"] | None = None
    completed_run_config: Mapping[str, Any] | None = None
    completed_run_summary: Mapping[str, Any] | None = None
    physical_split: Mapping[str, Any] | None = None
    output_fields: tuple[str, ...] | None = None
    field_metadata: Mapping[str, Mapping[str, object]] | None = None
    field_units: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        """Hold the documents as read-only snapshots and the typed map as a read-only copy, whoever builds the record."""
        tables.detach_record_fields(
            self,
            documents=(
                "artifact_provenance",
                "unavailable_horizons",
                "scaling_state",
                "completed_run_config",
                "completed_run_summary",
                "physical_split",
                "field_metadata",
            ),
            maps=("field_units",),
        )


@dataclass(frozen=True, slots=True)
class RelativeNormCurveMetadata:
    """Members behind one relative-norm curve as (model kind, Dataset role, material, checkpoint SHA, evaluated Δt in hours), and its phase label."""

    members: tuple[tuple[str | None, str | None, str, str | None, float | None], ...]
    phase_label: str | None = None


@dataclass(frozen=True, slots=True)
class MatchedPerformanceMetadata:
    """Primary and optional separate comparison labels projected from the admitted lineage comparison."""

    primary_comparison: str
    separate_comparison: str | None = None


SteadyTable = tables.AnalysisTable[SteadyEvaluationMetadata]
TransientTable = tables.AnalysisTable[TransientEvaluationMetadata]
RelativeNormCurve = tables.AnalysisTable[RelativeNormCurveMetadata]
MatchedPerformanceTable = tables.AnalysisTable[MatchedPerformanceMetadata]


@dataclass(frozen=True, slots=True)
class TransientEvaluationInput:
    """Runtime envelope of one transient table and the sequence access that serves its records."""

    table: TransientTable
    source: TransientSequenceArtifactIndex | tuple[TransientSequenceRecord | SimpleNamespace, ...]
