"""Own the typed metadata record of a raw steady analysis table.

Responsibilities:
  - Declare the provenance a steady artifact writer or raw artifact reader attaches to its rows
  - Name the raw steady table as the shared pair of rows and that record

Design principles:
  - The record is immutable and travels beside the rows, never inside ``DataFrame.attrs`` or any persisted artifact
  - The provenance is held as a read-only snapshot, whoever builds the record
  - Both fields are optional because a bare raw table remains a supported input to the evaluation builder

This module does NOT:
  - Validate, persist or read artifacts, or build the evaluation table from the raw rows
  - Define the evaluation, EDA or generation-input records
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.analysis.presentation import analysis_presentation_tables as tables

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True, slots=True)
class RawSteadyMetadata:
    """Publication root and provenance document supplied by the steady writer or raw artifact reader."""

    artifact_root: str | None = None
    artifact_provenance: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        """Hold the provenance as a read-only snapshot, whoever builds the record."""
        tables.detach_record_fields(self, documents=("artifact_provenance",))


RawSteadyTable = tables.AnalysisTable[RawSteadyMetadata]
