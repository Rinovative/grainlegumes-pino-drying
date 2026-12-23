"""Provide a compact synthetic steady Evaluation table with payload files and complete provenance, and its edited copies.

Responsibilities:
  - Re-export the two-case steady artifact table, which the plot catalog owns, for panel, session, and dataset-cut tests
  - Derive a new table from one, with replaced record fields and an edited copy of its provenance

Design principles:
  - One builder serves the tests and the catalog, so the fixture shape cannot drift between them
  - Tests change metadata as producers do: a new snapshot record beside copied rows, so no table sharing the old record sees it

This module does NOT:
  - Build the table itself; ``src.analysis.catalog.analysis_catalog_evaluation`` does
  - Validate the edited metadata; the code under test does
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from src.analysis.catalog.analysis_catalog_evaluation import steady_frame
from src.analysis.presentation import analysis_presentation_tables as tables

if TYPE_CHECKING:
    from src.analysis.evaluation.evaluation_tables import SteadyTable

__all__ = ["edited", "mutable", "steady_frame"]


def mutable(value: Any) -> Any:
    """Return a plain mutable deep copy of a snapshot document: dicts and lists all the way down, tuples kept as tuples."""
    if isinstance(value, Mapping):
        return {key: mutable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(mutable(item) for item in value)
    if isinstance(value, list):
        return [mutable(item) for item in value]
    return value


def edited(table: SteadyTable, provenance: Callable[[dict[str, Any]], object] | None = None, **fields: Any) -> SteadyTable:
    """Return ``table`` with copied rows, its record's ``fields`` replaced and ``provenance`` applied to a mutable provenance copy."""
    if provenance is not None:
        document = mutable(table.metadata.artifact_provenance)
        provenance(document)
        fields["artifact_provenance"] = tables.snapshot_document(document)
    return tables.AnalysisTable(table.rows.copy(deep=True), replace(table.metadata, **fields))
