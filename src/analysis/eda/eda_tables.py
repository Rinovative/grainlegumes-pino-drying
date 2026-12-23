"""Own the typed metadata record of a generated-data EDA table.

Responsibilities:
  - Declare the task, field, case-accounting and Dataset identity facts that travel beside EDA rows
  - Name the EDA table as the shared pair of rows and that record

Design principles:
  - One record serves source, stored-case, published Dataset and catalog EDA; each factory supplies the facts applicable to its source
  - An absent accounting count stays distinguishable from a real zero
  - The record is immutable and never enters a persisted artifact; it holds its documents as read-only snapshots and its
    typed maps as read-only copies, whoever builds it

This module does NOT:
  - Build, load or validate EDA frames, or resolve field capabilities
  - Decide which accounting a consumer requires
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.analysis.presentation import analysis_presentation_tables as tables

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True, slots=True)
class EDAMetadata:
    """Task, field, case-accounting and Dataset identity facts of one EDA table."""

    task_id: str
    task_contract_digest: str
    field_names: tuple[str, ...]
    field_units: Mapping[str, str]
    field_representations: Mapping[str, str]
    field_roles: Mapping[str, str] | None = None
    field_categories: Mapping[str, tuple[str, ...]] | None = None
    spatial_shape: tuple[int, ...] | None = None
    dataset_backend: str | None = None
    analysis_representation: str | None = None
    complete_schedule_available: bool | None = None
    case_accounting_scope: str | None = None
    loaded_case_count: int | None = None
    available_case_count: int | None = None
    total_discovered_case_count: int | None = None
    failed_case_count: int | None = None
    incomplete_case_count: int | None = None
    invalid_case_count: int | None = None
    exclusion_reasons: Mapping[str, int] | None = None
    generated_batch_identity: Mapping[str, Any] | None = None
    source_manifest_sha256: str | None = None
    dataset_id: str | None = None
    dataset_view: str | None = None
    normalization: str | None = None
    dataset_manifest: Mapping[str, Any] | None = None
    source_physical_field_units: Mapping[str, str] | None = None
    display_label: str | None = None

    def __post_init__(self) -> None:
        """Hold the documents as read-only snapshots and the typed maps as read-only copies, whoever builds the record."""
        tables.detach_record_fields(
            self,
            documents=("generated_batch_identity", "dataset_manifest"),
            maps=(
                "field_units",
                "field_representations",
                "field_roles",
                "field_categories",
                "exclusion_reasons",
                "source_physical_field_units",
            ),
        )


EDATable = tables.AnalysisTable[EDAMetadata]
