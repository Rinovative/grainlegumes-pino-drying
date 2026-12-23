"""Own the typed metadata records of generation-input diagnostic tables.

Responsibilities:
  - Declare the parameter units that travel beside a campaign outcome table
  - Declare the per-side case counts that travel beside an input comparison table
  - Name both tables as the shared pair of rows and their record

Design principles:
  - Records are immutable and never enter a persisted artifact; the units are held as a read-only copy, whoever builds the record
  - Case counts keep the A/B order of the compared Datasets

This module does NOT:
  - Build, group or render the tables
  - Validate the admitted generation inputs
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.analysis.presentation import analysis_presentation_tables as tables

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True, slots=True)
class CampaignOutcomeMetadata:
    """Parameter units of one campaign outcome table."""

    parameter_units: Mapping[str, str]

    def __post_init__(self) -> None:
        """Hold the units as a read-only copy, whoever builds the record."""
        tables.detach_record_fields(self, maps=("parameter_units",))


@dataclass(frozen=True, slots=True)
class InputComparisonMetadata:
    """Mean case counts of Dataset A and Dataset B behind one comparison table, in A/B order."""

    mean_case_counts: tuple[int, int]


CampaignOutcomeTable = tables.AnalysisTable[CampaignOutcomeMetadata]
InputComparisonTable = tables.AnalysisTable[InputComparisonMetadata]
