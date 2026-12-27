"""Declare capability-aware user-facing EDA section and plot presentation order.

Responsibilities:
  - Keep section keys, tab names, plot keys, and display names reviewable together
  - Derive consecutive hierarchical labels without changing scientific APIs
  - Refuse a declared registry with duplicate keys at import

Design principles:
  - Numbering is presentation metadata derived from tuple order
  - Plot functions remain independent from tab position and display numbering
  - Reordering one view changes no file name, function name, or scientific identity

This module does NOT:
  - Wire plot callables or construct semantic notebook controls
  - Implement plot mathematics or admit artifact scientific contracts
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


@dataclass(frozen=True)
class PlotPresentation:
    """
    Define one stable plot key and its unnumbered user-facing name.

    Parameters
    ----------
    key : str
        Stable callable-registry identifier. Numbering never participates.
    name : str
        Human-readable name before hierarchical numbering is derived.
    required_capabilities : frozenset[str], optional
        Scientific capabilities a selected dataset must provide for visibility.

    Notes
    -----
    Instances are immutable presentation metadata, not scientific plot identity.

    """

    key: str
    name: str
    required_capabilities: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SectionPresentation:
    """
    Define one ordered notebook section and its ordered plot choices.

    Parameters
    ----------
    key : str
        Stable section identifier used by panel selection APIs.
    name : str
        Unnumbered user-facing tab name.
    plots : tuple[PlotPresentation, ...]
        At least two plot specifications in display order.

    Notes
    -----
    Instances are frozen. Tuple order is the sole source of display numbering.

    """

    key: str
    name: str
    plots: tuple[PlotPresentation, ...]


EDA_SECTIONS = (
    SectionPresentation(
        key="metadata_fields",
        name="Metadata & field statistics",
        plots=(
            PlotPresentation(
                "metadata_statistics",
                "Generated case parameters",
                frozenset({"generated_output"}),
            ),
            PlotPresentation(
                "parameter_distributions",
                "Scalar material conditioning",
                frozenset({"generated_output"}),
            ),
            PlotPresentation(
                "field_value_distributions",
                "Field value distributions",
                frozenset({"spatial_fields"}),
            ),
            PlotPresentation(
                "spatial_field_maps",
                "Retained spatial fields",
                frozenset({"spatial_fields"}),
            ),
        ),
    ),
    SectionPresentation(
        key="spectral_analysis",
        name="Spectral analysis",
        plots=(
            PlotPresentation(
                "isotropic_spectra",
                "Isotropic spectra and cumulative energy",
                frozenset({"spectral"}),
            ),
            PlotPresentation(
                "directional_spectra",
                "Flow and cross-stream directional spectra",
                frozenset({"spectral"}),
            ),
            PlotPresentation(
                "spectral_evolution",
                "Cross-stream spectral evolution along flow direction",
                frozenset({"spectral"}),
            ),
        ),
    ),
    SectionPresentation(
        key="transient_process_evidence",
        name="Transient states & schedules",
        plots=(
            PlotPresentation(
                "transient_state_snapshots",
                "Exact physical-time state snapshots",
                frozenset({"transient_state", "physical_time"}),
            ),
            PlotPresentation(
                "transient_state_trajectories",
                "Reference trajectories over drying phase and hours",
                frozenset({"transient_state", "physical_time"}),
            ),
            PlotPresentation(
                "transient_completion_target",
                "Completion and target attainment",
                frozenset({"completion", "physical_time"}),
            ),
        ),
    ),
)


def eda_sections_for_capabilities(
    capabilities: Sequence[str],
) -> tuple[SectionPresentation, ...]:
    """Return the one EDA registry filtered by selected-dataset capabilities."""
    available = frozenset(capabilities)
    sections = tuple(
        SectionPresentation(
            key=section.key,
            name=section.name,
            plots=tuple(plot for plot in section.plots if plot.required_capabilities.issubset(available)),
        )
        for section in EDA_SECTIONS
    )
    return tuple(section for section in sections if section.plots)


def require_unique_keys(sections: Sequence[SectionPresentation]) -> None:
    """Refuse a declared registry whose section keys or plot keys repeat, since panels look views up by key."""
    for keys in ([section.key for section in sections], [plot.key for section in sections for plot in section.plots]):
        if len(keys) != len(set(keys)):
            message = f"Duplicate presentation key in {keys}."
            raise ValueError(message)


def numbered_registry(
    sections: Sequence[SectionPresentation],
) -> Iterator[tuple[SectionPresentation, str, tuple[tuple[PlotPresentation, str], ...]]]:
    """
    Yield registry entries with labels derived only from public display order.

    Parameters
    ----------
    sections : Sequence[SectionPresentation]
        Declarative section registry in the order shown to notebook users.

    Yields
    ------
    tuple
        Section specification, numbered tab label, and ordered plot
        specifications paired with numbered dropdown labels.

    """
    for section_index, section in enumerate(sections, start=1):
        plots = tuple((plot, f"{section_index}-{plot_index}. {plot.name}") for plot_index, plot in enumerate(section.plots, start=1))
        yield section, f"{section_index}. {section.name}", plots


require_unique_keys(EDA_SECTIONS)
