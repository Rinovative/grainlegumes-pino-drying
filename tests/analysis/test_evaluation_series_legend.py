"""Protect the model, material and role entries that the series legend of the steady Evaluation figures hands to the figure legend.

Responsibilities:
  - Check that entries of different groups keep their own handles under equal text, so a model named like a material keeps its marker
  - Check that a model whose points carry several material markers gets a colour swatch beside a grey key of the shapes
  - Check that only the markers of the series that draw a point decide a model's entry and the material key

Design principles:
  - The series legend is checked where it hands its entries to the shared figure legend, whose placement its own tests protect

This module does NOT:
  - Check legend placement or the pooled-material key of the steady views
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.patches import Patch
from support.steady_evaluation import edited, steady_frame

from src.analysis.evaluation.evaluation_plot import evaluation_plot_layout as layout
from src.analysis.presentation import analysis_visual_semantics as visual_semantics

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from src.analysis.evaluation.evaluation_tables import SteadyTable


def _material_frame(frame: SteadyTable, material: str) -> SteadyTable:
    """Return an independent copy of ``frame`` whose provenance selects ``material``."""
    return edited(frame, lambda provenance: provenance["selection"].update(material_families=[material]))


def _recorded(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Return what the series legend will hand the figure legend: its keyword arguments and its (label, handle) ``pairs``."""
    handed: dict[str, Any] = {}

    def recording(_figure: Any, _axes: Any, handles: list[Any], labels: list[str], **kwargs: Any) -> None:
        handed.update(kwargs, pairs=list(zip(labels, handles, strict=True)))

    monkeypatch.setattr(layout.figure_layout, "add_legend", recording)
    return handed


def _titled(handed: dict[str, Any]) -> dict[str, list[str]]:
    """Return the labels of the entries every group of the recorded legend owns, by its title."""
    labels_of = {id(handle): label for label, handle in handed["pairs"]}  # the groups own their entries by handle
    return {title: [labels_of[id(handle)] for handle in members] for title, members in handed["groups"].items()}


def test_a_model_over_several_markers_is_a_colour_swatch_and_a_model_named_like_a_material_keeps_its_own_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model «lentil» draws chickpea squares and lentil circles, model B chickpea squares: «lentil» is a model and a material entry."""
    frame, _x_grid = steady_frame(tmp_path)
    frames = {f"{run} {material}": _material_frame(frame, material) for run, material in (("m", "chickpea"), ("m", "lentil"), ("b", "chickpea"))}
    groups = {"Chickpea, ID": {"lentil": "m chickpea", "B": "b chickpea"}, "Lentil, ID": {"lentil": "m lentil"}}
    marker = visual_semantics.MATERIAL_MARKERS
    styles = {
        "m chickpea": visual_semantics.SeriesStyle("#0072b2", "-", marker["chickpea"]),
        "m lentil": visual_semantics.SeriesStyle("#0072b2", "-", marker["lentil"]),
        "b chickpea": visual_semantics.SeriesStyle("#d55e00", "-", marker["chickpea"]),
    }
    handed = _recorded(monkeypatch)
    figure, axes = plt.subplots(1, 2, squeeze=False)
    layout.add_series_legend(figure, axes, frames, groups, styles, points=True, name_roles=False)
    plt.close(figure)
    assert _titled(handed) == {"Model": ["lentil", "B"], "Material": ["Chickpea", "Lentil"]}
    assert handed["groups"]["Model"][0] is not handed["groups"]["Material"][1]  # model «lentil» and material «lentil» stay two entries
    grey, square = to_hex("0.35"), marker["chickpea"]
    swatch = handed["pairs"][0][1]  # no material's marker: a patch in the model's colour
    assert isinstance(swatch, Patch)
    assert to_hex(swatch.get_facecolor()) == "#0072b2"
    entries = [(label, handle.get_marker(), to_hex(handle.get_color())) for label, handle in handed["pairs"][1:]]
    assert entries == [("B", square, "#d55e00"), ("Chickpea", square, grey), ("Lentil", "o", grey)]


def test_only_the_series_that_draw_a_point_decide_a_models_entry_and_the_material_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model A draws chickpea squares and lentil circles but no field-pea diamond: its swatch stands beside a key of the two drawn shapes only."""
    frame, _x_grid = steady_frame(tmp_path)
    materials = {"a chickpea": "chickpea", "a lentil": "lentil", "a field pea": "field_pea", "b chickpea": "chickpea"}
    frames = {key: _material_frame(frame, material) for key, material in materials.items()}
    groups = {"Chickpea, ID": {"A": "a chickpea", "B": "b chickpea"}, "Lentil, ID": {"A": "a lentil"}, "Field pea, ID": {"A": "a field pea"}}
    marker = visual_semantics.MATERIAL_MARKERS
    colours = {"a": "#0072b2", "b": "#d55e00"}  # by the model a key starts with
    styles = {key: visual_semantics.SeriesStyle(colours[key[0]], "-", marker[material]) for key, material in materials.items()}
    handed = _recorded(monkeypatch)
    figure, axes = plt.subplots(1, 3, squeeze=False)
    layout.add_series_legend(figure, axes, frames, groups, styles, points=True, drawn={"a chickpea", "a lentil", "b chickpea"}, name_roles=False)
    plt.close(figure)
    assert _titled(handed) == {"Model": ["A", "B"], "Material": ["Chickpea", "Lentil"]}  # no field pea, whose diamond is not drawn
    swatch, square = handed["groups"]["Model"]
    assert isinstance(swatch, Patch)
    assert (square.get_marker(), to_hex(square.get_color())) == (marker["chickpea"], "#d55e00")
