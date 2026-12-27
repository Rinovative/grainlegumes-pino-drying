"""Protect the model and material entries that the series legend of the steady Evaluation figures hands to the figure legend.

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


def test_only_drawn_markers_decide_a_models_entry_and_equal_texts_stay_separate_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model «lentil» draws chickpea squares, lentil circles and no field-pea diamond, model B squares: a swatch, a square, two materials."""
    frame, _x_grid = steady_frame(tmp_path)
    materials = {"m chickpea": "chickpea", "m lentil": "lentil", "m field pea": "field_pea", "b chickpea": "chickpea"}
    frames = {
        key: edited(frame, lambda provenance, material=material: provenance["selection"].update(material_families=[material]))
        for key, material in materials.items()
    }
    groups = {
        "Chickpea, ID": {"lentil": "m chickpea", "B": "b chickpea"},
        "Lentil, ID": {"lentil": "m lentil"},
        "Field pea, ID": {"lentil": "m field pea"},
    }
    marker = visual_semantics.MATERIAL_MARKERS
    colours = {"m": "#0072b2", "b": "#d55e00"}  # by the model a key starts with
    styles = {key: visual_semantics.SeriesStyle(colours[key[0]], "-", marker[material]) for key, material in materials.items()}
    handed: dict[str, Any] = {}

    def recording(_figure: Any, _axes: Any, handles: list[Any], labels: list[str], **kwargs: Any) -> None:
        """Record the entries the series legend hands the figure legend."""
        handed.update(kwargs, pairs=list(zip(labels, handles, strict=True)))

    monkeypatch.setattr(layout.figure_layout, "add_legend", recording)
    figure, axes = plt.subplots(1, 3, squeeze=False)
    layout.add_series_legend(figure, axes, frames, groups, styles, points=True, drawn={"m chickpea", "m lentil", "b chickpea"}, name_roles=False)
    plt.close(figure)

    labels_of = {id(handle): label for label, handle in handed["pairs"]}  # the groups own their entries by handle
    titled = {title: [labels_of[id(handle)] for handle in members] for title, members in handed["groups"].items()}
    assert titled == {"Model": ["lentil", "B"], "Material": ["Chickpea", "Lentil"]}  # no field pea, whose diamond is not drawn
    grey, square = to_hex("0.35"), marker["chickpea"]
    swatch = handed["pairs"][0][1]  # no material's marker: a patch in the model's colour
    assert isinstance(swatch, Patch)
    assert to_hex(swatch.get_facecolor()) == colours["m"]
    entries = [(label, handle.get_marker(), to_hex(handle.get_color())) for label, handle in handed["pairs"][1:]]
    assert entries == [("B", square, colours["b"]), ("Chickpea", square, grey), ("Lentil", marker["lentil"], grey)]
