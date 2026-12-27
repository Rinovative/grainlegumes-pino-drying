"""Plot what the parameter-OOD twins say.

Responsibilities:
  - Draw every twin pair as one point per group of quantities, coloured by material, with the quantities of the three largest named below the panel

Design principles:
  - A figure has one column per run and one row per compared error
  - A twin without a pair is counted in the note, never dropped silently, also where no pair is left to draw
  - The figure ranks no quantity, because the pairs per quantity are too few

This module does NOT:
  - Pair cases or group quantities; ``evaluation_ood`` does
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pandas as pd

from src.analysis.evaluation import evaluation_ood as ood
from src.analysis.evaluation.evaluation_plot import evaluation_plot_layout as layout
from src.analysis.presentation import analysis_display_labels as display_labels
from src.analysis.presentation import analysis_visual_semantics as visual_semantics
from src.analysis.ui import analysis_ui_figure_layout as figure_layout

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.figure import Figure

_DODGE: Final = 0.2  # the materials of one group stand this far apart


def plot_twin_pairs(runs: Mapping[str, Mapping[str, pd.DataFrame]], *, models: Sequence[str] = ()) -> Figure:
    """Plot the twins' errors minus their partners' per group of quantities from ``run_pairs`` by run label; ``models`` end the title."""
    quantities = list(next(iter(runs.values())))
    figure, axes = figure_layout.panel_figure(len(quantities), len(runs), panel_in=(5.6, 4.0), sharey="row")
    every = pd.concat([pairs for by_error in runs.values() for pairs in by_error.values()])
    materials = sorted(set(every["material_family"]))
    for row, quantity in enumerate(quantities):
        for axis, by_error in zip(axes[row], runs.values(), strict=True):
            drawn = by_error[quantity].dropna(subset="difference")
            # Mapping the empty text columns of a panel without a pair leaves text, hence the explicit type.
            offsets = (drawn["material_family"].map(materials.index).astype(float) - (len(materials) - 1) / 2.0) * _DODGE
            drawn = drawn.assign(place=drawn["group"].map(ood.GROUPS.index).astype(float) + offsets)
            axis.axhline(0.0, color="0.6", linewidth=0.8, zorder=0)
            for material, points in drawn.groupby("material_family"):
                color, marker = visual_semantics.material_color(str(material)), visual_semantics.MATERIAL_MARKERS[str(material)]
                label = display_labels.material_display_label(str(material))
                axis.scatter(points["place"], points["difference"], color=color, marker=marker, s=28, alpha=0.8, label=label)
            largest = drawn.loc[drawn["difference"].abs().nlargest(3).index]
            for rank, x, y in zip("123", largest["place"], largest["difference"], strict=False):
                axis.annotate(rank, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=figure_layout.TICK_PT)
            names = [f"{rank}  {quantity_name}" for rank, quantity_name in zip("123", largest["moved_quantity"], strict=False)]
            axis.set_xlabel("\n".join(names), fontsize=figure_layout.TICK_PT)
            axis.set_xlim(-0.6, len(ood.GROUPS) - 0.4)
            axis.set_xticks(range(len(ood.GROUPS)), ood.GROUPS)
        figure_layout.label_rows_once(axes[row : row + 1], f"Twin minus partner:\n{ood.QUANTITIES[quantity]}")
    for axis, run in zip(axes[0], runs if len(runs) > 1 else (), strict=False):
        figure_layout.set_panel_title(axis, run)
    handles, labels = figure_layout.legend_entries(axes.flat)
    if labels:
        figure_layout.add_legend(figure, axes, handles, labels)
    notes = ["The three differences largest in size are numbered in every panel and name their quantity below it."]
    if unpaired := int((every["reason"] != "").sum()):
        notes.append(f"Without a pair and not drawn: {unpaired} of {len(every)} comparisons, named in the table.")
    title = f"Error of a case with one quantity outside its range{layout.models_suffix(models)}"
    figure_layout.set_figure_title(figure, axes, title, note="\n".join(notes))
    return figure
