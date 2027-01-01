"""Catalog the plots of the overview of all finished networks on synthetic inputs.

Responsibilities:
  - Declare one catalog entry per overview sub-type
  - Build the small synthetic frames the builders take

Design principles:
  - Entries call the real builders; their frames hold every case a builder distinguishes, a point that misses the limit and an empty cell included

This module does NOT:
  - Read storage or saved runs
  - Reimplement a plot builder or compute a statistic of the overview
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

from src.analysis.evaluation.evaluation_plot import evaluation_plot_overview as plots

from .analysis_catalog_entries import CatalogPlot

_ERROR: Final = "95 % error [points]"
_LIMIT: Final = ("Limit 0.49", 0.49)


def _points(x: Any) -> pd.DataFrame:
    """Return six points of three groups over the given values, the best one named and the last one without a finite error."""
    errors = np.array([0.61, 0.44, 0.40, 0.33, 0.30, np.inf])
    groups = ["fno", "uno", "pi-uno", "uno", "pi-uno", "fno"]
    return pd.DataFrame({"x": x, "y": errors, "group": groups, "strong": errors <= _LIMIT[1], "name": [None, "U-NO", *[None] * 4]})


def _draw_error_against_time() -> object:
    panels = {"Seconds per case": _points([0.05, 0.1, 0.3, 0.2, 2.0, 1.0]), "Width": _points(pd.Categorical([16, 16, 24, 32, 32, 24]))}
    look: dict[str, Any] = {"limit": _LIMIT, "front": True, "group_limits": (("uno", 0.45), ("pi-uno", 0.42))}
    return plots.plot_relations(panels, y_label=_ERROR, title="Error against time and a searched setting", **look)


def _draw_short_against_full() -> object:
    points = _points([1.1, 0.8, 0.75, 0.62, 0.55, 0.5]).assign(strong=True, name=None)
    return plots.plot_relations({"Short training": points}, y_label="Full training", title="Short against full training", factor=(0.55, 1.05))


def _draw_value_groups() -> object:
    rows = [
        ("U-NO", (0.30, 0.33, 0.35), 0.327, 0.29, 0.36, "uno", True),
        ("PI-U-NO", (0.27, 0.31), 0.29, np.nan, np.nan, "pi-uno", True),
        ("Own solver", (0.52, 0.55), 0.535, 0.50, 0.57, "Own solver", False),
    ]
    frame = pd.DataFrame(rows, columns=["label", "values", "centre", "low", "high", "group", "strong"])
    return plots.plot_value_groups(frame, x_label=_ERROR, title="Values, mean and interval", reference=_LIMIT)


def _draw_means() -> object:
    rows = [
        {"x": days, "group": group, "centre": mean, "low": 0.9 * mean, "high": 1.1 * mean, "values": (0.95 * mean, 1.05 * mean), "strong": strong}
        for group, first, strong in (("uno", 0.6, True), ("Own solver", 0.7, False))
        for days, mean in ((4, first), (5, 0.8 * first), (6, 0.6 * first))
    ]
    return plots.plot_means(pd.DataFrame(rows), x_label="Days allowed", y_label=_ERROR, title="Means over a number", reference=_LIMIT)


def _draw_value_matrix() -> object:
    values = pd.DataFrame([[0.31, 0.35, np.inf], [0.36, 0.62, np.nan]], index=["PI-U-NO", "FNO"], columns=["PI-U-NO", "U-NO", "FNO"])
    labels = {"x_label": "Drying network", "y_label": "Airflow network", "title": "Pairs of networks", "note": "Grey: above the limit"}
    return plots.plot_value_matrix(values, values <= _LIMIT[1], **labels, best=("FNO", "PI-U-NO"))


def _draw_error_over_hours() -> object:
    hours = np.arange(1, 121)
    curves = {
        name: pd.DataFrame({"hour": hours, "value": scale * hours**0.5, "running": 12 - hours // 12, "strong": name == "U-NO"})
        for name, scale in (("U-NO", 0.035), ("PI-U-NO", 0.03))
    }
    return plots.plot_error_over_hours(curves, {"U-NO": "uno", "PI-U-NO": "pi-uno"}, y_label=_ERROR, title="Error over the hours", limit=_LIMIT)


_BUILDERS: Final = "src.analysis.evaluation.evaluation_plot.evaluation_plot_overview"
ENTRIES: Final[tuple[CatalogPlot, ...]] = (
    CatalogPlot("time-series_11", "Error over the hours with running cases", (f"{_BUILDERS}.plot_error_over_hours",), _draw_error_over_hours),
    CatalogPlot("line-relationship_08", "Means over a number with interval", (f"{_BUILDERS}.plot_means",), _draw_means),
    CatalogPlot("scatter-parity_14", "Error against time or a setting", (f"{_BUILDERS}.plot_relations",), _draw_error_against_time),
    CatalogPlot("scatter-parity_15", "Short against full training", (f"{_BUILDERS}.plot_relations",), _draw_short_against_full),
    CatalogPlot("scatter-parity_16", "Single values with mean and interval", (f"{_BUILDERS}.plot_value_groups",), _draw_value_groups),
    CatalogPlot("matrix_02", "Value matrix with the best pair", (f"{_BUILDERS}.plot_value_matrix",), _draw_value_matrix),
)
