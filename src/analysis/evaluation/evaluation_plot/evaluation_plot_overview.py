"""Plot how many networks compare: error against any quantity, rows and means of values, a matrix of pairs and the error over the hours.

Responsibilities:
  - Draw points of named groups in panels, one quantity against another, with a limit, the front of the best or a common factor
  - Draw rows of single values with their centre and interval against one reference, and means over a number
  - Draw a matrix of values as a heat map with its numbers and the best cell framed
  - Draw the error over the hours per network above the number of cases that still run

Design principles:
  - A builder takes plain frames, so one serves several questions; the caller names axes, title and what the values mean
  - What answers the question (``strong``) has the colour of its group, everything beside it is grey
  - An architecture keeps its colour and a physics-informed network has a diamond; a method has one colour in every picture
  - A reference line and a chosen point are named beside themselves, not in the legend, and axes have plain numbers
  - What has no finite value is not drawn, and the note counts it; ``NothingToDrawError`` says that nothing has one

This module does NOT:
  - Read files, choose networks, or compute errors, means or intervals
  - Own figure geometry, legend placement or the colours of architectures
"""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from src.analysis.evaluation.evaluation_plot import evaluation_plot_layout as layout
from src.analysis.evaluation.evaluation_plot import evaluation_plot_series as series
from src.analysis.presentation import analysis_visual_semantics as visual_semantics
from src.analysis.ui import analysis_ui_figure_layout as figure_layout
from src.analysis.ui import analysis_ui_plot_layout as shared_layout

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

type Reference = tuple[str, float]  # name and place of a reference line

_LOG_SPAN: Final = 10.0  # a positive range narrower than a decade reads better on a linear axis
_FAMILIES: Final = {spec.family: place for place, spec in enumerate(visual_semantics.ARCHITECTURES)}
_METHOD_COLORS: Final[Mapping[str, str]] = {"Networks": "#0072B2", "Own solver": "#5E3C99", "COMSOL": "black"}
_PALE: Final = "0.7"
_GUIDE: Final[Mapping[str, Any]] = {"color": "0.35", "linestyle": "--", "linewidth": 1.0, "gid": figure_layout.REFERENCE_GID}
_GRID: Final[Mapping[str, Any]] = {"linestyle": "--", "alpha": 0.3}
_BESIDE: Final = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))  # places of a name, right and up from its point
_BESIDE_PT: Final = 9.0
_LIMIT_STEP: Final = 0.02  # share of the panel's width between the markers of two limits
_DODGE: Final = 0.02  # share of the x span between the intervals of two groups
_LINE: Final = 50  # characters of a row name per line
_LONG_NAME: Final = 10  # characters from which on column names are turned
_ROW_IN: Final = 0.34  # height of one row of values
_CHARACTER_IN: Final = 0.075  # width a row name takes per character
_CELL_IN: Final = (0.95, 0.42)
_MATRIX_IN: Final = 5.0  # width that holds the title of a small matrix on one line


class NothingToDrawError(ValueError):
    """No value of a picture is finite."""


def _finite(rows: pd.DataFrame, *keys: str) -> pd.DataFrame:
    """Return the rows with a finite value in the last of the columns and any value in the others; raise if there is none."""
    kept = rows[np.isfinite(rows[keys[-1]].astype(float)) & rows[list(keys)].notna().all(axis=1)] if len(rows) else rows
    if kept.empty:
        message = "no point has a finite value."
        raise NothingToDrawError(message)
    return kept


def _style(group: str) -> tuple[str, str, str]:
    """Return label, colour and marker of a group: a model family by its architecture, a method, or any other name in the first run colour."""
    if group in _FAMILIES:
        return visual_semantics.architecture_label(group), visual_semantics.architecture_color(group), "D" if group.startswith("pi-") else "o"
    return group, _METHOD_COLORS.get(group, visual_semantics.RUN_COLORS[0]), "s"


def _in_order(groups: Iterable[str]) -> list[str]:
    """Return each group once: architectures in the order of the project, others by name."""
    return sorted(set(groups), key=lambda group: (_FAMILIES.get(group, 0), group))


def _set_title(figure: Figure, axes: np.ndarray, title: str, note: str | None, left_out: int = 0) -> None:
    """Write title and note, which also counts the values that are not drawn."""
    lines = (note, f"{left_out} not finite, not drawn" if left_out else None)
    figure_layout.set_figure_title(figure, axes, title, note="; ".join(filter(None, lines)) or None)


def _spans_decades(values: np.ndarray) -> bool:
    """Return whether all values are positive and cover at least a factor of ten."""
    return bool(values.size and values.min() > 0.0 and values.max() >= _LOG_SPAN * values.min())


def _plain_log_scale(axis: Axes, which: Literal["x", "y"]) -> None:
    """Put an axis on the shared log scale (``figure_layout.set_log_scale``) with plain numbers (0.2, 0.5, 1) in place of powers of ten."""
    figure_layout.set_log_scale(axis, which)
    data_axis = axis.xaxis if which == "x" else axis.yaxis
    labelled = data_axis.get_minor_formatter()
    data_axis.set_major_formatter(FuncFormatter(lambda value, _place: f"{value:g}"))
    data_axis.set_minor_formatter(FuncFormatter(lambda value, place: f"{value:g}" if labelled(value, place) else ""))
    axis.tick_params(axis=which, which="minor", labelsize=figure_layout.TICK_PT, pad=5.0)  # in line with the longer major ticks


def _place_x(axis: Axes, values: pd.Series) -> np.ndarray:
    """Return the x positions of the values and scale the axis: numbers by size, categories one place each."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        levels = list(map(str, values.cat.categories))
        axis.set_xticks(range(len(levels)), levels)
        axis.set_xlim(-0.6, len(levels) - 0.4)
        return values.cat.codes.to_numpy(dtype=float)
    positions = values.to_numpy(dtype=float)
    if _spans_decades(positions):
        _plain_log_scale(axis, "x")
    return positions


def _mark(axis: Axes, reference: Reference, *, upright: bool = False) -> None:
    """Draw a reference value as a thin line across the panel with its name outside the frame, right of it or, ``upright``, above it."""
    name, value = reference
    look = {"color": _GUIDE["color"], "fontsize": figure_layout.TICK_PT, "textcoords": "offset points", "annotation_clip": False}
    if upright:
        axis.axvline(value, **_GUIDE)
        axis.annotate(name, (value, 1.0), (0, 3), axis.get_xaxis_transform(), ha="center", va="bottom", **look)
    else:
        axis.axhline(value, **_GUIDE)
        axis.annotate(name, (1.0, value), (4, 0), axis.get_yaxis_transform(), ha="left", va="center", **look)


def _name_points(figure: Figure, axis: Axes, names: Sequence[tuple[str, float, float]]) -> None:
    """Write bold names beside their points, each at the first place that covers no point, line or other name and stays in the panel."""
    figure.draw_without_rendering()  # brings everything to its final place
    taken: list[Any] = []
    drawn = [axis.transData.transform(np.asarray(points.get_offsets())) for points in axis.collections if isinstance(points, PathCollection)]
    drawn += [np.asarray(line.get_transform().transform_path(line.get_path()).interpolated(60).vertices) for line in axis.lines]
    for name, x, y in names:
        text = axis.annotate(name, (x, y), (0, 0), textcoords="offset points", fontsize=figure_layout.TICK_PT, fontweight="bold", zorder=5)
        for right, up in (*_BESIDE, _BESIDE[0]):  # the first place where none is free
            text.set_position((_BESIDE_PT * right, _BESIDE_PT * up))
            text.set(ha=("center", "left", "right")[right], va=("center", "bottom", "top")[up])
            box = text.get_window_extent().padded(2.0)
            inside = axis.bbox.count_contains(box.corners()) == len(box.corners())
            if inside and not any(map(box.count_contains, drawn)) and not any(map(box.overlaps, taken)):
                break
        taken.append(text.get_window_extent())


def plot_relations(
    panels: Mapping[str, pd.DataFrame],
    *,
    y_label: str,
    title: str,
    note: str | None = None,
    limit: Reference | None = None,
    front: bool = False,
    factor: tuple[float, float] | None = None,
    group_limits: Sequence[Reference] = (),
) -> Figure:
    """
    Plot one quantity against another for every point of named groups, one panel per x quantity, with a legend where several groups need it.

    ``panels`` holds frames by x label with the columns ``x`` (a categorical one takes one place per category), ``y``, ``group`` (a model
    family such as ``pi-uno``, a method or any other name), ``strong`` and ``name``: a point with a name is ringed and has it beside it,
    one with an empty name is ringed alone. ``limit`` is a y to hold, ``front`` joins the points no other point beats in both quantities,
    and ``factor`` draws y = factor · x with the band of its spread, a factor too, and y = x. ``group_limits`` are limits of single groups,
    which stand side by side as the markers of their groups right of the frame.
    """
    finite = {name: _finite(frame, "x", "y") for name, frame in panels.items() if np.isfinite(frame["y"][frame["x"].notna()].astype(float)).any()}
    errors = _finite(pd.concat([pd.DataFrame({"y": []}), *finite.values()]), "y")["y"].to_numpy(dtype=float)
    columns = min(len(finite), min((4, 3), key=lambda count: -len(finite) % count))  # with the fewest empty places
    size = (6.4, 4.0) if len(finite) == 1 else (3.1, 2.8)
    figure, axes = figure_layout.panel_figure(-(-len(finite) // columns), columns, panel_in=size, sharey="all")
    handles: dict[str, Any] = {}
    named: list[tuple[Axes, list[tuple[str, float, float]]]] = []
    for place, (axis, (name, frame)) in enumerate(zip(axes.flat, finite.items(), strict=False), start=1):
        x, y, strong = _place_x(axis, frame["x"]), frame["y"].to_numpy(dtype=float), frame["strong"].to_numpy(dtype=bool)
        axis.scatter(x[~strong], y[~strong], s=14, color=_PALE, linewidth=0, zorder=2)
        for group in _in_order(frame["group"][strong]):
            label, color, marker = _style(group)
            chosen = strong & (frame["group"] == group).to_numpy()
            axis.scatter(x[chosen], y[chosen], s=34, color=color, marker=marker, zorder=3)
            if frame["name"][chosen].isna().any():
                handles[label] = Line2D([], [], linestyle="none", marker=marker, color=color, markersize=6)
        ringed = frame["name"].notna().to_numpy()
        axis.scatter(x[ringed], y[ringed], s=130, facecolor="none", edgecolor="black", linewidth=1.2, zorder=4)
        named.append((axis, [point for point in zip(frame["name"][ringed], x[ringed], y[ringed], strict=True) if point[0]]))
        if front:
            order = np.lexsort((y, x))
            best = [row for before, row in enumerate(order) if y[row] < y[order[:before]].min(initial=np.inf)]
            axis.step(x[best], y[best], where="post", color="0.6", linewidth=0.9, zorder=1)
        if factor is not None:
            ends = np.array([x.min(), x.max()])
            axis.fill_between(ends, factor[0] / factor[1] * ends, factor[0] * factor[1] * ends, color="0.9", linewidth=0, zorder=0)
            axis.plot(ends, factor[0] * ends, color="black", linewidth=1.5, zorder=1)
            axis.plot(ends, ends, **_GUIDE)
            errors = np.concatenate([x, y])  # both axes have one scale, on which the lines are straight
            if _spans_decades(errors):
                _plain_log_scale(axis, "x")
        for beside, (group, value) in enumerate(group_limits, start=1):
            _label, color, marker = _style(group)
            look = {"color": color, "marker": marker, "markersize": 5, "clip_on": False, "transform": axis.get_yaxis_transform()}
            axis.plot([1.0 + _LIMIT_STEP * beside], [value], **look)
        if limit is not None:
            _mark(axis, limit if place % columns == 0 or place == len(finite) else ("", limit[1]))
        if _spans_decades(errors):
            _plain_log_scale(axis, "y")
        axis.set_xlabel(name)
        axis.grid(visible=True, **_GRID)
    for axis in axes.flat[len(finite) :]:
        axis.set_visible(False)
    figure_layout.label_rows_once(axes, y_label)
    if len(handles) > 1:
        figure_layout.add_legend(figure, axes, list(handles.values()), list(handles), outside=True)
    _set_title(figure, axes, title, note, max(len(frame) - len(finite.get(name, ())) for name, frame in panels.items()))
    for axis, names in named:
        _name_points(figure, axis, names)
    return figure


def plot_value_groups(rows: pd.DataFrame, *, x_label: str, title: str, reference: Reference, note: str | None = None) -> Figure:
    """
    Plot rows of single values with their centre and interval against one reference value.

    The frame holds one row per line of the panel, from the top: ``label``, ``values`` (the single values), ``centre``, ``low``, ``high``
    (missing without an interval), ``group``, whose colour the row takes, and ``strong``.
    """
    kept = _finite(rows, "centre")
    labels = [textwrap.fill(label, _LINE) for label in kept["label"]]
    size = (4.8 + _CHARACTER_IN * max(len(line) for label in labels for line in label.split("\n")), 1.0 + _ROW_IN * len(kept))
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=size)
    axis = axes[0, 0]
    for place, row in enumerate(kept.to_dict("records")):
        _label, color, marker = _style(row["group"])
        color = color if row["strong"] else _PALE
        axis.plot([row["low"], row["high"]], [place, place], color=color, alpha=0.4, linewidth=2.5, zorder=2)
        axis.scatter(row["values"], [place] * len(row["values"]), s=14, color=color, alpha=0.6, linewidth=0, zorder=3)
        axis.scatter([row["centre"]], [place], s=46, marker=marker, color=color, zorder=4)
    _mark(axis, reference, upright=True)
    axis.set_yticks(range(len(kept)), labels)
    axis.set_ylim(len(kept) - 0.4, -0.6)
    axis.set_xlabel(x_label)
    axis.grid(visible=True, axis="x", **_GRID)
    _set_title(figure, axes, title, note, len(rows) - len(kept))
    return figure


def plot_means(rows: pd.DataFrame, *, x_label: str, y_label: str, title: str, reference: Reference, note: str | None = None) -> Figure:
    """
    Plot means over a number, one line per group, against one reference value.

    A row is one mean: ``x``, ``group``, ``centre``, ``low`` and ``high`` (missing without an interval), ``values`` (its single values,
    drawn small and pale) and ``strong``.
    """
    kept = _finite(rows, "x", "centre")
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=(6.4, 3.8))
    axis, levels = axes[0, 0], sorted(set(kept["x"]))
    groups, handles = _in_order(kept["group"]), {}
    beside = _DODGE * (levels[-1] - levels[0]) if kept["low"].notna().any() else 0.0
    for place, group in enumerate(groups):
        own = kept[kept["group"] == group].sort_values("x")
        label, color, marker = _style(group)
        color = color if own["strong"].all() else _PALE
        x = own["x"].to_numpy(dtype=float) + beside * (place - (len(groups) - 1) / 2.0)
        for position, values in zip(x, own["values"], strict=True):
            axis.scatter([position] * len(values), values, s=14, color=color, alpha=0.4, linewidth=0, zorder=2)
        axis.vlines(x, own["low"].astype(float), own["high"].astype(float), color=color, linewidth=2.0, zorder=3)
        (handles[label],) = axis.plot(x, own["centre"].astype(float), color=color, marker=marker, markersize=6, linewidth=1.6, zorder=4)
    if min(levels) > 0 and levels[-1] >= 4 * levels[0]:  # numbers that double
        axis.set_xscale("log", base=2)
    axis.set_xticks(levels, [f"{level:g}" for level in levels])
    axis.set_xticks([], minor=True)
    _mark(axis, reference)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.grid(visible=True, **_GRID)
    if len(handles) > 1:
        figure_layout.add_legend(figure, axes, list(handles.values()), list(handles), outside=True)
    _set_title(figure, axes, title, note, len(rows) - len(kept))
    return figure


def plot_value_matrix(
    values: pd.DataFrame, strong: pd.DataFrame, *, x_label: str, y_label: str, title: str, note: str, best: tuple[Any, Any] | None = None
) -> Figure:
    """
    Plot a matrix as a heat map with the number in every cell: a ``strong`` cell the darker the smaller its value, any other grey.

    ``best`` names row and column of the cell to frame. A cell without a value has a dash.
    """
    numbers = values.to_numpy(dtype=float)
    chosen = np.isfinite(numbers) & strong.to_numpy(dtype=bool)
    colors = np.where(np.isnan(numbers)[..., None], 1.0, (0.93, 0.93, 0.93, 1.0))
    if chosen.any():
        placed = np.log(numbers[chosen]) if _spans_decades(numbers[chosen]) else numbers[chosen]
        colors[chosen] = colormaps["Blues"](0.1 + 0.45 * (placed.max() - placed) / (np.ptp(placed) or 1.0))  # light enough for black numbers
    down, across = ([f"{level:g}" if pd.api.types.is_number(level) else str(level) for level in levels] for levels in values.axes)
    size = (max(_MATRIX_IN, 0.4 + _CHARACTER_IN * max(map(len, down)) + _CELL_IN[0] * len(across)), 1.3 + _CELL_IN[1] * len(down))
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=size)
    axis = axes[0, 0]
    axis.imshow(colors, aspect="auto")
    for (row, column), value in np.ndenumerate(numbers):
        text = shared_layout.significant(value) if np.isfinite(value) else "\N{EN DASH}" if np.isnan(value) else "\N{INFINITY}"
        axis.text(column, row, text, ha="center", va="center", color="black" if chosen[row, column] else "0.5", fontsize=figure_layout.TICK_PT)
    if best is not None:
        row, column = list(values.index).index(best[0]), list(values.columns).index(best[1])
        axis.add_patch(Rectangle((column - 0.5, row - 0.5), 1.0, 1.0, fill=False, edgecolor="#D55E00", linewidth=2.5, clip_on=False, zorder=4))
    turned: Mapping[str, Any] = {"rotation": 30, "ha": "right", "rotation_mode": "anchor"} if max(map(len, across)) > _LONG_NAME else {}
    axis.set_xticks(range(len(across)), across, **turned)
    axis.set_yticks(range(len(down)), down)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    _set_title(figure, axes, title, note)
    return figure


def plot_error_over_hours(
    curves: Mapping[str, pd.DataFrame], families: Mapping[str, str], *, y_label: str, title: str, limit: Reference | None, note: str | None = None
) -> Figure:
    """
    Plot one value of the error over the hours per network above the number of cases still running.

    ``curves`` holds per network a frame with ``hour``, ``value``, ``running`` and ``strong`` (a thick line), ``families`` its model family.
    """
    _finite(pd.concat(curves.values()), "value")
    runs = [series.SeriesEntity(name, kind.removeprefix("pi-"), kind.startswith("pi-"), "id", (), run_key=name) for name, kind in families.items()]
    styles = series.resolve_styles(runs, by_run=True)
    figure, axes = figure_layout.panel_figure(2, 1, panel_in=(7.2, 1.0), height_ratios=(3.6, 1.1), sharex=True)
    upper, lower = axes[:, 0]
    handles: list[Any] = []
    for name, frame in curves.items():
        look = {"linewidth": 2.4, "zorder": 3} if frame["strong"].any() else {"linewidth": 1.3, "zorder": 2}
        handles += upper.plot(frame["hour"], frame["value"], color=styles[name].color, **look)
    for frame in {tuple(frame["running"]): frame for frame in curves.values()}.values():  # networks scored on the same cases share a line
        lower.step(frame["hour"], frame["running"], where="mid", color="0.5", linewidth=1.0)
    if limit is not None:
        _mark(upper, limit)
    for axis, label in ((upper, y_label), (lower, "Cases")):
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0.0)
        axis.grid(visible=True, **_GRID)
    lower.set_xlabel("Hour")
    figure_layout.add_legend(figure, axes, handles, list(curves))
    _set_title(figure, axes, title, layout.series_note(styles, note))
    return figure
