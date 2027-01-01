"""Plot how a load is heated: what a method knows, plans and gets at one hour, and all methods beside each other.

Responsibilities:
  - Hold one load as its files describe it, with its target and COMSOL's results
  - Draw one hour of one method: the air, the wet end and the maps of the bed with COMSOL's, on request the outside humidity and the
    drafts of the last decision
  - Draw the heating of all methods of a load under a table of their checked results

Design principles:
  - The picture of an hour shows as known only what lies at or before it; later weather and heating are those the last decision
    assumed and chose, or absent for a method without decisions
  - Every number of the status line belongs to the state the maps show, the last one at or before the hour, and to the whole bed
  - Size, limits and scales come from the load and the chosen content, never from the drawn hour, so nothing jumps in a GIF
  - The shown method, or the network in the comparison, is strong; everything beside it is grey, thin or pale

This module does NOT:
  - Read files, compute wet ends or mould shares, or decide which plan is admissible
  - Build controls or write exports
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import product
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
from matplotlib.ticker import MultipleLocator

from src.analysis.presentation import analysis_display_labels as display_labels
from src.analysis.presentation import analysis_field_labels as field_labels
from src.analysis.presentation import analysis_field_maps as field_maps
from src.analysis.presentation import analysis_visual_semantics as visual_semantics
from src.analysis.ui import analysis_ui_figure_layout as figure_layout
from src.analysis.ui import analysis_ui_plot_layout as layout

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

METHODS: Final = {"network": "Network", "fixed": "Fixed rule", "solver": "Own solver", "constant_10K": "Constant 10 K"}
MAPS: Final = {"moisture": "Grain moisture", "T": "Temperature", "mould": "Time to mould used"}
EXTRAS: Final = {"humidity": "Outside humidity", "best_drafts": "Best drafts", "drafts": "End and energy of the drafts"}
_MAP_UNITS: Final = {"moisture": "% w.b.", "T": "°C", "mould": "%"}
_METHOD_COLORS: Final = {"fixed": "#7A7A00", "solver": "#5E3C99", "constant_10K": "#8C564B"}  # the network has its architecture's colour
# Line width and opacity of the methods beside each other.
_WEIGHTS: Final = {"network": (2.6, 1.0), "fixed": (1.7, 1.0), "solver": (1.0, 0.5), "constant_10K": (1.0, 0.5)}
_STRONG: Final = 2.2
_DEADLINE_COLOR: Final = "#9E0142"
_OUTSIDE_COLOR: Final = "0.55"
_NOT_ADMISSIBLE_COLOR: Final = "0.72"
_ASSUMED: Final = (0, (3, 1.5))  # dashes of everything a decision assumed or planned
_KEY: Final = "\N{BOX DRAWINGS HEAVY HORIZONTAL}" * 2  # the line of a method in its row of the table

_LINES_LEFT_IN: Final = 0.85
_LINES_WIDTH_IN: Final = 5.6
_LINE_GAP_IN: Final = 0.42  # between two line panels: the legend row of the lower one
_PANELS_IN: Final = {"air": 1.4, "humidity": 0.7, "wet_end": 1.4, "drafts": 1.4}  # least heights of the line panels, top to bottom
_MAPS_IN: Final = {1: 4.0, 2: 5.8, 3: 7.4}  # least height of one, two and three rows of maps
_STATUS_FROM_TOP_IN: Final = 0.37
_COMPARISON_PANEL_IN: Final = (11.0, 2.5)
_TABLE_SHARE: Final = 0.62  # height of the comparison's table row relative to a panel
_NO_END_H: Final = 9.0  # the strip right of the week that holds the drafts without a predicted end
_AFTER_H: Final = 4.0  # room of the time axis after the last end
_DAY_H: Final = 24.0
_MARGIN: Final = 0.06  # room of a value axis beyond its values


@dataclass(frozen=True, slots=True, eq=False)
class HeatingLoad:
    """
    One load of a plan file: its entry ``record`` and the ``arrays`` of its course file under their names there, temperatures in K.

    ``target`` is in points of wet-basis moisture, ``reserve`` the share of the time left that a plan of each method keeps, ``family`` the
    network's model family and ``judged`` COMSOL's result per method, ``None`` before the verdict.
    """

    record: Mapping[str, Any]
    arrays: Mapping[str, np.ndarray]
    target: float
    reserve: Mapping[str, float]
    family: str
    judged: Mapping[str, Any] | None

    @property
    def methods(self) -> list[str]:
        """Return the methods the files hold, in the order of ``METHODS``."""
        return [method for method in METHODS if method in self.record["methods"]]

    def of(self, method: str) -> dict[str, np.ndarray]:
        """Return the arrays of one method by their name without the method."""
        return {name.removeprefix(f"{method}__"): values for name, values in self.arrays.items() if name.startswith(f"{method}__")}

    def decided(self, method: str, hour: float) -> int | None:
        """Return the position of the last decision of a method at or before ``hour``, ``None`` for a method that decides nothing."""
        decisions = self.record["methods"][method].get("decisions")
        return None if decisions is None else _last([decision["hour"] for decision in decisions], hour)

    def label(self, method: str) -> str:
        """Return the display name of a method, the network with its architecture."""
        return f"{METHODS[method]} ({visual_semantics.architecture_label(self.family)})" if method == "network" else METHODS[method]

    def color(self, method: str) -> str:
        """Return the fixed colour of a method, the network's being that of its architecture."""
        return visual_semantics.architecture_color(self.family) if method == "network" else _METHOD_COLORS[method]


def load_name(record: Mapping[str, Any]) -> str:
    """Return the material and the case number of an entry of a plan file."""
    return f"{display_labels.material_display_label(record['material'])} · {display_labels.case_display_label(record['source']['case_id'])}"


def _last(times: Sequence[float] | np.ndarray, hour: float) -> int:
    """Return the position of the last of ``times`` at or before ``hour``."""
    return int(np.searchsorted(times, hour, side="right")) - 1


def _shown(name: str, values: np.ndarray) -> np.ndarray:
    """Return temperatures ``T`` in °C, shares ``mould`` and ``humidity`` in percent, and anything else as it is."""
    return field_labels.display_values(values, "K", field="T") if name == "T" else 100.0 * values if name in {"mould", "humidity"} else values


def _panels(load: HeatingLoad, method: str, extras: Sequence[str]) -> list[str]:
    """Return the line panels of the picture of an hour, top to bottom."""
    chosen = {"air", "wet_end", *extras} - ({"drafts"} if load.decided(method, 0.0) is None else set())
    return [name for name in _PANELS_IN if name in chosen]


def hour_geometry(load: HeatingLoad, method: str, maps: Sequence[str], extras: Sequence[str], *, compared: bool) -> layout.MapGeometry:
    """
    Return the size of the picture of an hour: the line panels at the left and, as tall as all of them, the maps at the right.

    Several maps are the rows of a grid, with COMSOL's column where ``compared``; one map alone has COMSOL's below it, so both get large.
    """
    columns = 2 if compared and len(maps) > 1 else 1
    rows = len(maps) * (2 if compared else 1) // columns
    lines = [_PANELS_IN[name] for name in _panels(load, method, extras)]
    height = max(sum(lines) + (len(lines) - 1) * _LINE_GAP_IN, _MAPS_IN[rows])
    map_height = (height - (rows - 1) * layout.GAP_V_IN) / rows
    x, y = (float(np.ptp(load.arrays[name])) for name in ("x", "y"))
    geometry = layout.plan_geometry(rows, columns, (x, y), row_labels=False, width_cap=None)
    return replace(geometry, map_width=map_height * x / y, map_height=map_height, left=_LINES_LEFT_IN + _LINES_WIDTH_IN + geometry.left)


def _map_scale(load: HeatingLoad, name: str, courses: Sequence[Mapping[str, np.ndarray]]) -> field_maps.FieldMapDefinition:
    """
    Return the colour scale of one map over all hours and methods of the load, with arrows for what ``courses`` hold beyond it at any hour.

    Moisture and temperature cover the 5th to the 95th percentile. The used time to mould runs from 0 to its largest value, that of the
    ``courses`` included, at most 100 %: only a used-up cell lies beyond it.
    """
    groups = [load.arrays[f"{method}__{name}"] for method in load.methods], [course[name] for course in courses]
    pooled, drawn = (np.concatenate([_shown(name, values).ravel() for values in group]) for group in groups)
    pooled, drawn = pooled[np.isfinite(pooled)], drawn[np.isfinite(drawn)]
    if name == "mould":  # a range from 0 to at least 1 always has round bands
        boundaries = cast("np.ndarray", field_maps.rounded_boundaries(0.0, min(max(float(pooled.max()), float(drawn.max()), 1.0), 100.0)))
    else:
        boundaries = field_maps.state_boundaries(float(np.percentile(pooled, 5.0)), float(np.percentile(pooled, 95.0)))
    scale = field_maps.build_field_map(
        np.append(drawn, boundaries[[0, -1]]),  # the ends keep a uniform map from being a constant scale
        semantic=field_maps.FieldMapSemantic.LINEAR_SEQUENTIAL,
        field="w_gr" if name == "moisture" else name,
        unit=_MAP_UNITS[name],
        locked_boundaries=boundaries,
        colormap_name="YlOrRd" if name == "mould" else None,
    )
    return replace(scale, colormap=scale.colormap.with_extremes(over="black")) if name == "mould" else scale


def _limits(*values: np.ndarray) -> tuple[float, float]:
    """Return the ends of a value axis that holds all finite ``values`` with some room."""
    pooled = np.concatenate([np.ravel(item) for item in values])
    pooled = pooled[np.isfinite(pooled)]
    low, high = float(pooled.min()), float(pooled.max())
    room = _MARGIN * max(high - low, 1.0)
    return low - room, high + room


def _style_time(panels: Sequence[Axes], load: HeatingLoad, *, week: bool) -> None:
    """Give stacked panels one time axis with the deadline: up to the last end of any method, or the ``week`` and the strip without an end."""
    ends = [load.record["deadline_h"], *(float(load.arrays[f"{method}__times"][-1]) for method in load.methods)]
    for axis in panels:
        axis.axvline(load.record["deadline_h"], color=_DEADLINE_COLOR, linewidth=1.2, label="Deadline" if axis is panels[-1] else None)
        axis.set_xlim(0.0, float(load.arrays["hours"][-1]) + _NO_END_H if week else max(ends) + _AFTER_H)
        axis.xaxis.set_major_locator(MultipleLocator(_DAY_H))
        axis.grid(visible=True, which="major", alpha=0.25)
        axis.tick_params(labelbottom=axis is panels[-1])
        if labels := axis.get_legend_handles_labels()[1]:  # one row above the panel, where it covers no data and keeps its place at every hour
            axis.legend(
                loc="lower left",
                bbox_to_anchor=(0.0, 1.0),
                ncols=len(labels),
                frameon=False,
                borderaxespad=0.1,
                borderpad=0.1,
                fontsize=figure_layout.TICK_PT,
                handlelength=1.7,
                handletextpad=0.5,
                columnspacing=1.2,
            )
    panels[-1].set_xlabel("Time [h]")


def _draw_outside(axis: Axes, load: HeatingLoad, method: str, hour: float, field: str) -> None:
    """Draw the temperature or humidity of the outside air up to ``hour`` and from then on as the last decision assumed it."""
    hours, row = load.arrays["hours"], load.decided(method, hour)
    known = hours <= hour
    look: dict[str, Any] = {"color": _OUTSIDE_COLOR, "linewidth": 1.2}
    label = "Outside air" if field == "T" else None  # the humidity names itself on its axis
    axis.plot(hours[known], _shown(field, load.arrays[f"outside_{field}"][known]), **look, gid="outside", label=label)
    if row is not None:
        ahead = hours >= hours[known][-1]
        axis.plot(hours[ahead], _shown(field, load.arrays[f"{method}__forecast_{field}"][row][ahead]), **look, linestyle=_ASSUMED, gid="assumed")


def _draw_air(axis: Axes, load: HeatingLoad, method: str, hour: float, *, best_drafts: bool) -> None:
    """Draw the inlet air up to ``hour`` over the outside air and then, up to its end, the last decision's plan, on request with its best drafts."""
    run, color, hours, row = load.of(method), load.color(method), load.arrays["hours"], load.decided(method, hour)
    known, seen = hours <= hour, [load.arrays["outside_T"], *(load.arrays[f"{name}__inlet_T"] for name in load.methods)]
    _draw_outside(axis, load, method, hour, "T")
    axis.plot(hours[known], _shown("T", run["inlet_T"][known]), color=color, linewidth=_STRONG, zorder=4, label="Inlet air", gid="driven")
    if row is not None:
        decision = load.record["methods"][method]["decisions"][row]
        ahead = (hours >= hours[known][-1]) & (hours <= max(decision["end_h"], hour))
        look: dict[str, Any] = {"linewidth": 1.6, "linestyle": _ASSUMED, "zorder": 3, "label": f"Plan of hour {decision['hour']:g}"}
        axis.plot(hours[ahead], _shown("T", run["chosen_inlet_T"][row][ahead]), color=color, **look, gid="planned")
        seen += [run["forecast_T"], run["chosen_inlet_T"]]
        if best_drafts:
            drafts = axis.plot(hours[ahead], _shown("T", run["draft_inlet_T"][row][:, ahead].T), color=color, linewidth=0.7, alpha=0.4, gid="draft")
            drafts[0].set_label("Best drafts")
            seen.append(run["draft_inlet_T"])
    axis.set_ylim(_limits(*(_shown("T", values) for values in seen)))
    axis.set_ylabel("Air temperature [°C]")


def _draw_wet_end(axis: Axes, load: HeatingLoad, method: str, hour: float, comsol: Mapping[str, np.ndarray] | None) -> None:
    """Draw the moisture of the wet end up to the last state at ``hour`` with COMSOL's, and from there on the prediction of the last decision."""
    run, color, hours, row = load.of(method), load.color(method), load.arrays["hours"], load.decided(method, hour)
    seen = [np.asarray([load.target]), *(load.arrays[f"{name}__wet_end"] for name in load.methods)]
    until = slice(_last(run["times"], hour) + 1)
    axis.plot(run["times"][until], run["wet_end"][until], color=color, linewidth=_STRONG, label=load.label(method), gid="wet_end")
    if row is not None:
        ahead = hours >= run["times"][until][-1]
        axis.plot(hours[ahead], run["chosen_wet_end"][row][ahead], color=color, linewidth=1.6, linestyle=_ASSUMED, gid="predicted")
        seen.append(run["chosen_wet_end"])
    if comsol is not None:
        until = slice(_last(comsol["times"], hour) + 1)
        axis.plot(comsol["times"][until], comsol["wet_end"][until], color="black", linewidth=1.1, zorder=3, label="COMSOL", gid="comsol")
        seen.append(comsol["wet_end"])
    axis.axhline(load.target, color="0.3", linewidth=1.0, linestyle=":", label="Target")
    axis.set_ylim(_limits(*seen))
    axis.set_ylabel("Wet end [% w.b.]")


def _draw_drafts(axis: Axes, load: HeatingLoad, method: str, hour: float) -> None:
    """Draw the predicted end and energy of the drafts the last decision followed to the end, its choice and the latest end a draft may have."""
    run, color, row = load.of(method), load.color(method), cast("int", load.decided(method, hour))
    decisions, week = load.record["methods"][method]["decisions"], float(load.arrays["hours"][-1])
    decision, no_end = decisions[row], week + _NO_END_H / 2.0
    energy, admissible = run["draft_energy"][row], run["draft_admissible"][row]
    ends = np.where(run["draft_end"][row] <= week, run["draft_end"][row], no_end)
    for label, group, shade, size in (("not admissible", ~admissible, _NOT_ADMISSIBLE_COLOR, 12), ("admissible", admissible, color, 16)):
        drawn = group & np.isfinite(energy)  # a draft that was left early has no energy
        points = axis.scatter(ends[drawn], energy[drawn], color=shade, s=size, alpha=0.7, linewidths=0, label=label, gid=label)
        points.set_rasterized(True)  # a thousand points stay small in a PDF
    star: dict[str, Any] = {"color": color, "markeredgecolor": "black", "markersize": 14, "zorder": 4, "gid": "chosen"}
    chosen = "kept plan" if decision["kept"] else "new plan" if admissible.any() else "full heating"
    axis.plot([min(decision["end_h"], no_end)], [decision["energy_kwh"]], "*", **star, label=chosen)
    latest = load.record["deadline_h"] - load.reserve[method] * max(load.record["deadline_h"] - decision["hour"], 0.0)
    axis.axvline(latest, color=_DEADLINE_COLOR, linewidth=1.2, linestyle=_ASSUMED, label="latest end", gid="latest")
    axis.axvspan(week, week + _NO_END_H, color="0.94", zorder=0)
    axis.text(1.01, 0.5, "no end", transform=axis.transAxes, rotation=90, va="center", fontsize=figure_layout.TICK_PT, color="0.35")
    axis.set_ylim(_limits(run["draft_energy"], np.asarray([item["energy_kwh"] for item in decisions])))
    axis.set_ylabel("Total energy [kWh]")


def _broken(load: HeatingLoad, end_h: float, share: float) -> list[str]:
    """Return which limits a run breaks that ends at ``end_h`` and uses up ``share`` of the time to mould."""
    return [text for text, holds in (("deadline missed", end_h > load.record["deadline_h"]), ("mould possible", share >= 1.0)) if holds]


def _percent(share: float) -> str:
    """Return a used share in full percent, rounded down so that only a broken limit reads 100; that of a diverged course is infinite."""
    return f"{math.floor(100.0 * share + 1e-6)}" if math.isfinite(share) else "\N{INFINITY}"


def _status(load: HeatingLoad, method: str, hour: float) -> str:
    """Return the line on energy, wet end and limits of the state the maps show; the end of the method counts once the deadline is over."""
    run, constant, own = load.of(method), load.of("constant_10K"), load.record["methods"][method]
    index = _last(run["times"], hour)
    wet_end, share = float(run["wet_end"][index]), float(run["mould_max"][index])
    energy = f"{layout.significant(run['energy'][index])} kWh"
    if method != "constant_10K":
        energy += f", constant plan {layout.significant(np.interp(run['times'][index], constant['times'], constant['energy']))}"
    if not math.isfinite(wet_end):
        return f"{energy} · the calculation diverged"
    # The course of the network is its own prediction, that of any other method the check by the solver.
    end_h = own["predicted" if method == "network" else "solver"]["time_h"] if hour >= load.record["deadline_h"] else 0.0
    broken = _broken(load, end_h, share)
    limits = ", ".join(broken) or ("limits kept" if wet_end <= load.target else "limits kept so far")
    return f"{energy} · wet end {wet_end:.1f} %, target {load.target:.1f} · {limits} ({'' if share >= 1.0 else 'mould '}{_percent(share)} %)"


def plot_hour(
    load: HeatingLoad,
    method: str,
    hour: float,
    *,
    comsol: Mapping[str, np.ndarray] | None = None,
    maps: Sequence[str] = ("moisture",),
    extras: Sequence[str] = (),
    figure: Figure | None = None,
) -> Figure:
    """
    Draw what ``method`` knows, plans and gets on ``load`` at ``hour``.

    The panels at the left share one time axis: outside and inlet air, and the wet end of the bed. The maps at the right show the last
    state at or before the hour, with COMSOL's recalculation ``comsol`` of the same moment.

    Parameters
    ----------
    load : HeatingLoad
        The load with all its methods.
    method : str
        A method of ``load.methods``.
    hour : float
        Hour after the start of drying.
    comsol : Mapping[str, numpy.ndarray], optional
        COMSOL's course of the plan the method drove: ``times``, ``wet_end`` and the maps as in the course file.
    maps : Sequence[str], default ("moisture",)
        Names of ``MAPS`` to draw, at least one.
    extras : Sequence[str], default ()
        Names of ``EXTRAS`` to draw as well; a method without decisions has no drafts.
    figure : Figure, optional
        Figure of the same ``hour_geometry`` to clear and reuse.

    Returns
    -------
    Figure
        The picture, whose size, axis limits and colour scales are the same at every hour.

    """
    x, y = load.arrays["x"], load.arrays["y"]
    geometry = hour_geometry(load, method, maps, extras, compared=comsol is not None)
    figure, map_axes, slots = layout.map_grid(geometry, extent=(float(x[0]), float(x[-1]), float(y[0]), float(y[-1])), figure=figure)
    names, height, bottom = _panels(load, method, extras), geometry.grid_height, layout.MARGIN_BOTTOM_IN
    grid = figure.add_gridspec(
        len(names),
        1,
        left=_LINES_LEFT_IN / geometry.figure_width,
        right=(_LINES_LEFT_IN + _LINES_WIDTH_IN) / geometry.figure_width,
        bottom=bottom / geometry.figure_height,
        top=(bottom + height) / geometry.figure_height,
        height_ratios=[_PANELS_IN[name] for name in names],
        hspace=_LINE_GAP_IN * len(names) / (height - (len(names) - 1) * _LINE_GAP_IN),
    )
    panels = {name: figure.add_subplot(grid[row, 0]) for row, name in enumerate(names)}
    figure_layout.apply_text_sizes(panels.values())
    _draw_air(panels["air"], load, method, hour, best_drafts="best_drafts" in extras)
    _draw_wet_end(panels["wet_end"], load, method, hour, comsol)
    if "humidity" in panels:
        _draw_outside(panels["humidity"], load, method, hour, "humidity")
        panels["humidity"].set(ylim=(0.0, 104.0), yticks=(0.0, 50.0, 100.0), ylabel="Outside\nRH [%]")
    if "drafts" in panels:
        _draw_drafts(panels["drafts"], load, method, hour)
    _style_time(list(panels.values()), load, week="drafts" in panels)
    for axis in panels.values():
        axis.axvline(hour, color="0.15", linewidth=0.9)
    figure.align_ylabels(list(panels.values()))

    run = load.of(method)
    moment = run["times"][_last(run["times"], hour)]
    courses = [(load.label(method), run), *([] if comsol is None else [("COMSOL", comsol)])]
    scales = {name: _map_scale(load, name, [course for _title, course in courses]) for name in maps}
    for axis, slot, (name, (title, course)) in zip(map_axes.flat, slots.flat, product(maps, courses), strict=True):
        index = _last(course["times"], moment)
        look: dict[str, Any] = {"cmap": scales[name].colormap, "norm": scales[name].normalizer, "gid": name}
        image = axis.pcolormesh(x, y, _shown(name, course[name][index]), shading="nearest", **look)
        layout.add_field_map_colorbar(figure, image, slot, scales[name], label=f"{MAPS[name]} [{_MAP_UNITS[name]}]")
        if name == maps[0]:
            figure_layout.set_panel_title(axis, f"{title} at {course['times'][index]:.4g} h", fontweight="bold")
    title = f"{load_name(load.record)} · deadline {load.record['deadline_h']:g} h · {load.label(method)} · t = {hour:.0f} h"
    layout.set_map_title(figure, title)
    from_top = 1.0 - _STATUS_FROM_TOP_IN / geometry.figure_height
    figure.text(0.5, from_top, _status(load, method, hour), ha="center", va="top", fontsize=figure_layout.NOTE_PT, color="0.2")
    return figure


def _result_cells(load: HeatingLoad, method: str) -> list[str]:
    """Return the table cells of the checked result of one method."""
    result = load.record["methods"][method]["solver"] if load.judged is None else load.judged[method]
    end = f"{result['time_h']:.1f}" if math.isfinite(result["time_h"]) else f"not within {load.arrays['hours'][-1]:g}"
    limits = ", ".join(_broken(load, result["time_h"], result["mould_share"])) or "kept"
    return [end, f"{result['energy_kwh']:.1f}", _percent(result["mould_share"]), limits]


def plot_methods(load: HeatingLoad, methods: Sequence[str] = tuple(METHODS)) -> Figure:
    """Draw how much ``methods`` heat the inlet air of ``load`` and how its wet end dries, under a table of every method's checked result."""
    figure, axes = figure_layout.panel_figure(3, 1, panel_in=_COMPARISON_PANEL_IN, height_ratios=(_TABLE_SHARE, 1.0, 1.0))
    table, rise, moisture = axes[:, 0]
    hours, outside = load.arrays["hours"], load.arrays["outside_T"]
    shown = [method for method in load.methods if method in methods]
    for method in shown:
        run, (width, opacity) = load.of(method), _WEIGHTS[method]
        look: dict[str, Any] = {"color": load.color(method), "linewidth": width, "alpha": opacity, "zorder": 2.0 + 0.1 * width, "gid": method}
        driven = (hours > 0.0) & (hours <= run["times"][-1])  # at hour 0 the inlet still has the temperature of the bed
        rise.plot(hours[driven], (run["inlet_T"] - outside)[driven], **look)
        moisture.plot(run["times"], run["wet_end"], **look)
    moisture.axhline(load.target, color="0.3", linewidth=1.0, linestyle=":", label="Target")
    rise.set_ylabel("Heating [K]")
    moisture.set_ylabel("Wet end [% w.b.]")
    _style_time([rise, moisture], load, week=False)

    table.set_axis_off()
    cells = table.table(
        cellText=[[_KEY * (method in shown), *_result_cells(load, method)] for method in load.methods],
        rowLabels=[load.label(method) for method in load.methods],
        colLabels=["", "End [h]", "Energy [kWh]", f"{MAPS['mould']} [%]", "Limits"],
        colWidths=[1, 3, 3, 4, 5],
        cellLoc="center",
        loc="center",
        bbox=(0.15, 0.0, 0.85, 1.0),
        edges="horizontal",
    )
    cells.auto_set_font_size(False)
    cells.set_fontsize(figure_layout.LABEL_PT)
    for (row, column), cell in cells.get_celld().items():
        method, broken = load.methods[row - 1] if row else "", cell.get_text().get_text().startswith(("deadline", "mould"))
        color, opacity = (load.color(method), _WEIGHTS[method][1]) if row and column == 0 else (_DEADLINE_COLOR if broken else "black", 1.0)
        cell.set_text_props(fontweight="bold" if method in {"", "network"} else "normal", color=color, alpha=opacity)
        cell.set_edgecolor("0.8")
    note = "Table: results by COMSOL" if load.judged else "Table: results by the project's own solver"
    note += "" if load.record["feasible"] else " · no plan is known that keeps both limits"
    figure_layout.set_figure_title(figure, axes, f"{load_name(load.record)} · deadline {load.record['deadline_h']:g} h", note=note)
    return figure
