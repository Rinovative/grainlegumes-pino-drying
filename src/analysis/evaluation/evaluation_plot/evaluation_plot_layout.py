"""Define the title, case-count and text helpers shared by evaluation figures.

Responsibilities:
  - Draw the step ECDF that every distribution figure shares and give every display channel its fixed palette colour
  - Title figures with exact aggregate case counts or visible case numbers, also per dataset panel, a bounded prefix as
    «first 50 of 128 cases», with the short label of one compared run or «A vs B» of two, and with the one dataset whose
    models a comparison's columns show
  - Name the models and the roles of dataset-panel figures in one legend, in their fixed styles (lines, bars or points), the
    materials a pooled series shows as markers, and a model whose points carry several markers as a colour swatch beside a key
    of their shapes
  - Mark panels whose bounded prefix has no finite case as unavailable, the lines of one panel fitted inside it at every draw
  - Write a panel's support or fit lines as a caption under its x label, never over its data
  - Own the one value-axis rule of error panels (``value_axis``): «auto» puts a panel on a log scale when one series' largest
    value exceeds 10 times the largest median of every other series, «linear» limits such a panel to 1.2 times the other series'
    tops and marks what lies beyond with the one caption that counts it (``mark_beyond``: a break on a bar, else an arrow out of
    the edge), «log» always; one «auto» choice for every panel of a figure (``figure_value_axes``); the scale a drawn figure
    applied (``resolved_value_axis``), which preselects a view's toggle; and the one box-outlier marker (``FLIER_PROPS``)
  - Write the one colour-scale note under the title and the mean-error line above each error map of a fixed-inch
    map grid, the mean with three significant digits in the power of ten of its bar; a comparison's subtitle
    (``figure_layout.figure_subtitle``) leads the scale note

Design principles:
  - Layout is presentation-only and never changes scientific values
  - The title, case-count and unavailable-panel helpers serve every evaluation figure, not only field maps
  - Map geometry, headers and colour bars belong to the shared fixed-inch map grid; this module only adds text to it

This module does NOT:
  - Load artifacts, select cases, calculate statistics, or clip scientific data
  - Choose map colormaps, labels, coordinates, or plot-specific panel composition
  - Plan map grids, choose colour-scale bands (``analysis_field_maps``) or label colour bars (``analysis_ui_plot_layout``)
  - Own notebook controls, display calls, exports, or lazy rendering
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal
from weakref import WeakSet

import matplotlib as mpl
import numpy as np
from matplotlib import cbook, colormaps
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.transforms import blended_transform_factory

from src.analysis.evaluation import evaluation_dataframe as dataframe
from src.analysis.evaluation import evaluation_datasets as dataset_cuts
from src.analysis.evaluation.evaluation_plot import evaluation_plot_series as series
from src.analysis.presentation import analysis_error_diagnostics as error_diagnostics
from src.analysis.ui import analysis_ui_figure_layout as figure_layout
from src.analysis.ui import analysis_ui_plot_layout as shared_layout

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.figure import Figure

    from src.analysis.evaluation import evaluation_presentation as presentation
    from src.analysis.evaluation.evaluation_tables import SteadyTable
    from src.analysis.presentation import analysis_visual_semantics as visual_semantics


_NOTE_FROM_TOP_IN = 0.36  # the scale note's top below the figure top: under the 12 pt title of a fixed-inch map grid
_NOTE_COLOUR = "0.20"
_EMPTY_PREFIX_SPAN = 0.9  # the unavailable lines never take more of the panel's width or height
_EMPTY_PREFIX_SHRINK = 0.9  # font scale per retry while the unavailable lines pass the panel
_EMPTY_PREFIX_MIN_PT = 5.0  # the smallest font a retry reaches; rows that pass the panel even at it are cut and counted
_CAPTION_GAP_PT = 2.0  # a caption line below the x label or the line before
_POINT_SIZE = 7.0  # the marker of a point entry in a legend
_TITLED_MODELS = 2  # a title names one compared run or «A vs B»; the legend names more
MARK_EVERY = 0.1  # a marker every tenth of the axes diagonal, so dense lines stay readable
POOLED_NOTE = "Pooled series: the mean of its materials, each material counts equally; the small markers show each material"
# The ends of a state or error scale: round bands over its robust range (field_maps.percentile_scale), widened for a degenerate or
# near-uniform range (field_maps.state_boundaries, error_boundaries), so the ends cover that range but are not its percentiles.
PERCENTILE_SCALE = "5th\N{EN DASH}95th percentile, covered by round bands"
ValueAxisMode = Literal["auto", "linear", "log"]
VALUE_AXIS_MODES: Final[tuple[ValueAxisMode, ...]] = ("auto", "linear", "log")
_WIDE_RANGE = 10.0  # a group's largest value beyond this many times every other group's largest median makes a panel wide
_WIDE_REASON = f"one series exceeds {_WIDE_RANGE:g} times the largest median of every other series"
_NOTE_END_WORDS = 3  # words a log note keeps together at its end
_LINEAR_HEADROOM = 1.2  # a wide panel's linear axis ends this far above the largest top of its reference groups
# The figures ``apply_value_axis`` put on a log value axis, read back by ``resolved_value_axis``; weak, so closed figures go.
_LOG_FIGURES: Final[WeakSet[Figure]] = WeakSet()
_BEYOND_TEXT_PT = 7.0
_BEYOND_GAP_PT = 5.0  # a mark to its text
_BEYOND_LINE_PT = 1.25 * _BEYOND_TEXT_PT  # each further text of marks at one place stands this much higher
# A mark beyond a limited axis, (marker, caption glyph): a cut bar's break, else an arrow out of the edges it is cut at (right,
# top). Neither shape is a material's (``visual_semantics.MATERIAL_MARKERS``) or the flier's (``FLIER_PROPS``).
_BREAK: Final = ("$//$", "//")
_ARROWS: Final = {(False, True): ("$\\uparrow$", "↑"), (True, False): ("$\\rightarrow$", "→"), (True, True): ("$\\nearrow$", "↗")}
# Per kind of item beyond: its noun, where it lies and what its mark gives, as the caption of ``mark_beyond`` words them.
_BEYOND_WORDS: Final = {
    "bar": ("bar", "above", "at the top with the bar's value"),
    "box": ("box", "above", "at the edge with each box's largest value"),
    "point": ("point", "above", "at the edge with its value"),
    "pair": ("point", "beyond", "at the edge with both values"),
}
# Box-plot outliers in a star no material uses (``visual_semantics.MATERIAL_MARKERS``), so a flier never reads as a material point.
FLIER_PROPS: Final = MappingProxyType({"marker": "*", "markersize": 6.0, "markerfacecolor": "0.3", "markeredgecolor": "0.3", "linestyle": "none"})


@dataclass(frozen=True, slots=True)
class ValueAxis:
    """The value axis of one panel (``value_axis``): log, or linear and, for a wide panel, its upper ``limit``; ``note`` names a log scale."""

    log: bool
    limit: float | None = None
    note: str | None = None


@dataclass(frozen=True, slots=True)
class Beyond:
    """
    One item beyond a limited value axis (``mark_beyond``): a bar, a box, a point of one value or a pair of two.

    ``x`` and ``y`` are its place in data coordinates, ``None`` on the far edge that cuts it (bars, boxes and points: ``y``);
    ``text`` names its value or values, and ``count`` counts its values beyond the axis (a box's, else 1).
    """

    kind: Literal["bar", "box", "point", "pair"]
    x: float | None
    y: float | None
    text: str
    count: int = 1


class _EmptyPrefixText(Text):
    """
    The unavailable lines of one panel, fitted to the panel's final size at every draw.

    Each line wraps to the panel width at word boundaries, a wider word at character boundaries; while the rows still pass the
    panel (many models) the font shrinks, and the rows that even the smallest font cannot fit end in one row «… k more», so the
    text stays inside the panel whatever layout ran before the draw.
    """

    def __init__(self, axis: Axes) -> None:
        """Start without lines, centred on ``axis`` and outside the layout, so the panel never grows for its text."""
        super().__init__(0.5, 0.5, "", horizontalalignment="center", verticalalignment="center", transform=axis.transAxes, clip_on=False)
        self.set_in_layout(False)
        self.notes: list[str] = []
        self._panel = axis
        self._size = self.get_fontproperties().get_size_in_points()

    def _wrapped(self, note: str, width: float, renderer: RendererBase) -> list[str]:
        """Return the rows of ``note`` at most ``width`` pixels wide, broken at word boundaries and a wider word at character boundaries."""

        def fits(row: str) -> bool:
            return renderer.get_text_width_height_descent(row, self.get_fontproperties(), ismath=False)[0] <= width

        rows: list[str] = []
        for word in note.split():
            if rows and fits(joined := f"{rows[-1]} {word}"):
                rows[-1] = joined
            elif fits(word):
                rows.append(word)
            else:
                rows.append("")
                for character in word:
                    if rows[-1] and not fits(rows[-1] + character):
                        rows.append("")
                    rows[-1] += character
        return rows

    def draw(self, renderer: RendererBase) -> None:
        """Wrap every line to the panel width, shrink the font until the rows fit the panel, cut those the smallest font cannot fit, then draw."""
        panel = self._panel.get_window_extent(renderer)
        width, height = _EMPTY_PREFIX_SPAN * panel.width, _EMPTY_PREFIX_SPAN * panel.height
        size = self._size
        while True:
            self.set_fontsize(size)
            rows = [row for note in self.notes for row in self._wrapped(note, width, renderer)]
            self.set_text("\n".join(rows))
            extent = self.get_window_extent(renderer)
            if (extent.width <= width and extent.height <= height) or size <= _EMPTY_PREFIX_MIN_PT:
                break
            size = max(_EMPTY_PREFIX_MIN_PT, size * _EMPTY_PREFIX_SHRINK)
        kept = len(rows)
        while kept and self.get_window_extent(renderer).height > height:
            kept -= 1
            self.set_text("\n".join([*rows[:kept], f"\N{HORIZONTAL ELLIPSIS} {len(rows) - kept} more"]))
        super().draw(renderer)


def add_scale_note(figure: Figure, *, shared: bool = True, scale: str = PERCENTILE_SCALE, extra: str | None = None) -> None:
    """
    Write the one colour-scale note under the title of a fixed-inch map grid: what sets the bars' ends and that arrows mark values beyond.

    ``scale`` names the rule of the ends, the robust percentile range by default; ``shared`` adds that the prediction uses the reference
    scale; ``extra`` ends the line, such as the meaning of lines drawn over the maps. Every map figure whose bars can show an arrow
    writes it here. A comparison's subtitle (``figure_layout.figure_subtitle``) leads the note, the one the map grid keeps under its title:
    each of its lines (the shared facets, then the run key) on a line of its own above the scale text, in the top margin
    ``shared_layout.plan_geometry`` reserves for them, left-aligned in one centred block like a figure's note.
    """
    reference = "prediction uses the reference scale; " if shared else ""
    scale_text = f"Colour scales: {scale}; {reference}arrows mark values outside" + (f"; {extra}" if extra else "")
    figure.text(
        0.5,
        1.0 - _NOTE_FROM_TOP_IN / figure.get_figheight(),
        "\n".join([*(figure_layout.current_subtitle() or "").splitlines(), scale_text]),
        ha="center",
        va="top",
        multialignment="left",
        fontsize=shared_layout.MAP_NOTE_PT,
        color=_NOTE_COLOUR,
    )


def mean_error_text(values: np.ndarray | None, *, unit: str | None, exponent: int = 0) -> str:
    """
    Return the mean-error line of one error map: mean |e| of its finite ``values`` in ``unit`` (``None``: normalized), else "n/a".

    The mean runs over every finite cell of the field, independent of the display sampling. A bar that writes its labels as
    multiples of a power of ten (``exponent``, from ``shared_layout.error_format``) gets the mean as a multiple of that same power. The
    mean keeps three significant digits, trailing zeros included (``shared_layout.significant``).
    """
    finite = None if values is None else np.asarray(values, dtype=np.float64)[np.isfinite(values)]
    if finite is None or finite.size == 0:
        return "mean |e| n/a"
    power = f" \N{MULTIPLICATION SIGN} {shared_layout.power_of_ten(exponent)}" if exponent else ""
    mean = f"{shared_layout.significant(float(np.mean(np.abs(finite))), exponent=exponent)}{power}"
    return f"mean |e| = {mean} {unit}" if unit is not None else f"mean {error_diagnostics.NORMALIZED_ERROR_SYMBOL} = {mean}"


def add_caption(axis: Axes, lines: Sequence[str], colors: Sequence[object] | None = None) -> None:
    """
    Write ``lines`` under the x label of ``axis``, each below the one before and in its colour of ``colors``, never over the data.

    The lines are annotations anchored to the label, so a constrained layout reserves their strip under the panel. They name what a
    panel shows, such as its case support or fit statistics.
    """
    anchor: Artist = axis.xaxis.label
    for index, line in enumerate(lines):
        anchor = axis.annotate(
            line,
            xy=(0.5, 0.0),
            xycoords=anchor,
            xytext=(0.0, -_CAPTION_GAP_PT),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=figure_layout.TICK_PT,
            color="black" if colors is None else colors[index],
        )


def _top(values: np.ndarray, *, boxes: bool) -> float:
    """Return the highest drawn value of one plotted item: a box's upper whisker as Matplotlib draws it (Q3 fallback included), else its maximum."""
    return float(cbook.boxplot_stats(values, whis=mpl.rcParams["boxplot.whiskers"])[0]["whishi"]) if boxes else float(values.max())


def _log_axis(groups: Mapping[Any, Sequence[np.ndarray]], reason: str) -> ValueAxis:
    """Return a log value axis whose note names ``reason`` and counts the finite values ≤ 0 of ``groups`` it cannot show."""
    hidden = sum(int(np.count_nonzero(item[np.isfinite(item)] <= 0.0)) for items in groups.values() for item in items)
    words = (f"log scale: {reason}" + (f"; {hidden} values ≤ 0 cannot be shown on it" if hidden else "")).split(" ")
    # The last three words stay together, so the wrapped note never ends in a line of one word.
    return ValueAxis(log=True, note=" ".join([*words[:-_NOTE_END_WORDS], "\N{NO-BREAK SPACE}".join(words[-_NOTE_END_WORDS:])]))


def value_axis(groups: Mapping[Any, Sequence[np.ndarray]], mode: str, *, boxes: bool = False) -> ValueAxis:
    """
    Return the value axis of one panel under ``mode`` («auto», «linear» or «log»; ``VALUE_AXIS_MODES``).

    ``groups`` holds each plotted series of the panel (its run, role and material) with its values per drawn item (a box, a bar,
    a set of points). The panel is wide when one group's largest value exceeds ``_WIDE_RANGE`` times the largest item median of
    every other group; a bar is its own median. «auto» puts a wide panel on a log scale, else linear; «log» always. On a linear
    axis a wide panel ends at ``_LINEAR_HEADROOM`` times the highest top (a box's upper whisker as Matplotlib draws it, a bar,
    the largest point) of its reference groups, the groups that are not wide or, when all are, all of them, so they stay
    readable; it stays unlimited without another group, with a reference top of zero or less, and where that end would not lie
    below the largest plotted value. A log note counts the values ≤ 0 that the axis cannot show, never clipping them silently.
    """
    if mode not in VALUE_AXIS_MODES:
        message = f"A value axis is one of {VALUE_AXIS_MODES}, got {mode!r}."
        raise ValueError(message)
    finite = {key: [item[np.isfinite(item)] for item in items] for key, items in groups.items()}
    finite = {key: shown for key, items in finite.items() if (shown := [item for item in items if item.size])}
    medians = {key: max(float(np.median(item)) for item in items) for key, items in finite.items()}
    largest = {key: max(float(item.max()) for item in items) for key, items in finite.items()}
    wide = {
        key for key in finite if len(finite) > 1 and largest[key] > _WIDE_RANGE * max(median for other, median in medians.items() if other != key)
    }
    if mode == "log" or (mode == "auto" and wide):
        return _log_axis(finite, _WIDE_REASON if mode == "auto" else "chosen")
    if mode == "linear" and wide:
        reference = [item for key, items in finite.items() if key not in wide for item in items]
        top = max(_top(item, boxes=boxes) for item in reference or [item for items in finite.values() for item in items])
        if 0.0 < _LINEAR_HEADROOM * top < max(largest.values()):
            return ValueAxis(log=False, limit=_LINEAR_HEADROOM * top)
    return ValueAxis(log=False)


def figure_value_axes(panels: Sequence[Mapping[Any, Sequence[np.ndarray]]], mode: str, *, boxes: bool = False) -> list[ValueAxis]:
    """
    Return the value axes of the ``panels`` of one figure under one ``mode``: under «auto» every panel is log once one is wide.

    Each panel otherwise keeps its own ``value_axis``, so «linear» limits each wide panel at its own reference tops.
    """
    shown = [value_axis(groups, mode, boxes=boxes) for groups in panels]
    if mode != "auto" or not any(axis.log for axis in shown):
        return shown
    return [axis if axis.log else _log_axis(groups, _WIDE_REASON) for axis, groups in zip(shown, panels, strict=True)]


def resolved_value_axis(figure: Figure) -> Literal["linear", "log"]:
    """Return the scale ``apply_value_axis`` gave the value axes of ``figure``: «log» when one of them is log, else «linear»."""
    return "log" if figure in _LOG_FIGURES else "linear"


def apply_value_axis(axis: Axes, shown: ValueAxis, *, sides: Sequence[Literal["x", "y"]] = ("y",)) -> None:
    """
    Put the ``sides`` of ``axis`` on the scale of ``shown``: a labelled log scale, or a linear one ending at its limit.

    A limited side is held (``figure_layout.hold_limits``): a key placed later inside the panel never widens it, so what lies
    beyond the final limit is exactly what ``mark_beyond`` marks and counts at its edge. A log scale marks the figure as log
    for ``resolved_value_axis``.
    """
    if shown.log and (figure := axis.get_figure(root=True)) is not None:
        _LOG_FIGURES.add(figure)
    for side in sides:
        label = axis.yaxis.get_label() if side == "y" else axis.xaxis.get_label()
        if shown.log:
            figure_layout.set_log_scale(axis, side)
            label.set_text(f"{label.get_text()} (log scale)")
        elif shown.limit is not None:
            if side == "y":
                axis.set_ylim(top=shown.limit)
            else:
                axis.set_xlim(right=shown.limit)
            figure_layout.hold_limits(axis, side)


def mark_beyond(axis: Axes, marks: Sequence[Beyond]) -> None:
    """
    Draw every item of ``marks`` at the edge of a limited value axis that cuts it and write the one caption that counts them.

    A bar ends in a break (//) at the top edge; any other item is an arrow out of the edge that cuts it (↑ top, → right, ↗ both),
    shapes no material and no flier uses. Each mark's text stands above it, the texts of marks at one place stacked a line apart,
    all outside the clip, so no edge hides them. The caption under the panel (``add_caption``) has one line per kind of item,
    its counts and glyphs read from the marks drawn: «2 bars above the axis: // at the top with the bar's value».
    """
    stacked: dict[tuple[float | None, float | None], int] = {}
    glyphs: dict[str, list[str]] = {}
    for mark in marks:
        marker, glyph = _BREAK if mark.kind == "bar" else _ARROWS[mark.x is None, mark.y is None]
        transform = blended_transform_factory(
            axis.transAxes if mark.x is None else axis.transData, axis.transAxes if mark.y is None else axis.transData
        )
        place = (1.0 if mark.x is None else mark.x, 1.0 if mark.y is None else mark.y)
        level = stacked[mark.x, mark.y] = stacked.get((mark.x, mark.y), -1) + 1
        axis.plot(*place, marker=marker, color="0.15", markersize=7.0, linestyle="none", transform=transform, clip_on=False, zorder=4)
        axis.annotate(
            mark.text,
            place,
            xycoords=transform,
            xytext=(0.0, _BEYOND_GAP_PT + level * _BEYOND_LINE_PT),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=_BEYOND_TEXT_PT,
            annotation_clip=False,
        )
        glyphs.setdefault(mark.kind, []).append(glyph)
    lines = []
    for kind, drawn in glyphs.items():
        noun, where, what = _BEYOND_WORDS[kind]
        plural = "boxes" if noun == "box" else f"{noun}s"
        items = f"{len(drawn)} {noun if len(drawn) == 1 else plural}"
        if kind == "box":
            values = sum(mark.count for mark in marks if mark.kind == kind)
            items = f"{values} value{'s' if values != 1 else ''} of {items}"
        lines.append(f"{items} {where} the axis: {drawn[0] if len(set(drawn)) == 1 else 'arrow'} {what}")
    if lines:
        add_caption(axis, lines)


def set_error_headers(axes: np.ndarray, titles: Sequence[str], error_texts: Sequence[str]) -> None:
    """Write the column headers and, above each row's error map (last column), its mean-error line; the top row's stands under its header."""
    shared_layout.set_column_headers(axes, titles, ("",) * (len(titles) - 1) + (error_texts[0],))
    for row in range(1, len(error_texts)):
        shared_layout.add_map_note(axes[row, -1], error_texts[row])


def case_title(
    title: str,
    *,
    case_count: int | None = None,
    case_number: int | None = None,
    eligible: int | None = None,
) -> str:
    """Append exactly one aggregate-count or visible-case suffix; a count below its ``eligible`` cases names the prefix, «first 50 of 128 cases»."""
    if (case_count is None) == (case_number is None):
        msg = "Supply exactly one of case_count or case_number."
        raise ValueError(msg)
    value = case_count if case_count is not None else case_number
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
        msg = "Case counts and visible case numbers must be positive integers."
        raise ValueError(msg)
    numeric = int(value)
    suffix = f"{numeric} {'case' if numeric == 1 else 'cases'}" if case_count is not None else f"Case {numeric}"
    if case_count is not None and eligible is not None and eligible > numeric:  # a case-count viewer draws the first cases only
        suffix = f"first {numeric} of {eligible} cases"
    return f"{title} — {suffix}"


def effective_case_counts(
    datasets: Mapping[str, SteadyTable],
    *,
    max_cases: int | None = None,
) -> dict[str, int]:
    """Return actual per-dataset counts used by a complete or bounded view."""
    if not datasets:
        msg = "Case-based titles require at least one labelled dataset."
        raise ValueError(msg)
    if max_cases is not None and (isinstance(max_cases, bool) or not isinstance(max_cases, Integral) or int(max_cases) <= 0):
        msg = "max_cases must be a positive integer when supplied."
        raise ValueError(msg)
    counts = {label: len(dataset.rows) for label, dataset in datasets.items()}
    return {label: count if max_cases is None else min(int(max_cases), count) for label, count in counts.items()}


def models_suffix(models: Iterable[str]) -> str:
    """
    Return the title suffix naming the compared runs ``models``, each once, by their short run labels, the labels the legend uses.

    The compared runs are those whose frames the figure receives, also one it cannot draw (its note names the gap). One run gives
    `` (FNO · B · seed 9)``, exactly two `` (A vs B)``. More runs, which the legend names, or a run without an explicit label (``""``)
    give none, so a figure never names a run it cannot tell from the others.
    """
    runs = tuple(dict.fromkeys(models))
    return f" ({' vs '.join(runs)})" if 0 < len(runs) <= _TITLED_MODELS and all(runs) else ""


def dataset_suffix(datasets: Mapping[str, SteadyTable]) -> str:
    """Return `` · <dataset>`` naming the one dataset whose models are the columns of a comparison figure, which no column names; else ""."""
    labels = {datasets.labels[key][0] for key in datasets} if isinstance(datasets, dataset_cuts.DisplayFrames) else set()
    if len(labels) == 1 and (label := next(iter(labels))) not in datasets:
        return f" · {label}"
    return ""


def aggregate_title_context(
    title: str, case_counts: Mapping[str, int], *, models: Iterable[str] = (), eligible: Mapping[str, int] | None = None
) -> tuple[str, dict[str, str]]:
    """
    Return an honest figure title and dataset headings for aggregate evidence; the title ends with ``models_suffix(models)``.

    ``eligible`` gives a dataset's cases before a bounded prefix: a drawn count below it reads «first n of N cases» (``case_title``).
    Datasets alike in drawn and eligible count share the title's count, else each heading carries its own.
    """
    if not case_counts:
        msg = "Aggregate title context requires at least one dataset count."
        raise ValueError(msg)
    pairs = {label: (count, (eligible or {}).get(label)) for label, count in case_counts.items()}
    validated = {label: case_title(label, case_count=count, eligible=total) for label, (count, total) in pairs.items()}
    named = models_suffix(models)
    if len(set(pairs.values())) == 1:
        count, total = next(iter(pairs.values()))
        return case_title(title, case_count=count, eligible=total) + named, dict.fromkeys(case_counts, "")
    return title + named, validated


def empty_prefix_text(case_count: int) -> str:
    """Return how a bounded-prefix view states that no finite case remains, never a number and never zero."""
    return f"unavailable (0 finite of {case_count} prefix cases)"


def mark_empty_prefix(*axes: Axes, case_count: int, model: str | None = None) -> None:
    """
    Show on every given panel that its bounded prefix has no finite case, instead of drawing or failing.

    With ``model`` the line starts with the model's name. The lines of one panel stand together about its centre in one text that
    every draw wraps to the panel width and shrinks while it would pass the panel's edges, its rows beyond the smallest font cut
    to one row «… k more», so it stays inside the panel.
    """
    text = empty_prefix_text(case_count) if model is None else f"{model}: {empty_prefix_text(case_count)}"
    for axis in axes:
        note = next((item for item in axis.texts if isinstance(item, _EmptyPrefixText)), None)
        if note is None:
            note = _EmptyPrefixText(axis)
            axis.add_artist(note)
        note.notes.append(text)
        note.set_text("\n".join(note.notes))  # unwrapped until the first draw fits it to the panel


def plot_ecdf(
    axis: Axes,
    values: np.ndarray,
    *,
    color: object,
    linestyle: str = "-",
    marker: str | None = None,
    label: str | None = None,
    positive_only: bool = False,
) -> None:
    """
    Draw the empirical CDF i/n of ``values`` (finite, non-empty) as a step line, without smoothing.

    ``positive_only`` leaves the exact zeros off, which a log axis cannot place; they keep their share of the CDF, and at
    least one value must be positive. The line
    starts with the rise at the smallest drawn value from the CDF level below it, so a single value is a visible step.
    """
    ordered = np.sort(np.asarray(values, dtype=float))
    step = 1.0 / ordered.size
    cumulative = np.arange(1, ordered.size + 1, dtype=float) * step
    if positive_only:
        ordered, cumulative = ordered[ordered > 0.0], cumulative[ordered > 0.0]
    start = cumulative[0] - step  # 0, or the share of the exact zeros left off
    axis.step(
        np.r_[ordered[0], ordered],
        np.r_[start, cumulative],
        where="post",
        color=color,
        linestyle=linestyle,
        linewidth=2.0,
        marker=marker,
        markevery=MARK_EVERY,
        label=label,
    )


def channel_colors(fields: Iterable[presentation.DisplayField]) -> dict[str, tuple[float, float, float, float]]:
    """Return the fixed colour of every display channel by field key, in display order: a channel keeps it whichever channels are drawn."""
    palette = colormaps["tab10"]
    return {field.key: palette(index % palette.N) for index, field in enumerate(fields)}


def dataset_title_context(title: str, datasets: dataset_cuts.DisplayFrames, counts: Mapping[str, int]) -> tuple[str, dict[str, str]]:
    """
    Return ``aggregate_title_context`` for the dataset panels of ``datasets`` (``series.panel_groups`` of its labels).

    ``counts`` is by frame key; a dataset panel counts the cases of its first model's frames (all materials of a pooled series), as the
    models of one dataset are case-matched, and names a bounded prefix by those frames' own cases («first 50 of 128 cases»). The
    title names the models of every frame by their title labels (``DisplayFrames.title_labels``), so a model without an explicit
    label names none.
    """
    first = {dataset: next(iter(models.values())) for dataset, models in series.panel_series(datasets.labels).items()}
    panel_counts = {dataset: sum(counts[key] for key in keys) for dataset, keys in first.items()}
    eligible = {dataset: sum(len(datasets[key].rows) for key in keys) for dataset, keys in first.items()}
    return aggregate_title_context(title, panel_counts, models=datasets.title_labels.values(), eligible=eligible)


def material_legend(
    datasets: Mapping[str, SteadyTable],
    groups: Mapping[str, Mapping[str, tuple[str, ...]]],
    styles: Mapping[str, visual_semantics.SeriesStyle],
) -> dict[str, dict[str, Artist]]:
    """
    Return the ``extra`` entry group of ``add_series_legend`` that names the materials a pooled series shows as markers.

    ``groups`` is ``series.panel_series`` of the figure and ``styles`` the per-material styles of its frames: a material is a colour
    when the figure colours by material, else a marker shape in grey (the colour then names the model). Without a pooled series the
    result is empty.
    """
    entries: dict[str, Artist] = {}
    pooled = [key for models in groups.values() for keys in models.values() if len(keys) > 1 for key in keys]
    for key in pooled:
        style = styles[key]
        entries.setdefault(
            series.material_name(datasets[key]),
            Line2D([0], [0], color="0.35" if style.marker else style.color, marker=style.marker or "o", linestyle="", markersize=6),
        )
    return {"Material": entries} if entries else {}


def series_note(styles: series.SeriesStyles, *notes: str | None) -> str | None:
    """Join the given figure notes, adding «colour = run» when the figure's styles colour by run, not by architecture; ``None`` without any."""
    lines = [note for note in notes if note]
    if styles.run_colours:
        lines.append("colour = run")
    return "\n".join(lines) or None


def add_series_legend(
    figure: Figure,
    axes: np.ndarray,
    frames: Mapping[str, SteadyTable],
    groups: Mapping[str, Mapping[str, str]],
    styles: Mapping[str, visual_semantics.SeriesStyle],
    *,
    bars: bool = False,
    points: bool = False,
    drawn: Collection[str] | None = None,
    extra: Mapping[str, Mapping[str, Artist]] | None = None,
    name_models: bool = True,
    name_roles: bool = True,
) -> None:
    """
    Write the legend of ``axes`` naming the models and, where panels differ in role, the roles; ``extra`` adds titled entry groups first.

    A model gets one entry in the colour of its run (a solid line, a patch for ``bars``, or for ``points`` the marker its points are
    drawn with: the one they share, else a colour swatch beside a grey key of their material markers, added to a «Material» group
    of ``extra``) only when ``groups`` hold several models (one model is told by the panel titles) and ``name_models`` holds; a
    figure that colours something else drops it. ``drawn`` names the series that draw a point (``None``: every series): only
    their markers decide a model's entry and the material key, and a model that draws no point keeps a neutral circle.
    Roles get a second group with one grey entry per role, in its line style or hatch, only when the panels differ in role, so no
    panel's role stands for the others; ``name_roles`` is off for scatter and point figures, whose points show no line style or hatch.
    Entries of different groups keep their own handles also under equal text, so a model named like a material keeps its own
    marker. Without any entry (a single model of a single role) no legend is written. A single titled group keeps its title also
    inside a single panel.
    """
    first: dict[str, str] = {}
    markers: dict[str, dict[str | None, str]] = {}  # each model's drawn markers, each with the first of its series drawn so
    roles: dict[str, visual_semantics.SeriesStyle] = {}
    for by_model in groups.values():
        for model, key in by_model.items():
            first.setdefault(model, key)
            if drawn is None or key in drawn:
                markers.setdefault(model, {}).setdefault(styles[key].marker, key)
            roles.setdefault(dataframe.dataset_role(frames[key]), styles[key])
    blocks: dict[str, dict[str, Artist]] = {title: dict(group) for title, group in (extra or {}).items()}

    def artist(color: str, linestyle: visual_semantics.LineStyle, hatch: str, *, role: bool, marker: str | None = None) -> Artist:
        if bars:
            return Patch(facecolor="white" if role else color, edgecolor="0.35" if role else "white", hatch=hatch)
        if points:
            return Line2D([0], [0], color=color, marker=marker or "o", linestyle="", markersize=_POINT_SIZE)
        return Line2D([0], [0], color=color, linestyle=linestyle, linewidth=2.0)

    if name_models and len(first) > 1:
        mixed = {model: shown for model, shown in markers.items() if points and len(shown) > 1}
        blocks["Model"] = {  # a model without a drawn marker takes the neutral circle
            model: Patch(facecolor=styles[key].color, edgecolor="none")
            if model in mixed
            else artist(styles[key].color, "-", "", role=False, marker=next(iter(markers.get(model, {})), None))
            for model, key in first.items()
        }
        shown_markers = [(marker, key) for shown in mixed.values() for marker, key in shown.items() if marker is not None]
        for marker, key in shown_markers:  # the grey key that tells those models' shapes apart
            shapes = blocks.setdefault("Material", {})
            shapes.setdefault(series.material_name(frames[key]), Line2D([0], [0], color="0.35", marker=marker, linestyle="", markersize=_POINT_SIZE))
    if name_roles and len(roles) > 1:
        blocks["Role"] = {role: artist("0.35", style.linestyle, style.hatch, role=True) for role, style in roles.items()}
    if any(blocks.values()):
        labels = [label for group in blocks.values() for label in group]  # a label of two groups once per group, own handle each
        handles = [handle for group in blocks.values() for handle in group.values()]
        named = {title: list(group.values()) for title, group in blocks.items()}  # each group owns its entries by their handles
        figure_layout.add_legend(figure, axes, handles, labels, title=next(iter(named)) if len(named) == 1 else None, groups=named)
