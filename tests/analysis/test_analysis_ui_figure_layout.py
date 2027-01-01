"""Protect the shared geometry, legend placement and titles of line, bar and distribution figures.

Responsibilities:
  - Check the legend of one panel in a corner of it (outside right on request), clear of the data of the panel and its
    twin axes through a free corner or headroom, never below bars on a log axis, and starting again from the limits
    before the headroom when replaced, with a truthful scale (no negative range for a non-negative axis, none wider than
    the autoscale margin of non-negative data, both limits together for a parity plot, a shared axis untouched, the
    widening left to the axes whose data the key covers, y widened before x, the data in view filling 60 % of a widened
    axis over both passes, a marked reference line cleared without counting as data, a second widening checked again),
    else a key rebuilt in more rendered columns, whole groups with their headings per column, else a panel grown at most
    twice, else the key outside right of the panel, also of a hand-placed one; and the legend of several panels outside
    right, top at the top plot frame, without wrapped entries
  - Check legend groups, each owning the entries whose handles it lists whatever their text and order, the figure growing
    for a tall legend, and the refusals of a legend without entries or without a visible panel
  - Check the y label once per row, row headers attached to their own row above its scientific factor, and the figure title
    with its note, wrapped to the width a later legend adds and as wide in either order, whole in a tight PNG export whether
    the legend comes before or after the title; a long title breaks before the « vs » of a trailing comparison only, never
    inside mathtext, and keeps every word
  - Check that the title and the note share one centre, also in a tight export, and that a note wraps outside mathtext spans
    (an escaped dollar no delimiter, in a title alike) only where a line is wider than the room, with indented continuation
    lines in a left-aligned block and a last line of one word kept only where no rebalance fits
  - Check that a single-panel key keeps its clearance to the drawn extent of markers, the tips of a line's or a scatter's
    diamond included, with headroom that keeps a marker's reach fixed while the view widens
  - Check that the legend entries of a figure's axes are collected in order without repeated labels

Design principles:
  - Geometry is read from drawn figures, never from layout fractions

This module does NOT:
  - Check colours, scientific labels or the entities a legend names
  - Pin font sizes, panel gaps, minor-tick sets, font weights or which corner a key takes
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.lines import Line2D
from matplotlib.text import Text

from src.analysis.ui import analysis_ui_figure_layout as figure_layout

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.legend import Legend


def _handles(count: int) -> tuple[list[Line2D], list[str]]:
    handles = [Line2D([], [], color=f"C{index}") for index in range(count)]
    return handles, [f"a rather long entry label number {index}" for index in range(count)]


def _inside_key(figure: Figure, axes: np.ndarray, count: int = 3) -> Legend:
    """Write a key of ``count`` short entries into the single panel of ``axes``, draw the figure and return the key."""
    handles = [Line2D([], [], color=f"C{index}") for index in range(count)]
    figure_layout.add_legend(figure, axes, handles, [f"legend entry {index + 1}" for index in range(count)])
    figure.canvas.draw()
    legend = axes[0, 0].get_legend()
    assert legend is not None
    return legend


def test_legend_entries_collect_the_labelled_artists_of_all_axes_in_order_without_repeated_labels() -> None:
    figure, axes = figure_layout.panel_figure(1, 2)
    (first,) = axes[0, 0].plot([0, 1], label="a")
    axes[0, 0].plot([0, 1], label="b")
    axes[0, 1].plot([0, 1], label="a")
    axes[0, 1].plot([0, 1], label="c")
    axes[0, 1].plot([0, 1])  # unlabelled artists name no entry
    handles, labels = figure_layout.legend_entries(axes.flat)
    assert labels == ["a", "b", "c"]
    assert handles[0] is first
    plt.close(figure)


def test_the_legend_of_one_panel_sits_inside_it() -> None:
    figure, axes = figure_layout.panel_figure(1, 1)
    handles, labels = _handles(2)
    figure_layout.add_legend(figure, axes, handles, labels, title="Models")
    legend = axes[0, 0].get_legend()
    assert legend is not None
    assert legend.get_title().get_text() == "Models"
    assert figure.legends == []
    plt.close(figure)


def test_an_outside_legend_of_one_panel_sits_right_of_it_with_its_top_at_the_top_frame() -> None:
    figure, axes = figure_layout.panel_figure(1, 1)
    figure_layout.add_legend(figure, axes, *_handles(2), outside=True)
    assert _outside_right(figure, axes[0, 0])
    plt.close(figure)


def test_the_legend_of_several_panels_sits_outside_right_with_its_top_at_the_top_frame_and_no_wrapped_entry() -> None:
    figure, axes = figure_layout.panel_figure(2, 2)
    handles, labels = _handles(3)
    twin = Line2D([], [], color="black")
    figure_layout.add_legend(figure, axes, [*handles, twin], [*labels, labels[0]])
    figure.canvas.draw()
    (legend,) = figure.legends
    box = legend.get_window_extent()
    top = max(axis.get_window_extent().y1 for axis in axes.flat)
    assert box.y1 == pytest.approx(top, abs=1.0)
    assert box.x0 >= max(axis.get_window_extent().x1 for axis in axes.flat)
    assert box.x1 <= figure.bbox.x1 + 1.0
    assert len(legend.get_texts()) == len(labels)  # the repeated label collapsed
    assert all("\n" not in text.get_text() for text in legend.get_texts())
    plt.close(figure)


def test_grouped_legends_stack_and_unlisted_labels_form_a_final_group() -> None:
    figure, axes = figure_layout.panel_figure(1, 2)
    handles, labels = _handles(4)
    figure_layout.add_legend(figure, axes, handles, labels, groups={"First": handles[:2], "Second": handles[2:3]})
    figure.canvas.draw()
    first, second, rest = figure.legends
    assert [text.get_text() for text in rest.get_texts()] == labels[3:]
    for upper, lower in ((first, second), (second, rest)):
        assert lower.get_window_extent().y1 <= upper.get_window_extent().y0
        assert lower.get_window_extent().x0 == pytest.approx(upper.get_window_extent().x0, abs=1.0)
    plt.close(figure)


@pytest.mark.parametrize(("columns", "material_first"), [(1, False), (2, True)], ids=["inside-models-first", "outside-material-first"])
def test_a_grouped_entry_belongs_to_the_group_that_lists_its_handle_whatever_its_text_and_order(columns: int, material_first: bool) -> None:
    """
    Two model handles named «Lentil» like the material's: Model keeps one circle, Material its square, inside and outside.

    Membership follows the handles each group lists, never the text or the order of the pairs, and a repeated label merges within
    its group only.
    """
    figure, axes = figure_layout.panel_figure(1, columns)
    models = [Line2D([], [], marker="o", linestyle="none") for _ in range(2)]
    material = Line2D([], [], marker="s", linestyle="none")
    handles = [material, *models] if material_first else [*models, material]
    figure_layout.add_legend(figure, axes, handles, ["Lentil"] * 3, groups={"Model": models, "Material": [material]})
    legends = [*figure.legends, *(legend for axis in axes.flat if (legend := axis.get_legend()) is not None)]
    shown = [
        (text.get_text(), cast("Line2D", handle).get_marker())
        for legend in legends
        for text, handle in zip(legend.get_texts(), legend.legend_handles, strict=True)
    ]
    assert [entry for entry in shown if entry[0] == "Lentil"] == [("Lentil", "o"), ("Lentil", "s")]
    plt.close(figure)


def test_a_legend_taller_than_the_panels_grows_the_figure_and_stays_inside_it() -> None:
    figure, axes = figure_layout.panel_figure(1, 2, panel_in=(3.0, 1.0))
    height = figure.get_figheight()
    handles, labels = _handles(25)
    figure_layout.add_legend(figure, axes, handles, labels)
    figure.canvas.draw()
    assert figure.get_figheight() > height
    assert figure.legends[0].get_window_extent().y0 >= -1.0
    for axis in axes.flat:
        box = axis.get_window_extent()
        assert box.y0 >= 0.0
        assert box.y1 <= figure.bbox.y1
        assert box.x1 <= figure.bbox.x1
    plt.close(figure)


def test_the_legend_starts_right_of_every_axis_decoration_of_the_rightmost_panel_with_the_top_right_one_hidden() -> None:
    figure, axes = figure_layout.panel_figure(2, 2)
    axes[0, 1].set_visible(False)
    twin = axes[1, 1].twinx()
    twin.plot([0.0, 1.0], [0.0, 1.0e6])
    twin.set_ylabel("n(t)")
    figure_layout.add_legend(figure, axes, *_handles(2))
    figure.canvas.draw()
    box = figure.legends[0].get_window_extent()
    assert box.x0 >= max(tight.x1 for axis in figure.axes if axis.get_visible() and (tight := axis.get_tightbbox()) is not None)
    assert box.y1 == pytest.approx(axes[0, 0].get_window_extent().y1, abs=1.0)
    plt.close(figure)


def test_a_legend_without_entries_is_refused_for_one_and_for_several_panels() -> None:
    for columns in (1, 2):
        figure, axes = figure_layout.panel_figure(1, columns)
        with pytest.raises(ValueError, match="at least one entry"):
            figure_layout.add_legend(figure, axes, [], [])
        plt.close(figure)


def test_a_legend_refuses_no_visible_panel_and_the_single_panel_keeps_group_headings_only_for_several_groups() -> None:
    figure, axes = figure_layout.panel_figure(1, 2)
    handles, labels = _handles(3)
    for axis in axes.flat:
        axis.set_visible(False)
    with pytest.raises(ValueError, match="visible panel"):
        figure_layout.add_legend(figure, axes, handles, labels)
    axes[0, 0].set_visible(True)
    # The third entry is listed by no group and is named like one: it stays an entry of its own block, after the groups.
    labels = [labels[0], labels[1], "Models"]
    figure_layout.add_legend(figure, axes, handles, labels, groups={"Bands": handles[:1], "Models": handles[1:2]})
    legend = axes[0, 0].get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts() if text.get_text().strip()] == ["Bands", labels[0], "Models", labels[1], "Models"]
    figure_layout.add_legend(figure, axes, handles, labels, groups={"All": handles})  # one named group titles the plain list
    legend = axes[0, 0].get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == labels
    assert legend.get_title().get_text() == "All"
    plt.close(figure)


def test_the_y_label_is_once_per_row_on_the_first_visible_panel() -> None:
    figure, axes = figure_layout.panel_figure(2, 2)
    axes[1, 0].set_visible(False)
    figure_layout.label_rows_once(axes, "Counts")
    assert [sum(axis.get_ylabel() == "Counts" for axis in row) for row in axes] == [1, 1]
    assert axes[0, 0].get_ylabel() == axes[1, 1].get_ylabel() == "Counts"
    plt.close(figure)


def test_a_note_of_tall_mathtext_lines_keeps_a_gap_above_the_panel_titles_before_and_after_a_wrap() -> None:
    """Lines with superscripts and subscripts render taller than plain ones: the strip holds the note as rendered, also once it wraps."""
    note = "\n".join(rf"$n^*_{{{index}}}$ = $C_\mathrm{{train}}$ / ($t_\mathrm{{c}}$ $-$ $t_\mathrm{{s}}$) cases" for index in range(4))
    for wrap in (False, True):
        figure, axes = figure_layout.panel_figure(1, 3)
        for axis in axes.flat:
            figure_layout.set_panel_title(axis, "Model · seed 9")
        figure_layout.set_figure_title(figure, axes, "Break-even", note=note + (" and a plain tail that wraps" * 12 if wrap else ""))
        figure.canvas.draw()
        note_box = next(artist for artist in figure.artists if getattr(artist, "unwrapped", None) is not None).get_window_extent()
        assert note_box.y0 > max(axis.title.get_window_extent().y1 for axis in axes.flat), wrap
        plt.close(figure)


@pytest.mark.parametrize(
    ("text", "second_run"),
    [
        ("Endpoint vs cumulative error (FNO · no rollout · seed 9 vs U-NO · no rollout · seed 9)", "vs U-NO"),
        ("Endpoint error over the whole rollout (Run A vs Run $\\mathrm{B vs C}$)", "vs Run $"),  # its « vs » outside mathtext
        ("Error (A vs B) over the whole time window of every selected case", None),  # no trailing comparison: words only
        (r"Cost \$5 and $x + y$ after every case (Run A vs Run $B$)", "vs Run $B$)"),  # an escaped dollar opens no span
    ],
    ids=["trailing-comparison", "inner-mathtext", "inner-parenthetical", "escaped-dollar"],
)
def test_a_wide_title_wraps_inside_its_figure_before_the_vs_of_a_trailing_comparison_only_and_keeps_every_word(
    text: str, second_run: str | None
) -> None:
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=(2.5, 2.0))
    width_in = figure.get_figwidth()
    figure_layout.set_figure_title(figure, axes, text)
    figure.canvas.draw()
    title = cast("Text", figure.artists[0])
    lines = title.get_text().split("\n")
    assert len(lines) > 1
    assert figure.get_figwidth() == pytest.approx(width_in)
    assert title.get_window_extent().width <= figure.bbox.width
    assert all((line.count("$") - line.count(r"\$")) % 2 == 0 for line in lines)  # no mathtext span split
    assert " ".join(lines).split() == text.split()  # every word kept, in order
    if second_run is None:
        assert "(A vs B)" in lines[0]
    else:
        assert any(line.startswith(second_run) for line in lines)
    plt.close(figure)


def test_a_long_note_wraps_to_the_figure_width_and_only_a_wide_mathtext_span_widens_it() -> None:
    # Glyph widths differ: a character count alone wrapped wide and narrow words too wide; the wrap measures and narrows.
    figure, axes = figure_layout.panel_figure(1, 1)
    width_in = figure.get_figwidth()
    wide_and_narrow = "ii " * 150 + " ".join(["WWWWWWWWWW"] * 20)
    figure_layout.set_figure_title(figure, axes, "Title", note=wide_and_narrow)
    assert figure.get_figwidth() == pytest.approx(width_in)
    assert " ".join(cast("Text", figure.artists[1]).get_text().split()) == " ".join(wide_and_narrow.split())  # no word broken
    plt.close(figure)

    # A mathtext line wider than the figure widens it; the other lines fill that width instead of shrinking to single words.
    figure, axes = figure_layout.panel_figure(1, 1)
    width_in = figure.get_figwidth()
    mathtext = r"$x_\mathrm{" + "a" * 200 + "}$"
    figure_layout.set_figure_title(figure, axes, "Title", note="evidence item; " * 40 + f"\n{mathtext}")
    note = figure.artists[1]
    assert isinstance(note, Text)
    *plain, last = note.get_text().split("\n")
    assert last == mathtext
    assert figure.get_figwidth() > width_in
    assert all(len(line.split()) > 2 for line in plain)
    plt.close(figure)


def test_the_title_and_the_note_share_one_centre_shifted_inward_for_the_widest_of_the_two_also_in_a_tight_export() -> None:
    """
    Long y tick labels push the panels off-centre; a note wider than the panels takes its title along, not leaving it over the panels.

    Exported tight, the ink of the red title and the blue note still centre alike.
    """
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=(3.0, 2.0))
    axes[0, 0].set_yticks([0.0, 1.0], ["a very long tick label"] * 2)
    figure_layout.set_figure_title(figure, axes, "Short", note="x" * 36)
    figure.canvas.draw()
    title, note = (artist.get_window_extent() for artist in figure.artists)
    panel = axes[0, 0].get_window_extent()
    assert note.width > panel.width  # the note, not the title, is wider than the panels
    assert (title.x0 + title.x1) / 2.0 == pytest.approx((note.x0 + note.x1) / 2.0, abs=1.0)
    assert title.width < note.width
    assert abs((note.x0 + note.x1) / 2.0 - (panel.x0 + panel.x1) / 2.0) > 1.0  # shifted off the panels' centre
    inset = figure_layout._TITLE_INSET_IN * figure.dpi
    assert note.x0 >= inset - 1.0
    assert note.x1 <= figure.bbox.x1 - inset + 1.0

    colours = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    for text, colour in zip(figure.artists, colours, strict=True):
        cast("Text", text).set_color(colour)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    buffer.seek(0)
    image = plt.imread(buffer)[:, :, :3]
    centres = []
    for colour in colours:  # pixels nearer the text's colour than black, white or the other colour
        columns = np.flatnonzero(np.all(np.abs(image - colour) < 0.5, axis=2).any(axis=0))
        centres.append((columns[0] + columns[-1]) / 2.0)
    assert centres[0] == pytest.approx(centres[1], abs=2.0)
    plt.close(figure)


def test_a_note_line_with_mathtext_wraps_at_word_boundaries_outside_its_math_spans() -> None:
    """A line with ``$`` wraps like any other, never inside a span (also one with a space)."""
    span = r"$p_{\mathrm{in bc}}$"
    note = f"First cases drawn {'and then some more cases ' * 6}{span}: inlet boundary profile {'and some more words ' * 3}"
    figure, axes = figure_layout.panel_figure(1, 1)
    width_in = figure.get_figwidth()
    figure_layout.set_figure_title(figure, axes, "Title", note=note)
    lines = cast("Text", figure.artists[1]).get_text().split("\n")
    assert figure.get_figwidth() == pytest.approx(width_in)
    assert len(lines) > 1
    assert all(line.count("$") % 2 == 0 for line in lines)
    assert " ".join(" ".join(lines).split()) == " ".join(note.split())  # every word kept, in order
    plt.close(figure)


def test_a_wrapped_note_line_continues_with_a_hanging_indent_and_the_note_stays_inside_the_figure() -> None:
    """Source lines start unindented, wrapping indents each continuation, and the note fits the figure (the alignment has no public getter)."""
    key = "FNO: lr-3p9em4 a0smp-one-step-transition k-16 bsmp-rollout-window bws-32 bwo-0"
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=(2.5, 2.0))
    figure_layout.set_figure_title(figure, axes, "Title", note=f"{key}\nshort second line")
    figure.canvas.draw()
    note = cast("Text", figure.artists[1])
    box = note.get_window_extent()
    lines = note.get_text().split("\n")
    indent = figure_layout._NOTE_INDENT
    assert len(lines) > 2
    assert lines[-1] == "short second line"
    assert all(line.startswith(indent) for line in lines[1:-1])  # continuations of the first source line
    assert not any(line.startswith(indent) for line in (lines[0], lines[-1]))
    assert " ".join(note.get_text().split()) == f"{key} short second line"
    assert box.width <= figure.bbox.width - 2.0 * figure_layout._TITLE_INSET_IN * figure.dpi + 1.0
    plt.close(figure)


@pytest.mark.parametrize(
    ("words", "columns", "lines"),
    [
        (["aa", "bb", "cc", "dd"], 10, ["aa bb", "cc dd"]),  # the last word takes the one before it along
        (["aa", "bb", "cc", "dd"], 8, ["aa bb cc", "dd"]),  # «cc dd» behind the indent would pass the 8 columns
        (["aaaaaaaa", "bb"], 8, ["aaaaaaaa", "bb"]),  # the line before it has one word to give
    ],
    ids=["rebalanced", "widow-kept-for-the-columns", "widow-kept-for-a-single-word"],
)
def test_a_wrapped_note_line_avoids_a_last_line_of_one_word_where_possible(words: list[str], columns: int, lines: list[str]) -> None:
    filled = figure_layout._fill(words, columns).split("\n")
    assert filled == [lines[0], *(figure_layout._NOTE_INDENT + line for line in lines[1:])]
    assert all(len(line) <= columns for line in filled)


def test_a_row_header_stays_above_its_rows_titles_and_scientific_factor_and_closer_to_its_own_row_than_to_the_row_above() -> None:
    """The first row carries a title of several lines, the second a y axis in units of 1e8; both headers clear their row's texts."""
    figure, axes = figure_layout.panel_figure(2, 1)
    figure_layout.set_panel_title(axes[0, 0], "first line+\nsecond line+\nthird line")
    axes[0, 0].set_xlabel("Value [-]")
    axes[1, 0].plot([0.0, 1.0], [0.0, 1.0e8])
    figure_layout.set_row_headers(figure, axes, ["first", "second"])
    figure.canvas.draw()
    first, second = (next(text for text in axis.texts if text.get_text() == name) for axis, name in zip(axes[:, 0], ("first", "second"), strict=True))
    assert first.get_window_extent().y0 >= axes[0, 0].title.get_window_extent().y1
    offset = axes[1, 0].yaxis.get_offset_text()
    assert offset.get_text()
    above = axes[0, 0].xaxis.label.get_window_extent().y0 - second.get_window_extent().y1
    below = second.get_window_extent().y0 - offset.get_window_extent().y1
    assert above > below > 0.0
    plt.close(figure)


@pytest.mark.parametrize("title_first", [True, False], ids=["title-then-legend", "legend-then-title"])
def test_a_long_title_and_note_and_an_outside_legend_stay_whole_in_a_tight_png_export_in_either_order(title_first: bool) -> None:
    """The texts keep the place the tight bounding box measured when the cropped figure is drawn, so no ink reaches an image edge."""
    figure, axes = figure_layout.panel_figure(2, 1, panel_in=(3.0, 1.5))
    steps = [
        lambda: figure_layout.set_figure_title(
            figure, axes, "A figure title much wider than its single column of panels " * 2, note="a long note line " * 12
        ),
        lambda: figure_layout.add_legend(figure, axes, *_handles(3)),
    ]
    for step in steps if title_first else steps[::-1]:
        step()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    buffer.seek(0)
    image = plt.imread(buffer)[:, :, :3]
    edges = np.concatenate([image[:, :2], image[:, -2:]], axis=1)
    assert np.abs(edges - image[0, 0]).max() < 0.1  # only background in the outer columns
    plt.close(figure)


@pytest.mark.parametrize("note", ["evidence item; " * 30, "M" * 36], ids=["wrapping-note", "word-wider-than-the-panels"])
def test_a_note_set_before_an_outside_legend_wraps_to_the_width_the_legend_adds(note: str) -> None:
    """
    Title first or legend first: the note ends with the same lines, the figure as wide and the strip above the panels as high.

    Set first, the note rewraps to the width the legend column adds, and the column reuses the room a word wider than the panels
    reserved; the two orders are compared with each other, never with fixed sizes or line breaks.
    """

    def build(*, title_first: bool) -> tuple[str, float, float]:
        figure, axes = figure_layout.panel_figure(2, 1, panel_in=(3.0, 1.5))
        steps = [
            lambda: figure_layout.set_figure_title(figure, axes, "Title", note=note),
            lambda: figure_layout.add_legend(figure, axes, *_handles(3)),
        ]
        for step in steps if title_first else steps[::-1]:
            step()
        figure.canvas.draw()
        strip_in = (figure.bbox.y1 - axes[0, 0].get_window_extent().y1) / figure.dpi
        ends = cast("Text", figure.artists[1]).get_text(), strip_in, figure.get_figwidth()
        plt.close(figure)
        return ends

    (text, strip_in, width_in), (expected_text, expected_strip_in, expected_width_in) = build(title_first=True), build(title_first=False)
    assert text == expected_text
    assert strip_in == pytest.approx(expected_strip_in, abs=0.01)
    assert width_in == pytest.approx(expected_width_in, abs=0.01)


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_a_single_panel_key_over_data_gets_headroom_on_its_side_and_a_key_beside_the_data_changes_no_limit(scale: str) -> None:
    """
    Bars with error bars fill the panel: the upper limit rises until the key clears them, the lower stays; a clear key moves nothing.

    Bars on a log axis reach the panel's bottom whatever its limit, so headroom below them cannot clear the key; it goes above too.
    """
    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    axis.set_yscale(scale)
    axis.bar(np.arange(6), np.ones(6), yerr=0.1, capsize=3.0, label="bars")
    axis.plot([], [], label="a second entry")
    bottom = axis.get_ylim()[0]
    figure_layout.add_legend(figure, axes, *figure_layout.legend_entries(axes.flat))
    figure.canvas.draw()
    legend = axis.get_legend()
    assert legend is not None
    assert legend.get_window_extent().y0 > axis.transData.transform((0.0, 1.1))[1]  # above the bars and their error bars
    assert axis.get_ylim()[0] == bottom
    plt.close(figure)

    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    axis.plot([0.0, 1.0], [0.0, 1.0], label="diagonal")
    limits = axis.get_ylim()
    figure_layout.add_legend(figure, axes, *figure_layout.legend_entries(axes.flat))
    assert axis.get_ylim() == limits
    plt.close(figure)


@pytest.mark.parametrize("kind", ["line", "scatter"])
def test_a_single_panel_key_keeps_its_clearance_to_the_tips_of_a_diamond_marker_of_a_line_or_a_scatter(kind: str) -> None:
    """
    A diamond («D», the field pea's marker) is a square of its size turned by 45°: its tips lie √½ of its size from its centre.

    One diamond stands below the key's best corner, its centre beyond half its size and the clearance but its tip within the
    clearance, so that corner is taken; the key leaves it for a free one.
    """
    size_pt, distance_pt = 20.0, 15.0  # half the size and the clearance make 13 pt, the tip and the clearance 17.1 pt
    probe, probe_axes = figure_layout.panel_figure(1, 1)
    probe_axes[0, 0].set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    box = _inside_key(probe, probe_axes).get_window_extent()  # the upper right corner of an empty panel
    centre = probe_axes[0, 0].transData.inverted().transform(((box.x0 + box.x1) / 2.0, box.y0 - distance_pt * probe.dpi / 72.0))
    plt.close(probe)

    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    axis.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    if kind == "line":
        axis.plot([centre[0]], [centre[1]], marker="D", markersize=size_pt, markeredgewidth=0.0, linestyle="none")
    else:
        axis.scatter([centre[0]], [centre[1]], marker="D", s=size_pt**2, linewidths=0.0)
    box = _inside_key(figure, axes).get_window_extent()
    tip, clearance = np.sqrt(0.5) * size_pt * figure.dpi / 72.0, figure_layout._KEY_CLEARANCE_PT * figure.dpi / 72.0
    x, y = axis.transData.transform(centre)
    assert max(box.x0 - (x + tip), (x - tip) - box.x1, box.y0 - (y + tip), (y - tip) - box.y1) >= clearance - 1.0
    plt.close(figure)


def test_a_single_panel_key_clears_large_markers_with_one_widening_that_keeps_their_reach_fixed() -> None:
    """
    A marker keeps its size while the view widens: the headroom leaves its reach out of the room under the key instead of scaling it.

    Large markers at the bottom close the lower corners, where the axis may not pass zero, and at the top they ask for headroom
    within the caps: one widening clears them, where a reach scaled with the view fell short after both passes.
    """
    radius_pt = 20.0
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=(3.0, 2.5))
    axis = axes[0, 0]
    axis.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    points = np.array([[x, y] for x in (0.1, 0.5, 0.9) for y in (0.0, 0.9)])
    axis.scatter(points[:, 0], points[:, 1], s=(2.0 * radius_pt) ** 2, linewidths=0.0)
    box = _inside_key(figure, axes, 1).get_window_extent()
    assert axis.get_ylim()[0] == 0.0
    assert axis.get_ylim()[1] > 1.0
    reach, clearance = radius_pt * figure.dpi / 72.0, figure_layout._KEY_CLEARANCE_PT * figure.dpi / 72.0
    for x, y in axis.transData.transform(points):
        assert max(box.x0 - (x + reach), (x - reach) - box.x1, box.y0 - (y + reach), (y - reach) - box.y1) >= clearance - 1.0
    plt.close(figure)


def test_a_single_panel_key_over_data_in_its_best_corner_moves_to_a_free_corner_without_changing_a_limit() -> None:
    """Matplotlib's best place ignores line collections such as these vertical lines; the key leaves them for a free corner."""
    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    axis.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    axis.vlines([0.85, 0.9, 0.95], 0.0, 1.0)
    box = _inside_key(figure, axes).get_window_extent()
    line_x = axis.transData.transform([(x, 0.5) for x in (0.85, 0.9, 0.95)])[:, 0]
    assert not np.any((box.x0 <= line_x) & (line_x <= box.x1))
    frame = axis.get_window_extent()
    # A corner key keeps one border, whatever its size, to its nearest horizontal and its nearest vertical frame edge; a key
    # centred along either side would not.
    vertical, horizontal = min(frame.y1 - box.y1, box.y0 - frame.y0), min(frame.x1 - box.x1, box.x0 - frame.x0)
    assert vertical == pytest.approx(horizontal, abs=1.0)
    assert axis.get_ylim() == (0.0, 1.0)
    plt.close(figure)


def test_a_replaced_single_panel_key_starts_from_the_limits_before_the_first_headroom_unless_the_caller_set_others() -> None:
    """A one-entry key after a three-entry one gets the smaller headroom, autoscaling stays on; limits the caller set stay its start."""
    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    axis.bar(np.arange(6), np.ones(6), yerr=0.1, capsize=3.0)
    top = axis.get_ylim()[1]
    _inside_key(figure, axes, 3)
    raised = axis.get_ylim()[1]
    _inside_key(figure, axes, 1)
    assert top < axis.get_ylim()[1] < raised
    assert axis.get_autoscaley_on()
    axis.set_ylim(0.0, 3.0)
    _inside_key(figure, axes, 1)
    assert axis.get_ylim() == (0.0, 3.0)
    plt.close(figure)


def _points_under_key(axis: Axes, points: np.ndarray, legend: Legend) -> int:
    """Return how many of the data ``points`` of ``axis`` lie under its key."""
    return int(legend.get_window_extent().count_contains(axis.transData.transform(points)))


def test_a_single_panel_key_never_widens_non_negative_data_past_the_margin_autoscaling_gave_them_below_zero() -> None:
    """Values 0 to 100 autoscale to -5 to 105; the lower corners are cheaper, yet the axis keeps -5 as its floor."""
    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    points = np.array([[0.0, 99.0], [1.0, 100.0], [2.0, 99.0], [3.0, 100.0], [0.0, 25.0], [1.0, 30.0], [2.0, 26.0], [3.0, 28.0], [1.0, 0.0]])
    axis.scatter(points[:, 0], points[:, 1])
    lower = axis.get_ylim()[0]
    handles = [Line2D([], [], color=f"C{index}") for index in range(5)]
    figure_layout.add_legend(figure, axes, handles, [f"legend entry {index + 1}" for index in range(5)])
    figure.canvas.draw()
    legend = axis.get_legend() or figure.legends[0]
    assert lower < 0.0
    assert axis.get_ylim()[0] == lower
    assert _points_under_key(axis, points, legend) == 0
    plt.close(figure)


def test_a_single_panel_key_leaves_an_axis_shared_with_other_panels_alone_and_widens_the_other_axis() -> None:
    """The visible panel shares its y axis with a hidden one: the key clears the bars by moving the x limit."""
    figure, axes = figure_layout.panel_figure(1, 2, sharey="all")
    axes[0, 1].set_visible(False)
    axis = axes[0, 0]
    axis.bar(np.arange(6), np.ones(6))
    limits, left = axis.get_ylim(), axis.get_xlim()
    box = _inside_key(figure, axes[:, :1]).get_window_extent()
    assert axis.get_ylim() == limits
    assert axis.get_xlim()[1] > left[1]
    assert axis.get_xlim()[0] == left[0]
    assert not any(patch.get_window_extent().overlaps(box) for patch in axis.patches)
    plt.close(figure)


def _column_starts(legend: Legend) -> list[float]:
    """Return the distinct left edges in display pixels at which the texts of ``legend`` stand, one per rendered column."""
    return sorted({round(text.get_window_extent().x0, 1) for text in legend.get_texts()})


def _inside_panel(legend: Legend, axis: Axes) -> bool:
    """Return whether the key ``legend`` lies inside the frame of ``axis``."""
    box, frame = legend.get_window_extent(), axis.get_window_extent()
    return frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1


def _crossing_lines(axis: Axes) -> None:
    """Draw ten lines across ``axis`` (x 0 to 2, y 0 to 1) from outside its view at every height: only its y axis can widen to clear them."""
    axis.set(xlim=(0.0, 2.0), ylim=(0.0, 1.0))
    for height in np.linspace(0.05, 0.95, 10):
        axis.plot([-1.0, 3.0], [height, height])


def _crosses(axis: Axes, legend: Legend) -> bool:
    """Return whether a line of ``axis`` crosses its key ``legend``."""
    box = legend.get_window_extent()
    return any(line.get_transform().transform_path(line.get_path()).intersects_bbox(box) for line in axis.get_lines())


def _grouped_key(figure: Figure, axes: np.ndarray, runs: int, materials: int) -> Legend:
    """Write a key of a «Run» and a «Material» group into the single panel of ``axes``, draw the figure and return the key."""
    run_handles = [Line2D([], [], color=f"C{index}", marker="o", linestyle="none") for index in range(runs)]
    material_handles = [Line2D([], [], color="grey", marker="s", linestyle="none") for _ in range(materials)]
    labels = [f"run label {index + 1}" for index in range(runs)] + [f"material label {index + 1}" for index in range(materials)]
    groups = {"Run": run_handles, "Material": material_handles}
    figure_layout.add_legend(figure, axes, [*run_handles, *material_handles], labels, groups=groups)
    figure.canvas.draw()
    legend = axes[0, 0].get_legend()
    assert legend is not None
    return legend


def _outside_right(figure: Figure, axis: Axes) -> bool:
    """Draw ``figure`` and return whether its only key stands outside right of the panel ``axis``, top aligned with its frame."""
    figure.canvas.draw()
    (legend,) = figure.legends
    box, frame = legend.get_window_extent(), axis.get_window_extent()
    return axis.get_legend() is None and box.x0 >= frame.x1 and abs(box.y1 - frame.y1) <= 1.0


def test_a_single_panel_key_over_a_parity_plot_keeps_sixty_percent_of_both_axes_over_both_passes() -> None:
    """
    The first pass brings two points from right of the view under the key; a second pass beyond the cap is undone, not added.

    The one growth tried, the least any column count needs, clears nothing over both passes either, so the key stands outside
    right and both limits are the caller's again.
    """
    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    axis.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    points = np.array([[0.1, 0.87], [0.1, 0.05], [0.85, 0.8], [1.12, 1.0], [0.85, 0.1], [1.12, 0.05]])
    axis.scatter(points[:, 0], points[:, 1])
    handles = [Line2D([], [], color=f"C{index}") for index in range(8)]
    figure_layout.add_legend(figure, axes, handles, [f"legend entry {index + 1}" for index in range(8)])
    assert _outside_right(figure, axis)
    assert axis.get_xlim() == axis.get_ylim() == (0.0, 1.0)
    plt.close(figure)


def test_a_single_panel_key_is_checked_again_after_its_second_widening_and_never_left_over_a_point_it_brought_in() -> None:
    """A parity plot: each widening of the one-column key brings a point from right of the view under it, the second one unchecked."""
    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    axis.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    points = np.array([[0.05, 0.05], [0.05, 0.95], [0.95, 0.05], [0.9, 0.8], [1.05, 1.02], [1.3, 1.3]])
    axis.scatter(points[:, 0], points[:, 1])
    legend = _inside_key(figure, axes)
    assert _points_under_key(axis, points, legend) == 0
    assert axis.get_xlim() == axis.get_ylim()
    plt.close(figure)


def test_a_single_panel_key_clears_a_marked_reference_line_whose_span_never_counts_as_data_for_the_sixty_percent() -> None:
    """A marked diagonal spans the view, the points only 0.2 to 1.8 and 0.1 to 0.9: every widened axis keeps 60 % of the points."""
    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    axis.set(xlim=(0.0, 2.0), ylim=(0.0, 1.0))
    axis.plot([0.0, 2.0], [0.0, 1.0], color="black", gid=figure_layout.REFERENCE_GID)
    points = np.array([[0.2, 0.1], [0.2, 0.9], [1.8, 0.1]])
    axis.scatter(points[:, 0], points[:, 1])
    legend = _inside_key(figure, axes, 5)
    assert 1.6 / np.ptp(axis.get_xlim()) >= 0.6
    assert 0.8 / np.ptp(axis.get_ylim()) >= 0.6
    assert _points_under_key(axis, points, legend) == 0
    assert not _crosses(axis, legend)  # the key clears the reference line all the same
    plt.close(figure)


def test_a_single_panel_key_widens_the_value_axis_where_it_can_and_leaves_the_time_axis_though_x_would_need_less() -> None:
    """Points in every corner of a wide panel: widening x would clear the key by less, but y may widen within its caps, so x stays."""
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=(8.0, 3.0))
    axis = axes[0, 0]
    axis.set(xlim=(0.0, 10.0), ylim=(0.0, 1.0))
    points = np.array([[0.2, 0.05], [0.2, 0.95], [9.8, 0.05], [9.8, 0.9]])
    axis.scatter(points[:, 0], points[:, 1])
    legend = _inside_key(figure, axes)
    assert axis.get_xlim() == (0.0, 10.0)
    assert axis.get_ylim()[0] == 0.0
    assert axis.get_ylim()[1] > 1.0
    assert _points_under_key(axis, points, legend) == 0
    plt.close(figure)


@pytest.mark.parametrize("hand_placed", [False, True], ids=["beyond-twice-its-size", "hand-placed-cannot-grow"])
def test_a_single_panel_key_no_growth_can_clear_stands_outside_right_and_leaves_the_limits_alone(hand_placed: bool) -> None:
    """Lines at every height and long entries, too tall for headroom and too wide for two columns, in a panel that cannot grow enough."""
    if hand_placed:
        figure = plt.figure(figsize=(5.0, 3.0))
        axes = np.array([[figure.add_axes((0.1, 0.15, 0.6, 0.75))]], dtype=object)
    else:
        figure, axes = figure_layout.panel_figure(1, 1, panel_in=(3.0, 1.5))
    axis = axes[0, 0]
    _crossing_lines(axis)
    figure_layout.add_legend(figure, axes, *_handles(6 if hand_placed else 12))
    assert _outside_right(figure, axis)
    assert axis.get_ylim() == (0.0, 1.0)  # no headroom left behind
    plt.close(figure)


def test_a_single_panel_key_beyond_the_cap_is_built_again_in_more_rendered_columns_inside_the_panel() -> None:
    """Lines at every height; one column would leave them under 60 % of the y axis, so the key is rebuilt in columns that fit."""
    figure, axes = figure_layout.panel_figure(1, 1)
    axis = axes[0, 0]
    _crossing_lines(axis)
    legend = _inside_key(figure, axes, 6)
    assert len(_column_starts(legend)) >= 2
    assert _inside_panel(legend, axis)
    assert not _crosses(axis, legend)
    assert axis.get_ylim()[0] == 0.0
    assert 0.9 / axis.get_ylim()[1] >= 0.6
    plt.close(figure)


def test_a_grouped_single_panel_key_packs_whole_groups_into_columns_with_their_headings_on_top() -> None:
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=(6.0, 4.0))
    axis = axes[0, 0]
    _crossing_lines(axis)
    legend = _grouped_key(figure, axes, 3, 3)
    columns: dict[float, list[Text]] = {}
    for text in legend.get_texts():
        if text.get_text().strip():
            columns.setdefault(round(text.get_window_extent().x0, 1), []).append(text)
    rows = [[text.get_text() for text in sorted(texts, key=lambda text: -text.get_window_extent().y0)] for _start, texts in sorted(columns.items())]
    assert rows == [["Run", *(f"run label {index}" for index in (1, 2, 3))], ["Material", *(f"material label {index}" for index in (1, 2, 3))]]
    assert _inside_panel(legend, axis)
    assert not _crosses(axis, legend)
    plt.close(figure)


def test_a_grouped_single_panel_key_no_column_count_clears_grows_its_panel_and_keeps_its_groups_whole() -> None:
    """A narrow panel: the groups side by side are wider than it, stacked too tall for headroom, so the panel grows taller."""
    figure, axes = figure_layout.panel_figure(1, 1, panel_in=(3.0, 3.0))
    axis = axes[0, 0]
    _crossing_lines(axis)
    height = figure.get_figheight()
    legend = _grouped_key(figure, axes, 3, 2)
    assert figure.get_figheight() > height
    assert [text.get_text() for text in legend.get_texts() if text.get_text().strip()] == [
        "Run",
        "run label 1",
        "run label 2",
        "run label 3",
        "Material",
        "material label 1",
        "material label 2",
    ]
    assert _inside_panel(legend, axis)
    assert not _crosses(axis, legend)
    assert 0.9 / axis.get_ylim()[1] >= 0.6
    plt.close(figure)


def test_a_single_panel_key_widens_the_twin_whose_bars_it_covers_where_the_panel_itself_may_widen_neither_axis() -> None:
    """The panel shares x with its twin and y with a hidden panel; only the twin's bars lie under the key, so the twin's y widens."""
    figure, axes = figure_layout.panel_figure(1, 2, sharey="all")
    axes[0, 1].set_visible(False)
    axis = axes[0, 0]
    axis.scatter([2.5], [0.5])  # a central point, clear of every corner
    twin = axis.twinx()
    twin.bar(np.arange(6), np.ones(6))
    limits, twin_bottom = (axis.get_xlim(), axis.get_ylim()), twin.get_ylim()[0]
    box = _inside_key(figure, axes[:, :1]).get_window_extent()
    assert (axis.get_xlim(), axis.get_ylim()) == limits
    assert twin.get_ylim()[0] == twin_bottom
    assert twin.get_ylim()[1] > 1.05
    assert not any(patch.get_window_extent().overlaps(box) for patch in twin.patches)
    plt.close(figure)


def test_the_title_is_centred_over_the_axes_above_its_note_and_is_set_once() -> None:
    figure, axes = figure_layout.panel_figure(2, 2)
    figure_layout.set_row_headers(figure, axes, ["Relative L2", "H1"])
    figure_layout.set_figure_title(figure, axes, "Title", note="context")
    figure_layout.add_legend(figure, axes, *_handles(3))  # widens the figure after the title; the title stays centred over the axes
    figure.add_axes((0.96, 0.1, 0.03, 0.5))  # a later axis (colour bar, widget) does not shift the title
    figure.canvas.draw()
    title, note = (artist for artist in figure.artists)
    assert isinstance(title, Text)
    left, right = min(a.get_window_extent().x0 for a in axes.flat), max(a.get_window_extent().x1 for a in axes.flat)
    for text in (title, note):
        box = text.get_window_extent()
        assert (box.x0 + box.x1) / 2.0 == pytest.approx((left + right) / 2.0, abs=1.0)
    assert title.get_window_extent().y0 >= note.get_window_extent().y1
    assert note.get_window_extent().y0 >= max(a.get_window_extent().y1 for a in axes.flat)
    assert title.get_window_extent().y1 <= figure.bbox.y1  # inside the figure
    with pytest.raises(ValueError, match="already set"):
        figure_layout.set_figure_title(figure, axes, "Again")
    plt.close(figure)


def test_log_scale_minor_labels_join_a_lone_decade_stay_distinct_in_a_narrow_range_and_are_left_out_over_many_decades() -> None:
    figure, axis = plt.subplots()
    figure_layout.set_log_scale(axis, "x")

    def labels(low: float, high: float) -> list[str]:
        axis.set_xlim(low, high)
        figure.canvas.draw()
        formatter = axis.xaxis.get_minor_formatter()
        return [text for tick in axis.xaxis.get_minorticklocs() if low <= tick <= high and (text := formatter(tick))]

    # Few ticks in view (8, 9 and the decade 10), all too close for the full spacing: it halves once, so a minor tick is
    # labelled beside the decade instead of leaving it the only label.
    assert labels(7.7, 16.6)
    # Narrow, three digits would print every label as 1.1; the labels take the digits that keep them distinct.
    narrow = labels(1.1001, 1.1002)
    assert len(narrow) >= 2
    assert len(set(narrow)) == len(narrow)
    # Over several decades the decades alone are labelled.
    assert labels(1e-6, 1e-2) == []
    plt.close(figure)
