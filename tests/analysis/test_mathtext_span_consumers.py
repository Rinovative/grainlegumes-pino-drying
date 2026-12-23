"""Protect that every text splitter reads mathtext spans through the one pattern of the shared figure layout.

Responsibilities:
  - Check that the transient note wrapping and the spatial row-label and panel-text splitting keep a real mathtext span whole
    next to an escaped dollar, which is a dollar sign and never opens a span

Design principles:
  - One text with an escaped dollar before a real span, so a splitter with its own pattern pairs the wrong dollars

This module does NOT:
  - Check line widths, fonts or the figures these splitters serve
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from src import analysis
from src.analysis.generation_inputs.plots import generation_input_plot_spatial as spatial

_TEXT = r"Cost \$5 and $x + y$ after"
_SPAN = "$x + y$"


def test_the_transient_note_wrap_keeps_a_span_whole_beside_an_escaped_dollar() -> None:
    """A width that fits no two words wraps at every space, so the escaped dollar must neither join nor split the span."""
    figure = plt.figure()
    try:
        wrapped = analysis.evaluation.plots.transient._wrapped(figure, _TEXT, 0.01)
    finally:
        plt.close(figure)
    assert wrapped.split() == _TEXT.split()
    assert _SPAN in [line.strip() for line in wrapped.split("\n")]


def test_the_spatial_row_label_wrap_keeps_a_span_whole_beside_an_escaped_dollar() -> None:
    """A label longer than one row-label line wraps; the span ``$x + y$`` stays on one line, the escaped dollar's words wrap as plain text."""
    assert len(_TEXT) > spatial._ROW_LABEL_WIDTH  # the fixture overflows one line, so the wrapping branch runs
    lines = spatial._row_label(_TEXT).split("\n")
    assert " ".join(lines).split() == _TEXT.split()
    assert len(lines) > 1  # wrapped, wherever it breaks
    assert any(_SPAN in line for line in lines)


def test_the_spatial_panel_text_fit_keeps_the_real_span_and_a_unit_bracket_whole() -> None:
    """A panel too narrow for two words breaks at every space outside the span and the unit bracket, which each stand on a line alone."""
    figure, axis = plt.subplots(figsize=(0.2, 1.0))
    try:
        axis.set_title(rf"{_TEXT} [kg m^-3]")
        spatial._fit_to_axis(axis.title, axis)
        text = axis.title.get_text()
    finally:
        plt.close(figure)
    assert text.split() == rf"{_TEXT} [kg m^-3]".split()
    # The greedy fit admits no two words on a line at this width, so a span or bracket that shares its line has absorbed a
    # neighbour, as an escaped dollar read as a span opener would.
    lines = [line.strip() for line in text.split("\n")]
    assert _SPAN in lines
    assert "[kg m^-3]" in lines
