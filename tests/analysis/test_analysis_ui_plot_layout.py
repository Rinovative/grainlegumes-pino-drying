"""Protect the shared physical-map layout contract.

Responsibilities:
  - Check the grid of time windows: one column per window and the y axis shared along a row
  - Check the refusal of a degenerate map grid and that only a width cap shrinks the maps
  - Check the slot colour bar's unit bracket and the labels a field-map scale's kind gives it: boundaries, signed band
    centres, decades, a narrow geometric scale's boundaries distinct where they lie close, a cyclic scale's wrap ends,
    a constant's value, a state's power of ten from the size of its values and an error's from its step, a map's own
    arrows, and the thinning of its labels, decades included, to the real bar height
  - Check that a figure value keeps three significant digits, a negative one with the true minus sign, and zero reads 0
  - Check that only a map grid's emptied bottom map hands its column's x labels on, to the nearest map drawn above it, with
    its note moved inside the cell, while an ordinary subplot grid keeps its labels

Design principles:
  - Geometry is read from drawn figures, never from layout fractions

This module does NOT:
  - Check scientific field values, colour-scale boundaries or per-plot composition
"""

from __future__ import annotations

import sys
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.analysis.presentation import analysis_field_maps as field_maps
from src.analysis.ui import analysis_ui_plot_layout as plot_layout
from src.analysis.ui import analysis_ui_time as time_ui

if TYPE_CHECKING:
    from matplotlib.backends.backend_agg import FigureCanvasAgg


def _slot_bar(domain: tuple[float, float], boundaries: Any, *, semantic: str = "linear_positive", **options: Any) -> tuple[Any, Any]:
    """Return a drawn one-map figure of ``domain`` and the slot bar of the locked ``semantic`` scale on ``boundaries``."""
    figure, axes, slots = plot_layout.map_grid(plot_layout.plan_geometry(1, 1, domain), extent=(0.0, domain[0], 0.0, domain[1]))
    scale = field_maps.build_field_map(boundaries, semantic=semantic, locked_boundaries=boundaries, **options)
    image = axes[0, 0].pcolormesh(np.zeros((2, 2)), **scale.pcolormesh_kwargs())
    colorbar = plot_layout.add_field_map_colorbar(figure, image, slots[0, 0], scale, label="T [K]")
    figure.canvas.draw()
    return figure, colorbar


def _data_bar(values: Any, *, semantic: str, label: str, locked: Any = None) -> tuple[Any, Any]:
    """Return a drawn one-map figure and the slot bar of the ``semantic`` scale of ``values``, on ``locked`` boundaries if given."""
    figure, axes, slots = plot_layout.map_grid(plot_layout.plan_geometry(1, 1, (1.0, 1.0)), extent=(0.0, 1.0, 0.0, 1.0))
    scale = field_maps.build_field_map(values, semantic=semantic, locked_boundaries=locked)
    image = axes[0, 0].pcolormesh(np.zeros((2, 2)), **scale.pcolormesh_kwargs())
    colorbar = plot_layout.add_field_map_colorbar(figure, image, slots[0, 0], scale, label=label)
    figure.canvas.draw()
    return figure, colorbar


def _texts(colorbar: Any) -> list[str]:
    """Return the drawn tick label texts of ``colorbar``, empty where a label is thinned out."""
    return [label.get_text() for label in colorbar.ax.get_yticklabels()]


def _assert_labels_read_their_ticks(colorbar: Any, exponent: int) -> None:
    """Assert that every drawn label of ``colorbar`` reads its own tick in 10^``exponent`` to three significant digits."""
    labelled = [(tick, text) for tick, text in zip(colorbar.get_ticks(), _texts(colorbar), strict=True) if text]
    assert len(labelled) > 1
    for tick, text in labelled:
        assert len(text.replace(".", "").lstrip("0")) == 3, text
        assert float(text) * 10.0**exponent == pytest.approx(tick, abs=0.51 * 10.0 ** (np.floor(np.log10(tick)) - 2)), text


def test_a_degenerate_map_grid_is_refused_and_only_a_width_cap_shrinks_the_maps() -> None:
    capped = plot_layout.plan_geometry(1, 6, (1.2, 0.75))
    free = plot_layout.plan_geometry(1, 6, (1.2, 0.75), width_cap=None)
    assert capped.map_width < free.map_width
    for rows, domain in ((0, (1.0, 1.0)), (1, (0.0, 1.0))):
        with pytest.raises(ValueError, match="Map grids need"):
            plot_layout.plan_geometry(rows, 1, domain)


def test_a_power_of_ten_moves_into_the_unit_bracket_of_a_colorbar_label_and_a_label_without_a_bracket_is_refused() -> None:
    """The factor stands in the unit bracket (a dimensionless unit keeps only the factor); a label without a unit bracket is refused."""
    assert plot_layout.label_with_exponent("u [kg/m³]", -5) == "u [10⁻⁵ kg/m³]"
    assert plot_layout.label_with_exponent("ε [-]", 3) == "ε [10³]"
    assert plot_layout.label_with_exponent("[K]", 0) == "[K]"
    with pytest.raises(ValueError, match="must end in a unit bracket"):
        plot_layout.label_with_exponent("kg/m³", 0)


def test_a_slot_bar_labels_its_boundaries_its_signed_band_centres_or_the_decades_of_a_wide_geometric_scale() -> None:
    """Plain: every boundary at the decimals of the step; signed: the band centres, a fine step in a power of ten; geometric: decades."""
    plain = 0.25 * np.arange(11)
    figure, bar = _slot_bar((1.0, 1.0), plain)
    np.testing.assert_allclose(bar.get_ticks(), plain)
    assert _texts(bar) == [f"{value:.2f}" for value in plain]
    plt.close(figure)
    signed = (np.arange(12) - 5.5) * 2e-5
    figure, bar = _slot_bar((1.0, 1.0), signed, semantic="signed_error")
    np.testing.assert_allclose(bar.get_ticks(), (signed[:-1] + signed[1:]) / 2.0, atol=1e-15)
    assert _texts(bar) == [str(value).replace("-", "\N{MINUS SIGN}") for value in range(-10, 11, 2)]
    assert bar.ax.get_ylabel() == "T [10⁻⁵ K]"
    plt.close(figure)
    geometric = np.geomspace(1e-5, 1.0, 12)
    figure, bar = _slot_bar((1.0, 1.0), geometric, semantic="log_positive")
    np.testing.assert_allclose(bar.get_ticks(), 10.0 ** np.arange(-5, 1))
    np.testing.assert_allclose(bar.get_ticks(minor=True), geometric[1:-1])  # the other boundaries keep a mark without a label
    assert bar.ax.get_ylabel() == "T [K]"
    plt.close(figure)
    narrow = np.geomspace(3.0e-9, 7.06e-9, 12)  # a Kozeny-Carman permeability band: no decades to label
    figure, bar = _slot_bar((1.0, 1.0), narrow, semantic="log_positive")
    _assert_labels_read_their_ticks(bar, -9)
    assert bar.ax.get_ylabel() == "T [10⁻⁹ K]"
    plt.close(figure)
    # Over more than a decade but too few to label decades, every boundary keeps three significant digits of its own,
    # not the four decimals the smallest one needs.
    figure, bar = _slot_bar((1.0, 1.0), np.geomspace(4.52e-9, 1.4626e-7, 12), semantic="log_positive")
    _assert_labels_read_their_ticks(bar, -7)
    assert bar.ax.get_ylabel() == "T [10⁻⁷ K]"
    plt.close(figure)


@pytest.mark.parametrize(
    ("ends", "locked", "labels", "unit"),
    [
        ((-2.0e-10, 2.0e-10), False, [f"{value:.1f}" for value in np.linspace(-2.0, 2.0, 9)], "10⁻¹⁰ m²"),  # tiny: never «0.000» on every label
        ((-9.7e-11, 9.7e-11), False, [f"{value / 10:.1f}" for value in range(-10, 11, 2)], "10⁻¹⁰ m²"),  # its bands round up to 1.1e-10
        ((-0.0018, 0.0018), False, [f"{value:.3f}" for value in np.linspace(-0.005, 0.005, 11)], "m²"),  # widened, never twice «0.001»
        ((0.009, 0.0099), False, [f"{value:.3f}" for value in np.linspace(0.004, 0.015, 12)], "m²"),  # near-uniform: widened
        ((293.15, 303.15), True, [str(value) for value in range(293, 305)], "m²"),  # between 10⁻³ and 10⁴: no factor
        ((1.2345e-10, 1.2346e-10), True, [f"{value:.3f}" for value in np.linspace(1.229, 1.240, 12)], "10⁻¹⁰ m²"),  # near-uniform and tiny
        ((0.0, 0.0), False, ["0"], "m²"),  # a constant zero shear: one tick at 0 in its own unit
    ],
    ids=["tiny-signed", "rounded-up-power", "fine-signed", "near-uniform", "own-unit", "near-uniform-tiny", "constant-zero"],
)
def test_a_state_bar_writes_distinct_labels_in_the_power_of_ten_of_its_values(
    ends: tuple[float, float], locked: bool, labels: list[str], unit: str
) -> None:
    """A state's bands and labels follow the size of its values: a factor outside 10⁻³ to 10⁴ only, a step too fine for the labels widened."""
    signed = ends[0] <= 0.0
    figure, bar = _data_bar(
        np.linspace(*ends, 101),
        semantic="linear_signed" if signed else "linear_positive",
        label="K [m²]",
        locked=field_maps.state_boundaries(*ends) if locked else None,
    )
    assert _texts(bar) == [text.replace("-", "\N{MINUS SIGN}") for text in labels]
    assert bar.ax.get_ylabel() == f"K [{unit}]"
    plt.close(figure)


def test_a_bar_whose_written_labels_would_repeat_is_refused_naming_its_label() -> None:
    """Locked boundaries off the grid of the bar's format would show one label twice: ValueError naming the bar and the text."""
    with pytest.raises(ValueError, match=r"'T \[K\]' would repeat the tick labels"):
        _slot_bar((1.0, 1.0), 0.0005 + 0.001 * np.arange(10))  # three decimals: 0.0005 and 0.0015 round alike
    plt.close("all")


def test_a_near_uniform_log_positive_bar_writes_enough_significant_digits_for_distinct_labels() -> None:
    """Kxx from 1e-10 to 1.001e-10 m²: three significant digits would write 1.00 eleven times; every boundary reads once."""
    figure, bar = _data_bar(np.array([1.0e-10, 1.001e-10]), semantic="log_positive", label="Kxx [m²]")
    shown = [text for text in _texts(bar) if text]
    assert shown
    assert len(set(shown)) == len(shown)
    assert bar.ax.get_ylabel() == "Kxx [10⁻¹⁰ m²]"
    plt.close(figure)


def test_a_figure_value_keeps_three_significant_digits_a_negative_one_the_true_minus_sign_and_zero_reads_zero() -> None:
    """Notes and tables write a value as a narrow geometric bar writes its boundaries: positionally, trailing zeros kept, 1125 as 1120."""
    assert plot_layout.significant(0.04521) == "0.0452"
    assert plot_layout.significant(-0.04521) == "\N{MINUS SIGN}0.0452"
    assert plot_layout.significant(-1.234e-10, exponent=-10) == "\N{MINUS SIGN}1.23"
    assert plot_layout.significant(9.996) == "10.0"
    assert plot_layout.significant(1125.0) == "1120"
    assert plot_layout.significant(1.234e24) == "123" + "0" * 22  # exact zeros, never a binary tail
    assert plot_layout.significant(sys.float_info.max) == "18" + "0" * 307
    assert plot_layout.significant(0.0) == plot_layout.significant(-0.0) == "0"


def test_an_error_bar_with_a_step_finer_than_a_thousandth_carries_a_power_of_ten_whatever_the_size_of_its_values() -> None:
    """An absolute error of steps 0.0005 around 0.4 moves 10⁻⁴ into its unit, where a state of that size would keep its own unit."""
    figure, error = _slot_bar((1.0, 1.0), 0.4 + 0.0005 * np.arange(11), semantic="absolute_error")
    assert error.ax.get_ylabel() == "T [10⁻⁴ K]"
    plt.close(figure)


def test_a_cyclic_bar_is_labelled_at_its_wrap_boundaries_and_a_constant_one_at_its_value() -> None:
    """An axial direction on twilight names -90 and 90, not the band centres; a constant bar has one tick at its value."""
    orientation = np.linspace(-90.0, 90.0, 10)
    figure, bar = _slot_bar((1.0, 1.0), orientation, semantic="linear_signed", colormap_name="twilight")
    np.testing.assert_allclose(bar.get_ticks(), orientation)
    ends = (_texts(bar)[0], _texts(bar)[-1])
    assert [float(text.replace("\N{MINUS SIGN}", "-")) for text in ends] == [-90.0, 90.0]
    plt.close(figure)
    figure, axes, slots = plot_layout.map_grid(plot_layout.plan_geometry(1, 1, (1.0, 1.0)), extent=(0.0, 1.0, 0.0, 1.0))
    constant = field_maps.build_field_map((0.4, 0.4), semantic="linear_positive")
    bar = plot_layout.add_field_map_colorbar(
        figure, axes[0, 0].pcolormesh(np.zeros((2, 2)), **constant.pcolormesh_kwargs()), slots[0, 0], constant, label="ε [-]"
    )
    np.testing.assert_allclose(bar.get_ticks(), [0.4])
    plt.close(figure)


def test_a_map_of_a_shared_scale_draws_its_own_arrows() -> None:
    """``extend`` replaces the shared scale's arrows for one map."""
    figure, axes, slots = plot_layout.map_grid(plot_layout.plan_geometry(1, 1, (1.0, 1.0)), extent=(0.0, 1.0, 0.0, 1.0))
    shared = field_maps.build_field_map(0.25 * np.arange(11), semantic="linear_positive", locked_boundaries=0.25 * np.arange(11))
    image = axes[0, 0].pcolormesh(np.zeros((2, 2)), **shared.pcolormesh_kwargs())
    assert plot_layout.add_field_map_colorbar(figure, image, slots[0, 0], shared, label="T [K]", extend="max").extend == "max"
    plt.close(figure)


def test_a_flat_bar_thins_its_labels_to_the_real_height_keeps_both_ends_and_thins_a_signed_bar_symmetrically() -> None:
    """Bars of 1.05 and 0.42 in keep both end labels and no two kept labels overlap; a signed bar keeps 0; 0.07 in keeps the top."""
    boundaries = 0.1 * np.arange(13)
    for domain in ((4.0, 1.0), (10.0, 1.0)):
        figure, bar = _slot_bar(domain, boundaries)
        kept = [label for label in bar.ax.get_yticklabels() if label.get_text()]
        assert (kept[0].get_text(), kept[-1].get_text()) == ("0.0", "1.2")
        assert len(kept) < boundaries.size
        extents = [label.get_window_extent() for label in kept]
        assert all(lower.y1 <= upper.y0 for lower, upper in pairwise(extents))
        plt.close(figure)
    figure, bar = _slot_bar((4.0, 1.0), (np.arange(12) - 5.5) * 0.2, semantic="linear_signed")
    texts = _texts(bar)
    assert [bool(text) for text in texts] == [bool(text) for text in reversed(texts)]
    assert (texts[0], texts[5], texts[-1]) == ("\N{MINUS SIGN}1.0", "0.0", "1.0")
    assert "" in texts
    plt.close(figure)
    figure, bar = _slot_bar((60.0, 1.0), boundaries)
    assert [text for text in _texts(bar) if text] == ["1.2"]
    plt.close(figure)


def test_a_short_signed_bar_keeps_its_zero_label() -> None:
    """0 stays with both ends while each half of the bar holds one label (0.42 in), and alone on a shorter bar (0.07 in)."""
    signed = (np.arange(12) - 5.5) * 0.2
    figure, bar = _slot_bar((10.0, 1.0), signed, semantic="linear_signed")
    shown = [text for text in _texts(bar) if text]
    assert len(shown) == 3
    assert shown[1] == "0.0"
    plt.close(figure)
    figure, bar = _slot_bar((60.0, 1.0), signed, semantic="linear_signed")
    assert [text for text in _texts(bar) if text] == ["0.0"]
    plt.close(figure)


def test_the_decade_labels_of_a_wide_geometric_bar_are_thinned_to_its_real_height() -> None:
    """Six decades on a 0.42 in bar keep both end labels and fewer than six; a tall bar keeps all six."""
    geometric = np.geomspace(1e-5, 1.0, 12)
    for domain, thinned in (((10.0, 1.0), True), ((1.0, 1.0), False)):
        figure, bar = _slot_bar(domain, geometric, semantic="log_positive")
        texts = _texts(bar)
        assert texts[0]
        assert texts[-1]
        assert (len(texts), "" in texts) == (6, thinned)
        plt.close(figure)


def test_an_empty_bottom_map_hands_its_x_labels_to_the_nearest_map_drawn_above_it() -> None:
    """
    In a 3 x 3 map grid the full left column keeps its x labels at the bottom, the middle column hands them past an emptied cell.

    The right column draws no map above its emptied bottom cell, so its blank cells take nothing.
    """
    figure, axes, _slots = plot_layout.map_grid(plot_layout.plan_geometry(3, 3, (1.0, 1.0)), extent=(0.0, 1.0, 0.0, 1.0))
    try:
        for axis in (axes[1, 0], axes[2, 0], axes[0, 1]):
            axis.pcolormesh(np.zeros((2, 2)))
        for row, column in ((0, 0), (1, 1), (2, 1), (2, 2)):  # an upper cell holds no x labels to hand on
            plot_layout.empty_cell(axes[row, column], "unavailable")
        assert [axis.get_xlabel() for axis in axes.flat] == ["", "x [m]", "", "", "", "", "x [m]", "x [m]", "x [m]"]
        assert [axis.xaxis.get_tick_params()["labelbottom"] for axis in axes[:2].flat] == [False, True, False, False, False, False]
        assert axes[2, 0].xaxis.get_tick_params()["labelbottom"]
    finally:
        plt.close(figure)


def test_emptying_the_middle_row_of_an_ordinary_subplot_grid_keeps_the_other_rows_labels() -> None:
    """A plain three-row subplot grid is no map grid: its upper and lower subplots keep their x label and tick labels."""
    figure, axes = plt.subplots(3, 1)
    try:
        for axis in axes:
            axis.plot([0.0, 1.0], [0.0, 1.0])
        axes[0].set_xlabel("Time [h]")
        axes[2].set_xlabel("Time [h]")
        before = [(axis.get_xlabel(), axis.xaxis.get_tick_params()["labelbottom"]) for axis in axes[[0, 2]]]
        plot_layout.empty_cell(axes[1], "unavailable")
        assert [(axis.get_xlabel(), axis.xaxis.get_tick_params()["labelbottom"]) for axis in axes[[0, 2]]] == before
        assert not axes[1].axison
    finally:
        plt.close(figure)


def test_an_empty_maps_note_moves_inside_its_cell_clear_of_its_text_and_the_x_labels_handed_above_it() -> None:
    """The lower map of a two-row grid is non-finite: its mean line, written above it, stands inside its cell, overlapping no label."""
    figure, axes, _slots = plot_layout.map_grid(plot_layout.plan_geometry(2, 1, (2.0, 1.0)), extent=(0.0, 2.0, 0.0, 1.0))
    try:
        axes[0, 0].pcolormesh(np.zeros((2, 2)))
        plot_layout.add_map_note(axes[1, 0], "mean |e| n/a")
        plot_layout.empty_cell(axes[1, 0], "Prediction non-finite in every cell")
        figure.canvas.draw()
        renderer = cast("FigureCanvasAgg", figure.canvas).get_renderer()
        note, text = (item.get_window_extent(renderer) for item in axes[1, 0].texts)
        cell = axes[1, 0].get_window_extent(renderer)
        assert axes[0, 0].get_xlabel() == "x [m]"
        assert cell.contains(note.x0, note.y0)
        assert cell.contains(note.x1, note.y1)
        moved = [axes[0, 0].xaxis.label, *(label for label in axes[0, 0].get_xticklabels() if label.get_text())]
        assert not any(note.overlaps(label.get_window_extent(renderer)) for label in moved)
        assert not note.overlaps(text)
    finally:
        plt.close(figure)


def test_window_axes_are_one_column_per_window_with_a_y_axis_shared_along_each_row() -> None:
    """Each window has one column in every row, and y tick labels stay on the first column."""
    figure = plt.figure(figsize=(8.0, 4.0))
    try:
        windows = time_ui.drying_windows(120.0, before_end=False)
        axes = plot_layout.window_axes(figure, figure.add_gridspec(1, 1)[0, 0], windows, [1.0, 0.5], wspace=0.1)
        assert axes.shape == (2, len(windows))
        for row in axes:
            assert all(row[0].get_shared_y_axes().joined(row[0], axis) for axis in row[1:])
            assert [axis.yaxis.get_tick_params()["labelleft"] for axis in row] == [True, False, False]
        assert not axes[0, 0].get_shared_y_axes().joined(axes[0, 0], axes[1, 0])
    finally:
        plt.close(figure)
