"""Protect transient spectral reductions and nonuniform-time admission.

Responsibilities:
  - Check mixed-task channel selection and spectra from final valid stored states
  - Check the spectral display: power and cumulative energy in panels of their own per direction, squared
    display units, row headers without unit, one colour-bar label per row of maps, the $k_x$ and $k_y$ of
    the directional and both evolution frequency labels, and case bands outlined in their keyed median's line style
  - Check that a stored ratio header is one formula of symbols with the name outside it in every label style, and
    that a summary counts only the cases of the Datasets it draws

Design principles:
  - Selected plots preserve temperature arrays and authoritative temporal support

This module does NOT:
  - Interpolate transient times or generate reference trajectories
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text

from src.analysis.eda import eda_capabilities as capabilities
from src.analysis.eda import eda_tables
from src.analysis.eda.plots import eda_plot_spectral_analysis as spectra
from src.analysis.eda.plots import eda_plot_transient as transient_plots
from src.analysis.presentation import analysis_field_labels as field_labels

if TYPE_CHECKING:
    from matplotlib.lines import Line2D


def _transient_frame() -> eda_tables.EDATable:
    shape = (4, 4)
    x, y = np.meshgrid(np.arange(shape[1], dtype=float), np.arange(shape[0], dtype=float))
    first = np.zeros(shape)
    final_valid = np.add.outer(np.arange(shape[0], dtype=float), np.arange(shape[1], dtype=float))
    invalid_tail = np.full(shape, 99.0)
    row = {
        "state_trajectories": {
            "T": np.stack((first, final_valid, invalid_tail)),
            "phi": np.stack((first + 1.0, final_valid + 2.0, invalid_tail + 3.0)),
        },
        "static_fields": {
            "x": x,
            "y": y,
            "u": x + 1.0,
            "v": y + 2.0,
            "p": x - y,
            "eps_bed": np.full(shape, 0.4),
            "X_0_db_field": np.full(shape, 0.2),
            "rho_bu_dry": np.full(shape, 650.0),
        },
        "time": {
            "regular_state_hours": np.array((0.0, 1.0, 2.0)),
            "valid_state_mask": np.array((True, True, False)),
        },
    }
    metadata = eda_tables.EDAMetadata(
        task_id="transient_drying",
        task_contract_digest="synthetic-transient-contract",
        field_names=("T", "phi"),
        field_categories={
            "dynamic_state": ("T", "phi"),
            "static_spatial": (
                "x",
                "y",
                "u",
                "v",
                "p",
                "eps_bed",
                "X_0_db_field",
                "rho_bu_dry",
            ),
        },
        field_units={
            "T": "K",
            "phi": "1",
            "x": "m",
            "y": "m",
            "u": "m/s",
            "v": "m/s",
            "p": "Pa",
            "eps_bed": "1",
            "X_0_db_field": "kg/kg",
            "rho_bu_dry": "kg/m^3",
        },
        field_representations={"T": "absolute_physical_state", "phi": "absolute_physical_state"},
        source_manifest_sha256="a" * 64,
    )
    return eda_tables.EDATable(pd.DataFrame((row,), index=pd.Index(("case_0001",), name="sample_id")), metadata)


def _steady_frame() -> eda_tables.EDATable:
    """Return one steady case on the grid of ``_transient_frame``, every field in its identity representation."""
    static = _transient_frame().rows.iloc[0]["static_fields"]
    x, y = static["x"], static["y"]
    steady = pd.DataFrame(
        (
            {
                "x": x,
                "y": y,
                "Kxx": np.full_like(x, 1.0e-8),
                "eps_bed": np.full_like(x, 0.4),
                "p": x - y,
                "u": x + 1.0,
                "v": y + 2.0,
                "U": np.hypot(x + 1.0, y + 2.0),
            },
        ),
        index=pd.Index(("case_0001",), name="sample_id"),
    )
    metadata = eda_tables.EDAMetadata(
        task_id="steady_flow",
        task_contract_digest="synthetic-steady-contract",
        field_names=("x", "y", "Kxx", "eps_bed", "p", "u", "v", "U"),
        field_roles={
            "x": "coordinate",
            "y": "coordinate",
            "Kxx": "conditioning",
            "eps_bed": "conditioning",
            "p": "state",
            "u": "state",
            "v": "state",
            "U": "derived_speed",
        },
        field_units={
            "x": "m",
            "y": "m",
            "Kxx": "m^2",
            "eps_bed": "1",
            "p": "Pa",
            "u": "m/s",
            "v": "m/s",
            "U": "m/s",
        },
        field_representations=dict.fromkeys(
            ("Kxx", "eps_bed", "p", "u", "v", "U"),
            "identity",
        ),
    )
    return eda_tables.EDATable(steady, metadata)


def _published_permeabilities(frame: eda_tables.EDATable) -> eda_tables.EDATable:
    """Return a steady table with Kxy that stores the permeabilities like a published Dataset: log₁₀(κxx / 1 m²) and κxy / √(κxx κyy)."""
    rows = frame.rows.copy()
    rows["Kxy"] = pd.Series([0.1 * np.asarray(frame.rows.iloc[0]["x"])], index=frame.rows.index)
    metadata = replace(
        frame.metadata,
        field_names=(*frame.metadata.field_names, "Kxy"),
        field_roles={**(frame.metadata.field_roles or {}), "Kxy": "conditioning"},
        field_units={**frame.metadata.field_units, "Kxx": "1", "Kxy": "1"},
        field_representations={
            **frame.metadata.field_representations,
            "Kxx": "dimensionless_log10_ratio_to_1_m2",
            "Kxy": "dimensionless_cross_component_ratio_to_geometric_mean",
        },
    )
    return eda_tables.EDATable(rows, metadata)


def _cases(frame: eda_tables.EDATable, count: int) -> eda_tables.EDATable:
    """Return ``count`` copies of the one case of ``frame`` as its cases 1 to ``count``."""
    index = pd.Index([f"case_{number:04d}" for number in range(1, count + 1)], name="sample_id")
    return replace(frame, rows=pd.DataFrame([frame.rows.iloc[0].to_dict()] * count, index=index))


def test_mixed_steady_transient_field_union_keeps_compatible_subsets() -> None:
    """Expose transient fields in mixed selection without zero-filled steady data."""
    transient_frame = _transient_frame()
    steady = _steady_frame()
    selected = {"Steady": steady, "Drying": transient_frame}
    resolution = capabilities.resolve_fields(selected, view="spectral")
    assert resolution.fields == (
        "Kxx",
        "eps_bed",
        "p",
        "u",
        "v",
        "U",
        "X_0_db_field",
        "rho_bu_dry",
        "T",
        "phi",
    )
    assert resolution.datasets_by_field["T"] == ("Drying",)
    assert resolution.omitted_by_field["T"] == ("Steady",)
    assert tuple(capabilities.compatible_frames(selected, resolution, "T")) == ("Drying",)


def test_transient_spectra_use_final_valid_stored_state_and_shared_channels() -> None:
    frame = _transient_frame()

    expected_order = (
        "eps_bed",
        "p",
        "u",
        "v",
        "U",
        "X_0_db_field",
        "rho_bu_dry",
        "T",
        "phi",
    )
    for view in ("field_statistics", "spatial_map", "spectral", "state_snapshot"):
        assert capabilities.resolve_fields({"Drying": frame}, view=view).fields == expected_order
    assert tuple(capabilities.field_group(frame, field) for field in expected_order) == (
        "airflow_input",
        "airflow_output",
        "airflow_output",
        "airflow_output",
        "airflow_output",
        "transient_input",
        "transient_input",
        "transient_output",
        "transient_output",
    )
    row = frame.rows.iloc[0]
    np.testing.assert_allclose(
        spectra._field_values(frame, row, "T"),
        row["state_trajectories"]["T"][1] - 273.15,  # the final valid state on its display scale; the mean removal drops the offset
    )
    np.testing.assert_allclose(
        spectra._field_values(frame, row, "U"),
        np.hypot(row["static_fields"]["u"], row["static_fields"]["v"]),
    )


def test_position_resolved_spectral_plot_builds_without_mutating_temperature() -> None:
    """Build 2-3 without drawing and preserve its authoritative stored field."""
    frame = _transient_frame()
    source = np.array(frame.rows.iloc[0]["state_trajectories"]["T"], copy=True)

    figure = spectra.plot_vertical_spectral_case(
        datasets={"Drying · Lentil · ID": frame},
        case_number=1,
        channels=("T",),
    )
    try:
        np.testing.assert_array_equal(
            frame.rows.iloc[0]["state_trajectories"]["T"],
            source,
        )
    finally:
        plt.close(figure)


def test_directional_spectra_carry_their_units_and_keep_one_color_per_dataset() -> None:
    """Power and cumulative energy name their quantity and unit; both lines of a dataset share its color; one legend keys them."""
    label = "Drying · Lentil · ID"
    figure = spectra.plot_directional_spectral_case(
        datasets={label: _transient_frame()}, styles=transient_plots.batch_styles({label: None}), case_number=1, channels=("T", "phi")
    )
    try:
        labels = [axis.get_ylabel() for axis in figure.axes]
        assert any(label.startswith("Mean spectral power") for label in labels)
        assert "Cumulative energy [-]" in labels
        lines = [line for axis in figure.axes for line in axis.get_lines()]
        assert {line.get_color() for line in lines} == {lines[0].get_color()}
        assert len(figure.legends) == 1
    finally:
        plt.close(figure)


def test_directional_frequency_labels_name_k_x_and_k_y_in_the_spectra_and_both_evolution_orientations() -> None:
    """The directional spectra and either spectral-evolution orientation name the frequency of their physical direction, k_y or k_x."""
    label = "Drying · Lentil · ID"
    frame = _transient_frame()
    figure = spectra.plot_directional_spectral_case(
        datasets={label: frame}, styles=transient_plots.batch_styles({label: None}), case_number=1, channels=("T",)
    )
    try:
        labels = {axis.get_xlabel() for axis in figure.axes if axis.get_xlabel()}
        assert {symbol for text in labels for symbol in ("k_y", "k_x") if symbol in text} == {"k_y", "k_x"}  # one frequency per direction
    finally:
        plt.close(figure)
    orientations: tuple[tuple[spectra.SpectralEvolutionOrientation, str, str], ...] = (
        ("cross_stream_along_flow", "k_x", "k_y"),
        ("flow_across_cross_stream", "k_y", "k_x"),
    )
    for orientation, symbol, other in orientations:
        figure = spectra.plot_vertical_spectral_case(datasets={label: frame}, case_number=1, channels=("T",), orientation=orientation)
        try:
            labels = {axis.get_xlabel() for axis in figure.axes if axis.get_xlabel()}
            assert any(symbol in text for text in labels)
            assert not any(other in text for text in labels)
        finally:
            plt.close(figure)


def test_spectral_power_squares_the_displayed_unit_and_row_headers_name_the_quantity_without_unit() -> None:
    """Power reads (°C)² for a temperature and - (never (-)²) for a dimensionless field; the bold row headers carry no unit."""
    label = "Drying · Lentil · ID"
    figure = spectra.plot_isotropic_spectral_case(
        datasets={label: _transient_frame()}, styles=transient_plots.batch_styles({label: None}), case_number=1, channels=("T", "eps_bed")
    )
    try:
        labels = [axis.get_ylabel() for axis in figure.axes if axis.get_ylabel().startswith("Mean spectral power")]
        assert sorted(labels) == ["Mean spectral power [(°C)²]", "Mean spectral power [-]"]
        headers = [text.get_text() for axis in figure.axes for text in axis.texts if text.get_fontweight() == "bold"]
        assert len(headers) == 2
        assert not any("[" in header for header in headers)
    finally:
        plt.close(figure)


def test_a_stored_ratio_header_is_one_formula_of_symbols_with_the_name_outside_it_in_every_label_style() -> None:
    """
    The row headers of the published permeability ratios (``field_display_name``) render as one math formula of symbols in every label style.

    The name and name-and-symbol styles write the field name before the formula, never inside it.
    """
    frame = _published_permeabilities(_steady_frame())
    probe = plt.figure()
    try:
        for style in ("symbol", "name", "name_symbol"):
            field_labels.set_label_style(style)
            for field in ("Kxx", "Kxy"):
                name = field_labels.field_display_metadata(field).name
                header = capabilities.field_display_name(frame, field, mathtext=True)
                probe.text(0.0, 0.5, header)
                parts = header.split("$")
                assert len(parts) == 3  # exactly one formula
                formula = parts[1]
                assert (name in header) == (style != "symbol")
                assert field_labels.field_label(field, mathtext=True, control=True).strip("$") in formula
                assert name not in formula
        probe.canvas.draw()  # renders the header of every style
    finally:
        field_labels.set_label_style("symbol")
        plt.close(probe)


def test_a_summary_counts_the_cases_of_the_datasets_it_draws_and_names_each_when_their_draws_differ() -> None:
    """
    A T-only spectrum over two transient Datasets and a steady one without T counts only the drawn transient cases.

    Their draws differ, so the title names each Dataset with its count; the note gives the drawn of the pre-load membership.
    """
    two, three = _cases(_transient_frame(), 2), _cases(_transient_frame(), 3)
    two = replace(two, metadata=replace(two.metadata, available_case_count=5))  # the membership known before the load, of which the table holds two
    datasets = {"A": two, "B": three, "Steady": _steady_frame()}
    figure = spectra.plot_isotropic_spectral_summary(datasets=datasets, styles=transient_plots.batch_styles(dict.fromkeys(datasets)), channels=("T",))
    try:
        texts = [" ".join(text.get_text().split()) for text in figure.findobj(Text)]
        assert "Isotropic spectra — A: 2 cases, B: 3 cases — final valid stored state" in texts
        assert any(text.startswith("First cases drawn of the eligible ones — A: 2 of 5.") for text in texts)
    finally:
        plt.close(figure)


def _without_phi(frame: eda_tables.EDATable) -> eda_tables.EDATable:
    """Return a copy of ``frame`` that stores only T."""
    row = dict(frame.rows.iloc[0])
    row["state_trajectories"] = {"T": row["state_trajectories"]["T"]}
    metadata = replace(frame.metadata, field_names=("T",), field_categories={**(frame.metadata.field_categories or {}), "dynamic_state": ("T",)})
    return eda_tables.EDATable(pd.DataFrame((row,), index=frame.rows.index), metadata)


def test_directional_colors_are_resolved_once_per_figure_and_batches_differ_in_line_style() -> None:
    """
    A field that one dataset lacks does not shift the others' colors; batches of one material share its color and differ in line style.

    Each direction's power and cumulative energy are two adjacent panels on one frequency range, checked pair by pair.
    """
    full = _transient_frame()
    datasets = {"A": _without_phi(full), "B": full, "C": full}
    figure = spectra.plot_directional_spectral_case(
        datasets=datasets, styles=transient_plots.batch_styles(dict.fromkeys(datasets)), case_number=1, channels=("T", "phi")
    )
    try:
        power = [axis for axis in figure.axes if axis.get_ylabel().startswith("Mean spectral power")]
        colors = [{line.get_label(): line.get_color() for line in axis.get_lines()} for axis in power]
        assert colors[0]["B"] == colors[1]["B"]
        assert colors[0]["C"] == colors[1]["C"]
    finally:
        plt.close(figure)
    styles = transient_plots.batch_styles({"A": "lentil", "B": "lentil"}, roles={"A": "id", "B": "parameter_ood"})
    figure = spectra.plot_directional_spectral_case(datasets={"A": full, "B": full}, styles=styles, case_number=1, channels=("T",))
    try:
        for power_axis, cumulative_axis in (figure.axes[0:2], figure.axes[2:4]):  # the power and cumulative panel of each direction
            assert power_axis.get_xlim() == cumulative_axis.get_xlim()
            power = {line.get_label(): line for line in power_axis.get_lines()}
            assert power["A"].get_color() == power["B"].get_color()
            assert power["A"].get_linestyle() != power["B"].get_linestyle()
            cumulative = cumulative_axis.get_lines()  # A, then B, in the order drawn
            assert [line.get_linestyle() for line in cumulative] == [power["A"].get_linestyle(), power["B"].get_linestyle()]
    finally:
        plt.close(figure)


def test_a_dataset_is_drawn_in_the_style_it_is_given_whatever_the_selection() -> None:
    """The builder never resolves styles from the frames it gets: selecting batch B alone draws it in B's given dashed style."""
    full = _transient_frame()
    datasets = {"A": full, "B": full}
    styles = transient_plots.batch_styles({"A": "lentil", "B": "lentil"}, roles={"B": "parameter_ood"})
    figure = spectra.plot_directional_spectral_case(datasets=datasets, styles=styles, case_number=1, dataset_names=["B"], channels=("T",))
    try:
        lines = {line.get_label(): line.get_linestyle() for axis in figure.axes for line in axis.get_lines()}
        assert lines["B"] == styles["B"].linestyle != "-"
    finally:
        plt.close(figure)


def test_the_bands_of_one_material_take_the_line_style_of_their_median_and_the_key_shows_both() -> None:
    """A Lentil ID and a Lentil parameter-OOD Dataset share the color: each band's edges take its median's line style, keyed for both."""
    datasets = {"A": _cases(_transient_frame(), 2), "B": _cases(_transient_frame(), 2)}
    styles = transient_plots.batch_styles(dict.fromkeys(datasets, "lentil"), roles={"A": "id", "B": "parameter_ood"})
    assert styles["A"].color == styles["B"].color
    assert styles["A"].linestyle != styles["B"].linestyle
    figure = spectra.plot_isotropic_spectral_summary(datasets=datasets, styles=styles, channels=("T",))
    try:
        for axis in figure.axes:  # the power and the cumulative-energy panel: the lower and upper edge of A, then of B, as drawn
            edges = [line for line in axis.get_lines() if line.get_linewidth() == spectra._BAND_EDGE_LINEWIDTH]
            assert [line.get_linestyle() for line in edges] == [styles["A"].linestyle] * 2 + [styles["B"].linestyle] * 2
        (legend,) = figure.legends
        handles = [cast("Line2D", handle) for handle in legend.legend_handles]
        keyed = {text.get_text(): handle.get_linestyle() for text, handle in zip(legend.get_texts(), handles, strict=True)}
        assert keyed == {"A": styles["A"].linestyle, "B": styles["B"].linestyle}
    finally:
        plt.close(figure)


def test_spectral_evolution_row_label_skips_an_unavailable_panel() -> None:
    """A panel of a missing field is axis-off and carries no y label; the row's label stands on the first panel that shows data."""
    full = _transient_frame()
    figure = spectra.plot_vertical_spectral_case(datasets={"A": _without_phi(full), "B": full}, case_number=1, channels=("T", "phi"))
    try:
        assert all(axis.get_ylabel() == "" for axis in figure.axes if not axis.axison)
        row_labels = [axis for axis in figure.axes if axis.axison and axis.get_ylabel() and "power fraction" not in axis.get_ylabel()]
        assert len(row_labels) == 2  # one per field row, though phi is missing in the first column
    finally:
        plt.close(figure)


def test_spectral_evolution_column_title_and_x_label_stand_on_available_panels() -> None:
    """A column whose lowest cell is unavailable still carries its x label, and each column its title, on available panels."""
    full = _transient_frame()
    figure = spectra.plot_vertical_spectral_case(datasets={"A": _without_phi(full), "B": full}, case_number=1, channels=("T", "phi"))
    try:
        shown = [axis for axis in figure.axes if axis.axison]
        assert sum(bool(axis.get_xlabel()) for axis in shown) == 2  # one per dataset column, A's on its only panel
        assert sum(bool(axis.get_title()) for axis in shown) == 2
    finally:
        plt.close(figure)


def test_spectral_evolution_keeps_a_colorbar_per_map_and_names_the_rows_shared_quantity_once_at_the_right() -> None:
    """Every map of the position-resolved spectra keeps its colour bar; the bars of a row share quantity and unit, which the rightmost names."""
    frame = _transient_frame()
    figure = spectra.plot_vertical_spectral_case(datasets={"A": frame, "B": frame}, case_number=1, channels=("T",))
    try:
        bars = [axis for axis in figure.axes if axis.get_label() == "<colorbar>"]
        assert [axis.get_ylabel() for axis in bars] == ["", "Row-normalized power fraction [-]"]
    finally:
        plt.close(figure)
