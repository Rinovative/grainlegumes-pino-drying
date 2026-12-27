"""Render unified boundary tables and transient schedule comparisons.

Responsibilities:
  - Present boundary scalars as Case A, Mean A, Case B, and Mean B, unshaded: a larger value ranks nothing
  - Plot primitive and derived boundary quantities over operation and an early view from 0 h through the startup ramp's
    rejoin, at least the first hour
  - Mark each case's regular output samples apart from its final schedule line, both keyed
  - Derive RH after display-time interpolation and average per-case curves
  - Report unavailable pointwise means when dataset supports differ
  - Draw the inlet profiles that the sampler gives the first test cases of a Dataset plan, in the natural and in the OOD form,
    and the weather, heater rise and inlet air of such cases

Design principles:
  - Cases are solid and dataset means are dashed in the colour of their case, keyed by the case captions; a one-case
    dataset draws no mean; output samples are markers in the colour of their case, keyed with their interval
  - Temperature and humidity ratio remain the only persisted schedule channels
  - Display interpolation never mutates or adds persisted schedule support

This module does NOT:
  - Render single-case schedules or separate case-versus-mean views
  - Modify startup semantics, psychrometric logic, or generation inputs
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from src import datasets, generation
from src.analysis.generation_inputs import generation_input_diagnostics as diagnostics
from src.analysis.presentation import analysis_field_labels as field_labels
from src.analysis.ui import analysis_ui_figure_layout as figure_layout
from src.analysis.ui import tables

from . import generation_input_plot_layout as layout

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    import ipywidgets as widgets
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


_EARLY_OPERATION_END_H = 1.0  # the early view shows at least the first hour
_OUTPUT_SAMPLE_SIZE = 10.0  # marker area in pt², small beside the schedule lines
_SCHEDULE_NOTE = "Lines: the final inlet schedule, linear between its knots; markers: the regular output samples."


def boundary_comparison_table(
    first: diagnostics.GenerationInputDiagnostics,
    mean_a: diagnostics.DatasetDiagnostics,
    second: diagnostics.GenerationInputDiagnostics,
    mean_b: diagnostics.DatasetDiagnostics,
) -> widgets.VBox:
    """Render the exact four-column boundary and scalar-summary table."""
    table = diagnostics.boundary_comparison_table(
        first,
        mean_a,
        second,
        mean_b,
    )
    count_a, count_b = table.metadata.mean_case_counts
    return tables.grouped_styled_dataframes(
        [(name, section.rows) for name, section in diagnostics.grouped_table_sections(table)],
        title=f"Boundary conditions — Mean A n = {count_a}; Mean B n = {count_b}",
        columns=2,
    )


def _plan_test_batch(plan_path: Path, *, cases: int) -> generation.cases.config.GenerationConfig:
    """Return the first ``cases`` points of the test design of a plan's first material."""
    plan = datasets.dataset_plan.load_dataset_plan(plan_path)
    material = next(iter(plan["materials"]))
    authored = datasets.dataset_plan.authored_campaign(plan)
    authored["materials"] = [material]
    authored["sampling"]["designs"] = {material: {"test": cases}}
    (batch,) = generation.cases.config.load_campaign_config(plan_path, authored_value=authored).batches
    return batch


def plan_weather_and_heater(plan_path: Path, *, cases: int = 3) -> Figure:
    """Draw source and inlet temperature, the heater rise and the relative humidity of the first test cases of a plan's first material."""
    batch = _plan_test_batch(plan_path, cases=cases)
    science, service = batch.scientific_values, generation.cases.schedule
    fixed = science["scientific_fixed_values"]
    figure, axes = figure_layout.panel_figure(
        3, cases, panel_in=(layout.FIGURE_LAYOUT.column_width, layout.FIGURE_LAYOUT.schedule_row_height), sharey="row"
    )
    for column, case_index in enumerate(batch.case_indices):
        subseeds = generation.cases.case.case_subseeds(batch, case_index)
        plan = service.generate_schedule(
            generation.cases.sampling.sample_case(batch, case_index).values,
            science.get("schedule_time", science["time"]),
            fixed,
            seeds={name: subseeds[name] for name in service.SCHEDULE_STREAMS},
        )
        hours, inlet, humidity_ratio = plan.values.T
        source = np.asarray(plan.metadata["source_air_temperature_K"])
        for temperature, color, label in ((source, "C0", "Ambient air"), (inlet, "C3", "Inlet air")):
            humidity = service.humidity_ratio_to_relative_humidity(humidity_ratio, temperature, pressure=float(fixed["p_ref"]))
            axes[0][column].plot(hours, temperature - 273.15, color=color, linewidth=layout.FIGURE_LAYOUT.line_width, label=label)
            axes[2][column].plot(hours, 100.0 * humidity, color=color, linewidth=layout.FIGURE_LAYOUT.line_width)
        axes[1][column].plot(hours, inlet - source, color="C3", linewidth=layout.FIGURE_LAYOUT.line_width)
        axes[2][column].set_xlabel("Time [h]")
        figure_layout.set_panel_title(axes[0][column], f"Test point {column}")
    for row, label in enumerate(("Temperature [°C]", "Heating [K]", "Relative humidity [% RH]")):
        axes[row][0].set_ylabel(label)
        for axis in axes[row]:
            axis.grid(alpha=0.24)
    figure_layout.set_figure_title(figure, axes, "Weather, heater and inlet air", note="The heater keeps the humidity ratio of the ambient air.")
    figure_layout.add_legend(figure, axes, *axes[0][0].get_legend_handles_labels())
    return figure


def plan_inlet_profiles(plan_path: Path, *, cases: int = 4) -> Figure:
    """Draw the inlet profiles of the first test cases of a plan's first material beside their sawtooth twins, over the mean pressure."""
    batch = _plan_test_batch(plan_path, cases=cases)
    figure, axes = figure_layout.panel_figure(
        1, 2, panel_in=(layout.FIGURE_LAYOUT.column_width, layout.FIGURE_LAYOUT.schedule_row_height), sharey="row"
    )
    for axis, form, title in zip(axes[0], ("random", "sawtooth"), ("Natural: smooth random profile", "Parameter OOD: sawtooth"), strict=True):
        for case_index in batch.case_indices:
            values = generation.cases.sampling.sample_case(batch, case_index).values | {"pressure_bc.form": form}
            seed = generation.cases.case.case_subseeds(batch, case_index)["inlet"]
            nodes, row = generation.cases.fields.inlet_profile(batch.scientific_values["grid"], values, seed=seed)
            label = f"Test point {case_index - 1}: {values['pressure_bc.steepness']:.2f} 1/m"
            axis.plot(nodes, row / np.mean(row), linewidth=layout.FIGURE_LAYOUT.line_width, label=label)
        axis.set_xlabel("x [m]")
        axis.grid(alpha=0.24)
        figure_layout.set_panel_title(axis, title)
    axes[0][0].set_ylabel("Inlet pressure over its mean [-]")
    figure_layout.set_figure_title(figure, axes, "Inlet profiles", note="A twin keeps the steepness and the tilt of its test point.")
    figure_layout.add_legend(figure, axes, *axes[0][0].get_legend_handles_labels())
    return figure


def _schedule_axes() -> tuple[Figure, np.ndarray]:
    """Create three channel rows with operating and early-view columns of equal panels."""
    return figure_layout.panel_figure(3, 2, panel_in=(layout.FIGURE_LAYOUT.column_width, layout.FIGURE_LAYOUT.schedule_row_height))


def _early_operation_ticks(end_h: float, *supports: Iterable[float]) -> tuple[float, ...]:
    """Return the exact schedule support ticks of the early view up to ``end_h`` in display minutes."""
    return tuple(sorted({60.0 * float(value) for support in supports for value in support if 0.0 <= float(value) <= end_h}))


def _matching_startup_duration(
    first: diagnostics.GenerationInputDiagnostics,
    second: diagnostics.GenerationInputDiagnostics,
) -> float:
    """Return the startup-ramp duration that both schedules must share."""
    first_h, second_h = (diagnostics.transient_evidence(record)[3].duration_h for record in (first, second))
    if first_h != second_h:
        msg = f"Compared transient schedules have different startup ramps: A={first_h:g} h, B={second_h:g} h."
        raise ValueError(msg)
    return first_h


def _display_times(schedule: np.ndarray, operating_start_h: float, early_end_h: float | None) -> np.ndarray:
    """Return display-only times without mutating primitive support: each minute up to ``early_end_h``, else the operating knots."""
    if early_end_h is not None:
        return np.linspace(0.0, early_end_h, round(60.0 * early_end_h) + 1, dtype=np.float64)
    return np.asarray(schedule[schedule[:, 0] >= operating_start_h, 0], dtype=np.float64)


def _plot_schedule(
    axis: Axes,
    values: np.ndarray,
    *,
    column: int,
    name: str,
    unit: str,
    early_operation: bool,
    color: str,
    linestyle: str | None,
    label: str,
) -> None:
    """Plot one evaluated primitive-or-derived boundary curve, or without a line style its samples as markers."""
    times = 60.0 * values[:, 0] if early_operation else values[:, 0]
    shown = diagnostics.display_value(name, values[:, column], unit)
    if linestyle is None:  # behind the lines (zorder 2), so a dense operating band of samples never hides them
        axis.scatter(times, shown, s=_OUTPUT_SAMPLE_SIZE, color=color, zorder=1.8, label=label)
        return
    axis.plot(times, shown, color=color, linestyle=linestyle, linewidth=layout.FIGURE_LAYOUT.line_width, label=label)


def schedule_comparison(
    first: diagnostics.GenerationInputDiagnostics,
    mean_a: diagnostics.DatasetDiagnostics,
    second: diagnostics.GenerationInputDiagnostics,
    mean_b: diagnostics.DatasetDiagnostics,
    *,
    same_dataset: bool,
) -> Figure:
    """
    Plot primitive boundaries and derived inlet RH for cases and datasets.

    Temperature and humidity ratio are interpolated piecewise-linearly at every
    display time. Relative humidity is then derived per case. Dataset RH means
    average those per-case nonlinear curves. The mean of a one-case dataset is
    that case's own curve, so it is neither drawn nor keyed. Each case's regular
    output samples are markers apart from its schedule line. The early view runs
    from 0 h to the first whole hour at or after the startup ramp's rejoin.
    """
    first_schedule = diagnostics.transient_evidence(first)[0]
    second_schedule = diagnostics.transient_evidence(second)[0]
    operating_start_h = _matching_startup_duration(first, second)
    early_end_h = max(_EARLY_OPERATION_END_H, float(math.ceil(operating_start_h)))
    samples = {
        role: diagnostics.case_boundary_schedule(record, diagnostics.transient_evidence(record)[2][:, 0])
        for role, record in (("A", first), ("B", second))
    }
    sample_labels = {role: f"Output samples ({role}), every {values[1, 0] - values[0, 0]:g} h" for role, values in samples.items()}
    figure, axes = _schedule_axes()
    channel_contract = (
        (1, "T_in_bc", "K"),
        (2, "omega_in_bc", "kg/kg"),
        (3, "phi_in_bc", "1"),
    )
    schedule_mean_a = mean_a.schedule_mean if mean_a.case_count > 1 else None
    schedule_mean_b = mean_b.schedule_mean if not same_dataset and mean_b.case_count > 1 else None

    color_a, color_b = layout.case_colors(mean_a, mean_b)
    caption_a, caption_b = layout.case_caption(first, mean_a, "A"), layout.case_caption(second, mean_b, "B")

    supports = [schedule[:, 0] for schedule in (first_schedule, second_schedule, schedule_mean_a, schedule_mean_b) if schedule is not None]
    early_operation_ticks = _early_operation_ticks(early_end_h, *supports)

    for axis_pair, early_operation in ((0, False), (1, True)):
        end_h = early_end_h if early_operation else None
        first_times = _display_times(first_schedule, operating_start_h, end_h)
        second_times = _display_times(second_schedule, operating_start_h, end_h)
        shown = {
            role: values[values[:, 0] <= early_end_h] if early_operation else values[values[:, 0] >= operating_start_h]
            for role, values in samples.items()
        }
        first_values = diagnostics.case_boundary_schedule(first, first_times)
        second_values = diagnostics.case_boundary_schedule(second, second_times)
        mean_a_values = (
            None
            if schedule_mean_a is None
            else diagnostics.dataset_boundary_schedule(mean_a, _display_times(schedule_mean_a, operating_start_h, end_h))
        )
        mean_b_values = (
            None
            if schedule_mean_b is None
            else diagnostics.dataset_boundary_schedule(mean_b, _display_times(schedule_mean_b, operating_start_h, end_h))
        )
        for row, (column, name, unit) in enumerate(channel_contract):
            axis = axes[row][axis_pair]
            _plot_schedule(
                axis,
                first_values,
                column=column,
                name=name,
                unit=unit,
                early_operation=early_operation,
                color=color_a,
                linestyle="-",
                label=caption_a,
            )
            if mean_a_values is not None:
                mean_label = f"Dataset mean, n = {mean_a.case_count}" if same_dataset else f"Mean A, n = {mean_a.case_count}"
                _plot_schedule(
                    axis,
                    mean_a_values,
                    column=column,
                    name=name,
                    unit=unit,
                    early_operation=early_operation,
                    color=(layout.DATASET_MEAN_COLOR if same_dataset else color_a),
                    linestyle="--",
                    label=mean_label,
                )
            _plot_schedule(
                axis,
                second_values,
                column=column,
                name=name,
                unit=unit,
                early_operation=early_operation,
                color=color_b,
                linestyle="-",
                label=caption_b,
            )
            if mean_b_values is not None:
                _plot_schedule(
                    axis,
                    mean_b_values,
                    column=column,
                    name=name,
                    unit=unit,
                    early_operation=early_operation,
                    color=color_b,
                    linestyle="--",
                    label=f"Mean B, n = {mean_b.case_count}",
                )
            for role, color in (("A", color_a), ("B", color_b)):
                _plot_schedule(
                    axis,
                    shown[role],
                    column=column,
                    name=name,
                    unit=unit,
                    early_operation=early_operation,
                    color=color,
                    linestyle=None,
                    label=sample_labels[role],
                )
            if axis_pair == 0:  # both columns show the same channel, so its label stands once per row
                axis.set_ylabel(f"{field_labels.field_label(name, mathtext=True)} [{diagnostics.display_unit(name, unit)}]")
            axis.grid(alpha=0.24)

    for row in range(3):
        axes[row][1].set_xlim(0.0, 60.0 * early_end_h)
        axes[row][1].set_xticks(early_operation_ticks)

    figure_layout.set_panel_title(axes[0][0], f"Operating schedule: {60.0 * operating_start_h:g} min onward")
    figure_layout.set_panel_title(axes[0][1], f"Startup and early operation: 0-{60.0 * early_end_h:g} min")
    axes[-1][0].set_xlabel("Time [h]")
    axes[-1][1].set_xlabel("Time [min]")

    notes = [_SCHEDULE_NOTE]
    if mean_a.schedule_mean_unavailable is not None:
        notes.append(f"Mean A: {mean_a.schedule_mean_unavailable}")
    if not same_dataset and mean_b.schedule_mean_unavailable is not None:
        notes.append(f"Mean B: {mean_b.schedule_mean_unavailable}")
    figure_layout.set_figure_title(
        figure,
        axes,
        f"Transient schedules — Case {first.case.case_index} (A) vs Case {second.case.case_index} (B)",  # the key names material and regime
        note="\n".join(notes),
    )
    handles, legend_labels = axes[0][0].get_legend_handles_labels()
    figure_layout.add_legend(figure, axes, handles, legend_labels)
    return figure
