"""Durable input-dataset, mean, table, schedule, map, and panel contracts.

Responsibilities:
  - Check input catalogs, scientific means, tables, schedules, panels, superseded renders, and the panel's own export
  - Check that a changed input store is excluded, and that two campaigns of one scientific configuration stay two datasets
  - Check that campaign outcomes carry their sampled parameters into the failures-by-parameter figure
  - Check that a point-list campaign's outcomes carry their own label and count in no Sobol design size
  - Check that the A/B comparison maps stand on the common map grid with a lower band
  - Check that a one-case dataset draws no schedule mean and that the schedule title writes the cases as its key does
  - Check that the schedule figure marks the regular output samples apart from the schedule line through its knots, that
    its startup view runs through a later ramp rejoin, and that display curves evaluate the output samples' schedule function

Design principles:
  - Selected dataset identity and exact support govern shared controls and aggregates

This module does NOT:
  - Generate production input campaigns or mutate authoritative fields
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import BoundaryNorm
from matplotlib.figure import Figure
from matplotlib.text import Text
from support.generation_fixtures import lentil_generation_config

from src import domain, generation
from src.analysis import generation_inputs
from src.analysis.generation_inputs import generation_input_controls as input_controls
from src.analysis.generation_inputs import generation_input_panel as panel
from src.analysis.generation_inputs import generation_input_sources as sources
from src.analysis.ui import analysis_ui_controls as ui_controls
from src.analysis.ui import analysis_ui_notebook as ui_notebook
from src.analysis.ui import analysis_ui_panel as ui_panel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

type ProfileRecords = dict[
    str, tuple[generation_inputs.diagnostics.GenerationInputDiagnostics, generation_inputs.diagnostics.GenerationInputDiagnostics]
]


def _mutable(value: Any) -> Any:
    """Return an independent copy of a read-only admitted payload with plain mappings and lists, tuples kept, for a test to edit."""
    if isinstance(value, Mapping):
        return {key: _mutable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_mutable(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_mutable(item) for item in value)
    return value


def _with_quarter_hour_output(case: Any) -> generation_inputs.diagnostics.GenerationInputDiagnostics:
    """Return the diagnostics of ``case`` with a 0.25 h output grid of its own beside the schedule knots."""
    payload = _mutable(case.payload)
    handoff = payload["schedule_diagnostics"]["boundary_handoff"]
    handoff["regular_output_time_policy"] = generation.cases.schedule.SEPARATE_OUTPUT_TIME_POLICY
    handoff["regular_output_grid"] = {"start_h": 0.0, "stop_h": 2.0, "interval_h": 0.25, "node_count": 9}
    return generation_inputs.diagnostics.build_case_diagnostics(replace(case, payload=payload))


def test_input_batch_merging_uses_all_unique_cases(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Merge bounded requests and make every canonical case contribute."""
    storage = tmp_path / "overlap-storage"
    config = lentil_generation_config(generation_config_factory, "transient_drying", storage_root=storage)
    for case_start in (1, 2):
        generation.cases.input_generation.generate_input_cases(config, 2, case_start=case_start, storage_root=storage)
    discovery = generation.cases.admission.discover_input_batches(storage)
    catalog = generation_inputs.sources.GenerationInputDatasetCatalog(generation.cases.admission.InputSourceDiscovery(tuple(discovery.sources), ()))

    assert len(catalog.datasets) == 1
    dataset = catalog.datasets[0]
    assert [reference.case_index for reference in dataset.cases] == [1, 2, 3]
    assert len({reference.case_input_id for reference in dataset.cases}) == 3
    assert dataset.source.source_kind == "input_generated"
    summary = catalog.dataset_diagnostics(generation_inputs.sources.dataset_key(dataset))
    assert summary.case_count == 3
    expected_parameter = np.mean([float(record.case.payload["sampled_values"]["T_init"]) for record in summary.records])
    assert summary.parameter_means["T_init"] == pytest.approx(expected_parameter)
    expected_field_mean = np.mean([np.mean(record.fields["eps_bed"]) for record in summary.records])
    assert summary.field_summary_means[("eps_bed", "mean")] == pytest.approx(expected_field_mean)


def test_dataset_contexts_preserve_separate_scientific_means(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """Keep distinct admitted datasets and their scientific means separate."""
    source_dataset, second_dataset = tuple(dataset for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying")
    source = dataset_catalog.dataset_diagnostics(generation_inputs.sources.dataset_key(source_dataset))
    second = dataset_catalog.dataset_diagnostics(generation_inputs.sources.dataset_key(second_dataset))
    assert source.batch_id != second.batch_id
    context = generation_inputs.diagnostics.case_context_table(source.records[0], source, second.records[0], second)
    assert tuple(context.loc["Campaign purpose"]) == ("Source Generation",) * 2  # display names; identities and storage names stay exact
    assert tuple(context.loc["Batch storage name"]) == (source.batch_storage_name, second.batch_storage_name)


def test_corrupt_manifested_adapter_is_excluded_from_discovery(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Exclude a canonical source after its stored input container changes."""
    storage = tmp_path / "conflict-storage"
    config = lentil_generation_config(generation_config_factory, "steady_flow", storage_root=storage)
    generation.cases.input_generation.generate_input_cases(config, 2, storage_root=storage)
    reference = generation.cases.admission.discover_input_batches(storage).sources[0].cases[0]
    store_path = reference.case_directory / "inputs.h5"
    store_path.write_bytes(store_path.read_bytes() + b"\n")

    discovery = generation.cases.admission.discover_input_batches(storage)
    catalog = generation_inputs.sources.GenerationInputDatasetCatalog(discovery)

    assert discovery.sources == ()
    assert len(discovery.issues) == 1
    assert "store hash or size" in discovery.issues[0].message
    assert catalog.datasets == ()


def test_two_campaigns_of_one_scientific_configuration_are_two_datasets_with_distinct_labels(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """A second campaign with the same batch identity and case inputs opens as its own dataset instead of blocking the catalog."""
    source = dataset_catalog.datasets[0].source
    prefix, task, _campaign, *batch = source.batch_storage_name.split("~")
    other = replace(source, source_id="input-" + "f" * 24, batch_storage_name="~".join((prefix, task, "other_campaign", *batch)))
    catalog = generation_inputs.sources.GenerationInputDatasetCatalog(generation.cases.admission.InputSourceDiscovery((source, other), ()))

    options = catalog.dataset_options()
    assert [catalog.dataset(key).source for _label, key in options] == [source, other]
    assert len({label for label, _key in options}) == 2


def test_case_diagnostics_preserve_canonical_permeability_and_sorption(profile_records: ProfileRecords) -> None:
    """Keep canonical per-case nonlinear derivations and exact schedules."""
    steady = profile_records["steady_flow"][0]
    transient = profile_records["transient_drying"][0]
    for record in (steady, transient):
        principal = domain.permeability.symmetric_tensor_diagnostics(record.fields["Kxx"], record.fields["Kxy"], record.fields["Kyy"])
        np.testing.assert_allclose(record.fields["K_min"], principal.minimum_principal)
        np.testing.assert_allclose(record.fields["K_max"], principal.maximum_principal)
        np.testing.assert_allclose(record.fields["K_anisotropy"], principal.anisotropy_ratio)
        assert record.fields["K_min"].flags.writeable is False

    assert steady.schedule is None
    schedule, canonical, output, startup = generation_inputs.diagnostics.transient_evidence(transient)
    expected_support = np.concatenate((generation.cases.schedule.ramp_times(startup.duration_h), canonical[1:, 0]))
    assert startup.t_end_h == startup.duration_h
    np.testing.assert_array_equal(schedule[:, 0], expected_support)
    assert schedule.shape[1] == 3
    assert schedule[0, 0] == 0.0
    assert np.all(np.diff(schedule[:, 0]) > 0.0)
    # The output samples are the ramped COMSOL schedule at the output times: its start, then the knots after the ramp.
    np.testing.assert_array_equal(output[:, 0], canonical[:, 0])
    np.testing.assert_array_equal(output[0], schedule[0])
    np.testing.assert_array_equal(output[1:], canonical[1:])
    expected_phi = domain.moisture.oswin_equilibrium_relative_humidity(
        transient.fields["X_0_db_field"],
        transient.case.payload["sampled_values"]["T_init"],
        a_osw=transient.scalars["A_osw"],
        b_osw=transient.scalars["B_osw"],
        c_osw=transient.scalars["C_osw"],
    )
    np.testing.assert_allclose(transient.fields["phi_eq"], expected_phi)


def test_quarter_hour_output_samples_the_ramped_schedule_between_its_knots(profile_records: ProfileRecords) -> None:
    """A 0.25 h output grid over the knots gives its own samples; the knot rows and the ramped COMSOL table stay separate."""
    transient = profile_records["transient_drying"][0]
    record = _with_quarter_hour_output(transient.case)
    schedule, canonical, output, startup = generation_inputs.diagnostics.transient_evidence(record)
    np.testing.assert_array_equal(output[:, 0], np.arange(9) * 0.25)
    np.testing.assert_array_equal(canonical, transient.canonical_schedule)
    # Output samples between the rejoin node and the next knot lie on that segment of the ramped table, not on a knot row.
    rejoin = int(np.flatnonzero(schedule[:, 0] == startup.duration_h)[0])
    first, last = schedule[rejoin], schedule[rejoin + 1]
    inside = output[(output[:, 0] > first[0]) & (output[:, 0] < last[0])]
    assert inside.size, "the test needs an output time between the rejoin node and the next knot"
    fraction = (inside[:, :1] - first[0]) / (last[0] - first[0])
    np.testing.assert_allclose(inside[:, 1:], first[1:] + fraction * (last[1:] - first[1:]), rtol=1e-12)
    np.testing.assert_array_equal(output[0], schedule[0])


def test_display_curves_evaluate_the_schedule_function_of_the_output_samples(profile_records: ProfileRecords) -> None:
    """The display evaluates the schedule function of the output samples, its support tolerance included; RH derives from its primitives."""
    record = profile_records["transient_drying"][0]
    schedule, _canonical, output, _startup = generation_inputs.diagnostics.transient_evidence(record)
    pressure = next(float(entry["value"]) for entry in record.case.payload["stationary_fixed_values"] if entry["name"] == "p_ref")
    displayed = generation_inputs.diagnostics.case_boundary_schedule(record, output[:, 0])
    np.testing.assert_array_equal(displayed[:, :3], output)
    relative_humidity = generation.cases.schedule.humidity_ratio_to_relative_humidity(output[:, 2], output[:, 1], pressure=pressure)
    np.testing.assert_allclose(displayed[:, 3], relative_humidity, rtol=1e-12)
    # A query within the shared time tolerance after the last node lies inside the support, as it does for the output samples.
    edge = generation_inputs.diagnostics.case_boundary_schedule(record, np.array([schedule[-1, 0] + 0.5 * domain.time_axis.TIME_TOLERANCE_H]))
    np.testing.assert_array_equal(edge[0, 1:3], schedule[-1, 1:])


def test_dataset_schedule_mean_requires_exact_persisted_support(profile_records: ProfileRecords) -> None:
    """Average channels directly and never resample differing supports."""
    first, second = profile_records["transient_drying"]
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    assert summary.schedule_mean is not None
    assert first.schedule is not None
    assert second.schedule is not None
    np.testing.assert_array_equal(summary.schedule_mean[:, 0], first.schedule[:, 0])
    np.testing.assert_allclose(summary.schedule_mean[:, 1:], (first.schedule[:, 1:] + second.schedule[:, 1:]) / 2.0)

    changed = np.array(second.schedule, copy=True)
    changed[1, 0] += 1.0e-6
    unavailable = generation_inputs.diagnostics.build_dataset_diagnostics((first, replace(second, schedule=changed)))
    assert unavailable.schedule_mean is None
    assert "supports differ exactly" in cast("str", unavailable.schedule_mean_unavailable)


def test_grouped_tables_preserve_raw_values(profile_records: ProfileRecords) -> None:
    """Keep exact four-value rows while grouping them."""
    first, second = profile_records["transient_drying"]
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    _pressure_x, pressure_values = generation_inputs.diagnostics.inlet_pressure_boundary(first)
    pressure_statistics = generation_inputs.diagnostics.field_statistics(first).loc["p_in_bc"]
    assert float(cast("Any", pressure_statistics["min"])) == pytest.approx(float(np.min(pressure_values)))
    assert float(cast("Any", pressure_statistics["mean"])) == pytest.approx(float(np.mean(pressure_values)))
    assert float(cast("Any", pressure_statistics["min"])) > 0.0
    porosity = first.fields["eps_bed"]
    deviations = porosity - porosity.mean()
    assert float(cast("Any", generation_inputs.diagnostics.field_statistics(first).loc["eps_bed", "std"])) == pytest.approx(
        np.sqrt(np.sum(deviations**2) / porosity.size)  # the population value of the field, not the sample value
    )
    parameter_table = generation_inputs.diagnostics.parameter_comparison_table(first, summary, second, summary)
    field_table = generation_inputs.diagnostics.field_summary_comparison_table(first, summary, second, summary)
    boundary_table = generation_inputs.diagnostics.boundary_comparison_table(first, summary, second, summary)
    for table in (parameter_table, field_table, boundary_table):
        assert tuple(table.rows.columns) == ("Case A", "Mean A", "Case B", "Mean B")
        assert table.metadata.mean_case_counts == (summary.case_count, summary.case_count)
        assert isinstance(table.rows.index, pd.MultiIndex)
        assert tuple(table.rows.index.names[:2]) == ("Section", "Category")
        sections = generation_inputs.diagnostics.grouped_table_sections(table)
        assert [name for name, _section in sections] == ["Airflow", "Drying"]
        assert all(section.metadata is table.metadata for _name, section in sections)  # every section shares the record of its table
        assert all("[" in label and label.endswith("]") for label in table.rows.index.get_level_values(-1))

    drying_parameters = dict(generation_inputs.diagnostics.grouped_table_sections(parameter_table))["Drying"]
    heating = drying_parameters.rows.loc[("Weather and heater", "Mean heater rise [K]")]
    values = [record.case.payload["sampled_values"]["heater.rise_mean"] for record in (first, second)]
    assert np.asarray(heating).tolist() == pytest.approx([values[0], np.mean(values), values[1], np.mean(values)])


def test_shared_selection_synchronizes_controls_and_preserves_local_state(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """Synchronize canonical A/B values while preserving view-local state."""
    source_key = generation_inputs.sources.dataset_key(
        next(dataset for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying" and len(dataset.cases) == 3)
    )
    resolution = generation_inputs.selection.resolve_generation_input_selection(
        dataset_catalog, preferred_dataset_key=source_key, preferred_case_index=1
    )
    state = generation_inputs.selection.GenerationInputSelectionState(dataset_catalog, initial_selection=resolution.selection)
    first, second = (input_controls.PairCaseControls(dataset_catalog, selection_state=state, include_scale_lock=True) for _ in range(2))
    callbacks = [0, 0]
    first.set_callback(lambda: callbacks.__setitem__(0, callbacks[0] + 1))
    second.set_callback(lambda: callbacks.__setitem__(1, callbacks[1] + 1))

    first.case_a.field.value = 3

    assert state.selection.case_a_key == dataset_catalog.case_options(source_key)[2][1]
    assert second.case_a.value == 3
    assert callbacks == [1, 1]
    assert first.scale_lock is not None
    assert second.scale_lock is not None
    first.scale_lock.value = True
    assert first.selected_comparison().lock_scale is True
    assert second.selected_comparison().lock_scale is False
    assert callbacks == [2, 1]
    callbacks[:] = [0, 0]

    first.case_b.field.value = 3
    assert callbacks == [1, 1]
    second_key = next(
        key
        for key in (
            generation_inputs.sources.dataset_key(dataset) for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying"
        )
        if key != source_key
    )
    second.dataset_b.select([second_key])

    assert state.selection.dataset_b_key == second_key
    assert first.dataset_b.selected() == (second_key,)
    assert first.case_b.value == second.case_b.value == 1
    assert callbacks == [2, 2]

    first.case_a.field.value = 99

    assert first.case_a.value == 3
    assert "99" in first.status.text
    assert state.selection.case_a_key == dataset_catalog.case_options(source_key)[2][1]

    steady_key = next(key for key in map(generation_inputs.sources.dataset_key, dataset_catalog.datasets) if key[0] == "steady_flow")
    first.dataset_a.select([steady_key])

    assert state.selection.dataset_a_key == steady_key
    assert first.dataset_b.selected() == (steady_key,)
    assert {cast("tuple[str, ...]", key)[0] for key in first.dataset_b.boxes} == {"steady_flow"}
    assert second.dataset_b.selected() == (steady_key,)


def test_selection_defaults_reconcile_sparse_and_single_case_datasets(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """Use canonical order and next admitted cases without dense assumptions."""
    source_dataset = next(dataset for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying" and len(dataset.cases) == 3)
    source = source_dataset.source
    resolve = generation_inputs.selection.resolve_generation_input_selection

    def catalog_of(*cases: Any) -> generation_inputs.sources.GenerationInputDatasetCatalog:
        return generation_inputs.sources.GenerationInputDatasetCatalog(
            generation.cases.admission.InputSourceDiscovery((replace(source, cases=cases),), ())
        )

    sparse_catalog = catalog_of(source.cases[0], source.cases[2])
    sparse_key = generation_inputs.sources.dataset_key(sparse_catalog.datasets[0])
    resolved = resolve(sparse_catalog, preferred_dataset_key=sparse_key, preferred_case_index=1)
    assert sparse_catalog.reference(resolved.selection.case_a_key).case_index == 1
    assert sparse_catalog.reference(resolved.selection.case_b_key).case_index == 3

    missing_case = resolve(sparse_catalog, preferred_dataset_key=sparse_key, preferred_case_index=2)
    assert sparse_catalog.reference(missing_case.selection.case_a_key).case_index == 1
    assert len(missing_case.issues) == 1

    one = resolve(catalog_of(source.cases[0])).selection
    assert one.case_b_key == one.case_a_key

    missing_dataset = resolve(dataset_catalog, preferred_dataset_key=("transient_drying", "e" * 64))  # falls back within its profile
    assert missing_dataset.selection.dataset_a_key == next(
        generation_inputs.sources.dataset_key(dataset) for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying"
    )
    assert len(missing_dataset.issues) == 1


def test_workspace_composes_catalog_summary_naming_defaults_and_panel(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Compose admitted owners and initialize the panel from catalog order."""
    captured: dict[str, Any] = {}
    panel_widget = widgets.VBox()
    issue = generation.cases.admission.InputDiscoveryIssue("input-rejected", tmp_path / "rejected", "manifest source identity mismatch")
    catalog_with_issue = generation_inputs.sources.GenerationInputDatasetCatalog(
        generation.cases.admission.InputSourceDiscovery(tuple(dataset.source for dataset in dataset_catalog.datasets), (issue,))
    )

    monkeypatch.setattr(
        generation_inputs.workspace.sources,
        "discover_generation_input_datasets",
        lambda *, storage_root, **_kwargs: catalog_with_issue if storage_root == tmp_path else pytest.fail("wrong storage root"),
    )

    def build_panel(**kwargs: Any) -> widgets.VBox:
        captured.update(kwargs)
        return panel_widget

    monkeypatch.setattr(generation_inputs.workspace.panel, "build_generation_input_eda_panel", build_panel)

    result = generation_inputs.workspace.prepare_generation_input_eda_workspace(storage_root=tmp_path, title="Input workspace")

    assert result.summary_text
    assert result.panel is panel_widget
    state = cast("generation_inputs.selection.GenerationInputSelectionState", captured["selection_state"])
    first_key = generation_inputs.sources.dataset_key(catalog_with_issue.datasets[0])
    assert state.selection.dataset_a_key == first_key
    assert state.selection.dataset_b_key == first_key
    assert state.selection.case_a_key == catalog_with_issue.case_options(first_key)[0][1]
    assert state.selection.case_b_key == catalog_with_issue.case_options(first_key)[1][1]
    assert captured["datasets"] is catalog_with_issue
    assert captured["title"] == "Input workspace"


def test_workspace_empty_catalog_is_actionable_and_does_not_build_panel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An empty admitted catalog gives a summary and no panel."""
    issue = generation.cases.admission.InputDiscoveryIssue("input-invalid", tmp_path / "invalid", "manifest identity mismatch")
    catalog = generation_inputs.sources.GenerationInputDatasetCatalog(generation.cases.admission.InputSourceDiscovery((), (issue,)))
    monkeypatch.setattr(
        generation_inputs.workspace.sources,
        "discover_generation_input_datasets",
        lambda *, storage_root, **_kwargs: catalog if storage_root == tmp_path else pytest.fail("wrong storage root"),
    )
    monkeypatch.setattr(
        generation_inputs.workspace.panel,
        "build_generation_input_eda_panel",
        lambda **_kwargs: pytest.fail("empty catalog constructed an interactive panel"),
    )

    result = generation_inputs.workspace.prepare_generation_input_eda_workspace(storage_root=tmp_path)

    assert result.panel is None
    assert result.summary_text


def test_notebook_executes_workspace_without_input_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute the notebook workflow without generating canonical inputs."""
    shown: list[object] = []

    def reject_generation(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("notebook invoked canonical input generation")

    monkeypatch.setattr(generation.cases.input_generation, "run_campaign_input_generation", reject_generation)
    monkeypatch.setattr("IPython.display.display", shown.append)

    notebook = json.loads(Path("notebooks/01_eda_generation_inputs.ipynb").read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", ())) for cell in notebook["cells"] if cell["cell_type"] == "code")
    namespace: dict[str, Any] = {}
    exec(compile(source, "01_eda_generation_inputs.ipynb", "exec"), namespace)  # noqa: S102

    assert isinstance(namespace["workspace"], generation_inputs.workspace.GenerationInputEDAWorkspace)
    expected_panel = namespace["workspace"].panel
    assert expected_panel is None or expected_panel in shown


def _map_norm_for_values(figure: Figure, expected: np.ndarray) -> object:
    """Return the normalization attached to one semantically matched map."""
    matches = []
    for axis in figure.axes:
        if axis.get_aspect() != 1.0 or not axis.collections:  # only map axes have the physical equal aspect
            continue
        collection = axis.collections[0]
        values = np.asarray(collection.get_array())
        if values.size == expected.size and np.allclose(values.reshape(expected.shape), expected):
            matches.append(collection.norm)
    assert matches
    return matches[0]


def _figure_has_line(figure: Figure, expected_x: np.ndarray, expected_y: np.ndarray) -> bool:
    """Return whether a figure contains one exact semantic data series."""
    return any(
        np.array_equal(np.asarray(line.get_xdata()), expected_x) and np.allclose(np.asarray(line.get_ydata()), expected_y)
        for axis in figure.axes
        for line in axis.lines
    )


def test_basic_spatial_preserves_fields_pressure_and_scale_semantics(profile_records: ProfileRecords) -> None:
    """Render exact fields, differences, pressure support, and scale policy."""
    first, second = profile_records["steady_flow"]
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    default, locked = (
        generation_inputs.plots.spatial.basic_comparison(first, summary, second, summary, lock_scale=lock_scale) for lock_scale in (False, True)
    )
    assert isinstance(default, Figure)
    assert isinstance(locked, Figure)
    try:
        first_field = first.fields["eps_bed"]
        second_field = second.fields["eps_bed"]
        assert _map_norm_for_values(default, first_field) is not _map_norm_for_values(default, second_field)
        assert _map_norm_for_values(locked, first_field) is _map_norm_for_values(locked, second_field)
        difference_norm = _map_norm_for_values(default, second_field - first_field)
        assert isinstance(difference_norm, BoundaryNorm)
        assert difference_norm.Ncmap == len(difference_norm.boundaries) - 1
        assert difference_norm.Ncmap in {9, 11, 13}  # an odd count of round signed bands
        assert difference_norm.vmin is not None
        assert difference_norm.vmax is not None
        assert difference_norm.vmin == -difference_norm.vmax

        first_x, first_pressure = generation_inputs.diagnostics.inlet_pressure_boundary(first)
        second_x, second_pressure = generation_inputs.diagnostics.inlet_pressure_boundary(second)
        assert _figure_has_line(default, first_x, first_pressure)
        assert _figure_has_line(default, second_x, second_pressure)
        mean_pressure = np.mean(np.stack((first_pressure, second_pressure)), axis=0)
        assert _figure_has_line(default, first_x, mean_pressure)
    finally:
        plt.close(default)
        plt.close(locked)


def test_permeability_and_moisture_plots_preserve_scientific_values(profile_records: ProfileRecords) -> None:
    """Render each composite from exact fields and nonlinear RH summaries."""
    plots = generation_inputs.plots
    for profile, draw, quantities in (
        ("steady_flow", plots.permeability.tensor_comparison, plots.permeability.TENSOR_FIELDS),
        ("steady_flow", plots.permeability.derived_comparison, plots.permeability.DERIVED_FIELDS),
        ("transient_drying", plots.moisture.moisture_comparison, generation_inputs.diagnostics.MOISTURE_FIELD_NAMES),
    ):
        first, second = profile_records[profile]
        mean = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
        figure = draw(first, mean, second, mean, lock_scale=False)
        assert isinstance(figure, Figure)
        try:
            for quantity in quantities:
                # Relative humidity maps and their differences show in % RH and pp; other fields keep their values.
                percent = 100.0 if quantity == "phi_eq" else 1.0
                for values in (first.fields[quantity], second.fields[quantity], second.fields[quantity] - first.fields[quantity]):
                    _map_norm_for_values(figure, percent * values)
        finally:
            plt.close(figure)

    first, second = profile_records["transient_drying"]
    mean = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    statistics = generation_inputs.diagnostics.field_statistics(first).loc["phi_eq"]
    humidity = generation_inputs.diagnostics.transient_evidence(first)[3].variables["phi_in_bc"]
    of_case = (statistics["q05"], statistics["median"], statistics["q95"], humidity.start, humidity.end)
    of_mean = (
        *(mean.field_summary_means[("phi_eq", statistic)] for statistic in ("q05", "median", "q95")),
        float(mean.boundary_means["phi_in_bc start"]),
        float(mean.boundary_means["phi_in_bc startup end"]),
    )
    solid_density = first.fields["rho_bu_dry"] / (1.0 - first.fields["eps_bed"])  # dry bulk density over solid fraction: one grain density
    assert np.ptp(first.fields["eps_bed"]) > 0.0
    assert solid_density == pytest.approx(solid_density.flat[0])
    assert plots.moisture._case_relationship(first) == pytest.approx(tuple(100.0 * value for value in of_case))
    assert plots.moisture._mean_relationship(mean) == pytest.approx(tuple(100.0 * value for value in of_mean))


def test_pair_comparison_maps_stand_on_the_common_grid_with_one_header_and_a_lower_band(profile_records: ProfileRecords) -> None:
    """Every map has a bar with a unit, headers and row names stand once (long ones wrapped), distributions under the maps."""
    first, second = profile_records["steady_flow"]
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    figure = generation_inputs.plots.permeability.tensor_comparison(first, summary, second, summary, lock_scale=False)
    assert isinstance(figure, Figure)
    try:
        figure.canvas.draw()
        rows = len(generation_inputs.plots.permeability.TENSOR_FIELDS)
        count = 3 * rows
        maps, slots, lower = figure.axes[:count], figure.axes[count : 2 * count], figure.axes[2 * count :]
        for map_axis, slot in zip(maps, slots, strict=True):
            colorbar = map_axis.collections[0].colorbar
            assert colorbar is not None
            assert colorbar.ax is slot
            assert slot.get_ylabel().endswith("]")
        assert sum(bool(axis.get_title()) for axis in maps) == 3  # one header per column, not one per row
        assert sum(text.get_gid() == "channel-row-label" for axis in maps for text in axis.texts) == rows
        assert max(axis.get_position().y1 for axis in lower) < min(axis.get_position().y0 for axis in maps)
        assert all(axis.get_xlabel().endswith("m²]") for axis in lower[:rows])
        assert all(not axis.xaxis.get_offset_text().get_text() for axis in lower[:rows])  # the power of ten stands in the unit bracket only
        cells = next(axis for axis in lower if axis.tables).tables[0].get_celld()
        assert cells[1, 0].get_text().get_text().startswith("κxx")
    finally:
        plt.close(figure)


def test_schedule_plot_preserves_semantic_windows_and_common_mean(profile_records: ProfileRecords) -> None:
    """Plot exact operating and first-hour data without mutating the source."""
    first, second = profile_records["transient_drying"]
    assert first.schedule is not None
    assert first.startup is not None
    source_schedule = np.array(first.schedule, copy=True)
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    figure = generation_inputs.plots.boundaries.schedule_comparison(first, summary, second, summary, same_dataset=True)
    try:
        persisted_times_h = source_schedule[:, 0]
        expected_operating_h = persisted_times_h[persisted_times_h >= first.startup.duration_h]
        display_times_h = np.linspace(0.0, 1.0, 61, dtype=np.float64)
        expected_early_minutes = 60.0 * display_times_h
        observed_supports = [np.asarray(line.get_xdata(), dtype=np.float64) for axis in figure.axes for line in axis.lines]
        assert any(np.array_equal(support, expected_operating_h) for support in observed_supports)
        assert any(np.array_equal(support, expected_early_minutes) for support in observed_supports)

        assert figure.axes[0].get_ylabel()
        assert not figure.axes[1].get_ylabel()  # the y label stands once per row, in its first column
        _assert_equal_panels_and_legend_column(figure)  # one key for all six panels, outside right
        phi_axis = next(axis for axis in figure.axes if axis.get_xlabel() == "Time [min]")  # the bottom row is the humidity row
        of_a, of_b = (generation_inputs.diagnostics.case_boundary_schedule(record, display_times_h)[:, 3] for record in (first, second))
        observed_phi = [np.asarray(line.get_ydata(), dtype=np.float64) for line in phi_axis.lines]
        for expected in (of_a, of_b, (of_a + of_b) / 2.0):
            assert any(values.shape == expected.shape and np.allclose(values, 100.0 * expected) for values in observed_phi)
        np.testing.assert_array_equal(first.schedule, source_schedule)
    finally:
        plt.close(figure)


def test_schedule_plot_draws_no_mean_of_a_one_case_dataset_on_either_side(profile_records: ProfileRecords) -> None:
    """Datasets A and B of one case each: only the two case curves per panel, no mean in the key, and a title naming both cases."""
    first, second = profile_records["transient_drying"]
    mean_a = generation_inputs.diagnostics.build_dataset_diagnostics((first,))
    mean_b = generation_inputs.diagnostics.build_dataset_diagnostics((second,))
    figure = generation_inputs.plots.boundaries.schedule_comparison(first, mean_a, second, mean_b, same_dataset=False)
    try:
        assert all(len(axis.lines) == 2 for axis in figure.axes)
        captions = [text.get_text() for legend in figure.legends for text in legend.get_texts()]
        assert not any("Mean" in caption for caption in captions)
        title = next(artist.get_text() for artist in figure.artists if isinstance(artist, Text))
        assert all(f"Case {record.case.case_index}" in title for record in (first, second))
    finally:
        plt.close(figure)


def _admitted_case(config: Any, directory: Path) -> Any:
    """Generate the first input case of ``config`` in ``directory`` and admit it."""
    bundle = generation.cases.case.generate_case_input_bundle(config, 1, directory)
    return generation.cases.admission.admit_input_case(
        bundle.directory,
        source_id="diagnostic-input",
        label="diagnostic fixture",
        batch_storage_name=config.batch_storage_name,
        campaign_purpose=str(config.scientific_values["campaign_purpose"]),
    )


def test_schedule_plot_marks_output_samples_apart_from_its_knots_and_shows_a_late_ramp_through_its_rejoin(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Quarter-hour output samples are markers beside the schedule line through its knots; a 1.5 h ramp shows on to the next whole hour."""
    config = lentil_generation_config(generation_config_factory, "transient_drying", startup_duration_h=1.5)
    record = _with_quarter_hour_output(_admitted_case(config, tmp_path / "case_0001"))
    _schedule, _canonical, output, startup = generation_inputs.diagnostics.transient_evidence(record)
    assert startup.t_end_h == 1.5
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((record,))
    figure = generation_inputs.plots.boundaries.schedule_comparison(record, summary, record, summary, same_dataset=True)
    try:
        samples = generation_inputs.diagnostics.case_boundary_schedule(record, output[:, 0])
        for row, (column, name, unit) in enumerate(((1, "T_in_bc", "K"), (2, "omega_in_bc", "kg/kg"), (3, "phi_in_bc", "1"))):
            operating, early = figure.axes[2 * row], figure.axes[2 * row + 1]
            assert early.get_xlim() == (0.0, 120.0)  # on from the rejoin at 90 min to the next whole hour
            for axis, shown, scale in ((operating, output[:, 0] >= 1.5, 1.0), (early, output[:, 0] <= 2.0, 60.0)):
                assert len(axis.lines) == 2  # the schedule lines of cases A and B; a one-case dataset draws no mean
                expected = np.column_stack(
                    (scale * samples[shown, 0], generation_inputs.diagnostics.display_value(name, samples[shown, column], unit))
                )
                np.testing.assert_allclose(np.asarray(axis.collections[0].get_offsets()), expected)
        captions = [text.get_text() for legend in figure.legends for text in legend.get_texts()]
        assert "Output samples (A), every 0.25 h" in captions
    finally:
        plt.close(figure)


def test_the_plan_view_draws_source_air_inlet_and_heating_of_each_case(generation_config_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The heating panel is the inlet less the source temperature of the same case, and no inlet point lies below the source air."""
    boundaries = generation_inputs.plots.boundaries
    batch = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=2)
    monkeypatch.setattr(boundaries, "_plan_test_batch", lambda _path, **_options: batch)
    figure = boundaries.plan_weather_and_heater(Path("unused"), cases=2)
    try:
        temperatures, heating = figure.axes[:2], figure.axes[2:4]
        for upper, lower in zip(temperatures, heating, strict=True):
            source, inlet = (np.asarray(line.get_ydata()) for line in upper.lines)
            np.testing.assert_allclose(np.asarray(lower.lines[0].get_ydata()), inlet - source, atol=1.0e-9)
            assert np.all(inlet >= source)
    finally:
        plt.close(figure)


def test_temperature_display_preserves_source_evidence(profile_records: ProfileRecords) -> None:
    """Display absolute temperatures in Celsius without altering persisted evidence."""
    first, second = profile_records["transient_drying"]
    assert first.startup is not None
    assert first.schedule is not None
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    values = np.asarray((273.15, 293.15))
    original_values = np.array(values, copy=True)
    assert generation_inputs.diagnostics.display_unit("weather.T_mean", "K") == "°C"
    assert generation_inputs.diagnostics.display_unit("heater.rise_mean", "K") == "K"
    np.testing.assert_allclose(
        generation_inputs.diagnostics.display_value("weather.T_mean", values, "K"),
        (0.0, 20.0),
    )
    np.testing.assert_array_equal(values, original_values)

    parameters = generation_inputs.diagnostics.parameter_comparison_table(first, summary, second, summary).rows
    boundaries = generation_inputs.diagnostics.boundary_comparison_table(first, summary, second, summary).rows
    ambient = parameters.loc[("Drying", "Weather and heater", "Mean ambient temperature [°C]"), "Case A"]
    rise = parameters.loc[("Drying", "Weather and heater", "Mean heater rise [K]"), "Case A"]
    startup_temperature = boundaries.loc[("Drying", "Inlet temperature", "Start [°C]"), "Case A"]
    startup_delta = boundaries.loc[("Drying", "Inlet temperature", "Startup change [K]"), "Case A"]
    assert ambient == pytest.approx(first.case.payload["sampled_values"]["weather.T_mean"] - 273.15)
    assert rise == first.case.payload["sampled_values"]["heater.rise_mean"]
    assert startup_temperature == pytest.approx(first.startup.variables["T_in_bc"].start - 273.15)
    assert startup_delta == first.startup.variables["T_in_bc"].delta
    end = int(np.flatnonzero(first.schedule[:, 0] == first.startup.t_end_h)[0])  # the delta runs from the first knot to the end of the ramp
    for column, name in ((1, "T_in_bc"), (2, "omega_in_bc")):
        assert first.startup.variables[name].delta == pytest.approx(first.schedule[end, column] - first.schedule[0, column])
        assert first.startup.variables[name].delta != 0.0
    # Relative humidity reads % RH with its startup change in pp; the wet-basis target reads % w.b.
    humidity_start = boundaries.loc[("Drying", "Relative humidity", "Start [% RH]"), "Case A"]
    humidity_change = boundaries.loc[("Drying", "Relative humidity", "Startup change [pp]"), "Case A"]
    assert humidity_start == pytest.approx(100.0 * first.startup.variables["phi_in_bc"].start)
    assert humidity_change == pytest.approx(100.0 * first.startup.variables["phi_in_bc"].delta)
    target = parameters.loc[("Drying", "Initial state / sorption", "Target moisture, wet basis [% w.b.]"), "Case A"]
    assert target == pytest.approx(100.0 * first.case.payload["sampled_values"]["X_target_wb"])


def test_schedule_plot_rejects_mismatched_startup_durations(profile_records: ProfileRecords) -> None:
    """Reject comparisons whose persisted startup semantics disagree."""
    first, second = profile_records["transient_drying"]
    assert second.startup is not None
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    changed_second = replace(second, startup=replace(second.startup, duration_h=second.startup.duration_h + 0.1))
    with pytest.raises(ValueError, match="different startup ramps"):
        generation_inputs.plots.boundaries.schedule_comparison(first, summary, changed_second, summary, same_dataset=True)


def test_candidates_are_queried_by_outcome_and_their_parameter_values_by_name_and_unit() -> None:
    """The failed candidates of one campaign, and a parameter's values per outcome only in the unit they were recorded in."""
    rows = _parameter_rows()
    failed = sources.query_campaign_outcomes(sources.CampaignOutcomeCatalog(rows), task="transient_drying", source_name="example", outcome="failed")
    assert [row["failure"]["reason_code"] for row in failed] == ["stalled", "timed_out"]
    np.testing.assert_array_equal(sources.outcome_parameter_values(rows, "kappa_mean", "m^2")["failed"], (1.0, 3.0))
    assert sources.outcome_parameter_values(rows, "kappa_mean", "1")["failed"].size == 0


def _parameter_rows() -> tuple[dict[str, Any], ...]:
    """Return four candidates of two materials that sampled two parameters of two table sections and one unlisted name."""

    def row(material: str, case_id: str, outcome: str, reason: str | None, kappa: float) -> dict[str, Any]:
        failure = None if reason is None else {"stage": "solver", "class": "solver", "reason_code": reason}
        return {
            "task": "transient_drying",
            "source_name": "example",
            "origin": "primary",
            "material_family": material,
            "case_id": case_id,
            "outcome": outcome,
            "failure": failure,
            "parameters": {"zeta": 0.4, "initial_moisture.mean_db": 0.2, "kappa_mean": kappa},
            "parameter_units": {"zeta": "1", "initial_moisture.mean_db": "kg/kg", "kappa_mean": "m^2"},
        }

    return (
        row("lentil", "case_0001", "failed", "stalled", 1.0),
        row("lentil", "case_0002", "successful", None, 2.0),
        row("chickpea", "case_0001", "failed", "timed_out", 3.0),
        row("chickpea", "case_0002", "pending", None, 4.0),
    )


_SCRAMBLED_PARAMETERS = (("zeta", "1"), ("initial_moisture.mean_db", "kg/kg"), ("kappa_mean", "m^2"))
_PARAMETER_ORDER = ["kappa_mean", "initial_moisture.mean_db", "zeta"]  # Airflow, Drying, then the unlisted name


def _assert_equal_panels_and_legend_column(figure: Figure) -> None:
    """Check that all panels are of one size and that the one legend stands right of them, top at the top plot frame."""
    figure.canvas.draw()
    panels = [axis for axis in figure.axes if axis.get_visible()]
    assert len({(round(axis.get_position().width, 6), round(axis.get_position().height, 6)) for axis in panels}) == 1
    (legend,) = figure.legends
    extent = legend.get_window_extent()
    assert extent.x0 >= max(axis.get_window_extent().x1 for axis in panels)
    assert extent.y1 == pytest.approx(max(axis.get_window_extent().y1 for axis in panels), abs=2.0)


def test_failures_by_parameter_places_terminal_candidates_by_material_and_typed_reason() -> None:
    """The figure draws the terminal candidates in one equal panel per chosen parameter in table order, with one legend of one set of counts."""
    figure = generation_inputs.plots.overview.failures_by_parameter(_parameter_rows(), _SCRAMBLED_PARAMETERS)
    try:
        panels = [axis for axis in figure.axes if axis.get_title()]
        assert [axis.get_title() for axis in panels] == _PARAMETER_ORDER
        assert [label.get_text() for label in panels[0].get_yticklabels()] == ["Chickpea", "Lentil"]
        _assert_equal_panels_and_legend_column(figure)
        assert sorted(text.get_text() for text in figure.legends[0].get_texts()) == ["Stalled (n=1)", "Successful (n=1)", "Timed out (n=1)"]
        for panel in panels:  # the pending candidate is no terminal candidate; every panel draws the same three
            assert sum(len(np.asarray(collection.get_offsets())) for collection in panel.collections) == 3
    finally:
        plt.close(figure)


def test_failures_by_parameter_selects_values_by_name_and_unit() -> None:
    """A candidate that recorded the parameter in another unit is not drawn under the chosen unit; the panel names how many it draws."""
    rows = list(_parameter_rows())
    rows[0] = {**rows[0], "parameter_units": {**rows[0]["parameter_units"], "kappa_mean": "kPa"}}
    figure = generation_inputs.plots.overview.failures_by_parameter(rows, (("kappa_mean", "m^2"),))
    try:
        (panel,) = (axis for axis in figure.axes if axis.get_title())
        assert sum(int(np.isfinite(np.asarray(collection.get_offsets())[:, 0]).sum()) for collection in panel.collections) == 2
        assert panel.get_title() == "kappa_mean (n = 2 of 3)"
    finally:
        plt.close(figure)


def test_parameter_panels_draw_values_in_the_unit_their_axis_and_choice_label_name() -> None:
    """A temperature recorded in K reads °C on the axis and in the choice, so the plotted values are converted with it."""
    rows = [
        {**row, "parameters": {"weather.T_mean": 300.0}, "parameter_units": {"weather.T_mean": "K"}}
        for row in _parameter_rows()
        if row["outcome"] in {"successful", "failed"}
    ]
    parameter = ("weather.T_mean", "K")
    drawn = [
        generation_inputs.plots.overview.failures_by_parameter(rows, (parameter,)),
        generation_inputs.plots.overview.outcome_parameter_distributions(
            {parameter: sources.outcome_parameter_values(rows, *parameter)}, {"successful": 1, "failed": 2}
        ),
    ]
    try:
        for figure in drawn:
            (panel,) = (axis for axis in figure.axes if axis.get_title())
            assert "°C" in panel.get_xlabel()
            plotted = [float(x) for collection in panel.collections for x, _y in np.asarray(collection.get_offsets())]
            plotted += [float(x) for line in panel.lines for x in np.asarray(line.get_xdata(), dtype=float)]
            assert plotted
            assert np.allclose(plotted, 300.0 - 273.15)
    finally:
        for figure in drawn:
            plt.close(figure)
    local = input_controls.CampaignOutcomeControls(sources.CampaignOutcomeCatalog(tuple(rows)))
    assert "°C" in next(box.description for key, box in local.parameters.boxes.items() if key == parameter)


def test_outcome_parameter_distributions_draw_one_panel_per_parameter_with_one_set_of_counts() -> None:
    """
    A parameter without values draws no panel; the legend carries the scope's outcome counts for all panels; the y label stands once per row.

    Only a panel that draws fewer candidates than the legend counts names its own n, in its title where no legend covers it.
    """
    rows = list(_parameter_rows())
    rows[3] = {**rows[3], "parameters": {key: value for key, value in rows[3]["parameters"].items() if key != "zeta"}}
    chosen = (*_SCRAMBLED_PARAMETERS, ("missing", "1"))
    values = {parameter: sources.outcome_parameter_values(rows, *parameter) for parameter in chosen}
    counts = {"successful": 1, "failed": 2, "pending": 1}
    figure = generation_inputs.plots.overview.outcome_parameter_distributions(values, counts)
    try:
        panels = [axis for axis in figure.axes if axis.get_visible()]
        titles = [axis.get_title() for axis in panels]
        assert [title.split(" (n = ")[0] for title in titles] == _PARAMETER_ORDER
        assert [" (n = " in title for title in titles] == [False, False, True]
        _assert_equal_panels_and_legend_column(figure)
        assert sorted(text.get_text() for text in figure.legends[0].get_texts()) == ["Failed (n=2)", "Pending (n=1)", "Successful (n=1)"]
        assert panels[0].get_ylabel()
        assert not panels[1].get_ylabel()
    finally:
        plt.close(figure)


def test_campaign_outcome_parameter_choice_is_grouped_by_section_and_starts_empty() -> None:
    """The parameter disclosure offers the sampled parameters by table section, draws none until chosen and reports a change once."""
    local = input_controls.CampaignOutcomeControls(sources.CampaignOutcomeCatalog(_parameter_rows()))
    calls: list[int] = []
    local.set_callback(lambda: calls.append(1))
    assert local.chosen_parameters() == ()
    assert [cast("tuple[str, str]", key)[0] for key in local.parameters.boxes] == _PARAMETER_ORDER  # keys are (name, unit) pairs
    local.parameters.select([("zeta", "1"), ("kappa_mean", "m^2")])
    assert local.chosen_parameters() == (("kappa_mean", "m^2"), ("zeta", "1"))
    assert len(calls) == 1


def _record_shows(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record every item a plot slot shows, in order, while the slot still builds its elements."""
    shown: list[object] = []
    show = ui_panel.PlotSlot.show

    def record(slot: ui_panel.PlotSlot, items: Sequence[object]) -> None:
        shown.extend(items)
        show(slot, items)

    monkeypatch.setattr(ui_panel.PlotSlot, "show", record)
    return shown


class _StubControls:
    """Local controls of a live view without any control: only the render callback is real."""

    rows = ()
    popovers = ()

    def __init__(self) -> None:
        self.status = ui_controls.StatusLine()
        self.callback: Callable[[], None] = lambda: None

    def set_callback(self, callback: Callable[[], None]) -> None:
        self.callback = callback


@pytest.mark.usefixtures("unencoded_figures")
def test_superseded_bundled_render_cannot_replace_latest_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """A newer selection finishes while an older render still returns: the newest wins, for the figure and the items delivered with it."""
    local = _StubControls()
    old_figure = plt.figure()
    latest_figure = plt.figure()
    exports: dict[str, Any] = {"plot_name": "candidate_view", "fig": None}
    published = _record_shows(monkeypatch)
    calls = 0

    def render() -> tuple[Figure, widgets.HTML]:
        nonlocal calls
        calls += 1
        if calls == 1:
            local.callback()
            return old_figure, widgets.HTML("old note")
        return latest_figure, widgets.HTML("latest note")

    view = panel._live_view(local, render, export_state=exports, export_plot_name="candidate_view", export_title="Candidate")
    try:
        assert exports["fig"] is latest_figure
        assert exports["figures"] == (latest_figure,)
        assert old_figure not in published
        assert [item.value for item in published if isinstance(item, widgets.HTML)] == ["latest note"]
    finally:
        view.widget.close()
        plt.close(old_figure)
        plt.close(latest_figure)


def _walk(widget: widgets.Widget) -> tuple[widgets.Widget, ...]:
    """Return one widget tree in depth-first order."""
    return (widget, *(item for child in getattr(widget, "children", ()) for item in _walk(child)))


def test_panel_export_button_writes_the_shown_figure_to_the_notebooks_folder(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The generation-input panel's own export button writes the figure of the shown view into the notebooks folder under its name."""
    (tmp_path / "notebooks").mkdir()
    monkeypatch.setattr(ui_notebook.common.paths, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(ui_notebook.common.paths, "source_tree_id", lambda *_args, **_kwargs: None)
    transient = next(
        generation_inputs.sources.dataset_key(dataset) for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying"
    )
    resolution = generation_inputs.selection.resolve_generation_input_selection(dataset_catalog, preferred_dataset_key=transient)
    state = generation_inputs.selection.GenerationInputSelectionState(dataset_catalog, initial_selection=resolution.selection)
    try:
        shell = generation_inputs.panel.build_generation_input_eda_panel(datasets=dataset_catalog, selection_state=state)
        next(item for item in _walk(shell) if isinstance(item, widgets.Button)).click()
        tabs = next(item for item in _walk(shell) if isinstance(item, widgets.Tab))
        index, section = next(
            (index, section) for index, section in enumerate(tabs.children) if any(key == "transient_schedules" for *_entry, key in section.entries)
        )
        tabs.selected_index = index
        section.selector.value = next(position for position, (*_entry, key) in enumerate(section.entries) if key == "transient_schedules")
        next(item for item in _walk(shell) if isinstance(item, widgets.Button) and item.description == "Export PDF").click()
    finally:
        plt.close("all")
    (written,) = (tmp_path / "notebooks").iterdir()
    assert written.name.startswith("transient_schedules_")
    assert written.suffix == ".pdf"


@pytest.mark.usefixtures("unencoded_figures")
def test_registered_views_build_as_view_panels_and_publish_their_figures(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """Every maintained view is a view panel that renders without failure; a figure view exports its figure."""
    transient = next(
        generation_inputs.sources.dataset_key(dataset) for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying"
    )
    resolution = generation_inputs.selection.resolve_generation_input_selection(dataset_catalog, preferred_dataset_key=transient)
    state = generation_inputs.selection.GenerationInputSelectionState(dataset_catalog, initial_selection=resolution.selection)
    try:
        for key, factory in panel._view_factories(dataset_catalog, state).items():
            export: dict[str, Any] = {"fig": None, "figures": (), "plot_name": key, "title": key}
            view = factory(export_state=export, export_plot_name=key, export_title=key)
            if key == "campaign_outcomes" and not dataset_catalog.outcomes.rows:
                assert isinstance(view, widgets.HTML)
                continue
            assert isinstance(view, ui_panel.ViewPanel)
            assert not view.failure.shown, key
            if key == "transient_schedules":
                assert isinstance(export["fig"], Figure)
    finally:
        plt.close("all")


@pytest.mark.usefixtures("unencoded_figures")
def test_transient_only_views_explain_steady_inputs_instead_of_failing(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """A catalog with transient Datasets offers the transient-only views; on steady inputs they explain why they draw nothing."""

    def first_key(profile_id: str) -> Any:
        return next(generation_inputs.sources.dataset_key(dataset) for dataset in dataset_catalog.datasets if dataset.profile_id == profile_id)

    resolution = generation_inputs.selection.resolve_generation_input_selection(dataset_catalog, preferred_dataset_key=first_key("transient_drying"))
    state = generation_inputs.selection.GenerationInputSelectionState(dataset_catalog, initial_selection=resolution.selection)
    factories = panel._view_factories(dataset_catalog, state)
    keys = ("transient_schedules", "moisture_sorption")
    exports: dict[str, dict[str, Any]] = {key: {"fig": None, "figures": (), "plot_name": key, "title": key} for key in keys}
    try:
        views = {key: factories[key](export_state=exports[key], export_plot_name=key, export_title=key) for key in keys}
        assert all(isinstance(exports[key]["fig"], Figure) for key in keys)
        state.select_dataset_a(first_key("steady_flow"))  # Dataset B follows onto A's profile
        for key, view in views.items():
            assert not view.failure.shown, key
            # The figure of the transient selection is no longer the export target.
            assert exports[key]["fig"] is None, key
            assert exports[key]["figures"] == (), key
            assert view.slot is not None
            assert any("transient" in item.value for item in _walk(view.slot.widget) if isinstance(item, widgets.HTML)), key
    finally:
        plt.close("all")


def test_campaign_outcomes_are_discovered_by_default(generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Discover campaign outcome records without a separate admission mode."""
    storage = tmp_path / "storage"
    lentil_generation_config(generation_config_factory, "transient_drying", storage_root=storage)
    campaign_name = next(iter((storage / "01_generation" / "transient_drying").iterdir())).name
    rows = ({"source_name": campaign_name, "outcome": "successful"}, {"source_name": campaign_name, "outcome": "pending"})
    monkeypatch.setattr(generation.publication.catalog, "list_campaign_cases", lambda *_args, **_kwargs: rows)
    catalog = generation_inputs.sources.discover_generation_input_datasets(storage)
    assert tuple(row["outcome"] for row in catalog.outcomes.rows) == ("successful", "pending")


def test_a_point_list_campaign_is_listed_per_case_under_its_own_label_outside_every_sobol_design_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Its internal ``test`` batch is no Sobol regime: no design sizes, no held-out material, and one ``point_list`` rate group.

    The candidate preview shows the role «Point List» and no design, where a candidate of either Sobol recipe shows its role and design.
    """
    sampling = generation.cases.sampling
    recipes = {"sobol": sampling.DESIGN_RECIPE, "former": sampling.FORMER_DESIGN_RECIPE, "points": sampling.POINT_LIST_DESIGN_RECIPE}
    campaigns = tuple(
        {"source_name": name, "design_recipe": recipe, "original_design_sizes": {"lentil": {"test": 2}}} for name, recipe in recipes.items()
    )
    rows = tuple(
        {
            "material_family": "lentil",
            "domain_profile": "reference_range",
            "sampling_regime": "test",
            "case_id": f"case_{index:04d}",
            "design_key": f"test:{index}",
            "origin": "primary",
            "outcome": "successful",
        }
        for index in (1, 2)
    )
    monkeypatch.setattr(generation.publication.catalog, "list_campaigns", lambda task, **_kwargs: campaigns if task == "transient_drying" else ())
    monkeypatch.setattr(
        generation.publication.catalog,
        "list_campaign_cases",
        lambda task, name, **_kwargs: tuple({**row, "task": task, "source_name": name} for row in rows),
    )

    catalog = sources.discover_campaign_outcomes(Path("/unused"), cast("Any", SimpleNamespace(sources=())))

    assert set(catalog.designs) == {("transient_drying", "sobol"), ("transient_drying", "former")}
    assert sources.campaign_material_order(catalog.designs[("transient_drying", "sobol")]) == ("lentil",)
    groups = {name: sources.query_campaign_outcomes(catalog, task="transient_drying", source_name=name) for name in recipes}
    shown = {name: panel._display_candidates(sources.campaign_outcome_table(group).rows) for name, group in groups.items()}
    for name in ("sobol", "former"):
        assert {row["sampling_regime"] for row in groups[name]} == {"test"}
        assert (shown[name]["Role"].tolist(), shown[name]["Design"].tolist()) == (["Test", "Test"], ["Test 1", "Test 2"])
    points = groups["points"]
    assert {row["sampling_regime"] for row in points} == {"point_list"}
    assert {row["design_recipe"] for row in points} == {"authored_point_list"}
    assert sources.campaign_outcome_rates(points)["sampling_regime"].tolist() == ["point_list"]
    assert (shown["points"]["Role"].tolist(), shown["points"]["Design"].tolist()) == (["Point List", "Point List"], ["\N{EN DASH}", "\N{EN DASH}"])


def test_a_point_list_input_batch_is_labelled_point_list_in_its_dataset_views(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """Its support regime is bookkeeping: the Dataset label, its selector group and the caption of its means read «Point List»."""
    sobol = next(dataset for dataset in dataset_catalog.datasets if dataset.profile_id == "steady_flow")
    source = replace(sobol.source, _resolved_config={**sobol.source.resolved_config_evidence(), "sampling": {"recipe": "authored_point_list"}})
    catalog = generation_inputs.sources.GenerationInputDatasetCatalog(generation.cases.admission.InputSourceDiscovery((source,), ()))
    ((label, key),) = catalog.dataset_options()

    assert (sobol.sampling_regime, catalog.dataset(key).sampling_regime) == ("test", "point_list")
    assert label.startswith("Airflow · Lentil · Point List · ")
    block = input_controls._dataset_block(catalog, "Dataset", key)
    assert [item.value for item in _walk(block.body) if isinstance(item, widgets.HTML)] == ["<b>Point List</b>"]
    assert generation_inputs.diagnostics.dataset_caption(catalog.dataset_diagnostics(key)) == "Airflow · Lentil · Point List"
