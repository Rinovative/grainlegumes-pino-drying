"""Durable input-dataset, mean, table, schedule, map, and panel contracts.

Responsibilities:
  - Check input catalogs, scientific means, tables, schedules, panels, superseded renders, and the panel's own export
  - Check that the catalog reads the HDF5 input store, merges equivalent encodings of one case as duplicates, and refuses a
    corrupt duplicate
  - Check that campaign outcomes carry their sampled parameters into the failures-by-parameter figure
  - Check that a point-list campaign's outcomes carry their own label and count in no Sobol design size
  - Check that the A/B comparison maps stand on the common map grid with a lower band, and that summary numbers fit their
    unfilled cells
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
import re
import shutil
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import h5py
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import BoundaryNorm, to_rgba
from matplotlib.figure import Figure
from matplotlib.table import Cell
from matplotlib.text import Text
from support.generation_fixtures import lentil_generation_config, rewrite_input_store_equivalently

from src import domain, generation
from src.analysis import generation_inputs
from src.analysis.generation_inputs import generation_input_controls as input_controls
from src.analysis.generation_inputs import generation_input_table_schema
from src.analysis.presentation import analysis_field_labels as field_labels
from src.analysis.ui import analysis_ui_controls as ui_controls
from src.analysis.ui import analysis_ui_notebook as ui_notebook
from src.analysis.ui import analysis_ui_panel as ui_panel
from src.analysis.ui import tables

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def _mutable(value: Any) -> Any:
    """Return an independent copy of a read-only admitted payload with plain mappings and lists, tuples kept, for a test to edit."""
    if isinstance(value, Mapping):
        return {key: _mutable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_mutable(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_mutable(item) for item in value)
    return value


def test_input_batch_merging_uses_all_unique_cases(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Merge bounded requests and make every canonical case contribute."""
    storage = tmp_path / "overlap-storage"
    config = lentil_generation_config(generation_config_factory, "transient_drying", storage_root=storage)
    generation.cases.input_generation.generate_input_cases(
        config,
        2,
        case_start=1,
        storage_root=storage,
    )
    generation.cases.input_generation.generate_input_cases(
        config,
        2,
        case_start=2,
        storage_root=storage,
    )
    discovery = generation.cases.admission.discover_input_batches(storage)
    catalog = generation_inputs.sources.GenerationInputDatasetCatalog(
        generation.cases.admission.InputSourceDiscovery(
            tuple(discovery.sources),
            (),
        )
    )

    assert len(catalog.datasets) == 1
    dataset = catalog.datasets[0]
    assert len(dataset.publications) == 1
    assert [reference.case_index for reference in dataset.cases] == [1, 2, 3]
    assert len({reference.case_input_id for reference in dataset.cases}) == 3
    assert all(source.source_kind == "input_generated" for source in dataset.publications)
    summary = catalog.dataset_diagnostics(generation_inputs.sources.dataset_key(dataset))
    assert summary.case_count == 3
    expected_parameter = np.mean([float(record.case.payload["sampled_values"]["T_init"]) for record in summary.records])
    assert summary.parameter_means["T_init"] == pytest.approx(expected_parameter)
    field_means: list[float] = []
    for record in summary.records:
        scalar = generation_inputs.diagnostics.field_statistics(record).loc[
            "eps_bed",
            "mean",
        ]
        field_means.append(
            generation_inputs.diagnostics._finite_real_scalar(
                scalar,
                label="eps_bed mean",
            )
        )
    expected_field_mean = float(np.mean(np.asarray(field_means, dtype=np.float64)))
    assert summary.field_summary_means[("eps_bed", "mean")] == pytest.approx(expected_field_mean)


def test_dataset_contexts_preserve_separate_scientific_means(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """Keep distinct admitted datasets and their scientific means separate."""
    source_dataset, second_dataset = tuple(dataset for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying")
    source = dataset_catalog.dataset_diagnostics(generation_inputs.sources.dataset_key(source_dataset))
    second = dataset_catalog.dataset_diagnostics(generation_inputs.sources.dataset_key(second_dataset))
    assert source.batch_id != second.batch_id
    assert source.case_count == len(source.records)
    assert second.case_count == len(second.records)
    context = generation_inputs.diagnostics.case_context_table(
        source.records[0],
        source,
        second.records[0],
        second,
    )
    assert tuple(context.loc["Campaign purpose"]) == (  # display names; identities and storage names stay exact
        "Source Generation",
        "Source Generation",
    )
    assert all(str(value).startswith("Drying · Lentil · ") for value in context.loc["Dataset"])
    assert tuple(context.loc["Batch storage name"]) == (
        source.batch_storage_name,
        second.batch_storage_name,
    )


def test_corrupt_manifested_adapter_is_excluded_from_discovery(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Exclude a canonical source after its stored input container changes."""
    storage = tmp_path / "conflict-storage"
    config = lentil_generation_config(generation_config_factory, "steady_flow", storage_root=storage)
    generation.cases.input_generation.generate_input_cases(
        config,
        2,
        storage_root=storage,
    )
    reference = generation.cases.admission.discover_input_batches(storage).sources[0].cases[0]
    store_path = reference.case_directory / "inputs.h5"
    store_path.write_bytes(store_path.read_bytes() + b"\n")

    discovery = generation.cases.admission.discover_input_batches(storage)
    catalog = generation_inputs.sources.GenerationInputDatasetCatalog(discovery)

    assert discovery.sources == ()
    assert len(discovery.issues) == 1
    assert "store hash or size" in discovery.issues[0].message
    assert catalog.datasets == ()


def test_equivalent_store_encodings_of_one_case_merge_as_duplicates(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Read inputs.h5 and merge a re-encoded copy of one case as the same input, because identities, not container bytes, compare."""
    storage = tmp_path / "duplicate-storage"
    config = lentil_generation_config(generation_config_factory, "steady_flow", storage_root=storage)
    generation.cases.input_generation.generate_input_cases(config, 1, storage_root=storage)
    source = generation.cases.admission.discover_input_batches(storage).sources[0]
    reference = source.cases[0]
    copied = tmp_path / "re-encoded" / "inputs"
    shutil.copytree(reference.case_directory, copied)
    rewrite_input_store_equivalently(copied / "inputs.h5")
    duplicate = replace(reference, case_directory=copied, store_identity=generation.cases.case.measure_input_store(copied))
    discovery = generation.cases.admission.InputSourceDiscovery((source, replace(source, source_id="re-encoded-copy", cases=(duplicate,))), ())

    dataset = generation_inputs.sources.GenerationInputDatasetCatalog(discovery).datasets[0]

    assert duplicate.store_identity != reference.store_identity
    assert len(dataset.publications) == 2
    assert [case.case_input_id for case in dataset.cases] == [reference.case_input_id]
    original, re_encoded = (generation.cases.admission.admit_input_case_reference(item) for item in (reference, duplicate))
    for name, values in original.fields.items():
        np.testing.assert_array_equal(re_encoded.fields[name], values)


def test_corrupt_duplicate_of_the_same_size_is_refused_not_discarded(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Admit each duplicate against its own recorded store integrity before merging, so a same-size corrupt copy fails."""
    storage = tmp_path / "duplicate-storage"
    config = lentil_generation_config(generation_config_factory, "steady_flow", storage_root=storage)
    generation.cases.input_generation.generate_input_cases(config, 1, storage_root=storage)
    source = generation.cases.admission.discover_input_batches(storage).sources[0]
    reference = source.cases[0]
    copied = tmp_path / "corrupt-copy" / "inputs"
    shutil.copytree(reference.case_directory, copied)
    with h5py.File(copied / "inputs.h5", "r+") as handle:
        kxx = handle["fields/Kxx"]
        assert isinstance(kxx, h5py.Dataset)
        kxx[0, 0] = 2.0 * float(kxx[0, 0])
    assert generation.cases.case.measure_input_store(copied).size_bytes == reference.store_identity.size_bytes
    duplicate = replace(reference, case_directory=copied)
    discovery = generation.cases.admission.InputSourceDiscovery((source, replace(source, source_id="corrupt-copy", cases=(duplicate,))), ())

    with pytest.raises(ValueError, match="recorded storage integrity"):
        generation_inputs.sources.GenerationInputDatasetCatalog(discovery)


def test_case_diagnostics_preserve_canonical_permeability_and_sorption(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """Keep canonical per-case nonlinear derivations and exact schedules."""
    steady = profile_records["steady_flow"][0]
    transient = profile_records["transient_drying"][0]
    for record in (steady, transient):
        principal = domain.permeability.symmetric_tensor_diagnostics(
            record.fields["Kxx"],
            record.fields["Kxy"],
            record.fields["Kyy"],
        )
        np.testing.assert_allclose(
            record.fields["K_min"],
            principal.minimum_principal,
        )
        np.testing.assert_allclose(
            record.fields["K_max"],
            principal.maximum_principal,
        )
        np.testing.assert_allclose(
            record.fields["K_anisotropy"],
            principal.anisotropy_ratio,
        )
        assert record.fields["K_min"].flags.writeable is False

    assert steady.schedule is None
    schedule, canonical, output, startup = generation_inputs.diagnostics.transient_evidence(transient)
    assert startup.enabled is True
    expected_support = np.insert(canonical[:, 0], 1, startup.duration_h)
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


def test_quarter_hour_output_samples_the_ramped_schedule_between_its_knots(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """A 0.25 h output grid over the knots gives its own samples; the knot rows and the ramped COMSOL table stay separate."""
    transient = profile_records["transient_drying"][0]
    payload = _mutable(transient.case.payload)
    handoff = payload["schedule_diagnostics"]["boundary_handoff"]
    handoff["regular_output_time_policy"] = generation.cases.schedule.SEPARATE_OUTPUT_TIME_POLICY
    handoff["regular_output_grid"] = {"start_h": 0.0, "stop_h": 2.0, "interval_h": 0.25, "node_count": 9}
    record = generation_inputs.diagnostics.build_case_diagnostics(replace(transient.case, payload=payload))
    schedule, canonical, output, _startup = generation_inputs.diagnostics.transient_evidence(record)
    np.testing.assert_array_equal(output[:, 0], np.arange(9) * 0.25)
    np.testing.assert_array_equal(canonical, transient.canonical_schedule)
    # Output samples between the rejoin node and the next knot lie on that segment of the ramped table, not on a knot row.
    inside = output[(output[:, 0] > schedule[1, 0]) & (output[:, 0] < schedule[2, 0])]
    assert inside.size, "the test needs an output time between the rejoin node and the next knot"
    fraction = (inside[:, :1] - schedule[1, 0]) / (schedule[2, 0] - schedule[1, 0])
    np.testing.assert_allclose(inside[:, 1:], schedule[1, 1:] + fraction * (schedule[2, 1:] - schedule[1, 1:]), rtol=1e-12)
    np.testing.assert_array_equal(output[0], schedule[0])


def test_display_curves_evaluate_the_schedule_function_of_the_output_samples(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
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


def test_dataset_schedule_mean_requires_exact_persisted_support(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """Average channels directly and never resample differing supports."""
    first, second = profile_records["transient_drying"]
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    assert summary.schedule_mean is not None
    assert first.schedule is not None
    assert second.schedule is not None
    np.testing.assert_array_equal(
        summary.schedule_mean[:, 0],
        first.schedule[:, 0],
    )
    np.testing.assert_allclose(
        summary.schedule_mean[:, 1:],
        np.mean(
            np.stack((first.schedule[:, 1:], second.schedule[:, 1:])),
            axis=0,
        ),
    )

    changed = np.array(second.schedule, copy=True)
    changed[1, 0] += 1.0e-6
    incompatible = replace(second, schedule=changed)
    unavailable = generation_inputs.diagnostics.build_dataset_diagnostics((first, incompatible))
    assert unavailable.schedule_mean is None
    assert "supports differ exactly" in cast(
        "str",
        unavailable.schedule_mean_unavailable,
    )


@pytest.mark.parametrize(
    "value",
    [1, 1.5, np.int64(2), np.float64(2.5)],
)
def test_finite_real_scalar_accepts_python_and_numpy_reals(value: object) -> None:
    """Accept the finite real scalar families produced by pandas reductions."""
    assert generation_inputs.diagnostics._finite_real_scalar(
        value,
        label="test value",
    ) == pytest.approx(float(cast("Any", value)))


@pytest.mark.parametrize(
    ("value", "error", "token"),
    [
        pytest.param(True, TypeError, "real scalar", id="bool"),  # a bool is a Real, so only its own check refuses it
        pytest.param(1.0 + 0.0j, TypeError, "real scalar", id="not-real"),  # complex, a string, a timestamp or an array share this branch
        pytest.param(float("nan"), ValueError, "must be finite", id="nonfinite"),  # an infinity shares this branch
    ],
)
def test_finite_real_scalar_rejects_nonreal_or_structured_values(value: object, error: type[Exception], token: str) -> None:
    """Reject a bool, a non-real value and a non-finite real, each by its own typed refusal."""
    with pytest.raises(error, match=token):
        generation_inputs.diagnostics._finite_real_scalar(
            value,
            label="test value",
        )


def test_grouped_tables_expand_components_and_preserve_raw_values(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """Keep exact four-value rows while grouping and expanding components."""
    first, second = profile_records["transient_drying"]
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    _pressure_x, pressure_values = generation_inputs.diagnostics.inlet_pressure_boundary(first)
    pressure_statistics = generation_inputs.diagnostics.field_statistics(first).loc["p_in_bc"]
    assert float(cast("Any", pressure_statistics["min"])) == pytest.approx(float(np.min(pressure_values)))
    assert float(cast("Any", pressure_statistics["mean"])) == pytest.approx(float(np.mean(pressure_values)))
    assert float(cast("Any", pressure_statistics["min"])) > 0.0
    parameter_table = generation_inputs.diagnostics.parameter_comparison_table(
        first,
        summary,
        second,
        summary,
    )
    field_table = generation_inputs.diagnostics.field_summary_comparison_table(
        first,
        summary,
        second,
        summary,
    )
    boundary_table = generation_inputs.diagnostics.boundary_comparison_table(
        first,
        summary,
        second,
        summary,
    )
    expected_columns = ("Case A", "Mean A", "Case B", "Mean B")
    assert tuple(parameter_table.rows.columns) == expected_columns
    assert tuple(field_table.rows.columns) == expected_columns
    assert tuple(boundary_table.rows.columns) == expected_columns
    for table in (parameter_table, field_table, boundary_table):
        assert table.metadata.mean_case_counts == (summary.case_count, summary.case_count)
        assert isinstance(table.rows.index, pd.MultiIndex)
        assert tuple(table.rows.index.names[:2]) == ("Section", "Category")
        sections = generation_inputs.diagnostics.grouped_table_sections(table)
        assert [name for name, _section in sections] == ["Airflow", "Drying"]
        assert all(section.metadata is table.metadata for _name, section in sections)  # every section shares the record of its table
        assert all("[" in label and label.endswith("]") for label in table.rows.index.get_level_values(-1))
    plots = generation_inputs.plots
    for rendered in (
        plots.overview.parameters(first, summary, second, summary),
        plots.overview.field_summaries(first, summary, second, summary),
        plots.boundaries.boundary_comparison_table(first, summary, second, summary),
    ):  # a larger input value ranks nothing, so no cell of a four-value table is filled
        assert "background-color" not in " ".join(item.value for item in _walk(rendered) if isinstance(item, widgets.HTML))

    drying_parameters = dict(generation_inputs.diagnostics.grouped_table_sections(parameter_table))["Drying"]
    component_labels = (
        "Smooth component weight [-]",
        "Event component weight [-]",
        "Trend component weight [-]",
    )
    component_rows = drying_parameters.rows.loc[("Inlet schedule", list(component_labels)), :]
    assert tuple(component_rows.index.get_level_values("Parameter")) == component_labels
    np.testing.assert_allclose(
        component_rows.to_numpy(dtype=np.float64).sum(axis=0),
        np.ones(len(expected_columns)),
    )

    dataset_parameters = generation_inputs.diagnostics.dataset_parameter_table(summary)
    dataset_fields = generation_inputs.diagnostics.dataset_field_summary_table(summary)
    assert tuple(dataset_parameters.columns) == ("Case 1", "Case 2")
    assert tuple(dataset_fields.columns) == ("Case 1", "Case 2")
    assert "Case input identity" not in dataset_parameters.columns
    assert [name for name, _section in generation_inputs.diagnostics.grouped_table_sections(dataset_parameters)] == [
        "Airflow",
        "Drying",
    ]
    assert [name for name, _section in generation_inputs.diagnostics.grouped_table_sections(dataset_fields)] == [
        "Airflow",
        "Drying",
    ]
    assert not {
        "z-score",
        "standardized deviation",
        "B - A",
        "difference",
    }.intersection(parameter_table.rows.columns)

    values = pd.DataFrame(
        {
            "Case A": [300.0, 0.4, 1.0e-5, 1.0e-9, 2.0, "alpha", True],
            "Mean A": [310.0, 0.5, 2.0e-5, 2.0e-9, 2.0, "alpha", False],
            "Case B": [320.0, 0.6, 3.0e-5, 3.0e-9, 2.0, "beta", True],
            "Mean B": [330.0, 0.7, 4.0e-5, 4.0e-9, 2.0, "beta", False],
        },
        index=(
            "temperature",
            "fraction",
            "rate",
            "permeability",
            "equal",
            "category",
            "boolean",
        ),
    )
    unchanged = values.copy(deep=True)
    colors = tables.row_local_color_matrix(values)
    styles = tables.row_local_style_matrix(values)
    pd.testing.assert_frame_equal(values, unchanged)
    assert tuple(styles.loc["temperature"]) == tuple(styles.loc["fraction"])
    assert tuple(styles.loc["temperature"]) == tuple(styles.loc["rate"])
    assert tuple(styles.loc["temperature"]) == tuple(styles.loc["permeability"])
    assert tuple(colors.loc["temperature"]) == tuple(colors.loc["fraction"])
    assert tuple(colors.loc["temperature"]) == tuple(colors.loc["rate"])
    assert tuple(colors.loc["temperature"]) == tuple(colors.loc["permeability"])
    assert all(isinstance(color, tables.TableCellColors) for color in colors.loc["temperature"])
    assert len(set(colors.loc["equal"])) == 1
    assert isinstance(colors.loc["equal"].iloc[0], tables.TableCellColors)
    assert not any(colors.loc["category"])
    assert not any(colors.loc["boolean"])

    rendered = tables.styled_dataframe(
        values.iloc[:5],
        title="Independent row colors",
        row_local=True,
    )
    html = cast("widgets.HTML", rendered.children[1]).value
    assert all(color.background in html for color in colors.iloc[:5].to_numpy().ravel() if isinstance(color, tables.TableCellColors))
    assert all(color.foreground in html for color in colors.iloc[:5].to_numpy().ravel() if isinstance(color, tables.TableCellColors))

    changed_other_row = values.copy(deep=True)
    changed_other_row.loc["rate"] *= 1000.0
    changed_colors = tables.row_local_color_matrix(changed_other_row)
    assert tuple(changed_colors.loc["temperature"]) == tuple(colors.loc["temperature"])


def test_shared_selection_synchronizes_controls_and_preserves_local_state(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """Synchronize canonical A/B values while preserving view-local state."""
    source_key = generation_inputs.sources.dataset_key(
        next(dataset for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying" and len(dataset.cases) == 3)
    )
    resolution = generation_inputs.selection.resolve_generation_input_selection(
        dataset_catalog,
        preferred_dataset_key=source_key,
        preferred_case_index=1,
    )
    state = generation_inputs.selection.GenerationInputSelectionState(
        dataset_catalog,
        initial_selection=resolution.selection,
    )
    first = input_controls.PairCaseControls(
        dataset_catalog,
        selection_state=state,
        include_scale_lock=True,
    )
    second = input_controls.PairCaseControls(
        dataset_catalog,
        selection_state=state,
        include_scale_lock=True,
    )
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
    source = source_dataset.publications[0]
    sparse_source = replace(
        source,
        cases=(source.cases[0], source.cases[2]),
    )
    sparse_catalog = generation_inputs.sources.GenerationInputDatasetCatalog(
        generation.cases.admission.InputSourceDiscovery(
            (sparse_source,),
            (),
        )
    )
    sparse_key = generation_inputs.sources.dataset_key(sparse_catalog.datasets[0])
    resolved = generation_inputs.selection.resolve_generation_input_selection(
        sparse_catalog,
        preferred_dataset_key=sparse_key,
        preferred_case_index=1,
    )
    assert sparse_catalog.reference(resolved.selection.case_a_key).case_index == 1
    assert sparse_catalog.reference(resolved.selection.case_b_key).case_index == 3

    missing_case = generation_inputs.selection.resolve_generation_input_selection(
        sparse_catalog,
        preferred_dataset_key=sparse_key,
        preferred_case_index=2,
    )
    assert sparse_catalog.reference(missing_case.selection.case_a_key).case_index == 1
    assert len(missing_case.issues) == 1

    one_source = replace(source, cases=(source.cases[0],))
    one_catalog = generation_inputs.sources.GenerationInputDatasetCatalog(generation.cases.admission.InputSourceDiscovery((one_source,), ()))
    one = generation_inputs.selection.resolve_generation_input_selection(one_catalog).selection
    assert one.case_b_key == one.case_a_key

    missing_dataset = generation_inputs.selection.resolve_generation_input_selection(
        sparse_catalog,
        preferred_dataset_key=("transient_drying", "f" * 64),
    )
    assert missing_dataset.selection.dataset_a_key == sparse_key
    assert len(missing_dataset.issues) == 1

    same_profile_fallback = generation_inputs.selection.resolve_generation_input_selection(
        dataset_catalog,
        preferred_dataset_key=("transient_drying", "e" * 64),
    )
    expected_transient = next(
        generation_inputs.sources.dataset_key(dataset) for dataset in dataset_catalog.datasets if dataset.profile_id == "transient_drying"
    )
    assert same_profile_fallback.selection.dataset_a_key == expected_transient


def test_workspace_composes_catalog_summary_naming_defaults_and_panel(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Compose admitted owners and initialize the panel from catalog order."""
    captured: dict[str, Any] = {}
    panel_widget = widgets.VBox()
    issue = generation.cases.admission.InputDiscoveryIssue(
        "input-rejected",
        tmp_path / "rejected",
        "manifest source identity mismatch",
    )
    catalog_with_issue = generation_inputs.sources.GenerationInputDatasetCatalog(
        generation.cases.admission.InputSourceDiscovery(
            tuple(publication for dataset in dataset_catalog.datasets for publication in dataset.publications),
            (issue,),
        )
    )

    monkeypatch.setattr(
        generation_inputs.workspace.sources,
        "discover_generation_input_datasets",
        lambda *, storage_root, **_kwargs: catalog_with_issue if storage_root == tmp_path else pytest.fail("wrong storage root"),
    )

    def build_panel(**kwargs: Any) -> widgets.VBox:
        captured.update(kwargs)
        return panel_widget

    monkeypatch.setattr(
        generation_inputs.workspace.panel,
        "build_generation_input_eda_panel",
        build_panel,
    )

    result = generation_inputs.workspace.prepare_generation_input_eda_workspace(
        storage_root=tmp_path,
        title="Input workspace",
    )

    assert isinstance(result, generation_inputs.workspace.GenerationInputEDAWorkspace)
    assert not isinstance(result, widgets.Widget)
    assert isinstance(result.summary_text, str)
    assert result.summary_text
    assert result.panel is panel_widget
    state = cast(
        "generation_inputs.selection.GenerationInputSelectionState",
        captured["selection_state"],
    )
    first_dataset = catalog_with_issue.datasets[0]
    first_key = generation_inputs.sources.dataset_key(first_dataset)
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
    """Render read-only generic guidance for an empty admitted catalog."""
    issue = generation.cases.admission.InputDiscoveryIssue(
        "input-invalid",
        tmp_path / "invalid",
        "manifest identity mismatch",
    )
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

    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    result = generation_inputs.workspace.prepare_generation_input_eda_workspace(
        storage_root=tmp_path,
    )
    after = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    assert after == before
    assert isinstance(result, generation_inputs.workspace.GenerationInputEDAWorkspace)
    assert not isinstance(result, widgets.Widget)
    assert result.panel is None
    assert isinstance(result.summary_text, str)
    assert result.summary_text


def test_panel_public_surface_accepts_catalog_and_rejects_invalid_input(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """Construct the public panel only from an admitted dataset catalog."""
    panel = generation_inputs.panel.build_generation_input_eda_panel(
        datasets=dataset_catalog,
    )

    assert isinstance(panel, widgets.VBox)
    with pytest.raises(TypeError):
        generation_inputs.panel.build_generation_input_eda_panel(
            datasets=cast("Any", []),
        )


def test_notebook_executes_workspace_without_input_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute the notebook workflow without generating canonical inputs."""
    shown: list[object] = []

    def reject_generation(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("notebook invoked canonical input generation")

    monkeypatch.setattr(
        generation.cases.input_generation,
        "run_campaign_input_generation",
        reject_generation,
    )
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
        if values.size == expected.size and np.allclose(
            values.reshape(expected.shape),
            expected,
        ):
            matches.append(collection.norm)
    assert matches
    return matches[0]


def _figure_has_line(
    figure: Figure,
    expected_x: np.ndarray,
    expected_y: np.ndarray,
) -> bool:
    """Return whether a figure contains one exact semantic data series."""
    return any(
        np.array_equal(np.asarray(line.get_xdata()), expected_x) and np.allclose(np.asarray(line.get_ydata()), expected_y)
        for axis in figure.axes
        for line in axis.lines
    )


def test_basic_spatial_preserves_fields_pressure_and_scale_semantics(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """Render exact fields, differences, pressure support, and scale policy."""
    first, second = profile_records["steady_flow"]
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    default = generation_inputs.plots.spatial.basic_comparison(
        first,
        summary,
        second,
        summary,
        lock_scale=False,
    )
    locked = generation_inputs.plots.spatial.basic_comparison(
        first,
        summary,
        second,
        summary,
        lock_scale=True,
    )
    assert isinstance(default, Figure)
    assert isinstance(locked, Figure)
    try:
        first_field = first.fields["eps_bed"]
        second_field = second.fields["eps_bed"]
        difference = second_field - first_field
        default_first_norm = _map_norm_for_values(default, first_field)
        default_second_norm = _map_norm_for_values(default, second_field)
        locked_first_norm = _map_norm_for_values(locked, first_field)
        locked_second_norm = _map_norm_for_values(locked, second_field)
        difference_norm = _map_norm_for_values(default, difference)

        assert default_first_norm is not default_second_norm
        assert locked_first_norm is locked_second_norm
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


def test_permeability_and_moisture_plots_preserve_scientific_values(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """Render each composite from exact fields and nonlinear RH summaries."""
    steady_first, steady_second = profile_records["steady_flow"]
    steady_mean = generation_inputs.diagnostics.build_dataset_diagnostics((steady_first, steady_second))
    transient_first, transient_second = profile_records["transient_drying"]
    transient_mean = generation_inputs.diagnostics.build_dataset_diagnostics((transient_first, transient_second))
    contracts = (
        (
            generation_inputs.plots.permeability.tensor_comparison(
                steady_first,
                steady_mean,
                steady_second,
                steady_mean,
                lock_scale=False,
            ),
            steady_first,
            steady_second,
            generation_inputs.plots.permeability.TENSOR_FIELDS,
        ),
        (
            generation_inputs.plots.permeability.derived_comparison(
                steady_first,
                steady_mean,
                steady_second,
                steady_mean,
                lock_scale=False,
            ),
            steady_first,
            steady_second,
            generation_inputs.plots.permeability.DERIVED_FIELDS,
        ),
        (
            generation_inputs.plots.moisture.moisture_comparison(
                transient_first,
                transient_mean,
                transient_second,
                transient_mean,
                lock_scale=False,
            ),
            transient_first,
            transient_second,
            generation_inputs.diagnostics.MOISTURE_FIELD_NAMES,
        ),
    )
    assert all(isinstance(figure, Figure) for figure, *_rest in contracts)
    try:
        for figure, first, second, quantities in contracts:
            assert isinstance(figure, Figure)
            for quantity in quantities:
                # Relative humidity maps and their differences show in % RH and pp; other fields keep their values.
                percent = 100.0 if quantity == "phi_eq" else 1.0
                _map_norm_for_values(figure, percent * first.fields[quantity])
                _map_norm_for_values(figure, percent * second.fields[quantity])
                _map_norm_for_values(
                    figure,
                    percent * (second.fields[quantity] - first.fields[quantity]),
                )

        relationship = generation_inputs.plots.moisture._case_relationship(transient_first)
        statistics = generation_inputs.diagnostics.field_statistics(transient_first).loc["phi_eq"]
        startup = generation_inputs.diagnostics.transient_evidence(transient_first)[3]
        assert relationship == pytest.approx(
            tuple(
                100.0 * value
                for value in (
                    statistics["q05"],
                    statistics["median"],
                    statistics["q95"],
                    startup.variables["phi_in_bc"].start,
                    startup.variables["phi_in_bc"].end,
                )
            )
        )
        assert generation_inputs.plots.moisture._mean_relationship(transient_mean) == pytest.approx(
            tuple(
                100.0 * value
                for value in (
                    transient_mean.field_summary_means[("phi_eq", "q05")],
                    transient_mean.field_summary_means[("phi_eq", "median")],
                    transient_mean.field_summary_means[("phi_eq", "q95")],
                    float(transient_mean.boundary_means["phi_in_bc start"]),
                    float(transient_mean.boundary_means["phi_in_bc startup end"]),
                )
            )
        )
    finally:
        for figure, *_rest in contracts:
            if isinstance(figure, Figure):
                plt.close(figure)


def test_pair_comparison_maps_stand_on_the_common_grid_with_one_header_and_a_lower_band(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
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
    finally:
        plt.close(figure)
    field_labels.set_label_style("name_symbol")  # long row labels with mathtext: they wrap between words, never inside "$...$"
    try:
        named = generation_inputs.plots.permeability.tensor_comparison(first, summary, second, summary, lock_scale=False)
        assert isinstance(named, Figure)
        labels = [text.get_text() for axis in named.axes for text in axis.texts if text.get_gid() == "channel-row-label"]
        assert len(labels) == rows
        assert all("\n" in label and all(line.count("$") % 2 == 0 for line in label.splitlines()) for label in labels)
        plt.close(named)
    finally:
        field_labels.set_label_style("symbol")


def test_summary_numbers_fit_their_cells_and_the_side_plot_legend_stands_inside_its_axis(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    No summary-table text, the widest numbers included, leaves its padded cell; the moisture relation plot carries its legend inside.

    The value cells stay white: a figure table has no key that would give a row-wise shade a meaning.
    """
    summary_table = generation_inputs.diagnostics.field_summary_comparison_table

    def widest(*args: Any, **kwargs: Any) -> Any:
        """Return the real summary with its widest numbers: four digits (1125 Pa, never e-notation) and a signed permeability."""
        table = summary_table(*args, **kwargs)
        rows = table.rows.copy()
        rows.iloc[0, :] = 1125.0
        rows.iloc[-1, :] = -1.234e-10
        return replace(table, rows=rows)

    monkeypatch.setattr(generation_inputs.diagnostics, "field_summary_comparison_table", widest)
    steady_first, steady_second = profile_records["steady_flow"]
    steady_mean = generation_inputs.diagnostics.build_dataset_diagnostics((steady_first, steady_second))
    transient_first, transient_second = profile_records["transient_drying"]
    transient_mean = generation_inputs.diagnostics.build_dataset_diagnostics((transient_first, transient_second))
    basic = generation_inputs.plots.spatial.basic_comparison(steady_first, steady_mean, steady_second, steady_mean, lock_scale=False)
    moisture = generation_inputs.plots.moisture.moisture_comparison(
        transient_first, transient_mean, transient_second, transient_mean, lock_scale=False
    )
    assert isinstance(basic, Figure)
    assert isinstance(moisture, Figure)
    try:
        for figure in (basic, moisture):
            figure.canvas.draw()
            axis = next(axis for axis in figure.axes if axis.tables)
            texts = {cell.get_text().get_text() for cell in axis.tables[0].get_celld().values()}
            assert {"1120", "\N{MINUS SIGN}1.23e\N{MINUS SIGN}10"} <= texts  # three significant digits; far below the row's power: compact
            for (row, column), cell in axis.tables[0].get_celld().items():
                room = (1.0 - 2.0 * Cell.PAD) * cell.get_width() * axis.get_window_extent().width  # the text's padding on both sides
                assert cell.get_text().get_window_extent().width <= room
                if row and column:
                    assert cell.get_facecolor() == to_rgba("white")
        phases = set(generation_inputs.plots.moisture.RELATION_PHASE_COLORS)
        (side,) = (axis for axis in moisture.axes if (found := axis.get_legend()) and {text.get_text() for text in found.get_texts()} == phases)
        legend = side.get_legend()
        assert legend is not None
        inside = side.get_window_extent()
        assert inside.x0 <= legend.get_window_extent().x0
        assert legend.get_window_extent().x1 <= inside.x1
    finally:
        plt.close(basic)
        plt.close(moisture)


def test_permeability_histograms_write_their_power_of_ten_into_the_unit_and_the_summary_names_its_quantities(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """The value axis carries no offset text and the factor stands in the unit bracket; the table rows carry display names and units."""
    first, second = profile_records["steady_flow"]
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    figure = generation_inputs.plots.permeability.tensor_comparison(first, summary, second, summary, lock_scale=False)
    assert isinstance(figure, Figure)
    try:
        figure.canvas.draw()
        rows = len(generation_inputs.plots.permeability.TENSOR_FIELDS)
        histograms = [axis for axis in figure.axes if axis.get_title().endswith("distribution")][:rows]
        assert len(histograms) == rows
        for axis in histograms:
            assert re.search(r"\[10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+ m²\]$", axis.get_xlabel())
            assert axis.xaxis.get_offset_text().get_text() == ""
        table_axis = next(axis for axis in figure.axes if axis.tables)
        cells = table_axis.tables[0].get_celld()
        labels = [cells[row, 0].get_text().get_text() for row in range(1, len(cells) // 5)]
        assert any("κxx" in label and "m²" in label for label in labels)
        assert not any("m^2" in label or "Kxx" in label for label in labels)
    finally:
        plt.close(figure)


def test_schedule_plot_preserves_semantic_windows_and_common_mean(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """Plot exact operating and first-hour data without mutating the source."""
    first, second = profile_records["transient_drying"]
    assert first.schedule is not None
    assert first.startup is not None
    source_schedule = np.array(first.schedule, copy=True)
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    figure = generation_inputs.plots.boundaries.schedule_comparison(
        first,
        summary,
        second,
        summary,
        same_dataset=True,
    )
    try:
        startup_end_h = first.startup.duration_h
        persisted_times_h = source_schedule[:, 0]
        expected_operating_h = persisted_times_h[persisted_times_h >= startup_end_h]
        display_times_h = np.linspace(0.0, 1.0, 61, dtype=np.float64)
        expected_early_minutes = 60.0 * display_times_h
        observed_supports = [np.asarray(line.get_xdata(), dtype=np.float64) for axis in figure.axes for line in axis.lines]
        assert any(np.array_equal(support, expected_operating_h) for support in observed_supports)
        assert any(np.array_equal(support, expected_early_minutes) for support in observed_supports)

        assert figure.axes[0].get_ylabel()
        assert not figure.axes[1].get_ylabel()  # the y label stands once per row, in its first column
        _assert_equal_panels_and_legend_column(figure)  # one key for all six panels, outside right
        phi_axis = next(axis for axis in figure.axes if axis.get_xlabel() == "Time [min]")  # the bottom row is the humidity row
        expected_first = generation_inputs.diagnostics.case_boundary_schedule(first, display_times_h)[:, 3]
        expected_second = generation_inputs.diagnostics.case_boundary_schedule(second, display_times_h)[:, 3]
        expected_mean = np.mean(
            np.stack(tuple(generation_inputs.diagnostics.case_boundary_schedule(record, display_times_h)[:, 3] for record in summary.records)),
            axis=0,
        )
        observed_phi = [np.asarray(line.get_ydata(), dtype=np.float64) for line in phi_axis.lines]
        for expected in (expected_first, expected_second, expected_mean):
            assert any(values.shape == expected.shape and np.allclose(values, 100.0 * expected) for values in observed_phi)

        assert expected_operating_h[0] == startup_end_h
        assert not np.any(expected_operating_h == 0.0)
        assert expected_early_minutes[0] == 0.0
        assert expected_early_minutes[-1] == 60.0
        assert 60.0 * startup_end_h in expected_early_minutes
        np.testing.assert_array_equal(first.schedule, source_schedule)
    finally:
        plt.close(figure)


def test_schedule_plot_draws_no_mean_of_a_one_case_dataset_on_either_side(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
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


def test_disabled_startup_plot_uses_regular_operation_without_hidden_support(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Treat a test-owned disabled ramp as operating from regular time zero."""
    config = lentil_generation_config(
        generation_config_factory,
        "transient_drying",
        startup_enabled=False,
        startup_duration_h=0.25,
    )
    records = []
    for case_index in (1, 2):
        bundle = generation.cases.case.generate_case_input_bundle(
            config,
            case_index,
            tmp_path / f"case_{case_index:04d}",
        )
        admitted = generation.cases.admission.admit_input_case(
            bundle.directory,
            source_id="disabled-startup-input",
            label="disabled startup diagnostic fixture",
            batch_storage_name=config.batch_storage_name,
            campaign_purpose=str(config.scientific_values["campaign_purpose"]),
        )
        records.append(generation_inputs.diagnostics.build_case_diagnostics(admitted))

    first, second = records
    summary = generation_inputs.diagnostics.build_dataset_diagnostics(records)
    source_schedule, canonical, output, startup = generation_inputs.diagnostics.transient_evidence(first)
    source_schedule = np.array(source_schedule, copy=True)
    assert startup.enabled is False
    np.testing.assert_array_equal(source_schedule, canonical)
    np.testing.assert_array_equal(canonical, output)

    figure = generation_inputs.plots.boundaries.schedule_comparison(
        first,
        summary,
        second,
        summary,
        same_dataset=True,
    )
    try:
        display_times_h = np.linspace(0.0, 1.0, 61, dtype=np.float64)
        observed_supports = [np.asarray(line.get_xdata(), dtype=np.float64) for axis in figure.axes for line in axis.lines]
        assert any(np.array_equal(support, source_schedule[:, 0]) for support in observed_supports)
        assert any(np.array_equal(support, 60.0 * display_times_h) for support in observed_supports)
        phi_axis = next(axis for axis in figure.axes if axis.get_xlabel() == "Time [min]")  # the bottom row is the humidity row
        expected_first = generation_inputs.diagnostics.case_boundary_schedule(first, display_times_h)[:, 3]
        expected_second = generation_inputs.diagnostics.case_boundary_schedule(second, display_times_h)[:, 3]
        observed_phi = [np.asarray(line.get_ydata(), dtype=np.float64) for line in phi_axis.lines]
        for expected in (expected_first, expected_second):
            assert any(values.shape == expected.shape and np.allclose(values, 100.0 * expected) for values in observed_phi)
        np.testing.assert_array_equal(first.schedule, source_schedule)
    finally:
        plt.close(figure)


def test_schedule_plot_marks_output_samples_apart_from_its_knots_and_shows_a_late_ramp_through_its_rejoin(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Quarter-hour output samples are markers beside the schedule line through its knots; a 1.5 h ramp shows on to the next whole hour."""
    config = lentil_generation_config(generation_config_factory, "transient_drying", startup_duration_h=1.5)
    bundle = generation.cases.case.generate_case_input_bundle(config, 1, tmp_path / "case_0001")
    admitted = generation.cases.admission.admit_input_case(
        bundle.directory,
        source_id="late-ramp-input",
        label="late-ramp diagnostic fixture",
        batch_storage_name=config.batch_storage_name,
        campaign_purpose=str(config.scientific_values["campaign_purpose"]),
    )
    payload = _mutable(admitted.payload)
    handoff = payload["schedule_diagnostics"]["boundary_handoff"]
    handoff["regular_output_time_policy"] = generation.cases.schedule.SEPARATE_OUTPUT_TIME_POLICY
    handoff["regular_output_grid"] = {"start_h": 0.0, "stop_h": 2.0, "interval_h": 0.25, "node_count": 9}
    record = generation_inputs.diagnostics.build_case_diagnostics(replace(admitted, payload=payload))
    _schedule, _canonical, output, startup = generation_inputs.diagnostics.transient_evidence(record)
    assert (startup.enabled, startup.t_end_h) == (True, 1.5)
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


def test_temperature_display_preserves_source_evidence(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """Display absolute temperatures in Celsius without altering persisted evidence."""
    first, second = profile_records["transient_drying"]
    assert first.startup is not None
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    values = np.asarray((273.15, 293.15))
    original_values = np.array(values, copy=True)
    assert generation_inputs.diagnostics.display_unit("T_in_base", "K") == "°C"
    assert generation_inputs.diagnostics.display_unit("T_in_amp", "K") == "K"
    np.testing.assert_allclose(
        generation_inputs.diagnostics.display_value("T_in_base", values, "K"),
        (0.0, 20.0),
    )
    np.testing.assert_array_equal(values, original_values)

    parameters = generation_inputs.diagnostics.parameter_comparison_table(
        first,
        summary,
        second,
        summary,
    ).rows
    boundaries = generation_inputs.diagnostics.boundary_comparison_table(
        first,
        summary,
        second,
        summary,
    ).rows
    baseline = parameters.loc[("Drying", "Inlet schedule", "Temperature baseline [°C]"), "Case A"]
    amplitude = parameters.loc[("Drying", "Inlet schedule", "Temperature amplitude [K]"), "Case A"]
    startup_temperature = boundaries.loc[("Drying", "Inlet temperature", "Start [°C]"), "Case A"]
    startup_delta = boundaries.loc[("Drying", "Inlet temperature", "Startup change [K]"), "Case A"]
    assert baseline == pytest.approx(first.case.payload["sampled_values"]["T_in_base"] - 273.15)
    assert amplitude == first.case.payload["sampled_values"]["T_in_amp"]
    assert startup_temperature == pytest.approx(first.startup.variables["T_in_bc"].start - 273.15)
    assert startup_delta == first.startup.variables["T_in_bc"].delta
    # Relative humidity reads % RH with its startup change in pp; the wet-basis target reads % w.b.
    humidity_start = boundaries.loc[("Drying", "Relative humidity", "Start [% RH]"), "Case A"]
    humidity_change = boundaries.loc[("Drying", "Relative humidity", "Startup change [pp]"), "Case A"]
    assert humidity_start == pytest.approx(100.0 * first.startup.variables["phi_in_bc"].start)
    assert humidity_change == pytest.approx(100.0 * first.startup.variables["phi_in_bc"].delta)
    target = parameters.loc[("Drying", "Initial state / sorption", "Target moisture, wet basis [% w.b.]"), "Case A"]
    assert target == pytest.approx(100.0 * first.case.payload["sampled_values"]["X_target_wb"])


def test_schedule_plot_rejects_mismatched_startup_durations(
    profile_records: dict[
        str,
        tuple[
            generation_inputs.diagnostics.GenerationInputDiagnostics,
            generation_inputs.diagnostics.GenerationInputDiagnostics,
        ],
    ],
) -> None:
    """Reject comparisons whose persisted startup semantics disagree."""
    first, second = profile_records["transient_drying"]
    assert second.startup is not None
    summary = generation_inputs.diagnostics.build_dataset_diagnostics((first, second))
    changed_second = replace(
        second,
        startup=replace(second.startup, duration_h=second.startup.duration_h + 0.1),
    )
    with pytest.raises(ValueError, match="different persisted startup policies"):
        generation_inputs.plots.boundaries.schedule_comparison(
            first,
            summary,
            changed_second,
            summary,
            same_dataset=True,
        )


def test_candidate_outcome_rates_keep_attempts_pending_and_selection_separate() -> None:
    """A failed attempt is not a terminal failed candidate or a selected success."""
    from src.analysis.generation_inputs import generation_input_sources as sources  # noqa: PLC0415

    rows = tuple(
        {
            "task": "transient_drying",
            "campaign_name": "example",
            "source_name": "example__" + "a" * 16,
            "material_family": "lentil",
            "domain_profile": "reference_range",
            "case_id": f"case_{index:04d}",
            "origin": "primary",
            "design_key": "lhs",
            "outcome": outcome,
            "selected": outcome == "successful",
            "attempts": ({"class": "license"}, {"class": "technical"}),
            "failure": {"stage": "solver", "class": "numerical", "reason_code": "nonconvergence"} if outcome == "failed" else None,
            "parameters": {"kappa": 2.0 + index},
            "parameter_units": {"kappa": "m^2"},
        }
        for index, outcome in enumerate(("successful", "failed", "failed", "pending"), start=1)
    )
    catalog = sources.CampaignOutcomeCatalog(rows)
    failed = sources.query_campaign_outcomes(catalog, task="transient_drying", source_name="example__" + "a" * 16, outcome="failed")
    assert len(failed) == 2
    assert not any(row["selected"] for row in failed)
    rates = sources.campaign_outcome_rates(rows).iloc[0]
    assert rates["successful"] == 1
    assert rates["failed"] == 2
    assert rates["pending"] == 1
    assert rates["success_fraction_terminal"] == pytest.approx(1 / 3)
    reasons = sources.campaign_failure_rates(rows).iloc[0]
    assert reasons["reason_code"] == "nonconvergence"
    assert reasons["terminal_candidates"] == 3
    assert reasons["reason_fraction_terminal"] == pytest.approx(2 / 3)
    parameters = sources.outcome_parameter_values(rows, "kappa", "m^2")
    np.testing.assert_array_equal(parameters["failed"], (4.0, 5.0))
    assert sources.outcome_parameter_values(rows, "kappa", "1")["failed"].size == 0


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


def test_parameter_groups_follow_the_table_sections() -> None:
    """Parameters group by table section in table order; a name the tables do not list follows as ``Other``."""
    groups = generation_input_table_schema.grouped_parameters(_SCRAMBLED_PARAMETERS)
    assert {section: [name for name, _unit in group] for section, group in groups.items()} == {
        "Airflow": ["kappa_mean"],
        "Drying": ["initial_moisture.mean_db"],
        "Other": ["zeta"],
    }
    assert list(groups) == ["Airflow", "Drying", "Other"]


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
    from src.analysis.generation_inputs import generation_input_sources as sources  # noqa: PLC0415

    rows = [
        {**row, "parameters": {"T_in_base": 300.0}, "parameter_units": {"T_in_base": "K"}}
        for row in _parameter_rows()
        if row["outcome"] in {"successful", "failed"}
    ]
    parameter = ("T_in_base", "K")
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


def test_outcome_parameter_distribution_panel_names_its_own_n_when_it_draws_fewer_candidates_than_the_scope() -> None:
    """Only a panel that draws fewer candidates than the legend counts names its own n, in its title where no legend covers it."""
    from collections import Counter  # noqa: PLC0415

    from src.analysis.generation_inputs import generation_input_sources as sources  # noqa: PLC0415

    rows = list(_parameter_rows())
    rows[3] = {**rows[3], "parameters": {key: value for key, value in rows[3]["parameters"].items() if key != "zeta"}}
    values = {parameter: sources.outcome_parameter_values(rows, *parameter) for parameter in _SCRAMBLED_PARAMETERS}
    figure = generation_inputs.plots.overview.outcome_parameter_distributions(values, Counter(row["outcome"] for row in rows))
    try:
        titles = [axis.get_title() for axis in figure.axes if axis.get_visible()]
        assert {title.split(" (n = ")[0]: " (n = " in title for title in titles} == {
            "kappa_mean": False,
            "initial_moisture.mean_db": False,
            "zeta": True,
        }
        assert not any(axis.texts for axis in figure.axes)
    finally:
        plt.close(figure)


def test_outcome_parameter_distributions_draw_one_panel_per_parameter_with_one_set_of_counts() -> None:
    """A parameter without values draws no panel; the legend carries the scope's outcome counts for all panels; the y label stands once per row."""
    from src.analysis.generation_inputs import generation_input_sources as sources  # noqa: PLC0415

    rows = _parameter_rows()
    chosen = (*_SCRAMBLED_PARAMETERS, ("missing", "1"))
    values = {parameter: sources.outcome_parameter_values(rows, *parameter) for parameter in chosen}
    counts = {"successful": 1, "failed": 2, "pending": 1}
    figure = generation_inputs.plots.overview.outcome_parameter_distributions(values, counts)
    try:
        panels = [axis for axis in figure.axes if axis.get_visible()]
        assert [axis.get_title() for axis in panels] == _PARAMETER_ORDER
        _assert_equal_panels_and_legend_column(figure)
        assert sorted(text.get_text() for text in figure.legends[0].get_texts()) == ["Failed (n=2)", "Pending (n=1)", "Successful (n=1)"]
        assert panels[0].get_ylabel()
        assert not panels[1].get_ylabel()
    finally:
        plt.close(figure)


def test_campaign_outcome_parameter_choice_is_grouped_by_section_and_starts_empty() -> None:
    """The parameter disclosure offers the sampled parameters by table section, draws none until chosen and reports a change once."""
    from src.analysis.generation_inputs import generation_input_sources as sources  # noqa: PLC0415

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


@pytest.mark.usefixtures("unencoded_figures")
def test_superseded_live_render_cannot_replace_latest_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """A newer selection can finish while an older render is still returning."""
    from src.analysis.generation_inputs import generation_input_panel as panel  # noqa: PLC0415

    class LocalControls:
        rows = ()
        popovers = ()
        status = ui_controls.StatusLine()
        callback: Callable[[], None] = lambda: None

        def set_callback(self, callback: Callable[[], None]) -> None:
            self.callback = callback

    local = LocalControls()
    old_figure = plt.figure()
    latest_figure = plt.figure()
    exports = {"plot_name": "candidate_view", "fig": None}
    published = _record_shows(monkeypatch)
    calls = 0

    def render() -> Figure:
        nonlocal calls
        calls += 1
        if calls == 1:
            local.callback()
            return old_figure
        return latest_figure

    view = panel._live_view(local, render, export_state=exports, export_plot_name="candidate_view", export_title="Candidate")
    try:
        assert exports["fig"] is latest_figure
        assert old_figure not in published
        assert latest_figure in published
    finally:
        view.widget.close()
        plt.close(old_figure)
        plt.close(latest_figure)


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
    """A figure delivered together with further items is published under the same newest-wins rule as a lone figure."""
    from src.analysis.generation_inputs import generation_input_panel as panel  # noqa: PLC0415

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
        # No output widget anywhere: VS Code's Jupyter extension stalls on output-capture updates (item 177).
        assert any(isinstance(item, widgets.Image) for item in _walk(shell))
        assert not any(isinstance(item, widgets.Output) for item in _walk(shell))
    finally:
        plt.close("all")
    (written,) = (tmp_path / "notebooks").iterdir()
    assert written.name.startswith("transient_schedules_")
    assert written.suffix == ".pdf"


@pytest.mark.usefixtures("unencoded_figures")
def test_deactivation_supersedes_a_render_in_flight() -> None:
    """A render that is still running when its view is hidden cannot publish into the shared export state."""
    from src.analysis.generation_inputs import generation_input_panel as panel  # noqa: PLC0415

    local = _StubControls()
    figures = [plt.figure(), plt.figure()]
    exports: dict[str, Any] = {"plot_name": "candidate_view", "fig": None}
    holder: list[ui_panel.ViewPanel] = []
    calls = 0

    def render() -> Figure:
        nonlocal calls
        calls += 1
        if calls == 2:
            holder[0].deactivate()
        return figures[calls - 1]

    view = panel._live_view(local, render, export_state=exports, export_plot_name="candidate_view", export_title="Candidate")
    holder.append(view)
    try:
        assert exports["fig"] is figures[0]
        local.callback()
        assert calls == 2
        assert exports["fig"] is figures[0]
    finally:
        view.widget.close()
        for figure in figures:
            plt.close(figure)


@pytest.mark.usefixtures("unencoded_figures")
def test_registered_views_build_as_view_panels_and_publish_their_figures(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog,
) -> None:
    """Every maintained view is a view panel that renders without failure; a figure view exports its figure."""
    from src.analysis.generation_inputs import generation_input_panel as panel  # noqa: PLC0415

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
    from src.analysis.generation_inputs import generation_input_panel as panel  # noqa: PLC0415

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
    from types import SimpleNamespace  # noqa: PLC0415

    from src.analysis.generation_inputs import generation_input_panel as panel  # noqa: PLC0415
    from src.analysis.generation_inputs import generation_input_sources as sources  # noqa: PLC0415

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
    from src.analysis.generation_inputs import generation_input_controls as controls  # noqa: PLC0415

    sobol = next(dataset for dataset in dataset_catalog.datasets if dataset.profile_id == "steady_flow")
    sources = tuple(
        replace(source, _resolved_config={**source.resolved_config_evidence(), "sampling": {"recipe": "authored_point_list"}})
        for source in sobol.publications
    )
    catalog = generation_inputs.sources.GenerationInputDatasetCatalog(generation.cases.admission.InputSourceDiscovery(sources, ()))
    ((label, key),) = catalog.dataset_options()

    assert (sobol.sampling_regime, catalog.dataset(key).sampling_regime) == ("test", "point_list")
    assert label.startswith("Airflow · Lentil · Point List · ")
    block = controls._dataset_block(catalog, "Dataset", key)
    assert [item.value for item in _walk(block.body) if isinstance(item, widgets.HTML)] == ["<b>Point List</b>"]
    assert generation_inputs.diagnostics.dataset_caption(catalog.dataset_diagnostics(key)) == "Airflow · Lentil · Point List"
