"""Protect transient completed-output EDA semantics and steady compatibility.

Responsibilities:
  - Check completed-source dispatch, exact-time trajectories, target outcomes, and spatial maps
  - Check that state trajectories take the documented drying windows: one below 72 h, else the first day in hours, the middle
    in days and the last day before each distinct case end, with the cases counted per window; and that the authored
    schedules keep their start-up and exact-support clock up to an exact stop between stored states
  - Check that a time without a two-case neighbour draws its whole q10-q90 range as one unclipped interval, and that the count
    strip steps through every stored time of a window with its contributing cases
  - Check that an emptied time axis clears only its own time, never the availability message on the shared status line
  - Check the aggregate state rows over the drying phase: reached cases only at their nearest stored states, censored ones,
    a reached case stored only at its origin and a case whose completion record the Dataset validator refuses counted, not
    pooled, schedules kept in hours, and the phase offered only where every case carries completion evidence

Design principles:
  - Physical support and steady compatibility survive display transformations

This module does NOT:
  - Forward-fill completed cases or change source arrays
"""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm
from matplotlib.figure import Figure
from matplotlib.text import Text

from src import common, datasets, domain, generation
from src.analysis.catalog import analysis_catalog_transient as catalog_transient
from src.analysis.eda import dataframe as eda_dataframe
from src.analysis.eda import eda_capabilities as capabilities
from src.analysis.eda import eda_selection as selection
from src.analysis.eda import eda_sources as sources
from src.analysis.eda import eda_tables
from src.analysis.eda import eda_transient as transient
from src.analysis.eda import eda_viewers as viewers
from src.analysis.eda import eda_workspace as workspace
from src.analysis.eda.plots import eda_plot_transient as transient_plots
from src.analysis.ui import analysis_ui_controls as ui_controls
from src.datasets.packages import dataset_packages_trajectory as trajectory

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.transforms import Bbox

    from src.analysis.ui.analysis_ui_time import Completion


def _never_loaded() -> eda_tables.EDATable:
    """Stand in for the loader of a view whose label alone is under test."""
    raise AssertionError


@pytest.fixture
def transient_frame(transient_package: dict[str, Any]) -> eda_tables.EDATable:
    """Return one fully interpreted current Source case EDA table."""
    storage_root = transient_package["root"]
    source_selector = transient_package["source_selectors"][0]
    rows = generation.publication.catalog.list_campaign_cases("transient_drying", transient_package["source_campaign"], storage_root=storage_root)
    row = next(row for row in rows if all(row[key] == value for key, value in source_selector.items()))
    source_case = sources.GeneratedOutputEDACase(case_id=str(row["case_id"]), case_index=1, row=dict(row))
    batch = sources.GeneratedOutputEDABatch(
        generation_root=common.paths.get_generation_root(storage_root=storage_root),
        batch_id=f"transient_drying__{source_selector['campaign_name']}__{row['material_family']}",
        campaign_name=str(source_selector["campaign_name"]),
        source_name=transient_package["source_campaign"],
        campaign_digest=str(source_selector["campaign_digest"]),
        campaign_purpose="source_generation",
        simulation_profile="transient_drying",
        available_learning_views=("transient_drying",),
        material_family=str(row["material_family"]),
        domain_profile=str(row["domain_profile"]),
        sampling_regime=str(row["sampling_regime"]),
        cases=(source_case,),
        candidate_rows=(dict(row),),
        storage_root=storage_root,
    )
    task = domain.tasks.registry.get_task("transient_drying")
    frame, logs = eda_dataframe.generate_eda_dataframe_from_completed_cases(batch, task=task, show_progress=False, max_cases=1)
    assert any("completed trajectories" in line for line in logs)
    assert "case_family" not in frame.rows.iloc[0]["meta"]
    assert frame.rows.iloc[0]["meta"]["parameter_units"]["T_init"] == "K"
    return frame


def _tight_bbox(axis: Axes, renderer: RendererBase) -> Bbox:
    """Return the axis' tight bounding box, which exists once the axis is drawn."""
    bbox = axis.get_tightbbox(renderer)
    assert bbox is not None
    return bbox


def _row_start(axis: Axes) -> int:
    """Return the first grid row of an axis that sits in a grid."""
    spec = axis.get_subplotspec()
    assert spec is not None
    return spec.rowspan.start


def _widget_descriptions(widget: Any) -> set[str]:
    """Collect descriptions recursively from one widget tree."""
    descriptions = {str(widget.description)} if hasattr(widget, "description") else set()
    for child in getattr(widget, "children", ()):
        descriptions.update(_widget_descriptions(child))
    return descriptions


def _widgets_by_description(widget: Any, description: str) -> list[Any]:
    """Collect widgets with one description from a nested test panel."""
    matches = [widget] if getattr(widget, "description", None) == description else []
    for child in getattr(widget, "children", ()):
        matches.extend(_widgets_by_description(child, description))
    return matches


def _widget_by_description(widget: Any, description: str) -> Any:
    """Return one uniquely described widget from a nested test panel."""
    matches = _widgets_by_description(widget, description)
    if len(matches) != 1:
        raise LookupError(description)
    return matches[0]


def _is_shown(widget: Any, description: str, hidden: bool = False) -> bool:
    """Return whether the described widget exists and no box on its way from ``widget`` is hidden."""
    hidden = hidden or widget.layout.display == "none"
    if getattr(widget, "description", None) == description:
        return not hidden
    return any(_is_shown(child, description, hidden) for child in getattr(widget, "children", ()))


def _without_pressure(table: eda_tables.EDATable) -> eda_tables.EDATable:
    """Return the first case of ``table`` without its static pressure, which its field categories no longer declare."""
    row = copy.deepcopy(table.rows.iloc[0].to_dict())
    row["static_fields"].pop("p")
    categories = dict(table.metadata.field_categories or {})
    categories["static_spatial"] = tuple(field for field in categories["static_spatial"] if field != "p")
    metadata = replace(table.metadata, field_categories=MappingProxyType(categories))
    return eda_tables.EDATable(pd.DataFrame([row], index=table.rows.index.copy()), metadata)


def _adaptive_catalog(
    frames: tuple[tuple[str, eda_tables.EDATable], ...],
) -> selection.GeneratedOutputEDACatalog:
    """Build one test-owned lazy transient catalog without storage discovery."""
    case = SimpleNamespace(case_index=1, case_id="case_0001")
    views = []
    for position, (label, frame) in enumerate(frames):
        batch = SimpleNamespace(
            simulation_profile="transient_drying",
            available_learning_views=("transient_drying",),
            batch_id=f"batch-{position}",
            campaign_name=f"campaign-{position}",
            campaign_digest="a" * 64,
            campaign_purpose="family_generalization",
            domain_profile="reference_range",
            material_family="lentil",
            selected_case_count=1,
            cases=(case,),
        )
        views.append(
            selection.GeneratedOutputEDAView(
                label=label,
                batch=cast("Any", batch),
                case_limit=None,
                loader=lambda current=frame: current,
            )
        )
    source_catalog = sources.GeneratedOutputEDACatalog(
        batches=(),
        issues=(),
        discovered_campaign_count=0,
        discovered_candidate_count=0,
        total_issue_count=0,
    )
    return selection.GeneratedOutputEDACatalog(
        views,
        source_catalog=source_catalog,
    )


def test_physical_time_channel_and_view_control_contracts(
    transient_frame: eda_tables.EDATable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve exact time, channel state, and aggregate/single-case behavior."""
    assert transient.resolve_dynamic_channels(transient_frame) == (
        "T",
        "phi",
        "w_surf",
        "w_int",
    )

    render_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        viewers.ui.viewers,
        "render_view",
        lambda *_args, **kwargs: render_calls.append(kwargs),
    )
    catalog = _adaptive_catalog((("Drying · Lentil · fg · ID", transient_frame),))
    state = selection.GeneratedOutputSelectionState(catalog)
    snapshot_viewer = viewers.make_transient_case_view(
        catalog=catalog,
        selection_state=state,
        kind="snapshot",
        export_state={"fig": None, "plot_name": "snapshot", "title": "snapshot"},
        export_plot_name="snapshot",
        export_title="snapshot",
    ).widget
    assert not _is_shown(snapshot_viewer, "Lock color scale")
    assert _is_shown(snapshot_viewer, "Time [h]")
    time_control = _widget_by_description(snapshot_viewer, "Time [h]")
    assert not any(isinstance(widget, widgets.Play) for widget in _walk_widgets(snapshot_viewer))
    retained_channel = _widget_by_description(snapshot_viewer, "φ [% RH]")
    retained_channel.value = False
    time_control.value = 1.1
    assert time_control.value == 1.0
    assert retained_channel.value is False
    assert state.physical_time_selection("transient_snapshot") == 1.0
    assert render_calls

    trajectory_viewer = viewers.make_transient_case_view(
        catalog=catalog,
        selection_state=state,
        kind="trajectory",
        export_state=None,
        export_plot_name=None,
        export_title=None,
    ).widget
    scope = next(widget for widget in _walk_widgets(trajectory_viewer) if isinstance(widget, widgets.ToggleButtons))
    assert scope.value == "aggregate"
    assert _is_shown(trajectory_viewer, "Cases")
    assert not _is_shown(trajectory_viewer, "Case")
    scope.value = "single"
    assert _is_shown(trajectory_viewer, "Case")
    assert not _is_shown(trajectory_viewer, "Cases")
    assert not any(getattr(widget, "description", "") == "Time [h]" for widget in _walk_widgets(trajectory_viewer))


def test_leaving_a_transient_snapshot_for_a_steady_only_selection_keeps_the_availability_message(
    transient_frame: eda_tables.EDATable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The emptied time axis clears only its own time from the shared status line, never the controls' availability message."""
    monkeypatch.setattr(viewers.ui.viewers, "render_view", lambda *_args, **_kwargs: True)
    timed = _adaptive_catalog((("Drying · Lentil · fg · ID", transient_frame),))
    profile = {"batch_id": "steady", "simulation_profile": "steady_flow", "available_learning_views": ("steady_flow",)}
    first = timed.views[0]
    assert isinstance(first, selection.GeneratedOutputEDAView)
    batch = cast("Any", SimpleNamespace(**{**vars(first.batch), **profile}))
    steady = selection.GeneratedOutputEDAView(label="Airflow · Lentil", batch=batch, case_limit=None, loader=_never_loaded)
    catalog = selection.GeneratedOutputEDACatalog((*timed.views, steady), source_catalog=timed.source_catalog)
    state = selection.GeneratedOutputSelectionState(catalog)
    state.select_datasets((timed.views[0].key,))
    view = viewers.make_transient_case_view(
        catalog=catalog, selection_state=state, kind="snapshot", export_state=None, export_plot_name=None, export_title=None
    )
    assert view.status.text.startswith("Time")
    state.select_datasets((steady.key,))
    assert view.status.text == "No selected datasets provide this diagnostic."


def _walk_widgets(widget: Any) -> tuple[Any, ...]:
    """Return one nested widget tree for structural control assertions."""
    children = tuple(getattr(widget, "children", ()))
    return (widget, *(descendant for child in children for descendant in _walk_widgets(child)))


def test_spectral_scope_and_orientation_keep_functional_state(
    transient_frame: eda_tables.EDATable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switch spectral scope and pass the special orientation explicitly."""
    catalog = _adaptive_catalog((("Drying · Lentil · fg · ID", transient_frame),))
    state = selection.GeneratedOutputSelectionState(catalog)
    render_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        viewers.ui.viewers,
        "render_view",
        lambda *_args, **kwargs: render_calls.append(kwargs),
    )
    orientation = ui_controls.dropdown(("cross_stream_along_flow", "flow_across_cross_stream"), description="Orientation")

    viewer = viewers.make_spectral_view(
        catalog=catalog,
        selection_state=state,
        single_plot_function=cast("Any", lambda **_kwargs: None),
        aggregate_plot_function=cast("Any", lambda **_kwargs: None),
        semantic_controls={"orientation": orientation},
        export_state=None,
        export_plot_name=None,
        export_title=None,
    ).widget
    scope = next(widget for widget in _walk_widgets(viewer) if isinstance(widget, widgets.ToggleButtons))
    assert scope.value == "aggregate"
    assert _is_shown(viewer, "Cases")
    assert not _is_shown(viewer, "Case")
    orientation.value = "flow_across_cross_stream"
    assert render_calls[-1]["kwargs"]["orientation"] == "flow_across_cross_stream"
    scope.value = "single"
    assert _is_shown(viewer, "Case")
    assert not _is_shown(viewer, "Cases")


def test_mixed_spatial_selection_keeps_union_channels_without_fabrication(
    transient_frame: eda_tables.EDATable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep transient union fields selected only for datasets that provide them."""
    reduced_frame = _without_pressure(transient_frame)
    catalog = _adaptive_catalog(
        (("Reference", transient_frame), ("Reduced", reduced_frame)),
    )
    state = selection.GeneratedOutputSelectionState(catalog)
    render_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        viewers.ui.viewers,
        "render_view",
        lambda *_args, **kwargs: render_calls.append(kwargs),
    )
    spatial_viewer = viewers.make_spatial_case_view(
        catalog=catalog,
        selection_state=state,
        export_state={"fig": None, "plot_name": "spatial", "title": "spatial"},
        export_plot_name="spatial",
        export_title="spatial",
    ).widget
    assert isinstance(_widget_by_description(spatial_viewer, "p [Pa]"), widgets.Checkbox)
    resolution = transient_plots.capabilities.resolve_fields(
        {"Reference": transient_frame, "Reduced": reduced_frame},
        view="spatial_map",
        requested=("p",),
    )
    assert resolution.datasets_by_field["p"] == ("Reference",)
    assert resolution.omitted_by_field["p"] == ("Reduced",)

    reduced_key = catalog.views[1].key
    state.select_datasets((reduced_key,))
    assert _widgets_by_description(spatial_viewer, "p [Pa]") == []
    state.select_datasets(tuple(view.key for view in catalog.views))
    assert isinstance(_widget_by_description(spatial_viewer, "p [Pa]"), widgets.Checkbox)
    assert render_calls


def test_failing_field_resolution_is_shown_in_the_view_and_clears_the_export(
    transient_frame: eda_tables.EDATable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Channel resolution after a selection change fails inside the view, not in the selection callback."""
    monkeypatch.setattr(viewers.ui.viewers, "render_view", lambda *_args, **_kwargs: None)
    catalog = _adaptive_catalog((("Reference", transient_frame), ("Second", transient_frame)))
    state = selection.GeneratedOutputSelectionState(catalog)
    state.select_datasets((catalog.views[0].key,))
    export_state: dict[str, Any] = {"fig": None, "figures": (), "plot_name": "spatial", "title": "spatial"}
    view = viewers.make_spatial_case_view(
        catalog=catalog, selection_state=state, export_state=export_state, export_plot_name="spatial", export_title="spatial"
    )
    export_state["fig"] = Figure()

    def unreadable(*_args: Any, **_kwargs: Any) -> None:
        message = "fields unreadable"
        raise RuntimeError(message)

    monkeypatch.setattr(viewers.capabilities, "resolve_fields", unreadable)
    state.select_datasets(tuple(item.key for item in catalog.views))

    assert view.failure.shown
    assert "fields unreadable" in view.failure.widget.value
    assert export_state["fig"] is None


@pytest.mark.usefixtures("unencoded_figures")
def test_failure_supersedes_a_render_in_flight(transient_frame: eda_tables.EDATable, monkeypatch: pytest.MonkeyPatch) -> None:
    """A render that is still running when a newer selection fails cannot clear the failure or export the old selection."""
    catalog = _adaptive_catalog((("Reference", transient_frame), ("Second", transient_frame)))
    state = selection.GeneratedOutputSelectionState(catalog)
    state.select_datasets((catalog.views[0].key,))
    calls = 0

    def unreadable(*_args: Any, **_kwargs: Any) -> None:
        message = "fields unreadable"
        raise RuntimeError(message)

    def plot(**_kwargs: Any) -> Figure:
        nonlocal calls
        calls += 1
        if calls == 2:
            monkeypatch.setattr(viewers.capabilities, "resolve_fields", unreadable)
            state.select_datasets(tuple(item.key for item in catalog.views))
        return Figure()

    monkeypatch.setattr(viewers.plots.transient, "plot_spatial_field_comparison", plot)
    export_state: dict[str, Any] = {"fig": None, "figures": (), "plot_name": "spatial", "title": "spatial"}
    view = viewers.make_spatial_case_view(
        catalog=catalog, selection_state=state, export_state=export_state, export_plot_name="spatial", export_title="spatial"
    )
    assert calls == 1
    assert isinstance(export_state["fig"], Figure)

    _widget_by_description(view.widget, "Lock color scale").value = True

    assert calls == 2
    assert view.failure.shown
    assert export_state["fig"] is None


@pytest.mark.usefixtures("unencoded_figures")
def test_published_tensor_view_steps_stored_transitions_with_the_time_navigator(
    transient_package: dict[str, Any],
) -> None:
    """A transient package shows the time navigator over its pair start times at the stored interval and names the pair and step it plots."""
    prepared = workspace.prepare_published_dataset_eda_workspace(storage_root=transient_package["root"], max_cases=1)
    assert prepared.selection_state is not None
    package = prepared.catalog.views[0]
    export_state: dict[str, Any] = {"fig": None, "figures": (), "plot_name": "tensor", "title": "Tensor"}

    view = viewers.make_published_tensor_view(
        catalog=prepared.catalog,
        selection_state=prepared.selection_state,
        export_state=export_state,
        export_plot_name="tensor",
        export_title="Tensor",
    )
    try:
        assert not view.failure.shown
        assert _is_shown(view.widget, "Time [h]")
        assert isinstance(export_state["fig"], Figure)
        times = tuple(float(value) for value in package.load().rows.iloc[0]["time"]["regular_state_hours"])
        assert len(times) > 2
        _widget_by_description(view.widget, "Time [h]").value = times[-2]
        assert f"Time {times[-2]:g} h, pair step {times[-1] - times[-2]:g} h" in view.status.text
        assert "→" not in view.status.text
        title = export_state["fig"].get_suptitle()
        assert f"{times[-2]:g} h → {times[-1]:g} h" in title
    finally:
        plt.close("all")


def test_target_attainment_censoring_grouping_exclusions_and_runtime_separation(
    transient_frame: eda_tables.EDATable,
) -> None:
    """Keep canonical target, censoring, physical duration, and runtime distinct."""
    reached = copy.deepcopy(transient_frame.rows.iloc[0].to_dict())
    reached["runtime"]["comsol_process_seconds"] = 12.0
    unreached = copy.deepcopy(reached)
    unreached["meta"]["material_family"] = "chickpea"
    series_hours = unreached["completion"]["wet_fraction_series"]["time_hours"]
    unreached["completion"].update(
        {
            "target_reached": False,
            "right_censored": True,
            "time_to_target_hours": None,
            "stop_offset_hours": None,
            "wet_fraction_series": {"time_hours": series_hours, "f_wet_dm": np.linspace(1.0, 0.07, series_hours.size)},
            "final_wet_fraction": 0.07,
            "target_wet_fraction_limit": 0.05,
        }
    )
    rows = pd.DataFrame(
        [reached, unreached],
        index=pd.Index(["case_0001", "case_0002"], name="sample_id"),
    )
    metadata = replace(
        transient_frame.metadata,
        loaded_case_count=2,
        available_case_count=3,
        total_discovered_case_count=3,
        exclusion_reasons=MappingProxyType({"bounded_prefix": 1}),
    )
    diagnostic = transient.target_attainment_diagnostic(eda_tables.EDATable(rows, metadata))
    assert diagnostic.summary["reached_count"] == 1
    assert diagnostic.summary["unreached_count"] == 1
    assert diagnostic.summary["excluded_count"] == 1
    assert diagnostic.summary["reached_percentage"] == 50.0
    assert diagnostic.summary["reached_percentage_denominator"] == ("eligible_target_diagnostic_cases")
    assert diagnostic.reached_distribution["count"] == 1
    assert diagnostic.cases.loc[diagnostic.cases["case_id"] == "case_0002", "time_to_target_hours"].isna().all()
    gaps = dict(zip(diagnostic.cases["case_id"], diagnostic.cases["final_target_gap"], strict=True))
    assert gaps["case_0001"] < 0.0
    assert gaps["case_0002"] > 0.0
    assert diagnostic.groups["case_count"].sum() == 2
    assert diagnostic.exclusion_reasons == {"bounded_prefix": 1}
    assert diagnostic.cases["comsol_process_seconds"].eq(12.0).all()
    assert diagnostic.cases["queue_wait_seconds"].isna().all()

    unreported = eda_tables.EDATable(rows, replace(metadata, failed_case_count=None))  # a missing count is no zero
    with pytest.raises(ValueError, match=r"canonical_generation_hdf5.*failed_case_count"):
        transient.target_attainment_diagnostic(unreported)


def test_steady_dataframe_behavior_remains_unchanged() -> None:
    """Retain steady field order, values, speed derivation, and metadata columns."""
    task = domain.tasks.registry.get_task("steady_flow")
    shape = (2, 3)
    row = {
        **{name: np.full(shape, index + 1.0, dtype=np.float32) for index, name in enumerate(task.input_names)},
        **{name: np.full(shape, index + 10.0, dtype=np.float32) for index, name in enumerate(task.output_names)},
        "meta": {"case_id": "case_0001"},
    }
    loaded = {
        "task": task,
        "sample_ids": ["case_0001"],
        "rows": [row],
        "available_case_count": 1,
        "total_discovered_case_count": 1,
        "failed_case_count": 0,
        "incomplete_case_count": 0,
        "invalid_case_count": 0,
        "exclusion_reasons": {},
        "case_accounting_scope": "test_owned_discovery",
        "analysis_representation": "steady_field_rows",
        "dataset_backend": "test_owned_backend",
        "generated_batch_identity": {"batch_manifest_identity_sha256": "f" * 64},
        "manifest_sha256": "d" * 64,
        "generation_root": Path("/synthetic"),
    }
    frame, _logs = eda_dataframe._steady_dataframe(loaded, batch_name="synthetic_steady", task=task)
    assert tuple(frame.rows.columns) == (*task.input_names, *task.output_names, "meta", "U")
    np.testing.assert_allclose(frame.rows.iloc[0]["U"], np.hypot(frame.rows.iloc[0]["u"], frame.rows.iloc[0]["v"]))
    assert frame.metadata.field_names == (*task.input_names, *task.output_names, "U")
    assert frame.metadata.spatial_shape == shape
    assert frame.metadata.failed_case_count == 0

    del loaded["failed_case_count"]
    with pytest.raises(ValueError, match=r"'synthetic_steady'.*failed_case_count"):
        eda_dataframe._steady_dataframe(loaded, batch_name="synthetic_steady", task=task)


def test_hdf5_and_pt_stored_cases_give_equal_frames_after_selected_source_cleanup(
    transient_package: dict[str, Any],
) -> None:
    """Produce equal semantic EDA from the stored case of real HDF5 and PT views, then use PT alone."""
    storage_root = transient_package["root"]
    dataset_id = transient_package["train_dataset"]
    index_path = common.paths.resolve_dataset_path("transient_drying", dataset_id, dataset_root=storage_root / "02_datasets")
    case = trajectory.load_transient_case_index(index_path)["cases"][0]
    keys = ("simulation_case_id", "case_input_id", "source_batch_id", "material_family", "source_simulation_profile")
    provenance = {key: case[key] for key in keys}
    sampling = datasets.contracts.transient.TransientSamplingSpec(mode="one_step_transition")
    frames = []
    for runtime_type in (datasets.runtime.transient.TransientPhysicalDataset, datasets.runtime.transient.TransientPTShardDataset):
        runtime = runtime_type(index_path, sampling=sampling, time_steps_h=None, source_root=storage_root, case_ids=(case["package_case_id"],))
        try:
            stored = runtime.read_stored_case(case["package_case_id"])
            horizon = runtime.configured_regular_horizon
            frames.append(transient.frame_from_stored_cases([(stored, provenance)], backend="test", configured_horizon_hours=horizon))
        finally:
            runtime.close()
        selected_source = storage_root / str(case["source_relative_path"])
        selected_source.unlink(missing_ok=True)
    hdf5_frame, pt_frame = frames
    assert not selected_source.exists()
    for category in ("state_trajectories", "static_fields", "scalar_conditioning"):
        left = hdf5_frame.rows.iloc[0][category]
        right = pt_frame.rows.iloc[0][category]
        assert left.keys() == right.keys()
        for name in left:
            np.testing.assert_allclose(left[name], right[name], rtol=0.0, atol=0.0)
    for frame in frames:
        np.testing.assert_array_equal(frame.rows.iloc[0]["inlet_conditioning"]["schedule"].values, stored.schedule.values)


def test_a_quarter_hour_stored_case_shows_a_pair_of_any_whole_multiple_of_its_interval() -> None:
    """A pair's step is the time between its stored positions; its boundary row comes from the inlet schedule, and a wrong clock fails."""
    contract = datasets.contracts.transient
    stored = contract.StoredTransientCase(
        package_case_id="quarter",
        states=np.arange(5 * 4 * 2 * 3, dtype=np.float32).reshape(5, 4, 2, 3),
        state_time=np.arange(5) * 0.25,
        stored_interval_h=0.25,
        static=np.ones((7, 2, 3), dtype=np.float32),
        scalars=np.ones(8, dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, 0.5, 1.0]), np.array([[300.0, 0.01], [310.0, 0.012], [320.0, 0.014]])),
        exact_stop_time=None,
        exact_stop_state=None,
    )
    frame = transient.frame_from_stored_cases([(stored, {"simulation_case_id": "quarter"})], backend="test", configured_horizon_hours=1.0)
    frame = replace(frame, metadata=replace(frame.metadata, dataset_view="transient_drying"))
    values = {(value.group, value.name): value for value in eda_dataframe.published_tensor_values(frame, "quarter", positions=(1, 3))}
    np.testing.assert_array_equal(values["state", "T"].array, stored.states[1, 0])
    np.testing.assert_array_equal(values["next_state", "T"].array, stored.states[3, 0])
    boundary = {name[1]: float(value.array) for name, value in values.items() if name[0] == "boundary"}
    assert (boundary["T_in_bc_t_n"], boundary["T_in_bc_t_n_plus_1"], boundary["T_in_bc_step_mean"]) == pytest.approx((305.0, 315.0, 310.0))
    frame.rows.iloc[0]["time"]["stored_interval_hours"] = 0.5
    with pytest.raises(ValueError, match="not regular"):
        eda_dataframe.published_tensor_values(frame, "quarter", positions=(0, 1))


def test_supported_schedule_stops_at_exact_final_time_without_mutating_source(
    transient_frame: eda_tables.EDATable,
) -> None:
    """Clip one schedule at exact simulated support and reject extrapolation."""
    row = transient_frame.rows.loc["case_0001"]
    source_time = np.array(row["schedule"]["t"], copy=True)
    source_values = np.array(row["schedule"]["T_in_bc"], copy=True)
    exact_final = float(row["completion"]["physical_duration_hours"])

    series = transient.supported_schedule_series(
        transient_frame,
        "case_0001",
        "T_in_bc",
    )

    assert series.final_time_hours == pytest.approx(exact_final)
    assert series.physical_time_hours[-1] == pytest.approx(exact_final)
    assert np.all(series.physical_time_hours <= exact_final)
    assert series.values[-1] == pytest.approx(np.interp(exact_final, source_time, source_values))  # noqa: PD011 -- dataclass values is a NumPy array
    np.testing.assert_array_equal(row["schedule"]["t"], source_time)
    np.testing.assert_array_equal(row["schedule"]["T_in_bc"], source_values)
    with pytest.raises(ValueError, match="outside simulated support"):
        series.value_at(exact_final + 1.0e-6)


def test_aggregate_schedule_drops_completed_cases_without_forward_fill() -> None:
    """Aggregate only schedules whose exact simulated support includes the time, in the main and the start-up window of the schedules."""
    supported = (
        transient.SupportedScheduleSeries(
            quantity="T_in_bc",
            unit="K",
            physical_time_hours=np.asarray((0.0, 1.0, 1.25)),
            values=np.asarray((290.0, 291.0, 291.25)),
            final_time_hours=1.25,
        ),
        transient.SupportedScheduleSeries(
            quantity="T_in_bc",
            unit="K",
            physical_time_hours=np.asarray((0.0, 1.0, 2.0, 2.5)),
            values=np.asarray((300.0, 301.0, 302.0, 302.5)),
            final_time_hours=2.5,
        ),
    )
    main, startup = transient_plots.time_axis.STARTUP_WINDOWS

    physical_time, q10, median, q90, contributors = transient_plots._aggregate_supported_schedule(supported, main)

    np.testing.assert_allclose(physical_time, (1.0, 1.25, 2.0, 2.5))
    np.testing.assert_array_equal(contributors, (2, 2, 1, 1))
    assert physical_time[-1] == pytest.approx(2.5)
    assert median[-1] == pytest.approx(302.5)
    assert q10[-1] == pytest.approx(302.5)
    assert q90[-1] == pytest.approx(302.5)
    early_time, *_quantiles, early_contributors = transient_plots._aggregate_supported_schedule(supported, startup)
    np.testing.assert_allclose(early_time, (0.0, 1.0))
    np.testing.assert_array_equal(early_contributors, (2, 2))


def test_a_sparse_schedule_draws_its_segment_on_both_sides_of_the_startup_boundary() -> None:
    """A schedule with nodes only at 0 h and its stop at 24.5 h gets the 1 h edge in both windows, so each draws its segment."""
    sparse = transient.SupportedScheduleSeries(
        quantity="T_in_bc", unit="K", physical_time_hours=np.asarray((0.0, 24.5)), values=np.asarray((290.0, 339.0)), final_time_hours=24.5
    )
    main, startup = transient_plots.time_axis.STARTUP_WINDOWS
    for window, expected in ((startup, (0.0, 1.0)), (main, (1.0, 24.5))):
        times, _q10, median, _q90, contributors = transient_plots._aggregate_supported_schedule((sparse,), window)
        np.testing.assert_allclose(times, expected)
        np.testing.assert_allclose(median, [290.0 + 2.0 * hour for hour in expected])
        np.testing.assert_array_equal(contributors, (1, 1))


def test_inlet_pressure_profile_uses_the_authoritative_spatial_coordinate(
    transient_frame: eda_tables.EDATable,
) -> None:
    """Extract the inlet-pressure line on its stored spatial support."""
    row = cast("pd.Series[Any]", transient_frame.rows.loc["case_0001"])
    inlet_coordinate, pressure = capabilities.inlet_pressure_boundary(
        transient_frame,
        row,
    )
    static = row["static_fields"]

    np.testing.assert_array_equal(inlet_coordinate, static["x"][0, :])
    np.testing.assert_array_equal(pressure, static["p_in_bc"][0, :])


def test_trajectory_time_views_split_exact_support_at_one_hour() -> None:
    """Split at one hour without adding or changing stored coordinates."""
    physical_time = np.asarray((0.0, 0.25, 1.0, 2.5, 8.0))
    values = np.asarray((10.0, 11.0, 12.0, 13.0, 14.0))
    original_time = physical_time.copy()
    original_values = values.copy()

    main, startup = transient_plots._split_physical_time_support(
        physical_time,
        values,
    )

    np.testing.assert_array_equal(main[0], (1.0, 2.5, 8.0))
    np.testing.assert_array_equal(main[1][0], (12.0, 13.0, 14.0))
    np.testing.assert_array_equal(startup[0], (0.0, 0.25, 1.0))
    np.testing.assert_array_equal(startup[1][0], (10.0, 11.0, 12.0))
    assert set(main[0]).union(startup[0]).issubset(set(physical_time))
    np.testing.assert_array_equal(physical_time, original_time)
    np.testing.assert_array_equal(values, original_values)


def _case_at_hours(position: int, hours: np.ndarray, interval_h: float, *, horizon: float) -> dict[str, Any]:
    """Return the catalog's synthetic Source case ``position`` with its states and schedule at exactly ``hours``, stored every ``interval_h``."""
    case = cast("dict[str, Any]", catalog_transient._eda_case(position, 0.0))
    case["state_trajectories"] = {
        name: np.stack([states[0] * (1.0 + 0.001 * step) for step in range(hours.size)]) for name, states in case["state_trajectories"].items()
    }
    valid = {"valid_state_mask": np.ones(hours.size, dtype=bool), "trajectory_length": hours.size, "configured_horizon_hours": horizon}
    case["time"] = {**case["time"], "regular_state_hours": hours, "stored_interval_hours": interval_h, **valid}
    case["schedule"] = {"t": hours, "T_in_bc": 300.0 + hours / 10.0, "omega_in_bc": np.full(hours.size, 0.006)}
    case["completion"] = {**case["completion"], "physical_duration_hours": float(hours[-1])}
    return case


def _frame_of(cases: list[dict[str, Any]]) -> eda_tables.EDATable:
    """Return a table of ``cases``, named ``case_0001`` onwards, with the metadata of the catalog's synthetic Source tables."""
    rows = pd.DataFrame(cases, index=pd.Index([f"case_{position:04d}" for position in range(1, len(cases) + 1)], name="sample_id"))
    return eda_tables.EDATable(rows, next(iter(catalog_transient._eda_datasets().values())).metadata)


def _frame_at_hours(stored: list[np.ndarray], intervals: list[float] | None = None) -> eda_tables.EDATable:
    """Return a table of one ``_case_at_hours`` case per entry of ``stored``, each stored every entry of ``intervals`` (default 1 h)."""
    horizon = max(float(hours[-1]) for hours in stored)
    cases = zip(stored, intervals or [1.0] * len(stored), strict=True)
    return _frame_of([_case_at_hours(position, hours, step, horizon=horizon) for position, (hours, step) in enumerate(cases)])


def _hourly_frame(ends: tuple[float, ...]) -> eda_tables.EDATable:
    """Return the synthetic table of ``_frame_at_hours`` with one case per entry of ``ends``, stored hourly up to its whole-hour end."""
    return _frame_at_hours([np.arange(end + 1.0) for end in ends])


def _summary_state_row(frame: eda_tables.EDATable) -> tuple[Figure, list[Axes], list[Axes]]:
    """Draw the aggregate temperature trajectories of a ``_frame_at_hours`` table and return the figure, its state row and its count strip."""
    label = "Lentil, ID"
    figure = transient_plots.plot_state_trajectory_summary(
        datasets={label: frame}, max_cases=len(frame.rows), styles=transient_plots.batch_styles({label: "lentil"}), channels=("T",)
    )
    return figure, figure.axes[-6:-3], figure.axes[-3:]  # the windows of the last row and of its count strip


def test_a_window_of_one_stored_time_draws_its_state_and_count_as_unclipped_points_and_one_case_no_range() -> None:
    """
    A case stored every 24 h to its 72 h end: the first window holds 0 and 24 h, the middle and the last window one time each.

    A line needs two times, so each draws its state and its count as a point, unclipped, as a lone time may sit on the window's
    frame; the first window keeps its line. One contributing case draws no q10-q90 range anywhere.
    """
    figure, state, strip = _summary_state_row(_frame_at_hours([np.arange(0.0, 73.0, 24.0)], [24.0]))
    try:
        for row in (state, strip):
            lines = [axis.get_lines()[0] for axis in row]
            assert [line.get_marker() != "None" for line in lines] == [
                False,
                True,
                True,
            ]  # a lone time is drawn as a point, the first window as a line
            assert [line.get_clip_on() for line in lines] == [True, False, False]
            assert [np.asarray(line.get_xdata()).tolist() for line in lines[1:]] == [[48.0], [72.0]]
        assert not any(collection.get_paths() for axis in state for collection in axis.collections)
    finally:
        plt.close(figure)


def test_a_time_whose_neighbours_lack_a_second_case_draws_its_range_as_one_unclipped_interval_and_no_band() -> None:
    """
    Cases stored every 12 h to 96 h, every 12 h to 24 h and every 24 h to 72 h; their different ends count the last day before each.

    A band needs adjacent times with two contributing cases: the first day keeps its band, while 48 h of the middle (the 96 h and
    the 72 h case, between times of the 96 h case alone) and the end of the last day (0 h before the 96 h and the 72 h end, beside
    the 96 h case's 12 h before its end) each draw their range as one vertical interval, unclipped, and no band, from the q10 to
    the q90 of the two cases' displayed means there. The count strip steps through every stored time of a window with its
    number of contributing cases.
    """
    frame = _frame_at_hours([np.arange(0.0, 97.0, 12.0), np.arange(0.0, 25.0, 12.0), np.arange(0.0, 73.0, 24.0)], [12.0, 12.0, 24.0])
    means = [capabilities.field_display_trajectory(frame, capabilities.case_row(frame, case), "T")[:2] for case in frame.rows.index]
    figure, (first, middle, last), strip = _summary_state_row(frame)
    try:
        assert not any(isinstance(collection, (PolyCollection, LineCollection)) for collection in first.collections)  # edge lines, no fill
        assert len(first.get_lines()) == 3  # the median and the two edges of the band
        for axis, position, hours in ((middle, 48.0, {0: 48.0, 2: 48.0}), (last, 0.0, {0: 96.0, 2: 72.0})):
            assert not any(isinstance(collection, PolyCollection) for collection in axis.collections)
            (interval,) = [collection for collection in axis.collections if isinstance(collection, LineCollection)]
            q10, q90 = np.quantile([float(means[case][1][means[case][0] == hour][0]) for case, hour in hours.items()], (0.1, 0.9))
            assert q10 < q90
            (segment,) = interval.get_segments()
            np.testing.assert_allclose(segment, [[position, q10], [position, q90]], rtol=1e-12)
            assert not interval.get_clip_on()
        steps = [axis.get_lines()[0] for axis in strip]
        assert {line.get_drawstyle() for line in steps} == {"steps-post"}
        assert [(np.asarray(line.get_xdata()).tolist(), np.asarray(line.get_ydata()).tolist()) for line in steps] == [
            ([0.0, 12.0, 24.0], [3, 2, 3]),
            ([36.0, 48.0, 60.0, 72.0], [1, 2, 1, 1]),
            ([-12.0, 0.0], [1, 2]),
        ]
    finally:
        plt.close(figure)


def test_the_ranges_of_two_datasets_are_edge_lines_in_their_own_color_and_the_key_and_note_say_so() -> None:
    """Two datasets over the same hours draw no fill that could mix; each range is two thin edge lines in its dataset's color and line style."""
    frame = _hourly_frame((30.0, 30.0))
    datasets = {"Lentil, ID": frame, "Chickpea, ID": frame}
    styles = transient_plots.batch_styles(
        {"Lentil, ID": "lentil", "Chickpea, ID": "chickpea"}, roles={"Lentil, ID": "id", "Chickpea, ID": "material_ood"}
    )
    figure = transient_plots.plot_state_trajectory_summary(datasets=datasets, max_cases=2, styles=styles, channels=("T",))
    try:
        state = figure.axes[-2]  # a run below 72 h has one state window: the last state row, above its count strip
        assert not any(isinstance(collection, PolyCollection) for axis in figure.axes for collection in axis.collections)
        for label, style in styles.items():
            edges = [
                line for line in state.get_lines() if line.get_color() == style.color and line.get_linewidth() == transient_plots._BAND_EDGE_LINEWIDTH
            ]
            assert len(edges) == 2, label  # two edges beside the median
            assert {line.get_linestyle() for line in edges} == {style.linestyle}, label
        entries = {text.get_text() for legend in figure.legends for text in legend.get_texts()}
        assert "q10-q90 over cases" in entries
        note = " ".join(str(cast("Any", artist).get_text()) for artist in figure.artists if hasattr(artist, "get_text"))
        assert "q10-q90 over cases: thin edge lines in each Dataset's colour" in note
    finally:
        plt.close(figure)


def test_a_range_time_without_finite_bounds_leaves_its_neighbours_as_vertical_intervals() -> None:
    """A fully masked time between two supported ones breaks the edges, so each neighbour draws its range as an interval, not a lone edge point."""
    figure, axis = plt.subplots()
    try:
        times, lower, upper = np.array([0.0, 1.0, 2.0]), np.array([0.0, np.nan, 0.0]), np.array([1.0, np.nan, 1.0])
        transient_plots._draw_range(axis, times, lower, upper, np.ones(3, dtype=bool), transient_plots.batch_styles({"A": "lentil"})["A"])
        assert not axis.get_lines()
        (interval,) = [collection for collection in axis.collections if isinstance(collection, LineCollection)]
        np.testing.assert_array_equal(np.asarray(interval.get_segments()), [[[0.0, 0.0], [0.0, 1.0]], [[2.0, 0.0], [2.0, 1.0]]])
    finally:
        plt.close(figure)


def test_a_case_below_72_h_shows_its_states_in_one_whole_run_window_without_a_startup_panel(transient_frame: eda_tables.EDATable) -> None:
    """A run below 72 h has one state window from 0 h to its last stored state in hours; no start-up panel stands beside it."""
    label = "Drying · Lentil · ID"
    figure = transient_plots.plot_state_trajectory_comparison(
        datasets={label: transient_frame}, case_ids={label: "case_0001"}, styles=transient_plots.batch_styles({label: None}), channels=("T",)
    )
    try:
        end = transient.available_physical_times(transient_frame, "case_0001", include_exact_stop=False)[-1]
        (window,) = transient_plots.time_axis.drying_windows(end, before_end=False)
        (state,) = [axis for axis in figure.axes if cast("Any", axis.get_subplotspec()).get_gridspec().ncols == 1]
        assert (state.get_title(), state.get_xlim(), state.get_xlabel()) == (window.title, (0.0, end), "Time [h]")
    finally:
        plt.close(figure)


def _stopped_between_stored_states() -> eda_tables.EDATable:
    """Return the catalog's reached Source case with its states stored every 12 h to 24 h, its exact stop at 24.5 h and schedule nodes to 48 h."""
    case = cast("dict[str, Any]", catalog_transient._eda_case(0, 0.0))
    case["exact_stop"] = {"time_hours": 24.5, "state": {name: states[-1] for name, states in case["state_trajectories"].items()}}
    case["schedule"] = {**case["schedule"], "t": np.asarray((0.0, 1.0, 48.0))}
    case["completion"] = {**case["completion"], "physical_duration_hours": 24.5}
    rows = pd.DataFrame([case], index=pd.Index(["case_0001"], name="sample_id"))
    return eda_tables.EDATable(rows, next(iter(catalog_transient._eda_datasets().values())).metadata)


def test_schedules_keep_their_start_up_and_exact_support_clock_up_to_a_stop_between_stored_states() -> None:
    """
    With states stored to 24 h and the exact stop at 24.5 h, the state row takes the drying window to 24 h.

    The authored schedules keep their start-up window and their main window up to the exact stop, as one exact case and as
    the aggregate with its count strips.
    """
    frame = _stopped_between_stored_states()
    label = "Lentil, ID"
    styles = transient_plots.batch_styles({label: "lentil"})
    figures = (
        transient_plots.plot_state_trajectory_comparison(datasets={label: frame}, case_ids={label: "case_0001"}, styles=styles, channels=("T",)),
        transient_plots.plot_state_trajectory_summary(datasets={label: frame}, max_cases=1, styles=styles, channels=("T",)),
    )
    try:
        windows = transient_plots.time_axis.STARTUP_WINDOWS
        for figure in figures:
            specs = {axis: cast("Any", axis.get_subplotspec()) for axis in figure.axes}
            schedules = [axis for axis, spec in specs.items() if spec.get_gridspec().ncols == len(windows)]
            assert [axis.get_title() for axis in schedules[: len(windows)]] == [window.title for window in windows]
            main = [axis for axis in schedules if specs[axis].colspan.start == 0]  # every schedule row and count strip of the main window
            assert all(np.asarray(axis.get_lines()[-1].get_xdata())[-1] == 24.5 for axis in main)
            assert all(axis.get_xlim() == (1.0, 24.5) for axis in main)
            assert all(axis.get_xlim() == (0.0, 24.0) for axis, spec in specs.items() if spec.get_gridspec().ncols == 1)
    finally:
        for figure in figures:
            plt.close(figure)


def test_aggregate_trajectories_of_unequal_runs_share_the_documented_windows_and_count_the_last_day_before_each_end() -> None:
    """
    Runs of 100 h, 80.5 h, 40 h and 20 h share the first 24 h in hours, the middle in days and the last 24 h before each end.

    The 80.5 h case is stored every half hour, the others hourly. Every stored time lies in one window: all four cases count
    on the whole hours of the first day up to the 20 h case's end, the half-hourly case alone on its half hours; it leaves the
    middle after its own cutoff at 56.5 h and holds every half hour of the last day before its end; the 40 h case enters the
    last day after hour 24; every terminal state meets at 0 h before the end. The key names the datasets and the statistics
    drawn.
    """
    frame = _frame_at_hours([np.arange(101.0), np.arange(0.0, 81.0, 0.5), np.arange(41.0), np.arange(21.0)], [1.0, 0.5, 1.0, 1.0])
    figure = transient_plots.plot_state_trajectory_summary(
        datasets={"Lentil, ID": frame}, max_cases=4, styles=transient_plots.batch_styles({"Lentil, ID": "lentil"}), channels=("T",)
    )
    try:
        windows = transient_plots.time_axis.drying_windows(100.0, before_end=True)
        assert [axis.get_title() for axis in figure.axes[-6:-3]] == [window.title for window in windows]  # the state row, the last one
        strips = figure.axes[-3:]  # its count strip in the three windows
        assert [axis.get_xlabel() for axis in strips] == ["Time [h]", "Time [d]", "Time before end [h]"]
        (first,), (middle,), (last,) = (axis.get_lines() for axis in strips)
        hours = np.arange(0.0, 24.5, 0.5)
        np.testing.assert_array_equal(first.get_xdata(), hours)
        np.testing.assert_array_equal(first.get_ydata(), np.where(hours == np.round(hours), np.where(hours <= 20.0, 4, 3), 1))
        hours = np.r_[np.arange(24.5, 57.0, 0.5), np.arange(57.0, 77.0)]
        np.testing.assert_array_equal(middle.get_xdata(), hours)
        np.testing.assert_array_equal(middle.get_ydata(), np.where((hours == np.round(hours)) & (hours <= 56.0), 2, 1))
        before_end = np.arange(-23.5, 0.5, 0.5)
        whole = before_end == np.round(before_end)
        np.testing.assert_array_equal(last.get_xdata(), before_end)
        # The 80.5 h case on every half hour, the 100 h case on whole hours, the 40 h case on whole hours from -15 h.
        np.testing.assert_array_equal(last.get_ydata(), 1 + whole.astype(int) + (whole & (before_end >= -15.0)))
        assert figure.legends[0].get_title().get_text() == "Dataset"
        entries = {text.get_text() for legend in figure.legends for text in legend.get_texts()}
        assert {"Median over cases", "q10-q90 over cases", "n(t): contributors (strip below each row)"} <= entries
    finally:
        plt.close(figure)


def test_ends_that_differ_by_less_than_a_microhour_still_count_the_last_day_before_each_end() -> None:
    """
    Ends of 80 h and 80.0000001 h, a drift the hourly clock admits, are distinct ends, so the last day counts before each.

    The terminal states meet at 0 h before the end, n = 2.
    """
    frame = _frame_at_hours([np.arange(81.0), np.r_[np.arange(80.0), 80.0 + 1e-7]])
    figure = transient_plots.plot_state_trajectory_summary(
        datasets={"Lentil, ID": frame}, max_cases=2, styles=transient_plots.batch_styles({"Lentil, ID": "lentil"}), channels=("T",)
    )
    try:
        last = figure.axes[-1]  # the count strip of the state row in the last window
        assert last.get_xlabel() == "Time before end [h]"
        (counts,) = last.get_lines()
        assert (np.asarray(counts.get_xdata())[-1], np.asarray(counts.get_ydata())[-1]) == (0.0, 2)
    finally:
        plt.close(figure)


@pytest.mark.usefixtures("unencoded_figures")
def test_single_case_views_name_the_shared_case_number_in_their_title(transient_frame: eda_tables.EDATable, monkeypatch: pytest.MonkeyPatch) -> None:
    """The map, snapshot and trajectory figures of one case end their title with its number, and the spatial view passes the selected one."""
    label = "Drying · Lentil · ID"
    common = {"datasets": {label: transient_frame}, "case_ids": {label: "case_0001"}, "case_number": 7}
    styles = transient_plots.batch_styles({label: None})
    figures = (
        transient_plots.plot_spatial_field_comparison(**common, fields=("T",), physical_time_hours=1.0),
        transient_plots.plot_state_snapshot_comparison(**common, physical_time_hours=1.0, styles=styles, channels=("T",)),
        transient_plots.plot_state_trajectory_comparison(**common, styles=styles, channels=("T",)),
    )
    try:
        assert all(any("Case 7" in text.get_text() for text in figure.findobj(Text)) for figure in figures)
    finally:
        plt.close("all")

    catalog = _adaptive_catalog(((label, transient_frame),))
    state = selection.GeneratedOutputSelectionState(catalog)
    state.select_datasets((catalog.views[0].key,))
    passed: list[Any] = []

    def plot(**kwargs: Any) -> Figure:
        passed.append(kwargs["case_number"])
        return Figure()

    monkeypatch.setattr(viewers.plots.transient, "plot_spatial_field_comparison", plot)
    export_state: dict[str, Any] = {"fig": None, "figures": (), "plot_name": "spatial", "title": "spatial"}
    viewers.make_spatial_case_view(
        catalog=catalog, selection_state=state, export_state=export_state, export_plot_name="spatial", export_title="spatial"
    )
    assert passed == [state.selection.case_number]
    assert passed[0] is not None


def test_changed_transient_plot_builders_preserve_authoritative_time_support(
    transient_frame: eda_tables.EDATable,
) -> None:
    """Build the changed plot paths without drawing or resampling source time."""
    row = transient_frame.rows.loc["case_0001"]
    stored_time = np.array(row["time"]["regular_state_hours"], copy=True)
    schedule_time = np.array(row["schedule"]["t"], copy=True)
    figures = (
        transient_plots.plot_spatial_field_comparison(
            datasets={"Drying · Lentil · ID": transient_frame},
            case_ids={"Drying · Lentil · ID": "case_0001"},
            fields=("T",),
            physical_time_hours=1.0,
        ),
        transient_plots.plot_state_snapshot_comparison(
            datasets={"Drying · Lentil · ID": transient_frame},
            case_ids={"Drying · Lentil · ID": "case_0001"},
            physical_time_hours=1.0,
            styles=transient_plots.batch_styles({"Drying · Lentil · ID": None}),
            channels=("T",),
        ),
        transient_plots.plot_state_trajectory_comparison(
            datasets={"Drying · Lentil · ID": transient_frame},
            case_ids={"Drying · Lentil · ID": "case_0001"},
            styles=transient_plots.batch_styles({"Drying · Lentil · ID": None}),
            channels=("T",),
        ),
    )
    try:
        np.testing.assert_array_equal(
            row["time"]["regular_state_hours"],
            stored_time,
        )
        np.testing.assert_array_equal(row["schedule"]["t"], schedule_time)
    finally:
        for figure in figures:
            plt.close(figure)


def test_spatial_map_grid_has_a_unit_bar_per_map_and_an_empty_unavailable_cell(transient_frame: eda_tables.EDATable) -> None:
    """Rows are fields and columns datasets on the common geometry: every map has its own unit bar, an unavailable cell stays empty."""
    reduced = _without_pressure(transient_frame)
    figure = transient_plots.plot_spatial_field_comparison(
        datasets={"A": transient_frame, "B": reduced}, case_ids={"A": "case_0001", "B": "case_0001"}, fields=("T", "p"), physical_time_hours=1.0
    )
    try:
        maps = [axis for axis in figure.axes if axis.get_aspect() == 1.0 and axis.collections]
        bars = [axis for axis in figure.axes if axis.get_aspect() != 1.0 and axis.get_visible() and axis.get_ylabel()]
        assert len(maps) == len(bars) == 3  # T for both datasets, p only for the one that provides it
        assert all(axis.get_ylabel().endswith("]") for axis in bars)
        assert any("unavailable" in text.get_text() for axis in figure.axes for text in axis.texts)
    finally:
        plt.close(figure)


def test_dataset_styles_take_the_material_color_and_the_line_style_and_hatch_of_the_evaluation_role() -> None:
    """Batches of one material share its color and take their roles' line style and hatch; without a role a batch is solid whatever its label."""
    semantics = transient_plots.visual_semantics
    materials = set(semantics.MATERIAL_COLORS.values())
    assert not materials & set(transient_plots._ORDER_COLORS)
    styles = transient_plots.batch_styles(
        {"B": "chickpea", "A": "chickpea", "C": "lentil", "D": "unregistered", "E": None, "F": "lentil"},
        roles={"B": "id", "A": "material_ood", "C": "parameter_ood", "F": None},
    )
    assert styles["A"].color == styles["B"].color == semantics.material_color("chickpea")
    for label, role in (("A", "material_ood"), ("B", "id"), ("C", "parameter_ood")):
        assert (styles[label].linestyle, styles[label].hatch) == (semantics.ROLE_LINESTYLES[role], semantics.ROLE_HATCHES[role])
    assert {(styles[label].linestyle, styles[label].hatch) for label in "DEF"} == {("-", "")}
    assert styles["C"].color == styles["F"].color == semantics.material_color("lentil")
    assert styles["D"].color != styles["E"].color
    assert {styles["D"].color, styles["E"].color} <= set(transient_plots._ORDER_COLORS)
    unassigned = transient_plots.batch_styles({"A": "chickpea", "B": "chickpea"})
    assert unassigned["A"].linestyle == unassigned["B"].linestyle  # the label order never sets a line style
    assert unassigned["A"].color == semantics.material_color("chickpea") != unassigned["B"].color  # only a shade tells a twin package apart


def test_trajectory_summary_over_the_phase_pools_only_reached_cases_and_keeps_the_schedules_in_hours() -> None:
    """
    Each batch's reached 24 h case enters all 20 phase points of the state row; its 48 h censored case is counted in the note, not pooled.

    Stored every 12 h, the reached case gives its origin state up to τ = 0.25, its 12 h state up to τ = 0.75 (a tie goes to the
    earlier state) and its 24 h state beyond. The schedule rows stay on the clock with their own time label, as bands of the
    cases still running.
    """
    frames = catalog_transient._eda_datasets()
    styles = transient_plots.batch_styles(dict.fromkeys(frames, "lentil"))
    figure = transient_plots.plot_state_trajectory_summary(datasets=frames, max_cases=2, styles=styles, channels=("T",), time_axis="phase")
    try:
        (phase_strip,) = [axis for axis in figure.axes if axis.get_xlabel() == "τ = t / t_end [-]"]  # the time label sits under the strip
        (phase_axis,) = [axis for axis in figure.axes if axis.get_title() == transient_plots.time_axis.PHASE_WINDOW.title]
        assert phase_strip.get_ylabel() == "n(τ)"
        grid = transient_plots.time_axis.PHASE_GRID
        means = [line for line in phase_axis.get_lines() if np.array_equal(line.get_xdata(), grid)]
        assert len(means) == len(frames)
        for line, frame in zip(means, frames.values(), strict=True):
            _times, case_means, *_extrema = capabilities.field_display_trajectory(frame, capabilities.case_row(frame, "case_0001"), "T")
            np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=np.float64), case_means[np.repeat([0, 1, 2], (5, 10, 5))])
        counts = [line for axis in figure.axes if axis.get_ylabel() == "n(τ)" for line in axis.get_lines()]
        assert counts
        assert all(np.array_equal(line.get_ydata(), np.ones(grid.size)) for line in counts)
        assert any(axis.get_xlabel().startswith("Time") for axis in figure.axes)  # the schedule rows keep hours
        note = " ".join(" ".join(str(cast("Any", artist).get_text()) for artist in figure.artists if hasattr(artist, "get_text")).split())
        assert "t_end 24-24 h, median 24 h; 1 reached, 1 censored not pooled" in note
    finally:
        plt.close(figure)


def test_the_phase_view_counts_a_reached_case_stored_only_at_its_origin_and_pools_the_others() -> None:
    """
    A reached case that stops at 0.1 h on its 0.25 h clock stores only t = 0, so it has no drying phase τ = t / t_end.

    The default phase view still draws: the hourly 24 h case enters every phase point, and the note counts the other one out.
    """
    early = _case_at_hours(1, np.zeros(1), 0.25, horizon=24.0)
    early["exact_stop"] = {"time_hours": 0.1, "state": {name: states[0] for name, states in early["state_trajectories"].items()}}
    early["schedule"] = {"t": np.array([0.0, 1.0]), "T_in_bc": np.array([300.0, 300.1]), "omega_in_bc": np.full(2, 0.006)}
    crossing = 0.1 * 0.95 / 0.96  # f_wet_dm falls from 1 at 0 h to 0.04 at the stop, through the limit 0.05
    early["completion"] = {
        **early["completion"],
        "target_reached": True,
        "right_censored": False,
        "physical_duration_hours": 0.1,
        "time_to_target_hours": crossing,
        "stop_offset_hours": 0.1 - crossing,
        "wet_fraction_series": {"time_hours": np.asarray([0.0, 0.1]), "f_wet_dm": np.asarray([1.0, 0.04])},
        "final_wet_fraction": 0.04,
    }
    frame = _frame_of([_case_at_hours(0, np.arange(25.0), 1.0, horizon=24.0), early])
    label = "Lentil, ID"
    styles = transient_plots.batch_styles({label: "lentil"})
    figure = transient_plots.plot_state_trajectory_summary(datasets={label: frame}, max_cases=2, styles=styles, channels=("T",), time_axis="phase")
    try:
        counts = [line for axis in figure.axes if axis.get_ylabel() == "n(τ)" for line in axis.get_lines()]
        assert counts
        assert all(np.array_equal(line.get_ydata(), np.ones(transient_plots.time_axis.PHASE_GRID.size)) for line in counts)
        note = " ".join(" ".join(str(cast("Any", artist).get_text()) for artist in figure.artists if hasattr(artist, "get_text")).split())
        assert "1 reached, 1 reached stored at t = 0 only (no τ) not pooled" in note
    finally:
        plt.close(figure)


def test_a_case_whose_completion_record_the_dataset_validator_refuses_is_unknown_and_not_pooled() -> None:
    """A reached record whose time to target misses the crossing of its own series is counted as unknown, never pooled as reached."""
    valid = _case_at_hours(0, np.arange(25.0), 1.0, horizon=24.0)
    refused = copy.deepcopy(valid)
    refused["completion"] = {**refused["completion"], "time_to_target_hours": 22.75, "stop_offset_hours": 1.25}
    completion: list[Completion] = [transient.case_completion(row) for _case, row in _frame_of([valid, refused]).rows.iterrows()]
    assert completion == ["reached", "unknown"]
    hours = [np.arange(25.0)] * 2
    *_quantiles, cohort = transient.aggregate_phase_series(hours, hours, completion)
    assert (cohort.cases, cohort.unknown) == ((0,), 1)


@pytest.mark.parametrize("evidence", [True, False])
def test_the_trajectory_viewer_offers_the_drying_phase_only_where_every_case_carries_completion_evidence(
    evidence: bool, transient_frame: eda_tables.EDATable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The trajectory viewer offers the drying phase only where every selected frame carries completion evidence.

    With it the clock choice shows and the phase is drawn by default; beside a frame without it (a published Dataset) the
    choice is hidden and the view draws hours, and the plot asked directly for the phase names that frame.
    """
    render_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(viewers.ui.viewers, "render_view", lambda *_args, **kwargs: render_calls.append(kwargs))
    published_rows = transient_frame.rows.copy()
    published_rows["completion"] = None
    published = replace(transient_frame, rows=published_rows)
    frames = {"Generated": transient_frame, **({} if evidence else {"Published": published})}
    catalog = _adaptive_catalog(tuple(frames.items()))
    viewer = viewers.make_transient_case_view(
        catalog=catalog,
        selection_state=selection.GeneratedOutputSelectionState(catalog),
        kind="trajectory",
        export_state=None,
        export_plot_name=None,
        export_title=None,
    ).widget
    (clock,) = [widget for widget in _walk_widgets(viewer) if isinstance(widget, widgets.ToggleButtons) and widget.value == "phase"]
    assert (clock.layout.display != "none") is evidence
    assert render_calls[-1]["kwargs"]["time_axis"] == ("phase" if evidence else "hours")
    if not evidence:
        styles = transient_plots.batch_styles(dict.fromkeys(frames, "lentil"))
        with pytest.raises(ValueError, match=r"\['Published'\] lack completion evidence"):
            transient_plots.plot_state_trajectory_summary(datasets=frames, max_cases=1, styles=styles, channels=("T",), time_axis="phase")


def test_trajectory_lines_keep_batch_colors_and_line_styles_with_n_t_on_every_row_and_one_outside_legend(
    transient_frame: eda_tables.EDATable,
) -> None:
    """Batches of one material in two roles draw one color in two line styles; n(t) has a strip below every row; the legend sits right of all axes."""
    frames: dict[str, eda_tables.EDATable] = dict.fromkeys(("A", "B"), transient_frame)
    styles = transient_plots.batch_styles({"A": "chickpea", "B": "chickpea"}, roles={"A": "id", "B": "parameter_ood"})
    figure = transient_plots.plot_state_trajectory_summary(datasets=frames, max_cases=1, styles=styles, channels=("T",))
    try:
        lines = [line for axis in figure.axes for line in axis.get_lines() if line.get_linestyle() != "None"]
        assert {line.get_color() for line in lines} == {transient_plots.visual_semantics.material_color("chickpea")}
        assert {line.get_linestyle() for line in lines} == {"-", "--"}
        strips = [axis for axis in figure.axes if axis.get_ylabel() == "n(t)"]
        assert len(strips) == len(transient_plots._schedule_fields()) + 1  # one strip per row, labelled on its main window
        data = [axis for axis in figure.axes if axis.get_lines() and axis not in strips]
        strip_boxes = {(round(axis.get_position().x0, 6), round(axis.get_position().y0, 6)) for axis in strips}
        assert not strip_boxes & {(round(axis.get_position().x0, 6), round(axis.get_position().y0, 6)) for axis in data}  # no twin axes
        counts = [line for axis in figure.axes for line in axis.get_lines() if line.get_drawstyle() == "steps-post"]
        assert {line.get_linestyle() for line in counts} == {"-", "--"}  # n(t) carries the batch line style
        assert {line.get_drawstyle() for line in counts} == {"steps-post"}
        assert figure.legends
        assert all(axis.get_legend() is None for axis in figure.axes)
        assert isinstance(figure.canvas, FigureCanvasAgg)
        renderer = figure.canvas.get_renderer()
        right = max(_tight_bbox(axis, renderer).x1 for axis in figure.axes)  # the n(t) tick labels count as panel
        assert all(legend.get_window_extent(renderer).x0 >= right for legend in figure.legends)
    finally:
        plt.close(figure)


def test_trajectory_row_labels_stand_left_of_the_first_column_tick_labels(transient_frame: eda_tables.EDATable) -> None:
    """The bold row label is the first column's y label, so the layout keeps its gutter clear of that column's tick labels."""
    label = "A"
    styles = transient_plots.batch_styles({label: None})
    figure = transient_plots.plot_state_trajectory_comparison(
        datasets={label: transient_frame}, case_ids={label: "case_0001"}, styles=styles, channels=("T",)
    )
    try:
        assert isinstance(figure.canvas, FigureCanvasAgg)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        labelled = [axis for axis in figure.axes if axis.yaxis.label.get_gid() == "channel-row-label"]
        assert len(labelled) == len(transient_plots._schedule_fields()) + 1  # a row per schedule and per state channel
        for axis in labelled:
            ticks = [tick.get_window_extent(renderer) for tick in axis.get_yticklabels() if tick.get_text()]
            assert ticks
            assert axis.yaxis.label.get_window_extent(renderer).x1 <= min(box.x0 for box in ticks)
    finally:
        plt.close(figure)


def test_map_row_without_a_first_column_map_keeps_its_y_labels_on_its_first_visible_map(transient_frame: eda_tables.EDATable) -> None:
    """When column 0 of a row is an empty cell the row's y tick labels and ``y [m]`` move to its first map."""
    reduced = _without_pressure(transient_frame)
    figure = transient_plots.plot_spatial_field_comparison(
        datasets={"A": reduced, "B": transient_frame},
        case_ids={"A": "case_0001", "B": "case_0001"},
        fields=("T", "p"),
        physical_time_hours=1.0,
    )
    try:
        maps = [axis for axis in figure.axes if axis.get_aspect() == 1.0 and axis.collections]
        assert len(maps) == 3
        labelled = [axis for axis in maps if axis.get_ylabel() == "y [m]"]
        assert len(labelled) == 2  # one per map row, whichever column holds its first map
        assert all(axis.yaxis.get_tick_params()["labelleft"] for axis in labelled)
    finally:
        plt.close(figure)


def test_two_line_column_header_clears_the_schedule_band_above_the_maps(transient_frame: eda_tables.EDATable) -> None:
    """A long two-line dataset label stays below the x label and tick labels of the bottom schedule row."""
    label = "Lentil · parameter OOD · test · extended campaign with a second long descriptive tail"
    figure = transient_plots.plot_state_snapshot_comparison(
        datasets={label: transient_frame},
        case_ids={label: "case_0001"},
        physical_time_hours=1.0,
        styles=transient_plots.batch_styles({label: None}),
        channels=("T",),
    )
    try:
        figure.canvas.draw()
        assert isinstance(figure.canvas, FigureCanvasAgg)
        renderer = figure.canvas.get_renderer()
        header = next(axis for axis in figure.axes if axis.get_aspect() == 1.0 and axis.title.get_text()).title.get_window_extent(renderer)
        schedules = [axis for axis in figure.axes if (spec := axis.get_subplotspec()) is not None and spec.get_gridspec().ncols == 2]
        bottom_row = max(schedules, key=_row_start)
        texts = [bottom_row.xaxis.label, *bottom_row.get_xticklabels()]
        lowest = min(text.get_window_extent(renderer).y0 for text in texts if text.get_text())
        assert header.y1 <= lowest
    finally:
        plt.close(figure)


def test_single_case_map_figure_names_the_exact_case_in_its_details(transient_frame: eda_tables.EDATable) -> None:
    """A figure of one dataset and one case names the exact case in its footnote."""
    figure = transient_plots.plot_spatial_field_comparison(
        datasets={"A": transient_frame}, case_ids={"A": "case_0001"}, fields=("T",), physical_time_hours=1.0
    )
    try:
        assert any("case_0001" in text.get_text() for text in figure.texts)
    finally:
        plt.close(figure)


def test_one_datasets_retained_maps_all_draw_and_a_near_uniform_field_names_its_range(transient_frame: eda_tables.EDATable) -> None:
    """Three fields of one dataset draw three maps; a near-uniform field states its observed range, a varying one does not."""
    figure = transient_plots.plot_spatial_field_comparison(
        datasets={"A": transient_frame}, case_ids={"A": "case_0001"}, fields=("T", "p", "Kxx"), physical_time_hours=1.0
    )
    try:
        maps = [axis for axis in figure.axes if axis.get_aspect() == 1.0 and axis.collections]
        assert len(maps) == 3
    finally:
        plt.close(figure)
    near = np.full((2, 3), 15.6) + np.array([[0.0, 0.004, 0.011], [0.002, 0.006, 0.008]])
    note = transient_plots._near_uniform_range_note(near, "°C")
    assert all(part in note for part in ("15.6 ", "15.611", "°C"))
    assert "0.4" in transient_plots._near_uniform_range_note(np.full((2, 2), 0.4), "-")
    assert transient_plots._near_uniform_range_note(np.array([[10.0, 30.0]]), "°C") == ""
    lower, upper = transient_plots._near_uniform_range_note(np.array([[15.6, 15.6 + 1e-9]]), "°C").removesuffix(" °C").split(" to ")
    assert lower.removeprefix("range ") != upper  # unequal endpoints never print equal


def test_a_near_uniform_range_note_stands_outside_its_map_below_its_header_and_whatever_is_above(
    transient_frame: eda_tables.EDATable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the wrapped, the grid and the schedule-band layout every note lies above its map, under its header and below the map or band above."""
    monkeypatch.setattr(transient_plots, "_near_uniform_range_note", lambda _values, _unit: "range 15.597 to 15.608 °C")
    label = "Lentil · parameter OOD · test · extended campaign with a second long descriptive tail"
    two = {"A": transient_frame, "B": transient_frame}
    figures = [
        transient_plots.plot_spatial_field_comparison(
            datasets={"A": transient_frame}, case_ids={"A": "case_0001"}, fields=("T", "p", "Kxx"), physical_time_hours=1.0
        ),
        transient_plots.plot_spatial_field_comparison(
            datasets=two, case_ids=dict.fromkeys(two, "case_0001"), fields=("T", "p"), physical_time_hours=1.0
        ),
        transient_plots.plot_state_snapshot_comparison(
            datasets={label: transient_frame},
            case_ids={label: "case_0001"},
            physical_time_hours=1.0,
            styles=transient_plots.batch_styles({label: None}),
            channels=("T",),
        ),
    ]
    try:
        for figure in figures:
            figure.canvas.draw()
            assert isinstance(figure.canvas, FigureCanvasAgg)
            renderer = figure.canvas.get_renderer()
            maps = [axis for axis in figure.axes if axis.get_aspect() == 1.0 and axis.collections]
            top_row = max(axis.get_window_extent(renderer).y1 for axis in maps)
            texts = [text for axis in figure.axes if axis not in maps for text in (axis.xaxis.label, *axis.get_xticklabels()) if text.get_text()]
            ceilings = [y0 for text in texts if (y0 := text.get_window_extent(renderer).y0) > top_row]  # a schedule band's texts
            for axis in maps:
                frame = axis.get_window_extent(renderer)
                (note,) = [text.get_window_extent(renderer) for text in axis.texts if text.get_text().startswith("range")]
                assert frame.y1 <= note.y0
                top = note.y1
                if axis.title.get_text():
                    header = axis.title.get_window_extent(renderer)
                    assert note.y1 <= header.y0
                    top = header.y1
                boxes = [other.get_window_extent(renderer) for other in maps]
                above = [box.y0 for box in boxes if box.y0 > frame.y1 and box.x0 < frame.x1 and frame.x0 < box.x1]  # the map above in its column
                assert all(top <= ceiling for ceiling in [*above, *ceilings])
    finally:
        for figure in figures:
            plt.close(figure)


def test_schedule_band_legend_keeps_words_whole_and_clears_the_panels(transient_frame: eda_tables.EDATable) -> None:
    """The legend of a long dataset label keeps its words whole and overlaps no panel."""
    label = "Lentil · parameter-OOD-extra-long-hyphenated-token · test"
    figure = transient_plots.plot_state_snapshot_comparison(
        datasets={label: transient_frame},
        case_ids={label: "case_0001"},
        physical_time_hours=1.0,
        styles=transient_plots.batch_styles({label: None}),
        channels=("T",),
    )
    try:
        legend = figure.legends[0]
        words = {word for text in legend.get_texts() for word in text.get_text().split()}
        assert set(label.split()) <= words
        figure.canvas.draw()
        box = legend.get_window_extent()
        assert not any(box.overlaps(axis.get_window_extent()) for axis in figure.axes if axis.get_visible())
    finally:
        plt.close(figure)


def test_spatial_maps_lock_full_grid_discrete_permeability_across_display_strides(transient_frame: eda_tables.EDATable) -> None:
    """Physical permeability uses one full-grid logarithmic scale across maps."""
    row = transient_frame.rows.loc["case_0001"]
    original = np.asarray(row["static_fields"]["Kxx"])
    values = np.geomspace(1e-10, 1e-8, original.size).reshape(original.shape)
    row["static_fields"]["Kxx"] = values
    first = transient_plots.plot_spatial_field_comparison(
        datasets={"A": transient_frame, "B": transient_frame},
        case_ids={"A": "case_0001", "B": "case_0001"},
        fields=("Kxx",),
        lock_scale=True,
        display_spatial_stride=1,
    )
    second = transient_plots.plot_spatial_field_comparison(
        datasets={"A": transient_frame, "B": transient_frame},
        case_ids={"A": "case_0001", "B": "case_0001"},
        fields=("Kxx",),
        lock_scale=True,
        display_spatial_stride=4,
    )
    try:
        maps = [axis.collections[0] for axis in first.axes if axis.get_aspect() == 1.0]
        sampled = [axis.collections[0] for axis in second.axes if axis.get_aspect() == 1.0]
        assert len(maps) == len(sampled) == 2
        assert maps[0].norm is maps[1].norm
        for item in (*maps, *sampled):
            assert item.cmap.N == 11
            assert isinstance(item.norm, BoundaryNorm)
            np.testing.assert_allclose(item.norm.boundaries, np.geomspace(1e-10, 1e-8, 12))
        sampled_array = sampled[0].get_array()
        full_array = maps[0].get_array()
        assert sampled_array is not None
        assert full_array is not None
        assert sampled_array.size < full_array.size
        np.testing.assert_array_equal(row["static_fields"]["Kxx"], values)
    finally:
        row["static_fields"]["Kxx"] = original
        plt.close(first)
        plt.close(second)
