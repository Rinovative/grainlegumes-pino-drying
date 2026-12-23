"""Protect lazy generated-output EDA selection and shared workspace state.

Responsibilities:
  - Check catalog accounting, lazy source admission, and steady/transient field projection
  - Check that a point-list Source's views carry one label instead of a Sobol design regime
  - Check the «material, role» labels and evaluation order of published views and the summary naming each package once
  - Check that views no token separates take their exact package key, and that the first view in manifest order opens
  - Check that a case with one regular state before its exact stop opens and its tensor inspection names the missing pair,
    while frame admission refuses a one-state clock off its origin or without its declared interval

Design principles:
  - Failed and pending candidates stay visible without fabricated success

This module does NOT:
  - Generate source campaigns or assign experiment task roles
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from support.generation_fixtures import successful_source_case

from src import common, datasets, domain, generation
from src.analysis.eda import eda_dataframe as dataframe
from src.analysis.eda import eda_selection as selection
from src.analysis.eda import eda_sources as sources
from src.analysis.eda import eda_tables
from src.analysis.eda import eda_transient as transient
from src.analysis.eda import eda_viewers as viewers
from src.analysis.eda import eda_workspace as workspace
from src.analysis.eda.plots import eda_plot_transient as transient_plots
from src.generation.cases.generation_cases_sampling import DESIGN_RECIPE, FORMER_DESIGN_RECIPE

if TYPE_CHECKING:
    from pathlib import Path


def _never_loaded() -> eda_tables.EDATable:
    """Stand in for the loader of a view whose label or selection alone is under test."""
    raise AssertionError


def _row(
    case_id: str,
    *,
    outcome: str,
    selected: bool = False,
    domain_profile: str = "reference_range",
) -> dict:
    return {
        "task": "transient_drying",
        "campaign_name": "campaign-1",
        "source_name": "campaign-1__" + "a" * 16,
        "campaign_digest": "a" * 64,
        "material_family": "lentil",
        "domain_profile": domain_profile,
        "sampling_regime": "natural",
        "case_id": case_id,
        "case_input_id": "1" * 64 if outcome == "successful" else None,
        "simulation_case_id": "2" * 64 if outcome == "successful" else None,
        "case_hdf5_sha256": "3" * 64 if outcome == "successful" else None,
        "origin": "primary",
        "candidate_position": int(case_id[-1]),
        "outcome": outcome,
        "selected": selected,
        "attempts": (),
        "failure": None,
    }


def _campaign() -> dict:
    return {
        "campaign_name": "campaign-1",
        "source_name": "campaign-1__" + "a" * 16,
        "campaign_digest": "a" * 64,
        "campaign_purpose": "source_generation",
        "domain_profile": "reference_range",
        "original_design_sizes": {"lentil": 2},
        "design_recipe": DESIGN_RECIPE,
    }


def test_a_point_list_source_is_grouped_under_its_own_label_not_under_a_design_regime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A point list's ``test`` and ``parameter_ood`` support batches are bookkeeping: its cases show one label and stay admittable."""
    rows = (
        {**_row("case_0001", outcome="successful"), "sampling_regime": "test"},
        {**_row("case_0002", outcome="successful", domain_profile="parameter_extension"), "sampling_regime": "parameter_ood"},
    )

    def regimes(recipe: str) -> list[str]:
        monkeypatch.setattr(
            sources.generation.publication.catalog,
            "list_campaigns",
            lambda task, **_kwargs: ({**_campaign(), "design_recipe": recipe},) if task == "transient_drying" else (),
        )
        monkeypatch.setattr(sources.generation.publication.catalog, "list_campaign_cases", lambda *_args, **_kwargs: rows)
        return [batch.sampling_regime for batch in sources.discover_generated_output_eda_catalog(storage_root=tmp_path).batches]

    assert sorted(regimes(DESIGN_RECIPE)) == sorted(regimes(FORMER_DESIGN_RECIPE)) == ["parameter_ood", "test"]
    assert regimes("authored_point_list") == ["point_list", "point_list"]


def test_catalog_preserves_current_campaign_decisions_without_opening_arrays(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = (
        _row("case_0001", outcome="successful", selected=True),
        _row("case_0002", outcome="failed"),
        _row("case_0003", outcome="pending"),
    )
    monkeypatch.setattr(
        sources.generation.publication.catalog,
        "list_campaigns",
        lambda task, **_kwargs: (_campaign(),) if task == "transient_drying" else (),
    )
    monkeypatch.setattr(
        sources.generation.publication.catalog,
        "list_campaign_cases",
        lambda *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(
        sources.generation.publication.catalog,
        "resolve_raw_case_reference",
        lambda *_args, **_kwargs: pytest.fail("preparation must keep scientific reads lazy"),
    )
    catalog = sources.discover_generated_output_eda_catalog(storage_root=tmp_path)
    assert catalog.discovered_campaign_count == 1
    assert catalog.discovered_candidate_count == 3
    assert len(catalog.batches) == 1
    batch = catalog.batches[0]
    assert (
        batch.available_case_count,
        batch.selected_case_count,
        batch.failed_case_count,
        batch.incomplete_case_count,
    ) == (1, 1, 1, 1)
    assert batch.cases[0].selector == {
        "campaign_name": "campaign-1",
        "campaign_digest": "a" * 64,
        "material_family": "lentil",
        "case_id": "case_0001",
        "case_input_id": "1" * 64,
        "simulation_case_id": "2" * 64,
        "case_hdf5_sha256": "3" * 64,
    }


def test_workspace_uses_role_neutral_labels_and_lazy_exact_source_admission(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = (_row("case_0001", outcome="successful", selected=True),)
    monkeypatch.setattr(
        sources.generation.publication.catalog,
        "list_campaigns",
        lambda task, **_kwargs: (_campaign(),) if task == "transient_drying" else (),
    )
    monkeypatch.setattr(
        sources.generation.publication.catalog,
        "list_campaign_cases",
        lambda *_args, **_kwargs: rows,
    )
    calls = []
    admitted = SimpleNamespace(
        source_identity={"case_id": "case_0001"},
        design_provenance={"origin": "primary"},
    )

    def resolve(task: str, selector: Any, **_kwargs: Any) -> Any:
        calls.append((task, selector))
        return admitted

    monkeypatch.setattr(sources.generation.publication.catalog, "resolve_raw_case_reference", resolve)
    prepared = workspace.prepare_generated_output_eda_workspace(storage_root=tmp_path, max_cases=1)
    assert calls == []
    assert "campaign=campaign-1" in prepared.summary_text
    assert "Map display stride: auto" in prepared.summary_text
    assert "material_role" not in prepared.summary_text
    view = prepared.catalog.views[0]
    assert isinstance(view, selection.GeneratedOutputEDAView)
    assert not view.is_loaded
    assert view.case_ids == ("case_0001",)
    assert view.batch.admit_case(view.batch.cases[0]) is admitted
    assert calls == [("transient_drying", view.batch.cases[0].selector)]
    assert "Campaign: campaign-1" in view.tooltip


def test_campaign_accounting_and_empty_state_are_truthful(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        sources,
        "discover_generated_output_eda_catalog",
        lambda **_kwargs: sources.GeneratedOutputEDACatalog(
            batches=(),
            issues=(sources.GeneratedOutputEDAIssue("bad-campaign", "invalid evidence"),),
            discovered_campaign_count=1,
            discovered_candidate_count=2,
            total_issue_count=1,
        ),
    )
    prepared = workspace.prepare_generated_output_eda_workspace(storage_root=tmp_path)
    assert prepared.panel is None
    assert "Discovered campaigns: 1" in prepared.summary_text
    assert "Discovered candidates: 2" in prepared.summary_text
    assert "invalid evidence" in prepared.summary_text
    assert "No individually admitted completed cases" in prepared.summary_text


def test_failed_and_pending_source_candidates_remain_visible_without_successes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = (
        _row("case_0001", outcome="failed"),
        _row("case_0002", outcome="pending"),
    )
    monkeypatch.setattr(
        sources.generation.publication.catalog,
        "list_campaigns",
        lambda task, **_kwargs: (_campaign(),) if task == "transient_drying" else (),
    )
    monkeypatch.setattr(
        sources.generation.publication.catalog,
        "list_campaign_cases",
        lambda *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(
        sources.generation.publication.catalog,
        "resolve_raw_case_reference",
        lambda *_args, **_kwargs: pytest.fail("failed or pending candidates have no loadable scientific payload"),
    )

    prepared = workspace.prepare_generated_output_eda_workspace(storage_root=tmp_path)

    assert prepared.panel is None
    assert prepared.catalog.views == ()
    source_catalog = prepared.catalog.source_catalog
    assert isinstance(source_catalog, sources.GeneratedOutputEDACatalog)
    assert len(source_catalog.batches) == 1
    batch = source_catalog.batches[0]
    assert batch.cases == ()
    assert [row["outcome"] for row in batch.candidate_rows] == ["failed", "pending"]
    assert (batch.failed_case_count, batch.incomplete_case_count) == (1, 1)
    assert "Failed cases: 1" in prepared.summary_text
    assert "Incomplete or running cases: 1" in prepared.summary_text
    assert "0 successful, 0 selected, 1 failed, 1 incomplete" in prepared.summary_text


def test_published_transient_eda_uses_actual_inputs_targets_and_bounded_cases(transient_package: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = transient_package["root"]
    dataset_id = transient_package["train_dataset"]
    calls = []
    original = datasets.runtime.factory.create_hdf5_source_dataset

    def load(request: Any) -> Any:
        calls.append(request)
        return original(request)

    monkeypatch.setattr(datasets.runtime.factory, "create_hdf5_source_dataset", load)
    prepared = workspace.prepare_published_dataset_eda_workspace(storage_root=storage, max_cases=1)
    assert calls == []
    view = prepared.catalog.view(dataset_id)
    assert isinstance(view, selection.PublishedDatasetEDAView)
    assert len(view.case_ids) == 1
    assert not view.is_loaded
    frame = view.load()
    assert view.load() is frame
    assert len(calls) == 1
    assert frame.metadata.available_case_count == 4
    assert frame.metadata.loaded_case_count == 1
    # A pair over two stored intervals: its endpoints are explicit stored positions, its boundary row derives from the inlet schedule.
    values = {(value.group, value.name): value for value in dataframe.published_tensor_values(frame, view.case_ids[0], positions=(0, 2))}
    inlet = cast("dict[str, Any]", frame.rows.loc[view.case_ids[0], "inlet_conditioning"])
    times = cast("dict[str, np.ndarray]", frame.rows.loc[view.case_ids[0], "time"])["regular_state_hours"]
    expected = datasets.contracts.transient.boundary_rows(inlet["schedule"], times[0], times[2], T_amb=inlet["T_amb"])
    boundary_names = [field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.step_boundary_conditioning]
    np.testing.assert_array_equal([values["boundary", name].array for name in boundary_names], expected)
    assert {group for group, _name in values} == {
        "state",
        "static",
        "boundary",
        "scalars",
        "next_state",
    }
    state_trajectories = frame.rows.loc[view.case_ids[0], "state_trajectories"]
    assert isinstance(state_trajectories, dict)
    states = cast("dict[str, np.ndarray]", state_trajectories)["T"]
    np.testing.assert_array_equal(values["next_state", "T"].array, states[2])
    assert values["next_state", "T"].unit == "K"
    static_fields = frame.rows.loc[view.case_ids[0], "static_fields"]
    assert isinstance(static_fields, dict)
    np.testing.assert_array_equal(
        values["static", "rho_bu_dry"].array,
        cast("dict[str, np.ndarray]", static_fields)["rho_bu_dry"],
    )
    assert values["static", "rho_bu_dry"].array.shape == (16, 16)
    assert all(value.array.ndim == 0 for (group, _), value in values.items() if group in {"scalars", "boundary"})
    assert (frame.metadata.field_categories or {})["dynamic_state"] == (
        "T",
        "phi",
        "w_surf",
        "w_int",
    )
    assert "schedule" not in view.capabilities
    figures = (
        transient_plots.plot_state_snapshot_comparison(
            datasets={"Published": frame},
            case_ids={"Published": view.case_ids[0]},
            physical_time_hours=1.0,
            styles=transient_plots.batch_styles({"Published": None}),
            channels=("T",),
        ),
        transient_plots.plot_state_trajectory_summary(
            datasets={"Published": frame}, max_cases=1, styles=transient_plots.batch_styles({"Published": None}), channels=("T",)
        ),
    )
    for figure in figures:
        assert figure.axes
        plt.close(figure)
    with pytest.raises(ValueError, match="stored positions"):
        dataframe.published_tensor_values(frame, view.case_ids[0], positions=(0, len(times)))


def test_a_bounded_material_view_of_a_mixed_package_counts_the_material_membership(transient_package: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A material view loads under the material scope; its material's cases past the bound count as bounded, not the package's."""
    storage = transient_package["root"]
    manifest = datasets.packages.load_package_manifest("transient_drying", transient_package["train_dataset"], storage_root=storage)
    manifest["source_case_identities"][0]["source"]["material_family"] = "chickpea"  # one relabelled case makes the package mixed
    manifest["materials"] = ["chickpea", "lentil"]
    monkeypatch.setattr(sources, "discover_published_dataset_eda_catalog", lambda **_kwargs: sources.PublishedDatasetEDACatalog((manifest,), ()))
    monkeypatch.setattr(workspace.panel, "build_eda_panel", lambda **_kwargs: None)
    prepared = workspace.prepare_published_dataset_eda_workspace(storage_root=storage, max_cases=2)
    frame = prepared.catalog.view(f"{manifest['dataset_id']}/lentil").load()
    assert frame.metadata.case_accounting_scope == "published_material_membership"
    assert (frame.metadata.total_discovered_case_count, frame.metadata.loaded_case_count) == (3, 2)
    published = frame.metadata.dataset_manifest
    assert published is not None
    assert published == manifest
    with pytest.raises(TypeError, match="read-only snapshot"):
        published["materials"].append("kidney_bean")
    manifest["materials"].append("kidney_bean")  # the snapshot is detached from the admitted manifest
    assert published["materials"] == ["chickpea", "lentil"]
    assert transient.target_attainment_diagnostic(frame).exclusion_reasons["bounded_or_unselected"] == 1


def _package(dataset_id: str, materials: tuple[str, ...], partition: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a minimal package manifest whose case ``c<i>`` has the i-th of ``materials``."""
    identities = [
        {"package_case_id": f"c{index}", "source": {"simulation_case_id": str(index) * 64, "material_family": material}}
        for index, material in enumerate(materials, start=1)
    ]
    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset_id,
        "dataset_view": "transient_drying",
        "materials": list(dict.fromkeys(materials)),
        "source_case_count": len(identities),
        "source_case_identities": identities,
        "case_partition": partition,
    }


def _published_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, packages: tuple[dict[str, Any], ...]
) -> tuple[workspace.GeneratedOutputEDAWorkspace, list[tuple[dict[str, Any], str | None]]]:
    """Prepare the published workspace over ``packages``; its stub loader records the manifest and material it gets."""
    loaded: list[tuple[dict[str, Any], str | None]] = []

    def load(manifest: dict[str, Any], *, material: str | None = None, **_kwargs: object) -> eda_tables.EDATable:
        loaded.append((manifest, material))
        identities = manifest["source_case_identities"] if material is None else dataframe.material_case_identities(manifest, material)
        rows = pd.DataFrame(index=pd.Index(sorted(entry["source"]["simulation_case_id"] for entry in identities)))
        metadata = eda_tables.EDAMetadata(
            task_id="transient_drying", task_contract_digest="test", field_names=(), field_units={}, field_representations={}
        )
        return eda_tables.EDATable(rows, metadata)

    monkeypatch.setattr(sources, "discover_published_dataset_eda_catalog", lambda **_kwargs: sources.PublishedDatasetEDACatalog(packages, ()))
    monkeypatch.setattr(dataframe, "load_published_dataset_frame", load)
    monkeypatch.setattr(workspace.panel, "build_eda_panel", lambda **_kwargs: None)
    return workspace.prepare_published_dataset_eda_workspace(storage_root=tmp_path, max_cases=None), loaded


def test_a_mixed_material_package_shows_one_view_per_material_over_its_intact_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    Each material of a mixed package is its own view over its own cases, loaded by material from the whole manifest.

    The display order follows the evaluation (chickpea before lentil), while the view that opens stays the manifest's first.
    """
    packages = (_package("mixed", ("lentil", "chickpea", "lentil")), _package("single", ("lentil",)))
    prepared, loaded = _published_workspace(monkeypatch, tmp_path, packages)

    views = cast("tuple[selection.PublishedDatasetEDAView, ...]", prepared.catalog.views)
    assert packages[0]["materials"] == ["lentil", "chickpea"]
    assert [(view.package_key, view.material_family) for view in views] == [("mixed", "chickpea"), ("mixed", "lentil"), ("single", "lentil")]
    chickpea, lentil, single = views
    assert lentil.case_ids == ("1" * 64, "3" * 64)
    assert chickpea.case_ids == ("2" * 64,)
    assert single.key == "single"
    assert len({view.key for view in views}) == len({view.label for view in views}) == 3
    assert "mixed" in lentil.label
    assert "mixed" in lentil.tooltip
    assert lentil.manifest == packages[0]
    assert prepared.selection_state is not None
    assert prepared.selection_state.selection.dataset_keys == (lentil.key,)  # the tensor inspector needs exactly one view
    lentil.load()
    assert loaded == [(packages[0], "lentil")]


def test_published_views_read_material_and_role_in_the_evaluation_order_and_name_each_package_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    Views read «material, role» like the evaluation inventory, ordered by role, then material, within their package.

    Only equal labels take the token of the package name that tells them apart; the summary names each package once. Keys
    whose tokens no shortening tells apart (``a__b``, ``b__a``) take the exact package key instead of blocking the notebook.
    """
    roles = {"lentil": "id", "chickpea": "id", "kidney_bean": "ood"}
    partition = {**_empty_partition(), "material_roles": roles, "train": ["c1", "c2"], "ood": ["c3"]}
    first = _package("demo__seed-1", ("lentil", "chickpea", "kidney_bean"), partition)
    second = _package("demo__seed-2", ("lentil",), {**_empty_partition(), "material_roles": {"lentil": "id"}, "train": ["c1"]})
    prepared, _loaded = _published_workspace(monkeypatch, tmp_path, (first, second))

    labels = [view.label for view in prepared.catalog.views]
    assert labels == ["Chickpea, ID", "Lentil, ID · seed-1", "Kidney bean, Material OOD", "Lentil, ID · seed-2"]
    assert all(prepared.summary_text.count(f": {key}\n") == 1 for key in ("demo__seed-1", "demo__seed-2"))
    assert "- Chickpea, ID; Lentil, ID · seed-1; Kidney bean, Material OOD: demo__seed-1\n" in prepared.summary_text
    shown = {view.label: view.load().metadata.display_label for view in prepared.catalog.views}
    assert shown == {  # a table keeps its label without the alias, which a figure shows where that label is unique
        "Chickpea, ID": "Chickpea, ID",
        "Lentil, ID · seed-1": "Lentil, ID",
        "Kidney bean, Material OOD": "Kidney bean, Material OOD",
        "Lentil, ID · seed-2": "Lentil, ID",
    }
    swapped, _loaded = _published_workspace(monkeypatch, tmp_path, (_package("a__b", ("lentil",)), _package("b__a", ("lentil",))))
    assert [view.label for view in swapped.catalog.views] == ["Lentil, no single role · a__b", "Lentil, no single role · b__a"]


def test_a_case_stopping_within_its_first_stored_interval_opens_and_explains_its_missing_pair(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A case that stops at 0.1 h on a 0.25 h clock stores one regular state: its frame opens, and tensor inspection says why it has no pair."""
    shape = (16, 16)
    stored = datasets.contracts.transient.StoredTransientCase(
        package_case_id="c1",
        states=np.zeros((1, 4, *shape), dtype=np.float32),
        state_time=np.zeros(1),
        stored_interval_h=0.25,
        static=np.ones((7, *shape), dtype=np.float32),
        scalars=np.ones(8, dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, 1.0]), np.array([[300.0, 0.01], [310.0, 0.012]])),
        exact_stop_time=0.1,
        exact_stop_state=np.zeros((4, *shape), dtype=np.float32),
    )
    frame = transient.frame_from_stored_cases([(stored, {"simulation_case_id": "1" * 64})], backend="test", configured_horizon_hours=1.0)
    catalog = sources.PublishedDatasetEDACatalog((_package("early", ("lentil",)),), ())
    monkeypatch.setattr(sources, "discover_published_dataset_eda_catalog", lambda **_kwargs: catalog)
    monkeypatch.setattr(dataframe, "load_published_dataset_frame", lambda _manifest, **_kwargs: frame)
    monkeypatch.setattr(workspace.panel, "build_eda_panel", lambda **_kwargs: None)
    prepared = workspace.prepare_published_dataset_eda_workspace(storage_root=tmp_path, max_cases=None)
    assert prepared.selection_state is not None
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
        assert export_state["fig"] is None
        assert view.slot is not None
        shown = view.slot.widget.children[0].value
        assert "unavailable" in shown
        assert "one regular state" in shown
    finally:
        plt.close("all")


def test_frame_admission_refuses_a_one_state_clock_off_its_origin_or_without_its_declared_interval() -> None:
    """A case stored only at 1 h, or without its declared stored interval or stored times, is refused at frame admission, the case named."""
    shape = (4, 4)
    stored = datasets.contracts.transient.StoredTransientCase(
        package_case_id="c1",
        states=np.zeros((1, 4, *shape), dtype=np.float32),
        state_time=np.zeros(1),
        stored_interval_h=0.25,
        static=np.ones((7, *shape), dtype=np.float32),
        scalars=np.ones(8, dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, 1.0]), np.array([[300.0, 0.01], [310.0, 0.012]])),
        exact_stop_time=0.1,
        exact_stop_state=np.zeros((4, *shape), dtype=np.float32),
    )
    frame = transient.frame_from_stored_cases([(stored, {"simulation_case_id": "early"})], backend="test", configured_horizon_hours=1.0)
    time = frame.rows.iloc[0]["time"]
    time["regular_state_hours"] = np.ones(1)
    with pytest.raises(ValueError, match=r"'early'.*start at t=0"):
        transient.validate_transient_frame(frame)
    time["regular_state_hours"] = np.zeros(1)
    interval = time.pop("stored_interval_hours")
    with pytest.raises(ValueError, match=r"'early'.*stored_interval_hours"):
        transient.validate_transient_frame(frame)
    time["stored_interval_hours"] = interval
    del time["regular_state_hours"]
    with pytest.raises(ValueError, match=r"'early'.*regular_state_hours"):
        transient.validate_transient_frame(frame)


def _empty_partition() -> dict[str, Any]:
    """Return a fixed case partition without cases in any role."""
    return {"material_roles": {}, "train": [], "validation": [], "id_test": [], "parameter_ood": [], "ood": []}


def test_a_published_view_takes_the_one_evaluation_role_its_package_partition_gives_its_cases() -> None:
    """Cases of one partition role give that role; cases of several roles, or a package without a fixed partition, give none."""
    roles = {"lentil": "id", "chickpea": "ood"}
    partition = {"material_roles": roles, "train": ["c1"], "validation": [], "id_test": [], "parameter_ood": ["c3"], "ood": ["c2"]}
    mixed = _package("mixed", ("lentil", "chickpea", "lentil"), partition)

    def role(package: dict[str, Any], material: str | None, case_limit: int | None = None) -> str | None:
        return selection.PublishedDatasetEDAView(manifest=package, case_limit=case_limit, loader=_never_loaded, material=material).role

    assert role(mixed, "chickpea") == "material_ood"
    assert role(mixed, "lentil", case_limit=1) == "id"
    assert role(mixed, "lentil") is None  # a train case beside a parameter-OOD case
    assert role(_package("plain", ("lentil",)), None) is None


def test_the_viewer_styles_give_a_published_view_the_line_style_of_its_role_and_a_view_without_one_stays_solid() -> None:
    """The role of a published view reaches ``batch_styles``; a package without a fixed partition has none."""
    partition = {"material_roles": {"chickpea": "ood"}, "train": [], "validation": [], "id_test": [], "parameter_ood": [], "ood": ["c1"]}
    held_out = selection.PublishedDatasetEDAView(manifest=_package("ood", ("chickpea",), partition), case_limit=None, loader=_never_loaded)
    plain = selection.PublishedDatasetEDAView(manifest=_package("plain", ("chickpea",)), case_limit=None, loader=_never_loaded)
    styles = viewers._dataset_styles(cast("Any", SimpleNamespace(views=(held_out, plain))), (held_out, plain))
    semantics = transient_plots.visual_semantics
    assert (styles[held_out.label].linestyle, styles[held_out.label].hatch) == (
        semantics.ROLE_LINESTYLES["material_ood"],
        semantics.ROLE_HATCHES["material_ood"],
    )
    assert styles[plain.label].linestyle == "-"
    assert styles[held_out.label].color == styles[plain.label].color  # one material, so the role alone tells them apart


def test_the_viewer_styles_shade_the_packages_of_the_drawn_tasks_so_a_lone_steady_package_keeps_its_material_color() -> None:
    """A figure of one task shades only that task's packages; a figure that mixes both tasks tells all three packages apart."""
    packages = (("t1", "transient_drying", "A transient"), ("t2", "transient_drying", "B transient"), ("s", "steady_flow", "Z steady"))
    views = tuple(
        selection.PublishedDatasetEDAView(
            manifest={**_package(name, ("lentil",)), "dataset_view": task}, case_limit=None, loader=_never_loaded, label=label
        )
        for name, task, label in packages
    )
    catalog = cast("Any", SimpleNamespace(views=views))
    plain = transient_plots.visual_semantics.material_color("lentil")

    steady = viewers._dataset_styles(catalog, views[2:])
    transient = viewers._dataset_styles(catalog, views[:1])
    mixed = viewers._dataset_styles(catalog, (views[0], views[2]))

    assert set(steady) == {"Z steady"}
    assert steady["Z steady"].color == plain
    assert transient["A transient"].color == plain
    assert transient["B transient"].color != plain  # the second transient package still takes its shade
    assert len({(style.color, style.linestyle) for style in mixed.values()}) == len(views)


@pytest.mark.usefixtures("_dataset_producer_evidence")
def test_published_steady_eda_preserves_encoded_inputs_and_boundary_support(
    generation_config_factory: Any,
    fake_comsol: Any,
    tmp_path: Path,
) -> None:
    config_path, _template = generation_config_factory(
        simulation_profile="steady_flow",
        executable=fake_comsol,
        natural_count=1,
        retain_raw_csv=False,
        retain_solved_model=False,
    )
    campaign = generation.cases.config.load_campaign_config(config_path)
    batch = campaign.batches[0]
    storage = tmp_path / "published-steady"
    generation.lifecycle.create_campaign(campaign, storage_root=storage)
    inputs = generation.cases.input_generation.generate_input_cases(batch, 1, storage_root=storage)
    successful_source_case(campaign.source_name, batch, 1, storage, tmp_path / "work")
    run_id = generation.campaign.campaign_run_id(campaign, git_commit="a" * 40)
    run_dir = generation.publication.campaign_evidence.campaign_run_directory(run_id, storage_root=storage)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = generation.campaign._new_campaign_manifest(
        campaign,
        run_id=run_id,
        requested_commit="a" * 40,
        run_directory=run_dir,
        scheduler_log_directory=tmp_path / "logs",
        storage_root=storage,
        input_sources={
            batch.batch_name: {
                "input_generation_id": inputs.input_generation_id,
                "source_git_commit": "a" * 40,
                "case_indices": list(batch.case_indices),
            }
        },
    )
    common.serialization.atomic_write_json(
        generation.publication.campaign_evidence.campaign_run_manifest_path(run_id, storage_root=storage), manifest
    )
    row = generation.publication.catalog.list_campaign_cases("steady_flow", campaign.source_name, storage_root=storage)[0]
    selector = {
        key: row[key]
        for key in (
            "campaign_name",
            "campaign_digest",
            "material_family",
            "case_id",
            "case_input_id",
            "simulation_case_id",
            "case_hdf5_sha256",
        )
    }
    result = datasets.packages.build_dataset_selection(
        {
            "schema_kind": "dataset_selection_request",
            "source_task": "steady_flow",
            "dataset_name": "steady_eda_source",
            "dataset_view": "steady_flow",
            "selection": {"kind": "exact"},
            "source_cases": [selector],
        },
        storage_root=storage,
    )
    prepared = workspace.prepare_published_dataset_eda_workspace(storage_root=storage)
    view = prepared.catalog.view(result["dataset_id"])
    frame = view.load()
    values = {value.name: value for value in dataframe.published_tensor_values(frame, view.case_ids[0])}
    assert values["Kxx"].unit == "1"
    assert values["Kxx"].representation == "dimensionless_log10_ratio_to_1_m2"
    assert frame.metadata.field_units["Kxx"] == "1"
    assert frame.metadata.field_units["Kxy"] == "1"
    assert (frame.metadata.source_physical_field_units or {}).get("Kxx") not in {
        None,
        "1",
    }  # the encoded unit replaces, never overwrites, the physical one
    np.testing.assert_array_equal(values["Kxx"].array, frame.rows.iloc[0]["Kxx"])
    assert values["p"].purpose == "target"
    assert values["p"].unit == "Pa"
    assert values["p_in_bc"].array.ndim == 1
    assert values["p_in_bc"].support == "inlet boundary"
    stored = frame.rows.iloc[0]
    inlet = np.asarray(stored["y"]) == np.min(stored["y"])
    assert values["p_in_bc"].array.shape == (np.asarray(stored["x"]).shape[1],)
    np.testing.assert_array_equal(values["p_in_bc"].array, np.asarray(stored["p_in_bc"])[inlet])
    figure = transient_plots.plot_spatial_field_comparison(
        datasets={"Published": frame},
        case_ids={"Published": view.case_ids[0]},
        fields=("Kxx", "Kxy", "u"),
    )
    plt.close(figure)


def test_output_workspace_uses_normal_campaign_catalog_and_case_accounting(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expose normal campaign outcomes with complete case accounting."""
    config_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        natural_count=1,
    )
    campaign = generation.cases.config.load_campaign_config(config_path)
    generation.lifecycle.create_campaign(campaign, storage_root=tmp_path)
    rows = tuple(
        _row(f"case_{index:04d}", outcome=outcome, selected=outcome == "successful")
        | {"campaign_digest": campaign.campaign_digest, "source_name": campaign.source_name}
        for index, outcome in enumerate(("successful", "failed", "pending"), start=1)
    )
    monkeypatch.setattr(
        sources.generation.publication.catalog,
        "list_campaign_cases",
        lambda *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(workspace.panel, "build_eda_panel", lambda **_kwargs: None)
    included = workspace.prepare_generated_output_eda_workspace(storage_root=tmp_path)
    assert len(included.catalog.views) == 1
    view = included.catalog.views[0]
    assert isinstance(view, selection.GeneratedOutputEDAView)
    batch = view.batch
    assert (
        batch.available_case_count,
        batch.failed_case_count,
        batch.incomplete_case_count,
    ) == (1, 1, 1)


def test_source_versions_with_one_design_name_remain_separately_selectable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinguish changed Source content without changing its scientific design label."""
    campaigns = tuple({**_campaign(), "campaign_digest": digit * 64, "source_name": "campaign-1__" + digit * 16} for digit in ("a", "b"))
    by_source = {
        campaign["source_name"]: (
            {**_row("case_0001", outcome="successful"), "campaign_digest": campaign["campaign_digest"], "source_name": campaign["source_name"]},
        )
        for campaign in campaigns
    }
    monkeypatch.setattr(
        sources.generation.publication.catalog, "list_campaigns", lambda task, **_kwargs: campaigns if task == "transient_drying" else ()
    )
    monkeypatch.setattr(sources.generation.publication.catalog, "list_campaign_cases", lambda _task, source, **_kwargs: by_source[source])
    catalog = sources.discover_generated_output_eda_catalog(storage_root=tmp_path)
    assert not catalog.issues
    assert {batch.campaign_name for batch in catalog.batches} == {"campaign-1"}
    assert {batch.source_name for batch in catalog.batches} == set(by_source)
    assert len({batch.batch_id for batch in catalog.batches}) == len(campaigns)
