"""Protect the single capability-adaptive generated-output panel and registry.

Responsibilities:
  - Check capability registry coverage and lazy adaptive view reuse
  - Check the panel-owned dataset selector through tab replacement and an empty selection
  - Check view failure display and deactivated-view isolation from shared state

Design principles:
  - One panel follows admitted selection capabilities
  - A hidden view never loads or renders; a failing view never keeps a stale export

This module does NOT:
  - Load scientific case arrays or implement plot numerics
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import ipywidgets as widgets
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.analysis.eda import eda_panel as panel
from src.analysis.eda import eda_selection as selection
from src.analysis.eda import eda_sources as sources
from src.analysis.eda import eda_tables
from src.analysis.eda import eda_viewers as viewers
from src.analysis.presentation import analysis_presentation_registry as presentation
from src.analysis.ui import analysis_ui_controls as ui_controls
from src.analysis.ui import analysis_ui_panel as ui_panel
from src.analysis.ui import analysis_ui_viewers as ui_viewers

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable


_DEFAULT_VIEWS = (("steady_flow", "Airflow · Reference range"), ("transient_drying", "Drying · Lentil · Parameter extension"))


def _never_loaded() -> eda_tables.EDATable:
    """Stand in for the loader of a view whose label alone is under test."""
    raise AssertionError


def _catalog(unreadable: str | None = None, specs: tuple[tuple[str, str], ...] = _DEFAULT_VIEWS) -> selection.GeneratedOutputEDACatalog:
    """Return one profile-native view per ``(task, label)`` spec, by default one steady and one transient; the ``unreadable`` task fails to load."""

    def loader(frame: eda_tables.EDATable, task_id: str) -> Callable[[], eda_tables.EDATable]:
        def load() -> eda_tables.EDATable:
            if task_id == unreadable:
                message = f"{task_id} dataset unreadable"
                raise RuntimeError(message)
            return frame

        return load

    views = []
    batches = []
    for task_id, label in specs:
        frame = eda_tables.EDATable(
            pd.DataFrame({"value": [1.0]}, index=pd.Index(["case_0001"], name="sample_id")),
            eda_tables.EDAMetadata(task_id=task_id, task_contract_digest="test", field_names=(), field_units={}, field_representations={}),
        )
        row = {
            "campaign_name": f"{task_id}-campaign",
            "source_name": f"{task_id}-campaign__{'a' * 16}",
            "campaign_digest": "a" * 64,
            "material_family": "lentil",
            "domain_profile": "parameter_extension" if task_id == "transient_drying" else "reference_range",
            "sampling_regime": "natural",
            "case_id": "case_0001",
            "case_input_id": "1" * 64,
            "simulation_case_id": "2" * 64,
            "case_hdf5_sha256": "3" * 64,
            "outcome": "successful",
            "selected": True,
        }
        case = sources.GeneratedOutputEDACase(case_id="case_0001", case_index=1, row=row)
        batch = sources.GeneratedOutputEDABatch(
            generation_root=Path(),
            batch_id=f"{label}-batch",
            campaign_name=f"{task_id}-campaign",
            source_name=row["source_name"],
            campaign_digest="a" * 64,
            campaign_purpose="source_generation",
            simulation_profile=task_id,
            available_learning_views=(task_id,),
            material_family="lentil",
            domain_profile=row["domain_profile"],
            sampling_regime="natural",
            cases=(case,),
            candidate_rows=(row,),
            storage_root=Path(),
        )
        batches.append(batch)
        views.append(
            selection.GeneratedOutputEDAView(
                label=label,
                batch=batch,
                case_limit=None,
                loader=loader(frame, task_id),
            )
        )
    source_catalog = sources.GeneratedOutputEDACatalog(
        batches=tuple(batches),
        issues=(),
        discovered_campaign_count=2,
        discovered_candidate_count=2,
        total_issue_count=0,
    )
    return selection.GeneratedOutputEDACatalog(views, source_catalog=source_catalog)


def _empty_view() -> ui_panel.ViewPanel:
    """Return one inert view with the production lifecycle surface."""
    return ui_panel.ViewPanel(())


def _case_count_viewer(
    *,
    datasets: dict[str, eda_tables.EDATable],
    styles: object = None,
    plot: Callable[..., Figure] | None = None,
    start_cases: int = 100,
    **options: Any,
) -> ui_panel.ViewPanel:
    """Return a real nested case-count viewer over datasets of 5 and 100 cases of its own, as the statistics plot functions return one."""
    del datasets, styles
    frames: dict[Hashable, pd.DataFrame] = {"short": pd.DataFrame({"value": range(5)}), "long": pd.DataFrame({"value": range(100)})}
    return ui_viewers.case_count_view(plot or (lambda **_kwargs: Figure()), datasets=frames, start_cases=start_cases, step_size=1, **options)


def _statistics_view(
    catalog: selection.GeneratedOutputEDACatalog,
    state: selection.GeneratedOutputSelectionState,
    plot: Callable[..., ui_panel.ViewPanel],
) -> tuple[ui_panel.ViewPanel, dict[str, Any]]:
    """Return a statistics view of ``plot`` and the export state it publishes to."""
    export_state: dict[str, Any] = {"fig": None, "figures": (), "plot_name": "stats", "title": "Stats"}
    view = viewers.make_statistics_view(
        catalog=catalog,
        selection_state=state,
        plot_function=plot,
        required_capabilities=(),
        export_state=export_state,
        export_plot_name="stats",
        export_title="Stats",
    )
    return view, export_state


def test_factories_cover_every_view_the_capabilities_show(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every registered view of the catalog's capabilities has a factory, which builds one view under its own export name."""
    catalog = _catalog()
    calls: list[str] = []

    def build(**kwargs: Any) -> ui_panel.ViewPanel:
        calls.append(kwargs["export_plot_name"])
        return _empty_view()

    for name in ("statistics_view", "spectral_view", "spatial_case_view", "transient_case_view", "completion_target_view"):
        monkeypatch.setattr(panel.viewers, f"make_{name}", build)

    factories = panel._view_factories(catalog, selection.GeneratedOutputSelectionState(catalog))
    expected_keys = [plot.key for section in presentation.eda_sections_for_capabilities(tuple(catalog.capabilities)) for plot in section.plots]
    assert set(factories) == set(expected_keys)
    for key in expected_keys:
        factories[key](export_state={"fig": None, "figures": (), "plot_name": key, "title": key}, export_plot_name=key, export_title=key)
    assert calls == expected_keys


def _walk(widget: widgets.Widget) -> tuple[widgets.Widget, ...]:
    """Return one widget tree in deterministic depth-first order."""
    descendants = [widget]
    for child in getattr(widget, "children", ()):
        descendants.extend(_walk(child))
    return tuple(descendants)


def test_lazy_panel_reuses_views_and_tracks_selection_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Construct views lazily, preserve them on reopen, and rebuild tabs for capabilities below one persistent selector."""
    catalog = _catalog()
    state = selection.GeneratedOutputSelectionState(catalog)
    factory_calls: list[str] = []

    def factory(key: str) -> Callable[..., ui_panel.ViewPanel]:
        def invoke(**_kwargs: Any) -> ui_panel.ViewPanel:
            factory_calls.append(key)
            return _empty_view()

        return invoke

    monkeypatch.setattr(
        panel,
        "_view_factories",
        lambda *_args, **_kwargs: {plot.key: factory(plot.key) for section in presentation.EDA_SECTIONS for plot in section.plots},
    )
    outer = panel.build_eda_panel(catalog=catalog, selection_state=state)
    (collapsed,) = outer.children
    assert isinstance(collapsed, widgets.VBox)
    assert factory_calls == []

    next(item for item in _walk(collapsed) if isinstance(item, widgets.Button)).click()
    (opened_panel,) = outer.children
    assert isinstance(opened_panel, widgets.VBox)
    assert opened_panel is not collapsed
    tree = _walk(opened_panel)
    tabs = next(item for item in tree if isinstance(item, widgets.Tab))
    header = _dataset_header(tree)
    all_sections = tabs.children
    calls_after_first_open = tuple(factory_calls)
    assert "2 of 2 selected" in header.description

    close = next(item for item in tree if isinstance(item, widgets.Button) and item.description == "Close")
    close.click()
    assert outer.children == (collapsed,)
    next(item for item in _walk(collapsed) if isinstance(item, widgets.Button)).click()
    assert outer.children == (opened_panel,)
    assert tuple(factory_calls) == calls_after_first_open

    steady_key = catalog.views[0].key
    state.select_datasets((steady_key,))
    assert tabs.children != all_sections
    steady_sections = tabs.children
    assert _dataset_header(_walk(opened_panel)) is header
    assert "1 of 2 selected" in header.description
    state.select_datasets(())
    assert tabs.children == steady_sections
    assert "0 of 2 selected" in header.description
    state.select_datasets(tuple(view.key for view in catalog.views))
    assert tabs.children != steady_sections
    assert _dataset_header(_walk(opened_panel)) is header
    assert "2 of 2 selected" in header.description


def _dataset_header(tree: tuple[widgets.Widget, ...]) -> widgets.ToggleButton:
    """Return the disclosure header of the panel's dataset selector."""
    return next(item for item in tree if isinstance(item, widgets.ToggleButton) and "Datasets" in item.description)


def test_channels_check_only_their_default_at_the_first_offer_then_keep_the_retained_choice() -> None:
    """The first offer checks the default channels that exist; once a choice is retained, a rebind keeps it and checks new channels."""
    state = selection.GeneratedOutputSelectionState(_catalog())
    channels = viewers._Channels("Fields", state, "transient_snapshot_fields", ui_controls.StatusLine(), default=("T", "phi", "w_gr"))
    channels.rebind(("T", "phi", "w_surf", "w_gr", "rho"), {})
    assert channels.selected == ("T", "phi", "w_gr")
    channels.observe(lambda: None)
    channels.checks.boxes["phi"].value = False
    channels.rebind(("T", "phi", "w_gr", "p"), {})
    assert channels.selected == ("T", "w_gr", "p")


@pytest.mark.usefixtures("unencoded_figures")
def test_deactivated_view_ignores_shared_selection_until_reactivated() -> None:
    """A hidden view neither loads nor renders on shared changes and renders once on reactivation."""
    catalog = _catalog()
    state = selection.GeneratedOutputSelectionState(catalog)
    renders: list[tuple[str, ...]] = []

    def plot(*, datasets: dict[str, eda_tables.EDATable], **kwargs: Any) -> ui_panel.ViewPanel:
        renders.append(tuple(datasets))
        return _case_count_viewer(datasets=datasets, **kwargs)

    view, export_state = _statistics_view(catalog, state, plot)
    assert len(renders) == 1

    view.deactivate()
    state.select_datasets((catalog.views[0].key,))
    assert len(renders) == 1

    view.activate()
    assert renders[1:] == [(catalog.views[0].label,)]

    export_state["fig"] = Figure()
    state.select_datasets(())
    assert len(renders) == 2
    assert view.status.text == "Select at least one dataset."
    assert export_state["fig"] is None


def test_failing_dataset_load_is_shown_in_the_view_and_clears_the_export() -> None:
    """A newly selected dataset that cannot load fails inside the view, not in the selection callback, and its stale figure goes."""
    catalog = _catalog(unreadable="transient_drying")
    state = selection.GeneratedOutputSelectionState(catalog)
    state.select_datasets((catalog.views[0].key,))
    view, export_state = _statistics_view(catalog, state, _case_count_viewer)
    assert not view.failure.shown
    export_state["fig"] = Figure()

    state.select_datasets(tuple(item.key for item in catalog.views))

    assert view.failure.shown
    assert "transient_drying dataset unreadable" in view.failure.widget.value
    assert export_state["fig"] is None
    assert (export_state["plot_name"], export_state["title"]) == ("stats", "Stats")


def test_a_dataset_keeps_its_line_style_and_hatch_when_another_is_deselected(monkeypatch: pytest.MonkeyPatch) -> None:
    """The viewer resolves styles over the whole catalog: with A deselected, batch B of the same material keeps the style it had beside A."""
    catalog = _catalog(specs=(("transient_drying", "A"), ("transient_drying", "B")))
    state = selection.GeneratedOutputSelectionState(catalog)
    drawn: list[tuple[tuple[str, ...], dict[str, Any]]] = []

    def plot(*, datasets: dict[str, eda_tables.EDATable], styles: dict[str, Any]) -> Figure:
        drawn.append((tuple(datasets), styles))
        return Figure()

    monkeypatch.setattr(viewers.plots.transient, "plot_completion_target_analysis", plot)
    export_state: dict[str, Any] = {"fig": None, "figures": (), "plot_name": "completion", "title": "Completion"}
    viewers.make_completion_target_view(
        catalog=catalog, selection_state=state, export_state=export_state, export_plot_name="completion", export_title="Completion"
    )
    state.select_datasets((catalog.views[1].key,))

    assert [names for names, _styles in drawn] == [("A", "B"), ("B",)]
    both, alone = drawn[0][1]["B"], drawn[1][1]["B"]
    assert alone == both
    assert (alone.linestyle, alone.hatch) == ("-", "")  # a generated batch has no evaluation role, so it is solid whatever its label


def test_a_published_package_of_one_material_takes_that_materials_color_without_loading() -> None:
    """The material comes from the manifest: one material colors the package like a generated batch of it; several do not."""

    def package(name: str, materials: list[str]) -> selection.PublishedDatasetEDAView:
        manifest = {
            "dataset_id": name,
            "dataset_name": name,
            "dataset_view": "transient_drying",
            "case_partition": None,
            "materials": materials,
            "source_case_identities": [{"source": {"simulation_case_id": "1" * 64}}],
        }
        return selection.PublishedDatasetEDAView(manifest=manifest, case_limit=None, loader=_never_loaded)

    views = (package("single", ["lentil"]), package("mixed", ["lentil", "chickpea"]))
    styles = viewers._dataset_styles(cast("Any", SimpleNamespace(views=views)), views)
    assert styles[views[0].label].color == viewers.plots.transient.visual_semantics.material_color("lentil")
    assert styles[views[1].label].color != styles[views[0].label].color
    assert not views[0].is_loaded


def test_a_published_package_label_shows_its_identity_once_when_the_name_equals_it() -> None:
    """A whole mixed-material package, which has no one material, keeps its name, with its identity in brackets only when they differ."""

    def label(name: str) -> str:
        identities = [{"package_case_id": "c1", "source": {"simulation_case_id": "s1"}}]
        manifest: dict[str, Any] = {"dataset_id": "pkg", "dataset_name": name, "dataset_view": "steady_flow", "source_case_identities": identities}
        manifest["materials"] = ["lentil", "chickpea"]
        return selection.PublishedDatasetEDAView(manifest=manifest, case_limit=None, loader=_never_loaded).label

    assert label("pkg") == "pkg"
    assert label("Package") == "Package [pkg]"


@pytest.mark.usefixtures("unencoded_figures")
def test_statistics_view_keeps_its_case_count_across_activations() -> None:
    """The nested case-count viewer is rebuilt for the selected datasets but starts at the count the user had chosen."""
    catalog = _catalog()
    state = selection.GeneratedOutputSelectionState(catalog)
    nested: list[ui_panel.ViewPanel] = []

    def plot(**kwargs: Any) -> ui_panel.ViewPanel:
        nested.append(_case_count_viewer(**kwargs))
        return nested[-1]

    def count() -> widgets.IntSlider:
        return next(item for item in _walk(nested[-1].widget) if isinstance(item, widgets.IntSlider))

    view, _export_state = _statistics_view(catalog, state, plot)
    assert count().value == 5
    count().value = 2

    view.deactivate()
    view.activate()
    assert count().value == 2

    state.select_datasets((catalog.views[0].key,))
    assert count().value == 2

    count().value = 20
    view.deactivate()
    view.activate()
    assert count().value == 20


@pytest.mark.usefixtures("unencoded_figures")
def test_hiding_the_statistics_view_supersedes_a_nested_render_in_flight() -> None:
    """A figure that the nested viewer is still drawing when the statistics view is hidden is never exported."""
    catalog = _catalog()
    nested: list[ui_panel.ViewPanel] = []
    shown: list[ui_panel.ViewPanel] = []

    def figure(**_kwargs: Any) -> Figure:
        for view in shown:  # empty while the first figure is drawn
            view.deactivate()
        return Figure()

    def plot(**kwargs: Any) -> ui_panel.ViewPanel:
        nested.append(_case_count_viewer(plot=figure, **kwargs))
        return nested[-1]

    view, export_state = _statistics_view(catalog, selection.GeneratedOutputSelectionState(catalog), plot)
    shown.append(view)
    first = export_state["fig"]
    assert isinstance(first, Figure)

    next(item for item in _walk(nested[-1].widget) if isinstance(item, widgets.IntSlider)).value = 2

    assert export_state["fig"] is first
