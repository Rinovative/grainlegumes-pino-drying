"""Protect the control catalog behind the plot-standard notebook and keep Output widgets out of notebook views.

Responsibilities:
  - Check that every control entry renders once without a frontend and that keys are unique and resolve
  - Check that neither the control entries nor a real notebook panel (notebook 01's generation-input panel, opened and shown
    tab by tab) builds an Output widget while it activates, not even one that never reaches the widget tree
  - Check the unknown-key error, figure rendering into a plot slot, and refusal of other results

Design principles:
  - Entries are built by the real constructors on synthetic data; display calls are captured
  - ipywidgets' construction callback records every widget built inside a guarded block, so a temporary Output counts too

This module does NOT:
  - Check the visual result in a browser or what the generation-input views draw
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import ipywidgets as widgets
import matplotlib.pyplot as plt
import pytest
from support.widget_construction import built_widget_types

from src.analysis import generation_inputs
from src.analysis.ui import analysis_ui_catalog as catalog

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.figure import Figure


@pytest.fixture(autouse=True)
def quiet_display(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Capture the display calls of the catalog."""
    shown: list[Any] = []
    monkeypatch.setattr(catalog, "display", shown.append)
    return shown


def _tree(widget: widgets.Widget) -> Iterator[widgets.Widget]:
    """Yield ``widget`` and every widget nested in it."""
    yield widget
    for child in getattr(widget, "children", ()):
        yield from _tree(child)


def test_every_entry_renders_once_and_no_view_builds_an_output_widget() -> None:
    """VS Code's Jupyter extension stalls a kernel on overlapping Output-capture updates, so no view may build one."""
    entries = catalog.control_entries()
    known = {entry.key for entry in entries}
    assert len(known) == len(entries)
    with built_widget_types() as built:
        for entry in entries:
            assert set(entry.uses) <= known
            assert isinstance(catalog.render(entry), widgets.VBox)
    assert built
    assert not any(issubclass(kind, widgets.Output) for kind in built)


def test_a_real_notebook_panel_builds_no_output_widget_while_its_tabs_activate(
    dataset_catalog: generation_inputs.sources.GenerationInputDatasetCatalog, caplog: pytest.LogCaptureFixture
) -> None:
    """Notebook 01's panel is opened and every tab shown as a user does: its views draw tables, maps and controls, none an Output."""
    try:
        with built_widget_types() as built:
            shell = generation_inputs.panel.build_generation_input_eda_panel(datasets=dataset_catalog)
            next(widget for widget in _tree(shell) if isinstance(widget, widgets.Button)).click()  # open the panel
            tabs = next(widget for widget in _tree(shell) if isinstance(widget, widgets.Tab))
            for index in range(len(tabs.children)):
                tabs.selected_index = index  # activates the section and renders its shown view
    finally:
        plt.close("all")
    assert not [record.getMessage() for record in caplog.records if "View failed" in record.getMessage()]  # every view rendered
    assert any(issubclass(kind, widgets.Image) for kind in built)  # a figure reached its slot
    assert not any(issubclass(kind, widgets.Output) for kind in built)


def test_unknown_key_lists_the_known_keys() -> None:
    with pytest.raises(KeyError, match="dropdowns"):
        catalog.entry("missing")


def test_figure_result_renders_into_a_plot_slot_and_other_results_are_refused(unencoded_figures: list[Figure]) -> None:
    figure = plt.figure()
    rendered = catalog.render(catalog.CatalogEntry("figure", "Figure", lambda: figure))
    assert "glp-plot" in rendered.children[2]._dom_classes
    (image,) = rendered.children[2].children
    assert isinstance(image, widgets.Image)
    assert unencoded_figures == [figure]
    assert not plt.fignum_exists(figure.number)
    with pytest.raises(TypeError, match="expected a widget"):
        catalog.render(catalog.CatalogEntry("text", "Text", lambda: "not a widget"))


def test_show_displays_the_rendered_entry(quiet_display: list[Any]) -> None:
    catalog.show("actions")
    assert isinstance(quiet_display[-1], widgets.VBox)
