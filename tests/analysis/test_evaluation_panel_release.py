"""Protect the release of a closed Evaluation panel: no widget it built stays registered, and its session or frames go with it.

Responsibilities:
  - Open a transient single-run, a transient comparison, a steady single-model and a steady comparison panel, show every view
    of every tab as a user does, replace the nested viewer of a steady case-count view once, and close the panel
  - Check that no view built an Output widget and that no view failed
  - Check that no widget registered since the build is left, naming each leftover's type and the functions
    that made it, and that the session and the records its views loaded (transient) or the frames (steady) are collected

Design principles:
  - The panels are built over the small synthetic records and frames of the other panel tests, steady frames bound in an
    evaluation session as the workflow binds them
  - A widget leaves ipywidgets' registry only through ``close()``, and a registered widget keeps whatever its callbacks reach;
    a failed view's logged traceback would keep its frames too, so a failure fails the test first

This module does NOT:
  - Check what a view draws, or the release of a panel that was never opened
"""

from __future__ import annotations

import gc
import inspect
import weakref
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ipywidgets as widgets
import matplotlib.pyplot as plt
import pytest
from ipywidgets.widgets import widget as widget_module
from support.steady_evaluation import steady_frame
from support.transient_evaluation import production_frame
from support.widget_construction import built_widget_types
from test_steady_evaluation import _contexts_of, _steady_peer
from test_transient_evaluation_session import _training_histories, _training_history, _two_run_session, sequence_record

from src import analysis
from src.analysis.evaluation import evaluation_panel as panel
from src.analysis.evaluation import evaluation_transient_session as session

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from src.analysis.ui.analysis_ui_notebook import LazyPanel

_REGISTERED = widget_module._instances  # ipywidgets' registry, which a widget leaves only through close()
_SOURCE = str(Path(panel.__file__).resolve().parents[2])  # the src folder, whose frames name the makers of a widget


@pytest.fixture(autouse=True)
def _unencoded_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Show each figure as an empty image widget: its bytes are no part of the release, and encoding them takes most of a run."""
    monkeypatch.setattr(analysis.ui.panel, "figure_image", lambda _figure: widgets.Image(layout=widgets.Layout(align_self="flex-start")))


@contextmanager
def _makers() -> Iterator[dict[int, str]]:
    """Record the innermost functions under ``src`` that built each widget made inside the block, keyed by the widget's id."""
    makers: dict[int, str] = {}
    previous = widgets.Widget._widget_construction_callback

    def record(widget: widgets.Widget) -> None:
        frame, chain = inspect.currentframe(), []
        while frame is not None and len(chain) < 3:  # three frames tell a control's maker from its view
            if frame.f_code.co_filename.startswith(_SOURCE):
                chain.append(f"{Path(frame.f_code.co_filename).stem}.{frame.f_code.co_name}")
            frame = frame.f_back
        makers[id(widget)] = " < ".join(chain) or "outside src"

    widgets.Widget.on_widget_constructed(record)
    try:
        yield makers
    finally:
        widgets.Widget.on_widget_constructed(previous)


def _widget_tree(widget: Any) -> tuple[Any, ...]:
    """Return one widget and every nested child in preorder."""
    return (widget, *(item for child in getattr(widget, "children", ()) for item in _widget_tree(child)))


def _show_every_view(lazy: LazyPanel) -> None:
    """Open the panel and show every view of every tab, as a user selects them."""
    lazy.open()
    for tab, section in enumerate(lazy.sections):
        lazy.tabs.selected_index = tab
        for index in range(len(section.selector.options)):
            section.selector.index = index


def _replace_the_nested_viewer(lazy: LazyPanel, entry: str) -> None:
    """
    Show the case-count view ``entry``, empty its dataset choice and choose the dataset again, so a new nested viewer replaces the shown one.

    The replaced viewer is collected at once, while the display controls it shared stay open in the new one. The choice is emptied
    once more, so the panel closes while its nested viewer is no child of the view.
    """
    tab, section = next((tab, section) for tab, section in enumerate(lazy.sections) if any(entry in title for title in section.titles))
    lazy.tabs.selected_index = tab
    section.selector.index = next(index for index, title in enumerate(section.titles) if entry in title)
    slot = section._current.slot
    assert slot is not None
    replaced = weakref.ref(slot.widget.children[0])
    shared = [item for item in _widget_tree(slot.widget) if isinstance(item, (widgets.ToggleButtons, widgets.Dropdown))]
    body = section._current.widget.children[1]  # the dataset selector's popover body
    box = next(item for item in _widget_tree(body) if isinstance(item, widgets.Checkbox) and not item.disabled)
    box.value = False
    box.value = True
    gc.collect()
    assert shared  # the entry's display controls, which every nested viewer of the view shows
    assert replaced() is None
    assert all(control.comm is not None and control in _widget_tree(slot.widget) for control in shared)
    box.value = False


def _assert_released(caplog: pytest.LogCaptureFixture, before: set[str], makers: dict[int, str], *released: weakref.ref[Any]) -> None:
    """Assert that no view failed, that no widget registered after ``before`` is left, and that every ``released`` object is collected."""
    assert not [record.getMessage() for record in caplog.records if "View failed" in record.getMessage()]
    gc.collect()
    left = [widget for model_id, widget in _REGISTERED.items() if model_id not in before]
    counts = Counter(f"{type(widget).__name__} by {makers.get(id(widget), 'an unknown maker')}" for widget in left)
    assert not left, f"{len(left)} widgets stay registered: " + "; ".join(f"{count} x {name}" for name, count in counts.most_common())
    assert [reference() for reference in released] == [None] * len(released)


def _assert_no_output_widget(built: list[type[widgets.Widget]]) -> None:
    """Assert that no Output was built, not even a temporary one: VS Code's Jupyter extension stalls a kernel on overlapping captures."""
    assert built
    assert not any(issubclass(kind, widgets.Output) for kind in built)


def _transient_release(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    open_session: Callable[[], session.TransientEvaluationSession],
    *,
    comparison: bool,
) -> None:
    """Build a transient panel over the session ``open_session`` opens, show every view, close panel and session, and check what stays."""
    loaded: list[weakref.ref[Any]] = []
    read = session.TransientEvaluationSession.record_for_coordinates

    def record_for_coordinates(self: session.TransientEvaluationSession, *args: Any, **kwargs: Any) -> Any:
        record = read(self, *args, **kwargs)
        loaded.append(weakref.ref(record.predicted_states))  # what a view loaded, which a view left registered would keep
        return record

    monkeypatch.setattr(session.TransientEvaluationSession, "record_for_coordinates", record_for_coordinates)
    before = set(_REGISTERED)
    with _makers() as makers, built_widget_types() as built_here:
        evaluation = open_session()
        runs = {name: panel.FrameRun(name.removesuffix(" ID"), named=True) for name in evaluation.frame_names} if comparison else None
        histories = (lambda: {run.label: _training_history() for run in runs.values()}) if runs else _training_histories  # keyed by run label
        built = panel.build_transient_panel(session=evaluation, comparison=comparison, training_histories=histories, frame_runs=runs)
        _show_every_view(panel._LAZY_PANELS[built])
        assert loaded
        released = weakref.ref(evaluation)
        panel.close_panel(built)
        evaluation.close()
        plt.close("all")
        del evaluation, built
        _assert_released(caplog, before, makers, released, *loaded)
    _assert_no_output_widget(built_here)  # after the teardown, so a failing guard leaves no panel for later tests


def test_a_closed_transient_single_run_panel_leaves_no_widget_and_lets_its_session_go(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every view of a single run shown, then the panel closed: no widget stays registered, the session and its records are collected."""

    def open_session() -> session.TransientEvaluationSession:
        records = (sequence_record("teacher_forced_one_step", 1), sequence_record("autonomous_full", "full"), sequence_record("rolling_origin", 2))
        return session.TransientEvaluationSession({"id": production_frame(records, artifact_root=str(tmp_path / "artifact"))})

    _transient_release(caplog, monkeypatch, open_session, comparison=False)


def test_a_closed_transient_comparison_panel_leaves_no_widget_and_lets_its_session_go(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every view of two compared runs shown, then the panel closed: no widget stays registered, the session and its records are collected."""
    monkeypatch.setattr(session.TransientEvaluationSession, "require_common_comparison_grids", lambda _self: None)  # synthetic records
    _transient_release(caplog, monkeypatch, lambda: _two_run_session(tmp_path), comparison=True)


def _steady_release(tmp_path: Path, caplog: pytest.LogCaptureFixture, *, comparison: bool) -> None:
    """Build a steady panel, show every view, replace one nested case-count viewer, close panel and session, and check what stays."""
    before = set(_REGISTERED)
    with _makers() as makers, built_widget_types() as built_here:
        frame, _grid = steady_frame(tmp_path)
        datasets = {"A": frame, "B": _steady_peer(frame)} if comparison else {"A": frame}
        released = tuple(weakref.ref(item.rows) for item in datasets.values())  # a pair has no weak reference slot; its rows do
        with analysis.evaluation.session.EvaluationSession(datasets) as live:  # bound like the workflow's frames, so cuts bind beside them
            contexts = _contexts_of(datasets, comparison=comparison)
            built = panel._build_panel(session=live, contexts=contexts, comparison=comparison, sections="all")
            lazy = panel._LAZY_PANELS[built]
            _show_every_view(lazy)
            _replace_the_nested_viewer(lazy, "Mean error maps")
            panel.close_panel(built)
        plt.close("all")
        del frame, datasets, contexts, built, lazy
        _assert_released(caplog, before, makers, *released)
    _assert_no_output_widget(built_here)  # after the teardown, so a failing guard leaves no panel for later tests


def test_a_closed_steady_single_model_panel_leaves_no_widget_and_lets_its_frames_go(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Every view of one model shown and one nested viewer replaced, then the panel closed: no widget stays, the frames are collected."""
    _steady_release(tmp_path, caplog, comparison=False)


def test_a_closed_steady_comparison_panel_leaves_no_widget_and_lets_its_frames_go(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Every view of two compared models shown and one nested viewer replaced, then the panel closed: no widget stays, the frames go."""
    _steady_release(tmp_path, caplog, comparison=True)
