"""Protect that a steady run keeps its style across the Evaluation views and that a legend keys every marker it draws.

Responsibilities:
  - Check that the break-even of a steady comparison draws its costable run in the colour the dataset views give it, with
    the run that has no training evidence named apart
  - Check that the Pareto legend keeps the one marker a run's drawn points share and gives a run of several markers a colour
    swatch, keys a filled or an open marker for each loss with a drawn point and keys each material by the marker its points take

Design principles:
  - Inputs are two runs of the small steady fixture; the panel's own scope cuts the datasets as a notebook does

This module does NOT:
  - Check numbers, figure geometry or the transient views
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from support.steady_evaluation import edited, steady_frame

from src import analysis
from src.analysis.evaluation import evaluation_datasets as dataset_cuts
from src.analysis.evaluation import evaluation_panel as panel
from src.analysis.presentation import dataset_selection as selection
from src.analysis.presentation.analysis_presentation_tables import snapshot_document

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure
    from matplotlib.typing import ColorType

    from src.analysis.evaluation.evaluation_tables import SteadyTable


def _two_runs(tmp_path: Path, *, physics_b: bool) -> dict[str, SteadyTable]:
    """
    Return two FNO runs «A» and «B» of the steady fixture, each with one lentil and one chickpea case, «A» with its training evidence.

    With ``physics_b`` run «B» trains with the physics loss.
    """
    frame, _grid = steady_frame(tmp_path)
    frame.rows.loc[1, "material_family"] = "chickpea"
    summary = frame.metadata.completed_run_summary or {}

    def peer_run(provenance: dict[str, Any]) -> None:
        provenance["run"].update(name="steady-peer", effective_config_digest="f" * 64, best_checkpoint_sha256="1" * 64)
        provenance["model"]["physics_enabled"] = physics_b

    peer = edited(frame, peer_run, completed_run_summary=snapshot_document({**summary, "run_name": "steady-peer"}))
    trained = {**summary, "model_kind": "fno", "elapsed_seconds": 3600.0, "training_units": {"train_cases": 10}}
    return {"A": edited(frame, completed_run_summary=snapshot_document(trained)), "B": peer}


def _scope(tmp_path: Path, *, physics_b: bool = False) -> panel._SteadyScope:
    """Return the comparison scope of the two runs over their ID role, bound to a session of its own that the test leaves to collection."""
    runs = _two_runs(tmp_path, physics_b=physics_b)
    live = analysis.evaluation.session.EvaluationSession(runs)
    return panel._SteadyScope([panel.EvaluationContext(key="id", label="ID", datasets=runs)], session=live, comparison=True, refused_roles={})


def _unavailable(cuts: dataset_cuts.DisplayFrames, key: str) -> dataset_cuts.DisplayFrames:
    """Return ``cuts`` with the cut ``key`` replaced by a copy whose objective aggregate is unavailable."""
    aggregate = {**(cuts[key].metadata.normalized_group_macro_rmse or {}), "available": False, "value": None, "finite_value_count": 0}
    replaced = edited(cuts[key], normalized_group_macro_rmse=snapshot_document(aggregate))
    return dataset_cuts.DisplayFrames({**cuts, key: replaced}, cuts.labels)


def test_a_steady_comparisons_break_even_draws_its_costable_run_in_the_colour_of_the_dataset_views(tmp_path: Path) -> None:
    """Of two runs only «A» has its training evidence: its cost takes the colour every dataset view gives «A»; «B» is named apart."""
    scope = _scope(tmp_path)
    registry = panel._build_sections(scope, comparison=True)

    figure, details = {title: factory for title, factory, _stem in registry["runtime"][0]}["Break-even"]()

    cuts = scope.frames(selection.resolve_choices(scope.inventory, [item.key for item in scope.inventory.items], pooled=False))
    styles = analysis.evaluation.plots.series.series_styles(cuts)
    colours = {to_hex(styles[key].color) for key, (_dataset, model) in cuts.labels.items() if model == "A"}
    (drawn,) = [axis for axis in figure.axes if axis.lines]
    assert colours == {to_hex(drawn.lines[1].get_color())}
    assert {"A", "B"}.intersection(figure.get_supxlabel().split()) == {"B"}  # only the run without evidence is named apart
    assert details.startswith("A:")
    assert "comsol_solver_s" not in details  # the clock reads as its name, not as its storage key


def _pareto_figure(cuts: Any) -> Figure:
    """Return the Pareto figure of ``cuts``."""
    return analysis.evaluation.plots.run_summary.plot_accuracy_physics_pareto(datasets=cuts)


def _pareto_entries(cuts: Any) -> dict[str, Any]:
    """Return the Pareto figure's legend entries of ``cuts`` by label: lines, and a run of mixed markers as its colour patch."""
    return _legend_entries(_pareto_figure(cuts))


def _legend_entries(figure: Figure) -> dict[str, Any]:
    """Return the legend entries of ``figure`` by label."""
    legends = [*figure.legends, *(legend for axis in figure.axes if (legend := axis.get_legend()) is not None)]
    return {
        text.get_text(): handle
        for legend in legends
        for text, handle in zip(legend.get_texts(), legend.legend_handles, strict=True)
        if isinstance(handle, Line2D | Patch)
    }


def test_the_pareto_legend_keys_the_filled_and_the_open_marker_of_the_loss(tmp_path: Path) -> None:
    """Run «B» trains with the physics loss and «A» without: each loss entry is filled as the points of the runs that train with it."""
    scope = _scope(tmp_path, physics_b=True)
    cuts = scope.frames(selection.resolve_choices(scope.inventory, [("lentil", "id")], pooled=False))

    figure = _pareto_figure(cuts)

    entries = _legend_entries(figure)
    styles = analysis.evaluation.plots.series.series_styles(cuts)
    colour = {model: to_hex(styles[key].color) for key, (_dataset, model) in cuts.labels.items()}
    filled = {  # whether the points of each run colour are filled
        to_hex(cast("ColorType", points.get_edgecolor()[0])): len(points.get_facecolor()) > 0
        for axis in figure.axes
        for points in axis.collections
        if isinstance(points, PathCollection)
    }
    assert filled[colour["A"]] != filled[colour["B"]]
    assert (entries["Physics-informed loss"].get_markerfacecolor() != "none") == filled[colour["B"]]
    assert (entries["Data loss only"].get_markerfacecolor() != "none") == filled[colour["A"]]


def test_the_pareto_legend_keys_no_loss_whose_runs_draw_no_point(tmp_path: Path) -> None:
    """Run «B» trains with the physics loss but has no available aggregate, so it draws no point: the Loss key names only «A»'s data loss."""
    scope = _scope(tmp_path, physics_b=True)
    cuts = scope.frames(selection.resolve_choices(scope.inventory, [("lentil", "id")], pooled=False))
    (physics,) = [key for key, (_dataset, model) in cuts.labels.items() if model == "B"]

    entries = _pareto_entries(_unavailable(cuts, physics))

    assert "Physics-informed loss" not in entries
    assert "Data loss only" in entries


def test_the_pareto_legend_keys_no_loss_whose_points_the_log_axis_cannot_show(tmp_path: Path) -> None:
    """Run «B» trains with the physics loss but every physics median is 0, below the log axis: no point shows, so no physics key."""
    scope = _scope(tmp_path, physics_b=True)
    cuts = scope.frames(selection.resolve_choices(scope.inventory, [("lentil", "id")], pooled=False))
    (physics,) = [cuts[key] for key, (_dataset, model) in cuts.labels.items() if model == "B"]
    physics.rows.loc[:, list(analysis.evaluation.dataframe.STEADY_PHYSICS_METRICS)] = 0.0

    entries = _pareto_entries(cuts)

    assert "Physics-informed loss" not in entries


def test_the_pareto_legend_keys_each_material_by_the_marker_its_points_take(tmp_path: Path) -> None:
    """Both runs span two materials, so their points take material markers: the key names each material with that marker beside the runs."""
    scope = _scope(tmp_path)
    cuts = scope.frames(selection.resolve_choices(scope.inventory, [("lentil", "id"), ("chickpea", "id")], pooled=False))

    entries = _pareto_entries(cuts)
    markers = analysis.presentation.visual_semantics.MATERIAL_MARKERS
    assert entries["Lentil"].get_marker() == markers["lentil"]
    assert entries["Chickpea"].get_marker() == markers["chickpea"]
    styles = analysis.evaluation.plots.series.series_styles(cuts)
    for run in ("A", "B"):  # points of two markers: the run is its colour as a swatch, whose fill the Loss key tells
        (colour,) = {to_hex(styles[key].color) for key, (_dataset, model) in cuts.labels.items() if model == run}
        assert isinstance(entries[run], Patch)
        assert to_hex(cast("Any", entries[run]).get_facecolor()) == colour
        assert cast("Any", entries[run]).get_edgecolor()[3] == 0.0


def test_the_pareto_legend_keeps_the_one_marker_the_points_of_a_run_share(tmp_path: Path) -> None:
    """Both runs draw only lentil points, which share one marker: each run stays a marker entry, never a swatch."""
    scope = _scope(tmp_path)
    cuts = scope.frames(selection.resolve_choices(scope.inventory, [("lentil", "id")], pooled=False))

    entries = _pareto_entries(cuts)

    assert [type(entries[run]) for run in ("A", "B")] == [Line2D] * 2
    assert entries["A"].get_marker() == entries["B"].get_marker()  # the one marker both runs' points share


@pytest.mark.parametrize("undrawn", ["no-aggregate", "zero-on-log-axis"])
def test_the_pareto_legend_keys_no_material_whose_runs_draw_no_point(tmp_path: Path, undrawn: str) -> None:
    """
    No chickpea point is drawn, for want of an aggregate or because the log axis cannot show a zero median.

    The Material key names only lentil, and each run keeps the lentil marker of its drawn points, never a swatch for the marker of
    its undrawn ones.
    """
    scope = _scope(tmp_path)
    cuts = scope.frames(selection.resolve_choices(scope.inventory, [("lentil", "id"), ("chickpea", "id")], pooled=False))
    for key, (dataset, _model) in cuts.labels.items():
        if "Chickpea" in dataset and undrawn == "no-aggregate":
            cuts = _unavailable(cuts, key)
        elif "Chickpea" in dataset:
            cuts[key].rows.loc[:, list(analysis.evaluation.dataframe.STEADY_PHYSICS_METRICS)] = 0.0

    entries = _pareto_entries(cuts)

    assert "Lentil" in entries
    assert "Chickpea" not in entries
    assert [type(entries[run]) for run in ("A", "B")] == [Line2D] * 2  # never a swatch
    assert [entries[run].get_marker() for run in ("A", "B")] == [entries["Lentil"].get_marker()] * 2  # the marker of the drawn points
