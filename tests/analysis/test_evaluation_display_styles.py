"""Protect that a steady run keeps its style across the Evaluation views and that the Pareto legend keys only what it draws.

Responsibilities:
  - Check that the break-even of a steady comparison draws its costable run in the colour the dataset views give it, with
    the run that has no training evidence named apart
  - Check that the Pareto legend keys a filled or an open marker for each loss with a drawn point, and no material, marker or
    swatch of a point the log axis cannot show

Design principles:
  - Inputs are two runs of the small steady fixture; the panel's own scope cuts the datasets as a notebook does

This module does NOT:
  - Check numbers, figure geometry or the transient views
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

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


def _scope(tmp_path: Path, *, physics_b: bool = False) -> panel._SteadyScope:
    """
    Return the comparison scope of two FNO runs «A» and «B» over their ID role, each with one lentil and one chickpea case.

    Only «A» has its training evidence; with ``physics_b`` run «B» trains with the physics loss.
    """
    frame, _grid = steady_frame(tmp_path)
    frame.rows.loc[1, "material_family"] = "chickpea"
    summary = frame.metadata.completed_run_summary or {}

    def peer_run(provenance: dict[str, Any]) -> None:
        provenance["run"].update(name="steady-peer", effective_config_digest="f" * 64, best_checkpoint_sha256="1" * 64)
        provenance["model"]["physics_enabled"] = physics_b

    peer = edited(frame, peer_run, completed_run_summary=snapshot_document({**summary, "run_name": "steady-peer"}))
    trained = {**summary, "model_kind": "fno", "elapsed_seconds": 3600.0, "training_units": {"train_cases": 10}}
    runs = {"A": edited(frame, completed_run_summary=snapshot_document(trained)), "B": peer}
    live = analysis.evaluation.session.EvaluationSession(runs)
    return panel._SteadyScope([panel.EvaluationContext(key="id", label="ID", datasets=runs)], session=live, comparison=True, refused_roles={})


def _cuts(scope: panel._SteadyScope, *materials: str) -> dataset_cuts.DisplayFrames:
    """Return the ID cuts of ``materials`` as the panel hands them to a view."""
    return scope.frames(selection.resolve_choices(scope.inventory, [(material, "id") for material in materials], pooled=False))


def _pareto(cuts: dataset_cuts.DisplayFrames) -> tuple[Figure, dict[str, Any]]:
    """Return the Pareto figure of ``cuts`` and its legend entries by label: lines, and a run of mixed markers as its colour patch."""
    figure = analysis.evaluation.plots.run_summary.plot_accuracy_physics_pareto(datasets=cuts)
    legends = [*figure.legends, *(legend for axis in figure.axes if (legend := axis.get_legend()) is not None)]
    return figure, {
        text.get_text(): handle
        for legend in legends
        for text, handle in zip(legend.get_texts(), legend.legend_handles, strict=True)
        if isinstance(handle, Line2D | Patch)
    }


def test_a_steady_comparisons_break_even_draws_its_costable_run_in_the_colour_of_the_dataset_views(tmp_path: Path) -> None:
    """Of two runs only «A» has its training evidence: its cost takes the colour every dataset view gives «A»; «B» is named apart."""
    scope = _scope(tmp_path)
    registry = panel._build_sections(scope, comparison=True)

    figure, details = {title: factory for title, factory, _stem in registry["runtime"][0]}["Break-even"]()

    cuts = _cuts(scope, "lentil", "chickpea")
    styles = analysis.evaluation.plots.series.series_styles(cuts)
    colours = {to_hex(styles[key].color) for key, (_dataset, model) in cuts.labels.items() if model == "A"}
    (drawn,) = [axis for axis in figure.axes if axis.lines]
    assert colours == {to_hex(drawn.lines[1].get_color())}
    assert {"A", "B"}.intersection(figure.get_supxlabel().split()) == {"B"}  # only the run without evidence is named apart
    assert details.startswith("A:")


def test_the_pareto_legend_keys_the_filled_and_the_open_marker_of_the_loss(tmp_path: Path) -> None:
    """Run «B» trains with the physics loss and «A» without: each loss entry is filled as the points of the runs that train with it."""
    cuts = _cuts(_scope(tmp_path, physics_b=True), "lentil")

    figure, entries = _pareto(cuts)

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
    cuts = _cuts(_scope(tmp_path, physics_b=True), "lentil")
    (physics,) = [key for key, (_dataset, model) in cuts.labels.items() if model == "B"]
    aggregate = {**(cuts[physics].metadata.normalized_group_macro_rmse or {}), "available": False, "value": None, "finite_value_count": 0}
    unavailable = edited(cuts[physics], normalized_group_macro_rmse=snapshot_document(aggregate))

    _figure, entries = _pareto(dataset_cuts.DisplayFrames({**cuts, physics: unavailable}, cuts.labels))

    assert "Physics-informed loss" not in entries
    assert "Data loss only" in entries


def test_the_pareto_legend_keys_no_material_whose_points_the_log_axis_cannot_show(tmp_path: Path) -> None:
    """
    Every chickpea median is 0, below the log axis, so no chickpea point shows.

    The Material key names only lentil, and each run keeps the lentil marker of its drawn points, never a swatch for the marker of
    its undrawn ones.
    """
    cuts = _cuts(_scope(tmp_path), "lentil", "chickpea")
    for key, (dataset, _model) in cuts.labels.items():
        if "Chickpea" in dataset:
            cuts[key].rows.loc[:, list(analysis.evaluation.dataframe.STEADY_PHYSICS_METRICS)] = 0.0

    _figure, entries = _pareto(cuts)

    assert "Lentil" in entries
    assert "Chickpea" not in entries
    assert [type(entries[run]) for run in ("A", "B")] == [Line2D] * 2  # never a swatch
    assert [entries[run].get_marker() for run in ("A", "B")] == [entries["Lentil"].get_marker()] * 2  # the marker of the drawn points
