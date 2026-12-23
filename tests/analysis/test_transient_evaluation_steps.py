"""Protect how the transient Evaluation views show frames evaluated at different or untrained model steps.

Responsibilities:
  - Check that the scoreboard of one role at two steps ranks and shows the errors of the times both steps reach, so an error
    only the finer step samples never changes the ranking
  - Check that opening a panel reads each frame's evaluated step from its record summaries without loading a case record
  - Check that a single-step panel names its step once under the figure titles, every frame of the sample GIF included, and
    that a panel of a trained and an untrained step names each frame's step with its run, in the horizon plot as well
  - Check that the horizon plot keeps every fixed horizon in place and marks one the step cannot evaluate as not applicable,
    never as a horizon without a case, and that it refuses a frame without its evaluated step
  - Check that frames at different steps classify each record's predicted target evidence on its common times, the reference
    side unchanged, with the native unavailable reasons and the gap reason, and that frames at one step keep the native evidence
  - Check that a step reads as Δt in minutes below an hour, else in hours
  - Check that a comparison of several steps gives one run's frames one colour, a line style per step and, on its line views
    only, a marker per role, refuses more steps than line styles, and leaves a comparison of one step as it was; steps within
    the time tolerance of their sorted neighbours are one step, and such a chain spanning more than the tolerance is refused
  - Check that the run views show a run once per evaluated artifact, also at two steps within the time tolerance, and once
    per run where the frames share their step
  - Check that one run compared at two steps names each complete Δt once in its labels, also a Δt that reads beyond the
    length at which a label facet is shortened
  - Check that custom names that read like a Δt stay as given and never stand for another step's Δt

Design principles:
  - Inputs are small synthetic records and summary rows; the session, panel and plot builders run unchanged
  - Wet fractions come from the real classifier over beds that are wholly above or below the target

This module does NOT:
  - Check the common-time join of the session's errors and gaps, which the transient session tests protect
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.text import Text
from support.transient_evaluation import production_frame, sequence_record

from src import analysis
from src.analysis.artifacts.analysis_artifact_plan import EvaluationStep
from src.analysis.evaluation import evaluation_panel as panel
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract
from src.analysis.evaluation import evaluation_transient_session as session
from src.analysis.evaluation import evaluation_workspace as workspace
from src.analysis.evaluation.evaluation_tables import TransientEvaluationInput
from src.analysis.presentation.analysis_presentation_tables import snapshot_document

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.figure import Figure

_TARGET_LIMIT = 0.5  # the wet-fraction limit every sequence_record persists
_MOISTURE_CHANNELS = slice(2, 4)  # w_surf and w_int of STATE_ORDER
# Grain water of 50 kg/m³ over the synthetic 100 kg/m³ dry bulk density: 0.33 wet basis, above the 0.12 target, wet fraction 1.
_WET_GRAIN_WATER = 50.0


def _record(
    step: float,
    *,
    error: float,
    case_id: str = "case",
    step_mode: str = "trained_step",
    origin: float = 0.0,
    hours: float = 3.0,
    horizon: float | str = "full",
) -> SimpleNamespace:
    """
    Return one case's record evaluated at ``step`` over ``hours`` from ``origin``: every channel errs ``error`` on whole hours, 10 between.

    The full horizon is the full rollout, another one a rolling origin; its run and role are the ones ``production_frame`` names.
    """
    count = round(hours / step) + 1
    times = origin + np.arange(count, dtype=np.float64) * step
    record = sequence_record("autonomous_full" if horizon == "full" else "rolling_origin", horizon, case_id=case_id, length=count)
    record.identity.update(
        dataset_role="id",
        checkpoint_identity={"best_checkpoint_sha256": "d" * 64},
        evaluation_step={"time_step_h": step, "step_mode": step_mode, "stored_interval_h": 0.25},
    )
    record.dataset_role = "id"  # the common-time pairing of the session keys each case by its role
    record.origin_index = round(origin / step)
    record.physical_times = times
    errors = np.where(np.isclose(times % 1.0, 0.0), error, 10.0)
    errors[0] = 0.0
    record.predicted_states = (record.reference_states + errors[:, None, None, None]).astype(np.float32)
    return record


def _texts(figure: Figure) -> list[str]:
    """Return every text of ``figure``, each with its whitespace collapsed (a long title or note wraps)."""
    return [" ".join(text.get_text().split()) for text in figure.findobj(Text)]


def _title_and_note(figure: Figure) -> tuple[str, str]:
    """Return the title and the note ``figure_layout.set_figure_title`` wrote, whitespace collapsed; no note reads empty."""
    title, *note = (" ".join(artist.get_text().split()) for artist in figure.artists if isinstance(artist, Text))
    return title, " ".join(note)


def _widget_tree(widget: object) -> tuple[object, ...]:
    """Return one widget and every nested child in preorder."""
    return (widget, *(item for child in getattr(widget, "children", ()) for item in _widget_tree(child)))


def test_a_scoreboard_of_one_role_at_two_steps_ranks_on_the_shared_hours_whatever_the_finer_step_errs_between_them(tmp_path: Path) -> None:
    """
    The 0.25 h run errs 1 on whole hours and 10 between them, the 1 h run 2: on the hours both reach the 0.25 h run leads.

    Its native error (about 8.7) would rank it last; the scoreboard shows the errors of the shared hours that it ranks by.
    """
    frames = {
        name: production_frame((_record(step, error=error),), artifact_root=str(tmp_path / name))
        for name, step, error in (("hourly", 1.0, 2.0), ("quarter", 0.25, 1.0))
    }
    evaluation = session.TransientEvaluationSession(frames)
    try:
        ranked = panel._transient_comparison_summary(evaluation)
        assert list(ranked["frame"]) == ["quarter", "hourly"]
        (temperature,) = (column for column in ranked.columns if str(column).startswith("physical_rmse_T ["))
        assert ranked[temperature].tolist() == pytest.approx([1.0, 2.0])
        html = "".join(str(child.value) for child in panel._comparison_summary_view(evaluation).children if hasattr(child, "value"))
        assert ">1. quarter · ID<" in html
        assert ">2. hourly · ID<" in html
    finally:
        evaluation.close()
    alone = session.TransientEvaluationSession({"quarter": production_frame((_record(0.25, error=1.0),), artifact_root=str(tmp_path / "alone"))})
    try:  # scored on its own samples, 3 whole hours at 1 and 9 quarter hours at 10, the same run would rank last
        assert alone.selection_errors("quarter")["physical_rmse_T"] == pytest.approx(math.sqrt((3 * 1.0 + 9 * 100.0) / 12))
    finally:
        alone.close()


def _indexed_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loads: list[str]) -> TransientEvaluationInput:
    """Return a two-case input whose sequence index holds array-free summaries and counts each record load instead of opening a case."""
    records = tuple(_record(1.0, error=1.0, case_id=case_id) for case_id in ("low", "high"))
    for number, record in enumerate(records):
        record.record_id = f"record-{number}"
        record.chain_id = f"chain-{number}"
        record.available_horizon = len(record.physical_times) - 1
    table = production_frame(records, artifact_root=str(tmp_path / "artifact")).table
    compact = tuple(SimpleNamespace(**{key: value for key, value in vars(record).items() if not key.endswith("_states")}) for record in records)
    index = analysis.evaluation.transient_artifact.TransientSequenceArtifactIndex(
        root=tmp_path / "artifact",
        dataset_name="transient_dataset",
        dataset_role="id",
        summaries=cast("Any", compact),
        unavailable_horizons=(),
        frame=table.rows,
        provenance=table.metadata.artifact_provenance,
        identity_sha256="f" * 64,
        _rows={record.record_id: {} for record in records},
    )
    by_id = {record.record_id: record for record in records}

    def load(_index: object, record_id: str) -> SimpleNamespace:
        loads.append(record_id)
        return by_id[record_id]

    monkeypatch.setattr(analysis.evaluation.transient_artifact.TransientSequenceArtifactIndex, "record", load)
    return TransientEvaluationInput(table, index)


@pytest.mark.usefixtures("unencoded_figures")
def test_opening_a_panel_reads_the_evaluated_step_from_the_record_summaries_without_loading_a_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An indexed frame of two cases opens its panel, with the step it names under every title, before any case record loads."""
    loads: list[str] = []
    evaluation = session.TransientEvaluationSession({"FNO ID": _indexed_frame(tmp_path, monkeypatch, loads)})
    try:
        built = panel.build_transient_panel(session=evaluation, training_histories=dict)
        assert loads == []
        export_state = panel._LAZY_PANELS[built].export_state
        assert export_state is not None
        assert export_state[panel._STEP_KEY] == "evaluated at Δt 1 h"
        panel.close_panel(built)
    finally:
        evaluation.close()


def test_a_panel_of_a_trained_and_an_untrained_step_names_each_frames_step_with_its_run_also_in_the_horizon_plot(tmp_path: Path) -> None:
    """
    One run evaluated at its trained 1 h and an untrained 0.25 h step: the title and the key name each step after the run.

    The 0.25 h and 0.5 h horizons, which the 1 h step cannot evaluate, are not applicable to both frames of the role.
    """
    frames = {}
    for name, step, mode in (("1 h", 1.0, "trained_step"), ("0.25 h", 0.25, "untrained_step")):
        records = (_record(step, error=1.0, step_mode=mode), _record(step, error=1.0, step_mode=mode, origin=1.0, hours=2.0, horizon=2.0))
        frames[name] = production_frame(records, artifact_root=str(tmp_path / name))
    evaluation = session.TransientEvaluationSession(frames)
    registry = panel._build_transient_sections(
        session=evaluation,
        comparison=True,
        selection_state=None,
        evaluation_compute_device="cpu",
        training_histories=dict,
        frame_runs={name: panel.FrameRun("FNO · B", named=True) for name in frames},
    )
    entries = {title: factory for section_entries, _name in registry.values() for title, factory, _stem in section_entries}
    figure = entries["Error vs rollout horizon"]()
    try:
        title, _note = _title_and_note(figure)
        keys = [" ".join(text.get_text().split()) for legend in figure.legends for text in legend.findobj(Text)]  # its run headings too
        for step in ("evaluated at Δt 1 h", "evaluated at Δt 15 min (untrained Δt)"):
            assert f"FNO · B · {step}" in title
            assert any(f"FNO · B · {step}" in key for key in keys), step
        ticks = {label.get_text().split("\n")[0]: label.get_text() for label in figure.axes[0].get_xticklabels()}
        assert (ticks["0.25"], ticks["0.5"], ticks["2"]) == ("0.25\nn/a", "0.5\nn/a", "2")
    finally:
        plt.close("all")
        evaluation.close()


class _FrameTexts:
    """Stand in for the GIF writer: keep the texts of the figure at each grabbed frame instead of rasterizing it."""

    def __init__(self, _handle: Any, _fps: int) -> None:
        self.frames: list[list[str]] = []
        self.figure: Figure | None = None

    @contextmanager
    def saving(self, figure: Figure, _outfile: str, _dpi: int) -> Iterator[_FrameTexts]:
        """Enter like the real writer's ``saving``, keeping the figure every frame is drawn on."""
        self.figure = figure
        yield self

    def grab_frame(self) -> None:
        """Keep the texts of the frame drawn now."""
        self.frames.append(_texts(cast("Figure", self.figure)))


@pytest.mark.usefixtures("unencoded_figures")
def test_a_single_step_panel_names_its_step_under_the_sample_view_and_every_frame_of_its_gif(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A panel of one 1 h frame: the sample view and each frame of the GIF its button exports, outside a render, name the step."""
    writers: list[_FrameTexts] = []

    def writer(handle: Any, fps: int) -> _FrameTexts:
        writers.append(_FrameTexts(handle, fps))
        return writers[-1]

    monkeypatch.setattr(panel, "_HandleGifWriter", writer)
    monkeypatch.setattr(analysis.ui.notebook, "_export_destination", lambda: tmp_path)
    evaluation = session.TransientEvaluationSession({"FNO ID": production_frame((_record(1.0, error=1.0),), artifact_root=str(tmp_path / "run"))})
    built = panel.build_transient_panel(session=evaluation, training_histories=dict)
    lazy = panel._LAZY_PANELS[built]
    entries = {title.split(". ", 1)[1]: factory for section in lazy.sections for title, factory, _name in section.entries}
    try:
        view = entries["Sample GT vs Prediction"](export_state=lazy.export_state)
        assert lazy.export_state is not None
        assert any("evaluated at Δt 1 h" in text for text in _texts(lazy.export_state["fig"]))
        (button,) = (item for item in _widget_tree(view.widget) if isinstance(item, widgets.Button) and item.description == "Export GIF")
        button.click()
        (gif,) = writers
        assert len(gif.frames) == 4  # one per stored time: 0, 1, 2 and 3 h
        assert all(any("evaluated at Δt 1 h" in text for text in texts) for texts in gif.frames)
    finally:
        panel.close_panel(built)
        evaluation.close()
        plt.close("all")


def test_the_horizon_plot_marks_a_fixed_horizon_the_step_cannot_evaluate_not_applicable_never_as_one_without_a_case() -> None:
    """
    A 1 h frame with cases at 1 h and 2 h: 0.25 h and 0.5 h keep their places, their ticks say «n/a» and the note names them.

    The 4 h horizon, which the step could evaluate, stays a horizon without a case; every fixed horizon has its tick.
    """
    summary = pd.DataFrame.from_records(
        {
            "frame": "A",
            "material_family": "lentil",
            "dataset_role": "id",
            "mode": "rolling_origin",
            "requested_horizon": horizon,
            "scope": "cumulative",
            "normalized_drying_group_macro_rmse": 0.1 * horizon,
            "elapsed_physical_time_median": horizon,
            "contributing_record_count": 1,
            "model_kind": "fno",
            "run_name": "run",
            "checkpoint_sha256": "run-checkpoint",
            "time_step_h": 1.0,
        }
        for horizon in (1.0, 2.0)
    )
    styles = analysis.evaluation.plots.series.comparison_styles(
        summary[list(analysis.evaluation.plots.series.ENTITY_COLUMNS)].itertuples(index=False, name=None)
    )
    plot = analysis.evaluation.plots.transient.plot_horizon_error
    figure = plot(summary, styles=styles, steps={"A": 1.0})
    try:
        ticks = [label.get_text() for label in figure.axes[0].get_xticklabels()]
        assert len(ticks) == len(analysis.evaluation.transient_artifact.FIXED_HORIZONS_H)
        assert ticks[:5] == ["0.25\nn/a", "0.5\nn/a", "1", "2", "4\nno case"]
        _title, note = _title_and_note(figure)
        assert "not applicable at Δt 1 h: 0.25, 0.5 h" in note
        assert "no case at horizon 0.25" not in note
        assert "no case at horizon 0.5" not in note
        assert "no case at horizon 4" in note
    finally:
        plt.close(figure)
    # Without a frame's step, an inapplicable horizon could not be told from one without a case: the plot refuses.
    with pytest.raises(TypeError, match="steps"):
        cast("Any", plot)(summary, styles=styles)
    with pytest.raises(ValueError, match=r"evaluated Δt.*\['A'\]"):
        plot(summary, styles=styles, steps={})


def _drying(record: SimpleNamespace, *, dry_from: float = math.inf) -> SimpleNamespace:
    """Make the whole predicted bed wet before ``dry_from`` and dry from it on, so its wet fraction is 1, then 0."""
    states = np.array(record.predicted_states, copy=True)
    states[:, _MOISTURE_CHANNELS] = np.where(record.physical_times < dry_from, _WET_GRAIN_WATER, 0.0)[:, None, None, None]
    record.predicted_states = states
    return record


def _joined(records: dict[float, SimpleNamespace]) -> dict[float, Any]:
    """Return each step's one record of a case joined on the common times of all the steps' frames."""
    joined = session._join_case({f"{step:g} h": (record,) for step, record in records.items()}, {f"{step:g} h": step for step in records})
    return {step: joined[f"{step:g} h"][0] for step in records}


def _split(target: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the predicted and the other keys of one target evidence mapping."""
    predicted = {key: value for key, value in target.items() if key.startswith("predicted_")}
    return predicted, {key: value for key, value in target.items() if key not in predicted}


def _common_time_evidence(*, reached: bool, time: float | None, gap: float, negative_water: bool = False) -> dict[str, Any]:
    """Return available predicted target evidence on the common times, whose last one is 3 h."""
    return {
        "predicted_evidence_scope": "common_times",
        "predicted_available": True,
        "predicted_unavailable_reason": None,
        "predicted_reached": reached,
        "predicted_time_to_target": time,
        "predicted_censored": not reached,
        "predicted_final_gap": gap,
        "predicted_final_time": 3.0,
        "predicted_negative_water": negative_water,
    }


def _unavailable_evidence(reason: str) -> dict[str, Any]:
    """Return unavailable predicted target evidence on the common times with ``reason``."""
    return {
        "predicted_evidence_scope": "common_times",
        "predicted_available": False,
        "predicted_unavailable_reason": reason,
        "predicted_reached": False,
        "predicted_time_to_target": None,
        "predicted_censored": False,
        "predicted_final_gap": None,
        "predicted_final_time": None,
        "predicted_negative_water": False,
    }


def test_frames_at_two_steps_read_the_predicted_target_on_their_common_times_and_keep_the_reference_side() -> None:
    """
    Beside a 1 h frame, a 0.25 h prediction at the target from 2.25 h crosses the limit 0.5 at 2.5 h on the common hours.

    The crossing is interpolated between the common hours 2 h (wet fraction 1) and 3 h (0). One at the target only from
    3.25 h, after the last common hour, is censored with the gap and time of 3 h; the 1 h prediction, wet throughout, is
    censored too. Every reference side stays as persisted.
    """
    for dry_from, hours, expected in ((2.25, 3.0, (True, 2.5, -_TARGET_LIMIT)), (3.25, 3.5, (False, None, 1.0 - _TARGET_LIMIT))):
        records = {0.25: _drying(_record(0.25, error=1.0, hours=hours), dry_from=dry_from), 1.0: _drying(_record(1.0, error=1.0))}
        reduced = _joined(records)
        reached, time, gap = expected
        assert _split(reduced[0.25].target)[0] == _common_time_evidence(reached=reached, time=time, gap=gap), dry_from
        assert _split(reduced[1.0].target)[0] == _common_time_evidence(reached=False, time=None, gap=1.0 - _TARGET_LIMIT)
        for step, record in records.items():
            assert _split(reduced[step].target)[1] == _split(record.target)[1]


def test_a_record_with_a_persisted_nonfinite_prediction_stays_unavailable_on_the_common_times() -> None:
    """A 0.25 h prediction at the target from 2.25 h whose persisted validity is non-finite keeps the native reason."""
    quarter = _drying(_record(0.25, error=1.0), dry_from=2.25)
    quarter.prediction_validity = {"status": validity_contract.NONFINITE}
    reduced = _joined({0.25: quarter, 1.0: _drying(_record(1.0, error=1.0))})
    assert _split(reduced[0.25].target)[0] == _unavailable_evidence("prediction_contains_nonfinite_model_output")


def test_a_record_with_negative_water_at_a_common_time_reaches_the_target_there_and_is_marked() -> None:
    """A 0.25 h prediction whose whole bed holds negative water at 2 h, a common hour, crosses at 1.5 h and carries the mark."""
    quarter = _drying(_record(0.25, error=1.0), dry_from=2.25)
    quarter.predicted_states[8, _MOISTURE_CHANNELS] = -0.1  # 2 h
    reduced = _joined({0.25: quarter, 1.0: _drying(_record(1.0, error=1.0))})
    assert _split(reduced[0.25].target)[0] == _common_time_evidence(reached=True, time=1.5, gap=-_TARGET_LIMIT, negative_water=True)


def test_a_record_without_a_common_time_after_its_origin_has_no_predicted_target_evidence() -> None:
    """A 2 h chain (0, 2, 4 h) and a 3 h chain (0, 3 h) share no time: both records' predictions are unavailable, the reference stays."""
    records = {2.0: _drying(_record(2.0, error=1.0, hours=4.0)), 3.0: _drying(_record(3.0, error=1.0))}
    reduced = _joined(records)
    for step, record in records.items():
        assert reduced[step].unavailable_reason == "no_common_time_after_origin"
        assert _split(reduced[step].target)[0] == _unavailable_evidence("no_common_time_after_origin")
        assert _split(reduced[step].target)[1] == _split(record.target)[1]


def test_frames_at_one_step_keep_the_native_predicted_target_evidence(tmp_path: Path) -> None:
    """Two 1 h frames are not joined: each scored record carries its persisted target evidence on the regular sequence grid."""
    records = {name: _drying(_record(1.0, error=1.0), dry_from=2.0) for name in ("A", "B")}
    evaluation = session.TransientEvaluationSession(
        {name: production_frame((record,), artifact_root=str(tmp_path / name)) for name, record in records.items()}
    )
    try:
        for name, record in records.items():
            (scored,) = evaluation._scored_records(name)
            assert scored.target == record.target
            assert scored.target["predicted_evidence_scope"] == "regular_sequence_grid"
    finally:
        evaluation.close()


@pytest.mark.parametrize(("hours", "label"), [(0.25, "Δt 15 min"), (0.1, "Δt 6 min"), (1.0, "Δt 1 h"), (1.0 - 1e-12, "Δt 1 h"), (1.5, "Δt 1.5 h")])
def test_a_step_reads_as_delta_t_in_minutes_below_an_hour_else_in_hours(hours: float, label: str) -> None:
    """A quarter and a tenth of an hour read in minutes, an hour and one and a half hours in hours; an untrained step says so."""
    transient = analysis.evaluation.plots.transient
    assert transient.step_display(hours, "trained_step") == label
    assert transient.evaluated_step_label(hours, "untrained_step") == f"evaluated at {label} (untrained Δt)"


def _facts(role: str, step: float, *, kind: str = "fno", checkpoint: str = "d" * 64) -> tuple[str, str, str, str, float]:
    """Return the entity facts of the lentil series of one run in ``role`` evaluated at ``step`` hours."""
    return kind, role, "lentil", checkpoint, step


def _style_of(styles: Any, member: tuple[Any, ...]) -> Any:
    """Return the comparison style that the views look up for the series of one member."""
    return analysis.evaluation.plots.series.select_styles({"series": [member]}, styles)["series"]


def test_one_run_at_two_steps_keeps_its_colour_and_takes_a_line_style_per_step_and_a_marker_per_role() -> None:
    """A run's frames share its colour, finest step first in `-` then `--`; the role is the marker and the bar hatch stays the role's."""
    semantics = analysis.presentation.visual_semantics
    series = analysis.evaluation.plots.series
    members = [_facts("id", 0.25), _facts("id", 1.0), _facts("parameter_ood", 1.0)]
    styles = series.comparison_styles(members)
    fine, coarse, ood = (_style_of(styles, member) for member in members)
    assert fine.color == coarse.color == ood.color
    assert (fine.linestyle, coarse.linestyle, ood.linestyle) == ("-", "--", "--")
    assert (fine.marker, coarse.marker, ood.marker) == tuple(semantics.ROLE_MARKERS[role] for role in ("id", "id", "parameter_ood"))
    assert ood.hatch == semantics.ROLE_HATCHES["parameter_ood"]
    runs = series.comparison_styles(_facts("id", step, kind=kind, checkpoint=kind) for kind in ("fno", "uno") for step in (0.25, 1.0))
    by_run = {kind: [_style_of(runs, _facts("id", step, kind=kind, checkpoint=kind)) for step in (0.25, 1.0)] for kind in ("fno", "uno")}
    for pair in by_run.values():  # several runs: each run is one colour, told by its steps' line styles
        assert pair[0].color == pair[1].color
        assert [style.linestyle for style in pair] == ["-", "--"]
    assert by_run["fno"][0].color != by_run["uno"][0].color


def test_a_comparison_at_one_step_keeps_its_role_line_styles_and_has_no_role_marker() -> None:
    """At one step the role stays the line style and no style carries a role marker, for one run and for several."""
    semantics = analysis.presentation.visual_semantics
    for kinds in (("fno",), ("fno", "uno")):
        members = [_facts(role, 1.0, kind=kind, checkpoint=kind) for kind in kinds for role in ("id", "parameter_ood")]
        styles = analysis.evaluation.plots.series.comparison_styles(members)
        for member in members:
            style = _style_of(styles, member)
            assert (style.linestyle, style.marker) == (semantics.ROLE_LINESTYLES[member[1]], None)
            if len(kinds) == 1:
                assert style == semantics.series_style(material="lentil", role=member[1])


def test_more_steps_than_line_styles_are_refused() -> None:
    """Four steps take the four line styles, the finest first; a fifth raises ``ValueError`` naming the limit."""
    series = analysis.evaluation.plots.series
    steps = (0.25, 0.5, 1.0, 2.0, 4.0)
    styles = series.comparison_styles(_facts("id", step) for step in steps[:4])
    assert [_style_of(styles, _facts("id", step)).linestyle for step in steps[:4]] == ["-", "--", ":", "-."]
    with pytest.raises(ValueError, match="at most 4 evaluated Δt"):
        series.comparison_styles(_facts("id", step) for step in steps)


@pytest.mark.parametrize("twins", [(0.25, 0.25 + 1e-12), (0.25000000049, 0.25000000051)], ids=["rounding", "across-a-decimal-grid"])
def test_steps_within_the_time_tolerance_are_one_step_with_one_style_per_role(twins: tuple[float, float]) -> None:
    """
    Two steps within the time tolerance are one Δt: each role keeps its one-Δt style, and beside four other Δt no fifth is counted.

    0.25000000049 h and 0.25000000051 h lie 2e-11 h apart, yet on either side of the ninth decimal: no grid groups them.
    """
    semantics = analysis.presentation.visual_semantics
    series = analysis.evaluation.plots.series
    styles = series.comparison_styles(_facts(role, step) for role in ("id", "parameter_ood") for step in twins)
    for role in ("id", "parameter_ood"):
        assert {_style_of(styles, _facts(role, step)) for step in twins} == {semantics.series_style(material="lentil", role=role)}
    four = series.comparison_styles(_facts("id", step) for step in (*twins, 0.5, 1.0, 2.0))
    assert _style_of(four, _facts("id", twins[1])) == _style_of(four, _facts("id", twins[0]))
    assert [_style_of(four, _facts("id", step)).linestyle for step in (*twins, 0.5, 1.0, 2.0)] == ["-", "-", "--", ":", "-."]  # one rank


def test_steps_chained_within_the_time_tolerance_but_spanning_more_are_refused() -> None:
    """0.25, 0.25 + 0.8e-6 and 0.25 + 1.6e-6 h: each neighbour lies within the 1e-6 h tolerance, the three span more; neither one Δt nor distinct."""
    with pytest.raises(ValueError, match="neither one Δt nor distinct"):
        analysis.evaluation.plots.series.comparison_styles(_facts("id", step) for step in (0.25, 0.25 + 0.8e-6, 0.25 + 1.6e-6))


def _one_run_at_steps(tmp_path: Path, steps: dict[str, float]) -> session.TransientEvaluationSession:
    """Open one run's frames at ``steps``, each with a full rollout and a rolling origin; the run records its training as an A0 stage."""
    frames = {}
    for name, step in steps.items():
        records = (_record(step, error=1.0), _record(step, error=1.0, origin=1.0, hours=2.0, horizon=2.0))
        data = production_frame(records, artifact_root=str(tmp_path / name))
        trained = {
            **(data.table.metadata.completed_run_summary or {}),
            "model_kind": "fno",
            "elapsed_seconds": 3600.0,
            "training_units": {"train_cases": 10},
            "terminal_controller": {"arm": "A0"},
        }
        metadata = replace(data.table.metadata, completed_run_summary=snapshot_document(trained))
        frames[name] = TransientEvaluationInput(replace(data.table, metadata=metadata), data.source)
    return session.TransientEvaluationSession(frames)


def test_a_session_of_one_run_at_two_steps_marks_the_role_on_its_line_views_and_not_on_its_bars(tmp_path: Path) -> None:
    """
    The horizon plot of a run at 0.25 h and 1 h draws both frames in the run's colour, `-` and `--`, each named by its Δt.

    Its lines carry the role marker; the channel-error bars, which draw no line style, keep the style of one Δt: no marker.
    """
    evaluation = _one_run_at_steps(tmp_path, {"quarter": 0.25, "hourly": 1.0})
    registry = panel._build_transient_sections(
        session=evaluation,
        comparison=True,
        selection_state=None,
        evaluation_compute_device="cpu",
        training_histories=dict,
        frame_runs={name: panel.FrameRun("FNO · B", named=True) for name in evaluation.frame_names},
    )
    entries = {title: factory for section_entries, _name in registry.values() for title, factory, _stem in section_entries}
    figure = entries["Error vs rollout horizon"]()
    try:
        lines = {line.get_label(): line for line in figure.axes[0].get_lines() if line.get_label().endswith("— cumulative")}
        (fine,) = (line for label, line in lines.items() if "evaluated at Δt 15 min" in label)
        (coarse,) = (line for label, line in lines.items() if "evaluated at Δt 1 h" in label)
        assert to_hex(fine.get_color()) == to_hex(coarse.get_color())
        assert (fine.get_linestyle(), coarse.get_linestyle()) == ("-", "--")
        assert fine.get_marker() == coarse.get_marker() == analysis.presentation.visual_semantics.ROLE_MARKERS["id"]
        bars = analysis.evaluation.plots.transient.plot_channel_error(evaluation.dataset_dataframe(), styles=evaluation.series_styles())
        assert bars.axes[0].patches
        assert not bars.axes[0].collections  # one run of one material: no marker over its bars, as at one Δt
    finally:
        plt.close("all")
        evaluation.close()


@pytest.mark.parametrize(
    ("steps", "rows"),
    [
        ({"quarter": 0.25, "hourly": 1.0}, ["FNO · B · evaluated at Δt 15 min", "FNO · B · evaluated at Δt 1 h"]),
        ({"A": 1.0, "B": 1.0}, ["FNO · B"]),
        ({"A": 0.25, "B": 0.25 + 1e-12}, ["FNO · B · A", "FNO · B · B"]),
    ],
)
def test_the_run_views_show_a_run_once_per_step_where_the_frames_differ_in_it_else_once(
    tmp_path: Path, steps: dict[str, float], rows: list[str]
) -> None:
    """
    The configuration and work tables have a row and the break-even a panel per run and step, named by the run's label and Δt.

    Two persisted steps are two artifacts with their own timing, also within the time tolerance (0.25 h and 0.25 h + 1e-12 h):
    two rows, which read alike and so are told apart by their frame, as equal run labels are. One step is one row.
    """
    evaluation = _one_run_at_steps(tmp_path, steps)
    try:
        runs = panel._step_runs({name: panel.FrameRun("FNO · B", named=True) for name in steps}, panel._evaluated_steps(evaluation))
        assert list(panel._transient_architecture_table(evaluation, runs).index) == rows
        assert list(panel._transient_work_table(evaluation, runs).index) == rows
        figure, details = cast("tuple[Figure, str]", panel._transient_break_even(evaluation, runs))
        assert [line.split(": ")[0] for line in details.splitlines()] == rows
        plt.close(figure)
    finally:
        evaluation.close()


@pytest.mark.parametrize("untrained", [(0.123456789,), (0.123456789, 0.123456789 + 1e-12)], ids=["long", "long-and-alike"])
def test_one_run_at_several_steps_names_each_complete_delta_t_once_however_long_it_reads(untrained: tuple[float, ...]) -> None:
    """
    One run at 0.25 h and at an untrained 0.123456789 h, whose Δt reads beyond the length at which a label facet is shortened.

    Its catalog labels, its comparison labels and the labels the panel shows of them are distinct and each name the complete
    Δt once, never shortened and without a second Δt beside it; so also beside a second artifact within the time tolerance,
    whose Δt reads alike.
    """
    steps = (EvaluationStep(0.25, "trained_step"), *(EvaluationStep(step, "untrained_step") for step in untrained))
    facts = {"model_family": "fno", "model_label": "fno_m2x2_h4_l1", "stage": "B", "seed": 9, "pair_label": None, "config_label": None}
    runs: tuple[Any, ...] = tuple(
        SimpleNamespace(**facts, dataset_id=None, run_name="a", run_dir=Path("/x/a"), evaluation_step=step, key=f"/x/a#{step.folder_name}")
        for step in steps
    )
    labels = workspace._run_labels(runs, compared=True)
    shown = panel._step_runs(
        {label: panel.FrameRun(label, named=True) for label in labels},
        {label: (step.time_step_h, step.step_mode) for label, step in zip(labels, steps, strict=True)},
    )
    assert shown is not None
    catalog = workspace._run_labels(runs)
    assert len(set(catalog)) == len(set(labels)) == len(steps)
    displays = [analysis.evaluation.plots.transient.step_display(step.time_step_h, step.step_mode) for step in steps]
    assert len(displays[1]) > analysis.presentation.display_labels._FACET_MINIMUM_WIDTH  # «Δt 7.40741 min (untrained Δt)»
    for index, display in enumerate(displays):
        for text in (catalog[index], labels[index], shown[labels[index]].shown):
            assert text.count(display) == 1, text
            assert "Δt" not in text.replace(display, ""), text  # no shortened or second Δt beside it


def test_custom_names_that_read_like_a_delta_t_stay_as_given_and_never_stand_for_another_step() -> None:
    """
    Custom names that read like a Δt stay as given and never stand for another step's Δt.

    A run listed once whose custom name equals another run's stepped label keeps that name, the stepped entry separating instead;
    a custom name that holds a Δt of another step mode as a prefix does not count as naming its own entry's Δt.
    """
    facts = {"model_family": "fno", "model_label": "fno_m2x2_h4_l1", "stage": "B", "seed": 9, "pair_label": None, "config_label": None}
    quarter, hourly = EvaluationStep(0.25, "trained_step"), EvaluationStep(1.0, "trained_step")
    runs: tuple[Any, ...] = tuple(
        SimpleNamespace(**facts, dataset_id=None, run_name=run, run_dir=Path(f"/x/{run}"), evaluation_step=step, key=f"/x/{run}#{step.folder_name}")
        for run, step in (("a", quarter), ("a", hourly), ("b", quarter))
    )
    labels = workspace._run_labels(runs, compared=True, names={Path("/x/a"): "Alpha", Path("/x/b"): "Alpha · Δt 15 min"})
    assert labels[2] == "Alpha · Δt 15 min"
    assert labels[0] != labels[2]
    assert labels[0].startswith("Alpha · Δt 15 min · ")
    assert labels[1] == "Alpha · Δt 1 h"
    trial = {"t": panel.FrameRun("Trial · Δt 15 min (untrained Δt)", named=True), "u": panel.FrameRun("Other", named=True)}
    shown = panel._step_runs(trial, {"t": (0.25, "trained_step"), "u": (1.0, "trained_step")})
    assert shown is not None
    assert shown["t"].shown == "Trial · Δt 15 min (untrained Δt) · evaluated at Δt 15 min"
