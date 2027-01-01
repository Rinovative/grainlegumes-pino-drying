"""Protect how the transient Evaluation views show frames evaluated at different or untrained model steps.

Responsibilities:
  - Check that the scoreboard of one role at two steps ranks and shows the errors of the times both steps reach, so an error
    only the finer step samples never changes the ranking
  - Check that opening a panel reads each frame's evaluated step from its record summaries without loading a case record
  - Check that a single-step panel names its step under the figure titles, every frame of the sample GIF included, and that a panel
    of a trained and an untrained step names each frame's step with its run, in the horizon plot as well
  - Check that the horizon plot keeps every fixed horizon in place and marks one the step cannot evaluate as not applicable,
    never as a horizon without a case, and that it refuses a frame without its evaluated step
  - Check that frames at different steps keep the drying time, status and measures each has alone, also of a run continued past the
    reference and where they share no later time, which leaves only their field errors and rankings refused; that they read only the
    final gap on their common times, which a prediction lost later keeps; and that frames at one step keep the native evidence
  - Check that a case shorter than one step is counted beside the state errors of the others, in one frame and across steps
  - Check that a step reads as Δt in minutes below an hour, else in hours
  - Check that a comparison of several steps gives one run's frames one colour, a line style per step and, on its line views
    only, a marker per role, refuses more steps than line styles, and leaves a comparison of one step as it was
  - Check that the run views show a run once per evaluated step and once per run where the frames share it, and that one run
    compared at two steps names each Δt once in its labels

Design principles:
  - Inputs are small synthetic records and summary rows; the session, panel and plot builders run unchanged
  - Wet fractions come from the real wet-fraction function over beds that are wholly above or below the target

This module does NOT:
  - Check the common-time join of the session's errors and gaps, which the transient session tests protect
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.text import Text
from support.transient_evaluation import production_frame, sequence_record

from src import analysis, domain
from src.analysis.artifacts.analysis_artifact_plan import EvaluationStep
from src.analysis.evaluation import evaluation_panel as panel
from src.analysis.evaluation import evaluation_transient_session as session
from src.analysis.evaluation import evaluation_workspace as workspace
from src.analysis.evaluation.evaluation_tables import TransientEvaluationInput
from src.analysis.presentation.analysis_presentation_tables import snapshot_document

if TYPE_CHECKING:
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
    mode: str | None = None,
    material_family: str = "lentil",
) -> SimpleNamespace:
    """
    Return one case's record evaluated at ``step`` over ``hours`` from ``origin``: every channel errs ``error`` on whole hours, 10 between.

    Without ``mode`` the full horizon is the full rollout, another one a rolling origin; its run and role are the ones ``production_frame`` names.
    """
    count = round(hours / step) + 1
    times = origin + np.arange(count, dtype=np.float64) * step
    mode = mode or ("autonomous_full" if horizon == "full" else "rolling_origin")
    record = sequence_record(mode, horizon, case_id=case_id, length=count, material_family=material_family)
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
    """An indexed frame of two cases opens its panel before any case loads; its sample view, which loads one, and every GIF frame name the step."""
    loads: list[str] = []
    evaluation = session.TransientEvaluationSession({"FNO ID": _indexed_frame(tmp_path, monkeypatch, loads)})
    try:
        built = panel.build_transient_panel(session=evaluation, training_histories=dict)
        assert loads == []
        lazy = panel._LAZY_PANELS[built]
        assert lazy.export_state is not None
        entries = {title.split(". ", 1)[1]: factory for section in lazy.sections for title, factory, _name in section.entries}
        view = entries["Sample GT vs Prediction"](export_state=lazy.export_state)
        assert loads
        assert any("evaluated at Δt 1 h" in text for text in _texts(lazy.export_state["fig"]))
        # A click on «Export GIF» draws outside the view's renders; the writer keeps the texts of each frame here instead of its pixels.
        frames: list[list[str]] = []
        monkeypatch.setattr(analysis.ui.gif.HandleGifWriter, "grab_frame", lambda writer: frames.append(_texts(writer.fig)))
        monkeypatch.setattr(analysis.ui.gif.HandleGifWriter, "finish", lambda _writer: None)
        monkeypatch.setattr(analysis.ui.notebook, "_export_destination", lambda: tmp_path)
        (button,) = (item for row in view.rows for item in row.children if getattr(item, "description", "") == "Export GIF")
        button.click()
        assert [any("evaluated at Δt 1 h" in text for text in texts) for texts in frames] == [True] * 4  # at 0, 1, 2 and 3 h
        panel.close_panel(built)
    finally:
        evaluation.close()
        plt.close("all")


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
        training_histories=dict,
        frame_runs={name: panel.FrameRun("FNO · seed 9", named=True) for name in frames},
    )
    entries = {title: factory for section_entries, _name in registry.values() for title, factory, _stem in section_entries}
    figure = entries["Error vs rollout horizon"]()
    try:
        title, _note = _title_and_note(figure)
        keys = [" ".join(text.get_text().split()) for legend in figure.legends for text in legend.findobj(Text)]  # its run headings too
        for step in ("evaluated at Δt 1 h", "evaluated at Δt 15 min (untrained Δt)"):
            assert f"FNO · seed 9 · {step}" in title
            assert any(f"FNO · seed 9 · {step}" in key for key in keys), step
        ticks = {label.get_text().split("\n")[0]: label.get_text() for label in figure.axes[0].get_xticklabels()}
        assert (ticks["0.25"], ticks["0.5"], ticks["2"]) == ("0.25\nn/a", "0.5\nn/a", "2")
    finally:
        plt.close("all")
        evaluation.close()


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
        assert "no case at horizon 4" in note
    finally:
        plt.close(figure)
    # Without a frame's step, an inapplicable horizon could not be told from one without a case: the plot refuses.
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


def test_a_comparison_of_a_1_h_and_a_4_h_run_keeps_the_drying_time_each_has_alone(tmp_path: Path) -> None:
    """
    Against COMSOL's 36.5 h the 1 h run dries at 30.5 h, the 4 h run, whose chain ends at 36 h, in its continuation at 39 h.

    Drying time, status, error and measures are those of each run evaluated alone, also in the summaries; only the final gap is read
    at the last common hour, 36 h, where the 1 h run is dry and the 4 h run still wet.
    """
    frames = {}
    for step, hours, dry_from, own_time in ((1.0, 37.0, 31.0, 30.5), (4.0, 36.0, math.inf, 39.0)):
        record = _drying(_record(step, error=1.0, hours=hours), dry_from=dry_from)
        last = max(hours, 40.0 if own_time > hours else 0.0)
        record.target["predicted_course"]["time_hours"] = [0.0, hours, last]
        record.target.update(predicted_time_to_target=own_time, predicted_final_time=hours, reference_final_time=37.0)
        record.target.update(reference_reached=True, reference_time_to_target=36.5, reference_final_gap=-0.05)
        record.target["measures"] = {
            side: dict.fromkeys(domain.drying_measures.MEASURES, end) for side, end in (("reference", 36.5), ("predicted", own_time))
        }
        frames[f"{step:g} h"] = production_frame((record,), artifact_root=str(tmp_path / f"{step:g}"))

    def drying(names: tuple[str, ...]) -> dict[str, tuple[Any, ...]]:
        """Return the drying evidence of the frames ``names`` evaluated together."""
        evaluation = session.TransientEvaluationSession({name: frames[name] for name in names})
        try:
            cases = evaluation.case_dataframe(modes=("autonomous_full",)).query("scope == 'endpoint'").set_index("frame")
            summary = evaluation.dataset_dataframe(modes=("autonomous_full",)).query("scope == 'endpoint'").set_index("frame")
        finally:
            evaluation.close()
        columns = [f"{side}_{name}" for side in ("predicted", "error") for name in ("time_to_target", *domain.drying_measures.MEASURES)]
        columns += ["predicted_target_status", "predicted_target_status_h", "target_time_error_mean", "predicted_final_target_gap_mean"]
        assert summary["target_time_error_mean"].to_dict() == cases["error_time_to_target"].to_dict()
        return {name: tuple(cases.loc[name, columns]) for name in names}

    together, alone = drying(("1 h", "4 h")), drying(("1 h",)) | drying(("4 h",))
    assert {name: values[:-1] for name, values in together.items()} == {name: values[:-1] for name, values in alone.items()}
    assert {name: values[0] for name, values in together.items()} == {"1 h": 30.5, "4 h": 39.0}
    assert {name: values[-2] for name, values in together.items()} == {"1 h": -6.0, "4 h": 2.5}
    assert {name: values[-1] for name, values in together.items()} == {"1 h": -_TARGET_LIMIT, "4 h": 1.0 - _TARGET_LIMIT}


@pytest.mark.parametrize(
    ("lost_from", "gap", "time"),
    [pytest.param(math.inf, 1.0 - _TARGET_LIMIT, 3.0, id="after-the-reference"), pytest.param(2.5, None, None, id="on-the-reference")],
)
def test_the_final_gap_on_common_times_needs_the_state_there_and_no_target_evidence(lost_from: float, gap: float | None, time: float | None) -> None:
    """A prediction that turned non-finite has the gap of the last common hour, 3 h, where its wet bed is still finite, else none."""
    quarter = _drying(_record(0.25, error=1.0))
    quarter.target.update(predicted_available=False, predicted_final_gap=None, predicted_final_time=None)
    quarter.predicted_states[quarter.physical_times >= lost_from] = np.nan
    target = _joined({0.25: quarter, 1.0: _drying(_record(1.0, error=1.0))})[0.25].target
    assert (target["predicted_final_gap"], target["predicted_final_time"]) == (gap, time)


@pytest.mark.parametrize("steps", [(4.0,), (4.0, 1.0)], ids=["one-step", "across-steps"])
def test_a_case_shorter_than_one_step_is_counted_beside_the_state_errors_of_the_others(tmp_path: Path, steps: tuple[float, ...]) -> None:
    """
    Of a 3 h and an 8 h case at 4 h steps only the longer has state errors: they are its own, the views draw, and all count the other.

    Beside a 1 h run, which has states of both, the shorter case has no state error in either frame. Its moisture error and drying time
    stand in each: they come from the run's own course.
    """
    frames = {}
    for step in steps:
        long, short = _record(step, error=2.0, hours=8.0, case_id="long"), _record(step, error=5.0, hours=3.0 // step * step, case_id="short")
        long.target.update(predicted_final_time=8.0)
        frames[f"{step:g} h"] = production_frame((long, short), artifact_root=str(tmp_path / f"{step:g}"))
    evaluation = session.TransientEvaluationSession(frames)
    try:
        summary, cases = evaluation.dataset_dataframe(modes=("autonomous_full",)), evaluation.field_error_case_dataframe()
        assert summary["physical_rmse_T"].tolist() == [2.0] * 2 * len(steps)
        assert {tuple(row) for row in summary[["contributing_case_count", "unavailable_case_count", "moisture_cases"]].to_numpy()} == {(1, 1, 2)}
        assert set(cases.query("case_id == 'short'")["unavailable_reason"]) == {"case_ends_before_one_model_step"}
        assert evaluation.selection_errors("4 h")["physical_rmse_T"] == 2.0
        assert set(panel._transient_comparison_summary(evaluation)["Case count"]) == {1}
        figure = analysis.evaluation.plots.transient.plot_error_distributions(cases, styles=evaluation.series_styles())
        assert f"{len(steps)} case" in _title_and_note(figure)[1]
        assert panel._coverage_time({"4 h": evaluation.full_autonomous_records("4 h")}) == 8.0
    finally:
        evaluation.close()
        plt.close("all")


def test_a_material_whose_cases_all_end_before_one_step_leaves_the_run_ranked_by_the_others(tmp_path: Path) -> None:
    """The one lentil case has state errors at 4 h steps, the one chickpea case none: the run ranks by the first and counts one material."""
    long = _record(4.0, error=2.0, hours=8.0)
    short = _record(4.0, error=5.0, hours=0.0, case_id="short", material_family="chickpea")
    evaluation = session.TransientEvaluationSession({"4 h": production_frame((long, short), artifact_root=str(tmp_path))})
    try:
        assert evaluation.selection_errors("4 h")["physical_rmse_T"] == 2.0
        assert panel._transient_comparison_summary(evaluation)[["Material count", "Case count"]].to_numpy().tolist() == [[1, 1]]
    finally:
        evaluation.close()


def test_frames_without_a_common_field_time_keep_their_drying_outcomes_while_field_errors_and_rankings_refuse(tmp_path: Path) -> None:
    """
    A 4 h case at steps of 2 h and 3 h (0, 2, 4 h and 0, 3 h) shares no time after its origin, yet both runs have their whole drying time.

    COMSOL dries at 3.5 h, the runs at 3 h and 5 h. The summary and case rows of all modes, a rolling origin over the case included, stand
    without field errors for that reason, while those of the full rollouts count and score the drying times and read no final gap. The
    ranking and every view of field errors refuse.
    """
    frames = {}
    for step, hours, own_time in ((2.0, 4.0, 3.0), (3.0, 3.0, 5.0)):
        record, rolling = (_record(step, error=1.0, hours=hours, mode=mode) for mode in ("autonomous_full", "rolling_origin"))
        record.target.update(predicted_time_to_target=own_time, reference_reached=True, reference_time_to_target=3.5, reference_final_gap=-0.05)
        frames[f"{step:g} h"] = production_frame((record, rolling), artifact_root=str(tmp_path / f"{step:g}"))
    evaluation = session.TransientEvaluationSession(frames)
    try:
        for table in (evaluation.dataset_dataframe(), evaluation.case_dataframe()):
            rows = table.query("scope == 'cumulative'")
            assert rows["mode"].tolist() == ["autonomous_full", "rolling_origin"] * 2
            assert rows["physical_rmse_T"].isna().all()
            assert set(rows["unavailable_reason"]) == {"no_common_time_after_origin"}
            assert set(zip(rows["contributing_case_count"], rows["unavailable_case_count"], strict=True)) == {(0, 1)}
            full = rows.query("mode == 'autonomous_full'")
            assert full["target_available_count"].tolist() == full["target_time_error_count"].tolist() == [1, 1]
            assert full["target_time_error_mean"].tolist() == [-0.5, 1.5]
            assert full["target_gap_count"].tolist() == [0, 0]
        for score in (evaluation.field_error_dataframe, lambda: evaluation.selection_errors("2 h")):
            with pytest.raises(ValueError, match=r"'2 h': 'case' at 0 h \(autonomous_full, full\).*; '3 h': 'case' at 0 h"):
                score()
    finally:
        evaluation.close()


def test_a_prediction_lost_after_the_reference_keeps_its_final_gap_and_the_censored_reference_its_count(tmp_path: Path) -> None:
    """The bed of COMSOL ends 0.2 above the limit, the predicted one 0.1 before it turns non-finite: a gap error of -0.1, and one censored side."""
    record = _record(1.0, error=1.0)
    record.target.update(predicted_available=False, predicted_reached=False, predicted_time_to_target=None, predicted_final_gap=0.1)
    evaluation = session.TransientEvaluationSession({"A": production_frame((record,), artifact_root=str(tmp_path / "A"))})
    try:
        for table in (evaluation.dataset_dataframe(modes=("autonomous_full",)), evaluation.case_dataframe(modes=("autonomous_full",))):
            row = table.query("scope == 'cumulative'").iloc[0]
            assert (row["target_gap_count"], row["target_final_gap_error_mean"]) == (1, pytest.approx(-0.1))
            assert (row["predicted_target_nonfinite_count"], row["reference_right_censored_count"], row["target_available_count"]) == (1, 1, 0)
    finally:
        evaluation.close()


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


@pytest.mark.parametrize(("hours", "label"), [(0.25, "Δt 15 min"), (1.0, "Δt 1 h"), (1.5, "Δt 1.5 h")])
def test_a_step_reads_as_delta_t_in_minutes_below_an_hour_else_in_hours(hours: float, label: str) -> None:
    """A quarter of an hour reads in minutes, an hour and one and a half hours in hours; an untrained step says so."""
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


def _one_run_at_steps(tmp_path: Path, steps: dict[str, float]) -> session.TransientEvaluationSession:
    """Open one run's frames at ``steps``, each with a full rollout and a rolling origin; the run records its training work."""
    frames = {}
    for name, step in steps.items():
        records = (_record(step, error=1.0), _record(step, error=1.0, origin=1.0, hours=2.0, horizon=2.0))
        data = production_frame(records, artifact_root=str(tmp_path / name))
        trained = {
            **(data.table.metadata.completed_run_summary or {}),
            "model_kind": "fno",
            "elapsed_seconds": 3600.0,
            "training_units": {"train_cases": 10},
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
        training_histories=dict,
        frame_runs={name: panel.FrameRun("FNO · seed 9", named=True) for name in evaluation.frame_names},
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
        ({"quarter": 0.25, "hourly": 1.0}, ["FNO · seed 9 · evaluated at Δt 15 min", "FNO · seed 9 · evaluated at Δt 1 h"]),
        ({"first": 1.0, "second": 1.0}, ["FNO · seed 9"]),
    ],
)
def test_the_run_views_show_a_run_once_per_step_where_the_frames_differ_in_it_else_once(
    tmp_path: Path, steps: dict[str, float], rows: list[str]
) -> None:
    """The configuration and work tables have a row and the break-even a panel per run and step, named by the run's label and Δt."""
    evaluation = _one_run_at_steps(tmp_path, steps)
    try:
        runs = panel._step_runs({name: panel.FrameRun("FNO · seed 9", named=True) for name in steps}, panel._evaluated_steps(evaluation))
        assert list(panel._transient_architecture_table(evaluation, runs).index) == rows
        assert list(panel._transient_work_table(evaluation, runs).index) == rows
        figure, details = cast("tuple[Figure, str]", panel._transient_break_even(evaluation, runs))
        assert [line.split(": ")[0] for line in details.splitlines()] == rows
        plt.close(figure)
    finally:
        evaluation.close()


def test_one_run_at_several_steps_names_each_delta_t_once() -> None:
    """Catalog labels, comparison labels and the labels the panel shows of one run at two steps are distinct and each name their Δt once."""
    steps = (EvaluationStep(0.25, "trained_step"), EvaluationStep(0.5, "untrained_step"))
    facts = {"model_family": "fno", "model_label": "fno_m2x2_h4_l1", "rollout": "no rollout", "seed": 9, "config_label": None}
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
    for index, display in enumerate(displays):
        for text in (catalog[index], labels[index], shown[labels[index]].shown):
            assert text.count(display) == 1, text
            assert "Δt" not in text.replace(display, ""), text  # no second Δt beside it
