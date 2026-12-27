"""Protect transient Evaluation aggregation, presentation, and local reports.

Responsibilities:
  - Check pooled statistics, target records, lazy case access, panels, and local reports
  - Check that a session admits only frames recording one valid analysis producer, never validation beside a held-out role,
    also where only the eager records name it, nor an input of two roles
  - Check that an indexed table is admitted only with its own index's rows, root and provenance, and that a closed session
    refuses its computations
  - Check that the comparison ranking and the B/A pipeline error reduce cases exactly as checkpoint selection does, and that
    the scoreboard shows φ errors in percentage points
  - Check that pipeline condition D shows its own case counts and its drying-time error beside B's, also where C pairs no case, and
    that the status line names C and D separately
  - Check that frames of one role evaluated at different steps score role by role on the times they share within the time
    tolerance, cumulative and endpoint errors alike, keeping no state array; that a record without
    a shared time after its origin, a full rollout or a late rolling origin, or without its counterpart in another frame, is
    unavailable in its case and summary rows with its reason and refuses the views of field errors, a full rollout the rankings
    and the views of single cases too, while origins and horizons not every step evaluates stay out, unavailable entries included;
    that the summaries, the case rows and the drying table keep the drying time and the measures of each run's own steps, also
    without a shared later time, and read the final gap on the shared times; and that their pipeline evidence shows C unavailable
    and B/A on the shared times, never the native-step values
  - Check that water densities show as wet-basis percent, negative water with its sign but off every colour limit and never
    called non-finite where it has no wet-basis value, errors in percentage points, bulk means of wholly finite states only
    and unchanged normalized errors
  - Check the time windows of the mean and error over time: the windows, the last 24 h before each case's end, the
    difference and case-count rows, the target lines and the 10th-90th percentile whiskers
  - Check the drying-phase views: every reached case at its nearest stored state (the origin included) at every phase point
    of the error over time, the relative norms, the maps and the parity, with equal material weight; censored cases counted
    and named with the effective time; target lines of the pooled cases only; the phase default of the pooled time views over
    several cases, hours for one case per curve, a picked clock kept; and the refusal of a case without a time after its origin
  - Check that a GIF export and the viewer's fixed norms follow the viewer's lock and fixed-over-time choice
  - Check the chosen time (the coverage default, a choice kept per session across views and cases, a cleared or emptied
    selection without a time) and the run labels of titles: only explicit labels, of every run a figure compares, after a case
    title's time; a compared run without drawable evidence stays named and the figure's note names its gap
  - Check series styles resolved once per comparison and looked up by record identity and summary provenance, one shade
    per run in every view also where only some runs have evidence, the matched-compute markers in their runs' colours, and the
    duration-ratio points with their percentile error bars
  - Check the value axis of the global error views: when a panel turns log, where «Linear» ends it, the marks beyond that end
    with the caption counting them, and the comparison subtitle under every figure title of a panel
  - Check that the horizon and endpoint views name every horizon, series and pair without evidence instead of dropping it

Design principles:
  - Unequal support, unavailable metrics, and material summaries retain distinct meanings
  - The producer check reads recorded provenance only, never the running analysis code

This module does NOT:
  - Generate model predictions or refit saved scales
"""

from __future__ import annotations

import gc
import json
import math
import re
import weakref
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass, replace
from html import unescape
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, to_hex
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.quiver import Quiver
from matplotlib.text import Annotation, Text
from support.transient_evaluation import GRID_SHAPE, production_frame, scaling_state, sequence_frame
from support.transient_evaluation import sequence_record as support_sequence_record

from src import analysis, domain, learning
from src.analysis.evaluation import evaluation_datasets as dataset_cuts
from src.analysis.evaluation import evaluation_panel
from src.analysis.evaluation import evaluation_transient_session as session
from src.analysis.evaluation import evaluation_workspace as workspace
from src.analysis.evaluation.evaluation_tables import (
    MatchedPerformanceMetadata,
    MatchedPerformanceTable,
    TransientEvaluationInput,
    TransientEvaluationMetadata,
    TransientTable,
)
from src.analysis.presentation import analysis_error_diagnostics as error_diagnostics
from src.analysis.presentation.analysis_presentation_tables import snapshot_document

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from matplotlib.typing import ColorType

_RHO_CHANNEL = analysis.evaluation.transient_artifact.STATIC_ORDER.index("rho_bu_dry")


def sequence_record(*args: Any, dataset_role: str = "id", **kwargs: Any) -> SimpleNamespace:
    """
    Return the shared synthetic record with the entity identity of a produced one: its Dataset role and selected checkpoint.

    The checkpoint is the one ``production_frame`` names as the run's, so a record view and a summary view share the run.
    """
    record = support_sequence_record(*args, **kwargs)
    record.identity.update(dataset_role=dataset_role, checkpoint_identity={"best_checkpoint_sha256": "d" * 64})
    return record


# The step in hours that every record of ``sequence_record`` was evaluated at.
_RECORD_STEP_H = float(sequence_record("autonomous_full", "full").identity["evaluation_step"]["time_step_h"])
# The comparison styles of the one FNO run that every record of ``sequence_record`` belongs to, in every role and material.
_STYLES = analysis.evaluation.plots.series.comparison_styles(
    ("fno", role, material, "d" * 64, _RECORD_STEP_H)
    for role in ("id", "parameter_ood", "material_ood")
    for material in ("lentil", "chickpea", "kidney_bean")
)


def _comparison_of(*records: SimpleNamespace) -> Any:
    """Return the comparison styles of the runs, roles and materials of ``records``, as a session resolves its frames'."""
    return analysis.evaluation.plots.series.comparison_styles(
        (
            record.identity["model_kind"],
            record.identity["dataset_role"],
            record.identity["material_family"],
            record.identity["checkpoint_identity"]["best_checkpoint_sha256"],
            record.identity["evaluation_step"]["time_step_h"],
        )
        for record in records
    )


def _table_styles(rows: pd.DataFrame) -> Any:
    """Return the comparison styles of every run, role and material of hand-made summary rows, as a session resolves its frames'."""
    return analysis.evaluation.plots.series.comparison_styles(
        rows[["model_kind", "dataset_role", "material_family", "checkpoint_sha256", "time_step_h"]].itertuples(index=False, name=None)
    )


def _row_steps(rows: pd.DataFrame) -> dict[str, float]:
    """Return every frame of hand-made summary rows at the evaluated step of the shared synthetic records they stand for."""
    return dict.fromkeys(rows["frame"].astype(str), _RECORD_STEP_H)


def _evaluated_steps(evaluation: session.TransientEvaluationSession) -> dict[str, float]:
    """Return the evaluated step in hours of every frame of a session, as its records record it."""
    return {name: session._evaluated_step(evaluation._source(name)) for name in evaluation.frame_names}


def _edited(data: TransientEvaluationInput, **changes: Any) -> TransientEvaluationInput:
    """Return a fresh input whose record takes ``changes``; its rows and sequence source stay shared."""
    return TransientEvaluationInput(replace(data.table, metadata=replace(data.table.metadata, **changes)), data.source)


def _with_branch(data: TransientEvaluationInput, branch: str, **values: Any) -> TransientEvaluationInput:
    """Return a fresh input whose artifact provenance ``branch`` takes ``values``, as its producer would have recorded them."""
    provenance = data.table.metadata.artifact_provenance
    return _edited(data, artifact_provenance=snapshot_document({**provenance, branch: {**provenance.get(branch, {}), **values}}))


def _performance(rows: pd.DataFrame, lineage: Any) -> MatchedPerformanceTable:
    """Return matched-compute rows paired with the comparison labels of their lineage, as the workflow pairs them."""
    return MatchedPerformanceTable(rows, MatchedPerformanceMetadata(lineage.primary_comparison, lineage.separate_comparison))


def _with_summary(data: TransientEvaluationInput, **values: Any) -> TransientEvaluationInput:
    """Return a fresh input whose completed-run summary takes ``values``."""
    return _edited(data, completed_run_summary=snapshot_document({**(data.table.metadata.completed_run_summary or {}), **values}))


# The horizon view's ticks over fixed horizons and ``full``: every fixed horizon keeps its place, ``full`` after them.
_HORIZON_TICKS = [*(f"{horizon:g}" for horizon in analysis.evaluation.transient_artifact.FIXED_HORIZONS_H), "full"]


def _wet_basis_percent(water: np.ndarray, rho_bu_dry: np.ndarray) -> np.ndarray:
    """Return the domain wet-basis moisture of physical water in percent."""
    water = np.asarray(water, dtype=np.float64)
    return 100.0 * domain.moisture.wet_basis_moisture(water, np.broadcast_to(np.asarray(rho_bu_dry, dtype=np.float64), water.shape).copy())


def _children(widget: widgets.Widget) -> tuple[widgets.Widget, ...]:
    """Return the children of a box found while walking a generic widget tree."""
    return cast("widgets.Box", widget).children


def test_transient_display_fields_are_the_states_and_the_derived_grain_moisture() -> None:
    """Offer the stored states and the derived grain moisture; an artifact whose objective covers other fields is refused."""
    states = analysis.evaluation.transient_artifact.STATE_ORDER
    display_fields = analysis.evaluation.presentation.transient_display_fields

    def table(fields: tuple[str, ...]) -> TransientTable:
        provenance = snapshot_document({"evaluation": {"objective": {"fields": list(fields)}}})
        return TransientTable(pd.DataFrame(), TransientEvaluationMetadata(provenance, (), snapshot_document({})))

    fields = display_fields((table(states),))
    assert [(field.key, field.unit, field.stored) for field in fields] == [
        ("T", "K", True),
        ("phi", "1", True),
        ("w_surf", "kg/m^3", True),
        ("w_int", "kg/m^3", True),
        ("w_gr", "kg/m^3", False),
    ]
    with pytest.raises(analysis.evaluation.dataframe.ComparisonCompatibilityError, match="objective covers"):
        display_fields((table(states), table((*states, "future_state"))))


def test_indexed_session_reduces_the_persisted_statistics_without_loading_payloads(tmp_path: Path) -> None:
    """Weigh the short and the long case equally in the objective and the grain-water error, and stay payload-free."""
    records = tuple(
        sequence_record("autonomous_full", "full", case_id=case_id, offset=offset, length=length)
        for case_id, offset, length in (("short", 1.0, 2), ("long", 3.0, 3))
    )
    for states in (records[1].reference_states, records[1].predicted_states):
        states[:, 0] -= 10.0  # the same error, below 0 K at both predicted times
    summaries = tuple(
        analysis.evaluation.transient_artifact.TransientSequenceRecordSummary(
            record_id=f"record-{index}",
            mode="autonomous_full",
            case_id=record.case_id,
            dataset_role="id",
            origin_index=0,
            requested_horizon="full",
            available_horizon=len(record.physical_times) - 1,
            trajectory_length=len(record.physical_times),
            time_step_h=1.0,
            step_mode="trained_step",
            last_regular_time_h=float(record.physical_times[-1]),
            origin_time=0.0,
            elapsed_physical_time=float(record.physical_times[-1]),
            payload_path=f"npz/{record.case_id}.npz",
            payload_sha256=str(index) * 64,
            chain_id=f"chain-{index}",
            metric_statistics=session._state_statistics(record, record.predicted_states, record.reference_states),
            prediction_validity={},
            identity=record.identity,
            target=record.target,
            timing={},
            exclusion={},
        )
        for index, record in enumerate(records, start=1)
    )
    table = production_frame(records, artifact_root=str(tmp_path)).table
    index = analysis.evaluation.transient_artifact.TransientSequenceArtifactIndex(
        root=tmp_path,
        dataset_name="transient_dataset",
        dataset_role="id",
        summaries=summaries,
        unavailable_horizons=(),
        frame=table.rows,
        provenance=table.metadata.artifact_provenance,
        identity_sha256="f" * 64,
        _rows={summary.record_id: {} for summary in summaries},
    )
    evaluation = session.TransientEvaluationSession({"id": TransientEvaluationInput(table, index)})

    cases = evaluation.case_dataframe(modes=("autonomous_full",))
    cumulative = evaluation.dataset_dataframe(modes=("autonomous_full",)).query("scope == 'cumulative'").iloc[0]
    assert set(cases["case_id"]) == {"short", "long"}
    assert set(cases["scope"]) == {"cumulative", "endpoint"}
    # One predicted step of the short case and two of the long one: the cases weigh equally, whatever their length.
    assert cumulative["normalized_drying_group_macro_rmse"] == pytest.approx(math.sqrt((0.5**2 + 1.5**2) / 2))
    assert cumulative["physical_w_gr_rmse"] == pytest.approx(math.sqrt((1.0**2 + 3.0**2) / 2))
    assert cumulative["temperature_range_violations"] == 2 * math.prod(GRID_SHAPE)
    assert tuple(summary.case_id for summary in evaluation.full_autonomous_summaries()) == ("short", "long")
    assert index.cache_size == 0
    evaluation.close()


def test_grain_water_and_bulk_moisture_weigh_cases_equally_like_every_field_metric() -> None:
    """
    Grain-water and bulk-moisture errors weigh each case equally, whatever its rollout length; RMSE takes its root last.

    Lentil case a has two predicted states with offset 2, case b five with offset 4: grain-water MSE 4 and 16 give
    sqrt(10), not the length-pooled sqrt(88 / 7); bulk dry-basis errors 0.02 and 0.04 likewise give sqrt(0.001).
    """
    records = (
        sequence_record("autonomous_full", "full", case_id="a", offset=2.0),
        sequence_record("autonomous_full", "full", case_id="b", offset=4.0, length=6),
    )
    evaluation = session.TransientEvaluationSession({"id": sequence_frame(records)})
    row = evaluation.dataset_dataframe(modes=("autonomous_full",)).query("scope == 'cumulative'").iloc[0]
    assert row["physical_w_gr_rmse"] == pytest.approx(math.sqrt(10.0))
    assert row["physical_w_gr_mae"] == pytest.approx(3.0)
    assert row["bulk_dry_basis_rmse"] == pytest.approx(math.sqrt(0.001))
    assert row["bulk_dry_basis_mae"] == pytest.approx(0.03)
    assert row["predicted_bulk_dry_basis_mean"] == pytest.approx(0.03)
    assert row["bulk_moisture_valid_count"] == 7


def test_session_tables_keep_a_state_of_negative_water_in_the_bulk_moisture_and_count_it() -> None:
    """One negative cell leaves the bulk value available; the tables count its state and the record whose target evidence it marks."""
    record = sequence_record("autonomous_full", "full", offset=2.0)
    record.predicted_states[1, 2:4, 0, 0] = -1.0
    record.target["predicted_negative_water"] = True
    evaluation = session.TransientEvaluationSession({"id": sequence_frame((record,))})
    for table in (evaluation.dataset_dataframe(modes=("autonomous_full",)), evaluation.case_dataframe(modes=("autonomous_full",))):
        row = table.query("scope == 'cumulative'").iloc[0]
        assert (row["bulk_moisture_valid_count"], row["bulk_moisture_unavailable_count"], row["bulk_moisture_negative_water_count"]) == (2, 0, 1)
        assert row["predicted_target_negative_water_count"] == 1
        assert 0.0 < row["bulk_dry_basis_mae"] < 0.02


def test_session_uses_saved_scale_excludes_origin_and_retains_default_modes() -> None:
    """Use persisted scaling, omit origins, and retain all three required modes."""
    values = (sequence_record("teacher_forced_one_step", 1), sequence_record("autonomous_full", "full"), sequence_record("rolling_origin", 2))
    evaluation = session.TransientEvaluationSession({"id": sequence_frame(values)})
    summaries = evaluation.summaries()
    teacher_cumulative = next(item for item in summaries if item.mode == "teacher_forced_one_step" and item.scope == "cumulative")
    teacher_metrics = teacher_cumulative.metrics
    assert teacher_metrics is not None
    assert teacher_cumulative.field_metrics is not None
    assert teacher_cumulative.field_metrics["normalized_drying_group_macro_rmse"] == pytest.approx(1.0)
    assert teacher_metrics.physical_w_gr_rmse == pytest.approx(2.0)
    assert teacher_metrics.bulk_dry_basis_rmse == pytest.approx(0.02)
    assert teacher_metrics.bulk_wet_basis_rmse == pytest.approx(2.0 / 102.0)
    assert teacher_metrics.bulk_moisture_valid_count == 1
    assert teacher_cumulative.contributing_record_count == 1
    assert set(evaluation.case_dataframe()["mode"]) == {"teacher_forced_one_step", "autonomous_full", "rolling_origin"}


@pytest.mark.parametrize(
    ("producer", "message"),
    [
        ({"analysis_sha256": "0" * 64}, "different analysis implementations"),
        (None, r"'B' cannot be compared.*analysis_sha256"),  # the frame, then the cause: its producer key fails validation
    ],
    ids=["different", "missing"],
)
def test_session_requires_one_recorded_analysis_producer(producer: dict[str, str] | None, message: str) -> None:
    """Every session view compares its frames, so all of them must record the same valid analysis producer."""
    records = (sequence_record("autonomous_full", "full"),)
    peer = sequence_frame(records)
    session.TransientEvaluationSession({"A": sequence_frame(records), "B": peer})

    provenance = {key: value for key, value in peer.table.metadata.artifact_provenance.items() if key != "producer"}
    edited = _edited(peer, artifact_provenance=snapshot_document(provenance if producer is None else {**provenance, "producer": producer}))
    with pytest.raises(ValueError, match=message):
        session.TransientEvaluationSession({"A": sequence_frame(records), "B": edited})


def test_a_session_refuses_separately_loaded_validation_beside_a_held_out_role(tmp_path: Path) -> None:
    """One session feeds every panel, so it never holds validation and held-out frames together; validation frames of two runs compare."""
    records = {role: (sequence_record("autonomous_full", "full", dataset_role=role),) for role in ("validation", "id", "material_ood")}
    frames = {role: production_frame(held, artifact_root=str(tmp_path / role), dataset_role=role) for role, held in records.items()}
    for held_out in ("id", "material_ood"):
        with pytest.raises(ValueError, match=rf"[Vv]alidation cases are never .* beside held-out cases.*{held_out}"):
            session.TransientEvaluationSession({name: frames[name] for name in ("validation", held_out)})
    session.TransientEvaluationSession({"A Validation": frames["validation"], "B Validation": frames["validation"]})


def test_a_session_reads_the_role_of_eager_records_and_holds_each_input_to_one(tmp_path: Path) -> None:
    """Records whose table names no Dataset still keep validation apart from ID; an input whose records or table name two roles is refused."""
    validation = sequence_record("autonomous_full", "full", case_id="validation", dataset_role="validation")
    held_out = support_sequence_record("autonomous_full", "full", case_id="id")
    held_out.dataset_role = "id"  # named by the record itself, the role of ``validation`` by its identity
    with pytest.raises(ValueError, match=r"never read beside held-out cases.*'id'"):
        session.TransientEvaluationSession({"Validation": sequence_frame((validation,)), "ID": sequence_frame((held_out,))})
    for mixed in (sequence_frame((validation, held_out)), production_frame((validation,), artifact_root=str(tmp_path), dataset_role="id")):
        with pytest.raises(ValueError, match="one Dataset role"):
            session.TransientEvaluationSession({"Mixed": mixed})


def test_target_records_select_one_full_autonomous_outcome_per_case() -> None:
    """Avoid multiplying target outcomes across rollout modes, origins, and horizons."""
    records = (
        sequence_record("teacher_forced_one_step", 1, case_id="a"),
        sequence_record("autonomous_full", "full", case_id="a"),
        sequence_record("rolling_origin", 2, case_id="a"),
        sequence_record("autonomous_full", "full", case_id="b"),
        sequence_record("rolling_origin", 4, case_id="b"),
    )
    evaluation = session.TransientEvaluationSession({"id": sequence_frame(records)})
    selected = evaluation.full_autonomous_records()
    assert tuple(record.case_id for record in selected) == ("a", "b")
    assert all(record.mode == "autonomous_full" and record.requested_horizon == "full" for record in selected)


def test_session_keeps_material_summaries_and_unavailability_separate() -> None:
    """Group sufficient statistics by identity-owned material without parsing case IDs."""
    materials = {"case_1": "chickpea", "case_2": "lentil"}
    records = tuple(sequence_record("rolling_origin", 4, case_id=case_id, material_family=material) for case_id, material in materials.items())
    short = tuple({"case_id": case_id, "requested_horizon": 4, "reason": "short"} for case_id in materials)
    evaluation = session.TransientEvaluationSession({"id": _edited(sequence_frame(records), unavailable_horizons=short)})

    cumulative = [item for item in evaluation.summaries(modes=("rolling_origin",)) if item.scope == "cumulative"]
    counts = {item.material_family: (item.contributing_case_count, item.unavailable_case_count) for item in cumulative}
    assert counts == {"chickpea": (1, 1), "lentil": (1, 1)}
    for table in (evaluation.dataset_dataframe(modes=("rolling_origin",)), evaluation.case_dataframe(modes=("rolling_origin",))):
        assert set(table["material_family"]) == {"chickpea", "lentil"}
    assert evaluation.material_families("id") == ("chickpea", "lentil")
    assert evaluation.case_ids("id", material_family="chickpea") == ("case_1",)


def test_session_aggregates_cases_scopes_unavailability_and_target_evidence() -> None:
    """Aggregate sufficient statistics while preserving scope and censoring evidence."""
    records = (sequence_record("rolling_origin", 4, case_id="a", offset=2.0), sequence_record("rolling_origin", 4, case_id="b", offset=4.0))
    frame = _edited(sequence_frame(records), unavailable_horizons=({"case_id": "a", "requested_horizon": 4, "reason": "short"},))
    evaluation = session.TransientEvaluationSession({"id": frame})
    summaries = evaluation.summaries(modes=("rolling_origin",))
    cumulative = next(item for item in summaries if item.scope == "cumulative")
    endpoint = next(item for item in summaries if item.scope == "endpoint")
    assert cumulative.field_metrics is not None
    assert endpoint.field_metrics is not None
    objective = "normalized_drying_group_macro_rmse"
    assert cumulative.field_metrics[objective] == pytest.approx(np.sqrt((1.0**2 + 2.0**2) / 2.0))
    assert endpoint.field_metrics[objective] == pytest.approx(cumulative.field_metrics[objective])
    assert (cumulative.contributing_case_count, cumulative.unavailable_case_count) == (2, 1)
    assert (cumulative.target.available_count, cumulative.target.reference_right_censored_count) == (0, 0)
    assert cumulative.target_time_error_count == 0
    assert cumulative.target_gap_count == 0
    assert cumulative.predicted_final_target_gap_mean == pytest.approx(-0.1)
    assert cumulative.reference_final_target_gap_mean is None
    assert cumulative.target_final_gap_error_mean is None
    assert cumulative.target_final_gap_error_mae is None


def test_session_reports_support_counts_instead_of_metrics_over_a_nonfinite_prediction() -> None:
    """A non-finite case makes the group's error metrics unavailable in rows; its finite peer is not reduced alone."""
    records = (sequence_record("rolling_origin", 2, case_id="a", offset=np.nan), sequence_record("rolling_origin", 2, case_id="b"))
    evaluation = session.TransientEvaluationSession({"id": sequence_frame(records)})
    cumulative = next(item for item in evaluation.summaries(modes=("rolling_origin",)) if item.scope == "cumulative")
    assert cumulative.metrics is None
    per_case = 2 * 4 * GRID_SHAPE[0] * GRID_SHAPE[1]
    assert (cumulative.metric_support["finite_value_count"], cumulative.metric_support["required_value_count"]) == (per_case, 2 * per_case)

    row = evaluation.dataset_dataframe(modes=("rolling_origin",)).query("scope == 'cumulative'").iloc[0]
    assert (row["nonfinite_value_count"], pd.isna(row["normalized_drying_group_macro_rmse"])) == (per_case, True)


def test_relative_norms_below_the_reference_floor_stay_unavailable_and_counted_per_time_and_in_the_overview(tmp_path: Path) -> None:
    """
    A case whose reference lies below the floor is unavailable, never zero, at every time and in the overview rows.

    Lentil case a keeps a reference of 300 in every field, so its relative L2 is 3 / 300; chickpea case b has a zero
    reference, so its material has no supported case and the two-material value is unavailable at each time. That gap counts
    no non-finite prediction.
    """
    supported = sequence_record("autonomous_full", "full", case_id="a", offset=303.0, material_family="lentil")
    supported.reference_states = supported.reference_states + 300.0
    unsupported = sequence_record("autonomous_full", "full", case_id="b", offset=1.0, material_family="chickpea")
    evaluation = session.TransientEvaluationSession({"id": production_frame((supported, unsupported), artifact_root=str(tmp_path / "artifact"))})

    curves = evaluation.relative_norm_curve("id")
    curve = curves.rows.query("metric_id == 'physical_relative_l2_T'")
    assert list(curve["physical_time"]) == [1.0, 2.0]
    assert (list(curve["cases"]), list(curve["supported_cases"])) == ([2, 2], [1, 1])
    assert curve["value"].isna().all()
    assert (curves.rows["nonfinite_cases"] == 0).all()
    rows = evaluation.dataset_dataframe(modes=("autonomous_full",)).query("scope == 'cumulative'").set_index("material_family")
    assert rows.loc["lentil", "physical_relative_l2_T"] == pytest.approx(0.01)
    assert pd.isna(rows.loc["chickpea", "physical_relative_l2_T"])
    counts = rows["physical_relative_l2_T_unavailable_cases"]
    assert (counts["lentil"], counts["chickpea"]) == (0, 1)


def test_relative_norm_curve_voids_only_the_field_and_time_a_case_predicts_non_finite(tmp_path: Path) -> None:
    """
    A non-finite predicted field voids that field's value at that time, counted; earlier times and the other fields still count.

    Lentil cases a and b keep a reference of 300 with an offset of 3, so each relative L2 is 0.01; b predicts T non-finite at
    time 2 only, so T at time 2 is unavailable in L2 and H1 with one non-finite case, while phi there keeps both cases. The
    view marks that time with an x in both norm panels of T, and nowhere else.
    """
    finite = sequence_record("autonomous_full", "full", case_id="a", offset=303.0)
    diverging = sequence_record("autonomous_full", "full", case_id="b", offset=303.0)
    for record in (finite, diverging):
        record.reference_states = record.reference_states + 300.0
    diverging.predicted_states[2, 0] = np.nan
    evaluation = session.TransientEvaluationSession({"id": production_frame((finite, diverging), artifact_root=str(tmp_path / "artifact"))})

    curve = evaluation.relative_norm_curve("id")
    temperature, humidity = (curve.rows.query(f"metric_id == 'physical_relative_l2_{field}'") for field in ("T", "phi"))
    assert (list(temperature["cases"]), list(temperature["supported_cases"]), list(temperature["nonfinite_cases"])) == ([2, 2], [2, 1], [0, 1])
    np.testing.assert_allclose(temperature["value"], [0.01, np.nan])
    np.testing.assert_allclose(curve.rows.query("metric_id == 'physical_relative_h1_T'")["value"], [0.01, np.nan])
    assert (list(humidity["supported_cases"]), list(humidity["nonfinite_cases"])) == ([2, 2], [0, 0])
    np.testing.assert_allclose(humidity["value"], [0.01, 0.01])
    figure = analysis.evaluation.plots.transient.plot_relative_norms_over_time({"id": curve}, styles=evaluation.series_styles())
    fields = len(analysis.evaluation.transient_artifact.STATE_ORDER)
    marked = {index: [np.asarray(line.get_xdata(), dtype=float).tolist() for line in _crosses(axis)] for index, axis in enumerate(figure.axes)}
    assert {index: marks for index, marks in marked.items() if marks} == {0: [[2.0]], 2 * fields: [[2.0]]}  # T leads the L2 and the H1 row
    plt.close(figure)


def test_relative_norm_curves_of_one_dataset_choice_hold_its_cases_and_their_members() -> None:
    """``case_ids`` restricts a curve to one material's cases; its members name that material for the style lookup."""
    lentil = sequence_record("autonomous_full", "full", case_id="a", offset=303.0, material_family="lentil")
    chickpea = sequence_record("autonomous_full", "full", case_id="b", offset=306.0, material_family="chickpea")
    for record in (lentil, chickpea):
        record.reference_states = record.reference_states + 300.0
    evaluation = session.TransientEvaluationSession({"id": sequence_frame((lentil, chickpea))})

    pooled, alone = evaluation.relative_norm_curve("id"), evaluation.relative_norm_curve("id", case_ids=("b",))
    assert set(alone.rows["cases"]) == {1}
    assert [member[2] for member in alone.metadata.members] == ["chickpea"]
    assert [member[2] for member in pooled.metadata.members] == ["chickpea", "lentil"]
    np.testing.assert_allclose(alone.rows.query("metric_id == 'physical_relative_l2_T'")["value"], [0.02, 0.02])


def test_relative_norm_curve_of_an_indexed_artifact_reads_the_full_records_not_the_array_free_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A loaded artifact serves compact summaries; the time view opens each case's record once and reduces its states."""
    loads: list[str] = []
    evaluation = _indexed_session(tmp_path, monkeypatch, loads, compact_summaries=True)

    curve = evaluation.relative_norm_curve("id")

    assert sorted(loads) == ["record-0", "record-1"]
    assert list(curve.rows.query("metric_id == 'physical_relative_l2_T'")["physical_time"]) == [1.0, 2.0]
    assert set(curve.rows["cases"]) == {2}
    evaluation.close()


def test_a_material_without_any_record_at_a_reached_horizon_shows_that_row_with_every_case_missing() -> None:
    """Every material gets a row at each rolling horizon another material reaches; its metrics are unavailable, never zero, and the table says why."""
    reached = sequence_record("rolling_origin", 4, case_id="lentil_long", offset=2.0, material_family="lentil")
    short = sequence_record("rolling_origin", 2, case_id="chickpea_short", offset=2.0, material_family="chickpea")
    frame = _edited(
        sequence_frame((reached, short)), unavailable_horizons=({"case_id": "chickpea_short", "requested_horizon": 4, "reason": "short"},)
    )
    evaluation = session.TransientEvaluationSession({"id": frame})

    rows = evaluation.dataset_dataframe(modes=("rolling_origin",)).query("requested_horizon == 4 and scope == 'cumulative'")
    row = rows.set_index("material_family").loc["chickpea"]

    assert set(rows["material_family"]) == {"lentil", "chickpea"}
    assert (row["contributing_case_count"], row["unavailable_case_count"], row["contributing_record_count"]) == (0, 1, 0)
    values = row.to_dict()
    assert math.isnan(values["normalized_drying_group_macro_rmse"])
    assert math.isnan(values["physical_w_gr_rmse"])
    short_rows = evaluation.dataset_dataframe(modes=("rolling_origin",)).query("requested_horizon == 2 and scope == 'cumulative'")
    assert short_rows.set_index("material_family")["contributing_case_count"].to_dict() == {"chickpea": 1, "lentil": 0}
    assert set(evaluation.case_dataframe(modes=("rolling_origin",)).query("requested_horizon == 4")["material_family"]) == {"lentil"}
    table = analysis.evaluation.panel._transient_summary_table(evaluation)
    assert set(table.loc[table["contributing_record_count"] == 0, "availability"]) == {
        "unavailable (no cases at this horizon; 1 missing)",
        "unavailable (no cases at this horizon)",
    }
    assert set(table.loc[table["contributing_record_count"] > 0, "availability"]) == {""}  # a row with values names no gap


def test_a_requested_horizon_no_case_reaches_still_yields_zero_case_rows_with_the_full_missing_count() -> None:
    """The horizons of the unavailable entries count as rolling horizons, so their missing cases reach tables and exports."""
    records = (
        sequence_record("rolling_origin", 2, case_id="lentil_a", material_family="lentil"),
        sequence_record("rolling_origin", 2, case_id="chickpea_b", material_family="chickpea"),
    )
    frame = _edited(
        sequence_frame(records),
        unavailable_horizons=tuple({"case_id": case_id, "requested_horizon": 4.0, "reason": "short"} for case_id in ("lentil_a", "chickpea_b")),
    )
    evaluation = session.TransientEvaluationSession({"id": frame})

    rows = evaluation.dataset_dataframe(modes=("rolling_origin",)).query("requested_horizon == 4 and scope == 'cumulative'")
    cells = analysis.evaluation.panel._transient_summary_table(evaluation).query("requested_horizon == 4 and scope == 'cumulative'")

    assert rows.set_index("material_family")[["contributing_case_count", "unavailable_case_count"]].to_dict("index") == {
        "lentil": {"contributing_case_count": 0, "unavailable_case_count": 1},
        "chickpea": {"contributing_case_count": 0, "unavailable_case_count": 1},
    }
    # The row says once why it has no values; its metric cells stay empty instead of repeating the reason.
    assert set(cells["availability"]) == {"unavailable (no cases at this horizon; 1 missing)"}
    assert cells["normalized_drying_group_macro_rmse"].isna().all()


def test_exact_stop_gap_is_not_paired_with_a_regular_prediction_endpoint() -> None:
    """Keep final-gap errors unavailable when canonical and predicted endpoints differ."""
    record = sequence_record("autonomous_full", "full")
    record.target.update(reference_reached=True, reference_time_to_target=2.5, reference_final_gap=-0.2, reference_final_time=2.5)
    evaluation = session.TransientEvaluationSession({"id": sequence_frame((record,))})
    cumulative = next(item for item in evaluation.summaries() if item.mode == "autonomous_full" and item.scope == "cumulative")
    assert cumulative.target_time_error_count == 1
    assert cumulative.target_gap_count == 0
    assert cumulative.predicted_final_target_gap_mean == pytest.approx(-0.1)
    assert cumulative.reference_final_target_gap_mean == pytest.approx(-0.2)
    assert cumulative.target_final_gap_error_mean is None


def _stage_history() -> analysis.evaluation.run_discovery.StageHistory:
    """Return a two-epoch A0 history validated at the end of each epoch."""
    return analysis.evaluation.run_discovery.StageHistory(
        run_name="a0",
        stage="A0",
        model_family="fno",
        pipeline="a0",
        start_epoch=0,
        objective_id="rmse",
        objective_direction="minimize",
        selected_point=2,
        epochs=({"epoch": 1.0, "global_step": 10.0, "train/loss_total": 1.0}, {"epoch": 2.0, "global_step": 20.0, "train/loss_total": 0.5}),
        validations=(
            {"epoch": 1.0, "global_step": 10.0, "validation/point": 1.0, "validation/eligible": 1.0, "id/rmse": 0.4},
            {"epoch": 2.0, "global_step": 20.0, "validation/point": 2.0, "validation/eligible": 1.0, "id/rmse": 0.2},
        ),
    )


def _stage_histories() -> dict[str, Any]:
    """Return the histories of one loaded A0 stage."""
    return {"A0": _stage_history()}


def test_the_runtime_and_matched_stage_sections_offer_break_even_and_lazy_training_curves(tmp_path: Path) -> None:
    """The runtime section costs the run against COMSOL, training curves load their histories only when opened, and tables are styled."""
    frame = production_frame((sequence_record("autonomous_full", "full"),), artifact_root=str(tmp_path / "artifact"))
    frame = _with_summary(frame, model_kind="fno", elapsed_seconds=7200.0, training_units={"train_cases": 4}, terminal_controller={"arm": "A0"})
    evaluation = session.TransientEvaluationSession({"id": frame})
    loads: list[str] = []

    def histories() -> dict[str, Any]:
        loads.append("read")
        return {"A0": _stage_history()}

    registry = evaluation_panel._build_transient_sections(
        session=evaluation,
        comparison=False,
        selection_state=None,
        training_histories=histories,
    )
    entries = {section: {title: factory for title, factory, _stem in section_entries} for section, (section_entries, _name) in registry.items()}

    assert "Break-even" in entries["runtime"]
    assert "Training curves" in entries["matched_stages"]
    assert loads == []
    try:
        curves = entries["matched_stages"]["Training curves"]()
        assert loads == ["read"]
        assert len([axis for axis in curves.axes if axis.lines]) == 2
        assert len([axis for axis in entries["runtime"]["Break-even"]()[0].axes if axis.lines]) == 1
        assert isinstance(entries["overview"]["Summary table"](), widgets.VBox)
    finally:
        plt.close("all")
        evaluation.close()


def test_matched_compute_markers_take_each_runs_session_colour_only_with_several_runs(tmp_path: Path) -> None:
    """With three runs each arm's marker takes its run's session colour over the material line; A0 alone keeps its material markers."""
    comparison = analysis.evaluation.transient_comparison
    evaluation = _staged_session(tmp_path, (("e" * 64, 3600.0), ("f" * 64, 3600.0)))  # frames «A0 0», «A0 1» and «B»: three runs
    arms = {
        name: comparison.TrainingArmEvidence(name, "p", "a", "d", "s", "i", "c", "b", "rollout", spent, spent, 0.0)
        for name, spent in (("A0", 0.0), ("A1", 8.0), ("B", 8.0))
    }
    lineage = comparison.LineageComparison(a0=arms["A0"], a1=arms["A1"], b=arms["B"], primary_comparison="B_vs_A1", separate_comparison="B_vs_A0")
    rows = pd.DataFrame(
        {
            "frame": ["A0 0", "A0 1", "B"],
            "comparison_arm": ["A0", "A1", "B"],
            "optimizer_device_compute": [0.0, 8.0, 8.0],
            "training_compute": [0.0, 8.0, 8.0],
            "normalized_drying_group_macro_rmse": [0.3, 0.2, 0.1],
            "material_family": "lentil",
            "compute_clock": "supervised_transitions",
            "checkpoint_role": "best",
            "mode": "autonomous_full",
            "requested_horizon": "full",
            "scope": "cumulative",
        }
    )
    registry = evaluation_panel._build_transient_sections(
        session=evaluation,
        comparison=True,
        selection_state=None,
        training_histories=dict,
        training_performance=lambda: _performance(rows, lineage),
        training_lineage=lineage,
    )
    matched = {title: factory for title, factory, _stem in registry["matched_stages"][0]}["Shared-A0 performance vs committed budget"]
    styles = evaluation.series_styles()
    unavailable = {arm.lower(): comparison.UnavailableArm(arm, "no_eligible_checkpoint", 1.0, 0, "r" * 64, "h" * 64) for arm in ("A1", "B")}
    try:
        markers = [to_hex(colour) for collection in matched().axes[0].collections for colour in collection.get_facecolors()]
        assert markers == [to_hex(styles[frame].color) for frame in ("A0 0", "A0 1", "B")]
        assert len(set(markers)) == len(markers)
        transient = analysis.evaluation.plots.transient
        alone = transient.plot_training_performance_vs_compute(
            _performance(rows.iloc[:1], lineage), lineage=replace(lineage, **unavailable), styles=styles
        )
        lentil = analysis.presentation.visual_semantics.material_color("lentil")
        # one run: its point keeps the material colour, and the note carries the arms without a result
        faces = [to_hex(cast("ColorType", colour)) for collection in alone.axes[0].collections for colour in collection.get_facecolor()]
        assert faces == [to_hex(lentil)]
        assert "A1: No eligible checkpoint at 100 % of its budget, 0 eligible points, no result" in _figure_note(alone)
    finally:
        plt.close("all")
        evaluation.close()


_HANDOFF_CHECKPOINT = "d" * 64  # the selected checkpoint of the A0 a B stage starts from: the support frame's own


def _staged_session(
    tmp_path: Path, a0_stages: tuple[tuple[str, float | None], ...], *, b_seconds: float | None = 3600.0
) -> session.TransientEvaluationSession:
    """Open a session of a B stage (1 h) from the A0 of checkpoint ``_HANDOFF_CHECKPOINT`` and the given A0 stages (checkpoint, seconds)."""
    frames = {}
    for name, arm, checkpoint, seconds in (
        *((f"A0 {index}", "A0", sha, elapsed) for index, (sha, elapsed) in enumerate(a0_stages)),
        ("B", "B", _HANDOFF_CHECKPOINT, b_seconds),
    ):
        frame = production_frame((sequence_record("autonomous_full", "full"),), artifact_root=str(tmp_path / name))
        handoff = {"checkpoint": {"sha256": _HANDOFF_CHECKPOINT}}
        frames[name] = _with_summary(
            _with_branch(frame, "run", best_checkpoint_sha256=checkpoint),
            run_name="pipeline",
            ended_at=f"2026-11-11T0{len(frames)}:00:00+00:00",
            model_kind="fno",
            elapsed_seconds=seconds,
            training_units={"train_cases": 4},
            terminal_controller={"arm": arm},
            **({"teacher_handoff": {"source_run_name": "pipeline", "best_epoch": 3, "files": handoff}} if arm == "B" else {}),
        )
    return session.TransientEvaluationSession(frames)


def _break_even_entry(evaluation: session.TransientEvaluationSession) -> Any:
    """Return the factory of the transient runtime section's Break-even entry."""
    registry = evaluation_panel._build_transient_sections(
        session=evaluation, comparison=True, selection_state=None, training_histories=_stage_histories
    )
    return {title: factory for title, factory, _stem in registry["runtime"][0]}["Break-even"]


def test_a_continuation_stage_costs_its_a0_seconds_and_its_own(tmp_path: Path) -> None:
    """
    B's training cost is A0's 2 h plus its own 1 h; the A0 is the one whose selected checkpoint the handoff records, not another of its name.

    The clocks and hardware stand as plain text below the figure, never inside it, and the seconds keep three significant digits.
    """
    evaluation = _staged_session(tmp_path, (("e" * 64, 36000.0), (_HANDOFF_CHECKPOINT, 7200.0)))
    figure, details = _break_even_entry(evaluation)()
    try:
        texts = "\n".join(text.get_text() for text in figure.artists if hasattr(text, "get_text"))
        assert "B · ID: " in texts  # the note names the costed role
        assert "$C_\\mathrm{train}$ = 3.00\N{NO-BREAK SPACE}h" in texts
        assert "$C_\\mathrm{train}$ = 11" not in texts  # the same-named A0 of another checkpoint
        assert "B: COMSOL transient drying study time on solver-node (8 cores)" in details
        assert "A0 + stage" in details
        assert "solver-node" not in "\n".join(text.get_text() for text in figure.findobj(Text))
        assert not figure.get_supxlabel()
    finally:
        plt.close("all")
        evaluation.close()


@pytest.mark.parametrize(
    ("a0_stages", "b_seconds", "named", "unnamed"),
    [
        ((), 3600.0, "B (no A0 is selected: select the A0 of its handoff to cost the stage)", "no training seconds"),
        ((("e" * 64, 7200.0),), 3600.0, "B (no selected A0 has its handoff checkpoint)", "no training seconds"),
        (
            ((_HANDOFF_CHECKPOINT, 7200.0), (_HANDOFF_CHECKPOINT, 9000.0)),
            3600.0,
            "B (2 selected A0 runs have its handoff checkpoint, not one)",
            "no training seconds",
        ),
        (((_HANDOFF_CHECKPOINT, 7200.0),), None, "B (no training seconds)", "A0"),
        (((_HANDOFF_CHECKPOINT, None),), 3600.0, "B (no training seconds of its A0)", "no training seconds;"),
    ],
    ids=["no A0", "only another A0", "two A0 of the handoff checkpoint", "no seconds of its own", "no seconds of its matched A0"],
)
def test_a_continuation_stage_without_its_evidence_names_what_is_missing(
    tmp_path: Path, a0_stages: tuple[tuple[str, float | None], ...], b_seconds: float | None, named: str, unnamed: str
) -> None:
    """B is never costed from its own seconds or another A0's; a missing A0 and missing seconds of its own are named apart."""
    evaluation = _staged_session(tmp_path, a0_stages, b_seconds=b_seconds)

    shown = _break_even_entry(evaluation)()
    try:
        text = shown.value if isinstance(shown, widgets.HTML) else shown[0].get_supxlabel()  # a message stands in place of a figure without any run
        (without,) = re.findall(r"\bB \([^)]*\)", text)
        assert without == named
        assert unnamed not in without
    finally:
        plt.close("all")
        evaluation.close()


def test_a_break_even_passes_each_available_clock_so_the_unpaired_cases_are_counted(tmp_path: Path) -> None:
    """A run with one paired case and two cases that only have the surrogate clock reports two unpaired cases."""
    frame = production_frame((sequence_record("autonomous_full", "full"),), artifact_root=str(tmp_path / "artifact"))
    timing = analysis.evaluation.transient_timing

    def timed(case_id: str, repetitions: dict[str, tuple[float, ...]]) -> Any:
        return timing.TransientTimingCase(
            case_id=case_id,
            repetitions=repetitions,
            device="cpu",
            precision="float32",
            pt_payload_identity="a" * 64,
            warmup_passes=1,
            solver_hostname="solver-node",
            solver_requested_cores=8,
            cpu="test-cpu",
            software_versions={"python": "test", "pytorch": "test", "numpy": "test"},
        )

    surrogate_only = {"drying_no_rollout_model_seconds": (0.01, 0.02)}
    paired = timed("first", {**surrogate_only, "comsol_transient_drying_seconds": (0.3,)})
    report = timing.build_transient_timing_report((paired, timed("second", surrogate_only), timed("third", surrogate_only)))
    frame = _with_summary(
        _with_branch(frame, "timing", report=json.loads(json.dumps(asdict(report)))),
        model_kind="fno",
        elapsed_seconds=7200.0,
        training_units={"train_cases": 4},
        terminal_controller={"arm": "A0"},
    )
    evaluation = session.TransientEvaluationSession({"id": frame})
    figure, _details = _break_even_entry(evaluation)()
    try:
        note = " ".join(" ".join(text.get_text() for text in figure.artists if hasattr(text, "get_text")).split())  # a long note wraps
        assert "over 1 paired cases (2 unpaired)" in note
    finally:
        plt.close("all")
        evaluation.close()


def test_a_pooled_time_view_with_one_case_per_curve_defaults_to_hours_and_keeps_a_picked_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trajectory and error views show hours while every curve holds one case, else the phase, until the user picks a clock."""
    evaluation = _transient_evaluation(tmp_path, *(sequence_record("autonomous_full", "full", case_id=name) for name in ("low", "high")))
    fields = analysis.evaluation.panel._transient_channel_fields(evaluation)
    seen: list[str] = []
    for name in ("plot_error_over_physical_time", "plot_state_trajectory_summary"):
        monkeypatch.setattr(analysis.evaluation.plots.transient, name, lambda _series, **kwargs: seen.append(kwargs["time_axis"]) or plt.figure())
    for plot_kind in ("trajectory", "error_time"):
        view = analysis.evaluation.panel._make_transient_scope_viewer(session=evaluation, fields=fields, plot_kind=plot_kind, comparison=False)
        tree = _widget_tree(view.widget)
        cases = next(widget for widget in tree if isinstance(widget, widgets.IntSlider) and widget.description == "Cases")
        clock = next(widget for widget in tree if isinstance(widget, widgets.ToggleButtons) and widget.value in {"phase", "hours"})
        assert seen[-1] == clock.value == "phase"
        cases.value = 1
        assert seen[-1] == clock.value == "hours"
        clock.value = "phase"  # the user's pick outlasts every later cohort
        cases.value = 2
        cases.value = 1
        assert seen[-1] == clock.value == "phase"
    plt.close("all")
    evaluation.close()


def test_the_relative_norms_open_on_hours_for_one_case_and_on_the_phase_for_two_and_draw_a_picked_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The view opens on the clock of the trajectory and error views and draws the one the user picks."""
    seen: list[str] = []
    monkeypatch.setattr(
        analysis.evaluation.plots.transient,
        "plot_relative_norms_over_time",
        lambda curves, **_kwargs: seen.append("phase" if "phase" in next(iter(curves.values())).rows else "hours") or plt.figure(),
    )
    for cases, opened, picked in ((("one",), "hours", "phase"), (("one", "two"), "phase", "hours")):
        evaluation = _transient_evaluation(tmp_path, *(sequence_record("autonomous_full", "full", case_id=name) for name in cases))
        view = analysis.evaluation.panel._transient_relative_norm_entry(evaluation, comparison=False, selection_state=None)()
        tree = _widget_tree(view.widget)
        clock = next(widget for widget in tree if isinstance(widget, widgets.ToggleButtons) and widget.value in {"phase", "hours"})
        assert seen[-1] == clock.value == opened
        clock.value = picked
        assert seen[-1] == clock.value == picked
        evaluation.close()


def _tab_layout(panel: widgets.Widget) -> tuple[tuple[str, ...], list[list[str]]]:
    """Return the displayed tab titles and each tab's view titles of one lazy panel."""
    lazy = analysis.evaluation.panel._LAZY_PANELS[panel]
    return tuple(cast("Any", lazy.tabs).titles), [list(section.titles) for section in lazy.sections]


def _transient_evaluation(tmp_path: Path, *records: SimpleNamespace) -> session.TransientEvaluationSession:
    """Open one session over a single production-shaped frame of the given records."""
    return session.TransientEvaluationSession({"id": production_frame(records, artifact_root=str(tmp_path / "artifact"))})


_NUMBERED = re.compile(r"(\d+(?:-\d+)?)\W+(.*)")


def _numbered(label: str) -> tuple[tuple[int, ...], str]:
    """Split a numbered tab title or view label into its number parts and its name, whatever separates them."""
    match = _NUMBERED.fullmatch(label)
    assert match, label
    return tuple(int(part) for part in match[1].split("-")), match[2]


def test_transient_tabs_offer_the_sections_of_their_mode_and_numbers_follow_the_position(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offer the sections per mode, keep the configuration table in the right tab, number by position, and keep the documented numbers."""
    monkeypatch.setattr(session.TransientEvaluationSession, "require_common_comparison_grids", lambda _self: None)
    evaluation = _transient_evaluation(
        tmp_path,
        sequence_record("teacher_forced_one_step", 1),
        sequence_record("autonomous_full", "full"),
        sequence_record("rolling_origin", 2),
    )
    titles = analysis.evaluation.panel.EVALUATION_SECTION_TITLES
    single = (
        "overview",
        "global_error",
        "error_decomposition",
        "temporal_rollout",
        "sample_viewer",
        "outlier_analysis",
        "out_of_distribution",
        "runtime",
        "matched_stages",
    )
    comparison = (*single[:2], "architecture", *single[2:])
    # docs/06_evaluation.md names the global error views with the value-axis toggle by number, in a single run and a comparison.
    documented = {(2, 1): "Global error metrics", (2, 2): "Global error distribution", (2, 6): "Endpoint vs cumulative error"}
    layouts: dict[bool, dict[str, list[str]]] = {}
    for keys, is_comparison in ((single, False), (comparison, True)):
        tabs, views = _tab_layout(
            analysis.evaluation.panel.build_transient_panel(session=evaluation, comparison=is_comparison, training_histories=_stage_histories)
        )
        numbered = [_numbered(tab) for tab in tabs]
        assert sorted(name for _number, name in numbered) == sorted(titles[key] for key in keys)
        assert [number for number, _name in numbered] == [(position,) for position in range(1, len(tabs) + 1)]
        for number, labels in enumerate(views, start=1):
            assert [_numbered(label)[0] for label in labels] == [(number, position) for position in range(1, len(labels) + 1)]
        layouts[is_comparison] = {name: labels for (_number, name), labels in zip(numbered, views, strict=True)}
        views_by_number = dict(_numbered(label) for labels in views for label in labels)
        assert {number: views_by_number.get(number) for number in documented} == documented  # the other views keep any order
    assert any("Model-family configuration" in label for label in layouts[False][titles["overview"]])
    assert not any("Model-family configuration" in label for label in layouts[True][titles["overview"]])
    assert len(layouts[True][titles["architecture"]]) == 1
    assert "Model-family configuration" in layouts[True][titles["architecture"]][0]
    evaluation.close()


def test_transient_numbers_leave_no_gap_for_filtered_or_selected_sections(tmp_path: Path) -> None:
    """Number the tabs that are displayed: no temporal evidence closes its gap and a sample-only panel starts at one."""
    evaluation = _transient_evaluation(tmp_path, sequence_record("teacher_forced_one_step", 1))
    titles = analysis.evaluation.panel.EVALUATION_SECTION_TITLES
    tabs, _views = _tab_layout(analysis.evaluation.panel.build_transient_panel(session=evaluation, training_histories=_stage_histories))
    assert not any(titles["temporal_rollout"] in title for title in tabs)
    assert [_numbered(title)[0] for title in tabs] == [(number,) for number in range(1, len(tabs) + 1)]
    sample_tabs, sample_views = _tab_layout(
        analysis.evaluation.panel.build_transient_panel(session=evaluation, sections=("sample_viewer",), training_histories=_stage_histories)
    )
    assert [_numbered(tab) for tab in sample_tabs] == [((1,), titles["sample_viewer"])]
    assert [_numbered(label)[0] for label in sample_views[0]] == [(1, 1)]
    evaluation.close()


def test_a_closed_open_panel_lets_its_session_go_while_the_notebooks_width_scope_lives_on(tmp_path: Path) -> None:
    """The workspace's width scope outlives every run it shows: after an opened panel closes, the scope does not keep its session."""
    evaluation = _transient_evaluation(tmp_path, sequence_record("autonomous_full", "full"))
    widths = analysis.ui.notebook.WidthScope()
    panel = analysis.evaluation.panel.build_transient_panel(session=evaluation, training_histories=_stage_histories, widths=widths)
    analysis.evaluation.panel._LAZY_PANELS[panel].open()
    released = weakref.ref(evaluation)

    analysis.evaluation.panel.close_panel(panel)
    evaluation.close()
    del evaluation, panel
    gc.collect()
    assert released() is None
    assert widths.tab_width_ch is None  # no tab set is left


def test_replacing_a_workspace_workflow_closes_the_previous_panel_before_its_session() -> None:
    """Close the replaced panel's widgets first, then its session, and keep the new panel installed; a superseded one never comes back."""
    events: list[str] = []

    class Prepared:
        def __init__(self, name: str) -> None:
            self.name = name
            self.button = widgets.Button()
            self.panel = widgets.VBox((self.button,))

        def close(self) -> None:
            events.append(f"{self.name}: session closed, panel closed {self.panel.comm is None}, child closed {self.button.comm is None}")

    previous, replacement = Prepared("old"), Prepared("new")
    said: list[str] = []
    controller = SimpleNamespace(
        view=analysis.ui.panel.ViewPanel((), slot=analysis.ui.panel.PlotSlot()),
        _workflow=previous,
        _say=lambda summary, _level, _details: said.append(summary),
    )
    publish = cast("Any", workspace._EvaluationWorkspaceController)._publish
    publish(controller, lambda: workspace._Outcome(cast("Any", replacement), "new loaded", "normal", ""))

    assert events == ["old: session closed, panel closed True, child closed True"]
    assert said == ["new loaded"]
    assert controller._workflow is replacement
    assert replacement.panel.comm is not None

    # A panel its publication could not make is closed at once, and neither its outcome nor the panel on show changes.
    stale = Prepared("stale")
    controller.view.deactivate()
    publish(controller, lambda: workspace._Outcome(cast("Any", stale), "stale loaded", "normal", ""))
    assert events[-1] == "stale: session closed, panel closed True, child closed True"
    assert said == ["new loaded"]
    assert controller._workflow is replacement

    # A newer selection made while an older one is being displayed stays: the older one closes and reports nothing.
    older, newer = Prepared("older"), Prepared("newer")

    def choose_again(change: dict[str, Any]) -> None:
        if older.panel in change["new"]:
            publish(controller, lambda: workspace._Outcome(cast("Any", newer), "newer loaded", "normal", ""))

    controller.view.activate()
    controller.view.slot.widget.observe(choose_again, names="children")
    publish(controller, lambda: workspace._Outcome(cast("Any", older), "older loaded", "normal", ""))
    assert events[-1] == "older: session closed, panel closed True, child closed True"
    assert said == ["new loaded", "newer loaded"]
    assert controller._workflow is newer


def _shown_text(view: analysis.ui.panel.ViewPanel) -> str:
    """Return the HTML text a view's plot slot shows, nested views included."""
    assert view.slot is not None
    return "\n".join(item.value for item in _widget_tree(view.slot.widget) if isinstance(item, widgets.HTML))


def _widget_tree(widget: object) -> tuple[object, ...]:
    """Return one widget and every nested child in deterministic preorder."""
    descendants = [widget]
    for child in getattr(widget, "children", ()):
        descendants.extend(_widget_tree(child))
    return tuple(descendants)


def _figure_title(figure: Figure) -> str:
    """Return the title ``figure_layout.set_figure_title`` wrote: the first text artist of the figure, before its note."""
    return next(artist.get_text() for artist in figure.artists if isinstance(artist, Text))


def _figure_note(figure: Figure) -> str:
    """Return the note ``figure_layout.set_figure_title`` wrote under the title, whitespace collapsed (a long note wraps)."""
    texts = [artist.get_text() for artist in figure.artists if isinstance(artist, Text)]
    return " ".join(texts[1].split()) if len(texts) > 1 else ""


def _trend_count(field: str, count: int, kind: str = "non-finite") -> str:
    """Return the note part of the error trend that names the ``count`` of 72 values of the series «case» left out as ``kind``."""
    return f"case: {analysis.evaluation.plots.transient._display_symbol(field)} {count} {kind} of 72"


@pytest.mark.usefixtures("unencoded_figures")
def test_aggregate_spatial_plots_use_exact_values_and_reuse_loaded_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pool exact-time case evidence and keep slider/channel changes payload-free."""
    records = (
        sequence_record("autonomous_full", "full", case_id="low", offset=1.0),
        sequence_record("autonomous_full", "full", case_id="high", offset=3.0),
    )
    evaluation = _transient_evaluation(tmp_path, *records)
    records[1].static_conditioning[_RHO_CHANNEL] = 300.0  # each case keeps its own dry bulk density
    # Each case converts its water with its own dry bulk density before pooling, so the mean is over the per-case pp differences.
    per_case = [
        _wet_basis_percent(record.predicted_states[1, 2], record.static_conditioning[_RHO_CHANNEL])
        - _wet_basis_percent(record.reference_states[1, 2], record.static_conditioning[_RHO_CHANNEL])
        for record in records
    ]
    for series, expected in (
        ({"Chickpea · ID": records[:1], "Kidney bean · OOD": records[1:]}, per_case),
        ({"Pooled": records}, [np.mean(per_case, axis=0)]),
    ):
        maps = analysis.evaluation.plots.transient.plot_aggregate_error_maps(series, state_fields=("w_surf",), physical_time=1.0, statistic="mean")
        for axis, values in zip(maps.axes, expected, strict=False):  # the map panels lead, their colour bars follow
            np.testing.assert_allclose(np.asarray(cast("Any", axis.collections[0]).get_array()), values)

    calls: list[tuple[str, str]] = []
    original = session.TransientEvaluationSession.record_for_coordinates

    def counted(current: session.TransientEvaluationSession, frame_name: str, case_id: str, **coordinates: Any) -> object:
        calls.append((frame_name, case_id))
        return original(current, frame_name, case_id, **coordinates)

    monkeypatch.setattr(session.TransientEvaluationSession, "record_for_coordinates", counted)
    export_state: dict[str, object] = {}
    fields = analysis.evaluation.panel._transient_channel_fields(evaluation)
    viewer = analysis.evaluation.panel._make_transient_aggregate_viewer(
        session=evaluation, fields=fields, plot_kind="mean_error", comparison=False, export_state=export_state, export_plot_name="spatial_error"
    )
    time_control = next(
        widget for widget in _widget_tree(viewer.widget) if isinstance(widget, widgets.FloatText) and widget.description == "Time [h]"
    )
    temperature = next(widget for widget in _widget_tree(viewer.widget) if isinstance(widget, widgets.Checkbox) and widget.tooltip == "T")
    assert calls == [("id", "low"), ("id", "high")]
    time_control.value = 1.0
    temperature.value = False
    assert calls == [("id", "low"), ("id", "high")]
    assert "__channel_phi-w_gr__" in str(export_state["filename_stem"])
    assert "t_1h" in str(export_state["filename_stem"])
    evaluation.close()


def test_normalized_mean_maps_take_each_series_scale_from_its_own_frame_and_refuse_a_foreign_scaler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mean maps open signed; normalized, each «frame · dataset» series takes its own frame's scales, once per render, a foreign scaler's none."""
    frames = {
        name: production_frame((sequence_record("autonomous_full", "full", case_id="low", offset=1.0),), artifact_root=str(tmp_path / name))
        for name in ("first", "second")
    }
    evaluation = session.TransientEvaluationSession(frames)
    fields = analysis.evaluation.panel._transient_channel_fields(evaluation)
    seen: list[dict[str, Any]] = []
    reads: list[str] = []

    def record_call(_series: dict[str, Any], **kwargs: Any) -> Figure:
        seen.append(kwargs)
        return plt.figure()

    def scales_of(_session: object, frame: str, names: tuple[str, ...]) -> dict[str, Any]:
        reads.append(frame)
        value, scaler = (1.0, "c" * 64) if frame == "first" else (2.0, "e" * 64)  # the records carry the scaler identity "c" * 64
        return {name: error_diagnostics.ReferenceScale(name, "K", value, "s", "train", "d", scaler) for name in names}

    monkeypatch.setattr(analysis.evaluation.plots.transient, "plot_aggregate_error_maps", record_call)
    monkeypatch.setattr(analysis.evaluation.panel, "_frame_reference_scales", scales_of)
    viewer = analysis.evaluation.panel._make_transient_aggregate_viewer(session=evaluation, fields=fields, plot_kind="mean_error", comparison=True)
    (control,) = [item for item in _widget_tree(viewer.widget) if isinstance(item, widgets.ToggleButtons) and item.description == "Error mode"]
    assert seen[-1]["error_mode"] == "Signed error"
    assert "reference_scales" not in seen[-1]
    reads.clear()
    control.value = error_diagnostics.NORMALIZED_ABSOLUTE_ERROR

    assert seen[-1]["error_mode"] == control.value
    by_frame = {label.split(" · ", 1)[0]: scales for label, scales in seen[-1]["reference_scales"].items()}
    assert set(by_frame) == {"first", "second"}
    assert {scale.value for scale in by_frame["first"].values()} == {1.0}
    assert all(isinstance(scale, str) for scale in by_frame["second"].values())
    assert sorted(reads) == ["first", "second"]  # once per frame and render
    plt.close("all")
    evaluation.close()


def _indexed_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    loads: list[str],
    *,
    compact_summaries: bool = False,
) -> session.TransientEvaluationSession:
    """Build a session whose index counts record loads instead of opening bundles; compact summaries carry no arrays, as loaded ones."""
    records = (
        sequence_record("autonomous_full", "full", case_id="low", offset=1.0),
        sequence_record("autonomous_full", "full", case_id="high", offset=-3.0),
    )
    for number, record in enumerate(records):
        record.record_id = f"record-{number}"
        record.chain_id = f"chain-{number}"
        record.available_horizon = len(record.physical_times) - 1
    table = production_frame(records, artifact_root=str(tmp_path / "artifact")).table
    index = analysis.evaluation.transient_artifact.TransientSequenceArtifactIndex(
        root=tmp_path / "artifact",
        dataset_name="transient_dataset",
        dataset_role="id",
        summaries=cast(
            "Any",
            tuple(
                SimpleNamespace(**{key: value for key, value in vars(record).items() if key not in ("predicted_states", "reference_states")})
                for record in records
            )
            if compact_summaries
            else records,
        ),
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
    return session.TransientEvaluationSession({"id": TransientEvaluationInput(table, index)})


@pytest.mark.usefixtures("unencoded_figures")
def test_views_of_one_session_share_one_record_load_and_a_new_session_loads_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each case record is opened once per session, however many views ask for it."""
    loads: list[str] = []
    first = _indexed_session(tmp_path, monkeypatch, loads)
    fields = analysis.evaluation.panel._transient_channel_fields(first)
    for plot_kind in ("mean_error", "std_error"):
        analysis.evaluation.panel._make_transient_aggregate_viewer(
            session=first,
            fields=fields,
            plot_kind=plot_kind,
            comparison=False,
        )
    analysis.evaluation.panel._make_transient_scope_viewer(
        session=first,
        fields=fields,
        plot_kind="trajectory",
        comparison=False,
        selection_state=None,
    )
    assert sorted(loads) == ["record-0", "record-1"]
    first.close()

    second = _indexed_session(tmp_path, monkeypatch, loads)
    second.record_for_coordinates("id", "low", mode="autonomous_full", origin_index=0, requested_horizon="full")
    assert loads.count("record-0") == 2
    second.full_autonomous_records("id")
    assert loads.count("record-0") == 2
    second.close()


def test_closing_a_session_closes_each_shared_index_once_and_keeps_no_table_or_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two frames served by one index close it once, without opening a case; the closed session holds no table or source."""
    loads: list[str] = []
    indexed = _indexed_session(tmp_path, monkeypatch, loads)
    data = TransientEvaluationInput(indexed.canonical_frames["id"], indexed._source("id"))
    shared = session.TransientEvaluationSession({"A": data, "B": data})
    closed: list[object] = []

    def close(index: object) -> None:
        closed.append(index)

    monkeypatch.setattr(analysis.evaluation.transient_artifact.TransientSequenceArtifactIndex, "close", close)
    shared.close()
    assert closed == [data.source]
    assert (dict(shared.canonical_frames), loads) == ({}, [])
    with pytest.raises(RuntimeError, match="session is closed"):
        shared.records("A")


def test_an_indexed_input_is_admitted_only_with_the_rows_root_and_provenance_of_its_own_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table paired with another artifact's index, by its rows, its root or its provenance, is refused before any session exists."""
    indexed = _indexed_session(tmp_path, monkeypatch, [])
    data = TransientEvaluationInput(indexed.canonical_frames["id"], indexed._source("id"))
    foreign = (
        TransientEvaluationInput(replace(data.table, rows=pd.DataFrame({"record_id": ["other-record"]})), data.source),
        _edited(data, artifact_root=str(tmp_path / "other-artifact")),
        _with_branch(data, "run", name="other-run"),
    )
    for envelope in foreign:
        with pytest.raises(ValueError, match="rows, artifact root and provenance of its sequence index"):
            session.TransientEvaluationSession({"id": envelope})
    indexed.close()


def test_a_closed_session_refuses_its_computations_instead_of_serving_empty_or_cached_results(tmp_path: Path) -> None:
    """After close, dataset and case tables, the summaries and the grid check refuse, also where a table was cached before."""
    evaluation = session.TransientEvaluationSession(
        {"id": production_frame((sequence_record("autonomous_full", "full"),), artifact_root=str(tmp_path / "artifact"))}
    )
    assert not evaluation.dataset_dataframe().empty
    evaluation.close()
    for computation in (
        evaluation.dataset_dataframe,
        evaluation.case_dataframe,
        evaluation.summaries,
        evaluation.require_common_comparison_grids,
        evaluation.full_autonomous_records,
        lambda: evaluation.records("id"),
        lambda: evaluation.scaling_state("id"),
        lambda: evaluation.timing_report("id"),
        lambda: evaluation.selection_errors("id"),
    ):
        with pytest.raises(RuntimeError, match="session is closed"):
            computation()


def test_transient_temporal_union_preserves_short_tails_counts_and_nonfinite_unavailability() -> None:
    """Exact-time cohorts retain late support and never average away invalid predictions."""
    long = sequence_record("autonomous_full", "full", case_id="long", offset=1.0)
    short = sequence_record("autonomous_full", "full", case_id="short", offset=3.0)
    short.physical_times = short.physical_times[:2]
    short.reference_states = short.reference_states[:2]
    short.predicted_states = short.predicted_states[:2]
    assert analysis.evaluation.panel._shared_transient_physical_times((long, short)) == (0.0, 1.0, 2.0)
    rows = (
        (np.array((1.0, 2.0)), np.array((1.0, 2.0))),
        (np.array((1.0,)), np.array((np.nan,))),
    )
    exact = analysis.evaluation.plots.transient._aggregate_exact_time_values(rows)
    np.testing.assert_array_equal(exact.times, [1.0, 2.0])
    np.testing.assert_array_equal(exact.count, [2, 1])
    np.testing.assert_array_equal(exact.invalid_count, [1, 0])
    assert np.isnan(exact.mean[0])
    assert exact.mean[1] == 2.0
    assert np.isnan(exact.lower).all()

    trajectory = analysis.evaluation.plots.transient.plot_state_trajectory_summary({"ID": (long, short)}, state_fields=("T",), styles=_STYLES)
    trajectory_times = np.asarray(trajectory.axes[0].lines[0].get_xdata())
    assert trajectory_times.size == 3
    np.testing.assert_array_equal(trajectory.axes[-1].lines[0].get_ydata(), [2, 2, 1])  # the case-count row is the last
    plt.close(trajectory)
    error = analysis.evaluation.plots.transient.plot_error_over_physical_time(
        {"ID": (long, short)}, scaling_states={"ID": scaling_state()}, state_fields=("T",), styles=_STYLES
    )
    error_times = np.asarray(error.axes[0].lines[0].get_xdata())
    assert error_times.size == 2
    np.testing.assert_array_equal(error.axes[-1].lines[0].get_ydata(), [2, 1])
    plt.close(error)

    empty_context = analysis.evaluation.plots.transient.plot_aggregate_error_maps(
        {"ID": (long,), "OOD": ()}, state_fields=("T",), physical_time=2.0, statistic="mean"
    )
    assert any("No case at this exact time" in text.get_text() for text in empty_context.axes[1].texts)
    plt.close(empty_context)


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """Close every figure a test of this module opened, passed or failed."""
    yield
    plt.close("all")


def _timed_record(case_id: str, steps: int, *, target: float = 0.12, stop_after_grid: float = 0.0) -> SimpleNamespace:
    """
    Return one full-autonomous record on a regular two-hour grid (``2 * (steps - 1)`` hours long) with its wet-basis target moisture.

    Its recorded final reference time (the exact stop) lies ``stop_after_grid`` hours after the last grid time.
    """
    record = sequence_record("autonomous_full", "full", case_id=case_id, length=steps, target_moisture_wb=target)
    record.physical_times = np.arange(steps, dtype=np.float64) * 2.0
    record.target["reference_final_time"] = float(record.physical_times[-1]) + stop_after_grid
    return record


def _water_nan(record: SimpleNamespace, index: int) -> None:
    """Make the predicted water of one stored time non-finite everywhere, so the grain moisture (not T) is unavailable there."""
    states = analysis.evaluation.transient_artifact.STATE_ORDER
    record.predicted_states[index, [states.index("w_surf"), states.index("w_int")]] = np.nan


def _crosses(axis: Any) -> list[Any]:
    """Return the lines of one axis that mark non-finite times with an x."""
    return [line for line in axis.get_lines() if line.get_marker() == "x"]


def test_mean_and_error_over_time_show_one_window_for_a_short_run_and_three_for_a_long_one() -> None:
    """Below 72 h the whole run is one window; a long run shows its first 24 h, the middle in days and its last 24 h."""
    transient = analysis.evaluation.plots.transient
    for steps, titles in ((20, ["whole run, 38 h"]), (60, ["first 24 h", "day 1 to 3.9", "last 24 h"])):
        series = {"ID": (_timed_record("a", steps), _timed_record("b", steps))}
        mean = transient.plot_state_trajectory_summary(series, state_fields=("T",), styles=_STYLES)
        error = transient.plot_error_over_physical_time(series, scaling_states={"ID": scaling_state()}, state_fields=("T",), styles=_STYLES)
        assert [axis.get_title() for axis in mean.axes if axis.get_title()] == titles
        assert [axis.get_title() for axis in error.axes if axis.get_title()] == titles
        assert (len(mean.axes), len(error.axes)) == (3 * len(titles), 2 * len(titles))  # state, difference, count rows; state, count rows


def test_the_last_window_keeps_the_clock_only_where_the_case_ends_are_exactly_equal() -> None:
    """Two cases ending at 118 h keep the clock; ends 1e-7 h apart already count the hours before each end, as in the Dataset EDA."""
    for shift, span, label in ((0.0, (96.0, 118.0), "Time [h]"), (1e-7, (-22.0, 0.0), "Time before end [h]")):
        records = (_timed_record("a", 60), _timed_record("b", 60))
        records[1].physical_times[-1] += shift
        figure = analysis.evaluation.plots.transient.plot_state_trajectory_summary({"ID": records}, state_fields=("T",), styles=_STYLES)
        time = np.asarray(next(line for line in figure.axes[2].get_lines() if line.get_label() == "ID · Reference").get_xdata())
        assert (time.min(), time.max()) == pytest.approx(span)  # 24 h, open at its start, on a two-hour grid
        assert figure.axes[-1].get_xlabel() == label


def test_the_windows_of_cases_of_different_duration_part_at_each_cases_end_minus_24_hours() -> None:
    """
    A case that ends at 98 h is in the middle window up to 74 h and in the last window from there, never in both beyond that hour.

    The last window aligns on each case's last stored time: exact stops 0.4 and 0.8 h after it leave the cases on shared offsets.
    """
    transient = analysis.evaluation.plots.transient
    records = (_timed_record("long", 60, stop_after_grid=0.4), _timed_record("short", 50, stop_after_grid=0.8))
    figure = transient.plot_state_trajectory_summary({"ID": records}, state_fields=("T",), styles=_STYLES)
    clock, last = (
        np.asarray(next(line for line in axis.get_lines() if line.get_label() == "ID · Reference").get_xdata()) for axis in figure.axes[1:3]
    )
    assert clock.max() == 94.0  # the long case, 118 h minus 24 h
    assert (last.min(), last.max()) == (-22.0, 0.0)
    middle_count = figure.axes[-2].lines[0]  # the case-count row: first, middle and last window
    time, count = np.asarray(middle_count.get_xdata()), np.asarray(middle_count.get_ydata())
    np.testing.assert_array_equal(count[time <= 74.0], 2.0)
    np.testing.assert_array_equal(count[time > 74.0], 1.0)  # the short case is in the last window from there on
    np.testing.assert_array_equal(figure.axes[-1].lines[0].get_ydata(), 2.0)  # both cases have all of their last 24 h


def test_cases_under_48_hours_are_in_one_window_per_stored_hour_and_the_count_is_the_true_coverage() -> None:
    """A 40 h case is in the first window to 24 h and in the last after it, a 20 h case only in the first; the long case alone fills the middle."""
    transient = analysis.evaluation.plots.transient
    records = (_timed_record("long", 60), _timed_record("mid", 21), _timed_record("short", 11))  # 118 h, 40 h and 20 h
    figure = transient.plot_state_trajectory_summary({"ID": records}, state_fields=("T",), styles=_STYLES)
    first, middle, last = ((np.asarray(axis.lines[0].get_xdata()), np.asarray(axis.lines[0].get_ydata())) for axis in figure.axes[-3:])
    assert (first[1][first[0] <= 20.0] == 3.0).all()
    assert (first[1][first[0] > 20.0] == 2.0).all()  # the 20 h case has ended; the 40 h case is still in its first window
    assert middle[0].max() == 94.0
    assert (middle[1] == 1.0).all()  # the 40 h case's middle (24 h to its end minus 24 h) is empty
    assert (last[1][last[0] < -14.0] == 1.0).all()
    assert (last[1][last[0] >= -14.0] == 2.0).all()  # the 40 h case joins the last window with its first hour after 24 h, 14 h before its end


def test_records_of_one_case_with_different_target_moistures_are_refused() -> None:
    """The target moisture is a property of the case: two records of one case that disagree are refused."""
    disagreeing = {"ID": (_timed_record("a", 20, target=0.12),), "OOD": (_timed_record("a", 20, target=0.135),)}
    with pytest.raises(ValueError, match=r"case 'a' carry different target_moisture_wb"):
        analysis.evaluation.plots.transient.plot_state_trajectory_summary(disagreeing, state_fields=("w_gr",), styles=_STYLES)


def test_the_difference_row_is_prediction_minus_reference_in_the_difference_unit() -> None:
    """Each state has a row of prediction minus reference in its difference unit: percent becomes percentage points."""
    transient = analysis.evaluation.plots.transient
    fields = ("T", "phi", "w_gr")
    figure = transient.plot_state_trajectory_summary({"ID": (_timed_record("a", 20),)}, state_fields=fields, styles=_STYLES)
    quantity_rows, difference_rows = figure.axes[0:6:2], figure.axes[1:6:2]  # one window: state, difference, state, difference, ...
    labels = [axis.get_ylabel() for axis in difference_rows]
    assert labels == [f"Prediction \N{MINUS SIGN}\nreference [{transient._display_unit(field, difference=True)}]" for field in fields]
    assert [label.endswith("[pp]") for label in labels] == [False, True, True]
    assert [axis.get_ylabel() for axis in quantity_rows] == [transient._display_label(field) for field in fields]
    difference = np.asarray(difference_rows[0].lines[0].get_ydata(), dtype=np.float64)
    np.testing.assert_allclose(difference, [0.0] + [2.0] * 19)  # the offset of the record after its origin


def test_the_case_count_is_the_stored_times_and_a_non_finite_value_marks_only_its_own_fields_row() -> None:
    """n(t) counts the cases with a stored time and is the same for every state; an x stands on the difference row of the state it voids."""
    transient = analysis.evaluation.plots.transient
    records = (_timed_record("a", 20), _timed_record("b", 20))
    _water_nan(records[0], -1)
    figure = transient.plot_state_trajectory_summary({"ID": records}, state_fields=("T", "w_gr"), styles=_STYLES)
    temperature_difference, moisture_difference, count = figure.axes[1], figure.axes[3], figure.axes[4]  # one window: T, d, w_gr, d, n(t)
    assert _crosses(temperature_difference) == _crosses(count) == []
    (cross,) = _crosses(moisture_difference)
    assert list(cross.get_xdata()) == [38.0]  # the last stored time, where one case has no finite water
    np.testing.assert_array_equal(count.lines[0].get_ydata(), 2.0)  # both cases still have that time


def test_the_difference_row_pairs_each_case_so_a_case_without_a_finite_prediction_never_enters_it_while_the_reference_keeps_it() -> None:
    """
    Case a, 10 K above case b, predicts T non-finite at 10 h: the difference is void and marked there, never b's alone.

    Elsewhere the difference is the mean of each case's own difference (1 K and 3 K), and the flat reference curve keeps a.
    """
    transient = analysis.evaluation.plots.transient
    a, b = _timed_record("a", 20), _timed_record("b", 20)
    a.reference_states = a.reference_states + 10.0
    for record, offset in ((a, 1.0), (b, 3.0)):
        record.predicted_states = record.reference_states + offset * (record.physical_times > 0.0)[:, None, None, None]
    a.predicted_states[5, 0] = np.nan  # T of case a at 10 h
    figure = transient.plot_state_trajectory_summary({"ID": (a, b)}, state_fields=("T",), styles=_STYLES)
    quantity, difference_axis = figure.axes[0], figure.axes[1]
    difference = np.asarray(difference_axis.lines[0].get_ydata(), dtype=np.float64)
    assert np.isnan(difference[5])
    np.testing.assert_allclose(np.delete(difference, 5), [0.0] + [2.0] * 18)
    (cross,) = _crosses(difference_axis)
    assert list(cross.get_xdata()) == [10.0]
    reference = np.asarray(next(line for line in quantity.get_lines() if line.get_label() == "ID · Reference").get_ydata(), dtype=np.float64)
    np.testing.assert_allclose(reference, reference[0])  # a's reference stays in the curve at 10 h too


def test_the_grain_moisture_mean_draws_each_distinct_target_moisture_once() -> None:
    """One line per distinct wet-basis target of all shown cases in every window of the moisture row, none in the temperature row."""
    transient = analysis.evaluation.plots.transient
    series = {
        "ID": (_timed_record("a", 60, target=0.12), _timed_record("b", 60, target=0.12), _timed_record("c", 60, target=0.135)),
        "OOD": (_timed_record("d", 60, target=0.12),),
    }
    figure = transient.plot_state_trajectory_summary(series, state_fields=("T", "w_gr"), styles=_STYLES)
    temperature, moisture = figure.axes[0:3], figure.axes[6:9]  # rows: T, difference, w_gr, difference, count; three windows

    def targets(axis: Any) -> list[float]:  # dotted in the target grey; the curves take their series colours
        return [float(np.asarray(line.get_ydata())[0]) for line in axis.get_lines() if line.get_linestyle() == ":" and line.get_color() == "0.35"]

    for axis in moisture:
        assert targets(axis) == pytest.approx([12.0, 13.5])
    assert not any(targets(axis) for axis in temperature)
    assert [text.get_text() for text in moisture[2].texts] == ["12 %", "13.5 %"]


def test_aggregate_mean_maps_are_signed_by_default_with_a_locked_scale_per_row_and_a_unit_on_every_bar() -> None:
    """The mean is the signed pooled error (absolute on request), and one symmetric scale per field row serves all contexts."""
    transient = analysis.evaluation.plots.transient
    low, high = (sequence_record("autonomous_full", "full", case_id=name, offset=offset) for name, offset in (("low", 1.0), ("high", -3.0)))
    series = {"Low": (low,), "High": (high,)}
    fields = ("T", "phi")
    figure = transient.plot_aggregate_error_maps(series, state_fields=fields, physical_time=1.0, statistic="mean")
    maps, bars = figure.axes[:4], figure.axes[4:]
    for axis, expected in zip(maps, (1.0, -3.0, 100.0, -300.0), strict=True):  # row-major: T, then phi in pp
        np.testing.assert_allclose(cast("Any", axis.collections[0].get_array()), expected)
    for row in (0, 1):
        left, right = (cast("BoundaryNorm", maps[2 * row + column].collections[0].norm).boundaries for column in (0, 1))
        np.testing.assert_array_equal(left, right)
        assert left[0] == pytest.approx(-left[-1])
    assert [bar.get_ylabel() for bar in bars] == [f"[{transient._display_unit(field, difference=True)}]" for field in fields for _ in series]
    pooled = {"Pooled": (low, high)}
    signed = transient.plot_aggregate_error_maps(pooled, state_fields=("T",), physical_time=1.0, statistic="mean")
    absolute = transient.plot_aggregate_error_maps(pooled, state_fields=("T",), physical_time=1.0, statistic="mean", error_mode="Absolute error")
    np.testing.assert_allclose(cast("Any", signed.axes[0].collections[0].get_array()), -1.0)
    np.testing.assert_allclose(cast("Any", absolute.axes[0].collections[0].get_array()), 2.0)
    unit = transient._display_unit("T", difference=True)
    # One mean line above each mean map: the mean of |shown values| (the signed map shows -1, the absolute one 2).
    for figure, mean in ((signed, "1.00"), (absolute, "2.00")):
        assert [text.get_text() for text in figure.axes[0].texts if text.get_text().startswith("mean")] == [f"mean |e| = {mean} {unit}"]
    with pytest.raises(ValueError, match="at least one"):  # no context has a case at all: refused before any map is built
        transient.plot_aggregate_error_maps({"ID": ()}, state_fields=("T",), physical_time=1.0, statistic="mean")


def test_aggregate_normalized_mean_maps_need_one_train_sigma_over_the_shown_contexts() -> None:
    """The absolute mean over the train sigma is refused for scales of different provenance, for water and without scales."""
    transient = analysis.evaluation.plots.transient
    record = sequence_record("autonomous_full", "full", offset=3.0)
    scales = {
        name: {
            "T": error_diagnostics.transient_reference_scale(scaling_state(membership_digest=digest), field="T", unit="K", dataset_identity=digest)
        }
        for name, digest in (("A", "a" * 64), ("B", "b" * 64))
    }
    arguments: dict[str, Any] = {
        "state_fields": ("T",),
        "physical_time": 1.0,
        "statistic": "mean",
        "error_mode": error_diagnostics.NORMALIZED_ABSOLUTE_ERROR,
    }
    shown = {"A": (record,), "B": (record,)}
    with pytest.raises(ValueError, match="incompatible"):
        transient.plot_aggregate_error_maps(shown, reference_scales=scales, **arguments)
    with pytest.raises(ValueError, match="No valid train reference scale"):
        transient.plot_aggregate_error_maps(shown, **arguments)
    with pytest.raises(ValueError, match="stored states"):
        transient.plot_aggregate_error_maps(shown, reference_scales=scales, **{**arguments, "state_fields": ("w_gr",)})
    for field, unit in (("phi", "K"), ("T", "degC")):  # a scale of another field, or of T in another unit, is no sigma for T in K
        foreign = error_diagnostics.transient_reference_scale(scaling_state(), field=field, unit=unit, dataset_identity="a" * 64)
        with pytest.raises(ValueError, match="different physical field or unit"):
            transient.plot_aggregate_error_maps({"A": (record,)}, reference_scales={"A": {"T": foreign}}, **arguments)
    with pytest.raises(
        ValueError, match="No valid train reference scale"
    ):  # an unavailable scale of any shown context refuses, even without a reason
        transient.plot_aggregate_error_maps(shown, reference_scales={"A": scales["A"], "B": {"T": ""}}, **arguments)
    sigma = cast("Any", scales["A"]["T"]).value
    figure = transient.plot_aggregate_error_maps({"A": (record,)}, reference_scales=scales, **arguments)
    np.testing.assert_allclose(cast("Any", figure.axes[0].collections[0].get_array()), 3.0 / sigma)
    plt.close(figure)


def test_error_over_time_line_is_the_root_of_the_material_case_mean_squared_error() -> None:
    """
    The central error line reduces per-case mean squared errors equally over cases and materials, root after the mean.

    With a state scale of 2, lentil cases a and b have normalized MSE 0 and 4 and chickpea case c has 1, so the line
    is sqrt((2 + 1) / 2) at both times, not the mean of the per-case RMSEs (1).
    """
    records = (
        sequence_record("autonomous_full", "full", case_id="a", offset=0.0, material_family="lentil"),
        sequence_record("autonomous_full", "full", case_id="b", offset=4.0, material_family="lentil"),
        sequence_record("autonomous_full", "full", case_id="c", offset=2.0, material_family="chickpea"),
    )
    figure = analysis.evaluation.plots.transient.plot_error_over_physical_time(
        {"ID": records}, scaling_states={"ID": scaling_state()}, state_fields=("T",), styles=_STYLES
    )
    np.testing.assert_allclose(np.asarray(figure.axes[0].lines[0].get_ydata(), dtype=np.float64), [math.sqrt(1.5)] * 2)
    plt.close(figure)


def _reached(record: SimpleNamespace, *, reached: bool = True) -> SimpleNamespace:
    """Mark a record's reference as having reached its target (or, with ``reached`` False, as stopped without it)."""
    record.target["reference_reached"] = reached
    return record


def _sloped(record: SimpleNamespace, slope: float, *, material: str = "lentil", reached: bool = True) -> SimpleNamespace:
    """Give a record an error growing from 0 at its origin by ``slope`` per stored hour in every cell, its material and completion."""
    record.predicted_states = (record.reference_states + slope * record.physical_times[:, None, None, None]).astype(np.float32)
    record.identity["material_family"] = material
    return _reached(record, reached=reached)


# The stored state each case of 3, 5, 9 and 11 states takes at the 20 phase points: the nearest, the origin included, ties earlier.
_PHASE_STATES = {
    3: np.repeat([0, 1, 2], [5, 10, 5]),
    5: np.asarray([0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]),
    9: np.asarray([0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 6, 7, 7, 8, 8]),
    11: np.arange(1, 21) // 2,
}


def test_error_over_phase_pools_each_reached_case_at_its_nearest_state_with_equal_material_weight() -> None:
    """
    Lentil cases of 4 h, 8 h and a chickpea case of 20 h enter all 20 points; censored cases, origin-only too, are counted.

    With a state scale of 2 the lentil errors are 2 k and the chickpea error k at stored state k, so the line is
    sqrt(k_a² + k_b² + k_c² / 2): equal over the lentil cases, then over the materials (a plain case mean or another state
    differs), 0 where every case resolves to its origin. The note states t_end in hours; an unknown clock is refused.
    """
    transient = analysis.evaluation.plots.transient
    records = (
        _sloped(_timed_record("a", 3), 2.0),
        _sloped(_timed_record("b", 5), 2.0),
        _sloped(_timed_record("c", 11), 1.0, material="chickpea"),
        _sloped(_timed_record("cut", 6), 50.0, reached=False),
        _sloped(_timed_record("stub", 1), 50.0, reached=False),
    )
    arguments: dict[str, Any] = {"scaling_states": {"ID": scaling_state()}, "state_fields": ("T",), "styles": _STYLES}
    figure = transient.plot_error_over_physical_time({"ID": records}, **arguments, time_axis="phase")
    line, count = figure.axes[0].lines[0], figure.axes[-1]
    np.testing.assert_allclose(np.asarray(line.get_xdata(), dtype=np.float64), analysis.ui.time.PHASE_GRID)
    np.testing.assert_allclose(
        np.asarray(line.get_ydata(), dtype=np.float64),
        np.sqrt(_PHASE_STATES[3] ** 2 + _PHASE_STATES[5] ** 2 + _PHASE_STATES[11] ** 2 / 2),
        atol=1e-12,
    )
    np.testing.assert_array_equal(count.lines[0].get_ydata(), 3)
    assert (count.get_xlabel(), count.get_ylabel()) == ("τ = t / t_end [-]", "n(τ)")
    assert "t_end 4-20 h, median 8 h; 3 reached, 2 censored not pooled" in _figure_note(figure)
    with pytest.raises(ValueError, match="time_axis"):
        transient.plot_error_over_physical_time({"ID": records}, **arguments, time_axis=cast("Any", "tau"))


def test_relative_norms_over_phase_pool_each_reached_case_at_its_nearest_state_with_equal_material_weight(tmp_path: Path) -> None:
    """
    Lentil cases of 2 h and 4 h and a chickpea case of 8 h enter all 20 phase points; a censored lentil case is only counted.

    The relative L2 grows from 0 at the origin by 0.01 (lentil) and 0.005 (chickpea) per hour, so each point is the mean of the
    lentil mean and the chickpea value at the stored states each case resolves. In hours the 8 h case stands alone after 4 h.
    """
    records = []
    cases = (("a", "lentil", 3, 0.01), ("b", "lentil", 5, 0.01), ("c", "chickpea", 9, 0.005), ("cut", "lentil", 3, 1.0))
    for case_id, material, length, rate in cases:
        record = sequence_record("autonomous_full", "full", case_id=case_id, length=length)
        record.reference_states = np.full_like(record.reference_states, 300.0)
        records.append(_sloped(record, 300.0 * rate, material=material, reached=case_id != "cut"))
    evaluation = session.TransientEvaluationSession({"id": production_frame(tuple(records), artifact_root=str(tmp_path / "artifact"))})
    hours = evaluation.relative_norm_curve("id").rows.query("metric_id == 'physical_relative_l2_T'")
    assert list(hours.query("physical_time > 4")["cases"]) == [1] * 4
    curve = evaluation.relative_norm_curve("id", time_axis="phase")
    phase = curve.rows.query("metric_id == 'physical_relative_l2_T'")
    np.testing.assert_allclose(phase["phase"], analysis.ui.time.PHASE_GRID)
    lentil = 0.01 * (_PHASE_STATES[3] + _PHASE_STATES[5]) / 2
    np.testing.assert_allclose(phase["value"], (lentil + 0.005 * _PHASE_STATES[9]) / 2, atol=1e-12)
    assert set(phase["cases"]) == set(phase["supported_cases"]) == {3}
    assert curve.metadata.phase_label == "t_end 2-8 h, median 4 h; 3 reached, 1 censored not pooled"
    figure = analysis.evaluation.plots.transient.plot_relative_norms_over_time({"id": curve}, styles=evaluation.series_styles())
    fields = len(analysis.evaluation.transient_artifact.STATE_ORDER)
    strip = figure.axes[fields]  # the supported cases stand in their own strip under the norm row
    assert (strip.get_xlabel(), strip.get_ylabel()) == ("τ = t / t_end [-]", "n(τ)")
    np.testing.assert_array_equal(strip.get_lines()[0].get_ydata(), [3] * len(analysis.ui.time.PHASE_GRID))


def test_aggregate_maps_and_parity_at_a_phase_take_each_reached_case_at_its_nearest_state() -> None:
    """
    Maps and parity at a phase take each reached case at its nearest stored state, and the note counts the pooled cases.

    At τ = 0.5 a 4 h case gives its 2 h state (error 2 K) and a 20 h case its 10 h state (10 K): the mean map is 6 K and the
    parity points lie 2 K and 10 K above the reference. At τ = 0.25 the ties take the 4 h case's origin (0 K) and the 20 h
    case's 4 h state (4 K). A censored case of 100 K per hour is only counted.
    """
    transient = analysis.evaluation.plots.transient
    records = (_sloped(_timed_record("short", 3), 1.0), _sloped(_timed_record("long", 11), 1.0))
    records += (_sloped(_timed_record("cut", 6), 100.0, reached=False),)
    for phase, mean, hours in ((0.5, 6.0, "2-10"), (0.25, 2.0, "0-4")):
        figure = transient.plot_aggregate_error_maps({"ID": records}, state_fields=("T",), phase=phase, statistic="mean")
        np.testing.assert_allclose(cast("Any", figure.axes[0].collections[0].get_array()), mean)
        footer = figure.texts[-1].get_text()
        assert f"τ = {phase:.2f}: stored t {hours} h" in footer
        assert "2 reached, 1 censored not pooled" in footer
    parity = transient.plot_predicted_vs_reference_channels({"ID": records}, state_fields=("T",), phase=0.5, styles=_STYLES)
    offsets = np.asarray(parity.axes[0].collections[0].get_offsets())
    np.testing.assert_allclose(offsets[:, 1] - offsets[:, 0], [2.0, 10.0])
    with pytest.raises(ValueError, match="exactly one"):
        transient.plot_aggregate_error_maps({"ID": records}, state_fields=("T",), physical_time=2.0, phase=0.5, statistic="mean")


def test_the_trajectory_over_phase_draws_only_the_targets_of_the_pooled_cases() -> None:
    """A censored case with its own target adds a target line in hours, none over the phase; with no pooled case, no target at all."""
    transient = analysis.evaluation.plots.transient
    censored = _reached(_timed_record("cut", 6, target=0.2), reached=False)
    series = {"ID": (_reached(_timed_record("a", 3)), _reached(_timed_record("b", 11)), censored)}
    for shown, time_axis, expected in (
        (series, "hours", [12.0, 20.0]),
        (series, "phase", [12.0]),
        ({"ID": (censored,)}, "phase", []),
    ):
        figure = transient.plot_state_trajectory_summary(shown, state_fields=("w_gr",), styles=_STYLES, time_axis=cast("Any", time_axis))
        levels = {float(np.asarray(line.get_ydata())[0]) for axis in figure.axes for line in axis.get_lines() if line.get_linestyle() == ":"}
        assert sorted(levels) == pytest.approx(expected)
        plt.close(figure)


def test_error_over_time_refuses_a_record_without_a_time_after_its_origin_instead_of_dropping_it() -> None:
    """A reached one-point record beside longer ones would silently leave the cohort: refused in hours, and over the phase too."""
    transient = analysis.evaluation.plots.transient
    single = _reached(_timed_record("single", 1))
    for time_axis, refusal in (("hours", "after its origin"), ("phase", "no drying phase")):
        with pytest.raises(ValueError, match=refusal):
            transient.plot_error_over_physical_time(
                {"ID": (single, _timed_record("long", 20))},
                scaling_states={"ID": scaling_state()},
                state_fields=("T",),
                styles=_STYLES,
                time_axis=cast("Any", time_axis),
            )


def test_a_run_keeps_its_shade_in_every_view_of_a_comparison_of_two_runs_also_where_only_one_has_evidence(tmp_path: Path) -> None:
    """
    Two FNO runs of one comparison (06) get the two FNO shades by checkpoint in the record, summary and relative-norm views.

    Only A has rolling-origin records, so the horizon view shows A alone, still in its FNO shade. The session frames carry each
    run's model kind; the run names sort the other way round than the checkpoints and must not matter.
    """
    transient = analysis.evaluation.plots.transient
    semantics = analysis.presentation.visual_semantics
    frames = {}
    for name, run_name, checkpoint in (("A ID", "z-run", "a" * 64), ("B ID", "a-run", "b" * 64)):
        # Chickpea: its material colour differs from both FNO shades, so a single-run style would show (lentil's is the FNO hue).
        modes = (("autonomous_full", "full"), ("rolling_origin", 2))[: 2 if name == "A ID" else 1]
        records = tuple(sequence_record(mode, horizon, material_family="chickpea") for mode, horizon in modes)
        records[0].target.update(reference_time_to_target=2.0)
        for record in records:
            record.identity["checkpoint_identity"] = {"best_checkpoint_sha256": checkpoint}
        frames[name] = production_frame(records, artifact_root=str(tmp_path / name))
        frames[name] = _with_branch(frames[name], "run", name=run_name, best_checkpoint_sha256=checkpoint)
    evaluation = session.TransientEvaluationSession(frames)
    summary, cases, styles = evaluation.dataset_dataframe(), evaluation.case_dataframe(modes=("autonomous_full",)), evaluation.series_styles()
    assert set(summary["model_kind"]) == set(cases["model_kind"]) == {"fno"}
    accuracy = cases.loc[cases["scope"] == "cumulative"]
    reports = {name: evaluation.timing_report(name) for name in frames}
    targets = {name: evaluation.full_autonomous_summaries(name) for name in frames}
    curves = {name: evaluation.relative_norm_curve(name) for name in frames}
    rollouts = {name: evaluation.full_autonomous_records(name) for name in frames}
    over_time = transient.plot_error_over_physical_time(
        rollouts, scaling_states={name: evaluation.scaling_state(name) for name in frames}, state_fields=("T",), styles=styles
    )
    shades = [to_hex(semantics.architecture_shade("fno", index, 2)) for index in range(2)]  # A's checkpoint sorts first
    views = {
        "target": (transient.plot_target_time(targets, styles=styles), "collections", shades),
        "channel": (transient.plot_channel_error(summary, state_fields=("T",), styles=styles), "patches", shades),
        "distribution": (transient.plot_error_distributions(cases, state_fields=("T",), styles=styles), "collections", shades),  # one case: a point
        "horizon": (transient.plot_horizon_error(summary, styles=styles, steps=_evaluated_steps(evaluation)), "lines", shades[:1]),
        "endpoint": (transient.plot_endpoint_vs_cumulative(summary, styles=styles), "collections", shades),
        "runtime": (transient.plot_accuracy_runtime_comparison(accuracy, reports, styles=styles), "collections", shades),
        "relative norms": (transient.plot_relative_norms_over_time(curves, styles=styles), "lines", shades),
        "error over time": (over_time, "lines", shades),
    }

    def colour(artist: Any) -> str:
        face = artist.get_facecolor() if hasattr(artist, "get_facecolor") else artist.get_color()  # a line has no face
        return to_hex(face[0] if np.ndim(face) == 2 else face)  # a collection holds one face colour per point

    for view, (figure, artists, expected) in views.items():
        assert list(dict.fromkeys(colour(artist) for artist in getattr(figure.axes[0], artists))) == expected, view


def test_the_series_of_one_run_take_their_material_colour_and_show_their_role_as_line_style_and_hatch() -> None:
    """One checkpoint: lentil and chickpea in their colours, the parameter-OOD series dashed as a curve and hatched as a bar."""
    transient = analysis.evaluation.plots.transient
    lentil_colour, chickpea_colour = (to_hex(analysis.presentation.visual_semantics.material_color(name)) for name in ("lentil", "chickpea"))
    lentil, chickpea = _timed_record("a", 20), _timed_record("b", 20)
    chickpea.identity = {**chickpea.identity, "material_family": "chickpea", "dataset_role": "parameter_ood"}
    figure = transient.plot_state_trajectory_summary({"Lentil": (lentil,), "Chickpea": (chickpea,)}, state_fields=("T",), styles=_STYLES)
    looks = {line.get_label(): (to_hex(line.get_color()), line.get_linestyle()) for line in figure.axes[0].get_lines()}
    assert looks["Lentil · Prediction"] == (lentil_colour, "-")
    assert looks["Chickpea · Prediction"] == looks["Chickpea · Reference"] == (chickpea_colour, "--")
    errors = {"normalized_rmse_T": 0.2, "normalized_drying_group_macro_rmse": 0.1}
    rows = _summary_rows(("M ID", "lentil", "m", "fno"), ("M OOD", "chickpea", "m", "fno"), **errors)
    rows.loc[rows["frame"] == "M OOD", "dataset_role"] = "parameter_ood"
    bars = transient.plot_channel_error(rows, state_fields=("T",), styles=_table_styles(rows)).axes[0].patches
    assert [(to_hex(bar.get_facecolor()), bar.get_hatch() or "") for bar in bars] == [(lentil_colour, ""), (chickpea_colour, "//")]


def _paired_timing_report(seconds: Sequence[float]) -> Any:
    """Return a timing report of one case per reference duration, each against a 0.01 s model call."""
    transient_timing = analysis.evaluation.transient_timing
    cases = tuple(
        transient_timing.TransientTimingCase(
            case_id=f"c{index}",
            repetitions={"comsol_transient_drying_seconds": (value,), "drying_no_rollout_model_seconds": (0.01,)},
            device="cpu",
            precision="float32",
            pt_payload_identity="a" * 64,
            warmup_passes=1,
            solver_hostname="solver-node",
            solver_requested_cores=8,
        )
        for index, value in enumerate(seconds)
    )
    return transient_timing.build_transient_timing_report(cases)


def test_duration_ratios_are_points_at_the_median_with_the_10th_to_90th_percentile_of_the_paired_case_ratios() -> None:
    """
    Five paired cases give one point at the median of their ratios with a P10-P90 whisker; formulas without pairs say so.

    The note gives the ratio of the summed durations, 10.9 s / 0.05 s, not the median of 110.
    """
    seconds = (0.3, 0.5, 1.1, 2.0, 7.0)
    figure = analysis.evaluation.plots.transient.plot_timing_speedups(_paired_timing_report(seconds), role="id")
    axis = figure.axes[0]
    ratios = np.asarray(seconds) / 0.01
    assert not axis.patches
    (whisker,) = axis.containers
    assert isinstance(whisker, ErrorbarContainer)
    data_line, _caps, (bar_lines,) = whisker.lines
    assert data_line is not None
    np.testing.assert_allclose(np.asarray(data_line.get_xdata(), dtype=np.float64), [np.median(ratios)])
    (segment,) = bar_lines.get_segments()
    np.testing.assert_allclose(sorted(segment[:, 0]), np.quantile(ratios, (0.1, 0.9)))
    assert axis.get_xscale() == "log"
    assert [text.get_text() for text in axis.texts] == ["no paired case"] * 8  # every other ratio of the surrogates and the classical solver
    assert " · ID cases" in _figure_title(figure)  # the report's role is named in the title
    assert "Drying only solver 218\N{MULTIPLICATION SIGN}" in _figure_note(figure)


def test_partitioned_case_selector_routes_materials_to_owning_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Expose one material-labelled union while retaining exact artifact ownership."""

    def owned_record(material: str, compact_case: str, role: str) -> SimpleNamespace:
        case_id = f"{material}__{compact_case}"
        record = sequence_record("autonomous_full", "full", case_id=case_id, material_family=material, dataset_role=role)
        record.identity["dataset_identity"] = {"artifact_dataset_name": f"dataset_{material}", "source_dataset_id": f"dataset_{material}"}
        record.identity["simulation_identity"] = {"generation_case_id": compact_case, "package_case_id": case_id}
        return record

    held_out = owned_record("kidney_bean", "case_0004", "material_ood")
    held_out.identity["evaluation_assignment"] = {
        "dataset_id": "dataset_kidney_bean",
        "role": "material_ood",
        "relation": "held-out material family",
        "assumptions": ["same schedule"],
    }
    id_records = (owned_record("chickpea", "case_0051", "id"), owned_record("lentil", "case_0010", "id"))
    evaluation = session.TransientEvaluationSession(
        {
            "Model ID": production_frame(id_records, artifact_root=str(tmp_path / "id"), dataset_role="id"),
            "Model Material OOD": production_frame((held_out,), artifact_root=str(tmp_path / "material_ood"), dataset_role="material_ood"),
        }
    )
    routed: list[tuple[str, str]] = []
    original = session.TransientEvaluationSession.record_for_coordinates

    def counted(current: session.TransientEvaluationSession, frame_name: str, case_id: str, **coordinates: Any) -> object:
        routed.append((frame_name, case_id))
        return original(current, frame_name, case_id, **coordinates)

    monkeypatch.setattr(session.TransientEvaluationSession, "record_for_coordinates", counted)
    fields = analysis.evaluation.panel._transient_channel_fields(evaluation)
    # Before any view chose channels, a transient view checks T, phi and w_gr (the owner's default, as in EDA).
    channels = analysis.evaluation.panel._Channels("Channels", fields, None)
    assert set(channels.checks.options) == {"T", "phi", "w_surf", "w_int", "w_gr"}
    assert channels.checks.selected == ("T", "phi", "w_gr")
    with monkeypatch.context() as stubbed:
        stubbed.setattr(analysis.ui.viewers, "render_view", lambda *_args, **_kwargs: True)
        viewer = analysis.evaluation.panel._make_transient_sample_viewer(
            session=evaluation,
            fields=fields,
            comparison=False,
        )
        assert routed[-1] == ("Model ID", "chickpea__case_0051")
        # Each dataset (material and role) lists its own cases; choosing the kidney-bean dataset routes to the owning artifact.
        kidney = next(
            widget
            for widget in _widget_tree(viewer.widget)
            if isinstance(widget, widgets.ToggleButton) and widget.description == "Kidney bean, Material OOD"
        )
        kidney.value = True
        assert routed[-1] == ("Model Material OOD", "kidney_bean__case_0004")

    inventory = evaluation.partitioned_case_inventory()
    assert tuple(entry.dataset_role for entry in inventory) == ("id", "id", "material_ood")
    assert inventory[-1].evaluation_assignment is not None
    assert inventory[-1].evaluation_assignment["role"] == "material_ood"
    assert tuple(entry.artifact_root for entry in inventory) == (
        (tmp_path / "id").resolve(),
        (tmp_path / "id").resolve(),
        (tmp_path / "material_ood").resolve(),
    )
    aggregate = evaluation.dataset_dataframe(modes=("autonomous_full",))
    owners = {tuple(row) for row in aggregate[["material_family", "dataset_role", "artifact_root"]].itertuples(index=False, name=None)}
    roots = {role: str((tmp_path / role).resolve()) for role in ("id", "material_ood")}
    assert owners == {("chickpea", "id", roots["id"]), ("lentil", "id", roots["id"]), ("kidney_bean", "material_ood", roots["material_ood"])}

    routed.clear()
    aggregate_view = analysis.evaluation.panel._make_transient_aggregate_viewer(
        session=evaluation, fields=fields, plot_kind="mean_error", comparison=False
    )
    assert routed == [("Model ID", "chickpea__case_0051"), ("Model ID", "lentil__case_0010"), ("Model Material OOD", "kidney_bean__case_0004")]
    printed = _shown_text(aggregate_view)
    assert all(f"{label}: n(t)=1" in printed for label in ("Chickpea, ID", "Lentil, ID", "Kidney bean, Material OOD"))
    evaluation.close()
    plt.close("all")


def _shared_state(tmp_path: Path) -> Any:
    """Return a real selection state over runs ``a`` and ``b`` of one transient experiment, shared by their panels as in the workspace."""
    paths = tuple((tmp_path / name).resolve() for name in ("a", "b"))
    runs = tuple(SimpleNamespace(run_dir=path, key=str(path), evaluation_step=None) for path in paths)
    group = analysis.evaluation.run_discovery.EvaluationRunGroup("a" * 64, "runs", "transient_drying", cast("Any", runs))
    catalog = analysis.evaluation.run_discovery.EvaluationRunCatalog(cast("Any", runs), (group,), (), {}, {}, {}, {})
    return analysis.evaluation.selection.EvaluationSelectionState(catalog, comparison=False)


def _snapshot(evaluation: session.TransientEvaluationSession, state: Any) -> tuple[analysis.ui.panel.ViewPanel, widgets.FloatText]:
    """Open the mean error maps, a snapshot view, on the shared ``state`` and return the view and its time field."""
    fields = analysis.evaluation.panel._transient_channel_fields(evaluation)
    view = analysis.evaluation.panel._make_transient_aggregate_viewer(
        session=evaluation, fields=fields, plot_kind="mean_error", comparison=False, selection_state=state
    )
    time = next(widget for widget in _widget_tree(view.widget) if isinstance(widget, widgets.FloatText) and widget.description == "Time [h]")
    return view, time


def test_the_snapshot_defaults_to_the_latest_time_every_shown_case_still_stores() -> None:
    """A 4 h and a 1 h lentil case beside a 2 h chickpea case open on 1 h, where every case has a state, not where most materials do."""
    records = (
        SimpleNamespace(identity={"material_family": "lentil"}, physical_times=(0.0, 1.0, 2.0, 3.0, 4.0)),
        SimpleNamespace(identity={"material_family": "lentil"}, physical_times=(0.0, 1.0)),
        SimpleNamespace(identity={"material_family": "chickpea"}, physical_times=(0.0, 1.0, 2.0)),
    )
    assert evaluation_panel._coverage_time({"lentil": records[:2], "chickpea": records[2:]}) == 1.0
    with pytest.raises(ValueError, match="share no stored time"):
        evaluation_panel._coverage_time({"disjoint": (SimpleNamespace(physical_times=(1.0,)), SimpleNamespace(physical_times=(2.0,)))})


def test_a_chosen_snapshot_time_opens_the_other_views_of_its_run_but_never_another_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run change opens a new session, whose views open on their own default even where they store the time chosen before."""
    monkeypatch.setattr(analysis.ui.viewers, "render_view", lambda *_args, **_kwargs: True)
    state = _shared_state(tmp_path)
    first = _transient_evaluation(tmp_path / "a", sequence_record("autonomous_full", "full", case_id="one", length=5))
    second = _transient_evaluation(
        tmp_path / "b",
        sequence_record("autonomous_full", "full", case_id="long", length=5),
        sequence_record("autonomous_full", "full", case_id="short", material_family="chickpea"),
    )
    _view, chosen = _snapshot(first, state)
    assert chosen.value == 4.0  # one lentil case opens on its last stored time
    chosen.value = 1.0
    assert _snapshot(first, state)[1].value == 1.0  # another view of the same run
    state.select_experiment("a" * 64, keys=(str((tmp_path / "b").resolve()),))  # the workspace's run change, which opens a new session
    assert _snapshot(second, state)[1].value == 2.0  # the latest time both cases store, though the long case stores later ones
    first.close()
    second.close()


def test_a_time_chosen_without_a_shared_selection_stays_when_the_case_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The session alone shares a chosen time: a sample view without a selection state shows the next case at 2 h, not at its last time."""
    monkeypatch.setattr(analysis.ui.viewers, "render_view", lambda *_args, **_kwargs: True)
    evaluation = _transient_evaluation(tmp_path, *(sequence_record("autonomous_full", "full", case_id=name, length=5) for name in ("a", "b")))
    fields = analysis.evaluation.panel._transient_channel_fields(evaluation)
    tree = _widget_tree(analysis.evaluation.panel._make_transient_sample_viewer(session=evaluation, fields=fields, comparison=False).widget)
    time = next(widget for widget in tree if isinstance(widget, widgets.FloatText) and widget.description == "Time [h]")
    case = next(widget for widget in tree if isinstance(widget, widgets.IntText) and widget.description == "Case")
    time.value = 2.0
    case.value = 2
    assert time.value == 2.0
    evaluation.close()


def test_a_snapshot_view_opened_on_a_cleared_selection_says_so_and_binds_its_time_once_records_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A view on a cleared selection shows the empty-selection message without a time; choosing a dataset binds it, emptying clears it again."""
    monkeypatch.setattr(analysis.ui.viewers, "render_view", lambda *_args, **_kwargs: True)
    state = _shared_state(tmp_path)
    evaluation = _transient_evaluation(tmp_path, sequence_record("autonomous_full", "full", case_id="one", length=5))
    state.select_datasets((), pooled=False)
    view, time = _snapshot(evaluation, state)
    navigator = next(box for box in _widget_tree(view.widget) if isinstance(box, widgets.HBox) and time in box.children)
    assert analysis.ui.viewers.EMPTY_SELECTION_MESSAGE in _shown_text(view)
    assert navigator.layout.display == "none"
    assert view.status.text == ""
    lentil = next(widget for widget in _widget_tree(view.widget) if isinstance(widget, widgets.Checkbox) and widget.description == "Lentil, ID")
    lentil.value = True
    assert navigator.layout.display is None
    assert time.value == 4.0
    assert "4 h" in view.status.text
    lentil.value = False
    assert analysis.ui.viewers.EMPTY_SELECTION_MESSAGE in _shown_text(view)
    assert view.status.text == ""
    evaluation.close()


def test_a_snapshot_view_on_the_drying_phase_shows_no_time_and_reports_it_again_back_on_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The phase clock hides the time navigator and its time note; switched back to hours, the navigator reports its time again."""
    monkeypatch.setattr(analysis.ui.viewers, "render_view", lambda *_args, **_kwargs: True)
    evaluation = _transient_evaluation(tmp_path, sequence_record("autonomous_full", "full", case_id="one", length=5))
    view, time = _snapshot(evaluation, _shared_state(tmp_path))
    clock = next(widget for widget in _widget_tree(view.widget) if isinstance(widget, widgets.ToggleButtons) and widget.value == "hours")
    note = f"{time.value:g} h"
    assert note in view.status.text
    clock.value = "phase"
    assert note not in view.status.text
    clock.value = "hours"
    assert note in view.status.text
    evaluation.close()


@pytest.mark.usefixtures("unencoded_figures")
def test_titles_name_only_an_explicit_run_label_given_per_frame_and_a_mapping_must_cover_the_frames(tmp_path: Path) -> None:
    """
    Case and aggregate titles end with the explicit label of the frame's run; an alias or no mapping names none; a bad mapping is refused.

    The rendered case title ends with the label, after its time: «… · t = 2 h (FNO · B · seed 9)».
    """
    panel = analysis.evaluation.panel
    frame = production_frame((sequence_record("autonomous_full", "full"),), artifact_root=str(tmp_path / "artifact"))
    evaluation = session.TransientEvaluationSession({"FNO ID": frame})
    fields = panel._transient_channel_fields(evaluation)
    cases = (
        (None, False),
        ({"FNO ID": panel.FrameRun("FNO", named=False)}, False),  # a storage alias is never named
        ({"FNO ID": panel.FrameRun("FNO · B · seed 9", named=True)}, True),
    )
    for frame_runs, named in cases:
        export_state: dict[str, Any] = {}
        panel._make_transient_sample_viewer(session=evaluation, fields=fields, comparison=False, export_state=export_state, frame_runs=frame_runs)
        registry = panel._build_transient_sections(
            session=evaluation,
            comparison=False,
            selection_state=None,
            training_histories=dict,
            frame_runs=frame_runs,
        )
        assert export_state["fig"].get_suptitle().endswith(" h (FNO · B · seed 9)") is named
        metrics_state: dict[str, Any] = {}
        {title: factory for title, factory, _stem in registry["global_error"][0]}["Global error metrics"](export_state=metrics_state)
        figure = metrics_state["fig"]  # the view's first draw follows the value-axis rule
        texts = [text.get_text() for text in figure.findobj(Text)]
        assert any(text.endswith("(FNO · B · seed 9)") for text in texts) is named
        plt.close("all")
    for frame_runs in ({"FNO ID": panel.FrameRun(" ", named=True)}, {"FNO MATERIAL_OOD": panel.FrameRun("FNO", named=True)}):
        with pytest.raises(ValueError, match="Frame runs"):
            panel.build_transient_panel(session=evaluation, training_histories=dict, frame_runs=frame_runs)
    evaluation.close()
    plt.close("all")


@pytest.mark.usefixtures("unencoded_figures")
def test_the_subtitle_of_a_panel_stands_under_the_title_of_every_figure_it_draws_also_when_a_control_redraws_it(tmp_path: Path) -> None:
    """The shared facets set on a panel lead the note of a view's figure, again after its own control redraws it, and a map's scale note."""
    panel = analysis.evaluation.panel
    frame = production_frame((sequence_record("autonomous_full", "full"),), artifact_root=str(tmp_path / "artifact"))
    evaluation = session.TransientEvaluationSession({"FNO ID": frame})
    built = panel.build_transient_panel(session=evaluation, training_histories=dict)
    panel.set_figure_subtitle(built, "A1 · seed 9")
    lazy = panel._LAZY_PANELS[built]
    entries = {title.split(". ", 1)[1]: factory for section in lazy.sections for title, factory, _name in section.entries}
    view = entries["Global error metrics"](export_state=lazy.export_state)
    assert lazy.export_state is not None
    assert _figure_note(lazy.export_state["fig"]).startswith("A1 · seed 9")
    choice = next(widget for widget in _widget_tree(view.widget) if isinstance(widget, widgets.ToggleButtons))
    choice.value = "log"  # a render of the view's own, outside the entry's first draw
    assert _figure_note(lazy.export_state["fig"]).startswith("A1 · seed 9")

    subtitle = "A1 · seed 9\nFNO: k-16\nRNO: k-4"  # the shared line and the run key, each on a line of its own above the scale text
    with analysis.ui.figure_layout.figure_subtitle(subtitle):
        maps = analysis.evaluation.plots.transient.plot_aggregate_error_maps(
            {"One": (sequence_record("autonomous_full", "full"),)}, state_fields=("T",), physical_time=1.0, statistic="std"
        )
    assert any(text.get_text().startswith(f"{subtitle}\nColour scales") for text in maps.texts)
    panel.close_panel(built)
    evaluation.close()


@pytest.mark.usefixtures("unencoded_figures")
def test_a_comparison_title_names_every_compared_run_and_a_note_names_the_run_without_evidence(tmp_path: Path) -> None:
    """
    B pairs no timing case, has no rolling origin and no predicted target: those titles still end with «(A vs B)».

    B has no point and no legend entry in these figures, so each note names B's gap, that of the target beside its censored reference.
    """
    frames = {}
    for name, checkpoint, case_id in (("A ID", "a" * 64, "case"), ("B ID", "b" * 64, "other")):  # only «case» has timing evidence
        modes = (("autonomous_full", "full"), ("rolling_origin", 2))[: 2 if name == "A ID" else 1]
        records = tuple(sequence_record(mode, horizon, case_id=case_id) for mode, horizon in modes)
        records[0].target.update(predicted_available=name == "A ID")
        for record in records:
            record.identity["checkpoint_identity"] = {"best_checkpoint_sha256": checkpoint}
        frames[name] = production_frame(records, artifact_root=str(tmp_path / name))
        frames[name] = _with_branch(frames[name], "run", best_checkpoint_sha256=checkpoint)
    evaluation = session.TransientEvaluationSession(frames)
    registry = evaluation_panel._build_transient_sections(
        session=evaluation,
        comparison=True,
        selection_state=None,
        training_histories=dict,
        frame_runs={name: evaluation_panel.FrameRun(name.removesuffix(" ID"), named=True) for name in frames},
    )
    entries = {title: factory for section_entries, _name in registry.values() for title, factory, _stem in section_entries}
    runtime: dict[str, Any] = {}
    entries["Accuracy vs measured runtime"](export_state=runtime)
    ratios: dict[str, Any] = {}
    ratio_view = entries["Boundary-specific duration ratios"](export_state=ratios)
    # the ratio view draws one run and names its role; its figure and its status list every other selected run by its label
    # and role, never by its frame, with its paired ratios
    others = "Other selected runs and roles: B · ID (1 of 9 ratios paired)"
    assert _figure_title(ratios["fig"]) == "Boundary-specific duration ratios · ID cases (A)"
    assert others in _figure_note(ratios["fig"])
    assert ratio_view.status.text.endswith(f" {others}.")
    figures = {  # the runtime and target notes name the run and its role, never the frame token
        "B · ID: no paired accuracy and runtime evidence": runtime["fig"],
        "B ID: no finite rolling-origin error": entries["Error vs rollout horizon"](),
        "B · ID: paired reached 0, reference censored 1, prediction censored 0, unavailable 1": entries["Final-state drying summary"](),
    }
    try:
        for note, figure in figures.items():
            assert _figure_title(figure).endswith(" (A vs B)"), note
            assert any(note in " ".join(text.get_text().split()) for text in figure.findobj(Text)), note
    finally:
        plt.close("all")
        evaluation.close()


def test_a_compared_run_with_rows_but_no_finite_error_stays_named_and_the_note_says_so() -> None:
    """B's row holds no finite error, as a non-finite rollout leaves it: it shows no bar, the title names it, the note says why."""
    errors = {"normalized_rmse_T": 0.2, "normalized_drying_group_macro_rmse": 0.1}
    summary = _summary_rows(("A ID", "lentil", "a", "fno"), ("B ID", "lentil", "b", "fno"), **errors)
    summary.loc[summary["frame"] == "B ID", "normalized_rmse_T"] = np.nan
    figure = analysis.evaluation.plots.transient.plot_channel_error(summary, styles=_table_styles(summary), models=("A", "B"), state_fields=("T",))
    assert _figure_title(figure).endswith(" (A vs B)")
    assert any("B ID: no finite full-rollout error" in " ".join(text.get_text().split()) for text in figure.findobj(Text))


def _two_run_session(tmp_path: Path, **identity: Any) -> session.TransientEvaluationSession:
    """Open the comparison of two FNO runs «A ID» and «B ID», each with the one case «case», channel counts and ``identity`` in their identity."""
    frames = {}
    for index, (name, checkpoint) in enumerate((("A ID", "a" * 64), ("B ID", "b" * 64))):
        record = sequence_record("autonomous_full", "full")
        parameters = {"hidden_channels": 8, "in_channels": 12, "out_channels": 4}
        record.identity.update(checkpoint_identity={"best_checkpoint_sha256": checkpoint}, model_parameters=parameters, **identity)
        frames[name] = production_frame((record,), artifact_root=str(tmp_path / name))
        frames[name] = _with_branch(frames[name], "run", best_checkpoint_sha256=checkpoint)
        frames[name] = _with_summary(frames[name], ended_at=f"2026-11-11T0{index}:00:00+00:00")
    return session.TransientEvaluationSession(frames)


def test_two_runs_given_one_label_keep_their_own_series_and_configuration_rows(tmp_path: Path) -> None:
    """Two runs given the same label stay two runs: the compared dataset draws two series and the configuration has two rows, labels unique."""
    evaluation = _two_run_session(tmp_path)
    runs = {name: evaluation_panel.FrameRun("FNO", named=True) for name in evaluation.frame_names}
    inventory = dataset_cuts.transient_inventory(evaluation, refused={})
    choices = analysis.presentation.dataset_selection.resolve_choices(inventory, [item.key for item in inventory.items], pooled=False)
    try:
        series = evaluation_panel._transient_series(
            evaluation, dataset_cuts.transient_contexts(evaluation, choices), limit=1, comparison=True, frame_runs=runs
        )
        table = evaluation_panel._transient_architecture_table(evaluation, runs)
        assert len(series) == 2
        assert len(table) == 2
        assert len(set(table.index)) == 2
        assert all(label.startswith("FNO") for label in table.index)  # the shared label, each made unique by its run
    finally:
        evaluation.close()


def test_the_transient_configuration_reads_the_channel_counts_and_the_stage_from_the_record_identity(tmp_path: Path) -> None:
    """The channel counts stand beside the architecture values; without a saved run config the stage comes from the stage identity, upper case."""
    evaluation = _two_run_session(tmp_path, stage_identity={"stage": "b", "comparison_arm": "b"})
    table = evaluation_panel._transient_architecture_table(evaluation)
    evaluation.close()
    assert set(table["Data · Input channels"]) == {12}
    assert set(table["Data · Output channels"]) == {4}
    assert set(table["Architecture · Hidden channels"]) == {8}
    assert set(table["Stage"]) == {"B"}


@pytest.mark.usefixtures("unencoded_figures")
def test_outlier_field_view_ranks_the_cases_of_the_chosen_dataset(
    tmp_path: Path,
) -> None:
    """The worst cases of another dataset never leave the chosen one empty, and a case shows at the time of its largest error."""
    lentil = (
        sequence_record("autonomous_full", "full", case_id=f"lentil-{index}", material_family="lentil", offset=2.0 + index)
        for index in range(analysis.evaluation.panel._OUTLIER_COUNT)
    )
    records = (sequence_record("autonomous_full", "full", case_id="chickpea-mild", material_family="chickpea", offset=1.0), *lentil)
    records[-1].predicted_states[1] += 10.0  # the worst lentil case errs most at 1 h, not at its last time, 2 h
    evaluation = session.TransientEvaluationSession({"id": production_frame(records, artifact_root=str(tmp_path / "artifact"))})
    fields = analysis.evaluation.panel._transient_channel_fields(evaluation)
    state: dict[str, Any] = {}
    viewer = analysis.evaluation.panel._make_transient_sample_viewer(
        session=evaluation, fields=fields, comparison=False, outlier=True, export_state=state
    )
    # One-of datasets start on the first inventory item (Chickpea, ID), while every case of a ranking over both is a lentil case.
    assert "chickpea-mild" in viewer.status.text
    # Choosing lentil ranks again: its worst case comes first, not its first case in inventory order.
    lentil_choice = next(
        widget for widget in _widget_tree(viewer.widget) if isinstance(widget, widgets.ToggleButton) and widget.description == "Lentil, ID"
    )
    lentil_choice.value = True
    assert f"lentil-{analysis.evaluation.panel._OUTLIER_COUNT - 1}" in viewer.status.text
    np.testing.assert_allclose(state["fig"].axes[2].collections[0].get_array(), records[-1].predicted_states[1, 0])  # T error at 1 h, reference 0 K
    evaluation.close()
    plt.close("all")


@pytest.mark.usefixtures("unencoded_figures")
def test_a_comparison_opens_the_aggregate_scope_and_relative_norm_views_on_every_dataset_like_one_model(
    tmp_path: Path,
) -> None:
    """
    Comparison or not, the aggregate, scope and relative-norm views open on every dataset: checkboxes, all checked, all drawn.

    Runs A and B each hold a chickpea and a lentil case. Compared, the map headers, the predicted trajectories, the errors over
    time, each by its frame's scaler, and the norm curves name each run on each dataset; run A alone names each dataset.
    """
    datasets = {"Chickpea, ID", "Lentil, ID"}

    def dataset_widgets(view: analysis.ui.panel.ViewPanel) -> list[Any]:
        return [widget for widget in _widget_tree(view.widget) if getattr(widget, "description", None) in datasets]

    for comparison, runs in ((True, ("A", "B")), (False, ("A",))):
        frames = {}
        for run in runs:
            records = tuple(
                sequence_record("autonomous_full", "full", case_id=material, material_family=material) for material in ("chickpea", "lentil")
            )
            for record in records:
                record.identity["checkpoint_identity"] = {"best_checkpoint_sha256": run.lower() * 64}
            frames[f"{run} ID"] = production_frame(records, artifact_root=str(tmp_path / f"{run}-{comparison}"))
            frames[f"{run} ID"] = _with_branch(frames[f"{run} ID"], "run", best_checkpoint_sha256=run.lower() * 64)
        evaluation = session.TransientEvaluationSession(frames)
        fields = analysis.evaluation.panel._transient_channel_fields(evaluation)
        frame_runs = {name: evaluation_panel.FrameRun(name.removesuffix(" ID"), named=True) for name in frames}
        states: tuple[dict[str, Any], ...] = ({}, {}, {}, {})
        views = (
            evaluation_panel._make_transient_aggregate_viewer(
                session=evaluation, fields=fields, plot_kind="mean_error", comparison=comparison, export_state=states[0], frame_runs=frame_runs
            ),
            *(
                evaluation_panel._make_transient_scope_viewer(
                    session=evaluation, fields=fields, plot_kind=plot_kind, comparison=comparison, export_state=state, frame_runs=frame_runs
                )
                for plot_kind, state in (("trajectory", states[1]), ("error_time", states[2]))
            ),
            evaluation_panel._transient_relative_norm_entry(evaluation, comparison=comparison, selection_state=None, frame_runs=frame_runs)(
                export_state=states[3]
            ),
        )
        shown = {f"{run} · {dataset}" for run in runs for dataset in datasets} if comparison else datasets
        try:
            for view in views:
                offered = dataset_widgets(view)
                assert len(offered) == len(datasets)
                assert all(isinstance(widget, widgets.Checkbox) and widget.value for widget in offered), comparison
            maps, trajectories, errors, norms = (state["fig"] for state in states)
            headers = {axis.get_title().removesuffix(" · n(t) = 1") for axis in maps.axes if axis.get_title().endswith(" · n(t) = 1")}
            assert headers == {label.replace(" · ", "\n", 1) for label in shown}  # a map header puts its run on its own line
            for figure, suffix in ((trajectories, " · Prediction"), (errors, " · material-case RMSE")):
                labels = {str(line.get_label()) for axis in figure.axes for line in axis.get_lines()}
                assert {label.removesuffix(suffix) for label in labels if label.endswith(suffix)} == shown
            assert {line.get_label() for line in norms.axes[0].get_lines() if not line.get_label().startswith("_")} == shown
        finally:
            plt.close("all")
            evaluation.close()


def _horizon_rows(*rows: tuple[str, str, float | str, float, float, int]) -> pd.DataFrame:
    """Return cumulative rolling-origin summary rows of (frame, material, horizon, error, elapsed hours, contributing records)."""
    columns = ("frame", "material_family", "requested_horizon", "normalized_drying_group_macro_rmse", "elapsed_physical_time_median")
    summary = pd.DataFrame.from_records(rows, columns=[*columns, "contributing_record_count"])
    return _with_provenance(summary.assign(mode="rolling_origin", scope="cumulative"))


def test_horizon_error_keeps_every_horizon_in_place_and_breaks_a_line_where_its_series_has_no_case() -> None:
    """
    A has no case at 2 h, B no row at 1 h, no series a case at 4 h, and A's chickpea none at all.

    Both panels break A's line between 1 h and full instead of joining them, the tick of 4 h says that no case stands there, and
    the note lists every series' own gap and names the chickpea instead of dropping it. Rollouts over days read in days.
    """
    nan = math.nan
    summary = _horizon_rows(
        *(("A", "lentil", 1, 0.1, 1.0, 1), ("A", "lentil", 2, nan, nan, 0), ("A", "lentil", 4, nan, nan, 0), ("A", "lentil", "full", 0.3, 3.0, 1)),
        *(("B", "lentil", 2, 0.2, 2.0, 1), ("B", "lentil", 4, nan, nan, 0), ("B", "lentil", "full", 0.4, 4.0, 1)),
        *(("A", "chickpea", horizon, nan, nan, 0) for horizon in (1, 2, 4, "full")),
    )
    figure = analysis.evaluation.plots.transient.plot_horizon_error(summary, styles=_table_styles(summary), steps=_row_steps(summary))
    horizon_axis, elapsed = figure.axes[:2]
    ticks = dict(_horizon_ticks(horizon_axis))
    assert list(ticks) == _HORIZON_TICKS  # the union of both frames' horizons, every fixed horizon in its place
    assert [ticks[horizon] for horizon in ("1", "2", "4", "full")] == [False, False, True, False]
    one, two, full = (_HORIZON_TICKS.index(horizon) for horizon in ("1", "2", "full"))
    gap = [nan] * (full - one - 1)
    lines = {line.get_label(): line for line in horizon_axis.lines}
    # Each series names its run (here its frame key, no run label given), then its material and role from the row, never from the key.
    np.testing.assert_array_equal(lines["A · Lentil, ID — cumulative"].get_xdata(), np.arange(one, full + 1))
    np.testing.assert_array_equal(lines["A · Lentil, ID — cumulative"].get_ydata(), [0.1, *gap, 0.3])
    np.testing.assert_array_equal(lines["B · Lentil, ID — cumulative"].get_xdata(), np.arange(two, full + 1))
    np.testing.assert_array_equal(np.asarray(elapsed.get_lines()[0].get_xdata(), dtype=float), [1.0, *gap, 3.0])
    note = _figure_note(figure)
    assert "no case at horizon 2: A · Lentil, ID" in note
    assert "no case at horizon 1: B · Lentil, ID" in note
    assert "Chickpea, ID: no case at any horizon" in note
    # Full rollouts of 3 and 4 days put the elapsed panel in days: its points as well as its label.
    summary.loc[summary["requested_horizon"] == "full", "elapsed_physical_time_median"] *= 24.0
    days = analysis.evaluation.plots.transient.plot_horizon_error(summary, styles=_table_styles(summary), steps=_row_steps(summary)).axes[1]
    assert days.get_xlabel().endswith("[d]")
    np.testing.assert_allclose(np.asarray(days.get_lines()[0].get_xdata(), dtype=float), [1.0 / 24.0, *gap, 3.0])


def _with_provenance(summary: pd.DataFrame, *, role: str = "id", run: str = "run", model_kind: str = "fno") -> pd.DataFrame:
    """Return hand-made summary rows with the provenance columns a session frame carries: role, run checkpoint, model kind and step."""
    return summary.assign(dataset_role=role, run_name=run, checkpoint_sha256=f"{run}-checkpoint", model_kind=model_kind, time_step_h=_RECORD_STEP_H)


@pytest.mark.usefixtures("unencoded_figures")
def test_the_sample_view_keeps_its_time_over_a_channel_change_and_exports_no_figure_without_a_channel(tmp_path: Path) -> None:
    """The first stored time stays chosen when a channel goes; without any channel no figure is left to export, and an unstored time is refused."""
    record = sequence_record("autonomous_full", "full")
    evaluation = _transient_evaluation(tmp_path, record)
    export_state: dict[str, Any] = {}
    viewer = analysis.evaluation.panel._make_transient_sample_viewer(
        session=evaluation, fields=analysis.evaluation.panel._transient_channel_fields(evaluation), comparison=False, export_state=export_state
    )
    boxes = {box.tooltip: box for box in _children(_children(viewer.rows[1])[0]) if isinstance(box, widgets.Checkbox)}
    time = next(widget for widget in _widget_tree(viewer.widget) if isinstance(widget, widgets.FloatText) and widget.description == "Time [h]")
    time.value = 0.0
    boxes["T"].value = False
    assert time.value == 0.0
    assert isinstance(export_state["fig"], Figure)
    for checkbox in boxes.values():
        checkbox.value = False
    assert export_state["fig"] is None
    evaluation.close()
    with pytest.raises(ValueError, match="unavailable"):
        analysis.evaluation.plots.transient.plot_state_maps(record, physical_time=0.5)


def test_a_b_only_artifact_shows_its_surrogate_error_alone_and_names_why_c_and_d_are_missing(tmp_path: Path) -> None:
    """B against A is the one bar; the note names the scope, the missing upstream error and the reasons of an unavailable C and D."""
    b_only = analysis.artifacts.transient._b_only_pipeline_analysis()
    evaluation = session.TransientEvaluationSession({"id": _with_branch(_production(tmp_path, "b-only"), "evaluation", pipeline_analysis=b_only)})
    (degradation,) = evaluation.pipeline_degradation().values()
    evaluation.close()
    assert (degradation.c_available, degradation.complete_pipeline_error) == (False, None)
    figure = analysis.evaluation.plots.transient.plot_pipeline_degradation((degradation,), role="id", models=("A",))
    (bar,) = figure.axes[0].patches
    assert cast("Any", bar).get_height() == pytest.approx(degradation.drying_surrogate_error)
    reason = analysis.evaluation.plots.transient.unavailable_reason_text(degradation.c_unavailable_reason)
    without_d = "D unavailable (Classical solver runs only with an airflow run)"
    for part in ("ID cases", "Upstream airflow error unavailable", f"C unavailable: {reason}", without_d):
        assert part in _figure_note(figure), part


def test_the_airflow_substitution_panels_share_one_value_scale_and_state_each_distinct_line_once() -> None:
    """Panels of 0.2, 1.5 and 0.4 share one y scale, so heights compare; the shared C reason stands once, each upstream error by its panels."""
    build = analysis.evaluation.transient_comparison.build_airflow_degradation_metrics
    evidence = [
        build(
            metric_id="normalized_drying_group_macro_rmse",
            drying_surrogate_error=value,
            complete_pipeline_error=None,
            airflow_substitution_discrepancy=None,
            upstream_airflow_error=upstream,
            unavailable_reason="compatible_airflow_checkpoint_not_selected",
        )
        for value, upstream in ((0.2, None), (1.5, None), (0.4, 0.25))
    ]
    figure = analysis.evaluation.plots.transient.plot_pipeline_degradation(evidence, labels=("A · ID", "A · Material OOD", "B · ID"))
    assert len({axis.get_ylim() for axis in figure.axes}) == 1
    assert figure.axes[0].get_ylim()[1] > 1.5
    note = _figure_note(figure)
    assert note.count("C unavailable: Compatible airflow checkpoint not selected") == 1  # every panel's, so unnamed
    assert "A · ID, A · Material OOD: upstream airflow error unavailable" in note
    assert "B · ID: upstream airflow error 0.250" in note


def _classical_counts(compared: int, outside: int, failed: int, error: float | None = None) -> dict[str, float | None]:
    """Return the role values of one setting of D."""
    return {"error": error, "case_count": compared, "outside_case_count": outside, "failed_case_count": failed}


def test_d_stands_beside_the_networks_with_its_drying_time_and_a_setting_without_a_compared_case_is_counted_instead_of_drawn() -> None:
    """D/A fast follows B/A, C/A and C/B as a bar; B's and D's tick name the drying-time error and its cases; the accurate setting has no bar."""
    networks = analysis.evaluation.transient_comparison.build_airflow_degradation_metrics(
        metric_id="normalized_drying_group_macro_rmse",
        drying_surrogate_error=0.2,
        complete_pipeline_error=0.3,
        airflow_substitution_discrepancy=0.1,
        upstream_airflow_error=0.02,
    )
    item = replace(
        networks,
        classical={"fast": _classical_counts(2, 0, 1, error=0.05), "accurate": _classical_counts(0, 0, 3)},
        drying_time_errors={"B/A": (2.4, 2), "D/A fast": (0.125, 1)},
    )
    figure = analysis.evaluation.plots.transient.plot_pipeline_degradation([item])
    (axis,) = figure.axes
    assert [cast("Any", bar).get_height() for bar in axis.patches] == [0.2, 0.3, 0.1, 0.05]
    ticks = [" ".join(text.get_text().split()) for text in axis.get_xticklabels()]
    assert [tick[:6] for tick in ticks] == ["B vs A", "C vs A", "C vs B", "D vs A"]
    assert ["drying time" in tick for tick in ticks] == [True, False, False, True]
    assert "2.40 h (n = 2)" in ticks[0]
    assert "0.125 h (n = 1)" in ticks[3]
    note = " ".join(_figure_note(figure).split())
    for part in (
        "D classical solver for airflow and drying",
        "D fast (2 cases compared, 0 solved outside the comparison, 1 failed)",
        "D accurate (0 cases compared, 0 solved outside the comparison, 3 failed)",
    ):
        assert part in note, part
    plt.close(figure)


def test_an_airflow_substitution_view_without_a_run_to_draw_names_every_runs_gap(tmp_path: Path) -> None:
    """Neither run has a finite B/A error: the view stays empty and names each run's gap instead of failing."""
    evaluation = session.TransientEvaluationSession({name: _production(tmp_path, name, offset=np.nan) for name in ("A ID", "B ID")})
    runs = {name: evaluation_panel.FrameRun(name.removesuffix(" ID"), named=True) for name in evaluation.frame_names}
    state: dict[str, Any] = {}
    view = evaluation_panel._make_transient_runtime_viewer(session=evaluation, kind="pipeline", export_state=state, frame_runs=runs)
    assert state.get("fig") is None
    assert all(f"{run} · ID: no finite B/A drying-surrogate error, so no bar" in _shown_text(view) for run in ("A", "B"))
    evaluation.close()


def _map_record() -> SimpleNamespace:
    """Return a 6x6 autonomous record with three times whose states vary in space and time."""
    record = sequence_record("autonomous_full", "full")
    ramp = np.linspace(0.0, 1.0, 36).reshape(6, 6)
    base = np.array([300.0, 0.3, 0.5, 0.6]).reshape(1, 4, 1, 1)
    step = np.array([10.0, 0.1, 0.1, 0.1]).reshape(1, 4, 1, 1)
    spatial = np.array([10.0, 0.1, 0.2, 0.2]).reshape(1, 4, 1, 1)
    reference = base + step * np.arange(3).reshape(3, 1, 1, 1) + spatial * ramp
    record.reference_states = reference.astype(np.float32)
    record.predicted_states = (reference + 0.3 * spatial * (ramp - 0.5)).astype(np.float32)
    record.static_conditioning = np.zeros((7, 6, 6), dtype=np.float32)
    record.static_conditioning[0], record.static_conditioning[1] = np.meshgrid(np.arange(6.0), np.arange(6.0))
    record.static_conditioning[_RHO_CHANNEL] = 700.0 + 100.0 * ramp  # varying, so a bulk value differs from a cell mean
    return record


def test_water_shows_as_wet_basis_percent_with_negative_predicted_water_kept_and_errors_in_percentage_points() -> None:
    """Every water view converts with the domain formula per cell; negative predicted water shows with its sign, counted, never masked or clipped."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    record.predicted_states[1, 2:4, 2:4, 2:4] = -0.1  # negative surface and internal water in four cells at t = 1
    rho = np.asarray(record.static_conditioning[_RHO_CHANNEL], dtype=np.float64)
    grain_reference, grain_prediction = (
        transient._grain_moisture(record, np.asarray(states, dtype=np.float64))[1] for states in (record.reference_states, record.predicted_states)
    )
    assert np.count_nonzero(grain_prediction < 0.0) == 4
    reference_percent = _wet_basis_percent(grain_reference, rho)
    prediction_percent = 100.0 * grain_prediction / (rho + grain_prediction)
    figure = transient.plot_state_maps(record, state_fields=("w_gr",), physical_time=1.0, error_mode="Signed error")
    reference_panel, prediction_panel, error_panel = (cast("Any", figure.axes[column].collections[0].get_array()) for column in range(3))
    np.testing.assert_allclose(reference_panel, reference_percent)
    assert np.ma.count_masked(prediction_panel) == np.ma.count_masked(error_panel) == 0
    np.testing.assert_allclose(prediction_panel, prediction_percent)
    np.testing.assert_allclose(error_panel, prediction_percent - reference_percent)
    assert "4 cells with negative water" in [text.get_text() for text in figure.axes[1].texts]
    assert not [text for text in figure.axes[0].texts if "negative" in text.get_text()]  # the reference holds none
    assert [slot.get_ylabel() for slot in figure.axes[3:]] == ["[%]", "[%]", "[pp]"]
    # The normalized error stays on the stored water and the saved train scale.
    scale = error_diagnostics.transient_reference_scale(scaling_state(), field="w_gr", unit="kg/m^3", dataset_identity="a" * 64)
    assert isinstance(scale, error_diagnostics.ReferenceScale)
    normalized = transient.plot_state_maps(
        record, state_fields=("w_gr",), physical_time=1.0, error_mode=error_diagnostics.NORMALIZED_ABSOLUTE_ERROR, reference_scales={"w_gr": scale}
    )
    normalized_error = np.abs(grain_prediction - grain_reference) / scale.value
    np.testing.assert_allclose(cast("Any", normalized.axes[2].collections[0].get_array()), normalized_error)
    trajectory = transient.plot_state_trajectory_summary({"case": [record]}, state_fields=("w_gr",), styles=_STYLES)
    lines = {line.get_label(): cast("Any", line.get_ydata()) for line in trajectory.axes[0].get_lines()}

    def bulk(water: np.ndarray) -> float:
        return float(100.0 * water.sum() / (rho.sum() + water.sum()))

    # The bulk values take the signed water of every finite cell.
    assert lines["case · Reference"][1] == pytest.approx(bulk(grain_reference))
    assert lines["case · Prediction"][1] == pytest.approx(bulk(grain_prediction))
    difference = cast("Any", trajectory.axes[1].get_lines()[0].get_ydata())
    assert difference[1] == pytest.approx(bulk(grain_prediction) - bulk(grain_reference))
    aggregate = transient.plot_aggregate_error_maps([record], state_fields=("w_gr",), physical_time=1.0, statistic="mean")
    pooled = np.asarray(cast("Any", aggregate.axes[0].collections[0].get_array()))
    np.testing.assert_allclose(pooled, prediction_percent - reference_percent)  # the default mean map is the signed one
    trend = transient.plot_error_vs_target_magnitude({"case": [record]}, state_fields=("w_gr",), styles=_STYLES)
    assert _trend_count("w_gr", 4, "negative water") in _figure_note(trend)


def test_negative_water_never_moves_a_colour_limit_and_takes_the_colour_below_the_scale() -> None:
    """The state and error limits equal those of the same record with these cells non-finite, even just above zero total mass."""
    transient = analysis.evaluation.plots.transient
    records = {name: _map_record() for name in ("negative", "masked")}
    cells = (1, slice(2, 4), 0, slice(0, 2))  # dry bulk density 700 kg/m³ and just above
    records["negative"].predicted_states[cells], records["masked"].predicted_states[cells] = -699.0, np.nan
    common = {"state_fields": ("w_gr",), "error_mode": "Signed error", "lock_scale": False}
    norms = {name: cast("Any", transient.state_map_norms(record, time_indices=(1,), **common))["w_gr"] for name, record in records.items()}
    np.testing.assert_array_equal(norms["negative"].error.boundaries, norms["masked"].error.boundaries)
    assert norms["negative"].state_format == norms["masked"].state_format
    assert norms["negative"].arrows[1] in {"min", "both"}
    images = {name: transient.plot_state_maps(record, physical_time=1.0, **common).axes[1].collections[0] for name, record in records.items()}
    shown, masked = cast("Any", images["negative"]), cast("Any", images["masked"])
    np.testing.assert_array_equal(shown.norm.boundaries, masked.norm.boundaries)
    lowest = float(shown.get_array().min())
    assert lowest < 0.0
    np.testing.assert_allclose(shown.to_rgba(np.array([lowest]))[0], shown.get_cmap().get_under())
    pooled = {
        name: cast("Any", transient.plot_aggregate_error_maps([record], state_fields=("w_gr",), physical_time=1.0, statistic="mean").axes[0])
        for name, record in records.items()
    }
    np.testing.assert_array_equal(pooled["negative"].collections[0].norm.boundaries, pooled["masked"].collections[0].norm.boundaries)


def test_a_prediction_of_negative_water_alone_and_a_cell_without_positive_mass_are_drawn_without_raising() -> None:
    """Wholly negative water keeps its map on the reference's scale; a cell of no positive dry plus water mass is masked and named as such."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    record.predicted_states[1, 2:4] = -1.0
    record.predicted_states[1, 2:4, 0, 0] = -900.0
    figure = transient.plot_state_maps(record, state_fields=("w_gr",), physical_time=1.0, lock_scale=False)
    reference, prediction = (cast("Any", figure.axes[column].collections[0]) for column in (0, 1))
    np.testing.assert_array_equal(prediction.norm.boundaries, reference.norm.boundaries)
    assert np.ma.count_masked(prediction.get_array()) == 1
    assert "36 cells with negative water (1 with no wet-basis value)" in [text.get_text() for text in figure.axes[1].texts]


def test_a_finite_prediction_without_any_wet_basis_value_is_counted_as_negative_and_never_called_non_finite() -> None:
    """Every predicted cell holds less water than minus its dry density: map and error say so beside the count, and one NaN cell is named apart."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    record.predicted_states[1, 2:4] = -900.0
    for negative, non_finite in ((36, ""), (35, "; Non-finite cells masked")):
        figure = transient.plot_state_maps(record, state_fields=("w_gr",), physical_time=1.0)
        prediction, error = ([text.get_text() for text in figure.axes[column].texts] for column in (1, 2))
        assert f"{negative} cells with negative water ({negative} with no wet-basis value){non_finite}" in prediction
        assert "unavailable: no wet-basis value" in prediction
        assert "Unavailable: no wet-basis value" in error
        record.predicted_states[1, 2, 0, 0] = np.nan
    note = _figure_note(transient.plot_error_vs_target_magnitude({"case": [record]}, state_fields=("w_gr",), styles=_STYLES))
    assert _trend_count("w_gr", 1, "non-finite, 35 negative water (35 with no wet-basis value)") in note


@pytest.mark.parametrize("error_mode", error_diagnostics.TRANSIENT_ERROR_MODES)
def test_without_a_pair_of_valid_cells_the_limits_come_from_the_valid_side_and_without_any_from_the_fixed_range(error_mode: str) -> None:
    """How negative the water is never moves a limit: the reference's valid cells set them, and the named range where neither side has one."""
    transient = analysis.evaluation.plots.transient
    scale = error_diagnostics.transient_reference_scale(scaling_state(), field="w_gr", unit="kg/m^3", dataset_identity="a" * 64)
    options: dict[str, Any] = {"state_fields": ("w_gr",), "physical_time": 1.0, "error_mode": error_mode}

    def limits(predicted: float, reference: float | None, *, lock_scale: bool) -> list[list[float]]:
        """Return the colour boundaries of the reference, prediction and error map and, for a mode it has, of the pooled error map."""
        record = _map_record()
        record.predicted_states[1, 2:4] = predicted
        if reference is not None:
            record.reference_states[1, 2:4] = reference
        maps = transient.plot_state_maps(record, lock_scale=lock_scale, reference_scales={"w_gr": scale}, **options).axes[:3]
        if error_mode != error_diagnostics.NORMALIZED_ABSOLUTE_ERROR:  # a pooled water error is in percentage points only
            maps = [*maps, transient.plot_aggregate_error_maps([record], statistic="mean", **options).axes[0]]
        return [np.asarray(cast("Any", axis.collections[0]).norm.boundaries).tolist() for axis in maps]

    fallback = analysis.presentation.moisture_display.FALLBACK_SCALE
    for lock_scale in (True, False):
        beside_valid = limits(-1.0, None, lock_scale=lock_scale)
        assert beside_valid == limits(-50.0, None, lock_scale=lock_scale)
        assert beside_valid[0] == beside_valid[1]  # the state maps share the reference's scale
        without_valid = limits(-1.0, -1.0, lock_scale=lock_scale)
        assert without_valid == limits(-50.0, -2.0, lock_scale=lock_scale)
        assert [(shown[0], shown[-1]) for shown in without_valid[:2]] == [fallback, fallback]


def test_a_case_of_negative_water_alone_leaves_the_pooled_limits_to_the_valid_errors_of_the_other_cases() -> None:
    """The diverged case neither sets nor flattens the scale: the pooled error passes the valid case's limits, also with a run that has none."""
    transient = analysis.evaluation.plots.transient
    valid, diverged = _map_record(), _map_record()
    diverged.predicted_states[1, 2:4] = -50.0

    def first_map(*runs: list[SimpleNamespace]) -> Any:
        """Return the first run's pooled map of the mean absolute error."""
        series = {f"run {index}": records for index, records in enumerate(runs)}
        figure = transient.plot_aggregate_error_maps(series, state_fields=("w_gr",), physical_time=1.0, statistic="mean", error_mode="Absolute error")
        return figure.axes[0].collections[0]

    alone = first_map([valid])
    for runs in (([valid, diverged],), ([diverged], [valid, diverged])):
        pooled = first_map(*runs)
        np.testing.assert_array_equal(pooled.norm.boundaries, alone.norm.boundaries)
        assert pooled.colorbar.extend == "max"


def test_the_target_scatter_rings_a_pair_whose_prediction_holds_negative_water() -> None:
    """Only the marked pair carries the ring, whose legend entry names it, and the note counts it."""
    transient = analysis.evaluation.plots.transient
    marked, plain = (sequence_record("autonomous_full", "full", case_id=case) for case in ("marked", "plain"))
    for record, times in ((marked, (2.0, 1.0)), (plain, (1.0, 2.0))):
        record.target.update(reference_reached=True, reference_time_to_target=times[0], predicted_time_to_target=times[1])
    marked.target["predicted_negative_water"] = True
    figure = transient.plot_target_time((marked, plain), styles=_STYLES)
    rings = [collection for collection in figure.axes[0].collections if collection.get_label() == transient._NEGATIVE_WATER]
    assert [np.asarray(ring.get_offsets()).tolist() for ring in rings] == [[[2.0, 1.0]]]
    assert "paired reached 2, reference censored 0, prediction censored 0, unavailable 0, negative water 1" in _figure_note(figure)


def test_relative_humidity_shows_in_percent_rh_with_errors_in_percentage_points_and_normalized_errors_on_the_fraction() -> None:
    """Phi maps and trajectories read % RH, its errors pp without a power of ten; |e|/sigma_train stays on the stored fraction."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    reference, prediction = (np.asarray(states[1, 1], dtype=np.float64) for states in (record.reference_states, record.predicted_states))
    figure = transient.plot_state_maps(record, state_fields=("phi",), physical_time=1.0, error_mode="Signed error")
    reference_panel, _prediction_panel, error_panel = (cast("Any", figure.axes[column].collections[0].get_array()) for column in range(3))
    np.testing.assert_allclose(reference_panel, 100.0 * reference, rtol=1e-6)
    np.testing.assert_allclose(error_panel, 100.0 * (prediction - reference), rtol=1e-5, atol=1e-9)
    assert [slot.get_ylabel() for slot in figure.axes[3:]] == ["[%]", "[%]", "[pp]"]
    plt.close(figure)
    scale = error_diagnostics.transient_reference_scale(scaling_state(), field="phi", unit="1", dataset_identity="a" * 64)
    assert isinstance(scale, error_diagnostics.ReferenceScale)
    normalized = transient.plot_state_maps(
        record, state_fields=("phi",), physical_time=1.0, error_mode=error_diagnostics.NORMALIZED_ABSOLUTE_ERROR, reference_scales={"phi": scale}
    )
    np.testing.assert_allclose(cast("Any", normalized.axes[2].collections[0].get_array()), np.abs(prediction - reference) / scale.value, rtol=1e-6)
    plt.close(normalized)
    trajectory = transient.plot_state_trajectory_summary({"case": [record]}, state_fields=("phi",), styles=_STYLES)
    lines = {line.get_label(): cast("Any", line.get_ydata()) for line in trajectory.axes[0].get_lines()}
    assert lines["case · Reference"][1] == pytest.approx(100.0 * reference.mean())
    assert trajectory.axes[0].get_ylabel() == r"$\varphi$ [%]"
    plt.close(trajectory)


def test_maximum_error_time_lands_on_a_diverging_state_prediction() -> None:
    """A non-finite predicted state cell makes its time the worst instead of being averaged away."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    record.predicted_states[2, 0] += 5.0
    record.predicted_states[1, 0, 3, 3] = np.inf
    assert transient.maximum_error_physical_time(record, state_fields=("T", "w_gr")) == pytest.approx(float(record.physical_times[1]))


def test_a_partly_diverging_prediction_masks_only_its_cells_and_is_named_in_every_pooled_view() -> None:
    """Diverging cells are masked in error maps and pooled errors and counted in the parity and error-trend plots."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    record.predicted_states[1:, 0, 3, 3] = np.nan
    maps = transient.plot_state_maps(record, state_fields=("T",), physical_time=1.0, error_mode="Absolute error")
    assert np.ma.count_masked(maps.axes[2].collections[0].get_array()) == 1
    plt.close(maps)
    _x, _y, mean_error, signed_mean, std_error, *_scale, prediction_means = transient._aggregate_snapshot_evidence(
        [record], state_field="T", physical_times=(1.0,)
    )
    assert np.isnan(mean_error[3, 3])
    assert np.isnan(signed_mean[3, 3])
    assert np.isnan(std_error[3, 3])
    assert np.count_nonzero(np.isfinite(mean_error)) == mean_error.size - 1
    assert not np.isfinite(prediction_means).any()
    plt.close(transient.plot_aggregate_error_maps([record], state_fields=("T",), physical_time=1.0, statistic="mean"))
    parity = transient.plot_predicted_vs_reference_channels([record], state_fields=("T",), physical_time=1.0, styles=_STYLES)
    assert any(text.get_text().startswith("1 non-finite") for text in parity.axes[0].texts)
    plt.close(parity)
    trend = transient.plot_error_vs_target_magnitude({"case": [record]}, state_fields=("T",), styles=_STYLES)
    assert _trend_count("T", 2) in _figure_note(trend)
    plt.close(trend)
    record.predicted_states[1:, 0] = np.nan
    trend = transient.plot_error_vs_target_magnitude({"case": [record]}, state_fields=("T",), styles=_STYLES)
    (line,) = trend.axes[0].get_lines()
    assert _trend_count("T", 72) in _figure_note(trend)
    assert len(cast("Any", line.get_ydata())) == 0
    plt.close(trend)


def test_a_non_finite_water_cell_voids_the_case_mean_in_the_parity_and_the_trajectory_while_the_maps_mask_that_cell_alone() -> None:
    """One predicted water cell of t = 1 h is non-finite: the state has no bulk value, which both views name; the other cells keep their map."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    record.predicted_states[1, analysis.evaluation.transient_artifact.STATE_ORDER.index("w_surf"), 0, 0] = np.nan
    parity = transient.plot_predicted_vs_reference_channels([record], state_fields=("w_gr",), physical_time=1.0, styles=_STYLES)
    (points,) = parity.axes[0].collections
    assert np.ma.count(points.get_offsets()) == 0
    assert [text.get_text() for text in parity.axes[0].texts] == ["1 non-finite predicted case mean(s) not shown"]
    maps = transient.plot_state_maps(record, state_fields=("w_gr",), physical_time=1.0)
    pooled = transient.plot_aggregate_error_maps([record], state_fields=("w_gr",), physical_time=1.0, statistic="mean")
    for axis in (maps.axes[1], maps.axes[2], pooled.axes[0]):  # prediction, its error and the pooled error
        assert np.ma.count_masked(cast("Any", axis.collections[0]).get_array()) == 1
    trajectory = transient.plot_state_trajectory_summary({"case": [record]}, state_fields=("w_gr",), styles=_STYLES)
    (cross,) = _crosses(trajectory.axes[1])
    assert list(cross.get_xdata()) == [1.0]
    difference = np.asarray(trajectory.axes[1].get_lines()[0].get_ydata(), dtype=np.float64)
    assert np.isnan(difference[1])
    assert np.isfinite(difference[[0, 2]]).all()


def test_thinned_error_trends_name_the_exact_non_finite_share(monkeypatch: pytest.MonkeyPatch) -> None:
    """Divergences between the thinning positions are counted exactly and named, while the finite medians stay as they were."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    monkeypatch.setattr(transient, "_TARGET_MAGNITUDE_POINT_LIMIT", 36)  # 72 post-origin elements: stride 2
    finite_centers, finite_medians, *finite_counts = transient._finite_error_trend([record], "T")
    odd_cells = (np.arange(36).reshape(6, 6) % 2).astype(bool)
    record.predicted_states[1:, 0][:, odd_cells] = np.nan  # every odd raveled element, which stride 2 never samples
    centers, medians, *counts = transient._finite_error_trend([record], "T")
    assert (finite_counts, counts) == ([0, 0, 0, 72], [36, 0, 0, 72])  # non-finite, no wet-basis value, negative water, total
    np.testing.assert_array_equal(centers, finite_centers)
    np.testing.assert_array_equal(medians, finite_medians)
    trend = transient.plot_error_vs_target_magnitude({"case": [record]}, state_fields=("T",), styles=_STYLES)
    assert _trend_count("T", 36) in _figure_note(trend)
    plt.close(trend)


def test_the_error_trend_note_names_each_run_once_with_each_materials_non_finite_and_negative_counts_of_its_total() -> None:
    """Run A spans lentil and chickpea, run B lentil: one note line per run, each material with its own counts and denominator."""
    transient = analysis.evaluation.plots.transient
    states = analysis.evaluation.transient_artifact.STATE_ORDER
    lentil_a, chickpea_a, lentil_b = _map_record(), _map_record(), _map_record()
    chickpea_a.identity["material_family"] = "chickpea"
    lentil_b.identity["checkpoint_identity"] = {"best_checkpoint_sha256": "e" * 64}
    lentil_a.predicted_states[1, states.index("w_surf"), 0, 0] = np.nan  # one raw non-finite element
    lentil_a.predicted_states[2, [states.index("w_surf"), states.index("w_int")], 1, 1] = -0.1  # one element of negative water
    chickpea_a.predicted_states[1:, states.index("w_int"), 0, 0] = np.nan  # two
    lentil_b.predicted_states[1, states.index("w_surf"), :, 0] = np.nan  # six
    series = {"A · Lentil, ID": [lentil_a], "A · Chickpea, ID": [chickpea_a], "B · Lentil, ID": [lentil_b]}
    trend = transient.plot_error_vs_target_magnitude(series, state_fields=("w_gr",), styles=_comparison_of(lentil_a, chickpea_a, lentil_b))
    note, symbol = _figure_note(trend), transient._display_symbol("w_gr")
    assert f"A: Lentil, ID ({symbol} 1 non-finite, 1 negative water of 72); Chickpea, ID ({symbol} 2 non-finite of 72)" in note
    assert f"B: Lentil, ID ({symbol} 6 non-finite of 72)" in note
    assert "A · " not in note  # the run is named once, never again before each material


def test_the_error_trend_runs_over_the_signed_reference_value() -> None:
    """The x data are the displayed reference values with their sign, since °C may be negative."""
    record = _map_record()
    record.reference_states[1:, 0] -= 300.0  # about 0 to 10 K: about -273 °C, so an absolute value would flip the axis
    trend = analysis.evaluation.plots.transient.plot_error_vs_target_magnitude({"case": [record]}, state_fields=("T",), styles=_STYLES)
    assert (np.asarray(trend.axes[0].get_lines()[0].get_xdata(), dtype=float) < 0.0).all()


def test_a_locked_scale_takes_the_reference_percentiles_alone() -> None:
    """A locked scale spans the reference's 5th to 95th percentile, arrows mark the rest."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    record.predicted_states[1, 0] = record.reference_states[1, 0].max() + 50.0  # every predicted cell above the reference
    reference = transient._display_state_values("T", record.reference_states[1, 0], error=False)
    figure = transient.plot_state_maps(record, state_fields=("T",), physical_time=1.0)
    for column, extend in ((0, None), (1, "max")):
        image = cast("Any", figure.axes[column].collections[0])
        low, high = np.percentile(reference, (5.0, 95.0))
        assert isinstance(image.norm, BoundaryNorm)
        assert image.norm.vmin <= low <= high <= image.norm.vmax  # the reference's round bands; the prediction takes them unchanged
        bands = np.array([image.norm.vmin, image.norm.vmax])
        assert image.colorbar.extend == (extend if column else transient.field_maps.locked_extend(reference, bands))


def test_each_error_map_states_the_mean_of_its_drawn_error_or_that_none_is_available() -> None:
    """By default the drawn error is signed and its line gives the mean of its magnitude in the bar's unit; without a finite error it says n/a."""
    transient = analysis.evaluation.plots.transient
    record = _map_record()
    record.predicted_states[2, 0] = np.nan
    fields = ("T", "phi")
    lines = []
    for time in (1.0, 2.0):
        figure = transient.plot_state_maps(record, state_fields=fields, physical_time=time)
        errors = figure.axes[2:6:3]
        lines.append([text.get_text() for axis in errors for text in axis.texts if text.get_text().startswith("mean")])
        if time == 1.0:
            shown = [np.asarray(cast("Any", axis.collections[0]).get_array(), dtype=np.float64) for axis in errors]
    assert all(values.min() < 0.0 for values in shown)
    assert lines[0] == [f"mean |e| = {np.abs(values).mean():.3g} {unit}" for values, unit in zip(shown, ("°C", "pp"), strict=True)]
    assert lines[1][0] == "mean |e| n/a"


def _gif_viewer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[session.TransientEvaluationSession, widgets.Button, Any]:
    """Return a sample viewer over one case with three varying stored times and an export folder in ``tmp_path``, its GIF button, and the viewer."""
    record = sequence_record("autonomous_full", "full")
    values = (0.3 * np.arange(3, dtype=np.float32)).reshape(3, 1, 1, 1) * np.ones((3, 4, *GRID_SHAPE), dtype=np.float32)
    record.reference_states = values
    record.predicted_states = values + 0.1 + 0.05 * np.arange(3, dtype=np.float32).reshape(3, 1, 1, 1)
    evaluation = session.TransientEvaluationSession({"id": production_frame((record,), artifact_root=str(tmp_path / "artifact"))})
    monkeypatch.setattr(analysis.ui.notebook, "_export_destination", lambda: tmp_path)
    viewer = analysis.evaluation.panel._make_transient_sample_viewer(
        session=evaluation,
        fields=analysis.evaluation.panel._transient_channel_fields(evaluation),
        comparison=False,
    )
    boxes = {box.tooltip: box for box in _children(_children(viewer.rows[1])[0]) if isinstance(box, widgets.Checkbox)}
    boxes["w_surf"].value = True
    boxes["phi"].value = False
    boxes["w_gr"].value = False
    return evaluation, cast("widgets.Button", _children(viewer.rows[3])[2]), viewer


class _GifSink:
    """Stand in for the GIF writer: record the calls of one export without rasterizing, palette work or encoding."""

    def __init__(self, _handle: Any, _fps: int) -> None:
        self.frames = 0

    @contextmanager
    def saving(self, _figure: Figure, _outfile: str, _dpi: int) -> Iterator[_GifSink]:
        """Enter like the real writer's ``saving`` and hand out the sink."""
        yield self

    def grab_frame(self) -> None:
        """Count one frame."""
        self.frames += 1


def _sink_gifs(monkeypatch: pytest.MonkeyPatch) -> list[_GifSink]:
    """Replace the export's GIF writer by recording sinks; the list gains one sink per export, the reserved file stays empty."""
    sinks: list[_GifSink] = []

    def make(handle: Any, fps: int) -> _GifSink:
        sinks.append(_GifSink(handle, fps))
        return sinks[-1]

    monkeypatch.setattr(evaluation_panel, "_HandleGifWriter", make)
    return sinks


@pytest.mark.usefixtures("unencoded_figures")
def test_gif_export_writes_all_stored_times_of_the_active_channels_with_one_frame_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two active channels and three stored times give one GIF with three equally sized, looping frames at the fps field's speed."""
    from PIL import Image  # noqa: PLC0415 -- Pillow reads the written file back; it is a matplotlib dependency

    evaluation, button, viewer = _gif_viewer(tmp_path, monkeypatch)
    monkeypatch.setattr(evaluation_panel, "_GIF_DPI", 10)  # small frames; the decoded speed and frame count do not depend on their size
    fps = cast("widgets.BoundedIntText", _children(viewer.rows[3])[1])
    assert fps.value == 3  # the field's documented default
    geometry = analysis.evaluation.plots.transient.state_map_geometry(sequence_record("autonomous_full", "full"), state_fields=("T", "w_surf"))
    durations: dict[int, int] = {}
    # The default and another speed, each written by the real writer and decoded, so neither speed can be hard-coded.
    for speed in (3, 10):
        fps.value = speed
        button.click()
        (path,) = tmp_path.glob("*.gif")
        assert "channel_t-w_surf" in path.name
        assert "t-all_fixed-t" in path.name  # temperature is fixed over time by default; the export names it, lower-cased
        assert button.disabled is False
        with Image.open(path) as image:
            assert cast("Any", image).n_frames == 3
            assert image.info["loop"] == 0
            durations[speed] = image.info["duration"]
            assert image.size[0] == pytest.approx(geometry.figure_width * evaluation_panel._GIF_DPI, abs=1)
            assert image.size[1] == pytest.approx(geometry.figure_height * evaluation_panel._GIF_DPI, abs=1)
        path.unlink()
    assert durations == {3: pytest.approx(333, abs=10), 10: pytest.approx(100, abs=10)}  # each decoded frame stands 1000 / fps ms
    evaluation.close()


@pytest.mark.usefixtures("unencoded_figures")
def test_gif_export_follows_the_viewers_lock_and_fixed_over_time_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Every GIF frame is drawn with the viewer's lock toggle and the checked fixed fields among the active channels.

    Its norms pool exactly those fields, and the name lists them. By default temperature and humidity are fixed, moisture is free.
    """
    evaluation, button, viewer = _gif_viewer(tmp_path, monkeypatch)
    sinks = _sink_gifs(monkeypatch)
    boxes = {box.tooltip: box for box in _children(_children(viewer.rows[2])[2]) if isinstance(box, widgets.Checkbox)}
    assert {key for key, box in boxes.items() if box.value} == {"T", "phi"}
    lock = cast("widgets.Checkbox", _children(viewer.rows[2])[1])
    seen = []
    render = analysis.evaluation.plots.transient.plot_state_maps

    def record_fields(*args: object, **kwargs: object) -> Figure:
        norms = cast("Any", kwargs["norms"])
        if norms is not None:  # the viewer draws a setting without a fixed field from its own time
            fixed = tuple(field for field, norm in norms.items() if norm.fixed is not None)
            seen.append((kwargs["lock_scale"], kwargs["fixed_time_fields"], fixed))
        return render(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(analysis.evaluation.plots.transient, "plot_state_maps", record_fields)
    # The active channels are T and w_surf; phi is checked fixed by default but not drawn.
    for locked, changes, expected in ((True, {}, ("T",)), (False, {"T": False}, ()), (True, {"T": True, "w_surf": True}, ("T", "w_surf"))):
        lock.value = locked
        for key, value in changes.items():
            boxes[key].value = value
        seen.clear()
        button.click()
        assert seen == [(locked, expected, expected)] * 3
        assert sinks[-1].frames == 3
        (path,) = tmp_path.glob("*.gif")
        assert ("t-all_fixed-" + "-".join(expected).lower() if expected else "t-all") in path.name  # the export lower-cases the stem
        assert ("fixed" in path.name) == bool(expected)
        path.unlink()
    evaluation.close()


@pytest.mark.usefixtures("unencoded_figures")
def test_with_a_fixed_field_the_viewer_draws_a_time_with_the_scales_arrows_and_ticks_of_its_gif_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The viewer at a stored time and the GIF frame of that time carry the same colour bands, arrows and tick labels."""
    evaluation, button, viewer = _gif_viewer(tmp_path, monkeypatch)
    _sink_gifs(monkeypatch)
    transient = analysis.evaluation.plots.transient
    render = transient.plot_state_maps
    drawn: dict[str, list[tuple[float, Any]]] = {"viewer": [], "gif": []}

    def scales(figure: Figure) -> list[tuple[Any, ...]]:
        figure.canvas.draw()
        images = [cast("Any", axis.collections[0]) for axis in figure.axes if axis.collections]
        return [
            (
                tuple(image.norm.boundaries),
                getattr(image.colorbar, "extend", None),
                tuple(label.get_text() for label in image.colorbar.ax.get_yticklabels()) if getattr(image, "colorbar", None) else (),
            )
            for image in images
            if isinstance(image.norm, BoundaryNorm)
        ]

    def record_scales(*args: Any, **kwargs: Any) -> Figure:
        figure = render(*args, **kwargs)
        if float(kwargs["physical_time"]) == 1.0:  # the one stored time compared
            drawn["gif" if kwargs.get("figure") is not None else "viewer"].append((1.0, scales(figure)))
        return figure

    monkeypatch.setattr(transient, "plot_state_maps", record_scales)
    clock = next(widget for widget in _widget_tree(viewer.widget) if isinstance(widget, widgets.FloatText) and widget.description == "Time [h]")
    clock.value = 1.0
    button.click()
    (time, viewer_scales) = drawn["viewer"][-1]
    assert time == 1.0
    assert dict(drawn["gif"])[time] == viewer_scales
    assert viewer_scales  # the comparison covers drawn bands
    evaluation.close()


def test_the_viewer_norms_are_not_kept_across_cases_or_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """One cached entry: the same case and setting return the same norms, another case or setting computes anew, and no fixed field computes none."""
    computed: list[Any] = []

    def fake_norms(record: Any, _plot: Any) -> dict[str, Any]:
        computed.append(record)
        return {"record": record}

    monkeypatch.setattr(evaluation_panel, "_state_norms_over_all_times", fake_norms)
    plot: dict[str, Any] = {
        "state_fields": ("T",),
        "lock_scale": True,
        "error_mode": "Signed error",
        "fixed_time_fields": ("T",),
        "reference_scales": {"T": "scale 1"},
    }
    cache: dict[str, Any] = {}
    first, second = (SimpleNamespace(frame_name="id", case_id=case) for case in ("a", "b"))
    norms = evaluation_panel._viewer_state_norms(cache, first, "record a", plot)
    assert evaluation_panel._viewer_state_norms(cache, first, "record a", plot) is norms
    assert evaluation_panel._viewer_state_norms(cache, second, "record b", plot) == {"record": "record b"}
    assert evaluation_panel._viewer_state_norms(cache, first, "record a", {**plot, "error_mode": "Absolute error"}) == {"record": "record a"}
    assert evaluation_panel._viewer_state_norms(cache, first, "record a", {**plot, "reference_scales": {"T": "scale 2"}}) == {"record": "record a"}
    assert evaluation_panel._viewer_state_norms(cache, first, "record a", {**plot, "fixed_time_fields": ()}) is None
    assert computed == ["record a", "record b", "record a", "record a"]


@pytest.mark.usefixtures("unencoded_figures")
def test_gif_export_refuses_above_the_memory_limit_and_reenables_the_button_after_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An oversized GIF creates no file; a failing frame removes the partial file and frees the button, and the status says why."""
    evaluation, button, viewer = _gif_viewer(tmp_path, monkeypatch)
    monkeypatch.setattr(analysis.evaluation.panel, "_GIF_MEMORY_LIMIT_BYTES", 1)
    button.click()
    assert "[GIF] Refused" in viewer.status.text
    assert viewer.status.level == "warning"
    assert not list(tmp_path.glob("*.gif"))
    assert button.disabled is False
    monkeypatch.undo()
    monkeypatch.setattr(analysis.ui.notebook, "_export_destination", lambda: tmp_path)

    def failing(*_args: object, **kwargs: object) -> Figure:
        if kwargs.get("figure") is None:
            plt.figure()  # a renderer that allocates its own figure before failing
        message = "frame failed"
        raise RuntimeError(message)

    monkeypatch.setattr(analysis.evaluation.plots.transient, "plot_state_maps", failing)
    open_figures = plt.get_fignums()
    button.click()
    assert not list(tmp_path.glob("*.gif"))
    assert button.disabled is False
    assert plt.get_fignums() == open_figures
    assert viewer.status.level == "error"
    assert viewer.status.text.startswith("[Export] Failed")
    evaluation.close()


def test_comparison_ranking_orders_by_the_selection_objective_and_never_ranks_partial_evidence(tmp_path: Path) -> None:
    """
    Rank frames by their selection objective; a frame with an unavailable case ranks last as unavailable.

    The incomplete frame's only available case is better than every complete case, so it would lead on partial evidence.
    """
    complete = (
        sequence_record("autonomous_full", "full", case_id="a", offset=2.0, material_family="lentil"),
        sequence_record("autonomous_full", "full", case_id="b", offset=6.0, material_family="chickpea"),
    )
    incomplete = (
        sequence_record("autonomous_full", "full", case_id="a", offset=0.1, material_family="lentil"),
        sequence_record("autonomous_full", "full", case_id="b", offset=np.nan, material_family="chickpea"),
    )
    evaluation = session.TransientEvaluationSession(
        {
            name: production_frame(records, artifact_root=str(tmp_path / name))
            for name, records in (("Incomplete", incomplete), ("Complete", complete))
        }
    )
    ranked = analysis.evaluation.panel._transient_comparison_summary(evaluation)
    assert list(ranked["frame"]) == ["Complete", "Incomplete"]
    # Lentil 4 and chickpea 36 average to 20 per field; every field has Train scale 2.
    assert ranked.iloc[0]["normalized_drying_group_macro_rmse"] == pytest.approx(math.sqrt(20.0) / 2.0)
    assert math.isnan(evaluation.selection_objective("Incomplete"))
    assert pd.isna(ranked.iloc[1]["normalized_drying_group_macro_rmse"])
    assert not ranked.iloc[1]["Metric available"]
    assert list(ranked["Material count"]) == [2, 2]
    # The scoreboard numbers the ranked run only; the unavailable one stands without a rank, as the docs say.
    html = "".join(str(child.value) for child in analysis.evaluation.panel._comparison_summary_view(evaluation).children if hasattr(child, "value"))
    assert "1. Complete" in html
    assert "Incomplete" in html
    assert "2. Incomplete" not in html


def test_the_ranked_scoreboard_shows_the_humidity_errors_in_percentage_points_and_ranks_in_stored_units() -> None:
    """A φ MAE of 0.02 reads 2 under a [pp] column, T keeps its value; the order and the objective stay those of the stored metrics."""
    offsets = {"Worse": 0.04, "Better": 0.02}
    evaluation = session.TransientEvaluationSession(
        {name: sequence_frame((sequence_record("autonomous_full", "full", case_id="a", offset=offset),)) for name, offset in offsets.items()}
    )
    ranked = analysis.evaluation.panel._transient_comparison_summary(evaluation)
    assert list(ranked["frame"]) == ["Better", "Worse"]
    assert list(ranked["normalized_drying_group_macro_rmse"]) == [evaluation.selection_objective(name) for name in ("Better", "Worse")]
    assert list(ranked["physical_mae_phi [pp]"]) == pytest.approx([2.0, 4.0])
    assert list(ranked["physical_rmse_phi [pp]"]) == pytest.approx([2.0, 4.0])
    assert list(ranked["physical_mae_T [K]"]) == pytest.approx([0.02, 0.04])


def test_ranking_objective_equals_the_checkpoint_selection_objective_of_the_same_cases() -> None:
    """
    Reduce three full rollouts of two materials once through the session ranking and once through the selection metric.

    Both must weigh the two lentil cases as one material against the single chickpea case and agree exactly.
    """
    offsets = {("lentil", "a"): 2.0, ("lentil", "b"): 4.0, ("chickpea", "c"): 6.0}
    records = tuple(
        sequence_record("autonomous_full", "full", case_id=case_id, offset=offset, material_family=material)
        for (material, case_id), offset in offsets.items()
    )
    evaluation = session.TransientEvaluationSession({"id": sequence_frame(records)})
    ranking = evaluation.selection_objective("id")

    task = domain.tasks.registry.get_task("transient_drying")
    objective = next(metric for metric in task.default_metrics if metric.kind == "group_macro_rmse")
    config = {"task": task.id, "evaluation": {"metrics": [objective.as_dict(all_fields=task.metric_names)]}}
    metric = learning.metrics.metrics.build_evaluation_metrics(config, device=torch.device("cpu"), output_scales=torch.full((4,), 2.0))[objective.id]
    assert isinstance(metric, learning.metrics.metrics.GroupMacroRMSEMetric)
    for index, ((material, case_id), offset) in enumerate(offsets.items()):
        # Two predicted steps after the stored origin, as in each record.
        prediction = torch.full((2, 4, 1, 1), offset, dtype=torch.float64)
        cases = learning.metrics.metrics.CaseMembership((case_id,) * 2, (material,) * 2)
        metric.update(prediction, torch.zeros_like(prediction), batch_index=index, cases=cases)

    # Lentil 0.5 * (4 + 16) = 10 and chickpea 36 average to 23 per field; every field has Train scale 2.
    assert ranking == pytest.approx(math.sqrt(23.0) / 2.0)
    assert metric.compute() == pytest.approx(ranking, rel=1e-12)


def test_scoreboard_material_rows_and_pipeline_error_reduce_cases_like_the_selection_objective(tmp_path: Path) -> None:
    """
    Weigh the cases of a material and the materials equally in every normalized column and in B/A, whatever the rollout lengths.

    Lentil holds a short and a long case and chickpea one; pooling would weigh the long lentil case 5 : 2.
    """
    records = (
        sequence_record("autonomous_full", "full", case_id="a", offset=2.0, material_family="lentil"),
        sequence_record("autonomous_full", "full", case_id="b", offset=4.0, material_family="lentil", length=6),
        sequence_record("autonomous_full", "full", case_id="c", offset=6.0, material_family="chickpea"),
    )
    evaluation = session.TransientEvaluationSession({"id": production_frame(records, artifact_root=str(tmp_path))})
    fields = analysis.evaluation.transient_artifact.STATE_ORDER
    (row,) = analysis.evaluation.panel._transient_comparison_summary(evaluation).to_dict("records")
    # Lentil 0.5 * (4 + 16) = 10 and chickpea 36 average to 23 per field; every field has Train scale 2.
    assert [row[f"normalized_rmse_{field}"] for field in fields] == pytest.approx([math.sqrt(23.0) / 2.0] * len(fields))
    materials = evaluation.dataset_dataframe(modes=("autonomous_full",)).query("scope == 'cumulative'").set_index("material_family")
    columns = ["normalized_drying_group_macro_rmse", *(f"normalized_rmse_{field}" for field in fields)]
    for material, mse in (("lentil", 10.0), ("chickpea", 36.0)):
        material_row = materials.loc[material]
        assert [material_row[column] for column in columns] == pytest.approx([math.sqrt(mse) / 2.0] * len(columns))
    (degradation,) = evaluation.pipeline_degradation().values()
    assert degradation.drying_surrogate_error == evaluation.selection_objective("id") == pytest.approx(math.sqrt(23.0) / 2.0)


def _with_d(frame: TransientEvaluationInput, cases: Mapping[str, tuple[str, Mapping[str, Any]]], **pipeline: Any) -> TransientEvaluationInput:
    """
    Give a frame a pipeline record with condition D: per case C's status and D's times to target by setting.

    A time of None is a target D did not reach, a missing setting a solve that failed.
    """
    record = {
        "c_available": True,
        "fabricated_prediction_count": 0,
        "upstream_airflow_error": 0.1,
        "metrics": {
            "normalized_drying_group_macro_rmse": {
                "drying_surrogate_error": 0.5,
                "complete_pipeline_error": 0.75,
                "airflow_substitution_discrepancy": 0.25,
            }
        },
        "cases": {
            case_id: {
                "status": status,
                "classical": {
                    name: {"target": {"predicted_time_to_target": times[name]} if name in times else None} for name in ("fast", "accurate")
                },
            }
            for case_id, (status, times) in cases.items()
        },
        "classical": {"fast": _classical_counts(3, 1, 0, error=0.1), "accurate": _classical_counts(2, 1, 1, error=0.05)},
    }
    return _with_branch(frame, "evaluation", pipeline_analysis=record | pipeline)


def test_the_drying_time_error_of_b_and_d_covers_the_paired_cases_that_reach_the_target_with_comsol(tmp_path: Path) -> None:
    """
    Each case's absolute error weighs equally within its material and the materials equally, beside the number of cases.

    B errs by 1 and 3 h on lentil and 6 h on chickpea, so 4 h; the fast setting by 0.5, 0.5 and 1.5 h, so 1 h. The accurate one does not reach
    the target of b and failed on c, so 0.25 h of one case. Case d, which C does not pair, enters no error.
    """
    times = {"a": ("lentil", 10.0, 11.0), "b": ("lentil", 20.0, 17.0), "c": ("chickpea", 30.0, 36.0), "d": ("lentil", 40.0, 49.0)}
    records = []
    for case_id, (material, reference, predicted) in times.items():
        records.append(sequence_record("autonomous_full", "full", case_id=case_id, material_family=material))
        records[-1].target.update(reference_reached=True, reference_time_to_target=reference, predicted_time_to_target=predicted)
    solved = {
        "a": ("paired", {"fast": 10.5, "accurate": 10.25}),
        "b": ("paired", {"fast": 20.5, "accurate": None}),
        "c": ("paired", {"fast": 31.5}),
        "d": ("excluded", {"fast": 41.0, "accurate": 41.0}),
    }
    frame = _with_d(production_frame(tuple(records), artifact_root=str(tmp_path / "artifact")), solved)
    evaluation = session.TransientEvaluationSession({"id": frame})
    (degradation,) = evaluation.pipeline_degradation().values()
    evaluation.close()
    assert degradation.classical["fast"] == _classical_counts(3, 1, 0, error=0.1)
    assert degradation.drying_time_errors == {"B/A": (4.0, 3), "D/A fast": (1.0, 3), "D/A accurate": (0.25, 1)}


@pytest.mark.usefixtures("unencoded_figures")
def test_the_pipeline_status_names_c_and_d_separately(tmp_path: Path) -> None:
    """
    A run whose C pairs no case still says how many cases D solved, also where a non-finite B leaves it without a bar.

    One whose D failed everywhere is not called available with C.
    """
    unpaired = {"c_available": False, "c_unavailable_reasons": ["no_case_with_complete_b_and_c_rollouts"]}
    outside, failed = ({"fast": _classical_counts(*counts), "accurate": _classical_counts(*counts)} for counts in ((0, 1, 0), (0, 0, 1)))
    frames = {
        "A ID": _with_d(_production(tmp_path, "A"), {"case": ("excluded", {"fast": 1.0, "accurate": 1.0})}, **unpaired, classical=outside),
        "B ID": _with_d(_production(tmp_path, "B"), {"case": ("paired", {})}, classical=failed),
        "C ID": _with_d(_production(tmp_path, "C", offset=np.nan), {"case": ("excluded", {"fast": 1.0})}, **unpaired, classical=outside),
    }
    evaluation = session.TransientEvaluationSession(frames)
    runs = {name: evaluation_panel.FrameRun(name.removesuffix(" ID"), named=True) for name in frames}
    state: dict[str, Any] = {}
    view = evaluation_panel._make_transient_runtime_viewer(session=evaluation, kind="pipeline", export_state=state, frame_runs=runs)
    status, note = view.status.text, _figure_note(state["fig"])
    evaluation.close()
    plt.close("all")
    solved_outside = "C unavailable (No case with complete b and c rollouts), D fast (0 cases compared, 1 solved outside the comparison, 0 failed)"
    assert f"A · ID: {solved_outside}" in status
    assert f"C · ID: {solved_outside}" in status
    assert "B · ID: C available, D fast (0 cases compared, 0 solved outside the comparison, 1 failed)" in status
    assert "C · ID: no finite B/A drying-surrogate error, so no bar" in note


def _production(tmp_path: Path, name: str, *, offset: float = 2.0) -> TransientEvaluationInput:
    """Return the frame of one full rollout."""
    return production_frame((sequence_record("autonomous_full", "full", offset=offset),), artifact_root=str(tmp_path / name))


def test_b_with_c_is_taken_over_the_paired_cases_also_beside_an_incomplete_b_rollout_which_leaves_a_b_only_frame_without_an_entry(
    tmp_path: Path,
) -> None:
    """
    With C, B/A, C/A and C/B come from the artifact's paired support, not from the role's objective over every case.

    Case b's B rollout is non-finite in two frames, which so have no role-wide objective: the one with C keeps its paired values,
    the B-only one, whose B/A is that objective, has no entry.
    """
    paired = {"drying_surrogate_error": 0.5, "complete_pipeline_error": 0.75, "airflow_substitution_discrepancy": 0.25}
    record = {
        "c_available": True,
        "fabricated_prediction_count": 0,
        "upstream_airflow_error": 0.1,
        "metrics": {"normalized_drying_group_macro_rmse": paired},
    }
    frames = {}
    for name, offset in (("B only", np.nan), ("C", np.nan), ("C complete", 4.0)):
        rollouts = tuple(sequence_record("autonomous_full", "full", case_id=case_id, offset=error) for case_id, error in (("a", 2.0), ("b", offset)))
        frames[name] = production_frame(rollouts, artifact_root=str(tmp_path / name))
        if name != "B only":
            frames[name] = _with_branch(frames[name], "evaluation", pipeline_analysis=record)
    evaluation = session.TransientEvaluationSession(frames)

    evidence = evaluation.pipeline_degradation()

    assert [math.isnan(evaluation.selection_objective(name)) for name in frames] == [True, True, False]
    assert evaluation.selection_objective("C complete") != pytest.approx(0.5)
    assert list(evidence) == ["C", "C complete"]  # keyed by frame, so a view never pairs evidence with frames by position
    for degradation in evidence.values():
        assert degradation.c_available
        assert {name: getattr(degradation, name) for name in paired} == paired
        assert degradation.upstream_airflow_error == 0.1


def _summary_rows(*rows: tuple[str, str, str, str], **columns: Any) -> pd.DataFrame:
    """Return complete-rollout summary rows of (frame, material, run, model kind) with the given metric columns and their provenance."""
    frames = []
    for frame, material, run, kind in rows:
        row = {"frame": frame, "material_family": material, "mode": "autonomous_full", "requested_horizon": "full", "scope": "cumulative"}
        frames.append(_with_provenance(pd.DataFrame([{**row, **columns}]), run=run, model_kind=kind))
    return pd.concat(frames, ignore_index=True)


def test_a_spread_map_of_one_case_says_insufficient_support_instead_of_drawing_zero() -> None:
    """One case has no spread: its standard-deviation map is an explicit message, while two cases draw their spread."""
    transient = analysis.evaluation.plots.transient
    low, high = (sequence_record("autonomous_full", "full", case_id=name, offset=offset) for name, offset in (("low", 1.0), ("high", -3.0)))
    single = transient.plot_aggregate_error_maps({"One": (low,)}, state_fields=("T",), physical_time=1.0, statistic="std")
    assert not single.axes[0].collections
    assert any("Insufficient support" in text.get_text() for text in single.axes[0].texts)
    pooled = transient.plot_aggregate_error_maps({"Two": (low, high)}, state_fields=("T",), physical_time=1.0, statistic="std")
    np.testing.assert_allclose(cast("Any", pooled.axes[0].collections[0].get_array()), 2.0)  # the spread of -1 and 3 about their mean


def test_a_runs_materials_carry_their_marker_on_bars_and_horizon_lines_and_the_scope_is_the_marker_fill() -> None:
    """Of two runs, the one spanning two materials marks each bar with its material marker; horizon lines take the material marker."""
    semantics = analysis.presentation.visual_semantics
    transient = analysis.evaluation.plots.transient
    rows = _summary_rows(
        ("F ID", "lentil", "f", "fno"),
        ("F ID", "chickpea", "f", "fno"),
        ("U ID", "lentil", "u", "uno"),
        normalized_rmse_T=0.2,
        normalized_drying_group_macro_rmse=0.1,
    )
    bars = transient.plot_channel_error(rows, state_fields=("T",), styles=_table_styles(rows)).axes[0]
    assert len(bars.collections) == 2  # one marker per bar of the two-material run, none for the one-material run
    horizon = rows.assign(mode="rolling_origin", requested_horizon=1, elapsed_physical_time_median=1.0, contributing_record_count=1)
    horizon = pd.concat((horizon, horizon.assign(scope="endpoint")), ignore_index=True)
    figure = transient.plot_horizon_error(horizon, styles=_table_styles(rows), steps=_row_steps(rows))
    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    assert lines["F ID · Lentil, ID — cumulative"].get_marker() == semantics.MATERIAL_MARKERS["lentil"]
    assert lines["F ID · Chickpea, ID — endpoint"].get_marker() == semantics.MATERIAL_MARKERS["chickpea"]
    assert lines["F ID · Chickpea, ID — endpoint"].get_markerfacecolor() == "white"


def test_a_single_case_draws_no_band_and_no_band_legend_entry() -> None:
    """Below two cases the 10th-90th bounds are NaN: the error over time draws no band and its legend names none."""
    figure = analysis.evaluation.plots.transient.plot_error_over_physical_time(
        {"ID": (_timed_record("a", 20),)}, scaling_states={"ID": scaling_state()}, state_fields=("T",), styles=_STYLES
    )
    assert not figure.axes[0].collections
    assert not [text.get_text() for legend in figure.legends for text in legend.get_texts() if "10th-90th" in text.get_text()]


def test_accuracy_runtime_points_keep_their_case_material() -> None:
    """Each paired case keeps its material through the pairing: one series per material, in its colour and marker, named by material and role."""
    semantics = analysis.presentation.visual_semantics
    accuracy = _summary_rows(("M", "lentil", "m", "fno"), ("M", "chickpea", "m", "fno"), normalized_drying_group_macro_rmse=0.1)
    accuracy["case_id"] = ["c0", "c1"]
    figure = analysis.evaluation.plots.transient.plot_accuracy_runtime_comparison(
        accuracy, {"M": _paired_timing_report((0.3, 0.5))}, styles=_table_styles(accuracy), measure="model"
    )
    legend = figure.axes[0].get_legend()
    assert legend is not None
    entries = [(text.get_text(), cast("Any", handle)) for text, handle in zip(legend.get_texts(), legend.legend_handles, strict=True)]
    assert [(name, handle.get_marker(), to_hex(handle.get_color())) for name, handle in entries] == [
        (f"{material.capitalize()}, ID", semantics.MATERIAL_MARKERS[material], to_hex(semantics.material_color(material)))
        for material in ("chickpea", "lentil")
    ]
    assert "ID: 2/2 cases paired" in _figure_note(figure)


def test_a_runtime_legend_names_each_run_once_beside_a_material_key_in_the_selector_order_of_role_group_then_material() -> None:
    """Runs A and B over chickpea and lentil ID and kidney bean material OOD: one entry per run over its roles, never alphabetical materials."""
    datasets = (("ID", "chickpea", "c0"), ("ID", "lentil", "c1"), ("OOD", "kidney_bean", "c0"))
    rows = ((f"{run} {role}", material, run.lower(), "fno") for run in "AB" for role, material, _case in datasets)
    accuracy = _summary_rows(*rows, normalized_drying_group_macro_rmse=0.1)
    accuracy["case_id"] = [case for _run in "AB" for _role, _material, case in datasets]
    accuracy.loc[accuracy["frame"].str.endswith("OOD"), "dataset_role"] = "material_ood"
    reports = {frame: _paired_timing_report((0.3, 0.5)) for frame in dict.fromkeys(accuracy["frame"])}
    figure = analysis.evaluation.plots.transient.plot_accuracy_runtime_comparison(
        accuracy, reports, styles=_table_styles(accuracy), measure="model", run_labels={frame: f"FNO {frame[0]}" for frame in reports}
    )
    legend = figure.axes[0].get_legend()
    assert legend is not None
    texts = [text.get_text() for text in legend.get_texts() if text.get_text().strip()]  # the headings and entries, not the gap rows
    assert texts == ["Run", "FNO A", "FNO B", "Material", "Chickpea", "Lentil", "Kidney bean"]
    assert "FNO A · Material OOD: 1/1 cases paired" in _figure_note(figure)  # the role stays in the pairing note


def test_target_time_marks_each_bound_by_its_direction_so_an_observed_time_never_reads_as_a_bound() -> None:
    """Only a side that missed the target carries a bound mark, right for the reference and up for the prediction, and counts as censored."""
    prediction_only, both = (sequence_record("autonomous_full", "full", case_id=case) for case in ("prediction_only", "both"))
    prediction_only.target.update(reference_time_to_target=24.0, predicted_time_to_target=None, predicted_final_time=24.0)
    both.target.update(reference_final_time=20.0, predicted_time_to_target=None, predicted_final_time=20.0)
    # The predictions went on after the reference: the bound is the end of their own course.
    prediction_only.target["predicted_course"]["time_hours"][-1] = 30.0
    both.target["predicted_course"]["time_hours"][-1] = 36.0
    figure = analysis.evaluation.plots.transient.plot_target_time((prediction_only, both), styles=_STYLES)
    axis = figure.axes[0]
    assert _bounds(axis) == {"Reference": [[20.0, 36.0]], "Prediction": [[24.0, 30.0], [20.0, 36.0]]}
    assert [text.get_text() for text in axis.texts] == ["No case pair reached the target"]
    assert "paired reached 0, reference censored 1, prediction censored 2, unavailable 0" in _figure_note(figure)
    for label, side in ((axis.get_xlabel(), "reference"), (axis.get_ylabel(), "predict")):  # in hours like every time axis
        assert side in label.lower()
        assert label.endswith("[h]")


def _bounds(axis: Any) -> dict[str, list[list[float]]]:
    """Return the points of each lower-bound arrow set of a target plot by its direction: right for the reference, up for the prediction."""
    bounds = {}
    for arrows in (collection for collection in axis.collections if isinstance(collection, Quiver)):
        side = "Reference" if (float(np.asarray(arrows.U).flat[0]), float(np.asarray(arrows.V).flat[0])) == (1.0, 0.0) else "Prediction"
        bounds[side] = np.asarray(arrows.get_offsets()).tolist()
    return bounds


def _horizon_ticks(axis: Any) -> list[tuple[str, bool]]:
    """Return each horizon tick as its horizon and whether it says that no case stands there, whatever its line break and wording."""
    texts = [label.get_text() for label in axis.get_xticklabels()]
    return [(text.split()[0], "no case" in text) for text in texts]


@pytest.mark.parametrize(("largest", "log"), [(100.0, False), (100.5, True)])
def test_auto_turns_a_panel_log_only_where_a_series_largest_value_exceeds_10_times_every_other_series_largest_median(
    largest: float, log: bool
) -> None:
    """B's plotted items have the medians 1, 1 and 10 (pooled median 1): A's largest value turns the panel log only beyond 100."""
    figure, axis = plt.subplots()
    axis.set_ylabel("Error")
    groups = {"A": [np.asarray([1.0, largest])], "B": [np.asarray([1.0]), np.asarray([1.0]), np.asarray([0.0, 10.0, 12.0])]}
    shown = analysis.evaluation.plots.layout.value_axis(groups, "auto")
    analysis.evaluation.plots.layout.apply_value_axis(axis, shown)
    assert (axis.get_yscale(), shown.note is not None, axis.get_ylabel().endswith("(log scale)")) == ("log" if log else "linear", log, log)
    assert not log or "1 values ≤ 0 cannot be shown" in str(shown.note)  # B's zero, named instead of clipped
    assert analysis.evaluation.plots.layout.value_axis(groups, "log").log  # «Log» whatever the range
    plt.close(figure)


@pytest.mark.parametrize(
    ("groups", "limit"),
    [
        ({"A": [[1.0] * 10 + [100.0]], "B": [[1.0] * 10 + [200.0]]}, 1.2),  # both wide: both are the reference, their whiskers at 1
        ({"A": [[0.0, 0.0]], "B": [[5.0]]}, None),  # a reference top of zero leaves the axis unlimited
        ({"A": [[1.0, 1.0, 1.0, 9.0]], "B": [[50.0, 50.0, 50.0]]}, 3.6),  # A's whisker as Matplotlib draws it: its Q3 of 3
    ],
    ids=["all-wide", "zero-reference", "whisker-at-q3"],
)
def test_linear_limits_a_wide_box_panel_at_1_2_times_its_reference_whiskers(groups: Mapping[str, list[list[float]]], limit: float | None) -> None:
    """The reference groups are those not wide, all where every group is; a non-positive reference top or none below the data, no limit."""
    arrays = {key: [np.asarray(item) for item in items] for key, items in groups.items()}
    assert analysis.evaluation.plots.layout.value_axis(arrays, "linear", boxes=True).limit == (None if limit is None else pytest.approx(limit))


def _axis_figure(calls: list[str], *, wide: bool) -> Callable[..., Any]:
    """Return a draw of one panel, wide or not, that records each value-axis mode it is asked for."""

    def draw(value_axis: str) -> Any:
        calls.append(value_axis)
        figure, axis = plt.subplots()
        layout = analysis.evaluation.plots.layout
        groups = {"A": [np.asarray([1.0, 1.1])], "B": [np.asarray([1.0, 50.0 if wide else 1.2])]}
        layout.apply_value_axis(axis, layout.value_axis(groups, value_axis))
        return figure

    return draw


@pytest.mark.parametrize(("wide", "preset", "other"), [(True, "log", "linear"), (False, "linear", "log")])
@pytest.mark.usefixtures("unencoded_figures")
def test_a_value_axis_view_presets_the_toggle_with_the_scale_its_rule_drew_and_a_click_redraws_in_the_other(
    wide: bool, preset: str, other: str
) -> None:
    """A wide panel loads on «Log», another on «Linear»: one draw under the rule sets the toggle without a second, a click draws its mode."""
    calls: list[str] = []
    state: dict[str, Any] = {}
    view = analysis.evaluation.panel._value_axis_entry(_axis_figure(calls, wide=wide))(export_state=state)
    toggle = next(widget for widget in _widget_tree(view.widget) if isinstance(widget, widgets.ToggleButtons))
    assert (calls, toggle.value) == (["auto"], preset)
    toggle.value = other
    assert (calls, state["fig"].axes[0].get_yscale()) == (["auto", other], other)


def _beyond(axis: Any) -> tuple[list[str], list[Annotation]]:
    """Return the markers of the marks beyond a limited axis and the texts of the axis, captions included."""
    marks = [str(line.get_marker()) for line in axis.get_lines() if str(line.get_marker()).startswith("$")]
    return marks, [text for text in axis.texts if isinstance(text, Annotation)]


def test_a_limited_axis_marks_each_bar_and_box_beyond_it_and_its_caption_counts_the_marks_drawn() -> None:
    """
    Linear: one break per cut bar and one arrow per box beyond, the caption counting exactly these; the key never widens the limit.

    The key of the single panel would cover the bars, so it moves elsewhere and the axis keeps its end at 1.2 x F's bar, so no
    value at or below that end is marked. On «Auto» the bars become points.
    """
    transient = analysis.evaluation.plots.transient
    rows = _summary_rows(
        ("F ID", "chickpea", "f", "fno"), ("U ID", "chickpea", "u", "uno"), normalized_drying_group_macro_rmse=0.1, normalized_rmse_T=0.2
    )
    rows.loc[1, "normalized_rmse_T"] = 5.0
    styles = _table_styles(rows)
    axis = transient.plot_channel_error(rows, state_fields=("T",), styles=styles, value_axis="linear").axes[0]
    assert axis.get_ylim()[1] == pytest.approx(1.2 * 0.2)  # held through the legend fit
    marks, texts = _beyond(axis)
    caption = re.fullmatch(r"(\d+) bars? above the axis: (\S+) at the top with the bar's value", texts[-1].get_text())
    assert caption is not None
    assert (marks, int(caption[1]), caption[2], "5.00" in [text.get_text() for text in texts]) == (["$//$"], 1, "//", True)
    points = transient.plot_channel_error(rows, state_fields=("T",), styles=styles).axes[0]
    assert (points.get_yscale(), len(points.patches), len(points.collections)) == ("log", 0, 2)  # no bar from an arbitrary floor
    cases = _summary_rows(*[("F ID", "lentil", "f", "fno")] * 5, *[("U ID", "lentil", "u", "uno")] * 3, normalized_drying_group_macro_rmse=0.1)
    cases["normalized_rmse_T"] = [0.1, 0.11, 0.12, 0.13, 0.5, 5.0, 5.1, 5.2]
    axis = transient.plot_error_distributions(cases, state_fields=("T",), styles=_table_styles(cases), value_axis="linear").axes[0]
    assert axis.get_ylim()[1] == pytest.approx(1.2 * 0.13)  # from F's upper whisker; its outlier 0.5 and all of U lie above
    marks, texts = _beyond(axis)
    caption = re.fullmatch(r"(\d+) values? of (\d+) box(?:es)? above the axis: (\S+) at the edge with each box's largest value", texts[-1].get_text())
    assert caption is not None
    above = int(np.count_nonzero(cases["normalized_rmse_T"].to_numpy() > axis.get_ylim()[1]))
    assert (marks, int(caption[1]), int(caption[2]), caption[3]) == (["$\\uparrow$"] * 2, above, 2, "↑")


def test_points_beyond_both_edges_of_a_limited_parity_plot_point_out_of_the_corner_and_stack_their_texts() -> None:
    """B's two pairs lie beyond both limited axes: each is a ↗ in the corner, their texts one above the other, never over each other."""
    rows = _endpoint_rows({"A": ((0.01, 0.02),), "B": ((5.0, 8.0), (6.0, 4.0))})
    axis = analysis.evaluation.plots.transient.plot_endpoint_vs_cumulative(rows, styles=_table_styles(rows), value_axis="linear").axes[0]
    assert axis.get_xlim() == axis.get_ylim() == pytest.approx((0.0, 0.024))  # 1.2 x A's largest point on both axes
    marks, texts = _beyond(axis)
    stacked = [text for text in texts if text.get_text() in {"5.00, 8.00", "6.00, 4.00"}]
    assert marks == ["$\\nearrow$"] * 2
    assert len({text.xyann for text in stacked}) == len(stacked) == 2
    assert re.fullmatch(r"2 points beyond the axis: ↗ at the edge with both values", texts[-1].get_text())


def _endpoint_rows(pairs: Mapping[str, Sequence[tuple[float, float]]]) -> pd.DataFrame:
    """Return rolling-origin summary rows of lentil, one run per frame, with each (cumulative, endpoint) pair at horizons 1, 2, ..."""
    rows = [
        _with_provenance(
            pd.DataFrame.from_records(
                {
                    "frame": frame,
                    "material_family": "lentil",
                    "mode": "rolling_origin",
                    "requested_horizon": horizon,
                    "scope": scope,
                    "normalized_drying_group_macro_rmse": value,
                }
                for horizon, pair in enumerate(values, start=1)
                for scope, value in zip(("cumulative", "endpoint"), pair, strict=True)
            ),
            run=frame,
        )
        for frame, values in pairs.items()
    ]
    return pd.concat(rows, ignore_index=True)


def test_the_endpoint_plot_counts_a_pair_without_a_finite_side_and_a_series_without_any_endpoint_instead_of_dropping_them() -> None:
    """A's second pair has an infinite endpoint and B none at all: neither is drawn, all three pairs are counted and B is named."""
    rows = _endpoint_rows({"A": ((0.1, 0.2), (0.3, math.inf)), "B": ((0.2, math.nan), (0.4, math.nan))})
    figure = analysis.evaluation.plots.transient.plot_endpoint_vs_cumulative(rows, styles=_table_styles(rows))
    points = np.concatenate([np.asarray(collection.get_offsets(), dtype=np.float64) for collection in figure.axes[0].collections])
    np.testing.assert_allclose(points, [[0.1, 0.2]])
    note = _figure_note(figure)
    assert "3 pairs with an unavailable or non-finite error not shown" in note
    assert "B: no paired endpoint and cumulative evidence" in note
    for value_axis in ("linear", "log"):  # both axes share one range that holds every drawn point inside its frame
        axis = analysis.evaluation.plots.transient.plot_endpoint_vs_cumulative(rows, styles=_table_styles(rows), value_axis=value_axis).axes[0]
        low, high = axis.get_xlim()
        assert axis.get_ylim() == (low, high), value_axis
        assert low < points.min() < points.max() < high, value_axis


@pytest.mark.parametrize(
    ("side", "expected"),
    [("predicted_states", ["Reference"]), ("reference_states", ["B · Reference", "A1 · Reference"])],
    ids=["prediction", "reference"],
)
def test_series_share_their_reference_unless_the_reference_itself_differs(side: str, expected: list[str]) -> None:
    """
    Same cases and values, but at one time one run voids the grain moisture of case a and the other of case b.

    Voided predictions leave the reference alone, so the runs share one reference key; voiding the reference water of b where
    the other run voids a leaves the window's cases, summaries and counts equal bit for bit, and still not one reference.
    """
    records = {label: (_timed_record("a", 20), _timed_record("b", 20)) for label in ("B", "A1")}
    for label, checkpoint in (("B", "b"), ("A1", "c")):
        for record in records[label]:
            record.identity["checkpoint_identity"] = {"best_checkpoint_sha256": checkpoint}
    states = analysis.evaluation.transient_artifact.STATE_ORDER
    for label, case in (("B", 0), ("A1", 1)):
        getattr(records[label][case], side)[5, [states.index("w_surf"), states.index("w_int")]] = np.nan
    figure = analysis.evaluation.plots.transient.plot_state_trajectory_summary(
        records, state_fields=("w_gr",), styles=_comparison_of(*records["B"], *records["A1"])
    )
    references = [line.get_label() for line in figure.axes[0].get_lines() if str(line.get_label()).endswith("Reference")]
    assert references == expected


def test_the_series_of_a_run_stand_together_in_the_selector_order_of_role_group_then_material() -> None:
    """Interleaved rows of runs M and U come out run by run (first appearance), M's ID group before its material-OOD one, materials alphabetical."""
    rows = _summary_rows(
        *(("M OOD", "chickpea", "m", "fno"), ("U ID", "lentil", "u", "uno"), ("M ID", "lentil", "m", "fno"), ("M ID", "chickpea", "m", "fno"))
    )
    rows.loc[rows["frame"] == "M OOD", "dataset_role"] = "material_ood"
    groups = analysis.evaluation.plots.transient._summary_series(rows)
    order = [(group["frame"].iloc[0], group["material_family"].iloc[0]) for group in groups.values()]
    assert order == [("M ID", "chickpea"), ("M ID", "lentil"), ("M OOD", "chickpea"), ("U ID", "lentil")]


def test_snapshot_headers_count_each_dataset_also_at_zero_and_the_titles_count_nothing() -> None:
    """At 1 h one dataset holds a case and the other none: each map and parity header ends with its own n(t), 0 included, never a sum."""
    transient = analysis.evaluation.plots.transient
    series = {"Lentil, ID": (sequence_record("autonomous_full", "full", case_id="a"),), "Chickpea, ID": ()}
    maps = transient.plot_aggregate_error_maps(series, state_fields=("T",), physical_time=1.0, statistic="mean")
    parity = transient.plot_predicted_vs_reference_channels(series, state_fields=("T",), styles=_STYLES, physical_time=1.0)
    for figure, title in ((maps, maps.get_suptitle()), (parity, _figure_title(parity))):
        assert [axis.get_title() for axis in figure.axes[:2]] == ["Lentil, ID · n(t) = 1", "Chickpea, ID · n(t) = 0"]
        assert not re.search(r"n\(t\)|\bcases?\b", title), title


def test_snapshots_at_a_phase_that_no_context_reached_still_draw_every_context_at_zero_with_its_phase_note() -> None:
    """Every case is censored: the maps and the parity at τ = 0.50 still draw each context, headed n(τ) = 0, and keep the phase note."""
    transient = analysis.evaluation.plots.transient
    series = {
        "Lentil, ID": (_sloped(_timed_record("a", 3), 1.0, reached=False),),
        "Chickpea, ID": (_sloped(_timed_record("b", 3), 1.0, material="chickpea", reached=False),),
    }
    maps = transient.plot_aggregate_error_maps(series, state_fields=("T",), phase=0.5, statistic="mean")
    parity = transient.plot_predicted_vs_reference_channels(series, state_fields=("T",), styles=_STYLES, phase=0.5)
    for figure in (maps, parity):
        assert [axis.get_title() for axis in figure.axes[:2]] == ["Lentil, ID · n(τ) = 0", "Chickpea, ID · n(τ) = 0"]
        texts = [text.get_text() for text in figure.findobj(Text)]
        assert texts.count("No reached case to pool") == len(series)
        assert sum("1 censored not pooled" in text for text in texts) == 1  # the one phase note, a line per context


def test_each_dataset_keeps_one_error_scale_and_one_parity_range_that_its_compared_runs_share() -> None:
    """Runs A and B on lentil ID, A on chickpea OOD with larger errors: the ID columns share a scale and range the OOD one never sets."""
    transient = analysis.evaluation.plots.transient
    channel = analysis.evaluation.transient_artifact.STATE_ORDER.index("T")
    records = {
        "A · Lentil, ID": sequence_record("autonomous_full", "full", case_id="l", material_family="lentil"),
        "B · Lentil, ID": sequence_record("autonomous_full", "full", case_id="l", material_family="lentil"),
        "A · Chickpea, OOD": sequence_record("autonomous_full", "full", case_id="c", material_family="chickpea", dataset_role="material_ood"),
    }
    records["B · Lentil, ID"].identity["checkpoint_identity"] = {"best_checkpoint_sha256": "e" * 64}
    for record, reach in zip(records.values(), (1.0, 2.0, 10.0), strict=True):  # errors ramp from 0 to the reach over the map at 1 h
        record.predicted_states = record.reference_states.copy()
        shape = record.predicted_states[1, channel].shape
        record.predicted_states[1, channel] += np.linspace(0.0, reach, math.prod(shape)).reshape(shape)
    series = {label: (record,) for label, record in records.items()}
    maps = transient.plot_aggregate_error_maps(series, state_fields=("T",), physical_time=1.0, statistic="mean")
    styles = _comparison_of(*records.values())
    parity = transient.plot_predicted_vs_reference_channels(series, state_fields=("T",), styles=styles, physical_time=1.0)
    bands = [tuple(np.asarray(cast("Any", axis.collections[0].norm).boundaries).tolist()) for axis in maps.axes[:3]]
    assert bands[0] == bands[1] != bands[2]
    ranges = [axis.get_xlim() for axis in parity.axes[:3]]
    assert ranges[0] == ranges[1] != ranges[2]


def test_a_whisker_spans_the_10th_to_90th_percentile_of_the_case_means_and_no_two_bands_share_a_time() -> None:
    """Cases a and b predict 2 K and 4 K above their reference; the ID and OOD bands of reference and prediction are staggered."""
    transient = analysis.evaluation.plots.transient
    series = {"ID": (_timed_record("a", 20), _timed_record("b", 20)), "OOD": (_timed_record("c", 20), _timed_record("d", 20))}
    series["ID"][1].predicted_states[1:] = 4.0
    axis = transient.plot_state_trajectory_summary(series, state_fields=("T",), styles=_STYLES).axes[0]
    segments = [collection.get_segments() for collection in axis.collections if isinstance(collection, LineCollection)]
    assert len(segments) == 4  # each series' reference and prediction
    assert all(start[0] == end[0] for band in segments for start, end in band)  # vertical
    times = [float(start[0]) for band in segments for start, _end in band]
    assert len(times) == len(set(times))
    shown = transient._display_state_values("T", np.asarray([2.0, 4.0]), error=False)  # a's and b's prediction
    prediction = segments[1]  # the ID prediction, after the ID reference
    bounds = np.asarray([(start[1], end[1]) for start, end in prediction], dtype=np.float64)
    np.testing.assert_allclose(bounds, np.tile(np.quantile(shown, (0.1, 0.9)), (len(prediction), 1)))


def test_a_band_without_a_finite_bound_at_its_slot_takes_a_free_time_nearby_and_one_finite_at_one_time_keeps_it() -> None:
    """
    Of two bands on six common times, the first takes the slots 0, 2 and 4, the second 1, 3 and 5.

    The first has no finite bound at 2, so it takes 3, the nearest time no whisker holds, since the second has none there either;
    the second keeps 1 and 5. A band finite at one time only keeps that whisker; a band holding it there and at another time
    gives it up, so no two whiskers share a time.
    """
    transient = analysis.evaluation.plots.transient

    def band(size: int, finite: Sequence[int]) -> Any:
        bounds = np.full(size, np.nan)
        bounds[list(finite)] = 1.0
        return transient._ExactTimeSummary(
            np.arange(size, dtype=np.float64), bounds, bounds, bounds + 1.0, np.full(size, 2), np.zeros(size, dtype=np.int64)
        )

    assert [place.tolist() for place in transient._whisker_positions([band(6, (0, 1, 3, 4, 5)), band(6, (1, 5))])] == [[0, 3, 4], [1, 5]]
    assert [place.tolist() for place in transient._whisker_positions([band(4, range(4)), band(4, (2,))])] == [[0], [2]]


def test_rolling_origin_rows_without_a_case_at_any_horizon_keep_every_requested_horizon_tick_on_empty_panels() -> None:
    """Every rolling-origin row counts zero cases: each requested horizon's tick says «no case», both panels stay empty, the note names the series."""
    summary = _horizon_rows(*(("A", "lentil", horizon, math.nan, math.nan, 0) for horizon in (1, 2, "full")))
    figure = analysis.evaluation.plots.transient.plot_horizon_error(summary, styles=_table_styles(summary), steps=_row_steps(summary))
    horizon_axis, elapsed = figure.axes[:2]
    ticks = dict(_horizon_ticks(horizon_axis))
    assert list(ticks) == _HORIZON_TICKS
    assert [ticks[horizon] for horizon in ("1", "2", "full")] == [True, True, True]
    assert not [*horizon_axis.lines, *horizon_axis.collections, *elapsed.lines, *elapsed.collections]
    assert not [*elapsed.get_xticks(), *elapsed.get_yticks(), *horizon_axis.get_yticks()]  # no time span or error value claimed
    assert "Lentil, ID: no case at any horizon" in _figure_note(figure)


def test_matched_budget_panels_follow_mode_and_ascending_horizon_and_join_each_arm_to_a0_alone() -> None:
    """Conditions first seen at horizon 16, then 8 and the full rollout: one titled panel each, in every one A0 joined to A1 and to B per material."""
    comparison = analysis.evaluation.transient_comparison
    spent = {"A0": 0.0, "A1": 8.0, "B": 8.0}
    arms = {name: comparison.TrainingArmEvidence(name, "p", "a", "d", "s", "i", "c", "b", "rollout", spent[name], spent[name], 0.0) for name in spent}
    lineage = comparison.LineageComparison(a0=arms["A0"], a1=arms["A1"], b=arms["B"], primary_comparison="B_vs_A1", separate_comparison="B_vs_A0")
    rows = pd.DataFrame.from_records(
        {
            "comparison_arm": arm,
            "training_compute": spent[arm],
            "optimizer_device_compute": spent[arm],
            "normalized_drying_group_macro_rmse": 0.1,
            "material_family": material,
            "compute_clock": "supervised_transitions",
            "checkpoint_role": "best",
            "mode": mode,
            "requested_horizon": horizon,
            "scope": "cumulative",
        }
        for mode, horizon in (("autonomous_full", "full"), ("rolling_origin", 16), ("rolling_origin", 8))
        for arm in spent
        for material in ("lentil", "chickpea")
    )
    figure = analysis.evaluation.plots.transient.plot_training_performance_vs_compute(_performance(rows, lineage), lineage=lineage)
    panels = [axis for axis in figure.axes if axis.get_visible()]
    full, rolling = map(analysis.presentation.display_labels.evaluation_mode_display_label, ("autonomous_full", "rolling_origin"))
    assert [axis.get_title() for axis in panels] == [full, f"{rolling}, horizon 8", f"{rolling}, horizon 16"]
    for axis in panels:  # never A1 to B at the same budget
        assert [np.asarray(line.get_xdata(), dtype=np.float64).tolist() for line in axis.get_lines()] == [[0.0, 8.0]] * 4


def _stepped_record(
    *,
    step: float,
    case_id: str,
    whole_hour_error: float,
    role: str = "id",
    shift: float = 0.0,
    between: float = 10.0,
    hours: float = 3.0,
    origin: float = 0.0,
    horizon: float | str = "full",
    mode: str | None = None,
) -> SimpleNamespace:
    """
    Return a record of one case evaluated at ``step`` over ``hours`` from ``origin``, erring ``whole_hour_error`` on whole hours.

    It errs ``between`` at the times between whole hours; without ``mode`` the full horizon is the full rollout, another one a
    rolling origin. ``shift`` moves the whole-hour times after the origin, as a chain whose stored times differ within the
    time tolerance.
    """
    count = round(hours / step) + 1
    times = origin + np.arange(count, dtype=np.float64) * step
    whole = np.isclose(times % 1.0, 0.0)
    mode = mode or ("autonomous_full" if horizon == "full" else "rolling_origin")
    record = sequence_record(mode, horizon, case_id=case_id, length=count, dataset_role=role)
    record.dataset_role = role
    record.origin_index = round(origin / step)
    record.identity["evaluation_step"] = {"time_step_h": step, "step_mode": "trained_step", "stored_interval_h": 0.25}
    record.physical_times = np.where(whole & (times > origin), times + shift, times)
    errors = np.where(whole, whole_hour_error, between)
    errors[0] = 0.0
    record.predicted_states = (record.reference_states + errors[:, None, None, None]).astype(np.float32)
    return record


def _holds_array(value: object) -> bool:
    """Return whether ``value`` is a NumPy array or holds one in a dataclass field, mapping or sequence."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, dict):
        return any(_holds_array(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_array(item) for item in value)
    return isinstance(value, np.ndarray)


def test_frames_of_one_role_evaluated_at_different_steps_score_on_their_common_times_role_by_role(tmp_path: Path) -> None:
    """
    A 1 h and a 0.25 h run, each with an ID and a material-OOD frame of different cases, score each role on the whole hours only.

    The quarter-hour run's whole hours lie 0.6 µh off the hourly ones, across a tolerance-sized rounding bin; its errors between
    whole hours (10) never enter, so its cumulative and endpoint errors are its whole-hour errors.
    """
    frames = {}
    for run, step, shift, errors in (("hourly", 1.0, 0.0, (1.0, 3.0)), ("quarter", 0.25, 6e-7, (2.0, 4.0))):
        for (role, case_id), error in zip((("id", "id-case"), ("material_ood", "ood-case")), errors, strict=True):
            record = _stepped_record(step=step, role=role, case_id=case_id, whole_hour_error=error, shift=shift)
            frames[f"{run} {role}"] = production_frame((record,), artifact_root=str(tmp_path / run / role), dataset_role=role)
    evaluation = session.TransientEvaluationSession(frames)
    table = evaluation.dataset_dataframe(modes=("autonomous_full",)).set_index(["frame", "scope"])
    expected = {"hourly id": 1.0, "hourly material_ood": 3.0, "quarter id": 2.0, "quarter material_ood": 4.0}
    for scope in ("cumulative", "endpoint"):
        observed = {frame: table.loc[(frame, scope), "physical_rmse_T"] for frame in expected}
        assert observed == pytest.approx(expected), scope
    assert set(table["contributing_record_count"]) == {1}
    evaluation.close()


def test_frames_of_one_role_at_different_steps_without_paired_cases_are_refused_at_every_score(tmp_path: Path) -> None:
    """An ID case of the 1 h frame the 0.25 h frame lacks refuses the common-time join, again on the next score, never a fallback."""
    frames = {
        f"{step} id": production_frame((_stepped_record(step=step, case_id=case_id, whole_hour_error=1.0),), artifact_root=str(tmp_path / str(step)))
        for step, case_id in ((1.0, "hourly-case"), (0.25, "quarter-case"))
    }
    evaluation = session.TransientEvaluationSession(frames)
    for _attempt in range(2):
        with pytest.raises(ValueError, match="different exact case memberships"):
            evaluation.dataset_dataframe(modes=("autonomous_full",))
    evaluation.close()


def test_a_case_whose_chains_share_no_time_after_the_origin_is_an_unavailable_case_row_and_refuses_every_field_error(tmp_path: Path) -> None:
    """
    A 2 h and a 3 h frame: case a reaches 6 h at both steps, case b only 4 h, so its chains (0, 2, 4 h and 0, 3 h) share no time.

    Case b is never dropped: its case rows and the field errors of its population stand unavailable with their reason, and the
    ranking, the views of field errors, of every case too, and the matched-compute frame refuse naming it and both frames, where case a
    alone would rank.
    """
    frames = {
        f"{step:g} h": production_frame(
            tuple(_stepped_record(step=step, case_id=case_id, whole_hour_error=1.0, hours=hours) for case_id, hours in (("a", 6.0), ("b", 4.0))),
            artifact_root=str(tmp_path / f"{step:g}"),
        )
        for step in (2.0, 3.0)
    }
    evaluation = session.TransientEvaluationSession(frames)
    rows = evaluation.case_dataframe(modes=("autonomous_full",)).set_index(["frame", "case_id", "scope"])
    for frame in frames:
        for scope in ("cumulative", "endpoint"):
            gap = cast("Any", rows.xs((frame, "b", scope)))
            assert gap["unavailable_reason"] == "no_common_time_after_origin"
            assert (gap["contributing_record_count"], gap["unavailable_case_count"]) == (0, 1)
            assert pd.isna(gap["physical_rmse_T"])
            assert rows.loc[(frame, "a", scope), "physical_rmse_T"] == pytest.approx(1.0)
            assert pd.isna(rows.loc[(frame, "a", scope), "unavailable_reason"])
    for summary in evaluation.summaries():  # case a alone is no population: its material has no field error, but both drying outcomes
        assert (summary.field_metrics, summary.metric_support["unavailable_reason"]) == (None, "no_common_time_after_origin")
        assert (summary.contributing_case_count, summary.unavailable_case_count, summary.target.available_count) == (1, 1, 2)
    performance = analysis.evaluation.workflow._transient_performance_frame
    for score in (
        evaluation.field_error_dataframe,
        lambda: evaluation.selection_errors("2 h"),
        lambda: evaluation.selection_objective("3 h"),
        lambda: performance(evaluation, loaded_runs=(), display_labels=(), lineage=cast("Any", SimpleNamespace())),
    ):
        with pytest.raises(ValueError, match=r"'2 h': 'b' at 0 h \(autonomous_full, full\); '3 h': 'b' at 0 h \(autonomous_full, full\)"):
            score()
    sections = evaluation_panel._build_transient_sections(session=evaluation, comparison=True, selection_state=None, training_histories=dict)
    entries = {title: build for views, _name in sections.values() for title, build, _stem in views}

    def refusal(title: str) -> str:
        """Return the error an entry raises or, where it keeps its controls, shows in the place of its figure."""
        try:
            return unescape(entries[title]().failure.widget.value)
        except ValueError as error:
            return str(error)

    worst = "Worst per-channel cases"
    for title in ("Global error distribution", f"{worst} (tables)", f"{worst} (field plots)", "Accuracy vs measured runtime"):
        assert "'2 h': 'b' at 0 h (autonomous_full, full); '3 h': 'b' at 0 h (autonomous_full, full)" in refusal(title), title
    evaluation.close()


def test_a_late_rolling_origin_without_a_common_time_after_it_is_an_unavailable_row_and_refuses_the_views_of_field_errors(tmp_path: Path) -> None:
    """
    A 1 h and a 0.25 h frame share the whole hours to 3 h; the quarter frame's late rolling origin at 3 h has only quarter hours left.

    That origin is never dropped: its case rows stand unavailable with the reason and the origin, its summary with the reason, and the views
    of field errors, the horizon plot and the matched-compute frame among them, refuse naming the frame, case and origin, while the full
    rollouts still reduce and rank. The quarter frame's one-step and 0.5 h records, whose horizons are no whole multiple of 1 h, stay out
    of the comparison and are no gap.
    """
    frames = {}
    for step, error, hours in ((1.0, 1.0, 3.0), (0.25, 2.0, 3.75)):
        windows: list[dict[str, Any]] = [
            {"hours": hours},
            {"origin": 1.0, "hours": 2.0, "horizon": 2.0},
            {"origin": 1.0 - step, "hours": step, "horizon": step, "mode": "teacher_forced_one_step"},
        ]
        if step == 0.25:
            windows += [{"hours": 0.5, "horizon": 0.5}, {"origin": 3.0, "hours": 0.75, "horizon": "full", "mode": "rolling_origin"}]
        records = tuple(_stepped_record(step=step, case_id="case", whole_hour_error=error, **window) for window in windows)
        frames[f"{step:g} h"] = production_frame(records, artifact_root=str(tmp_path / f"{step:g}"))
    evaluation = session.TransientEvaluationSession(frames)
    rows = evaluation.case_dataframe().set_index(["frame", "mode", "origin_index", "scope"])
    assert {key[:3] for key in rows.index} == {
        *(("1 h", mode, origin) for mode, origin in (("autonomous_full", 0), ("rolling_origin", 1), ("teacher_forced_one_step", 0))),
        *(("0.25 h", mode, origin) for mode, origin in (("autonomous_full", 0), ("rolling_origin", 4), ("rolling_origin", 12))),
    }
    for scope in ("cumulative", "endpoint"):
        gap = cast("Any", rows.xs(("0.25 h", "rolling_origin", 12, scope)))
        assert (gap["unavailable_reason"], gap["origin_time_min"], gap["contributing_record_count"]) == ("no_common_time_after_origin", 3.0, 0)
        assert pd.isna(gap["physical_rmse_T"])
        assert rows.loc[("0.25 h", "rolling_origin", 4, scope), "physical_rmse_T"] == pytest.approx(2.0)
    assert math.isfinite(evaluation.selection_objective("0.25 h"))
    assert {summary.frame for summary in evaluation.summaries(modes=("teacher_forced_one_step",))} == {"1 h"}
    summary = evaluation.dataset_dataframe().set_index(["frame", "mode", "requested_horizon", "scope"])
    late = cast("Any", summary.xs(("0.25 h", "rolling_origin", "full", "cumulative")))
    assert (late["unavailable_reason"], late["contributing_case_count"], late["unavailable_case_count"]) == ("no_common_time_after_origin", 0, 1)
    assert pd.isna(late["physical_rmse_T"])
    assert summary.loc[("0.25 h", "rolling_origin", 2.0, "cumulative"), "physical_rmse_T"] == pytest.approx(2.0)
    sections = evaluation_panel._build_transient_sections(session=evaluation, comparison=True, selection_state=None, training_histories=dict)
    (horizon_plot,) = (view for title, view, _stem in sections["temporal_rollout"][0] if title == "Error vs rollout horizon")
    performance = analysis.evaluation.workflow._transient_performance_frame
    for score in (
        evaluation.field_error_dataframe,
        horizon_plot,
        lambda: performance(evaluation, loaded_runs=(), display_labels=(), lineage=cast("Any", SimpleNamespace())),
    ):
        with pytest.raises(ValueError, match=r"'0.25 h': 'case' at 3 h \(rolling_origin, full\)"):
            score()
    evaluation.close()


def test_an_unavailable_horizon_not_every_step_evaluates_stays_out_of_the_summaries_while_a_shared_one_keeps_its_count(tmp_path: Path) -> None:
    """
    A 1 h and a 0.25 h frame list the horizons of their step unavailable at the late origin: 0.25 h only at 0.25 h, 2 h at both.

    The 0.25 h horizon, which 1 h cannot evaluate, stays out of every summary as its records stay out of the join, also where
    the quarter frame's inventory holds it; the 2 h horizon keeps each frame's unavailable case. Alone, the quarter frame keeps it.
    """
    frames = {}
    for step, error in ((1.0, 1.0), (0.25, 2.0)):
        windows: tuple[dict[str, Any], ...] = ({}, {"origin": 1.0, "hours": 2.0, "horizon": 2.0})
        records = tuple(_stepped_record(step=step, case_id="case", whole_hour_error=error, **window) for window in windows)
        frames[f"{step:g} h"] = _edited(
            production_frame(records, artifact_root=str(tmp_path / f"{step:g}")),
            unavailable_horizons=tuple(
                {"case_id": "case", "origin_time_h": 3.0, "requested_horizon": horizon, "reason": "origin_without_future_support"}
                for horizon in (0.25, 2.0)
                if analysis.evaluation.transient_artifact.horizon_applies(horizon, step)
            ),
        )
    evaluation = session.TransientEvaluationSession(frames)
    counts = {
        (summary.frame, summary.requested_horizon, summary.scope): (summary.contributing_case_count, summary.unavailable_case_count)
        for summary in evaluation.summaries(modes=("rolling_origin",))
    }
    assert counts == {(frame, 2.0, scope): (1, 1) for frame in frames for scope in ("cumulative", "endpoint")}
    evaluation.close()
    alone = session.TransientEvaluationSession({"0.25 h": frames["0.25 h"]})
    assert {summary.requested_horizon for summary in alone.summaries(modes=("rolling_origin",))} == {0.25, 2.0}
    alone.close()


def test_common_times_match_each_time_to_its_nearest_neighbour_on_the_sorted_axis_within_the_tolerance() -> None:
    """Times just inside the tolerance above and below a whole hour match, one just past it and one between whole hours do not."""
    tolerance = domain.time_axis.TIME_TOLERANCE_H
    hours = np.arange(4.0)
    quarters = np.asarray([0.0, 0.25, 1.0 + 0.9 * tolerance, 2.0 - 0.9 * tolerance, 2.6, 3.0 + 1.1 * tolerance, 3.75])
    assert session._matched(quarters, hours).tolist() == [True, False, True, True, False, False, False]
    assert session._matched(hours, quarters).tolist() == [True, True, True, False]


def test_a_role_at_two_steps_reports_b_on_the_common_times_and_c_unavailable_never_the_native_step_pipeline_errors(tmp_path: Path) -> None:
    """
    A 1 h and a 0.25 h frame, both with persisted C, give the same pipeline evidence whatever the quarter frame errs between hours.

    The artifact persists C only as native-step statistics, so C/A and C/B are unavailable with their reason and B/A is each
    frame's objective on the common whole hours; the persisted values, which the quarter-hour errors change, never show.
    """
    evidence = []
    for between, persisted in ((10.0, 0.5), (50.0, 5.0)):
        frames = {}
        for step, error in ((1.0, 1.0), (0.25, 2.0)):
            record = _stepped_record(step=step, case_id="case", whole_hour_error=error, between=between)
            frame = production_frame((record,), artifact_root=str(tmp_path / f"{between}-{step}"))
            frames[f"{step:g} h"] = _with_branch(
                frame,
                "evaluation",
                pipeline_analysis={
                    "c_available": True,
                    "fabricated_prediction_count": 0,
                    "upstream_airflow_error": 0.1,
                    "metrics": {
                        "normalized_drying_group_macro_rmse": {
                            "drying_surrogate_error": persisted,
                            "complete_pipeline_error": 1.5 * persisted,
                            "airflow_substitution_discrepancy": 0.5 * persisted,
                        }
                    },
                    "classical": {"fast": _classical_counts(1, 0, 0, error=persisted)},
                },
            )
        evaluation = session.TransientEvaluationSession(frames)
        evidence.append(evaluation.pipeline_degradation())
        for name, item in evidence[-1].items():
            assert (item.c_available, item.c_unavailable_reason) == (False, "c_samples_not_persisted_for_common_times")
            assert (item.complete_pipeline_error, item.airflow_substitution_discrepancy, item.upstream_airflow_error) == (None, None, 0.1)
            assert (item.classical, item.drying_time_errors) == ({}, {})  # D persists at the native step alone, as C
            assert item.classical_unavailable_reason == "c_samples_not_persisted_for_common_times"
            assert item.drying_surrogate_error == evaluation.selection_objective(name)
        evaluation.close()
    assert list(evidence[0]) == ["1 h", "0.25 h"]
    assert evidence[0] == evidence[1]


def test_a_common_time_join_keeps_no_state_arrays_and_a_view_reads_the_native_records_again(tmp_path: Path) -> None:
    """
    A 1 h and a 0.25 h frame, each with a full rollout and a 2 h rolling origin per case, score on the whole hours alone.

    The join reduces each case's records to statistics as it opens the case, so no scored record keeps a state array and
    overlapping rolling-origin records never multiply retained trajectory data; a view that needs samples reads the native
    records, all quarter hours, again.
    """
    frames = {}
    windows: tuple[dict[str, Any], ...] = ({}, {"origin": 1.0, "hours": 2.0, "horizon": 2.0})
    for step, error in ((1.0, 1.0), (0.25, 2.0)):
        records = tuple(_stepped_record(step=step, case_id=case_id, whole_hour_error=error, **window) for case_id in ("a", "b") for window in windows)
        frames[f"{step:g} h"] = production_frame(records, artifact_root=str(tmp_path / f"{step:g}"))
    evaluation = session.TransientEvaluationSession(frames)
    table = evaluation.dataset_dataframe(modes=("autonomous_full", "rolling_origin")).set_index(["frame", "mode", "requested_horizon", "scope"])
    for frame, error in (("1 h", 1.0), ("0.25 h", 2.0)):
        for mode, horizon in (("autonomous_full", "full"), ("rolling_origin", 2.0)):
            for scope in ("cumulative", "endpoint"):
                assert table.loc[(frame, mode, horizon, scope), "physical_rmse_T"] == pytest.approx(error)
        assert len(evaluation.case_dataframe(modes=("rolling_origin",)).query("frame == @frame")) == 4
        assert not any(_holds_array(record) for record in evaluation._scored_records(frame))
    assert [len(record.physical_times) for record in evaluation.full_autonomous_records("0.25 h")] == [13, 13]
    evaluation.close()


def _quarter_and_two_hour_frames(tmp_path: Path, *, coarse_rolling: bool = True, late_full: bool = False) -> dict[str, TransientEvaluationInput]:
    """
    Return a 0.25 h and a 2 h frame of one 7 h case, whose rolling origins 0, 3 and 6 h lie on the quarter chain, 3 h off the 2 h one.

    Each holds its full rollout and a 2 h rolling origin at 0 h (the 2 h frame only with ``coarse_rolling``), the quarter frame
    another at 3 h, and with ``late_full`` a full-horizon rolling origin at 6 h, which the 2 h chain ending at 6 h cannot hold.
    Their entries: the 2 h horizon at 6 h exceeds the quarter frame's case and has no future on the 2 h chain; the quarter
    frame's 8 h horizon at 3 h exceeds the case, and the 2 h frame lists its 4 h horizon at 3 h off its chain.
    """
    exceeds = "requested_fixed_horizon_exceeds_case_future_support"
    entries = {
        0.25: ((6.0, 2.0, exceeds), (3.0, 8.0, exceeds)),
        2.0: ((6.0, 2.0, "origin_without_future_support"), (3.0, 4.0, "origin_not_on_evaluated_chain")),
    }
    frames = {}
    for step, hours, error in ((0.25, 7.0, 2.0), (2.0, 6.0, 1.0)):
        windows: list[dict[str, Any]] = [{"hours": hours}]
        windows += [{"hours": 2.0, "horizon": 2.0}] if coarse_rolling or step == 0.25 else []
        windows += [{"origin": 3.0, "hours": 2.0, "horizon": 2.0}] if step == 0.25 else []
        windows += [{"origin": 6.0, "hours": 1.0, "mode": "rolling_origin"}] if late_full and step == 0.25 else []
        records = tuple(_stepped_record(step=step, case_id="case", whole_hour_error=error, **window) for window in windows)
        frames[f"{step:g} h"] = _edited(
            production_frame(records, artifact_root=str(tmp_path / f"{step:g}")),
            unavailable_horizons=tuple(
                {"case_id": "case", "origin_time_h": origin, "requested_horizon": horizon, "reason": reason}
                for origin, horizon, reason in entries[step]
            ),
        )
    return frames


def test_an_origin_off_a_coarser_chain_stays_out_with_its_entries_while_the_origins_on_every_chain_are_compared(tmp_path: Path) -> None:
    """
    A 0.25 h and a 2 h frame of a 7 h case: its rolling origin at 3 h lies on the quarter chain only, 0 and 6 h on both.

    The quarter frame's record and entry at 3 h stay out of the comparison, as the 2 h frame's entry off its chain does, so none
    adds a record, a requested horizon or a missing case; at 0 h each frame's record is compared, and at 6 h each frame's 2 h
    horizon counts its missing case.
    """
    frames = _quarter_and_two_hour_frames(tmp_path)
    evaluation = session.TransientEvaluationSession(frames)
    counts = {
        (item.frame, item.requested_horizon, item.scope): (item.contributing_record_count, item.unavailable_case_count, item.origin_time_max)
        for item in evaluation.summaries(modes=("rolling_origin",))
    }
    assert counts == {(frame, 2.0, scope): (1, 1, 0.0) for frame in frames for scope in ("cumulative", "endpoint")}
    rows = evaluation.case_dataframe(modes=("rolling_origin",))
    assert set(zip(rows["frame"], rows["origin_index"], strict=True)) == {("0.25 h", 0), ("2 h", 0)}
    evaluation.close()


def test_a_compared_record_without_its_counterpart_in_every_frame_is_an_unavailable_row_and_refuses_the_views_of_field_errors(tmp_path: Path) -> None:
    """
    The same frames without the 2 h frame's rolling record: the quarter frame's rolling record at 0 h has no counterpart there.

    It is never scored alone: its case rows and its summary stand unavailable with the reason, the summary counting its case once beside the
    entry at 6 h, and the views of field errors refuse naming the frame, case and origin and the frame without the counterpart, while the
    full rollouts, paired in both frames, still rank.
    """
    evaluation = session.TransientEvaluationSession(_quarter_and_two_hour_frames(tmp_path, coarse_rolling=False))
    rows = evaluation.case_dataframe(modes=("rolling_origin",))
    assert rows[["frame", "origin_index", "scope"]].to_records(index=False).tolist() == [("0.25 h", 0, "cumulative"), ("0.25 h", 0, "endpoint")]
    assert set(zip(rows["unavailable_reason"], rows["contributing_record_count"], rows["unavailable_case_count"], strict=True)) == {
        ("counterpart_missing_in_frame", 0, 1)
    }
    assert rows["physical_rmse_T"].isna().all()
    assert all(math.isfinite(evaluation.selection_objective(frame)) for frame in evaluation.frame_names)
    summaries = [item for item in evaluation.summaries() if (item.frame, item.mode) == ("0.25 h", "rolling_origin")]
    assert {(item.metric_support["unavailable_reason"], item.contributing_case_count, item.unavailable_case_count) for item in summaries} == {
        ("counterpart_missing_in_frame", 0, 1)
    }
    with pytest.raises(ValueError, match=r"'0.25 h': 'case' at 0 h \(rolling_origin, 2.0\) without its counterpart in '2 h'"):
        evaluation.field_error_dataframe()
    evaluation.close()


def test_a_record_without_a_common_later_time_and_without_its_counterpart_keeps_its_row_reason_and_its_refusal_names_the_frame(
    tmp_path: Path,
) -> None:
    """The quarter frame's full-horizon rolling origin at 6 h has no common time after it and no record at 6 h in the 2 h frame."""
    evaluation = session.TransientEvaluationSession(_quarter_and_two_hour_frames(tmp_path, late_full=True))
    rows = evaluation.case_dataframe(modes=("rolling_origin",))
    late = rows.loc[rows["origin_time_min"] == 6.0]
    assert set(late["unavailable_reason"]) == {"no_common_time_after_origin"}
    with pytest.raises(ValueError, match=r"'0.25 h': 'case' at 6 h \(rolling_origin, full\) without its counterpart in '2 h'"):
        evaluation.field_error_dataframe()
    evaluation.close()


def test_the_drying_table_lists_reference_prediction_and_difference_of_every_measure_and_leaves_a_missing_side_blank(tmp_path: Path) -> None:
    """
    One case reaches the target at 2 h (COMSOL) and 1 h (prediction); of the other, the prediction never does and one measure has no value.

    The case rows hold each side and prediction minus reference, the table one row per side; a value a side lacks is missing in the
    difference too. A rolling origin has no measures.
    """
    names = domain.drying_measures.MEASURES
    reached, censored = (sequence_record("autonomous_full", "full", case_id=case_id) for case_id in ("lentil__case_0001", "lentil__case_0002"))
    for record in (reached, censored):
        record.target.update(reference_reached=True, reference_time_to_target=2.0, reference_final_gap=-0.05)
        record.target["measures"] = {side: dict.fromkeys(names, value) for side, value in (("reference", 4.0), ("predicted", 3.0))}
    censored.target.update(predicted_reached=False, predicted_time_to_target=None, predicted_final_gap=0.1)
    censored.target["predicted_course"].update(time_hours=[0.0, 168.0], outside_bounds_time=40.0)
    censored.target["measures"]["predicted"]["damp_air_hours_max"] = None
    rolling = sequence_record("rolling_origin", 1, case_id="lentil__case_0001")
    evaluation = session.TransientEvaluationSession({"A ID": production_frame((reached, censored, rolling), artifact_root=str(tmp_path / "a"))})
    try:
        rows = evaluation.case_dataframe().query("scope == 'cumulative'").to_dict("records")
        table = evaluation_panel._transient_drying_table(evaluation, {"A ID": evaluation_panel.FrameRun("FNO", named=True)})
    finally:
        evaluation.close()
    cases = {(row["case_id"], row["mode"]): row for row in rows}
    first, second = (cases[case_id, "autonomous_full"] for case_id in ("lentil__case_0001", "lentil__case_0002"))
    assert [first[f"{side}_time_to_target"] for side in ("reference", "predicted", "error")] == [2.0, 1.0, -1.0]
    assert all([first[f"{side}_{name}"] for side in ("reference", "predicted", "error")] == [4.0, 3.0, -1.0] for name in names)
    assert all(pd.isna(second[f"{side}_{name}"]) for side in ("predicted", "error") for name in ("time_to_target", "damp_air_hours_max"))
    assert second["error_heat_kwh"] == -1.0
    assert pd.isna(cases["lentil__case_0001", "rolling_origin"]["reference_heat_kwh"])
    assert table["Values"].tolist() == ["COMSOL", "Prediction", "Difference"] * 2
    assert table["Run"].unique().tolist() == ["FNO"]
    assert table["Target"].tolist() == ["reached", "reached", "", "reached", "not reached within 168 h", ""]
    assert second["predicted_outside_bounds_h"] == 40.0
    np.testing.assert_array_equal(table["Outside bounds since [h]"].to_numpy(dtype=np.float64), [math.nan] * 4 + [40.0, math.nan])
    assert table["Heat [kWh]"].tolist() == [4.0, 3.0, -1.0] * 2
    assert table["Drying time [h]"].isna().tolist() == [False, False, False, False, True, True]
    assert table["Final wet share minus limit [1]"].tolist() == pytest.approx([-0.05, -0.1, -0.05, -0.05, 0.1, 0.15])
    np.testing.assert_array_equal(table["Moisture of the wettest grain, points wet basis"].to_numpy(dtype=np.float64), [math.nan, math.nan, 0.5] * 2)


def test_the_drying_table_leaves_the_measures_of_a_lost_prediction_blank_beside_the_comsol_value(tmp_path: Path) -> None:
    """The prediction, non-finite before its target, has no measure beside the COMSOL value."""
    lost = sequence_record("autonomous_full", "full", case_id="lentil")
    lost.target.update(predicted_available=False, predicted_reached=False, predicted_time_to_target=None)
    lost.target["measures"] = {"reference": dict.fromkeys(domain.drying_measures.MEASURES, 1.0), "predicted": None}
    evaluation = session.TransientEvaluationSession({"A": production_frame((lost,), artifact_root=str(tmp_path / "a"))})
    try:
        table = evaluation_panel._transient_drying_table(evaluation)
    finally:
        evaluation.close()
    longest = table["Exposure to air above 70 % RH, longest in the bed [h]"].tolist()
    assert longest[0] == 1.0
    assert all(pd.isna(value) for value in longest[1:])
    assert table["Target"].tolist()[1] == "non-finite at 2 h"


def test_the_invalid_states_of_a_run_are_shared_over_the_sum_of_its_cases_and_materials_beside_the_affected_cases(tmp_path: Path) -> None:
    """One lentil case of 2 states has 1 invalid, one chickpea case of 20 states 5 and another of 2 none: 6 of 24, not the mean of the shares."""
    frames = {}
    for run, counts in (("A", ((1, 2), (5, 20), (0, 2))), ("B", ((0, 2), (0, 20), (0, 2)))):
        records = tuple(
            sequence_record("autonomous_full", "full", case_id=f"case-{index}", material_family="lentil" if index == 0 else "chickpea")
            for index in range(len(counts))
        )
        for record, (invalid, expected) in zip(records, counts, strict=True):
            record.target["predicted_course"].update(invalid_state_count=invalid, expected_state_count=expected)
        frames[run] = production_frame(records, artifact_root=str(tmp_path / run))
    evaluation = session.TransientEvaluationSession(frames)
    try:
        table = evaluation_panel._transient_invalid_state_table(evaluation)
        cases = evaluation.case_dataframe(modes=("autonomous_full",)).query("scope == 'cumulative' and frame == 'A'")
        groups = evaluation.dataset_dataframe(modes=("autonomous_full",)).query("scope == 'cumulative' and frame == 'A'")
    finally:
        evaluation.close()
    assert cases["invalid_state_share"].tolist() == [0.5, 0.25, 0.0]
    assert groups.set_index("material_family")["invalid_state_share"].to_dict() == {"lentil": 0.5, "chickpea": pytest.approx(5 / 22)}
    assert table.to_numpy().tolist() == [["A · ID", 0.25, 6, 24, 2, 3], ["B · ID", 0.0, 0, 24, 0, 3]]


def test_the_summary_averages_the_absolute_moisture_errors_of_the_wet_end_over_the_cases_that_have_one() -> None:
    """Errors of -3 and 1 points give 2; a case lost before the end of its reference and a rolling origin have none and do not count."""
    full = [sequence_record("autonomous_full", "full", case_id=name) for name in "abc"]
    for record, error in zip(full, (-3.0, 1.0, None), strict=True):
        record.target["wet_tail_error_points"] = error
    outcomes = session._drying_outcomes((*full, sequence_record("rolling_origin", 1)))
    assert (outcomes["wet_tail_error_count"], outcomes["wet_tail_error_points_mae"]) == (2, 2.0)
    assert (outcomes["invalid_state_count"], outcomes["expected_state_count"]) == (0, 6)


def test_across_steps_the_drying_table_shows_the_drying_time_and_the_end_of_the_measures_of_each_runs_own_steps(tmp_path: Path) -> None:
    """
    A 0.25 h prediction, dry from 1.5 h, crosses the limit 0.5 at 1.375 h on its own samples, on the common hours it would at 1.5 h.

    The table shows 1.375 h as its drying time and as the end of its measures. The 1 h prediction never reaches the target: it has no
    drying time, and its measures end at its last time of 3 h.
    """
    frames = {}
    for step, dry_from, own_time, own_end in ((1.0, math.inf, None, 3.0), (0.25, 1.5, 1.375, 1.375)):
        record = _stepped_record(step=step, case_id="case", whole_hour_error=1.0)
        record.predicted_states[:, 2:4] = np.where(record.physical_times < dry_from, 50.0, 0.0)[:, None, None, None]
        record.target.update(reference_reached=True, reference_time_to_target=2.0, reference_final_gap=-0.05, reference_final_time=3.0)
        record.target.update(predicted_reached=own_time is not None, predicted_time_to_target=own_time)
        ends = {"reference": 2.0, "predicted": own_end}
        record.target["measures"] = {side: dict.fromkeys(domain.drying_measures.MEASURES, 1.0) | {"end_h": end} for side, end in ends.items()}
        frames[f"{step:g} h"] = production_frame((record,), artifact_root=str(tmp_path / f"{step:g}"))
    evaluation = session.TransientEvaluationSession(frames)
    try:
        table = evaluation_panel._transient_drying_table(evaluation)
    finally:
        evaluation.close()
    assert list(zip(table["Run"], table["Values"], strict=True)) == [(run, side) for run in frames for side in ("COMSOL", "Prediction", "Difference")]
    shown = table[["Drying time [h]", "Measures integrated up to [h]"]].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(shown, [[2.0, 2.0], [np.nan, 3.0], [np.nan, 1.0], [2.0, 2.0], [1.375, 1.375], [-0.625, -0.625]])


def test_across_steps_without_a_shared_later_time_the_drying_table_keeps_the_stored_drying_times_and_measures(tmp_path: Path) -> None:
    """
    A case of 4 h at steps of 2 h and 3 h (0, 2, 4 h and 0, 3 h) shares no time after its origin, so nothing is read on common times.

    The prediction has no final wet share there; that of COMSOL, the drying times, the measures and their ends are those each rollout stored.
    """
    frames = {}
    for step, heat in ((2.0, 3.0), (3.0, 5.0)):
        record = _stepped_record(step=step, case_id="case", whole_hour_error=1.0, hours=4.0)
        record.target.update(reference_reached=True, reference_time_to_target=2.5, reference_final_gap=-0.05, reference_final_time=4.0)
        sides = {"reference": {"end_h": 2.5, "heat_kwh": 4.0}, "predicted": {"end_h": 1.0, "heat_kwh": heat}}
        record.target["measures"] = {side: dict.fromkeys(domain.drying_measures.MEASURES, 1.0) | values for side, values in sides.items()}
        frames[f"{step:g} h"] = production_frame((record,), artifact_root=str(tmp_path / f"{step:g}"))
    evaluation = session.TransientEvaluationSession(frames)
    try:
        table = evaluation_panel._transient_drying_table(evaluation)
    finally:
        evaluation.close()
    shown = table[["Drying time [h]", "Final wet share minus limit [1]", "Measures integrated up to [h]", "Heat [kWh]"]].to_numpy(dtype=np.float64)
    blank = np.nan
    per_frame = ([[2.5, -0.05, 2.5, 4.0], [1.0, blank, 1.0, heat], [-1.5, blank, -1.5, heat - 4.0]] for heat in (3.0, 5.0))
    np.testing.assert_allclose(shown, [row for rows in per_frame for row in rows])


def test_across_steps_the_summaries_and_case_rows_keep_each_runs_drying_time_and_read_the_final_gap_on_the_common_times(tmp_path: Path) -> None:
    """
    A 1 h and a 0.25 h prediction at the target from 1 h and from 1.5 h, against a reference that reaches it at 2 h over 3 h.

    Across steps the summaries and case rows keep the crossing each has on its own steps, 0.5 h and 1.375 h: the time-to-target
    errors are -1.5 h and -0.625 h. Each final gap is that of the last common hour, 3 h (bed dry, -0.5); the reference final gap and
    the reference completion stay as persisted.
    """
    frames = {}
    for step, dry_from, own_time in ((1.0, 1.0, 0.5), (0.25, 1.5, 1.375)):
        record = _stepped_record(step=step, case_id="case", whole_hour_error=1.0)
        # Grain water of 50 kg/m³ over the 100 kg/m³ dry bulk density lies above the target: the whole bed is wet until dry_from.
        record.predicted_states[:, 2:4] = np.where(record.physical_times < dry_from, 50.0, 0.0)[:, None, None, None]
        record.target.update(reference_reached=True, reference_time_to_target=2.0, reference_final_gap=-0.05, reference_final_time=3.0)
        record.target["predicted_time_to_target"] = own_time
        frames[f"{step:g} h"] = production_frame((record,), artifact_root=str(tmp_path / f"{step:g}"))
    columns = (
        "target_available_count",
        "predicted_reached_count",
        "target_time_error_count",
        "target_time_error_mean",
        "predicted_final_target_gap_mean",
        "target_gap_count",
        "reference_final_target_gap_mean",
    )

    expected = {"1 h": (1, 1, 1, -1.5, -0.5, 1, -0.05), "0.25 h": (1, 1, 1, -0.625, -0.5, 1, -0.05)}

    across = session.TransientEvaluationSession(frames)
    for table in (across.dataset_dataframe(modes=("autonomous_full",)), across.case_dataframe(modes=("autonomous_full",))):
        rows = [(row["frame"], row["scope"], tuple(row[name] for name in columns)) for row in table.to_dict("records")]
        assert sorted((frame, scope) for frame, scope, _values in rows) == sorted(
            (frame, scope) for frame in expected for scope in ("cumulative", "endpoint")
        )
        assert all(values == expected[frame] for frame, _scope, values in rows)
    assert [session.reference_completion(record) for frame in frames for record in across._scored_records(frame)] == ["reached", "reached"]
    across.close()
