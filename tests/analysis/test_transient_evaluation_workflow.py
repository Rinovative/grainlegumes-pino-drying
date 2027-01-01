"""Protect task-aware transient workflow dispatch and role admission.

Responsibilities:
  - Check transient dispatch, exact role membership and wrapper closure
  - Check that a case title of the built panel ends with the label its run was selected with
  - Check the summary table's dataset-first order and the outlier ranking and table of finite errors
  - Check that one run selected at two evaluated steps loads and shows both, an artifact of another step is refused, and a
    comparison of a 1 h and a 0.25 h frame scores each role on its common times

Design principles:
  - Comparisons require identical role membership of their runs

This module does NOT:
  - Train networks or invent missing evaluation roles
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from support.steady_evaluation import mutable
from support.synthetic_task import synthetic_split_payload
from support.transient_evaluation import production_frame, sequence_record

from src import analysis
from src.analysis.evaluation import evaluation_tables
from src.analysis.presentation.analysis_presentation_tables import snapshot_document

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from src.analysis.artifacts.analysis_artifact_service import PreparedRunArtifacts
    from src.analysis.evaluation.evaluation_session import EvaluationSession


def _frame() -> evaluation_tables.TransientEvaluationInput:
    """Return the ID input of one run: one case of a synthetic split with its Dataset provenance."""
    split = synthetic_split_payload("transient_drying", train_dataset="transient_dataset")
    id_test = split["roles"]["id_test"]
    provenance: dict[str, Any] = {
        "dataset": {
            "name": "transient_dataset",
            "role": "id",
            "source_dataset_ids": ["transient_dataset"],
            "source_identities": [deepcopy(split["dataset_identity"]["train"])],
            "case_ids_by_source": [list(id_test["case_ids"])],
            "membership_digests": [id_test["membership_digest"]],
            "evaluation_assignments": [],
        },
    }
    metadata = evaluation_tables.TransientEvaluationMetadata(
        artifact_provenance=snapshot_document(provenance),
        unavailable_horizons=(),
        scaling_state=snapshot_document({"unused_by_fake_session": True}),
    )
    records = (SimpleNamespace(case_id=id_test["case_ids"][0]),)
    return evaluation_tables.TransientEvaluationInput(evaluation_tables.TransientTable(pd.DataFrame(), metadata), records)


def _edited_input(
    envelope: evaluation_tables.TransientEvaluationInput, edit: Callable[[dict[str, Any]], object]
) -> evaluation_tables.TransientEvaluationInput:
    """Return ``envelope`` with ``edit`` applied to a mutable copy of its provenance."""
    document = mutable(envelope.table.metadata.artifact_provenance)
    edit(document)
    metadata = replace(envelope.table.metadata, artifact_provenance=snapshot_document(document))
    return replace(envelope, table=evaluation_tables.TransientTable(envelope.table.rows, metadata))


def _edited_id(prepared: Any, edit: Callable[[dict[str, Any]], object]) -> Any:
    """Return ``prepared`` whose ID role carries the edited envelope of ``_edited_input``."""
    artifact = prepared.loaded_run.id_artifact
    loaded = replace(prepared.loaded_run, id_artifact=replace(artifact, data=_edited_input(artifact.data, edit)))
    return replace(prepared, loaded_run=loaded)


def _prepared(run_dir: Path, name: str) -> Any:
    """Return the prepared artifacts of a run with one ID role, whose digests follow from its ``name``."""
    frame = _frame()
    loaded_artifact = analysis.evaluation.artifact_loader.LoadedEvaluationArtifact(
        split_role="eval",
        dataset_name="transient_dataset",
        root=run_dir / "analysis" / "id",
        data=frame,
        identity_sha256=name.ljust(64, "a"),
    )
    loaded = analysis.evaluation.artifact_loader.LoadedRunArtifacts(
        task="transient_drying",
        run_name=f"run_{name}",
        run_dir=run_dir,
        id_artifact=loaded_artifact,
        selected_checkpoint_epoch=3,
        selected_checkpoint_sha256=name.ljust(64, "c"),
    )
    return analysis.artifacts.service.PreparedRunArtifacts(
        loaded_run=loaded,
        role_actions={"id": "reused"},
    )


def _served(monkeypatch: pytest.MonkeyPatch, prepared: dict[Path, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Serve ``prepared`` by run folder to a fake session and panel; return the frames and the panel arguments they will receive."""
    frames: dict[str, Any] = {}
    captured: dict[str, Any] = {}

    def session(session_frames: dict[str, Any]) -> SimpleNamespace:
        frames.update(session_frames)
        return SimpleNamespace(close=lambda: None)

    def panel(**kwargs: Any) -> widgets.Label:
        captured.update(kwargs)
        return widgets.Label("transient")

    monkeypatch.setattr(analysis.artifacts.service, "load_prepared_run_artifacts", lambda path, **_kwargs: prepared[path])
    monkeypatch.setattr(analysis.evaluation.transient_session, "TransientEvaluationSession", session)
    monkeypatch.setattr(analysis.evaluation.panel, "build_transient_panel", panel)
    return frames, captured


def _workflow(paths: Iterable[Path], labels: Iterable[str | None], roles: tuple[str, ...] = ("id",), **kwargs: Any) -> Any:
    """Prepare the Evaluation workflow of the selected runs and requested roles, each role under its display name."""
    names = {"id": "ID", "parameter_ood": "Parameter OOD", "material_ood": "Material OOD"}
    workflow = analysis.evaluation.workflow
    selections = tuple(workflow.EvaluationRunSelection(path, label=label) for path, label in zip(paths, labels, strict=True))
    return workflow.prepare_evaluation_workflow(
        selections, tuple(workflow.EvaluationContextSpec(role, names[role], cast("Any", role)) for role in roles), **kwargs
    )


def test_the_workflow_loads_the_held_roles_alone_and_closes_its_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Two runs without the requested material-OOD role load as one ID frame each; closing the workflow closes its session."""
    prepared = {(tmp_path / name).resolve(): _prepared((tmp_path / name).resolve(), name) for name in ("first", "second")}
    frames, _captured = _served(monkeypatch, prepared)
    events: list[str] = []

    def session(session_frames: dict[str, Any]) -> SimpleNamespace:
        frames.update(session_frames)
        return SimpleNamespace(close=lambda: events.append("closed"))

    monkeypatch.setattr(analysis.evaluation.transient_session, "TransientEvaluationSession", session)

    workflow = _workflow(prepared, ("First", "Second"), ("id", "material_ood"))

    assert workflow.task == "transient_drying"
    assert workflow.contexts == ()  # a transient panel reads its frames from the session, not from steady contexts
    assert all(row["artifact_roles"] == ["id"] for row in workflow.report)
    assert set(frames) == {"First · ID", "Second · ID"}
    workflow.close()
    assert events == ["closed"]


@pytest.mark.usefixtures("unencoded_figures")
def test_a_workflow_built_case_title_ends_with_the_label_its_run_was_selected_with(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The workspace's short label reaches the case titles of the real panel; a run selected by its path alone gets no suffix."""

    def prepared(path: Path, **_kwargs: Any) -> PreparedRunArtifacts:
        record = sequence_record("autonomous_full", "full")
        record.identity.update(dataset_role="id", checkpoint_identity={"best_checkpoint_sha256": "d" * 64})
        root = path / "analysis" / "id"
        frame = production_frame((record,), artifact_root=str(root))
        artifact = analysis.evaluation.artifact_loader.LoadedEvaluationArtifact(
            split_role="eval", dataset_name="transient_dataset", root=root, data=frame, identity_sha256="a" * 64
        )
        loaded = analysis.evaluation.artifact_loader.LoadedRunArtifacts(task="transient_drying", run_name="run", run_dir=path, id_artifact=artifact)
        return analysis.artifacts.service.PreparedRunArtifacts(loaded_run=loaded, role_actions={"id": "reused"})

    monkeypatch.setattr(analysis.artifacts.service, "load_prepared_run_artifacts", prepared)
    plot, titles = analysis.evaluation.plots.transient.plot_state_maps, []

    def rendered(record: Any, **kwargs: Any) -> Any:
        figure = plot(record, **kwargs)
        titles.append(figure.get_suptitle())
        return figure

    monkeypatch.setattr(analysis.evaluation.plots.transient, "plot_state_maps", rendered)
    for label in ("FNO · no rollout · seed 9", None):
        workflow = _workflow((tmp_path / "run",), (label,), sections=("sample_viewer",))
        analysis.evaluation.panel._LAZY_PANELS[workflow.panel].open()
        workflow.close()
    assert len(titles) == 2
    assert titles[0].endswith(" h (FNO · no rollout · seed 9)")  # the label ends the rendered title, after the time
    assert titles[1].endswith(" h")
    plt.close("all")


def test_single_model_uses_partitioned_case_union_while_comparison_requires_pairs() -> None:
    """Admit disjoint material artifacts for one run without weakening paired models."""
    single_cases = (
        "transient_drying__chickpea__natural__case_0051",
        "transient_drying__lentil__natural__case_0010",
        "transient_drying__kidney_bean__natural__case_0004",
    )
    by_frame = {"UNO · ID": single_cases[:2], "FNO · ID": single_cases[2:]}
    inventory = tuple(SimpleNamespace(case_id=case_id) for case_id in single_cases)
    current = cast("Any", SimpleNamespace(partitioned_case_inventory=lambda: inventory, case_ids=by_frame.__getitem__))
    union = analysis.evaluation.workflow._transient_selection_case_ids(
        current,
        display_labels=("Single",),
        roles=("id", "material_ood"),
        single_model=True,
    )
    assert union == single_cases

    with pytest.raises(ValueError, match="share no exact case identities"):
        analysis.evaluation.workflow._transient_selection_case_ids(
            current,
            display_labels=("UNO", "FNO"),
            roles=("id",),
            single_model=False,
        )


def test_the_comparison_wrapper_converts_ordered_paths_and_both_wrappers_refuse_other_input(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The comparison wrapper keeps the run order, labels and sections, asks for every role, and needs two runs and a label sequence."""
    calls: list[tuple[tuple[Any, ...], tuple[Any, ...], dict[str, Any]]] = []
    workflow = analysis.evaluation.workflow.PreparedEvaluationWorkflow(
        prepared_runs=(cast("PreparedRunArtifacts", SimpleNamespace()), cast("PreparedRunArtifacts", SimpleNamespace())),
        task="transient_drying",
        session=cast("EvaluationSession", SimpleNamespace(close=lambda: None)),
        contexts=(),
        panel=widgets.Label("panel"),
        report=tuple(
            {
                "display_label": name,
                "scientific_run_name": f"scientific_{name}",
                "selected_checkpoint_role": "best",
                "artifact_roles": ["id"],
                "artifact_actions": {"id": "reused"},
            }
            for name in ("first", "second")
        ),
        summary_text="",
    )

    def prepare(selections: tuple[Any, ...], contexts: tuple[Any, ...], **kwargs: Any) -> Any:
        calls.append((selections, contexts, dict(kwargs)))
        return workflow

    monkeypatch.setattr(analysis.evaluation.workflow, "prepare_evaluation_workflow", prepare)
    result = analysis.evaluation.workflow.prepare_model_comparison_evaluation_workspace(
        (tmp_path / "first", tmp_path / "second"),
        labels=("First", "Second"),
        sections=("summary",),
    )
    assert [selection.label for selection in calls[0][0]] == ["First", "Second"]
    assert [spec.artifact_role for spec in calls[0][1]] == ["id", "material_ood", "parameter_ood", "validation"]
    assert calls[0][2]["sections"] == ("summary",)
    assert "Selected runs: 2" in result.summary_text
    assert "scientific_first" in result.summary_text
    with pytest.raises(ValueError, match="at least two"):
        analysis.evaluation.workflow.prepare_model_comparison_evaluation_workspace((tmp_path / "only",))
    with pytest.raises(TypeError, match="ordered sequence"):
        analysis.evaluation.workflow.prepare_model_comparison_evaluation_workspace(
            (tmp_path / "first", tmp_path / "second"),
            labels="AB",
        )
    with pytest.raises(ValueError, match="unsupported"):
        analysis.evaluation.workflow.prepare_single_model_evaluation_workspace(
            tmp_path / "single",
            expected_task="unknown",
        )


@pytest.mark.parametrize("failure", ["interrupt", "task_mismatch"])
def test_a_failed_preparation_closes_its_assembled_panel_before_its_session_and_then_its_roles(
    failure: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An interrupt after the panel was assembled, or a workspace of another task, closes the panel, then the session; an interrupt the roles too."""
    run_dir = (tmp_path / "run").resolve()
    prepared = _prepared(run_dir, "run")
    events: list[str] = []

    def interrupt(*_args: object, **_kwargs: object) -> NoReturn:
        raise KeyboardInterrupt

    _served(monkeypatch, {run_dir: prepared})
    session = SimpleNamespace(close=lambda: events.append("session"))
    monkeypatch.setattr(analysis.evaluation.transient_session, "TransientEvaluationSession", lambda _frames: session)
    monkeypatch.setattr(analysis.evaluation.panel, "close_panel", lambda _panel: events.append("panel"))
    monkeypatch.setattr(analysis.evaluation.artifact_loader.LoadedEvaluationArtifact, "close", lambda _artifact: events.append("role"))
    if failure == "interrupt":
        monkeypatch.setattr(analysis.evaluation.workflow, "_report_row", interrupt)
        with pytest.raises(KeyboardInterrupt):
            analysis.evaluation.workflow.prepare_single_model_evaluation_workspace(run_dir)
        assert events == ["panel", "session", "role"]
    else:
        with pytest.raises(ValueError, match="expected task"):
            analysis.evaluation.workflow.prepare_single_model_evaluation_workspace(run_dir, expected_task="steady_flow")
        assert events == ["panel", "session"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dataset_name", "different_dataset"),
        ("source_dataset_ids", ("different_source",)),
        ("membership_digests", ("different_membership",)),
        ("case_ids", ("case_0002",)),
    ],
)
def test_shared_role_membership_requires_every_exact_identity_field(field: str, value: Any) -> None:
    """Require dataset, source, digest, and sorted case membership equality."""
    membership = analysis.evaluation.transient_comparison.SharedRoleMembership(
        dataset_name="dataset",
        source_dataset_ids=("source",),
        membership_digests=("digest",),
        case_ids=("case_0001",),
    )
    validator = analysis.evaluation.transient_comparison.validate_shared_role_membership

    assert validator(role="id", memberships=(membership, membership)) == membership
    with pytest.raises(ValueError, match="dataset membership"):
        validator(
            role="id",
            memberships=(membership, replace(membership, **{field: value})),
        )


def test_generic_transient_comparison_rejects_mismatched_role_membership(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Refuse a generic transient comparison whose only requested role has different saved case membership."""
    prepared = {
        (tmp_path / "first").resolve(): _prepared((tmp_path / "first").resolve(), "first"),
        (tmp_path / "second").resolve(): _edited_id(
            _prepared((tmp_path / "second").resolve(), "second"),
            lambda provenance: provenance["dataset"].update(case_ids_by_source=[["different_case"]]),
        ),
    }
    frames, _captured = _served(monkeypatch, prepared)
    with pytest.raises(ValueError, match=r"No requested Evaluation artifact role.*dataset membership"):
        _workflow(prepared, (None, None))
    assert frames == {}  # every role was refused before a session existed, so none has to be closed


def test_a_role_without_shared_membership_is_refused_alone_with_its_reason(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The ID role loads for both models while their disjoint parameter-OOD roles are refused, in the workflow and in the panel."""
    prepared = {}
    for name, case in (("first", "ood_first"), ("second", "ood_second")):
        run_dir = (tmp_path / name).resolve()
        run = _prepared(run_dir, name)
        ood = _edited_input(run.loaded_run.id_artifact.data, lambda provenance, case=case: provenance["dataset"].update(case_ids_by_source=[[case]]))
        artifact = replace(run.loaded_run.id_artifact, data=ood, split_role="parameter_ood")
        prepared[run_dir] = replace(run, loaded_run=replace(run.loaded_run, parameter_ood_artifact=artifact))
    frames, captured = _served(monkeypatch, prepared)

    result = _workflow(prepared, ("First", "Second"), ("id", "parameter_ood"), refused_roles={"material_ood": "not ready in Second"})

    assert set(frames) == {"First · ID", "Second · ID"}
    assert all(row["artifact_roles"] == ["id"] for row in result.report)
    assert set(result.refused_roles) == {"parameter_ood", "material_ood"}
    assert "dataset membership" in result.refused_roles["parameter_ood"]
    assert result.refused_roles["material_ood"] == "not ready in Second"
    assert dict(captured["refused_roles"]) == dict(result.refused_roles)
    result.close()


def test_a_comparison_without_the_id_role_loads_its_other_role(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Runs that offer only a material-OOD artifact (ID refused before loading) still compare."""
    prepared = {}
    for name in ("first", "second"):
        run_dir = (tmp_path / name).resolve()
        run = _prepared(run_dir, name)
        ood = replace(run.loaded_run.id_artifact, split_role="material_ood")
        prepared[run_dir] = replace(run, loaded_run=replace(run.loaded_run, id_artifact=None, material_ood_artifact=ood))
    frames, _captured = _served(monkeypatch, prepared)

    result = _workflow(prepared, ("First", "Second"), ("material_ood",))

    assert set(frames) == {"First · Material OOD", "Second · Material OOD"}  # the run label and the role's display name, never a raw token
    assert all(row["artifact_roles"] == ["material_ood"] for row in result.report)
    result.close()


@pytest.mark.parametrize(("label", "run_name"), [("FNO", None), (None, "run")], ids=["equal explicit labels", "path-only runs of one directory leaf"])
def test_runs_of_equal_labels_build_distinct_frames_and_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, label: str | None, run_name: str | None
) -> None:
    """Two runs shown alike (one explicit label, or one storage alias and run name) keep two frames per role, each run labelled apart."""
    prepared = {}
    for name in ("first", "second"):
        run_dir = (tmp_path / name / "run").resolve()
        run = _prepared(run_dir, name)
        prepared[run_dir] = run if run_name is None else replace(run, loaded_run=replace(run.loaded_run, run_name=run_name))
    frames, captured = _served(monkeypatch, prepared)

    result = _workflow(prepared, (label, label))

    run_labels = [run.label for run in captured["frame_runs"].values()]
    assert len(frames) == 2
    assert set(frames) == set(captured["frame_runs"])
    assert len(set(run_labels)) == 2
    assert all(run_label.startswith(label or "run") for run_label in run_labels)  # the shared label, with the smallest discriminator
    assert len({row["display_label"] for row in result.report}) == 2
    result.close()


def test_every_opening_reads_the_training_histories_again_under_the_loaded_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The panel gets a loader by label: nothing is read before an opening, each opening reads every run, a replaced run is refused."""
    prepared = {(tmp_path / name).resolve(): _prepared((tmp_path / name).resolve(), name) for name in ("first", "second")}
    current = {run_dir.name: run.loaded_run.selected_checkpoint_sha256 for run_dir, run in prepared.items()}
    reads: list[str] = []

    def read(run_dir: Path, *, expected_checkpoint_sha256: str) -> str:
        reads.append(run_dir.name)
        if current[run_dir.name] != expected_checkpoint_sha256:  # what the real reader checks under its lease
            message = "checkpoint digest differs"
            raise RuntimeError(message)
        return f"history of {run_dir.name}"

    _frames, captured = _served(monkeypatch, prepared)
    monkeypatch.setattr(analysis.evaluation.run_discovery, "training_history", read)
    result = _workflow(prepared, ("First", "Second"))

    assert reads == []
    assert captured["training_histories"]() == {"First": "history of first", "Second": "history of second"}
    current["second"] = "e" * 64
    with pytest.raises(RuntimeError, match="digest differs"):
        captured["training_histories"]()
    assert reads == ["first", "second", "first", "second"]
    result.close()


def test_the_transient_summary_table_orders_by_dataset_then_frame_then_horizon(tmp_path: Path) -> None:
    """
    Runs A and B each hold an ID frame (Lentil before Chickpea, horizon 2 before 1) and a Material OOD frame.

    The table lists the ID datasets first, Chickpea before Lentil, each dataset's frames together and their horizons ascending with
    the unsupported 4 last.
    """
    frames = {}
    for run in ("A", "B"):
        for role, materials in (("id", ("lentil", "chickpea")), ("material_ood", ("kidney_bean",))):
            records = tuple(
                sequence_record("rolling_origin", horizon, case_id=f"{material}-case", material_family=material)
                for material in materials
                for horizon in (2, 1)
            )
            for record in records:
                record.identity["checkpoint_identity"] = {"best_checkpoint_sha256": run.lower() * 64}
            frames[f"{run} {role}"] = _edited_input(
                production_frame(records, artifact_root=str(tmp_path / f"{run}-{role}"), dataset_role=role),
                lambda provenance, run=run: provenance["run"].update(best_checkpoint_sha256=run.lower() * 64),
            )
    evaluation = analysis.evaluation.transient_session.TransientEvaluationSession(frames)
    table = analysis.evaluation.panel._transient_summary_table(evaluation)
    rows = table.loc[table["scope"] == "cumulative", ["material_family", "frame", "requested_horizon"]]
    datasets = (("chickpea", "id"), ("lentil", "id"), ("kidney_bean", "material_ood"))
    expected = [(material, f"{run} {role}", horizon) for material, role in datasets for run in ("A", "B") for horizon in (1, 2, 4)]
    assert list(rows.itertuples(index=False, name=None)) == expected
    evaluation.close()


def test_the_outlier_view_opens_on_rank_one_of_its_ranking_field_whatever_case_another_view_chose(tmp_path: Path) -> None:
    """The sample viewer chose case «a», the smallest error: the outlier focus still opens on «b», the largest T error, and names it so."""
    records = tuple(
        sequence_record("autonomous_full", "full", case_id=case_id, offset=offset) for case_id, offset in (("a", 1.0), ("b", 5.0), ("c", 3.0))
    )
    evaluation = analysis.evaluation.transient_session.TransientEvaluationSession({"id": production_frame(records, artifact_root=str(tmp_path))})
    runs = (SimpleNamespace(task="transient_drying", run_dir=(tmp_path / "run").resolve(), evaluation_step=None),)
    catalog = analysis.evaluation.run_discovery.EvaluationRunCatalog(cast("Any", runs), (), {}, {}, {})
    state = analysis.evaluation.selection.EvaluationSelectionState(catalog, comparison=False)
    panel = analysis.evaluation.panel
    temperature = SimpleNamespace(key="T", stored=True)
    panel._publish_transient_capabilities(state, (temperature,), ("a", "b", "c"), channels=("T",), case_id="a")
    ranks: dict[tuple[str, str], tuple[str, int]] = {}
    focus = panel._CaseFocus(
        evaluation,
        panel._transient_inventory(evaluation, comparison=False, selection_state=state),
        inventory=panel.dataset_cuts.transient_inventory(evaluation, refused={}),
        multiple=False,
        comparison=False,
        selection_state=state,
        status=analysis.ui.controls.StatusLine(),
        on_change=lambda: None,
        order=panel._transient_outlier_order(evaluation, fields=(temperature,), ranks=ranks),
    )
    focus.pull()
    assert focus.entry.case_id == "b"  # the shared «a» stands third in the ranking
    assert panel._transient_sample_title(focus.entry, outlier=True, rank=ranks[focus.entry.frame_name, "b"]).startswith("Largest $T$ error in")
    evaluation.close()


def test_the_outlier_ranking_ranks_finite_errors_only_and_titles_its_fallback_unranked() -> None:
    """T is unavailable for every case and phi for «c»: phi ranks «b» before «a»; without any finite error the cases stay unranked."""
    panel = analysis.evaluation.panel
    frame = pd.DataFrame({"frame": "F", "case_id": ["a", "b", "c"], "requested_horizon": "full", "scope": "cumulative"})
    frame = frame.assign(normalized_rmse_T=math.nan, normalized_rmse_phi=[0.1, 0.3, math.nan])
    fields = (SimpleNamespace(key="T", stored=True), SimpleNamespace(key="phi", stored=True))
    entries = tuple(SimpleNamespace(frame_name="F", case_id=case_id) for case_id in ("a", "b", "c"))
    ranks: dict[tuple[str, str], tuple[str, int]] = {}
    cases = (
        (frame, ["b", "a"], {("F", "b"): ("phi", 1), ("F", "a"): ("phi", 2)}),
        (frame.assign(normalized_rmse_phi=math.nan), ["a", "b", "c"], {}),  # the inventory order
    )
    for rows, expected, ranked in cases:
        session = cast("Any", SimpleNamespace(field_error_case_dataframe=lambda rows=rows: rows))
        assert [entry.case_id for entry in panel._transient_outlier_order(session, fields=fields, ranks=ranks)(entries)] == expected
        assert ranks == ranked
    entry = SimpleNamespace(material_family="lentil", dataset_role="id", evaluation_assignment=None, case_label="case_a")
    assert panel._transient_sample_title(entry, outlier=True, ranked=False).startswith("Unranked case in")


def test_the_outlier_table_ranks_finite_errors_only_and_stays_explicitly_empty_without_any() -> None:
    """T is NaN for «c» and infinite for «d»: only «b» and «a» rank, fewer than the table holds; without a finite error it is empty."""
    panel = analysis.evaluation.panel
    frame = pd.DataFrame(
        {
            "frame": "F",
            "case_id": ["a", "b", "c", "d"],
            "requested_horizon": "full",
            "scope": "cumulative",
            "material_family": "lentil",
            "declared_evaluation_role": "id",
            "normalized_rmse_T": [0.1, 0.3, math.nan, math.inf],
        }
    )
    fields = (SimpleNamespace(key="T", stored=True, label="T", unit="K"),)
    for rows, expected in ((frame, ["b", "a"]), (frame.assign(normalized_rmse_T=[math.nan, math.inf, math.nan, -math.inf]), [])):
        session = cast("Any", SimpleNamespace(field_error_case_dataframe=lambda rows=rows: rows, case_inventory=tuple))
        table = panel._transient_outlier_table(session, fields=fields)
        assert (table["Exact case"].tolist(), table["Rank"].tolist()) == (expected, list(range(1, len(expected) + 1)))


# The whole-hour error of each role of a run evaluated at each step; between whole hours every rollout errs by 10.
_STEPPED_ERRORS = {(1.0, "id"): 1.0, (1.0, "material_ood"): 3.0, (0.25, "id"): 2.0, (0.25, "material_ood"): 4.0}


def _step(hours: float) -> Any:
    """Return the evaluated step of a run trained at 1 h: trained at 1 h, untrained at any other step."""
    return analysis.artifacts.plan.EvaluationStep(hours, "trained_step" if hours == 1.0 else "untrained_step")


def _stepped_run(path: Path, step: float) -> PreparedRunArtifacts:
    """Return one run evaluated at ``step`` (trained at 1 h): an ID and a material-OOD case, each one 3 h full rollout."""
    artifacts = {}
    for role, case_id, split in (("id", "id-case", "eval"), ("material_ood", "ood-case", "material_ood")):
        times = np.arange(round(3.0 / step) + 1, dtype=np.float64) * step
        record = sequence_record("autonomous_full", "full", case_id=case_id, length=times.size)
        record.dataset_role = role
        mode = _step(step).step_mode
        record.identity.update(
            dataset_role=role,
            checkpoint_identity={"best_checkpoint_sha256": "d" * 64},
            evaluation_step={"time_step_h": step, "step_mode": mode, "stored_interval_h": 0.25},
        )
        errors = np.where(np.isclose(times % 1.0, 0.0), _STEPPED_ERRORS[step, role], 10.0)
        errors[0] = 0.0
        record.physical_times, record.predicted_states = times, (record.reference_states + errors[:, None, None, None]).astype(np.float32)
        root = path / "analysis" / role / f"dt-{step}"
        frame = _edited_input(
            production_frame((record,), artifact_root=str(root), dataset_name=f"{role}_dataset", dataset_role=role),
            lambda provenance, step=step, mode=mode: provenance["evaluation"].update(evaluated_step={"time_step_h": step, "step_mode": mode}),
        )
        artifacts[f"{role}_artifact"] = analysis.evaluation.artifact_loader.LoadedEvaluationArtifact(
            split_role=cast("analysis.artifacts.plan.ArtifactSplit", split),
            dataset_name=f"{role}_dataset",
            root=root,
            data=frame,
            identity_sha256=f"{role}{step}".ljust(64, "0"),
        )
    loaded = analysis.evaluation.artifact_loader.LoadedRunArtifacts(task="transient_drying", run_name="run", run_dir=path, **artifacts)
    return analysis.artifacts.service.PreparedRunArtifacts(loaded_run=loaded, role_actions=dict.fromkeys(("id", "material_ood"), "reused"))


def test_two_selections_of_one_run_at_different_steps_load_and_show_both(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    One run selected without labels at its trained 1 h and an untrained 0.25 h step gives each selection its own step's frame.

    The step folder tells the two selections' labels apart; an artifact that records another step than its selection is refused.
    """
    path = (tmp_path / "run").resolve()
    runs = {step: _stepped_run(path, step) for step in (1.0, 0.25)}
    observed: dict[str, pd.DataFrame] = {}
    service, workflow = analysis.artifacts.service, analysis.evaluation.workflow
    monkeypatch.setattr(service, "load_prepared_run_artifacts", lambda _path, **kwargs: runs[kwargs["time_step_h"]])
    session = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(analysis.evaluation.transient_session, "TransientEvaluationSession", lambda frames: observed.update(frames) or session)
    monkeypatch.setattr(analysis.evaluation.panel, "build_transient_panel", lambda **_kwargs: widgets.Label("transient"))
    selections = tuple(workflow.EvaluationRunSelection(path, evaluation_step=_step(step)) for step in (1.0, 0.25))
    contexts = (workflow.EvaluationContextSpec("id", "ID", "id"),)
    workflow.prepare_evaluation_workflow(selections, contexts, artifact_roles=("id",))
    assert len(observed) == len(selections)
    loaded_ids = set()
    for step in (1.0, 0.25):
        id_artifact = runs[step].loaded_run.id_artifact
        assert id_artifact is not None
        loaded_ids.add(id(id_artifact.data))
    assert {id(frame) for frame in observed.values()} == loaded_ids
    monkeypatch.setattr(service, "load_prepared_run_artifacts", lambda _path, **_kwargs: runs[1.0])  # the 1 h artifact for the 0.25 h selection
    with pytest.raises(ValueError, match="not the selected"):
        workflow.prepare_evaluation_workflow(selections[1:], contexts, artifact_roles=("id",))


def test_a_comparison_of_a_1_h_and_a_0_25_h_frame_scores_each_role_on_its_common_times(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    One run at 1 h and at 0.25 h, each with an ID and a material-OOD role: every role scores on the whole hours alone.

    Each frame's error is its whole-hour error, cumulative and at the endpoint; the quarter-hour states between (error 10) never enter.
    """
    path = (tmp_path / "run").resolve()
    runs = {step: _stepped_run(path, step) for step in (1.0, 0.25)}
    monkeypatch.setattr(analysis.artifacts.service, "load_prepared_run_artifacts", lambda _path, **kwargs: runs[kwargs["time_step_h"]])
    monkeypatch.setattr(analysis.evaluation.panel, "build_transient_panel", lambda **_kwargs: widgets.Label("transient"))
    workflow = analysis.evaluation.workflow.prepare_model_comparison_evaluation_workspace(
        (path, path), labels=("hourly", "quarter"), evaluation_steps=(_step(1.0), _step(0.25)), artifact_roles=("id", "material_ood")
    )
    assert isinstance(workflow.session, analysis.evaluation.transient_session.TransientEvaluationSession)
    table = workflow.session.dataset_dataframe(modes=("autonomous_full",)).set_index(["frame", "scope"])
    expected = {
        f"{label} · {role_label}": _STEPPED_ERRORS[step, role]
        for label, step in (("hourly", 1.0), ("quarter", 0.25))
        for role, role_label in (("id", "ID"), ("material_ood", "Material OOD"))
    }
    for scope in ("cumulative", "endpoint"):
        assert {frame: table.loc[(frame, scope), "physical_rmse_T"] for frame in expected} == pytest.approx(expected), scope
    workflow.close()
