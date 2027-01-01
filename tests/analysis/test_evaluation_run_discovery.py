"""Protect read-only persisted Evaluation run discovery.

Responsibilities:
  - Check persisted run catalogs, task-aware workspace dispatch, and comparison admission
  - Check that an unfinished or broken drying run is an issue of its own leaf alone, and that a run states its rollout part
  - Check the training-history read after run admission, with the start of the rollout part, and the study-summary read
  - Check that a transient run is one catalog entry per evaluated step whose step and mode reach the single and comparison
    loads, and that runs evaluated at different steps of one Evaluation configuration pass the compatibility check
  - Check that one run compared at two steps is named by each Δt once, in its label and in the label the panel shows, and
    never by its artifact folder
  - Check that custom run names keyed by the storage-relative run directory (``03_experiments/...``, also where the
    experiments directory is a link) replace a run's label in its views stripped, and fail closed on an unknown key, an
    empty name or a name shared once stripped

Design principles:
  - Discovery stays read-only and distinguishes readiness from active staging
  - Histories are written by the real history writer; only the run admission is replaced by a fake lease

This module does NOT:
  - Run training or infer missing artifacts during catalog discovery
"""

from __future__ import annotations

import hashlib
import json
import shutil
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import ipywidgets as widgets
import pytest
import yaml
from support.synthetic_task import synthetic_split_payload

from src import analysis, common
from src.analysis.artifacts import analysis_artifact_contracts as artifact_contracts
from src.analysis.evaluation import evaluation_run_discovery as discovery
from src.analysis.evaluation import evaluation_selection as selection
from src.analysis.evaluation import evaluation_workspace as workspace
from src.learning.training import learning_training_history as epoch_history

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record what each publication into a workspace panel shows: the prepared panel, or ``None`` for a cleared panel."""
    results: list[object] = []
    real = analysis.ui.viewers.render_view

    def record(view: Any, plot_func: Any, **kwargs: Any) -> bool:
        def recorded(*args: Any, **plot_kwargs: Any) -> Any:
            result = plot_func(*args, **plot_kwargs)
            results.append(result)
            return result

        return real(view, recorded, **kwargs)

    monkeypatch.setattr(analysis.ui.viewers, "render_view", record)
    return results


def _write_run(
    root: Path,
    *,
    leaf: str,
    task: str = "transient_drying",
    run_name: str | None = None,
    status: str = "completed",
    updated_at: str = "2026-01-01T00:00:00+00:00",
    normal_share: float = 1.0,
    artifact: bool = False,
    evaluation: dict[str, Any] | None = None,
    family: str | None = None,
    trial: str | None = None,
    seed: int = 17,
    split: bool = True,
    physics: bool | None = False,
    model_kind: str | None = "fno",
    time_steps_h: list[float] | None = None,
) -> Path:
    """Write one compact persisted leaf; its saved split holds the ID Dataset plus one additional OOD part unless ``split`` is false."""
    layout = {
        "task": task,
        "dataset": "dataset-id",
        "family": "optuna" if trial is not None else family or leaf,
        "config_name": "fno_study" if trial is not None else "fno_m2x2_h4_l1",
        "model_label": "fno_m2x2_h4_l1",
        "seed": seed,
        "revision": None,
        "length": 12,
        "units_per_update": 2,
        "schedule": "cosine",
        "trial": trial,
    }
    run_dir = common.paths.resolve_config_run_dir({"run": {"layout": layout}, "paths": {"output_root": str(root)}})
    run_dir.mkdir(parents=True)
    name = run_name or f"scientific-{leaf}"
    config: dict[str, Any] = {
        "task": task,
        "run": {"name": name, "seed": seed, "layout": layout},
        "paths": {"output_root": str(root)},
        "data": {
            "train_dataset": "dataset-id",
            "material_ood_datasets": [],  # The OOD roles come from the saved split, never from these ids.
            **({} if time_steps_h is None else {"time_steps_h": time_steps_h}),
        },
    }
    if model_kind is not None:  # None leaves the model block out, as an incomplete saved config does.
        config["model"] = {
            "kind": model_kind,
            "params": {"n_modes": [2, 2], "hidden_channels": 4, "n_layers": 1, "positional_embedding": None, "domain_padding": 0.1},
        }
    if physics is not None:  # None leaves the loss block out, as an incomplete saved config does.
        config["loss"] = {"physics": {"enabled": physics}}
    if evaluation is not None:
        config["evaluation"] = evaluation
    if task == "transient_drying":
        config["training"] = {"length": 12, "normal_share": normal_share, "rollout": {"length_h": 32}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "task": task,
                "run_name": name,
                "status": status,
                "updated_at": updated_at,
                "effective_config_digest": "e" * 64,
                "best_checkpoint_sha256": hashlib.sha256(b"best").hexdigest(),
                "config_sha256": common.serialization.file_sha256(run_dir / "config.yaml"),
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "best_checkpoint.pt").write_bytes(b"best")
    if split:
        payload = synthetic_split_payload(task, train_dataset="dataset-id", material_ood=(("dataset-ood", ("chickpea__case_0001__00000000000a",)),))
        common.serialization.atomic_torch_save(payload, common.paths.resolve_split_indices_path(run_dir))
    if artifact:
        second_root = run_dir / "analysis" / "material_ood" / "dataset-ood"
        for role, artifact_root in (("id", run_dir / "analysis" / "id"), ("material_ood", second_root)):
            artifact_root.mkdir(parents=True)
            (artifact_root / "cases.parquet").write_bytes(b"parquet")
            payload_root = artifact_root / "npz"
            payload_root.mkdir()
            (payload_root / "case-0.npz").write_bytes(b"npz")
            marker = {
                "artifact_kind": discovery.transient_artifact.TRANSIENT_ARTIFACT_KIND if task == "transient_drying" else "steady_artifact",
                "task": task,
                "run": {"task": task},
                "dataset": {"role": role},
                "outputs": artifact_contracts.artifact_output_manifest(artifact_root),
            }
            (artifact_root / "artifact_provenance.json").write_text(json.dumps(marker), encoding="utf-8")
    return run_dir


# What each task's prepared view offers the shared selection.
_CAPABILITIES = {
    "steady_flow": selection.EvaluationViewCapabilities(task="steady_flow", channels=("p", "u", "v"), case_ids=("steady-case",)),
    "transient_drying": selection.EvaluationViewCapabilities(
        task="transient_drying",
        channels=("T", "phi", "w_surf", "w_int"),
        case_ids=("transient-case",),
        physical_times=(0.0, 1.0),
        protocols=("autonomous_full",),
        horizons=("full",),
    ),
}


class _Loaded:
    """A prepared workflow as the workspace uses it: its panel, its refused roles, and how often it was closed."""

    def __init__(self, refused_roles: Mapping[str, str]) -> None:
        self.panel = widgets.Label("loaded")
        self.refused_roles = refused_roles
        self.close_count = 0

    def close(self) -> None:
        """Count one closing."""
        self.close_count += 1


def _recorded_loads(monkeypatch: pytest.MonkeyPatch, workflow: type[Any] = _Loaded) -> list[SimpleNamespace]:
    """Replace the single and the comparison load; each load records its run folder(s), its arguments and the ``workflow`` it returned."""
    loads: list[SimpleNamespace] = []

    def prepare(run_dirs: Any, **kwargs: Any) -> Any:
        kwargs["selection_state"].bind_capabilities(_CAPABILITIES[kwargs["expected_task"]])
        loads.append(SimpleNamespace(run_dirs=run_dirs, workflow=workflow(kwargs.get("refused_roles") or {}), **{"label": None, **kwargs}))
        return loads[-1].workflow

    for name in ("prepare_single_model_evaluation_workspace", "prepare_model_comparison_evaluation_workspace"):
        monkeypatch.setattr(workspace.workflow, name, prepare)
    return loads


def test_a_run_is_one_entry_with_its_saved_rollout_part(tmp_path: Path) -> None:
    """A drying run is listed once like a flow run, with the rollout its config states; a flow run has none."""
    paths = {
        "half": _write_run(tmp_path, leaf="half", normal_share=0.5),
        "plain": _write_run(tmp_path, leaf="plain"),
        "steady": _write_run(tmp_path, leaf="steady", task="steady_flow"),
    }

    catalog = discovery.discover_evaluation_runs(tmp_path)

    assert catalog.issues == ()
    assert {run.run_dir: run.rollout for run in catalog.runs} == {
        paths["half"].resolve(): "rollout 50 %, 32 h",
        paths["plain"].resolve(): "no rollout",
        paths["steady"].resolve(): None,
    }


def test_failed_runs_remain_visible_and_artifacts_report_missing_or_available(
    tmp_path: Path,
) -> None:
    """Keep unavailable lifecycle evidence visible while inspecting artifacts read-only."""
    failed = _write_run(tmp_path, leaf="failed", status="failed")
    available = _write_run(tmp_path, leaf="available", artifact=True)

    catalog = discovery.discover_evaluation_runs(tmp_path)

    failed_record = next(item for item in catalog.runs if item.run_dir == failed.resolve())
    available_record = next(item for item in catalog.runs if item.run_dir == available.resolve())
    assert failed_record.availability == "unavailable"
    assert failed_record.id_artifact.state == "missing"
    assert available_record.id_artifact.state == "ready"
    assert {"aggregate", "case_fields"}.issubset(available_record.id_artifact.capabilities)
    assert available_record.availability == "available"
    assert available_record.evaluable
    assert available_record.action_enabled
    assert available_record.artifact_command == (
        "./scripts/slurm_ml.sh --mode cpu --partition standard --cpus-per-task 4 --mem 16G --time 02:00:00 "
        f"artifacts --run-dir {available.resolve()} --split id --split material_ood"
    )  # full coverage names every planned held-out role


def test_discovery_hashes_neither_artifact_payloads_nor_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep catalog discovery metadata-only: the recorded best digest is shown, byte verification waits for the selection."""
    _write_run(tmp_path, leaf="available", artifact=True)

    hashed: set[str] = set()

    def recorded(value: Path | str) -> str:
        hashed.add(Path(value).name)
        return "0" * 64

    monkeypatch.setattr(discovery.artifact_contracts, "artifact_output_manifest", recorded)
    monkeypatch.setattr(common.serialization, "file_sha256", recorded)
    monkeypatch.setattr(common.serialization, "cached_file_sha256", recorded)

    (record,) = discovery.discover_evaluation_runs(tmp_path).runs

    assert hashed <= {"artifact_provenance.json"}  # the marker alone
    assert (record.id_artifact.state, record.ood_artifacts["material_ood"].state) == ("ready", "ready")
    assert record.id_artifact.digest is not None
    assert record.checkpoints.best_digest == hashlib.sha256(b"best").hexdigest()
    assert record.evaluable


def test_ordering_and_dispatch_come_from_persisted_metadata(tmp_path: Path) -> None:
    """Prefer completed newer leaves and never dispatch from directory aliases."""
    _write_run(tmp_path, leaf="newer-alias", task="steady_flow", run_name="persisted-steady", updated_at="2026-02-01T00:00:00+00:00")
    _write_run(tmp_path, leaf="older-alias", task="transient_drying", run_name="persisted-transient", updated_at="2026-01-01T00:00:00+00:00")

    catalog = discovery.discover_evaluation_runs(tmp_path)

    assert [item.run_name for item in catalog.runs] == ["persisted-steady", "persisted-transient"]
    assert [item.task for item in catalog.runs] == ["steady_flow", "transient_drying"]
    assert catalog.counts_by_task == {"steady_flow": 1, "transient_drying": 1}


def test_selection_state_synchronizes_cross_experiment_task_and_artifact_coordinates(
    tmp_path: Path,
) -> None:
    """Keep one observable owner for runs, scope, channels, case, and exact time."""
    first = _write_run(tmp_path, leaf="transient-a", run_name="transient-a")
    second = _write_run(tmp_path, leaf="transient-b", run_name="transient-b")
    steady = _write_run(
        tmp_path,
        leaf="steady",
        task="steady_flow",
        run_name="steady",
    )
    catalog = discovery.discover_evaluation_runs(tmp_path)
    state = selection.EvaluationSelectionState(catalog, comparison=True)
    changes: list[frozenset[str]] = []
    state.observe(lambda _before, _after, changed: changes.append(changed))

    state.select_runs((str(first.resolve()), str(second.resolve())))  # the catalog keys of runs without an evaluated step
    state.select_scope("single")
    state.bind_capabilities(
        selection.EvaluationViewCapabilities(
            task="transient_drying",
            channels=("T", "phi", "w_surf", "w_int"),
            case_ids=("case-a", "case-b"),
            physical_times=(0.0, 1.5, 3.0),
            protocols=("teacher_forced_one_step", "autonomous_full"),
            horizons=(1, "full"),
        )
    )

    assert state.selection.task == "transient_drying"
    assert state.selection.run_dirs == (first.resolve(), second.resolve())
    assert state.selection.scope == "single"
    assert state.selection.case_id == "case-a"
    assert state.selection.physical_time == 3.0
    assert state.selection.channels == ("T", "phi", "w_surf", "w_int")
    assert any("run_dirs" in changed for changed in changes)
    with pytest.raises(ValueError, match="unavailable"):
        state.select_physical_time(2.0)

    state.select_artifact_role("material_ood")
    state.select_runs((str(steady.resolve()),))
    assert state.selection.artifact_role == "id"  # a run of another task starts at its ID role
    state.bind_capabilities(
        selection.EvaluationViewCapabilities(
            task="steady_flow",
            channels=("p", "u_x", "u_y"),
            case_ids=("steady-case",),
        )
    )
    assert state.selection.physical_time is None
    assert state.selection.protocol is None
    assert state.selection.horizon is None


def test_a_staged_artifact_is_generating_only_under_an_active_writer_and_never_hides_a_ready_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a complete artifact a private stage is generating or, once its writer is gone, invalid; a complete one stays ready beside it."""
    staged = _write_run(tmp_path, leaf="staged")
    complete = _write_run(tmp_path, leaf="complete", artifact=True)
    for run_dir in (staged, complete):
        (run_dir / "analysis" / ".id.stage").mkdir(parents=True)

    def id_artifacts(*, writer_active: bool) -> dict[Path, Any]:
        monkeypatch.setattr(discovery, "_artifact_writer_active", lambda root: writer_active and root == staged / "analysis" / "id")
        return {run.run_dir: run.id_artifact for run in discovery.discover_evaluation_runs(tmp_path).runs}

    active = id_artifacts(writer_active=True)[staged]
    assert active.state == "generating"
    assert "aggregate" not in active.capabilities
    stale = id_artifacts(writer_active=False)
    assert (stale[staged].state, stale[complete].state) == ("invalid", "ready")
    assert stale[complete].root == complete / "analysis" / "id"


def test_run_overview_names_each_material_with_its_role_and_the_state_of_its_artifact(tmp_path: Path) -> None:
    """Present material coverage by material and declared role, each with its own artifact's state."""
    run_dir = _write_run(tmp_path, leaf="overview", artifact=True)
    shutil.rmtree(run_dir / "analysis" / "material_ood")
    record = discovery.discover_evaluation_runs(tmp_path).runs[0]
    controller = workspace._EvaluationWorkspaceController.__new__(workspace._EvaluationWorkspaceController)
    controller._labels = {record.key: "FNO · seed 17"}
    controller._keys = workspace._run_keys([record], tmp_path)
    coverage: Any = (("lentil", "id", "id"), ("kidney_bean", "ood", "material_ood"))
    html = controller._status_html(record, selected_roles=("id", "material_ood"), material_coverage=coverage)
    assert "Lentil, ID · available" in html
    assert "Kidney bean, OOD · missing" in html


def test_workspace_discovers_once_and_renders_missing_artifacts_without_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build both notebook modes from one scan and keep unavailable runs visible."""
    experiments_root = tmp_path / "03_experiments"
    _write_run(experiments_root, leaf="missing-artifact", run_name="persisted-transient")
    scans: list[Path] = []
    original = discovery.discover_evaluation_runs

    def counted(root: Path | str, **kwargs: Any) -> discovery.EvaluationRunCatalog:
        scans.append(Path(root))
        return original(root, **kwargs)

    monkeypatch.setattr(workspace.run_discovery, "discover_evaluation_runs", counted)
    loads = _recorded_loads(monkeypatch)

    prepared = workspace.prepare_single_model_evaluation_workspace(experiments_root=experiments_root)
    assert "Artifact roles: missing=2" in prepared.summary_text
    controller = prepared._controller
    assert controller is not None
    controller.runs.select(controller.runs.selected())
    assert len(scans) == 1
    assert controller.runs.boxes
    assert "ID · missing; Material OOD · missing" in controller._details
    assert "artifacts --run-dir" in controller._details  # the command that builds them
    assert controller.view.status.level == "warning"
    prepared.close()

    compared = workspace.prepare_model_comparison_evaluation_workspace(experiments_root=experiments_root)
    assert len(scans) == 2
    comparison_controller = compared._controller
    assert comparison_controller is not None
    comparison_controller.runs.select(comparison_controller.runs.selected())
    assert "Select at least two runs" in comparison_controller.view.status.text
    compared.close()
    assert loads == []  # a missing artifact triggers neither loading nor inference


def test_a_broken_run_is_an_issue_of_its_own_leaf_and_hides_no_other(tmp_path: Path) -> None:
    """A run with an unreadable summary drops out alone, named by its folder; the finished one beside it stays."""
    finished, broken = (_write_run(tmp_path, leaf=name).resolve() for name in ("finished", "broken"))
    (broken / "summary.json").write_text("{", encoding="utf-8")

    catalog = discovery.discover_evaluation_runs(tmp_path)

    assert [run.run_dir for run in catalog.runs] == [finished]
    assert [issue.path for issue in catalog.issues] == [broken]


def test_single_workspace_switches_transient_steady_transient_without_state_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published: list[object],
) -> None:
    """Rebuild task-owned workflows from run metadata within one live notebook."""
    transient = str(_write_run(tmp_path, leaf="switch-transient", task="transient_drying", artifact=True).resolve())
    steady = str(_write_run(tmp_path, leaf="switch-steady", task="steady_flow", artifact=True).resolve())
    loads = _recorded_loads(monkeypatch)
    prepared = workspace.prepare_single_model_evaluation_workspace(experiments_root=tmp_path)
    controller, state = prepared._controller, prepared.selection_state
    assert controller is not None
    assert state is not None
    if controller.runs.selected() == (transient,):  # start away from the first run, so every selection below is a switch
        controller.runs.select([steady])

    for key, task in ((transient, "transient_drying"), (steady, "steady_flow"), (transient, "transient_drying")):
        before = loads[-1].workflow
        controller.runs.select([key])
        assert (str(loads[-1].run_dirs), loads[-1].expected_task) == (key, task)
        assert before.close_count == 1
        assert controller._workflow is loads[-1].workflow
        assert published[-1] is loads[-1].workflow.panel
        chosen = state.selection
        assert (chosen.task, chosen.channels) == (task, _CAPABILITIES[task].channels)
        shown = (1.0, "autonomous_full", "full") if task == "transient_drying" else (None, None, None)
        assert (chosen.physical_time, chosen.protocol, chosen.horizon) == shown
    prepared.close()
    assert loads[-1].workflow.close_count == 1


@pytest.mark.parametrize("older_load_fails", [False, True], ids=["older-load-finishes", "older-load-fails"])
def test_a_selection_made_while_another_loads_is_the_one_that_stays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, older_load_fails: bool) -> None:
    """The older load can neither replace the newer panel and its summary nor, by failing, clear them."""
    experiments_root = tmp_path / "03_experiments"
    transient_run = _write_run(experiments_root, leaf="older", task="transient_drying", run_name="older-run", artifact=True)
    steady_run = _write_run(experiments_root, leaf="newer", task="steady_flow", run_name="newer-run", artifact=True)
    workflows: dict[str, _Loaded] = {}
    interrupt: list[bool] = []

    def prepare(_run_dir: Path, **kwargs: Any) -> _Loaded:
        task = kwargs["expected_task"]
        kwargs["selection_state"].bind_capabilities(_CAPABILITIES[task])
        loaded = workflows.setdefault(task, _Loaded({}))
        if interrupt and task == "transient_drying":
            interrupt.clear()
            assert controller is not None
            controller.runs.select([str(steady_run.resolve())])  # the user chooses another run while this one loads
            if older_load_fails:
                message = "the older load failed"
                raise RuntimeError(message)
        return loaded

    monkeypatch.setattr(workspace.workflow, "prepare_single_model_evaluation_workspace", prepare)
    prepared = workspace.prepare_single_model_evaluation_workspace(experiments_root=experiments_root)
    controller = prepared._controller
    assert controller is not None
    workflows.clear()

    interrupt.append(True)
    controller.runs.select([str(transient_run.resolve())])

    newer, older = workflows["steady_flow"], workflows["transient_drying"]
    assert controller._workflow is newer
    assert controller._labels[str(steady_run.resolve())] in controller.view.status.text
    assert controller.view.status.level == "normal"
    assert "older load failed" not in controller._details
    assert older.close_count == (0 if older_load_fails else 1)
    assert newer.close_count == 0
    prepared.close()


@pytest.mark.parametrize("kind", ["single", "comparison"])
def test_a_prepared_workflow_whose_load_then_fails_is_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """The inventory of a single run or the refused roles of a comparison raise after preparation: the workflow closes, the failure shows."""
    for name in ("first-experiment", "second-experiment"):
        _write_run(tmp_path, leaf=name, family=name, artifact=True)

    class Unreadable(_Loaded):
        def __getattribute__(self, name: str) -> Any:
            if name == ("session" if kind == "single" else "refused_roles"):
                message = f"{name} unreadable"
                raise RuntimeError(message)
            return super().__getattribute__(name)

    loads = _recorded_loads(monkeypatch, Unreadable)
    prepare = {
        "single": workspace.prepare_single_model_evaluation_workspace,
        "comparison": workspace.prepare_model_comparison_evaluation_workspace,
    }[kind]
    prepared = prepare(experiments_root=tmp_path)
    controller = prepared._controller
    assert controller is not None

    (load,) = loads
    assert load.workflow.close_count == 1
    assert controller._workflow is None
    assert controller.view.failure.shown
    assert controller.view.status.level == "error"
    prepared.close()


def test_comparison_workspace_switches_tasks_and_rejects_mixed_task_hybrids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published: list[object],
) -> None:
    """Dispatch compatible task pairs separately and clear mixed-task panels."""
    runs = {
        task: [str(_write_run(tmp_path, leaf=f"{task}-{index}", task=task, artifact=True).resolve()) for index in range(2)]
        for task in ("steady_flow", "transient_drying")
    }
    loads = _recorded_loads(monkeypatch)
    prepared = workspace.prepare_model_comparison_evaluation_workspace(experiments_root=tmp_path)
    controller, state = prepared._controller, prepared.selection_state
    assert controller is not None
    assert state is not None

    for task, physical_time in (("steady_flow", None), ("transient_drying", 1.0)):
        controller.runs.select(runs[task])
        assert ([str(path) for path in loads[-1].run_dirs], loads[-1].expected_task) == (runs[task], task)
        assert controller._workflow is loads[-1].workflow
        assert published[-1] is loads[-1].workflow.panel
        assert (state.selection.task, state.selection.channels) == (task, _CAPABILITIES[task].channels)
        assert state.selection.physical_time == physical_time
    assert all(load.workflow.close_count == 1 for load in loads[:-1])

    loaded = len(loads)
    controller.runs.select([keys[0] for keys in runs.values()])
    assert controller._workflow is None
    assert loads[-1].workflow.close_count == 1
    assert published[-1] is None
    assert controller.view.status.level == "warning"
    assert "incompatible task" in controller._details
    assert len(loads) == loaded
    prepared.close()


def test_the_compatibility_check_reads_the_whole_evaluation_configuration_but_not_the_evaluated_step(tmp_path: Path) -> None:
    """A 1 h and a 0.25 h run of one protocol are compatible; a run of the same objective with other rollout origins is not."""
    for leaf, origins, step in (("hourly", "early", 1.0), ("quarter", "early", 0.25), ("other", "all", 1.0)):
        evaluation = {"objective": {"id": "normalized_drying_group_macro_rmse"}, "metrics": [{"id": "metric"}], "rollout": {"origins": origins}}
        _write_run(tmp_path, leaf=leaf, evaluation=evaluation, time_steps_h=[step])
    runs = {run.run_name: run for run in discovery.discover_evaluation_runs(tmp_path).runs}
    hourly, quarter, other = (runs[f"scientific-{leaf}"] for leaf in ("hourly", "quarter", "other"))
    assert [run.evaluation_step.time_step_h for run in (hourly, quarter) if run.evaluation_step is not None] == [1.0, 0.25]
    assert {run.evaluation_protocol for run in runs.values()} == {"normalized_drying_group_macro_rmse"}
    assert workspace._compatibility_issues((hourly, quarter), _labels_of((hourly, quarter))) == ()
    assert workspace._compatibility_issues((hourly, other), _labels_of((hourly, other))) == ("Selected runs have incompatible evaluation protocol.",)


def test_comparison_metadata_rejects_incompatible_scientific_contracts(tmp_path: Path) -> None:
    """Reject scientific metadata mismatches before artifact loading."""
    run_dir = _write_run(tmp_path, leaf="reference", artifact=False)
    reference = discovery.discover_evaluation_runs(tmp_path).runs[0]
    compatible = replace(reference, run_dir=run_dir.parent / "compatible-peer")
    assert workspace._compatibility_issues((reference, compatible), _labels_of((reference, compatible))) == ()

    mismatches = (
        (replace(compatible, task="steady_flow"), "task"),
        (replace(compatible, evaluation_protocol="different-objective"), "evaluation objective"),
        (replace(compatible, evaluation_config_identity="f" * 64), "evaluation protocol"),
        (replace(compatible, spatial_stride=8), "spatial stride"),
    )
    for peer, expected_label in mismatches:
        issues = workspace._compatibility_issues((reference, peer), _labels_of((reference, peer)))
        assert len(issues) == 1
        assert expected_label in issues[0]


def _write_step_artifact(role_root: Path, step: float, mode: discovery.artifact_plan.StepMode = "trained_step") -> Path:
    """Write one marker-complete transient artifact in the folder of its evaluated step below one role folder."""
    folder = role_root / discovery.artifact_plan.EvaluationStep(step, mode).folder_name
    (folder / "npz").mkdir(parents=True)
    (folder / "cases.parquet").write_bytes(b"parquet")
    (folder / "npz" / "case-0.npz").write_bytes(b"npz")
    marker = {
        "artifact_kind": discovery.transient_artifact.TRANSIENT_ARTIFACT_KIND,
        "task": "transient_drying",
        "run": {"task": "transient_drying"},
        "dataset": {"role": role_root.name},
        "evaluation": {"evaluated_step": {"time_step_h": step, "step_mode": mode}},
        "outputs": artifact_contracts.artifact_output_manifest(folder),
    }
    (folder / artifact_contracts.ARTIFACT_PROVENANCE_FILENAME).write_text(json.dumps(marker), encoding="utf-8")
    return folder


def test_each_evaluated_step_is_one_catalog_entry_whose_step_reaches_the_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run trained at 0.25 h and 1 h is listed once per step, and the single and comparison loads name the step they show."""
    run_dir = _write_run(tmp_path, leaf="two-steps", time_steps_h=[0.25, 1.0]).resolve()
    for step in (0.25, 1.0):
        _write_step_artifact(run_dir / "analysis" / "id", step)
    runs = discovery.discover_evaluation_runs(tmp_path).runs
    steps = [discovery.artifact_plan.EvaluationStep(step, "trained_step") for step in (0.25, 1.0)]
    recorded = [run.evaluation_step for run in runs]
    assert None not in recorded
    assert sorted((step for step in recorded if step is not None), key=lambda step: step.time_step_h) == steps
    assert {run.id_artifact.state for run in runs} == {"ready"}
    loads = _recorded_loads(monkeypatch)
    single = workspace.prepare_single_model_evaluation_workspace(experiments_root=tmp_path)
    assert single._controller is not None
    quarter = next(run for run in runs if run.evaluation_step == steps[0])
    single._controller.runs.select([quarter.key])
    assert loads[-1].evaluation_step == steps[0]
    single.close()
    compared = workspace.prepare_model_comparison_evaluation_workspace(experiments_root=tmp_path)
    assert compared._controller is not None
    compared._controller.runs.select([run.key for run in runs])
    assert set(loads[-1].evaluation_steps) == set(steps)
    assert compared.selection_state is not None
    assert compared.selection_state.selection.run_dirs == (run_dir, run_dir)
    compared.close()


def test_a_validation_artifact_is_listed_where_it_exists_and_shown_only_without_a_held_out_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without one no run lists «Validation»; alone it loads as such with the held-out roles missing; beside ID it stays unopened with its reason."""
    leaves = {name: _write_run(tmp_path, leaf=name, time_steps_h=[1.0]).resolve() for name in ("plain", "alone", "beside")}
    for name in ("alone", "beside"):
        _write_step_artifact(leaves[name] / "analysis" / "validation", 1.0)
    _write_step_artifact(leaves["beside"] / "analysis" / "id", 1.0)
    runs = {run.run_dir: run for run in discovery.discover_evaluation_runs(tmp_path).runs}
    plain, alone, beside = (runs[leaves[name]] for name in ("plain", "alone", "beside"))
    assert plain.validation_artifact is None
    assert not plain.action_enabled
    assert alone.validation_artifact is not None
    assert (alone.validation_artifact.state, alone.id_artifact.state, alone.action_enabled) == ("ready", "missing", True)
    assert "--split validation" not in alone.artifact_command  # full coverage names the held-out roles only
    loads = _recorded_loads(monkeypatch)
    single = workspace.prepare_single_model_evaluation_workspace(experiments_root=tmp_path)
    controller = single._controller
    assert controller is not None
    controller.runs.select([plain.key])
    assert "Validation" not in controller._details
    controller.runs.select([alone.key])
    assert loads[-1].artifact_roles == ("validation",)
    assert "Validation · available" in controller._details
    assert "ID · missing" in controller._details
    controller.runs.select([beside.key])
    assert loads[-1].artifact_roles == ("id",)
    assert "Validation (never shown beside held-out cases)" in controller._details
    single.close()

    compared = workspace.prepare_model_comparison_evaluation_workspace(experiments_root=tmp_path)
    assert compared._controller is not None
    compared._controller.runs.select([alone.key, beside.key])
    assert loads[-1].artifact_roles == ("validation",)  # the one role both hold
    assert set(loads[-1].refused_roles) == {"id"}
    compared.close()


def test_an_artifact_in_the_folder_of_another_role_is_never_listed_as_ready(tmp_path: Path) -> None:
    """A complete validation artifact copied to ``analysis/id`` records validation, so the catalog offers no ID test."""
    run_dir = _write_run(tmp_path, leaf="copied", time_steps_h=[1.0]).resolve()
    _write_step_artifact(run_dir / "analysis" / "validation", 1.0)
    shutil.copytree(run_dir / "analysis" / "validation", run_dir / "analysis" / "id")
    (run,) = discovery.discover_evaluation_runs(tmp_path).runs
    assert run.validation_artifact is not None
    assert (run.validation_artifact.state, run.id_artifact.state) == ("ready", "invalid")


def _widget_tree(widget: widgets.Widget) -> tuple[widgets.Widget, ...]:
    """Return one widget tree in depth-first order."""
    return (widget, *(item for child in getattr(widget, "children", ()) for item in _widget_tree(child)))


def test_evaluation_notebooks_execute_without_hardcoded_run_lists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute both thin notebook entry points against synthetic missing artifacts."""
    storage_root = tmp_path / "storage"
    experiments_root = storage_root / "03_experiments"
    for task in ("steady_flow", "transient_drying"):
        for index in range(2):
            _write_run(
                experiments_root,
                leaf=f"notebook-{task}-{index}",
                task=task,
                run_name=f"notebook-{task}-{index}",
            )
    monkeypatch.setattr(
        common.paths,
        "get_storage_root",
        lambda *, storage_root=None: Path(storage_root) if storage_root is not None else tmp_path / "storage",
    )
    import IPython.display  # noqa: PLC0415

    monkeypatch.setattr(IPython.display, "display", lambda _value: None)
    repository_root = Path(__file__).resolve().parents[2]
    for relative in (
        "notebooks/06_eval_comparison_models.ipynb",
        "notebooks/07_eval_single_model.ipynb",
    ):
        notebook = json.loads((repository_root / relative).read_text(encoding="utf-8"))
        source = "\n".join("".join(cell.get("source", ())) for cell in notebook["cells"] if cell["cell_type"] == "code")
        namespace: dict[str, object] = {}
        exec(compile(source, relative, "exec"), namespace)  # noqa: S102
        prepared = namespace["workspace"]
        assert isinstance(prepared, workspace.PreparedEvaluationWorkspace)
        # No output widget in the shell: VS Code's Jupyter extension stalls on output-capture updates (item 177).
        assert prepared.panel is not None
        assert not any(isinstance(item, widgets.Output) for item in _widget_tree(prepared.panel))
        controller = prepared._controller
        assert controller is not None
        if prepared.kind == "single":
            options = tuple(str(key) for key in controller.runs.boxes)
            (selected_value,) = controller.runs.selected()
            assert isinstance(selected_value, (str, Path))
            selected_run = controller._run_by_key(str(selected_value))
            switched = next(value for value in options if controller._run_by_key(value).task != selected_run.task)
            controller.runs.select([switched])
            assert prepared.selection_state is not None
            assert prepared.selection_state.selection.task == controller._run_by_key(switched).task
        else:
            assert len(controller.runs.boxes) == 4
        prepared.close()


def test_optuna_trials_are_skipped_by_recorded_layout(tmp_path: Path) -> None:
    """Skip trial leaves (with or without a kept checkpoint) while a normal run is still listed."""
    experiments_root = tmp_path / "03_experiments"
    kept = _write_run(experiments_root, leaf="trial-kept", trial="0007__fno_m2x2_h4_l1__lr-1em3")
    removed = _write_run(experiments_root, leaf="trial-removed", trial="0008__fno_m2x2_h4_l1__lr-2em3")
    (removed / "best_checkpoint.pt").unlink()
    normal = _write_run(experiments_root, leaf="normal")
    study_root = common.paths.resolve_study_dir("transient_drying", "dataset-id", "fno_study", output_root=experiments_root)
    assert kept.parent == removed.parent == study_root / "trials"

    from_experiments = discovery.discover_evaluation_runs(experiments_root)
    from_study = discovery.discover_evaluation_runs(study_root)

    assert [run.run_dir for run in from_experiments.runs] == [normal.resolve()]
    assert from_study.runs == ()
    assert from_experiments.issues == from_study.issues == ()


@pytest.mark.parametrize("recorded", ["no-file", None, "A" * 64], ids=["no-checkpoint-file", "no-digest", "malformed-digest"])
def test_a_run_without_its_best_checkpoint_or_a_well_formed_digest_of_it_stays_listed_but_not_evaluable(tmp_path: Path, recorded: str | None) -> None:
    """Fail closed for a regular run whose best checkpoint file is missing or whose summary carries no lowercase 64-hex digest of it."""
    run_dir = _write_run(tmp_path, leaf="unusable", artifact=True)
    if recorded == "no-file":
        (run_dir / "best_checkpoint.pt").unlink()
    else:
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["best_checkpoint_sha256"] = recorded
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

    (record,) = discovery.discover_evaluation_runs(tmp_path).runs

    assert record.run_dir == run_dir.resolve()
    assert record.checkpoints.best_digest is None
    assert not record.evaluable
    assert not record.action_enabled


def _labels_of(runs: Any) -> dict[str, str]:
    """Return the short label of each run by its catalog key, as the workspace controller holds them."""
    return dict(zip((run.key for run in runs), workspace._run_labels(runs), strict=True))


def _label_run(
    rollout: str | None,
    *,
    family: str | None = "fno",
    seed: int | None = 9,
    run_dir: str = "/x/a",
    run_name: str | None = None,
) -> Any:
    """Return the fields of a discovered run that its short label reads."""
    return SimpleNamespace(
        model_family=family,
        model_label="fno_m2x2_h4_l1",
        rollout=rollout,
        seed=seed,
        config_label=None,
        dataset_id=None,
        run_name=run_name or Path(run_dir).name,
        run_dir=Path(run_dir),
        evaluation_step=None,
        key=run_dir,
    )


def test_run_label_names_architecture_rollout_and_seed() -> None:
    """The label reads architecture, rollout, seed; a steady run has no rollout part."""
    runs = (_label_run("rollout 50 %, 32 h"), _label_run("no rollout", run_dir="/x/b"), _label_run(None, family="pi-uno", run_dir="/x/c"))
    assert workspace._run_labels(runs) == ("FNO · rollout 50 %, 32 h · seed 9", "FNO · no rollout · seed 9", "PI-U-NO · seed 9")


def test_run_labels_stay_unique_and_compact_when_no_saved_facet_separates_the_runs() -> None:
    """Runs no saved facet tells apart get a short digest of their directory, never their full run name or path."""
    name = "comparison__fno_m64x64_h32_l7__lr-5p3em4"
    runs = (_label_run("no rollout", run_dir="/x/a/b", run_name=name), _label_run("no rollout", run_dir="/x/b/a", run_name=name))
    labels = workspace._run_labels(runs)
    assert len(set(labels)) == 2
    for label in labels:
        assert label.startswith("FNO · no rollout · seed 9 · ")
        assert "fno_m64x64" not in label
        assert "/x/" not in label
        assert len(label) <= len("FNO · no rollout · seed 9 · ") + 24


def test_one_run_compared_at_two_steps_is_named_by_each_delta_t_once_never_by_its_artifact_folder() -> None:
    """One run selected at 0.25 h and at 1 h: the comparison labels and the labels the panel shows name each Δt once, no ``dt-`` folder."""
    steps = [discovery.artifact_plan.EvaluationStep(step, "trained_step") for step in (0.25, 1.0)]
    runs: tuple[Any, ...] = tuple(SimpleNamespace(**{**vars(_label_run(None)), "evaluation_step": step, "key": f"/x/a@{step}"}) for step in steps)
    labels = workspace._run_labels(runs, compared=True)
    panel = analysis.evaluation.panel
    shown = panel._step_runs(
        {label: panel.FrameRun(label, named=True) for label in labels},
        {label: (step.time_step_h, step.step_mode) for label, step in zip(labels, steps, strict=True)},
    )
    assert shown is not None
    for label, step in zip(labels, steps, strict=True):
        delta_t = analysis.evaluation.plots.transient.step_display(step.time_step_h, step.step_mode)
        for text in (label, shown[label].shown):
            assert "dt-" not in text
            assert (text.count("Δt"), text.count(delta_t)) == (1, 1), text


def test_run_label_without_a_resolved_family_keeps_the_model_descriptor() -> None:
    """A missing or unregistered family falls back to the architecture descriptor instead of failing."""
    labels = workspace._run_labels((_label_run(None, family=None), _label_run(None, family="bogus", run_dir="/x/b", seed=None)))
    assert labels == ("fno_m2x2_h4_l1 · seed 9", "fno_m2x2_h4_l1 · seed unavailable")


def test_ood_role_follows_the_saved_split_and_an_absent_split_has_none(tmp_path: Path) -> None:
    """Name the material-OOD artifact folder from the saved split, not config ids, and give a run without a split no role and no issue."""
    with_split = _write_run(tmp_path, leaf="with-split", artifact=True)
    without_split = _write_run(tmp_path, leaf="without-split", split=False)

    catalog = discovery.discover_evaluation_runs(tmp_path)

    by_dir = {run.run_dir: run for run in catalog.runs}
    split_run = by_dir[with_split.resolve()]
    assert split_run.ood_dataset_ids == {"material_ood": ("dataset-ood",)}
    assert [item["dataset_id"] for item in split_run.evaluation_assignments["material_ood"]] == ["dataset-ood"]
    assert split_run.ood_artifacts["material_ood"] is not None
    assert split_run.ood_artifacts["material_ood"].root == with_split.resolve() / "analysis" / "material_ood" / "dataset-ood"
    assert split_run.ood_artifacts["material_ood"].state == "ready"
    bare_run = by_dir[without_split.resolve()]
    assert bare_run.ood_dataset_ids == {}
    assert bare_run.evaluation_assignments == {}
    assert bare_run.ood_artifacts == {}
    assert catalog.issues == ()


def test_unreadable_saved_split_remains_visible_and_disables_actions(tmp_path: Path) -> None:
    """Show a saved run without claiming unknown Dataset roles or admitting outputs."""
    run_dir = _write_run(tmp_path, leaf="unreadable-split", artifact=True)
    common.paths.resolve_split_indices_path(run_dir).write_bytes(b"not a saved split")

    catalog = discovery.discover_evaluation_runs(tmp_path)

    assert len(catalog.runs) == 1
    run = catalog.runs[0]
    assert run.run_dir == run_dir
    assert run.metadata_issues
    assert run.metadata_issues[0].startswith("Saved split unavailable: ValueError")
    assert run.ood_artifacts == {}
    assert not run.action_enabled  # The ID artifact is ready; only the unreadable split blocks the action.
    assert any("Saved split unavailable" in issue.reason for issue in catalog.issues)


def test_model_family_comes_from_the_saved_config_and_an_incomplete_config_keeps_the_run_listed_disabled(tmp_path: Path) -> None:
    """
    Resolve the plain and physics-informed family of the saved config.

    A config without its loss or model block, or with an unregistered model, lists the run with an issue, its action disabled
    and, where no model label resolves, the run name as model label.
    """
    plain = _write_run(tmp_path, leaf="plain", artifact=True, physics=False)
    informed = _write_run(tmp_path, leaf="informed", artifact=True, physics=True)
    incomplete = _write_run(tmp_path, leaf="incomplete", artifact=True, physics=None)
    missing = _write_run(tmp_path, leaf="no-model", artifact=True, model_kind=None)
    unregistered = _write_run(tmp_path, leaf="odd-model", artifact=True, model_kind="bogus")

    catalog = discovery.discover_evaluation_runs(tmp_path)

    by_dir = {run.run_dir: run for run in catalog.runs}
    assert (by_dir[plain.resolve()].model_family, by_dir[informed.resolve()].model_family) == ("fno", "pi-fno")
    assert by_dir[plain.resolve()].action_enabled
    unresolved = by_dir[incomplete.resolve()]
    assert unresolved.model_family is None
    assert unresolved.model_kind == "fno"
    assert unresolved.metadata_issues[0].startswith("Model family unavailable: KeyError")
    assert not unresolved.action_enabled
    assert {issue.path for issue in catalog.issues} == {path.resolve() for path in (incomplete, missing, unregistered)}
    for path, name in ((missing, "scientific-no-model"), (unregistered, "scientific-odd-model")):
        run = by_dir[path.resolve()]
        assert run.model_label == name
        assert any(issue.startswith("Model label unavailable:") for issue in run.metadata_issues)
        assert not run.action_enabled
    assert by_dir[missing.resolve()].model_family is None
    assert by_dir[unregistered.resolve()].model_family == "bogus"


def test_colliding_model_labels_are_distinct_at_actual_controller_handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Open compatible cross-experiment models with distinct readable labels; what they share reaches the panel once, as subtitle."""
    paths = tuple(_write_run(tmp_path, leaf=name, family=name, artifact=True) for name in ("first-experiment", "second-experiment"))
    subtitles: list[str] = []
    loads = _recorded_loads(monkeypatch)
    monkeypatch.setattr(analysis.evaluation.panel, "set_figure_subtitle", lambda _panel, subtitle: subtitles.append(subtitle))
    prepared = workspace.prepare_model_comparison_evaluation_workspace(experiments_root=tmp_path)
    selected, labels = loads[-1].run_dirs, loads[-1].labels
    assert len(set(labels)) == len(labels) == 2
    assert set(selected) == set(paths)
    for path, label in zip(selected, labels, strict=True):
        assert path.relative_to(tmp_path).parts[2].split("-")[0] in label
        assert "seed 17" not in label  # both runs share it: it stands in the subtitle, in no label
    assert subtitles[-1] == "FNO · no rollout · seed 17"
    controller = prepared._controller
    assert controller is not None
    listed_names = tuple(str(box.description) for box in controller.runs.boxes.values())
    assert len(set(listed_names)) == len(listed_names) == 2
    passed = dict(zip(selected, labels, strict=True))  # the details name each run by the label its panel got
    assert all(f"{passed[run.run_dir]}: {run.run_name} <code>" in controller._details for run in controller.catalog.runs)
    prepared.close()


def test_a_comparison_that_fails_still_names_each_selected_run_by_its_label_and_full_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed load lists each run by its comparison label, an incompatible selection by its catalog label, each with its full name."""
    for name in ("first-experiment", "second-experiment"):
        _write_run(tmp_path, leaf=name, family=name, artifact=True)
    passed: dict[Path, str] = {}

    def prepare(run_dirs: tuple[Path, ...], **kwargs: Any) -> Any:
        passed.update(zip(run_dirs, kwargs["labels"], strict=True))
        message = "the comparison cannot be prepared"
        raise ValueError(message)

    monkeypatch.setattr(workspace.workflow, "prepare_model_comparison_evaluation_workspace", prepare)
    prepared = workspace.prepare_model_comparison_evaluation_workspace(experiments_root=tmp_path)
    controller = prepared._controller
    assert controller is not None
    runs = controller.catalog.runs
    assert controller.view.status.level == "error"  # the load failed
    assert all(f"{passed[run.run_dir]}: {run.run_name} <code>" in controller._details for run in runs)
    controller.runs.select([str(runs[0].run_dir)])  # one run alone is no compatible comparison
    assert controller.view.status.level == "warning"
    assert f"{controller._labels[runs[0].key]}: {runs[0].run_name} <code>" in controller._details
    prepared.close()


def _run_key(run_dir: Path, tmp_path: Path) -> str:
    """Return the ``run_names`` key of a run written below ``tmp_path`` as experiments root: its name, then the run directory below it."""
    return f"{tmp_path.name}/{run_dir.resolve().relative_to(tmp_path.resolve()).as_posix()}"


def test_custom_run_names_replace_the_labels_of_a_comparison_and_a_single_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A custom name keyed by the storage-relative run directory reaches the views stripped as the run's label.

    The other run of the comparison keeps its automatic label; the details list each run with its key, and the run choice keeps
    its automatic labels. The experiments directory is a link: its own name starts the keys, not the directory it leads to.
    """
    relocated = tmp_path / "relocated"
    paths = tuple(_write_run(relocated, leaf=name, family=name, artifact=True, seed=seed) for name, seed in (("first", 17), ("second", 18)))
    experiments = tmp_path / "03_experiments"
    experiments.symlink_to(relocated, target_is_directory=True)
    first, second = (path.resolve() for path in paths)
    keys = {path: f"03_experiments/{path.relative_to(relocated.resolve()).as_posix()}" for path in (first, second)}
    subtitles: list[str] = []
    loads = _recorded_loads(monkeypatch)
    monkeypatch.setattr(analysis.evaluation.panel, "set_figure_subtitle", lambda _panel, subtitle: subtitles.append(subtitle))
    prepared = workspace.prepare_model_comparison_evaluation_workspace(experiments_root=experiments, run_names={keys[first]: "Baseline "})
    assert dict(zip(loads[-1].run_dirs, loads[-1].labels, strict=True)) == {first: "Baseline", second: "seed 18"}
    assert subtitles[-1] == "FNO · no rollout"  # the seeds differ and the labels name them: no run key
    controller = prepared._controller
    assert controller is not None
    assert f"Baseline: {controller._run_by_key(str(first)).run_name} <code>{keys[first]}</code></li>" in controller._details
    assert "Baseline" not in {str(box.description) for box in controller.runs.boxes.values()}
    prepared.close()

    names = {first: "Baseline", second: "Other"}
    prepared = workspace.prepare_single_model_evaluation_workspace(
        experiments_root=experiments, run_names={keys[path]: name for path, name in names.items()}
    )
    assert prepared._controller is not None
    (chosen,) = prepared._controller.runs.selected()
    assert loads[-1].label == names[Path(str(chosen))]
    assert keys[Path(str(chosen))] in prepared._controller._details  # ready to copy into the names
    prepared.close()


@pytest.mark.parametrize(
    ("names", "match"),
    [
        ({"03_experiments/none": "A"}, "name no discovered run"),
        ({"FIRST": " "}, "give an empty name"),
        ({"FIRST": "Baseline", "SECOND": "Baseline "}, "give two runs one name"),
    ],
    ids=["unknown-key", "empty-name", "shared-name-but-whitespace"],
)
def test_custom_run_names_fail_closed_naming_the_keys(tmp_path: Path, names: dict[str, str], match: str) -> None:
    """
    A key that names no discovered run, an empty name, or one name for two runs refuses the workspace with the keys in the error.

    Names are judged stripped, as every view shows them: «Baseline» and «Baseline » are one name.
    """
    keys = {
        name.upper(): _run_key(_write_run(tmp_path, leaf=name, family=name, artifact=True, seed=seed), tmp_path)
        for name, seed in (("first", 17), ("second", 18))
    }
    given = {keys.get(key, key): name for key, name in names.items()}
    with pytest.raises(ValueError, match=match) as raised:
        workspace.prepare_model_comparison_evaluation_workspace(experiments_root=tmp_path, run_names=given)
    assert all(repr(key) in str(raised.value) for key in given)


def test_labels_come_from_the_whole_catalog_so_an_unselected_run_still_separates_the_selected_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs of one architecture and seed carry their distinguishing facet in the header and the legend label, whichever is selected."""
    for name in ("first-experiment", "second-experiment"):
        _write_run(tmp_path, leaf=name, family=name, artifact=True)
    loads = _recorded_loads(monkeypatch)
    prepared = workspace.prepare_single_model_evaluation_workspace(experiments_root=tmp_path)
    controller = prepared._controller
    assert controller is not None
    for key in tuple(controller.runs.boxes):
        controller.runs.select([key])
        assert loads[-1].label.startswith("FNO · no rollout · seed 17 · ")
        assert controller.runs.header.summary.endswith(loads[-1].label)
    assert len({load.label for load in loads}) == 2
    prepared.close()


def test_relocated_current_single_bundle_stays_discoverable(tmp_path: Path) -> None:
    """Keep standalone current metadata navigable after the bundle left its authored location."""
    original = _write_run(tmp_path, leaf="authored-experiment")
    moved = tmp_path / "relocated-single"
    original.rename(moved)
    catalog = discovery.discover_evaluation_runs(tmp_path)
    assert len(catalog.runs) == 1
    run = catalog.runs[0]
    assert run.run_dir == moved
    assert run.config_label == "authored-experiment/fno_m2x2_h4_l1"


_HISTORY_IDENTITY = {"objective": {"id": "rmse", "direction": "minimize"}, "effective_config_digest": "d" * 64}
_HISTORY_CHECKPOINT = "c" * 64  # the selected checkpoint digest the fake lease admits
# (epoch, point, global step, objective, ends the epoch): a validation inside epoch 1 (eligible, not the best), one at its end
# (not eligible), and the budget end in epoch 2 (the best).
_VALIDATIONS = ((1, 5, 4.0, 0.5, False), (1, 10, 10.0, None, True), (2, 20, 20.0, 0.3, True))


def _admitted_history_run(run_dir: Path, monkeypatch: pytest.MonkeyPatch, *, normal_share: float | None = None) -> None:
    """
    Write a two-epoch history with the real writer and admit the run through a fake lease that yields its checkpoint evidence.

    A ``normal_share`` makes it a drying run of 20 supervised transitions, 10 in each epoch.
    """
    task = "steady_flow" if normal_share is None else "transient_drying"
    run_dir.mkdir()
    binding = {"task": task, "run_name": "run", "checkpoint_identity": _HISTORY_IDENTITY}
    writer = epoch_history.make_epoch_state_callback(run_dir, **binding)
    for epoch, point, step, value, ends_epoch in _VALIDATIONS:
        validation = {
            "global_step": step,
            "validation/point": float(point),
            "validation/eligible": float(value is not None),
            **({} if value is None else {"id/rmse": value}),
        }
        record = {"global_step": step, "train/loss_total": 1.0 / epoch, "budget/supervised_transitions": 10.0 * epoch}
        writer(epoch, record if ends_epoch else None, validation, True)
    last = {
        "completed_epoch": 2,
        "objective_history": [
            {"point": point, "epoch": epoch, "objective_id": "rmse", "value": value, "bound_violations": {}}
            for epoch, point, _step, value, _ends in _VALIDATIONS
        ],
    }
    admitted = {
        "run_dir": run_dir,
        "config": {
            "task": task,
            "run": {"name": "run"},
            "model": {"kind": "fno"},
            "loss": {"physics": {"enabled": True}},
            "training": {"length": 20, "normal_share": normal_share},
        },
        "summary": {"task": task},
        "checkpoint_identity": _HISTORY_IDENTITY,
        "selected_checkpoint_sha256": _HISTORY_CHECKPOINT,
        "best_checkpoint": {"best_epoch": 2, "best_metric": 0.3},
        "last_checkpoint": last,
        "history": json.loads(epoch_history.history_path(run_dir).read_text(encoding="utf-8")),
    }

    @contextmanager
    def lease(path: Path | str) -> Iterator[dict[str, Any]]:
        assert Path(path) == run_dir
        yield admitted

    monkeypatch.setattr(discovery.experiments.run, "saved_artifact_run_lease", lease)


def test_a_training_history_is_read_after_admission_with_its_selected_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run's history comes back in order with the validation point of its best checkpoint."""
    run_dir = tmp_path / "steady"
    _admitted_history_run(run_dir, monkeypatch)

    history = discovery.training_history(run_dir, expected_checkpoint_sha256=_HISTORY_CHECKPOINT)

    assert (history.run_name, history.rollout_start, history.model_family) == ("run", None, "pi-fno")
    assert (history.objective_id, history.objective_direction, history.selected_point) == ("rmse", "minimize", 20)
    assert [record["validation/point"] for record in history.validations] == [5.0, 10.0, 20.0]
    assert [record["epoch"] for record in history.epochs] == [1.0, 2.0]


@pytest.mark.parametrize(("normal_share", "start"), [(0.5, 1.0), (1.0, None)], ids=["rollout", "no-rollout"])
def test_the_rollout_part_starts_where_the_normal_share_of_the_length_is_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, normal_share: float, start: float | None
) -> None:
    """10 of 20 transitions end with the first epoch; a training without a rollout has no start."""
    run_dir = tmp_path / "drying"
    _admitted_history_run(run_dir, monkeypatch, normal_share=normal_share)

    assert discovery.training_history(run_dir, expected_checkpoint_sha256=_HISTORY_CHECKPOINT).rollout_start == start


def test_a_training_history_of_another_checkpoint_than_expected_raises_with_both_digests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The admitted run's selected checkpoint digest, read under the lease, must be the expected one; a mismatch is a refusal."""
    run_dir = tmp_path / "replaced"
    _admitted_history_run(run_dir, monkeypatch)

    with pytest.raises(RuntimeError, match=rf"{'e' * 64}.*{_HISTORY_CHECKPOINT}|{_HISTORY_CHECKPOINT}.*{'e' * 64}"):
        discovery.training_history(run_dir, expected_checkpoint_sha256="e" * 64)


def _study_payload() -> dict[str, Any]:
    """Return a minimal study summary: one scored, one diverged and one failed trial."""
    prediction = {"stride": 2, "step_h": None, "mean_error": 0.2, "final_q95": 0.7, "full_error": 0.6}
    prediction |= {"seconds": 0.02, "two_core_seconds": 1.5, "gpu": "card"}
    trials = [
        {"number": 0, "status": "scored", "value": 0.02, "best_objective_so_far": 0.02, "params": {"width": 32}, "run_name": "study__trial-0000"}
        | {"start": True, "predictions": [{**prediction, "stride": 1}, prediction], "chosen": 1},
        {"number": 1, "status": "diverged", "value": None, "best_objective_so_far": 0.02, "start": True},
        {"number": 2, "status": "failed", "value": None, "best_objective_so_far": 0.02, "start": False},
    ]
    counts = {"scored": 1, "diverged": 1, "failed": 1}
    return {"study_name": "study", "trial_counts": counts, "trials": trials, "error_limit_points": 0.65, "identity": {"architecture": "fno"}}


def test_study_summary_reads_the_drawn_keys(tmp_path: Path) -> None:
    """The reader returns the trials in order with the counts the summary records, and the scored predictions where they are."""
    path = tmp_path / "study_summary.json"
    path.write_text(json.dumps(_study_payload()), encoding="utf-8")
    summary = discovery.read_study_summary(path)
    assert [(trial.number, trial.status, trial.value) for trial in summary.trials] == [
        (0, "scored", 0.02),
        (1, "diverged", None),
        (2, "failed", None),
    ]
    assert summary.trial_counts == {"scored": 1, "diverged": 1, "failed": 1}
    assert [trial.start for trial in summary.trials] == [True, True, False]  # also of a trial without a value
    first, second = summary.trials[:2]
    assert (first.params, first.run_name) == ({"width": 32}, "study__trial-0000")
    assert [own.stride for own in first.predictions] == [1, 2]
    assert first.chosen == discovery.TrialPrediction(2, None, 0.2, 0.7, 0.6, 0.02, 1.5, "card")
    assert (second.params, second.predictions, second.chosen) == ({}, (), None)
    assert (summary.error_limit_points, summary.identity) == (0.65, {"architecture": "fno"})


def test_study_summary_without_a_drawn_trial_key_is_refused(tmp_path: Path) -> None:
    """A trial that does not record its value or its best so far is refused, since null means it has none."""
    path = tmp_path / "study_summary.json"
    for missing in ("value", "best_objective_so_far"):
        payload = _study_payload()
        del payload["trials"][1][missing]
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="trial 1 must record its value and best_objective_so_far"):
            discovery.read_study_summary(path)
