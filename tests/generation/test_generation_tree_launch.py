"""Protect how Generation launchers choose and enter the frozen source tree a run executes in.

Responsibilities:
  - Check that read-only admissions leave no snapshot or tree and cannot schedule work
  - Check that a launcher driver is submitted from the bound tree of an existing campaign, restoring a pruned one, or from the current tree on request
  - Check that a driver job runs from its tree with the tree environment and an appending log
  - Check that job logs are hard-linked only into an existing owner and never replace or fail
  - Check that node jobs are submitted only from a tree
  - Check that freezing is refused inside a Slurm allocation and that a bound campaign refuses other code without an explicit transition

Design principles:
  - The real snapshot, restore and prune tool runs; Git and the scheduler are controlled
  - A test that only needs an existing tree starts from a private copy of one session-frozen project; live freezing stays fresh

This module does NOT:
  - Run Slurm, COMSOL or a real Git repository
"""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.generation import generation_campaign as campaign_service
from src.generation.contracts import generation_contracts_source as source_service
from src.generation.generation_controller import GenerationController, RunPlan
from src.generation.runtime import generation_runtime_cluster as cluster_service
from src.generation.runtime import generation_runtime_host as host_service

if TYPE_CHECKING:
    from support.source_tree import FrozenProject

_SOURCE_VARIABLES = (
    "SOURCE_TREE_ID",
    "GENERATION_GIT_COMMIT",
    "GENERATION_SOURCE_SHA256",
    "GENERATION_SOURCE_SNAPSHOT",
    "GENERATION_SOURCE_SNAPSHOT_SHA256",
    "GENERATION_NATIVE_VENV",
    "GENERATION_SOURCE_TRANSITION",
    "PROJECT_ROOT",
    "RUNTIME_ROOT",
)


def _live_layout(project: FrozenProject, **extra: str) -> host_service.HostLayout:
    environment = {key: value for key, value in os.environ.items() if key not in _SOURCE_VARIABLES and not key.startswith("SLURM")}
    scheduler = project.root / "scheduler-bin"
    scheduler.mkdir(exist_ok=True)
    (scheduler / "squeue").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (scheduler / "squeue").chmod(0o755)
    (scheduler / "sbatch").write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" > {project.root / "sbatch.argv"}\nenv > {project.root / "sbatch.env"}\necho 4711\n', encoding="utf-8"
    )
    (scheduler / "sbatch").chmod(0o755)
    path = f"{scheduler}{os.pathsep}{project.path_with_fake_git}"
    environment = {**environment, "PATH": path, "STORAGE_ROOT": str(project.storage), "RUNTIME_ROOT": str(project.runtime), **extra}
    return host_service.HostLayout.resolve(project.repository, environment=environment)


def test_read_only_admission_leaves_no_snapshot_or_tree_and_cannot_schedule(frozen_project: FrozenProject) -> None:
    """Inspection only fingerprints the checkout, keeps child work in it and refuses scheduled work."""
    layout = _live_layout(frozen_project)
    admission = host_service.admit_source(layout, freeze=False)

    assert not admission.frozen
    assert not layout.snapshots.exists()
    assert not layout.trees.exists()
    environment = host_service._child_environment(layout, admission)
    assert "SOURCE_TREE_ID" not in environment
    assert environment["GENERATION_SOURCE_SHA256"] == admission.fingerprint
    with pytest.raises(RuntimeError, match="only from a frozen source tree"):
        host_service.GenerationHost(layout, admission).call("resolve-generation-run", scheduled=True)


def test_submitting_a_driver_requires_a_live_launcher_and_a_frozen_admission(frozen_baseline: tuple[FrozenProject, dict[str, str]]) -> None:
    """A read-only admission names no tree, and a process inside a tree cannot submit from or materialize another one."""
    frozen_project, receipt = frozen_baseline
    layout = _live_layout(frozen_project)
    unfrozen = host_service.admit_source(layout, freeze=False)
    with pytest.raises(RuntimeError, match="Only a frozen admission"):
        host_service.submit_source_tree(layout, unfrozen, module="m", arguments=[], explicit_transition=False, job=_JOB)
    tree_layout = host_service.HostLayout.resolve(Path(receipt["tree_path"]), environment=frozen_project.tree_environment(receipt))
    with pytest.raises(RuntimeError, match="already runs from a frozen source tree"):
        host_service.submit_source_tree(tree_layout, unfrozen, module="m", arguments=[], explicit_transition=False, job=_JOB)
    with pytest.raises(RuntimeError, match="cannot materialize another tree"):
        host_service.admit_snapshot_tree(tree_layout, Path(receipt["snapshot_path"]))


def test_node_jobs_are_submitted_only_from_a_tree(frozen_baseline: tuple[FrozenProject, dict[str, str]], monkeypatch: pytest.MonkeyPatch) -> None:
    """Live submission is refused; a tree submission returns the job ID."""
    monkeypatch.delenv("SOURCE_TREE_ID", raising=False)
    with pytest.raises(RuntimeError, match="only from a frozen source tree"):
        cluster_service.submit_node_job(["sbatch", "--parsable", "node.sh"], git_commit="a" * 40, environment={})
    project, receipt = frozen_baseline
    for key, value in project.tree_environment(receipt).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(stdout="31337\n", returncode=0))
    assert cluster_service.submit_node_job(["sbatch", "--parsable", "node.sh"], git_commit=receipt["git_commit"], environment={}) == "31337"


_JOB = host_service.LauncherJob("dataset-steady_flow", "datasets", "standard", "06:00:00")


def _sbatch_call(project: FrozenProject) -> tuple[list[str], dict[str, str]]:
    """Return the argument vector and environment the fake sbatch recorded."""
    argv = (project.root / "sbatch.argv").read_text(encoding="utf-8").splitlines()
    environment: dict[str, str] = {}
    for line in (project.root / "sbatch.env").read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition("=")
        if separator:
            environment[name] = value
    return argv, environment


def test_submitted_launcher_runs_from_the_tree_with_its_environment(frozen_project: FrozenProject) -> None:
    """The batch job gets the tree as working directory, the launcher command with live paths mapped and the tree environment."""
    layout = _live_layout(frozen_project)
    admission = host_service.admit_source(layout, freeze=True)
    tree = admission.tree_path
    assert tree is not None

    submitted = host_service.submit_source_tree(
        layout,
        admission,
        module="src.datasets.dataset_packages",
        arguments=["run", str(frozen_project.repository / "configs/plan.yaml"), "--count", "lentil=3"],
        explicit_transition=False,
        job=_JOB,
    )

    logs = frozen_project.runtime / "logs/datasets"
    assert submitted == host_service.SubmittedLauncher("4711", str(admission.tree_id), logs / "dataset-steady_flow-4711.log")
    assert logs.is_dir()
    argv, environment = _sbatch_call(frozen_project)
    command = [str(layout.python), "-m", "src.datasets.dataset_packages", "run", str(tree / "configs/plan.yaml"), "--count", "lentil=3"]
    assert argv == [
        "--parsable",
        "--job-name=dataset-steady_flow",
        "--partition=standard",
        "--cpus-per-task=2",
        "--mem=8G",
        "--time=06:00:00",
        f"--output={logs}/dataset-steady_flow-%j.log",
        "--open-mode=append",
        f"--chdir={tree}",
        "--export=ALL",
        f"--wrap={shlex.join(command)}",
    ]
    assert {key: environment.get(key) for key in _SOURCE_VARIABLES} == {
        "SOURCE_TREE_ID": admission.tree_id,
        "GENERATION_GIT_COMMIT": admission.commit,
        "GENERATION_SOURCE_SHA256": admission.fingerprint,
        "GENERATION_SOURCE_SNAPSHOT": admission.snapshot_path,
        "GENERATION_SOURCE_SNAPSHOT_SHA256": admission.snapshot_sha256,
        "GENERATION_NATIVE_VENV": str(frozen_project.venv),
        "GENERATION_SOURCE_TRANSITION": None,
        "PROJECT_ROOT": str(tree),
        "RUNTIME_ROOT": str(frozen_project.runtime),
    }
    assert environment["STORAGE_ROOT"] == str(frozen_project.storage)
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"


def test_job_logs_link_only_into_an_existing_owner_and_never_replace_another_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A link never creates its owner, a same-inode rerun is a no-op, and a different existing file stays with a warning."""
    log = tmp_path / "runtime/logs/datasets/dataset-steady_flow-4711.log"
    log.parent.mkdir(parents=True)
    log.write_text("[1/4] plan\n", encoding="utf-8")
    owner = tmp_path / "storage/01_generation/steady_flow/campaign"
    host_service.link_job_logs(owner, [log])
    assert not owner.exists()
    assert "Warning:" in capsys.readouterr().err
    (owner / "_record").mkdir(parents=True)
    host_service.link_job_logs(owner, [log])
    host_service.link_job_logs(owner, [log])
    assert (owner / "_record/logs" / log.name).samefile(log)
    assert not capsys.readouterr().err
    stranger = tmp_path / "other" / log.name
    stranger.parent.mkdir()
    stranger.write_text("other\n", encoding="utf-8")
    host_service.link_job_logs(owner, [stranger])
    assert (owner / "_record/logs" / log.name).samefile(log)
    assert "Warning:" in capsys.readouterr().err
    # An .err that tells nothing stays out until it holds text; an empty .out is linked.
    err, out = tmp_path / "node-4711.err", tmp_path / "node-4711.out"
    err.touch()
    out.touch()
    host_service.link_job_logs(owner, [err, out])
    assert sorted(path.name for path in (owner / "_record/logs").iterdir()) == [log.name, out.name]
    err.write_text("boom\n", encoding="utf-8")
    host_service.link_job_logs(owner, [err])
    assert (owner / "_record/logs" / err.name).samefile(err)


def test_job_logs_come_from_the_submission_templates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Launcher and node jobs find their logs from their own sbatch templates."""
    runtime = tmp_path / "runtime"
    launcher_log = runtime / "logs/datasets/dataset-steady_flow-4711.log"
    node_logs = (runtime / "logs/generation/node-4711.out", runtime / "logs/generation/node-4711.err")
    for path in (launcher_log, *node_logs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("log\n", encoding="utf-8")
    monkeypatch.setenv("RUNTIME_ROOT", str(runtime))
    monkeypatch.setenv("SLURM_JOB_NAME", "dataset-steady_flow")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert host_service.current_job_log_files() == ()
    monkeypatch.setenv("SLURM_JOB_ID", "4711")
    assert host_service.current_job_log_files() == (launcher_log,)
    assert host_service.job_log_files(cluster_service.node_job_log_templates(runtime)) == node_logs


@pytest.mark.parametrize(("continue_with_current_code", "bound_tree"), [(False, True), (True, False)])
def test_run_launcher_is_submitted_from_the_tree_the_controller_chooses(
    frozen_baseline: tuple[FrozenProject, dict[str, str]], monkeypatch: pytest.MonkeyPatch, continue_with_current_code: bool, bound_tree: bool
) -> None:
    """The bound tree, restored after pruning, is chosen unless the current code is requested, which marks an explicit transition."""
    frozen_project, bound = frozen_baseline
    frozen_project.unfreeze()
    host_service.subprocess.run(["rm", "-rf", bound["tree_path"]], check=True)  # pruned meanwhile
    (frozen_project.repository / "notes.txt").write_text("newer code\n", encoding="utf-8")
    layout = _live_layout(frozen_project)
    current = host_service.admit_source(layout, freeze=True)
    monkeypatch.setattr(campaign_service, "bound_source_snapshot", lambda _identity, **_kwargs: Path(bound["snapshot_path"]))
    plan = RunPlan("campaign", "source~steady_flow~x__0123456789abcdef", "plan.yaml", "purpose", "steady_flow", {})

    submitted = GenerationController(host_service.GenerationHost(layout, current)).submit_run_tree(
        plan, module="m", arguments=["run"], continue_with_current_code=continue_with_current_code, job=_JOB
    )

    expected = bound["tree_id"] if bound_tree else str(current.tree_id)
    assert submitted.tree_id == expected
    assert (frozen_project.trees / expected).is_dir()
    argv, environment = _sbatch_call(frozen_project)
    assert f"--chdir={frozen_project.trees / expected}" in argv
    assert environment["SOURCE_TREE_ID"] == expected
    # The restored tree carries its snapshot's own fingerprint, not that of the checkout it was restored from.
    assert environment["GENERATION_SOURCE_SHA256"] == (bound["source_fingerprint_sha256"] if bound_tree else current.fingerprint)
    assert (source_service.SOURCE_TRANSITION_ENVIRONMENT_VARIABLE in environment) is continue_with_current_code


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("partition", "rsm", "partition must be one of"),
        ("cpus_per_task", 0, "cpus per task"),
        ("memory", "8 GB", "memory"),
        ("wall_time", "6h", "positive"),
        ("name", "../escape", "simple name"),
        ("log_area", "a/b", "log area one of"),
    ],
)
def test_launcher_job_rejects_unsupported_scheduler_options(field: str, value: Any, message: str) -> None:
    """Only standard or long CPU jobs with a simple name, a known log area, positive CPUs, a memory size and a positive time limit are admitted."""
    assert replace(_JOB, partition="long", wall_time="1-00:00:00").partition == "long"
    with pytest.raises(ValueError, match=message):
        replace(_JOB, **{field: value})


def test_freezing_is_refused_inside_a_slurm_allocation_before_any_git_call(frozen_baseline: tuple[FrozenProject, dict[str, str]]) -> None:
    """Compute nodes never capture or archive source: live freezing and snapshot restoration fail on the login-node message."""
    frozen_project, bound = frozen_baseline
    failing_git, git_log = frozen_project.failing_git()
    in_job = _live_layout(frozen_project, SLURM_JOB_ID="4242", PATH=f"{failing_git}{os.pathsep}{os.environ['PATH']}")

    # docs/07_reproducibility_and_validation.md names this stop by its first sentence.
    with pytest.raises(RuntimeError, match="Freeze the source on the login node"):
        host_service.admit_source(in_job, freeze=True)
    with pytest.raises(RuntimeError, match="Freeze the source on the login node"):
        host_service.admit_snapshot_tree(in_job, Path(bound["snapshot_path"]))

    assert not git_log.exists()
    read_only = host_service.admit_source(_live_layout(frozen_project, SLURM_JOB_ID="4242"), freeze=False)
    assert not read_only.frozen


def test_bound_snapshot_follows_the_latest_epoch_or_the_origin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A missing campaign has no binding, the latest epoch wins over the origin, and a campaign without any snapshot fails closed."""
    manifest_path = tmp_path / "run.json"
    monkeypatch.setattr(campaign_service.campaign_evidence, "campaign_run_manifest_path", lambda *_args, **_kwargs: manifest_path)
    assert campaign_service.bound_source_snapshot("source~steady_flow~x") is None
    manifest_path.write_text("{}", encoding="utf-8")
    origin = {"source_snapshot": {"path": "/storage/source_snapshots/aaaaaaaaaaaa-bbbbbbbbbbbb/snapshot.json"}}
    monkeypatch.setattr(campaign_service.campaign_evidence, "load_campaign_run", lambda *_args, **_kwargs: origin)
    bindings = iter(
        [
            {"source_snapshot": None},
            {"source_snapshot": "/storage/source_snapshots/cccccccccccc-dddddddddddd/snapshot.json"},
            {"source_snapshot": None},
        ]
    )
    monkeypatch.setattr(campaign_service, "_execution_binding", lambda _manifest: next(bindings))
    assert campaign_service.bound_source_snapshot("source~steady_flow~x") == Path(origin["source_snapshot"]["path"])
    latest = campaign_service.bound_source_snapshot("source~steady_flow~x")
    assert latest is not None
    assert latest.parent.name == "cccccccccccc-dddddddddddd"
    origin.clear()
    with pytest.raises(RuntimeError, match="records no source snapshot"):
        campaign_service.bound_source_snapshot("source~steady_flow~x")


def test_bound_campaign_refuses_other_code_unless_the_transition_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source change on continuation needs the launcher's explicit transition marker; unchanged source needs none."""
    monkeypatch.delenv(source_service.SOURCE_TRANSITION_ENVIRONMENT_VARIABLE, raising=False)
    campaign_service._require_explicit_source_transition("source~steady_flow~x", source_changed=False)
    with pytest.raises(RuntimeError, match="--continue-with-current-code"):
        campaign_service._require_explicit_source_transition("source~steady_flow~x", source_changed=True)
    monkeypatch.setenv(source_service.SOURCE_TRANSITION_ENVIRONMENT_VARIABLE, source_service.EXPLICIT_SOURCE_TRANSITION)
    campaign_service._require_explicit_source_transition("source~steady_flow~x", source_changed=True)
