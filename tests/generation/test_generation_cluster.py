"""Dispatch identity, resume and admission of a campaign, and shared dispatcher primitives.

Responsibilities:
  - Check that a campaign continues under new code and resources only when asked, and under changed science never
  - Check the stop after an unexpected operational failure and the explicit continuation of a cancelled campaign
  - Check exact allocation and attempt ownership, the settled admission cap, and the admission of a stopped batch
  - Check the node-job submission from a frozen tree, node-job slot queue rows, and job-step accounting rows

Design principles:
  - Persisted intents prevent duplicate submission; operational changes preserve science
  - Hand-built run records carry one node job so dispatch, drain, and ticket files stay real

This module does NOT:
  - Contact a live scheduler or silently retry solver failures
"""

from __future__ import annotations

import copy
import json
import shlex
import subprocess
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from support.fake_slurm import (
    COMMIT,
    FakeSlurm,
    bind_worker,
    dispatch_record,
    feed,
    load_manifest,
    make_campaign,
    node_directory,
    open_node_job,
    run_id_of,
    submit,
)
from support.generation_fixtures import make_generation_config_factory

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.contracts import generation_contracts_source as source_service
from src.generation.publication import generation_publication_campaign_evidence as campaign_evidence
from src.generation.runtime import generation_runtime_cluster as cluster
from src.generation.runtime import generation_runtime_node as node

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _bind_source(storage: Path, commit: str, fingerprint: str, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Let this process run ``commit`` from a published snapshot and return the snapshot's path and digest."""
    directory = storage / "source_snapshots" / fingerprint
    directory.mkdir(parents=True)
    tracked_diff = directory / "tracked.diff"
    tracked_diff.write_bytes(b"")
    snapshot = directory / "snapshot.json"
    value = {
        "schema_kind": "generation_source_snapshot",
        "git_commit": commit,
        "source_fingerprint_sha256": fingerprint,
        "tracked_diff_sha256": common.serialization.file_sha256(tracked_diff),
        "untracked": [],
    }
    snapshot.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    binding = (str(snapshot), common.serialization.file_sha256(snapshot))
    monkeypatch.setattr(generation.campaign, "_repository_commit", lambda: commit)
    monkeypatch.setenv("GENERATION_GIT_COMMIT", commit)
    monkeypatch.setenv("GENERATION_SOURCE_SHA256", fingerprint)
    monkeypatch.setenv("GENERATION_SOURCE_SNAPSHOT", binding[0])
    monkeypatch.setenv("GENERATION_SOURCE_SNAPSHOT_SHA256", binding[1])
    return binding


def test_canonical_active_resume_rebinds_source_and_resources_without_changing_science(
    generation_config_factory: Any, world: FakeSlurm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drained source run binds later node jobs and case dispatches to a new operational epoch, only when the launcher asked for it."""
    campaign = make_campaign(generation_config_factory, natural_count=3, max_admission_cases=1)
    storage = world.storage
    commits, fingerprints = (COMMIT, "c" * 40, "e" * 40), ("b" * 64, "d" * 64, "f" * 64)
    snapshots = [_bind_source(storage, commits[0], fingerprints[0], monkeypatch)]
    submitted: list[str] = []
    submit_node_job = cluster.submit_node_job

    def recording_submit(command: list[str], *, git_commit: str, environment: dict[str, str]) -> str:
        assert environment["GENERATION_CAMPAIGN_RUN_ID"] == run_id_of(campaign)
        submitted.append(git_commit)
        return submit_node_job(command, git_commit=git_commit, environment=environment)

    monkeypatch.setattr(cluster, "submit_node_job", recording_submit)
    first = submit(campaign, world)
    origin = {"path": snapshots[0][0], "sha256": snapshots[0][1], "source_fingerprint_sha256": fingerprints[0]}
    assert first["source_snapshot"] == origin
    world.add_step("7001", 0, first["submissions"][0]["step_name"], "CANCELLED", "0:15")
    world.set_state("7001", "COMPLETED")  # a new operational epoch is admitted only once every previous node job has ended

    execution_path = campaign.source_path.parent / "execution.yaml"
    execution = yaml.safe_load(execution_path.read_text(encoding="utf-8"))
    execution["run"].update(cores_per_case=2, max_admission_cases=3)  # the explicit cap of 2 below overrides this one
    execution_path.write_text(yaml.safe_dump(execution, sort_keys=False), encoding="utf-8")
    updated = generation.cases.config.load_campaign_config(campaign.source_path)
    assert updated.campaign_digest == campaign.campaign_digest
    assert updated.batches[0].case_input_config_digest == campaign.batches[0].case_input_config_digest
    snapshots.append(_bind_source(storage, commits[1], fingerprints[1], monkeypatch))
    monkeypatch.delenv(source_service.SOURCE_TRANSITION_ENVIRONMENT_VARIABLE, raising=False)
    with pytest.raises(RuntimeError, match="--continue-with-current-code"):
        generation.campaign.submit_campaign(updated, git_commit=commits[1], storage_root=storage, max_admission_cases=2)
    assert len(lifecycle.execution_epochs(first)) == 1

    # From here on the launcher was asked to continue with the current code; the second epoch is admitted, but its feed dies.
    monkeypatch.setenv(source_service.SOURCE_TRANSITION_ENVIRONMENT_VARIABLE, source_service.EXPLICIT_SOURCE_TRANSITION)

    def stop_after_epoch(*_args: Any, **_kwargs: Any) -> None:
        message = "test-owned stop after durable epoch admission"
        raise RuntimeError(message)

    with monkeypatch.context() as scoped:
        scoped.setattr(generation.campaign, "_fill_submission_capacity", stop_after_epoch)
        with pytest.raises(RuntimeError, match="test-owned stop after durable epoch admission"):
            generation.campaign.submit_campaign(updated, git_commit=commits[1], storage_root=storage, max_admission_cases=2)
    assert submitted == [commits[0]]

    # The cancelled case restarts in a new node job that the newest epoch binds; the raised cap admits the second case beside it.
    snapshots.append(_bind_source(storage, commits[2], fingerprints[2], monkeypatch))
    resumed = generation.campaign.submit_campaign(updated, git_commit=commits[2], storage_root=storage, max_admission_cases=2)
    assert (resumed["git_commit"], resumed["source_snapshot"]) == (commits[0], origin)
    assert resumed["execution_config_digest"] == first["execution_config_digest"]
    assert submitted == [commits[0], commits[2]]
    assert resumed["slurm_job_ids"] == ["7001", "7002"]
    retry, fresh = resumed["submissions"][1:]
    assert (retry["mode"], retry["attempt_index"], retry["job_id"], retry["case"]) == ("resume", 2, "7002", first["submissions"][0]["case"])
    assert (fresh["mode"], fresh["attempt_index"], fresh["job_id"], fresh["case"]["case_id"]) == ("initial", 1, "7002", "case_0002")
    tickets = [json.loads(node.ticket_path(node_directory(campaign, world, job), 1).read_text(encoding="utf-8")) for job in resumed["node_jobs"]]
    assert [(ticket["cores"], ticket["argv"][-1]) for ticket in tickets] == [(1, "1"), (2, "2")]
    epochs = lifecycle.execution_epochs(resumed)
    assert [epoch["git_commit"] for epoch in epochs] == list(commits)
    assert [epoch["source_sha256"] for epoch in epochs] == list(fingerprints)
    assert [(epoch["source_snapshot"], epoch["source_snapshot_sha256"]) for epoch in epochs] == snapshots
    assert [epoch["first_submission_index"] for epoch in epochs] == [1, 2, 2]
    assert [generation.campaign._execution_binding(resumed, submission_index=index)["git_commit"] for index in (1, 2)] == [commits[0], commits[2]]

    # The worker entry point reads the dispatch that the newest epoch owns, with the changed cores.
    bind_worker(monkeypatch, resumed, index=2, step="1", attempt="2", cpus="2")
    outcome = SimpleNamespace(status="interrupted")
    seen: list[tuple[str, int, str]] = []

    def run_worker(worker_campaign: Any, task: Any, **_kwargs: Any) -> Any:
        seen.append((worker_campaign.source_name, worker_campaign.execution_values["cluster"]["cores_per_case"], task.case_id))
        return outcome

    monkeypatch.setattr(generation.campaign.cluster_service, "run_campaign_case", run_worker)
    case = retry["case"]
    arguments = (resumed["campaign_run_id"], case["batch_name"], case["case_index"])
    assert generation.campaign.run_campaign_case_job(*arguments, storage_root=storage, work_root=tmp_path / "worker") is outcome
    assert seen == [(campaign.source_name, 2, "case_0001")]

    common_path = campaign.source_path.parent / "common.yaml"
    scientific = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    scientific["grid"]["nx"] += 2
    scientific["grid"]["ny"] += 2
    common_path.write_text(yaml.safe_dump(scientific, sort_keys=False), encoding="utf-8")
    changed_science = generation.cases.config.load_campaign_config(campaign.source_path)
    assert changed_science.source_name == campaign.source_name
    with pytest.raises(ValueError, match="conflicting frozen scientific semantics"):
        lifecycle.create_campaign(changed_science, storage_root=storage)


def test_unexpected_operational_failure_stops_feeding_until_explicit_same_campaign_run(generation_config_factory: Any, world: FakeSlurm) -> None:
    """A retained worker exception cannot silently launch another case or retry."""
    campaign = make_campaign(generation_config_factory, natural_count=2, max_admission_cases=1)
    initial = submit(campaign, world)
    (first,) = initial["submissions"]
    lifecycle.record_candidate_attempt(
        "steady_flow",
        campaign.source_name,
        "lentil",
        str(first["case"]["case_id"]),
        attempt_index=1,
        stage="publication",
        failure_class="publication",
        reason_code="ValueError",
        retryable=True,
        detail="synthetic unexpected publication error",
        evidence={"dispatch_key": "7001-1", "exception_type": "ValueError"},
        storage_root=world.storage,
    )
    world.add_step("7001", 0, first["step_name"], "RUNNING")
    with pytest.raises(RuntimeError, match=r"stopped automatic feeding.*7001-1"):
        feed(campaign, world)
    with pytest.raises(RuntimeError, match="requires terminal step accounting"):
        submit(campaign, world)
    world.clear_steps()
    world.add_step("7001", 0, first["step_name"], "FAILED", "1:0")
    with pytest.raises(RuntimeError, match=r"stopped automatic feeding.*7001-1"):
        feed(campaign, world)
    stopped = load_manifest(campaign, world)
    assert (stopped["slurm_job_ids"], stopped["submissions"]) == (["7001"], initial["submissions"])

    resumed = submit(campaign, world)
    assert resumed["slurm_job_ids"] == ["7001"]  # the retry is a new ticket in the node job that is still alive
    retry = resumed["submissions"][1]
    assert (retry["case"], retry["mode"], retry["attempt_index"], retry["job_id"], retry["ticket_seq"]) == (first["case"], "resume", 2, "7001", 2)
    assert len(feed(campaign, world)["submissions"]) == 2


def test_tree_mode_node_job_submission_runs_from_the_tree_with_explicit_bindings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A controller running from a frozen tree submits a node job that executes from it and names every root, tree and snapshot."""
    tree_id = "a" * 12 + "-" + "b" * 12
    runtime = tmp_path / "runtime"
    tree = runtime / "sources" / tree_id
    storage = tmp_path / "storage"
    storage.mkdir()
    node_directory_path = tmp_path / "node"
    node_directory_path.mkdir()
    snapshot = storage / "source_snapshots" / tree_id / "snapshot.json"
    for name, value in (
        ("SOURCE_TREE_ID", tree_id),
        ("PROJECT_ROOT", str(tree)),
        ("STORAGE_ROOT", str(storage)),
        ("RUNTIME_ROOT", str(runtime)),
        ("GENERATION_SOURCE_SHA256", "b" * 64),
        ("GENERATION_SOURCE_SNAPSHOT", str(snapshot)),
        ("GENERATION_SOURCE_SNAPSHOT_SHA256", "c" * 64),
        ("GENERATION_NATIVE_VENV", str(runtime / "venvs/native")),
    ):
        monkeypatch.setenv(name, value)
    make_generation_config_factory(tree)  # places the tree's node launcher

    arguments: dict[str, Any] = {
        "seat": 1,
        "submission_token": "abcdef0123456789",
        "node_directory": node_directory_path,
        "storage_root": storage,
        "cores_per_node": 2,
        "node_job_memory": "4G",
        "node_job_wall_time": "01:00:00",
        "partition": "standard",
        "exclusions": [],
        "comsol_module": "Comsol/test",
        "python_executable": "python3",
        "comsol_executable": "comsol",
    }

    command = cluster.build_node_job_submission_command(**arguments)
    assert f"--chdir={tree}" in command
    worker_arguments = shlex.split(command[-1].removeprefix("--wrap="))
    assert worker_arguments[worker_arguments.index(str(tree / "scripts/generation_node.sh")) + 1] == str(tree)
    for binding in (
        f"PROJECT_ROOT={tree}",
        f"SOURCE_TREE_ID={tree_id}",
        f"RUNTIME_ROOT={runtime}",
        f"STORAGE_ROOT={storage}",
        f"GENERATION_SOURCE_SNAPSHOT={snapshot}",
        "GENERATION_SOURCE_SNAPSHOT_SHA256=" + "c" * 64,
    ):
        assert worker_arguments.count(binding) == 1
    monkeypatch.delenv("GENERATION_SOURCE_SNAPSHOT")
    monkeypatch.delenv("GENERATION_SOURCE_SNAPSHOT_SHA256")
    with pytest.raises(ValueError, match="Source-tree workers require"):
        cluster.build_node_job_submission_command(**arguments)


def test_every_input_is_published_before_the_first_sbatch_and_never_generated_or_submitted_again(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first node job starts only on complete inputs; a resubmission continues it without new inputs, node jobs or dispatches."""
    campaign = make_campaign(generation_config_factory, natural_count=2, max_admission_cases=1)
    submit_node_job = cluster.submit_node_job

    def checked_submit(command: list[str], **kwargs: Any) -> str:
        discovery = generation.cases.admission.discover_input_batches(world.storage)
        assert not discovery.issues
        assert sum(len(source.cases) for source in discovery.sources) == campaign.total_case_count
        return submit_node_job(command, **kwargs)

    monkeypatch.setattr(cluster, "submit_node_job", checked_submit)
    progress: list[Any] = []
    first = submit(campaign, world, progress=lambda event: progress.append(dict(event)))
    assert [event["scheduler_submissions"] for event in progress if event.get("operation") == "scheduler_submission"] == [1]
    assert first["scheduler_log_directory"] == str(common.paths.get_runtime_root().resolve() / "logs" / "generation")

    def regenerate(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Current canonical inputs were regenerated before resubmission.")

    monkeypatch.setattr(generation.cases.input_generation.case_service, "generate_case_input_bundle", regenerate)
    again = submit(campaign, world)
    assert (again["slurm_job_ids"], again["submissions"]) == (["7001"], first["submissions"])
    assert len(world.sbatch_arguments()) == 1


def test_archived_owned_job_uses_exact_accounting_without_claiming_unrelated_live_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """An expired live-queue ID still has terminal sacct evidence for its allocation and steps, and no active ownership."""
    commands: list[list[str]] = []

    def scheduler_output(command: list[str]) -> tuple[str, str | None]:
        commands.append(command)
        if command[0] == "squeue":
            assert any(argument.startswith("--user=") for argument in command)
            assert not any(argument.startswith("--jobs") for argument in command)
            return "99999|RUNNING|unrelated|node-other|2026-10-02T00:00:00|2026-10-02T00:00:01|00:00:01", None
        assert command[3:5] == ["--jobs", "845436"]
        if command[5] == f"--format={cluster.STEP_ACCOUNTING_FORMAT}":
            return (
                "845436.0|sf-lentil-c0001-s1|FAILED|2:0|2026-10-02T00:00:00|2026-10-02T00:00:05|2026-10-02T00:30:00|00:29:55|node-a|1|test|1024K",
                None,
            )
        return "845436|FAILED|2:0", None

    monkeypatch.setattr(generation.campaign, "_scheduler_output", scheduler_output)
    evidence = generation.campaign._scheduler_evidence(["845436"])
    generation.campaign._require_scheduler_evidence(evidence)
    assert evidence["allocations"]["active"] == {}
    assert evidence["allocations"]["accounted"]["845436"][1:3] == ["FAILED", "2:0"]
    assert evidence["steps"][("845436", "sf-lentil-c0001-s1")]["state"] == "FAILED"
    assert evidence["active"] == evidence["accounted"] == {}  # per-dispatch rows come from the dispatch records, not from the allocation
    assert [command[0] for command in commands] == ["squeue", "sacct", "sacct"]


def test_owned_live_queue_row_requires_exact_seven_field_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    """An owned row with another field count is refused before terminal accounting can hide it."""
    row = "845436|PENDING|Resources|N/A|2026-10-02T00:00:00|N/A|00:00:00|unexpected"
    monkeypatch.setattr(generation.campaign, "_scheduler_output", lambda command: (row if command[0] == "squeue" else "845436|FAILED|2:0", None))
    with pytest.raises(ValueError, match="ambiguous owned scheduler liveness evidence"):
        generation.campaign._scheduler_evidence(["845436"])


def test_invalid_current_inputs_abort_before_campaign_persistence_or_sbatch(generation_config_factory: Any, world: FakeSlurm) -> None:
    """Invalid current inputs are refused before a run record or any scheduler call."""
    campaign = make_campaign(generation_config_factory)
    lifecycle.create_campaign(campaign, storage_root=world.storage)
    generated = generation.cases.input_generation.generate_input_cases(campaign.batches[0], 1, storage_root=world.storage)
    manifest_path = generated.metadata_directory / "input_generation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "publishing"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="incomplete or invalid"):
        submit(campaign, world)
    assert [world.log(name) for name in ("sbatch.log", "squeue.log", "sacct.log")] == [[], [], []]
    assert not campaign_evidence.campaign_run_manifest_path(run_id_of(campaign), storage_root=world.storage).exists()


@pytest.mark.parametrize(
    ("state", "solver_started", "expected"),
    [
        ("pending", False, True),
        ("active", False, True),
        ("active", True, False),
        ("scheduler_unknown", False, True),
        ("interrupted", False, True),
        ("never_started", False, False),
        ("failed", False, False),
    ],
)
def test_logical_admission_membership_is_lifecycle_owned(state: str, solver_started: bool, expected: bool) -> None:
    """Count pre-solver lifecycle states and release confirmed solvers."""
    view = {"state": state, "license_wait": {"solver_started": True} if solver_started else None}
    assert generation.campaign._view_consumes_admission(view) is expected


def _hand_built_run(factory: Any, world: FakeSlurm, states: tuple[str, ...], cap: int) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    """Return a campaign, its run record with one node job and a dispatch per started case, and one case view per state."""
    campaign = make_campaign(factory, natural_count=len(states), max_admission_cases=cap)
    run_id = run_id_of(campaign)
    run_directory = campaign_evidence.campaign_run_directory(run_id, storage_root=world.storage)
    run_directory.mkdir(parents=True)
    manifest = generation.campaign._new_campaign_manifest(
        campaign,
        run_id=run_id,
        requested_commit=COMMIT,
        run_directory=run_directory,
        scheduler_log_directory=world.directory,
        storage_root=world.storage,
        input_sources={
            batch.batch_name: {
                "input_generation_id": f"input-{index:024x}",
                "source_git_commit": COMMIT,
                "case_indices": list(batch.case_indices),
            }
            for index, batch in enumerate(campaign.batches, start=1)
        },
    )
    node_job = open_node_job(manifest, world.storage)
    views = []
    for task, state in zip(cluster.campaign_tasks(campaign), states, strict=True):
        if state != "never_started":
            dispatch_record(manifest, campaign, task, node_job)
        wait = {"solver_started": True} if state == "active" else None
        views.append({**generation.campaign._task_payload(task), "state": state, "license_wait": wait, "failure_stage": None})
    return campaign, manifest, views


def _fill(world: FakeSlurm, run: tuple[Any, dict[str, Any], list[dict[str, Any]]], cap: int, **options: Any) -> dict[str, Any]:
    """Fill the capacity of a hand-built run whose node job is running and has no step accounting."""
    campaign, manifest, views = run
    allocations = {"active": {"7001": ["7001", "RUNNING"]}, "accounted": {}}
    scheduler = {"allocations": allocations, "steps": {}, "active": {}, "accounted": {}, "not_started": []}
    values = {"pending_jobs": 0, "running_jobs": 0, "storage_root": world.storage, "max_admission_cases": cap, **options}
    return generation.campaign._fill_submission_capacity(manifest, campaign, views, scheduler=scheduler, **values)


@pytest.mark.parametrize(
    ("states", "expected"),
    [
        (("successful", "never_started", "never_started"), "staged"),
        (("successful", "failed", "never_started"), "completed_with_failures"),
        (("successful", "scheduler_unknown", "never_started"), "active"),
    ],
)
def test_settled_admission_cap_persists_staged_only_for_a_failure_free_subset(
    generation_config_factory: Any, world: FakeSlurm, states: tuple[str, ...], expected: str
) -> None:
    """Persist an honest capped success state without relabeling failure or uncertainty; a settled state drains the node job."""
    admitted = sum(state != "never_started" for state in states)
    run = _hand_built_run(generation_config_factory, world, states, admitted)
    result = _fill(world, run, admitted)
    persisted = load_manifest(run[0], world)
    assert result == persisted
    assert (persisted["state"], len(persisted["submissions"])) == (expected, admitted)
    assert persisted["node_jobs"][0]["draining"] is (expected != "active")


@pytest.mark.parametrize("stopped", ["own", "other"])
def test_only_a_stopped_batch_loses_fresh_admission_while_its_running_case_continues(
    generation_config_factory: Any, world: FakeSlurm, stopped: str
) -> None:
    """A stopped batch admits no fresh case while its running case keeps the node job; another batch's stop leaves it admitting."""
    run = _hand_built_run(generation_config_factory, world, ("active", "never_started"), 2)
    batch_id = run[2][0]["batch_id"]
    result = _fill(world, run, 2, running_jobs=1, stopped={batch_id if stopped == "own" else "another-original-batch"})
    assert (result["state"], result["node_jobs"][0]["draining"]) == ("active", False)
    assert [record["case"]["case_id"] for record in result["submissions"]] == ["case_0001"] + ["case_0002"] * (stopped == "other")


def test_cancelled_canonical_campaign_requires_explicit_terminal_continuation(generation_config_factory: Any, world: FakeSlurm) -> None:
    """Keep cancellation sticky until exact node jobs drain and the user reruns CONFIG."""
    campaign = make_campaign(generation_config_factory)
    first = submit(campaign, world)
    run_id = first["campaign_run_id"]
    world.set_state("7001", "RUNNING", node="node-a")
    generation.campaign.cancel_campaign(run_id, storage_root=world.storage)
    assert feed(campaign, world)["state"] == "cancel_requested"
    for nonterminal in ("RUNNING", "UNKNOWN"):
        world.set_state("7001", nonterminal)
        with pytest.raises(RuntimeError, match="terminal scheduler evidence"):
            submit(campaign, world)
    assert load_manifest(campaign, world)["state"] == "cancel_requested"
    world.set_state("7001", "CANCELLED")
    world.add_step("7001", 0, first["submissions"][0]["step_name"], "CANCELLED", "0:15")  # the step the cancellation interrupted
    assert feed(campaign, world)["state"] == "cancel_requested"
    assert len(world.sbatch_arguments()) == 1
    assert generation.campaign.campaign_status(run_id, storage_root=world.storage)["suggested_next_command"] == (
        f"./scripts/generation run {first['campaign_config']}"
    )
    resumed = submit(campaign, world)
    assert (resumed["campaign_run_id"], resumed["slurm_job_ids"]) == (run_id, ["7001", "7002"])
    retry = resumed["submissions"][-1]
    assert (retry["mode"], retry["attempt_index"], retry["job_id"]) == ("resume", 2, "7002")


def test_canonical_attempt_uses_persisted_dispatch_identity_for_exact_ownership(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A receipt joins exactly one owned dispatch and epoch, decides the case only as the latest one, and reaches the status."""
    campaign = make_campaign(generation_config_factory)
    manifest = submit(campaign, world)
    storage = world.storage
    task = cluster.campaign_tasks(campaign)[0]
    batch = campaign.batch(task.batch_name)
    bind_worker(monkeypatch, manifest)
    receipt_path = generation.runtime.record_case_failure(
        batch,
        task.case_index,
        RuntimeError("synthetic input failure"),
        worker_slot=0,
        scheduler_kind="slurm",
        allocated_node="node-a",
        work_directory=None,
        storage_root=storage,
        failure_stage="input",
    )
    content = receipt_path.read_text(encoding="utf-8")
    receipt = json.loads(content)
    assert (receipt["job_id"], receipt["slurm_step_id"], receipt["submission_index"]) == ("7001", "0", 1)
    reference = generation.cases.input_generation.admit_configured_input_references(
        batch, storage_root=storage, validation_depth="evidence", git_commit=COMMIT
    )[task.case_index]

    def admit(record: dict[str, Any]) -> Any:
        return generation.campaign._admitted_case_attempt(record, batch, task, input_reference=reference, storage_root=storage)

    admitted = admit(manifest)
    assert (admitted.attempt.receipt_path, admitted.current) == (receipt_path, True)
    redispatched = copy.deepcopy(manifest)
    dispatch_record(redispatched, campaign, task, redispatched["node_jobs"][0], mode="resume")
    assert admit(redispatched).current is False  # an older dispatch's evidence never overrides the latest started dispatch
    for field, wrong in (("job_id", "7002"), ("submission_index", 2), ("solver_git_commit", "b" * 40)):
        receipt_path.write_text(json.dumps({**receipt, field: wrong}, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="Attempt evidence disagrees"):
            admit(manifest)
    receipt_path.write_text(content, encoding="utf-8")

    world.add_step("7001", 0, manifest["submissions"][0]["step_name"], "FAILED", "1:0")
    (case,) = generation.campaign.campaign_status(manifest["campaign_run_id"], storage_root=storage)["cases"]
    assert (case["state"], case["failure_stage"]) == ("failed", "input")


# -- shared dispatcher primitives: seat queue and step accounting --


def _fake_squeue(monkeypatch: pytest.MonkeyPatch, *, stdout: str = "", returncode: int = 0, stderr: str = "") -> list[list[str]]:
    """Replace the squeue runner and the user name; return the argument vectors it receives."""
    commands: list[list[str]] = []

    def run(arguments: Any) -> subprocess.CompletedProcess[str]:
        commands.append(list(arguments))
        return subprocess.CompletedProcess(arguments, returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(cluster, "run_scheduler_query", run)
    monkeypatch.setattr(cluster.getpass, "getuser", lambda: "tester")
    return commands


def test_query_seat_jobs_returns_every_own_nonterminal_seat_job_with_state_and_comment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows of any dispatcher come back as job ID to (seat, state, comment); a seat without a row is free."""
    commands = _fake_squeue(monkeypatch, stdout="101|gen-seat-1|RUNNING|tokenaaaa\n\n102|gen-seat-2|PENDING|\n103|gen-seat-1|PENDING|a|b\n")
    assert cluster.query_seat_jobs([2, 1, 2]) == {
        "101": (1, "RUNNING", "tokenaaaa"),
        "102": (2, "PENDING", ""),
        "103": (1, "PENDING", "a|b"),
    }
    assert commands == [["squeue", "--noheader", "--user=tester", "--name=gen-seat-1,gen-seat-2", "--format=%i|%j|%T|%k"]]


@pytest.mark.parametrize(
    ("stdout", "returncode", "match"),
    [
        ("", 1, "squeue: down"),
        ("101|gen-seat-1|RUNNING\n", 0, "malformed"),
        ("101|other-job|RUNNING|token\n", 0, "malformed"),
    ],
)
def test_query_seat_jobs_fails_closed_on_a_failed_query_or_a_malformed_row(
    monkeypatch: pytest.MonkeyPatch, stdout: str, returncode: int, match: str
) -> None:
    """An unreadable queue is an error, never a free seat."""
    _fake_squeue(monkeypatch, stdout=stdout, returncode=returncode, stderr="squeue: down")
    with pytest.raises(RuntimeError, match=match):
        cluster.query_seat_jobs([1])


def test_query_seat_jobs_reports_an_unrunnable_squeue(monkeypatch: pytest.MonkeyPatch) -> None:
    """A squeue that cannot be started becomes the same RuntimeError as a failed query."""

    def run(_arguments: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError

    monkeypatch.setattr(cluster, "run_scheduler_query", run)
    with pytest.raises(RuntimeError, match="Could not query"):
        cluster.query_seat_jobs([1])


def _slurm_answers(monkeypatch: pytest.MonkeyPatch, answer: Callable[[int], subprocess.CompletedProcess[str]]) -> list[float]:
    """Let the n-th Slurm call return ``answer(n)`` on a clock that only waiting advances; return the times of the calls."""
    calls: list[float] = []
    clock = [0.0]

    def run(_command: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(clock[0])
        return answer(len(calls))

    monkeypatch.setattr(cluster.subprocess, "run", run)
    monkeypatch.setattr(cluster, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    return calls


def test_a_scheduler_query_is_repeated_until_slurm_answers(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A refused and an unanswered query are asked again; the driver gets the first good answer and the log names the reasons."""

    def answer(number: int) -> subprocess.CompletedProcess[str]:
        if number == 1:
            return subprocess.CompletedProcess([], 1, stdout="", stderr="slurm_load_jobs error: Socket timed out on send/recv operation")
        if number == 2:
            raise subprocess.TimeoutExpired(cmd="squeue", timeout=120)
        return subprocess.CompletedProcess([], 0, stdout="7001|RUNNING", stderr="")

    calls = _slurm_answers(monkeypatch, answer)
    assert cluster.run_scheduler_query(["squeue"]).stdout == "7001|RUNNING"
    assert calls == [0.0, 30.0, 60.0]
    reported = capsys.readouterr().err
    assert "Socket timed out" in reported
    assert "no answer within" in reported


def test_a_scheduler_query_gives_up_after_its_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Slurm that stays silent ends in its last failure, never in an empty answer; a missing command is not repeated."""
    calls = _slurm_answers(monkeypatch, lambda _number: subprocess.CompletedProcess([], 1, stdout="", stderr="down"))
    result = cluster.run_scheduler_query(["squeue"])
    assert (result.returncode, result.stderr) == (1, "down")
    assert calls[-1] == cluster._QUERY_RETRY_SECONDS

    def missing(_number: int) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError

    calls = _slurm_answers(monkeypatch, missing)
    with pytest.raises(FileNotFoundError):
        cluster.run_scheduler_query(["squeue"])
    assert len(calls) == 1


def _sacct_row(job_id: str, name: str, state: str = "COMPLETED", *, exit_code: str = "0:0", max_rss: str = "") -> str:
    """Return one parsable2 row whose columns are the requested ``STEP_ACCOUNTING_FORMAT`` fields, each carrying its own value."""
    values = {
        "JobIDRaw": job_id,
        "JobName": name,
        "State": state,
        "ExitCode": exit_code,
        "Submit": "2026-10-27T10:00:00",
        "Start": "2026-10-27T10:00:05",
        "End": "2026-10-27T10:10:00",
        "Elapsed": "00:09:55",
        "NodeList": "hpc117",
        "AllocCPUS": "4",
        "Partition": "standard",
        "MaxRSS": max_rss,
    }
    return "|".join(values[column] for column in cluster.STEP_ACCOUNTING_FORMAT.split(","))


def test_parse_step_accounting_keeps_only_numeric_steps_and_normalizes_states() -> None:
    """Allocation, batch and extern rows are skipped; the step state loses its annotation and suffix.

    The rows carry the requested sacct columns, so the query format and the parsed fields are checked together.
    """
    output = "\n".join(
        [
            _sacct_row("100", "gen-seat-1", "RUNNING"),
            _sacct_row("100.batch", "batch", "RUNNING"),
            _sacct_row("100.extern", "extern", "RUNNING"),
            _sacct_row("100.0", "case-1", "COMPLETED", max_rss="2048K"),
            _sacct_row("100.1", "case-2", "CANCELLED by 123", exit_code="0:15"),
            _sacct_row("100.2", "case-3", "CANCELLED+", exit_code="0:15"),
            "",
        ]
    )
    rows = cluster.parse_step_accounting(output)
    assert sorted(rows) == [("100", "case-1"), ("100", "case-2"), ("100", "case-3")]
    assert rows[("100", "case-1")] == {
        "step_id": "0",
        "state": "COMPLETED",
        "exit_code": "0:0",
        "submit": "2026-10-27T10:00:00",
        "start": "2026-10-27T10:00:05",
        "end": "2026-10-27T10:10:00",
        "elapsed": "00:09:55",
        "node": "hpc117",
        "cpus": "4",
        "partition": "standard",
        "max_rss": "2048K",
    }
    assert (rows[("100", "case-2")]["state"], rows[("100", "case-2")]["exit_code"]) == ("CANCELLED", "0:15")
    assert rows[("100", "case-3")]["state"] == "CANCELLED"


def test_parse_step_accounting_keeps_the_highest_step_id_of_a_duplicate_name() -> None:
    """A repeated step name inside one allocation resolves to its highest step ID by number, whatever the row order."""
    rows = cluster.parse_step_accounting(
        "\n".join(
            [
                _sacct_row("100.9", "case-1", "FAILED"),
                _sacct_row("100.10", "case-1", "COMPLETED"),
                _sacct_row("100.2", "case-1", "FAILED"),
                _sacct_row("200.0", "case-1", "TIMEOUT"),
            ]
        )
    )
    assert {key: (row["step_id"], row["state"]) for key, row in rows.items()} == {
        ("100", "case-1"): ("10", "COMPLETED"),
        ("200", "case-1"): ("0", "TIMEOUT"),
    }


def test_parse_step_accounting_rejects_a_truncated_step_row() -> None:
    """A step row without every field is an error, while a truncated allocation row is not a step."""
    assert cluster.parse_step_accounting("100|gen-seat-1|RUNNING\n") == {}
    with pytest.raises(ValueError, match="malformed step row"):
        cluster.parse_step_accounting("100.0|case-1|COMPLETED|0:0\n")
