"""Campaign node-job submission, ticket dispatch, and persisted-contract lifecycle.

Responsibilities:
  - Check the node-job seat choice, submission order, and recovery of a feeder killed around sbatch or a ticket
  - Check dispatch capacity, ticket contents, dispatch order, and draining
  - Check that the driver continues a replacement whose feeder was killed between its planning and its published inputs, also where
    the plan has changed since, and that inputs which another CPU type generates differently are refused with their case and the remedy
  - Check that a run record of another schema or with disagreeing job ownership is refused
  - Check the per-dispatch scheduler view, not-started persistence, worker binding, repeated cancellation, the stop after exhausted licence
    waits with its continuation, and node-job status
  - Check that a cancel from another process waits for a running node-job submission and then records and cancels its job
  - Check that the rendered status of a live campaign shows its active resources, admission cap and admission count
  - Check that the feed decides every validly published case once and that immutable evidence is never replaced
  - Check that the feeder's automatic failure decision skips every ineligible attempt and dispatch

Design principles:
  - Fake sbatch, squeue, sacct, sinfo, and scancel executables precede every real Slurm command on PATH
  - A crash is a BaseException raised at one exact point; the next feed cycle is the recovery under test
  - A valid publication is a stand-in at the batch-runtime boundary, or a fake COMSOL case where a twin needs solved base cases;
    decisions and the feeder are the real ones

This module does NOT:
  - Run COMSOL or the node worker
"""

from __future__ import annotations

import json
import multiprocessing as mp
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from support.fake_slurm import (
    NODE_ID,
    Crash,
    FakeSlurm,
    bind_worker,
    crash_at,
    feed,
    load_manifest,
    make_campaign,
    node_directory,
    run_id_of,
    submit,
)
from support.generation_fixtures import successful_source_case

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation import generation_campaign_status as status_formatting
from src.generation.cases import generation_cases_input as inputs
from src.generation.publication import generation_publication_campaign_evidence as campaign_evidence
from src.generation.runtime import generation_runtime_cluster as cluster
from src.generation.runtime import generation_runtime_dispatch_identity as dispatch_identity
from src.generation.runtime import generation_runtime_license as license_service
from src.generation.runtime import generation_runtime_node as node
from src.generation.runtime import generation_runtime_progress as progress

if TYPE_CHECKING:
    from collections.abc import Callable


def test_first_feed_submits_a_node_job_and_dispatches_ticketed_case_steps(generation_config_factory: Any, world: FakeSlurm) -> None:
    """The intent, node directory, sbatch, and ticket publish in order and leave the exact persisted contract."""
    campaign = make_campaign(generation_config_factory, natural_count=2)
    manifest = submit(campaign, world)

    assert manifest["state"] == "active"
    assert manifest["node_job_intent"] is None
    (node_job,) = manifest["node_jobs"]
    assert manifest["slurm_job_ids"] == [node_job["job_id"]] == ["7001"]
    assert (node_job["status"], node_job["seat"], node_job["draining"], node_job["error"]) == ("submitted", 1, False, None)
    directory = node_directory(campaign, world, node_job)
    assert sorted(path.name for path in directory.iterdir()) == ["control", "receipts", "tickets"]

    (sbatch,) = world.sbatch_arguments()
    assert "--job-name=gen-seat-1" in sbatch
    assert f"--comment={node_job['token']}" in sbatch
    assert "--dependency=singleton" in sbatch
    assert "--cpus-per-task=2" in sbatch
    assert "--exclude=tiny1" in sbatch  # at-least rule: only the smaller node of the fake sinfo is excluded, the 64-CPU node stays admitted
    assert any(argument.startswith("--wrap=") and "node-worker" in argument and str(directory) in argument for argument in sbatch)

    first, second = manifest["submissions"]
    assert [record["submission_index"] for record in manifest["submissions"]] == [1, 2]
    assert [(record["status"], record["mode"], record["attempt_index"], record["ticket_seq"]) for record in manifest["submissions"]] == [
        ("dispatched", "initial", 1, 1),
        ("dispatched", "initial", 1, 2),
    ]
    assert (first["node_job_token"], first["job_id"]) == (node_job["token"], "7001")
    assert first["step_name"] == "sf-lentil-c0001-s1"
    assert second["step_name"] == "sf-lentil-c0002-s2"
    assert node_job["next_ticket_seq"] == 3

    ticket = json.loads(node.ticket_path(directory, 1).read_text(encoding="utf-8"))
    tree = common.paths.get_project_root().resolve()
    assert ticket["kind"] == "step"
    assert (ticket["cores"], ticket["memory"], ticket["label"]) == (1, "1G", first["step_name"])
    runtime = campaign.execution_values["runtime"]
    limit = int(runtime["timeout_seconds"] + runtime["license_wait"]["maximum_wait_seconds"]) + 600  # solving, licence wait and publication
    assert ticket["required_seconds"] == limit + 120
    assert ticket["time_limit"] == f"{limit // 3600:02d}:{limit % 3600 // 60:02d}:{limit % 60:02d}"
    assert ticket["argv"] == [
        str(tree / "scripts" / "generation_node.sh"),
        str(tree),
        "campaign-case",
        manifest["campaign_run_id"],
        first["case"]["batch_name"],
        "1",
        "1",
    ]
    assert ticket["env"] == {
        "GENERATION_ATTEMPT_INDEX": "1",
        "GENERATION_CAMPAIGN_RUN_ID": manifest["campaign_run_id"],
        "GENERATION_DISPATCH_KEY": "7001-1",
        "GENERATION_SUBMISSION_INDEX": "1",
    }

    # Continuing the same campaign keeps the node jobs and dispatches and adds nothing while nothing is dispatchable.
    again = submit(campaign, world)
    assert again["node_jobs"] == manifest["node_jobs"]
    assert again["submissions"] == manifest["submissions"]
    assert len(world.sbatch_arguments()) == 1
    status = generation.campaign.campaign_status(run_id_of(campaign), storage_root=world.storage)
    assert status["slurm_job_ids"] == ["7001"]


def test_unresolved_dispatches_fill_a_node_job_before_a_second_seat_is_used(generation_config_factory: Any, world: FakeSlurm) -> None:
    """A node job holds twice its concurrent case slots in unresolved dispatches; the next dispatch needs the next seat."""
    campaign = make_campaign(generation_config_factory, natural_count=6)
    manifest = submit(campaign, world)

    first, second = manifest["node_jobs"]
    assert (first["seat"], second["seat"]) == (1, 2)
    owners = [record["node_job_token"] for record in manifest["submissions"]]
    assert owners == [first["token"]] * 4 + [second["token"]] * 2
    assert [record["ticket_seq"] for record in manifest["submissions"]] == [1, 2, 3, 4, 1, 2]
    assert [job["next_ticket_seq"] for job in manifest["node_jobs"]] == [5, 3]
    assert [arguments for arguments in world.sbatch_arguments() if "--job-name=gen-seat-2" in arguments]


@pytest.mark.parametrize("state", ["before_sbatch", "queued", "worker_record", "before_ticket"])
def test_a_feeder_killed_around_sbatch_or_a_ticket_is_continued_without_a_second_job_or_ticket(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """The next feed finds the submitted job by its token (queue, else worker record), or proves it absent, and publishes a missing ticket."""
    campaign = make_campaign(generation_config_factory)
    in_ticket = state == "before_ticket"
    owner, name = (node, "ensure_node_ticket") if in_ticket else (cluster, "submit_node_job")
    crash_at(monkeypatch, owner, name, after=not state.startswith("before"))
    with pytest.raises(Crash):
        submit(campaign, world)
    interrupted = load_manifest(campaign, world)
    (job,) = interrupted["node_jobs"]
    assert (interrupted["node_job_intent"], interrupted["slurm_job_ids"]) == ((None, ["7001"]) if in_ticket else (job["token"], []))
    if state == "before_sbatch":
        # Within the grace nothing is decided; a failing queue query keeps the intent even after it: unknown is not absent.
        assert feed(campaign, world)["node_job_intent"] == job["token"]
        monkeypatch.setattr(generation.campaign, "_NODE_INTENT_GRACE_SECONDS", 0.0)
        world.fail("squeue")
        assert feed(campaign, world)["node_job_intent"] == job["token"]
        world.fail("squeue", failing=False)
        assert world.sbatch_arguments() == []
    elif state == "worker_record":
        world.set_state("7001", "COMPLETED")
        node_record = {"schema": node.NODE_RECORD_SCHEMA, "job_id": "7001"}
        (node_directory(campaign, world, job) / node.NODE_RECORD_FILE).write_text(json.dumps(node_record), encoding="utf-8")

    recovered = feed(campaign, world)
    node_jobs = {
        "before_sbatch": [("submission_failed", None), ("submitted", "7001")],
        "worker_record": [("submitted", "7001"), ("submitted", "7002")],  # the recovered job already ended, so a new one runs the case
    }.get(state, [("submitted", "7001")])
    assert recovered["node_job_intent"] is None
    assert [(item["status"], item["job_id"]) for item in recovered["node_jobs"]] == node_jobs
    assert len(world.sbatch_arguments()) == len(recovered["slurm_job_ids"]) == sum(job_id is not None for _status, job_id in node_jobs)
    (record,) = recovered["submissions"]
    last = recovered["node_jobs"][-1]
    assert (record["status"], record["job_id"], record["ticket_seq"], last["next_ticket_seq"]) == ("dispatched", last["job_id"], 1, 2)
    assert [path.name for path in (node_directory(campaign, world, last) / "tickets").iterdir()] == ["000001.json"]


def test_seats_held_by_other_jobs_block_submission_until_one_is_free(generation_config_factory: Any, world: FakeSlurm) -> None:
    """Any own job on a seat, whichever campaign submitted it, occupies that seat; unknown is not free."""
    campaign = make_campaign(generation_config_factory)
    world.add_foreign_job("gen-seat-1", "6001")
    world.add_foreign_job("gen-seat-2", "6002")
    blocked = submit(campaign, world)
    assert (blocked["node_jobs"], blocked["submissions"], blocked["state"]) == ([], [], "active")
    assert world.sbatch_arguments() == []

    world.set_state("6002", "COMPLETED")
    freed = feed(campaign, world)
    (node_job,) = freed["node_jobs"]
    assert node_job["seat"] == 2
    assert "--job-name=gen-seat-2" in world.sbatch_arguments()[0]
    assert [item["status"] for item in freed["submissions"]] == ["dispatched"]

    world.fail("squeue")
    with pytest.raises(RuntimeError, match=r"squeue|current scheduler user|Cannot reconcile"):
        feed(campaign, world)


def test_idle_node_job_drains_with_a_stop_ticket_that_a_crash_cannot_lose(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing left to dispatch and every step finished, the node job gets exactly one stop ticket after its last ticket."""
    campaign = make_campaign(generation_config_factory)
    manifest = submit(campaign, world)
    node_job = manifest["node_jobs"][0]
    directory = node_directory(campaign, world, node_job)
    held = feed(campaign, world)["node_jobs"][0]
    assert (held["draining"], held["next_ticket_seq"]) == (False, 2)  # the dispatched step has no step accounting yet

    world.add_step("7001", 0, "sf-lentil-c0001-s1")
    crash_at(
        monkeypatch,
        generation.campaign.node_service,
        "ensure_node_ticket",
        after=False,
        when=lambda _directory, ticket: ticket.kind == node.STOP_KIND,
    )
    with pytest.raises(Crash):
        feed(campaign, world)
    interrupted = load_manifest(campaign, world)["node_jobs"][0]
    assert (interrupted["draining"], interrupted["next_ticket_seq"]) == (True, 3)
    assert not node.ticket_path(directory, 2).exists()

    drained = feed(campaign, world)["node_jobs"][0]
    assert drained == interrupted
    stop = json.loads(node.ticket_path(directory, 2).read_text(encoding="utf-8"))
    assert stop["kind"] == "stop"
    assert sorted(path.name for path in (directory / "tickets").iterdir()) == ["000001.json", "000002.json"]

    # A draining node job takes no further dispatch and is not drained twice.
    assert feed(campaign, world)["node_jobs"][0] == drained


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"schema_kind": "generation_campaign_run"}, "Unsupported or malformed campaign-run manifest"),
        ({"node_job_intent": NODE_ID}, "disagree with the submission intent"),
        ({"slurm_job_ids": ["7001", "7002"]}, "disagree with the submission intent"),
    ],
    ids=["other_schema", "intent_names_no_submission", "job_ids_disagree"],
)
def test_a_run_record_of_another_schema_or_with_disagreeing_job_ownership_is_refused(
    generation_config_factory: Any, world: FakeSlurm, change: dict[str, Any], message: str
) -> None:
    """The one run-record reader stops before anything acts on a record it does not know or whose jobs do not match its records."""
    campaign = make_campaign(generation_config_factory)
    manifest = submit(campaign, world)
    path = campaign_evidence.campaign_run_manifest_path(run_id_of(campaign), storage_root=world.storage)
    path.write_text(json.dumps({**manifest, **change}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        feed(campaign, world)
    with pytest.raises(ValueError, match=message):
        generation.campaign.amend_minimum_success_rate(
            run_id_of(campaign), "lentil", minimum_success_rate=0.5, reason="Refused", storage_root=world.storage
        )


def _age_node_job(campaign: Any, world: FakeSlurm, index: int = 0, *, seconds: int = 300) -> None:
    """Move the first observation of one ended node job into the past, as the passing of the not-started grace would."""
    path = campaign_evidence.campaign_run_manifest_path(run_id_of(campaign), storage_root=world.storage)
    run = json.loads(path.read_text(encoding="utf-8"))
    assert run["node_jobs"][index]["terminal_observed_at"] is not None
    run["node_jobs"][index]["terminal_observed_at"] = (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat()
    path.write_text(json.dumps(run), encoding="utf-8")


def _finished_receipt(directory: Path, seq: int, *, seconds_ago: int, outcome: str = "exited", exit_code: int = 0) -> None:
    """Write the finished receipt a node worker publishes for one ticket, ended ``seconds_ago`` seconds ago."""
    ended = datetime.now(UTC) - timedelta(seconds=seconds_ago)
    receipt = {
        "schema": node.FINISHED_RECEIPT_SCHEMA,
        "seq": seq,
        "started_at": (ended - timedelta(seconds=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ended_at": ended.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exit_code": exit_code,
        "host": "hpc1",
        "outcome": outcome,
    }
    node.receipt_path(directory, seq, "finished").write_text(json.dumps(receipt), encoding="utf-8")


def _status_case(campaign: Any, world: FakeSlurm, position: int = 0) -> dict[str, Any]:
    """Return one public case view of the read-only campaign status."""
    return generation.campaign.campaign_status(run_id_of(campaign), storage_root=world.storage)["cases"][position]


@pytest.mark.parametrize(
    ("step_state", "exit_code", "classified", "reason"),
    [
        ("COMPLETED", "0:0", "failed", "completed_without_valid_case_evidence"),
        ("OUT_OF_MEMORY", "0:125", "failed", "scheduler_out_of_memory"),
        ("TIMEOUT", "0:0", "timed_out", "scheduler_timeout"),
        ("CANCELLED", "0:15", "cancelled", "scheduler_cancelled"),
        ("NODE_FAIL", "0:0", "interrupted", "scheduler_node_fail"),
        ("RUNNING", "0:0", "active", "RUNNING"),
    ],
)
def test_step_accounting_not_the_allocation_decides_the_state_of_each_dispatch(
    generation_config_factory: Any, world: FakeSlurm, step_state: str, exit_code: str, classified: str, reason: str
) -> None:
    """The step's own state classifies its case while the node job runs; only an interrupted step restarts, a failed solve ends the node job."""
    campaign = make_campaign(generation_config_factory)
    manifest = submit(campaign, world)
    world.set_state("7001", "RUNNING")
    pending = _status_case(campaign, world)
    assert (pending["classified_state"], pending["scheduler_state"], pending["latest_job_id"]) == ("pending", "PENDING", "7001-1")
    world.add_step("7001", 0, manifest["submissions"][0]["step_name"], step_state, exit_code, node="hpc7")

    case = _status_case(campaign, world)
    assert (case["classified_state"], case["reason"], case["latest_job_id"]) == (classified, reason, "7001-1")
    assert case["scheduler_state"] == step_state
    assert case["node"] == "hpc7"
    after = feed(campaign, world)
    if classified in {"cancelled", "interrupted"}:
        restart = after["submissions"][1]
        assert (restart["mode"], restart["attempt_index"], restart["ticket_seq"], restart["status"]) == ("resume", 2, 2, "dispatched")
    else:
        settled = classified != "active"
        assert len(after["submissions"]) == 1
        assert (after["state"], after["node_jobs"][0]["draining"]) == ("completed_with_failures" if settled else "active", settled)


def test_finished_receipt_without_step_accounting_proves_a_launch_failure_only_after_the_grace(
    generation_config_factory: Any, world: FakeSlurm
) -> None:
    """A step that never got a Slurm step restarts without consuming an attempt once its receipt is older than the grace; the resume names it."""
    campaign = make_campaign(generation_config_factory)
    manifest = submit(campaign, world)
    directory = node_directory(campaign, world, manifest["node_jobs"][0])
    _finished_receipt(directory, 1, seconds_ago=30, outcome="launch_failed", exit_code=-1)

    recent = feed(campaign, world)
    assert [item["status"] for item in recent["submissions"]] == ["dispatched"]
    assert _status_case(campaign, world)["classified_state"] == "pending"

    _finished_receipt(directory, 1, seconds_ago=300, outcome="launch_failed", exit_code=-1)
    reclassified: list[Any] = []
    later = generation.campaign.resume_campaign(run_id_of(campaign), storage_root=world.storage, reclassified=reclassified)
    first, retry = later["submissions"]
    assert first["status"] == "not_started"
    assert "no step accounting" in first["error"]
    assert reclassified == [first]
    assert (retry["status"], retry["mode"], retry["attempt_index"], retry["job_id"], retry["ticket_seq"]) == ("dispatched", "restart", 1, "7001", 2)
    assert later["node_jobs"][0]["next_ticket_seq"] == 3


def test_node_job_that_dies_with_started_and_unstarted_tickets_restarts_both_cases_with_the_right_attempts(
    generation_config_factory: Any, world: FakeSlurm
) -> None:
    """The started step is interrupted and counts an attempt; the step that never started restarts without one."""
    campaign = make_campaign(generation_config_factory, natural_count=2)
    manifest = submit(campaign, world)
    started, unstarted = manifest["submissions"]
    world.add_step("7001", 0, started["step_name"], "NODE_FAIL")
    world.set_state("7001", "NODE_FAIL")

    waiting = feed(campaign, world)
    assert waiting["state"] == "scheduler_unknown"  # the ended node job is observed, but the missing step row is not yet proof
    assert [item["status"] for item in waiting["submissions"]] == ["dispatched", "dispatched"]
    assert waiting["node_jobs"][0]["terminal_observed_at"] is not None

    _age_node_job(campaign, world)
    recovered = feed(campaign, world)
    assert [item["status"] for item in recovered["submissions"][:2]] == ["dispatched", "not_started"]
    # The sibling reasons name an unpublished ticket or a finished receipt without step accounting.
    assert "before the step started" in recovered["submissions"][1]["error"]
    interrupted_case, restarted_case = recovered["submissions"][2:]
    assert (interrupted_case["case"], interrupted_case["mode"], interrupted_case["attempt_index"]) == (started["case"], "resume", 2)
    assert (restarted_case["case"], restarted_case["mode"], restarted_case["attempt_index"]) == (unstarted["case"], "restart", 1)
    assert {item["job_id"] for item in recovered["submissions"][2:]} == {"7002"}
    assert recovered["slurm_job_ids"] == ["7001", "7002"]


def _end_without_a_seat(campaign: Any, world: FakeSlurm, dispatch: dict[str, Any]) -> None:
    """End the step of one dispatch the way an exhausted licence wait leaves it."""
    license_service.record_license_wait(
        run_id_of(campaign),
        campaign.batches[0].batch_storage_name,
        dispatch["case"]["case_id"],
        f"{dispatch['job_id']}-{dispatch['submission_index']}",
        waited_seconds=12.0,
        checkout_attempts=3,
        solver_started=False,
        storage_root=world.storage,
    )
    world.add_step(dispatch["job_id"], int(dispatch["ticket_seq"]) - 1, dispatch["step_name"], "COMPLETED")


@pytest.mark.parametrize("killed", [False, True])
def test_exhausted_licence_waits_stop_the_campaign_once_and_a_rerun_dispatches_every_such_case_again(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch, killed: bool
) -> None:
    """Whatever ran out before the rerun runs again over its feeds, also after its driver died; only a later exhaustion stops anew."""
    tickets = "_DISPATCH_TICKETS_PER_CASE_SLOT"
    monkeypatch.setattr(generation.campaign, tickets, 3)
    campaign = make_campaign(generation_config_factory, natural_count=3, node_jobs=1, cores_per_node=1)
    first, *running = submit(campaign, world)["submissions"]
    _end_without_a_seat(campaign, world, first)
    stopped = feed(campaign, world)
    assert (stopped["state"], stopped["node_jobs"][0]["draining"], len(stopped["submissions"])) == ("license_wait_exhausted", True, 3)
    for dispatch in running:
        _end_without_a_seat(campaign, world, dispatch)
    world.set_state("7001", "COMPLETED")

    if killed:
        monkeypatch.setattr(generation.campaign, tickets, 1)
        crash_at(monkeypatch, node, "ensure_node_ticket", after=True)
        with pytest.raises(Crash):
            submit(campaign, world)
    for room in (1, 2, 3):
        monkeypatch.setattr(generation.campaign, tickets, room)
        fed = submit(campaign, world) if room == 1 else feed(campaign, world)
        assert (fed["state"], len(fed["submissions"])) == ("active", 3 + room)
    again = [(item["case"], item["mode"], item["attempt_index"], item["job_id"]) for item in fed["submissions"][3:]]
    assert again == [(item["case"], "restart", 1, "7002") for item in (first, *running)]

    _end_without_a_seat(campaign, world, fed["submissions"][3])
    status = generation.campaign.campaign_status(run_id_of(campaign), storage_root=world.storage)
    assert (status["cases"][0]["state"], status["cases"][0]["reason"]) == ("never_started", "no licence seat within 12 s (3 checkouts)")
    assert status["node_jobs"][1]["unresolved_dispatches"] == 2
    assert feed(campaign, world)["state"] == load_manifest(campaign, world)["state"] == "license_wait_exhausted"


def test_cancel_marks_every_open_node_job_and_signals_only_the_scheduler_states_it_needs(generation_config_factory: Any, world: FakeSlurm) -> None:
    """A queued allocation is cancelled outright, a running one gets TERM for its batch shell, and force kills the whole step tree."""
    campaign = make_campaign(generation_config_factory, natural_count=6)
    manifest = submit(campaign, world)
    first, second = manifest["node_jobs"]
    world.set_state(second["job_id"], "RUNNING")
    result = generation.campaign.cancel_campaign(run_id_of(campaign), storage_root=world.storage)

    assert world.log("scancel.log") == [first["job_id"], f"--signal=TERM --batch {second['job_id']}"]
    assert (result["state"], result["pending_job_ids"], result["running_job_ids"]) == ("cancel_requested", [first["job_id"]], [second["job_id"]])
    assert load_manifest(campaign, world)["state"] == "cancel_requested"
    for job in (first, second):
        assert (node_directory(campaign, world, job) / "control" / node.CANCEL_MARKER).is_file()

    generation.campaign.cancel_campaign(run_id_of(campaign), storage_root=world.storage, force=True)
    assert world.log("scancel.log")[-1] == f"--signal=KILL --full {first['job_id']} {second['job_id']}"
    assert load_manifest(campaign, world)["state"] == "force_cancel_requested"
    with pytest.raises(RuntimeError, match="all previous node jobs have terminal"):
        submit(campaign, world)


def test_a_cancel_from_another_process_waits_for_a_node_job_submission_and_then_records_and_cancels_its_job(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The campaign lock serializes cancel against feed: a cancel started during sbatch waits, then records and cancels the new job."""
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("POSIX fork context is required for a second process")
    context = mp.get_context("fork")
    campaign = make_campaign(generation_config_factory)
    cluster_service = generation.campaign.cluster_service
    real_sbatch = cluster_service.submit_node_job
    started = context.Event()

    def cancel_elsewhere() -> None:
        started.set()
        generation.campaign.cancel_campaign(run_id_of(campaign), storage_root=world.storage)

    canceller = context.Process(target=cancel_elsewhere)

    def sbatch_while_cancelled_elsewhere(*args: Any, **kwargs: Any) -> str:
        job_id = real_sbatch(*args, **kwargs)
        canceller.start()
        assert started.wait(timeout=30)
        canceller.join(timeout=1.0)
        assert canceller.is_alive(), "the cancel waits for the feed's campaign lock"
        assert load_manifest(campaign, world)["state"] == "ready"
        return job_id

    monkeypatch.setattr(cluster_service, "submit_node_job", sbatch_while_cancelled_elsewhere)
    try:
        assert submit(campaign, world)["state"] == "active"
    finally:
        canceller.join(timeout=60)
        if canceller.is_alive():
            canceller.terminate()
    assert canceller.exitcode == 0
    persisted = load_manifest(campaign, world)
    assert persisted["state"] == "cancel_requested"
    assert persisted["slurm_job_ids"] == [row[0] for row in world.jobs()] == ["7001"], "no submitted job is unrecorded"
    assert world.log("scancel.log") == ["7001"]


def test_an_interrupted_cancellation_stops_feeding_and_is_completed_by_the_same_command(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The state comes before any command, so no feed dispatches after a crash; cancelling again signals what still runs."""
    campaign = make_campaign(generation_config_factory)
    submit(campaign, world)
    crash_at(monkeypatch, node, "publish_node_cancel", after=True)
    with pytest.raises(Crash):
        generation.campaign.cancel_campaign(run_id_of(campaign), storage_root=world.storage)
    interrupted = load_manifest(campaign, world)
    assert interrupted["state"] == "cancel_requested"
    assert feed(campaign, world) == interrupted
    assert world.log("scancel.log") == []

    generation.campaign.cancel_campaign(run_id_of(campaign), storage_root=world.storage)
    assert world.log("scancel.log") == ["7001"]


def test_case_worker_binds_to_its_dispatch_and_fails_closed_otherwise(
    generation_config_factory: Any, world: FakeSlurm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step binds by submission index, allocation, case, and attempt; a record that is not yet visible is awaited, then refused."""
    campaign = make_campaign(generation_config_factory, natural_count=2)
    manifest = submit(campaign, world)
    case = manifest["submissions"][1]["case"]
    seen: list[Any] = []
    outcome = SimpleNamespace(status="interrupted")
    monkeypatch.setattr(
        generation.campaign.cluster_service, "run_campaign_case", lambda _campaign, task, **_k: seen.append(task.case_index) or outcome
    )
    run = {"storage_root": world.storage, "work_root": tmp_path / "work"}

    bind_worker(monkeypatch, manifest, index=2)
    assert generation.campaign.run_campaign_case_job(manifest["campaign_run_id"], case["batch_name"], case["case_index"], **run) is outcome
    assert seen == [case["case_index"]]
    with pytest.raises(RuntimeError, match="not bound to this exact campaign case"):
        generation.campaign.run_campaign_case_job(
            manifest["campaign_run_id"], case["batch_name"], manifest["submissions"][0]["case"]["case_index"], **run
        )
    bind_worker(monkeypatch, manifest, index=2, attempt="2")
    with pytest.raises(RuntimeError, match="not bound to this exact campaign case"):
        generation.campaign.run_campaign_case_job(manifest["campaign_run_id"], case["batch_name"], case["case_index"], **run)
    monkeypatch.delenv("GENERATION_CAMPAIGN_RUN_ID")
    with pytest.raises(RuntimeError, match="dispatch environment"):
        generation.campaign.run_campaign_case_job(manifest["campaign_run_id"], case["batch_name"], case["case_index"], **run)

    # The record can reach the node late: it is read again until it shows, then the step runs; without it the step fails closed.
    bind_worker(monkeypatch, manifest, index=2)
    reads = {"count": 0}
    real_load = campaign_evidence.load_campaign_run

    def late(*args: Any, **kwargs: Any) -> dict[str, Any]:
        loaded = real_load(*args, **kwargs)
        reads["count"] += 1
        return {**loaded, "submissions": []} if reads["count"] <= 2 else loaded

    sleeps: list[float] = []
    monkeypatch.setattr(campaign_evidence, "load_campaign_run", late)
    monkeypatch.setattr(generation.campaign, "sleep", sleeps.append)
    seen.clear()
    generation.campaign.run_campaign_case_job(manifest["campaign_run_id"], case["batch_name"], case["case_index"], **run)
    assert (len(sleeps), seen) == (2, [case["case_index"]])

    clock = iter([0.0, 1.0, 500.0])
    monkeypatch.setattr(generation.campaign, "monotonic", lambda: next(clock))
    reads["count"] = -100
    with pytest.raises(RuntimeError, match="no live record"):
        generation.campaign.run_campaign_case_job(manifest["campaign_run_id"], case["batch_name"], case["case_index"], **run)


def _submitted_campaign(generation_config_factory: Any, world: FakeSlurm, *, success_rate: float, **values: Any) -> Any:
    """Submit a steady campaign of one node job that tolerates failures down to ``success_rate``."""
    config_path, _template = generation_config_factory(
        simulation_profile="steady_flow", max_admission_cases=8, node_jobs=1, cores_per_node=8, **values
    )
    authored = {**yaml.safe_load(config_path.read_text(encoding="utf-8")), "minimum_success_rate": success_rate}
    campaign = generation.cases.config.load_campaign_config(config_path, authored_value=authored)
    submit(campaign, world)
    return campaign


def _declare_failed(campaign: Any, world: FakeSlurm, case_id: str) -> None:
    """End every open step of the campaign and declare one case failed whose solve did not converge."""
    lifecycle.record_candidate_attempt(
        "steady_flow",
        campaign.source_name,
        "lentil",
        case_id,
        attempt_index=1,
        stage="solver",
        failure_class="solver",
        reason_code=lifecycle.UNCLASSIFIED_SOLVER_REASON,
        retryable=False,
        detail="Synthetic non-converging solve",
        evidence={},
        storage_root=world.storage,
    )
    world.finish_dispatches(load_manifest(campaign, world), "FAILED", "1:0")
    failure = {"reason_code": "synthetic_nonconvergence", "detail": "Synthetic non-converging solve"}
    generation.campaign.declare_candidate_failure(run_id_of(campaign), "lentil", case_id, **failure, storage_root=world.storage)


def _campaign_with_failed_last_original(generation_config_factory: Any, world: FakeSlurm, **values: Any) -> Any:
    """Submit an s = 0.9 campaign (bound 0.95 after one failure alone), solve every original but the last and declare that one failed."""
    campaign = _submitted_campaign(generation_config_factory, world, success_rate=0.9, **values)
    *solved, (_batch, last) = [(batch, case_index) for batch in campaign.batches for case_index in batch.case_indices]
    for batch, case_index in solved:
        successful_source_case(campaign.source_name, batch, case_index, world.storage, world.storage.parent / "work")
    _declare_failed(campaign, world, f"case_{last:04d}")
    return campaign


def _campaign_with_dispatched_replacement(generation_config_factory: Any, world: FakeSlurm) -> tuple[Any, dict[str, Any]]:
    """Fail the only original of a campaign and let the feeder dispatch its replacement."""
    campaign = _campaign_with_failed_last_original(generation_config_factory, world, natural_count=1)
    fed = feed(campaign, world)
    case = fed["submissions"][-1]["case"]
    assert (case["case_id"], fed["submissions"][-1]["submission_index"]) == ("case_0002", 2)
    assert case["batch_name"] not in {batch["batch_name"] for batch in fed["batches"]}
    return campaign, fed


# Where a feeder is killed between planning a replacement and publishing its inputs, one state per branch of the recovery: before or
# after which call.
_KILLS: dict[str, tuple[Any, str, bool]] = {
    "configured": (inputs, "_initialize_input_generation_metadata", True),
    "reserved": (lifecycle, "reserve_candidate", True),
    "refused": (lifecycle, "decide_candidate", False),
    "refused_and_decided": (lifecycle, "decide_candidate", True),
    "staged_with_manifest": (inputs, "_promote_staged_cases", False),
    "moved": (inputs, "_promote_staged_cases", True),
}


def _kill_feeder(monkeypatch: pytest.MonkeyPatch, campaign: Any, world: FakeSlurm, state: str) -> None:
    """Run a feed that dies in one state of ``_KILLS`` and, as a killed process, removes nothing on its way out."""
    owner, name, after = _KILLS[state]
    with monkeypatch.context() as killed:
        killed.setattr(shutil, "rmtree", lambda *_a, **_k: None)
        crash_at(killed, owner, name, after=after)
        with pytest.raises(Crash):
            feed(campaign, world)


def _refused_bundle(*_args: Any, **_kwargs: Any) -> None:
    """Refuse the inputs of the only case that is still generated, a replacement twin."""
    message = "Synthetic refusal"
    raise generation.cases.case.TwinInputsRefusedError(message)


@pytest.mark.parametrize(
    ("kind", "state"),
    [("twin", "reserved"), ("twin", "refused"), ("twin", "refused_and_decided"), ("natural", "staged_with_manifest"), ("twin", "moved")],
)
def test_the_driver_continues_a_replacement_whose_feeder_was_killed_before_its_ticket(
    generation_config_factory: Any, fake_comsol: Path, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch, kind: str, state: str
) -> None:
    """The driver submits the authored campaign again and polls it.

    A natural case and a twin get one ticket for their one reservation. A twin with refused inputs is decided without one, and its
    slot, for which no test point is left, does not hold up the campaign.
    """
    designs = {"test": 1} if kind == "natural" else {"train": 1, "validation": 1, "test": 2, "parameter_ood": 1}
    campaign = _campaign_with_failed_last_original(generation_config_factory, world, executable=fake_comsol, designs=designs)
    if refused := state.startswith("refused"):
        monkeypatch.setattr(generation.cases.case, "generate_case_input_bundle", _refused_bundle)
    _kill_feeder(monkeypatch, campaign, world, state)

    submit(campaign, world)
    continued = generation.campaign.resume_campaign(run_id_of(campaign), storage_root=world.storage)

    *originals, replacement = lifecycle.candidate_records(campaign.profile.id, campaign.source_name, storage_root=world.storage)
    assert (len(originals), replacement["reservation"]["origin"]) == (campaign.total_case_count, "replacement")
    dispatched = [row["reservation"]["case_id"] for row in (originals if refused else [*originals, replacement])]
    assert [(item["case"]["case_id"], item["status"]) for item in continued["submissions"]] == [(case_id, "dispatched") for case_id in dispatched]
    decision = replacement["decision"]
    assert (continued["state"], decision and decision["reason_code"]) == (("complete", inputs.REFUSED_TWIN_REASON) if refused else ("active", None))
    batch = lifecycle.campaign_from_frozen_run(continued).batches[-1]
    assert tuple(inputs.admit_configured_input_references(batch, storage_root=world.storage, validation_depth="full")) == (
        () if refused else batch.case_indices
    )


def test_a_failure_declared_after_the_kill_of_a_feeder_may_change_the_replacement_that_it_had_not_reserved(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The third replacement was planned for the second slot; once the first slot is open again it goes there, over the configuration left behind."""
    campaign = _submitted_campaign(generation_config_factory, world, success_rate=0.3, natural_count=2)
    for case_id in ("case_0001", "case_0002"):
        _declare_failed(campaign, world, case_id)
    feed(campaign, world)
    _declare_failed(campaign, world, "case_0004")
    _kill_feeder(monkeypatch, campaign, world, "configured")
    _declare_failed(campaign, world, "case_0003")
    continued = feed(campaign, world)
    slots = [batch.scientific_values["replacement_design"]["target_slot"] for batch in lifecycle.campaign_from_frozen_run(continued).batches[1:]]
    assert slots == [1, 2, 1, 2]
    assert [item["case"]["case_id"] for item in continued["submissions"]] == [f"case_{index:04d}" for index in range(1, 7)]


def test_replacement_inputs_that_differ_on_another_cpu_type_are_refused_with_their_case_until_a_rerun_on_the_first_type(
    generation_config_factory: Any, fake_comsol: Path, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reservation holds the hashes of its inputs; the refusal names the case and what heals it, and the first CPU type then goes on."""
    campaign = _campaign_with_failed_last_original(generation_config_factory, world, executable=fake_comsol, designs={"test": 1})
    _kill_feeder(monkeypatch, campaign, world, "reserved")
    case_directory = lifecycle.candidate_records(campaign.profile.id, campaign.source_name, storage_root=world.storage)[-1]["case_directory"]
    path = common.paths.resolve_generation_case_reservation_path(case_directory)
    recorded = path.read_bytes()
    reservation = json.loads(recorded)
    reservation["sample"]["input_files"]["fields.csv"]["sha256"] = "0" * 64  # as the CPU type of the killed feeder wrote it
    path.write_text(json.dumps(reservation), encoding="utf-8")
    with pytest.raises(ValueError, match=r"lentil case_0002 .*only on the CPU type"):
        feed(campaign, world)
    path.write_bytes(recorded)
    assert feed(campaign, world)["submissions"][-1]["case"]["case_id"] == "case_0002"


def test_status_shows_the_runtime_progress_of_a_dispatched_replacement(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The progress of a dispatch reaches the status of its own case, also of a replacement in its own one-case batch."""
    _campaign, fed = _campaign_with_dispatched_replacement(generation_config_factory, world)
    run_id = fed["campaign_run_id"]

    bind_worker(monkeypatch, fed, index=2, step="1")
    dispatch = dispatch_identity.current_case_dispatch()
    assert dispatch is not None
    reporter = progress.RuntimeProgressReporter(run_id, dispatch.dispatch_key, storage_root=world.storage)
    assert reporter.update(phase="preparing", force=True)
    views = generation.campaign.campaign_status(run_id, storage_root=world.storage)["cases"]
    assert {view["case_id"]: view["runtime_progress"]["availability"] for view in views} == {"case_0001": "unavailable", "case_0002": "available"}


def test_explicit_rerun_requeues_a_replacement_whose_dispatch_ended_with_a_retryable_error(generation_config_factory: Any, world: FakeSlurm) -> None:
    """The explicit path hands the feeder references of the authored batches only; the replacement's batch is admitted from the frozen run."""
    campaign, fed = _campaign_with_dispatched_replacement(generation_config_factory, world)
    lifecycle.record_candidate_attempt(
        "steady_flow",
        campaign.source_name,
        "lentil",
        "case_0002",
        attempt_index=1,
        stage="publication",
        failure_class="publication",
        reason_code="synthetic_publication_error",
        retryable=True,
        detail="Synthetic worker-side publication error",
        evidence={"dispatch_key": "7001-2"},
        storage_root=world.storage,
    )
    world.finish_dispatches(fed, "FAILED", "1:0")

    rerun = submit(campaign, world)
    assert [(item["case"]["case_id"], item["attempt_index"]) for item in rerun["submissions"][1:]] == [("case_0002", 1), ("case_0002", 2)]
    assert rerun["submissions"][-1]["case"] == fed["submissions"][-1]["case"]


def test_worker_interruption_receipts_are_keyed_by_dispatch_so_steps_of_one_allocation_do_not_collide(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each step of one node job records its own interruption evidence."""
    campaign = make_campaign(generation_config_factory, natural_count=2)
    manifest = submit(campaign, world)
    paths = []
    for index, step in ((1, "0"), (2, "1")):
        bind_worker(monkeypatch, manifest, index=index, step=step)
        paths.append(
            generation.campaign.record_worker_interruption(manifest["campaign_run_id"], storage_root=world.storage, signal_name="TERM", exit_code=143)
        )
    assert [path.name for path in paths] == ["7001-1.json", "7001-2.json"]
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    assert [(item["dispatch_key"], item["slurm_job_id"], item["slurm_step_id"], item["submission_index"]) for item in records] == [
        ("7001-1", "7001", "0", 1),
        ("7001-2", "7001", "1", 2),
    ]


def test_operational_failure_is_bound_to_the_dispatch_that_raised_it(generation_config_factory: Any) -> None:
    """A retryable controller error blocks automatic feeding only while its own dispatch is the case's latest and has scheduler evidence."""
    campaign = make_campaign(generation_config_factory)
    batch = campaign.batches[0]

    def records(evidence: dict[str, Any]) -> list[dict[str, Any]]:
        attempt = {"class": "controller", "retryable": True, "evidence": evidence}
        return [{"attempts": [attempt], "decision": None, "reservation": {"batch_id": batch.batch_id, "origin": "primary", "case_id": "case_0001"}}]

    view = {"batch_id": batch.batch_id, "case_id": "case_0001", "latest_job_id": "7001-2", "state": "failed"}
    scheduler = {"active": {}, "accounted": {"7001-2": ["7001-2", "COMPLETED"]}}
    failures = generation.campaign._unexpected_operational_failure_views(campaign, records({"dispatch_key": "7001-2"}), [view], scheduler)
    assert failures == (view,)
    assert generation.campaign._unexpected_operational_failure_views(campaign, records({"dispatch_key": "7001-1"}), [view], scheduler) == ()
    with pytest.raises(RuntimeError, match="dispatch identity"):
        generation.campaign._unexpected_operational_failure_views(campaign, records({"slurm_job_id": "7001"}), [view], scheduler)


def test_status_lists_every_node_job_and_counts_dispatches(generation_config_factory: Any, world: FakeSlurm) -> None:
    """The public status names each node job with its seat, queue state, node, draining flag, and unresolved dispatches."""
    campaign = make_campaign(generation_config_factory, natural_count=6)
    submit(campaign, world)
    world.set_state("7002", "RUNNING", node="hpc9")
    status = generation.campaign.campaign_status(run_id_of(campaign), storage_root=world.storage)

    first, second = status["node_jobs"]
    assert (first["seat"], first["job_id"], first["state"], first["unresolved_dispatches"], first["open"]) == (1, "7001", "PENDING", 4, True)
    assert (second["seat"], second["job_id"], second["state"], second["node"], second["unresolved_dispatches"]) == (2, "7002", "RUNNING", "hpc9", 2)
    assert (status["open_node_jobs"], status["pending_jobs"], status["running_jobs"], status["node_job_intent"]) == (2, 6, 0, None)
    text = status_formatting.format_campaign_status_summary(status)

    def fields(prefix: str) -> list[dict[str, str]]:
        """Parse the ``key=value`` fields of every summary line that starts with ``prefix``, independent of their spacing."""
        lines = [line.removeprefix(prefix) for line in text.splitlines() if line.startswith(prefix)]
        return [dict(pair.split("=", 1) for pair in line.split() if "=" in pair) for line in lines]

    assert fields("Node job:") == [
        {"seat": "1", "job": "7001", "state": "PENDING", "unresolved": "4"},
        {"seat": "2", "job": "7002", "state": "RUNNING", "node": "hpc9", "unresolved": "2"},
    ]
    # The live campaign's active resources, its explicit cap 8 and its six fresh admissions are all known to the service.
    assert fields("Resources:") == [{"cores_per_case": "1", "node_jobs": "2", "concurrent_cases_per_node": "2", "max_admission_cases": "8"}]
    assert [line for line in text.splitlines() if line.startswith("Admission:")] == ["Admission: 6/8"]
    assert "unavailable" not in text.split("Node job:")[0]


def test_an_executed_dispatch_without_step_accounting_is_interrupted_not_unstarted(generation_config_factory: Any, world: FakeSlurm) -> None:
    """A case that left progress evidence never becomes not_started when its step row is missing; it consumed its attempt."""
    campaign = make_campaign(generation_config_factory)
    manifest = submit(campaign, world)
    record = manifest["submissions"][0]
    execution = campaign_evidence.campaign_execution_directory(run_id_of(campaign), storage_root=world.storage)
    progress = common.paths.resolve_generation_slurm_directory(execution) / f"{record['job_id']}-{record['submission_index']}.json"
    progress.parent.mkdir(parents=True, exist_ok=True)
    progress.write_text("{}\n", encoding="utf-8")
    _finished_receipt(node_directory(campaign, world, manifest["node_jobs"][0]), 1, seconds_ago=300, exit_code=2)

    later = feed(campaign, world)
    first, retry = later["submissions"]
    assert first["status"] == "dispatched", "accounting lag must never turn an executed step into a step that never started"
    assert (retry["case"], retry["attempt_index"]) == (first["case"], 2)


@pytest.mark.parametrize("submitted", [True, False])
def test_a_force_cancellation_during_an_interrupted_submission_kills_its_job_or_reports_that_it_is_incomplete(
    generation_config_factory: Any, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch, submitted: bool
) -> None:
    """A node job found by its submission token is killed; without a trace of it the state is recorded and the command must be repeated."""
    campaign = make_campaign(generation_config_factory)
    crash_at(monkeypatch, cluster, "submit_node_job", after=submitted)
    with pytest.raises(Crash):
        submit(campaign, world)
    if submitted:
        generation.campaign.cancel_campaign(run_id_of(campaign), storage_root=world.storage, force=True)
    else:
        with pytest.raises(RuntimeError, match="run the same command again"):
            generation.campaign.cancel_campaign(run_id_of(campaign), storage_root=world.storage, force=True)
    cancelled = load_manifest(campaign, world)
    assert (cancelled["state"], cancelled["node_job_intent"] is None, cancelled["slurm_job_ids"]) == (
        "force_cancel_requested",
        submitted,
        ["7001"] if submitted else [],
    )
    assert world.log("scancel.log") == (["--signal=KILL --full 7001"] if submitted else [])


def test_an_observed_node_job_end_survives_accounting_retention(generation_config_factory: Any, world: FakeSlurm) -> None:
    """An ended node job no longer holds the controller; once the feeder recorded its end, a vanished accounting row never reopens it."""
    campaign = make_campaign(generation_config_factory)
    submit(campaign, world)
    world.set_state("7001", "COMPLETED")
    status = generation.campaign.campaign_status(run_id_of(campaign), storage_root=world.storage)
    assert (status["node_jobs"][0]["state"], status["node_jobs"][0]["open"], status["open_node_jobs"]) == ("COMPLETED", False, 0)
    feed(campaign, world)
    assert load_manifest(campaign, world)["node_jobs"][0]["terminal_observed_at"] is not None
    (world.directory / "jobs").write_text("", encoding="utf-8")  # retention dropped the allocation from squeue and sacct
    status = generation.campaign.campaign_status(run_id_of(campaign), storage_root=world.storage)
    assert (status["node_jobs"][0]["open"], status["open_node_jobs"]) == (False, 0)


def _publish_valid_case(monkeypatch: pytest.MonkeyPatch, campaign: Any, manifest: dict[str, Any], storage: Path) -> None:
    """Make the only case a valid canonical publication: its HDF5, processed status and timing exist and the batch runtime admits and validates it."""
    task = cluster.campaign_tasks(campaign)[0]
    batch = campaign.batch(task.batch_name)
    source = generation.campaign._persisted_input_sources(manifest)[task.batch_name]
    reference = generation.cases.input_generation.admit_persisted_input_case(
        batch, task.case_index, source["input_generation_id"], storage_root=storage, validation_depth="evidence"
    )
    processed = generation.runtime.processed_case_directory(batch, task.case_index, storage_root=storage)
    artifact = processed / common.paths.GENERATION_RESULT_HDF5_FILENAME
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"synthetic canonical case")
    evidence = common.paths.resolve_generation_result_evidence_directory(processed)
    evidence.mkdir()
    qa_units = generation.publication.storage._INLET_QA_UNITS
    case_qa = {"values": dict.fromkeys(qa_units), "units": qa_units}
    (evidence / "status.json").write_text(json.dumps({"quality_flag_count": 0, "case_qa": case_qa}), encoding="utf-8")
    (evidence / "timing.json").write_text(json.dumps({"runtime_s": 1.0}), encoding="utf-8")
    provenance = {
        "input_generation_id": reference.source_id,
        "case_input_id": reference.case_input_id,
        "simulation_case_id": reference.simulation_case_id,
        "artifacts": {artifact.name: {"sha256": common.serialization.file_sha256(artifact)}},
        "validation": None,
    }
    runtime = generation.campaign.batch_runtime
    monkeypatch.setattr(runtime, "completed_case_is_valid", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(runtime, "validate_completed_case", lambda *_args, **_kwargs: provenance)


def _run_case_step(monkeypatch: pytest.MonkeyPatch, manifest: dict[str, Any], world: FakeSlurm, tmp_path: Path, runner: Callable[..., Any]) -> Any:
    """Run the case step of the first dispatch with ``runner`` as its case runtime, then leave the step environment."""
    case = manifest["submissions"][0]["case"]
    monkeypatch.setattr(generation.campaign.cluster_service, "run_campaign_case", runner)
    bind_worker(monkeypatch, manifest)
    try:
        return generation.campaign.run_campaign_case_job(
            manifest["campaign_run_id"], case["batch_name"], case["case_index"], storage_root=world.storage, work_root=tmp_path / "work"
        )
    finally:
        monkeypatch.delenv("GENERATION_CAMPAIGN_RUN_ID")


def _only_candidate(campaign: Any, world: FakeSlurm) -> dict[str, Any]:
    """Return the record of the campaign's only candidate."""
    (record,) = lifecycle.candidate_records(campaign.profile.id, campaign.source_name, storage_root=world.storage)
    return record


def test_the_feed_decides_a_published_case_once_also_when_its_step_raised_or_still_runs(
    generation_config_factory: Any, world: FakeSlurm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next feed, not the step, records the success of the valid publication and stops the node job; later feeds leave the decision alone."""
    campaign = make_campaign(generation_config_factory)
    manifest = submit(campaign, world)
    _publish_valid_case(monkeypatch, campaign, manifest, world.storage)

    def fails_late(*_args: Any, **_kwargs: Any) -> None:
        message = "disk full after the publication"
        raise OSError(message)

    with pytest.raises(OSError, match="disk full"):
        _run_case_step(monkeypatch, manifest, world, tmp_path, fails_late)
    assert _only_candidate(campaign, world)["decision"] is None

    completed = feed(campaign, world)
    (node_job,) = completed["node_jobs"]
    assert (completed["state"], node_job["draining"]) == ("complete", True)
    stop = node.ticket_path(node_directory(campaign, world, node_job), 2)  # the case step was ticket 1
    assert json.loads(stop.read_text(encoding="utf-8"))["kind"] == "stop"
    record = _only_candidate(campaign, world)
    decision = record["decision"]
    assert (decision["outcome"], decision["stage"], decision["detail"]) == ("successful", "publication", "Validated canonical case publication")
    assert decision["evidence"]["resources"] == {"dispatch_key": "7001-1", "slurm_job_id": "7001", "submission_index": 1, "allocated_cores": 1}

    decision_path = common.paths.resolve_generation_case_decision_path(record["case_directory"])
    decided = decision_path.stat()
    world.finish_dispatches(manifest)
    world.set_state("7001", "COMPLETED")
    assert feed(campaign, world)["state"] == "complete"
    assert (decision_path.stat().st_ino, decision_path.stat().st_mtime_ns) == (decided.st_ino, decided.st_mtime_ns)


def test_immutable_evidence_never_replaces_a_record_that_this_node_does_not_see_yet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The file server decides that a name exists: a stale existence view still compares bytes, and no temporary sibling remains."""
    path = tmp_path / "case_0001" / "_record" / "decision.json"
    lifecycle._write_new_json(path, {"outcome": "successful"})
    published = path.read_bytes()
    real_exists, real_is_file = Path.exists, Path.is_file
    monkeypatch.setattr(Path, "exists", lambda self, **kwargs: self != path and real_exists(self, **kwargs))
    monkeypatch.setattr(Path, "is_file", lambda self, **kwargs: self != path and real_is_file(self, **kwargs))
    lifecycle._write_new_json(path, {"outcome": "successful"})
    with pytest.raises(FileExistsError, match="conflicts"):
        lifecycle._write_new_json(path, {"outcome": "failed"})
    assert path.read_bytes() == published
    assert [item.name for item in path.parent.iterdir()] == ["decision.json"]


@pytest.mark.parametrize(
    ("change", "recorded"),
    [
        ({}, True),
        ({"retryable": True}, False),
        ({"dispatch_key": "7001-1"}, False),
        ({"reason_code": lifecycle.UNCLASSIFIED_SOLVER_REASON}, False),
        ({"class": "validation", "reason_code": "negative_water_state"}, True),
        ({"class": "validation", "reason_code": "transient_early_end"}, True),
        ({"class": "validation", "reason_code": "CaseExecutionError"}, False),
    ],
    ids=["eligible", "retryable", "older_dispatch", "unclassified", "negative_water_state", "transient_early_end", "other_validation"],
)
def test_the_feeder_decides_only_the_latest_terminal_runtime_stop(monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], recorded: bool) -> None:
    """Only a non-retryable typed stop, negative water state or early end of the latest accounted dispatch is decided."""
    decisions: list[str] = []
    monkeypatch.setattr(lifecycle, "execution_batch", lambda _campaign, _reservation: SimpleNamespace(batch_id="batch"))
    monkeypatch.setattr(generation.campaign, "_failure_decision_arguments", lambda *_a, **kwargs: {"reason_code": kwargs["reason_code"]})
    monkeypatch.setattr(lifecycle, "decide_candidate", lambda **kwargs: decisions.append(kwargs["reason_code"]))
    dispatches = [
        {"status": "dispatched", "job_id": "7001", "submission_index": index, "case": {"case_id": "case_0001", "batch_id": "batch"}}
        for index in (1, 2)
    ]
    manifest = {"submissions": dispatches}
    attempt = {
        "class": change.get("class", "solver"),
        "retryable": change.get("retryable", False),
        "reason_code": change.get("reason_code", "stalled"),
        "detail": "stalled: 0.00 h of 1 h simulated after 900 s solving",
        "evidence": {"dispatch_key": change.get("dispatch_key", "7001-2")},
    }
    records = ({"reservation": {"case_id": "case_0001"}, "decision": None, "attempts": [attempt]},)
    scheduler = {"active": {}, "accounted": {"7001-1": {}, "7001-2": {}}}
    campaign: Any = SimpleNamespace(point_list=None)  # a Sobol campaign: the stubbed execution batch reads nothing else
    assert generation.campaign._reconcile_runtime_failure_decisions(manifest, campaign, records, scheduler, storage_root=None) is recorded
    assert decisions == ([change.get("reason_code", "stalled")] if recorded else [])
