"""Persist, feed, inspect, and terminally validate one campaign run.

Responsibilities:
  - Bind campaign execution to one clean exact Git commit and execution config
  - Submit Slurm node jobs in the node-job slots and dispatch one ticket per case step within one logical admission pool
  - Persist a node-job intent before each sbatch and each dispatch record before its ticket
  - Derive one scheduler row per dispatch from step accounting, the allocation state, and the worker receipts
  - Record the success decision of every validly published case
  - Record the failed decision of a case whose solve the runtime stopped itself (stalled, timed out, solver error) or whose
    conversion found a negative water state, once its step ended
  - Record each failed attempt's typed runtime or conversion reason (a negative water state with its numbers), none for an
    interruption; write the derived ``cases.csv`` view when the campaign settles complete
  - Decide every point of a point-list run whose solve or validation ended terminally; settle the run ``blocked`` without
    replacements once all its points are decided with a failure, and name its reason code and failed points in the status
  - Validate terminal case evidence and publish exact campaign inventories

Design principles:
  - A node job owns an allocation and a dispatch owns one case step in it; run.json, tickets, control files and the feeder's
    decisions are written only under the campaign's submission lock
  - A dispatch is recorded before its ticket, so the next feed publishes a ticket that a crash kept back and never a second dispatch
  - Durable case evidence and scheduler accounting make resume duplicate-safe

This module does NOT:
  - Construct scientific cases, execute COMSOL, or build dataset packages
  - Poll indefinitely, submit a whole campaign queue, or delete remote sources
  - Run case steps itself: the generic node worker consumes the tickets

Notes:
  Entry-point flow:
    - `submit_campaign` creates or continues persisted execution and invokes the sole `feed_campaign` reconciliation and admission path.
    - `resume_campaign` re-enters that feeder; `run_campaign_case_job` is the per-step case worker boundary.
    - `campaign_status` reconstructs current campaign, scheduler, batch, and case state for inspection; each case carries
      the physical start and horizon of its batch's persisted resolved configuration, its exact ``parent_failed_case_id``
      and its typed failure reason.
  Feed cycle order:
    - Read the campaign with its reserved replacements from the frozen run, admit each with its input manifest and produce the
      inputs of each that a stopped feed left without one.
    - Plan replacements for the failed slots of every batch its minimum success rate does not stop; a decision recorded
      meanwhile that closes a batch's deficit or stops it ends planning for that batch only. One later read of the
      candidates decides the stop set, the effective admission cap (a recorded null cap follows each batch's current
      rate) and blocking. When a stopped batch stays below its count, or the cap holds back a needed candidate after a
      recorded failure, and every admitted candidate is decided, drain every open node job and settle ``blocked``. An
      authored point list plans no replacement and has no rate stop: once every point is decided and one failed, it settles
      ``blocked`` the same way and its status names ``point_list_point_failed``.
    - Resolve an interrupted node-job submission, read the scheduler, then observe ended node jobs and publish the last ticket
      of each open one if it is missing, before any new work.
    - Persist every dispatch that never started a solve. A case that ran out of its licence wait settles the campaign
      ``license_wait_exhausted``; the next feed is the user's continuation and dispatches it again.
    - Reconcile every case, decide each validly published case, and check completion by candidate decisions.
    - Decide each runtime-stopped solve or negative water state whose latest dispatch has terminal step accounting and no active dispatch; a feed
      that records one returns at once, so the next feed plans its replacement before any idle node job is drained.
    - On completion seal the selected pool, write ``cases.csv`` atomically, and drain every node job.
    - Dispatch cases into node jobs with free ticket capacity, and submit a node job on a free seat when none has.
    - Drain a node job with a stop ticket once nothing more is dispatchable or the campaign is settled.
  Dispatch evidence:
    - A dispatch is identified by its dispatch key ``<allocation>-<submission_index>``; its step row decides its state, not the allocation.
    - Without a step row it waits while its node job is alive and is persisted as ``not_started`` once the node job ended, or its
      finished receipt is, at least the grace period ago. An ended step whose licence wait found no seat is ``not_started`` too,
      because no solve began; such a case restarts without consuming an attempt.
    - Only the latest started dispatch of a case owns the case state; attempt evidence of an older dispatch is never admitted.

"""

from __future__ import annotations

import copy
import getpass
import json
import os
import re
import secrets
import subprocess
import sys
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Final

from src import common

from .cases import generation_cases_admission as admission_service
from .cases import generation_cases_config as config_service
from .cases import generation_cases_input as input_service
from .contracts import generation_contracts_profiles as profiles
from .contracts import generation_contracts_source as source_service
from .publication import generation_publication_attempt as attempt_service
from .publication import generation_publication_campaign_evidence as campaign_evidence
from .publication import generation_publication_storage as storage_service
from .runtime import generation_runtime_batch as batch_runtime
from .runtime import generation_runtime_cluster as cluster_service
from .runtime import generation_runtime_dispatch_identity as dispatch_identity
from .runtime import generation_runtime_license as license_service
from .runtime import generation_runtime_node as node_service
from .runtime import generation_runtime_progress as progress_service
from .runtime import generation_runtime_workspace as workspace_service

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

_JOB_ID_PATTERN: Final = re.compile(r"[0-9]+")
_TERMINAL_FAILURE_STATES: Final = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "TIMEOUT",
    }
)
_TERMINAL_ACCOUNTING_STATES: Final = frozenset({"COMPLETED", *_TERMINAL_FAILURE_STATES})
_ACTIVE_PENDING_STATE: Final = "PENDING"
_ATTEMPT_INDEX_ENVIRONMENT: Final = "GENERATION_ATTEMPT_INDEX"
_CANCEL_STATES: Final = frozenset({"cancel_requested", "force_cancel_requested"})
_DISPATCH_BINDING_WAIT_SECONDS: Final = 120.0  # NFS visibility of the dispatch record to a step that starts right after its ticket
_DISPATCH_BINDING_POLL_SECONDS: Final = 2.0
_NODE_INTENT_GRACE_SECONDS: Final = 120.0  # an unresolved node-job submission is proven absent only this long after its intent
_NOT_STARTED_GRACE_SECONDS: Final = (
    120.0  # a missing step row proves a never started step only this long after the node job ended or the step finished
)
_DISPATCH_TICKETS_PER_CASE_SLOT: Final = 2  # unresolved dispatches per node job: two per concurrent case slot keep the next steps queued
_ALIVE_NODE_JOB_STATES: Final = frozenset({"PENDING", "RUNNING", "CONFIGURING"})
_SETTLED_CAMPAIGN_STATES: Final = frozenset({"complete", "completed_with_failures", "staged", "blocked"})
_MAX_CONTROLLER_HANDLE_BYTES: Final = 255
_RECONCILIATION_PROGRESS_DELAY_SECONDS: Final = 2.0
_RECONCILIATION_PROGRESS_HEARTBEAT_SECONDS: Final = 30.0
_MATERIAL_JOB_CODES: Final = {
    "lentil": "lentil",
    "chickpea": "chickpea",
    "kidney_bean": "kidney",
    "field_pea": "fieldpea",
    "rapeseed": "rapeseed",
    "sunflower_seed": "sunflower",
}
_PROFILE_JOB_CODES: Final = {profiles.STEADY_FLOW_PROFILE: "sf", profiles.TRANSIENT_DRYING_PROFILE: "td"}
_STEP_NAME_PATTERN: Final = re.compile(r"[a-z]{2}-[a-z0-9]+-c[0-9]{4,}-s[1-9][0-9]*")
_MAX_STEP_NAME_LENGTH: Final = 48


@dataclass(frozen=True, slots=True)
class AdmittedCaseAttempt:
    """Bind one attempt to its exact campaign run; ``current`` marks that the case's latest started dispatch wrote it."""

    attempt: attempt_service.AttemptEvidence
    current: bool


def _utc_now() -> str:
    """Return one timezone-aware UTC timestamp."""
    return datetime.now(UTC).isoformat()


def _repository_commit() -> str:
    """Return the commit of the executing source tree after verifying the tree against its snapshot."""
    return source_service.verify_admitted_source_tree().git_commit


def _execution_config_digest(campaign: config_service.CampaignConfig) -> str:
    """Return the exact resolved execution configuration identity."""
    return common.serialization.canonical_json_sha256(campaign.execution_values)


def campaign_run_id(
    campaign: config_service.CampaignConfig,
    *,
    git_commit: str,
) -> str:
    """Return the stable source campaign controller handle."""
    source_service.validate_git_commit(git_commit)
    handle = f"source~{campaign.profile.id}~{campaign.source_name}"
    if len(handle.encode("ascii")) > _MAX_CONTROLLER_HANDLE_BYTES:
        msg = "Source campaign controller handle exceeds a filesystem component limit."
        raise ValueError(msg)
    return handle


def _repository_relative_campaign_config(campaign: config_service.CampaignConfig) -> str:
    """Return the campaign source as one safe repository-relative path."""
    repository = common.paths.get_project_root().resolve()
    source = campaign.source_path.resolve()
    try:
        relative = source.relative_to(repository)
    except ValueError as error:
        message = "Campaign configuration must remain inside the exact repository checkout."
        raise ValueError(message) from error
    value = relative.as_posix()
    if campaign_evidence.resolve_campaign_config_path(value) != source:
        message = "Campaign configuration did not resolve to its persisted repository-relative path."
        raise RuntimeError(message)
    return value


def _submission_config(campaign: config_service.CampaignConfig) -> dict[str, Any]:
    """Return the compact feeder and one-case allocation contract; a null ``max_admission_cases`` is derived (``_admission_cap``)."""
    submission = campaign.execution_values["submission"]
    cluster = campaign.execution_values["cluster"]
    return {
        "max_admission_cases": submission["max_admission_cases"],
        "poll_interval_seconds": int(submission["poll_interval_seconds"]),
        "node_jobs": int(cluster["node_jobs"]),
        "cores_per_case": int(cluster["cores_per_case"]),
        "concurrent_cases_per_node": int(cluster["concurrent_cases_per_node"]),
        "memory_per_case": cluster["memory_per_case"],
        "node_job_memory": cluster["node_job_memory"],
        "node_job_wall_time": cluster["node_job_wall_time"],
        "license_wait": copy.deepcopy(campaign.execution_values["runtime"]["license_wait"]),
        "partition": cluster["partition"],
    }


def _node_ticket_capacity(submission_config: Mapping[str, Any]) -> int:
    """Return the unresolved dispatches one node job may hold: two per concurrent case slot."""
    return _DISPATCH_TICKETS_PER_CASE_SLOT * int(submission_config["concurrent_cases_per_node"])


_EXECUTION_RESOURCE_PATHS = (
    ("site", "partition"),
    ("site", "cores_per_node"),
    ("site", "comsol_module"),
    ("site", "python_executable"),
    ("site", "comsol_executable"),
    ("runtime", "timeout_seconds"),
    ("runtime", "graceful_stop_reserve_seconds"),
    ("runtime", "executable"),
    ("runtime", "module_initialization"),
    ("cluster", "cores_per_case"),
    ("cluster", "node_jobs"),
    ("cluster", "memory_per_case"),
    ("cluster", "node_memory_overhead"),
    ("cluster", "node_memory_limit"),
    ("cluster", "node_job_wall_time"),
    ("cluster", "concurrent_cases_per_node"),
    ("cluster", "node_job_memory"),
    ("cluster", "cores_per_node"),
    ("cluster", "partition"),
    ("submission", "poll_interval_seconds"),
    ("submission", "max_admission_cases"),
)


def _assert_execution_resource_compatibility(original: Mapping[str, Any], requested: Mapping[str, Any]) -> None:
    """Allow only resource changes; retain original failure and data policies."""
    old = copy.deepcopy(dict(original))
    new = copy.deepcopy(dict(requested))
    for section, key in _EXECUTION_RESOURCE_PATHS:
        if section not in old or section not in new or key not in old[section] or key not in new[section]:
            message = f"Execution resource path {section}.{key} is absent."
            raise ValueError(message)
        new[section][key] = old[section][key]
    if new != old:
        msg = "Campaign continuation changes frozen execution policy outside the resource allowlist."
        raise ValueError(msg)


def _execution_binding(manifest: Mapping[str, Any], *, submission_index: int | None = None) -> dict[str, Any]:
    """Return the exact source and resources owning one submission epoch."""
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- evidence boundary

    epochs = lifecycle_service.execution_epochs(manifest)
    if epochs:
        if submission_index is None:
            return epochs[-1]
        matching = [record for record in epochs if record["first_submission_index"] <= submission_index]
        if matching:
            return matching[-1]
    return {
        "git_commit": manifest["git_commit"],
        "source_sha256": None,
        "source_snapshot": None,
        "source_snapshot_sha256": None,
        "execution_config_digest": manifest["execution_config_digest"],
        "submission_config": manifest["submission_config"],
    }


def _require_explicit_source_transition(run_id: str, *, source_changed: bool) -> None:
    """Refuse to continue a bound campaign with other code unless its launcher was asked to."""
    if source_changed and os.environ.get(source_service.SOURCE_TRANSITION_ENVIRONMENT_VARIABLE) != source_service.EXPLICIT_SOURCE_TRANSITION:
        message = (
            f"Campaign {run_id!r} is bound to its admitted source tree; its launcher continues it there. "
            "Pass --continue-with-current-code to continue it deliberately with the current code."
        )
        raise RuntimeError(message)


def bound_source_snapshot(run_id: str, *, storage_root: Path | str | None = None) -> Path | None:
    """
    Return the snapshot of the code state an existing campaign executes in.

    The latest execution epoch owns the binding; a campaign without epochs uses
    the snapshot admitted at its creation. ``None`` means the campaign does not
    exist yet, so a launch freezes the current code.

    Raises
    ------
    RuntimeError
        If the campaign exists but records no source snapshot.

    """
    if not campaign_evidence.campaign_run_manifest_path(run_id, storage_root=storage_root).is_file():
        return None
    manifest = campaign_evidence.load_campaign_run(run_id, storage_root=storage_root)
    binding = _execution_binding(manifest)
    value = binding["source_snapshot"]
    if value is None:
        origin = manifest.get("source_snapshot")
        value = origin.get("path") if isinstance(origin, Mapping) else None
    if not isinstance(value, str) or not value:
        message = f"Campaign {run_id!r} records no source snapshot, so its code state cannot be frozen again."
        raise RuntimeError(message)
    return Path(value)


def _requested_execution_binding(campaign: config_service.CampaignConfig, commit: str) -> dict[str, Any]:
    """Capture the admitted source and complete resolved execution values."""
    return {
        "git_commit": commit,
        "source_sha256": os.environ.get("GENERATION_SOURCE_SHA256"),
        "source_snapshot": os.environ.get("GENERATION_SOURCE_SNAPSHOT"),
        "source_snapshot_sha256": os.environ.get("GENERATION_SOURCE_SNAPSHOT_SHA256"),
        "execution_values": copy.deepcopy(campaign.execution_values),
        "execution_config_digest": _execution_config_digest(campaign),
        "submission_config": _submission_config(campaign),
    }


def _task_payload(task: cluster_service.CampaignTask) -> dict[str, Any]:
    """Return one JSON-ready exact campaign task identity."""
    return {
        "batch_name": task.batch_name,
        "batch_id": task.batch_id,
        "case_index": task.case_index,
        "case_id": task.case_id,
    }


def _task_from_payload(
    campaign: config_service.CampaignConfig,
    payload: Mapping[str, Any],
    *,
    task_index: Mapping[tuple[str, int], cluster_service.CampaignTask] | None = None,
) -> cluster_service.CampaignTask:
    """Re-resolve one persisted task against exact current campaign membership."""
    case_index = payload.get("case_index")
    if isinstance(case_index, bool) or not isinstance(case_index, int):
        message = "Persisted campaign task has no integer case index."
        raise TypeError(message)
    if task_index is None:
        task = cluster_service.require_campaign_task(
            campaign,
            batch_name=str(payload.get("batch_name")),
            case_index=case_index,
        )
    else:
        persisted_task = task_index.get((str(payload.get("batch_id")), case_index))
        if persisted_task is None:
            message = "Persisted campaign task is not configured campaign membership."
            raise ValueError(message)
        task = persisted_task
    persisted = {key: payload.get(key) for key in ("batch_name", "batch_id", "case_index", "case_id")}
    if _task_payload(task) != persisted:
        message = "Persisted campaign task no longer matches campaign membership."
        raise ValueError(message)
    return task


def _profile_job_code(campaign: config_service.CampaignConfig) -> str:
    """Return the compact readable profile component for Slurm names; a profile outside the registry has none."""
    code = _PROFILE_JOB_CODES.get(campaign.profile.id)
    if code is None:
        message = f"Unknown simulation profile {campaign.profile.id!r} for a Slurm job name. Available profiles: {', '.join(_PROFILE_JOB_CODES)}."
        raise ValueError(message)
    return code


def _step_name(
    campaign: config_service.CampaignConfig,
    task: cluster_service.CampaignTask,
    *,
    submission_index: int,
) -> str:
    """Return the readable, campaign-unique Slurm step name of one dispatch."""
    family = campaign.batch(task.batch_name).material_family
    material = _MATERIAL_JOB_CODES.get(family) or re.sub(r"[^a-z0-9]+", "", family.lower())
    value = f"{_profile_job_code(campaign)}-{material}-c{task.case_index:04d}-s{submission_index}"
    if len(value) > _MAX_STEP_NAME_LENGTH or _STEP_NAME_PATTERN.fullmatch(value) is None:
        message = f"Campaign Slurm step name is unsafe or exceeds {_MAX_STEP_NAME_LENGTH} characters: {value!r}."
        raise ValueError(message)
    return value


def _new_campaign_manifest(
    campaign: config_service.CampaignConfig,
    *,
    run_id: str,
    requested_commit: str,
    run_directory: Path,
    scheduler_log_directory: Path,
    storage_root: Path | str | None,
    input_sources: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Return durable feeder state before the first node-job submission."""
    storage = common.paths.get_storage_root(storage_root=storage_root).resolve()
    manifest = {
        "schema_kind": campaign_evidence.RUN_SCHEMA_KIND,
        "campaign_run_id": run_id,
        "campaign_name": campaign.campaign_name,
        "source_name": campaign.source_name,
        "campaign_id": campaign.campaign_id,
        "campaign_digest": campaign.campaign_digest,
        "campaign_config": _repository_relative_campaign_config(campaign),
        "simulation_profile": campaign.profile.id,
        "selected_batch_names": [batch.batch_name for batch in campaign.batches],
        "git_commit": requested_commit,
        "execution_config_digest": _execution_config_digest(campaign),
        "slurm_job_ids": [],
        "node_jobs": [],
        "node_job_intent": None,
        "scheduler_log_directory": str(scheduler_log_directory),
        "submission_config": _submission_config(campaign),
        "submissions": [],
        "remote_storage_root": str(storage),
        "campaign_meta_directory": str(run_directory),
        "batches": [
            {
                "batch_name": batch.batch_name,
                "batch_id": batch.batch_id,
                "batch_identity": batch.batch_identity,
                "case_count": len(batch.case_indices),
                "input_generation_id": str(input_sources[batch.batch_name]["input_generation_id"]),
                "input_source_git_commit": str(input_sources[batch.batch_name]["source_git_commit"]),
                "input_case_indices": list(input_sources[batch.batch_name]["case_indices"]),
                "meta_directory": str(batch_runtime.batch_meta_directory(batch, storage_root=storage)),
                "raw_directory": str(common.paths.resolve_generation_cases_directory(batch.batch_storage_name, storage_root=storage)),
                "processed_directory": str(common.paths.resolve_generation_cases_directory(batch.batch_storage_name, storage_root=storage)),
            }
            for batch in campaign.batches
        ],
        "state": "ready",
    }
    snapshot_path = os.environ.get("GENERATION_SOURCE_SNAPSHOT")
    snapshot_sha256 = os.environ.get("GENERATION_SOURCE_SNAPSHOT_SHA256")
    if snapshot_path is not None:
        if snapshot_sha256 is None:
            message = "Campaign source snapshot lacks its exact manifest hash."
            raise ValueError(message)
        manifest["source_snapshot"] = {
            "path": snapshot_path,
            "sha256": snapshot_sha256,
            "source_fingerprint_sha256": os.environ["GENERATION_SOURCE_SHA256"],
        }
    return manifest


def _scheduler_output(command: list[str]) -> tuple[str, str | None]:
    """Return the output of one scheduler query, repeated while Slurm does not answer, or one explicit unavailable reason."""
    try:
        result = cluster_service.run_scheduler_query(command)
    except OSError as error:
        return "", str(error)
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        return result.stdout.strip(), detail
    return result.stdout.strip(), None


def _current_user_squeue_command(format_fields: str) -> list[str]:
    """Query only the current user's live queue without selecting expired IDs."""
    scheduler_user = getpass.getuser()
    if not scheduler_user or any(character in scheduler_user for character in "\x00\r\n"):
        message = "Could not determine the current scheduler user safely."
        raise RuntimeError(message)
    return ["squeue", "--noheader", f"--user={scheduler_user}", f"--format={format_fields}"]


def _owned_current_user_queue_rows(
    output: str,
    *,
    owned_job_ids: Collection[str],
    exact_field_count: int | None = None,
) -> dict[str, list[str]]:
    """Admit well-formed live rows, retaining only exact persisted root jobs."""
    owned = set(owned_job_ids)
    rows: dict[str, list[str]] = {}
    minimum_fields = 2
    for raw_line in output.splitlines():
        if not raw_line.strip():
            continue
        fields = [field.strip() for field in raw_line.split("|")]
        if len(fields) < minimum_fields or not fields[0] or not fields[1]:
            message = f"squeue returned malformed current-user liveness evidence: {raw_line!r}."
            raise ValueError(message)
        job_id = fields[0]
        if job_id not in owned:
            continue
        if (exact_field_count is not None and len(fields) != exact_field_count) or job_id in rows:
            message = f"squeue returned ambiguous owned scheduler liveness evidence: {raw_line!r}."
            raise ValueError(message)
        rows[job_id] = fields
    return rows


def _parse_scheduler_rows(output: str, *, field_count: int) -> dict[str, list[str]]:
    """Return exact root-job scheduler rows keyed by numeric job ID."""
    rows: dict[str, list[str]] = {}
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) < field_count or _JOB_ID_PATTERN.fullmatch(fields[0]) is None:
            continue
        rows[fields[0]] = fields
    return rows


def _empty_scheduler_command() -> dict[str, Any]:
    """Return the evidence of a scheduler query that was not needed."""
    return {"command": [], "output": "", "error": None}


def _scheduler_evidence(job_ids: Sequence[str]) -> dict[str, Any]:
    """Query the campaign's node-job allocations and their job steps from the live queue and durable accounting.

    ``allocations`` holds the node-job rows by allocation id and ``steps`` the job-step accounting rows by
    ``(allocation id, step name)``. ``active`` and ``accounted`` stay empty here: they are the per-dispatch rows
    keyed by dispatch key that ``_dispatch_evidence`` derives from these rows and the dispatch records.
    """
    if not job_ids:
        return {
            "squeue": _empty_scheduler_command(),
            "sacct": _empty_scheduler_command(),
            "sacct_steps": _empty_scheduler_command(),
            "allocations": {"active": {}, "accounted": {}},
            "steps": {},
            "active": {},
            "accounted": {},
            "not_started": [],
        }
    selection = ",".join(job_ids)
    squeue_command = _current_user_squeue_command("%i|%T|%R|%N|%V|%S|%M")
    sacct_command = [
        "sacct",
        "--noheader",
        "--parsable2",
        "--jobs",
        selection,
        "--format=JobIDRaw,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocCPUS,Partition",
    ]
    steps_command = ["sacct", "--noheader", "--parsable2", "--jobs", selection, f"--format={cluster_service.STEP_ACCOUNTING_FORMAT}"]
    squeue_output, squeue_error = _scheduler_output(squeue_command)
    sacct_output, sacct_error = _scheduler_output(sacct_command)
    steps_output, steps_error = _scheduler_output(steps_command)
    steps: dict[tuple[str, str], dict[str, str]] = {}
    if steps_error is None:
        try:
            steps = cluster_service.parse_step_accounting(steps_output)
        except ValueError as error:
            steps_error = str(error)
    return {
        "squeue": {"command": squeue_command, "output": squeue_output, "error": squeue_error},
        "sacct": {"command": sacct_command, "output": sacct_output, "error": sacct_error},
        "sacct_steps": {"command": steps_command, "output": steps_output, "error": steps_error},
        "allocations": {
            "active": {} if squeue_error is not None else _owned_current_user_queue_rows(squeue_output, owned_job_ids=job_ids, exact_field_count=7),
            "accounted": _parse_scheduler_rows(sacct_output, field_count=3),
        },
        "steps": steps,
        "active": {},
        "accounted": {},
        "not_started": [],
    }


def _require_scheduler_evidence(evidence: Mapping[str, Any]) -> None:
    """Fail closed unless the live queue, allocation accounting, and step accounting queries all succeeded."""
    for owner in ("squeue", "sacct", "sacct_steps"):
        error = evidence[owner]["error"]
        if error is not None:
            message = f"Cannot reconcile campaign jobs because {owner} failed: {error}"
            raise RuntimeError(message)


def _persist_manifest(manifest: Mapping[str, Any], *, storage_root: Path | str | None) -> None:
    """Persist the feeder state atomically; the single feeder writer holds the submission lock."""
    common.serialization.atomic_write_json(
        campaign_evidence.campaign_run_manifest_path(str(manifest["campaign_run_id"]), storage_root=storage_root),
        manifest,
    )


def _node_job_directory(manifest: Mapping[str, Any], record: Mapping[str, Any], *, storage_root: Path | str | None) -> Path:
    """Return the absolute node directory of one node-job record."""
    directory = campaign_evidence.campaign_node_job_directory(str(manifest["campaign_run_id"]), str(record["token"]), storage_root=storage_root)
    return directory if directory.is_absolute() else directory.resolve()


def _node_job_liveness(record: Mapping[str, Any], scheduler: Mapping[str, Any], directory: Path) -> str:
    """Classify one submitted node job as ``alive`` (queued or running), ``terminal`` (ended), or ``unknown`` (not yet judged).

    A worker exit record, a persisted terminal observation, or a terminal accounting state ends the node job; a
    missing queue row alone does not, because accounting can lag the queue. The persisted observation keeps the end
    monotonic after accounting retention has dropped the allocation.
    """
    if record.get("terminal_observed_at") is not None or node_service.read_node_record(directory, "exit") is not None:
        return "terminal"
    job_id = str(record["job_id"])
    if job_id in scheduler["allocations"]["active"]:
        return "alive"
    accounted_state = _scheduler_field(scheduler["allocations"]["accounted"].get(job_id), 1)
    if accounted_state is not None and _scheduler_state(accounted_state) in _TERMINAL_ACCOUNTING_STATES:
        return "terminal"
    return "unknown"


def _open_node_jobs(
    manifest: Mapping[str, Any],
    scheduler: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
) -> list[dict[str, Any]]:
    """Return the submitted node jobs that are not known to have ended, in record order."""
    return [
        record
        for record in manifest["node_jobs"]
        if record["status"] == "submitted"
        and _node_job_liveness(record, scheduler, _node_job_directory(manifest, record, storage_root=storage_root)) != "terminal"
    ]


def _observe_terminal_node_jobs(
    manifest: Mapping[str, Any],
    scheduler: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
) -> None:
    """Record once when the feeder first sees each submitted node job ended."""
    changed = False
    for record in manifest["node_jobs"]:
        if record["status"] != "submitted" or record["terminal_observed_at"] is not None:
            continue
        if _node_job_liveness(record, scheduler, _node_job_directory(manifest, record, storage_root=storage_root)) == "terminal":
            record["terminal_observed_at"] = _utc_now()
            changed = True
    if changed:
        _persist_manifest(manifest, storage_root=storage_root)


def _record_submitted_node_job(manifest: dict[str, Any], record: dict[str, Any], job_id: str, *, storage_root: Path | str | None) -> None:
    """Persist the job id of one submitted node job and clear the intent."""
    record["status"] = "submitted"
    record["job_id"] = job_id
    manifest["slurm_job_ids"].append(job_id)
    manifest["node_job_intent"] = None
    _persist_manifest(manifest, storage_root=storage_root)


def _fail_node_job_submission(manifest: dict[str, Any], record: dict[str, Any], error: str, *, storage_root: Path | str | None) -> None:
    """Persist a node-job submission that certainly created no job."""
    record["status"] = "submission_failed"
    record["error"] = error
    manifest["node_job_intent"] = None
    _persist_manifest(manifest, storage_root=storage_root)


def _recover_node_job_intent(manifest: dict[str, Any], *, storage_root: Path | str | None) -> bool:
    """Resolve an interrupted node-job submission; return whether the intent is clear and the feed may go on.

    The queue row of the seat whose comment is the submission token, else the worker's ``node.json``, names the job.
    Only a failed query, or less than the grace period without any trace, leaves the intent unresolved; a submission
    with no queue row, no worker record, and a full grace period behind it is proven absent.
    """
    token = manifest["node_job_intent"]
    if token is None:
        return True
    record = next(item for item in manifest["node_jobs"] if item["token"] == token)
    try:
        rows = cluster_service.query_seat_jobs([int(record["seat"])])
    except RuntimeError as error:
        print(f"Node-job submission {token} stays unresolved: {error}", file=sys.stderr)
        return False
    matches = [job_id for job_id, (_seat, _state, comment) in rows.items() if comment == token]
    if len(matches) > 1:
        message = f"Node-job recovery for token {token} is ambiguous across jobs {sorted(matches)}."
        raise RuntimeError(message)
    job_id = matches[0] if matches else None
    if job_id is None:
        worker_record = node_service.read_node_record(_node_job_directory(manifest, record, storage_root=storage_root), "node")
        job_id = None if worker_record is None else str(worker_record["job_id"])
    if job_id is None:
        recorded = _parse_utc_timestamp(str(record["recorded_at"]), label="Node-job recorded_at")
        if (datetime.now(UTC) - recorded).total_seconds() < _NODE_INTENT_GRACE_SECONDS:
            return False
        _fail_node_job_submission(manifest, record, "no queued job and no worker record carry this submission token", storage_root=storage_root)
        return True
    if _JOB_ID_PATTERN.fullmatch(job_id) is None or job_id in manifest["slurm_job_ids"]:
        message = f"Node-job recovery for token {token} found an unusable job id: {job_id!r}."
        raise RuntimeError(message)
    _record_submitted_node_job(manifest, record, job_id, storage_root=storage_root)
    return True


def _submit_node_job(
    manifest: dict[str, Any],
    campaign: config_service.CampaignConfig,
    *,
    seat: int,
    storage_root: Path | str | None,
) -> dict[str, Any]:
    """Create the node directory, persist the node-job intent, submit the node job on one seat, and record its job id."""
    binding = _execution_binding(manifest)
    config = binding["submission_config"]
    site = campaign.execution_values["site"]
    cores_per_node = int(site["cores_per_node"])
    exclusions = cluster_service.standard_node_exclusions(str(config["partition"]), cores_per_node)
    token = secrets.token_hex(8)
    record: dict[str, Any] = {
        "token": token,
        "seat": seat,
        "job_id": None,
        "status": "submitting",
        "draining": False,
        "next_ticket_seq": 1,
        "recorded_at": _utc_now(),
        "terminal_observed_at": None,
        "error": None,
    }
    directory = _node_job_directory(manifest, record, storage_root=storage_root)
    for subdirectory in (node_service.TICKETS_DIRECTORY, node_service.RECEIPTS_DIRECTORY, node_service.CONTROL_DIRECTORY):
        (directory / subdirectory).mkdir(parents=True, exist_ok=True)
    command = cluster_service.build_node_job_submission_command(
        seat=seat,
        submission_token=token,
        node_directory=directory,
        storage_root=Path(manifest["remote_storage_root"]),
        cores_per_node=cores_per_node,
        node_job_memory=str(config["node_job_memory"]),
        node_job_wall_time=str(config["node_job_wall_time"]),
        partition=str(config["partition"]),
        exclusions=exclusions,
        comsol_module=str(site["comsol_module"]),
        python_executable=str(site["python_executable"]),
        comsol_executable=str(site["comsol_executable"]),
    )
    manifest["node_jobs"].append(record)
    manifest["node_job_intent"] = token
    _persist_manifest(manifest, storage_root=storage_root)
    try:
        job_id = cluster_service.submit_node_job(
            command,
            git_commit=str(binding["git_commit"]),
            environment={dispatch_identity.CAMPAIGN_RUN_ID_ENVIRONMENT: str(manifest["campaign_run_id"])},
        )
    except subprocess.CalledProcessError as error:
        _fail_node_job_submission(manifest, record, error.stderr.strip() or str(error), storage_root=storage_root)
        raise
    _record_submitted_node_job(manifest, record, job_id, storage_root=storage_root)
    return record


def _free_seat(config: Mapping[str, Any]) -> int | None:
    """Return the lowest node-job slot of the campaign that no queued or running own node job holds, or None."""
    held = {seat for seat, _state, _comment in cluster_service.query_seat_jobs(range(1, int(config["node_jobs"]) + 1)).values()}
    return next((seat for seat in range(1, int(config["node_jobs"]) + 1) if seat not in held), None)


def _case_ticket(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    record: Mapping[str, Any],
) -> node_service.NodeTicket:
    """Return the step ticket that runs one dispatched case; the persisted dispatch record determines it completely."""
    index = int(record["submission_index"])
    config = _execution_binding(manifest, submission_index=index)["submission_config"]
    runtime = campaign.execution_values["runtime"]
    time_limit, required_seconds = cluster_service.case_step_limits(float(runtime["timeout_seconds"]) + config_service.license_wait_seconds(runtime))
    tree = common.paths.get_project_root().resolve()
    case = record["case"]
    cores = int(config["cores_per_case"])
    return node_service.NodeTicket(
        seq=int(record["ticket_seq"]),
        kind=node_service.STEP_KIND,
        cores=cores,
        memory=str(config["memory_per_case"]),
        time_limit=time_limit,
        required_seconds=required_seconds,
        label=str(record["step_name"]),
        argv=(
            str(tree / "scripts" / node_service.LAUNCHER_NAME),
            str(tree),
            "campaign-case",
            str(manifest["campaign_run_id"]),
            str(case["batch_name"]),
            str(case["case_index"]),
            str(cores),
        ),
        env={
            dispatch_identity.CAMPAIGN_RUN_ID_ENVIRONMENT: str(manifest["campaign_run_id"]),
            dispatch_identity.SUBMISSION_INDEX_ENVIRONMENT: str(index),
            dispatch_identity.DISPATCH_KEY_ENVIRONMENT: dispatch_identity.dispatch_key(str(record["job_id"]), index),
            _ATTEMPT_INDEX_ENVIRONMENT: str(record["attempt_index"]),
        },
    )


def _dispatch_case(
    manifest: dict[str, Any],
    campaign: config_service.CampaignConfig,
    task: cluster_service.CampaignTask,
    node_job: dict[str, Any],
    *,
    mode: str,
    attempt_index: int,
    storage_root: Path | str | None,
) -> None:
    """Persist one dispatch record and the cursor past its ticket, then publish the ticket in the node job."""
    index = len(manifest["submissions"]) + 1
    record = {
        "submission_index": index,
        "mode": mode,
        "recorded_at": _utc_now(),
        "case": _task_payload(task),
        "node_job_token": node_job["token"],
        "job_id": node_job["job_id"],
        "ticket_seq": int(node_job["next_ticket_seq"]),
        "step_name": _step_name(campaign, task, submission_index=index),
        "attempt_index": attempt_index,
        "status": "dispatched",
        "error": None,
    }
    manifest["submissions"].append(record)
    node_job["next_ticket_seq"] = record["ticket_seq"] + 1
    _persist_manifest(manifest, storage_root=storage_root)
    node_service.ensure_node_ticket(_node_job_directory(manifest, node_job, storage_root=storage_root), _case_ticket(manifest, campaign, record))


def _drain_node_job(manifest: dict[str, Any], node_job: dict[str, Any], *, storage_root: Path | str | None) -> None:
    """Mark a node job draining, then publish its stop ticket: it takes no more dispatches and ends after its running steps."""
    sequence = int(node_job["next_ticket_seq"])
    node_job.update(draining=True, next_ticket_seq=sequence + 1)
    _persist_manifest(manifest, storage_root=storage_root)
    node_service.ensure_node_ticket(
        _node_job_directory(manifest, node_job, storage_root=storage_root), node_service.NodeTicket(seq=sequence, kind=node_service.STOP_KIND)
    )


def _publish_missing_tickets(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    scheduler: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
) -> None:
    """Publish the last ticket of every open node job when a feeder died between its record and its file.

    Every record is persisted before its ticket and the next one only after it, so no earlier ticket can be missing. A
    last ticket without a dispatch record is the stop ticket. A node job that ended without its ticket leaves the
    dispatch to the not-started proof of a missing step (``_unstarted_reason``).
    """
    for node_job in _open_node_jobs(manifest, scheduler, storage_root=storage_root):
        sequence = int(node_job["next_ticket_seq"]) - 1
        directory = _node_job_directory(manifest, node_job, storage_root=storage_root)
        if sequence < 1 or node_service.ticket_path(directory, sequence).is_file():
            continue
        owner = (node_job["token"], sequence)
        record = next((item for item in manifest["submissions"] if (item["node_job_token"], item["ticket_seq"]) == owner), None)
        stop = node_service.NodeTicket(seq=sequence, kind=node_service.STOP_KIND)
        node_service.ensure_node_ticket(directory, stop if record is None else _case_ticket(manifest, campaign, record))


def _record_dispatch_key(record: Mapping[str, Any]) -> str:
    """Return the dispatch key ``<allocation>-<submission_index>`` of one dispatch record."""
    return dispatch_identity.dispatch_key(str(record["job_id"]), int(record["submission_index"]))


def _age_seconds(timestamp: object, *, now: datetime, label: str) -> float:
    """Return the seconds between one persisted timestamp and ``now``."""
    return (now - _parse_utc_timestamp(str(timestamp), label=label)).total_seconds()


def _format_queue_age(seconds: float) -> str:
    """Return one ``H:MM:SS`` waiting time in the layout of the squeue elapsed field."""
    whole = max(int(seconds), 0)
    return f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d}"


def _dispatch_left_execution_evidence(manifest: Mapping[str, Any], record: Mapping[str, Any], *, storage_root: Path | str | None) -> bool:
    """Return whether the case process of a dispatch demonstrably ran: its progress or interruption receipt exists."""
    execution = campaign_evidence.campaign_execution_directory(str(manifest["campaign_run_id"]), storage_root=storage_root)
    key = _record_dispatch_key(record)
    return (common.paths.resolve_generation_slurm_directory(execution) / f"{key}.json").exists() or (
        common.paths.resolve_generation_interruptions_directory(execution) / f"{key}.json"
    ).exists()


def _unstarted_reason(
    node_job: Mapping[str, Any],
    liveness: str,
    record: Mapping[str, Any],
    directory: Path,
    *,
    now: datetime,
) -> str | None:
    """Return why a dispatch without step accounting provably never started, or None while that is not proven.

    Proof is a node job that ended at least the grace period ago, or a finished receipt of the step older than the
    grace period: step accounting lags the receipt by seconds, not minutes.
    """
    observed = node_job["terminal_observed_at"]
    if (
        liveness == "terminal"
        and observed is not None
        and _age_seconds(observed, now=now, label="Node-job terminal_observed_at") >= _NOT_STARTED_GRACE_SECONDS
    ):
        return "the node job ended before the step started"
    finished = node_service.read_node_receipt(directory, int(record["ticket_seq"]), "finished")
    if finished is not None and _age_seconds(finished["ended_at"], now=now, label="Step receipt ended_at") >= _NOT_STARTED_GRACE_SECONDS:
        return "the step never started: its finished receipt has no step accounting"
    return None


def _dispatch_license_wait(
    manifest: Mapping[str, Any], batch: config_service.GenerationConfig, record: Mapping[str, Any], *, storage_root: Path | str | None
) -> dict[str, Any] | None:
    """Return how the licence wait of one dispatch of ``batch`` ended, or None while it is open."""
    return license_service.load_license_wait(
        str(manifest["campaign_run_id"]),
        batch.batch_storage_name,
        str(record["case"]["case_id"]),
        _record_dispatch_key(record),
        storage_root=storage_root,
    )


def _dispatch_step(record: Mapping[str, Any], evidence: Mapping[str, Any]) -> Mapping[str, str] | None:
    """Return the step accounting of one dispatch, or None without a step row."""
    return evidence["steps"].get((str(record["job_id"]), str(record["step_name"])))


def _dispatch_scheduler_rows(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    evidence: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
    now: datetime,
) -> tuple[dict[str, list[str]], dict[str, list[str]], list[tuple[dict[str, Any], str]]]:
    """Map every dispatched record to a synthetic scheduler row in the layout of today's allocation rows.

    A terminal step row becomes an accounted row with its own state, exit code, times, and node, or its dispatch is not
    started when its licence wait found no seat; a running step row becomes an active RUNNING row. Without a step row the
    dispatch is not started when that is proven, else waiting (PENDING) in an allocation that is alive, else unknown (no row).
    """
    node_jobs = {str(job["token"]): job for job in manifest["node_jobs"]}
    liveness: dict[str, str] = {}
    active: dict[str, list[str]] = {}
    accounted: dict[str, list[str]] = {}
    not_started: list[tuple[dict[str, Any], str]] = []
    for record in manifest["submissions"]:
        if record["status"] != "dispatched":
            continue
        key = _record_dispatch_key(record)
        step = _dispatch_step(record, evidence)
        if step is not None:
            if step["state"] in _TERMINAL_ACCOUNTING_STATES:
                wait = _dispatch_license_wait(manifest, campaign.batch(record["case"]["batch_name"]), record, storage_root=storage_root)
                if wait is not None and not wait["solver_started"]:
                    not_started.append((record, f"no licence seat within {wait['waited_seconds']:.0f} s ({wait['checkout_attempts']} checkouts)"))
                    continue
                accounted[key] = [
                    key,
                    step["state"],
                    step["exit_code"],
                    step["submit"],
                    step["start"],
                    step["end"],
                    step["elapsed"],
                    step["node"],
                    step["cpus"],
                    step["partition"],
                ]
            else:
                active[key] = [key, "RUNNING", "None", step["node"], step["submit"], step["start"], step["elapsed"]]
            continue
        token = str(record["node_job_token"])
        node_job = node_jobs[token]
        directory = _node_job_directory(manifest, node_job, storage_root=storage_root)
        state = liveness.setdefault(token, _node_job_liveness(node_job, evidence, directory))
        reason = _unstarted_reason(node_job, state, record, directory, now=now)
        if reason is not None and _dispatch_left_execution_evidence(manifest, record, storage_root=storage_root):
            # The case ran but its step accounting is missing (lag or retention): never call it not started; once the
            # proof window has passed it is an interrupted execution that consumed its attempt.
            accounted[key] = [key, "NODE_FAIL", "", str(record["recorded_at"]), "", "", "", "", "", ""]
        elif reason is not None:
            not_started.append((record, reason))
        elif state == "alive":
            waiting = _format_queue_age(_age_seconds(record["recorded_at"], now=now, label="Dispatch recorded_at"))
            active[key] = [key, _ACTIVE_PENDING_STATE, "NodeJob", "", str(record["recorded_at"]), "N/A", waiting]
    return active, accounted, not_started


def _dispatch_evidence(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    evidence: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
) -> dict[str, Any]:
    """Return the scheduler evidence extended with the per-dispatch rows and the dispatches proven never started."""
    active, accounted, not_started = _dispatch_scheduler_rows(manifest, campaign, evidence, storage_root=storage_root, now=datetime.now(UTC))
    return {**evidence, "active": active, "accounted": accounted, "not_started": not_started}


def _persist_not_started_dispatches(
    manifest: dict[str, Any],
    campaign: config_service.CampaignConfig,
    evidence: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
) -> dict[str, Any]:
    """Persist the dispatches proven never started so their cases restart without an attempt; return the refreshed evidence."""
    if not evidence["not_started"]:
        return dict(evidence)
    for record, reason in evidence["not_started"]:
        record["status"] = "not_started"
        record["error"] = reason
    _persist_manifest(manifest, storage_root=storage_root)
    return _dispatch_evidence(manifest, campaign, evidence, storage_root=storage_root)


def _manifest_with_not_started(manifest: Mapping[str, Any], evidence: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a read-only view of the manifest in which the dispatches proven never started already carry that status."""
    if not evidence["not_started"]:
        return manifest
    reasons = {int(record["submission_index"]): reason for record, reason in evidence["not_started"]}
    submissions = [
        {**record, "status": "not_started", "error": reasons[int(record["submission_index"])]}
        if int(record["submission_index"]) in reasons
        else record
        for record in manifest["submissions"]
    ]
    return {**manifest, "submissions": submissions}


def _unresolved_dispatch_counts(
    manifest: Mapping[str, Any],
    open_jobs: Sequence[Mapping[str, Any]],
    evidence: Mapping[str, Any],
) -> dict[str, int]:
    """Count per open node job the dispatches without a terminal step state; a dispatch the scheduler does not answer for counts."""
    counts = {str(job["token"]): 0 for job in open_jobs}
    for record in manifest["submissions"]:
        token = str(record["node_job_token"])
        if token in counts and record["status"] == "dispatched" and _record_dispatch_key(record) not in evidence["accounted"]:
            counts[token] += 1
    return counts


def _dispatch_target(
    scheduler: Mapping[str, Any],
    open_jobs: Sequence[dict[str, Any]],
    counts: Mapping[str, int],
    *,
    capacity: int,
    submitted_now: Collection[str],
) -> dict[str, Any] | None:
    """Return the queued or running, not draining node job with the most free ticket capacity, if any has some.

    A node job submitted during this feed cycle is not in the cycle's queue read yet and counts as queued.
    """
    best: dict[str, Any] | None = None
    best_free = 0
    for job in open_jobs:
        row = scheduler["allocations"]["active"].get(str(job["job_id"]))
        alive = (row is not None and _scheduler_state(row[1]) in _ALIVE_NODE_JOB_STATES) or str(job["token"]) in submitted_now
        if job["draining"] or not alive:
            continue
        free = capacity - counts[str(job["token"])]
        if free > best_free:
            best, best_free = job, free
    return best


def _drain_idle_node_jobs(
    manifest: dict[str, Any],
    open_jobs: Sequence[dict[str, Any]],
    counts: Mapping[str, int],
    *,
    settled: bool,
    storage_root: Path | str | None,
) -> None:
    """Drain open node jobs that have nothing left to run: every one when the campaign is settled, else the idle ones."""
    for job in open_jobs:
        if not job["draining"] and (settled or counts[str(job["token"])] == 0):
            _drain_node_job(manifest, job, storage_root=storage_root)


def _settle_campaign(
    manifest: dict[str, Any],
    state: str,
    scheduler: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
) -> dict[str, Any]:
    """Drain every open node job of a settled campaign and persist its final state."""
    open_jobs = _open_node_jobs(manifest, scheduler, storage_root=storage_root)
    _drain_idle_node_jobs(manifest, open_jobs, {str(job["token"]): 0 for job in open_jobs}, settled=True, storage_root=storage_root)
    return _set_campaign_state(manifest, state, storage_root=storage_root)


def _submission_index(
    manifest: Mapping[str, Any],
) -> dict[tuple[str, int], tuple[Mapping[str, Any], ...]]:
    """Index persisted submissions once for one campaign operation."""
    records: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for record in manifest["submissions"]:
        case = record["case"]
        key = str(case["batch_id"]), int(case["case_index"])
        records.setdefault(key, []).append(record)
    return {key: tuple(values) for key, values in records.items()}


def _task_submissions(
    manifest: Mapping[str, Any],
    task: cluster_service.CampaignTask,
    *,
    submission_index: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]] | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """Return submission records for one exact case in attempt order."""
    expected = _task_payload(task)
    candidates = manifest["submissions"] if submission_index is None else submission_index.get((task.batch_id, task.case_index), ())
    return tuple(record for record in candidates if record["case"] == expected)


def _started_dispatches(submissions: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
    """Return the dispatches that may have started; a dispatch proven never started owns no case state."""
    return tuple(record for record in submissions if record["status"] == "dispatched")


def _dispatch_ownership(
    dispatched: Sequence[Mapping[str, Any]],
    scheduler: Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Return the dispatches of one case whose step is active, and the latest one if the scheduler does not answer for it.

    More than one active step is a conflict wherever it is; a missing answer matters only for the dispatch that owns
    the case, because a newer dispatch supersedes every older one.
    """
    active = [record for record in dispatched if _record_dispatch_key(record) in scheduler["active"]]
    latest = dispatched[-1:]
    unknown = [
        record
        for record in latest
        if _record_dispatch_key(record) not in scheduler["active"] and _record_dispatch_key(record) not in scheduler["accounted"]
    ]
    return active, unknown


def _require_unambiguous_active_task_ownership(
    task: cluster_service.CampaignTask,
    active_records: Sequence[Mapping[str, Any]],
) -> None:
    """Reject more than one active Slurm step for one exact case."""
    if len(active_records) <= 1:
        return
    keys = sorted(_record_dispatch_key(record) for record in active_records)
    message = f"Conflicting active Slurm step ownership for {task.batch_id}/{task.case_id}: {keys}"
    raise RuntimeError(message)


def _scheduler_state(value: str) -> str:
    """Normalize one Slurm state token without its optional suffix."""
    return value.split("+", maxsplit=1)[0].split(maxsplit=1)[0]


def _scheduler_field(row: object, index: int) -> str | None:
    """Return one available scheduler field from a parsed row."""
    if not isinstance(row, list) or index >= len(row):
        return None
    value = row[index].strip()
    if not value or value.upper() in {"N/A", "NONE", "NOT_SET", "UNKNOWN", "(NULL)"}:
        return None
    return value


def _task_scheduler_view(
    latest_submission: Mapping[str, Any] | None,
    scheduler: Mapping[str, Any],
) -> dict[str, str | None]:
    """Return named scheduler evidence for one task's latest started dispatch; ``latest_job_id`` is its dispatch key."""
    if latest_submission is None:
        return {
            "latest_job_id": None,
            "latest_job_name": None,
            "scheduler_state": None,
            "node": None,
            "submit_time": None,
            "start_time": None,
            "elapsed": None,
            "end_time": None,
            "queue_age": None,
        }
    job_id = _record_dispatch_key(latest_submission)
    job_name_value = latest_submission.get("step_name")
    job_name = job_name_value if isinstance(job_name_value, str) else None
    active = scheduler["active"].get(job_id)
    accounted = scheduler["accounted"].get(job_id)
    if active is not None:
        raw_scheduler_state = _scheduler_field(active, 1)
        scheduler_state = _scheduler_state(raw_scheduler_state) if raw_scheduler_state is not None else None
        is_pending = scheduler_state == _ACTIVE_PENDING_STATE
        return {
            "latest_job_id": job_id,
            "latest_job_name": job_name,
            "scheduler_state": scheduler_state,
            "node": None if is_pending else _scheduler_field(active, 3),
            "submit_time": _scheduler_field(active, 4),
            "start_time": None if is_pending else _scheduler_field(active, 5),
            "elapsed": None if is_pending else _scheduler_field(active, 6),
            "end_time": None,
            "queue_age": _scheduler_field(active, 6) if is_pending else None,
        }
    return {
        "latest_job_id": job_id,
        "latest_job_name": job_name,
        "scheduler_state": (_scheduler_state(accounted_state) if (accounted_state := _scheduler_field(accounted, 1)) is not None else None),
        "node": _scheduler_field(accounted, 7),
        "submit_time": _scheduler_field(accounted, 3),
        "start_time": _scheduler_field(accounted, 4),
        "elapsed": _scheduler_field(accounted, 6),
        "end_time": _scheduler_field(accounted, 5),
        "queue_age": None,
    }


def _task_runtime_progress_view(
    manifest: Mapping[str, Any],
    *,
    latest_submission: Mapping[str, Any] | None,
    storage_root: Path | str | None,
) -> dict[str, Any]:
    """Return best-effort progress for one task's latest started dispatch."""
    if latest_submission is None:
        return {
            "availability": "unavailable",
            "reason": "no_job",
            "age_seconds": None,
            "stale": None,
        }
    return progress_service.load_runtime_progress(
        str(manifest["campaign_run_id"]),
        dispatch_identity.dispatch_key(str(latest_submission["job_id"]), int(latest_submission["submission_index"])),
        storage_root=storage_root,
    )


def _admitted_case_attempt(
    manifest: Mapping[str, Any],
    batch: config_service.GenerationConfig,
    task: cluster_service.CampaignTask,
    *,
    input_reference: admission_service.InputCaseReference,
    storage_root: Path | str | None,
) -> AdmittedCaseAttempt | None:
    """Return the newest attempt after exact campaign and case identity checks; it is current only for the latest started dispatch."""
    storage = workspace_service.resolve_storage_root(storage_root, create=False)
    current_run_id = str(manifest["campaign_run_id"])
    attempt = attempt_service.latest_case_attempt(
        batch,
        task.case_index,
        storage_root=storage,
    )
    if attempt is None:
        return None
    persisted_input_generation_id = str(attempt.payload["input_generation_id"])
    if persisted_input_generation_id != input_reference.source_id:
        input_reference = input_service.admit_persisted_input_case(
            batch,
            task.case_index,
            persisted_input_generation_id,
            storage_root=storage,
            validation_depth="evidence",
        )
    canonical_raw_case = input_reference.case_directory.resolve().relative_to(storage).as_posix()
    expected = {
        "campaign_purpose": batch.scientific_values["campaign_purpose"],
        "batch_storage_name": batch.batch_storage_name,
        "batch_id": batch.batch_id,
        "batch_identity": batch.batch_identity,
        "input_generation_id": input_reference.source_id,
        "case_id": task.case_id,
        "case_index": task.case_index,
        "case_input_id": input_reference.case_input_id,
        "simulation_case_id": input_reference.simulation_case_id,
        "canonical_raw_case": canonical_raw_case,
        "scientific_config_digest": batch.scientific_config_digest,
        "export_contract_sha256": common.serialization.canonical_json_sha256(batch.scientific_values["output_contract"]),
    }
    attempt_run_id = common.paths.validate_logical_name(
        attempt.payload.get("campaign_run_id"),
        label="attempt campaign_run_id",
    )
    started = _started_dispatches(_task_submissions(manifest, task))
    owned = [
        record
        for record in started
        if record["job_id"] == attempt.payload.get("job_id") and record["submission_index"] == attempt.payload.get("submission_index")
    ]
    current_run_identity_valid = (
        attempt_run_id == current_run_id
        and len(owned) == 1
        and attempt.payload.get("solver_git_commit") == _execution_binding(manifest, submission_index=int(owned[0]["submission_index"]))["git_commit"]
    )
    if (
        not current_run_identity_valid
        or any(attempt.payload.get(key) != value for key, value in expected.items())
        or attempt.payload.get("template")
        != {
            "relative_path": batch.template_relative_path,
            "sha256": batch.template_sha256,
        }
    ):
        message = f"Attempt evidence disagrees with its persisted campaign case: {attempt.receipt_path}"
        raise RuntimeError(message)
    return AdmittedCaseAttempt(attempt=attempt, current=len(owned) == 1 and owned[0] is started[-1])


def _optional_presentation_float(value: object) -> float | None:
    """Return one display-only numeric value without raising on huge integers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def _optional_utc_timestamp(value: object) -> str | None:
    """Return one display-only timestamp in UTC, or ``None`` when it is missing, malformed or without an offset."""
    try:
        timestamp = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return None if timestamp.utcoffset() is None else timestamp.astimezone(UTC).isoformat()


def _successful_status_summary(
    batch: config_service.GenerationConfig,
    task: cluster_service.CampaignTask,
    *,
    storage_root: Path | str | None,
) -> dict[str, Any]:
    """Return the compact display fields of one successful case; a missing or malformed display value is ``None``."""
    processed = batch_runtime.processed_case_directory(batch, task.case_index, storage_root=storage_root)
    evidence = common.paths.resolve_generation_result_evidence_directory(processed)
    status_path = evidence / "status.json"
    status = campaign_evidence.load_json_object(status_path, label=f"processed status of successful case {task.case_id}")
    try:
        completed_at = json.loads((evidence / "processing_provenance.json").read_text(encoding="utf-8"))["recorded_at"]
    except (OSError, ValueError, KeyError, TypeError):
        completed_at = None
    count = status.get("quality_flag_count")
    units = status.get("units")
    unit_values = units if isinstance(units, dict) else {}
    simulated_end_value = _optional_presentation_float(status.get("t_stop_exact"))
    simulated_end_unit = unit_values.get("t_stop_exact")
    target_entry = batch.scientific_values["material"]["parameter_registry"].get("X_target_wb") if batch.profile.id == "transient_drying" else None
    target_moisture_wb = _optional_presentation_float(target_entry.get("nominal")) if isinstance(target_entry, dict) else None
    simulated_end_available = simulated_end_value is not None and isinstance(simulated_end_unit, str) and bool(simulated_end_unit)
    final_bulk_moisture_wb = None
    if batch.profile.id == "transient_drying":
        canonical_case_path = processed / common.paths.GENERATION_RESULT_HDF5_FILENAME
        try:
            final_bulk_moisture_wb = storage_service.read_transient_final_bulk_moisture(
                canonical_case_path,
            )
        except (FileNotFoundError, OSError, TypeError, ValueError) as error:
            # The bulk moisture comes from the scientific payload, not from a presentation sidecar: an unreadable
            # payload fails closed like a missing one, so admission and the cases view agree on every success.
            message = f"Successful transient case lacks readable canonical final bulk-moisture evidence: {canonical_case_path}"
            raise RuntimeError(message) from error
    # The admission of the case has already checked its QA record.
    case_qa = {**(status.get("case_qa") or {}).get("values", {}), "runtime_s": _optional_presentation_float(status.get("runtime_s"))}
    return {
        "completed_at": _optional_utc_timestamp(completed_at),
        "quality_flag_count": count if type(count) is int and count >= 0 else None,
        "simulated_end_time": (simulated_end_value if simulated_end_available else None),
        "simulated_end_time_unit": (simulated_end_unit if simulated_end_available else None),
        "final_bulk_moisture_wb": final_bulk_moisture_wb,
        "target_moisture_wb": target_moisture_wb,
        "case_qa": case_qa,
    }


def _scheduler_terminal_case_state(scheduler_state: str) -> tuple[str, str]:
    """Map one terminal scheduler outcome to a resumable case classification."""
    if scheduler_state == "CANCELLED":
        return "cancelled", "scheduler_cancelled"
    if scheduler_state in {"DEADLINE", "TIMEOUT"}:
        return "timed_out", f"scheduler_{scheduler_state.lower()}"
    if scheduler_state in {"BOOT_FAIL", "NODE_FAIL", "PREEMPTED"}:
        return "interrupted", f"scheduler_{scheduler_state.lower()}"
    return (
        "failed",
        (f"scheduler_{scheduler_state.lower()}" if scheduler_state in _TERMINAL_FAILURE_STATES else "completed_without_valid_case_evidence"),
    )


def _task_state(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    task: cluster_service.CampaignTask,
    scheduler: Mapping[str, Any],
    *,
    batch: config_service.GenerationConfig,
    input_reference: admission_service.InputCaseReference | None,
    storage_root: Path | str | None,
    submission_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reconcile one case from processed, attempt, and exact scheduler evidence; without a reference its inputs were refused."""
    submissions = tuple(submission_records) if submission_records is not None else _task_submissions(manifest, task)
    dispatched = _started_dispatches(submissions)
    latest_submission = dispatched[-1] if dispatched else None
    active_records, unknown_records = _dispatch_ownership(dispatched, scheduler)
    _require_unambiguous_active_task_ownership(task, active_records)
    attempt: attempt_service.AttemptEvidence | None = None
    admitted_attempt: AdmittedCaseAttempt | None = None
    pipeline = {
        "solver_state": "not_started",
        "exports_state": "not_started",
        "conversion_state": "not_started",
        "diagnostics_state": "not_started",
        "publication_state": "not_started",
    }
    failure_stage: str | None = None
    attempt_index: int | None = None
    display_values: dict[str, Any] = {
        "completed_at": None,
        "quality_flag_count": 0,
        "simulated_end_time": None,
        "simulated_end_time_unit": None,
        "final_bulk_moisture_wb": None,
        "target_moisture_wb": None,
        "case_qa": None,
    }
    canonical_raw_case: str | None = None
    license_wait = None if latest_submission is None else _dispatch_license_wait(manifest, batch, latest_submission, storage_root=storage_root)

    if input_reference is None:
        state, reason, failure_stage = "failed", input_service.REFUSED_TWIN_REASON, "inputs"
    elif batch_runtime.completed_case_is_valid(
        batch,
        task.case_index,
        storage_root=storage_root,
        input_reference=input_reference,
    ):
        state = "successful"
        reason = "validated_case_evidence"
        pipeline = {
            "solver_state": "succeeded",
            "exports_state": "succeeded",
            "conversion_state": "succeeded",
            "diagnostics_state": "complete",
            "publication_state": "succeeded",
        }
        display_values = _successful_status_summary(batch, task, storage_root=storage_root)
    else:
        latest_accounted = next(
            (
                scheduler["accounted"][_record_dispatch_key(record)]
                for record in reversed(dispatched)
                if _record_dispatch_key(record) in scheduler["accounted"]
            ),
            None,
        )
        if active_records:
            active_state = _scheduler_state(scheduler["active"][_record_dispatch_key(active_records[-1])][1])
            state = "pending" if active_state == _ACTIVE_PENDING_STATE else "active"
            reason = active_state
        elif unknown_records:
            state = "scheduler_unknown"
            reason = _record_dispatch_key(unknown_records[-1])
        else:
            admitted_attempt = _admitted_case_attempt(
                manifest,
                batch,
                task,
                input_reference=input_reference,
                storage_root=storage_root,
            )
            # An attempt of an older dispatch never overrides the terminal step state of the case's latest started dispatch.
            attempt = admitted_attempt.attempt if admitted_attempt is not None and admitted_attempt.current else None
            if attempt is not None:
                state = str(attempt.payload["case_state"])
                reason = str(attempt.payload["reason"])
                failure_stage = str(attempt.payload["failure_stage"])
                pipeline = {
                    key: str(attempt.payload[key])
                    for key in (
                        "solver_state",
                        "exports_state",
                        "conversion_state",
                        "diagnostics_state",
                        "publication_state",
                    )
                }
                attempt_index = int(attempt.payload["attempt_index"])
                flags = attempt.payload.get("quality_flags")
                display_values["quality_flag_count"] = len(flags) if isinstance(flags, list) else 0
                raw_reference = attempt.payload.get("canonical_raw_case")
                canonical_raw_case = raw_reference if isinstance(raw_reference, str) else None
            elif admitted_attempt is None and batch_runtime.case_failure_is_recorded(
                batch,
                task.case_index,
                storage_root=storage_root,
                execution_run_id=str(manifest["campaign_run_id"]),
                git_commit=str(_execution_binding(manifest, submission_index=int(latest_submission["submission_index"]))["git_commit"])
                if latest_submission is not None
                else str(manifest["git_commit"]),
            ):
                state = "failed"
                reason = "case_failure_evidence"
                failure_stage = "solver"
                pipeline["solver_state"] = "failed"
            elif latest_accounted is not None:
                state, reason = _scheduler_terminal_case_state(_scheduler_state(latest_accounted[1]))
                if state != "interrupted":
                    failure_stage = "solver"
                    pipeline["solver_state"] = state
            else:
                state = "never_started"
                reason = str(submissions[-1]["error"]) if submissions else "not_submitted"

    scheduler_view = _task_scheduler_view(latest_submission, scheduler)
    runtime_progress = _task_runtime_progress_view(manifest, latest_submission=latest_submission, storage_root=storage_root)
    failed = state in {"failed", "timed_out", "exports_failed", "conversion_failed", "publication_failed"}
    return {
        **_task_payload(task),
        "material": batch.material_family,
        "requested_cores": int(campaign.execution_values["cluster"]["cores_per_case"]),
        "state": state,
        "reason": reason,
        "submission_count": len(submissions),
        "attempt_index": attempt_index,
        "attempt_campaign_run_id": None if attempt is None else str(attempt.payload["campaign_run_id"]),
        "failure_stage": failure_stage,
        **pipeline,
        "failed_at": _optional_utc_timestamp(attempt.payload.get("recorded_at")) if failed and attempt is not None else None,
        **display_values,
        "canonical_raw_case": canonical_raw_case,
        **scheduler_view,
        "runtime_progress": runtime_progress,
        "license_wait": license_wait,
        "evidence_path": None if attempt is None else str(attempt.receipt_path),
        "automatic_continuation_allowed": state in {"never_started", "cancelled", "interrupted"},
    }


def _campaign_input_references(
    campaign: config_service.CampaignConfig,
    *,
    git_commit: str,
    storage_root: Path | str | None,
    input_sources: Mapping[str, Mapping[str, Any]],
    admitted: Mapping[str, Mapping[int, admission_service.InputCaseReference]] | None = None,
) -> dict[str, dict[int, admission_service.InputCaseReference]]:
    """Admit each immutable input batch once for one campaign operation, reusing the references already ``admitted``."""
    expected_batches = {batch.batch_name for batch in campaign.batches if not isinstance(batch.scientific_values.get("replacement_design"), dict)}
    if set(input_sources) != expected_batches:
        message = "Campaign input-source batch membership disagrees with the active campaign."
        raise RuntimeError(message)
    references: dict[str, dict[int, admission_service.InputCaseReference]] = {}
    for batch in campaign.batches:
        if admitted is not None and batch.batch_name in admitted:
            references[batch.batch_name] = dict(admitted[batch.batch_name])
            continue
        if batch.batch_name not in input_sources:
            references[batch.batch_name] = input_service.admit_configured_input_references(
                batch,
                storage_root=storage_root,
                validation_depth="evidence",
                git_commit=git_commit,
            )
            continue
        selected_source = input_sources[batch.batch_name]
        case_indices = selected_source.get("case_indices")
        if not isinstance(case_indices, list) or tuple(case_indices) != batch.case_indices:
            message = f"Campaign input-source case membership disagrees for batch {batch.batch_name!r}."
            raise RuntimeError(message)
        references[batch.batch_name] = input_service.admit_configured_input_references(
            batch,
            storage_root=storage_root,
            validation_depth="evidence",
            git_commit=git_commit,
            input_generation_id=str(selected_source["input_generation_id"]),
            input_source_git_commit=str(selected_source["source_git_commit"]),
        )
    return references


def _persisted_input_sources(
    manifest: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return the input source of every original batch by batch name."""
    return {
        batch["batch_name"]: {
            "input_generation_id": batch["input_generation_id"],
            "source_git_commit": batch["input_source_git_commit"],
            "case_indices": batch["input_case_indices"],
        }
        for batch in manifest["batches"]
    }


def _reconciled(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    scheduler: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
    input_references: Mapping[str, Mapping[int, admission_service.InputCaseReference]] | None = None,
    progress: Callable[[Mapping[str, Any]], None] | None = None,
    tasks: Sequence[cluster_service.CampaignTask] | None = None,
    submission_index: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Return the reconciled view of every case and the pending and running step counts."""
    progress_started_at = monotonic() if progress is not None else None
    last_progress_at: float | None = None
    task_views: list[dict[str, Any]] = []
    batches = {batch.batch_name: batch for batch in campaign.batches}
    campaign_tasks = tuple(tasks) if tasks is not None else cluster_service.campaign_tasks(campaign)
    submissions_by_task = _submission_index(manifest) if submission_index is None else submission_index
    for task in campaign_tasks:
        dispatched = _started_dispatches(submissions_by_task.get((task.batch_id, task.case_index), ()))
        _require_unambiguous_active_task_ownership(task, _dispatch_ownership(dispatched, scheduler)[0])
    references = _campaign_input_references(
        campaign,
        git_commit=str(manifest["git_commit"]),
        storage_root=storage_root,
        input_sources=_persisted_input_sources(manifest),
        admitted=input_references,
    )
    states = [_scheduler_state(fields[1]) for fields in scheduler["active"].values()]
    pending_jobs = sum(state == _ACTIVE_PENDING_STATE for state in states)
    running_jobs = len(states) - pending_jobs
    terminal_jobs = len(scheduler["accounted"])

    def report_progress() -> None:
        nonlocal last_progress_at
        if progress is None or progress_started_at is None:
            return
        now = monotonic()
        if now - progress_started_at < _RECONCILIATION_PROGRESS_DELAY_SECONDS:
            return
        if last_progress_at is not None and now - last_progress_at < _RECONCILIATION_PROGRESS_HEARTBEAT_SECONDS:
            return
        last_progress_at = now
        progress(
            {
                "operation": "reconciling campaign metadata and scheduler state",
                "cases_completed": len(task_views),
                "cases_total": len(campaign_tasks),
                "jobs_running": running_jobs,
                "jobs_pending": pending_jobs,
                "jobs_terminal": terminal_jobs,
                "heartbeat": "active",
                "eta": "unavailable",
            }
        )

    for task in campaign_tasks:
        task_views.append(
            _task_state(
                manifest,
                campaign,
                task,
                scheduler,
                batch=batches[task.batch_name],
                input_reference=references[task.batch_name].get(task.case_index),
                storage_root=storage_root,
                submission_records=submissions_by_task.get((task.batch_id, task.case_index), ()),
            )
        )
        report_progress()
    return task_views, pending_jobs, running_jobs


def _unexpected_operational_failure_views(
    campaign: config_service.CampaignConfig,
    candidate_records: Sequence[Mapping[str, Any]],
    task_views: Sequence[Mapping[str, Any]],
    scheduler: Mapping[str, Any],
) -> tuple[Mapping[str, Any], ...]:
    """Find latest dispatches with an unresolved worker-side operational error."""
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- canonical execution-batch owner

    views = {(str(view["batch_id"]), str(view["case_id"])): view for view in task_views}
    failures: list[Mapping[str, Any]] = []
    for row in candidate_records:
        attempts = row["attempts"]
        if row["decision"] is not None or not attempts:
            continue
        attempt = attempts[-1]
        if attempt["class"] not in {"controller", "publication"} or attempt["retryable"] is not True:
            continue
        reservation = row["reservation"]
        view = views.get((lifecycle_service.execution_batch(campaign, reservation).batch_id, str(reservation["case_id"])))
        if view is None:
            msg = "Operational attempt has no campaign task view."
            raise RuntimeError(msg)
        evidence = attempt["evidence"]
        key = evidence.get("dispatch_key") if isinstance(evidence, Mapping) else None
        if not isinstance(key, str) or dispatch_identity.DISPATCH_KEY_PATTERN.fullmatch(key) is None:
            msg = "Operational attempt lacks its exact Slurm dispatch identity."
            raise RuntimeError(msg)
        if view["latest_job_id"] != key or view["state"] == "successful":
            continue
        if key in scheduler["active"] or key in scheduler["accounted"]:
            failures.append(view)
    return tuple(failures)


def _prepare_replacement_inputs(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    *,
    storage_root: Path | str | None,
) -> None:
    """Admit every reserved replacement, generate the inputs a stopped feed left out, and plan the replacements due now.

    A batch gets one replacement per failed slot once all originals of its material are decided, and a parameter-OOD batch
    also every replacement of the test design, whose cases its twins pair with, unless its material's minimum success rate
    stops it. A decision recorded meanwhile that closes the deficit or stops the material ends planning for that batch only.
    """
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- canonical feeder boundary
    from src.generation.cases import generation_cases_selection as selection_service  # noqa: PLC0415 -- replacement deficit owner

    if campaign.point_list is not None:
        return  # A finite point list has no replacement to prepare.
    stopped = frozenset(
        str(item["batch_id"])
        for item in lifecycle_service.replacement_policy(campaign.profile.id, campaign.source_name, storage_root=storage_root)
        if item["stopped"]
    )
    for replacement in (batch for batch in campaign.batches if isinstance(batch.scientific_values.get("replacement_design"), dict)):
        try:
            input_service.admit_configured_input_references(
                replacement,
                storage_root=storage_root,
                validation_depth="evidence",
                git_commit=str(manifest["git_commit"]),
            )
        except FileNotFoundError:
            input_service.generate_input_cases(replacement, len(replacement.case_indices), storage_root=storage_root)
    originals = tuple(batch for batch in campaign.batches if not isinstance(batch.scientific_values.get("replacement_design"), dict))
    for original in (batch for batch in originals if batch.batch_id not in stopped):
        while True:
            material_records = [
                row
                for row in lifecycle_service.candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage_root)
                if row["reservation"]["material_family"] == original.material_family
            ]
            primaries = [row for row in material_records if row["reservation"]["origin"] == "primary"]
            bases = [
                row for row in material_records if original.sampling_regime == "parameter_ood" and row["reservation"]["sampling_regime"] == "test"
            ]
            awaited = [*primaries, *bases]
            if len(primaries) != campaign.selected_targets[original.material_family] or any(row["decision"] is None for row in awaited):
                break
            records = [row for row in material_records if row["reservation"]["batch_id"] == original.batch_id]
            if selection_service.replacement_deficit(records, target=len(original.case_indices)) < 1:
                break
            try:
                replacement = lifecycle_service.materialize_replacement_batch(campaign, original.batch_id, storage_root=storage_root)
            except lifecycle_service.NoReplacementError:
                break
            input_service.generate_input_cases(replacement, len(replacement.case_indices), storage_root=storage_root)


def _original_batch_ids(campaign: config_service.CampaignConfig) -> dict[str, str]:
    """Map every execution batch to its original batch: a replacement to its parent, an original to itself."""
    designs = {batch.batch_id: batch.scientific_values.get("replacement_design") for batch in campaign.batches}
    return {batch_id: str(design["parent_batch_id"]) if isinstance(design, dict) else batch_id for batch_id, design in designs.items()}


def _admission_cap(submission_config: Mapping[str, Any], campaign: config_service.CampaignConfig, policy: Sequence[Mapping[str, Any]]) -> int:
    """Return the effective admission cap of one recorded submission config: a recorded integer stays, ``null`` is derived.

    A derived cap is the Dataset plan default, each original batch's count plus the failures it tolerates at its current
    rate, so a lowered rate raises it.

    Raises
    ------
    RuntimeError
        If the cap is ``null`` but the campaign has no authored plan rate.

    """
    from src.generation.cases import generation_cases_selection as selection_service  # noqa: PLC0415 -- admission default owner

    if submission_config["max_admission_cases"] is not None:
        return int(submission_config["max_admission_cases"])
    if config_service.authored_minimum_success_rate(campaign.authored_value) is None:
        msg = "A derived admission cap (max_admission_cases null) requires a plan with a minimum success rate."
        raise RuntimeError(msg)
    counts = {batch.batch_id: len(batch.case_indices) for batch in campaign.batches}
    return selection_service.default_admission_cap((counts[item["batch_id"]], item["minimum_success_rate"]) for item in policy)


def _candidate_key(campaign: config_service.CampaignConfig, reservation: Mapping[str, Any]) -> tuple[str, int]:
    """Return the execution batch and case index under which one reserved candidate is admitted."""
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- canonical execution-batch owner

    return lifecycle_service.execution_batch(campaign, reservation).batch_id, int(str(reservation["case_id"]).removeprefix("case_"))


def _point_list_decided(campaign: config_service.CampaignConfig, candidate_records: Sequence[Mapping[str, Any]]) -> bool:
    """Return whether the campaign is a point list and every one of its frozen points holds a recorded decision."""
    if campaign.point_list is None:
        return False
    decided = {
        (row["reservation"]["material_family"], int(str(row["reservation"]["case_id"]).removeprefix("case_")))
        for row in candidate_records
        if row["decision"] is not None
    }
    return all((row["material_family"], row["case_index"]) in decided for row in campaign.point_list["assignment"])


def _lacks_successes(candidate_records: Sequence[Mapping[str, Any]], batch: config_service.GenerationConfig) -> bool:
    """Return whether one original batch still misses a success that a candidate can add."""
    from src.generation.cases import generation_cases_selection as selection_service  # noqa: PLC0415 -- owner of what counts for a target

    records = [row for row in candidate_records if row["reservation"]["batch_id"] == batch.batch_id]
    return selection_service.missing_successes(records, target=len(batch.case_indices)) > 0


def _held_by_admission_cap(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    candidate_records: Sequence[Mapping[str, Any]],
    stopped: Collection[str],
    cap: int,
) -> bool:
    """Return whether ``cap`` fresh admissions hold back an undecided candidate of a batch that its success rate does not stop."""
    admitted = _fresh_admission_case_keys(manifest)
    return len(admitted) >= cap and any(
        row["decision"] is None and row["reservation"]["batch_id"] not in stopped and _candidate_key(campaign, row["reservation"]) not in admitted
        for row in candidate_records
    )


def _campaign_blocked(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    candidate_records: Sequence[Mapping[str, Any]],
    stopped: Collection[str],
    *,
    cap: int,
) -> bool:
    """Return whether a stopped batch or the admission cap keeps the campaign below its counts while no admissible candidate is undecided.

    A stopped batch admits no fresh candidate of its own, and no batch does once ``cap`` fresh candidates are admitted,
    so such never admitted candidates stay undecided without blocking; every admitted candidate, of any batch, must be
    decided first. The cap blocks only after a recorded failure: a failure-free capped subset settles ``staged``. A
    point list, whose cap admits every point, blocks once every point is decided and one of them failed
    (``point_list_point_failed``).
    """
    admitted = _fresh_admission_case_keys(manifest)
    capped = len(admitted) >= cap
    for row in (row for row in candidate_records if row["decision"] is None):
        if (row["reservation"]["batch_id"] not in stopped and not capped) or _candidate_key(campaign, row["reservation"]) in admitted:
            return False
    failed = any(row["decision"] is not None and row["decision"]["outcome"] == "failed" for row in candidate_records)
    if failed and (_point_list_decided(campaign, candidate_records) or _held_by_admission_cap(manifest, campaign, candidate_records, stopped, cap)):
        return True
    return any(_lacks_successes(candidate_records, batch) for batch in campaign.batches if batch.batch_id in stopped)


def _reconcile_success_decisions(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    task_views: Sequence[Mapping[str, Any]],
    candidate_records: tuple[dict[str, Any], ...],
    *,
    storage_root: Path | str | None,
) -> tuple[dict[str, Any], ...]:
    """Record the success decision of every undecided case with a valid publication; return the current records.

    The feeder is the only writer of a success decision, so a case that finished while no feed ran is decided by the next one.
    """
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- canonical execution-batch owner

    published = {(str(view["batch_id"]), str(view["case_id"])): view for view in task_views if view["state"] == "successful"}
    recorded = False
    for row in (row for row in candidate_records if row["decision"] is None):
        reservation = row["reservation"]
        view = published.get((lifecycle_service.execution_batch(campaign, reservation).batch_id, str(reservation["case_id"])))
        if view is None:
            continue
        task = cluster_service.require_campaign_task(campaign, batch_name=str(view["batch_name"]), case_index=int(view["case_index"]))
        dispatched = _started_dispatches(_task_submissions(manifest, task))
        resources = None
        if dispatched:
            latest = dispatched[-1]
            binding = _execution_binding(manifest, submission_index=int(latest["submission_index"]))
            resources = {
                "dispatch_key": _record_dispatch_key(latest),
                "slurm_job_id": str(latest["job_id"]),
                "submission_index": int(latest["submission_index"]),
                "allocated_cores": int(binding["submission_config"]["cores_per_case"]),
            }
        _record_success_decision(campaign, task, resources=resources, storage_root=storage_root)
        recorded = True
    if not recorded:
        return candidate_records
    return lifecycle_service.candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage_root)


def _reconcile_runtime_failure_decisions(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    candidate_records: tuple[dict[str, Any], ...],
    scheduler: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
) -> bool:
    """Record the failed decision of every undecided candidate whose failure is decided automatically; return whether any was recorded.

    Only a non-retryable attempt whose class and reason are in ``AUTOMATIC_FAILURE_REASONS`` qualifies (a solver attempt
    the runtime stopped itself, or a validation attempt whose conversion found a negative water state, an early end, a
    final wet fraction outside its physical range or a final status that contradicts its stored series), and only when
    it belongs to the case's latest started dispatch, that dispatch has terminal step accounting, and no dispatch of the
    case is active. Anything else, an unclassified solver failure included, waits for an explicit decision. A point of
    a point list, which no replacement or explicit retry follows, qualifies with every non-retryable solver or
    validation attempt (a missing required export, an unclassified solver failure) under the same dispatch checks.
    """
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- terminal decision owner

    recorded = False
    for row in candidate_records:
        attempt = row["attempts"][-1] if row["attempts"] else None
        # A point's eligible attempt class is checked by _failure_decision_blocker below, as for an explicit decision.
        if (
            row["decision"] is not None
            or attempt is None
            or (campaign.point_list is None and (attempt["class"], attempt["reason_code"]) not in lifecycle_service.AUTOMATIC_FAILURE_REASONS)
        ):
            continue
        dispatches = _case_dispatches(manifest, lifecycle_service.execution_batch(campaign, row["reservation"]), str(row["reservation"]["case_id"]))
        key = attempt["evidence"].get("dispatch_key")
        if not dispatches or _record_dispatch_key(dispatches[-1]) != key or key not in scheduler["accounted"]:
            continue
        if _failure_decision_blocker(manifest, campaign, row, scheduler) is None:
            arguments = _failure_decision_arguments(
                manifest, campaign, row, reason_code=str(attempt["reason_code"]), detail=str(attempt["detail"]), storage_root=storage_root
            )
            lifecycle_service.decide_candidate(**arguments)
            recorded = True
    return recorded


def feed_campaign(
    run_id: str,
    *,
    storage_root: Path | str | None = None,
    progress: Callable[[Mapping[str, Any]], None] | None = None,
    input_references: Mapping[str, Mapping[int, admission_service.InputCaseReference]] | None = None,
    explicit_submission: bool = False,
    reclassified: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one feed cycle of a campaign under its submission lock and return the run record.

    Every feed, also that of an explicit submission, reads the campaign from its
    frozen run, because only that one holds the reserved replacements.
    ``reclassified`` receives, inside that lock, the dispatch records this feed persisted as not started.
    """
    lock_path = common.paths.resolve_generation_submission_lock_path(campaign_evidence.campaign_run_directory(run_id, storage_root=storage_root))
    with common.locking.exclusive_file_lock(lock_path, blocking=False):
        manifest = campaign_evidence.load_campaign_run(
            run_id,
            storage_root=storage_root,
        )
        if manifest["state"] in _CANCEL_STATES:
            _recover_node_job_intent(manifest, storage_root=storage_root)
            return manifest
        campaign = campaign_evidence.campaign_from_manifest(manifest)
        # The frozen plan copies its recorded producer identity, so continuation must compare it with the running Source implementation.
        common.code_identity.require_current_implementation(
            source_service.GENERATION_SOURCE_PROJECTION,
            (campaign.producer_identity or {}).get("source_implementation_sha256"),
            unit=f"Source campaign {campaign.source_name!r}",
            remedy="finish it in its bound source tree or start a new Source with --revision <label>",
        )
        from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- append-only feeder boundary

        _prepare_replacement_inputs(manifest, campaign, storage_root=storage_root)
        campaign = lifecycle_service.campaign_from_frozen_run(manifest)
        binding = _execution_binding(manifest)
        if "execution_values" in binding:
            campaign = lifecycle_service.campaign_with_execution(campaign, binding["execution_values"])
        records = lifecycle_service.candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage_root)
        policy = lifecycle_service.replacement_policy(campaign.profile.id, campaign.source_name, storage_root=storage_root, records=records)
        stopped = frozenset(str(item["batch_id"]) for item in policy if item["stopped"])
        max_admission_cases = _admission_cap(binding["submission_config"], campaign, policy)
        blocked = _campaign_blocked(manifest, campaign, records, stopped, cap=max_admission_cases)
        tasks = cluster_service.campaign_tasks(campaign)
        if not _recover_node_job_intent(manifest, storage_root=storage_root):
            return manifest
        scheduler = _scheduler_evidence(manifest["slurm_job_ids"])
        _require_scheduler_evidence(scheduler)
        _observe_terminal_node_jobs(manifest, scheduler, storage_root=storage_root)
        _publish_missing_tickets(manifest, campaign, scheduler, storage_root=storage_root)
        evidence = _dispatch_evidence(manifest, campaign, scheduler, storage_root=storage_root)
        scheduler = _persist_not_started_dispatches(manifest, campaign, evidence, storage_root=storage_root)
        not_started = [record for record, _reason in evidence["not_started"]]
        if reclassified is not None:
            reclassified.extend(not_started)
        if blocked:
            return _settle_campaign(manifest, "blocked", scheduler, storage_root=storage_root)
        # Only a dispatch without a licence seat is not started although its step ran. The feed that finds one stops the campaign; the
        # first feed after that stop is the user's continuation and goes on, also with what ran out in the meantime.
        if manifest["state"] == "license_wait_exhausted":
            _set_campaign_state(manifest, "active", storage_root=storage_root)
        elif any(_dispatch_step(record, evidence) is not None for record in not_started):
            return _settle_campaign(manifest, "license_wait_exhausted", scheduler, storage_root=storage_root)
        submission_index = _submission_index(manifest)
        task_views, pending_jobs, running_jobs = _reconciled(
            manifest,
            campaign,
            scheduler,
            storage_root=storage_root,
            input_references=input_references,
            progress=progress,
            tasks=tasks,
            submission_index=submission_index,
        )
        candidate_records = _reconcile_success_decisions(
            manifest,
            campaign,
            task_views,
            lifecycle_service.candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage_root),
            storage_root=storage_root,
        )
        # A new failure decision frees its slot. The next feed plans the replacement (or ends blocked) before it can
        # dispatch, so this feed neither drains an idle node job nor settles.
        if _reconcile_runtime_failure_decisions(manifest, campaign, candidate_records, scheduler, storage_root=storage_root):
            return manifest
        originals = tuple(batch for batch in campaign.batches if not isinstance(batch.scientific_values.get("replacement_design"), dict))
        complete = all(row["decision"] is not None for row in candidate_records) and all(
            sum(row["reservation"]["origin"] == "primary" and row["reservation"]["batch_id"] == batch.batch_id for row in candidate_records)
            == len(batch.case_indices)
            and not _lacks_successes(candidate_records, batch)
            for batch in originals
        )
        if complete:
            from .publication import generation_publication_catalog as catalog_service  # noqa: PLC0415 -- derived view of the settled campaign

            lifecycle_service.seal_selected_pool(campaign.profile.id, campaign.source_name, storage_root=storage_root)
            common.serialization.atomic_write_text(
                common.paths.resolve_generation_campaign_directory(campaign.profile.id, campaign.source_name, storage_root=storage_root)
                / common.paths.GENERATION_CASES_VIEW_FILENAME,
                catalog_service.campaign_cases_csv(campaign.profile.id, campaign.source_name, storage_root=storage_root),
            )
            return _settle_campaign(manifest, "complete", scheduler, storage_root=storage_root)
        if any(view["state"] == "scheduler_unknown" for view in task_views):
            return _set_campaign_state(manifest, "scheduler_unknown", storage_root=storage_root)
        operational_retries = _unexpected_operational_failure_views(campaign, candidate_records, task_views, scheduler)
        if operational_retries and not explicit_submission:
            first = operational_retries[0]
            message = (
                "Campaign stopped automatic feeding after an unexpected controller or publication error "
                f"for {first['case_id']} in Slurm step dispatch {first['latest_job_id']}. "
                "Inspect the retained attempt, then explicitly rerun the same campaign config to retry."
            )
            raise RuntimeError(message)
        if explicit_submission and any(str(view["latest_job_id"]) not in scheduler["accounted"] for view in operational_retries):
            msg = "An explicit operational retry requires terminal step accounting for its previous dispatch."
            raise RuntimeError(msg)

        return _fill_submission_capacity(
            manifest,
            campaign,
            task_views,
            pending_jobs=pending_jobs,
            running_jobs=running_jobs,
            scheduler=scheduler,
            storage_root=storage_root,
            progress=progress,
            tasks=tasks,
            submission_index=submission_index,
            operational_retries=operational_retries,
            stopped=stopped,
            max_admission_cases=max_admission_cases,
        )


def _task_identity_key(view: Mapping[str, Any]) -> tuple[str, int]:
    """Return one logical campaign-case identity from a reconciled view."""
    return str(view["batch_id"]), int(view["case_index"])


def _view_consumes_admission(view: Mapping[str, Any]) -> bool:
    """Return whether one logical case currently occupies admission."""
    state = view.get("state")
    if state == "active":
        wait = view["license_wait"]
        return wait is None or not wait["solver_started"]
    return state in {
        "pending",
        "scheduler_unknown",
        "cancelled",
        "interrupted",
    }


def _fresh_admission_case_keys(manifest: Mapping[str, Any]) -> frozenset[tuple[str, int]]:
    """Return the exact fresh candidates ever admitted by this campaign run."""
    return frozenset(
        (str(record["case"]["batch_id"]), int(record["case"]["case_index"])) for record in manifest["submissions"] if record["mode"] == "initial"
    )


def _parse_utc_timestamp(value: str, *, label: str) -> datetime:
    """Return one timezone-aware UTC timestamp from durable evidence."""
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as error:
        message = f"{label} is not an ISO timestamp: {value!r}."
        raise ValueError(message) from error
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        message = f"{label} must be timezone-aware: {value!r}."
        raise ValueError(message)
    return timestamp.astimezone(UTC)


def _claim_restart_admission(
    key: tuple[str, int],
    admission_keys: set[tuple[str, int]],
    operational_keys: set[tuple[str, int]],
    *,
    maximum: int,
    readmitted_keys: Collection[tuple[str, int]] = (),
) -> bool:
    """Keep an explicit operational restart, or a dispatch that never started, inside the frozen admission limit."""
    if key in admission_keys:
        return True
    if key not in operational_keys and key not in readmitted_keys:
        message = "Retry or resume case no longer owns logical admission."
        raise RuntimeError(message)
    if len(admission_keys) >= maximum:
        return False
    admission_keys.add(key)
    return True


def _set_campaign_state(
    manifest: dict[str, Any],
    state: str,
    *,
    storage_root: Path | str | None,
) -> dict[str, Any]:
    """Persist one campaign state only when its value changes."""
    if manifest["state"] != state:
        manifest["state"] = state
        _persist_manifest(manifest, storage_root=storage_root)
    return manifest


def _require_admitted_source(binding: Mapping[str, Any]) -> None:
    """Verify the executing source tree and match it to the source of one execution binding."""
    for key, variable in (
        ("source_sha256", "GENERATION_SOURCE_SHA256"),
        ("source_snapshot", "GENERATION_SOURCE_SNAPSHOT"),
        ("source_snapshot_sha256", "GENERATION_SOURCE_SNAPSHOT_SHA256"),
    ):
        if binding[key] is not None and binding[key] != os.environ.get(variable):
            message = f"Campaign execution source differs from its admitted {variable}."
            raise RuntimeError(message)
    current_commit = _repository_commit()
    if current_commit != binding["git_commit"]:
        message = f"Campaign execution requires its admitted source commit {binding['git_commit']}, got {current_commit}."
        raise RuntimeError(message)


def _submitted_attempt_counts(
    manifest: Mapping[str, Any],
    *,
    submission_index: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]] | None = None,
) -> dict[tuple[str, int], int]:
    """Count the dispatches that really started once per logical case; a dispatch that never started consumes no attempt."""
    records_by_task = _submission_index(manifest) if submission_index is None else submission_index
    return {key: len(_started_dispatches(records)) for key, records in records_by_task.items()}


def _settled_admission_state(
    task_views: Sequence[Mapping[str, Any]],
    *,
    fresh_admission_cases: int,
    max_admission_cases: int,
) -> str:
    """Distinguish a successful capped subset from unresolved case failures."""
    staged = (
        fresh_admission_cases >= max_admission_cases
        and any(view["state"] == "successful" for view in task_views)
        and any(view["state"] == "never_started" for view in task_views)
        and all(view["state"] in {"successful", "never_started"} for view in task_views)
    )
    return "staged" if staged else "completed_with_failures"


def _dispatch_mode(
    view: Mapping[str, Any],
    *,
    operational_keys: Collection[tuple[str, int]],
    not_started_keys: Collection[tuple[str, int]],
) -> str:
    """Return the dispatch mode of one candidate case view."""
    key = _task_identity_key(view)
    if key in operational_keys or view["state"] in {"cancelled", "interrupted"}:
        return "resume"
    return "restart" if key in not_started_keys else "initial"


def _fill_submission_capacity(
    manifest: dict[str, Any],
    campaign: config_service.CampaignConfig,
    task_views: Sequence[Mapping[str, Any]],
    *,
    pending_jobs: int,
    running_jobs: int,
    scheduler: Mapping[str, Any],
    storage_root: Path | str | None,
    progress: Callable[[Mapping[str, Any]], None] | None = None,
    tasks: Sequence[cluster_service.CampaignTask] | None = None,
    submission_index: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]] | None = None,
    operational_retries: Sequence[Mapping[str, Any]] = (),
    stopped: Collection[str] = (),
    max_admission_cases: int,
) -> dict[str, Any]:
    """Dispatch owned retries and admit fresh cases within one logical pool, submitting a node job on a free seat when none has room.

    A case of a ``stopped`` original batch is never admitted fresh; its admitted cases still run, restart and retry.
    ``max_admission_cases`` is the feed's effective cap (``_admission_cap``).
    """
    binding = _execution_binding(manifest)
    effective_submission = binding["submission_config"]
    node_job_limit = int(effective_submission["node_jobs"])
    ticket_capacity = _node_ticket_capacity(effective_submission)
    require_source = cache(lambda: _require_admitted_source(binding))  # verified once per feed, before its first ticket or sbatch
    admission_keys = {_task_identity_key(view) for view in task_views if _view_consumes_admission(view)}
    fresh_admission_keys = set(_fresh_admission_case_keys(manifest))
    campaign_tasks = tuple(tasks) if tasks is not None else cluster_service.campaign_tasks(campaign)
    task_index = {(task.batch_id, task.case_index): task for task in campaign_tasks}
    submissions_by_task = _submission_index(manifest) if submission_index is None else submission_index
    submitted_attempt_counts = _submitted_attempt_counts(manifest, submission_index=submissions_by_task)
    not_started_keys = frozenset(key for key, records in submissions_by_task.items() if records[-1]["status"] == "not_started")
    open_jobs = _open_node_jobs(manifest, scheduler, storage_root=storage_root)
    unresolved = _unresolved_dispatch_counts(manifest, open_jobs, scheduler)
    submitted_now: set[str] = set()

    def report_submission_progress() -> None:
        if progress is None:
            return
        progress(
            {
                "operation": "scheduler_submission",
                "work_units_admitted": len(admission_keys),
                "work_units_total": len(campaign_tasks),
                "scheduler_submissions": len(manifest.get("submissions", ())),
                "eta": "unavailable",
            }
        )

    operational_keys = {_task_identity_key(view) for view in operational_retries}
    restarts = deque(
        [
            *operational_retries,
            *(view for view in task_views if view["state"] in {"cancelled", "interrupted"} and _task_identity_key(view) not in operational_keys),
            *(view for view in task_views if view["state"] == "never_started" and _task_identity_key(view) in not_started_keys),
        ]
    )
    original_batch_ids = _original_batch_ids(campaign)
    unsent = deque(
        view
        for view in task_views
        if view["state"] == "never_started"
        and _task_identity_key(view) not in not_started_keys
        and original_batch_ids[str(view["batch_id"])] not in stopped
    )
    if len(admission_keys) > max_admission_cases or len(fresh_admission_keys) > max_admission_cases:
        return _set_campaign_state(manifest, "active", storage_root=storage_root)

    while restarts or (unsent and len(fresh_admission_keys) < max_admission_cases):
        target = _dispatch_target(scheduler, open_jobs, unresolved, capacity=ticket_capacity, submitted_now=submitted_now)
        if target is None:
            seat = _free_seat(effective_submission) if len(open_jobs) < node_job_limit else None
            if seat is None:
                return _set_campaign_state(manifest, "active", storage_root=storage_root)
            require_source()
            target = _submit_node_job(manifest, campaign, seat=seat, storage_root=storage_root)
            open_jobs.append(target)
            unresolved[str(target["token"])] = 0
            submitted_now.add(str(target["token"]))
        next_view = (restarts or unsent).popleft()
        task = _task_from_payload(
            campaign,
            next_view,
            task_index=task_index,
        )
        key = (task.batch_id, task.case_index)
        mode = _dispatch_mode(next_view, operational_keys=operational_keys, not_started_keys=not_started_keys)
        if mode == "initial":
            admission_keys.add(key)
            fresh_admission_keys.add(key)
        elif not _claim_restart_admission(
            key,
            admission_keys,
            operational_keys,
            maximum=max_admission_cases,
            readmitted_keys=not_started_keys,
        ):
            return _set_campaign_state(manifest, "active", storage_root=storage_root)

        require_source()
        _dispatch_case(
            manifest,
            campaign,
            task,
            target,
            mode=mode,
            attempt_index=submitted_attempt_counts.get(key, 0) + 1,
            storage_root=storage_root,
        )
        unresolved[str(target["token"])] += 1
        pending_jobs += 1
        submitted_attempt_counts[key] = submitted_attempt_counts.get(key, 0) + 1
        report_submission_progress()

    if pending_jobs or running_jobs or admission_keys:
        next_state = "active"
    else:
        next_state = _settled_admission_state(
            task_views,
            fresh_admission_cases=len(fresh_admission_keys),
            max_admission_cases=max_admission_cases,
        )
    _drain_idle_node_jobs(manifest, open_jobs, unresolved, settled=next_state in _SETTLED_CAMPAIGN_STATES, storage_root=storage_root)
    return _set_campaign_state(manifest, next_state, storage_root=storage_root)


def _require_terminal_campaign_jobs(manifest: Mapping[str, Any], *, action: str) -> None:
    """Require every owned node job to have ended before an explicit transition."""
    if manifest["node_job_intent"] is not None:
        message = f"Cannot {action} while a submission intent is unresolved."
        raise RuntimeError(message)
    scheduler = _scheduler_evidence(manifest["slurm_job_ids"])
    _require_scheduler_evidence(scheduler)
    allocations = scheduler["allocations"]
    accounted_states = (_scheduler_field(allocations["accounted"].get(job_id), 1) for job_id in manifest["slurm_job_ids"])
    if allocations["active"] or any(state is None or _scheduler_state(state) not in _TERMINAL_ACCOUNTING_STATES for state in accounted_states):
        message = f"Cannot {action} until all previous node jobs have terminal scheduler evidence."
        raise RuntimeError(message)


def submit_campaign(
    campaign: config_service.CampaignConfig,
    *,
    git_commit: str,
    storage_root: Path | str | None = None,
    progress: Callable[[Mapping[str, Any]], None] | None = None,
    inputs_prepared: bool = False,
    max_admission_cases: int | None = None,
) -> dict[str, Any]:
    """Create durable campaign state and fill its safe submission capacity."""
    requested_commit = source_service.validate_git_commit(git_commit)
    current_commit = _repository_commit()
    if current_commit != requested_commit:
        message = f"Shared repository commit {current_commit} does not match requested commit {requested_commit}."
        raise RuntimeError(message)
    run_id = campaign_run_id(campaign, git_commit=requested_commit)
    if campaign.total_case_count != sum(campaign.selected_targets.values()):
        message = "Campaign submission requires its complete material success-target plan."
        raise ValueError(message)
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- campaign creation boundary

    if max_admission_cases is not None:
        if not isinstance(max_admission_cases, int) or isinstance(max_admission_cases, bool) or max_admission_cases < 1:
            msg = "max_admission_cases override must be a positive integer."
            raise ValueError(msg)
        config_service.require_point_list_admission(campaign.point_list, plan_rate=None, explicit_cap=max_admission_cases)
    lifecycle_service.create_campaign(campaign, storage_root=storage_root)
    if max_admission_cases is not None:
        execution = copy.deepcopy(campaign.execution_values)
        execution["submission"]["max_admission_cases"] = max_admission_cases
        campaign = replace(campaign, execution_values=execution)
    run_directory = campaign_evidence.campaign_run_directory(run_id, storage_root=storage_root)
    path = campaign_evidence.campaign_run_manifest_path(run_id, storage_root=storage_root)
    existing = campaign_evidence.load_campaign_run(run_id, storage_root=storage_root) if path.exists() else None
    prepared_input_references: dict[str, dict[int, admission_service.InputCaseReference]] | None = None
    if existing is not None:
        input_sources: Mapping[str, Mapping[str, Any]] = _persisted_input_sources(existing)
    else:
        if inputs_prepared:
            prepared_inputs, prepared_input_references = input_service.admit_campaign_inputs_with_references(
                campaign,
                git_commit=requested_commit,
                storage_root=storage_root,
            )
        else:
            prepared_inputs = input_service.prepare_campaign_inputs(
                campaign,
                git_commit=requested_commit,
                storage_root=storage_root,
                progress=progress,
                existing_validation_depth="evidence",
            )
        input_sources = {
            batch.batch_name: {
                **item,
                "source_git_commit": str(item.get("source_git_commit", requested_commit)),
                "case_indices": list(item.get("case_indices", batch.case_indices)),
            }
            for batch, item in zip(campaign.batches, prepared_inputs["batches"], strict=True)
        }
    input_references = (
        prepared_input_references
        if prepared_input_references is not None
        else _campaign_input_references(
            campaign,
            git_commit=requested_commit if existing is None else str(existing["git_commit"]),
            storage_root=storage_root,
            input_sources=input_sources,
        )
    )
    run_directory.mkdir(parents=True, exist_ok=True)
    scheduler_log_directory = common.paths.get_runtime_root().resolve() / "logs" / "generation"
    scheduler_log_directory.mkdir(parents=True, exist_ok=True)
    lock_path = common.paths.resolve_generation_submission_lock_path(run_directory)
    with common.locking.exclusive_file_lock(lock_path, blocking=False):
        intent = _new_campaign_manifest(
            campaign,
            run_id=run_id,
            requested_commit=requested_commit if existing is None else str(existing["git_commit"]),
            run_directory=run_directory,
            scheduler_log_directory=scheduler_log_directory,
            storage_root=storage_root,
            input_sources=input_sources,
        )
        if path.exists():
            existing = campaign_evidence.load_campaign_run(run_id, storage_root=storage_root)
            immutable_keys = set(intent).difference(
                {
                    "scheduler_log_directory",
                    "slurm_job_ids",
                    "node_jobs",
                    "node_job_intent",
                    "submissions",
                    "state",
                    "execution_config_digest",
                    "submission_config",
                }
            )
            immutable_keys.discard("source_snapshot")  # Origin stays frozen; new sources belong to execution epochs.
            immutable_keys.discard("campaign_config")  # Authored plan location is recovery evidence, independent of science.
            if any(existing[key] != intent[key] for key in immutable_keys):
                message = f"Existing campaign-run manifest conflicts with {run_id!r}."
                raise FileExistsError(message)
            cancelled_continuation = existing["state"] in {"cancel_requested", "force_cancel_requested"}
            if cancelled_continuation:
                _require_terminal_campaign_jobs(existing, action="continue a cancelled campaign")
            requested = _requested_execution_binding(campaign, requested_commit)
            previous = _execution_binding(existing)
            frozen = lifecycle_service.load_campaign_plan(campaign.profile.id, campaign.source_name, storage_root=storage_root)
            _assert_execution_resource_compatibility(frozen["execution_values"], campaign.execution_values)
            # Effective caps at the current rates, so a switch between an explicit and a derived cap only must not decrease it.
            policy = lifecycle_service.replacement_policy(campaign.profile.id, campaign.source_name, storage_root=storage_root)
            if _admission_cap(requested["submission_config"], campaign, policy) < _admission_cap(previous["submission_config"], campaign, policy):
                msg = "Campaign admission capacity cannot decrease below its latest recorded execution epoch."
                raise ValueError(msg)
            source_changed = any(
                requested[key] != previous[key] for key in ("git_commit", "source_sha256", "source_snapshot", "source_snapshot_sha256")
            )
            resources_changed = requested["execution_config_digest"] != previous["execution_config_digest"]
            if (source_changed or resources_changed) and existing["state"] != "complete":
                _require_explicit_source_transition(run_id, source_changed=source_changed)
                if not cancelled_continuation:
                    _require_terminal_campaign_jobs(existing, action="change execution binding")
                lifecycle_service.append_execution_epoch(existing, requested)
            if cancelled_continuation:
                existing["state"] = "active"
                common.serialization.atomic_write_json(path, existing)
        else:
            common.serialization.atomic_write_json(path, intent)
            lifecycle_service.append_execution_epoch(intent, _requested_execution_binding(campaign, requested_commit))
    return feed_campaign(run_id, storage_root=storage_root, progress=progress, input_references=input_references, explicit_submission=True)


def resume_campaign(
    run_id: str,
    *,
    storage_root: Path | str | None = None,
    progress: Callable[[Mapping[str, Any]], None] | None = None,
    reclassified: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Continue one canonical frozen campaign through its sole scheduler feeder; ``reclassified`` is passed to it."""
    if common.paths.campaign_run_parts(run_id) is None:
        message = "Campaign resume requires a canonical source campaign execution handle."
        raise ValueError(message)
    return feed_campaign(run_id, storage_root=storage_root, progress=progress, reclassified=reclassified)


def declare_candidate_failure(
    run_id: str,
    material: str,
    case_id: str,
    *,
    reason_code: str,
    detail: str,
    storage_root: Path | str | None = None,
) -> Path:
    """Explicitly terminalize one failed solver/validation candidate after exact admission, serialized with every feed."""
    if common.paths.campaign_run_parts(run_id) is None:
        message = "Explicit candidate failure decisions require a canonical source campaign."
        raise ValueError(message)
    if re.fullmatch(r"[a-z][a-z0-9_]*", reason_code) is None or not detail.strip():
        message = "Terminal candidate failure requires a stable reason code and non-empty detail."
        raise ValueError(message)
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- terminal decision owner

    lock_path = common.paths.resolve_generation_submission_lock_path(campaign_evidence.campaign_run_directory(run_id, storage_root=storage_root))
    with common.locking.exclusive_file_lock(lock_path, blocking=True):
        manifest = campaign_evidence.load_campaign_run(run_id, storage_root=storage_root)
        if manifest["node_job_intent"] is not None or manifest["state"] == "complete":
            message = "A candidate decision cannot be declared during uncertain submission or after campaign completion."
            raise RuntimeError(message)
        campaign = campaign_evidence.campaign_from_manifest(manifest)
        records = [
            row
            for row in lifecycle_service.candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage_root)
            if row["reservation"]["material_family"] == material and row["reservation"]["case_id"] == case_id
        ]
        if len(records) != 1:
            message = "Terminal candidate decision does not identify one reserved campaign-local case."
            raise ValueError(message)
        record = records[0]
        if record["decision"] is not None:
            decision = record["decision"]
            if decision["outcome"] == "failed" and decision["reason_code"] == reason_code and decision["detail"] == detail:
                return common.paths.resolve_generation_case_decision_path(record["case_directory"])
            message = "Candidate already has a different immutable terminal decision."
            raise FileExistsError(message)
        scheduler = _scheduler_evidence(manifest["slurm_job_ids"])
        _require_scheduler_evidence(scheduler)
        blocker = _failure_decision_blocker(manifest, campaign, record, _dispatch_evidence(manifest, campaign, scheduler, storage_root=storage_root))
        if blocker is not None:
            raise RuntimeError(blocker)
        return lifecycle_service.decide_candidate(
            **_failure_decision_arguments(manifest, campaign, record, reason_code=reason_code, detail=detail, storage_root=storage_root)
        )


def _case_dispatches(manifest: Mapping[str, Any], batch: config_service.GenerationConfig, case_id: str) -> list[Mapping[str, Any]]:
    """Return the started dispatches of one case of its execution batch in submission order."""
    return [
        item
        for item in _started_dispatches(manifest["submissions"])
        if item["case"]["case_id"] == case_id and item["case"]["batch_id"] == batch.batch_id
    ]


def _failure_decision_blocker(
    manifest: Mapping[str, Any], campaign: config_service.CampaignConfig, record: Mapping[str, Any], scheduler: Mapping[str, Any]
) -> str | None:
    """Return why one undecided candidate cannot take a failed decision now, or ``None`` when its exhausted attempt allows one."""
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- terminal decision owner

    attempts = record["attempts"]
    if not attempts or attempts[-1]["class"] not in {"solver", "validation"} or attempts[-1]["retryable"] is not False:
        return "Candidate has no exhausted solver/validation attempt eligible for an explicit terminal decision."
    # A replacement reservation names its parent batch; its own one-case batch carries scheduler and input identity.
    batch = lifecycle_service.execution_batch(campaign, record["reservation"])
    if any(_record_dispatch_key(item) in scheduler["active"] for item in _case_dispatches(manifest, batch, str(record["reservation"]["case_id"]))):
        return "Candidate still has an active Slurm step."
    return None


def _failure_decision_arguments(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    record: Mapping[str, Any],
    *,
    reason_code: str,
    detail: str,
    storage_root: Path | str | None,
) -> dict[str, Any]:
    """Admit one candidate's inputs and return the ``decide_candidate`` arguments of its failed terminal decision."""
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- terminal decision owner

    material, case_id = str(record["reservation"]["material_family"]), str(record["reservation"]["case_id"])
    attempts = record["attempts"]
    batch = lifecycle_service.execution_batch(campaign, record["reservation"])
    matching_indices = [index for index in batch.case_indices if batch.case_id(index) == case_id]
    if len(matching_indices) != 1:
        message = "Candidate reservation has no unique case index in its frozen scientific batch."
        raise ValueError(message)
    index = matching_indices[0]
    reference = input_service.admit_configured_input_references(
        batch, storage_root=storage_root, validation_depth="evidence", git_commit=str(manifest["git_commit"])
    )[index]
    payload = reference.case_payload()
    storage = common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
    input_manifest = (
        common.paths.resolve_generation_batch_metadata_directory(batch.batch_storage_name, storage_root=storage) / "input_generation_manifest.json"
    )
    attempt_receipts = [
        {
            "relative_path": common.paths.resolve_generation_case_attempt_record_path(record["case_directory"], number)
            .relative_to(storage)
            .as_posix(),
            "sha256": common.serialization.file_sha256(common.paths.resolve_generation_case_attempt_record_path(record["case_directory"], number)),
        }
        for number in range(1, len(attempts) + 1)
    ]
    return {
        "task": campaign.profile.id,
        "campaign_name": campaign.source_name,
        "material": material,
        "case_id": case_id,
        "outcome": "failed",
        "stage": str(attempts[-1]["stage"]),
        "failure_class": str(attempts[-1]["class"]),
        "reason_code": reason_code,
        "detail": detail,
        "case_input_id": reference.case_input_id,
        "simulation_case_id": reference.simulation_case_id,
        "case_hdf5_relative": None,
        "case_hdf5_sha256": None,
        "evidence": {
            "input_manifest_relative": input_manifest.relative_to(storage).as_posix(),
            "parameters": payload.get("sampled_values"),
            "fields": payload.get("spatial_diagnostics"),
            "schedules": payload.get("schedule_diagnostics"),
            "diagnostics": attempts[-1],
            "attempt_receipts": attempt_receipts,
            "source_provenance": {
                "git_commit": manifest["git_commit"],
                "source_snapshot": manifest.get("source_snapshot"),
            },
            "resources": attempts[-1].get("evidence"),
        },
        "storage_root": storage_root,
    }


def amend_minimum_success_rate(
    run_id: str,
    material: str,
    *,
    minimum_success_rate: float,
    reason: str,
    storage_root: Path | str | None = None,
) -> dict[str, Any]:
    """Explicitly lower one material's minimum success rate for a campaign run, for all its original batches, and record why.

    A Dataset plan authors its first rate, other campaigns start at 1; after a lowering a stopped material admits
    candidates again while its bound reaches the new rate.
    """
    parts = common.paths.campaign_run_parts(run_id)
    if parts is None:
        message = "Minimum success rate amendments require a canonical source campaign."
        raise ValueError(message)
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- rate amendment owner

    if campaign_evidence.campaign_run_manifest_path(run_id, storage_root=storage_root).exists():
        campaign_evidence.load_campaign_run(run_id, storage_root=storage_root)  # refuses a Source this code cannot continue
    task, campaign_name = parts
    previous, current = lifecycle_service.amend_minimum_success_rate(
        task, campaign_name, material, minimum_success_rate=minimum_success_rate, reason=reason, storage_root=storage_root
    )
    plan = lifecycle_service.load_campaign_plan(task, campaign_name, storage_root=storage_root)
    return {
        "campaign_run_id": run_id,
        "material_family": material,
        "batch_ids": [str(batch["batch_id"]) for batch in plan["batches"] if batch["material_family"] == material],
        "previous_minimum_success_rate": previous,
        "minimum_success_rate": current,
    }


def _cancel_commands(pending_ids: Sequence[str], running_ids: Sequence[str], *, force: bool) -> list[list[str]]:
    """Return the scancel argument vectors of one cancellation: queued allocations end, running ones forward TERM to their steps."""
    if force:
        ids = [*pending_ids, *running_ids]
        return [["scancel", "--signal=KILL", "--full", *ids]] if ids else []
    commands: list[list[str]] = []
    if pending_ids:
        commands.append(["scancel", *pending_ids])
    if running_ids:
        commands.append(["scancel", "--signal=TERM", "--batch", *running_ids])
    return commands


def cancel_campaign(
    run_id: str,
    *,
    storage_root: Path | str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Persist the cancelled state, then mark and signal every open node job; no later feed dispatches or submits.

    Queued allocations end, running ones forward TERM to their steps, and ``force`` kills. Every step can be repeated, so
    a request that fails half-way is completed by the same command.

    Raises
    ------
    RuntimeError
        If the scheduler does not answer, a ``scancel`` fails, or an interrupted node-job submission is still unresolved,
        whose job may exist without being known yet.

    """
    lock_path = common.paths.resolve_generation_submission_lock_path(campaign_evidence.campaign_run_directory(run_id, storage_root=storage_root))
    with common.locking.exclusive_file_lock(lock_path, blocking=True):
        manifest = campaign_evidence.load_campaign_run(run_id, storage_root=storage_root)
        force = force or manifest["state"] == "force_cancel_requested"
        _set_campaign_state(manifest, "force_cancel_requested" if force else "cancel_requested", storage_root=storage_root)
        resolved = _recover_node_job_intent(manifest, storage_root=storage_root)
        scheduler = _scheduler_evidence(manifest["slurm_job_ids"])
        _require_scheduler_evidence(scheduler)
        for job in _open_node_jobs(manifest, scheduler, storage_root=storage_root):
            node_service.publish_node_cancel(_node_job_directory(manifest, job, storage_root=storage_root))
        rows = scheduler["allocations"]["active"]
        pending_ids = [job_id for job_id in rows if _scheduler_state(rows[job_id][1]) == _ACTIVE_PENDING_STATE]
        running_ids = [job_id for job_id in rows if job_id not in pending_ids]
        failures: list[str] = [] if resolved else ["a node-job submission is still unresolved"]
        for command in _cancel_commands(pending_ids, running_ids, force=force):
            result = subprocess.run(command, check=False, capture_output=True, text=True)  # noqa: S603 -- fixed scancel argv
            if result.returncode != 0:
                failures.append(result.stderr.strip() or f"exit status {result.returncode}")
        if failures:
            message = f"The cancellation is recorded but incomplete, run the same command again: {'; '.join(failures)}"
            raise RuntimeError(message)
        return {"campaign_run_id": run_id, "state": manifest["state"], "pending_job_ids": pending_ids, "running_job_ids": running_ids}


def record_worker_interruption(
    run_id: str,
    *,
    storage_root: Path | str | None,
    signal_name: str,
    exit_code: int,
) -> Path:
    """Persist one best-effort interruption receipt of the running case step, keyed by its dispatch."""
    manifest = campaign_evidence.load_campaign_run(run_id, storage_root=storage_root)
    dispatch = dispatch_identity.current_case_dispatch()
    if dispatch is None:
        message = "Worker interruption evidence requires the dispatch environment of its step."
        raise ValueError(message)
    directory = common.paths.resolve_generation_interruptions_directory(
        campaign_evidence.campaign_execution_directory(run_id, storage_root=storage_root)
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{dispatch.dispatch_key}.json"
    payload = {
        "schema_kind": "generation_worker_interruption",
        "campaign_run_id": run_id,
        "git_commit": manifest["git_commit"],
        "recorded_at": _utc_now(),
        "signal": signal_name,
        "exit_code": exit_code,
        **_dispatch_evidence_fields(dispatch),
        "hostname": os.uname().nodename,
    }
    common.serialization.atomic_write_json(path, payload)
    return path


def _node_job_status(
    manifest: Mapping[str, Any],
    scheduler: Mapping[str, Any],
    *,
    storage_root: Path | str | None,
) -> list[dict[str, Any]]:
    """Return one public line of state per node-job record: seat, job id, queue state, node, draining, and unresolved dispatches."""
    submitted = [job for job in manifest["node_jobs"] if job["status"] == "submitted"]
    unresolved = _unresolved_dispatch_counts(manifest, submitted, scheduler)
    lines: list[dict[str, Any]] = []
    for job in manifest["node_jobs"]:
        open_job = False
        state = str(job["status"])
        node: str | None = None
        if job["status"] == "submitted":
            job_id = str(job["job_id"])
            row = scheduler["allocations"]["active"].get(job_id)
            accounted = scheduler["allocations"]["accounted"].get(job_id)
            open_job = _node_job_liveness(job, scheduler, _node_job_directory(manifest, job, storage_root=storage_root)) != "terminal"
            raw_state = _scheduler_field(row, 1) or _scheduler_field(accounted, 1)
            state = _scheduler_state(raw_state) if raw_state is not None else "UNKNOWN"
            node = _scheduler_field(row, 3) if row is not None else _scheduler_field(accounted, 7)
        lines.append(
            {
                "token": job["token"],
                "seat": job["seat"],
                "job_id": job["job_id"],
                "status": job["status"],
                "state": state,
                "node": node,
                "open": open_job,
                "draining": job["draining"],
                "unresolved_dispatches": unresolved.get(str(job["token"]), 0),
                "terminal_observed_at": job["terminal_observed_at"],
            }
        )
    return lines


def _persisted_time_window(batch: config_service.GenerationConfig, *, storage_root: Path | str | None) -> dict[str, float | None]:
    """Return the physical start and horizon in hours from a batch's persisted resolved configuration; both ``None`` before it exists."""
    path = batch_runtime.batch_meta_directory(batch, storage_root=storage_root) / "resolved_generation_config.json"
    try:
        time = json.loads(path.read_text(encoding="utf-8"))["time"]
        return {"physical_start_hours": float(time["start"]), "physical_horizon_hours": config_service.physical_horizon_hours(time)}
    except (OSError, ValueError, KeyError, TypeError):
        return {"physical_start_hours": None, "physical_horizon_hours": None}


def _candidate_lineage(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a candidate's decision outcome, exact replaced failed case and typed failure reason: the decision's, else its latest attempt's."""
    design = None if record is None else record["reservation"].get("design_evidence")
    decision = None if record is None else record["decision"]
    if decision is not None:
        failure = decision if decision["outcome"] == "failed" else None
    else:
        failure = record["attempts"][-1] if record is not None and record["attempts"] else None
    return {
        "terminal_decision": None if decision is None else str(decision["outcome"]),
        "parent_failed_case_id": design.get("parent_failed_case_id") if isinstance(design, dict) else None,
        "failure_reason": None if failure is None else failure["reason_code"],
        "failure_detail": None if failure is None else failure["detail"],
    }


def _public_task_view(view: Mapping[str, Any], terminal_decision: str | None) -> dict[str, Any]:
    """Return one work unit in the shared public state vocabulary with its recorded terminal decision outcome, when any."""
    classified_state = str(view["state"])
    if classified_state == "active":
        state = "running"
    elif classified_state in {"pending", "scheduler_unknown"}:
        state = "scheduler_pending"
    elif classified_state in {"successful", "never_started"}:
        state = classified_state
    else:
        state = "failed"
    return {**view, "state": state, "classified_state": classified_state, "terminal_decision": terminal_decision}


def _success_rate_stop(
    run_id: str,
    policy: Sequence[Mapping[str, Any]],
    by_batch: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Name every stopped material with an original batch below its count, its k/n, bound and s, and both ways out; ``None`` without one."""
    from .cases import generation_cases_selection as selection_service  # noqa: PLC0415 -- success-rate bound owner

    stopped = {item["material_family"]: item for item in policy if item["stopped"] and by_batch[item["batch_id"]]["missing"] > 0}
    if not stopped:
        return None
    batches = "; ".join(
        f"{material}: k/n {item['successful']}/{item['decided']}, upper bound "
        f"{selection_service.success_rate_upper_bound(item['successful'], item['decided']):.3f} < s {item['minimum_success_rate']:g}"
        for material, item in stopped.items()
    )
    return (
        f"Stopped by the minimum success rate s (one-sided {selection_service.SUCCESS_RATE_CONFIDENCE:.0%} Clopper-Pearson upper bound "
        f"of the success rate below s), so no fresh candidate is admitted: {batches}. Either fix the cause and start a new Source "
        "(`--revision LABEL`; a Dataset plan with `--new-source --revision LABEL`), or lower s with "
        f"`./scripts/generation amend-replacements {run_id} --material MATERIAL --minimum-success-rate S --reason TEXT` "
        "and rerun the same command."
    )


def _admission_cap_stop(
    manifest: Mapping[str, Any],
    campaign: config_service.CampaignConfig,
    records: Sequence[Mapping[str, Any]],
    policy: Sequence[Mapping[str, Any]],
    cap: int,
) -> str | None:
    """Name the effective admission ``cap`` that holds back a blocked campaign's needed candidates and the way out; ``None`` otherwise."""
    if manifest["state"] != "blocked":
        return None
    if not _held_by_admission_cap(manifest, campaign, records, {str(item["batch_id"]) for item in policy if item["stopped"]}, cap):
        return None
    return (
        f"Stopped at the admission cap: {len(_fresh_admission_case_keys(manifest))} fresh candidates are admitted of max_admission_cases "
        f"{cap}, and a remaining success slot needs another. Rerun the same command with a larger `--max-admission-cases`."
    )


def _point_list_stop(manifest: Mapping[str, Any], campaign: config_service.CampaignConfig, records: Sequence[Mapping[str, Any]]) -> str | None:
    """Name the reason code and every failed point of a blocked point-list run whose every point is decided; ``None`` otherwise."""
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- blocked-reason owner

    if campaign.point_list is None or manifest["state"] != "blocked" or not _point_list_decided(campaign, records):
        return None
    positions = {(row["material_family"], row["case_index"]): row["list_position"] for row in campaign.point_list["assignment"]}
    failed = [
        f"{row['reservation']['material_family']} {row['reservation']['case_id']} (point "
        f"{positions[(row['reservation']['material_family'], int(str(row['reservation']['case_id']).removeprefix('case_')))]}, "
        f"{row['decision']['reason_code']})"
        for row in records
        if row["decision"] is not None and row["decision"]["outcome"] == "failed"
    ]
    if not failed:
        return None
    return (
        f"{lifecycle_service.POINT_LIST_FAILURE_REASON}: the finite point list admits no replacement, and {len(failed)} point(s) keep "
        f"their recorded failure: {'; '.join(failed)}. Successful case publications stay; "
        "author a changed point list (a new Source) to rerun a point."
    )


def campaign_status(
    run_id: str,
    *,
    storage_root: Path | str | None = None,
) -> dict[str, Any]:
    """Reconstruct exact feeder, scheduler, batch, and case state."""
    recorded = campaign_evidence.load_campaign_run(
        run_id,
        storage_root=storage_root,
    )
    campaign = campaign_evidence.campaign_from_manifest(recorded)
    scheduler = _scheduler_evidence(recorded["slurm_job_ids"])
    _require_scheduler_evidence(scheduler)
    scheduler = _dispatch_evidence(recorded, campaign, scheduler, storage_root=storage_root)
    manifest = _manifest_with_not_started(recorded, scheduler)
    task_views, pending_jobs, running_jobs = _reconciled(manifest, campaign, scheduler, storage_root=storage_root)
    node_jobs = _node_job_status(manifest, scheduler, storage_root=storage_root)
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- canonical status evidence
    from src.generation.cases import generation_cases_selection as selection_service  # noqa: PLC0415 -- canonical selected counts

    records = lifecycle_service.candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage_root)
    by_case = {(row["reservation"]["material_family"], row["reservation"]["case_id"]): row for row in records}
    originals = tuple(batch for batch in campaign.batches if not isinstance(batch.scientific_values.get("replacement_design"), dict))
    by_batch = {
        batch.batch_id: selection_service.candidate_summary(
            [row for row in records if row["reservation"]["batch_id"] == batch.batch_id], target=len(batch.case_indices)
        )
        for batch in originals
    }
    counts = {
        key: sum(summary[key] for summary in by_batch.values())
        for key in (
            "primary",
            "replacement",
            "successful",
            "unpaired",
            "terminal_failed",
            "active",
            "retryable",
            "pending_validation",
            "active_or_retryable",
            "selected",
            "surplus",
            "replacement_deficit",
            "exhausted",
        )
    }
    windows = {batch.batch_name: _persisted_time_window(batch, storage_root=storage_root) for batch in campaign.batches}
    policy = lifecycle_service.replacement_policy(campaign.profile.id, campaign.source_name, storage_root=storage_root, records=records)
    binding = _execution_binding(manifest)
    cap = _admission_cap(binding["submission_config"], campaign, policy)
    return {
        "campaign_run_id": run_id,
        "campaign_state": manifest["state"],
        "campaign_name": campaign.campaign_name,
        "source_name": campaign.source_name,
        "campaign_purpose": campaign.campaign_purpose,
        "root_seed": campaign.root_seed,
        "git_commit": binding["git_commit"],
        "execution_config_digest": binding["execution_config_digest"],
        # The active submission config as recorded (a null cap is derived); ``admission`` holds the effective cap.
        "submission_config": binding["submission_config"],
        "admission": {"count": len(_fresh_admission_case_keys(manifest)), "maximum": cap},
        "counts": counts,
        "batches": by_batch,
        "replacement_policy": policy,
        "success_rate_stop": _success_rate_stop(run_id, policy, by_batch),
        "admission_cap_stop": _admission_cap_stop(manifest, campaign, records, policy, cap),
        "point_list_stop": _point_list_stop(manifest, campaign, records),
        "cases": [
            {
                **_public_task_view(view, None),
                **_candidate_lineage(by_case.get((view["material"], view["case_id"]))),  # carries the recorded terminal_decision
                **windows[view["batch_name"]],
            }
            for view in task_views
        ],
        "pending_jobs": pending_jobs,
        "running_jobs": running_jobs,
        "slurm_job_ids": list(manifest["slurm_job_ids"]),
        "node_jobs": node_jobs,
        "open_node_jobs": sum(job["open"] for job in node_jobs),
        "node_job_intent": manifest["node_job_intent"],
        "suggested_next_command": (
            f"./scripts/generation status {run_id}"
            if campaign.authored_value is not None
            else f"./scripts/generation run {manifest['campaign_config']}"
        ),
    }


def _dispatch_evidence_fields(dispatch: dispatch_identity.CaseDispatch) -> dict[str, Any]:
    """Return the dispatch identity every worker-side evidence record of one case step carries."""
    return {
        "dispatch_key": dispatch.dispatch_key,
        "slurm_job_id": dispatch.allocation_id,
        "slurm_step_id": dispatch.step_id,
        "submission_index": dispatch.submission_index,
    }


def _bound_dispatch(
    run_id: str,
    dispatch: dispatch_identity.CaseDispatch,
    batch_name: str,
    case_index: int,
    *,
    storage_root: Path | str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind the running step to its dispatch record, waiting for the record to become visible on this node.

    The feeder records the dispatch before its ticket, but the run record can reach this node over a shared file system
    a little later, so it is read again for a bounded time before the step fails closed.
    """
    deadline = monotonic() + _DISPATCH_BINDING_WAIT_SECONDS
    while True:
        manifest = campaign_evidence.load_campaign_run(run_id, storage_root=storage_root)
        records = [record for record in manifest["submissions"] if record["submission_index"] == dispatch.submission_index]
        if len(records) == 1 and records[0]["status"] == "dispatched":
            record = records[0]
            expected_attempt = os.environ.get(_ATTEMPT_INDEX_ENVIRONMENT)
            if (
                record["job_id"] != dispatch.allocation_id
                or record["case"]["batch_name"] != batch_name
                or record["case"]["case_index"] != case_index
                or expected_attempt != str(record["attempt_index"])
            ):
                message = "Current Slurm step is not bound to this exact campaign case."
                raise RuntimeError(message)
            return manifest, record
        if monotonic() >= deadline:
            message = f"Dispatch {dispatch.dispatch_key} has no live record in the campaign run after {_DISPATCH_BINDING_WAIT_SECONDS:.0f} s."
            raise RuntimeError(message)
        sleep(_DISPATCH_BINDING_POLL_SECONDS)


def _record_success_decision(
    campaign: config_service.CampaignConfig,
    task: cluster_service.CampaignTask,
    *,
    resources: Mapping[str, Any] | None,
    storage_root: Path | str | None,
) -> Path:
    """Commit the success decision of one validly published case from its re-validated publication evidence."""
    from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- campaign case evidence boundary

    batch = campaign.batch(task.batch_name)
    provenance = batch_runtime.validate_completed_case(batch, task.case_index, storage_root=storage_root, validation_depth="routine")
    reference = input_service.admit_persisted_input_case(
        batch, task.case_index, str(provenance["input_generation_id"]), storage_root=storage_root, validation_depth="evidence"
    )
    case_payload = reference.case_payload()
    storage = common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
    artifact = batch_runtime.processed_case_directory(batch, task.case_index, storage_root=storage) / common.paths.GENERATION_RESULT_HDF5_FILENAME
    input_manifest = (
        common.paths.resolve_generation_batch_metadata_directory(batch.batch_storage_name, storage_root=storage) / "input_generation_manifest.json"
    )
    return lifecycle_service.decide_candidate(
        campaign.profile.id,
        campaign.source_name,
        batch.material_family,
        task.case_id,
        outcome="successful",
        stage="publication",
        failure_class=None,
        reason_code=None,
        detail="Validated canonical case publication",
        case_input_id=str(provenance["case_input_id"]),
        simulation_case_id=str(provenance["simulation_case_id"]),
        case_hdf5_relative=artifact.relative_to(storage).as_posix(),
        case_hdf5_sha256=str(provenance["artifacts"][common.paths.GENERATION_RESULT_HDF5_FILENAME]["sha256"]),
        evidence={
            "input_manifest_relative": input_manifest.relative_to(storage).as_posix(),
            "parameters": case_payload["sampled_values"],
            "fields": case_payload["spatial_diagnostics"],
            "schedules": case_payload.get("schedule_diagnostics"),
            "diagnostics": provenance.get("validation"),
            "source_provenance": provenance,
            "resources": None if resources is None else dict(resources),
        },
        storage_root=storage_root,
    )


def run_campaign_case_job(
    run_id: str,
    batch_name: str,
    case_index: int,
    *,
    storage_root: Path | str | None,
    work_root: Path | str | None,
) -> batch_runtime.CaseRunOutcome:
    """Execute the exact campaign case bound to the current Slurm step through its dispatch record."""
    dispatch = dispatch_identity.current_case_dispatch()
    if dispatch is None:
        message = "Campaign case execution requires the dispatch environment of its ticket."
        raise RuntimeError(message)
    manifest, dispatch_record = _bound_dispatch(run_id, dispatch, batch_name, case_index, storage_root=storage_root)
    binding = _execution_binding(manifest, submission_index=int(dispatch_record["submission_index"]))
    _require_admitted_source(binding)
    campaign = campaign_evidence.campaign_from_manifest(manifest)
    if "execution_values" in binding:
        from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- exact worker execution binding

        campaign = lifecycle_service.campaign_with_execution(campaign, binding["execution_values"])
    task = cluster_service.require_campaign_task(
        campaign,
        batch_name=batch_name,
        case_index=case_index,
    )
    cores = int(binding["submission_config"]["cores_per_case"])
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated is None or not allocated.isdigit() or int(allocated) != cores:
        message = f"Campaign case allocation must equal {cores} cores, got {allocated!r}."
        raise RuntimeError(message)
    if dispatch_record["case"] != _task_payload(task):
        message = "Current Slurm step is not bound to this exact campaign case."
        raise RuntimeError(message)
    batch = campaign.batch(task.batch_name)
    persisted_inputs = _persisted_input_sources(manifest)
    selected_input = persisted_inputs.get(task.batch_name)
    if selected_input is None:
        input_references = input_service.admit_configured_input_references(
            batch, storage_root=storage_root, validation_depth="evidence", git_commit=str(binding["git_commit"])
        )
    else:
        input_references = input_service.admit_configured_input_references(
            batch,
            storage_root=storage_root,
            validation_depth="evidence",
            git_commit=str(manifest["git_commit"]),
            input_generation_id=str(selected_input["input_generation_id"]),
            input_source_git_commit=str(selected_input["source_git_commit"]),
        )
    try:
        return cluster_service.run_campaign_case(
            campaign,
            task,
            cores_per_case=cores,
            scheduler_kind="slurm",
            storage_root=storage_root,
            work_root=work_root,
            input_references=input_references,
        )
    except batch_runtime.CaseInterruptedError:
        raise  # No failed attempt: the runtime attempt and the interruption receipt are its evidence, and a continuation runs the case again.
    except Exception as error:
        from src.generation import generation_campaign_lifecycle as lifecycle_service  # noqa: PLC0415 -- campaign case evidence boundary

        attempts = [
            row
            for row in lifecycle_service.candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage_root)
            if row["reservation"]["material_family"] == batch.material_family and row["reservation"]["case_id"] == task.case_id
        ]
        if len(attempts) != 1:
            message = "Campaign candidate reservation is missing during failed case reconciliation."
            raise RuntimeError(message) from error
        failure_stage = str(getattr(error, "failure_stage", "controller"))
        failure_class = (
            "solver"
            if failure_stage == "solver"
            else "validation"
            if failure_stage in {"exports", "conversion"}
            else "publication"
            if failure_stage == "publication"
            else "controller"
        )
        # A solver attempt records how the runtime classified the stop, a typed conversion rejection its reason and numbers;
        # the exception type stays in the evidence.
        solver_reason = getattr(error, "runtime_reason", None) or lifecycle_service.UNCLASSIFIED_SOLVER_REASON
        validation_reason = getattr(error, "validation_reason", None) if failure_class == "validation" else None
        evidence = {**_dispatch_evidence_fields(dispatch), "exception_type": type(error).__name__}
        if validation_reason is not None:
            evidence[validation_reason] = getattr(error, "validation_evidence", None)
        lifecycle_service.record_candidate_attempt(
            campaign.profile.id,
            campaign.source_name,
            batch.material_family,
            task.case_id,
            attempt_index=len(attempts[0]["attempts"]) + 1,
            stage=failure_stage,
            failure_class=failure_class,
            reason_code=solver_reason if failure_class == "solver" else validation_reason or type(error).__name__,
            retryable=failure_class in {"controller", "publication"},
            detail=str(error) or type(error).__name__,
            evidence=evidence,
            storage_root=storage_root,
        )
        raise
