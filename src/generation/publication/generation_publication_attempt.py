"""Publish and load durable unsuccessful Generation attempt evidence.

Responsibilities:
  - Derive the retained artifact inventory of one failed attempt from its retention policy
  - Atomically publish hash-inventoried attempt receipts and their retained payload
  - Record the Slurm allocation, step, and campaign submission index that produced each attempt
  - Load attempt receipts by schema and identity

Design principles:
  - Attempt paths are operational locators and never scientific identities
  - Failed work follows the resolved full or compact retention contract, whatever its failure stage
  - Compact retention bounds long logs but keeps each one complete as a gzip sibling
  - The audit is appended beside the original attempt receipt, which is never rewritten

This module does NOT:
  - Execute COMSOL, derive campaign terminality, or publish processed cases
  - Duplicate canonical sampled parameters from raw case evidence
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from src import common
from src.generation.cases import generation_cases_input as input_service
from src.generation.contracts import generation_contracts_source as source_service
from src.generation.runtime import generation_runtime_dispatch_identity as dispatch_identity

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.generation.cases.generation_cases_config import GenerationConfig
    from src.generation.validation.generation_validation_policy import DiagnosticRecord

ATTEMPT_SCHEMA_KIND: Final = "generation_case_attempt_v2"
_RUN_DIRECTORY: Final = re.compile(r"run_([0-9]{4,})\Z")
_SMALL_RUNTIME_PATHS: Final = (
    Path("runtime/stdout.log"),
    Path("runtime/stderr.log"),
    Path("runtime/timing.json"),
    Path("runtime/execution_provenance.json"),
    Path("runtime/processing_provenance.json"),
    Path("runtime/status.json"),
    Path("runtime/stop.json"),
    Path("runtime/solver_steps.csv"),
)
_MAX_RETAINED_RUNTIME_LOG_BYTES: Final = 1024 * 1024
_BOUNDED_RUNTIME_LOG_PATHS: Final = frozenset(
    {
        Path("runtime/stdout.log"),
        Path("runtime/stderr.log"),
    }
)
_LARGE_MODEL_PATHS: Final = (Path("model.mph"), Path("solved.mph"))
AttemptCaseState = Literal[
    "failed",
    "timed_out",
    "cancelled",
    "interrupted",
    "exports_failed",
    "conversion_failed",
    "publication_failed",
]


@dataclass(frozen=True, slots=True)
class AttemptEvidence:
    """One loaded attempt receipt and its durable directory."""

    directory: Path
    receipt_path: Path
    payload: dict[str, Any]


def _utc_now() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC).isoformat()


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    """Load one JSON object with a path-rich error."""
    if not path.is_file():
        message = f"{label} is missing: {path}"
        raise FileNotFoundError(message)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        message = f"{label} is unreadable: {path}: {error}"
        raise ValueError(message) from error
    if not isinstance(value, dict):
        message = f"{label} must contain a JSON object: {path}"
        raise TypeError(message)
    return value


def attempt_run_directories(attempts_directory: Path) -> tuple[Path, ...]:
    """List the retained failure bundles ``run_NNNN`` of one case in attempt order."""
    if not attempts_directory.is_dir():
        return ()
    runs = [
        (int(match.group(1)), entry)
        for entry in attempts_directory.iterdir()
        if entry.is_dir() and (match := _RUN_DIRECTORY.fullmatch(entry.name)) is not None
    ]
    return tuple(entry for _index, entry in sorted(runs, key=lambda item: item[0]))


def _run_index(run_directory: Path) -> int:
    """Return the attempt index that names one failure bundle."""
    return int(run_directory.name.removeprefix("run_"))


def _export_paths(
    config: GenerationConfig,
    work_directory: Path,
) -> tuple[Path, ...]:
    """Return the configured exports present in one case workspace."""
    contract = config.scientific_values["output_contract"]
    export_root = work_directory / contract["exports_root"]
    sources = (source for export in contract["exports"] for source in sorted(export_root.glob(export["pattern"])) if source.is_file())
    return tuple(dict.fromkeys(source.relative_to(work_directory) for source in sources))


def _retention_paths(
    config: GenerationConfig,
    *,
    work_directory: Path | None,
) -> tuple[str, tuple[Path, ...], list[str]]:
    """Derive the retained and the omitted artifact paths of one failed attempt, whatever its failure stage."""
    policy = str(config.execution_values["retention_policy"])
    if work_directory is None:
        return policy, (), ["case_workspace"]
    small = [relative for relative in _SMALL_RUNTIME_PATHS if (work_directory / relative).is_file()]
    large = [relative for relative in (*_LARGE_MODEL_PATHS, Path("runtime/case.h5")) if (work_directory / relative).is_file()]
    large.extend(_export_paths(config, work_directory))
    if policy == "full":
        return policy, (*small, *large), []
    return policy, tuple(small), sorted(relative.as_posix() for relative in large)


def derive_stage_states(
    case_state: AttemptCaseState,
    failure_stage: str,
) -> dict[str, str]:
    """Return precise persisted pipeline states for one unsuccessful attempt."""
    states = {
        "solver_state": "not_started",
        "exports_state": "not_started",
        "conversion_state": "not_started",
        "diagnostics_state": "not_started",
        "publication_state": "not_started",
    }
    if failure_stage == "input":
        return states
    if failure_stage == "solver":
        states["solver_state"] = case_state
        return states
    states["solver_state"] = "succeeded"
    if failure_stage == "exports":
        states["exports_state"] = "failed"
        return states
    states["exports_state"] = "succeeded"
    if failure_stage == "conversion":
        states["conversion_state"] = "failed"
        return states
    states["conversion_state"] = "succeeded"
    states["diagnostics_state"] = "complete"
    states["publication_state"] = "failed"
    return states


def _copy_retained_file(
    source: Path,
    destination: Path,
    *,
    relative: Path,
    full_retention: bool,
) -> tuple[Path, ...]:
    """Copy an artifact; under compact retention a long log keeps a bounded copy plus its complete gzip copy.

    The bounded copy keeps the retained log path; the ``.gz`` sibling retains the
    complete log as diagnostic evidence.
    """
    maximum = _MAX_RETAINED_RUNTIME_LOG_BYTES
    if full_retention or relative not in _BOUNDED_RUNTIME_LOG_PATHS or source.stat().st_size <= maximum:
        shutil.copy2(source, destination)
        return (destination,)
    marker = b"\n... retained log middle omitted ...\n"
    payload_bytes = maximum - len(marker)
    head_bytes = payload_bytes // 2
    tail_bytes = payload_bytes - head_bytes
    with source.open("rb") as stream:
        head = stream.read(head_bytes)
        stream.seek(-tail_bytes, os.SEEK_END)
        tail = stream.read(tail_bytes)
    destination.write_bytes(head + marker + tail)
    shutil.copystat(source, destination)
    complete = destination.with_name(f"{destination.name}.gz")
    with source.open("rb") as stream, gzip.open(complete, "wb") as compressed:
        shutil.copyfileobj(stream, compressed)
    return (destination, complete)


def _copy_retained(
    work_directory: Path,
    staging: Path,
    paths: Sequence[Path],
    *,
    full_retention: bool,
) -> dict[str, dict[str, Any]]:
    """Copy and hash one exact retained inventory beneath staging."""
    inventory: dict[str, dict[str, Any]] = {}
    for relative in paths:
        source = work_directory / relative
        if not source.is_file():
            continue
        destination = staging / "payload" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        for produced in _copy_retained_file(source, destination, relative=relative, full_retention=full_retention):
            inventory[produced.relative_to(staging).as_posix()] = {
                "sha256": common.serialization.file_sha256(produced),
                "size_bytes": produced.stat().st_size,
            }
    return inventory


def _timing_evidence(work_directory: Path | None) -> dict[str, Any]:
    """Return available timing evidence without fabricating missing fields."""
    if work_directory is None:
        return {}
    try:
        return _load_json(work_directory / "runtime/timing.json", label="attempt timing evidence")
    except (FileNotFoundError, TypeError, ValueError):
        return {}


def publish_case_attempt(
    config: GenerationConfig,
    case_index: int,
    *,
    campaign_run_id: str,
    case_state: AttemptCaseState,
    failure_stage: str,
    reason: str,
    solver_git_commit: str,
    processing_git_commit: str,
    work_directory: Path | None,
    storage_root: Path | str,
    worker_slot: int,
    scheduler_kind: str,
    allocated_node: str | None,
    exit_code: int | None,
    timed_out: bool,
    solver_metrics: Mapping[str, Any] | None = None,
    quality_flags: Sequence[DiagnosticRecord] = (),
) -> AttemptEvidence:
    """Atomically publish one unsuccessful attempt bundle under the next free index; the rename never replaces an existing bundle."""
    storage = common.paths.get_storage_root(storage_root=storage_root).resolve()
    case_id = config.case_id(case_index)
    runs = attempt_run_directories(common.paths.resolve_generation_attempts_directory(config.batch_storage_name, case_id, storage_root=storage))
    index = _run_index(runs[-1]) + 1 if runs else 1
    target = common.paths.resolve_generation_attempt_run_directory(
        config.batch_storage_name,
        case_id,
        index,
        storage_root=storage,
    )
    reference = input_service.admit_configured_input_case(config, case_index, storage_root=storage)
    case_payload = reference.case_payload()
    dispatch = dispatch_identity.current_case_dispatch()
    policy, retained_paths, omitted = _retention_paths(config, work_directory=work_directory)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        inventory = (
            {}
            if work_directory is None
            else _copy_retained(
                work_directory,
                staging,
                retained_paths,
                full_retention=policy == "full",
            )
        )
        timing = _timing_evidence(work_directory)
        metrics = dict(solver_metrics or {})
        unexpectedly_missing = [f"payload/{relative.as_posix()}" for relative in retained_paths if f"payload/{relative.as_posix()}" not in inventory]
        receipt = {
            "schema_kind": ATTEMPT_SCHEMA_KIND,
            "campaign_run_id": campaign_run_id,
            "campaign_purpose": str(config.scientific_values["campaign_purpose"]),
            "batch_storage_name": config.batch_storage_name,
            "batch_id": config.batch_id,
            "batch_identity": config.batch_identity,
            "input_generation_id": reference.source_id,
            "case_id": case_id,
            "case_index": case_index,
            "case_input_id": case_payload["case_input_id"],
            "simulation_case_id": case_payload["simulation_case_id"],
            "attempt_index": index,
            "case_state": case_state,
            **derive_stage_states(case_state, failure_stage),
            "failure_stage": failure_stage,
            "reason": reason,
            "solver_git_commit": solver_git_commit,
            "processing_git_commit": processing_git_commit,
            "solver_execution_provenance": "payload/runtime/execution_provenance.json",
            "processing_provenance": "payload/runtime/processing_provenance.json",
            "template": {
                "relative_path": config.template_relative_path,
                "sha256": config.template_sha256,
            },
            "scientific_config_digest": config.scientific_config_digest,
            "export_contract_sha256": common.serialization.canonical_json_sha256(config.scientific_values["output_contract"]),
            "canonical_raw_case": reference.case_directory.resolve().relative_to(storage).as_posix(),
            "input_files": case_payload["input_files"],
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": None if dispatch is None else dispatch.step_id,
            "submission_index": None if dispatch is None else dispatch.submission_index,
            "job_name": os.environ.get("SLURM_JOB_NAME"),
            "node": allocated_node,
            "allocated_cores": os.environ.get("SLURM_CPUS_PER_TASK"),
            "worker_slot": worker_slot,
            "scheduler_kind": scheduler_kind,
            "started_at": timing.get("started_at"),
            "ended_at": timing.get("ended_at") or _utc_now(),
            "elapsed_seconds": timing.get("runtime_s"),
            "final_simulation_time": metrics.get("simulated_time_seconds"),
            "last_accepted_step_size": metrics.get("step_size_seconds"),
            "Tfail": metrics.get("time_failures"),
            "NLfail": metrics.get("nonlinear_failures"),
            "process_exit_code": exit_code,
            "timed_out": timed_out,
            "retention_policy": policy,
            "retained_inventory": inventory,
            "intentionally_omitted_artifacts": omitted,
            "unexpectedly_missing_artifacts": unexpectedly_missing,
            "quality_flags": [dict(record) for record in quality_flags],
            "recorded_at": _utc_now(),
        }
        common.serialization.atomic_write_json(staging / "attempt.json", receipt)
        source_service.validate_admitted_source_before_publication()
        staging.replace(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return AttemptEvidence(directory=target, receipt_path=target / "attempt.json", payload=receipt)


def _nonempty_text(value: Any) -> bool:
    """Return whether one receipt value is non-empty text without controls."""
    return isinstance(value, str) and bool(value) and not any(character in value for character in "\r\n\t")


def load_attempt(directory: Path | str) -> AttemptEvidence:
    """Load one attempt receipt after checking its schema and that it belongs to its case and attempt directory."""
    root = Path(directory)
    receipt_path = root / "attempt.json"
    payload = _load_json(receipt_path, label="attempt receipt")
    if payload.get("schema_kind") != ATTEMPT_SCHEMA_KIND:
        message = f"Attempt receipt schema {payload.get('schema_kind')!r} is not the current {ATTEMPT_SCHEMA_KIND!r}: {receipt_path}"
        raise ValueError(message)
    case_directory = common.paths.locate_generation_attempt_case_directory(root)
    if payload["case_id"] != case_directory.name or payload["attempt_index"] != _run_index(root):
        message = f"Attempt receipt names another case or attempt than its directory: {receipt_path}"
        raise ValueError(message)
    return AttemptEvidence(directory=root, receipt_path=receipt_path, payload=payload)


def latest_case_attempt(
    config: GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str,
) -> AttemptEvidence | None:
    """Return the newest failure bundle of one exact campaign case."""
    runs = attempt_run_directories(
        common.paths.resolve_generation_attempts_directory(
            config.batch_storage_name,
            config.case_id(case_index),
            storage_root=storage_root,
        )
    )
    return load_attempt(runs[-1]) if runs else None
