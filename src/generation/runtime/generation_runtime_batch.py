"""Run, admit, and atomically publish isolated profile-qualified COMSOL cases.

Responsibilities:
  - Execute safe one-node COMSOL commands and retain complete runtime evidence
  - Classify a solve the runtime stopped as stalled, timed_out, or solver_error, with a human detail of its progress
  - Collect explicit raw adapters and convert them to canonical case.h5
  - Carry a typed conversion rejection (negative_water_state, transient_early_end, transient_final_status_out_of_range,
    transient_target_disagreement) with its numbers on the case failure
  - Publish non-authoritative case phases without changing solver outcomes
  - Relaunch COMSOL while no licence seat is free, up to the configured wait
  - Publish cases and admit published ones

Design principles:
  - Scientific configuration and execution provenance are physically separate
  - Successful CSV and solved-model retention is explicit and off by default
  - Failed scratch is removed only after policy-bound durable evidence is complete
  - The stall rule applies only to a profile with a time horizon: a stationary solve reports no simulated time, so only the timeout bounds it

This module does NOT:
  - Modify COMSOL templates or infer internal tags, expressions, or signs
  - Publish a parallel canonical CSV learning view

Notes:
  Case completion:
    - A staged raw or processed case writes hash-bound `provenance.json` before `_SUCCESS`; the marker binds the provenance digest, whose document
      holds the artifact inventory used for admission.
    - `run_case` integrity-skips an already valid completion; otherwise it prepares, executes and publishes the case. The publication, the
      failure evidence or the record of an exhausted licence wait precedes the scratch cleanup, whose failure is only logged.
    - Processed admission requires a success's exact per-case QA record in `status.json`.

"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from src import common
from src.generation.cases import generation_cases_admission as admission_service
from src.generation.cases import generation_cases_case as case_service
from src.generation.cases import generation_cases_config as config_contract
from src.generation.cases import generation_cases_input as input_service
from src.generation.contracts import generation_contracts_materials as materials
from src.generation.contracts import generation_contracts_profiles as profiles
from src.generation.contracts import generation_contracts_source as source_service
from src.generation.contracts import generation_contracts_templates as templates
from src.generation.publication import generation_publication_attempt as attempt_service
from src.generation.publication import generation_publication_storage as storage_service

from . import generation_runtime_comsol as comsol_service
from . import generation_runtime_comsol_timing as comsol_timing
from . import generation_runtime_dispatch_identity as dispatch_identity
from . import generation_runtime_license as license_service
from . import generation_runtime_progress as progress_service
from . import generation_runtime_stop as stop_service
from . import generation_runtime_workspace as workspace_service
from .generation_runtime_preparation import CasePreparationError, PreparedCase, prepare_case_work_directory

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from src.generation.validation.generation_validation_policy import DiagnosticRecord

# The stall rule needs minutes-scale freshness; rereading the solver stdout every poll would only cost I/O.
_STALL_PROBE_REFRESH_SECONDS: Final = 15.0
_CASE_PUBLICATION_SCHEMA_KIND: Final = "simulation_case_publication"
_CASE_SUCCESS_SCHEMA_KIND: Final = "simulation_case_success"
_EXECUTION_PROVENANCE_SCHEMA_KIND: Final = "simulation_execution_provenance_v2"
_CASE_ID_PATTERN: Final = re.compile(r"case_[0-9]{4,}")
_SHA256_PATTERN: Final = re.compile(r"[0-9a-f]{64}")
_MAX_RETAINED_SOLVER_LOG_BYTES: Final = 1024 * 1024
_CHECKOUT_TERMINATION_WAIT_SECONDS: Final = 5.0
ValidationDepth = Literal["routine", "full"]
_CASE_PUBLICATION_KEYS: Final = frozenset(
    {
        "schema_kind",
        "stage",
        "simulation_profile",
        "batch_id",
        "batch_identity",
        "case_id",
        "case_input_id",
        "simulation_case_id",
        "material_family",
        "git_commit",
        "input_generation_id",
        "template_sha256",
        "scientific_config_digest",
        "export_contract_sha256",
        "available_learning_views",
        "airflow_source",
        "retention_policy",
        "artifacts",
    }
)
_CASE_SUCCESS_KEYS: Final = frozenset(
    {
        "schema_kind",
        "stage",
        "batch_id",
        "case_id",
        "case_input_id",
        "simulation_case_id",
        "provenance_sha256",
    }
)
CASE_FAILURE_SCHEMA_KIND = "simulation_case_failure"
_FAILURE_STAGES = frozenset({"input", "solver", "exports", "conversion", "publication"})
# How the runtime itself classified a solve it ended: its stall rule, its timeout, or a non-zero COMSOL exit.
RuntimeFailureReason = Literal["stalled", "timed_out", "solver_error"]
# A launcher shell reports death by signal N as exit status 128 + N; a direct child reports -N.
_SHELL_SIGNAL_EXIT_BASE = 128  # a launcher shell reports a death by signal n as 128 + n


class CaseExecutionError(RuntimeError):
    """Report one failed case with structured execution evidence and, when the runtime or the conversion classified it, its reason."""

    def __init__(
        self,
        message: str,
        *,
        work_directory: Path,
        command: tuple[str, ...] = (),
        exit_code: int | None = None,
        timed_out: bool = False,
        missing_or_invalid_artifacts: tuple[str, ...] = (),
        failure_stage: str = "solver",
        runtime_reason: RuntimeFailureReason | None = None,
        validation_reason: str | None = None,
        validation_evidence: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize one structured case-execution failure."""
        super().__init__(message)
        self.work_directory = work_directory
        self.command = command
        self.cwd = work_directory
        self.exit_code = exit_code
        self.timed_out = timed_out
        self.missing_or_invalid_artifacts = missing_or_invalid_artifacts
        if failure_stage not in _FAILURE_STAGES:
            message = f"Unsupported case failure stage: {failure_stage!r}"
            raise ValueError(message)
        self.failure_stage = failure_stage
        self.runtime_reason = runtime_reason
        # A typed conversion rejection (its reason code and JSON-ready numbers) that the campaign records and decides.
        self.validation_reason = validation_reason
        self.validation_evidence = None if validation_evidence is None else dict(validation_evidence)


class CaseInterruptedError(InterruptedError):
    """Report cooperative campaign cancellation with solver evidence."""

    def __init__(
        self,
        message: str,
        *,
        work_directory: Path,
        command: tuple[str, ...],
        exit_code: int | None,
    ) -> None:
        """Initialize one structured cancellation error."""
        super().__init__(message)
        self.work_directory = work_directory
        self.cwd = work_directory
        self.command = command
        self.exit_code = exit_code
        self.timed_out = False
        self.missing_or_invalid_artifacts: tuple[str, ...] = ()
        self.failure_stage = "solver"


_ACTIVE_SOLVER_LOCK = threading.Lock()
_ACTIVE_SOLVERS: dict[int, subprocess.Popen[str]] = {}
_RUNTIME_CANCELLATION = threading.Event()


def reset_runtime_cancellation() -> None:
    """Clear cooperative cancellation before one campaign worker starts."""
    with _ACTIVE_SOLVER_LOCK:
        if _ACTIVE_SOLVERS:
            message = "Cannot reset runtime cancellation while solvers remain active."
            raise RuntimeError(message)
        _RUNTIME_CANCELLATION.clear()


def runtime_cancellation_requested() -> bool:
    """Return whether the current campaign worker received cancellation."""
    return _RUNTIME_CANCELLATION.is_set()


def _signal_solver_termination(process: subprocess.Popen[str]) -> None:
    """Best-effort TERM one solver-owned process group."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return


def request_runtime_cancellation() -> None:
    """Request a controlled stop for each current or subsequently launched solver."""
    _RUNTIME_CANCELLATION.set()


def _register_solver(process: subprocess.Popen[str]) -> None:
    """Register one solver before its stop controller begins polling."""
    with _ACTIVE_SOLVER_LOCK:
        _ACTIVE_SOLVERS[process.pid] = process


def _unregister_solver(process: subprocess.Popen[str]) -> None:
    """Remove one completed or terminated solver from cancellation tracking."""
    with _ACTIVE_SOLVER_LOCK:
        _ACTIVE_SOLVERS.pop(process.pid, None)


def _terminate_solver_and_wait(process: subprocess.Popen[str]) -> int:
    """TERM then KILL one solver group within two bounded waits."""
    _signal_solver_termination(process)
    try:
        return process.wait(timeout=_CHECKOUT_TERMINATION_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    try:
        return process.wait(timeout=_CHECKOUT_TERMINATION_WAIT_SECONDS)
    except subprocess.TimeoutExpired as error:
        message = f"Owned COMSOL process did not exit after bounded TERM and KILL waits: pid={process.pid}"
        raise RuntimeError(message) from error


def _create_runtime_progress_reporter(*, scheduler_kind: str, storage_root: Path) -> progress_service.RuntimeProgressReporter | None:
    """Return the progress reporter of a campaign dispatch; a case outside a campaign has none."""
    dispatch = dispatch_identity.current_case_dispatch() if scheduler_kind == "slurm" else None
    if dispatch is None:
        return None
    run_id = common.paths.validate_logical_name(os.environ.get(dispatch_identity.CAMPAIGN_RUN_ID_ENVIRONMENT), label="campaign_run_id")
    return progress_service.RuntimeProgressReporter(run_id, dispatch.dispatch_key, storage_root=storage_root)


def _update_runtime_progress(
    reporter: progress_service.RuntimeProgressReporter | None,
    *,
    phase: str,
    terminal: bool = False,
    force: bool = False,
) -> None:
    """Best-effort publish one observational phase or solver snapshot."""
    if reporter is not None:
        reporter.update(phase=phase, terminal=terminal, force=force)


@dataclass(frozen=True, slots=True)
class CollectedExport:
    """One validated raw export adapter and its exact-byte identity."""

    source_path: Path
    relative_path: Path
    role: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """One successful COMSOL process and validated canonical conversion."""

    prepared: PreparedCase
    command: tuple[str, ...]
    timing: dict[str, Any]
    exports: tuple[CollectedExport, ...]
    canonical_case: storage_service.CanonicalCase
    solver_log: Path
    solved_model: Path | None
    execution_provenance: Path
    processing_provenance: Path


@dataclass(frozen=True, slots=True)
class CaseRunOutcome:
    """One skipped or newly published completed case."""

    status: str
    case_id: str
    processed_directory: Path
    work_directory: Path | None


@dataclass(frozen=True, slots=True)
class ArtifactEvidence:
    """Describe one hash-validated file in a terminal case publication."""

    relative_path: str
    path: Path
    sha256: str
    size_bytes: int

    def as_dict(self) -> dict[str, Any]:
        """Return the persisted artifact-identity representation."""
        return {"sha256": self.sha256, "size_bytes": self.size_bytes}


@dataclass(frozen=True, slots=True)
class TerminalCaseEvidence:
    """Describe one admitted terminal case with optional retained raw evidence."""

    case_index: int
    case_id: str
    material_family: str
    case_input_id: str
    simulation_case_id: str
    success_sha256: str
    provenance_sha256: str
    case_hdf5_sha256: str
    raw_directory: Path | None
    processed_directory: Path
    hdf5_path: Path
    raw_artifacts: tuple[ArtifactEvidence, ...]
    processed_artifacts: tuple[ArtifactEvidence, ...]
    _case_metadata_json: str

    def metadata_payload(self) -> dict[str, Any]:
        """Return an independent mutable copy of canonical case metadata."""
        value = json.loads(self._case_metadata_json)
        if not isinstance(value, dict):
            msg = f"Admitted metadata for {self.case_id!r} is no longer an object."
            raise TypeError(msg)
        return value

    def artifact_evidence(
        self,
        stage: str,
        relative_path: str,
    ) -> ArtifactEvidence:
        """Return identity-bound artifact evidence with cheap size admission."""
        if stage == "raw":
            artifacts = self.raw_artifacts
        elif stage == "processed":
            artifacts = self.processed_artifacts
        else:
            message = f"Unsupported terminal publication stage: {stage!r}."
            raise ValueError(message)
        matches = tuple(item for item in artifacts if item.relative_path == relative_path)
        if len(matches) != 1:
            message = f"Terminal case {self.case_id!r} has no unique {stage} artifact {relative_path!r}."
            raise ValueError(message)
        artifact = matches[0]
        if not artifact.path.is_file() or artifact.path.is_symlink() or artifact.path.stat().st_size != artifact.size_bytes:
            message = f"Admitted terminal artifact is missing, unsafe, or changed size: {artifact.path}"
            raise RuntimeError(message)
        return artifact

    def artifact(self, stage: str, relative_path: str) -> ArtifactEvidence:
        """Fully rehash and return one admitted artifact."""
        artifact = self.artifact_evidence(stage, relative_path)
        if common.serialization.file_sha256(artifact.path) != artifact.sha256:
            message = f"Admitted terminal artifact changed after admission: {artifact.path}"
            raise RuntimeError(message)
        return artifact


@dataclass(frozen=True, slots=True)
class _PublicationEvidence:
    """Hold internally validated evidence for one publication stage."""

    directory: Path
    stage: str
    case_payload: dict[str, Any]
    provenance: dict[str, Any]
    artifacts: tuple[ArtifactEvidence, ...]


def _utc_now() -> str:
    """Return one timezone-aware UTC timestamp."""
    return datetime.now(UTC).isoformat()


def case_lock_path(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str | None = None,
) -> Path:
    """Return one persistent case-level advisory-lock anchor."""
    return common.paths.resolve_generation_case_lock_path(
        config.batch_storage_name,
        config.case_id(case_index),
        storage_root=storage_root,
    )


def raw_case_directory(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str | None = None,
) -> Path:
    """Return one case's immutable input directory, the raw publication stage."""
    return common.paths.resolve_generation_inputs_directory(
        config.batch_storage_name,
        config.case_id(case_index),
        storage_root=storage_root,
    )


def processed_case_directory(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str | None = None,
) -> Path:
    """Return one case's permanent result directory, the processed publication stage."""
    return common.paths.resolve_generation_result_directory(
        config.batch_storage_name,
        config.case_id(case_index),
        storage_root=storage_root,
    )


def batch_meta_directory(
    config: config_contract.GenerationConfig,
    *,
    storage_root: Path | str | None = None,
) -> Path:
    """Return one batch-owned metadata directory."""
    return common.paths.resolve_generation_batch_metadata_directory(
        config.batch_storage_name,
        storage_root=storage_root,
    )


def initialize_batch_metadata(
    config: config_contract.GenerationConfig,
    *,
    storage_root: Path | str | None = None,
) -> Path:
    """Initialize immutable Source batch science; campaign records own execution."""
    storage = workspace_service.resolve_storage_root(storage_root, create=True)
    directory = batch_meta_directory(config, storage_root=storage)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "resolved_generation_config.json"
    serialized = json.dumps(config.scientific_values, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    if not path.exists():
        return common.serialization.atomic_write_text(path, serialized)
    if path.read_text(encoding="utf-8") != serialized:
        msg = f"Existing resolved scientific generation configuration disagrees with the resolved configuration: {path}"
        raise RuntimeError(msg)
    return path


def _require_executable(command: list[str], *, comsol_executable: str) -> None:
    """Require the launcher and COMSOL executable before process creation."""
    for name in dict.fromkeys((command[0], comsol_executable)):
        candidate = Path(name).expanduser()
        if candidate.parent != Path():
            if not candidate.is_file() or not os.access(candidate, os.X_OK):
                msg = f"Required executable is missing or not executable: {name}"
                raise FileNotFoundError(msg)
        elif shutil.which(name) is None:
            msg = f"Required executable is not available on PATH: {name}"
            raise FileNotFoundError(msg)


def _canonicalize_solved_model(work_directory: Path) -> Path:
    """Require exactly one non-empty solved model and give it its requested name, which COMSOL can extend by a suffix."""
    candidates = sorted(work_directory.glob("solved*.mph"))
    if len(candidates) != 1 or not candidates[0].is_file() or candidates[0].stat().st_size == 0:
        observed = ", ".join(path.name for path in candidates) or "none"
        message = f"COMSOL must produce exactly one non-empty solved*.mph; observed {observed}."
        raise FileNotFoundError(message)
    return candidates[0].rename(work_directory / comsol_service.RETAINED_MODEL_FILENAME)


def collect_exports(
    config: config_contract.GenerationConfig,
    prepared: PreparedCase,
) -> tuple[CollectedExport, ...]:
    """Collect explicit mappings and reject unresolved required roles."""
    root = prepared.exports_directory.resolve()
    collected: dict[Path, CollectedExport] = {}
    for contract in config.scientific_values["output_contract"]["exports"]:
        role = str(contract["role"])
        pattern = contract.get("pattern")
        if not isinstance(pattern, str):
            message = f"Profile mapping for {role!r} has no declared source filename."
            raise TypeError(message)
        matches = sorted(root.glob(pattern))
        files = [candidate for candidate in matches if candidate.is_file() and not candidate.is_symlink()]
        if contract["required"] and not files:
            message = f"Required COMSOL export pattern produced no files: {pattern!r} under {root}"
            raise FileNotFoundError(message)
        if not contract["allow_multiple"] and len(files) > 1:
            message = f"COMSOL export pattern must match at most one file: {pattern!r}"
            raise ValueError(message)
        for candidate in files:
            canonical = candidate.resolve()
            if not canonical.is_relative_to(root):
                message = f"Configured export escapes its case-owned root: {candidate}"
                raise ValueError(message)
            size = canonical.stat().st_size
            if size <= 0:
                message = f"Configured COMSOL export is empty: {canonical}"
                raise ValueError(message)
            relative = canonical.relative_to(root)
            if relative in collected:
                message = f"COMSOL export {relative} matches more than one configured role."
                raise ValueError(message)
            collected[relative] = CollectedExport(
                source_path=canonical,
                relative_path=relative,
                role=role,
                sha256=common.serialization.file_sha256(canonical),
                size_bytes=size,
            )
    if not collected:
        message = f"No configured COMSOL exports were collected from {root}."
        raise FileNotFoundError(message)
    return tuple(
        collected[candidate]
        for candidate in sorted(
            collected,
            key=lambda item: item.as_posix(),
        )
    )


def _bounded_log_text(path: Path, *, maximum_bytes: int) -> str:
    """Return bounded UTF-8 head-and-tail evidence from one runtime log."""
    size = path.stat().st_size
    if size <= maximum_bytes:
        payload = path.read_bytes()
    else:
        half = maximum_bytes // 2
        with path.open("rb") as stream:
            head = stream.read(half)
            stream.seek(-half, os.SEEK_END)
            tail = stream.read(half)
        payload = head + b"\n... retained log middle omitted ...\n" + tail
    return payload.decode("utf-8", errors="replace")


def _solver_log_text(prepared: PreparedCase) -> str:
    """Combine bounded head-and-tail evidence from case-owned solver logs; licence detection reads it, a success retains it."""
    stdout_path = prepared.runtime_directory / "stdout.log"
    stderr_path = prepared.runtime_directory / "stderr.log"
    per_stream = _MAX_RETAINED_SOLVER_LOG_BYTES // 2
    payload = "===== stdout =====\n" + _bounded_log_text(stdout_path, maximum_bytes=per_stream)
    if not payload.endswith("\n"):
        payload += "\n"
    payload += "===== stderr =====\n" + _bounded_log_text(stderr_path, maximum_bytes=per_stream)
    if not payload.endswith("\n"):
        payload += "\n"
    return payload


class _SimulatedTimeProbe:
    """Read one solver stdout incrementally and report its latest simulated time in seconds, at most every few seconds."""

    def __init__(self, stdout_path: Path, *, refresh_seconds: float = _STALL_PROBE_REFRESH_SECONDS) -> None:
        """Bind the probe to one case-owned stdout file without reading it yet."""
        self._path = stdout_path
        self._refresh_seconds = refresh_seconds
        self._offset = 0
        self._trailing = ""
        self._parser = progress_service.ComsolProgressParser()
        self._read_at: float | None = None
        self._latest: float | None = None

    def __call__(self) -> float | None:
        """Return the latest simulated time, reading only the bytes appended since the previous read."""
        now = time.monotonic()
        if self._read_at is not None and now - self._read_at < self._refresh_seconds:
            return self._latest
        self._read_at = now
        try:
            with self._path.open("rb") as stream:
                stream.seek(self._offset)
                appended = stream.read()
        except OSError:
            return self._latest
        self._offset += len(appended)
        lines = (self._trailing + appended.decode("utf-8", errors="replace")).split("\n")
        self._trailing = lines.pop()
        value = self._parser.consume(lines).get("simulated_time_seconds")
        if isinstance(value, (int, float)):
            self._latest = float(value)
        return self._latest


def _horizon_hours(config: config_contract.GenerationConfig) -> float | None:
    """Return the physical horizon in hours of a profile that integrates over time, or ``None`` for a stationary profile (it has no time section)."""
    time_section = config.scientific_values.get("time")
    return None if time_section is None else config_contract.physical_horizon_hours(time_section)


def _stall_stop(config: config_contract.GenerationConfig) -> dict[str, Any] | None:
    """Return the execution's stall rule for a profile with a time horizon; a stationary solve never reports simulated time, so none applies to it."""
    return None if _horizon_hours(config) is None else config.execution_values["runtime"].get("stall_stop")


def _stall_rule(config: config_contract.GenerationConfig, prepared: PreparedCase) -> stop_service.StallRule | None:
    """Build the stall rule over the solver stdout of one prepared case, or ``None`` when the profile or the execution sets none."""
    rule = _stall_stop(config)
    if rule is None:
        return None
    return stop_service.StallRule(
        check_after_seconds=float(rule["check_after_seconds"]),
        minimum_simulated_seconds=float(rule["minimum_simulated_seconds"]),
        simulated_seconds=_SimulatedTimeProbe(prepared.runtime_directory / "stdout.log"),
        # A separate uncached reader, so recording the first minimum time never changes what the stall decision reads.
        observed_simulated_seconds=_SimulatedTimeProbe(prepared.runtime_directory / "stdout.log", refresh_seconds=0.0),
    )


def _stall_progress(config: config_contract.GenerationConfig, stop_result: stop_service.StopResult | None) -> dict[str, float | None] | None:
    """Return the timing record of when the case first reached the stall rule's minimum, or ``None`` when no rule applies to the case."""
    rule = _stall_stop(config)
    if rule is None:
        return None
    return {
        "minimum_simulated_seconds": float(rule["minimum_simulated_seconds"]),
        "reached_after_seconds": None if stop_result is None else stop_result.minimum_simulated_reached_after_seconds,
    }


def _write_solver_step_history(prepared: PreparedCase) -> Path | None:
    """Persist the complete transient time-stepping history of the solver stdout as CSV, if it has one."""
    stdout_path = prepared.runtime_directory / "stdout.log"
    if not stdout_path.is_file() or stdout_path.is_symlink():
        return None
    with stdout_path.open(encoding="utf-8", errors="replace") as stream:
        rows = progress_service.transient_step_history(stream)
    if not rows:
        return None
    lines = [",".join(progress_service.TRANSIENT_STEP_HISTORY_COLUMNS), *(",".join(str(value) for value in row) for row in rows)]
    path = prepared.runtime_directory / "solver_steps.csv"
    common.serialization.atomic_write_text(path, "\n".join(lines) + "\n")
    return path


def _expected_exports_exist(
    config: config_contract.GenerationConfig,
    work_directory: Path,
) -> bool:
    """Return whether every required configured export already exists."""
    export_root = work_directory / str(config.scientific_values["output_contract"]["exports_root"])
    if not export_root.is_dir() or export_root.is_symlink():
        return False
    for contract in config.scientific_values["output_contract"]["exports"]:
        if contract["required"] is not True:
            continue
        pattern = contract.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return False
        matches = tuple(candidate for candidate in export_root.glob(pattern) if candidate.is_file() and not candidate.is_symlink())
        if not matches or (contract["allow_multiple"] is not True and len(matches) != 1):
            return False
    return True


def _execution_provenance(
    config: config_contract.GenerationConfig,
    prepared: PreparedCase,
    *,
    command: list[str],
    cores_per_case: int,
    worker_slot: int,
    scheduler_kind: str,
    allocated_node: str | None,
) -> Path:
    """Persist resolved execution settings separately from scientific provenance."""
    execution_digest = common.serialization.canonical_json_sha256(config.execution_values)
    payload = {
        "schema_kind": _EXECUTION_PROVENANCE_SCHEMA_KIND,
        "case_id": prepared.bundle.case_id,
        "simulation_case_id": prepared.bundle.simulation_case_id,
        "execution_config_digest": execution_digest,
        "git_commit": source_service.required_git_commit(),
        "execution_config": config.execution_values,
        "invocation": {
            "arguments": command,
            "working_directory": str(prepared.work_directory),
            "executable_path": shutil.which(comsol_service.resolve_comsol_executable(config)),
            "requested_cores": cores_per_case,
            "worker_slot": worker_slot,
            "scheduler_kind": scheduler_kind,
            "allocated_node": allocated_node,
            "hostname": socket.gethostname(),
            "python_version": sys.version,
            "configured_modules": list(config.execution_values["runtime"]["module_initialization"]),
            "loaded_modules": os.environ.get("LOADEDMODULES"),
            "scheduler_job_id": os.environ.get("SLURM_JOB_ID"),
            "scheduler_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "scheduler_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "scheduler_step_id": os.environ.get("SLURM_STEP_ID"),
            "scheduler_cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE"),
            "scheduler_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        },
        "result": {
            "state": "starting",
            "exit_code": None,
            "timed_out": False,
            "started_at": None,
            "ended_at": None,
            "runtime_s": None,
        },
    }
    return common.serialization.atomic_write_json(prepared.runtime_directory / "execution_provenance.json", payload)


def _complete_execution_provenance(
    path: Path,
    *,
    state: str,
    exit_code: int | None,
    timed_out: bool,
    started_at: str | None,
    ended_at: str,
    runtime_seconds: float | None,
) -> None:
    """Complete one execution record with the observed process outcome."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        message = f"Execution provenance became malformed before completion: {path}"
        raise TypeError(message)
    payload["result"] = {
        "state": state,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "started_at": started_at,
        "ended_at": ended_at,
        "runtime_s": runtime_seconds,
    }
    common.serialization.atomic_write_json(path, payload)


def _write_processing_provenance(
    config: config_contract.GenerationConfig,
    prepared: PreparedCase,
    *,
    solver_git_commit: str,
) -> Path:
    """Persist distinct solver and postprocessing source provenance."""
    solver_commit = source_service.validate_git_commit(solver_git_commit)
    processing_commit = source_service.required_git_commit()
    payload = {
        "schema_kind": "generation_processing_provenance",
        "case_id": prepared.bundle.case_id,
        "case_input_id": prepared.bundle.case_input_id,
        "simulation_case_id": prepared.bundle.simulation_case_id,
        "mode": "initial",
        "solver_git_commit": solver_commit,
        "processing_git_commit": processing_commit,
        "scientific_config_digest": config.scientific_config_digest,
        "template_sha256": config.template_sha256,
        "recorded_at": _utc_now(),
    }
    return common.serialization.atomic_write_json(
        prepared.runtime_directory / "processing_provenance.json",
        payload,
    )


def _final_solver_metrics_from_directory(work_directory: Path) -> dict[str, Any]:
    """Parse final supported finite solver evidence from an owned directory."""
    stdout_path = work_directory / "runtime" / "stdout.log"
    if not stdout_path.is_file() or stdout_path.is_symlink():
        return {}
    parser = progress_service.ComsolProgressParser()
    state = parser.consume(stdout_path.read_text(encoding="utf-8", errors="replace").splitlines())
    return state if state.get("parser_state") == "available" else {}


def _final_solver_metrics(prepared: PreparedCase) -> dict[str, Any]:
    """Parse final supported finite solver evidence from one prepared case."""
    return _final_solver_metrics_from_directory(prepared.work_directory)


def _runtime_failure_detail(
    config: config_contract.GenerationConfig, prepared: PreparedCase, reason: RuntimeFailureReason | None, solving_seconds: float, *, cause: str = ""
) -> str:
    """Return the human detail of a solve the runtime ended: its reason (none when unclassified), the solver progress it reported, and after how long.

    The progress is the simulated time of the horizon for a case that integrates over time, else the last stationary nonlinear iteration.
    """
    metrics = _final_solver_metrics(prepared)
    simulated = metrics.get("simulated_time_seconds")
    iteration = metrics.get("nonlinear_iteration")
    horizon = _horizon_hours(config)
    if isinstance(simulated, (int, float)):
        reached = f"{simulated / 3600:.2f} h{'' if horizon is None else f' of {horizon:g} h'} simulated"
    elif isinstance(iteration, int):
        reached = f"nonlinear iteration {iteration}"
    else:
        reached = "no progress reported"
    detail = f"{'' if reason is None else f'{reason}: '}{cause}{reached} after {solving_seconds:.0f} s solving"
    if reason != "stalled":
        return detail
    rule = config.execution_values["runtime"]["stall_stop"]
    return f"{detail} (threshold: {float(rule['minimum_simulated_seconds']) / 3600:.3g} h simulated after {float(rule['check_after_seconds']):g} s)"


def _solver_environment(prepared: PreparedCase) -> dict[str, str]:
    """Return the inherited solver environment plus exact case identities."""
    environment = os.environ.copy()
    environment.update(
        {
            "GENERATION_CASE_ID": prepared.bundle.case_id,
            "GENERATION_SIMULATION_PROFILE": prepared.bundle.case_payload["simulation_profile"],
            "GENERATION_WORK_DIRECTORY": str(prepared.work_directory),
        }
    )
    return environment


def _update_license_acquisition_progress(
    reporter: progress_service.RuntimeProgressReporter | None,
    *,
    window_started_monotonic: float,
    window_limit_seconds: float,
    checkout_attempt_count: int,
    last_result: str | None,
    force: bool = False,
) -> None:
    """Best-effort publish the current licence-wait progress."""
    if reporter is not None:
        reporter.update_license_acquisition(
            window_seconds=time.monotonic() - window_started_monotonic,
            window_limit_seconds=window_limit_seconds,
            checkout_attempt_count=checkout_attempt_count,
            last_result=last_result,
            force=force,
        )


def _captured_startup_text(prepared: PreparedCase) -> str:
    """Return bounded current stdout and stderr for one owned startup attempt."""
    chunks = []
    for name in ("stdout.log", "stderr.log"):
        candidate = prepared.runtime_directory / name
        if candidate.is_file() and not candidate.is_symlink():
            chunks.append(_bounded_log_text(candidate, maximum_bytes=32_768))
    return "\n".join(chunks)


def _solver_started_or_exited(
    process: subprocess.Popen[str],
    prepared: PreparedCase,
    *,
    deadline: float,
    report_wait: Callable[[], None],
) -> bool:
    """Wait until COMSOL solves or exits; return False at a cancellation, or when the wait's ``deadline`` and its start window are over."""
    deadline = max(deadline, time.monotonic() + license_service.START_WINDOW_SECONDS)
    while process.poll() is None and not license_service.solver_progress_started(_captured_startup_text(prepared)):
        if runtime_cancellation_requested() or time.monotonic() >= deadline:
            return False
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=stop_service.DEFAULT_POLL_INTERVAL_SECONDS)
        report_wait()
    return True


def _license_wait_seconds(config: config_contract.GenerationConfig, *, scheduler_kind: str) -> float:
    """Return how long a case waits for a licence seat; 0 without a wait: the rule is disabled or the case is no Slurm step."""
    return config_contract.license_wait_seconds(config.execution_values["runtime"]) if scheduler_kind == "slurm" else 0.0


def _record_license_wait(
    config: config_contract.GenerationConfig,
    prepared: PreparedCase,
    waited_seconds: float,
    checkout_attempts: int,
    *,
    solver_started: bool,
) -> None:
    """Record how the licence wait of a campaign dispatch ended; a case outside a campaign has no record."""
    campaign_run_id = os.environ.get(dispatch_identity.CAMPAIGN_RUN_ID_ENVIRONMENT)
    dispatch = dispatch_identity.current_case_dispatch()
    if campaign_run_id is not None and dispatch is not None:
        license_service.record_license_wait(
            campaign_run_id,
            config.batch_storage_name,
            prepared.bundle.case_id,
            dispatch.dispatch_key,
            waited_seconds=waited_seconds,
            checkout_attempts=checkout_attempts,
            solver_started=solver_started,
            storage_root=prepared.storage_root,
        )


def execute_prepared_case(  # noqa: C901, PLR0912, PLR0915 -- centralized COMSOL process lifecycle
    config: config_contract.GenerationConfig,
    prepared: PreparedCase,
    *,
    cores_per_case: int,
    worker_slot: int,
    scheduler_kind: str,
    allocated_node: str | None = None,
    progress_reporter: progress_service.RuntimeProgressReporter | None = None,
    relative_tolerance: float | None = None,
) -> ExecutionResult:
    """Run one isolated COMSOL process and create its validated canonical HDF5; only a replay gives a ``relative_tolerance``."""
    batch_log = prepared.runtime_directory / comsol_timing.COMSOL_BATCH_LOG_FILENAME
    command = comsol_service.build_comsol_command(
        config,
        cores_per_case=cores_per_case,
        scalar_entries=prepared.bundle.scalar_entries,
        batch_log_path=str(batch_log),
        scratch_directory=str(prepared.comsol_directory),
        relative_tolerance=relative_tolerance,
    )
    try:
        _require_executable(command, comsol_executable=comsol_service.resolve_comsol_executable(config))
    except FileNotFoundError as error:
        raise CaseExecutionError(
            str(error),
            work_directory=prepared.work_directory,
            command=tuple(command),
        ) from error
    if runtime_cancellation_requested():
        message = "Campaign cancellation was requested before COMSOL launch."
        raise CaseInterruptedError(
            message,
            work_directory=prepared.work_directory,
            command=tuple(command),
            exit_code=None,
        )
    retain_solved_model = config.execution_values["retention_policy"] == "full"
    execution_provenance = _execution_provenance(
        config,
        prepared,
        command=command,
        cores_per_case=cores_per_case,
        worker_slot=worker_slot,
        scheduler_kind=scheduler_kind,
        allocated_node=allocated_node,
    )
    hostname = socket.gethostname()
    stdout_path = prepared.runtime_directory / "stdout.log"
    stderr_path = prepared.runtime_directory / "stderr.log"
    wait_limit = _license_wait_seconds(config, scheduler_kind=scheduler_kind)
    wait_started = time.monotonic()
    checkout_attempts = 0

    def interrupted(last_exit_code: int) -> CaseInterruptedError:
        """Return the cancellation of a case that still waits for its licence seat."""
        message = "Campaign cancellation ended the case during its licence wait."
        return CaseInterruptedError(message, work_directory=prepared.work_directory, command=tuple(command), exit_code=last_exit_code)

    def no_seat(cause: str, last_exit_code: int) -> license_service.TemporaryLicenseCapacityError:
        """Record the exhausted wait and return its error; without a wait the first refused checkout is the error."""
        waited = time.monotonic() - wait_started
        if wait_limit > 0:
            _record_license_wait(config, prepared, waited, checkout_attempts, solver_started=False)
        message = f"COMSOL could not obtain a licence seat in {waited:.0f} s and {checkout_attempts} checkout(s): {cause}."
        return license_service.TemporaryLicenseCapacityError(
            message, work_directory=prepared.work_directory, command=tuple(command), exit_code=last_exit_code
        )

    while True:
        checkout_attempts += 1
        started_at = _utc_now()
        monotonic_start = time.monotonic()
        license_wait_seconds = monotonic_start - wait_started if checkout_attempts > 1 else 0.0
        report_wait = partial(
            _update_license_acquisition_progress,
            progress_reporter,
            window_started_monotonic=wait_started,
            window_limit_seconds=wait_limit,
            checkout_attempt_count=checkout_attempts,
            last_result=None if checkout_attempts == 1 else license_service.TEMPORARY_LICENSE_CAPACITY,
        )
        # A refused checkout leaves its COMSOL status file, which would block the next launch.
        (prepared.work_directory / stop_service.STOP_STATUS_FILENAME).unlink(missing_ok=True)
        with (
            stdout_path.open("w", encoding="utf-8", newline="\n") as stdout_stream,
            stderr_path.open("w", encoding="utf-8", newline="\n") as stderr_stream,
        ):
            batch_log.unlink(missing_ok=True)
            if progress_reporter is not None:
                progress_reporter.reset_stdout(stdout_path)
            if wait_limit > 0:
                report_wait(force=True)
            else:
                _update_runtime_progress(progress_reporter, phase="starting_solver", force=True)
            try:
                process = subprocess.Popen(  # noqa: S603 -- validated argument vector without a shell
                    command,
                    cwd=prepared.work_directory,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_stream,
                    stderr=stderr_stream,
                    text=True,
                    start_new_session=True,
                    env=_solver_environment(prepared),
                )
            except OSError as error:
                ended_at = _utc_now()
                _complete_execution_provenance(
                    execution_provenance,
                    state="start_failed",
                    exit_code=None,
                    timed_out=False,
                    started_at=started_at,
                    ended_at=ended_at,
                    runtime_seconds=time.monotonic() - monotonic_start,
                )
                msg = f"Could not start COMSOL command {command!r}: {error}"
                raise CaseExecutionError(msg, work_directory=prepared.work_directory, command=tuple(command)) from error
            _register_solver(process)
            try:
                if wait_limit > 0 and not _solver_started_or_exited(process, prepared, deadline=wait_started + wait_limit, report_wait=report_wait):
                    terminated_exit_code = _terminate_solver_and_wait(process)
                    if runtime_cancellation_requested():
                        raise interrupted(terminated_exit_code)  # noqa: TRY301 -- the owned process ends in this block
                    cause = "no solver start"
                    raise no_seat(cause, terminated_exit_code)  # noqa: TRY301 -- the owned process ends in this block
                if wait_limit > 0 and license_service.solver_progress_started(_captured_startup_text(prepared)):
                    _record_license_wait(config, prepared, license_wait_seconds, checkout_attempts, solver_started=True)
                    _update_runtime_progress(progress_reporter, phase="starting_solver", force=True)
                stop_result = stop_service.SolverStopController(
                    process,
                    prepared.work_directory,
                    timeout_seconds=float(config.execution_values["runtime"]["timeout_seconds"]),
                    graceful_stop_reserve_seconds=float(config.execution_values["runtime"]["graceful_stop_reserve_seconds"]),
                    monotonic_clock=time.monotonic,
                    stall_rule=_stall_rule(config, prepared),
                ).wait_for_exit(
                    cancellation_requested=runtime_cancellation_requested,
                    progress_callback=lambda: _update_runtime_progress(progress_reporter, phase="starting_solver"),
                )
            except BaseException:
                if process.poll() is None:
                    _terminate_solver_and_wait(process)
                raise
            finally:
                _unregister_solver(process)
        captured_solver_text = _solver_log_text(prepared)
        feature = license_service.unavailable_license_feature(captured_solver_text)
        if (
            feature is None
            or license_service.solver_progress_started(captured_solver_text)
            or _expected_exports_exist(config, prepared.work_directory)
        ):
            break
        remaining = wait_started + wait_limit - time.monotonic()
        if _RUNTIME_CANCELLATION.wait(max(0.0, min(remaining, license_service.CHECKOUT_PAUSE_SECONDS))):
            raise interrupted(stop_result.exit_code)
        if remaining <= 0.0:
            cause = f"no temporary floating-license capacity for {feature!r}"
            raise no_seat(cause, stop_result.exit_code)
    exit_code, timed_out = stop_result.exit_code, stop_result.timed_out
    elapsed = time.monotonic() - monotonic_start
    solver_timing = comsol_timing.parse_comsol_batch_log(
        batch_log,
        simulation_profile=config.profile.id,
    )
    if solver_timing.status != "complete":
        detail = "; ".join(solver_timing.diagnostics) or "required top-level solver timing was not found"
        print(
            f"Warning: COMSOL solver timing is {solver_timing.status} for {prepared.bundle.case_id}: {detail}",
            file=sys.stderr,
        )
    timing = {
        "schema_kind": "simulation_case_timing_v2",
        "batch_id": config.batch_id,
        "case_id": prepared.bundle.case_id,
        "case_input_id": prepared.bundle.case_input_id,
        "simulation_case_id": prepared.bundle.simulation_case_id,
        "simulation_profile": config.profile.id,
        "git_commit": source_service.required_git_commit(),
        "executable": comsol_service.resolve_comsol_executable(config),
        "arguments": command,
        "working_directory": str(prepared.work_directory),
        "hostname": hostname,
        "process_id": process.pid,
        "started_at": started_at,
        "ended_at": _utc_now(),
        "runtime_s": elapsed,
        "comsol_process_seconds": elapsed,
        **solver_timing.timing_fields(),
        "requested_cores": cores_per_case,
        "worker_slot": worker_slot,
        "allocated_node": allocated_node,
        "scheduler_kind": scheduler_kind,
        "scheduler_job_id": os.environ.get("SLURM_JOB_ID"),
        "scheduler_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "scheduler_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "scheduler_step_id": os.environ.get("SLURM_STEP_ID"),
        "configured_modules": list(config.execution_values["runtime"]["module_initialization"]),
        "loaded_modules": os.environ.get("LOADEDMODULES"),
        "python_version": sys.version,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "stall_progress": _stall_progress(config, stop_result),
        "template_sha256": config.template_sha256,
    }
    common.serialization.atomic_write_json(prepared.runtime_directory / "timing.json", timing)
    # A TERM that Slurm sends to every process of the step can end COMSOL before the stop controller sees the cancellation.
    cancelled = stop_result.reason == "cancelled" or (stop_result.reason is None and exit_code != 0 and runtime_cancellation_requested())
    stalled = stop_result.stalled
    _complete_execution_provenance(
        execution_provenance,
        state=("cancelled" if cancelled else "timed_out" if timed_out else "stalled" if stalled else "succeeded" if exit_code == 0 else "failed"),
        exit_code=exit_code,
        timed_out=timed_out,
        started_at=started_at,
        ended_at=timing["ended_at"],
        runtime_seconds=elapsed,
    )
    captured_solver_text = _solver_log_text(prepared)
    _write_solver_step_history(prepared)
    if cancelled:
        message = "Campaign cancellation terminated the COMSOL process."
        raise CaseInterruptedError(
            message,
            work_directory=prepared.work_directory,
            command=tuple(command),
            exit_code=exit_code,
        )
    if timed_out:
        raise CaseExecutionError(
            _runtime_failure_detail(config, prepared, "timed_out", elapsed),
            work_directory=prepared.work_directory,
            command=tuple(command),
            exit_code=exit_code,
            timed_out=True,
            runtime_reason="timed_out",
        )
    if stalled:
        raise CaseExecutionError(
            _runtime_failure_detail(config, prepared, "stalled", elapsed),
            work_directory=prepared.work_directory,
            command=tuple(command),
            exit_code=exit_code,
            runtime_reason="stalled",
        )
    if exit_code != 0:
        # A signal exit (negative status, or 128 + signal from the launcher shell) is typically a memory-limit kill: it carries no
        # runtime reason, so the campaign leaves the case unclassified for an explicit decision instead of replacing it silently.
        if exit_code is not None and (exit_code < 0 or 0 < exit_code - _SHELL_SIGNAL_EXIT_BASE < signal.NSIG):
            signal_number = -exit_code if exit_code < 0 else exit_code - _SHELL_SIGNAL_EXIT_BASE
            cause = f"COMSOL was terminated by signal {signal_number} (exit status {exit_code}) at "
            detail = f"{_runtime_failure_detail(config, prepared, None, elapsed, cause=cause)}; a memory-limit kill ends like this"
            raise CaseExecutionError(
                detail,
                work_directory=prepared.work_directory,
                command=tuple(command),
                exit_code=exit_code,
            )
        raise CaseExecutionError(
            _runtime_failure_detail(config, prepared, "solver_error", elapsed, cause=f"COMSOL exited with status {exit_code} at "),
            work_directory=prepared.work_directory,
            command=tuple(command),
            exit_code=exit_code,
            runtime_reason="solver_error",
        )
    export_conversion_start = time.monotonic()
    _update_runtime_progress(progress_reporter, phase="collecting_exports", force=True)
    try:
        solved_model = _canonicalize_solved_model(prepared.work_directory)
    except OSError as error:
        raise CaseExecutionError(
            str(error),
            work_directory=prepared.work_directory,
            command=tuple(command),
            exit_code=exit_code,
            missing_or_invalid_artifacts=(comsol_service.RETAINED_MODEL_FILENAME,),
        ) from error
    try:
        exports = collect_exports(config, prepared)
    except Exception as error:
        raise CaseExecutionError(
            str(error),
            work_directory=prepared.work_directory,
            command=tuple(command),
            exit_code=exit_code,
            missing_or_invalid_artifacts=(str(error),),
            failure_stage="exports",
        ) from error
    _update_runtime_progress(progress_reporter, phase="canonicalizing", force=True)
    processing_provenance = _write_processing_provenance(
        config,
        prepared,
        solver_git_commit=source_service.required_git_commit(),
    )
    solver_metrics = _final_solver_metrics(prepared)
    try:
        canonical_case = storage_service.convert_exports_to_hdf5(
            config,
            prepared.bundle.case_payload,
            exports,
            work_directory=prepared.work_directory,
            runtime_directory=prepared.runtime_directory,
            runtime_seconds=elapsed,
            solver_metrics=solver_metrics,
        )
    except Exception as error:
        typed = (
            storage_service.NegativeWaterStateError,
            storage_service.TransientEarlyEndError,
            storage_service.TransientFinalStatusOutOfRangeError,
            storage_service.TransientTargetDisagreementError,
        )
        rejection = error if isinstance(error, typed) else None
        raise CaseExecutionError(
            str(error),
            work_directory=prepared.work_directory,
            command=tuple(command),
            exit_code=exit_code,
            missing_or_invalid_artifacts=(str(error),),
            failure_stage="conversion",
            validation_reason=None if rejection is None else rejection.reason_code,
            validation_evidence=None if rejection is None else rejection.evidence,
        ) from error
    export_conversion_seconds = time.monotonic() - export_conversion_start
    timing.update(
        {
            "export_conversion_seconds": export_conversion_seconds,
            "complete_execution_s": time.monotonic() - monotonic_start,
            "license_wait_seconds": license_wait_seconds,
        }
    )
    common.serialization.atomic_write_json(
        prepared.runtime_directory / "timing.json",
        timing,
    )
    solver_log = prepared.runtime_directory / "solver.log"
    common.serialization.atomic_write_text(solver_log, captured_solver_text)
    return ExecutionResult(
        prepared=prepared,
        command=tuple(command),
        timing=timing,
        exports=exports,
        canonical_case=canonical_case,
        solver_log=solver_log,
        solved_model=(solved_model if retain_solved_model else None),
        execution_provenance=execution_provenance,
        processing_provenance=processing_provenance,
    )


def _artifact_map(
    directory: Path,
    *,
    expected_sha256: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return exact-byte identities and verify declared copied artifacts once."""
    expected = {} if expected_sha256 is None else dict(expected_sha256)
    artifacts: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            msg = f"Published case staging cannot contain symbolic links: {path}"
            raise ValueError(msg)
        if not path.is_file() or path.name in {"provenance.json", "_SUCCESS"}:
            continue
        relative = path.relative_to(directory).as_posix()
        digest = common.serialization.file_sha256(path)
        expected_digest = expected.get(relative)
        if expected_digest is not None and digest != expected_digest:
            msg = f"Copied artifact digest changed during publication: {path}"
            raise RuntimeError(msg)
        artifacts[relative] = {
            "sha256": digest,
            "size_bytes": path.stat().st_size,
        }
    missing = set(expected) - set(artifacts)
    if missing:
        msg = f"Expected copied artifacts are missing during publication: {sorted(missing)}"
        raise FileNotFoundError(msg)
    return artifacts


def _complete_stage(
    directory: Path,
    *,
    config: config_contract.GenerationConfig,
    case_payload: dict[str, Any],
    input_generation_id: str,
    stage: str,
    expected_artifact_sha256: Mapping[str, str] | None = None,
) -> None:
    """Write digest-bound publication provenance and final success evidence."""
    artifacts = _artifact_map(
        directory,
        expected_sha256=expected_artifact_sha256,
    )
    provenance = {
        "schema_kind": "simulation_case_publication",
        "stage": stage,
        "simulation_profile": config.profile.id,
        "batch_id": config.batch_id,
        "batch_identity": config.batch_identity,
        "case_id": case_payload["case_id"],
        "case_input_id": case_payload["case_input_id"],
        "simulation_case_id": case_payload["simulation_case_id"],
        "material_family": case_payload["material_family"],
        "git_commit": case_payload["git_commit"],
        "input_generation_id": input_generation_id,
        "template_sha256": config.template_sha256,
        "scientific_config_digest": config.scientific_config_digest,
        "export_contract_sha256": case_payload["export_contract_sha256"],
        "available_learning_views": list(config.profile.available_learning_views),
        "airflow_source": config.profile.airflow_source,
        "retention_policy": config.execution_values["retention_policy"],
        "artifacts": artifacts,
    }
    provenance_path = common.serialization.atomic_write_json(directory / "provenance.json", provenance)
    success = {
        "schema_kind": "simulation_case_success",
        "stage": stage,
        "batch_id": config.batch_id,
        "case_id": case_payload["case_id"],
        "case_input_id": case_payload["case_input_id"],
        "simulation_case_id": case_payload["simulation_case_id"],
        "provenance_sha256": common.serialization.file_sha256(provenance_path),
    }
    common.serialization.atomic_write_json(directory / "_SUCCESS", success)


def _stage_processed_case(config: config_contract.GenerationConfig, result: ExecutionResult, destination: Path) -> None:
    """Stage one retention-exact canonical post-COMSOL payload with its evidence."""
    publication_start = time.monotonic()
    destination.mkdir(parents=True)
    evidence_directory = destination / common.paths.GENERATION_EVIDENCE_DIRNAME
    evidence_directory.mkdir()
    expected_artifact_sha256: dict[str, str] = {}
    if config.execution_values["retention_policy"] == "full":
        export_root = evidence_directory / "comsol_exports"
        for export in result.exports:
            target = export_root / export.relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(export.source_path, target)
            expected_artifact_sha256[target.relative_to(destination).as_posix()] = export.sha256
    copied_sources = (
        (result.canonical_case.path, destination / common.paths.GENERATION_RESULT_HDF5_FILENAME),
        (result.solver_log, evidence_directory / "solver.log"),
        (result.execution_provenance, evidence_directory / "execution_provenance.json"),
        (result.processing_provenance, evidence_directory / "processing_provenance.json"),
    )
    for source, target in copied_sources:
        shutil.copy2(source, target)
    status = _load_json_object(
        result.canonical_case.status_path,
        label="converted case status",
    )
    stages = status.get("stages")
    if not isinstance(stages, dict) or stages.get("publication") != "pending":
        message = "Converted case status lacks the pending publication stage."
        raise ValueError(message)
    stages["publication"] = "succeeded"
    common.serialization.atomic_write_json(evidence_directory / "status.json", status)
    if config.execution_values["retention_policy"] == "full":
        if result.solved_model is None:
            message = "Full retention completed without an admitted solved model."
            raise FileNotFoundError(message)
        shutil.copy2(result.solved_model, evidence_directory / comsol_service.RETAINED_MODEL_FILENAME)
    common.serialization.atomic_write_json(
        evidence_directory / "timing.json",
        {**result.timing, "publication_seconds": time.monotonic() - publication_start},
    )
    _complete_stage(
        destination,
        config=config,
        case_payload=result.prepared.bundle.case_payload,
        input_generation_id=result.prepared.input_generation_id,
        stage="processed",
        expected_artifact_sha256=expected_artifact_sha256,
    )


def _optional_json_object(path: Path) -> dict[str, Any] | None:
    """Load one optional non-symlink JSON object for failure evidence."""
    if not path.is_file() or path.is_symlink():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _failure_execution_evidence(
    config: config_contract.GenerationConfig,
    error: BaseException,
    *,
    worker_slot: int,
    scheduler_kind: str,
    allocated_node: str | None,
    work_directory: Path | None,
) -> dict[str, Any]:
    """Return command, cwd, scheduler, module, and exit evidence."""
    runtime = None
    if work_directory is not None:
        runtime = _optional_json_object(work_directory / "runtime" / "execution_provenance.json")
    invocation = runtime.get("invocation", {}) if isinstance(runtime, dict) else {}
    result = runtime.get("result", {}) if isinstance(runtime, dict) else {}
    command = getattr(error, "command", ())
    if not command and isinstance(invocation, dict):
        command = invocation.get("arguments", ())
    cwd = getattr(error, "cwd", None)
    if cwd is None and isinstance(invocation, dict):
        cwd = invocation.get("working_directory")
    exit_code = getattr(error, "exit_code", None)
    if exit_code is None and isinstance(result, dict):
        exit_code = result.get("exit_code")
    timed_out = bool(getattr(error, "timed_out", False))
    if not timed_out and isinstance(result, dict):
        timed_out = result.get("timed_out") is True
    return {
        "worker_slot": worker_slot,
        "scheduler_kind": scheduler_kind,
        "allocated_node": allocated_node,
        "hostname": socket.gethostname(),
        "scheduler_job_id": os.environ.get("SLURM_JOB_ID"),
        "scheduler_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "scheduler_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "scheduler_step_id": os.environ.get("SLURM_STEP_ID"),
        "command": list(command) if isinstance(command, (list, tuple)) else [],
        "cwd": None if cwd is None else str(cwd),
        "exit_code": exit_code,
        "timed_out": timed_out,
        "configured_modules": list(config.execution_values["runtime"]["module_initialization"]),
        "loaded_modules": os.environ.get("LOADEDMODULES"),
    }


def _attempt_case_state(
    error: BaseException,
    *,
    failure_stage: str,
) -> attempt_service.AttemptCaseState:
    """Classify one precise unsuccessful attempt state without collapsing stages."""
    if bool(getattr(error, "timed_out", False)):
        return "timed_out"
    if isinstance(error, CaseInterruptedError):
        return "cancelled"
    if isinstance(error, (KeyboardInterrupt, InterruptedError)):
        return "interrupted"
    if failure_stage == "exports":
        return "exports_failed"
    if failure_stage == "conversion":
        return "conversion_failed"
    if failure_stage == "publication":
        return "publication_failed"
    return "failed"


def _attempt_quality_flags(
    work_directory: Path | None,
) -> tuple[DiagnosticRecord, ...]:
    """Return any already-persisted advisory quality flags for attempt evidence."""
    if work_directory is None:
        return ()
    status = _optional_json_object(work_directory / "runtime" / "status.json")
    records = status.get("quality_flags") if isinstance(status, dict) else None
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        return ()
    return tuple(cast("DiagnosticRecord", dict(record)) for record in records)


def record_case_failure(
    config: config_contract.GenerationConfig,
    case_index: int,
    error: BaseException,
    *,
    worker_slot: int,
    scheduler_kind: str,
    allocated_node: str | None,
    work_directory: Path | None,
    storage_root: Path | str | None = None,
    failure_stage: str,
) -> Path:
    """Publish authoritative append-only attempt evidence before scratch cleanup."""
    if failure_stage not in _FAILURE_STAGES:
        message = f"Unsupported case failure stage: {failure_stage!r}"
        raise ValueError(message)
    storage = workspace_service.resolve_storage_root(storage_root, create=True)
    run_id = workspace_service.workspace_run_id(config)
    execution = _failure_execution_evidence(
        config,
        error,
        worker_slot=worker_slot,
        scheduler_kind=scheduler_kind,
        allocated_node=allocated_node,
        work_directory=work_directory,
    )
    solver_metrics = {} if work_directory is None else _final_solver_metrics_from_directory(work_directory)
    return attempt_service.publish_case_attempt(
        config,
        case_index,
        campaign_run_id=run_id,
        case_state=_attempt_case_state(error, failure_stage=failure_stage),
        failure_stage=failure_stage,
        reason=str(error) or type(error).__name__,
        solver_git_commit=source_service.required_git_commit(),
        processing_git_commit=source_service.required_git_commit(),
        work_directory=work_directory,
        storage_root=storage,
        worker_slot=worker_slot,
        scheduler_kind=scheduler_kind,
        allocated_node=allocated_node,
        exit_code=(
            execution["exit_code"] if isinstance(execution.get("exit_code"), int) and not isinstance(execution.get("exit_code"), bool) else None
        ),
        timed_out=execution["timed_out"] is True,
        solver_metrics=solver_metrics,
        quality_flags=_attempt_quality_flags(work_directory),
    ).receipt_path


def case_failure_is_recorded(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str | None = None,
    execution_run_id: str | None = None,
    git_commit: str | None = None,
) -> bool:
    """Validate authoritative append-only attempt evidence for one case."""
    run_id = (
        workspace_service.workspace_run_id(config)
        if execution_run_id is None
        else common.paths.validate_logical_name(
            execution_run_id,
            label="failure execution_run_id",
        )
    )
    commit = source_service.required_git_commit() if git_commit is None else source_service.validate_git_commit(git_commit)
    attempt = attempt_service.latest_case_attempt(
        config,
        case_index,
        storage_root=workspace_service.resolve_storage_root(
            storage_root,
            create=False,
        ),
    )
    return attempt is not None and attempt.payload["campaign_run_id"] == run_id and attempt.payload["solver_git_commit"] == commit


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    """Load one required JSON object with contextual errors."""
    if not path.is_file() or path.is_symlink():
        msg = f"Missing required {label}: {path}"
        raise FileNotFoundError(msg)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        msg = f"Could not read {label}: {path}"
        raise ValueError(msg) from error
    if not isinstance(value, dict):
        msg = f"{label} must contain a JSON object: {path}"
        raise TypeError(msg)
    return value


def _load_json_object_at_sha256(
    path: Path,
    *,
    label: str,
    expected_sha256: str,
) -> dict[str, Any]:
    """Load the exact JSON object bound to one already admitted digest."""
    if not path.is_file() or path.is_symlink():
        message = f"Missing required {label}: {path}"
        raise FileNotFoundError(message)
    try:
        payload = path.read_bytes()
    except OSError as error:
        message = f"Could not read {label}: {path}"
        raise ValueError(message) from error
    if hashlib.sha256(payload).hexdigest() != _require_sha256(expected_sha256, label=f"{label} sha256"):
        message = f"{label} changed after admission: {path}"
        raise RuntimeError(message)
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        message = f"Could not decode {label}: {path}"
        raise ValueError(message) from error
    if not isinstance(value, dict):
        message = f"{label} must contain a JSON object: {path}"
        raise TypeError(message)
    return value


def _canonical_json_text(payload: Mapping[str, Any]) -> str:
    """Return one deterministic compact JSON representation."""
    return json.dumps(dict(payload), ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _require_sha256(value: object, *, label: str) -> str:
    """Return one lowercase SHA-256 digest or fail closed."""
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        msg = f"{label} must be one lowercase SHA-256 digest."
        raise ValueError(msg)
    return value


def _safe_file_sha256(path: Path, *, label: str) -> str:
    """Return the digest of one required non-symlink regular file."""
    if not path.is_file() or path.is_symlink():
        msg = f"Missing or unsafe {label}: {path}"
        raise FileNotFoundError(msg)
    return common.serialization.file_sha256(path)


def _admit_artifacts(
    directory: Path,
    provenance: Mapping[str, Any],
    *,
    validation_depth: ValidationDepth,
) -> tuple[ArtifactEvidence, ...]:
    """Admit exact membership; the full depth also hashes the content."""
    raw_artifacts = provenance.get("artifacts")
    if not isinstance(raw_artifacts, dict) or not raw_artifacts:
        msg = f"Case publication has no artifact identity map: {directory}"
        raise RuntimeError(msg)
    artifacts: list[ArtifactEvidence] = []
    declared: set[str] = set()
    for relative, raw_identity in raw_artifacts.items():
        relative_path = Path(relative) if isinstance(relative, str) else Path()
        if (
            not isinstance(relative, str)
            or not relative
            or relative_path.is_absolute()
            or ".." in relative_path.parts
            or relative_path.as_posix() != relative
            or not isinstance(raw_identity, dict)
            or set(raw_identity) != {"sha256", "size_bytes"}
        ):
            msg = f"Malformed artifact identity for {relative!r} in {directory}."
            raise RuntimeError(msg)
        digest = _require_sha256(raw_identity["sha256"], label=f"artifact {relative!r} sha256")
        size_bytes = raw_identity["size_bytes"]
        artifact_path = directory / relative_path
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
            msg = f"Artifact {relative!r} has an invalid byte count in {directory}."
            raise RuntimeError(msg)
        if (
            not artifact_path.is_file()
            or artifact_path.is_symlink()
            or artifact_path.stat().st_size != size_bytes
            or (validation_depth != "routine" and common.serialization.file_sha256(artifact_path) != digest)
        ):
            msg = f"Case artifact integrity failure for {artifact_path}."
            raise RuntimeError(msg)
        declared.add(relative)
        artifacts.append(
            ArtifactEvidence(
                relative_path=relative,
                path=artifact_path.resolve(),
                sha256=digest,
                size_bytes=size_bytes,
            )
        )
    unsafe = tuple(path for path in directory.rglob("*") if path.is_symlink())
    if unsafe:
        msg = f"Case publication contains symbolic links: {[str(path) for path in unsafe]}"
        raise RuntimeError(msg)
    actual = {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file() and path.name not in {"provenance.json", "_SUCCESS"}
    }
    if actual != declared:
        msg = f"Case publication membership mismatch in {directory}: missing={sorted(declared - actual)}, extra={sorted(actual - declared)}."
        raise RuntimeError(msg)
    return tuple(sorted(artifacts, key=lambda artifact: artifact.relative_path))


def _raw_publication_from_reference(
    reference: admission_service.InputCaseReference,
) -> _PublicationEvidence:
    """Build raw publication evidence from one batch-admitted case reference."""
    directory = reference.case_directory.resolve()
    case_path = directory / common.paths.GENERATION_CASE_PAYLOAD_FILENAME
    if (
        not case_path.is_file()
        or case_path.is_symlink()
        or case_path.stat().st_size != reference.case_json_size_bytes
        or common.serialization.file_sha256(case_path) != reference.case_json_sha256
    ):
        message = f"Batch-admitted raw case definition is missing, unsafe, or changed: {case_path}"
        raise RuntimeError(message)
    case_payload = reference.case_payload()
    case_service.validate_case_payload_schema(case_payload)
    expected = {
        "case_id": reference.case_id,
        "case_index": reference.case_index,
        "case_input_id": reference.case_input_id,
        "simulation_case_id": reference.simulation_case_id,
        "batch_id": reference.batch_id,
        "batch_identity": reference.batch_identity,
        "simulation_profile": reference.profile_id,
        "material_family": reference.material_family,
        "sampling_regime": reference.sampling_regime,
    }
    if any(case_payload.get(key) != value for key, value in expected.items()):
        message = f"Batch-admitted raw reference disagrees with canonical case evidence: {directory}"
        raise RuntimeError(message)
    try:
        current_store = case_service.measure_input_store(directory)
    except FileNotFoundError as error:
        message = f"Batch-admitted raw case inputs are missing or unsafe: {error}"
        raise RuntimeError(message) from error
    if current_store != reference.store_identity:
        message = f"Batch-admitted raw case inputs changed after admission: {directory / common.paths.GENERATION_INPUT_STORE_FILENAME}"
        raise RuntimeError(message)
    # The stored inputs are the one input artifact; input_files stays the identity of the CSVs rendered for COMSOL.
    raw_artifacts = [
        ArtifactEvidence(
            relative_path=common.paths.GENERATION_CASE_PAYLOAD_FILENAME,
            path=case_path.resolve(),
            sha256=reference.case_json_sha256,
            size_bytes=reference.case_json_size_bytes,
        ),
        ArtifactEvidence(
            relative_path=common.paths.GENERATION_INPUT_STORE_FILENAME,
            path=(directory / common.paths.GENERATION_INPUT_STORE_FILENAME).resolve(),
            sha256=reference.store_identity.sha256,
            size_bytes=reference.store_identity.size_bytes,
        ),
    ]
    return _PublicationEvidence(
        directory,
        "raw",
        case_payload,
        {},
        tuple(raw_artifacts),
    )


def _admit_raw_publication_directory(
    directory: Path,
    *,
    validation_depth: ValidationDepth,
) -> _PublicationEvidence:
    """Admit one case's inputs through their authoritative immutable batch evidence."""
    if directory.name != common.paths.GENERATION_INPUTS_DIRNAME:
        message = f"Canonical raw case is not an inputs directory: {directory}"
        raise RuntimeError(message)
    location = common.paths.locate_generation_case_directory(directory.parent)
    reference = _load_json_object(
        directory / common.paths.GENERATION_INPUT_REFERENCE_FILENAME,
        label="canonical campaign input reference",
    )
    input_generation_id = common.paths.validate_logical_name(reference.get("input_generation_id"), label="input_generation_id")
    batch_storage_name = common.paths.validate_logical_name(reference.get("batch_storage_name"), label="batch_storage_name")
    parts = common.paths.campaign_batch_parts(batch_storage_name)
    if parts[:3] != (location.task, location.campaign_name, location.material):
        message = "Canonical campaign raw case reference disagrees with its material namespace."
        raise RuntimeError(message)
    expected_raw_root = common.paths.resolve_generation_cases_directory(batch_storage_name, storage_root=location.storage_root)
    if (
        directory.parent.parent != expected_raw_root
        or reference.get("case_id") != location.case_id
        or reference.get("case_json_sha256") != common.serialization.file_sha256(directory / common.paths.GENERATION_CASE_PAYLOAD_FILENAME)
    ):
        message = "Canonical campaign raw case reference disagrees with its exact case payload."
        raise RuntimeError(message)
    metadata_directory = common.paths.resolve_generation_batch_metadata_directory(batch_storage_name, storage_root=location.storage_root)
    source = admission_service.admit_input_batch_source(
        metadata_directory,
        expected_input_generation_id=input_generation_id,
        validation_depth=("evidence" if validation_depth == "routine" else "full"),
    )
    matches = tuple(item for item in source.cases if item.case_id == location.case_id)
    if len(matches) != 1:
        message = "Canonical campaign input manifest does not declare exactly one raw case."
        raise RuntimeError(message)
    return _raw_publication_from_reference(matches[0])


def _require_processed_publication_layout(
    directory: Path,
    *,
    artifact_names: set[str],
    required: set[str],
    retention_policy: str,
) -> None:
    """Require the explicit full or compact result and evidence ownership boundary."""
    evidence = common.paths.GENERATION_EVIDENCE_DIRNAME
    expected_top_level = {"_SUCCESS", "provenance.json", common.paths.GENERATION_RESULT_HDF5_FILENAME, evidence}
    expected_evidence = {Path(name).name for name in required if name.startswith(f"{evidence}/")}
    retained_exports = {name for name in artifact_names if name.startswith(f"{evidence}/comsol_exports/")}
    if retention_policy == "full":
        expected_evidence.update({"comsol_exports", "solved.mph"})
        exports = directory / evidence / "comsol_exports"
        valid = bool(retained_exports) and f"{evidence}/solved.mph" in artifact_names and exports.is_dir() and not exports.is_symlink()
    elif retention_policy == "compact":
        valid = not retained_exports and f"{evidence}/solved.mph" not in artifact_names and not (directory / evidence / "comsol_exports").exists()
    else:
        message = f"Processed publication has an invalid retention policy: {retention_policy!r}."
        raise RuntimeError(message)
    evidence_directory = directory / evidence
    observed_evidence = (
        {entry.name for entry in evidence_directory.iterdir()} if evidence_directory.is_dir() and not evidence_directory.is_symlink() else None
    )
    if {entry.name for entry in directory.iterdir()} != expected_top_level or observed_evidence != expected_evidence or not valid:
        message = f"Processed publication top-level membership is not canonical for {retention_policy}: {directory}"
        raise RuntimeError(message)


def _admit_processed_raw_publication(
    directory: Path,
    provenance: Mapping[str, Any],
    *,
    raw_evidence: _PublicationEvidence | None,
    validation_depth: ValidationDepth,
) -> tuple[str, _PublicationEvidence]:
    """Resolve and admit the exact raw input named by processed evidence."""
    if set(provenance) != _CASE_PUBLICATION_KEYS or provenance.get("schema_kind") != _CASE_PUBLICATION_SCHEMA_KIND:
        message = f"Case publication schema is not current: {directory}"
        raise RuntimeError(message)
    input_generation_id = common.paths.validate_logical_name(
        provenance.get("input_generation_id"),
        label="input_generation_id",
    )
    if directory.name != common.paths.GENERATION_RESULT_DIRNAME:
        message = f"Canonical processed case is not a result directory: {directory}"
        raise RuntimeError(message)
    raw_case = common.paths.resolve_generation_case_inputs_directory(directory.parent)
    if raw_evidence is not None:
        if raw_evidence.stage != "raw" or raw_evidence.directory != raw_case.resolve():
            message = f"Processed publication raw evidence is bound to another case: {directory}"
            raise RuntimeError(message)
        return input_generation_id, raw_evidence
    return input_generation_id, _admit_raw_publication_directory(
        raw_case,
        validation_depth=validation_depth,
    )


def _require_validation_depth(value: ValidationDepth) -> ValidationDepth:
    """Return one supported explicit publication-validation depth."""
    if value not in {"routine", "full"}:
        message = f"Unsupported publication validation depth: {value!r}."
        raise ValueError(message)
    return value


def _admit_raw_publication(
    directory: Path,
    *,
    validation_depth: ValidationDepth,
    prior_evidence: _PublicationEvidence | None,
) -> _PublicationEvidence:
    """Dispatch raw admission while rejecting an ambiguous prior binding."""
    if prior_evidence is not None:
        message = "Raw publication admission cannot receive prior raw evidence."
        raise TypeError(message)
    return _admit_raw_publication_directory(
        directory,
        validation_depth=validation_depth,
    )


def _admit_processed_case_payload(
    directory: Path,
    provenance: Mapping[str, Any],
    *,
    raw_evidence: _PublicationEvidence | None,
    validation_depth: ValidationDepth,
    case_payload_evidence: Mapping[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    """Admit raw-backed or explicitly reconstructed processed case metadata."""
    if case_payload_evidence is None:
        input_generation_id, admitted_raw = _admit_processed_raw_publication(
            directory,
            provenance,
            raw_evidence=raw_evidence,
            validation_depth=validation_depth,
        )
        case_payload = dict(admitted_raw.case_payload)
    else:
        if raw_evidence is not None:
            message = "Processed-only admission cannot also receive raw publication evidence."
            raise TypeError(message)
        if set(provenance) != _CASE_PUBLICATION_KEYS or provenance.get("schema_kind") != _CASE_PUBLICATION_SCHEMA_KIND:
            message = f"Case publication schema is not current: {directory}"
            raise RuntimeError(message)
        input_generation_id = common.paths.validate_logical_name(
            provenance.get("input_generation_id"),
            label="input_generation_id",
        )
        case_payload = dict(case_payload_evidence)
    try:
        case_service.validate_case_payload_schema(case_payload)
    except (KeyError, TypeError, ValueError) as error:
        message = f"Canonical case provenance does not match the active exact schema: {directory}"
        raise RuntimeError(message) from error
    return input_generation_id, case_payload


def _require_processed_success_evidence(
    status: Mapping[str, Any],
    execution: Mapping[str, Any],
    *,
    case_id: str,
    simulation_case_id: str,
    directory: Path,
    profile_id: str,
) -> None:
    """Require positive scientific and COMSOL success evidence and a valid per-case QA record in the status."""
    stages = status.get("stages")
    result = execution.get("result")
    successful_stages = ("solver", "exports", "conversion", "publication")
    if (
        status.get("schema_kind") != "simulation_case_status"
        or status.get("case_state") != "successful"
        or status.get("solver_success") is not True
        or status.get("contains_nan_or_inf") is not False
        or status.get("field_shape_valid") is not True
        or not isinstance(stages, dict)
        or any(stages.get(name) != "succeeded" for name in successful_stages)
        or execution.get("schema_kind") != _EXECUTION_PROVENANCE_SCHEMA_KIND
        or execution.get("case_id") != case_id
        or execution.get("simulation_case_id") != simulation_case_id
        or not isinstance(result, dict)
        or result.get("state") != "succeeded"
        or result.get("exit_code") != 0
        or result.get("timed_out") is not False
    ):
        message = f"Processed scientific or COMSOL success evidence is invalid in {directory}."
        raise RuntimeError(message)
    try:
        storage_service.validate_case_qa(status.get("case_qa"), profile=profile_id)
    except ValueError as error:
        message = f"Processed case status lacks a valid per-case QA record in {directory}."
        raise RuntimeError(message) from error


def _admit_publication_directory(
    directory: Path,
    *,
    stage: str,
    validation_depth: ValidationDepth = "full",
    raw_evidence: _PublicationEvidence | None = None,
    case_payload_evidence: Mapping[str, Any] | None = None,
) -> _PublicationEvidence:
    """Admit one publication at an explicit integrity-validation depth."""
    validation_depth = _require_validation_depth(validation_depth)
    if stage not in {"raw", "processed"}:
        msg = f"Unsupported case publication stage: {stage!r}."
        raise ValueError(msg)
    if not directory.is_dir() or directory.is_symlink():
        msg = f"Case publication directory is missing or unsafe: {directory}"
        raise FileNotFoundError(msg)
    if stage == "raw":
        return _admit_raw_publication(
            directory,
            validation_depth=validation_depth,
            prior_evidence=raw_evidence,
        )
    success_path = directory / "_SUCCESS"
    provenance_path = directory / "provenance.json"
    success = _load_json_object(success_path, label=f"{stage} case success marker")
    provenance = _load_json_object(provenance_path, label=f"{stage} case publication provenance")
    input_generation_id, case_payload = _admit_processed_case_payload(
        directory,
        provenance,
        raw_evidence=raw_evidence,
        validation_depth=validation_depth,
        case_payload_evidence=case_payload_evidence,
    )
    if (
        set(success) != _CASE_SUCCESS_KEYS
        or success.get("schema_kind") != _CASE_SUCCESS_SCHEMA_KIND
        or case_payload.get("schema_kind") != case_service.CASE_SCHEMA_KIND
    ):
        msg = f"Case publication schema is not current: {directory}"
        raise RuntimeError(msg)
    case_id = case_payload.get("case_id")
    case_index = case_payload.get("case_index")
    if (
        not isinstance(case_id, str)
        or _CASE_ID_PATTERN.fullmatch(case_id) is None
        or isinstance(case_index, bool)
        or not isinstance(case_index, int)
        or case_index < 1
        or case_id != f"case_{case_index:04d}"
    ):
        msg = f"Canonical case identifier or index is malformed: {directory}"
        raise RuntimeError(msg)
    batch_id = common.paths.validate_logical_name(case_payload.get("batch_id"), label="batch_id")
    batch_identity = _require_sha256(case_payload.get("batch_identity"), label="case batch_identity")
    scientific_digest = _require_sha256(
        case_payload.get("scientific_config_digest"),
        label="case scientific_config_digest",
    )
    if batch_identity != scientific_digest:
        msg = f"Canonical case batch and scientific identities disagree: {directory}"
        raise RuntimeError(msg)
    _require_sha256(case_payload.get("case_input_config_digest"), label="case_input_config_digest")
    case_input_id = _require_sha256(case_payload.get("case_input_id"), label="case_input_id")
    simulation_case_id = _require_sha256(case_payload.get("simulation_case_id"), label="simulation_case_id")
    export_contract_sha256 = _require_sha256(
        case_payload.get("export_contract_sha256"),
        label="case export_contract_sha256",
    )
    git_commit = source_service.validate_git_commit(case_payload.get("git_commit"))
    profile_id = case_payload.get("simulation_profile")
    if not isinstance(profile_id, str):
        msg = f"Canonical case simulation_profile is malformed: {directory}"
        raise TypeError(msg)
    profile = profiles.resolve_profile(profile_id)
    views = case_payload.get("available_learning_views")
    template = case_payload.get("template")
    if not isinstance(template, dict) or set(template) != {"relative_path", "filename", "sha256"}:
        msg = f"Canonical case template descriptor is malformed: {directory}"
        raise RuntimeError(msg)
    template_relative_path = templates.validate_template_relative_path(
        template["relative_path"],
        label="case template relative_path",
    )
    template_sha256 = _require_sha256(template["sha256"], label="case template sha256")
    if (
        views != list(profile.available_learning_views)
        or case_payload.get("airflow_source") != profile.airflow_source
        or template["filename"] != Path(template_relative_path).name
    ):
        msg = f"Canonical case profile or template descriptor is invalid: {directory}"
        raise RuntimeError(msg)
    material_family = materials.validate_material_family(case_payload.get("material_family"))
    if case_service.compute_case_input_id(case_payload) != case_input_id:
        msg = f"Canonical case-input identity mismatch in {directory}."
        raise RuntimeError(msg)
    if case_service.compute_simulation_case_id(case_payload) != simulation_case_id:
        msg = f"Canonical simulation-case identity mismatch in {directory}."
        raise RuntimeError(msg)
    expected_publication = {
        "stage": stage,
        "simulation_profile": profile.id,
        "batch_id": batch_id,
        "batch_identity": batch_identity,
        "case_id": case_id,
        "case_input_id": case_input_id,
        "simulation_case_id": simulation_case_id,
        "material_family": material_family,
        "git_commit": git_commit,
        "input_generation_id": input_generation_id,
        "template_sha256": template_sha256,
        "scientific_config_digest": scientific_digest,
        "export_contract_sha256": export_contract_sha256,
        "available_learning_views": list(profile.available_learning_views),
        "airflow_source": profile.airflow_source,
        "retention_policy": provenance.get("retention_policy"),
    }
    if any(provenance.get(key) != value for key, value in expected_publication.items()):
        msg = f"Case publication identity mismatch in {directory}."
        raise RuntimeError(msg)
    expected_success = {
        "stage": stage,
        "batch_id": batch_id,
        "case_id": case_id,
        "case_input_id": case_input_id,
        "simulation_case_id": simulation_case_id,
    }
    if any(success.get(key) != value for key, value in expected_success.items()):
        msg = f"Case success identity mismatch in {directory}."
        raise RuntimeError(msg)
    provenance_sha256 = _safe_file_sha256(provenance_path, label="case publication provenance")
    if success.get("provenance_sha256") != provenance_sha256:
        msg = f"Case provenance digest mismatch in {directory}."
        raise RuntimeError(msg)
    artifacts = _admit_artifacts(
        directory,
        provenance,
        validation_depth=validation_depth,
    )
    evidence_name = common.paths.GENERATION_EVIDENCE_DIRNAME
    required = {
        common.paths.GENERATION_RESULT_HDF5_FILENAME,
        f"{evidence_name}/solver.log",
        f"{evidence_name}/timing.json",
        f"{evidence_name}/status.json",
        f"{evidence_name}/execution_provenance.json",
        f"{evidence_name}/processing_provenance.json",
    }
    artifact_names = {artifact.relative_path for artifact in artifacts}
    retention_policy = provenance.get("retention_policy")
    _require_processed_publication_layout(
        directory,
        artifact_names=artifact_names,
        required=required,
        retention_policy=str(retention_policy),
    )
    if not required.issubset(artifact_names):
        msg = f"Processed publication lacks canonical payload or runtime evidence: {directory}"
        raise RuntimeError(msg)
    evidence_directory = directory / evidence_name
    timing = _load_json_object(evidence_directory / "timing.json", label="case timing")
    status = _load_json_object(evidence_directory / "status.json", label="case status")
    execution = _load_json_object(
        evidence_directory / "execution_provenance.json",
        label="case execution provenance",
    )
    processing = _load_json_object(
        evidence_directory / "processing_provenance.json",
        label="case processing provenance",
    )
    _require_processed_success_evidence(
        status,
        execution,
        case_id=case_id,
        simulation_case_id=simulation_case_id,
        directory=directory,
        profile_id=profile.id,
    )
    processing_keys = {
        "schema_kind",
        "case_id",
        "case_input_id",
        "simulation_case_id",
        "mode",
        "solver_git_commit",
        "processing_git_commit",
        "scientific_config_digest",
        "template_sha256",
        "recorded_at",
    }
    if (
        timing.get("git_commit") != processing.get("solver_git_commit")
        or execution.get("git_commit") != processing.get("solver_git_commit")
        or set(processing) != processing_keys
        or processing.get("schema_kind") != "generation_processing_provenance"
        or processing.get("case_id") != case_id
        or processing.get("case_input_id") != case_input_id
        or processing.get("simulation_case_id") != simulation_case_id
        or processing.get("mode") != "initial"
        or not isinstance(processing.get("solver_git_commit"), str)
        or processing.get("scientific_config_digest") != scientific_digest
        or processing.get("template_sha256") != template_sha256
    ):
        msg = f"Processed solver/processing provenance disagrees in {directory}."
        raise RuntimeError(msg)
    source_service.validate_git_commit(processing.get("processing_git_commit"))
    source_service.validate_git_commit(processing.get("solver_git_commit"))
    # The artifact digest above binds case.h5, whose identity attributes the producer read back before publishing.
    return _PublicationEvidence(
        directory=directory.resolve(),
        stage=stage,
        case_payload=case_payload,
        provenance=provenance,
        artifacts=artifacts,
    )


def _require_case_payload_matches_config(
    payload: Mapping[str, Any],
    *,
    directory: Path,
    config: config_contract.GenerationConfig,
    case_index: int,
) -> None:
    """Require admitted case metadata to match one authored configuration."""
    expected = {
        "simulation_profile": config.profile.id,
        "batch_id": config.batch_id,
        "batch_identity": config.batch_identity,
        "scientific_config_digest": config.scientific_config_digest,
        "case_input_config_digest": config.case_input_config_digest,
        "case_id": config.case_id(case_index),
        "case_index": case_index,
        "material_family": config.material_family,
        "domain_profile": config.scientific_values["domain_profile"],
        "sampling_regime": config.sampling_regime,
        "available_learning_views": list(config.profile.available_learning_views),
        "airflow_source": config.profile.airflow_source,
        "template": {
            "relative_path": config.template_relative_path,
            "filename": config.template_path.name,
            "sha256": config.template_sha256,
        },
        "export_contract_sha256": common.serialization.canonical_json_sha256(config.scientific_values["output_contract"]),
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        msg = f"Case scientific identity disagrees with authored configuration: {directory}"
        raise RuntimeError(msg)


def _require_publication_matches_config(
    evidence: _PublicationEvidence,
    *,
    config: config_contract.GenerationConfig,
    case_index: int,
) -> None:
    """Layer exact authored-configuration expectations over admitted evidence."""
    _require_case_payload_matches_config(
        evidence.case_payload,
        directory=evidence.directory,
        config=config,
        case_index=case_index,
    )


def validate_completed_case(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str | None = None,
    validation_depth: ValidationDepth = "full",
    input_reference: admission_service.InputCaseReference | None = None,
) -> dict[str, Any]:
    """Validate one completed case through the authoritative terminal admission."""
    admitted = admit_completed_case(
        config,
        case_index,
        storage_root=storage_root,
        validation_depth=validation_depth,
        input_reference=input_reference,
    )
    return _load_json_object_at_sha256(
        admitted.processed_directory / "provenance.json",
        label="processed case publication provenance",
        expected_sha256=admitted.provenance_sha256,
    )


def admit_completed_case(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str | None = None,
    validation_depth: ValidationDepth = "full",
    input_reference: admission_service.InputCaseReference | None = None,
    git_commit: str | None = None,
) -> TerminalCaseEvidence:
    """
    Admit one independently published completed case.

    Parameters
    ----------
    config : GenerationConfig
        Exact resolved batch configuration that owns the case.
    case_index : int
        Configured case index to admit.
    storage_root : Path | str | None, optional
        Storage root containing the processed case and any retained raw publication.
    validation_depth : {"routine", "full"}, optional
        Integrity depth used for raw and processed publication admission.
    input_reference : InputCaseReference | None, optional
        Exact raw-input evidence already admitted by the caller.
    git_commit : str | None, optional
        Persisted source commit required to match the processed publication.

    Returns
    -------
    TerminalCaseEvidence
        Immutable case-local publication, artifact, HDF5, and metadata evidence.

    Raises
    ------
    FileNotFoundError
        If required processed or durable identity evidence is absent or unsafe.
    ValueError
        If the configured case index or persisted evidence is malformed.
    RuntimeError
        If raw, processed, configuration, or HDF5 identities disagree.

    Notes
    -----
    This admits one terminal case publication only. It does not imply a success
    decision or Dataset publication eligibility.

    """
    validation_depth = _require_validation_depth(validation_depth)
    config.case_id(case_index)
    processed_directory = processed_case_directory(config, case_index, storage_root=storage_root)
    provenance = _load_json_object(processed_directory / "provenance.json", label="processed case publication provenance")
    input_generation_id = common.paths.validate_logical_name(
        provenance.get("input_generation_id"),
        label="processed input_generation_id",
    )
    persisted_raw = raw_case_directory(config, case_index, storage_root=storage_root)
    if persisted_raw.is_symlink() or persisted_raw.parent.is_symlink() or (persisted_raw.exists() and not persisted_raw.is_dir()):
        message = f"Processed publication references unsafe contradictory raw evidence: {persisted_raw}"
        raise RuntimeError(message)
    if git_commit is not None and provenance.get("git_commit") != source_service.validate_git_commit(git_commit):
        message = "Processed publication source commit disagrees with the requested completion source commit."
        raise RuntimeError(message)
    if not persisted_raw.is_dir():
        message = f"Completed case lacks its canonical raw input evidence: {persisted_raw}"
        raise FileNotFoundError(message)
    if input_reference is None:
        raw = _admit_raw_publication_directory(
            persisted_raw,
            validation_depth=validation_depth,
        )
    else:
        raw = _raw_publication_from_reference(input_reference)
        if input_reference.source_id != input_generation_id or raw.directory != persisted_raw.resolve():
            message = "Provided raw input evidence disagrees with the processed publication input-generation identity."
            raise RuntimeError(message)
    processed = _admit_publication_directory(
        processed_directory,
        stage="processed",
        validation_depth=validation_depth,
        raw_evidence=raw,
    )
    _require_publication_matches_config(raw, config=config, case_index=case_index)
    _require_publication_matches_config(processed, config=config, case_index=case_index)
    if raw.case_payload != processed.case_payload:
        message = f"Raw and processed canonical metadata disagree for {config.case_id(case_index)!r}."
        raise RuntimeError(message)
    hdf5_artifacts = tuple(item for item in processed.artifacts if item.relative_path == common.paths.GENERATION_RESULT_HDF5_FILENAME)
    if len(hdf5_artifacts) != 1:
        message = f"Completed case lacks one admitted canonical HDF5: {config.case_id(case_index)!r}."
        raise RuntimeError(message)
    return TerminalCaseEvidence(
        case_index=case_index,
        case_id=config.case_id(case_index),
        material_family=config.material_family,
        case_input_id=str(raw.case_payload["case_input_id"]),
        simulation_case_id=str(raw.case_payload["simulation_case_id"]),
        success_sha256=_safe_file_sha256(
            processed.directory / "_SUCCESS",
            label=f"{config.case_id(case_index)} success marker",
        ),
        provenance_sha256=_safe_file_sha256(
            processed.directory / "provenance.json",
            label=f"{config.case_id(case_index)} publication provenance",
        ),
        case_hdf5_sha256=hdf5_artifacts[0].sha256,
        raw_directory=raw.directory,
        processed_directory=processed.directory,
        hdf5_path=(processed.directory / common.paths.GENERATION_RESULT_HDF5_FILENAME).resolve(),
        raw_artifacts=raw.artifacts,
        processed_artifacts=processed.artifacts,
        _case_metadata_json=_canonical_json_text(raw.case_payload),
    )


def completed_case_is_valid(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str | None = None,
    input_reference: admission_service.InputCaseReference | None = None,
    git_commit: str | None = None,
) -> bool:
    """Return false only when processed completion is absent; corruption fails closed."""
    processed = processed_case_directory(config, case_index, storage_root=storage_root)
    if not (processed / "_SUCCESS").exists():
        raw = raw_case_directory(config, case_index, storage_root=storage_root)
        if raw.exists():
            reference = input_reference or input_service.admit_configured_input_case(
                config,
                case_index,
                storage_root=storage_root,
                git_commit=git_commit,
            )
            _require_publication_matches_config(
                _raw_publication_from_reference(reference),
                config=config,
                case_index=case_index,
            )
        return False
    admit_completed_case(
        config,
        case_index,
        storage_root=storage_root,
        validation_depth="routine",
        input_reference=input_reference,
        git_commit=git_commit,
    )
    return True


def publish_completed_case(
    config: config_contract.GenerationConfig,
    result: ExecutionResult,
    *,
    storage_root: Path | str | None = None,
) -> Path:
    """Atomically publish raw and processed directories without overwriting completion."""
    case_index = int(result.prepared.bundle.case_payload["case_index"])
    storage = workspace_service.resolve_storage_root(storage_root, create=True)
    publication_root = common.paths.resolve_generation_case_publications_directory(
        config.batch_storage_name,
        storage_root=storage,
    )
    staging = workspace_service.create_publication_staging(publication_root)
    processed_stage = staging / common.paths.GENERATION_RESULT_DIRNAME
    raw_destination = result.prepared.canonical_raw_directory
    processed_destination = processed_case_directory(
        config,
        case_index,
        storage_root=storage,
    )
    try:
        _stage_processed_case(config, result, processed_stage)
        existing = _admit_publication_directory(raw_destination, stage="raw")
        _require_publication_matches_config(existing, config=config, case_index=case_index)
        if existing.case_payload["simulation_case_id"] != result.prepared.bundle.simulation_case_id:
            message = f"Canonical raw case belongs to another simulation identity: {raw_destination}"
            raise RuntimeError(message)
        if processed_destination.exists():
            msg = f"Refusing to overwrite existing completed case: {processed_destination}"
            raise FileExistsError(msg)
        processed_destination.parent.mkdir(parents=True, exist_ok=True)
        processed_stage.replace(processed_destination)
    finally:
        workspace_service.cleanup_publication_staging(staging, publication_root=publication_root)
    return processed_destination


def _cleanup_case_scratch(work_directory: Path, work_root: Path) -> None:
    """Remove the scratch of one case; a failure is only logged, because the outcome is recorded and a later node job sweeps the rest."""
    try:
        workspace_service.cleanup_case_workspace(work_directory, work_root=work_root)
    except (OSError, ValueError) as error:
        print(f"Case scratch cleanup failed: {error}", file=sys.stderr, flush=True)


def run_case(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    cores_per_case: int,
    worker_slot: int = 0,
    scheduler_kind: str,
    allocated_node: str | None = None,
    storage_root: Path | str | None = None,
    work_root: Path | str | None = None,
    blocking_lock: bool = True,
    input_reference: admission_service.InputCaseReference | None = None,
) -> CaseRunOutcome:
    """Run or integrity-skip one case, closing scratch after durable outcome evidence."""
    storage = workspace_service.resolve_storage_root(storage_root, create=True)
    progress_reporter = _create_runtime_progress_reporter(scheduler_kind=scheduler_kind, storage_root=storage)
    _update_runtime_progress(progress_reporter, phase="preparing", force=True)
    try:
        initialize_batch_metadata(config, storage_root=storage)
    except BaseException:
        _update_runtime_progress(progress_reporter, phase="failed", terminal=True)
        raise
    lock_path = case_lock_path(config, case_index, storage_root=storage)
    with common.locking.exclusive_file_lock(lock_path, blocking=blocking_lock):
        if completed_case_is_valid(config, case_index, storage_root=storage, input_reference=input_reference):
            _update_runtime_progress(progress_reporter, phase="completed", terminal=True)
            return CaseRunOutcome(
                status="skipped",
                case_id=config.case_id(case_index),
                processed_directory=processed_case_directory(
                    config,
                    case_index,
                    storage_root=storage,
                ),
                work_directory=None,
            )
        prepared: PreparedCase | None = None
        failure_stage = "input"
        try:
            prepared = prepare_case_work_directory(
                config,
                case_index,
                storage_root=storage,
                work_root=work_root,
                input_generation_id=None if input_reference is None else input_reference.source_id,
            )
            failure_stage = "solver"
            result = execute_prepared_case(
                config,
                prepared,
                cores_per_case=cores_per_case,
                worker_slot=worker_slot,
                scheduler_kind=scheduler_kind,
                allocated_node=allocated_node,
                progress_reporter=progress_reporter,
            )
            failure_stage = "publication"
            _update_runtime_progress(progress_reporter, phase="publishing", force=True)
            destination = publish_completed_case(
                config,
                result,
                storage_root=storage,
            )
            _update_runtime_progress(progress_reporter, phase="completed", terminal=True)
        except BaseException as error:
            _update_runtime_progress(progress_reporter, phase="failed", terminal=True)
            scratch = error if isinstance(error, CasePreparationError) else prepared
            processed = processed_case_directory(config, case_index, storage_root=storage)
            wait_exhausted = False
            if isinstance(error, license_service.TemporaryLicenseCapacityError):
                wait_exhausted = _license_wait_seconds(config, scheduler_kind=scheduler_kind) > 0
                if not wait_exhausted:
                    error.runtime_reason = "solver_error"  # decided like any COMSOL solver error
            try:
                if not wait_exhausted and not (processed / "_SUCCESS").exists():
                    record_case_failure(
                        config,
                        case_index,
                        error,
                        worker_slot=worker_slot,
                        scheduler_kind=scheduler_kind,
                        allocated_node=allocated_node,
                        work_directory=None if scratch is None else scratch.work_directory,
                        storage_root=storage,
                        failure_stage=str(getattr(error, "failure_stage", failure_stage)),
                    )
            finally:
                if scratch is not None:
                    _cleanup_case_scratch(scratch.work_directory, scratch.work_root)
            if wait_exhausted:
                print(f"No COMSOL licence seat: {error} The campaign stops after its running cases; run its config again to continue.", flush=True)
                return CaseRunOutcome(
                    status="license_wait_exhausted", case_id=config.case_id(case_index), processed_directory=processed, work_directory=None
                )
            raise
        _cleanup_case_scratch(prepared.work_directory, prepared.work_root)
        return CaseRunOutcome(
            status="completed",
            case_id=config.case_id(case_index),
            processed_directory=destination,
            work_directory=prepared.work_directory,
        )
