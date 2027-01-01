"""Allocate, initialize, execute, resume, and validate saved experiment runs.

Responsibilities:
  - Allocate fresh run leaves exclusively and transition explicit statuses
  - Derive stable labeled seeds and set the process numerics (TF32, cuDNN autotuning, determinism) in one place early
  - Build model, loss, task adapter and optimizer of a config on its loaders, for a run and for the learning-rate test, and the
    normal and rollout part a run trains one after the other
  - Persist immutable run inputs and mutable lifecycle outputs atomically
  - Record every attempt in runtime_sessions: device, driver, precision, and at its end its seconds and committed work
  - Derive the run's total and attempted seconds from its attempts and refuse to continue an earlier attempt schema
  - Admit an existing run once, under its writer lease, and restore its last checkpoint in full before the attempt's first
    write, so a refused continuation changes nothing in the run
  - Continue an unfinished run, interrupted or failed, when a start names it, its full saved identity and training code
    match and its source binding admits the job; report a finished one after the finished-run admission
  - Restart in place, by its own start command, such a run without a checkpoint; ``--resume`` refuses it
  - Record in every finished summary the digests of the files its readers admit, and admit a finished run by them and
    by its rebuilt checkpoint identity
  - Admit a completed trial, which writes no last checkpoint, for its scoring by its best one

Design principles:
  - A start that names an existing run continues it only when its saved science matches; anything else is refused
  - A finished run is never extended: budget, k and schedule belong to its identity and name
  - KeyboardInterrupt and SystemExit end as interrupted, any other error as failed; both continue from their last
    checkpoint, a trial never. A failure to record a failure never replaces the primary error
  - The writer checks what a run records; a reader checks the digests and that the run answers its request
  - A run last executed by a Slurm job in one source tree is continued only in that tree unless the job switched explicitly
  - Config, split, and normalizer artifacts are immutable after fresh creation
  - Best and last checkpoints have distinct enforced lifecycle roles
  - Generic orchestration consumes task/config interfaces without field names

This module does NOT:
  - Define task physics, model architectures, loss formulas, or metric mathematics
  - Continue a run whose saved science differs, or treat observers as authoritative state
  - Render or publish post-training analysis artifacts
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch

from src import common, datasets, domain, learning
from src.common.common_random import derive_subseed
from src.learning.transient import learning_transient_adapter as transient_adapter
from src.learning.transient import learning_transient_start_noise as transient_start_noise
from src.learning.transient.learning_transient_contracts import TransientTensorizerSpec

from . import experiments_console as console
from . import experiments_run_identity as run_identity
from . import experiments_run_registry as run_registry
from . import experiments_tracking as tracking
from . import experiments_wandb_schema as wandb_schema
from .config import experiments_config_loader as config_loader
from .config import experiments_config_naming as config_naming

RUN_DURATION_CONTRACT: dict[str, Any] = {
    "clock": "cumulative_wall_seconds",
    "cumulative_across_resume": True,
    "includes": [
        "prepared_run_local_admission",
        "dataset_loading",
        "normalizer_fit_or_restore",
        "model_and_optimizer_construction",
        "wandb_initialization",
        "training",
        "scheduled_validation",
        "scheduled_physics_monitor",
        "checkpoint_publication",
    ],
    "excludes": ["imports", "caller_preflight_and_run_allocation", "scheduler_queue", "wandb_finalization", "terminal_summary_publication"],
    "coverage": "elapsed_seconds and attempted_train_seconds are null while an attempt in runtime_sessions has no end entry",
    "clock_source": "time.monotonic",
}
# The end entry of one attempt (runtime_sessions[].attempt); its start entry holds the same keys, all null.
_ATTEMPT_KEYS = frozenset({"ended_at", "elapsed_seconds", "train_seconds", "work_at_start", "work_at_end"})
# A failure may end a run before or after it starts running; only training reaches completed or unsuccessful.
FINISHED_RUN_STATUSES = frozenset({"completed", "unsuccessful"})
_FAILURE_RUN_STATUSES = frozenset({"failed", "interrupted"})
# What the same command continues from the last checkpoint, or restarts without one; a trial never.
_UNFINISHED_RUN_STATUSES = frozenset({"running", "interrupted", "failed"})
_TRANSITIONS: dict[str | None, frozenset[str]] = {
    None: frozenset({"initializing"}),
    "initializing": frozenset({"running", *_FAILURE_RUN_STATUSES}),
    "running": frozenset({"running", *FINISHED_RUN_STATUSES, *_FAILURE_RUN_STATUSES}),
    "interrupted": frozenset({"running", "failed"}),
    # Its last checkpoint is intact, so its command continues it; the failure stays in the status history.
    "failed": frozenset({"running"}),
    # A finished run is never extended: another budget is another run.
    "completed": frozenset(),
    # Training ended without an eligible checkpoint; repeating it would repeat the same outcome.
    "unsuccessful": frozenset(),
}
# Every run's component seeds; only a run with start-state noise adds the noise seed.
_SEED_LABELS = ("process", "model_init", "loader", "worker")
_START_NOISE_SEED_LABEL = "start_state_noise"
_MISSING = object()
_MAX_CONFIG_DIFFERENCES = 12
_TRAINING_CONTINUATION_REMEDY = "finish it in its bound source tree or start a new run with --revision <label>"


class RunLifecycleError(RuntimeError):
    """
    Represent a saved-run lifecycle or identity contract violation.

    Raised at allocation, transition, resume, and completed-run admission
    boundaries. It distinguishes invalid persisted run state from configuration
    schema errors and ordinary missing-file failures.
    """


class SourceBindingError(RunLifecycleError):
    """Report an implicit switch of a run or study to another frozen source tree."""


def _run_writer_lock_path(run_dir: Path | str) -> Path:
    """Return the centralized persistent lock path for one canonical run leaf."""
    return common.paths.resolve_run_lock_path(run_dir)


@contextmanager
def run_writer_lease(
    run_dir: Path | str,
    *,
    blocking: bool = False,
) -> Iterator[Path]:
    """
    Hold the exclusive writer lease for one run lifecycle.

    The lock file lives below ``STORAGE_ROOT/03_experiments/.state/runs/locks`` so
    fresh allocation and resume prevalidation can use the same lease before touching run contents.
    Training fails fast by default. Coordinated artifact readers may wait for
    the current run writer by setting ``blocking=True``.

    Parameters
    ----------
    run_dir : Path | str
        Canonical run leaf, which need not exist yet for fresh allocation.
    blocking : bool, optional
        Wait for the current owner when true. Otherwise fail immediately.

    Yields
    ------
    pathlib.Path
        Expanded absolute run path protected by the lease.

    Raises
    ------
    RunLifecycleError
        If a non-blocking lease is already owned by another writer.

    Notes
    -----
    The persistent state-root anchor is not run content and is not removed when
    the lease closes. The underlying OS lock, rather than file existence, owns exclusion.

    """
    path = Path(run_dir).expanduser().resolve(strict=False)
    try:
        with common.locking.exclusive_file_lock(
            _run_writer_lock_path(path),
            blocking=blocking,
        ):
            yield path
    except common.locking.FileLockUnavailableError as error:
        msg = f"Run already has an active writer lease: {path}"
        raise RunLifecycleError(msg) from error


def _utc_now() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC).isoformat()


def build_seed_plan(seed: int, *, start_noise: bool = False) -> dict[str, int]:
    """
    Return the stable labeled seed plan of one run seed.

    Derivation is order-independent and covers process, model initialization,
    loader order and workers; a run with ``start_noise`` adds its noise seed. A
    cryptographic-prefix collision among the labels raises ``RuntimeError``.
    """
    labels = (*_SEED_LABELS, *((_START_NOISE_SEED_LABEL,) if start_noise else ()))
    plan = {label: derive_subseed(seed, label) for label in labels}
    if len(set(plan.values())) != len(plan):
        msg = "Stable labeled seed derivation produced a collision."
        raise RuntimeError(msg)
    return plan


def seed_process(seed: int, *, device: torch.device) -> None:
    """
    Seed process-global RNGs for one already resolved concrete device.

    Python, NumPy process-global, and Torch CPU state are always mutated. CUDA generators
    are seeded only for a concrete CUDA resolution, so CPU execution does not
    probe or initialize CUDA. Invalid device objects raise ``TypeError``.
    """
    if not isinstance(device, torch.device) or device.type not in {"cpu", "cuda"}:
        msg = f"Process seeding requires one concrete CPU or CUDA torch.device, got {device!r}."
        raise TypeError(msg)
    random.seed(seed)
    np.random.seed(seed % (2**32))  # noqa: NPY002 -- exact process-global state is checkpointed
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def configure_numerics(deterministic: bool) -> None:
    """
    Set every process numeric control in this one place: TF32, cuDNN autotuning and the deterministic policy.

    Matrix products and cuDNN convolutions both compute in float32 (no TF32), and cuDNN does not
    autotune its kernels. Measured on an RTX A6000 for FNO, U-NO and RNO in the normal and the rollout part, this costs
    at most about 7 % time per unit against TF32 convolutions with autotuning. ``run.deterministic``
    additionally requests deterministic algorithms and sets the cuBLAS workspace environment contract.
    The attempt's precision records the result. It performs no device selection and rejects
    non-boolean settings.
    """
    if not isinstance(deterministic, bool):
        msg = f"run.deterministic must be boolean, got {deterministic!r}."
        raise TypeError(msg)
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def configure_reproducibility(
    config: Mapping[str, Any],
    *,
    device: torch.device,
) -> dict[str, int]:
    """
    Apply reproducibility policy and seed the concrete process runtime.

    The resolved ``run`` section produces a stable labeled seed plan, then the process
    numerics (:func:`configure_numerics`) and the ``process`` stream are applied. The full
    plan is returned for model, loader, worker, and start-state noise owners.
    """
    run = config.get("run")
    if not isinstance(run, Mapping):
        msg = "Resolved config must contain a run mapping."
        raise TypeError(msg)
    seed_plan = build_seed_plan(int(run["seed"]), start_noise=_uses_start_noise(config))
    configure_numerics(bool(run["deterministic"]))
    seed_process(seed_plan["process"], device=device)
    return seed_plan


def _validated_runtime_device(
    config: Mapping[str, Any],
    resolution: learning.device.DeviceResolution,
) -> torch.device:
    """
    Admit one service resolution against the requested config device policy.

    Requested policy equality is checked without re-resolving availability. The
    concrete decision is returned as a ``torch.device`` for downstream factories.
    """
    run = config.get("run")
    if not isinstance(run, Mapping):
        msg = "Resolved config must contain a run mapping."
        raise TypeError(msg)
    requested = learning.device_policy.validate_device_policy(run.get("device"), path="run.device")
    if resolution.requested_policy != requested:
        msg = f"Runtime device resolution does not match the requested config policy: {resolution.requested_policy!r} != {requested!r}."
        raise ValueError(msg)
    return resolution.device


def _grid_spacing(config: Mapping[str, Any], train_loader: Any) -> tuple[float, float]:
    """
    Return the physical grid spacing ``(spacing_y, spacing_x)`` in metres, rows then columns.

    Every Dataset stores physical coordinate channels (the steady inputs, the
    transient static conditioning) before the Train scaling standardizes them.
    Every case of a Dataset shares one coordinate grid, and the Dataset runtime
    refuses an Evaluation Dataset on another grid or view than Train
    (:func:`datasets.contracts.identity.require_train_grid`), so the first
    training sample defines the spacing on which loss and metrics differentiate
    for every case.
    """
    if config["task"] == "transient_drying":
        key = "static"
        names = tuple(field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.static_spatial_conditioning)
    else:
        key = "x"
        names = domain.tasks.registry.get_task(str(config["task"])).input_names
    sample = train_loader.dataset[0]
    spacing_x, spacing_y = domain.physics.derivatives.infer_uniform_spacing(sample[key][names.index("x")], sample[key][names.index("y")])
    return float(spacing_y), float(spacing_x)


def runtime_session_updates(
    run_dir: Path,
    resolution: learning.device.DeviceResolution,
    *,
    started_at: datetime,
    memory_batch: int,
    session_id: str | None = None,
    tracking_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build summary updates that append one truthful runtime session, the start entry of one attempt.

    Prior sessions remain immutable. Each session records the memory batch its
    attempt split updates with, which stays outside run identity and may change on
    resume, its device facts with the driver version, its precision once the model
    exists, and an ``attempt`` entry whose values stay null until the attempt ends. The
    optional nested tracking state records disabled or pending observer facts without
    importing the W&B SDK.

    Parameters
    ----------
    run_dir : pathlib.Path
        Existing run whose summary supplies prior sessions.
    resolution : learning.device.DeviceResolution
        Truthful requested-versus-concrete runtime decision.
    started_at : datetime
        Session start instant persisted verbatim in ISO form.
    memory_batch : int
        ``training.memory_batch`` of this attempt.
    session_id : str | None, optional
        Caller identity, or a generated opaque ID when omitted.
    tracking_state : Mapping[str, Any] | None, optional
        Initial observer-only state copied into the new session.

    Returns
    -------
    dict[str, Any]
        Summary fields containing latest device facts and append-only sessions.

    """
    current = read_run_summary(run_dir)
    raw_sessions = current.get("runtime_sessions", [])
    if not isinstance(raw_sessions, list) or not all(isinstance(item, Mapping) for item in raw_sessions):
        msg = "Run summary runtime_sessions must be a list of mappings."
        raise RunLifecycleError(msg)
    resolved_session_id = session_id or uuid.uuid4().hex
    if not resolved_session_id:
        msg = "runtime session_id must be non-empty."
        raise ValueError(msg)
    device_metadata = resolution.as_dict()
    session: dict[str, Any] = {
        "session_id": resolved_session_id,
        "started_at": started_at.isoformat(),
        "memory_batch": memory_batch,
        **device_metadata,
        "cuda_driver_version": learning.device.cuda_driver_version(resolution),
        "precision": None,
        "attempt": dict.fromkeys(sorted(_ATTEMPT_KEYS)),
    }
    slurm_provenance = slurm_runtime_provenance()
    if slurm_provenance is not None:
        session["slurm"] = slurm_provenance
    if tracking_state is not None:
        session["tracking"] = copy.deepcopy(dict(tracking_state))
    sessions = [*copy.deepcopy(raw_sessions), session]
    return {
        "runtime_device": device_metadata,
        "runtime_sessions": sessions,
        **_attempt_totals(sessions),
    }


def _attempt_totals(sessions: list[Any]) -> dict[str, Any]:
    """
    Derive a run's total measured and attempted optimisation seconds from its attempts.

    Each total sums the attempts of ``runtime_sessions``; while one attempt has no end
    entry (in progress, or ended without publishing it), both are null and the coverage
    is ``unknown_attempts``, never a sum that counts that attempt as zero.
    """
    attempts = [session["attempt"] for session in sessions]
    complete = all(attempt["ended_at"] is not None for attempt in attempts)
    return {
        "elapsed_seconds": math.fsum(attempt["elapsed_seconds"] for attempt in attempts) if complete else None,
        "attempted_train_seconds": math.fsum(attempt["train_seconds"] for attempt in attempts) if complete else None,
        "duration_coverage": "complete" if complete else "unknown_attempts",
    }


def _require_attempt_history(summary: Mapping[str, Any], run_dir: Path) -> None:
    """
    Refuse to continue a run whose summary was not created under the current duration contract.

    The contract is written once when the summary is created, beside its empty attempt history,
    so a summary of an earlier attempt schema never carries it; a missing or malformed attempt
    history would let a resumed run publish totals that omit earlier attempts.
    """
    sessions = summary.get("runtime_sessions")
    history = isinstance(sessions, list) and all(
        isinstance(session, Mapping) and isinstance(session.get("attempt"), Mapping) and set(session["attempt"]) == _ATTEMPT_KEYS
        for session in sessions
    )
    if summary.get("duration_contract") != RUN_DURATION_CONTRACT or not history:
        msg = f"Run {run_dir} records its attempts in an earlier summary schema; start a new run with --revision <label>."
        raise RunLifecycleError(msg)


def slurm_runtime_provenance() -> dict[str, Any] | None:
    """Return the allocation, source and image evidence the Slurm worker wrote for its job, or ``None`` outside a Slurm ML job."""
    raw = os.environ.get("ML_SLURM_PROVENANCE")
    return None if raw is None else json.loads(raw)


def _merged_session_updates(
    summary: Mapping[str, Any],
    session_id: str,
    updates: Mapping[str, Any],
    *,
    field: str,
) -> list[Any]:
    """
    Return the summary's runtime sessions with ``updates`` merged into one session's ``field`` mapping.

    The session list is deep-copied. Missing/duplicate IDs or a malformed field
    raise ``RunLifecycleError``; a null field (an attempt's precision before the
    model exists) starts empty.
    """
    raw_sessions = summary.get("runtime_sessions")
    if not isinstance(raw_sessions, list):
        msg = "Run summary runtime_sessions must be a list."
        raise RunLifecycleError(msg)
    sessions = copy.deepcopy(raw_sessions)
    matches = [index for index, session in enumerate(sessions) if isinstance(session, Mapping) and session.get("session_id") == session_id]
    if len(matches) != 1:
        msg = f"Expected one runtime session {session_id!r}, found {len(matches)}."
        raise RunLifecycleError(msg)
    index = matches[0]
    session = dict(cast("Mapping[str, Any]", sessions[index]))
    current = session.get(field) or {}
    if not isinstance(current, Mapping):
        msg = f"Runtime session {session_id!r} {field} state must be a mapping."
        raise RunLifecycleError(msg)
    session[field] = {**copy.deepcopy(dict(current)), **copy.deepcopy(dict(updates))}
    sessions[index] = session
    return sessions


def _update_runtime_session_locked(
    run_dir: Path,
    session_id: str,
    updates: Mapping[str, Any],
    *,
    field: str = "tracking",
) -> dict[str, Any]:
    """
    Merge ``updates`` into one runtime session's ``field`` while the caller holds the writer lease.

    The complete summary is atomically replaced; a failed merge raises
    ``RunLifecycleError`` before publication.
    """
    summary = read_run_summary(run_dir)
    summary["runtime_sessions"] = _merged_session_updates(summary, session_id, updates, field=field)
    summary["updated_at"] = _utc_now()
    common.serialization.atomic_write_json(
        common.paths.resolve_run_summary_path(run_dir),
        summary,
    )
    return summary


def _ended_attempt_updates(
    run_dir: Path,
    session_id: str,
    *,
    started: float,
    work: learning.training.loop.AttemptWork,
    budget: learning.training.budget.TrainingBudget | None,
) -> dict[str, Any]:
    """
    Return the summary updates that publish one attempt's end entry and the totals of all attempts.

    The attempt computed every optimisation second its budget gained since its start,
    also for groups after its newest durable state that a resume trains again; before training started it computed none. Its
    committed work is that of its start and of its newest durable state (``AttemptWork``),
    ``None`` when training never started.
    """
    gained = 0.0 if work.at_start is None or budget is None else budget.train_seconds - float(work.at_start["train_seconds"])
    end = {
        "ended_at": _utc_now(),
        "elapsed_seconds": time.monotonic() - started,
        "train_seconds": gained,
        "work_at_start": copy.deepcopy(work.at_start),
        "work_at_end": copy.deepcopy(work.durable),
    }
    sessions = _merged_session_updates(read_run_summary(run_dir), session_id, end, field="attempt")
    return {"runtime_sessions": sessions, **_attempt_totals(sessions)}


def _record_tracking_never_started(run_dir: Path, session_id: str, error: BaseException, message: str) -> None:
    """Record why tracking never started without masking the run's own failure.

    A run that fails before its runtime session exists cannot record this; the
    secondary failure is attached to ``error`` as a note instead of replacing it.
    """
    try:
        _update_runtime_session_locked(
            run_dir,
            session_id,
            {
                "status": "failed_before_start",
                "failed_operation": "local_admission",
                "error_class": type(error).__name__,
                "error_message": message,
            },
        )
    except (RunLifecycleError, FileNotFoundError) as secondary:
        error.add_note(f"Runtime session {session_id!r} could not record this failure: {secondary}")


def initial_tracking_state(config: Mapping[str, Any]) -> dict[str, Any]:
    """
    Build safe initial observer facts before any SDK import or initialization.

    The result records configured project, local workflow, mode, tags, and status
    only. It performs no credential access, network operation, W&B import,
    or mutation of the resolved config.
    """
    settings = cast("Mapping[str, Any]", cast("Mapping[str, Any]", config["tracking"])["wandb"])
    mode = str(settings["mode"])
    raw_tags = settings.get("tags", [])
    tags = list(cast("list[str]", raw_tags)) if isinstance(raw_tags, list) else []
    status = "disabled" if mode == "disabled" else ("offline" if mode == "offline" else "active")
    return {
        "requested_mode": mode,
        "workflow": settings.get("workflow"),
        "project": settings.get("project"),
        "entity": settings.get("entity"),
        "tags": tags,
        "status": status,
    }


def allocate_run_directory(run_dir: Path | str) -> Path:
    """
    Exclusively allocate one fresh run leaf.

    Existing leaves fail before any file inside them is read or written. Parent
    directories may be created as non-run containers.

    Parameters
    ----------
    run_dir : Path | str
        Exact fresh run leaf.

    Returns
    -------
    pathlib.Path
        Newly created absolute leaf.

    Raises
    ------
    FileExistsError
        If the leaf already exists; existing runs continue through run admission instead.

    """
    path = Path(run_dir).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir(exist_ok=False)
    except FileExistsError as error:
        msg = f"Fresh run directory already exists; rerun the same request to continue it: {path}"
        raise FileExistsError(msg) from error
    return path.resolve()


def read_run_summary(run_dir: Path | str) -> dict[str, Any]:
    """
    Load one current run summary without mutation.

    Parameters
    ----------
    run_dir : Path | str
        Exact run leaf containing ``summary.json``.

    Returns
    -------
    dict[str, Any]
        Parsed summary mapping.

    Raises
    ------
    FileNotFoundError
        If the summary is absent.
    RunLifecycleError
        If the JSON is invalid or not an object.

    """
    path = common.paths.resolve_run_summary_path(run_dir)
    if not path.is_file():
        msg = f"Run summary not found: {path}"
        raise FileNotFoundError(msg)
    try:
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        msg = f"Run summary is invalid JSON: {path}: {error}"
        raise RunLifecycleError(msg) from error
    if not isinstance(payload, dict):
        msg = f"Run summary must contain a JSON object: {path}"
        raise RunLifecycleError(msg)
    return payload


def is_trial_config(config: Mapping[str, Any]) -> bool:
    """Return whether a config's recorded run layout names a trial of a study."""
    layout = (config.get("run") or {}).get("layout") or {}
    return layout.get("trial") is not None


def _transition_run_status_locked(
    run_dir: Path | str,
    status: str,
    *,
    updates: Mapping[str, Any] | None = None,
    anew: bool = False,
) -> dict[str, Any]:
    """
    Atomically transition summary.json through the explicit run state machine.

    Parameters
    ----------
    run_dir : Path | str
        Allocated run directory.
    status : str
        Target lifecycle status.
    updates : Mapping[str, Any] | None, optional
        Additional JSON-safe summary fields.
    anew : bool, optional
        Start the state machine anew, as in a fresh leaf, and keep of a restarted leaf's summary only its status history.

    Returns
    -------
    dict[str, Any]
        Newly published summary payload.

    """
    summary_path = common.paths.resolve_run_summary_path(run_dir)
    current: dict[str, Any] = {}
    current_status: str | None = None
    if anew:
        current = {"status_history": read_run_summary(run_dir)["status_history"]}
    elif summary_path.exists():
        current = read_run_summary(run_dir)
        raw_status = current.get("status")
        if not isinstance(raw_status, str):
            msg = f"Run summary has no valid status: {summary_path}"
            raise RunLifecycleError(msg)
        current_status = raw_status
    allowed = _TRANSITIONS.get(current_status, frozenset())
    if status not in allowed:
        msg = f"Invalid run status transition {current_status!r} -> {status!r} for {run_dir}."
        raise RunLifecycleError(msg)

    now = _utc_now()
    history = list(current.get("status_history", []))
    history.append({"status": status, "time": now})
    payload = {
        **current,
        **dict(updates or {}),
        "status": status,
        "status_history": history,
        "updated_at": now,
    }
    payload.setdefault("created_at", now)
    common.serialization.atomic_write_json(summary_path, payload)
    return payload


def transition_run_status(
    run_dir: Path | str,
    status: str,
    *,
    updates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Publish one allowed summary-state transition under the writer lease.

    ``updates`` are merged with status history and timestamps through
    atomic JSON replacement. Unknown or forbidden transitions raise
    ``RunLifecycleError`` without changing the summary.
    """
    with run_writer_lease(run_dir):
        return _transition_run_status_locked(run_dir, status, updates=updates)


def _read_saved_data_artifacts(run_dir: Path | str) -> tuple[datasets.preprocessing.splits.SplitContract, dict[str, Any]]:
    """Read a run's saved split and scaling artifact through their one reader each; an unreadable or inadmissible one is a lifecycle error."""
    try:
        split = datasets.preprocessing.splits.read_saved_split(run_dir)
    except (TypeError, ValueError) as error:
        message = f"Saved split is invalid: {error}"
        raise RunLifecycleError(message) from error
    try:
        artifact = datasets.preprocessing.scaling.read_scaling_artifact(common.paths.resolve_normalizer_path(run_dir))
    except (TypeError, ValueError) as error:
        message = f"Saved scaling artifact is invalid: {error}"
        raise RunLifecycleError(message) from error
    return split, artifact


def _validate_saved_data_contract(
    config: Mapping[str, Any],
    split: datasets.preprocessing.splits.SplitContract,
    normalizer_artifact: Mapping[str, Any],
) -> datasets.preprocessing.normalization.TrainScaling:
    """
    Admit a saved split and scaling artifact against the resolved task config, the same way for both tasks.

    The admitted split must belong to the configured task, Datasets and item expansion: its Train Dataset is
    ``data.train_dataset``, its material-OOD parts are ``data.material_ood_datasets`` in order, followed by the
    training Dataset when that holds fixed OOD cases, and its parameter-OOD part is the training Dataset exactly when
    that holds fixed parameter-OOD cases; its Train subset is ``data.train_subset``.
    The scaling artifact must carry the scaling identity derived from that split, the configured grid stride and
    ``data.flow_reference`` or, for the transient task, the tensorizer. The admitted Train scaling is returned for
    resume, inference, or artifact consumers; a normalizer of an earlier format is refused.
    """
    task = config_loader.validate_resolved_task_contract(config)
    if split.task != task.id:
        msg = "Saved split task identity does not match the resolved config task contract."
        raise RunLifecycleError(msg)
    data = config["data"]
    own = {
        role: (split.train.dataset_id,) if datasets.contracts.partition.evaluation_cases(split.case_partition, role) else ()
        for role in datasets.preprocessing.splits.OOD_SPLIT_ROLES
    }
    expected_ood: dict[datasets.preprocessing.splits.OodRole, tuple[str, ...]] = {
        "material_ood": (*data["material_ood_datasets"], *own["material_ood"]),
        "parameter_ood": own["parameter_ood"],
    }
    if split.train.dataset_id != data["train_dataset"] or any(
        tuple(part.dataset_id for part in split.ood_parts(role)) != expected for role, expected in expected_ood.items()
    ):
        msg = "Saved split Datasets do not match the configured training and material-OOD Datasets."
        raise RunLifecycleError(msg)
    if split.train_subset != data["train_subset"]:
        msg = f"Saved split Train subset {split.train_subset!r} does not match data.train_subset {data['train_subset']!r}."
        raise RunLifecycleError(msg)
    try:
        if task.id == "transient_drying":
            tensorizer = TransientTensorizerSpec.from_mapping(
                {"model_inputs": config["model_inputs"], "temporal_conditioning": config["temporal"]["temporal_conditioning"]}
            )
            extension = cast("Mapping[str, Any]", split.extension)
            if (
                extension["tensorizer"] != tensorizer.selection_dict()
                or extension["sampling"] != datasets.contracts.transient.TransientSamplingSpec.from_mapping(config["temporal"]["sampling"]).as_dict()
                or extension["spatial_view"]["spatial_stride"] != config["data"]["spatial_stride"]
            ):
                msg = "Saved transient split item expansion conflicts with the resolved tensorizer, sampling or spatial stride."
                raise RunLifecycleError(msg)
            preprocessing = datasets.preprocessing.normalization.preprocessing_spec(
                task.id, spatial_view=extension["spatial_view"], tensorizer=tensorizer.as_dict()
            )
        else:
            shape = split.train.dataset["spatial_shape"]
            canonical = (int(shape[0]), int(shape[1]))
            view = datasets.contracts.grid.resolve_spatial_representation(canonical, config["data"]["spatial_stride"]).view_evidence()
            preprocessing = datasets.preprocessing.normalization.preprocessing_spec(task.id, spatial_view=view, flow_reference=data["flow_reference"])
        identity = datasets.preprocessing.scaling.scaling_identity(split, preprocessing)
        state = datasets.preprocessing.scaling.admit_scaling_artifact(normalizer_artifact, identity=identity)
        return datasets.preprocessing.normalization.TrainScaling.from_state_dict(state)
    except (KeyError, TypeError, ValueError) as error:
        message = f"Saved scaling artifact is invalid: {error}"
        raise RunLifecycleError(message) from error


def _different_fields(left: Any, right: Any, *, prefix: str = "") -> list[str]:
    """Return dotted leaf paths whose values differ."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        differences: list[str] = []
        for key in sorted(set(left).union(right), key=str):
            field = f"{prefix}.{key}" if prefix else str(key)
            differences.extend(_different_fields(left.get(key, _MISSING), right.get(key, _MISSING), prefix=field))
        return differences
    return [prefix or "<root>"] if left is _MISSING or right is _MISSING or left != right else []


def validate_resume_config(
    requested_config: Mapping[str, Any],
    saved_config: Mapping[str, Any],
) -> None:
    """
    Validate resume semantics: the request must hold the saved run's full identity.

    The identity (:func:`learning.training.checkpoint.effective_config_identity_payload`)
    includes the budget, k and the schedule, so a run is only continued after an
    interruption and never extended; another budget is another run. The requested
    derived ``run.name`` may differ from the saved name; the saved name remains
    authoritative for that run bundle. ``run.device``, resolved paths and
    the memory batches are execution settings handled separately.
    """
    identity = learning.training.checkpoint.effective_config_identity_payload
    differences = _different_fields(identity(requested_config), identity(saved_config))
    if differences:
        shown = ", ".join(differences[:_MAX_CONFIG_DIFFERENCES])
        suffix = " ..." if len(differences) > _MAX_CONFIG_DIFFERENCES else ""
        msg = (
            f"Requested config is incompatible with the saved run. Differing field(s): {shown}{suffix}. "
            "A run is never extended or changed: another budget, k or schedule is another run. "
            "Pass --revision <label> to start a deliberately separate run."
        )
        raise ValueError(msg)


def _saved_config(run_dir: Path) -> dict[str, Any]:
    """Return a run leaf's validated saved config."""
    return config_loader.validate_resolved_config(config_loader.load_yaml(common.paths.resolve_run_config_path(run_dir)))


def _require_same_run(requested: Mapping[str, Any], saved: Mapping[str, Any], *, unit: str) -> None:
    """Refuse to continue or reuse a saved run whose recorded training code is not the running one or whose identity the request does not hold."""
    try:
        common.code_identity.require_current_implementation(
            learning.training.checkpoint.TRAINING_PROJECTIONS[saved["task"]],
            saved["producer"]["training_sha256"],
            unit="Saved run",
            remedy=_TRAINING_CONTINUATION_REMEDY,
        )
        validate_resume_config(requested, saved)
    except ValueError as error:
        # The reason comes first: the CLI prints a bounded message, and a run's long path would push the reason out.
        msg = f"{error} This request cannot continue {unit}"
        raise RunLifecycleError(msg) from error


def _initial_summary(config: Mapping[str, Any], summary_extra: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the fields of a fresh leaf's initializing summary, also of a restarted one."""
    return {
        "task": str(config["task"]),
        "run_name": str(config["run"]["name"]),
        "objective": dict(config["evaluation"]["objective"]),
        # Every summary records its attempts from creation, so a resume admits only the current history schema.
        "runtime_sessions": [],
        "duration_contract": copy.deepcopy(RUN_DURATION_CONTRACT),
        **dict(summary_extra or {}),
    }


def _prepare_fresh_run_locked(
    config: Mapping[str, Any],
    *,
    run_dir: Path | str | None = None,
    summary_extra: Mapping[str, Any] | None = None,
) -> Path:
    """
    Allocate a fresh leaf and publish its initial summary/config under a lease.

    This internal variant requires its caller to own the destination writer
    lease. If initialization fails after allocation, it best-effort publishes a
    terminal failure while preserving the original exception. A trial owns no
    experiment: its study may repeat a draw, and a run may train the same one.
    """
    destination = Path(run_dir) if run_dir is not None else common.paths.resolve_config_run_dir(config)
    with nullcontext() if is_trial_config(config) else run_registry.reserve(config, destination):
        allocated = allocate_run_directory(destination)
    try:
        transition_run_status(allocated, "initializing", updates=_initial_summary(config, summary_extra))
        config_loader.save_yaml(dict(config), common.paths.resolve_run_config_path(allocated))
    except BaseException as error:
        if common.paths.resolve_run_summary_path(allocated).is_file():
            _mark_failure(allocated, error, status=_failure_status(error))
        raise
    return allocated


def prepare_fresh_run(
    config: Mapping[str, Any],
    *,
    run_dir: Path | str | None = None,
    summary_extra: Mapping[str, Any] | None = None,
) -> Path:
    """
    Allocate and initialize a fresh run while holding its writer lease.

    Parameters
    ----------
    config : Mapping[str, Any]
        Fully resolved immutable experiment config.
    run_dir : Path | str | None, optional
        Exact fresh leaf override. Otherwise resolve from task, run name, and
        output root.
    summary_extra : Mapping[str, Any] | None, optional
        Additional caller-owned lifecycle facts for the initial summary.

    Returns
    -------
    pathlib.Path
        Newly allocated run leaf containing an initializing summary and the
        authoritative immutable ``config.yaml``.

    Raises
    ------
    FileExistsError
        If the leaf already exists; only run admission may continue it.
    RunLifecycleError
        If another writer owns the destination or initialization cannot publish
        an allowed summary transition.
    OSError
        If initial summary or config publication fails.

    Notes
    -----
    The destination is allocated before its initial files are written. A
    post-allocation failure is re-raised after best-effort publication of a
    terminal failed summary. The incomplete leaf is retained for diagnosis and
    never treated as loadable.

    """
    destination = Path(run_dir) if run_dir is not None else common.paths.resolve_config_run_dir(config)
    with run_writer_lease(destination):
        return _prepare_fresh_run_locked(config, run_dir=destination, summary_extra=summary_extra)


def _uses_start_noise(config: Mapping[str, Any]) -> bool:
    """Return whether a resolved run perturbs its start states; only a drying run states ``training.start_state_noise``."""
    return config["training"].get("start_state_noise", 0.0) > 0.0


def _finished_file_digests(run_dir: Path) -> dict[str, str | None]:
    """Return the digests a finished summary records of its config, split, normalizer and history, ``None`` for an absent file."""
    files = {
        "config_sha256": common.paths.resolve_run_config_path(run_dir),
        "split_indices_sha256": common.paths.resolve_split_indices_path(run_dir),
        "normalizer_sha256": common.paths.resolve_normalizer_path(run_dir),
        "history_sha256": learning.training.history.history_path(run_dir),
    }
    return {key: common.serialization.file_sha256(path) if path.is_file() else None for key, path in files.items()}


def _terminal_budget_evidence(budget: Mapping[str, Any]) -> dict[str, Any]:
    """Return the terminal budget a summary records, with crossed points that had no own validation as plan deviation."""
    return {
        "terminal_budget": copy.deepcopy(dict(budget)),
        "validation_plan_deviation": {"skipped_points": list(budget["skipped_points"])},
    }


def _failure_status(error: BaseException) -> str:
    """Return ``interrupted`` for an interrupt and ``failed`` for any other error."""
    return "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"


def _mark_failure(run_dir: Path, error: BaseException, *, status: str, updates: Mapping[str, Any] | None = None) -> None:
    """
    Publish a terminal failure status on the one guarded path that never replaces the primary error.

    A failure, including an interrupt, to publish the status is attached to ``error`` as a note.
    """
    payload = {"error_type": type(error).__name__, "error": str(error), "ended_at": _utc_now(), **dict(updates or {})}
    try:
        transition_run_status(run_dir, status, updates=payload)
    except BaseException as secondary:  # noqa: BLE001 -- see docstring
        error.add_note(f"Terminal status {status!r} was not published: {type(secondary).__name__}: {secondary}")


def _validate_training_result_objective(
    result: Mapping[str, Any],
    objective: Mapping[str, Any],
) -> None:
    """Require the training result to retain the resolved objective identity."""
    if result.get("objective") != objective:
        msg = "Training result objective does not match the resolved experiment objective."
        raise RunLifecycleError(msg)


def _history_binding(config: Mapping[str, Any], identity: Mapping[str, Any], last: Mapping[str, Any] | None) -> dict[str, Any]:
    """Bind a run's history to its identity and to what its last checkpoint counts; a fresh run counts nothing, at step 0."""
    return {
        "task": str(config["task"]),
        "run_name": str(config["run"]["name"]),
        "checkpoint_identity": identity,
        "completed_epoch": 0 if last is None else learning.training.checkpoint.recorded_history_epochs(last),
        "validations": [] if last is None else last["objective_history"],
        "global_step": 0 if last is None else last["global_step"],
    }


def _admit_resume_checkpoints(
    run_dir: Path,
    config: Mapping[str, Any],
    *,
    persisted_config: Mapping[str, Any],
    split_indices: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Return a continuation's last checkpoint, admitted read-only with a best checkpoint that agrees with it and its history.

    It needs no data; the full restore of the last checkpoint needs the built runtime, so the attempt
    runs it before its first write (:func:`_execute_prepared_run_locked`), and truncates the history
    records ahead of the checkpoint only after it.
    """
    checkpoint = learning.training.checkpoint
    identity = checkpoint.build_checkpoint_identity(
        config,
        split_indices,
        normalizer_sha256=common.serialization.file_sha256(common.paths.resolve_normalizer_path(run_dir)),
        persisted_config=persisted_config,
    )
    adapter_expected = config["task"] == "transient_drying"
    last = checkpoint.load_checkpoint(
        common.paths.resolve_last_checkpoint_file(run_dir),
        expected_identity=identity,
        expected_role="last",
        require_best=False,
        adapter_expected=adapter_expected,
        resume=True,
    )
    best_path = common.paths.resolve_best_checkpoint_file(run_dir)
    if last["best_metric"] is None:
        if best_path.exists():
            msg = "Resume run contains a best checkpoint that is inconsistent with last_checkpoint.pt."
            raise RunLifecycleError(msg)
    else:
        best = checkpoint.load_checkpoint(
            best_path, expected_identity=identity, expected_role="best", require_best=True, adapter_expected=adapter_expected
        )
        if any(best[key] != last[key] for key in ("best_metric", "best_epoch", "best_weights")):
            msg = "Resume run best and last checkpoints disagree about selected objective state."
            raise RunLifecycleError(msg)
    learning.training.history.validate_resume_history(run_dir, **_history_binding(config, identity, last))
    return last


@dataclass(frozen=True, slots=True)
class TrainingComponents:
    """
    Hold what one training is made of beside its data.

    ``adapter`` is the transient task adapter, ``loop_scaling`` the steady Train scaling on the device; exactly one is set.
    """

    model: torch.nn.Module
    train_loss: Any
    adapter: transient_adapter.TransientTrainingAdapter | None
    loop_scaling: Any | None
    optimizer: torch.optim.optimizer.Optimizer
    grid_spacing: tuple[float, float]


def validate_training_grids(config: Mapping[str, Any], spatial_shape: tuple[int, int]) -> None:
    """
    Refuse a model whose Fourier modes, in the padded box, exceed one of the grids the run trains on.

    ``spatial_shape`` is the run's grid; ``data.coarse_shares`` adds the coarser ones, of which each must tile the stored grid.
    """
    data = config["data"]
    shapes = datasets.contracts.grid.training_shapes(spatial_shape, spatial_stride=data["spatial_stride"], coarse_shares=data["coarse_shares"])
    for shape in shapes:
        try:
            learning.models.factory.validate_model_spatial_shape(config, shape)
        except ValueError as error:
            msg = f"The model does not fit the training grid {shape}: {error}"
            raise ValueError(msg) from error


def build_training_components(
    config: dict[str, Any],
    dataloaders: Mapping[str, Any],
    *,
    seed_plan: Mapping[str, int],
    device: torch.device,
    startup_callback: Callable[[str, Mapping[str, Any]], None],
) -> TrainingComponents:
    """
    Seed the model initialization and build model, loss, task adapter and optimizer of a resolved config on its loaders.

    A run and the learning-rate test both train what this returns. ``startup_callback`` receives the model phases.
    """
    train_scaling = dataloaders["scaling"]
    is_transient = config["task"] == "transient_drying"
    seed_process(seed_plan["model_init"], device=device)
    model_started = time.perf_counter()
    startup_callback("model_build_start", {"model_kind": config["model"]["kind"]})
    validate_training_grids(config, train_scaling.spatial_shape)
    model = learning.models.factory.build_model(config, device=device)
    startup_callback("model_cuda_ready", {"device": str(device), "seconds": time.perf_counter() - model_started})
    # The relative H1 metrics and the physics losses of both tasks differentiate on the Train grid.
    grid_spacing = _grid_spacing(config, dataloaders["train"])
    # The transient residuals use the fixed values the training Dataset's Sources were simulated with.
    fixed_values = (
        datasets.packages.reproduction.dataset_scientific_fixed_values(
            config["task"], config["data"]["train_dataset"], storage_root=config_loader.dataset_storage_root(config)
        )
        if is_transient and config["loss"]["physics"]["enabled"]
        else None
    )
    train_loss = learning.losses.factory.build_training_loss(config, grid_spacing=grid_spacing, fixed_values=fixed_values)
    device_scaling = train_scaling.to(device)
    # The data loss weights vector terms by the Train scales, and the steady physics loss rebuilds physical views with exactly them.
    train_loss.set_scaling(device_scaling)
    adapter = None
    if is_transient:
        start_noise = None
        if _uses_start_noise(config):
            start_noise = transient_start_noise.StartStateNoise(
                strength=float(config["training"]["start_state_noise"]),
                increment_std=transient_start_noise.fit_increment_std(
                    dataloaders["train"].dataset.iter_stored_cases(), time_steps_h=config["data"]["time_steps_h"]
                ),
                seed=seed_plan[_START_NOISE_SEED_LABEL],
            )
        adapter = transient_adapter.build_transient_training_adapter(config, scaling=train_scaling, device=device, start_noise=start_noise)
    return TrainingComponents(
        model=model,
        train_loss=train_loss,
        adapter=adapter,
        loop_scaling=None if is_transient else device_scaling,
        optimizer=learning.training.optim.build_optimizer(model, config),
        grid_spacing=grid_spacing,
    )


def build_training_parts(
    config: Mapping[str, Any],
    dataloaders: Mapping[str, Any],
    budget: learning.training.budget.TrainingBudget,
    optimizer: torch.optim.optimizer.Optimizer,
) -> tuple[learning.training.loop.TrainingPart, ...]:
    """Return the parts a run trains one after the other: the normal one and, where its budget has a switch, the rollout one."""
    build_scheduler, part = learning.training.optim.build_scheduler, learning.training.loop.TrainingPart
    end = budget.total if budget.switch is None else budget.switch
    normal = part("normal", 0, end, dataloaders["train"], build_scheduler(optimizer, config))
    if budget.switch is None:
        return (normal,)
    schedule = build_scheduler(optimizer, config, lr_scale=config["training"]["rollout"]["lr_scale"])
    return normal, part("rollout", end, budget.total, dataloaders["rollout"], schedule)


def _execute_prepared_run_locked(  # noqa: C901, PLR0915
    config: dict[str, Any],
    *,
    run_dir: Path,
    persisted_config: Mapping[str, Any] | None = None,
    saved_split_indices: dict[str, Any] | None = None,
    restored_scaling_artifact: Mapping[str, Any] | None = None,
    saved_last: dict[str, Any] | None = None,
    summary_extra: Mapping[str, Any] | None = None,
    device_resolution: learning.device.DeviceResolution,
) -> dict[str, Any]:
    """
    Build and execute one fresh or continued run in an allocated leaf.

    Authoritative data, split, normalizer, model, objective and device identity
    are admitted before optional W&B initialization. Local files and checkpoint
    state remain authoritative; an observer that fails after it never ends the run.

    Fresh execution atomically publishes fitted normalizer and split artifacts.
    A continuation (``saved_last``, its admitted last checkpoint) requires the
    identical admitted scaling and unchanged membership, and builds its runtime and
    restores its last checkpoint in full before its first write, the running status,
    so one that ends there leaves the run unchanged. The helper owns status transitions,
    factories, checkpoint execution, terminal digests, observer finalization, and the
    guarded failure publication, while its caller retains the exclusive writer lease.
    """
    attempt_started = time.monotonic()
    start_time = datetime.now(UTC)
    operational_timing: dict[str, Any] = {"scope": "current_attempt"}
    # Filled by the training loop at its start and at every durable state, so an exceptional end still publishes the committed work.
    attempt_work = learning.training.loop.AttemptWork()
    budget: learning.training.budget.TrainingBudget | None = None
    started = False
    runtime_session_id = uuid.uuid4().hex
    tracker: tracking.WandbSession | None = None
    tracking_status = "failed"
    tracking_result: Mapping[str, Any] | None = None
    tracking_error: BaseException | None = None
    tracking_initialization_attempted = False
    tracking_enabled = config["tracking"]["wandb"]["mode"] != "disabled"
    console_reporter = console.ConsoleReporter(
        config=config,
        run_dir=run_dir,
        resume=saved_last is not None,
        study_name=str(summary_extra["study_name"]) if summary_extra and "study_name" in summary_extra else None,
        trial_number=int(summary_extra["trial_number"]) if summary_extra and "trial_number" in summary_extra else None,
    )
    # The job's logs are linked into the folder named as their owner; a trial's logs belong to its study.
    names_log_owner = not is_trial_config(config)
    try:
        # A fresh run is named before any check can fail it, so a failed run keeps its logs.
        if names_log_owner and saved_last is None:
            common.paths.record_job_log_owner(run_dir)
        device = _validated_runtime_device(config, device_resolution)
        seed_plan = build_seed_plan(int(config["run"]["seed"]), start_noise=_uses_start_noise(config))

        def start_attempt() -> None:
            """Publish the running status with the attempt's start entry, the attempt's first change to the run."""
            nonlocal started
            updates = {
                "started_at": start_time.isoformat(),
                "operational_timing": copy.deepcopy(operational_timing),
                "seed_plan": seed_plan,
                "deterministic": bool(config["run"]["deterministic"]),
                **dict(summary_extra or {}),
                **runtime_session_updates(
                    run_dir,
                    device_resolution,
                    started_at=start_time,
                    memory_batch=int(config["training"]["memory_batch"]),
                    session_id=runtime_session_id,
                    tracking_state=initial_tracking_state(config),
                ),
            }
            transition_run_status(run_dir, "running", updates=updates)
            started = True

        if saved_last is None:
            start_attempt()
        configure_reproducibility(config, device=device)
        is_transient = config["task"] == "transient_drying"
        console_reporter.startup(resolved_device=str(device))
        console_reporter.startup_phase("data_setup_start", {"spatial_stride": config["data"]["spatial_stride"]})

        def persist_split(resolved: Mapping[str, Any]) -> None:
            """Save exact Experiment membership before any scaler is fitted."""
            common.serialization.atomic_torch_save(dict(resolved), common.paths.resolve_split_indices_path(run_dir))

        dataloaders = config_loader.create_dataloaders_from_config(
            config,
            split_indices=saved_split_indices,
            scaling_artifact=restored_scaling_artifact,
            seed_plan=seed_plan,
            startup_callback=console_reporter.startup_phase,
            split_persist_callback=persist_split if saved_last is None else None,
        )
        train_scaling = dataloaders["scaling"]
        split_indices = dataloaders["split_indices"]

        if saved_last is None:
            common.serialization.atomic_torch_save(dataloaders["scaling_artifact"], common.paths.resolve_normalizer_path(run_dir))

        components = build_training_components(
            config, dataloaders, seed_plan=seed_plan, device=device, startup_callback=console_reporter.startup_phase
        )
        model, train_loss, adapter, optimizer = components.model, components.train_loss, components.adapter, components.optimizer
        eval_metrics = learning.metrics.metrics.build_evaluation_metrics(
            config,
            device=device,
            output_scales=train_scaling.physical_state.scale,
            grid_spacing=components.grid_spacing,
        )
        weight_average = learning.training.optim.build_weight_average(model, config)
        identity = learning.training.checkpoint.build_checkpoint_identity(
            config,
            split_indices,
            normalizer_sha256=common.serialization.file_sha256(common.paths.resolve_normalizer_path(run_dir)),
            persisted_config=persisted_config,
        )
        budget = learning.training.budget.training_budget(config)
        parts = build_training_parts(config, dataloaders, budget, optimizer)

        if saved_last is not None:
            continued = next(part for part in parts if part.name == saved_last["training_part"])
            # A last checkpoint whose model, optimizer, schedule, strict loss, adapter, budget, sampler or RNG state does not
            # restore ends the continuation before the attempt's first write.
            learning.training.checkpoint.restore_checkpoint(
                saved_last,
                expected_identity=identity,
                model=model,
                optimizer=optimizer,
                scheduler=continued.scheduler,
                loss=train_loss,
                train_loader=continued.loader,
                budget=budget,
                adapter=adapter,
                weight_average=weight_average,
            )
            start_attempt()
            # Named only now: the job's logs linked into a refused continuation would change it.
            if names_log_owner:
                common.paths.record_job_log_owner(run_dir)
        _update_runtime_session_locked(run_dir, runtime_session_id, learning.training.loop.attempt_precision(model), field="precision")
        # Both tasks keep the history: a resume reconciles it to the records its restored last checkpoint counts.
        initial_history = learning.training.history.reconcile_history(run_dir, **_history_binding(config, identity, saved_last))
        history_callback = learning.training.history.make_epoch_state_callback(
            run_dir,
            task=str(config["task"]),
            run_name=str(config["run"]["name"]),
            checkpoint_identity=identity,
            initial_history=initial_history,
        )

        def state_updater(updates: Mapping[str, Any]) -> None:
            """Persist W&B observer facts while the run writer lease is already held."""
            _update_runtime_session_locked(
                run_dir,
                runtime_session_id,
                updates,
            )

        transient_scaling_payload: Mapping[str, Any] | None = None
        if is_transient:
            # The summary carries the scaling identity and evidence without its statistics; the digest binds those.
            transient_scaling_payload = {key: value for key, value in train_scaling.state_dict().items() if key != "groups"}
            transient_scaling_payload["semantic_digest"] = train_scaling.digest
        monitor_membership = tracking.build_monitor_membership(config, split_indices)
        if monitor_membership is not None:
            state_updater({"monitor": monitor_membership})

        persisted_run_id: str | None = None
        previous_last_logged_step: int | None = None
        previous_last_logged_point: int | None = None
        if tracking_enabled and saved_last is not None:
            persisted_run_id, previous_last_logged_step, previous_last_logged_point = tracking.persisted_wandb_identity(read_run_summary(run_dir))

        semantic_config: Mapping[str, Any] | None = None
        if tracking_enabled:
            semantic_config = tracking.build_semantic_config(
                config,
                split_indices=split_indices,
                split_indices_sha256=common.serialization.file_sha256(common.paths.resolve_split_indices_path(run_dir)),
                normalizer_sha256=common.serialization.file_sha256(common.paths.resolve_normalizer_path(run_dir)),
                checkpoint_identity=identity,
                model=model,
                device_metadata=device_resolution.as_dict(),
                duration_contract=RUN_DURATION_CONTRACT,
                transient_scaling=transient_scaling_payload,
                tuning_context=(dict(summary_extra) if summary_extra and "study_name" in summary_extra else None),
            )

        tracking_initialization_attempted = True
        tracker = tracking.initialize_wandb(
            config,
            run_dir=run_dir,
            semantic_config=semantic_config,
            resume=saved_last is not None,
            persisted_run_id=persisted_run_id,
            previous_last_logged_step=previous_last_logged_step,
            previous_last_logged_point=previous_last_logged_point,
            state_updater=state_updater,
        )

        console_reporter.startup_phase("training_start", {"updates_per_epoch": parts[0].sampler.updates_per_epoch})
        result = learning.training.loop.train_loop(
            config=config,
            device=device,
            model=model,
            optimizer=optimizer,
            parts=parts,
            eval_loader=dataloaders["eval"],
            train_loss=train_loss,
            eval_metrics=eval_metrics,
            scaling=components.loop_scaling,
            save_dir=run_dir,
            resume_from=saved_last,
            event_callback=tracking.combine_event_callbacks(console_reporter.event, tracking.event_callback(tracker)),
            checkpoint_identity=identity,
            adapter=adapter,
            epoch_state_callback=history_callback,
            operational_timing=operational_timing,
            attempt_work=attempt_work,
            budget=budget,
            weight_average=weight_average,
        )
        result["operational_timing"] = operational_timing
        if result["best_epoch"] is None:
            # A run without an eligible checkpoint (diverged or no eligible point) ends unsuccessful, never resumed.
            last_file = common.paths.resolve_last_checkpoint_file(run_dir)
            terminal_updates = {
                "checkpoint_identity": copy.deepcopy(identity),
                "completed_epoch": result["completed_epoch"],
                "global_step": result["global_step"],
                "training_work": dict(result["training_work"]),
                "training_units": dict(result["training_units"]),
                "best_epoch": result["best_epoch"],
                "best_metric": result["best_metric"],
                "terminal_epoch": result["terminal_epoch"],
                "training_outcome": copy.deepcopy(result["training_outcome"]),
                **_terminal_budget_evidence(result["budget"]),
                "operational_timing": copy.deepcopy(operational_timing),
                **_finished_file_digests(run_dir),
                "last_checkpoint_sha256": common.serialization.file_sha256(last_file) if last_file.is_file() else None,
                "ended_at": datetime.now(UTC).isoformat(),
                "error": None,
                "error_type": None,
                **_ended_attempt_updates(run_dir, runtime_session_id, started=attempt_started, work=attempt_work, budget=budget),
            }
            transition_run_status(run_dir, "unsuccessful", updates=terminal_updates)
            tracking_status = "unsuccessful"
            tracking_result = result
            return result
        objective = config_loader.get_resolved_objective(config)
        _validate_training_result_objective(result, objective)
        best_validation = learning.training.history.best_validation(run_dir)
        result["selected_epoch"] = result["best_epoch"]
        result["selected_metrics"] = {
            key: value for source, value in best_validation.items() if (key := wandb_schema.selected_summary_key(source)) is not None
        }
        end_time = datetime.now(UTC)
        result["phase_seconds"] = console_reporter.final(result, total_wall_seconds=time.monotonic() - attempt_started)
        transient_completion_evidence: dict[str, Any] = {}
        if transient_scaling_payload is not None:
            transient_completion_evidence = {
                "transient_scaling": copy.deepcopy(dict(transient_scaling_payload)),
                "spatial_view": copy.deepcopy(dict(dataloaders["spatial_view"])),
            }
        # A trial writes no last checkpoint, so its summary names none.
        last_checkpoint_evidence = (
            {}
            if is_trial_config(config)
            else {
                "last_checkpoint": common.paths.RUN_LAST_CHECKPOINT_FILENAME,
                "last_checkpoint_sha256": common.serialization.file_sha256(common.paths.resolve_last_checkpoint_file(run_dir)),
            }
        )
        completed_updates = {
            "task": config["task"],
            "run_name": config["run"]["name"],
            "model_kind": config["model"]["kind"],
            "model_parameter_counts": tracking.model_parameter_counts(model),
            "objective": objective,
            "best_epoch": result["best_epoch"],
            "best_metric": result["best_metric"],
            "selected_epoch": result["selected_epoch"],
            "selected_metrics": copy.deepcopy(result["selected_metrics"]),
            "terminal_epoch": result["terminal_epoch"],
            "terminal_metrics": copy.deepcopy(result["terminal_metrics"]),
            "training_outcome": copy.deepcopy(result["training_outcome"]),
            "completed_epoch": result["completed_epoch"],
            "global_step": result["global_step"],
            "training_work": dict(result["training_work"]),
            "training_units": dict(result["training_units"]),
            "best_checkpoint": "best_checkpoint.pt",
            **_finished_file_digests(run_dir),
            "best_checkpoint_sha256": common.serialization.file_sha256(common.paths.resolve_best_checkpoint_file(run_dir)),
            **last_checkpoint_evidence,
            # The producer identity binds the history, and saved artifacts are read against it in any environment.
            "checkpoint_identity": copy.deepcopy(identity),
            "effective_config_digest": identity["effective_config_digest"],
            "operational_timing": copy.deepcopy(operational_timing),
            "ended_at": end_time.isoformat(),
            "error": None,
            "error_type": None,
            **transient_completion_evidence,
            **dict(summary_extra or {}),
            **_terminal_budget_evidence(result["budget"]),
            **_ended_attempt_updates(run_dir, runtime_session_id, started=attempt_started, work=attempt_work, budget=budget),
        }
        transition_run_status(run_dir, "completed", updates=completed_updates)
        tracking_status = "completed"
        tracking_result = result
    except BaseException as error:
        tracking_status, tracking_error = _failure_status(error), error
        if saved_last is not None and not started:
            # A continuation that ends before its attempt started changes nothing in the run.
            console_reporter.failure(error, status=tracking_status)
            raise
        if tracking_enabled and tracker is None and not tracking_initialization_attempted:
            _record_tracking_never_started(
                run_dir,
                runtime_session_id,
                error,
                f"Local run {'was interrupted' if tracking_status == 'interrupted' else 'admission failed'} before tracking initialization.",
            )
        ended: dict[str, Any] = {}
        if started:
            try:
                ended = _ended_attempt_updates(run_dir, runtime_session_id, started=attempt_started, work=attempt_work, budget=budget)
            except BaseException as secondary:  # noqa: BLE001 -- the attempt's own failure must propagate; its start entry then stays unknown
                error.add_note(f"The attempt's end entry was not recorded: {type(secondary).__name__}: {secondary}")
        durable = attempt_work.durable
        _mark_failure(
            run_dir,
            error,
            status=tracking_status,
            updates={
                "started_at": start_time.isoformat(),
                **ended,
                "operational_timing": copy.deepcopy(operational_timing),
                # Only the work a continuation restores is committed; groups after it are in the attempt's train_seconds.
                **({"training_work": {key: durable[key] for key in sorted(learning.training.checkpoint.TRAINING_WORK_KEYS)}} if durable else {}),
            },
        )
        console_reporter.failure(error, status=tracking_status)
        raise
    finally:
        if tracker is not None:
            local_summary: Mapping[str, Any] | None = None
            with suppress(Exception):
                local_summary = read_run_summary(run_dir)
            tracker.finish(
                status=tracking_status,
                result=tracking_result,
                local_summary=local_summary,
                error=tracking_error,
            )
    return result


def execute_prepared_run(
    config: dict[str, Any],
    *,
    run_dir: Path,
    summary_extra: Mapping[str, Any] | None = None,
    device_resolution: learning.device.DeviceResolution,
) -> dict[str, Any]:
    """
    Execute a prepared fresh run under its exclusive writer lease.

    Parameters
    ----------
    config : dict[str, Any]
        Fully resolved config that the prepared run leaf saved as its identity.
    run_dir : pathlib.Path
        Already initialized run leaf whose lifecycle this call exclusively owns.
    summary_extra : Mapping[str, Any] | None, optional
        Caller-owned facts merged into lifecycle publications.
    device_resolution : learning.device.DeviceResolution
        Concrete service-resolved device and serializable runtime metadata.

    Returns
    -------
    dict[str, Any]
        Completed training result with objective, history, and checkpoint facts.

    Raises
    ------
    RunLifecycleError
        If the writer lease, saved data, checkpoint identity, objective result,
        or lifecycle transition violates the admitted run contract.
    BaseException
        Runtime construction, W&B initialization, training and interruption
        failures are re-raised unchanged after the terminal publication;
        ``KeyboardInterrupt`` and ``SystemExit`` publish ``interrupted``.

    Notes
    -----
    Fresh execution atomically publishes split and normalizer state before model
    construction. The best checkpoint remains the selected inference source.
    Local summary/checkpoint publication is authoritative. A requested W&B
    session that cannot start fails the run before its first epoch; a W&B
    failure after that is one console warning and never ends the run.

    This is a lower-level service for callers that already prepared lifecycle
    state, a trial of a study. Normal CLI/notebook launches should prefer
    :func:`run_experiment`, the only path that continues a run: its admission
    reads the saved config, split and normalizer from the run itself.

    """
    with run_writer_lease(run_dir):
        return _execute_prepared_run_locked(
            config,
            run_dir=run_dir,
            summary_extra=summary_extra,
            device_resolution=device_resolution,
        )


def _require_completed_status(path: Path) -> None:
    """Refuse any other lifecycle status with one diagnostic, before payload files are required.

    A run without a summary is left to the callers' missing-file diagnostics.
    """
    if not common.paths.resolve_run_summary_path(path).is_file():
        return
    status = read_run_summary(path).get("status")
    if status != "completed":
        # An unsuccessful run ended at its budget without an eligible checkpoint; resuming it cannot give it a result.
        advice = "It ended without an eligible checkpoint and has no result." if status == "unsuccessful" else "Resume the run to completion first."
        msg = f"Run must be completed, got status {status!r}: {path}. {advice}"
        raise RunLifecycleError(msg)


def _validate_evaluable_run_unlocked(
    run_dir: Path | str,
    *,
    purpose: Literal["execution", "saved_artifacts"] = "execution",
) -> dict[str, Any]:
    """Validate completed evaluation evidence while the caller excludes writers.

    Any other lifecycle status is refused: evaluation never reads partial results.
    """
    path = Path(run_dir).expanduser().resolve()
    _require_completed_status(path)
    missing = common.paths.missing_evaluable_run_files(path)
    if missing:
        names = ", ".join(item.name for item in missing)
        if common.paths.resolve_best_checkpoint_file(path) in missing:
            msg = f"Evaluable run has no valid best checkpoint: {path}. Missing: {names}."
        else:
            msg = f"Run lacks required evaluation evidence: {path}. Missing: {names}."
        raise RunLifecycleError(msg)
    return _validate_completed_run(path, purpose=purpose)


@contextmanager
def run_reader_lease(run_dir: Path | str) -> Iterator[Path]:
    """Hold a shared fail-fast reader lease that excludes lifecycle writers."""
    path = Path(run_dir).expanduser().resolve(strict=False)
    try:
        with common.locking.shared_file_lock(_run_writer_lock_path(path), blocking=False):
            yield path
    except common.locking.FileLockUnavailableError as error:
        msg = f"Run has an active writer lease and cannot be evaluated: {path}"
        raise RunLifecycleError(msg) from error


@contextmanager
def evaluable_run_lease(run_dir: Path | str) -> Iterator[dict[str, Any]]:
    """Hold a shared read lease and yield validated completed-run evaluation evidence."""
    with run_reader_lease(run_dir) as path:
        yield _validate_evaluable_run_unlocked(path)


@contextmanager
def saved_artifact_run_lease(run_dir: Path | str) -> Iterator[dict[str, Any]]:
    """Admit persisted run evidence only for reading already published artifacts.

    Only completed runs are admitted. This lease establishes no resume, inference,
    or artifact-generation authority.
    The run is validated like an execution run, except that the numerical
    environment is the one its summary recorded, so a run copied to another
    machine stays readable;
    payload readers retain their own schema, provenance, membership, hash, and
    containment admission.
    """
    with run_reader_lease(run_dir) as path:
        required = common.paths.resolve_current_run_required_paths(path)
        if any(item.is_symlink() for item in required):
            msg = "Saved artifact run evidence must contain regular bundle-local files."
            raise RunLifecycleError(msg)
        yield _validate_evaluable_run_unlocked(path, purpose="saved_artifacts")


def validate_evaluable_run(run_dir: Path | str) -> dict[str, Any]:
    """
    Validate a completed run for best-checkpoint evaluation under a reader lease.

    Runs in any other lifecycle status (``unsuccessful``, ``interrupted``, ...)
    are refused: resume them to completion before evaluating.
    """
    with evaluable_run_lease(run_dir) as admitted:
        return admitted


def validate_completed_run(run_dir: Path | str) -> dict[str, Any]:
    """
    Validate and return the completed/loadable run contract.

    The run's files must have the digests its terminal summary recorded, and its
    checkpoints the identity its saved config, split and normalizer rebuild. The
    values in the summary are the writer's and are not compared again. This is the
    common gate used by inference and normal artifact generation.

    Parameters
    ----------
    run_dir : Path | str
        Candidate completed run leaf.

    Returns
    -------
    dict[str, Any]
        Validated summary, config, split/normalizer state, checkpoint identity,
        distinct best/last checkpoint payloads, and the ``history``.

    Raises
    ------
    RunLifecycleError
        If the status is not completed, or a required file is absent or differs from its recorded digest or identity.

    Notes
    -----
    Validation is read-only and loads checkpoints on CPU. It does not acquire a
    writer lease, initialize a runtime device, or repair incompatible artifacts.
    A trial (its saved config records ``run.layout.trial``) never writes a last
    checkpoint, so its ``last_checkpoint`` is ``None``; its study deletes the best
    one after the scoring, and from then on the trial is refused here.

    """
    return _validate_completed_run(run_dir, purpose="execution")


def validate_finished_run(run_dir: Path | str) -> dict[str, Any]:
    """
    Admit a run whose training ended: completed with its selected checkpoint, or unsuccessful without one.

    A completed run is validated in full (:func:`validate_completed_run`), an unsuccessful one by the
    digests its summary recorded; it has nothing to load. Returns at least ``run_dir``, ``summary`` and ``config``.
    """
    path = Path(run_dir)
    summary = read_run_summary(path)
    if summary.get("status") != "unsuccessful":
        return validate_completed_run(path)
    _require_recorded_digests(path, summary)
    last = common.paths.resolve_last_checkpoint_file(path)
    # A run that committed no optimizer group has no last checkpoint.
    if summary["last_checkpoint_sha256"] != (common.serialization.cached_file_sha256(last) if last.is_file() else None):
        msg = f"Unsuccessful run last checkpoint digest mismatch: {path}"
        raise RunLifecycleError(msg)
    return {"run_dir": path, "summary": summary, "config": _saved_config(path)}


def _require_recorded_digests(path: Path, summary: Mapping[str, Any]) -> None:
    """Require a finished run's config, split, normalizer and history to be the files its terminal summary recorded."""
    for label, digest in _finished_file_digests(path).items():
        if summary.get(label) != digest:
            msg = f"Finished run {label} mismatch: {path}"
            raise RunLifecycleError(msg)


def _validate_completed_run(
    run_dir: Path | str,
    *,
    purpose: Literal["execution", "saved_artifacts"],
) -> dict[str, Any]:
    """
    Admit a completed run by its recorded digests and rebuilt identity, for execution or saved artifact reading.

    Saved artifact reading takes the numerical environment from the summary's recorded identity, the rest of which the
    saved config, split and normalizer must rebuild.
    """
    path = Path(run_dir)
    _require_completed_status(path)
    checkpoints: dict[Literal["best", "last"], Path] = {
        "best": common.paths.resolve_best_checkpoint_file(path),
        "last": common.paths.resolve_last_checkpoint_file(path),
    }
    missing = list(common.paths.missing_current_run_files(path))
    if checkpoints["last"] in missing and common.paths.resolve_run_config_path(path) not in missing and is_trial_config(_saved_config(path)):
        missing.remove(checkpoints.pop("last"))  # a trial never resumes and writes none
    if missing:
        names = ", ".join(item.name for item in missing)
        msg = f"Run is incomplete and not loadable: {path}. Missing: {names}."
        raise RunLifecycleError(msg)
    summary = read_run_summary(path)
    _require_recorded_digests(path, summary)
    config = _saved_config(path)
    split, normalizer_artifact = _read_saved_data_artifacts(path)
    split_indices = split.as_payload()
    normalizer_state = _validate_saved_data_contract(config, split, normalizer_artifact)
    checkpoint = learning.training.checkpoint
    identity = checkpoint.build_checkpoint_identity(config, split_indices, normalizer_sha256=summary["normalizer_sha256"], persisted_config=config)
    if purpose == "saved_artifacts":
        recorded = summary["checkpoint_identity"]
        identity["numerical_environment"] = recorded["numerical_environment"]
        if recorded != identity:
            msg = f"Completed run summary checkpoint identity disagrees with its saved config, split and normalizer: {path}"
            raise RunLifecycleError(msg)
    payloads: dict[str, dict[str, Any]] = {}
    for role, file in checkpoints.items():
        # Checkpoints are deserialized with full pickle support, so the recorded digest is compared before the load.
        if summary[f"{role}_checkpoint_sha256"] != common.serialization.cached_file_sha256(file):
            msg = f"Completed run {role} checkpoint digest mismatch: {path}"
            raise RunLifecycleError(msg)
        payloads[role] = checkpoint.load_checkpoint(
            file,
            expected_identity=identity,
            expected_role=role,
            require_best=True,
            adapter_expected=config["task"] == "transient_drying",
        )
    return {
        "run_dir": path,
        "summary": summary,
        "config": config,
        "split_indices": split_indices,
        "scientific_run_name": str(config["run"]["name"]),
        "storage_alias": path.name,
        "effective_config_digest": identity["effective_config_digest"],
        "history": json.loads(learning.training.history.history_path(path).read_text(encoding="utf-8")),
        "normalizer_state": normalizer_state.state_dict(),
        "normalizer_sha256": summary["normalizer_sha256"],
        "checkpoint_identity": identity,
        "best_checkpoint": payloads["best"],
        "last_checkpoint": payloads.get("last"),
        "selected_checkpoint_role": "best",
        "selected_checkpoint_epoch": int(payloads["best"]["best_epoch"]),
        "selected_checkpoint_sha256": summary["best_checkpoint_sha256"],
    }


def _resume_runtime_config(saved_config: Mapping[str, Any], requested: Mapping[str, Any]) -> dict[str, Any]:
    """Return the saved config with the runtime-only values a resume may take from the request."""
    runtime_config = copy.deepcopy(dict(saved_config))
    runtime_config["run"]["device"] = requested["run"]["device"]
    # Execution only (outside identity): the attempt splits its updates as requested; the summary records it.
    runtime_config["training"]["memory_batch"] = requested["training"]["memory_batch"]
    if "rollout" in runtime_config["training"]:
        runtime_config["training"]["rollout"]["memory_batch"] = requested["training"]["rollout"]["memory_batch"]
    return runtime_config


def _finished_run_outcome(run_dir: Path, requested: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the saved outcome of a finished run the request names again, after its admission, and ``None`` for any other leaf."""
    if not common.paths.resolve_run_summary_path(run_dir).is_file() or read_run_summary(run_dir).get("status") not in FINISHED_RUN_STATUSES:
        return None
    _require_same_run(requested, _saved_config(run_dir), unit=f"Run {run_dir}")
    summary = validate_finished_run(run_dir)["summary"]
    run_registry.ensure_bound(requested, run_dir)
    console.run_admission_event("already_complete", completed_epoch=summary["completed_epoch"], run_dir=str(run_dir))
    # A divergence with a best checkpoint stays a divergence.
    training_outcome = summary["training_outcome"]
    return {
        "run_dir": run_dir,
        "result": {
            "status": training_outcome["status"],
            "training_outcome": training_outcome,
            "best_epoch": summary["best_epoch"],
            "best_metric": summary["best_metric"],
        },
        "task": str(requested["task"]),
        "already_complete": True,
    }


def _admit_continuation_locked(run_dir: Path, requested: Mapping[str, Any], *, restart: bool) -> dict[str, Any] | None:
    """
    Admit an existing unfinished run read-only under its writer lease and return its attempt's arguments.

    The one admission of every continuation. A run without a checkpoint committed no work: a start (``restart``)
    trains it anew in place, for which ``None`` is returned, while ``--resume`` is refused naming the start command.
    The last checkpoint's full restore, which needs the built runtime, follows in the attempt before its first write.
    """
    # The binding module imports this one.
    from . import experiments_run_source_binding as source_binding  # noqa: PLC0415

    missing = common.paths.missing_resume_run_files(run_dir)
    checkpoints = (common.paths.resolve_last_checkpoint_file(run_dir), common.paths.resolve_best_checkpoint_file(run_dir))
    committed = any(path.exists() for path in checkpoints)
    leaf_files = {common.paths.resolve_run_config_path(run_dir), common.paths.resolve_run_summary_path(run_dir)}
    if missing and (committed or leaf_files.intersection(missing)):
        names = ", ".join(path.name for path in missing)
        msg = f"Resume run is incomplete: {run_dir}. Missing: {names}."
        raise RunLifecycleError(msg)
    summary = read_run_summary(run_dir)
    status = summary.get("status")
    if status in FINISHED_RUN_STATUSES:
        msg = f"A finished run, also one that diverged before its budget end, is never extended; another budget is another run: {run_dir}"
        raise RunLifecycleError(msg)
    if status not in _UNFINISHED_RUN_STATUSES:
        msg = f"Run status {status!r} is not resumable: {run_dir}"
        raise RunLifecycleError(msg)
    if committed:
        source_binding.admit_continuation((run_dir,))
    saved_config = _saved_config(run_dir)
    _require_same_run(requested, saved_config, unit=f"Run {run_dir}")
    if not committed:
        if restart:
            return None
        msg = f"Run {run_dir} ended before its first checkpoint, so it has none to continue from; its start command (train CONFIG) restarts it."
        raise RunLifecycleError(msg)
    _require_attempt_history(summary, run_dir)
    runtime_config = _resume_runtime_config(saved_config, requested)
    split, normalizer_artifact = _read_saved_data_artifacts(run_dir)
    split_indices = split.as_payload()
    _validate_saved_data_contract(saved_config, split, normalizer_artifact)
    last = _admit_resume_checkpoints(run_dir, runtime_config, persisted_config=saved_config, split_indices=split_indices)
    return {
        "config": runtime_config,
        "persisted_config": saved_config,
        "saved_split_indices": split_indices,
        "restored_scaling_artifact": normalizer_artifact,
        "saved_last": last,
    }


def _restart_leaf_locked(run_dir: Path, config: Mapping[str, Any], *, summary_extra: Mapping[str, Any]) -> None:
    """
    Make a run without a checkpoint what a fresh start of ``config`` in its leaf makes, under its writer lease.

    Only files the run itself writes are deleted; any other entry refuses the restart before anything changes.
    The job's logs, the W&B mirror and the summary's earlier status history stay.
    """
    paths = common.paths
    written = {paths.resolve_run_config_path(run_dir).name, paths.resolve_run_summary_path(run_dir).name}
    checkpoints = {paths.RUN_LAST_CHECKPOINT_FILENAME, paths.RUN_BEST_CHECKPOINT_FILENAME}
    files = {
        *written,
        *checkpoints,
        *(f".{name}.staged" for name in checkpoints),
        paths.RUN_SPLIT_INDICES_FILENAME,
        paths.RUN_NORMALIZER_FILENAME,
        learning.training.history.history_path(run_dir).name,
    }
    folders = {paths.JOB_LOGS_DIRNAME, "wandb"}
    stale: list[Path] = []
    for entry in run_dir.iterdir():
        # An atomic writer that was killed leaves its temporary, whose name encodes its destination.
        owner = common.serialization.atomic_write_temporary_destination(entry) or entry
        if entry.is_symlink() or (entry.name not in folders if entry.is_dir() else owner.name not in files):
            msg = f"Run {run_dir} ended before its first checkpoint but holds {entry.name!r}, which is no file of its run, so nothing restarts it."
            raise RunLifecycleError(msg)
        if entry.is_file() and entry.name not in written:
            stale.append(entry)
    previous_status = read_run_summary(run_dir)["status"]
    config_loader.save_yaml(dict(config), paths.resolve_run_config_path(run_dir))
    for entry in stale:
        entry.unlink()
    _transition_run_status_locked(run_dir, "initializing", updates=_initial_summary(config, summary_extra), anew=True)
    console.run_admission_event("replaced", previous_status=previous_status, run_dir=str(run_dir))


def _fit_memory(config: dict[str, Any], device: torch.device) -> None:
    """Halve the memory batches of ``config`` until the training fits the card, and refuse one of which a single item does not fit."""
    # The memory module imports this one.
    from . import experiments_run_memory as memory  # noqa: PLC0415

    if not memory.fit_memory(config, device):
        msg = "A single item of this training does not fit the card; train it on a larger one."
        raise RunLifecycleError(msg)


def _run_resolved_experiment(
    requested: dict[str, Any],
    *,
    config_path: Path | str,
    resume: Path | None = None,
) -> dict[str, Any]:
    """
    Train a resolved experiment in its leaf: start it, continue it, restart it, or report its finished outcome.

    Everything an existing run is checked for happens once, under its writer lease, and a continuation restores its last
    checkpoint in full before its first write, so a run that refuses its continuation stays unchanged.

    Parameters
    ----------
    requested : dict[str, Any]
        Fully resolved configuration of one run.
    config_path : pathlib.Path | str
        Semantic request source recorded in a fresh run's identity evidence.
    resume : pathlib.Path | None, optional
        Existing run directory explicitly continued from ``last_checkpoint.pt``. ``None`` starts the leaf the config names.

    Returns
    -------
    dict[str, Any]
        Exact ``run_dir``, training-loop ``result``, ``task`` and the ``device_resolution`` used by training.

    Raises
    ------
    FileNotFoundError
        If the explicitly resumed run is absent.
    IdenticalExperimentError
        If another directory already owns the experiment.
    learning.device.DeviceResolutionError
        If runtime policy is invalid or strict CUDA is unusable.
    RunLifecycleError
        If another writer holds the run, or the existing run cannot be continued by this request.

    """
    device_resolution = learning.device.resolve_device(requested["run"]["device"], path="run.device")
    if resume is None:
        run_dir = common.paths.resolve_config_run_dir(requested).resolve()
        finished = _finished_run_outcome(run_dir, requested)
        if finished is not None:
            return {**finished, "device_resolution": device_resolution}
    else:
        run_dir = resume
        if not run_dir.is_dir():
            msg = f"Resume run directory not found: {run_dir}"
            raise FileNotFoundError(msg)
    with run_writer_lease(run_dir):
        if device_resolution.device.type == "cuda":
            _fit_memory(requested, device_resolution.device)
        attempt: dict[str, Any] | None = None
        exists = run_dir.exists()
        if exists:
            attempt = _admit_continuation_locked(run_dir, requested, restart=resume is None)
            if resume is None:
                run_registry.ensure_bound(requested, run_dir)
        if attempt is None:
            summary_extra = {"run_identity": run_identity.run_identity_evidence(requested, config_path=config_path)}
            if exists:
                _restart_leaf_locked(run_dir, requested, summary_extra=summary_extra)
            else:
                _prepare_fresh_run_locked(requested, run_dir=run_dir, summary_extra=summary_extra)
            attempt = {"config": requested, "persisted_config": requested, "summary_extra": summary_extra}
        result = _execute_prepared_run_locked(**attempt, run_dir=run_dir, device_resolution=device_resolution)
    return {"run_dir": run_dir, "result": result, "device_resolution": device_resolution, "task": str(requested["task"])}


def _apply_device_override(raw: dict[str, Any], device: str | None) -> None:
    """Apply one CLI device policy before the config is resolved."""
    if device is None:
        return
    run = raw.get("run")
    if run is None:
        run = {}
        raw["run"] = run
    if not isinstance(run, dict):
        message = "run must be a mapping before applying --device."
        raise config_loader.ConfigError(message)
    run["device"] = device


def _with_output_root(config: Mapping[str, Any], output_root: Path | str | None) -> dict[str, Any]:
    """Return an isolated resolved config with an optional fresh-output root override."""
    resolved = copy.deepcopy(dict(config))
    if output_root is not None:
        resolved["paths"]["output_root"] = str(Path(output_root).expanduser())
    return resolved


def _run_saved_effective_resume(config_path: Path | str, *, resume: Path | str, device: str | None) -> dict[str, Any]:
    """Continue one saved run exactly from its own saved config."""
    run_dir = Path(resume).expanduser().resolve()
    requested = _saved_config(run_dir)
    if is_trial_config(requested):
        msg = f"Trials are not resumed: {run_dir}. Start their study again instead; it repeats an interrupted draw as a new trial."
        raise RunLifecycleError(msg)
    # The explicit run_dir stays authoritative after a rename.
    _apply_device_override(requested, device)
    return _run_resolved_experiment(requested, config_path=config_path, resume=run_dir)


def run_experiment(
    config_path: Path | str,
    *,
    resume: Path | str | None = None,
    device: str | None = None,
    output_root: Path | str | None = None,
    length: int | None = None,
    train_dataset: str | None = None,
    revision: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """
    Resolve and execute one experiment.

    Parameters
    ----------
    config_path : Path | str
        Authored experiment YAML.
    resume : Path | str | None, optional
        Explicit existing leaf to resume.
    device : str | None, optional
        Device-policy override applied before configuration resolution.
    output_root : Path | str | None, optional
        Fresh output root.
    length : int | None, optional
        Training length replacing ``training.length``: cases in a steady run, supervised transitions in a drying run.
    train_dataset : str | None, optional
        Exact Dataset ID bound before scientific configuration resolution.
    revision : str | None, optional
        Label of a deliberately separate output location (``run.revision``) for otherwise identical science.
    seed : int | None, optional
        Replicate seed replacing ``run.seed`` before the layout and seed plan are derived.

    Returns
    -------
    dict[str, Any]
        The run's directory, training result, task and device resolution.

    Raises
    ------
    RunLifecycleError
        If an existing run cannot be continued by this request, or another process writes it.
    ValueError
        If an override contradicts a saved-config resume.
    config_loader.ConfigError
        If YAML or an override violates the semantic experiment schema.

    """
    if resume is not None and Path(config_path).expanduser().resolve(strict=False) == common.paths.resolve_run_config_path(
        Path(resume).expanduser()
    ).resolve(strict=False):
        if any(value is not None for value in (length, train_dataset, revision, seed, output_root)):
            msg = "Saved-effective resume cannot override scientific settings or the output root; it continues its saved config exactly."
            raise ValueError(msg)
        return _run_saved_effective_resume(config_path, resume=resume, device=device)
    if resume is not None:
        msg = (
            "--resume continues a saved run from its own saved config only. For an authored config, "
            "run the same command again without --resume; an existing run continues automatically."
        )
        raise ValueError(msg)
    raw_requested = config_loader.apply_training_overrides(
        config_loader.load_authored_config(config_path), length=length, train_dataset=train_dataset, revision=revision, seed=seed
    )
    _apply_device_override(raw_requested, device)
    requested = config_loader.resolve_config(raw_requested, source=config_naming.config_source_from_path(config_path))
    return _run_resolved_experiment(_with_output_root(requested, output_root), config_path=config_path)
