"""Persist the durable training history of both tasks: one record per completed epoch and per validation point.

Responsibilities:
  - Bind epoch and validation records to one task, run, and checkpoint identity
  - Keep ordered finite metric records in memory and publish all of them through one atomic JSON replacement when the
    training loop asks for it; raise FloatingPointError for a non-finite live metric before it is written
  - Truncate the records after a restored last checkpoint; reject a history behind it or with other points
  - Return the recorded validation of the best checkpoint, the source of a run's final metrics

Design principles:
  - History is evidence written before every last-checkpoint publication, so the file always holds at least the records the
    last checkpoint counts; an ordinary epoch end alone writes nothing, because a write replaces the whole file
  - The writer checks the content; a reader checks the identity and that the records are those the checkpoint counts
  - A validation record holds its event's complete values, so every validation point appears exactly once,
    also inside an epoch; an epoch record holds its event's training values, or, for an epoch end that committed
    no update after a validation inside its epoch, that validation's
  - One task-agnostic contract: steady and transient runs write and admit the same file

This module does NOT:
  - Select checkpoints, drive training, or send observer telemetry
  - Store arbitrary batch-level values or mutable runtime objects
  - Decide which lifecycle requires the history or derive what a checkpoint counts; run admission and the
    checkpoint owner do
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src import common

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_HISTORY_FILENAME = "history.json"
MAX_METRIC_KEY_LENGTH = 160
_POINT_KEY = "validation/point"
_STEP_KEY = "global_step"
# The loop records an update stretch's training values under these prefixes (``train_update_groups``).
_TRAINING_PREFIXES = ("train/", "physics/train/", "system/train_")


def history_path(run_dir: Path | str) -> Path:
    """Return the durable history path for one run."""
    return Path(run_dir) / _HISTORY_FILENAME


def _empty_history(*, task: str, run_name: str, checkpoint_identity: Mapping[str, Any]) -> dict[str, Any]:
    """Return the history of a run that recorded nothing yet, bound to its identity."""
    digest = common.serialization.canonical_json_sha256(dict(checkpoint_identity))
    return {"task": task, "run_name": run_name, "checkpoint_identity_digest": digest, "epochs": [], "validations": []}


def _admit_scalars(record: Mapping[str, Any]) -> dict[str, float]:
    """Return one live record as finite floats under bounded keys; a non-finite value is a numerical training failure."""
    admitted: dict[str, float] = {}
    for key, value in record.items():
        if not key or len(key) > MAX_METRIC_KEY_LENGTH:
            msg = "Training history metric keys must be bounded non-empty strings."
            raise ValueError(msg)
        admitted[key] = float(value)
        if not math.isfinite(admitted[key]):
            msg = f"Training history metric {key!r} is non-finite at epoch {record.get('epoch')}: {value}."
            raise FloatingPointError(msg)
    return admitted


def validate_resume_history(
    run_dir: Path | str,
    *,
    task: str,
    run_name: str,
    checkpoint_identity: Mapping[str, Any],
    completed_epoch: int,
    validations: Sequence[Mapping[str, Any]],
    global_step: int,
) -> dict[str, Any]:
    """
    Read durable history and validate it against one restored last checkpoint without writing.

    The records are written before every last checkpoint, so the history holds at least
    the epochs and validation points the checkpoint counts. A run at ``global_step`` 0 may
    have no history yet.

    Returns
    -------
    dict[str, Any]
        The admitted history, the records ahead of the checkpoint included.

    Raises
    ------
    FileNotFoundError
        If the run has no ``history.json`` although the checkpoint counts optimizer steps.
    ValueError
        If the history is no JSON, belongs to another run, is behind the checkpoint or holds other points.

    """
    empty = _empty_history(task=task, run_name=run_name, checkpoint_identity=checkpoint_identity)
    if not global_step and not history_path(run_dir).exists():
        return empty
    history = json.loads(history_path(run_dir).read_text(encoding="utf-8"))
    if not isinstance(history, dict) or {**history, "epochs": [], "validations": []} != empty:
        msg = "Training history schema, task, run or checkpoint identity disagrees with the current run."
        raise ValueError(msg)
    counted = [entry["point"] for entry in validations]
    recorded = [record[_POINT_KEY] for record in history["validations"][: len(counted)]]
    if recorded != counted:
        msg = f"Training history records the validation points {recorded}, its checkpoint counts {counted}."
        raise ValueError(msg)
    if len(history["epochs"]) < completed_epoch:
        msg = "Training history is behind the restored last checkpoint."
        raise ValueError(msg)
    return history


def reconcile_history(
    run_dir: Path | str,
    *,
    task: str,
    run_name: str,
    checkpoint_identity: Mapping[str, Any],
    completed_epoch: int,
    validations: Sequence[Mapping[str, Any]],
    global_step: int,
) -> dict[str, Any]:
    """
    Validate durable history against one restored last checkpoint and truncate the records ahead of it.

    History is written at every validation point while ``last`` follows a wall-time cadence, so the
    events after the checkpoint are trained again; their records, which
    :func:`validate_resume_history` admitted, are truncated atomically here, the one writer
    of that truncation.
    """
    history = validate_resume_history(
        run_dir,
        task=task,
        run_name=run_name,
        checkpoint_identity=checkpoint_identity,
        completed_epoch=completed_epoch,
        validations=validations,
        global_step=global_step,
    )
    if len(history["epochs"]) > completed_epoch or len(history["validations"]) > len(validations):
        history["epochs"] = history["epochs"][:completed_epoch]
        history["validations"] = history["validations"][: len(validations)]
        common.serialization.atomic_write_json(history_path(run_dir), history)
    return history


def best_validation(run_dir: Path | str) -> dict[str, float]:
    """Return the recorded validation of a run's best checkpoint, the last one that brought a new best."""
    history = json.loads(history_path(run_dir).read_text(encoding="utf-8"))
    return next(record for record in reversed(history["validations"]) if record["checkpoint/new_best"])


def make_epoch_state_callback(
    run_dir: Path | str,
    *,
    task: str,
    run_name: str,
    checkpoint_identity: Mapping[str, Any],
    initial_history: Mapping[str, Any] | None = None,
) -> Callable[[int, dict[str, float] | None, dict[str, float] | None, bool], None]:
    """
    Build the recorder of one event's validation and epoch records, which replaces the file for an event that must be durable.

    An epoch end at the step of an earlier event's validation in its epoch committed no update since (a divergence in
    its first group, also right after a resume at that validation): its epoch record takes that validation's training
    values, those under the loop's training prefixes, over the event's own.
    """
    history = _empty_history(task=task, run_name=run_name, checkpoint_identity=checkpoint_identity)
    if initial_history is not None:
        history.update({key: list(initial_history[key]) for key in ("epochs", "validations")})
    path = history_path(run_dir)

    def record_event(epoch: int, training: dict[str, float] | None, validation: dict[str, float] | None, durable: bool) -> None:
        """Append one event's records; a ``durable`` event writes them with all records kept since the last write."""
        if validation is not None:
            history["validations"].append(_admit_scalars({**validation, "epoch": epoch}))
        if training is not None:
            last = history["validations"][-1] if history["validations"] else None
            if validation is None and last is not None and (last["epoch"], last[_STEP_KEY]) == (epoch, training.get(_STEP_KEY)):
                training = {**training, **{key: value for key, value in last.items() if key.startswith(_TRAINING_PREFIXES)}}
            history["epochs"].append(_admit_scalars({**training, "epoch": epoch}))
        if durable:
            common.serialization.atomic_write_json(path, history)

    return record_event
