"""Protect the durable training history shared by both tasks.

Responsibilities:
  - Check that a resume keeps the counted records, truncates those ahead and refuses a history behind it, with other
    points, of another run or missing, without writing
  - Check that a non-finite live metric is a numerical failure and is never persisted, and which validation is the best one

Design principles:
  - Admission is read-only; only reconciliation against a restored last checkpoint rewrites the file,
    and only to drop records after the epochs it counts

This module does NOT:
  - Run training; the loop resume tests and the steady and transient lifecycle tests cover the producer wiring
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from src import common
from src.learning.training import learning_training_history as history

if TYPE_CHECKING:
    from pathlib import Path


def _identity(label: str = "history") -> dict[str, Any]:
    """Build a small test-owned checkpoint identity; the history binds only its canonical digest."""
    return {"task": "steady_flow", "effective_config_digest": hashlib.sha256(label.encode()).hexdigest()}


_BINDING: dict[str, Any] = {"task": "steady_flow", "run_name": "run", "checkpoint_identity": _identity()}


def _entries(*points: int) -> list[dict[str, Any]]:
    """Build the checkpoint objective history of eligible validations in epoch 1, one per point."""
    return [{"point": point, "epoch": 1, "objective_id": "mse", "value": 0.1 * point, "bound_violations": {}} for point in points]


def _write_history(run_dir: Path, *, epochs: int, points: tuple[int, ...] = (), label: str = "history") -> dict[str, Any]:
    """Write and return one history of ``epochs`` epoch records and one record per validation point."""
    payload = {
        "task": "steady_flow",
        "run_name": "run",
        "checkpoint_identity_digest": common.serialization.canonical_json_sha256(_identity(label)),
        "epochs": [{"epoch": epoch, "global_step": 100 * epoch, "loss": 1.0 / epoch} for epoch in range(1, epochs + 1)],
        "validations": [{"epoch": 1, "global_step": point, "validation/point": point, "id/mse": 0.1 * point} for point in points],
    }
    history.history_path(run_dir).write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_a_resume_keeps_the_counted_records_and_truncates_those_ahead(tmp_path: Path) -> None:
    """The admission reads the records ahead of the last checkpoint; only the reconciliation, the attempt's one writer, drops them."""
    counted: dict[str, Any] = {"completed_epoch": 2, "validations": _entries(5, 10), "global_step": 200}
    ahead = _write_history(tmp_path, epochs=4, points=(5, 10, 25))
    path = history.history_path(tmp_path)
    before = path.read_bytes()

    assert history.validate_resume_history(tmp_path, **_BINDING, **counted) == ahead
    assert path.read_bytes() == before

    exact = {**ahead, "epochs": ahead["epochs"][:2], "validations": ahead["validations"][:2]}
    assert history.reconcile_history(tmp_path, **_BINDING, **counted) == exact
    assert json.loads(path.read_text(encoding="utf-8")) == exact
    # A fresh run counts no record: what an attempt recorded before its first last is trained again.
    fresh = history.reconcile_history(tmp_path, **_BINDING, completed_epoch=0, validations=[], global_step=0)
    assert (fresh["epochs"], fresh["validations"]) == ([], [])


@pytest.mark.parametrize(
    ("epochs", "points", "label", "match"),
    [
        (1, (5, 10), "history", "behind"),
        (2, (5,), "history", "validation points"),
        (2, (5, 9), "history", "validation points"),
        (2, (5, 10), "other", "identity"),
    ],
    ids=("epoch-behind", "point-behind", "other-point", "other-identity"),
)
def test_a_resume_refuses_a_history_that_is_not_its_checkpoints(tmp_path: Path, epochs: int, points: tuple[int, ...], label: str, match: str) -> None:
    """A history behind the last checkpoint, with other points or of another run is refused and stays as it is."""
    _write_history(tmp_path, epochs=epochs, points=points, label=label)
    before = history.history_path(tmp_path).read_bytes()

    with pytest.raises(ValueError, match=match):
        history.reconcile_history(tmp_path, **_BINDING, completed_epoch=2, validations=_entries(5, 10), global_step=200)
    assert history.history_path(tmp_path).read_bytes() == before


def test_only_a_run_without_committed_updates_may_have_no_history(tmp_path: Path) -> None:
    """A last checkpoint that counts updates needs its history; a run at step 0 starts an empty one."""
    empty = history.reconcile_history(tmp_path, **_BINDING, completed_epoch=0, validations=[], global_step=0)
    assert (empty["epochs"], empty["validations"]) == ([], [])
    with pytest.raises(FileNotFoundError):
        history.reconcile_history(tmp_path, **_BINDING, completed_epoch=0, validations=[], global_step=1)


def test_the_best_validation_is_the_last_recorded_new_best(tmp_path: Path) -> None:
    """The final metrics of a run are the recorded values of its best point, not of a later or an earlier best one."""
    write_event = history.make_epoch_state_callback(tmp_path, **_BINDING)
    for point, new_best in ((5.0, 1.0), (10.0, 1.0), (15.0, 0.0)):
        write_event(1, None, {"validation/point": point, "checkpoint/new_best": new_best, "id/mse": 1.0 / point}, True)

    assert history.best_validation(tmp_path) == {"epoch": 1.0, "validation/point": 10.0, "checkpoint/new_best": 1.0, "id/mse": 0.1}


def test_live_callback_classifies_nonfinite_metric_as_numerical_failure_without_persisting(tmp_path: Path) -> None:
    """Raise FloatingPointError for a non-finite live metric and keep the file of the event before it."""
    write_event = history.make_epoch_state_callback(tmp_path, **_BINDING)
    write_event(1, {"global_step": 4.0, "loss": 0.5}, {"global_step": 4.0, "validation/point": 5.0, "id/physical/p_rmse": 0.1}, True)

    with pytest.raises(FloatingPointError, match=r"id/physical/p_rmse.*epoch 2"):
        write_event(2, {"global_step": 8.0, "loss": 0.4}, {"global_step": 8.0, "validation/point": 10.0, "id/physical/p_rmse": float("inf")}, True)

    persisted = json.loads(history.history_path(tmp_path).read_text(encoding="utf-8"))
    assert (len(persisted["epochs"]), len(persisted["validations"])) == (1, 1)
