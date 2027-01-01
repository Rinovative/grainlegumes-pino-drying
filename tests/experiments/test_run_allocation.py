"""Protect collision-safe run allocation, writer leases, resume, and status transitions.

Responsibilities:
  - Check collision refusal, writer leases, atomic status, runtime sessions, and resume admission
  - Check that steady and transient inference refuse a run while a writer holds its lease
  - Check admission of a start that names an existing run: continue, restart, report finished, or refuse with every run file
    unchanged; a finished run without an eligible checkpoint exits 2
  - Check that a run recorded by other training code is neither reported complete, extended nor resumed
  - Check that a run without a checkpoint is restarted by its start command with its status history kept, never past an
    entry the run did not write, and that ``--resume`` refuses it naming that command
  - Check that a failed attempt ends failed, prints the one next step, and continues from its last checkpoint
  - Check that a fresh run, but no trial and no resume refused before its attempt, records its folder as a job log owner

Design principles:
  - Scientific config stays immutable while permitted duration extensions are explicit

This module does NOT:
  - Restore checkpoint tensors or train models
"""

from __future__ import annotations

import contextlib
import copy
import errno
import functools
import json
import multiprocessing as mp
import queue
import threading
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

import pytest
import torch
from support import configs, run_state
from torch.utils.data import DataLoader, TensorDataset

from src import common, datasets, experiments, learning
from src.experiments.cli import cli_train
from src.experiments.config import experiments_config_loader as config_loader
from src.experiments.config import experiments_config_naming as config_naming


def _minimal_config(output_root: Path) -> dict[str, Any]:
    """Return one validated synthetic config for allocation tests."""
    config = configs.resolve(configs.direct_config())
    config["paths"]["output_root"] = str(output_root)
    return config


def _files(root: Path) -> dict[Path, bytes]:
    """Return every file below ``root`` with its bytes."""
    return {item.relative_to(root): item.read_bytes() for item in root.rglob("*") if item.is_file()}


def _forbid_training(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test when an attempt starts."""
    monkeypatch.setattr(experiments.run, "_execute_prepared_run_locked", lambda *_args, **_kwargs: pytest.fail("a refused run must not train"))


def _existing_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, status: str, completed_epoch: int = 1, include_best: bool = True
) -> tuple[Path, dict[str, Any], Path]:
    """Return the request, its resolved config and its lightweight existing leaf; the command writes below the same output root."""
    output_root = tmp_path / "outputs"
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "training"))
    config_path = configs.write_config(tmp_path, configs.direct_config(), canonical_root=tmp_path)
    config = _minimal_config(output_root)
    run_dir = common.paths.resolve_config_run_dir(config)
    run_state.write_lightweight_run_state(run_dir, config, status=status, completed_epoch=completed_epoch, include_best=include_best)
    monkeypatch.setattr(experiments.run, "run_experiment", functools.partial(experiments.run.run_experiment, output_root=output_root))
    return config_path, config, run_dir


def test_nearby_scientific_values_share_one_readable_name_and_are_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind one readable name to one scientific content: a nearby value is refused with the revision advice, not a new leaf."""
    raw = configs.direct_config(model_kind="uno")
    first_raw = copy.deepcopy(raw)
    second_raw = copy.deepcopy(raw)
    first_raw["model"]["params"]["mode_ratio"] = 0.4951
    second_raw["model"]["params"]["mode_ratio"] = 0.4952
    first = configs.resolve(first_raw, output_root=tmp_path)
    second = configs.resolve(second_raw, output_root=tmp_path)
    run_dir = common.paths.resolve_config_run_dir(first)
    assert run_dir == common.paths.resolve_config_run_dir(second)  # Labels round the ratio to three decimals.
    run_state.write_lightweight_run_state(run_dir, first, status="interrupted", completed_epoch=2)
    _forbid_training(monkeypatch)
    before = _files(run_dir)

    with pytest.raises(experiments.run.RunLifecycleError, match=r"model\.params\.mode_ratio.*--revision"):
        experiments.run._run_resolved_experiment(second, config_path=tmp_path / "requested.yaml")

    assert _files(run_dir) == before


def test_fresh_collision_rejects_before_any_run_write(tmp_path: Path) -> None:
    """
    Prepare a fresh run at an existing leaf containing an authoritative marker.

    Collision must fail before config/summary writes and preserve every byte,
    leaving continuation to run admission rather than overwriting the leaf.
    """
    run_dir = tmp_path / "outputs" / "synthetic_task" / "runs" / "run"
    run_dir.mkdir(parents=True)
    marker = run_dir / "marker.bin"
    marker.write_bytes(b"do-not-touch")

    with pytest.raises(FileExistsError, match="already exists"):
        experiments.run.prepare_fresh_run(_minimal_config(tmp_path / "outputs"), run_dir=run_dir)

    assert _files(run_dir) == {marker.relative_to(run_dir): b"do-not-touch"}


@pytest.mark.parametrize("status", ["completed", "interrupted"])
def test_training_code_drift_refuses_reuse_and_resume_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], status: str
) -> None:
    """
    A run recorded by older training code is neither reported complete nor continued; nothing in it is written.

    The refusal is an expected outcome, so the train command reports it in one line without a traceback.
    """
    config_path, _config, run_dir = _existing_run(tmp_path, monkeypatch, status=status)
    with monkeypatch.context() as drift:
        run_state.drift_training_code(drift, "steady_flow")
        config_loader.save_yaml(_minimal_config(tmp_path / "outputs"), common.paths.resolve_run_config_path(run_dir))
    _forbid_training(monkeypatch)
    before = _files(run_dir)

    assert cli_train.main([str(config_path)]) == 1

    stderr = capsys.readouterr().err
    assert stderr.startswith("Run admission rejected: ")
    assert "training_steady_flow implementation changed" in stderr
    assert "finish it in its bound source tree" in stderr
    assert "Traceback" not in stderr
    assert _files(run_dir) == before


class _ScaledMSELoss(torch.nn.MSELoss):
    """A training loss that accepts the run's Train scaling, as every training loss of the run does."""

    def set_scaling(self, _scaling: object) -> None:
        """Accept the scaling the attempt hands over."""


def _stub_attempt_runtime(monkeypatch: pytest.MonkeyPatch, *, train_loop: Callable[..., Any]) -> None:
    """Replace a fresh single run's data, model, loss, metrics and training loop; its lifecycle and report stay real."""
    scaling = SimpleNamespace(physical_state=SimpleNamespace(scale=torch.ones(1)), spatial_shape=(16, 16), to=lambda _device: None)
    sampler = datasets.runtime.units.UnitSampler(unit_kind="case", cases=(0,), keys=None, units_per_update=1, memory_batch=1, seed=0)
    train = DataLoader(TensorDataset(torch.zeros(1)), batch_sampler=sampler)
    loaders = {"train": train, "eval": [0], "scaling": scaling, "scaling_artifact": {}, "split_indices": {}}
    run_learning = experiments.run.learning

    def create_dataloaders(*_args: Any, split_persist_callback: Callable[[dict[str, Any]], None] | None = None, **_kwargs: Any) -> dict[str, Any]:
        if split_persist_callback is not None:
            split_persist_callback({})  # a fresh run publishes its membership
        return loaders

    for target, name, stub in (
        (experiments.run, "_grid_spacing", lambda *_args: (0.003, 0.003)),
        (config_loader, "create_dataloaders_from_config", create_dataloaders),
        (run_learning.models.factory, "build_model", lambda *_args, **_kwargs: torch.nn.Linear(1, 1)),
        (run_learning.losses.factory, "build_training_loss", lambda *_args, **_kwargs: _ScaledMSELoss()),
        (run_learning.metrics.metrics, "build_evaluation_metrics", lambda *_args, **_kwargs: {}),
        (run_learning.training.optim, "build_scheduler", lambda *_args, **_kwargs: None),
        (run_learning.training.checkpoint, "build_checkpoint_identity", lambda *_args, **_kwargs: {"effective_config_digest": "a" * 64}),
        (experiments.run.tracking, "build_monitor_membership", lambda *_args: None),
        (run_learning.training.loop, "train_loop", train_loop),
    ):
        monkeypatch.setattr(target, name, stub)


def test_a_failed_attempt_ends_failed_and_prints_the_one_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An error inside an attempt, here a full disk, ends the run failed with its reason and the one advice for every end."""
    output_root = tmp_path / "outputs"
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "training"))
    config_path = configs.write_config(tmp_path, configs.direct_config(), canonical_root=tmp_path)

    def full_disk(**_kwargs: Any) -> dict[str, Any]:
        with learning.training.loop._training_phase("last_checkpoint", 1):
            raise OSError(errno.ENOSPC, "No space left on device")

    _stub_attempt_runtime(monkeypatch, train_loop=full_disk)
    monkeypatch.setattr(experiments.run, "run_experiment", functools.partial(experiments.run.run_experiment, output_root=output_root))
    assert cli_train.main([str(config_path)]) == 1

    stderr = capsys.readouterr().err
    assert "FAILED" in stderr
    assert "No space left on device" in stderr
    assert "  next: rerun the same command; it continues, restarts or names why" in stderr
    summary = experiments.run.read_run_summary(common.paths.resolve_config_run_dir(_minimal_config(output_root)))
    assert (summary["status"], summary["error_type"]) == ("failed", "OSError")


def test_a_run_that_ended_before_its_first_checkpoint_is_restarted_by_its_start_and_trains_to_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    An attempt that ended after a history record but before its first checkpoint committed no work: ``train CONFIG`` restarts it.

    Its first checkpoint publication was cut off before its renames, which leaves a staged checkpoint and a writer's
    temporary of another, no committed work. The rerun, here of a summary a killed job left ``running``, names the
    restart and starts the leaf afresh: the old history record and the staged leftovers are gone, the earlier end stays
    in the status history, and the identity stays bound to the leaf.
    """
    output_root = tmp_path / "outputs"
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "training"))
    config_path = configs.write_config(tmp_path, configs.direct_config(), canonical_root=tmp_path)
    config = _minimal_config(output_root)
    run_dir = common.paths.resolve_config_run_dir(config)
    history = learning.training.history.history_path(run_dir)
    leftovers = [run_dir / ".best_checkpoint.pt.staged", run_dir / "..last_checkpoint.pt.staged.k1ll3d.tmp"]

    def interrupted(**kwargs: Any) -> dict[str, Any]:
        kwargs["epoch_state_callback"](1, {"global_step": 1.0, "train/loss_total": 0.5}, None, True)
        for leftover in leftovers:
            leftover.touch()
        raise KeyboardInterrupt

    def trained(**kwargs: Any) -> dict[str, Any]:
        assert not history.exists()  # the earlier attempt's record is gone
        assert not any(leftover.exists() for leftover in leftovers)
        epoch, validation = {"global_step": 2.0, "train/loss_total": 0.25}, {"validation/point": 10.0, "checkpoint/new_best": 1.0}
        kwargs["epoch_state_callback"](1, epoch, validation, True)
        for name in ("best_checkpoint.pt", "last_checkpoint.pt"):
            (kwargs["save_dir"] / name).touch()
        budget = {"unit": "units", "units": 1, "total": 1, "train_seconds": 0.0, "skipped_points": []}
        outcome = {"status": "completed", "budget_progress": 1.0, "eligible_points": 1, "divergence": None}
        return {
            "status": "completed", "best_epoch": 1, "best_metric": 0.1, "objective": config_loader.get_resolved_objective(config),
            "best_checkpoint_path": str(kwargs["save_dir"] / "best_checkpoint.pt"), "completed_epoch": 1, "global_step": 2,
            "training_work": {}, "training_units": {}, "terminal_epoch": 1, "terminal_metrics": {}, "training_outcome": outcome, "budget": budget,
        }  # fmt: skip

    _stub_attempt_runtime(monkeypatch, train_loop=interrupted)
    monkeypatch.setattr(experiments.run, "run_experiment", functools.partial(experiments.run.run_experiment, output_root=output_root))
    assert cli_train.main([str(config_path)]) == 130
    assert len(json.loads(history.read_text(encoding="utf-8"))["epochs"]) == 1
    summary = common.paths.resolve_run_summary_path(run_dir)
    common.serialization.atomic_write_json(summary, {**json.loads(summary.read_text(encoding="utf-8")), "status": "running"})
    entry = experiments.registry.lookup(config)
    assert entry is not None
    assert entry.target == run_dir.resolve()

    monkeypatch.setattr(learning.training.loop, "train_loop", trained)
    assert cli_train.main([str(config_path)]) == 0

    assert "run replaced: previous_status running" in capsys.readouterr().out
    restarted = experiments.run.read_run_summary(run_dir)
    assert [record["status"] for record in restarted["status_history"]] == [
        "initializing", "running", "interrupted", "initializing", "running", "completed",
    ]  # fmt: skip
    assert len(restarted["runtime_sessions"]) == 1
    assert [record["global_step"] for record in json.loads(history.read_text(encoding="utf-8"))["epochs"]] == [2.0]
    assert experiments.registry.lookup(config) == entry


@pytest.mark.parametrize("foreign", ["file", "symbolic_link"])
def test_a_restart_never_deletes_an_entry_the_run_did_not_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, foreign: str) -> None:
    """A run without a checkpoint that holds another file, or a symbolic link in place of its own, is refused with every file kept."""
    config_path, _config, run_dir = _existing_run(tmp_path, monkeypatch, status="interrupted", include_best=False)
    common.paths.resolve_last_checkpoint_file(run_dir).unlink()
    if foreign == "file":
        (run_dir / "notes.txt").write_text("kept by hand", encoding="utf-8")
    else:
        split = common.paths.resolve_split_indices_path(run_dir)
        split.symlink_to(split.rename(tmp_path / "elsewhere.pt"))
    _forbid_training(monkeypatch)
    before = _files(run_dir)

    with pytest.raises(experiments.run.RunLifecycleError, match="is no file of its run"):
        experiments.run.run_experiment(config_path)

    assert _files(run_dir) == before


@pytest.mark.parametrize("fits", [True, False])
def test_a_training_on_a_card_starts_with_the_memory_batch_that_fits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fits: bool) -> None:
    """The room check comes before the first write: its memory batch is that of the attempt, and without room no run directory appears."""
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "training"))
    config_path = configs.write_config(tmp_path, configs.direct_config(), canonical_root=tmp_path)
    config, attempts = _minimal_config(tmp_path / "outputs"), []
    run_dir = common.paths.resolve_config_run_dir(config)
    assert config["training"]["memory_batch"] > 1

    def fit(checked: dict[str, Any], device: torch.device) -> bool:
        assert (device.type, run_dir.exists()) == ("cuda", False)
        checked["training"]["memory_batch"] = 1
        return fits

    monkeypatch.setattr(experiments.memory, "fit_memory", fit)
    monkeypatch.setattr(
        experiments.run.learning.device, "resolve_device", lambda *_arguments, **_options: SimpleNamespace(device=torch.device("cuda"))
    )
    monkeypatch.setattr(experiments.run, "_execute_prepared_run_locked", lambda **attempt: attempts.append(attempt))
    with contextlib.nullcontext() if fits else pytest.raises(experiments.run.RunLifecycleError, match="does not fit the card"):
        experiments.run._run_resolved_experiment(config, config_path=config_path)
    assert [attempt["config"]["training"]["memory_batch"] for attempt in attempts] == [1] * fits
    assert run_dir.exists() is fits


def test_a_network_without_room_beside_its_data_does_not_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A card that is full before the first update is no room, not an error of the training; any other error stays one."""
    failures = iter([torch.cuda.OutOfMemoryError("CUDA out of memory"), RuntimeError("synthetic")])
    monkeypatch.setattr(experiments.run, "configure_reproducibility", lambda *_arguments, **_options: (_ for _ in ()).throw(next(failures)))
    config = _minimal_config(tmp_path)
    assert experiments.memory.fit_memory(config, torch.device("cpu")) is False
    with pytest.raises(RuntimeError, match="synthetic"):
        experiments.memory.fit_memory(config, torch.device("cpu"))


def test_a_resume_of_a_run_without_a_checkpoint_is_refused_naming_its_start_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--resume`` continues only from a last checkpoint: a run its start would restart is refused and stays unchanged."""
    _config_path, config, run_dir = _existing_run(tmp_path, monkeypatch, status="interrupted", include_best=False)
    common.paths.resolve_last_checkpoint_file(run_dir).unlink()
    _forbid_training(monkeypatch)
    before = _files(run_dir)

    with pytest.raises(experiments.run.RunLifecycleError, match=r"start command \(train CONFIG\) restarts it"):
        experiments.run._run_resolved_experiment(config, config_path=common.paths.resolve_run_config_path(run_dir), resume=run_dir)

    assert _files(run_dir) == before


@pytest.mark.parametrize("end", ["completed", "diverged", "no_eligible_checkpoint"])
def test_rerunning_a_finished_run_returns_its_saved_outcome_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], end: str
) -> None:
    """
    A finished run reports its saved end status, a divergence or no eligible checkpoint included; nothing is written or trained.

    Only its binding is repaired, and the command exits 2 for a run without an eligible checkpoint, as when it just ended so.
    The finished-run admission is stubbed here because the lightweight run holds no checkpoints or history (the steady
    lifecycle test admits a real one).
    """
    status = "unsuccessful" if end == "no_eligible_checkpoint" else "completed"
    config_path, config, run_dir = _existing_run(tmp_path, monkeypatch, status=status, include_best=status == "completed")
    best = {"best_epoch": 1, "best_metric": 0.25} if status == "completed" else {"best_epoch": None, "best_metric": None}
    divergence = "loss is non-finite" if end == "diverged" else None
    eligible = int(status == "completed")
    training_outcome = {"status": end, "budget_progress": 0.5 if divergence else 1.0, "eligible_points": eligible, "divergence": divergence}
    common.serialization.atomic_write_json(
        common.paths.resolve_run_summary_path(run_dir),
        {"status": status, "completed_epoch": 1, **best, "training_outcome": training_outcome},
    )
    before = _files(tmp_path)
    monkeypatch.setattr(experiments.run, "validate_finished_run", lambda path: {"summary": experiments.run.read_run_summary(path)})
    _forbid_training(monkeypatch)

    outcome = experiments.run.run_experiment(config_path)

    assert outcome["already_complete"] is True
    assert "already_complete" in capsys.readouterr().out
    assert outcome["run_dir"] == run_dir.resolve()
    assert outcome["result"] == {"status": end, "training_outcome": training_outcome, **best}
    registry_state = (tmp_path / "outputs" / ".state" / "identities").relative_to(tmp_path)
    assert {path: payload for path, payload in _files(tmp_path).items() if not path.is_relative_to(registry_state)} == before
    entry = experiments.registry.lookup(config)
    assert entry is not None
    assert entry.target == run_dir.resolve()
    assert cli_train.main([str(config_path)]) == (2 if status == "unsuccessful" else 0)
    assert ("unsuccessful: no eligible checkpoint" in capsys.readouterr().out) is (status == "unsuccessful")


def test_a_finished_run_is_admitted_only_with_the_files_its_summary_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unsuccessful run without a last checkpoint is admitted by its recorded digests; a changed history or a new checkpoint is refused."""
    _config_path, _config, run_dir = _existing_run(tmp_path, monkeypatch, status="unsuccessful", include_best=False)
    last = common.paths.resolve_last_checkpoint_file(run_dir)
    last.unlink()
    summary = {**experiments.run.read_run_summary(run_dir), **experiments.run._finished_file_digests(run_dir), "last_checkpoint_sha256": None}
    common.serialization.atomic_write_json(common.paths.resolve_run_summary_path(run_dir), summary)

    assert experiments.run.validate_finished_run(run_dir)["summary"] == summary

    last.touch()
    with pytest.raises(experiments.run.RunLifecycleError, match="last checkpoint digest"):
        experiments.run.validate_finished_run(run_dir)
    last.unlink()
    learning.training.history.history_path(run_dir).write_text("{}", encoding="utf-8")
    with pytest.raises(experiments.run.RunLifecycleError, match="history_sha256"):
        experiments.run.validate_finished_run(run_dir)


def test_an_identity_another_run_owns_is_not_continued(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A start that would continue a run whose identity another directory owns is a rejected admission and leaves the run unchanged."""
    config_path, config, run_dir = _existing_run(tmp_path, monkeypatch, status="interrupted")
    owner = tmp_path / "outputs" / "owner"
    owner.mkdir()
    experiments.registry.ensure_bound(config, owner)
    # The lightweight run holds no restorable checkpoint.
    monkeypatch.setattr(experiments.run, "_admit_continuation_locked", lambda *_args, **_kwargs: {"config": config})
    _forbid_training(monkeypatch)
    before = _files(run_dir)

    assert cli_train.main([str(config_path)]) == 1

    stderr = capsys.readouterr().err
    assert "Run admission rejected: The identical experiment already exists at" in stderr
    assert "Traceback" not in stderr
    assert _files(run_dir) == before


def test_initialization_failure_never_looks_loadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Inject config-save failure immediately after run-directory allocation.

    The leaf must retain a failed status and remain non-loadable, preventing partial
    initialization from appearing complete merely because a directory exists.
    """
    run_dir = tmp_path / "run"

    def fail_save(*_args: Any, **_kwargs: Any) -> None:
        """Fail exactly where fresh-run initialization persists config."""
        msg = "injected config failure"
        raise OSError(msg)

    monkeypatch.setattr(experiments.run.config_loader, "save_yaml", fail_save)
    with pytest.raises(OSError, match="injected config failure"):
        experiments.run.prepare_fresh_run(_minimal_config(tmp_path), run_dir=run_dir)

    assert run_dir.is_dir()
    assert experiments.run.read_run_summary(run_dir)["status"] == "failed"


@pytest.mark.parametrize(("status", "evaluable"), [("completed", True), ("failed", False)])
def test_only_completed_runs_pass_the_shallow_evaluable_check(tmp_path: Path, status: str, evaluable: bool) -> None:
    """A failed run with every payload file present is still not evaluable."""
    run_dir = tmp_path / "run"
    for filename in common.paths.EVALUABLE_RUN_REQUIRED_FILES:
        (run_dir / filename).parent.mkdir(parents=True, exist_ok=True)
        (run_dir / filename).touch()
    common.serialization.atomic_write_json(
        common.paths.resolve_run_summary_path(run_dir),
        {"status": status},
    )

    assert common.paths.is_evaluable_run_dir(run_dir) is evaluable


def test_run_status_transitions_are_atomic_and_explicit(tmp_path: Path) -> None:
    """
    Drive one run through initialization, interruption, failure, resume, and completion.

    Atomic history must retain every state in order and reject a terminal transition,
    preserving an auditable lifecycle rather than only the latest label.
    """
    run_dir = experiments.run.allocate_run_directory(tmp_path / "run")
    path = ["initializing", "running", "interrupted", "running", "failed", "running", "completed"]
    for status in path:
        summary = experiments.run.transition_run_status(run_dir, status)

    assert summary["status"] == "completed"
    assert [entry["status"] for entry in summary["status_history"]] == path
    with pytest.raises(experiments.run.RunLifecycleError, match="Invalid run status transition"):
        experiments.run.transition_run_status(run_dir, "failed")


def test_runtime_sessions_append_requested_and_resolved_facts_without_rewriting_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Start with ``auto`` resolved to CPU, interrupt, then resume under explicit CPU.

    The second session must append requested/resolved facts without rewriting the
    first, preserving runtime history across portable resume.
    """
    run_dir = experiments.run.allocate_run_directory(tmp_path / "run-sessions")
    experiments.run.transition_run_status(run_dir, "initializing")
    monkeypatch.setattr(experiments.run.learning.device.torch.cuda, "is_available", lambda: False)
    first_resolution = experiments.run.learning.device.resolve_device("auto")
    first_started = datetime(2025, 1, 2, 3, 4, tzinfo=UTC)
    experiments.run.transition_run_status(
        run_dir,
        "running",
        updates=experiments.run.runtime_session_updates(
            run_dir,
            first_resolution,
            started_at=first_started,
            memory_batch=2,
        ),
    )
    first_session = experiments.run.read_run_summary(run_dir)["runtime_sessions"][0].copy()

    experiments.run.transition_run_status(run_dir, "interrupted")
    second_resolution = experiments.run.learning.device.resolve_device("cpu")
    second_started = datetime(2025, 1, 2, 5, 6, tzinfo=UTC)
    summary = experiments.run.transition_run_status(
        run_dir,
        "running",
        updates=experiments.run.runtime_session_updates(
            run_dir,
            second_resolution,
            started_at=second_started,
            memory_batch=2,
        ),
    )

    assert summary["runtime_sessions"][0] == first_session
    assert summary["runtime_sessions"][0]["requested_policy"] == "auto"
    assert summary["runtime_sessions"][0]["resolved_device"] == "cpu"
    assert summary["runtime_sessions"][1]["requested_policy"] == "cpu"
    assert summary["runtime_sessions"][1]["resolved_device"] == "cpu"
    assert summary["runtime_sessions"][1]["started_at"] == second_started.isoformat()
    assert summary["runtime_device"] == second_resolution.as_dict()
    # A CPU attempt records no driver; its precision and its end entry stay null until its model exists and it ends.
    assert summary["runtime_sessions"][1]["cuda_driver_version"] is None
    assert summary["runtime_sessions"][1]["precision"] is None
    assert set(summary["runtime_sessions"][1]["attempt"].values()) == {None}
    assert (summary["elapsed_seconds"], summary["attempted_train_seconds"], summary["duration_coverage"]) == (None, None, "unknown_attempts")


@pytest.mark.parametrize("earlier", ["earlier_contract", "malformed_attempt"])
def test_resume_refuses_a_summary_that_records_its_attempts_in_an_earlier_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, earlier: str
) -> None:
    """A run whose summary was not created under the current duration contract is not continued, also without any attempt."""
    config_path, _config, run_dir = _existing_run(tmp_path, monkeypatch, status="interrupted")
    summary_path = common.paths.resolve_run_summary_path(run_dir)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # The helper writes what a fresh run starts with: no sessions under the current contract.
    assert (summary["runtime_sessions"], summary["duration_contract"]) == ([], experiments.run.RUN_DURATION_CONTRACT)
    if earlier == "malformed_attempt":
        # An ended attempt without its committed work cannot enter complete totals.
        summary["runtime_sessions"] = [{"attempt": {"ended_at": "2025-01-02T03:04:00+00:00", "elapsed_seconds": 1.0, "train_seconds": 1.0}}]
    else:
        summary["duration_contract"] = {key: value for key, value in summary["duration_contract"].items() if key != "clock_source"}
    common.serialization.atomic_write_json(summary_path, summary)
    _forbid_training(monkeypatch)
    before = _files(run_dir)

    with pytest.raises(experiments.run.RunLifecycleError, match="earlier summary schema"):
        experiments.run.run_experiment(config_path)

    assert _files(run_dir) == before


@pytest.mark.parametrize("status", ["interrupted", "running", "failed"])
def test_an_unfinished_run_continues_from_its_last_checkpoint_unless_its_history_contradicts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    """
    The one admission of an unfinished run, a failed one included, validates the history against the last checkpoint it admits.

    A history that holds the last's counted epoch admits the attempt. A history without that epoch, or a best that is not
    the last's, is refused, and the run, its summary and runtime sessions included, stays byte-identical. The last is
    loaded as continuation source, the best only to be read.
    """
    config_path, config, run_dir = _existing_run(tmp_path, monkeypatch, status=status)
    identity = {"effective_config_digest": "a" * 64}
    loads: list[tuple[str, bool]] = []
    attempts: list[dict[str, Any]] = []
    # The last closed epoch 1 at its one committed update; the best agrees with it.
    payload = {"best_metric": 0.5, "best_epoch": 1, "best_weights": "current", "objective_history": [], "global_step": 1}
    payloads = {"last": payload, "best": payload}

    def load(_path: Path, *, expected_role: str, resume: bool = False, **_kwargs: Any) -> dict[str, Any]:
        loads.append((expected_role, resume))
        return payloads[expected_role]

    def attempt(**kwargs: Any) -> dict[str, Any]:
        attempts.append(kwargs)
        return {}

    monkeypatch.setattr(experiments.run, "_read_saved_data_artifacts", lambda *_args: (SimpleNamespace(as_payload=dict), {}))
    monkeypatch.setattr(experiments.run, "_validate_saved_data_contract", lambda *_args: None)
    monkeypatch.setattr(learning.training.checkpoint, "build_checkpoint_identity", lambda *_args, **_kwargs: identity)
    monkeypatch.setattr(learning.training.checkpoint, "load_checkpoint", load)
    monkeypatch.setattr(learning.training.checkpoint, "recorded_history_epochs", lambda _payload: 1)
    monkeypatch.setattr(experiments.run, "_execute_prepared_run_locked", attempt)
    binding: dict[str, Any] = {"task": "steady_flow", "run_name": str(config["run"]["name"]), "checkpoint_identity": identity}

    learning.training.history.make_epoch_state_callback(run_dir, **binding)(1, {"global_step": 1.0, "train/loss_total": 0.5}, None, True)
    experiments.run.run_experiment(config_path)
    assert loads == [("last", True), ("best", False)]
    assert [arguments["saved_last"] for arguments in attempts] == [payload]
    history_path = learning.training.history.history_path(run_dir)
    common.serialization.atomic_write_json(history_path, {**json.loads(history_path.read_text(encoding="utf-8")), "epochs": []})
    before = _files(run_dir)
    with pytest.raises(ValueError, match="behind the restored last checkpoint"):
        experiments.run.run_experiment(config_path)
    payloads["best"] = {**payload, "best_epoch": 2}
    with pytest.raises(experiments.run.RunLifecycleError, match="best and last checkpoints disagree"):
        experiments.run.run_experiment(config_path)
    assert len(attempts) == 1
    assert _files(run_dir) == before


def test_a_failure_before_the_runtime_session_exists_keeps_its_own_error(tmp_path: Path) -> None:
    """Recording that tracking never started must not replace the run's own failure when no session exists yet."""
    run_dir = experiments.run.allocate_run_directory(tmp_path / "early-failure")
    experiments.run.transition_run_status(run_dir, "initializing")
    error = RuntimeError("dataset admission failed")

    experiments.run._record_tracking_never_started(run_dir, "session-0", error, "Local run admission failed before tracking initialization.")

    assert str(error) == "dataset admission failed"
    assert any("could not record this failure" in note for note in getattr(error, "__notes__", ()))


def test_runtime_session_records_the_slurm_provenance_of_its_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Attach worker evidence to this session without altering run identity."""
    run_dir = experiments.run.allocate_run_directory(tmp_path / "slurm-session")
    experiments.run.transition_run_status(run_dir, "initializing")
    provenance = {"job_id": "12345", "source_commit": "a" * 40, "source_worktree_sha256": "b" * 64, "source_transition": "explicit"}
    monkeypatch.setenv("ML_SLURM_PROVENANCE", json.dumps(provenance))
    resolution = experiments.run.learning.device.resolve_device("cpu")

    summary = experiments.run.transition_run_status(
        run_dir,
        "running",
        updates=experiments.run.runtime_session_updates(run_dir, resolution, started_at=datetime.now(UTC), memory_batch=2),
    )

    assert summary["runtime_sessions"][0]["slurm"] == provenance
    assert "slurm" not in summary["runtime_device"]


def test_tracking_state_updates_merge_into_exactly_one_runtime_session(
    tmp_path: Path,
) -> None:
    """
    Merge observer facts into one running session under the writer lease.

    The update must keep status history and earlier tracking facts, change only the
    named session, and refuse a session id that is not recorded exactly once.
    """
    run_dir = experiments.run.allocate_run_directory(tmp_path / "tracking-sessions")
    experiments.run.transition_run_status(run_dir, "initializing")
    resolution = experiments.run.learning.device.resolve_device("cpu")
    experiments.run.transition_run_status(
        run_dir,
        "running",
        updates=experiments.run.runtime_session_updates(
            run_dir,
            resolution,
            started_at=datetime(2025, 1, 2, 3, 4, tzinfo=UTC),
            memory_batch=2,
            session_id="first-session",
            tracking_state={
                "requested_mode": "online",
                "status": "active",
            },
        ),
    )
    history = copy.deepcopy(experiments.run.read_run_summary(run_dir)["status_history"])

    with experiments.run.run_writer_lease(run_dir):
        updated = experiments.run._update_runtime_session_locked(
            run_dir,
            "first-session",
            {"wandb_run_id": "opaque-run-id", "last_logged_step": 2, "status": "failed", "failed_operation": "history"},
        )
        with pytest.raises(experiments.run.RunLifecycleError, match="Expected one runtime session"):
            experiments.run._update_runtime_session_locked(run_dir, "other-session", {"status": "failed"})

    assert updated["status"] == "running"
    assert updated["status_history"] == history
    assert experiments.run.read_run_summary(run_dir)["runtime_sessions"] == updated["runtime_sessions"]
    tracking_state = updated["runtime_sessions"][0]["tracking"]
    assert tracking_state["requested_mode"] == "online"
    assert tracking_state["wandb_run_id"] == "opaque-run-id"
    assert tracking_state["status"] == "failed"
    assert tracking_state["failed_operation"] == "history"


def _hold_run_writer_lease(
    run_dir: Path,
    acquired: Any,
    release: Any,
    outcomes: Any,
) -> None:
    """
    Hold one run-writer lease while the parent probes resume admission.

    Events make lease acquisition and release deterministic. The outcome queue
    reports timeout, release, or an unexpected worker exception.
    """
    try:
        with experiments.run.run_writer_lease(run_dir):
            acquired.set()
            if not release.wait(timeout=10):
                outcomes.put("timed out")
                return
        outcomes.put("released")
    except Exception as error:  # noqa: BLE001 -- thread lease helper must report arbitrary acquisition failures to its test owner
        outcomes.put(f"{type(error).__name__}: {error}")


def test_shared_file_lock_admits_readers_and_refuses_an_active_writer(tmp_path: Path) -> None:
    """Share one lock file between sibling-thread readers; a fail-fast reader is blocked by a writer."""
    lock_path = tmp_path / "shared.lock"
    outcomes: queue.Queue[str] = queue.Queue()

    def read() -> None:
        """Attempt sibling-thread shared acquisition and report its boundary result."""
        try:
            with common.locking.shared_file_lock(lock_path, blocking=False):
                outcomes.put("read")
        except common.locking.FileLockUnavailableError:
            outcomes.put("blocked")

    for hold in (common.locking.shared_file_lock, common.locking.exclusive_file_lock):
        with hold(lock_path, blocking=False):
            reader = threading.Thread(target=read)
            reader.start()
            reader.join(timeout=5)

    assert [outcomes.get_nowait(), outcomes.get_nowait()] == ["read", "blocked"]


@pytest.mark.parametrize(
    "load_inference",
    [
        pytest.param(lambda run_dir: learning.inference.context.load_inference_context(run_dir=run_dir, device_policy="cpu"), id="steady"),
        pytest.param(
            lambda run_dir: learning.inference.transient.build_transient_inference_context(completed=experiments.run.validate_evaluable_run(run_dir)),
            id="transient",
        ),
    ],
)
def test_inference_of_both_tasks_refuses_a_run_while_a_writer_holds_it(load_inference: Callable[[Path], object], tmp_path: Path) -> None:
    """Steady and transient inference admit a run through the same reader lease, so neither reads a run being written."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    acquired, release = threading.Event(), threading.Event()
    outcomes: queue.Queue[str] = queue.Queue()
    holder = threading.Thread(target=_hold_run_writer_lease, args=(run_dir, acquired, release, outcomes))
    holder.start()
    try:
        assert acquired.wait(timeout=5)
        with pytest.raises(experiments.run.RunLifecycleError, match="active writer lease"):
            load_inference(run_dir)
    finally:
        release.set()
        holder.join(timeout=10)

    assert outcomes.get(timeout=5) == "released"


@pytest.mark.integration
def test_start_and_saved_resume_reject_a_second_process_writer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Hold a run-writer lease in one process while a second process attempts to continue the run.

    Both the rerun of the authored config and the saved-config resume must fail on
    the active writer before any run state is read for continuation or mutated.
    """
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("POSIX fork context is required for process lease coverage")
    context = mp.get_context("fork")
    config_path, config, run_dir = _existing_run(tmp_path, monkeypatch, status="interrupted")
    before = _files(run_dir)
    acquired = context.Event()
    release = context.Event()
    outcomes = context.Queue()
    holder = context.Process(
        target=_hold_run_writer_lease,
        args=(run_dir, acquired, release, outcomes),
    )
    holder.start()
    try:
        assert acquired.wait(timeout=5)
        for resume in (None, run_dir):
            with pytest.raises(experiments.run.RunLifecycleError, match="active writer lease"):
                experiments.run._run_resolved_experiment(config, config_path=config_path, resume=resume)
    finally:
        release.set()
        holder.join(timeout=10)
        if holder.is_alive():
            holder.terminate()
            holder.join(timeout=5)

    assert holder.exitcode == 0
    assert outcomes.get(timeout=5) == "released"
    lock_path = common.paths.resolve_run_lock_path(run_dir)
    assert lock_path.parent == tmp_path / "training/03_experiments/.state/runs/locks"
    assert lock_path.is_file()
    assert lock_path.stat().st_size == 0
    assert not list(run_dir.rglob("*.lock"))
    assert _files(run_dir) == before


def test_saved_effective_resume_service_preserves_exact_science_and_refuses_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Admission of a saved config, also in a renamed bundle, delegates the exact resolved request; it takes no scientific override."""
    config = configs.resolve(configs.direct_config(), output_root=tmp_path)
    run_dir = tmp_path / "renamed_direct_bundle"
    source = configs.write_yaml(run_dir / "config.yaml", config)
    calls: dict[str, Any] = {}

    def execute(requested: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls["requested"] = requested
        calls.update(kwargs)
        return {"result": {"status": "completed"}, "run_dir": run_dir}

    monkeypatch.setattr(experiments.run, "_run_resolved_experiment", execute)
    original = source.read_bytes()
    experiments.run.run_experiment(source, resume=run_dir)
    requested = calls["requested"]
    assert calls["resume"] == run_dir.resolve()
    assert requested["training"] == config["training"]
    assert requested["model"] == config["model"]
    assert requested["data"] == config["data"]
    assert requested["run"]["layout"] == config["run"]["layout"]
    assert source.read_bytes() == original
    overrides: tuple[dict[str, Any], ...] = (
        {"train_dataset": "different"},
        {"seed": 19},
        {"length": int(config["training"]["length"]) + 1},
        {"output_root": tmp_path / "elsewhere"},
    )
    for override in overrides:
        with pytest.raises(ValueError, match="cannot override scientific"):
            experiments.run.run_experiment(source, resume=run_dir, **override)


def test_seed_override_selects_the_seed_leaf_and_seed_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A replicate seed replaces run.seed before the layout and seed plan derive, so it needs no further config file."""
    request = configs.write_config(tmp_path, configs.direct_config())
    authored_seed = configs.direct_config()["run"]["seed"]
    calls: list[dict[str, Any]] = []

    def execute(requested: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        calls.append(requested)
        return {"result": {"status": "completed"}, "run_dir": tmp_path}

    monkeypatch.setattr(experiments.run, "_run_resolved_experiment", execute)

    experiments.run.run_experiment(request, device="cpu", output_root=tmp_path, seed=19)

    (requested,) = calls
    assert requested["run"]["seed"] == requested["run"]["layout"]["seed"] == 19 != authored_seed
    training = requested["training"]
    group = f"seed-19__n-{training['length']}__k-{training['units_per_update']}__sch-cosine"
    assert common.paths.resolve_config_run_dir(requested).name == group
    assert experiments.run.build_seed_plan(requested["run"]["seed"]) == experiments.run.build_seed_plan(19)
    assert experiments.run.build_seed_plan(19) != experiments.run.build_seed_plan(authored_seed)


@pytest.mark.parametrize(
    ("build", "status"), [(configs.direct_config, "unsuccessful"), (configs.transient_config, "completed")], ids=["steady", "transient"]
)
def test_a_finished_run_is_never_extended_and_another_budget_is_another_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, build: Callable[[], dict[str, Any]], status: str
) -> None:
    """A finished run is never resumed, and a longer budget names another run."""
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "training"))
    raw, longer_raw = build(), build()
    longer_raw["training"]["length"] *= 2
    config, longer = (configs.resolve(item, output_root=tmp_path) for item in (raw, longer_raw))
    run_dir = common.paths.resolve_config_run_dir(config)
    run_state.write_lightweight_run_state(run_dir, config, status=status, completed_epoch=1)
    _forbid_training(monkeypatch)
    before = _files(run_dir)

    with pytest.raises(experiments.run.RunLifecycleError, match="never extended"):
        experiments.run._run_resolved_experiment(config, config_path=common.paths.resolve_run_config_path(run_dir), resume=run_dir)
    assert _files(run_dir) == before
    assert common.paths.resolve_config_run_dir(longer) != run_dir
    assert learning.training.checkpoint.config_digest(longer) != learning.training.checkpoint.config_digest(config)


def test_the_directory_of_a_trial_is_not_resumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The study repeats an interrupted draw as a new trial, so --resume refuses a trial before any admission."""
    source = config_naming.ConfigSource("steady_flow", common.paths.OPTUNA_FAMILY, "study")
    config = config_loader.resolve_config(configs.direct_config(), source=source, trial=0, output_root=tmp_path)
    run_dir = common.paths.resolve_config_run_dir(config)
    source = configs.write_yaml(run_dir / "config.yaml", config)

    def execute(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        pytest.fail("a trial must be refused before any resume admission or execution")

    monkeypatch.setattr(experiments.run, "_run_resolved_experiment", execute)

    with pytest.raises(experiments.run.RunLifecycleError, match="Trials are not resumed"):
        experiments.run.run_experiment(source, resume=run_dir)


def test_job_log_owner_is_recorded_only_inside_a_job_and_a_failed_write_only_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Without JOB_LOG_OWNERS_FILE nothing is written; with it every call appends one resolved line; a failed write warns."""
    owner = tmp_path / "run"
    owners_file = tmp_path / "owners"
    monkeypatch.delenv("JOB_LOG_OWNERS_FILE", raising=False)
    common.paths.record_job_log_owner(owner)
    assert not tuple(tmp_path.iterdir())

    monkeypatch.setenv("JOB_LOG_OWNERS_FILE", str(owners_file))
    common.paths.record_job_log_owner(owner)
    common.paths.record_job_log_owner(owner / ".." / "run")
    assert owners_file.read_text(encoding="utf-8").splitlines() == [str(owner.resolve())] * 2
    assert capfd.readouterr().err == ""

    monkeypatch.setenv("JOB_LOG_OWNERS_FILE", str(tmp_path / "missing" / "owners"))
    common.paths.record_job_log_owner(owner)
    assert capfd.readouterr().err.count("Warning:") == 1


@pytest.mark.parametrize(("start", "recorded"), [("fresh", 1), ("refused_resume", 0), ("trial", 0)])
def test_a_fresh_run_records_its_folder_as_job_log_owner_even_when_its_device_check_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: str, recorded: int
) -> None:
    """
    A fresh execution records its run folder before any check can fail it; a trial's logs belong to its study.

    A resume records it only when its attempt starts, so one that ends before, here by its device check, names no owner
    and changes nothing in the run (the steady lifecycle test starts one).
    """
    owners_file = tmp_path / "owners"
    monkeypatch.setenv("JOB_LOG_OWNERS_FILE", str(owners_file))
    config = _minimal_config(tmp_path / "outputs")
    if start == "trial":
        source = config_naming.ConfigSource("steady_flow", common.paths.OPTUNA_FAMILY, "study")
        config = config_loader.resolve_config(configs.direct_config(), source=source, trial=0, output_root=tmp_path / "outputs")
        assert experiments.run.is_trial_config(config)
    run_dir = experiments.run.prepare_fresh_run(config)
    before = _files(run_dir)

    def interrupt(*_args: Any, **_kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(experiments.run, "_validated_runtime_device", interrupt)
    resolution = experiments.run.learning.device.resolve_device("cpu")

    def execute() -> None:
        if start != "refused_resume":
            experiments.run.execute_prepared_run(config, run_dir=run_dir, device_resolution=resolution)
            return
        with experiments.run.run_writer_lease(run_dir):
            experiments.run._execute_prepared_run_locked(
                config, run_dir=run_dir, persisted_config=config, saved_split_indices={}, saved_last={}, device_resolution=resolution
            )

    with pytest.raises(KeyboardInterrupt):
        execute()

    lines = owners_file.read_text(encoding="utf-8").splitlines() if owners_file.exists() else []
    assert lines == [str(run_dir.resolve())] * recorded
    if start == "refused_resume":
        assert _files(run_dir) == before
    else:
        assert experiments.run.read_run_summary(run_dir)["status"] == "interrupted"
