"""Protect the training loop around its checkpoints: exact resume, best and last publication and the records of a run.

Responsibilities:
  - Check exact resumed state and history, also inside an epoch, and finalization without training
  - Check the wall-time cadence of last, checkpoint roles and keys, and that a failed write keeps the pair
  - Check validation cadence, objective selection, and that no held-out role is evaluated in training
  - Check that a validation point and the best take the better of the current and the averaged weights
  - Check that a run commits exactly its length and that the warm-up position follows it, also across a resume
  - Check that a divergence ends the run with its best checkpoint and keeps its last committed training values
  - Check that a resume is admitted only in the producing environment and container, while reading admits a
    native and a container checkpoint alike, and that any other identity difference is the run's error

Design principles:
  - Synthetic deterministic training distinguishes best selection from last resume state

This module does NOT:
  - Allocate run directories or validate high-level inference admission
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
from support import run_state
from support.synthetic_task import UnitItems
from torch import nn
from torch.optim.sgd import SGD
from torch.utils.data import DataLoader, Dataset

from src import common, experiments, learning
from src.datasets.runtime.dataset_runtime_units import UnitSampler

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_CPU = torch.device("cpu")
_CONTINUATION_KEYS = frozenset(
    {
        "next_epoch",
        "training_part",
        "scheduler_state_dict",
        "python_rng_state",
        "numpy_rng_state",
        "torch_cpu_rng_state",
        "torch_cuda_rng_states",
        "train_sampler_state_dict",
    }
)
_HELD_OUT_ROLES = ("id_test", "material_ood", "parameter_ood")


class _MappingDataset(Dataset[dict[str, torch.Tensor]]):
    """Hold twelve fixed two-feature regression cases."""

    def __init__(self) -> None:
        self.x = torch.linspace(-1.0, 1.0, 24).reshape(12, 2)
        self.y = torch.stack((self.x[:, 0] - self.x[:, 1], self.x[:, 0] + 0.5 * self.x[:, 1]), dim=1)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"x": self.x[index], "y": self.y[index]}


class _DatasetMSE:
    """Accumulate the element-mean squared error under the evaluation metric protocol."""

    id = "mse"

    def reset(self) -> None:
        """Clear accumulated squared error and element count."""
        self.total = 0.0
        self.count = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor, *, batch_index: int) -> None:
        """Accumulate one physical batch."""
        del batch_index
        self.total += float((pred - target).square().sum())
        self.count += pred.numel()

    def compute(self) -> float:
        """Return the global element-mean squared error."""
        return self.total / self.count

    def components(self) -> dict[str, float]:
        """Return no components, like a field metric without unavailable cases."""
        return {}


class _ObjectiveStreamMetric(_DatasetMSE):
    """Return one prescribed objective per evaluation, in order."""

    def __init__(self, values: list[float]) -> None:
        self.values = iter(values)

    def compute(self) -> float:
        """Consume and return the next prescribed objective."""
        return next(self.values)


class _StatefulLoss(nn.Module):
    """MSE with explicit warm-up state that exact resume must preserve."""

    physics_terms = ("momentum", "continuity", "boundary")

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("progress", torch.tensor(-1.0, dtype=torch.float64))

    def set_progress(self, progress: float) -> None:
        """Persist the committed budget fraction in module state."""
        self.progress.fill_(progress)

    def unit_components(self, pred: torch.Tensor, *, y: torch.Tensor, **_evidence: object) -> dict[str, torch.Tensor]:
        """Return every case's mean squared error."""
        return {"total": (pred - y).square().flatten(1).mean(dim=1)}

    def telemetry_state(self) -> dict[str, float]:
        """Return term weights that grow with the warm-up position."""
        return {f"weight_{term}": float(self.progress.item()) for term in self.physics_terms}


class _DivergingLoss(_StatefulLoss):
    """Return a non-finite loss from the given committed budget fraction on."""

    def __init__(self, diverge_at: float, value: float = math.nan) -> None:
        super().__init__()
        self.diverge_at, self.value = diverge_at, value

    def unit_components(self, pred: torch.Tensor, *, y: torch.Tensor, **_evidence: object) -> dict[str, torch.Tensor]:
        """Return the MSE until the divergence, then the non-finite value on the prediction graph."""
        components = super().unit_components(pred, y=y)
        if float(self.progress.item()) >= self.diverge_at:
            return {"total": components["total"] + self.value}
        return components


class _StopRunError(Exception):
    """Stop a synthetic run from its event callback."""


def _stopping_at(step: int) -> Callable[[int, dict[str, float]], None]:
    """Return an event callback that stops the run at one committed optimizer step."""

    def stop(current: int, _values: dict[str, float]) -> None:
        if current == step:
            raise _StopRunError

    return stop


def _config(epochs: int, *, direction: str = "minimize") -> dict[str, Any]:
    """Return the minimal resolved training contract used by loop tests."""
    objective = {
        "id": "mse",
        "kind": "mse",
        "space": "normalized",
        "fields": ["first", "second"],
        "reduction": "element_mean",
        "direction": direction,
    }
    return {
        "task": "steady_flow",
        "run": {"device": "cpu"},
        "training": {"length": 12 * epochs},
        "evaluation": {"objective": objective},
        "tracking": {"wandb": {"monitor": {"enabled": False, "max_cases": 1}}},
    }


def _budget(epochs: int) -> learning.training.budget.TrainingBudget:
    """
    Return a budget of ``epochs`` times the twelve cases.

    With one update of all twelve cases per epoch each of at most ten epoch ends crosses at least one of the 10 validation
    points and validates exactly once, and the global step equals the epoch.
    """
    return learning.training.budget.TrainingBudget(unit="units", total=12 * epochs)


def _identity(*, direction: str = "minimize") -> dict[str, Any]:
    """Build a complete checkpoint identity of one synthetic steady run."""

    def digests(*labels: str) -> dict[str, str]:
        return {label: hashlib.sha256(label.encode()).hexdigest() for label in labels}

    datasets = ("train", "material_ood", "parameter_ood")
    return {
        "identity_contract_sha256": learning.training.checkpoint.TRAINING_IDENTITY_CONTRACT_DIGEST,
        "task": "steady_flow",
        **digests("task_contract_digest", "effective_config_digest", "split_contract_digest", "normalizer_sha256"),
        "dataset_ids": {role: f"{role}-dataset" for role in datasets},
        "dataset_fingerprints": digests(*datasets),
        "split_membership_digests": digests(*datasets, "validation", "id_test"),
        "numerical_environment": learning.training.checkpoint.numerical_environment_identity(),
        "objective": _config(1, direction=direction)["evaluation"]["objective"],
    }


def _components(
    seed: int,
    *,
    loss: nn.Module | None = None,
    dropout: float = 0.2,
    units_per_update: int = 12,
    memory_batch: int = 4,
) -> dict[str, Any]:
    """Return seeded stateful parts of the loop by their argument names; the unit sampler updates once per epoch by default."""
    experiments.run.seed_process(seed, device=_CPU)
    dataset = _MappingDataset()
    sampler = UnitSampler(
        unit_kind="case",
        cases=range(12),
        keys=None,
        units_per_update=units_per_update,
        memory_batch=memory_batch,
        seed=seed + 1,
    )
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Dropout(dropout), nn.Linear(8, 2))
    optimizer = SGD(model.parameters(), lr=0.05, momentum=0.8)
    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": learning.training.optim.CosineSchedule(optimizer, start_rate=0.05),
        "train_loss": _StatefulLoss() if loss is None else loss,
        "train_loader": DataLoader(UnitItems(dataset), batch_sampler=sampler),
        "eval_loader": DataLoader(dataset, batch_size=4, shuffle=False),
    }


def _train(
    run_dir: Path, components: dict[str, Any], *, epochs: int, objectives: list[float] | None = None, resume: bool = False, **options: Any
) -> dict[str, Any]:
    """Train the components in ``run_dir`` for ``epochs`` passes, with the real objective or prescribed ones, anew or from its last checkpoint."""
    run_dir.mkdir(exist_ok=True)
    arguments: dict[str, Any] = {
        "config": _config(epochs),
        "device": _CPU,
        "eval_metrics": {"mse": _DatasetMSE() if objectives is None else _ObjectiveStreamMetric(objectives)},
        "save_dir": run_dir,
        "checkpoint_identity": _identity(),
        "budget": _budget(epochs),
    }
    arguments |= {**components, **options}
    loader, scheduler = arguments.pop("train_loader"), arguments.pop("scheduler")
    arguments["parts"] = (learning.training.loop.TrainingPart("normal", 0, arguments["budget"].total, loader, scheduler),)
    return (run_state.resume_training if resume else learning.training.loop.train_loop)(**arguments)


def _saved(run_dir: Path, role: str) -> dict[str, Any]:
    """Return one saved checkpoint payload."""
    return torch.load(run_dir / f"{role}_checkpoint.pt", map_location="cpu", weights_only=False)


def _capture(components: dict[str, Any]) -> dict[str, Any]:
    """Return a last checkpoint of untrained components after one committed update group."""
    sampler = components["train_loader"].batch_sampler
    sampler.begin_epoch(0)
    sampler.advance(sampler.groups(12)[0])
    return learning.training.checkpoint.make_checkpoint(
        role="last",
        identity=_identity(),
        completed_epoch=1,
        epoch_ended=True,
        global_step=0,
        best_metric=None,
        best_epoch=None,
        objective_history=[],
        runtime_device=_CPU,
        training_work=dict.fromkeys(learning.training.checkpoint.TRAINING_WORK_KEYS, 0),
        budget=_budget(4),
        loss=components["train_loss"],
        **{name: components[name] for name in ("model", "optimizer", "scheduler", "train_loader")},
    )


def _restore(payload: dict[str, Any], components: dict[str, Any], *, expected_identity: dict[str, Any]) -> None:
    """Restore a checkpoint of ``_capture`` into other components."""
    learning.training.checkpoint.restore_checkpoint(
        payload,
        expected_identity=expected_identity,
        budget=_budget(4),
        loss=components["train_loss"],
        **{name: components[name] for name in ("model", "optimizer", "scheduler", "train_loader")},
    )


def _without_clock(values: dict[str, Any]) -> dict[str, Any]:
    """Drop the measured operational timing and optimisation seconds, which vary between invocations, from a result or budget."""
    kept = {key: value for key, value in values.items() if key not in {"operational_timing", "train_seconds"}}
    if "budget" in kept:
        kept["budget"] = _without_clock(kept["budget"])
    return kept


def _assert_nested_equal(left: Any, right: Any) -> None:
    """Compare nested tensor, NumPy, collection, and scalar state exactly."""
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for left_value, right_value in zip(left, right, strict=True):
            _assert_nested_equal(left_value, right_value)
    else:
        assert left == right


def _averaged_run(run_dir: Path, *, decay: float | None, objectives: list[float] | None = None) -> tuple[Any, ...]:
    """Train four epochs without dropout and with a weight average of ``decay``; return the result and every epoch's event, weights and best."""
    components = _components(61, dropout=0.0)
    model, events, weights, bests = components["model"], [], [], []

    def observe(_step: int, values: dict[str, float]) -> None:
        events.append(values)
        weights.append(copy.deepcopy(dict(model.state_dict())))
        bests.append(_saved(run_dir, "best"))

    average = learning.training.optim.build_weight_average(model, {"training": {"weight_average": decay}})
    result = _train(run_dir, components, epochs=4, objectives=objectives, event_callback=observe, weight_average=average)
    return result, events, weights, bests


def test_the_best_checkpoint_holds_the_better_of_the_current_and_the_averaged_weights(tmp_path: Path) -> None:
    """
    Every point validates both weights in turn; the point and the best take the better value and name its weights.

    The prescribed objectives are (current, averaged) = (0.5, 0.6), (0.4, 0.3), (0.2, 0.7) and (0.9, 0.9): the average leads
    after epoch 2, the current weights after epoch 3. The average moves half-way to the weights of every step after the first.
    """
    objectives = [0.5, 0.6, 0.4, 0.3, 0.2, 0.7, 0.9, 0.9]
    result, events, weights, bests = _averaged_run(tmp_path, decay=0.5, objectives=objectives)

    averages = [weights[0]]
    for current in weights[1:]:
        averages.append({name: value + 0.5 * (current[name] - value) for name, value in averages[-1].items()})
    assert [best["best_weights"] for best in bests] == ["current", "averaged", "current", "current"]
    for best, expected in zip(bests, (weights[0], averages[1], weights[2], weights[2]), strict=True):
        assert all(torch.allclose(value, expected[name], rtol=1.0e-6, atol=1.0e-7) for name, value in best["model_state_dict"].items())
    assert [event["id/mse"] for event in events] == [0.5, 0.3, 0.2, 0.9]
    assert [(event["weight_average/objective_current"], event["weight_average/objective_averaged"]) for event in events] == list(
        itertools.batched(objectives, 2)
    )
    assert [entry["value"] for entry in result["objective_history"]] == [0.5, 0.3, 0.2, 0.9]
    last = _saved(tmp_path, "last")
    assert last["best_weights"] == "current"
    for name, value in averages[3].items():
        torch.testing.assert_close(last["weight_average_state_dict"][f"module.{name}"], value)


def test_a_weight_average_leaves_training_unchanged(tmp_path: Path) -> None:
    """The average only observes: the trained weights equal those without it, and a run without it saves none."""
    _result, _events, plain, _bests = _averaged_run(tmp_path / "plain", decay=None)
    _result, _events, averaged, _bests = _averaged_run(tmp_path / "averaged", decay=0.5)
    _assert_nested_equal(averaged, plain)
    assert _saved(tmp_path / "plain", "last")["weight_average_state_dict"] is None


def test_with_every_option_off_the_loop_is_the_plain_seeded_training_step(tmp_path: Path) -> None:
    """Without mirroring and averaging every epoch gives bit for bit the weights of a hand-written shuffle, accumulation and step."""
    _result, _events, trained, _bests = _averaged_run(tmp_path, decay=None)

    model = _components(61, dropout=0.0)["model"]
    optimizer = SGD(model.parameters(), lr=0.05, momentum=0.8)
    dataset, orders = _MappingDataset(), torch.Generator().manual_seed(62)
    for epoch in range(4):
        for group in optimizer.param_groups:
            group["lr"] = 0.05 * learning.training.optim.cosine_factor(epoch / 4)
        optimizer.zero_grad()
        for cases in torch.randperm(12, generator=orders).split(4):
            errors = (model(dataset.x[cases]) - dataset.y[cases]).square().mean(dim=1)
            (errors.sum() / 12).backward()
        optimizer.step()
        _assert_nested_equal(trained[epoch], dict(model.state_dict()))


def test_uninterrupted_and_resumed_training_are_state_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Compare one uninterrupted four-epoch run with a run interrupted after epoch 2 and resumed.

    Model, optimizer, cosine rates, budget, loss warmup, loader epoch, RNG, objective, and
    history state must match, proving ``last_checkpoint.pt`` is sufficient continuation.
    """
    full_dir, resumed_dir = tmp_path / "full", tmp_path / "resumed"
    full, full_rates = _components(151), []
    full_result = _train(full_dir, full, epochs=4, event_callback=lambda _step, values: full_rates.append(values["optimization/learning_rate"]))
    resumed_rates: list[float] = []

    def observe(step: int, values: dict[str, float]) -> None:
        resumed_rates.append(values["optimization/learning_rate"])
        assert step == len(resumed_rates)
        if step == 2:
            raise _StopRunError

    # Every event publishes a last, so the interruption after epoch 2 leaves its exact state.
    monkeypatch.setattr(learning.training.loop, "LAST_CHECKPOINT_INTERVAL_SECONDS", 0.0)
    with pytest.raises(_StopRunError):
        _train(resumed_dir, _components(151), epochs=4, event_callback=observe)
    # The interrupted last holds the rate of its own committed progress, not the one its last group trained with.
    interrupted = _saved(resumed_dir, "last")
    assert interrupted["budget_state_dict"]["units"] / interrupted["budget_state_dict"]["total"] == 0.5
    assert interrupted["optimizer_state_dict"]["param_groups"][0]["lr"] == 0.05 * learning.training.optim.cosine_factor(0.5)
    resumed = _components(999)
    resumed_result = _train(resumed_dir, resumed, epochs=4, resume=True, event_callback=observe)

    # Each event reports η(p) of the committed progress (one epoch of four per event), so the budget end reports 0.
    assert resumed_rates == full_rates
    assert full_rates == pytest.approx([0.05 * learning.training.optim.cosine_factor(epoch / 4) for epoch in range(1, 5)], abs=1e-15)
    assert full_rates[-1] == 0.0
    # Clocks vary between invocations; every scientific result and all model, optimizer, checkpoint and RNG states are exact.
    assert _without_clock(resumed_result) == _without_clock(full_result) | {
        "checkpoint_path": str(resumed_dir / "best_checkpoint.pt"),
        "best_checkpoint_path": str(resumed_dir / "best_checkpoint.pt"),
        "last_checkpoint_path": str(resumed_dir / "last_checkpoint.pt"),
    }
    # Four epochs of one twelve-case group; the resumed segment continues the counts of its checkpoint.
    work = resumed_result["training_work"]
    assert (work["optimizer_steps"], work["gradient_predictions"], work["units"]) == (4, 48, 48)
    for name in ("model", "optimizer", "scheduler", "train_loss"):
        _assert_nested_equal(full[name].state_dict(), resumed[name].state_dict())

    full_last, resumed_last = _saved(full_dir, "last"), _saved(resumed_dir, "last")
    assert full_last["budget_state_dict"]["validated_point"] == learning.training.budget.VALIDATION_POINTS
    for last in (full_last, resumed_last):
        last["budget_state_dict"] = _without_clock(last["budget_state_dict"])
    _assert_nested_equal(full_last, resumed_last)


def test_caller_owned_attempt_work_holds_the_work_of_the_newest_last_when_an_event_callback_stops_the_run(tmp_path: Path) -> None:
    """A run stopped from its event callback leaves its caller the work it started from and the work its newest last checkpoint holds."""
    work, budget = learning.training.loop.AttemptWork(), _budget(4)
    with pytest.raises(_StopRunError):
        # Epoch 2 brings no new best, so only epoch 1 has a last checkpoint when the run stops.
        _train(tmp_path, _components(151), epochs=4, objectives=[0.5, 0.6], event_callback=_stopping_at(2), attempt_work=work, budget=budget)

    assert work.at_start == {**dict.fromkeys(learning.training.checkpoint.TRAINING_WORK_KEYS, 0), "train_seconds": 0.0}
    last, durable = _saved(tmp_path, "last"), work.durable
    assert durable == {**last["training_work"], "train_seconds": last["budget_state_dict"]["train_seconds"]}
    # One epoch of one twelve-case group is committed; the second was computed and a resume trains it again.
    assert (last["training_work"]["optimizer_steps"], last["training_work"]["units"]) == (1, 12)
    assert budget.train_seconds > last["budget_state_dict"]["train_seconds"] > 0.0


@pytest.mark.parametrize(
    ("objectives", "observer_seconds", "best_epochs", "last_epochs"),
    [
        pytest.param([0.5, 0.6, 0.4, 0.45, 0.47], 0.0, [1, 3], [1, 3, 5], id="new-best-and-terminal"),
        pytest.param([0.5, 0.6, 0.7, 0.8], 1000.0, [1], [1, 3, 4], id="interval-elapsed"),
    ],
)
def test_last_is_published_at_new_bests_elapsed_intervals_and_the_terminal_epoch_only(
    objectives: list[float],
    observer_seconds: float,
    best_epochs: list[int],
    last_epochs: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The first epoch and every new best get a ``last``; otherwise ``last`` waits for the 30-minute interval or the loop's end.

    On a clock where an evaluation takes 3 s, a capture 2 s and a publication 5 s, the checkpoint time holds captures and
    publications, the event time ends before the publication and the training time holds none of them.
    """
    published: list[tuple[str, int]] = []
    events: list[dict[str, float]] = []
    clock = [0.0]

    def now() -> float:
        clock[0] += 1.0e-3
        return clock[0]

    def timed(seconds: float, call: Callable[..., Any]) -> Callable[..., Any]:
        def slow(*args: Any, **kwargs: Any) -> Any:
            clock[0] += seconds
            return call(*args, **kwargs)

        return slow

    real_save = learning.training.checkpoint.save_checkpoints

    def record(*publications: tuple[dict[str, Any], Path]) -> None:
        published.extend((payload["checkpoint_role"], payload["completed_epoch"]) for payload, _path in publications)
        real_save(*publications)

    def observe(_epoch: int, metrics: dict[str, float]) -> None:
        events.append(metrics)
        clock[0] += observer_seconds

    monkeypatch.setattr(learning.training.checkpoint, "save_checkpoints", timed(5.0, record))
    monkeypatch.setattr(learning.training.checkpoint, "make_checkpoint", timed(2.0, learning.training.checkpoint.make_checkpoint))
    monkeypatch.setattr(learning.training.loop, "eval_one_epoch", timed(3.0, learning.training.loop.eval_one_epoch))
    monkeypatch.setattr(learning.training.loop.time, "monotonic", now)
    monkeypatch.setattr(learning.training.loop.time, "perf_counter", now)
    epochs = len(objectives)
    result = _train(tmp_path, _components(23), epochs=epochs, objectives=objectives, event_callback=observe)

    assert result["status"] == "completed"
    assert [epoch for role, epoch in published if role == "best"] == best_epochs
    assert [epoch for role, epoch in published if role == "last"] == last_epochs
    assert [event["checkpoint/last_published"] for event in events] == [float(epoch in last_epochs) for epoch in range(1, epochs + 1)]
    timing = result["operational_timing"]
    assert timing["checkpoint_capture_and_publication_attempts"] == len(published)
    assert timing["checkpoint_capture_and_publication_seconds"] == pytest.approx(2.0 * len(published) + 5.0 * len(last_epochs), abs=0.5)
    durations = [event["system/event_duration_seconds"] for event in events]
    assert durations == pytest.approx([3.0 + 2.0 * (epoch in best_epochs) for epoch in range(1, epochs + 1)], abs=0.5)
    assert all(0.0 < event["system/train_duration_seconds"] < 0.5 for event in events)


def _history_loop(run_dir: Path, objectives: list[float], *, epochs: int = 2, resume: bool = False, **options: Any) -> dict[str, Any]:
    """Train three groups of four cases per epoch through the real history writer, reconciled to ``last`` on resume."""
    binding: dict[str, Any] = {"task": "steady_flow", "run_name": "history", "checkpoint_identity": _identity()}
    counted: dict[str, Any] = {"completed_epoch": 0, "validations": [], "global_step": 0}
    if resume:
        saved = _saved(run_dir, "last")
        counted = {
            "completed_epoch": learning.training.checkpoint.recorded_history_epochs(saved),
            "validations": saved["objective_history"],
            "global_step": saved["global_step"],
        }
    initial = learning.training.history.reconcile_history(run_dir, **binding, **counted)
    components = _components(41, units_per_update=4)
    record = learning.training.history.make_epoch_state_callback(run_dir, **binding, initial_history=initial)
    return _train(run_dir, components, epochs=epochs, objectives=objectives, resume=resume, epoch_state_callback=record, **options)


def _completed_history(run_dir: Path, *, epochs: int, points: list[int]) -> dict[str, Any]:
    """Return the history of ``_history_loop``, which must hold exactly ``epochs`` epoch records and the validations at ``points``."""
    history = json.loads(learning.training.history.history_path(run_dir).read_text(encoding="utf-8"))
    assert (len(history["epochs"]), [record["validation/point"] for record in history["validations"]]) == (epochs, points)
    return history


def test_a_resume_inside_an_epoch_keeps_one_history_record_per_validation_point_and_epoch(tmp_path: Path) -> None:
    """
    A new best at point 3 publishes ``last`` inside epoch 1 after its second validation; the run stops after point 5.

    Point 5 and epoch 1 are recorded ahead of that ``last``: the resume truncates them, trains them again and
    records every point, also those inside an epoch, and every epoch once.
    """
    with pytest.raises(_StopRunError):
        _history_loop(tmp_path, [3.0, 2.0, 2.5], event_callback=_stopping_at(3))
    saved = _saved(tmp_path, "last")
    points = [entry["point"] for entry in saved["objective_history"]]
    assert (points, saved["next_epoch"], learning.training.checkpoint.recorded_history_epochs(saved)) == ([1, 3], 1, 0)
    _completed_history(tmp_path, epochs=1, points=[1, 3, 5])

    result = _history_loop(tmp_path, [2.5, 2.4, 2.3, 2.2], resume=True)

    history = _completed_history(tmp_path, epochs=2, points=[entry["point"] for entry in result["objective_history"]])
    assert [(record["validation/point"], record["epoch"]) for record in history["validations"]] == [
        (1.0, 1.0),
        (3.0, 1.0),
        (5.0, 1.0),
        (6.0, 2.0),
        (8.0, 2.0),
        (10.0, 2.0),
    ]
    assert [(record["epoch"], "validation/point" in record) for record in history["epochs"]] == [(1.0, False), (2.0, False)]


@pytest.mark.parametrize("resume", [False, True], ids=("in-one-attempt", "after-a-resume-at-that-validation"))
def test_a_divergence_right_after_a_validation_inside_the_epoch_records_the_last_committed_training(tmp_path: Path, resume: bool) -> None:
    """
    The first of an epoch's three groups reaches point 1 and validates, the next one diverges.

    With ``resume`` the first attempt stops after that validation published ``last`` and the resumed one diverges in
    its first group. Either way the stretch after the validation commits no group, so the epoch record repeats the
    training values of the stretch that ended at the same step, which the validation record holds.
    """
    if resume:
        with pytest.raises(_StopRunError):
            _history_loop(tmp_path, [0.5], event_callback=_stopping_at(1))
    result = _history_loop(tmp_path, [0.5], resume=resume, train_loss=_DivergingLoss(diverge_at=0.1))

    assert result["status"] == "diverged"
    last = _saved(tmp_path, "last")
    epochs = learning.training.checkpoint.recorded_history_epochs(last)
    recorded = _completed_history(tmp_path, epochs=epochs, points=[entry["point"] for entry in last["objective_history"]])
    ((epoch_record,), (validation,)) = recorded["epochs"], recorded["validations"]
    assert validation["validation/point"] == 1.0
    assert epoch_record["global_step"] == validation["global_step"] == 1.0
    assert epoch_record["train/loss_total"] == validation["train/loss_total"]
    assert epoch_record["train/updates"] == validation["train/updates"] == 1.0


def test_an_epoch_end_that_trained_after_a_validation_inside_the_epoch_keeps_its_own_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A six-epoch budget validates point 1 after the second group; the third group ends epoch 1 with its own training values."""
    monkeypatch.setattr(learning.training.loop, "LAST_CHECKPOINT_INTERVAL_SECONDS", 0.0)
    with pytest.raises(_StopRunError):
        _history_loop(tmp_path, [0.5], epochs=6, event_callback=_stopping_at(3))

    persisted = json.loads(learning.training.history.history_path(tmp_path).read_text(encoding="utf-8"))
    ((epoch_record,), (validation,)) = persisted["epochs"], persisted["validations"]
    assert (validation["validation/point"], validation["global_step"], epoch_record["global_step"]) == (1.0, 2.0, 3.0)
    assert (validation["train/updates"], epoch_record["train/updates"]) == (2.0, 1.0)
    assert epoch_record["train/loss_total"] != validation["train/loss_total"]


@pytest.mark.parametrize("trial", [False, True], ids=("run", "trial"))
def test_the_history_is_written_for_points_lasts_and_the_end_never_for_an_ordinary_epoch_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trial: bool
) -> None:
    """
    Groups 3 and 6 end epochs without a point, group 4 reaches point 1 and group 7, the first of epoch 3, diverges.

    Epoch 2 stays in memory until that end, which records nothing of its own: the file then holds it before the terminal
    ``last`` that counts it, and for a trial, which writes no ``last``, as well.
    """
    order: list[Any] = []
    write, publish = common.serialization.atomic_write_json, learning.training.checkpoint.save_checkpoints

    def record_write(path: Path, payload: dict[str, Any]) -> None:
        order.append((len(payload["epochs"]), len(payload["validations"])))
        write(path, payload)

    def record_publication(*publications: Any) -> None:
        order.append([payload["checkpoint_role"] for payload, _path in publications])
        publish(*publications)

    monkeypatch.setattr(common.serialization, "atomic_write_json", record_write)
    monkeypatch.setattr(learning.training.checkpoint, "save_checkpoints", record_publication)
    config = _config(12) | ({"run": {"device": "cpu", "layout": {"trial": "0001__a"}}} if trial else {})
    options: dict[str, Any] = {"config": config, "train_loss": _DivergingLoss(diverge_at=24 / 144)}
    result = _history_loop(tmp_path, [0.5], epochs=12, event_callback=lambda step, _values: order.append(step), **options)

    assert result["status"] == "diverged"
    if trial:
        assert order == [3, (1, 1), ["best"], 4, 6, (2, 1)]
    else:
        assert order == [(1, 0), ["last"], 3, (1, 1), ["best", "last"], 4, 6, (2, 1), ["last"]]
        assert learning.training.checkpoint.recorded_history_epochs(_saved(tmp_path, "last")) == 2


def test_failed_last_write_of_a_new_best_epoch_keeps_the_previous_best_and_last_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the last of an epoch whose new best is already serialized fails, neither file changes and no staged temporary remains."""
    previous: dict[str, bytes] = {}
    real_torch_save = torch.save

    def fail_second_last(payload: Any, stream: Any) -> None:
        if payload["checkpoint_role"] == "last" and payload["completed_epoch"] == 2:
            stream.write(b"partial")
            message = "injected last-write failure"
            raise OSError(message)
        real_torch_save(payload, stream)

    def keep_pair(_epoch: int, _values: dict[str, float]) -> None:
        previous.update({path.name: path.read_bytes() for path in tmp_path.iterdir()})

    monkeypatch.setattr(torch, "save", fail_second_last)
    with pytest.raises(OSError, match="injected last-write failure"):
        _train(tmp_path, _components(37), epochs=3, objectives=[0.5, 0.4], event_callback=keep_pair)

    assert sorted(previous) == ["best_checkpoint.pt", "last_checkpoint.pt"]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == previous


def test_trial_publishes_each_new_best_and_never_a_last(tmp_path: Path) -> None:
    """A trial never resumes, so it keeps only its best checkpoint and its result names no last."""
    flags: list[float] = []
    config = _config(3)
    config["run"]["layout"] = {"trial": "0000__study"}
    observe: dict[str, Any] = {"event_callback": lambda _epoch, metrics: flags.append(metrics["checkpoint/last_published"])}
    result = _train(tmp_path, _components(37), epochs=3, objectives=[0.5, 0.4, 0.6], config=config, **observe)

    assert (result["status"], result["best_epoch"], result["last_checkpoint_path"], result["next_epoch"]) == ("completed", 2, None, None)
    assert _saved(tmp_path, "best")["best_epoch"] == 2
    assert flags == [0.0, 0.0, 0.0]
    assert [path.name for path in tmp_path.iterdir()] == ["best_checkpoint.pt"]


def test_resume_at_the_final_epoch_boundary_finalizes_without_training(tmp_path: Path) -> None:
    """
    Resume a run whose last checkpoint already completed every configured epoch.

    Such a run was interrupted after its terminal checkpoints but before finalization; resuming it returns the published
    state without another epoch or event and drops staged files a kill left behind.
    """
    run_dir = tmp_path / "run"
    first = _train(run_dir, _components(151), epochs=2)
    saved, resumed, events = _saved(run_dir, "last"), _components(999), []
    # A kill between write and rename leaves the staged file, one inside the write the atomic writer's random temporary.
    leftovers = [run_dir / ".best_checkpoint.pt.staged", run_dir / "..last_checkpoint.pt.staged.k3x9q2.tmp"]
    for leftover in leftovers:
        leftover.write_bytes(b"crash leftover")

    result = _train(run_dir, resumed, epochs=2, resume=True, event_callback=lambda epoch, _values: events.append(epoch))

    assert (result["status"], events) == ("completed", [])
    assert not any(leftover.exists() for leftover in leftovers)
    for key in ("completed_epoch", "global_step", "best_epoch", "best_metric", "objective_history"):
        assert result[key] == first[key]
    _assert_nested_equal(resumed["model"].state_dict(), saved["model_state_dict"])


def test_best_and_last_are_admitted_only_with_their_role_and_keys(tmp_path: Path) -> None:
    """A steady best keeps no continuation or optimizer state; another role, schema or key set is refused."""
    _train(tmp_path, _components(31), epochs=3)
    best, last = _saved(tmp_path, "best"), _saved(tmp_path, "last")

    def validate(payload: dict[str, Any], role: Any) -> dict[str, Any]:
        return learning.training.checkpoint.validate_checkpoint(payload, expected_identity=_identity(), expected_role=role, require_best=True)

    assert _CONTINUATION_KEYS.isdisjoint(validate(best, "best"))
    assert best["optimizer_state_dict"] is None
    assert validate(last, "last")["completed_epoch"] == 3
    assert _CONTINUATION_KEYS.issubset(last)
    refused = (
        (last, "role mismatch"),
        ({**best, "schema_kind": "other_payload"}, "unsupported checkpoint schema_kind"),
        ({key: value for key, value in best.items() if key != "loss_state_dict"}, r"Missing keys: \['loss_state_dict'\]"),
        ({**best, "next_epoch": 1}, r"Unknown keys: \['next_epoch'\]"),
    )
    for payload, match in refused:
        with pytest.raises(ValueError, match=match):
            validate(payload, "best")


def test_the_training_identity_binds_the_held_out_evaluation_gate() -> None:
    """Every checkpoint identity records that training and tuning never evaluate held-out roles, so analysis never mixes two protocols."""
    contract = learning.training.checkpoint._TRAINING_IDENTITY_CONTRACT
    assert contract["held_out_evaluation"] == "never_in_training_or_tuning; id_test_and_ood_only_through_the_explicit_artifacts_call"
    assert common.serialization.canonical_json_sha256(contract) == learning.training.checkpoint.TRAINING_IDENTITY_CONTRACT_DIGEST


@pytest.mark.parametrize(
    ("field", "saved", "current", "readable"),
    [
        pytest.param("effective_config_digest", "a" * 64, "b" * 64, False, id="another-run"),
        pytest.param("numpy", "1.0", "2.0", False, id="another-library"),
        pytest.param("sif_sha256", "a" * 64, "b" * 64, False, id="another-container"),
        pytest.param("sif_sha256", None, "a" * 64, True, id="native-run-in-container"),
        pytest.param("sif_sha256", "a" * 64, None, True, id="container-run-natively"),
    ],
)
def test_a_resume_under_another_identity_is_refused_before_the_runtime_changes(
    field: str, saved: str | None, current: str | None, readable: bool
) -> None:
    """
    Another numerical environment or container is the environment's error, any other identity difference the run's.

    Only reading, as inference and artifacts do, admits a native and a container checkpoint alike, never two different containers.
    """
    identities = []
    for value in (saved, current):
        identity = _identity()
        (identity if field in identity else identity["numerical_environment"])[field] = value
        identities.append(identity)
    payload, components = {**_capture(_components(7)), "identity": identities[0]}, _components(99)
    before = copy.deepcopy(components["model"].state_dict())

    with pytest.raises(ValueError, match="identity is incompatible" if field in payload["identity"] else f"differs in {field}") as refused:
        _restore(payload, components, expected_identity=identities[1])
    assert isinstance(refused.value, learning.training.checkpoint.ResumeEnvironmentError) == (field not in payload["identity"])
    _assert_nested_equal(before, components["model"].state_dict())

    reading: dict[str, Any] = {"expected_role": "last", "require_best": False}
    if readable:
        learning.training.checkpoint.validate_checkpoint(payload, expected_identity=identities[1], **reading)
    else:
        with pytest.raises(refused.type):
            learning.training.checkpoint.validate_checkpoint(payload, expected_identity=identities[1], **reading)


def test_non_finite_training_loss_precedes_backward() -> None:
    """An infinite loss ends the stretch as a divergence: the faulty update is neither applied nor skipped over."""
    components = _components(73)
    model, optimizer, loader = components["model"], components["optimizer"], components["train_loader"]
    before = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
    loader.batch_sampler.begin_epoch(0)
    budget, steady = _budget(4), learning.training.loop._SteadyUnits(None, _CPU)
    part = learning.training.loop.TrainingPart("normal", 0, budget.total, loader)
    result = learning.training.loop.train_update_groups(model, part, optimizer, _DivergingLoss(0.0, math.inf), _CPU, steady, budget=budget)

    assert "non-finite before backward" in str(result["divergence"])
    assert (result["optimizer_steps"], budget.units) == (0.0, 0)
    _assert_nested_equal(before, (model.state_dict(), optimizer.state_dict()))
    assert all(parameter.grad is None for parameter in model.parameters())


def test_a_cpu_run_neither_captures_nor_restores_the_cuda_rng_of_its_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CPU checkpoint on a GPU node holds no CUDA RNG, and one with CUDA RNG states restores on the CPU without them."""

    def unexpected_cuda_capture(*_args: Any, **_kwargs: Any) -> torch.Tensor:
        pytest.fail("CPU checkpoint queried CUDA RNG")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state", unexpected_cuda_capture)
    source, target = _components(82), _components(83)
    payload = _capture(source)
    assert payload["torch_cuda_rng_states"] == []

    _restore({**payload, "torch_cuda_rng_states": [torch.get_rng_state()]}, target, expected_identity=_identity())
    _assert_nested_equal(target["model"].state_dict(), source["model"].state_dict())


def test_non_finite_objective_is_never_eligible_and_training_continues(tmp_path: Path) -> None:
    """Without an eligible point training still runs its whole budget, publishes no best and ends as ``no_eligible_checkpoint``."""
    result = _train(tmp_path, _components(5), epochs=2, objectives=[math.nan] * 2)

    assert result["status"] == "no_eligible_checkpoint"
    assert result["training_outcome"]["eligible_points"] == 0
    assert result["budget"]["validated_point"] == learning.training.budget.VALIDATION_POINTS
    assert result["best_metric"] is None
    assert [entry["value"] for entry in result["objective_history"]] == [None, None]
    assert [path.name for path in tmp_path.iterdir()] == ["last_checkpoint.pt"]


@pytest.mark.parametrize("eligible", [True, False], ids=("best-eligible", "none-eligible"))
def test_divergence_ends_the_run_at_its_budget_fraction_with_the_best_eligible_checkpoint(tmp_path: Path, eligible: bool) -> None:
    """
    A NaN training loss in the third of four epochs ends the run as diverged at 50 % of its budget.

    Its result is the best eligible checkpoint of the two validated epochs; without an eligible
    point it has none and is reported unsuccessful by its missing best.
    """
    objectives = [0.5, 0.4] if eligible else [math.nan] * 2
    result = _train(tmp_path, _components(17, loss=_DivergingLoss(diverge_at=0.5)), epochs=4, objectives=objectives)

    outcome = result["training_outcome"]
    assert result["status"] == "diverged"
    assert outcome["budget_progress"] == pytest.approx(0.5)
    assert outcome["eligible_points"] == (2 if eligible else 0)
    assert "non-finite before backward" in outcome["divergence"]
    assert (result["global_step"], result["best_epoch"]) == (2, 2 if eligible else None)
    assert (tmp_path / "best_checkpoint.pt").exists() is eligible

    # A crash after the terminal last checkpoint and before the summary: the resume finalizes the
    # divergence its last checkpoint records, with a loss that would now train, and runs no update.
    resumed = _train(tmp_path, _components(17), epochs=4, resume=True)
    for key in ("status", "training_outcome", "global_step", "best_epoch"):
        assert resumed[key] == result[key]


@pytest.mark.parametrize(
    ("direction", "objectives", "best_epoch"), [("minimize", [1.0, 1.0], 1), ("maximize", [1.0, 2.0], 2)], ids=("minimize-tie", "maximize")
)
def test_objective_direction_and_strict_ties_control_the_best(direction: str, objectives: list[float], best_epoch: int, tmp_path: Path) -> None:
    """Selection follows the declared direction and keeps the earlier of two equal values; without a scheduler the rate stays."""
    rates: list[float] = []
    result = _train(
        tmp_path,
        _components(17),
        epochs=2,
        objectives=objectives,
        config=_config(2, direction=direction),
        checkpoint_identity=_identity(direction=direction),
        scheduler=None,
        event_callback=lambda _epoch, metrics: rates.append(metrics["optimization/learning_rate"]),
    )

    assert (result["best_epoch"], result["best_metric"]) == (best_epoch, objectives[best_epoch - 1])
    assert _saved(tmp_path, "best")["best_epoch"] == best_epoch
    assert rates == [0.05, 0.05]


def test_groups_that_cross_several_points_validate_once_on_the_validation_membership_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Train a one-epoch budget in four groups of three units, so every group crosses two or three of the 10 points.

    Each group ends with one validation and one physics monitor at the last point it crossed, after the safe ``last``
    publication; the crossed points before it are recorded as skipped. Both read the validation loader, and no event
    carries a held-out role.
    """
    monkeypatch.setattr(learning.training.loop, "LAST_CHECKPOINT_INTERVAL_SECONDS", 0)
    components, config = _components(28, units_per_update=3), _config(1)
    config["tracking"]["wandb"]["monitor"] = {"enabled": True, "max_cases": 2}
    observed: list[dict[str, float]] = []
    loaders: list[Any] = []
    real_eval = learning.training.loop.eval_one_epoch

    def record_eval(model: nn.Module, loader: Any, *args: Any, **kwargs: Any) -> dict[str, float]:
        loaders.append(loader)
        return real_eval(model, loader, *args, **kwargs)

    def record_physics(_model: nn.Module, loader: Any, *_args: Any, **_kwargs: Any) -> dict[str, float]:
        loaders.append(loader)
        return {"physics/id/flux_balance_mse": float(len(loaders))}

    def capture(step: int, values: dict[str, float]) -> None:
        assert _saved(tmp_path, "last")["global_step"] == step == values["global_step"]
        observed.append(values)

    monkeypatch.setattr(learning.training.loop, "eval_one_epoch", record_eval)
    monkeypatch.setattr(learning.training.loop, "evaluate_physics_monitor", record_physics)
    result = _train(tmp_path, components, epochs=1, config=config, event_callback=capture)

    assert [(values["validation/point"], values["epoch"]) for values in observed] == [(2.0, 1.0), (5.0, 1.0), (7.0, 1.0), (10.0, 1.0)]
    assert all("id/mse" in values and "train/loss_total" in values for values in observed)
    assert [values["physics/id/flux_balance_mse"] for values in observed] == [2.0, 4.0, 6.0, 8.0]
    assert all(loader is components["eval_loader"] for loader in loaders)
    assert not [key for values in observed for key in values if any(role in key for role in _HELD_OUT_ROLES)]
    assert [(entry["point"], entry["epoch"]) for entry in result["objective_history"]] == [(2, 1), (5, 1), (7, 1), (10, 1)]
    assert result["budget"]["skipped_points"] == [1, 3, 4, 6, 8, 9]


def _odd_length_run(
    run_dir: Path, positions: list[float], *, loss: _StatefulLoss | None = None, stop_after: int | None = None, **options: Any
) -> Any:
    """Train the twelve cases for a length of 27 in groups of five, recording the warm-up position per event."""
    components = _components(23, loss=loss, units_per_update=5, memory_batch=3)

    def record(_epoch: int, _values: dict[str, float]) -> None:
        positions.append(float(components["train_loss"].progress.item()))
        if len(positions) == stop_after:
            raise _StopRunError

    budget = learning.training.budget.TrainingBudget(unit="units", total=27)
    return _train(run_dir, components, epochs=3, budget=budget, event_callback=record, **options)


def test_a_steady_run_commits_exactly_its_length_and_its_warmup_follows_it_across_a_mid_epoch_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the length cuts a group, to the two cases left; a resume inside an epoch that began with a rest applies the same positions."""
    uninterrupted: list[float] = []
    result = _odd_length_run(tmp_path / "full", uninterrupted)
    assert (result["budget"]["units"], result["training_work"]["optimizer_steps"]) == (27, 6)
    assert uninterrupted == [cases / 27 for cases in (0, 5, 10, 15, 20, 25)]

    monkeypatch.setattr(learning.training.loop, "LAST_CHECKPOINT_INTERVAL_SECONDS", 0.0)
    resumed: list[float] = []
    with pytest.raises(_StopRunError):
        _odd_length_run(tmp_path / "resumed", resumed, stop_after=3)
    _odd_length_run(tmp_path / "resumed", resumed, resume=True)

    assert resumed == uninterrupted


def test_divergence_keeps_the_warmup_position_of_the_last_committed_group(tmp_path: Path) -> None:
    """Keep the warm-up position of the last committed group when the next group diverges."""
    positions: list[float] = []
    # The fourth group starts at 15 committed cases and diverges there; the third started at 10.
    result = _odd_length_run(tmp_path, positions, loss=_DivergingLoss(diverge_at=15 / 27))

    assert result["training_outcome"]["status"] == "diverged"
    assert float(_saved(tmp_path, "last")["loss_state_dict"]["progress"]) == positions[-1] == 10 / 27


def test_validation_bound_evidence_survives_checkpoint_resume_and_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Carry each point's per-case bound evidence from validation through the last checkpoint, a resume and the terminal result."""
    real_eval = learning.training.loop.eval_one_epoch
    evaluations = itertools.count(1)

    def eval_with_bounds(*args: Any, bound_cases: dict[str, dict[str, float]], **kwargs: Any) -> dict[str, float]:
        # The validation of each point reports one violating case of its own.
        bound_cases["T"] = {f"case-{next(evaluations)}": 1.5}
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(learning.training.loop, "eval_one_epoch", eval_with_bounds)
    monkeypatch.setattr(learning.training.loop, "LAST_CHECKPOINT_INTERVAL_SECONDS", 0.0)
    with pytest.raises(_StopRunError):
        _train(tmp_path, _components(151), epochs=4, event_callback=_stopping_at(2))
    result = _train(tmp_path, _components(999), epochs=4, resume=True)

    assert [entry["bound_violations"] for entry in result["objective_history"]] == [{"T": {f"case-{point}": 1.5}} for point in range(1, 5)]
