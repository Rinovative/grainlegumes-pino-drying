"""Protect the training loop: its two parts, their switch, exact budgets and exact resume at a committed update.

Responsibilities:
  - Check the budget and switch a config states and that both parts commit exactly their share
  - Check that the rollout part starts once from the best state of the normal part, also across a resume
  - Check that a failed checkpoint write, also one torch reports from inside its archive, keeps the last checkpoint intact
    and continues from it
  - Check terminal update counts, the history count of a divergence inside an epoch, and finalize-only terminal resume
  - Check that a stretch without a committed step adds no point to the tracked step history
  - Check that every attempt records its seconds and committed work

Design principles:
  - Committed compute and unconsumed samples determine restart boundaries
  - One-weight models and stub adapters make every state of the loop predictable

This module does NOT:
  - Choose scientific budget targets or train on Datasets
"""

from __future__ import annotations

import copy
import errno
import hashlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from support import configs, run_state
from support.synthetic_task import UnitItems
from torch.optim.adamw import AdamW
from torch.optim.sgd import SGD
from torch.utils.data import DataLoader, TensorDataset

from src import common, datasets
from src.experiments import experiments_run as run_service
from src.learning.training import learning_training_adapter as adapter_contract
from src.learning.training import learning_training_budget as training_budget
from src.learning.training import learning_training_checkpoint as checkpoint_service
from src.learning.training import learning_training_history as epoch_history
from src.learning.training import learning_training_loop as loop
from src.learning.training import learning_training_optim as learning_optim

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        self.value += 0.25
        return self.value


def _train_loader(values: TensorDataset, *, seed: int) -> DataLoader[Any]:
    """Return a loader of single-unit updates driven by its unit sampler."""
    sampler = datasets.runtime.units.UnitSampler(
        unit_kind="trajectory", cases=range(len(values)), keys=None, units_per_update=1, memory_batch=1, seed=seed
    )
    return DataLoader(UnitItems(values), batch_sampler=sampler)


class _Adapter:
    """Compute one squared-output unit loss and record the size of every update group and whether it is self-fed."""

    def __init__(self) -> None:
        self.groups: list[tuple[int, bool]] = []
        self.samples: list[int] = []

    def begin_group(self, group: datasets.runtime.units.UnitGroup, *, self_fed: bool) -> None:
        self.groups.append((group.size, self_fed))

    def unit_losses(
        self, model: torch.nn.Module, raw_batch: tuple[torch.Tensor], loss: torch.nn.Module, *, positions: tuple[int, ...]
    ) -> Iterator[adapter_contract.UnitLosses]:
        del loss
        batch = raw_batch[0]
        self.samples.append(int(batch[0, 0].item()))
        value = model(batch).square().flatten(1).mean(dim=1)
        yield adapter_contract.UnitLosses(components={"total": value}, supervised_transitions=len(positions), forward_transitions=len(positions))


class _FailingAdapter(_Adapter):
    """Fail in the second microbatch of a group, after the first one went through forward and backward."""

    def __init__(self, error: type[Exception] = RuntimeError) -> None:
        super().__init__()
        self.error = error

    def unit_losses(
        self, model: torch.nn.Module, raw_batch: tuple[torch.Tensor], loss: torch.nn.Module, *, positions: tuple[int, ...]
    ) -> Iterator[adapter_contract.UnitLosses]:
        if self.samples:
            message = "synthetic failure in the second microbatch"
            raise self.error(message)
        yield from super().unit_losses(model, raw_batch, loss, positions=positions)


class _LoopAdapter(_Adapter):
    """Hold no state, as an adapter without start-state noise, and exercise the real loop; the loop owns the budget."""

    # The model step in hours of every validation row, the hourly step of _loop_config.
    step_h = 1.0

    def prepare_batch(self, raw: tuple[torch.Tensor], *, device: torch.device) -> torch.Tensor:
        return raw[0].to(device)

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        assert state == {}

    def evaluation_step(self, model: torch.nn.Module, batch: torch.Tensor) -> adapter_contract.AdapterEvaluationViews:
        prediction = model(batch).reshape(-1, 1, 1, 1, 1)
        target = torch.zeros_like(prediction)
        return adapter_contract.AdapterEvaluationViews(
            physical_prediction=prediction,
            physical_target=target,
            sample_count=len(batch),
            case_complete=torch.ones(len(batch), dtype=torch.bool),
            bound_violations={},
            valid_mask=torch.ones(len(batch), 1, dtype=torch.bool),
            time_steps_h=(self.step_h,) * len(batch),
        )


class _WindowedLoopAdapter(_LoopAdapter):
    """Train each trajectory as two windows within its one update, as for RNO trajectories."""

    def unit_losses(
        self, model: torch.nn.Module, raw_batch: tuple[torch.Tensor], loss: torch.nn.Module, *, positions: tuple[int, ...]
    ) -> Iterator[adapter_contract.UnitLosses]:
        del loss
        for _window in range(2):
            value = 0.5 * model(raw_batch[0]).square().flatten(1).mean(dim=1)
            yield adapter_contract.UnitLosses(components={"total": value}, supervised_transitions=len(positions), forward_transitions=len(positions))


class _DivergingLoopAdapter(_LoopAdapter):
    """Diverge in the second update group, after the first one committed."""

    def unit_losses(
        self, model: torch.nn.Module, raw_batch: tuple[torch.Tensor], loss: torch.nn.Module, *, positions: tuple[int, ...]
    ) -> Iterator[adapter_contract.UnitLosses]:
        if self.samples:
            message = "synthetic non-finite loss"
            raise FloatingPointError(message)
        yield from super().unit_losses(model, raw_batch, loss, positions=positions)


class _ScaledMSELoss(torch.nn.MSELoss):
    """Accept the run's Train scaling binding without using it."""

    def set_scaling(self, scaling: object) -> None:
        del scaling


class _Metric:
    id = "mse"

    def reset(self) -> None:
        self.values: list[float] = []

    def update(self, pred: torch.Tensor, target: torch.Tensor, *, batch_index: int) -> None:
        del batch_index
        self.values.extend((pred - target).square().flatten().tolist())

    def compute(self) -> float:
        return sum(self.values) / len(self.values)

    def components(self) -> dict[str, float]:
        return {}


def _loop_identity() -> dict[str, Any]:
    def digest(name: str) -> str:
        return hashlib.sha256(name.encode()).hexdigest()

    objective = {"id": "mse", "kind": "mse", "space": "normalized", "fields": ["state"], "reduction": "element_mean", "direction": "minimize"}
    return {
        "identity_contract_sha256": checkpoint_service.TRAINING_IDENTITY_CONTRACT_DIGEST,
        "task": "transient_drying",
        "task_contract_digest": digest("task"),
        "effective_config_digest": digest("config"),
        "dataset_ids": {"train": "synthetic-train", "material_ood": "synthetic-material-ood", "parameter_ood": "synthetic-parameter-ood"},
        "dataset_fingerprints": {"train": digest("train"), "material_ood": digest("material-ood"), "parameter_ood": digest("parameter-ood")},
        "split_contract_digest": digest("split"),
        "split_membership_digests": {
            "train": digest("train-membership"),
            "validation": digest("validation-membership"),
            "id_test": digest("id-membership"),
            "material_ood": digest("material-ood-membership"),
            "parameter_ood": digest("parameter-ood-membership"),
        },
        "normalizer_sha256": digest("normalizer"),
        "numerical_environment": checkpoint_service.numerical_environment_identity(),
        "objective": objective,
    }


def test_the_budget_counts_the_whole_length_in_the_unit_of_the_task_and_ends_the_normal_part_at_its_share() -> None:
    """A steady run counts cases; a drying run supervised transitions with a switch, which a normal share of 1 takes away."""
    steady = training_budget.training_budget(configs.resolve(configs.direct_config()))
    raw = configs.transient_config(model_kind="rno")
    raw["training"].update(length=40, normal_share=0.7)
    drying = training_budget.training_budget(configs.resolve(raw))
    raw["training"]["normal_share"] = 1
    whole = training_budget.training_budget(configs.resolve(raw))

    assert (steady.unit, steady.total, steady.switch) == ("units", 6, None)
    assert (drying.unit, drying.total, drying.switch) == ("supervised_transitions", 40, 28)
    assert (whole.total, whole.switch) == (40, None)


class _DistanceMetric(_Metric):
    """Score the one weight of a model without bias by its distance from 0.9, which the first of its updates reaches."""

    def compute(self) -> float:
        return abs(self.values[0] ** 0.5 - 0.9)


def _switching_run(
    save_dir: Path, *, resume: bool = False, stop_step: int | None = None, decay: float | None = None
) -> tuple[dict[str, Any], torch.nn.Module, AdamW]:
    """Train three updates per part: the first reaches the best weight, the next two pass it; ``stop_step`` interrupts in that event's observer."""
    values = TensorDataset(torch.tensor([[1.0], [1.1], [1.2]]))
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.ones_(model.weight)
    optimizer = AdamW(model.parameters(), lr=0.1, weight_decay=0.0)
    settings = {"optimizer": {"lr": 0.1}, "scheduler": {"kind": "cosine"}, "training": {"weight_average": decay}}
    schedule = learning_optim.build_scheduler

    def observe(step: int, _metrics: dict[str, float]) -> None:
        if step == stop_step:
            raise KeyboardInterrupt

    result = (run_state.resume_training if resume else loop.train_loop)(
        config=_loop_config(),
        device=torch.device("cpu"),
        model=model,
        optimizer=optimizer,
        parts=(
            loop.TrainingPart("normal", 0, 3, _train_loader(values, seed=21), schedule(optimizer, settings)),
            loop.TrainingPart("rollout", 3, 6, _train_loader(values, seed=5), schedule(optimizer, settings, lr_scale=0.5)),
        ),
        eval_loader=DataLoader(TensorDataset(torch.ones(1, 1)), batch_size=1),
        train_loss=torch.nn.MSELoss(),
        eval_metrics={"mse": _DistanceMetric()},
        save_dir=save_dir,
        checkpoint_identity=_loop_identity(),
        adapter=_LoopAdapter(),
        event_callback=observe,
        budget=training_budget.TrainingBudget(unit="supervised_transitions", total=6, switch=3),
        weight_average=learning_optim.build_weight_average(model, settings),
    )
    return result, model, optimizer


@pytest.mark.parametrize("decay", [None, 0.5])
def test_the_rollout_part_starts_from_the_best_and_not_the_last_state_of_the_normal_part(tmp_path: Path, decay: float | None) -> None:
    """The last checkpoint at the switch holds the best weights and Adam state, the rollout's start rate and the whole committed work."""
    with pytest.raises(KeyboardInterrupt):
        _switching_run(tmp_path, stop_step=4, decay=decay)
    best, last = (torch.load(tmp_path / f"{role}_checkpoint.pt", map_location="cpu", weights_only=False) for role in ("best", "last"))

    assert (best["global_step"], last["global_step"]) == (1, 3)
    assert (last["training_part"], last["budget_state_dict"]["supervised_transitions"]) == ("rollout", 3)
    assert torch.equal(last["model_state_dict"]["weight"], best["model_state_dict"]["weight"])
    (adam,), (best_adam,) = (payload["optimizer_state_dict"]["state"].values() for payload in (last, best))
    assert int(adam["step"]) == 1
    assert torch.equal(adam["exp_avg"], best_adam["exp_avg"])
    assert last["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(0.05)
    if decay is not None:
        assert int(last["weight_average_state_dict"]["n_averaged"]) == 0


@pytest.mark.parametrize(
    ("interval", "stop_step", "part"),
    [(0.0, 3, "normal"), (300.0, 4, "rollout"), (0.0, 5, "rollout")],
    ids=["before-the-switch", "at-the-switch", "inside-the-rollout"],
)
def test_a_resume_across_the_switch_ends_like_the_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interval: float, stop_step: int, part: str
) -> None:
    """The switch happens once: repeated after a stop before its last checkpoint, never again after it."""
    monkeypatch.setattr(loop, "LAST_CHECKPOINT_INTERVAL_SECONDS", interval)
    whole_dir, stopped_dir = tmp_path / "whole", tmp_path / "stopped"
    whole_dir.mkdir()
    stopped_dir.mkdir()
    expected, model, optimizer = _switching_run(whole_dir)
    with pytest.raises(KeyboardInterrupt):
        _switching_run(stopped_dir, stop_step=stop_step)
    saved = torch.load(stopped_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    resumed, resumed_model, resumed_optimizer = _switching_run(stopped_dir, resume=True)

    assert saved["training_part"] == part
    assert torch.equal(resumed_model.weight, model.weight)
    (adam,), (resumed_adam,) = (instance.state_dict()["state"].values() for instance in (optimizer, resumed_optimizer))
    assert all(torch.equal(resumed_adam[name], value) for name, value in adam.items())
    assert resumed["training_work"] == expected["training_work"]
    assert (resumed["objective_history"], resumed["next_epoch"]) == (expected["objective_history"], expected["next_epoch"])


def test_both_parts_commit_exactly_their_share_of_a_length_no_update_divides(tmp_path: Path) -> None:
    """
    Orders of ten items in updates of four: only the updates at the switch, a validation point of its own, and at the end are cut.

    The two items an epoch leaves over open the next one, and none of them reaches the rollout part. The history gets one record per epoch.
    """
    values = TensorDataset(torch.ones(10, 1))
    model = torch.nn.Linear(1, 1)
    adapter = _LoopAdapter()
    events: list[tuple[str, int]] = []

    def loader() -> DataLoader[Any]:
        sampler = datasets.runtime.units.UnitSampler(unit_kind="transition", cases=range(10), keys=None, units_per_update=4, memory_batch=4, seed=3)
        return DataLoader(UnitItems(values), batch_sampler=sampler)

    result = loop.train_loop(
        config=_loop_config(),
        device=torch.device("cpu"),
        model=model,
        optimizer=SGD(model.parameters(), lr=0.001),
        parts=(loop.TrainingPart("normal", 0, 13, loader()), loop.TrainingPart("rollout", 13, 40, loader())),
        eval_loader=DataLoader(values, batch_size=10),
        train_loss=torch.nn.MSELoss(),
        eval_metrics={"mse": _Metric()},
        save_dir=tmp_path,
        checkpoint_identity=_loop_identity(),
        adapter=adapter,
        epoch_state_callback=_record_history(events),
        budget=training_budget.TrainingBudget(unit="supervised_transitions", total=40, switch=13),
    )

    assert adapter.groups == [*[(4, False)] * 3, (1, False), *[(4, True)] * 6, (3, True)]
    # Epochs of 8 and 5 transitions before the switch, then of 8, 12 and 7.
    assert [epoch for kind, epoch in events if kind == "history"] == [1, 2, 3, 4, 5]
    assert result["budget"]["supervised_transitions"] == 40
    # Points at 4, 8, 12, 13, 16, ..., 40: the end of the normal part is the fourth of 11.
    points = [entry["point"] for entry in result["objective_history"]]
    assert (4 in points, points[-1]) == (True, 11)


def test_short_last_group_commits_once_and_excludes_loader_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two units left under k = 3 form one short group of two microbatches: two transitions committed, its seconds without both loads."""
    monkeypatch.setattr(loop.time, "perf_counter", _Clock())
    dataset = TensorDataset(torch.arange(2, dtype=torch.float32).reshape(-1, 1))
    sampler = datasets.runtime.units.UnitSampler(unit_kind="transition", cases=(0, 1), keys=None, units_per_update=3, memory_batch=1, seed=15)
    loader = DataLoader(UnitItems(dataset), batch_sampler=sampler)
    sampler.begin_epoch(0)
    model = torch.nn.Linear(1, 1)
    optimizer = SGD(model.parameters(), lr=0.001)
    adapter = _LoopAdapter()
    transition_budget = training_budget.TrainingBudget(unit="supervised_transitions", total=100)
    part = loop.TrainingPart("normal", 0, 2, loader)
    result = loop.train_update_groups(
        model, part, optimizer, torch.nn.MSELoss(), torch.device("cpu"), adapter, budget=transition_budget, adapter=adapter
    )
    assert result["optimizer_steps"] == 1
    assert sampler.committed == 1
    assert (transition_budget.units, transition_budget.supervised_transitions) == (2, 2)
    # Clock reads of 0.25 each: the group starts at read 2 (0.5) and ends after its step at read 7 (1.75), less two loads of 0.25.
    assert transition_budget.train_seconds == pytest.approx(1.75 - 0.5 - 0.5)


@pytest.mark.parametrize("error", [RuntimeError, FloatingPointError])
def test_a_group_an_exception_or_a_divergence_ends_is_never_committed(error: type[Exception]) -> None:
    """A group that fails in its second microbatch leaves the budget, its optimisation seconds included, and the sampler unchanged."""
    dataset = TensorDataset(torch.arange(3, dtype=torch.float32).reshape(-1, 1))
    sampler = datasets.runtime.units.UnitSampler(unit_kind="transition", cases=(0, 1, 2), keys=None, units_per_update=3, memory_batch=1, seed=15)
    loader = DataLoader(UnitItems(dataset), batch_sampler=sampler)
    sampler.begin_epoch(0)
    model = torch.nn.Linear(1, 1)
    budget = training_budget.TrainingBudget(unit="supervised_transitions", total=100)

    def train() -> dict[str, Any]:
        return loop.train_update_groups(
            model,
            loop.TrainingPart("normal", 0, 100, loader),
            SGD(model.parameters(), lr=0.001),
            torch.nn.MSELoss(),
            torch.device("cpu"),
            _FailingAdapter(error),
            budget=budget,
        )

    if error is FloatingPointError:
        # A divergence ends the stretch without raising; its group is attempted, never committed.
        result = train()
        assert result["divergence"] == "synthetic failure in the second microbatch"
        assert result["optimizer_steps"] == 0
    else:
        with pytest.raises(RuntimeError, match="second microbatch"):
            train()

    assert (budget.train_seconds, budget.units, budget.supervised_transitions, sampler.committed) == (0.0, 0, 0, 0)


def _record_history(events: list[tuple[str, int]]) -> loop.EpochStateCallback:
    """Record the loop's history records in their order: a validation record by its point, then an epoch record by its epoch."""

    def record(epoch: int, training: dict[str, float] | None, validation: dict[str, float] | None, _durable: bool) -> None:
        if validation is not None:
            events.append(("validation", int(validation["validation/point"])))
        if training is not None:
            events.append(("history", epoch))

    return record


def _loop_config(*, time_steps_h: tuple[float, ...] = (1.0,)) -> dict[str, Any]:
    """Return the resolved-config slice the training loop reads."""
    return {
        "task": "transient_drying",
        "data": {"time_steps_h": list(time_steps_h)},
        "evaluation": {"objective": _loop_identity()["objective"]},
        "tracking": {"wandb": {"monitor": {"enabled": False, "max_cases": 1}}},
    }


def test_train_loop_interrupted_inside_an_epoch_resumes_same_epoch_then_selects_its_terminal_point(tmp_path: Path) -> None:
    """
    Interrupt a run inside its first epoch, then resume the same epoch on the same identity to its budget end.

    The budget of two supervised transitions puts point 5 after the first group, which validates and publishes
    best and last before its observers, where the interruption strikes; the resumed second
    group reaches point 10.
    """
    values = TensorDataset(torch.tensor([[1.0], [2.0], [3.0]]))
    config = _loop_config()
    identity = _loop_identity()
    events: list[tuple[str, int]] = []

    def observe(step: int, *, interrupt: bool) -> None:
        events.append(("observers", step))
        if interrupt:
            raise KeyboardInterrupt

    def run(*, resume: bool) -> dict[str, Any]:
        model = torch.nn.Linear(1, 1)
        with torch.no_grad():  # a fixed start: each group moves the output towards the zero target, so the terminal point is the best
            model.weight.fill_(1.0)
            model.bias.zero_()
        optimizer = SGD(model.parameters(), lr=0.001)
        train_loader = _train_loader(values, seed=21)
        eval_loader = DataLoader(values, batch_size=1, shuffle=False, num_workers=0)
        return (run_state.resume_training if resume else loop.train_loop)(
            config=config,
            device=torch.device("cpu"),
            model=model,
            optimizer=optimizer,
            parts=(loop.TrainingPart("normal", 0, 2, train_loader),),
            eval_loader=eval_loader,
            train_loss=torch.nn.MSELoss(),
            eval_metrics={"mse": _Metric()},
            save_dir=tmp_path,
            checkpoint_identity=identity,
            adapter=_LoopAdapter(),
            epoch_state_callback=_record_history(events),
            event_callback=lambda step, _metrics: observe(step, interrupt=not resume),
            budget=training_budget.TrainingBudget(unit="supervised_transitions", total=2),
        )

    with pytest.raises(KeyboardInterrupt):
        run(resume=False)
    # Point 5 inside epoch 1 is recorded before its last and observers.
    assert events == [("validation", 5), ("observers", 1)]
    saved = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert (saved["train_sampler_state_dict"]["epoch"], saved["train_sampler_state_dict"]["committed"], saved["next_epoch"]) == (0, 1, 1)
    # The interrupted partial epoch has no history record yet, so recovery replays it.
    assert checkpoint_service.recorded_history_epochs(saved) == 0
    second = run(resume=True)
    assert second["status"] == "completed"
    assert second["best_epoch"] == 1
    assert [(entry["point"], entry["epoch"]) for entry in second["objective_history"]] == [(5, 1), (10, 1)]
    # The budget end inside epoch 1 writes its validation and epoch records before the event observers.
    assert events == [("validation", 5), ("observers", 1), ("validation", 10), ("history", 1), ("observers", 2)]
    assert [entry["point"] for entry in saved["objective_history"]] == [5]
    terminal = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert terminal["train_sampler_state_dict"]["committed"] == 2
    assert terminal["train_sampler_state_dict"]["size"] == 3
    assert checkpoint_service.recorded_history_epochs(terminal) == 1
    # The budget-ended partial-epoch best keeps the epoch and step it was evaluated; without a rollout part to start it holds no optimizer state.
    best = checkpoint_service.load_checkpoint(
        tmp_path / "best_checkpoint.pt", expected_identity=identity, expected_role="best", require_best=True, adapter_expected=True
    )
    assert best["optimizer_state_dict"] is None
    assert {"next_epoch", "train_sampler_state_dict"}.isdisjoint(best)
    assert (best["completed_epoch"], best["best_epoch"], best["global_step"]) == (1, 1, terminal["global_step"])


class _FullDiskStream:
    """Stand in for a checkpoint file whose third write, inside the archive torch writes, meets a full disk."""

    def __init__(self, stream: Any) -> None:
        self._stream, self._writes = stream, 0

    def write(self, data: Any) -> int:
        self._writes += 1
        if self._writes == 3:
            raise OSError(errno.ENOSPC, "No space left on device")
        return self._stream.write(data)

    def flush(self) -> None:
        self._stream.flush()


def test_a_failed_checkpoint_write_continues_from_the_intact_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A failed checkpoint write keeps the earlier last checkpoint, from which the run continues.

    The budget end at point 10 writes its history records, then publishes its new best and last. A disk that fills inside
    the archive torch writes, which torch reports as a ``RuntimeError`` whose context is that ``OSError``, keeps the pair of
    point 5; the resume admits the history records ahead of that last, truncates them and trains the event again to the
    budget end.
    """
    values = TensorDataset(torch.tensor([[1.0], [2.0], [3.0]]))
    config = _loop_config()
    identity = _loop_identity()
    binding = {"task": "transient_drying", "run_name": "run", "checkpoint_identity": identity}
    last_path = tmp_path / "last_checkpoint.pt"
    save, torch_save = checkpoint_service.save_checkpoints, torch.save
    published: list[bytes] = []
    shots = ["archive"]  # one fault, in the second publication

    def recorded_publication(*publication: Any) -> None:
        save(*publication)
        published.append(last_path.read_bytes())

    def full_disk_in_the_archive(payload: Any, stream: Any, *args: Any, **kwargs: Any) -> None:
        if len(published) == 1 and shots:
            shots.pop()
            stream = _FullDiskStream(stream)
        torch_save(payload, stream, *args, **kwargs)

    def run(initial_history: dict[str, Any] | None = None) -> dict[str, Any]:
        model = torch.nn.Linear(1, 1)
        with torch.no_grad():  # a fixed start: each group moves the output towards the zero target, so the terminal point is the best
            model.weight.fill_(1.0)
            model.bias.zero_()
        return (loop.train_loop if initial_history is None else run_state.resume_training)(
            config=config,
            device=torch.device("cpu"),
            model=model,
            optimizer=SGD(model.parameters(), lr=0.001),
            parts=(loop.TrainingPart("normal", 0, 2, _train_loader(values, seed=21)),),
            eval_loader=DataLoader(values, batch_size=1, shuffle=False, num_workers=0),
            train_loss=torch.nn.MSELoss(),
            eval_metrics={"mse": _Metric()},
            save_dir=tmp_path,
            checkpoint_identity=identity,
            adapter=_LoopAdapter(),
            epoch_state_callback=epoch_history.make_epoch_state_callback(tmp_path, **binding, initial_history=initial_history),
            budget=training_budget.TrainingBudget(unit="supervised_transitions", total=2),
        )

    monkeypatch.setattr(checkpoint_service, "save_checkpoints", recorded_publication)
    monkeypatch.setattr(torch, "save", full_disk_in_the_archive)
    with pytest.raises(OSError, match="No space left on device"):
        run()
    assert (shots, last_path.read_bytes()) == ([], published[0])
    last = torch.load(last_path, map_location="cpu", weights_only=False)
    counted = {
        "completed_epoch": checkpoint_service.recorded_history_epochs(last),
        "validations": last["objective_history"],
        "global_step": last["global_step"],
    }
    ahead = epoch_history.validate_resume_history(tmp_path, **binding, **counted)
    assert ([record["validation/point"] for record in ahead["validations"]], len(ahead["epochs"])) == ([5, 10], 1)
    reconciled = epoch_history.reconcile_history(tmp_path, **binding, **counted)
    assert ([record["validation/point"] for record in reconciled["validations"]], reconciled["epochs"]) == ([5], [])
    resumed = run(initial_history=reconciled)
    assert (resumed["status"], [entry["point"] for entry in resumed["objective_history"]]) == ("completed", [5, 10])


def test_a_transition_budget_validates_at_its_points_inside_epochs_and_records_the_skipped_ones(tmp_path: Path) -> None:
    """
    A budget of 4 supervised transitions: every one-transition group crosses two or three of the 10 points.

    Each group validates once, right after it, also inside an epoch of three groups; the
    other crossed points are recorded as skipped, and the fourth group ends the budget at point 10.
    """
    result, _model = _windowed_terminal_loop(tmp_path, resume=False, events=[], adapter=_LoopAdapter(), budget_transitions=4)

    assert result["status"] == "completed"
    assert [(entry["point"], entry["epoch"]) for entry in result["objective_history"]] == [(2, 1), (5, 1), (7, 1), (10, 2)]
    assert (result["budget"]["units"], result["budget"]["supervised_transitions"]) == (4, 4)
    assert result["budget"]["skipped_points"] == [1, 3, 4, 6, 8, 9]
    assert result["global_step"] == 4


def _windowed_terminal_loop(
    tmp_path: Path,
    *,
    resume: bool,
    events: list[tuple[str, int]],
    adapter: _LoopAdapter | None = None,
    budget_transitions: int = 2,
    time_steps_h: tuple[float, ...] = (1.0,),
) -> tuple[dict[str, Any], torch.nn.Module]:
    """Run the real loop without a rollout part; by default its budget ends with the first update group of two one-transition windows."""
    values = TensorDataset(torch.tensor([[1.0], [2.0], [3.0]]))
    model = torch.nn.Linear(1, 1)
    result = (run_state.resume_training if resume else loop.train_loop)(
        config=_loop_config(time_steps_h=time_steps_h),
        device=torch.device("cpu"),
        model=model,
        optimizer=SGD(model.parameters(), lr=0.001),
        parts=(loop.TrainingPart("normal", 0, budget_transitions, _train_loader(values, seed=21)),),
        eval_loader=DataLoader(values, batch_size=1, shuffle=False, num_workers=0),
        train_loss=torch.nn.MSELoss(),
        eval_metrics={"mse": _Metric()},
        save_dir=tmp_path,
        checkpoint_identity=_loop_identity(),
        adapter=_WindowedLoopAdapter() if adapter is None else adapter,
        epoch_state_callback=_record_history(events),
        event_callback=lambda step, _metrics: events.append(("observers", step)),
        budget=training_budget.TrainingBudget(unit="supervised_transitions", total=budget_transitions),
    )
    return result, model


@pytest.mark.parametrize(
    ("configured", "reported", "message"),
    [((0.5, 1.0), 1.0, r"no item at the configured model step\(s\) \[0\.5\]"), ((1.0,), 0.5, r"model step 0\.5 h, which is not one of")],
    ids=("configured-step-without-item", "unconfigured-step"),
)
def test_a_validation_is_refused_unless_it_holds_exactly_the_configured_model_steps(
    tmp_path: Path, configured: tuple[float, ...], reported: float, message: str
) -> None:
    """The selection objective is the mean over exactly data.time_steps_h: a validation that misses one of them or holds another refuses."""
    adapter = _WindowedLoopAdapter()
    adapter.step_h = reported

    with pytest.raises(ValueError, match=message):
        _windowed_terminal_loop(tmp_path, resume=False, events=[], adapter=adapter, time_steps_h=configured)
    assert not (tmp_path / "best_checkpoint.pt").exists()


def test_resuming_a_terminal_budget_checkpoint_finalizes_without_optimizer_work(tmp_path: Path) -> None:
    """
    Resume from terminal checkpoints, as after an interruption before run finalization.

    The first update group completes the budget; its trajectory trains as two windows, which never commit loader
    progress on their own: the terminal checkpoint records the one committed group. The terminal epoch's
    history record precedes the checkpoint, so recovery keeps it. Any further optimizer group would cross the
    completed budget, so the resume must restore and validate the published checkpoints without training, without
    new epoch events and without changing the restored parameters.
    """
    events: list[tuple[str, int]] = []
    first, _model = _windowed_terminal_loop(tmp_path, resume=False, events=events)
    assert (first["status"], first["best_epoch"]) == ("completed", 1)
    saved = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert (saved["train_sampler_state_dict"]["committed"], saved["next_epoch"]) == (1, 2)
    assert checkpoint_service.recorded_history_epochs(saved) == events.count(("history", 1)) == 1

    resumed, model = _windowed_terminal_loop(tmp_path, resume=True, events=events)

    assert resumed["status"] == "completed"
    assert (resumed["best_epoch"], resumed["best_metric"]) == (first["best_epoch"], first["best_metric"])
    assert resumed["objective_history"] == first["objective_history"]
    assert resumed["terminal_epoch"] == saved["completed_epoch"]
    assert events == [("validation", 10), ("history", 1), ("observers", 1)]
    for name, value in model.state_dict().items():
        assert torch.equal(value, saved["model_state_dict"][name])


def test_terminal_budget_at_an_epoch_end_still_resumes_to_finalization(tmp_path: Path) -> None:
    """
    Complete the budget with the last optimizer group of an epoch.

    Its terminal checkpoint describes a complete epoch; the resume of an interrupted run
    finalizes it without a further group.
    """
    events: list[tuple[str, int]] = []
    _windowed_terminal_loop(tmp_path, resume=False, events=events, adapter=_LoopAdapter(), budget_transitions=3)
    saved = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)

    assert saved["train_sampler_state_dict"]["committed"] == saved["train_sampler_state_dict"]["size"] == 3

    resumed, model = _windowed_terminal_loop(tmp_path, resume=True, events=events, adapter=_LoopAdapter(), budget_transitions=3)

    assert resumed["status"] == "completed"
    # One event per validation point (3, 6, 10), each recorded before its observers; the epoch record comes with point 10.
    assert events == [("validation", 3), ("observers", 1), ("validation", 6), ("observers", 2), ("validation", 10), ("history", 1), ("observers", 3)]
    for name, value in model.state_dict().items():
        assert torch.equal(value, saved["model_state_dict"][name])


def test_a_divergence_inside_an_epoch_keeps_its_history_record_for_resume_reconciliation(tmp_path: Path) -> None:
    """
    A divergence in the second group writes the partial epoch's history record before its terminal last, so recovery counts it.

    The diverged group commits no step, so the observers, and with them the step history they track, stay at step 1.
    """
    events: list[tuple[str, int]] = []
    result, _model = _windowed_terminal_loop(tmp_path, resume=False, events=events, adapter=_DivergingLoopAdapter(), budget_transitions=3)

    assert result["status"] == "diverged"
    assert [step for kind, step in events if kind == "observers"] == [1]
    terminal = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert terminal["divergence"] == "synthetic non-finite loss"
    assert (terminal["train_sampler_state_dict"]["committed"], terminal["train_sampler_state_dict"]["size"]) == (1, 3)
    assert checkpoint_service.recorded_history_epochs(terminal) == events.count(("history", 1)) == 1


@pytest.mark.parametrize(
    ("terminal_status", "unpublished_prior_attempt"),
    [("completed", False), ("completed", True), ("unsuccessful", False), ("failed", False), ("interrupted", False)],
)
def test_attempts_record_their_seconds_and_committed_work_across_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_status: str,
    unpublished_prior_attempt: bool,
) -> None:
    """
    Record an interrupted first attempt and a resume that completes, ends unsuccessful, fails or is interrupted, each in its runtime session.

    The totals sum the attempts; after an attempt killed before its end entry they read unknown, never
    zero. A failed or interrupted resume computed groups after its newest durable state, which a later
    resume trains again, and part of the group its exception interrupted: both count in its train_seconds,
    never in the committed work. Each attempt
    starts on a fresh unit sampler, as a run start does, and records its own memory batch.
    """
    config = configs.resolve(configs.direct_config(), output_root=tmp_path)
    run_dir = run_service.prepare_fresh_run(config, run_dir=tmp_path / "run")
    scaling = SimpleNamespace(physical_state=SimpleNamespace(scale=torch.ones(1)), spatial_shape=(16, 16), to=lambda _device: None)
    sampler = datasets.runtime.units.UnitSampler(unit_kind="case", cases=(0,), keys=None, units_per_update=1, memory_batch=1, seed=0)
    loaders = {
        "train": DataLoader(TensorDataset(torch.zeros(1)), batch_sampler=sampler),
        "eval": [0],
        "id_test": [0],
        "material_ood": None,
        "parameter_ood": None,
        "scaling": scaling,
        "scaling_artifact": {},
        "split_indices": {},
    }
    checkpoint_identity = {"effective_config_digest": "a" * 64}
    resume_loads: list[tuple[str, bool]] = []

    def load_last(*_args: Any, expected_role: str, resume: bool = False, **_kwargs: Any) -> dict[str, Any]:
        resume_loads.append((expected_role, resume))
        # The touched best agrees with the last, so the resume admission admits the pair.
        return {"objective_history": [], "global_step": 0, "best_metric": 0.1, "best_epoch": 1, "best_weights": "current", "training_part": "normal"}

    stubs = (
        (run_service, "_grid_spacing", lambda *_args: (0.003, 0.003)),
        (run_service.config_loader, "create_dataloaders_from_config", lambda *_args, **_kwargs: loaders),
        (run_service.learning.models.factory, "build_model", lambda *_args, **_kwargs: torch.nn.Linear(1, 1)),
        (run_service.learning.losses.factory, "build_training_loss", lambda *_args, **_kwargs: _ScaledMSELoss()),
        (run_service.learning.metrics.metrics, "build_evaluation_metrics", lambda *_args, **_kwargs: {}),
        (run_service.learning.training.optim, "build_scheduler", lambda *_args, **_kwargs: None),
        (run_service.learning.training.checkpoint, "build_checkpoint_identity", lambda *_args, **_kwargs: checkpoint_identity),
        # The touched checkpoints and saved data are placeholders and the stubbed loop writes no epoch record, so a resume
        # admits the saved data as it was loaded and restores no state and no record.
        (run_service, "_read_saved_data_artifacts", lambda *_args: (SimpleNamespace(as_payload=dict), loaders["scaling_artifact"])),
        (run_service, "_validate_saved_data_contract", lambda *_args: None),
        (run_service.learning.training.checkpoint, "load_checkpoint", load_last),
        (run_service.learning.training.checkpoint, "restore_checkpoint", lambda *_args, **_kwargs: None),
        (run_service.learning.training.checkpoint, "recorded_history_epochs", lambda _payload: 0),
        (run_service.tracking, "build_monitor_membership", lambda *_args: None),
    )
    for target, name, stub in stubs:
        monkeypatch.setattr(target, name, stub)
    objective = run_service.config_loader.get_resolved_objective(config)
    result = {
        "status": "interrupted",
        "completed_epoch": 1,
        "global_step": 1,
        "training_work": {"optimizer_steps": 1, "gradient_predictions": 2},
        "best_epoch": 1,
        "best_metric": 0.1,
        "objective": objective,
        "terminal_epoch": 1,
        "terminal_metrics": {},
        "best_checkpoint_path": str(run_dir / "best_checkpoint.pt"),
        "last_checkpoint_path": str(run_dir / "last_checkpoint.pt"),
        "training_units": run_service.learning.training.loop.unit_evidence(sampler),
        "budget": {
            "unit": "units",
            "total": 3,
            "switch": None,
            "units": 1,
            "supervised_transitions": 1,
            "train_seconds": 0.25,
            "validated_point": 3,
            "skipped_points": [1, 2],
        },
    }
    for filename in ("best_checkpoint.pt", "last_checkpoint.pt", "split_indices.pt"):
        (run_dir / filename).touch()
    clock = [100.0]
    monkeypatch.setattr(run_service.time, "monotonic", lambda: clock[0])

    def work(steps: int, seconds: float) -> dict[str, Any]:
        return {**dict.fromkeys(checkpoint_service.TRAINING_WORK_KEYS, steps), "train_seconds": seconds}

    # Per attempt: the committed work it restores, the optimisation seconds it computes, and its newest durable work.
    plan = [
        (work(0, 0.0), 0.25, work(1, 0.25)),
        (work(1, 0.25), 1.5, work(3, 1.75) if terminal_status in {"completed", "unsuccessful"} else work(2, 1.25)),
    ]

    def measured_loop(**kwargs: Any) -> dict[str, Any]:
        running = run_service.read_run_summary(run_dir)
        assert (running["elapsed_seconds"], running["attempted_train_seconds"], running["duration_coverage"]) == (None, None, "unknown_attempts")
        assert set(running["runtime_sessions"][-1]["attempt"].values()) == {None}
        at_start, computed, durable = plan.pop(0)
        kwargs["budget"].train_seconds = at_start["train_seconds"] + computed
        kwargs["attempt_work"].at_start, kwargs["attempt_work"].durable = at_start, durable
        clock[0] += 4.0 if len(plan) == 1 else 6.0
        if result["status"] == "failed":
            message = "bounded training failure"
            raise RuntimeError(message)
        if result["status"] == "interrupted":
            message = "bounded training interrupt"
            raise KeyboardInterrupt(message)
        kwargs["epoch_state_callback"](1, None, {"validation/point": 3, "checkpoint/new_best": 1.0, f"id/{objective['id']}": 0.1}, True)
        return dict(result)

    monkeypatch.setattr(run_service.learning.training.loop, "train_loop", measured_loop)
    resolution = run_service.learning.device.resolve_device("cpu")
    with pytest.raises(KeyboardInterrupt):
        run_service.execute_prepared_run(config, run_dir=run_dir, device_resolution=resolution)
    first = run_service.read_run_summary(run_dir)
    assert first["status"] == "interrupted"
    assert first["runtime_sessions"][0]["attempt"] | {"ended_at": None} == {
        "ended_at": None,
        "elapsed_seconds": 4.0,
        "train_seconds": 0.25,
        "work_at_start": work(0, 0.0),
        "work_at_end": work(1, 0.25),
    }
    assert first["runtime_sessions"][0]["precision"]["parameter_dtypes"] == ["float32"]
    assert (first["elapsed_seconds"], first["attempted_train_seconds"], first["duration_coverage"]) == (4.0, 0.25, "complete")
    if unpublished_prior_attempt:
        # A hard kill leaves the start entry of the "running" transition: no end entry for that attempt.
        first["runtime_sessions"][0]["attempt"] = dict.fromkeys(first["runtime_sessions"][0]["attempt"])
        first.update(elapsed_seconds=None, attempted_train_seconds=None, duration_coverage="unknown_attempts")
        common.serialization.atomic_write_json(common.paths.resolve_run_summary_path(run_dir), first)

    result.update(status=terminal_status, global_step=3, training_work={"optimizer_steps": 3, "gradient_predictions": 3})
    result["training_outcome"] = {"status": terminal_status, "budget_progress": 1.0, "eligible_points": 2, "divergence": None}
    if terminal_status == "unsuccessful":
        # The budget ended without an eligible point: the training run ends, like a completed one, with its end entry.
        result.update(status="no_eligible_checkpoint", best_epoch=None, best_metric=None)
        result["training_outcome"] = {"status": "no_eligible_checkpoint", "budget_progress": 1.0, "eligible_points": 0, "divergence": None}
    result["budget"] = {
        **result["budget"],
        "units": 3,
        "supervised_transitions": 3,
        "train_seconds": 1.75,
        "validated_point": 10,
        "skipped_points": list(range(1, 10)),
    }
    error_type = RuntimeError if terminal_status == "failed" else KeyboardInterrupt
    resumed_config = copy.deepcopy(config)
    resumed_config["training"]["memory_batch"] = config["training"]["memory_batch"] + 1
    arguments = {"config_path": common.paths.resolve_run_config_path(run_dir), "resume": run_dir}
    ended = terminal_status in {"completed", "unsuccessful"}
    if ended:
        run_service._run_resolved_experiment(resumed_config, **arguments)
    else:
        with pytest.raises(error_type):
            run_service._run_resolved_experiment(resumed_config, **arguments)
    summary = run_service.read_run_summary(run_dir)
    sessions = summary["runtime_sessions"]
    # The resume admission loads the last as continuation source and reads the best, once each.
    assert resume_loads == [("last", True), ("best", False)]
    assert [session["memory_batch"] for session in sessions[-2:]] == [config["training"]["memory_batch"], resumed_config["training"]["memory_batch"]]
    assert summary["status"] == terminal_status
    second = sessions[-1]["attempt"]
    assert (second["elapsed_seconds"], second["train_seconds"], second["work_at_start"]) == (6.0, 1.5, work(1, 0.25))
    known = not unpublished_prior_attempt
    assert summary["elapsed_seconds"] == (4.0 + second["elapsed_seconds"] if known else None)
    assert summary["attempted_train_seconds"] == (0.25 + 1.5 if known else None)
    assert summary["duration_coverage"] == ("complete" if known else "unknown_attempts")
    if ended:
        # The terminal state is durable, so every computed second is committed.
        assert second["work_at_end"] == work(3, 1.75)
        assert summary["terminal_budget"]["train_seconds"] == 1.75
        # One result per run: its end status, budget, work, units and chosen checkpoint sit in its one summary.
        recorded = ("training_outcome", "training_work", "training_units", "best_epoch")
        assert [summary[key] for key in recorded] == [result[key] for key in recorded]
    if terminal_status == "completed":
        assert (summary["selected_epoch"], summary["selected_metrics"]) == (1, {f"selected/id/{objective['id']}": 0.1})
        assert summary["effective_config_digest"] == checkpoint_identity["effective_config_digest"]
    elif not ended:
        # The last 0.5 s came after the newest durable state: computed, and repeated by the next resume, never committed.
        assert second["work_at_end"] == work(2, 1.25)
        assert summary["training_work"] == {key: value for key, value in work(2, 1.25).items() if key != "train_seconds"}
    assert [event["status"] for event in summary["status_history"]][-3:] == ["interrupted", "running", terminal_status]
