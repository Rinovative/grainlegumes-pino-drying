"""Protect the one optimizer-update path that both tasks train through.

Responsibilities:
  - Check that each update weights its unit losses by case and divides them by the planned k, also where it holds more units
    or fewer, independent of the memory split
  - Check one optimizer step per group, the per-update telemetry and the training work counts
  - Check that a part's last update is cut to the work left in it and that every stretch closes its loader's iterator
  - Check that a validation point stops after the crossing group and training goes on at the next group
  - Check that a non-finite gradient under a finite loss, of a real or a complex weight, ends the training before its step
  - Check that the training duration spans loads and steps, and that the optimisation clock leaves out loader waits

Design principles:
  - A scalar model and a fake task make every gradient a closed-form weighted sum

This module does NOT:
  - Compute task losses; the loss-composition and transient adapter tests own them
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

import pytest
import torch
from torch import nn
from torch.optim.sgd import SGD
from torch.utils.data import DataLoader, Dataset

from src.datasets.runtime import dataset_runtime_units as units
from src.learning.training import learning_training_adapter as adapter_contract
from src.learning.training import learning_training_budget as training_budget
from src.learning.training import learning_training_loop as loop

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# Four units of two cases: case 0 owns three units, case 1 one, so w = 2/3 and 2.
_CASES = (0, 0, 0, 1)
_VALUES = (1.0, 2.0, 4.0, 8.0)
_WEIGHTS = (2 / 3, 2 / 3, 2 / 3, 2.0)


class _Units(Dataset[dict[str, torch.Tensor]]):
    """Return one scalar value per unit."""

    def __len__(self) -> int:
        return len(_VALUES)

    def __getitem__(self, pair: tuple[int, int]) -> dict[str, torch.Tensor]:  # type: ignore[override]
        return {"value": torch.tensor(_VALUES[pair[0]], dtype=torch.float64)}


class _Scalar(nn.Module):
    """Hold one trainable scalar."""

    def __init__(self, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0, dtype=dtype))


class _ScalarTask:
    """Give every unit the loss ``weight * value``, two supervised and three forward transitions."""

    def __init__(self) -> None:
        self.groups: list[tuple[int, ...]] = []

    def begin_group(self, group: units.UnitGroup, *, self_fed: bool) -> None:
        del self_fed
        self.groups.append(group.items)

    def unit_losses(self, model: nn.Module, raw_batch: Any, loss: nn.Module, *, positions: tuple[int, ...]) -> Iterator[adapter_contract.UnitLosses]:
        del loss
        total = model.weight * raw_batch["value"]
        yield adapter_contract.UnitLosses(
            components={"total": total, "data": total}, supervised_transitions=2 * len(positions), forward_transitions=3 * len(positions)
        )


class _RecordingSGD(SGD):
    """Record the scalar gradient of every optimizer step."""

    def __init__(self, parameters: Any) -> None:
        super().__init__(parameters, lr=0.0)
        self.gradients: list[float] = []

    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        gradient = self.param_groups[0]["params"][0].grad
        self.gradients.append(float(gradient.item()))
        return super().step(closure)


class _ClosingLoader(DataLoader[Any]):
    """Record that the consumer closed the loader's iterator, which ends the read-ahead of a Train loader."""

    closed = 0

    def __iter__(self) -> Any:
        try:
            yield from super().__iter__()
        finally:
            self.closed += 1


class _SlowUnits(_Units):
    """Wait in the loader before every unit, so the optimisation clock must leave the wait out."""

    def __getitem__(self, pair: tuple[int, int]) -> dict[str, torch.Tensor]:  # type: ignore[override]
        time.sleep(_LOADER_WAIT_SECONDS)
        return super().__getitem__(pair)


_LOADER_WAIT_SECONDS = 0.05


def _train(
    memory_batch: int,
    *,
    budget: training_budget.TrainingBudget | None = None,
    dataset: Dataset[dict[str, torch.Tensor]] | None = None,
    task: _ScalarTask | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[units.UnitSampler, _RecordingSGD, dict[str, float], _ScalarTask]:
    """
    Run an epoch of three-unit updates of a ``dtype`` weight and return the sampler, the recorded steps, the telemetry and the task.

    By default the part is one pass of four units long, so its second update holds the one unit left.
    """
    sampler = units.UnitSampler(unit_kind="case", cases=_CASES, keys=None, units_per_update=3, memory_batch=memory_batch, seed=4)
    sampler.begin_epoch(0)
    model = _Scalar(dtype)
    optimizer = _RecordingSGD(model.parameters())
    task = task or _ScalarTask()
    budget = budget or training_budget.TrainingBudget(unit="units", total=1000)
    loader = _ClosingLoader(dataset or _Units(), batch_sampler=sampler)
    part = loop.TrainingPart("normal", 0, min(4, budget.total), loader)
    values = loop.train_update_groups(model, part, optimizer, nn.Identity(), torch.device("cpu"), task, budget=budget)
    assert loader.closed == 1  # at the epoch's end, a validation point and a divergence alike
    return sampler, optimizer, values, task


def test_an_update_divides_case_weighted_unit_losses_by_the_planned_k() -> None:
    """
    Train two updates of three planned units, the last one holding the remaining unit.

    Both divide by k = 3, not by the sum of their weights or units, so every unit counts the same in the training.
    The memory split changes nothing, and each group is one optimizer step.
    """
    _sampler, optimizer, values, task = _train(3)
    expected = [sum(_WEIGHTS[item] * _VALUES[item] for item in group) / 3 for group in task.groups]

    assert [len(group) for group in task.groups] == [3, 1]
    assert optimizer.gradients == pytest.approx(expected, rel=1e-12)
    assert _train(1)[1].gradients == pytest.approx(expected, rel=1e-12)
    assert values["train/loss_total"] == pytest.approx(sum(w * v for w, v in zip(_WEIGHTS, _VALUES, strict=True)) / 4, rel=1e-12)
    distinct = sum(len({_CASES[item] for item in group}) for group in task.groups)
    assert (values["train/updates"], values["train/units_per_update"]) == (2.0, 2.0)
    assert values["train/distinct_cases_per_update"] == distinct / 2
    assert values["train/supervised_transitions_per_update"] == 4.0
    assert values["train/forward_transitions"] == 12.0
    assert (values["optimizer_steps"], values["gradient_predictions"], values["units"], values["update_distinct_cases"]) == (2.0, 8.0, 4.0, distinct)


def test_a_validation_point_stops_after_the_crossing_group_and_training_goes_on_at_the_next_group() -> None:
    """
    With a budget of 10 units every unit is one validation point.

    The first group of three crosses points 1 to 3, so it stops the stretch after one step; one validation
    there records points 1 and 2 as skipped. The next call trains only the unit left in the part of four, which crosses
    point 4.
    """
    budget = training_budget.TrainingBudget(unit="units", total=10)
    sampler, _optimizer, values, task = _train(2, budget=budget)

    assert values["optimizer_steps"] == 1.0
    assert (budget.units, budget.reached_point, sampler.committed) == (3, 3, 1)
    assert budget.validation_due
    assert budget.record_validation() == 3
    assert budget.skipped_points == [1, 2]

    model = _Scalar()
    part = loop.TrainingPart("normal", 0, 4, DataLoader(_Units(), batch_sampler=sampler))
    rest = loop.train_update_groups(model, part, SGD(model.parameters(), lr=0.0), nn.Identity(), torch.device("cpu"), task, budget=budget)
    assert rest["train/updates"] == 1.0
    assert task.groups[-1] == (sampler.order[3][0],)
    assert (budget.units, budget.reached_point) == (4, 4)


class _EqualUnits(_Units):
    """Give every item the loss one."""

    def __getitem__(self, pair: tuple[int, int]) -> dict[str, torch.Tensor]:  # type: ignore[override]
        return {"value": torch.ones((), dtype=torch.float64)}


def test_a_transition_counts_the_same_in_an_update_that_a_long_window_overfills() -> None:
    """Windows of 1 and 8 transitions with k = 2 make updates of 2 to 9 units; summed over the training each transition adds 1 / k."""
    lengths = (1, 1, 1, 8)
    sampler = units.UnitSampler(unit_kind="transition", cases=(0,) * 4, keys=None, units_per_update=2, memory_batch=4, seed=1, transitions=lengths)
    model, budget = _Scalar(), training_budget.TrainingBudget(unit="units", total=22)
    optimizer, sizes = _RecordingSGD(model.parameters()), []
    part = loop.TrainingPart("normal", 0, budget.total, DataLoader(_EqualUnits(), batch_sampler=sampler))
    while not budget.complete:
        sampler.begin_epoch(sampler.epoch + 1)
        while not budget.complete and sampler.groups(budget.remaining):
            values = loop.train_update_groups(model, part, optimizer, nn.Identity(), torch.device("cpu"), _ScalarTask(), budget=budget)
            sizes.append(values["train/units_per_update"])
            if budget.validation_due:
                budget.record_validation()
    assert len(set(sizes)) > 1
    assert sum(optimizer.gradients) == pytest.approx(22 / 2)


class _RootTask(_ScalarTask):
    """Give every unit a finite loss of zero whose gradient at the start weight 1 is infinite, a complex weight's in its imaginary part alone."""

    def unit_losses(self, model: nn.Module, raw_batch: Any, loss: nn.Module, *, positions: tuple[int, ...]) -> Iterator[adapter_contract.UnitLosses]:
        del loss
        root = (model.weight.imag if model.weight.is_complex() else model.weight - 1.0).sqrt()
        total = raw_batch["value"] * root
        yield adapter_contract.UnitLosses(components={"total": total}, supervised_transitions=len(positions), forward_transitions=len(positions))


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["real", "complex"])
def test_a_non_finite_gradient_ends_the_training_like_a_non_finite_loss(dtype: torch.dtype) -> None:
    """The loss passes its own check, but its gradient would destroy the weights: no step, no committed unit, the message as divergence."""
    budget = training_budget.TrainingBudget(unit="units", total=1000)
    sampler, optimizer, values, _task = _train(2, budget=budget, task=_RootTask(), dtype=dtype)

    assert "gradients are non-finite" in str(values["divergence"])
    assert (optimizer.gradients, optimizer.param_groups[0]["params"][0].item()) == ([], 1.0)
    assert optimizer.param_groups[0]["params"][0].grad is None
    assert (values["optimizer_steps"], budget.units, sampler.committed) == (0.0, 0, 0)


@pytest.mark.parametrize("value", [math.nan, -math.inf])
def test_one_non_finite_entry_of_any_gradient_is_refused(value: float) -> None:
    """Neither the largest entry of its tensor nor the finite gradients beside it hide a NaN or an infinity."""
    weights = [nn.Parameter(torch.ones(3)) for _ in range(2)]
    for weight in weights:
        weight.grad = torch.full_like(weight, 7.0)
    model = nn.ParameterList(weights)
    loop._require_finite_gradients(model)
    weights[1].grad = torch.tensor([7.0, value, 7.0])

    with pytest.raises(FloatingPointError, match="gradients are non-finite"):
        loop._require_finite_gradients(model)


def test_the_training_duration_spans_the_first_load_and_the_last_step_and_gives_the_throughput(monkeypatch: pytest.MonkeyPatch) -> None:
    """The duration opens before the first load and closes after the last optimizer step; the committed units over it are the throughput."""
    events: list[str] = []

    def record(name: str, call: Callable[..., Any]) -> Callable[..., Any]:
        def recorded(*args: Any, **kwargs: Any) -> Any:
            events.append(name)
            return call(*args, **kwargs)

        return recorded

    # Every clock reading returns its own number.
    monkeypatch.setattr(loop.time, "perf_counter", record("clock", lambda: float(events.count("clock"))))
    monkeypatch.setattr(_Units, "__getitem__", record("load", _Units.__getitem__))
    monkeypatch.setattr(_RecordingSGD, "step", record("step", _RecordingSGD.step))
    _sampler, _optimizer, values, _task = _train(2)

    assert events[0] == events[-1] == "clock"
    assert (events.count("load"), events.count("step")) == (4, 2)
    assert values["system/train_duration_seconds"] == events.count("clock") - 1
    assert values["system/train_samples_per_second"] == 4 / values["system/train_duration_seconds"]


def test_the_optimisation_clock_leaves_out_loader_waits() -> None:
    """A loader that sleeps before every unit adds its wait to the wall time but not to the budget's train_seconds."""
    budget = training_budget.TrainingBudget(unit="units", total=1000)
    started = time.perf_counter()
    _train(1, budget=budget, dataset=_SlowUnits())
    wall = time.perf_counter() - started

    assert wall >= len(_VALUES) * _LOADER_WAIT_SECONDS
    assert 0.0 < budget.train_seconds < _LOADER_WAIT_SECONDS
