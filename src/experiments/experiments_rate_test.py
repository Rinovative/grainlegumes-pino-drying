"""Train one config briefly with a rising learning rate and report where the training breaks.

Responsibilities:
  - Train the config's network from its start for 200 updates of the normal part while the rate rises geometrically from 1e-6 to 1
  - Smooth the loss and cut the curve at the first update that is not finite or whose smoothed loss left its minimum
  - Write one curve per config and read the rates of its steepest fall, its minimum and its break

Design principles:
  - Data, network, loss, update and optimizer are those of a training of the config, built by the same functions; only the rate differs
  - A physics-loss ramp that ends within the first half of the length is at its target from the first update, so it cannot look like a break
  - A test is a measurement: every call computes its curve again and replaces its file

This module does NOT:
  - Create runs, checkpoints or W&B runs, validate a network or choose a rate
  - Offer the rising rate as a schedule of a run
"""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import pandas as pd

from src import common, learning

from . import experiments_run as run_service
from .config import experiments_config_loader as config_loader

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import torch

UPDATES: Final = 200
FIRST_RATE: Final = 1e-6
LAST_RATE: Final = 1.0
RATE_FACTOR: Final = (LAST_RATE / FIRST_RATE) ** (1 / (UPDATES - 1))
_SMOOTHING: Final = 0.9
_BREAK_FACTOR: Final = 4.0  # smoothed loss over its minimum so far


class _RisingRate:
    """Multiply the rate by one factor per committed update, whatever the budget fraction."""

    def __init__(self, optimizer: torch.optim.optimizer.Optimizer) -> None:
        """Set the first rate."""
        self._optimizer = optimizer
        self._updates = 0
        self._set()

    def _set(self) -> None:
        for group in self._optimizer.param_groups:
            group["lr"] = FIRST_RATE * RATE_FACTOR**self._updates

    def advance(self, _progress: float) -> None:
        """Set the rate of the next update."""
        self._updates += 1
        self._set()


def _test_budget(config: Mapping[str, Any], sampler: Any) -> learning.training.budget.TrainingBudget:
    """
    Return a budget whose second half holds at least all updates of the test, its first half already committed.

    The warm-up of the physics loss follows the committed fraction, so a ramp that ends before one half is over.
    """
    work = UPDATES * sampler.units_per_update * sampler.longest_item
    unit: learning.training.budget.BudgetUnit = "supervised_transitions" if config["task"] == "transient_drying" else "units"
    points = learning.training.budget.VALIDATION_POINTS
    return learning.training.budget.TrainingBudget(unit=unit, total=2 * work, units=work, supervised_transitions=work, validated_point=points // 2)


def rate_curve(losses: Sequence[float]) -> pd.DataFrame:
    """Return update, rate, loss and smoothed loss of consecutive updates from the first rate on, up to and including a break."""
    rows = []
    average, lowest = 0.0, math.inf
    for index, loss in enumerate(losses[:UPDATES]):
        average = _SMOOTHING * average + (1 - _SMOOTHING) * loss
        smoothed = average / (1 - _SMOOTHING ** (index + 1))
        rows.append((index + 1, FIRST_RATE * RATE_FACTOR**index, loss, smoothed))
        if not math.isfinite(smoothed) or smoothed > _BREAK_FACTOR * lowest:
            break
        lowest = min(lowest, smoothed)
    return pd.DataFrame(rows, columns=["update", "rate", "loss", "smoothed_loss"])


def curve_rates(curve: pd.DataFrame) -> tuple[float | None, float | None, float | None]:
    """Return the rates of the steepest fall of the smoothed loss over the logarithm of the rate, of its minimum and of the break."""
    rates, smoothed = curve["rate"].to_numpy(), curve["smoothed_loss"].to_numpy()
    finite = np.isfinite(smoothed)
    broken = not finite[-1] or smoothed[-1] > _BREAK_FACTOR * smoothed[finite].min()
    rates, smoothed = rates[finite], smoothed[finite]
    steepest = None
    if len(rates) > 1:
        slopes = np.gradient(smoothed, np.log(rates))
        steepest = float(rates[slopes.argmin()]) if slopes.min() < 0 else None
    minimum = float(rates[smoothed.argmin()]) if len(rates) else None
    return steepest, minimum, float(curve["rate"].iloc[-1]) if broken else None


def _measure(config: dict[str, Any], device: torch.device) -> pd.DataFrame:
    """Train the network of one resolved config with the rising rate and return its curve."""
    loop = learning.training.loop
    seed_plan = run_service.configure_reproducibility(config, device=device)
    loaders = config_loader.create_dataloaders_from_config(config, seed_plan=seed_plan)
    built = run_service.build_training_components(config, loaders, seed_plan=seed_plan, device=device, startup_callback=lambda *_: None)
    task = built.adapter if built.adapter is not None else loop._SteadyUnits(built.loop_scaling, device)  # noqa: SLF001 -- the loop's own steady task
    sampler = loop.train_unit_sampler(loaders["train"])
    sampler.begin_epoch(0)
    budget = _test_budget(config, sampler)
    schedule = cast("Any", _RisingRate(built.optimizer))  # no schedule of the config schema
    part = loop.TrainingPart("normal", budget.spent, budget.total, loaders["train"], schedule)
    losses: list[float] = []
    while True:
        result = loop.train_update_groups(built.model, part, built.optimizer, built.train_loss, device, task, budget=budget, adapter=built.adapter)
        losses += result["group_losses"]
        if result["divergence"] is not None:
            losses.append(math.nan)
        curve = rate_curve(losses)
        if len(curve) == UPDATES or curve_rates(curve)[2] is not None:
            return curve
        if budget.validation_due:
            budget.record_validation()
        if not sampler.groups(budget.remaining):
            sampler.begin_epoch(sampler.epoch + 1)


def run_rate_test(config: Mapping[str, Any], *, device: torch.device) -> tuple[Path, pd.DataFrame]:
    """
    Test one resolved config on one device and return the path of its curve and the curve.

    The curve is written to ``<experiments root>/<task>/<dataset>/analysis/rate_test/<family>__<config name>.csv``.
    """
    dataset = common.paths.validate_logical_name(config["data"]["train_dataset"], label="dataset")
    layout = config["run"]["layout"]
    folder = common.paths.resolve_analysis_root(common.paths.get_experiments_root() / config["task"] / dataset) / "rate_test"
    path = folder / f"{layout['family']}__{layout['config_name']}.csv"
    curve = _measure(copy.deepcopy(dict(config)), device)
    common.serialization.atomic_write_text(path, curve.to_csv(index=False))
    return path, curve
