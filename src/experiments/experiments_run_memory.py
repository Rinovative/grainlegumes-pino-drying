"""Fit the memory batches of a training to the card before it starts.

Responsibilities:
  - Train the largest updates of every training part once and halve its memory batch until they fit
  - Tell a full card from any other runtime error, and give back the memory of what is no longer used

Design principles:
  - The memory batch splits an update and decides no result, so a smaller one belongs to the same run
  - Studies and single trainings use this one check, so a network whose trial fitted also fits when it trains in full

This module does NOT:
  - Choose the first memory batch or write it. The config states it, and the attempt records the one it ran with
  - Leave anything behind for the training, which builds its data, network and random states anew
"""

from __future__ import annotations

import gc
import math
from functools import partial
from typing import TYPE_CHECKING, Any, Final, Literal

import torch

from src import learning
from src.experiments.config import experiments_config_loader as config_loader

from . import experiments_run as run

if TYPE_CHECKING:
    from collections.abc import Callable

_ROOM_UPDATES: Final = 2  # the second update holds the optimizer's state beside its gradients


def out_of_memory(error: RuntimeError) -> bool:
    """Return whether the card had no room, which CUDA and its FFT library say in different ways."""
    texts = ("cuda out of memory", "cuda error: out of memory", "cufft_alloc_failed")
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(text in str(error).lower() for text in texts)


def free_memory() -> None:
    """Return the memory of what is no longer referenced to the card."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _has_room(train: Callable[[], Any]) -> bool:
    """Return whether one attempt fits the card, and free what it left."""
    try:
        train()
        fits = True
    except RuntimeError as error:
        if not out_of_memory(error):
            raise
        fits = False
    free_memory()
    return fits


def _fit(config: dict[str, Any], device: torch.device) -> None:
    """Halve the memory batch of each training part in ``config`` until its largest update fits the card, which a single item may not do."""
    loop = learning.training.loop
    seeds = run.configure_reproducibility(config, device=device)
    loaders = config_loader.create_dataloaders_from_config(config, seed_plan=seeds)
    built = run.build_training_components(config, loaders, seed_plan=seeds, device=device, startup_callback=lambda *_: None)
    average = learning.training.optim.build_weight_average(built.model, config)
    task = built.adapter if built.adapter is not None else loop._SteadyUnits(built.loop_scaling, device)  # noqa: SLF001 -- the loop's own steady task
    points = learning.training.budget.VALIDATION_POINTS
    unit = learning.training.budget.training_budget(config).unit

    def train_largest(part_name: Literal["normal", "rollout"], loader: Any) -> None:
        """Train the largest updates of one part, right after a validation point halfway through a training long enough to hold them."""
        sampler = loop.train_unit_sampler(loader)
        longest = sampler.longest_item
        item = (sampler._transitions.index(longest), False, sampler.grid)  # noqa: SLF001 -- the sampler names the length alone
        items = _ROOM_UPDATES * math.ceil(sampler.units_per_update / (longest if sampler.unit_kind == "transition" else 1))
        sampler.load_state_dict({**sampler.state_dict(), "epoch": 0, "order": [item] * items, "committed": 0})
        work = items * longest
        half = points * work
        budget = learning.training.budget.TrainingBudget(
            unit=unit, total=2 * half, units=half, supervised_transitions=half, validated_point=points // 2
        )
        part = loop.TrainingPart(part_name, half, half + work, loader)
        loop.train_update_groups(
            built.model, part, built.optimizer, built.train_loss, device, task, budget=budget, adapter=built.adapter, weight_average=average
        )

    parts: list[tuple[Literal["normal", "rollout"], Any, dict[str, Any]]] = [("normal", loaders["train"], config["training"])]
    if loaders.get("rollout") is not None:
        parts.append(("rollout", loaders["rollout"], config["training"]["rollout"]))
    for name, loader, settings in parts:
        sampler = loop.train_unit_sampler(loader)
        while not _has_room(partial(train_largest, name, loader)):
            if sampler.memory_batch == 1:
                raise torch.cuda.OutOfMemoryError
            sampler.memory_batch //= 2
        settings["memory_batch"] = sampler.memory_batch


def fit_memory(config: dict[str, Any], device: torch.device) -> bool:
    """
    Halve the memory batches in ``config`` until the training fits the card.

    Every part trains its largest update, which holds the longest items on the finest grid, with the physics loss at full weight.

    Parameters
    ----------
    config : dict[str, Any]
        Resolved config; its memory batches are replaced by those that fit.
    device : torch.device
        Device of the training.

    Returns
    -------
    bool
        Whether the network and a single item of every part fit. The memory the check used is free again.

    """
    return _has_room(partial(_fit, config, device))
