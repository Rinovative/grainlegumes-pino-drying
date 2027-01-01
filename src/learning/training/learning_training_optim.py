"""Construct optimizers and the learning-rate schedule of each training part.

Responsibilities:
  - Build AdamW optimizers from resolved configs
  - Start every part at its own start rate: optimizer.lr, times lr_scale for the rollout part
  - Anneal the rate by a half cosine over the completed fraction of the part
  - Provide the halve-on-plateau comparison variant stepped at validation points
  - Build the exponential weight average a run validates beside its current weights

Design principles:
  - YAML semantics map directly to optimizer arguments
  - A part never inherits a schedule: each has its own, which touches the optimizer only once its part trains
  - Backend imports occur only when the corresponding factory is called
  - Unsupported types fail fast

This module does NOT:
  - Execute gradients or epochs. ``learning.training.loop`` owns training
  - Measure budget progress. ``learning.training.budget`` owns it
  - Persist optimizer or schedule state. Checkpoint services own restoration
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from torch import nn
    from torch.optim.optimizer import Optimizer
    from torch.optim.swa_utils import AveragedModel

_ADAM_BETA_COUNT = 2


def build_optimizer(
    model: nn.Module,
    config: dict[str, Any],
) -> Optimizer:
    """
    Build optimizer from configuration.

    Parameters
    ----------
    model : nn.Module
        Model to optimize
    config : dict[str, Any]
        Optimizer config with keys:
        - optimizer.kind: optimizer type
        - optimizer.lr: learning rate
        - optimizer.weight_decay: weight decay
        - optimizer.betas: betas for AdamW
        - optimizer.second_moment_floor: Adam second-moment denominator floor

    Returns
    -------
    Optimizer
        Initialized optimizer

    Raises
    ------
    ValueError
        If optimizer type is unknown or required parameters missing

    """
    from neuralop.training import AdamW  # noqa: PLC0415

    opt_config = config["optimizer"]
    opt_type = opt_config["kind"].lower()

    if opt_type != "adamw":
        msg = f"Only 'adamw' optimizer is supported, got: {opt_type}"
        raise ValueError(msg)

    lr = opt_config.get("lr")
    if lr is None:
        msg = "Missing required 'optimizer.lr' in config"
        raise ValueError(msg)

    weight_decay = opt_config["weight_decay"]
    betas_config = opt_config["betas"]
    if not isinstance(betas_config, Sequence) or isinstance(betas_config, (str, bytes)) or len(betas_config) != _ADAM_BETA_COUNT:
        msg = f"optimizer.betas must contain exactly two numeric values, got: {betas_config!r}"
        raise ValueError(msg)
    betas = (float(betas_config[0]), float(betas_config[1]))
    second_moment_floor = opt_config["second_moment_floor"]

    return AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
        betas=betas,
        eps=float(second_moment_floor),
    )


def build_weight_average(model: nn.Module, config: Mapping[str, Any]) -> AveragedModel | None:
    """
    Return the exponential average of a run's parameters with decay ``training.weight_average``, or ``None`` without one.

    The average holds its own copy of the model, so the current weights and their training stay untouched. Its first
    update after an optimizer step takes that step's weights over; every later one moves it by ``1 - decay`` of the
    difference.
    """
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn  # noqa: PLC0415

    decay = config["training"]["weight_average"]
    return None if decay is None else AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(float(decay)))


def cosine_factor(progress: float) -> float:
    """Return (1 + cos πp) / 2 for the completed fraction p of a training part, clipped at 1."""
    if isinstance(progress, bool) or not isinstance(progress, (int, float)) or not math.isfinite(progress) or progress < 0:
        msg = f"Part progress must be finite and non-negative, got {progress!r}."
        raise ValueError(msg)
    return (1.0 + math.cos(math.pi * min(1.0, float(progress)))) / 2.0


class CosineSchedule:
    """
    Anneal every rate as η(p) = η₀ · (1 + cos πp) / 2 over the completed fraction p of a training part.

    The schedule has no warm-up, no restart within its part and no floor: it reaches 0 at
    the part's end. It is a function of committed work only, so it advances
    independently of validation and a resume restores it from the budget state alone.
    """

    kind: Final = "cosine"

    def __init__(self, optimizer: Optimizer, *, start_rate: float) -> None:
        """Bind the optimizer and the start rate η₀."""
        self.optimizer = optimizer
        self.start_rate = start_rate

    def advance(self, progress: float) -> None:
        """Set every rate for the next optimizer group at committed progress p."""
        rate = self.start_rate * cosine_factor(progress)
        for group in self.optimizer.param_groups:
            group["lr"] = rate

    def validated(self, metric: float) -> None:
        """Ignore validation: the cosine depends on the part's progress only."""
        del metric

    def state_dict(self) -> dict[str, Any]:
        """Return the schedule identity; the budget state carries its progress."""
        return {"kind": self.kind, "start_rate": self.start_rate}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Accept only this schedule's own identity."""
        if dict(state) != self.state_dict():
            msg = f"Saved learning-rate schedule {dict(state)!r} differs from this part's {self.state_dict()!r}."
            raise ValueError(msg)


class PlateauSchedule:
    """
    Halve-on-plateau comparison variant: reduce every rate after validation points without improvement.

    It exists only until the scheduler comparison of the research plan decides between it
    and the cosine. It is stepped at its part's validation points with the selection
    objective, has no floor, and every part starts it fresh at its own start rate.
    """

    kind: Final = "reduce_on_plateau"

    def __init__(self, optimizer: Optimizer, *, start_rate: float, factor: float, patience: int, mode: Literal["min", "max"]) -> None:
        """Bind a fresh PyTorch plateau scheduler without a floor to the optimizer."""
        from torch.optim.lr_scheduler import ReduceLROnPlateau  # noqa: PLC0415

        self.optimizer = optimizer
        self.start_rate = start_rate
        # eps=0 too: PyTorch's default skips reductions smaller than 1e-8, a hidden floor.
        self._plateau = ReduceLROnPlateau(optimizer, mode=mode, factor=factor, patience=patience, min_lr=0.0, eps=0.0)

    def advance(self, progress: float) -> None:
        """Set the start rate at the start of the part; after it the plateau variant moves only at validation points."""
        if progress == 0:
            for group in self.optimizer.param_groups:
                group["lr"] = self.start_rate

    def validated(self, metric: float) -> None:
        """Step the plateau rule with one validation point's objective."""
        self._plateau.step(metric)

    def state_dict(self) -> dict[str, Any]:
        """Return the start rate and the plateau bookkeeping."""
        return {"kind": self.kind, "start_rate": self.start_rate, "plateau": self._plateau.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore the plateau bookkeeping of this part's own schedule."""
        if not isinstance(state, Mapping) or set(state) != {"kind", "start_rate", "plateau"}:
            msg = "Saved plateau schedule state must hold exactly kind, start_rate and plateau."
            raise ValueError(msg)
        if (state["kind"], state["start_rate"]) != (self.kind, self.start_rate):
            msg = "Saved plateau schedule belongs to another schedule or start rate."
            raise ValueError(msg)
        self._plateau.load_state_dict(dict(state["plateau"]))


LearningRateSchedule = CosineSchedule | PlateauSchedule


def build_scheduler(optimizer: Optimizer, config: Mapping[str, Any], *, lr_scale: float = 1.0) -> LearningRateSchedule:
    """
    Build one training part's learning-rate schedule from its start rate ``lr_scale · optimizer.lr``.

    Parameters
    ----------
    optimizer : Optimizer
        Optimizer of the run, whose rates stay untouched until the schedule first advances.
    config : Mapping[str, Any]
        Resolved config with ``optimizer.lr`` and ``scheduler`` (``kind: cosine``, or ``kind: reduce_on_plateau``
        with ``factor`` and ``patience``).
    lr_scale : float, optional
        Factor on ``optimizer.lr``, ``training.rollout.lr_scale`` for the rollout part.

    Returns
    -------
    LearningRateSchedule
        The part's schedule.

    Raises
    ------
    ValueError
        If the kind is unknown or the objective direction is invalid.

    """
    start_rate = float(config["optimizer"]["lr"]) * lr_scale
    sched_config = config["scheduler"]
    if sched_config["kind"] == CosineSchedule.kind:
        return CosineSchedule(optimizer, start_rate=start_rate)
    if sched_config["kind"] == PlateauSchedule.kind:
        mode_by_direction: dict[str, Literal["min", "max"]] = {"minimize": "min", "maximize": "max"}
        direction = config["evaluation"]["objective"]["direction"]
        if direction not in mode_by_direction:
            msg = f"evaluation.objective.direction must be 'minimize' or 'maximize', got: {direction!r}"
            raise ValueError(msg)
        return PlateauSchedule(
            optimizer,
            start_rate=start_rate,
            factor=float(sched_config["factor"]),
            patience=int(sched_config["patience"]),
            mode=mode_by_direction[direction],
        )
    msg = f"Unknown scheduler kind {sched_config['kind']!r}; supported: cosine, reduce_on_plateau."
    raise ValueError(msg)
