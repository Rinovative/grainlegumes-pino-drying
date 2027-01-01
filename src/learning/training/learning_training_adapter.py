"""Define task-owned adaptation contracts for the generic training lifecycle.

Responsibilities:
  - Describe the per-unit loss shares a task computes for one memory microbatch
  - Describe the task part of the one update path: fixing a group's draws and computing unit losses
  - Expose reconstructed evaluation views for semantic metrics

Design principles:
  - The generic loop owns grouping, unit weights, accumulation, optimization and lifecycle sequencing
  - Tasks report per-unit losses and logical work without mutating optimizer state

This module does NOT:
  - Implement a task rollout, optimizer, checkpoint format, or metric
  - Move arbitrary batches without task-owned validation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    import torch
    from torch import nn

    from src.datasets.runtime.dataset_runtime_units import UnitGroup


@dataclass(frozen=True, slots=True)
class UnitLosses:
    """
    Return the differentiable loss shares of the units of one memory microbatch.

    ``components`` maps every named component, ``total`` included, to one tensor
    ``[U]`` in the microbatch's unit order. The shares one unit receives over all
    yielded results sum to its loss averaged over its supervised transitions and
    grid; a recurrent unit yields one share per window, so each window's graph is
    released before the next. ``supervised_transitions`` counts the predictions
    that entered the loss (a steady case counts one); ``forward_transitions``
    adds the gradient-free teacher-forced warm-up transitions.
    """

    components: dict[str, torch.Tensor]
    supervised_transitions: int
    forward_transitions: int


class UnitLossTask(Protocol):
    """Compute the task-specific part of the one update path: a unit's loss."""

    def begin_group(self, group: UnitGroup, *, self_fed: bool) -> None:
        """Fix every random draw of one update group, in the self-fed rollout part or not, before any of its microbatches is loaded."""
        ...

    def unit_losses(self, model: nn.Module, raw_batch: Any, loss: nn.Module, *, positions: tuple[int, ...]) -> Iterator[UnitLosses]:
        """Yield the loss shares of the microbatch whose units sit at ``positions`` of the current group."""
        ...


@dataclass(frozen=True, slots=True)
class AdapterEvaluationViews:
    """
    Return aligned physical evidence for metric accumulation and checkpoint selection.

    ``case_complete`` ``[B]`` marks the cases whose autonomous prediction and its standardized view are finite over the whole
    trajectory; an incomplete case holds its non-finite evidence and NaN after its
    stop. ``valid_mask`` ``[B,L]`` marks the transitions that belong to their case; the
    values of the others, the padding after the end of a shorter trajectory, are undefined
    in both views. ``bound_violations`` maps every state channel to the batch's diagnostic
    of finite autonomous values outside the task's physical bounds: row-aligned
    with the batch, each case's physical time in hours of its first violation
    (``None`` without one). With a hard water bound it holds the states before that bound,
    and ``clamped_cells`` counts per water channel the grid cells the bound set to zero over
    the batch's cases and steps. ``time_steps_h`` gives each row's model step in hours
    when the task has a time axis: the loop accumulates every step separately and
    reports the mean over the steps of each step's case-equal value.
    """

    physical_prediction: torch.Tensor
    physical_target: torch.Tensor
    sample_count: int
    case_complete: torch.Tensor
    bound_violations: Mapping[str, tuple[float | None, ...]]
    valid_mask: torch.Tensor
    f_surf: torch.Tensor | None = None
    time_steps_h: tuple[float, ...] | None = None
    clamped_cells: Mapping[str, int] | None = None
