"""Define the deterministic linear warm-up of physics-loss weights shared by both tasks.

Responsibilities:
  - Hold one immutable zero-to-target schedule per physics term
  - Return the applied weight and warm-up fraction at a committed fraction of the training budget

Design principles:
  - The schedule is a pure function of the budget fraction; it owns no mutable state
  - One implementation serves the steady and the transient physics losses

This module does NOT:
  - Store or checkpoint the budget fraction; each loss module owns its buffer
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LinearWarmup:
    """
    Define an immutable deterministic zero-to-target schedule over the training budget.

    Parameters
    ----------
    target : float
        Non-negative terminal component weight.
    budget_share : float
        Non-negative share of the training budget over which the weight rises to it.

    Raises
    ------
    ValueError
        If either schedule value is negative.

    """

    target: float
    budget_share: float

    def __post_init__(self) -> None:
        """Validate non-negative schedule values."""
        if self.target < 0:
            msg = f"Warmup target must be non-negative, got {self.target}."
            raise ValueError(msg)
        if self.budget_share < 0:
            msg = f"Warmup budget share must be non-negative, got {self.budget_share}."
            raise ValueError(msg)

    def fraction(self, progress: float) -> float:
        """
        Return the applied zero-to-one fraction at a committed budget fraction.

        A zero share returns ``1.0`` immediately. Active schedules start at zero, rise
        linearly and clamp at one. A negative ``progress`` raises ``ValueError``.
        """
        if progress < 0:
            msg = f"Warmup progress must be non-negative, got {progress}."
            raise ValueError(msg)
        if self.budget_share == 0:
            return 1.0
        return min(float(progress) / float(self.budget_share), 1.0)

    def value(self, progress: float) -> float:
        """Return the scheduled weight at a committed budget fraction: the whole target from ``budget_share`` on."""
        return self.target * self.fraction(progress)
