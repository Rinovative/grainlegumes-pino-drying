"""Define the deterministic linear warm-up of physics-loss weights shared by both tasks.

Responsibilities:
  - Hold one immutable zero-to-target schedule per physics term
  - Return the applied weight and warm-up fraction at a position in committed passes

Design principles:
  - The schedule is a pure function of the position, continuous in fractions of a pass; it owns no mutable state
  - One implementation serves the steady and the transient physics losses

This module does NOT:
  - Store or checkpoint the epoch position; each loss module owns its buffer
  - Parse configuration; ``losses.factory`` turns a configured budget share into passes over the full Train set
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LinearWarmup:
    """
    Define an immutable deterministic zero-to-target schedule over committed passes.

    Parameters
    ----------
    target : float
        Non-negative terminal component weight.
    epochs : float
        Non-negative number of committed passes over the full Train set needed to reach it: the configured share of
        the stage budget, which need not be whole.

    Raises
    ------
    ValueError
        If either schedule value is negative.

    """

    target: float
    epochs: float

    def __post_init__(self) -> None:
        """Validate non-negative schedule values."""
        if self.target < 0:
            msg = f"Warmup target must be non-negative, got {self.target}."
            raise ValueError(msg)
        if self.epochs < 0:
            msg = f"Warmup epochs must be non-negative, got {self.epochs}."
            raise ValueError(msg)

    def fraction(self, epoch: float) -> float:
        """
        Return the applied zero-to-one fraction at a position in committed passes.

        A zero-length schedule returns ``1.0`` immediately. Active schedules
        start at zero, rise linearly and clamp at one. Negative positions raise
        ``ValueError``.
        """
        if epoch < 0:
            msg = f"Warmup epoch must be non-negative, got {epoch}."
            raise ValueError(msg)
        if self.epochs == 0:
            return 1.0
        return min(float(epoch) / float(self.epochs), 1.0)

    def value(self, epoch: float) -> float:
        """
        Return the scheduled weight at a position in committed passes.

        Position zero has zero physics weight when warmup is active. Positions from
        ``epochs`` on use the complete target. A zero-length warmup uses the target
        immediately.
        """
        return self.target * self.fraction(epoch)
