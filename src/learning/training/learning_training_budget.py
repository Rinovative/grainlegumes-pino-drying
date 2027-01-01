"""Track one training's budget, its committed work and its validation points.

Responsibilities:
  - Build a training's budget from its config: seen cases (steady) or supervised transitions (drying), and for a drying
    training with a rollout part the work at which its normal part ends
  - Sum every committed optimizer group's units, supervised transitions and optimisation seconds
  - Derive the work left and the completed budget fraction that drives the physics warm-up
  - Mark the validation points at every tenth of the budget and at the end of the normal part, and record points a
    group crossed without its own validation
  - Persist and restore the exact budget state

Design principles:
  - A training commits exactly its budget: a group beyond the work left is an error, never an overrun
  - Progress counts only committed optimizer groups, so a resume restores it exactly
  - A point is due once the committed spend reaches it; points are numbered in order from 1, the last one is the budget end
  - Both budget units are exact integers, so every threshold is an exact integer comparison
  - Optimisation seconds are measured and reported, never budgeted: hardware and node load change no step count
  - One validation covers every point the last group crossed; the others are plan deviations, never validated again

This module does NOT:
  - Measure time or step optimizers; the training loop owns the optimisation clock
  - Decide what a unit or a supervised transition is; the unit sampler and the task's loss shares own them
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal

BudgetUnit = Literal["units", "supervised_transitions"]
VALIDATION_POINTS: Final = 10
_STATE_KEYS: Final = frozenset({"unit", "total", "switch", "units", "supervised_transitions", "train_seconds", "validated_point", "skipped_points"})


def _positive_int(value: object, *, label: str) -> int:
    """Return one positive integer or raise a labelled error."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        msg = f"{label} must be a positive integer, got {value!r}."
        raise ValueError(msg)
    return value


def _nonnegative_int(value: object, *, label: str) -> int:
    """Return one non-negative integer or raise a labelled error."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"{label} must be a non-negative integer, got {value!r}."
        raise ValueError(msg)
    return value


def _finite_nonnegative(value: object, *, label: str) -> float:
    """Return one finite non-negative number or raise a labelled error."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
        msg = f"{label} must be a finite non-negative number, got {value!r}."
        raise ValueError(msg)
    return float(value)


@dataclass(slots=True)
class TrainingBudget:
    """
    Account one training's committed work against its budget.

    ``total`` is the budget in ``unit``: an integer number of seen units (steady cases) or of
    supervised transitions. ``switch`` is the committed work at which the normal part ends and the
    rollout part starts, ``None`` for a training of one part. ``units``, ``supervised_transitions`` and
    ``train_seconds`` are the committed totals; the seconds are only reported. ``validated_point`` is the last
    validation point (0 before the first); ``skipped_points`` are crossed points whose group
    also crossed a later point and so were validated together with it.
    """

    unit: BudgetUnit
    total: int
    switch: int | None = None
    units: int = 0
    supervised_transitions: int = 0
    train_seconds: float = 0.0
    validated_point: int = 0
    skipped_points: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Reject an inconsistent budget state."""
        if self.unit not in {"units", "supervised_transitions"}:
            msg = f"Budget unit must be 'units' or 'supervised_transitions', got {self.unit!r}."
            raise ValueError(msg)
        _positive_int(self.total, label="Budget total")
        if self.switch is not None and _positive_int(self.switch, label="Budget switch") >= self.total:
            msg = f"Budget switch {self.switch} must lie before the budget total {self.total}."
            raise ValueError(msg)
        _nonnegative_int(self.units, label="Budget units")
        _nonnegative_int(self.supervised_transitions, label="Budget supervised_transitions")
        _finite_nonnegative(self.train_seconds, label="Budget train_seconds")
        if self.spent > self.total:
            msg = f"Budget holds {self.spent} committed {self.unit}, more than its total {self.total}."
            raise ValueError(msg)
        if isinstance(self.validated_point, bool) or not isinstance(self.validated_point, int) or not 0 <= self.validated_point <= self.reached_point:
            msg = "Budget validated_point must lie between 0 and the reached point."
            raise ValueError(msg)
        skipped = self.skipped_points
        if (
            not isinstance(skipped, list)
            or any(isinstance(point, bool) or not isinstance(point, int) or not 1 <= point < self.validated_point for point in skipped)
            or skipped != sorted(set(skipped))
        ):
            msg = "Budget skipped_points must be ascending unique points before the validated point."
            raise ValueError(msg)

    @property
    def spent(self) -> int:
        """Return the committed work in the budget's unit."""
        return self.units if self.unit == "units" else self.supervised_transitions

    @property
    def remaining(self) -> int:
        """Return the work left in the budget's unit, zero once the budget is complete."""
        return self.total - self.spent

    @property
    def complete(self) -> bool:
        """Return whether the committed work is the whole budget (the last validation point)."""
        return self.remaining == 0

    @property
    def progress(self) -> float:
        """Return the completed budget fraction p, exactly 1 once the budget is complete."""
        return self.spent / self.total

    @property
    def points(self) -> tuple[int, ...]:
        """Return the committed work of every validation point: each tenth of the total, rounded up, and the switch where it is none of them."""
        regular = [-(-point * self.total // VALIDATION_POINTS) for point in range(1, VALIDATION_POINTS + 1)]
        return tuple(regular if self.switch is None or self.switch in regular else sorted([*regular, self.switch]))

    @property
    def reached_point(self) -> int:
        """Return the number of the last validation point the committed work reached, 0 before the first."""
        return bisect_right(self.points, self.spent)

    @property
    def validation_due(self) -> bool:
        """Return whether a validation point was reached after the last validation."""
        return self.reached_point > self.validated_point

    def record_group(self, *, units: int, supervised_transitions: int, train_seconds: float) -> None:
        """Commit one completed optimizer group's units, supervised transitions and optimisation seconds."""
        _positive_int(units, label="Group units")
        _positive_int(supervised_transitions, label="Group supervised_transitions")
        work = units if self.unit == "units" else supervised_transitions
        if work > self.remaining:
            msg = f"An optimizer group of {work} {self.unit} exceeds the {self.remaining} left in the training budget."
            raise RuntimeError(msg)
        self.units += units
        self.supervised_transitions += supervised_transitions
        self.train_seconds += _finite_nonnegative(train_seconds, label="Group train_seconds")

    def record_validation(self) -> int:
        """Record a validation at the reached point and return it; earlier crossed points become plan deviations."""
        point = self.reached_point
        if point <= self.validated_point:
            msg = "A validation is due only after a new budget point was reached."
            raise RuntimeError(msg)
        self.skipped_points.extend(range(self.validated_point + 1, point))
        self.validated_point = point
        return point

    def state_dict(self) -> dict[str, Any]:
        """Return the exact budget state."""
        return {
            "unit": self.unit,
            "total": self.total,
            "switch": self.switch,
            "units": self.units,
            "supervised_transitions": self.supervised_transitions,
            "train_seconds": self.train_seconds,
            "validated_point": self.validated_point,
            "skipped_points": list(self.skipped_points),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a state of this budget; reject another unit, total or switch."""
        restored = TrainingBudget(**validate_state(state))
        if (restored.unit, restored.total, restored.switch) != (self.unit, self.total, self.switch):
            msg = (
                f"Saved budget {restored.total} {restored.unit} with switch {restored.switch} differs from this training's "
                f"{self.total} {self.unit} with switch {self.switch}."
            )
            raise ValueError(msg)
        self.units = restored.units
        self.supervised_transitions = restored.supervised_transitions
        self.train_seconds = restored.train_seconds
        self.validated_point = restored.validated_point
        self.skipped_points = list(restored.skipped_points)


def training_budget(config: Mapping[str, Any]) -> TrainingBudget:
    """
    Build a resolved run's budget, its ``training.length``: cases in a steady run, supervised transitions in a drying run.

    The switch of a drying run with a rollout part is ``training.normal_share`` of the length, a whole number by its config admission.
    """
    training = config["training"]
    if config["task"] != "transient_drying":
        return TrainingBudget(unit="units", total=training["length"])
    switch = round(training["normal_share"] * training["length"])
    return TrainingBudget(unit="supervised_transitions", total=training["length"], switch=switch if switch < training["length"] else None)


def validate_state(state: object) -> dict[str, Any]:
    """Return an isolated copy of a valid budget state; reject a malformed one."""
    if not isinstance(state, Mapping) or set(state) != _STATE_KEYS:
        msg = f"Budget state keys must be exactly {sorted(_STATE_KEYS)}."
        raise ValueError(msg)
    return TrainingBudget(**state).state_dict()
