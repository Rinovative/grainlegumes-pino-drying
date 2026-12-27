"""Define transient rollout curricula and per-stage compute accounting.

Responsibilities:
  - Draw one self-fed rollout horizon and one valid origin per window, capped at short windows
  - Convert curriculum horizons and the trajectory window of recurrent models from hours to model calls of each trained step
  - Persist private random sampling state at update-group boundaries
  - Bind A0, B, and A1 comparison arms to immutable teacher-handoff and B-receipt evidence
  - Account completed optimizer work: steps, microbatches, transitions, peak memory and validation time

Design principles:
  - The specification digest binds a stage's semantics, so restored state holds values only
  - Curriculum progress is the stage budget fraction committed before an update group, in B its supervised transitions
  - Horizons are configured and reported in hours; draws, caps and origins are model calls on one chain at its step
  - One conversion turns horizons into whole calls of a step, at least one each, for validation and draws alike
  - Shorter horizons retain positive probability after later milestones
  - Completed groups retain transition accounting; their time is only on the stage budget's optimisation clock

This module does NOT:
  - Load teacher files, run model forwards, or mutate optimizers
  - Own the stage budget or its validation points; ``learning.training.budget`` does
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal

import torch

from src import domain
from src.learning.models import learning_models_factory as model_factory

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

TrainingStage = Literal["stage_a_teacher_forcing", "stage_b_self_fed"]
ComparisonArm = Literal["A0", "B", "A1"]
DEFAULT_ROLLOUT_LENGTHS_H: Final = (2.0, 4.0, 8.0, 16.0, 32.0)
DEFAULT_MILESTONE_FRACTIONS: Final = (0.0, 0.2, 0.4, 0.6, 0.8)
# Immutable controller semantics, bound by the stage digest; the other fields are the stage's completed work and selection.
_CONTROLLER_IDENTITY_FIELDS: Final = ("arm", "stage", "config_digest", "teacher_handoff", "matched_receipt_sha256")


def _positive_int(value: Any, *, label: str) -> int:
    """Require one positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        msg = f"{label} must be a positive integer."
        raise ValueError(msg)
    return value


def _nonnegative_int(value: Any, *, label: str) -> int:
    """Require one nonnegative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"{label} must be a non-negative integer."
        raise ValueError(msg)
    return value


def _finite_nonnegative(value: Any, *, label: str) -> float:
    """Require one finite nonnegative float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) < 0.0:
        msg = f"{label} must be a finite non-negative number."
        raise ValueError(msg)
    return float(value)


def _canonical_digest(value: Mapping[str, Any]) -> str:
    """Return a stable digest for one strict JSON-compatible identity payload."""
    encoded = json.dumps(dict(value), allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class TeacherHandoffIdentity:
    """Bind matched continuation arms to immutable teacher provenance, taken from their validated handoff manifest."""

    source_run_name: str
    source_checkpoint_sha256: str
    source_scaling_sha256: str
    task_contract_sha256: str
    tensorizer_sha256: str
    model_kind: str


@dataclass(frozen=True, slots=True)
class RolloutCurriculum:
    """
    Describe an admitted continuous Stage-B horizon schedule in physical hours.

    ``lengths_h`` are strictly increasing positive rollout horizons in hours; :meth:`calls`
    converts them to model calls of one model step, which must divide every one of them
    into at least one call.
    """

    DEFAULT_LENGTHS_H: ClassVar[tuple[float, ...]] = DEFAULT_ROLLOUT_LENGTHS_H
    DEFAULT_MILESTONE_FRACTIONS: ClassVar[tuple[float, ...]] = DEFAULT_MILESTONE_FRACTIONS
    lengths_h: tuple[float, ...] = DEFAULT_LENGTHS_H
    milestone_fractions: tuple[float, ...] = DEFAULT_MILESTONE_FRACTIONS

    def __post_init__(self) -> None:
        """Reject empty, non-positive, non-finite, unordered, or epoch-defined schedules."""
        lengths = tuple(domain.time_axis.positive_hours(length, label="Curriculum lengths_h entry") for length in self.lengths_h)
        if not lengths or any(later <= earlier for earlier, later in itertools.pairwise(lengths)):
            msg = f"Curriculum lengths_h must be a non-empty, strictly increasing tuple of hours, got {list(lengths)}."
            raise ValueError(msg)
        object.__setattr__(self, "lengths_h", lengths)
        if len(self.milestone_fractions) != len(lengths) or self.milestone_fractions[0] != 0.0:
            msg = "Curriculum milestones must align with lengths and begin at zero."
            raise ValueError(msg)
        previous = -1.0
        for fraction in self.milestone_fractions:
            if not isinstance(fraction, (int, float)) or not 0.0 <= float(fraction) < 1.0 or float(fraction) <= previous:
                msg = "Curriculum milestones must be strictly increasing fractions in [0, 1)."
                raise ValueError(msg)
            previous = float(fraction)

    def active_stage(self, progress: float) -> int:
        """Return the largest admitted stage at compute progress."""
        if not math.isfinite(progress) or not 0.0 <= progress <= 1.0:
            msg = "Curriculum progress must be finite in [0, 1]."
            raise ValueError(msg)
        stage = 0
        for index, milestone in enumerate(self.milestone_fractions):
            if progress + 1.0e-12 >= milestone:
                stage = index
        return stage

    def eligible_lengths_h(self, progress: float) -> tuple[float, ...]:
        """Return positive-probability horizons in hours through the active stage."""
        return self.lengths_h[: self.active_stage(progress) + 1]

    def calls(self, step_h: float) -> tuple[int, ...]:
        """
        Return every horizon as model calls of one model step; the one conversion of horizons to calls.

        Raises
        ------
        ValueError
            If a horizon is not a whole multiple of ``step_h`` or shorter than one call of it.

        """
        calls = tuple(domain.time_axis.steps_in(length, step_h, label="curriculum length") for length in self.lengths_h)
        if min(calls) < 1:
            msg = f"Curriculum lengths_h {list(self.lengths_h)} h hold a horizon shorter than one call of the step {step_h} h."
            raise ValueError(msg)
        return calls

    def as_dict(self) -> dict[str, Any]:
        """Return strict serializable curriculum semantics."""
        return {"lengths_h": list(self.lengths_h), "milestone_fractions": list(self.milestone_fractions)}


@dataclass(slots=True)
class RolloutCurriculumState:
    """Persist private draws and active continuous-curriculum state."""

    curriculum: RolloutCurriculum
    generator: torch.Generator
    draw_index: int = 0
    active_stage: int = 0
    max_horizon_h: float = DEFAULT_ROLLOUT_LENGTHS_H[0]
    progress: float = 0.0

    @classmethod
    def create(cls, curriculum: RolloutCurriculum, *, seed: int) -> RolloutCurriculumState:
        """Create an isolated CPU generator from one explicit seed."""
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_nonnegative_int(seed, label="seed"))
        return cls(curriculum=curriculum, generator=generator, max_horizon_h=curriculum.lengths_h[0])

    def draw(self, *, progress: float, windows: Sequence[tuple[float, int]]) -> tuple[tuple[int, int], ...]:
        """
        Draw one horizon and one valid origin for every window, in the given order.

        ``windows`` holds each window's model step in hours and its length in model calls
        on one chain. Each horizon is drawn uniformly from the hours eligible at
        ``progress``, converted to calls of the window's step and capped at its length, so
        a window shorter than the drawn horizon is rolled out over its whole length.
        Returns ``(horizon, origin)`` per window, both in model calls.

        Raises
        ------
        ValueError
            If a window length is not a positive integer or :meth:`RolloutCurriculum.calls`
            refuses the window's step.

        """
        eligible = len(self.curriculum.eligible_lengths_h(progress))
        draws: list[tuple[int, int]] = []
        for step_h, length in windows:
            available = _positive_int(length, label="available_length")
            calls = self.curriculum.calls(step_h)
            horizon = min(calls[int(torch.randint(eligible, (1,), generator=self.generator).item())], available)
            draws.append((horizon, self._sample_origin(available_length=available, horizon=horizon)))
            self.draw_index += 1
        self.progress = float(progress)
        self.active_stage = self.curriculum.active_stage(progress)
        self.max_horizon_h = self.curriculum.lengths_h[self.active_stage]
        return tuple(draws)

    def _sample_origin(self, *, available_length: int, horizon: int) -> int:
        """
        Sample one valid early, middle or late origin without padding.

        The stratum rotates with the persisted draw index, so consecutive windows
        cover all three strata whatever the group size.
        """
        maximum = available_length - horizon
        if maximum == 0:
            return 0
        edges = ((0, maximum // 3), (maximum // 3 + 1, (2 * maximum) // 3), ((2 * maximum) // 3 + 1, maximum))
        low, high = edges[self.draw_index % len(edges)]
        if low > high:
            low, high = 0, maximum
        return int(torch.randint(low, high + 1, (1,), generator=self.generator).item())

    def state_dict(self) -> dict[str, Any]:
        """Return exact CPU generator and curriculum continuation state; the stage digest binds the curriculum itself."""
        return {
            "generator_state": self.generator.get_state().tolist(),
            "draw_index": self.draw_index,
            "active_stage": self.active_stage,
            "max_horizon_h": self.max_horizon_h,
            "progress": self.progress,
        }

    def load_state_dict(self, value: Mapping[str, Any]) -> None:
        """Restore a state of this curriculum."""
        self.generator.set_state(torch.tensor(value["generator_state"], dtype=torch.uint8))
        self.draw_index = value["draw_index"]
        self.active_stage = value["active_stage"]
        self.max_horizon_h = value["max_horizon_h"]
        self.progress = value["progress"]


@dataclass(slots=True)
class MatchedComputeController:
    """Account a transient stage's completed optimizer work, its teacher provenance and its in-budget selection."""

    arm: ComparisonArm
    stage: TrainingStage
    config_digest: str
    teacher_handoff: TeacherHandoffIdentity | None = None
    post_handoff_optimizer_steps: int = 0
    microbatches: int = 0
    processed_target_transitions: int = 0
    forward_transitions: int = 0
    validation_seconds: float = 0.0
    peak_cuda_memory_bytes: int | None = None
    best_within_budget_metric: float | None = None
    best_within_budget_epoch: int | None = None
    matched_receipt_sha256: str | None = None

    def __post_init__(self) -> None:
        """Require the stage, teacher handoff and B receipt that the comparison arm trains with."""
        if (self.arm == "B") != (self.stage == "stage_b_self_fed"):
            msg = "Exactly arm B trains self-fed Stage B."
            raise ValueError(msg)
        if (self.arm == "A0") != (self.teacher_handoff is None):
            msg = "Exactly B and A1 continue from a teacher handoff."
            raise ValueError(msg)
        if (self.arm == "A1") != (self.matched_receipt_sha256 is not None):
            msg = "Exactly A1 trains for a B receipt's supervised transitions."
            raise ValueError(msg)

    def record_completed_work(
        self,
        *,
        microbatches: int,
        processed_target_transitions: int,
        forward_transitions: int,
        peak_cuda_memory_bytes: int | None = None,
    ) -> None:
        """Account one completed optimizer group's logical transition evidence; its time is on the stage budget's clock."""
        self.post_handoff_optimizer_steps += 1
        self.microbatches += microbatches
        self.processed_target_transitions += processed_target_transitions
        self.forward_transitions += forward_transitions
        if peak_cuda_memory_bytes is not None:
            self.peak_cuda_memory_bytes = max(self.peak_cuda_memory_bytes or 0, peak_cuda_memory_bytes)

    def record_validation_work(self, seconds: float) -> None:
        """Accumulate completed validation wall time outside the optimisation clock."""
        self.validation_seconds += seconds

    def record_within_budget_evaluation(self, metric: float, *, epoch_index: int) -> None:
        """Record one eligible selection metric; the loop validates only within the stage budget."""
        if self.best_within_budget_metric is None or metric < self.best_within_budget_metric:
            self.best_within_budget_metric = metric
            self.best_within_budget_epoch = epoch_index

    def state_dict(self) -> dict[str, Any]:
        """Return the checkpointable controller evidence, its identity fields included."""
        return asdict(self)

    def load_state_dict(self, value: Mapping[str, Any]) -> None:
        """Restore the completed work and selection; the stage digest already matched the identity fields."""
        for name in self.__dataclass_fields__:
            if name not in _CONTROLLER_IDENTITY_FIELDS:
                setattr(self, name, value[name])


@dataclass(frozen=True, slots=True)
class TransientTrainingSpec:
    """
    Bind one transient stage to a model, controller and, in Stage B, its curriculum.

    Only Stage B draws self-fed rollout horizons, so only Stage B has a curriculum and
    its seed; teacher-forced Stage A has neither. ``time_steps_h`` are the run's trained
    model steps in hours, ascending. ``trajectory_window_h`` is the window duration a
    recurrent model cuts from whole chains: its hidden state carries across consecutive windows of
    one chain while gradients stop at each window boundary. Stateless models leave it
    ``None``. Every duration must be a whole multiple of every trained step.
    """

    stage: TrainingStage
    model_kind: str
    controller: MatchedComputeController
    curriculum: RolloutCurriculum | None
    curriculum_seed: int | None
    time_steps_h: tuple[float, ...]
    trajectory_window_h: float | None = None

    def __post_init__(self) -> None:
        """Reject incompatible stage, controller, curriculum, step and horizon selections."""
        if self.model_kind not in model_factory.TRANSIENT_MODEL_KINDS:
            msg = f"Transient model_kind must be one of {sorted(model_factory.TRANSIENT_MODEL_KINDS)}."
            raise ValueError(msg)
        steps = tuple(self.time_steps_h)
        if not steps or any(isinstance(step, bool) or not isinstance(step, (int, float)) for step in steps):
            msg = "time_steps_h must be a non-empty tuple of model steps in hours."
            raise ValueError(msg)
        steps = tuple(float(step) for step in steps)
        if tuple(sorted(set(steps))) != steps or any(not math.isfinite(step) or step <= domain.time_axis.TIME_TOLERANCE_H for step in steps):
            msg = "time_steps_h must be distinct, ascending, positive and finite."
            raise ValueError(msg)
        object.__setattr__(self, "time_steps_h", steps)
        if self.trajectory_window_h is not None:
            object.__setattr__(self, "trajectory_window_h", _finite_nonnegative(self.trajectory_window_h, label="trajectory_window_h"))
        for step in steps:
            self.window_calls(step)
            if self.curriculum is not None:
                self.curriculum.calls(step)
        self_fed = self.stage == "stage_b_self_fed"
        if self_fed != (self.curriculum is not None) or self_fed != (self.curriculum_seed is not None):
            msg = "Exactly Stage B draws rollout horizons and has a curriculum and its seed; Stage A has neither."
            raise ValueError(msg)
        if self.curriculum_seed is not None:
            _nonnegative_int(self.curriculum_seed, label="curriculum_seed")
        if model_factory.carries_hidden_state(self.model_kind) != (self.trajectory_window_h is not None):
            msg = "Exactly the models that carry a hidden state train on trajectory windows."
            raise ValueError(msg)
        if (
            self.trajectory_window_h is not None
            and self.curriculum is not None
            and self.curriculum.lengths_h[-1] > self.trajectory_window_h + domain.time_axis.TIME_TOLERANCE_H
        ):
            msg = "Curriculum horizons must fit the trajectory window."
            raise ValueError(msg)
        if self.stage != self.controller.stage:
            msg = "Training specification stage must match its compute controller."
            raise ValueError(msg)

    def window_calls(self, step_h: float) -> int | None:
        """
        Return the trajectory window of a recurrent model in model calls of one step, ``None`` for stateless models.

        Raises
        ------
        ValueError
            If ``step_h`` is not a trained step or does not divide the window.

        """
        if not any(abs(float(step_h) - step) <= domain.time_axis.TIME_TOLERANCE_H for step in self.time_steps_h):
            msg = f"Model step {step_h} h is not one of the trained steps {list(self.time_steps_h)} h."
            raise ValueError(msg)
        if self.trajectory_window_h is None:
            return None
        return domain.time_axis.steps_in(self.trajectory_window_h, step_h, label="trajectory window")

    @property
    def digest(self) -> str:
        """Return immutable task-stage semantic identity excluding mutable work."""
        controller = self.controller.state_dict()
        return _canonical_digest(
            {
                "stage": self.stage,
                "model_kind": self.model_kind,
                "curriculum": None if self.curriculum is None else self.curriculum.as_dict(),
                "curriculum_seed": self.curriculum_seed,
                "time_steps_h": list(self.time_steps_h),
                "trajectory_window_h": self.trajectory_window_h,
                "controller_identity": {key: controller[key] for key in _CONTROLLER_IDENTITY_FIELDS},
            }
        )
