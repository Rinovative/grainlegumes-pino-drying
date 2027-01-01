"""Run the custom training and evaluation loop with checkpoint support.

Responsibilities:
  - Train a run for exactly its budget and evaluate validation and the bounded physics monitor on validation
    membership right after the group that reaches one of the budget's validation points, also inside an epoch
  - Train the parts of a run one after another, each on its own loader and schedule, and start the rollout part once from the
    best state of the normal part
  - Keep the optimizer at the schedule's rate of the part's committed fraction: at its start, after a
    restore and after every committed group
  - Consume the resolved semantic objective for plateau-schedule and best-metric updates
  - With a weight average, update it after every optimizer step, validate it beside the current weights and select the better
  - Manage checkpoints, histories, and reproducibility state
  - Annotate a failure with its lifecycle phase
  - Run one update path for both tasks: per update group, weight each unit's loss by its case weight,
    accumulate the memory microbatches divided by k, then step once
  - Measure every group on the one optimisation clock and commit its units, supervised transitions and seconds to the
    unit sampler and the training budget
  - Count each run's committed optimizer groups, units, per-update distinct cases and predictions
  - Hand the caller an attempt's committed work at its start and in its newest durable state, and its precision
  - Describe a run's units: kind, Train count, cases seen and k
  - Invoke optional event callbacks for local lifecycle observers

Design principles:
  - Reproducibility state is explicit in last checkpoints, also in the one written right after the switch of the parts
  - An epoch is one round of one part's unit sampler, with at least one update; the end of a part ends its epoch
  - Data, model and loss objects are caller-provided
  - The task part of an update is only how a unit's loss is computed
  - Controller behavior stays independent of model architecture
  - Training never sees a held-out role: ID-test and OOD are evaluated only by the separate artifact step

This module does NOT:
  - Load or resolve configs. ``experiments.config.loader`` owns semantic admission
  - Construct models or losses. Caller-selected learning factories own construction
  - Parse CLI arguments. ``experiments.cli`` owns command boundaries
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

from src import common, datasets, domain, experiments
from src.learning.metrics import learning_metrics as metric_impl

from . import learning_training_checkpoint as checkpoints
from . import learning_training_mirror as mirroring
from .learning_training_adapter import UnitLosses
from .learning_training_budget import TrainingBudget

if TYPE_CHECKING:
    from torch.optim.optimizer import Optimizer
    from torch.optim.swa_utils import AveragedModel
    from torch.utils.data import DataLoader

    from .learning_training_adapter import UnitLossTask
    from .learning_training_optim import LearningRateSchedule

TensorBatch = dict[str, torch.Tensor]
_TRANSIENT_VIEW_RANK = 5
LAST_CHECKPOINT_INTERVAL_SECONDS = 30 * 60  # bounds training lost to a crash; a multi-GB full-state write per event costs more
EventCallback = Callable[[int, dict[str, float]], None]
# The epoch in progress, the training values of an event that ends an epoch, the complete values of a validating event, and whether
# every record so far must be durable when the callback returns.
EpochStateCallback = Callable[[int, dict[str, float] | None, dict[str, float] | None, bool], None]
# Every evaluation reports its cases with a non-finite prediction; one of them leaves the evaluation without metric values.
NONFINITE_CASES_KEY = "nonfinite_cases"


@dataclass(frozen=True, slots=True)
class TrainingPart:
    """
    Describe one part of a training: what it trains on and at which rates, over which committed work of the budget.

    A steady training is one normal part. A drying training starts with its teacher-forced normal part and, with a rollout
    part, goes on self-fed from ``budget.switch`` to the budget end. ``start`` and ``end`` are committed work in the budget's
    unit; ``scheduler`` anneals over the part alone, ``None`` keeps the optimizer's rate.
    """

    name: checkpoints.PartName
    start: int
    end: int
    loader: DataLoader
    scheduler: LearningRateSchedule | None = None

    @property
    def sampler(self) -> datasets.runtime.units.UnitSampler:
        """Return the resumable unit sampler that drives the part's update groups."""
        return train_unit_sampler(self.loader)

    def set_rate(self, budget: TrainingBudget) -> None:
        """Set the optimizer to the schedule's rate of the part's committed fraction."""
        if self.scheduler is not None:
            self.scheduler.advance((budget.spent - self.start) / (self.end - self.start))


@dataclass(slots=True)
class AttemptWork:
    """
    Carry one ``train_loop`` invocation's committed work to its caller, also when it ends with an exception.

    Each record holds the ``training_work`` counts and the budget's committed optimisation
    ``train_seconds``. ``at_start`` is the work the invocation restored (zero for a fresh
    run); ``durable`` is the work a continuation restores: that of the newest ``last``
    checkpoint, or, for an Optuna trial, which never resumes, that of its latest event. Both
    stay ``None`` until training starts. Groups after ``durable`` are computed but not
    committed: a resume trains them again.
    """

    at_start: dict[str, Any] | None = None
    durable: dict[str, Any] | None = None


def attempt_precision(model: nn.Module) -> dict[str, Any]:
    """Return the numerics an attempt trains with: parameter dtypes, autocast (never used: ``None``), the TF32 flags and cuDNN autotuning."""
    dtypes = sorted({str(parameter.dtype).removeprefix("torch.") for parameter in model.parameters()})
    return {
        "parameter_dtypes": dtypes,
        "autocast_dtype": None,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_autotune": bool(torch.backends.cudnn.benchmark),
    }


def validation_eligible(metrics: Mapping[str, float], objective_id: str) -> bool:
    """
    Return whether one validation makes its checkpoint eligible, the same rule for every task and part.

    Eligible means complete and finite: every case's autonomous trajectory is finite to its end
    and the objective is finite. Physical validity is a diagnostic, never a criterion, and
    no value over a valid prefix or over only the finite cases is ever selected.
    """
    return metrics[NONFINITE_CASES_KEY] == 0 and math.isfinite(float(metrics[objective_id]))


def train_unit_sampler(train_loader: Any) -> datasets.runtime.units.UnitSampler:
    """Return the resumable unit sampler that drives a training loader's update groups."""
    sampler = getattr(train_loader, "batch_sampler", None)
    if not isinstance(sampler, datasets.runtime.units.UnitSampler):
        msg = "Training requires a DataLoader driven by a UnitSampler, the one sampler of every task and part."
        raise TypeError(msg)
    return sampler


def unit_evidence(sampler: datasets.runtime.units.UnitSampler) -> dict[str, Any]:
    """Return the unit kind, Train units, Train and seen cases and k of the part whose sampler is given."""
    return {
        "unit_kind": sampler.unit_kind,
        "train_units": sampler.size,
        "train_cases": sampler.case_count,
        "seen_cases": sampler.seen_cases,
        "units_per_update": sampler.units_per_update,
    }


class _SteadyUnits:
    """Compute the steady task's unit losses: one case per unit, standardized by the Train scaling."""

    def __init__(self, scaling: Any | None, device: torch.device) -> None:
        """Bind the Train scaling and the device that receive every microbatch."""
        self.scaling = scaling
        self.device = device
        self.group: datasets.runtime.units.UnitGroup | None = None

    def begin_group(self, group: datasets.runtime.units.UnitGroup, *, self_fed: bool) -> None:
        """Keep the group, whose marked units are mirrored; steady units draw nothing per group and have no rollout part."""
        del self_fed
        self.group = group

    def unit_losses(self, model: nn.Module, raw_batch: Any, loss: nn.Module, *, positions: tuple[int, ...]) -> Iterator[UnitLosses]:
        """Yield every case's loss of one microbatch from one forward pass on the cases' grid, the marked cases mirrored left to right."""
        spacing_factor = 1.0 if self.group is None else self.group.spacing_factor(positions)
        mirrored = [] if self.group is None else self.group.mirrored_rows(positions)
        if mirrored:
            task = domain.tasks.registry.get_task("steady_flow")
            physical = _move_batch_to_device(raw_batch, self.device)
            raw_batch = {
                "x": mirroring.mirror_rows(physical["x"], mirrored, fields=task.input_names),
                "y": mirroring.mirror_rows(physical["y"], mirrored, fields=task.output_names),
            }
        batch = _prepare_batch(raw_batch, self.device, self.scaling, training=True)
        units = _training_batch_size(batch)
        if units != len(positions):
            msg = "A steady microbatch must hold exactly the cases its update group assigned to it."
            raise ValueError(msg)
        components = loss.unit_components(
            model(batch["x"]), x=batch["x"], y=batch["y"], reference=batch.get("reference"), spacing_factor=spacing_factor
        )
        yield UnitLosses(components=dict(components), supervised_transitions=units, forward_transitions=units)


class PhysicsMonitorEvaluationError(RuntimeError):
    """Identify a failure owned by bounded scientific physics evaluation."""


def _synchronize_device(device: torch.device) -> None:
    """Synchronize CUDA only where wall-clock phase timing requires it."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _loader_case_count(loader: Any) -> int:
    """Return the concrete loader membership size when available."""
    dataset = getattr(loader, "dataset", None)
    if dataset is None:
        return 0
    try:
        return len(dataset)
    except TypeError:
        return 0


@contextmanager
def _training_phase(name: str, completed_epoch: int) -> Iterator[None]:
    """Annotate failures with the active completed-epoch lifecycle phase."""
    try:
        yield
    except BaseException as error:
        with suppress(Exception):
            error.training_phase = name  # type: ignore[attr-defined]
            error.completed_epoch = completed_epoch  # type: ignore[attr-defined]
        raise


def _move_batch_to_device(batch: Any, device: torch.device) -> TensorBatch:
    """Move an existing dataset batch to the target device."""
    if not isinstance(batch, dict):
        msg = f"Expected dataloader batch to be a dict, got: {type(batch).__name__}"
        raise TypeError(msg)

    tensor_batch = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
    if "x" not in tensor_batch or "y" not in tensor_batch:
        msg = "Training batches must contain tensor keys 'x' and 'y'."
        raise KeyError(msg)
    return tensor_batch


def _case_membership(raw_batch: Any, *, key: str, metrics: Iterable[Any]) -> metric_impl.CaseMembership | None:
    """Return the case membership of one loader batch when a metric aggregates over cases."""
    if not any(getattr(metric, "requires_cases", False) for metric in metrics):
        return None
    metadata = raw_batch.get(key) if isinstance(raw_batch, Mapping) else None
    if not isinstance(metadata, Mapping):
        msg = f"Case-aggregated evaluation metrics require the batch's {key!r} metadata mapping."
        raise TypeError(msg)
    return metric_impl.CaseMembership.from_metadata(metadata)


def _prepare_batch(
    raw_batch: Any,
    device: torch.device,
    scaling: Any | None,
    *,
    training: bool,
) -> TensorBatch:
    """
    Move one raw batch to the device and standardize it with the Train scaling when one is given.

    Model inputs are always standardized; targets are standardized for training
    and stay physical for evaluation. The final batch contains tensor ``x`` and ``y`` keys on the device and,
    with a scaling, the per-case ``reference`` derived once from the physical inputs,
    which every later encode or decode of the batch takes.
    """
    batch = _move_batch_to_device(raw_batch, device)
    if scaling is None:
        return batch
    reference = scaling.state_reference(batch["x"])
    batch["reference"] = reference
    batch["x"] = scaling.encode_inputs(batch["x"], reference=reference)
    if training:
        batch["y"] = scaling.encode_state(batch["y"], reference=reference)
    return batch


def _training_batch_size(batch: TensorBatch) -> int:
    """Return the unambiguous positive sample dimension of one prepared batch."""
    x = batch["x"]
    y = batch["y"]
    if x.ndim == 0 or y.ndim == 0:
        msg = "Training batch tensors must expose a leading sample dimension."
        raise ValueError(msg)
    x_samples = int(x.shape[0])
    y_samples = int(y.shape[0])
    if x_samples != y_samples:
        msg = f"Training batch sample dimensions disagree: x={x_samples}, y={y_samples}."
        raise ValueError(msg)
    if y_samples <= 0:
        msg = "Training batches must contain at least one sample."
        raise ValueError(msg)
    return y_samples


def _require_unit_losses(share: Any, *, units: int) -> dict[str, torch.Tensor]:
    """Validate one task's per-unit loss shares before backward work begins."""
    if not isinstance(share, UnitLosses):
        msg = "A task must yield UnitLosses for every microbatch."
        raise TypeError(msg)
    components = share.components
    if not isinstance(components, Mapping) or "total" not in components:
        msg = "Unit loss components must contain total."
        raise TypeError(msg)
    for name, value in components.items():
        if not isinstance(value, torch.Tensor) or value.shape != (units,):
            msg = f"Unit loss component {name!r} must hold one value per microbatch unit ({units})."
            raise ValueError(msg)
        if not bool(torch.isfinite(value.detach()).all().item()):
            msg = f"Training loss component {name!r} is non-finite before backward: {value.detach()}."
            raise FloatingPointError(msg)
    counts = (share.supervised_transitions, share.forward_transitions)
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in counts):
        msg = "Unit loss work counts must be positive integers."
        raise ValueError(msg)
    return dict(components)


def _microbatches(loader: Iterable[Any]) -> Generator[Any]:
    """Yield the loader's microbatches, which must not end inside an update group; closing ends the loader's read-ahead."""
    yield from loader
    msg = "Training loader ended inside an update group."
    raise RuntimeError(msg)


def _backward_microbatch(
    model: nn.Module,
    raw_batch: Any,
    loss_fn: nn.Module,
    task: UnitLossTask,
    group: datasets.runtime.units.UnitGroup,
    *,
    positions: tuple[int, ...],
    units_per_update: int,
    components: dict[str, list[torch.Tensor]],
) -> tuple[int, int]:
    """
    Accumulate one memory microbatch's weighted unit-loss gradients and return its supervised and forward transitions.

    Each unit's loss share is multiplied by its weight and divided by ``units_per_update`` before backward, also where the
    group holds more units or fewer, so a unit counts the same in every update; the detached weighted components are
    appended to ``components``.
    """
    supervised = forward = 0
    for share in task.unit_losses(model, raw_batch, loss_fn, positions=positions):
        unit_components = _require_unit_losses(share, units=len(positions))
        total = unit_components["total"]
        weights = torch.tensor([group.weights[position] for position in positions], dtype=total.dtype, device=total.device)
        weighted = {name: (weights * value).sum() for name, value in unit_components.items()}
        (weighted["total"] / units_per_update).backward()
        for name, value in weighted.items():
            components.setdefault(name, []).append(value.detach())
        supervised += share.supervised_transitions
        forward += share.forward_transitions
    return supervised, forward


def _require_finite_gradients(model: nn.Module) -> None:
    """Refuse a non-finite accumulated gradient, reduced on the device to one flag that the host reads once per update."""
    # The batched norm of clip_grad_norm_ takes every tensor at once, a complex spectral gradient by its real view, because a GPU
    # batches real tensors only. The largest magnitude keeps NaN and infinity and, unlike a sum of squares, never overflows.
    gradients = [torch.view_as_real(grad) if grad.is_complex() else grad for parameter in model.parameters() if (grad := parameter.grad) is not None]
    norms = torch._foreach_norm(gradients, math.inf) if gradients else ()  # noqa: SLF001  # pyright: ignore[reportPrivateImportUsage] -- torch 2.4 has no public get_total_norm
    if norms and not bool(torch.isfinite(torch.stack(norms)).all().item()):
        msg = "Accumulated gradients are non-finite before the optimizer step."
        raise FloatingPointError(msg)


def _set_group_warmup(loss_fn: nn.Module, budget: TrainingBudget) -> dict[str, Any] | None:
    """Set a loss warm-up to the committed budget fraction for the next group; return the loss state before it, or ``None`` without one."""
    set_progress = getattr(loss_fn, "set_progress", None)
    if not callable(set_progress):
        return None
    committed = copy.deepcopy(loss_fn.state_dict())
    set_progress(budget.progress)
    return committed


def train_update_groups(
    model: nn.Module,
    part: TrainingPart,
    optimizer: Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    task: UnitLossTask,
    *,
    budget: TrainingBudget,
    adapter: Any | None = None,
    weight_average: AveragedModel | None = None,
) -> dict[str, Any]:
    """
    Train the current epoch's uncommitted update groups up to the next training event.

    Every group of the part's unit sampler is one optimizer update: the group's
    units, their weights and the task's random draws are fixed, then its memory
    microbatches are loaded, and
    each unit's loss share is multiplied by its weight and divided by ``units_per_update`` before backward,
    so the microbatch split changes only rounding. After the step the sampler commits the
    group, the budget records its units, supervised transitions and optimisation seconds and the schedule sets the rate
    of the part's new committed fraction.
    Training stops after the group that reaches a validation point or ends the
    part, to whose remaining work the sampler cuts it, or at the epoch end.

    Parameters
    ----------
    model : torch.nn.Module
        Model mutated through training-mode forward/backward updates.
    part : TrainingPart
        The part in training: its loader, whose sampler's current epoch has begun, and its schedule, which the caller set
        for the progress at entry.
    optimizer : Optimizer
        Optimizer stepped once per update group.
    loss_fn : torch.nn.Module
        Semantic composition exposing ``unit_components``.
    device : torch.device
        Concrete device of the model.
    task : UnitLossTask
        Task part of the update: the transient adapter, or the steady case losses.
    budget : TrainingBudget
        The training budget; it must neither be complete nor have a due validation point.
    adapter : Any | None, optional
        Transient adapter, which a divergence returns to its last committed group.
    weight_average : torch.optim.swa_utils.AveragedModel | None, optional
        Exponential average of ``model``, updated after every optimizer step inside the clock of its group.

    Returns
    -------
    dict[str, Any]
        Telemetry of the trained groups: unit-weighted mean loss components, per-update unit,
        distinct-case and supervised-transition means, and the
        internal ``optimizer_steps``, ``gradient_predictions``, ``forward_transitions``, ``units`` and
        ``update_distinct_cases`` counts the checkpoint lifecycle consumes, the internal ``group_losses``, the mean
        loss of every committed group in order, and the internal ``divergence``: ``None``, or the message of the
        non-finite loss, training prediction or gradient that stopped the stretch before its group's step
        (the loss and per-update keys are then absent when no group was committed). A steady case is one
        gradient prediction, a transient supervised transition is one.

    Raises
    ------
    RuntimeError
        If no group is uncommitted, the budget has no room or a validation is due, the
        loader ends inside a group, or physics component telemetry is incomplete.

    Notes
    -----
    The optimisation clock of a group is synchronised wall time from before the task fixes the
    group to after the optimizer step, minus the loader waits; the device is synchronised
    before every wait, so queued device work is never counted as waiting. The schedule
    advance and the conversion of the loss telemetry to Python numbers follow the clock.
    Validation, checkpoints and logging happen outside this function and outside the clock.

    """
    if budget.complete or budget.validation_due:
        msg = "Training groups need an incomplete budget without a due validation point."
        raise RuntimeError(msg)
    sampler = part.sampler
    # The work left ends the part's last group exactly; a steady case counts as one transition of the sampler.
    groups = sampler.groups(part.end - budget.spent)
    if not groups:
        msg = "Training epoch has no uncommitted update group."
        raise RuntimeError(msg)
    model.train()
    sums: dict[str, float] = {}
    units = microbatches = optimizer_steps = supervised = forwarded = distinct_cases = 0
    divergence: str | None = None
    group_losses: list[float] = []
    _synchronize_device(device)
    started = time.perf_counter()
    optimizer.zero_grad()
    with closing(_microbatches(part.loader)) as batches:
        for group in groups:
            committed_loss_state = _set_group_warmup(loss_fn, budget)
            committed_adapter_state = None if adapter is None else adapter.state_dict()
            _synchronize_device(device)
            group_started = time.perf_counter()
            loader_wait = 0.0
            # Detached device tensors: converting them to Python numbers waits for the device, so it happens after the clock.
            group_components: dict[str, list[torch.Tensor]] = {}
            group_supervised = group_forward = 0
            try:
                task.begin_group(group, self_fed=part.name == "rollout")
                for positions in group.microbatches:
                    _synchronize_device(device)
                    waiting = time.perf_counter()
                    raw_batch = next(batches)
                    loader_wait += time.perf_counter() - waiting
                    microbatch_supervised, microbatch_forward = _backward_microbatch(
                        model,
                        raw_batch,
                        loss_fn,
                        task,
                        group,
                        positions=positions,
                        units_per_update=sampler.units_per_update,
                        components=group_components,
                    )
                    group_supervised += microbatch_supervised
                    group_forward += microbatch_forward
                _require_finite_gradients(model)
                optimizer.step()
                if weight_average is not None:
                    weight_average.update_parameters(model)
                optimizer.zero_grad()
                _synchronize_device(device)
            except FloatingPointError as error:
                # Divergence: a non-finite loss, training prediction or gradient ends the training before this group's step;
                # the faulty update is neither applied nor skipped over.
                optimizer.zero_grad()
                # The failed group never committed, so the loss keeps the warm-up position of the last committed group, and the
                # adapter its noise stream, from which the failed group had already drawn.
                if committed_loss_state is not None:
                    loss_fn.load_state_dict(committed_loss_state)
                if adapter is not None:
                    adapter.load_state_dict(committed_adapter_state)
                divergence = str(error)
                break
            microbatches += len(group.microbatches)
            group_wall = time.perf_counter() - group_started
            sampler.advance(group)
            budget.record_group(units=group.size, supervised_transitions=group_supervised, train_seconds=max(0.0, group_wall - loader_wait))
            # The optimizer always holds η(p) of the committed progress: the next group trains with it, and
            # a checkpoint or validation after this group records it.
            part.set_rate(budget)
            shares = {name: torch.stack(values).tolist() for name, values in group_components.items()}
            group_losses.append(sum(shares["total"]) / group.size)
            for name, values in shares.items():
                for value in values:
                    sums[name] = sums.get(name, 0.0) + value
            optimizer_steps += 1
            units += group.size
            supervised += group_supervised
            forwarded += group_forward
            distinct_cases += group.distinct_cases
            if budget.complete or budget.validation_due:
                break
    _synchronize_device(device)
    duration = time.perf_counter() - started
    if not math.isfinite(duration) or duration <= 0.0:
        msg = f"Training phase has invalid duration {duration}."
        raise RuntimeError(msg)
    result: dict[str, Any] = {
        "train/updates": float(optimizer_steps),
        "train/microbatches": float(microbatches),
        "train/forward_transitions": float(forwarded),
        "divergence": divergence,
        "group_losses": group_losses,
        "system/train_duration_seconds": duration,
        "system/train_samples_per_second": units / duration,
        "optimizer_steps": float(optimizer_steps),
        "gradient_predictions": float(supervised),
        "forward_transitions": float(forwarded),
        "units": float(units),
        "update_distinct_cases": float(distinct_cases),
    }
    if not optimizer_steps:
        # Only a divergence in this stretch's first group leaves no committed group to describe.
        return result
    averaged = {name: value / units for name, value in sums.items()}
    result.update(
        {
            "train/loss_total": averaged["total"],
            "train/loss_data": averaged.get("data", averaged["total"]),
            "train/units_per_update": units / optimizer_steps,
            "train/distinct_cases_per_update": distinct_cases / optimizer_steps,
            "train/supervised_transitions_per_update": supervised / optimizer_steps,
        }
    )
    result.update({f"train/loss_{name}": value for name, value in averaged.items()})
    if bool(getattr(loss_fn, "physics_enabled", False)):
        terms = cast("tuple[str, ...]", loss_fn.physics_terms)
        missing = sorted(set(terms).difference(averaged))
        if missing:
            msg = f"Physics-informed epoch aggregation is missing component(s): {missing}."
            raise RuntimeError(msg)
        result.update({f"physics/train/loss_{term}": averaged[term] for term in terms})
        telemetry_state = getattr(loss_fn, "telemetry_state", None)
        if not callable(telemetry_state):
            msg = "Physics-informed loss does not expose applied weight telemetry."
            raise RuntimeError(msg)
        telemetry = cast("Mapping[str, float]", telemetry_state())
        for term in terms:
            result[f"physics/train/{term}_weight"] = float(telemetry[f"weight_{term}"])
    return result


def _finite_physics_monitor_scalar(name: str, value: torch.Tensor) -> float:
    """Return one finite detached diagnostic scalar or reject it scientifically."""
    scalar = float(value.detach().item())
    if not math.isfinite(scalar):
        msg = f"Physics monitor {name!r} is non-finite: {scalar}."
        raise FloatingPointError(msg)
    return scalar


def evaluate_physics_monitor(
    model: nn.Module,
    eval_loader: Iterable[Any],
    loss_fn: nn.Module,
    device: torch.device,
    scaling: Any,
    *,
    max_cases: int,
) -> dict[str, float]:
    """
    Evaluate bounded deterministic physics monitors on the saved eval prefix.

    The caller persists the exact prefix membership. This function consumes no
    more than ``max_cases`` in loader order, reuses the semantic loss's domain
    physics evaluator and the Train scaling, and produces no artifact files.

    Parameters
    ----------
    model : torch.nn.Module
        Trained model evaluated temporarily in evaluation mode.
    eval_loader : Iterable[Any]
        Deterministic saved-evaluation membership in source order.
    loss_fn : torch.nn.Module
        Semantic loss exposing ``compute_physics_diagnostics``.
    device : torch.device
        Concrete device for bounded inference.
    scaling : Any
        Train scaling that standardizes the inputs and restores physical predictions.
    max_cases : int
        Positive upper bound on prefix samples, not batches.

    Returns
    -------
    dict[str, float]
        Sample-weighted dimensionless momentum, flux-balance, and boundary means.

    Raises
    ------
    TypeError
        If batches or the diagnostic interface violate their contracts.
    ValueError
        If ``max_cases`` is not a positive exact integer.
    PhysicsMonitorEvaluationError
        If model prediction, physics diagnostics, or finite-value validation fails.
        The originating exception is retained as the direct cause.
    RuntimeError
        If the selected membership produces no samples.

    Notes
    -----
    The model's incoming training/evaluation state is restored even on failure.

    """
    if isinstance(max_cases, bool) or not isinstance(max_cases, int) or max_cases <= 0:
        msg = f"max_cases must be a positive integer, got {max_cases!r}."
        raise ValueError(msg)
    compute = getattr(loss_fn, "compute_physics_diagnostics", None)
    if not callable(compute):
        msg = "Physics monitoring requires the semantic physics diagnostic adapter."
        raise TypeError(msg)

    totals = {
        "physics/id/momentum_residual_mse": 0.0,
        "physics/id/flux_balance_mse": 0.0,
        "physics/id/pressure_boundary_mse": 0.0,
    }
    sample_count = 0
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for raw_batch in eval_loader:
                if not isinstance(raw_batch, Mapping):
                    msg = f"Expected monitor batch mapping, got {type(raw_batch).__name__}."
                    raise TypeError(msg)
                remaining = max_cases - sample_count
                if remaining <= 0:
                    break
                raw_y = raw_batch.get("y")
                raw_x = raw_batch.get("x")
                if not isinstance(raw_x, torch.Tensor) or not isinstance(raw_y, torch.Tensor):
                    msg = "Monitor batches must contain tensor keys 'x' and 'y'."
                    raise TypeError(msg)
                take = min(remaining, int(raw_y.shape[0]))
                batch = _prepare_batch(
                    {"x": raw_x[:take], "y": raw_y[:take]},
                    device,
                    scaling,
                    training=False,
                )
                try:
                    pred = model(batch["x"])
                    diagnostics = cast("Any", compute(pred, x=batch["x"], reference=batch.get("reference")))
                    values = {
                        "physics/id/momentum_residual_mse": diagnostics.momentum_mse,
                        "physics/id/flux_balance_mse": diagnostics.continuity_mse,
                        "physics/id/pressure_boundary_mse": diagnostics.boundary_mse,
                    }
                    for name, value in values.items():
                        totals[name] += _finite_physics_monitor_scalar(name, value) * take
                except Exception as error:
                    msg = f"Bounded physics-monitor scientific evaluation failed after model-input preparation: {type(error).__name__}: {error}"
                    raise PhysicsMonitorEvaluationError(msg) from error
                sample_count += take
    finally:
        model.train(was_training)

    if sample_count == 0:
        msg = "Physics monitor evaluation membership produced no samples."
        raise RuntimeError(msg)
    return {name: value / sample_count for name, value in totals.items()}


def eval_one_epoch(
    model: nn.Module,
    eval_loader: Iterable[Any],
    eval_metrics: dict[str, Any],
    device: torch.device,
    scaling: Any | None = None,
    adapter: Any | None = None,
    *,
    bound_cases: dict[str, dict[str, float]] | None = None,
    time_steps_h: tuple[float, ...] | None = None,
) -> dict[str, float]:
    """
    Execute evaluation on physical tensors with dataset accumulation.

    Evaluation preprocessing standardizes model inputs while preserving physical
    targets. This function derives physical predictions once by the inverse of
    the Train state scale. Metrics accumulate sufficient statistics and finalize
    only after the loader.

    Parameters
    ----------
    model : torch.nn.Module
        Model evaluated without gradients.
    eval_loader : Iterable[Any]
        Loader providing task ``x`` and ``y`` batches.
    eval_metrics : dict[str, Any]
        Metric-ID keyed physical-space dataset accumulators.
    device : torch.device
        Concrete device receiving prepared batches.
    scaling : Any | None, optional
        Train scaling that decodes the physical predictions; without one (a synthetic task) the model predicts them.

    adapter : Any | None, optional
        Task-owned batch and continuation-state adapter; mutually exclusive with scaling where accepted.
    bound_cases : dict[str, dict[str, float]] | None, optional
        Mutated in place by the adapter evaluation: state channel to simulation
        case id to the hours of that case's first physical-bound violation, for
        violating cases only. Expected empty on entry; steady evaluation leaves it untouched.
    time_steps_h : tuple[float, ...] | None, optional
        The run's configured model steps ``data.time_steps_h``, given exactly with an adapter: its
        validation must hold exactly these steps, and each value is the mean over them.

    Returns
    -------
    dict[str, float]
        One finalized dataset value per configured metric ID.

    Raises
    ------
    ValueError
        If metric IDs or tensor views are inconsistent, the model steps are given without an adapter or
        missing with one, or the validation does not hold exactly the configured steps.

    Notes
    -----
    Dataset accumulators are reset at entry and finalized once after all batches.
    No batch-level metric means are averaged.

    """
    if (adapter is None) != (time_steps_h is None):
        msg = "The run's model steps data.time_steps_h are given exactly with an adapter evaluation, which must hold exactly them."
        raise ValueError(msg)
    if adapter is not None:
        if scaling is not None:
            msg = "Adapter evaluation and a loop scaling are mutually exclusive."
            raise ValueError(msg)
        return _eval_adapter_one_epoch(model, eval_loader, eval_metrics, device, adapter, bound_cases=bound_cases, time_steps_h=time_steps_h)
    model.eval()
    for metric_id, metric in eval_metrics.items():
        if getattr(metric, "id", metric_id) != metric_id:
            msg = f"Evaluation metric key {metric_id!r} does not match its resolved id."
            raise ValueError(msg)
        metric.reset()

    nonfinite_cases = 0
    with torch.no_grad():
        for batch_index, raw_batch in enumerate(eval_loader):
            cases = _case_membership(raw_batch, key="meta", metrics=eval_metrics.values())
            batch = _prepare_batch(raw_batch, device, scaling, training=False)
            pred_normalized = model(batch["x"])
            # A finite normalized prediction can still overflow on decoding; either view makes the case non-finite.
            pred_physical = pred_normalized if scaling is None else scaling.decode_state(pred_normalized, reference=batch["reference"])
            finite = pred_normalized.flatten(1).isfinite().all(1) & pred_physical.flatten(1).isfinite().all(1)
            nonfinite_cases += int((~finite).sum().item())
            if nonfinite_cases:
                # An incomplete validation reports no metric value, so the remaining batches are only counted.
                continue
            for metric in eval_metrics.values():
                metric.update(
                    pred_physical,
                    batch["y"],
                    batch_index=batch_index,
                    **({"cases": cases} if getattr(metric, "requires_cases", False) else {}),
                )

    if nonfinite_cases:
        return {NONFINITE_CASES_KEY: float(nonfinite_cases)}
    return {**metric_impl.finalize_metrics(eval_metrics), NONFINITE_CASES_KEY: 0.0}


def _add_case_moisture(
    moisture: dict[str, tuple[str, float, float, int]],
    prediction: torch.Tensor,
    target: torch.Tensor,
    f_surf: torch.Tensor,
    cases: metric_impl.CaseMembership | None,
) -> None:
    """Add the grain-moisture errors of ``[N,4,Y,X]`` states to ``moisture``: per case its material, absolute and squared sums and count."""
    if cases is None:
        msg = "Grain-moisture validation is reduced per case and requires the batch's case membership."
        raise ValueError(msg)
    fraction = f_surf.view(-1, 1, 1).expand(-1, *prediction.shape[-2:])
    # float64 like the official metrics, so finite predictions cannot overflow the telemetry.
    predicted_w, target_w = (metric_impl.compute_grain_moisture(view[:, 2], view[:, 3], fraction).double() for view in (prediction, target))
    difference = (predicted_w - target_w).flatten(1)
    sums = zip(cases.case_ids, cases.materials, difference.abs().sum(1).tolist(), difference.square().sum(1).tolist(), strict=True)
    for case_id, material, absolute, squared in sums:
        _material, case_absolute, case_squared, case_count = moisture.get(case_id, (material, 0.0, 0.0, 0))
        moisture[case_id] = (material, case_absolute + absolute, case_squared + squared, case_count + difference.shape[1])


def _case_moisture_metrics(moisture: Mapping[str, tuple[str, float, float, int]]) -> dict[str, float]:
    """Return the grain-moisture MAE and RMSE: each case's mean, then equal over cases and materials like the artifacts."""
    if not moisture:
        return {}
    mae = metric_impl.material_case_mean((material, absolute / count if count else None) for material, absolute, _, count in moisture.values())
    mse = metric_impl.material_case_mean((material, squared / count if count else None) for material, _, squared, count in moisture.values())
    if mae is None or mse is None:
        return {}
    return {"physical/w_gr_mae": mae, "physical/w_gr_rmse": math.sqrt(mse)}


def _collect_bound_cases(
    bound_cases: dict[str, dict[str, float]],
    channels: dict[str, None],
    violations: Mapping[str, tuple[float | None, ...]],
    raw_batch: Any,
    cases: metric_impl.CaseMembership | None,
) -> None:
    """Add one batch's per-row first-violation hours to ``bound_cases`` under the rows' case ids, which are read only for a violating row."""
    case_ids: tuple[str, ...] | None = None
    for channel, hours_by_row in violations.items():
        channels.setdefault(channel)
        for row, hours in enumerate(hours_by_row):
            if hours is None:
                continue
            if case_ids is None:
                case_ids = (cases or metric_impl.CaseMembership.from_metadata(raw_batch["metadata"])).case_ids
            per_case = bound_cases.setdefault(channel, {})
            per_case[case_ids[row]] = min(hours, per_case.get(case_ids[row], math.inf))


@dataclass(frozen=True, slots=True)
class _StepEvaluation:
    """Hold the validation metrics and per-case grain-moisture sums of the rows of one model step."""

    metrics: dict[str, Any]
    # Per case: material and the summed absolute and squared grain-moisture errors over its valid elements, and their count.
    moisture: dict[str, tuple[str, float, float, int]]

    def values(self) -> dict[str, float]:
        """Return this step's metric values and its moisture telemetry."""
        return {**metric_impl.finalize_metrics(self.metrics), **_case_moisture_metrics(self.moisture)}


def _row_steps(views: Any, rows: int, configured: tuple[float, ...] | None) -> tuple[float | None, ...]:
    """
    Return each row's model step in hours, or ``None`` for every row of a task whose views carry none.

    With the run's ``configured`` steps every row must carry one of them within the time tolerance and gets that
    configured value, so the rows of one step share one key whatever the rounding of their reported step.
    """
    steps = views.time_steps_h
    if steps is None and configured is None:
        return (None,) * rows
    if steps is None or len(steps) != rows or not all(isinstance(step, float) and math.isfinite(step) and step > 0.0 for step in steps):
        msg = "Adapter evaluation views must carry one positive finite model step in hours per batch row."
        raise ValueError(msg)
    if configured is None:
        return tuple(steps)
    matched = []
    for step in steps:
        candidates = [value for value in configured if abs(step - value) <= domain.time_axis.TIME_TOLERANCE_H]
        if len(candidates) != 1:
            msg = f"Validation holds an item at the model step {step} h, which is not one of the run's data.time_steps_h {list(configured)}."
            raise ValueError(msg)
        matched.append(candidates[0])
    return tuple(matched)


def _update_step(
    group: _StepEvaluation,
    views: Any,
    cases: metric_impl.CaseMembership | None,
    selected: torch.Tensor,
    *,
    batch_index: int,
) -> None:
    """Add the transitions ``selected`` ``[B,L]`` of one batch to one model step's metrics and grain-moisture sums."""
    prediction, target = views.physical_prediction[selected], views.physical_target[selected]
    states = None if cases is None else cases.repeat(selected.sum(1).tolist())
    if views.f_surf is not None:
        _add_case_moisture(group.moisture, prediction, target, views.f_surf[selected], states)
    # Every metric that aggregates over cases reads its fields from the one set of error sums.
    shared = None if states is None else metric_impl.ViewStatistics(prediction, target, batch_index=batch_index)
    for metric in group.metrics.values():
        by_case = {"cases": states, "statistics": shared} if getattr(metric, "requires_cases", False) else {}
        metric.update(prediction, target, batch_index=batch_index, **by_case)


def _mean_over_steps(per_step: Mapping[float | None, Mapping[str, float]]) -> dict[str, float]:
    """Return every value that each model step reports as its mean over the steps, an equal weight per step."""
    ordered = [per_step[step] for step in sorted(per_step, key=lambda step: -1.0 if step is None else step)]
    return {key: math.fsum(values[key] for values in ordered) / len(ordered) for key in ordered[0] if all(key in values for values in ordered)}


def _validation_steps(config: Mapping[str, Any], adapter: Any | None) -> tuple[float, ...] | None:
    """Return the configured model steps an adapter validation must hold exactly; a run without an adapter has none."""
    return None if adapter is None else tuple(float(step) for step in config["data"]["time_steps_h"])


def _eval_adapter_one_epoch(
    model: nn.Module,
    eval_loader: Iterable[Any],
    eval_metrics: dict[str, Any],
    device: torch.device,
    adapter: Any,
    *,
    bound_cases: dict[str, dict[str, float]] | None = None,
    time_steps_h: tuple[float, ...] | None = None,
) -> dict[str, float]:
    """
    Accumulate adapter-provided BLCHW views through resolved metric objects; ``bound_cases``, when given, receives the per-case bound evidence.

    Only the transitions that ``valid_mask`` marks enter a value, so shorter trajectories may be padded to a common length.
    Rows are accumulated per model step of the views, and each reported value is the mean over the steps of that step's
    value, each already equal over cases and materials. With one step the value is that step's value; the given metric
    objects accumulate the first step met and fresh copies accumulate any further step. With the run's configured
    ``time_steps_h`` the validation must hold exactly these steps: a row at another step or a configured step without
    a row is refused, so the selection objective is never a mean over a subset of the run's steps.
    """
    if bound_cases is None:
        bound_cases = {}
    model.eval()
    for metric_id, metric in eval_metrics.items():
        if getattr(metric, "id", metric_id) != metric_id:
            msg = f"Evaluation metric key {metric_id!r} does not match its resolved id."
            raise ValueError(msg)
        metric.reset()
    empty = copy.deepcopy(eval_metrics)
    steps: dict[float | None, _StepEvaluation] = {}
    # The model steps of every row, also of the batches an incomplete validation only counts.
    observed: dict[float | None, None] = {}
    nonfinite_cases = 0
    # The channels the adapter reports keep their counts at zero; ``bound_cases`` holds the violating cases only.
    bound_channels: dict[str, None] = {}
    clamped_cells: dict[str, int] = {}
    with torch.no_grad():
        for batch_index, raw_batch in enumerate(eval_loader):
            cases = _case_membership(raw_batch, key="metadata", metrics=eval_metrics.values())
            views = adapter.evaluation_step(model, adapter.prepare_batch(raw_batch, device=device))
            _collect_bound_cases(bound_cases, bound_channels, views.bound_violations, raw_batch, cases)
            for channel, cells in (views.clamped_cells or {}).items():
                clamped_cells[channel] = clamped_cells.get(channel, 0) + cells
            nonfinite_cases += int((~views.case_complete).sum().item())
            reference = views.physical_target
            if reference.ndim != _TRANSIENT_VIEW_RANK or views.physical_prediction.shape != reference.shape:
                msg = "Adapter evaluation views must be BLCHW tensors of one shape."
                raise ValueError(msg)
            row_steps = _row_steps(views, reference.shape[0], time_steps_h)
            observed.update(dict.fromkeys(row_steps))
            if nonfinite_cases:
                # An incomplete validation reports no metric value, so the remaining batches are only counted and checked.
                continue
            for step in dict.fromkeys(row_steps):
                if step not in steps:
                    if steps and (None in steps) != (step is None):
                        msg = "Adapter evaluation views must carry model steps for every batch or for none."
                        raise ValueError(msg)
                    steps[step] = _StepEvaluation(copy.deepcopy(empty) if steps else eval_metrics, {})
                of_step = torch.tensor([row_step == step for row_step in row_steps], device=reference.device)
                _update_step(steps[step], views, cases, views.valid_mask & of_step[:, None], batch_index=batch_index)
    missing = [step for step in time_steps_h or () if step not in observed]
    if missing:
        msg = (
            f"Validation holds no item at the configured model step(s) {missing} h of data.time_steps_h {list(time_steps_h or ())}; "
            "its selection objective is the mean over exactly the configured steps."
        )
        raise ValueError(msg)
    # Finite physical-bound violations are diagnostics of every validation, never a stop or a selection criterion.
    result: dict[str, float] = {NONFINITE_CASES_KEY: float(nonfinite_cases)}
    # The flat aggregates derive from the per-case evidence: per channel its violating cases and the earliest first violation.
    for channel in bound_channels:
        violating = bound_cases.get(channel, {})
        result[f"bounds/{channel}/violating_cases"] = float(len(violating))
        if violating:
            result[f"bounds/{channel}/first_violation_hours"] = min(violating.values())
    result.update({f"bounds/{channel}/clamped_cells": float(cells) for channel, cells in clamped_cells.items()})
    if nonfinite_cases:
        return result
    if not steps:
        steps[None] = _StepEvaluation(eval_metrics, {})
    result.update(_mean_over_steps({step: group.values() for step, group in steps.items()}))
    return result


@contextmanager
def _checkpoint_publication_timer(timing: dict[str, Any], device: torch.device) -> Iterator[None]:
    """Measure capture and publication, including a failed publication attempt."""
    _synchronize_device(device)
    started = time.monotonic()
    try:
        yield
    finally:
        _synchronize_device(device)
        timing["checkpoint_capture_and_publication_seconds"] += time.monotonic() - started
        timing["checkpoint_capture_and_publication_attempts"] += 1


def train_loop(  # noqa: C901, PLR0912, PLR0915
    config: dict[str, Any],
    device: torch.device,
    model: nn.Module,
    optimizer: Optimizer,
    parts: Sequence[TrainingPart],
    eval_loader: DataLoader,
    train_loss: nn.Module,
    eval_metrics: dict[str, Any],
    scaling: Any | None = None,
    save_dir: Path | str | None = None,
    resume_from: Mapping[str, Any] | None = None,
    event_callback: EventCallback | None = None,
    epoch_state_callback: EpochStateCallback | None = None,
    checkpoint_identity: Mapping[str, Any] | None = None,
    adapter: Any | None = None,
    operational_timing: dict[str, Any] | None = None,
    attempt_work: AttemptWork | None = None,
    budget: TrainingBudget | None = None,
    weight_average: AveragedModel | None = None,
) -> dict[str, Any]:
    """
    Train one run over its budget, validating at its budget points, with a bounded ``last`` cadence.

    Training runs epoch after epoch, part after part, until the budget is complete. An event ends
    every stretch of training: the group that reaches a validation point (also inside an
    epoch), the epoch end or the end of a part, to which the last group is cut and which ends the epoch. At a reached point
    the model is validated once and the bounded physics monitor runs on the validation prefix; points
    the same group also crossed are recorded as skipped in the budget.

    The rollout part starts from the run's own best checkpoint, which the validation at the end of the normal part closes:
    its weights, Adam moments and counters and loss state replace the current ones, unless it holds exactly these, and a
    weight average then starts anew. Budget and generators go on. Without an eligible point so far training goes on from the
    current state. A ``last`` written before the first rollout group records the switch, so a resume never repeats it; a
    stop before that ``last`` repeats it with the same result.

    ``last_checkpoint.pt`` is also
    published at an event that (1) brought a new best, (2) ends the loop, (3) finds no
    ``last`` in the run directory yet (the first event of a run), or (4) comes at
    least ``LAST_CHECKPOINT_INTERVAL_SECONDS`` of monotonic time after this invocation's
    previous ``last`` (or its start). A new best's ``best_checkpoint.pt`` is
    written together with that ``last``: both files are written and flushed to
    temporary siblings first, then renamed back to back (best, then last), so a
    crash or failure before the renames keeps the previous consistent pair; only
    an end between the two renames, by a crash or a failed second rename, leaves
    best newer than last, which run admission refuses to resume. Every normal
    return therefore has a ``last`` for its terminal event.
    A crash loses the groups since the newest ``last``: resume continues from it at the
    committed group and trains them again.
    An Optuna trial (its config records ``run.layout.trial``) never resumes and so
    never writes a ``last``: a new best is published alone by a single rename, and
    the result reports no ``last_checkpoint_path`` and no ``next_epoch``.

    Parameters
    ----------
    config : dict[str, Any]
        Fully resolved runtime config retaining the requested device policy.
    device : torch.device
        Concrete indexed runtime device resolved at the service boundary.
    model, optimizer, eval_loader, train_loss, eval_metrics : Any
        Already constructed runtime components. Fresh-run seeding must occur
        before their construction; ``eval_loader`` holds the validation membership.
    parts : Sequence[TrainingPart]
        The normal part and, where the budget has a switch, the rollout part.
    scaling : Any | None, optional
        Admitted Train scaling of the run (steady); the transient adapter owns its own.
    save_dir : Path | str | None, optional
        Canonical run directory. Required for lifecycle execution.
    resume_from : Mapping[str, Any] | None, optional
        Last checkpoint the caller restored into these components (:func:`checkpoints.restore_checkpoint`);
        the loop continues its progress and sets its RNG states again right before the first group.
    event_callback : Callable | None, optional
        Callback invoked with the run's committed optimizer step after every event once its
        evidence is durable: a new best is published, the history of a validation is written, and
        ``last`` is published when a new best, the first event, the loop's end, or the
        interval calls for it (``checkpoint/last_published``). ``epoch`` names the epoch in
        progress; validation and physics values and ``validation/point`` are present only at a
        validation point.
    epoch_state_callback : Callable | None, optional
        Callback of either task, invoked once per event before that event's
        ``last_checkpoint.pt`` publication, with the epoch, the event's training values
        when it ends the epoch (also the end of a part or a divergence inside an epoch), its
        complete values when it validated, and whether all records so far must now be written: at a
        validation point, before a ``last`` and at the end of the loop. A ``last``
        therefore never counts a record that was not written
        (:func:`checkpoints.recorded_history_epochs` and its ``objective_history``).
        It owns the durable history, which resume reconciles to the restored checkpoint.
    checkpoint_identity : Mapping[str, Any] | None, optional
        Immutable task/config/dataset/split/objective identity.

    adapter : Any | None, optional
        Task-owned batch and continuation-state adapter; mutually exclusive with scaling where accepted.
    operational_timing : dict[str, Any] | None, optional
        Attempt-owned measurement sink retained even if checkpoint publication fails.
    attempt_work : AttemptWork | None, optional
        Attempt-owned sink of the committed work at the start and in the newest durable
        state, so the caller can publish it when the run ends with an exception.
    budget : TrainingBudget
        The training budget (required); a resume restores its committed state from ``last``.
    weight_average : torch.optim.swa_utils.AveragedModel | None, optional
        Exponential average of ``model`` (``training.weight_average``). Every validation point then evaluates the
        current and the averaged weights; its value and metrics are those of the better ones, which a new best
        checkpoint holds and names. A resume restores the average exactly.

    Returns
    -------
    dict[str, Any]
        Completed progress, best/last paths, finite objective, history, the
        run's cumulative ``training_work`` counts, its ``training_units`` and the terminal ``budget`` state.

    Raises
    ------
    ValueError
        If duration, objective, checkpoint identity, or finite-value contracts fail.

    """
    timing = operational_timing if operational_timing is not None else {}
    timing.setdefault("scope", "current_train_loop_invocation")
    timing.update(
        checkpoint_capture_and_publication_seconds=0.0,
        checkpoint_capture_and_publication_attempts=0,
        event_duration_scope=(
            "event_start_through_training_evaluation_best_capture_and_physics; excludes_epoch_state_checkpoint_writes_and_observers"
        ),
    )
    if save_dir is None:
        msg = "Canonical training requires save_dir for best and last checkpoints."
        raise ValueError(msg)
    run_dir = Path(save_dir)
    if not run_dir.is_dir():
        msg = f"Allocated run directory does not exist: {run_dir}"
        raise FileNotFoundError(msg)
    identity = dict(checkpoint_identity or {})
    if not identity:
        msg = "Canonical training requires a non-empty checkpoint_identity."
        raise ValueError(msg)
    if adapter is not None and scaling is not None:
        msg_0 = "Adapter training and a loop scaling are mutually exclusive."
        raise ValueError(msg_0)

    if not isinstance(device, torch.device) or device.type not in {"cpu", "cuda"}:
        msg = f"Training requires one concrete CPU or CUDA torch.device, got {device!r}."
        raise TypeError(msg)
    if device.type == "cuda" and device.index is None:
        msg = "Training requires an indexed CUDA device resolved by the runtime boundary."
        raise ValueError(msg)
    model = model.to(device)
    if scaling is not None:
        scaling = scaling.to(device)
    task: UnitLossTask = adapter if adapter is not None else _SteadyUnits(scaling, device)

    if not isinstance(budget, TrainingBudget):
        msg = "Canonical training requires the run's TrainingBudget."
        raise TypeError(msg)
    if [part.end for part in parts] != ([budget.total] if budget.switch is None else [budget.switch, budget.total]):
        msg = "The training parts must end at the budget's switch and at its total."
        raise ValueError(msg)
    monitor_settings = config["tracking"]["wandb"]["monitor"]
    physics_monitor_enabled = bool(monitor_settings["enabled"])
    physics_monitor_max_cases = int(monitor_settings["max_cases"])
    objective = config["evaluation"]["objective"]
    objective_id = str(objective["id"])
    objective_direction = str(objective["direction"])
    if objective_direction not in {"minimize", "maximize"}:
        msg = f"Unknown objective direction {objective_direction!r}."
        raise ValueError(msg)
    if objective_id not in eval_metrics:
        msg = f"Configured evaluation objective {objective_id!r} is absent from evaluation metrics."
        raise KeyError(msg)
    validation_steps = _validation_steps(config, adapter)

    best_metric: float | None = None
    best_epoch: int | None = None
    best_weights: str | None = None
    objective_history: list[dict[str, Any]] = []
    terminal_epoch_metrics: dict[str, float] = {}
    global_step = 0
    # Committed optimizer groups and their predictions; a fresh run starts at zero, a resume continues its last checkpoint's counts.
    training_work = dict.fromkeys(sorted(checkpoints.TRAINING_WORK_KEYS), 0)
    attempt = AttemptWork() if attempt_work is None else attempt_work
    start_epoch_index = 0
    finalize_only = False
    divergence: str | None = None
    part = parts[0]
    # The newest last checkpoint of this run, which only a trial never has.
    last_payload: Mapping[str, Any] = resume_from or {}

    if resume_from is not None:
        part = next(candidate for candidate in parts if candidate.name == last_payload["training_part"])
        start_epoch_index = int(last_payload["next_epoch"]) - 1
        global_step = int(last_payload["global_step"])
        training_work.update(last_payload["training_work"])
        best_metric = last_payload["best_metric"]
        best_epoch = last_payload["best_epoch"]
        best_weights = last_payload["best_weights"]
        objective_history = list(last_payload["objective_history"])
        divergence = last_payload["divergence"]
        # What the caller set up since its restore, for example W&B, may have drawn from the process-global streams.
        checkpoints.restore_rng_states(last_payload, model)
        # A completed budget or a recorded divergence already published the terminal best and last
        # checkpoints; resuming them only finalizes, because no further optimizer group is admitted.
        finalize_only = budget.complete or divergence is not None

    best_path = common.paths.resolve_best_checkpoint_file(run_dir)
    last_path = common.paths.resolve_last_checkpoint_file(run_dir)
    # Admission gives the run one writer, so staged files of an earlier crashed publication are ours to drop.
    with _training_phase("last_checkpoint", start_epoch_index):
        checkpoints.discard_staged_checkpoints(best_path, last_path)
    trial_run = experiments.run.is_trial_config(config)
    session_started = time.perf_counter()
    last_published_at = time.monotonic()

    def committed_work() -> dict[str, Any]:
        """Return the committed counts and optimisation seconds of the current state."""
        return {**training_work, "train_seconds": budget.train_seconds}

    attempt.at_start, attempt.durable = committed_work(), committed_work()
    progress_at_start = budget.progress
    # Start or restore: the optimizer holds the rate of the committed progress before any group trains.
    part.set_rate(budget)

    # Every validation point evaluates the current weights and, where the run keeps one, their average.
    validated_models: dict[str, nn.Module] = {"current": model, **({} if weight_average is None else {"averaged": weight_average.module})}

    def capture(role: checkpoints.CheckpointRole, completed_epoch: int, *, epoch_ended: bool) -> dict[str, Any]:
        """Capture one checkpoint of the current committed state; a best holds the weights its validation selected."""
        return checkpoints.make_checkpoint(
            role=role,
            identity=identity,
            completed_epoch=completed_epoch,
            epoch_ended=epoch_ended,
            global_step=global_step,
            model=model if role == "last" or best_weights is None else validated_models[best_weights],
            optimizer=optimizer,
            scheduler=part.scheduler,
            loss=train_loss,
            best_metric=best_metric,
            best_epoch=best_epoch,
            best_weights=best_weights,
            objective_history=objective_history,
            train_loader=part.loader,
            runtime_device=device,
            training_work=training_work,
            budget=budget,
            training_part=part.name,
            adapter=adapter,
            divergence=divergence if role == "last" else None,
            weight_average=weight_average if role == "last" else None,
        )

    def publish_last(completed_epoch: int, *, epoch_ended: bool, best_payload: dict[str, Any] | None = None) -> None:
        """Publish the current state as ``last``, a new best together with it."""
        nonlocal last_payload, last_published_at
        with _checkpoint_publication_timer(timing, device):
            last_payload = capture("last", completed_epoch, epoch_ended=epoch_ended)
            with _training_phase("last_checkpoint", completed_epoch):
                # Both files are staged before either rename, so a failure keeps the previous pair.
                best_publication = ((best_payload, best_path),) if best_payload is not None else ()
                checkpoints.save_checkpoints(*best_publication, (last_payload, last_path))
        last_published_at = time.monotonic()
        attempt.durable = committed_work()

    def start_rollout(normal: TrainingPart, rollout: TrainingPart) -> None:
        """Take over the best state of the normal part, and its generator stream, epoch count and seen cases."""
        if best_metric is not None:
            best = checkpoints.load_checkpoint(
                best_path, expected_identity=identity, expected_role="best", require_best=True, adapter_expected=adapter is not None, resume=True
            )
            if (best["global_step"], best["best_weights"]) != (global_step, "current"):
                checkpoints.restore_optimized_state(best, model=model, optimizer=optimizer, loss=train_loss)
                if weight_average is not None:
                    # The next update takes the then current weights over, so no state after the best stays in the average.
                    weight_average.n_averaged.zero_()
        rollout.sampler.continue_from(normal.sampler)
        rollout.set_rate(budget)

    def validate(completed_epoch: int, evaluated: dict[str, float]) -> dict[str, Any] | None:
        """Validate once at the reached budget point; return a new best's payload."""
        nonlocal best_metric, best_epoch, best_weights
        point = budget.record_validation()
        _synchronize_device(device)
        if device.type == "cuda":
            # Item 175: return training's cached blocks before validation's differently shaped batches; the memory
            # admission rule (85 % of the reserved peak) is measured with this release in place.
            torch.cuda.empty_cache()
        id_started = time.perf_counter()
        # The metrics and the per-case bound evidence of the validation role under each validated weights.
        evaluations: dict[str, tuple[dict[str, float], dict[str, dict[str, float]]]] = {}
        with _training_phase("id_evaluation", completed_epoch):
            for name, candidate in validated_models.items():
                cases: dict[str, dict[str, float]] = {}
                metrics = eval_one_epoch(
                    candidate,
                    eval_loader,
                    eval_metrics,
                    device,
                    scaling,
                    *(() if adapter is None else (adapter,)),
                    bound_cases=cases,
                    time_steps_h=validation_steps,
                )
                evaluations[name] = (metrics, cases)
        _synchronize_device(device)
        evaluated["system/id_evaluation_duration_seconds"] = time.perf_counter() - id_started
        evaluated["system/id_evaluation_case_count"] = float(_loader_case_count(eval_loader))
        if any(not metrics[NONFINITE_CASES_KEY] and objective_id not in metrics for metrics, _ in evaluations.values()):
            msg = f"Configured evaluation objective {objective_id!r} was not produced by ID evaluation metrics."
            raise KeyError(msg)
        eligible = {name: float(metrics[objective_id]) for name, (metrics, _) in evaluations.items() if validation_eligible(metrics, objective_id)}
        # The point is the validation of the better weights, the current ones on a tie or without an eligible value: its value,
        # metrics and bound evidence belong together.
        weights = (min if objective_direction == "minimize" else max)(eligible, key=eligible.__getitem__, default="current")
        id_metrics, bound_cases = evaluations[weights]
        current_metric = eligible.get(weights)
        # Non-finite values never enter the event: the local history and the observers keep finite evidence only.
        evaluated.update({f"id/{name}": value for name, value in id_metrics.items() if math.isfinite(value)})
        evaluated["validation/point"] = float(point)
        evaluated["validation/skipped_points"] = float(len(budget.skipped_points))
        evaluated["validation/eligible"] = float(current_metric is not None)
        if weight_average is not None:
            evaluated.update({f"weight_average/objective_{name}": value for name, value in eligible.items()})
        # A non-eligible point keeps its entry without a value.
        objective_history.append(
            {"point": point, "epoch": completed_epoch, "objective_id": objective_id, "value": current_metric, "bound_violations": bound_cases}
        )
        if current_metric is not None and part.scheduler is not None:
            old_learning_rate = float(optimizer.param_groups[0]["lr"])
            with _training_phase("scheduler_update", completed_epoch):
                part.scheduler.validated(current_metric)
            new_learning_rate = float(optimizer.param_groups[0]["lr"])
            if new_learning_rate != old_learning_rate:
                evaluated["optimization/scheduler_old_learning_rate"] = old_learning_rate
                evaluated["optimization/scheduler_new_learning_rate"] = new_learning_rate
        best_payload = None
        previous_best = best_metric
        # Training continues at a non-eligible point; it never becomes the best.
        is_better = current_metric is not None and (
            best_metric is None or (current_metric < best_metric if objective_direction == "minimize" else current_metric > best_metric)
        )
        evaluated["checkpoint/new_best"] = float(is_better)
        if previous_best is not None:
            evaluated["checkpoint/previous_best_objective"] = float(previous_best)
        if is_better and current_metric is not None:
            best_metric = current_metric
            best_epoch = completed_epoch
            best_weights = weights
            with _checkpoint_publication_timer(timing, device):
                best_payload = capture("best", completed_epoch, epoch_ended=False)
        # The steady physics monitor rejects non-finite predictions, so it follows complete ID validations only.
        if physics_monitor_enabled and not id_metrics[NONFINITE_CASES_KEY]:
            _synchronize_device(device)
            physics_started = time.perf_counter()
            with _training_phase("physics_monitor", completed_epoch):
                evaluated.update(
                    evaluate_physics_monitor(validated_models[weights], eval_loader, train_loss, device, scaling, max_cases=physics_monitor_max_cases)
                )
            _synchronize_device(device)
            evaluated["system/physics_monitor_duration_seconds"] = time.perf_counter() - physics_started
            evaluated["system/physics_monitor_case_count"] = float(min(physics_monitor_max_cases, _loader_case_count(eval_loader)))
        return best_payload

    # The terminal epoch of a finalize-only resume is the one its last checkpoint recorded.
    completed_epoch = int(last_payload["completed_epoch"]) if finalize_only else start_epoch_index
    epoch_index = start_epoch_index
    ends_loop = finalize_only
    while not ends_loop:
        if budget.spent == part.end:
            with _training_phase("rollout_start", completed_epoch):
                start_rollout(part, parts[1])
            part = parts[1]
            if not trial_run:
                publish_last(completed_epoch, epoch_ended=True)
        sampler = part.sampler
        completed_epoch = epoch_index + 1
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        # A resumed partial epoch keeps its order and committed updates.
        epoch_start_sampler = sampler.state_dict()
        sampler.begin_epoch(epoch_index)
        epoch_ended = False
        while not epoch_ended:
            event_started = time.perf_counter()
            with _training_phase("training_epoch", completed_epoch):
                train_metrics = train_update_groups(
                    model, part, optimizer, train_loss, device, task, budget=budget, adapter=adapter, weight_average=weight_average
                )
            optimizer_steps = int(train_metrics.pop("optimizer_steps"))
            global_step += optimizer_steps
            training_work["optimizer_steps"] += optimizer_steps
            for key in ("gradient_predictions", "forward_transitions", "units", "update_distinct_cases"):
                training_work[key] += int(train_metrics.pop(key))
            divergence = train_metrics.pop("divergence")
            train_metrics.pop("group_losses")
            # The budget end or a divergence ends the training; one predicate both exits the loop and forces the
            # terminal last, so the two cannot drift.
            ends_loop = budget.complete or divergence is not None
            epoch_ended = budget.spent == part.end or ends_loop or not sampler.groups(part.end - budget.spent)
            # A divergence before this epoch's first committed group ends the training at the previous epoch's end,
            # whose own event already recorded it; the sampler returns to that committed state.
            recorded_end = divergence is not None and sampler.committed == 0
            if recorded_end:
                sampler.load_state_dict(epoch_start_sampler)
                completed_epoch -= 1

            evaluated: dict[str, float] = {}
            best_payload = validate(completed_epoch, evaluated) if budget.validation_due else None

            train_metrics["epoch"] = float(completed_epoch)
            train_metrics["global_step"] = float(global_step)
            train_metrics["optimization/learning_rate"] = float(optimizer.param_groups[0]["lr"])
            committed = budget.state_dict()
            train_metrics.update({f"budget/{key}": float(committed[key]) for key in ("units", "supervised_transitions", "train_seconds")})
            train_metrics["budget/progress"] = budget.progress
            event_duration = time.perf_counter() - event_started
            if not math.isfinite(event_duration) or event_duration <= 0.0:
                msg = f"Training event in epoch {completed_epoch} has invalid duration {event_duration}."
                raise RuntimeError(msg)
            train_metrics["system/event_duration_seconds"] = event_duration
            elapsed = time.perf_counter() - session_started
            train_metrics["system/session_elapsed_seconds"] = elapsed
            if budget.progress > progress_at_start:
                train_metrics["system/estimated_remaining_seconds"] = elapsed * (1.0 - budget.progress) / (budget.progress - progress_at_start)
            if device.type == "cuda":
                train_metrics["system/cuda_peak_memory_allocated_bytes"] = float(torch.cuda.max_memory_allocated(device))
            event_metrics = {**train_metrics, **evaluated}
            # A new best is published only together with its last, so a published best is never newer than the
            # newest last; the first event of a run gets one, so an early crash leaves a resumable run.
            # A divergence in the run's very first group leaves no committed state to checkpoint.
            publishes_last = (
                not trial_run
                and completed_epoch >= 1
                and (
                    ends_loop
                    or best_payload is not None
                    or not last_path.exists()
                    or time.monotonic() - last_published_at >= LAST_CHECKPOINT_INTERVAL_SECONDS
                )
            )
            # The history holds one record per validation point, also inside an epoch, and one per ended epoch, also for the end of a
            # part or a divergence inside its order. The file precedes every last, which counts its records; an ordinary epoch end
            # leaves it to a later event, because every write replaces the whole file.
            if epoch_state_callback is not None and completed_epoch >= 1:
                with _training_phase("epoch_state", completed_epoch):
                    epoch_state_callback(
                        completed_epoch,
                        train_metrics if epoch_ended and not recorded_end else None,
                        event_metrics if evaluated else None,
                        bool(evaluated) or publishes_last or ends_loop,
                    )
            if trial_run and best_payload is not None:
                # A trial never resumes: its new best is the only file, published by one rename.
                with _checkpoint_publication_timer(timing, device), _training_phase("best_checkpoint", completed_epoch):
                    checkpoints.save_checkpoints((best_payload, best_path))
            if publishes_last:
                publish_last(completed_epoch, epoch_ended=epoch_ended, best_payload=best_payload)
            if trial_run:
                attempt.durable = committed_work()
            event_metrics["checkpoint/last_published"] = float(publishes_last)
            terminal_epoch_metrics = event_metrics
            # The step-indexed observers get a point only for a committed step; a divergence in a stretch's first
            # group commits none, and its end reaches them through the run's terminal status.
            if event_callback is not None and optimizer_steps:
                with _training_phase("event_observers", completed_epoch):
                    event_callback(global_step, event_metrics)
        epoch_index += 1

    terminal_epoch = completed_epoch
    # Only a divergence ends a training before its budget: no cap could stop it earlier.
    if divergence is None and not budget.complete:
        msg = "Training ended before its budget completed."
        raise RuntimeError(msg)
    status = "diverged" if divergence is not None else ("completed" if best_metric is not None else "no_eligible_checkpoint")
    # A diverged run's result is its best eligible checkpoint up to the divergence; without one it is unsuccessful.
    training_outcome = {
        "status": status,
        "budget_progress": budget.progress,
        "eligible_points": sum(entry["value"] is not None for entry in objective_history),
        "divergence": divergence,
    }
    best_file = None if best_metric is None else str(best_path)
    return {
        "completed_epoch": terminal_epoch,
        "next_epoch": last_payload.get("next_epoch"),
        "global_step": global_step,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "objective": dict(objective),
        "objective_history": objective_history,
        "terminal_epoch": terminal_epoch,
        "terminal_metrics": {key: value for key, value in terminal_epoch_metrics.items() if key.startswith("train/")},
        "checkpoint_path": best_file,
        "best_checkpoint_path": best_file,
        "last_checkpoint_path": str(last_path) if last_payload else None,
        "status": status,
        "training_outcome": training_outcome,
        "operational_timing": copy.deepcopy(timing),
        "training_work": dict(training_work),
        "training_units": unit_evidence(part.sampler),
        "budget": budget.state_dict(),
    }
