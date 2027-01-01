"""Adapt transient drying physical batches to generic training-step contracts.

Responsibilities:
  - Tensorize physical transient evidence on a caller-selected device
  - Compute every unit's loss share from the teacher-forced rollouts of the normal part and the self-fed ones of the rollout part
  - Hand a physics loss each transition's physical start state: stored under teacher forcing, self-fed in the rollout part
  - Fix each update group's unit steps, trained lengths and consecutive windows before its microbatches load
  - Train recurrent models (RNO, U-RNO) on whole chains window by window with a carried, detached teacher-forced state, chains
    of different length together, each to its own end
  - Give the loss the node spacing of the grid the sampler drew, reflect the units it marked and, in the normal part with
    start-state noise, feed perturbed start states against the stored targets
  - Persist the stream of the start-state noise
  - Validate trajectories of different lengths in one batch, with per-case stops at the own end and before non-finite
    feedback, and count finite physical-bound violations per channel, before the hard water bound where the run has
    one, and the cells that bound changed
  - Report each validation row's trained step, so the loop averages the steps' metrics equally

Design principles:
  - Tensorizer and scaling artifacts remain the channel and reconstruction owners
  - A unit's loss averages its supervised transitions in both parts; the generic loop owns weights, grouping, steps and the
    switch between the parts
  - Both parts are validated by the same autonomous rollout of whole trajectories, so every point selects checkpoints alike
  - A unit is a part of one chain at one trained step (its key ``(time_step_h, transition_count)``); lengths, windows and
    hidden-state positions are model calls on that chain, converted from configured hours per step
  - The step is evidence of each row, so units of several steps share a microbatch where they train the same windows

This module does NOT:
  - Perform optimizer steps, checkpoint publication, or metric aggregation
  - Invent boundary, startup, static, scalar, or time conditioning evidence
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch import nn

from src import datasets, domain
from src.domain.tasks import domain_task_transient_drying as drying
from src.learning.losses import learning_losses_transient as transient_loss
from src.learning.models import learning_models_factory as model_factory
from src.learning.training import learning_training_adapter as training_adapter
from src.learning.training import learning_training_mirror as mirroring

from .learning_transient_contracts import TransientTensorizerSpec, times_agree
from .learning_transient_rollout import (
    TransientRollout,
    autonomous_rollout,
    detach_hidden,
    self_fed_rollout,
    teacher_forced_rollout,
)
from .learning_transient_tensorizer import AdmittedScaling, TransientBatch, TransientTensorizer

if TYPE_CHECKING:
    from src.datasets.runtime.dataset_runtime_units import UnitGroup

    from .learning_transient_start_noise import StartStateNoise


class TransientTrainingAdapter:
    """
    Compute the unit losses of a drying training in both of its parts, and its validation views.

    Parameters
    ----------
    tensorizer : TransientTensorizer
        Channel and reconstruction owner on the training device.
    model_kind : str
        Transient model kind; a recurrent one carries a hidden state and trains whole chains.
    time_steps_h : tuple[float, ...]
        The run's trained model steps in hours.
    rollout_length_h : float
        Self-fed window of the rollout part in hours.
    memory_window_h : float | None, optional
        Window a recurrent model cuts from its whole chains in the normal part: its hidden state carries across
        consecutive windows while gradients stop at each window start. ``None`` for a stateless model.
    start_noise : StartStateNoise | None, optional
        Perturbation of the start states in the normal part.

    """

    def __init__(
        self,
        *,
        tensorizer: TransientTensorizer,
        model_kind: str,
        time_steps_h: tuple[float, ...],
        rollout_length_h: float,
        memory_window_h: float | None = None,
        start_noise: StartStateNoise | None = None,
    ) -> None:
        """Bind the tensorization, the windows of both parts and the start-state noise."""
        self.model_kind = model_kind
        self.recurrent = model_factory.carries_hidden_state(model_kind)
        if self.recurrent != (memory_window_h is not None):
            msg = "Exactly a model that carries a hidden state has a memory window."
            raise ValueError(msg)
        self.tensorizer = tensorizer
        self.time_steps_h = time_steps_h
        self.rollout_length_h = rollout_length_h
        self.memory_window_h = memory_window_h
        self.start_noise = start_noise
        # Part, steps, windows and noise seeds of the current update group, by group position; never persisted,
        # because checkpoints fall on group boundaries.
        self._self_fed = False
        self._group_steps: tuple[float, ...] = ()
        self._group_windows: tuple[tuple[tuple[int, int], ...], ...] = ()
        self._group_noise_seeds: tuple[int, ...] = ()
        self._group: UnitGroup | None = None

    def prepare_batch(self, raw_batch: Any, *, device: torch.device) -> TransientBatch:
        """Recursively move physical evidence to the scaler device and admit it there."""
        if not isinstance(device, torch.device):
            msg = "device must be one concrete torch.device."
            raise TypeError(msg)
        if device != self.tensorizer.scaling.device:
            msg = "Transient adapter device must match its scaling artifact device."
            raise ValueError(msg)
        moved = _move_to_device(raw_batch, device)
        if not isinstance(moved, Mapping):
            msg = "Transient raw batch must remain a mapping after device transfer."
            raise TypeError(msg)
        return self.tensorizer.tensorize(moved)

    def begin_group(self, group: UnitGroup, *, self_fed: bool) -> None:
        """
        Fix the part, the step and the training windows of every unit of one update group.

        Each unit key is ``(time_step_h, transition_count)``: the unit's model step in
        hours and its model calls on one chain. The calls it trains are cut into
        consecutive windows with a shorter rest window: of the rollout length in the ``self_fed``
        rollout part, of a recurrent model's memory window in the normal part; a stateless
        model trains them as one window there. Only the normal part draws start-state noise.
        """
        self._group = group
        self._self_fed = self_fed
        self._group_noise_seeds = () if self.start_noise is None or self_fed else self.start_noise.draw(len(group.keys))
        self._group_steps = tuple(_unit_step(key) for key in group.keys)
        window_h = self.rollout_length_h if self_fed else self.memory_window_h
        self._group_windows = tuple(
            datasets.contracts.transient.consecutive_windows(
                length, window=length if window_h is None else domain.time_axis.steps_in(window_h, step, label="training window")
            )
            for step, length in zip(self._group_steps, group.lengths, strict=True)
        )

    def unit_losses(self, model: nn.Module, raw_batch: Any, loss: nn.Module, *, positions: tuple[int, ...]) -> Iterator[training_adapter.UnitLosses]:
        """
        Yield the loss shares of the units at ``positions`` of the current group.

        Every unit's loss averages its supervised transitions, each once.
        Both parts train the unit's windows in temporal order: the normal part predicts every
        transition from its stored state; the rollout part starts each window from its stored state
        and feeds the model its own predictions through the whole window. A recurrent model starts
        each window from the hidden state built by teacher forcing from its chain's start with
        the current weights, detached so gradients stop at the window start. One result per
        window releases its graph before the next window. Whole trajectories of different length
        share a microbatch, longest first and padded at their end, and each leaves it at its own end.
        """
        if self._group is None:
            msg = "Unit losses need the update group that begin_group fixes."
            raise ValueError(msg)
        mirrored = self._group.mirrored_rows(positions)
        if mirrored:
            raw_batch = _mirror_units(_move_to_device(raw_batch, self.tensorizer.scaling.device), mirrored)
        batch = self.prepare_batch(raw_batch, device=self.tensorizer.scaling.device)
        steps_h = [self._group_steps[position] for position in positions]
        lengths = [self._group.lengths[position] for position in positions]
        # Windows convert hours by the step, so units of several steps go together only where all have the same windows.
        same_windows = len(set(steps_h)) == 1 or len({self._group_windows[position] for position in positions}) == 1
        if not same_windows or lengths != sorted(lengths, reverse=True) or batch.batch_size != len(positions):
            msg = "A transient microbatch must hold units of one step or of the same windows from the current update group, longest first."
            raise ValueError(msg)
        if not times_agree(batch.dt, batch.dt.new_tensor(steps_h)[:, None]):
            msg = f"Transient microbatch dt disagrees with the steps {steps_h} h fixed for its units."
            raise ValueError(msg)
        batch = _slice_window(batch, start=0, length=lengths[0])
        if self.start_noise is not None and not self._self_fed:
            start_states = self.start_noise.perturb(
                batch.fed_states(), lengths=lengths, seeds=[self._group_noise_seeds[position] for position in positions], steps_h=steps_h
            )
            batch = replace(batch, start_states=start_states)
        # The longest unit's windows contain those of every shorter one.
        windows, spacing_factor = self._group_windows[positions[0]], self._group.spacing_factor(positions)
        yield from self._window_losses(model, batch, loss, windows, lengths, spacing_factor=spacing_factor)

    def _window_losses(
        self,
        model: nn.Module,
        batch: TransientBatch,
        loss: nn.Module,
        windows: tuple[tuple[int, int], ...],
        lengths: Sequence[int],
        *,
        spacing_factor: float,
    ) -> Iterator[training_adapter.UnitLosses]:
        """
        Yield one share per window, teacher-forced or self-fed, carrying a recurrent model's detached teacher-forced state onwards.

        ``lengths`` are the transitions of every row, longest first; what the batch holds after them is padding, which is
        never read. A window computes the rows that still have steps in it, and its share is zero for the others.
        The nodes of the batch lie ``spacing_factor`` times as far apart as those of the run's grid.
        """
        kind = self.model_kind
        hidden: object | None = None
        for start, length in windows:
            own_steps = [min(length, unit - start) for unit in lengths if unit > start]
            stops = sorted(set(own_steps))
            parts, last_hidden = self._window_parts(model, batch, start=start, own_steps=own_steps, stops=stops, hidden=hidden)
            shares: list[dict[str, torch.Tensor]] = []
            # One loss call per row length inside the window, so each unit averages over exactly its own steps.
            for index, stop in reversed(tuple(enumerate(stops))):
                rows = slice(sum(steps > stop for steps in own_steps), sum(steps >= stop for steps in own_steps))
                prediction, target, physical = (
                    torch.cat([getattr(part, name)[rows] for part in parts[: index + 1]], dim=1)
                    for name in ("normalized_prediction", "normalized_target", "physical_prediction")
                )
                window = _slice_window(batch, start=start, length=stop, rows=rows)
                evidence = _physics_inputs(loss, window, physical, teacher_forced=not self._self_fed)
                components = loss.unit_components(prediction, y=target, x=evidence, spacing_factor=spacing_factor)
                fractions = prediction.new_tensor([stop / unit for unit in lengths[rows]])
                shares.append({name: value * fractions for name, value in components.items()})
            ended = prediction.new_zeros(len(lengths) - len(own_steps))
            # Only a recurrent model carries a state, for the rows with a following window.
            following = sum(unit > start + length for unit in lengths) if self.recurrent else 0
            warm_transitions = 0
            if following and self._self_fed:
                window = _slice_window(batch, start=start, length=length, rows=slice(following))
                with torch.no_grad():
                    warm = teacher_forced_rollout(model, window, self.tensorizer, model_kind=kind, initial_hidden=_leading_rows(hidden, following))
                last_hidden, warm_transitions = warm.final_hidden, following * length
            hidden = detach_hidden(_leading_rows(last_hidden, following)) if following else None
            yield training_adapter.UnitLosses(
                components={name: torch.cat((*(share[name] for share in shares), ended)) for name in shares[0]},
                supervised_transitions=sum(own_steps),
                forward_transitions=sum(own_steps) + warm_transitions,
            )

    def _window_parts(
        self, model: nn.Module, batch: TransientBatch, *, start: int, own_steps: Sequence[int], stops: Sequence[int], hidden: object | None
    ) -> tuple[list[TransientRollout], object | None]:
        """
        Return the rollouts of one window from ``start`` on, one between any two row ends, and the hidden state after the last.

        Row ``i`` leaves the window after ``own_steps[i]`` steps, one of the ascending ``stops``; the remaining rows continue
        from their state, hidden state and gradient, so a window whose rows all fill it is one rollout.
        """
        parts: list[TransientRollout] = []
        done = 0
        for stop in stops:
            rows = sum(steps >= stop for steps in own_steps)
            part = _slice_window(batch, start=start + done, length=stop - done, rows=slice(rows))
            initial = _leading_rows(hidden, rows)
            if self._self_fed:
                if parts:
                    part = replace(part, state=parts[-1].physical_prediction[:rows, -1])
                rollout = self_fed_rollout(model, part, self.tensorizer, model_kind=self.model_kind, initial_hidden=initial)
            else:
                rollout = teacher_forced_rollout(model, part, self.tensorizer, model_kind=self.model_kind, initial_hidden=initial)
            parts.append(rollout)
            hidden, done = rollout.final_hidden, stop
        return parts, hidden

    def evaluation_step(self, model: nn.Module, batch: TransientBatch) -> training_adapter.AdapterEvaluationViews:
        """
        Return whole-trajectory views for the checkpoint selection.

        Every model starts from the reference state at the trajectory start and
        rolls out the complete trajectory from its own predictions; a recurrent model
        carries only its own hidden state. A case stops before its first
        non-finite state and the other cases continue. Each row reports its
        trained step; a row of another step is refused. The values after a padded
        row's own end are NaN, which no counter reads; ``valid_mask`` keeps the metrics from the padding.
        """
        with torch.no_grad():
            rollout = autonomous_rollout(
                model,
                self.tensorizer,
                state=batch.state,
                static=batch.static,
                boundary=batch.boundary,
                scalars=batch.scalars,
                t_n=batch.t_n,
                dt=batch.dt,
                model_kind=self.model_kind,
                transitions=batch.transitions,
            )
        valid = batch.valid_mask()
        unbounded, clamped_cells = rollout.physical_prediction, None
        if self.tensorizer.nonnegative_water:
            # The bound counters see each state before the water bound, so they still count what the network predicted. The tensorizer
            # forms it from the raw output again: the increment of a predicted state is rounded and does not give a small negative one back.
            current = torch.cat((batch.state.unsqueeze(1), rollout.physical_prediction[:, :-1]), dim=1)
            unbounded, _ = self.tensorizer.unbounded_next_state(current, rollout.scaled_delta)
            clamped = (unbounded < 0.0) & unbounded.isfinite()
            clamped_cells = {name: int(clamped[:, :, _STATE_FIELDS.index(name)].sum().item()) for name in ("w_surf", "w_int")}
        # The standardized view of a finite physical rollout can still overflow, which leaves the case incomplete as well. The other
        # states, padding included, pass the reference. One case at a time keeps the copies of this check small.
        finite = _finite_states(rollout.physical_prediction)
        encodable = [
            _finite_states(self.tensorizer.scaling.encode_state(torch.where(usable[None, :, None, None, None], predicted[None], reference[None])))
            for usable, predicted, reference in zip(finite, rollout.physical_prediction, batch.next_state, strict=True)
        ]
        return training_adapter.AdapterEvaluationViews(
            physical_prediction=rollout.physical_prediction,
            physical_target=batch.next_state,
            sample_count=batch.batch_size,
            case_complete=((finite & torch.cat(encodable)) | ~valid).all(1),
            bound_violations=_bound_violations(unbounded, batch.t_n_plus_1),
            valid_mask=valid,
            clamped_cells=clamped_cells,
            f_surf=batch.scalars[:, 2].view(batch.batch_size, 1).expand(-1, batch.rollout_length),
            time_steps_h=_trained_row_steps(batch.dt, self.time_steps_h),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return the stream of the start-state noise, empty without one."""
        return {} if self.start_noise is None else {"start_state_noise": self.start_noise.generator.get_state()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore the stream of the start-state noise."""
        if self.start_noise is not None:
            self.start_noise.generator.set_state(state["start_state_noise"])


def _move_to_device(value: Any, device: torch.device) -> Any:
    """Recursively move tensor evidence while preserving metadata values."""
    if isinstance(value, torch.Tensor):
        non_blocking = device.type == "cuda" and value.device.type == "cpu" and value.is_pinned()
        return value.to(device, non_blocking=non_blocking)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _mirror_units(raw_batch: Mapping[str, Any], rows: Sequence[int]) -> dict[str, Any]:
    """Return a raw physical batch whose ``rows`` are reflected left to right, each unit over its whole window or trajectory."""
    static = tuple(field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.static_spatial_conditioning)
    fields = {"state": _STATE_FIELDS, "next_state": _STATE_FIELDS, "static": static}
    # Boundary and scalar conditioning hold one value per step or case without an x profile.
    return {**raw_batch, **{key: mirroring.mirror_rows(raw_batch[key], rows, fields=names) for key, names in fields.items()}}


_ALL_ROWS = slice(None)
_STATE_FIELDS = tuple(field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.dynamic_state)


def _finite_states(states: torch.Tensor) -> torch.Tensor:
    """Return the ``[B,L]`` mask of the wholly finite states of ``[B,L,4,Y,X]``."""
    return states.isfinite().flatten(2).all(2)


def _bound_violations(prediction: torch.Tensor, times: torch.Tensor) -> dict[str, tuple[float | None, ...]]:
    """Return per state channel and batch row the physical time of the first finite autonomous state outside the bounds, ``None`` without one."""
    # Bounds are intervals, so each state's finite extremes outside the excluded corners decide, and only they leave the device. The
    # domain's own mask names those cells (-1 lies outside every bound) and judges each extreme as a constant grid larger than its corners.
    judged = torch.from_numpy(drying.physical_invalid_mask(np.full(prediction.shape[-3:], -1.0))).to(prediction.device) & prediction.isfinite()
    low, high = prediction.where(judged, torch.inf).amin((-2, -1)), prediction.where(judged, -torch.inf).amax((-2, -1))
    extremes = torch.stack((low, high))[..., None, None].cpu().numpy()
    side = 2 * drying.EXCLUDED_CORNER_BLOCK + 1
    invalid = drying.physical_invalid_mask(np.broadcast_to(extremes, (*extremes.shape[:-2], side, side)))
    state_times = times.detach().cpu().numpy()
    result: dict[str, tuple[float | None, ...]] = {}
    for index, name in enumerate(_STATE_FIELDS):
        steps: np.ndarray = np.any(invalid[:, :, :, index], axis=(0, -2, -1))
        first = state_times[np.arange(len(steps)), steps.argmax(axis=1)].tolist()
        violated: np.ndarray = np.any(steps, axis=1)
        result[name] = tuple(hours if hit else None for hours, hit in zip(first, violated, strict=True))
    return result


def _trained_row_steps(dt: torch.Tensor, trained_steps_h: tuple[float, ...]) -> tuple[float, ...]:
    """
    Return the trained step in hours that each row of ``dt [B, L]`` holds, the tensorizer's one step per row.

    The configured value is returned rather than the float32 ``dt``, so the loop groups the rows of one step exactly.
    """
    steps: list[float] = []
    for row in dt:
        step = next((step for step in trained_steps_h if times_agree(row, step)), None)
        if step is None:
            msg = f"An evaluation row holds the step {float(row[0])} h, none of the trained steps {list(trained_steps_h)} h."
            raise ValueError(msg)
        steps.append(step)
    return tuple(steps)


def _unit_step(key: object) -> float:
    """Return one unit's model step in hours from its sampler key."""
    if (
        not isinstance(key, tuple)
        or len(key) != 2  # noqa: PLR2004 -- a unit key is (time_step_h, transition_count)
        or isinstance(key[0], bool)
        or not isinstance(key[0], (int, float))
        or not math.isfinite(float(key[0]))
        or float(key[0]) <= 0.0
        or isinstance(key[1], bool)
        or not isinstance(key[1], int)
        or key[1] < 1
    ):
        msg = f"A transient unit key must be (positive time_step_h, positive transition count), got {key!r}."
        raise ValueError(msg)
    return float(key[0])


def _physics_inputs(
    loss: nn.Module, batch: TransientBatch, prediction: torch.Tensor, *, teacher_forced: bool
) -> transient_loss.TransientPhysicsInputs | None:
    """
    Return the physical evidence the drying residuals of the physical ``prediction`` need, or ``None`` for a data-only loss.

    Under teacher forcing each transition starts from its stored state, also when the model was fed a perturbed one:
    the stored next state it learns to reach follows from the stored state. In a self-fed rollout it starts from the
    window's stored first state, then from the model's own predictions.
    """
    if not getattr(loss, "physics_enabled", False):
        return None
    following = prediction if not teacher_forced else batch.next_state
    return transient_loss.TransientPhysicsInputs(
        current=torch.cat((batch.state.unsqueeze(1), following[:, :-1]), dim=1),
        prediction=prediction,
        static=batch.static,
        scalars=batch.scalars,
        boundary=batch.boundary,
        dt_hours=batch.dt,
        start_hours=batch.t_n,
        stored_current=teacher_forced,
    )


def _leading_rows(hidden: object | None, rows: int) -> object | None:
    """Return the hidden state of the first ``rows`` rows, ``None`` for no state yet."""
    return None if hidden is None else [layer[:rows] for layer in cast("list[torch.Tensor]", hidden)]


def _slice_window(batch: TransientBatch, *, start: int, length: int, rows: slice = _ALL_ROWS) -> TransientBatch:
    """Return one window of the given units, started from its stored state."""
    if start < 0 or length < 1 or start + length > batch.rollout_length:
        msg = "Transient trajectory window must lie inside the batch."
        raise ValueError(msg)
    steps = slice(start, start + length)
    state = batch.state if start == 0 else batch.next_state[:, start - 1]
    return TransientBatch(
        state=state[rows],
        next_state=batch.next_state[rows, steps],
        static=batch.static[rows],
        boundary=batch.boundary[rows, steps],
        scalars=batch.scalars[rows],
        t_n=batch.t_n[rows, steps],
        t_n_plus_1=batch.t_n_plus_1[rows, steps],
        dt=batch.dt[rows, steps],
        start_states=None if batch.start_states is None else batch.start_states[rows, steps],
    )


def build_transient_training_adapter(
    config: Mapping[str, Any],
    *,
    scaling: Any,
    device: torch.device,
    start_noise: StartStateNoise | None = None,
) -> TransientTrainingAdapter:
    """
    Build the task adapter of a resolved drying config.

    Exactly a run with a positive ``training.start_state_noise`` takes ``start_noise``.
    """
    training, temporal, model = config["training"], config["temporal"], config["model"]
    if (training["start_state_noise"] > 0.0) != (start_noise is not None):
        msg = "Exactly a run with a positive training.start_state_noise is built with its fitted noise."
        raise ValueError(msg)
    tensorizer_spec = TransientTensorizerSpec.from_mapping(
        {"model_inputs": config["model_inputs"], "temporal_conditioning": temporal["temporal_conditioning"]}
    )
    admitted = AdmittedScaling.of(scaling.to(device))
    return TransientTrainingAdapter(
        tensorizer=TransientTensorizer(tensorizer_spec, admitted, nonnegative_water=model["nonnegative_water"], output=model["output"]),
        model_kind=str(model["kind"]),
        time_steps_h=tuple(config["data"]["time_steps_h"]),
        rollout_length_h=training["rollout"]["length_h"],
        # Only the whole chains of a recurrent model name a window length.
        memory_window_h=temporal["sampling"].get("rollout_length_h"),
        start_noise=start_noise,
    )
