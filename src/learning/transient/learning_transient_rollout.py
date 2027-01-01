"""Execute differentiable teacher-forced and self-fed transient model rollouts.

Responsibilities:
  - Run every teacher-forced transition from its stored or perturbed physical current state, a window in one model call
  - Continue the hidden state of recurrent models (RNO, U-RNO) from a caller-supplied state and return the last one
  - Reconstruct self-fed states without detaching model predictions
  - Run the one gradient-free autonomous rollout of validation and inference, stopping each case at its own end or before
    non-finite feedback, and return its last hidden state for a rollout that continues it
  - Detach hidden states at truncation boundaries
  - Expose aligned normalized and physical rollout evidence

Design principles:
  - Tensorizer-owned channel assembly remains authoritative; every reassembled step passes its own ``t_n`` and ``dt``
  - One batch row is one chain at one model step; positions are model calls along it, and the hidden
    state is carried only along that row
  - Rollout windows never pad, wrap, or substitute unavailable transitions
  - A training rollout judges the finiteness of its states once, after its last step, and raises; the autonomous one at every
    step, on which its stop depends
  - A non-finite autonomous state stops only its own case and stays stored as evidence

This module does NOT:
  - Place windows, choose their length, calculate losses, or mutate optimizer state
"""

from __future__ import annotations

from collections.abc import Callable  # noqa: TC003 - Public annotations must resolve through get_type_hints.
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch import nn

from src.learning.models import learning_models_factory as model_factory

from .learning_transient_tensorizer import TransientBatch  # noqa: TC001 -- public annotations resolve through get_type_hints

ModelKind = Literal["fno", "uno", "rno", "urno"]


class _StateScaling(Protocol):
    """Expose state encoding needed by rollout evidence construction."""

    def encode_state(self, value: torch.Tensor) -> torch.Tensor: ...


class _RolloutTensorizer(Protocol):
    """Expose the minimal tensorizer surface used by differentiable rollouts."""

    @property
    def scaling(self) -> _StateScaling: ...

    def reconstruct_next_state_diagnostic(self, current_state: torch.Tensor, scaled_delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...

    def assemble_step(
        self,
        current_state: torch.Tensor,
        static: torch.Tensor,
        boundary: torch.Tensor,
        scalars: torch.Tensor,
        t_n: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class TransientRollout:
    """
    Hold the raw model outputs of one window, scaled increments or by the output form next states, and its aligned reconstructed states.

    ``final_hidden`` is a recurrent model's hidden state after the last step, with its autograd history.
    """

    scaled_delta: torch.Tensor
    physical_prediction: torch.Tensor
    physical_target: torch.Tensor
    normalized_prediction: torch.Tensor
    normalized_target: torch.Tensor
    final_hidden: object | None = None

    @property
    def horizon(self) -> int:
        """Return the exact unpadded rollout transition count."""
        return int(self.scaled_delta.shape[1])


@dataclass(frozen=True, slots=True)
class AutonomousRollout:
    """
    Hold one gradient-free autonomous rollout with a per-case stop before non-finite feedback.

    ``prediction_available[b, k]`` marks the computed steps of case ``b``: a computed
    prefix that ends with the case's own last step or the first one holding a non-finite value, kept as evidence.
    Uncomputed steps hold NaN in every array. One batched model call computes each step
    that any case holds, so the call count is ``prediction_available.any(0).sum()``.
    ``final_hidden`` is the hidden state after the last call, from which a further
    rollout of the same chains continues; ``None`` for a stateless model.
    """

    scaled_delta: torch.Tensor
    decoded_delta: torch.Tensor
    physical_prediction: torch.Tensor
    prediction_available: torch.Tensor
    final_hidden: object | None


_STEP_INPUT_RANK = 4
_RECURRENT_OUTPUT_COUNT = 2


def _require_model_kind(model_kind: str) -> ModelKind:
    """Validate one transient-capable model kind."""
    if model_kind not in model_factory.TRANSIENT_MODEL_KINDS:
        msg = f"Transient rollout model kind must be one of {sorted(model_factory.TRANSIENT_MODEL_KINDS)}, got {model_kind!r}."
        raise ValueError(msg)
    return model_kind  # type: ignore[return-value]


def _require_initial_hidden(kind: ModelKind, initial_hidden: object | None) -> None:
    """Refuse a hidden state for a model that carries none."""
    if initial_hidden is not None and not model_factory.carries_hidden_state(kind):
        msg = "Stateless transient models cannot start from a hidden state."
        raise ValueError(msg)


def _predict_sequence(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    kind: ModelKind,
    hidden: object | None,
    model_call: Callable[[Callable[[], object]], object] | None = None,
) -> tuple[torch.Tensor, object | None]:
    """
    Predict every step of model-ready inputs ``[B,L,C,Y,X]`` in one model call and return the hidden state after the last one.

    A recurrent model reads the steps as one sequence from ``hidden`` on, a stateless model as ``B * L`` samples.
    """
    recurrent = model_factory.carries_hidden_state(kind)
    batch_size, length, _, height, width = inputs.shape

    def invoke_model() -> object:
        """Dispatch exactly one semantic model call without output validation."""
        if recurrent:
            # Padded states keep the padding region's recurrence; unpadding and re-zeroing it each step would break the carry.
            return model(inputs, init_hidden_states=hidden, return_hidden_states=True, keep_states_padded=True)
        return model(inputs.flatten(0, 1))

    result = invoke_model() if model_call is None else model_call(invoke_model)
    prediction, final_hidden = result, None
    if recurrent:
        if not isinstance(result, tuple) or len(result) != _RECURRENT_OUTPUT_COUNT:
            msg = "A recurrent model must return (prediction, hidden_states) when return_hidden_states=True."
            raise TypeError(msg)
        prediction, final_hidden = result
    if not isinstance(prediction, torch.Tensor) or not prediction.is_floating_point() or prediction.is_complex():
        msg = "Transient model prediction must be one real floating-point tensor."
        raise TypeError(msg)
    leading = (batch_size, length) if recurrent else (batch_size * length,)
    if prediction.shape != (*leading, 4, height, width):
        msg = f"Transient model prediction must have shape {[*leading, 4, height, width]}, got {list(prediction.shape)}."
        raise ValueError(msg)
    return prediction.reshape(batch_size, length, 4, height, width), final_hidden


def predict_step(
    model: nn.Module,
    step_input: torch.Tensor,
    *,
    model_kind: str,
    hidden: object | None,
    model_call: Callable[[Callable[[], object]], object] | None = None,
) -> tuple[torch.Tensor, object | None]:
    """
    Predict one raw transient output, a scaled increment or next state, with model-kind-specific recurrence.

    A non-finite output is returned unchanged: the caller judges the state it reconstructs.

    Parameters
    ----------
    model : torch.nn.Module
        Loaded transient neural operator.
    step_input : torch.Tensor
        Model-ready input with shape ``[B,C,Y,X]``.
    model_kind : {"fno", "uno", "rno", "urno"}
        Persisted semantic model identifier.
    hidden : object or None
        Hidden state of a recurrent model from the preceding step in this request.
    model_call : callable, optional
        Wrapper receiving one zero-argument model invocation. The wrapper may
        measure only that invocation; prediction validation remains outside it.

    Returns
    -------
    tuple[torch.Tensor, object | None]
        Raw model output with shape ``[B,4,Y,X]`` and the next
        hidden state. Stateless models always return ``None``.

    """
    kind = _require_model_kind(model_kind)
    if not isinstance(model, nn.Module):
        msg = "Transient prediction requires one torch.nn.Module."
        raise TypeError(msg)
    if not isinstance(step_input, torch.Tensor) or not step_input.is_floating_point() or step_input.is_complex():
        msg = "Transient step input must be one real floating-point tensor."
        raise TypeError(msg)
    if step_input.ndim != _STEP_INPUT_RANK or min(step_input.shape[0], step_input.shape[1], step_input.shape[2], step_input.shape[3]) < 1:
        msg = "Transient step input must have non-empty shape [B,C,Y,X]."
        raise ValueError(msg)
    prediction, next_hidden = _predict_sequence(model, step_input.unsqueeze(1), kind=kind, hidden=hidden, model_call=model_call)
    return prediction[:, 0], next_hidden


def detach_hidden(hidden: object | None) -> object | None:
    """
    Return one recurrent state without autograd history.

    Detaching at a window boundary is the truncation of truncated
    backpropagation through time: the state value carries over while gradients
    stop. ``None`` (no state yet) passes through unchanged.
    """
    if hidden is None:
        return None
    if not isinstance(hidden, list) or not all(isinstance(layer, torch.Tensor) for layer in hidden):
        msg = "Recurrent hidden state must be one list of per-layer tensors."
        raise TypeError(msg)
    return [layer.detach() for layer in hidden]


def _step_input(tensorizer: _RolloutTensorizer, batch: TransientBatch, current: torch.Tensor, index: int) -> torch.Tensor:
    """Assemble the model input of the batch's transition ``index`` from its given physical current state."""
    return tensorizer.assemble_step(current, batch.static, batch.boundary[:, index], batch.scalars, batch.t_n[:, index], batch.dt[:, index])


def _training_views(
    batch: TransientBatch, tensorizer: _RolloutTensorizer, scaled_delta: torch.Tensor, states: torch.Tensor, *, final_hidden: object | None
) -> TransientRollout:
    """
    Return the predicted ``states`` of a training rollout beside the stored next states, both also standardized.

    A non-finite state raises ``FloatingPointError``: the one check of the rollout, for which the host waits for the device once.
    """
    if not bool(states.isfinite().all().item()):
        msg = "Transient reconstruction produced non-finite state."
        raise FloatingPointError(msg)
    return TransientRollout(
        scaled_delta=scaled_delta,
        physical_prediction=states,
        physical_target=batch.next_state,
        normalized_prediction=tensorizer.scaling.encode_state(states),
        normalized_target=tensorizer.scaling.encode_state(batch.next_state),
        final_hidden=final_hidden,
    )


def teacher_forced_rollout(
    model: nn.Module,
    batch: TransientBatch,
    tensorizer: _RolloutTensorizer,
    *,
    model_kind: str,
    initial_hidden: object | None = None,
) -> TransientRollout:
    """
    Predict every transition from the state the batch feeds it, in one model call, so each predicted state is a one-step prediction.

    ``initial_hidden`` continues a hidden state from the preceding transitions of the same trajectory.
    """
    kind = _require_model_kind(model_kind)
    _require_initial_hidden(kind, initial_hidden)
    current = batch.fed_states()
    inputs = torch.stack([_step_input(tensorizer, batch, current[:, index], index) for index in range(batch.rollout_length)], dim=1)
    scaled_delta, final_hidden = _predict_sequence(model, inputs, kind=kind, hidden=initial_hidden)
    states, _ = tensorizer.reconstruct_next_state_diagnostic(current, scaled_delta)
    return _training_views(batch, tensorizer, scaled_delta, states, final_hidden=final_hidden)


def self_fed_rollout(
    model: nn.Module,
    batch: TransientBatch,
    tensorizer: _RolloutTensorizer,
    *,
    model_kind: str,
    initial_hidden: object | None = None,
) -> TransientRollout:
    """Autoregressively predict every admitted transition without detaching state; the views are the states the model was fed."""
    kind = _require_model_kind(model_kind)
    _require_initial_hidden(kind, initial_hidden)
    current, hidden = batch.state, initial_hidden
    deltas: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    for index in range(batch.rollout_length):
        delta, hidden = predict_step(model, _step_input(tensorizer, batch, current, index), model_kind=kind, hidden=hidden)
        current, _ = tensorizer.reconstruct_next_state_diagnostic(current, delta)
        deltas.append(delta)
        states.append(current)
    return _training_views(batch, tensorizer, torch.stack(deltas, dim=1), torch.stack(states, dim=1), final_hidden=hidden)


def autonomous_rollout(
    model: nn.Module,
    tensorizer: _RolloutTensorizer,
    *,
    state: torch.Tensor,
    static: torch.Tensor,
    boundary: torch.Tensor,
    scalars: torch.Tensor,
    t_n: torch.Tensor,
    dt: torch.Tensor,
    model_kind: str,
    initial_hidden: object | None = None,
    model_call: Callable[[Callable[[], object]], object] | None = None,
    transitions: torch.Tensor | None = None,
) -> AutonomousRollout:
    """
    Autonomously roll every case out from its own predictions and stop each case before non-finite feedback.

    The one rollout of training validation and of artifact inference. A case stops at the
    first step whose raw output, decoded increment or state holds a non-finite value; that
    step stays stored as evidence and the case's later steps are not computed (NaN). The
    other cases continue: a stopped case keeps its last finite state as model input, and
    its outputs are discarded, so no non-finite state is ever encoded. Finite
    values outside physical bounds are not stopped; only the tensorizer's own water bound changes them. Each batch row is one
    chain at one step: ``t_n`` and ``dt`` are ``[B, L]`` hours along it. With ``transitions`` ``[B]``
    a case also stops after its own number of steps, and the rollout ends with the last case that
    has a step left. The caller owns the gradient mode.
    """
    kind = _require_model_kind(model_kind)
    _require_initial_hidden(kind, initial_hidden)
    batch_size, length = boundary.shape[0], boundary.shape[1]
    output_shape = (batch_size, length, *state.shape[1:])
    scaled = state.new_full(output_shape, float("nan"))
    decoded = state.new_full(output_shape, float("nan"))
    states = state.new_full(output_shape, float("nan"))
    available = torch.zeros((batch_size, length), dtype=torch.bool, device=state.device)
    active = torch.ones(batch_size, dtype=torch.bool, device=state.device)
    current, hidden = state, initial_hidden
    for index in range(length):
        step_input = tensorizer.assemble_step(current, static, boundary[:, index], scalars, t_n[:, index], dt[:, index])
        delta, hidden = predict_step(model, step_input, model_kind=kind, hidden=hidden, model_call=model_call)
        next_state, decoded_delta = tensorizer.reconstruct_next_state_diagnostic(current, delta)
        keep = active.view(-1, 1, 1, 1)
        scaled[:, index] = torch.where(keep, delta, scaled[:, index])
        decoded[:, index] = torch.where(keep, decoded_delta, decoded[:, index])
        states[:, index] = torch.where(keep, next_state, states[:, index])
        available[:, index] = active
        finite = torch.stack([value.flatten(1).isfinite().all(1) for value in (delta, decoded_delta, next_state)]).all(0)
        active = active & finite if transitions is None else active & finite & (transitions > index + 1)
        if not bool(active.any().item()):
            break
        current = torch.where(active.view(-1, 1, 1, 1), next_state, current)
    return AutonomousRollout(scaled, decoded, states, available, hidden)
