"""Protect explicit transient teacher-forced and autonomous rollout behavior.

Responsibilities:
  - Check RNO hidden-state boundaries and differentiable autonomous feedback
  - Check carried, detached RNO state across truncated windows
  - Check that every rollout compares against the stored states, not a float32 cumulative sum
  - Check the per-case stop of the autonomous rollout before non-finite feedback

Design principles:
  - Hidden state persists within a rollout, continues only from an explicit carried state

This module does NOT:
  - Select training budgets or publish evaluation artifacts
"""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch
from torch import nn

from src.learning.transient.learning_transient_rollout import (
    autonomous_rollout,
    detach_hidden,
    self_fed_rollout,
    teacher_forced_rollout,
)
from src.learning.transient.learning_transient_tensorizer import TransientBatch


class _Scaling:
    def encode_state(self, value: torch.Tensor) -> torch.Tensor:
        return value


class _Tensorizer:
    scaling = _Scaling()

    def reconstruct_next_state_diagnostic(self, current_state: torch.Tensor, scaled_delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return current_state + scaled_delta, scaled_delta

    def assemble_step(
        self, current_state: torch.Tensor, static: torch.Tensor, boundary: torch.Tensor, scalars: torch.Tensor, t_n: torch.Tensor, dt: torch.Tensor
    ) -> torch.Tensor:
        del static, boundary, scalars, t_n
        return torch.cat((current_state, dt.view(-1, 1, 1, 1).expand_as(current_state[:, :1])), dim=1)


def _batch_from_states(states: torch.Tensor) -> TransientBatch:
    """Return one batch over stored hourly states ``[B, L + 1, 4, 1, 1]``."""
    rows, length = states.shape[0], states.shape[1] - 1
    t_n = torch.arange(length, dtype=torch.float32).view(1, length).expand(rows, length)
    return TransientBatch(
        state=states[:, 0],
        next_state=states[:, 1:],
        static=torch.zeros(rows, 7, 1, 1),
        boundary=torch.zeros(rows, length, 7),
        scalars=torch.zeros(rows, 9),
        t_n=t_n,
        t_n_plus_1=t_n + 1.0,
        dt=torch.ones(rows, length),
    )


def _batch(length: int = 3) -> TransientBatch:
    """Return stored states that rise by one per transition from zero."""
    return _batch_from_states(torch.arange(length + 1, dtype=torch.float32).view(1, length + 1, 1, 1, 1).expand(1, length + 1, 4, 1, 1))


class _Operator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value[:, :4] * self.weight + 1.0


def test_self_fed_rollout_keeps_feedback_differentiable() -> None:
    """Feed reconstructed predictions into later transitions without detach."""
    model = _Operator()
    rollout = self_fed_rollout(model, _batch(), _Tensorizer(), model_kind="fno")
    assert rollout.scaled_delta.shape == (1, 3, 4, 1, 1)
    assert torch.allclose(rollout.scaled_delta[:, 1], torch.full((1, 4, 1, 1), 1.5))
    rollout.physical_prediction[:, -1].sum().backward()
    assert model.weight.grad is not None
    # With w = 0.5 and c0 = 0 each channel runs d_i = w * c_i + 1 and c_{i+1} = c_i + d_i, so c = (0, 1, 2.5), and the
    # terminal state is d_0 + d_1 + d_2. Differentiating through the fed-back state gives dc_1/dw = 0,
    # dd_1/dw = c_1 + w * dc_1/dw = 1, dc_2/dw = 1 and dd_2/dw = c_2 + w * dc_2/dw = 3, so 0 + 1 + 3 = 4 per channel
    # and 16 over four channels. Detached feedback would give dd_2/dw = c_2 = 2.5 and 14.
    assert model.weight.grad.item() == pytest.approx(16.0)


def test_rollout_reference_is_the_stored_next_states_where_a_float32_cumsum_differs() -> None:
    """
    Roll out over stored states whose float32 increments do not add back to them.

    Validation and checkpoint selection compare against ``physical_target``; it must be the
    stored states exactly, never the initial state plus a cumulative sum of increments.
    """
    stored = torch.tensor((0.35, 0.000123, 0.0001), dtype=torch.float32).view(1, 3, 1, 1, 1).expand(1, 3, 4, 1, 1)
    increments = stored[:, 1:] - stored[:, :-1]
    assert not torch.equal(stored[:, :1] + increments.cumsum(dim=1), stored[:, 1:])
    batch = _batch_from_states(stored)
    for rollout in (
        teacher_forced_rollout(_Operator(), batch, _Tensorizer(), model_kind="fno"),
        self_fed_rollout(_Operator(), batch, _Tensorizer(), model_kind="fno"),
    ):
        assert torch.equal(rollout.physical_target, stored[:, 1:])
        assert torch.equal(rollout.normalized_target, stored[:, 1:])


def _slice(batch: TransientBatch, start: int, length: int) -> TransientBatch:
    """Return one consecutive window whose initial state is the stored state at ``start``."""
    stop = start + length
    return TransientBatch(
        state=batch.state if start == 0 else batch.next_state[:, start - 1],
        next_state=batch.next_state[:, start:stop],
        static=batch.static,
        boundary=batch.boundary[:, start:stop],
        scalars=batch.scalars,
        t_n=batch.t_n[:, start:stop],
        t_n_plus_1=batch.t_n_plus_1[:, start:stop],
        dt=batch.dt[:, start:stop],
    )


class _StateRNO(nn.Module):
    """Accumulate weighted inputs in a one-layer tensor state; each prediction is the new state."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.calls = 0

    def forward(self, value: torch.Tensor, *, init_hidden_states: object | None, return_hidden_states: bool, keep_states_padded: bool) -> Any:
        assert return_hidden_states is True
        assert keep_states_padded is True
        self.calls += 1
        states = (value[:, :, :4] * self.weight).cumsum(dim=1)
        if init_hidden_states is not None:
            states = states + cast("list[torch.Tensor]", init_hidden_states)[0].unsqueeze(1)
        return states, [states[:, -1]]


def test_rno_state_carries_across_windows_with_truncated_gradients() -> None:
    """A window is one network call; continuing its last state reproduces one long pass while the carried state has no history."""
    model = _StateRNO()
    full = teacher_forced_rollout(model, _batch(4), _Tensorizer(), model_kind="rno")
    first = teacher_forced_rollout(model, _slice(_batch(4), 0, 2), _Tensorizer(), model_kind="rno")
    carried = detach_hidden(first.final_hidden)
    second = teacher_forced_rollout(model, _slice(_batch(4), 2, 2), _Tensorizer(), model_kind="rno", initial_hidden=carried)

    assert model.calls == 3
    assert torch.allclose(torch.cat((first.scaled_delta, second.scaled_delta), dim=1), full.scaled_delta)
    assert all(not layer.requires_grad for layer in cast("list[torch.Tensor]", carried))
    second.scaled_delta.sum().backward()
    assert model.weight.grad is not None
    # Outputs c + w*x2 and c + w*x2 + w*x3 over four channels with inputs 2 and 3 give 4 * (2*2 + 3) = 28;
    # an untruncated state c = w*(0 + 1) would add 8.
    assert model.weight.grad.item() == pytest.approx(28.0)


class _OneCaseBlowsUp(nn.Module):
    """Add one per step; case 1 returns infinity once its state reaches 2, while case 2 leaves the physical bounds."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        delta = torch.ones_like(value[:, :4])
        delta[2] = -5.0
        return torch.where((torch.arange(value.shape[0]) == 1).view(-1, 1, 1, 1) & (value[:, :1] >= 2.0), torch.inf, delta)


def test_autonomous_rollout_stops_only_the_non_finite_case_and_keeps_its_evidence() -> None:
    """One of three cases turns non-finite mid-trajectory; it stops there, the other two complete unclamped."""
    length = 4
    state = torch.zeros(3, 4, 1, 1)
    rollout = autonomous_rollout(
        _OneCaseBlowsUp(),
        _Tensorizer(),
        state=state,
        static=torch.zeros(3, 7, 1, 1),
        boundary=torch.zeros(3, length, 7),
        scalars=torch.zeros(3, 9),
        t_n=torch.zeros(3, length),
        dt=torch.ones(3, length),
        model_kind="fno",
    )

    assert rollout.prediction_available.tolist() == [[True] * 4, [True, True, True, False], [True] * 4]
    assert rollout.physical_prediction[0, :, 0, 0, 0].tolist() == [1.0, 2.0, 3.0, 4.0]
    # The first non-finite state stays as evidence; the uncomputed rest is NaN.
    assert torch.isinf(rollout.physical_prediction[1, 2]).all()
    assert torch.isnan(rollout.physical_prediction[1, 3]).all()
    # A finite physical-bound violation (negative moisture) neither stops nor is clamped.
    assert rollout.physical_prediction[2, :, 2, 0, 0].tolist() == [-5.0, -10.0, -15.0, -20.0]
    assert int(rollout.prediction_available.any(0).sum()) == length
