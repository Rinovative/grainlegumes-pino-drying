"""Tensorize admitted physical transient batches into task-owned model inputs.

Responsibilities:
  - Validate and normalize one-step and rollout batch shapes and their time evidence
  - Assemble the selected input channels, the step channel ``dt``, and optional normalized time
  - Build teacher-forced sequence inputs from the stored reference states
  - Reconstruct absolute physical state from a predicted increment or next state, with the optional hard bound of
    non-negative grain water

Design principles:
  - The tensorizer is the sole owner of channel order and broadcast semantics
  - Both boundary endpoints and the step means remain independent model features
  - The equilibrium-water inputs come from the given current state alone, never from a reference value of a later time,
    and pass no gradient back to it
  - ``dt`` enters unscaled in hours; one hour is its fixed physical scale, never a fitted statistic
  - One sample row is one chain at one step: its ``dt`` is constant, ``t_n + dt`` ends at ``t_n+1`` within the
    rounding of its operands, and every transition starts at the time where the previous one ended, within the time
    tolerance alone
  - A batch's values are checked for finiteness once, at :meth:`TransientTensorizer.tensorize`, and a predicted state once per step
  - Physical evidence remains available beside scaled model tensors
  - Reference and teacher states are the stored states, never a cumulative sum of increments

This module does NOT:
  - Fit preprocessing statistics or invoke neuraloperator models
  - Create transitions, timesteps, or Dataset samples
  - Choose teacher-forcing or rollout curricula
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from src import datasets, domain
from src.learning.learning_temporal import apply_temporal_conditioning

from .learning_transient_contracts import STEP_CHANNEL, TransientTensorizerSpec, equilibrium_inputs, material_inputs, steps_end_at, times_agree

_STATE_CHANNELS = 4
_WATER_START = 2  # w_surf and w_int follow T and phi in the state contract
_STATIC_CHANNELS = 7
_BOUNDARY_CHANNELS = len(datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.step_boundary_conditioning)
_SCALAR_CHANNELS = len(datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.scalar_conditioning)
_SPATIAL_BATCH_RANK = 4
_SEQUENCE_BATCH_RANK = 5
_VECTOR_BATCH_RANK = 2


@dataclass(frozen=True, slots=True)
class TransientBatch:
    """
    Hold validated physical evidence and model-ready transient tensors.

    ``start_states`` ``[B,L,4,Y,X]`` are the perturbed current states the inputs were assembled from, set only where
    training perturbs them; ``state`` and ``next_state`` always hold the stored ones.
    """

    state: torch.Tensor
    next_state: torch.Tensor
    static: torch.Tensor
    boundary: torch.Tensor
    scalars: torch.Tensor
    t_n: torch.Tensor
    t_n_plus_1: torch.Tensor
    dt: torch.Tensor
    step_input: torch.Tensor
    sequence_input: torch.Tensor
    start_states: torch.Tensor | None = None

    @property
    def batch_size(self) -> int:
        """Return the physical sample count."""
        return int(self.state.shape[0])

    @property
    def rollout_length(self) -> int:
        """Return the normalized transition-window length."""
        return int(self.next_state.shape[1])


def _finite_tensor(value: Any, *, label: str) -> torch.Tensor:
    """Require one finite real floating tensor without copying it."""
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.is_complex():
        message = f"Transient {label} must be a real floating-point tensor."
        raise TypeError(message)
    if not bool(torch.isfinite(value).all().item()):
        message = f"Transient {label} contains non-finite values."
        raise ValueError(message)
    return value


def _require_shared_placement(
    values: tuple[tuple[str, torch.Tensor], ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Require every physical tensor to share scaler device and dtype."""
    for label, value in values:
        if value.device != device or value.dtype != dtype:
            message = f"Transient {label} must use scaler device/dtype {device}/{dtype}, got {value.device}/{value.dtype}."
            raise ValueError(message)


class TransientTensorizer:
    """Own the assembly of the selected transient inputs and physical reconstruction."""

    def __init__(
        self,
        spec: TransientTensorizerSpec,
        scaling: datasets.preprocessing.normalization.TrainScaling,
        *,
        nonnegative_water: bool = False,
        output: str = "increment",
    ) -> None:
        """Bind an input selection to matching Train-only scaling evidence and the run's ``model.nonnegative_water`` and ``model.output``."""
        if not isinstance(spec, TransientTensorizerSpec):
            message = "spec must be a TransientTensorizerSpec."
            raise TypeError(message)
        if not isinstance(scaling, datasets.preprocessing.normalization.TrainScaling) or scaling.task != "transient_drying":
            message = "scaling must be the transient Train scaling."
            raise TypeError(message)
        if scaling.preprocessing.get("tensorizer") != spec.as_dict():
            message = "Tensorizer and scaling artifact identities disagree."
            raise ValueError(message)
        self.spec = spec
        self.scaling = scaling
        self.nonnegative_water = nonnegative_water
        self.output = output

    def tensorize(self, raw: Mapping[str, Any]) -> TransientBatch:
        """Validate collated one-step/rollout evidence and assemble model tensors."""
        if not isinstance(raw, Mapping):
            message = "Transient batch must be a mapping."
            raise TypeError(message)
        state = _finite_tensor(raw.get("state"), label="state")
        next_state = _finite_tensor(raw.get("next_state"), label="next_state")
        static = _finite_tensor(raw.get("static"), label="static")
        boundary = _finite_tensor(raw.get("boundary"), label="boundary")
        scalars = _finite_tensor(raw.get("scalars"), label="scalars")
        time = raw.get("time")
        if not isinstance(time, Mapping):
            message = "Transient batch time must be a mapping."
            raise TypeError(message)
        t_n = _finite_tensor(time.get("t_n"), label="time.t_n")
        t_next = _finite_tensor(
            time.get("t_n_plus_1"),
            label="time.t_n_plus_1",
        )
        dt = _finite_tensor(time.get("dt"), label="time.dt")

        if state.ndim != _SPATIAL_BATCH_RANK or state.shape[1] != _STATE_CHANNELS:
            message = "Transient state must have shape [B,4,Y,X]."
            raise ValueError(message)
        batch_size, _, height, width = state.shape
        if min(batch_size, height, width) < 1:
            message = "Transient state axes must be non-empty."
            raise ValueError(message)
        if static.shape != (
            batch_size,
            _STATIC_CHANNELS,
            height,
            width,
        ):
            message = "Transient static conditioning must have shape [B,7,Y,X]."
            raise ValueError(message)
        if scalars.shape != (batch_size, _SCALAR_CHANNELS):
            message = f"Transient scalar conditioning must have shape [B,{_SCALAR_CHANNELS}]."
            raise ValueError(message)

        if next_state.ndim == _SPATIAL_BATCH_RANK:
            next_state = next_state.unsqueeze(1)
        if boundary.ndim == _VECTOR_BATCH_RANK:
            boundary = boundary.unsqueeze(1)
        if next_state.ndim != _SEQUENCE_BATCH_RANK:
            message = "Transient next_state must have shape [B,L,4,Y,X]."
            raise ValueError(message)
        rollout_length = int(next_state.shape[1])
        if next_state.shape != (
            batch_size,
            rollout_length,
            _STATE_CHANNELS,
            height,
            width,
        ):
            message = "Transient next_state channel or spatial shape is invalid."
            raise ValueError(message)
        if boundary.shape != (
            batch_size,
            rollout_length,
            _BOUNDARY_CHANNELS,
        ):
            message = f"Transient boundary conditioning must have shape [B,L,{_BOUNDARY_CHANNELS}]."
            raise ValueError(message)
        if rollout_length < 1:
            message = "Transient rollout length must be positive."
            raise ValueError(message)

        t_n = self._time_values(
            t_n,
            batch_size=batch_size,
            rollout_length=rollout_length,
            label="t_n",
        )
        t_next = self._time_values(
            t_next,
            batch_size=batch_size,
            rollout_length=rollout_length,
            label="t_n_plus_1",
        )
        dt = self._time_values(
            dt,
            batch_size=batch_size,
            rollout_length=rollout_length,
            label="dt",
        )
        placements = (
            ("state", state),
            ("next_state", next_state),
            ("static", static),
            ("boundary", boundary),
            ("scalars", scalars),
            ("time.t_n", t_n),
            ("time.t_n_plus_1", t_next),
            ("time.dt", dt),
        )
        _require_shared_placement(
            placements,
            device=self.scaling.device,
            dtype=self.scaling.dtype,
        )
        if not bool((dt > domain.time_axis.TIME_TOLERANCE_H).all()) or not times_agree(dt, dt[:, :1]) or not steps_end_at(t_n, dt, t_next):
            message = "Transient time evidence must hold one positive step per sample with dt = t_n_plus_1 - t_n."
            raise ValueError(message)
        if not times_agree(t_next[:, :-1], t_n[:, 1:]):
            message = "Transient time evidence must be one chain per sample: every t_n must equal the previous t_n_plus_1."
            raise ValueError(message)

        sequence_input = self.sequence_inputs(
            current_states=torch.cat((state.unsqueeze(1), next_state[:, :-1]), dim=1),
            static=static,
            boundary=boundary,
            scalars=scalars,
            t_n=t_n,
            dt=dt,
        )
        return TransientBatch(
            state=state,
            next_state=next_state,
            static=static,
            boundary=boundary,
            scalars=scalars,
            t_n=t_n,
            t_n_plus_1=t_next,
            dt=dt,
            step_input=sequence_input[:, 0],
            sequence_input=sequence_input,
        )

    @staticmethod
    def _time_values(
        value: torch.Tensor,
        *,
        batch_size: int,
        rollout_length: int,
        label: str,
    ) -> torch.Tensor:
        """Normalize collated scalar/sequence time values to [B,L]."""
        if value.ndim == 1 and value.shape == (batch_size,):
            value = value.unsqueeze(1)
        expected = (batch_size, rollout_length)
        if value.shape != expected:
            message = f"Transient {label} must have shape {expected}, got {tuple(value.shape)}."
            raise ValueError(message)
        return value

    def sequence_inputs(
        self,
        *,
        current_states: torch.Tensor,
        static: torch.Tensor,
        boundary: torch.Tensor,
        scalars: torch.Tensor,
        t_n: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble every transition ``[B,L]`` from its given physical current state."""
        inputs = [
            self.assemble_step(
                current_state=current_states[:, step],
                static=static,
                boundary=boundary[:, step],
                scalars=scalars,
                t_n=t_n[:, step],
                dt=dt[:, step],
            )
            for step in range(current_states.shape[1])
        ]
        return torch.stack(inputs, dim=1)

    def assemble_step(
        self,
        current_state: torch.Tensor,
        static: torch.Tensor,
        boundary: torch.Tensor,
        scalars: torch.Tensor,
        t_n: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:
        """
        Assemble one model step from physical current-interval evidence.

        ``dt`` holds each sample's model step in hours and fills the step channel unscaled. The equilibrium-water inputs
        come from ``current_state``, so a self-fed rollout derives them from its own prediction at every step. They are
        inputs, not a differentiable path: their slopes reach 1e6 near the humidity bounds and would multiply from step
        to step, so the state is detached before they are computed and the gradient reaches an earlier state only
        through the state channels themselves.

        Finite values and a positive step are the caller's: :meth:`tensorize` and the inference request admit the evidence
        once, and every rollout stops at a non-finite state before it feeds it back.
        """
        if current_state.ndim != _SPATIAL_BATCH_RANK or current_state.shape[1] != _STATE_CHANNELS:
            message = "current_state must have shape [B,4,Y,X]."
            raise ValueError(message)
        batch_size, _, height, width = current_state.shape
        if static.shape != (
            batch_size,
            _STATIC_CHANNELS,
            height,
            width,
        ):
            message = "static must have shape [B,7,Y,X]."
            raise ValueError(message)
        if boundary.shape != (batch_size, _BOUNDARY_CHANNELS):
            message = f"boundary must have shape [B,{_BOUNDARY_CHANNELS}]."
            raise ValueError(message)
        if scalars.shape != (batch_size, _SCALAR_CHANNELS):
            message = f"scalars must have shape [B,{_SCALAR_CHANNELS}]."
            raise ValueError(message)
        if t_n.shape != (batch_size,) or dt.shape != (batch_size,):
            message = "t_n and dt must have shape [B]."
            raise ValueError(message)
        _require_shared_placement(
            (
                ("current_state", current_state),
                ("static", static),
                ("boundary", boundary),
                ("scalars", scalars),
                ("t_n", t_n),
                ("dt", dt),
            ),
            device=self.scaling.device,
            dtype=self.scaling.dtype,
        )

        state_encoded = self.scaling.encode_state(current_state)
        static_encoded = self.scaling.encode_static(static)
        scalar_encoded = self.scaling.encode_scalars(material_inputs(scalars, self.scaling.group("scalar").names))
        equilibrium = equilibrium_inputs(current_state.detach(), static, scalars, self.scaling.group("equilibrium").names)
        equilibrium_encoded = self.scaling.encode_equilibrium(equilibrium)
        boundary_encoded = self.scaling.encode_boundary(boundary)
        named: dict[str, torch.Tensor] = {}
        for index, name in enumerate(self.scaling.group("state").names):
            named[name] = state_encoded[:, index]
        for index, name in enumerate(self.scaling.group("static").names):
            named[name] = static_encoded[:, index]
        for index, name in enumerate(self.scaling.group("equilibrium").names):
            named[name] = equilibrium_encoded[:, index]
        for index, name in enumerate(field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.step_boundary_conditioning):
            named[name] = (
                boundary_encoded[:, index]
                .view(
                    batch_size,
                    1,
                    1,
                )
                .expand(batch_size, height, width)
            )
        for index, name in enumerate(self.scaling.group("scalar").names):
            named[name] = (
                scalar_encoded[:, index]
                .view(
                    batch_size,
                    1,
                    1,
                )
                .expand(batch_size, height, width)
            )
        named[STEP_CHANNEL] = dt.view(batch_size, 1, 1).expand(batch_size, height, width)

        normalized_time = apply_temporal_conditioning(
            t_n,
            self.spec.temporal_conditioning,
            configured_regular_horizon=self.scaling.regular_horizon,
        )
        if normalized_time is not None:
            named["normalized_current_time"] = normalized_time.view(
                batch_size,
                1,
                1,
            ).expand(batch_size, height, width)

        return torch.stack(
            [named[name] for name in self.spec.model_channel_names],
            dim=1,
        )

    def unbounded_next_state(self, current: torch.Tensor, output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the next state before the water bound and the decoded increment of raw model outputs ``[B,4,Y,X]`` or ``[B,L,4,Y,X]``.

        The output is the scaled increment or, with the output form ``state``, the next state in the scaling of the state inputs, which
        does not contain the current state; its increment is their difference.
        """
        if self.output == "state":
            state = self.scaling.decode_state(output)
            return state, state - current
        increment = self.scaling.decode_delta(output)
        return current + increment, increment

    def _next_state(self, current: torch.Tensor, output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the next state and the decoded increment of one raw model output, the one place where every loss, rollout and prediction forms them.

        With ``nonnegative_water`` a finite negative ``w_surf`` or ``w_int`` of :meth:`unbounded_next_state` becomes zero and
        passes no gradient; a non-finite value stays, so it remains evidence of a divergence. The increment is never bounded.
        """
        result, increment = self.unbounded_next_state(current, output)
        if self.nonnegative_water:
            water = result[:, _WATER_START:]
            result = torch.cat((result[:, :_WATER_START], torch.where(water.isfinite(), water.clamp_min(0.0), water)), dim=1)
        return result, increment

    def reconstruct_next_state(
        self,
        current_state: torch.Tensor,
        scaled_delta: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return the finite physical next state from a raw model output.

        A non-finite output or an overflow makes the state non-finite and raises ``FloatingPointError``, the one check per step.
        """
        result, _ = self.reconstruct_next_state_diagnostic(current_state, scaled_delta)
        if not bool(torch.isfinite(result).all().item()):
            message = "Transient reconstruction produced non-finite state."
            raise FloatingPointError(message)
        return result

    def reconstruct_next_state_diagnostic(
        self,
        current_state: torch.Tensor,
        scaled_delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the next state and the decoded increment with their IEEE values unchanged; the decoded increment is never bounded."""
        if current_state.ndim != _SPATIAL_BATCH_RANK or current_state.shape[1] != _STATE_CHANNELS or scaled_delta.shape != current_state.shape:
            message = "Transient reconstruction requires matching [B,4,Y,X] tensors."
            raise ValueError(message)
        _require_shared_placement(
            (("current state", current_state), ("scaled delta", scaled_delta)),
            device=self.scaling.device,
            dtype=self.scaling.dtype,
        )
        return self._next_state(current_state, scaled_delta)
