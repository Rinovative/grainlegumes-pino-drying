"""Perturb the teacher-forced start states of the normal part of a drying training with smooth random fields.

Responsibilities:
  - Fit the Train standard deviation of every state channel's one-step increment at each trained model step
  - Draw one seed per unit of an update group from a private persisted generator
  - Add smooth unit-variance random fields, scaled by the strength and that deviation, to every start state of a unit
  - Keep the perturbed relative humidity and water inside their physical bounds

Design principles:
  - A unit's fields depend only on its own seed and length, so the memory microbatch split and its padding cannot change them
  - Only what the model is fed is perturbed; the targets stay the stored next states, so the model learns to correct
  - The fit sees the selected Train cases only, each with equal weight

This module does NOT:
  - Perturb validation, inference or the rollout part
  - Assemble model inputs or compute losses
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import torch

from src import datasets, domain

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

_STATE_CHANNELS: Final = 4  # T, phi, w_surf and w_int in contract order
# Cosine modes per axis: 0 to 8 half waves over the bed, each with an independent standard normal amplitude.
_MODES: Final = 9
_PHI_BOUNDS: Final = (0.0, 1.0)
_SEED_LIMIT: Final = 2**62


def fit_increment_std(
    cases: Iterable[datasets.contracts.transient.StoredTransientCase], *, time_steps_h: Sequence[float]
) -> dict[float, tuple[float, ...]]:
    """
    Return each model step's population standard deviation of the one-step increment per state channel.

    Parameters
    ----------
    cases : Iterable[StoredTransientCase]
        Each selected Train case once; every case weighs one and its increments weigh equally within it.
    time_steps_h : Sequence[float]
        Trained model steps in hours; increments start at every stored regular state.

    Returns
    -------
    dict[float, tuple[float, ...]]
        Model step to the physical standard deviations of ``T``, ``phi``, ``w_surf`` and ``w_int``.

    Raises
    ------
    ValueError
        If no case is long enough for one of the steps, or a step is no whole multiple of a stored interval.

    """
    moments = {float(step): datasets.preprocessing.normalization.CaseWeightedMoments(_STATE_CHANNELS) for step in time_steps_h}
    for case in cases:
        states = torch.from_numpy(case.states)
        for step, moment in moments.items():
            stride = domain.time_axis.step_stride(step, case.stored_interval_h)
            if states.shape[0] > stride:
                moment.update((states[stride:] - states[:-stride]).transpose(0, 1))
                moment.close_case()
    return {step: tuple(moment.statistics()[1].tolist()) for step, moment in moments.items()}


def _smooth_fields(amplitudes: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
    """Return the cosine sums ``[..., Y, X]`` of mode amplitudes ``[..., K, K]``, each scaled to unit root mean square."""

    def basis(points: int) -> torch.Tensor:
        positions = torch.linspace(0.0, math.pi, points, dtype=amplitudes.dtype, device=amplitudes.device)
        return torch.cos(positions[:, None] * torch.arange(_MODES, dtype=amplitudes.dtype, device=amplitudes.device))

    fields = basis(height) @ amplitudes @ basis(width).T
    return fields / fields.square().mean(dim=(-2, -1), keepdim=True).sqrt()


class StartStateNoise:
    """
    Own the start-state perturbation of one training and its random stream, which the training adapter saves.

    Parameters
    ----------
    strength : float
        ``training.start_state_noise``, the positive factor on the increment deviation.
    increment_std : Mapping[float, Sequence[float]]
        Result of :func:`fit_increment_std` for the run's Train cases and model steps.
    seed : int
        Seed of the private generator.

    """

    def __init__(self, *, strength: float, increment_std: Mapping[float, Sequence[float]], seed: int) -> None:
        """Bind the fitted deviations and start the private generator."""
        self.strength = strength
        self.increment_std = increment_std
        self.generator = torch.Generator().manual_seed(seed)

    def draw(self, units: int) -> tuple[int, ...]:
        """Return the field seeds of one update group's units in group order."""
        return tuple(torch.randint(_SEED_LIMIT, (units,), generator=self.generator).tolist())

    def perturb(self, states: torch.Tensor, *, lengths: Sequence[int], seeds: Sequence[int], steps_h: Sequence[float]) -> torch.Tensor:
        """
        Return the perturbed start states of whole units.

        Parameters
        ----------
        states : torch.Tensor
            Stored start states ``[U, L, 4, Y, X]``; every transition gets its own four fields.
        lengths : Sequence[int]
            Transitions of every unit, the longest ``L``. The states after them are padding and get an arbitrary field.
        seeds : Sequence[int]
            One drawn seed per unit.
        steps_h : Sequence[float]
            Model step of every unit in hours.

        Returns
        -------
        torch.Tensor
            New tensor with ``phi`` in [0, 1] and non-negative ``w_surf`` and ``w_int``.

        """
        channels, height, width = states.shape[2:]
        # A unit draws exactly its own length: torch's last normals of a draw depend on the size of the whole draw.
        drawn = [
            torch.randn((length, channels, _MODES, _MODES), generator=torch.Generator().manual_seed(seed))
            for length, seed in zip(lengths, seeds, strict=True)
        ]
        amplitudes = torch.nn.utils.rnn.pad_sequence(drawn, batch_first=True, padding_value=1.0).to(states)
        deviation = states.new_tensor([self.increment_std[step] for step in steps_h]).view(-1, 1, channels, 1, 1)
        noise = self.strength * deviation * _smooth_fields(amplitudes, height=height, width=width)
        temperature, phi, water = (states + noise).split((1, 1, 2), dim=2)
        return torch.cat((temperature, phi.clamp(*_PHI_BOUNDS), water.clamp_min(0.0)), dim=2)
