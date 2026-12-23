"""Reflect physical training units left to right.

Responsibilities:
  - Flip the marked rows of one physical batch tensor along x
  - Negate the components that point along x and keep the coordinate channels

Design principles:
  - Both tasks solve equations that are symmetric under x -> L_x - x, so a reflected simulation is a simulation
  - The reflection acts on physical fields before any standardization, on inputs and targets alike
  - The caller's tensors are never changed, and unmarked rows keep their exact values

This module does NOT:
  - Decide which units are reflected; the unit sampler draws and persists that
  - Reflect validation, test or artifact data
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

# The x velocity and the off-diagonal permeability change sign under x -> L_x - x; every other field is even.
_ODD_FIELDS: Final = frozenset({"u", "Kxy"})
# The grid is uniform and stays in place, so its coordinate channels are kept.
_COORDINATES: Final = frozenset({"x", "y"})


def mirror_rows(values: torch.Tensor, rows: Sequence[int], *, fields: Sequence[str]) -> torch.Tensor:
    """
    Return a copy of ``values`` whose batch ``rows`` are reflected left to right.

    Parameters
    ----------
    values : torch.Tensor
        Physical fields ``[B, ..., C, Y, X]``, for a trajectory with its time axis between batch and channel.
    rows : Sequence[int]
        Batch rows to reflect, each as a whole.
    fields : Sequence[str]
        Names of the ``C`` channels in order.

    Returns
    -------
    torch.Tensor
        Tensor of the same shape, dtype and device.

    """
    index = torch.tensor(rows, dtype=torch.long, device=values.device)
    original = values[index]
    signs = values.new_tensor([-1.0 if name in _ODD_FIELDS else 1.0 for name in fields]).view(-1, 1, 1)
    mirrored = original.flip(-1) * signs
    kept = [channel for channel, name in enumerate(fields) if name in _COORDINATES]
    mirrored[..., kept, :, :] = original[..., kept, :, :]
    return values.index_copy(0, index, mirrored)
