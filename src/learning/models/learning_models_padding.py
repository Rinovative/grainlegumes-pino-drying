"""Provide the zero padding that puts the bed into the periodic box of the Fourier layers.

Responsibilities:
  - Pad a lifted field with zeros to the box that ``learning_models_factory.box_margins`` states
  - Cut the bed out of a field on that box again

Design principles:
  - The box is a fixed share longer than the bed, rounded to whole grid intervals, so the grids of one bed have the same period up to
    that rounding, at the maintained padding exactly
  - The interface is that of the library's ``DomainPadding``, whose place it takes in the built networks

This module does NOT:
  - Choose the padding or check that the box holds the modes. ``learning_models_factory`` owns both
"""

import torch
from torch import nn
from torch.nn import functional

from . import learning_models_factory as factory


class BoxPadding(nn.Module):
    """Zero padding of ``[..., y, x]`` to the box of ``box_margins`` around the bed."""

    def __init__(self, domain_padding: float) -> None:
        """Keep half the share by which the box exceeds the bed."""
        super().__init__()
        self.domain_padding = domain_padding
        self._bed: tuple[slice, slice] = (slice(None), slice(None))

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x`` in its box and remember where the bed lies for :meth:`unpad`."""
        height, width = x.shape[-2:]
        (above, below), (left, right) = (factory.box_margins(points, self.domain_padding) for points in (height, width))
        self._bed = (slice(above, above + height), slice(left, left + width))
        return functional.pad(x, (left, right, above, below))

    def unpad(self, x: torch.Tensor) -> torch.Tensor:
        """Return the bed of a field on the box of the last :meth:`pad`."""
        return x[(..., *self._bed)]
