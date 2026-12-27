"""Provide the spectral layer of the U-shaped models, which keeps every wave when it changes the grid.

Responsibilities:
  - Apply neuraloperator's spectral convolution on the grid of its input
  - Resample the result spectrally onto the grid of the output

Design principles:
  - The contraction, its weights and its state_dict keys are the library's; only the step to another grid is replaced
  - An unchanged grid gives the library's result bit for bit
  - Real-valued data only: the project never enables ``complex_data``

This module does NOT:
  - Choose modes or scalings or check that a grid holds them. ``learning_models_factory`` owns them
  - Resample the skip connections, which the library interpolates bicubically

Notes:
  Library step replaced here (neuraloperator 2.0.0):
    The library fills the output spectrum on the size of the input grid and lets the inverse transform pad or cut it. Along
    the last axis, a half spectrum, that keeps every wave, and only the highest one of an even grid changes its amplitude.
    Along the others it acts on the end, where the negative frequencies are stored: a smaller grid cuts them and a larger one
    reads them as other, positive frequencies.

"""

from collections.abc import Sequence
from typing import Any, cast

import torch
from neuralop.layers.spectral_convolution import SpectralConv


def _resize(field: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """
    Return the Fourier series of a real field on the nodes of a grid of ``shape``, without the waves that grid cannot hold.

    Each axis is resampled on its own as a real signal, whose half spectrum the inverse transform pads or cuts at the high
    frequencies, so no axis stores a negative frequency.
    """
    for axis, size in enumerate(shape, start=-len(shape)):
        points = field.shape[axis]
        if size == points:
            continue
        spectrum = torch.fft.rfft(field, dim=axis, norm="forward")
        coarser = min(points, size)
        if coarser % 2 == 0:
            # The wave at half of an even grid is one real coefficient there and a conjugate pair, stored once, on the finer grid.
            highest = spectrum.narrow(axis, coarser // 2, 1)
            highest.copy_(highest.real * (2.0 if size < points else 0.5))
        field = torch.fft.irfft(spectrum, n=size, dim=axis, norm="forward")
    return field


class ResizingSpectralConv(SpectralConv):
    """Spectral convolution whose output on another grid is its output on the input grid, resampled exactly."""

    def forward(self, x: torch.Tensor, output_shape: Sequence[int] | None = None) -> torch.Tensor:
        """
        Convolve on the grid of ``x`` and resample onto the output grid.

        Parameters
        ----------
        x : torch.Tensor
            Real input of shape ``(batch, in_channels, *grid)``.
        output_shape : Sequence[int] or None, optional
            Output grid; ``None`` scales the input grid by the layer's ``resolution_scaling_factor``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(batch, out_channels, *output_grid)``.

        """
        grid: Any = x.shape[2:]  # the library annotates its output_shape as a tuple of one integer
        if output_shape is None:
            scales = cast("Sequence[float] | None", self.resolution_scaling_factor) or [1.0] * len(grid)
            output_shape = [round(size * scale) for size, scale in zip(grid, scales, strict=True)]
        return _resize(super().forward(x, output_shape=grid), output_shape)
