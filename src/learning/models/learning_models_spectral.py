"""Provide the grid changes of the U-shaped models: a spectral layer that keeps every wave and a pass that returns to equal grids.

Responsibilities:
  - Apply neuraloperator's spectral convolution on the grid of its input
  - Resample the result and the skips inside the layer spectrally onto the grid of the output
  - Run the layers of a U-NO so that every layer lands on the grid of its level, every layer but the last applies the activations
    of the library's block, and every horizontal skip joins one grid

Design principles:
  - The contraction, the modules, their weights and their state_dict keys are the library's; only the step to another grid is replaced
  - An unchanged grid gives the library's result bit for bit
  - A horizontal skip is never interpolated; layers of different grids fail to join
  - Real-valued data only: the project never enables ``complex_data``

This module does NOT:
  - Choose modes, levels or skips or check that a grid holds the modes. ``learning_models_factory`` owns them

Notes:
  Library step replaced here (neuraloperator 2.0.0):
    The library fills the output spectrum on the size of the input grid and lets the inverse transform pad or cut it. Along
    the last axis, a half spectrum, that keeps every wave, and only the highest one of an even grid changes its amplitude.
    Along the others it acts on the end, where the negative frequencies are stored: a smaller grid cuts them and a larger one
    reads them as other, positive frequencies. The skips inside the layer it interpolates bicubically with aligned corners, which
    shifts them against the periodic nodes of the spectral path.
  Library pass replaced here:
    The library halves and doubles the size it finds, so 45 nodes return as 22 and 44, and it interpolates the skip of 45 onto 44.
    Every layer is a block of one layer, which skips its two activations because it takes itself for the last of the network.

"""

from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.models import UNO

from . import learning_models_factory as factory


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
    """Spectral convolution whose output on another grid is its output on the input grid, resampled exactly like the skips beside it."""

    def transform(self, x: torch.Tensor, output_shape: Sequence[int] | None = None) -> torch.Tensor:
        """Return a field of the input grid resampled onto the output grid of :meth:`forward`; the library's block passes its skips through it."""
        if output_shape is None:
            scales = cast("Sequence[float] | None", self.resolution_scaling_factor) or [1.0] * (x.ndim - 2)
            output_shape = [round(size * scale) for size, scale in zip(x.shape[2:], scales, strict=True)]
        return _resize(x, output_shape)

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
        return self.transform(super().forward(x, output_shape=grid), output_shape)


class LevelUNO(UNO):
    """Neuraloperator U-NO whose layers land on the grids of their levels, so a grid of odd size returns to itself at every level."""

    def __init__(self, *, levels: Sequence[int], **options: Any) -> None:
        """Build the library network of ``options``, whose layer ``i`` ends ``levels[i]`` halvings below the own grid."""
        super().__init__(**options)
        self.levels = tuple(levels)

    def run_layer(self, index: int, x: torch.Tensor, grid: list[int]) -> torch.Tensor:
        """
        Return the output of feed-forward layer ``index`` on ``grid``, after both activations of its block unless it is the last of the network.

        A block of one layer takes layer 0 for the last and skips them; -1 names the same weights and norms and applies them.
        """
        own = 0 if index == len(self.levels) - 1 else -1
        return cast("torch.Tensor", self.fno_blocks[index](x, index=own, output_shape=grid))

    def forward(self, x: torch.Tensor, run_layer: Callable[[int, torch.Tensor, list[int]], torch.Tensor] | None = None) -> torch.Tensor:
        """
        Predict one field per case.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, in_channels, y, x)``.
        run_layer : Callable or None, optional
            Replacement of :meth:`run_layer`, with which the U-RNO runs its recurrent layers.

        Returns
        -------
        torch.Tensor
            Predictions of shape ``(batch, out_channels, y, x)``.

        """
        network = cast("Any", self)  # the library annotates none of its attributes
        run = run_layer or self.run_layer
        if network.positional_embedding is not None:
            x = network.positional_embedding(x)
        x = network.lifting(x)
        if network.domain_padding is not None:
            x = network.domain_padding.pad(x)
        grids = factory.level_grids(x.shape[-2:], max(self.levels))
        skips: dict[int, torch.Tensor] = {}
        for index, level in enumerate(self.levels):
            if index in network.horizontal_skips_map:
                x = torch.cat([x, skips[network.horizontal_skips_map[index]]], dim=1)
            x = run(index, x, grids[level])
            if str(index) in network.horizontal_skips:
                skips[index] = network.horizontal_skips[str(index)](x)
        if network.domain_padding is not None:
            x = network.domain_padding.unpad(x)
        return cast("torch.Tensor", network.projection(x))
