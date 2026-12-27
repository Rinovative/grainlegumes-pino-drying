"""Exercise the spectral layer of the U-shaped models where it changes the grid.

Responsibilities:
  - Check that waves of both tilts and constants pass a halving, a kept and a doubled grid with one amplitude
  - Check that a changed grid gives the unchanged grid's output sampled on the new nodes, and that a kept grid is the library's result
  - Check that the mode limit of the model factory admits exactly the modes that a grid change keeps apart and trains
  - Check that a U-NO and a U-RNO with symmetric spectral weights treat a mirrored field as the mirrored field

Design principles:
  - Expected fields come from the formula of the wave or a direct Fourier sum, never from the resize under test
  - The mirror is the periodic one of the discrete Fourier transform; the bicubic skips and the zero padding do not share it and are switched off

This module does NOT:
  - Test the modes a layer keeps on an unchanged grid; the library owns them
"""

import math
from contextlib import nullcontext
from typing import Any

import pytest
import torch
from neuralop.layers.spectral_convolution import SpectralConv

from src.learning.models import learning_models_factory as factory
from src.learning.models import learning_models_spectral as spectral

_SHAPES = [(16, 20), (15, 21), (16, 21)]


def _wave(shape: tuple[int, ...], ky: int, kx: int) -> torch.Tensor:
    """Return ``cos(2 pi (ky y + kx x) + 0.4)`` on the nodes of one period, as ``[1, 1, y, x]``."""
    y, x = (torch.arange(size, dtype=torch.float32) / size for size in shape)
    return torch.cos(2.0 * math.pi * (ky * y[:, None] + kx * x[None, :]) + 0.4)[None, None]


def _sampled(field: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Return the Fourier series of ``field`` summed directly at the nodes of a grid of ``shape``."""
    bases = []
    for size, points in zip(shape, field.shape[-2:], strict=True):
        frequencies = torch.fft.fftfreq(points, 1.0 / points, dtype=torch.float64)
        basis = torch.exp(2j * math.pi * torch.outer(torch.arange(size, dtype=torch.float64) / size, frequencies))
        if points % 2 == 0:
            # Half of an even axis stands for both signs of its highest frequency, which together are a cosine.
            basis[:, points // 2] = basis[:, points // 2].real
        bases.append(basis)
    return torch.einsum("bcij,yi,xj->bcyx", torch.fft.fft2(field.to(torch.float64), norm="forward"), *bases).real.to(field.dtype)


def _layer(modes: tuple[int, int], scale: float, **options: Any) -> spectral.ResizingSpectralConv:
    """Return one seeded layer with two input channels and three output channels."""
    torch.manual_seed(0)
    return spectral.ResizingSpectralConv(2, 3, modes, resolution_scaling_factor=[scale, scale], **options)


@pytest.mark.parametrize("scale", [1.0, 0.5, 2.0])
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize(("ky", "kx"), [(3, 2), (-3, 2), (0, 0)], ids=["rising", "falling", "constant"])
def test_a_wave_of_either_tilt_and_a_constant_pass_every_grid_change(ky: int, kx: int, shape: tuple[int, int], scale: float) -> None:
    """With unit weights each kept wave comes out as itself on the new grid; the library's layer loses the falling one."""
    layer = spectral.ResizingSpectralConv(1, 1, (7, 7), resolution_scaling_factor=[scale, scale], bias=False)
    with torch.no_grad():
        layer.weight.tensor.fill_(1.0)
        output = layer(_wave(shape, ky, kx))
    expected = _wave(tuple(round(size * scale) for size in shape), ky, kx)
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("target", [(8, 10), (7, 11), (32, 40), (33, 10)])
def test_a_changed_grid_samples_the_output_of_the_unchanged_grid(target: tuple[int, int]) -> None:
    """The kept modes fit every grid, so both outputs are one Fourier series; at 8 rows and 10 columns they reach half of the even grid."""
    modes = (min(8, target[0]), 10)
    layer, library = _layer(modes, 0.5), SpectralConv(2, 3, modes)
    library.load_state_dict(layer.state_dict())
    x = torch.randn(2, 2, 16, 20, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        torch.testing.assert_close(layer(x, output_shape=target), _sampled(library(x), target), atol=1e-4, rtol=0.0)
        # A field that fills its even input grid keeps its highest wave as well when the grid grows.
        coarse = torch.randn(2, 2, 8, 10, generator=torch.Generator().manual_seed(2))
        torch.testing.assert_close(layer(coarse, output_shape=(16, 21)), _sampled(library(coarse), (16, 21)), atol=1e-4, rtol=0.0)


@pytest.mark.parametrize("shape", _SHAPES)
def test_an_unchanged_grid_gives_the_library_result_bit_for_bit(shape: tuple[int, int]) -> None:
    """A layer that keeps its grid is the library's layer, whether the scale or the caller names that grid."""
    layer, library = _layer((8, 8), 1.0), SpectralConv(2, 3, (8, 8))
    library.load_state_dict(layer.state_dict())
    x = torch.randn(2, 2, *shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.equal(layer(x), library(x))
        assert torch.equal(layer(x, output_shape=shape), library(x))


@pytest.mark.parametrize(
    ("modes", "fits"),
    [((8, 10), True), ((9, 10), False), ((8, 12), False)],
    ids=["fill-the-coarser-grid", "row-too-many", "column-too-many"],
)
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_the_mode_limit_admits_what_a_grid_change_trains(modes: tuple[int, int], fits: bool, scale: float) -> None:
    """
    Halving 16 x 20 and doubling 8 x 10 both pass through 8 x 10, which holds 8 rows and 6 columns of coefficients.

    Every weight admitted there gets a gradient. A further column gets none, and a ninth row gets none when the grid is
    doubled; when it is halved, that row and its opposite fall on one row of the coarser grid, which cannot tell them apart.
    """
    shape = (16, 20) if scale < 1.0 else (8, 10)
    layer = _layer(modes, scale)
    layer(torch.randn(2, 2, *shape, generator=torch.Generator().manual_seed(1))).square().sum().backward()
    gradient = layer.weight.tensor.grad
    assert gradient is not None
    if modes[0] != 9 or scale > 1.0:
        assert bool((gradient.abs() > 1e-5 * gradient.abs().max()).all()) is fits

    schedule = [[scale] * 2, [1, 1], [1, 1], [1, 1], [1 / scale] * 2]
    params = {"modes_y": modes[0], "modes_x": modes[1], "n_layers": 5, "mode_ratio": 0.5, "uno_scalings": schedule}
    config = {"task": "transient_drying", "model": {"kind": "uno", "params": params}}
    with nullcontext() if fits else pytest.raises(ValueError, match=r"block 0 modes_[yx]=.* exceeds"):
        factory.validate_transient_model_spatial_shape(config, shape)


@pytest.mark.parametrize("kind", ["uno", "urno"])
def test_a_u_shaped_model_with_symmetric_weights_prefers_no_direction(kind: str) -> None:
    """The model of the mirrored field is the mirrored model output, through every halving, doubling and recurrent layer."""
    torch.manual_seed(0)
    params = {"modes_x": 8, "modes_y": 8, "hidden_channels": 4, "n_layers": 7, "positional_embedding": None, "domain_padding": None}
    model = factory.resolve_model_kind(kind).builder(in_channels=3, out_channels=2, **params)
    layers = [module for module in model.modules() if isinstance(module, SpectralConv)]
    network: Any = getattr(model, "network", model)
    changing = [network.fno_blocks[index] for index in (1, 2, 5, 6)]
    with torch.no_grad():
        for skips in (network.horizontal_skips, *(part for block in changing for part in (block.fno_skips, block.channel_mlp_skips))):
            for parameter in skips.parameters():
                parameter.zero_()
        for layer in layers:
            weight = layer.weight.tensor
            # The row of -4 has no opposite among eight modes; the others are paired around the zero frequency.
            weight[:, :, 0] = 0.0
            weight[:, :, 1:] += weight[:, :, 1:].flip(2).conj()
            weight *= 8.0  # Without the skips a freshly initialized model damps every wave to float32 rounding.

        x = torch.stack([_wave((32, 40), ky, kx)[0, 0] for ky, kx in ((2, 1), (-1, 2), (3, 0))])[None]
        x = x.expand(2, -1, -1, -1).unsqueeze(0) if kind == "urno" else x
        output, mirrored = model(x), model(x.flip(-1).roll(1, -1))
    assert {type(layer) for layer in layers} == {spectral.ResizingSpectralConv}
    varying = output - output.mean(dim=(-2, -1), keepdim=True)
    assert float((mirrored - output.flip(-1).roll(1, -1)).abs().max()) < 1e-3 * float(varying.abs().max())
