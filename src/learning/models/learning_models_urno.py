"""Provide the U-RNO, the U-NO with gated spectral memory on its coarsest layers.

Responsibilities:
  - Replace the bottleneck layers of an already built neuraloperator UNO with tanh-candidate RNO blocks
  - Run the UNO forward pass over a sequence with one explicit hidden state per recurrent layer

Design principles:
  - Lifting, padding, resampling, horizontal skips, feed-forward layers and projection stay the modules of the built UNO
  - The hidden-state interface is that of the neuraloperator RNO, so one rollout path serves both recurrent kinds
  - Hidden states live on the padded coarse grid and are never unpadded, which keeps the recurrence of the padding region

This module does NOT:
  - Choose the recurrent layers or validate model configuration. ``learning_models_factory`` owns them
  - Define the gated cell. ``learning_models_rno_cell`` owns the tanh candidate
"""

from collections.abc import Sequence
from typing import Any, cast

import torch
from neuralop.layers.fno_block import FNOBlocks
from neuralop.layers.resample import resample
from neuralop.layers.rno_block import RNOBlock
from neuralop.models import UNO
from torch import nn

from . import learning_models_rno_cell as rno_cell
from . import learning_models_spectral as spectral

_SEQUENCE_INPUT_RANK = 5
_SPATIAL_AXES = [-2, -1]


def _recurrent_block(layer: FNOBlocks, *, n_modes: Sequence[int], norm: str | None) -> RNOBlock:
    """Return a recurrent block with the width, modes, skips, channel MLP and normalization of one feed-forward UNO layer."""
    options: dict[str, Any] = {"channel_mlp_skip": layer.channel_mlp_skip, "channel_mlp_expansion": layer.channel_mlp_expansion}
    options |= {"norm": norm, "conv_module": spectral.ResizingSpectralConv}
    block = RNOBlock(n_modes, layer.out_channels, return_sequences=True, **options)
    if layer.in_channels != layer.out_channels:
        # A decoder layer also reads its horizontal skip, which the library cell does not foresee: only its input gates widen.
        block.cell.input_gates = nn.ModuleList(FNOBlocks(layer.in_channels, layer.out_channels, n_modes, **options) for _ in block.cell.input_gates)
    return block


class URNO(nn.Module):
    """U-shaped neural operator whose layers on the coarsest grid are recurrent."""

    def __init__(self, network: UNO, *, recurrent_layers: Sequence[int], norm: str | None = None) -> None:
        """Take over ``network``, whose layers have the block normalization ``norm``, and replace its ``recurrent_layers`` with RNO blocks."""
        super().__init__()
        for index in recurrent_layers:
            network.fno_blocks[index] = _recurrent_block(cast("FNOBlocks", network.fno_blocks[index]), n_modes=network.uno_n_modes[index], norm=norm)
        rno_cell.use_tanh_candidate_cells(network, n_layers=len(recurrent_layers))
        self.network = network
        self.recurrent_layers = tuple(recurrent_layers)

    def forward(
        self,
        x: torch.Tensor,
        init_hidden_states: Sequence[torch.Tensor] | None = None,
        return_hidden_states: bool = False,
        keep_states_padded: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Predict the last step of a sequence.

        Parameters
        ----------
        x : torch.Tensor
            Input sequence of shape ``(batch, steps, in_channels, y, x)``.
        init_hidden_states : Sequence[torch.Tensor] or None, optional
            One state per recurrent layer in layer order, as returned by the preceding
            call. ``None`` for the whole argument, never for a single layer, starts every
            layer from its learned constant initial state.
        return_hidden_states : bool, optional
            Whether to return the states after the last step beside the prediction.
        keep_states_padded : bool, optional
            Must be true whenever states are passed or returned: they exist only on the
            padded coarse grid.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, list[torch.Tensor]]
            Prediction of shape ``(batch, out_channels, y, x)``, with the states of shape
            ``(batch, hidden_channels, y_coarse, x_coarse)`` when requested.

        Raises
        ------
        ValueError
            If the input is no sequence, unpadded states are asked for, the state count is
            wrong or a state is missing or has not exactly its layer's batch, width and padded
            coarse grid.

        """
        if x.ndim != _SEQUENCE_INPUT_RANK:
            message = f"U-RNO input must have shape [B,T,C,Y,X], got {tuple(x.shape)}."
            raise ValueError(message)
        if (init_hidden_states is not None or return_hidden_states) and not keep_states_padded:
            message = "U-RNO hidden states exist only on the padded coarse grid; pass keep_states_padded=True."
            raise ValueError(message)
        initial = [None] * len(self.recurrent_layers) if init_hidden_states is None else list(init_hidden_states)
        if len(initial) != len(self.recurrent_layers):
            message = f"U-RNO needs one hidden state per recurrent layer ({len(self.recurrent_layers)}), got {len(initial)}."
            raise ValueError(message)
        network = cast("Any", self.network)  # the library annotates none of its attributes
        sequence = x.shape[:2]
        # Feed-forward modules see every step as one batch row; only the recurrent blocks separate batch and time.
        x = x.flatten(0, 1)
        if network.positional_embedding is not None:
            x = network.positional_embedding(x)
        x = network.lifting(x)
        if network.domain_padding is not None:
            x = network.domain_padding.pad(x)
        output_shape = [round(size * scale) for size, scale in zip(x.shape[-2:], network.end_to_end_scaling_factor, strict=True)]
        skips: dict[int, torch.Tensor] = {}
        states: list[torch.Tensor] = []
        for index, block in enumerate(network.fno_blocks):
            if index in network.horizontal_skips_map:
                skip = skips[network.horizontal_skips_map[index]]
                scales = [size / skip_size for size, skip_size in zip(x.shape[-2:], skip.shape[-2:], strict=True)]
                x = torch.cat([x, resample(skip, scales, _SPATIAL_AXES)], dim=1)
            if index in self.recurrent_layers:
                state, expected = initial[len(states)], (sequence[0], block.hidden_channels, *x.shape[-2:])
                # A supplied None would restart its layer and a state of one case, channel or grid row could broadcast, both unnoticed.
                if init_hidden_states is not None and (state is None or state.shape != expected):
                    message = f"U-RNO hidden state of layer {index} must have shape {expected}, got {None if state is None else tuple(state.shape)}."
                    raise ValueError(message)
                hidden = block(x.unflatten(0, sequence), state)
                states.append(hidden[:, -1])
                x = hidden.flatten(0, 1)
            else:
                x = block(x, output_shape=output_shape if index == network.n_layers - 1 else None)
            if str(index) in network.horizontal_skips:
                skips[index] = network.horizontal_skips[str(index)](x)
        if network.domain_padding is not None:
            x = network.domain_padding.unpad(x)
        prediction = network.projection(x).unflatten(0, sequence)[:, -1]
        return (prediction, states) if return_hidden_states else prediction
