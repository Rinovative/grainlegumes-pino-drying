"""Provide the U-RNO, the U-NO with gated spectral memory on its coarsest layers.

Responsibilities:
  - Replace the middle layers of an already built U-NO with the recurrent blocks of the RNO
  - Run the U-NO over a sequence with one explicit hidden state per recurrent layer

Design principles:
  - The whole pass around the memory is that of the U-NO, whose modules it keeps
  - The sequence and hidden-state interface is that of the project's RNO, so one rollout path serves both recurrent kinds
  - Hidden states live on the padded coarse grid and are never unpadded, which keeps the recurrence of the padding region

This module does NOT:
  - Choose the recurrent layers or validate model configuration. ``learning_models_factory`` owns them
  - Define the gated cell, its sequence pass or its erased memory. ``learning_models_rno_cell`` owns them
"""

from collections.abc import Sequence
from typing import cast

import torch
from neuralop.layers.fno_block import FNOBlocks
from neuralop.layers.rno_block import RNOBlock
from torch import nn

from . import learning_models_rno_cell as rno_cell
from . import learning_models_spectral as spectral


def _recurrent_block(layer: FNOBlocks, *, n_modes: Sequence[int], norm: str | None) -> RNOBlock:
    """Return a recurrent block with the width, modes, skips, channel MLP and normalization of one feed-forward layer that reads no skip."""
    return RNOBlock(
        n_modes, layer.out_channels, channel_mlp_skip=layer.channel_mlp_skip, channel_mlp_expansion=layer.channel_mlp_expansion, norm=norm
    )


class URNO(nn.Module):
    """U-shaped neural operator whose layers on the coarsest grid are recurrent."""

    def __init__(self, network: spectral.LevelUNO, *, recurrent_layers: Sequence[int], erased: bool, norm: str | None = None) -> None:
        """Take over ``network``, whose layers have the block normalization ``norm``, and replace its ``recurrent_layers`` with RNO blocks."""
        super().__init__()
        for index in recurrent_layers:
            network.fno_blocks[index] = _recurrent_block(cast("FNOBlocks", network.fno_blocks[index]), n_modes=network.uno_n_modes[index], norm=norm)
        rno_cell.use_tanh_candidate_cells(network, n_layers=len(recurrent_layers), erased=erased)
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
        Predict every step of a sequence.

        Parameters
        ----------
        x : torch.Tensor
            Input sequence of shape ``(batch, steps, in_channels, y, x)``.
        init_hidden_states : Sequence[torch.Tensor] or None, optional
            One state per recurrent layer in layer order, as returned by the preceding
            call. ``None`` for the whole argument, never for a single layer, starts every
            layer from its learned constant initial state.
        return_hidden_states : bool, optional
            Whether to return the states after the last step beside the predictions.
        keep_states_padded : bool, optional
            Must be true whenever states are passed or returned: they exist only on the
            padded coarse grid.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, list[torch.Tensor]]
            Predictions of shape ``(batch, steps, out_channels, y, x)``, with the states of shape
            ``(batch, hidden_channels, y_coarse, x_coarse)`` when requested.

        Raises
        ------
        ValueError
            If the input is no sequence, unpadded states are asked for, the state count is
            wrong or a state is missing or has not exactly its layer's batch, width and padded
            coarse grid.

        """
        initial = rno_cell.initial_states(
            x, init_hidden_states, returned=return_hidden_states, padded=keep_states_padded, layers=len(self.recurrent_layers)
        )
        sequence = x.shape[:2]
        states: list[torch.Tensor] = []

        def run_layer(index: int, x: torch.Tensor, grid: list[int]) -> torch.Tensor:
            # Feed-forward layers see every step as one batch row; only the recurrent blocks separate batch and time.
            if index not in self.recurrent_layers:
                return self.network.run_layer(index, x, grid)
            state, expected = initial[len(states)], (sequence[0], *x.shape[1:])
            # A supplied None would restart its layer and a state of one case, channel or grid row could broadcast, both unnoticed.
            if init_hidden_states is not None and (state is None or state.shape != expected):
                message = f"U-RNO hidden state of layer {index} must have shape {expected}, got {None if state is None else tuple(state.shape)}."
                raise ValueError(message)
            hidden, last = self.network.fno_blocks[index](x.unflatten(0, sequence), state)
            states.append(last)
            return cast("torch.Tensor", hidden.flatten(0, 1))

        prediction = self.network(x.flatten(0, 1), run_layer).unflatten(0, sequence)
        return (prediction, states) if return_hidden_states else prediction
