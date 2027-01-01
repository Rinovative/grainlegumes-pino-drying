"""Provide the project-owned RNO that predicts every step of a sequence, with a bounded tanh candidate state.

Responsibilities:
  - Define the neuraloperator RNO cell variant whose candidate state is ``tanh`` instead of ``selu`` and that runs a whole sequence
  - Define the block and the RNO forward pass that return every step beside the states after the last one
  - Erase the memory of a block at every step when asked to
  - Convert an already built neuraloperator RNO, or any network with RNO blocks, in place without touching parameters

Design principles:
  - Only the candidate activation deviates from the library recurrence; gates, parameters and state_dict keys are unchanged
  - Everything that reads only the input runs once over all steps; only the hidden gates run step by step
  - One step is a sequence of length one, never a separate path
  - The conversion fails closed when the library layout does not yield exactly the expected cell count
  - Real-valued data only: the project never enables ``complex_data`` for the RNO

This module does NOT:
  - Build RNO models or validate model configuration. ``learning_models_factory`` owns them
  - Change initialization or skip handling, or support ``rno_skip`` and resolution scaling, which the factory never admits
"""

from collections.abc import Sequence
from typing import cast

import torch
from neuralop.layers import rno_block
from neuralop.models import RNO

_SEQUENCE_INPUT_RANK = 5


class TanhCandidateRNOCell(rno_block.RNOCell):
    """RNO cell whose candidate state is ``tanh`` (classic GRU candidate), not SELU, over a whole sequence."""

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the hidden state after every step and, as its own tensor, the last one.

        Parameters
        ----------
        x : torch.Tensor
            Input functions, shape ``(batch, steps, channels, *spatial)``.
        h : torch.Tensor
            Hidden state before the first step, shape ``(batch, hidden_channels, *spatial)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Hidden states ``(batch, steps, hidden_channels, *spatial)`` and the last of them, which does not keep the
            others in memory. Because each is a convex combination of its predecessor and a value in ``(-1, 1)``,
            ``|h_next| <= max(|h|, 1)`` holds elementwise.

        """
        update_input, reset_input, candidate_input = (gate(x.flatten(0, 1)).unflatten(0, x.shape[:2]) for gate in self.input_gates)
        states: list[torch.Tensor] = []
        for step in range(x.shape[1]):
            update_gate = torch.sigmoid(update_input[:, step] + self.hidden_gates[0](h) + self.biases[0])
            reset_gate = torch.sigmoid(reset_input[:, step] + self.hidden_gates[1](h) + self.biases[1])
            h_combined = candidate_input[:, step] + self.hidden_gates[2](reset_gate * h) + self.biases[2]
            h = (1.0 - update_gate) * h + update_gate * torch.tanh(h_combined)
            states.append(h)
        return torch.stack(states, dim=1), h


class SequenceRNOBlock(rno_block.RNOBlock):
    """
    RNO block that starts its cell from the given state or its learned constant one.

    With its memory ``erased`` every step starts from the learned constant state, inside a sequence as well as at its start.
    """

    erased: bool

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the hidden states after every step of ``x`` ``(batch, steps, channels, *spatial)`` and the last one."""
        sequence = x.shape[:2]
        if self.erased:
            # Every step becomes a case of its own with one step, and a given state is dropped: no path leads from step to step.
            x, h = x.flatten(0, 1).unsqueeze(1), None
        if h is None:
            h = x.new_zeros((x.shape[0], self.hidden_channels, *x.shape[3:])) + self.bias_h
        states, last = self.cell(x, h)
        if self.erased:
            states = last.unflatten(0, sequence)
            last = states[:, -1].clone()
        return states, last


class SequenceRNO(RNO):
    """Neuraloperator RNO that projects the hidden state of every step, with the call interface of the U-RNO."""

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
            One state per layer as returned by the preceding call; ``None`` starts every layer from its learned
            constant initial state, as an erased memory does at every step.
        return_hidden_states : bool, optional
            Whether to return the states after the last step beside the predictions.
        keep_states_padded : bool, optional
            Must be true whenever states are passed or returned: they exist only on the padded grid.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, list[torch.Tensor]]
            Predictions of shape ``(batch, steps, out_channels, y, x)``, with the padded states when requested.

        Raises
        ------
        ValueError
            If the input is no sequence, unpadded states are asked for or the state count is wrong.

        """
        initial = initial_states(x, init_hidden_states, returned=return_hidden_states, padded=keep_states_padded, layers=self.n_layers)
        sequence = x.shape[:2]
        x = x.flatten(0, 1)
        if self.positional_embedding is not None:
            x = self.positional_embedding(x)
        x = self.lifting(x)
        if self.domain_padding is not None:
            x = self.domain_padding.pad(x)
        x = x.unflatten(0, sequence)
        states: list[torch.Tensor] = []
        for block, state in zip(self.layers, initial, strict=True):
            x, last = block(x, state)
            states.append(last)
        x = x.flatten(0, 1)
        if self.domain_padding is not None:
            x = self.domain_padding.unpad(x)
        prediction = self.projection(x).unflatten(0, sequence)
        return (prediction, states) if return_hidden_states else prediction


def initial_states(x: torch.Tensor, states: Sequence[torch.Tensor] | None, *, returned: bool, padded: bool, layers: int) -> list[torch.Tensor | None]:
    """
    Return the initial state of each of ``layers`` recurrent layers for one call on the sequence ``x``.

    Raises
    ------
    ValueError
        If ``x`` is no sequence, states are passed or ``returned`` without being kept ``padded``, or their number is wrong.

    """
    if x.ndim != _SEQUENCE_INPUT_RANK:
        message = f"A recurrent operator needs an input of shape [B,T,C,Y,X], got {tuple(x.shape)}."
        raise ValueError(message)
    if (states is not None or returned) and not padded:
        message = "Hidden states exist only on the padded grid; pass keep_states_padded=True."
        raise ValueError(message)
    initial: list[torch.Tensor | None] = [None] * layers if states is None else list(states)
    if len(initial) != layers:
        message = f"A recurrent operator needs one hidden state per recurrent layer ({layers}), got {len(initial)}."
        raise ValueError(message)
    return initial


def use_tanh_candidate_cells(model: torch.nn.Module, *, n_layers: int, erased: bool) -> None:
    """Swap every RNO block and its cell, and a library RNO around them, to the sequence classes of this module in place.

    Parameters
    ----------
    model : torch.nn.Module
        Network whose RNO blocks hold library ``RNOCell`` instances.
    n_layers : int
        Number of RNO blocks the model must contain.
    erased : bool
        Whether every step of these blocks starts from the learned constant state.

    Raises
    ------
    RuntimeError
        If a block holds another cell class than the library ``RNOCell``, or the number of
        converted cells differs from ``n_layers``.

    """
    converted = 0
    for module in model.modules():
        if isinstance(module, rno_block.RNOBlock):
            # Only the exact library cell has the forward this override replaces.
            if type(module.cell) is not rno_block.RNOCell:
                message = f"Expected a library RNOCell to convert, found {type(module.cell).__name__}."
                raise RuntimeError(message)
            module.cell.__class__ = TanhCandidateRNOCell
            module.__class__ = SequenceRNOBlock
            cast("SequenceRNOBlock", module).erased = erased
            converted += 1
    if converted != n_layers:
        message = f"Expected {n_layers} RNO cell(s) to convert to the tanh candidate, found {converted}."
        raise RuntimeError(message)
    if isinstance(model, RNO):
        model.__class__ = SequenceRNO
