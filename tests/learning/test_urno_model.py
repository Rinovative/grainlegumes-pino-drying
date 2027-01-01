"""Exercise the U shapes of the U-NO and the U-RNO and the gated memory on the coarsest grid.

Responsibilities:
  - Check the modes, grids, horizontal skips and recurrent layers of all twelve shapes on the built networks
  - Check the parameter count and the state shapes of the memory
  - Check that the forward pass around the layers is neuraloperator's own U-NO pass where every halving is exact
  - Check truncation and boundedness of the hidden states through the production step
  - Check that missing hidden states or ones of another shape and the steady task are refused

Design principles:
  - Real modules at tiny widths; the production grid enters only the shape admission, never a forward pass

This module does NOT:
  - Train models. The transient lifecycle tests run the U-RNO through both training parts
"""

from typing import Any

import pytest
import torch
from neuralop.models import UNO
from support import configs

from src import experiments
from src.learning.models import learning_models_factory as factory
from src.learning.models import learning_models_rno_cell as rno_cell
from src.learning.transient import learning_transient_rollout as rollout

_FULL_GRID = (251, 401)
_CHANNELS = {"in_channels": 3, "out_channels": 4}


def _params(**overrides: Any) -> dict[str, Any]:
    """Return compact valid parameters, the same mapping for the U-NO and the U-RNO."""
    shape = {"halvings": 1, "middle_layers": 2, "end_layers": False}
    return {"modes_x": 8, "modes_y": 8, "hidden_channels": 4, "positional_embedding": None, "domain_padding": 0.1, **shape, **overrides}


def _build(**overrides: Any) -> Any:
    """Build one seeded U-RNO in evaluation mode."""
    torch.manual_seed(0)
    return factory.build_urno(**_CHANNELS, **_params(**overrides)).eval()


def _count(module: torch.nn.Module) -> int:
    """Return the number of parameters of a module."""
    return sum(parameter.numel() for parameter in module.parameters())


@pytest.mark.parametrize("end_layers", [False, True])
@pytest.mark.parametrize("middle_layers", [1, 2, 4])
@pytest.mark.parametrize("halvings", [1, 2])
@pytest.mark.parametrize("kind", ["uno", "urno"])
def test_every_shape_joins_equal_grids_and_remembers_in_its_middle_layers_alone(
    kind: str, halvings: int, middle_layers: int, end_layers: bool
) -> None:
    """
    Every skip leaves its layer on the grid and in the width its reader gets, also where halving 45 or 50 nodes twice rounds.

    The first and the last layer train the outer modes, all others the inner ones; exactly the middle layers of a U-RNO are
    recurrent, and all their gates read and write one width.
    """
    shape = {"halvings": halvings, "middle_layers": middle_layers, "end_layers": end_layers}
    builder = factory.resolve_model_kind(kind).builder
    model: Any = builder(**_CHANNELS, **_params(**shape, hidden_channels=2, modes_y=10, modes_x=12, domain_padding=None))
    network = getattr(model, "network", model)
    depth, first = 2 * halvings + middle_layers + 2 * end_layers, halvings + end_layers
    middle = set(range(first, first + middle_layers))
    assert len(network.fno_blocks) == depth
    assert {i for i, block in enumerate(network.fno_blocks) if isinstance(block, rno_cell.SequenceRNOBlock)} == (middle if kind == "urno" else set())
    for index, block in enumerate(network.fno_blocks):
        gates = [*block.cell.input_gates, *block.cell.hidden_gates] if kind == "urno" and index in middle else [block]
        width, modes = 2 if index < first + middle_layers else 4, (10, 7) if index in {0, depth - 1} else (5, 4)
        assert {tuple(gate.convs[0].weight.shape) for gate in gates} == {(width, 2, *modes)}

    read: dict[int, Any] = {}
    given: dict[int, Any] = {}
    for index, block in enumerate(network.fno_blocks):
        block.register_forward_pre_hook(lambda _, args, index=index: read.update({index: args[0].shape[-2:]}))
    for source, skip in network.horizontal_skips.items():
        skip.register_forward_hook(lambda _, __, output, source=int(source): given.update({source: output.shape[-2:]}))
    for grid in ((45, 50), (48, 64)):
        x = torch.randn(1, 3, *grid)
        with torch.no_grad():
            assert (model(x.unsqueeze(1))[:, 0] if kind == "urno" else model(x)).shape == (1, 4, *grid)
        coarsest = tuple(factory.level_grids(grid, halvings)[-1])
        assert {read[index] for index in middle} == {coarsest}
        assert {depth - 1 - source: size for source, size in given.items()} == {index: read[index] for index in range(first + middle_layers, depth)}


@pytest.mark.parametrize(
    ("halvings", "middle_layers", "recurrent", "coarse"),
    [(1, 2, (1, 2), (18, 24)), (2, 3, (2, 3, 4), (9, 12))],
)
def test_each_middle_layer_holds_one_state_on_its_grid(
    halvings: int, middle_layers: int, recurrent: tuple[int, ...], coarse: tuple[int, int]
) -> None:
    """The full grid admits both shapes; six gates of the layer's own size, three biases and one initial state replace each recurrent layer."""
    params = _params(halvings=halvings, middle_layers=middle_layers)
    factory.validate_model_spatial_shape({"task": "transient_drying", "model": {"kind": "urno", "params": params}}, _FULL_GRID)
    model = _build(halvings=halvings, middle_layers=middle_layers)
    uno = factory.build_uno(**_CHANNELS, **params)

    assert model.recurrent_layers == recurrent
    assert _count(model) - _count(uno) == sum(5 * _count(uno.fno_blocks[index]) + 4 for index in recurrent)
    prediction, hidden = rollout.predict_step(model, torch.randn(2, 3, 32, 40), model_kind="urno", hidden=None)
    assert prediction.shape == (2, 4, 32, 40)
    assert isinstance(hidden, list)
    assert [state.shape for state in hidden] == [(2, 4, *coarse)] * middle_layers


def test_the_pass_is_the_library_uno_pass_where_every_halving_is_exact() -> None:
    """32 x 40 nodes halve twice without rounding, so neuraloperator's own pass, which leaves out the activations, equals ours without them."""
    torch.manual_seed(0)
    network: Any = factory.build_uno(**_CHANNELS, **_params(halvings=2, end_layers=True, domain_padding=None)).eval()
    x = torch.randn(2, 3, 32, 40)
    with torch.no_grad():
        prediction = network(x, lambda index, value, grid: network.fno_blocks[index](value, output_shape=grid))
        torch.testing.assert_close(prediction, UNO.forward(network, x))


def test_a_detached_state_stops_the_gradient_at_the_window_boundary() -> None:
    """Gradients reach the preceding step through the carried state and stop where the trainer detaches it."""
    model = _build()
    first, second = torch.randn(1, 3, 16, 20, requires_grad=True), torch.randn(1, 3, 16, 20)
    _, hidden = rollout.predict_step(model, first, model_kind="urno", hidden=None)
    detached, _ = rollout.predict_step(model, second, model_kind="urno", hidden=rollout.detach_hidden(hidden))
    detached.sum().backward()
    assert first.grad is None
    carried, _ = rollout.predict_step(model, second, model_kind="urno", hidden=hidden)
    carried.sum().backward()
    assert first.grad is not None
    assert bool(first.grad.abs().sum() > 0)


def test_hidden_states_stay_bounded_over_a_long_zero_input_rollout() -> None:
    """The tanh candidate holds |h| <= max(1, |h0|) over 200 steps, where the library's SELU candidate grows."""
    model = _build()
    zero = torch.zeros(1, 3, 16, 20)
    with torch.no_grad():
        _, initial = rollout.predict_step(model, zero, model_kind="urno", hidden=None)
        assert isinstance(initial, list)
        hidden: Any = [3.0 * torch.ones_like(state) for state in initial]
        for _ in range(200):
            _, hidden = rollout.predict_step(model, zero, model_kind="urno", hidden=hidden)
            assert all(bool((state.abs() <= 3.0 + 1e-5).all()) for state in hidden)


def test_the_hidden_state_interface_refuses_what_it_cannot_represent() -> None:
    """Refuse a step without its time axis, unpadded states, a wrong number of states and a missing state or one of another batch, width or grid."""
    model = _build()
    sequence = torch.zeros(2, 1, 3, 16, 20)
    with pytest.raises(ValueError, match=r"\[B,T,C,Y,X\]"):
        model(sequence[:, 0])
    with pytest.raises(ValueError, match="keep_states_padded=True"):
        model(sequence, return_hidden_states=True)
    with pytest.raises(ValueError, match="one hidden state per recurrent layer"):
        model(sequence, init_hidden_states=[torch.zeros(1)], keep_states_padded=True)
    _, states = model(sequence, return_hidden_states=True, keep_states_padded=True)
    for layer, state in enumerate(states):
        # A missing state would restart its layer, and one case, channel or grid row could broadcast into the batch; each layer refuses its own.
        for wrong in (None, state[:1], state[:, :1], state[:, :, :1]):
            supplied = [*states[:layer], wrong, *states[layer + 1 :]]
            with pytest.raises(ValueError, match=r"must have shape \(2, 4, 9, 12\)"):
                model(sequence, init_hidden_states=supplied, keep_states_padded=True)


def test_only_the_recurrent_kinds_carry_a_hidden_state_and_steady_flow_refuses_them() -> None:
    """One property names the recurrent kinds; a task without a time axis admits none of them."""
    assert {kind for kind in factory.TRANSIENT_MODEL_KINDS if factory.carries_hidden_state(kind)} == {"rno", "urno"}
    assert not factory.carries_hidden_state("artificial-unsupported-id")
    raw = configs.direct_config(model_kind="uno")
    raw["model"]["kind"] = "urno"
    with pytest.raises(experiments.config.loader.ConfigError, match="carries a hidden state"):
        configs.resolve(raw)
