"""Exercise the U-RNO: U-NO layers around gated memory on the coarsest grid.

Responsibilities:
  - Check which layers are recurrent, the parameter count and the state shapes for both admitted depths
  - Check that the forward pass around the memory is neuraloperator's own U-NO pass
  - Check step-wise carry, reset, truncation and boundedness of the hidden states through the production step
  - Check that schedules without a bottleneck, skips the decoder cannot run, foreign parameters, missing hidden states or
    ones of another shape and the steady task are refused

Design principles:
  - Real modules at tiny widths; the production grid enters only the shape admission, never a forward pass

This module does NOT:
  - Train models. The transient lifecycle tests run the U-RNO through A0, B and A1
"""

from typing import Any

import pytest
import torch
from support import configs

from src import experiments
from src.learning.models import learning_models_factory as factory
from src.learning.models import learning_models_urno as urno
from src.learning.transient import learning_transient_rollout as rollout

_FULL_GRID = (251, 401)
_CHANNELS = {"in_channels": 3, "out_channels": 4}


def _params(**overrides: Any) -> dict[str, Any]:
    """Return compact valid parameters, the same mapping for the U-NO and the U-RNO."""
    return {"modes_x": 8, "modes_y": 8, "hidden_channels": 4, "n_layers": 5, "positional_embedding": None, "domain_padding": 0.1, **overrides}


def _build(**overrides: Any) -> Any:
    """Build one seeded U-RNO in evaluation mode."""
    torch.manual_seed(0)
    return factory.build_urno(**_CHANNELS, **_params(**overrides)).eval()


def _count(module: torch.nn.Module) -> int:
    """Return the number of parameters of a module."""
    return sum(parameter.numel() for parameter in module.parameters())


@pytest.mark.parametrize(("n_layers", "recurrent", "coarse"), [(5, (2, 3), (19, 24)), (7, (3, 4), (10, 12))])
def test_memory_sits_on_the_layers_that_stay_on_the_coarsest_grid(n_layers: int, recurrent: tuple[int, ...], coarse: tuple[int, int]) -> None:
    """Both depths admit the full grid; each recurrent layer holds one state at its own grid and width, the others stay U-NO layers."""
    params = _params(n_layers=n_layers)
    factory.validate_transient_model_spatial_shape({"task": "transient_drying", "model": {"kind": "urno", "params": params}}, _FULL_GRID)
    model = _build(n_layers=n_layers)
    uno = factory.build_uno(**_CHANNELS, **params)
    bottleneck, decoder = (_count(uno.fno_blocks[index]) for index in recurrent)

    assert model.recurrent_layers == recurrent
    # Three input gates of the layer's own size and three hidden gates of the plain width replace each layer, plus three gate
    # biases and one initial state; the second recurrent layer also reads the horizontal skip, so only its input gates are wider.
    assert _count(model) - _count(uno) == (2 * bottleneck + 3 * bottleneck + 4) + (2 * decoder + 3 * bottleneck + 4)
    prediction, hidden = rollout.predict_step(model, torch.randn(2, 3, 32, 40), model_kind="urno", hidden=None)
    assert prediction.shape == (2, 4, 32, 40)
    assert isinstance(hidden, list)
    assert [state.shape for state in hidden] == [(2, 4, *coarse)] * 2


def test_the_pass_around_the_memory_is_the_library_uno_pass() -> None:
    """Without recurrent layers the wrapper reproduces neuraloperator's U-NO exactly, odd grid sizes and padding included."""
    torch.manual_seed(0)
    network = factory.build_uno(**_CHANNELS, **_params(n_layers=7)).eval()
    x = torch.randn(2, 3, 35, 41)
    with torch.no_grad():
        expected = network(x)
        actual = urno.URNO(network, recurrent_layers=())(x.unsqueeze(1))
    assert torch.equal(actual, expected)


def test_step_wise_carry_equals_the_pass_over_the_whole_sequence() -> None:
    """The production step, detached after every step, reaches the prediction and states of one sequence pass; a reset repeats it."""
    model = _build()
    sequence = torch.randn(2, 4, 3, 16, 20)

    def stepped() -> tuple[torch.Tensor, Any]:
        prediction, hidden = torch.empty(0), None
        for step in range(sequence.shape[1]):
            prediction, hidden = rollout.predict_step(model, sequence[:, step], model_kind="urno", hidden=hidden)
            hidden = rollout.detach_hidden(hidden)
        return prediction, hidden

    with torch.no_grad():
        full, full_hidden = model(sequence, return_hidden_states=True, keep_states_padded=True)
        prediction, hidden = stepped()
        again, _ = stepped()
        cold, _ = rollout.predict_step(model, sequence[:, -1], model_kind="urno", hidden=None)
        zero, _ = rollout.predict_step(model, sequence[:, -1], model_kind="urno", hidden=[torch.zeros_like(state) for state in hidden])

    torch.testing.assert_close(prediction, full)
    for carried, expected in zip(hidden, full_hidden, strict=True):
        torch.testing.assert_close(carried, expected)
    assert torch.equal(again, prediction)
    # The carried state changes the output against both a fresh sequence and a zero state.
    assert not torch.allclose(cold, prediction)
    assert not torch.allclose(zero, prediction)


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
            with pytest.raises(ValueError, match=r"must have shape \(2, 4, 10, 12\)"):
                model(sequence, init_hidden_states=supplied, keep_states_padded=True)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"uno_scalings": [[1, 1]] * 5}, "schedule that coarsens"),
        ({"uno_scalings": [[1, 1], [0.5, 0.5], [2, 2], [1, 1], [1, 1]]}, "schedule that coarsens"),
        ({"n_layers": 6}, "exactly 5 or 7 layers"),
        ({"channel_mlp_skip": "identity"}, "channel_mlp_skip must be one of"),
        ({"channel_mlp_skip": "soft-gating"}, "channel_mlp_skip must be one of"),
        ({"candidate_activation": "tanh"}, "unknown key"),
    ],
    ids=["never-coarsens", "only-passes-the-coarsest-grid", "depth", "identity-skip", "soft-gating-skip", "foreign-parameter"],
)
def test_invalid_schedules_and_parameters_are_refused(overrides: dict[str, Any], message: str) -> None:
    """The recurrent layers follow from the schedule alone, so a schedule without a bottleneck names no U-RNO."""
    with pytest.raises(ValueError, match=message):
        factory.validate_model_params("urno", _params(**overrides), require_channels=False, operator_dimensionality=2)


def test_only_the_recurrent_kinds_carry_a_hidden_state_and_steady_flow_refuses_them() -> None:
    """One property names the recurrent kinds; a task without a time axis admits none of them."""
    assert {kind for kind in factory.TRANSIENT_MODEL_KINDS if factory.carries_hidden_state(kind)} == {"rno", "urno"}
    assert not factory.carries_hidden_state("artificial-unsupported-id")
    raw = configs.direct_config(model_kind="uno")
    raw["model"]["kind"] = "urno"
    with pytest.raises(experiments.config.loader.ConfigError, match="carries a hidden state"):
        configs.resolve(raw)
