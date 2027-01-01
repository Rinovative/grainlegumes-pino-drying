"""Protect the start-state noise of the normal part, the two output forms and the hard bound of non-negative grain water.

Responsibilities:
  - Check the per-step increment deviation against the closed-form case-equal computation
  - Check the size, smoothness, constant mode and bounds of the perturbation and its independence of the memory split
  - Check that the normal part feeds perturbed states against stored targets, for the recurrent models at every step of a window, that
    the physics evidence keeps the stored states, and that a saved stream continues exactly
  - Check that a normal part with both options off trains bit for bit the plain teacher-forced step, and with noise another one
  - Check a step and a rollout of both output forms against states computed by hand, and that the adapter of a run
    reads a recurrent network's output by the configured form at every model step of both parts
  - Check that the one reconstruction bounds finite water at zero without a gradient, in either output form, keeps
    non-finite evidence and reports the clamped cells
  - Check that a non-finite predicted state ends either part as a divergence, judged once per window

Design principles:
  - A real tensorizer with constant scales and a model that predicts constant increments, so every state is known; where the parts are
    compared, a model whose output counts the calls it remembers and scales with the model step, so a lost hidden state or step shows

This module does NOT:
  - Test which cases the deviation is fitted on; the Train-only fit tests of the Dataset loaders own it
  - Test config admission or the training lifecycle; the config and integration tests own them
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest
import torch
from support import configs
from support.scaling import STORED_SCALARS, spatial_view, tensorizer_spec, transient_scaling

from src import datasets, domain
from src.datasets.runtime.dataset_runtime_units import UnitGroup
from src.learning.transient.learning_transient_adapter import TransientTrainingAdapter, build_transient_training_adapter
from src.learning.transient.learning_transient_contracts import STEP_CHANNEL
from src.learning.transient.learning_transient_rollout import autonomous_rollout, self_fed_rollout, teacher_forced_rollout
from src.learning.transient.learning_transient_start_noise import StartStateNoise, fit_increment_std
from src.learning.transient.learning_transient_tensorizer import TransientTensorizer

_SHAPE = (17, 21)
_STATE_SCALE = 2.0
_LEVELS = (300.0, 0.5, 100.0, 110.0)
_STD = (0.4, 0.01, 3.0, 2.0)
_RAW_OUTPUTS = torch.tensor((1.0, 2.0, 3.0, 4.0))  # of _RememberingNetwork in its first call at the 1 h step


def _states(units: int, length: int) -> torch.Tensor:
    """Return stored states ``[U, L + 1, 4, Y, X]`` inside every physical bound."""
    wobble = torch.rand(units, length + 1, 4, *_SHAPE, generator=torch.Generator().manual_seed(2))
    return torch.tensor(_LEVELS).view(4, 1, 1) * (1.0 + 0.001 * wobble)


def _raw(stored: torch.Tensor, steps_h: tuple[float, ...] | None = None) -> dict[str, Any]:
    """Collate stored states as one physical batch of chains, each at its own model step, hourly by default."""
    units, length = stored.shape[0], stored.shape[1] - 1
    hours = torch.arange(length + 1) * torch.tensor(steps_h or (1.0,) * units)[:, None]
    return {
        "state": stored[:, 0],
        "next_state": stored[:, 1:],
        "static": torch.full((units, 7, *_SHAPE), 600.0),
        "boundary": torch.tensor([300.0, 301.0, 0.01, 0.02, 295.0, 300.5, 0.015]).repeat(units, length, 1),
        "scalars": torch.tensor(STORED_SCALARS).repeat(units, 1),
        "time": {"t_n": hours[:, :-1], "t_n_plus_1": hours[:, 1:], "dt": hours.diff(dim=1)},
    }


class _ConstantIncrement(torch.nn.Module):
    """Predict one constant scaled increment per state channel and record the state channels it was fed."""

    def __init__(self, increment: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)) -> None:
        super().__init__()
        self.increment = torch.tensor(increment).view(1, 4, 1, 1)
        self.fed: list[torch.Tensor] = []

    def forward(self, value: torch.Tensor, **recurrent: Any) -> Any:
        """Return the increment; the recurrent interface carries one empty state."""
        steps = value.flatten(0, 1) if recurrent else value
        self.fed.append(steps[:, :4] * _STATE_SCALE)
        prediction = self.increment.expand(steps.shape[0], -1, *steps.shape[-2:])
        return (prediction.unflatten(0, value.shape[:2]), [prediction[: len(value)]]) if recurrent else prediction


class _RememberingNetwork(torch.nn.Module):
    """Predict the raw outputs 1, 2, 3 and 4 times the model step in hours plus the number of calls its hidden state remembers."""

    def forward(self, value: torch.Tensor, *, init_hidden_states: list[torch.Tensor] | None = None, **_options: Any) -> Any:
        """Return the outputs of every recurrent step and the hidden state that remembers them too."""
        step_h = value[:, :, tensorizer_spec().model_channel_names.index(STEP_CHANNEL), None]
        remembered = torch.zeros_like(step_h[:, 0]) if init_hidden_states is None else init_hidden_states[0]
        earlier = remembered.unsqueeze(1) + torch.arange(value.shape[1]).view(1, -1, 1, 1, 1)
        return _RAW_OUTPUTS.view(1, 1, 4, 1, 1) * step_h + earlier, [remembered + value.shape[1]]


class _RecordingLoss(torch.nn.Module):
    """Record the scaled states and the physics evidence of every share."""

    physics_enabled = True

    def __init__(self) -> None:
        super().__init__()
        self.predictions: list[torch.Tensor] = []
        self.targets: list[torch.Tensor] = []
        self.physics: list[Any] = []

    def unit_components(self, prediction: torch.Tensor, *, y: torch.Tensor, x: Any = None, **_evidence: object) -> dict[str, torch.Tensor]:
        """Keep one share's evidence in physical units."""
        self.predictions.append(prediction * _STATE_SCALE)
        self.targets.append(y * _STATE_SCALE)
        self.physics.append(x)
        return {"total": (prediction - y).square().flatten(1).mean(dim=1)}


def _noise(strength: float = 0.5) -> StartStateNoise:
    """Return a fresh noise owner over the test deviations at the 1 h step."""
    return StartStateNoise(strength=strength, increment_std={1.0: _STD}, seed=7)


def _adapter(
    *, kind: str = "fno", noise: StartStateNoise | None = None, nonnegative_water: bool = False, output: str = "increment", state_mean: float = 0.0
) -> TransientTrainingAdapter:
    """Return an adapter with a real tensorizer; the RNO and U-RNO train on two-hour windows."""
    scaling = transient_scaling(spatial_view(_SHAPE), state_mean=state_mean, state_std=_STATE_SCALE)
    return TransientTrainingAdapter(
        tensorizer=TransientTensorizer(tensorizer_spec(), scaling, nonnegative_water=nonnegative_water, output=output),
        model_kind=kind,
        time_steps_h=(1.0,),
        rollout_length_h=2.0,
        memory_window_h=None if kind == "fno" else 2.0,
        start_noise=noise,
    )


def _begin(adapter: TransientTrainingAdapter, units: int, length: int, *, self_fed: bool = False) -> None:
    """Fix one group of hourly units, of the normal part by default."""
    positions = tuple(range(units))
    group = UnitGroup(
        items=positions,
        keys=((1.0, length),) * units,
        lengths=(length,) * units,
        size=units,
        weights=(1.0,) * units,
        cases=positions,
        microbatches=(positions,),
    )
    adapter.begin_group(group, self_fed=self_fed)


def _stored_case(name: str, states: np.ndarray, *, interval_h: float) -> datasets.contracts.transient.StoredTransientCase:
    """Return one stored case on a 2 x 2 grid with the given states."""
    count = states.shape[0]
    nodes = np.array((0.0, max(count - 1, 1) * interval_h))
    return datasets.contracts.transient.StoredTransientCase(
        package_case_id=name,
        states=states.astype(np.float32),
        state_time=np.arange(count, dtype=np.float64) * interval_h,
        stored_interval_h=interval_h,
        static=np.zeros((7, 2, 2), dtype=np.float32),
        scalars=np.array(STORED_SCALARS, dtype=np.float32),
        T_amb=295.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(nodes, np.full((2, 2), 0.01)),
        exact_stop_time=None,
        exact_stop_state=None,
    )


def test_the_increment_deviation_is_case_equal_and_belongs_to_its_model_step() -> None:
    """Two cases of different length weigh one each, at the stored step and at twice it; a too short case only leaves the longer step."""
    generator = np.random.default_rng(3)
    long, short = (generator.normal(100.0, 5.0, size=(count, 4, 2, 2)) for count in (9, 2))
    fitted = fit_increment_std(
        [_stored_case("long", long, interval_h=0.5), _stored_case("short", short, interval_h=0.5)],
        time_steps_h=(0.5, 1.0),
    )

    def expected(cases: list[np.ndarray], stride: int) -> np.ndarray:
        increments = [(states[stride:] - states[:-stride]).transpose(1, 0, 2, 3).reshape(4, -1) for states in cases]
        mean = np.mean([values.mean(axis=1) for values in increments], axis=0)
        return np.sqrt(np.mean([((values - mean[:, None]) ** 2).mean(axis=1) for values in increments], axis=0))

    np.testing.assert_allclose(fitted[0.5], expected([long, short], 1), rtol=1.0e-5)
    np.testing.assert_allclose(fitted[1.0], expected([long], 2), rtol=1.0e-5)


def test_the_perturbation_is_smooth_has_the_configured_size_and_depends_only_on_the_unit_seed() -> None:
    """Every field has the root mean square strength times deviation, 0 to 8 half waves, and its unit's values in any batch."""
    stored = torch.tensor(_LEVELS).view(4, 1, 1).expand(2, 3, 4, *_SHAPE).to(torch.float64)
    noise = _noise()
    perturbed = noise.perturb(stored, lengths=(3, 3), seeds=(11, 12), steps_h=(1.0, 1.0))

    size = (perturbed - stored).square().mean(dim=(-2, -1)).sqrt()
    torch.testing.assert_close(size, 0.5 * torch.tensor(_STD, dtype=torch.float64).expand_as(size))
    assert torch.equal(noise.perturb(stored[1:], lengths=(3,), seeds=(12,), steps_h=(1.0,)), perturbed[1:])
    # Each transition and channel has its own field.
    scaled = (perturbed - stored) / size[..., None, None]
    assert len({round(float(value), 6) for value in scaled[..., 3, 4].flatten()}) == scaled[..., 3, 4].numel()
    # A cosine sum of at most 8 half waves is reproduced exactly by its projection onto the first nine cosines of each axis.
    basis = torch.cos(torch.linspace(0.0, math.pi, _SHAPE[1], dtype=torch.float64)[:, None] * torch.arange(9))
    projected = scaled @ basis @ torch.linalg.pinv(basis)
    torch.testing.assert_close(projected, scaled, rtol=0.0, atol=1.0e-9)
    # The constant mode is one of them: a whole field can lie above or below the stored state.
    columns = torch.cos(torch.linspace(0.0, math.pi, _SHAPE[0], dtype=torch.float64)[:, None] * torch.arange(9))
    amplitudes = torch.linalg.pinv(columns) @ scaled @ torch.linalg.pinv(basis).T
    assert float(amplitudes[..., 0, 0].abs().min()) > 1.0e-6


def test_the_perturbed_humidity_and_water_stay_inside_their_physical_bounds() -> None:
    """A strength far beyond the state levels leaves humidity in [0, 1] and water non-negative, and temperature unbounded."""
    stored = torch.tensor((300.0, 0.95, 1.0, 1.0)).view(4, 1, 1).expand(1, 2, 4, *_SHAPE)
    perturbed = _noise(strength=100.0).perturb(stored, lengths=(2,), seeds=(1,), steps_h=(1.0,))

    assert float(perturbed[:, :, 1].min()) == 0.0
    assert float(perturbed[:, :, 1].max()) == 1.0
    assert float(perturbed[:, :, 2:].min()) == 0.0
    assert float((perturbed[:, :, 0] - 300.0).abs().max()) > 40.0


@pytest.mark.parametrize("kind", ["fno", "rno", "urno"])
def test_the_normal_part_is_fed_perturbed_states_against_the_stored_next_states(kind: str) -> None:
    """
    The model sees, and its zero increment returns, the perturbed state of every transition; target and physics evidence stay stored.

    The three-step chain is one item of the FNO and two windows of the RNO and U-RNO, whose every input state is perturbed.
    """
    stored = _states(2, 3)
    adapter = _adapter(kind=kind, noise=_noise())
    _begin(adapter, 2, 3)
    (seeds,) = (_noise().draw(2),)
    expected = _noise().perturb(stored[:, :-1], lengths=(3, 3), seeds=seeds, steps_h=(1.0, 1.0))
    model, loss = _ConstantIncrement(), _RecordingLoss()
    shares = list(adapter.unit_losses(model, _raw(stored), loss, positions=(0, 1)))

    assert sum(share.supervised_transitions for share in shares) == 6
    assert len(shares) == (1 if kind == "fno" else 2)
    torch.testing.assert_close(torch.cat(loss.predictions, dim=1), expected)
    torch.testing.assert_close(torch.cat(loss.targets, dim=1), stored[:, 1:])
    fed = torch.cat([window.unflatten(0, (2, -1)) for window in model.fed], dim=1)
    torch.testing.assert_close(fed, expected)
    assert not torch.allclose(expected, stored[:, :-1])
    assert torch.equal(torch.cat([evidence.current for evidence in loss.physics], dim=1), stored[:, :-1])


def test_with_both_options_off_a_share_is_the_plain_teacher_forced_step_and_with_noise_another_one() -> None:
    """Loss and gradient equal bit for bit those of stored state plus decoded increment against the stored next state; noise changes them."""
    stored = _states(2, 3)
    adapter = _adapter()
    _begin(adapter, 2, 3)
    torch.manual_seed(8)
    model = torch.nn.Conv2d(adapter.tensorizer.spec.in_channels, 4, 1)
    reference, perturbed = copy.deepcopy(model), copy.deepcopy(model)
    (share,) = adapter.unit_losses(model, _raw(stored), _RecordingLoss(), positions=(0, 1))
    share.components["total"].sum().backward()

    scaling, raw = adapter.tensorizer.scaling, _raw(stored)
    inputs = [
        adapter.tensorizer.assemble_step(
            stored[:, step], raw["static"], raw["boundary"][:, step], raw["scalars"], raw["time"]["t_n"][:, step], raw["time"]["dt"][:, step]
        )
        for step in range(3)
    ]
    increments = reference(torch.stack(inputs, dim=1).flatten(0, 1)).view(2, 3, 4, *_SHAPE)
    predicted = torch.stack([stored[:, step] + scaling.decode_delta(increments[:, step]) for step in range(3)], dim=1)
    expected = (scaling.encode_state(predicted) - scaling.encode_state(stored[:, 1:])).square().flatten(1).mean(dim=1)
    expected.sum().backward()

    assert torch.equal(share.components["total"], expected)
    noisy = _adapter(noise=_noise())
    _begin(noisy, 2, 3)
    (noisy_share,) = noisy.unit_losses(perturbed, _raw(stored), _RecordingLoss(), positions=(0, 1))
    noisy_share.components["total"].sum().backward()
    for value, plain, other in zip(model.parameters(), reference.parameters(), perturbed.parameters(), strict=True):
        assert value.grad is not None
        assert plain.grad is not None
        assert other.grad is not None
        assert torch.equal(value.grad, plain.grad)
        assert not torch.equal(value.grad, other.grad)


def test_the_noise_does_not_depend_on_the_memory_split_and_a_saved_stream_continues() -> None:
    """Units loaded one by one get their group's fields; a restored adapter draws the next group like the uninterrupted one."""
    stored = _states(2, 2)

    def predictions(adapter: TransientTrainingAdapter, *microbatches: tuple[int, ...]) -> torch.Tensor:
        loss = _RecordingLoss()
        for positions in microbatches:
            list(adapter.unit_losses(_ConstantIncrement(), _raw(stored[list(positions)]), loss, positions=positions))
        return torch.cat(loss.predictions)

    whole, split = _adapter(noise=_noise()), _adapter(noise=_noise())
    for adapter in (whole, split):
        _begin(adapter, 2, 2)
    first = predictions(whole, (0, 1))
    assert torch.equal(first, predictions(split, (0,), (1,)))

    resumed = _adapter(noise=StartStateNoise(strength=0.5, increment_std={1.0: _STD}, seed=99))
    resumed.load_state_dict(copy.deepcopy(whole.state_dict()))
    for adapter in (whole, resumed):
        _begin(adapter, 2, 2)
    second = predictions(whole, (0, 1))
    assert torch.equal(second, predictions(resumed, (0, 1)))
    assert not torch.equal(first, second)


def test_the_reconstruction_bounds_finite_water_only_when_the_run_asks_for_it() -> None:
    """
    Negative water becomes zero in both reconstructions and passes no gradient, temperature and humidity never.

    A non-finite value and the increment stay.
    """
    current = torch.ones(1, 4, *_SHAPE)
    delta = torch.full_like(current, -2.0)
    free, bounded = (_adapter(nonnegative_water=flag).tensorizer for flag in (False, True))

    assert torch.equal(free.reconstruct_next_state_diagnostic(current, delta)[0], torch.full_like(current, -3.0))
    expected = torch.full_like(current, -3.0)
    expected[:, 2:] = 0.0
    assert torch.equal(bounded.reconstruct_next_state_diagnostic(current, delta)[0], expected)
    trained = delta.clone()
    trained[:, :, 0] = 0.0  # the first row of cells keeps its water at 1, above the bound
    trained.requires_grad_(True)
    bounded.reconstruct_next_state_diagnostic(current, trained)[0].sum().backward()
    assert trained.grad is not None
    assert bool((trained.grad[:, 2:, 0] > 0.0).all())
    assert torch.equal(trained.grad[:, 2:, 1:], torch.zeros_like(trained.grad[:, 2:, 1:]))
    assert bool((trained.grad[:, :2] > 0.0).all())
    delta[0, 2, 0, 0] = -math.inf
    state, decoded = bounded.reconstruct_next_state_diagnostic(current, delta)
    assert state[0, 2, 0, 0] == -math.inf
    assert torch.equal(state[:, 3], expected[:, 3])
    assert float(decoded[0, 3, 0, 0]) == -4.0


def test_validation_rolls_out_bounded_water_and_counts_what_the_bound_changed() -> None:
    """
    Water falling by 60 per step from 100 and 110 is bounded from the second step on, in validation as in a self-fed rollout.

    The violation counters see the network's own states, so they still name the case and hour, and every cell counts once per step.
    """
    stored = torch.tensor(_LEVELS).view(4, 1, 1).expand(1, 4, 4, *_SHAPE).clone()
    model = _ConstantIncrement((0.0, 0.0, -30.0, -30.0))
    bounded, free = (_adapter(nonnegative_water=flag) for flag in (True, False))
    batch = bounded.prepare_batch(_raw(stored), device=torch.device("cpu"))
    views, unbounded = (adapter.evaluation_step(model, batch) for adapter in (bounded, free))

    assert views.physical_prediction[0, :, 2, 0, 0].tolist() == [40.0, 0.0, 0.0]
    assert views.physical_prediction[0, :, 3, 0, 0].tolist() == [50.0, 0.0, 0.0]
    assert views.bound_violations["w_surf"] == views.bound_violations["w_int"] == (2.0,)
    cells = 2 * _SHAPE[0] * _SHAPE[1]
    assert views.clamped_cells == {"w_surf": cells, "w_int": cells}
    training = self_fed_rollout(model, batch, bounded.tensorizer, model_kind="fno")
    assert torch.equal(training.physical_prediction, views.physical_prediction)

    assert unbounded.physical_prediction[0, :, 2, 0, 0].tolist() == [40.0, -20.0, -80.0]
    assert unbounded.bound_violations == views.bound_violations
    assert unbounded.clamped_cells is None


@pytest.mark.parametrize(
    ("output", "first", "second", "increments"),
    [
        ("increment", (302.0, 4.5, 106.0, 118.0), (304.0, 8.5, 112.0, 126.0), ((2.0, 4.0, 6.0, 8.0), (2.0, 4.0, 6.0, 8.0))),
        ("state", (12.0, 14.0, 16.0, 18.0), (12.0, 14.0, 16.0, 18.0), ((-288.0, 13.5, -84.0, -92.0), (0.0, 0.0, 0.0, 0.0))),
    ],
)
def test_a_step_and_a_rollout_read_the_output_as_the_increment_or_as_the_next_state(
    output: str, first: tuple[float, ...], second: tuple[float, ...], increments: tuple[tuple[float, ...], ...]
) -> None:
    """
    The raw outputs 1, 2, 3 and 4 with the Train mean 10 and deviation 2, by hand, from the states 300, 0.5, 100 and 110.

    An increment is scaled without the mean and added to the current state; a state is decoded like a state input, so it does not depend on the
    current state, and its reported increment is next state minus current state. Both parts of a training and the validation agree.
    """
    adapter = _adapter(output=output, state_mean=10.0)
    model = _ConstantIncrement((1.0, 2.0, 3.0, 4.0))
    stored = torch.tensor(_LEVELS).view(4, 1, 1).expand(1, 3, 4, *_SHAPE).clone()
    batch = adapter.prepare_batch(_raw(stored), device=torch.device("cpu"))
    expected = torch.tensor((first, second)).view(1, 2, 4, 1, 1).expand(1, 2, 4, *_SHAPE)

    raw = model.increment.expand(1, 4, *_SHAPE)
    assert torch.equal(adapter.tensorizer.reconstruct_next_state_diagnostic(batch.state, raw)[0], expected[:, 0])
    rollout = autonomous_rollout(
        model,
        adapter.tensorizer,
        state=batch.state,
        static=batch.static,
        boundary=batch.boundary,
        scalars=batch.scalars,
        t_n=batch.t_n,
        dt=batch.dt,
        model_kind="fno",
    )
    assert torch.equal(rollout.physical_prediction, expected)
    assert rollout.decoded_delta[0, :, :, 0, 0].tolist() == [list(values) for values in increments]
    trained = self_fed_rollout(model, batch, adapter.tensorizer, model_kind="fno")
    assert torch.equal(trained.physical_prediction, expected)
    torch.testing.assert_close(trained.normalized_prediction, (expected - 10.0) / _STATE_SCALE)
    one_step = teacher_forced_rollout(model, batch, adapter.tensorizer, model_kind="fno").physical_prediction
    assert torch.equal(one_step, expected[:, :1].expand(-1, 2, -1, -1, -1))


@pytest.mark.parametrize("self_fed", [False, True], ids=["normal", "rollout"])
def test_a_non_finite_state_is_a_divergence_judged_after_the_last_step_of_its_window(self_fed: bool) -> None:
    """The first of three predicted states is infinite; the window runs to its end and raises before a loss, never as the scaling's input error."""
    raw = configs.transient_config()
    raw["training"]["rollout"]["length_h"] = 3.0
    scaling = transient_scaling(spatial_view(_SHAPE), state_std=_STATE_SCALE)
    adapter = build_transient_training_adapter(configs.resolve(raw), scaling=scaling, device=torch.device("cpu"))
    model, loss, calls = _ConstantIncrement((math.inf, 0.0, 0.0, 0.0)), _RecordingLoss(), 3 if self_fed else 1
    _begin(adapter, 1, 3, self_fed=self_fed)
    with pytest.raises(FloatingPointError, match="non-finite state"):
        list(adapter.unit_losses(model, _raw(_states(1, 3)), loss, positions=(0,)))
    assert (len(model.fed), loss.predictions) == (calls, [])


@pytest.mark.parametrize("self_fed", [False, True], ids=["normal", "rollout"])
@pytest.mark.parametrize("output", ["increment", "state"])
def test_both_parts_of_a_run_form_their_next_states_by_the_output_form_at_every_step(output: str, self_fed: bool) -> None:
    """
    The adapter a run builds for its RNO reads outputs that depend on the model step and on the calls remembered, as computed by hand.

    One group holds a chain at the 1 h and one at the 2 h step, of four calls each; the Train mean is 10, the deviation 2. In call n of its
    chain, whatever window it lies in, the network remembers the n calls before: for T it answers 1, 2, 3, 4 at 1 h and 2, 3, 4, 5 at 2 h.
    As next states these are 12, 14, 16, 18 K and 14, 16, 18, 20 K. As increments they add twice their value to the stored 300 K under
    the teacher forcing of the normal part, 302, 304, 306, 308 K at 1 h, and to the state before in the self-fed
    windows of the rollout part, from their stored start on, and in the validation rollout, 302, 306, 312, 320 K at 1 h.
    """
    raw = configs.transient_config(model_kind="rno")
    raw["model"]["output"], raw["data"]["time_steps_h"] = output, [1.0, 2.0]
    raw["training"]["rollout"]["length_h"] = 2.0
    adapter = build_transient_training_adapter(
        configs.resolve(raw),
        scaling=transient_scaling(spatial_view(_SHAPE), state_mean=10.0, state_std=_STATE_SCALE),
        device=torch.device("cpu"),
    )

    def by_hand(step_h: float, first: int, transitions: int, *, self_fed: bool) -> torch.Tensor:
        """Return the next states ``[1, L, 4, Y, X]`` of the consecutive transitions of one chain from call ``first`` on."""
        scaled = _STATE_SCALE * (_RAW_OUTPUTS * step_h + torch.arange(first, first + transitions)[:, None])
        added = scaled.cumsum(0) if self_fed else scaled
        states = 10.0 + scaled if output == "state" else torch.tensor(_LEVELS) + added
        return states.view(1, transitions, 4, 1, 1).expand(-1, -1, -1, *_SHAPE)

    stored = torch.tensor(_LEVELS).view(4, 1, 1).expand(2, 5, 4, *_SHAPE).clone()
    model, loss, steps_h = _RememberingNetwork(), _RecordingLoss(), (1.0, 2.0)
    group = UnitGroup(
        items=(0, 1),
        keys=tuple((step, 4) for step in steps_h),
        lengths=(4, 4),
        size=2,
        weights=(1.0, 1.0),
        cases=(0, 1),
        microbatches=((0,), (1,)),
    )
    adapter.begin_group(group, self_fed=self_fed)
    for unit, step in enumerate(steps_h):
        shares = list(adapter.unit_losses(model, _raw(stored[unit : unit + 1], (step,)), loss, positions=(unit,)))
        for evidence in loss.physics[-len(shares) :]:
            assert torch.equal(evidence.dt_hours, torch.full_like(evidence.dt_hours, step))
            first = round(float(evidence.start_hours[0, 0]) / step)
            assert torch.equal(evidence.prediction, by_hand(step, first, evidence.prediction.shape[1], self_fed=self_fed))

    views = adapter.evaluation_step(model, adapter.prepare_batch(_raw(stored, steps_h), device=torch.device("cpu")))
    assert views.time_steps_h == steps_h
    assert torch.equal(views.physical_prediction, torch.cat([by_hand(step, 0, 4, self_fed=True) for step in steps_h]))
    rolled = views.physical_prediction[0, :, 0, 0, 0].tolist()
    assert rolled == ([302.0, 306.0, 312.0, 320.0] if output == "increment" else [12.0, 14.0, 16.0, 18.0])


@pytest.mark.parametrize(
    ("raw_water", "increments"),
    [pytest.param(-8.0, (-106.0, -6.0), id="far-below-zero"), pytest.param(-5.0000005, (-100.0, -(2.0**-20)), id="within-the-rounding-of-100")],
)
def test_the_water_bound_acts_on_a_predicted_next_state_and_leaves_its_increment_free(raw_water: float, increments: tuple[float, float]) -> None:
    """
    A predicted ``w_surf`` of -6 or -1e-6 becomes zero in every step; the increment to it stays that of the network, from 100 and from zero.

    Every cell of both steps counts as clamped and as a violation of the first hour, also where the float32 increment of -100 no longer
    tells -1e-6 from zero, and ``w_int`` above the bound keeps its value.
    """
    adapter = _adapter(output="state", nonnegative_water=True, state_mean=10.0)
    model = _ConstantIncrement((145.0, -4.75, raw_water, 45.0))
    stored = torch.tensor(_LEVELS).view(4, 1, 1).expand(1, 3, 4, *_SHAPE).clone()
    batch = adapter.prepare_batch(_raw(stored), device=torch.device("cpu"))
    views = adapter.evaluation_step(model, batch)

    assert views.physical_prediction[0, :, :, 0, 0].tolist() == [[300.0, 0.5, 0.0, 100.0]] * 2
    assert views.clamped_cells == {"w_surf": 2 * _SHAPE[0] * _SHAPE[1], "w_int": 0}
    assert (views.bound_violations["w_surf"], views.bound_violations["w_int"]) == ((1.0,), (None,))
    raw = model.increment.expand(1, 4, *_SHAPE)
    for current, increment in zip((batch.state, views.physical_prediction[:, 0]), increments, strict=True):
        state, decoded = adapter.tensorizer.reconstruct_next_state_diagnostic(current, raw)
        assert (float(state[0, 2, 0, 0]), float(decoded[0, 2, 0, 0])) == (0.0, increment)


def test_only_finite_negative_cells_count_as_clamped() -> None:
    """A cell whose decoded water is minus infinity stays so and stops its case; the bound changed only the finite cells below zero."""
    stored = torch.tensor(_LEVELS).view(4, 1, 1).expand(1, 3, 4, *_SHAPE).clone()
    model = _ConstantIncrement()
    model.increment = torch.tensor((0.0, 0.0, -60.0, -60.0)).view(1, 4, 1, 1).repeat(1, 1, *_SHAPE)
    model.increment[0, 2, 0, 0] = -math.inf
    adapter = _adapter(nonnegative_water=True)
    views = adapter.evaluation_step(model, adapter.prepare_batch(_raw(stored), device=torch.device("cpu")))

    assert views.physical_prediction[0, 0, 2, 0, 0] == -math.inf
    assert not bool(views.case_complete[0])
    cells = _SHAPE[0] * _SHAPE[1]
    assert views.clamped_cells == {"w_surf": cells - 1, "w_int": cells}
