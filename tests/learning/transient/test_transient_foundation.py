"""Protect transient tensorization and the case-equal transient Train scaling fit from stored cases.

Responsibilities:
  - Check model channel order with the step channel, the unscaled ``dt`` channel, and time-evidence refusals
  - Check that every regular step up to 168 h admits one chain, and that a joint or a step end that misses by more
    than float32 rounding late in a case is refused
  - Check the case-equal fit from stored cases against the closed-form computation, its independence of the
    schedule's knot grid, serialization, identity admission, and reconstruction
  - Check every combination of the ``model_inputs`` switches: channel order, shared values and one trained step
  - Check the transforms of material and equilibrium-water inputs in fit and encoding, the refusal of a former scaling
    and of one with other switches, and that a rollout derives those inputs from its own states, passes no gradient
    through them and keeps them finite for extreme ones

Design principles:
  - Fixtures are tiny test-owned stored cases and batches with known statistics
  - Batch times are cast to float32 from float64 stored times and their differences, like the runtime's

This module does NOT:
  - Fit scales from external evaluation data or train transient models
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
from support import configs
from support.scaling import STORED_SCALARS, model_inputs, spatial_view, tensorizer_spec, transient_scaling

from src import datasets, domain
from src.domain.physics import domain_physics_transient_drying as drying
from src.learning.models import learning_models_factory as model_factory
from src.learning.transient.learning_transient_contracts import TransientTensorizerSpec, material_inputs, times_agree
from src.learning.transient.learning_transient_rollout import autonomous_rollout, self_fed_rollout
from src.learning.transient.learning_transient_scaling import fit_transient_scaling
from src.learning.transient.learning_transient_tensorizer import TransientTensorizer

if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.datasets.preprocessing.dataset_preprocessing_normalization import TrainScaling
    from src.learning.learning_temporal import TemporalConditioningKind

_F_SURF_INDEX = 2
_PHI_INDEX = 1
_W_SURF_INDEX = 2
_W_INT_INDEX = 3
# The input fields of the base switches in channel order, written out.
_BASE_FIELDS = (
    *("T", "phi", "w_surf", "w_int", "x", "y", "u", "v", "p", "eps_bed", "rho_bu_dry"),
    *("T_in_bc_t_n", "T_in_bc_t_n_plus_1", "omega_in_bc_t_n", "omega_in_bc_t_n_plus_1", "T_amb", "T_in_bc_step_mean", "omega_in_bc_step_mean"),
    *("r_surf_0", "r_int_surf", "f_surf", "w_eq", "dw_eq_dT", "dw_eq_dphi", "k_gr", "cp_gr_dry"),
)
_RATES = ("surface_evaporation_rate", "internal_exchange_rate")
_BOUNDARY = tuple(field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.step_boundary_conditioning)
# Float32 resolves 2**-16 h between 128 h and 256 h; times four units apart there are distinct stored times.
_FOUR_FLOAT32_UNITS_LATE_H = 4 * 2.0**-16


def _digest(label: str) -> str:
    """Return one deterministic test-owned SHA-256 digest."""
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _stored_case(
    name: str,
    count: int,
    *,
    interval_h: float = 1.0,
    offset: float = 0.0,
    f_surf: float = 0.25,
    knots_h: tuple[float, ...] | None = None,
) -> datasets.contracts.transient.StoredTransientCase:
    """Return one stored 2 x 2 case of ``count`` regular states and a linear inlet schedule over its extent."""
    extent = (count - 1) * interval_h
    times = np.array((0.0, extent) if knots_h is None else knots_h, dtype=np.float64)
    # A linear schedule, so inserting knots on the line leaves the function unchanged.
    values = np.stack((300.0 + offset + times, 0.01 + 0.002 * times + 0.001 * offset), axis=-1)
    scalars = np.array(STORED_SCALARS, dtype=np.float32) * np.float32(1.0 + offset)
    scalars[_F_SURF_INDEX] = f_surf
    return datasets.contracts.transient.StoredTransientCase(
        package_case_id=name,
        states=(np.arange(count * 16, dtype=np.float32).reshape(count, 4, 2, 2) * 0.5 + offset).astype(np.float32),
        state_time=np.arange(count, dtype=np.float64) * interval_h,
        stored_interval_h=interval_h,
        static=(np.arange(28, dtype=np.float32).reshape(7, 2, 2) + offset).astype(np.float32),
        scalars=scalars,
        T_amb=295.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(times, values),
        exact_stop_time=None,
        exact_stop_state=None,
    )


def _spec(temporal: TemporalConditioningKind = "normalized_current_time", **input_changes: Any) -> TransientTensorizerSpec:
    """Return one authoritative tensorizer selection."""
    return tensorizer_spec(temporal, **input_changes)


def _fit(
    cases: Iterable[datasets.contracts.transient.StoredTransientCase], label: str = "membership", *, horizon: float = 10.0, **input_changes: Any
) -> TrainScaling:
    """Fit the transient scaling of the default tensorizer, or of one with other model inputs, on a 2 x 2 grid."""
    return fit_transient_scaling(
        cases,
        preprocessing=datasets.preprocessing.normalization.preprocessing_spec(
            "transient_drying", spatial_view=spatial_view((2, 2)), tensorizer=_spec(**input_changes).as_dict()
        ),
        dataset_identity={"dataset_id": "synthetic", "index_digest": _digest("index")},
        train_membership_digest=_digest(label),
        horizon=horizon,
    )


def _artifact(*, horizon: float = 10.0) -> TrainScaling:
    """Fit one tiny valid scaling from two cases."""
    return _fit([_stored_case("a", 3), _stored_case("b", 4, offset=2.0, f_surf=0.6)], "train-membership", horizon=horizon)


def _chain_batch(stored_times: torch.Tensor) -> dict[str, Any]:
    """Collate one chain per row of float64 stored times ``[B, L+1]``, cast to float32 after their difference like the runtime."""
    rows, rollout_length = stored_times.shape[0], stored_times.shape[1] - 1
    state = torch.arange(16, dtype=torch.float32).reshape(1, 4, 2, 2).repeat(rows, 1, 1, 1)
    boundary = torch.tensor([300.0, 301.0, 0.01, 0.02, 295.0, 300.5, 0.015])
    return {
        "state": state,
        "next_state": torch.stack([state + step for step in range(1, rollout_length + 1)], dim=1),
        "static": torch.arange(28, dtype=torch.float32).reshape(1, 7, 2, 2).repeat(rows, 1, 1, 1),
        "boundary": boundary.repeat(rows, rollout_length, 1),
        "scalars": torch.tensor(STORED_SCALARS).repeat(rows, 1),
        "time": {"t_n": stored_times[:, :-1].float(), "t_n_plus_1": stored_times[:, 1:].float(), "dt": stored_times.diff(dim=1).float()},
    }


def _batch(rollout_length: int = 1, *, dt: float = 1.0, start_h: float = 0.0) -> dict[str, Any]:
    """Collate one tiny physical one-step or rollout batch of one chain at step ``dt`` from ``start_h``."""
    return _chain_batch(start_h + torch.arange(rollout_length + 1, dtype=torch.float64).reshape(1, -1) * dt)


@pytest.mark.parametrize(
    ("temporal", "tail"),
    [("none", ("dt",)), ("normalized_current_time", ("dt", "normalized_current_time"))],
)
def test_model_channels_append_the_step_and_then_optional_time(temporal: TemporalConditioningKind, tail: tuple[str, ...]) -> None:
    """Every model sees the step channel after the input fields; normalized current time follows only when configured."""
    spec = _spec(temporal)
    assert spec.model_channel_names == (*_BASE_FIELDS, *tail)
    assert spec.in_channels == len(_BASE_FIELDS) + len(tail)
    assert spec.positional_embedding is None


@pytest.mark.parametrize("kinetics", ["drawn", "rates"])
@pytest.mark.parametrize("equilibrium_distance", [False, True])
@pytest.mark.parametrize("pressure", [True, False])
def test_every_combination_of_model_inputs_trains_one_self_fed_step(pressure: bool, equilibrium_distance: bool, kinetics: str) -> None:
    """
    Each combination has its written-out channels, keeps the base values of every shared channel and trains a tiny FNO built from its config.

    The physical batch still holds the pressure that the network does not see, so the physics loss reads it in every combination.
    """
    changes = {"pressure": pressure, "equilibrium_distance": equilibrium_distance, "kinetics": kinetics}
    fields = [name for name in _BASE_FIELDS if pressure or name != "p"]
    if equilibrium_distance:
        fields.insert(fields.index("dw_eq_dphi") + 1, "equilibrium_distance")
    if kinetics == "rates":
        fields[fields.index("r_surf_0") : fields.index("f_surf")] = _RATES
    spec, view = tensorizer_spec(**changes), spatial_view((12, 12))
    assert spec.model_channel_names == (*fields, "dt")

    raw = _batch(2)
    raw["state"] = torch.tensor([293.15, 0.5, 90.0, 95.0]).view(1, 4, 1, 1).expand(1, 4, 12, 12)
    raw["next_state"] = raw["state"].unsqueeze(1).expand(1, 2, 4, 12, 12)
    raw["static"] = torch.linspace(1.0, 600.0, 7).view(1, 7, 1, 1).expand(1, 7, 12, 12)
    tensorizer = TransientTensorizer(spec, transient_scaling(view, state_std=100.0, **changes))
    batch = tensorizer.tensorize(raw)
    base = TransientTensorizer(tensorizer_spec(), transient_scaling(view, state_std=100.0)).tensorize(raw)
    base_names = tensorizer_spec().model_channel_names
    for position, name in enumerate(spec.model_channel_names):
        if name in base_names:
            assert torch.equal(batch.sequence_input[:, :, position], base.sequence_input[:, :, base_names.index(name)]), name
    assert torch.equal(batch.static, raw["static"])

    config = configs.resolve(configs.transient_stage_a_only_config() | {"model_inputs": changes})
    assert config["model"]["params"]["in_channels"] == len(fields) + 1
    model = model_factory.build_model(config, device=torch.device("cpu"))
    rollout = self_fed_rollout(model, batch, tensorizer, model_kind="fno")
    rollout.normalized_prediction.square().mean().backward()
    assert bool(torch.isfinite(rollout.physical_prediction).all())
    assert all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())


@pytest.mark.parametrize("dt", [0.25, 1.0])
def test_tensorizer_feeds_dt_in_hours_unscaled_to_every_assembled_step(dt: float) -> None:
    """One-step and teacher-forced inputs carry the item's step in hours, unscaled, in the dt channel."""
    artifact = _artifact()
    tensorizer = TransientTensorizer(_spec(), artifact)
    one_step = tensorizer.tensorize(_batch(dt=dt))
    rollout = tensorizer.tensorize(_batch(3, dt=dt))
    index = _spec().model_channel_names.index("dt")

    assert one_step.step_input.shape == (1, len(_BASE_FIELDS) + 2, 2, 2)
    assert rollout.sequence_input.shape == (1, 3, len(_BASE_FIELDS) + 2, 2, 2)
    assert torch.equal(rollout.sequence_input[:, :, index], torch.full((1, 3, 2, 2), dt))
    assert torch.equal(one_step.step_input[:, index], torch.full((1, 2, 2), dt))
    assert torch.equal(rollout.sequence_input[:, 1, 0:4], artifact.encode_state(rollout.next_state[:, 0]))
    torch.testing.assert_close(rollout.sequence_input[:, 2, -1], torch.full((1, 2, 2), 2.0 * dt / artifact.regular_horizon))


@pytest.mark.parametrize(("step", "sums_exact"), [(0.1, False), (0.25, True), (0.3, False), (1.0, True)])
def test_every_float32_step_of_a_regular_axis_up_to_168_h_is_one_chain(step: float, sums_exact: bool) -> None:
    """
    Every transition and joint of a regular axis up to 168 h is admitted, 64.0 to 64.1 h at 0.1 h included.

    The rows are the two-transition chains from every stored time. On the 0.1 h and 0.3 h axes some float32 sums
    ``t_n + dt`` miss ``t_n_plus_1`` by more than the bare time tolerance, so only the rounding allowance admits them.
    """
    stored = torch.arange(domain.time_axis.steps_in(168.0, step) + 1, dtype=torch.float64) * step
    batch = _chain_batch(stored.unfold(0, 3, 1))
    time = batch["time"]
    bare_miss = (time["t_n"] + time["dt"] - time["t_n_plus_1"]).abs()
    assert bool((bare_miss <= domain.time_axis.TIME_TOLERANCE_H).all()) is sums_exact

    assert torch.equal(TransientTensorizer(_spec(), _artifact(horizon=168.0)).tensorize(batch).dt, time["dt"])


def test_float32_steps_of_one_chain_within_the_stored_clock_budget_form_one_chain() -> None:
    """
    Two 16.2 h steps of one admitted 0.1 h clock, bent apart by its stored-time budget, round to neighbouring float32 values.

    They are 1.9e-6 h apart after rounding, more than the bare time tolerance, and still one step of one chain, while
    two steps one minimum stored interval apart stay two steps at the top of the horizon.
    """
    stored = torch.arange(487, dtype=torch.float64) * 0.1
    stored[[162, 324, 486]] += torch.tensor([1.2e-7, -1.2e-7, 1.2e-7], dtype=torch.float64)
    domain.time_axis.RegularClock.from_times_at(stored.numpy(), 0.1)
    batch = _chain_batch(stored[[162, 324, 486]].reshape(1, -1))
    dt = batch["time"]["dt"]
    assert float((dt[0, 1] - dt[0, 0]).abs()) > domain.time_axis.TIME_TOLERANCE_H

    assert times_agree(dt, dt[:, :1])
    assert times_agree(dt, 16.2)
    assert torch.equal(TransientTensorizer(_spec(), _artifact(horizon=168.0)).tensorize(batch).dt, dt)
    assert not times_agree(torch.tensor(168.0), 168.0 - 1 / 60)


def test_transitions_that_do_not_join_are_refused_as_a_chain() -> None:
    """Float32 times four units apart late in a case are two times, so rows [167.7, 167.8] and [167.8, 167.9] h moved that far apart do not join."""
    assert not times_agree(torch.tensor(168.0), 168.00006103515625)
    gap = _batch(2, dt=0.1, start_h=167.7)
    gap["time"]["t_n"][0, 1] += _FOUR_FLOAT32_UNITS_LATE_H
    gap["time"]["t_n_plus_1"][0, 1] += _FOUR_FLOAT32_UNITS_LATE_H
    with pytest.raises(ValueError, match="one chain"):
        TransientTensorizer(_spec(), _artifact(horizon=168.0)).tensorize(gap)


def test_a_step_that_misses_its_end_by_more_than_float32_rounding_is_refused() -> None:
    """A 0.10006 h step from 167.9 h ends four float32 units past 168.0 h, beyond the rounding of its operands there."""
    wrong = _batch(dt=0.1, start_h=167.9)
    wrong["time"]["dt"].fill_(0.10006)
    with pytest.raises(ValueError, match="dt = t_n_plus_1 - t_n"):
        TransientTensorizer(_spec(), _artifact(horizon=168.0)).tensorize(wrong)


def test_endpoints_and_step_means_remain_independent_features() -> None:
    """Each boundary field moves only its own channel."""
    tensorizer = TransientTensorizer(_spec(), _artifact())
    names = _spec().model_channel_names
    base_input = tensorizer.tensorize(_batch()).step_input
    for field in ("T_in_bc_t_n", "T_in_bc_t_n_plus_1", "T_in_bc_step_mean", "omega_in_bc_step_mean"):
        changed = _batch()
        changed["boundary"][0, 0, _BOUNDARY.index(field)] += 2.0
        changed_input = tensorizer.tensorize(changed).step_input
        moved = {name for position, name in enumerate(names) if not torch.equal(base_input[:, position], changed_input[:, position])}
        assert moved == {field}


def _case_equal(values_by_case: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the direct float64 mean and population std of ``[channel, value]`` blocks in which every case weighs one."""
    weights = np.concatenate([np.full(block.shape[1], 1.0 / (len(values_by_case) * block.shape[1])) for block in values_by_case])
    matrix = np.concatenate([block.astype(np.float64) for block in values_by_case], axis=1)
    mean = (matrix * weights).sum(axis=1)
    variance = ((matrix - mean[:, None]) ** 2 * weights).sum(axis=1)
    return torch.from_numpy(mean), torch.from_numpy(np.sqrt(variance))


def test_fit_equals_the_closed_form_case_equal_moments_of_stored_cases() -> None:
    """Two cases of different state counts and intervals weigh one each; omega comes from the schedule at the state times."""
    cases = [_stored_case("short", 2, interval_h=1.0, f_surf=0.25), _stored_case("long", 9, interval_h=0.25, offset=3.0, f_surf=0.6)]
    artifact = _fit(cases)

    def grain(case: datasets.contracts.transient.StoredTransientCase) -> np.ndarray:
        fraction = float(case.scalars[_F_SURF_INDEX])
        return (fraction * case.states[:, _W_SURF_INDEX] + (1.0 - fraction) * case.states[:, _W_INT_INDEX]).reshape(1, -1)

    def scalars(case: datasets.contracts.transient.StoredTransientCase) -> np.ndarray:
        r_surf_0, r_int_surf, f_surf, _a, _b, _c, k_gr, cp_gr_dry = case.scalars.astype(np.float64)
        return np.array([[np.log(r_surf_0)], [np.log(r_int_surf)], [np.log(f_surf / (1.0 - f_surf))], [np.log(k_gr)], [np.log(cp_gr_dry)]])

    expected = {
        "state": [case.states.transpose(1, 0, 2, 3).reshape(4, -1) for case in cases],
        "grain_moisture": [grain(case) for case in cases],
        "static": [case.static.reshape(7, -1) for case in cases],
        "scalar": [scalars(case) for case in cases],
        "omega_boundary": [case.schedule.at(case.state_time)[:, 1].reshape(1, -1) for case in cases],
    }
    assert artifact.train_case_count == len(cases)
    assert artifact.preprocessing["fit_policy"] == "case_equal_regular_states_schedule_at_regular_times"
    for name, blocks in expected.items():
        mean, std = _case_equal(blocks)
        torch.testing.assert_close(artifact.group(name).mean, mean.to(torch.float32), rtol=1.0e-6, atol=1.0e-6)
        torch.testing.assert_close(artifact.group(name).std, std.to(torch.float32), rtol=1.0e-6, atol=1.0e-6)


def _uniform_case(name: str, count: int, *, phi: float, r_surf_0: float, f_surf: float) -> datasets.contracts.transient.StoredTransientCase:
    """Return one stored case of ``count`` equal states at 293.15 K and ``phi`` with a dry bulk density of 600 kg/m^3."""
    case = _stored_case(name, count, knots_h=(0.0, float(count)))
    scalars = np.array((r_surf_0, STORED_SCALARS[1], f_surf, *STORED_SCALARS[3:]), dtype=np.float32)
    states = np.broadcast_to(np.array((293.15, phi, 90.0, 95.0), dtype=np.float32)[None, :, None, None], (count, 4, 2, 2)).copy()
    return dataclasses.replace(case, states=states, static=np.full((7, 2, 2), 600.0, dtype=np.float32), scalars=scalars)


def test_drawn_scalars_and_equilibrium_inputs_are_fitted_in_their_declared_transform() -> None:
    """
    Two Train cases of one and three states give the hand-computed log, logit and linear moments, each case weighing one.

    With A + 20 B = 11 and C = 0.5, phi = 0.5 and 0.8 have the ratio powers 1 and 2: w_eq = 66 and 132 kg/m^3,
    dw_eq/dT = -0.3 and -0.6 kg/(m^3 K), dw_eq/dphi = w_eq C / (phi (1 - phi)) = 132 and 412.5 kg/m^3.
    """
    artifact = _fit([_uniform_case("a", 1, phi=0.5, r_surf_0=1.0e-4, f_surf=0.2), _uniform_case("b", 3, phi=0.8, r_surf_0=4.0e-4, f_surf=0.8)])
    log = np.log
    equilibrium, scalar = artifact.group("equilibrium"), artifact.group("scalar")

    assert equilibrium.names == ("w_eq", "dw_eq_dT", "dw_eq_dphi")
    np.testing.assert_allclose(equilibrium.mean, [99.0, -0.45, (log(132.0) + log(412.5)) / 2], rtol=1.0e-5)
    np.testing.assert_allclose(equilibrium.std, [33.0, 0.15, (log(412.5) - log(132.0)) / 2], rtol=1.0e-5)
    assert scalar.names == ("r_surf_0", "r_int_surf", "f_surf", "k_gr", "cp_gr_dry")
    np.testing.assert_allclose(scalar.mean, [log(2.0e-4), log(0.2), 0.0, log(0.3), log(2000.0)], rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(scalar.std, [log(2.0), 0.0, log(4.0), 0.0, 0.0], rtol=1.0e-6, atol=1.0e-6)

    # The encoder applies the transforms of the fit, also after the artifact's round trip: the cases lie one std either side.
    restored = type(artifact).from_state_dict(artifact.state_dict())
    stored = torch.tensor([[1.0e-4, 0.2, 0.2, 12.0, -0.05, 0.5, 0.3, 2000.0], [4.0e-4, 0.2, 0.8, 12.0, -0.05, 0.5, 0.3, 2000.0]])
    np.testing.assert_allclose(restored.encode_scalars(material_inputs(stored, scalar.names))[:, [0, 2]], [[-1.0, -1.0], [1.0, 1.0]], rtol=1.0e-5)
    physical = torch.tensor([[66.0, -0.3, 132.0], [132.0, -0.6, 412.5]])[:, :, None, None]
    np.testing.assert_allclose(restored.encode_equilibrium(physical)[..., 0, 0], [[-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]], rtol=1.0e-5)


def test_the_equilibrium_distance_and_the_rates_are_fitted_and_encoded_at_hand_computed_values() -> None:
    """
    The two Train cases of the fit test, whose surface holds 90 kg/m^3: distances 90 - 66 = 24 and 90 - 132 = -42 kg/m^3.

    The evaporation rates are 0.2 * 1e-4 = 2e-5 and 0.8 * 4e-4 = 3.2e-4 1/s; both exchange rates are 1.6e-5 1/s,
    0.8 * 0.2 * 1e-4 and 0.2 * 0.2 * 4e-4, so their logarithm has no spread.
    """
    changes = {"equilibrium_distance": True, "kinetics": "rates"}
    cases = [_uniform_case("a", 1, phi=0.5, r_surf_0=1.0e-4, f_surf=0.2), _uniform_case("b", 3, phi=0.8, r_surf_0=4.0e-4, f_surf=0.8)]
    artifact = _fit(cases, **changes)
    equilibrium, scalar = artifact.group("equilibrium"), artifact.group("scalar")

    assert equilibrium.names == ("w_eq", "dw_eq_dT", "dw_eq_dphi", "equilibrium_distance")
    np.testing.assert_allclose([equilibrium.mean[3], equilibrium.std[3]], [-9.0, 33.0], rtol=1.0e-5)
    assert scalar.names == (*_RATES, "f_surf", "k_gr", "cp_gr_dry")
    np.testing.assert_allclose(scalar.mean[:2], [np.log(8.0e-5), np.log(1.6e-5)], rtol=1.0e-6)
    np.testing.assert_allclose(scalar.std[:2], [np.log(4.0), 0.0], rtol=1.0e-6, atol=1.0e-6)

    spec = _spec(**changes)
    step = TransientTensorizer(spec, artifact).assemble_step(
        torch.from_numpy(cases[1].states[:1]),
        torch.from_numpy(cases[1].static)[None],
        torch.zeros(1, 7),
        torch.from_numpy(cases[1].scalars)[None],
        torch.zeros(1),
        torch.ones(1),
    )
    positions = [spec.model_channel_names.index(name) for name in ("equilibrium_distance", "surface_evaporation_rate")]
    np.testing.assert_allclose(step[0, positions, 0, 0], [-1.0, 1.0], rtol=1.0e-5)


def test_the_rate_inputs_are_the_coefficients_of_the_drying_equations() -> None:
    """The two rates times their driving differences, 90 - 66 and 95 - 90 kg/m^3, are the evaporation and exchange of the physics loss."""
    stored = torch.tensor([STORED_SCALARS], dtype=torch.float64)
    names = [field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.scalar_conditioning]
    unused = torch.zeros(1, 1, 1, dtype=torch.float64)
    material = {name: stored[:, index].view(1, 1, 1) for index, name in enumerate(names)}
    case = drying.DryingCase(eps_bed=unused, rho_bu_dry=unused + 600.0, u=unused, v=unused, p=unused, T_amb=unused, **material)
    state = drying.DryingState(T=unused + 293.15, phi=unused + 0.5, w_surf=unused + 90.0, w_int=unused + 95.0)
    fixed = drying.DryingFixedValues(cp_w=1.0, h_fg=1.0, D_v_air=1.0, M_v=1.0, U_wall=1.0, p_ref=1.0, phi_clip_min=1.0e-6, phi_clip_max=0.999)

    evaporation, exchange = material_inputs(stored, _RATES)[0].tolist()
    assert [evaporation, exchange] == pytest.approx([2.5e-5, 1.5e-5])
    assert drying.evaporation_rate(state, case, fixed).item() == pytest.approx(evaporation * 24.0)
    assert drying.internal_transfer(state, case).item() == pytest.approx(exchange * 5.0)


@pytest.mark.parametrize("kinetics", ["drawn", "rates"])
def test_a_stored_scalar_outside_the_domain_of_its_transform_is_refused(kinetics: str) -> None:
    """A non-positive rate has no logarithm and is refused, never floored."""
    raw = _batch()
    raw["scalars"][0, 0] = 0.0
    tensorizer = TransientTensorizer(tensorizer_spec(kinetics=kinetics), transient_scaling(spatial_view((2, 2)), kinetics=kinetics))
    with pytest.raises(ValueError, match="transformed scalar conditioning"):
        tensorizer.tensorize(raw)


def test_a_scaling_of_the_former_input_contract_is_refused() -> None:
    """A normalizer with raw coefficient statistics is refused by its groups, and one of other transforms by its task contract."""
    artifact = _artifact()
    raw_coefficients = artifact.state_dict()
    del raw_coefficients["groups"]["equilibrium"]
    raw_coefficients["groups"]["scalar"] = {
        "names": [field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.scalar_conditioning],
        "mean": [0.0] * 8,
        "std": [1.0] * 8,
    }
    with pytest.raises(ValueError, match="channel groups"):
        type(artifact).from_state_dict(raw_coefficients)

    task = domain.tasks.registry.get_task("transient_drying")
    untransformed = tuple(dataclasses.replace(field, representation="identity_before_train_normalization") for field in task.inputs)
    other_transforms = artifact.state_dict() | {"task_contract_digest": dataclasses.replace(task, inputs=untransformed).contract_digest}
    with pytest.raises(ValueError, match="task contract"):
        type(artifact).from_state_dict(other_transforms)


@pytest.mark.parametrize("change", [{"pressure": False}, {"equilibrium_distance": True}, {"kinetics": "rates"}])
def test_a_scaling_of_other_model_inputs_is_refused(change: dict[str, Any]) -> None:
    """Every switch is part of the scaling identity: the tensorizer refuses other switches, and groups that contradict them are refused."""
    artifact = _artifact()
    with pytest.raises(ValueError, match="identities disagree"):
        TransientTensorizer(_spec(**change), artifact)
    if "pressure" not in change:
        relabeled = artifact.state_dict()
        relabeled["preprocessing"]["tensorizer"]["model_inputs"] = model_inputs(**change)
        with pytest.raises(ValueError, match="channel groups"):
            type(artifact).from_state_dict(relabeled)


def _equilibrium_tensorizer() -> tuple[TransientTensorizer, list[int]]:
    """Return a tensorizer with zero means and unit scales, and the positions of its four state-derived channels."""
    spec = _spec("none", equilibrium_distance=True)
    positions = [spec.model_channel_names.index(name) for name in ("w_eq", "dw_eq_dT", "dw_eq_dphi", "equilibrium_distance")]
    return TransientTensorizer(spec, transient_scaling(spatial_view((2, 2)), equilibrium_distance=True)), positions


def test_autonomous_rollout_derives_the_equilibrium_inputs_from_its_own_predicted_state() -> None:
    """
    The second step sees the isotherm at the predicted phi = 0.8, not at the start state's 0.5; values as in the fit test.

    The model also adds 10 kg/m^3 surface water, so the distance goes from 90 - 66 = 24 to 100 - 132 = -32 kg/m^3.
    """
    tensorizer, positions = _equilibrium_tensorizer()
    seen: list[torch.Tensor] = []

    class _HumidityStep(torch.nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            seen.append(value[:, positions, 0, 0])
            return torch.tensor([0.0, 0.3, 10.0, 0.0]).view(1, 4, 1, 1).expand(1, 4, 2, 2)

    rollout = autonomous_rollout(
        _HumidityStep(),
        tensorizer,
        state=torch.tensor([293.15, 0.5, 90.0, 95.0]).view(1, 4, 1, 1).expand(1, 4, 2, 2),
        static=torch.full((1, 7, 2, 2), 600.0),
        boundary=torch.zeros(1, 2, 7),
        scalars=torch.tensor([STORED_SCALARS]),
        t_n=torch.tensor([[0.0, 1.0]]),
        dt=torch.ones(1, 2),
        model_kind="fno",
    )

    assert bool(rollout.prediction_available.all())
    np.testing.assert_allclose(torch.cat(seen), [[66.0, -0.3, np.log(132.0), 24.0], [132.0, -0.6, np.log(412.5), -32.0]], rtol=1.0e-5)


def test_self_fed_gradient_reaches_an_earlier_state_only_through_the_state_channels() -> None:
    """
    Three self-fed steps at and beyond the humidity bounds, and at an overflowing temperature, keep the state feedback's gradient.

    The model holds every state and weighs the change of the phi channel by 0.5 and of each equilibrium-water input by 1. Through
    the state alone the terminal phi's gradient by a cell's offset runs 1, 1.5 * 1 + 1 = 2.5, 1.5 * 2.5 + 1 = 4.75. A path through
    the derived inputs would multiply it at every step by their slopes, about -5e5 at phi = 1e-6, and make it NaN at -1e38 K.
    """
    tensorizer, positions = _equilibrium_tensorizer()
    raw = _batch(3)
    temperature, phi = (293.15, 293.15, 293.15, -1.0e38), (1.0e-6, 0.998, 0.9995, 0.999)
    raw["state"] = torch.tensor([temperature, phi, (90.0,) * 4, (95.0,) * 4]).view(1, 4, 2, 2)
    batch = tensorizer.tensorize(raw)

    class _HoldState(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.offset = torch.nn.Parameter(torch.zeros(2, 2))

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            change = value - batch.step_input
            step = self.offset + 0.5 * change[:, _PHI_INDEX] + change[:, positions].sum(dim=1)
            still = torch.zeros_like(step)
            return torch.stack((still, step, still, still), dim=1)

    model = _HoldState()
    rollout = self_fed_rollout(model, batch, tensorizer, model_kind="fno")
    assert torch.equal(rollout.physical_prediction, batch.state.unsqueeze(1).expand(-1, 3, -1, -1, -1))
    rollout.normalized_prediction[:, -1, _PHI_INDEX].sum().backward()
    assert model.offset.grad is not None
    assert model.offset.grad.tolist() == [[4.75, 4.75], [4.75, 4.75]]


def test_encoded_equilibrium_inputs_saturate_where_a_finite_state_overflows_or_a_train_scale_is_at_its_floor() -> None:
    """At -1e38 K and phi = 0.999 w_eq, dw_eq/dphi and the distance leave float32, and equal Train states floor every scale; all stay finite."""
    artifact = _fit([_uniform_case("a", 1, phi=0.5, r_surf_0=1.0e-4, f_surf=0.2)], equilibrium_distance=True)
    assert torch.equal(artifact.group("equilibrium").std, torch.zeros(4))
    _, positions = _equilibrium_tensorizer()
    state = torch.tensor([-1.0e38, 0.999, 90.0, 95.0]).view(1, 4, 1, 1).expand(1, 4, 2, 2)
    step = TransientTensorizer(_spec(equilibrium_distance=True), artifact).assemble_step(
        state, torch.full((1, 7, 2, 2), 600.0), torch.zeros(1, 7), torch.tensor([STORED_SCALARS]), torch.zeros(1), torch.ones(1)
    )
    encoded = step[0, positions, 0, 0]
    assert bool(torch.isfinite(encoded).all()), encoded
    limit = datasets.preprocessing.normalization.STATE_DERIVED_ENCODED_LIMIT
    assert encoded.tolist() == [limit, -limit, limit, -limit]


def test_extreme_predicted_states_give_finite_inputs() -> None:
    """Humidity outside [0, 1] takes the clip bounds' values; a non-positive isotherm factor and an overflow stay finite."""
    tensorizer, positions = _equilibrium_tensorizer()

    def equilibrium(temperature: tuple[float, ...], phi: tuple[float, ...]) -> torch.Tensor:
        state = torch.stack([torch.tensor(temperature), torch.tensor(phi), torch.zeros(4), torch.zeros(4)]).view(1, 4, 2, 2)
        step = tensorizer.assemble_step(
            state, torch.full((1, 7, 2, 2), 600.0), torch.zeros(1, 7), torch.tensor([STORED_SCALARS]), torch.zeros(1), torch.ones(1)
        )
        assert bool(torch.isfinite(step).all())
        return step[0, positions].flatten(1)

    clipped = equilibrium((300.0,) * 4, (-0.1, 0.0, 1.0, 1.2))
    assert torch.equal(clipped, equilibrium((300.0,) * 4, (1.0e-6, 1.0e-6, 0.999, 0.999)))
    # A + B (T - 273.15) is zero near 513 K and negative above it.
    extreme = equilibrium((600.0, 1.0e38, -1.0e38, 300.0), (0.5, 1.0e30, -1.0e30, 0.5))
    floor = np.log(datasets.preprocessing.normalization.STATE_DERIVED_LOG_FLOOR)
    np.testing.assert_allclose(extreme[2, :2], [floor, floor], rtol=1.0e-6)


def test_fit_is_identical_for_the_same_cases_on_another_schedule_knot_grid() -> None:
    """The fit sees no model step and no knot grid: the same stored cases give the same scaling."""
    coarse = _fit([_stored_case("a", 5, interval_h=0.25), _stored_case("b", 3, offset=1.0)])
    fine = _fit([_stored_case("a", 5, interval_h=0.25, knots_h=(0.0, 0.5, 0.75, 1.0)), _stored_case("b", 3, offset=1.0, knots_h=(0.0, 1.0, 2.0))])
    assert fine.digest == coarse.digest


def test_fit_refuses_a_repeated_case_another_payload_and_a_case_past_the_horizon() -> None:
    """Admit each Train case once, as a stored case, within the configured horizon."""
    with pytest.raises(ValueError, match="twice"):
        _fit([_stored_case("a", 2), _stored_case("a", 2)])
    with pytest.raises(TypeError, match="StoredTransientCase"):
        _fit([{"state": torch.zeros(4, 2, 2)}])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="past the configured horizon"):
        _fit([_stored_case("a", 4)], horizon=2.0)


def test_scaling_persists_raw_zero_statistics_and_floors_the_operational_scale() -> None:
    """Keep exact-zero statistics while every encoding divides by the floored scale."""
    case = _stored_case("zero", 2)
    artifact = _fit([dataclasses.replace(case, states=np.zeros_like(case.states))], "zero-state")

    assert torch.equal(artifact.group("state").std, torch.zeros(4))
    assert torch.equal(artifact.state_scale, torch.full((4,), datasets.preprocessing.normalization.SCALE_FLOOR))


def test_scaling_serialization_is_strict_and_device_independent() -> None:
    """Keep runtime transfer hash-stable and let the tensorizer refuse a tampered identity."""
    artifact = _artifact()
    state = artifact.state_dict()
    restored = type(artifact).from_state_dict(state)
    on_cpu = restored.to(torch.device("cpu"))

    assert restored.digest == artifact.digest == on_cpu.digest
    assert restored.spatial_shape == artifact.spatial_shape
    assert all(statistics.mean.device == torch.device("cpu") for statistics in on_cpu.groups.values())

    changed_shape = copy.deepcopy(state)
    changed_shape["spatial_shape"] = [0, 2]
    with pytest.raises(ValueError, match="spatial_shape"):
        type(artifact).from_state_dict(changed_shape)

    for key, value in (("model_channel_names", ["wrong"]), ("positional_embedding", "grid")):
        changed = copy.deepcopy(state)
        changed["preprocessing"]["tensorizer"][key] = value
        with pytest.raises(ValueError, match="identities disagree"):
            TransientTensorizer(_spec(), type(artifact).from_state_dict(changed))


def _expected_identity(artifact: TrainScaling) -> dict[str, Any]:
    """Return the envelope scaling identity that exactly matches one scaling's repeated identity fields."""
    return {
        "task": artifact.task,
        "task_contract_digest": artifact.task_contract_digest,
        "dataset": copy.deepcopy(dict(artifact.dataset_identity)),
        "train_membership_digest": artifact.train_membership_digest,
        "preprocessing": copy.deepcopy(dict(artifact.preprocessing)),
    }


@pytest.mark.parametrize(
    ("field", "reported"),
    [
        ("dataset_identity", "dataset_identity"),
        ("train_membership_digest", "train_membership_digest"),
        ("tensorizer", "preprocessing"),
        ("spatial_view", "preprocessing"),
    ],
)
def test_scaling_state_is_admitted_only_under_every_repeated_envelope_identity(field: str, reported: str) -> None:
    """Refuse a state whose repeated identity field differs from the envelope identity, naming the field."""
    artifact = _artifact()
    identity = _expected_identity(artifact)
    normalization = datasets.preprocessing.normalization
    assert normalization.admit_scaling_state(artifact.state_dict(), identity=identity).digest == artifact.digest

    changed = copy.deepcopy(identity)
    if field == "dataset_identity":
        changed["dataset"]["dataset_id"] = "foreign"
    elif field == "train_membership_digest":
        changed["train_membership_digest"] = _digest("foreign-membership")
    elif field == "tensorizer":
        changed["preprocessing"]["tensorizer"] = _spec(temporal="none").as_dict()
    else:
        changed["preprocessing"]["spatial_view"]["effective_nx"] += 1
    with pytest.raises(ValueError, match=reported):
        normalization.admit_scaling_state(artifact.state_dict(), identity=changed)


def test_scaling_rejects_direct_runtime_dtype_mismatch() -> None:
    """Keep scaling dtype admission strict for callers that bypass preparation."""
    with pytest.raises(ValueError, match="scaling device/dtype"):
        _artifact().encode_state(torch.zeros((1, 4, 2, 2), dtype=torch.float64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
def test_cuda_scaling_rejects_direct_cpu_state() -> None:
    """Keep scaling device admission strict for an unprepared CPU state."""
    artifact = _artifact().to(torch.device("cuda", torch.cuda.current_device()))
    with pytest.raises(ValueError, match="scaling device/dtype"):
        artifact.encode_state(torch.zeros((1, 4, 2, 2), dtype=torch.float32))


def test_zero_delta_reconstruction_is_exact_and_differentiable() -> None:
    """Preserve exact zeros and gradient flow through physical reconstruction."""
    tensorizer = TransientTensorizer(_spec(), _artifact())
    current = _batch()["state"].clone().requires_grad_(True)
    scaled_delta = torch.zeros_like(current, requires_grad=True)

    physical = tensorizer.reconstruct_next_state(current, scaled_delta)
    assert torch.equal(physical, current)
    physical.sum().backward()
    assert current.grad is not None
    assert scaled_delta.grad is not None


def test_invalid_time_shape_and_finiteness_fail_closed() -> None:
    """Reject a dt that disagrees with the timestamps or changes along a chain, and tensor-contract drift."""
    tensorizer = TransientTensorizer(_spec(), _artifact())

    wrong_dt = _batch(dt=0.25)
    wrong_dt["time"]["dt"][0, 0] = 1.0
    with pytest.raises(ValueError, match="dt = t_n_plus_1 - t_n"):
        tensorizer.tensorize(wrong_dt)

    mixed = _batch(2, dt=0.25)
    mixed["time"]["dt"][0, 1] = 0.5
    mixed["time"]["t_n_plus_1"][0, 1] = mixed["time"]["t_n"][0, 1] + 0.5
    with pytest.raises(ValueError, match="one positive step per sample"):
        tensorizer.tensorize(mixed)

    nonfinite = _batch()
    nonfinite["state"][0, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite"):
        tensorizer.tensorize(nonfinite)

    with pytest.raises(ValueError, match="current_state"):
        tensorizer.assemble_step(
            current_state=torch.zeros(1, 4, 2),
            static=torch.zeros(1, 7, 2, 2),
            boundary=torch.zeros(1, len(_BOUNDARY)),
            scalars=torch.zeros(1, 8),
            t_n=torch.zeros(1),
            dt=torch.ones(1),
        )
