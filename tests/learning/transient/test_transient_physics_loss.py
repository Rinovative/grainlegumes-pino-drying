"""Protect the transient physics loss: its residual terms, schedules, fixed-value binding and refusal classes.

Responsibilities:
  - Check every physics term against a direct evaluation of the drying residual module, for both time schemes and chi values
    and under negative exchange (rewetting)
  - Check that a physics term differentiates through a self-fed start state and that inactive equations are never evaluated
  - Check the interior crop and its refusal, zero-target terms and the warm-up
  - Check the physics start time: float32 stored times against its tolerance, transitions before it add zero and no
    gradient, also when their residual is not finite, and a zero start keeps the plain mean bit for bit
  - Check the fixed-value binding of the loss state and the stable data-only loss state
  - Check that refused predicted states are a divergence, also in a transition before the start time, and refused stored
    inputs, a backward-Euler start and a zero residual scale factor included, an error
  - Check the start states the adapter hands the loss under teacher forcing and in self-fed rollouts, and that it hands
    over the stored pressure and drawn kinetics also when the network sees neither

Design principles:
  - Small smooth synthetic states inside the equations' domain, with intervals and inlet values that differ per transition;
    expected values come from the residual module itself

This module does NOT:
  - Test the drying equations; ``tests/domain/test_drying_residuals.py`` owns them
  - Run training; the transient lifecycle tests train a physics-informed run
"""

from __future__ import annotations

import copy
import dataclasses
import re
from typing import TYPE_CHECKING, Any, Literal

import pytest
import torch
from support import configs
from support.scaling import model_inputs, spatial_view, transient_scaling

from src import domain, learning
from src.datasets.runtime.dataset_runtime_units import UnitGroup
from src.domain.physics import domain_physics_transient_drying as drying
from src.experiments import experiments_console as console
from src.learning.transient import learning_transient_adapter as adapter
from src.learning.transient.learning_transient_tensorizer import TransientBatch

if TYPE_CHECKING:
    from collections.abc import Callable

_TASK = domain.tasks.registry.get_task("transient_drying")
_FIXED = {
    "cp_w": 4180.0,
    "h_fg": 2418200.0,
    "D_v_air": 2.811e-05,
    "M_v": 0.01801528,
    "U_wall": 3.69,
    "p_ref": 101325.0,
    "phi_clip_min": 1e-06,
    "phi_clip_max": 0.999,
    "T_kin_ref": 308.15,
}
_SPACING = (0.01, 0.02)
_UNITS, _STEPS, _SIZE = 2, 2, 8
_TERMS = learning.losses.factory.TRANSIENT_PHYSICS_TERMS
_SCALARS = ("r_surf_0", "r_int_surf", "f_surf", "E_a", "A_osw", "B_osw", "C_osw", "k_gr", "cp_gr_dry")


def _config(
    *, targets: dict[str, float], time_scheme: str = "trapezoid", chi: int = 1, crop: int = 1, start_h: float | dict[str, float | None] = 0.0
) -> dict[str, Any]:
    """Return the resolved loss part of a physics-informed transient config with ``targets`` (others 0), warming up over half of the budget.

    A number as ``start_h`` is the start hour of every model step of ``_inputs``.
    """
    physics = configs.transient_physics(targets={term: targets.get(term, 0.0) for term in _TERMS}, time_scheme=time_scheme)
    by_step = start_h if isinstance(start_h, dict) else dict.fromkeys(("dt_0p25", "dt_0p5", "dt_1", "dt_2"), start_h)
    physics.update(interior_crop=crop, chi=chi, start_h=by_step)
    return {
        "task": _TASK.id,
        "loss": {"data": {"weight": 1.0}, "physics": physics},
    }


def _loss(**kwargs: Any) -> learning.losses.transient.TransientPhysicsLoss:
    """Build the physics loss on CPU from ``_config``."""
    loss = learning.losses.factory.build_training_loss(_config(**kwargs), grid_spacing=_SPACING, fixed_values=_FIXED)
    assert isinstance(loss, learning.losses.transient.TransientPhysicsLoss)
    return loss


def _inputs(*, stored_current: bool = True, w_surf: float = 100.0) -> learning.losses.transient.TransientPhysicsInputs:
    """Return smooth in-domain evidence of ``_UNITS`` units and ``_STEPS`` transitions; ``w_surf`` lies above w_eq (about 50 kg/m^3) by default."""
    generator = torch.Generator().manual_seed(3)
    ys, xs = torch.meshgrid(torch.arange(_SIZE) * _SPACING[0], torch.arange(_SIZE) * _SPACING[1], indexing="ij")
    wave = torch.sin(3.0 * xs + 2.0 * ys)
    base = torch.stack((300.0 + wave, 0.5 + 0.05 * wave, w_surf + wave, 110.0 + wave))
    states = base.expand(_UNITS, _STEPS + 1, 4, _SIZE, _SIZE) + 0.01 * torch.rand(_UNITS, _STEPS + 1, 4, _SIZE, _SIZE, generator=generator)
    static = torch.stack((xs, ys, 0.01 * wave, 0.1 + 0.01 * wave, 10.0 * wave, 0.4 + 0.01 * wave, 600.0 + wave)).expand(_UNITS, 7, _SIZE, _SIZE)
    scalars = torch.tensor((1e-4, 0.2, 0.3, 25000.0, 10.0, -0.05, 0.4, 0.15, 1500.0)).expand(_UNITS, 9)
    # Intervals and inlet values differ per transition, and the inlet values at t_n from those at t_{n+1}.
    transitions = torch.arange(_UNITS * _STEPS, dtype=torch.float32).view(_UNITS, _STEPS, 1)
    boundary = torch.tensor((305.0, 306.0, 0.008, 0.009, 295.0, 305.5, 0.0085)) + transitions * torch.tensor((2.0, 2.0, 1e-3, 1e-3, 0, 2.0, 1e-3))
    prediction = states[:, 1:].clone()
    current = states[:, :-1] if stored_current else torch.cat((states[:, :1], prediction[:, :-1]), dim=1)
    return learning.losses.transient.TransientPhysicsInputs(
        current=current.contiguous(),
        prediction=prediction,
        static=static.contiguous(),
        scalars=scalars.contiguous(),
        boundary=boundary.contiguous(),
        dt_hours=0.25 * 2.0 ** transitions.view(_UNITS, _STEPS),
        start_hours=transitions.view(_UNITS, _STEPS).clone(),  # unit 0 starts its transitions at 0 and 1 h, unit 1 at 2 and 3 h
        stored_current=stored_current,
    )


def _components(loss: learning.losses.transient.TransientPhysicsLoss, inputs: Any) -> dict[str, torch.Tensor]:
    """Return the loss components of zero data error."""
    scaled = torch.zeros(_UNITS, _STEPS, 4, _SIZE, _SIZE)
    return loss.unit_components(scaled, y=scaled, x=inputs)


def _transitions(inputs: learning.losses.transient.TransientPhysicsInputs) -> tuple[drying.DryingState, drying.DryingState, drying.DryingCase]:
    """Return the start and end states and the case of every transition, flattened to ``[U * L, Y, X]``."""
    flat = (_UNITS * _STEPS, 4, _SIZE, _SIZE)
    start, end = (drying.DryingState(*value.reshape(flat).unbind(1)) for value in (inputs.current, inputs.prediction))
    static = inputs.static.repeat_interleave(_STEPS, dim=0)
    scalars = inputs.scalars.repeat_interleave(_STEPS, dim=0).view(-1, 9, 1, 1)
    case = drying.DryingCase(
        eps_bed=static[:, 5], rho_bu_dry=static[:, 6], u=static[:, 2], v=static[:, 3], p=static[:, 4],
        T_amb=inputs.boundary.reshape(-1, 7, 1, 1)[:, 4], **{name: scalars[:, index] for index, name in enumerate(_SCALARS)},
    )  # fmt: skip
    return start, end, case


def _expected(
    inputs: learning.losses.transient.TransientPhysicsInputs, *, time_scheme: str, chi: Literal[0, 1], counted: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """Return every unweighted term ``[U]`` evaluated with the residual module's full API, cropped by one cell.

    ``counted`` ``[U, L]`` marks the transitions that contribute; the others add zero to the mean over all ``L`` (all count by default).
    """
    mask = torch.ones(_UNITS, _STEPS, dtype=torch.bool) if counted is None else counted
    start, end, case = _transitions(inputs)
    boundary = inputs.boundary.reshape(-1, 7, 1, 1)
    fixed = drying.drying_fixed_values(_FIXED)
    dt = 3600.0 * inputs.dt_hours.reshape(-1, 1, 1)
    rates = drying.DryingState(*((getattr(end, name) - getattr(start, name)) / dt for name in ("T", "phi", "w_surf", "w_int")))
    operator = domain.physics.derivatives.build_derivative_operator("physical")
    spacing = _SPACING[::-1]
    states = (end,) if time_scheme == "backward_euler" else (start, end)
    evaluated = [
        drying.interior_storage(state, rates, case, fixed, chi=chi) + drying.interior_operator(state, case, fixed, operator, *spacing)
        for state in states
    ]
    water = case.r_surf_0 * case.rho_bu_dry.mean(dim=(-2, -1), keepdim=True)
    scales = {"heat": _FIXED["h_fg"] * water} | dict.fromkeys(("vapour", "surface_water", "internal_water", "total_water"), water)

    def mean_square(values: torch.Tensor) -> torch.Tensor:
        return (values.square().flatten(1).mean(dim=1).view(_UNITS, _STEPS) * mask).mean(dim=1)

    terms = {
        name: mean_square((sum(getattr(item, name) for item in evaluated) / len(evaluated) / scale)[:, 1:-1, 1:-1]) for name, scale in scales.items()
    }
    edges = drying.boundary_residuals(end, case, fixed, operator, *spacing, T_in=boundary[:, 1], omega_in=boundary[:, 3])
    height = (_SIZE - 1) * _SPACING[0]
    edge_scale = {"heat": scales["heat"] * height, "vapour": water * height}
    squares = [mean_square(getattr(edges, item.name) / edge_scale[item.name.rsplit("_", 1)[1]].flatten(1)) for item in dataclasses.fields(edges)]
    return terms | {"boundary": torch.stack(squares).mean(dim=0)}


@pytest.mark.parametrize(("time_scheme", "chi", "w_surf"), [("trapezoid", 1, 100.0), ("backward_euler", 0, 100.0), ("trapezoid", 1, 20.0)])
def test_every_physics_term_is_the_scaled_mean_square_of_the_module_residual(time_scheme: str, chi: Literal[0, 1], w_surf: float) -> None:
    """Every term equals its weight times the residual module's scaled, cropped mean square, also under two-way sorption's rewetting."""
    targets = {term: float(index + 1) for index, term in enumerate(_TERMS)}
    loss = _loss(targets=targets, time_scheme=time_scheme, chi=chi)
    loss.set_progress(0.5)
    inputs = _inputs(w_surf=w_surf)
    start, end, case = _transitions(inputs)
    exchange = [drying.evaporation_rate(state, case, drying.drying_fixed_values(_FIXED)) for state in (start, end)]
    assert all(bool((rate > 0).all()) is (w_surf == 100.0) and bool((rate < 0).all()) is (w_surf == 20.0) for rate in exchange)
    components = _components(loss, inputs)
    expected = _expected(inputs, time_scheme=time_scheme, chi=chi)
    for term in _TERMS:
        torch.testing.assert_close(components[term], targets[term] * expected[term])
    assert set(loss.component_names) == set(components)
    torch.testing.assert_close(components["total"], components["data"] + sum(components[term] for term in _TERMS))


_TOLERANCE = domain.time_axis.TIME_TOLERANCE_H


@pytest.mark.parametrize(
    ("origin", "start_h", "counted"),
    [
        (0.0, 1.0 + 0.5 * _TOLERANCE, ((False, True), (True, True))),
        (0.0, 1.0 + 2.0 * _TOLERANCE, ((False, False), (True, True))),
        # From 100 h one float32 step (7.6e-6 h) exceeds the tolerance, so a float32 comparison would count the second case.
        (100.0, 100.0 + 0.5 * _TOLERANCE, ((True, True), (True, True))),
        (100.0, 100.0 + 3.0 * _TOLERANCE, ((False, True), (True, True))),
        # The transitions of _inputs have the steps 0.25, 0.5, 1 and 2 h and start at 0, 1, 2 and 3 h.
        (0.0, {"dt_0p25": 0.0, "dt_0p5": 2.0, "dt_1": 2.0, "dt_2": None}, ((True, False), (True, False))),
    ],
    ids=[
        "start-within-tolerance-counts",
        "earlier-start-adds-zero",
        "float32-time-within-tolerance-counts",
        "float32-time-earlier-adds-zero",
        "every-step-by-its-own-hour",
    ],
)
def test_transitions_starting_before_the_start_time_add_zero_to_every_term(
    origin: float, start_h: float | dict[str, float | None], counted: tuple[tuple[bool, ...], ...]
) -> None:
    """A float32 stored t_n counts from t_n >= start_h minus the time tolerance; the others add zero, and each term stays the mean over all L."""
    targets = dict.fromkeys(_TERMS, 1.0)
    loss = _loss(targets=targets, start_h=start_h)
    loss.set_progress(0.5)
    inputs = _inputs()
    inputs = dataclasses.replace(inputs, start_hours=inputs.start_hours + origin)
    assert inputs.start_hours.dtype == torch.float32
    components = _components(loss, inputs)
    expected = _expected(inputs, time_scheme="trapezoid", chi=1, counted=torch.tensor(counted))
    for term in _TERMS:
        torch.testing.assert_close(components[term], expected[term])


def test_a_zero_start_time_keeps_the_mean_over_the_transitions_bit_for_bit() -> None:
    """With start_h 0 every stored transition counts, and each term is bitwise the plain mean of its per-transition values.

    Each transition evaluated as a unit of its own gives its per-transition value, since the mean over one value is the value.
    """
    loss = _loss(targets=dict.fromkeys(_TERMS, 1.0))
    loss.set_progress(0.5)
    inputs = _inputs()
    single = dataclasses.replace(
        inputs,
        current=inputs.current.flatten(0, 1).unsqueeze(1),
        prediction=inputs.prediction.flatten(0, 1).unsqueeze(1),
        static=inputs.static.repeat_interleave(_STEPS, dim=0),
        scalars=inputs.scalars.repeat_interleave(_STEPS, dim=0),
        boundary=inputs.boundary.flatten(0, 1).unsqueeze(1),
        dt_hours=inputs.dt_hours.reshape(-1, 1),
        start_hours=inputs.start_hours.reshape(-1, 1),
    )
    scaled = torch.zeros(_UNITS * _STEPS, 1, 4, _SIZE, _SIZE)
    per_transition = loss.unit_components(scaled, y=scaled, x=single)
    components = _components(loss, inputs)
    for term in _TERMS:
        assert torch.equal(components[term], per_transition[term].view(_UNITS, _STEPS).mean(dim=1)), term


def test_a_non_finite_residual_of_an_uncounted_transition_reaches_neither_the_loss_nor_a_gradient() -> None:
    """An overflowing residual of an uncounted transition leaves the loss and every gradient finite, as beside a finite one.

    The uncounted transition is evaluated on detached states and replaced, not multiplied by zero, in the term.
    """
    every, counted = (_loss(targets=dict.fromkeys(_TERMS, 1.0), start_h=start_h) for start_h in (0.0, 1.0))
    for loss in (every, counted):
        loss.set_progress(0.5)
    overflowing = _inputs()
    overflowing.current[0, 0, 3] = 1e38  # the rate from this stored w_int overflows the residual of the transition at 0 h
    assert not bool(_components(every, overflowing)["internal_water"][0].isfinite())

    def total_and_gradients(inputs: learning.losses.transient.TransientPhysicsInputs) -> tuple[torch.Tensor | None, ...]:
        """Return the summed total and its gradients in every start and end state."""
        current, prediction = (value.clone().requires_grad_(True) for value in (inputs.current, inputs.prediction))
        total = _components(counted, dataclasses.replace(inputs, current=current, prediction=prediction))["total"].sum()
        total.backward()
        return total.detach(), current.grad, prediction.grad

    poisoned, finite = total_and_gradients(overflowing), total_and_gradients(_inputs())
    assert poisoned[0] is not None
    assert bool(poisoned[0] > 0)
    for value, expected in zip(poisoned, finite, strict=True):
        assert value is not None
        assert bool(value.isfinite().all())
        torch.testing.assert_close(value, expected)


def test_an_interval_of_a_model_step_the_loss_was_not_built_for_is_refused() -> None:
    """A stored interval without an entry in start_h is an error, never a transition that silently counts or adds zero."""
    loss = _loss(targets={"boundary": 1.0}, start_h={"dt_0p25": 0.0, "dt_0p5": 0.0, "dt_1": None})
    loss.set_progress(0.5)
    with pytest.raises(ValueError, match="no start time"):
        _components(loss, _inputs())


def test_a_physics_term_differentiates_through_the_self_fed_start_state() -> None:
    """The second transition's residual reaches the model's first prediction through its start state alone, never detached."""
    loss = _loss(targets={"internal_water": 1.0}, time_scheme="backward_euler")
    loss.set_progress(0.5)
    inputs = _inputs(stored_current=False)
    first = inputs.prediction[:, :1].clone().requires_grad_(True)
    # The first prediction enters as the second transition's start; as the first transition's end it carries no gradient.
    self_fed = dataclasses.replace(
        inputs, current=torch.cat((inputs.current[:, :1], first), dim=1), prediction=torch.cat((first.detach(), inputs.prediction[:, 1:]), dim=1)
    )
    _components(loss, self_fed)["internal_water"].sum().backward()
    assert first.grad is not None
    assert bool((first.grad[:, 0, 3, 1:-1, 1:-1] != 0).all())


def test_the_loss_evaluates_only_the_equations_of_its_active_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    """With heat inactive the loss never evaluates the bed conductivity or heat capacity, which only the heat equation needs."""
    calls: list[str] = []

    def counted(name: str) -> Callable[..., torch.Tensor]:
        original = getattr(drying, name)

        def call(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls.append(name)
            return original(*args, **kwargs)

        return call

    for name in ("effective_conductivity", "effective_heat_capacity"):
        monkeypatch.setattr(drying, name, counted(name))
    for targets, evaluated in (({"vapour": 1.0, "surface_water": 1.0, "internal_water": 1.0, "total_water": 1.0}, False), ({"heat": 1.0}, True)):
        calls.clear()
        loss = _loss(targets=targets)
        loss.set_progress(0.5)
        _components(loss, _inputs())
        assert bool(calls) is evaluated, calls


def test_the_interior_crop_removes_edge_cells_from_every_interior_term() -> None:
    """A predicted error confined to the outer column changes the uncropped term and leaves the cropped one unchanged."""
    reference, spiked = _inputs(), _inputs()
    spiked.prediction[:, :, 3, :, 0] += 5.0
    for crop, changes in ((0, True), (1, False)):
        loss = _loss(targets={"internal_water": 1.0}, crop=crop)
        loss.set_progress(0.5)
        before, after = (_components(loss, inputs)["internal_water"] for inputs in (reference, spiked))
        assert bool((before != after).any()) is changes


def test_a_crop_that_empties_the_grid_is_a_configuration_error_at_the_first_batch() -> None:
    """A crop the grid cannot hold is refused at once, also while the warm-up weights are zero, and never as a divergence."""
    loss = _loss(targets={"internal_water": 1.0}, crop=_SIZE // 2)
    for progress in (0.0, 0.5):
        loss.set_progress(progress)
        with pytest.raises(ValueError, match="removes the complete spatial domain"):
            _components(loss, _inputs())


def test_zero_targets_report_zeros_and_the_warm_up_ramps_linearly() -> None:
    """Zero-target terms stay zero; the others ramp from zero over the warm-up, whose share the startup line names."""
    loss = _loss(targets={"boundary": 4.0, "total_water": 1.0})
    loss.set_progress(0.125)  # a quarter of the warm-up over half the budget
    components = _components(loss, _inputs())
    assert loss.component_weights()["boundary"] == pytest.approx(1.0)
    assert all(bool((components[term] == 0).all()) for term in ("heat", "vapour", "surface_water", "internal_water"))
    assert bool((components["boundary"] > 0).all())
    loss.set_progress(0.0)
    assert all(bool((_components(loss, _inputs())[term] == 0).all()) for term in _TERMS)
    rendered = console._loss_composition(_config(targets={"boundary": 4.0}))
    assert re.findall(r"warmup=([\d.]+)", rendered) == ["0.5"] * len(_TERMS)


def test_the_loss_state_binds_the_fixed_values_and_the_data_only_state_stays_empty() -> None:
    """A saved physics loss state restores only into a loss with the same fixed values; the data-only loss keeps no state."""
    loss = _loss(targets={"boundary": 1.0})
    state = copy.deepcopy(loss.state_dict())
    assert set(state) == {"progress", "_extra_state"}
    _loss(targets={"boundary": 1.0}).load_state_dict(state)
    other = learning.losses.factory.build_training_loss(
        _config(targets={"boundary": 1.0}), grid_spacing=_SPACING, fixed_values={**_FIXED, "h_fg": 2.0e6}
    )
    with pytest.raises(ValueError, match="other fixed physical values"):
        other.load_state_dict(state)
    data_only = {"task": _TASK.id, "loss": {"data": {"weight": 1.0}, "physics": {"enabled": False}}}
    assert dict(learning.losses.factory.build_training_loss(data_only).state_dict()) == {}


@pytest.mark.parametrize("start_h", [0.0, 1.0], ids=["counted", "before-the-start-time"])
def test_a_prediction_outside_the_domain_diverges_also_before_the_start_time(start_h: float) -> None:
    """The residuals of every transition are evaluated, so a predicted state outside the equations' domain raises the loop's divergence."""
    loss = _loss(targets={"total_water": 1.0}, start_h=start_h)
    loss.set_progress(0.5)
    inputs = _inputs()
    inputs.prediction[0, 0, 0] -= 250.0  # T at the end of unit 0's transition at 0 h
    with pytest.raises(FloatingPointError) as raised:
        _components(loss, inputs)
    assert isinstance(raised.value.__cause__, drying.DryingDomainError)


@pytest.mark.parametrize("time_scheme", ["trapezoid", "backward_euler"])
def test_a_stored_start_outside_the_domain_is_refused_as_stored(time_scheme: str) -> None:
    """A stored start outside the domain is an error, also under backward Euler, where it enters only through the rates."""
    loss = _loss(targets={"internal_water": 1.0}, time_scheme=time_scheme)
    loss.set_progress(0.5)
    inputs = _inputs()
    inputs.current[:, 1, 0] = 50.0  # the stored start of each unit's second transition; every predicted end stays in the domain
    with pytest.raises(ValueError, match=r"leave the domain.*state\.T within") as raised:
        _components(loss, inputs)
    assert type(raised.value) is drying.DryingDomainError


@pytest.mark.parametrize(("field", "index"), [("scalars", 0), ("static", 6)], ids=["r_surf_0", "rho_bu_dry"])
def test_a_stored_zero_factor_of_the_residual_scale_is_refused_as_stored(field: str, index: int) -> None:
    """A stored r_surf_0 or rho_bu_dry of zero passes the domain checks but zeroes S_w: an error, never a divergence of valid predictions."""
    loss = _loss(targets={"total_water": 1.0})
    loss.set_progress(0.5)
    inputs = _inputs()
    getattr(inputs, field)[:, index] = 0.0
    with pytest.raises(ValueError, match="positive stored r_surf_0 and mean rho_bu_dry") as raised:
        _components(loss, inputs)
    assert type(raised.value) is ValueError


def _batch(states: torch.Tensor) -> TransientBatch:
    """Return a window batch whose stored states are ``states`` ``[U, L + 1, 4, Y, X]``; the other fields are unused placeholders."""
    units, length = states.shape[0], states.shape[1] - 1
    times = torch.arange(length, dtype=torch.float32).expand(units, length)
    return TransientBatch(
        state=states[:, 0],
        next_state=states[:, 1:],
        static=torch.zeros(units, 7, _SIZE, _SIZE),
        boundary=torch.zeros(units, length, 7),
        scalars=torch.zeros(units, 9),
        t_n=times,
        t_n_plus_1=times + 1,
        dt=torch.ones(units, length),
    )


def test_the_adapter_hands_stored_start_states_under_teacher_forcing_and_its_own_predictions_when_self_fed() -> None:
    """Teacher forcing starts each transition from the stored state; a self-fed rollout from the window's first state, then its predictions."""
    stored = torch.rand(_UNITS, _STEPS + 1, 4, _SIZE, _SIZE)
    prediction = torch.rand(_UNITS, _STEPS, 4, _SIZE, _SIZE, requires_grad=True)
    loss = _loss(targets={"boundary": 1.0})
    teacher = adapter._physics_inputs(loss, _batch(stored), prediction, teacher_forced=True)
    self_fed = adapter._physics_inputs(loss, _batch(stored), prediction, teacher_forced=False)
    assert teacher is not None
    assert self_fed is not None
    torch.testing.assert_close(teacher.current, stored[:, :-1])
    assert teacher.stored_current
    assert not teacher.current.requires_grad
    torch.testing.assert_close(self_fed.current[:, 0], stored[:, 0])
    torch.testing.assert_close(self_fed.current[:, 1], prediction[:, 0])
    self_fed.current[:, 1].sum().backward()
    assert prediction.grad is not None
    assert bool((prediction.grad[:, 0] == 1).all())
    assert adapter._physics_inputs(torch.nn.Identity(), _batch(stored), prediction, teacher_forced=True) is None


def test_the_residuals_get_the_stored_pressure_and_drawn_kinetics_that_the_network_does_not_see(monkeypatch: pytest.MonkeyPatch) -> None:
    """With pressure off and the kinetics as rates, the adapter still hands the loss the stored ``p``, ``r_surf_0`` and ``r_int_surf``."""
    changes: dict[str, Any] = {"pressure": False, "kinetics": "rates"}
    config = configs.resolve(configs.transient_config() | {"model_inputs": model_inputs(**changes)})
    scaling = transient_scaling(spatial_view((_SIZE, _SIZE)), **changes)
    training = adapter.build_transient_training_adapter(config, scaling=scaling, device=torch.device("cpu"))
    unseen = ("p", "r_surf_0", "r_int_surf")
    assert set(unseen).isdisjoint(training.tensorizer.spec.model_channel_names)

    inputs = _inputs()
    hours = torch.arange(_STEPS + 1, dtype=torch.float32).expand(_UNITS, -1)
    raw = {
        "state": inputs.current[:, 0],
        "next_state": inputs.prediction,
        "static": inputs.static,
        "scalars": inputs.scalars,
        "boundary": inputs.boundary,
        "time": {"t_n": hours[:, :-1], "t_n_plus_1": hours[:, 1:], "dt": hours.diff(dim=1)},
    }
    _, _, stored = _transitions(inputs)
    evaluated: list[drying.DryingCase] = []
    build = drying.DryingCase

    def recorded(**fields: torch.Tensor) -> drying.DryingCase:
        evaluated.append(build(**fields))
        return evaluated[-1]

    monkeypatch.setattr(drying, "DryingCase", recorded)
    loss = _loss(targets=dict.fromkeys(_TERMS, 1.0))
    loss.set_progress(0.5)
    # A zero network predicts the stored start states, which lie inside the equations' domain.
    model = torch.nn.Conv2d(training.tensorizer.spec.in_channels, len(_TASK.output_names), kernel_size=1)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    units = tuple(range(_UNITS))
    group = UnitGroup(
        items=units,
        keys=((1.0, _STEPS),) * _UNITS,
        lengths=(_STEPS,) * _UNITS,
        size=_UNITS,
        weights=(1.0,) * _UNITS,
        cases=units,
        microbatches=(units,),
    )
    training.begin_group(group, self_fed=False)
    list(training.unit_losses(model, raw, loss, positions=units))

    (case,) = evaluated
    for name in unseen:
        assert torch.equal(getattr(case, name), getattr(stored, name)), name
