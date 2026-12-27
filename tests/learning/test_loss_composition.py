"""Protect semantic supervised/physics loss composition and deterministic warmup.

Responsibilities:
  - Check named per-case supervised/physics components, warmup, normalization, telemetry, and monitor
    failures
  - Check the group-weighted state loss of both tasks, its velocity vector term, and its absolute H1
    option in metres
  - Check that every physics term carries gradients through the normalizers to the prediction
  - Check that the physics terms do not change when a case is scaled with its inlet pressure
  - Check that a steady PI update gives the same step for any memory split of its cases

Design principles:
  - Disabled physics has explicit zero components

This module does NOT:
  - Verify domain equation values or evaluation metric algebra
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from support import configs
from support.scaling import steady_scaling
from torch.optim.sgd import SGD
from torch.utils.data import DataLoader

from src import domain, learning
from src.datasets.runtime import dataset_runtime_units as units

if TYPE_CHECKING:
    from collections.abc import Sequence

_MIDPOINT_EPOCH = 2
_TASK = domain.tasks.registry.get_task("steady_flow")
_TRANSIENT_TASK = domain.tasks.registry.get_task("transient_drying")
_TRANSIENT_WEIGHTS = {"T": 1 / 3, "phi": 1 / 3, "w_surf": 1 / 6, "w_int": 1 / 6}
# Rows and columns of the manufactured batch: one metre over 13 rows, two over 11 columns.
_GRID_SPACING = (1.0 / 12.0, 0.2)
_TARGET_WEIGHTS = {"momentum": 2.0, "continuity": 4.0, "boundary": 3.0}


class _AffineScaling:
    """Encode and decode through test-owned ``(mean, scale)`` pairs per field; the default changes nothing."""

    def __init__(self, *, states: Sequence[tuple[float, float]] | None = None, inputs: Sequence[tuple[float, float]] | None = None) -> None:
        self.states = torch.tensor(states or [(0.0, 1.0)] * len(_TASK.output_names), dtype=torch.float64)
        self.inputs = torch.tensor(inputs or [(0.0, 1.0)] * len(_TASK.input_names), dtype=torch.float64)

    @staticmethod
    def encode(value: torch.Tensor, statistics: torch.Tensor) -> torch.Tensor:
        """Normalize one ``[B, C, Y, X]`` tensor."""
        mean, scale = statistics.to(value).T[:, None, :, None, None]
        return (value - mean) / scale

    def decode_inputs(self, value: torch.Tensor, *, reference: torch.Tensor | None = None) -> torch.Tensor:
        """Return physical inputs."""
        del reference
        mean, scale = self.inputs.to(value).T[:, None, :, None, None]
        return value * scale + mean

    def decode_state(self, value: torch.Tensor, *, reference: torch.Tensor | None = None) -> torch.Tensor:
        """Return physical states."""
        del reference
        mean, scale = self.states.to(value).T[:, None, :, None, None]
        return value * scale + mean

    def group(self, name: str) -> Any:
        """Return the state names and Train scales like a scaling group."""
        assert name == "state"
        return SimpleNamespace(names=_TASK.output_names, scale=self.states[:, 1])


def _physics_loss(*, budget_epochs: int = 8, share: float = 0.5, scaling: Any = None) -> Any:
    """Build a PI loss with crop one, distinct term targets and linear warm-ups over a share of its budget."""
    raw: Any = configs.direct_config(physics_enabled=True)
    for term, target in _TARGET_WEIGHTS.items():
        raw["loss"]["physics"][f"{term}_weight"] = {"target": target, "warmup": {"kind": "linear", "budget_share": share}}
    raw["training"]["budget_epochs"] = budget_epochs
    raw["loss"]["physics"]["interior_crop"] = 1
    loss = learning.losses.factory.build_training_loss(configs.resolve(raw), grid_spacing=_GRID_SPACING)
    loss.set_scaling(_AffineScaling() if scaling is None else scaling)
    return loss


def _manufactured_batch(*, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one manufactured steady-flow batch: a bed-like permeability of 1e-8 m² and small velocities that grow along x and y."""
    # Both axes hold at least the 10 points spectral Fourier continuation needs.
    y, x = torch.meshgrid(torch.linspace(0.0, 1.0, 13, dtype=dtype), torch.linspace(0.0, 2.0, 11, dtype=dtype), indexing="ij")
    zeros = torch.zeros_like(x)
    inlet = zeros.clone()
    inlet[0] = 1.0
    permeability = torch.full_like(x, -8.0)  # log10 of m²
    fields = {"x": x, "y": y, "Kxx": permeability, "Kyy": permeability, "Kxy": zeros, "eps_bed": torch.full_like(x, 0.5), "p_in_bc": inlet}
    # A height-dependent v gives every cross-section a different volume flux.
    states = {"p": zeros, "u": 1e-5 * x, "v": 1e-5 * y}
    inputs = torch.stack([fields[name] for name in _TASK.input_names])[None]
    prediction = torch.stack([states[name] for name in _TASK.output_names])[None]
    return inputs, prediction, torch.zeros_like(prediction)


def _batch_components(loss: Any, pred: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
    """Return every named component averaged over the equally sized cases of one batch."""
    return {name: value.mean() for name, value in loss.unit_components(pred, **kwargs).items()}


def test_physics_composition_weighting_and_linear_warmup() -> None:
    """
    Evaluate one manufactured PI batch at warmup epochs zero, two, and four.

    Every physics component is its applied weight times the dimensionless domain diagnostic, the components
    sum exactly, and explicit epoch state persists for deterministic resume.
    """
    loss = _physics_loss()
    inputs, pred, target = _manufactured_batch()
    diagnostics = loss.compute_physics_diagnostics(pred, x=inputs)
    for epoch, fraction in ((0, 0.0), (_MIDPOINT_EPOCH, 0.5), (4, 1.0)):
        components = _batch_components(loss, pred, x=inputs, y=target, epoch=epoch)
        assert tuple(components) == loss.component_names
        for term, weight in _TARGET_WEIGHTS.items():
            value = getattr(diagnostics, f"{term}_mse")
            assert value > 0.0
            assert components[term] == pytest.approx(fraction * weight * value)
        assert components["total"] == pytest.approx(components["data"] + components["momentum"] + components["continuity"] + components["boundary"])
    # A physics term is the batch mean given to every case, so its case mean is the batch value.
    per_case = loss.unit_components(pred.expand(2, -1, -1, -1), x=inputs.expand(2, -1, -1, -1), y=target.expand(2, -1, -1, -1), epoch=4)
    assert all(value.shape == (2,) for value in per_case.values())
    assert torch.equal(per_case["momentum"][0], per_case["momentum"][1])
    assert loss.component_weights(epoch=2) == {"data": 1.0, **{term: 0.5 * weight for term, weight in _TARGET_WEIGHTS.items()}}
    assert loss.telemetry_state(epoch=2) == {
        key: value for term, weight in _TARGET_WEIGHTS.items() for key, value in ((f"weight_{term}", 0.5 * weight), (f"warmup_{term}_fraction", 0.5))
    }

    loss.set_epoch(_MIDPOINT_EPOCH)
    assert loss(pred, x=inputs, y=target) == pytest.approx(_batch_components(loss, pred, x=inputs, y=target, epoch=2)["total"])
    assert int(loss.state_dict()["current_epoch"].item()) == _MIDPOINT_EPOCH
    with pytest.raises(ValueError, match="non-negative number"):
        loss.set_epoch(-1)


@pytest.mark.parametrize(
    ("share", "budget_epochs", "ramp"),
    [
        (0.2, 1, {0.0: 0.0, 0.1: 0.5, 0.2: 1.0, 0.9: 1.0}),
        (0.5, 5, {0.0: 0.0, 0.5: 0.2, 1.25: 0.5, 2.5: 1.0, 4.9: 1.0}),
        (0.0, 5, {0.0: 1.0, 4.9: 1.0}),
    ],
    ids=["inside-the-first-pass", "over-2.5-passes", "without-a-ramp"],
)
def test_a_physics_weight_ramps_in_fractions_of_a_pass_over_its_share_of_the_budget(
    share: float, budget_epochs: int, ramp: dict[float, float]
) -> None:
    """The applied weight is linear in the committed passes, also between whole ones, and reaches its target at its share of the budget."""
    loss = _physics_loss(budget_epochs=budget_epochs, share=share)
    applied = {}
    for passes in ramp:
        loss.set_epoch(passes)
        applied[passes] = loss.component_weights()["momentum"] / _TARGET_WEIGHTS["momentum"]

    assert applied == pytest.approx(ramp)


def _constant_errors(errors: Sequence[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a two-sample prediction and target whose Train-scaled error is one constant per channel."""
    target = torch.randn((2, len(errors), 5, 7), generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    return target + torch.tensor(errors, dtype=torch.float64).view(1, -1, 1, 1), target


def test_steady_data_loss_weighs_pressure_and_the_velocity_vector_by_half_and_splits_it_into_u_and_v() -> None:
    """
    Score constant scaled errors with distinct Train scales, a data weight of 0.7 and physics disabled.

    Pressure and the velocity vector each weigh 1/2. The vector term divides the summed physical squared errors by the
    summed squared Train scales, (E_u + E_v) / (s_u^2 + s_v^2), of which u and v report their shares. The physics
    components stay as exact zeros.
    """
    scales, errors = {"p": 2.0, "u": 3.0, "v": 4.0}, {"p": 0.5, "u": 1.5, "v": -2.0}
    request: Any = configs.direct_config(physics_enabled=False)
    request["loss"]["data"]["weight"] = 0.7
    loss = learning.losses.factory.build_training_loss(configs.resolve(request), grid_spacing=_GRID_SPACING)
    prediction, target = _constant_errors([errors[name] for name in _TASK.output_names])
    with pytest.raises(RuntimeError, match="set_scaling"):
        loss.unit_components(prediction, x=None, y=target)
    loss.set_scaling(_AffineScaling(states=[(0.0, scales[name]) for name in _TASK.output_names]))
    components = loss.unit_components(prediction, x=None, y=target)

    vector_scale = scales["u"] ** 2 + scales["v"] ** 2
    parts = {"data_p": 0.35 * errors["p"] ** 2, **{f"data_{name}": 0.35 * (scales[name] * errors[name]) ** 2 / vector_scale for name in ("u", "v")}}
    data = {**parts, "data_velocity": parts["data_u"] + parts["data_v"], "data": sum(parts.values()), "total": sum(parts.values())}
    assert tuple(components) == loss.component_names
    assert {name: value.tolist() for name, value in components.items()} == {
        **{name: pytest.approx([value] * 2) for name, value in data.items()},
        **{term: [0.0, 0.0] for term in _TARGET_WEIGHTS},
    }
    assert loss.telemetry_state() == {}


def test_transient_state_loss_weights_temperature_humidity_and_both_moisture_compartments() -> None:
    """Temperature and humidity weigh 1/3 each and the two moisture compartments 1/6 each, with one named data component per term."""
    errors = {"T": 1.0, "phi": 2.0, "w_surf": 3.0, "w_int": 4.0}
    data_loss = learning.losses.factory.build_data_loss(_TRANSIENT_TASK, "mse")
    loss = learning.losses.transient.TransientStateLoss(data_loss=data_loss, data_weight=2.0)
    prediction, target = _constant_errors([errors[name] for name in _TRANSIENT_TASK.metric_names])

    components = {name: value.mean() for name, value in loss.unit_components(prediction, y=target).items()}

    expected = {f"data_{name}": 2.0 * _TRANSIENT_WEIGHTS[name] * error**2 for name, error in errors.items()}
    assert loss.component_names == ("total", "data", *expected)
    assert components == pytest.approx({"total": sum(expected.values()), "data": sum(expected.values()), **expected})
    with pytest.raises(ValueError, match="data_weight"):
        learning.losses.transient.TransientStateLoss(data_loss=data_loss, data_weight=-1.0)


def test_h1_adds_the_weighted_squared_gradient_error_in_metres_without_wrap() -> None:
    """
    Add linear errors whose physical gradients are exact on a non-square anisotropic grid.

    The H1 loss exceeds the MSE loss by the weighted squared gradient in metres (length scale 1 m);
    a periodic derivative would add the end-to-end jump, and swapped spacings change the value.
    """
    spacing = (0.5, 0.25)
    rows, columns = torch.meshgrid(torch.arange(6, dtype=torch.float64), torch.arange(9, dtype=torch.float64), indexing="ij")
    y, x = rows * spacing[0], columns * spacing[1]
    slopes = {"T": (1.0, 0.0), "phi": (0.0, 2.0), "w_surf": (3.0, -1.0), "w_int": (0.5, 0.5)}
    error = torch.stack([slope_y * y + slope_x * x for slope_y, slope_x in slopes.values()])[None]
    target = torch.zeros_like(error)
    gradient = sum(_TRANSIENT_WEIGHTS[name] * (slope_y**2 + slope_x**2) for name, (slope_y, slope_x) in slopes.items())

    mse = learning.losses.factory.build_data_loss(_TRANSIENT_TASK, "mse")
    h1 = learning.losses.factory.build_data_loss(_TRANSIENT_TASK, "h1", grid_spacing=spacing)

    assert float(h1(error, target)) == pytest.approx(float(mse(error, target)) + gradient, rel=1e-12)
    with pytest.raises(ValueError, match="two positive finite grid spacings"):
        learning.losses.factory.build_data_loss(_TRANSIENT_TASK, "h1")


def test_physics_terms_are_invariant_when_a_case_is_scaled_with_its_inlet_pressure() -> None:
    """
    Decode one normalized prediction through a real steady scaling once at P and once at 4P.

    Both inputs encode identically, the decoded physical pressure scale follows P, and every dimensionless
    physics term is unchanged: the physics loss sees physical values, and the steady representation does
    not depend on the pressure level.
    """
    scaling = steady_scaling((13, 11), state_mean=0.2, state_std=0.5)
    loss = _physics_loss(scaling=scaling)
    inputs, prediction, _target = _manufactured_batch()
    scaled_inputs = inputs.clone()
    scaled_inputs[:, _TASK.input_names.index("p_in_bc")] *= 4.0
    reference, scaled_reference = scaling.state_reference(inputs), scaling.state_reference(scaled_inputs)
    encoded = scaling.encode_inputs(inputs, reference=reference)
    assert torch.equal(encoded, scaling.encode_inputs(scaled_inputs, reference=scaled_reference))
    normalized = scaling.encode_state(prediction, reference=reference)

    base = loss.compute_physics_diagnostics(normalized, x=encoded, reference=reference)
    scaled = loss.compute_physics_diagnostics(normalized, x=encoded, reference=scaled_reference)

    torch.testing.assert_close(scaled.scales.pressure, 4.0 * base.scales.pressure)
    for term in _TARGET_WEIGHTS:
        torch.testing.assert_close(getattr(scaled, f"{term}_mse"), getattr(base, f"{term}_mse"))


def test_the_physics_terms_do_not_depend_on_the_inlet_form_the_network_sees() -> None:
    """The boundary term compares with the inlet profile of the Dataset in both forms, although the encoded inputs differ off the inlet row."""
    inputs, prediction, _target = _manufactured_batch()
    inlet = _TASK.input_names.index("p_in_bc")
    inputs[:, inlet, 0] = torch.linspace(0.8, 1.2, inputs.shape[-1])
    terms, encodings = [], []
    for form in ("inlet_row", "full_height"):
        scaling = steady_scaling((13, 11), state_mean=0.2, state_std=0.5, inlet_pressure=form)
        reference = scaling.state_reference(inputs)
        encodings.append(scaling.encode_inputs(inputs, reference=reference))
        diagnostics = _physics_loss(scaling=scaling).compute_physics_diagnostics(
            scaling.encode_state(prediction, reference=reference), x=encodings[-1], reference=reference
        )
        terms.append(torch.stack([getattr(diagnostics, f"{term}_mse") for term in _TARGET_WEIGHTS]))

    torch.testing.assert_close(terms[1], terms[0])
    assert terms[0][2] > 0.0
    assert not torch.allclose(encodings[0][:, inlet, 1:], encodings[1][:, inlet, 1:])


@pytest.mark.parametrize("term", tuple(_TARGET_WEIGHTS))
def test_each_physics_term_backpropagates_through_the_normalizers_to_the_prediction(term: str) -> None:
    """
    Differentiate one weighted physics term at a float64 prediction with affine normalizers.

    The autograd derivative along a fixed direction must equal a central finite
    difference of the same term, so no term is detached from the prediction or
    loses the normalization scale on its way back to the model output.
    """
    # Distinct non-identity means and scales per channel; velocities are given m/s-sized scales.
    statistics = {"p": (0.1, 0.4), "u": (1e-6, 2e-5), "v": (-2e-6, 3e-5)}
    scaling = _AffineScaling(
        states=[statistics[name] for name in _TASK.output_names],
        inputs=[(0.3 + 0.2 * index, 1.5 + 0.5 * index) for index, _ in enumerate(_TASK.input_names)],
    )
    loss = _physics_loss(scaling=scaling)
    physical_inputs, physical_prediction, target = _manufactured_batch(dtype=torch.float64)
    inputs = scaling.encode(physical_inputs, scaling.inputs)
    prediction = scaling.encode(physical_prediction, scaling.states).requires_grad_(True)
    direction = torch.randn(prediction.shape, generator=torch.Generator().manual_seed(11), dtype=torch.float64)

    def weighted_term(value: torch.Tensor) -> torch.Tensor:
        return _batch_components(loss, value, x=inputs, y=target, epoch=4)[term]

    (gradient,) = torch.autograd.grad(weighted_term(prediction), prediction)
    step = 1e-3
    with torch.no_grad():
        numeric = (weighted_term(prediction + step * direction) - weighted_term(prediction - step * direction)) / (2.0 * step)

    # The reference must be informative: a zero slope would let a detached term pass.
    assert abs(numeric.item()) > 1e-6
    assert (gradient * direction).sum().item() == pytest.approx(numeric.item(), rel=1e-6)


def _steady_update(memory_batch: int) -> tuple[torch.Tensor, dict[str, float]]:
    """Train one steady PI update over four cases split into microbatches of ``memory_batch``; return the stepped weights."""
    inputs, _pred, _target = _manufactured_batch(dtype=torch.float64)
    targets = 1e-5 * torch.randn((4, len(_TASK.output_names), *inputs.shape[-2:]), generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    samples: Any = [{"x": inputs[0], "y": target} for target in targets]
    sampler = units.UnitSampler(unit_kind="case", cases=range(4), keys=None, units_per_update=4, memory_batch=memory_batch, seed=0)
    sampler.begin_epoch(0)
    model = torch.nn.Conv2d(len(_TASK.input_names), len(_TASK.output_names), 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(1e-6 * torch.randn(model.weight.shape, generator=torch.Generator().manual_seed(7), dtype=torch.float64))
    # Four committed passes over the four cases end the four-epoch warm-up, so the update applies the target weights.
    values = learning.training.loop.train_update_groups(
        model,
        DataLoader(samples, batch_sampler=sampler),
        SGD(model.parameters(), lr=1.0),
        _physics_loss(),
        torch.device("cpu"),
        learning.training.loop._SteadyUnits(None, torch.device("cpu")),
        budget=learning.training.budget.StageBudget(unit="units", total=20, units=16, validated_point=16),
    )
    return model.weight.detach().clone(), values


def test_steady_update_gradient_does_not_depend_on_the_memory_split() -> None:
    """
    Train one update of four cases at once and case by case with the PI loss.

    The case losses and the batch-mean physics terms enter divided by the planned
    four units, so a 1 x 4 and a 4 x 1 memory split give the same step, and the
    epoch telemetry reports the units, cases and physics terms of the update.
    """
    whole, values = _steady_update(4)
    split, split_values = _steady_update(1)

    assert torch.allclose(whole, split, rtol=1e-10, atol=1e-18)
    assert split_values["train/loss_total"] == pytest.approx(values["train/loss_total"], rel=1e-10)
    assert (values["train/updates"], values["train/microbatches"], split_values["train/microbatches"]) == (1.0, 1.0, 4.0)
    assert (values["train/units_per_update"], values["train/distinct_cases_per_update"], values["gradient_predictions"]) == (4.0, 4.0, 4.0)
    assert values["physics/train/loss_momentum"] > 0.0
    assert values["physics/train/continuity_weight"] == _TARGET_WEIGHTS["continuity"]


class _ManufacturedMonitorModel(torch.nn.Module):
    """Predict the manufactured state for every case and record the call."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[int, bool, bool]] = []

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Record the cases, the inference mode and the gradient mode."""
        self.calls.append((inputs.shape[0], torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
        return _manufactured_batch()[1].expand(inputs.shape[0], -1, -1, -1)


def _monitor(model: torch.nn.Module, loss: Any) -> dict[str, float]:
    """Evaluate the physics monitor on at most two of three equal cases."""
    inputs, _pred, target = _manufactured_batch()
    samples: Any = [{"x": inputs[0], "y": target[0]}] * 3
    return learning.training.loop.evaluate_physics_monitor(model, DataLoader(samples, batch_size=3), loss, torch.device("cpu"), None, max_cases=2)


def test_physics_monitor_is_bounded_and_reports_the_three_terms_of_a_supervised_run() -> None:
    """The monitor reads exactly the bound in inference mode and reports the dimensionless domain diagnostics, also with the physics loss disabled."""
    config = configs.resolve(configs.direct_config(physics_enabled=False))
    loss = learning.losses.factory.build_training_loss(config, grid_spacing=_GRID_SPACING)
    loss.set_scaling(_AffineScaling())
    model = _ManufacturedMonitorModel()

    values = _monitor(model, loss)

    assert model.calls == [(2, True, False)]
    inputs, prediction, _target = _manufactured_batch()
    diagnostics = loss.compute_physics_diagnostics(prediction, x=inputs)
    assert values == pytest.approx(
        {
            "physics/id/momentum_residual_mse": float(diagnostics.momentum_mse),
            "physics/id/flux_balance_mse": float(diagnostics.continuity_mse),
            "physics/id/pressure_boundary_mse": float(diagnostics.boundary_mse),
        }
    )
    assert values["physics/id/flux_balance_mse"] > 0.0


class _FailingMonitorLoss(torch.nn.Module):
    """Refuse the coordinates below the monitor boundary."""

    def compute_physics_diagnostics(self, _pred: torch.Tensor, *, x: torch.Tensor, reference: torch.Tensor | None) -> None:
        """Raise the numerical error of a non-uniform grid."""
        del x, reference
        msg = "x-coordinate spacing is not uniform within tolerance"
        raise ValueError(msg)


def test_physics_monitor_wraps_numerics_as_scientific_evaluation_with_cause() -> None:
    """Keep numerical monitor failures scientific and restore model state."""
    model = _ManufacturedMonitorModel().train()
    with pytest.raises(learning.training.loop.PhysicsMonitorEvaluationError) as captured:
        _monitor(model, _FailingMonitorLoss())
    assert isinstance(captured.value.__cause__, ValueError)
    assert "x-coordinate spacing" in str(captured.value.__cause__)
    assert model.training
