"""Protect the one Train scaling format that both tasks fit, persist and apply.

Responsibilities:
  - Check the shared scaling class and persisted format and the refusal of another schema or constant-channel tolerance
  - Check the steady nondimensionalization by the mean inlet pressure, alone and with the bed's permeability: fit, encoding,
    round trip, equivariance and refusals
  - Check both forms of the inlet pressure: the field the network sees, its scaling and the decoded Dataset field
  - Check that a channel constant over Train up to float32 rounding keeps its unit
  - Check the transient boundary encoding statistics

Design principles:
  - Fixtures are tiny test-owned grids with known statistics

This module does NOT:
  - Test the transient stored-case fit, which the transient foundation tests own, or the scaling cache
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
from support import configs
from support.scaling import spatial_view, steady_inputs, steady_scaling, tensorizer_spec, transient_scaling

from src import datasets, domain, learning

_REFERENCES = ("pressure", "permeability")
_SHAPE = (3, 4)
_TASK = domain.tasks.registry.get_task("steady_flow")
_P_IN_BC = _TASK.input_names.index("p_in_bc")
# Bed length L_y in m of the hand calculation, neither 1 nor the unit width L_x.
_BED_LENGTH = 0.75


def _steady_items() -> list[dict[str, torch.Tensor]]:
    """Return two steady Train cases on a coordinate grid with distinct inlet pressures, static fields and outputs."""
    base = torch.linspace(0.0, 1.0, _SHAPE[0] * _SHAPE[1]).reshape(*_SHAPE)
    items = []
    for case, inlet_pressure in enumerate((50.0, 400.0)):
        inputs = steady_inputs(1, _SHAPE, inlet_pressure=inlet_pressure)[0]
        inputs[_TASK.input_names.index("y")] *= _BED_LENGTH
        # Permeabilities of a bed, so its velocity quotients stay far above the absolute tolerances of the comparisons.
        for name, values in (("Kxx", base + case - 9.0), ("Kyy", 2.0 * base + case - 9.0), ("eps_bed", 3.0 * base + case)):
            inputs[_TASK.input_names.index(name)] = values
        inputs[_TASK.input_names.index("Kxy")] = 0.6 * base - 0.2 * case  # a cross ratio of a positive definite tensor
        outputs = torch.stack([inlet_pressure * (base * (index + 1) + 0.5 * case) for index in range(_TASK.out_channels)])
        items.append({"x": inputs, "y": outputs})
    return items


def _steady_scaling(
    items: list[dict[str, torch.Tensor]] | None = None, *, flow_reference: str = "pressure", inlet_pressure: str = "inlet_row"
) -> datasets.preprocessing.normalization.TrainScaling:
    """Fit the steady scaling on the given (by default the two) test cases."""
    normalization = datasets.preprocessing.normalization
    return normalization.fit_steady_scaling(
        _steady_items() if items is None else items,
        preprocessing=normalization.preprocessing_spec(
            "steady_flow", spatial_view=spatial_view(_SHAPE), flow_reference=flow_reference, inlet_pressure=inlet_pressure
        ),
        dataset_identity={"dataset_id": "synthetic"},
        train_membership_digest="b" * 64,
    )


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Return the two test cases as one physical input and output batch."""
    items = _steady_items()
    return torch.stack([item["x"] for item in items]), torch.stack([item["y"] for item in items])


def test_both_tasks_persist_one_scaling_class_and_format() -> None:
    """A steady fit and a transient scaling are the same class, share one state schema and round-trip unchanged."""
    normalization = datasets.preprocessing.normalization
    steady = _steady_scaling()
    transient = transient_scaling(spatial_view(_SHAPE))
    assert type(steady) is type(transient) is normalization.TrainScaling
    steady_state, transient_state = steady.state_dict(), transient.state_dict()
    assert steady_state.keys() == transient_state.keys()
    assert steady_state["schema_kind"] == transient_state["schema_kind"] == normalization.SCALING_SCHEMA_KIND
    for scaling, state in ((steady, steady_state), (transient, transient_state)):
        assert normalization.TrainScaling.from_state_dict(state).digest == scaling.digest


def _dimensionless(flow_reference: str) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return the inputs and outputs of the two cases as the network sees them before standardization, by hand.

    P is 50 and 400 Pa and L_y is ``_BED_LENGTH``. Relative to the permeability, the velocities are divided by
    P kappa_ref / (mu L_y) with ln kappa_ref the grid mean of ln sqrt(det K), and log10 kappa_ref leaves Kxx and Kyy.
    """
    inputs, outputs = (values.double() for values in _batch())
    pressure = torch.tensor([50.0, 400.0], dtype=torch.float64).view(-1, 1, 1)
    velocity = pressure
    kxx, kxy, kyy = (inputs[:, _TASK.input_names.index(name)] for name in ("Kxx", "Kxy", "Kyy"))
    if flow_reference == "permeability":
        determinant = 10.0**kxx * 10.0**kyy * (1.0 - kxy**2)
        permeability = determinant.sqrt().log().mean(dim=(-2, -1), keepdim=True).exp()
        velocity = pressure * permeability / (domain.physics.contracts.AIR_DYNAMIC_VISCOSITY * _BED_LENGTH)
        kxx -= permeability.log10()  # a view of ``inputs``, like kyy
        kyy -= permeability.log10()
    inputs[:, _P_IN_BC] /= pressure
    for index, name in enumerate(_TASK.output_names):
        outputs[:, index] /= pressure if name == "p" else velocity
    return inputs, outputs


@pytest.mark.parametrize("flow_reference", _REFERENCES)
def test_steady_fit_standardizes_the_dimensionless_states_and_keeps_the_physical_ones(flow_reference: str) -> None:
    """The state and static groups hold the case-equal moments of the quotients, the physical state group those of y."""
    scaling = _steady_scaling(flow_reference=flow_reference)
    inputs, outputs = _dimensionless(flow_reference)
    static = inputs[:, [_TASK.input_names.index(name) for name in scaling.group("static").names]]
    for group, values in (("state", outputs), ("static", static), ("physical_state", _batch()[1].double())):
        variance, mean = torch.var_mean(values, dim=(0, 2, 3), correction=0)
        torch.testing.assert_close(scaling.group(group).mean, mean.float(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(scaling.group(group).std, variance.sqrt().float(), rtol=1e-5, atol=1e-6)
    assert scaling.physical_state is scaling.group("physical_state")


@pytest.mark.parametrize("flow_reference", _REFERENCES)
def test_steady_encoding_standardizes_the_quotients_and_decodes_back(flow_reference: str) -> None:
    """p_in_bc/P takes the statistics of p/P, static inputs their own; decoding with the reference recovers the physical values."""
    scaling = _steady_scaling(flow_reference=flow_reference)
    inputs, outputs = _batch()
    dimensionless_inputs, dimensionless_outputs = (values.float() for values in _dimensionless(flow_reference))
    reference = scaling.state_reference(inputs)
    encoded, encoded_state = scaling.encode_inputs(inputs, reference=reference), scaling.encode_state(outputs, reference=reference)
    state, static = scaling.group("state"), scaling.group("static")
    for channel, name in enumerate(_TASK.input_names):
        group, index = (state, state.names.index("p")) if channel == _P_IN_BC else (static, static.names.index(name))
        expected = (dimensionless_inputs[:, channel] - group.mean[index]) / group.scale[index]
        torch.testing.assert_close(encoded[:, channel], expected, rtol=1e-5, atol=1e-5)
    expected_state = (dimensionless_outputs - state.mean.view(1, -1, 1, 1)) / state.scale.view(1, -1, 1, 1)
    torch.testing.assert_close(encoded_state, expected_state, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(scaling.decode_inputs(encoded, reference=reference), inputs, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(scaling.decode_state(encoded_state, reference=reference), outputs, rtol=1e-5, atol=1e-5)


def _same_bits(observed: torch.Tensor, expected: torch.Tensor) -> bool:
    """Return whether two float32 tensors agree in every bit, the sign of a zero included."""
    return torch.equal(observed.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("flow_reference", _REFERENCES)
def test_the_inlet_pressure_over_the_full_height_is_the_inlet_row_on_every_row_with_its_own_scaling(flow_reference: str) -> None:
    """
    Profiles of 0.8, 0.9, 1.1 and 1.2 times P on the inlet row, zero elsewhere, as the Dataset stores them.

    On the inlet row the network sees this field in the scale of p/P. Over the full height it sees the profile on every row, standardized by its
    own Train mean 1 and deviation sqrt(0.025). No other input, state or statistic changes, and both forms decode to the Dataset's field.
    """
    profile = torch.tensor([0.8, 0.9, 1.1, 1.2])
    items = _steady_items()
    for item, pressure in zip(items, (50.0, 400.0), strict=True):
        item["x"][_P_IN_BC] = 0.0
        item["x"][_P_IN_BC, 0] = pressure * profile
    inputs, outputs = torch.stack([item["x"] for item in items]), torch.stack([item["y"] for item in items])
    row, full = (_steady_scaling(items, flow_reference=flow_reference, inlet_pressure=form) for form in ("inlet_row", "full_height"))
    reference = row.state_reference(inputs)
    assert torch.equal(full.state_reference(inputs), reference)
    encoded_row, encoded_full = (scaling.encode_inputs(inputs, reference=reference) for scaling in (row, full))

    static, state = full.group("static"), row.group("state")
    assert static.names == _TASK.input_names
    assert (static.mean[_P_IN_BC].item(), static.std[_P_IN_BC].item()) == pytest.approx((1.0, math.sqrt(0.025)), rel=1e-6)
    expected = ((profile - 1.0) / math.sqrt(0.025)).expand(2, *_SHAPE)
    torch.testing.assert_close(encoded_full[:, _P_IN_BC], expected, rtol=0.0, atol=1e-5)
    on_the_row = torch.zeros(_SHAPE)
    on_the_row[0] = profile
    pressure_index = state.names.index("p")
    expected_row = (on_the_row - state.mean[pressure_index]) / state.std[pressure_index]
    torch.testing.assert_close(encoded_row[:, _P_IN_BC], expected_row.expand(2, *_SHAPE), rtol=0.0, atol=1e-5)

    others = [index for index in range(_TASK.in_channels) if index != _P_IN_BC]
    assert _same_bits(encoded_full[:, others], encoded_row[:, others])
    assert _same_bits(full.encode_state(outputs, reference=reference), row.encode_state(outputs, reference=reference))
    for scaling, encoded in ((row, encoded_row), (full, encoded_full)):
        torch.testing.assert_close(scaling.decode_inputs(encoded, reference=reference), inputs, rtol=1e-5, atol=1e-4)
    assert not full.decode_inputs(encoded_full, reference=reference)[:, _P_IN_BC, 1:].any()


@pytest.mark.parametrize(("kind", "factor"), [("fno", 0.02), ("uno", 37.0)])
def test_velocities_of_any_network_scale_with_the_permeability_and_the_pressure_stays(kind: str, factor: float) -> None:
    """Relative to the permeability, K -> cK of a case multiplies the decoded u and v of an untrained network by c and keeps p."""
    shape = (24, 28)
    scaling = steady_scaling(shape, state_mean=0.3, state_std=2.0, flow_reference="permeability")
    with torch.random.fork_rng():
        torch.manual_seed(5)
        network = learning.models.factory.build_model(configs.resolve(configs.direct_config(model_kind=kind)), device=torch.device("cpu")).eval()
    permeabilities = [_TASK.input_names.index(name) for name in ("Kxx", "Kyy")]
    inputs = steady_inputs(2, shape, inlet_pressure=300.0)
    generator = torch.Generator().manual_seed(7)
    for name, level, width in (("Kxx", -8.4, 0.5), ("Kyy", -8.6, 0.5), ("Kxy", -0.3, 0.6), ("eps_bed", 0.3, 0.1)):
        inputs[:, _TASK.input_names.index(name)] = level + width * torch.rand((2, *shape), generator=generator)
    scaled_inputs = inputs.clone()
    scaled_inputs[:, permeabilities] += math.log10(factor)

    def predict(values: torch.Tensor) -> torch.Tensor:
        reference = scaling.state_reference(values)
        with torch.no_grad():
            return scaling.decode_state(network(scaling.encode_inputs(values, reference=reference)), reference=reference)

    expected = predict(inputs) * torch.tensor([1.0 if name == "p" else factor for name in _TASK.output_names]).view(1, -1, 1, 1)
    amplitude = expected.abs().amax(dim=(-2, -1), keepdim=True)
    torch.testing.assert_close(predict(scaled_inputs) / amplitude, expected / amplitude, rtol=0.0, atol=2e-5)


@pytest.mark.parametrize("log10_kyy", [-8.5, -7.95, -7.92])
def test_a_uniform_bed_encodes_alike_at_every_level_of_its_permeability(log10_kyy: float) -> None:
    """
    Multiplying the permeability tensor of a uniform bed by 37 moves its encoded inputs by no more than the rounding of the two stored logs.

    Over Train, the bed at both levels with its Darcy flow, only the coordinates and p/P vary. Rounding alone moves the centered logs, for a
    nearly isotropic tensor (-7.95) far beyond the resolution of their own small values, and v/U_ref by three float32 steps (-7.92), because
    U_ref takes the power of ten of the stored logs.
    """

    def case(factor: float) -> dict[str, torch.Tensor]:
        pressure, kxx, kyy = 50.0 * factor, factor * 10.0**-7.9, factor * 10.0**log10_kyy
        inputs = steady_inputs(1, _SHAPE, inlet_pressure=pressure)[0]
        for name, value in (("Kxx", math.log10(kxx)), ("Kyy", math.log10(kyy)), ("Kxy", 0.2), ("eps_bed", 0.4)):
            inputs[_TASK.input_names.index(name)] = value
        velocity = math.sqrt(kxx * kyy * (1.0 - 0.2**2)) * pressure / domain.physics.contracts.AIR_DYNAMIC_VISCOSITY
        fields = {"p": pressure * (1.0 - inputs[_TASK.input_names.index("y")]), "u": 0.3 * velocity, "v": velocity}
        return {"x": inputs, "y": torch.stack([torch.ones(_SHAPE) * fields[name] for name in _TASK.output_names])}

    beds = [case(1.0), case(37.0)]
    scaling = _steady_scaling(beds, flow_reference="permeability")
    groups = (scaling.group("static"), scaling.group("state"))
    constant = {name for group in groups for name, std in zip(group.names, group.std.tolist(), strict=True) if std == 0.0}
    assert constant == {"Kxx", "Kxy", "Kyy", "eps_bed", "u", "v"}
    encoded, encoded_scaled = (scaling.encode_inputs(bed["x"][None], reference=scaling.state_reference(bed["x"][None])) for bed in beds)
    torch.testing.assert_close(encoded_scaled, encoded, rtol=0.0, atol=8.5 * torch.finfo(torch.float32).eps)


@pytest.mark.parametrize(("steps", "scale"), [(0, 1.0), (1, 1.0), (64, 32 * 2.0**-25)], ids=("constant", "one-float32-step-apart", "resolved"))
def test_a_channel_constant_over_train_keeps_its_unit(steps: int, scale: float) -> None:
    """
    A porosity equal over Train up to float32 rounding has the deviation 0 and the scale 1; one that varies by more is divided by its deviation.

    A porosity of another membership far from the constant is therefore encoded by its distance, not by a multiple of the rounding.
    """
    eps_bed, items = _TASK.input_names.index("eps_bed"), _steady_items()
    for item in items:
        item["x"][eps_bed] = 0.4
    items[1]["x"][eps_bed] += steps * 2.0**-25  # the spacing of the float32 numbers at 0.4
    scaling = _steady_scaling(items)
    static = scaling.group("static")
    index = static.names.index("eps_bed")
    assert (static.std[index].item(), static.scale[index].item()) == (0.0 if scale == 1.0 else scale, scale)
    held_out = _batch()[0]
    held_out[:, eps_bed] = 0.45
    encoded = scaling.encode_inputs(held_out, reference=scaling.state_reference(held_out))[:, eps_bed]
    torch.testing.assert_close(encoded, torch.full_like(encoded, 0.05 / scale), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    ("task", "flow_reference", "inlet_pressure", "match"),
    [
        ("steady_flow", None, "inlet_row", "flow reference"),
        ("transient_drying", "pressure", None, "flow reference"),
        ("steady_flow", "pressure", None, "inlet form"),
        ("transient_drying", None, "inlet_row", "inlet form"),
    ],
)
def test_only_the_steady_preprocessing_names_a_known_flow_reference_and_inlet_form(
    task: str, flow_reference: str | None, inlet_pressure: str | None, match: str
) -> None:
    """Steady flow has no silent default reference or inlet form, and drying takes neither."""
    tensorizer = tensorizer_spec().as_dict() if task == "transient_drying" else None
    with pytest.raises(ValueError, match=match):
        datasets.preprocessing.normalization.preprocessing_spec(
            task, spatial_view=spatial_view(_SHAPE), tensorizer=tensorizer, flow_reference=flow_reference, inlet_pressure=inlet_pressure
        )


def test_steady_encoding_is_invariant_when_a_case_is_scaled_with_its_inlet_pressure() -> None:
    """Multiplying p_in_bc and y of a case by c > 0 leaves its encoded inputs and targets unchanged; c = 4 keeps it bit-exact."""
    scaling = _steady_scaling()
    inputs, outputs = _batch()
    scaled_inputs = inputs.clone()
    scaled_inputs[:, _P_IN_BC] *= 4.0
    reference, scaled_reference = scaling.state_reference(inputs), scaling.state_reference(scaled_inputs)
    assert torch.equal(scaling.encode_inputs(scaled_inputs, reference=scaled_reference), scaling.encode_inputs(inputs, reference=reference))
    assert torch.equal(scaling.encode_state(4.0 * outputs, reference=scaled_reference), scaling.encode_state(outputs, reference=reference))


def test_the_steady_encoding_needs_the_reference_and_the_transient_one_refuses_it() -> None:
    """A steady encode or decode without its reference or with a rounded one, and a transient one with any, fail instead of silently degrading."""
    steady = _steady_scaling()
    inputs, outputs = _batch()
    with pytest.raises(ValueError, match="requires the per-case reference"):
        steady.encode_state(outputs)
    with pytest.raises(ValueError, match="requires the per-case reference"):
        steady.decode_inputs(inputs)
    relative = _steady_scaling(flow_reference="permeability")
    with pytest.raises(ValueError, match=r"steady reference must use scaling device/dtype cpu/torch\.float64"):
        relative.encode_inputs(inputs, reference=relative.state_reference(inputs).float())
    transient = transient_scaling(spatial_view(_SHAPE))
    with pytest.raises(ValueError, match="takes no per-case reference"):
        transient.encode_state(torch.zeros((1, 4, *_SHAPE)), reference=torch.ones(1))
    with pytest.raises(ValueError, match="Only the steady representation"):
        transient.state_reference(inputs)


def test_a_non_positive_mean_inlet_pressure_is_refused_naming_the_case() -> None:
    """The fit names the Train case whose mean prescribed inlet pressure cannot divide the states."""
    items = _steady_items()
    items[1]["x"][_P_IN_BC] = 0.0
    with pytest.raises(ValueError, match=r"Steady case 1 has mean prescribed inlet pressure 0\.0"):
        _steady_scaling(items)


def test_a_permeability_without_a_positive_determinant_is_refused_naming_the_case() -> None:
    """A cross ratio of one or more has no reference permeability, so the fit relative to it names the case."""
    items = _steady_items()
    items[1]["x"][_TASK.input_names.index("Kxy"), 0, 0] = 1.0
    with pytest.raises(ValueError, match=r"Steady case 1 has .* velocity divisor"):
        _steady_scaling(items, flow_reference="permeability")


def test_transient_boundary_encoding_gives_step_means_the_statistics_of_their_endpoints() -> None:
    """Inlet and ambient temperatures, step mean included, take the T state mean and scale; humidity ratios the fitted omega ones."""
    normalization = datasets.preprocessing.normalization
    base = transient_scaling(spatial_view(_SHAPE))
    state = base.group("state")
    groups = {
        **base.groups,
        "state": normalization.ChannelStatistics(
            names=state.names, mean=torch.tensor([290.0 if name == "T" else 0.5 for name in state.names]), std=torch.full((len(state.names),), 2.0)
        ),
        "omega_boundary": normalization.ChannelStatistics(names=("omega_in_bc",), mean=torch.tensor([0.015]), std=torch.tensor([0.004])),
    }
    scaling = dataclasses.replace(base, groups=groups)
    names = tuple(field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.step_boundary_conditioning)
    raw = torch.tensor([[300.0, 302.0, 0.01, 0.03, 295.0, 301.0, 0.02]])
    encoded = scaling.encode_boundary(raw)
    temperature = [names.index(name) for name in ("T_in_bc_t_n", "T_in_bc_t_n_plus_1", "T_amb", "T_in_bc_step_mean")]
    humidity = [names.index(name) for name in ("omega_in_bc_t_n", "omega_in_bc_t_n_plus_1", "omega_in_bc_step_mean")]
    torch.testing.assert_close(encoded[:, temperature], (raw[:, temperature] - 290.0) / 2.0)
    torch.testing.assert_close(encoded[:, humidity], (raw[:, humidity] - 0.015) / 0.004)


@pytest.mark.parametrize("changed", [{"schema_kind": "another"}, {"constant_tolerance": 1.0e-7}], ids=("other-schema", "other-tolerance"))
def test_a_state_of_another_schema_or_rule_for_constant_channels_is_refused(changed: dict[str, object]) -> None:
    """Under another tolerance a recorded deviation means another scale, so such a state is read no more than one of another schema."""
    with pytest.raises(ValueError, match="does not match the current 'train_channel_scaling' schema"):
        datasets.preprocessing.normalization.TrainScaling.from_state_dict(_steady_scaling().state_dict() | changed)
