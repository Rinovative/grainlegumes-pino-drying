"""Protect named field selection, normalized/physical tensor routing, and metric units.

Responsibilities:
  - Check named channels, physical inverse transforms, units, and mixed-unit rejection
  - Check that a prediction that overflows on decoding counts as a non-finite validation case
  - Check that the physical evaluation view decodes with each case's inlet-pressure reference
  - Check that validation's normalized field errors equal the artifact values and leave the objective unchanged

Design principles:
  - Metric-space routing transforms physical tensors exactly once

This module does NOT:
  - Verify macro reduction algebra or training normalization quality
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from support import configs
from support.scaling import steady_inputs, steady_scaling

from src import domain, learning

_TASK = domain.tasks.registry.get_task("steady_flow")
_OBJECTIVE = next(metric.id for metric in _TASK.default_metrics if metric.kind == "group_macro_rmse")
_NORMALIZED = tuple(metric.id for metric in _TASK.default_metrics if metric.kind == "rmse" and metric.space == "normalized")
_PHYSICAL = {
    metric.id: metric.fields[0]
    for metric in _TASK.default_metrics
    if metric.kind == "rmse" and metric.space == "physical" and len(metric.fields) == 1
}
# The checkpoint objective of the fixed two-case input below, recorded before the normalized field errors moved to physical statistics.
_OBJECTIVE_ON_FIXED_INPUT = 9.39927782715339


class _FixedOutputModel(torch.nn.Module):
    """Return one fixed normalized output whatever the inputs."""

    def __init__(self, output: torch.Tensor) -> None:
        super().__init__()
        self.output = output

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the fixed output."""
        del inputs
        return self.output


def _metrics(*metric_ids: str, scales: torch.Tensor | None = None) -> dict[str, learning.metrics.metrics.DatasetMetric]:
    """Build a selected subset of resolved default metrics with the physical Train scales ``scales`` (default two)."""
    config = configs.resolve(configs.direct_config())
    config["evaluation"]["metrics"] = [metric for metric in config["evaluation"]["metrics"] if metric["id"] in metric_ids]
    output_scales = torch.full((_TASK.out_channels,), 2.0) if scales is None else scales
    return learning.metrics.metrics.build_evaluation_metrics(config, device=torch.device("cpu"), output_scales=output_scales)


def _validate(output: torch.Tensor, targets: torch.Tensor, metrics: Any, *, scaling: Any, inputs: torch.Tensor | None = None) -> dict[str, float]:
    """Validate a model that returns ``output`` for one batch of a lentil and a pea case."""
    height, width = targets.shape[-2:]
    batch = {
        "x": steady_inputs(2, (height, width)) if inputs is None else inputs,
        "y": targets,
        "meta": {"simulation_case_id": ["case-a", "case-b"], "material_family": ["lentil", "pea"]},
    }
    loader: Any = [batch]
    return learning.training.loop.eval_one_epoch(_FixedOutputModel(output), loader, metrics, torch.device("cpu"), scaling)


def _two_pressures(shape: tuple[int, int]) -> torch.Tensor:
    """Return the inputs of a case with inlet pressure 3 and one with 0.5."""
    return torch.cat([steady_inputs(1, shape, inlet_pressure=pressure) for pressure in (3.0, 0.5)])


def test_normalized_and_physical_errors_are_space_correct_once() -> None:
    """
    Evaluate unit normalized error through a Train scaling with physical scale two and references of ten.

    Normalized metrics must remain one, each physical field RMSE must become two exactly once and the relative L2 0.2,
    protecting against missing or duplicate inverse transforms.
    """
    ones = torch.ones((2, _TASK.out_channels, 3, 4))
    metrics = _metrics(_OBJECTIVE, *_NORMALIZED, *_PHYSICAL, "physical_relative_l2")
    values = _validate(ones, 10.0 * ones, metrics, scaling=steady_scaling((3, 4), state_mean=10.0, state_std=2.0))

    expected = {_OBJECTIVE: 1.0, **dict.fromkeys(_NORMALIZED, 1.0), **dict.fromkeys(_PHYSICAL, 2.0), "physical_relative_l2": 0.2}
    assert {metric_id: values[metric_id] for metric_id in expected} == pytest.approx(expected)


def test_physical_views_equal_the_physical_targets_through_the_inlet_pressure_reference() -> None:
    """A model that returns the encoded targets of cases with P = 3 and P = 0.5 has zero physical error in Pa and m/s."""
    scaling = steady_scaling((3, 4), state_mean=10.0, state_std=2.0)
    inputs = _two_pressures((3, 4))
    targets = torch.linspace(1.0, 50.0, 2 * _TASK.out_channels * 12).reshape(2, _TASK.out_channels, 3, 4)
    encoded = scaling.encode_state(targets, reference=scaling.state_reference(inputs))
    values = _validate(encoded, targets, _metrics(*_PHYSICAL), scaling=scaling, inputs=inputs)

    assert [values[metric_id] for metric_id in _PHYSICAL] == pytest.approx([0.0] * len(_PHYSICAL), abs=1e-4)


def test_validation_normalized_field_errors_are_the_artifact_values_and_the_objective_is_unchanged() -> None:
    """
    Two cases with inlet pressures 3 and 0.5 and per-field physical Train scales 2, 3 and 4.

    Validation's ``normalized_rmse_<f>`` and ``normalized_mae_<f>`` equal what the artifacts compute with
    ``field_metric_values`` from the physical case statistics (physical error over the physical Train scale),
    not the error of the encoded states; the checkpoint objective keeps its exact value.
    """
    shape, spacing = (6, 6), (0.2, 0.2)
    scales = torch.arange(2.0, 2.0 + _TASK.out_channels)
    normalized_ids = [f"normalized_{kind}_{field}" for kind in ("rmse", "mae") for field in _TASK.output_names]
    scaling = steady_scaling(shape, state_mean=10.0, state_std=2.0)
    inputs = _two_pressures(shape)
    targets = torch.linspace(1.0, 50.0, 2 * _TASK.out_channels * 36).reshape(2, _TASK.out_channels, *shape)
    prediction = torch.linspace(-1.0, 1.5, 2 * _TASK.out_channels * 36).reshape(2, _TASK.out_channels, *shape)
    values = _validate(prediction, targets, _metrics(_OBJECTIVE, *normalized_ids, scales=scales), scaling=scaling, inputs=inputs)

    reduction = learning.metrics.metrics
    physical = scaling.decode_state(prediction, reference=scaling.state_reference(inputs))
    rows = reduction.field_statistics(physical, targets, grid_spacing=spacing)
    cases = [
        reduction.CaseStatistics(case, material, _TASK.output_names, rows[row])
        for row, (case, material) in enumerate((("case-a", "lentil"), ("case-b", "pea")))
    ]
    expected, _unavailable = reduction.field_metric_values(
        cases,
        train_scales={field: float(scale) for field, scale in zip(_TASK.output_names, scales, strict=True)},
        reference_floors={field: _TASK.reference_floor(field) for field in _TASK.output_names},
        output_groups=_TASK.output_groups,
    )
    assert {metric_id: values[metric_id] for metric_id in normalized_ids} == pytest.approx(
        {metric_id: expected[metric_id] for metric_id in normalized_ids}, rel=1e-12
    )
    assert values[_OBJECTIVE] == _OBJECTIVE_ON_FIXED_INPUT


def test_a_finite_normalized_prediction_that_overflows_on_decoding_is_a_non_finite_case() -> None:
    """A state scale of 1e10 decodes the finite 1e30 to inf: validation counts the case and reports no value instead of raising."""
    prediction = torch.ones((2, _TASK.out_channels, 3, 4))
    prediction[1] = 1.0e30
    scaling = steady_scaling((3, 4), state_mean=10.0, state_std=1.0e10)
    values = _validate(prediction, torch.full_like(prediction, 10.0), _metrics(_OBJECTIVE, *_PHYSICAL), scaling=scaling)

    assert values == {learning.training.loop.NONFINITE_CASES_KEY: 1.0}
    assert not learning.training.loop.validation_eligible(values, _OBJECTIVE)


def test_physical_units_and_named_channel_selection() -> None:
    """Give every task output a distinct constant physical error: each field metric selects the matching channel and unit."""
    metrics = _metrics(*_PHYSICAL)
    errors = {field: float(2 + 3 * index) for index, field in enumerate(_TASK.output_names)}
    prediction = torch.tensor(list(errors.values()))[None, :, None, None].expand(1, -1, 2, 2)
    cases = learning.metrics.metrics.CaseMembership(("case-a",), ("lentil",))
    for metric_id, field in _PHYSICAL.items():
        metric = metrics[metric_id]
        metric.update(prediction, torch.zeros_like(prediction), batch_index=0, cases=cases)
        assert metric.unit == _TASK.field(field).unit
        assert metric.compute() == pytest.approx(errors[field])


def test_incompatible_physical_aggregate_is_rejected() -> None:
    """A physical RMSE over pressure and both velocity fields is refused, so one scalar never implies a coherent physical unit."""
    with pytest.raises(ValueError, match="exactly one field; selected units"):
        learning.metrics.metrics.resolve_metric_groups(_TASK, kind="rmse", fields=_TASK.output_names, metric_id="physical_rmse_all")
