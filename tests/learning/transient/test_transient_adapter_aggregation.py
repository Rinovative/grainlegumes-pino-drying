"""Protect adapter-owned evaluation aggregation contracts.

Responsibilities:
  - Check rollout scoring with the one-step guardrail view
  - Check that physical moisture telemetry accumulates in float64 and stays finite for finite float32 predictions
  - Check that grain-moisture validation errors are reduced per case, then over cases and materials
  - Check that a validation over several model steps reports the mean over steps of each step's value
  - Check that one non-finite case leaves a validation without metric values, and the per-channel bound diagnostics

Design principles:
  - Fixed evaluation views isolate the aggregation from rollout numerics

This module does NOT:
  - Resolve stage plans or allocate parent experiment records
  - Test the training update path; the unit-update tests own it
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch import nn

from src.learning.training import learning_training_adapter as adapter_contract
from src.learning.training import learning_training_loop as loop
from src.learning.transient import learning_transient_adapter as transient_adapter


class _Metric:
    """Return the mean absolute error of everything it saw and keep the masks."""

    id = "metric"
    requires_cases = True

    def reset(self) -> None:
        self.values: list[float] = []
        self.masks: list[torch.Tensor | None] = []

    def update(self, pred: torch.Tensor, target: torch.Tensor, *, batch_index: int, cases: Any, mask: torch.Tensor | None = None) -> None:
        del batch_index, cases
        self.values.extend((pred - target).flatten().tolist())
        self.masks.append(mask)

    def compute(self) -> float:
        return float(sum(abs(value) for value in self.values) / len(self.values))

    def components(self) -> dict[str, float]:
        return {}


class _ViewsAdapter:
    """Return the evaluation views each test batch carries."""

    def prepare_batch(self, raw: Any, *, device: torch.device, training: bool) -> Any:
        del device, training
        return raw

    def evaluation_step(self, model: nn.Module, batch: Any) -> adapter_contract.AdapterEvaluationViews:
        del model
        return batch["views"]


def _batch(case_ids: str, prediction: torch.Tensor, target: torch.Tensor | None = None, **views: Any) -> dict[str, Any]:
    """Return one lentil batch with one case per letter, whose views hold a ``[B, L, 4, Y, X]`` prediction against zeros or ``target``."""
    rows, length = prediction.shape[:2]
    fields: dict[str, Any] = {
        "physical_prediction": prediction,
        "physical_target": torch.zeros_like(prediction) if target is None else target,
        "one_step_physical_prediction": prediction,
        "sample_count": rows,
        "processed_target_transitions": rows * length,
        "case_complete": torch.ones(rows, dtype=torch.bool),
        "bound_violations": {},
        **views,
    }
    metadata = {"simulation_case_id": list(case_ids), "material_family": ["lentil"] * rows}
    return {"metadata": metadata, "views": adapter_contract.AdapterEvaluationViews(**fields)}


def _errors(*errors: float, length: int = 2) -> torch.Tensor:
    """Return predictions whose rows miss a zero target by one constant error everywhere."""
    return torch.tensor(errors).view(-1, 1, 1, 1, 1).expand(-1, length, 4, 1, 1)


def _validate(*batches: dict[str, Any], metric: _Metric | None = None, **options: Any) -> dict[str, float]:
    """Validate the batches with one metric through the adapter path of the loop."""
    metrics = {"metric": _Metric() if metric is None else metric}
    adapter: Any = _ViewsAdapter()
    return loop._eval_adapter_one_epoch(nn.Identity(), batches, metrics, torch.device("cpu"), adapter, **options)


def test_adapter_moisture_telemetry_stays_finite_for_finite_float32_predictions() -> None:
    """Squares of finite float32 moisture predictions near 1e20 overflow float32 but not the float64 telemetry."""
    prediction = torch.zeros(1, 2, 4, 1, 2)
    prediction[:, :, 2] = torch.tensor([[[[1.0e20, 2.0e20]], [[3.0e20, 4.0e20]]]])
    prediction[:, :, 3] = 2.0e20

    values = _validate(_batch("a", prediction, f_surf=torch.full((1, 2), 0.5)))

    # Half surface and half interior water give the errors 1.5e20, 2e20, 2.5e20 and 3e20.
    assert values["physical/w_gr_mae"] == pytest.approx(2.25e20, rel=1e-6)
    assert values["physical/w_gr_rmse"] == pytest.approx(1.0e20 * math.sqrt((1.5**2 + 2.0**2 + 2.5**2 + 3.0**2) / 4), rel=1e-6)


def test_grain_moisture_validation_averages_each_case_before_the_cases_like_the_artifacts() -> None:
    """Errors 1 over one state and 3 over three states give MAE 2 and RMSE sqrt(5), not the pooled 2.5 and sqrt(7)."""
    batches = [
        _batch(case_id, _errors(error, length=length), f_surf=torch.full((1, length), 0.5))
        for case_id, length, error in (("s", 1, 1.0), ("l", 3, 3.0))
    ]

    values = _validate(*batches)

    assert values["physical/w_gr_mae"] == pytest.approx(2.0)
    assert values["physical/w_gr_rmse"] == pytest.approx(math.sqrt(5.0))


@pytest.mark.parametrize("one_step_finite", [True, False])
def test_adapter_evaluation_scores_the_rollout_and_guards_with_the_one_step_view(one_step_finite: bool) -> None:
    """The metric scores the autonomous rollout; a non-finite one-step view only loses its guardrail value, never the eligibility."""
    one_step = _errors(1.0, 1.0 if one_step_finite else math.inf)
    metric, mask = _Metric(), torch.ones(2, 2, 1, 1, 1, dtype=torch.bool)
    values = _validate(_batch("ab", _errors(1.0, 9.0), one_step_physical_prediction=one_step, valid_mask=mask), metric=metric)

    assert values["metric"] == 5.0
    assert values.get("guardrail/one_step/metric") == (1.0 if one_step_finite else None)
    assert values["nonfinite_cases"] == 0.0
    assert metric.masks[0] is not None
    assert loop.validation_eligible(values, "metric")


def test_validation_with_several_model_steps_is_the_mean_over_steps_of_each_steps_value() -> None:
    """Row a at 0.25 h misses by 1 and rows b, c at 1 h by 3 and 5: the steps score 1 and 4, so 2.5, not the pooled 3."""
    values = _validate(_batch("ab", _errors(1.0, 3.0), time_steps_h=(0.25, 1.0)), _batch("c", _errors(5.0), time_steps_h=(1.0,)))

    assert values["metric"] == pytest.approx(2.5)
    assert values["guardrail/one_step/metric"] == pytest.approx(2.5)
    with pytest.raises(ValueError, match="model steps for every batch or for none"):
        _validate(_batch("a", _errors(1.0), time_steps_h=(0.25,)), _batch("b", _errors(3.0)))


def test_one_non_finite_case_leaves_the_validation_without_metric_values_but_counts_every_case() -> None:
    """A validation with one non-finite case is not eligible; per-case bound evidence is still collected, and the aggregates derive from it."""
    bound_cases: dict[str, dict[str, float]] = {}
    values = _validate(
        _batch("ab", _errors(1.0, 1.0), bound_violations={"w_surf": (4.0, None), "T": (None, None)}),
        _batch("cd", _errors(1.0, 1.0), case_complete=torch.tensor([True, False]), bound_violations={"w_surf": (None, 2.5), "T": (None, None)}),
        bound_cases=bound_cases,
    )

    assert bound_cases == {"w_surf": {"a": 4.0, "d": 2.5}}
    assert values == {
        "nonfinite_cases": 1.0,
        "bounds/w_surf/violating_cases": 2.0,
        "bounds/w_surf/first_violation_hours": 2.5,
        "bounds/T/violating_cases": 0.0,
    }
    assert not loop.validation_eligible(values, "metric")
    assert not loop.validation_eligible({"nonfinite_cases": 0.0, "metric": math.nan}, "metric")


def test_bound_violations_return_each_cases_first_time_without_clamping() -> None:
    """Negative moisture in two cases at different times; the corners stay excluded and a third case has no violation."""
    prediction = torch.zeros(3, 3, 4, 5, 5)
    prediction[:, :, 0] = 300.0
    prediction[0, 1:, 2, 2, 2] = -1.0e-6
    prediction[1, 2, 2, 2, 3] = -2.0
    prediction[1, 0, 2, 0, 0] = -5.0  # corner block, excluded
    times = torch.tensor([[1.0, 2.0, 3.0]] * 3)

    violations = transient_adapter._bound_violations(prediction, times)

    assert violations["w_surf"] == (2.0, 3.0, None)
    assert violations["T"] == (None, None, None)
    assert prediction[0, 1, 2, 2, 2].item() == pytest.approx(-1.0e-6)
