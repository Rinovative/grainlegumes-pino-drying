"""Protect transient Evaluation metrics, timing, lineage, and pipeline semantics.

Responsibilities:
  - Check per-case horizon norms, per-case grain-water metrics, target mass fractions, the moisture error of the wet end, the count of
    invalid states, the censored cases of each side, timing formulas, and matched lineage
  - Check the evaluated-step contract: chains, origins and horizons in hours, common-time comparison, step labels,
    step-bound identity and resume, round-trippable step commands and per-rollout timing evidence
  - Check that the Source cross-check compares the whole stored case, not only the evaluated chain

Design principles:
  - Matched evidence, unavailable states and unavailable pipeline terms remain explicit

This module does NOT:
  - Publish sequence payloads or run solver comparisons
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from src import common, datasets, domain, learning
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.artifacts import analysis_artifact_service as service
from src.analysis.artifacts import analysis_artifact_transient as artifact_generator
from src.analysis.evaluation import evaluation_artifact_loader as loader
from src.analysis.evaluation import evaluation_transient_artifact as transient_artifact
from src.analysis.evaluation import evaluation_transient_comparison as comparison
from src.analysis.evaluation import evaluation_transient_metrics as transient_metrics
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.analysis.evaluation import evaluation_transient_timing as timing
from src.learning.inference import learning_inference_transient as inference

if TYPE_CHECKING:
    from pathlib import Path

_GRID = (5, 5)
_SPACING = (0.01, 0.02)


def _constant_states(values: list[list[float]]) -> np.ndarray:
    """Return ``(states, 4, 5, 5)`` fields that are constant per state and field."""
    array = np.asarray(values, dtype=np.float64)[:, :, None, None]
    return np.broadcast_to(array, (*array.shape[:2], *_GRID)).copy()


def _accumulate(prediction: np.ndarray, reference: np.ndarray, *, scope: str = "cumulative") -> transient_metrics.TransientMetricAccumulator:
    accumulator = transient_metrics.TransientMetricAccumulator(scope=scope)
    accumulator.update(
        physical_prediction=prediction,
        physical_reference=reference,
        f_surf=np.asarray([[[0.25]]]),
        rho_bu_dry=np.full(_GRID, 10.0),
        spacing=_SPACING,
    )
    return accumulator


def test_horizon_norms_sum_case_energies_and_keep_temporarily_unavailable_states() -> None:
    """
    Sum one case's error and reference energies over its states before the relative norm.

    The temperature reference changes between the states, so the horizon norm differs from the
    mean of the per-state norms. The relative-humidity reference vanishes in the second state:
    that state's norm is unavailable, yet its error stays in the horizon energies.
    """
    task = domain.tasks.registry.get_task("transient_drying")
    floors = {field: task.reference_floor(field) for field in transient_artifact.STATE_ORDER}
    reduction = learning.metrics.metrics
    reference = _constant_states([[300.0, 0.5, 2.0, 4.0], [400.0, 0.0, 2.0, 4.0]])
    prediction = reference + _constant_states([[1.0, 0.1, 3.0, 6.0], [3.0, 0.1, 3.0, 6.0]])
    accumulator = _accumulate(prediction, reference)

    horizon = reduction.relative_norms([accumulator.case_statistics("case", "material")], norm="l2", floors=floors)
    per_state = transient_metrics.state_field_statistics(prediction, reference, spacing=_SPACING)
    temperature, humidity = (transient_artifact.STATE_ORDER.index(field) for field in ("T", "phi"))
    state_norms = [reduction.case_relative_norm(per_state[index, temperature], norm="l2", floor=floors["T"]) for index in range(2)]
    assert horizon.by_field["T"] == pytest.approx(math.sqrt(10.0 / 250_000.0))
    assert horizon.by_field["T"] != pytest.approx(np.mean(cast("list[float]", state_norms)))
    assert reduction.case_relative_norm(per_state[1, humidity], norm="l2", floor=floors["phi"]) is None
    assert horizon.by_field["phi"] == pytest.approx(math.sqrt(2.0 * 0.01 / 0.25))
    assert horizon.unavailable["phi"] == 0


def test_grid_spacing_is_the_row_step_then_the_column_step_of_the_coordinate_fields() -> None:
    """The y coordinate runs down the rows in steps of 0.01 m, the x coordinate along the columns in steps of 0.02 m."""
    static = np.zeros((len(transient_artifact.STATIC_ORDER), 3, 4))
    static[transient_artifact.STATIC_ORDER.index("y")] = (0.01 * np.arange(3))[:, None]
    static[transient_artifact.STATIC_ORDER.index("x")] = (0.02 * np.arange(4))[None, :]
    assert transient_metrics.grid_spacing(static) == pytest.approx((0.01, 0.02))


def test_granular_water_and_bulk_moisture_of_one_case_merge_exactly_across_partitions() -> None:
    """One case's grain-water and bulk-moisture errors; its persisted per-state partitions merge to the same statistics."""
    reference = _constant_states([[300.0, 0.5, 2.0, 4.0], [400.0, 0.5, 2.0, 4.0]])
    prediction = reference + _constant_states([[1.0, 0.1, 3.0, 6.0], [3.0, 0.1, 3.0, 6.0]])
    accumulator = _accumulate(prediction, reference)
    summary = transient_metrics.summarize_moisture([("m", accumulator.case_moisture())])
    assert summary.scope == "cumulative"
    assert summary.physical_w_gr_rmse == pytest.approx(5.25)
    assert summary.bulk_dry_basis_rmse == pytest.approx(0.525)
    assert summary.bulk_wet_basis_rmse == pytest.approx((8.75 / 18.75) - (3.5 / 13.5))
    assert _bulk_counts(summary) == (2, 0, 0)

    parts = [_accumulate(prediction[index : index + 1], reference[index : index + 1]).state_dict() for index in range(2)]
    merged = transient_metrics.TransientMetricAccumulator.merged(parts)
    np.testing.assert_allclose(merged.case_statistics("case", "m").sums, accumulator.case_statistics("case", "m").sums, rtol=1e-14)
    assert merged.case_moisture() == accumulator.case_moisture()
    assert transient_metrics.trapezoidal_cell_weights((2, 2)).tolist() == [[0.25, 0.25], [0.25, 0.25]]


def _bulk_counts(summary: transient_metrics.TransientMetricSummary) -> tuple[int, int, int]:
    """Return the valid, unavailable and negative-water state counts of one moisture summary."""
    return summary.bulk_moisture_valid_count, summary.bulk_moisture_unavailable_count, summary.bulk_moisture_negative_water_count


def test_negative_predicted_water_enters_the_bulk_moisture_with_its_sign_and_is_counted() -> None:
    """
    A finite state has the bulk moisture of its signed water sum while its dry plus water mass is positive.

    One corner cell (weight 1/4 of 16) of -40 kg/m³ over 10 kg/m³ dry density has no positive mass of its own, yet the state
    has; a wholly negative bulk value survives persistence, also on the reference side, where C against B holds a prediction.
    """
    reference = _constant_states([[300.0, 0.5, 2.0, 4.0]])
    one_cell = reference.copy()
    one_cell[0, 2:, 0, 0] = -40.0
    summary = transient_metrics.summarize_moisture([("m", _accumulate(one_cell, reference).case_moisture())])
    water = 3.5 * 15.75 - 40.0 * 0.25
    assert summary.predicted_bulk_dry_basis_mean == pytest.approx(water / 160.0)
    assert summary.predicted_bulk_wet_basis_mean == pytest.approx(water / (160.0 + water))
    assert _bulk_counts(summary) == (1, 0, 1)

    below = _constant_states([[300.0, 0.5, -4.0, -4.0]])
    for prediction, other in ((below, reference), (reference, below)):
        accumulator = _accumulate(prediction, other)
        merged = transient_metrics.TransientMetricAccumulator.merged([accumulator.state_dict()])
        assert merged.case_moisture() == accumulator.case_moisture()
    assert merged.case_moisture().reference_bulk_dry == pytest.approx(-0.4)
    assert merged.case_moisture().bulk_negative_water_count == 0  # the counter names predicted states


def test_bulk_moisture_is_unavailable_only_without_positive_mass_and_a_non_finite_state_stays_refused() -> None:
    """Water of -12 kg/m³ over 10 kg/m³ leaves no positive mass; a finite 1e30 kg/m³ still has a value; NaN never enters."""
    reference = _constant_states([[300.0, 0.5, 2.0, 4.0]])
    without_mass = transient_metrics.summarize_moisture(
        [("m", _accumulate(_constant_states([[300.0, 0.5, -12.0, -12.0]]), reference).case_moisture())]
    )
    assert without_mass.bulk_dry_basis_rmse is None
    assert _bulk_counts(without_mass) == (0, 1, 1)
    diverging = _accumulate(_constant_states([[300.0, 0.5, 1.0e30, 1.0e30]]), reference).case_moisture()
    assert (diverging.predicted_bulk_dry, diverging.predicted_bulk_wet) == (pytest.approx(1.0e29), 1.0)
    with pytest.raises(ValueError, match="finite"):
        _accumulate(_constant_states([[300.0, 0.5, math.nan, 4.0]]), reference)


def _target_evidence(water: list[float], *, one_cell: dict[int, float] | None = None) -> dict[str, Any]:
    """Return the predicted target evidence of hourly 5x5 states of constant ``water``, ``one_cell`` replacing the corner of a state."""
    states = _constant_states([[300.0, 0.5, value, value] for value in water])
    for index, value in (one_cell or {}).items():
        states[index, 2:, 0, 0] = value
    static = np.zeros((len(transient_artifact.STATIC_ORDER), *_GRID), dtype=np.float64)
    static[transient_artifact.STATIC_ORDER.index("rho_bu_dry")] = 10.0
    scalars = np.zeros(len(transient_artifact.SCALAR_ORDER), dtype=np.float64)
    scalars[transient_artifact.SCALAR_ORDER.index("f_surf")] = 0.25
    return rollout.predicted_target_evidence(
        states,
        np.arange(len(water), dtype=np.float64),
        static=static,
        scalars=scalars,
        target_wet_basis=0.25,
        target_fraction_limit=0.5,
    )


@pytest.mark.parametrize(
    ("water", "one_cell", "time_h", "marked"),
    [
        pytest.param([10.0, 10.0, 0.0], {}, 1.5, False, id="valid"),
        pytest.param([10.0, 10.0, 0.0], {1: -40.0}, 1.0 + (0.484375 / 0.984375), True, id="negative-cell-before-the-crossing"),
        pytest.param([10.0, -40.0, 10.0], {}, 0.5, True, id="crossing-into-a-state-without-positive-mass"),
        pytest.param([10.0, 0.0, 0.0], {2: -1.0}, 0.5, False, id="negative-only-after-the-crossing"),
        pytest.param([10.0, 10.0, 10.0], {2: -1.0}, None, True, id="never-reached"),
        pytest.param([10.0, -1.0, math.nan], {}, 0.5, True, id="lost-after-the-crossing"),
    ],
)
def test_a_cell_of_negative_water_lies_below_the_target_and_marks_the_evidence_that_rests_on_it(
    water: list[float], one_cell: dict[int, float], time_h: float | None, marked: bool
) -> None:
    """The corner cell holds 1/64 of the dry mass; a mark needs negative water up to the crossing, or in any state without one."""
    evidence = _target_evidence(water, one_cell=one_cell)
    assert evidence["predicted_available"] is True
    assert evidence["predicted_time_to_target"] == (None if time_h is None else pytest.approx(time_h))
    assert evidence["predicted_negative_water"] is marked


def test_a_prediction_lost_before_any_crossing_has_no_target_evidence() -> None:
    """Non-finite before it reaches the target, it stays unavailable with its one reason, whatever follows, and carries no negative-water mark."""
    evidence = _target_evidence([10.0, math.nan, 0.0], one_cell={0: -1.0})
    assert evidence["predicted_available"] is False
    assert evidence["predicted_unavailable_reason"] == "prediction_contains_nonfinite_model_output"
    assert evidence["predicted_negative_water"] is False


@pytest.mark.parametrize(
    ("water", "invalid"),
    [
        pytest.param([-1.0, 10.0, 10.0], 0, id="the-given-start-is-no-prediction"),
        pytest.param([10.0, -1.0, 10.0, math.nan, math.nan], 3, id="in-the-middle-and-ends-early"),
    ],
)
def test_the_course_counts_the_states_outside_the_bounds_the_non_finite_one_and_the_missing_ones_after_it(water: list[float], invalid: int) -> None:
    """Every state after the start is expected; negative water leaves the bounds, and a rollout that ends early lacks the states after its last."""
    course = _target_evidence(water)["predicted_course"]
    assert (course["invalid_state_count"], course["expected_state_count"]) == (invalid, len(water) - 1)


def _wet_end_bed(moisture_wb: dict[tuple[int, int], float]) -> np.ndarray:
    """Return one 3x3 state of 10 % moisture (wet basis) with other values in some cells, over the dry density of ``_wet_end_static``."""
    moisture = np.full((3, 3), 0.10)
    for cell, value in moisture_wb.items():
        moisture[cell] = value
    water = _wet_end_static()[transient_artifact.STATIC_ORDER.index("rho_bu_dry")] * moisture / (1.0 - moisture)
    return np.stack((np.full((3, 3), 300.0), np.full((3, 3), 0.5), water, water))


def _wet_end_static() -> np.ndarray:
    """Return static fields of a 3x3 bed of 100 kg/m³ dry density with 10 kg/m³ in its centre."""
    static = np.zeros((len(transient_artifact.STATIC_ORDER), 3, 3))
    static[transient_artifact.STATIC_ORDER.index("rho_bu_dry")] = 100.0
    static[transient_artifact.STATIC_ORDER.index("rho_bu_dry"), 1, 1] = 10.0
    return static


@pytest.mark.parametrize(
    ("predicted", "error"),
    [
        pytest.param({(1, 1): 0.40, (0, 0): 0.17}, -3.0, id="the-corner-too-dry"),
        pytest.param({(1, 1): 0.05, (0, 1): 0.30}, 10.0, id="another-cell-is-the-wet-end"),
        pytest.param({(1, 1): 0.90, (0, 0): 0.20}, 0.0, id="a-light-cell-above-the-quantile"),
        pytest.param({(1, 1): math.nan}, None, id="not-finite"),
    ],
)
def test_the_moisture_error_of_the_wettest_grain_is_that_of_the_95_percent_quantile_over_dry_mass(
    predicted: dict[tuple[int, int], float], error: float | None
) -> None:
    """
    In sixteenths of the area a corner weighs 1, an edge cell 2 and the centre 4, so of 1240 of dry mass they hold 100, 200 and 40.

    The reference is wettest in the centre (40 %), then in one corner (20 %). Above the corner lie 40 of dry mass, less than the 62 of 5 %,
    above the next cell 140: the quantile is 20 %, although the centre alone is a quarter of the area. The dry-mass share above a target
    agrees: it is within 5 % at 20 % moisture and not just below.
    """
    static, scalars = _wet_end_static(), np.zeros(len(transient_artifact.SCALAR_ORDER))
    scalars[transient_artifact.SCALAR_ORDER.index("f_surf")] = 0.25
    reference = _wet_end_bed({(1, 1): 0.40, (0, 0): 0.20})
    result = rollout.wet_tail_error_points(reference, _wet_end_bed(predicted), static=static, scalars=scalars, limit=0.05)
    assert result == (None if error is None else pytest.approx(error))
    above = [
        rollout.wet_fraction_series(reference[None], static=static, scalars=scalars, target_wet_basis=target)[0] for target in (0.200001, 0.199999)
    ]
    assert above == pytest.approx([40.0 / 1240.0, 140.0 / 1240.0])


def test_each_side_counts_its_censored_cases_whatever_the_other_side_shows() -> None:
    """A reference wet to its last hour counts as censored beside a non-finite prediction too, a pair for agreement needs both sides."""
    targets = transient_metrics.derive_target_censoring_diagnostics(
        predicted_reached=np.asarray([None, True, False], dtype=object), reference_reached=np.asarray([False, False, True], dtype=object)
    )
    assert (targets.available_count, targets.agreement_count) == (2, 0)
    assert (targets.reference_right_censored_count, targets.reference_reached_count) == (2, 1)
    assert (targets.predicted_right_censored_count, targets.predicted_reached_count, targets.predicted_nonfinite_count) == (1, 1, 1)


def test_plausibility_and_stability_do_not_require_monotonic_moisture() -> None:
    """Moisture that rises again is no violation; a non-finite state makes its increments non-finite, never abnormal growth."""
    states = np.asarray([[[[300.0]], [[0.5]], [[2.0]], [[4.0]]], [[[305.0]], [[1.2]], [[3.0]], [[3.0]]]], dtype=np.float64)
    plausibility = transient_metrics.derive_plausibility_diagnostics(states, temperature_range=(290.0, 310.0))
    assert plausibility.relative_humidity_bound_violations == 1
    stability = transient_metrics.derive_stability_diagnostics(np.concatenate((states, states[:1]), axis=0))
    assert stability.increment_count > 0
    nonfinite_states = np.concatenate((states, states[:1]), axis=0)
    nonfinite_states[1, 0, 0, 0] = np.nan
    nonfinite_stability = transient_metrics.derive_stability_diagnostics(nonfinite_states)
    assert nonfinite_stability.nonfinite_increment_count == len(nonfinite_states) - 1
    assert nonfinite_stability.abnormal_growth_count == 0


def _case(case_id: str, *, omit: str | None = None) -> timing.TransientTimingCase:
    components = {
        "comsol_transient_drying_seconds": (100.0,),
        "drying_no_rollout_model_seconds": (10.0,),
        "drying_no_prepared_rollout_wall_seconds": (12.0,),
        "comsol_scientific_solver_seconds": (200.0,),
        "airflow_no_model_seconds": (5.0,),
        "comsol_stationary_airflow_seconds": (20.0,),
        "comsol_process_seconds": (300.0,),
        "surrogate_pipeline_end_to_end_seconds": (30.0,),
        "generation_compute_end_to_end_seconds": (600.0,),
    }
    if omit is not None:
        components.pop(omit)
    return timing.TransientTimingCase(
        case_id,
        components,
        "cpu",
        "float32",
        "a" * 64,
        1,
        "solver-node",
        8,
        cold_timings={"drying_no_rollout_model_seconds": 1_000.0},
        unavailable_reasons=({"comsol_process_seconds": "persisted process timing unavailable"} if omit == "comsol_process_seconds" else {}),
    )


def test_timing_reports_all_formulas_ratio_of_sums_and_unavailability() -> None:
    """Derive every speedup from warmed paired components and ratio of sums."""
    report = timing.build_transient_timing_report((_case("a"), _case("b", omit="comsol_process_seconds")))
    assert report.speedups["drying_only_solver_speedup"].ratio_of_sums == pytest.approx(10.0)
    assert report.speedups["full_pipeline_solver_speedup"].ratio_of_sums == pytest.approx(200.0 / 15.0)
    assert report.speedups["hybrid_component_speedup"].ratio_of_sums == pytest.approx(200.0 / 30.0)
    process = report.speedups["comsol_process_speedup"]
    assert process.available_count == 1
    assert process.cases[1].unavailable_reason == "persisted process timing unavailable"
    assert report.speedups["generation_compute_end_to_end_speedup"].ratio_of_sums == pytest.approx(20.0)
    assert timing.component_case_medians(report, "drying_no_prepared_rollout_wall_seconds") == {"a": 12.0, "b": 12.0}
    assert process.reference_components == ("comsol_process_seconds",)
    assert process.surrogate_components == ("surrogate_pipeline_end_to_end_seconds",)


def test_timing_aggregate_pairs_warmed_medians_before_ratio_of_sums() -> None:
    """Unequal denominators distinguish pooled duration ratios from mean ratios."""
    second = _case("b")
    second = replace(
        second,
        repetitions={**second.repetitions, "drying_no_rollout_model_seconds": (25.0, 30.0, 80.0)},
    )
    report = timing.build_transient_timing_report((_case("a"), second))
    summary = report.speedups["drying_only_solver_speedup"]
    assert summary.ratio_of_sums == pytest.approx(200.0 / 40.0)
    assert summary.mean == pytest.approx((10.0 + 100.0 / 30.0) / 2.0)
    assert report.cases[1].repetitions["drying_no_rollout_model_seconds"] == (25.0, 30.0, 80.0)
    assert report.cases[1].cold_timings["drying_no_rollout_model_seconds"] == 1_000.0


def test_timing_adapter_preserves_measured_boundaries_and_unavailable_pipeline() -> None:
    """Admit independent clocks without promoting a prepared rollout to a pipeline; a rollout that stopped early has no drying clock."""
    benchmark = rollout.TransientRolloutBenchmark(
        case_id="case",
        warmup_passes=1,
        repetitions=2,
        model_clock="time.perf_counter",
        wall_clock="time.perf_counter",
        model_calls_per_repetition=2,
        cold_model_seconds=9.0,
        cold_prepared_rollout_wall_seconds=10.0,
        warmed_model_seconds=(1.0, 2.0),
        warmed_prepared_rollout_wall_seconds=(3.0, 4.0),
    )
    evidence: dict[str, Any] = {
        "case_id": "case",
        "benchmark": benchmark,
        "generation_timing": {
            "stationary_airflow_solver_seconds": 15.0,
            "transient_drying_solver_seconds": 300.0,
            "scientific_solver_seconds": 315.0,
            "comsol_process_seconds": 338.74,
            "complete_execution_seconds": 370.12,
            "solver_hostname": "solver-node",
            "solver_requested_cores": 8,
            "component_timing_availability": {"generation_compute_end_to_end_seconds": "queue_wait_not_measured"},
        },
        "pt_identity": "a" * 64,
        "runtime_metadata": {
            "resolved_device": "cpu",
            "processor": "test-cpu",
            "cuda_device_name": None,
            "python_version": "test",
            "pytorch_version": "test",
        },
    }
    adapted = artifact_generator._timing_case(expected_model_calls=2, **evidence)
    assert adapted.pt_payload_identity == "a" * 64
    assert adapted.unavailable_reasons["airflow_no_model_seconds"] == "compatible_airflow_model_not_selected"
    assert adapted.repetitions["drying_no_prepared_rollout_wall_seconds"] == (3.0, 4.0)
    assert adapted.cold_timings["drying_no_prepared_rollout_wall_seconds"] == 10.0
    assert adapted.repetitions["drying_no_rollout_model_seconds"] == (1.0, 2.0)
    assert adapted.cold_timings["drying_no_rollout_model_seconds"] == 9.0
    assert adapted.repetitions["comsol_transient_drying_seconds"] == (300.0,)
    assert adapted.repetitions["comsol_scientific_solver_seconds"] == (315.0,)
    assert adapted.repetitions["comsol_stationary_airflow_seconds"] == (15.0,)
    assert adapted.repetitions["comsol_process_seconds"] == (338.74,)
    report = timing.build_transient_timing_report((adapted,))
    assert report.speedups["drying_only_solver_speedup"].ratio_of_sums == pytest.approx(300.0 / 1.5)
    process = report.speedups["comsol_process_speedup"]
    assert process.ratio_of_sums is None
    assert process.cases[0].reference_seconds == 338.74
    assert process.cases[0].unavailable_reason == "complete_airflow_to_drying_pipeline_not_selected"
    generation = report.speedups["generation_compute_end_to_end_speedup"]
    assert generation.cases[0].reference_seconds is None
    assert generation.cases[0].unavailable_reason is not None
    assert "queue_wait_not_measured" in generation.cases[0].unavailable_reason

    stopped = artifact_generator._timing_case(expected_model_calls=3, **evidence)
    for clock in ("drying_no_rollout_model_seconds", "drying_no_prepared_rollout_wall_seconds"):
        assert clock not in stopped.repetitions
        assert stopped.unavailable_reasons[clock] == "diagnostic_rollout_stopped_after_nonfinite_prediction"


def test_prepared_rollout_wall_clock_excludes_case_and_request_preparation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Large preparation costs never enter the measured diagnostic rollout wall."""
    clock = [0.0]
    calls = [0]
    prepared = object()
    request = object()
    context = SimpleNamespace(device=SimpleNamespace(type="cpu"))
    case = rollout.TransientEvaluationCase(
        case_id="case",
        dataset_role="id",
        time_step_h=1.0,
        step_mode="trained_step",
        stored_interval_h=1.0,
        stored_positions=np.arange(3),
        last_regular_time_h=2.0,
        exact_stop_time_h=None,
        horizon_times=np.arange(3, dtype=np.float64),
        horizon_boundary=np.zeros((2, 1)),
        physical_times=np.arange(3, dtype=np.float64),
        reference_states=np.zeros((3, 4, 1, 1)),
        static_conditioning=np.zeros((1, 1, 1)),
        boundary_conditioning=np.zeros((2, 1)),
        scalar_conditioning=np.zeros((2, 1)),
        metadata={},
    )

    def prepare(*_args: Any, **_kwargs: Any) -> object:
        clock[0] += 100.0
        return prepared

    def window(value: object, **_kwargs: Any) -> object:
        assert value is prepared
        clock[0] += 200.0
        return request

    def diagnostic(_context: object, value: object) -> SimpleNamespace:
        assert value is request
        calls[0] += 1
        clock[0] += float(calls[0] + 2)
        return SimpleNamespace(timing=SimpleNamespace(model_seconds=float(calls[0]), model_calls=2))

    monkeypatch.setattr(inference, "TransientInferenceContext", SimpleNamespace)
    monkeypatch.setattr(rollout, "_prepared_evaluation_case", prepare)
    monkeypatch.setattr(rollout, "_prepared_request", window)
    monkeypatch.setattr(rollout, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(inference, "rollout_prepared_transient_autonomous_diagnostic", diagnostic)
    # The class is monkeypatched to SimpleNamespace above, so the fake passes the runtime isinstance check.
    benchmark = rollout.benchmark_transient_full_rollout(cast("inference.TransientInferenceContext", context), case, warmup_passes=1, repetitions=2)
    assert calls[0] == 4
    assert benchmark.cold_model_seconds == 1.0
    assert benchmark.cold_prepared_rollout_wall_seconds == 3.0
    assert benchmark.warmed_model_seconds == (3.0, 4.0)
    assert benchmark.warmed_prepared_rollout_wall_seconds == (5.0, 6.0)


def _arm(
    name: str,
    strategy: str,
    actual: float | None = None,
    *,
    planned: float | None = None,
) -> comparison.TrainingArmEvidence:
    default_compute = 0.0 if name == "A0" else 10.0
    admitted_actual = default_compute if actual is None else actual
    admitted_planned = default_compute if planned is None else planned
    return comparison.TrainingArmEvidence(
        name,
        "parent",
        "arch",
        "data",
        "split",
        "profile",
        "scale",
        "boundary",
        strategy,
        admitted_planned,
        admitted_actual,
        admitted_actual - admitted_planned,
        parent_experiment_sha256=None if name == "A0" else "p" * 64,
        receipt_sha256=None if name == "A0" else "r" * 64,
        # A0 carries the digest of its own handoff manifest; B and A1 name it through their receipt.
        a0_handoff_sha256="h" * 64,
    )


def _matched_pair(*, b_actual: int, b_planned: int, a1_actual: int) -> tuple[comparison.TrainingArmEvidence, ...]:
    """Return A0 and the B and A1 arms of one receipt, B with its own committed transitions and A1 planned at them."""
    b = _arm("B", "rollout", actual=b_actual, planned=b_planned)
    a1 = _arm("A1", "teacher_forced_matched_supervised_transitions", actual=a1_actual, planned=b_actual)
    return _arm("A0", "stage_a"), *(replace(arm, clock_kind="supervised_transitions") for arm in (b, a1))


def test_matched_a1_b_lineage_uses_common_origin_and_receipt_backed_time() -> None:
    """Admit committed B/A1 supervised transitions while retaining a distinct A1 identity."""
    a0, b, a1 = _matched_pair(b_actual=21, b_planned=20, a1_actual=22)
    admitted = comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=b, a1=a1)
    assert admitted.a1 == a1
    assert admitted.primary_comparison == "B_vs_A1"
    assert comparison.matched_lineage_mismatch(a0=a0, b=b, a1=a1) is None
    assert "branch parent identity" in str(comparison.matched_lineage_mismatch(a0=a0, b=b, a1=replace(a1, parent_experiment_sha256="different")))
    assert "immutable lineage" in str(comparison.matched_lineage_mismatch(a0=a0, b=b, a1=replace(a1, parent_id="other")))
    with pytest.raises(ValueError, match="immutable B receipt"):
        comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=b, a1=replace(a1, receipt_sha256="x" * 64))
    with pytest.raises(ValueError, match="receipt-backed committed"):
        comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=b, a1=replace(a1, planned_post_handoff_compute=20, safe_boundary_overrun=2))
    with pytest.raises(ValueError, match="completed or diverged"):
        comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=replace(b, budget_complete=False), a1=a1)


def test_a_diverged_b_is_admitted_with_its_signed_shortfall_and_reported_by_its_status() -> None:
    """B diverged at 30 % of 20 transitions: actual - planned is -14, admitted only for a divergence."""
    a0, b, a1 = _matched_pair(b_actual=6, b_planned=20, a1_actual=7)
    diverged = replace(b, budget_complete=False, training_status="diverged", budget_progress=0.3)

    admitted = comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=diverged, a1=a1)

    assert isinstance(admitted.b, comparison.TrainingArmEvidence)
    assert admitted.b.training_status == "diverged"
    assert admitted.b.safe_boundary_overrun == -14
    with pytest.raises(ValueError, match="completed or diverged"):
        comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=replace(diverged, training_status="completed"), a1=a1)


def test_a_diverged_a0_is_the_common_handoff_and_reported_by_its_status() -> None:
    """A0 diverged at 40 % of its budget with its best eligible checkpoint: it keeps zero post-handoff compute and its handoff."""
    a0, b, a1 = _matched_pair(b_actual=21, b_planned=20, a1_actual=22)
    diverged = replace(a0, budget_complete=False, training_status="diverged", budget_progress=0.4)

    admitted = comparison.validate_matched_a1_b_lineage_comparison(a0=diverged, b=b, a1=a1)

    assert (admitted.a0.training_status, admitted.a0.budget_progress) == ("diverged", 0.4)
    with pytest.raises(ValueError, match="common handoff"):
        comparison.validate_matched_a1_b_lineage_comparison(a0=replace(diverged, training_status="completed"), b=b, a1=a1)


def test_an_arm_without_an_eligible_checkpoint_enters_the_comparison_with_its_status_and_no_result() -> None:
    """A B without an eligible checkpoint enters from the shared receipt; its result is unavailable, never a refusal."""
    a0, _b, a1 = _matched_pair(b_actual=21, b_planned=20, a1_actual=22)
    b = comparison.UnavailableArm(
        arm="B", training_status="no_eligible_checkpoint", budget_progress=1.0, eligible_points=0, receipt_sha256="r" * 64, a0_handoff_sha256="h" * 64
    )

    admitted = comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=b, a1=a1)

    assert admitted.b == b
    assert admitted.primary_comparison == "B_vs_A1"
    with pytest.raises(ValueError, match="receipt"):
        comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=replace(b, receipt_sha256="x" * 64), a1=a1)
    with pytest.raises(ValueError, match="no eligible checkpoint"):
        comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=replace(b, training_status="completed"), a1=a1)


def test_b_diverging_in_its_first_group_reports_both_statuses_without_results() -> None:
    """B's receipt holds 0 transitions; A1 trained none and ended without an eligible checkpoint."""
    a0 = _arm("A0", "stage_a")
    shared = {"receipt_sha256": "r" * 64, "a0_handoff_sha256": "h" * 64}
    b = comparison.UnavailableArm(arm="B", training_status="diverged", budget_progress=0.0, eligible_points=0, **shared)
    a1 = comparison.UnavailableArm(arm="A1", training_status="no_eligible_checkpoint", budget_progress=1.0, eligible_points=0, **shared)

    admitted = comparison.validate_matched_a1_b_lineage_comparison(a0=a0, b=b, a1=a1)

    assert (admitted.b.training_status, admitted.a1.training_status) == ("diverged", "no_eligible_checkpoint")
    # Two unavailable arms bind to the selected A0 by the handoff their shared receipt names, never to another A0.
    with pytest.raises(ValueError, match="selected A0's handoff"):
        comparison.validate_matched_a1_b_lineage_comparison(a0=replace(a0, a0_handoff_sha256="f" * 64), b=b, a1=a1)


def test_pipeline_degradation_retains_truthful_absence() -> None:
    """Retain unavailable pipeline evidence without zeros."""
    degradation = comparison.build_airflow_degradation_metrics(
        metric_id="normalized_drying_group_macro_rmse",
        drying_surrogate_error=2.0,
        complete_pipeline_error=3.0,
        airflow_substitution_discrepancy=1.5,
        upstream_airflow_error=0.25,
    )
    assert degradation.signed_airflow_degradation == pytest.approx(1.0)
    assert degradation.airflow_degradation_ratio == pytest.approx(1.5)
    missing = comparison.build_airflow_degradation_metrics(
        metric_id="normalized_drying_group_macro_rmse",
        drying_surrogate_error=2.0,
        complete_pipeline_error=None,
        airflow_substitution_discrepancy=None,
        upstream_airflow_error=None,
        unavailable_reason="compatible airflow checkpoint missing",
    )
    assert missing.c_available is False
    assert missing.complete_pipeline_error is None


def test_the_persisted_timing_cases_give_the_report_back() -> None:
    """The cases alone are stored; the speed-ups are derived from them when they are read."""
    report = timing.build_transient_timing_report((_case("a"),))
    assert timing.admit_transient_timing_report(json.loads(json.dumps({"cases": [asdict(case) for case in report.cases]}))) == report


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"repetitions": {"drying_seconds": (1.0,)}}, "declared components"),
        ({"unavailable_reasons": {"comsol_process_seconds": "not recorded"}}, "both available and unavailable"),
        ({"repetitions": {"comsol_process_seconds": (0.0,)}}, "finite, positive"),
    ],
    ids=["unknown-component", "available-and-unavailable", "zero-duration"],
)
def test_a_timing_case_needs_declared_components_and_positive_durations(change: dict[str, Any], refusal: str) -> None:
    """The writer and the reader refuse the same impossible timing evidence."""
    with pytest.raises(ValueError, match=refusal):
        timing.build_transient_timing_report((replace(_case("a"), **change),))


_QUARTER_H = 0.25
_TRAINED = {"config": {"data": {"time_steps_h": [_QUARTER_H, 1.0]}}}


def _quarter_hour_case(last_regular_time_h: float = 5.5) -> datasets.contracts.transient.StoredTransientCase:
    """Return one stored quarter-hour case whose states encode their own stored position."""
    count = round(last_regular_time_h / _QUARTER_H) + 1
    states = np.broadcast_to(np.arange(count, dtype=np.float32)[:, None, None, None], (count, 4, 2, 2)).copy()
    schedule = domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, last_regular_time_h]), np.asarray([[300.0, 0.01], [320.0, 0.02]]))
    return datasets.contracts.transient.StoredTransientCase(
        package_case_id="case-q",
        states=states,
        state_time=np.arange(count, dtype=np.float64) * _QUARTER_H,
        stored_interval_h=_QUARTER_H,
        static=np.ones((7, 2, 2), dtype=np.float32),
        scalars=np.full(9, 0.5, dtype=np.float32),
        T_amb=290.0,
        schedule=schedule,
        exact_stop_time=None,
        exact_stop_state=None,
    )


def test_quarter_hour_case_is_evaluated_on_each_steps_chain_with_identical_origins() -> None:
    """At 0.25 h and 1 h the references are the stored states at the chain positions, origins match, horizons split."""
    stored = _quarter_hour_case()
    inventories = {}
    for step in (_QUARTER_H, 1.0):
        case = rollout.assemble_transient_evaluation_case(stored, time_step_h=step, step_mode="trained_step", dataset_role="id", metadata={})
        stride = round(step / _QUARTER_H)
        np.testing.assert_array_equal(case.stored_positions, np.arange(0, 23, stride))
        np.testing.assert_array_equal(case.reference_states[:, 0, 0, 0], case.stored_positions.astype(np.float32))
        np.testing.assert_allclose(case.physical_times, case.stored_positions * _QUARTER_H)
        inventories[step] = transient_artifact.rolling_inventory(
            case_id=case.case_id,
            dataset_role="id",
            evaluation_step=case.evaluation_step,
            trajectory_length=case.transition_count + 1,
            last_regular_time_h=case.last_regular_time_h,
        )
    # The 1 h chain ends at 5 h; the regular tail to 5.5 h is support loss of the step, not a stop.
    assert inventories[1.0][0][-1] == (4, "full", 1)
    assert transient_artifact.rolling_origin_times(5.5) == (0.0, 2.0, 4.0)
    assert transient_artifact.applicable_horizons_h(1.0) == ((1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0), (0.25, 0.5))
    for step, (available, unavailable) in inventories.items():
        origins = {ordinal * step for ordinal, _horizon, _calls in available}
        assert origins == {0.0, 2.0, 4.0}
        applicable, _ = transient_artifact.applicable_horizons_h(step)
        assert len(available) + len(unavailable) == 3 * (len(applicable) + 1)
        assert all(item.reason == "requested_fixed_horizon_exceeds_case_future_support" for item in unavailable)
        for _ordinal, horizon, calls in available:
            assert horizon == "full" or calls * step == pytest.approx(horizon)
    quarter_unavailable = {(item.origin_time_h, item.requested_horizon, item.available_calls) for item in inventories[_QUARTER_H][1]}
    assert (4.0, 2.0, 6) in quarter_unavailable
    assert all(item.as_dict()["available_horizon_h"] == pytest.approx(item.available_calls * item.time_step_h) for item in inventories[1.0][1])
    two_hour = rollout.assemble_transient_evaluation_case(stored, time_step_h=2.0, step_mode="untrained_step", dataset_role="id", metadata={})
    _available, off_chain = transient_artifact.rolling_inventory(
        case_id="case-q",
        dataset_role="id",
        evaluation_step=two_hour.evaluation_step,
        trajectory_length=two_hour.transition_count + 1,
        last_regular_time_h=5.5,
    )
    assert {item.reason for item in off_chain if item.origin_time_h == 4.0} == {"origin_without_future_support"}


@pytest.mark.parametrize("drift", ["off_chain_state", "schedule_node"])
def test_source_check_compares_the_whole_stored_case_beyond_the_evaluated_chain(monkeypatch: pytest.MonkeyPatch, drift: str) -> None:
    """A quarter-hour state off the 1 h chain, or schedule nodes with equal hourly endpoints and means, differ from Generation."""
    canonical = _quarter_hour_case()
    if drift == "off_chain_state":
        states = canonical.states.copy()
        states[1] += 1.0
        dataset_case = replace(canonical, states=states)
    else:
        node_times = np.asarray([0.0, 0.25, 0.75, 1.0, 5.5])
        bump = np.asarray([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])  # zero mean over the first hour
        dataset_case = replace(canonical, schedule=domain.time_axis.PiecewiseLinearSchedule(node_times, canonical.schedule.at(node_times) + bump))
    source = dict.fromkeys(("case_hdf5_sha256", "case_input_id", "simulation_case_id", "source_batch_id", "case_hdf5_relative"), "x")
    record_keys = ("source_hdf5_sha256", "case_input_id", "simulation_case_id", "source_batch_id", "source_relative_path")
    record: dict[str, str] = dict.fromkeys(record_keys, "x")
    interpreted = {"stored_case": canonical, "runtime": {}}
    monkeypatch.setattr(artifact_generator.generated_batch, "interpret_admitted_transient_source_case", lambda *_args, **_kwargs: interpreted)

    def check(stored: datasets.contracts.transient.StoredTransientCase) -> tuple[dict[str, Any], dict[str, Any]]:
        sources = {"case-q": SimpleNamespace(source_identity=source)}
        return artifact_generator.canonical_case_evidence(stored, package_case_id="case-q", case_record=record, generation_sources=sources)

    assert check(canonical)[0] is interpreted
    with pytest.raises(RuntimeError, match="disagree for 'case-q'"):
        check(dataset_case)


def test_untrained_step_is_labelled_and_a_trained_step_is_never_untrained() -> None:
    """A step outside data.time_steps_h is an untrained step in its own folder; a trained step cannot be relabelled."""
    untrained = artifact_plan.evaluation_step(_TRAINED, 0.5)
    assert untrained == artifact_plan.EvaluationStep(0.5, "untrained_step")
    assert untrained.folder_name == "dt-0p5h-untrained"
    assert artifact_plan.admit_evaluation_step(_TRAINED, untrained) == untrained
    with pytest.raises(ValueError, match="trained steps"):
        artifact_plan.admit_evaluation_step(_TRAINED, artifact_plan.EvaluationStep(1.0, "untrained_step"))
    assert [step.time_step_h for step in artifact_plan.default_evaluation_steps(_TRAINED)] == [_QUARTER_H, 1.0]


def test_step_bound_identity_destination_and_resume(tmp_path: Path) -> None:
    """Two steps of one run give two protocol identities and targets, and a stage never resumes at another step."""
    steps = [artifact_plan.EvaluationStep(step, "trained_step") for step in (_QUARTER_H, 1.0)]
    identities = {transient_artifact.evaluation_protocol_identity({"metrics": []}, evaluation_step=step.as_dict()) for step in steps}
    assert len(identities) == 2
    run_dir = tmp_path / "run"
    roots = [common.paths.resolve_id_analysis_dir(run_dir) / step.folder_name for step in steps]
    assert len({service._artifact_lock_path(run_dir=run_dir, save_root=root) for root in roots}) == 2
    stage = tmp_path / "stage"
    stager = transient_artifact.TransientSequenceArtifactStager
    stager(stage, dataset_name="data", dataset_role="id", resume_identity={"evaluation_step": steps[0].as_dict()})
    with pytest.raises(transient_artifact.TransientSequenceArtifactError, match="another evaluation_step"):
        stager(stage, dataset_name="data", dataset_role="id", resume_identity={"evaluation_step": steps[1].as_dict()})
    # The command names the step round-trippably, so it builds the same step folder.
    assert loader.artifact_command(run_dir=run_dir, roles=("id",), time_step_h=0.2500004).endswith(" --time-step-h 0.2500004")


def test_timing_record_carries_step_calls_and_extent() -> None:
    """The diagnostic benchmark names the step, the calls and the extent they reached; a short or stopped chain is not compared with COMSOL."""
    case = rollout.assemble_transient_evaluation_case(_quarter_hour_case(), time_step_h=1.0, step_mode="trained_step", dataset_role="id", metadata={})
    benchmark = rollout.TransientRolloutBenchmark("case-q", 1, 1, "time.perf_counter", "time.perf_counter", 5, 0.2, 0.3, (0.1,), (0.2,))
    evidence = artifact_generator.diagnostic_benchmark(case, benchmark)
    assert (evidence["time_step_h"], evidence["step_mode"], evidence["actual_model_calls_per_repetition"]) == (1.0, "trained_step", 5)
    assert (evidence["represented_extent_h"], evidence["last_regular_time_h"], evidence["full_support"]) == (5.0, 5.5, False)
    stopped = artifact_generator.diagnostic_benchmark(case, replace(benchmark, model_calls_per_repetition=3))
    assert (stopped["represented_extent_h"], stopped["full_support"], stopped["warmed_model_seconds"]) == (3.0, False, [0.1])
