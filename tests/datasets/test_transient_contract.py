"""Transient sampling in physical hours and schedule-derived step boundary rows.

Responsibilities:
  - Check that sampling durations convert to model-call counts per step and refuse partial steps
  - Check the exact sampling keys per mode
  - Check boundary rows against the schedule at both endpoints and its exact step mean

Design principles:
  - One synthetic case per contract branch, compared with closed-form values

This module does NOT:
  - Read Dataset payloads, place windows in runtime items, or build tensors
"""

from __future__ import annotations

import numpy as np
import pytest

from src import domain
from src.datasets.contracts import dataset_contracts_transient as contract


def test_rollout_window_hours_convert_per_model_step() -> None:
    """The same hours give four times the calls at 15 min as at 1 h."""
    authored = {"mode": "rollout_window", "rollout_length_h": 8, "window_stride_h": 8.0, "window_offset_h": 0}
    spec = contract.TransientSamplingSpec.from_mapping(authored)
    assert spec.as_dict() == {"mode": "rollout_window", "rollout_length_h": 8.0, "window_stride_h": 8.0, "window_offset_h": 0.0}
    assert spec.counts(1.0) == contract.TransientWindowCounts(rollout_length=8, window_stride=8, window_offset=0)
    assert spec.counts(0.25) == contract.TransientWindowCounts(rollout_length=32, window_stride=32, window_offset=0)
    assert spec.windows(40, 0.25) == ((0, 32), (8, 32))


def test_trajectory_and_one_step_keys() -> None:
    """Trajectory sampling takes only an optional rollout length; one-step sampling takes none."""
    assert contract.TransientSamplingSpec.from_mapping({"mode": "trajectory", "rollout_length_h": 2}).counts(0.5).rollout_length == 4
    assert contract.EVALUATION_SAMPLING.counts(1.0) == contract.TransientWindowCounts(None, None, None)
    with pytest.raises(ValueError, match="model step must be a positive"):
        contract.EVALUATION_SAMPLING.counts(0.0)
    with pytest.raises(ValueError, match="Transient sampling keys must be exactly"):
        contract.TransientSamplingSpec.from_mapping({"mode": "trajectory", "rollout_length": 2})
    with pytest.raises(ValueError, match="does not accept rollout window settings"):
        contract.TransientSamplingSpec(mode="one_step_transition", rollout_length_h=2.0)
    with pytest.raises(ValueError, match="requires rollout_length_h, window_stride_h and window_offset_h"):
        contract.TransientSamplingSpec(mode="rollout_window", rollout_length_h=2.0)


@pytest.mark.parametrize(
    ("spec", "step", "match"),
    [
        (contract.TransientSamplingSpec(mode="trajectory", rollout_length_h=1.5), 1.0, "not a whole multiple"),
        (contract.TransientSamplingSpec(mode="trajectory", rollout_length_h=1.0), 1.0, "fewer than two model steps"),
        (
            contract.TransientSamplingSpec(mode="rollout_window", rollout_length_h=2.0, window_stride_h=4e-7, window_offset_h=0.0),
            1.0,
            "shorter than the model step",
        ),
    ],
)
def test_counts_refuse_partial_steps_short_rollouts_and_sub_step_strides(spec: contract.TransientSamplingSpec, step: float, match: str) -> None:
    """A duration that is not whole steps, a one-call rollout, or a stride below one step fail closed."""
    with pytest.raises(ValueError, match=match):
        spec.counts(step)


def test_sampling_refuses_negative_and_boolean_durations() -> None:
    """Durations are finite hours; a zero offset is admitted, a negative one is not."""
    with pytest.raises(ValueError, match="non-negative duration"):
        contract.TransientSamplingSpec(mode="rollout_window", rollout_length_h=2.0, window_stride_h=1.0, window_offset_h=-1.0)
    with pytest.raises(ValueError, match="finite duration in hours"):
        contract.TransientSamplingSpec(mode="trajectory", rollout_length_h=True)  # type: ignore[arg-type]


def test_boundary_rows_hold_endpoints_ambient_and_exact_step_mean() -> None:
    """Rows follow the contract order and integrate the ramp node inside a step exactly."""
    schedule = domain.time_axis.PiecewiseLinearSchedule(
        np.asarray([0.0, 0.5, 1.0, 2.0]),
        np.asarray([[290.0, 0.004], [310.0, 0.006], [320.0, 0.008], [300.0, 0.010]]),
    )
    rows = contract.boundary_rows(schedule, [0.0, 1.0], [1.0, 2.0], T_amb=293.15)
    names = [field.name for field in contract.TRANSIENT_STEP_CONTRACT.step_boundary_conditioning]
    assert names == [
        "T_in_bc_t_n",
        "T_in_bc_t_n_plus_1",
        "omega_in_bc_t_n",
        "omega_in_bc_t_n_plus_1",
        "T_amb",
        "T_in_bc_step_mean",
        "omega_in_bc_step_mean",
    ]
    assert rows.shape == (2, len(names))
    assert rows.dtype == np.float64
    first = dict(zip(names, rows[0], strict=True))
    assert (first["T_in_bc_t_n"], first["T_in_bc_t_n_plus_1"]) == (290.0, 320.0)
    assert (first["omega_in_bc_t_n"], first["omega_in_bc_t_n_plus_1"]) == (0.004, 0.008)
    assert first["T_amb"] == 293.15
    np.testing.assert_allclose(first["T_in_bc_step_mean"], 0.5 * 300.0 + 0.5 * 315.0)
    np.testing.assert_allclose(first["omega_in_bc_step_mean"], 0.5 * 0.005 + 0.5 * 0.007)
    np.testing.assert_allclose(rows[1, names.index("T_in_bc_step_mean")], 310.0)
    # One start broadcast against two ends; ends within the tolerance beyond the last node are clipped onto it.
    broadcast = contract.boundary_rows(schedule, 0.0, np.asarray([1.0, 2.0 + 5e-7]), T_amb=293.15)
    assert broadcast.shape == (2, len(names))
    assert broadcast[1, names.index("T_in_bc_t_n_plus_1")] == 300.0


@pytest.mark.parametrize(
    ("values", "t_amb", "match"),
    [
        ([[290.0], [300.0]], 293.15, "value columns"),
        ([[290.0, 0.004], [300.0, 0.005]], float("nan"), "T_amb must be one finite"),
    ],
)
def test_boundary_rows_refuse_wrong_columns_and_non_finite_ambient(values: list[list[float]], t_amb: float, match: str) -> None:
    """A schedule without both inlet primitives or a non-finite ambient temperature fail closed."""
    schedule = domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, 1.0]), np.asarray(values))
    with pytest.raises(ValueError, match=match):
        contract.boundary_rows(schedule, 0.0, 1.0, T_amb=t_amb)


def _stored_case(**overrides: object) -> contract.StoredTransientCase:
    """Return one valid two-hour stored case at 30 min with optional field overrides."""
    groups = contract.TRANSIENT_STEP_CONTRACT
    values: dict[str, object] = {
        "package_case_id": "case_0001",
        "states": np.zeros((5, len(groups.dynamic_state), 3, 2), dtype=np.float32),
        "state_time": np.arange(5, dtype=np.float64) * 0.5,
        "stored_interval_h": 0.5,
        "static": np.zeros((len(groups.static_spatial_conditioning), 3, 2), dtype=np.float32),
        "scalars": np.zeros(len(groups.scalar_conditioning), dtype=np.float32),
        "T_amb": 293.15,
        "schedule": domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, 0.5, 1.0, 2.0, 3.0]), np.full((5, 2), 300.0)),
        "exact_stop_time": None,
        "exact_stop_state": None,
    }
    values.update(overrides)
    return contract.StoredTransientCase(**values)  # type: ignore[arg-type]


def test_stored_case_admits_regular_single_state_and_close_exact_stops() -> None:
    """A regular case, a single state before its stop, and a stop just after the last state are admitted."""
    stop_state = np.zeros((4, 3, 2), dtype=np.float32)
    assert _stored_case(exact_stop_time=2.2, exact_stop_state=stop_state).clock == domain.time_axis.RegularClock(interval_h=0.5, count=5)
    single = _stored_case(states=np.zeros((1, 4, 3, 2), dtype=np.float32), state_time=np.zeros(1), exact_stop_time=0.1, exact_stop_state=stop_state)
    assert single.clock.pair_starts(0.5).size == 0
    assert _stored_case(exact_stop_time=2.0000005, exact_stop_state=stop_state).exact_stop_time == 2.0000005


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"schedule": domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, 1.5]), np.full((2, 2), 300.0))}, "does not cover"),
        ({"exact_stop_time": 3.5, "exact_stop_state": np.zeros((4, 3, 2), dtype=np.float32)}, "does not cover"),
        ({"exact_stop_time": 2.2}, "present together"),
        ({"exact_stop_time": 2.0, "exact_stop_state": np.zeros((4, 3, 2), dtype=np.float32)}, "must follow the last stored time"),
        ({"exact_stop_time": [2.2], "exact_stop_state": np.zeros((4, 3, 2), dtype=np.float32)}, "one finite number of hours"),
        ({"states": np.zeros((5, 4, 0, 2), dtype=np.float32), "static": np.zeros((7, 0, 2), dtype=np.float32)}, "shapes disagree"),
        ({"state_time": np.asarray([0.0, 0.5, 1.0, 1.6, 2.0])}, "not regular"),
        ({"scalars": np.zeros(3, dtype=np.float32)}, "shapes disagree"),
        ({"states": np.zeros((5, 4, 3, 2), dtype=np.float64)}, "finite float32 array"),
    ],
)
def test_stored_case_refuses_uncovered_schedule_inconsistent_stop_and_bad_arrays(overrides: dict[str, object], match: str) -> None:
    """The schedule covers the stored clock, the exact stop is complete and later, and arrays match the contract."""
    with pytest.raises(ValueError, match=match):
        _stored_case(**overrides)
