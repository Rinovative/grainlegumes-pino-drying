"""Physical time-axis, model-step, and piecewise-linear schedule contracts.

Responsibilities:
  - Check whole-step conversion of durations, its tolerance, and its refusals
  - Check regular-clock admission, model-step strides, the all-origin pair starts, and offset chains
  - Check schedule evaluation and the exact step mean across schedule nodes
  - Check the first interpolated crossing of a series through a limit and its refusals
  - Check the stored-series crossing on every regular state, then the exact stop, also for a series wet again after its
    first crossing, and its refusal of an exact stop that does not follow the regular states

Design principles:
  - One synthetic case per contract branch, compared with closed-form values

This module does NOT:
  - Read Generation sources, Datasets, or configuration files
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src import domain

time_axis = domain.time_axis


def test_steps_in_converts_whole_multiples_and_zero() -> None:
    """A duration that is a whole multiple of the step gives its count, zero included."""
    assert time_axis.steps_in(8.0, 0.25) == 32
    assert time_axis.steps_in(0.0, 1.0) == 0
    assert time_axis.steps_in(1.0 + 0.5 * time_axis.TIME_TOLERANCE_H, 0.25) == 4


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((0.05, 0.2, 0.01), (0.0, True)),  # first sample already at the limit
        ((0.3, 0.15, 0.03), (1.0 + 10.0 / 12.0, True)),  # the segment from 0.15 at 1 h to 0.03 at 2 h crosses 0.05 at 1 + 10/12 h
        ((0.3, 0.05, 0.01), (1.0, True)),  # a later sample exactly at the limit
        ((0.3, 0.2, 0.06), (None, False)),  # never reached
    ],
    ids=["first_sample", "interpolated", "sample_at_limit", "not_reached"],
)
def test_first_crossing_interpolates_between_the_last_sample_above_and_the_first_at_or_below(
    values: tuple[float, ...], expected: tuple[float | None, bool]
) -> None:
    """The crossing is the first sample at or below the limit, or interpolated linearly into the segment that reaches it."""
    crossing, reached = time_axis.first_crossing((0.0, 1.0, 2.0), values, 0.05)
    assert reached is expected[1]
    assert crossing == (None if expected[0] is None else pytest.approx(expected[0], rel=0.0, abs=1e-12))


@pytest.mark.parametrize(
    ("times", "values", "limit"),
    [
        ((0.0, 1.0), (0.3, np.nan), 0.05),
        ((0.0, 1.0), (0.3, 0.1), np.inf),
        ((0.0, 0.0), (0.3, 0.01), 0.05),
        ((0.0, 1.0), (0.3,), 0.05),
        ((), (), 0.05),
    ],
    ids=["nonfinite_value", "nonfinite_limit", "non_increasing_times", "length_mismatch", "empty"],
)
def test_first_crossing_refuses_invalid_series(times: tuple[float, ...], values: tuple[float, ...], limit: float) -> None:
    """Non-finite values or limit, non-increasing times, a length mismatch, or no sample fail closed."""
    with pytest.raises(ValueError, match="crossing needs"):
        time_axis.first_crossing(times, values, limit)


@pytest.mark.parametrize(
    ("exact_stop", "values", "expected"),
    [
        (None, (0.3, 0.15, 0.03), 1.0 + 10.0 / 12.0),  # regular states only: 0.15 at 1 h to 0.03 at 2 h crosses 0.05 at 1 + 10/12 h
        (2.5, (0.3, 0.2, 0.08, 0.04), 2.375),  # only the exact stop is below: 0.08 at 2 h to 0.04 at 2.5 h crosses 0.05 at 2.375 h
        (2.5, (0.08, 0.04, 0.08, 0.1), 0.75),  # wet again after crossing at 0.75 h, at the last regular state and the exact stop
    ],
    ids=["without_exact_stop", "at_the_exact_stop", "wet_again"],
)
def test_the_stored_series_crossing_takes_every_regular_state_then_the_exact_stop(
    exact_stop: float | None, values: tuple[float, ...], expected: float
) -> None:
    """The stored axis appends a stored exact stop to the regular times; a series wet again later stays reached at its first crossing."""
    crossing, reached, axis = time_axis.stored_series_crossing(np.asarray([0.0, 1.0, 2.0]), exact_stop, values, 0.05)
    np.testing.assert_array_equal(axis, [0.0, 1.0, 2.0] if exact_stop is None else [0.0, 1.0, 2.0, exact_stop])
    assert reached is True
    assert crossing == pytest.approx(expected, rel=0.0, abs=1e-12)


def test_the_stored_series_crossing_refuses_an_exact_stop_not_after_the_last_regular_state() -> None:
    """A stop at the last regular time repeats it, so the stored axis does not increase strictly."""
    with pytest.raises(ValueError, match="crossing needs"):
        time_axis.stored_series_crossing(np.asarray([0.0, 1.0, 2.0]), 2.0, (0.3, 0.2, 0.1, 0.04), 0.05)


@pytest.mark.parametrize(
    ("duration", "step", "match"),
    [
        (0.6, 0.25, "not a whole multiple"),
        (1.0, 0.0, "step must be a positive"),
        (-1.0, 0.25, "non-negative finite duration"),
        (True, 0.25, "non-negative finite duration"),
    ],
)
def test_steps_in_refuses_partial_steps_and_invalid_values(duration: object, step: float, match: str) -> None:
    """A partial step, a non-positive step, a negative or boolean duration fail closed."""
    with pytest.raises(ValueError, match=match):
        time_axis.steps_in(duration, step)  # type: ignore[arg-type]


def test_regular_clock_admits_quarter_hour_axis_and_derives_pairs() -> None:
    """A 15-min axis gives stride 4 for one hour and one start per stored origin."""
    clock = time_axis.RegularClock.from_times_at(np.arange(9) * 0.25, 0.25)
    assert clock == time_axis.RegularClock(interval_h=0.25, count=9)
    assert clock.extent_h == pytest.approx(2.0)
    np.testing.assert_array_equal(clock.times(), np.arange(9) * 0.25)
    assert clock.stride(1.0) == 4
    np.testing.assert_array_equal(clock.pair_starts(1.0), np.arange(5))
    np.testing.assert_array_equal(clock.pair_starts(0.25), np.arange(8))
    assert clock.pair_starts(3.0).size == 0
    chains = clock.chains(0.5)
    assert [chain.tolist() for chain in chains] == [[0, 2, 4, 6, 8], [1, 3, 5, 7]]
    starts = sorted(int(start) for chain in chains for start in chain[:-1])
    assert starts == clock.pair_starts(0.5).tolist()
    assert [chain.tolist() for chain in time_axis.RegularClock(interval_h=0.25, count=5).chains(1.0)] == [[0, 4]]
    assert clock.chains(100.0) == ()


def test_single_state_clock_on_a_known_interval_has_no_pairs() -> None:
    """A case stopped before its first interval keeps its clock but yields no pair."""
    clock = time_axis.RegularClock.from_times_at([0.0], 0.25)
    assert clock == time_axis.RegularClock(interval_h=0.25, count=1)
    assert clock.pair_starts(0.25).size == 0
    assert clock.chains(0.25) == ()
    with pytest.raises(ValueError, match="not regular"):
        time_axis.RegularClock.from_times_at([0.0, 0.0, 0.0], 0.25)


def test_admitted_clock_keeps_every_derived_step_within_the_tolerance() -> None:
    """Opposite deviations inside the tolerance would bend one step by twice as much, so admission refuses them."""
    admitted = np.array([0.0, 0.1 + 1e-7, 0.2 - 1e-7])
    assert time_axis.RegularClock.from_times_at(admitted, 0.1) == time_axis.RegularClock(interval_h=0.1, count=3)
    assert np.all(np.abs(np.diff(admitted) - 0.1) <= time_axis.TIME_TOLERANCE_H)
    with pytest.raises(ValueError, match="not regular"):
        time_axis.RegularClock.from_times_at([0.0, 0.1000009, 0.1999991], 0.1)


@pytest.mark.parametrize(
    ("times", "match"),
    [
        ([0.25, 0.5, 0.75], "start at t=0"),
        ([0.0, 0.25, 0.6], "not regular"),
        ([[0.0, 0.25]], "one-dimensional axis"),
    ],
)
def test_regular_clock_refuses_shifted_irregular_and_malformed_axes(times: list[Any], match: str) -> None:
    """A shifted, irregular, or not one-dimensional axis is not a regular stored clock at its declared interval."""
    with pytest.raises(ValueError, match=match):
        time_axis.RegularClock.from_times_at(times, 0.25)


def test_a_stored_interval_shorter_than_a_minute_or_a_step_longer_than_a_year_is_refused() -> None:
    """Distinct admitted steps stay farther apart than the float32 comparison allowance only on a one-minute clock and below a year."""
    assert time_axis.step_stride(1 / 60, 1 / 60) == 1
    with pytest.raises(ValueError, match="below the minimum"):
        time_axis.step_stride(0.25, 1 / 120)
    with pytest.raises(ValueError, match="below the minimum"):
        time_axis.RegularClock.from_times_at([0.0, 1 / 120], 1 / 120)
    with pytest.raises(ValueError, match="below the minimum"):
        time_axis.RegularClock(interval_h=1 / 120, count=2)
    assert time_axis.step_stride(8760.0, 1 / 60) == 525600
    with pytest.raises(ValueError, match="longer than the maximum"):
        time_axis.step_stride(131072.0, 1 / 60)


def test_model_step_must_be_a_whole_multiple_of_the_stored_interval() -> None:
    """A step between stored states has no target state and is refused."""
    with pytest.raises(ValueError, match="not a whole multiple"):
        time_axis.step_stride(0.1, 0.25)
    assert time_axis.step_stride(0.1000004, 0.1) == 1
    with pytest.raises(ValueError, match="not a whole multiple"):
        time_axis.step_stride(0.1000009, 0.1)
    with pytest.raises(ValueError, match="shorter than the stored interval"):
        time_axis.step_stride(0.0000004, 0.25)
    with pytest.raises(ValueError, match="count >= 1"):
        time_axis.RegularClock(interval_h=0.25, count=0)


def _ramp_schedule() -> time_axis.PiecewiseLinearSchedule:
    """Return a two-channel schedule with a ramp node at 0.5 h and hourly knots."""
    times = np.asarray([0.0, 0.5, 1.0, 2.0])
    values = np.asarray([[290.0, 0.004], [310.0, 0.006], [320.0, 0.008], [300.0, 0.010]])
    return time_axis.PiecewiseLinearSchedule(times, values)


def test_schedule_evaluates_linear_interpolation_and_is_read_only() -> None:
    """Values between nodes are the linear interpolant; the stored nodes cannot be changed."""
    schedule = _ramp_schedule()
    np.testing.assert_allclose(schedule.at([0.25, 1.5]), [[300.0, 0.005], [310.0, 0.009]])
    assert schedule.at(np.zeros((2, 3))).shape == (2, 3, 2)
    with pytest.raises(ValueError, match="read-only"):
        schedule.values[0, 0] = 0.0


def test_schedule_mean_is_exact_across_nodes() -> None:
    """The step mean equals the closed-form integral, also when the step spans nodes."""
    schedule = _ramp_schedule()
    # Inside one segment the mean is the midpoint value, also for an interval below the tolerance.
    np.testing.assert_allclose(schedule.mean(1.0, 1.5), schedule.at(1.25))
    np.testing.assert_allclose(schedule.mean(1.0, 1.0 + 5e-7), schedule.at(1.0 + 2.5e-7), rtol=1e-9)
    # [0.25, 1.25] spans the nodes at 0.5 and 1.0: trapezoids 0.25*(300+310)/2 + 0.5*(310+320)/2 + 0.25*(320+315)/2.
    expected_temperature = (0.25 * 305.0 + 0.5 * 315.0 + 0.25 * 317.5) / 1.0
    np.testing.assert_allclose(schedule.mean(0.25, 1.25)[0], expected_temperature)
    vectorized = schedule.mean(np.asarray([0.0, 1.0]), np.asarray([1.0, 2.0]))
    np.testing.assert_allclose(vectorized[:, 0], [(0.5 * 300.0 + 0.5 * 315.0), 310.0])


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda schedule: schedule.at(2.5), "inside the schedule support"),
        (lambda schedule: schedule.mean(1.0, 1.0), "end after its start"),
    ],
)
def test_schedule_refuses_extrapolation_and_empty_intervals(call: object, match: str) -> None:
    """A schedule is never extrapolated and an empty interval has no mean."""
    with pytest.raises(ValueError, match=match):
        call(_ramp_schedule())  # type: ignore[operator]


@pytest.mark.parametrize(
    ("times", "values", "match"),
    [
        ([0.0, 1.0, 1.0], [[1.0], [2.0], [3.0]], "increase strictly"),
        ([0.0, 1.0], [[1.0], [np.nan]], "must be finite with shape"),
    ],
)
def test_schedule_refuses_repeated_times_and_non_finite_values(times: list[float], values: object, match: str) -> None:
    """Node times must increase strictly and values must be a finite nodes-by-channels array."""
    with pytest.raises(ValueError, match=match):
        time_axis.PiecewiseLinearSchedule(np.asarray(times), np.asarray(values))
