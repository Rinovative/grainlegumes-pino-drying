"""Define the physical time axis shared by Generation, Datasets, learning, and evaluation.

Responsibilities:
  - Convert physical durations in hours into whole step counts of one step
  - Validate one regular stored time axis that starts at zero
  - Derive the stride, every pair start, and the offset chains of a model step on a regular stored axis
  - Evaluate a piecewise-linear schedule and its exact mean over intervals
  - Find the first linearly interpolated crossing of a sampled series through a limit, the one time-to-target rule
  - Build a stored series' axis (every regular state, then the exact stop when one is stored) and find its first
    crossing there, the one reached rule of Generation status, the Dataset completion record and the field-test gate

Design principles:
  - Physical time in hours is the only time coordinate; step counts are derived, never configured
  - One absolute tolerance in hours decides every whole-multiple and support check
  - Inputs are validated fail-closed; a schedule is never extrapolated beyond its nodes

This module does NOT:
  - Read HDF5 sources, Dataset shards, or configuration files
  - Choose output intervals, schedule knots, or model steps
  - Build tensors, scale values, or define model-facing channels

Notes:
  Pair starts:
    Every stored regular state is an origin: a model step of stride ``s`` on a clock of
    ``count`` states has the starts ``0 .. count - s - 1``, so consecutive starts overlap
    for ``s > 1``. The same pairs form ``s`` offset chains; whole trajectories and
    rollout windows are taken along a chain, never across chains.
  Schedule mean:
    The mean over ``[t0, t1]`` is the exact integral of the linear interpolant divided by
    ``t1 - t0``; the integral is accumulated node by node with the trapezoid rule, which is
    exact for a piecewise-linear function.

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Final

import numpy as np

TIME_TOLERANCE_H: Final = 1e-6
# Error budget of a stored clock against the consumers, which compare derived steps with each other and with the
# model step within TIME_TOLERANCE_H: a stored time lies within an eighth of it of its grid time and a model step
# within half of it of a whole multiple of the interval, so two derived steps at one stride differ by at most half
# the tolerance and a derived step from its model step by at most three quarters; the rest is float64 headroom.
# Consumers compare float32 steps with an allowance of half a unit in the last place of each; distinct admitted
# steps are whole multiples of a stored interval of at least one minute and at most a year long, so they stay
# apart by more than ten times that allowance (about 1e-3 h at a year), and a row's step names one configured step.
_STORED_TIME_DEVIATION_H: Final = TIME_TOLERANCE_H / 8
_MODEL_STEP_DEVIATION_H: Final = TIME_TOLERANCE_H / 2
_MIN_STORED_INTERVAL_H: Final = 1.0 / 60.0
_MAX_MODEL_STEP_H: Final = 8760.0


def positive_hours(value: object, *, label: str) -> float:
    """
    Return one positive finite duration in hours.

    Raises
    ------
    ValueError
        If the value is a bool, not a real number, not finite, or not positive.

    """
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or float(value) <= 0.0:
        message = f"{label} must be a positive finite duration in hours, got {value!r}."
        raise ValueError(message)
    return float(value)


def _stored_interval(value: object) -> float:
    """Return one stored interval in hours, refusing a non-positive one or one shorter than a minute."""
    interval = positive_hours(value, label="stored interval")
    if interval < _MIN_STORED_INTERVAL_H - TIME_TOLERANCE_H:
        message = f"stored interval of {interval} h is below the minimum of one minute ({_MIN_STORED_INTERVAL_H} h)."
        raise ValueError(message)
    return interval


def steps_in(duration_h: float, step_h: float, *, label: str = "duration") -> int:
    """
    Return the whole number of steps of ``step_h`` that make up ``duration_h``.

    Parameters
    ----------
    duration_h : float
        Non-negative finite duration in hours.
    step_h : float
        Positive finite step in hours.
    label : str, optional
        Name of the duration in error messages.

    Returns
    -------
    int
        ``duration_h / step_h`` as a non-negative integer.

    Raises
    ------
    ValueError
        If either value is not a finite real number of the admitted sign, or the duration is
        not a whole multiple of the step within :data:`TIME_TOLERANCE_H`.

    """
    step = positive_hours(step_h, label="step")
    if isinstance(duration_h, bool) or not isinstance(duration_h, Real) or not math.isfinite(float(duration_h)) or float(duration_h) < 0.0:
        message = f"{label} must be a non-negative finite duration in hours, got {duration_h!r}."
        raise ValueError(message)
    duration = float(duration_h)
    count = round(duration / step)
    if abs(count * step - duration) > TIME_TOLERANCE_H:
        message = f"{label} of {duration} h is not a whole multiple of the step {step} h."
        raise ValueError(message)
    return int(count)


def first_crossing(times_h: Any, values: Any, limit: float) -> tuple[float | None, bool]:
    """
    Return the first time a sampled series falls to or below ``limit`` and whether it does.

    The crossing is linearly interpolated between the last sample above the limit and the first sample at or below it;
    a first sample already at or below the limit, or a sample exactly at it, gives that sample's own time.

    Parameters
    ----------
    times_h : array_like
        Strictly increasing finite sample times in hours, at least one.
    values : array_like
        Finite series values at ``times_h``.
    limit : float
        Finite limit the series must reach from above.

    Returns
    -------
    tuple of (float or None, bool)
        The crossing time in hours and ``True``, or ``(None, False)`` when no sample reaches the limit.

    Raises
    ------
    ValueError
        If the arrays are not one-dimensional with equal length of at least one, a value or the limit is not finite, or
        the times do not increase strictly.

    """
    times = np.asarray(times_h, dtype=np.float64)
    series = np.asarray(values, dtype=np.float64)
    if times.ndim != 1 or times.size < 1 or series.shape != times.shape:
        message = f"A crossing needs equal one-dimensional times and values of at least one sample, got {times.shape} and {series.shape}."
        raise ValueError(message)
    if not np.isfinite(times).all() or not np.isfinite(series).all() or not math.isfinite(float(limit)) or not np.all(np.diff(times) > 0.0):
        message = "A crossing needs finite values and limit on finite, strictly increasing times."
        raise ValueError(message)
    reached = np.flatnonzero(series <= limit)
    if reached.size == 0:
        return None, False
    index = int(reached[0])
    if index == 0 or series[index] == limit:
        return float(times[index]), True
    # series[index - 1] > limit > series[index], so the denominator is positive and the fraction lies in (0, 1).
    fraction = (series[index - 1] - limit) / (series[index - 1] - series[index])
    return float(min(times[index - 1] + fraction * (times[index] - times[index - 1]), times[index])), True


def stored_series_crossing(regular_times_h: Any, exact_stop_h: float | None, values: Any, limit: float) -> tuple[float | None, bool, np.ndarray]:
    """
    Return the first crossing of a stored series through ``limit``, whether it occurs, and the series' stored time axis.

    The stored axis is every regular state time, then the exact stop time when one is stored, and the crossing is
    :func:`first_crossing` on that axis: a series reaches the limit at its first crossing, also when it lies above the
    limit again afterwards.

    Parameters
    ----------
    regular_times_h : array_like
        One-dimensional regular state times in hours, at least one.
    exact_stop_h : float or None
        Stored exact stop time in hours, after the last regular time, or ``None`` when no exact stop is stored.
    values : array_like
        Finite series values on the stored axis: one per regular time, then one at the exact stop.
    limit : float
        Finite limit the series must reach from above.

    Returns
    -------
    tuple of (float or None, bool, numpy.ndarray)
        The :func:`first_crossing` result on the stored axis, followed by that axis in hours as float64.

    Raises
    ------
    ValueError
        If the regular times are not one-dimensional, or :func:`first_crossing` refuses the axis and the values, an exact
        stop that does not lie after the last regular time included.

    """
    times = np.asarray(regular_times_h, dtype=np.float64)
    axis = times if exact_stop_h is None else np.concatenate((times, np.asarray([exact_stop_h], dtype=np.float64)))
    return (*first_crossing(axis, values, limit), axis)


def step_stride(step_h: float, interval_h: float) -> int:
    """
    Return how many stored intervals one model step spans.

    Raises
    ------
    ValueError
        If the stored interval is shorter than one minute, the step is longer than a year, or the step is not a
        positive whole multiple of the interval within half of :data:`TIME_TOLERANCE_H`, the share of the stored
        clock's error budget left to the model step.

    """
    interval = _stored_interval(interval_h)
    step = positive_hours(step_h, label="model step")
    if step > _MAX_MODEL_STEP_H:
        message = f"model step of {step} h is longer than the maximum of one year ({_MAX_MODEL_STEP_H} h)."
        raise ValueError(message)
    stride = round(step / interval)
    if abs(stride * interval - step) > _MODEL_STEP_DEVIATION_H:
        message = f"model step of {step} h is not a whole multiple of the stored interval {interval} h."
        raise ValueError(message)
    if stride < 1:
        message = f"model step of {step_h} h is shorter than the stored interval {interval} h."
        raise ValueError(message)
    return stride


@dataclass(frozen=True, slots=True)
class RegularClock:
    """
    Describe one regular stored time axis ``t_k = k * interval_h`` for ``k < count``.

    Parameters
    ----------
    interval_h : float
        Positive stored interval in hours.
    count : int
        Number of stored regular states, at least one.

    """

    interval_h: float
    count: int

    def __post_init__(self) -> None:
        """Reject a non-positive interval or an empty axis."""
        object.__setattr__(self, "interval_h", _stored_interval(self.interval_h))
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 1:
            message = f"A regular clock needs an integer count >= 1, got {self.count!r}."
            raise ValueError(message)

    @classmethod
    def from_times_at(cls, times_h: Any, interval_h: float) -> RegularClock:
        """
        Admit stored regular times on a known interval, a single time at zero included.

        Raises
        ------
        ValueError
            If the interval is shorter than one minute, or the times are not a finite one-dimensional axis
            of at least one value starting at zero whose every value lies within an eighth of
            :data:`TIME_TOLERANCE_H` of ``k * interval_h``, so that every derived step agrees with its
            nominal value and with every other step at its stride.

        """
        interval = _stored_interval(interval_h)
        times = np.asarray(times_h, dtype=np.float64)
        if times.ndim != 1 or times.size < 1 or not np.isfinite(times).all():
            message = "Regular times must be a finite one-dimensional axis of at least one value."
            raise ValueError(message)
        if times[0] != 0.0:
            message = f"Regular times must start at t=0 h, got {times[0]} h."
            raise ValueError(message)
        expected = np.arange(times.size, dtype=np.float64) * interval
        if not np.all(np.diff(times) > 0.0) or not np.all(np.abs(times - expected) <= _STORED_TIME_DEVIATION_H):
            message = f"Stored times are not regular at the interval {interval} h."
            raise ValueError(message)
        return cls(interval_h=interval, count=int(times.size))

    @property
    def extent_h(self) -> float:
        """Return the time of the last regular state."""
        return (self.count - 1) * self.interval_h

    def times(self) -> np.ndarray:
        """Return the regular times in hours as float64."""
        return np.arange(self.count, dtype=np.float64) * self.interval_h

    def stride(self, step_h: float) -> int:
        """Return the stride of one model step on this clock; see :func:`step_stride`."""
        return step_stride(step_h, self.interval_h)

    def pair_starts(self, step_h: float) -> np.ndarray:
        """
        Return every start index ``i`` whose pair ``(i, i + stride)`` lies on this clock.

        Returns
        -------
        numpy.ndarray
            Ascending int64 starts, empty when the step exceeds the clock's extent.

        """
        stride = self.stride(step_h)
        return np.arange(max(self.count - stride, 0), dtype=np.int64)

    def chains(self, step_h: float) -> tuple[np.ndarray, ...]:
        """
        Return the state indices of every chain of one model step, ordered by offset.

        Chain ``o`` holds ``o, o + stride, o + 2 * stride, ...`` for ``o < stride``; only
        chains with at least one transition are returned, so their consecutive pairs are
        exactly the pairs of :meth:`pair_starts`.

        Returns
        -------
        tuple of numpy.ndarray
            Ascending int64 state indices per chain; the first chain starts at ``t = 0``.

        """
        stride = self.stride(step_h)
        offsets = range(min(stride, max(self.count - stride, 0)))
        return tuple(np.arange(offset, self.count, stride, dtype=np.int64) for offset in offsets)


@dataclass(frozen=True, slots=True, eq=False)
class PiecewiseLinearSchedule:
    """
    Hold one piecewise-linear schedule through its nodes.

    Parameters
    ----------
    times_h : array_like
        Strictly increasing finite node times in hours, at least two.
    values : array_like
        Finite node values of shape ``(len(times_h), channels)``.

    Notes
    -----
    Both arrays are copied to read-only float64 arrays.

    """

    times_h: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        """Copy and validate the node arrays."""
        times = np.array(self.times_h, dtype=np.float64)
        values = np.array(self.values, dtype=np.float64)
        if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all():  # noqa: PLR2004 -- a line needs two nodes
            message = "Schedule node times must be a finite one-dimensional axis of at least two values."
            raise ValueError(message)
        if not np.all(np.diff(times) > 0.0):
            message = "Schedule node times must increase strictly."
            raise ValueError(message)
        if values.ndim != 2 or values.shape[0] != times.size or values.shape[1] < 1 or not np.isfinite(values).all():  # noqa: PLR2004 -- nodes by channels
            message = f"Schedule values must be finite with shape ({times.size}, channels), got {values.shape}."
            raise ValueError(message)
        times.flags.writeable = False
        values.flags.writeable = False
        object.__setattr__(self, "times_h", times)
        object.__setattr__(self, "values", values)

    def _support(self, t_h: Any, *, label: str) -> np.ndarray:
        """Return finite query times inside the node support, clipped onto it within tolerance."""
        times = np.asarray(t_h, dtype=np.float64)
        if not np.isfinite(times).all():
            message = f"{label} must be finite."
            raise ValueError(message)
        start, stop = float(self.times_h[0]), float(self.times_h[-1])
        if np.any(times < start - TIME_TOLERANCE_H) or np.any(times > stop + TIME_TOLERANCE_H):
            message = f"{label} must lie inside the schedule support [{start}, {stop}] h."
            raise ValueError(message)
        return np.clip(times, start, stop)

    def at(self, t_h: Any) -> np.ndarray:
        """
        Return the schedule values at the given times.

        Returns
        -------
        numpy.ndarray
            Shape ``(*t_h.shape, channels)``.

        Raises
        ------
        ValueError
            If a time is not finite or lies outside the node support.

        """
        times = self._support(t_h, label="Schedule query times")
        flat = times.reshape(-1)
        columns = [np.interp(flat, self.times_h, self.values[:, channel]) for channel in range(self.values.shape[1])]
        return np.stack(columns, axis=-1).reshape(*times.shape, self.values.shape[1])

    def _integral(self, times: np.ndarray) -> np.ndarray:
        """Return the exact integral from the first node to each time, shape ``(*times.shape, channels)``."""
        widths = np.diff(self.times_h)[:, None]
        node_integrals = np.concatenate(
            (np.zeros((1, self.values.shape[1])), np.cumsum(0.5 * widths * (self.values[:-1] + self.values[1:]), axis=0)),
            axis=0,
        )
        flat = times.reshape(-1)
        segment = np.clip(np.searchsorted(self.times_h, flat, side="right") - 1, 0, self.times_h.size - 2)
        left = self.times_h[segment][:, None]
        partial = (flat[:, None] - left) * 0.5 * (self.values[segment] + self.at(flat))
        return (node_integrals[segment] + partial).reshape(*times.shape, self.values.shape[1])

    def mean(self, t0_h: Any, t1_h: Any) -> np.ndarray:
        """
        Return the exact mean of the schedule over each interval ``[t0, t1]``.

        Returns
        -------
        numpy.ndarray
            Shape ``(*broadcast(t0_h, t1_h).shape, channels)``.

        Raises
        ------
        ValueError
            If a bound is not finite, lies outside the node support, or an interval does not end
            after its start.

        """
        start, stop = np.broadcast_arrays(
            self._support(t0_h, label="Schedule interval starts"),
            self._support(t1_h, label="Schedule interval ends"),
        )
        if not np.all(stop > start):
            message = "Every schedule interval must end after its start."
            raise ValueError(message)
        return (self._integral(stop) - self._integral(start)) / (stop - start)[..., None]
