"""Define and serialize the Dataset-owned transient drying sample-data contract.

Responsibilities:
  - Select Dataset-owned conditioning fields from Generation storage descriptors
  - Declare ordered state, temporal, boundary, scalar, next-state, inlet-schedule, and archive fields
  - Validate explicit sampling specifications in physical hours and convert them per model step
  - Own the rollout-window placement shared by Dataset items and trajectory windows
  - Own the step-independent stored case handed from storage readers to the runtime
  - Own the step boundary rows derived from a case's piecewise-linear inlet schedule
  - Build a stored case's completion record on its stored axis, the one builder of the Dataset build and the field tests
  - Admit a case's completion record with the one validator the Dataset build, Evaluation, EDA and the field tests share
  - Serialize and digest the exact persisted transient sample contract, its completion semantics included
  - Name the republication guidance every Dataset admission path gives a Dataset of another schema or contract

Design principles:
  - Generation owns canonical HDF5 source names and physical units
  - Dataset owns model-facing channel selection; its items carry the stored next states as reference
  - HDF5 regular-time coordinates, not copied index values, own physical time
  - Durations are hours; step counts exist only after a model step is chosen
  - A case's time to target is the first linear crossing of its own stored f_wet_dm series, and it stays reached when it
    becomes wet again afterwards; a record that contradicts its series is refused, never repaired

This module does NOT:
  - Register a transient learning task, choose the model's output representation, or build transient tensors
  - Validate HDF5 payloads, normalize time, choose model steps, or execute model rollouts

Notes:
  Step boundary row:
    For a pair ``(t_n, t_n+1)`` the row holds the inlet temperature and humidity ratio at both
    endpoints, the ambient temperature, and the exact mean of both inlet primitives over the
    step, all evaluated on the case's stored schedule nodes; the startup ramp is part of that
    schedule, so no separate support row exists.

"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any, Final, Literal, TypeAlias, cast

import numpy as np

from src import domain, generation

TransientSampleMode: TypeAlias = Literal["one_step_transition", "rollout_window", "trajectory"]  # noqa: UP040 -- public runtime aliases must remain their concrete typing or class objects

TRANSIENT_PROFILE_ID: Final = "transient_drying"
TRANSIENT_VIEW_ID: Final = "transient_drying"
TRANSIENT_SAMPLE_MODES: Final[tuple[TransientSampleMode, ...]] = (
    "one_step_transition",
    "rollout_window",
    "trajectory",
)
# Column order of the stored schedule values after its time column; boundary rows read them by name.
INLET_SCHEDULE_PRIMITIVES: Final = ("T_in_bc", "omega_in_bc")
# What every Dataset admission path tells the owner of a Dataset published under another schema or contract.
REPUBLISH_GUIDANCE: Final = "republish the Dataset from its admitted Sources."
_MINIMUM_ROLLOUT_CALLS: Final = 2


def _require_window_integers(**values: tuple[int, int]) -> None:
    """Reject a window count, length, stride, or offset that is not an integer at its minimum."""
    for label, (value, minimum) in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            message = f"{label} must be an integer >= {minimum}."
            raise ValueError(message)


def rollout_windows(transition_count: int, *, rollout_length: int, window_stride: int, window_offset: int) -> tuple[tuple[int, int], ...]:
    """
    Return the ``(start, length)`` of every rollout window of one chain, the last aligned to its end.

    Windows of ``rollout_length`` calls start at ``window_offset + k * window_stride``. When these
    stop short of the final transition, one more window ending exactly at the chain end is added,
    so every chain's last transitions are covered; it overlaps its predecessor and counts those
    transitions twice. A chain with no placed window, such as one shorter than ``rollout_length``,
    forms one window over its last ``min(rollout_length, count)`` transitions, so every chain
    keeps at least one window. All values are counts of model calls on one chain.

    Raises
    ------
    ValueError
        If a count, length, stride, or offset is not a valid integer.

    """
    _require_window_integers(
        transition_count=(transition_count, 1),
        rollout_length=(rollout_length, 1),
        window_stride=(window_stride, 1),
        window_offset=(window_offset, 0),
    )
    final_start = transition_count - rollout_length
    windows = [(start, rollout_length) for start in range(window_offset, final_start + 1, window_stride)]
    if not windows or windows[-1][0] < final_start:
        windows.append((max(0, final_start), min(rollout_length, transition_count)))
    return tuple(windows)


def consecutive_windows(transition_count: int, *, window: int) -> tuple[tuple[int, int], ...]:
    """
    Return the ``(start, length)`` of consecutive non-overlapping windows from the chain start.

    The last window is a shorter rest window when ``window`` does not divide the
    chain, so every transition lies in exactly one window and a chain
    shorter than ``window`` forms one window.

    Raises
    ------
    ValueError
        If the count or window length is not a positive integer.

    """
    _require_window_integers(transition_count=(transition_count, 1), window=(window, 1))
    return tuple((start, min(window, transition_count - start)) for start in range(0, transition_count, window))


@dataclass(frozen=True, slots=True)
class DataField:
    """Describe one ordered logical Dataset field and its physical unit."""

    name: str
    unit: str


@dataclass(frozen=True, slots=True)
class TransientTemporalContract:
    """Describe authoritative regular-time coordinates at the sample boundary."""

    fields: tuple[DataField, ...]
    tensor_dtype: str
    stored_clock: str
    model_step_source: str
    authoritative_source: str
    configured_horizon_source: str
    exact_stop_usage: str

    @property
    def unit(self) -> str:
        """Return the shared unit of every temporal field."""
        units = {field.unit for field in self.fields}
        if len(units) != 1:
            message = "Transient temporal fields must share one physical unit."
            raise RuntimeError(message)
        return next(iter(units))


def _optional_hours(value: object, *, label: str, minimum_exclusive: bool) -> float | None:
    """Return one optional finite duration in hours, positive or non-negative as requested."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        message = f"{label} must be a finite duration in hours, got {value!r}."
        raise ValueError(message)
    hours = float(value)
    if hours < 0.0 or (minimum_exclusive and hours == 0.0):
        bound = "positive" if minimum_exclusive else "non-negative"
        message = f"{label} must be a {bound} duration in hours, got {value!r}."
        raise ValueError(message)
    return hours


@dataclass(frozen=True, slots=True)
class TransientWindowCounts:
    """Hold the model-call counts of one sampling at one model step."""

    rollout_length: int | None
    window_stride: int | None
    window_offset: int | None


@dataclass(frozen=True, slots=True)
class TransientSamplingSpec:
    """
    Select one explicit deterministic transient sample materialization in physical hours.

    ``one_step_transition`` yields single pairs. ``rollout_window`` yields windows of
    ``rollout_length_h`` placed by :func:`rollout_windows` along each chain, one shorter
    window for a chain below that length. ``trajectory`` yields each complete chain as one
    item. Its optional ``rollout_length_h`` is the length of the windows a recurrent trainer
    cuts from it; evaluation of whole trajectories sets none. Every duration is converted to
    model calls with :meth:`counts` for one model step, which must divide it.
    """

    mode: TransientSampleMode
    rollout_length_h: float | None = None
    window_stride_h: float | None = None
    window_offset_h: float | None = None

    def __post_init__(self) -> None:
        """Reject implicit, irrelevant, or invalid window settings."""
        if self.mode not in TRANSIENT_SAMPLE_MODES:
            available = ", ".join(TRANSIENT_SAMPLE_MODES)
            message = f"Unknown transient sample mode {self.mode!r}. Available modes: {available}."
            raise ValueError(message)
        window_values = (self.rollout_length_h, self.window_stride_h, self.window_offset_h)
        if self.mode == "one_step_transition":
            if any(value is not None for value in window_values):
                message = "one_step_transition does not accept rollout window settings."
                raise ValueError(message)
            return
        if self.mode == "trajectory":
            if self.window_stride_h is not None or self.window_offset_h is not None:
                message = "trajectory sampling places its windows itself and accepts only rollout_length_h."
                raise ValueError(message)
            object.__setattr__(self, "rollout_length_h", _optional_hours(self.rollout_length_h, label="rollout_length_h", minimum_exclusive=True))
            return
        if any(value is None for value in window_values):
            message = "rollout_window requires rollout_length_h, window_stride_h and window_offset_h."
            raise ValueError(message)
        object.__setattr__(self, "rollout_length_h", _optional_hours(self.rollout_length_h, label="rollout_length_h", minimum_exclusive=True))
        object.__setattr__(self, "window_stride_h", _optional_hours(self.window_stride_h, label="window_stride_h", minimum_exclusive=True))
        object.__setattr__(self, "window_offset_h", _optional_hours(self.window_offset_h, label="window_offset_h", minimum_exclusive=False))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> TransientSamplingSpec:
        """Resolve one exact config mapping without sampling defaults."""
        if not isinstance(value, Mapping):
            message = "Transient sampling configuration must be a mapping."
            raise TypeError(message)
        mode = value.get("mode")
        if mode not in TRANSIENT_SAMPLE_MODES:
            available = ", ".join(TRANSIENT_SAMPLE_MODES)
            message = f"Unknown transient sample mode {mode!r}. Available modes: {available}."
            raise ValueError(message)
        admitted = (
            ({"mode"},)
            if mode == "one_step_transition"
            else ({"mode"}, {"mode", "rollout_length_h"})
            if mode == "trajectory"
            else ({"mode", "rollout_length_h", "window_stride_h", "window_offset_h"},)
        )
        if set(value) not in admitted:
            message = f"Transient sampling keys must be exactly one of {[sorted(keys) for keys in admitted]} for mode {mode!r}."
            raise ValueError(message)
        return cls(
            mode=cast("TransientSampleMode", mode),
            rollout_length_h=value.get("rollout_length_h"),
            window_stride_h=value.get("window_stride_h"),
            window_offset_h=value.get("window_offset_h"),
        )

    def counts(self, step_h: float) -> TransientWindowCounts:
        """
        Return the model-call counts of this sampling at one model step.

        Raises
        ------
        ValueError
            If a duration is not a whole multiple of ``step_h`` or a rollout length covers
            fewer than two model calls.

        """
        domain.time_axis.positive_hours(step_h, label="model step")
        rollout = None if self.rollout_length_h is None else domain.time_axis.steps_in(self.rollout_length_h, step_h, label="rollout_length_h")
        if rollout is not None and rollout < _MINIMUM_ROLLOUT_CALLS:
            message = f"rollout_length_h of {self.rollout_length_h} h covers fewer than two model steps of {step_h} h."
            raise ValueError(message)
        stride = None if self.window_stride_h is None else domain.time_axis.steps_in(self.window_stride_h, step_h, label="window_stride_h")
        if stride is not None and stride < 1:
            message = f"window_stride_h of {self.window_stride_h} h is shorter than the model step {step_h} h."
            raise ValueError(message)
        offset = None if self.window_offset_h is None else domain.time_axis.steps_in(self.window_offset_h, step_h, label="window_offset_h")
        return TransientWindowCounts(rollout_length=rollout, window_stride=stride, window_offset=offset)

    def windows(self, transition_count: int, step_h: float) -> tuple[tuple[int, int], ...]:
        """Return the end-aligned ``(start, length)`` windows this sampling places in one chain at one step."""
        counts = self.counts(step_h)
        if counts.rollout_length is None:
            message = "One-step and whole-trajectory sampling place no rollout windows."
            raise ValueError(message)
        stride = counts.rollout_length if counts.window_stride is None else counts.window_stride
        offset = 0 if counts.window_offset is None else counts.window_offset
        return rollout_windows(transition_count, rollout_length=counts.rollout_length, window_stride=stride, window_offset=offset)

    def as_dict(self) -> dict[str, Any]:
        """Serialize the exact explicit sampling choice."""
        payload: dict[str, Any] = {"mode": self.mode}
        if self.mode == "trajectory" and self.rollout_length_h is not None:
            payload["rollout_length_h"] = self.rollout_length_h
        if self.mode == "rollout_window":
            payload.update(
                {
                    "rollout_length_h": self.rollout_length_h,
                    "window_stride_h": self.window_stride_h,
                    "window_offset_h": self.window_offset_h,
                }
            )
        return payload


# Every loader evaluates whole trajectories; split admission binds persisted evaluation sampling to this one value.
EVALUATION_SAMPLING: Final = TransientSamplingSpec(mode="trajectory")


@dataclass(frozen=True, slots=True)
class TransientStepContract:
    """Describe the transient operator sample contract on a regular stored clock."""

    dynamic_state: tuple[DataField, ...]
    static_spatial_conditioning: tuple[DataField, ...]
    step_boundary_conditioning: tuple[DataField, ...]
    inlet_schedule: tuple[DataField, ...]
    boundary_interval_interpolation: str
    boundary_interval_representation: str
    scalar_conditioning: tuple[DataField, ...]
    temporal: TransientTemporalContract
    archived_ablation_fields: tuple[DataField, ...]
    sampling_modes: tuple[TransientSampleMode, ...]
    tensor_dtype: str
    canonical_storage_representation: str
    material_family_usage: str

    @property
    def time_unit(self) -> str:
        """Return the authoritative temporal unit."""
        return self.temporal.unit


_SOURCE_PROFILE: Final = generation.contracts.get_profile_contract(TRANSIENT_PROFILE_ID)


def _source_field(name: str) -> DataField:
    """Return one Dataset descriptor derived from the Generation source schema."""
    source = _SOURCE_PROFILE.field(name)
    return DataField(source.name, source.unit)


def _scheduled_field(source_name: str, endpoint: str) -> DataField:
    """Return one step field derived from a Generation schedule field."""
    source = _SOURCE_PROFILE.field(source_name)
    return DataField(f"{source.name}_{endpoint}", source.unit)


_TIME_UNIT: Final = _SOURCE_PROFILE.field("t").unit
TRANSIENT_STEP_CONTRACT: Final = TransientStepContract(
    dynamic_state=tuple(DataField(field.name, field.unit) for field in _SOURCE_PROFILE.transient_fields),
    static_spatial_conditioning=tuple(
        _source_field(name)
        for name in (
            "x",
            "y",
            "u",
            "v",
            "p",
            "eps_bed",
            "rho_bu_dry",
        )
    ),
    step_boundary_conditioning=(
        _scheduled_field("T_in_bc", "t_n"),
        _scheduled_field("T_in_bc", "t_n_plus_1"),
        _scheduled_field("omega_in_bc", "t_n"),
        _scheduled_field("omega_in_bc", "t_n_plus_1"),
        _source_field("T_amb"),
        _scheduled_field("T_in_bc", "step_mean"),
        _scheduled_field("omega_in_bc", "step_mean"),
    ),
    inlet_schedule=(
        DataField("t", _TIME_UNIT),
        *(_source_field(name) for name in INLET_SCHEDULE_PRIMITIVES),
    ),
    boundary_interval_interpolation="linear_between_inlet_schedule_nodes",
    boundary_interval_representation="endpoints_and_exact_step_mean_of_piecewise_linear_inlet_schedule",
    scalar_conditioning=tuple(
        _source_field(name)
        for name in (
            "r_surf_0",
            "r_int_surf",
            "f_surf",
            "A_osw",
            "B_osw",
            "C_osw",
            "k_gr",
            "cp_gr_dry",
        )
    ),
    temporal=TransientTemporalContract(
        fields=(
            DataField("t_n", _TIME_UNIT),
            DataField("t_n_plus_1", _TIME_UNIT),
            DataField("dt", _TIME_UNIT),
        ),
        tensor_dtype="float32",
        stored_clock="regular_from_zero_at_the_dataset_stored_interval",
        model_step_source="run_time_steps_h_whole_multiples_of_the_stored_interval",
        authoritative_source="canonical_hdf5_regular_time_axis",
        configured_horizon_source="generation_scientific_config.time.stop",
        exact_stop_usage="diagnostic_only_no_training_transition_or_rollout",
    ),
    archived_ablation_fields=tuple(
        _source_field(name)
        for name in (
            "Kxx",
            "Kxy",
            "Kyy",
            "p_in_bc",
            "X_0_db_field",
        )
    ),
    sampling_modes=TRANSIENT_SAMPLE_MODES,
    tensor_dtype="float32",
    canonical_storage_representation="absolute_physical_states",
    material_family_usage="metadata_only",
)


@dataclass(frozen=True, slots=True, eq=False)
class StoredTransientCase:
    """
    Hold one admitted stored transient case independent of any model step.

    This is the hand-over from Dataset storage readers (canonical HDF5 or PT shards) to the
    runtime, scaling, evaluation, and diagnostics; pairs, chains, and boundary rows are
    derived from it with :mod:`src.domain.domain_time_axis` and :func:`boundary_rows`.

    Parameters
    ----------
    package_case_id : str
        Dataset package case identifier.
    states : numpy.ndarray
        Regular states, float32 ``(S, len(dynamic_state), Y, X)`` in contract order.
    state_time : numpy.ndarray
        Float64 ``(S,)`` regular times in hours, a regular clock starting at zero, ``S >= 1``.
    stored_interval_h : float
        The Dataset's stored interval in hours; it defines the clock also for a single state.
    static : numpy.ndarray
        Float32 ``(len(static_spatial_conditioning), Y, X)``.
    scalars : numpy.ndarray
        Float32 ``(len(scalar_conditioning),)``.
    T_amb : float
        Finite ambient temperature in kelvin.
    schedule : domain.time_axis.PiecewiseLinearSchedule
        Inlet schedule nodes with value columns :data:`INLET_SCHEDULE_PRIMITIVES`, covering
        every stored time and the exact stop.
    exact_stop_time : float or None
        Irregular stop time in hours strictly after the last stored regular time, or ``None``.
    exact_stop_state : numpy.ndarray or None
        Float32 ``(len(dynamic_state), Y, X)`` state at the exact stop, present exactly when
        ``exact_stop_time`` is.

    Raises
    ------
    ValueError
        If any array has the wrong dtype, shape, or non-finite values, the times are not a
        regular clock from zero, the schedule does not cover them, or the exact stop is
        inconsistent.

    """

    package_case_id: str
    states: np.ndarray
    state_time: np.ndarray
    stored_interval_h: float
    static: np.ndarray
    scalars: np.ndarray
    T_amb: float
    schedule: domain.time_axis.PiecewiseLinearSchedule
    exact_stop_time: float | None
    exact_stop_state: np.ndarray | None

    def __post_init__(self) -> None:
        """Validate one stored case against the contract field groups."""
        contract = TRANSIENT_STEP_CONTRACT
        state_count = len(contract.dynamic_state)
        label = f"Stored transient case {self.package_case_id!r}"
        if not isinstance(self.package_case_id, str) or not self.package_case_id:
            message = "Stored transient case needs a non-empty package case id."
            raise ValueError(message)
        arrays = {
            "states": (self.states, np.float32, 4),
            "state_time": (self.state_time, np.float64, 1),
            "static": (self.static, np.float32, 3),
            "scalars": (self.scalars, np.float32, 1),
        }
        for name, (value, dtype, ndim) in arrays.items():
            if not isinstance(value, np.ndarray) or value.dtype != dtype or value.ndim != ndim or not np.isfinite(value).all():
                message = f"{label}: {name} must be a finite {np.dtype(dtype).name} array with {ndim} dimensions."
                raise ValueError(message)
        spatial = self.states.shape[2:]
        if (
            min(spatial) < 1
            or self.states.shape[1] != state_count
            or self.state_time.shape != (self.states.shape[0],)
            or self.static.shape != (len(contract.static_spatial_conditioning), *spatial)
            or self.scalars.shape != (len(contract.scalar_conditioning),)
        ):
            message = f"{label}: array shapes disagree with the contract field groups or the state count."
            raise ValueError(message)
        domain.time_axis.RegularClock.from_times_at(self.state_time, self.stored_interval_h)
        if isinstance(self.T_amb, bool) or not isinstance(self.T_amb, Real) or not math.isfinite(float(self.T_amb)):
            message = f"{label}: T_amb must be one finite temperature."
            raise ValueError(message)
        if not isinstance(self.schedule, domain.time_axis.PiecewiseLinearSchedule) or self.schedule.values.shape[1] != len(INLET_SCHEDULE_PRIMITIVES):
            message = f"{label}: schedule must hold the value columns {list(INLET_SCHEDULE_PRIMITIVES)}."
            raise ValueError(message)
        if (self.exact_stop_time is None) != (self.exact_stop_state is None):
            message = f"{label}: exact-stop time and state must be present together."
            raise ValueError(message)
        last_time = float(self.state_time[-1])
        if self.exact_stop_time is not None:
            if isinstance(self.exact_stop_time, bool) or not isinstance(self.exact_stop_time, Real) or not math.isfinite(float(self.exact_stop_time)):
                message = f"{label}: the exact-stop time must be one finite number of hours."
                raise ValueError(message)
            stop_state = self.exact_stop_state
            if (
                float(self.exact_stop_time) <= last_time
                or not isinstance(stop_state, np.ndarray)
                or stop_state.dtype != np.float32
                or stop_state.shape != self.states.shape[1:]
                or not np.isfinite(stop_state).all()
            ):
                message = f"{label}: the exact stop must follow the last stored time with one finite float32 state."
                raise ValueError(message)
            last_time = float(self.exact_stop_time)
        # The same support rule as schedule queries: every needed time within the tolerance of the nodes.
        tolerance = domain.time_axis.TIME_TOLERANCE_H
        if self.schedule.times_h[0] > float(self.state_time[0]) + tolerance or self.schedule.times_h[-1] < last_time - tolerance:
            message = f"{label}: the inlet schedule does not cover 0 to {last_time} h."
            raise ValueError(message)

    @property
    def clock(self) -> domain.time_axis.RegularClock:
        """Return the regular stored clock of this case."""
        return domain.time_axis.RegularClock.from_times_at(self.state_time, self.stored_interval_h)


def boundary_rows(schedule: domain.time_axis.PiecewiseLinearSchedule, t_n_h: Any, t_next_h: Any, *, T_amb: float) -> np.ndarray:
    """
    Return the step boundary rows of pairs on one case's inlet schedule.

    Parameters
    ----------
    schedule : domain.time_axis.PiecewiseLinearSchedule
        The case's stored inlet schedule with value columns :data:`INLET_SCHEDULE_PRIMITIVES`.
    t_n_h, t_next_h : array_like
        Start and end times of the pairs in hours, broadcast against each other.
    T_amb : float
        The case's finite ambient temperature in kelvin.

    Returns
    -------
    numpy.ndarray
        Float64 rows of shape ``(*broadcast_shape, 7)`` in the order of
        ``TRANSIENT_STEP_CONTRACT.step_boundary_conditioning``.

    Raises
    ------
    ValueError
        If the schedule does not hold exactly the two inlet primitives, an interval lies outside
        its support or is empty, or ``T_amb`` is not finite.

    """
    if not isinstance(schedule, domain.time_axis.PiecewiseLinearSchedule) or schedule.values.shape[1] != len(INLET_SCHEDULE_PRIMITIVES):
        message = f"Boundary rows need one schedule with the value columns {list(INLET_SCHEDULE_PRIMITIVES)}."
        raise ValueError(message)
    if isinstance(T_amb, bool) or not isinstance(T_amb, Real) or not math.isfinite(float(T_amb)):
        message = f"T_amb must be one finite temperature, got {T_amb!r}."
        raise ValueError(message)
    start, end = np.broadcast_arrays(np.asarray(t_n_h, dtype=np.float64), np.asarray(t_next_h, dtype=np.float64))
    at_start = schedule.at(start)
    at_end = schedule.at(end)
    mean = schedule.mean(start, end)
    columns: dict[str, np.ndarray] = {"T_amb": np.full(start.shape, float(T_amb))}
    for position, name in enumerate(INLET_SCHEDULE_PRIMITIVES):
        columns[f"{name}_t_n"] = at_start[..., position]
        columns[f"{name}_t_n_plus_1"] = at_end[..., position]
        columns[f"{name}_step_mean"] = mean[..., position]
    return np.stack([columns[field.name] for field in TRANSIENT_STEP_CONTRACT.step_boundary_conditioning], axis=-1)


# The completion record of one case: Generation-owned target evidence, its moisture context left out.
_COMPLETION_RECORD_FIELDS: Final = frozenset(
    {
        "physical_duration_hours",
        "time_to_target_hours",
        "target_reached",
        "right_censored",
        "stop_offset_hours",
        "wet_fraction_series",
        "final_wet_fraction",
        "target_wet_fraction_limit",
        "physical_duration_availability",
        "target_wet_fraction_limit_availability",
    }
)
# The record stores the crossing and its stop offset as computed, so they agree to roundoff.
_RECORD_ATOL_H: Final = 1.0e-12


@dataclass(frozen=True, slots=True, eq=False)
class TransientCompletionRecord:
    """
    Hold one admitted completion record: the solver stop, the time to target, and the stored wet-fraction series.

    The series holds every regular state's time and then the exact stop when one is stored; both arrays are read-only
    float64 copies.
    """

    physical_duration_hours: float
    time_to_target_hours: float | None
    target_reached: bool
    final_wet_fraction: float
    target_wet_fraction_limit: float
    series_time_hours: np.ndarray
    series_f_wet_dm: np.ndarray

    @property
    def right_censored(self) -> bool:
        """Return whether the case stopped before reaching the target."""
        return not self.target_reached


def _completion_scalar(value: Any, *, label: str, unit_interval: bool = False) -> float:
    """Return one finite non-negative completion scalar, a fraction at most one up to Generation's FRACTION_ROUNDOFF."""
    if isinstance(value, bool) or not isinstance(value, Real):
        message = f"Completion record {label} must be a real scalar."
        raise TypeError(message)
    result = float(value)
    # Generation owns the roundoff bound and refuses to publish a final wet fraction outside [0, 1 + FRACTION_ROUNDOFF].
    if not math.isfinite(result) or result < 0.0 or (unit_interval and result > 1.0 + generation.publication.storage.FRACTION_ROUNDOFF):
        message = f"Completion record {label} is outside its physical range."
        raise ValueError(message)
    return result


def admit_completion_record(value: Mapping[str, Any]) -> TransientCompletionRecord:
    """
    Admit one completion record whose time to target is the first crossing of its own stored series.

    The time to target is ``domain.time_axis.first_crossing`` of the stored ``f_wet_dm`` through the limit, at most the
    stop, which exceeds it by the stop offset; the series ends at the stop, and its last sample equals the final wet
    fraction within Generation's Final-Status consistency tolerance (relative 1e-6, absolute 1e-9). A case is reached at
    its first crossing, so a reached record may end above the limit after becoming wet again; a right-censored one must
    end above it.

    Raises
    ------
    TypeError
        If a scalar is not real or the reached and right-censored states are not complementary booleans.
    ValueError
        If the fields differ from the record contract, an availability is not ``available``, a value lies outside its
        physical range, the time to target, stop offset, reached state or final wet fraction contradict the series, or a
        right-censored record ends at or below the limit.

    """
    if not isinstance(value, Mapping) or set(value) != _COMPLETION_RECORD_FIELDS:
        message = "Completion fields do not match the Dataset completion-record contract."
        raise ValueError(message)
    if value["physical_duration_availability"] != "available" or value["target_wet_fraction_limit_availability"] != "available":
        message = "A completion record requires available duration and target-limit evidence."
        raise ValueError(message)
    duration = _completion_scalar(value["physical_duration_hours"], label="physical_duration_hours")
    final_fraction = _completion_scalar(value["final_wet_fraction"], label="final_wet_fraction", unit_interval=True)
    limit = _completion_scalar(value["target_wet_fraction_limit"], label="target_wet_fraction_limit", unit_interval=True)
    if not 0.0 < limit < 1.0:
        message = "Completion record target_wet_fraction_limit must lie strictly inside (0, 1)."
        raise ValueError(message)
    reached, censored = value["target_reached"], value["right_censored"]
    if not isinstance(reached, bool) or not isinstance(censored, bool) or reached is censored:
        message = "Completion record reached and right-censored states must be complementary booleans."
        raise TypeError(message)
    raw_time, raw_offset = value["time_to_target_hours"], value["stop_offset_hours"]
    target_time = None
    if reached:
        target_time = _completion_scalar(raw_time, label="time_to_target_hours")
        offset = _completion_scalar(raw_offset, label="stop_offset_hours")
        after_stop = target_time > duration + domain.time_axis.TIME_TOLERANCE_H
        if after_stop or not math.isclose(offset, duration - target_time, rel_tol=0.0, abs_tol=_RECORD_ATOL_H):
            message = "Completion record time to target must lie at or before the physical duration, which exceeds it by the stop offset."
            raise ValueError(message)
    elif raw_time is not None or raw_offset is not None:
        message = "A right-censored completion record must not fabricate a time to target or stop offset."
        raise ValueError(message)
    series = value["wet_fraction_series"]
    if not isinstance(series, Mapping) or set(series) != {"time_hours", "f_wet_dm"}:
        message = "Completion record must carry its stored wet-fraction series as time_hours and f_wet_dm."
        raise ValueError(message)
    crossing, series_reached = domain.time_axis.first_crossing(series["time_hours"], series["f_wet_dm"], limit)
    times = np.array(series["time_hours"], dtype=np.float64)
    fractions = np.array(series["f_wet_dm"], dtype=np.float64)
    if (
        abs(float(times[-1]) - duration) > domain.time_axis.TIME_TOLERANCE_H
        or series_reached is not reached
        or (crossing is not None and target_time is not None and not math.isclose(crossing, target_time, rel_tol=0.0, abs_tol=_RECORD_ATOL_H))
    ):
        message = (
            f"Completion record time to target {target_time} h and stop {duration} h disagree with the first crossing {crossing} h "
            f"of their own stored f_wet_dm series ending at {float(times[-1])} h."
        )
        raise ValueError(message)
    # The final wet fraction and the series are separate COMSOL exports; Generation publishes a case only when they agree
    # within its Final-Status consistency tolerance against the series' last sample, and the record applies the same one.
    publication = generation.publication.storage
    if not np.isclose(final_fraction, fractions[-1], rtol=publication.FINAL_STATUS_CONSISTENCY_RTOL, atol=publication.FINAL_STATUS_CONSISTENCY_ATOL):
        message = (
            f"Completion record final_wet_fraction {final_fraction} disagrees with the last sample {float(fractions[-1])} "
            "of its stored f_wet_dm series."
        )
        raise ValueError(message)
    if not reached and final_fraction <= limit:
        message = "A right-censored completion record must end above its target limit."
        raise ValueError(message)
    times.flags.writeable = False
    fractions.flags.writeable = False
    return TransientCompletionRecord(
        physical_duration_hours=duration,
        time_to_target_hours=target_time,
        target_reached=reached,
        final_wet_fraction=final_fraction,
        target_wet_fraction_limit=limit,
        series_time_hours=times,
        series_f_wet_dm=fractions,
    )


def build_completion_record(
    state_time_hours: np.ndarray,
    exact_stop_hours: float | None,
    f_wet_dm: np.ndarray,
    *,
    limit: float,
    physical_duration_hours: float,
    final_wet_fraction: float,
) -> dict[str, Any]:
    """
    Return the completion record of one stored case, built on its stored axis and admitted by ``admit_completion_record``.

    The series times are every stored regular state's time, then the exact stop when one is stored (never the global
    diagnostic times); ``f_wet_dm`` holds the stored fraction at each of them. The time to target is the series' first
    crossing through ``limit``, and the stop offset is ``physical_duration_hours`` minus it. A record is built only from
    available evidence, so both availabilities are ``available``.

    Raises
    ------
    TypeError, ValueError
        If the series is not one strictly increasing finite axis with one fraction per time, or the validator refuses
        the record.

    """
    time_to_target, reached, series_time = domain.time_axis.stored_series_crossing(state_time_hours, exact_stop_hours, f_wet_dm, limit)
    record = {
        "physical_duration_hours": physical_duration_hours,
        "time_to_target_hours": time_to_target,
        "target_reached": reached,
        "right_censored": not reached,
        "stop_offset_hours": None if time_to_target is None else physical_duration_hours - time_to_target,
        "wet_fraction_series": {"time_hours": series_time, "f_wet_dm": f_wet_dm},
        "final_wet_fraction": final_wet_fraction,
        "target_wet_fraction_limit": limit,
        "physical_duration_availability": "available",
        "target_wet_fraction_limit_availability": "available",
    }
    admit_completion_record(record)
    return record


def transient_contract_payload() -> dict[str, Any]:
    """
    Return the exact persisted transient tensor, temporal and completion contract.

    Its field groups are the tensors of one runtime item: the current ``state``, the
    conditioning, and the stored ``next_state`` (one step) or next-state sequence
    (rollout window) as reference, over the state fields; ``inlet_schedule`` is the
    per-case stored schedule the boundary rows are derived from. ``completion`` names the
    completion record's fields and its time-to-target rule, so the digest of a Dataset
    published under another rule differs.
    """
    contract = TRANSIENT_STEP_CONTRACT
    temporal = contract.temporal
    return {
        "state": [{"name": field.name, "unit": field.unit} for field in contract.dynamic_state],
        "static": [{"name": field.name, "unit": field.unit} for field in contract.static_spatial_conditioning],
        "boundary": [{"name": field.name, "unit": field.unit} for field in contract.step_boundary_conditioning],
        "boundary_interval": {
            "interpolation": contract.boundary_interval_interpolation,
            "representation": contract.boundary_interval_representation,
        },
        "inlet_schedule": {
            "fields": [{"name": field.name, "unit": field.unit} for field in contract.inlet_schedule],
            "dtype": "float64",
            "scope": "per_case_nodes_including_startup_ramp",
        },
        "scalars": [{"name": field.name, "unit": field.unit} for field in contract.scalar_conditioning],
        "time": {
            "fields": [{"name": field.name, "unit": field.unit} for field in temporal.fields],
            "tensor_dtype": temporal.tensor_dtype,
            "stored_clock": temporal.stored_clock,
            "model_step_source": temporal.model_step_source,
            "authoritative_source": temporal.authoritative_source,
            "configured_horizon_source": temporal.configured_horizon_source,
            "exact_stop_usage": temporal.exact_stop_usage,
        },
        "next_state": [{"name": field.name, "unit": field.unit} for field in contract.dynamic_state],
        "sampling": {
            "modes": list(contract.sampling_modes),
            "durations": "hours",
            "origins": "every_stored_regular_state",
            "rollout_reference": "ordered_stored_next_state_sequence",
            "window_boundary": "single_case_single_offset_chain_only",
        },
        "completion": {
            "fields": sorted(_COMPLETION_RECORD_FIELDS),
            "time_to_target": "first_linear_crossing_of_stored_f_wet_dm_through_f_wet_dm_max",
        },
        "tensor_dtype": contract.tensor_dtype,
        "storage": contract.canonical_storage_representation,
        "material_family_usage": contract.material_family_usage,
    }


def transient_contract_digest() -> str:
    """Return the exact path-independent transient Dataset contract digest."""
    payload = {
        "view": TRANSIENT_VIEW_ID,
        "contract": transient_contract_payload(),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
