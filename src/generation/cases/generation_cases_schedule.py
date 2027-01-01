"""Generate the inlet schedule of one case: ambient weather and a heater plan on the regular knots.

Responsibilities:
  - Draw the weather and the heater process of a case and derive source-air temperature, inlet temperature and humidity ratio
  - Draw further heater plans from the same process and ranges for a caller that plans the heating of a case
  - Record beside the plan the pressure and the weather constants it was drawn with, so that the case file alone gives the plan again
  - Convert between humidity ratio and relative humidity and give the exact extrema of the latter between table rows
  - Build physical COMSOL startup and boundary interpolation tables, and refuse one whose air is not physical
  - Declare the regular output grid independently of the schedule knot grid and the startup ramp

Design principles:
  - Every plan is taken as drawn: nothing is rejected, redrawn or conditioned by its outcome
  - One low-pass generator serves weather and heater; each has one random stream of the case
  - Temporal generation remains independent of every spatial-field implementation
  - The table follows from the knot grid and the ramp alone, and one function rebuilds the canonical knots behind a table for
    its readers; the hashes of the case inputs bind the record, so no reader derives it again

This module does NOT:
  - Generate pressure or other spatial fields, define supports, or add learned channels
  - Infer values from an early solver stop
  - Choose output times; the output grid only has to lie inside the knot support

Notes:
  COMSOL table nodes:
    The nodes are the ramp rows, at most one minute apart from ``0`` to ``duration_h``, and every
    canonical knot later than ``duration_h``; only a knot within float64 roundoff of ``duration_h`` is the rejoin itself. The
    rejoin value is the canonical knot schedule at ``duration_h``; the canonical knots it replaces after ``t = 0``
    are kept in the handoff as ``ramp_replaced_canonical_rows``, a key present only when the ramp replaces
    such a knot. Hourly knots with a 10 min ramp give ``0, 1/60, ..., 10/60, 1, 2, ...`` whatever the output interval.
  Startup state:
    The ramp starts at the initial bed temperature and the humidity ratio of the mean initial equilibrium RH of
    the inlet cell row (y = min), without margin or ceiling. Over the ramp temperature and relative humidity are linear and
    the humidity ratio of each row follows from them, so every row lies between its two end states.
  Time comparisons:
    Knot grids are checked against ``start + k * interval``, and clock endpoints, knots and the ramp end are
    compared, within 16 machine epsilons of their magnitude (at least 1 h), never within
    ``domain.time_axis.TIME_TOLERANCE_H``, which would move schedule support.

"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from src import domain
from src.generation.contracts import generation_contracts_profiles as profiles

from . import generation_cases_seeding as seeding

_MINIMUM_SCHEDULE_NODES = 2
_TABLE_RANK = 2
_GAUSSIAN_KERNEL_STANDARD_DEVIATIONS = 4.0
_DRY_AIR_TO_WATER_MASS_RATIO = 0.621945
_MAGNUS_BASE_PRESSURE_PA = 610.94
_MAGNUS_EXPONENT = 17.625
_MAGNUS_TEMPERATURE_OFFSET_C = 243.04
_RELATIVE_HUMIDITY_ROOT_TOLERANCE = 256.0 * np.finfo(np.float64).eps
_TIME_ROUNDOFF_EPSILONS = 16.0
_RAMP_ROWS_PER_HOUR = 60.0
_RAMP_ROW_TOLERANCE = 1.0e-9
_DAY_HOURS = 24.0
_WARMEST_HOUR = 15.0
# The random streams of a case that its inlet schedule consumes.
SCHEDULE_STREAMS: Final = ("weather", "heater")
COINCIDENT_OUTPUT_TIME_POLICY: Final = "common.time.regular_times_unchanged"
SEPARATE_OUTPUT_TIME_POLICY: Final = "common.time.regular_times_with_separate_schedule_time_support"
_OUTPUT_GRID_KEYS: Final = frozenset({"start_h", "stop_h", "interval_h", "node_count"})
STARTUP_RELATIVE_HUMIDITY_TOLERANCE: Final = 1.0e-12
STARTUP_POLICY_ID: Final = "linear_temperature_and_relative_humidity_from_inlet_row_equilibrium"


@dataclass(frozen=True, slots=True)
class Schedule:
    """One planned regular inlet schedule and its provenance, with the source-air temperature at every knot."""

    values: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ComsolBoundarySchedule:
    """One final COMSOL interpolation table and its canonical provenance."""

    values: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class InitialEquilibriumStartup:
    """
    Validated initial equilibrium-RH state of the inlet cell row and the derived inlet start state.

    Attributes
    ----------
    minimum, mean, maximum : float
        Initial equilibrium-RH statistics over the bottom (inlet) cell row.
    cell_count : int
        Number of cells in the inlet row.
    target_relative_humidity : float
        Initial inlet RH, the inlet-row mean.
    startup_humidity_ratio : float
        Initial primitive humidity ratio at the active reference pressure.

    """

    minimum: float
    mean: float
    maximum: float
    cell_count: int
    target_relative_humidity: float
    startup_humidity_ratio: float


def _time_roundoff(magnitude_h: float) -> float:
    """Return the float64 roundoff bound in hours for times of the given magnitude, at least that of 1 h."""
    return _TIME_ROUNDOFF_EPSILONS * float(np.finfo(np.float64).eps) * max(1.0, abs(magnitude_h))


def is_later(time_h: Any, reference_h: float) -> np.ndarray:
    """
    Return whether each time lies later than ``reference_h`` by more than float64 roundoff.

    Parameters
    ----------
    time_h : array_like
        Times in hours.
    reference_h : float
        Reference time in hours.

    Returns
    -------
    numpy.ndarray
        Boolean array of the shape of ``time_h``; a time within roundoff of the reference is not later.

    """
    reference = float(reference_h)
    return np.asarray(time_h, dtype=np.float64) > reference + _time_roundoff(reference)


def _on_regular_grid(times: np.ndarray, interval: float) -> bool:
    """Return whether ``times`` lie at ``times[0] + k * interval`` within the float64 roundoff of their magnitude."""
    positions = times[0] + interval * np.arange(times.size, dtype=np.float64)
    return bool(np.all(np.abs(times - positions) <= _time_roundoff(float(np.max(np.abs(positions))))))


def _startup_ramp_duration(policy: Mapping[str, Any], *, schedule_stop: float) -> float:
    """Return the duration of a resolved startup-ramp policy; it is positive and ends before the last schedule knot."""
    if set(policy) != {"duration_h"}:
        msg = f"Startup-ramp policy must contain exactly duration_h, got {sorted(policy)}."
        raise ValueError(msg)
    duration_h = float(policy["duration_h"])
    if not duration_h > 0.0 or not bool(is_later(schedule_stop, duration_h)):
        msg = "Startup-ramp duration_h must be positive and end before the last schedule knot."
        raise ValueError(msg)
    return duration_h


def derive_initial_equilibrium_startup(
    dry_basis_moisture: np.ndarray,
    y_coordinates: np.ndarray,
    *,
    initial_temperature: float,
    oswin_parameters: Mapping[str, Any],
    pressure: float,
) -> InitialEquilibriumStartup:
    """
    Derive the inlet startup state from the exact initial moisture field.

    Parameters
    ----------
    dry_basis_moisture : numpy.ndarray
        Exact generated dry-basis moisture field on the ``(ny, nx)`` packed-bed grid.
    y_coordinates : numpy.ndarray
        Cell-centre y coordinates of the same grid; row 0 must be the inlet row at ``y = min``.
    initial_temperature : float
        Initial packed-bed and inlet temperature in kelvin.
    oswin_parameters : Mapping[str, Any]
        Exact A_osw, B_osw, and C_osw material coefficients.
    pressure : float
        Active absolute reference pressure in pascals.

    Returns
    -------
    InitialEquilibriumStartup
        Validated inlet-row statistics and thermodynamic startup state.

    Raises
    ------
    ValueError
        If the field, its row orientation, the sorption state, or the psychrometric conversion is invalid.
    InfeasibleDrawError
        If the start RH leaves (0, 1).

    Notes
    -----
    The start RH is the mean inverse-Oswin equilibrium RH of the inlet cell row at ``initial_temperature``,
    without margin or ceiling; it must lie strictly inside (0, 1). No clipping or sampled approximation is applied.
    The start air is the pore air of the grain, which starts warmer than the ambient air, so it may hold more water than that air can.

    """
    moisture = np.asarray(dry_basis_moisture, dtype=np.float64)
    y = np.asarray(y_coordinates, dtype=np.float64)
    if moisture.ndim != _TABLE_RANK or moisture.size == 0 or not np.isfinite(moisture).all() or np.any(moisture < 0.0):
        msg = "Initial dry-basis moisture field must be a non-empty (ny, nx) grid of finite non-negative packed-bed cells."
        raise ValueError(msg)
    if y.shape != moisture.shape or not np.isfinite(y).all() or not (np.all(y[0] == y.min()) and np.all(y[1:] > y.min())):
        msg = "Startup inlet row must be grid row 0 at y = min, the inlet, with every other row above it."
        raise ValueError(msg)
    if set(oswin_parameters) != {"A_osw", "B_osw", "C_osw"} or any(
        isinstance(oswin_parameters[name], bool) or not isinstance(oswin_parameters[name], (int, float)) for name in oswin_parameters
    ):
        msg = "Initial equilibrium RH requires exact numeric A_osw, B_osw, and C_osw parameters."
        raise ValueError(msg)
    if not math.isfinite(initial_temperature) or initial_temperature <= 0.0:
        msg = "Startup temperature must be finite and positive."
        raise ValueError(msg)

    equilibrium = domain.moisture.oswin_equilibrium_relative_humidity(
        moisture,
        initial_temperature,
        a_osw=float(oswin_parameters["A_osw"]),
        b_osw=float(oswin_parameters["B_osw"]),
        c_osw=float(oswin_parameters["C_osw"]),
    )
    inlet_row = np.asarray(equilibrium, dtype=np.float64)[0]
    target = float(np.mean(inlet_row))
    if not 0.0 < target < 1.0:
        msg = f"Startup RH, the mean initial equilibrium RH of the inlet cell row, must lie strictly inside (0, 1): got {target!r}."
        raise seeding.InfeasibleDrawError(msg)
    reconstructed = domain.moisture.oswin_equilibrium_dry_basis_moisture(
        equilibrium,
        initial_temperature,
        a_osw=float(oswin_parameters["A_osw"]),
        b_osw=float(oswin_parameters["B_osw"]),
        c_osw=float(oswin_parameters["C_osw"]),
    )
    if not np.allclose(
        reconstructed,
        moisture,
        rtol=STARTUP_RELATIVE_HUMIDITY_TOLERANCE,
        atol=STARTUP_RELATIVE_HUMIDITY_TOLERANCE,
    ):
        msg = "Initial equilibrium RH field is inconsistent with the maintained modified-Oswin relation."
        raise ValueError(msg)

    startup_humidity_ratio = float(
        relative_humidity_to_humidity_ratio(
            np.asarray([target], dtype=np.float64),
            np.asarray([initial_temperature], dtype=np.float64),
            pressure=pressure,
        )[0]
    )
    if not math.isfinite(startup_humidity_ratio) or startup_humidity_ratio <= 0.0:
        msg = "Initial equilibrium RH target produced a non-finite or non-positive startup humidity ratio."
        raise ValueError(msg)
    round_trip = float(
        humidity_ratio_to_relative_humidity(
            np.asarray([startup_humidity_ratio], dtype=np.float64),
            np.asarray([initial_temperature], dtype=np.float64),
            pressure=pressure,
        )[0]
    )
    if not math.isclose(
        round_trip,
        target,
        rel_tol=0.0,
        abs_tol=STARTUP_RELATIVE_HUMIDITY_TOLERANCE,
    ):
        msg = (
            "Startup relative-humidity psychrometric round trip failed: "
            f"target={target!r}, humidity_ratio={startup_humidity_ratio!r}, derived={round_trip!r}."
        )
        raise ValueError(msg)
    return InitialEquilibriumStartup(
        minimum=float(np.min(inlet_row)),
        mean=target,
        maximum=float(np.max(inlet_row)),
        cell_count=int(inlet_row.size),
        target_relative_humidity=target,
        startup_humidity_ratio=startup_humidity_ratio,
    )


def _startup_ramp_metadata(
    *,
    duration_h: float,
    initial_temperature: float,
    pressure: float,
    startup: InitialEquilibriumStartup,
    rejoin_row: np.ndarray,
    startup_extrema: tuple[float, float],
) -> dict[str, Any]:
    """Return the record of one startup ramp: its rules, its start state and its rejoin."""
    return {
        "policy_id": STARTUP_POLICY_ID,
        "duration_h": duration_h,
        "temperature_start_policy": "use_initial_temperature_exactly",
        "humidity_start_policy": "mean_initial_equilibrium_rh_of_inlet_cell_row",
        "relative_humidity_policy": "linear_relative_humidity_with_derived_omega_in_bc_on_every_ramp_row",
        "initial_temperature_K": initial_temperature,
        "inlet_row_equilibrium_rh_minimum": startup.minimum,
        "inlet_row_equilibrium_rh_mean": startup.mean,
        "inlet_row_equilibrium_rh_maximum": startup.maximum,
        "inlet_row_cell_count": startup.cell_count,
        "startup_target_relative_humidity": startup.target_relative_humidity,
        "startup_humidity_ratio_kg_per_kg": startup.startup_humidity_ratio,
        "continuous_startup_relative_humidity_minimum": startup_extrema[0],
        "continuous_startup_relative_humidity_maximum": startup_extrema[1],
        "relative_humidity_tolerance": STARTUP_RELATIVE_HUMIDITY_TOLERANCE,
        "canonical_rejoin_time_h": float(rejoin_row[0]),
        "canonical_rejoin_temperature_K": float(rejoin_row[1]),
        "canonical_rejoin_humidity_ratio_kg_per_kg": float(rejoin_row[2]),
        "pressure_convention": {"name": "p_ref", "value": pressure, "unit": "Pa", "owner": "package_fixed"},
        "rejoin_policy": "unchanged_canonical_state_at_the_end_of_the_ramp",
    }


def regular_output_times(handoff: Mapping[str, Any], knot_times: np.ndarray) -> np.ndarray:
    """
    Return the regular output times a boundary handoff declares.

    Parameters
    ----------
    handoff : Mapping[str, Any]
        Persisted ``boundary_handoff`` metadata.
    knot_times : numpy.ndarray
        Canonical schedule knot times in hours, starting at zero.

    Returns
    -------
    numpy.ndarray
        The knot times for coincident clocks, otherwise the declared output grid ``k * interval_h``.

    Raises
    ------
    ValueError
        If the policy and grid evidence disagree, the grid is not a zero-based regular grid ending at its
        last time, or it reaches beyond the knot support.

    """
    knots = np.asarray(knot_times, dtype=np.float64)
    policy = handoff.get("regular_output_time_policy")
    if policy == COINCIDENT_OUTPUT_TIME_POLICY and "regular_output_grid" not in handoff:
        return knots
    grid = handoff.get("regular_output_grid")
    if policy != SEPARATE_OUTPUT_TIME_POLICY or not isinstance(grid, Mapping) or set(grid) != _OUTPUT_GRID_KEYS:
        msg = "Separate schedule knots require an explicit regular output grid and policy."
        raise ValueError(msg)
    count, interval = grid["node_count"], grid["interval_h"]
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count < _MINIMUM_SCHEDULE_NODES
        or any(isinstance(grid[name], bool) or not isinstance(grid[name], (int, float)) for name in ("start_h", "stop_h", "interval_h"))
        or not math.isfinite(float(interval))
        or float(interval) <= 0.0
    ):
        msg = "Regular output grid needs an integer node count of at least two and a positive finite interval."
        raise ValueError(msg)
    times = np.arange(count, dtype=np.float64) * float(interval)
    if float(grid["start_h"]) != 0.0 or float(grid["stop_h"]) != float(times[-1]):
        msg = "Regular output grid must start at 0 h and stop at its last regular time."
        raise ValueError(msg)
    if knots.ndim != 1 or knots.size < _MINIMUM_SCHEDULE_NODES or knots[0] != 0.0 or bool(is_later(times[-1], float(knots[-1]))):
        msg = "Regular output grid must lie inside the schedule knot support."
        raise ValueError(msg)
    return times


def ramp_times(duration_h: float) -> np.ndarray:
    """Return the evenly spaced row times of a startup ramp in hours, at most one minute apart, from 0 to exactly ``duration_h``."""
    return np.linspace(0.0, duration_h, max(1, math.ceil(duration_h * _RAMP_ROWS_PER_HOUR - _RAMP_ROW_TOLERANCE)) + 1, dtype=np.float64)


def _ramp_rows(start_row: np.ndarray, rejoin_row: np.ndarray, *, pressure: float) -> np.ndarray:
    """Return the table rows of the startup ramp: temperature and relative humidity linear in time, the humidity ratio derived from them."""
    times = ramp_times(float(rejoin_row[0]))
    fraction = times / times[-1]
    ends = np.stack((start_row, rejoin_row))
    relative_humidity = humidity_ratio_to_relative_humidity(ends[:, 2], ends[:, 1], pressure=pressure)
    temperature = ends[0, 1] + fraction * (ends[1, 1] - ends[0, 1])
    humidity = relative_humidity[0] + fraction * (relative_humidity[1] - relative_humidity[0])
    rows = np.column_stack((times, temperature, relative_humidity_to_humidity_ratio(humidity, temperature, pressure=pressure)))
    rows[0], rows[-1] = ends  # both end states are exact
    return rows


def boundary_node_times(knot_times: np.ndarray, *, ramp_duration_h: float) -> np.ndarray:
    """
    Return the COMSOL table node times of one knot grid and startup ramp.

    Parameters
    ----------
    knot_times : numpy.ndarray
        Canonical schedule knot times in hours, starting at zero.
    ramp_duration_h : float
        Duration of the startup ramp.

    Returns
    -------
    numpy.ndarray
        The ramp rows (:func:`ramp_times`) and every knot later than ``ramp_duration_h`` by more than float64 roundoff
        (:func:`is_later`).

    """
    knots = np.asarray(knot_times, dtype=np.float64)
    return np.concatenate((ramp_times(ramp_duration_h), knots[is_later(knots, ramp_duration_h)]))


def _canonical_rejoin_row(canonical_rows: np.ndarray, duration_h: float) -> np.ndarray:
    """Return the canonical knot schedule at the end of the ramp as one ``(t, T_in_bc, omega_in_bc)`` row."""
    values = domain.time_axis.PiecewiseLinearSchedule(canonical_rows[:, 0], canonical_rows[:, 1:]).at(duration_h)
    return np.concatenate(([duration_h], values))


def boundary_table(canonical_rows: np.ndarray, start_row: np.ndarray, *, ramp_duration_h: float, pressure: float) -> np.ndarray:
    """Return the COMSOL table rows of canonical knot rows, the startup ramp leading from ``start_row``, both as ``(t, T_in_bc, omega_in_bc)``."""
    ramp = _ramp_rows(start_row, _canonical_rejoin_row(canonical_rows, ramp_duration_h), pressure=pressure)
    return np.concatenate((ramp, canonical_rows[is_later(canonical_rows[:, 0], ramp_duration_h)]), axis=0)


def canonical_knot_rows(
    schedule_values: np.ndarray,
    handoff: Mapping[str, Any],
    *,
    knot_times: np.ndarray,
    ramp_duration_h: float,
) -> np.ndarray:
    """
    Reconstruct the canonical knot rows behind one COMSOL table and check its rejoin evidence.

    Parameters
    ----------
    schedule_values : numpy.ndarray
        Final COMSOL table with columns ``t``, ``T_in_bc`` and ``omega_in_bc``.
    handoff : Mapping[str, Any]
        Persisted ``boundary_handoff`` metadata of the table.
    knot_times : numpy.ndarray
        Canonical schedule knot times in hours, starting at zero.
    ramp_duration_h : float
        Duration of the startup ramp.

    Returns
    -------
    numpy.ndarray
        The canonical start row, the knots the ramp replaces, and the table rows after the rejoin.

    Raises
    ------
    ValueError
        If the table times differ from :func:`boundary_node_times`, the start row or the replaced knots do not
        rebuild the knot grid, or the rejoin row or node is not the canonical knot schedule at the ramp's end.

    """
    values = np.asarray(schedule_values, dtype=np.float64)
    knots = np.asarray(knot_times, dtype=np.float64)
    width = len(profiles.SCHEDULE_FIELDS)
    node_times = boundary_node_times(knots, ramp_duration_h=ramp_duration_h)
    if values.shape != (node_times.size, width) or not np.array_equal(values[:, 0], node_times):
        msg = "COMSOL boundary table times disagree with the schedule knots and the startup ramp."
        raise ValueError(msg)
    start = np.asarray(handoff.get("canonical_start_row"), dtype=np.float64)
    rejoin_index = ramp_times(ramp_duration_h).size - 1
    replaced_count = knots.size + rejoin_index - node_times.size
    replaced = np.asarray(handoff.get("ramp_replaced_canonical_rows", np.empty((0, width))), dtype=np.float64)
    if (
        ("ramp_replaced_canonical_rows" in handoff) != (replaced_count > 0)
        or replaced.shape != (replaced_count, width)
        or start.shape != (width,)
        or not np.isfinite(replaced).all()
        or not np.isfinite(start).all()
    ):
        msg = "COMSOL startup handoff must record the canonical start row and exactly the canonical knots the ramp replaces."
        raise ValueError(msg)
    canonical_rows = np.concatenate((start[np.newaxis, :], replaced, values[rejoin_index + 1 :]), axis=0)
    if not np.array_equal(canonical_rows[:, 0], knots):
        msg = "COMSOL startup handoff does not reconstruct the canonical knot grid."
        raise ValueError(msg)
    rejoin = _canonical_rejoin_row(canonical_rows, ramp_duration_h)
    if not np.array_equal(values[rejoin_index], rejoin) or not np.array_equal(np.asarray(handoff.get("rejoin_row"), dtype=np.float64), rejoin):
        msg = "COMSOL startup rejoin node is invalid: it differs from the canonical knot schedule at the end of the ramp."
        raise ValueError(msg)
    return canonical_rows


def _boundary_handoff_metadata(
    canonical: Schedule,
    *,
    startup_metadata: Mapping[str, Any],
    knot_interval: float,
    rejoin_row: np.ndarray,
    replaced_rows: np.ndarray,
    output_time_contract: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Describe how the canonical schedule becomes the COMSOL interpolation table."""
    canonical_values = np.asarray(canonical.values, dtype=np.float64)
    result: dict[str, Any] = {
        "representation": "comsol_linear_interpolation_table",
        "startup_ramp": dict(startup_metadata),
        "canonical_regular_grid": {
            "start_h": float(canonical_values[0, 0]),
            "stop_h": float(canonical_values[-1, 0]),
            "interval_h": knot_interval,
            "node_count": int(canonical_values.shape[0]),
        },
        "canonical_start_row": [float(value) for value in canonical_values[0]],
        "rejoin_row": [float(value) for value in rejoin_row],
        "regular_output_time_policy": COINCIDENT_OUTPUT_TIME_POLICY,
    }
    if replaced_rows.size:
        result["ramp_replaced_canonical_rows"] = [[float(value) for value in row] for row in replaced_rows]
    if output_time_contract is not None:
        output_times = np.asarray(output_time_contract["regular_times"], dtype=np.float64)
        result["regular_output_time_policy"] = SEPARATE_OUTPUT_TIME_POLICY
        result["regular_output_grid"] = {
            "start_h": float(output_times[0]),
            "stop_h": float(output_times[-1]),
            "interval_h": float(output_time_contract["interval"]),
            "node_count": int(output_times.size),
        }
        if not np.array_equal(regular_output_times(result, canonical_values[:, 0]), output_times):
            msg = "Requested regular output times must form a zero-based regular grid inside the schedule knot support."
            raise ValueError(msg)
    return result


def _require_physical_air(values: np.ndarray, canonical_rows: np.ndarray, metadata: Mapping[str, Any], *, pressure: float) -> None:
    """Require one source-air temperature per knot, never above the inlet, and a relative humidity inside (0, 1) at and between all table rows."""
    source = np.asarray(metadata.get("source_air_temperature_K"), dtype=np.float64)
    if source.shape != canonical_rows[:, 1].shape or not np.isfinite(source).all() or np.any(source > canonical_rows[:, 1]):
        msg = "COMSOL boundary schedule needs one source-air temperature per knot, never above the inlet: the heater only heats."
        raise ValueError(msg)
    minimum, maximum = derived_relative_humidity_extrema(values[:, 1], values[:, 2], pressure=pressure)
    if minimum <= 0.0 or maximum >= 1.0:
        msg = f"COMSOL boundary schedule leaves the relative humidity (0, 1) at or between its rows: [{minimum}, {maximum}]."
        raise ValueError(msg)


def plan_constants(fixed: Mapping[str, Any]) -> dict[str, Any]:
    """Return the record of the fixed values a plan is drawn with: the pressure of its humidity conversion and the weather constants."""

    def record(name: str, unit: str) -> dict[str, Any]:
        return {"name": name, "value": float(fixed[name]), "unit": unit, "owner": "package_fixed"}

    return {
        "conversion_pressure": record("p_ref", "Pa"),
        "weather_constants": [record("weather_timescale", "h"), record("weather_saturation_limit", "1")],
    }


def build_comsol_boundary_schedule(
    canonical: Schedule,
    startup_ramp: Mapping[str, Any],
    *,
    initial_temperature: float,
    initial_dry_basis_moisture: np.ndarray,
    bed_y_coordinates: np.ndarray,
    oswin_parameters: Mapping[str, Any],
    pressure: float,
    output_time_contract: Mapping[str, Any] | None = None,
) -> ComsolBoundarySchedule:
    """
    Turn the canonical schedule into the COMSOL table with the configured startup ramp.

    The table nodes follow :func:`boundary_node_times` on the canonical knots. ``output_time_contract`` is the
    validated output clock when ``common.schedule_time`` owns the knots and ``None`` when both clocks coincide;
    it only has to lie inside the knot support. The ramp starts from :func:`derive_initial_equilibrium_startup`
    on the ``(ny, nx)`` moisture field and its ``bed_y_coordinates``.
    """
    canonical_values = np.asarray(canonical.values, dtype=np.float64)
    if (
        canonical_values.ndim != _TABLE_RANK
        or canonical_values.shape[0] < _MINIMUM_SCHEDULE_NODES
        or canonical_values.shape[1] != len(profiles.SCHEDULE_FIELDS)
        or not np.isfinite(canonical_values).all()
    ):
        msg = "Canonical schedule has invalid shape or values for COMSOL handoff."
        raise ValueError(msg)
    regular_times = canonical_values[:, 0]
    duration_h = _startup_ramp_duration(startup_ramp, schedule_stop=float(regular_times[-1]))
    startup = derive_initial_equilibrium_startup(
        initial_dry_basis_moisture,
        bed_y_coordinates,
        initial_temperature=initial_temperature,
        oswin_parameters=oswin_parameters,
        pressure=pressure,
    )
    later = is_later(regular_times, duration_h)
    rejoin_row = _canonical_rejoin_row(canonical_values, duration_h)
    start_row = np.asarray((canonical_values[0, 0], initial_temperature, startup.startup_humidity_ratio))
    handoff_values = boundary_table(canonical_values, start_row, ramp_duration_h=duration_h, pressure=pressure)
    ramp = handoff_values[: ramp_times(duration_h).size]
    startup_metadata = _startup_ramp_metadata(
        duration_h=duration_h,
        initial_temperature=initial_temperature,
        pressure=pressure,
        startup=startup,
        rejoin_row=rejoin_row,
        startup_extrema=derived_relative_humidity_extrema(ramp[:, 1], ramp[:, 2], pressure=pressure),
    )
    metadata = copy.deepcopy(canonical.metadata)
    metadata["boundary_handoff"] = _boundary_handoff_metadata(
        canonical,
        startup_metadata=startup_metadata,
        knot_interval=float(regular_times[1] - regular_times[0]),
        rejoin_row=rejoin_row,
        replaced_rows=canonical_values[1:][~later[1:]],
        output_time_contract=output_time_contract,
    )
    _require_physical_air(handoff_values, canonical_values, metadata, pressure=pressure)
    return ComsolBoundarySchedule(values=handoff_values, metadata=metadata)


def saturation_vapor_pressure(temperature: np.ndarray) -> np.ndarray:
    """Return the saturation pressure over liquid water from the maintained Magnus relation, also below 0 degC."""
    values = np.asarray(temperature, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values <= 0):
        msg = "Temperature must be finite and positive for vapor-pressure conversion."
        raise ValueError(msg)
    temperature_c = values - 273.15
    denominator = temperature_c + _MAGNUS_TEMPERATURE_OFFSET_C
    if np.any(denominator <= 0):
        msg = "Temperature lies outside the maintained Magnus relation domain."
        raise ValueError(msg)
    return _MAGNUS_BASE_PRESSURE_PA * np.exp(_MAGNUS_EXPONENT * temperature_c / denominator)


def humidity_ratio_to_relative_humidity(
    humidity_ratio: np.ndarray,
    temperature: np.ndarray,
    *,
    pressure: float,
) -> np.ndarray:
    """Convert humidity ratio to relative humidity at one reference pressure."""
    omega = np.asarray(humidity_ratio, dtype=np.float64)
    temperature = np.asarray(temperature, dtype=np.float64)
    if omega.shape != temperature.shape or not np.isfinite(omega).all() or np.any(omega < 0):
        msg = "Humidity ratio and temperature must be aligned finite arrays with omega >= 0."
        raise ValueError(msg)
    if not math.isfinite(pressure) or pressure <= 0:
        msg = "Reference pressure must be finite and positive."
        raise ValueError(msg)
    vapor_pressure = pressure * omega / (_DRY_AIR_TO_WATER_MASS_RATIO + omega)
    relative_humidity = vapor_pressure / saturation_vapor_pressure(temperature)
    if not np.isfinite(relative_humidity).all():
        msg = "Thermodynamic relative-humidity conversion produced non-finite values."
        raise ValueError(msg)
    return relative_humidity


def _relative_humidity_stationary_fractions(
    temperature_start: float,
    temperature_end: float,
    humidity_start: float,
    humidity_end: float,
) -> tuple[float, ...]:
    """Return interior extrema fractions for one linear primitive interval."""
    temperature_offset = temperature_start - 273.15 + _MAGNUS_TEMPERATURE_OFFSET_C
    temperature_delta = temperature_end - temperature_start
    humidity_delta = humidity_end - humidity_start
    mass_ratio = _DRY_AIR_TO_WATER_MASS_RATIO
    magnus_slope = _MAGNUS_EXPONENT * _MAGNUS_TEMPERATURE_OFFSET_C
    coefficients = np.asarray(
        (
            mass_ratio * humidity_delta * temperature_offset**2 - magnus_slope * temperature_delta * humidity_start * (mass_ratio + humidity_start),
            2.0 * mass_ratio * humidity_delta * temperature_offset * temperature_delta
            - magnus_slope * temperature_delta * humidity_delta * (mass_ratio + 2.0 * humidity_start),
            mass_ratio * humidity_delta * temperature_delta**2 - magnus_slope * temperature_delta * humidity_delta**2,
        ),
        dtype=np.float64,
    )
    scale = float(np.max(np.abs(coefficients)))
    coefficient_tolerance = _RELATIVE_HUMIDITY_ROOT_TOLERANCE * max(1.0, scale)
    if abs(float(coefficients[2])) <= coefficient_tolerance:
        if abs(float(coefficients[1])) <= coefficient_tolerance:
            return ()
        roots = np.asarray((-float(coefficients[0]) / float(coefficients[1]),), dtype=np.complex128)
    else:
        roots = np.asarray(np.roots(coefficients[::-1]), dtype=np.complex128)
    fractions: list[float] = []
    for root in roots:
        if abs(float(root.imag)) > _RELATIVE_HUMIDITY_ROOT_TOLERANCE * max(1.0, abs(float(root.real))):
            continue
        fraction = float(root.real)
        if -_RELATIVE_HUMIDITY_ROOT_TOLERANCE <= fraction <= 1.0 + _RELATIVE_HUMIDITY_ROOT_TOLERANCE:
            clipped = min(1.0, max(0.0, fraction))
            if 0.0 < clipped < 1.0 and clipped not in fractions:
                fractions.append(clipped)
    return tuple(sorted(fractions))


def derived_relative_humidity_extrema(
    temperature: np.ndarray,
    humidity_ratio: np.ndarray,
    *,
    pressure: float,
) -> tuple[float, float]:
    """
    Return exact-candidate extrema after linear primitive interpolation.

    The logarithmic derivative on each interval reduces to a quadratic.
    Endpoints and every real interior stationary point are evaluated through
    the authoritative psychrometric conversion, without inserting support.
    """
    temperatures = np.asarray(temperature, dtype=np.float64)
    humidity_ratios = np.asarray(humidity_ratio, dtype=np.float64)
    if (
        temperatures.ndim != 1
        or humidity_ratios.shape != temperatures.shape
        or temperatures.size < _MINIMUM_SCHEDULE_NODES
        or not np.isfinite(temperatures).all()
        or not np.isfinite(humidity_ratios).all()
        or np.any(temperatures <= 0.0)
        or np.any(humidity_ratios <= 0.0)
    ):
        msg = "Continuous relative-humidity validation requires aligned positive finite primitive series."
        raise ValueError(msg)
    candidate_temperatures = list(temperatures)
    candidate_humidity_ratios = list(humidity_ratios)
    for index in range(temperatures.size - 1):
        for fraction in _relative_humidity_stationary_fractions(
            float(temperatures[index]),
            float(temperatures[index + 1]),
            float(humidity_ratios[index]),
            float(humidity_ratios[index + 1]),
        ):
            candidate_temperatures.append(float(temperatures[index] + fraction * (temperatures[index + 1] - temperatures[index])))
            candidate_humidity_ratios.append(float(humidity_ratios[index] + fraction * (humidity_ratios[index + 1] - humidity_ratios[index])))
    derived = humidity_ratio_to_relative_humidity(
        np.asarray(candidate_humidity_ratios, dtype=np.float64),
        np.asarray(candidate_temperatures, dtype=np.float64),
        pressure=pressure,
    )
    return float(np.min(derived)), float(np.max(derived))


def relative_humidity_to_humidity_ratio(
    relative_humidity: np.ndarray,
    temperature: np.ndarray,
    *,
    pressure: float,
) -> np.ndarray:
    """Convert relative humidity to humidity ratio at one reference pressure."""
    phi = np.asarray(relative_humidity, dtype=np.float64)
    temperature = np.asarray(temperature, dtype=np.float64)
    if phi.shape != temperature.shape or not np.isfinite(phi).all() or np.any((phi < 0.0) | (phi > 1.0)):
        msg = "Relative humidity and temperature must be aligned finite arrays with phi in [0, 1]."
        raise ValueError(msg)
    if not math.isfinite(pressure) or pressure <= 0:
        msg = "Reference pressure must be finite and positive."
        raise ValueError(msg)
    vapor_pressure = phi * saturation_vapor_pressure(temperature)
    if np.any(vapor_pressure >= pressure):
        msg = "Relative-humidity conversion requires vapor pressure below reference pressure."
        raise ValueError(msg)
    humidity_ratio = _DRY_AIR_TO_WATER_MASS_RATIO * vapor_pressure / (pressure - vapor_pressure)
    if not np.isfinite(humidity_ratio).all() or np.any(humidity_ratio < 0.0):
        msg = "Thermodynamic humidity-ratio conversion produced invalid values."
        raise ValueError(msg)
    return humidity_ratio


def _regular_time(
    time_contract: Mapping[str, Any],
) -> tuple[np.ndarray, float]:
    """Return and validate the configured regular schedule grid."""
    time = np.asarray(time_contract["regular_times"], dtype=np.float64)
    interval = float(time_contract["interval"])
    if (
        time.ndim != 1
        or time.size < _MINIMUM_SCHEDULE_NODES
        or not math.isfinite(interval)
        or interval <= 0.0
        or not np.isfinite(time).all()
        or not _on_regular_grid(time, interval)
    ):
        msg = "Schedule time contract must contain at least two finite, regularly spaced configured nodes."
        raise ValueError(msg)
    return time, interval


def _smooth_process(seed: int | np.random.Generator, *, correlation_intervals: float, size: int) -> np.ndarray:
    """Return ``size`` knots of a stationary Gaussian process with zero mean, unit variance and the autocorrelation exp(-(lag/correlation)^2).

    White noise passes a Gaussian low-pass of unit energy. The knots take the first draws and the margins the later ones, outwards
    from both ends, so a twin with another time scale smooths the same noise.
    """
    random = np.random.default_rng(seed)
    kernel_sigma = correlation_intervals / 2.0
    radius = max(1, math.ceil(_GAUSSIAN_KERNEL_STANDARD_DEVIATIONS * kernel_sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1, dtype=np.float64) / kernel_sigma) ** 2)
    inner, margins = random.standard_normal(size), random.standard_normal((radius, 2))
    return np.convolve(np.concatenate((margins[::-1, 0], inner, margins[:, 1])), kernel / np.linalg.norm(kernel), mode="valid")


def _heater_rise(values: Mapping[str, Any], heater: np.ndarray) -> np.ndarray:
    """Return the temperature rise in K of a heater plan from its standard normal process."""
    return np.maximum(0.0, float(values["heater.rise_mean"]) + float(values["heater.rise_std"]) * heater)


def draw_heater_rise(registry: Mapping[str, Mapping[str, Any]], random: np.random.Generator, *, interval_h: float, size: int) -> np.ndarray:
    """
    Return the temperature rise in K at ``size`` knots of one new heater plan, drawn like the plans of the cases.

    Mean, spread and time scale are uniform between their ID bounds in the parameter ``registry`` of a material, in the transform space
    recorded there (linear or log); the case's own weather, inlet cap and random streams do not enter.
    """
    values = {}
    for name in ("heater.rise_mean", "heater.rise_std", "heater.timescale"):
        lower, upper, share = float(registry[name]["lower"]), float(registry[name]["upper"]), random.random()
        logarithmic = registry[name]["transform"] == "log"
        values[name] = lower * (upper / lower) ** share if logarithmic else lower + share * (upper - lower)
    return _heater_rise(values, _smooth_process(random, correlation_intervals=values["heater.timescale"] / interval_h, size=size))


def inlet_air(
    values: Mapping[str, Any], fixed: Mapping[str, Any], hours: np.ndarray, *, weather: np.ndarray, heater: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the source-air temperature, the inlet temperature and the shared humidity ratio of one weather and heater plan.

    Parameters
    ----------
    values : Mapping[str, Any]
        Case values ``weather.*`` and ``heater.*``.
    fixed : Mapping[str, Any]
        Fixed values ``p_ref`` and ``weather_saturation_limit``.
    hours : numpy.ndarray
        Times since the start in hours.
    weather, heater : numpy.ndarray
        Standard normal processes of the daily means and of the temperature rise at ``hours``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``(T_source, T_in, omega)`` in kelvin, kelvin and kg/kg.

    Notes
    -----
    The daily mean ``T_mean + s_day*z_w`` carries the humidity ratio ``rh_mean*omega_sat`` and the day cycle, warmest at 15 h; dew
    limits the humidity ratio at night. The heater adds ``max(0, rise_mean + rise_std*z_h)`` up to the inlet cap, never cools and
    keeps the humidity ratio. The cap limits the heater, not the weather: source air warmer than the cap passes unheated.

    """

    def saturation(temperature: np.ndarray) -> np.ndarray:
        return relative_humidity_to_humidity_ratio(np.ones_like(temperature), temperature, pressure=float(fixed["p_ref"]))

    daily_mean = float(values["weather.T_mean"]) + float(values["weather.day_to_day_std"]) * weather
    phase = 2.0 * math.pi * (hours + float(values["weather.start_hour"]) - _WARMEST_HOUR) / _DAY_HOURS
    source = daily_mean + float(values["weather.day_half_range"]) * np.cos(phase)
    humidity_ratio = np.minimum(
        float(values["weather.rh_mean"]) * saturation(daily_mean), float(fixed["weather_saturation_limit"]) * saturation(source)
    )
    return source, np.maximum(source, np.minimum(source + _heater_rise(values, heater), float(values["heater.inlet_cap"]))), humidity_ratio


def generate_schedule(values: Mapping[str, Any], time_contract: Mapping[str, Any], fixed: Mapping[str, Any], *, seeds: Mapping[str, int]) -> Schedule:
    """Generate the inlet schedule of one weather and heater plan on the configured knots, from one random stream each."""
    if set(seeds) != set(SCHEDULE_STREAMS):
        msg = f"Schedule generation requires exactly the seeds {list(SCHEDULE_STREAMS)}."
        raise ValueError(msg)
    time, interval = _regular_time(time_contract)
    scales = {"weather": float(fixed["weather_timescale"]), "heater": float(values["heater.timescale"])}
    weather, heater = (_smooth_process(seeds[name], correlation_intervals=scales[name] / interval, size=time.size) for name in SCHEDULE_STREAMS)
    source, temperature, humidity_ratio = inlet_air(values, fixed, time, weather=weather, heater=heater)
    return Schedule(
        values=np.column_stack((time, temperature, humidity_ratio)),
        metadata={
            "source_air_temperature_K": source.tolist(),
            "humidity_formula": "phi_in_bc=p_ref*omega_in_bc/(0.621945+omega_in_bc)/p_sat(T_in_bc)",
            "saturation_pressure_formula": "Magnus_610.94_17.625_243.04",
            "humidity_conversion_owner": "generation_schedule",
            **plan_constants(fixed),
        },
    )
