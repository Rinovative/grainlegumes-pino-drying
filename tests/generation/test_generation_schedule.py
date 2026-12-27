"""Protect the weather and heater plan of the inlet and its COMSOL handoff.

Responsibilities:
  - Check the inlet formulas at single knots against an independent calculation, the pauses of the heater and its cap
  - Check that relative humidity stays below one between knots and refers to liquid water also at frost
  - Check that a plan repeats for its seeds, and the statistics of the processes
  - Check the inlet-row startup equilibrium, the ramp rows, their rejoin, and grid support
  - Check each handoff refusal: invalid start fields, a saturated start, failed inverse-Oswin and psychrometric round trips, fog between
    two rows below saturation, and source-air temperatures that do not fit the inlet

Design principles:
  - Expected air states are written out here, independently of the module under test

This module does NOT:
  - Run drying simulations or fit sorption records
"""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from src import domain
from src.generation.cases import generation_cases_schedule as schedule_service
from src.generation.cases import generation_cases_seeding as seeding

if TYPE_CHECKING:
    from collections.abc import Callable

_REGULAR_TIMES = [float(value) for value in range(49)]
_FIXED = {"p_ref": 101325.0, "weather_timescale": 35.0, "weather_saturation_limit": 0.95}
_PRESSURE = 101325.0
_OSWIN = {"A_osw": 12.06202053, "B_osw": -0.0573838, "C_osw": 0.34338283}
_SEEDS = {"weather": 918273, "heater": 564738}
_KNOT_ROWS = np.asarray(((0.0, 302.0, 0.008), (1.0, 310.0, 0.010), (2.0, 308.0, 0.009), (3.0, 307.0, 0.0085)), dtype=np.float64)


def _values(**overrides: float) -> dict[str, float]:
    values = {
        "weather.T_mean": 291.15,
        "weather.rh_mean": 0.72,
        "weather.day_half_range": 5.5,
        "weather.day_to_day_std": 1.7,
        "weather.start_hour": 12.0,
        "heater.rise_mean": 8.0,
        "heater.rise_std": 5.0,
        "heater.timescale": 10.0,
        "heater.inlet_cap": 308.15,
    }
    return {**values, **overrides}


def _schedule(**overrides: float) -> schedule_service.Schedule:
    return schedule_service.generate_schedule(_values(**overrides), {"regular_times": _REGULAR_TIMES, "interval": 1.0}, _FIXED, seeds=_SEEDS)


def _y(shape: tuple[int, ...]) -> np.ndarray:
    """Return cell-centre y coordinates whose row 0 is the inlet row at y = min."""
    return np.broadcast_to(0.05 + 0.1 * np.arange(shape[0], dtype=np.float64)[:, np.newaxis], shape).copy()


def _initial_moisture(relative_humidity: Any, *, initial_temperature: float) -> np.ndarray:
    return domain.moisture.oswin_equilibrium_dry_basis_moisture(
        np.asarray(relative_humidity, dtype=np.float64),
        initial_temperature,
        a_osw=_OSWIN["A_osw"],
        b_osw=_OSWIN["B_osw"],
        c_osw=_OSWIN["C_osw"],
    )


def _build_handoff(
    canonical: schedule_service.Schedule,
    *,
    initial_temperature: float = 298.0,
    relative_humidity: Any = ((0.70, 0.73), (0.75, 0.72)),
    duration_h: float = 0.5,
    output_time_contract: dict[str, Any] | None = None,
) -> schedule_service.ComsolBoundarySchedule:
    moisture = _initial_moisture(relative_humidity, initial_temperature=initial_temperature)
    return schedule_service.build_comsol_boundary_schedule(
        canonical,
        {"duration_h": duration_h},
        initial_temperature=initial_temperature,
        initial_dry_basis_moisture=moisture,
        bed_y_coordinates=_y(moisture.shape),
        oswin_parameters=_OSWIN,
        pressure=_PRESSURE,
        output_time_contract=output_time_contract,
    )


def _simple_canonical(values: np.ndarray) -> schedule_service.Schedule:
    """Return authored knot rows as a canonical schedule whose source air is 5 K colder than the inlet, beside the constants of a plan."""
    metadata = {"source_air_temperature_K": (values[:, 1] - 5.0).tolist(), **schedule_service.plan_constants(_FIXED)}
    return schedule_service.Schedule(values=values, metadata=metadata)


def _saturated_ratio(kelvin: Any) -> Any:
    """Return the humidity ratio of saturated air at 101325 Pa from the Magnus relation, written out independently of the module."""
    vapour = _saturation_pressure(kelvin)
    return 0.621945 * vapour / (_PRESSURE - vapour)


def _saturation_pressure(kelvin: Any) -> Any:
    celsius = kelvin - 273.15
    return 610.94 * np.exp(17.625 * celsius / (celsius + 243.04))


def _relative_humidity(rows: np.ndarray) -> np.ndarray:
    """Return the relative humidity of ``(t, T, omega)`` rows, independently of the module."""
    return _PRESSURE * rows[:, 2] / (0.621945 + rows[:, 2]) / _saturation_pressure(rows[:, 1])


def test_the_inlet_air_follows_the_weather_and_heater_formulas() -> None:
    """Give source temperature, inlet temperature and humidity ratio of an independent calculation at knots of every branch."""
    # Noon, 15 h, 3 h and 15 h of the next day; a start at 12 h would hide its sign, because the day cycle repeats after 24 h.
    clock, start = np.asarray((12.0, 15.0, 27.0, 39.0)), 10.0
    weather, heater = np.asarray((0.0, 1.0, -0.5, 2.0)), np.asarray((0.0, -2.0, 1.0, 3.0))
    values = _values(**{"weather.start_hour": start})
    source, inlet, humidity_ratio = schedule_service.inlet_air(values, _FIXED, clock - start, weather=weather, heater=heater)

    expected = []
    for hour, z_w, z_h in zip(clock, weather, heater, strict=True):
        day = 291.15 + 1.7 * z_w
        air = day + 5.5 * math.cos(2.0 * math.pi * (hour - 15.0) / 24.0)
        rise = max(0.0, 8.0 + 5.0 * z_h)
        ratio = min(0.72 * _saturated_ratio(day), 0.95 * _saturated_ratio(air))
        expected.append((air, max(air, min(air + rise, 308.15)), ratio))
    np.testing.assert_allclose(np.column_stack((source, inlet, humidity_ratio)), expected, rtol=1.0e-12)
    assert source[1] == pytest.approx(291.15 + 1.7 + 5.5)  # warmest at 15 h
    assert inlet[1] == source[1]  # the plan is below zero: a pause
    assert humidity_ratio[2] == pytest.approx(0.95 * _saturated_ratio(source[2]))  # dew before dawn
    assert inlet[3] == 308.15  # the heater stops at its cap


def test_air_above_the_cap_enters_unheated_and_keeps_its_humidity() -> None:
    """Return exactly the source air where it exceeds the cap, never colder air, at the humidity ratio of any other heater plan."""
    plan = _schedule(**{"heater.inlet_cap": 280.0})
    np.testing.assert_array_equal(plan.values[:, 1], plan.metadata["source_air_temperature_K"])
    np.testing.assert_array_equal(plan.values[:, 2], _schedule().values[:, 2])


@pytest.mark.parametrize(
    "overrides",
    [
        {"weather.rh_mean": 0.95, "weather.day_half_range": 9.3, "heater.rise_mean": -5.0, "heater.rise_std": 0.0},
        {"weather.T_mean": 280.65, "weather.rh_mean": 0.95, "weather.day_to_day_std": 4.1, "heater.rise_std": 14.0, "heater.timescale": 1.9},
    ],
    ids=("dew-every-night", "fast-heater-in-cold-damp-air"),
)
def test_relative_humidity_stays_below_one_between_the_knots(overrides: dict[str, float]) -> None:
    """Keep the linearly interpolated air below saturation at the widest supports, whose nights reach the dew limit."""
    rows = _schedule(**overrides).values
    fine = np.linspace(0.0, _REGULAR_TIMES[-1], 60 * (len(_REGULAR_TIMES) - 1) + 1)
    between = np.column_stack((fine, *(np.interp(fine, rows[:, 0], rows[:, column]) for column in (1, 2))))

    assert np.max(_relative_humidity(rows)) > 0.94
    assert np.max(_relative_humidity(between)) < 0.96


def test_relative_humidity_refers_to_liquid_water_also_at_frost() -> None:
    """Limit the dew of a night at -6 degC at 0.95 of saturation over supercooled water, where the air is supersaturated over ice."""
    over_water, over_ice = 390.3, 368.1  # Pa at -6 degC after Goff and Gratch, independent of the Magnus relation
    values, calm = _values(**{"weather.T_mean": 274.65, "weather.day_half_range": 7.5}), np.zeros(1)
    source, _inlet, ratio = schedule_service.inlet_air(values, _FIXED, np.asarray([15.0]), weather=calm, heater=calm)  # 3 h, the coldest hour

    vapour = _PRESSURE * ratio[0] / (0.621945 + ratio[0])
    assert source[0] == pytest.approx(267.15)
    assert vapour == pytest.approx(0.95 * over_water, rel=3.0e-3)
    assert vapour > over_ice
    relative = schedule_service.humidity_ratio_to_relative_humidity(ratio, source, pressure=_PRESSURE)
    assert relative[0] == pytest.approx(vapour / over_water, rel=3.0e-3)


def test_the_plan_repeats_for_its_seeds_and_each_process_has_its_own() -> None:
    """Reproduce a plan from its two seeds; another heater seed changes the heating only."""
    first = _schedule()
    np.testing.assert_array_equal(first.values, _schedule().values)

    other = schedule_service.generate_schedule(_values(), {"regular_times": _REGULAR_TIMES, "interval": 1.0}, _FIXED, seeds={**_SEEDS, "heater": 1})
    assert other.metadata["source_air_temperature_K"] == first.metadata["source_air_temperature_K"]
    np.testing.assert_array_equal(other.values[:, 2], first.values[:, 2])
    assert np.any(other.values[:, 1] != first.values[:, 1])


def test_the_processes_have_unit_variance_and_the_configured_correlation_at_every_knot() -> None:
    """Draw processes that are standard normal at the first, middle and last knot alike and correlate by exp(-1) over their time scale."""
    draws = np.stack([schedule_service._smooth_process(seed, correlation_intervals=10.0, size=41) for seed in range(4000)])

    np.testing.assert_allclose(draws[:, (0, 20, 40)].mean(axis=0), 0.0, atol=0.06)
    np.testing.assert_allclose(draws[:, (0, 20, 40)].std(axis=0), 1.0, atol=0.05)
    assert np.mean(draws[:, 15] * draws[:, 25]) == pytest.approx(math.exp(-1.0), abs=0.05)


def _derive_startup(moisture: np.ndarray, y: np.ndarray, *, initial_temperature: float = 293.15) -> schedule_service.InitialEquilibriumStartup:
    return schedule_service.derive_initial_equilibrium_startup(
        moisture, y, initial_temperature=initial_temperature, oswin_parameters=_OSWIN, pressure=_PRESSURE
    )


@pytest.mark.parametrize(
    ("initial_temperature", "inlet_row", "other_row", "target", "humidity_ratio"),
    [
        (293.15, (0.75, 0.80), (0.70, 0.72), 0.775, 0.011301991584801987),
        (288.37, (0.70, 0.752), (0.827, 0.848), 0.726, 0.007788855627705122),
    ],
)
def test_the_start_is_the_equilibrium_mean_of_the_inlet_row(
    initial_temperature: float, inlet_row: tuple[float, float], other_row: tuple[float, float], target: float, humidity_ratio: float
) -> None:
    """Start at the mean of the inlet row, not of the bed or its minimum, and match two full-precision psychrometric references."""
    equilibrium = np.asarray((inlet_row, other_row))
    state = _derive_startup(
        _initial_moisture(equilibrium, initial_temperature=initial_temperature), _y(equilibrium.shape), initial_temperature=initial_temperature
    )
    assert (state.minimum, state.mean, state.maximum) == pytest.approx((inlet_row[0], target, inlet_row[1]), abs=1.0e-12)
    assert (state.cell_count, state.target_relative_humidity) == (2, state.mean)
    assert state.startup_humidity_ratio == pytest.approx(humidity_ratio)


def test_the_startup_refuses_invalid_inputs() -> None:
    """Fail closed for a non-finite or negative moisture, a field whose row 0 is not the inlet row, and a temperature below zero."""
    valid, y = np.full((2, 2), 0.2), _y((2, 2))
    for moisture, coordinates, temperature, message in (
        (np.where(y > 0.1, np.nan, valid), y, 293.15, "moisture"),
        (-valid, y, 293.15, "moisture"),
        (valid, y[::-1], 293.15, "inlet row must be grid row 0 at y = min"),
        (valid, y, -1.0, "must be finite and positive"),
    ):
        with pytest.raises(ValueError, match=message):
            _derive_startup(moisture, coordinates, initial_temperature=temperature)


def test_the_startup_refuses_saturation_and_a_failed_round_trip() -> None:
    """Refuse an inlet-row mean of 1 instead of clipping it, and a start that misses its equilibrium field or its humidity by over the tolerance."""
    moisture, y = _initial_moisture(((0.80, 0.90), (0.70, 0.78)), initial_temperature=293.15), _y((2, 2))

    def scaled(original: Any) -> Any:
        return lambda *args, **kwargs: (1.0 + 1.0e-6) * original(*args, **kwargs)

    def saturated(_original: Any) -> Any:
        return lambda *_args, **_kwargs: np.ones((2, 2))

    for owner, name, replacement, error, message in (
        (domain.moisture, "oswin_equilibrium_relative_humidity", saturated, seeding.InfeasibleDrawError, r"must lie strictly inside \(0, 1\)"),
        (domain.moisture, "oswin_equilibrium_dry_basis_moisture", scaled, ValueError, "inconsistent with the maintained modified-Oswin relation"),
        (schedule_service, "relative_humidity_to_humidity_ratio", scaled, ValueError, "psychrometric round trip failed"),
    ):
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(owner, name, replacement(getattr(owner, name)))
            with pytest.raises(error, match=message):
                _derive_startup(moisture, y)


def test_the_handoff_ramps_from_the_grain_to_the_unchanged_plan() -> None:
    """A 0.5 h ramp gives one row per minute, linear in temperature and relative humidity, and records the inlet-row start and the rejoin."""
    canonical = _schedule()
    knots = canonical.values.copy()
    handoff = _build_handoff(canonical, initial_temperature=293.15, relative_humidity=((0.825, 0.852), (0.841, 0.872)))
    evidence = handoff.metadata["boundary_handoff"]

    # The rejoin lies on the line to the first knot at half its interval; the start is the inlet-row mean at the grain temperature.
    rejoin, target = np.asarray((0.5, *np.mean(knots[:2, 1:], axis=0))), 0.8385
    share = np.arange(31.0) / 30.0
    temperature = 293.15 + share * (rejoin[1] - 293.15)
    vapour = (target + share * (_relative_humidity(rejoin[np.newaxis, :])[0] - target)) * _saturation_pressure(temperature)
    ramp = np.column_stack((share / 2.0, temperature, 0.621945 * vapour / (_PRESSURE - vapour)))
    np.testing.assert_array_equal(canonical.values, knots)
    np.testing.assert_allclose(handoff.values[:31], ramp, rtol=1.0e-12)
    np.testing.assert_array_equal(handoff.values[31:], knots[1:])

    recorded = evidence["startup_ramp"]
    expected = {
        "duration_h": 0.5,
        "initial_temperature_K": 293.15,
        "inlet_row_equilibrium_rh_minimum": 0.825,
        "inlet_row_equilibrium_rh_mean": target,
        "inlet_row_equilibrium_rh_maximum": 0.852,
        "inlet_row_cell_count": 2,
        "startup_target_relative_humidity": target,
        "startup_humidity_ratio_kg_per_kg": ramp[0, 2],
        "continuous_startup_relative_humidity_maximum": target,  # heating only dries the ramp
        "canonical_rejoin_time_h": 0.5,
        "canonical_rejoin_temperature_K": rejoin[1],
        "canonical_rejoin_humidity_ratio_kg_per_kg": rejoin[2],
    }
    assert {name: recorded[name] for name in expected} == pytest.approx(expected, rel=1.0e-12)
    assert recorded["pressure_convention"]["value"] == _PRESSURE
    assert evidence["canonical_regular_grid"] == {"start_h": 0.0, "stop_h": 48.0, "interval_h": 1.0, "node_count": 49}
    assert (evidence["canonical_start_row"], evidence["rejoin_row"]) == (knots[0].tolist(), pytest.approx(rejoin.tolist(), rel=1.0e-15))


def test_the_handoff_refuses_fog_between_two_rows_below_saturation() -> None:
    """Refuse 280 K and 300 K at 98 % relative humidity each: linear in temperature and humidity ratio, the air passes 117 % between them."""
    kelvin = np.asarray((280.0, 280.0, 300.0))
    ratio = schedule_service.relative_humidity_to_humidity_ratio(np.full(3, 0.98), kelvin, pressure=_PRESSURE)
    rows = np.column_stack(((0.0, 1.0, 2.0), kelvin, ratio))

    with pytest.raises(ValueError, match=r"leaves the relative humidity \(0, 1\) at or between its rows: \[0\.\d*, 1\.17\d*\]"):
        _build_handoff(_simple_canonical(rows), initial_temperature=293.15, relative_humidity=((0.825, 0.852), (0.841, 0.872)))


def test_a_ramp_from_warm_wet_grain_to_cool_damp_air_forms_no_fog() -> None:
    """Every ramp row lies between its two end states, where a ramp linear in the humidity ratio would cross saturation."""
    rows = np.asarray([(float(hour), 285.15, 0.0083) for hour in range(3)])
    humidity = ((0.90, 0.94), (0.89, 0.90))
    ramp = _build_handoff(_simple_canonical(rows), initial_temperature=303.15, relative_humidity=humidity, duration_h=1.0 / 6.0).values[:11]

    np.testing.assert_allclose(60.0 * ramp[:, 0], np.arange(11.0), atol=1.0e-12)
    for values in (ramp[:, 1], _relative_humidity(ramp)):
        np.testing.assert_allclose(np.diff(values), (values[-1] - values[0]) / 10.0, rtol=1.0e-6)
    middle = np.asarray([[0.0, *np.mean(ramp[[0, -1], 1:], axis=0)]])
    assert _relative_humidity(middle)[0] > 1.0


@pytest.mark.parametrize(
    "change", [lambda source: source.pop(), lambda source: source.__setitem__(4, 400.0)], ids=("missing-knot", "above-the-inlet")
)
def test_the_handoff_needs_the_source_air_of_every_knot(change: Callable[[list[float]], object]) -> None:
    """Refuse a plan whose source-air temperatures, from which the added heat is computed, do not fit the inlet."""
    plan = _schedule()
    change(plan.metadata["source_air_temperature_K"])

    with pytest.raises(ValueError, match="one source-air temperature per knot"):
        _build_handoff(plan)


@pytest.mark.parametrize(("duration_h", "nodes"), [(1.0, (1.0, 2.0, 3.0)), (1.5, (1.5, 2.0, 3.0))])
def test_startup_ramp_on_or_past_a_knot_replaces_it_and_rejoins_the_knot_schedule(duration_h: float, nodes: tuple[float, ...]) -> None:
    """Write a rejoin on a knot once and drop knots inside the ramp, recorded so that a reader rebuilds every canonical knot."""
    handoff = _build_handoff(_simple_canonical(_KNOT_ROWS), duration_h=duration_h)

    rejoin = round(60.0 * duration_h)
    np.testing.assert_allclose(handoff.values[:rejoin, 0], np.arange(rejoin) / 60.0, atol=1.0e-12)
    np.testing.assert_array_equal(handoff.values[rejoin:, 0], nodes)
    expected = _KNOT_ROWS[1, 1:] if duration_h == 1.0 else np.mean(_KNOT_ROWS[1:3, 1:], axis=0)
    np.testing.assert_allclose(handoff.values[rejoin, 1:], expected, rtol=1.0e-15)
    np.testing.assert_array_equal(handoff.values[rejoin + 1 :], _KNOT_ROWS[2:])
    evidence = handoff.metadata["boundary_handoff"]
    assert evidence["ramp_replaced_canonical_rows"] == [_KNOT_ROWS[1].tolist()]
    clocks = {"knot_times": _KNOT_ROWS[:, 0], "ramp_duration_h": duration_h}
    np.testing.assert_array_equal(schedule_service.canonical_knot_rows(handoff.values, evidence, **clocks), _KNOT_ROWS)
    corrupt = copy.deepcopy(evidence)
    corrupt["ramp_replaced_canonical_rows"][0][1] += 1.0
    with pytest.raises(ValueError, match="rejoin node"):
        schedule_service.canonical_knot_rows(handoff.values, corrupt, **clocks)


def test_decimal_knot_grid_through_a_week_is_admitted() -> None:
    """Admit a 0.3 h knot grid through 168 h in the plan and its handoff despite float64 timestamp roundoff."""
    knots = [0.3 * index for index in range(561)]
    canonical = schedule_service.generate_schedule(_values(), {"regular_times": knots, "interval": 0.3}, _FIXED, seeds=_SEEDS)
    np.testing.assert_array_equal(_build_handoff(canonical).values[30:, 0], [0.5, *knots[2:]])


@pytest.mark.parametrize(
    ("duration_h", "output_count", "message"),
    [(3.0, 13, "end before the last schedule knot"), (0.5, 14, "inside the schedule knot support")],
    ids=["ramp", "output"],
)
def test_the_handoff_refuses_a_ramp_or_an_output_grid_beyond_the_knots(duration_h: float, output_count: int, message: str) -> None:
    contract = {"regular_times": [0.25 * index for index in range(output_count)], "interval": 0.25}
    with pytest.raises(ValueError, match=message):
        _build_handoff(_simple_canonical(_KNOT_ROWS), duration_h=duration_h, output_time_contract=contract)


def test_the_relative_humidity_extremum_between_two_rows_is_found() -> None:
    """Evaluate the nonlinear RH extremum after linear primitive interpolation."""
    rows = np.asarray(((0.0, 306.0, 0.011), (1.0, 296.0, 0.006)))
    minimum, maximum = schedule_service.derived_relative_humidity_extrema(rows[:, 1], rows[:, 2], pressure=_PRESSURE)
    ends = _relative_humidity(rows)
    assert minimum == pytest.approx(np.min(ends))
    assert maximum == pytest.approx(0.3652169067)
    assert maximum > np.max(ends)
