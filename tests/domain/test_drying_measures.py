"""Protect the practical measures of a drying case against hand-calculated values.

Responsibilities:
  - Check heat and fan energy of a constant plan, that the heater supplies only what the fan leaves, that air below the source
    temperature takes no heat back, where heating starts inside an interval, and that a heater pulse between two states counts
  - Check damp-air hours, mean and longest, of two unequal cells, one at exactly the humidity limit, up to an end between two states
  - Check dry-air exposure and moisture gap of two unequal cells, one at exactly the humidity limit, up to an end between two states
  - Check that a field linear in time gives one result at every state interval, also without a crossing
  - Check the used share of the lag phase before mould grows, and the energies up to many hours against those up to each

Design principles:
  - Expected values are worked out by hand in the comments, never with the functions under test
  - States are two cells of different dry mass, so a plain mean fails

This module does NOT:
  - Compare with COMSOL or test how the Evaluation selects the end of a case
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import domain

measures = domain.drying_measures

_RHO = np.array([[600.0, 200.0]])  # dry-mass shares 0.75 and 0.25


def _conditions(hours: list[float], T_in: list[float], *, T_source: float = 293.15, gauge_pressure: float = 100.0) -> measures.CaseConditions:
    """Return inlet air of 10 g/kg at 0.1 m^3/s over a source of constant temperature, below a bed of two equal cells."""
    times = np.asarray(hours)
    return measures.CaseConditions(
        hours=times,
        T_in=np.asarray(T_in),
        omega_in=np.full(times.shape, 0.01),
        T_source=np.full(times.shape, T_source),
        volume_flow=0.1,
        gauge_pressure=gauge_pressure,
        p_ref=101325.0,
        rho_bu_dry=_RHO,
        cell_weights=np.ones_like(_RHO),
        f_surf=0.25,
    )


def _states(gaps: list[float], humidities: list[float], *, moisture: float = 0.16, celsius: float = 20.0) -> np.ndarray:
    """Return states of constant total grain water: cell 0 has the given gap in kg/m^3 and humidity, cell 1 no gap and humid air."""
    water = moisture / (1.0 - moisture) * _RHO
    first = np.array([[1.0, 0.0]])
    rows = [
        (np.full(_RHO.shape, celsius + 273.15), np.array([[humidity, 0.7]]), water - 0.75 * gap * first, water + 0.25 * gap * first)
        for gap, humidity in zip(gaps, humidities, strict=True)
    ]
    return np.asarray(rows, dtype=np.float32)


def _measure(states: np.ndarray, hours: list[float], *, end_h: float) -> dict[str, float | None]:
    """Return the measures of the two-cell bed under a constant plan."""
    return measures.case_measures(states, np.asarray(hours), _conditions([0.0, 200.0], [303.15, 303.15]), end_h=end_h)


def test_energy_of_a_constant_plan_is_the_heated_flow_and_the_fan_work_up_to_the_end() -> None:
    """
    Warming 0.1 m^3/s by 10 K for 5 of 10 h: rho cp is 1.1588 kg/m^3 times 1014.4 J/(kg K), so 5.877 kWh, 0.125 of them from the fan.

    The vapour's mole fraction is 0.01 / 0.631945 of 101325 / 101425. The fan takes 100 Pa times 0.1 m^3/s over 0.4, 25 W.
    """
    heat, fan = measures.plan_energy(_conditions([0.0, 10.0], [303.15, 303.15]), 5.0)
    assert heat == pytest.approx(5.752, rel=1e-3)
    assert fan == pytest.approx(0.125)


@pytest.mark.parametrize(
    ("share", "heat_kwh"),
    [pytest.param(0.5, 0.0, id="smaller"), pytest.param(1.0, 0.0, id="equal"), pytest.param(2.0, 0.5, id="larger")],
)
def test_the_heater_supplies_only_what_the_warmth_of_the_fan_leaves_of_a_pulse(share: float, heat_kwh: float) -> None:
    """
    At 2000 Pa the fan takes 500 W, which warm the flow by 4.175 K, as rho cp is 1.1805 kg/m^3 times 1014.4 J/(kg K).

    A pulse of 1 h by half of this rise or by all of it needs no heater, one by twice the rise the 500 W the fan does not give.
    """
    case = _conditions([0.0, 1.0], [303.15, 303.15], T_source=303.15 - share * 4.175, gauge_pressure=2000.0)
    heat, fan = measures.plan_energy(case, 1.0)
    assert fan == pytest.approx(0.5)
    assert heat == pytest.approx(heat_kwh, abs=1e-3)


def test_inlet_air_below_the_source_temperature_gives_no_heat_back() -> None:
    """The first hour of a start-up ramp from the bed temperature lies below the source air: only the second hour is heated."""
    ramp, _fan = measures.plan_energy(_conditions([0.0, 1.0, 2.0], [283.15, 293.15, 303.15]), 2.0)
    second, _fan = measures.plan_energy(_conditions([0.0, 1.0], [293.15, 303.15]), 1.0)
    assert ramp == pytest.approx(second)
    assert ramp > 0.0


def test_heat_starts_and_stops_where_the_plan_asks_for_more_than_the_fan_gives_inside_an_interval() -> None:
    """
    The inlet rises from 5 K below to 5 K above the source in the first hour and falls back in the second.

    At 298.15 K rho cp is 1.1782 kg/m^3 times 1014.1 J/(kg K): 5 K take 597.4 W at 1 h, 25 of them from the fan, which warms the air
    by 0.209 K there and by 0.202 K at 288.15 K. So the heater starts at 5.202 / 9.993 = 0.5206 h, stops at 1.4794 h and gives two
    triangles of 0.4794 h and 572.4 W, 0.2744 kWh. Without pressure there is no fan: at 303.15 K 10 K take 1174.3 W.
    """
    case = _conditions([0.0, 1.0, 2.0], [288.15, 298.15, 288.15])
    assert measures.plan_energy(case, 0.52)[0] == pytest.approx(0.0, abs=1e-12)
    assert measures.plan_energy(case, 2.0)[0] == pytest.approx(0.2744, rel=1e-3)
    # One rounding step below the source at 100 h, the crossing rounds onto that node: one triangle over the last hour remains.
    late = _conditions([0.0, 100.0, 101.0], [293.15, math.nextafter(293.15, 0.0), 303.15], gauge_pressure=0.0)
    assert measures.plan_energy(late, 101.0)[0] == pytest.approx(0.5872, rel=1e-3)


def test_a_heater_pulse_between_two_states_counts_because_heat_and_fan_follow_the_schedule() -> None:
    """
    The inlet peaks 10 K above the source at 1 h, between the only states at 0 and 2 h, where the heater is off.

    10 K take 1175.4 W there, 25 of them from the fan, which gives the first 0.206 K alone up to 0.0206 h: two triangles of 0.9794 h
    and 1150.4 W are 1.1267 kWh, as with hourly states; a sum over the 2 h step would give none.
    """
    plan = _conditions([0.0, 1.0, 2.0], [293.15, 303.15, 293.15])
    for hours in ([0.0, 2.0], [0.0, 1.0, 2.0]):
        result = measures.case_measures(_states([0.0] * len(hours), [0.5] * len(hours)), np.asarray(hours), plan, end_h=2.0)
        assert result["heat_kwh"] == pytest.approx(1.1267, rel=1e-3)
        assert result["fan_kwh"] == pytest.approx(0.05)


def test_the_energy_up_to_many_hours_is_that_of_each_hour_alone() -> None:
    """The ends lie on nodes, between them, and before, at and after the crossings where the heater starts and stops."""
    case = _conditions([0.0, 1.0, 2.0, 4.0], [288.15, 298.15, 288.15, 303.15])
    ends, energy = np.array([0.0, 0.3, 0.8, 1.0, 1.6, 2.0, 3.7, 4.0]), measures.energy_curve(case)
    np.testing.assert_allclose(energy(ends), [sum(measures.plan_energy(case, end)) for end in ends], rtol=1e-12, atol=1e-12)
    assert energy(3.7) == energy(ends)[-2]


def test_the_used_lag_phase_grows_with_warmth_and_humidity_from_the_damp_limit_on() -> None:
    """
    At 20 °C, ln d is 3.3756 at 80 % and 0.2059 at 100 %, the most a humidity counts: 29.24 and 1.2286 days.

    The integral ends at 3 h, between two states; air at 69 % uses nothing.
    """
    humidity = np.array([[[0.8, 1.2, 0.69]]] * 3)
    used = measures.mould_lag_used(np.full(humidity.shape, 293.15), humidity, np.array([0.0, 2.0, 4.0]), 3.0)
    assert used[0].tolist() == pytest.approx([3.0 / (24.0 * 29.24), 3.0 / (24.0 * 1.2286), 0.0], rel=1e-3)


def test_damp_air_hours_are_the_dry_mass_mean_and_the_longest_cell_above_the_limit_up_to_the_end() -> None:
    """
    States at 0, 2 and 4 h, target crossed at 3 h: they weigh 1, 1 + 0.75 and 0.25 h, as the last step is cut in half.

    Cell 1 holds 25 % of the dry mass. Its air is above 70 % at 0 and 4 h and below at 2 h, so it spends 1 + 0.25 = 1.25 h in damp
    air, the longest of the bed; cell 0 stays at exactly 70 %, which does not count. The mean is 0.25 x 1.25 = 0.3125 h.
    """
    states = _states([0.0] * 3, [0.7] * 3).astype(np.float64)
    states[:, 1, 0, 0] = 0.70  # the limit itself, which float32 would round below it
    states[:, 1, 0, 1] = [0.8, 0.6, 0.8]
    result = _measure(states, [0.0, 2.0, 4.0], end_h=3.0)
    assert result["damp_air_hours"] == pytest.approx(0.3125)
    assert result["damp_air_hours_max"] == pytest.approx(1.25)


def test_grain_measures_weigh_cells_by_dry_mass_and_cut_the_last_step_at_the_end() -> None:
    """
    States at 0, 2 and 4 h, target crossed at 3 h: they weigh 1, 1 + 0.75 and 0.25 h, as the last step is cut in half.

    Cell 0 holds 75 % of the dry mass. Its air is dry at 2 h alone, so 0.75 x 1.75 h; cell 1 stays at exactly 40 %, which does not
    count. The gap of cell 0 is 10 points for 2 h, then falls to 0 at 4 h, so 5 at 3 h: 0.75 (20 + 7.5) / 3 = 6.875 points.
    """
    states = _states([60.0, 60.0, 0.0], [0.5, 0.3, 0.5]).astype(np.float64)
    states[:, 1, 0, 1] = 0.40  # the limit itself, which float32 would round above it
    result = _measure(states, [0.0, 2.0, 4.0], end_h=3.0)
    assert result["end_h"] == 3.0
    assert result["dry_air_hours"] == pytest.approx(0.75 * 1.75)
    assert result["moisture_gap_points"] == pytest.approx(6.875, rel=1e-5)


@pytest.mark.parametrize("step", [0.25, 4.0])
@pytest.mark.parametrize("end_h", [9.5, 12.0], ids=["crossing-inside-a-step", "never-finished"])
def test_a_gap_linear_in_time_gives_one_mean_at_every_state_interval(step: float, end_h: float) -> None:
    """The gap of cell 0 falls from 12 points at 0 h to 0 at 12 h, so its mean up to the end is 12 - end / 2, weighted by 0.75."""
    hours = np.arange(0.0, 12.0 + step / 2.0, step)
    states = _states((72.0 - 6.0 * hours).tolist(), [0.5] * hours.size)
    result = _measure(states, hours.tolist(), end_h=end_h)
    assert result["end_h"] == end_h
    assert result["moisture_gap_points"] == pytest.approx(0.75 * (12.0 - end_h / 2.0), rel=1e-5)
    assert result["dry_air_hours"] == 0.0
