"""Check the heating rule, the inlet cap and the assumed weather against hand-set outside air.

Responsibilities:
  - Check a rule at its humidity threshold and the heater at the inlet cap
  - Check that the assumed weather repeats the last known day, follows the cosine day before one is known and never reads later air

Design principles:
  - The expected humidity comes from the Magnus formula written out here, not from the module under test

This module does NOT:
  - Check COMSOL tables or replays
"""

import math

import numpy as np
import pytest

from src import domain

_PRESSURE = 101325.0


def _humidity_ratio(relative_humidity: float, temperature: float) -> float:
    celsius = temperature - 273.15
    vapour = relative_humidity * 610.94 * math.exp(17.625 * celsius / (celsius + 243.04))
    return 0.621945 * vapour / (_PRESSURE - vapour)


def test_a_rule_heats_above_its_threshold_up_to_the_cap() -> None:
    outside = np.array([288.15, 288.15, 300.15, 306.15])
    ratio = np.array([_humidity_ratio(phi, T) for phi, T in zip((0.49, 0.51, 0.8, 0.8), outside, strict=True)])
    rise = domain.heating_plan.rule_rise(outside, ratio, rise_K=6.0, humidity_above=0.5, pressure=_PRESSURE)
    assert rise.tolist() == [0.0, 6.0, 6.0, 6.0]
    # Below the threshold off, above it on, then limited by the cap; outside air above the cap passes unheated.
    inlet = domain.heating_plan.heated_inlet(outside, rise, inlet_cap=303.15)
    np.testing.assert_allclose(inlet, [288.15, 294.15, 303.15, 306.15], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("hour", [2, 30])
def test_the_assumed_weather_repeats_the_known_day_and_else_follows_the_cosine_day(hour: int) -> None:
    """The air after the hour is NaN, so reading it would show; the start is at 10 h local time, so hour 5 is the warmest of the day."""
    temperature, ratio = 285.0 + 0.1 * np.arange(60.0), np.full(60, _humidity_ratio(0.9, 285.0))
    temperature[hour + 1 :] = ratio[hour + 1 :] = np.nan
    assumed, humid = domain.heating_plan.assumed_weather(temperature, ratio, hour, start_hour=10.0, pressure=_PRESSURE)
    np.testing.assert_array_equal(assumed[: hour + 1], temperature[: hour + 1])
    if hour == 30:
        assert assumed[[31, 54, 55]].tolist() == temperature[[7, 30, 7]].tolist()
        assert humid[31:].tolist() == [ratio[0]] * 29
        return
    warmest = temperature[2] + 5.5 * (1.0 - math.cos(math.radians(45.0)))
    assert assumed[[5, 24, 26]] == pytest.approx([warmest, temperature[0], temperature[2]])
    # The coldest hour, 3 h local time, cannot hold the present humidity.
    assert humid[[5, 17]] == pytest.approx([ratio[0], _humidity_ratio(0.95, warmest - 11.0)], rel=1e-3)
