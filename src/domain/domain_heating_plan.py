"""Heat the outside air by an hourly plan and assume the weather that a planner does not know yet.

Responsibilities:
  - Turn outside air and the hourly rise of a heater into the inlet temperature
  - Turn a rule that heats in damp outside air into its hourly rise
  - Continue the weather known up to an hour by that of the last day

Design principles:
  - NumPy arrays in SI units at full hours since the start; the humidity uses the Magnus saturation pressure of the COMSOL inlet conversion
  - The heater never cools, and its inlet cap limits the heater, not the weather
  - Every heater setting is one hourly series, whatever chose it

This module does NOT:
  - Draw weather or heater plans, choose a plan, or build COMSOL tables

Notes:
  Assumed weather:
    An hour of the day that was seen takes its last value. One that was not seen takes the present temperature moved along a cosine day
    of ``DAY_HALF_RANGE_K``, warmest at ``WARMEST_HOUR`` local time, and the present humidity ratio, at most that of
    ``HUMIDITY_LIMIT``. These three are stated design values, not a fit.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import torch

from src.domain import domain_moist_air

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

DAY_HALF_RANGE_K: Final = 5.5
WARMEST_HOUR: Final = 15.0
HUMIDITY_LIMIT: Final = 0.95
_DAY_H: Final = 24


def _saturation_pressure(temperature: np.ndarray) -> np.ndarray:
    """Return the Magnus saturation pressure in Pa."""
    return domain_moist_air.saturation_pressure_magnus(torch.tensor(temperature)).numpy()


def relative_humidity(temperature: ArrayLike, humidity_ratio: ArrayLike, *, pressure: float) -> np.ndarray:
    """Return the relative humidity of air at ``temperature`` in K with ``humidity_ratio`` in kg/kg at ``pressure`` in Pa."""
    ratio = np.asarray(humidity_ratio, dtype=np.float64)
    vapour = pressure * ratio / (domain_moist_air.HUMIDITY_RATIO_CONSTANT + ratio)
    return vapour / _saturation_pressure(np.asarray(temperature, dtype=np.float64))


def rule_rise(outside_temperature: ArrayLike, humidity_ratio: ArrayLike, *, rise_K: float, humidity_above: float, pressure: float) -> np.ndarray:
    """Return the rise in K of a heater that gives ``rise_K`` while the outside relative humidity lies above ``humidity_above``; 0 always heats."""
    return np.where(relative_humidity(outside_temperature, humidity_ratio, pressure=pressure) > humidity_above, rise_K, 0.0)


def heated_inlet(outside_temperature: ArrayLike, rise_K: ArrayLike, *, inlet_cap: float) -> np.ndarray:
    """Return the inlet temperature in K of outside air heated by ``rise_K`` to at most ``inlet_cap``; warmer outside air passes unheated."""
    outside = np.asarray(outside_temperature, dtype=np.float64)
    return np.maximum(outside, np.minimum(outside + np.asarray(rise_K, dtype=np.float64), inlet_cap))


def assumed_weather(
    outside_temperature: np.ndarray, humidity_ratio: np.ndarray, hour: int, *, start_hour: float, pressure: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the weather a planner assumes at ``hour``: the given one up to this hour, then the last value of the same hour of the day.

    Parameters
    ----------
    outside_temperature, humidity_ratio : numpy.ndarray
        Outside air at the full hours since the start in K and kg/kg; nothing after ``hour`` is used.
    hour : int
        Last known hour.
    start_hour : float
        Local time at the start in h.
    pressure : float
        Reference pressure in Pa of the humidity conversion.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Temperature in K and humidity ratio in kg/kg at the same hours.

    """
    hours = np.arange(outside_temperature.size)
    day = DAY_HALF_RANGE_K * np.cos(2.0 * np.pi * (hours + start_hour - WARMEST_HOUR) / _DAY_H)
    temperature = outside_temperature[hour] + day - day[hour]
    vapour = HUMIDITY_LIMIT * _saturation_pressure(temperature)
    ratio = np.minimum(humidity_ratio[hour], domain_moist_air.HUMIDITY_RATIO_CONSTANT * vapour / (pressure - vapour))
    # The same hour of the day on the last day that is known, negative where there was none.
    seen = np.where(hours <= hour, hours, hours - _DAY_H * np.ceil((hours - hour) / _DAY_H).astype(int))
    last = np.maximum(seen, 0)
    return np.where(seen >= 0, outside_temperature[last], temperature), np.where(seen >= 0, humidity_ratio[last], ratio)
