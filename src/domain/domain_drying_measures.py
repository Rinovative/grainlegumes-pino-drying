"""Evaluate the practical measures of one drying case: energy, damp-air and dry-air exposure and moisture gap.

Responsibilities:
  - Integrate the heat of the heater, which the fan's own heat reduces, and the fan work of a plan up to the end of a case
  - Integrate the hours in damp air and in dry air and the core-surface moisture gap of the grain
  - Give the share of the lag phase before mould grows that an hour at a temperature and humidity uses up

Design principles:
  - One trapezoidal rule integrates every quantity, its last step cut at the end by the linear interpolation of the drying time
  - The grain measures follow the times of the states, heat and fan the nodes of the inlet schedule: the plan is known exactly and
    is the same for reference and prediction, and a sum over the model steps would miss a pulse between them; the heat also has a
    node where the heater starts or stops
  - Reference and prediction pass the same functions, whatever the interval of their states
  - Grain measures weigh cells by dry mass and keep the sign of predicted water; a value without a finite number is ``None``,
    never a clipped one

This module does NOT:
  - Read files, find the end of a case or know which states are predicted
  - Prove the absence of mould or predict cracks: the measures compare cases and plans

Notes:
  Damp air:
    Moulds start to grow in air above 65 to 70 % relative humidity, whatever the product. The same humidity belongs to very
    different moistures (oil-rich seeds hold much less water than cereals or pulses), so the humidity and not the moisture is the
    measure common to every grain. FAO, Manual of the prevention of post-harvest grain losses, sections 2.2.5 and 2.2.6,
    https://www.fao.org/4/X5065E/x5065e04.htm: «Fungi start growing at an r.h. of above 65-70%. The safe moisture contents for
    foodstuffs for long-term storage are therefore those which provide an equilibrium at a r.h. of 65-70%.» (read on 24 December
    2026). 70 % is the upper end of that range. The hours are an exposure, not a prediction of mould: growth also needs time and
    warmth and is slower in cool grain, which the hours do not weigh.
  Mould lag phase:
    ``mould_lag_share`` weighs warmth and time. Its days ``d`` are our fit to the logarithm of the ten lags of table 2 in
    Wawrzyniak 2021, Food and Bioprocess Technology 14, 298-309: bulk barley at 12 to 30 °C and a water activity of 0.78 to 0.96.
    Legumes, states outside this range, and adding the shares of changing conditions are assumptions.
  Fan heat:
    The motor stands in the air stream, a stated assumption, so all electric power of the fan ends as heat in the inlet air. The
    inlet temperature of a plan is that after fan and heater; with the heater off the real air would be warmer by the fan rise
    ``gauge_pressure / (FAN_EFFICIENCY rho cp)``, which the model leaves out.
  Dry air:
    Beans crack in dry air. 40 % is advice for soybeans: Maier 1993 (Purdue GQ-16) to avoid splits, NDSU 2022 for food and seed
    beans; NDSU 2017 reports 30 % cracked seed coats at 30 % humidity and 50 % at 20 %. It is the upper end of the 30 to 40 %
    recommended for chickpea down to 9 % moisture, whose pea-shaped seeds split in fast drying at 15 °C and 15 % (Rao, Mengesha
    and Pundir 1990). Lentils showed no visible cracks at 4 % (Tang and Sokhansanj 1993), and nothing was found for peas. Otten,
    Brown and Reid 1984 found the damage of white beans to grow as the humidity falls from 30 to 10 % and to be negligible above.
  Moisture gap:
    Difference of the model's two water compartments, so a comparison between plans within this model only.

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

from . import domain_moist_air as moist_air

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# Every measure of a case by name, after the end in h they are integrated to: energies in kWh, the exposures
# in h, the gap in points dry basis.
MEASURES: Final = ("end_h", "heat_kwh", "fan_kwh", "damp_air_hours", "damp_air_hours_max", "dry_air_hours", "moisture_gap_points")
FAN_EFFICIENCY: Final = 0.4  # stated design value of fan and motor together
DAMP_AIR_HUMIDITY: Final = 0.70  # upper end of the 65 to 70 % above which moulds grow (Notes)
DRY_AIR_HUMIDITY: Final = 0.40
_WATER_MOLAR_MASS: Final = moist_air.HUMIDITY_RATIO_CONSTANT * moist_air.DRY_AIR_MOLAR_MASS  # the ratio the inlet humidity is defined with


def mould_lag_share(temperature: Any, humidity: Any) -> Any:
    """
    Return the share of the lag phase before mould grows that one hour at this state uses up, for NumPy arrays or torch tensors.

    ``1 / (24 d)`` with ``ln d = 18.4342 - 0.1190 (T - 273.15) - 15.8483 phi`` for ``temperature`` in K and the relative ``humidity``,
    which counts as 1 at most; 0 below ``DAMP_AIR_HUMIDITY``. Summed over the hours, 1 is a used-up lag phase (module Notes).
    """
    log_days = 18.4342 - 0.1190 * (temperature - moist_air.CELSIUS_OFFSET) - 15.8483 * humidity.clip(max=1.0)
    return (humidity >= DAMP_AIR_HUMIDITY) * math.e**-log_days / 24.0  # the power of e takes both array types


@dataclass(frozen=True, slots=True, eq=False)
class CaseConditions:
    """
    Hold the inlet air, the airflow and the grain bed of one case.

    ``hours`` are the nodes in h of the piecewise linear inlet and source air, ``T_in``, ``omega_in`` and ``T_source`` the inlet
    temperature in K, the humidity ratio in kg/kg and the temperature of the unheated source air in K there; ``volume_flow`` in
    m^3/s, the mean ``gauge_pressure`` at the inlet and the reference pressure ``p_ref`` in Pa are constant. The dry bulk density
    ``rho_bu_dry`` in kg/m^3 times the area weight ``cell_weights`` weighs the cells ``[Y, X]``; ``f_surf`` is the surface share of
    the grain water.
    """

    hours: np.ndarray
    T_in: np.ndarray
    omega_in: np.ndarray
    T_source: np.ndarray
    volume_flow: float
    gauge_pressure: float
    p_ref: float
    rho_bu_dry: np.ndarray
    cell_weights: np.ndarray
    f_surf: float


def _sample_weights(hours: np.ndarray, end_h: float) -> np.ndarray:
    """Return each sample's weight in h in the integral of the samples' linear interpolant from the first one to ``end_h``."""
    steps = np.diff(hours)
    widths = np.clip(end_h - hours[:-1], 0.0, steps)
    later = widths**2 / (2.0 * steps)
    return np.append(widths - later, 0.0) + np.append(0.0, later)


def mould_lag_used(temperature: np.ndarray, humidity: np.ndarray, hours: np.ndarray, end_h: float) -> np.ndarray:
    """Return the share of the lag phase each cell of ``[time, ...]`` states at ``hours`` has used up at ``end_h`` (:func:`mould_lag_share`)."""
    return np.tensordot(_sample_weights(hours, end_h), mould_lag_share(temperature.astype(np.float64), humidity.astype(np.float64)), axes=1)


def _plan_power(case: CaseConditions) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the nodes in h of the heater's power, linear between them, its values in W there and the constant power of the fan in W."""
    T_in, omega_in = (torch.tensor(values, dtype=torch.float64) for values in (case.T_in, case.omega_in))
    phi = case.p_ref * omega_in / (moist_air.HUMIDITY_RATIO_CONSTANT + omega_in) / moist_air.saturation_pressure_magnus(T_in)
    air = (phi, T_in, torch.full_like(T_in, case.p_ref + case.gauge_pressure), _WATER_MOLAR_MASS)
    capacity = (moist_air.moist_air_density(*air) * moist_air.moist_air_heat_capacity(*air)).numpy()
    # What the heater adds to the rise by the fan, whose power over the heat capacity of the flow does not depend on the volume flow.
    rise = case.T_in - case.T_source - case.gauge_pressure / (FAN_EFFICIENCY * capacity)
    turns = np.flatnonzero(rise[:-1] * rise[1:] < 0.0)
    # Where the difference changes sign the clipped power has a node of zero; the union drops one that rounds onto a schedule node.
    hours = np.union1d(case.hours, case.hours[turns] + np.diff(case.hours)[turns] * rise[turns] / (rise[turns] - rise[turns + 1]))
    heating_w = case.volume_flow * np.interp(hours, case.hours, capacity) * np.maximum(np.interp(hours, case.hours, rise), 0.0)
    return hours, heating_w, case.gauge_pressure * case.volume_flow / FAN_EFFICIENCY


def plan_energy(case: CaseConditions, end_h: float) -> tuple[float, float]:
    """
    Return the heat the heater supplies to the inlet air and the electric work of the fan up to ``end_h``, both in kWh.

    The fan works at ``FAN_EFFICIENCY`` and all its power warms the air first (module Notes), so the heater supplies the rest,
    ``max(rho cp V (T_in - T_source) - P_fan, 0)`` with the moist air of the inlet state. Air that the plan leaves cooler than
    source and fan would make it, as in the start-up ramp from the bed temperature, counts as unheated, never as a gain; heating
    starts and stops where this difference crosses zero, also between nodes. Both are integrated over the nodes of the plan,
    whatever the times of the states.
    """
    hours, heating_w, fan_w = _plan_power(case)
    return float(_sample_weights(hours, end_h) @ heating_w) / 1e3, fan_w * end_h / 1e3


def energy_curve(case: CaseConditions) -> Callable[[Any], Any]:
    """Return the energy of heater and fan together in kWh as a function of one end in h or an array of them, as :func:`plan_energy` gives it."""
    hours, heating_w, fan_w = _plan_power(case)
    steps, slope = np.diff(hours), np.diff(heating_w) / np.diff(hours)
    before = np.append(0.0, np.cumsum(0.5 * steps * (heating_w[1:] + heating_w[:-1])))

    def energy_kwh(ends_h: Any) -> Any:
        node = np.clip(np.searchsorted(hours, ends_h, side="right") - 1, 0, steps.size - 1)
        into = ends_h - hours[node]
        return (before[node] + into * (heating_w[node] + 0.5 * into * slope[node]) + fan_w * ends_h) / 1e3

    return energy_kwh


def case_measures(states: Iterable[np.ndarray], hours: np.ndarray, case: CaseConditions, *, end_h: float) -> dict[str, float | None]:
    """
    Return every measure of ``MEASURES`` for one trajectory from 0 h up to ``end_h``.

    Parameters
    ----------
    states : Iterable[numpy.ndarray]
        States ``[4, Y, X]`` in the order T (K), relative humidity, surface and internal grain water (kg/m^3), one per time.
    hours : numpy.ndarray
        Strictly increasing times of the states in h, the first at 0.
    case : CaseConditions
        Inlet air, airflow and bed of the case.
    end_h : float
        End of the integrals in h: the drying time, else the last time.

    Returns
    -------
    dict[str, float | None]
        ``end_h``; ``heat_kwh`` and ``fan_kwh`` of :func:`plan_energy`; the dry-mass mean and the largest hours of a cell in air
        above ``DAMP_AIR_HUMIDITY``; the dry-mass mean hours in air below ``DRY_AIR_HUMIDITY``; the time mean of the dry-mass mean
        of internal minus surface moisture in points dry basis. ``None`` where a value is not finite, as for a case that ends at 0 h.

    """
    rho = case.rho_bu_dry
    dry_mass = case.cell_weights * rho / np.sum(case.cell_weights * rho)
    damp_air, dry_air, gap = np.zeros(rho.shape), 0.0, 0.0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for weight, state in zip(_sample_weights(hours, end_h), states, strict=True):
            if weight > 0.0:
                _, humidity, surface, internal = np.asarray(state, dtype=np.float64)
                damp_air += weight * (humidity > DAMP_AIR_HUMIDITY)
                dry_air += weight * np.sum(dry_mass[humidity < DRY_AIR_HUMIDITY])
                gap += weight * np.sum(dry_mass * (internal - surface) / rho)
        grain = (np.sum(dry_mass * damp_air), np.max(damp_air), dry_air, 100.0 * np.divide(gap, end_h))
    values = (end_h, *plan_energy(case, end_h), *grain)
    return {name: float(value) if np.isfinite(value) else None for name, value in zip(MEASURES, values, strict=True)}
