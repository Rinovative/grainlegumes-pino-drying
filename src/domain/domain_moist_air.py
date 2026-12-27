"""Evaluate the moist-air properties of the transient COMSOL template as differentiable torch functions.

Responsibilities:
  - Hold the constants of the template's dry air, steam, saturation pressure and inlet conversion
  - Evaluate saturation, vapour content, density, heat capacity and conductivity of moist air at local states

Design principles:
  - Formulas and coefficients are those the transient template solves, in SI units and kelvin
  - One implementation serves the drying residuals, the own solver, the practical measures and the case QA of Generation, so a change
    of a property moves the code identity of every result it shapes

This module does NOT:
  - Check inputs, own bed or grain properties, or evaluate residuals
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from src.domain import domain_moisture

if TYPE_CHECKING:
    from torch import Tensor

DRY_AIR_MOLAR_MASS = 0.02897  # kg/mol, template material mat1
CELSIUS_OFFSET = 273.15
# COMSOL saturation pressure (Heat Transfer Module Eq. 4-29): 610.7 Pa * 10^(7.5 (T - 273.15) / (T - 35.85)).
PSAT_REFERENCE = 610.7
PSAT_EXPONENT = 7.5
PSAT_TEMPERATURE_OFFSET = 35.85
# Magnus saturation pressure and humidity-ratio constant of the template's inlet conversion.
MAGNUS_REFERENCE = 610.94
MAGNUS_FACTOR = 17.625
MAGNUS_OFFSET = 243.04
HUMIDITY_RATIO_CONSTANT = 0.621945
# Built-in Air polynomials of template material mat1 in kelvin, lowest order first.
DRY_AIR_HEAT_CAPACITY_COEFFICIENTS = (1047.63657, -0.372589265, 9.45304214e-4, -6.02409443e-7, 1.2858961e-10)
AIR_CONDUCTIVITY_COEFFICIENTS = (-0.00227583562, 1.15480022e-4, -7.90252856e-8, 4.11702505e-11, -7.43864331e-15)
# Validity range in K of those polynomials; both saturation-pressure forms stay finite and positive inside it.
AIR_TEMPERATURE_RANGE = (200.0, 1600.0)
STEAM_HEAT_CAPACITY = 1865.0  # J/(kg K), ideal-gas steam near 300 K (assumption)
_LN_10 = math.log(10.0)


def _polynomial(T: Tensor, coefficients: tuple[float, ...]) -> Tensor:
    """Evaluate a polynomial with lowest-order-first coefficients by Horner's rule."""
    result = torch.full_like(T, coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        result = result * T + coefficient
    return result


def saturation_pressure(T: Tensor) -> Tensor:
    """Return COMSOL's saturation pressure in Pa at temperature ``T`` in K."""
    return PSAT_REFERENCE * torch.exp(_LN_10 * PSAT_EXPONENT * (T - CELSIUS_OFFSET) / (T - PSAT_TEMPERATURE_OFFSET))


def saturation_pressure_magnus(T: Tensor) -> Tensor:
    """Return the Magnus saturation pressure in Pa of the template's inlet conversion."""
    celsius = T - CELSIUS_OFFSET
    return MAGNUS_REFERENCE * torch.exp(MAGNUS_FACTOR * celsius / (celsius + MAGNUS_OFFSET))


def saturation_concentration(T: Tensor) -> Tensor:
    """Return the saturation vapour concentration ``p_sat / (R T)`` in mol/m^3."""
    return saturation_pressure(T) / (domain_moisture.MOLAR_GAS_CONSTANT * T)


def saturation_concentration_log_slope(T: Tensor) -> Tensor:
    """Return ``d ln(c_sat) / dT`` in 1/K."""
    return _LN_10 * PSAT_EXPONENT * (CELSIUS_OFFSET - PSAT_TEMPERATURE_OFFSET) / (T - PSAT_TEMPERATURE_OFFSET).square() - 1.0 / T


def vapour_density(phi: Tensor, T: Tensor, M_v: float) -> Tensor:
    """Return the vapour mass concentration ``rho_v = M_v phi c_sat(T)`` in kg/m^3."""
    return M_v * phi * saturation_concentration(T)


def vapour_mole_fraction(phi: Tensor, T: Tensor, p_abs: Tensor) -> Tensor:
    """Return ``X_v = phi p_sat(T) / p_A`` for absolute pressure ``p_abs`` in Pa."""
    return phi * saturation_pressure(T) / p_abs


def moist_air_density(phi: Tensor, T: Tensor, p_abs: Tensor, M_v: float) -> Tensor:
    """Return the ideal-gas moist-air density ``p_A (M_a X_a + M_v X_v) / (R T)`` in kg/m^3."""
    X_v = vapour_mole_fraction(phi, T, p_abs)
    return p_abs / (domain_moisture.MOLAR_GAS_CONSTANT * T) * (DRY_AIR_MOLAR_MASS * (1.0 - X_v) + M_v * X_v)


def dry_air_heat_capacity(T: Tensor) -> Tensor:
    """Return the template's dry-air ``C_p,a(T)`` in J/(kg K)."""
    return _polynomial(T, DRY_AIR_HEAT_CAPACITY_COEFFICIENTS)


def air_conductivity(T: Tensor) -> Tensor:
    """Return the template's dry-air conductivity ``k_air(T)`` in W/(m K)."""
    return _polynomial(T, AIR_CONDUCTIVITY_COEFFICIENTS)


def moist_air_heat_capacity(phi: Tensor, T: Tensor, p_abs: Tensor, M_v: float) -> Tensor:
    """Return the mass-weighted mixture ``C_p,g = (M_a X_a C_p,a + M_v X_v C_p,v) / M_m`` in J/(kg K)."""
    X_v = vapour_mole_fraction(phi, T, p_abs)
    X_a = 1.0 - X_v
    molar_mass = X_a * DRY_AIR_MOLAR_MASS + X_v * M_v
    return (DRY_AIR_MOLAR_MASS * X_a * dry_air_heat_capacity(T) + M_v * X_v * STEAM_HEAT_CAPACITY) / molar_mass
