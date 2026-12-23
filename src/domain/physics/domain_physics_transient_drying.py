"""Evaluate the residuals of the transient COMSOL drying equations on gridded torch states.

Responsibilities:
  - Provide differentiable moist-air, bed and grain-moisture property functions of the transient template
  - Name the signed two-way sorption law a Source must record for these equations to apply
  - Split the vapour, heat, surface-water, internal-water and total-water equations into storage and operator parts,
    evaluating only the equations a caller requests
  - Evaluate diffusion as a compact conservative face-flux divergence on local differences
  - Evaluate the wall, inlet and outlet boundary residuals on the grid edges, corners excluded
  - Check inputs against the dtype, shape and physical-domain contract, also for a caller that checks states on its own
  - Build the typed fixed physical values from the resolved ``scientific_fixed_values`` mapping

Design principles:
  - Equations, coefficients and signs are those the transient template solves, in strong form, SI units and kelvin
  - Time derivatives come from the caller; every spatial stencil combines local differences in metres
  - The residual entry points refuse unfit backends and misshaped, non-finite or singular inputs before evaluating;
    a non-finite or out-of-domain input raises ``DryingDomainError``, a structural violation a plain error
  - A requested equation has the value of the full evaluation; parts several equations share are evaluated once
  - Every assumption about an undocumented COMSOL detail is one named constant or argument

This module does NOT:
  - Choose a time discretization, residual scales, crops, reductions or loss weights
  - Bind task channel names, read configuration files or select derivative backends
  - Own the modified-Oswin expression, which ``domain_moisture`` holds for every caller, or its numpy moisture conversions

Notes:
  Grid:
    Fields are ``[batch, y, x]``, y (axis -2) from the inlet (y = 0) to the outlet, x (axis -1) from the left to the right wall.
    Per-case scalars and inlet values are exactly ``[batch, 1, 1]``; derivative backends act on the trailing (y, x) axes.
  Interior residuals R = storage(state, d_t state) + operator(state):
    vapour  eps M_v [c_sat d_t phi + chi phi c_sat' d_t T] + u . grad rho_v - div(rho_g D_eff grad omega_v) - m_evap
    heat    (rho C_p)_eff d_t T + rho_g C_p,g u . grad T - div(k_eff grad T) + h_fg m_evap
    surface f_s d_t w_s - j_int + m_evap;  internal (1 - f_s) d_t w_i + j_int
    total   the sum of the three water residuals, free of m_evap.
  Two-way sorption (EVAPORATION_FORMULA):
    m_evap = f_s r_s0 (w_surf - w_eq) is signed: positive evaporates surface water, negative sorbs vapour (rewetting).
    Every equation above reads this one rate, so the vapour source, latent cooling and surface-water loss reverse with it.
  Boundary residuals (W/m^2 for heat, kg/(m^2 s) for vapour), one-sided normal derivatives:
    walls x = 0 / L_x: k_eff d_x T -/+ U_wall (T - T_amb), rho_g D_eff d_x omega_v
    inlet y = 0: k_eff d_y T - rho_g C_p,g v (T - T_in), rho_g D_eff d_y omega_v - v (rho_v - rho_v,in)
    outlet y = L_y: k_eff d_y T, rho_g D_eff d_y omega_v.
  Spatial discretization:
    Diffusion: each face flux is the mean of its two nodal coefficients times the adjacent-node difference over h.
    Interior nodes difference their two face fluxes; edge nodes take the second-order one-sided derivative of the three nearest ones.
    Unlike a centered gradient applied twice, this compact form resolves alternating nodes; it is second order on smooth fields.
    Advection: the injected backend (finite differences or Fourier continuation) differentiates the field minus its first value per case.
    Boundary normal derivatives: the one-sided finite-difference backend only, applied to the field minus that edge's own values.
    Constant fields therefore give exactly zero, and float32 cancellation scales with the local differences, not the field level.
    float32 resolves T near 300 K only to 3.05e-5 K, about 1 W/m^3 of conduction at 3 mm spacing; residual floors need float64 states.
  Physical domain, refused outside with ``DryingDomainError`` because a property can turn non-finite there:
    T and T_in within AIR_TEMPERATURE_RANGE, p + p_ref > 0 and the vapour mole fraction phi p_sat(T) / (p + p_ref) below 1.
    eps_bed within [0, 1], k_gr > 0, omega_in >= 0, and the phi clip strictly inside (0, 1) after rounding to the evaluation dtype.
    No input bound keeps w_eq and C_p,g finite, so the same check evaluates both and requires them finite.
    The Oswin power of the clipped phi in w_eq grows with C_osw; the molar mass M_a X_a + M_v X_v of C_p,g vanishes at negative X_v if M_v > M_a.
    That molar mass is also a factor of rho_g, the denominator of omega_v.
    Every other property then has bounded exponents and nonzero denominators; it turns non-finite only where arithmetic leaves the dtype range.
  Vapour convection:
    Advective (u . grad rho_v): the gridded velocity is not pointwise divergence-free, so the conservative form adds a spurious source.
  Assumptions (EQUATIONS.md open points, item 243):
    D_eff = eps^BRUGGEMAN_EXPONENT D_v_air (Bruggeman with s_l = 0, exponent 1.5).
    chi in {0, 1} selects whether the vapour storage keeps the d_t T part of d_t w(phi, T).
    STEAM_HEAT_CAPACITY is a constant ideal-gas value; COMSOL's IAPWS polynomial is unpublished.
    k_air is evaluated at the local T.
    The inflow heat node uses the local rho_g and C_p,g, approximating Delta H by C_p,g (T - T_in).
    psat is COMSOL's Eq. 4-29 also for the moisture interface; the inlet humidity uses the Magnus conversion, then that psat.
  Deferred merges:
    The face-flux divergence can join ``domain_physics_derivatives``, a steady model-digest member, with the next steady digest change.

"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Final, Literal

import torch
from torch import Tensor

from src.domain import domain_moisture

from .domain_physics_derivatives import PhysicalDerivatives, SpectralDerivatives, normalize_spatial_axes

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    from .domain_physics_derivatives import DerivativeOperator

GAS_CONSTANT = 8.314462618  # J/(mol K), COMSOL R_const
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
BRUGGEMAN_EXPONENT = 1.5
# The two-way sorption law of ``evaporation_rate``, exactly as a Source records it in ``physical_formulas["m_evap"]``.
EVAPORATION_FORMULA: Final = "f_surf*r_surf*(w_surf-w_eq)"
_LN_10 = math.log(10.0)
_FIELD_RANK = 3
_TRAILING_AXES = (1, 2)
# The edge rule of the face-flux divergence reads three faces, and the one-sided backend stencil four nodes.
_MIN_POINTS = 4
_FLOAT_DTYPES = (torch.float32, torch.float64)
_CASE_FIELDS = ("eps_bed", "rho_bu_dry", "u", "v", "p")


@dataclass(frozen=True, slots=True)
class DryingFixedValues:
    """Fixed physical values of ``scientific_fixed_values`` used by the drying equations (SI units), validated on construction."""

    cp_w: float
    h_fg: float
    D_v_air: float
    M_v: float
    U_wall: float
    p_ref: float
    phi_clip_min: float
    phi_clip_max: float

    def __post_init__(self) -> None:
        """Refuse a value that is not a finite positive real number and a humidity clip not inside (0, 1)."""
        for item in fields(self):
            value = getattr(self, item.name)
            if not math.isfinite(value) or value <= 0:
                msg = f"Drying fixed value {item.name} must be finite and positive, got {value}."
                raise ValueError(msg)
        if not self.phi_clip_min < self.phi_clip_max < 1.0:
            msg = f"Drying fixed values require 0 < phi_clip_min < phi_clip_max < 1, got ({self.phi_clip_min}, {self.phi_clip_max})."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class DryingState:
    """Hold the four integrated states, or their time derivatives per second, as ``[batch, y, x]`` fields."""

    T: Tensor
    phi: Tensor
    w_surf: Tensor
    w_int: Tensor


@dataclass(frozen=True, slots=True)
class DryingCase:
    """Hold the time-independent case inputs named as the transient Dataset fields.

    ``eps_bed``, ``rho_bu_dry``, ``u``, ``v`` and the gauge pressure ``p`` are ``[batch, y, x]`` fields;
    the other attributes are per-case values of shape exactly ``[batch, 1, 1]``.
    """

    eps_bed: Tensor
    rho_bu_dry: Tensor
    u: Tensor
    v: Tensor
    p: Tensor
    T_amb: Tensor
    r_surf_0: Tensor
    r_int_surf: Tensor
    f_surf: Tensor
    A_osw: Tensor
    B_osw: Tensor
    C_osw: Tensor
    k_gr: Tensor
    cp_gr_dry: Tensor


@dataclass(frozen=True, slots=True)
class DryingTerms:
    """Hold one storage or operator part of the interior equations as ``[batch, y, x]`` fields.

    ``heat`` is in W/m^3, the water equations in kg/(m^3 s). ``storage + operator`` is the residual.
    An equation the caller did not request is ``None``.
    """

    vapour: Tensor | None
    heat: Tensor | None
    surface_water: Tensor | None
    internal_water: Tensor | None
    total_water: Tensor | None

    def __add__(self, other: DryingTerms) -> DryingTerms:
        """Return the termwise sum of two evaluations of the same equations, for example the residual ``storage + operator``."""
        pairs = [(getattr(self, item.name), getattr(other, item.name)) for item in fields(self)]
        if any((left is None) != (right is None) for left, right in pairs):
            msg = "Drying terms can only be added to terms of the same equations."
            raise ValueError(msg)
        return DryingTerms(*(None if left is None or right is None else left + right for left, right in pairs))


@dataclass(frozen=True, slots=True)
class DryingBoundaryResiduals:
    """Hold boundary residuals along each edge without the corner cells.

    Wall residuals are ``[batch, y - 2]``, inlet and outlet residuals ``[batch, x - 2]``;
    heat in W/m^2, vapour in kg/(m^2 s).
    """

    left_wall_heat: Tensor
    right_wall_heat: Tensor
    inlet_heat: Tensor
    outlet_heat: Tensor
    left_wall_vapour: Tensor
    right_wall_vapour: Tensor
    inlet_vapour: Tensor
    outlet_vapour: Tensor


class DryingDomainError(ValueError):
    """Refuse non-finite inputs or inputs outside the physical domain of the module Notes; structural refusals stay plain errors."""


_FIXED_KEYS = tuple(item.name for item in fields(DryingFixedValues))
# The interior equations a caller can request, in the field order of ``DryingTerms``.
DRYING_EQUATIONS = tuple(item.name for item in fields(DryingTerms))


def drying_fixed_values(values: Mapping[str, Any]) -> DryingFixedValues:
    """
    Build the fixed values from the resolved ``scientific_fixed_values`` mapping.

    Parameters
    ----------
    values : Mapping[str, Any]
        Resolved name-to-number mapping with at least the keys of :class:`DryingFixedValues`
        (``U_wall`` already derived); other keys are ignored.

    Returns
    -------
    DryingFixedValues
        Typed positive finite values.

    Raises
    ------
    TypeError
        If a required value is not a real number.
    ValueError
        If a key is missing, or the constructor refuses a value that is not finite and positive or a humidity clip not inside (0, 1).

    """
    missing = [key for key in _FIXED_KEYS if key not in values]
    if missing:
        msg = f"scientific_fixed_values is missing {missing}."
        raise ValueError(msg)
    resolved: dict[str, float] = {}
    for key in _FIXED_KEYS:
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, int | float):
            msg = f"scientific_fixed_values.{key} must be a resolved number, got {type(value).__name__}."
            raise TypeError(msg)
        resolved[key] = float(value)
    return DryingFixedValues(**resolved)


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
    return saturation_pressure(T) / (GAS_CONSTANT * T)


def _saturation_concentration_log_slope(T: Tensor) -> Tensor:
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
    return p_abs / (GAS_CONSTANT * T) * (DRY_AIR_MOLAR_MASS * (1.0 - X_v) + M_v * X_v)


def vapour_mass_fraction(phi: Tensor, T: Tensor, p_abs: Tensor, M_v: float) -> Tensor:
    """Return ``omega_v = rho_v / rho_g``."""
    return vapour_density(phi, T, M_v) / moist_air_density(phi, T, p_abs, M_v)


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


def effective_diffusivity(eps_bed: Tensor, D_v_air: float) -> Tensor:
    """Return the Bruggeman effective vapour diffusivity ``eps^1.5 D_v_air`` in m^2/s."""
    return eps_bed.pow(BRUGGEMAN_EXPONENT) * D_v_air


def effective_conductivity(T: Tensor, eps_bed: Tensor, k_gr: Tensor) -> Tensor:
    """Return the Maxwell-Eucken bed conductivity in W/(m K), grain continuous and air dispersed."""
    k_air = air_conductivity(T)
    difference = k_gr - k_air
    return k_gr * (2.0 * k_gr + k_air - 2.0 * eps_bed * difference) / (2.0 * k_gr + k_air + eps_bed * difference)


def effective_heat_capacity(
    T: Tensor,
    phi: Tensor,
    p_abs: Tensor,
    w_gr: Tensor,
    eps_bed: Tensor,
    rho_bu_dry: Tensor,
    cp_gr_dry: Tensor,
    *,
    cp_w: float,
    M_v: float,
) -> Tensor:
    """Return ``(rho C_p)_eff = rho_bd c_p,gr + c_p,w w_gr + eps rho_g C_p,g`` in J/(m^3 K)."""
    gas = moist_air_density(phi, T, p_abs, M_v) * moist_air_heat_capacity(phi, T, p_abs, M_v)
    return rho_bu_dry * cp_gr_dry + cp_w * w_gr + eps_bed * gas


def oswin_dry_basis_moisture(
    phi: Tensor,
    T: Tensor,
    A_osw: Tensor,
    B_osw: Tensor,
    C_osw: Tensor,
    *,
    clip: tuple[float, float],
) -> Tensor:
    """Return the modified-Oswin ``X_eq,db`` in kg/kg with ``phi`` clipped to ``clip`` first."""
    return domain_moisture.modified_oswin(domain_moisture.oswin_temperature_factor(T, A_osw, B_osw), phi.clamp(clip[0], clip[1]), C_osw)


def equilibrium_water(phi: Tensor, T: Tensor, case: DryingCase, fixed: DryingFixedValues) -> Tensor:
    """Return the equilibrium grain water ``w_eq = rho_bd X_eq,db`` in kg/m^3."""
    clip = (fixed.phi_clip_min, fixed.phi_clip_max)
    return case.rho_bu_dry * oswin_dry_basis_moisture(phi, T, case.A_osw, case.B_osw, case.C_osw, clip=clip)


def internal_transfer(state: DryingState, case: DryingCase) -> Tensor:
    """Return ``j_int = (1 - f_s) r_is r_s0 (w_int - w_surf)`` in kg/(m^3 s), internal to surface."""
    return (1.0 - case.f_surf) * case.r_int_surf * case.r_surf_0 * (state.w_int - state.w_surf)


def evaporation_rate(state: DryingState, case: DryingCase, fixed: DryingFixedValues) -> Tensor:
    """Return the signed two-way sorption ``m_evap = f_s r_s0 (w_surf - w_eq)`` in kg/(m^3 s) of ``EVAPORATION_FORMULA``.

    Positive is evaporation, negative is sorption from the vapour (rewetting).
    """
    return case.f_surf * case.r_surf_0 * (state.w_surf - equilibrium_water(state.phi, state.T, case, fixed))


def inlet_vapour_density(T_in: Tensor, omega_in: Tensor, fixed: DryingFixedValues) -> Tensor:
    """Return ``rho_v,in`` from the inlet humidity ratio: Magnus relative humidity, then COMSOL's ``c_sat``."""
    vapour_pressure = fixed.p_ref * omega_in / (HUMIDITY_RATIO_CONSTANT + omega_in)
    phi_in = vapour_pressure / saturation_pressure_magnus(T_in)
    return vapour_density(phi_in, T_in, fixed.M_v)


def _require_backend(derivatives: DerivativeOperator, *, boundary: bool) -> None:
    """Refuse a backend off the trailing (y, x) axes and, for boundary residuals, any but one-sided finite differences."""
    admitted = (PhysicalDerivatives,) if boundary else (PhysicalDerivatives, SpectralDerivatives)
    if not isinstance(derivatives, admitted):
        need = "one-sided finite-difference PhysicalDerivatives" if boundary else "PhysicalDerivatives or SpectralDerivatives"
        msg = f"Drying {'boundary' if boundary else 'interior'} residuals need {need}, got {type(derivatives).__name__}."
        raise TypeError(msg)
    if normalize_spatial_axes(_FIELD_RANK, derivatives.axes) != _TRAILING_AXES:
        msg = f"Drying residuals need derivative axes on the trailing (y, x) axes of [batch, y, x], got {derivatives.axes!r}."
        raise ValueError(msg)


def _within(value: Tensor, low: float, high: float) -> Tensor:
    """Return where ``low <= value <= high``."""
    return (value >= low) & (value <= high)


def validate_inputs(
    state: DryingState,
    case: DryingCase,
    fixed: DryingFixedValues,
    *,
    spatial: bool = False,
    rates: DryingState | None = None,
    inlet: tuple[Tensor, Tensor] | None = None,
) -> None:
    """
    Refuse inputs the drying equations cannot evaluate, in one host synchronization; every residual entry point calls it first.

    ``spatial`` also requires the grid size of the spatial stencils; ``rates`` are checked for dtype, shape and
    finiteness, the ``inlet`` temperature in K and humidity ratio ``[batch, 1, 1]`` for their domain as well.

    Raises
    ------
    TypeError
        If an input is not a float32 or float64 tensor of the state dtype.
    ValueError
        If a shape or the grid size violates the contract, or the phi clip leaves (0, 1) in the state dtype.
    DryingDomainError
        If an input is non-finite or leaves the physical domain of the module Notes.

    """
    named = {f"state.{item.name}": getattr(state, item.name) for item in fields(state)}
    if rates is not None:
        named |= {f"rates.{item.name}": getattr(rates, item.name) for item in fields(rates)}
    named |= {f"case.{item.name}": getattr(case, item.name) for item in fields(case)}
    if inlet is not None:
        named |= {"inlet T_in": inlet[0], "inlet omega_in": inlet[1]}
    reference = state.T
    for name, value in named.items():
        if not isinstance(value, Tensor) or value.dtype not in _FLOAT_DTYPES or value.dtype != reference.dtype:
            msg = f"Drying input {name} must be a float32 or float64 tensor of the state dtype."
            raise TypeError(msg)
    if reference.ndim != _FIELD_RANK:
        msg = f"Drying fields must be [batch, y, x], got state.T shape {tuple(reference.shape)}."
        raise ValueError(msg)
    if spatial and min(reference.shape[-2:]) < _MIN_POINTS:
        msg = f"Drying spatial residuals need at least {_MIN_POINTS} points per axis, got shape {tuple(reference.shape)}."
        raise ValueError(msg)
    scalar_shape = (reference.shape[0], 1, 1)
    for name, value in named.items():
        is_field = name.startswith(("state.", "rates.")) or name.removeprefix("case.") in _CASE_FIELDS
        if value.shape != (reference.shape if is_field else scalar_shape):
            msg = f"Drying input {name} has shape {tuple(value.shape)}; fields need {tuple(reference.shape)}, per-case values [batch, 1, 1]."
            raise ValueError(msg)
    clip = torch.tensor((fixed.phi_clip_min, fixed.phi_clip_max), dtype=reference.dtype).tolist()
    if not 0.0 < clip[0] < clip[1] < 1.0:
        msg = f"The phi clip ({fixed.phi_clip_min}, {fixed.phi_clip_max}) rounds to {tuple(clip)} in {reference.dtype}, not strictly inside (0, 1)."
        raise ValueError(msg)
    low, high = AIR_TEMPERATURE_RANGE
    p_abs = case.p + fixed.p_ref
    domain = {
        f"state.T within {low:g}-{high:g} K": _within(state.T, low, high),
        "absolute pressure case.p + p_ref > 0": p_abs > 0,
        "vapour mole fraction phi p_sat(T) / (case.p + p_ref) < 1": vapour_mole_fraction(state.phi, state.T, p_abs) < 1,
        "case.eps_bed within [0, 1]": _within(case.eps_bed, 0.0, 1.0),
        "case.k_gr > 0": case.k_gr > 0,
        # No input bound keeps these two properties finite; see the module Notes.
        "Oswin equilibrium water w_eq finite": torch.isfinite(equilibrium_water(state.phi, state.T, case, fixed)),
        "moist-air heat capacity C_p,g finite": torch.isfinite(moist_air_heat_capacity(state.phi, state.T, p_abs, fixed.M_v)),
    }
    if inlet is not None:
        domain |= {f"inlet T_in within {low:g}-{high:g} K": _within(inlet[0], low, high), "inlet omega_in >= 0": inlet[1] >= 0}
    # One host synchronization for all finiteness and domain checks.
    passed = torch.stack([torch.isfinite(value).all() for value in named.values()] + [condition.all() for condition in domain.values()]).tolist()
    non_finite = [name for name, ok in zip(named, passed[: len(named)], strict=True) if not ok]
    if non_finite:
        msg = f"Drying inputs must be finite: {non_finite}."
        raise DryingDomainError(msg)
    outside = [label for label, ok in zip(domain, passed[len(named) :], strict=True) if not ok]
    if outside:
        msg = f"Drying inputs leave the domain in which every property is finite: {outside}."
        raise DryingDomainError(msg)


def _grid_spacing(spacing: float | Tensor, reference: Tensor, label: str) -> float:
    """Return one finite positive grid spacing in m, rounded to the evaluation dtype, as a host float."""
    value = torch.as_tensor(spacing, dtype=reference.dtype)
    step = float(value.item()) if value.numel() == 1 else math.nan
    if not math.isfinite(step) or step <= 0.0:
        msg = f"{label} must be one finite positive spacing in m, got {spacing!r}."
        raise ValueError(msg)
    return step


def _face_flux_derivative(coefficient: Tensor, field: Tensor, step: float, dim: int) -> Tensor:
    """Return ``d/ds(coefficient d field/ds)`` along ``dim`` from compact face fluxes; see the module Notes."""
    faces = field.shape[dim] - 1
    mean = 0.5 * (coefficient.narrow(dim, 0, faces) + coefficient.narrow(dim, 1, faces))
    flux = mean * (field.narrow(dim, 1, faces) - field.narrow(dim, 0, faces)) / step
    interior = flux.narrow(dim, 1, faces - 1) - flux.narrow(dim, 0, faces - 1)
    # Second-order one-sided derivatives at the edge nodes from the faces at h/2, 3h/2 and 5h/2, formed from
    # adjacent flux differences so that equal fluxes cancel exactly instead of leaving rounding of their magnitude.
    first = 2.0 * interior.narrow(dim, 0, 1) - interior.narrow(dim, 1, 1)
    last = 2.0 * interior.narrow(dim, faces - 2, 1) - interior.narrow(dim, faces - 3, 1)
    return torch.cat((first, interior, last), dim=dim) / step


def _face_flux_divergence(coefficient: Tensor, field: Tensor, step_x: float, step_y: float) -> Tensor:
    """Return ``div(coefficient grad field)`` on ``[batch, y, x]`` as a compact conservative face-flux divergence."""
    return _face_flux_derivative(coefficient, field, step_x, -1) + _face_flux_derivative(coefficient, field, step_y, -2)


def _advective_gradient(derivatives: DerivativeOperator, field: Tensor, step_x: float, step_y: float) -> tuple[Tensor, Tensor]:
    """Return the backend gradient of ``field`` minus its first value per case, exactly zero for constant fields."""
    return derivatives.gradient(field - field[..., :1, :1], step_x, step_y)


def _edge_normal_derivatives(derivatives: DerivativeOperator, field: Tensor, step_x: float, step_y: float) -> tuple[Tensor, ...]:
    """Return one-sided normal derivatives along x = 0, x = L_x, y = 0 and y = L_y, corners excluded.

    Each edge differentiates the field minus its own values, so the one-sided stencil combines local differences.
    """
    left = derivatives.gradient(field - field[..., :, :1], step_x, step_y)[0][..., 1:-1, 0]
    right = derivatives.gradient(field - field[..., :, -1:], step_x, step_y)[0][..., 1:-1, -1]
    inlet = derivatives.gradient(field - field[..., :1, :], step_x, step_y)[1][..., 0, 1:-1]
    outlet = derivatives.gradient(field - field[..., -1:, :], step_x, step_y)[1][..., -1, 1:-1]
    return left, right, inlet, outlet


def _requested_equations(equations: Collection[str]) -> frozenset[str]:
    """Return the requested equations, refusing an empty request or a name outside ``DRYING_EQUATIONS``."""
    requested = frozenset(equations)
    if not requested or not requested <= set(DRYING_EQUATIONS):
        msg = f"equations must name one or more of {DRYING_EQUATIONS}, got {equations!r}."
        raise ValueError(msg)
    return requested


def _selected(requested: frozenset[str], **parts: Callable[[], Tensor]) -> DryingTerms:
    """Evaluate the part of every requested equation; the others stay ``None``."""
    return DryingTerms(**{name: part() if name in requested else None for name, part in parts.items()})


def interior_storage(
    state: DryingState,
    rates: DryingState,
    case: DryingCase,
    fixed: DryingFixedValues,
    *,
    chi: Literal[0, 1],
    equations: Collection[str] = DRYING_EQUATIONS,
) -> DryingTerms:
    """
    Return the storage parts of the requested interior equations.

    Parameters
    ----------
    state : DryingState
        States at the time level the caller's scheme evaluates the storage coefficients.
    rates : DryingState
        Time derivatives of ``T``, ``phi``, ``w_surf`` and ``w_int`` per second.
    case : DryingCase
        Time-independent case inputs.
    fixed : DryingFixedValues
        Fixed physical values.
    chi : {0, 1}
        1 keeps the ``phi c_sat'(T) d_t T`` part of the vapour storage (exact ``d_t w``), 0 drops it.
    equations : Collection[str], optional
        Names of ``DRYING_EQUATIONS`` to evaluate; all by default.

    Returns
    -------
    DryingTerms
        Storage parts of the requested equations, ``None`` for the others; ``total_water`` is the sum of the three water storages.

    Raises
    ------
    TypeError, ValueError
        If ``chi`` is not 0 or 1, ``equations`` names none or another equation, or an input violates the dtype or shape contract.
    DryingDomainError
        If an input is non-finite or leaves the physical domain.

    """
    if chi not in {0, 1}:
        msg = f"chi must be 0 or 1, got {chi!r}."
        raise ValueError(msg)
    requested = _requested_equations(equations)
    validate_inputs(state, case, fixed, spatial=False, rates=rates)

    # Parts several equations share are evaluated once, and only for a requested equation.
    @functools.cache
    def vapour() -> Tensor:
        T_rate_part = chi * state.phi * _saturation_concentration_log_slope(state.T) * rates.T
        return case.eps_bed * fixed.M_v * saturation_concentration(state.T) * (rates.phi + T_rate_part)

    def heat() -> Tensor:
        w_gr = case.f_surf * state.w_surf + (1.0 - case.f_surf) * state.w_int
        p_abs = case.p + fixed.p_ref
        capacity = effective_heat_capacity(
            state.T, state.phi, p_abs, w_gr, case.eps_bed, case.rho_bu_dry, case.cp_gr_dry, cp_w=fixed.cp_w, M_v=fixed.M_v
        )
        return capacity * rates.T

    surface = functools.cache(lambda: case.f_surf * rates.w_surf)
    internal = functools.cache(lambda: (1.0 - case.f_surf) * rates.w_int)
    return _selected(
        requested,
        vapour=vapour,
        heat=heat,
        surface_water=surface,
        internal_water=internal,
        total_water=lambda: surface() + internal() + vapour(),
    )


def interior_operator(
    state: DryingState,
    case: DryingCase,
    fixed: DryingFixedValues,
    derivatives: DerivativeOperator,
    spacing_x: float | Tensor,
    spacing_y: float | Tensor,
    *,
    equations: Collection[str] = DRYING_EQUATIONS,
) -> DryingTerms:
    """
    Return the spatial-plus-source parts of the requested interior equations.

    Parameters
    ----------
    state : DryingState
        States at the time level the caller's scheme evaluates the operator.
    case : DryingCase
        Time-independent case inputs; ``u``, ``v`` are the Darcy velocity in m/s.
    fixed : DryingFixedValues
        Fixed physical values.
    derivatives : DerivativeOperator
        ``PhysicalDerivatives`` or ``SpectralDerivatives`` on the trailing (y, x) axes for the advective gradients;
        diffusion uses the compact face-flux stencil of this module whatever the backend.
    spacing_x, spacing_y : float or torch.Tensor
        Grid spacing in m.
    equations : Collection[str], optional
        Names of ``DRYING_EQUATIONS`` to evaluate; all by default.

    Returns
    -------
    DryingTerms
        Full-grid operator parts of the requested equations, ``None`` for the others; ``total_water`` is the vapour
        transport without sources.

    Raises
    ------
    TypeError
        If the backend is of another kind or an input is not a float tensor of the state dtype.
    ValueError
        If ``equations`` names none or another equation, or the backend axes, a shape, the grid size, the phi clip or a spacing
        violate the contract.
    DryingDomainError
        If an input is non-finite or leaves the physical domain.

    """
    _require_backend(derivatives, boundary=False)
    requested = _requested_equations(equations)
    validate_inputs(state, case, fixed, spatial=True)
    step_x = _grid_spacing(spacing_x, state.T, "spacing_x")
    step_y = _grid_spacing(spacing_y, state.T, "spacing_y")
    p_abs = case.p + fixed.p_ref
    # Parts several equations share are evaluated once, and only for a requested equation.
    rho_g = functools.cache(lambda: moist_air_density(state.phi, state.T, p_abs, fixed.M_v))
    j_int = functools.cache(lambda: internal_transfer(state, case))
    m_evap = functools.cache(lambda: evaporation_rate(state, case, fixed))

    @functools.cache
    def vapour_transport() -> Tensor:
        rho_v = vapour_density(state.phi, state.T, fixed.M_v)
        rho_v_x, rho_v_y = _advective_gradient(derivatives, rho_v, step_x, step_y)
        vapour_diffusion = _face_flux_divergence(rho_g() * effective_diffusivity(case.eps_bed, fixed.D_v_air), rho_v / rho_g(), step_x, step_y)
        return case.u * rho_v_x + case.v * rho_v_y - vapour_diffusion

    def heat() -> Tensor:
        T_x, T_y = _advective_gradient(derivatives, state.T, step_x, step_y)
        conduction = _face_flux_divergence(effective_conductivity(state.T, case.eps_bed, case.k_gr), state.T, step_x, step_y)
        volumetric_capacity = rho_g() * moist_air_heat_capacity(state.phi, state.T, p_abs, fixed.M_v)
        heat_transport = volumetric_capacity * (case.u * T_x + case.v * T_y) - conduction
        return heat_transport + fixed.h_fg * m_evap()

    return _selected(
        requested,
        vapour=lambda: vapour_transport() - m_evap(),
        heat=heat,
        surface_water=lambda: m_evap() - j_int(),
        internal_water=j_int,
        total_water=vapour_transport,
    )


def boundary_residuals(
    state: DryingState,
    case: DryingCase,
    fixed: DryingFixedValues,
    derivatives: DerivativeOperator,
    spacing_x: float | Tensor,
    spacing_y: float | Tensor,
    *,
    T_in: Tensor,
    omega_in: Tensor,
) -> DryingBoundaryResiduals:
    """
    Return the heat and vapour boundary residuals on the grid edges, corners excluded.

    Parameters
    ----------
    state : DryingState
        States at the time of the boundary evaluation.
    case : DryingCase
        Time-independent case inputs.
    fixed : DryingFixedValues
        Fixed physical values.
    derivatives : DerivativeOperator
        One-sided finite-difference ``PhysicalDerivatives`` on the trailing (y, x) axes for the normal derivatives.
    spacing_x, spacing_y : float or torch.Tensor
        Grid spacing in m.
    T_in, omega_in : torch.Tensor
        Inlet temperature in K and humidity ratio in kg/kg at the same time, ``[batch, 1, 1]``.

    Returns
    -------
    DryingBoundaryResiduals
        Edge residuals in W/m^2 (heat) and kg/(m^2 s) (vapour).

    Raises
    ------
    TypeError
        If the backend is not ``PhysicalDerivatives`` or an input is not a float tensor of the state dtype.
    ValueError
        If the backend axes, a shape, the grid size, the phi clip or a spacing violate the contract.
    DryingDomainError
        If an input is non-finite or leaves the physical domain.

    """
    _require_backend(derivatives, boundary=True)
    validate_inputs(state, case, fixed, spatial=True, inlet=(T_in, omega_in))
    step_x = _grid_spacing(spacing_x, state.T, "spacing_x")
    step_y = _grid_spacing(spacing_y, state.T, "spacing_y")
    p_abs = case.p + fixed.p_ref
    rho_v = vapour_density(state.phi, state.T, fixed.M_v)
    rho_g = moist_air_density(state.phi, state.T, p_abs, fixed.M_v)
    diffusion = rho_g * effective_diffusivity(case.eps_bed, fixed.D_v_air)
    conductivity = effective_conductivity(state.T, case.eps_bed, case.k_gr)
    T_left, T_right, T_inlet, T_outlet = _edge_normal_derivatives(derivatives, state.T, step_x, step_y)
    omega_left, omega_right, omega_inlet, omega_outlet = _edge_normal_derivatives(derivatives, rho_v / rho_g, step_x, step_y)
    wall_loss = fixed.U_wall * (state.T - case.T_amb)
    inflow_enthalpy = rho_g * moist_air_heat_capacity(state.phi, state.T, p_abs, fixed.M_v) * case.v * (state.T - T_in)
    inflow_vapour = case.v * (rho_v - inlet_vapour_density(T_in, omega_in, fixed))
    return DryingBoundaryResiduals(
        left_wall_heat=conductivity[..., 1:-1, 0] * T_left - wall_loss[..., 1:-1, 0],
        right_wall_heat=conductivity[..., 1:-1, -1] * T_right + wall_loss[..., 1:-1, -1],
        inlet_heat=conductivity[..., 0, 1:-1] * T_inlet - inflow_enthalpy[..., 0, 1:-1],
        outlet_heat=conductivity[..., -1, 1:-1] * T_outlet,
        left_wall_vapour=diffusion[..., 1:-1, 0] * omega_left,
        right_wall_vapour=diffusion[..., 1:-1, -1] * omega_right,
        inlet_vapour=diffusion[..., 0, 1:-1] * omega_inlet - inflow_vapour[..., 0, 1:-1],
        outlet_vapour=diffusion[..., -1, 1:-1] * omega_outlet,
    )
