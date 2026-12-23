"""Transient drying residual contracts of the COMSOL template equations.

Responsibilities:
  - Check property functions against hand values, the torch Oswin against the numpy owner, and that every isotherm entry
    point returns the one shared expression
  - Check sources, grain residuals and storage parts against values written out from EQUATIONS.md, for evaporation and rewetting
  - Check that the Generation records the evaporation law these equations evaluate
  - Check second-order convergence, the alternating-node diffusion mode and exact zeros and weak conduction at Dataset spacing
  - Check every boundary residual on fields built to satisfy and to violate it, the backend contract and the input refusals,
    domain refusals apart from structural ones
  - Check that a selection evaluates exactly the requested equations with the values of the full evaluation

Design principles:
  - Source, storage and inlet expectations are written out from the equation sheet, not taken from production helpers
  - Analytic derivatives of the manufactured fields come from autograd, independent of the finite differences
  - Grids stay small except the three refinement levels and the Dataset-spacing grid of 401 x 251 nodes

This module does NOT:
  - Read Dataset files, run COMSOL or choose a time discretization
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import torch

from src.domain import domain_moisture
from src.domain.physics import domain_physics_transient_drying as drying
from src.domain.physics.domain_physics_derivatives import PhysicalDerivatives, SpectralDerivatives, build_derivative_operator
from src.generation.cases import generation_cases_config

if TYPE_CHECKING:
    from torch import Tensor

    from src.domain.physics.domain_physics_derivatives import DerivativeOperator

LX = 0.4
LY = 0.3
FIXED_MAPPING = {
    "cp_w": 4180.0,
    "h_fg": 2418200.0,
    "D_v_air": 2.811e-05,
    "M_v": 0.01801528,
    "U_wall": 1.0 / (0.019 / 0.13 + 1.0 / 8.0),
    "p_ref": 101325.0,
    "phi_clip_min": 1.0e-6,
    "phi_clip_max": 0.999,
    "T_flow_ref": 300.65,
}
FIXED = drying.drying_fixed_values(FIXED_MAPPING)
DERIVATIVES = build_derivative_operator("physical")
OSWIN = {"A_osw": 12.06202053, "B_osw": -0.0573838, "C_osw": 0.34338283}
# Defaults of _case as plain numbers for the written-out expectations.
EPS, RHO_BD, F_SURF, R_SURF_0, R_INT_SURF = 0.36, 650.0, 0.3, 1.0e-5, 0.2
# EQUATIONS.md constants and hand values at T = 293.15 K, phi = 0.5, p_A = 101325 Pa.
GAS, M_AIR = 8.314462618, 0.02897
PSAT_20C, RHO_G_20C, CP_G_20C = 2337.787270717, 1.19906403276, 1011.61555208
DATASET_SHAPE = torch.Size([1, 251, 401])
DATASET_STEP = 0.003


def _grid(ny: int, nx: int, dtype: torch.dtype = torch.float64) -> tuple[Tensor, Tensor]:
    y, x = torch.meshgrid(torch.linspace(0.0, LY, ny, dtype=dtype), torch.linspace(0.0, LX, nx, dtype=dtype), indexing="ij")
    return x[None], y[None]


def _scalar(value: float, dtype: torch.dtype = torch.float64, batch: int = 1) -> Tensor:
    return torch.full((batch, 1, 1), value, dtype=dtype)


def _case(shape: torch.Size, dtype: torch.dtype = torch.float64, **fields: Tensor) -> drying.DryingCase:
    """Return a case with constant defaults and [batch, 1, 1] scalars; ``fields`` overrides any attribute."""
    defaults: dict[str, Tensor] = {
        "eps_bed": torch.full(shape, EPS, dtype=dtype),
        "rho_bu_dry": torch.full(shape, RHO_BD, dtype=dtype),
        "u": torch.zeros(shape, dtype=dtype),
        "v": torch.full(shape, 0.1, dtype=dtype),
        "p": torch.full(shape, 150.0, dtype=dtype),
        "T_amb": _scalar(290.15, dtype, shape[0]),
        "r_surf_0": _scalar(R_SURF_0, dtype, shape[0]),
        "r_int_surf": _scalar(R_INT_SURF, dtype, shape[0]),
        "f_surf": _scalar(F_SURF, dtype, shape[0]),
        "k_gr": _scalar(0.31, dtype, shape[0]),
        "cp_gr_dry": _scalar(1800.0, dtype, shape[0]),
    } | {name: _scalar(value, dtype, shape[0]) for name, value in OSWIN.items()}
    return drying.DryingCase(**(defaults | fields))


def _state(shape: torch.Size, dtype: torch.dtype = torch.float64, **fields: Tensor) -> drying.DryingState:
    defaults = {
        "T": torch.full(shape, 300.0, dtype=dtype),
        "phi": torch.full(shape, 0.5, dtype=dtype),
        "w_surf": torch.full(shape, 120.0, dtype=dtype),
        "w_int": torch.full(shape, 130.0, dtype=dtype),
    }
    return drying.DryingState(**(defaults | fields))


def _without_exchange(state: drying.DryingState, case: drying.DryingCase) -> drying.DryingState:
    """Return ``state`` with ``w_surf`` at its ``w_eq``, where the two-way sorption rate is exactly zero."""
    return dataclasses.replace(state, w_surf=drying.equilibrium_water(state.phi, state.T, case, FIXED))


def _spacing(ny: int, nx: int) -> tuple[float, float]:
    return LX / (nx - 1), LY / (ny - 1)


def _term(terms: drying.DryingTerms, name: str) -> Tensor:
    """Return one equation of an evaluation that computed it."""
    value = getattr(terms, name)
    assert isinstance(value, torch.Tensor)
    return value


def _comsol_psat(T: float) -> float:
    """COMSOL saturation pressure in Pa, EQUATIONS.md section 2."""
    return 610.7 * 10.0 ** (7.5 * (T - 273.15) / (T - 35.85))


def _magnus_psat(T: float) -> float:
    """Magnus saturation pressure in Pa of the inlet conversion, EQUATIONS.md section 4."""
    return 610.94 * math.exp(17.625 * (T - 273.15) / (T - 273.15 + 243.04))


def test_property_functions_match_hand_values() -> None:
    T = torch.tensor([293.15], dtype=torch.float64)
    p_abs = torch.tensor([101325.0], dtype=torch.float64)
    phi = torch.tensor([0.5], dtype=torch.float64)
    assert drying.saturation_pressure(T).item() == pytest.approx(PSAT_20C, rel=1e-12)
    assert drying.saturation_pressure_magnus(T).item() == pytest.approx(2333.440623099, rel=1e-12)
    assert drying.vapour_density(phi, T, FIXED.M_v).item() == pytest.approx(8.6395660024e-3, rel=1e-10)
    assert drying.moist_air_density(phi, T, p_abs, FIXED.M_v).item() == pytest.approx(RHO_G_20C, rel=1e-10)
    assert drying.dry_air_heat_capacity(T).item() == pytest.approx(1005.42207113, rel=1e-10)
    assert drying.moist_air_heat_capacity(phi, T, p_abs, FIXED.M_v).item() == pytest.approx(CP_G_20C, rel=1e-10)
    assert drying.air_conductivity(T).item() == pytest.approx(0.0257681852362, rel=1e-10)
    eps = torch.tensor([0.3125], dtype=torch.float64)
    assert drying.effective_diffusivity(eps, FIXED.D_v_air).item() == pytest.approx(0.3125**1.5 * 2.811e-5, rel=1e-14)
    # EQUATIONS.md estimates k_eff ~ 0.23 W/(m K) at eps = 0.3125; k_gr = 0.36 reproduces it.
    assert drying.effective_conductivity(T, eps, torch.tensor([0.36], dtype=torch.float64)).item() == pytest.approx(0.227323966, rel=1e-8)
    capacity = drying.effective_heat_capacity(
        T,
        phi,
        p_abs,
        torch.tensor([100.0], dtype=torch.float64),
        eps,
        torch.tensor([650.0], dtype=torch.float64),
        torch.tensor([1800.0], dtype=torch.float64),
        cp_w=4180.0,
        M_v=FIXED.M_v,
    )
    assert capacity.item() == pytest.approx(650.0 * 1800.0 + 4180.0 * 100.0 + 0.3125 * RHO_G_20C * CP_G_20C, rel=1e-12)
    inlet = drying.inlet_vapour_density(torch.tensor([303.15], dtype=torch.float64), torch.tensor([0.01], dtype=torch.float64), FIXED)
    assert inlet.item() == pytest.approx(1.14747369349e-2, rel=1e-10)
    T_grad = T.clone().requires_grad_(True)
    (slope,) = torch.autograd.grad(torch.log(drying.saturation_concentration(T_grad)).sum(), T_grad)
    assert drying._saturation_concentration_log_slope(T).item() == pytest.approx(slope.item(), rel=1e-12)


def test_torch_oswin_equals_the_numpy_owner_including_both_clip_ends() -> None:
    phi = np.asarray([0.0, 1.0e-7, 0.2, 0.55, 0.9, 0.9995, 1.0])
    T = np.asarray([288.15, 293.15, 298.15, 303.15, 308.15, 313.15, 318.15])
    expected = domain_moisture.oswin_equilibrium_dry_basis_moisture(
        phi, T, a_osw=OSWIN["A_osw"], b_osw=OSWIN["B_osw"], c_osw=OSWIN["C_osw"], clip_bounds=(1.0e-6, 0.999)
    )
    coefficients = [torch.tensor(value, dtype=torch.float64) for value in OSWIN.values()]
    actual = drying.oswin_dry_basis_moisture(torch.from_numpy(phi), torch.from_numpy(T), *coefficients, clip=(1.0e-6, 0.999))
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-13, atol=0.0)
    case = _case(torch.Size([1, 1, 2]))
    ends = drying.equilibrium_water(torch.tensor([[[0.0, 1.0]]], dtype=torch.float64), torch.full((1, 1, 2), 300.0, dtype=torch.float64), case, FIXED)
    limits = drying.equilibrium_water(
        torch.tensor([[[1.0e-6, 0.999]]], dtype=torch.float64), torch.full((1, 1, 2), 300.0, dtype=torch.float64), case, FIXED
    )
    torch.testing.assert_close(ends, limits, rtol=0.0, atol=0.0)
    # The network input w_eq is the equilibrium water of the physics loss, clip bounds included.
    network, _, _ = domain_moisture.equilibrium_water_fields(
        torch.tensor([[[0.0, 1.0]]], dtype=torch.float64), 300.0, case.rho_bu_dry, a_osw=case.A_osw, b_osw=case.B_osw, c_osw=case.C_osw
    )
    torch.testing.assert_close(network, ends, rtol=0.0, atol=0.0)


def test_the_numpy_the_torch_and_the_network_isotherm_return_the_one_shared_expression(monkeypatch: pytest.MonkeyPatch) -> None:
    # Equal values also hold for a second copy of the formula; only a replaced shared expression shows that none exists.
    monkeypatch.setattr(domain_moisture, "modified_oswin", lambda temperature_factor, _humidity, _exponent: 7.0 * temperature_factor)
    a_osw, b_osw, c_osw = OSWIN.values()
    phi, T = torch.tensor([0.5], dtype=torch.float64), torch.tensor([300.0], dtype=torch.float64)
    array = domain_moisture.oswin_equilibrium_dry_basis_moisture(0.5, 300.0, a_osw=a_osw, b_osw=b_osw, c_osw=c_osw)
    tensor = drying.oswin_dry_basis_moisture(phi, T, *(torch.tensor(value, dtype=torch.float64) for value in OSWIN.values()), clip=(1.0e-6, 0.999))
    network, _, _ = domain_moisture.equilibrium_water_fields(phi, T, 1.0, a_osw=a_osw, b_osw=b_osw, c_osw=c_osw)
    replaced = 7.0 * (a_osw + b_osw * (300.0 - 273.15))
    assert [array.item(), tensor.item(), network.item()] == pytest.approx([replaced] * 3, rel=1e-12)


def test_the_generation_records_the_evaporation_law_the_equations_evaluate() -> None:
    # The Dataset reader admits a Source for physics only by this string, so both owners must name the same law.
    assert generation_cases_config._FINAL_PHYSICAL_FORMULAS["m_evap"] == drying.EVAPORATION_FORMULA


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("w_surf", [150.0, 5.0])
def test_sources_and_grain_residuals_match_the_written_out_rates(dtype: torch.dtype, w_surf: float) -> None:
    shape = torch.Size([2, 5, 6])
    case = _case(shape, dtype, v=torch.zeros(shape, dtype=dtype))
    state = _state(shape, dtype, w_surf=torch.full(shape, w_surf, dtype=dtype))
    # EQUATIONS.md section 2 at T = 300 K and phi = 0.5, where the Oswin ratio phi / (1 - phi) is 1.
    w_eq = RHO_BD * 0.01 * (OSWIN["A_osw"] + OSWIN["B_osw"] * (300.0 - 273.15))
    j_int = (1.0 - F_SURF) * R_INT_SURF * R_SURF_0 * (130.0 - w_surf)
    # Two-way sorption: w_surf = 5 kg/m^3 lies below w_eq, so the exchange is sorption from the vapour (rewetting).
    m_evap = F_SURF * R_SURF_0 * (w_surf - w_eq)
    assert (m_evap > 0.0) is (w_surf == 150.0)
    operator = drying.interior_operator(state, case, FIXED, DERIVATIVES, *_spacing(5, 6))
    sign = math.copysign(1.0, m_evap)
    # Evaporation releases vapour, cools and dries the surface; rewetting sinks vapour, heats and wets the surface.
    assert bool((torch.sign(drying.evaporation_rate(state, case, FIXED)) == sign).all())
    assert bool((torch.sign(_term(operator, "vapour")) == -sign).all())
    assert bool((torch.sign(_term(operator, "heat")) == sign).all())
    assert bool((torch.sign(_term(operator, "surface_water") + _term(operator, "internal_water")) == sign).all())
    rtol = 1e-5 if dtype == torch.float32 else 1e-12
    expected = {"surface_water": m_evap - j_int, "internal_water": j_int, "vapour": -m_evap, "heat": FIXED.h_fg * m_evap}
    for name, value in expected.items():
        scale = FIXED.h_fg * abs(j_int) if name == "heat" else abs(j_int)
        torch.testing.assert_close(getattr(operator, name), torch.full(shape, value, dtype=dtype), rtol=rtol, atol=rtol * scale)
    zero = torch.zeros(shape, dtype=dtype)
    surface_rate = torch.full_like(zero, (j_int - m_evap) / F_SURF)
    rates = _state(shape, dtype, T=zero, phi=zero, w_surf=surface_rate, w_int=torch.full_like(zero, -j_int / (1 - F_SURF)))
    residual = drying.interior_storage(state, rates, case, FIXED, chi=1) + operator
    assert float(_term(residual, "surface_water").abs().max()) <= rtol * abs(j_int)
    assert float(_term(residual, "internal_water").abs().max()) <= rtol * abs(j_int)
    faster = drying.DryingState(T=rates.T, phi=rates.phi, w_surf=rates.w_surf + 1e-6, w_int=rates.w_int + 1e-6)
    perturbed = drying.interior_storage(state, faster, case, FIXED, chi=1) + operator
    assert bool((_term(perturbed, "surface_water") > 0).all())
    assert bool((_term(perturbed, "internal_water") > 0).all())


@pytest.mark.parametrize("chi", [0, 1])
def test_storage_parts_match_the_written_out_capacities(chi: Literal[0, 1]) -> None:
    shape = torch.Size([1, 4, 5])
    T, phi, eps, w_surf, w_int = 293.15, 0.5, 0.3125, 150.0, 130.0
    T_rate, phi_rate, surf_rate, int_rate = 1.0e-3, -1.0e-5, -2.0e-4, -3.0e-5

    def uniform(value: float) -> Tensor:
        return torch.full(shape, value, dtype=torch.float64)

    state = _state(shape, T=uniform(T), phi=uniform(phi), w_surf=uniform(w_surf), w_int=uniform(w_int))
    rates = _state(shape, T=uniform(T_rate), phi=uniform(phi_rate), w_surf=uniform(surf_rate), w_int=uniform(int_rate))
    case = _case(shape, eps_bed=uniform(eps), p=uniform(0.0))
    storage = drying.interior_storage(state, rates, case, FIXED, chi=chi)
    # (rho C_p)_eff = rho_bd c_p,gr + c_p,w w_gr + eps rho_g C_p,g with w_gr = f_s w_s + (1 - f_s) w_i; p_A = p_ref here.
    w_gr = F_SURF * w_surf + (1.0 - F_SURF) * w_int
    capacity = RHO_BD * 1800.0 + FIXED.cp_w * w_gr + eps * RHO_G_20C * CP_G_20C
    c_sat = PSAT_20C / (GAS * T)
    log_slope = 7.5 * math.log(10.0) * (273.15 - 35.85) / (T - 35.85) ** 2 - 1.0 / T
    expected = {
        "heat": capacity * T_rate,
        "vapour": eps * FIXED.M_v * c_sat * (phi_rate + chi * phi * log_slope * T_rate),
        "surface_water": F_SURF * surf_rate,
        "internal_water": (1.0 - F_SURF) * int_rate,
    }
    expected["total_water"] = expected["vapour"] + expected["surface_water"] + expected["internal_water"]
    assert expected["heat"] == pytest.approx(1738.86, rel=1e-5)
    for name, value in expected.items():
        torch.testing.assert_close(getattr(storage, name), torch.full(shape, value, dtype=torch.float64), rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("chi", [0, 1])
def test_total_water_residual_is_the_sum_of_the_water_residuals(chi: Literal[0, 1]) -> None:
    ny, nx = 9, 11
    x, y = _grid(ny, nx)
    state = _state(x.shape, T=300.0 + 5.0 * x + 3.0 * y, phi=0.4 + 0.3 * x * y, w_surf=100.0 + 20.0 * y, w_int=110.0 + 10.0 * x)
    rates = _state(x.shape, T=1e-3 * (1 + x), phi=-1e-5 * (1 + y), w_surf=-1e-4 * (1 + x), w_int=-2e-5 * (1 + y))
    case = _case(x.shape, u=0.01 * y, v=0.1 + 0.02 * x)
    residual = drying.interior_storage(state, rates, case, FIXED, chi=chi) + drying.interior_operator(
        state, case, FIXED, DERIVATIVES, *_spacing(ny, nx)
    )
    parts = tuple(_term(residual, name) for name in ("surface_water", "internal_water", "vapour"))
    scale = max(float(part.abs().max()) for part in parts)
    torch.testing.assert_close(residual.total_water, sum(parts), rtol=0.0, atol=1e-12 * scale)


def test_a_selection_evaluates_exactly_the_requested_equations() -> None:
    """Requested equations keep the full evaluation's values bit for bit, the others stay None; other names are refused."""
    ny, nx = 9, 11
    x, y = _grid(ny, nx)
    state = _state(x.shape, T=300.0 + 5.0 * x + 3.0 * y, phi=0.4 + 0.3 * x * y, w_surf=100.0 + 20.0 * y, w_int=110.0 + 10.0 * x)
    rates = _state(x.shape, T=1e-3 * (1 + x), phi=-1e-5 * (1 + y), w_surf=-1e-4 * (1 + x), w_int=-2e-5 * (1 + y))
    case, spacing = _case(x.shape, u=0.01 * y, v=0.1 + 0.02 * x), _spacing(ny, nx)

    def evaluate(**selection: tuple[str, ...]) -> drying.DryingTerms:
        storage = drying.interior_storage(state, rates, case, FIXED, chi=1, **selection)
        return storage + drying.interior_operator(state, case, FIXED, DERIVATIVES, *spacing, **selection)

    full = evaluate()
    for equations in (("vapour", "surface_water", "internal_water", "total_water"), ("heat",), ("internal_water", "total_water")):
        selected = evaluate(equations=equations)
        assert {name for name in drying.DRYING_EQUATIONS if getattr(selected, name) is not None} == set(equations)
        assert all(torch.equal(getattr(selected, name), getattr(full, name)) for name in equations)
    for equations in ((), ("heat", "pressure")):
        with pytest.raises(ValueError, match="equations"):
            drying.interior_operator(state, case, FIXED, DERIVATIVES, *spacing, equations=equations)
    with pytest.raises(ValueError, match="same equations"):
        _ = drying.interior_storage(state, rates, case, FIXED, chi=1, equations=("heat",)) + full


def _manufactured(x: Tensor, y: Tensor) -> tuple[drying.DryingState, drying.DryingCase]:
    sx = math.pi * x / LX
    sy = math.pi * y / LY
    state = _state(
        x.shape,
        T=300.0 + 6.0 * torch.sin(sx) * torch.cos(0.5 * sy) + 2.0 * y / LY,
        phi=0.45 + 0.15 * torch.cos(sx) * torch.sin(sy),
        w_surf=torch.full(x.shape, 150.0, dtype=x.dtype),
    )
    case = _case(
        x.shape,
        eps_bed=0.36 + 0.04 * torch.sin(sx + 0.3) * torch.cos(sy),
        u=0.01 * torch.sin(sx) * torch.cos(sy),
        v=0.08 + 0.02 * torch.cos(sx) * torch.sin(0.5 * sy),
        p=300.0 * (1.0 - y / LY) + 20.0 * torch.cos(sx),
    )
    return state, case


def _analytic_operator(ny: int, nx: int) -> tuple[Tensor, Tensor]:
    """Return the vapour and heat operators with exact autograd derivatives of the manufactured fields."""
    x, y = (coordinate.requires_grad_(True) for coordinate in _grid(ny, nx))
    state, case = _manufactured(x, y)

    def grad(field: Tensor) -> tuple[Tensor, ...]:
        return torch.autograd.grad(field.sum(), (x, y), create_graph=True)

    p_abs = case.p + FIXED.p_ref
    rho_v = drying.vapour_density(state.phi, state.T, FIXED.M_v)
    rho_g = drying.moist_air_density(state.phi, state.T, p_abs, FIXED.M_v)
    diffusion = rho_g * drying.effective_diffusivity(case.eps_bed, FIXED.D_v_air)
    rho_v_x, rho_v_y = grad(rho_v)
    omega_x, omega_y = grad(rho_v / rho_g)
    m_evap = drying.evaporation_rate(state, case, FIXED)
    vapour = case.u * rho_v_x + case.v * rho_v_y - grad(diffusion * omega_x)[0] - grad(diffusion * omega_y)[1] - m_evap
    k_eff = drying.effective_conductivity(state.T, case.eps_bed, case.k_gr)
    T_x, T_y = grad(state.T)
    capacity = rho_g * drying.moist_air_heat_capacity(state.phi, state.T, p_abs, FIXED.M_v)
    heat = capacity * (case.u * T_x + case.v * T_y) - grad(k_eff * T_x)[0] - grad(k_eff * T_y)[1] + FIXED.h_fg * m_evap
    return vapour.detach(), heat.detach()


def test_vapour_and_heat_operators_converge_at_second_order_on_manufactured_fields() -> None:
    errors: list[tuple[float, float]] = []
    for ny, nx in ((13, 17), (25, 33), (49, 65)):
        x, y = _grid(ny, nx)
        state, case = _manufactured(x, y)
        operator = drying.interior_operator(state, case, FIXED, DERIVATIVES, *_spacing(ny, nx))
        vapour, heat = _analytic_operator(ny, nx)
        # The whole grid, so the one-sided face-flux rule of the edge nodes is held to second order too.
        errors.append((float((_term(operator, "vapour") - vapour).abs().max()), float((_term(operator, "heat") - heat).abs().max())))
    for coarse, fine in itertools.pairwise(errors):
        assert math.log2(coarse[0] / fine[0]) > 1.8
        assert math.log2(coarse[1] / fine[1]) > 1.8


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_diffusion_resolves_alternating_columns_at_the_compact_face_flux_size(dtype: torch.dtype) -> None:
    ny, nx = 6, 8
    shape = torch.Size([1, ny, nx])
    sign = torch.tensor([(-1.0) ** column for column in range(nx)], dtype=dtype).expand(shape)
    case = _case(shape, dtype, v=torch.zeros(shape, dtype=dtype))
    state = _without_exchange(_state(shape, dtype, T=300.0 + sign, phi=0.5 + 0.05 * sign), case)
    step_x, step_y = _spacing(ny, nx)
    operator = drying.interior_operator(state, case, FIXED, DERIVATIVES, step_x, step_y)
    p_abs = case.p + FIXED.p_ref
    conductivity = drying.effective_conductivity(state.T, case.eps_bed, case.k_gr)
    diffusion = drying.moist_air_density(state.phi, state.T, p_abs, FIXED.M_v) * drying.effective_diffusivity(case.eps_bed, FIXED.D_v_air)
    omega = drying.vapour_mass_fraction(state.phi, state.T, p_abs, FIXED.M_v)

    def alternating_divergence(coefficient: Tensor, field: Tensor) -> Tensor:
        # Every face joins one node of each kind: div = 2 mean(c_0, c_1) (f_1 - f_0) (-1)^i / h^2.
        return (coefficient[..., :1] + coefficient[..., 1:2]) * (field[..., 1:2] - field[..., :1]) * sign / step_x**2

    rtol = 1e-5 if dtype == torch.float32 else 1e-12
    heat, vapour = _term(operator, "heat"), _term(operator, "vapour")
    torch.testing.assert_close(heat[..., 1:-1], -alternating_divergence(conductivity, state.T)[..., 1:-1], rtol=rtol, atol=0.0)
    torch.testing.assert_close(vapour[..., 1:-1], -alternating_divergence(diffusion, omega)[..., 1:-1], rtol=rtol, atol=0.0)
    # 4 k_eff / h^2 with k_eff ~ 0.18 W/(m K) and h ~ 57 mm.
    assert float(heat[..., 1:-1].abs().min()) > 100.0


def test_equal_face_fluxes_give_exactly_zero_divergence_at_every_node_in_float32() -> None:
    # A linear field under a constant coefficient has identical face fluxes; the edge stencils must cancel them exactly.
    field = torch.arange(4, dtype=torch.float32).expand(1, 4, 4)
    divergence = drying._face_flux_divergence(torch.full((1, 4, 4), 0.1), field, 1.0, 1.0)
    assert bool((divergence == 0).all())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_constant_states_give_exactly_zero_transport_at_dataset_spacing(dtype: torch.dtype) -> None:
    case = _case(DATASET_SHAPE, dtype, u=torch.full(DATASET_SHAPE, 0.02, dtype=dtype), T_amb=_scalar(300.65, dtype))
    state = _without_exchange(_state(DATASET_SHAPE, dtype, T=torch.full(DATASET_SHAPE, 300.65, dtype=dtype)), case)
    operator = drying.interior_operator(state, case, FIXED, DERIVATIVES, DATASET_STEP, DATASET_STEP)
    boundary = drying.boundary_residuals(
        state, case, FIXED, DERIVATIVES, DATASET_STEP, DATASET_STEP, T_in=_scalar(300.65, dtype), omega_in=_scalar(0.01, dtype)
    )
    terms = {name: _term(operator, name) for name in ("vapour", "heat", "total_water")}
    # The inlet vapour residual stays nonzero: the inlet density uses the Magnus conversion, the bed COMSOL's p_sat.
    terms |= {name: getattr(boundary, name) for name in ("left_wall_heat", "right_wall_heat", "inlet_heat", "outlet_heat")}
    terms |= {name: getattr(boundary, name) for name in ("left_wall_vapour", "right_wall_vapour", "outlet_vapour")}
    assert [name for name, term in terms.items() if not bool((term == 0).all())] == []


def test_weak_conduction_matches_its_analytic_value_at_dataset_spacing() -> None:
    x = (torch.arange(DATASET_SHAPE[-1], dtype=torch.float64) * DATASET_STEP).expand(DATASET_SHAPE).clone()
    curvature, x_0 = 1.0, 0.6  # K/m^2 and m: a bowl of 0.36 K across the bed, conduction about -0.37 W/m^3
    case = _case(DATASET_SHAPE, v=torch.zeros(DATASET_SHAPE, dtype=torch.float64))
    state = _without_exchange(_state(DATASET_SHAPE, T=300.65 + curvature * (x - x_0) ** 2), case)
    heat = _term(drying.interior_operator(state, case, FIXED, DERIVATIVES, DATASET_STEP, DATASET_STEP), "heat")
    x_leaf = x.requires_grad_(True)
    flux = drying.effective_conductivity(300.65 + curvature * (x_leaf - x_0) ** 2, case.eps_bed, case.k_gr) * 2.0 * curvature * (x_leaf - x_0)
    (divergence,) = torch.autograd.grad(flux.sum(), x_leaf)
    # float64 rounding of 300 K states over (3 mm)^2 allows about 1e-8 W/m^3 (measured 2e-9); float32 states would allow 1 W/m^3.
    torch.testing.assert_close(heat, -divergence, rtol=0.0, atol=1e-6)
    assert float(heat.max()) < -0.35


NY, NX = 9, 11


def test_wall_heat_residuals_vanish_for_the_convective_balance_and_follow_ambient() -> None:
    x, _ = _grid(NY, NX)
    curvature, T_center = 40.0, 305.0
    state = _state(x.shape, T=T_center - curvature * (x - LX / 2) ** 2)
    T_wall = torch.tensor(T_center - curvature * LX**2 / 4, dtype=torch.float64)
    k_wall = drying.effective_conductivity(T_wall, torch.tensor(EPS, dtype=torch.float64), torch.tensor(0.31, dtype=torch.float64))
    T_amb = float(T_wall - k_wall * curvature * LX / FIXED.U_wall)
    satisfied = drying.boundary_residuals(
        state, _case(x.shape, T_amb=_scalar(T_amb)), FIXED, DERIVATIVES, *_spacing(NY, NX), T_in=_scalar(300.0), omega_in=_scalar(0.01)
    )
    assert float(satisfied.left_wall_heat.abs().max()) < 1e-9
    assert float(satisfied.right_wall_heat.abs().max()) < 1e-9
    warmer = drying.boundary_residuals(
        state, _case(x.shape, T_amb=_scalar(T_amb + 1.0)), FIXED, DERIVATIVES, *_spacing(NY, NX), T_in=_scalar(300.0), omega_in=_scalar(0.01)
    )
    torch.testing.assert_close(warmer.left_wall_heat, torch.full_like(warmer.left_wall_heat, FIXED.U_wall))
    torch.testing.assert_close(warmer.right_wall_heat, torch.full_like(warmer.right_wall_heat, -FIXED.U_wall))
    assert satisfied.left_wall_heat.shape == (1, NY - 2)


def test_wall_vapour_residuals_vanish_without_normal_gradient_and_follow_it_otherwise() -> None:
    x, y = _grid(NY, NX)
    flat = drying.boundary_residuals(
        _state(x.shape, phi=0.3 + 0.4 * y / LY), _case(x.shape), FIXED, DERIVATIVES, *_spacing(NY, NX), T_in=_scalar(300.0), omega_in=_scalar(0.01)
    )
    assert float(flat.left_wall_vapour.abs().max()) < 1e-18
    assert float(flat.right_wall_vapour.abs().max()) < 1e-18
    sloped = drying.boundary_residuals(
        _state(x.shape, phi=0.3 + 0.4 * x / LX), _case(x.shape), FIXED, DERIVATIVES, *_spacing(NY, NX), T_in=_scalar(300.0), omega_in=_scalar(0.01)
    )
    assert bool((sloped.left_wall_vapour > 1e-9).all())
    assert bool((sloped.right_wall_vapour > 1e-9).all())


def test_inlet_heat_residual_vanishes_for_the_danckwerts_balance_and_grows_with_colder_inflow() -> None:
    x, y = _grid(NY, NX)
    gradient, T_0 = 20.0, 300.0
    state = _state(x.shape, T=T_0 + gradient * y)
    case = _case(x.shape)
    T_0_tensor = torch.tensor(T_0, dtype=torch.float64)
    k_eff = drying.effective_conductivity(T_0_tensor, torch.tensor(EPS, dtype=torch.float64), torch.tensor(0.31, dtype=torch.float64))
    p_abs = torch.tensor(150.0 + FIXED.p_ref, dtype=torch.float64)
    phi = torch.tensor(0.5, dtype=torch.float64)
    capacity = drying.moist_air_density(phi, T_0_tensor, p_abs, FIXED.M_v) * drying.moist_air_heat_capacity(phi, T_0_tensor, p_abs, FIXED.M_v)
    T_in = float(T_0 - k_eff * gradient / (capacity * 0.1))
    satisfied = drying.boundary_residuals(state, case, FIXED, DERIVATIVES, *_spacing(NY, NX), T_in=_scalar(T_in), omega_in=_scalar(0.01))
    assert float(satisfied.inlet_heat.abs().max()) < 1e-9
    assert satisfied.inlet_heat.shape == (1, NX - 2)
    colder = drying.boundary_residuals(state, case, FIXED, DERIVATIVES, *_spacing(NY, NX), T_in=_scalar(T_in - 1.0), omega_in=_scalar(0.01))
    torch.testing.assert_close(colder.inlet_heat, torch.full_like(colder.inlet_heat, -float(capacity) * 0.1))


def test_inlet_vapour_residual_balances_diffusion_against_inflow_and_follows_the_humidity_ratio() -> None:
    x, y = _grid(NY, NX)
    T_0, T_in, v_in, p_abs = 303.15, 298.15, 0.05, 150.0 + FIXED.p_ref
    omega_0, omega_slope = 0.012, 0.03  # omega_v = omega_0 + omega_slope y in kg/kg and 1/m
    # Invert omega_v = rho_v / rho_g (EQUATIONS.md section 2) for phi at fixed T and p_A.
    psat = _comsol_psat(T_0)
    omega = omega_0 + omega_slope * y
    phi = omega * p_abs * M_AIR / (psat * (FIXED.M_v + omega * (M_AIR - FIXED.M_v)))
    state = _state(x.shape, T=torch.full(x.shape, T_0, dtype=torch.float64), phi=phi)
    case = _case(x.shape, v=torch.full(x.shape, v_in, dtype=torch.float64))
    phi_0 = omega_0 * p_abs * M_AIR / (psat * (FIXED.M_v + omega_0 * (M_AIR - FIXED.M_v)))
    X_v = phi_0 * psat / p_abs
    rho_g = p_abs / (GAS * T_0) * (M_AIR * (1.0 - X_v) + FIXED.M_v * X_v)
    flux = rho_g * EPS**1.5 * FIXED.D_v_air * omega_slope
    # Danckwerts: rho_g D_eff d_y omega_v = v (rho_v - rho_v,in), solved for rho_v,in and back through the inlet conversion.
    rho_v_in = FIXED.M_v * phi_0 * psat / (GAS * T_0) - flux / v_in
    vapour_pressure = rho_v_in * GAS * T_in / (FIXED.M_v * _comsol_psat(T_in)) * _magnus_psat(T_in)
    omega_in = 0.621945 * vapour_pressure / (FIXED.p_ref - vapour_pressure)
    spacing = _spacing(NY, NX)
    balanced = drying.boundary_residuals(state, case, FIXED, DERIVATIVES, *spacing, T_in=_scalar(T_in), omega_in=_scalar(omega_in))
    assert float(balanced.inlet_vapour.abs().max()) < 1e-8 * flux
    wetter = 1.01 * omega_in
    rise = FIXED.M_v * FIXED.p_ref * wetter / (0.621945 + wetter) / _magnus_psat(T_in) * _comsol_psat(T_in) / (GAS * T_in) - rho_v_in
    perturbed = drying.boundary_residuals(state, case, FIXED, DERIVATIVES, *spacing, T_in=_scalar(T_in), omega_in=_scalar(wetter))
    torch.testing.assert_close(perturbed.inlet_vapour, torch.full_like(perturbed.inlet_vapour, v_in * rise), rtol=1e-6, atol=0.0)
    assert v_in * rise > 10.0 * flux


def test_outlet_residuals_vanish_for_zero_normal_flux_and_not_otherwise() -> None:
    x, y = _grid(NY, NX)
    case = _case(x.shape)
    inlet = {"T_in": _scalar(300.0), "omega_in": _scalar(0.01)}
    flat = _state(x.shape, T=300.0 + 30.0 * (y - LY) ** 2, phi=0.4 + 0.5 * (y - LY) ** 2)
    sloped = _state(x.shape, T=300.0 + 3.0 * y, phi=0.4 + 0.1 * y)
    zero = drying.boundary_residuals(flat, case, FIXED, DERIVATIVES, *_spacing(NY, NX), **inlet)
    nonzero = drying.boundary_residuals(sloped, case, FIXED, DERIVATIVES, *_spacing(NY, NX), **inlet)
    assert float(zero.outlet_heat.abs().max()) < 1e-10
    assert bool((nonzero.outlet_heat > 0.3).all())
    # omega_v is nonlinear in (phi, T), so the third-order one-sided stencil leaves an O(h^3) remainder.
    assert float(zero.outlet_vapour.abs().max()) < 1e-2 * float(nonzero.outlet_vapour.abs().min())
    assert bool((nonzero.outlet_vapour > 0).all())


def test_backends_outside_the_stencil_and_axis_contract_are_refused() -> None:
    ny, nx = 12, 14
    x, y = _grid(ny, nx)
    state, case, spacing = _state(x.shape, T=300.0 + 5.0 * x * y, phi=0.4 + 0.2 * y), _case(x.shape), _spacing(ny, nx)
    inlet = {"T_in": _scalar(300.0), "omega_in": _scalar(0.01)}
    with pytest.raises(TypeError, match="one-sided"):
        drying.boundary_residuals(state, case, FIXED, build_derivative_operator("spectral"), *spacing, **inlet)
    with pytest.raises(ValueError, match="trailing"):
        drying.boundary_residuals(state, case, FIXED, PhysicalDerivatives(axes=(-1, -2)), *spacing, **inlet)
    with pytest.raises(ValueError, match="trailing"):
        drying.interior_operator(state, case, FIXED, SpectralDerivatives(axes=(2, 1)), *spacing)
    # Without airflow only diffusion and sources remain, which no backend touches.
    still = _case(x.shape, v=torch.zeros(x.shape, dtype=torch.float64))
    spectral = drying.interior_operator(state, still, FIXED, build_derivative_operator("spectral"), *spacing)
    physical = drying.interior_operator(state, still, FIXED, DERIVATIVES, *spacing)
    torch.testing.assert_close(spectral.heat, physical.heat, rtol=0.0, atol=0.0)
    torch.testing.assert_close(spectral.vapour, physical.vapour, rtol=0.0, atol=0.0)


class _ForeignDerivatives:
    """Delegate to finite differences as a protocol-conforming backend of a kind the drying residuals do not admit."""

    axes = (-2, -1)

    def gradient(self, field: Tensor, spacing_x: float | Tensor, spacing_y: float | Tensor) -> tuple[Tensor, Tensor]:
        return DERIVATIVES.gradient(field, spacing_x, spacing_y)

    def divergence(self, field_x: Tensor, field_y: Tensor, spacing_x: float | Tensor, spacing_y: float | Tensor) -> Tensor:
        return DERIVATIVES.divergence(field_x, field_y, spacing_x, spacing_y)


@pytest.mark.parametrize(
    ("derivatives", "spacing", "error", "refusal"),
    [
        (DERIVATIVES, (0.0, LY / 4), ValueError, "spacing_x must be one finite positive spacing"),
        (DERIVATIVES, (LX / 5, torch.tensor([LY / 4, LY / 4])), ValueError, "spacing_y must be one finite positive spacing"),
        (_ForeignDerivatives(), (LX / 5, LY / 4), TypeError, "interior residuals need PhysicalDerivatives or SpectralDerivatives"),
    ],
)
def test_interior_operator_refuses_invalid_spacings_and_unadmitted_backends(
    derivatives: DerivativeOperator, spacing: tuple[float | Tensor, float | Tensor], error: type[Exception], refusal: str
) -> None:
    shape = torch.Size([1, 5, 6])
    with pytest.raises(error, match=re.escape(refusal)):
        drying.interior_operator(_state(shape), _case(shape), FIXED, derivatives, *spacing)


@pytest.mark.parametrize(
    ("violated", "where", "value"),
    [
        ("absolute pressure", "p", -FIXED_MAPPING["p_ref"]),
        ("state.T within", "T", 0.0),
        ("vapour mole fraction", "phi", 50.0),
        ("eps_bed within", "eps_bed", -0.1),
        ("k_gr > 0", "k_gr", 0.0),
        ("T_in within", "T_in", 0.0),
        ("omega_in >= 0", "omega_in", -0.7),
    ],
)
def test_singular_physical_inputs_are_refused(violated: str, where: str, value: float) -> None:
    shape = torch.Size([1, 5, 6])
    field = {where: torch.full(shape, value, dtype=torch.float64)}
    scalar = {where: _scalar(value)}
    state = _state(shape, torch.float64, **(field if where in {"T", "phi"} else {}))
    case = _case(shape, torch.float64, **(field if where in {"p", "eps_bed"} else scalar if where == "k_gr" else {}))
    inlet = {"T_in": _scalar(300.0), "omega_in": _scalar(0.01)} | (scalar if where in {"T_in", "omega_in"} else {})
    with pytest.raises(drying.DryingDomainError, match=re.escape(violated)):
        drying.boundary_residuals(state, case, FIXED, DERIVATIVES, *_spacing(5, 6), **inlet)


def test_inputs_whose_properties_turn_non_finite_are_refused_naming_the_property() -> None:
    shape = torch.Size([1, 5, 6])
    spacing = _spacing(5, 6)
    # Finite C_osw = 1000 passes every input bound, but the Oswin power (phi / (1 - phi))^C_osw overflows at phi = 0.99.
    humid = _state(shape, phi=torch.full(shape, 0.99, dtype=torch.float64))
    with pytest.raises(ValueError, match="Oswin equilibrium water w_eq"):
        drying.interior_operator(humid, _case(shape, C_osw=_scalar(1000.0)), FIXED, DERIVATIVES, *spacing)
    # With M_v = 2 M_a the molar mass M_a X_a + M_v X_v vanishes at X_v = -1, which phi = -1 reaches at p_A = p_sat(T).
    T = torch.full(shape, 300.0, dtype=torch.float64)
    heavy = dataclasses.replace(FIXED, M_v=2.0 * drying.DRY_AIR_MOLAR_MASS, p_ref=float(drying.saturation_pressure(T)[0, 0, 0]))
    negative = _state(shape, T=T, phi=torch.full(shape, -1.0, dtype=torch.float64))
    with pytest.raises(ValueError, match="moist-air heat capacity C_p,g"):
        drying.interior_operator(negative, _case(shape, p=torch.zeros(shape, dtype=torch.float64)), heavy, DERIVATIVES, *spacing)


def test_phi_clip_must_stay_strictly_inside_the_unit_interval_in_the_evaluation_dtype() -> None:
    shape = torch.Size([1, 5, 6])
    # 1 - 1e-9 stays below 1 in float64 but rounds to 1 in float32, where the Oswin ratio would divide by zero.
    tight = drying.drying_fixed_values(FIXED_MAPPING | {"phi_clip_max": 1.0 - 1.0e-9})
    saturated = drying.interior_operator(_state(shape, phi=torch.ones(shape, dtype=torch.float64)), _case(shape), tight, DERIVATIVES, *_spacing(5, 6))
    assert bool(torch.isfinite(_term(saturated, "surface_water")).all())
    with pytest.raises(ValueError, match="clip"):
        drying.interior_operator(_state(shape, torch.float32), _case(shape, torch.float32), tight, DERIVATIVES, *_spacing(5, 6))


def test_per_case_and_inlet_values_must_be_exact_batch_scalars() -> None:
    shape = torch.Size([2, 5, 6])
    state, spacing = _state(shape), _spacing(5, 6)
    inlet = {"T_in": _scalar(300.0, batch=2), "omega_in": _scalar(0.01, batch=2)}
    with pytest.raises(ValueError, match="batch, 1, 1"):
        drying.interior_operator(state, _case(shape, f_surf=torch.full(shape, F_SURF, dtype=torch.float64)), FIXED, DERIVATIVES, *spacing)
    with pytest.raises(ValueError, match="batch, 1, 1"):
        drying.interior_storage(state, state, _case(shape, k_gr=_scalar(0.31)), FIXED, chi=1)
    shared_humidity = inlet | {"omega_in": torch.full((1, 1, 6), 0.01, dtype=torch.float64)}
    with pytest.raises(ValueError, match="batch, 1, 1"):
        drying.boundary_residuals(state, _case(shape), FIXED, DERIVATIVES, *spacing, **shared_humidity)


def test_inputs_and_fixed_values_are_refused_fail_closed() -> None:
    shape = torch.Size([1, 5, 6])
    state, case = _state(shape), _case(shape)
    spacing = _spacing(5, 6)
    with pytest.raises(ValueError, match="shape"):
        drying.interior_operator(_state(shape, phi=torch.full((1, 5, 7), 0.5, dtype=torch.float64)), case, FIXED, DERIVATIVES, *spacing)
    with pytest.raises(ValueError, match="shape"):
        drying.interior_operator(state, _case(shape, f_surf=torch.full((1, 2, 1), 0.3, dtype=torch.float64)), FIXED, DERIVATIVES, *spacing)
    with pytest.raises(ValueError, match="at least 4 points") as structural:
        drying.interior_operator(_state(torch.Size([1, 3, 6])), _case(torch.Size([1, 3, 6])), FIXED, DERIVATIVES, *spacing)
    assert not isinstance(structural.value, drying.DryingDomainError)
    with pytest.raises(drying.DryingDomainError, match="finite"):
        drying.interior_operator(_state(shape, T=torch.full(shape, math.nan, dtype=torch.float64)), case, FIXED, DERIVATIVES, *spacing)
    with pytest.raises(drying.DryingDomainError, match="finite"):
        drying.boundary_residuals(state, case, FIXED, DERIVATIVES, *spacing, T_in=_scalar(math.inf), omega_in=_scalar(0.01))
    with pytest.raises(TypeError, match="dtype"):
        drying.interior_storage(state, _state(shape, torch.float32), case, FIXED, chi=1)
    with pytest.raises(ValueError, match="chi"):
        drying.interior_storage(state, state, case, FIXED, chi=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="missing"):
        drying.drying_fixed_values({key: value for key, value in FIXED_MAPPING.items() if key != "U_wall"})
    with pytest.raises(TypeError, match="resolved number"):
        drying.drying_fixed_values(FIXED_MAPPING | {"h_fg": {"value": 2418200.0, "unit": "J/kg"}})


@pytest.mark.parametrize(
    ("name", "value", "refusal"),
    [("h_fg", math.nan, "finite and positive"), ("U_wall", 0.0, "finite and positive"), ("phi_clip_max", 1.0, "phi_clip_min < phi_clip_max < 1")],
)
def test_fixed_values_are_validated_on_every_construction_path(name: str, value: float, refusal: str) -> None:
    # Direct construction must refuse what the mapping path refuses; a NaN h_fg would otherwise give a NaN heat residual.
    with pytest.raises(ValueError, match=re.escape(refusal)):
        drying.DryingFixedValues(**(dataclasses.asdict(FIXED) | {name: value}))
    with pytest.raises(ValueError, match=re.escape(refusal)):
        drying.drying_fixed_values(FIXED_MAPPING | {name: value})


def test_float32_evaluation_keeps_dtype_and_matches_float64() -> None:
    ny, nx = 13, 17
    results = {}
    for dtype in (torch.float32, torch.float64):
        x, y = _grid(ny, nx, dtype)
        state = _state(x.shape, dtype, T=300.0 + 4.0 * x + 2.0 * y, phi=0.4 + 0.2 * x * y)
        case = _case(x.shape, dtype)
        rates = _state(x.shape, dtype, T=torch.full(x.shape, 1e-4, dtype=dtype), phi=torch.zeros(x.shape, dtype=dtype))
        residual = drying.interior_storage(state, rates, case, FIXED, chi=1) + drying.interior_operator(
            state, case, FIXED, DERIVATIVES, *_spacing(ny, nx)
        )
        boundary = drying.boundary_residuals(
            state, case, FIXED, DERIVATIVES, *_spacing(ny, nx), T_in=_scalar(300.0, dtype), omega_in=_scalar(0.01, dtype)
        )
        heat = _term(residual, "heat")
        assert heat.dtype == dtype
        assert boundary.inlet_heat.dtype == dtype
        results[dtype] = (heat, boundary.inlet_heat)
    for single, double in zip(results[torch.float32], results[torch.float64], strict=True):
        torch.testing.assert_close(single.double(), double, rtol=1e-3, atol=1e-3 * float(double.abs().max()))
