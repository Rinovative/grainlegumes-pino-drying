"""Verify the classical solvers: exact and manufactured references, inventories, water balance, mirror symmetry and refusals.

Responsibilities:
  - Check the flow solver against exact Darcy solutions, one of them with a pressure that needs the off-diagonal permeability, and that
    its velocity passes no side wall and nearly the same air through every row
  - Check the drying solver against a manufactured solution of the four coupled equations, refined in space and in time, whose inlet
    state follows from the transfer conditions and not from the inlet values
  - Check that coarsening keeps dry mass and water, and that the water leaving the bed is the water it loses
  - Check that a mirrored case gives the mirrored solution of an asymmetric case
  - Check the coarse axis averages, that no air flows back through inlet or outlet, and the refused options

Design principles:
  - Small synthetic beds with asymmetric fields; no published cases
  - A reference never comes from the solver under test; the manufactured source uses the property functions of the domain

This module does NOT:
  - Compare with COMSOL or measure wall time
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from src import domain
from src.analysis.classical_solvers import classical_solvers_drying as drying
from src.analysis.classical_solvers import classical_solvers_flow as flow
from src.analysis.classical_solvers import classical_solvers_grid as grid
from src.domain.physics import domain_physics_transient_drying as physics

_FIXED = physics.DryingFixedValues(
    cp_w=4180.0,
    h_fg=2.45e6,
    D_v_air=2.5e-5,
    M_v=0.018015,
    U_wall=0.5,
    p_ref=101325.0,
    phi_clip_min=1e-6,
    phi_clip_max=0.999,
    T_kin_ref=308.15,
)
_SCALARS = {
    "r_surf_0": 2e-4,
    "r_int_surf": 0.2,
    "f_surf": 0.3,
    "E_a": 25000.0,
    "A_osw": 12.0,
    "B_osw": -0.05,
    "C_osw": 0.35,
    "k_gr": 0.3,
    "cp_gr_dry": 1500.0,
}


def _flow_problem(count: int = 21) -> flow.FlowProblem:
    """Return an asymmetric heterogeneous bed with a full permeability tensor."""
    x, y = np.linspace(0.0, 1.2, 2 * count - 1), np.linspace(0.0, 0.75, count)
    X, Y = np.meshgrid(x, y)
    Kxx = 1e-8 * np.exp(0.5 * np.sin(3.0 * X + 1.0) + 0.3 * Y)
    Kyy = 1e-8 * np.exp(0.4 * np.cos(4.0 * X * Y) - 0.2 * X)
    return flow.FlowProblem(x, y, Kxx, 0.3 * np.sqrt(Kxx * Kyy) * np.sin(2.0 * X), Kyy, 200.0 + 20.0 * x)


def _drying_problem(count: int = 17, *, inlet: tuple[float, float] = (313.0, 0.008)) -> drying.DryingProblem:
    """Return a bed with an asymmetric divergence-free velocity, porosity and initial moisture, ventilated with constant air."""
    x, y = np.linspace(0.0, 1.2, 2 * count - 1), np.linspace(0.0, 0.75, count)
    X, Y = np.meshgrid(x, y)
    # Stream function psi: u = d psi / dy, v = -d psi / dx, no flow through the side walls.
    amplitude = 0.02 * np.sin(np.pi * X / 1.2) ** 2 * (1.0 + X)
    static = {
        "u": amplitude * np.cos(np.pi * Y / 0.75) * np.pi / 0.75,
        "v": 0.2 - np.gradient(amplitude, x, axis=1, edge_order=2) * np.sin(np.pi * Y / 0.75),
        "p": 300.0 * (1.0 - Y / 0.75),
        "eps_bed": 0.4 + 0.03 * np.sin(4.0 * X),
        "rho_bu_dry": 750.0 * (1.0 - 0.05 * np.sin(4.0 * X)),
    }
    T, phi = np.full_like(X, 293.0), np.full_like(X, 0.75)
    water, _, _ = domain.moisture.equilibrium_water_fields(phi, T, static["rho_bu_dry"], a_osw=12.0, b_osw=-0.05, c_osw=0.35)
    schedule = domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, 100.0]), np.array([inlet, inlet]))
    return drying.DryingProblem(x, y, static, _SCALARS, 288.0, schedule, _FIXED, np.stack([T, phi, water, water]))


def test_coarse_axis_averages_linear_fields_exactly_and_refuses_a_stride_that_does_not_fit() -> None:
    """Volume averages of a linear field are its midpoint values; a stride that misses the last node or leaves two nodes is refused."""
    fine = np.linspace(0.0, 1.0, 13)
    axis = grid.coarse_axis(fine, 4)
    assert axis.nodes == pytest.approx(fine[[0, 4, 8, 12]])
    assert axis.widths.sum() == pytest.approx(1.0)
    edges = np.concatenate(([0.0], axis.faces, [1.0]))
    assert axis.average @ (3.0 * fine + 1.0) == pytest.approx(3.0 * 0.5 * (edges[1:] + edges[:-1]) + 1.0)
    assert grid.interpolation_matrix(fine, axis.nodes) @ (2.0 * axis.nodes) == pytest.approx(2.0 * fine)
    for stride in (0, 5, 12):
        with pytest.raises(ValueError, match="must tile"):
            grid.coarse_axis(fine, stride)


def test_flow_is_exact_for_a_uniform_bed_and_converges_for_an_anisotropic_harmonic_pressure() -> None:
    """
    A uniform bed gives plug flow; p = sinh(k (H - y)) cos(k x) with a no-flow wall at both sides converges with second order.

    The manufactured pressure solves Kxx p_xx + Kyy p_yy = 0 for k_y = k sqrt(Kxx / Kyy).
    """
    x, y = np.linspace(0.0, 1.0, 9), np.linspace(0.0, 0.5, 7)
    uniform = np.full((7, 9), 1e-8)
    p, u, v = flow.solve_flow(flow.FlowProblem(x, y, uniform, 0.0 * uniform, uniform, np.full(9, 100.0)))
    assert p == pytest.approx(np.broadcast_to(100.0 * (1.0 - y / 0.5)[:, None], p.shape), abs=1e-9)
    assert np.abs(u).max() < 1e-12
    assert v == pytest.approx(np.full_like(v, 1e-8 * 200.0 / domain.physics.contracts.AIR_DYNAMIC_VISCOSITY))

    errors = []
    for count in (11, 21, 41):
        x, y = np.linspace(0.0, 1.0, count), np.linspace(0.0, 0.5, count)
        X, Y = np.meshgrid(x, y)
        wave, decay = np.pi, np.pi * np.sqrt(4.0)
        exact = np.sinh(decay * (0.5 - Y)) * np.cos(wave * X)
        ones = np.ones_like(X)
        p, _, _ = flow.solve_flow(flow.FlowProblem(x, y, 4e-8 * ones, 0.0 * ones, 1e-8 * ones, exact[0]))
        errors.append(np.sqrt(np.square(p - exact).mean()))
    assert np.log2(np.array(errors[:-1]) / errors[1:]) == pytest.approx(2.0, abs=0.15)


def test_flow_converges_to_a_pressure_that_needs_the_off_diagonal_permeability() -> None:
    """
    Plug flow through a tensor bed with a pressure that varies across it converges with second order in pressure and velocity.

    For p = P (1 - y/H) (1 + 0.8 cos(pi x/L) y/H) the tensor is chosen so that -K grad p / mu = (0, v0): Kxy = -Kxx p_x / p_y and
    Kyy = -mu v0 / p_y + Kxx (p_x / p_y)^2, positive definite because p falls along y. Without Kxy the pressure is another one.
    """
    speed, viscosity = 0.2, domain.physics.contracts.AIR_DYNAMIC_VISCOSITY
    errors = []
    for count in (17, 33, 65):
        x, y = np.linspace(0.0, 1.2, count), np.linspace(0.0, 0.75, count)
        X, Y = np.meshgrid(x, y)
        across, slope, along = 0.8 * np.cos(np.pi * X / 1.2), -0.8 * np.pi / 1.2 * np.sin(np.pi * X / 1.2), Y / 0.75
        exact = 200.0 * (1.0 - along) * (1.0 + across * along)
        p_x, p_y = 200.0 * (1.0 - along) * along * slope, 200.0 / 0.75 * (across * (1.0 - 2.0 * along) - 1.0)
        Kxx = 2e-8 * (1.0 + 0.3 * np.sin(3.0 * X) * Y)
        Kxy, Kyy = -Kxx * p_x / p_y, -viscosity * speed / p_y + Kxx * (p_x / p_y) ** 2
        problem = flow.FlowProblem(x, y, Kxx, Kxy, Kyy, exact[0])
        p, u, v = flow.solve_flow(problem)
        errors.append([np.sqrt(np.square(miss).mean()) for miss in ((p - exact) / 200.0, u / speed, v / speed - 1.0)])
    assert np.log2(np.array(errors[:-1]) / errors[1:]) == pytest.approx(2.0, abs=0.35)
    without, _, _ = flow.solve_flow(dataclasses.replace(problem, Kxy=0.0 * Kxy))
    assert np.sqrt(np.square((without - exact) / 200.0).mean()) > 100.0 * errors[-1][0]


def test_flow_with_a_full_tensor_closes_the_walls_conserves_the_air_flux_and_a_coarser_solve_approaches_the_fine_one() -> None:
    """
    No air passes the side walls of a heterogeneous anisotropic bed although it flows across inside, and nearly the same air passes every row.

    Halving the stride reduces the error.
    """
    problem = _flow_problem(41)
    fine, middle, coarse = (flow.solve_flow(problem, stride=stride) for stride in (1, 2, 4))
    for _pressure, across, along in (fine, coarse):
        assert (across[:, [0, -1]] == 0.0).all()
        assert np.abs(across[:, 1:-1]).max() > 0.1 * along.mean()
    flux = np.trapezoid(fine[2], problem.x, axis=1)[1:-1]
    assert flux == pytest.approx(np.full_like(flux, flux.mean()), rel=5e-3)
    assert np.linalg.norm(middle - fine) < 0.5 * np.linalg.norm(coarse - fine)


def test_mirrored_flow_and_drying_cases_give_the_mirrored_solution() -> None:
    """Reflecting an asymmetric case reflects its solution to rounding; without the sign change of the odd fields it does not."""
    problem = _flow_problem()
    signs = np.array([1.0, -1.0, 1.0])[:, None, None]
    solution = flow.solve_flow(problem)
    mirrored = flow.solve_flow(problem.mirrored())[..., ::-1] * signs
    assert np.abs(mirrored - solution).max() < 1e-9 * np.abs(solution).max()
    wrong = dataclasses.replace(problem.mirrored(), Kxy=problem.Kxy[:, ::-1])
    assert np.abs(flow.solve_flow(wrong)[..., ::-1] * signs - solution)[1:].max() > 1e-3 * np.abs(solution[1:]).max()

    bed = _drying_problem()
    states = drying.solve_drying(bed, end_h=2.0, stride=2).states
    reflected = drying.solve_drying(bed.mirrored(), end_h=2.0, stride=2).states[..., ::-1]
    assert np.abs(states - states[..., ::-1]).max() > 1e-2
    assert np.abs(reflected - states).max(axis=(0, 2, 3)) == pytest.approx(0.0, abs=1e-4)


def test_coarsening_a_heterogeneous_bed_keeps_its_dry_mass_and_its_water() -> None:
    """Dry mass and grain water plus pore vapour of rough fields are the same on the stored grid and on the coarse volumes."""
    generator, problem = np.random.default_rng(0), _drying_problem()
    levels = {
        "eps_bed": (0.3, 0.5),
        "rho_bu_dry": (500.0, 1000.0),
        "T": (290.0, 310.0),
        "phi": (0.3, 0.9),
        "w_surf": (50.0, 200.0),
        "w_int": (50.0, 200.0),
    }
    rough = {name: generator.uniform(*level, problem.static["p"].shape) for name, level in levels.items()}
    static = {**problem.static, "eps_bed": rough["eps_bed"], "rho_bu_dry": rough["rho_bu_dry"]}
    initial = np.stack([rough[name] for name in ("T", "phi", "w_surf", "w_int")])
    solver = drying.VolumeSolver(dataclasses.replace(problem, static=static, initial=initial), stride=4)

    def total(field: np.ndarray) -> float:
        """Integrate a stored nodal field that is linear between its nodes."""
        return float(np.trapezoid(np.trapezoid(field, problem.x, axis=1), problem.y))

    vapour = rough["eps_bed"] * domain.moist_air.vapour_density(torch.from_numpy(rough["phi"]), torch.from_numpy(rough["T"]), _FIXED.M_v).numpy()
    share = _SCALARS["f_surf"]
    assert solver.volume @ solver.rho_bu == pytest.approx(total(rough["rho_bu_dry"]), rel=1e-12)
    assert solver.water(solver.start()) == pytest.approx(total(share * rough["w_surf"] + (1.0 - share) * rough["w_int"] + vapour), rel=1e-12)


@pytest.mark.parametrize("convection", ["upwind", "central"])
def test_drying_conserves_water_and_dries_the_bed_from_the_inlet(convection: drying.Convection) -> None:
    """The water leaving through the boundaries equals the water lost by grain and air; the inlet side dries first."""
    solution = drying.solve_drying(_drying_problem(), end_h=4.0, step_h=0.5, stride=1, convection=convection)
    assert solution.balance_gap < 1e-5
    assert solution.times_h.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    surface = solution.states[-1, 2].mean(axis=1)
    assert surface[1] < surface[-2] < solution.states[0, 2].mean()


# The manufactured case: conduction, vapour diffusion and wall loss as large as the other terms, humid air at a steady temperature.
_STRONG = dataclasses.replace(_FIXED, D_v_air=2e-2, U_wall=20.0)
_STRONG_SCALARS = {**_SCALARS, "k_gr": 20.0}
_LENGTH, _HEIGHT, _T_IN = 1.2, 0.75, 300.0


def _incoming_vapour(x: torch.Tensor, hours: torch.Tensor) -> torch.Tensor:
    """Return the vapour density of the incoming air, whose humidity ratio rises linearly in time."""
    return physics.inlet_vapour_density(torch.full_like(x, _T_IN), 0.008 + 0.001 * hours, _STRONG)


def _manufactured_fields(x: torch.Tensor, y: torch.Tensor, hours: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Return the static fields and the exact states of the manufactured drying case, all smooth in x, y and time.

    The velocity follows from a stream function. At the inlet T and the vapour mass fraction lie above those of the incoming air, most in
    the middle of the bed, and their slopes along y come from the two transfer conditions, k dT/dy = rho_g cp v (T - T_in) and
    rho_g D d omega/dy = v (rho_v - rho_in). T carries the wall loss, k dT/dn = -U (T - T_amb) with T_amb = T_in; every other normal gradient
    of the two is zero, and phi follows from them. The grain waters, which no transport evens out, have no gradient normal to the boundary,
    where the average over a half volume is otherwise only first-order accurate.
    """
    across, along = torch.cos(math.pi * x / _LENGTH), torch.cos(math.pi * y / _HEIGHT)
    rise, wave, swing = 0.5 * (1.0 - along), torch.cos(2.0 * hours), torch.sin(2.0 * hours)
    # The excess has value and slope zero at both walls; its slope function has slope one at the inlet, value and slope zero at the outlet.
    middle, entry = torch.sin(math.pi * x / _LENGTH) ** 2, y * (1.0 - y / _HEIGHT) ** 2
    gauge, dry = 300.0 * (1.0 - y / _HEIGHT), 750.0 * (1.0 + 0.1 * across * along)
    k_gr, M_v, speed, porosity = torch.tensor(_STRONG_SCALARS["k_gr"]), _STRONG.M_v, 0.1, 0.4 + 0.04 * torch.sin(2.0 * math.pi * x / _LENGTH)

    def humidity(fraction: torch.Tensor, T: torch.Tensor, pressure: torch.Tensor) -> torch.Tensor:
        """Return phi of a vapour mass fraction."""
        dry_mass = domain.moist_air.DRY_AIR_MOLAR_MASS
        return fraction * dry_mass / (M_v + fraction * (dry_mass - M_v)) * pressure / domain.moist_air.saturation_pressure(T)

    T_in, pressure, rho_in = torch.full_like(x, _T_IN), torch.full_like(x, 300.0 + _STRONG.p_ref), _incoming_vapour(x, hours)
    phi_in = rho_in / domain.moist_air.vapour_density(torch.ones_like(x), T_in, M_v)
    incoming = domain.moist_air.vapour_density(phi_in, T_in, M_v) / domain.moist_air.moist_air_density(phi_in, T_in, pressure, M_v)
    T_0, fraction_0 = T_in + 3.0 * middle * (1.0 + 0.5 * swing), incoming + 0.002 * middle * (1.0 + 0.5 * wave)
    phi_0 = humidity(fraction_0, T_0, pressure)
    rho_g, cp = domain.moist_air.moist_air_density(phi_0, T_0, pressure, M_v), domain.moist_air.moist_air_heat_capacity(phi_0, T_0, pressure, M_v)
    steep_T = rho_g * cp * speed * (T_0 - T_in) / physics.effective_conductivity(T_0, porosity, k_gr)
    steep = speed * (domain.moist_air.vapour_density(phi_0, T_0, M_v) - rho_in) / (rho_g * physics.effective_diffusivity(porosity, _STRONG.D_v_air))
    warm = 15.0 * rise * (1.0 + 0.5 * swing)
    slope = _STRONG.U_wall / physics.effective_conductivity(T_in + warm, torch.full_like(x, 0.4), k_gr)
    T = T_0 + steep_T * entry + warm * (1.0 + slope * x * (1.0 - x / _LENGTH))
    fraction = fraction_0 + steep * entry + 0.006 * rise * (1.0 + 0.3 * across) * (1.0 + 0.5 * wave)
    return {
        "u": 0.01 * math.pi / _HEIGHT * torch.sin(math.pi * x / _LENGTH) ** 2 * along,
        "v": speed - 0.01 * math.pi / _LENGTH * torch.sin(2.0 * math.pi * x / _LENGTH) * torch.sin(math.pi * y / _HEIGHT),
        "p": gauge,
        "eps_bed": 0.4 + (porosity - 0.4) * along,
        "rho_bu_dry": dry,
        "T": T,
        "phi": humidity(fraction, T, gauge + _STRONG.p_ref),
        "w_surf": dry * (0.14 + 0.03 * across * rise + 0.02 * wave),
        "w_int": dry * (0.18 + 0.02 * across * rise + 0.02 * swing),
    }


def _nodes(x: np.ndarray, y: np.ndarray, hours: float) -> list[torch.Tensor]:
    """Return x, y and the time at every node ``[y, x]``."""
    Y, X = torch.meshgrid(torch.from_numpy(y), torch.from_numpy(x), indexing="ij")
    return [X.contiguous(), Y.contiguous(), torch.full_like(X, hours)]


def _manufactured_source(x: np.ndarray, y: np.ndarray, hours: float) -> np.ndarray:
    """
    Return the rates per second of T, rho_v, w_surf and w_int that the drying equations need to keep the manufactured states.

    Properties and exchange rates are the maintained ones, so the solver, which eliminates the grain water by hand, is bound to them.
    """
    X, Y, t = (value.requires_grad_() for value in _nodes(x, y, hours))
    fields = _manufactured_fields(X, Y, t)
    T, phi, surface, internal, eps, dry = (fields[name] for name in ("T", "phi", "w_surf", "w_int", "eps_bed", "rho_bu_dry"))
    scalars = {name: torch.tensor(value, dtype=torch.float64) for name, value in {**_STRONG_SCALARS, "T_amb": _T_IN}.items()}
    state = physics.DryingState(T, phi, surface, internal)
    case = physics.DryingCase(**{name: fields[name] for name in ("eps_bed", "rho_bu_dry", "u", "v", "p")}, **scalars)
    share, pressure = scalars["f_surf"], fields["p"] + _STRONG.p_ref

    def slopes(value: torch.Tensor, *by: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return the exact pointwise derivatives of a field."""
        return torch.autograd.grad(value.sum(), by, create_graph=True)

    def transport(coefficient: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """Return div(coefficient grad value)."""
        value_x, value_y = slopes(value, X, Y)
        return slopes(coefficient * value_x, X)[0] + slopes(coefficient * value_y, Y)[0]

    rho_v, rho_g = domain.moist_air.vapour_density(phi, T, _STRONG.M_v), domain.moist_air.moist_air_density(phi, T, pressure, _STRONG.M_v)
    gas = rho_g * domain.moist_air.moist_air_heat_capacity(phi, T, pressure, _STRONG.M_v)
    water, constants = share * surface + (1.0 - share) * internal, {"cp_w": _STRONG.cp_w, "M_v": _STRONG.M_v}
    capacity = physics.effective_heat_capacity(T, phi, pressure, water, eps, dry, scalars["cp_gr_dry"], **constants)
    evaporation, exchange = physics.evaporation_rate(state, case, _STRONG), physics.internal_transfer(state, case, _STRONG)
    (T_x, T_y, T_t), (rho_x, rho_y, rho_t) = slopes(T, X, Y, t), slopes(rho_v, X, Y, t)
    conduction = transport(physics.effective_conductivity(T, eps, scalars["k_gr"]), T)
    diffusion = transport(rho_g * physics.effective_diffusivity(eps, _STRONG.D_v_air), rho_v / rho_g)
    rates = (
        T_t / 3600.0 + (gas * (fields["u"] * T_x + fields["v"] * T_y) - conduction + _STRONG.h_fg * evaporation) / capacity,
        rho_t / 3600.0 + (fields["u"] * rho_x + fields["v"] * rho_y - diffusion - evaporation) / eps,
        slopes(surface, t)[0] / 3600.0 + (evaporation - exchange) / share,
        slopes(internal, t)[0] / 3600.0 + exchange / (1.0 - share),
    )
    return torch.stack(rates).detach().numpy()


def _manufactured_error(stride: int, step_h: float, *, scheme: drying.TimeScheme, convection: drying.Convection) -> np.ndarray:
    """Return the RMS error of T, phi, w_surf and w_int against the exact states after two hours, over their spatial variation."""
    x, y, names = np.linspace(0.0, _LENGTH, 65), np.linspace(0.0, _HEIGHT, 33), ("T", "phi", "w_surf", "w_int")
    start, exact = ({name: field.numpy() for name, field in _manufactured_fields(*_nodes(x, y, hours)).items()} for hours in (0.0, 2.0))
    inlet = domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, 10.0]), np.array([[_T_IN, 0.008], [_T_IN, 0.018]]))
    static = {name: field for name, field in start.items() if name not in names}
    problem = drying.DryingProblem(x, y, static, _STRONG_SCALARS, _T_IN, inlet, _STRONG, np.stack([start[name] for name in names]))
    options = {"end_h": 2.0, "output_h": 2.0, "scheme": scheme, "convection": convection}
    solution = drying.solve_drying(problem, stride=stride, step_h=step_h, source=_manufactured_source, **options)
    target = np.stack([exact[name] for name in names])
    return np.sqrt(np.square(solution.states[-1] - target).mean(axis=(1, 2))) / target.std(axis=(1, 2))


@pytest.mark.parametrize(
    ("refined", "scheme", "convection", "order"),
    [
        ("space", "sdirk2", "central", 2.0),
        ("space", "sdirk2", "upwind", 1.0),
        ("time", "sdirk2", "central", 2.0),
        ("time", "backward_euler", "central", 1.0),
    ],
)
def test_drying_converges_to_a_manufactured_solution_of_the_coupled_equations(
    refined: str, scheme: drying.TimeScheme, convection: drying.Convection, order: float
) -> None:
    """
    Halving the grid or the step reduces the error of all four states against exact fields with the order of the scheme.

    Every equation is driven by its exact source, so an error in latent heat, sorption, convection, diffusion, conduction,
    storage, wall loss or inlet transfer leaves an error that refinement does not remove. Upwinding is first order in the convected states.
    """
    settings = ((4, 1.0 / 32.0), (2, 1.0 / 32.0)) if refined == "space" else ((1, 0.5), (1, 0.25))
    coarse, fine = (_manufactured_error(stride, step_h, scheme=scheme, convection=convection) for stride, step_h in settings)
    observed = np.log2(coarse / fine)[: 2 if convection == "upwind" else 4]
    assert observed == pytest.approx(order, abs=0.35), f"observed orders {observed}"


def test_a_prescribed_inlet_value_does_not_reach_the_manufactured_solution(monkeypatch: pytest.MonkeyPatch) -> None:
    """With an exchange at the inlet row far faster than the air, which holds it at the inlet values, refinement no longer reduces the error."""
    assemble = drying.VolumeSolver.__init__

    def prescribe(self: drying.VolumeSolver, problem: drying.DryingProblem, **options: Any) -> None:
        """Assemble the operators and add the exchange."""
        assemble(self, problem, **options)
        held = np.where(self.inflow > 0.0, 1e3, 0.0)
        self.inflow, self.advection = self.inflow + held, self.advection + sp.diags(held)

    monkeypatch.setattr(drying.VolumeSolver, "__init__", prescribe)
    coarse, fine = (_manufactured_error(stride, 1.0 / 32.0, scheme="sdirk2", convection="central") for stride in (4, 2))
    assert np.log2(coarse / fine)[:2].max() < 0.5


def test_air_that_would_flow_back_is_stopped_at_its_face_and_a_wet_bed_in_warm_air_is_solved() -> None:
    """
    A pocket of reversed air at each end closes faces in its corner alone; the remaining flow has no sources and dries the bed.

    The first step moves the still air of the pocket across the bend at the clip of the isotherm, where unlimited updates cycle.
    """
    problem = _drying_problem(9, inlet=(315.0, 0.009))
    v = problem.static["v"].copy()
    v[:4, -4:] *= 0.1
    v[0, -3:], v[-1, :3] = -0.5, -0.5
    T, phi = np.full_like(v, 288.0), np.full_like(v, 0.95)
    water, _, _ = domain.moisture.equilibrium_water_fields(phi, T, problem.static["rho_bu_dry"], a_osw=12.0, b_osw=-0.05, c_osw=0.35)
    wet = dataclasses.replace(problem, static={**problem.static, "v": v}, initial=np.stack([T, phi, water, water]))
    solver = drying.VolumeSolver(wet, stride=1)
    inflow, outflow = solver.inflow.reshape(solver.shape)[0], solver.outflow.reshape(solver.shape)[-1]
    assert [np.flatnonzero(flux == 0.0).tolist() for flux in (inflow, outflow)] == [[14, 15, 16], [1, 2]]
    assert min(inflow.min(), outflow.min()) == 0.0
    np.testing.assert_allclose(solver.advection @ np.ones(solver.volume.size), solver.inflow, atol=1e-12)  # as much leaves a volume as enters it
    solution = drying.solve_drying(wet, end_h=2.0)
    assert 0.0 <= solution.balance_gap < 1e-3


def test_solvers_refuse_reversed_air_unknown_options_partial_steps_and_strides_that_do_not_fit() -> None:
    """Reversed air, an unknown scheme, an output interval of no whole number of steps, and a stride that does not fit both axes are refused."""
    problem = _drying_problem(9)
    reversed_air = dataclasses.replace(problem, static={**problem.static, "v": -problem.static["v"]})
    with pytest.raises(ValueError, match="No air passes"):
        drying.solve_drying(reversed_air, end_h=1.0, stride=2)
    with pytest.raises(ValueError, match="Unknown time scheme"):
        drying.solve_drying(problem, end_h=1.0, scheme="euler")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="whole multiple"):
        drying.solve_drying(problem, end_h=1.0, step_h=0.3)
    # The 9 x 17 grid: stride 3 misses the last nodes, stride 8 leaves two nodes along y.
    air = _flow_problem(9)
    for stride in (3, 8):
        with pytest.raises(ValueError, match="must tile"):
            drying.solve_drying(problem, end_h=1.0, stride=stride)
        with pytest.raises(ValueError, match="must tile"):
            flow.solve_flow(air, stride=stride)
