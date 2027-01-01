"""Solve the transient drying equations with implicit finite volumes on a given velocity field.

Responsibilities:
  - Advance T, phi, w_surf and w_int from a stored initial state on a coarsened grid
  - Return the states on the stored grid at regular output times with the relative water-balance gap
  - Let a caller continue from any state on the solver's own volumes, without the detour over the stored grid

Design principles:
  - Property functions come from the domain's drying equations, so every coefficient exists once
  - Coarsening keeps inventories: dry mass, both grain waters and pore vapour are averaged as volumes, and the coarse state follows from them
  - Face fluxes are projected to be discretely divergence-free; conservative and advective convection then agree
  - No air leaves at the inlet or enters at the outlet, as in COMSOL's flow: a predicted airflow that does is changed to one that does not
  - The two grain-water equations are linear in w_eq and are eliminated per volume inside each implicit solve

This module does NOT:
  - Solve the airflow, read Datasets, compare with a reference or measure time

Notes:
  Volumes: node-centred with faces midway between the nodes, half volumes on the domain boundary.
  Time: ``backward_euler``, or ``sdirk2``, the two-stage L-stable method with gamma = 1 - 1/sqrt(2).
  Convection: ``upwind`` (first order) or ``central`` (mean of the two nodes of a face).
  Nonlinear solve: a chord iteration that keeps one LU factorization over steps and renews it when the updates shrink too slowly.
  Bend: the sorption isotherm is steepest just below its clip at ``phi_clip_max`` and constant above it; an update that would pass it stops there.

"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sparse_linalg
import torch

from src import domain
from src.domain.physics import domain_physics_transient_drying as physics

from . import classical_solvers_grid as grid

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    # Rates per second ``[4, y, x]`` of T, rho_v, w_surf and w_int at the given x and y nodes and time in h.
    SourceTerm = Callable[[np.ndarray, np.ndarray, float], np.ndarray]

TimeScheme = Literal["backward_euler", "sdirk2"]
Convection = Literal["upwind", "central"]
SDIRK_GAMMA: Final = 1.0 - 1.0 / math.sqrt(2.0)
# The two settings every comparison uses, both with SDIRK2 and central convection; the strides tile the 251 x 401 grid.
SETTINGS: Final[Mapping[str, Mapping[str, Any]]] = {"fast": {"stride": 10, "step_h": 1.0}, "accurate": {"stride": 5, "step_h": 0.25}}
# Largest accepted last update of T in K and of phi.
TOLERANCE_T: Final = 1e-3
TOLERANCE_PHI: Final = 1e-5
_SLOW_RATE: Final = 0.2
_MAX_ITERATIONS: Final = 25
_SLOPE_STEP_K: Final = 1e-3
_SLOPE_STEP_PHI: Final = 1e-6
_SECONDS_PER_HOUR: Final = 3600.0


@dataclass(frozen=True, slots=True)
class DryingProblem:
    """
    Hold one drying case on a uniform grid.

    Attributes
    ----------
    x, y : numpy.ndarray
        Uniform node positions in m; the air enters at ``y[0]``.
    static : Mapping[str, numpy.ndarray]
        ``u``, ``v``, gauge ``p``, ``eps_bed`` and ``rho_bu_dry`` as ``[y, x]`` fields.
    scalars : Mapping[str, float]
        Material scalars of the transient Dataset contract.
    T_amb : float
        Ambient temperature in K.
    schedule : domain.time_axis.PiecewiseLinearSchedule
        Inlet temperature and humidity ratio.
    fixed : domain.physics.transient_drying.DryingFixedValues
        Fixed physical values.
    initial : numpy.ndarray
        Initial ``T``, ``phi``, ``w_surf`` and ``w_int`` as ``[4, y, x]``.

    """

    x: np.ndarray
    y: np.ndarray
    static: Mapping[str, np.ndarray]
    scalars: Mapping[str, float]
    T_amb: float
    schedule: domain.time_axis.PiecewiseLinearSchedule
    fixed: physics.DryingFixedValues
    initial: np.ndarray

    def mirrored(self) -> DryingProblem:
        """Return the case reflected from left to right; the cross velocity changes its sign."""
        static = {name: (-1.0 if name == "u" else 1.0) * grid.mirror(field) for name, field in self.static.items()}
        return replace(self, static=static, initial=grid.mirror(self.initial))


@dataclass(frozen=True, slots=True)
class DryingSolution:
    """
    Hold one solved trajectory.

    Attributes
    ----------
    times_h : numpy.ndarray
        Output times in h, the start included.
    states : numpy.ndarray
        Float32 ``[time, 4, y, x]`` states ``T``, ``phi``, ``w_surf``, ``w_int`` on the stored grid.
    balance_gap : float
        Boundary outflow minus the water lost by grain and pore gas, relative to the water lost.

    """

    times_h: np.ndarray
    states: np.ndarray
    balance_gap: float


def _numpy(function: Callable[..., torch.Tensor]) -> Callable[..., np.ndarray]:
    """Return a domain property function that takes and gives NumPy arrays."""
    return lambda *args, **options: function(*(torch.from_numpy(a) if isinstance(a, np.ndarray) else a for a in args), **options).numpy()


_density = _numpy(domain.moist_air.moist_air_density)
_gas_heat_capacity = _numpy(domain.moist_air.moist_air_heat_capacity)
_bed_heat_capacity = _numpy(physics.effective_heat_capacity)
_conductivity = _numpy(physics.effective_conductivity)
_diffusivity = _numpy(physics.effective_diffusivity)
_vapour = _numpy(domain.moist_air.vapour_density)
_equilibrium = _numpy(physics.equilibrium_water)
_inlet_vapour = _numpy(physics.inlet_vapour_density)


def _factorize(matrix: Any) -> Any:
    """Return the sparse LU factors of a structurally symmetric matrix."""
    return sparse_linalg.splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})


class VolumeSolver:
    """
    Hold the finite-volume operators of one case and advance its state on the solver's own volumes.

    A state is ``[4, volume]`` with T, rho_v, w_surf and w_int; :meth:`nodal` gives phi for rho_v.
    """

    def __init__(self, problem: DryingProblem, *, stride: int, convection: Convection = "central", source: SourceTerm | None = None) -> None:
        """Assemble transport and storage operators on the coarsened grid."""
        self.problem, self.fixed, self.scalars, self.source = problem, problem.fixed, problem.scalars, source
        self.axis_x, self.axis_y = grid.coarse_axis(problem.x, stride), grid.coarse_axis(problem.y, stride)
        widths_x, widths_y = self.axis_x.widths, self.axis_y.widths
        self.shape = (widths_y.size, widths_x.size)
        static = {name: self.restrict(field) for name, field in problem.static.items()}
        self.eps, self.rho_bu, self.pressure = static["eps_bed"], static["rho_bu_dry"], static["p"] + self.fixed.p_ref
        scalars = {name: torch.tensor(value, dtype=torch.float64) for name, value in {**problem.scalars, "T_amb": problem.T_amb}.items()}
        self.case = physics.DryingCase(**{name: torch.from_numpy(field) for name, field in static.items()}, **scalars)
        self.diffusivity = _diffusivity(self.eps, self.fixed.D_v_air)
        self.volume = np.outer(widths_y, widths_x).ravel()
        # Inner faces: every x face from left to right, then every y face from inlet to outlet.
        index = np.arange(self.volume.size).reshape(self.shape)
        first = np.concatenate((index[:, :-1].ravel(), index[:-1].ravel()))
        second = np.concatenate((index[:, 1:].ravel(), index[1:].ravel()))
        faces, ones = np.arange(first.size), np.ones(first.size)
        shape = (first.size, self.volume.size)
        self.jump = sp.csr_matrix((np.concatenate((ones, -ones)), (np.tile(faces, 2), np.concatenate((first, second)))), shape=shape)
        self.mean = abs(self.jump) * 0.5
        across = (widths_y[:, None] / np.diff(self.axis_x.nodes)[None, :], widths_x[None, :] / np.diff(self.axis_y.nodes)[:, None])
        self.transmissibility = np.concatenate([part.ravel() for part in across])
        inner, inflow, outflow = self._projected_fluxes(index)
        self.inflow, self.outflow = np.zeros(self.volume.size), np.zeros(self.volume.size)
        self.inflow[index[0]], self.outflow[index[-1]] = inflow, outflow
        upstream = sp.csr_matrix((ones, (faces, np.where(inner >= 0, first, second))), shape=shape)
        self.advection = (self.jump.T @ sp.diags(inner) @ (upstream if convection == "upwind" else self.mean) + sp.diags(self.outflow)).tocsr()
        wall = np.zeros(self.shape)
        wall[:, [0, -1]] = self.fixed.U_wall * widths_y[:, None]
        self.wall = wall.ravel()
        self.factors: Any = None
        self.factors_tau = math.nan

    def _projected_fluxes(self, index: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the inner, inlet and outlet volume fluxes per metre depth, changed least to be divergence-free in every volume.

        Boundary faces through which the air would then flow back are closed for good and the fluxes of the others are changed least anew,
        until none is left that does.
        """
        x, y, u, v = self.problem.x, self.problem.y, self.problem.static["u"], self.problem.static["v"]
        flux_x = (self.axis_y.average @ u @ grid.interpolation_matrix(self.axis_x.faces, x).T) * self.axis_y.widths[:, None]
        flux_y = (grid.interpolation_matrix(self.axis_y.faces, y) @ v @ self.axis_x.average.T) * self.axis_x.widths[None, :]
        ends = [(self.axis_x.average @ v[row]) * self.axis_x.widths for row in (0, -1)]
        raw = np.concatenate((flux_x.ravel(), flux_y.ravel(), *ends))
        columns, count = np.arange(index.shape[1]), index.shape[1]
        boundary = [sp.csr_matrix((np.full(count, sign), (index[row], columns)), shape=(index.size, count)) for row, sign in ((0, -1.0), (-1, 1.0))]
        divergence = sp.hstack([self.jump.T, *boundary]).tocsr()
        inner, open_faces = self.transmissibility.size, np.ones(raw.size, dtype=bool)
        while open_faces[inner : inner + count].any() and open_faces[inner + count :].any():
            kept, flux = divergence[:, open_faces], np.zeros(raw.size)
            flux[open_faces] = raw[open_faces] - kept.T @ _factorize(kept @ kept.T).solve(kept @ raw[open_faces])
            back = np.flatnonzero(flux[inner:] < 0.0) + inner
            if not back.size:
                return flux[:inner], flux[inner : inner + count], flux[inner + count :]
            open_faces[back] = False
        message = "No air passes from the inlet to the outlet."
        raise ValueError(message)

    def restrict(self, field: np.ndarray) -> np.ndarray:
        """Return the volume averages of a stored field."""
        return (self.axis_y.average @ field @ self.axis_x.average.T).ravel()

    def start(self) -> np.ndarray:
        """Return the initial state; grain water and pore vapour keep their inventories."""
        T, phi, *water = self.problem.initial.astype(np.float64)
        rho_v = self.restrict(self.problem.static["eps_bed"] * _vapour(phi, T, self.fixed.M_v)) / self.eps
        return np.stack([self.restrict(T), rho_v, *map(self.restrict, water)])

    def nodal(self, state: np.ndarray) -> np.ndarray:
        """Return T, phi, w_surf and w_int of every volume; phi follows from vapour density and temperature."""
        return np.stack([state[0], state[1] / _vapour(1.0, state[0], self.fixed.M_v), *state[2:]])

    def fine(self, state: np.ndarray) -> np.ndarray:
        """Return T, phi, w_surf and w_int on the stored grid; grain water is interpolated per dry mass."""
        lift_x = grid.interpolation_matrix(self.problem.x, self.axis_x.nodes)
        lift_y = grid.interpolation_matrix(self.problem.y, self.axis_y.nodes)
        dry, (T, phi, surface, internal) = self.problem.static["rho_bu_dry"], self.nodal(state)
        parts = ((T, 1.0), (phi, 1.0), (surface / self.rho_bu, dry), (internal / self.rho_bu, dry))
        return np.stack([factor * (lift_y @ field.reshape(self.shape) @ lift_x.T) for field, factor in parts]).astype(np.float32)

    def water(self, state: np.ndarray) -> float:
        """Return grain water plus pore vapour in kg per metre depth."""
        share = self.scalars["f_surf"]
        return float(self.volume @ (share * state[2] + (1.0 - share) * state[3] + self.eps * state[1]))

    def _diffusion(self, conductance: np.ndarray) -> Any:
        """Return the diffusion matrix of face conductances."""
        return self.jump.T @ sp.diags(conductance) @ self.jump

    def solve(self, base: np.ndarray, tau: float, hours: float, guess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Solve ``y = base + tau * rate(y, hours)`` for the state ``y``, a source being part of the rate.

        Returns ``y`` and the vapour flows through inlet and outlet in kg/s per metre depth.
        """
        if self.source is not None:
            base = base + tau * self.source(self.axis_x.nodes, self.axis_y.nodes, hours).reshape(base.shape)
        s, fixed, volume = self.scalars, self.fixed, self.volume
        T, phi, *_ = self.nodal(guess)
        T_in, omega_in = self.problem.schedule.at(np.array([hours]))[0]
        rho_in = float(_inlet_vapour(np.array([T_in]), np.array([omega_in]), fixed)[0])
        share = s["f_surf"]

        def grain_water(T: np.ndarray, w_eq: np.ndarray) -> tuple[np.ndarray, ...]:
            """Return w_surf, w_int, the evaporation rate and minus its slope in w_eq from the implicit grain-water equations at T."""
            surface_rate = domain.moisture.surface_rate(T, s["r_surf_0"], s["E_a"], fixed.T_kin_ref)
            inner_rate = s["r_int_surf"] * surface_rate
            # They give w_surf = offset + slope * w_eq and w_int = (w_int_0 + tau r_i w_surf) / (1 + tau r_i).
            exchange = (1.0 - share) * inner_rate / (1.0 + tau * inner_rate)
            denominator = share / tau + share * surface_rate + exchange
            slope = share * surface_rate / denominator
            surface = (share * base[2] / tau + exchange * base[3]) / denominator + slope * w_eq
            internal = (base[3] + tau * inner_rate * surface) / (1.0 + tau * inner_rate)
            return surface, internal, share * surface_rate * (surface - w_eq), share * surface_rate * (1.0 - slope)

        previous, bend = math.inf, fixed.phi_clip_max
        for _iteration in range(_MAX_ITERATIONS):
            rho_v, rho_g = _vapour(phi, T, fixed.M_v), _density(phi, T, self.pressure, fixed.M_v)
            gas = rho_g * _gas_heat_capacity(phi, T, self.pressure, fixed.M_v)
            w_eq = _equilibrium(phi, T, self.case, fixed)
            surface, internal, evaporation, sensitivity = grain_water(T, w_eq)
            water = share * surface + (1.0 - share) * internal
            capacity = _bed_heat_capacity(T, phi, self.pressure, water, self.eps, self.rho_bu, s["cp_gr_dry"], cp_w=fixed.cp_w, M_v=fixed.M_v)
            conduction = self._diffusion(self.transmissibility * (self.mean @ _conductivity(T, self.eps, s["k_gr"])))
            diffusion = self._diffusion(self.transmissibility * (self.mean @ (rho_g * self.diffusivity)))
            vapour = volume * self.eps * (rho_v - base[1]) / tau + self.advection @ rho_v - self.inflow * rho_in
            vapour += diffusion @ (rho_v / rho_g) - volume * evaporation
            heat = volume * capacity * (T - base[0]) / tau + gas * (self.advection @ T - self.inflow * T_in) + conduction @ T
            heat += self.wall * (T - self.problem.T_amb) + fixed.h_fg * volume * evaporation
            if self.factors is None or self.factors_tau != tau:
                water_T = (_equilibrium(phi, T + _SLOPE_STEP_K, self.case, fixed) - w_eq) / _SLOPE_STEP_K
                water_phi = (w_eq - _equilibrium(phi - _SLOPE_STEP_PHI, T, self.case, fixed)) / _SLOPE_STEP_PHI
                vapour_T = (_vapour(phi, T + _SLOPE_STEP_K, fixed.M_v) - rho_v) / _SLOPE_STEP_K
                sink = volume * sensitivity
                transport = sp.diags(volume * self.eps / tau) + self.advection + diffusion @ sp.diags(1.0 / rho_g)
                heat_T = sp.diags(volume * capacity / tau + self.wall - fixed.h_fg * sink * water_T) + sp.diags(gas) @ self.advection + conduction
                vapour_by_T = transport @ sp.diags(vapour_T) + sp.diags(sink * water_T)
                vapour_by_phi = transport @ sp.diags(_vapour(1.0, T, fixed.M_v)) + sp.diags(sink * water_phi)
                self.factors = _factorize(sp.bmat([[heat_T, sp.diags(-fixed.h_fg * sink * water_phi)], [vapour_by_T, vapour_by_phi]]))
                self.factors_tau, previous = tau, math.inf
            step_T, step_phi = np.split(self.factors.solve(-np.concatenate((heat, vapour))), 2)
            size = max(np.abs(step_T).max() / TOLERANCE_T, np.abs(step_phi).max() / TOLERANCE_PHI)
            before, T, phi = phi, T + step_T, np.maximum(phi + step_phi, 0.0)
            # The isotherm is constant above the bend: an update stops there, and the next one goes on with the slope of its side.
            phi[(before - bend) * (phi - bend) < 0.0] = bend
            passed = bool((np.sign(before - bend) != np.sign(phi - bend)).any())
            if size < 1.0 and not passed:
                break
            if passed or size > _SLOW_RATE * previous:
                self.factors = None
            previous = size
        else:
            message = f"The drying solve did not converge at {hours} h: the last update is {size:.3g} times the tolerance."
            raise RuntimeError(message)
        state = np.stack([T, _vapour(phi, T, fixed.M_v), *grain_water(T, _equilibrium(phi, T, self.case, fixed))[:2]])
        return state, np.array([self.inflow.sum() * rho_in, self.outflow @ state[1]])

    def run(self, state: np.ndarray, *, end_h: float, step_h: float, scheme: TimeScheme = "sdirk2") -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """
        Continue from ``state``, which belongs to hour zero of the inlet schedule.

        Yields the state after every step and the vapour that entered and left in it, in kg per metre depth.
        """
        seconds = _SECONDS_PER_HOUR * step_h
        for number in range(domain.time_axis.steps_in(end_h, step_h, label="end")):
            start = number * step_h
            if scheme == "backward_euler":
                state, flow = self.solve(state, seconds, start + step_h, state)
            else:
                stage, stage_flow = self.solve(state, SDIRK_GAMMA * seconds, start + SDIRK_GAMMA * step_h, state)
                base = state + (1.0 - SDIRK_GAMMA) / SDIRK_GAMMA * (stage - state)
                state, flow = self.solve(base, SDIRK_GAMMA * seconds, start + step_h, stage)
                flow = (1.0 - SDIRK_GAMMA) * stage_flow + SDIRK_GAMMA * flow
            yield state, seconds * flow


def solve_drying(
    problem: DryingProblem,
    *,
    end_h: float,
    step_h: float = 1.0,
    output_h: float = 1.0,
    stride: int = 1,
    scheme: TimeScheme = "sdirk2",
    convection: Convection = "central",
    source: SourceTerm | None = None,
) -> DryingSolution:
    """
    Advance one case from its initial state to ``end_h``.

    Parameters
    ----------
    problem : DryingProblem
        Case to solve.
    end_h, step_h, output_h : float
        End, time step and output interval in h; the end and the output interval are whole multiples of their step.
    stride : int, optional
        Solve on every ``stride``-th node; it has to tile both axes and leave three nodes on each.
    scheme : {"backward_euler", "sdirk2"}, optional
        Time scheme.
    convection : {"upwind", "central"}, optional
        Face value of the convected fields.
    source : SourceTerm, optional
        Added rates of the four equations, for the verification against a manufactured solution only; the balance gap does not count them.

    Returns
    -------
    DryingSolution
        States on the stored grid and the relative water-balance gap.

    Raises
    ------
    ValueError
        If an option is unknown, a duration is no whole multiple of its step, the stride does not fit the grid, or no air passes from
        the inlet to the outlet.
    RuntimeError
        If the nonlinear iteration of a step does not converge.

    """
    if scheme not in get_args(TimeScheme) or convection not in get_args(Convection):
        message = f"Unknown time scheme {scheme!r} or convection {convection!r}."
        raise ValueError(message)
    every = domain.time_axis.steps_in(output_h, step_h, label="output interval")
    outputs = domain.time_axis.steps_in(end_h, output_h, label="end")
    solver = VolumeSolver(problem, stride=stride, convection=convection, source=source)
    state = begin = solver.start()
    states, flows = [problem.initial.astype(np.float32)], np.zeros(2)
    for number, (state, flow) in enumerate(solver.run(begin, end_h=end_h, step_h=step_h, scheme=scheme), start=1):
        flows += flow
        if number % every == 0:
            states.append(solver.fine(state))
    lost = solver.water(begin) - solver.water(state)
    gap = abs(flows[1] - flows[0] - lost) / abs(lost) if lost else math.inf
    return DryingSolution(times_h=np.arange(outputs + 1) * float(output_h), states=np.stack(states), balance_gap=gap)
