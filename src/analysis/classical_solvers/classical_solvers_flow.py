"""Solve the steady Darcy flow of one bed with bilinear finite elements.

Responsibilities:
  - Assemble and solve the pressure equation for a full symmetric permeability tensor
  - Recover the Darcy velocity and return every field on the stored grid

Design principles:
  - The viscous Brinkman term is left out: its layer is far thinner than one grid cell
  - The viscosity is the constant of the domain residuals

This module does NOT:
  - Read Datasets, compare with a reference or measure time

Notes:
  Pressure: div(K/mu grad p) = 0, p = p_in on the inlet row y = 0, p = 0 on the outlet row, no flux through the side walls.
  Element permeability is the mean of its four nodes; velocities are -K/mu grad p with second-order nodal differences, and the
  one normal to a side wall is zero at the wall. The recovered field is not discretely divergence-free: the air fluxes through
  its rows agree only approximately, better on a finer grid.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sparse_linalg

from src import domain

from . import classical_solvers_grid as grid

if TYPE_CHECKING:
    from collections.abc import Mapping

# Integrals of the bilinear shape-function gradients over one element, nodes counter-clockwise from the lower left.
_STIFFNESS_X: Final = np.array([[2, -2, -1, 1], [-2, 2, 1, -1], [-1, 1, 2, -2], [1, -1, -2, 2]]) / 6.0
_STIFFNESS_Y: Final = np.array([[2, 1, -1, -2], [1, 2, -2, -1], [-1, -2, 2, 1], [-2, -1, 1, 2]]) / 6.0
_STIFFNESS_XY: Final = np.array([[1, 0, -1, 0], [0, -1, 0, 1], [-1, 0, 1, 0], [0, 1, 0, -1]]) / 2.0


@dataclass(frozen=True, slots=True)
class FlowProblem:
    """
    Hold one steady flow case on a uniform grid.

    Attributes
    ----------
    x, y : numpy.ndarray
        Uniform node positions in m; the air enters at ``y[0]``.
    Kxx, Kxy, Kyy : numpy.ndarray
        Permeability components ``[y, x]`` in m^2.
    inlet_pressure : numpy.ndarray
        Gauge pressure ``[x]`` of the inlet row in Pa.

    """

    x: np.ndarray
    y: np.ndarray
    Kxx: np.ndarray
    Kxy: np.ndarray
    Kyy: np.ndarray
    inlet_pressure: np.ndarray

    @classmethod
    def from_inputs(cls, values: Mapping[str, np.ndarray]) -> FlowProblem:
        """Return the case of the steady task's input fields by name, decimal logarithms of Kxx and Kyy and ``Kxy / sqrt(Kxx Kyy)``."""
        fields = {name: np.asarray(field, dtype=np.float64) for name, field in values.items()}
        Kxx, Kyy = 10.0 ** fields["Kxx"], 10.0 ** fields["Kyy"]
        return cls(fields["x"][0], fields["y"][:, 0], Kxx, fields["Kxy"] * np.sqrt(Kxx * Kyy), Kyy, fields["p_in_bc"][0])

    def mirrored(self) -> FlowProblem:
        """Return the case reflected from left to right; the off-diagonal permeability changes its sign."""
        return FlowProblem(self.x, self.y, grid.mirror(self.Kxx), -grid.mirror(self.Kxy), grid.mirror(self.Kyy), grid.mirror(self.inlet_pressure))


def solve_flow(problem: FlowProblem, *, stride: int = 1) -> np.ndarray:
    """
    Return pressure and velocity ``[3, y, x]`` in the order ``p``, ``u``, ``v`` on the stored grid.

    No air passes the side walls, ``u`` is zero there; the air fluxes through the rows of the recovered velocity close approximately.

    Parameters
    ----------
    problem : FlowProblem
        Case to solve.
    stride : int, optional
        Solve on every ``stride``-th node and interpolate the result linearly.

    Raises
    ------
    ValueError
        If the stride does not tile both axes exactly or leaves fewer than three nodes on one.

    """
    x, y = grid.coarse_nodes(problem.x, stride), grid.coarse_nodes(problem.y, stride)
    Kxx, Kxy, Kyy = (field[::stride, ::stride] for field in (problem.Kxx, problem.Kxy, problem.Kyy))
    viscosity = domain.physics.contracts.AIR_DYNAMIC_VISCOSITY
    spacing_x, spacing_y = x[1] - x[0], y[1] - y[0]
    index = np.arange(x.size * y.size).reshape(y.size, x.size)
    lower, upper = slice(None, -1), slice(1, None)
    corners = [(lower, lower), (lower, upper), (upper, upper), (upper, lower)]
    nodes = np.stack([index[corner].ravel() for corner in corners], axis=1)

    def element(field: np.ndarray) -> np.ndarray:
        """Return the mobility of every element as ``[element, 1, 1]``."""
        return np.mean([field[corner] for corner in corners], axis=0).reshape(-1, 1, 1) / viscosity

    entries = element(Kxx) * _STIFFNESS_X * spacing_y / spacing_x + element(Kyy) * _STIFFNESS_Y * spacing_x / spacing_y + element(Kxy) * _STIFFNESS_XY
    rows, columns = np.repeat(nodes, 4, axis=1).ravel(), np.tile(nodes, (1, 4)).ravel()
    matrix = sp.csc_matrix((entries.ravel(), (rows, columns)), shape=(index.size, index.size))
    pressure = np.zeros(index.size)
    pressure[index[0]] = problem.inlet_pressure[::stride]
    free = index[1:-1].ravel()
    factor = sparse_linalg.splu(matrix[free][:, free], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    pressure[free] = factor.solve(-(matrix @ pressure)[free])
    pressure = pressure.reshape(index.shape)
    slope_y, slope_x = np.gradient(pressure, spacing_y, spacing_x, edge_order=2)
    velocity_x, velocity_y = -(Kxx * slope_x + Kxy * slope_y) / viscosity, -(Kxy * slope_x + Kyy * slope_y) / viscosity
    # The pressure equation closes the side walls only weakly, so the nodal gradient would let air through them.
    velocity_x[:, [0, -1]] = 0.0
    lift_y, lift_x = grid.interpolation_matrix(problem.y, y), grid.interpolation_matrix(problem.x, x)
    return np.stack([lift_y @ field @ lift_x.T for field in (pressure, velocity_x, velocity_y)])
