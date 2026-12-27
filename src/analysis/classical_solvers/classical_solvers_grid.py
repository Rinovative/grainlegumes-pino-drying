"""Coarsen the stored structured grid for the classical solvers and interpolate back to it.

Responsibilities:
  - Take every n-th node of an axis and refuse a stride that does not fit it
  - Build linear interpolation matrices between one-dimensional node sets
  - Build the control-volume widths, faces and fine-to-volume averages of one coarsened axis
  - Mirror a field from left to right

Design principles:
  - Both domain ends stay nodes and the spacing stays uniform, so boundary conditions keep their place and a mirrored bed gets the same grid
  - Volume averages integrate the piecewise linear stored field exactly

This module does NOT:
  - Solve equations or read cases
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import scipy.sparse as sp

# The second-order edge gradients and the volumes between two half volumes need three nodes per axis.
_MIN_NODES: Final = 3


@dataclass(frozen=True, slots=True)
class CoarseAxis:
    """
    Hold one coarsened axis of node-centred control volumes.

    Attributes
    ----------
    nodes, widths, faces : numpy.ndarray
        Node positions ``[n]``, volume widths ``[n]`` (half volumes at both ends) and inner face positions ``[n - 1]`` in m.
    average : scipy.sparse.csr_matrix
        ``[n, fine]`` matrix that averages a stored nodal field over every volume.

    """

    nodes: np.ndarray
    widths: np.ndarray
    faces: np.ndarray
    average: Any


def interpolation_matrix(points: np.ndarray, nodes: np.ndarray) -> Any:
    """Return the sparse ``[points, nodes]`` matrix of linear interpolation between increasing ``nodes``."""
    lower = np.clip(np.searchsorted(nodes, points, side="right") - 1, 0, nodes.size - 2)
    weight = (points - nodes[lower]) / (nodes[lower + 1] - nodes[lower])
    rows = np.arange(points.size)
    entries = (np.concatenate((1.0 - weight, weight)), (np.concatenate((rows, rows)), np.concatenate((lower, lower + 1))))
    return sp.csr_matrix(entries, shape=(points.size, nodes.size))


def coarse_nodes(fine: np.ndarray, stride: int) -> np.ndarray:
    """Return every ``stride``-th node of one axis; a stride that misses its last node or leaves fewer than three nodes is refused."""
    if stride < 1 or (fine.size - 1) % stride or (fine.size - 1) // stride + 1 < _MIN_NODES:
        message = f"Solver stride {stride} must tile an axis of {fine.size} nodes exactly and leave at least {_MIN_NODES} of them."
        raise ValueError(message)
    return fine[::stride]


def coarse_axis(fine: np.ndarray, stride: int) -> CoarseAxis:
    """Return the :func:`coarse_nodes` of ``fine`` as node-centred volumes with faces midway between the nodes."""
    nodes = coarse_nodes(fine, stride)
    faces = 0.5 * (nodes[1:] + nodes[:-1])
    edges = np.concatenate((fine[:1], faces, fine[-1:]))
    # Between these points the piecewise linear stored field has no kink and lies in one volume, so its midpoint value is exact.
    points = np.unique(np.concatenate((fine, edges)))
    middle, width = 0.5 * (points[1:] + points[:-1]), np.diff(points)
    owner = np.searchsorted(edges, middle) - 1
    shares = sp.csr_matrix((width / np.diff(edges)[owner], (owner, np.arange(middle.size))), shape=(nodes.size, middle.size))
    return CoarseAxis(nodes=nodes, widths=np.diff(edges), faces=faces, average=shares @ interpolation_matrix(middle, fine))


def mirror(field: np.ndarray) -> np.ndarray:
    """Return a ``[..., x]`` field mirrored from left to right on a uniform grid."""
    return field[..., ::-1].copy()
