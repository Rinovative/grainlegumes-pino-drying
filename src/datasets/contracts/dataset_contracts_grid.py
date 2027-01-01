"""Resolve the endpoint-preserving strided view of the canonical grid that both tasks train on.

Responsibilities:
  - Validate an exact positive spatial stride without coercion
  - Refuse a stride that does not tile the canonical grid exactly, so both physical boundaries stay on it
  - Describe and digest the exact source-index map of one strided view
  - Name the coarser grids a transient Dataset stores beside the canonical one
  - Validate the shares of the Train units on coarser grids and resolve them to strides and shapes

Design principles:
  - One resolution mechanism serves the steady and the transient Dataset runtimes, their splits and their artifacts
  - A view selects source indices; it never interpolates or changes stored values

This module does NOT:
  - Read Dataset payloads or apply a view to tensors
  - Choose the stride or the shares; ``data.spatial_stride`` and ``data.coarse_shares`` of the run configuration do
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, cast

# The coarser grids a transient Dataset stores beside the canonical one, as strides of it.
STORED_STRIDES: Final = (2, 5, 10, 25)
_COARSE_GRID_NAME: Final = re.compile(r"stride_([1-9][0-9]*)")
_SPATIAL_AXIS_COUNT: Final = 2
_MINIMUM_SPATIAL_AXIS_LENGTH: Final = 2


def validate_spatial_stride(value: Any) -> int:
    """Return one exact positive spatial stride without coercion."""
    if isinstance(value, bool) or not isinstance(value, int):
        message = "spatial_stride must be an integer."
        raise TypeError(message)
    if value < 1:
        message = "spatial_stride must be >= 1."
        raise ValueError(message)
    return value


def _validate_spatial_shape(value: Any, *, label: str) -> tuple[int, int]:
    """Return one exact two-axis spatial shape."""
    if (
        not isinstance(value, tuple)
        or len(value) != _SPATIAL_AXIS_COUNT
        or any(isinstance(axis, bool) or not isinstance(axis, int) or axis < _MINIMUM_SPATIAL_AXIS_LENGTH for axis in value)
    ):
        message = f"{label} must contain two integer spatial axes >= 2."
        raise ValueError(message)
    return cast("tuple[int, int]", value)


@dataclass(frozen=True, slots=True)
class SpatialRepresentation:
    """Describe one exact endpoint-preserving view of a canonical grid."""

    source_shape: tuple[int, int]
    spatial_stride: int
    represented_shape: tuple[int, int]
    y_indices: tuple[int, ...]
    x_indices: tuple[int, ...]

    @property
    def index_identity_sha256(self) -> str:
        """Return the exact source-index-map identity."""
        encoded = json.dumps(
            {
                "source_shape": list(self.source_shape),
                "spatial_stride": self.spatial_stride,
                "represented_shape": list(self.represented_shape),
                "y_indices": list(self.y_indices),
                "x_indices": list(self.x_indices),
            },
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        """Serialize the exact index-based spatial representation."""
        return {
            "source_shape": list(self.source_shape),
            "spatial_stride": self.spatial_stride,
            "represented_shape": list(self.represented_shape),
            "axis_indices": {
                "y": list(self.y_indices),
                "x": list(self.x_indices),
            },
            "index_identity_sha256": self.index_identity_sha256,
            "representation_transformation": "endpoint_preserving_strided_source_index_selection",
        }

    def view_evidence(self) -> dict[str, int]:
        """Return the canonical and effective view evidence that splits and scaling identities bind."""
        return {
            "spatial_stride": self.spatial_stride,
            "canonical_ny": self.source_shape[0],
            "canonical_nx": self.source_shape[1],
            "effective_ny": self.represented_shape[0],
            "effective_nx": self.represented_shape[1],
        }


def resolve_spatial_representation(
    canonical_shape: tuple[int, int],
    spatial_stride: int,
) -> SpatialRepresentation:
    """
    Return one exact endpoint-preserving canonical-grid representation.

    Raises
    ------
    ValueError
        If the shape is malformed or the stride does not tile the grid exactly, for example 4 on 251 x 401
        (250 is not divisible by 4), which would drop a physical boundary.

    """
    stride = validate_spatial_stride(spatial_stride)
    source_shape = _validate_spatial_shape(
        canonical_shape,
        label="canonical_shape",
    )
    if any((axis - 1) % stride != 0 for axis in source_shape):
        message = (
            f"spatial_stride={stride} does not tile the canonical {source_shape[0]} x {source_shape[1]} grid exactly: "
            f"{source_shape[0] - 1} and {source_shape[1] - 1} must both be divisible by it, so both physical boundaries stay on the grid."
        )
        raise ValueError(message)
    y_indices = tuple(range(0, source_shape[0], stride))
    x_indices = tuple(range(0, source_shape[1], stride))
    return SpatialRepresentation(
        source_shape=source_shape,
        spatial_stride=stride,
        represented_shape=(len(y_indices), len(x_indices)),
        y_indices=y_indices,
        x_indices=x_indices,
    )


def resolve_spatial_view(
    canonical_shape: tuple[int, int],
    spatial_stride: int,
) -> tuple[int, int]:
    """Return the boundary-preserving effective ``(Y, X)`` shape."""
    return resolve_spatial_representation(
        canonical_shape,
        spatial_stride,
    ).represented_shape


def stored_view_shapes(canonical_shape: tuple[int, int]) -> dict[int, tuple[int, int]]:
    """Return the ``(Y, X)`` shape of every coarser grid stored beside the canonical one, by stride; a stride that does not tile it is left out."""
    rows, columns = canonical_shape
    return {
        stride: ((rows - 1) // stride + 1, (columns - 1) // stride + 1)
        for stride in STORED_STRIDES
        if (rows - 1) % stride == 0 and (columns - 1) % stride == 0
    }


def validate_coarse_shares(value: Any, *, spatial_stride: int) -> dict[str, float] | None:
    """
    Return ``data.coarse_shares`` with its grids in ascending order, or ``None`` for a run on its one grid.

    A name ``stride_<k>`` is every k-th node of the canonical grid, one of ``STORED_STRIDES`` above ``spatial_stride``.
    Whether k tiles the canonical grid is known only with the Dataset: :func:`training_shapes` checks it.

    Raises
    ------
    ValueError
        If a name, a share outside (0, 1] or a sum above 1 is refused, naming its path.

    """
    if value is None:
        return None
    if not isinstance(value, Mapping) or not value:
        message = f"data.coarse_shares must be null or a mapping such as {{stride_2: 0.5}}, got {value!r}."
        raise ValueError(message)
    shares: dict[int, float] = {}
    for name, share in value.items():
        named = _COARSE_GRID_NAME.fullmatch(str(name))
        stride = int(named[1]) if named else 0
        if stride <= spatial_stride or stride not in STORED_STRIDES:
            message = f"data.coarse_shares.{name} must be named stride_<k> with k one of {STORED_STRIDES} above data.spatial_stride {spatial_stride}."
            raise ValueError(message)
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share <= 1:
            message = f"data.coarse_shares.{name} must be a share in (0, 1], got {share!r}; leave a grid without units out."
            raise ValueError(message)
        shares[stride] = float(share)
    if math.fsum(shares.values()) > 1:
        message = f"data.coarse_shares must sum to at most 1, got {math.fsum(shares.values())}."
        raise ValueError(message)
    return {f"stride_{stride}": shares[stride] for stride in sorted(shares)}


def shares_by_stride(coarse_shares: Mapping[str, float] | None) -> dict[int, float]:
    """Return the validated shares by the stride of their grid."""
    return {int(name.removeprefix("stride_")): share for name, share in (coarse_shares or {}).items()}


def training_shapes(spatial_shape: tuple[int, int], *, spatial_stride: int, coarse_shares: Mapping[str, float] | None) -> list[tuple[int, int]]:
    """
    Return the ``(Y, X)`` shape of every grid the run trains on, its own ``spatial_shape`` first.

    Raises
    ------
    ValueError
        If a coarser grid would drop a physical boundary because its stride does not tile the canonical grid.

    """
    rows, columns = ((axis - 1) * spatial_stride + 1 for axis in spatial_shape)
    return [spatial_shape, *(resolve_spatial_view((rows, columns), stride) for stride in shares_by_stride(coarse_shares))]
