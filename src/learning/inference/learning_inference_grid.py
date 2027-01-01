"""Select the points a network predicts on from full-grid fields and restore its fields bilinearly to the full grid.

Responsibilities:
  - Name the training grid of a run from the spatial view its Train scaling binds
  - Admit another stride of the full grid for the prediction of a finished run and name the resulting grid
  - Return the points of a grid from fields on the full canonical grid
  - Rebuild full-grid fields from the points of a grid, for predictions of both tasks and for the stride-floor check

Design principles:
  - The one restoration of both tasks: bilinear between the grid points with aligned corners, on physical values, grain water per dry mass
  - The grid points themselves keep their exact values, so a restored field gives them back unchanged
  - At stride 1 the full grid is the grid of the prediction and every field passes through unchanged
  - A stride is admitted by what the network can hold, never by the grids it was trained on
  - A field on any other grid than the named one is refused

This module does NOT:
  - Choose a stride, run a model or decode its output
  - Compare restored fields with a reference
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch.nn import functional

from src import datasets
from src.learning.models import learning_models_factory as model_factory

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from src.datasets.contracts.dataset_contracts_grid import SpatialRepresentation
    from src.datasets.preprocessing.dataset_preprocessing_normalization import TrainScaling


def _require_grid(field: torch.Tensor, shape: tuple[int, int], *, label: str) -> None:
    """Refuse a field whose last two axes are not the named grid."""
    if tuple(field.shape[-2:]) != shape:
        message = f"Expected a field on the {label} grid {shape}, got {tuple(field.shape[-2:])}."
        raise ValueError(message)


def training_grid(scaling: TrainScaling) -> SpatialRepresentation:
    """Return the training grid of the run that fitted ``scaling``, as a view of its full canonical grid."""
    view = scaling.preprocessing["spatial_view"]
    return datasets.contracts.grid.resolve_spatial_representation((view["canonical_ny"], view["canonical_nx"]), view["spatial_stride"])


def prediction_grid(scaling: TrainScaling, stride: int | None) -> SpatialRepresentation:
    """Return the grid of every ``stride``-th node of the full canonical grid, or for ``None`` the training grid."""
    own = training_grid(scaling)
    return own if stride is None else datasets.contracts.grid.resolve_spatial_representation(own.source_shape, stride)


def admit_stride(completed: Mapping[str, Any], stride: int | None) -> int | None:
    """
    Return the stride at which a completed run predicts, ``None`` for its own training grid, also where ``stride`` names that one.

    Raises
    ------
    ValueError
        If every ``stride``-th node does not tile the full grid, or the network does not fit that grid.

    """
    scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(completed["normalizer_state"])
    if stride is None or stride == training_grid(scaling).spatial_stride:
        return None
    try:
        model_factory.validate_model_spatial_shape(completed["config"], prediction_grid(scaling, stride).represented_shape)
    except ValueError as error:
        message = f"Run {completed['scientific_run_name']} cannot predict on every {stride}-th node of the full grid: {error}"
        raise ValueError(message) from error
    return stride


def at_grid_points(field: torch.Tensor, grid: SpatialRepresentation) -> torch.Tensor:
    """Return the points of ``grid`` of a full-grid field ``[..., Y, X]`` as a view, both boundaries included."""
    _require_grid(field, grid.source_shape, label="full canonical")
    return field[..., :: grid.spatial_stride, :: grid.spatial_stride]


def restore_full_grid(field: torch.Tensor, grid: SpatialRepresentation, *, density: torch.Tensor | None = None) -> torch.Tensor:
    """
    Return the full-grid field of physical values ``[..., Y, X]`` at the points of ``grid``; a non-finite value spreads to the cells around it.

    Grain water per bed volume takes the full-grid dry bulk ``density`` and is bilinear per dry mass, as the classical solver interpolates it.
    """
    _require_grid(field, grid.represented_shape, label="prediction")
    if grid.spatial_stride == 1:
        return field
    values = field if density is None else field / at_grid_points(density, grid)
    images = values.reshape(-1, 1, *grid.represented_shape)
    restored = functional.interpolate(images, size=grid.source_shape, mode="bilinear", align_corners=True)
    restored = restored.reshape(*field.shape[:-2], *grid.source_shape)
    if density is not None:
        restored = restored * density
    # The interpolation weights carry rounding at strides other than powers of two; the grid points must not.
    restored[..., :: grid.spatial_stride, :: grid.spatial_stride] = field
    return restored
