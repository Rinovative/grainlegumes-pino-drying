"""Reuse evaluation cases, exact grids and plot-independent numerical reductions of steady tables.

Responsibilities:
  - Keep cases, grids and summaries of each bound table until the session closes
  - Derive the rows and the record of a dataset cut, and build each cut of a bound table once
  - Compute all-field full-membership and bounded-prefix reductions once
  - Release every cached value at an explicit session boundary

Design principles:
  - Caches are keyed by the held table object, so a table with other rows or another record never inherits a result
  - Every payload read checks the recorded digest; a cached value belongs to the bytes the table was loaded with
  - Exact spatial quantiles use temporary file-backed scratch, not case retention
  - Local-error curves use one bounded empirical-quantile definition
  - A case whose reference RMS lies below the field's floor has no local relative error; it is counted, never stabilised
  - A case with a non-finite reference or error value is left out of local relative errors whole and counted apart, never below a floor
  - Plot entry points receive their session explicitly; direct calls without one use a scoped ephemeral session

This module does NOT:
  - Load run directories, generate artifacts, run inference, or repair payloads
  - Cache Matplotlib figures, widgets, display labels, or export state
  - Keep a process-global case or numerical cache

Notes:
  Session lifecycle:
    - Bind provenance-complete tables at construction; the cuts a session builds are bound with their source.
    - Use load_case for read-only selected cases, full_summary for full-membership or bounded all-field spatial reductions, and prefix_summary for
      deterministic saved-order prefix diagnostics.
    - Close explicitly or use context management to release the tables and caches.

"""

from __future__ import annotations

import tempfile
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import pairwise
from numbers import Integral
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np

from src.analysis.artifacts import contracts
from src.analysis.evaluation import evaluation_case as cases
from src.analysis.evaluation import evaluation_dataframe as dataframe
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract
from src.analysis.presentation import analysis_presentation_tables as tables

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence

    import pandas as pd

    from src.analysis.evaluation.evaluation_tables import SteadyEvaluationMetadata, SteadyTable

_CACHED_CASES = 8
_QUANTILE_BLOCK_BYTES = 96 * 1024**2  # memory target of the blockwise exact spatial reductions
LOCAL_EMPIRICAL_QUANTILE_DEFINITION = "local_relative_error_empirical_quantiles"
_MINIMUM_MAGNITUDE_COMPONENTS = 2
LOCAL_EMPIRICAL_QUANTILE_GRID_SIZE = 1025
LOCAL_EMPIRICAL_QUANTILE_PROBABILITIES = np.linspace(
    0.0,
    1.0,
    LOCAL_EMPIRICAL_QUANTILE_GRID_SIZE,
    dtype=np.float64,
)
LOCAL_EMPIRICAL_QUANTILE_PROBABILITIES.setflags(write=False)

__all__ = [
    "LOCAL_EMPIRICAL_QUANTILE_DEFINITION",
    "LOCAL_EMPIRICAL_QUANTILE_GRID_SIZE",
    "LOCAL_EMPIRICAL_QUANTILE_PROBABILITIES",
    "BinnedMeanSummary",
    "BinnedMedianSummary",
    "EmpiricalQuantileSummary",
    "EvaluationSession",
    "EvaluationSessionClosedError",
    "FullEvaluationSummary",
    "FullMagnitudeSummary",
    "GridDescriptor",
    "PrefixEvaluationSummary",
    "PrefixMagnitudeSummary",
    "SpectralFieldSummary",
    "cut_metadata",
    "cut_table",
    "radial_power_spectrum",
    "scoped_session",
]

_TARGET_BIN_COUNT = 12
_BOUNDARY_BIN_COUNT = 10
_BOUNDARY_REGION_EDGES = (0.0, 0.05, 0.10, 0.20, 0.40, 1.0)
_MIN_SPECTRAL_SIZE = 2


class EvaluationSessionClosedError(RuntimeError):
    """
    Signal use after an evaluation session has released its resources.

    Notes
    -----
    Closed sessions never reopen or reconstruct their caches. Callers must create
    a new load-only session for another explicit evaluation lifetime.

    """


@dataclass(frozen=True, slots=True)
class GridDescriptor:
    """
    Store immutable grid and learned-field semantics retained by summaries.

    Parameters
    ----------
    coordinates : numpy.ndarray
        Physical coordinate grids with shape ``(2, y, x)``.
    coordinate_units : tuple[str, str]
        Declared x and y coordinate units.
    fields, units : tuple[str, ...]
        Learned output fields and aligned physical units.

    """

    coordinates: np.ndarray
    coordinate_units: tuple[str, str]
    fields: tuple[str, ...]
    units: tuple[str, ...]

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """
        Return the rectangular physical extent of the retained grid.

        Returns
        -------
        tuple[float, float, float, float]
            Minimum and maximum x followed by minimum and maximum y.

        """
        x_values, y_values = self.coordinates
        return (
            float(np.min(x_values)),
            float(np.max(x_values)),
            float(np.min(y_values)),
            float(np.max(y_values)),
        )


@dataclass(frozen=True, slots=True)
class FullMagnitudeSummary:
    """
    Store complete spatial reductions for one TaskSpec vector-group magnitude.

    ``local_relative_error_mean`` averages only the finite cases whose magnitude reference RMS
    reaches the largest component floor (all NaN when none does);
    ``local_relative_unavailable_cases`` counts the finite cases below it. A case with a
    non-finite value is left out of both; the full summary's ``local_relative_nonfinite_cases``
    counts it.
    """

    component_fields: tuple[str, ...]
    unit: str
    reference_mean: np.ndarray
    prediction_mean: np.ndarray
    signed_error_mean: np.ndarray
    absolute_error_mean: np.ndarray
    local_relative_error_mean: np.ndarray
    local_relative_unavailable_cases: int
    signed_error_std: np.ndarray
    absolute_error_q90: np.ndarray
    case_reference_means: np.ndarray
    case_prediction_means: np.ndarray


@dataclass(frozen=True, slots=True)
class FullEvaluationSummary:
    """
    Store complete-membership reductions shared by evaluation plots.

    Parameters
    ----------
    sample_count : int
        Exact persisted membership count.
    grid : GridDescriptor
        Shared immutable grid and field semantics.
    reference_mean, prediction_mean : numpy.ndarray | None
        Pointwise complete-membership learned-field means.
    signed_error_mean, absolute_error_mean : numpy.ndarray | None
        Pointwise signed and absolute error means.
    local_relative_error_mean : numpy.ndarray | None
        Pointwise mean of ``|error|`` over the case's reference RMS of the field, over only
        the cases whose reference RMS reaches the field's floor; all NaN for a field without one.
        A case with any non-finite reference or error value is left out whole, never imputed.
    local_relative_unavailable_cases : numpy.ndarray | None
        Per-field number of finite cases below the field's reference floor.
    local_relative_nonfinite_cases : int | None
        Number of cases left out of every local relative map, field and magnitude, for a
        non-finite reference or error value.
    signed_error_std, absolute_error_q90 : numpy.ndarray | None
        Pointwise signed-error standard deviation and exact q90 absolute error.
    case_reference_means, case_prediction_means : numpy.ndarray
        Per-case spatial means with shape ``(case, field)``.
    momentum_mean : numpy.ndarray | None
        Full-grid mean dimensionless momentum-residual magnitude.
    flux_balance_mean : numpy.ndarray | None
        Per-row mean absolute dimensionless cross-section flux deviation.
    pressure_declared, pressure_predicted, pressure_absolute_error : numpy.ndarray | None
        Per-case pressure-drop evidence in pascals.
    spatial_error, residual_error, pressure_error : str | None, optional
        Deferred compatibility failures for question-specific admission.

    """

    sample_count: int
    grid: GridDescriptor
    reference_mean: np.ndarray | None
    prediction_mean: np.ndarray | None
    signed_error_mean: np.ndarray | None
    absolute_error_mean: np.ndarray | None
    local_relative_error_mean: np.ndarray | None
    local_relative_unavailable_cases: np.ndarray | None
    local_relative_nonfinite_cases: int | None
    signed_error_std: np.ndarray | None
    absolute_error_q90: np.ndarray | None
    case_reference_means: np.ndarray
    case_prediction_means: np.ndarray
    momentum_mean: np.ndarray | None
    flux_balance_mean: np.ndarray | None
    pressure_declared: np.ndarray | None
    pressure_predicted: np.ndarray | None
    pressure_absolute_error: np.ndarray | None
    magnitudes: Mapping[str, FullMagnitudeSummary]
    spatial_error: str | None = None
    residual_error: str | None = None
    pressure_error: str | None = None

    def require_spatial(self) -> FullEvaluationSummary:
        """
        Require and return the complete spatial reduction family.

        Returns
        -------
        FullEvaluationSummary
            This immutable summary when spatial reductions are available.

        Raises
        ------
        ComparisonCompatibilityError
            If case grids were incompatible during the shared scan.

        """
        if self.spatial_error is not None:
            raise dataframe.ComparisonCompatibilityError(self.spatial_error)
        return self

    def require_residuals(self) -> FullEvaluationSummary:
        """
        Require and return the complete residual reduction family.

        Returns
        -------
        FullEvaluationSummary
            This immutable summary when residual reductions are available.

        Raises
        ------
        ComparisonCompatibilityError
            If required residual arrays or shared-grid semantics were absent.

        """
        if self.residual_error is not None:
            raise dataframe.ComparisonCompatibilityError(self.residual_error)
        return self

    def require_pressure(self) -> FullEvaluationSummary:
        """
        Require and return the complete pressure-drop reduction family.

        Returns
        -------
        FullEvaluationSummary
            This immutable summary when pressure-drop evidence is available.

        Raises
        ------
        ComparisonCompatibilityError
            If pressure output or boundary-condition evidence was unavailable.

        """
        if self.pressure_error is not None:
            raise dataframe.ComparisonCompatibilityError(self.pressure_error)
        return self


@dataclass(frozen=True, slots=True)
class EmpiricalQuantileSummary:
    """
    Store bounded deterministic empirical quantiles and exact disclosure evidence.

    Parameters
    ----------
    definition : str
        Stable named numerical definition.
    probabilities, quantiles : numpy.ndarray
        Fixed probability grid and aligned linear empirical quantiles; NaN without a point.
    source_point_count : int
        Exact number of grid points represented.
    exact_minimum, exact_maximum : float
        Exact empirical endpoints retained independently for disclosure; NaN without a point.
    unavailable_case_count : int
        Cases left out because their reference RMS lies below the field's floor.

    """

    definition: str
    probabilities: np.ndarray
    quantiles: np.ndarray
    source_point_count: int
    exact_minimum: float
    exact_maximum: float
    unavailable_case_count: int


@dataclass(frozen=True, slots=True)
class BinnedMedianSummary:
    """
    Store exact non-empty bin centers, medians, and point counts.

    Parameters
    ----------
    centers, medians : numpy.ndarray
        Aligned explanatory-axis centers and response medians.
    counts : numpy.ndarray
        Exact selected grid-point count for every retained bin.

    """

    centers: np.ndarray
    medians: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True, slots=True)
class BinnedMeanSummary:
    """
    Store fixed bin centers, arithmetic means, and selected point counts.

    Parameters
    ----------
    centers, means : numpy.ndarray
        Aligned explanatory-axis centers and response arithmetic means.
    counts : numpy.ndarray
        Exact selected grid-point count for every fixed bin.

    """

    centers: np.ndarray
    means: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True, slots=True)
class SpectralFieldSummary:
    """
    Store per-case aligned spectra for plot-time uncertainty bands.

    Parameters
    ----------
    frequencies : numpy.ndarray
        Shared physical radial-frequency bin centers.
    reference, prediction, error : numpy.ndarray
        Per-case radial mean-power arrays with shape ``(case, frequency)``.

    """

    frequencies: np.ndarray
    reference: np.ndarray
    prediction: np.ndarray
    error: np.ndarray


@dataclass(frozen=True, slots=True)
class PrefixMagnitudeSummary:
    """Store bounded reductions for one TaskSpec vector-group magnitude."""

    component_fields: tuple[str, ...]
    unit: str
    local_relative_error: EmpiricalQuantileSummary
    target_magnitude_error: BinnedMedianSummary
    boundary_distance_error: BinnedMedianSummary
    boundary_region_error: BinnedMeanSummary
    spectrum: SpectralFieldSummary


@dataclass(frozen=True, slots=True)
class PrefixEvaluationSummary:
    """
    Store all bounded-prefix numerical evidence shared by prefix plots.

    Parameters
    ----------
    case_count : int
        Exact saved-prefix case count, including the left-out cases.
    left_out_count : int
        Prefix cases left out of every reduction because a reference or error value is non-finite. The whole
        case is dropped and nothing is imputed, as in the other per-case views; the reductions use the remaining
        ``used_count`` cases. When none remains, ``used_count`` is zero and every mapping below is empty.
    fields, units : tuple[str, ...]
        Learned output fields and aligned physical units.
    coordinate_unit : str
        Shared physical coordinate unit used by distance and frequency labels.
    local_relative_error : collections.abc.Mapping
        Field-keyed bounded empirical-quantile summaries.
    target_magnitude_error, boundary_distance_error : collections.abc.Mapping
        Field-keyed exact binned-median summaries.
    boundary_region_error : collections.abc.Mapping
        Field-keyed left/right normalized-distance band means and point counts.
    spectra : collections.abc.Mapping
        Field-keyed per-case radial spectra.

    """

    case_count: int
    left_out_count: int
    fields: tuple[str, ...]
    units: tuple[str, ...]
    coordinate_unit: str
    local_relative_error: Mapping[str, EmpiricalQuantileSummary]
    target_magnitude_error: Mapping[str, BinnedMedianSummary]
    boundary_distance_error: Mapping[str, BinnedMedianSummary]
    boundary_region_error: Mapping[str, BinnedMeanSummary]
    spectra: Mapping[str, SpectralFieldSummary]
    magnitudes: Mapping[str, PrefixMagnitudeSummary]

    @property
    def used_count(self) -> int:
        """Return how many prefix cases the reductions used."""
        return self.case_count - self.left_out_count


def _readonly(array: np.ndarray) -> np.ndarray:
    """
    Return an immutable NumPy view without changing numeric values.

    Parameters
    ----------
    array : numpy.ndarray
        Array to expose through cached immutable state.

    Returns
    -------
    numpy.ndarray
        NumPy representation with its write flag disabled.

    Notes
    -----
    The helper does not copy. Callers that need ownership must copy first.

    """
    result = np.asarray(array)
    result.setflags(write=False)
    return result


def _readonly_case(case: cases.EvaluationCase) -> cases.EvaluationCase:
    """Make every array of a cached case read-only, since every plot of the session shares it."""
    for array in (
        case.prediction,
        case.reference,
        case.error,
        case.coordinates,
        case.permeability,
        case.pressure_boundary,
        *case.residuals.values(),
    ):
        _readonly(array)
    return case


@contextmanager
def _scratch(shape: tuple[int, ...]) -> Iterator[np.ndarray]:
    """Yield a writable float64 array on an anonymous temporary file, whose blocks are freed once no view of it is left."""
    with tempfile.TemporaryFile(prefix="evaluation-session-") as handle:
        yield np.memmap(handle, dtype=np.float64, mode="w+", shape=shape)


def radial_power_spectrum(
    field: np.ndarray,
    *,
    dx: float,
    dy: float,
    n_bins: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the maintained Hann-windowed radial mean-power spectrum.

    Parameters
    ----------
    field : numpy.ndarray
        Finite two-dimensional physical output field.
    dx, dy : float
        Positive physical x and y grid spacing.
    n_bins : int | None, optional
        Equal-width radial-frequency bin count. The default uses half the shorter
        grid dimension with a minimum of two.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Bin-center spatial frequencies and aligned radial mean power.

    Raises
    ------
    ValueError
        If field rank, shape, finiteness, spacing, or bin count is invalid.

    Notes
    -----
    The transform removes the field mean, applies a separable Hann window, and
    preserves squared physical field units.

    """
    values = np.asarray(field, dtype=float)
    if values.ndim != _MIN_SPECTRAL_SIZE or min(values.shape) < _MIN_SPECTRAL_SIZE or not np.isfinite(values).all():
        msg = "radial_power_spectrum requires one finite 2D field with both dimensions >= 2."
        raise ValueError(msg)
    if not np.isfinite(dx) or not np.isfinite(dy) or dx <= 0.0 or dy <= 0.0:
        msg = "Spectral grid spacing must be finite and positive."
        raise ValueError(msg)
    bins = max(_MIN_SPECTRAL_SIZE, min(values.shape) // _MIN_SPECTRAL_SIZE) if n_bins is None else n_bins
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < _MIN_SPECTRAL_SIZE:
        msg = "n_bins must be an integer >= 2."
        raise ValueError(msg)
    window = np.outer(np.hanning(values.shape[0]), np.hanning(values.shape[1]))
    transformed = np.fft.fft2((values - np.mean(values)) * window)
    power = np.abs(transformed) ** 2 / values.size
    kx = np.fft.fftfreq(values.shape[1], d=dx)
    ky = np.fft.fftfreq(values.shape[0], d=dy)
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    radial = np.hypot(kx_grid, ky_grid).ravel()
    energy = power.ravel()
    edges = np.linspace(0.0, float(np.max(radial)), bins + 1)
    assignments = np.clip(np.digitize(radial, edges, right=False) - 1, 0, bins - 1)
    sums = np.bincount(assignments, weights=energy, minlength=bins)
    counts = np.bincount(assignments, minlength=bins)
    return 0.5 * (edges[:-1] + edges[1:]), sums / np.maximum(counts, 1)


def _boundary_distance(case: cases.EvaluationCase) -> np.ndarray:
    """
    Compute physical distance to the closest rectangular extent edge.

    Parameters
    ----------
    case : EvaluationCase
        Validated case carrying physical x and y coordinate grids.

    Returns
    -------
    numpy.ndarray
        Non-negative distance map aligned with the case grid.

    """
    x_values, y_values = case.coordinates
    return np.minimum.reduce(
        (
            x_values - np.min(x_values),
            np.max(x_values) - x_values,
            y_values - np.min(y_values),
            np.max(y_values) - y_values,
        )
    )


def _horizontal_boundary_fraction(case: cases.EvaluationCase) -> np.ndarray:
    """Return normalized distance from the closest left/right x-extent edge."""
    x_values = case.coordinates[0]
    x_min = float(np.min(x_values))
    x_max = float(np.max(x_values))
    half_width = 0.5 * (x_max - x_min)
    if not np.isfinite(half_width) or half_width <= 0.0:
        msg = "Horizontal boundary diagnostics require a positive physical x extent."
        raise ValueError(msg)
    return np.minimum(x_values - x_min, x_max - x_values) / half_width


def _boundary_region_mean(
    fractions: np.ndarray,
    absolute_error: np.ndarray,
) -> BinnedMeanSummary:
    """Reduce fixed left/right distance bands without another case scan."""
    fraction_values = np.asarray(fractions, dtype=float)
    error_values = np.asarray(absolute_error, dtype=float)
    if fraction_values.shape != error_values.shape or not np.isfinite(fraction_values).all() or not np.isfinite(error_values).all():
        msg = "Boundary-region fractions and errors must be aligned finite arrays."
        raise ValueError(msg)
    edges = np.asarray(_BOUNDARY_REGION_EDGES, dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    means = np.full(len(centers), np.nan)
    counts = np.zeros(len(centers), dtype=np.int64)
    for index, (lower, upper) in enumerate(pairwise(edges)):
        selected = (
            (fraction_values >= lower) & (fraction_values <= upper)
            if index == len(centers) - 1
            else (fraction_values >= lower) & (fraction_values < upper)
        )
        counts[index] = int(np.count_nonzero(selected))
        if counts[index]:
            means[index] = float(np.mean(error_values[selected]))
    return BinnedMeanSummary(
        centers=_readonly(centers),
        means=_readonly(means),
        counts=_readonly(counts),
    )


def _pressure_group_field(frame: SteadyTable) -> tuple[str | None, str | None]:
    """Resolve the task-owned scalar pressure group without field literals."""
    try:
        return dataframe.single_output_group_field(frame, group_id="pressure"), None
    except dataframe.ComparisonCompatibilityError as error:
        return None, str(error)


def _pressure_drop(
    case: cases.EvaluationCase,
    *,
    pressure_field: str,
) -> tuple[float, float, float]:
    """
    Compute declared and predicted pressure drop with absolute mismatch.

    Parameters
    ----------
    case : EvaluationCase
        Case holding the predicted pressure and the declared pressure boundary.
    pressure_field : str
        Sole field declared by the task-owned scalar pressure group.

    Returns
    -------
    tuple[float, float, float]
        Declared drop, predicted drop, and absolute mismatch in pascals.

    Raises
    ------
    ValueError
        If inlet and outlet masks cannot be resolved from physical coordinates.

    """
    pressure = case.prediction[case.fields.index(pressure_field)]
    boundary = case.pressure_boundary[0]
    y_values = case.coordinates[1]
    y_min, y_max = float(np.min(y_values)), float(np.max(y_values))
    spacing = cases.grid_spacing(case)[1]
    inlet = np.isclose(y_values, y_min, rtol=0.0, atol=0.51 * spacing)
    outlet = np.isclose(y_values, y_max, rtol=0.0, atol=0.51 * spacing)
    if not inlet.any() or not outlet.any():
        msg = "Pressure-drop analysis could not resolve inlet/outlet coordinate masks."
        raise ValueError(msg)
    declared = float(np.mean(boundary[inlet]) - np.mean(boundary[outlet]))
    predicted = float(np.mean(pressure[inlet]) - np.mean(pressure[outlet]))
    return declared, predicted, abs(predicted - declared)


def _binned_median(x_values: np.ndarray, y_values: np.ndarray, *, bins: int) -> BinnedMedianSummary:
    """
    Return exact non-empty equal-width median bins.

    Parameters
    ----------
    x_values, y_values : numpy.ndarray
        Aligned explanatory and response values of any shape.
    bins : int
        Requested number of equal-width bins.

    Returns
    -------
    BinnedMedianSummary
        Centers, exact medians, and counts for non-empty bins only.

    Raises
    ------
    ValueError
        If flattened inputs are empty or have different sizes.

    """
    x_array = np.asarray(x_values, dtype=float).ravel()
    y_array = np.asarray(y_values, dtype=float).ravel()
    if x_array.size != y_array.size or x_array.size == 0:
        msg = "Binned error trend requires matching non-empty values."
        raise ValueError(msg)
    low, high = float(np.min(x_array)), float(np.max(x_array))
    if np.isclose(low, high):
        return BinnedMedianSummary(
            centers=_readonly(np.asarray([low])),
            medians=_readonly(np.asarray([float(np.median(y_array))])),
            counts=_readonly(np.asarray([x_array.size], dtype=np.int64)),
        )
    edges = np.linspace(low, high, bins + 1)
    assignments = np.clip(np.digitize(x_array, edges) - 1, 0, bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    medians = np.full(bins, np.nan)
    counts = np.zeros(bins, dtype=np.int64)
    for index in range(bins):
        selected = y_array[assignments == index]
        counts[index] = selected.size
        if selected.size:
            medians[index] = float(np.median(selected))
    valid = counts > 0
    return BinnedMedianSummary(
        centers=_readonly(centers[valid]),
        medians=_readonly(medians[valid]),
        counts=_readonly(counts[valid]),
    )


def _empirical_quantiles(values: np.ndarray, *, unavailable_case_count: int) -> EmpiricalQuantileSummary:
    """
    Build the bounded local-error quantile representation.

    Parameters
    ----------
    values : numpy.ndarray
        Finite local relative-error population of the cases at or above the field's floor.
    unavailable_case_count : int
        Cases left out below the field's floor.

    Returns
    -------
    EmpiricalQuantileSummary
        Fixed-grid linear quantiles plus exact population size and endpoints; NaN
        quantiles and endpoints when no case reaches the floor.

    Raises
    ------
    ValueError
        If the supplied population contains non-finite values.

    """
    numeric = np.asarray(values, dtype=float).ravel()
    if not np.isfinite(numeric).all():
        msg = "Local relative-error values must be finite."
        raise ValueError(msg)
    if numeric.size:
        quantiles = np.quantile(numeric, LOCAL_EMPIRICAL_QUANTILE_PROBABILITIES, method="linear")
        quantiles[0] = float(np.min(numeric))
        quantiles[-1] = float(np.max(numeric))
    else:
        quantiles = np.full(LOCAL_EMPIRICAL_QUANTILE_PROBABILITIES.shape, np.nan, dtype=np.float64)
    return EmpiricalQuantileSummary(
        definition=LOCAL_EMPIRICAL_QUANTILE_DEFINITION,
        probabilities=LOCAL_EMPIRICAL_QUANTILE_PROBABILITIES,
        quantiles=_readonly(quantiles),
        source_point_count=int(numeric.size),
        exact_minimum=float(quantiles[0]),
        exact_maximum=float(quantiles[-1]),
        unavailable_case_count=unavailable_case_count,
    )


def _magnitude_group_specs(
    frame: SteadyTable,
    case: cases.EvaluationCase,
) -> tuple[tuple[str, tuple[str, ...], tuple[int, ...], str], ...]:
    """Return canonical same-unit multi-field TaskSpec groups and case indices."""
    units = dict(zip(case.fields, case.units, strict=True))
    result: list[tuple[str, tuple[str, ...], tuple[int, ...], str]] = []
    for group_id_value, fields_value in frame.metadata.output_groups or ():
        group_id = str(group_id_value)
        component_fields = tuple(str(field) for field in fields_value)
        if len(component_fields) < _MINIMUM_MAGNITUDE_COMPONENTS:
            continue
        if any(field not in case.fields for field in component_fields):
            msg = f"Output group {group_id!r} contains a field absent from the admitted case."
            raise dataframe.ComparisonCompatibilityError(msg)
        group_units = {units[field] for field in component_fields}
        if len(group_units) != 1:
            msg = f"Output group {group_id!r} cannot form a magnitude across unlike physical units."
            raise dataframe.ComparisonCompatibilityError(msg)
        indices = tuple(case.fields.index(field) for field in component_fields)
        result.append((group_id, component_fields, indices, next(iter(group_units))))
    return tuple(result)


class EvaluationSession:
    """
    Keep the cases, grids and summaries of its bound tables for one explicit evaluation lifetime.

    Parameters
    ----------
    datasets : Mapping[str, SteadyTable]
        Non-empty provenance-complete tables to bind. The labels are presentation only.

    Raises
    ------
    ValueError
        If no table is given.
    ComparisonCompatibilityError
        If a table lacks complete provenance.

    Notes
    -----
    The caches are keyed by the held table objects. An artifact rebuilt during the session is
    refused by the digest of the next payload that is opened; what is cached still matches the
    loaded rows.

    """

    def __init__(self, datasets: Mapping[str, SteadyTable]) -> None:
        """Bind the given tables with empty caches."""
        if not datasets:
            msg = "EvaluationSession requires at least one table."
            raise ValueError(msg)
        for frame in datasets.values():
            dataframe.require_complete_provenance(frame)
        self._closed = False
        self._tables: dict[int, SteadyTable] = {id(frame): frame for frame in datasets.values()}
        self._cuts: dict[tuple[int, tuple[bool, ...]], SteadyTable] = {}
        self._cases: OrderedDict[tuple[int, int], cases.EvaluationCase] = OrderedDict()
        self._results: dict[tuple[int, Hashable], Any] = {}

    def __enter__(self) -> Self:
        """Return this session for context-managed use."""
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        """Close the session when leaving a context."""
        self.close()

    def _require_bound(self, frame: SteadyTable) -> None:
        """Refuse a closed session and a table it does not hold."""
        if self._closed:
            msg = "EvaluationSession is closed."
            raise EvaluationSessionClosedError(msg)
        if id(frame) not in self._tables:
            msg = "Evaluation table is not bound to this session."
            raise ValueError(msg)

    def cut(self, source: SteadyTable, keep: Sequence[bool]) -> SteadyTable:
        """
        Return the dataset cut of a bound table holding its kept rows, built on the first request and bound like its source.

        Raises
        ------
        EvaluationSessionClosedError, ValueError
            If the session ended or does not bind ``source``.

        """
        self._require_bound(source)
        key = (id(source), tuple(keep))
        if key not in self._cuts:
            cut = self._cuts[key] = cut_table(source, keep)
            self._tables[id(cut)] = cut
        return self._cuts[key]

    def once[T](self, frame: SteadyTable, name: Hashable, build: Callable[[], T]) -> T:
        """
        Return the result ``name`` of a bound table, built on the first request and kept until the session closes.

        Raises
        ------
        EvaluationSessionClosedError, ValueError
            If the session ended or does not bind ``frame``.

        """
        self._require_bound(frame)
        key = (id(frame), name)
        if key not in self._results:
            self._results[key] = build()
        return self._results[key]

    def load_case(self, frame: SteadyTable, row_position: int) -> cases.EvaluationCase:
        """
        Return one selected case with read-only arrays; the session keeps the last few it returned.

        Parameters
        ----------
        frame : SteadyTable
            Table bound to this live session.
        row_position : int
            Zero-based position in exact saved membership order.

        Returns
        -------
        EvaluationCase
            Case whose arrays are read-only.

        Raises
        ------
        EvaluationSessionClosedError
            If the session lifetime ended.
        IndexError, ValueError
            If the session does not bind ``frame``, or as :func:`evaluation_case.read_case`.

        """
        self._require_bound(frame)
        key = (id(frame), row_position)
        if key not in self._cases:
            self._cases[key] = _readonly_case(cases.read_case(frame, row_position))
            if len(self._cases) > _CACHED_CASES:
                self._cases.popitem(last=False)
        self._cases.move_to_end(key)
        return self._cases[key]

    def full_summary(
        self,
        frame: SteadyTable,
        max_cases: int | None = None,
    ) -> FullEvaluationSummary:
        """Return complete or explicitly bounded all-field spatial reductions."""
        if max_cases is None:
            count = len(frame.rows)
        else:
            if isinstance(max_cases, bool) or not isinstance(max_cases, Integral) or int(max_cases) <= 0:
                msg = "max_cases must be a positive integer when supplied."
                raise ValueError(msg)
            count = min(int(max_cases), len(frame.rows))
        return self.once(frame, ("full", count), lambda: self._build_full(frame, count))

    def _build_full(self, frame: SteadyTable, count: int) -> FullEvaluationSummary:  # noqa: PLR0915
        """Build exact spatial, residual, pressure, and vector-magnitude reductions."""
        first = cases.read_case(frame, 0)
        field_count = len(first.fields)
        magnitude_specs = _magnitude_group_specs(frame, first)
        magnitude_count = len(magnitude_specs)
        summary_field_count = field_count + magnitude_count
        height, width = first.shape
        reference_sum = np.zeros_like(first.reference, dtype=np.float64)
        prediction_sum = np.zeros_like(first.prediction, dtype=np.float64)
        magnitude_reference_sum = np.zeros((magnitude_count, height, width), dtype=np.float64)
        magnitude_prediction_sum = np.zeros((magnitude_count, height, width), dtype=np.float64)
        local_relative_error_sum = np.zeros((summary_field_count, height, width), dtype=np.float64)
        local_relative_supported = np.zeros(summary_field_count, dtype=np.int64)
        local_relative_nonfinite_cases = 0
        # A case below a field's reference floor has no relative error for it: left out of the mean and counted.
        reference_floors = np.asarray(
            [dataframe.reference_floor(frame, (field,)) for field in first.fields]
            + [dataframe.reference_floor(frame, component_fields) for _group_id, component_fields, _indices, _unit in magnitude_specs],
            dtype=np.float64,
        )
        case_reference_means = np.empty((count, field_count), dtype=np.float64)
        case_prediction_means = np.empty((count, field_count), dtype=np.float64)
        case_magnitude_reference_means = np.empty((count, magnitude_count), dtype=np.float64)
        case_magnitude_prediction_means = np.empty((count, magnitude_count), dtype=np.float64)
        residual_error: str | None = None
        momentum_sum = np.zeros((height, width), dtype=np.float64)
        flux_balance_sum = np.zeros(height, dtype=np.float64)
        pressure_declared = np.empty(count, dtype=np.float64)
        pressure_predicted = np.empty(count, dtype=np.float64)
        pressure_error_values = np.empty(count, dtype=np.float64)
        pressure_field, pressure_error = _pressure_group_field(frame)
        spatial_error: str | None = None

        def consume(case: cases.EvaluationCase, position: int) -> None:
            """Accumulate one immutable admitted case into every shared reduction."""
            nonlocal residual_error, pressure_error, spatial_error, local_relative_nonfinite_cases
            case_reference_means[position] = np.mean(case.reference, axis=(1, 2))
            case_prediction_means[position] = np.mean(case.prediction, axis=(1, 2))
            magnitude_reference = np.empty((magnitude_count, height, width), dtype=np.float64)
            magnitude_prediction = np.empty((magnitude_count, height, width), dtype=np.float64)
            for magnitude_index, (_group_id, _fields, indices, _unit) in enumerate(magnitude_specs):
                magnitude_reference[magnitude_index] = np.sqrt(np.sum(case.reference[np.asarray(indices)] ** 2, axis=0))
                magnitude_prediction[magnitude_index] = np.sqrt(np.sum(case.prediction[np.asarray(indices)] ** 2, axis=0))
            if magnitude_count:
                case_magnitude_reference_means[position] = np.mean(magnitude_reference, axis=(1, 2))
                case_magnitude_prediction_means[position] = np.mean(magnitude_prediction, axis=(1, 2))
            compatible = (
                case.prediction.shape == first.prediction.shape
                and case.coordinate_units == first.coordinate_units
                and np.array_equal(case.coordinates, first.coordinates)
                and case.fields == first.fields
            )
            if not compatible:
                spatial_error = "Spatial evaluation summaries require identical grids within an artifact dataset."
            if spatial_error is None:
                reference_sum[:] += case.reference
                prediction_sum[:] += case.prediction
                magnitude_reference_sum[:] += magnitude_reference
                magnitude_prediction_sum[:] += magnitude_prediction
                case_error = np.concatenate((case.error, magnitude_prediction - magnitude_reference))
                error_store[position] = case_error
                # A case with a non-finite value is left out of the relative means whole, as in the prefix, and counted apart from the floor.
                if not validity_contract.finite_case_mask(np.concatenate((case.reference, case.error))[None])[0]:
                    local_relative_nonfinite_cases += 1
                else:
                    reference_rms = np.sqrt(np.mean(np.concatenate((case.reference, magnitude_reference)) ** 2, axis=(1, 2)))
                    supported = reference_rms >= reference_floors
                    local_relative_error_sum[supported] += np.abs(case_error[supported]) / reference_rms[supported, None, None]
                    local_relative_supported[:] += supported
            if residual_error is None:
                if not compatible:
                    residual_error = "Spatial residual aggregation requires identical full grids and array semantics."
                else:
                    momentum_sum[:] += np.sqrt(case.residuals["Rx"] ** 2 + case.residuals["Ry"] ** 2)
                    flux_balance_sum[:] += np.abs(case.residuals["flux_balance"])
            if pressure_error is None:
                try:
                    declared, predicted, absolute_error = _pressure_drop(case, pressure_field=cast("str", pressure_field))
                except ValueError as error:
                    pressure_error = str(error)
                else:
                    pressure_declared[position] = declared
                    pressure_predicted[position] = predicted
                    pressure_error_values[position] = absolute_error

        with _scratch((count, summary_field_count, height, width)) as error_store:
            consume(first, 0)
            for position in range(1, count):
                consume(cases.read_case(frame, position), position)
            if spatial_error is None:
                reference_mean: np.ndarray | None = reference_sum / count
                prediction_mean: np.ndarray | None = prediction_sum / count
                all_signed_mean = np.empty((summary_field_count, height, width), dtype=np.float64)
                all_absolute_mean = np.empty_like(all_signed_mean)
                all_signed_std = np.empty_like(all_signed_mean)
                all_absolute_q90 = np.empty_like(all_signed_mean)
                flattened = error_store.reshape(count, summary_field_count, height * width)
                bytes_per_point = max(1, count * summary_field_count * np.dtype(np.float64).itemsize * 4)
                block_points = max(1, _QUANTILE_BLOCK_BYTES // bytes_per_point)
                for block_start in range(0, height * width, block_points):
                    block_stop = min(height * width, block_start + block_points)
                    block = np.asarray(flattened[:, :, block_start:block_stop])
                    all_signed_mean.reshape(summary_field_count, -1)[:, block_start:block_stop] = np.mean(block, axis=0)
                    all_signed_std.reshape(summary_field_count, -1)[:, block_start:block_stop] = np.std(block, axis=0)
                    absolute = np.abs(block)
                    all_absolute_mean.reshape(summary_field_count, -1)[:, block_start:block_stop] = np.mean(absolute, axis=0)
                    all_absolute_q90.reshape(summary_field_count, -1)[:, block_start:block_stop] = np.quantile(absolute, 0.9, axis=0)
                signed_mean: np.ndarray | None = all_signed_mean[:field_count]
                absolute_mean: np.ndarray | None = all_absolute_mean[:field_count]
                all_local_relative_mean = np.full_like(local_relative_error_sum, np.nan)
                with_support = local_relative_supported > 0
                all_local_relative_mean[with_support] = local_relative_error_sum[with_support] / local_relative_supported[with_support, None, None]
                local_relative_unavailable = count - local_relative_nonfinite_cases - local_relative_supported
                local_relative_mean: np.ndarray | None = all_local_relative_mean[:field_count]
                local_relative_unavailable_fields: np.ndarray | None = local_relative_unavailable[:field_count]
                signed_std: np.ndarray | None = all_signed_std[:field_count]
                absolute_q90: np.ndarray | None = all_absolute_q90[:field_count]
                magnitude_reference_mean = magnitude_reference_sum / count
                magnitude_prediction_mean = magnitude_prediction_sum / count
                magnitude_summaries = {
                    group_id: FullMagnitudeSummary(
                        component_fields=component_fields,
                        unit=unit,
                        reference_mean=_readonly(magnitude_reference_mean[index]),
                        prediction_mean=_readonly(magnitude_prediction_mean[index]),
                        signed_error_mean=_readonly(all_signed_mean[field_count + index]),
                        absolute_error_mean=_readonly(all_absolute_mean[field_count + index]),
                        local_relative_error_mean=_readonly(all_local_relative_mean[field_count + index]),
                        local_relative_unavailable_cases=int(local_relative_unavailable[field_count + index]),
                        signed_error_std=_readonly(all_signed_std[field_count + index]),
                        absolute_error_q90=_readonly(all_absolute_q90[field_count + index]),
                        case_reference_means=_readonly(case_magnitude_reference_means[:, index]),
                        case_prediction_means=_readonly(case_magnitude_prediction_means[:, index]),
                    )
                    for index, (group_id, component_fields, _indices, unit) in enumerate(magnitude_specs)
                }
            else:
                reference_mean = prediction_mean = signed_mean = absolute_mean = local_relative_mean = signed_std = absolute_q90 = None
                local_relative_unavailable_fields = None
                magnitude_summaries = {}

        if residual_error is None:
            momentum_mean: np.ndarray | None = momentum_sum / count
            flux_balance_mean: np.ndarray | None = flux_balance_sum / count
        else:
            momentum_mean = flux_balance_mean = None
        if pressure_error is not None:
            declared_values = predicted_values = absolute_values = None
        else:
            declared_values = pressure_declared
            predicted_values = pressure_predicted
            absolute_values = pressure_error_values
        grid = GridDescriptor(
            coordinates=_readonly(np.array(first.coordinates, copy=True)),
            coordinate_units=first.coordinate_units,
            fields=first.fields,
            units=first.units,
        )
        return FullEvaluationSummary(
            sample_count=count,
            grid=grid,
            reference_mean=None if reference_mean is None else _readonly(reference_mean),
            prediction_mean=None if prediction_mean is None else _readonly(prediction_mean),
            signed_error_mean=None if signed_mean is None else _readonly(signed_mean),
            absolute_error_mean=None if absolute_mean is None else _readonly(absolute_mean),
            local_relative_error_mean=None if local_relative_mean is None else _readonly(local_relative_mean),
            local_relative_unavailable_cases=None if local_relative_unavailable_fields is None else _readonly(local_relative_unavailable_fields),
            local_relative_nonfinite_cases=None if local_relative_unavailable_fields is None else local_relative_nonfinite_cases,
            signed_error_std=None if signed_std is None else _readonly(signed_std),
            absolute_error_q90=None if absolute_q90 is None else _readonly(absolute_q90),
            case_reference_means=_readonly(case_reference_means),
            case_prediction_means=_readonly(case_prediction_means),
            momentum_mean=None if momentum_mean is None else _readonly(momentum_mean),
            flux_balance_mean=None if flux_balance_mean is None else _readonly(flux_balance_mean),
            pressure_declared=None if declared_values is None else _readonly(declared_values),
            pressure_predicted=None if predicted_values is None else _readonly(predicted_values),
            pressure_absolute_error=None if absolute_values is None else _readonly(absolute_values),
            magnitudes=MappingProxyType(magnitude_summaries),
            spatial_error=spatial_error,
            residual_error=residual_error,
            pressure_error=pressure_error,
        )

    def prefix_summary(self, frame: SteadyTable, max_cases: int) -> PrefixEvaluationSummary:
        """
        Return all all-field reductions for one deterministic saved prefix.

        Parameters
        ----------
        frame : SteadyTable
            Table bound to this live session.
        max_cases : int
            Positive saved-membership prefix bound.

        Returns
        -------
        PrefixEvaluationSummary
            Immutable local-error, binned-trend, and spectral evidence.

        Raises
        ------
        EvaluationSessionClosedError
            If the session lifetime ended.
        ValueError
            If ``max_cases`` is not positive, the session does not bind ``frame``, a payload's digest changed, or
            numerical evidence is invalid.

        """
        if isinstance(max_cases, bool) or not isinstance(max_cases, Integral) or int(max_cases) <= 0:
            msg = "max_cases must be a positive integer."
            raise ValueError(msg)
        count = min(int(max_cases), len(frame.rows))
        return self.once(frame, ("prefix", count), lambda: self._build_prefix(frame, count))

    def _build_prefix(self, frame: SteadyTable, count: int) -> PrefixEvaluationSummary:
        """
        Build all bounded-prefix reductions in one case pass across every field.

        Parameters
        ----------
        frame : SteadyTable
            Bound artifact table in exact saved membership order.
        count : int
            Effective positive prefix length, already capped by frame length.

        Returns
        -------
        PrefixEvaluationSummary
            Immutable local-error, trend, and spectral evidence for all fields.

        Notes
        -----
        The projection lives in a temporary file that goes after the reduction;
        only fixed-size summaries remain. A case with any non-finite reference
        or error value (a NONFINITE prediction) is left out whole before any
        reduction, as in the other per-case views; the summary counts the
        left-out cases.

        """
        first = cases.read_case(frame, 0)
        field_count = len(first.fields)
        magnitude_specs = _magnitude_group_specs(frame, first)
        height, width = first.shape
        spacings = np.zeros((count, 2), dtype=np.float64)
        used = 0

        def consume(case: cases.EvaluationCase) -> None:
            """
            Write one validated finite case into the next row of the bounded numerical projection.

            Parameters
            ----------
            case : EvaluationCase
                Immutable validated prefix case. A case with any non-finite reference or error value is left out
                whole and never imputed.

            Raises
            ------
            ComparisonCompatibilityError
                If prefix cases do not share one learned-field grid shape.

            """
            nonlocal used
            if (
                case.reference.shape != first.reference.shape
                or case.coordinate_units != first.coordinate_units
                or case.fields != first.fields
                or not np.array_equal(case.coordinates, first.coordinates)
            ):
                msg = "Bounded-prefix evaluation summaries require one exact shared grid within an artifact."
                raise dataframe.ComparisonCompatibilityError(msg)
            if not validity_contract.finite_case_mask(np.concatenate((case.reference, case.error))[None])[0]:
                return
            projection[used, :field_count] = case.reference
            projection[used, field_count : 2 * field_count] = case.error
            projection[used, -2] = _boundary_distance(case)
            projection[used, -1] = _horizontal_boundary_fraction(case)
            spacings[used] = cases.grid_spacing(case)
            used += 1

        with _scratch((count, 2 * field_count + 2, height, width)) as projection:
            consume(first)
            for position in range(1, count):
                consume(cases.read_case(frame, position))
            references = projection[:used, :field_count]
            errors = projection[:used, field_count : 2 * field_count]
            distances = projection[:used, -2]
            boundary_fractions = projection[:used, -1]
            local: dict[str, EmpiricalQuantileSummary] = {}
            target: dict[str, BinnedMedianSummary] = {}
            boundary: dict[str, BinnedMedianSummary] = {}
            boundary_regions: dict[str, BinnedMeanSummary] = {}
            spectra: dict[str, SpectralFieldSummary] = {}
            dx, dy = spacings[0]
            if not np.allclose(spacings[:used], spacings[0]):
                msg = "Spectral aggregation requires a shared grid and spacing within each artifact."
                raise dataframe.ComparisonCompatibilityError(msg)

            def reduce_field(
                reference: np.ndarray,
                error: np.ndarray,
                reference_floor: float,
            ) -> tuple[
                EmpiricalQuantileSummary,
                BinnedMedianSummary,
                BinnedMedianSummary,
                BinnedMeanSummary,
                SpectralFieldSummary,
            ]:
                """Reduce one learned field or canonical vector magnitude; local relative errors only at or above its floor."""
                reference_rms = np.sqrt(np.mean(reference**2, axis=(1, 2)))
                supported = reference_rms >= reference_floor
                local_values = np.abs(error[supported]) / reference_rms[supported, None, None]
                local_summary = _empirical_quantiles(local_values, unavailable_case_count=int(np.count_nonzero(~supported)))
                target_summary = _binned_median(np.abs(reference), np.abs(error), bins=_TARGET_BIN_COUNT)
                boundary_summary = _binned_median(distances, np.abs(error), bins=_BOUNDARY_BIN_COUNT)
                boundary_region_summary = _boundary_region_mean(boundary_fractions, np.abs(error))
                spectral_values: dict[str, list[np.ndarray]] = {"reference": [], "prediction": [], "error": []}
                frequency_reference: np.ndarray | None = None
                for position in range(used):
                    for name, values in (
                        ("reference", reference[position]),
                        ("prediction", reference[position] + error[position]),
                        ("error", error[position]),
                    ):
                        frequencies, energy = radial_power_spectrum(values, dx=float(dx), dy=float(dy))
                        if frequency_reference is None:
                            frequency_reference = frequencies
                        elif not np.allclose(frequencies, frequency_reference):
                            msg = "Spectral bins changed within one artifact."
                            raise dataframe.ComparisonCompatibilityError(msg)
                        spectral_values[name].append(energy)
                spectrum = SpectralFieldSummary(
                    frequencies=_readonly(cast("np.ndarray", frequency_reference)),
                    reference=_readonly(np.stack(spectral_values["reference"])),
                    prediction=_readonly(np.stack(spectral_values["prediction"])),
                    error=_readonly(np.stack(spectral_values["error"])),
                )
                return local_summary, target_summary, boundary_summary, boundary_region_summary, spectrum

            # Without a single finite case nothing is reduced: the empty mappings are the explicit unavailable state.
            for field_index, field in enumerate(first.fields if used else ()):
                reductions = reduce_field(
                    np.asarray(references[:, field_index]),
                    np.asarray(errors[:, field_index]),
                    dataframe.reference_floor(frame, (field,)),
                )
                local[field], target[field], boundary[field], boundary_regions[field], spectra[field] = reductions

            magnitude_summaries: dict[str, PrefixMagnitudeSummary] = {}
            for group_id, component_fields, indices, unit in magnitude_specs if used else ():
                component_indices = np.asarray(indices)
                magnitude_reference = np.sqrt(np.sum(np.asarray(references[:, component_indices]) ** 2, axis=1))
                component_prediction = np.asarray(references[:, component_indices]) + np.asarray(errors[:, component_indices])
                magnitude_prediction = np.sqrt(np.sum(component_prediction**2, axis=1))
                reductions = reduce_field(
                    magnitude_reference, magnitude_prediction - magnitude_reference, dataframe.reference_floor(frame, component_fields)
                )
                magnitude_summaries[group_id] = PrefixMagnitudeSummary(
                    component_fields=component_fields,
                    unit=unit,
                    local_relative_error=reductions[0],
                    target_magnitude_error=reductions[1],
                    boundary_distance_error=reductions[2],
                    boundary_region_error=reductions[3],
                    spectrum=reductions[4],
                )
            if first.coordinate_units[0] != first.coordinate_units[1]:
                msg = "Boundary distance requires x and y coordinates with the same physical unit."
                raise dataframe.ComparisonCompatibilityError(msg)
            return PrefixEvaluationSummary(
                case_count=count,
                left_out_count=count - used,
                fields=first.fields,
                units=first.units,
                coordinate_unit=first.coordinate_units[0],
                local_relative_error=MappingProxyType(local),
                target_magnitude_error=MappingProxyType(target),
                boundary_distance_error=MappingProxyType(boundary),
                boundary_region_error=MappingProxyType(boundary_regions),
                spectra=MappingProxyType(spectra),
                magnitudes=MappingProxyType(magnitude_summaries),
            )

    def close(self) -> None:
        """
        Release the bound tables and every cached value.

        Notes
        -----
        Closing is idempotent. A closed session rejects every later access and
        never reconstructs released state.

        """
        self._closed = True
        self._tables.clear()
        self._cuts.clear()
        self._cases.clear()
        self._results.clear()


def cut_table(source: SteadyTable, keep: Sequence[bool]) -> SteadyTable:
    """Return the dataset cut of ``source`` that holds a copy of its kept rows beside the record derived from them."""
    rows = source.rows[np.asarray(keep, dtype=bool)].copy()
    return tables.AnalysisTable(rows=rows, metadata=cut_metadata(source, rows))


def cut_metadata(source: SteadyTable, rows: pd.DataFrame) -> SteadyEvaluationMetadata:
    """
    Return the record of a dataset cut of ``source`` holding ``rows``.

    Parameters
    ----------
    source : SteadyTable
        Provenance-complete table the rows were taken from.
    rows : pandas.DataFrame
        Kept rows of ``source`` in source order.

    Returns
    -------
    SteadyEvaluationMetadata
        The source's record, sharing every unchanged field, with the source's provenance as
        ``source_artifact_provenance`` (also for a cut of a cut), a provenance whose selection, aggregate and prediction
        validity describe the rows alone, and that aggregate, recomputed material-balanced on the rows, as primary
        objective.

    Raises
    ------
    ComparisonCompatibilityError
        If ``source`` lacks complete provenance, its Train scales or its reference floors.

    """
    provenance = dataframe.require_complete_provenance(source)
    metadata = source.metadata
    if metadata.train_scales is None or metadata.reference_floors is None:
        msg = "A dataset cut needs the Train scales and reference floors of its source."
        raise dataframe.ComparisonCompatibilityError(msg)
    aggregate = tables.snapshot_document(
        contracts.aggregate_normalized_group_macro_rmse(
            rows,
            output_groups=provenance["evaluator"]["output_groups"],
            train_scales=metadata.train_scales,
            reference_floors=metadata.reference_floors,
        )
    )
    cut_provenance = {
        **provenance,
        "selection": {
            **provenance["selection"],
            "effective_ordered_source_indices_sha256": contracts.ordered_indices_sha256(int(index) for index in rows["source_index"]),
            "effective_case_count": len(rows),
            "material_families": sorted({material for _case_id, material in contracts.artifact_case_membership(rows)}),
        },
        "aggregate": aggregate,
        "evaluation": {"prediction_validity": validity_contract.table_role_prediction_validity(rows)},
    }
    return replace(
        metadata,
        artifact_provenance=cut_provenance,
        normalized_group_macro_rmse=aggregate,
        source_artifact_provenance=provenance,
    )


@contextmanager
def scoped_session(datasets: Mapping[str, SteadyTable], *, session: EvaluationSession | None = None) -> Iterator[EvaluationSession]:
    """
    Yield the supplied session or create an ephemeral direct-call session.

    Parameters
    ----------
    datasets : Mapping[str, SteadyTable]
        Tables consumed by one public plot call.
    session : EvaluationSession | None, optional
        Session that binds every table; its later accesses refuse a table it does not bind.

    Yields
    ------
    EvaluationSession
        The supplied session, or a scoped one released after the call.

    Raises
    ------
    ValueError, ComparisonCompatibilityError
        Without a supplied session, as :class:`EvaluationSession`.

    Notes
    -----
    The fallback preserves direct plot behavior without creating global state.

    """
    if session is not None:
        yield session
        return
    with EvaluationSession(datasets) as ephemeral:
        yield ephemeral
