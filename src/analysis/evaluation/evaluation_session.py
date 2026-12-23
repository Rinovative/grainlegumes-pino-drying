"""Reuse validated evaluation cases and plot-independent numerical reductions.

Responsibilities:
  - Bind caches to canonical run, role, membership, and output-manifest identity
  - Derive the record of a dataset cut and admit a cut only as an exact ordered subset of its bound source
  - Hold each bound table's exact-grid proof in its binding, so repeated comparison checks reuse it
  - Keep one live owner per bound row table through a private weak claim table that only binding and closing consult
  - Reuse immutable selected cases under explicit entry and byte limits
  - Compute all-field full-membership and bounded-prefix reductions once
  - Expose operation and retained-byte counters for reproducible benchmarks
  - Release every cache and temporary projection at an explicit session boundary

Design principles:
  - Display labels and figure presentation never participate in numerical keys
  - ID, OOD, run, checkpoint, normalizer, and payload identities remain separate
  - Exact spatial quantiles use bounded session-owned scratch, not case retention
  - Local-error curves use one bounded empirical-quantile definition
  - A case whose reference RMS lies below the field's floor has no local relative error; it is counted, never stabilised
  - A case with a non-finite reference or error value is left out of local relative errors whole and counted apart, never below a floor
  - A binding holds the exact pair it bound; a replacement pair with other metadata is a different table and never
    inherits cached results
  - Plot entry points receive their session explicitly; direct calls without one bind a scoped ephemeral session

This module does NOT:
  - Load run directories, generate artifacts, run inference, or repair payloads
  - Cache Matplotlib figures, widgets, display labels, or export state
  - Keep an unbounded process-global case or numerical cache

Notes:
  Session lifecycle:
    - Bind provenance-complete tables directly or from strict loaded-run results; a dataset cut binds only beside its bound source.
    - Use load_case for immutable selected cases, full_summary for full-membership or bounded all-field spatial reductions, and prefix_summary for
      deterministic saved-order prefix diagnostics.
    - Close explicitly or use context management to release claims, bindings, grid proofs, caches, and session scratch; a failed or
      interrupted binding closes the session it was building.
  Identity and scratch:
    - Table and payload witnesses guard access; changed evidence invalidates associated case and summary caches.
    - Exact spatial reductions use session-owned temporary projections within explicit byte limits.

"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import tempfile
import threading
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, fields, is_dataclass, replace
from itertools import pairwise
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np

from src import common
from src.analysis.artifacts import contracts
from src.analysis.evaluation import evaluation_case as cases
from src.analysis.evaluation import evaluation_dataframe as dataframe
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract
from src.analysis.presentation import analysis_presentation_tables as tables

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import pandas as pd

    from src.analysis.evaluation.evaluation_artifact_loader import LoadedRunArtifacts
    from src.analysis.evaluation.evaluation_tables import SteadyEvaluationMetadata, SteadyTable

# Live owner of each bound row table: id(rows) -> (weak rows, weak session). Only binding and closing consult it; an entry
# whose referents died, or whose session closed, is free. Weak references keep a dropped table or session collectable.
_CLAIMS: dict[int, tuple[weakref.ref[pd.DataFrame], weakref.ref[EvaluationSession]]] = {}
_CLAIMS_LOCK = threading.Lock()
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
    "ArtifactKey",
    "BinnedMeanSummary",
    "BinnedMedianSummary",
    "EmpiricalQuantileSummary",
    "EvaluationArtifactChangedError",
    "EvaluationSession",
    "EvaluationSessionClosedError",
    "FullEvaluationSummary",
    "FullMagnitudeSummary",
    "GridDescriptor",
    "PrefixEvaluationSummary",
    "PrefixMagnitudeSummary",
    "SpectralFieldSummary",
    "cut_metadata",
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


class EvaluationArtifactChangedError(RuntimeError):
    """
    Signal that bound artifact identity or payload witnesses changed.

    Notes
    -----
    The affected artifact is invalidated before this error is raised. Cached data
    is never reused after a frame token or payload witness changes.

    """


@dataclass(frozen=True, slots=True)
class ArtifactKey:
    """
    Store the exact cache identity for one run-owned artifact role.

    Parameters
    ----------
    root : str
        Resolved artifact root used only for role-local payload access.
    run_name, task_id : str
        Canonical persisted run and task identifiers.
    config_digest, checkpoint_digest, normalizer_digest : str
        Exact completed-run scientific identity digests.
    split_role : str
        Explicit ``eval``, ``material_ood`` or ``parameter_ood`` persisted role.
    dataset_digest, membership_digest : str
        Digest of the role's source Dataset provenance and effective ordered-membership identity.
    manifest_digest : str
        Canonical digest of the persisted artifact output manifest.
    frame_digest : str
        Digest of the identity-bearing record fields and ordered row membership.

    """

    root: str
    run_name: str
    task_id: str
    config_digest: str
    checkpoint_digest: str
    normalizer_digest: str
    split_role: str
    dataset_digest: str
    membership_digest: str
    manifest_digest: str
    frame_digest: str

    @property
    def token(self) -> str:
        """
        Return a stable compact token for live frame identity checks.

        Returns
        -------
        str
            Canonical SHA-256 digest of every artifact-key field.

        """
        return _digest(self.__dict__ if hasattr(self, "__dict__") else {field.name: getattr(self, field.name) for field in fields(self)})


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


@dataclass(slots=True)
class _Binding:
    """
    Store one live table binding and its immutable identity witnesses.

    Parameters
    ----------
    frame : SteadyTable
        Exact live pair owned by the binding.
    key : ArtifactKey
        Canonical run-role and payload cache identity.
    frame_token : str
        Digest of the identity-bearing record fields and ordered row membership.
    witnesses : tuple[tuple[str, int, int], ...]
        Path, byte-size, and nanosecond-mtime payload witnesses.
    invalid : bool, optional
        Whether a detected change permanently rejected this binding.
    grid_proof : object | None, optional
        Exact-grid proof of the comparison admission, checked against its own payload witnesses before reuse.

    """

    frame: SteadyTable
    key: ArtifactKey
    frame_token: str
    witnesses: tuple[tuple[str, int, int], ...]
    invalid: bool = False
    grid_proof: object | None = None


@dataclass(slots=True)
class _CacheEntry:
    """
    Store one retained cache value and its accounted array bytes.

    Parameters
    ----------
    value : Any
        Immutable case or numerical summary.
    size : int
        Unique retained ndarray bytes charged to its cache.

    """

    value: Any
    size: int


def _jsonable(value: Any) -> Any:
    """
    Normalize nested scientific metadata for deterministic JSON hashing.

    Parameters
    ----------
    value : Any
        Nested metadata, path, NumPy value, or scalar to normalize.

    Returns
    -------
    Any
        JSON-compatible content with mapping keys in deterministic order.

    Notes
    -----
    Unsupported leaf objects are represented explicitly so hashing remains total
    without granting them control over JSON serialization.

    """
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _digest(value: Any) -> str:
    """
    Return a canonical SHA-256 digest for JSON-normalized input.

    Parameters
    ----------
    value : Any
        Scientific identity content accepted by :func:`_jsonable`.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.

    """
    payload = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _membership(frame: pd.DataFrame) -> list[tuple[int, int, int, str]]:
    """Return the exact ordered ``(case_index, source_index, split_local_index, npz_path)`` membership of a frame's rows."""
    return [
        (int(case_index), int(source_index), int(split_local_index), str(npz_path))
        for case_index, source_index, split_local_index, npz_path in zip(
            frame["case_index"].tolist(),
            frame["source_index"].tolist(),
            frame["split_local_index"].tolist(),
            frame["npz_path"].tolist(),
            strict=True,
        )
    ]


def _shaped(value: Any) -> Any:
    """Return a value with every nested tuple and list tagged as one, which the JSON-normalized digest would equate; a snapshot list is a list."""
    if isinstance(value, Mapping):
        return {key: _shaped(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return {"tuple" if isinstance(value, tuple) else "list": [_shaped(item) for item in value]}
    return value


def _frame_identity_payload(frame: SteadyTable) -> dict[str, Any]:
    """
    Return the identity-bearing record fields, including the output groups and reference floors the reductions read, and the ordered row membership.

    The output groups keep their container types: the strict group lookup refuses a list in place of the canonical tuple,
    which the JSON-normalized digest would not tell apart. A cut's recorded source provenance is identity too, so a cut
    of a cut and a cut of the canonical table holding the same rows are two cuts, neither taken for a changed other.
    """
    metadata = frame.metadata
    return {
        "task_id": metadata.task_id,
        "output_fields": metadata.output_fields,
        "output_units": metadata.output_units,
        "input_fields": metadata.input_fields,
        "input_units": metadata.input_units,
        "output_groups": _shaped(metadata.output_groups),
        "reference_floors": metadata.reference_floors,
        "artifact_root": metadata.artifact_root,
        "artifact_provenance": metadata.artifact_provenance,
        "source_artifact_provenance": metadata.source_artifact_provenance,
        "membership": _membership(frame.rows),
    }


def _record_projection(metadata: SteadyEvaluationMetadata) -> dict[str, Any]:
    """Return the record's fields as a mapping that shares every value, for a digest that tells containers apart."""
    return {field.name: getattr(metadata, field.name) for field in fields(metadata)}


def _artifact_key(frame: SteadyTable) -> ArtifactKey:
    """
    Build a run, role, membership, and output-manifest-bound key.

    Parameters
    ----------
    frame : SteadyTable
        Provenance-complete evaluation artifact table.

    Returns
    -------
    ArtifactKey
        Exact scientific and payload identity used by session caches.

    Raises
    ------
    TypeError, ComparisonCompatibilityError
        If required completed-run provenance mappings are absent or malformed.

    """
    provenance = dataframe.require_complete_provenance(frame)
    run = provenance.get("run")
    dataset = provenance.get("dataset")
    selection = provenance.get("selection")
    if not isinstance(run, Mapping) or not isinstance(dataset, Mapping) or not isinstance(selection, Mapping):
        msg = "Evaluation session requires run, dataset, and selection provenance mappings."
        raise TypeError(msg)
    root = str(Path(frame.metadata.artifact_root or "").resolve())
    frame_digest = _digest(_frame_identity_payload(frame))
    outputs = provenance.get("outputs", {})
    manifest_digest = _digest(outputs)
    return ArtifactKey(
        root=root,
        run_name=str(run.get("name", "")),
        task_id=str(run["task"]),
        config_digest=str(run.get("effective_config_digest", "")),
        checkpoint_digest=str(run.get("best_checkpoint_sha256", "")),
        normalizer_digest=str(run.get("normalizer_sha256", "")),
        split_role=str(provenance.get("split_role", "")),
        dataset_digest=_digest(dataset),
        membership_digest=str(selection["effective_ordered_source_indices_sha256"]),
        manifest_digest=manifest_digest,
        frame_digest=frame_digest,
    )


def _record_digest(metadata: SteadyEvaluationMetadata) -> str:
    """Return one canonical digest of every record field, container types included; it admits NaN, which a run summary may hold."""
    return common.serialization.canonical_json_sha256(_jsonable(_shaped(_record_projection(metadata))))


def _same_cut(registered: SteadyTable, fresh: SteadyTable) -> bool:
    """Return whether a registered dataset cut still has the rows and every record field of the freshly built cut."""
    return registered.rows.equals(fresh.rows) and _record_digest(registered.metadata) == _record_digest(fresh.metadata)


def _is_cut_of(cut: SteadyTable, source: SteadyTable) -> bool:
    """
    Return whether a table holds an exact ordered subset of the rows of ``source`` with the record a cut of them has.

    The rows must be source rows in source order, each at most once (``source_index`` is unique in an admitted table),
    and every field :func:`cut_metadata` derives for them must be equal, container types included.
    """
    positions = dict(zip(source.rows["source_index"].tolist(), range(len(source.rows)), strict=True))
    rows = [positions.get(int(index), -1) for index in cut.rows["source_index"].tolist()]
    if not all(earlier < later for earlier, later in pairwise([-1, *rows])) or not cut.rows.equals(source.rows.iloc[rows]):
        return False
    return _record_digest(cut.metadata) == _record_digest(cut_metadata(source, cut.rows))


def _payload_paths(frame: SteadyTable) -> tuple[Path, ...]:
    """
    Return every live file whose stat witness protects cached case data.

    Parameters
    ----------
    frame : SteadyTable
        Bound evaluation artifact table.

    Returns
    -------
    tuple[pathlib.Path, ...]
        Sorted resolved NPZ, provenance, parquet, and manifest-declared paths.

    """
    paths = {Path(str(value)).resolve() for value in frame.rows["npz_path"].tolist()}
    root_value = frame.metadata.artifact_root
    provenance = frame.metadata.artifact_provenance
    if root_value is not None:
        root = Path(str(root_value)).resolve()
        provenance_path = root / "artifact_provenance.json"
        if provenance_path.is_file():
            paths.add(provenance_path)
        if isinstance(provenance, Mapping):
            outputs = provenance.get("outputs")
            if isinstance(outputs, Mapping):
                parquet = outputs.get("parquet")
                npz_entries = outputs.get("npz")
                entries = []
                if isinstance(parquet, Mapping):
                    entries.append(parquet)
                if isinstance(npz_entries, list):
                    entries.extend(item for item in npz_entries if isinstance(item, Mapping))
                for entry in entries:
                    relative = entry.get("path")
                    if isinstance(relative, str) and relative:
                        paths.add((root / relative).resolve())
    return tuple(sorted(paths))


def _witnesses(frame: SteadyTable) -> tuple[tuple[str, int, int], ...]:
    """
    Snapshot stat witnesses for every identity-bearing payload file.

    Parameters
    ----------
    frame : SteadyTable
        Bound evaluation artifact table.

    Returns
    -------
    tuple[tuple[str, int, int], ...]
        Resolved path, byte size, and nanosecond modification time per file.

    Raises
    ------
    OSError
        If a declared payload cannot be inspected.

    """
    result = []
    for path in _payload_paths(frame):
        stat = path.stat()
        result.append((str(path), int(stat.st_size), int(stat.st_mtime_ns)))
    return tuple(result)


def _require_unclaimed(rows: pd.DataFrame, *, by: EvaluationSession) -> None:
    """Refuse rows another live session claims, dropping a stale claim; the caller holds ``_CLAIMS_LOCK``."""
    entry = _CLAIMS.get(id(rows))
    if entry is None:
        return
    claimed, owner_reference = entry
    owner = owner_reference()
    if claimed() is not rows or owner is None or owner.closed:
        del _CLAIMS[id(rows)]
    elif owner is not by:
        msg = "Evaluation table rows are already bound to another live session."
        raise ValueError(msg)


def _release_claims(session: EvaluationSession, rows: Iterable[pd.DataFrame]) -> None:
    """Drop the claims ``session`` holds on ``rows``."""
    with _CLAIMS_LOCK:
        for row_table in rows:
            entry = _CLAIMS.get(id(row_table))
            if entry is not None and entry[0]() is row_table and entry[1]() is session:
                del _CLAIMS[id(row_table)]


def _array_root(array: np.ndarray) -> np.ndarray:
    """
    Return the deepest NumPy array base retained by one view.

    Parameters
    ----------
    array : numpy.ndarray
        Array whose owned or shared storage must be identified.

    Returns
    -------
    numpy.ndarray
        Deepest ndarray in the base chain for unique byte accounting.

    """
    root = array
    while isinstance(root.base, np.ndarray):
        root = root.base
    return root


def _case_nbytes(case: cases.EvaluationCase) -> int:
    """
    Count unique NumPy array storage retained by one validated case.

    Parameters
    ----------
    case : EvaluationCase
        Fully validated case whose arrays may share backing storage.

    Returns
    -------
    int
        Sum of unique root-array bytes retained by the case.

    """
    arrays = [case.prediction, case.reference, case.error, case.coordinates, case.inputs]
    arrays.extend(case.residuals.values())
    if case.permeability is not None:
        arrays.append(case.permeability)
    if case.pressure_boundary is not None:
        arrays.append(case.pressure_boundary)
    roots = {_array_root(np.asarray(array)).__array_interface__["data"][0]: _array_root(np.asarray(array)) for array in arrays}
    return int(sum(array.nbytes for array in roots.values()))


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


def _freeze_metadata(value: Any) -> Any:
    """
    Recursively freeze JSON-like selected-case metadata.

    Parameters
    ----------
    value : Any
        Nested mapping, sequence, NumPy array, or scalar metadata value.

    Returns
    -------
    Any
        Mapping proxies, tuples, read-only arrays, or unchanged scalar leaves.

    """
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_metadata(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata(item) for item in value)
    if isinstance(value, np.ndarray):
        return _readonly(value)
    return value


def _freeze_case(case: cases.EvaluationCase) -> cases.EvaluationCase:
    """
    Make every caller-visible array and mapping in a cached case immutable.

    Parameters
    ----------
    case : EvaluationCase
        Fully validated case created by the uncached parser.

    Returns
    -------
    EvaluationCase
        Case with read-only arrays and mapping-proxy metadata containers.

    """
    arrays = (
        case.prediction,
        case.reference,
        case.error,
        case.coordinates,
        case.inputs,
    )
    for array in arrays:
        _readonly(array)
    for array in case.residuals.values():
        _readonly(array)
    if case.permeability is not None:
        _readonly(case.permeability)
    if case.pressure_boundary is not None:
        _readonly(case.pressure_boundary)
    return replace(
        case,
        metadata=_freeze_metadata(case.metadata),
        residuals=MappingProxyType(dict(case.residuals)),
    )


def _value_nbytes(value: Any, seen: set[int] | None = None) -> int:
    """
    Count unique retained NumPy bytes in a nested immutable summary.

    Parameters
    ----------
    value : Any
        Dataclass, mapping, sequence, array, or scalar summary value.
    seen : set[int] | None, optional
        Shared identity set used while recursively avoiding double counting.

    Returns
    -------
    int
        Unique root-array bytes reachable from ``value``.

    """
    visited = set() if seen is None else seen
    if isinstance(value, np.ndarray):
        root = _array_root(value)
        root_id = id(root)
        if root_id in visited:
            return 0
        visited.add(root_id)
        return int(root.nbytes)
    identity = id(value)
    if identity in visited:
        return 0
    visited.add(identity)
    if is_dataclass(value):
        return sum(_value_nbytes(getattr(value, field.name), visited) for field in fields(value))
    if isinstance(value, Mapping):
        return sum(_value_nbytes(item, visited) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_value_nbytes(item, visited) for item in value)
    return 0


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
        Validated case with pressure output and pressure-boundary evidence.
    pressure_field : str
        Sole field declared by the task-owned scalar pressure group.

    Returns
    -------
    tuple[float, float, float]
        Declared drop, predicted drop, and absolute mismatch in pascals.

    Raises
    ------
    ComparisonCompatibilityError
        If pressure output or boundary evidence is absent.
    ValueError
        If inlet and outlet masks cannot be resolved from physical coordinates.

    """
    if pressure_field not in case.fields or case.pressure_boundary is None:
        msg = "Pressure-drop analysis requires the task-owned scalar pressure group and boundary evidence."
        raise dataframe.ComparisonCompatibilityError(msg)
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
    Own bounded case and numerical caches for one explicit evaluation lifetime.

    Notes
    -----
    A session is intentionally stateful and must be closed. It never caches
    figures, presentation labels, or values from another run-role identity.

    """

    def __init__(
        self,
        datasets: Mapping[str, SteadyTable] | None = None,
        *,
        max_case_entries: int = 8,
        max_case_bytes: int = 256 * 1024**2,
        max_aggregate_bytes: int = 512 * 1024**2,
        max_spill_bytes: int = 4 * 1024**3,
        working_bytes: int = 96 * 1024**2,
    ) -> None:
        """
        Initialize one empty bounded cache lifetime and optionally bind tables.

        Parameters
        ----------
        datasets : Mapping[str, SteadyTable] | None, optional
            Provenance-complete tables to bind. Mapping labels are presentation
            only and do not enter artifact keys.
        max_case_entries : int, optional
            Maximum selected cases retained by the LRU.
        max_case_bytes : int, optional
            Maximum unique array bytes retained by selected cases.
        max_aggregate_bytes : int, optional
            Maximum immutable numerical-summary bytes retained in memory.
        max_spill_bytes : int, optional
            Maximum temporary projection bytes owned by this session.
        working_bytes : int, optional
            Target memory bound for blockwise exact spatial reductions.

        Raises
        ------
        ValueError
            If any resource limit is not a positive integer or a supplied frame fails :meth:`bind`, for example a
            dataset cut listed before the canonical frame it was cut from.
        TypeError, ComparisonCompatibilityError
            If an optionally supplied frame lacks complete artifact identity.

        """
        limits = (max_case_entries, max_case_bytes, max_aggregate_bytes, max_spill_bytes, working_bytes)
        if any(isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0 for value in limits):
            msg = "Evaluation session limits must be positive integers."
            raise ValueError(msg)
        self.max_case_entries = int(max_case_entries)
        self.max_case_bytes = int(max_case_bytes)
        self.max_aggregate_bytes = int(max_aggregate_bytes)
        self.max_spill_bytes = int(max_spill_bytes)
        self.working_bytes = int(working_bytes)
        self._lock = threading.RLock()
        self._closed = False
        self._bindings: dict[int, _Binding] = {}
        self._canonical_frames: dict[tuple[str, str], SteadyTable] = {}
        # Dataset cuts of bound tables, apart from the canonical tables: a cut holding every case of its source has the membership of its source.
        self._cuts: dict[ArtifactKey, SteadyTable] = {}
        self._case_cache: OrderedDict[tuple[ArtifactKey, int], _CacheEntry] = OrderedDict()
        self._aggregate_cache: OrderedDict[tuple[Any, ...], _CacheEntry] = OrderedDict()
        self._case_bytes = 0
        self._aggregate_bytes = 0
        self._spill_bytes = 0
        self._stranded_spill_bytes = 0  # the part of the charge whose blocks a hole punch could not free
        self._temporary = tempfile.TemporaryDirectory(prefix="evaluation-session-")
        self._statistics: dict[str, int] = {
            "npz_opens": 0,
            "case_validations": 0,
            "case_cache_hits": 0,
            "case_cache_misses": 0,
            "case_cache_evictions": 0,
            "case_cache_oversize": 0,
            "aggregate_hits": 0,
            "aggregate_misses": 0,
            "aggregate_evictions": 0,
            "full_scans": 0,
            "full_case_visits": 0,
            "prefix_scans": 0,
            "prefix_case_visits": 0,
            "artifact_guard_checks": 0,
            "artifact_invalidations": 0,
            "case_bytes_peak": 0,
            "aggregate_bytes_peak": 0,
            "spill_bytes_peak": 0,
        }
        if datasets is not None:
            try:
                self.bind(datasets)
            except BaseException:
                # Release the frames bound so far and the scratch directory, also on an interrupt; nobody else holds this session.
                self.close()
                raise

    @classmethod
    def from_loaded_runs(
        cls,
        loaded_runs: Iterable[LoadedRunArtifacts],
        **limits: Any,
    ) -> EvaluationSession:
        """
        Build one session from strict load-only completed-run results.

        Parameters
        ----------
        loaded_runs : Iterable[LoadedRunArtifacts]
            Non-empty strict-loader results. Each canonical run contributes its
            validated ``eval`` and any ``material_ood`` and ``parameter_ood`` frame exactly once.
        **limits : int
            Optional resource limits accepted by :class:`EvaluationSession`.

        Returns
        -------
        EvaluationSession
            Live session with frames bound under ``(run_name, split_role)`` keys.

        Raises
        ------
        TypeError
            If an item does not expose the strict loaded-run contract.
        ValueError
            If input is empty, run names repeat, or artifact roles contradict
            their ``eval``, ``material_ood`` and ``parameter_ood`` bindings.

        Notes
        -----
        The method uses structural access to the strict loader result. The loader
        module never imports this session module, so no runtime cycle is created.
        Presentation labels remain a separate notebook concern.

        """
        runs = tuple(loaded_runs)
        if not runs:
            msg = "from_loaded_runs requires at least one completed-run result."
            raise ValueError(msg)
        session = cls(**limits)
        try:
            cls._bind_loaded_runs(session, runs)
        except BaseException:
            session.close()
            raise
        else:
            return session

    @staticmethod
    def _bind_loaded_runs(
        session: EvaluationSession,
        runs: tuple[LoadedRunArtifacts, ...],
    ) -> None:
        """
        Validate and bind strict-loader results to one live session.

        Parameters
        ----------
        session : EvaluationSession
            Empty live destination session.
        runs : tuple[LoadedRunArtifacts, ...]
            Non-empty strict-loader results already normalized by the caller.

        Raises
        ------
        TypeError
            If an item does not expose the strict loaded-run contract.
        ValueError
            If run names repeat or role-local artifacts contradict canonical
            run and role identity.

        """
        seen_names: set[str] = set()
        for loaded in runs:
            run_name = getattr(loaded, "run_name", None)
            id_artifact = getattr(loaded, "id_artifact", None)
            if not isinstance(run_name, str) or not run_name or id_artifact is None:
                msg = "loaded_runs items must expose run_name and id_artifact."
                raise TypeError(msg)
            if run_name in seen_names:
                msg = f"Duplicate canonical loaded run name: {run_name!r}."
                raise ValueError(msg)
            seen_names.add(run_name)
            # Each loaded role binds under its artifact split: ``eval`` for ID, the OOD role name otherwise.
            role_artifacts = [("eval" if role == "id" else role, artifact) for role, artifact in loaded.role_artifacts().items()]
            for expected_role, artifact in role_artifacts:
                split_role = getattr(artifact, "split_role", None)
                frame = getattr(artifact, "data", None)
                # A steady role carries its table directly; a transient role carries a runtime envelope instead.
                if split_role != expected_role or not isinstance(frame, tables.AnalysisTable):
                    msg = f"Loaded run {run_name!r} must bind one steady {expected_role!r} artifact table."
                    raise ValueError(msg)
                key = session.bind_frame(frame)
                if key.run_name != run_name or key.split_role != expected_role:
                    canonical_key = (run_name, expected_role)
                    msg = f"Loaded artifact provenance contradicts canonical run-role key {canonical_key!r}."
                    raise ValueError(msg)

    @property
    def canonical_frames(self) -> Mapping[tuple[str, str], SteadyTable]:
        """
        Return a read-only map from canonical run-role keys to bound tables.

        Returns
        -------
        collections.abc.Mapping
            Exact ``(run_name, split_role)`` bindings. Display labels and dataset cuts are absent.

        Raises
        ------
        EvaluationSessionClosedError
            If the explicit session lifetime already ended.

        """
        self._require_open()
        return MappingProxyType(dict(self._canonical_frames))

    def __enter__(self) -> Self:
        """
        Return this live session for context-managed use.

        Returns
        -------
        EvaluationSession
            This session while its explicit lifetime remains open.

        Raises
        ------
        EvaluationSessionClosedError
            If the session was already released.

        """
        self._require_open()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        """
        Release all session-owned resources when leaving a context.

        Parameters
        ----------
        _exc_type, _exc, _traceback : object
            Context exception details, intentionally ignored during cleanup.

        """
        self.close()

    @property
    def closed(self) -> bool:
        """
        Return whether all session-owned resources were released.

        Returns
        -------
        bool
            ``True`` after the first explicit or context-managed close.

        """
        return self._closed

    @property
    def counters(self) -> Mapping[str, int]:
        """
        Return a read-only operation and retained-byte snapshot.

        Returns
        -------
        collections.abc.Mapping
            Counter names mapped to exact cumulative operations, current bytes,
            peak bytes, and bound-artifact count.

        Notes
        -----
        The returned mapping is detached from mutable session statistics.

        """
        snapshot = dict(self._statistics)
        snapshot.update(
            {
                "case_bytes_current": self._case_bytes,
                "aggregate_bytes_current": self._aggregate_bytes,
                "spill_bytes_current": self._spill_bytes,
                "bound_artifacts": len(self._bindings),
            }
        )
        return MappingProxyType(snapshot)

    def _require_open(self) -> None:
        """
        Reject an operation that targets a released session.

        Raises
        ------
        EvaluationSessionClosedError
            If the explicit cache lifetime has ended.

        """
        if self._closed:
            msg = "EvaluationSession is closed."
            raise EvaluationSessionClosedError(msg)

    def bind(self, datasets: Mapping[str, SteadyTable]) -> None:
        """
        Bind validated tables while excluding presentation labels from identity.

        Tables bind in mapping order, so a dataset cut binds only when the canonical table it was cut from is bound
        already or listed earlier.

        Parameters
        ----------
        datasets : Mapping[str, SteadyTable]
            Non-empty provenance-complete tables. Mapping keys are ignored for
            numerical identity and remain available to the caller for display.

        Raises
        ------
        EvaluationSessionClosedError
            If the session lifetime already ended.
        ValueError, TypeError, ComparisonCompatibilityError
            If input is empty, already belongs to another session, or lacks exact
            artifact identity, or (ValueError) a dataset cut's canonical source is neither bound nor listed earlier.

        """
        self._require_open()
        if not datasets:
            msg = "EvaluationSession.bind requires at least one frame."
            raise ValueError(msg)
        for frame in datasets.values():
            self.bind_frame(frame)

    def bind_frame(self, frame: SteadyTable) -> ArtifactKey:
        """
        Bind one provenance-complete table and return its exact artifact key.

        A dataset cut (a table recording its source provenance) binds only through :meth:`bind_cut`, against the
        canonical table of its run-role, which must already be bound here. A pair this session already holds is
        revalidated, never rebound, so fresh payload witnesses cannot cover values cached under the old ones; another
        pair over the same rows is a different table that must pass admission on its own.

        Parameters
        ----------
        frame : SteadyTable
            Strictly admitted evaluation artifact table or dataset cut of one.

        Returns
        -------
        ArtifactKey
            Canonical run-role and payload identity used by every cache.

        Raises
        ------
        EvaluationSessionClosedError
            If the session is closed.
        ValueError
            If another live session owns the rows, the canonical run-role key is already bound to a different
            table, or a cut lacks its bound source, is refused by :meth:`bind_cut`, or equals a cut already bound.
        EvaluationArtifactChangedError
            If the binding of the table, or for a cut that of its source or of the cut registered under its key, is
            invalid or its identity or a payload witness changed.
        TypeError, ComparisonCompatibilityError
            If the table lacks complete completed-run provenance.
        OSError
            If an identity-bearing payload file cannot be inspected.

        """
        with self._lock:
            if id(frame) in self._bindings:
                return self._binding(frame).key
            key = self._attach(frame)
            if frame.metadata.source_artifact_provenance is not None:
                source = self._canonical_frames.get((key.run_name, key.split_role))
                if source is None or self.bind_cut(source, frame) is not frame:
                    msg = "A dataset cut binds once, and only in a session that holds its source table."
                    raise ValueError(msg)
                return key
            canonical_key = (key.run_name, key.split_role)
            if canonical_key in self._canonical_frames:
                msg = f"Canonical evaluation run-role key is already bound: {canonical_key!r}."
                raise ValueError(msg)
            self._register(frame, key)
            self._canonical_frames[canonical_key] = frame
            return key

    def bind_cut(self, source: SteadyTable, cut: SteadyTable) -> SteadyTable:
        """
        Bind one dataset cut of a table this session owns, once per exact artifact key.

        Parameters
        ----------
        source : SteadyTable
            Table bound to this session that the cut was taken from.
        cut : SteadyTable
            Provenance-complete cut of ``source`` whose rows no other live session owns.

        Returns
        -------
        SteadyTable
            The cut already registered under an equal artifact key, else ``cut`` itself, now bound.

        Raises
        ------
        EvaluationSessionClosedError
            If the session is closed.
        ValueError
            If ``source`` is not bound to this session, another live session owns the rows of ``cut``, or ``cut`` is
            not an exact ordered subset of the rows of ``source`` with the record :func:`cut_metadata` derives for them.
        EvaluationArtifactChangedError
            If the binding of the source or of the registered cut is invalid or its identity or a payload witness changed,
            or the registered cut no longer equals ``cut``; a changed registered cut is invalidated before the error.
        TypeError, ComparisonCompatibilityError
            If the cut lacks complete completed-run provenance.

        """
        with self._lock:
            self._binding(source)
            key = self._attach(cut)
            if not _is_cut_of(cut, source):
                msg = "A dataset cut must hold an exact ordered subset of its source's rows with the record derived from them."
                raise ValueError(msg)
            registered = self._cuts.get(key)
            if registered is not None:
                binding = self._binding(registered)
                if not _same_cut(registered, cut):
                    self._invalidate(binding)
                    msg = "A bound dataset cut changed after binding. Reload the run into a new session."
                    raise EvaluationArtifactChangedError(msg)
                return registered
            self._register(cut, key)
            self._cuts[key] = cut
            return cut

    def _attach(self, frame: SteadyTable) -> ArtifactKey:
        """Return the artifact key of a table whose rows no other live session owns, while this session is open."""
        self._require_open()
        with _CLAIMS_LOCK:
            _require_unclaimed(frame.rows, by=self)
        return _artifact_key(frame)

    def _register(self, frame: SteadyTable, key: ArtifactKey) -> None:
        """Record the binding of one table under its key, whose frame digest is its identity token, and claim its rows."""
        witnesses = _witnesses(frame)
        with _CLAIMS_LOCK:
            _require_unclaimed(frame.rows, by=self)
            _CLAIMS[id(frame.rows)] = (weakref.ref(frame.rows), weakref.ref(self))
        self._bindings[id(frame)] = _Binding(frame=frame, key=key, frame_token=key.frame_digest, witnesses=witnesses)

    def grid_proof(self, frame: SteadyTable) -> object | None:
        """
        Return the exact-grid proof held for one bound table after its binding guards pass, or ``None``.

        Raises
        ------
        ValueError, EvaluationSessionClosedError, EvaluationArtifactChangedError
            As :meth:`load_case`, if the table is not bound here, the session ended or the table changed.

        """
        with self._lock:
            return self._binding(frame).grid_proof

    def remember_grid_proof(self, frame: SteadyTable, proof: object) -> None:
        """Hold one exact-grid proof in the binding of a bound table until the session closes or the table changes."""
        with self._lock:
            self._binding(frame).grid_proof = proof

    def _binding(self, frame: SteadyTable) -> _Binding:
        """
        Return one unchanged live binding after identity and payload guards.

        Parameters
        ----------
        frame : SteadyTable
            Candidate pair expected to belong to this session.

        Returns
        -------
        _Binding
            Original binding after the identity digest and file witnesses still match.

        Raises
        ------
        EvaluationSessionClosedError
            If the session lifetime ended.
        ValueError
            If this exact pair is not bound to this session.
        EvaluationArtifactChangedError
            If identity fields, row membership or any protected payload witness changed.

        """
        self._require_open()
        binding = self._bindings.get(id(frame))
        if binding is None or binding.frame is not frame:
            msg = "Evaluation table is not bound to this session."
            raise ValueError(msg)
        if binding.invalid:
            msg = "Bound evaluation artifact changed. Create a new load-only session."
            raise EvaluationArtifactChangedError(msg)
        current_token = _digest(_frame_identity_payload(frame))
        if current_token != binding.frame_token:
            self._invalidate(binding)
            msg = "Bound frame identity changed. Reload the artifact into a new session."
            raise EvaluationArtifactChangedError(msg)
        self._statistics["artifact_guard_checks"] += 1
        try:
            current_witnesses = _witnesses(frame)
        except OSError as error:
            self._invalidate(binding)
            msg = "A bound artifact payload is missing or unreadable."
            raise EvaluationArtifactChangedError(msg) from error
        if current_witnesses != binding.witnesses:
            self._invalidate(binding)
            msg = "A bound artifact payload changed. Reload and revalidate before reuse."
            raise EvaluationArtifactChangedError(msg)
        return binding

    def _invalidate(self, binding: _Binding) -> None:
        """
        Evict all values for one changed artifact and reject further reuse.

        Parameters
        ----------
        binding : _Binding
            Artifact binding whose identity guard failed.

        Notes
        -----
        Invalidation is idempotent and updates both cache byte accounts.

        """
        if binding.invalid:
            return
        binding.invalid = True
        self._statistics["artifact_invalidations"] += 1
        for cache_key in [key for key in self._case_cache if key[0] == binding.key]:
            entry = self._case_cache.pop(cache_key)
            self._case_bytes -= entry.size
        for cache_key in [key for key in self._aggregate_cache if binding.key in key]:
            entry = self._aggregate_cache.pop(cache_key)
            self._aggregate_bytes -= entry.size

    def _read_case(self, frame: SteadyTable, position: int) -> cases.EvaluationCase:
        """
        Open, fully validate, and freeze one uncached NPZ case.

        Parameters
        ----------
        frame : SteadyTable
            Bound artifact table defining exact saved membership.
        position : int
            Zero-based row position in that membership.

        Returns
        -------
        EvaluationCase
            Fully validated case with immutable caller-visible state.

        Notes
        -----
        The operation counters distinguish the physical NPZ open and validation.

        """
        self._statistics["npz_opens"] += 1
        loaded = cases._load_case_uncached(frame, position)  # noqa: SLF001
        self._statistics["case_validations"] += 1
        return _freeze_case(loaded)

    def load_case(self, frame: SteadyTable, row_position: int) -> cases.EvaluationCase:
        """
        Return one immutable selected case through the byte-budget LRU.

        Parameters
        ----------
        frame : SteadyTable
            Table bound to this live session.
        row_position : int
            Zero-based position in exact saved membership order.

        Returns
        -------
        EvaluationCase
            Fully validated case whose caller-visible arrays are read-only.

        Raises
        ------
        EvaluationSessionClosedError
            If the session lifetime ended.
        EvaluationArtifactChangedError
            If bound frame identity or a protected payload witness changed.
        IndexError, FileNotFoundError, KeyError, TypeError, ValueError
            If row selection or persisted NPZ case validation fails.

        Notes
        -----
        A case larger than the configured byte budget is returned uncached and
        disclosed through ``case_cache_oversize``.

        """
        with self._lock:
            binding = self._binding(frame)
            if isinstance(row_position, bool) or not isinstance(row_position, Integral):
                msg = "row_position must be an integer."
                raise TypeError(msg)
            position = int(row_position)
            cache_key = (binding.key, position)
            entry = self._case_cache.get(cache_key)
            if entry is not None:
                self._case_cache.move_to_end(cache_key)
                self._statistics["case_cache_hits"] += 1
                return entry.value
            self._statistics["case_cache_misses"] += 1
            loaded = self._read_case(frame, position)
            size = _case_nbytes(loaded)
            if size > self.max_case_bytes:
                self._statistics["case_cache_oversize"] += 1
                return loaded
            while self._case_cache and (len(self._case_cache) >= self.max_case_entries or self._case_bytes + size > self.max_case_bytes):
                _old_key, old_entry = self._case_cache.popitem(last=False)
                self._case_bytes -= old_entry.size
                self._statistics["case_cache_evictions"] += 1
            self._case_cache[cache_key] = _CacheEntry(loaded, size)
            self._case_bytes += size
            self._statistics["case_bytes_peak"] = max(self._statistics["case_bytes_peak"], self._case_bytes)
            return loaded

    def _aggregate(self, cache_key: tuple[Any, ...], builder: Any) -> Any:
        """
        Return or build one immutable byte-accounted numerical summary.

        Parameters
        ----------
        cache_key : tuple[Any, ...]
            Artifact-bound numerical identity independent of presentation labels.
        builder : callable
            Zero-argument constructor invoked only on a cache miss.

        Returns
        -------
        Any
            Cached or newly built immutable numerical summary.

        Raises
        ------
        MemoryError
            If one summary alone exceeds the aggregate byte budget.

        """
        entry = self._aggregate_cache.get(cache_key)
        if entry is not None:
            self._aggregate_cache.move_to_end(cache_key)
            self._statistics["aggregate_hits"] += 1
            return entry.value
        self._statistics["aggregate_misses"] += 1
        value = builder()
        size = _value_nbytes(value)
        if size > self.max_aggregate_bytes:
            msg = f"Evaluation numerical summary requires {size} bytes, above max_aggregate_bytes={self.max_aggregate_bytes}."
            raise MemoryError(msg)
        while self._aggregate_cache and self._aggregate_bytes + size > self.max_aggregate_bytes:
            _old_key, old_entry = self._aggregate_cache.popitem(last=False)
            self._aggregate_bytes -= old_entry.size
            self._statistics["aggregate_evictions"] += 1
        self._aggregate_cache[cache_key] = _CacheEntry(value, size)
        self._aggregate_bytes += size
        self._statistics["aggregate_bytes_peak"] = max(self._statistics["aggregate_bytes_peak"], self._aggregate_bytes)
        return value

    @contextmanager
    def _spill(self, shape: tuple[int, ...], *, name: str) -> Iterator[np.ndarray]:
        """
        Reserve bounded session scratch for one float64 projection on a private mapped file and free it on every exit.

        Parameters
        ----------
        shape : tuple[int, ...]
            Projection shape; its float64 bytes are charged before the file is created.
        name : str
            Private filename within the session temporary directory.

        Yields
        ------
        numpy.ndarray
            Writable projection on a shared mapping of the file. On exit a hole punch frees its blocks, the charge
            returns only if that succeeded (a refused, unavailable or interrupted punch keeps it), and the file is
            removed either way.

        Raises
        ------
        MemoryError
            If the reservation exceeds the remaining scratch budget; the message names any charge still held by
            earlier projections whose blocks the hole punch could not free.

        """
        size = math.prod(shape) * np.dtype(np.float64).itemsize
        if self._spill_bytes + size > self.max_spill_bytes:
            msg = f"Evaluation scratch projection requires {size} bytes, above remaining max_spill_bytes budget."
            if self._stranded_spill_bytes:
                msg += f" Earlier projections still hold {self._stranded_spill_bytes} bytes of it: the hole punch could not free their blocks."
            raise MemoryError(msg)
        self._spill_bytes += size
        self._statistics["spill_bytes_peak"] = max(self._statistics["spill_bytes_peak"], self._spill_bytes)
        path = Path(self._temporary.name) / name
        freed = True  # until the file is mapped, removing it frees its blocks
        try:
            with path.open("w+b") as handle:
                handle.truncate(size)
                mapping = mmap.mmap(handle.fileno(), size)
            freed = False
            try:
                yield np.ndarray(shape, dtype=np.float64, buffer=mapping)
            finally:
                # A kept traceback can hold a view past the unlink, so the length never changes under the mapping: the hole
                # punch frees the blocks and leaves such a view reading zeros. Closing is no option, since NumPy holds no
                # buffer export on the mapping: close() succeeds under a live view (probed with NumPy 2.4.6). A platform
                # without the punch API (AttributeError) keeps the charge like a file system that refuses the punch.
                with suppress(OSError, AttributeError):
                    mapping.madvise(mmap.MADV_REMOVE)
                    freed = True
        finally:
            if freed:
                self._spill_bytes -= size
            else:
                self._stranded_spill_bytes += size
            with suppress(OSError):
                path.unlink(missing_ok=True)

    def full_summary(
        self,
        frame: SteadyTable,
        max_cases: int | None = None,
    ) -> FullEvaluationSummary:
        """Return complete or explicitly bounded all-field spatial reductions."""
        with self._lock:
            binding = self._binding(frame)
            if max_cases is None:
                count = len(frame.rows)
            else:
                if isinstance(max_cases, bool) or not isinstance(max_cases, Integral) or int(max_cases) <= 0:
                    msg = "max_cases must be a positive integer when supplied."
                    raise ValueError(msg)
                count = min(int(max_cases), len(frame.rows))
            return self._aggregate(("full", binding.key, count), lambda: self._build_full(frame, count))

    def _build_full(self, frame: SteadyTable, count: int) -> FullEvaluationSummary:  # noqa: PLR0915
        """Build exact spatial, residual, pressure, and vector-magnitude reductions."""
        self._statistics["full_scans"] += 1
        first = self._read_case(frame, 0)
        self._statistics["full_case_visits"] += 1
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
        required_residuals = {"Rx", "Ry", "flux_balance"}
        residual_available = set(first.residuals) == required_residuals
        residual_error = None if residual_available else "Steady-flow residual summaries require Rx, Ry, and flux_balance."
        momentum_sum = np.zeros((height, width), dtype=np.float64) if residual_available else None
        flux_balance_sum = np.zeros(height, dtype=np.float64) if residual_available else None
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
                if set(case.residuals) != required_residuals or not compatible:
                    residual_error = "Spatial residual aggregation requires identical full grids and array semantics."
                else:
                    cast("np.ndarray", momentum_sum)[:] += np.sqrt(case.residuals["Rx"] ** 2 + case.residuals["Ry"] ** 2)
                    cast("np.ndarray", flux_balance_sum)[:] += np.abs(case.residuals["flux_balance"])
            if pressure_error is None:
                try:
                    declared, predicted, absolute_error = _pressure_drop(case, pressure_field=cast("str", pressure_field))
                except (ValueError, dataframe.ComparisonCompatibilityError) as error:
                    pressure_error = str(error)
                else:
                    pressure_declared[position] = declared
                    pressure_predicted[position] = predicted
                    pressure_error_values[position] = absolute_error

        # Reserved only now, so a failure of the lookups above cannot hold a charge.
        with self._spill((count, summary_field_count, height, width), name=f"full-error-{self._statistics['full_scans']}.bin") as error_store:
            consume(first, 0)
            for position in range(1, count):
                case = self._read_case(frame, position)
                self._statistics["full_case_visits"] += 1
                consume(case, position)
            if spatial_error is None:
                reference_mean: np.ndarray | None = reference_sum / count
                prediction_mean: np.ndarray | None = prediction_sum / count
                all_signed_mean = np.empty((summary_field_count, height, width), dtype=np.float64)
                all_absolute_mean = np.empty_like(all_signed_mean)
                all_signed_std = np.empty_like(all_signed_mean)
                all_absolute_q90 = np.empty_like(all_signed_mean)
                flattened = error_store.reshape(count, summary_field_count, height * width)
                bytes_per_point = max(1, count * summary_field_count * np.dtype(np.float64).itemsize * 4)
                block_points = max(1, self.working_bytes // bytes_per_point)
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
            momentum_mean: np.ndarray | None = cast("np.ndarray", momentum_sum) / count
            flux_balance_mean: np.ndarray | None = cast("np.ndarray", flux_balance_sum) / count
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
        EvaluationArtifactChangedError
            If bound frame identity or a protected payload witness changed.
        ValueError
            If ``max_cases`` is not positive or numerical evidence is invalid.
        MemoryError
            If scratch or retained-summary byte limits are insufficient.
        IndexError, FileNotFoundError, KeyError, TypeError
            If persisted case membership or payload validation fails.

        """
        with self._lock:
            binding = self._binding(frame)
            if isinstance(max_cases, bool) or not isinstance(max_cases, Integral) or int(max_cases) <= 0:
                msg = "max_cases must be a positive integer."
                raise ValueError(msg)
            count = min(int(max_cases), len(frame.rows))
            return self._aggregate(("prefix", binding.key, count), lambda: self._build_prefix(frame, count))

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
        The projection is bounded by ``max_spill_bytes`` and deleted immediately
        after reduction. Only fixed-size summaries remain in the aggregate LRU.
        A case with any non-finite reference or error value (a NONFINITE
        prediction) is left out whole before any reduction, as in the other
        per-case views; the summary counts the left-out cases.

        """
        self._statistics["prefix_scans"] += 1
        first = self._read_case(frame, 0)
        self._statistics["prefix_case_visits"] += 1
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

        with self._spill((count, 2 * field_count + 2, height, width), name=f"prefix-{self._statistics['prefix_scans']}.bin") as projection:
            consume(first)
            for position in range(1, count):
                case = self._read_case(frame, position)
                self._statistics["prefix_case_visits"] += 1
                consume(case)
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
        Release row claims, bindings with their grid proofs, all caches, and session scratch.

        Notes
        -----
        Closing is idempotent. A closed session rejects every later access and
        never reconstructs released state.

        """
        with self._lock:
            if self._closed:
                return
            _release_claims(self, (binding.frame.rows for binding in self._bindings.values()))
            self._case_cache.clear()
            self._aggregate_cache.clear()
            self._case_bytes = 0
            self._aggregate_bytes = 0
            self._spill_bytes = 0
            self._bindings.clear()
            self._canonical_frames.clear()
            self._cuts.clear()
            self._temporary.cleanup()
            self._closed = True


def cut_metadata(source: SteadyTable, rows: pd.DataFrame) -> SteadyEvaluationMetadata:
    """
    Return the record of a dataset cut of ``source`` holding ``rows``: the one derivation that bind_cut verifies.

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
    ValueError
        Without a supplied session, if input is empty, another live session owns a table's rows, or a dataset cut is
        not listed after the canonical table it was cut from.
    TypeError, ComparisonCompatibilityError, OSError
        If ephemeral-session binding cannot establish exact artifact identity.

    Notes
    -----
    The fallback preserves direct plot behavior without creating global state.

    """
    if session is not None:
        yield session
        return
    with EvaluationSession(datasets) as ephemeral:
        yield ephemeral
