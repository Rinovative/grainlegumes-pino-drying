"""Build and admit role-neutral transient case indexes and read stored cases from canonical HDF5 Sources.

Responsibilities:
  - Validate source time, channel, inlet-schedule, status, and case identities
  - Publish portable case identities in one deterministic step-independent case index
  - Admit the current index schema, contract, and digest evidence
  - Read one canonical Source case as the step-independent ``StoredTransientCase``

Design principles:
  - Absolute HDF5 states remain canonical and the index stores only references and stored-clock evidence
  - Every case retains its immutable source-case identity and the digest of its inlet-schedule nodes
  - The index fixes no model step: pairs, chains, and boundary rows are derived later from the stored case
  - Exact-stop diagnostic states are stored but never become regular states; an exact stop lies strictly between the
    last regular time and the next grid time, since every grid time up to the stop is a regular state

This module does NOT:
  - Own process-local HDF5 handles, PT shards, or Dataset item materialization
  - Choose model steps, fit normalization, train models, or perform rollouts

Notes:
  Source layout:
    HDF5 arrays are read from ``time``, ``transient/fields``, ``static/fields``,
    ``schedule/values``, ``scalar/values``, and the optional ``exact_stop`` group;
    the stored interval and horizon come from ``provenance/scientific_config_json``,
    checked against its digest.
  Index records:
    Each case keeps a storage-root-relative HDF5 path and source hash, its number of
    stored regular states (``stored_state_count``, the exact stop excluded), the
    stored interval, the exact stop, and the SHA-256 of its inlet-schedule nodes. A
    ``status.json`` in the result's ``evidence`` directory is optional, and its digest
    is retained when present.

"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import h5py
import numpy as np

from src import common, domain, generation
from src.datasets.contracts import dataset_contracts_grid as grid_contract
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_transient as transient_contract

if TYPE_CHECKING:
    from collections.abc import Sequence

TRANSIENT_CASE_INDEX_SCHEMA_KIND: Final = "dataset_transient_case_index"
_SOURCE_PROFILE: Final = generation.contracts.get_profile_contract(
    transient_contract.TRANSIENT_PROFILE_ID,
)
_SOURCE_TRANSIENT_FIELDS: Final = tuple(field.name for field in _SOURCE_PROFILE.transient_fields)
_SOURCE_SCALAR_FIELDS: Final = tuple(field.name for field in _SOURCE_PROFILE.scalar_inputs)
_CONTRACT: Final = transient_contract.TRANSIENT_STEP_CONTRACT
_INLET_SCHEDULE_NAMES: Final = [field.name for field in _CONTRACT.inlet_schedule]
_INLET_SCHEDULE_UNITS: Final = [field.unit for field in _CONTRACT.inlet_schedule]
_TRANSIENT_FIELD_RANK: Final = 4
_INDEX_KEYS: Final = frozenset(
    {
        "schema_kind",
        "dataset_name",
        "dataset_id",
        "dataset_view",
        "contract_digest",
        "contract",
        "configured_regular_horizon",
        "stored_interval_h",
        "source_locator_root",
        "cases",
        "case_count",
        "regular_state_count",
        "index_digest",
    }
)
_CASE_KEYS: Final = frozenset(
    {
        "package_case_id",
        "source_relative_path",
        "source_hdf5_sha256",
        "source_status_sha256",
        "case_input_id",
        "simulation_case_id",
        "source_batch_id",
        "source_simulation_profile",
        "material_family",
        "stored_state_count",
        "stored_interval_h",
        "t_stop_exact",
        "irregular_stop_time",
        "inlet_schedule_sha256",
    }
)


class TransientDataContractError(ValueError):
    """Report one actionable transient package or runtime contract violation."""


@dataclass(frozen=True, slots=True)
class TransientSourceCase:
    """Bind one admitted canonical source case to package-owned metadata."""

    path: Path
    package_case_id: str
    source_batch_id: str
    expected_sha256: str
    expected_case_input_id: str
    expected_simulation_case_id: str
    material_family: str


@dataclass(frozen=True, slots=True)
class TransientCaseLayout:
    """Describe one validated canonical case: its stored clock, inlet-schedule nodes, and exact stop."""

    time: np.ndarray
    tolerance: float
    configured_horizon: float
    clock: domain.time_axis.RegularClock
    schedule_nodes: np.ndarray
    exact_stop_time: float | None

    def case_evidence(self) -> dict[str, Any]:
        """Return the stored-clock and schedule fields a case record binds for this Source."""
        return {
            "stored_state_count": self.clock.count,
            "stored_interval_h": self.clock.interval_h,
            "irregular_stop_time": self.exact_stop_time,
            "inlet_schedule_sha256": inlet_schedule_sha256(self.schedule_nodes),
        }


def inlet_schedule_sha256(nodes: Any) -> str:
    """Return the digest of float64 inlet-schedule nodes ``[K, 3]`` that binds them to their index case record."""
    return common.serialization.canonical_json_sha256(np.asarray(nodes, dtype=np.float64).tolist())


def decode_json_string_list(value: Any, *, label: str) -> list[str]:
    """Decode one HDF5 JSON string-list attribute."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        message = f"HDF5 attribute {label!r} must contain JSON text."
        raise TypeError(message)
    decoded = json.loads(value)
    if not isinstance(decoded, list) or not all(isinstance(item, str) for item in decoded):
        message = f"HDF5 attribute {label!r} must contain a string list."
        raise TypeError(message)
    return decoded


def _text_attribute(value: Any, *, label: str) -> str:
    """Return one required non-empty HDF5 text attribute."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str) or not value:
        message = f"HDF5 attribute {label!r} must be non-empty text."
        raise TypeError(message)
    return value


def require_hdf5_dataset(handle: h5py.File, name: str) -> h5py.Dataset:
    """Return one required HDF5 dataset with an exact contextual error."""
    value = handle.get(name)
    if not isinstance(value, h5py.Dataset):
        message = f"Transient HDF5 entry {name!r} must be a dataset: {handle.filename}."
        raise TransientDataContractError(message)
    return value


def _field_names(handle: h5py.File, name: str) -> list[str]:
    """Return the decoded field names of one required HDF5 dataset."""
    return decode_json_string_list(require_hdf5_dataset(handle, name).attrs["field_names"], label=f"{name}.field_names")


def _scientific_config(
    handle: h5py.File,
    *,
    path: Path,
) -> Mapping[str, Any]:
    """Admit the embedded scientific config against its source identity."""
    dataset = require_hdf5_dataset(handle, "provenance/scientific_config_json")
    value = dataset[()]
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        message = f"Transient scientific config provenance must be JSON text: {path}."
        raise TransientDataContractError(message)
    try:
        scientific = json.loads(value)
    except json.JSONDecodeError as error:
        message = f"Transient scientific config provenance is invalid JSON: {path}."
        raise TransientDataContractError(message) from error
    digest = _text_attribute(handle.attrs.get("scientific_config_digest"), label="scientific_config_digest")
    if not isinstance(scientific, dict) or generation.cases.config.compute_scientific_config_digest(scientific) != digest:
        message = f"Transient scientific config provenance disagrees with its HDF5 identity: {path}."
        raise TransientDataContractError(message)
    return scientific


def _configured_time_number(value: Any, *, label: str, path: Path) -> float:
    """Return one finite non-boolean configured temporal number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        message = f"Transient configured time value {label!r} is invalid: {path}."
        raise TransientDataContractError(message)
    return float(value)


def _configured_time_axis(handle: h5py.File, time: np.ndarray, *, path: Path, tolerance: float) -> tuple[float, float]:
    """Return the configured horizon and stored interval after checking the stored times are a prefix of the configured axis."""
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        message = f"Transient time classification tolerance is invalid: {path}."
        raise TransientDataContractError(message)
    scientific = _scientific_config(handle, path=path)
    time_config = scientific.get("time")
    if not isinstance(time_config, Mapping):
        message = f"Transient scientific config lacks one time mapping: {path}."
        raise TransientDataContractError(message)
    start = _configured_time_number(time_config.get("start"), label="start", path=path)
    horizon = _configured_time_number(time_config.get("stop"), label="stop", path=path)
    interval = _configured_time_number(time_config.get("interval"), label="interval", path=path)
    regular_values = time_config.get("regular_times")
    if (
        not math.isclose(start, 0.0, rel_tol=0.0, abs_tol=tolerance)
        or horizon <= 0.0
        or interval <= 0.0
        or not isinstance(regular_values, list)
        or not regular_values
    ):
        message = f"Transient configured regular-time axis is invalid: {path}."
        raise TransientDataContractError(message)
    configured = np.asarray(
        [_configured_time_number(value, label="regular_times", path=path) for value in regular_values],
        dtype=np.float64,
    )
    expected = np.arange(configured.size, dtype=np.float64) * interval
    if (
        time.ndim != 1
        or time.size > configured.size
        or not np.allclose(configured, expected, rtol=0.0, atol=tolerance)
        or not math.isclose(float(configured[-1]), horizon, rel_tol=0.0, abs_tol=tolerance)
        or not np.allclose(time, configured[: time.size], rtol=0.0, atol=tolerance)
    ):
        message = f"Transient HDF5 regular time is not a prefix of its configured horizon: {path}."
        raise TransientDataContractError(message)
    return horizon, interval


def configured_regular_horizon(
    handle: h5py.File,
    time: np.ndarray,
    *,
    path: Path,
    tolerance: float,
) -> float:
    """Return and validate the configured regular-time horizon from provenance."""
    return _configured_time_axis(handle, time, path=path, tolerance=tolerance)[0]


def _is_irregular_stop(stop_h: float, clock: domain.time_axis.RegularClock) -> bool:
    """Return whether a stop lies strictly between the clock's last regular time and its next grid time.

    Every grid time up to the stop is a stored regular state, so a stop within the tolerance of a grid time is never
    an exact stop. Source and index admission share this rule.
    """
    tolerance = domain.time_axis.TIME_TOLERANCE_H
    return clock.extent_h + tolerance < stop_h < clock.extent_h + clock.interval_h - tolerance


def _exact_stop_time(handle: h5py.File, path: Path, *, clock: domain.time_axis.RegularClock, horizon: float, tolerance: float) -> float | None:
    """Return the optional exact-stop time after checking that it lies between two grid times of the clock within the horizon."""
    dataset = handle.get("exact_stop/time")
    if dataset is None:
        return None
    if not isinstance(dataset, h5py.Dataset):
        message = f"Transient exact-stop time must be a dataset: {path}."
        raise TransientDataContractError(message)
    values = np.asarray(dataset, dtype=np.float64)
    unit = _text_attribute(dataset.attrs.get("unit"), label="exact_stop.time.unit")
    if values.shape != (1,) or unit != _CONTRACT.time_unit:
        message = f"Transient exact-stop time must contain one value in the canonical unit: {path}."
        raise TransientDataContractError(message)
    exact_stop = float(values[0])
    if not _is_irregular_stop(exact_stop, clock) or exact_stop > horizon + tolerance:
        message = (
            "Transient exact-stop time must lie strictly between the last regular time and the next time of the stored clock, "
            f"within the configured horizon: {path}."
        )
        raise TransientDataContractError(message)
    return exact_stop


def _schedule_nodes(handle: h5py.File, path: Path, *, covered_until: float) -> np.ndarray:
    """Return the float64 inlet-schedule nodes after checking names, units, order, and support of every stored time."""
    dataset = require_hdf5_dataset(handle, "schedule/values")
    names = decode_json_string_list(dataset.attrs["field_names"], label="schedule.field_names")
    units = decode_json_string_list(dataset.attrs.get("units"), label="schedule.units")
    nodes = np.asarray(dataset, dtype=np.float64)
    if names != _INLET_SCHEDULE_NAMES or units != _INLET_SCHEDULE_UNITS or nodes.ndim != 2 or nodes.shape[1] != len(names):  # noqa: PLR2004 -- nodes by columns
        message = f"Transient inlet schedule must hold the columns {_INLET_SCHEDULE_NAMES} in {_INLET_SCHEDULE_UNITS}: {path}."
        raise TransientDataContractError(message)
    try:
        # The schedule's own support rule decides coverage of the first and the last stored time.
        domain.time_axis.PiecewiseLinearSchedule(nodes[:, 0], nodes[:, 1:]).at(np.asarray([0.0, covered_until]))
    except ValueError as error:
        message = f"Transient inlet-schedule nodes are invalid or do not cover 0 to {covered_until} h: {path}."
        raise TransientDataContractError(message) from error
    return np.ascontiguousarray(nodes)


def resolve_transient_case_layout(handle: h5py.File, path: Path) -> TransientCaseLayout:
    """
    Validate one canonical case timeline, its inlet schedule, and its field names.

    Raises
    ------
    TransientDataContractError
        If the stored times are not a regular prefix of the configured axis at its interval, the
        exact stop does not lie strictly between the last regular time and the next grid time
        within the horizon, the field names are not canonical, or the inlet schedule is
        malformed, unordered, or does not cover every stored time and the exact stop.

    """
    time_dataset = require_hdf5_dataset(handle, "time")
    time = np.asarray(time_dataset, dtype=np.float64)
    tolerance = float(time_dataset.attrs.get("classification_atol", math.nan))
    time_unit = _text_attribute(time_dataset.attrs.get("unit"), label="time.unit")
    if not math.isfinite(tolerance) or tolerance <= 0.0 or time_unit != _CONTRACT.time_unit:
        message = f"Transient time tolerance or unit is invalid: {path}."
        raise TransientDataContractError(message)
    horizon, interval = _configured_time_axis(handle, time, path=path, tolerance=tolerance)
    try:
        clock = domain.time_axis.RegularClock.from_times_at(time, interval)
    except ValueError as error:
        message = f"Transient HDF5 time is not one regular clock from zero at the configured interval {interval} h: {path}."
        raise TransientDataContractError(message) from error
    exact_stop = _exact_stop_time(handle, path, clock=clock, horizon=horizon, tolerance=tolerance)
    if clock.count == 1 and exact_stop is None:
        message = f"Transient source holds one regular state and no exact stop: {path}."
        raise TransientDataContractError(message)
    required_static = {field.name for field in _CONTRACT.static_spatial_conditioning}.difference({"x", "y"})
    if (
        _field_names(handle, "transient/fields") != list(_SOURCE_TRANSIENT_FIELDS)
        or not required_static.issubset(_field_names(handle, "static/fields"))
        or _field_names(handle, "scalar/values") != list(_SOURCE_SCALAR_FIELDS)
    ):
        message = f"Transient state, static, or scalar fields are not canonical: {path}."
        raise TransientDataContractError(message)
    return TransientCaseLayout(
        time=np.ascontiguousarray(time),
        tolerance=tolerance,
        configured_horizon=horizon,
        clock=clock,
        schedule_nodes=_schedule_nodes(handle, path, covered_until=float(time[-1]) if exact_stop is None else exact_stop),
        exact_stop_time=exact_stop,
    )


def read_stored_transient_case(
    handle: h5py.File,
    path: Path,
    case_record: Mapping[str, Any],
    *,
    expected_regular_horizon: float,
    spatial_stride: int = 1,
) -> transient_contract.StoredTransientCase:
    """
    Read every stored regular state, the inlet schedule, and the exact stop of one canonical Source case.

    Parameters
    ----------
    handle, path : h5py.File, Path
        The open canonical Source and its path for messages.
    case_record : Mapping[str, Any]
        The case's index record; ``package_case_id`` and the fields of
        :meth:`TransientCaseLayout.case_evidence` must match the Source.
    expected_regular_horizon : float
        The Dataset's configured regular horizon in hours.
    spatial_stride : int, optional
        Exact stride of the endpoint-preserving spatial view.

    Returns
    -------
    StoredTransientCase
        The step-independent stored case in the requested spatial view.

    Raises
    ------
    TransientDataContractError
        If the Source disagrees with the record or horizon, or its values violate the stored-case contract.

    """
    stride = grid_contract.validate_spatial_stride(spatial_stride)
    layout = resolve_transient_case_layout(handle, path)
    observed = layout.case_evidence()
    if {key: case_record.get(key) for key in observed} != observed or not math.isclose(
        layout.configured_horizon, expected_regular_horizon, rel_tol=0.0, abs_tol=layout.tolerance
    ):
        message = f"Transient source stored clock, exact stop, or inlet schedule disagrees with its index record: {path}."
        raise TransientDataContractError(message)
    transient_dataset = require_hdf5_dataset(handle, "transient/fields")
    static_dataset = require_hdf5_dataset(handle, "static/fields")
    scalar_dataset = require_hdf5_dataset(handle, "scalar/values")
    if transient_dataset.ndim != _TRANSIENT_FIELD_RANK:
        message = f"Transient source spatial tensor rank is invalid: {path}."
        raise TransientDataContractError(message)
    grid_contract.resolve_spatial_view((int(transient_dataset.shape[2]), int(transient_dataset.shape[3])), stride)
    dynamic_indices = [_SOURCE_TRANSIENT_FIELDS.index(field.name) for field in _CONTRACT.dynamic_state]
    states = np.stack(
        [np.asarray(transient_dataset[index, dynamic_indices, ::stride, ::stride], dtype=np.float32) for index in range(layout.clock.count)],
        axis=0,
    )
    x_grid, y_grid = np.meshgrid(
        np.asarray(require_hdf5_dataset(handle, "coords/x")[::stride], dtype=np.float32),
        np.asarray(require_hdf5_dataset(handle, "coords/y")[::stride], dtype=np.float32),
    )
    static_names = _field_names(handle, "static/fields")
    static_values: dict[str, np.ndarray] = {"x": x_grid, "y": y_grid}
    for field in _CONTRACT.static_spatial_conditioning:
        if field.name not in static_values:
            static_values[field.name] = np.asarray(static_dataset[static_names.index(field.name), ::stride, ::stride], dtype=np.float32)
    scalar_names = list(_SOURCE_SCALAR_FIELDS)
    exact_stop_state: np.ndarray | None = None
    if layout.exact_stop_time is not None:
        exact_fields = require_hdf5_dataset(handle, "exact_stop/fields")
        if decode_json_string_list(exact_fields.attrs["field_names"], label="exact_stop.field_names") != list(_SOURCE_TRANSIENT_FIELDS):
            message = f"Transient exact-stop diagnostic field order is invalid: {path}."
            raise TransientDataContractError(message)
        exact_stop_state = np.ascontiguousarray(np.asarray(exact_fields[dynamic_indices, ::stride, ::stride], dtype=np.float32))
    try:
        return transient_contract.StoredTransientCase(
            package_case_id=str(case_record.get("package_case_id")),
            states=np.ascontiguousarray(states),
            state_time=layout.time.copy(),
            stored_interval_h=layout.clock.interval_h,
            static=np.ascontiguousarray(np.stack([static_values[field.name] for field in _CONTRACT.static_spatial_conditioning], axis=0)),
            scalars=np.asarray(
                [float(scalar_dataset[scalar_names.index(field.name)]) for field in _CONTRACT.scalar_conditioning],
                dtype=np.float32,
            ),
            T_amb=float(scalar_dataset[scalar_names.index("T_amb")]),
            schedule=domain.time_axis.PiecewiseLinearSchedule(layout.schedule_nodes[:, 0], layout.schedule_nodes[:, 1:]),
            exact_stop_time=layout.exact_stop_time,
            exact_stop_state=exact_stop_state,
        )
    except ValueError as error:
        message = f"Transient source case violates the stored-case contract: {path}."
        raise TransientDataContractError(message) from error


def _status_evidence(
    path: Path,
    time: np.ndarray,
    exact_stop: float | None,
    *,
    tolerance: float,
) -> dict[str, Any]:
    """Validate an adjacent canonical status sidecar when it is available."""
    status_path = common.paths.resolve_generation_result_evidence_directory(path.parent) / "status.json"
    last_regular = float(time[-1])
    expected_stop = last_regular if exact_stop is None else exact_stop
    if not status_path.exists():
        return {
            "status_sha256": None,
            "t_stop_exact": expected_stop,
            "t_last_regular": last_regular,
        }
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        message = f"Transient status sidecar is unreadable: {status_path}."
        raise TransientDataContractError(message) from error
    if not isinstance(status, dict) or status.get("schema_kind") != "simulation_case_status":
        message = f"Transient status sidecar schema is invalid: {status_path}."
        raise TransientDataContractError(message)
    if (
        status.get("solver_success") is not True
        or status.get("contains_nan_or_inf") is not False
        or status.get("field_shape_valid") is not True
        or status.get("schedule_valid") is not True
        or status.get("n_regular_states") != time.size
        or status.get("has_exact_stop_state") is not (exact_stop is not None)
        or not math.isclose(float(status.get("t_last_regular", math.nan)), last_regular, rel_tol=0.0, abs_tol=tolerance)
        or not math.isclose(float(status.get("t_stop_exact", math.nan)), expected_stop, rel_tol=0.0, abs_tol=tolerance)
    ):
        message = f"Transient status sidecar disagrees with its regular/exact-stop HDF5 sequence: {status_path}."
        raise TransientDataContractError(message)
    observed_exact = status.get("exact_stop_state_time")
    if exact_stop is None:
        if observed_exact is not None:
            message = f"Transient status records an unexpected exact-stop state: {status_path}."
            raise TransientDataContractError(message)
    elif (
        isinstance(observed_exact, bool)
        or not isinstance(observed_exact, (int, float))
        or not math.isclose(float(observed_exact), exact_stop, rel_tol=0.0, abs_tol=tolerance)
    ):
        message = f"Transient exact-stop status disagrees with HDF5: {status_path}."
        raise TransientDataContractError(message)
    return {
        "status_sha256": common.serialization.file_sha256(status_path),
        "t_stop_exact": expected_stop,
        "t_last_regular": last_regular,
    }


def _safe_relative_source(path: Path, source_root: Path) -> str:
    """Return one portable source locator below the authoritative storage root."""
    resolved = path.expanduser().resolve()
    root = source_root.expanduser().resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        message = f"Transient source {resolved} is outside storage root {root}."
        raise TransientDataContractError(message) from error
    if resolved.is_symlink() or not resolved.is_file():
        message = f"Transient source is missing or unsafe: {resolved}."
        raise TransientDataContractError(message)
    return relative.as_posix()


def _validate_source_metadata(source: TransientSourceCase, handle: h5py.File) -> str:
    """Require source-bound identities and return its simulation profile."""
    profile = _text_attribute(handle.attrs.get("simulation_profile"), label="simulation_profile")
    observed = {
        "case_input_id": _text_attribute(handle.attrs.get("case_input_id"), label="case_input_id"),
        "simulation_case_id": _text_attribute(handle.attrs.get("simulation_case_id"), label="simulation_case_id"),
        "material_family": _text_attribute(handle.attrs.get("material_family"), label="material_family"),
    }
    expected = {
        "case_input_id": source.expected_case_input_id,
        "simulation_case_id": source.expected_simulation_case_id,
        "material_family": source.material_family,
    }
    if profile != transient_contract.TRANSIENT_PROFILE_ID or observed != expected:
        message = f"Transient source identity disagrees with package admission: {source.path}."
        raise TransientDataContractError(message)
    return profile


def _case_record(
    source: TransientSourceCase,
    *,
    source_root: Path,
) -> tuple[dict[str, Any], float]:
    """Validate one source and return its case record and configured horizon."""
    path = source.path.expanduser().resolve()
    identity.require_admitted_source_bytes(path, source.expected_sha256)
    with h5py.File(path, "r") as handle:
        profile = _validate_source_metadata(source, handle)
        layout = resolve_transient_case_layout(handle, path)
    status = _status_evidence(path, layout.time, layout.exact_stop_time, tolerance=layout.tolerance)
    record = {
        "package_case_id": source.package_case_id,
        "source_relative_path": _safe_relative_source(path, source_root),
        "source_hdf5_sha256": source.expected_sha256,
        "source_status_sha256": status["status_sha256"],
        "case_input_id": source.expected_case_input_id,
        "simulation_case_id": source.expected_simulation_case_id,
        "source_batch_id": source.source_batch_id,
        "source_simulation_profile": profile,
        "material_family": source.material_family,
        "t_stop_exact": status["t_stop_exact"],
        **layout.case_evidence(),
    }
    return record, layout.configured_horizon


def _index_digest_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return case-index identity without operational source locator paths."""
    result = {key: deepcopy(value) for key, value in payload.items() if key != "index_digest"}
    cases = result.get("cases")
    if isinstance(cases, list):
        for case in cases:
            if isinstance(case, dict):
                case.pop("source_relative_path", None)
    return result


def build_transient_case_index(
    sources: Sequence[TransientSourceCase],
    *,
    dataset_name: str,
    dataset_id: str,
    source_root: Path | str,
) -> dict[str, Any]:
    """
    Build one deterministic step-independent case index from canonical Source cases.

    Raises
    ------
    TransientDataContractError
        If no Source is given, a Source violates the canonical layout, the Sources do not
        share one configured horizon and stored interval, or a simulation is repeated.

    """
    if not sources:
        message = "Transient case index construction requires at least one source case."
        raise TransientDataContractError(message)
    if not dataset_name or not dataset_id:
        message = "Transient dataset name or ID is invalid."
        raise TransientDataContractError(message)
    root = Path(source_root)
    cases: list[dict[str, Any]] = []
    horizons: set[float] = set()
    intervals: set[float] = set()
    for source in sources:
        record, case_horizon = _case_record(source, source_root=root)
        horizons.add(case_horizon)
        intervals.add(record["stored_interval_h"])
        cases.append(record)
    if len(horizons) != 1 or len(intervals) != 1:
        message = "Transient package sources must share one configured regular-time horizon and one stored interval."
        raise TransientDataContractError(message)
    if len({case["simulation_case_id"] for case in cases}) != len(cases):
        message = "Transient source simulation identity is duplicated."
        raise TransientDataContractError(message)
    payload: dict[str, Any] = {
        "schema_kind": TRANSIENT_CASE_INDEX_SCHEMA_KIND,
        "dataset_name": dataset_name,
        "dataset_id": dataset_id,
        "dataset_view": transient_contract.TRANSIENT_VIEW_ID,
        "contract_digest": transient_contract.transient_contract_digest(),
        "contract": transient_contract.transient_contract_payload(),
        "configured_regular_horizon": {
            "value": horizons.pop(),
            "unit": _CONTRACT.time_unit,
            "source": _CONTRACT.temporal.configured_horizon_source,
        },
        "stored_interval_h": intervals.pop(),
        "source_locator_root": "storage_root",
        "cases": cases,
        "case_count": len(cases),
        "regular_state_count": sum(case["stored_state_count"] for case in cases),
    }
    payload["index_digest"] = common.serialization.canonical_json_sha256(_index_digest_payload(payload))
    return payload


def _finite_hours(value: Any) -> bool:
    """Return whether a JSON value is one finite non-boolean number."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _valid_case(case: Any, *, horizon: float, interval: float) -> bool:
    """Return whether one case record matches the current schema and a consistent stored clock."""
    if not isinstance(case, dict) or set(case) != _CASE_KEYS:
        return False
    count, irregular, stop = case["stored_state_count"], case["irregular_stop_time"], case["t_stop_exact"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or not _finite_hours(stop) or case["stored_interval_h"] != interval:
        return False
    clock = domain.time_axis.RegularClock(interval_h=interval, count=count)
    tolerance = domain.time_axis.TIME_TOLERANCE_H
    return (
        isinstance(case["package_case_id"], str)
        and bool(case["package_case_id"])
        and isinstance(case["simulation_case_id"], str)
        and bool(case["simulation_case_id"])
        and case["source_simulation_profile"] == transient_contract.TRANSIENT_PROFILE_ID
        and isinstance(case["inlet_schedule_sha256"], str)
        and len(case["inlet_schedule_sha256"]) == 64  # noqa: PLR2004 -- hexadecimal SHA-256
        and clock.extent_h <= horizon + tolerance
        and float(stop) <= horizon + tolerance
        and (
            (irregular is None and count > 1 and abs(float(stop) - clock.extent_h) <= tolerance)
            or (
                isinstance(irregular, (int, float))
                and _finite_hours(irregular)
                and float(irregular) == float(stop)
                and _is_irregular_stop(float(irregular), clock)
            )
        )
    )


def load_transient_case_index(path: Path) -> dict[str, Any]:
    """
    Load and strictly validate one current transient case index.

    Raises
    ------
    TransientDataContractError
        If the file is unreadable, was published under another schema or transient contract
        (republish the Dataset from its admitted Sources), or its counts, case records, or digest
        are invalid.

    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        message = f"Could not read transient dataset index: {path}."
        raise TransientDataContractError(message) from error
    schema_kind = payload.get("schema_kind") if isinstance(payload, dict) else None
    if schema_kind != TRANSIENT_CASE_INDEX_SCHEMA_KIND:
        message = (
            f"Transient Dataset index {path} has schema {schema_kind!r}, not {TRANSIENT_CASE_INDEX_SCHEMA_KIND!r}; "
            f"{transient_contract.REPUBLISH_GUIDANCE}"
        )
        raise TransientDataContractError(message)
    if set(payload) != _INDEX_KEYS:
        message = f"Transient dataset index keys do not match the current schema: {path}."
        raise TransientDataContractError(message)
    current_contract = (transient_contract.transient_contract_digest(), transient_contract.transient_contract_payload())
    if (payload["contract_digest"], payload["contract"]) != current_contract:
        message = f"Transient Dataset index {path} records another transient contract than the current one; {transient_contract.REPUBLISH_GUIDANCE}"
        raise TransientDataContractError(message)
    horizon = payload["configured_regular_horizon"]
    interval = payload["stored_interval_h"]
    if (
        payload["dataset_view"] != transient_contract.TRANSIENT_VIEW_ID
        or not isinstance(payload["dataset_name"], str)
        or not payload["dataset_name"]
        or not isinstance(payload["dataset_id"], str)
        or not payload["dataset_id"]
        or not isinstance(horizon, dict)
        or set(horizon) != {"value", "unit", "source"}
        or not _finite_hours(horizon.get("value"))
        or float(horizon["value"]) <= 0.0
        or horizon.get("unit") != _CONTRACT.time_unit
        or horizon.get("source") != _CONTRACT.temporal.configured_horizon_source
        or not _finite_hours(interval)
        or float(interval) <= 0.0
        or payload["source_locator_root"] != "storage_root"
        or not isinstance(payload["cases"], list)
        or not payload["cases"]
        or payload["index_digest"] != common.serialization.canonical_json_sha256(_index_digest_payload(payload))
    ):
        message = f"Transient dataset index contract or identity is invalid: {path}."
        raise TransientDataContractError(message)
    cases = payload["cases"]
    if (
        not all(_valid_case(case, horizon=float(horizon["value"]), interval=float(interval)) for case in cases)
        or len({case["package_case_id"] for case in cases}) != len(cases)
        or len({case["simulation_case_id"] for case in cases}) != len(cases)
    ):
        message = f"Transient case records are invalid, inconsistent with their stored clock, or duplicated: {path}."
        raise TransientDataContractError(message)
    counts = (payload["case_count"], payload["regular_state_count"])
    if any(isinstance(value, bool) for value in counts) or counts != (len(cases), sum(case["stored_state_count"] for case in cases)):
        message = f"Transient case and regular-state counts disagree with the case records: {path}."
        raise TransientDataContractError(message)
    return payload
