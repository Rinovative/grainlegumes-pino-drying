"""Build and admit role-neutral transient case indexes and read stored cases from canonical HDF5 Sources.

Responsibilities:
  - Bind each admitted Source to its package identity and read its stored clock, exact stop and inlet schedule
  - Publish portable case identities in one deterministic step-independent case index
  - Admit an index by its schema, contract, and content digest
  - Read one canonical Source case as the step-independent ``StoredTransientCase``

Design principles:
  - Absolute HDF5 states remain canonical and the index stores only references and stored-clock evidence
  - Every case retains its immutable source-case identity and the digest of its inlet-schedule nodes
  - The index fixes no model step: pairs, chains, and boundary rows are derived later from the stored case
  - Generation validates the HDF5 layout it publishes and the callers verify the file's hash, so the reader selects
    channels by their stored names and leaves the values to the stored-case contract
  - Exact-stop diagnostic states are stored but never become regular states

This module does NOT:
  - Own process-local HDF5 handles, PT shards, or Dataset item materialization
  - Choose model steps, fit normalization, train models, or perform rollouts

Notes:
  Source layout:
    HDF5 arrays are read from ``time``, ``transient/fields``, ``static/fields``,
    ``schedule/values``, ``scalar/values``, and the optional ``exact_stop`` group;
    the stored interval and horizon come from ``provenance/scientific_config_json``.
  Index records:
    Each case keeps a storage-root-relative HDF5 path and source hash, its number of
    stored regular states (``stored_state_count``, the exact stop excluded), the
    stored interval, the exact stop, and the SHA-256 of its inlet-schedule nodes. A
    ``status.json`` in the result's ``evidence`` directory is optional, and its digest
    is retained when present.

"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import h5py
import numpy as np

from src import common, domain
from src.datasets.contracts import dataset_contracts_grid as grid_contract
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_transient as transient_contract

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

TRANSIENT_CASE_INDEX_SCHEMA_KIND: Final = "dataset_transient_case_index"
_CONTRACT: Final = transient_contract.TRANSIENT_STEP_CONTRACT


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
    """Describe one canonical case: its stored clock, inlet-schedule nodes, and exact stop."""

    time: np.ndarray
    tolerance: float
    configured_horizon: float
    clock: domain.time_axis.RegularClock
    schedule_nodes: np.ndarray
    exact_stop_time: float | None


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


def _channel_positions(handle: h5py.File, name: str, channels: Sequence[str]) -> list[int]:
    """Return the stored positions of the named channels of one HDF5 dataset."""
    stored = decode_json_string_list(require_hdf5_dataset(handle, name).attrs["field_names"], label=f"{name}.field_names")
    return [stored.index(channel) for channel in channels]


def resolve_transient_case_layout(handle: h5py.File, path: Path) -> TransientCaseLayout:
    """
    Read the stored clock, configured horizon, inlet-schedule nodes, and exact stop of one canonical case.

    Raises
    ------
    TransientDataContractError
        If the stored times are not one regular clock from zero at the configured interval.

    """
    time_dataset = require_hdf5_dataset(handle, "time")
    time = np.asarray(time_dataset, dtype=np.float64)
    configured = json.loads(str(require_hdf5_dataset(handle, "provenance/scientific_config_json").asstr()[()]))["time"]
    try:
        clock = domain.time_axis.RegularClock.from_times_at(time, float(configured["interval"]))
    except ValueError as error:
        message = f"Transient HDF5 time is not one regular clock from zero at the configured interval {configured['interval']} h: {path}."
        raise TransientDataContractError(message) from error
    schedule = require_hdf5_dataset(handle, "schedule/values")
    columns = _channel_positions(handle, "schedule/values", [field.name for field in _CONTRACT.inlet_schedule])
    return TransientCaseLayout(
        time=np.ascontiguousarray(time),
        tolerance=float(np.asarray(time_dataset.attrs["classification_atol"])),
        configured_horizon=float(configured["stop"]),
        clock=clock,
        schedule_nodes=np.ascontiguousarray(np.asarray(schedule, dtype=np.float64)[:, columns]),
        exact_stop_time=float(require_hdf5_dataset(handle, "exact_stop/time")[0]) if "exact_stop" in handle else None,
    )


def read_stored_transient_case(
    handle: h5py.File,
    path: Path,
    package_case_id: str,
    *,
    spatial_stride: int = 1,
) -> transient_contract.StoredTransientCase:
    """
    Read every stored regular state, the inlet schedule, and the exact stop of one canonical Source case.

    Parameters
    ----------
    handle, path : h5py.File, Path
        The open canonical Source, whose hash the caller verified, and its path for messages.
    package_case_id : str
        Case identifier the stored case carries.
    spatial_stride : int, optional
        Exact stride of the endpoint-preserving spatial view.

    Returns
    -------
    StoredTransientCase
        The step-independent stored case in the requested spatial view.

    Raises
    ------
    TransientDataContractError
        If the stored clock is not regular or the values violate the stored-case contract.

    """
    stride = grid_contract.validate_spatial_stride(spatial_stride)
    layout = resolve_transient_case_layout(handle, path)
    transient_dataset = require_hdf5_dataset(handle, "transient/fields")
    grid_contract.resolve_spatial_view((int(transient_dataset.shape[2]), int(transient_dataset.shape[3])), stride)
    state_names = [field.name for field in _CONTRACT.dynamic_state]
    dynamic_indices = _channel_positions(handle, "transient/fields", state_names)
    states = np.stack(
        [np.asarray(transient_dataset[index, dynamic_indices, ::stride, ::stride], dtype=np.float32) for index in range(layout.clock.count)],
        axis=0,
    )
    x_grid, y_grid = np.meshgrid(
        np.asarray(require_hdf5_dataset(handle, "coords/x")[::stride], dtype=np.float32),
        np.asarray(require_hdf5_dataset(handle, "coords/y")[::stride], dtype=np.float32),
    )
    static_dataset = require_hdf5_dataset(handle, "static/fields")
    static_names = [field.name for field in _CONTRACT.static_spatial_conditioning if field.name not in {"x", "y"}]
    static_values: dict[str, np.ndarray] = {"x": x_grid, "y": y_grid}
    for name, position in zip(static_names, _channel_positions(handle, "static/fields", static_names), strict=True):
        static_values[name] = np.asarray(static_dataset[position, ::stride, ::stride], dtype=np.float32)
    scalar_values = np.asarray(require_hdf5_dataset(handle, "scalar/values"), dtype=np.float64)
    *scalar_positions, ambient_position = _channel_positions(
        handle, "scalar/values", [*(field.name for field in _CONTRACT.scalar_conditioning), "T_amb"]
    )
    exact_stop_state: np.ndarray | None = None
    if layout.exact_stop_time is not None:
        exact_indices = _channel_positions(handle, "exact_stop/fields", state_names)
        exact_fields = require_hdf5_dataset(handle, "exact_stop/fields")
        exact_stop_state = np.ascontiguousarray(np.asarray(exact_fields[exact_indices, ::stride, ::stride], dtype=np.float32))
    try:
        return transient_contract.StoredTransientCase(
            package_case_id=package_case_id,
            states=np.ascontiguousarray(states),
            state_time=layout.time.copy(),
            stored_interval_h=layout.clock.interval_h,
            static=np.ascontiguousarray(np.stack([static_values[field.name] for field in _CONTRACT.static_spatial_conditioning], axis=0)),
            scalars=scalar_values[scalar_positions].astype(np.float32),
            T_amb=float(scalar_values[ambient_position]),
            schedule=domain.time_axis.PiecewiseLinearSchedule(layout.schedule_nodes[:, 0], layout.schedule_nodes[:, 1:]),
            exact_stop_time=layout.exact_stop_time,
            exact_stop_state=exact_stop_state,
        )
    except ValueError as error:
        message = f"Transient source case violates the stored-case contract: {path}: {error}"
        raise TransientDataContractError(message) from error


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
    """Read one source and return its case record and configured horizon."""
    path = source.path.expanduser().resolve()
    identity.require_admitted_source_bytes(path, source.expected_sha256)
    with h5py.File(path, "r") as handle:
        profile = _validate_source_metadata(source, handle)
        layout = resolve_transient_case_layout(handle, path)
    status_path = common.paths.resolve_generation_result_evidence_directory(path.parent) / "status.json"
    record = {
        "package_case_id": source.package_case_id,
        "source_relative_path": _safe_relative_source(path, source_root),
        "source_hdf5_sha256": source.expected_sha256,
        "source_status_sha256": common.serialization.file_sha256(status_path) if status_path.exists() else None,
        "case_input_id": source.expected_case_input_id,
        "simulation_case_id": source.expected_simulation_case_id,
        "source_batch_id": source.source_batch_id,
        "source_simulation_profile": profile,
        "material_family": source.material_family,
        "t_stop_exact": float(layout.time[-1]) if layout.exact_stop_time is None else layout.exact_stop_time,
        "stored_state_count": layout.clock.count,
        "stored_interval_h": layout.clock.interval_h,
        "irregular_stop_time": layout.exact_stop_time,
        "inlet_schedule_sha256": common.serialization.canonical_json_sha256(layout.schedule_nodes.tolist()),
    }
    return record, layout.configured_horizon


def _index_digest_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return case-index identity without operational source locator paths."""
    result = {key: deepcopy(value) for key, value in payload.items() if key != "index_digest"}
    for case in result["cases"]:
        case.pop("source_relative_path")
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
        If a Source disagrees with its admission or stores no regular clock, or the Sources do
        not share one configured horizon and stored interval.

    """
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


def load_transient_case_index(path: Path) -> dict[str, Any]:
    """
    Load one transient case index of the current schema and contract by its own content digest.

    Raises
    ------
    TransientDataContractError
        If the file is unreadable, was published under another schema or transient contract
        (republish the Dataset from its admitted Sources), or its content differs from its digest.

    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        message = f"Could not read transient dataset index: {path}."
        raise TransientDataContractError(message) from error
    published = (payload.get("schema_kind"), payload.get("contract_digest"))
    current = (TRANSIENT_CASE_INDEX_SCHEMA_KIND, transient_contract.transient_contract_digest())
    if published != current:
        message = f"Transient Dataset index {path} has schema and contract {published}, not {current}; {transient_contract.REPUBLISH_GUIDANCE}"
        raise TransientDataContractError(message)
    if payload["index_digest"] != common.serialization.canonical_json_sha256(_index_digest_payload(payload)):
        message = f"Transient dataset index content differs from its digest: {path}."
        raise TransientDataContractError(message)
    return payload
