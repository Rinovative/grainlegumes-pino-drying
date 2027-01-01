"""Write and read the Dataset-bound derived PT shards of step-independent stored transient cases.

Responsibilities:
  - Pack complete stored cases into soft-target immutable PyTorch shards inside a staged Dataset folder
  - Store every spatial field also on the coarser grids of ``STORED_STRIDES`` that tile the full grid
  - Record every shard's file name, SHA-256, size and modification time and every case's place in one receipt, whose
    digest the manifest binds
  - Read the receipt only from the bytes the manifest binds, and a shard only as the file the receipt records
  - Turn one shard case payload into a ``StoredTransientCase`` in a spatial view

Design principles:
  - Canonical HDF5 remains authoritative and sufficient for exact reconstruction
  - A stored view is an exact copy of the strided full grid, so reading it or cutting it out gives the same values
  - One case belongs to exactly one shard and exact-stop data remains diagnostic
  - A shard stores every regular state, its time, and the inlet-schedule nodes; it fixes no model step
  - Scientific Dataset identity is independent of derived packing policy
  - Every case is checked once, as the stored case the writer reads from its Source; readers check files only
  - A shard is hashed when it is written; a process hashes it again, once, only when size or modification time changed

This module does NOT:
  - Lock, stage or publish Dataset folders; the Dataset publisher owns that step
  - Change package manifests, Dataset IDs, split membership, or Training semantics
  - Derive pairs, chains, or boundary rows, or delete, rewrite, or recover canonical Generation HDF5 artifacts

Notes:
  Published layout:
    ``transient_shard_directory()`` resolves the Dataset-specific
    ``02_datasets/transient_drying/<dataset>/transient_pt_shards/`` directory, which contains ``receipt.json`` and
    numbered ``shard_00000.pt`` payloads.
    The receipt names the case index it was built from (``index_digest``), lists ``filename``, ``sha256``, ``size``
    (bytes) and ``modified_ns`` (modification time in ns) of the ``shards``, and its ``case_locator`` maps each package
    case ID to its ``shard_index`` and ``case_position``.
  Shard payload:
    ``cases`` lists the case payloads of the shard in Dataset order.
  Case payload:
    ``states`` float32 ``[S, 4, Y, X]``, ``state_time`` float64 ``[S]``, ``static`` float32 ``[7, Y, X]``,
    ``scalars`` float32 ``[9]``,``T_amb`` float, ``schedule_nodes`` float64 ``[K, 3]`` (``t``, ``T_in_bc``,
    ``omega_in_bc``), ``exact_stop_time`` and ``exact_stop_state`` (float32 ``[4, Y, X]``) or both ``None``,
    ``views`` (stride to ``states``, ``static`` and ``exact_stop_state`` on every stride-th node), ``case_index``,
    ``case_record`` and ``field_order`` (``dynamic``, ``static``, ``scalars``, ``inlet_schedule``).

"""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import h5py
import numpy as np
import torch

from src import common, domain
from src.datasets.contracts import dataset_contracts_grid as grid_contract
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_transient as transient_contract

from . import DEFAULT_TRANSIENT_PT_SHARD_BYTES
from . import dataset_packages_manifest as package_manifest
from . import dataset_packages_trajectory as trajectory

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

TRANSIENT_PT_RECEIPT_SCHEMA_KIND: Final = "transient_dataset_case_view_pt_shard_receipt"
TRANSIENT_PT_SHARD_DIRECTORY: Final = "transient_pt_shards"
TRANSIENT_PT_RECEIPT_FILENAME: Final = "receipt.json"
_TASK: Final = "transient_drying"
# The case fields with a grid, which every stored view repeats.
_SPATIAL_FIELDS: Final = ("states", "static", "exact_stop_state")
_TRANSIENT_TENSOR_RANK: Final = 4
_STATIC_TENSOR_RANK: Final = 3
_SCHEDULE_TENSOR_RANK: Final = 2
_CONTRACT: Final = transient_contract.TRANSIENT_STEP_CONTRACT


class TransientShardContractError(ValueError):
    """Report one actionable derived transient-shard contract violation."""


def transient_shard_directory(
    dataset_id: str,
    *,
    storage_root: Path | str | None = None,
) -> Path:
    """Return the immutable derived-payload directory for one Dataset."""
    directory = common.paths.resolve_dataset_dir(_TASK, dataset_id, dataset_root=common.paths.get_datasets_root(storage_root=storage_root))
    return directory / TRANSIENT_PT_SHARD_DIRECTORY


def _resolve_source(
    storage: Path,
    case: Mapping[str, Any],
) -> Path:
    """Resolve one canonical Source HDF5 locator and verify its exact digest."""
    relative_value = case.get("source_relative_path")
    relative = Path(relative_value) if isinstance(relative_value, str) else None
    if relative is None or not relative_value or relative.is_absolute() or ".." in relative.parts:
        message = "Transient shard source locator is unsafe."
        raise TransientShardContractError(message)
    path = (storage / relative).resolve()
    if not path.is_relative_to(storage) or not path.is_file() or path.is_symlink():
        message = f"Canonical transient Source is missing or unsafe: {path}."
        raise FileNotFoundError(message)
    identity.require_admitted_source_bytes(path, str(case.get("source_hdf5_sha256")))
    return path


def _field_order() -> dict[str, list[str]]:
    """Return the exact stored-case field ordering of one shard case payload."""
    return {
        "dynamic": [field.name for field in _CONTRACT.dynamic_state],
        "static": [field.name for field in _CONTRACT.static_spatial_conditioning],
        "scalars": [field.name for field in _CONTRACT.scalar_conditioning],
        "inlet_schedule": [field.name for field in _CONTRACT.inlet_schedule],
    }


def _case_payload(path: Path, case_index: int, case: Mapping[str, Any]) -> dict[str, Any]:
    """Materialize one complete canonical stored case as simple tensors and metadata."""
    with h5py.File(path, "r") as handle:
        stored = trajectory.read_stored_transient_case(handle, path, str(case["package_case_id"]))
    nodes = np.column_stack((stored.schedule.times_h, stored.schedule.values))
    full = {
        "states": torch.from_numpy(stored.states),
        "static": torch.from_numpy(stored.static),
        "exact_stop_state": (None if stored.exact_stop_state is None else torch.from_numpy(stored.exact_stop_state)),
    }
    return {
        "case_index": case_index,
        "case_record": dict(case),
        "field_order": _field_order(),
        **full,
        "views": {
            stride: {name: None if value is None else value.contiguous() for name, value in _strided_fields(full, stride).items()}
            for stride in grid_contract.stored_view_shapes((stored.states.shape[2], stored.states.shape[3]))
        },
        "state_time": torch.from_numpy(stored.state_time),
        "scalars": torch.from_numpy(stored.scalars),
        "T_amb": float(stored.T_amb),
        "schedule_nodes": torch.from_numpy(np.ascontiguousarray(nodes)),
        "exact_stop_time": stored.exact_stop_time,
    }


def _strided_fields(case_payload: Mapping[str, Any], stride: int) -> dict[str, torch.Tensor | None]:
    """Return every spatial field of one case on each ``stride``-th node of its full grid, sharing memory with it."""
    return {name: None if case_payload[name] is None else case_payload[name][..., ::stride, ::stride] for name in _SPATIAL_FIELDS}


def spatial_fields(case_payload: Mapping[str, Any], spatial_stride: int) -> Mapping[str, Any]:
    """
    Return ``states``, ``static`` and ``exact_stop_state`` of one shard case on every ``spatial_stride``-th node.

    A stored view is returned as it is, contiguous in the file; every other stride is cut out of the full grid.

    Raises
    ------
    ValueError
        If the stride does not tile the stored grid, so a physical boundary would be lost.

    """
    view = case_payload["views"].get(spatial_stride)
    if view is not None:
        return view
    rows, columns = case_payload["states"].shape[2:]
    grid_contract.resolve_spatial_view((int(rows), int(columns)), spatial_stride)
    return _strided_fields(case_payload, spatial_stride)


def stored_case_from_shard(case_payload: Mapping[str, Any], *, spatial_stride: int = 1) -> transient_contract.StoredTransientCase:
    """
    Return one shard case payload as a stored case in an endpoint-preserving spatial view.

    Parameters
    ----------
    case_payload : Mapping[str, Any]
        One case of a shard read by :func:`load_transient_shard_payload`.
    spatial_stride : int, optional
        Exact stride; states, static fields, and the exact-stop state are read by :func:`spatial_fields`.

    Returns
    -------
    StoredTransientCase
        Every regular state, its times, the Dataset's stored interval, the inlet schedule, and the exact stop.

    Raises
    ------
    ValueError
        If the stride does not tile the stored grid or the payload violates the stored-case contract.

    """
    fields = spatial_fields(case_payload, spatial_stride)
    record = case_payload["case_record"]
    nodes = case_payload["schedule_nodes"].numpy()
    exact_state = fields["exact_stop_state"]
    return transient_contract.StoredTransientCase(
        package_case_id=str(record["package_case_id"]),
        states=np.ascontiguousarray(fields["states"].numpy()),
        state_time=np.array(case_payload["state_time"].numpy(), dtype=np.float64),
        stored_interval_h=float(record["stored_interval_h"]),
        static=np.ascontiguousarray(fields["static"].numpy()),
        scalars=np.array(case_payload["scalars"].numpy(), dtype=np.float32),
        T_amb=float(case_payload["T_amb"]),
        schedule=domain.time_axis.PiecewiseLinearSchedule(nodes[:, 0], nodes[:, 1:]),
        exact_stop_time=case_payload["exact_stop_time"],
        exact_stop_state=None if exact_state is None else np.ascontiguousarray(exact_state.numpy()),
    )


def _planned_case_tensor_bytes(path: Path, case: Mapping[str, Any]) -> int:
    """Return exact output tensor bytes from bounded HDF5 shape metadata."""
    with h5py.File(path, "r") as handle:
        transient = trajectory.require_hdf5_dataset(handle, "transient/fields")
        static = trajectory.require_hdf5_dataset(handle, "static/fields")
        schedule = trajectory.require_hdf5_dataset(handle, "schedule/values")
        state_count = case["stored_state_count"]
        if (
            transient.ndim != _TRANSIENT_TENSOR_RANK
            or static.ndim != _STATIC_TENSOR_RANK
            or schedule.ndim != _SCHEDULE_TENSOR_RANK
            or schedule.shape[1] != len(_CONTRACT.inlet_schedule)
            or transient.shape[0] != state_count
            or transient.shape[2:] != static.shape[1:]
            or int(transient.shape[2]) * int(transient.shape[3]) < 1
        ):
            message = f"Transient shard source shapes disagree with its index or the stored-case contract: {path}."
            raise TransientShardContractError(message)
        full_grid = (int(transient.shape[2]), int(transient.shape[3]))
        # Every spatial field is stored on the full grid and on each coarser view.
        grid_values = sum(rows * columns for rows, columns in (full_grid, *grid_contract.stored_view_shapes(full_grid).values()))
        schedule_values = int(schedule.shape[0]) * int(schedule.shape[1])
    float32_bytes = 4
    float64_bytes = 8
    total = int(state_count) * len(_CONTRACT.dynamic_state) * grid_values * float32_bytes
    total += len(_CONTRACT.static_spatial_conditioning) * grid_values * float32_bytes
    total += len(_CONTRACT.scalar_conditioning) * float32_bytes
    total += int(state_count) * float64_bytes
    total += schedule_values * float64_bytes
    if case.get("irregular_stop_time") is not None:
        total += len(_CONTRACT.dynamic_state) * grid_values * float32_bytes
    return total


def _plan_case_groups(
    case_sizes: Sequence[int],
    *,
    target_shard_bytes: int,
) -> tuple[tuple[int, ...], ...]:
    """Group ordered whole cases with the existing soft byte target."""
    groups: list[tuple[int, ...]] = []
    current: list[int] = []
    current_bytes = 0
    for case_index, case_bytes in enumerate(case_sizes):
        if current and current_bytes + case_bytes > target_shard_bytes:
            groups.append(tuple(current))
            current = []
            current_bytes = 0
        current.append(case_index)
        current_bytes += case_bytes
    if current:
        groups.append(tuple(current))
    return tuple(groups)


def write_transient_shards(
    directory: Path,
    index: Mapping[str, Any],
    *,
    storage_root: Path | str | None = None,
    target_shard_bytes: int = DEFAULT_TRANSIENT_PT_SHARD_BYTES,
) -> str:
    """Pack the PT shards of one staged transient Dataset folder, one bounded whole-case shard at a time.

    Parameters
    ----------
    directory : Path
        Staged Dataset folder that receives the shard folder.
    index : Mapping[str, Any]
        Case index of the Dataset; it locates the Source HDF5 files and fixes the case order.
    storage_root : Path | str | None, optional
        Storage root of the canonical Source HDF5 files that the index locates.
    target_shard_bytes : int, optional
        Soft byte target for whole-case packing.

    Returns
    -------
    str
        SHA-256 of the shard receipt, which the manifest binds as its derived payload digest.

    Raises
    ------
    ValueError
        If a Source changed after its admission or violates the stored-case contract.

    Notes
    -----
    The Dataset publisher holds the build lock and moves the folder, shards and manifest included, into place in one
    atomic step, so shards are never visible without their Dataset and never replaced afterwards.

    """
    storage = common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
    cases = index["cases"]
    source_paths = [_resolve_source(storage, case) for case in cases]
    case_sizes = [_planned_case_tensor_bytes(path, case) for path, case in zip(source_paths, cases, strict=True)]
    shard_directory = directory / TRANSIENT_PT_SHARD_DIRECTORY
    shard_directory.mkdir()
    shards: list[dict[str, Any]] = []
    locator: dict[str, dict[str, int]] = {}
    for shard_index, group in enumerate(_plan_case_groups(case_sizes, target_shard_bytes=target_shard_bytes)):
        path = shard_directory / f"shard_{shard_index:05d}.pt"
        common.serialization.atomic_torch_save(
            {"cases": [_case_payload(source_paths[case_index], case_index, cases[case_index]) for case_index in group]}, path
        )
        # Moving the staged folder into place keeps size and modification time, which readers admit the shard by.
        written = path.stat()
        record = {"filename": path.name, "sha256": common.serialization.file_sha256(path)}
        shards.append({**record, "size": written.st_size, "modified_ns": written.st_mtime_ns})
        for case_position, case_index in enumerate(group):
            locator[str(cases[case_index]["package_case_id"])] = {"shard_index": shard_index, "case_position": case_position}
    receipt_path = shard_directory / TRANSIENT_PT_RECEIPT_FILENAME
    common.serialization.atomic_write_json(
        receipt_path,
        {
            "schema_kind": TRANSIENT_PT_RECEIPT_SCHEMA_KIND,
            "index_digest": index["index_digest"],
            "case_locator": locator,
            "shards": shards,
        },
    )
    return common.serialization.file_sha256(receipt_path)


def load_transient_shard_receipt(dataset_id: str, *, storage_root: Path | str | None = None) -> dict[str, Any]:
    """
    Read the shard receipt of one Dataset from the bytes its manifest binds.

    Raises
    ------
    FileNotFoundError
        If the Dataset or its receipt is missing.
    TransientShardContractError
        If the receipt bytes differ from the manifest's derived payload digest, or the receipt has another schema.

    """
    manifest = package_manifest.load_package_manifest_evidence(_TASK, dataset_id, storage_root=storage_root)
    path = transient_shard_directory(dataset_id, storage_root=storage_root) / TRANSIENT_PT_RECEIPT_FILENAME
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["derived_payload_sha256"]:
        message = f"Transient PT shard receipt is not the receipt its Dataset manifest binds: {path}."
        raise TransientShardContractError(message)
    receipt = json.loads(raw)
    if receipt.get("schema_kind") != TRANSIENT_PT_RECEIPT_SCHEMA_KIND:
        message = (
            f"Transient PT shard receipt {path} has schema {receipt.get('schema_kind')!r}, not {TRANSIENT_PT_RECEIPT_SCHEMA_KIND!r}; "
            f"{transient_contract.REPUBLISH_GUIDANCE}"
        )
        raise TransientShardContractError(message)
    return receipt


@cache
def _file_matches(path: Path, _stat: tuple[int, int], expected_sha256: str) -> bool:
    """Hash one file once per process for its current size and modification time."""
    return common.serialization.file_sha256(path) == expected_sha256


def load_transient_shard_payload(
    dataset_id: str,
    shard_index: int,
    *,
    storage_root: Path | str | None = None,
    receipt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Load one memory-mapped shard that is the file the receipt records.

    Size and modification time of the receipt admit the shard without reading it; a shard that was copied without its
    time or touched is hashed once per process against the recorded digest instead.

    Parameters
    ----------
    dataset_id : str
        Dataset whose shard is loaded.
    shard_index : int
        Position of the shard in the receipt.
    storage_root : Path | str | None, optional
        Storage root of the Dataset.
    receipt : Mapping[str, Any] | None, optional
        Receipt of this Dataset read by :func:`load_transient_shard_receipt`; read here when omitted.

    Returns
    -------
    dict[str, Any]
        The shard payload; :func:`stored_case_from_shard` reads its ``cases``.

    Raises
    ------
    TransientShardContractError
        If size or modification time differ from the receipt and the bytes do not hash to its digest.
    FileNotFoundError
        If the shard file is missing.

    """
    if receipt is None:
        receipt = load_transient_shard_receipt(dataset_id, storage_root=storage_root)
    record = receipt["shards"][shard_index]
    path = transient_shard_directory(dataset_id, storage_root=storage_root) / record["filename"]
    status = path.stat()
    observed = (status.st_size, status.st_mtime_ns)
    if observed != (record["size"], record["modified_ns"]) and not _file_matches(path, observed, record["sha256"]):
        message = f"Transient PT shard changed after immutable publication: {path}."
        raise TransientShardContractError(message)
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
