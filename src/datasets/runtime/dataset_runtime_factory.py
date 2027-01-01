"""Resolve package requests and orchestrate generic Dataset runtime loading.

Responsibilities:
  - Validate package-view, exact-case, transient model-step, and DataLoader requests
  - Dispatch steady and transient packages to their responsible runtimes
  - Bind every runtime to its admitted manifest (digest, ordered cases, fixed partition) the same way for both tasks
  - Open the canonical source HDF5 files of a transient package for whole stored-case reads
  - Construct DataLoaders with safe worker and collation settings, from a sampler or fixed batches, with the
    caller's own collation where its batches need one
  - Read the sampled Train batches ahead in one background thread

Design principles:
  - View runtimes own their data contracts and selection behavior
  - Transient Dataset views always read the Dataset's PT shards, model-facing at the requested model steps or
    step-independent for stored cases; a missing shard payload is an error
  - Package identity and ordering remain independent of DataLoader behavior
  - Worker-only options are passed only when worker processes exist
  - Reading ahead uses a thread, because items that travel between processes cost more than loading them; the sampler has
    fixed its batches before the thread starts and never sees how far it read

This module does NOT:
  - Implement steady or transient Dataset storage access
  - Fit normalization, choose experiment splits, or train models
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from torch.utils.data import DataLoader, Dataset, Sampler, default_collate

from src import common
from src.datasets.contracts import dataset_contracts_grid as grid_contract
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.datasets.contracts import dataset_contracts_views as views
from src.datasets.packages import dataset_packages_manifest as package_manifest
from src.datasets.packages import dataset_packages_transient_shards as transient_shards

from . import dataset_runtime_steady as steady
from . import dataset_runtime_transient as transient

if TYPE_CHECKING:
    from pathlib import Path

    import torch

# Batches a sampled loader holds or loads beyond the one the consumer works on; whole trajectories make a batch large in memory.
_READ_AHEAD_BATCHES: Final = 2


@dataclass(frozen=True, slots=True)
class DatasetRequest:
    """
    Select one immutable package view and optional exact case membership.

    A transient request always names its sampling; ``time_steps_h`` (model steps in hours,
    ascending) makes it model-facing, without steps the view reads stored cases only, and
    ``chain_view`` ``"zero_offset"`` keeps only the whole trajectory starting at ``t = 0`` of
    every step (validation and evaluation).
    """

    dataset_id: str
    dataset_view: views.DatasetViewId
    case_ids: tuple[str, ...] | None = None
    transient_sampling: transient_contract.TransientSamplingSpec | None = None
    storage_root: Path | str | None = None
    spatial_stride: int = 1
    time_steps_h: tuple[float, ...] | None = None
    chain_view: transient.ChainView = "every_offset"

    def __post_init__(self) -> None:
        """Reject malformed view, source-case, or runtime requests."""
        common.paths.validate_logical_name(self.dataset_id, label="dataset_id")
        views.get_view(self.dataset_view)
        grid_contract.validate_spatial_stride(self.spatial_stride)
        if self.dataset_view == "transient_drying":
            transient.validate_view(self.transient_sampling, self.time_steps_h, self.chain_view)
        elif self.transient_sampling is not None or self.time_steps_h is not None or self.chain_view != "every_offset":
            message = "Steady-flow Dataset requests cannot include transient_sampling, time_steps_h, or a chain view."
            raise ValueError(message)
        if self.case_ids is not None and (
            not isinstance(self.case_ids, tuple)
            or not self.case_ids
            or any(not isinstance(case_id, str) or not case_id for case_id in self.case_ids)
            or len(self.case_ids) != len(set(self.case_ids))
        ):
            message = "Dataset case_ids must be an ordered unique non-empty tuple."
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class LoaderSettings:
    """Validate the common DataLoader surface."""

    batch_size: int = 1
    num_workers: int = 0
    pin_memory: bool = False
    persistent_workers: bool = False
    shuffle: bool = False

    def __post_init__(self) -> None:
        """Reject invalid or worker-inapplicable runtime settings."""
        for label, value, minimum in (
            ("batch_size", self.batch_size, 1),
            ("num_workers", self.num_workers, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                message = f"{label} must be an integer >= {minimum}."
                raise ValueError(message)
        if not all(isinstance(value, bool) for value in (self.pin_memory, self.persistent_workers, self.shuffle)):
            message = "pin_memory, persistent_workers, and shuffle must be boolean."
            raise TypeError(message)
        if self.num_workers == 0 and self.persistent_workers:
            message = "persistent_workers requires num_workers > 0."
            raise ValueError(message)


def _payload_path(manifest: Mapping[str, Any], *, storage_root: Path | str | None) -> Path:
    """Resolve a manifest-bound payload under the dataset lifecycle root."""
    return common.paths.resolve_dataset_path(
        manifest["dataset_view"], str(manifest["dataset_id"]), dataset_root=common.paths.get_datasets_root(storage_root=storage_root)
    )


def _open_transient(
    dataset_class: type[transient.TransientPhysicalDataset],
    request: DatasetRequest,
    manifest: Mapping[str, Any],
) -> transient.TransientPhysicalDataset:
    """Open one transient runtime of ``dataset_class`` on the requested cases and bind it to its package manifest."""
    sampling = request.transient_sampling
    if request.dataset_view != "transient_drying" or sampling is None:
        message = "A transient runtime requires a transient_drying request with an explicit transient_sampling."
        raise ValueError(message)
    dataset = dataset_class(
        _payload_path(manifest, storage_root=request.storage_root),
        sampling=sampling,
        time_steps_h=request.time_steps_h,
        chain_view=request.chain_view,
        source_root=request.storage_root,
        spatial_stride=request.spatial_stride,
        case_ids=request.case_ids,
    )
    try:
        package_manifest.validate_transient_payload_identity(manifest, dataset.payload)
    except BaseException:
        dataset.close()
        raise
    dataset.manifest_binding = identity.manifest_binding(manifest)
    return dataset


def create_dataset(request: DatasetRequest) -> Dataset[steady.SteadyFlowItem] | transient.TransientPhysicalDataset:
    """Resolve, validate, and select one package-backed runtime dataset.

    A transient Dataset is read from its PT shards only, and missing shards raise ``FileNotFoundError``:
    with ``time_steps_h`` the view is model-facing; without steps it reads stored cases only (split,
    grid, and scaling evidence) and refuses items.
    """
    manifest = package_manifest.load_package_manifest(request.dataset_view, request.dataset_id, storage_root=request.storage_root)
    if request.dataset_view == "steady_flow":
        return steady.select_dataset(
            steady.create_dataset(_payload_path(manifest, storage_root=request.storage_root), spatial_stride=request.spatial_stride),
            manifest,
            case_ids=request.case_ids,
        )
    if not transient_shards.transient_shard_directory(request.dataset_id, storage_root=request.storage_root).exists():
        message = f"Transient Dataset {request.dataset_id!r} has no PT shards although they are published with it; the folder is damaged."
        raise FileNotFoundError(message)
    return _open_transient(transient.TransientPTShardDataset, request, manifest)


def create_hdf5_source_dataset(request: DatasetRequest) -> transient.TransientPhysicalDataset:
    """Open a transient package's canonical source HDF5 files for stored-case reads (EDA, physics diagnostics); items need ``time_steps_h``."""
    manifest = package_manifest.load_package_manifest(request.dataset_view, request.dataset_id, storage_root=request.storage_root)
    return _open_transient(transient.TransientPhysicalDataset, request, manifest)


def _collate_steady_metadata(values: Sequence[Any]) -> Any:
    """Collate nested steady metadata while preserving explicit absent values."""
    try:
        return default_collate(list(values))
    except (TypeError, RuntimeError):
        pass
    if values and all(isinstance(value, Mapping) for value in values):
        mappings = [cast("Mapping[str, Any]", value) for value in values]
        keys = tuple(mappings[0])
        if all(tuple(value) == keys for value in mappings[1:]):
            return {key: _collate_steady_metadata([value[key] for value in mappings]) for key in keys}
    if values and all(isinstance(value, Sequence) and not isinstance(value, str | bytes) for value in values):
        sequences = [cast("Sequence[Any]", value) for value in values]
        lengths = {len(value) for value in sequences}
        if len(lengths) == 1:
            return [_collate_steady_metadata([value[index] for value in sequences]) for index in range(len(sequences[0]))]
    return deepcopy(list(values))


def _collate_runtime_batch(batch: list[Any]) -> Any:
    """Use default collation, with a narrow fallback for rich steady metadata.

    The fallback admits mappings that share one key set including ``meta`` (training
    items, and evaluation items that also carry their split indices): ``meta`` keeps
    absent values through steady-metadata collation, every other key collates normally.
    """
    try:
        return default_collate(batch)
    except (TypeError, RuntimeError):
        if not batch or not all(isinstance(item, Mapping) and "meta" in item for item in batch):
            raise
        items = [cast("Mapping[str, Any]", item) for item in batch]
        keys = tuple(items[0])
        if any(tuple(item) != keys for item in items[1:]):
            raise
        return {
            key: _collate_steady_metadata([item[key] for item in items]) if key == "meta" else default_collate([item[key] for item in items])
            for key in keys
        }


def _read_ahead(batches: Iterator[Any]) -> Iterator[Any]:
    """Yield ``batches`` in order while one thread loads the next ones; an error is raised at its batch, and closing ends the thread."""
    end = object()
    reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="read-ahead")
    try:
        waiting = deque(reader.submit(next, batches, end) for _ in range(_READ_AHEAD_BATCHES))
        while (batch := waiting.popleft().result()) is not end:
            waiting.append(reader.submit(next, batches, end))
            yield batch
    finally:
        reader.shutdown(cancel_futures=True)


class _ReadAheadLoader(DataLoader[Any]):
    """Load the batches of a sampler in one background thread, a few ahead of the consumer."""

    def __iter__(self) -> Any:
        """Fix the batch order here, in the caller's thread, and load it in the background."""
        return _read_ahead(super().__iter__())


def make_data_loader(
    dataset: Dataset[Any],
    settings: LoaderSettings,
    *,
    sampler: Sampler[Any] | None = None,
    batches: Sequence[Sequence[int]] | Sampler[list[int]] | None = None,
    generator: torch.Generator | None = None,
    worker_init_fn: Any | None = None,
    collate_fn: Callable[[list[Any]], Any] = _collate_runtime_batch,
) -> DataLoader[Any]:
    """
    Construct one DataLoader while enforcing sampler/shuffle ownership; ``batches`` fixes every batch or samples them.

    Sampled batches are the Train microbatches: their loader reads a few of them ahead in a background thread.
    """
    if sampler is not None and settings.shuffle:
        message = "DataLoader shuffle and an explicit sampler are mutually exclusive."
        raise ValueError(message)
    if batches is not None and (sampler is not None or settings.shuffle):
        message = "Explicit batches exclude a sampler and shuffling."
        raise ValueError(message)
    arguments: dict[str, Any] = {
        "dataset": dataset,
        "num_workers": settings.num_workers,
        "pin_memory": settings.pin_memory,
        "collate_fn": collate_fn,
    }
    if batches is None:
        arguments.update(
            {
                "batch_size": settings.batch_size,
                "shuffle": settings.shuffle if sampler is None else False,
                "sampler": sampler,
            }
        )
    else:
        arguments["batch_sampler"] = batches if isinstance(batches, Sampler) else [list(batch) for batch in batches]
    if generator is not None:
        arguments["generator"] = generator
    if worker_init_fn is not None:
        arguments["worker_init_fn"] = worker_init_fn
    if settings.num_workers > 0:
        arguments["persistent_workers"] = settings.persistent_workers
    return (_ReadAheadLoader if isinstance(batches, Sampler) else DataLoader)(**arguments)
