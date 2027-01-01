"""Construct storage-neutral transient training loaders at the run's model steps from published packages.

Responsibilities:
  - Resolve the Dataset-owned case roles, the run's Train subset and the declared material-OOD and parameter-OOD cases
    before expanding items
  - Build the run split through the shared split builder, with the step-independent transient item expansion as its
    task extension
  - Refuse an Evaluation Dataset on another coordinate grid or spatial view than Train
  - Obtain Train scaling from the selected Train stored cases through the shared scaling service
  - Build the unit-sampled training DataLoader over every model step and the deterministically batched validation
    DataLoader of zero-offset trajectories; ID-test and OOD stay split membership and get no loader, since only the
    separate artifact step evaluates them

Design principles:
  - Complete case roles are selected before pairs, chains or rollout windows expand
  - Split and scaling identities are step-independent; the run binds its model steps
  - Material-OOD Datasets open as stored-case views without steps, so their stored clock never gates the run's steps
  - Scaling reads each selected Train case once, whatever the steps and sampling, through the shared identity-bound
    cache or a restored run artifact
  - The scaling cache is keyed by the identity and the run's recorded model digest; the artifact identity stays data-only
  - Every role reads the Dataset's PT shards, so membership and samples do not depend on a storage choice

This module does NOT:
  - Read HDF5 directly or create an alternative transient storage runtime
  - Define split or scaling artifact schemas
  - Choose transient tensor channels, losses, model steps, or training stages
  - Publish run-owned split or scaling artifacts
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import torch

from src.datasets import packages
from src.datasets.contracts import dataset_contracts_grid as grid_contract
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_partition as partition_contract
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.datasets.preprocessing import dataset_preprocessing_normalization as normalization
from src.datasets.preprocessing import dataset_preprocessing_scaling as train_scaling
from src.datasets.preprocessing import dataset_preprocessing_splits as splits
from src.datasets.runtime import dataset_runtime_factory as factory
from src.datasets.runtime import dataset_runtime_transient as transient
from src.datasets.runtime import dataset_runtime_units as units
from src.learning.transient import learning_transient_scaling as scaling
from src.learning.transient.learning_transient_contracts import TransientTensorizerSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from torch.utils.data import DataLoader

_TASK: Final = "transient_drying"


@dataclass(frozen=True, slots=True)
class TransientTrainingLoaders:
    """Return loaders and immutable evidence for one transient training run."""

    train: DataLoader[Any]
    evaluation: DataLoader[Any]
    scaling: normalization.TrainScaling
    scaling_artifact: dict[str, Any]
    split: dict[str, Any]
    spatial_view: dict[str, int]


def _emit_startup(
    callback: train_scaling.StartupCallback | None,
    event: str,
    **values: Any,
) -> None:
    """Forward one bounded semantic startup event to its presentation owner."""
    if callback is not None:
        callback(event, values)


def _spatial_view_evidence(
    dataset: transient.TransientPhysicalDataset,
) -> dict[str, int]:
    """Return the exact canonical and configured effective spatial view."""
    return dataset.spatial_representation().view_evidence()


def _worker_initializer(base_seed: int) -> Callable[[int], None]:
    """Create deterministic Python, NumPy, and Torch worker initialization."""

    def initialize(worker_id: int) -> None:
        worker_seed = base_seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed % (2**32))  # noqa: NPY002 -- worker process RNG
        torch.manual_seed(worker_seed)

    return initialize


def _binding(dataset: transient.TransientPhysicalDataset) -> identity.ManifestBinding:
    """Return the manifest binding the factory attached to a transient runtime."""
    return cast("identity.ManifestBinding", dataset.manifest_binding)


def _split_identity(dataset: transient.TransientPhysicalDataset) -> dict[str, Any]:
    """Return the persisted split identity of one transient runtime."""
    return splits.split_dataset_identity(_binding(dataset), dataset.payload_identity)


def _loader(
    dataset: transient.TransientPhysicalDataset,
    settings: factory.LoaderSettings,
    *,
    sampler: units.UnitSampler | None,
    loader_seed: int,
    worker_seed: int,
) -> DataLoader[Any]:
    """Build one deterministic loader: the ``sampler``'s training microbatches, or without one evaluation batches of whole trajectories."""
    configured = factory.LoaderSettings(
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
        pin_memory=settings.pin_memory,
        persistent_workers=settings.persistent_workers if settings.num_workers else False,
    )
    arguments: dict[str, Any] = {"generator": torch.Generator().manual_seed(loader_seed), "worker_init_fn": _worker_initializer(worker_seed)}
    if sampler is not None:
        if sampler.unit_kind == "trajectory":
            arguments["collate_fn"] = transient.collate_trajectories
        return factory.make_data_loader(dataset, configured, batches=sampler, **arguments)
    # Whole trajectories end at their own drying stop. Batches of one model step, longest first, pad the least and need the most memory first.
    keys = dataset.item_unit_keys()
    longest_first = sorted(range(len(keys)), key=lambda item: -keys[item][1])
    batches = units.group_batches(longest_first, [step for step, _ in keys], configured.batch_size)
    return factory.make_data_loader(dataset, configured, batches=batches, collate_fn=transient.collate_trajectories, **arguments)


def _unit_sampler(
    dataset: transient.TransientPhysicalDataset,
    *,
    units_per_update: int,
    memory_batch: int,
    seed: int,
    mirror: bool = False,
    grid: int = 1,
    coarse_shares: Mapping[int, float] | None = None,
    time_step_shares: Mapping[float, float] | None = None,
) -> units.UnitSampler:
    """Return the resumable sampler over the Train items, counted in transitions, or in whole chains for trajectory sampling."""
    # The adapter reads each unit's step from its key.
    keys = dataset.item_unit_keys()
    return units.UnitSampler(
        unit_kind="trajectory" if dataset.sampling.mode == "trajectory" else "transition",
        cases=dataset.item_case_indices(),
        keys=keys,
        transitions=[transitions for _, transitions in keys],
        units_per_update=units_per_update,
        memory_batch=memory_batch,
        seed=seed,
        mirror=mirror,
        grid=grid,
        coarse_shares=coarse_shares,
        time_step_shares=time_step_shares,
    )


def _fit_state(
    dataset: transient.TransientPhysicalDataset,
    *,
    scaling_identity: Mapping[str, Any],
    startup_callback: train_scaling.StartupCallback | None,
) -> dict[str, Any]:
    """Fit the transient scaling state once from each selected Train stored case, with bounded shard progress."""
    if not isinstance(dataset, transient.TransientPTShardDataset):
        msg = "Transient scaling is fitted from the Dataset's PT shards only."
        raise TypeError(msg)
    cases = dataset.iter_stored_cases(
        progress_callback=lambda processed, total: _emit_startup(
            startup_callback,
            "scaler_fit_progress",
            shards_processed=processed,
            shards_total=total,
        )
    )
    return scaling.fit_transient_scaling(
        cases,
        preprocessing=scaling_identity["preprocessing"],
        dataset_identity=scaling_identity["dataset"],
        train_membership_digest=scaling_identity["train_membership_digest"],
        horizon=dataset.configured_regular_horizon,
    ).state_dict()


def create_transient_training_loaders(
    *,
    train_dataset_id: str,
    material_ood_dataset_ids: Sequence[str],
    train_subset: int | None,
    tensorizer: TransientTensorizerSpec,
    train_sampling: transient_contract.TransientSamplingSpec,
    loader_settings: factory.LoaderSettings,
    units_per_update: int,
    memory_batch: int,
    model_sha256: str,
    time_steps_h: tuple[float, ...],
    mirror: bool = False,
    coarse_shares: Mapping[int, float] | None = None,
    time_step_shares: Mapping[float, float] | None = None,
    storage_root: str | None = None,
    spatial_stride: int = 1,
    loader_seed: int | None = None,
    worker_seed: int | None = None,
    saved_split: Mapping[str, Any] | None = None,
    scaling_artifact: Mapping[str, Any] | None = None,
    startup_callback: train_scaling.StartupCallback | None = None,
    split_persist_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> TransientTrainingLoaders:
    """
    Create experiment-role loaders and exact reusable Train-only scaling evidence.

    The Train, validation, confirmation and ID-test roles use immutable Dataset cases before
    their items are expanded; Train is the whole Train role or, with ``train_subset`` N, the first N Train cases
    per ID material, and scaling fits on exactly those stored cases, once each and independent of the steps. The split's
    validation role is the choosing half of the Dataset's validation cases (``partition_contract.validation_halves``);
    the validation loader reads its first cases per material alone (``partition_contract.checkpoint_cases``).
    Train items follow ``train_sampling`` at every step of ``time_steps_h`` (ascending hours, each a whole
    multiple of the Dataset's stored interval) along every offset chain, and a
    :class:`~src.datasets.runtime.dataset_runtime_units.UnitSampler` groups them
    into updates of at least ``units_per_update`` units and memory microbatches of ``memory_batch`` items with one count of
    model calls, whole trajectories with one step; ``loader_settings.batch_size`` is the evaluation batch.
    With ``mirror`` (``data.mirror``) that sampler also marks half of the drawn Train units for a left-right
    reflection, which the training adapter applies; no other loader and not the scaling fit sees it.
    With ``coarse_shares`` (``data.coarse_shares`` by stride) it also draws the units the Train loader reads on
    coarser grids; every other loader and the scaling fit keep the ``spatial_stride`` view.
    With ``time_step_shares`` (``data.time_step_shares`` by step) it draws anew each epoch which Train items take part, so
    every step gets its share of the supervised transitions; validation and the scaling fit keep every step and case.
    Validation items are the zero-offset whole trajectories (``transient_contract.EVALUATION_SAMPLING``)
    of those cases at every step, so checkpoint selection does not depend on the training
    sample shape. Confirmation, ID-test, material-OOD and parameter-OOD cases enter only the split; no loader of them
    is built, and a material-OOD Dataset opens as a stored-case view without steps, only for its split
    identity and grid view. A saved split is replayed
    only when it equals the rebuilt one. A restored scaling artifact or a cache hit under the same
    scaling identity and ``model_sha256`` (the run's recorded model
    implementation digest, which binds the cache key and not the artifact
    identity) avoids recomputing identical Train-only statistics.
    """
    if not isinstance(tensorizer, TransientTensorizerSpec):
        message = "tensorizer must be a TransientTensorizerSpec."
        raise TypeError(message)
    if not isinstance(train_sampling, transient_contract.TransientSamplingSpec):
        message = "train_sampling must be a TransientSamplingSpec."
        raise TypeError(message)
    resolved_spatial_stride = grid_contract.validate_spatial_stride(spatial_stride)
    resolved_loader_seed = 9 if loader_seed is None else loader_seed
    resolved_worker_seed = resolved_loader_seed if worker_seed is None else worker_seed
    if isinstance(resolved_loader_seed, bool) or not isinstance(resolved_loader_seed, int):
        message = "loader_seed must be an integer."
        raise TypeError(message)
    if isinstance(resolved_worker_seed, bool) or not isinstance(resolved_worker_seed, int):
        message = "worker_seed must be an integer."
        raise TypeError(message)

    def dataset_for(
        dataset_id: str,
        sampling: transient_contract.TransientSamplingSpec,
        steps: tuple[float, ...] | None,
        *,
        chain_view: transient.ChainView = "every_offset",
        case_ids: Sequence[str] | None = None,
    ) -> transient.TransientPhysicalDataset:
        request = factory.DatasetRequest(
            dataset_id=dataset_id,
            dataset_view=_TASK,
            case_ids=None if case_ids is None else tuple(case_ids),
            transient_sampling=sampling,
            storage_root=storage_root,
            spatial_stride=resolved_spatial_stride,
            time_steps_h=steps,
            chain_view=chain_view,
        )
        value = factory.create_dataset(request)
        if not isinstance(value, transient.TransientPhysicalDataset):
            msg = "Transient Dataset factory returned a non-transient Dataset."
            raise TypeError(msg)
        return value

    # Opened without steps for its identity and roles alone.
    full_training_dataset = dataset_for(train_dataset_id, train_sampling, None)
    binding = _binding(full_training_dataset)
    fixed = partition_contract.validate_training_partition(
        binding.case_partition,
        dataset_id=train_dataset_id,
        case_ids=binding.case_ids,
        material_by_case=binding.materials,
        design_kind_by_case=binding.design_kinds,
    )
    train_cases = partition_contract.train_subset_cases(fixed, material_by_case=binding.materials, train_subset=train_subset)
    train_dataset = dataset_for(train_dataset_id, train_sampling, time_steps_h, case_ids=train_cases)
    evaluation_dataset = dataset_for(
        train_dataset_id,
        transient_contract.EVALUATION_SAMPLING,
        time_steps_h,
        chain_view="zero_offset",
        case_ids=partition_contract.checkpoint_cases(fixed, material_by_case=binding.materials),
    )
    material_ood_ids = tuple(material_ood_dataset_ids)
    assignments = packages.declared_evaluation_assignments(_TASK, train_dataset_id, material_ood_ids, storage_root=storage_root)
    # Material-OOD Datasets give assignment, leakage, split, and grid evidence only, so their stored clock never gates the
    # run's steps; artifact evaluation admits their trajectories at its evaluated step.
    loaded = {dataset_id: dataset_for(dataset_id, transient_contract.EVALUATION_SAMPLING, None) for dataset_id in material_ood_ids}
    identity.require_train_grid(binding, [_binding(source) for source in loaded.values()])
    loaded[train_dataset_id] = full_training_dataset
    declared_parts = {
        role: [
            (source, partition_contract.evaluation_cases(cast("Mapping[str, Any]", _binding(source).case_partition), role))
            for source in (loaded[assignment["dataset_id"]] for assignment in assignments[role])
        ]
        for role in splits.OOD_SPLIT_ROLES
    }
    splits.reject_role_leakage(
        binding, fixed, {role: [(_binding(source), case_ids) for source, case_ids in declared_parts[role]] for role in splits.OOD_SPLIT_ROLES}
    )

    spatial_view = _spatial_view_evidence(train_dataset)
    view_datasets = (
        ("validation", evaluation_dataset),
        # Material-OOD stored-case views give their split identity and grid view, never loaders.
        *((f"material-OOD source {dataset_id}", source) for dataset_id, source in loaded.items() if dataset_id != train_dataset_id),
    )
    for label, dataset in view_datasets:
        if _spatial_view_evidence(dataset) != spatial_view:
            message = f"Transient {label} Dataset does not share the Train spatial view."
            raise ValueError(message)

    rebuilt = splits.build_split(
        task=_TASK,
        train_dataset=_split_identity(full_training_dataset),
        case_partition=fixed,
        train_subset=train_subset,
        material_by_case=binding.materials,
        ood_parts={
            role: [
                (_split_identity(source), case_ids, assignment)
                for (source, case_ids), assignment in zip(declared_parts[role], assignments[role], strict=True)
            ]
            for role in splits.OOD_SPLIT_ROLES
        },
        extension={
            "tensorizer": tensorizer.selection_dict(),
            "sampling": train_sampling.as_dict(),
            "evaluation_sampling": transient_contract.EVALUATION_SAMPLING.as_dict(),
            "spatial_view": spatial_view,
        },
    )
    split = splits.resolve_split(rebuilt, saved_split)
    _emit_startup(
        startup_callback,
        "dataset_resolved",
        **splits.resolved_event(split, items=len(train_dataset), grid=(spatial_view["effective_ny"], spatial_view["effective_nx"])),
        short_cases={"Train": train_dataset.short_cases, "validation": evaluation_dataset.short_cases},
    )
    split_payload = split.as_payload()
    if saved_split is None and split_persist_callback is not None:
        split_persist_callback(split_payload)

    scaling_identity = train_scaling.scaling_identity(
        split, normalization.preprocessing_spec(_TASK, spatial_view=spatial_view, tensorizer=tensorizer.as_dict())
    )
    envelope = train_scaling.fit_or_load_scaling(
        scaling_identity,
        model_sha256=model_sha256,
        fit=lambda: _fit_state(train_dataset, scaling_identity=scaling_identity, startup_callback=startup_callback),
        storage_root=storage_root,
        restored=scaling_artifact,
        startup_callback=startup_callback,
    )

    loader_started = time.perf_counter()
    sampler = _unit_sampler(
        train_dataset,
        units_per_update=units_per_update,
        memory_batch=memory_batch,
        seed=resolved_loader_seed,
        mirror=mirror,
        grid=resolved_spatial_stride,
        coarse_shares=coarse_shares,
        time_step_shares=time_step_shares,
    )
    train_loader = _loader(train_dataset, loader_settings, sampler=sampler, loader_seed=resolved_worker_seed, worker_seed=resolved_worker_seed)
    evaluation_loader = _loader(
        evaluation_dataset, loader_settings, sampler=None, loader_seed=resolved_loader_seed + 1, worker_seed=resolved_worker_seed + 1
    )
    _emit_startup(startup_callback, "dataloader_ready", workers=loader_settings.num_workers, seconds=time.perf_counter() - loader_started)
    return TransientTrainingLoaders(
        train=train_loader,
        evaluation=evaluation_loader,
        scaling=normalization.TrainScaling.from_state_dict(envelope["state"]),
        scaling_artifact=envelope,
        split=split_payload,
        spatial_view=copy.deepcopy(spatial_view),
    )
