"""Publish immutable Dataset selections from exact admitted source cases.

Responsibilities:
  - Build steady tensor payloads or transient case indexes and stored-case PT shards from prepared plans
  - Bind content-derived Dataset identities to complete source provenance
  - Publish or reuse exact immutable payload and manifest pairs under writer locks
  - Keep identical content from being published under a second name

Design principles:
  - Source admission and compatibility remain owned by package planning
  - Immutable publication rejects conflicting content instead of overwriting it
  - The manifest is checked once, before it is written; the publishing process reads nothing back
  - Reuse admits the existing payload by its bytes, for the transient view every PT shard by its receipt as well; a
    damaged publication is refused, never rebuilt in place
  - One staged folder holds manifest and complete payload; one rename publishes it, a failure publishes nothing
  - The shared identity registry binds a content digest to its one Dataset directory

This module does NOT:
  - Assign Train, validation, test or OOD membership
  - Fit preprocessing or generate new physical Source cases
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import torch

from src import common, domain
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_partition as partition_contract
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.datasets.contracts import dataset_contracts_views as views

from . import dataset_packages_generated_batch as generated
from . import dataset_packages_manifest as package_manifest
from . import dataset_packages_planning as planning
from . import dataset_packages_reproduction as reproduction
from . import dataset_packages_trajectory as trajectory
from . import dataset_packages_transient_shards as transient_shards

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_REGISTRY_KIND: Final = "dataset"


def _channel_contract(dataset_view: str) -> dict[str, Any]:
    if dataset_view == "transient_drying":
        return transient_contract.transient_contract_payload()
    task = domain.tasks.registry.get_task("steady_flow")
    return {
        "input": [field.as_dict() for field in task.inputs],
        "target": [field.as_dict() for field in task.outputs],
        "tensor_layout": list(task.tensor_layout),
    }


def _provenance(
    prepared: planning.PreparedPackage,
    *,
    producer_evidence: Mapping[str, Any],
    material_roles: Mapping[str, str] | None,
    plan_invocation: list[str] | None,
) -> dict[str, Any]:
    request = prepared.request
    view = views.get_view(request["dataset_view"])
    materials = list(dict.fromkeys(case["source"]["material_family"] for case in prepared.source_case_identities))
    case_partition = None
    if material_roles is not None:
        case_partition = partition_contract.build_fixed_partition(
            [entry["package_case_id"] for entry in prepared.source_case_identities],
            material_by_case={entry["package_case_id"]: entry["source"]["material_family"] for entry in prepared.source_case_identities},
            design_kind_by_case={entry["package_case_id"]: entry["design"]["design_kind"] for entry in prepared.source_case_identities},
            material_roles=material_roles,
        )
    return {
        "schema_kind": identity.DATASET_PACKAGE_SCHEMA_KIND,
        "dataset_name": request["dataset_name"],
        "dataset_view": view.id,
        "registered_task_id": view.registered_task_id,
        "source_task": request["source_task"],
        "materials": materials,
        "channel_contract": _channel_contract(view.id),
        "channel_contract_digest": view.contract_digest,
        "selection": request["selection"],
        "case_partition": case_partition,
        "plan_invocation": plan_invocation,
        "grid": prepared.grid,
        "source_case_identities": list(prepared.source_case_identities),
        "source_outcomes": list(prepared.source_outcomes),
        "builder_identity": {
            **identity.dataset_conversion_contract_identity(view.id),
            "implementation_sha256": reproduction.conversion_implementation_sha256(view.id),
        },
        "producer_evidence": dict(producer_evidence),
    }


def _build_steady_payload(
    prepared: planning.PreparedPackage,
    *,
    dataset_id: str,
    provenance: Mapping[str, Any],
    destination: Path,
) -> dict[str, int]:
    task = domain.tasks.registry.get_task("steady_flow")
    inputs: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []
    sample_ids: list[str] = []
    for admitted, entry in zip(prepared.cases, prepared.source_case_identities, strict=True):
        identity.require_admitted_source_bytes(admitted.hdf5_path, entry["source"]["case_hdf5_sha256"])
        package_case_id = entry["package_case_id"]
        _shape, case_inputs, case_outputs, case_metadata, _source = generated.interpret_admitted_source_case(
            admitted,
            package_case_id=package_case_id,
            task=task,
        )
        sample_ids.append(package_case_id)
        inputs.append(case_inputs)
        outputs.append(case_outputs)
        metadata.append(case_metadata)
    selection_identity = {
        "schema_kind": identity.SOURCE_SELECTION_SCHEMA_KIND,
        "source_cases": list(prepared.source_case_identities),
    }
    payload = identity.build_training_dataset_payload(
        task=task,
        dataset_id=dataset_id,
        sample_ids=sample_ids,
        source_selection_identity=selection_identity,
        source_metadata=metadata,
        source_provenance=provenance,
        inputs=torch.stack(inputs),
        outputs=torch.stack(outputs),
    )
    common.serialization.atomic_torch_save(payload, destination)
    return {"sample_count": len(sample_ids), "transition_count": 0}


def _transient_sources(prepared: planning.PreparedPackage) -> tuple[trajectory.TransientSourceCase, ...]:
    return tuple(
        trajectory.TransientSourceCase(
            path=admitted.hdf5_path,
            package_case_id=entry["package_case_id"],
            source_batch_id=entry["source"]["source_batch_id"],
            expected_sha256=entry["source"]["case_hdf5_sha256"],
            expected_case_input_id=entry["source"]["case_input_id"],
            expected_simulation_case_id=entry["source"]["simulation_case_id"],
            material_family=entry["source"]["material_family"],
        )
        for admitted, entry in zip(prepared.cases, prepared.source_case_identities, strict=True)
    )


def _dataset_registry(storage_root: Path | str | None) -> common.identity_registry.IdentityRegistry:
    """Scope the identity registry to the Dataset area of a storage root."""
    return common.identity_registry.IdentityRegistry(common.paths.get_datasets_root(storage_root=storage_root), {_REGISTRY_KIND})


def _identical_content_error(registry: common.identity_registry.IdentityRegistry) -> Callable[[Path, Path], FileExistsError]:
    """Build the refusal for identical content that already lives under another Dataset name."""

    def conflict(existing: Path, _requested: Path) -> FileExistsError:
        return FileExistsError(f"Identical Dataset content already exists as {existing.relative_to(registry.root).as_posix()}; use that name.")

    return conflict


def _admit_reused_shards(dataset_id: str, *, storage_root: Path | str | None) -> None:
    """Admit every PT shard of a reused transient Dataset; an immutable publication is never rebuilt."""
    receipt = transient_shards.load_transient_shard_receipt(dataset_id, storage_root=storage_root)
    for shard_index in range(len(receipt["shards"])):
        transient_shards.load_transient_shard_payload(dataset_id, shard_index, storage_root=storage_root, receipt=receipt)


def _publish(
    *,
    task: str,
    dataset_id: str,
    prefix: Mapping[str, Any],
    build_payload: Callable[[Path], tuple[Mapping[str, int], str | None]],
    storage_root: Path | str | None,
) -> tuple[Path, Path, bool, dict[str, Any]]:
    """Publish once under a lock; incomplete or conflicting identities fail closed.

    ``build_payload`` writes the payload and every part derived from it into the staged folder and returns the counts
    and the digest of the derived part, so the manifest, the payload and every derived part become visible in one
    atomic rename or not at all.
    """
    registry = _dataset_registry(storage_root)
    content_digest = identity.package_content_digest(prefix)
    payload_dir = common.paths.resolve_dataset_dir(task, dataset_id, dataset_root=common.paths.get_datasets_root(storage_root=storage_root))
    state_root = common.paths.get_dataset_state_root(storage_root=storage_root)
    lock = common.paths.resolve_dataset_build_lock_path(task, dataset_id, storage_root=storage_root)
    payload_filename = common.paths.get_dataset_payload_filename(task)
    payload_path = payload_dir / payload_filename
    manifest_path = payload_dir / common.paths.DATASET_MANIFEST_FILENAME
    with common.locking.exclusive_file_lock(lock, blocking=False):
        if payload_dir.exists() or payload_dir.is_symlink():
            if not payload_dir.is_dir() or payload_dir.is_symlink():
                msg = "Dataset publication is incomplete or unsafe; inspect it without automatic repair."
                raise FileExistsError(msg)
            existing = package_manifest.load_package_manifest(task, dataset_id, storage_root=storage_root)
            if identity.package_semantic_identity_payload(existing) != identity.package_semantic_identity_payload(prefix):
                msg = "Dataset name already binds different immutable content; pass --revision <label> for a deliberately separate Dataset."
                raise FileExistsError(msg)
            if task == "transient_drying":
                _admit_reused_shards(dataset_id, storage_root=storage_root)
            registry.ensure_bound(content_digest, payload_dir, kind=_REGISTRY_KIND, conflict=_identical_content_error(registry))
            return payload_path, manifest_path, True, existing
        registry.ensure_available(content_digest, payload_dir, conflict=_identical_content_error(registry))
        state_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{common.paths.dataset_state_key(task, dataset_id)}.", suffix=".tmp", dir=state_root))
        try:
            staged_payload_dir = staging / "payload"
            staged_payload_dir.mkdir()
            staged_payload = staged_payload_dir / payload_filename
            counts, derived_sha256 = build_payload(staged_payload)
            manifest = package_manifest.validate_manifest_content(
                {**prefix, **counts, "payload_sha256": common.serialization.file_sha256(staged_payload), "derived_payload_sha256": derived_sha256},
                task=task,
                dataset_id=dataset_id,
                payload_path=staged_payload,
                validate_payload_hash=False,
            )
            common.serialization.atomic_write_json(staged_payload_dir / common.paths.DATASET_MANIFEST_FILENAME, manifest)
            payload_dir.parent.mkdir(parents=True, exist_ok=True)
            with registry.reserve(content_digest, payload_dir, kind=_REGISTRY_KIND, conflict=_identical_content_error(registry)):
                if payload_dir.exists() or payload_dir.is_symlink():
                    msg = "Dataset publication appeared while holding its build lock."
                    raise FileExistsError(msg)
                staged_payload_dir.rename(payload_dir)
            return payload_path, manifest_path, False, manifest
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def build_dataset_selection(
    request: Mapping[str, Any],
    *,
    storage_root: Path | str | None = None,
    material_roles: Mapping[str, str] | None = None,
    plan_invocation: list[str] | None = None,
) -> dict[str, Any]:
    """Build one authored ordered Dataset selection from independent source cases.

    The producing source tree is verified once, before the build; it is read-only, so the code cannot change under it.
    """
    prepared = planning.prepare_dataset_selection(request, storage_root=storage_root)
    provenance = _provenance(
        prepared,
        producer_evidence=reproduction.producer_evidence(storage_root=storage_root),
        material_roles=material_roles,
        plan_invocation=plan_invocation,
    )
    dataset_id, dataset_digest = identity.package_identity_from_provenance(provenance)
    dataset_view = prepared.request["dataset_view"]

    def build_payload(path: Path) -> tuple[Mapping[str, int], str | None]:
        if dataset_view == "steady_flow":
            return _build_steady_payload(prepared, dataset_id=dataset_id, provenance=provenance, destination=path), None
        index = trajectory.build_transient_case_index(
            _transient_sources(prepared),
            dataset_name=prepared.request["dataset_name"],
            dataset_id=dataset_id,
            source_root=common.paths.get_storage_root(storage_root=storage_root),
        )
        common.serialization.atomic_write_text(path, json.dumps(index, ensure_ascii=True, indent=2, sort_keys=True) + "\n")
        counts = {key: index[key] for key in package_manifest.MANIFEST_COUNT_KEYS[dataset_view]}
        return counts, transient_shards.write_transient_shards(path.parent, index, storage_root=storage_root)

    payload_path, manifest_path, reused, manifest = _publish(
        task=dataset_view,
        dataset_id=dataset_id,
        prefix={
            **provenance,
            "dataset_id": dataset_id,
            "dataset_digest": dataset_digest,
            "payload_filename": common.paths.get_dataset_payload_filename(dataset_view),
            "source_case_count": len(prepared.cases),
        },
        build_payload=build_payload,
        storage_root=storage_root,
    )
    return {
        "dataset_name": prepared.request["dataset_name"],
        "dataset_id": dataset_id,
        "dataset_view": dataset_view,
        "payload_path": payload_path,
        "manifest_path": manifest_path,
        "source_case_count": manifest["source_case_count"],
        **{key: manifest[key] for key in package_manifest.MANIFEST_COUNT_KEYS[dataset_view]},
        "status": "reused" if reused else "complete",
        "dependency_storage_root": str(common.paths.get_storage_root(storage_root=storage_root)),
    }
