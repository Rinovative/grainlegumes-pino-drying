"""Bind and inspect what an immutable Dataset came from.

Responsibilities:
  - Bind a new Dataset publication to its producing code snapshot and environment, after one check of the source tree it runs from
  - Report the Sources, their plans, the code snapshot and the environment one Dataset manifest records
  - Return the one complete fixed-value mapping all Source campaign plans of a Dataset recorded, read only from plan
    bytes that match the plan digests its manifest bound, for the transient physics loss, refusing a Source whose
    recorded evaporation or surface-rate law is not the one the drying equations evaluate
  - Declare the conversion code projection of each Dataset view and bind the converter implementation digest to it;
    pure runtime readers belong to the model projection, not to conversion

Design principles:
  - Existing source snapshots retain code bytes; the Dataset manifest owns provenance
  - A Dataset is built only from a frozen source tree, which is read-only and never calls Git
  - Inspection reads the manifest and hashes only the plans and the code snapshot it binds

This module does NOT:
  - Run COMSOL, capture snapshots, rebuild Datasets or change evidence during inspection
  - Claim environment or solver recovery from version strings alone
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import re
from pathlib import Path
from typing import Any

from src import common, domain
from src.generation.contracts import generation_contracts_source as source_contract

_PRODUCER_KEYS = frozenset({"source_snapshot", "environment"})
_SNAPSHOT_KEYS = frozenset({"relative_path", "sha256", "git_commit", "source_fingerprint_sha256"})
_CONVERSION_FILES = (
    "common/common_code_identity.py",
    "common/common_serialization.py",
    "datasets/contracts/dataset_contracts_identity.py",
    "datasets/contracts/dataset_contracts_partition.py",
    "datasets/contracts/dataset_contracts_views.py",
    "datasets/packages/dataset_packages_builder.py",
    "datasets/packages/dataset_packages_generated_batch.py",
    "datasets/packages/dataset_packages_manifest.py",
    "datasets/packages/dataset_packages_planning.py",
    # Both views include the transient Dataset contract (through the view registry), which uses the shared clock.
    "domain/domain_time_axis.py",
    "domain/tasks/domain_task_registry.py",
    "domain/tasks/domain_task_spec.py",
    "generation/contracts/generation_contracts_descriptors.py",
    "generation/contracts/generation_contracts_materials.py",
    "generation/contracts/generation_contracts_porosity.py",
    "generation/contracts/generation_contracts_profiles.py",
    "generation/contracts/generation_contracts_registry.py",
    "generation/contracts/generation_contracts_source.py",
    "generation/contracts/generation_contracts_vocabulary.py",
)
_CONVERSION_EXEMPTIONS = {
    "datasets/packages/dataset_packages_selection.py": "Dataset membership is bound by the Dataset content identity",
    "datasets/packages/dataset_packages_reproduction.py": "owner and provenance tooling around the projection, not conversion",
}
DATASET_CONVERSION_PROJECTIONS = {
    "steady_flow": common.code_identity.CodeProjection(
        name="dataset_conversion_steady_flow",
        files=(
            *_CONVERSION_FILES,
            "datasets/contracts/dataset_contracts_transient.py",
            "domain/physics/domain_physics_contracts.py",
            "domain/tasks/domain_task_steady_flow.py",
        ),
        excluded_markers=("transient",),
        exemptions={
            **_CONVERSION_EXEMPTIONS,
            "datasets/packages/dataset_packages_trajectory.py": "transient trajectory conversion, reached through the package view dispatch",
        },
    ),
    "transient_drying": common.code_identity.CodeProjection(
        name="dataset_conversion_transient_drying",
        files=(
            *_CONVERSION_FILES,
            "datasets/contracts/dataset_contracts_grid.py",
            "datasets/contracts/dataset_contracts_transient.py",
            "datasets/packages/dataset_packages_trajectory.py",
            "datasets/packages/dataset_packages_transient_shards.py",
            "domain/tasks/domain_task_transient_drying.py",
        ),
        excluded_markers=("steady",),
        exemptions=_CONVERSION_EXEMPTIONS,
    ),
}


def validate_producer_evidence(value: Any) -> None:
    """Validate manifest-owned producing source and environment evidence."""
    if not isinstance(value, dict) or set(value) != _PRODUCER_KEYS:
        message = "Dataset producer evidence has invalid keys."
        raise ValueError(message)
    snapshot = value["source_snapshot"]
    if not isinstance(snapshot, dict) or set(snapshot) != _SNAPSHOT_KEYS:
        message = "Dataset producer source snapshot is invalid."
        raise ValueError(message)
    for name in ("sha256", "source_fingerprint_sha256"):
        if not isinstance(snapshot[name], str) or re.fullmatch(r"[0-9a-f]{64}", snapshot[name]) is None:
            message = f"Dataset source snapshot {name} is invalid."
            raise ValueError(message)
    if not isinstance(snapshot["git_commit"], str) or re.fullmatch(r"[0-9a-f]{40}", snapshot["git_commit"]) is None:
        message = "Dataset producing Git commit is invalid."
        raise ValueError(message)
    if not isinstance(snapshot["relative_path"], str):
        message = "Dataset source snapshot locator must be a relative string."
        raise TypeError(message)
    path = Path(snapshot["relative_path"])
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != (common.paths.SOURCE_SNAPSHOTS_DIRNAME,) or path.name != "snapshot.json":
        message = "Dataset producing source snapshot locator is unsafe."
        raise ValueError(message)
    environment = value["environment"]
    if not isinstance(environment, dict) or set(environment) != {"python", "platform", "packages"}:
        message = "Dataset environment evidence is invalid."
        raise ValueError(message)
    if not all(isinstance(environment[key], str) and environment[key] for key in ("python", "platform")):
        message = "Dataset environment version evidence is invalid."
        raise ValueError(message)
    if not isinstance(environment["packages"], dict) or any(
        not isinstance(key, str) or not isinstance(version, str) for key, version in environment["packages"].items()
    ):
        message = "Dataset dependency version evidence is invalid."
        raise ValueError(message)


def conversion_implementation_sha256(dataset_view: str) -> str:
    """Identify the selected conversion and byte writer of the executing source.

    The shared package implementations own Source admission, ordered payloads,
    identity and file serialization. View-specific implementations own channel
    and tensor interpretation. Exact producing bytes remain in source snapshots;
    this syntax digest excludes comments/docstrings and does not prove equivalence.
    """
    projection = DATASET_CONVERSION_PROJECTIONS.get(dataset_view)
    if projection is None:
        message = f"Unsupported Dataset implementation view: {dataset_view!r}."
        raise ValueError(message)
    return projection.sha256()


def producer_evidence(*, storage_root: Path | str | None = None) -> dict[str, Any]:
    """
    Return the code snapshot and environment a Dataset built by this process comes from.

    Raises
    ------
    SourceAdmissionError
        If the process does not run from a source tree, or the tree differs from its admitted snapshot.
    ValueError
        If the snapshot lies outside the Dataset's storage root.

    """
    storage = common.paths.get_storage_root(storage_root=storage_root).resolve()
    admitted = source_contract.verify_admitted_source_tree()
    if not admitted.snapshot_path.is_relative_to(storage):
        message = f"The admitted source snapshot lies outside the Dataset storage root {storage}: {admitted.snapshot_path}"
        raise ValueError(message)
    return {
        "source_snapshot": {
            "relative_path": admitted.snapshot_path.relative_to(storage).as_posix(),
            "sha256": admitted.snapshot_sha256,
            "git_commit": admitted.git_commit,
            "source_fingerprint_sha256": admitted.source_fingerprint_sha256,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "h5py", "torch", "PyYAML")},
        },
    }


def _bound_source_plans(manifest: dict[str, Any]) -> dict[tuple[str, str], str]:
    """Return the plan digest a Dataset manifest binds per Source campaign, keyed by the campaign's task and folder name."""
    bound: dict[tuple[str, str], str] = {}
    for entry in manifest["source_case_identities"]:
        case = common.paths.locate_generation_case_result_file(entry["source"]["case_hdf5_relative"], common.paths.GENERATION_RESULT_HDF5_FILENAME)
        if bound.setdefault((case.task, case.campaign_name), entry["source"]["source_plan_sha256"]) != entry["source"]["source_plan_sha256"]:
            message = f"Dataset {manifest['dataset_id']!r} manifest binds two plan digests to Source campaign {case.campaign_name!r}."
            raise ValueError(message)
    return bound


def dataset_scientific_fixed_values(task: str, dataset_id: str, *, storage_root: Path | str | None = None) -> dict[str, Any]:
    """
    Return the one complete ``scientific_fixed_values`` mapping every batch of every Source campaign of a Dataset recorded.

    A campaign plan is read only from the bytes that match the plan digest the Dataset manifest bound at publication
    (``source_plan_sha256``), and every campaign must contribute at least one batch.

    Raises
    ------
    FileNotFoundError
        If a Source campaign plan is missing.
    ValueError
        If a plan differs from its bound digest, a campaign records no batches, a batch records no or another
        sorption or rate law than ``domain.moisture.RECORDED_LAWS``, two batches or campaigns record different mappings, or
        the mapping lacks a value the drying equations need.

    """
    # The torch-backed drying equations stay off the import path of the Dataset tooling.
    from src.domain.physics import domain_physics_transient_drying as drying  # noqa: PLC0415

    from . import dataset_packages_manifest as manifests  # noqa: PLC0415 -- avoid producer-validation import cycle

    storage = common.paths.get_storage_root(storage_root=storage_root).resolve()
    manifest = manifests.load_package_manifest_evidence(task, dataset_id, storage_root=storage)
    recorded: list[Any] = []
    for location, digest in sorted(_bound_source_plans(manifest).items()):
        campaign_root = common.paths.resolve_generation_campaign_directory(*location, storage_root=storage)
        plan_path = common.paths.resolve_generation_campaign_plan_path(campaign_root)
        if not plan_path.is_file():
            message = f"Dataset {dataset_id!r} Source campaign {location[1]!r} has no campaign plan."
            raise FileNotFoundError(message)
        if common.serialization.cached_file_sha256(plan_path) != digest:
            message = f"Dataset {dataset_id!r} Source campaign {location[1]!r} plan differs from the plan its Dataset manifest bound."
            raise ValueError(message)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        batches = plan.get("batches") if isinstance(plan, dict) else None
        if not isinstance(batches, list) or not batches:
            message = f"Dataset {dataset_id!r} Source campaign {location[1]!r} plan records no batches."
            raise ValueError(message)
        for batch in batches:
            values = batch.get("scientific_values") if isinstance(batch, dict) else None
            values = values if isinstance(values, dict) else {}
            formulas = values.get("physical_formulas")
            # The equations hold only for the laws they evaluate; a Source of another or no recorded law is refused.
            for name, law in domain.moisture.RECORDED_LAWS.items():
                formula = formulas.get(name) if isinstance(formulas, dict) else None
                if formula != law:
                    message = (
                        f"Dataset {dataset_id!r} Source campaign {location[1]!r} records the law {name} = {formula!r}, "
                        f"not the {law!r} the transient drying equations evaluate."
                    )
                    raise ValueError(message)
            recorded.append(values.get("scientific_fixed_values"))
    if not recorded or not isinstance(recorded[0], dict) or any(values != recorded[0] for values in recorded):
        message = f"Dataset {dataset_id!r} Source campaigns do not record one common scientific_fixed_values mapping."
        raise ValueError(message)
    try:
        drying.drying_fixed_values(recorded[0])
    except (TypeError, ValueError) as error:
        message = f"Dataset {dataset_id!r} Source campaigns do not record complete valid drying fixed values: {error}"
        raise ValueError(message) from error
    return dict(recorded[0])


def _file_state(path: Path, sha256: str) -> str:
    """Return whether a file still has the bytes a manifest binds: ``verified``, ``changed`` or ``missing``."""
    if not path.is_file():
        return "missing"
    return "verified" if common.serialization.file_sha256(path) == sha256 else "changed"


def inspect_dataset_reproduction(task: str, dataset_id: str, *, storage_root: Path | str | None = None) -> dict[str, Any]:
    """
    Return what one Dataset came from, without reading its payload or its Source fields.

    Returns
    -------
    dict[str, Any]
        The Dataset manifest with ``manifest_path``, ``source_plans`` (per Source campaign its ``path`` and ``state``) and
        ``code_snapshot`` (``path`` and ``state``); a state is ``verified``, ``changed`` or ``missing``
        against the digest the manifest binds.

    """
    from . import dataset_packages_manifest as manifests  # noqa: PLC0415 -- avoid producer-validation import cycle

    storage = common.paths.get_storage_root(storage_root=storage_root).resolve()
    manifest = manifests.load_package_manifest_evidence(task, dataset_id, storage_root=storage)
    directory = common.paths.resolve_dataset_dir(task, dataset_id, dataset_root=common.paths.get_datasets_root(storage_root=storage))
    plans = {}
    for location, digest in _bound_source_plans(manifest).items():
        path = common.paths.resolve_generation_campaign_plan_path(common.paths.resolve_generation_campaign_directory(*location, storage_root=storage))
        plans[location[1]] = {"path": str(path), "state": _file_state(path, digest)}
    snapshot = manifest["producer_evidence"]["source_snapshot"]
    snapshot_path = storage / snapshot["relative_path"]
    return {
        **manifest,
        "manifest_path": str(directory / common.paths.DATASET_MANIFEST_FILENAME),
        "source_plans": plans,
        "code_snapshot": {"path": str(snapshot_path), "state": _file_state(snapshot_path, snapshot["sha256"])},
    }
