"""Define the persisted identity contracts of final Datasets.

Responsibilities:
  - Build and validate the single current steady training-dataset payload
  - Own the schema kind and version of the Dataset manifest and of the steady source-selection identity
  - Compute stable package and dataset fingerprints
  - Project an admitted manifest into the binding every runtime Dataset carries
  - Refuse an Evaluation Dataset on another coordinate grid than the Train Dataset
  - Bind persisted tensors and ordered sample identities to task contracts
  - Refuse Source HDF5 bytes that changed after admission with one error for both Dataset views

Design principles:
  - Identity is content-addressed, deterministic, and fail-closed
  - The builder computes the steady fingerprint; the payload digest of the package manifest binds it with its tensors
  - Ordered membership remains distinct from dataset-level content identity

This module does NOT:
  - Load final datasets into model-ready samples. ``src.datasets.runtime.factory`` owns that
  - Choose design counts or seeds. The authored Dataset plan owns them
  - Publish dataset files. Dataset package services own publication
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src import common

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from src.domain.tasks.domain_task_spec import TaskSpec

DATASET_PACKAGE_SCHEMA_KIND: Final = "dataset_selection_manifest"
SOURCE_SELECTION_SCHEMA_KIND: Final = "dataset_source_selection"
TRAINING_DATASET_SCHEMA_KIND = "dataset_steady_tensor_payload"
TRAINING_TENSOR_DTYPE: Final = "float32"
_SHA256_HEX_LENGTH = 64
_TENSOR_HASH_CHUNK_BYTES = 8 * 1024 * 1024
_FINITE_CHECK_CHUNK_ELEMENTS = 1024 * 1024
_DATASET_CONVERSION_CONTRACTS: Final = {
    "steady_flow": {
        "schema_kind": "dataset_conversion_contract",
        "tensor_dtype": TRAINING_TENSOR_DTYPE,
        "permeability_representation": {
            "Kxx": "log10",
            "Kxy": "Kxy/sqrt(Kxx*Kyy)",
            "Kyy": "log10",
        },
        "payload_semantics": "ordered_eager_task_tensors",
    },
    "transient_drying": {
        "schema_kind": "dataset_conversion_contract",
        "state_selection": "every_regular_state_on_the_stored_clock_with_the_exact_stop_kept_diagnostic",
        "schedule_selection": "per_case_inlet_schedule_nodes_including_startup_ramp",
        "target_semantics": "stored_next_state",
        "payload_semantics": "portable_source_hdf5_case_index_and_stored_case_pt_shards",
    },
}
_REQUIRED_KEYS = frozenset(
    {
        "schema_kind",
        "dataset_id",
        "task",
        "data_contract_digest",
        "fields",
        "tensor_layout",
        "sample_count",
        "spatial_shape",
        "sample_ids",
        "source_selection_identity",
        "source_metadata",
        "source_provenance",
        "inputs",
        "outputs",
        "dataset_fingerprint",
    }
)


@dataclass(frozen=True, slots=True)
class DatasetIdentity:
    """
    Portable ordered identity returned after strict dataset validation.

    ``data_contract_digest`` identifies learned-data compatibility, distinct
    from the complete run TaskSpec contract digest.
    """

    dataset_id: str
    task: str
    data_contract_digest: str
    fingerprint: str
    sample_ids: tuple[str, ...]
    sample_count: int
    spatial_shape: tuple[int, ...]
    source_selection_identity: dict[str, Any] | None = field(default=None, compare=False, repr=False)
    source_metadata: tuple[dict[str, Any], ...] | None = field(default=None, compare=False, repr=False)
    source_provenance: dict[str, Any] | None = field(default=None, compare=False, repr=False)

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible representation used by split identity."""
        return {
            "dataset_id": self.dataset_id,
            "task": self.task,
            "data_contract_digest": self.data_contract_digest,
            "fingerprint": self.fingerprint,
            "sample_ids": list(self.sample_ids),
            "sample_count": self.sample_count,
            "spatial_shape": list(self.spatial_shape),
        }


@dataclass(frozen=True, slots=True)
class ManifestBinding:
    """Bind one runtime Dataset to its admitted manifest: identity, digest, ordered cases, sources, materials and partition."""

    dataset_id: str
    dataset_digest: str
    channel_contract_digest: str
    case_ids: tuple[str, ...]
    physical_sources: Mapping[str, tuple[str, str]]
    materials: Mapping[str, str]
    design_kinds: Mapping[str, str]
    case_partition: Mapping[str, Any] | None
    # Every case of one Dataset shares this exact coordinate grid; the planner refuses any other.
    grid_axes_sha256: str

    def split_identity(self) -> dict[str, Any]:
        """Return the manifest part of the persisted split and scaling identity."""
        return {
            "dataset_id": self.dataset_id,
            "dataset_digest": self.dataset_digest,
            "channel_contract_digest": self.channel_contract_digest,
            "case_ids": list(self.case_ids),
        }


def manifest_binding(manifest: Mapping[str, Any]) -> ManifestBinding:
    """Project an admitted Dataset manifest into the binding its runtime carries."""
    entries = manifest["source_case_identities"]
    return ManifestBinding(
        dataset_id=str(manifest["dataset_id"]),
        dataset_digest=str(manifest["dataset_digest"]),
        channel_contract_digest=str(manifest["channel_contract_digest"]),
        case_ids=tuple(str(entry["package_case_id"]) for entry in entries),
        physical_sources={
            str(entry["package_case_id"]): (str(entry["source"]["case_input_id"]), str(entry["source"]["simulation_case_id"])) for entry in entries
        },
        materials={str(entry["package_case_id"]): str(entry["source"]["material_family"]) for entry in entries},
        design_kinds={str(entry["package_case_id"]): str(entry["design"]["design_kind"]) for entry in entries},
        case_partition=copy.deepcopy(manifest["case_partition"]),
        grid_axes_sha256=_require_sha256(manifest["grid"]["axes_sha256"], label="Dataset grid axes_sha256"),
    )


def require_train_grid(train: ManifestBinding, evaluation: Sequence[ManifestBinding]) -> None:
    """
    Refuse an Evaluation Dataset whose coordinate grid is not the Train Dataset's.

    Losses and metrics that differentiate take the grid spacing of the Train grid
    for every case, so the comparison reads only manifest metadata.

    Raises
    ------
    ValueError
        If an Evaluation Dataset's coordinate axes differ from the Train axes.

    """
    for binding in evaluation:
        if binding.grid_axes_sha256 != train.grid_axes_sha256:
            msg = (
                f"Evaluation Dataset {binding.dataset_id!r} does not share the coordinate grid of Train Dataset {train.dataset_id!r}; "
                "spatial derivatives use the Train grid spacing for every case."
            )
            raise ValueError(msg)


def combined_dataset_id(dataset_ids: Sequence[str]) -> str:
    """Return the stable logical identity for one ordered OOD package selection."""
    identifiers = tuple(dataset_ids)
    if not identifiers or any(not isinstance(item, str) or not item for item in identifiers):
        msg = "Combined OOD package identifiers must be non-empty strings."
        raise ValueError(msg)
    if len(identifiers) != len(set(identifiers)):
        msg = "Combined OOD package identifiers must be unique."
        raise ValueError(msg)
    if len(identifiers) == 1:
        return identifiers[0]
    payload = json.dumps(
        list(identifiers),
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"combined_ood__{hashlib.sha256(payload).hexdigest()[:16]}"


def _canonical_json(value: Any, *, label: str) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        msg = f"{label} must be JSON-serializable without non-finite values."
        raise TypeError(msg) from error


def dataset_conversion_contract_identity(dataset_view: str) -> dict[str, Any]:
    """Return the maintained content-conversion contract for one Dataset view."""
    contract = _DATASET_CONVERSION_CONTRACTS.get(dataset_view)
    if contract is None:
        message = f"Unsupported Dataset conversion view {dataset_view!r}."
        raise ValueError(message)
    digest = hashlib.sha256(_canonical_json(contract, label="Dataset conversion contract")).hexdigest()
    return {
        "schema_kind": "dataset_conversion_identity",
        "dataset_view": dataset_view,
        "contract_sha256": digest,
    }


def package_semantic_identity_payload(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Select the positive content and interpretation dependencies of a package."""
    value = dict(provenance)
    if value.get("schema_kind") != DATASET_PACKAGE_SCHEMA_KIND:
        msg = "Dataset package uses an unsupported selection contract."
        raise ValueError(msg)
    dataset_view = _require_non_empty_string(value.get("dataset_view"), label="Dataset package dataset_view")
    expected_conversion = dataset_conversion_contract_identity(dataset_view)
    builder = value.get("builder_identity")
    conversion = {key: builder.get(key) for key in expected_conversion} if isinstance(builder, Mapping) else None
    if conversion != expected_conversion:
        message = "Dataset package builder_identity does not match the maintained conversion contract."
        raise ValueError(message)
    if not isinstance(builder, Mapping) or set(builder) != set(expected_conversion) | {"implementation_sha256"}:
        message = "Dataset builder implementation evidence is invalid."
        raise ValueError(message)
    _require_sha256(builder["implementation_sha256"], label="Dataset builder implementation")
    source_cases = value.get("source_case_identities")
    if not isinstance(source_cases, list) or not source_cases:
        message = "Dataset package source_case_identities must be a non-empty ordered list."
        raise ValueError(message)
    projected_cases: list[dict[str, Any]] = []
    package_ids: set[str] = set()
    physical_inputs: set[str] = set()
    simulations: set[str] = set()
    for index, source_case in enumerate(source_cases):
        if not isinstance(source_case, Mapping) or set(source_case) != {"package_case_id", "source", "design"}:
            msg = f"Dataset source_case_identities[{index}] has an unsupported contract."
            raise ValueError(msg)
        if not isinstance(source_case["source"], Mapping) or not isinstance(source_case["design"], Mapping):
            msg = f"Dataset source_case_identities[{index}] lacks source or design evidence."
            raise TypeError(msg)
        package_id = _require_non_empty_string(source_case["package_case_id"], label="package_case_id")
        source = source_case["source"]
        design = source_case["design"]
        required_source = {
            "task",
            "campaign_name",
            "campaign_digest",
            "source_plan_sha256",
            "material_family",
            "domain_profile",
            "source_batch_id",
            "case_id",
            "case_input_id",
            "simulation_case_id",
            "case_hdf5_relative",
            "case_hdf5_sha256",
            "reservation_sha256",
            "decision_sha256",
        }
        required_design = {
            "design_recipe",
            "design_kind",
            "original_design_size",
            "candidate_position",
            "origin",
            "root_seed",
            "candidate_seed",
            "derived_seeds",
            "design_evidence",
        }
        if not required_source.issubset(source) or not required_design.issubset(design):
            msg = f"Dataset source_case_identities[{index}] lacks exact source or design provenance."
            raise ValueError(msg)
        for key in ("campaign_digest", "source_plan_sha256", "case_hdf5_sha256", "reservation_sha256", "decision_sha256"):
            _require_sha256(source[key], label=f"source.{key}")
        if source.get("selected_pool_sha256") is not None:
            _require_sha256(source["selected_pool_sha256"], label="source.selected_pool_sha256")
        original_size = design["original_design_size"]
        candidate_position = design["candidate_position"]
        if (
            isinstance(original_size, bool)
            or not isinstance(original_size, int)
            or original_size < 1
            or isinstance(candidate_position, bool)
            or not isinstance(candidate_position, int)
            or candidate_position < 0
        ):
            msg = "Dataset source original design size or candidate position is invalid."
            raise ValueError(msg)
        if package_id in package_ids or source["case_input_id"] in physical_inputs or source["simulation_case_id"] in simulations:
            msg = "Dataset selection repeats a package or physical source case."
            raise ValueError(msg)
        package_ids.add(package_id)
        physical_inputs.add(source["case_input_id"])
        simulations.add(source["simulation_case_id"])
        projected_cases.append(copy.deepcopy(dict(source_case)))
    package_keys = (
        "schema_kind",
        "dataset_view",
        "registered_task_id",
        "source_task",
        "materials",
        "channel_contract",
        "channel_contract_digest",
        "grid",
        "builder_identity",
    )
    missing = [key for key in package_keys if key not in value]
    if missing:
        message = f"Dataset package semantic identity is missing fields {missing}."
        raise ValueError(message)
    payload = {key: copy.deepcopy(value[key]) for key in package_keys}
    from . import dataset_contracts_partition as partition_contract  # noqa: PLC0415

    fixed = value.get("case_partition")
    if fixed is not None:
        fixed = partition_contract.validate_fixed_partition(
            fixed,
            case_ids=[entry["package_case_id"] for entry in projected_cases],
            material_by_case={entry["package_case_id"]: entry["source"]["material_family"] for entry in projected_cases},
            design_kind_by_case={entry["package_case_id"]: entry["design"]["design_kind"] for entry in projected_cases},
        )
    payload["case_partition"] = copy.deepcopy(fixed)
    payload["source_case_identities"] = projected_cases
    return payload


def package_content_digest(value: Mapping[str, Any]) -> str:
    """Return the digest of a Dataset's scientific content, independent of its name.

    The content is the semantic identity: interpretation, builder, the source cases with their design provenance
    (Generation seed, design recipe, design kind and position of every case, hence the counts) and the role
    membership those design kinds determine.
    """
    return hashlib.sha256(_canonical_json(package_semantic_identity_payload(value), label="Dataset content identity")).hexdigest()


def package_identity_from_provenance(provenance: Mapping[str, Any]) -> tuple[str, str]:
    """Return the current package identity from semantic provenance."""
    payload = package_semantic_identity_payload(provenance)
    digest = hashlib.sha256(_canonical_json(payload, label="Dataset package identity")).hexdigest()
    name = _require_non_empty_string(provenance.get("dataset_name"), label="Dataset package dataset_name")
    return name, digest


def require_admitted_source_bytes(path: Path, expected_sha256: str) -> None:
    """Refuse a Source HDF5 whose bytes changed after Dataset admission, for every Dataset view and payload stage."""
    if common.serialization.file_sha256(path) != expected_sha256:
        msg = f"Source HDF5 changed after Dataset admission: {path}."
        raise ValueError(msg)


def _update_hash(hasher: Any, value: bytes) -> None:
    hasher.update(len(value).to_bytes(8, byteorder="big", signed=False))
    hasher.update(value)


def _update_tensor_hash(hasher: Any, tensor: Tensor) -> None:
    import torch  # noqa: PLC0415

    contiguous = tensor.detach().cpu()
    if not contiguous.is_contiguous():
        contiguous = contiguous.contiguous()
    byte_count = contiguous.numel() * contiguous.element_size()
    hasher.update(byte_count.to_bytes(8, byteorder="big", signed=False))
    byte_view = contiguous.view(torch.uint8).numpy().data.cast("B")
    for offset in range(0, len(byte_view), _TENSOR_HASH_CHUNK_BYTES):
        hasher.update(byte_view[offset : offset + _TENSOR_HASH_CHUNK_BYTES])


def _content_fingerprint(metadata: Mapping[str, Any], tensors: Sequence[tuple[str, Tensor]]) -> str:
    hasher = hashlib.sha256()
    _update_hash(hasher, _canonical_json(dict(metadata), label="Fingerprint metadata"))
    for label, tensor in tensors:
        _update_hash(hasher, label.encode("utf-8"))
        _update_tensor_hash(hasher, tensor)
    return hasher.hexdigest()


def _require_non_empty_string(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        msg = f"{label} must be a non-empty string."
        raise TypeError(msg)
    return value


def _require_sha256(value: Any, *, label: str) -> str:
    digest = _require_non_empty_string(value, label=label)
    if len(digest) != _SHA256_HEX_LENGTH or any(character not in "0123456789abcdef" for character in digest):
        msg = f"{label} must be a 64-character lowercase hexadecimal SHA-256 digest."
        raise ValueError(msg)
    return digest


def _json_mapping_copy(value: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    return json.loads(_canonical_json(dict(value), label=label).decode("utf-8"))


def _require_tensor(value: Any, *, label: str, shape: tuple[int, ...]) -> None:
    """Require one float32 tensor of exactly this shape with finite values only."""
    import torch  # noqa: PLC0415

    if not isinstance(value, torch.Tensor) or str(value.dtype) != f"torch.{TRAINING_TENSOR_DTYPE}":
        msg = f"{label} must be a torch.Tensor of dtype torch.{TRAINING_TENSOR_DTYPE}."
        raise TypeError(msg)
    if tuple(value.shape) != shape:
        msg = f"{label} must have shape {shape}, got {tuple(value.shape)}."
        raise ValueError(msg)
    flat = value.reshape(-1)
    for offset in range(0, flat.numel(), _FINITE_CHECK_CHUNK_ELEMENTS):
        if not bool(torch.isfinite(flat[offset : offset + _FINITE_CHECK_CHUNK_ELEMENTS]).all().item()):
            msg = f"{label} must contain only finite values."
            raise ValueError(msg)


def _require_exact_keys(payload: Mapping[str, Any], *, label: str) -> None:
    missing = sorted(_REQUIRED_KEYS.difference(payload))
    unexpected = sorted(set(payload).difference(_REQUIRED_KEYS))
    if missing or unexpected:
        msg = f"{label} schema keys do not match. Missing: {missing}. Unexpected: {unexpected}."
        raise ValueError(msg)


def _task_header(task: TaskSpec) -> dict[str, Any]:
    """Return the payload fields that name the schema and the task's learned-data contract."""
    return {
        "schema_kind": TRAINING_DATASET_SCHEMA_KIND,
        "task": task.id,
        "data_contract_digest": task.data_contract_digest,
        "fields": {"inputs": list(task.input_names), "outputs": list(task.output_names)},
        "tensor_layout": list(task.tensor_layout),
    }


def build_training_dataset_payload(
    *,
    task: TaskSpec,
    dataset_id: str,
    sample_ids: Sequence[str],
    source_selection_identity: Mapping[str, Any],
    source_metadata: Sequence[Mapping[str, Any]],
    source_provenance: Mapping[str, Any],
    inputs: Tensor,
    outputs: Tensor,
) -> dict[str, Any]:
    """Build and validate the only maintained final training-dataset payload."""
    payload: dict[str, Any] = {
        **_task_header(task),
        "dataset_id": dataset_id,
        "sample_count": len(sample_ids),
        "spatial_shape": list(inputs.shape[2:]),
        "sample_ids": list(sample_ids),
        "source_selection_identity": _json_mapping_copy(source_selection_identity, label="source_selection_identity"),
        "source_metadata": [_json_mapping_copy(value, label=f"source_metadata[{index}]") for index, value in enumerate(source_metadata)],
        "source_provenance": _json_mapping_copy(source_provenance, label="source_provenance"),
        "inputs": inputs,
        "outputs": outputs,
    }
    payload["dataset_fingerprint"] = _content_fingerprint(
        {key: value for key, value in payload.items() if key not in {"inputs", "outputs", "dataset_id", "source_provenance"}},
        (("inputs", inputs), ("outputs", outputs)),
    )
    validate_training_dataset_payload(payload, task=task)
    return payload


def validate_training_dataset_payload(payload: Mapping[str, Any], *, task: TaskSpec) -> DatasetIdentity:
    """
    Validate one training dataset and return the identity it states.

    The stated fingerprint is taken as recorded: the builder computes it, and the package manifest's payload
    digest binds the file that holds it together with its tensors.

    Raises
    ------
    TypeError
        If a tensor is no dense float32 tensor.
    ValueError
        If the keys or the task contract differ, sample IDs repeat, a part does not align with the sample IDs,
        or a tensor has another shape or a non-finite value.

    """
    _require_exact_keys(payload, label="Training dataset")
    for key, expected in _task_header(task).items():
        if payload[key] != expected:
            msg = f"Training dataset {key} does not match the current contract of task {task.id!r}."
            raise ValueError(msg)
    sample_ids = tuple(payload["sample_ids"])
    if len(sample_ids) != len(set(sample_ids)):
        msg = "Training dataset.sample_ids contains duplicate identifiers."
        raise ValueError(msg)
    selection, metadata, provenance = payload["source_selection_identity"], payload["source_metadata"], payload["source_provenance"]
    if not sample_ids or payload["sample_count"] != len(sample_ids) or len(metadata) != len(sample_ids):
        msg = "Training dataset sample_count and source_metadata must align one-to-one with its non-empty sample_ids."
        raise ValueError(msg)
    if (
        selection["schema_kind"] != SOURCE_SELECTION_SCHEMA_KIND
        or len(selection["source_cases"]) != len(sample_ids)
        or selection["source_cases"] != provenance["source_case_identities"]
    ):
        msg = "Steady payload selection identity disagrees with its samples or Dataset provenance."
        raise ValueError(msg)
    spatial_shape = tuple(payload["spatial_shape"])
    for key, channels in (("inputs", task.in_channels), ("outputs", task.out_channels)):
        _require_tensor(payload[key], label=f"Training dataset.{key}", shape=(len(sample_ids), channels, *spatial_shape))
    return DatasetIdentity(
        dataset_id=payload["dataset_id"],
        task=task.id,
        data_contract_digest=task.data_contract_digest,
        fingerprint=payload["dataset_fingerprint"],
        sample_ids=sample_ids,
        sample_count=len(sample_ids),
        spatial_shape=spatial_shape,
        source_selection_identity=selection,
        source_metadata=tuple(metadata),
        source_provenance=provenance,
    )
