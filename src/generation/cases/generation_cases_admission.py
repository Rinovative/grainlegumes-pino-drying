"""Admit immutable canonical pre-execution input batches for inspection.

Responsibilities:
  - Validate the identity of input-generation manifests, their case evidence and the integrity of the input stores
  - Load spatial, scalar, and schedule inputs from the stored HDF5 container on the declared Cartesian grid
  - Expose immutable lazy discovery records to analysis consumers, each source with the design recipe its resolved
    configuration records (read from the existing evidence, so no input identity changes)

Design principles:
  - Metadata is the sole discovery boundary; arbitrary raw directories are ignored
  - The recorded identities and hashes bind what the producer checked, so no reader checks the content again
  - Case directories without the input store are refused with a regeneration instruction

This module does NOT:
  - Run COMSOL, infer missing raw inputs, or publish generation results
  - Parse CSV inputs or convert CSV-only case directories
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from src import common
from src.generation.contracts import generation_contracts_profiles as profiles
from src.generation.contracts import generation_contracts_source as source_service

from . import generation_cases_case as case_service

if TYPE_CHECKING:
    import numpy as np

INPUT_BATCH_SCHEMA_KIND = "generation_input_batch"
INPUT_GENERATION_IDENTITY_FIELDS = (
    "schema_kind",
    "campaign_id",
    "campaign_purpose",
    "batch_name",
    "batch_id",
    "batch_identity",
    "simulation_profile",
    "material_family",
    "sampling_regime",
    "case_input_config_digest",
    "scientific_config_digest",
    "producer_identity",
    "case_contract_digest",
    "template_relative_path",
    "template_sha256",
    "resolved_config_sha256",
)
INPUT_MANIFEST_KEYS = frozenset(
    {
        *INPUT_GENERATION_IDENTITY_FIELDS,
        "git_commit",  # provenance of the first publication, not part of the batch identity
        "batch_storage_name",
        "input_generation_id",
        "status",
        "case_indices",
        "cases",
    }
)
INPUT_CASE_RECORD_KEYS = frozenset(
    {
        "case_index",
        "case_id",
        "case_input_id",
        "simulation_case_id",
        "case_json_sha256",
        "seed_evidence_sha256",
        "input_files",
        "input_store",
    }
)


def compute_input_generation_id(evidence: Mapping[str, Any]) -> str:
    """
    Derive the stable input-generation ID from source and batch evidence.

    Parameters
    ----------
    evidence : Mapping[str, Any]
        Manifest or pre-publication evidence containing every maintained
        input-generation identity field. Case membership is deliberately absent
        so bounded requests merge into one canonical input batch.

    Returns
    -------
    str
        Logical input-generation name with 24 hexadecimal identity digits.

    Raises
    ------
    ValueError
        If maintained identity evidence is incomplete.

    """
    try:
        identity = {field: evidence[field] for field in INPUT_GENERATION_IDENTITY_FIELDS}
    except KeyError as error:
        message = "Input-generation identity evidence is incomplete."
        raise ValueError(message) from error
    return "input-" + common.serialization.canonical_json_sha256(identity)[:24]


@dataclass(frozen=True, slots=True)
class AdmittedInputCase:
    """
    Hold a validated maintained-profile bundle for raw-input inspection.

    Attributes
    ----------
    source_id, source_kind : str
        Persisted source identity and lifecycle category.
    profile_id : str
        Maintained simulation-profile identifier.
    label : str
        Human-readable source and case label for selectors.
    case_id : str
        Persisted production case identity.
    case_index : int
        Configured member index within the generation batch.
    directory : pathlib.Path
        Directory containing the admitted ``case.json`` evidence.
    payload : Mapping[str, Any]
        Deeply immutable validated case payload.
    parameter_metadata : Mapping[str, Mapping[str, str]]
        Immutable canonical presentation metadata when available.
    fields : Mapping[str, numpy.ndarray]
        Read-only structured-grid fields in canonical profile order.
    scalars : Mapping[str, float]
        Exact transient scalar handoff, empty for steady-flow inputs.
    schedule : numpy.ndarray | None
        Exact final transient boundary schedule when profile-owned.

    """

    source_id: str
    source_kind: str
    profile_id: str
    batch_storage_name: str | None
    campaign_purpose: str | None
    label: str
    case_id: str
    case_index: int
    directory: Path
    payload: Mapping[str, Any]
    parameter_metadata: Mapping[str, Mapping[str, str]]
    fields: Mapping[str, np.ndarray]
    scalars: Mapping[str, float]
    schedule: np.ndarray | None


@dataclass(frozen=True, slots=True)
class InputCaseReference:
    """Bind one discoverable source case without loading adapter arrays."""

    source_id: str
    source_kind: str
    profile_id: str
    batch_id: str
    batch_storage_name: str
    batch_identity: str
    material_family: str
    sampling_regime: str
    campaign_purpose: str
    case_id: str
    case_index: int
    case_input_id: str
    simulation_case_id: str
    case_json_sha256: str
    case_json_size_bytes: int
    store_identity: case_service.InputStoreIdentity
    case_directory: Path
    parameter_metadata: Mapping[str, Any] | None
    _case_payload_json: str

    def case_payload(self) -> dict[str, Any]:
        """Return an independent copy of the validated case metadata."""
        value = json.loads(self._case_payload_json)
        if not isinstance(value, dict):
            message = "Validated input case metadata is no longer an object."
            raise TypeError(message)
        return value


@dataclass(frozen=True, slots=True)
class InputSource:
    """Describe one metadata-validated input source and its case references."""

    source_id: str
    source_kind: str
    profile_id: str
    batch_id: str
    batch_storage_name: str
    batch_identity: str
    material_family: str
    sampling_regime: str
    campaign_purpose: str
    directory: Path
    cases: tuple[InputCaseReference, ...]
    _manifest: Mapping[str, Any]
    _resolved_config: Mapping[str, Any]

    def manifest_payload(self) -> Mapping[str, Any]:
        """Return the immutable validated source manifest."""
        return self._manifest

    def resolved_config_evidence(self) -> Mapping[str, Any]:
        """Return the immutable validated resolved configuration."""
        return self._resolved_config

    @property
    def design_recipe(self) -> str:
        """Return the design recipe its resolved configuration records: scrambled Sobol or an authored point list."""
        return str(self._resolved_config["sampling"]["recipe"])


@dataclass(frozen=True, slots=True)
class InputSourceDiscovery:
    """Hold metadata-first input-generated sources with compact issues."""

    sources: tuple[InputSource, ...]
    issues: tuple[InputDiscoveryIssue, ...]


@dataclass(frozen=True, slots=True)
class InputDiscoveryIssue:
    """
    Describe one raw-input source excluded from inspection.

    Attributes
    ----------
    source_id : str
        Logical input-generation or completed-batch identity.
    directory : pathlib.Path
        Candidate publication that could not be admitted.
    message : str
        Actionable validation or discovery failure.

    """

    source_id: str
    directory: Path
    message: str


def _freeze_json_evidence(value: Any) -> Any:
    """Recursively freeze validated JSON evidence without changing scalar leaves."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json_evidence(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_evidence(item) for item in value)
    return value


def _admit_parameter_metadata(
    value: Mapping[str, Any] | None,
) -> Mapping[str, Mapping[str, str]]:
    """Validate and freeze optional canonical parameter presentation metadata."""
    if value is None:
        return MappingProxyType({})
    result: dict[str, Mapping[str, str]] = {}
    for name, entry in value.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(entry, Mapping)
            or set(entry) != {"description", "report_symbol"}
            or any(not isinstance(item, str) or not item for item in entry.values())
        ):
            message = "Generation parameter metadata contains an invalid catalogue entry."
            raise ValueError(message)
        result[name] = MappingProxyType({key: str(entry[key]) for key in ("description", "report_symbol")})
    return MappingProxyType(result)


def admit_input_case(
    directory: Path | str,
    *,
    source_id: str,
    source_kind: str = "input_generated",
    label: str,
    batch_storage_name: str | None = None,
    campaign_purpose: str | None = None,
    parameter_metadata: Mapping[str, Any] | None = None,
    store_identity: case_service.InputStoreIdentity | None = None,
) -> AdmittedInputCase:
    """
    Validate and load one maintained-profile generated raw-input directory.

    Parameters
    ----------
    directory : pathlib.Path | str
        Directory containing the authoritative ``case.json`` and its HDF5 input store.
    source_id : str
        Logical input-generation or completed-batch identity.
    source_kind : str, optional
        Explicit lifecycle category exposed to EDA consumers.
    label : str
        Human-readable selector label.
    batch_storage_name : str | None, optional
        Manifest-validated flat semantic storage locator.
    campaign_purpose : str | None, optional
        Manifest-validated canonical campaign purpose.
    parameter_metadata : Mapping[str, Any] | None, optional
        Canonical parameter descriptions and report symbols.
    store_identity : InputStoreIdentity | None, optional
        Manifest-recorded storage integrity the input store must match.

    Returns
    -------
    AdmittedInputCase
        Immutable case evidence with exact reconstructed inputs.

    Raises
    ------
    ValueError
        If the schema or the identity of ``case.json`` is invalid, or the stored inputs do not render its input files.

    """
    directory = Path(directory).expanduser().resolve()
    if batch_storage_name is not None:
        common.paths.validate_logical_name(
            batch_storage_name,
            label="batch_storage_name",
        )
    if campaign_purpose is not None:
        common.paths.validate_logical_name(
            campaign_purpose,
            label="campaign_purpose",
        )
    payload = json.loads((directory / "case.json").read_text(encoding="utf-8"))
    case_service.validate_case_payload_schema(payload)
    if (
        case_service.compute_case_input_id(payload) != payload["case_input_id"]
        or case_service.compute_simulation_case_id(payload) != payload["simulation_case_id"]
    ):
        msg = "case.json input or simulation identity is invalid."
        raise ValueError(msg)
    stored = case_service.read_case_inputs(directory, payload, store_identity=store_identity)
    return AdmittedInputCase(
        source_id=source_id,
        source_kind=source_kind,
        profile_id=str(payload["simulation_profile"]),
        batch_storage_name=batch_storage_name,
        campaign_purpose=campaign_purpose,
        label=label,
        case_id=payload["case_id"],
        case_index=int(payload["case_index"]),
        directory=directory,
        payload=_freeze_json_evidence(payload),
        parameter_metadata=_admit_parameter_metadata(parameter_metadata),
        fields=MappingProxyType(dict(stored.fields)),
        scalars=MappingProxyType({name: value for name, value, _unit in stored.scalars}),
        schedule=stored.schedule,
    )


def _validate_input_manifest(manifest: Any, *, expected_input_generation_id: str | None) -> None:
    """Require the exact canonical input-manifest envelope, membership and identity; a batch of refused twins alone holds no case."""
    records = manifest.get("cases") if isinstance(manifest, dict) else None
    indices = manifest.get("case_indices") if isinstance(manifest, dict) else None
    if (
        not isinstance(manifest, dict)
        or set(manifest) != INPUT_MANIFEST_KEYS
        or manifest["schema_kind"] != INPUT_BATCH_SCHEMA_KIND
        or manifest["status"] != "ready"
        or not isinstance(indices, list)
        or any(isinstance(index, bool) or not isinstance(index, int) or index < 1 for index in indices)
        or indices != sorted(set(indices))
        or not isinstance(records, list)
        or len(records) != len(indices)
    ):
        message = "Input-generation manifest schema, lifecycle, or membership is invalid."
        raise ValueError(message)
    generation_id = manifest["input_generation_id"]
    if expected_input_generation_id is not None and generation_id != expected_input_generation_id:
        message = (
            f"Input-generation manifest belongs to {generation_id!r}, not to the requested {expected_input_generation_id!r}: "
            "its configuration or its producing code differs."
        )
        raise ValueError(message)
    if compute_input_generation_id(manifest) != generation_id:
        message = "Input-generation manifest disagrees with its deterministic source identity."
        raise ValueError(message)
    source_service.validate_git_commit(manifest["git_commit"])


def _load_input_source(directory: Path | str, *, expected_input_generation_id: str | None) -> tuple[InputSource, Path]:
    """Return one validated batch identity without its cases, and the material directory that holds them."""
    metadata_candidate = Path(directory).expanduser()
    if metadata_candidate.is_symlink():
        message = f"Input-generation metadata directory is an unsafe symbolic link: {metadata_candidate}"
        raise ValueError(message)
    directory = metadata_candidate.resolve()
    manifest_path = directory / "input_generation_manifest.json"
    resolved_path = directory / "resolved_generation_config.json"
    if not manifest_path.is_file() or manifest_path.is_symlink() or not resolved_path.is_file() or resolved_path.is_symlink():
        message = "Input batch requires a safe manifest and resolved configuration."
        raise ValueError(message)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    _validate_input_manifest(manifest, expected_input_generation_id=expected_input_generation_id)
    if common.serialization.canonical_json_sha256(resolved) != manifest["resolved_config_sha256"]:
        message = "Resolved generation configuration digest disagrees with the input manifest."
        raise ValueError(message)
    batch_storage_name = common.paths.validate_logical_name(manifest["batch_storage_name"], label="batch_storage_name")
    generation_id = str(manifest["input_generation_id"])
    storage_root = common.paths.resolve_generation_input_metadata_storage_root(directory, batch_storage_name, generation_id)
    raw_directory = common.paths.resolve_generation_cases_directory(batch_storage_name, storage_root=storage_root)
    if raw_directory.is_symlink() or not raw_directory.is_dir():
        message = f"Canonical input raw batch is missing or unsafe: {raw_directory}"
        raise ValueError(message)
    source = InputSource(
        source_id=generation_id,
        source_kind="input_generated",
        profile_id=str(manifest["simulation_profile"]),
        batch_id=str(manifest["batch_id"]),
        batch_storage_name=batch_storage_name,
        batch_identity=str(manifest["batch_identity"]),
        material_family=str(manifest["material_family"]),
        sampling_regime=str(manifest["sampling_regime"]),
        campaign_purpose=str(manifest["campaign_purpose"]),
        directory=directory,
        cases=(),
        _manifest=_freeze_json_evidence(manifest),
        _resolved_config=_freeze_json_evidence(resolved),
    )
    return source, raw_directory.resolve()


def _input_case_directory(raw_directory: Path, case_id: str) -> Path:
    """Resolve one canonical material-local candidate input directory."""
    return common.paths.resolve_generation_case_inputs_directory(raw_directory / case_id)


def _case_reference(
    source: InputSource,
    raw_directory: Path,
    record: Mapping[str, Any],
    index: int,
    *,
    validation_depth: Literal["evidence", "full"],
) -> InputCaseReference:
    """Bind one manifest-selected case to its files; ``full`` depth hashes them, ``evidence`` depth compares identities and sizes."""
    if set(record) != INPUT_CASE_RECORD_KEYS or record["case_index"] != index:
        message = "Input-generation case identity or hash inventory is invalid."
        raise ValueError(message)
    case_directory = _input_case_directory(raw_directory, record["case_id"])
    store_path = case_service.require_input_store(case_directory)
    payload_path = case_directory / common.paths.GENERATION_CASE_PAYLOAD_FILENAME
    try:
        payload_bytes = payload_path.read_bytes()
        payload = json.loads(payload_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        message = f"Canonical raw case payload is unreadable: {payload_path}"
        raise ValueError(message) from error
    if validation_depth == "full" and hashlib.sha256(payload_bytes).hexdigest() != record["case_json_sha256"]:
        message = f"Canonical raw case payload digest disagrees with its manifest: {payload_path}"
        raise ValueError(message)
    case_service.validate_case_payload_schema(payload)
    manifest = source.manifest_payload()
    batch_fields = (
        "simulation_profile",
        "batch_id",
        "batch_identity",
        "scientific_config_digest",
        "case_input_config_digest",
        "material_family",
        "sampling_regime",
    )
    case_fields = ("case_index", "case_id", "case_input_id", "simulation_case_id", "input_files")
    if (
        any(payload[key] != manifest[key] for key in batch_fields)
        or any(payload[key] != record[key] for key in case_fields)
        or payload["template"].get("relative_path") != manifest["template_relative_path"]
        or payload["template"].get("sha256") != manifest["template_sha256"]
        or common.serialization.canonical_json_sha256(payload["seed_evidence"]) != record["seed_evidence_sha256"]
    ):
        message = f"Canonical raw case source identity disagrees with its manifest: {payload_path}"
        raise ValueError(message)
    entries = tuple(case_directory.iterdir())
    if {entry.name for entry in entries} != {
        common.paths.GENERATION_CASE_PAYLOAD_FILENAME,
        common.paths.GENERATION_INPUT_REFERENCE_FILENAME,
        common.paths.GENERATION_INPUT_STORE_FILENAME,
    } or any(not entry.is_file() or entry.is_symlink() for entry in entries):
        message = f"Canonical raw case layout is invalid, it holds {sorted(entry.name for entry in entries)}: {case_directory}"
        raise ValueError(message)
    store_identity = case_service.InputStoreIdentity(sha256=record["input_store"]["sha256"], size_bytes=record["input_store"]["size_bytes"])
    if store_path.stat().st_size != store_identity.size_bytes or (
        validation_depth == "full" and common.serialization.file_sha256(store_path) != store_identity.sha256
    ):
        message = f"Input source store hash or size disagrees with metadata: {store_path}"
        raise ValueError(message)
    return InputCaseReference(
        source_id=source.source_id,
        source_kind=source.source_kind,
        profile_id=source.profile_id,
        batch_id=source.batch_id,
        batch_storage_name=source.batch_storage_name,
        batch_identity=source.batch_identity,
        material_family=source.material_family,
        sampling_regime=source.sampling_regime,
        campaign_purpose=source.campaign_purpose,
        case_id=str(record["case_id"]),
        case_index=index,
        case_input_id=str(record["case_input_id"]),
        simulation_case_id=str(record["simulation_case_id"]),
        case_json_sha256=str(record["case_json_sha256"]),
        case_json_size_bytes=len(payload_bytes),
        store_identity=store_identity,
        case_directory=case_directory,
        parameter_metadata=source.resolved_config_evidence()["registry_metadata"],
        _case_payload_json=json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True),
    )


def admit_input_case_evidence(
    directory: Path | str,
    case_index: int,
    *,
    expected_input_generation_id: str | None = None,
    validation_depth: Literal["evidence", "full"] = "full",
) -> InputCaseReference:
    """Admit one selected immutable case without reading the other cases of its batch."""
    source, raw_directory = _load_input_source(directory, expected_input_generation_id=expected_input_generation_id)
    manifest = source.manifest_payload()
    if case_index not in manifest["case_indices"]:
        message = f"Input manifest does not declare case index {case_index}."
        raise ValueError(message)
    record = manifest["cases"][manifest["case_indices"].index(case_index)]
    return _case_reference(source, raw_directory, record, case_index, validation_depth=validation_depth)


def admit_input_batch_source(
    directory: Path | str,
    *,
    expected_input_generation_id: str | None = None,
    validation_depth: Literal["evidence", "full"] = "full",
) -> InputSource:
    """Admit one canonical source with metadata-only or full byte checks."""
    source, raw_directory = _load_input_source(directory, expected_input_generation_id=expected_input_generation_id)
    manifest = source.manifest_payload()
    # A campaign material holds its cases beside the reserved _record/ and nothing else.
    common.paths.generation_material_case_directories(raw_directory)
    references = tuple(
        _case_reference(source, raw_directory, record, index, validation_depth=validation_depth)
        for record, index in zip(manifest["cases"], manifest["case_indices"], strict=True)
    )
    return replace(source, cases=references)


def discover_input_batches(
    storage_root: Path | str | None = None,
    *,
    task: str | None = None,
    validation_depth: Literal["evidence", "full"] = "full",
) -> InputSourceDiscovery:
    """
    Discover canonical input-generated batches through metadata only.

    Arbitrary raw directories are never discovery candidates. Adapter arrays
    remain unloaded until selection.
    """
    tasks = profiles.available_profiles() if task is None else (profiles.resolve_profile(task).id,)
    storage = common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
    canonical = (path for task_name in tasks for path in common.paths.generation_design_directories(task_name, storage_root=storage))
    candidates = tuple(
        path
        for path in sorted(set(canonical))
        if path.is_dir()
        and not path.is_symlink()
        and path.resolve(strict=False).is_relative_to(storage)
        and all(not parent.is_symlink() for parent in path.parents if parent.is_relative_to(storage))
        and (path / "input_generation_manifest.json").is_file()
        and not (path / "input_generation_manifest.json").is_symlink()
    )
    sources: list[InputSource] = []
    issues: list[InputDiscoveryIssue] = []
    for directory in candidates:
        try:
            source = admit_input_batch_source(directory, validation_depth=validation_depth)
        except (
            OSError,
            TypeError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
        ) as error:
            issues.append(
                InputDiscoveryIssue(
                    directory.name,
                    directory,
                    f"input-generated batch is not inspectable: {error}",
                )
            )
        else:
            if task is None or source.profile_id == task:
                sources.append(source)
    return InputSourceDiscovery(tuple(sources), tuple(issues))


def admit_input_case_reference(
    reference: InputCaseReference,
) -> AdmittedInputCase:
    """Load and hash-validate one explicitly selected input-generated case."""
    label = f"{reference.profile_id.replace('_', ' ')} / {reference.case_id}"
    return admit_input_case(
        reference.case_directory,
        source_id=reference.source_id,
        source_kind=reference.source_kind,
        label=label,
        batch_storage_name=reference.batch_storage_name,
        campaign_purpose=reference.campaign_purpose,
        parameter_metadata=reference.parameter_metadata,
        store_identity=reference.store_identity,
    )
