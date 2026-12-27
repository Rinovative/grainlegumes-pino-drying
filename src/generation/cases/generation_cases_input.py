"""Publish and plan canonical pre-execution inputs for maintained generation batches.

Responsibilities:
  - Initialize shared batch metadata without duplicating runtime ownership
  - Atomically publish bounded deterministic cases into canonical raw storage
  - Reserve and decide a parameter-OOD twin whose inputs are refused, so that its slot goes on; its batch's manifest does not
    hold it, and the admission of the batch leaves out exactly such twins, while any other case without inputs is an error
  - Validate configured persisted cases before runtime materialization
  - Plan campaign selections without mutating persistent storage

Design principles:
  - One batch metadata and raw location serves EDA and later COMSOL execution
  - Existing cases are reused only after complete manifest and byte validation
  - Each manifest case record carries the input store's sha256 and size as storage integrity outside case.json
  - Conflicting or incomplete canonical evidence always fails closed

This module does NOT:
  - Execute COMSOL, publish processed results, or admit alternate storage layouts

Notes:
  Publication recovery:
    - When cases need generation, bundles and metadata are staged in one transaction directory per input generation. The staged manifest is
      written last, before canonical raw paths change: with it the transaction is complete, without it only abandoned staging.
    - Recovery of a complete transaction promotes the remaining case directories, admits the staged batch, writes the canonical manifest last and
      removes the transaction. With that manifest already published, it only removes the transaction.

"""

from __future__ import annotations

import copy
import json
import os
import shlex
import shutil
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

from src import common
from src.generation.contracts import generation_contracts_source as source_service

from . import generation_cases_admission as admission_service
from . import generation_cases_case as case_service
from . import generation_cases_config as config_service

INPUT_GENERATION_ACTIONS: Final = ("dry_run", "execute")
# The failed decision that a parameter-OOD twin gets when its inputs are refused, and its reason.
REFUSED_TWIN_REASON: Final = "twin_inputs_refused"
_REFUSED_TWIN_DECISION: Final = {"outcome": "failed", "stage": "inputs", "reason_code": REFUSED_TWIN_REASON}
# The parts of a case payload that its reservation keeps; a twin whose inputs were refused has none of them.
_SAMPLE_EVIDENCE: Final = ("sampled_values", "sampled_units", "ood", "spatial_diagnostics", "schedule_diagnostics", "input_files")


@dataclass(frozen=True, slots=True)
class CampaignInputGenerationRequest:
    """Describe one thin campaign-level canonical input-generation request."""

    campaign_config: Path | str
    storage_root: Path | str
    git_commit: str
    action: str = "dry_run"
    only_batch: str | None = None
    only_regime: str | None = None
    case_start: int | None = None
    case_count: int | None = None


@dataclass(frozen=True, slots=True)
class GeneratedInputBatch:
    """Reference one canonical raw-input batch after a bounded request."""

    input_generation_id: str
    source_git_commit: str
    metadata_directory: Path
    raw_directory: Path
    requested_case_indices: tuple[int, ...]
    case_indices: tuple[int, ...]
    generated_case_count: int
    reused_case_count: int


@dataclass(frozen=True, slots=True)
class InputGenerationPlan:
    """Describe one read-only bounded canonical input-generation plan."""

    batch_id: str
    batch_storage_name: str
    batch_name: str
    raw_directory: Path
    metadata_directory: Path
    requested_case_indices: tuple[int, ...]
    reusable_case_indices: tuple[int, ...]
    missing_case_indices: tuple[int, ...]
    estimated_storage_bytes: int


def _resolved_config(config: config_service.GenerationConfig) -> dict[str, Any]:
    """Return the shared immutable resolved scientific batch configuration."""
    return copy.deepcopy(config.scientific_values)


def _manifest_base(
    config: config_service.GenerationConfig,
    resolved_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Build source identity that remains stable while case membership grows."""
    scientific = config.scientific_values
    base = {
        "schema_kind": admission_service.INPUT_BATCH_SCHEMA_KIND,
        "campaign_id": scientific["campaign_id"],
        "campaign_purpose": scientific["campaign_purpose"],
        "batch_name": config.batch_name,
        "batch_id": config.batch_id,
        "batch_storage_name": config.batch_storage_name,
        "batch_identity": config.batch_identity,
        "simulation_profile": config.profile.id,
        "material_family": config.material_family,
        "sampling_regime": config.sampling_regime,
        "case_input_config_digest": config.case_input_config_digest,
        "scientific_config_digest": config.scientific_config_digest,
        "git_commit": case_service.source_service.required_git_commit(),
        "producer_identity": source_service.input_producer_identity(),
        "case_contract_digest": case_service.CASE_CONTRACT_DIGEST,
        "template_relative_path": config.template_relative_path,
        "template_sha256": config.template_sha256,
        "resolved_config_sha256": common.serialization.canonical_json_sha256(resolved_config),
    }
    return {
        **base,
        "input_generation_id": admission_service.compute_input_generation_id(base),
        "status": "ready",
    }


def configured_input_generation_id(
    config: config_service.GenerationConfig,
) -> str:
    """
    Return the exact current input-generation identity for one batch.

    Parameters
    ----------
    config : GenerationConfig
        Fully resolved batch configuration bound to the active source commit.

    Returns
    -------
    str
        Logical identity of the sole current input generation.

    """
    return str(_manifest_base(config, _resolved_config(config))["input_generation_id"])


def admit_persisted_input_case(
    config: config_service.GenerationConfig,
    case_index: int,
    input_generation_id: str,
    *,
    storage_root: Path | str | None = None,
    validation_depth: Literal["evidence", "full"] = "full",
) -> admission_service.InputCaseReference:
    """
    Admit one persisted input case against its immutable scientific identity.

    Parameters
    ----------
    config : GenerationConfig
        Active scientific configuration used to validate stable case identity.
    case_index : int
        Configured case member to admit.
    input_generation_id : str
        Persisted generation identity, including its original source commit.
    storage_root : Path | str | None, optional
        Canonical storage root override.
    validation_depth : {"evidence", "full"}, optional
        Metadata evidence or selected-case content validation depth.

    Returns
    -------
    InputCaseReference
        Exact persisted case reference admitted through its batch manifest.

    Raises
    ------
    RuntimeError
        If the persisted source disagrees with the active scientific identity.

    Notes
    -----
    Source commit is intentionally owned by the persisted input generation.
    This lets a campaign that continues under newer code keep the solver inputs
    of its original input generation without rebinding them to that newer commit.

    """
    case_id = config.case_id(case_index)
    metadata_directory = common.paths.resolve_generation_batch_metadata_directory(config.batch_storage_name, storage_root=storage_root)
    reference = admission_service.admit_input_case_evidence(
        metadata_directory,
        case_index,
        expected_input_generation_id=input_generation_id,
        validation_depth=validation_depth,
    )
    if (reference.batch_id, reference.batch_identity, reference.case_id) != (config.batch_id, config.batch_identity, case_id):
        message = f"Persisted input generation disagrees with the active scientific configuration: {metadata_directory}"
        raise RuntimeError(message)
    return reference


def select_case_indices(
    config: config_service.GenerationConfig,
    case_count: int,
    case_start: int | None,
) -> tuple[int, ...]:
    """Resolve one contiguous bounded request within configured membership."""
    if isinstance(case_count, bool) or not isinstance(case_count, int) or not 0 < case_count <= len(config.case_indices):
        message = "case_count must be positive and no greater than configured batch membership."
        raise ValueError(message)
    if case_start is not None and (isinstance(case_start, bool) or not isinstance(case_start, int)):
        message = "case_start must be an integer when supplied."
        raise ValueError(message)
    start = config.case_indices[0] if case_start is None else case_start
    if start not in config.case_indices:
        message = "case_start must be a configured batch member."
        raise ValueError(message)
    position = config.case_indices.index(start)
    selected = tuple(config.case_indices[position : position + case_count])
    if len(selected) != case_count:
        message = "case_start plus case_count exceeds configured batch membership."
        raise ValueError(message)
    return selected


def _case_record(directory: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build manifest identity and hash evidence for one generated case."""
    return {
        "case_index": payload["case_index"],
        "case_id": payload["case_id"],
        "case_input_id": payload["case_input_id"],
        "simulation_case_id": payload["simulation_case_id"],
        "case_json_sha256": common.serialization.file_sha256(directory / "case.json"),
        "seed_evidence_sha256": common.serialization.canonical_json_sha256(payload["seed_evidence"]),
        "input_files": payload["input_files"],
        "input_store": case_service.measure_input_store(directory).as_dict(),
    }


def _mutable_json_evidence(value: Any) -> Any:
    """Copy validated frozen JSON evidence without serializing it again."""
    if isinstance(value, Mapping):
        return {str(key): _mutable_json_evidence(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mutable_json_evidence(item) for item in value]
    return value


def _complete_manifest(
    base: Mapping[str, Any],
    records: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    """Attach sorted canonical membership to stable input-generation identity."""
    indices = sorted(records)
    return {
        **base,
        "case_indices": indices,
        "cases": [_mutable_json_evidence(records[index]) for index in indices],
    }


def _immutable_json(path: Path, payload: Mapping[str, Any], *, label: str) -> Path:
    """Write or validate one immutable deterministic JSON object."""
    serialized = json.dumps(dict(payload), ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if not path.is_file() or path.is_symlink() or path.read_text(encoding="utf-8") != serialized:
            message = f"Existing {label} disagrees with the resolved configuration: {path}"
            raise RuntimeError(message)
        return path
    return common.serialization.atomic_write_text(path, serialized)


def _initialize_input_generation_metadata(
    config: config_service.GenerationConfig,
    resolved_config: Mapping[str, Any],
    *,
    storage_root: Path | str | None = None,
) -> Path:
    """Initialize immutable metadata for one exact input generation; that of a replacement is immutable once its manifest exists."""
    directory = common.paths.resolve_generation_batch_metadata_directory(config.batch_storage_name, storage_root=storage_root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "resolved_generation_config.json"
    if resolved_config.get("replacement_design") and not (directory / "input_generation_manifest.json").exists():
        # A feed that was stopped before its reservation may have planned another replacement under this ordinal, if a failure was
        # declared since. A reserved replacement is rebuilt exactly, so that its configuration only gets the same bytes again.
        return common.serialization.atomic_write_json(path, resolved_config)
    return _immutable_json(
        path,
        resolved_config,
        label="resolved scientific input-generation configuration",
    )


def _admit_published_inputs(
    config: config_service.GenerationConfig,
    *,
    storage_root: Path | str | None,
    validation_depth: Literal["evidence", "full"],
) -> admission_service.InputSource:
    """
    Admit the published inputs of one batch, which must be those of its active configuration and producing code.

    Without its manifest, which is published last, the inputs of the batch are still to be produced (``FileNotFoundError``);
    a published manifest that is invalid or belongs to other inputs is refused (``FileExistsError``).
    """
    metadata_directory = common.paths.resolve_generation_batch_metadata_directory(config.batch_storage_name, storage_root=storage_root)
    manifest = metadata_directory / "input_generation_manifest.json"
    if not (manifest.exists() or manifest.is_symlink()):
        message = f"The inputs of batch {config.batch_name!r} have not been published."
        raise FileNotFoundError(message)
    try:
        return admission_service.admit_input_batch_source(
            metadata_directory,
            expected_input_generation_id=configured_input_generation_id(config),
            validation_depth=validation_depth,
        )
    except (OSError, TypeError, ValueError, KeyError) as error:
        message = f"Canonical input-generation evidence is incomplete or invalid: {metadata_directory}: {error}"
        raise FileExistsError(message) from error


def _published_case_directory(raw_directory: Path, case_id: str) -> Path:
    """Keep inputs inside their material-local candidate directory."""
    return common.paths.resolve_generation_case_inputs_directory(raw_directory / case_id)


def _is_refused_twin(raw_directory: Path, case_id: str) -> bool:
    """Return whether a case that its input manifest does not hold is a twin that is decided exactly as refused, the only one without inputs."""
    case_directory = raw_directory / case_id
    decision_path = common.paths.resolve_generation_case_decision_path(case_directory)
    if not decision_path.is_file():
        return False
    reservation_path = common.paths.resolve_generation_case_reservation_path(case_directory)
    reservation, decision = (json.loads(path.read_text(encoding="utf-8")) for path in (reservation_path, decision_path))
    refused = reservation["sampling_regime"] == "parameter_ood" and _REFUSED_TWIN_DECISION.items() <= decision.items()
    return refused and reservation["case_id"] == decision["case_id"] == case_id


def _configured_references(
    config: config_service.GenerationConfig, source: admission_service.InputSource, *, storage_root: Path | str | None
) -> dict[int, admission_service.InputCaseReference]:
    """Index the admitted references of one batch by configured case, without the twins whose inputs were refused."""
    raw_directory = common.paths.resolve_generation_cases_directory(config.batch_storage_name, storage_root=storage_root)
    references = {reference.case_index: reference for reference in source.cases}
    missing = tuple(index for index in config.case_indices if index not in references and not _is_refused_twin(raw_directory, config.case_id(index)))
    if missing:
        message = f"Canonical raw input batch {config.batch_name!r} is missing configured cases: {missing}."
        raise FileNotFoundError(message)
    return {index: references[index] for index in config.case_indices if index in references}


def _write_input_reference(
    inputs_directory: Path,
    batch_storage_name: str,
    input_generation_id: str,
    case_record: Mapping[str, Any],
) -> None:
    """Bind a prepared input directory to its exact immutable input generation before it is published."""
    case_id = str(case_record["case_id"])
    _immutable_json(
        inputs_directory / common.paths.GENERATION_INPUT_REFERENCE_FILENAME,
        {
            "schema_kind": "generation_campaign_input_reference",
            "batch_storage_name": batch_storage_name,
            "input_generation_id": input_generation_id,
            "case_id": case_id,
            "case_json_sha256": case_record["case_json_sha256"],
        },
        label="canonical campaign input-generation reference",
    )


def admit_configured_input_case(
    config: config_service.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str | None = None,
    git_commit: str | None = None,
) -> admission_service.InputCaseReference:
    """Fully admit one configured raw case without rebuilding its batch."""
    commit_context = nullcontext() if git_commit is None else _generation_git_commit(source_service.validate_git_commit(git_commit))
    with commit_context:
        return admit_persisted_input_case(config, case_index, configured_input_generation_id(config), storage_root=storage_root)


def admit_configured_input_references(
    config: config_service.GenerationConfig,
    *,
    storage_root: Path | str | None = None,
    validation_depth: Literal["evidence", "full"] = "evidence",
    git_commit: str | None = None,
    input_generation_id: str | None = None,
    input_source_git_commit: str | None = None,
) -> dict[int, admission_service.InputCaseReference]:
    """Admit one configured batch once and index its exact case references.

    ``input_generation_id`` and ``input_source_git_commit`` name the inputs a run was started with; others are refused.
    Without published inputs the call raises ``FileNotFoundError``, with invalid or other ones ``FileExistsError``.
    """
    commit_context = nullcontext() if git_commit is None else _generation_git_commit(source_service.validate_git_commit(git_commit))
    with commit_context:
        source = _admit_published_inputs(config, storage_root=storage_root, validation_depth=validation_depth)
    published, selected = (source.source_id, source.manifest_payload()["git_commit"]), (input_generation_id, input_source_git_commit)
    if input_generation_id is not None and published != selected:
        message = f"Published inputs {published} of batch {config.batch_name!r} are not the selected {selected}."
        raise RuntimeError(message)
    return _configured_references(config, source, storage_root=storage_root)


def _estimate_case_bytes(config: config_service.GenerationConfig, case_index: int) -> int:
    """Estimate one missing case from an exact temporary canonical generation; refused inputs have no size."""
    with tempfile.TemporaryDirectory(prefix="generation-input-plan-") as temporary:
        directory = Path(temporary) / config.case_id(case_index)
        with suppress(case_service.TwinInputsRefusedError):
            case_service.generate_case_input_bundle(config, case_index, directory)
        return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def plan_input_cases(
    config: config_service.GenerationConfig,
    case_count: int,
    *,
    case_start: int | None = None,
    storage_root: Path | str | None = None,
) -> InputGenerationPlan:
    """Plan reusable and missing raw cases without mutating persistent storage."""
    requested = select_case_indices(config, case_count, case_start)
    metadata_directory = common.paths.resolve_generation_batch_metadata_directory(config.batch_storage_name, storage_root=storage_root)
    raw_directory = common.paths.resolve_generation_cases_directory(config.batch_storage_name, storage_root=storage_root)
    published: set[int] = set()
    if (metadata_directory / "input_generation_manifest.json").is_file():
        published = {case.case_index for case in _admit_published_inputs(config, storage_root=storage_root, validation_depth="full").cases}
    elif (metadata_directory / "resolved_generation_config.json").exists():
        _immutable_json(
            metadata_directory / "resolved_generation_config.json",
            _resolved_config(config),
            label="resolved scientific generation configuration",
        )
    reusable = tuple(index for index in requested if index in published)
    missing = tuple(index for index in requested if index not in published and not _is_refused_twin(raw_directory, config.case_id(index)))
    reusable_bytes = sum(
        sum(path.stat().st_size for path in _published_case_directory(raw_directory, config.case_id(index)).rglob("*") if path.is_file())
        for index in reusable
    )
    estimated_missing_bytes = 0
    if missing:
        estimated_missing_bytes = _estimate_case_bytes(config, missing[0]) * len(missing)
    return InputGenerationPlan(
        batch_id=config.batch_id,
        batch_storage_name=config.batch_storage_name,
        batch_name=config.batch_name,
        raw_directory=raw_directory,
        metadata_directory=metadata_directory,
        requested_case_indices=requested,
        reusable_case_indices=reusable,
        missing_case_indices=missing,
        estimated_storage_bytes=reusable_bytes + estimated_missing_bytes,
    )


def _promote_staged_cases(staged_raw: Path, raw_directory: Path, case_ids: Iterable[str]) -> None:
    """Move every case that is still staged into its canonical directory, which must not exist yet."""
    source_service.validate_admitted_source_before_publication()
    raw_directory.mkdir(parents=True, exist_ok=True)
    for case_id in case_ids:
        staged = staged_raw / case_id
        if not staged.is_dir():
            continue
        target = _published_case_directory(raw_directory, case_id)
        if target.exists():
            message = f"Input transaction has conflicting staged and final cases: {case_id}"
            raise RuntimeError(message)
        target.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(target)


def _recover_input_transaction(
    transaction: Path,
    *,
    staged_metadata: Path,
    staged_raw: Path,
    metadata_directory: Path,
    raw_directory: Path,
    input_generation_id: str,
) -> None:
    """Complete a case publication interrupted before its manifest, and remove what an abandoned or a finished one left."""
    staged_path = staged_metadata / "input_generation_manifest.json"
    published_path = metadata_directory / "input_generation_manifest.json"
    # The earlier manifest of a batch that grows is another one than the staged one and finishes nothing.
    if staged_path.is_file() and not (published_path.is_file() and published_path.read_bytes() == staged_path.read_bytes()):
        manifest = json.loads(staged_path.read_text(encoding="utf-8"))
        _promote_staged_cases(staged_raw, raw_directory, [record["case_id"] for record in manifest["cases"]])
        admission_service.admit_input_batch_source(staged_metadata, expected_input_generation_id=input_generation_id)
        common.serialization.atomic_write_json(published_path, manifest)
    shutil.rmtree(transaction)


def _emit_case_progress(
    callback: Callable[[Mapping[str, Any]], None] | None,
    *,
    operation: str,
    cases_completed: int,
    cases_total: int,
    generated_cases: int,
    reused_cases: int,
) -> None:
    """Emit at most about twenty factual checkpoints for one input batch."""
    if callback is None:
        return
    interval = max(1, (cases_total + 19) // 20)
    if cases_completed not in {0, cases_total} and cases_completed % interval != 0:
        return
    callback(
        {
            "operation": operation,
            "cases_completed": cases_completed,
            "cases_total": cases_total,
            "generated_cases": generated_cases,
            "reused_cases": reused_cases,
            "eta": "unavailable",
        }
    )


def _canonical_replacement_design(config: config_service.GenerationConfig, regime: str, case_index: int) -> dict[str, Any] | None:
    """Require one exact replacement locator before reserving its case ID."""
    design = config.scientific_values.get("replacement_design")
    if design is None:
        return None
    if not isinstance(design, dict) or design.get("batch_locator_regime") != regime or design.get("material_case_index") != case_index:
        message = "Replacement input disagrees with its canonical material-local locator."
        raise ValueError(message)
    return design


def generate_input_cases(
    config: config_service.GenerationConfig,
    case_count: int,
    *,
    case_start: int | None = None,
    storage_root: Path | str | None = None,
    progress: Callable[[Mapping[str, Any]], None] | None = None,
    existing_validation_depth: Literal["evidence", "full"] = "full",
) -> GeneratedInputBatch:
    """Generate or exactly reuse bounded cases in one canonical raw batch.

    A parameter-OOD twin whose inputs are refused is reserved and decided as failed instead, so that its slot goes on to the
    next test point; the manifest of the batch does not hold it.
    """
    requested = select_case_indices(config, case_count, case_start)
    resolved_config = _resolved_config(config)
    base = _manifest_base(config, resolved_config)
    input_generation_id = str(base["input_generation_id"])
    metadata_directory = common.paths.resolve_generation_batch_metadata_directory(config.batch_storage_name, storage_root=storage_root)
    raw_directory = common.paths.resolve_generation_cases_directory(config.batch_storage_name, storage_root=storage_root)
    lock_path = common.paths.resolve_generation_input_lock_path(config.batch_storage_name, storage_root=storage_root)
    transaction = common.paths.resolve_generation_input_transaction_directory(
        config.batch_storage_name, input_generation_id, storage_root=storage_root
    )
    staged_raw = transaction / "raw" / config.batch_storage_name / "input_generations" / input_generation_id
    staged_metadata = transaction / "meta" / config.batch_storage_name / "input_generations" / input_generation_id
    task, campaign_name, material, regime = common.paths.campaign_batch_parts(config.batch_storage_name)
    with common.locking.exclusive_file_lock(lock_path, blocking=True):
        _initialize_input_generation_metadata(config, resolved_config, storage_root=storage_root)
        if transaction.exists():
            _recover_input_transaction(
                transaction,
                staged_metadata=staged_metadata,
                staged_raw=staged_raw,
                metadata_directory=metadata_directory,
                raw_directory=raw_directory,
                input_generation_id=input_generation_id,
            )
        manifest_exists = (metadata_directory / "input_generation_manifest.json").is_file()
        records: dict[int, Mapping[str, Any]] = {}
        if manifest_exists:
            _emit_case_progress(
                progress,
                operation="canonical_input_validation",
                cases_completed=0,
                cases_total=len(requested),
                generated_cases=0,
                reused_cases=0,
            )
            published = _admit_published_inputs(config, storage_root=storage_root, validation_depth=existing_validation_depth).manifest_payload()
            records = {record["case_index"]: record for record in published["cases"]}
            base = {**base, "git_commit": published["git_commit"]}
        generated_indices = [index for index in requested if index not in records and not _is_refused_twin(raw_directory, config.case_id(index))]
        reused_count = sum(index in records for index in requested)
        _emit_case_progress(
            progress,
            operation="canonical_input_generation",
            cases_completed=reused_count,
            cases_total=len(requested),
            generated_cases=0,
            reused_cases=reused_count,
        )
        targets = [_published_case_directory(raw_directory, config.case_id(index)) for index in generated_indices]
        if blocking := [str(target) for target in targets if target.exists()]:
            message = f"Unmanifested canonical input cases block publication: {blocking}"
            raise FileExistsError(message)
        if generated_indices or not manifest_exists:  # a batch of refused twins alone still gets its manifest, without a case
            transaction.parent.mkdir(parents=True, exist_ok=True)
            transaction.mkdir()
            try:
                for generated_count, case_index in enumerate(
                    generated_indices,
                    start=1,
                ):
                    case_id = config.case_id(case_index)
                    staged_case = staged_raw / case_id
                    case_payload: dict[str, Any] = {}
                    refusal: str | None = None
                    try:
                        case_service.generate_case_input_bundle(config, case_index, staged_case)
                        case_payload = json.loads((staged_case / "case.json").read_text(encoding="utf-8"))
                    except case_service.TwinInputsRefusedError as error:
                        refusal = str(error)
                    from src.generation import generation_campaign_lifecycle as lifecycle  # noqa: PLC0415 -- campaign input publication boundary

                    subseeds = case_service.case_subseeds(config, case_index)
                    derived_seeds: dict[str, Any] = {"batch": config.seed_base, "case": config.case_seed(case_index), **subseeds}
                    canonical_design = _canonical_replacement_design(config, regime, case_index)
                    replacement = canonical_design is not None
                    replacement_design = canonical_design if canonical_design is not None else {}
                    lifecycle.reserve_candidate(
                        task,
                        campaign_name,
                        material,
                        origin="replacement" if replacement else "primary",
                        design_key=str(replacement_design["candidate_id"]) if replacement else lifecycle.primary_design_key(regime, case_index),
                        candidate_position=case_index,
                        target_slot=int(replacement_design["target_slot"]) if replacement else case_index,
                        sample={name: case_payload.get(name) for name in _SAMPLE_EVIDENCE},
                        derived_seeds=derived_seeds,
                        batch_id=str(replacement_design["parent_batch_id"]) if replacement else config.batch_id,
                        design_evidence=canonical_design,
                        expected_case_id=case_id,
                        storage_root=storage_root,
                    )
                    if refusal is None:
                        records[case_index] = _case_record(staged_case, case_payload)
                        _write_input_reference(staged_case, config.batch_storage_name, input_generation_id, records[case_index])
                    else:
                        lifecycle.decide_candidate(
                            task,
                            campaign_name,
                            material,
                            case_id,
                            **_REFUSED_TWIN_DECISION,
                            failure_class="validation",
                            detail=refusal,
                            case_input_id=None,
                            simulation_case_id=None,
                            case_hdf5_relative=None,
                            case_hdf5_sha256=None,
                            evidence={"assignment": config.case_assignment(case_index)},
                            storage_root=storage_root,
                        )
                    _emit_case_progress(
                        progress,
                        operation="canonical_input_generation",
                        cases_completed=reused_count + generated_count,
                        cases_total=len(requested),
                        generated_cases=generated_count,
                        reused_cases=reused_count,
                    )
                generated_indices = [index for index in generated_indices if index in records]
                manifest = _complete_manifest(base, records)
                common.serialization.atomic_write_json(staged_metadata / "resolved_generation_config.json", resolved_config)
                # Written last: from here on an interrupted publication is completed, not generated again.
                common.serialization.atomic_write_json(staged_metadata / "input_generation_manifest.json", manifest)
                _promote_staged_cases(staged_raw, raw_directory, [config.case_id(index) for index in generated_indices])
                common.serialization.atomic_write_json(metadata_directory / "input_generation_manifest.json", manifest)
            except BaseException:
                if not (staged_metadata / "input_generation_manifest.json").is_file():
                    shutil.rmtree(transaction)
                raise
            else:
                shutil.rmtree(transaction, ignore_errors=True)
    return GeneratedInputBatch(
        input_generation_id=input_generation_id,
        source_git_commit=str(base["git_commit"]),
        metadata_directory=metadata_directory,
        raw_directory=raw_directory,
        requested_case_indices=requested,
        case_indices=tuple(sorted(records)),
        generated_case_count=len(generated_indices),
        reused_case_count=reused_count,
    )


@contextmanager
def _generation_git_commit(git_commit: str) -> Iterator[None]:
    """Bind one exact source commit for generation and restore prior state."""
    previous = os.environ.get(source_service.GIT_COMMIT_ENVIRONMENT_VARIABLE)
    os.environ[source_service.GIT_COMMIT_ENVIRONMENT_VARIABLE] = git_commit
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(source_service.GIT_COMMIT_ENVIRONMENT_VARIABLE, None)
        else:
            os.environ[source_service.GIT_COMMIT_ENVIRONMENT_VARIABLE] = previous


def _resolve_campaign_request(
    request: CampaignInputGenerationRequest,
) -> tuple[config_service.CampaignConfig, tuple[tuple[config_service.GenerationConfig, tuple[int, ...]], ...]]:
    """Validate one request and resolve exact campaign batch membership."""
    if request.case_count is None and request.case_start is not None:
        message = "case_start requires case_count."
        raise ValueError(message)
    campaign = config_service.load_campaign_config(request.campaign_config)
    batches = campaign.batches if request.only_batch is None else (campaign.batch(request.only_batch),)
    if request.only_regime is not None:
        batches = tuple(batch for batch in batches if batch.sampling_regime == request.only_regime)
    if not batches:
        message = "Input-generation selection resolved no canonical batches."
        raise ValueError(message)
    selections = []
    for batch in batches:
        case_count = len(batch.case_indices) if request.case_count is None else request.case_count
        selections.append(
            (
                batch,
                select_case_indices(
                    batch,
                    case_count,
                    request.case_start,
                ),
            )
        )
    return campaign, tuple(selections)


def _equivalent_cli_command(
    request: CampaignInputGenerationRequest,
    campaign: config_service.CampaignConfig,
) -> tuple[str | None, str | None]:
    """Return a copyable canonical command only for a supported shared launch."""
    repository = common.paths.get_project_root().resolve()
    campaign_path = campaign.source_path.resolve()
    storage_root = Path(request.storage_root).expanduser().resolve()
    tree_mode = common.paths.source_tree_id() is not None
    owned_storage = common.paths.get_storage_root() if tree_mode else repository.parent / "storage"
    if storage_root != owned_storage.resolve():
        return None, f"The maintained Generation launcher owns the {'explicit' if tree_mode else 'sibling'} storage root."
    try:
        campaign_argument = campaign_path.relative_to(repository).as_posix()
    except ValueError:
        return None, "The maintained Generation launcher requires a campaign config in the repository."
    command = [
        "./scripts/generation",
        "inputs",
        campaign_argument,
    ]
    if request.only_batch is not None:
        command.extend(("--only-batch", str(request.only_batch)))
    if request.only_regime is not None:
        command.extend(("--only-regime", request.only_regime))
    if request.case_count is not None:
        if request.case_start is not None:
            command.extend(("--case-start", str(request.case_start)))
        command.extend(("--case-count", str(request.case_count)))
    if request.action == "dry_run":
        command.append("--dry-run")
    return shlex.join(command), None


def _ensure_campaign_plan_for_inputs(
    campaign: config_service.CampaignConfig,
    *,
    storage_root: Path | str | None,
) -> None:
    """Freeze a complete plan before reserving its first input case."""
    from src.generation import generation_campaign_lifecycle as lifecycle  # noqa: PLC0415 -- canonical reservation owner

    target_count = sum(campaign.selected_targets.values())
    if campaign.total_case_count == target_count:
        lifecycle.create_campaign(campaign, storage_root=storage_root)
        return
    if campaign.total_case_count > target_count:
        message = "Selected campaign inputs exceed the frozen material success targets."
        raise ValueError(message)
    try:
        plan = lifecycle.load_campaign_plan(campaign.profile.id, campaign.source_name, storage_root=storage_root, requested=campaign)
    except FileNotFoundError as error:
        message = "Partial canonical input preparation requires an existing complete campaign plan."
        raise FileNotFoundError(message) from error
    if plan["campaign_digest"] != campaign.campaign_digest or plan["selected_targets"] != campaign.selected_targets:
        message = "Partial canonical input preparation conflicts with the frozen campaign science."
        raise ValueError(message)
    frozen_batches = {batch["batch_name"]: batch for batch in plan["batches"]}
    for batch in campaign.batches:
        frozen = frozen_batches.get(batch.batch_name)
        if frozen is None or any(
            frozen[field] != expected
            for field, expected in (
                ("batch_id", batch.batch_id),
                ("scientific_config_digest", batch.scientific_config_digest),
                ("case_indices", list(batch.case_indices)),
                ("batch_storage_name", batch.batch_storage_name),
            )
        ):
            message = "Partial canonical input preparation conflicts with a frozen batch."
            raise ValueError(message)


def prepare_campaign_inputs(
    campaign: config_service.CampaignConfig,
    *,
    git_commit: str,
    storage_root: Path | str | None = None,
    progress: Callable[[Mapping[str, Any]], None] | None = None,
    existing_validation_depth: Literal["evidence", "full"] = "evidence",
) -> dict[str, Any]:
    """
    Materialize or admit every selected campaign case before submission.

    Parameters
    ----------
    campaign : CampaignConfig
        Exact campaign selection whose configured case membership is required.
    git_commit : str
        Lowercase source commit recorded by newly published input batches; an existing batch keeps its first commit.
    storage_root : Path | str | None, optional
        Canonical storage root, or the configured default when omitted.
    progress : Callable[[Mapping[str, Any]], None] | None, optional
        Receives bounded progress snapshots from the active generation loop.
    existing_validation_depth : {"evidence", "full"}, optional
        Integrity depth for already published immutable inputs.

    Returns
    -------
    dict[str, Any]
        Per-batch identities and aggregate generated and reused case counts.

    Raises
    ------
    ValueError
        If the source commit or selected case membership is invalid.
    FileExistsError
        If current identity evidence exists but is incomplete or invalid.

    """
    commit = source_service.validate_git_commit(git_commit)
    storage = Path(storage_root).expanduser() if storage_root is not None else None
    _ensure_campaign_plan_for_inputs(campaign, storage_root=storage)
    batches: list[dict[str, Any]] = []
    total_cases = sum(len(batch.case_indices) for batch in campaign.batches)
    completed_offset = 0
    with _generation_git_commit(commit):
        for batch_index, batch in enumerate(campaign.batches):

            def report_batch_progress(
                event: Mapping[str, Any],
                *,
                offset: int = completed_offset,
                ordinal: int = batch_index,
            ) -> None:
                if progress is None:
                    return
                progress(
                    {
                        **dict(event),
                        "cases_completed": (offset + int(event["cases_completed"])),
                        "cases_total": total_cases,
                        "batches_completed": ordinal,
                        "batches_total": len(campaign.batches),
                    }
                )

            generated = generate_input_cases(
                batch,
                len(batch.case_indices),
                case_start=batch.case_indices[0],
                storage_root=storage,
                progress=report_batch_progress,
                existing_validation_depth=existing_validation_depth,
            )
            completed_offset += len(batch.case_indices)
            batches.append(
                {
                    "batch_id": batch.batch_id,
                    "batch_storage_name": batch.batch_storage_name,
                    "input_generation_id": generated.input_generation_id,
                    "source_git_commit": generated.source_git_commit,
                    "case_indices": list(batch.case_indices),
                    "generated_case_count": generated.generated_case_count,
                    "reused_case_count": generated.reused_case_count,
                    "requested_case_count": len(batch.case_indices),
                }
            )
    return {
        "git_commit": commit,
        "selected_batch_count": len(batches),
        "generated_case_count": sum(item["generated_case_count"] for item in batches),
        "reused_case_count": sum(item["reused_case_count"] for item in batches),
        "batches": batches,
    }


def admit_campaign_inputs_with_references(
    campaign: config_service.CampaignConfig,
    *,
    git_commit: str,
    storage_root: Path | str | None = None,
    validation_depth: Literal["evidence", "full"] = "evidence",
) -> tuple[dict[str, Any], dict[str, dict[int, admission_service.InputCaseReference]]]:
    """Admit campaign inputs once and return provenance with indexed references."""
    commit = source_service.validate_git_commit(git_commit)
    storage = Path(storage_root).expanduser() if storage_root is not None else None
    batches: list[dict[str, Any]] = []
    references: dict[str, dict[int, admission_service.InputCaseReference]] = {}
    with _generation_git_commit(commit):
        for batch in campaign.batches:
            source = _admit_published_inputs(batch, storage_root=storage, validation_depth=validation_depth)
            references[batch.batch_name] = _configured_references(batch, source, storage_root=storage)
            batches.append(
                {
                    "batch_id": batch.batch_id,
                    "batch_storage_name": batch.batch_storage_name,
                    "input_generation_id": source.source_id,
                    "source_git_commit": source.manifest_payload()["git_commit"],
                    "case_indices": list(batch.case_indices),
                    "admitted_case_count": len(references[batch.batch_name]),
                }
            )
    evidence = {
        "git_commit": commit,
        "validation_depth": validation_depth,
        "selected_batch_count": len(batches),
        "admitted_case_count": sum(item["admitted_case_count"] for item in batches),
        "batches": batches,
    }
    return evidence, references


def run_campaign_input_generation(
    request: CampaignInputGenerationRequest,
) -> dict[str, Any]:
    """Plan, generate, or reuse canonical inputs for one campaign selection."""
    if not isinstance(request, CampaignInputGenerationRequest):
        message = "Campaign input generation requires CampaignInputGenerationRequest."
        raise TypeError(message)
    if request.action not in INPUT_GENERATION_ACTIONS:
        message = f"Unsupported input-generation action {request.action!r}; expected one of {INPUT_GENERATION_ACTIONS}."
        raise ValueError(message)
    campaign, selections = _resolve_campaign_request(request)
    git_commit = source_service.validate_git_commit(request.git_commit)
    storage_root = Path(request.storage_root).expanduser()
    response: dict[str, Any] = {
        "action": request.action,
        "campaign_config": str(campaign.source_path),
        "campaign_name": campaign.campaign_name,
        "source_name": campaign.source_name,
        "campaign_id": campaign.campaign_id,
        "campaign_purpose": campaign.campaign_purpose,
        "simulation_profile": campaign.profile.id,
        "input_only": True,
        "execution_status": "not_executed",
        "dry_run": request.action == "dry_run",
        "git_commit": git_commit,
        "selected_batch_count": len(selections),
        "requested_case_count": sum(len(indices) for _batch, indices in selections),
    }
    batch_results: list[dict[str, Any]] = []
    with _generation_git_commit(git_commit):
        for batch, requested in selections:
            input_plan = plan_input_cases(
                batch,
                len(requested),
                case_start=requested[0],
                storage_root=storage_root,
            )
            generated_case_count = 0
            reused_case_count = len(input_plan.reusable_case_indices)
            complete_case_indices = input_plan.reusable_case_indices
            input_generation_id: str | None = None
            if request.action == "execute":
                generated = generate_input_cases(
                    batch,
                    len(requested),
                    case_start=requested[0],
                    storage_root=storage_root,
                )
                generated_case_count = generated.generated_case_count
                reused_case_count = generated.reused_case_count
                complete_case_indices = generated.case_indices
                input_generation_id = generated.input_generation_id
            batch_results.append(
                {
                    "batch_name": batch.batch_name,
                    "batch_id": batch.batch_id,
                    "batch_storage_name": batch.batch_storage_name,
                    "batch_identity": batch.batch_identity,
                    "simulation_profile": batch.profile.id,
                    "campaign_purpose": str(batch.scientific_values["campaign_purpose"]),
                    "material_family": batch.material_family,
                    "sampling_regime": batch.sampling_regime,
                    "requested_case_indices": list(requested),
                    "requested_case_range": [requested[0], requested[-1]],
                    "requested_case_count": len(requested),
                    "reusable_case_indices": list(input_plan.reusable_case_indices),
                    "reused_case_count": reused_case_count,
                    "missing_case_indices": list(input_plan.missing_case_indices),
                    "generated_case_count": generated_case_count,
                    "would_generate_case_count": len(input_plan.missing_case_indices),
                    "complete_manifest_case_indices": list(complete_case_indices),
                    "estimated_storage_bytes": input_plan.estimated_storage_bytes,
                    "raw_batch_root": str(input_plan.raw_directory),
                    "raw_case_paths": [str(_published_case_directory(input_plan.raw_directory, batch.case_id(index))) for index in requested],
                    "manifest": str(input_plan.metadata_directory / "input_generation_manifest.json"),
                    "input_generation_id": input_generation_id,
                }
            )
    equivalent_command, equivalent_blocker = _equivalent_cli_command(request, campaign)
    response.update(
        {
            "estimated_storage_bytes": sum(int(item["estimated_storage_bytes"]) for item in batch_results),
            "generated_case_count": sum(int(item["generated_case_count"]) for item in batch_results),
            "reused_case_count": sum(int(item["reused_case_count"]) for item in batch_results),
            "batches": batch_results,
            "equivalent_cli_command": equivalent_command,
        }
    )
    if equivalent_blocker is not None:
        response["equivalent_cli_command_blocker"] = equivalent_blocker
    if len(batch_results) == 1:
        response.update(batch_results[0])
    return response
