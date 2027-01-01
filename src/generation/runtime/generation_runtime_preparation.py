"""Prepare isolated runtime workspaces from deterministic scientific case bundles.

Responsibilities:
  - Create one case workspace beneath the scratch root
  - Copy one admitted raw case.json, or one explicit generated bundle's, and render its verified stored inputs into the COMSOL CSV files
  - Render the changed inputs of a replay with the identities they produce
  - Copy a digest-verified COMSOL model
  - Preserve cleanup boundaries when preparation fails

Design principles:
  - Scientific bundle construction and CSV rendering remain owned by the cases package
  - Every rendered CSV matches its case identity before COMSOL can start
  - Workspace creation and template copying remain runtime concerns

This module does NOT:
  - Execute COMSOL, convert outputs, or publish canonical case results
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src import common
from src.generation.cases import generation_cases_case as case_service
from src.generation.cases import generation_cases_config as config_contract
from src.generation.cases import generation_cases_input as input_service

from . import generation_runtime_comsol as comsol_service
from . import generation_runtime_workspace as workspace_service

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from src.generation.cases import generation_cases_admission as admission_service


@dataclass(frozen=True, slots=True)
class PreparedCase:
    """One isolated work directory containing adapters and a model copy."""

    bundle: case_service.CaseBundle
    work_directory: Path
    work_root: Path
    storage_root: Path
    input_generation_id: str
    canonical_raw_directory: Path
    model_path: Path
    exports_directory: Path
    runtime_directory: Path
    comsol_directory: Path


class CasePreparationError(RuntimeError):
    """Report a preparation failure together with the case workspace to clean up."""

    def __init__(self, message: str, *, work_directory: Path, work_root: Path) -> None:
        """Initialize one preparation error with its workspace."""
        super().__init__(message)
        self.work_directory = work_directory
        self.work_root = work_root


def _require_template_digest(path: Path, expected_sha256: str, *, message: str) -> None:
    """Require one template copy to retain its preflight digest."""
    if common.serialization.file_sha256(path) != expected_sha256:
        raise RuntimeError(message)


def _resolve_raw_source(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path,
    input_generation_id: str | None,
) -> admission_service.InputCaseReference:
    """Return the admitted raw case reference to materialize, bound to its recorded input generation."""
    case_id = config.case_id(case_index)
    try:
        return (
            input_service.admit_configured_input_case(
                config,
                case_index,
                storage_root=storage_root,
            )
            if input_generation_id is None
            else input_service.admit_persisted_input_case(
                config,
                case_index,
                input_generation_id,
                storage_root=storage_root,
            )
        )
    except (FileNotFoundError, FileExistsError, OSError, RuntimeError, TypeError, ValueError) as error:
        message = (
            f"Canonical input readiness is required before worker execution for {case_id}; "
            f"prepare canonical inputs through ./scripts/generation before worker execution. Cause: {error}"
        )
        raise RuntimeError(message) from error


def _materialize_raw_bundle(
    config: config_contract.GenerationConfig,
    case_index: int,
    work_directory: Path,
    *,
    storage_root: Path,
    input_generation_id: str | None,
) -> tuple[case_service.CaseBundle, str, Path]:
    """Copy one admitted raw case.json into isolated scratch and render its verified COMSOL CSV files beside it."""
    reference = _resolve_raw_source(
        config,
        case_index,
        storage_root=storage_root,
        input_generation_id=input_generation_id,
    )
    bundle = _materialize_bundle(config.case_id(case_index), reference.case_directory, work_directory, store_identity=reference.store_identity)
    return bundle, reference.source_id, reference.case_directory.resolve()


def _materialize_bundle(
    case_id: str,
    source_directory: Path,
    work_directory: Path,
    *,
    store_identity: case_service.InputStoreIdentity,
) -> case_service.CaseBundle:
    """Copy one case.json of ``case_id`` into isolated scratch and render its verified COMSOL CSV files beside it."""
    source_case_json = source_directory / "case.json"
    payload = json.loads(source_case_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        message = f"Case payload is invalid: {source_directory}"
        raise TypeError(message)
    case_service.validate_case_payload_schema(payload)
    if payload["case_id"] != case_id:
        message = f"Case payload belongs to {payload['case_id']!r}, not {case_id}: {source_directory}"
        raise ValueError(message)
    target_case_json = work_directory / "case.json"
    shutil.copy2(source_case_json, target_case_json)
    if source_case_json.read_bytes() != target_case_json.read_bytes():
        message = f"Case.json changed during scratch materialization: {source_case_json}"
        raise RuntimeError(message)
    case_service.materialize_case_inputs(source_directory, work_directory, payload, store_identity=store_identity)
    return case_service.CaseBundle(
        directory=work_directory,
        case_id=case_id,
        case_input_id=str(payload["case_input_id"]),
        simulation_case_id=str(payload["simulation_case_id"]),
        case_payload=payload,
    )


def prepare_case_work_directory(
    config: config_contract.GenerationConfig,
    case_index: int,
    *,
    storage_root: Path | str | None = None,
    work_root: Path | str | None = None,
    input_generation_id: str | None = None,
) -> PreparedCase:
    """
    Prepare a fresh case directory beside a digest-verified disposable model.

    A supplied input-generation identity selects an already admitted persisted
    input source, as campaign cases do. Without it the case is bound to the
    exact active source commit.
    """
    return _prepare_work_directory(
        config,
        lambda work_directory, storage: _materialize_raw_bundle(
            config,
            case_index,
            work_directory,
            storage_root=storage,
            input_generation_id=input_generation_id,
        ),
        storage_root=storage_root,
        work_root=work_root,
    )


def prepare_bundle_work_directory(
    config: config_contract.GenerationConfig,
    bundle_directory: Path | str,
    *,
    storage_root: Path | str | None = None,
    work_root: Path | str | None = None,
) -> PreparedCase:
    """
    Prepare a fresh case directory from one explicit generated bundle (case.json and inputs.h5) instead of an admitted Source input.

    The bundle must belong to ``config``'s batch and its rendered CSV files must match its case identities. The returned
    case's ``input_generation_id`` is the bundle's ``case_input_id`` and its ``canonical_raw_directory`` is the bundle
    directory, because no input generation or raw Source publication exists for it.
    """
    directory = Path(bundle_directory).expanduser().resolve()
    case_json = directory / "case.json"
    if case_json.is_symlink() or not case_json.is_file():
        message = f"Explicit case bundle has no regular case.json: {directory}"
        raise FileNotFoundError(message)
    payload = json.loads(case_json.read_text(encoding="utf-8"))
    if payload.get("batch_id") != config.batch_id:
        message = f"Explicit case bundle belongs to batch {payload.get('batch_id')!r}, not {config.batch_id}: {directory}"
        raise ValueError(message)
    case_id = config.case_id(int(payload["case_index"]))

    def materialize(work_directory: Path, _storage: Path) -> tuple[case_service.CaseBundle, str, Path]:
        # Generated in this step, the bundle has no recorded store identity; its rendered CSV identities still bind it.
        identity = case_service.measure_input_store(directory)
        bundle = _materialize_bundle(case_id, directory, work_directory, store_identity=identity)
        return bundle, bundle.case_input_id, directory

    return _prepare_work_directory(config, materialize, storage_root=storage_root, work_root=work_root)


def prepare_replay_work_directory(
    config: config_contract.GenerationConfig,
    reference: admission_service.InputCaseReference,
    inputs: case_service.StoredCaseInputs,
    schedule_diagnostics: Mapping[str, Any],
    *,
    storage_root: Path | str | None = None,
    work_root: Path | str | None = None,
) -> PreparedCase:
    """
    Prepare a fresh case directory from the inputs a replay derived from one admitted case.

    The workspace holds the case.json of ``reference`` with the given ``schedule_diagnostics``, the template of ``config`` and the
    file and case identities of the rendered ``inputs``; unchanged inputs and template therefore keep every identity of the stored case.
    """

    def materialize(work_directory: Path, _storage: Path) -> tuple[case_service.CaseBundle, str, Path]:
        payload = reference.case_payload()
        rendered = case_service.render_input_files(inputs, payload["input_contract"])
        payload["schedule_diagnostics"] = dict(schedule_diagnostics)
        payload["template"] = {
            "relative_path": config.template_relative_path,
            "filename": config.template_path.name,
            "sha256": config.template_sha256,
        }
        payload["input_files"] = {name: {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)} for name, data in rendered.items()}
        payload["case_input_id"] = case_service.compute_case_input_id(payload)
        payload["simulation_case_id"] = case_service.compute_simulation_case_id(payload)
        common.serialization.atomic_write_json(work_directory / "case.json", payload)
        for name, data in rendered.items():
            common.serialization.atomic_write_bytes(work_directory / name, data)
        bundle = case_service.CaseBundle(
            directory=work_directory,
            case_id=reference.case_id,
            case_input_id=payload["case_input_id"],
            simulation_case_id=payload["simulation_case_id"],
            case_payload=payload,
        )
        return bundle, reference.source_id, reference.case_directory.resolve()

    return _prepare_work_directory(config, materialize, storage_root=storage_root, work_root=work_root)


def _prepare_work_directory(
    config: config_contract.GenerationConfig,
    materialize: Callable[[Path, Path], tuple[case_service.CaseBundle, str, Path]],
    *,
    storage_root: Path | str | None,
    work_root: Path | str | None,
) -> PreparedCase:
    """Create the workspace, materialize the case through ``materialize``, and copy the digest-verified model beside it."""
    _require_template_digest(
        config.template_path,
        config.template_sha256,
        message=f"COMSOL template changed after configuration preflight: {config.template_path}",
    )
    storage = workspace_service.resolve_storage_root(storage_root, create=True)
    work_directory, root = workspace_service.create_case_workspace(storage_root=storage, work_root=work_root)
    model_path = work_directory / comsol_service.WORK_MODEL_FILENAME
    try:
        bundle, admitted_input_generation_id, canonical_raw_directory = materialize(work_directory, storage)
        shutil.copyfile(config.template_path, model_path)
        _require_template_digest(
            model_path,
            config.template_sha256,
            message=f"Copied COMSOL template digest mismatch in {work_directory}.",
        )
        exports_directory = work_directory / config.scientific_values["output_contract"]["exports_root"]
        runtime_directory = work_directory / "runtime"
        exports_directory.mkdir()
        runtime_directory.mkdir()
        comsol_directory = comsol_service.create_scratch_directories(work_directory)
        _require_template_digest(
            config.template_path,
            config.template_sha256,
            message=f"Source COMSOL template changed during case preparation: {config.template_path}",
        )
    except BaseException as error:
        message = f"Could not prepare isolated case workspace {work_directory}: {error}"
        raise CasePreparationError(message, work_directory=work_directory, work_root=root) from error
    return PreparedCase(
        bundle=bundle,
        work_directory=work_directory,
        work_root=root,
        storage_root=storage,
        input_generation_id=admitted_input_generation_id,
        canonical_raw_directory=canonical_raw_directory,
        model_path=model_path,
        exports_directory=exports_directory,
        runtime_directory=runtime_directory,
        comsol_directory=comsol_directory,
    )
