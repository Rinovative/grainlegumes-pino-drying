"""Persist one campaign's immutable plan and append-only material candidates.

Responsibilities:
  - Bind a task/name to one fully resolved scientific plan and its name-independent seed key
  - Reserve material-local case IDs durably before case execution
  - Record distinct operational attempts and terminal candidate decisions
  - Require a solver attempt's reason to be the runtime's typed stop reason (stalled, timed_out, solver_error) or unclassified
  - Own the attempt reasons the campaign decides as failed by itself (typed solver stops, negative_water_state,
    transient_early_end, transient_final_status_out_of_range and transient_target_disagreement)
  - Derive deterministic selected-success membership from canonical evidence
  - Pre-register a Dataset plan's minimum success rate per material at creation and append later explicit lowerings with their reason,
    each as one atomic numbered record of the material
  - Report each original batch's material rate, its material's amendment history and decided counts and whether it is stopped
  - Resolve the execution batch that carries each reserved candidate's scheduler and input identity
  - Derive a batch's next replacement (the next unused point of its own design with the OOD unit and tail of the slot it
    fills), or raise one exception when its deficit is closed or its material's rate stops it
  - Rebuild a published replacement from frozen records alone, also of a Source whose former design recipe admits no new draw
  - Freeze an authored point list (digest, authored and canonical points, support-batch assignment) and refuse a plan whose
    recipe or digest disagrees, or whose authored points, support batches, seeds or assignments differ from their
    rederivation; a point list admits no replacement, rate stop or amendment
  - Reserve a point-list case only as the primary of one frozen point, with its canonical design key and frozen case ID

Design principles:
  - Candidate IDs are never recycled after a failure
  - Immutable records live in their scientific case's _record/ folder, outside controller state
  - An immutable record is staged in the campaign's record staging area below .state/, which no reader enumerates, and
    linked to its name on the same filesystem; it never replaces one, and a second writer must hold identical bytes or
    gets an ImmutableRecordConflictError naming the record
  - A reservation survives interruption and is reconciled before new allocation

This module does NOT:
  - Sample fields, submit Slurm jobs, convert COMSOL output, or package Datasets
  - Rewrite recorded campaign runs or delete unsuccessful case evidence
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src import common
from src.generation.cases import generation_cases_sampling as sampling_service
from src.generation.cases import generation_cases_seeding as seeding
from src.generation.cases import generation_cases_selection as selection_service
from src.generation.contracts import generation_contracts_campaign_identity as identity
from src.generation.contracts import generation_contracts_material_registry as material_registry
from src.generation.publication import generation_publication_storage as storage_service

_SHA256: Final = re.compile(r"[0-9a-f]{64}\Z")
_ORIGINS: Final = frozenset({"primary", "replacement"})
_ATTEMPT_CLASSES: Final = frozenset({"solver", "validation", "submission", "license", "filesystem", "publication", "controller"})
_ATTEMPT_SCHEMA_KIND: Final = "generation_candidate_attempt"
# A solver attempt's reason is the runtime's own classification of the stop (its RuntimeFailureReason) or ``unclassified``.
RUNTIME_SOLVER_REASONS: Final = frozenset({"stalled", "timed_out", "solver_error"})
UNCLASSIFIED_SOLVER_REASON: Final = "unclassified"
# The (class, reason) pairs of a non-retryable attempt that the campaign decides as failed by itself: a runtime-stopped
# solve and a conversion that found a negative stored water state, an unreached target before the horizon, a final wet
# fraction outside its physical range or a final status that contradicts its stored series. Every other failure waits
# for an explicit decision.
AUTOMATIC_FAILURE_REASONS: Final = frozenset(
    {
        *(("solver", reason) for reason in RUNTIME_SOLVER_REASONS),
        ("validation", storage_service.NegativeWaterStateError.reason_code),
        ("validation", storage_service.TransientEarlyEndError.reason_code),
        ("validation", storage_service.TransientFinalStatusOutOfRangeError.reason_code),
        ("validation", storage_service.TransientTargetDisagreementError.reason_code),
    }
)
# The reason a point-list run settles blocked once every point is decided: a point keeps a recorded failure that no replacement covers.
POINT_LIST_FAILURE_REASON: Final = "point_list_point_failed"
_AMENDMENT_SCHEMA_KIND: Final = "generation_minimum_success_rate_amendment"
_REPLACEMENT_DESIGN_SCHEMA_KIND: Final = "generation_source_replacement_design"
_REPLACEMENT_DESIGN_KEYS: Final = frozenset(
    {
        "schema_kind",
        "parent_batch_id",
        "parent_scientific_config_digest",
        "parent_failed_case_id",
        "candidate_id",
        "candidate_ordinal",
        "design_index",
        "target_slot",
        "material_case_index",
        "batch_locator_regime",
    }
)
_AMENDMENT_SOURCES: Final = frozenset({"plan", "explicit"})
# A material without a recorded amendment, in a campaign without a Dataset plan, stops at its first terminal failure.
DEFAULT_MINIMUM_SUCCESS_RATE: Final = 1.0
_EPOCH_OWNED_FIELDS: Final = frozenset(
    {"schema_kind", "campaign_run_id", "campaign_digest", "epoch_index", "first_submission_index", "previous_sha256"}
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.generation.cases import generation_cases_config as config_service


class NoReplacementError(RuntimeError):
    """The batch needs or admits no replacement now: its success deficit is closed or its minimum success rate stops it."""


class ImmutableRecordConflictError(FileExistsError):
    """A writer of an immutable campaign record holds other bytes than the record already published at ``path``."""

    def __init__(self, message: str, *, path: Path) -> None:
        """Keep the conflicting record's path, so a caller can tell the conflict of one known record from any other."""
        super().__init__(message)
        self.path = path


def _read_json(path: Path) -> dict[str, Any]:
    """Read one required immutable object without following a final symlink."""
    if path.is_symlink() or not path.is_file():
        msg = f"Required campaign evidence is missing or unsafe: {path}."
        raise FileNotFoundError(msg)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        msg = f"Campaign evidence must contain one JSON object: {path}."
        raise ValueError(msg)  # noqa: TRY004 -- invalid persisted JSON evidence is reported by the established ValueError contract
    return value


def _require_real_staging(staging: Path, *, area: Path) -> None:
    """Reject a record staging area that is, or lies below, a symlink inside the stage area ``area``."""
    if any(directory.is_symlink() for directory in (staging, *staging.parents) if directory.is_relative_to(area)):
        msg = f"Record staging {staging} is or lies below a symlink; an immutable record is staged only inside the stage's .state/."
        raise ValueError(msg)


def _write_new_json(root: Path, path: Path, value: Mapping[str, Any]) -> None:
    """Publish one immutable JSON record of the campaign at ``root`` without ever replacing a file; reject conflicting bytes.

    The flushed record is staged in the campaign's record staging area below the stage's ``.state/``, which no reader
    enumerates, and hard-linked to its name, so its own directory never holds anything but final names and a writer
    that dies leaves its temporary only there. The file server refuses an existing name, whatever this client's cached
    view of the directory, so concurrent writers never replace each other: the later one compares bytes.
    """
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8") + b"\n"
    staging = common.paths.resolve_generation_record_staging_directory(root)
    _require_real_staging(staging, area=root.parent.parent)  # before mkdir, which would create below a symlink's target
    staging.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    _require_real_staging(staging, area=root.parent.parent)
    if staging.stat().st_dev != path.parent.stat().st_dev:
        msg = f"Record staging {staging} and {path.parent} are on different filesystems; an immutable record is published by a hard link."
        raise RuntimeError(msg)
    descriptor, temporary = tempfile.mkstemp(dir=staging, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    except FileExistsError as error:
        if path.is_symlink() or path.read_bytes() != encoded:
            msg = f"Immutable campaign evidence conflicts at {path}."
            raise ImmutableRecordConflictError(msg, path=path) from error
    finally:
        Path(temporary).unlink(missing_ok=True)
    with contextlib.suppress(OSError):  # best effort, as for atomic replacement: not every filesystem syncs a directory
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def _require_attempt_contract(attempt: Mapping[str, Any], *, label: object) -> None:
    """Reject an attempt record of another schema or a solver attempt without a typed runtime reason."""
    if attempt.get("schema_kind") != _ATTEMPT_SCHEMA_KIND or (
        attempt.get("class") == "solver" and attempt.get("reason_code") not in {*RUNTIME_SOLVER_REASONS, UNCLASSIFIED_SOLVER_REASON}
    ):
        msg = f"Candidate attempt is not a {_ATTEMPT_SCHEMA_KIND} record with a typed solver reason: {label}."
        raise ValueError(msg)


def _root(task: str, campaign_name: str, storage_root: Path | str | None) -> Path:
    """Resolve and contain one campaign root without aliasing an existing symlink, and admit its ``_record/`` before any use."""
    root = common.paths.resolve_generation_campaign_directory(task, campaign_name, storage_root=storage_root)
    storage = common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
    if not root.resolve(strict=False).is_relative_to(storage) or any(
        path.is_symlink() for path in (root, *root.parents) if path.is_relative_to(storage)
    ):
        msg = f"Campaign path is outside its storage root or is a symlink: {root}."
        raise ValueError(msg)
    common.paths.admit_generation_campaign_record_directory(root)
    return root


def _controller_lock(root: Path) -> Path:
    """Return the lock anchor that serializes writers of one campaign's plan and candidates."""
    return common.paths.resolve_generation_controller_lock_path(root)


def _epochs_directory(root: Path) -> Path:
    """Return the execution-epoch directory of one campaign."""
    return common.paths.resolve_generation_epochs_directory(common.paths.resolve_generation_execution_directory(root))


def _source_records(campaign: config_service.CampaignConfig) -> list[dict[str, str]]:
    """Bind exact submitted YAML bytes separately from resolved science."""
    root = common.paths.get_project_root().resolve()
    records: list[dict[str, str]] = []
    for authored_path in campaign.source_files:
        if authored_path.is_symlink():
            msg = f"Campaign source is a symlink: {authored_path}."
            raise ValueError(msg)
        source_path = authored_path.resolve(strict=True)
        if not source_path.is_relative_to(root):
            msg = f"Campaign source is outside the repository: {source_path}."
            raise ValueError(msg)
        source_bytes = source_path.read_bytes()
        records.append(
            {
                "relative_path": source_path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(source_bytes).hexdigest(),
                "content": source_bytes.decode("utf-8"),
            }
        )
    return records


def _plan_ood_units(plan: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the ordered units that identify a plan's parameter-OOD designs; neither the former recipe nor a point list has any."""
    batches = plan["batches"] if plan["design_recipe"] == sampling_service.DESIGN_RECIPE else ()
    policies = [batch["scientific_values"]["parameter_ood"] for batch in batches if batch["sampling_regime"] == "parameter_ood"]
    return tuple(str(unit["unit_id"]) for unit in policies[0]["eligible_units"]) if policies else ()


def _plan_seed_key(plan: Mapping[str, Any]) -> str:
    """Recompute the scientific seed key from the plan fields it is derived from."""
    return seeding.campaign_seed_key(
        task=str(plan["task"]),
        designs=plan["original_design_sizes"],
        domain_profile=str(plan["domain_profile"]),
        design_recipe=str(plan["design_recipe"]),
        seed_base=int(plan["root_seed"]),
        purpose=str(plan["campaign_purpose"]),
        point_list_sha256=str(plan["point_list"]["sha256"]) if "point_list" in plan else None,
        ood_units=_plan_ood_units(plan),
    )


def _require_design_recipe(plan: Mapping[str, Any]) -> None:
    """Refuse a frozen plan whose recipe, point-list digest or point-list derivation disagrees with its batches.

    A Sobol plan holds no point list; a point-list plan holds the canonical list under its digest, and its authored list,
    batches, seeds and assignments are exactly what the loader derives from that list (``require_frozen_point_list``).
    """
    from src.generation.cases import generation_cases_config as config_service  # noqa: PLC0415 -- runtime-only point-list derivation

    recipe, points = plan.get("design_recipe"), plan.get("point_list")
    recipes = {batch["scientific_values"]["sampling"]["recipe"] for batch in plan["batches"]}
    if recipe in sampling_service.SOBOL_DESIGN_RECIPES and points is None and recipes == {recipe}:
        return
    if recipe != sampling_service.POINT_LIST_DESIGN_RECIPE or not isinstance(points, dict) or recipes != {recipe}:
        msg = f"Frozen campaign plan has an unsupported or inconsistent design recipe {recipe!r}."
        raise ValueError(msg)
    canonical = points.get("canonical")
    if not isinstance(canonical, list) or common.serialization.canonical_json_sha256(canonical) != points.get("sha256"):
        msg = "Frozen campaign plan point list disagrees with its digest."
        raise ValueError(msg)
    config_service.require_frozen_point_list(
        points,
        plan["batches"],
        materials_in_order=plan["materials"],
        designs=plan["original_design_sizes"],
        root_seed=int(plan["root_seed"]),
        profile_id=str(plan["task"]),
    )


def primary_design_key(sampling_regime: str, case_index: int) -> str:
    """Return the design key of a primary reservation: its batch's design kind and its material-local case index."""
    return f"{sampling_regime}:{case_index}"


def _require_unique_execution_keys(batches: Sequence[Mapping[str, Any]]) -> None:
    """Fail closed unless every frozen batch owns a distinct ``<material>-<regime>`` execution key."""
    keys = [common.paths.generation_execution_key(str(batch["batch_storage_name"])) for batch in batches]
    if len(keys) != len(set(keys)):
        msg = "Campaign batches must have unique material-regime execution keys."
        raise ValueError(msg)


def _resolved_plan(campaign: config_service.CampaignConfig) -> dict[str, Any]:
    """Capture every case-generating value required for independent inspection."""
    plan: dict[str, Any] = {
        "schema_kind": "generation_source_campaign_plan",
        "task": campaign.profile.id,
        "campaign_name": campaign.campaign_name,
        "source_name": campaign.source_name,
        "source_label": campaign.source_label,
        "authored_value": None if campaign.authored_value is None else copy.deepcopy(dict(campaign.authored_value)),
        "campaign_digest": campaign.campaign_digest,
        "campaign_purpose": campaign.campaign_purpose,
        "domain_profile": campaign.domain_profile,
        "campaign_id": campaign.campaign_id,
        "root_seed": campaign.root_seed,
        "seed_key": "",
        "design_recipe": campaign.design_recipe,
        "selected_targets": dict(campaign.selected_targets),
        "original_design_sizes": copy.deepcopy(campaign.designs),
        "materials": list(campaign.material_inventory),
        "source_registry": copy.deepcopy(campaign.source_registry),
        "scientific_overrides": dict(campaign.scientific_overrides or {}),
        "producer_identity": dict(campaign.producer_identity or {}),
        "execution_overrides": dict(campaign.execution_overrides or {}),
        "total_case_count": campaign.total_case_count,
        "duplicate_case_input_policy": campaign.duplicate_case_input_policy,
        "batches": [
            {
                "batch_name": batch.batch_name,
                "batch_id": batch.batch_id,
                "scientific_config_digest": batch.scientific_config_digest,
                "case_input_config_digest": batch.case_input_config_digest,
                "material_family": batch.material_family,
                "sampling_regime": batch.sampling_regime,
                "case_indices": list(batch.case_indices),
                "seed_base": batch.seed_base,
                "batch_identity": batch.batch_identity,
                "batch_storage_name": batch.batch_storage_name,
                "assignments": {str(index): assignment for index, assignment in batch.assignments.items()},
                "scientific_values": batch.scientific_values,
                "execution_values": batch.execution_values,
            }
            for batch in campaign.batches
        ],
        "execution_values": copy.deepcopy(campaign.execution_values),
        "source_files": _source_records(campaign),
        "template": {"relative_path": campaign.template_relative_path, "sha256": campaign.template_sha256},
    }
    if campaign.point_list is not None:
        plan["point_list"] = copy.deepcopy(dict(campaign.point_list))
    plan["seed_key"] = _plan_seed_key(plan)
    _require_unique_execution_keys(plan["batches"])
    return plan


def create_campaign(
    campaign: config_service.CampaignConfig,
    *,
    storage_root: Path | str | None = None,
) -> Path:
    """Create or reattach to a same-name, same-science campaign.

    A Dataset plan's ``minimum_success_rate`` is pre-registered only when the
    campaign is created, once per material; reattaching must repeat it exactly.
    """
    root = _root(campaign.profile.id, campaign.source_name, storage_root)
    plan_path = common.paths.resolve_generation_campaign_plan_path(root)
    expected = _resolved_plan(campaign)
    with common.locking.exclusive_file_lock(_controller_lock(root), blocking=True):
        if plan_path.exists():
            observed = load_campaign_plan(campaign.profile.id, campaign.source_name, storage_root=storage_root, requested=campaign)
            identity.assert_campaign_semantics(campaign.source_name, campaign.campaign_digest, str(observed.get("campaign_digest")))
            if (
                observed.get("task") != campaign.profile.id
                or observed.get("selected_targets") != expected["selected_targets"]
                or observed.get("seed_key") != expected["seed_key"]
            ):
                msg = f"Campaign {campaign.source_name!r} conflicts with its frozen task or success targets."
                raise ValueError(msg)
            observed_batches = [(item.get("batch_name"), item.get("scientific_config_digest")) for item in observed.get("batches", [])]
            expected_batches = [(item["batch_name"], item["scientific_config_digest"]) for item in expected["batches"]]
            if observed_batches != expected_batches:
                msg = f"Campaign {campaign.source_name!r} conflicts with its frozen case design."
                raise ValueError(msg)
        else:
            # Register before the plan so an interrupted creation retries into the same state.
            _register_authored_rate(root, expected, _authored_rate(campaign), storage_root=storage_root)
            _write_new_json(root, plan_path, expected)
    return root


def load_campaign_plan(
    task: str,
    campaign_name: str,
    *,
    storage_root: Path | str | None = None,
    requested: config_service.CampaignConfig | None = None,
) -> dict[str, Any]:
    """Read the frozen resolved plan without reopening mutable YAML, with every material's rate history validated against it.

    This is the one reader of ``campaign_plan.json``, so every reopen path (reattachment, partial input preparation,
    continuation, feeding, status, sealing, Dataset evidence) fails closed on lost or malformed rate evidence. A caller
    that reopens the campaign for a requested configuration passes it as ``requested``: the minimum success rate is
    outside the campaign digest, so its authored rate must equal the frozen plan's. Each amendment record is one atomic
    file, so the validation needs no lock.
    """
    root = _root(task, campaign_name, storage_root)
    plan = _read_json(common.paths.resolve_generation_campaign_plan_path(root))
    if plan.get("schema_kind") != "generation_source_campaign_plan":
        msg = f"Unsupported frozen campaign plan: {root}."
        raise ValueError(msg)
    if (
        plan.get("task") != task
        or plan.get("source_name") != campaign_name
        or identity.source_name(str(plan.get("source_label") or plan.get("campaign_name")), str(plan.get("campaign_digest"))) != campaign_name
    ):
        msg = f"Frozen campaign plan disagrees with its directory: {root}."
        raise ValueError(msg)
    if plan.get("design_recipe") not in {*sampling_service.SOBOL_DESIGN_RECIPES, sampling_service.POINT_LIST_DESIGN_RECIPE}:
        msg = f"Source {campaign_name!r} records no supported design recipe: {plan.get('design_recipe')!r}."
        raise ValueError(msg)
    if plan.get("seed_key") != _plan_seed_key(plan):
        msg = f"Frozen campaign plan seed key disagrees with its scientific design: {root}."
        raise ValueError(msg)
    _require_unique_execution_keys(plan["batches"])
    _require_design_recipe(plan)
    if requested is not None and (rate := _authored_rate(requested)) != (frozen_rate := _plan_rate(plan)):
        raise _rate_conflict(campaign_name, frozen_rate, rate)
    for material in _plan_materials(plan):
        _material_amendments(plan, material, storage_root=storage_root)
    return plan


def _campaign_parts(manifest: Mapping[str, Any]) -> tuple[str, str]:
    """Return the task and Source name of a canonical campaign handle; execution epochs exist for no other handle."""
    parts = common.paths.campaign_run_parts(str(manifest["campaign_run_id"]))
    if parts is None:
        msg = "Execution epochs are reserved for canonical campaigns."
        raise ValueError(msg)
    return parts


def _validate_execution_epoch(
    record: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    index: int,
    previous_sha: str | None,
    previous_start: int | None,
) -> None:
    """Check one epoch before either admitting or publishing its immutable bytes."""
    if (
        record.get("schema_kind") != "generation_campaign_execution_epoch"
        or record.get("campaign_run_id") != manifest["campaign_run_id"]
        or record.get("campaign_digest") != manifest["campaign_digest"]
        or record.get("epoch_index") != index
        or record.get("previous_sha256") != previous_sha
    ):
        msg = "Campaign execution epoch disagrees with its immutable lineage."
        raise ValueError(msg)
    if record.get("execution_config_digest") != common.serialization.canonical_json_sha256(record.get("execution_values")):
        msg = "Campaign execution epoch has a changed execution contract."
        raise ValueError(msg)
    start = record.get("first_submission_index")
    if not isinstance(record.get("submission_config"), dict) or type(start) is not int:
        msg = "Campaign execution epoch lacks its submission contract."
        raise ValueError(msg)
    if start < 1 or start > len(manifest["submissions"]) + 1:
        msg = "Campaign execution epoch points outside persisted submissions."
        raise ValueError(msg)
    if previous_start is not None and start < previous_start:
        msg = "Campaign execution epoch submission bounds overlap."
        raise ValueError(msg)


def execution_epochs(manifest: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Admit epochs with nondecreasing starts; later equal-start epochs supersede idle ones."""
    storage = Path(str(manifest["remote_storage_root"]))
    directory = _epochs_directory(_root(*_campaign_parts(manifest), storage))
    if not directory.exists():
        return ()
    if directory.is_symlink() or not directory.is_dir():
        msg = "Campaign execution-epoch directory is unsafe."
        raise ValueError(msg)
    paths = sorted(directory.iterdir())
    records: list[dict[str, Any]] = []
    previous_sha: str | None = None
    for index, path in enumerate(paths, start=1):
        if path.name != f"epoch_{index:04d}.json":
            msg = "Campaign execution epochs must be contiguous immutable records."
            raise ValueError(msg)
        record = _read_json(path)
        _validate_execution_epoch(
            record,
            manifest,
            index=index,
            previous_sha=previous_sha,
            previous_start=None if not records else int(records[-1]["first_submission_index"]),
        )
        previous_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(record)
    return tuple(records)


def append_execution_epoch(manifest: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """Persist a source/resource binding only for the next unsent submission."""
    if _EPOCH_OWNED_FIELDS.intersection(record):
        msg = "Execution epoch caller cannot override generated identity or submission boundaries."
        raise ValueError(msg)
    root = _root(*_campaign_parts(manifest), Path(str(manifest["remote_storage_root"])))
    previous = execution_epochs(manifest)
    previous_path = _epochs_directory(root) / f"epoch_{len(previous):04d}.json"
    previous_sha = None if not previous else hashlib.sha256(previous_path.read_bytes()).hexdigest()
    next_submission_index = len(manifest["submissions"]) + 1
    payload = {
        **record,
        "schema_kind": "generation_campaign_execution_epoch",
        "campaign_run_id": manifest["campaign_run_id"],
        "campaign_digest": manifest["campaign_digest"],
        "epoch_index": len(previous) + 1,
        "first_submission_index": next_submission_index,
        "previous_sha256": previous_sha,
    }
    _validate_execution_epoch(
        payload,
        manifest,
        index=len(previous) + 1,
        previous_sha=previous_sha,
        previous_start=None if not previous else int(previous[-1]["first_submission_index"]),
    )
    path = _epochs_directory(root) / f"epoch_{len(previous) + 1:04d}.json"
    _write_new_json(root, path, payload)
    return payload


def campaign_with_execution(campaign: config_service.CampaignConfig, execution_values: Mapping[str, Any]) -> config_service.CampaignConfig:
    """Apply an admitted execution binding without changing frozen science."""
    values = copy.deepcopy(dict(execution_values))
    return replace(
        campaign,
        execution_values=values,
        batches=tuple(replace(batch, execution_values=copy.deepcopy(values)) for batch in campaign.batches),
    )


def _cases_directory(root: Path, material: str) -> Path:
    """Return the material directory of one campaign, its case namespace beside the reserved ``_record/``."""
    return common.paths.resolve_generation_campaign_material_directory(root, material)


def _reservations(root: Path, material: str) -> list[dict[str, Any]]:
    """Read every reservation of a material from its case directories; gaps, strays, and conflicts fail closed."""
    directory = _cases_directory(root, material)
    if not directory.exists():
        return []
    if not directory.is_dir():
        msg = f"Material case namespace is unsafe: {directory}."
        raise ValueError(msg)
    entries = common.paths.generation_material_case_directories(directory)
    if [entry.name for entry in entries] != [f"case_{index:04d}" for index in range(1, len(entries) + 1)]:
        msg = f"Material {material!r} has malformed or missing append-only candidate IDs."
        raise ValueError(msg)
    records: list[dict[str, Any]] = []
    for entry in entries:
        reservation_path = common.paths.resolve_generation_case_reservation_path(entry)
        if reservation_path.parent.is_symlink() or reservation_path.is_symlink() or not reservation_path.is_file():
            msg = f"Case directory has no published reservation: {entry}."
            raise ValueError(msg)
        record = _read_json(reservation_path)
        if record.get("case_id") != entry.name:
            msg = f"Reservation conflicts with its case directory: {entry}."
            raise ValueError(msg)
        records.append(record)
    keys = [(record.get("origin"), record.get("design_key")) for record in records]
    if len(keys) != len(set(keys)):
        msg = f"Material {material!r} has duplicated durable reservations."
        raise ValueError(msg)
    return records


def _case_namespace_has_symlink(case_directory: Path) -> bool:
    """Return whether the case or its ``_record/`` is a symlink; the material resolver and ``_root`` admit every ancestor."""
    record = common.paths.resolve_generation_case_record_directory(case_directory)
    return any(path.is_symlink() for path in (case_directory, record))


def _publish_reserved_case(root: Path, material: str, reservation: Mapping[str, Any]) -> Path:
    """Publish a new case directory together with its reservation in one rename under the controller lock."""
    case_id = str(reservation["case_id"])
    final = _cases_directory(root, material) / case_id  # the resolver refuses symlinks before anything is staged, created or renamed
    staging = common.paths.resolve_generation_reservation_staging_directory(root, material) / case_id
    if staging.exists() or staging.is_symlink():
        # A leftover was never published: no reader sees staging, and the controller lock excludes other writers.
        shutil.rmtree(staging)
    _write_new_json(root, common.paths.resolve_generation_case_reservation_path(staging), reservation)
    final.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(final)
    return final


def reserve_candidate(
    task: str,
    campaign_name: str,
    material: str,
    *,
    origin: str,
    design_key: str,
    candidate_position: int,
    target_slot: int | None,
    sample: Mapping[str, Any],
    derived_seeds: Mapping[str, int],
    batch_id: str | None = None,
    design_evidence: Mapping[str, Any] | None = None,
    expected_case_id: str | None = None,
    storage_root: Path | str | None = None,
) -> dict[str, Any]:
    """Atomically bind one candidate ID to an immutable design position.

    A point-list reservation is the primary of one frozen point: its canonical design key and the case ID of its frozen
    assignment, so no reservation reaches beyond the roster.
    """
    plan = load_campaign_plan(task, campaign_name, storage_root=storage_root)
    if material not in plan["selected_targets"] or origin not in _ORIGINS:
        msg = "Reservation material or origin is outside the frozen campaign plan."
        raise ValueError(msg)
    if not isinstance(design_key, str) or not design_key or "/" in design_key or ".." in design_key:
        msg = "Reservation design_key must be one safe nonempty label."
        raise ValueError(msg)
    if isinstance(candidate_position, bool) or not isinstance(candidate_position, int) or candidate_position < 1:
        msg = "Reservation candidate_position must be positive."
        raise ValueError(msg)
    if target_slot is not None and (isinstance(target_slot, bool) or not isinstance(target_slot, int) or target_slot < 1):
        msg = "Reservation target_slot must be positive when supplied."
        raise ValueError(msg)
    target = int(plan["selected_targets"][material])
    matching_batches = [
        batch for batch in plan["batches"] if batch["material_family"] == material and (batch_id is None or batch["batch_id"] == batch_id)
    ]
    if len(matching_batches) != 1:
        msg = "Reservation requires one exact material/regime batch owner."
        raise ValueError(msg)
    batch = matching_batches[0]
    resolved_batch_id = str(batch["batch_id"])
    batch_target = len(batch["case_indices"])
    if target_slot is not None and target_slot > target:
        msg = "Reservation target_slot exceeds the frozen material success target."
        raise ValueError(msg)
    if origin == "primary" and (candidate_position > target or target_slot != candidate_position):
        msg = "Primary reservation must occupy its own frozen target slot."
        raise ValueError(msg)
    if origin == "primary" and candidate_position not in batch["case_indices"]:
        msg = "Primary reservation is outside its exact frozen batch membership."
        raise ValueError(msg)
    if "point_list" in plan and (
        origin != "primary"
        or design_key != primary_design_key(str(batch["sampling_regime"]), candidate_position)
        or [expected_case_id]
        != [
            f"case_{row['case_index']:04d}"
            for row in plan["point_list"]["assignment"]
            if (row["material_family"], row["sampling_regime"], row["case_index"]) == (material, batch["sampling_regime"], candidate_position)
        ]
    ):
        msg = "A point-list reservation must be the primary of one frozen point, with its canonical design key and frozen case ID."
        raise ValueError(msg)
    root = _root(task, campaign_name, storage_root)
    with common.locking.exclusive_file_lock(_controller_lock(root), blocking=True):
        records = _reservations(root, material)
        existing = [record for record in records if record["origin"] == origin and record["design_key"] == design_key]
        if existing:
            reservation = existing[0]
            if (
                reservation["candidate_position"] != candidate_position
                or reservation["target_slot"] != target_slot
                or reservation["sample"] != dict(sample)
                or reservation["derived_seeds"] != dict(derived_seeds)
                or reservation["batch_id"] != resolved_batch_id
                or reservation.get("design_evidence") != (None if design_evidence is None else dict(design_evidence))
            ):
                msg = "Existing candidate reservation conflicts with the requested design evidence."
                raise ValueError(msg)
        else:
            if common.paths.resolve_generation_selected_pool_path(root).exists():
                msg = "A sealed selected-success pool cannot admit another candidate."
                raise RuntimeError(msg)
            if origin == "replacement":
                material_records = [
                    row
                    for row in candidate_records(task, campaign_name, storage_root=storage_root)
                    if row["reservation"]["batch_id"] == resolved_batch_id
                ]
                if selection_service.replacement_deficit(material_records, target=batch_target) < 1:
                    msg = "Replacement reservation has no terminal-failure deficit after active work is counted."
                    raise ValueError(msg)
            case_id = f"case_{len(records) + 1:04d}"
            if expected_case_id is not None and case_id != expected_case_id:
                msg = "Candidate reservation would violate the frozen material-local case index order."
                raise ValueError(msg)
            reservation = {
                "schema_kind": "generation_candidate_reservation",
                "task": task,
                "campaign_name": campaign_name,
                "campaign_digest": plan["campaign_digest"],
                "material_family": material,
                "batch_id": resolved_batch_id,
                "sampling_regime": batch["sampling_regime"],
                "case_id": case_id,
                "origin": origin,
                "design_key": design_key,
                "candidate_position": candidate_position,
                "target_slot": target_slot,
                "root_seed": plan["root_seed"],
                "candidate_seed": seeding.derive_seed(plan["root_seed"], "campaign_candidate", task, plan["seed_key"], material, origin, design_key),
                "derived_seeds": dict(derived_seeds),
                "design_evidence": None if design_evidence is None else copy.deepcopy(dict(design_evidence)),
                "sample": dict(sample),
            }
            _publish_reserved_case(root, material, reservation)
        if expected_case_id is not None and reservation["case_id"] != expected_case_id:
            msg = "Existing candidate reservation disagrees with the frozen material-local case index."
            raise ValueError(msg)
    return reservation


def record_candidate_attempt(
    task: str,
    campaign_name: str,
    material: str,
    case_id: str,
    *,
    attempt_index: int,
    stage: str,
    failure_class: str,
    reason_code: str,
    retryable: bool,
    detail: str,
    evidence: Mapping[str, Any],
    storage_root: Path | str | None = None,
) -> Path:
    """Append a classified operational attempt without changing candidate fate; a solver attempt carries a typed runtime reason."""
    if failure_class not in _ATTEMPT_CLASSES or not stage or not reason_code or not detail:
        msg = "Attempt requires a stable stage/class/reason and human detail."
        raise ValueError(msg)
    record = {
        "schema_kind": _ATTEMPT_SCHEMA_KIND,
        "case_id": case_id,
        "attempt_index": attempt_index,
        "stage": stage,
        "class": failure_class,
        "reason_code": reason_code,
        "retryable": retryable,
        "terminal": False,
        "detail": detail,
        "evidence": dict(evidence),
    }
    _require_attempt_contract(record, label=case_id)
    if not isinstance(retryable, bool) or isinstance(attempt_index, bool) or not isinstance(attempt_index, int) or attempt_index < 1:
        msg = "Attempt retryability and index are malformed."
        raise ValueError(msg)
    root = _root(task, campaign_name, storage_root)
    case_dir = common.paths.resolve_generation_campaign_case_directory(task, campaign_name, material, case_id, storage_root=storage_root)
    if _case_namespace_has_symlink(case_dir):
        msg = "Campaign case namespace contains a symlink."
        raise ValueError(msg)
    reservation = _read_json(common.paths.resolve_generation_case_reservation_path(case_dir))
    if reservation.get("case_id") != case_id:
        msg = "Attempt candidate identity conflicts with reservation."
        raise ValueError(msg)
    path = common.paths.resolve_generation_case_attempt_record_path(case_dir, attempt_index)
    attempts_dir = common.paths.resolve_generation_case_attempts_directory(case_dir)
    with common.locking.exclusive_file_lock(_controller_lock(root), blocking=True):
        existing = sorted(attempts_dir.glob("attempt_*.json")) if attempts_dir.exists() else []
        if not path.exists() and len(existing) + 1 != attempt_index:
            msg = "Attempt index must extend the append-only attempt chain."
            raise ValueError(msg)
        _write_new_json(root, path, record)
    return path


def decide_candidate(
    task: str,
    campaign_name: str,
    material: str,
    case_id: str,
    *,
    outcome: str,
    stage: str,
    failure_class: str | None,
    reason_code: str | None,
    detail: str,
    case_input_id: str,
    simulation_case_id: str,
    case_hdf5_relative: str | None,
    case_hdf5_sha256: str | None,
    evidence: Mapping[str, Any],
    storage_root: Path | str | None = None,
) -> Path:
    """Commit one terminal success or science-level failure decision."""
    if outcome not in {"successful", "failed"} or not stage or not detail:
        msg = "Terminal candidate decision is malformed."
        raise ValueError(msg)
    if outcome == "failed" and (failure_class not in {"solver", "validation"} or not reason_code):
        msg = "A terminal failure requires an explicit solver/validation decision."
        raise ValueError(msg)
    if outcome == "successful" and (failure_class is not None or reason_code is not None):
        msg = "A successful candidate cannot carry a failure decision."
        raise ValueError(msg)
    if not case_input_id or not simulation_case_id:
        msg = "Terminal candidate decision requires scientific case identities."
        raise ValueError(msg)
    if outcome == "successful" and (not case_hdf5_relative or not case_hdf5_sha256 or _SHA256.fullmatch(case_hdf5_sha256) is None):
        msg = "Successful candidate requires an exact canonical HDF5 artifact hash."
        raise ValueError(msg)
    if case_hdf5_relative is not None and (Path(case_hdf5_relative).is_absolute() or ".." in Path(case_hdf5_relative).parts):
        msg = "Candidate HDF5 reference must remain storage-relative and contained."
        raise ValueError(msg)
    case_dir = common.paths.resolve_generation_campaign_case_directory(task, campaign_name, material, case_id, storage_root=storage_root)
    if _case_namespace_has_symlink(case_dir):
        msg = "Campaign case namespace contains a symlink."
        raise ValueError(msg)
    reservation = _read_json(common.paths.resolve_generation_case_reservation_path(case_dir))
    if reservation.get("case_id") != case_id:
        msg = "Candidate decision conflicts with its reservation."
        raise ValueError(msg)
    path = common.paths.resolve_generation_case_decision_path(case_dir)
    root = _root(task, campaign_name, storage_root)
    if outcome == "successful":
        storage = common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
        artifact = storage / str(case_hdf5_relative)
        if artifact.is_symlink() or not artifact.resolve(strict=False).is_relative_to(storage) or not artifact.is_file():
            msg = "Successful candidate HDF5 is missing, unsafe, or outside storage."
            raise ValueError(msg)
        if (
            reservation["origin"] in {"primary", "replacement"}
            and artifact != common.paths.resolve_generation_case_result_directory(case_dir) / common.paths.GENERATION_RESULT_HDF5_FILENAME
        ):
            msg = "Generated success must reference its own canonical material-local case artifact."
            raise ValueError(msg)
        if common.serialization.file_sha256(artifact) != case_hdf5_sha256:
            msg = "Successful candidate HDF5 hash disagrees with the canonical artifact."
            raise ValueError(msg)
    with common.locking.exclusive_file_lock(_controller_lock(root), blocking=True):
        _write_new_json(
            root,
            path,
            {
                "schema_kind": "generation_candidate_decision",
                "case_id": case_id,
                "outcome": outcome,
                "stage": stage,
                "class": failure_class,
                "reason_code": reason_code,
                "retryable": False,
                "terminal": True,
                "detail": detail,
                "case_input_id": case_input_id,
                "simulation_case_id": simulation_case_id,
                "case_hdf5_relative": case_hdf5_relative,
                "case_hdf5_sha256": case_hdf5_sha256,
                "evidence": dict(evidence),
            },
        )
    return path


def candidate_records(task: str, campaign_name: str, *, storage_root: Path | str | None = None) -> tuple[dict[str, Any], ...]:
    """Read every reserved candidate through one bounded frozen campaign plan."""
    plan = load_campaign_plan(task, campaign_name, storage_root=storage_root)
    root = _root(task, campaign_name, storage_root)
    rows: list[dict[str, Any]] = []
    for material in material_registry.ordered_materials(list(plan["selected_targets"])):
        for reservation in sorted(_reservations(root, material), key=lambda item: int(str(item["case_id"]).removeprefix("case_"))):
            case_dir = _cases_directory(root, material) / reservation["case_id"]
            decision_path = common.paths.resolve_generation_case_decision_path(case_dir)
            decision = _read_json(decision_path) if decision_path.exists() else None
            attempts_dir = common.paths.resolve_generation_case_attempts_directory(case_dir)
            attempts = [_read_json(path) for path in sorted(attempts_dir.glob("attempt_*.json"))] if attempts_dir.exists() else []
            for attempt in attempts:
                _require_attempt_contract(attempt, label=case_dir)
            rows.append({"reservation": reservation, "decision": decision, "attempts": attempts, "case_directory": case_dir})
    return tuple(rows)


def selected_successes(task: str, campaign_name: str, *, storage_root: Path | str | None = None) -> tuple[dict[str, Any], ...]:
    """Select exact successful target membership by immutable design order."""
    plan = load_campaign_plan(task, campaign_name, storage_root=storage_root)
    records = candidate_records(task, campaign_name, storage_root=storage_root)
    selected: list[dict[str, Any]] = []
    for batch in plan["batches"]:
        target = len(batch["case_indices"])
        batch_records = [row for row in records if row["reservation"]["batch_id"] == batch["batch_id"]]
        if sum(row["reservation"]["origin"] == "primary" for row in batch_records) < target:
            msg = f"Campaign {campaign_name!r} still has unreserved primary target slots for {batch['batch_name']!r}."
            raise RuntimeError(msg)
        selected.extend(dict(row) for row in selection_service.select_successes(batch_records, target=target))
    return tuple(selected)


def _selected_pool_receipt(task: str, campaign_name: str, *, storage_root: Path | str | None) -> dict[str, Any]:
    """Derive exact selected membership from frozen decisions without writing."""
    root = _root(task, campaign_name, storage_root)
    selected = selected_successes(task, campaign_name, storage_root=storage_root)
    plan = load_campaign_plan(task, campaign_name, storage_root=storage_root)
    return {
        "schema_kind": "generation_campaign_selected_pool",
        "task": task,
        "campaign_name": campaign_name,
        "campaign_digest": plan["campaign_digest"],
        "campaign_plan_sha256": common.serialization.file_sha256(common.paths.resolve_generation_campaign_plan_path(root)),
        "selected": [
            {
                "material_family": row["reservation"]["material_family"],
                "batch_id": row["reservation"]["batch_id"],
                "case_id": row["reservation"]["case_id"],
                "case_input_id": row["decision"]["case_input_id"],
                "simulation_case_id": row["decision"]["simulation_case_id"],
                "case_hdf5_relative": row["decision"]["case_hdf5_relative"],
                "case_hdf5_sha256": row["decision"]["case_hdf5_sha256"],
                "reservation_sha256": common.serialization.file_sha256(common.paths.resolve_generation_case_reservation_path(row["case_directory"])),
                "decision_sha256": common.serialization.file_sha256(common.paths.resolve_generation_case_decision_path(row["case_directory"])),
            }
            for row in selected
        ],
    }


def load_selected_pool(task: str, campaign_name: str, *, storage_root: Path | str | None = None) -> dict[str, Any]:
    """Read a sealed pool and rederive its immutable decision and plan binding."""
    path = common.paths.resolve_generation_selected_pool_path(_root(task, campaign_name, storage_root))
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        msg = f"Canonical selected pool is missing or unsafe: {path}."
        raise FileNotFoundError(msg)
    recorded = _read_json(path)
    expected = _selected_pool_receipt(task, campaign_name, storage_root=storage_root)
    if recorded != expected:
        msg = "Canonical selected pool differs from its frozen plan and selected decisions."
        raise ValueError(msg)
    return recorded


def seal_selected_pool(task: str, campaign_name: str, *, storage_root: Path | str | None = None) -> dict[str, Any]:
    """Publish one immutable exact success membership with decision byte hashes.

    The receipt reads the frozen plan under the controller lock, which validates every material's rate history first.
    """
    root = _root(task, campaign_name, storage_root)
    with common.locking.exclusive_file_lock(_controller_lock(root), blocking=True):
        receipt = _selected_pool_receipt(task, campaign_name, storage_root=storage_root)
        _write_new_json(root, common.paths.resolve_generation_selected_pool_path(root), receipt)
    return receipt


def _recorded_amendments(plan: Mapping[str, Any], material_family: str, *, storage_root: Path | str | None) -> tuple[dict[str, Any], ...]:
    """Read one material's append-only minimum-success-rate records; each is one atomic file named by its contiguous index."""
    directory = common.paths.resolve_generation_material_amendments_directory(
        plan["task"], plan["source_name"], material_family, storage_root=storage_root
    )
    paths = sorted(directory.glob("amendment_*.json")) if directory.is_dir() else ()
    records = tuple(_read_json(path) for path in paths)
    current = DEFAULT_MINIMUM_SUCCESS_RATE
    for index, (path, record) in enumerate(zip(paths, records, strict=True), start=1):
        rate = record.get("minimum_success_rate")
        if (
            path.name != f"amendment_{index:04d}.json"
            or record.get("schema_kind") != _AMENDMENT_SCHEMA_KIND
            or record.get("campaign_digest") != plan["campaign_digest"]
            or record.get("material_family") != material_family
            or type(record.get("amendment_index")) is not int
            or record["amendment_index"] != index
            or record.get("registered_by") not in _AMENDMENT_SOURCES
            or not isinstance(record.get("reason"), str)
            or not record["reason"].strip()
            or not isinstance(rate, float)
            or not 0.0 < rate <= 1.0
            or (record["registered_by"] == "plan" and index != 1)
            or (record["registered_by"] == "explicit" and rate >= current)
        ):
            msg = f"Minimum success rate amendments are malformed or do not lower the rate: {material_family!r} {path.name}."
            raise ValueError(msg)
        current = rate
    return records


def _plan_rate(plan: Mapping[str, Any]) -> float | None:
    """Return the minimum success rate the plan's authored Dataset plan pre-registers, or ``None`` without one."""
    from src.generation.cases import generation_cases_config as config_service  # noqa: PLC0415 -- runtime-only config validation

    return config_service.authored_minimum_success_rate(plan["authored_value"])


def _material_amendments(plan: Mapping[str, Any], material_family: str, *, storage_root: Path | str | None) -> tuple[dict[str, Any], ...]:
    """Read one material's validated history bound to its frozen plan: record 1 carries the plan's rate exactly when it has one.

    Raises
    ------
    ValueError
        If the records are malformed, or a plan rate lacks its record 1 (lost evidence, never the plan-less s = 1), or a
        plan-less campaign holds a plan record.

    """
    records = _recorded_amendments(plan, material_family, storage_root=storage_root)
    plan_rate = _plan_rate(plan)
    recorded = records[0]["minimum_success_rate"] if records and records[0]["registered_by"] == "plan" else None
    if recorded != plan_rate:
        msg = (
            f"Minimum success rate evidence of {material_family!r} does not match its frozen plan: the pre-registered plan rate "
            f"{plan_rate} needs record 1 registered by the plan with that rate, found {recorded}."
        )
        raise ValueError(msg)
    return records


def _current_rate(amendments: Sequence[Mapping[str, Any]]) -> float:
    """Return the rate of the last amendment, else s = 1, which only a plan-less material reaches (a plan rate requires record 1)."""
    return float(amendments[-1]["minimum_success_rate"]) if amendments else DEFAULT_MINIMUM_SUCCESS_RATE


def _plan_materials(plan: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the materials of the plan's original batches in plan order."""
    return tuple(dict.fromkeys(batch["material_family"] for batch in plan["batches"]))


def replacement_policy(
    task: str,
    campaign_name: str,
    *,
    storage_root: Path | str | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Report every original batch's material rate, its amendment history, its material's decided counts and whether it is stopped.

    The stop is per material: ``minimum_success_rate`` is the material's one rate (the latest of its amendment records)
    and ``amendments`` its history, and ``successful`` (k) and ``decided`` (n) count every original and replacement of
    the material, over all its designs, with a terminal decision, read from ``records`` when the caller decides on that
    same snapshot. A stopped material admits no fresh candidate until an amendment lowers its rate below the bound.
    """
    plan = load_campaign_plan(task, campaign_name, storage_root=storage_root)
    records = candidate_records(task, campaign_name, storage_root=storage_root) if records is None else records
    histories = {material: _material_amendments(plan, material, storage_root=storage_root) for material in _plan_materials(plan)}
    policy: list[dict[str, Any]] = []
    for batch in plan["batches"]:
        amendments = histories[batch["material_family"]]
        rate = _current_rate(amendments)
        successful, decided = selection_service.decided_counts(
            [row for row in records if row["reservation"]["material_family"] == batch["material_family"]]
        )
        policy.append(
            {
                "material_family": batch["material_family"],
                "sampling_regime": batch["sampling_regime"],
                "batch_id": batch["batch_id"],
                "minimum_success_rate": rate,
                "amendments": [
                    {key: amendment[key] for key in ("amendment_index", "minimum_success_rate", "registered_by", "reason")}
                    for amendment in amendments
                ],
                "successful": successful,
                "decided": decided,
                # A finite point list runs every point: no statistical stop holds one back.
                "stopped": "point_list" not in plan and selection_service.success_rate_stopped(successful, decided, minimum_success_rate=rate),
            }
        )
    return policy


def _append_amendment(
    root: Path,
    plan: Mapping[str, Any],
    material_family: str,
    amendments: Sequence[Mapping[str, Any]],
    *,
    rate: float,
    reason: str,
    registered_by: str,
    storage_root: Path | str | None,
) -> float:
    """Publish the record after ``amendments``, read by the caller under the controller lock, atomically; return the current rate."""
    if common.paths.resolve_generation_selected_pool_path(root).exists():
        msg = "A sealed selected-success pool cannot change its minimum success rate."
        raise RuntimeError(msg)
    current = _current_rate(amendments)
    if registered_by == "plan" and amendments:
        msg = "A pre-registered plan rate must be the first amendment of its material."
        raise ValueError(msg)
    if registered_by == "explicit" and rate == current:
        return current
    if registered_by == "explicit" and rate > current:
        msg = f"A minimum success rate can only be lowered: {rate} is above the current {current}."
        raise ValueError(msg)
    index = len(amendments) + 1
    directory = common.paths.resolve_generation_material_amendments_directory(
        plan["task"], plan["source_name"], material_family, storage_root=storage_root
    )
    _write_new_json(
        root,
        directory / f"amendment_{index:04d}.json",
        {
            "schema_kind": _AMENDMENT_SCHEMA_KIND,
            "campaign_digest": plan["campaign_digest"],
            "material_family": material_family,
            "amendment_index": index,
            "minimum_success_rate": rate,
            "registered_by": registered_by,
            "reason": reason.strip(),
        },
    )
    return rate


def amend_minimum_success_rate(
    task: str,
    campaign_name: str,
    material_family: str,
    *,
    minimum_success_rate: float,
    reason: str,
    storage_root: Path | str | None = None,
) -> tuple[float, float]:
    """Explicitly lower one material's minimum success rate and record why; return the previous and the current rate.

    The amendment is one atomic record of the material, so every original batch of it reads the new rate at once or,
    before its publication, the old one. Repeating the current rate records nothing; a higher rate and a sealed
    selected pool are refused.
    """
    from src.generation.cases import generation_cases_config as config_service  # noqa: PLC0415 -- runtime-only config validation

    rate = config_service.validate_minimum_success_rate(minimum_success_rate, label="Minimum success rate amendment")
    if not isinstance(reason, str) or not reason.strip():
        msg = "A minimum success rate amendment requires a non-empty reason."
        raise ValueError(msg)
    plan = load_campaign_plan(task, campaign_name, storage_root=storage_root)
    if material_family not in _plan_materials(plan) or "point_list" in plan:
        msg = f"Campaign {campaign_name!r} has no original batch of material {material_family!r} that a rate amendment could reopen."
        raise ValueError(msg)
    root = _root(task, campaign_name, storage_root)
    with common.locking.exclusive_file_lock(_controller_lock(root), blocking=True):
        amendments = _material_amendments(plan, material_family, storage_root=storage_root)
        current = _append_amendment(
            root, plan, material_family, amendments, rate=rate, reason=reason, registered_by="explicit", storage_root=storage_root
        )
        return _current_rate(amendments), current


def _authored_rate(campaign: config_service.CampaignConfig) -> float | None:
    """Resolve the minimum success rate pre-registered by the campaign's Dataset plan, or ``None`` without a plan."""
    from src.generation.cases import generation_cases_config as config_service  # noqa: PLC0415 -- runtime-only config materialization

    return config_service.authored_minimum_success_rate(campaign.authored_value)


def _rate_conflict(source_name: str, recorded: float | None, requested: float | None, *, material: str | None = None) -> ValueError:
    """Return the refusal of a requested authored rate that differs from the one the Source records."""
    subject = "The minimum success rate" if material is None else f"The minimum success rate of {material!r}"
    return ValueError(
        f"{subject} is pre-registered per Source: {source_name!r} records {recorded} from its authored plan, but the plan now "
        f"requests {requested}. Restore the recorded value, lower it explicitly with amend-replacements, or create a new Source."
    )


def _register_authored_rate(root: Path, plan: Mapping[str, Any], rate: float | None, *, storage_root: Path | str | None) -> None:
    """Pre-register a Dataset plan's minimum success rate for each material before the plan is frozen.

    ``plan`` is the requested plan, frozen only after this registration, so its records are read without the plan binding;
    a retry after an interrupted creation keeps the records of the same rate and refuses any other.
    """
    for material in _plan_materials(plan):
        amendments = _recorded_amendments(plan, material, storage_root=storage_root)
        recorded = amendments[0]["minimum_success_rate"] if amendments and amendments[0]["registered_by"] == "plan" else None
        if recorded == rate:
            continue
        if rate is None or amendments:
            raise _rate_conflict(plan["source_name"], recorded, rate, material=material)
        _append_amendment(
            root,
            plan,
            material,
            amendments,
            rate=rate,
            reason="authored plan generation.minimum_success_rate",
            registered_by="plan",
            storage_root=storage_root,
        )


def execution_batch(campaign: config_service.CampaignConfig, reservation: Mapping[str, Any]) -> config_service.GenerationConfig:
    """Resolve the frozen batch that executes one reserved candidate.

    A replacement reservation keeps its original parent batch for target-slot
    lineage, while its own one-case batch carries the scheduler and input identity.
    """
    parent_id = reservation.get("batch_id")
    if reservation.get("origin") == "replacement":
        matches = [
            batch
            for batch in campaign.batches
            if isinstance(batch.scientific_values.get("replacement_design"), dict)
            and batch.scientific_values["replacement_design"].get("parent_batch_id") == parent_id
            and batch.scientific_values["replacement_design"].get("candidate_id") == reservation.get("design_key")
        ]
    else:
        matches = [batch for batch in campaign.batches if batch.batch_id == parent_id]
    if len(matches) != 1:
        msg = "Candidate reservation is not bound to one frozen execution batch."
        raise ValueError(msg)
    return matches[0]


def _replacement_candidate_id(design: Mapping[str, Any]) -> str:
    """Return the deterministic candidate ID of one replacement design: a digest of every other field."""
    return f"replacement__{common.serialization.canonical_json_sha256({**design, 'candidate_id': ''})[:24]}"


def _replacement_locators(parent: config_service.GenerationConfig, design: Mapping[str, Any]) -> tuple[str, str]:
    """Resolve the canonical batch name and locator regime of one replacement design under its parent batch."""
    from src.generation.cases import generation_cases_config as config_service  # noqa: PLC0415 -- runtime-only config materialization

    return config_service.resolve_batch_locators(parent.profile.id, parent.material_family, parent.sampling_regime, {"replacement_design": design})


def _replacement_assignment(parent: config_service.GenerationConfig, design: Mapping[str, Any]) -> dict[str, Any]:
    """Return the assignment of one replacement: point ``design_index`` of the design with the OOD unit and tail of the slot it fills.

    Under the former recipe a replacement took the unit of its own design point instead, in turn over the frozen units.
    """
    point = {"case_index": int(design["material_case_index"]), "design_index": int(design["design_index"])}
    assignment = {**parent.assignments[int(design["target_slot"])], **point}
    if parent.sampling_regime == "parameter_ood" and parent.scientific_values["sampling"]["recipe"] == sampling_service.FORMER_DESIGN_RECIPE:
        units = tuple(parent.scientific_values["parameter_ood"]["eligible_units"])
        (unit,) = sampling_service.allocate_ood_units(units, case_count=1, first_point=point["design_index"])
        assignment |= {"assignment_role": unit["unit_id"], "ood_group": unit["ood_group"], "ood_unit_id": unit["unit_id"]}
    return assignment


def _resolved_replacement_batch(
    campaign: config_service.CampaignConfig,
    parent: config_service.GenerationConfig,
    design: Mapping[str, Any],
) -> config_service.GenerationConfig:
    """Rebuild one one-case batch that executes the next point ``design_index`` of its parent's design."""
    from src.generation.cases import generation_cases_config as config_service  # noqa: PLC0415 -- runtime-only config materialization

    assignment = _replacement_assignment(parent, design)
    case_index = assignment["case_index"]
    scientific = copy.deepcopy(parent.scientific_values)
    scientific.update(
        {"case_count": 1, "case_index_start": case_index, "assignments": [assignment], "replacement_design": copy.deepcopy(dict(design))}
    )
    batch_name, _ = _replacement_locators(parent, design)
    storage_name = f"source~{campaign.profile.id}~{campaign.source_name}~{parent.material_family}~{design['batch_locator_regime']}"
    scientific_digest = config_service.compute_scientific_config_digest(scientific)
    return replace(
        parent,
        batch_name=batch_name,
        batch_storage_name=storage_name,
        scientific_values=scientific,
        case_indices=(case_index,),
        assignments={case_index: assignment},
        scientific_config_digest=scientific_digest,
        case_input_config_digest=config_service.compute_case_input_config_digest(scientific),
        batch_identity=scientific_digest,
        batch_id=config_service.build_batch_id(batch_name, scientific_digest),
    )


def replacement_batch_from_reservation(
    campaign: config_service.CampaignConfig,
    reservation: Mapping[str, Any],
    *,
    storage_root: Path | str | None = None,
) -> config_service.GenerationConfig:
    """Reconstruct a published replacement from its frozen assignment, without mutable YAML, a new campaign or a new draw."""
    design = reservation.get("design_evidence")
    if (
        reservation.get("origin") != "replacement"
        or not isinstance(design, dict)
        or set(design) != _REPLACEMENT_DESIGN_KEYS
        or design["schema_kind"] != _REPLACEMENT_DESIGN_SCHEMA_KIND
    ):
        msg = "Reservation is not one canonical replacement design."
        raise ValueError(msg)
    ordinal = design["candidate_ordinal"]
    case_index = design["material_case_index"]
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in (ordinal, case_index, design["target_slot"])):
        msg = "Replacement reservation has an invalid candidate ordinal, case index or target slot."
        raise ValueError(msg)
    matches = [batch for batch in campaign.batches if batch.batch_id == reservation.get("batch_id")]
    if len(matches) != 1:
        msg = "Replacement reservation lacks its frozen parent batch."
        raise ValueError(msg)
    parent = matches[0]
    plan = load_campaign_plan(campaign.profile.id, campaign.source_name, storage_root=storage_root)
    if (
        plan["campaign_digest"] != campaign.campaign_digest
        or (reservation.get("task"), reservation.get("campaign_name"), reservation.get("campaign_digest"))
        != (campaign.profile.id, campaign.source_name, campaign.campaign_digest)
        or design.get("parent_batch_id") != parent.batch_id
        or design.get("parent_scientific_config_digest") != parent.scientific_config_digest
        or design.get("design_index") != len(parent.case_indices) + ordinal - 1
        or design["target_slot"] not in parent.assignments
        or reservation.get("material_family") != parent.material_family
        or reservation.get("case_id") != f"case_{case_index:04d}"
        or design.get("batch_locator_regime") != _replacement_locators(parent, design)[1]
    ):
        msg = "Replacement reservation conflicts with its frozen campaign science, design point or material-local case ID."
        raise ValueError(msg)
    if design.get("candidate_id") != _replacement_candidate_id(design):
        msg = "Replacement candidate identity disagrees with its deterministic design."
        raise ValueError(msg)
    return _resolved_replacement_batch(campaign, parent, design)


def materialize_replacement_batch(
    campaign: config_service.CampaignConfig,
    batch_id: str,
    *,
    storage_root: Path | str | None = None,
) -> config_service.GenerationConfig:
    """Derive the one-case replacement batch that executes the next unused point of the batch's own design.

    The k-th replacement of a batch of N originals takes design point N + k - 1, so replacements are prefix-stable. A
    parameter-OOD replacement takes the unit and tail of the failed slot it fills, so the accepted counts stay balanced.

    Raises
    ------
    NoReplacementError
        If the batch's records, read here, leave no success deficit or its material's minimum success rate stops it; a
        decision recorded after the caller's own check leads here, so the caller ends planning for this batch.
    RuntimeError
        If a primary of the material is undecided or unreserved, or no failed target slot is free.

    """
    plan = load_campaign_plan(campaign.profile.id, campaign.source_name, storage_root=storage_root)
    if plan["campaign_digest"] != campaign.campaign_digest:
        msg = "Replacement campaign differs from its frozen scientific plan."
        raise ValueError(msg)
    if "point_list" in plan:
        msg = "A finite point list admits no replacement: a failed point keeps its recorded failure."
        raise NoReplacementError(msg)
    matches = [batch for batch in campaign.batches if batch.batch_id == batch_id]
    if len(matches) != 1:
        msg = "Replacement requires one original frozen batch."
        raise ValueError(msg)
    parent = matches[0]
    material = parent.material_family
    records = candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage_root)
    material_records = [row for row in records if row["reservation"]["material_family"] == material]
    batch_records = [row for row in material_records if row["reservation"]["batch_id"] == batch_id]
    target = len(parent.case_indices)
    primaries = [row for row in batch_records if row["reservation"]["origin"] == "primary"]
    material_primaries = [row for row in material_records if row["reservation"]["origin"] == "primary"]
    if len(material_primaries) != plan["selected_targets"][material]:
        msg = "All material primary slots must be reserved before allocating a replacement case ID."
        raise RuntimeError(msg)
    if any(row["decision"] is None for row in material_primaries):
        msg = "All primary candidates of the material must settle before deterministic replacement planning."
        raise RuntimeError(msg)
    if selection_service.replacement_deficit(batch_records, target=target) < 1:
        msg = "The batch needs no replacement: its success deficit is closed after active replacement work."
        raise NoReplacementError(msg)
    rate = _current_rate(_material_amendments(plan, material, storage_root=storage_root))
    if selection_service.success_rate_stopped(*selection_service.decided_counts(material_records), minimum_success_rate=rate):
        msg = "The material is stopped by its minimum success rate and admits no replacement."
        raise NoReplacementError(msg)
    failed = sorted((row for row in primaries if row["decision"]["outcome"] == "failed"), key=lambda row: row["reservation"]["case_id"])
    occupied_slots = {
        row["reservation"]["target_slot"]
        for row in batch_records
        if row["reservation"]["origin"] == "replacement" and (row["decision"] is None or row["decision"]["outcome"] == "successful")
    }
    available = [row for row in failed if row["reservation"]["target_slot"] not in occupied_slots]
    if not available:
        msg = "Replacement deficit has no settled failed target slot."
        raise RuntimeError(msg)
    failed_primary = available[0]
    target_slot = int(failed_primary["reservation"]["target_slot"])
    ordinal = sum(row["reservation"]["origin"] == "replacement" for row in batch_records) + 1
    case_index = len(material_records) + 1
    design = {
        "schema_kind": _REPLACEMENT_DESIGN_SCHEMA_KIND,
        "parent_batch_id": batch_id,
        "parent_scientific_config_digest": parent.scientific_config_digest,
        "parent_failed_case_id": failed_primary["reservation"]["case_id"],
        "candidate_id": "",
        "candidate_ordinal": ordinal,
        "design_index": target + ordinal - 1,
        "target_slot": target_slot,
        "material_case_index": case_index,
        "batch_locator_regime": "",
    }
    design["batch_locator_regime"] = _replacement_locators(parent, design)[1]
    design["candidate_id"] = _replacement_candidate_id(design)
    final = _resolved_replacement_batch(campaign, parent, design)
    sampling_service.sample_case(final, case_index)
    return final


def campaign_from_frozen_run(
    manifest: Mapping[str, Any],
    *,
    require_executable: bool = True,
    storage_root: Path | str | None = None,
) -> config_service.CampaignConfig:
    """Reconstruct one campaign and reserved replacements from frozen science."""
    from src.generation.cases import generation_cases_config as config_service  # noqa: PLC0415 -- reconstruct typed campaign from immutable plan
    from src.generation.contracts import generation_contracts_profiles as profiles  # noqa: PLC0415 -- frozen profile registry
    from src.generation.contracts import generation_contracts_templates as templates  # noqa: PLC0415 -- exact template validation

    run_id = str(manifest.get("campaign_run_id"))
    parts = common.paths.campaign_run_parts(run_id)
    if parts is None:
        msg = "Frozen campaign reconstruction requires a canonical source run handle."
        raise ValueError(msg)
    task, name = parts
    storage_value = manifest.get("remote_storage_root")
    if (
        not isinstance(storage_value, str)
        or not Path(storage_value).is_absolute()
        or ".." in Path(storage_value).parts
        or Path(storage_value).parent == Path(storage_value)
    ):
        msg = "Frozen campaign run lacks an absolute persisted storage root."
        raise ValueError(msg)
    storage = Path(storage_value) if storage_root is None else common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
    plan = load_campaign_plan(task, name, storage_root=storage)
    if (
        manifest.get("campaign_name") != plan["campaign_name"]
        or manifest.get("source_name") != name
        or manifest.get("simulation_profile") != task
        or manifest.get("campaign_digest") != plan["campaign_digest"]
        or manifest.get("campaign_id") != plan["campaign_id"]
        or manifest.get("execution_config_digest") != common.serialization.canonical_json_sha256(plan["execution_values"])
    ):
        msg = "Campaign-run identity conflicts with its immutable resolved plan."
        raise ValueError(msg)
    planned_names = [batch["batch_name"] for batch in plan["batches"]]
    if manifest.get("selected_batch_names") != planned_names:
        msg = "Canonical campaign run must own the complete frozen campaign plan."
        raise ValueError(msg)
    project = common.paths.get_project_root().resolve()
    source_locator = manifest.get("campaign_config")
    if not isinstance(source_locator, str):
        msg = "Frozen campaign has no authored configuration locator."
        raise ValueError(msg)  # noqa: TRY004 -- invalid persisted JSON evidence is reported by the established ValueError contract
    source_relative = Path(source_locator)
    if (
        source_relative.is_absolute()
        or ".." in source_relative.parts
        or source_relative.parts[:1] != ("configs",)
        or source_relative.suffix != ".yaml"
    ):
        msg = "Frozen campaign authored configuration locator is unsafe."
        raise ValueError(msg)
    source_path = project / source_relative
    if source_path.resolve(strict=False) != source_path:
        msg = "Frozen campaign authored configuration locator escapes its repository."
        raise ValueError(msg)
    if source_locator not in {record["relative_path"] for record in plan["source_files"]}:
        msg = "Campaign-run authored locator is absent from its frozen source records."
        raise ValueError(msg)
    source_paths = tuple(project / str(record["relative_path"]) for record in plan["source_files"])
    template_relative = str(plan["template"]["relative_path"])
    if require_executable:
        template = templates.resolve_template_identity(template_relative, repository_root=project)
        if template.sha256 != plan["template"]["sha256"]:
            msg = "Current executable template differs from the frozen campaign plan."
            raise ValueError(msg)
    else:
        absolute = project / template_relative
        template = templates.ResolvedTemplateIdentity(template_relative, absolute, absolute.with_suffix(".sha256"), plan["template"]["sha256"])
    profile = profiles.resolve_profile(task)
    batches = tuple(
        config_service.GenerationConfig(
            source_path=source_path,
            profile=profile,
            material_family=str(item["material_family"]),
            material_role="source",
            evaluation_regime="parameter_extension" if item["sampling_regime"] == "parameter_ood" else "reference_range",
            sampling_regime=str(item["sampling_regime"]),
            batch_name=str(item["batch_name"]),
            scientific_values=copy.deepcopy(item["scientific_values"]),
            execution_values=copy.deepcopy(item["execution_values"]),
            template=template,
            case_indices=tuple(int(index) for index in item["case_indices"]),
            seed_base=item["seed_base"],
            assignments={int(index): copy.deepcopy(value) for index, value in item["assignments"].items()},
            scientific_config_digest=str(item["scientific_config_digest"]),
            case_input_config_digest=str(item["case_input_config_digest"]),
            batch_identity=str(item["batch_identity"]),
            batch_id=str(item["batch_id"]),
            batch_storage_name=str(item["batch_storage_name"]),
        )
        for item in plan["batches"]
    )
    campaign = config_service.CampaignConfig(
        source_path=source_path,
        source_label=plan.get("source_label"),
        authored_value=copy.deepcopy(plan.get("authored_value")),
        campaign_name=plan["campaign_name"],
        campaign_digest=plan["campaign_digest"],
        package_request_digest=common.serialization.canonical_json_sha256([]),
        campaign_id=plan["campaign_id"],
        campaign_purpose=plan["campaign_purpose"],
        domain_profile=str(plan["domain_profile"]),
        evaluation_regimes=(),
        profile=profile,
        template=template,
        material_inventory=tuple(plan["materials"]),
        material_memberships={},
        membership={},
        source_registry=copy.deepcopy(plan["source_registry"]),
        source_files=source_paths,
        total_case_count=int(plan["total_case_count"]),
        batches=batches,
        dataset_packages=(),
        duplicate_case_input_policy=plan["duplicate_case_input_policy"],
        execution_values=copy.deepcopy(plan["execution_values"]),
        root_seed=int(plan["root_seed"]),
        designs=copy.deepcopy(plan["original_design_sizes"]),
        selected_targets={material: int(count) for material, count in plan["selected_targets"].items()},
        composition_sources=tuple(copy.deepcopy(plan.get("composition_sources", ()))),
        scientific_overrides=copy.deepcopy(plan["scientific_overrides"]),
        producer_identity=copy.deepcopy(plan["producer_identity"]),
        execution_overrides=copy.deepcopy(plan.get("execution_overrides", {})),
        point_list=copy.deepcopy(plan.get("point_list")),
    )
    replacements = tuple(
        replacement_batch_from_reservation(campaign, row["reservation"], storage_root=storage)
        for row in candidate_records(task, name, storage_root=storage)
        if row["reservation"]["origin"] == "replacement"
    )
    if len({batch.batch_name for batch in (*batches, *replacements)}) != len(batches) + len(replacements):
        msg = "Frozen replacement batch names are duplicated."
        raise ValueError(msg)
    return replace(campaign, batches=(*batches, *replacements), total_case_count=campaign.total_case_count + len(replacements))
