"""Persist one campaign's immutable plan and append-only material candidates.

Responsibilities:
  - Bind a task/name to one fully resolved scientific plan and its name-independent seed key
  - Reserve material-local case IDs durably before case execution
  - Record distinct operational attempts and terminal candidate decisions
  - Require a solver attempt's reason to be the runtime's typed stop reason (stalled, timed_out, solver_error) or unclassified
  - Own the attempt reasons the campaign decides as failed by itself (typed solver stops, negative_water_state,
    transient_early_end, transient_final_status_out_of_range and transient_target_disagreement)
  - Derive deterministic selected-success membership from canonical evidence
  - Take a material's minimum success rate from the frozen plan and append each explicit lowering with its reason as one numbered record
  - Report each original batch's material rate, its material's lowerings and decided counts and whether it is stopped
  - Resolve the execution batch that carries each reserved candidate's scheduler and input identity
  - Bind every parameter-OOD twin to its base case: a twin whose base case failed fills no slot and is replaced like a failed one
  - Derive a batch's next replacement (the next unused point of its own design; for a twin the next solved test point not yet used
    with the unit and tail of the slot it fills, a slot without one being exhausted), or raise one exception when its deficit is closed or its
    material's rate stops it
  - Rebuild a published replacement from frozen records alone, also of a Source whose former design recipe admits no new draw,
    and only on the point that its batch's earlier replacements left next
  - Refuse a frozen plan whose keyed assignments differ from those its scientific values record
  - Freeze an authored point list (digest, authored and canonical points, support-batch assignment) and refuse a plan whose
    recipe or digest disagrees, or whose authored points, support batches, seeds or assignments differ from their
    rederivation; a point list admits no replacement, rate stop or amendment
  - Reserve a point-list case only as the primary of one frozen point, with its canonical design key and frozen case ID

Design principles:
  - Candidate IDs are never recycled after a failure
  - Immutable records live in their scientific case's _record/ folder, outside controller state
  - An immutable record is complete before it gets its name and never replaces one; a second writer must hold identical bytes
  - A reservation survives interruption and is reconciled before new allocation

This module does NOT:
  - Sample fields, submit Slurm jobs, convert COMSOL output, or package Datasets
  - Rewrite recorded campaign runs or delete unsuccessful case evidence
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import uuid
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
_ATTEMPT_CLASSES: Final = frozenset({"solver", "validation", "publication", "controller"})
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
_AMENDMENT_SCHEMA_KIND: Final = "generation_minimum_success_rate_amendment_v2"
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
# A material without an amendment, in a campaign without a Dataset plan, stops at its first terminal failure.
DEFAULT_MINIMUM_SUCCESS_RATE: Final = 1.0
_EPOCH_SCHEMA_KIND: Final = "generation_campaign_execution_epoch_v2"

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from src.generation.cases import generation_cases_config as config_service


class NoReplacementError(RuntimeError):
    """The batch needs or admits no replacement now: its success deficit is closed or its minimum success rate stops it."""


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


def _write_new_json(path: Path, value: Mapping[str, Any]) -> None:
    """Publish one immutable JSON record without ever replacing a file; reject conflicting bytes.

    The complete record is linked to its name from a hidden sibling, so the file server refuses an existing name, whatever
    this client's cached view of the directory, and a later writer compares bytes.
    """
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8") + b"\n"
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        common.serialization.atomic_write_bytes(temporary, encoded)
        os.link(temporary, path)
    except FileExistsError as error:
        if path.read_bytes() != encoded:
            msg = f"Immutable campaign evidence conflicts at {path}."
            raise FileExistsError(msg) from error
    finally:
        temporary.unlink(missing_ok=True)


def _require_attempt_contract(attempt: Mapping[str, Any], *, label: object) -> None:
    """Reject an attempt record of another schema or a solver attempt without a typed runtime reason."""
    if attempt.get("schema_kind") != _ATTEMPT_SCHEMA_KIND or (
        attempt.get("class") == "solver" and attempt.get("reason_code") not in {*RUNTIME_SOLVER_REASONS, UNCLASSIFIED_SOLVER_REASON}
    ):
        msg = f"Candidate attempt is not a {_ATTEMPT_SCHEMA_KIND} record with a typed solver reason: {label}."
        raise ValueError(msg)


def _root(task: str, campaign_name: str, storage_root: Path | str | None) -> Path:
    """Resolve and contain one campaign root without aliasing an existing symlink."""
    root = common.paths.resolve_generation_campaign_directory(task, campaign_name, storage_root=storage_root)
    storage = common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
    if not root.resolve(strict=False).is_relative_to(storage) or any(
        path.is_symlink() for path in (root, *root.parents) if path.is_relative_to(storage)
    ):
        msg = f"Campaign path is outside its storage root or is a symlink: {root}."
        raise ValueError(msg)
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
    )


def _require_design_recipe(plan: Mapping[str, Any]) -> None:
    """Refuse a frozen plan whose keyed assignments, recipe or point-list digest disagrees with its batches.

    The keyed assignments, from which replacements and seeds are resolved, repeat those that the scientific digest binds. A
    Sobol plan holds no point list; a point-list plan holds the canonical list under its digest.
    """
    for batch in plan["batches"]:
        if batch["assignments"] != {str(item["case_index"]): item for item in batch["scientific_values"]["assignments"]}:
            msg = f"Frozen batch {batch['batch_name']!r} keys other assignments than its scientific values record."
            raise ValueError(msg)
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

    The frozen plan pre-registers a Dataset plan's ``minimum_success_rate``; reattaching must repeat it exactly.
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
            _write_new_json(plan_path, expected)
    return root


def load_campaign_plan(
    task: str,
    campaign_name: str,
    *,
    storage_root: Path | str | None = None,
    requested: config_service.CampaignConfig | None = None,
) -> dict[str, Any]:
    """Read the frozen resolved plan without reopening mutable YAML; this is the one reader of ``campaign_plan.json``.

    A caller that reopens the campaign for a requested configuration passes it as ``requested``: the minimum success rate
    is outside the campaign digest, so its authored rate must equal the frozen plan's.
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
    if requested is not None and (rate := _authored_rate(requested.authored_value)) != (frozen_rate := _authored_rate(plan["authored_value"])):
        msg = (
            f"The minimum success rate is pre-registered per Source: {campaign_name!r} records {frozen_rate} from its authored plan, but "
            f"the plan now requests {rate}. Restore the recorded value, lower it explicitly with amend-replacements, or create a new Source."
        )
        raise ValueError(msg)
    return plan


def _campaign_parts(manifest: Mapping[str, Any]) -> tuple[str, str]:
    """Return the task and Source name of a canonical campaign handle; execution epochs exist for no other handle."""
    parts = common.paths.campaign_run_parts(str(manifest["campaign_run_id"]))
    if parts is None:
        msg = "Execution epochs are reserved for canonical campaigns."
        raise ValueError(msg)
    return parts


def execution_epochs(manifest: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Read the campaign's epochs in order; a later epoch with the same first submission supersedes an idle one."""
    root = _root(*_campaign_parts(manifest), Path(str(manifest["remote_storage_root"])))
    records = tuple(_read_json(path) for path in sorted(_epochs_directory(root).glob("epoch_*.json")))
    identity_fields = (_EPOCH_SCHEMA_KIND, manifest["campaign_run_id"], manifest["campaign_digest"])
    if any((record.get("schema_kind"), record.get("campaign_run_id"), record.get("campaign_digest")) != identity_fields for record in records):
        msg = f"An execution epoch below {root} has an unsupported schema or belongs to another campaign."
        raise ValueError(msg)
    return records


def append_execution_epoch(manifest: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """Persist a source/resource binding only for the next unsent submission."""
    root = _root(*_campaign_parts(manifest), Path(str(manifest["remote_storage_root"])))
    index = len(execution_epochs(manifest)) + 1
    payload = {
        **record,
        "schema_kind": _EPOCH_SCHEMA_KIND,
        "campaign_run_id": manifest["campaign_run_id"],
        "campaign_digest": manifest["campaign_digest"],
        "epoch_index": index,
        "first_submission_index": len(manifest["submissions"]) + 1,
    }
    _write_new_json(_epochs_directory(root) / f"epoch_{index:04d}.json", payload)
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
    _write_new_json(common.paths.resolve_generation_case_reservation_path(staging), reservation)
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
            requested = {
                "candidate_position": candidate_position,
                "target_slot": target_slot,
                "sample": dict(sample),
                "derived_seeds": dict(derived_seeds),
                "batch_id": resolved_batch_id,
                "design_evidence": None if design_evidence is None else dict(design_evidence),
            }
            differing = [name for name, value in requested.items() if reservation.get(name) != value]
            if differing:
                msg = f"The reservation of {material} {reservation['case_id']} differs from the request in {', '.join(differing)}."
                if differing == ["sample"]:
                    msg += (
                        " Its inputs were generated again, and they repeat bit for bit only on the CPU type of the node that reserved the"
                        " case: rerun the same command until it runs on that type."
                    )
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
        _write_new_json(path, record)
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
    case_input_id: str | None,
    simulation_case_id: str | None,
    case_hdf5_relative: str | None,
    case_hdf5_sha256: str | None,
    evidence: Mapping[str, Any],
    storage_root: Path | str | None = None,
) -> Path:
    """Commit one terminal success or science-level failure decision; only a twin whose inputs were refused (stage ``inputs``) has no identities."""
    if outcome not in {"successful", "failed"} or not stage or not detail:
        msg = "Terminal candidate decision is malformed."
        raise ValueError(msg)
    if outcome == "failed" and (failure_class not in {"solver", "validation"} or not reason_code):
        msg = "A terminal failure requires an explicit solver/validation decision."
        raise ValueError(msg)
    if outcome == "successful" and (failure_class is not None or reason_code is not None):
        msg = "A successful candidate cannot carry a failure decision."
        raise ValueError(msg)
    if not (case_input_id and simulation_case_id) and (outcome, stage) != ("failed", "inputs"):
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


def _design_index(batch: Mapping[str, Any], reservation: Mapping[str, Any]) -> int:
    """Return the design point of one candidate of a frozen batch: a replacement names its own, an original holds that of its slot."""
    return int((reservation["design_evidence"] or batch["assignments"][str(reservation["target_slot"])])["design_index"])


def _test_cases(plan: Mapping[str, Any], material: str, rows: Sequence[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Index one material's candidates of the test design, the base cases of its twins, by design point."""
    return {
        _design_index(batch, row["reservation"]): row
        for batch in plan["batches"]
        if (batch["material_family"], batch["sampling_regime"]) == (material, "test")
        for row in rows
        if row["reservation"]["batch_id"] == batch["batch_id"]
    }


def _solved_points(tests: Mapping[int, Mapping[str, Any]]) -> frozenset[int]:
    """Return the test points a successful case solved, on which a twin has its partner."""
    return frozenset(point for point, row in tests.items() if selection_service.slot_state(row) == "filled")


def _bind_twins(plan: Mapping[str, Any], batch: Mapping[str, Any], rows: Sequence[dict[str, Any]]) -> None:
    """Give every twin of one batch its ``base`` candidate and every open slot its ``next_point``, with ``exhausted`` where none is left.

    A slot is open when its cases failed or solved beside a failed base case. Its next point is known once the test design has
    all its successes, because until then a replacement can still add a base case.
    """
    twins = [row for row in rows if row["reservation"]["batch_id"] == batch["batch_id"]]
    tests = _test_cases(plan, batch["material_family"], rows)
    for row in twins:
        row["base"] = tests.get(_design_index(batch, row["reservation"]))
    solved, science = _solved_points(tests), batch["scientific_values"]
    if len(solved) < science["parameter_ood"]["base_design"]["case_count"]:
        return
    earlier = [row["reservation"]["design_evidence"] for row in twins if row["reservation"]["origin"] == "replacement"]
    for original in selection_service.unfilled_originals(twins):
        point = _next_replacement_point(science, original["reservation"]["target_slot"], earlier, solved)
        original.update(next_point=point, exhausted=point is None)


def candidate_records(task: str, campaign_name: str, *, storage_root: Path | str | None = None) -> tuple[dict[str, Any], ...]:
    """Read every reserved candidate through one bounded frozen campaign plan, the twins of a test design bound to their base cases."""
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
    for batch in plan["batches"]:
        if "base_design" in batch["scientific_values"]["parameter_ood"]:
            _bind_twins(plan, batch, rows)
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
    """Publish one immutable exact success membership with decision byte hashes."""
    root = _root(task, campaign_name, storage_root)
    with common.locking.exclusive_file_lock(_controller_lock(root), blocking=True):
        receipt = _selected_pool_receipt(task, campaign_name, storage_root=storage_root)
        _write_new_json(common.paths.resolve_generation_selected_pool_path(root), receipt)
    return receipt


def _authored_rate(authored_value: Mapping[str, Any] | None) -> float | None:
    """Return the minimum success rate an authored Dataset plan pre-registers, or ``None`` without one."""
    from src.generation.cases import generation_cases_config as config_service  # noqa: PLC0415 -- runtime-only config validation

    return config_service.authored_minimum_success_rate(authored_value)


def _material_amendments(plan: Mapping[str, Any], material_family: str, *, storage_root: Path | str | None) -> tuple[dict[str, Any], ...]:
    """Read one material's explicit lowerings of the plan's minimum success rate in their order."""
    directory = common.paths.resolve_generation_material_amendments_directory(
        plan["task"], plan["source_name"], material_family, storage_root=storage_root
    )
    records = tuple(_read_json(path) for path in sorted(directory.glob("amendment_*.json")))
    owner = (_AMENDMENT_SCHEMA_KIND, plan["campaign_digest"], material_family)
    if any((record.get("schema_kind"), record.get("campaign_digest"), record.get("material_family")) != owner for record in records):
        msg = f"A minimum success rate amendment in {directory} has an unsupported schema or belongs to another campaign or material."
        raise ValueError(msg)
    return records


def _current_rate(plan: Mapping[str, Any], amendments: Sequence[Mapping[str, Any]]) -> float:
    """Return the rate of the last amendment, else the plan's authored rate, else s = 1."""
    if amendments:
        return float(amendments[-1]["minimum_success_rate"])
    authored = _authored_rate(plan["authored_value"])
    return DEFAULT_MINIMUM_SUCCESS_RATE if authored is None else authored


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

    The stop is per material: ``minimum_success_rate`` is the material's one rate (the plan's, or its last amendment's)
    and ``amendments`` the explicit lowerings, and ``successful`` (k) and ``decided`` (n) count every original and replacement of
    the material, over all its designs, with a terminal decision, read from ``records`` when the caller decides on that
    same snapshot. A stopped material admits no fresh candidate until an amendment lowers its rate below the bound.
    """
    plan = load_campaign_plan(task, campaign_name, storage_root=storage_root)
    records = candidate_records(task, campaign_name, storage_root=storage_root) if records is None else records
    histories = {material: _material_amendments(plan, material, storage_root=storage_root) for material in _plan_materials(plan)}
    policy: list[dict[str, Any]] = []
    for batch in plan["batches"]:
        amendments = histories[batch["material_family"]]
        rate = _current_rate(plan, amendments)
        successful, decided = selection_service.decided_counts(
            [row for row in records if row["reservation"]["material_family"] == batch["material_family"]]
        )
        policy.append(
            {
                "material_family": batch["material_family"],
                "sampling_regime": batch["sampling_regime"],
                "batch_id": batch["batch_id"],
                "minimum_success_rate": rate,
                "amendments": [{key: amendment[key] for key in ("amendment_index", "minimum_success_rate", "reason")} for amendment in amendments],
                "successful": successful,
                "decided": decided,
                # A finite point list runs every point: no statistical stop holds one back.
                "stopped": "point_list" not in plan and selection_service.success_rate_stopped(successful, decided, minimum_success_rate=rate),
            }
        )
    return policy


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
        if common.paths.resolve_generation_selected_pool_path(root).exists():
            msg = "A sealed selected-success pool cannot change its minimum success rate."
            raise RuntimeError(msg)
        amendments = _material_amendments(plan, material_family, storage_root=storage_root)
        current = _current_rate(plan, amendments)
        if rate > current:
            msg = f"A minimum success rate can only be lowered: {rate} is above the current {current}."
            raise ValueError(msg)
        if rate < current:
            index = len(amendments) + 1
            directory = common.paths.resolve_generation_material_amendments_directory(task, campaign_name, material_family, storage_root=storage_root)
            record = {
                "schema_kind": _AMENDMENT_SCHEMA_KIND,
                "campaign_digest": plan["campaign_digest"],
                "material_family": material_family,
                "amendment_index": index,
                "minimum_success_rate": rate,
                "reason": reason.strip(),
            }
            _write_new_json(directory / f"amendment_{index:04d}.json", record)
        return current, rate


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


def _next_replacement_point(
    science: Mapping[str, Any], target_slot: int, earlier: Sequence[Mapping[str, Any]], solved: Collection[int]
) -> int | None:
    """Return the design point of the next replacement for one slot after the designs of its batch's ``earlier`` replacements.

    A natural design continues after its originals, as every design did under the former recipe. A twin goes on from the test
    point of its slot, around the ``solved`` test points, to the first that no twin of its unit and tail has had; ``None``
    without one.
    """
    slots = {item["case_index"]: item for item in science["assignments"]}
    if "base_design" not in science["parameter_ood"]:
        return len(slots) + len(earlier)
    start = slots[target_slot]["design_index"]
    twins = [*slots.values(), *({**slots[design["target_slot"]], "design_index": design["design_index"]} for design in earlier)]
    moved = [(twin["ood_unit_id"], sampling_service.ood_tail_index(science["material"], twin)) for twin in (slots[target_slot], *twins)]
    used = {twin["design_index"] for twin, unit_and_tail in zip(twins, moved[1:], strict=True) if unit_and_tail == moved[0]}
    return min(set(solved) - used, key=lambda point: (point <= start, point), default=None)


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
    earlier: Sequence[Mapping[str, Any]],
    *,
    solved: Collection[int] = (),
    storage_root: Path | str | None = None,
) -> config_service.GenerationConfig:
    """Reconstruct a published replacement from its frozen assignment, without mutable YAML, a new campaign or a new draw.

    ``earlier`` holds the replacement reservations before this one in their order. They name the points already used, and a
    twin takes one of its material's ``solved`` test points, so the replacement must hold exactly the point that its planning
    gave it.
    """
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
    designs = [item["design_evidence"] for item in earlier if item["batch_id"] == parent.batch_id]
    plan = load_campaign_plan(campaign.profile.id, campaign.source_name, storage_root=storage_root)
    if (
        plan["campaign_digest"] != campaign.campaign_digest
        or (reservation.get("task"), reservation.get("campaign_name"), reservation.get("campaign_digest"))
        != (campaign.profile.id, campaign.source_name, campaign.campaign_digest)
        or design.get("parent_batch_id") != parent.batch_id
        or design.get("parent_scientific_config_digest") != parent.scientific_config_digest
        or design["target_slot"] not in parent.assignments
        or ordinal != len(designs) + 1
        or design["design_index"] != _next_replacement_point(parent.scientific_values, design["target_slot"], designs, solved)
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
    """Derive the one-case replacement batch that executes the next unused point of the batch's design.

    The k-th replacement of a batch of N originals takes design point N + k - 1, so replacements are prefix-stable. A
    parameter-OOD replacement takes the unit and tail of the slot it fills, whose twin or base case failed, so the accepted
    counts stay balanced, on the next solved test point that no twin of the unit and tail has used (``_bind_twins``).

    Raises
    ------
    NoReplacementError
        If the batch's records, read here, leave no success deficit, its material's minimum success rate stops it or a twin
        still waits for the test design; a decision recorded after the caller's own check leads here, so the caller ends
        planning for this batch.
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
    rate = _current_rate(plan, _material_amendments(plan, material, storage_root=storage_root))
    if selection_service.success_rate_stopped(*selection_service.decided_counts(material_records), minimum_success_rate=rate):
        msg = "The material is stopped by its minimum success rate and admits no replacement."
        raise NoReplacementError(msg)
    available = selection_service.unfilled_originals(batch_records)
    if not available:
        msg = "Replacement deficit has no settled failed target slot."
        raise RuntimeError(msg)
    failed_primary = available[0]
    target_slot = int(failed_primary["reservation"]["target_slot"])
    twins = "base_design" in parent.scientific_values["parameter_ood"]
    if twins and "next_point" not in failed_primary:
        msg = "A twin is replaced only once every success of its material's test design is known."
        raise NoReplacementError(msg)
    earlier = [row["reservation"]["design_evidence"] for row in batch_records if row["reservation"]["origin"] == "replacement"]
    ordinal = len(earlier) + 1
    case_index = len(material_records) + 1
    design = {
        "schema_kind": _REPLACEMENT_DESIGN_SCHEMA_KIND,
        "parent_batch_id": batch_id,
        "parent_scientific_config_digest": parent.scientific_config_digest,
        "parent_failed_case_id": failed_primary["reservation"]["case_id"],
        "candidate_id": "",
        "candidate_ordinal": ordinal,
        "design_index": failed_primary["next_point"] if twins else _next_replacement_point(parent.scientific_values, target_slot, earlier, ()),
        "target_slot": target_slot,
        "material_case_index": case_index,
        "batch_locator_regime": "",
    }
    design["batch_locator_regime"] = _replacement_locators(parent, design)[1]
    design["candidate_id"] = _replacement_candidate_id(design)
    final = _resolved_replacement_batch(campaign, parent, design)
    if not twins:  # a twin that sampling refuses is decided with its inputs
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
        campaign_id=plan["campaign_id"],
        campaign_purpose=plan["campaign_purpose"],
        domain_profile=str(plan["domain_profile"]),
        profile=profile,
        template=template,
        material_inventory=tuple(plan["materials"]),
        source_registry=copy.deepcopy(plan["source_registry"]),
        source_files=source_paths,
        total_case_count=int(plan["total_case_count"]),
        batches=batches,
        duplicate_case_input_policy=plan["duplicate_case_input_policy"],
        execution_values=copy.deepcopy(plan["execution_values"]),
        root_seed=int(plan["root_seed"]),
        designs=copy.deepcopy(plan["original_design_sizes"]),
        selected_targets={material: int(count) for material, count in plan["selected_targets"].items()},
        scientific_overrides=copy.deepcopy(plan["scientific_overrides"]),
        producer_identity=copy.deepcopy(plan["producer_identity"]),
        execution_overrides=copy.deepcopy(plan.get("execution_overrides", {})),
        point_list=copy.deepcopy(plan.get("point_list")),
    )
    records = candidate_records(task, name, storage_root=storage)
    solved = {material: _solved_points(_test_cases(plan, material, records)) for material in _plan_materials(plan)}
    reservations = [row["reservation"] for row in records if row["reservation"]["origin"] == "replacement"]
    replacements = tuple(
        replacement_batch_from_reservation(
            campaign, reservation, reservations[:position], solved=solved[reservation["material_family"]], storage_root=storage
        )
        for position, reservation in enumerate(reservations)
    )
    if len({batch.batch_name for batch in (*batches, *replacements)}) != len(batches) + len(replacements):
        msg = "Frozen replacement batch names are duplicated."
        raise ValueError(msg)
    return replace(campaign, batches=(*batches, *replacements), total_case_count=campaign.total_case_count + len(replacements))
