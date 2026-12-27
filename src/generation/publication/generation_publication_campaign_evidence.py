"""Own current campaign-run identity and persisted scheduler evidence.

Responsibilities:
  - Resolve canonical campaign, execution-record, and node-job directory paths, invert a node directory to its campaign, and admit run manifests
  - Reconstruct the exact resolved campaign bound to a launched run

Design principles:
  - Campaign state is independent of purpose-specific terminal evidence
  - Frozen scientific plans own continuation while authored locators are validated separately
  - The feeder is the only writer of a run manifest, so a reader checks its schema, its identity and its source snapshot, not every field again

This module does NOT:
  - Submit scheduler jobs, publish tickets, or classify scientific case outcomes
  - Publish Dataset membership or execute solver work

Notes:
  Persisted contract (run.json):
    - ``node_jobs`` records one Slurm node job each; ``slurm_job_ids`` lists their allocation ids in record order.
    - ``submissions`` records one dispatch (one ticket for one case step) each and references a node job by token.
    - ``node_job_intent`` names the single unresolved ``submitting`` node job.

"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src import common

if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.generation.cases import generation_cases_config as config_service

RUN_SCHEMA_KIND: Final = "generation_campaign_run_v2"
NODE_JOBS_DIRNAME: Final = "node_jobs"
NODE_JOB_TOKEN_PATTERN: Final = re.compile(r"[a-z0-9]{16}")
_RUN_MANIFEST_KEYS: Final = frozenset(
    {
        "schema_kind",
        "campaign_run_id",
        "campaign_name",
        "source_name",
        "campaign_id",
        "campaign_digest",
        "campaign_config",
        "simulation_profile",
        "selected_batch_names",
        "git_commit",
        "execution_config_digest",
        "slurm_job_ids",
        "node_jobs",
        "node_job_intent",
        "scheduler_log_directory",
        "submission_config",
        "submissions",
        "remote_storage_root",
        "campaign_meta_directory",
        "batches",
        "state",
    }
)
_RUN_STATES: Final = frozenset(
    {
        "ready",
        "active",
        "scheduler_unknown",
        "completed_with_failures",
        "staged",
        "blocked",
        "complete",
        "license_wait_exhausted",
        "cancel_requested",
        "force_cancel_requested",
    }
)


def campaign_run_directory(
    run_id: str,
    *,
    storage_root: Path | str | None,
) -> Path:
    """Return one persistent campaign-run metadata directory."""
    safe_id = common.paths.validate_logical_name(run_id, label="campaign_run_id")
    if (parts := common.paths.campaign_run_parts(safe_id)) is not None:
        task, campaign_name = parts
        return common.paths.resolve_generation_campaign_directory(task, campaign_name, storage_root=storage_root)
    message = "Campaign-run identity must be one canonical Source handle."
    raise ValueError(message)


def campaign_execution_directory(
    run_id: str,
    *,
    storage_root: Path | str | None,
) -> Path:
    """Return the directory that holds every operational record of one campaign run."""
    return common.paths.resolve_generation_execution_directory(campaign_run_directory(run_id, storage_root=storage_root))


def campaign_run_manifest_path(
    run_id: str,
    *,
    storage_root: Path | str | None,
) -> Path:
    """Return the persistent campaign-run manifest path."""
    return common.paths.resolve_generation_run_manifest_path(campaign_execution_directory(run_id, storage_root=storage_root))


def node_job_relative_directory(token: str) -> str:
    """Return the run-directory-relative node directory persisted for one node-job token."""
    if not isinstance(token, str) or NODE_JOB_TOKEN_PATTERN.fullmatch(token) is None:
        message = f"Node-job token must match {NODE_JOB_TOKEN_PATTERN.pattern!r}, got {token!r}."
        raise ValueError(message)
    return (common.paths.resolve_generation_execution_directory(Path()) / NODE_JOBS_DIRNAME / token).as_posix()


def node_job_campaign_directory(node_directory: Path | str) -> Path | None:
    """Invert one campaign node directory to its campaign directory, or return ``None`` for any other node directory."""
    directory = Path(node_directory)
    if NODE_JOB_TOKEN_PATTERN.fullmatch(directory.name) is None:
        return None
    relative = Path(node_job_relative_directory(directory.name))
    campaign = Path(*directory.parts[: -len(relative.parts)])
    return campaign if len(directory.parts) > len(relative.parts) and campaign / relative == directory else None


def campaign_node_job_directory(
    run_id: str,
    token: str,
    *,
    storage_root: Path | str | None,
) -> Path:
    """Return the node directory (tickets, receipts, control, worker records) of one node job."""
    return campaign_run_directory(run_id, storage_root=storage_root) / node_job_relative_directory(token)


def load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    """Load one required JSON object."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        message = f"Could not load {label}: {path}"
        raise ValueError(message) from error
    if not isinstance(value, dict):
        message = f"{label} must contain one JSON object: {path}"
        raise TypeError(message)
    return value


def resolve_campaign_config_path(value: Any) -> Path:
    """Resolve one safe repository-relative campaign configuration path."""
    if not isinstance(value, str) or not value:
        message = "Campaign-run campaign_config must be non-empty repository-relative text."
        raise TypeError(message)
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("configs",) or relative.suffix != ".yaml":
        message = f"Campaign-run campaign_config is not a canonical generation campaign path: {value!r}."
        raise ValueError(message)
    repository = common.paths.get_project_root().resolve()
    candidate = repository / relative
    resolved = candidate.resolve()
    if resolved != candidate:
        message = f"Campaign-run campaign_config contains a symlink: {value!r}."
        raise ValueError(message)
    try:
        resolved.relative_to(repository)
    except ValueError as error:
        message = f"Campaign-run campaign_config escapes the repository: {value!r}."
        raise ValueError(message) from error
    if not resolved.is_file() or resolved.is_symlink():
        message = f"Campaign-run campaign_config is missing or unsafe: {resolved}."
        raise FileNotFoundError(message)
    return resolved


def _require_source_snapshot(manifest: Mapping[str, Any], *, storage: Path) -> None:
    """Check the frozen source snapshot of one run below an explicit read root, without rewriting its persisted locator."""
    snapshot = manifest["source_snapshot"]
    locator, origin = Path(snapshot["path"]), Path(manifest["remote_storage_root"])
    path = storage / locator.relative_to(origin) if locator.is_relative_to(origin) else locator
    root = common.paths.get_source_snapshots_root(storage_root=storage)
    if not path.resolve().is_relative_to(root) or not path.is_file() or common.serialization.file_sha256(path) != snapshot["sha256"]:
        message = f"Campaign source snapshot is missing, outside its storage root, or changed: {path}."
        raise ValueError(message)


def load_campaign_run(
    run_id: str,
    *,
    storage_root: Path | str | None = None,
) -> dict[str, Any]:
    """Load one persisted dynamic-feeder campaign run and check its schema, identity, submission intent and source snapshot."""
    manifest = load_json_object(
        campaign_run_manifest_path(run_id, storage_root=storage_root),
        label="campaign-run manifest",
    )
    if (
        manifest.get("schema_kind") != RUN_SCHEMA_KIND
        or set(manifest) - {"source_snapshot"} != _RUN_MANIFEST_KEYS
        or manifest["campaign_run_id"] != run_id
        or manifest["state"] not in _RUN_STATES
    ):
        message = f"Unsupported or malformed campaign-run manifest: {run_id}."
        raise ValueError(message)
    intent = manifest["node_job_intent"]
    unresolved = [record["token"] for record in manifest["node_jobs"] if record["status"] == "submitting"]
    job_ids = [record["job_id"] for record in manifest["node_jobs"] if record["job_id"] is not None]
    if unresolved != ([] if intent is None else [intent]) or job_ids != manifest["slurm_job_ids"]:
        message = f"Campaign-run node jobs disagree with the submission intent or the scheduler job IDs: {run_id}."
        raise ValueError(message)
    if "source_snapshot" in manifest:
        _require_source_snapshot(manifest, storage=common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve())
    return manifest


def campaign_from_manifest(
    manifest: Mapping[str, Any],
    *,
    require_executable: bool = True,
) -> config_service.CampaignConfig:
    """Resolve the frozen source campaign for continuation or inspection."""
    from src.generation import generation_campaign_lifecycle as lifecycle  # noqa: PLC0415 -- frozen source plan owner

    return lifecycle.campaign_from_frozen_run(manifest, require_executable=require_executable)
