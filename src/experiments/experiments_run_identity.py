"""Build and publish exact experiment identity evidence apart from human labels.

Responsibilities:
  - Digest complete resolved run configurations and authored config sources
  - Record exact Dataset IDs, content identities, grouping, and repository provenance
  - Read a frozen job's commit and dirty state from its source snapshot instead of Git
  - Name the frozen source tree the executing process runs in, inside a Slurm ML container or in tree mode
  - Bind matched A0/B/A1 comparison children under one immutable parent record
  - Admit an earlier start's parent record by its identity digest and reject one with different exact inputs

Design principles:
  - Human labels locate records but never substitute for exact identity evidence
  - Repository state is provenance and is excluded from the parent identity digest
  - A Slurm ML job runs from a Git-free source tree, so its evidence comes from the submitted provenance and the retained snapshot
  - Parent metadata references child artifacts without copying or linking them

This module does NOT:
  - Allocate child run leaves, execute training, or admit checkpoints
  - Infer scientific compatibility from human labels
  - Rewrite an existing experiment record

Notes:
  Parent records live in a pair directory and refer to the seed group's shared A0
  as ``../a0`` and to the owned B/A1 leaves as ``b`` and ``a1``; beside them lies
  ``a1k-<k>``, the recorded A1 trained with its own k. A child is its path plus its config digest.
  Producing Git evidence is provenance, not a compatibility predicate or a claim
  that corresponding bytes are retained. Inside a Slurm ML job (ML_SLURM_PROVENANCE
  set) the commit is the submitted one and the run is dirty when the snapshot
  ``source_snapshots/<commit12>-<fingerprint12>/snapshot.json`` lists untracked
  files or a non-empty tracked diff; a missing snapshot fails.

"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from src import common
from src.learning.training import learning_training_checkpoint as training_checkpoint

from .config import experiments_config_loader as config_loader
from .config import experiments_config_naming as config_naming

EXPERIMENT_RECORD_SCHEMA_KIND: Final = "experiment_transient_parent"
SLURM_PROVENANCE_VARIABLE: Final = "ML_SLURM_PROVENANCE"
_SNAPSHOT_MANIFEST_FILENAME: Final = "snapshot.json"
_EMPTY_DIFF_SHA256: Final = hashlib.sha256(b"").hexdigest()
_TREE_NAME_PART_LENGTH: Final = 12
_SHARED_A0_PATH: Final = "../a0"
_NON_IDENTITY_KEYS: Final = frozenset({"parent_identity_sha256", "source_repository", "authored_config"})


def resolved_config_digest(config: Mapping[str, Any]) -> str:
    """Return the complete resolved-config identity digest."""
    return common.serialization.canonical_json_sha256(copy.deepcopy(dict(config)))


def source_tree_name(source_commit: object, source_fingerprint_sha256: object) -> str:
    """
    Return the ``<commit12>-<fingerprint12>`` name of a frozen source tree and its snapshot.

    Raises
    ------
    ValueError
        If the commit is not a full lowercase Git object ID or the fingerprint is not a lowercase SHA256.

    """
    if not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        msg = f"Source commit must be a full lowercase 40-character Git object ID, got {source_commit!r}."
        raise ValueError(msg)
    if not isinstance(source_fingerprint_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", source_fingerprint_sha256) is None:
        msg = f"Source fingerprint must be a lowercase SHA256, got {source_fingerprint_sha256!r}."
        raise ValueError(msg)
    return f"{source_commit[:_TREE_NAME_PART_LENGTH]}-{source_fingerprint_sha256[:_TREE_NAME_PART_LENGTH]}"


def _submitted_source(raw_provenance: str) -> tuple[Any, Any]:
    """Return the unvalidated commit and fingerprint every worker operation records; ``source_tree_name`` validates them."""
    try:
        provenance = json.loads(raw_provenance)
    except json.JSONDecodeError as error:
        msg = f"{SLURM_PROVENANCE_VARIABLE} must contain valid JSON from the Slurm worker."
        raise ValueError(msg) from error
    if not isinstance(provenance, Mapping):
        msg = f"{SLURM_PROVENANCE_VARIABLE} must contain a JSON object."
        raise TypeError(msg)
    return provenance.get("source_commit"), provenance.get("source_worktree_sha256")


def _frozen_source_evidence(raw_provenance: str) -> dict[str, str | bool | None]:
    """Describe the frozen source a Slurm ML job runs from using its retained snapshot, never Git."""
    commit, fingerprint = _submitted_source(raw_provenance)
    manifest_path = common.paths.get_source_snapshots_root() / source_tree_name(commit, fingerprint) / _SNAPSHOT_MANIFEST_FILENAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        msg = f"Source snapshot of the submitted job is missing: {manifest_path}"
        raise FileNotFoundError(msg)
    manifest = json.loads(manifest_path.read_bytes())
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("git_commit") != commit
        or manifest.get("source_fingerprint_sha256") != fingerprint
        or not isinstance(manifest.get("untracked"), list)
    ):
        msg = f"Source snapshot does not match the submitted commit and fingerprint: {manifest_path}"
        raise ValueError(msg)
    return {"commit": commit, "dirty": bool(manifest["untracked"]) or manifest.get("tracked_diff_sha256") != _EMPTY_DIFF_SHA256}


def source_repository_evidence() -> dict[str, str | bool | None]:
    """
    Return bounded read-only commit and dirty-state provenance of the executing source.

    A Slurm ML job runs from a frozen source tree without Git, so inside one
    (``ML_SLURM_PROVENANCE`` set) the evidence comes from the submitted provenance
    and the retained snapshot; elsewhere it comes from the live Git checkout.

    Raises
    ------
    FileNotFoundError
        Inside a Slurm ML job if the source snapshot named by the provenance is missing.
    ValueError
        Inside a Slurm ML job if the provenance or its snapshot is malformed or inconsistent.

    """
    raw_provenance = os.environ.get(SLURM_PROVENANCE_VARIABLE)
    if raw_provenance is not None:
        return _frozen_source_evidence(raw_provenance)
    executable = shutil.which("git")
    if executable is None:
        return {"commit": None, "dirty": None}
    try:
        revision = subprocess.run(  # noqa: S603 -- trusted absolute executable and fixed arguments
            [executable, "rev-parse", "HEAD"],
            cwd=common.paths.get_project_root(),
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        status = subprocess.run(  # noqa: S603 -- trusted absolute executable and fixed arguments
            [executable, "status", "--porcelain", "--untracked-files=normal"],
            cwd=common.paths.get_project_root(),
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    commit = revision.stdout.strip() if revision.returncode == 0 else None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return {"commit": commit or None, "dirty": dirty}


def executing_source_tree_id() -> str | None:
    """
    Return the frozen source tree this process executes in, or ``None`` outside one.

    A Slurm ML job sees its tree only as the container's repository mount and never
    ``SOURCE_TREE_ID``, so it is named from the submitted commit and fingerprint that
    every worker operation records, artifact jobs included; any other process names
    it through ``SOURCE_TREE_ID``.

    Raises
    ------
    ValueError
        If the job's provenance or ``SOURCE_TREE_ID`` cannot name a tree.
    TypeError
        If the job's provenance is not a JSON object.

    """
    raw_provenance = os.environ.get(SLURM_PROVENANCE_VARIABLE)
    if raw_provenance is None:
        return common.paths.source_tree_id()
    return source_tree_name(*_submitted_source(raw_provenance))


def authored_config_evidence(config_path: Path | str) -> dict[str, str]:
    """Return exact source path, basename, and content hash for one authored YAML."""
    requested = Path(config_path).expanduser()
    if requested.is_symlink():
        msg = f"Authored experiment config is missing or unsafe: {requested}."
        raise ValueError(msg)
    source = requested.resolve(strict=True)
    if not source.is_file():
        msg = f"Authored experiment config is missing or unsafe: {source}."
        raise ValueError(msg)
    project_root = common.paths.get_project_root().expanduser().resolve(strict=False)
    try:
        label = source.relative_to(project_root).as_posix()
    except ValueError:
        label = str(source)
    return {
        "path": label,
        "basename": source.name,
        "sha256": common.serialization.file_sha256(source),
    }


def dataset_identity_evidence(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return exact Dataset selections and their optional immutable logical records."""
    data = config.get("data")
    if not isinstance(data, Mapping):
        msg = "Resolved experiment config must contain data identity."
        raise TypeError(msg)
    train = common.paths.validate_logical_name(data.get("train_dataset"), label="data.train_dataset")
    selection_key = "material_ood_datasets"
    raw_selected = data.get(selection_key)
    if not isinstance(raw_selected, list):
        msg = f"Resolved data.{selection_key} must be a list."
        raise TypeError(msg)
    selected = [common.paths.validate_logical_name(value, label=f"data.{selection_key}") for value in raw_selected]
    return {"train_dataset": train, selection_key: selected}


def run_identity_evidence(config: Mapping[str, Any], *, config_path: Path | str) -> dict[str, Any]:
    """Build one exact run identity record for local summary publication."""
    run = config.get("run")
    if not isinstance(run, Mapping):
        msg = "Resolved experiment config must contain run identity."
        raise TypeError(msg)
    return {
        "schema_kind": "experiment_run_identity",
        "parent_label": config_naming.parent_label(run["layout"]),
        "run_name": run["name"],
        "resolved_config_sha256": resolved_config_digest(config),
        "authored_config": authored_config_evidence(config_path),
        "dataset_identity": dataset_identity_evidence(config),
        "seed": run["seed"],
        "layout": copy.deepcopy(run["layout"]),
        "source_repository": source_repository_evidence(),
    }


def _pair_a1(stage_a1: Mapping[str, Any]) -> dict[str, Any]:
    """Return the A1 its pair's record names: ``stage_a1`` with the seed group's k, whatever k of its own it trains."""
    pair_a1 = copy.deepcopy(dict(stage_a1))
    pair_a1["training"]["units_per_update"] = pair_a1["training"]["matched_a1_b"]["a0_units_per_update"]
    layout = pair_a1["run"]["layout"]
    return config_loader.finalize_run_layout(pair_a1, a0_id=layout["a0_id"], branch_id=layout["branch_id"], stage="a1", pair=layout["pair"])


def _child(config: Mapping[str, Any]) -> dict[str, str]:
    """Return the child entry of one stage: its run name, its path from the pair directory and its config digest."""
    stage = config["run"]["layout"]["stage"]
    return {
        "run_name": config["run"]["name"],
        "path": _SHARED_A0_PATH if stage == "a0" else stage,
        "semantic_config_sha256": training_checkpoint.config_digest(config),
    }


def build_transient_experiment_record(
    stage_a: Mapping[str, Any],
    stage_b: Mapping[str, Any],
    *,
    config_path: Path | str,
    stage_a1: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Build one complete matched A0/B/A1 parent record with non-semantic repository provenance.

    B's receipt binds the record, so an A1 with its own k changes nothing in it (:func:`experiment_children`).
    """
    children = {"stage_a0": _child(stage_a), "stage_b": _child(stage_b), "stage_a1": _child(_pair_a1(stage_a1))}
    record = {
        "schema_kind": EXPERIMENT_RECORD_SCHEMA_KIND,
        "topology": "a0_to_b_and_a1",
        "task": stage_a["task"],
        "parent_label": config_naming.parent_label(stage_b["run"]["layout"]),
        "layout": copy.deepcopy(stage_b["run"]["layout"]),
        "seed": stage_a["run"]["seed"],
        "authored_config": authored_config_evidence(config_path),
        "dataset_identity": dataset_identity_evidence(stage_a),
        "children": children,
        "handoff": {
            "source_run_name": children["stage_a0"]["run_name"],
            "target_run_names": [children["stage_b"]["run_name"], children["stage_a1"]["run_name"]],
            "initialization": "a0_best_full_common_fresh_controller",
        },
        "source_repository": source_repository_evidence(),
    }
    return {**record, "parent_identity_sha256": _parent_identity(record)}


def _parent_identity(record: Mapping[str, Any]) -> str:
    """Return the digest of a parent record's scientific content, its provenance and the recorded digest left out."""
    return common.serialization.canonical_json_sha256({key: value for key, value in record.items() if key not in _NON_IDENTITY_KEYS})


def validate_transient_experiment_record(value: object) -> dict[str, Any]:
    """Admit one parent record by its schema and by the identity digest that binds its content."""
    if not isinstance(value, dict) or value.get("schema_kind") != EXPERIMENT_RECORD_SCHEMA_KIND:
        msg = "Transient experiment record schema is unsupported."
        raise ValueError(msg)
    if value.get("parent_identity_sha256") != _parent_identity(value):
        msg = "Transient experiment parent identity digest does not match its payload."
        raise ValueError(msg)
    return copy.deepcopy(value)


def experiment_record_path(record: Mapping[str, Any], *, output_root: Path | str) -> Path:
    """Return the visible parent metadata path for one transient experiment."""
    layout = record["layout"]
    config = {"run": {"layout": layout}, "paths": {"output_root": str(output_root)}}
    return common.paths.resolve_config_branch_dir(config) / common.paths.EXPERIMENT_RECORD_FILENAME


def load_readonly_transient_experiment_record(
    marker: Path | str,
    *,
    experiments_root: Path | str | None = None,
) -> dict[str, Any]:
    """Read parent metadata and locate its actual root without model/tensor reads.

    ``experiments_root`` bounds catalog discovery. Explicit callers may locate a
    previously validated marker directly. No child completion or saved
    prediction admission follows from this step.
    """
    path = Path(marker).expanduser().absolute()
    if path.is_symlink() or not path.is_file():
        msg = f"Experiment parent must be one regular file: {path}"
        raise ValueError(msg)
    record = validate_transient_experiment_record(json.loads(path.read_text(encoding="utf-8")))
    output_root = common.paths.resolve_experiment_record_root(path, record["layout"], experiments_root=experiments_root)
    if experiment_record_path(record, output_root=output_root).resolve(strict=False) != path.resolve(strict=True):
        msg = "Parent metadata contradicts its physical layout."
        raise ValueError(msg)
    return {"record": record, "output_root": output_root}


def experiment_children(record: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """
    Return the children of a parent record as one saved stage of its pair has them, by ``stage_<name>``.

    The record names the A1 that shares the pair's k, also when the pair's A1 trains its own. Such an A1 stands in the
    recorded one's place for its own saved ``config`` alone, and only if it is the recorded one with another k.

    Raises
    ------
    ValueError
        If an A1 with its own k differs from the recorded A1 in anything else.

    """
    children = dict(record["children"])
    layout_stage = config["run"]["layout"]["stage"]
    if common.paths.matched_stage(layout_stage) != layout_stage:
        if _child(_pair_a1(config)) != children["stage_a1"]:
            msg = f"A1 {config['run']['name']} differs from the recorded A1 in more than its k."
            raise ValueError(msg)
        children["stage_a1"] = _child(config)
    return children


def resolve_readonly_experiment_child(
    record: Mapping[str, Any],
    child: Mapping[str, Any],
    *,
    marker: Path,
    output_root: Path | str,
) -> Path:
    """
    Resolve a declared child of a parent record at ``marker`` below ``output_root``, without admitting its execution or completion.

    A saved child must hold the config identity its parent declares: a completed one by the digest it recorded, with
    the config bytes its summary binds, any other by the digest of its saved config, as a resume does. A child without
    a saved config is only located.
    """
    if marker.resolve() != experiment_record_path(record, output_root=output_root).resolve():
        msg = "Parent record is not at its declared experiment branch location."
        raise ValueError(msg)
    run_dir = (marker.parent / child["path"]).resolve()
    config_path = run_dir / common.paths.RUN_CONFIG_FILENAME
    if config_path.is_file():
        from . import experiments_run as run_service  # noqa: PLC0415 -- saved summary access avoids the run/identity import cycle

        summary = run_service.read_run_summary(run_dir)
        if summary.get("status") == "completed":
            if summary["config_sha256"] != common.serialization.file_sha256(config_path):
                msg = f"Parent child config bytes disagree with its saved summary: {run_dir}"
                raise ValueError(msg)
            digest = summary["checkpoint_identity"]["effective_config_digest"]
        else:
            digest = training_checkpoint.config_digest(config_loader.validate_resolved_config(config_loader.load_yaml(config_path)))
        if digest != child["semantic_config_sha256"]:
            msg = f"Parent child scientific identity disagrees with its immutable parent: {run_dir}"
            raise ValueError(msg)
    return run_dir


def admit_fresh_transient_experiment_record(
    record: Mapping[str, Any],
    *,
    output_root: Path | str,
) -> Path:
    """Publish a parent record, or admit the one an earlier start published when it holds the same identity."""
    path = experiment_record_path(record, output_root=output_root)
    if not path.exists():
        return common.serialization.atomic_write_json(path, record)
    existing = validate_transient_experiment_record(json.loads(path.read_text(encoding="utf-8")))
    if existing["parent_identity_sha256"] != record["parent_identity_sha256"]:
        msg = (
            f"Scientific parent identity conflict at {path}: experiment={record['parent_label']!r}, "
            f"existing config identity={existing['parent_identity_sha256']}, requested config identity={record['parent_identity_sha256']}. "
            "Resume the matching run, or pass --revision <label> to start a deliberately separate experiment."
        )
        raise FileExistsError(msg)
    return path
