"""Build exact run identity evidence apart from human labels.

Responsibilities:
  - Digest complete resolved run configurations and authored config sources
  - Record exact Dataset IDs, layout, seed, and repository provenance
  - Read a frozen job's commit and dirty state from its source snapshot instead of Git
  - Name the frozen source tree the executing process runs in, inside a Slurm ML container or in tree mode

Design principles:
  - Human labels locate records but never substitute for exact identity evidence
  - A Slurm ML job runs from a Git-free source tree, so its evidence comes from the submitted provenance and the retained snapshot

This module does NOT:
  - Allocate run directories, execute training, or admit checkpoints
  - Infer scientific compatibility from human labels

Notes:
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

SLURM_PROVENANCE_VARIABLE: Final = "ML_SLURM_PROVENANCE"
_SNAPSHOT_MANIFEST_FILENAME: Final = "snapshot.json"
_EMPTY_DIFF_SHA256: Final = hashlib.sha256(b"").hexdigest()
_TREE_NAME_PART_LENGTH: Final = 12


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
        "run_name": run["name"],
        "resolved_config_sha256": resolved_config_digest(config),
        "authored_config": authored_config_evidence(config_path),
        "dataset_identity": dataset_identity_evidence(config),
        "seed": run["seed"],
        "layout": copy.deepcopy(run["layout"]),
        "source_repository": source_repository_evidence(),
    }
