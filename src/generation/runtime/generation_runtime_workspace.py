"""Validate persistent roots and own the disposable directories of one generation case.

Responsibilities:
  - Resolve user-owned persistent storage and the scratch root of a case
  - Create the one scratch directory of a case and its publication staging directory
  - Remove exactly these directories again

Design principles:
  - Scratch never lies in the repository, in HOME itself, or in storage
  - A deletion takes only a directory that this module named, directly below its own root

This module does NOT:
  - Generate scientific inputs, run COMSOL, submit Slurm jobs, or publish cases
  - Sweep the scratch that a killed job left; the node launcher does
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Final

from src import common
from src.generation.contracts import generation_contracts_paths as path_contract

if TYPE_CHECKING:
    from src.generation.cases.generation_cases_config import GenerationConfig

_CASE_PREFIX: Final = "vp2-case-"
_STAGING_PREFIX: Final = "publication."

resolve_storage_root = path_contract.resolve_storage_root


def _resolve_work_root(*, storage_root: Path, work_root: Path | str | None) -> Path:
    """Resolve and create the scratch root of a case; without one only TMPDIR inside a Slurm allocation applies."""
    if work_root is None:
        if not os.environ.get("SLURM_JOB_ID"):
            message = "Implicit TMPDIR scratch is permitted only inside an active Slurm allocation."
            raise ValueError(message)
        work_root = os.environ.get("TMPDIR", tempfile.gettempdir())
    resolved = path_contract.absolute_path(work_root, label="work_root")
    repository = common.paths.get_project_root().resolve()
    if (
        resolved in {Path("/"), Path.home().resolve()}
        or path_contract.is_relative_to(resolved, repository)
        or path_contract.is_relative_to(resolved, storage_root)
    ):
        message = f"work_root targets a forbidden repository or persistent boundary: {resolved}"
        raise ValueError(message)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def workspace_run_id(config: GenerationConfig) -> str:
    """Return the campaign or local batch identity for work."""
    run_id = os.environ.get("GENERATION_CAMPAIGN_RUN_ID", config.batch_id)
    return common.paths.validate_logical_name(run_id, label="workspace run_id")


def create_case_workspace(*, storage_root: Path, work_root: Path | str | None) -> tuple[Path, Path]:
    """Create the scratch directory of one case and return it with its scratch root."""
    root = _resolve_work_root(storage_root=storage_root, work_root=work_root)
    return Path(tempfile.mkdtemp(prefix=_CASE_PREFIX, dir=root)), root


def _remove_owned_directory(directory: Path, *, root: Path, prefix: str) -> None:
    """Remove one directory that this module created directly below ``root``; refuse every other path."""
    if directory.parent != root or not directory.name.startswith(prefix) or directory.is_symlink():
        message = f"Refusing to remove a directory that is no {prefix}* directory of {root}: {directory}"
        raise ValueError(message)
    shutil.rmtree(directory)


def cleanup_case_workspace(directory: Path, *, work_root: Path) -> None:
    """Remove the scratch directory of one case."""
    _remove_owned_directory(directory, root=work_root, prefix=_CASE_PREFIX)


def create_publication_staging(publication_root: Path) -> Path:
    """Create one collision-safe staging directory beside the published cases."""
    publication_root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=publication_root))


def cleanup_publication_staging(directory: Path, *, publication_root: Path) -> None:
    """Remove one publication staging directory with whatever was not published from it."""
    _remove_owned_directory(directory, root=publication_root, prefix=_STAGING_PREFIX)
