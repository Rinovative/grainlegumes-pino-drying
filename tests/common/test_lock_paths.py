"""Protect the root-relative naming of run and artifact locks.

Responsibilities:
  - Check that a target names one lock per relative path below the storage or runtime root, in the container and the native
    view, through a root alias and through a link from storage into runtime
  - Check that a target outside both roots keeps the digest of its resolved absolute path
  - Check that run and artifact locks differ in their prefix and lie below the storage root's lock directory

Design principles:
  - Temporary directory trees stand in for the container mounts ``/workspace/storage`` and ``/workspace/runtime`` and
    for the native roots
  - The runtime root comes from ``RUNTIME_ROOT``, as the container launcher sets it outside source-tree mode

This module does NOT:
  - Hold or contend for the locks; locking behaviour belongs to the file-locking tests
"""

from __future__ import annotations

import hashlib
import os
from typing import TYPE_CHECKING

import pytest

from src import common

if TYPE_CHECKING:
    from pathlib import Path

_TARGET = "03_experiments/run/analysis/id/dt-0p25h"
# Where _TARGET lands below the runtime root when 03_experiments links to ../runtime/experiments.
_RUNTIME_TARGET = "experiments/run/analysis/id/dt-0p25h"


def _digest(key: str) -> str:
    return hashlib.sha256(os.fsencode(key)).hexdigest()


@pytest.mark.parametrize(
    ("target", "key"),
    [
        (f"storage/{_TARGET}", f"storage/{_TARGET}"),
        (f"alias/{_TARGET}", f"storage/{_TARGET}"),
        (f"runtime/{_RUNTIME_TARGET}", f"runtime/{_RUNTIME_TARGET}"),
        (f"storage/linked/{_RUNTIME_TARGET}", f"runtime/{_RUNTIME_TARGET}"),
        (f"elsewhere/{_TARGET}", None),
    ],
    ids=["storage", "storage-alias", "runtime", "storage-link-into-runtime", "outside"],
)
def test_a_target_names_its_root_relative_lock_in_every_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, key: str | None) -> None:
    """Both views of one target name the same lock; only a target outside both roots is keyed by its absolute path."""
    monkeypatch.delenv("SOURCE_TREE_ID", raising=False)
    for view in ("container", "native"):
        root = tmp_path / view
        storage = root / "storage"
        storage.mkdir(parents=True)
        (root / "alias").symlink_to(storage, target_is_directory=True)
        (storage / "linked").symlink_to("../runtime", target_is_directory=True)
        monkeypatch.setenv("RUNTIME_ROOT", str(root / "runtime"))
        digest = _digest(str((root / target).resolve()) if key is None else key)

        lock = common.paths.resolve_run_lock_path(root / target, storage_root=storage)

        assert lock == common.paths.get_run_locks_root(storage_root=storage) / f"run-{digest}.lock"
        assert common.paths.resolve_artifact_lock_path(root / target, storage_root=storage) == lock.with_name(f"artifact-{digest}.lock")
