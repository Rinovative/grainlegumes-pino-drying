"""Protect the root-relative naming of run and artifact locks.

Responsibilities:
  - Check that one target below two different storage roots maps to the same lock name, keyed by
    ``storage/<relative path>``, each below its own lock root
  - Check that two targets below one storage root map to two lock names
  - Check that a symlinked alias of the storage root names the same lock as the real root
  - Check that one target below two different runtime roots maps to the same lock name, keyed by
    ``runtime/<relative path>``
  - Check that a target that a symbolic link leads from the storage root into the runtime root names the lock of its
    direct runtime spelling
  - Check that a target outside both roots (a native output root) keeps the digest of its resolved absolute path

Design principles:
  - Temporary directory trees stand in for the container mounts ``/workspace/storage`` and ``/workspace/runtime`` and
    for the native roots
  - The storage root is passed explicitly; the runtime root comes from ``RUNTIME_ROOT``, set with ``monkeypatch.setenv``
    outside source-tree mode, as the container launcher sets it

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
    from collections.abc import Callable
    from pathlib import Path

_RESOLVERS = {
    "run": (common.paths.resolve_run_lock_path, "run-"),
    "artifact": (common.paths.resolve_artifact_lock_path, "artifact-"),
}
_TARGET = "03_experiments/a0/analysis/id/dt-0p25h"
_OTHER_TARGET = "03_experiments/a0/analysis/id/dt-1h"
# Where _TARGET lands below the runtime root when 03_experiments links to ../runtime/experiments.
_RUNTIME_TARGET = "experiments/a0/analysis/id/dt-0p25h"


@pytest.fixture(autouse=True)
def runtime_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Pin the runtime root to a test-owned directory, so no target falls below the real one by accident."""
    monkeypatch.delenv("SOURCE_TREE_ID", raising=False)
    root = tmp_path / "runtime"
    monkeypatch.setenv("RUNTIME_ROOT", str(root))
    return root


def _resolver(kind: str) -> Callable[..., Path]:
    return _RESOLVERS[kind][0]


def _lock_name(prefix: str, key: str) -> str:
    return f"{prefix}{hashlib.sha256(os.fsencode(key)).hexdigest()}.lock"


@pytest.mark.parametrize("kind", ["run", "artifact"])
def test_same_relative_target_below_two_storage_roots_shares_one_lock_name(tmp_path: Path, kind: str) -> None:
    container_root = tmp_path / "container" / "storage"
    native_root = tmp_path / "native" / "storage"
    resolve, prefix = _RESOLVERS[kind]

    container_lock = resolve(container_root / _TARGET, storage_root=container_root)
    native_lock = resolve(native_root / _TARGET, storage_root=native_root)

    assert container_lock.name == native_lock.name == _lock_name(prefix, f"storage/{_TARGET}")
    assert container_lock.parent == common.paths.get_run_locks_root(storage_root=container_root)
    assert native_lock.parent == common.paths.get_run_locks_root(storage_root=native_root)


@pytest.mark.parametrize("kind", ["run", "artifact"])
def test_two_targets_below_one_storage_root_get_two_lock_names(tmp_path: Path, kind: str) -> None:
    storage_root = tmp_path / "storage"
    resolve = _resolver(kind)

    first = resolve(storage_root / _TARGET, storage_root=storage_root)
    second = resolve(storage_root / _OTHER_TARGET, storage_root=storage_root)

    assert first.name != second.name


@pytest.mark.parametrize("kind", ["run", "artifact"])
def test_symlinked_storage_root_alias_names_the_same_lock(tmp_path: Path, kind: str) -> None:
    real_root = tmp_path / "storage"
    real_root.mkdir()
    alias_root = tmp_path / "alias"
    alias_root.symlink_to(real_root, target_is_directory=True)
    resolve = _resolver(kind)

    via_real = resolve(real_root / _TARGET, storage_root=real_root)
    via_alias = resolve(alias_root / _TARGET, storage_root=alias_root)

    assert via_real.name == via_alias.name


@pytest.mark.parametrize("kind", ["run", "artifact"])
def test_same_relative_target_below_two_runtime_roots_shares_one_lock_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    resolve, prefix = _RESOLVERS[kind]
    names: set[str] = set()

    for view in ("container", "native"):
        monkeypatch.setenv("RUNTIME_ROOT", str(tmp_path / view / "runtime"))
        names.add(resolve(tmp_path / view / "runtime" / _RUNTIME_TARGET, storage_root=tmp_path / view / "storage").name)

    assert names == {_lock_name(prefix, f"runtime/{_RUNTIME_TARGET}")}


@pytest.mark.parametrize("kind", ["run", "artifact"])
def test_target_linked_from_storage_into_runtime_names_the_runtime_lock(tmp_path: Path, runtime_root: Path, kind: str) -> None:
    # A relative link resolves into the runtime root in both views (the container binds it at /workspace/runtime), while
    # the absolute paths it resolves to differ between them.
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    (runtime_root / "experiments").mkdir(parents=True)
    (storage_root / "03_experiments").symlink_to("../runtime/experiments", target_is_directory=True)
    resolve, prefix = _RESOLVERS[kind]

    via_link = resolve(storage_root / _TARGET, storage_root=storage_root)
    direct = resolve(runtime_root / _RUNTIME_TARGET, storage_root=storage_root)

    assert via_link.name == direct.name == _lock_name(prefix, f"runtime/{_RUNTIME_TARGET}")


@pytest.mark.parametrize("kind", ["run", "artifact"])
def test_target_outside_both_roots_keeps_the_digest_of_its_resolved_absolute_path(tmp_path: Path, kind: str) -> None:
    storage_root = tmp_path / "storage"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(elsewhere, target_is_directory=True)
    resolve, prefix = _RESOLVERS[kind]

    lock = resolve(alias / _TARGET, storage_root=storage_root)

    expected = _lock_name(prefix, str((elsewhere / _TARGET).resolve()))
    assert lock == common.paths.get_run_locks_root(storage_root=storage_root) / expected
