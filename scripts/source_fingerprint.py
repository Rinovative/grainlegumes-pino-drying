"""Fingerprint, preserve and freeze a Git worktree for scheduler admission.

Responsibilities:
  - Hash tracked changes against HEAD and untracked source contents
  - Capture immutable source snapshots of clean or dirty trees and restore them for reproduction
  - Materialize and verify read-only source trees restored from snapshots
  - Prune old source trees while the user has no Slurm job
  - Expose fingerprint, restore, materialize, materialize-snapshot, verify-tree, and prune command-line operations

Design principles:
  - Preserve the established source fingerprint and bind snapshots to Git HEAD
  - One comparison with the recorded inventory (paths, bytes, links, permissions, membership) decides whether a restored or frozen source is right
  - Publish a snapshot or source tree by one atomic rename; identical content published first by a concurrent process is accepted
  - Fail closed on any other content under a published name; never repair or overwrite a snapshot or tree
  - Verify a tree against its snapshot without Git, so frozen trees stay checkable where only the tree exists
  - Delete trees only on positive scheduler evidence; an unanswered queue query keeps every tree

This module does NOT:
  - Establish scientific run identity or authorize scheduler work
  - Modify a source checkout, Git index, or Git history
  - Run scientific workflows during restoration
  - Submit jobs or decide which source tree a job executes from

Notes:
  Snapshot (<snapshot_root>/<commit12>-<fingerprint12>/):
    snapshot.json holds the commit, the fingerprint, the inventory of every
    source path and the untracked entries; tracked.diff is the change against
    the commit and untracked/ holds the untracked files. Restoring needs the
    base commit in the repository.
  Source tree store (trees_root, normally runtime/sources):
    <commit12>-<fingerprint12>/ is one read-only tree named like its snapshot;
    .staging-<suffix>/ is an unpublished restore or an unfinished removal.
    Files and directories lose all write bits, and verification compares their
    modes with write bits masked.

"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, NoReturn

_FINGERPRINT_ARGUMENT_COUNT = 2
_RESTORE_ARGUMENT_COUNT = 5
_MATERIALIZE_ARGUMENT_COUNT = 5
_VERIFY_TREE_ARGUMENT_COUNT = 4
_PRUNE_ARGUMENT_COUNT = 3
_CHUNK_SIZE = 1024 * 1024
_SCHEMA_KIND = "generation_source_snapshot"
_UNTRACKED_DIRECTORIES = {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
_SNAPSHOT_NAME_PART_LENGTH = 12
_TREE_ID_PATTERN = re.compile(r"[0-9a-f]{12}-[0-9a-f]{12}")
_STAGING_PREFIX = ".staging-"
_ALL_WRITE_BITS = 0o222
_PRUNE_MINIMUM_AGE_SECONDS = 86400.0
_SQUEUE_TIMEOUT_SECONDS = 60


def _invalid(message: str) -> NoReturn:
    raise ValueError(message)


def _git(root: Path, *arguments: str, **kwargs: Any) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *arguments], check=True, **kwargs)  # noqa: S603, S607 -- fixed executable and argument vector


def _tracked_diff(root: Path) -> bytes:
    return _git(root, "diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD", "--", stdout=subprocess.PIPE).stdout


def _listed(root: Path, *options: str) -> list[bytes]:
    """Return the raw paths ``git ls-files`` reports, sorted by their bytes."""
    output = _git(root, "ls-files", *options, "-z", stdout=subprocess.PIPE).stdout
    return sorted(part for part in output.split(b"\0") if part)


def source_fingerprint(root: Path) -> str:
    """Return the SHA256 of tracked changes and untracked source contents."""
    tracked = _tracked_diff(root)
    digest = hashlib.sha256()
    digest.update(b"tracked-diff\0")
    digest.update(len(tracked).to_bytes(8, "big"))
    digest.update(tracked)
    for raw in _listed(root, "--others", "--exclude-standard"):
        path = root / os.fsdecode(raw)
        digest.update(b"untracked\0")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
        if path.is_symlink():
            value = os.fsencode(path.readlink())
            digest.update(b"symlink\0")
            digest.update(len(value).to_bytes(8, "big"))
            digest.update(value)
        elif path.is_file():
            digest.update(b"file\0")
            digest.update((path.stat().st_mode & stat.S_IXUSR).to_bytes(1, "big"))
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
                    digest.update(chunk)
        else:
            _invalid(f"Cannot fingerprint source path: {path}")
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory(root: Path, names: list[str]) -> list[dict[str, Any]]:
    """Record root, every existing named file or link below it and their parent directories; a missing name is left out."""
    entries: dict[str, dict[str, Any]] = {}
    for name in names:
        path = root / name
        if path.is_symlink():
            if not path.resolve().is_relative_to(root.resolve()):
                _invalid(f"Symlink resolves outside the source tree: {path}")
            entries[name] = {"path": name, "kind": "symlink", "target": str(path.readlink())}
        elif path.is_file():
            entries[name] = {"path": name, "kind": "file", "mode": stat.S_IMODE(path.stat().st_mode), "sha256": _sha256_file(path)}
        else:
            continue
        for parent in Path(name).parents:
            entries.setdefault(str(parent), {"path": str(parent), "kind": "directory", "mode": stat.S_IMODE((root / parent).stat().st_mode)})
    return sorted(entries.values(), key=lambda item: item["path"])


def _members(root: Path) -> set[str]:
    """Return every file and link below root outside Git metadata and Python caches."""
    members: set[str] = set()
    for current, directories, files in os.walk(root):
        parent = Path(current)
        directories[:] = [name for name in directories if name not in _UNTRACKED_DIRECTORIES]
        links = [name for name in directories if (parent / name).is_symlink()]
        members.update((parent / name).relative_to(root).as_posix() for name in [*files, *links])
    return members


def _without_write_bits(inventory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the inventory with write bits cleared from file and directory modes."""
    return [{**item, "mode": item["mode"] & ~_ALL_WRITE_BITS} if "mode" in item else item for item in inventory]


def _require_inventory(root: Path, inventory: list[dict[str, Any]]) -> None:
    """Refuse a source whose bytes, links, permissions (write bits aside) or membership differ from a snapshot's inventory."""
    expected = {item["path"] for item in inventory if item["kind"] != "directory"}
    if _without_write_bits(_inventory(root, sorted(expected))) != _without_write_bits(inventory):
        _invalid(f"Source tree does not match the snapshot's inventory: {root}")
    unexpected = sorted(_members(root) - expected)
    if unexpected:
        _invalid(f"Source membership differs from snapshot; unexpected={unexpected}.")


def _snapshot_name(commit: str, fingerprint: str) -> str:
    return f"{commit[:_SNAPSHOT_NAME_PART_LENGTH]}-{fingerprint[:_SNAPSHOT_NAME_PART_LENGTH]}"


def _load_manifest(snapshot_path: Path) -> dict[str, Any]:
    """Read one snapshot manifest whose directory is named after its own commit and fingerprint."""
    manifest = json.loads(snapshot_path.read_bytes())
    if manifest.get("schema_kind") != _SCHEMA_KIND:
        _invalid(f"Unsupported source snapshot schema: {snapshot_path}")
    expected = _snapshot_name(manifest["git_commit"], manifest["source_fingerprint_sha256"])
    if snapshot_path.parent.name != expected:
        _invalid(f"Snapshot directory {snapshot_path.parent.name} is not named after its own commit and fingerprint ({expected}).")
    return manifest


def _head(root: Path) -> str:
    return _git(root, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()


def _publish_snapshot(root: Path, directory: Path, commit: str, fingerprint: str) -> None:
    """Write the snapshot of root next to its final directory and publish it by one rename, unless another process was first."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".source-snapshot-", dir=directory.parent))
    try:
        diff = _tracked_diff(root)
        (temporary / "tracked.diff").write_bytes(diff)
        untracked = {os.fsdecode(raw) for raw in _listed(root, "--others", "--exclude-standard")}
        for name in untracked:
            target = temporary / "untracked" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, target, follow_symlinks=False)
        inventory = _inventory(root, sorted({os.fsdecode(raw) for raw in _listed(root)} | untracked))
        if source_fingerprint(root) != fingerprint or _head(root) != commit:
            message = "Generation source changed while its dirty snapshot was captured."
            raise RuntimeError(message)
        manifest = {
            "schema_kind": _SCHEMA_KIND,
            "git_commit": commit,
            "source_fingerprint_sha256": fingerprint,
            "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
            "untracked": [item for item in inventory if item["path"] in untracked],
            "inventory": inventory,
        }
        (temporary / "snapshot.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            temporary.rename(directory)
        except OSError:
            if not directory.exists():
                raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def capture_source_snapshot(root: Path, destination_root: Path) -> dict[str, str]:
    """
    Persist the exact source, clean or with uncommitted changes, admitted for one run.

    The snapshot is named after its commit and fingerprint and published by one
    atomic rename. An existing snapshot of that name, including one a concurrent
    process published first, is reused when it records the same full commit and
    fingerprint; any other content under the name fails closed.
    """
    root = root.resolve()
    commit, fingerprint = _head(root), source_fingerprint(root)
    snapshot = destination_root / _snapshot_name(commit, fingerprint) / "snapshot.json"
    if not snapshot.parent.exists():
        _publish_snapshot(root, snapshot.parent, commit, fingerprint)
    manifest = _load_manifest(snapshot)
    if (manifest["git_commit"], manifest["source_fingerprint_sha256"]) != (commit, fingerprint):
        message = f"Existing source snapshot conflicts with the current source: {snapshot}"
        raise FileExistsError(message)
    return {"fingerprint": fingerprint, "snapshot_path": str(snapshot), "snapshot_sha256": _sha256_file(snapshot)}


def _discard_tree(path: Path) -> None:
    """Delete a directory this process owns, including one frozen read-only."""
    for directory, _directories, _files in os.walk(path):
        Path(directory).chmod(stat.S_IRWXU)
    shutil.rmtree(path)


def restore_source_snapshot(repository: Path, snapshot_path: Path, destination: Path, *, frozen: bool = False) -> dict[str, str]:
    """
    Restore a snapshot into a new directory and check it against the recorded inventory.

    Parameters
    ----------
    repository : Path
        Git checkout that still contains the snapshot's base commit.
    snapshot_path : Path
        ``snapshot.json`` of the snapshot.
    destination : Path
        Directory to create; it must not exist and is removed again when the restore fails.
    frozen : bool, optional
        Strip every write bit from the restored files and directories.

    Returns
    -------
    dict[str, str]
        ``destination``, ``git_commit`` and ``source_fingerprint_sha256``.

    Raises
    ------
    FileExistsError
        If the destination exists.
    ValueError
        If the restored source differs from the snapshot's inventory.

    """
    manifest = _load_manifest(snapshot_path)
    destination = destination.absolute()
    destination.mkdir(parents=True)
    try:
        with tempfile.TemporaryFile() as stream:
            _git(repository, "archive", "--format=tar", manifest["git_commit"], stdout=stream)
            stream.seek(0)
            with tarfile.open(fileobj=stream) as archive:
                archive.extractall(destination, filter="fully_trusted")  # noqa: S202 -- git archive of the project's own commit
        diff = (snapshot_path.parent / "tracked.diff").read_bytes()
        if diff:
            # Below another checkout git apply would skip every path without an error.
            environment = {**os.environ, "GIT_CEILING_DIRECTORIES": str(destination.parent)}
            subprocess.run(["git", "apply", "--binary"], input=diff, cwd=destination, env=environment, check=True)  # noqa: S607 -- fixed executable and argument vector
        untracked = snapshot_path.parent / "untracked"
        if untracked.is_dir():
            shutil.copytree(untracked, destination, symlinks=True, dirs_exist_ok=True)
        for item in _without_write_bits(manifest["inventory"]) if frozen else manifest["inventory"]:
            if "mode" in item:
                (destination / item["path"]).chmod(item["mode"])
        _require_inventory(destination, manifest["inventory"])
    except BaseException:
        _discard_tree(destination)
        raise
    return {
        "destination": str(destination),
        "git_commit": manifest["git_commit"],
        "source_fingerprint_sha256": manifest["source_fingerprint_sha256"],
    }


def verify_source_tree(tree: Path, snapshot_root: Path) -> dict[str, str]:
    """
    Verify a source tree against the snapshot named like it, without Git.

    Parameters
    ----------
    tree : Path
        Source tree directory named ``<commit12>-<fingerprint12>``.
    snapshot_root : Path
        Root of the durable snapshots; ``<tree name>/snapshot.json`` is the evidence.

    Returns
    -------
    dict[str, str]
        ``tree_id``, ``git_commit`` and ``source_fingerprint_sha256``.

    Raises
    ------
    ValueError
        If the snapshot is not named after its own content, or the tree's bytes,
        links, permissions or membership differ from it.
    FileNotFoundError
        If the matching snapshot manifest is absent.

    """
    manifest = _load_manifest(snapshot_root / tree.name / "snapshot.json")
    _require_inventory(tree, manifest["inventory"])
    return {"tree_id": tree.name, "git_commit": manifest["git_commit"], "source_fingerprint_sha256": manifest["source_fingerprint_sha256"]}


def materialize_source_tree(repository: Path, snapshot_root: Path, trees_root: Path) -> dict[str, str]:
    """
    Return the verified read-only source tree of the repository's current code state.

    The state is captured as a snapshot (clean or dirty) and restored once into
    ``trees_root/<commit12>-<fingerprint12>``. An existing tree is verified and
    reused, never repaired or overwritten.

    Parameters
    ----------
    repository : Path
        Git checkout whose current state is frozen.
    snapshot_root : Path
        Durable root receiving the snapshot.
    trees_root : Path
        Root receiving the tree; it must lie outside the repository.

    Returns
    -------
    dict[str, str]
        ``tree_id``, ``tree_path``, ``snapshot_path``, ``snapshot_sha256``,
        ``git_commit`` and ``source_fingerprint_sha256``.

    Raises
    ------
    ValueError
        If an existing tree differs from its snapshot.
    FileExistsError
        If an existing snapshot of the same name records another source.
    RuntimeError
        If the source changes while it is captured.

    """
    receipt = capture_source_snapshot(repository, snapshot_root)
    return materialize_snapshot_tree(repository, Path(receipt["snapshot_path"]), trees_root)


def materialize_snapshot_tree(repository: Path, snapshot_path: Path, trees_root: Path) -> dict[str, str]:
    """
    Return the verified read-only source tree of an existing snapshot.

    Unlike :func:`materialize_source_tree` this never captures the repository's
    current state: it restores the recorded snapshot, for example to continue a
    unit bound to an older code state whose tree was pruned. The repository only
    supplies the snapshot's base commit.

    Parameters
    ----------
    repository : Path
        Git checkout that still contains the snapshot's base commit.
    snapshot_path : Path
        ``snapshot.json`` of the durable snapshot ``<snapshot_root>/<tree_id>/``.
    trees_root : Path
        Root receiving the tree; it must lie outside the repository.

    Returns
    -------
    dict[str, str]
        The same receipt as :func:`materialize_source_tree`.

    Raises
    ------
    ValueError
        If the snapshot is not named after its own content, or an existing tree differs from it.
    FileNotFoundError
        If the snapshot is absent.

    """
    snapshot_root = snapshot_path.parent.parent
    tree = trees_root / snapshot_path.parent.name
    if tree.exists():
        os.utime(tree)  # a reused tree counts as recent, so a prune keeps it until its job is queued
        verified = verify_source_tree(tree, snapshot_root)
    else:
        staging = trees_root / f"{_STAGING_PREFIX}{secrets.token_hex(8)}"
        verified = restore_source_snapshot(repository, snapshot_path, staging, frozen=True)
        try:
            staging.rename(tree)
        except OSError:
            _discard_tree(staging)
            if not tree.exists():
                raise
            verified = verify_source_tree(tree, snapshot_root)  # another process published the same tree first
    return {
        "tree_id": tree.name,
        "tree_path": str(tree),
        "snapshot_path": str(snapshot_path),
        "snapshot_sha256": _sha256_file(snapshot_path),
        "git_commit": verified["git_commit"],
        "source_fingerprint_sha256": verified["source_fingerprint_sha256"],
    }


def prune_source_trees(trees_root: Path, *, idle: bool, now: float) -> dict[str, list[str]]:
    """
    Delete source trees nobody used for a day, only while the user has no Slurm job.

    Parameters
    ----------
    trees_root : Path
        Root of the source trees.
    idle : bool
        Whether the scheduler certainly holds no queued or running job of the user; otherwise nothing is deleted.
    now : float
        Current time in seconds since the epoch.

    Returns
    -------
    dict[str, list[str]]
        Names of the ``removed`` and ``kept`` trees and staging directories.

    """
    removed: list[str] = []
    kept: list[str] = []
    for entry in sorted(trees_root.iterdir()) if trees_root.is_dir() else []:
        if not entry.name.startswith(_STAGING_PREFIX) and _TREE_ID_PATTERN.fullmatch(entry.name) is None:
            continue
        try:
            if not idle or entry.stat().st_mtime > now - _PRUNE_MINIMUM_AGE_SECONDS:
                kept.append(entry.name)
                continue
            # Off its name first: an interrupted removal must not leave a partial tree a launcher would find.
            os.utime(entry)
            staging = entry.rename(trees_root / f"{_STAGING_PREFIX}{secrets.token_hex(8)}")
        except FileNotFoundError:
            continue  # the prune of a parallel launch took it
        _discard_tree(staging)
        removed.append(entry.name)
    return {"removed": removed, "kept": kept}


def _queue_is_empty() -> bool:
    """Return whether Slurm reports no queued or running job of this user; an unanswered query is not empty."""
    try:
        result = subprocess.run(
            ["squeue", "--noheader", "--all", "--me"],  # noqa: S607 -- fixed scheduler client resolved from PATH
            check=True,
            capture_output=True,
            text=True,
            timeout=_SQUEUE_TIMEOUT_SECONDS,
            env={name: value for name, value in os.environ.items() if not name.startswith("SQUEUE_")},  # no inherited filter may hide a job
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return not result.stdout.strip()


if __name__ == "__main__":
    if len(sys.argv) == _FINGERPRINT_ARGUMENT_COUNT:
        print(source_fingerprint(Path(sys.argv[1])))
    elif len(sys.argv) == _RESTORE_ARGUMENT_COUNT and sys.argv[2] == "--restore":
        print(json.dumps(restore_source_snapshot(Path(sys.argv[1]), Path(sys.argv[3]), Path(sys.argv[4])), sort_keys=True))
    elif len(sys.argv) == _MATERIALIZE_ARGUMENT_COUNT and sys.argv[2] == "--materialize":
        print(json.dumps(materialize_source_tree(Path(sys.argv[1]), Path(sys.argv[3]), Path(sys.argv[4])), sort_keys=True))
    elif len(sys.argv) == _MATERIALIZE_ARGUMENT_COUNT and sys.argv[2] == "--materialize-snapshot":
        print(json.dumps(materialize_snapshot_tree(Path(sys.argv[1]), Path(sys.argv[3]), Path(sys.argv[4])), sort_keys=True))
    elif len(sys.argv) == _VERIFY_TREE_ARGUMENT_COUNT and sys.argv[1] == "--verify-tree":
        print(json.dumps(verify_source_tree(Path(sys.argv[2]), Path(sys.argv[3])), sort_keys=True))
    elif len(sys.argv) == _PRUNE_ARGUMENT_COUNT and sys.argv[1] == "--prune":
        print(json.dumps(prune_source_trees(Path(sys.argv[2]), idle=_queue_is_empty(), now=time.time()), sort_keys=True))
    else:
        usage = (
            f"Usage: {sys.argv[0]} REPOSITORY [--restore SNAPSHOT_JSON DESTINATION"
            " | --materialize SNAPSHOT_ROOT TREES_ROOT | --materialize-snapshot SNAPSHOT_JSON TREES_ROOT]\n"
            f"       {sys.argv[0]} --verify-tree TREE SNAPSHOT_ROOT | --prune TREES_ROOT"
        )
        raise SystemExit(usage)
