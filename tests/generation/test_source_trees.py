"""Protect source snapshots and frozen source trees: capture, restore, materialization, verification and pruning.

Responsibilities:
  - Check that a snapshot restores exact bytes, links and modes and that damaged or foreign evidence is refused
  - Check that a materialized tree is verified, read-only and byte-exact to its snapshot
  - Check that concurrent publication of one snapshot or tree accepts identical content
  - Check that a changed or extended tree is refused instead of repaired
  - Check the deletion rules of pruning with explicit clocks

Design principles:
  - Tiny controlled Git responses retain real filesystem, patch and hash checks
  - Pruning deletes only on positive scheduler evidence and never by sleeping

This module does NOT:
  - Run Slurm, initialize Git repositories or execute code from a materialized tree
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/source_fingerprint.py"
_NOW = 10_000_000.0
_DAY = 86400.0
_OLD_TREE = "a" * 12 + "-" + "1" * 12
_RECENT_TREE = "a" * 12 + "-" + "3" * 12


@pytest.fixture
def tree_fixture(tmp_path: Path) -> Iterator[tuple[dict[str, Any], Path, Path, Path]]:
    module = runpy.run_path(str(_SCRIPT), run_name="test_source_trees")
    repository = tmp_path / "original"
    repository.mkdir(mode=0o750)
    (repository / "code.py").write_text("value = 2\n")
    (repository / "code.py").chmod(0o640)
    (repository / "notes").mkdir(mode=0o2750)
    (repository / "notes/readme.txt").write_text("retained input\n")
    (repository / "notes/readme.txt").chmod(0o700)
    (repository / "notes/link").symlink_to("readme.txt")
    diff = b"diff --git a/code.py b/code.py\n--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"

    def git(_root: Path, *arguments: str, **kwargs: Any) -> SimpleNamespace:
        operation = arguments[0]
        if operation == "diff":
            return SimpleNamespace(stdout=diff)
        if operation == "rev-parse":
            return SimpleNamespace(stdout="a" * 40 + "\n")
        if operation == "ls-files":
            return SimpleNamespace(stdout=b"notes/link\0notes/readme.txt\0" if "--others" in arguments else b"code.py\0")
        if operation == "archive":
            with tarfile.open(fileobj=kwargs["stdout"], mode="w") as archive:
                member = tarfile.TarInfo("code.py")
                content = b"value = 1\n"
                member.size = len(content)
                member.mode = 0o644
                archive.addfile(member, io.BytesIO(content))
            return SimpleNamespace(stdout=b"")
        message = f"Unexpected read-only Git operation: {arguments}"
        raise AssertionError(message)

    module["source_fingerprint"].__globals__["_git"] = git
    trees = tmp_path / "runtime/sources"
    yield module, repository, tmp_path / "storage/source_snapshots", trees
    if trees.is_dir():  # frozen directories would otherwise resist temporary-directory cleanup
        module["_discard_tree"](trees)


def _directory_modes(tree: Path) -> list[int]:
    directories = [tree, *(path for path in tree.rglob("*") if path.is_dir() and not path.is_symlink())]
    return [stat.S_IMODE(path.stat().st_mode) for path in directories]


def _plain_tree(trees: Path, name: str, *, age: float) -> Path:
    """Create a minimal frozen directory whose mtime is ``age`` seconds old."""
    tree = trees / name
    (tree / "sub").mkdir(parents=True)
    (tree / "sub/file.txt").write_text("x")
    (tree / "sub").chmod(0o555)
    tree.chmod(0o555)
    os.utime(tree, (_NOW - age, _NOW - age))
    return tree


def test_snapshot_restores_bytes_modes_and_links_into_a_new_directory_only(tree_fixture: tuple, tmp_path: Path) -> None:
    """A restore for reading keeps the recorded modes, and fields that earlier snapshots carry beside the read ones do not matter."""
    module, repository, snapshots, _trees = tree_fixture
    receipt = module["capture_source_snapshot"](repository, snapshots)
    snapshot = Path(receipt["snapshot_path"])
    manifest = json.loads(snapshot.read_text())
    snapshot.write_text(json.dumps({**manifest, "full_modes_recoverable": True, "ignored_paths": ["cache/"]}))
    destination = tmp_path / "restored"
    restored = module["restore_source_snapshot"](repository, snapshot, destination)
    assert restored == {"destination": str(destination), "git_commit": "a" * 40, "source_fingerprint_sha256": receipt["fingerprint"]}
    assert (destination / "code.py").read_text() == "value = 2\n"
    assert stat.S_IMODE((destination / "code.py").stat().st_mode) == 0o640
    assert (destination / "notes").stat().st_mode == (repository / "notes").stat().st_mode
    assert (destination / "notes/link").readlink() == Path("readme.txt")
    with pytest.raises(FileExistsError):
        module["restore_source_snapshot"](repository, snapshot, destination)


def test_damaged_snapshot_restores_nothing(tree_fixture: tuple, tmp_path: Path) -> None:
    module, repository, snapshots, _trees = tree_fixture
    snapshot = Path(module["capture_source_snapshot"](repository, snapshots)["snapshot_path"])
    (snapshot.parent / "untracked/notes/readme.txt").write_text("corrupted\n")
    with pytest.raises(ValueError, match="inventory"):
        module["restore_source_snapshot"](repository, snapshot, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_a_link_out_of_the_source_is_not_captured(tree_fixture: tuple) -> None:
    """A tree with such a link would run code its snapshot does not hold."""
    module, repository, snapshots, _trees = tree_fixture
    (repository / "notes/link").unlink()
    (repository / "notes/link").symlink_to("../../outside.txt")
    with pytest.raises(ValueError, match="outside the source tree"):
        module["capture_source_snapshot"](repository, snapshots)
    assert not list(snapshots.iterdir())


def test_materialize_creates_a_verified_read_only_tree_once(tree_fixture: tuple) -> None:
    module, repository, snapshots, trees = tree_fixture
    receipt = module["materialize_source_tree"](repository, snapshots, trees)
    tree = Path(receipt["tree_path"])
    snapshot = Path(receipt["snapshot_path"])
    assert tree == trees / receipt["tree_id"]
    assert receipt["tree_id"] == snapshot.parent.name == "a" * 12 + "-" + receipt["source_fingerprint_sha256"][:12]
    assert receipt["git_commit"] == "a" * 40
    assert receipt["snapshot_sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert snapshot.is_relative_to(snapshots)
    assert (tree / "code.py").read_text() == "value = 2\n"
    assert stat.S_IMODE((tree / "code.py").stat().st_mode) == 0o640 & ~0o222  # recorded modes without any write bit
    assert stat.S_IMODE((tree / "notes/readme.txt").stat().st_mode) == 0o700 & ~0o222
    assert (tree / "notes/link").readlink() == Path("readme.txt")
    assert not (tree / ".git").exists()
    assert all(mode & 0o222 == 0 for mode in _directory_modes(tree))
    assert stat.S_IMODE((tree / "notes").stat().st_mode) == stat.S_IMODE((repository / "notes").stat().st_mode) & ~0o222

    # A second launch of the same state reuses the tree, which counts as recent use, so a prune keeps it.
    inode = tree.stat().st_ino
    os.utime(tree, (_NOW - 10 * _DAY, _NOW - 10 * _DAY))
    assert module["materialize_source_tree"](repository, snapshots, trees) == receipt
    assert tree.stat().st_ino == inode
    assert tree.stat().st_mtime > _NOW
    assert [path.name for path in trees.iterdir()] == [receipt["tree_id"]]


def test_tampered_or_extended_tree_is_refused_and_not_repaired(tree_fixture: tuple) -> None:
    module, repository, snapshots, trees = tree_fixture
    receipt = module["materialize_source_tree"](repository, snapshots, trees)
    tree = Path(receipt["tree_path"])
    tree.chmod(0o750)
    (tree / "extra.py").write_text("injected\n")
    with pytest.raises(ValueError, match="membership"):
        module["verify_source_tree"](tree, snapshots)
    (tree / "extra.py").unlink()
    with pytest.raises(PermissionError):  # tree files are frozen too
        (tree / "code.py").write_text("value = 3\n")
    (tree / "code.py").chmod(0o640)
    (tree / "code.py").write_text("value = 3\n")
    with pytest.raises(ValueError, match="inventory"):
        module["materialize_source_tree"](repository, snapshots, trees)
    assert (tree / "code.py").read_text() == "value = 3\n"
    assert [path.name for path in trees.iterdir()] == [receipt["tree_id"]]


@pytest.mark.parametrize("staged", [".source-snapshot-", ".staging-"])
def test_a_process_that_loses_the_publication_takes_the_winners_result(tree_fixture: tuple, monkeypatch: pytest.MonkeyPatch, staged: str) -> None:
    """Two launches freeze the same state at once: the one whose rename finds the name taken reuses that snapshot or tree."""
    module, repository, snapshots, trees = tree_fixture
    materialize = module["materialize_source_tree"]
    original_rename = Path.rename
    winner: list[dict[str, str]] = []

    def rename(self: Path, target: Path) -> Path:
        if self.name.startswith(staged) and not winner:
            winner.append({})
            winner[0] = materialize(repository, snapshots, trees)  # the other process publishes right before this rename
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    assert materialize(repository, snapshots, trees) == winner[0]
    assert [entry.name for entry in snapshots.iterdir()] == [entry.name for entry in trees.iterdir()] == [winner[0]["tree_id"]]


def test_snapshot_of_another_source_under_the_same_name_is_refused(tree_fixture: tuple) -> None:
    """A snapshot must be named after its own commit and fingerprint."""
    module, repository, snapshots, trees = tree_fixture
    snapshot = Path(module["capture_source_snapshot"](repository, snapshots)["snapshot_path"])
    foreign = snapshots / _OLD_TREE
    shutil.copytree(snapshot.parent, foreign, symlinks=True)
    with pytest.raises(ValueError, match="not named after its own commit and fingerprint"):
        module["materialize_snapshot_tree"](repository, foreign / "snapshot.json", trees)


def test_prune_deletes_only_old_trees_and_only_without_a_job(tree_fixture: tuple) -> None:
    module, _repository, _snapshots, trees = tree_fixture
    stale, fresh = ".staging-aaaaaaaa", ".staging-bbbbbbbb"
    for name, age in ((_OLD_TREE, 2 * _DAY), (_RECENT_TREE, 60), (stale, 2 * _DAY), (fresh, 60), ("unrelated", 2 * _DAY)):
        _plain_tree(trees, name, age=age)
    prune = module["prune_source_trees"]
    assert prune(trees, idle=False, now=_NOW) == {"removed": [], "kept": [stale, fresh, _OLD_TREE, _RECENT_TREE]}
    assert (trees / _OLD_TREE / "sub/file.txt").is_file()
    assert prune(trees, idle=True, now=_NOW) == {"removed": [stale, _OLD_TREE], "kept": [fresh, _RECENT_TREE]}
    assert sorted(entry.name for entry in trees.iterdir()) == [fresh, _RECENT_TREE, "unrelated"]


@pytest.mark.parametrize(
    ("answer", "empty"),
    [("", True), ("101 gpu train\n", False), (FileNotFoundError("squeue"), False), (subprocess.CalledProcessError(1, "squeue"), False)],
)
def test_only_an_answered_empty_queue_allows_pruning(
    tree_fixture: tuple, monkeypatch: pytest.MonkeyPatch, answer: str | Exception, empty: bool
) -> None:
    def run(command: list[str], **_kwargs: Any) -> SimpleNamespace:
        assert command[0] == "squeue"
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(stdout=answer)

    monkeypatch.setattr(subprocess, "run", run)
    assert tree_fixture[0]["_queue_is_empty"]() is empty
