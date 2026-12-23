"""Protect recoverable source bytes and immutable Dataset publication.

Responsibilities:
  - Exercise source capture and isolated restoration without changing real Git state
  - Check that a live capture holds its snapshot's prune lock from the capture through the builder's publication, frees it
    after its scope on success, reuse or error, and fails closed on a changed source
  - Check package identity boundaries, producer evidence and atomic single-folder publication
  - Check that a Dataset's fixed physical values are the one complete mapping of every batch of the Source plans its manifest bound,
    admitted only where every batch records the evaporation law of the drying equations

Design principles:
  - Tiny controlled Git responses retain real filesystem, patch and hash checks
  - Corrupt recovery evidence and changed selected source bytes fail closed
  - Lock contention is probed from a child process: under NFS a probe from the holding process proves nothing

This module does NOT:
  - Run scientific generation, consume production data or initialize Git repositories
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from support.synthetic_task import build_synthetic_selection_provenance

from src import common
from src.datasets import dataset_packages as facade
from src.datasets import packages as package_facade
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_partition as partition
from src.datasets.packages import dataset_packages_builder as builder
from src.datasets.packages import dataset_packages_manifest as manifests
from src.datasets.packages import dataset_packages_planning as planning
from src.datasets.packages import dataset_packages_reproduction as reproduction
from src.datasets.packages import dataset_packages_selection as selection
from src.domain.physics import domain_physics_transient_drying as drying

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def snapshot_fixture(tmp_path: Path) -> tuple[dict[str, Any], Path, Path, dict[str, str]]:
    script = Path(__file__).resolve().parents[2] / "scripts/source_fingerprint.py"
    module = runpy.run_path(str(script), run_name="test_source_reconstruction")
    repository = tmp_path / "original"
    repository.mkdir(mode=0o750)
    (repository / "code.py").write_text("value = 2\n")
    (repository / "code.py").chmod(0o640)
    (repository / "notes").mkdir(mode=0o2750)
    (repository / "notes/readme.txt").write_text("retained input\n")
    (repository / "notes/readme.txt").chmod(0o700)
    (repository / "notes/link").symlink_to("readme.txt")
    head = {"value": "a" * 40}
    diff = b"diff --git a/code.py b/code.py\n--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"

    def git(_root: Path, *arguments: str, **kwargs: Any) -> SimpleNamespace:
        operation = arguments[0]
        if operation == "diff":
            return SimpleNamespace(stdout=diff)
        if operation == "rev-parse":
            return SimpleNamespace(stdout=head["value"] + "\n")
        if operation == "ls-files":
            if "--ignored" in arguments:
                return SimpleNamespace(stdout=b"")
            value = b"notes/link\0notes/readme.txt\0" if "--others" in arguments else b"code.py\0"
            return SimpleNamespace(stdout=value)
        if operation == "ls-tree":
            return SimpleNamespace(stdout=b"code.py\0")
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
    snapshots = tmp_path / "snapshots"
    return module, repository, snapshots, head


def test_dirty_snapshot_restores_bytes_full_modes_and_links(snapshot_fixture: tuple, tmp_path: Path) -> None:
    module, repository, snapshots, _head = snapshot_fixture
    receipt = module["capture_source_snapshot"](repository, snapshots)
    destination = tmp_path / "restored"
    verified = module["restore_source_snapshot"](repository, Path(receipt["snapshot_path"]), destination)
    assert verified["full_modes_recoverable"] is True
    assert (destination / "code.py").read_text() == "value = 2\n"
    assert (destination / "code.py").stat().st_mode & 0o7777 == 0o640
    assert (destination / "notes").stat().st_mode & 0o7777 == (repository / "notes").stat().st_mode & 0o7777
    assert (destination / "notes/link").readlink() == Path("readme.txt")
    assert not (destination / ".git").exists()
    (destination / "code.py").write_text("changed\n")
    with pytest.raises(ValueError, match=r"inventory|content"):
        module["verify_source_snapshot"](Path(receipt["snapshot_path"]), destination)


def test_snapshot_commit_identity_and_corruption_fail_closed(snapshot_fixture: tuple) -> None:
    module, repository, snapshots, head = snapshot_fixture
    first = module["capture_source_snapshot"](repository, snapshots)
    head["value"] = "b" * 40
    second = module["capture_source_snapshot"](repository, snapshots)
    assert first["fingerprint"] == second["fingerprint"]
    assert first["snapshot_path"] != second["snapshot_path"]
    saved = Path(second["snapshot_path"]).parent / "untracked/notes/readme.txt"
    saved.write_text("corrupted\n")
    with pytest.raises(ValueError, match=r"verification|fingerprint"):
        module["capture_source_snapshot"](repository, snapshots)


_EXCLUSIVE_PROBE = """
import runpy, sys
from pathlib import Path

script = runpy.run_path(sys.argv[1])
try:
    with script["_tree_lock"](Path(sys.argv[2]), sys.argv[3], exclusive=True, blocking=False):
        pass
except script["_LockHeldError"]:
    sys.exit(3)
"""


@pytest.fixture
def live_capture(snapshot_fixture: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Capture the producing source live, outside a tree, reusing an existing snapshot as a prune could find it."""
    module, repository, _snapshots, _head = snapshot_fixture
    storage, trees = tmp_path / "storage", tmp_path / "runtime/sources"
    monkeypatch.delenv("SOURCE_TREE_ID", raising=False)
    monkeypatch.setenv("PROJECT_ROOT", str(repository))
    monkeypatch.setenv("RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setattr(reproduction, "_source_script", lambda: SimpleNamespace(held_source_snapshot=module["held_source_snapshot"]))
    name = Path(module["capture_source_snapshot"](repository, storage / "source_snapshots")["snapshot_path"]).parent.name

    def assert_lock(*, held: bool) -> None:
        """Try the snapshot prune's exclusive lock from a child process; under NFS a probe from the holder proves nothing."""
        probe = subprocess.run([sys.executable, "-c", _EXCLUSIVE_PROBE, module["__file__"], str(trees), name], check=False)  # noqa: S603 -- test-owned argument vector
        assert probe.returncode == (3 if held else 0)

    return SimpleNamespace(module=module, storage=storage, name=name, assert_lock=assert_lock)


def test_a_live_capture_holds_its_snapshot_lock_from_the_capture_until_its_scope_ends(
    live_capture: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prune lock is held from the start of the capture through the scope and free after it, also after an error."""
    capture = live_capture.module["capture_source_snapshot"]
    live = capture.__globals__  # the script's live globals, not the runpy copy

    def capture_under_the_lock(root: Path, destination: Path) -> dict[str, str]:
        live_capture.assert_lock(held=True)  # before the capture inspects or reuses the snapshot
        return capture(root, destination)

    def failed_publication() -> None:
        with reproduction.held_producer_evidence(storage_root=live_capture.storage):
            message = "publication failed"
            raise RuntimeError(message)

    monkeypatch.setitem(live, "capture_source_snapshot", capture_under_the_lock)
    with reproduction.held_producer_evidence(storage_root=live_capture.storage) as evidence:
        assert Path(evidence["source_snapshot"]["relative_path"]).parent.name == live_capture.name
        live_capture.assert_lock(held=True)
    live_capture.assert_lock(held=False)
    with pytest.raises(RuntimeError, match="publication failed"):
        failed_publication()
    live_capture.assert_lock(held=False)


def test_the_builder_holds_a_live_capture_through_publication_and_frees_it_on_reuse_or_failure(
    live_capture: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No prune can delete the producing snapshot before the manifest naming it exists; reuse or a failed build frees it."""
    provenance = _provenance()
    prepared = planning.PreparedPackage(
        request={key: provenance[key] for key in ("source_task", "dataset_name", "dataset_view", "selection")},
        cases=(),
        source_case_identities=tuple(provenance["source_case_identities"]),
        grid=provenance["grid"],
        source_outcomes=tuple(provenance["source_outcomes"]),
    )
    failures = iter([None, RuntimeError("publication failed")])

    def publish(**arguments: Any) -> tuple[Path, Path, bool, dict[str, Any]]:
        live_capture.assert_lock(held=True)
        failure = next(failures)
        if failure is not None:
            raise failure
        return Path("dataset.pt"), Path("dataset_manifest.json"), True, {**arguments["prefix"], "sample_count": 1, "transition_count": 0}

    monkeypatch.setattr(planning, "prepare_dataset_selection", lambda *_args, **_kwargs: prepared)
    monkeypatch.setattr(builder, "_publish", publish)
    assert builder.build_dataset_selection(prepared.request, storage_root=live_capture.storage)["status"] == "reused"
    live_capture.assert_lock(held=False)
    with pytest.raises(RuntimeError, match="publication failed"):
        builder.build_dataset_selection(prepared.request, storage_root=live_capture.storage)
    live_capture.assert_lock(held=False)


def test_a_source_change_between_locking_and_capturing_fails_closed(snapshot_fixture: tuple, tmp_path: Path) -> None:
    module, repository, snapshots, head = snapshot_fixture
    capture = module["capture_source_snapshot"]

    def capture_after_a_commit(root: Path, destination: Path) -> dict[str, str]:
        head["value"] = "b" * 40
        return capture(root, destination)

    capture.__globals__["capture_source_snapshot"] = capture_after_a_commit  # the script's live globals, not the runpy copy
    with pytest.raises(RuntimeError, match="changed while"), module["held_source_snapshot"](repository, snapshots, tmp_path / "trees"):
        pass


def test_restore_rejects_escaping_links_and_occupied_destination(snapshot_fixture: tuple, tmp_path: Path) -> None:
    module, repository, snapshots, _head = snapshot_fixture
    receipt = module["capture_source_snapshot"](repository, snapshots)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    with pytest.raises(FileExistsError):
        module["restore_source_snapshot"](repository, Path(receipt["snapshot_path"]), occupied)
    with pytest.raises(ValueError, match="link"):
        module["source_fingerprint"].__globals__["_validate_link_target"]("notes/link", "../../outside")


def _provenance() -> dict[str, Any]:
    value = build_synthetic_selection_provenance(dataset_name="physical", sample_ids=("case_1",))
    value.pop("dataset_revision", None)
    value.pop("dataset_purpose", None)
    value["builder_identity"]["implementation_sha256"] = reproduction.conversion_implementation_sha256("steady_flow")
    value["producer_evidence"] = {
        "source_snapshot": {
            "relative_path": f"source_snapshots/{'a' * 40}/snapshot.json",
            "sha256": "b" * 64,
            "git_commit": "a" * 40,
            "source_fingerprint_sha256": "c" * 64,
        },
        "environment": {"python": "3.12", "platform": "test", "packages": {}},
    }
    return value


def test_dataset_identity_excludes_labels_and_selection_method_but_binds_conversion() -> None:
    original = _provenance()
    _identifier, digest = identity.package_identity_from_provenance(original)
    renamed = copy.deepcopy(original)
    renamed["dataset_name"] = "another_label"
    renamed["selection"] = {"kind": "design_order", "source_names": ["another_source"], "target_counts": {"lentil": 3}}
    renamed["producer_evidence"]["source_snapshot"]["git_commit"] = "d" * 40
    assert identity.package_identity_from_provenance(renamed)[1] == digest
    renamed["builder_identity"]["implementation_sha256"] = "e" * 64
    assert identity.package_identity_from_provenance(renamed)[1] != digest


def test_publication_is_one_atomic_immutable_folder(tmp_path: Path) -> None:
    provenance = _provenance()
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    prefix = {**provenance, "dataset_id": dataset_id, "dataset_digest": digest, "payload_filename": "dataset.pt", "source_case_count": 1}

    def payload(path: Path) -> dict[str, int]:
        path.write_bytes(b"tiny tensor fixture")
        return {"sample_count": 1, "transition_count": 0}

    request = {"selection": {"kind": "exact"}}
    args = {
        "dataset_id": dataset_id,
        "task": "steady_flow",
        "prefix": prefix,
        "build_payload": payload,
        "selection_request": request,
        "storage_root": tmp_path,
    }
    payload_path, manifest_path, reused, _manifest = builder._publish(**args)
    assert payload_path.parent == manifest_path.parent == tmp_path / "02_datasets" / "steady_flow" / dataset_id
    assert (payload_path.name, manifest_path.name) == ("dataset.pt", "dataset_manifest.json")
    assert reused is False
    assert builder._publish(**args)[2] is True
    payload_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload bytes"):
        manifests.load_package_manifest("steady_flow", dataset_id, storage_root=tmp_path)


def _publish_fixture(storage: Path, provenance: dict[str, Any], builds: list[str] | None = None) -> tuple[str, Path, bool]:
    """Publish one tiny steady package under the name its provenance carries."""
    dataset_id, digest = identity.package_identity_from_provenance(provenance)

    def payload(path: Path) -> dict[str, int]:
        if builds is not None:
            builds.append(dataset_id)
        path.write_bytes(b"tiny tensor fixture")
        return {"sample_count": 1, "transition_count": 0}

    prefix = {**provenance, "dataset_id": dataset_id, "dataset_digest": digest, "payload_filename": "dataset.pt", "source_case_count": 1}
    published, _manifest_path, reused, _manifest = builder._publish(
        task="steady_flow",
        dataset_id=dataset_id,
        prefix=prefix,
        build_payload=payload,
        selection_request={"selection": {"kind": "exact"}},
        storage_root=storage,
    )
    return dataset_id, published.parent, reused


def test_identical_content_cannot_be_published_under_a_second_name(tmp_path: Path) -> None:
    """The identity registry binds the content digest to its first Dataset directory, whatever the name or revision."""
    provenance = _provenance()
    builds: list[str] = []
    first_id, first_dir, _reused = _publish_fixture(tmp_path, provenance, builds)
    renamed = {**provenance, "dataset_name": f"{first_id}__rev-copy"}

    with pytest.raises(FileExistsError, match=rf"steady_flow/{first_id}"):
        _publish_fixture(tmp_path, renamed, builds)

    assert builds == [first_id]  # refused before the payload was built
    assert [path.name for path in first_dir.parent.iterdir()] == [first_id]
    assert not list((tmp_path / "02_datasets" / ".state").glob(".*.tmp"))

    shutil.rmtree(first_dir)  # The registry entry is stale now and is replaced by the next publication.
    second_id, second_dir, reused = _publish_fixture(tmp_path, renamed, builds)
    assert (second_id, second_dir.name, reused) == (f"{first_id}__rev-copy", f"{first_id}__rev-copy", False)
    with pytest.raises(FileExistsError, match=rf"steady_flow/{second_id}"):
        _publish_fixture(tmp_path, provenance, builds)


def test_occupied_name_with_different_content_points_to_a_revision(tmp_path: Path) -> None:
    """A name keeps its content; the same name with other content is refused, a revision name is a separate Dataset."""
    provenance = _provenance()
    first_id, first_dir, _reused = _publish_fixture(tmp_path, provenance)
    changed = copy.deepcopy(provenance)
    changed["grid"]["shape"] = [*changed["grid"]["shape"][:-1], changed["grid"]["shape"][-1] + 1]
    before = (first_dir / "dataset_manifest.json").read_bytes()

    with pytest.raises(FileExistsError, match=r"different immutable content"):
        _publish_fixture(tmp_path, changed)

    assert (first_dir / "dataset_manifest.json").read_bytes() == before
    revised_id, revised_dir, reused = _publish_fixture(tmp_path, {**changed, "dataset_name": f"{first_id}__rev-b"})
    assert (revised_id, revised_dir.parent, reused) == (f"{first_id}__rev-b", first_dir.parent, False)
    assert _publish_fixture(tmp_path, provenance)[2] is True


def test_producer_evidence_rejects_escape() -> None:
    value = _provenance()["producer_evidence"]
    reproduction.validate_producer_evidence(value)
    value["source_snapshot"]["relative_path"] = "../elsewhere/snapshot.json"
    with pytest.raises(ValueError, match="unsafe"):
        reproduction.validate_producer_evidence(value)


def _field(readable: str, label: str) -> str:
    """Return the value of the one line of a readable inspection that is labelled ``label``."""
    (value,) = [line.strip().removeprefix(f"{label}:").strip() for line in readable.splitlines() if line.strip().startswith(f"{label}:")]
    return value


def test_inspection_exposes_parameters_and_recovery_without_tensor_loading(
    snapshot_fixture: tuple,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module, repository, _snapshots, _head = snapshot_fixture
    storage = tmp_path / "storage"
    receipt = module["capture_source_snapshot"](repository, storage / "source_snapshots")
    provenance = _provenance()
    snapshot_path = Path(receipt["snapshot_path"])
    provenance["producer_evidence"]["source_snapshot"] = {
        "relative_path": snapshot_path.relative_to(storage).as_posix(),
        "sha256": receipt["snapshot_sha256"],
        "git_commit": "a" * 40,
        "source_fingerprint_sha256": receipt["fingerprint"],
    }
    source = provenance["source_case_identities"][0]["source"]
    source["source_name"] = source["campaign_name"] + "__" + source["campaign_digest"][:16]
    relative = f"01_generation/steady_flow/{source['source_name']}/materials/lentil/case_0001/result/case.h5"
    source["case_hdf5_relative"] = relative
    hdf5 = storage / relative
    hdf5.parent.mkdir(parents=True)
    hdf5.write_bytes(b"retained physical input")
    raw_root = hdf5.parent.parent / "inputs"
    raw_root.mkdir()
    (raw_root / "case.json").write_text(json.dumps({"sampled_values": {"temperature": 300}, "sampled_units": {"temperature": "K"}}))
    manifest = {
        **provenance,
        "selection": {
            "kind": "design_order",
            "source_names": [source["source_name"]],
            "target_counts": {"lentil": 1},
        },
        "source_case_count": 1,
        "transition_count": 0,
        "payload_filename": "dataset.pt",
        "sample_count": 1,
    }
    monkeypatch.setattr(manifests, "load_package_manifest_evidence", lambda *_args, **_kwargs: manifest)
    monkeypatch.setattr(reproduction.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout=""))
    report = reproduction.inspect_dataset_reproduction("steady_flow", "fixture", storage_root=storage)
    assert report["cases"][0]["effective_parameters"]["sampled_values"]["temperature"] == 300
    assert report["campaigns"][source["source_name"]]["plan"].endswith(f"/{source['source_name']}/_record/campaign_plan.json")
    assert report["cases"][0]["hdf5"]["available"] is True
    assert report["cases"][0]["hdf5"]["hash_verified_in_this_inspection"] is False
    assert report["producer"]["source_recovery"]["manifest_verified"] is True
    readable = facade.format_dataset_inspection(report)
    assert source["source_name"] in readable
    assert report["grid"]["axes_sha256"] in readable
    assert report["source_outcomes"] == manifest["source_outcomes"]
    assert report["relevant_compatibility"]["current_interpreter_admission"] in readable
    assert report["regeneration"]["restore_command"] in readable
    assert report["regeneration"]["dataset_rebuild_command"] in readable
    # The complete evidence is this Dataset's inspect command with --json under the storage root derived from its manifest.
    complete = shlex.split(_field(readable, "Complete evidence"))
    assert complete == [
        "python",
        "-m",
        "src.datasets.dataset_packages",
        "inspect",
        "steady_flow",
        "fixture",
        "--storage-root",
        str(storage.resolve()),
        "--json",
    ]

    transient_report = copy.deepcopy(report)
    transient_report["channel_contract"] = {
        "state": [{"name": "T", "unit": "K"}],
        "static": [{"name": "x", "unit": "m"}],
        "boundary": [{"name": "T_in", "unit": "K"}],
        "scalars": [{"name": "k", "unit": "W/(m*K)"}],
        "next_state": [{"name": "T_next", "unit": "K"}],  # a sentinel distinct from the state, so neither line can stand in for the other
        "time": {"fields": [{"name": "dt", "unit": "h"}]},
        "storage": "absolute_physical_states",
        "tensor_dtype": "float32",
    }
    transient_report["cases"][0]["solver_environment"] = None
    campaign = transient_report["campaigns"][source["source_name"]]
    campaign["generation_source_snapshot"] = None
    campaign["generation_invocation"] = {
        "recorded_execution_command": None,
        "scientific_command": "./scripts/generation run campaign.yaml",
        "execution_boundary": "Run through the recorded Slurm boundary.",
        "execution_choices_not_recorded": ["requested_cores"],
    }
    transient_readable = facade.format_dataset_inspection(transient_report)
    # Every channel group, Generation command and absent piece of evidence is stated on its own line.
    assert {label: _field(transient_readable, label) for label in ("State", "Static", "Boundary", "Scalars", "Next state")} == {
        "State": "T (K)",
        "Static": "x (m)",
        "Boundary": "T_in (K)",
        "Scalars": "k (W/(m*K))",
        "Next state": "T_next (K)",
    }
    assert "unavailable" in _field(transient_readable, "Solver environment")
    assert "unavailable" in _field(transient_readable, "Generation code snapshot")
    assert "not recorded" in _field(transient_readable, "Recorded Generation command")
    assert shlex.split(_field(transient_readable, "Scientific Generation command")) == ["./scripts/generation", "run", "campaign.yaml"]
    assert "recorded Slurm boundary" in _field(transient_readable, "Generation execution boundary")
    assert _field(transient_readable, "Execution choices not recorded") == "requested_cores"
    solver_report = copy.deepcopy(transient_report)
    solver_report["cases"][0]["solver_environment"] = {
        "python_version": "3.12.14",
        "loaded_modules": "COMSOL/6.3",
        "executable_path": "/usr/bin/python",
        "hostname": "node-1",
        "allocated_node": "node-2",  # distinct from the host, so neither field can stand in for the other
        "scheduler_job_id": "12345",
        "requested_cores": 8,
    }
    solver_readable = facade.format_dataset_inspection(solver_report)
    solver = dict(item.rsplit(" ", 1) for item in _field(solver_readable, "Solver environment").split("; "))
    assert solver == {
        "Python": "3.12.14",
        "modules": "COMSOL/6.3",
        "executable": "/usr/bin/python",
        "host": "node-1",
        "allocated node": "node-2",
        "scheduler job": "12345",
        "requested cores": "8",
    }
    assert report["cases"][0]["effective_parameters"]["sampled_values"]["temperature"] == 300

    planned_report = copy.deepcopy(report)
    planned_report["plan_invocation"] = [
        "/recorded/runtime/venvs/native/bin/python",
        "-m",
        "src.datasets.dataset_packages",
        "run",
        "configs/02_datasets/plan.yaml",
        "--revision",
        "smoke",
    ]
    planned_readable = facade.format_dataset_inspection(planned_report)
    hint = next(line for line in planned_readable.splitlines() if "--revision smoke" in line)
    # The plan runs from the login node, never inside an allocation; its command pastes from repo/ with the documented native
    # interpreter in place of the recorded absolute one and keeps every other argument.
    guidance, _, command = hint.partition(": ")
    assert "login node" in guidance
    assert "Slurm allocation" not in guidance
    assert shlex.split(command) == ["../runtime/venvs/native/bin/python", *planned_report["plan_invocation"][1:]]
    assert "configs/02_datasets/plan.yaml" not in readable

    monkeypatch.setattr(facade, "inspect_dataset_package", lambda *_args, **_kwargs: report)
    monkeypatch.setattr(sys, "argv", ["dataset-packages", "inspect", "steady_flow", "fixture"])
    assert facade.main() == 0
    assert capsys.readouterr().out.strip() == readable
    monkeypatch.setattr(sys, "argv", ["dataset-packages", "inspect", "steady_flow", "fixture", "--json"])
    assert facade.main() == 0
    assert json.loads(capsys.readouterr().out) == report
    assert report["producer"]["source_recovery"]["base_commit_available"] is False
    report["producer"]["source_recovery"] = {"manifest": "absent/snapshot.json", "available": False, "verified": False}
    monkeypatch.setattr(sys, "argv", ["dataset-packages", "inspect", "steady_flow", "fixture"])
    assert facade.main() == 0
    missing = capsys.readouterr().out
    # Without the snapshot every recovery status stays unchecked on its own field, and the retained-file inventory reads
    # as unchecked, not as the checked empty list of the available snapshot.
    statuses = dict(re.findall(r"(manifest verified|tracked diff verified|full modes recoverable) ([^;\n]+)", missing))
    assert statuses == {"manifest verified": "not checked", "tracked diff verified": "not checked", "full modes recoverable": "unknown"}
    assert _field(readable, "Missing or changed retained files") == "none listed"
    assert "not checked" in _field(missing, "Missing or changed retained files")
    assert report["campaigns"][source["source_name"]]["plan_available"] is False


def test_publication_refuses_source_drift_before_exposing_the_package(tmp_path: Path) -> None:
    provenance = _provenance()
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    prefix = {**provenance, "dataset_id": dataset_id, "dataset_digest": digest, "payload_filename": "dataset.pt", "source_case_count": 1}
    calls = []

    def verify() -> None:
        calls.append("verified")
        if len(calls) == 2:
            message = "Producing source changed during conversion."
            raise ValueError(message)

    def payload(path: Path) -> dict[str, int]:
        path.write_bytes(b"tiny fixture")
        return {"sample_count": 1, "transition_count": 0}

    with pytest.raises(ValueError, match="Producing source changed"):
        builder._publish(
            dataset_id=dataset_id,
            task="steady_flow",
            prefix=prefix,
            build_payload=payload,
            selection_request={"selection": {"kind": "exact"}},
            storage_root=tmp_path,
            verify_producer=verify,
        )
    assert len(calls) == 2
    assert not (tmp_path / "02_datasets" / "steady_flow" / dataset_id).exists()


def test_snapshot_inventory_refuses_symlink_ancestor_before_reading(snapshot_fixture: tuple, tmp_path: Path) -> None:
    module, repository, _snapshots, _head = snapshot_fixture
    external = tmp_path / "external"
    external.mkdir()
    (external / "file.txt").write_text("test-owned outside bytes")
    (repository / "alias").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        module["source_fingerprint"].__globals__["_inventory"](repository, [Path("alias/file.txt")])


def test_mismatching_rebuild_retains_evidence_without_publishing(tmp_path: Path) -> None:
    provenance = _provenance()
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    prefix = {**provenance, "dataset_id": dataset_id, "dataset_digest": digest, "payload_filename": "dataset.pt", "source_case_count": 1}

    def payload(path: Path) -> dict[str, int]:
        path.write_bytes(b"unexpected reconstructed bytes")
        return {"sample_count": 1, "transition_count": 0}

    with pytest.raises(ValueError, match="unpublished evidence retained"):
        builder._publish(
            dataset_id=dataset_id,
            task="steady_flow",
            prefix=prefix,
            build_payload=payload,
            selection_request={"selection": {"kind": "exact"}},
            storage_root=tmp_path,
            expected_payload_sha256="0" * 64,
        )
    root = tmp_path / "02_datasets"
    assert not (root / "steady_flow" / dataset_id).exists()
    evidence = list((root / ".state").glob("*.rebuild-mismatch"))
    assert len(evidence) == 1
    assert (evidence[0] / "payload" / prefix["payload_filename"]).read_bytes() == b"unexpected reconstructed bytes"


def test_producer_verification_rejects_added_source_and_resurrected_deletion(snapshot_fixture: tuple) -> None:
    module, repository, snapshots, _head = snapshot_fixture
    receipt = module["capture_source_snapshot"](repository, snapshots)
    extra = repository / "new_interpreter.py"
    extra.write_text("value = 9\n")
    with pytest.raises(ValueError, match="membership"):
        module["verify_source_snapshot"](Path(receipt["snapshot_path"]), repository)
    extra.unlink()
    deleted = repository / "deleted_source.py"
    deleted.write_text("resurrected = True\n")
    with pytest.raises(ValueError, match="membership"):
        module["verify_source_snapshot"](Path(receipt["snapshot_path"]), repository)


def test_historical_conversion_digest_is_admitted_after_code_drift_but_malformed_evidence_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provenance = _provenance()
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    payload = tmp_path / "dataset.pt"
    payload.write_bytes(b"test-owned tensor bytes")
    manifest = {
        **provenance,
        "dataset_id": dataset_id,
        "dataset_digest": digest,
        "payload_filename": payload.name,
        "sample_count": 1,
        "source_case_count": 1,
        "transition_count": 0,
        "payload_sha256": reproduction.common.serialization.file_sha256(payload),
        "derived_payload_sha256": None,
    }
    # Consumption compares the recorded conversion digest with nothing the running code computes.
    monkeypatch.setattr(reproduction, "conversion_implementation_sha256", lambda _view: "f" * 64)
    manifests.validate_manifest_content(manifest, task="steady_flow", dataset_id=dataset_id, payload_path=payload)
    malformed = copy.deepcopy(manifest)
    malformed["builder_identity"]["implementation_sha256"] = "F" * 64
    with pytest.raises(ValueError, match="Dataset builder implementation must be a 64-character lowercase"):
        manifests.validate_manifest_content(malformed, task="steady_flow", dataset_id=dataset_id, payload_path=payload)


def test_fresh_reconstruction_output_reads_dependencies_without_mutating_them(tmp_path: Path) -> None:
    dependencies = tmp_path / "dependencies"
    dependencies.mkdir()
    sentinel = dependencies / "retained-source.txt"
    sentinel.write_bytes(b"original bytes")
    provenance = _provenance()
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    prefix = {**provenance, "dataset_id": dataset_id, "dataset_digest": digest, "payload_filename": "dataset.pt", "source_case_count": 1}
    content = b"exact reconstructed bytes"

    def payload(path: Path) -> dict[str, int]:
        path.write_bytes(content)
        return {"sample_count": 1, "transition_count": 0}

    output = tmp_path / "fresh-verification"
    args = {
        "dataset_id": dataset_id,
        "task": "steady_flow",
        "prefix": prefix,
        "build_payload": payload,
        "selection_request": {"selection": {"kind": "exact"}},
        "storage_root": dependencies,
        "expected_payload_sha256": hashlib.sha256(content).hexdigest(),
    }
    payload_path, manifest_path, reused, _manifest = builder._publish(**args, output_directory=output)
    assert payload_path.parent == manifest_path.parent == output
    assert reused is False
    assert sentinel.read_bytes() == b"original bytes"
    assert list(dependencies.iterdir()) == [sentinel]
    with pytest.raises(ValueError, match="new directory outside"):
        builder._publish(**args, output_directory=output)
    with pytest.raises(ValueError, match="new directory outside"):
        builder._publish(**args, output_directory=dependencies / "forbidden")


def test_steady_metadata_reads_manifest_and_payload_in_same_folder(tmp_path: Path) -> None:
    provenance = _provenance()
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    prefix = {**provenance, "dataset_id": dataset_id, "dataset_digest": digest, "payload_filename": "dataset.pt", "source_case_count": 1}

    def payload(path: Path) -> dict[str, int]:
        path.write_bytes(b"small metadata fixture")
        return {"sample_count": 1, "transition_count": 0}

    payload_path, manifest_path, _reused, _manifest = builder._publish(
        dataset_id=dataset_id,
        task="steady_flow",
        prefix=prefix,
        build_payload=payload,
        selection_request={"selection": {"kind": "exact"}},
        storage_root=tmp_path,
    )
    manifest = manifests.read_dataset_manifest(manifest_path.parent, task="steady_flow", dataset_id=dataset_id, payload_path=payload_path)
    assert manifest["dataset_digest"] == digest


def test_external_reconstruction_refuses_targets_appearing_during_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provenance = _provenance()
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    prefix = {**provenance, "dataset_id": dataset_id, "dataset_digest": digest, "payload_filename": "dataset.pt", "source_case_count": 1}
    output = tmp_path / "raced-output"

    @contextmanager
    def raced_lock(*_args: Any, **_kwargs: Any) -> Iterator[None]:
        output.mkdir()
        yield

    def payload(path: Path) -> dict[str, int]:
        path.write_bytes(b"fixture")
        return {"sample_count": 1, "transition_count": 0}

    args = {
        "dataset_id": dataset_id,
        "task": "steady_flow",
        "prefix": prefix,
        "build_payload": payload,
        "selection_request": {"selection": {"kind": "exact"}},
        "storage_root": tmp_path / "dependencies",
        "output_directory": output,
    }
    with monkeypatch.context() as patch:
        patch.setattr(builder.common.locking, "exclusive_file_lock", raced_lock)
        with pytest.raises(FileExistsError, match="before acquiring"):
            builder._publish(**args)
    assert list(output.iterdir()) == []
    output.rmdir()

    def raced_payload(path: Path) -> dict[str, int]:
        output.symlink_to(tmp_path / "absent-target", target_is_directory=True)
        return payload(path)

    args["build_payload"] = raced_payload
    with pytest.raises(FileExistsError, match="appeared while holding"):
        builder._publish(**args)
    assert output.is_symlink()
    assert not (tmp_path / "absent-target").exists()


def test_reuse_validates_changed_ordered_claim_without_reselecting_unchanged_method(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provenance = _provenance()
    # The declared Source must name the campaign the synthetic source cases reference.
    source_name = "physical_synthetic_source"
    method = {"kind": "design_order", "source_names": [source_name], "target_counts": {"lentil": {"test": 1}}}
    provenance["selection"] = method
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    prefix = {**provenance, "dataset_id": dataset_id, "dataset_digest": digest, "payload_filename": "dataset.pt", "source_case_count": 1}
    reference = {"case_id": "case_1"}
    request = {"selection": method, "source_task": "steady_flow", "source_cases": [reference]}

    def ordered(_task: str, names: list[str], counts: dict[str, int], **_kwargs: Any) -> tuple:
        return (reference,) if names == [source_name] and counts == {"lentil": {"test": 1}} else ()

    def payload(path: Path) -> dict[str, int]:
        path.write_bytes(b"immutable fixture")
        return {"sample_count": 1, "transition_count": 0}

    monkeypatch.setattr(selection, "select_ordered_cases", ordered)
    args = {
        "dataset_id": dataset_id,
        "task": "steady_flow",
        "prefix": prefix,
        "build_payload": payload,
        "selection_request": request,
        "storage_root": tmp_path,
    }
    _payload, manifest_path, reused, _manifest = builder._publish(**args)
    assert reused is False
    before = manifest_path.read_bytes()
    for changed in ({**method, "source_names": ["source_2"]}, {**method, "target_counts": {"lentil": {"test": 2}}}):
        with pytest.raises(ValueError, match="Design-order Dataset source cases disagree"):
            builder._publish(**{**args, "selection_request": {**request, "selection": changed}, "prefix": {**prefix, "selection": changed}})
        assert manifest_path.read_bytes() == before

    def forbidden_reselect(*_args: Any, **_kwargs: Any) -> tuple:
        pytest.fail("Unchanged immutable selection must not reselect from a mutable Source pool")

    monkeypatch.setattr(selection, "select_ordered_cases", forbidden_reselect)
    assert builder._publish(**args)[2] is True
    assert manifest_path.read_bytes() == before


def test_generation_inspection_command_separates_recorded_resources_from_science() -> None:
    run = {"campaign_config": "configs/01_generation/research campaign.yaml"}
    science = {"materials": ["lentil"], "duration_hours": 0.5, "revision": "fix2"}
    execution = {"node_jobs": 1, "max_admission_cases": 4, "cores_per_case": 8, "case_timeout_seconds": 1500, "no_retry": True}
    report = reproduction._generation_invocation(run, {"scientific_overrides": science, "execution_overrides": execution})
    scientific = shlex.split(report["scientific_command"])
    # A Source revision names a different Source, so the reproduction command must carry it.
    assert scientific[scientific.index("--revision") + 1] == "fix2"
    complete = shlex.split(report["recorded_execution_command"])
    assert complete[: len(scientific)] == scientific
    assert complete[len(scientific) :] == [
        "--node-jobs",
        "1",
        "--max-admission-cases",
        "4",
        "--cores-per-case",
        "8",
        "--case-timeout-seconds",
        "1500",
        "--no-retry",
    ]
    assert report["execution_choices_not_recorded"] == []
    missing = reproduction._generation_invocation(run, {"scientific_overrides": science})
    assert missing["scientific_command"] == report["scientific_command"]
    assert missing["recorded_execution_command"] is None
    assert missing["execution_overrides"] is None
    assert "no_retry" in missing["execution_choices_not_recorded"]
    partial = reproduction._generation_invocation(run, {"scientific_overrides": science, "execution_overrides": {"cores_per_case": 2}})
    assert shlex.split(partial["recorded_execution_command"])[len(scientific) :] == ["--cores-per-case", "2"]
    assert "max_admission_cases" in partial["execution_choices_not_recorded"]


def test_dataset_digest_binds_design_kinds_and_generation_seed_but_not_the_name() -> None:
    """Roles follow the design kinds: another kind or another Generation seed is other content; the name is only a label."""
    cases = ("a", "b", "c")
    provenance = build_synthetic_selection_provenance(dataset_name="readable-physical", sample_ids=cases, material_role="id")
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    assert dataset_id == "readable-physical"
    assert digest == identity.package_content_digest(provenance) == identity.package_content_digest({**provenance, "dataset_name": "renamed"})
    moved_kinds = {"a": "validation", "b": "train", "c": "test"}
    moved = copy.deepcopy(provenance)
    for entry, candidate in zip(moved["source_case_identities"], moved["source_outcomes"][0]["candidates"], strict=True):
        entry["design"]["design_kind"] = candidate["sampling_regime"] = moved_kinds[entry["package_case_id"]]
    moved["case_partition"] = partition.build_fixed_partition(
        cases, material_by_case=dict.fromkeys(cases, "lentil"), design_kind_by_case=moved_kinds, material_roles={"lentil": "id"}
    )
    assert identity.package_identity_from_provenance(moved)[1] != digest
    reseeded = copy.deepcopy(provenance)
    for entry in reseeded["source_case_identities"]:
        entry["design"]["root_seed"] = 8
    assert identity.package_content_digest(reseeded) != digest
    corrupt = copy.deepcopy(provenance)
    corrupt["case_partition"]["train"] = ["b"]
    with pytest.raises(ValueError, match="roles must be disjoint"):
        identity.package_identity_from_provenance(corrupt)
    with pytest.raises(ValueError, match="membership does not match"):
        identity.package_identity_from_provenance({**provenance, "case_partition": moved["case_partition"]})


def _training_manifest(*, partitioned: bool = True) -> dict[str, Any]:
    """Return manifest evidence of a training Dataset with three ID cases, one parameter-OOD case and one held-out material."""
    materials = {"a": "lentil", "b": "lentil", "c": "lentil", "p": "lentil", "primary-ood": "pea"}
    kinds = {"a": "train", "b": "validation", "c": "test", "p": "parameter_ood", "primary-ood": "test"}
    fixed = partition.build_fixed_partition(
        tuple(materials), material_by_case=materials, design_kind_by_case=kinds, material_roles={"lentil": "id", "pea": "ood"}
    )
    return {
        "case_partition": fixed if partitioned else None,
        "source_case_identities": [
            {"package_case_id": case, "source": {"material_family": material}, "design": {"design_kind": kinds[case]}}
            for case, material in materials.items()
        ],
    }


def test_declared_evaluation_assignments_are_metadata_only_and_ordered(monkeypatch: pytest.MonkeyPatch) -> None:

    manifests_by_id: dict[str, dict[str, Any]] = {
        "train": _training_manifest(),
        "external-b": {"case_partition": {"parameter_ood": [], "ood": ["b-ood"]}},
        "external-a": {"case_partition": {"parameter_ood": [], "ood": ["a-ood"]}},
        "parameter-only": {"case_partition": {"parameter_ood": ["p-pood"], "ood": []}},
        "primary-only": _training_manifest(),
        "no-ood": {"case_partition": {"parameter_ood": [], "ood": []}},
        "no-partition": _training_manifest(partitioned=False),
    }
    calls: list[tuple[str, Path | str | None]] = []

    def load_evidence(task: str, dataset_id: str, *, storage_root: Path | str | None = None) -> dict[str, Any]:
        assert task == "steady_flow"
        calls.append((dataset_id, storage_root))
        return manifests_by_id[dataset_id]

    def assignment(dataset_id: str, role: str, kind: str) -> dict[str, Any]:
        return {"dataset_id": dataset_id, "role": role, "relation": f"Dataset-declared {kind} holdout", "assumptions": []}

    monkeypatch.setattr(manifests, "load_package_manifest_evidence", load_evidence)
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("Declared assignments must not load tensors"))
    storage = Path("metadata-only-root")
    # Material OOD lists the configured Datasets in order, then the training Dataset's own OOD cases; parameter OOD
    # holds only the training Dataset's parameter-OOD cases.
    expected = {
        "material_ood": [assignment(name, "material_ood", "material") for name in ("external-b", "external-a", "train")],
        "parameter_ood": [assignment("train", "parameter_ood", "parameter")],
    }

    assert package_facade.declared_evaluation_assignments("steady_flow", "train", ("external-b", "external-a"), storage_root=storage) == expected
    assert calls == [("train", storage), ("external-b", storage), ("external-a", storage)]
    assert package_facade.declared_evaluation_assignments("steady_flow", "primary-only") == {
        "material_ood": [assignment("primary-only", "material_ood", "material")],
        "parameter_ood": [assignment("primary-only", "parameter_ood", "parameter")],
    }

    calls.clear()
    with pytest.raises(ValueError, match="has no fixed case partition with Train cases"):
        manifests.declared_evaluation_assignments("steady_flow", "no-partition")
    for material_ood in ("no-ood", "parameter-only"):  # material_ood_datasets contribute only declared material-OOD cases
        with pytest.raises(ValueError, match="must declare non-empty fixed OOD cases"):
            manifests.declared_evaluation_assignments("steady_flow", "train", (material_ood,))
    with pytest.raises(ValueError, match="must be unique"):
        manifests.declared_evaluation_assignments("steady_flow", "train", ("external-b", "external-b"))
    with pytest.raises(ValueError, match="must be unique"):
        manifests.declared_evaluation_assignments("steady_flow", "train", ("train",))


def test_dataset_fixed_values_come_from_the_source_plans_its_manifest_bound(transient_package: dict[str, Any]) -> None:
    """The reader returns the batches' common fixed values; a consistently rewritten plan no longer matches its bound digest."""
    root, dataset_id = transient_package["root"], transient_package["train_dataset"]
    plan_path = common.paths.resolve_generation_campaign_plan_path(transient_package["source_root"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    recorded = plan["batches"][0]["scientific_values"]["scientific_fixed_values"]
    assert reproduction.dataset_scientific_fixed_values("transient_drying", dataset_id, storage_root=root) == recorded
    for batch in plan["batches"]:
        batch["scientific_values"]["scientific_fixed_values"] = {**recorded, "h_fg": 1.0}
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the plan its Dataset manifest bound"):
        reproduction.dataset_scientific_fixed_values("transient_drying", dataset_id, storage_root=root)
    plan_path.unlink()
    with pytest.raises(FileNotFoundError, match="has no campaign plan"):
        reproduction.dataset_scientific_fixed_values("transient_drying", dataset_id, storage_root=root)


def test_every_bound_source_records_batches_with_one_complete_mapping(transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Every Source contributes batches and every batch the same mapping with each value the equations need and their law, or the reader refuses."""
    root, dataset_id = transient_package["root"], transient_package["train_dataset"]
    manifest = manifests.load_package_manifest_evidence("transient_drying", dataset_id, storage_root=root)
    template = manifest["source_case_identities"][0]
    located = Path(template["source"]["case_hdf5_relative"]).parts
    plan = json.loads(common.paths.resolve_generation_campaign_plan_path(transient_package["source_root"]).read_text(encoding="utf-8"))
    recorded = plan["batches"][0]["scientific_values"]["scientific_fixed_values"]

    def batches(*mappings: dict[str, Any], m_evap: object = drying.EVAPORATION_FORMULA) -> list[dict[str, Any]]:
        """Return one plan batch per mapping, each recording the evaporation law ``m_evap`` (omitted when ``m_evap`` is ``...``)."""
        batch = plan["batches"][0]
        values = batch["scientific_values"]
        formulas = {key: value for key, value in values["physical_formulas"].items() if key != "m_evap"}
        if m_evap is not ...:
            formulas["m_evap"] = m_evap
        return [{**batch, "scientific_values": {**values, "scientific_fixed_values": mapping, "physical_formulas": formulas}} for mapping in mappings]

    def read(*sources: list[dict[str, Any]]) -> dict[str, Any]:
        """Read a Dataset whose manifest binds one Source campaign per batch list, each plan by its digest as at publication."""
        entries = []
        for index, source_batches in enumerate(sources):
            campaign = f"bound-source-{index}"
            plan_path = common.paths.resolve_generation_campaign_plan_path(
                common.paths.resolve_generation_campaign_directory("transient_drying", campaign, storage_root=root)
            )
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps({**plan, "batches": source_batches}), encoding="utf-8")
            relative = Path(*located[:2], campaign, *located[3:]).as_posix()
            source = {**template["source"], "case_hdf5_relative": relative, "source_plan_sha256": common.serialization.file_sha256(plan_path)}
            entries.append({**template, "source": source})
        monkeypatch.setattr(manifests, "load_package_manifest_evidence", lambda *_args, **_kwargs: {**manifest, "source_case_identities": entries})
        return reproduction.dataset_scientific_fixed_values("transient_drying", dataset_id, storage_root=root)

    assert read(batches(recorded), batches(recorded, recorded)) == recorded
    incomplete = {key: value for key, value in recorded.items() if key != "h_fg"}
    for sources, refusal in (
        ((batches(recorded), batches()), "records no batches"),
        ((batches(incomplete), batches(incomplete)), "complete valid drying fixed values"),
        ((batches(recorded), batches(recorded, {**recorded, "h_fg": 1.0})), "one common scientific_fixed_values"),
        # A one-way, missing or malformed law is refused in any batch, also behind a valid first batch of the same campaign:
        # the equations evaluate two-way sorption only.
        ((batches(recorded), batches(recorded) + batches(recorded, m_evap="f_surf*r_surf*max(w_surf-w_eq,0)")), "records the evaporation law"),
        ((batches(recorded), batches(recorded) + batches(recorded, m_evap=...)), "records the evaporation law None"),
        ((batches(recorded), batches(recorded) + batches(recorded, m_evap=1.0)), "records the evaporation law 1.0"),
    ):
        with pytest.raises(ValueError, match=refusal):
            read(*sources)
