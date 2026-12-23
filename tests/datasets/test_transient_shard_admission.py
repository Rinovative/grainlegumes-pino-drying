"""Protect portable PT admission without relaxing immutable file integrity.

Responsibilities:
  - Exercise relocated or copied files, content verification and local cache safety
  - Keep changed size, changed bytes and unsafe paths fail closed
  - Cover canonical-index and shard receipt admission using tiny metadata fixtures
  - Reject shards whose bytes match refreshed receipt evidence but whose case payload contradicts the Dataset index
    (field order, inlet-schedule nodes, case record, Dataset digest)
  - Refuse at evidence depth, also when supplied by the caller, a self-consistent receipt that the manifest does not bind,
    and at both depths a FIFO in place of the receipt before anything opens it
  - Refuse, through the public Dataset factories, a republished case index whose cases name other Sources or Source
    locators than the manifest under their own case IDs
  - Refuse, on the first load of new shard bytes and at full receipt admission, a case whose index binds unordered
    schedule nodes or nodes short of its exact stop
  - Scan the values of admitted shard bytes once per process, and let a forked child start without admissions
  - Check that the published shards hold every stored case of their Sources, also in a strided spatial view
  - Refuse an index, shard or receipt of an earlier schema, and an index or manifest whose contract digest predates the
    completion semantics, with the instruction to republish
  - Publish (case index, then fully admitted shards) and read back Sources rewritten from the package's first Source
    whose exact stop lies between grid times: a quarter-hour clock with state times between schedule knots and an
    off-grid tail, and a single regular state
  - Refuse a Source with unordered or short schedule nodes, an irregular clock, or an exact stop on the regular grid,
    and a case index whose exact stop lies on the grid
  - Refuse a Source of the earlier global layout without M_v_in and M_v_out by name at every reader of its global
    series: publication readback, the Dataset Source interpreter and the component-check loader

Design principles:
  - Unchanged stat evidence needs no hash; any other stat change except size is admitted only by
    the published digest
  - Verification cache entries bind the path, size, observed stat identity, and expected digest
  - Semantic case binding is checked after, and independently of, byte-integrity admission

This module does NOT:
  - fit scalers or train models, and builds Sources only through the shared compact transient package fixture
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import h5py
import numpy as np
import pytest
import torch
from support.transient_package import assert_same_stored_case, read_source_case

from src import common, domain, generation
from src.analysis.component_checks import component_checks_sources as component_sources
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.datasets.contracts.dataset_contracts_transient import TransientSamplingSpec
from src.datasets.packages import dataset_packages_generated_batch as generated_batch
from src.datasets.packages import dataset_packages_manifest as package_manifest
from src.datasets.packages import dataset_packages_trajectory as trajectory
from src.datasets.packages import dataset_packages_transient_shards as owner
from src.datasets.runtime import dataset_runtime_factory as factory

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

    from src.datasets.contracts.dataset_contracts_transient import StoredTransientCase


@pytest.fixture(autouse=True)
def clear_content_cache() -> Iterator[None]:
    """Keep process-local verification evidence independent between cases."""
    owner._verified_portable_file_content.cache_clear()
    yield
    owner._verified_portable_file_content.cache_clear()


@pytest.fixture
def published_file(tmp_path: Path) -> tuple[Path, int, dict[str, int], str]:
    """Return real tiny bytes and publication evidence from another device."""
    path = tmp_path / "published.bin"
    path.write_bytes(b"good")
    size, observed = owner._file_stat_identity(path)
    return path, size, {**observed, "device": observed["device"] + 1}, common.serialization.file_sha256(path)


def _matches(published: tuple[Path, int, dict[str, int], str]) -> bool:
    path, size, stat, digest = published
    return owner._published_file_matches(path, expected_size=size, expected_stat=stat, expected_sha256=digest)


def test_unchanged_local_evidence_does_not_hash(published_file: tuple[Path, int, dict[str, int], str], monkeypatch: pytest.MonkeyPatch) -> None:
    path, size, _, digest = published_file
    _, observed = owner._file_stat_identity(path)
    monkeypatch.setattr(common.serialization, "file_sha256", lambda _path: pytest.fail("unchanged evidence rehashed"))
    assert _matches((path, size, observed, digest))


@pytest.mark.parametrize("field", ["device", "inode", "mtime_ns", "ctime_ns"])
def test_stat_change_hashes_once(published_file: tuple[Path, int, dict[str, int], str], monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    path, size, _, digest = published_file
    _, observed = owner._file_stat_identity(path)
    changed = (path, size, {**observed, field: observed[field] + 1}, digest)
    calls: list[Path] = []
    real_hash = common.serialization.file_sha256

    def observed_hash(path: Path) -> str:
        calls.append(path)
        return real_hash(path)

    monkeypatch.setattr(common.serialization, "file_sha256", observed_hash)
    assert _matches(changed)
    assert _matches(changed)
    assert calls == [path]


def test_stat_change_with_corrupt_content_is_rejected(published_file: tuple[Path, int, dict[str, int], str]) -> None:
    path, size, _, digest = published_file
    path.write_bytes(b"evil")
    _, changed = owner._file_stat_identity(path)
    # Even matching portable stat evidence cannot replace the published digest.
    assert not _matches((path, size, {**changed, "device": changed["device"] + 1}, digest))


def test_size_change_never_hashes(published_file: tuple[Path, int, dict[str, int], str], monkeypatch: pytest.MonkeyPatch) -> None:
    path, size, expected, digest = published_file
    monkeypatch.setattr(common.serialization, "file_sha256", lambda _path: pytest.fail("size mismatch was bypassed"))
    assert not _matches((path, size + 1, expected, digest))


@pytest.mark.parametrize("size", [None, True])
def test_malformed_size_is_rejected(published_file: tuple[Path, int, dict[str, int], str], size: int | None) -> None:
    path, _, expected, digest = published_file
    assert not owner._published_file_matches(path, expected_size=size, expected_stat=expected, expected_sha256=digest)


def test_cache_binds_expected_hash(published_file: tuple[Path, int, dict[str, int], str]) -> None:
    path, size, expected, _ = published_file
    assert _matches(published_file)
    assert not _matches((path, size, expected, "0" * 64))


def test_cache_does_not_admit_later_write(published_file: tuple[Path, int, dict[str, int], str]) -> None:
    path, _, _, _ = published_file
    assert _matches(published_file)
    path.write_bytes(b"evil")
    observed = path.stat()
    os.utime(path, ns=(observed.st_atime_ns, observed.st_mtime_ns + 1_000_000))
    assert not _matches(published_file)


def test_cache_binds_path(published_file: tuple[Path, int, dict[str, int], str], monkeypatch: pytest.MonkeyPatch) -> None:
    path, size, expected, digest = published_file
    other = path.with_name("other.bin")
    other.write_bytes(b"evil")
    _, observed = owner._file_stat_identity(path)
    # Equal local stat tokens in distinct namespaces must not alias cache entries.
    monkeypatch.setattr(owner, "_file_stat_identity", lambda _path: (size, observed))
    assert _matches(published_file)
    assert not _matches((other, size, expected, digest))


def test_write_during_hash_fails_closed(published_file: tuple[Path, int, dict[str, int], str], monkeypatch: pytest.MonkeyPatch) -> None:
    real_hash = common.serialization.file_sha256

    def changing_hash(path: Path) -> str:
        result = real_hash(path)
        path.write_bytes(b"replacement")
        return result

    monkeypatch.setattr(common.serialization, "file_sha256", changing_hash)
    assert not _matches(published_file)


def test_symlink_is_not_admitted(published_file: tuple[Path, int, dict[str, int], str]) -> None:
    path, size, expected, digest = published_file
    link = path.with_name("alias.bin")
    link.symlink_to(path.name)
    assert not _matches((link, size, expected, digest))


@pytest.fixture
def receipt_fixture(tmp_path: Path) -> dict[str, Any]:
    """Publish tiny metadata evidence; tensor semantics are tested on real PT."""
    directory = tmp_path / "transient_pt_shards"
    directory.mkdir()
    index = {"index_digest": "5" * 64, "contract_digest": "6" * 64, "cases": [{"package_case_id": "case"}]}
    canonical = tmp_path / "dataset.json"
    common.serialization.atomic_write_json(canonical, index)
    manifest = {
        "dataset_id": "fixture",
        "dataset_digest": "1" * 64,
        "payload_filename": canonical.name,
        "payload_sha256": common.serialization.file_sha256(canonical),
    }
    shard = directory / "shard_00000.pt"
    torch.save({"fixture": torch.tensor([1])}, shard)
    canonical_size, canonical_stat = owner._file_stat_identity(canonical)
    shard_size, shard_stat = owner._file_stat_identity(shard)
    publication = owner._publication_identity_from_dataset(manifest, index)
    record = {
        "filename": shard.name,
        "shard_index": 0,
        "case_ids": ["case"],
        "case_count": 1,
        "tensor_bytes": 8,
        "size_bytes": shard_size,
        "stat_identity": shard_stat,
        "sha256": common.serialization.file_sha256(shard),
        "oversized_single_case": False,
        "oversized_reason": None,
    }
    receipt = {
        "schema_kind": owner.TRANSIENT_PT_RECEIPT_SCHEMA_KIND,
        "status": "complete",
        "created_at": "fixture",
        "dataset_id": manifest["dataset_id"],
        "dataset_digest": manifest["dataset_digest"],
        "index_digest": index["index_digest"],
        "transient_contract_digest": index["contract_digest"],
        "canonical_payload_sha256": manifest["payload_sha256"],
        "canonical_payload_size_bytes": canonical_size,
        "canonical_payload_stat_identity": canonical_stat,
        "publication_identity": publication,
        "target_shard_bytes": 1_000_000,
        "derived_payload_id": owner._derived_payload_id(
            manifest=manifest, index=index, publication_identity=publication, target_shard_bytes=1_000_000, case_groups=[["case"]]
        ),
        "shard_count": 1,
        "case_count": 1,
        "total_size_bytes": shard_size,
        "case_locator": {"case": {"shard_index": 0, "case_position": 0, "case_index": 0}},
        "shards": [record],
        "shard_inventory_digest": common.serialization.canonical_json_sha256([record]),
    }
    return {
        "directory": directory,
        "canonical": canonical,
        "shard": shard,
        "manifest": manifest,
        "index": index,
        "receipt": receipt,
        "publication": publication,
    }


def _admit(fixture: dict[str, Any]) -> dict[str, Any]:
    size, stat = owner._file_stat_identity(fixture["canonical"])
    return owner._validate_receipt_directory(
        fixture["directory"],
        fixture["receipt"],
        manifest=fixture["manifest"],
        index=fixture["index"],
        canonical_payload_size_bytes=size,
        canonical_payload_stat_identity=stat,
        canonical_payload_path=fixture["canonical"],
        publication_identity=fixture["publication"],
        validation_depth="evidence",
    )


@pytest.mark.parametrize("field", ["device", "inode", "ctime_ns"])
@pytest.mark.parametrize("member", ["canonical", "shard"])
def test_receipt_stat_change_requires_content(receipt_fixture: dict[str, Any], member: str, field: str) -> None:
    receipt = receipt_fixture["receipt"]
    stat = receipt["canonical_payload_stat_identity"] if member == "canonical" else receipt["shards"][0]["stat_identity"]
    stat[field] += 1
    receipt["shard_inventory_digest"] = common.serialization.canonical_json_sha256(receipt["shards"])
    original = common.serialization.canonical_json_sha256(receipt)
    assert _admit(receipt_fixture) == receipt
    assert common.serialization.canonical_json_sha256(receipt) == original
    owner._verified_portable_file_content.cache_clear()
    path = receipt_fixture[member]
    raw = path.read_bytes()
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    _, current = owner._file_stat_identity(path)
    # Retain the immutable content digest while the stat evidence differs again.
    stat.update(current)
    stat[field] += 1
    receipt["shard_inventory_digest"] = common.serialization.canonical_json_sha256(receipt["shards"])
    with pytest.raises(owner.TransientShardContractError, match=r"identity is invalid|changed after immutable"):
        _admit(receipt_fixture)


def _rewrite_receipt(package: dict[str, Any], mutate: Callable[[dict[str, Any], Path], None]) -> None:
    """Mutate the published receipt (given its directory) and refresh the manifest's receipt digest like the producer."""
    dataset_id, root = package["train_dataset"], package["root"]
    receipt_path = owner.transient_shard_directory(dataset_id, storage_root=root) / owner.TRANSIENT_PT_RECEIPT_FILENAME
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    mutate(receipt, receipt_path.parent)
    common.serialization.atomic_write_json(receipt_path, receipt)
    manifest_path = receipt_path.parent.parent / common.paths.DATASET_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["derived_payload_sha256"] = common.serialization.file_sha256(receipt_path)
    common.serialization.atomic_write_json(manifest_path, manifest)


def _republish_shard(package: dict[str, Any], mutate: Callable[[dict[str, Any]], None]) -> None:
    """Rewrite shard 0 with a mutated payload and refresh its tensor bytes, size, stat, digest, inventory and manifest evidence like the producer."""

    def refresh(receipt: dict[str, Any], directory: Path) -> None:
        record = receipt["shards"][0]
        shard = directory / record["filename"]
        payload = torch.load(shard, map_location="cpu", weights_only=True)
        mutate(payload)
        common.serialization.atomic_torch_save(payload, shard)
        size_bytes, stat_identity = owner._file_stat_identity(shard)
        record.update(
            tensor_bytes=owner._tensor_bytes(payload),
            size_bytes=size_bytes,
            stat_identity=stat_identity,
            sha256=common.serialization.file_sha256(shard),
        )
        receipt["total_size_bytes"] = sum(item["size_bytes"] for item in receipt["shards"])
        receipt["shard_inventory_digest"] = common.serialization.canonical_json_sha256(receipt["shards"])

    _rewrite_receipt(package, refresh)


def _reorder_dynamic_fields(payload: dict[str, Any]) -> None:
    order = payload["cases"][0]["field_order"]
    order["dynamic"] = list(reversed(order["dynamic"]))


def _swap_case_values(key: str) -> Callable[[dict[str, Any]], None]:
    """Bind the payload value of one case to the neighbouring case's evidence."""

    def swap(payload: dict[str, Any]) -> None:
        first, second = payload["cases"][:2]
        first[key], second[key] = second[key], first[key]

    return swap


def _bind_to_another_dataset(payload: dict[str, Any]) -> None:
    payload["dataset_digest"] = "0" * 64


@pytest.mark.parametrize(
    "corrupt",
    [_reorder_dynamic_fields, _swap_case_values("schedule_nodes"), _swap_case_values("case_record"), _bind_to_another_dataset],
    ids=["field_order", "schedule_binding", "case_record_binding", "dataset_digest"],
)
def test_hash_consistent_shard_with_wrong_case_semantics_is_rejected(
    transient_package: dict[str, Any], corrupt: Callable[[dict[str, Any]], None]
) -> None:
    """Refuse a shard whose bytes match its refreshed evidence but whose case payload contradicts the Dataset index.

    An unchanged rewrite is admitted first, so the failure after corruption comes from the semantic case checks
    and not from stale size, stat or digest evidence.
    """
    dataset_id, root = transient_package["train_dataset"], transient_package["root"]

    def reopen() -> None:
        owner.load_transient_shard_receipt(dataset_id, storage_root=root, validation_depth="full")
        owner.load_transient_shard_payload(dataset_id, 0, storage_root=root)

    _republish_shard(transient_package, lambda _payload: None)
    reopen()

    _republish_shard(transient_package, corrupt)
    with pytest.raises(owner.TransientShardContractError):
        owner.load_transient_shard_receipt(dataset_id, storage_root=root, validation_depth="full")
    with pytest.raises(owner.TransientShardContractError):
        owner.load_transient_shard_payload(dataset_id, 0, storage_root=root)


def test_receipt_refreshed_after_a_state_swap_under_an_unchanged_manifest_is_refused_at_evidence_depth(transient_package: dict[str, Any]) -> None:
    """Evidence depth skips shard rehashing only; the receipt must still be the one whose bytes the manifest binds.

    Shard 0 is republished with the states of its first two cases swapped and a receipt refreshed like the producer,
    then the manifest is restored: the receipt is self-consistent, but neither the receipt loader nor a shard load with
    that receipt supplied by the caller may admit it.
    """
    dataset_id, root = transient_package["train_dataset"], transient_package["root"]
    receipt_path = owner.transient_shard_directory(dataset_id, storage_root=root) / owner.TRANSIENT_PT_RECEIPT_FILENAME
    manifest_path = receipt_path.parent.parent / common.paths.DATASET_MANIFEST_FILENAME
    bound_manifest = manifest_path.read_bytes()
    _republish_shard(transient_package, _swap_case_values("states"))
    swapped = json.loads(receipt_path.read_text(encoding="utf-8"))
    common.serialization.atomic_write_bytes(manifest_path, bound_manifest)
    with pytest.raises(owner.TransientShardContractError, match="not the receipt its Dataset manifest binds"):
        owner.load_transient_shard_receipt(dataset_id, storage_root=root, validation_depth="evidence")
    with pytest.raises(owner.TransientShardContractError, match="not the receipt its Dataset manifest binds"):
        owner.load_transient_shard_payload(dataset_id, 0, storage_root=root, receipt=swapped)


def test_receipt_replaced_by_a_fifo_is_refused_before_it_is_opened(transient_package: dict[str, Any]) -> None:
    """A FIFO in place of the receipt is refused like a missing receipt at full depth, where the manifest hashes it, and at evidence depth.

    A watchdog opens the FIFO's write end whenever a reader waits on it, so a reader that opens the FIFO fails the test
    instead of blocking it.
    """
    if not hasattr(os, "mkfifo"):
        pytest.skip("This platform cannot create a FIFO.")
    dataset_id, root = transient_package["train_dataset"], transient_package["root"]
    receipt_path = owner.transient_shard_directory(dataset_id, storage_root=root) / owner.TRANSIENT_PT_RECEIPT_FILENAME
    receipt_path.unlink()
    os.mkfifo(receipt_path)
    done = threading.Event()

    def release_waiting_readers() -> None:
        while not done.wait(0.05):
            with contextlib.suppress(OSError):
                os.close(os.open(receipt_path, os.O_WRONLY | os.O_NONBLOCK))

    watchdog = threading.Thread(target=release_waiting_readers, daemon=True)
    watchdog.start()
    try:
        with pytest.raises(FileNotFoundError, match="receipt is missing or unsafe"):
            owner.load_transient_shard_receipt(dataset_id, storage_root=root, validation_depth="full")
        with pytest.raises(FileNotFoundError, match="receipt is missing or unsafe"):
            owner.load_transient_shard_receipt(dataset_id, storage_root=root, validation_depth="evidence")
    finally:
        done.set()
        watchdog.join()


def _republish_index(package: dict[str, Any], edit: Callable[[list[dict[str, Any]]], None]) -> None:
    """Edit the case records, then refresh the index digest, the receipt's case-index evidence and both manifest digests."""
    index_path = _index_path(package)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    edit(index["cases"])
    index["index_digest"] = common.serialization.canonical_json_sha256(trajectory._index_digest_payload(index))
    common.serialization.atomic_write_json(index_path, index)
    size_bytes, stat_identity = owner._file_stat_identity(index_path)
    index_sha256 = common.serialization.file_sha256(index_path)
    _rewrite_receipt(
        package,
        lambda receipt, _directory: receipt.update(
            canonical_payload_sha256=index_sha256, canonical_payload_size_bytes=size_bytes, canonical_payload_stat_identity=stat_identity
        ),
    )
    manifest_path = index_path.parent / common.paths.DATASET_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    common.serialization.atomic_write_json(manifest_path, {**manifest, "payload_sha256": index_sha256})


def _swap_sources(cases: list[dict[str, Any]]) -> None:
    """Swap the Source records of the first two cases; each keeps its package case ID."""
    first, second = cases[:2]
    cases[:2] = [{**second, "package_case_id": first["package_case_id"]}, {**first, "package_case_id": second["package_case_id"]}]


def _locate_another_case(cases: list[dict[str, Any]]) -> None:
    """Point the first case's storage-relative locator at the second case's Source; its ID, provenance and index digest stay."""
    cases[0]["source_relative_path"] = cases[1]["source_relative_path"]


@pytest.mark.parametrize(
    ("edit", "open_view"),
    [(_swap_sources, factory.create_hdf5_source_dataset), (_locate_another_case, factory.create_dataset)],
    ids=["swapped_sources", "locator_of_another_case"],
)
def test_republished_case_index_naming_other_sources_than_the_manifest_is_refused(
    transient_package: dict[str, Any], edit: Callable[[list[dict[str, Any]]], None], open_view: Callable[[factory.DatasetRequest], object]
) -> None:
    """A public Dataset factory refuses a case index whose cases name other Sources than the manifest under their own IDs.

    The index is republished with refreshed digests like a publication. Swapped Sources still match their own hashes, so
    the source-backed factory reads them; a locator of another case leaves index digest and provenance unchanged, and
    the PT-shard factory never opens it. Only the binding of each case's Source provenance and locator refuses them.
    """
    _republish_index(transient_package, edit)
    request = factory.DatasetRequest(
        dataset_id=transient_package["train_dataset"],
        dataset_view="transient_drying",
        transient_sampling=TransientSamplingSpec(mode="one_step_transition"),
        storage_root=transient_package["root"],
        time_steps_h=(1.0,),
    )
    with pytest.raises(ValueError, match="case index Source provenance disagrees"):
        open_view(request)


def _swapped_nodes(nodes: np.ndarray) -> np.ndarray:
    return nodes[[0, 2, 1, *range(3, nodes.shape[0])]]


def _nodes_short_of_the_exact_stop(nodes: np.ndarray) -> np.ndarray:
    """Keep the nodes up to the last regular state at 2 h, so the exact stop at 2.5 h is no longer covered."""
    return nodes[nodes[:, 0] <= 2.0]


@pytest.mark.parametrize("edit", [_swapped_nodes, _nodes_short_of_the_exact_stop], ids=["swapped_schedule_nodes", "schedule_short_of_the_exact_stop"])
def test_first_load_of_a_shard_whose_index_binds_unordered_or_short_schedule_nodes_is_refused(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, edit: Callable[[np.ndarray], np.ndarray]
) -> None:
    """No public load returns a shard case before the reader's own rule admitted it in this process.

    Shard 0 is admitted first, then republished with edited nodes in its first case under a case index that binds their
    digest, as a crafted index would: only the node order and the coverage of every stored time and the exact stop can
    refuse them, on the first load of the new bytes and at full receipt admission.
    """
    dataset_id, root = transient_package["train_dataset"], transient_package["root"]
    index = trajectory.load_transient_case_index(_index_path(transient_package))
    owner.load_transient_shard_payload(dataset_id, 0, storage_root=root)

    def craft(payload: dict[str, Any]) -> None:
        case = payload["cases"][0]
        nodes = edit(case["schedule_nodes"].numpy())
        case["schedule_nodes"] = torch.from_numpy(nodes)
        case["case_record"] = {**case["case_record"], "inlet_schedule_sha256": trajectory.inlet_schedule_sha256(nodes)}
        index["cases"][case["case_index"]] = dict(case["case_record"])

    _republish_shard(transient_package, craft)
    monkeypatch.setattr(owner.trajectory, "load_transient_case_index", lambda _path: index)
    with pytest.raises(owner.TransientShardContractError, match="stored-case contract"):
        owner.load_transient_shard_payload(dataset_id, 0, storage_root=root)
    with pytest.raises(owner.TransientShardContractError, match="stored-case contract"):
        owner.load_transient_shard_receipt(dataset_id, storage_root=root, validation_depth="full")


def test_a_process_scans_the_values_of_admitted_shard_bytes_once(transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated load of the same admitted shard bytes skips the value scan; a forked child starts without admissions."""
    dataset_id, root = transient_package["train_dataset"], transient_package["root"]
    scanned: list[str] = []
    build = owner.stored_case_from_shard

    def counted(case_payload: Mapping[str, Any], *, spatial_stride: int = 1) -> StoredTransientCase:
        scanned.append(str(case_payload["case_record"]["package_case_id"]))
        return build(case_payload, spatial_stride=spatial_stride)

    monkeypatch.setattr(owner, "stored_case_from_shard", counted)
    case_ids = owner.load_transient_shard_payload(dataset_id, 0, storage_root=root)["case_ids"]
    assert scanned == case_ids
    owner.load_transient_shard_payload(dataset_id, 0, storage_root=root)
    assert scanned == case_ids
    child = os.fork()
    if child == 0:
        os._exit(len(owner._ADMITTED_SHARDS))
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0


def _index_path(package: dict[str, Any]) -> Path:
    datasets_root = common.paths.get_datasets_root(storage_root=package["root"])
    return common.paths.resolve_dataset_path("transient_drying", package["train_dataset"], dataset_root=datasets_root)


def test_published_shards_hold_every_stored_case_of_their_sources(transient_package: dict[str, Any]) -> None:
    """Every regular state, its time, the schedule nodes, T_amb and the exact stop of each Source survive in the shards."""
    root, dataset_id = transient_package["root"], transient_package["train_dataset"]
    index = trajectory.load_transient_case_index(_index_path(transient_package))
    receipt = owner.load_transient_shard_receipt(dataset_id, storage_root=root)
    payloads = {
        case["case_record"]["package_case_id"]: case
        for shard_index in range(receipt["shard_count"])
        for case in owner.load_transient_shard_payload(dataset_id, shard_index, storage_root=root)["cases"]
    }
    for case_index, case in enumerate(index["cases"]):
        assert_same_stored_case(owner.stored_case_from_shard(payloads[case["package_case_id"]]), read_source_case(root, index, case_index))
    first = transient_package["expected_case"]
    # The Generation schedule holds the startup-ramp node between its hourly knots; the exact stop follows the regular clock.
    assert np.any(first.schedule.times_h % 1.0 != 0.0)
    assert first.exact_stop_time is not None
    assert first.exact_stop_time > first.state_time[-1]
    ny, nx = first.states.shape[2:]
    stride = next(value for value in range(2, min(ny, nx)) if (ny - 1) % value == 0 == (nx - 1) % value)
    assert_same_stored_case(
        owner.stored_case_from_shard(payloads[first.package_case_id], spatial_stride=stride),
        read_source_case(root, index, 0, spatial_stride=stride),
    )


def test_shard_and_receipt_of_another_schema_name_republication(transient_package: dict[str, Any]) -> None:
    """A shard or receipt written under an earlier schema is refused with the instruction to republish the Dataset."""
    dataset_id, root = transient_package["train_dataset"], transient_package["root"]
    _republish_shard(transient_package, lambda payload: payload.update(schema_kind="transient_dataset_pt_shard_payload"))
    with pytest.raises(owner.TransientShardContractError, match="republish the Dataset"):
        owner.load_transient_shard_payload(dataset_id, 0, storage_root=root)
    _rewrite_receipt(transient_package, lambda receipt, _directory: receipt.update(schema_kind="transient_dataset_pt_shard_receipt"))
    with pytest.raises(owner.TransientShardContractError, match="republish the Dataset"):
        owner.load_transient_shard_receipt(dataset_id, storage_root=root, validation_depth="evidence")


def test_case_index_of_another_schema_names_republication(transient_package: dict[str, Any], tmp_path: Path) -> None:
    """A published transition index of the earlier schema is refused with the instruction to republish the Dataset."""
    payload = json.loads(_index_path(transient_package).read_text(encoding="utf-8"))
    payload["schema_kind"] = "dataset_transient_transition_index"
    old = tmp_path / "dataset.json"
    old.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(trajectory.TransientDataContractError, match="republish the Dataset"):
        trajectory.load_transient_case_index(old)


def _contract_before_the_completion_semantics(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], str]:
    """Return the transient contract payload without its completion semantics and its digest, as a pre-D1 Dataset records them."""
    earlier = {name: value for name, value in transient_contract.transient_contract_payload().items() if name != "completion"}
    with monkeypatch.context() as patch:
        patch.setattr(transient_contract, "transient_contract_payload", lambda: earlier)
        return earlier, transient_contract.transient_contract_digest()


def test_case_index_of_the_contract_before_the_completion_semantics_names_republication(
    transient_package: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A self-consistent index published under the contract without its completion semantics is refused with the instruction to republish."""
    payload = json.loads(_index_path(transient_package).read_text(encoding="utf-8"))
    payload["contract"], payload["contract_digest"] = _contract_before_the_completion_semantics(monkeypatch)
    payload["index_digest"] = common.serialization.canonical_json_sha256(trajectory._index_digest_payload(payload))
    old = tmp_path / "dataset.json"
    old.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(trajectory.TransientDataContractError, match="republish the Dataset"):
        trajectory.load_transient_case_index(old)


def test_manifest_of_the_contract_before_the_completion_semantics_names_republication(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient manifest whose channel contract digest predates the completion semantics is refused with the instruction to republish."""
    index_path = _index_path(transient_package)
    manifest = json.loads((index_path.parent / common.paths.DATASET_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    _earlier, manifest["channel_contract_digest"] = _contract_before_the_completion_semantics(monkeypatch)
    with pytest.raises(ValueError, match="republish the Dataset from its admitted Sources"):
        package_manifest.validate_manifest_content(
            manifest, task="transient_drying", dataset_id=transient_package["train_dataset"], payload_path=index_path, validate_payload_hash=False
        )


def _replace(handle: h5py.File, name: str, values: Any) -> None:
    """Replace one HDF5 dataset by new values of any shape and keep its attributes."""
    attributes = dict(handle[name].attrs)
    del handle[name]
    dataset = handle.create_dataset(name, data=values)
    for key, value in attributes.items():
        dataset.attrs[key] = value


def _quarter_hour_clock(last_h: float, stop_h: float) -> Callable[[h5py.File], None]:
    """Store the case every 0.25 h up to ``last_h`` on the configured quarter-hour axis and stop it at ``stop_h``.

    The hourly schedule knots and the ramp node stay.
    """

    def edit(handle: h5py.File) -> None:
        hours = np.arange(round(last_h / 0.25) + 1, dtype=np.float64) * 0.25
        hourly = np.asarray(handle["transient/fields"], dtype=np.float32)  # states at 0, 1 and 2 h before the exact stop
        lower = np.floor(hours).astype(int)
        weight = (hours - lower)[:, None, None, None]
        _replace(handle, "transient/fields", ((1.0 - weight) * hourly[lower] + weight * hourly[np.minimum(lower + 1, 2)]).astype(np.float32))
        _replace(handle, "time", hours)
        trajectory.require_hdf5_dataset(handle, "exact_stop/time")[...] = stop_h
        scientific = json.loads(trajectory.require_hdf5_dataset(handle, "provenance/scientific_config_json")[()])
        stop = float(scientific["time"]["stop"])
        scientific["time"] = {**scientific["time"], "interval": 0.25, "regular_times": (np.arange(round(stop / 0.25) + 1) * 0.25).tolist()}
        _replace(handle, "provenance/scientific_config_json", json.dumps(scientific))
        handle.attrs["scientific_config_digest"] = generation.cases.config.compute_scientific_config_digest(scientific)

    return edit


def _single_regular_state(handle: h5py.File) -> None:
    """Keep only the regular state at 0 h and stop the case at 0.5 h, between the first two times of its hourly clock."""
    _replace(handle, "transient/fields", np.asarray(handle["transient/fields"])[:1])
    _replace(handle, "time", np.zeros(1))
    trajectory.require_hdf5_dataset(handle, "exact_stop/time")[...] = 0.5


def _swap_schedule_nodes(handle: h5py.File) -> None:
    nodes = np.asarray(handle["schedule/values"])
    nodes[[1, 2]] = nodes[[2, 1]]
    trajectory.require_hdf5_dataset(handle, "schedule/values")[...] = nodes


def _truncate_schedule(handle: h5py.File) -> None:
    nodes = np.asarray(handle["schedule/values"])
    _replace(handle, "schedule/values", nodes[nodes[:, 0] <= 1.0])


def _irregular_clock(handle: h5py.File) -> None:
    time = np.asarray(handle["time"])
    time[1] += 0.01
    trajectory.require_hdf5_dataset(handle, "time")[...] = time


def _rewritten_source(package: dict[str, Any], tmp_path: Path, edit: Callable[[h5py.File], None]) -> trajectory.TransientSourceCase:
    """Copy the package's first Source outside its result folder, edit it and admit it by its new bytes."""
    case = trajectory.load_transient_case_index(_index_path(package))["cases"][0]
    path = tmp_path / "source" / "case.h5"
    path.parent.mkdir()
    shutil.copyfile(package["root"] / case["source_relative_path"], path)
    with h5py.File(path, "r+") as handle:
        edit(handle)
    return trajectory.TransientSourceCase(
        path=path,
        package_case_id=case["package_case_id"],
        source_batch_id=case["source_batch_id"],
        expected_sha256=common.serialization.file_sha256(path),
        expected_case_input_id=case["case_input_id"],
        expected_simulation_case_id=case["simulation_case_id"],
        material_family=case["material_family"],
    )


def _publish_and_read_back(package: dict[str, Any], tmp_path: Path, edit: Callable[[h5py.File], None]) -> tuple[dict[str, Any], StoredTransientCase]:
    """Publish one rewritten Source like the Dataset builder and require its shard to hold the case read from the Source.

    The case index is written as the payload, then the public shard writer loads it through index admission, packs the
    shards and admits them in full; the staged manifest carries only the fields that bind the shards. Returns the loaded
    case record and the stored case read from the Source.
    """
    source = _rewritten_source(package, tmp_path, edit)
    index = trajectory.build_transient_case_index([source], dataset_name="staged", dataset_id="staged", source_root=tmp_path)
    directory = tmp_path / "dataset"
    directory.mkdir()
    index_path = directory / common.paths.get_dataset_payload_filename("transient_drying")
    index_path.write_text(json.dumps(index), encoding="utf-8")
    manifest = {
        "dataset_id": index["dataset_id"],
        "dataset_digest": "1" * 64,
        "registered_task_id": index["dataset_view"],
        "channel_contract_digest": index["contract_digest"],
        "case_count": index["case_count"],
        "regular_state_count": index["regular_state_count"],
        "source_case_identities": [
            {
                "package_case_id": case["package_case_id"],
                "source": {source_key: case[key] for key, source_key in package_manifest._INDEX_SOURCE_KEYS.items()},
            }
            for case in index["cases"]
        ],
        "payload_sha256": common.serialization.file_sha256(index_path),
    }
    owner.write_transient_shards(directory, manifest, storage_root=tmp_path)
    (case,) = trajectory.load_transient_case_index(index_path)["cases"]
    with h5py.File(source.path, "r") as handle:
        stored = trajectory.read_stored_transient_case(
            handle, source.path, case, expected_regular_horizon=index["configured_regular_horizon"]["value"]
        )
    shard = torch.load(directory / owner.TRANSIENT_PT_SHARD_DIRECTORY / "shard_00000.pt", map_location="cpu", weights_only=True)
    assert_same_stored_case(owner.stored_case_from_shard(shard["cases"][0]), stored)
    return case, stored


def test_quarter_hour_source_with_an_off_grid_tail_publishes_and_reads_back(transient_package: dict[str, Any], tmp_path: Path) -> None:
    """A Source stored every 0.25 h on hourly knots that stops at 2.4 h, after its regular state at 2.25 h, is published and read back."""
    case, stored = _publish_and_read_back(transient_package, tmp_path, _quarter_hour_clock(2.25, 2.4))
    assert (case["stored_state_count"], case["stored_interval_h"], case["irregular_stop_time"]) == (10, 0.25, 2.4)
    np.testing.assert_array_equal(stored.state_time, np.arange(10) * 0.25)
    # The fixture's ramp node lies at 0.25 h; these stored times lie strictly between schedule nodes.
    assert not np.isin([0.75, 1.25, 1.5, 1.75], stored.schedule.times_h).any()


def test_single_regular_state_with_an_exact_stop_publishes_and_reads_back(transient_package: dict[str, Any], tmp_path: Path) -> None:
    """A Source whose only regular state at 0 h is followed by an exact stop at 0.5 h is published and read back."""
    case, stored = _publish_and_read_back(transient_package, tmp_path, _single_regular_state)
    assert (case["stored_state_count"], case["irregular_stop_time"], stored.exact_stop_time) == (1, 0.5, 0.5)
    np.testing.assert_array_equal(stored.state_time, [0.0])


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (_swap_schedule_nodes, "inlet-schedule nodes"),
        (_truncate_schedule, "inlet-schedule nodes"),
        (_irregular_clock, "regular"),
        (_quarter_hour_clock(2.0, 2.5), "exact-stop time"),
    ],
    ids=["swapped_schedule_nodes", "schedule_short_of_the_clock", "irregular_clock", "exact_stop_on_the_regular_grid"],
)
def test_source_with_invalid_schedule_clock_or_exact_stop_is_refused(
    transient_package: dict[str, Any], tmp_path: Path, edit: Callable[[h5py.File], None], match: str
) -> None:
    """Index construction refuses unordered or short schedule nodes, an irregular clock, and an exact stop on the regular grid.

    The grid case stops at 2.5 h after its last regular state at 2 h, so the regular states at 2.25 and 2.5 h are missing.
    """
    source = _rewritten_source(transient_package, tmp_path, edit)
    with pytest.raises(trajectory.TransientDataContractError, match=match):
        trajectory.build_transient_case_index([source], dataset_name="refused", dataset_id="refused", source_root=tmp_path)


def _earlier_global_layout(handle: h5py.File) -> None:
    """Store the global series as the earlier one-way template exported it: the eleven fields without M_v_in and M_v_out."""
    names, units = generation.contracts.profiles.GLOBAL_FIELD_NAMES, generation.contracts.profiles.GLOBAL_FIELD_UNITS
    kept = [index for index, name in enumerate(names) if name not in {"M_v_in", "M_v_out"}]
    _replace(handle, "global/values", np.asarray(handle["global/values"])[:, kept])
    handle["global/values"].attrs.update(field_names=json.dumps([names[index] for index in kept]), units=json.dumps([units[index] for index in kept]))


def test_source_with_the_earlier_global_layout_is_refused_by_name_at_every_global_reader(transient_package: dict[str, Any], tmp_path: Path) -> None:
    """
    Refuse a Source whose global series lacks M_v_in and M_v_out by name at every reader of that series.

    Publication readback, the Dataset Source interpreter and the component-check loader each read the rewritten bytes
    as they would read an admitted earlier Source; every refusal lists the stored fields and the expected ones, which
    end in the two missing fields.
    """
    source = _rewritten_source(transient_package, tmp_path, _earlier_global_layout)
    readers = (
        lambda: generation.publication.storage.validate_case_hdf5(source.path, expected_profile="transient_drying"),
        lambda: generated_batch._interpret_transient_case(
            cast("Any", SimpleNamespace(case_id=source.package_case_id)),
            task=domain.tasks.registry.get_task("transient_drying"),
            hdf5_path=source.path,
            profile_name="transient_drying",
            metadata={},
            source={},
            timing={},
        ),
        lambda: component_sources._read_source_balances(
            source.path, expected_sha256=source.expected_sha256, admitted_stat=component_sources._file_stat(source.path)
        ),
    )
    for read in readers:
        with pytest.raises(ValueError, match=r"'phi_out_mean'[)\]].*'phi_out_mean', 'M_v_in', 'M_v_out'[)\]]"):
            read()


def test_case_index_with_an_exact_stop_on_the_regular_grid_is_refused(transient_package: dict[str, Any], tmp_path: Path) -> None:
    """A digest-consistent index whose exact stop lies on the next time of the stored clock is refused: that time is a regular state."""
    payload = json.loads(_index_path(transient_package).read_text(encoding="utf-8"))
    case = payload["cases"][0]
    next_grid_time = case["stored_state_count"] * case["stored_interval_h"]
    case.update(irregular_stop_time=next_grid_time, t_stop_exact=next_grid_time)
    payload["index_digest"] = common.serialization.canonical_json_sha256(trajectory._index_digest_payload(payload))
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(trajectory.TransientDataContractError, match="inconsistent with their stored clock"):
        trajectory.load_transient_case_index(path)
