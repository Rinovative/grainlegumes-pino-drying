"""Protect the transient case index and PT shards from their Sources to their readers.

Responsibilities:
  - Refuse a receipt the manifest does not bind and a shard whose bytes the receipt does not bind, and hash a shard only
    when its size or modification time left the receipt
  - Refuse, through the public Dataset factory, a republished case index that locates another Source than the manifest
  - Check that the published shards hold every stored case of their Sources, also in a stored and in a cut-out strided view
  - Refuse a receipt of another schema and an index or manifest of another transient contract with the instruction to republish
  - Publish and read back a Source whose exact stop follows a single regular state or a quarter-hour tail off the hourly knots
  - Refuse to publish a Source with a short schedule or an irregular clock
  - Refuse a Source without the global series M_v_in and M_v_out by name at every reader of its global series

Design principles:
  - Changed bytes keep the size of the original where a size check alone could catch them
  - Rewritten Sources pass the same index builder and shard writer as the Dataset builder uses

This module does NOT:
  - fit scalers or train models, and builds Sources only through the shared compact transient package fixture
"""

from __future__ import annotations

import json
import os
import shutil
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import h5py
import numpy as np
import pytest
import torch
from support.transient_package import assert_same_stored_case, read_source_case

from src import common, domain, generation
from src.analysis.component_checks import component_checks_sources as component_sources
from src.datasets.contracts import dataset_contracts_grid as grid_contract
from src.datasets.contracts.dataset_contracts_transient import TransientSamplingSpec
from src.datasets.packages import dataset_packages_generated_batch as generated_batch
from src.datasets.packages import dataset_packages_manifest as package_manifest
from src.datasets.packages import dataset_packages_trajectory as trajectory
from src.datasets.packages import dataset_packages_transient_shards as owner
from src.datasets.runtime import dataset_runtime_factory as factory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from src.datasets.contracts.dataset_contracts_transient import StoredTransientCase


def _index_path(package: dict[str, Any]) -> Path:
    datasets_root = common.paths.get_datasets_root(storage_root=package["root"])
    return common.paths.resolve_dataset_path("transient_drying", package["train_dataset"], dataset_root=datasets_root)


def _update_manifest(package: dict[str, Any], **fields: Any) -> None:
    path = _index_path(package).with_name(common.paths.DATASET_MANIFEST_FILENAME)
    common.serialization.atomic_write_json(path, {**json.loads(path.read_text(encoding="utf-8")), **fields})


def test_receipt_the_manifest_does_not_bind_is_refused(transient_package: dict[str, Any]) -> None:
    """A changed receipt is refused; once the manifest binds a receipt of another schema, the refusal says to republish."""
    dataset_id, root = transient_package["train_dataset"], transient_package["root"]
    path = owner.transient_shard_directory(dataset_id, storage_root=root) / owner.TRANSIENT_PT_RECEIPT_FILENAME
    receipt = json.loads(path.read_text(encoding="utf-8"))
    common.serialization.atomic_write_json(path, {**receipt, "schema_kind": "transient_dataset_pt_shard_receipt"})
    with pytest.raises(owner.TransientShardContractError, match="not the receipt its Dataset manifest binds"):
        owner.load_transient_shard_receipt(dataset_id, storage_root=root)
    _update_manifest(transient_package, derived_payload_sha256=common.serialization.file_sha256(path))
    with pytest.raises(owner.TransientShardContractError, match="republish the Dataset"):
        owner.load_transient_shard_receipt(dataset_id, storage_root=root)


def test_a_shard_is_hashed_only_when_size_or_time_changed_and_refused_with_changed_bytes(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recorded size and time admit a shard unread; a touched shard passes by its bytes, and a write of the same size is refused."""
    dataset_id, root = transient_package["train_dataset"], transient_package["root"]
    path = owner.transient_shard_directory(dataset_id, storage_root=root) / "shard_00000.pt"
    receipt = owner.load_transient_shard_receipt(dataset_id, storage_root=root)
    hashed: list[Path] = []
    digest = common.serialization.file_sha256
    monkeypatch.setattr(common.serialization, "file_sha256", lambda file: (hashed.append(file), digest(file))[1])
    owner.load_transient_shard_payload(dataset_id, 0, storage_root=root, receipt=receipt)
    assert hashed == []
    os.utime(path)
    for _ in range(2):
        owner.load_transient_shard_payload(dataset_id, 0, storage_root=root, receipt=receipt)
    assert hashed == [path]
    raw = path.read_bytes()
    common.serialization.atomic_write_bytes(path, raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(owner.TransientShardContractError, match="changed after immutable publication"):
        owner.load_transient_shard_payload(dataset_id, 0, storage_root=root)


def test_republished_case_index_that_locates_another_source_is_refused(transient_package: dict[str, Any]) -> None:
    """
    The PT-shard factory never opens a Source, so only the manifest binding of each case's Source refuses a foreign locator.

    The index digest leaves the storage-relative locator out; the republication therefore refreshes only the manifest's payload digest.
    """
    index_path = _index_path(transient_package)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["cases"][0]["source_relative_path"] = index["cases"][1]["source_relative_path"]
    common.serialization.atomic_write_json(index_path, index)
    _update_manifest(transient_package, payload_sha256=common.serialization.file_sha256(index_path))
    request = factory.DatasetRequest(
        dataset_id=transient_package["train_dataset"],
        dataset_view="transient_drying",
        transient_sampling=TransientSamplingSpec(mode="one_step_transition"),
        storage_root=transient_package["root"],
        time_steps_h=(1.0,),
    )
    with pytest.raises(ValueError, match="case index Source provenance disagrees"):
        factory.create_dataset(request)


def test_published_shards_hold_every_stored_case_of_their_sources(transient_package: dict[str, Any]) -> None:
    """Every regular state, its time, the schedule nodes, T_amb and the exact stop of each Source survive in the shards."""
    root, dataset_id = transient_package["root"], transient_package["train_dataset"]
    index = trajectory.load_transient_case_index(_index_path(transient_package))
    receipt = owner.load_transient_shard_receipt(dataset_id, storage_root=root)
    payloads = {
        case["case_record"]["package_case_id"]: case
        for shard_index in range(len(receipt["shards"]))
        for case in owner.load_transient_shard_payload(dataset_id, shard_index, storage_root=root)["cases"]
    }
    for case_index, case in enumerate(index["cases"]):
        assert_same_stored_case(owner.stored_case_from_shard(payloads[case["package_case_id"]]), read_source_case(root, index, case_index))
    first = transient_package["expected_case"]
    # The Generation schedule holds the startup-ramp node between its hourly knots; the exact stop follows the regular clock.
    assert np.any(first.schedule.times_h % 1.0 != 0.0)
    assert first.exact_stop_time is not None
    assert index["cases"][0]["irregular_stop_time"] == first.exact_stop_time > first.state_time[-1]
    # The writer stores the views of this function: all four strides on the production grid, on 16 x 16 nodes only 5, while 3 is cut out.
    assert grid_contract.stored_view_shapes((251, 401)) == {2: (126, 201), 5: (51, 81), 10: (26, 41), 25: (11, 17)}
    payload = payloads[first.package_case_id]
    assert set(payload["views"]) == {5}
    for stride in (3, 5):
        assert_same_stored_case(owner.stored_case_from_shard(payload, spatial_stride=stride), read_source_case(root, index, 0, spatial_stride=stride))
    stored = [value for fields in (payload, *payload["views"].values()) for value in fields.values() if isinstance(value, torch.Tensor)]
    source = root / index["cases"][0]["source_relative_path"]
    assert owner._planned_case_tensor_bytes(source, index["cases"][0]) == sum(tensor.nbytes for tensor in stored)


def test_index_and_manifest_of_another_contract_name_republication(transient_package: dict[str, Any], tmp_path: Path) -> None:
    """An index and a manifest that record another transient contract digest are refused with the instruction to republish."""
    index_path = _index_path(transient_package)
    old = tmp_path / "dataset.json"
    old.write_text(json.dumps({**json.loads(index_path.read_text(encoding="utf-8")), "contract_digest": "0" * 64}), encoding="utf-8")
    with pytest.raises(trajectory.TransientDataContractError, match="republish the Dataset"):
        trajectory.load_transient_case_index(old)
    manifest = json.loads(index_path.with_name(common.paths.DATASET_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="republish the Dataset from its admitted Sources"):
        package_manifest.validate_manifest_content(
            {**manifest, "channel_contract_digest": "0" * 64},
            task="transient_drying",
            dataset_id=transient_package["train_dataset"],
            payload_path=index_path,
            validate_payload_hash=False,
        )


def _replace(handle: h5py.File, name: str, values: Any) -> None:
    """Replace one HDF5 dataset by new values of any shape and keep its attributes."""
    attributes = dict(handle[name].attrs)
    del handle[name]
    handle.create_dataset(name, data=values).attrs.update(attributes)


def _single_regular_state(handle: h5py.File) -> None:
    """Keep only the regular state at 0 h and stop the case at 0.5 h, between the first two times of its hourly clock."""
    _replace(handle, "transient/fields", np.asarray(handle["transient/fields"])[:1])
    _replace(handle, "time", np.zeros(1))
    trajectory.require_hdf5_dataset(handle, "exact_stop/time")[...] = 0.5


def _quarter_hour_tail(handle: h5py.File) -> None:
    """Store ten states every 0.25 h up to 2.25 h, a time off the hourly schedule knots, and stop the case at 2.4 h."""
    _replace(handle, "transient/fields", np.asarray(handle["transient/fields"])[np.arange(10) // 4])
    _replace(handle, "time", np.arange(10) * 0.25)
    trajectory.require_hdf5_dataset(handle, "exact_stop/time")[...] = 2.4
    science = json.loads(trajectory.require_hdf5_dataset(handle, "provenance/scientific_config_json")[()])
    science["time"]["interval"] = 0.25
    _replace(handle, "provenance/scientific_config_json", json.dumps(science))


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
    """Index and pack one rewritten Source like the Dataset builder and require its shard to hold the case read from the Source."""
    source = _rewritten_source(package, tmp_path, edit)
    index = trajectory.build_transient_case_index([source], dataset_name="staged", dataset_id="staged", source_root=tmp_path)
    owner.write_transient_shards(tmp_path, index, storage_root=tmp_path)
    stored = read_source_case(tmp_path, index, 0)
    shard = torch.load(tmp_path / owner.TRANSIENT_PT_SHARD_DIRECTORY / "shard_00000.pt", map_location="cpu", weights_only=True)
    assert_same_stored_case(owner.stored_case_from_shard(shard["cases"][0]), stored)
    return index["cases"][0], stored


@pytest.mark.parametrize(("edit", "hours", "stop"), [(_single_regular_state, [0.0], 0.5), (_quarter_hour_tail, [n / 4 for n in range(10)], 2.4)])
def test_source_with_an_exact_stop_between_its_output_times_publishes_and_reads_back(
    transient_package: dict[str, Any], tmp_path: Path, edit: Callable[[h5py.File], None], hours: list[float], stop: float
) -> None:
    """A Source whose exact stop follows its only regular state, or a last state between the hourly knots, keeps its times and marks the stop."""
    case, stored = _publish_and_read_back(transient_package, tmp_path, edit)
    assert (case["stored_state_count"], case["irregular_stop_time"], stored.exact_stop_time) == (len(hours), stop, stop)
    np.testing.assert_array_equal(stored.state_time, hours)


@pytest.mark.parametrize(
    ("edit", "match"),
    [(_truncate_schedule, "stored-case contract"), (_irregular_clock, "not one regular clock")],
    ids=["schedule_short_of_the_clock", "irregular_clock"],
)
def test_source_with_an_invalid_schedule_or_clock_is_not_published(
    transient_package: dict[str, Any], tmp_path: Path, edit: Callable[[h5py.File], None], match: str
) -> None:
    """A schedule short of the stored clock and an irregular clock are refused before a shard of the Source is written."""
    with pytest.raises(trajectory.TransientDataContractError, match=match):
        _publish_and_read_back(transient_package, tmp_path, edit)
    assert not list(tmp_path.glob(f"{owner.TRANSIENT_PT_SHARD_DIRECTORY}/*"))


def _global_series_without_vapour_masses(handle: h5py.File) -> None:
    """Store the global series without M_v_in and M_v_out."""
    names, units = generation.contracts.profiles.GLOBAL_FIELD_NAMES, generation.contracts.profiles.GLOBAL_FIELD_UNITS
    kept = [index for index, name in enumerate(names) if name not in {"M_v_in", "M_v_out"}]
    _replace(handle, "global/values", np.asarray(handle["global/values"])[:, kept])
    handle["global/values"].attrs.update(field_names=json.dumps([names[index] for index in kept]), units=json.dumps([units[index] for index in kept]))


def test_source_without_the_vapour_masses_is_refused_by_name_at_every_global_reader(transient_package: dict[str, Any], tmp_path: Path) -> None:
    """The Dataset Source interpreter and the component-check loader list the stored and the expected fields."""
    source = _rewritten_source(transient_package, tmp_path, _global_series_without_vapour_masses)
    readers = (
        lambda: generated_batch._interpret_transient_case(
            cast("Any", SimpleNamespace(case_id=source.package_case_id)),
            task=domain.tasks.registry.get_task("transient_drying"),
            hdf5_path=source.path,
            profile_name="transient_drying",
            metadata={},
            source={},
            timing={},
        ),
        lambda: component_sources._read_source_balances(source.path),
    )
    for read in readers:
        with pytest.raises(ValueError, match=r"'phi_out_mean'[)\]].*'phi_out_mean', 'M_v_in', 'M_v_out'[)\]]"):
            read()
