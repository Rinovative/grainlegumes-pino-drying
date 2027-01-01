"""Hold both Dataset views to one publication, admission, split and scaling contract.

Responsibilities:
  - Check that the folder is complete before its publishing rename and that an interrupted publication leaves neither a
    Dataset folder nor staging residue, for either view
  - Check that training refuses a Dataset without Train cases, and that a Source HDF5 changed after admission, a
    manifest with corrupted identity or changed payload bytes is refused, with one exception type and message for both views
  - Check the count fields each view's manifest states, and that a lost Dataset is published again with the same bytes
  - Check that reuse of a transient Dataset admits every published shard and refuses a damaged one without rebuilding
  - Check that both training runtimes replay a saved split only under the same partition and manifest digest, and reuse
    the Train-only scaling cache only under its exact identity and recorded model digest, refusing a misplaced entry

Design principles:
  - Fake-solver Sources exercise the real admission, staging and publication chain of each view
  - Each Source is solved once per session; every test publishes into and tampers with its own storage copy
  - Shared contracts are parametrized over the registered task instead of tested once per implementation

This module does NOT:
  - Judge physical validity of the fake-solver Sources or recompute scaling statistics
  - Test Dataset-plan orchestration or split recipes, which have their own tests
"""

from __future__ import annotations

import json
import shutil
import stat
from pathlib import Path
from typing import Any

import pytest
import torch
from support.generation_fixtures import copy_fake_source
from support.scaling import tensorizer_spec

from src import common, domain, generation
from src.datasets.contracts.dataset_contracts_transient import TransientSamplingSpec
from src.datasets.packages import dataset_packages_builder as builder
from src.datasets.packages import dataset_packages_manifest as manifests
from src.datasets.packages import dataset_packages_planning as planning
from src.datasets.packages import dataset_packages_selection as selection
from src.datasets.packages import dataset_packages_trajectory as trajectory
from src.datasets.packages import dataset_packages_transient_shards as shards
from src.datasets.preprocessing import dataset_preprocessing_splits as splits
from src.datasets.runtime import dataset_runtime_factory as factory
from src.datasets.runtime import dataset_runtime_training as steady_training
from src.datasets.runtime import dataset_runtime_transient as transient_runtime
from src.datasets.runtime import dataset_runtime_transient_training as transient_training

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("_dataset_producer_evidence")]

_MODEL_SHA256 = "a" * 64


def _transient_source(package: dict[str, Any]) -> dict[str, Any]:
    """Select one Train, the validation and one test case of the package's Source, which holds Train, Train, validation, test, test."""
    selectors = [package["source_selectors"][index] for index in (0, 2, 3)]
    return {"task": "transient_drying", "storage": package["root"], "selectors": selectors}


@pytest.fixture(params=["steady_flow", "transient_drying"])
def source(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Return a private storage root and one successful Train, validation and test Source case of one registered task."""
    if request.param == "transient_drying":
        return _transient_source(request.getfixturevalue("transient_package"))
    copied = copy_fake_source(request.getfixturevalue("steady_source_template"), tmp_path)
    monkeypatch.setenv("PROJECT_ROOT", str(copied.project))
    rows = generation.publication.catalog.list_campaign_cases("steady_flow", copied.source_name, storage_root=copied.storage)
    chosen = [next(row for row in rows if row["sampling_regime"] == regime) for regime in ("train", "validation", "test")]
    selectors = [{key: row[key] for key in selection.SOURCE_REFERENCE_ORDER} for row in chosen]
    return {"task": request.param, "storage": copied.storage, "selectors": selectors}


def _publish(source: dict[str, Any], *, role: str = "id") -> dict[str, Any]:
    """Publish the three cases as one Dataset whose single material has ``role``; an OOD material contributes only its test design."""
    request = {
        "schema_kind": selection.SELECTION_SCHEMA_KIND,
        "source_task": source["task"],
        "dataset_name": "publication",
        "dataset_view": source["task"],
        "selection": {"kind": "exact"},
        "source_cases": source["selectors"] if role == "id" else source["selectors"][-1:],
    }
    return builder.build_dataset_selection(request, storage_root=source["storage"], material_roles={"lentil": role})


def _open_training(
    source: dict[str, Any], dataset_id: str, *, saved_split: Any = None, model_sha256: str = _MODEL_SHA256, **kwargs: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Open the training loaders of the source's task and return the split payload and the scaling artifact."""
    if source["task"] == "steady_flow":
        *_, split, artifact = steady_training.create_dataloaders(
            train_dataset_id=dataset_id,
            material_ood_dataset_ids=(),
            train_subset=None,
            flow_reference="pressure",
            task=domain.tasks.registry.get_task("steady_flow"),
            model_sha256=model_sha256,
            storage_root=source["storage"],
            split_indices=saved_split,
            units_per_update=1,
            memory_batch=1,
            evaluation_batch_size=1,
            **kwargs,
        )
        return split, artifact
    loaders = transient_training.create_transient_training_loaders(
        train_dataset_id=dataset_id,
        material_ood_dataset_ids=(),
        train_subset=None,
        tensorizer=tensorizer_spec("normalized_current_time"),
        train_sampling=TransientSamplingSpec(mode="one_step_transition"),
        loader_settings=factory.LoaderSettings(),
        model_sha256=model_sha256,
        storage_root=str(source["storage"]),
        time_steps_h=(1.0,),
        saved_split=saved_split,
        units_per_update=1,
        memory_batch=1,
        **kwargs,
    )
    for loader in (loaders.train, loaders.evaluation):
        if isinstance(loader.dataset, transient_runtime.TransientPhysicalDataset):
            loader.dataset.close()
    return loaders.split, loaders.scaling_artifact


def _files(directory: Path) -> set[str]:
    """Return every regular file below ``directory`` as a relative path."""
    return {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}


def test_a_dataset_is_complete_before_its_rename_and_an_interruption_publishes_nothing(
    source: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The staged folder already holds the admitted manifest, the payload and every derived part; interrupted there, nothing of it remains."""
    storage = source["storage"]
    task_root = common.paths.get_datasets_root(storage_root=storage) / source["task"]
    state_root = common.paths.get_dataset_state_root(storage_root=storage)
    before = sorted(task_root.iterdir()) if task_root.exists() else []
    at_rename: list[set[str]] = []

    def interrupt(*_args: Any, **_kwargs: Any) -> None:  # the content reservation is the last step before the publishing rename
        (staged,) = state_root.glob(f"*.tmp/payload/{common.paths.DATASET_MANIFEST_FILENAME}")
        manifest = json.loads(staged.read_text(encoding="utf-8"))
        manifests.read_dataset_manifest(staged.parent, task=source["task"], dataset_id=manifest["dataset_id"])
        at_rename.append(_files(staged.parent))
        message = "interrupted before publication"
        raise RuntimeError(message)

    with monkeypatch.context() as patch:
        patch.setattr(common.identity_registry.IdentityRegistry, "reserve", interrupt)
        with pytest.raises(RuntimeError, match="interrupted before publication"):
            _publish(source)
    assert (sorted(task_root.iterdir()) if task_root.exists() else []) == before
    assert not list(state_root.glob("*.tmp"))

    assert at_rename == [_files(Path(_publish(source)["manifest_path"]).parent)]


def test_training_refuses_a_dataset_without_train_cases(source: dict[str, Any]) -> None:
    """An evaluation-only Dataset (every case OOD) publishes, but training on it is refused with one message."""
    dataset_id = _publish(source, role="ood")["dataset_id"]
    with pytest.raises(ValueError, match="has no fixed case partition with Train cases"):
        _open_training(source, dataset_id)


def test_source_changed_after_admission_is_refused_alike(source: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Change one admitted Source HDF5 before its payload is built: both views refuse with the same type and message."""
    admit = planning.prepare_dataset_selection

    def admit_then_change(request: dict[str, Any], **kwargs: Any) -> planning.PreparedPackage:
        prepared = admit(request, **kwargs)
        path = prepared.cases[0].hdf5_path
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
        with path.open("ab") as handle:
            handle.write(b"\0")
        return prepared

    monkeypatch.setattr(planning, "prepare_dataset_selection", admit_then_change)
    with pytest.raises(ValueError, match="Source HDF5 changed after Dataset admission") as refused:
        _publish(source)
    assert type(refused.value) is ValueError


def test_manifest_states_the_counts_of_its_view_and_binds_its_identity_and_payload(source: dict[str, Any]) -> None:
    """
    A steady manifest counts samples and no transitions, a transient one cases and stored regular states like its index.

    A content digest that no longer binds the identity is refused, as are changed bytes of the payload or, for the
    transient view, of its PT shard receipt.
    """
    published = _publish(source)
    transient = source["task"] == "transient_drying"
    path = Path(published["manifest_path"])

    def load() -> dict[str, Any]:
        return manifests.load_package_manifest(source["task"], published["dataset_id"], storage_root=source["storage"])

    manifest = load()
    counts = {key: manifest[key] for key in manifests.MANIFEST_COUNT_KEYS[source["task"]]}
    assert {key: published[key] for key in counts} == counts
    if transient:
        index = trajectory.load_transient_case_index(Path(published["payload_path"]))
        # Three fake-solver cases, each with regular states at 0, 1 and 2 h before its exact stop.
        assert counts == {"case_count": 3, "regular_state_count": 9} == {key: index[key] for key in counts}
    else:
        assert counts == {"sample_count": 3, "transition_count": 0}
    assert (manifest["derived_payload_sha256"] is not None) is transient

    original = path.read_bytes()
    path.chmod(path.stat().st_mode | stat.S_IWUSR)
    path.write_text(json.dumps({**manifest, "dataset_digest": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not bind exact identity"):
        load()
    path.write_bytes(original)
    receipt = path.parent / shards.TRANSIENT_PT_SHARD_DIRECTORY / shards.TRANSIENT_PT_RECEIPT_FILENAME
    target = receipt if transient else Path(published["payload_path"])
    target.chmod(target.stat().st_mode | stat.S_IWUSR)
    with target.open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="payload bytes disagree"):
        load()


def test_lost_dataset_is_published_again_with_the_same_bytes(source: dict[str, Any]) -> None:
    """
    After its folder is lost, the same request with the same code publishes the same payload, shards and manifest.

    Only the modification times of the new shard files, and with them the digest of their receipt, are new.
    """

    def evidence(published: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        path = Path(published["manifest_path"])
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.pop("derived_payload_sha256") is None:
            return manifest, {}
        receipt = json.loads((path.parent / shards.TRANSIENT_PT_SHARD_DIRECTORY / shards.TRANSIENT_PT_RECEIPT_FILENAME).read_text(encoding="utf-8"))
        for shard in receipt["shards"]:
            del shard["modified_ns"]
        return manifest, receipt

    published = _publish(source)
    first = evidence(published)
    shutil.rmtree(Path(published["manifest_path"]).parent)
    again = _publish(source)
    assert again["status"] == "complete"
    assert evidence(again) == first


def test_transient_reuse_admits_every_published_shard(transient_package: dict[str, Any]) -> None:
    """An intact transient Dataset is reused; after a shard is truncated, reuse is refused and nothing is rebuilt."""
    source = _transient_source(transient_package)
    published = _publish(source)
    assert _publish(source)["status"] == "reused"
    shard = Path(published["manifest_path"]).parent / shards.TRANSIENT_PT_SHARD_DIRECTORY / "shard_00000.pt"
    shard.chmod(shard.stat().st_mode | stat.S_IWUSR)
    truncated_size = shard.stat().st_size // 2
    with shard.open("r+b") as handle:
        handle.truncate(truncated_size)
    with pytest.raises(shards.TransientShardContractError, match="changed after immutable publication"):
        _publish(source)
    assert shard.stat().st_size == truncated_size


def test_saved_split_is_replayed_only_under_its_partition_and_manifest_digest(source: dict[str, Any]) -> None:
    """Both runtimes persist one split schema, replay it unchanged and refuse a changed partition digest or another manifest digest."""
    dataset_id = _publish(source)["dataset_id"]
    payload, _ = _open_training(source, dataset_id)
    split = splits.admit_split(payload)
    assert split.task == source["task"]
    assert (split.extension is None) is (source["task"] == "steady_flow")
    assert _open_training(source, dataset_id, saved_split=payload)[0] == payload
    with pytest.raises(ValueError, match="case partition digest mismatch"):
        _open_training(source, dataset_id, saved_split={**payload, "case_partition_digest": "0" * 64})
    # A split that is admissible on its own but binds another manifest digest.
    other = splits.build_split(
        task=split.task,
        train_dataset={**split.train.dataset, "dataset_digest": "0" * 64},
        case_partition=split.case_partition,
        train_subset=None,
        material_by_case=dict.fromkeys(split.train.dataset["case_ids"], "lentil"),
        ood_parts={},
        extension=split.extension,
    )
    with pytest.raises(ValueError, match="does not match the current Dataset manifests"):
        _open_training(source, dataset_id, saved_split=other.as_payload())


def test_scaling_cache_hit_miss_and_refused_mismatch(source: dict[str, Any]) -> None:
    """Fit once on Train membership, reuse the cached artifact under its identity and model digest, and refuse a misplaced entry."""
    dataset_id = _publish(source)["dataset_id"]
    events: list[str] = []
    phases: set[str] = set()

    def record(event: str, values: Any) -> None:
        phases.add(event)
        if event == "scaler_cache":
            events.append(str(values["state"]))
        elif event == "scaler_fit_start":
            events.append("fit")

    split, fitted = _open_training(source, dataset_id, startup_callback=record)
    # The console names its startup lines after these phases, for both tasks.
    assert {"dataset_resolved", "scaler_cache", "scaler_fit_start", "scaler_fit_complete", "dataloader_ready"} <= phases
    _, cached = _open_training(source, dataset_id, startup_callback=record)
    assert events == ["miss", "fit", "hit"]
    assert cached["identity"] == fitted["identity"]
    train = splits.admit_split(split).train
    assert fitted["identity"]["train_membership_digest"] == train.membership_digest
    assert fitted["identity"]["dataset"]["dataset_digest"] == train.dataset["dataset_digest"]
    assert fitted["producer"] == {"model_sha256": _MODEL_SHA256}
    # Changed model code misses the entry and fits again; the artifact identity stays data-only.
    _, refitted = _open_training(source, dataset_id, startup_callback=record, model_sha256="b" * 64)
    assert events == ["miss", "fit", "hit", "miss", "fit"]
    assert refitted["identity"] == fitted["identity"]
    assert refitted["producer"] == {"model_sha256": "b" * 64}
    entries = list(common.paths.get_scaling_cache_root(storage_root=source["storage"]).glob("*.pt"))
    assert len(entries) == 2
    # An entry stored under another model's key is refused, never reused.
    for entry in entries:
        torch.save(fitted, entry)
    with pytest.raises(ValueError, match="produced under another key"):
        _open_training(source, dataset_id, model_sha256="b" * 64)
