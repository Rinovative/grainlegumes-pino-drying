"""Protect the content fingerprint of a steady payload and the steady loaders that read published packages.

Responsibilities:
  - Check that tensors, metadata, membership and their order change the fingerprint while operational provenance does not
  - Check the payload refusals, the binding of the payload bytes, material-OOD parts and the grid stride of the loader

Design principles:
  - Operational provenance cannot replace scientific content identity

This module does NOT:
  - Load production-sized tensors or test direct-builder transactions
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import pytest
import torch
from support.synthetic_task import save_steady_package

from src import datasets, domain

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _rebuilt(payload: dict[str, Any], *, task: domain.tasks.spec.TaskSpec, order: list[int]) -> str:
    """Return the fingerprint of the payload rebuilt with ``order`` applied to every sample-aligned component."""
    provenance = copy.deepcopy(payload["source_provenance"])
    provenance["source_case_identities"] = [provenance["source_case_identities"][index] for index in order]
    rebuilt = datasets.contracts.identity.build_training_dataset_payload(
        task=task,
        dataset_id=payload["dataset_id"],
        sample_ids=[payload["sample_ids"][index] for index in order],
        source_selection_identity={"schema_kind": "dataset_source_selection", "source_cases": provenance["source_case_identities"]},
        source_metadata=[payload["source_metadata"][index] for index in order],
        source_provenance=provenance,
        inputs=payload["inputs"][order],
        outputs=payload["outputs"][order],
    )
    return rebuilt["dataset_fingerprint"]


def test_the_fingerprint_binds_content_membership_and_order_but_no_operational_provenance(
    steady_task: domain.tasks.spec.TaskSpec, training_dataset_payload_factory: Callable[..., dict[str, Any]]
) -> None:
    """Every change of a value, a case's metadata, its source, the membership or its order is another Dataset; paths and times are not."""
    original = training_dataset_payload_factory()
    assert datasets.contracts.identity.validate_training_dataset_payload(original, task=steady_task).fingerprint == original["dataset_fingerprint"]
    tensors, metadata = copy.deepcopy(original), copy.deepcopy(original)
    tensors["outputs"][0, 0, 0, 0] += 1.0
    metadata["source_metadata"][0]["case_id"] = "changed_case"
    fingerprints = [
        _rebuilt(original, task=steady_task, order=[0, 1, 2, 3]),
        _rebuilt(tensors, task=steady_task, order=[0, 1, 2, 3]),
        _rebuilt(metadata, task=steady_task, order=[0, 1, 2, 3]),
        _rebuilt(original, task=steady_task, order=[1, 0, 2, 3]),
        _rebuilt(original, task=steady_task, order=[0, 1, 2]),
        training_dataset_payload_factory(source_tokens=("case_0000", "replacement", "case_0002", "case_0003"))["dataset_fingerprint"],
    ]
    assert fingerprints[0] == original["dataset_fingerprint"]
    assert len(set(fingerprints)) == len(fingerprints)

    operational = {**copy.deepcopy(original["source_provenance"]), "diagnostic_path": "/elsewhere", "conversion_timestamp": "2030-02-03T04:05:06Z"}
    assert training_dataset_payload_factory(source_provenance=operational)["dataset_fingerprint"] == original["dataset_fingerprint"]


def test_the_payload_contract_refuses_other_tensors_misaligned_metadata_and_duplicate_samples(
    steady_task: domain.tasks.spec.TaskSpec, training_dataset_payload_factory: Callable[..., dict[str, Any]]
) -> None:
    """A payload holds float32 tensors and one metadata record and one identifier per sample."""
    with pytest.raises(TypeError, match=r"torch\.float32"):
        training_dataset_payload_factory(dtype=torch.float64)
    misaligned, duplicated = (copy.deepcopy(training_dataset_payload_factory()) for _ in range(2))
    misaligned["source_metadata"].pop()
    duplicated["sample_ids"][1] = duplicated["sample_ids"][0]
    for payload, message in ((misaligned, "source_metadata must align"), (duplicated, "duplicate identifiers")):
        with pytest.raises(ValueError, match=message):
            datasets.contracts.identity.validate_training_dataset_payload(payload, task=steady_task)


def _publish(root: Path, payload: dict[str, Any]) -> Path:
    """Publish one synthetic steady package with its manifest below ``02_datasets``."""
    return save_steady_package(root / "02_datasets", payload)


def test_dataset_load_rejects_modified_tensor_content(tmp_path: Path, training_dataset_payload_factory: Callable[..., dict[str, Any]]) -> None:
    """Opening a Dataset refuses a payload whose bytes its manifest no longer binds."""
    payload = copy.deepcopy(training_dataset_payload_factory())
    path = _publish(tmp_path, payload)
    payload["inputs"][0, 0, 0, 0] += 1.0
    torch.save(payload, path)

    with pytest.raises(ValueError, match="payload bytes disagree"):
        datasets.runtime.factory.create_dataset(
            datasets.runtime.factory.DatasetRequest(dataset_id="tiny", dataset_view="steady_flow", storage_root=tmp_path)
        )


def _loaders(root: Path, task: domain.tasks.spec.TaskSpec, train: str, additional: tuple[str, ...], **kwargs: Any) -> tuple[Any, ...]:
    """Build steady loaders from published Dataset partitions."""
    return datasets.runtime.training.create_dataloaders(
        train_dataset_id=train,
        material_ood_dataset_ids=additional,
        task=task,
        model_sha256="a" * 64,
        storage_root=root,
        train_subset=None,
        flow_reference="pressure",
        inlet_pressure="inlet_row",
        units_per_update=2,
        memory_batch=2,
        evaluation_batch_size=2,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        **kwargs,
    )


def test_two_material_ood_datasets_keep_their_own_identity_membership_and_assignment(
    tmp_path: Path,
    steady_task: domain.tasks.spec.TaskSpec,
    training_dataset_payload_factory: Callable[..., dict[str, Any]],
) -> None:
    """Record each configured material-OOD Dataset as its own part and evaluate their declared cases in order; no parameter-OOD part."""
    _publish(tmp_path, training_dataset_payload_factory("combined_train", material_role="id"))
    _publish(tmp_path, training_dataset_payload_factory("chickpea_ood", material_family="chickpea", material_role="ood"))
    _publish(tmp_path, training_dataset_payload_factory("family_ood", material_family="kidney_bean", material_role="ood"))
    # Training never gets an OOD loader; only an explicit held-out request builds them.
    _train_loader, loaders, _scaling, split_info, _artifact = _loaders(
        tmp_path, steady_task, "combined_train", ("chickpea_ood", "family_ood"), held_out_loaders=True
    )

    split = datasets.preprocessing.splits.admit_split(split_info)
    assert split.train.dataset_id == "combined_train"
    assert [part.dataset_id for part in split.material_ood] == ["chickpea_ood", "family_ood"]
    assert [assignment["dataset_id"] for assignment in split.evaluation_assignments["material_ood"]] == ["chickpea_ood", "family_ood"]
    assert len({part.dataset["dataset_digest"] for part in split.material_ood}) == 2
    assert len({part.membership_digest for part in split.material_ood}) == 2
    assert all(part.count == part.full_count for part in split.material_ood)
    assert split.as_payload() == split_info
    evaluated = loaders["material_ood"]
    assert evaluated is not None
    assert sum(len(batch["y"]) for batch in evaluated) == 8
    # The training Dataset declares no parameter-OOD cases, so that part is empty and gets no loader.
    assert split.ood_roles == ("material_ood",)
    assert loaders["parameter_ood"] is None


def test_the_steady_loader_refuses_a_reused_training_material_and_a_stride_that_does_not_tile_the_grid(
    tmp_path: Path,
    steady_task: domain.tasks.spec.TaskSpec,
    training_dataset_payload_factory: Callable[..., dict[str, Any]],
) -> None:
    """A declared holdout of a training material leaks; stride 2 cannot keep both boundaries of the 2 x 3 fixture grid."""
    _publish(tmp_path, training_dataset_payload_factory("holdout_train", material_role="id"))
    _publish(tmp_path, training_dataset_payload_factory("same_family_ood", material_role="ood"))
    with pytest.raises(ValueError, match="reuses a training material"):
        _loaders(tmp_path, steady_task, "holdout_train", ("same_family_ood",))
    with pytest.raises(ValueError, match="does not tile"):
        _loaders(tmp_path, steady_task, "holdout_train", (), spatial_stride=2)
