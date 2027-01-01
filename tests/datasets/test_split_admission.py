"""Protect the split admission and role-leakage contract that both tasks share.

Responsibilities:
  - Check that roles never share a physical source case, parameter-OOD cases stay out of ID roles and material-OOD
    parts never reuse a Train material, while parameter-OOD parts hold ID materials by design
  - Check that material and parameter OOD stay separate parts of one split, an empty role adding none
  - Check that persisted splits refuse repeated or altered training-Dataset parts, a case in two roles, another task
    contract and another Dataset channel contract
  - Check that a reopened part must match the current manifest's fixed partition, its saved Train subset and its half of
    the validation cases, and that a persisted case in both halves is refused

Design principles:
  - Manifest bindings and splits are synthetic and test-owned; no package or tensor is read

This module does NOT:
  - Build loaders or fit scaling; the task loader tests and the lifecycle tests own those paths
"""

from __future__ import annotations

import copy
import types

import pytest
from support.synthetic_task import synthetic_split_payload

from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_partition as partition_contract
from src.datasets.contracts import dataset_contracts_views as views
from src.datasets.preprocessing import dataset_preprocessing_splits as splits

_TRAIN_PARTITION = {"train": ["t1"], "validation": ["t2"], "id_test": ["t3"]}
_DESIGN_KINDS = {"t1": "train", "t2": "validation", "t3": "test", "t4": "test", "p1": "parameter_ood", "o1": "test"}


def _binding(dataset_id: str, cases: dict[str, tuple[str, str]], case_partition: dict[str, object] | None = None) -> identity.ManifestBinding:
    """Bind synthetic cases given as ``case_id -> (material family, physical source)``."""
    return identity.ManifestBinding(
        dataset_id=dataset_id,
        dataset_digest="d" * 64,
        channel_contract_digest="c" * 64,
        case_ids=tuple(cases),
        physical_sources={case_id: (source, f"simulation_{source}") for case_id, (_, source) in cases.items()},
        materials={case_id: material for case_id, (material, _) in cases.items()},
        design_kinds={case_id: _DESIGN_KINDS.get(case_id, "train") for case_id in cases},
        case_partition=case_partition,
        grid_axes_sha256="a" * 64,
    )


@pytest.mark.parametrize(
    ("train_sources", "holdout", "match"),
    [
        (("a", "b", "c"), ("chickpea", "d"), None),
        (("a", "a", "c"), ("chickpea", "d"), "validation reuses a physical source"),
        (("a", "b", "c"), ("chickpea", "a"), r"material_ood\[0\] reuses a physical source"),
        (("a", "b", "c"), ("lentil", "d"), "reuses a training material"),
    ],
    ids=("disjoint", "id-roles-share-a-source", "holdout-shares-a-source", "holdout-reuses-train-material"),
)
def test_role_leakage_refuses_shared_sources_and_reused_training_materials(
    train_sources: tuple[str, str, str], holdout: tuple[str, str], match: str | None
) -> None:
    """Refuse leakage by physical source across every role and by material family for declared holdouts."""
    train = _binding("train_data", {case_id: ("lentil", source) for case_id, source in zip(("t1", "t2", "t3"), train_sources, strict=True)})
    material_ood: dict[splits.OodRole, list[tuple[identity.ManifestBinding, tuple[str, ...]]]] = {
        "material_ood": [(_binding("ood_data", {"o1": holdout}), ("o1",))]
    }
    if match is None:
        splits.reject_role_leakage(train, _TRAIN_PARTITION, material_ood)
        return
    with pytest.raises(ValueError, match=match):
        splits.reject_role_leakage(train, _TRAIN_PARTITION, material_ood)


def test_parameter_ood_cases_stay_out_of_id_roles_and_the_family_rule_binds_only_material_ood() -> None:
    """A parameter-OOD case of a Train material is admitted as parameter OOD, refused in Train and refused as material OOD."""
    cases = {"t1": ("lentil", "a"), "t2": ("lentil", "b"), "t3": ("lentil", "c"), "p1": ("lentil", "p")}
    train = _binding("train_data", cases)
    splits.reject_role_leakage(train, _TRAIN_PARTITION, {"parameter_ood": [(train, ("p1",))]})
    with pytest.raises(ValueError, match="material-OOD evaluation reuses a training material family"):
        splits.reject_role_leakage(train, _TRAIN_PARTITION, {"material_ood": [(train, ("p1",))]})
    with pytest.raises(ValueError, match="Train, validation or ID-test holds parameter-OOD cases"):
        splits.reject_role_leakage(train, {**_TRAIN_PARTITION, "train": ["t1", "p1"]}, {})


def test_material_and_parameter_ood_are_separate_parts_of_one_split() -> None:
    """Keep each OOD role its own parts and assignments; an empty role has none and is not an evaluated role."""
    parameter = ("lentil__case_0009__000000000009",)
    material = (("ood_a", ("chickpea__case_0001__00000000000a",)), ("ood_b", ("pea__case_0002__00000000000b",)))
    split = splits.admit_split(synthetic_split_payload("transient_drying", material_ood=material, parameter_ood=parameter))

    assert split.ood_roles == ("material_ood", "parameter_ood")
    assert [part.dataset_id for part in split.ood_parts("material_ood")] == ["ood_a", "ood_b"]
    assert [(part.dataset_id, part.case_ids) for part in split.ood_parts("parameter_ood")] == [("train_data", parameter)]
    assert {role: [item["role"] for item in items] for role, items in split.evaluation_assignments.items()} == {
        "material_ood": ["material_ood", "material_ood"],
        "parameter_ood": ["parameter_ood"],
    }
    assert set(split.membership_digests()) == {"train", "validation", "confirmation", "id_test", "material_ood", "parameter_ood"}
    material_only = splits.admit_split(synthetic_split_payload("steady_flow", material_ood=material[:1]))
    assert material_only.ood_roles == ("material_ood",)
    assert material_only.ood_parts("parameter_ood") == ()


_TRAIN_ROLE = ["l1", "l2", "l3", "c1", "c2", "c3"]


@pytest.mark.parametrize(
    ("role", "train_subset", "case_ids", "admitted"),
    [
        ("validation", None, ["v1", "v2"], True),
        ("validation", None, ["v1", "v3"], False),
        ("confirmation", None, ["v3"], True),
        ("confirmation", None, ["v2"], False),
        ("validation", None, ["l1"], False),
        ("material_ood", None, ["o1", "o2"], False),
        ("train", None, _TRAIN_ROLE, True),
        ("train", None, ["l1", "l2", "c1", "c2"], False),
        ("train", 2, ["l1", "l2", "c1", "c2"], True),
        ("train", 3, ["l1", "l2", "c1", "c2"], False),
        ("train", 2, ["c1", "c2", "l1", "l2"], False),
    ],
)
def test_a_reopened_part_must_be_exactly_its_role_of_the_fixed_partition(
    role: splits.SplitRole, train_subset: int | None, case_ids: list[str], admitted: bool
) -> None:
    """
    The saved membership equals the current role in order; Train equals the first ``train_subset`` cases per ID material, null its whole role.

    Validation and confirmation equal their half of the validation cases, not merely some part of them.
    """
    partition = {
        "material_roles": {"lentil": "id", "chickpea": "id", "pea": "ood"},
        "train": _TRAIN_ROLE,
        "validation": ["v1", "v2", "v3"],
        "id_test": [],
        "parameter_ood": [],
        "ood": ["o1"],
    }
    families = {"l": "lentil", "c": "chickpea", "v": "lentil", "o": "pea"}
    cases = (*_TRAIN_ROLE, "v1", "v2", "v3", "o1")
    binding = _binding("train_data", {case_id: (families[case_id[0]], f"s{case_id}") for case_id in cases}, partition)
    payload_identity = {"fingerprint": "f" * 64, "spatial_shape": [8, 8]}
    runtime = types.SimpleNamespace(manifest_binding=binding, payload_identity=payload_identity)
    expected = splits.split_dataset_identity(binding, payload_identity)
    if admitted:
        splits.require_source_identity(runtime, expected, role=role, case_ids=case_ids, train_subset=train_subset)
        return
    with pytest.raises(RuntimeError, match="contradicts the Dataset's fixed partition"):
        splits.require_source_identity(runtime, expected, role=role, case_ids=case_ids, train_subset=train_subset)


def test_a_split_holds_the_validation_halves_apart_and_refuses_a_saved_case_in_both() -> None:
    """A built split puts each validation case into one half; a saved split whose halves overlap, digests included, is refused."""
    partition = {
        "material_roles": {"lentil": "id"},
        "train": ["t1"],
        "validation": ["v1", "v2", "v3"],
        "id_test": ["e1"],
        "parameter_ood": [],
        "ood": [],
    }
    cases = ["t1", "v1", "v2", "v3", "e1"]
    train = {"dataset_id": "train_data", "dataset_digest": "d" * 64, "channel_contract_digest": views.get_view("steady_flow").contract_digest}
    split = splits.build_split(
        task="steady_flow",
        train_dataset={**train, "case_ids": cases},
        case_partition=partition,
        train_subset=None,
        material_by_case=dict.fromkeys(cases, "lentil"),
        ood_parts={},
        extension=None,
    )
    assert (split.validation.case_ids, split.confirmation.case_ids) == (("v1", "v2"), ("v3",))

    payload = split.as_payload()
    shared = ["v2", "v3"]
    digest = splits.membership_digest("confirmation", payload["dataset_identity"]["train"], shared)
    payload["roles"]["confirmation"] = {"case_ids": shared, "membership_digest": digest}
    with pytest.raises(ValueError, match="confirmation membership disagrees"):
        splits.admit_split(payload)
    # A split saved before the halves lacks the role; the readers of old runs expect a ValueError.
    del payload["roles"]["confirmation"]
    with pytest.raises(ValueError, match="current 'experiment_case_split' schema"):
        splits.admit_split(payload)


def test_split_admission_refuses_repeated_parts_and_an_altered_training_part() -> None:
    """Keep each material-OOD source distinct and a training-Dataset part exactly its declared cases of that role."""
    payload = synthetic_split_payload(
        "steady_flow", material_ood=(("ood_a", ("chickpea__case_0001__00000000000a",)), ("ood_b", ("pea__case_0002__00000000000b",)))
    )
    aligned = (payload["dataset_identity"]["material_ood"], payload["roles"]["material_ood"]["parts"])
    for parts in (*aligned, payload["evaluation_assignments"]["material_ood"]):
        parts[1] = copy.deepcopy(parts[0])
    with pytest.raises(ValueError, match="material_ood parts must come from distinct Datasets"):
        splits.admit_split(payload)
    with pytest.raises(ValueError, match="material_ood part of the training Dataset must hold exactly its declared material_ood cases"):
        synthetic_split_payload("steady_flow", material_ood=(("train_data", ("lentil__case_0001__000000000001",)),))
    # Parameter OOD comes only from the training Dataset; a split that drops its declared parameter-OOD cases is refused.
    with_parameter = synthetic_split_payload("steady_flow", parameter_ood=("lentil__case_0009__000000000009",))
    for section in (with_parameter["dataset_identity"], with_parameter["evaluation_assignments"]):
        section["parameter_ood"] = []
    with_parameter["roles"]["parameter_ood"]["parts"] = []
    with pytest.raises(ValueError, match="parameter_ood must be exactly the training Dataset's declared parameter-OOD cases"):
        splits.admit_split(with_parameter)


def test_split_admission_refuses_a_case_in_two_roles_and_another_contract() -> None:
    """Refuse a self-consistent partition with a Train case also in OOD, a former task contract, and a Dataset of another channel contract."""
    payload = synthetic_split_payload("transient_drying", material_ood=())

    overlapping = copy.deepcopy(payload)
    partition = overlapping["case_partition"]
    partition["ood"] = [partition["train"][0]]
    overlapping["case_partition_digest"] = partition_contract.partition_digest(partition)
    with pytest.raises(ValueError, match="roles must be disjoint"):
        splits.admit_split(overlapping)

    with pytest.raises(ValueError, match="current registered task"):
        splits.admit_split({**payload, "task_contract_digest": "0" * 64})

    payload["dataset_identity"]["train"]["channel_contract_digest"] = "0" * 64
    with pytest.raises(ValueError, match="republish the Dataset from its admitted Sources"):
        splits.admit_split(payload)
