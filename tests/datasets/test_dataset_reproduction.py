"""Protect Dataset producer evidence and immutable Dataset publication.

Responsibilities:
  - Check what a Dataset digest binds, the inspection of its origin and atomic single-folder publication under one name
  - Check the Dataset-declared evaluation assignments of a run's OOD roles
  - Check that a Dataset's fixed physical values are the one complete mapping of every batch of the Source plans its manifest bound,
    admitted only where every batch records the evaporation and rate laws of the drying equations

Design principles:
  - Tiny byte payloads stand in for tensors, while manifests, digests and publication are the real ones

This module does NOT:
  - Run scientific generation, consume production data or initialize Git repositories
"""

from __future__ import annotations

import copy
import json
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from support.synthetic_task import build_synthetic_selection_provenance

from src import common
from src.datasets import dataset_packages as facade
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_partition as partition
from src.datasets.packages import dataset_packages_builder as builder
from src.datasets.packages import dataset_packages_manifest as manifests
from src.datasets.packages import dataset_packages_reproduction as reproduction


def _provenance() -> dict[str, Any]:
    value = build_synthetic_selection_provenance(dataset_name="physical", sample_ids=("case_1",))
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


def test_dataset_digest_binds_its_content_and_conversion_but_no_label_or_producer() -> None:
    """Case bytes, locator and decision, order, design kinds, seeds and conversion are content; name, selection method and producer commit are not."""
    cases = ("a", "b", "c")
    provenance = build_synthetic_selection_provenance(dataset_name="readable-physical", sample_ids=cases, material_role="id")
    dataset_id, digest = identity.package_identity_from_provenance(provenance)
    assert dataset_id == "readable-physical"
    renamed = {
        **copy.deepcopy(provenance),
        "dataset_name": "another_label",
        "selection": {"kind": "design_order", "source_names": ["another_source"], "target_counts": {"lentil": 3}},
    }
    renamed["producer_evidence"]["source_snapshot"]["git_commit"] = "d" * 40
    assert identity.package_identity_from_provenance(renamed)[1] == digest == identity.package_content_digest(provenance)

    def changed(edit: Any) -> str:
        candidate = copy.deepcopy(provenance)
        edit(candidate)
        return identity.package_content_digest(candidate)

    others = [
        changed(lambda value: value["builder_identity"].update(implementation_sha256="e" * 64)),
        changed(lambda value: value["source_case_identities"][0]["source"].update(case_hdf5_sha256="c" * 64)),
        changed(lambda value: value["source_case_identities"][0]["source"].update(case_hdf5_relative="relocated/case.h5")),
        changed(lambda value: value["source_case_identities"][0]["source"].update(decision_sha256="d" * 64)),
        changed(lambda value: value["source_case_identities"].reverse()),
        changed(lambda value: value["source_case_identities"][0]["design"].update(root_seed=8)),
    ]
    assert len({digest, *others}) == 7

    # Roles follow the design kinds: another kind of a case is another partition, and a partition of other kinds is refused.
    moved_kinds = {"a": "validation", "b": "train", "c": "test"}
    moved = copy.deepcopy(provenance)
    for entry, candidate in zip(moved["source_case_identities"], moved["source_outcomes"][0]["candidates"], strict=True):
        entry["design"]["design_kind"] = candidate["sampling_regime"] = moved_kinds[entry["package_case_id"]]
    moved["case_partition"] = partition.build_fixed_partition(
        cases, material_by_case=dict.fromkeys(cases, "lentil"), design_kind_by_case=moved_kinds, material_roles={"lentil": "id"}
    )
    assert identity.package_identity_from_provenance(moved)[1] != digest
    with pytest.raises(ValueError, match="membership does not match"):
        identity.package_identity_from_provenance({**provenance, "case_partition": moved["case_partition"]})


def _publish_fixture(storage: Path, provenance: dict[str, Any], builds: list[str] | None = None) -> tuple[str, Path, bool]:
    """Publish one tiny steady package under the name its provenance carries."""
    dataset_id, digest = identity.package_identity_from_provenance(provenance)

    def payload(path: Path) -> tuple[dict[str, int], None]:
        if builds is not None:
            builds.append(dataset_id)
        path.write_bytes(b"tiny tensor fixture")
        return {"sample_count": 1, "transition_count": 0}, None

    prefix = {**provenance, "dataset_id": dataset_id, "dataset_digest": digest, "payload_filename": "dataset.pt", "source_case_count": 1}
    published, manifest_path, reused, _manifest = builder._publish(
        task="steady_flow", dataset_id=dataset_id, prefix=prefix, build_payload=payload, storage_root=storage
    )
    assert (published.name, manifest_path) == ("dataset.pt", published.with_name("dataset_manifest.json"))
    return dataset_id, published.parent, reused


def test_a_dataset_is_one_immutable_folder_read_without_the_code_that_built_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same content is reused, a reader compares the recorded conversion digest with no running code, and changed payload bytes are refused."""
    provenance = _provenance()
    dataset_id, folder, reused = _publish_fixture(tmp_path, provenance)
    assert (folder, reused) == (tmp_path / "02_datasets" / "steady_flow" / dataset_id, False)
    assert _publish_fixture(tmp_path, provenance)[2] is True
    monkeypatch.setattr(reproduction, "conversion_implementation_sha256", lambda _view: "f" * 64)
    manifests.load_package_manifest("steady_flow", dataset_id, storage_root=tmp_path)
    (folder / "dataset.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload bytes"):
        manifests.load_package_manifest("steady_flow", dataset_id, storage_root=tmp_path)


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


def test_inspection_names_what_the_dataset_came_from(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The report states Sources, plan, code snapshot and environment of the manifest and whether the bound files still match."""
    provenance = _provenance()
    base = provenance["source_case_identities"][0]
    source = base["source"]
    source["source_name"] = source["campaign_name"] + "__" + source["campaign_digest"][:16]
    source["case_hdf5_relative"] = f"01_generation/steady_flow/{source['source_name']}/materials/lentil/case_0001/result/case.h5"
    plan = tmp_path / f"01_generation/steady_flow/{source['source_name']}/_record/campaign_plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text("{}")
    source["source_plan_sha256"] = common.serialization.file_sha256(plan)
    manifest = {**provenance, "dataset_id": "fixture", "source_case_count": 1, "transition_count": 0, "sample_count": 1}
    monkeypatch.setattr(manifests, "load_package_manifest_evidence", lambda *_args, **_kwargs: manifest)
    report = reproduction.inspect_dataset_reproduction("steady_flow", "fixture", storage_root=tmp_path)
    assert {key: report[key] for key in manifest} == manifest
    assert report["source_plans"] == {source["source_name"]: {"path": str(plan), "state": "verified"}}
    snapshot = provenance["producer_evidence"]["source_snapshot"]
    assert report["code_snapshot"] == {"path": str(tmp_path / snapshot["relative_path"]), "state": "missing"}
    plan.write_text("{ }")
    changed = reproduction.inspect_dataset_reproduction("steady_flow", "fixture", storage_root=tmp_path)
    assert changed["source_plans"][source["source_name"]]["state"] == "changed"

    for options in ((), ("--json",)):
        monkeypatch.setattr(sys, "argv", ["dataset-packages", "inspect", "steady_flow", "fixture", "--storage-root", str(tmp_path), *options])
        assert facade.main() == 0
        printed = capsys.readouterr().out
        if options:
            assert json.loads(printed) == changed
        else:
            for named in (source["source_name"], str(plan), report["code_snapshot"]["path"], snapshot["git_commit"], "Python 3.12"):
                assert named in printed

    # A planned Dataset names its rerun, which pastes from repo/ with the documented native interpreter in place of the recorded one.
    arguments = ["-m", "src.datasets.dataset_packages", "run", "configs/02_datasets/plan.yaml", "--revision", "smoke"]
    planned = facade.format_dataset_inspection({**report, "plan_invocation": ["/recorded/bin/python", *arguments]})
    (hint,) = [line for line in planned.splitlines() if "--revision smoke" in line]
    assert shlex.split(hint.partition(": ")[2]) == ["../runtime/venvs/native/bin/python", *arguments]

    # The pairs are those of the Dataset's own cases: a twin of its one case makes a pair only once the Dataset holds that twin.
    paired = copy.deepcopy(report)
    (outcome,) = paired["source_outcomes"]
    outcome["source_name"] = source["source_name"]
    twin_slot = {"case_id": "twin", "target_slot": 2, "ood_unit": "kappa_cv", "ood_tail": "kappa_cv__tail_1", "exhausted": False}
    outcome["candidates"].append({**outcome["candidates"][0], **twin_slot})
    twin = {**base, "source": {**source, "case_id": "twin"}, "design": {**base["design"], "twin": {"base_case_id": source["case_id"]}}}
    for members, pairs in (([base], "0 of 1"), ([base, twin], "1 of 1")):
        lines = facade.format_dataset_inspection({**paired, "source_case_identities": members}).splitlines()
        assert [pairs in line for line in lines if "kappa_cv__tail_1" in line] == [True]


def test_declared_evaluation_assignments_are_metadata_only_and_ordered(monkeypatch: pytest.MonkeyPatch) -> None:
    """Material OOD lists the configured Datasets in order, then the training Dataset's own OOD cases; parameter OOD only the latter's own."""

    def declaring(**roles: list[str]) -> dict[str, Any]:
        return {"case_partition": {"parameter_ood": [], "ood": [], **roles}}

    materials = {"a": "lentil", "b": "lentil", "c": "lentil", "p": "lentil", "o": "pea"}
    kinds = {"a": "train", "b": "validation", "c": "test", "p": "parameter_ood", "o": "test"}
    training = {
        "case_partition": partition.build_fixed_partition(
            tuple(materials), material_by_case=materials, design_kind_by_case=kinds, material_roles={"lentil": "id", "pea": "ood"}
        ),
        "source_case_identities": [
            {"package_case_id": case, "source": {"material_family": material}, "design": {"design_kind": kinds[case]}}
            for case, material in materials.items()
        ],
    }
    evidence = {
        "train": training,
        "external-b": declaring(ood=["b-ood"]),
        "external-a": declaring(ood=["a-ood"]),
        "parameter-only": declaring(parameter_ood=["p-pood"]),
        "no-partition": {**training, "case_partition": None},
    }
    monkeypatch.setattr(manifests, "load_package_manifest_evidence", lambda _task, dataset_id, **_kwargs: evidence[dataset_id])
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("Declared assignments must not load tensors"))
    assign = manifests.declared_evaluation_assignments

    def assignment(dataset_id: str, role: str, kind: str) -> dict[str, Any]:
        return {"dataset_id": dataset_id, "role": role, "relation": f"Dataset-declared {kind} holdout", "assumptions": []}

    assert assign("steady_flow", "train", ("external-b", "external-a")) == {
        "material_ood": [assignment(name, "material_ood", "material") for name in ("external-b", "external-a", "train")],
        "parameter_ood": [assignment("train", "parameter_ood", "parameter")],
    }
    for train, material_ood, match in (
        ("no-partition", (), "has no fixed case partition with Train cases"),
        ("train", ("parameter-only",), "must declare non-empty fixed OOD cases"),  # material_ood_datasets contribute only material-OOD cases
        ("train", ("external-b", "external-b"), "must be unique"),
        ("train", ("train",), "must be unique"),
    ):
        with pytest.raises(ValueError, match=match):
            assign("steady_flow", train, material_ood)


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

    def batches(*mappings: dict[str, Any], **laws: str) -> list[dict[str, Any]]:
        """Return one plan batch per mapping, each with the formulas the plan records and those in ``laws`` replaced."""
        batch = plan["batches"][0]
        values = batch["scientific_values"]
        formulas = {**values["physical_formulas"], **laws}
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
        # Another law is refused in any batch, also behind a valid first batch of the same campaign: the equations evaluate two-way
        # sorption only, and a rate that follows the temperature.
        ((batches(recorded), batches(recorded) + batches(recorded, m_evap="f_surf*r_surf*max(w_surf-w_eq,0)")), "records the law m_evap"),
        ((batches(recorded), batches(recorded) + batches(recorded, r_surf="r_surf_0")), "records the law r_surf = 'r_surf_0'"),
    ):
        with pytest.raises(ValueError, match=refusal):
            read(*sources)
