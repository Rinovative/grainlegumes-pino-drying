"""Protect how a Dataset takes its cases, splits them and reads its transient samples.

Responsibilities:
  - Check that membership follows Generation's design order whatever order the catalog lists the rows in
  - Check that design order admits exactly one Source, names exact selection for several and takes no named cases
  - Check that every selection path refuses a Source of another design recipe before it reads one of its cases
  - Check that a selection takes each physical input and simulation once
  - Check that each design kind is pooled on its own and the roles follow the design kinds of the ordered membership alone
  - Check that twins are taken only with the complete test and twin designs, less the slots without a further test point
  - Check that a run halves the validation cases of each material into the choosing and the confirming cases, and that
    training validates the first of the choosing cases alone
  - Check that a transient Dataset is read from its PT shards only, while the source HDF5 reader stays an explicit opt-in

Design principles:
  - A test-owned catalog and the compact published transient package replace Generation and publication
  - No selection or split seed exists, so nothing but the Source and the requested counts can change a Dataset

This module does NOT:
  - Publish Datasets or exercise the Dataset plan, which have their own tests
  - Train models or judge the scientific quality of a split
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, Any

import pytest
from support import synthetic_task

from src import datasets
from src.datasets.contracts import dataset_contracts_partition as partition
from src.datasets.packages import dataset_packages_planning as planning
from src.datasets.packages import dataset_packages_selection as selection
from src.datasets.runtime.dataset_runtime_transient import TransientPhysicalDataset
from src.generation.cases.generation_cases_sampling import DESIGN_RECIPE

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from src.domain.tasks.domain_task_spec import TaskSpec

_ORIGINAL_POSITIONS = (1, 2, 3, 4, 5)
_FAILED_POSITION = 2
_REPLACEMENT_POSITION = 6


def _row(
    position: int,
    *,
    origin: str,
    outcome: str = "successful",
    campaign: str = "source_a",
    kind: str = "train",
    size: int = 5,
    exhausted: bool = False,
) -> dict[str, Any]:
    """Return one catalog row of the fake Source, a case of a design with ``size`` points, with the exact reference keys."""
    return {
        "campaign_name": campaign,
        "campaign_digest": "a" * 64,
        "material_family": "lentil",
        "sampling_regime": kind,
        "case_id": f"case_{position:04d}",
        "case_input_id": f"input_{position}",
        "simulation_case_id": f"simulation_{position}",
        "case_hdf5_sha256": "b" * 64,
        "origin": origin,
        "candidate_position": position,
        "outcome": outcome,
        "original_design_size": size,
        "counted": outcome == "successful",
        "twin": {"exhausted": exhausted} if kind == "parameter_ood" else {},
    }


def _source_rows() -> list[dict[str, Any]]:
    """Return one failed original, its replacement and the other four originals."""
    outcomes = {position: "failed" if position == _FAILED_POSITION else "successful" for position in _ORIGINAL_POSITIONS}
    return [
        *(_row(position, origin="primary", outcome=outcome) for position, outcome in outcomes.items()),
        _row(_REPLACEMENT_POSITION, origin="replacement"),
    ]


def _select(rows: Sequence[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Return the selected case IDs when the catalog lists ``rows`` in the given order."""
    monkeypatch.setattr(selection.catalog, "list_campaign_cases", lambda *_args, **_kwargs: tuple(rows))
    picks = selection.select_ordered_cases("steady_flow", ["source_a"], {"lentil": {"train": 5}})
    return [pick["case_id"] for pick in picks]


def test_membership_follows_design_order_not_catalog_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Originals by case index, then replacements by ordinal, and a pool that is too small is refused."""
    rows = _source_rows()
    expected = ["case_0001", "case_0003", "case_0004", "case_0005", "case_0006"]

    assert _select(rows, monkeypatch) == expected
    assert _select(rows[::-1], monkeypatch) == expected
    assert _select([*rows[3:], *rows[:3]], monkeypatch) == expected

    monkeypatch.setattr(selection.catalog, "list_campaign_cases", lambda *_args, **_kwargs: tuple(rows[:-1]))
    with pytest.raises(ValueError, match="lacks 5 successful lentil train"):
        selection.select_ordered_cases("steady_flow", ["source_a"], {"lentil": {"train": 5}})


def test_design_order_admits_exactly_one_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Several Sources are refused where the order is resolved and where it is declared; one Source still selects."""
    assert len(_select(_source_rows(), monkeypatch)) == len(_ORIGINAL_POSITIONS)

    with pytest.raises(ValueError, match=r"exactly one Source.*exact selection"):
        selection.select_ordered_cases("steady_flow", ["source_a", "source_b"], {"lentil": {"train": 5}})
    declared = {"kind": "design_order", "source_names": ["source_a", "source_b"], "target_counts": {"lentil": {"train": 5}}}
    with pytest.raises(ValueError, match=r"exactly one Source.*exact selection"):
        selection.materialize_selection_request(_request(declared, []))
    # The cases of a design-order request come from its Source alone; naming them is the exact selection.
    with pytest.raises(ValueError, match="takes its cases from its Source"):
        planning.prepare_dataset_selection(_request({**declared, "source_names": ["source_a"]}, [_row(1, origin="primary")]))


def test_every_selection_path_refuses_a_source_of_another_design_recipe_before_reading_its_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordered selection, picks and admitted references name the Source and its recipe; a Source of the current recipe reaches its cases."""

    def read(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the cases of the Source were read")

    monkeypatch.setattr(selection.catalog, "list_campaign_cases", read)
    monkeypatch.setattr(selection.catalog, "resolve_raw_case_references", read)
    pick = {"source_name": "source_a", "material_family": "lentil", "case_id": "case_0001"}
    paths = (
        lambda: selection.select_ordered_cases("steady_flow", ["source_a"], {"lentil": {"train": 1}}),
        lambda: selection.select_exact_cases("steady_flow", [pick]),
        lambda: planning.prepare_dataset_selection(_request({"kind": "exact"}, [_row(1, origin="primary")])),
    )
    for recipe, refusal, message in (
        ("authored_point_list", ValueError, r"admit only Sobol Sources.*'source_a'.*'authored_point_list'"),
        (DESIGN_RECIPE, pytest.fail.Exception, "cases of the Source were read"),
    ):
        listed = {"source_name": "source_a", "campaign_name": "source_a", "campaign_digest": "a" * 64, "design_recipe": recipe}
        monkeypatch.setattr(selection.catalog, "list_campaigns", lambda *_args, _listed=listed, **_kwargs: (_listed,))
        for select in paths:
            with pytest.raises(refusal, match=message):
                select()


def _request(method: dict[str, Any], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return one steady Dataset request with ``method`` that names the cases of ``rows``."""
    return {
        "schema_kind": selection.SELECTION_SCHEMA_KIND,
        "source_task": "steady_flow",
        "dataset_name": "requested",
        "dataset_view": "steady_flow",
        "selection": method,
        "source_cases": [{key: row[key] for key in selection.SOURCE_REFERENCE_ORDER} for row in rows],
    }


@pytest.mark.parametrize("repeated", ["case_input_id", "simulation_case_id"])
def test_a_selection_takes_each_physical_case_once(repeated: str) -> None:
    """A second reference to the same physical input or simulation is refused, also under another Source and case ID."""
    first, second = _row(1, origin="primary"), _row(2, origin="primary", campaign="source_b")
    assert len(selection.materialize_selection_request(_request({"kind": "exact"}, [first, second]))["source_cases"]) == 2
    with pytest.raises(ValueError, match="repeats one physical case input or simulation"):
        selection.materialize_selection_request(_request({"kind": "exact"}, [first, {**second, repeated: first[repeated]}]))


def test_each_design_kind_is_pooled_alone_and_roles_follow_the_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Train replacement fills the Train design, not the test design; the roles follow the kinds whatever the catalog order."""
    rows = [*_source_rows()[:-1], _row(6, origin="primary", kind="test"), _row(7, origin="primary", kind="test"), _row(8, origin="replacement")]
    kinds = {row["case_id"]: row["sampling_regime"] for row in rows}

    def roles(listed: Sequence[dict[str, Any]]) -> dict[str, Any]:
        monkeypatch.setattr(selection.catalog, "list_campaign_cases", lambda *_args, **_kwargs: tuple(listed))
        picks = [pick["case_id"] for pick in selection.select_ordered_cases("steady_flow", ["source_a"], {"lentil": {"train": 4, "test": 2}})]
        return partition.build_fixed_partition(
            picks,
            material_by_case=dict.fromkeys(picks, "lentil"),
            design_kind_by_case={case: kinds[case] for case in picks},
            material_roles={"lentil": "id"},
        )

    first = roles(rows)
    assert (first["train"], first["id_test"]) == (["case_0001", "case_0003", "case_0004", "case_0005"], ["case_0006", "case_0007"])
    assert roles(rows[::-1]) == first


def test_the_first_half_of_each_materials_validation_cases_chooses_and_the_rest_confirm() -> None:
    """Halved per material in stored order, an odd count giving the extra case to the choosing half and a single case all of it."""
    materials = {"l": "lentil", "c": "chickpea", "p": "pea"}
    cases = ["l1", "c1", "c2", "l2", "p1", "c3", "l3", "c4"]
    choosing, confirming = partition.validation_halves({"validation": cases}, material_by_case={case: materials[case[0]] for case in cases})
    assert (choosing, confirming) == (("l1", "c1", "c2", "l2", "p1"), ("c3", "l3", "c4"))


def test_checkpoints_are_chosen_on_the_first_16_cases_per_material_of_the_choosing_half() -> None:
    """40 lentil cases have 20 choosing ones, of which training validates 16; the material with fewer gives all of its half."""
    cases = [f"{material}{number:02d}" for number in range(40) for material in ("l", "c") if material == "l" or number < 6]
    materials = {case: {"l": "lentil", "c": "chickpea"}[case[0]] for case in cases}
    expected = tuple(case for case in cases if int(case[1:]) < {"l": 16, "c": 3}[case[0]])
    assert partition.checkpoint_cases({"validation": cases}, material_by_case=materials) == expected


def test_the_steady_validation_loader_reads_the_checkpoint_cases_and_the_split_keeps_the_whole_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steady_task: TaskSpec, training_dataset_payload_factory: Callable[..., dict[str, Any]]
) -> None:
    """Of two choosing cases one is validated during training at a limit of one; the saved split names both, which the run's scores read."""
    monkeypatch.setattr(partition, "CHECKPOINT_CASES_PER_MATERIAL", 1)
    monkeypatch.setattr(synthetic_task, "_synthetic_design_kinds", lambda _count, **_role: ["train", *["validation"] * 4, "test"])
    cases = [f"case_{number:04d}" for number in range(6)]
    synthetic_task.save_steady_package(tmp_path / "02_datasets", training_dataset_payload_factory(sample_ids=cases, material_role="id"))
    _train, loaders, _scaling, split, _artifact = datasets.runtime.training.create_dataloaders(
        train_dataset_id="tiny",
        material_ood_dataset_ids=(),
        train_subset=None,
        flow_reference="pressure",
        task=steady_task,
        model_sha256="a" * 64,
        storage_root=tmp_path,
        units_per_update=1,
        memory_batch=1,
        evaluation_batch_size=4,
    )
    validation: Any = loaders["eval"]
    full = split["dataset_identity"]["train"]["case_ids"]
    assert split["roles"]["validation"]["case_ids"] == full[1:3]
    assert list(validation.dataset.indices) == [1]


@pytest.mark.parametrize("part", [{"test": 1, "parameter_ood": 1}, {"test": 2, "parameter_ood": 1}, {"parameter_ood": 2}])
def test_twins_are_taken_only_with_the_complete_designs_of_their_source(monkeypatch: pytest.MonkeyPatch, part: dict[str, int]) -> None:
    """A part of the test or the twin design could take a twin without its base case, so it is refused; the whole lacks the exhausted slot alone."""
    rows = [
        *(_row(position, origin="primary", kind="test", size=2) for position in (1, 2)),
        _row(3, origin="primary", kind="parameter_ood", size=2),
        _row(4, origin="primary", kind="parameter_ood", size=2, outcome="failed", exhausted=True),
    ]
    monkeypatch.setattr(selection.catalog, "list_campaign_cases", lambda *_args, **_kwargs: tuple(rows))

    def cases(counts: dict[str, int]) -> list[str]:
        return [pick["case_id"] for pick in selection.select_ordered_cases("steady_flow", ["source_a"], {"lentil": counts})]

    assert cases({"test": 2, "parameter_ood": 2}) == ["case_0001", "case_0002", "case_0003"]
    assert cases({"test": 1}) == ["case_0001"]
    with pytest.raises(ValueError, match=r"twins of 'lentil'.*complete"):
        cases(part)


def test_transient_dataset_reads_pt_shards_only(transient_package: dict[str, Any]) -> None:
    """The training view reads PT shards, the HDF5 source reader is requested explicitly, and a folder without shards is refused."""
    root, dataset_id = transient_package["root"], transient_package["train_dataset"]
    request = datasets.runtime.factory.DatasetRequest(
        dataset_id=dataset_id,
        dataset_view="transient_drying",
        transient_sampling=datasets.contracts.transient.TransientSamplingSpec(mode="one_step_transition"),
        storage_root=root,
        time_steps_h=(1.0,),
    )
    shards = datasets.runtime.factory.create_dataset(request)
    assert isinstance(shards, TransientPhysicalDataset)
    assert shards.storage_backend == "pt_shards"
    shards.close()
    source = datasets.runtime.factory.create_hdf5_source_dataset(request)
    assert source.storage_backend == "canonical_hdf5"
    source.close()

    shutil.rmtree(datasets.packages.transient_shards.transient_shard_directory(dataset_id, storage_root=root))

    # The manifest binds the shard receipt, so an incomplete publication is refused for every reader.
    for open_view in (datasets.runtime.factory.create_dataset, datasets.runtime.factory.create_hdf5_source_dataset):
        with pytest.raises(FileNotFoundError, match=dataset_id):
            open_view(request)
