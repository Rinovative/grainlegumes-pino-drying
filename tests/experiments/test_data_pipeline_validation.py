"""Exercise the construction of training loaders from a configuration with production-shaped datasets.

Responsibilities:
  - Check that the split is persisted before the Train scaling is fitted
  - Check that loader construction caps the worker count at the CPUs available to the process
  - Check that a training run gets no ID-test or OOD loader unless the caller asks for them explicitly
  - Check that a saved transient scaling state repeats the identity of its envelope

Design principles:
  - Tiny fixtures preserve real admission boundaries while replacing external I/O

This module does NOT:
  - Load production datasets or benchmark loader throughput
"""

from __future__ import annotations

import copy
import dataclasses
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from support import configs
from support.scaling import model_inputs, steady_scaling, tensorizer_spec
from torch import Tensor
from torch.utils.data import Dataset

from src import common, datasets, domain, experiments

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


def _close_dataset(dataset: Dataset[Any]) -> None:
    """Close the transient physical dataset a training loader holds."""
    assert isinstance(dataset, datasets.runtime.transient.TransientPhysicalDataset)
    dataset.close()


class _SyntheticDataset(Dataset[dict[str, Any]]):
    """Expose the production dataset surface over small in-memory BCHW tensors."""

    def __init__(
        self,
        *,
        dataset_id: str,
        inputs: Tensor,
        outputs: Tensor,
        task_id: str,
        data_digest: str,
    ) -> None:
        """Store tensors, ordered field names, metadata, and exact identity."""
        sample_ids = tuple(f"{dataset_id}_case_{index}" for index in range(len(inputs)))
        self.data: dict[str, Any] = {
            "inputs": inputs,
            "outputs": outputs,
            "source_metadata": [{"case_id": case_id} for case_id in sample_ids],
        }
        self.input_fields = ["input"]
        self.output_fields = ["output"]
        self.identity = datasets.contracts.identity.DatasetIdentity(
            dataset_id=dataset_id,
            task=task_id,
            data_contract_digest=data_digest,
            fingerprint=("a" if dataset_id == "id_data" else "b") * 64,
            sample_ids=sample_ids,
            sample_count=len(sample_ids),
            spatial_shape=tuple(inputs.shape[2:]),
        )
        self.manifest_binding: datasets.contracts.identity.ManifestBinding | None = None

    @property
    def payload_identity(self) -> dict[str, Any]:
        """Return the identity the payload states about itself, as the production runtime does."""
        return {"fingerprint": self.identity.fingerprint, "spatial_shape": list(self.identity.spatial_shape)}

    def spatial_representation(self) -> datasets.contracts.grid.SpatialRepresentation:
        """Return the full-grid view the runtime serves."""
        height, width = self.identity.spatial_shape
        return datasets.contracts.grid.resolve_spatial_representation((height, width), 1)

    def __len__(self) -> int:
        """Return the complete source sample count."""
        return len(self.identity.sample_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one production-shaped raw sample with admitted case identity."""
        return {
            "x": self.data["inputs"][index],
            "y": self.data["outputs"][index],
            "meta": {"case_id": self.identity.sample_ids[index]},
        }


def _task() -> SimpleNamespace:
    """Return the TaskSpec attributes consumed by loader construction."""
    # The split schema binds the registered steady task; the channel counts stay fixture-sized.
    return SimpleNamespace(
        id="steady_flow",
        contract_digest=domain.tasks.registry.get_task("steady_flow").contract_digest,
        data_contract_digest="d" * 64,
        tensor_layout=("batch", "channel", "y", "x"),
        normalization_axes=(0, 2, 3),
        preprocessing=SimpleNamespace(fit_split="train"),
        in_channels=1,
        out_channels=1,
        input_names=("input",),
        output_names=("output",),
    )


def _design_kinds(source: _SyntheticDataset, *, material: str) -> dict[str, str]:
    """Return the design kind of each case: Train but for the last two, validation and test, of the ID material; test for the OOD one."""
    case_ids = list(source.identity.sample_ids)
    kinds = ["train"] * (len(case_ids) - 2) + ["validation", "test"] if material == "lentil" else ["test"] * len(case_ids)
    return dict(zip(case_ids, kinds, strict=True))


def _partition(id_source: _SyntheticDataset) -> dict[str, Any]:
    """Build the Dataset-owned fixed partition from the design kinds through the production contract."""
    case_ids = list(id_source.identity.sample_ids)
    return datasets.contracts.partition.build_fixed_partition(
        case_ids,
        material_by_case=dict.fromkeys(case_ids, "lentil"),
        design_kind_by_case=_design_kinds(id_source, material="lentil"),
        material_roles={"lentil": "id"},
    )


def _ood_partition(ood_source: _SyntheticDataset) -> dict[str, Any]:
    """Build the fixed partition of an evaluation-only Dataset whose cases are all declared OOD."""
    case_ids = list(ood_source.identity.sample_ids)
    return datasets.contracts.partition.build_fixed_partition(
        case_ids,
        material_by_case=dict.fromkeys(case_ids, "chickpea"),
        design_kind_by_case=_design_kinds(ood_source, material="chickpea"),
        material_roles={"chickpea": "ood"},
    )


_ASSIGNMENT = {"dataset_id": "ood_data", "role": "material_ood", "relation": "Dataset-declared material holdout", "assumptions": []}
_PRODUCER = {"training_sha256": "a" * 64, "model_sha256": "b" * 64}
_HELD_OUT_ROLES = ("id_test", "material_ood", "parameter_ood")


def _bind(source: _SyntheticDataset, *, material: str, partition: Mapping[str, Any]) -> dict[str, Any]:
    """Attach the manifest binding the Dataset factory gives a runtime and return the manifest evidence it reads."""
    manifest = {
        "dataset_id": source.identity.dataset_id,
        "dataset_digest": ("1" if material == "lentil" else "2") * 64,
        "channel_contract_digest": datasets.contracts.views.get_view("steady_flow").contract_digest,
        "case_partition": partition,
        "grid": {"shape": [4, 4], "axes_sha256": "4" * 64},
        "source_case_identities": [
            {
                "package_case_id": case_id,
                "source": {"material_family": material, "case_input_id": f"input_{case_id}", "simulation_case_id": f"simulation_{case_id}"},
                "design": {"design_kind": kind},
            }
            for case_id, kind in _design_kinds(source, material=material).items()
        ],
    }
    source.manifest_binding = datasets.contracts.identity.manifest_binding(manifest)
    return manifest


def test_steady_experiment_persists_dataset_partition_before_fitting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist the Dataset-owned membership before fitting Train-only normalizers."""
    task = _task()
    train = _SyntheticDataset(
        dataset_id="id_data",
        inputs=torch.arange(16, dtype=torch.float32).reshape(4, 1, 2, 2),
        outputs=torch.arange(16, dtype=torch.float32).reshape(4, 1, 2, 2),
        task_id=task.id,
        data_digest=task.data_contract_digest,
    )
    ood = _SyntheticDataset(
        dataset_id="ood_data",
        inputs=torch.arange(16, 32, dtype=torch.float32).reshape(4, 1, 2, 2),
        outputs=torch.arange(16, 32, dtype=torch.float32).reshape(4, 1, 2, 2),
        task_id=task.id,
        data_digest=task.data_contract_digest,
    )
    manifests = {
        "id_data": _bind(train, material="lentil", partition=_partition(train)),
        "ood_data": _bind(ood, material="chickpea", partition=_ood_partition(ood)),
    }
    training = datasets.runtime.training
    monkeypatch.setattr(experiments.config.loader, "validate_resolved_task_contract", lambda _config: task)

    def load_evidence(_task: str, dataset_id: str, **_kwargs: object) -> dict[str, Any]:
        return manifests[dataset_id]

    monkeypatch.setattr(training.package_manifest, "load_package_manifest_evidence", load_evidence)
    declared = {"material_ood": [_ASSIGNMENT], "parameter_ood": []}
    monkeypatch.setattr(training.package_manifest, "declared_evaluation_assignments", lambda *_args, **_kwargs: declared)

    def steady_dataset(dataset_id: str, **_kwargs: object) -> _SyntheticDataset:
        return {"id_data": train, "ood_data": ood}[dataset_id]

    monkeypatch.setattr(training, "_steady_dataset", steady_dataset)
    events: list[str] = []
    split_path = tmp_path / "run" / "split_indices.pt"
    split_path.parent.mkdir()

    def persist(split: Mapping[str, Any]) -> None:
        common.serialization.atomic_torch_save(split, split_path)
        events.append("persist")

    def fit(items: Any, **identity: Any) -> datasets.preprocessing.normalization.TrainScaling:
        assert split_path.is_file()
        persisted = datasets.preprocessing.splits.admit_split(torch.load(split_path, map_location="cpu", weights_only=True))
        assert persisted.train.index_values == (0, 1)
        assert persisted.validation.index_values == (2,)
        assert persisted.id_test.index_values == (3,)
        assert [part.index_values for part in persisted.material_ood] == [(0, 1, 2, 3)]
        assert len(list(items)) == len(persisted.train.index_values)
        events.append("fit")
        # The fixture source has one channel; the registered steady scaling only has to carry the fitted identity.
        return dataclasses.replace(steady_scaling((2, 2)), **identity)

    monkeypatch.setattr(datasets.preprocessing.normalization, "fit_steady_scaling", fit)
    create = training.create_dataloaders
    built_roles: list[set[str]] = []

    def record_roles(**kwargs: Any) -> Any:
        built = create(**kwargs)
        built_roles.append(set(built[1]))
        return built

    monkeypatch.setattr(training, "create_dataloaders", record_roles)
    config = {
        "task": task.id,
        "run": {"seed": 9},
        "data": {
            "train_dataset": "id_data",
            "material_ood_datasets": ["ood_data"],
            "train_subset": None,
            "evaluation_batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "spatial_stride": 1,
            "coarse_shares": {"stride_2": 1.0},
            "flow_reference": "pressure",
            "mirror": False,
        },
        "training": {"units_per_update": 2, "memory_batch": 2},
        "paths": {"dataset_root": str(tmp_path / "02_datasets")},
        "producer": _PRODUCER,
    }
    loaders = experiments.config.loader.create_dataloaders_from_config(
        config,
        seed_plan=experiments.run.build_seed_plan(9),
        split_persist_callback=persist,
    )
    assert events == ["persist", "fit"]
    loaders["train"].batch_sampler.begin_epoch(0)
    assert {grid for _, _, grid in loaders["train"].batch_sampler.order} == {2}  # the configured coarse share reaches the Train sampler
    # A training run gets Train and validation loaders only; ID-test and OOD stay membership in the saved split.
    assert {"train", "eval", "scaling_artifact"}.issubset(loaders)
    assert not set(loaders).intersection(_HELD_OUT_ROLES)
    assert loaders["split_indices"]["case_partition"] == manifests["id_data"]["case_partition"]
    # The held-out loaders exist only on an explicit request.
    held_out = experiments.config.loader.create_dataloaders_from_config(
        config,
        seed_plan=experiments.run.build_seed_plan(9),
        split_indices=loaders["split_indices"],
        scaling_artifact=loaders["scaling_artifact"],
        held_out_loaders=True,
    )
    assert held_out["id_test"] is not None
    assert held_out["material_ood"] is not None
    assert held_out["parameter_ood"] is None
    # The factory itself builds the held-out loaders only on that explicit request.
    assert built_roles == [{"eval"}, {"eval", *_HELD_OUT_ROLES}]


@pytest.mark.parametrize(("configured", "available", "effective"), [(8, 4, 4), (0, 4, 0)])
def test_dataloader_workers_never_exceed_the_cpus_available_to_the_process(
    configured: int,
    available: int,
    effective: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cap the configured worker count at the process affinity and report the cap only when it applies."""
    seen: dict[str, Any] = {}

    def create(**kwargs: Any) -> tuple[None, dict[str, None], None, dict[str, Any], dict[str, Any]]:
        seen.update(kwargs)
        return None, {"eval": None, "id_test": None, "material_ood": None, "parameter_ood": None}, None, {}, {}

    monkeypatch.setattr(experiments.config.loader, "validate_resolved_task_contract", lambda _config: _task())
    monkeypatch.setattr(datasets.runtime.training, "create_dataloaders", create)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(available)))
    config = {
        "task": "test_flow",
        "run": {"seed": 9},
        "data": {
            "train_dataset": "id_data",
            "material_ood_datasets": [],
            "train_subset": None,
            "evaluation_batch_size": 2,
            "num_workers": configured,
            "pin_memory": False,
            "persistent_workers": False,
            "spatial_stride": 1,
            "coarse_shares": None,
            "flow_reference": "pressure",
            "mirror": False,
        },
        "training": {"units_per_update": 2, "memory_batch": 2},
        "paths": {"dataset_root": str(tmp_path / "02_datasets")},
        "producer": _PRODUCER,
    }

    experiments.config.loader.create_dataloaders_from_config(config, seed_plan=experiments.run.build_seed_plan(9))

    assert seen["num_workers"] == effective
    capped = f"data workers {effective} of {configured} configured ({available} CPUs)"
    assert (capped in capsys.readouterr().out) is (effective < configured)
    assert config["data"]["num_workers"] == configured


def test_transient_training_factory_opens_only_the_training_dataset_and_builds_no_held_out_loader(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The transient factory opens the training package only and returns Train and validation loaders; ID-test stays split membership."""
    factory = datasets.runtime.transient_training.factory
    create = factory.create_dataset
    opened: list[str] = []

    def record_open(request: Any) -> Any:
        opened.append(request.dataset_id)
        return create(request)

    monkeypatch.setattr(factory, "create_dataset", record_open)
    loaders = datasets.runtime.transient_training.create_transient_training_loaders(
        train_dataset_id=transient_package["train_dataset"],
        material_ood_dataset_ids=[],
        train_subset=None,
        tensorizer=tensorizer_spec(),
        train_sampling=datasets.contracts.transient.TransientSamplingSpec(mode="one_step_transition"),
        time_steps_h=(1.0, 2.0),
        loader_settings=datasets.runtime.factory.LoaderSettings(batch_size=1, num_workers=0),
        units_per_update=2,
        memory_batch=1,
        coarse_shares={2: 1.0},
        time_step_shares={1.0: 1e-9, 2.0: 1 - 1e-9},
        model_sha256="a" * 64,
        storage_root=str(transient_package["root"]),
    )
    _close_dataset(loaders.train.dataset)
    _close_dataset(loaders.evaluation.dataset)
    sampler: Any = loaders.train.batch_sampler
    sampler.begin_epoch(0)
    assert {grid for _, _, grid in sampler.order} == {2}
    assert {key[0] for group in sampler.groups(1000) for key in group.keys} == {2.0}  # the 1 h items practically never take part

    assert set(opened) == {transient_package["train_dataset"]}
    assert not {field.name for field in dataclasses.fields(loaders)}.intersection(_HELD_OUT_ROLES)
    assert loaders.split["roles"]["id_test"]["case_ids"] == transient_package["case_partition"]["id_test"]


def test_transient_training_gets_one_scaling_for_both_parts_and_no_held_out_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient run gets a Train loader per part, the second under the scaling of the first, and validation; held-out loaders are refused."""
    raw = configs.transient_config()
    raw["training"]["units_per_update"] = 16  # one rollout window of 4 h at the step 0.25 h
    raw["data"].update(spatial_stride=2, coarse_shares={"stride_5": 0.5}, time_steps_h=[1, 0.25], time_step_shares={"dt_1": 0.7, "dt_0p25": 0.3})
    config = configs.resolve(raw)
    seed_plan = {"loader": 1, "worker": 2}
    monkeypatch.setattr(
        datasets.runtime.transient_training,
        "create_transient_training_loaders",
        lambda **_kwargs: pytest.fail("a refused held-out request loaded data"),
    )
    with pytest.raises(ValueError, match="held-out"):
        experiments.config.loader.create_dataloaders_from_config(config, seed_plan=seed_plan, held_out_loaders=True)

    built = SimpleNamespace(
        train="train",
        evaluation="validation",
        scaling="scaling",
        scaling_artifact={"fitted": True},
        split={},
        spatial_view={},
    )
    requests: list[dict[str, Any]] = []
    monkeypatch.setattr(datasets.runtime.transient_training, "create_transient_training_loaders", lambda **kwargs: requests.append(kwargs) or built)
    loaders = experiments.config.loader.create_dataloaders_from_config(config, seed_plan=seed_plan)
    normal, rollout = requests
    for requested in requests:
        assert (requested["spatial_stride"], requested["coarse_shares"]) == (2, {5: 0.5})
        assert requested["time_step_shares"] == {0.25: 0.3, 1.0: 0.7}
    assert (normal["train_sampling"].mode, normal["memory_batch"], normal["scaling_artifact"]) == ("one_step_transition", 2, None)
    assert rollout["train_sampling"].as_dict() == {"mode": "rollout_window", "rollout_length_h": 4.0}
    assert (rollout["memory_batch"], rollout["scaling_artifact"]) == (1, {"fitted": True})

    assert (loaders["train"], loaders["rollout"], loaders["eval"]) == ("train", "train", "validation")
    assert not set(loaders).intersection(_HELD_OUT_ROLES)


@pytest.mark.parametrize(
    ("field", "foreign"),
    [("dataset", {"dataset_id": "foreign"}), ("train_membership_digest", "b" * 64)],
)
def test_a_saved_transient_scaling_of_another_dataset_or_train_membership_is_refused(
    transient_package: dict[str, Any], field: str, foreign: Any
) -> None:
    """Admit the saved scaling of a run only under the identity that its split and configuration give."""
    sampling = datasets.contracts.transient.TransientSamplingSpec(mode="one_step_transition")
    loaders = datasets.runtime.transient_training.create_transient_training_loaders(
        train_dataset_id=transient_package["train_dataset"],
        material_ood_dataset_ids=[],
        train_subset=None,
        tensorizer=tensorizer_spec(),
        train_sampling=sampling,
        time_steps_h=(1.0,),
        loader_settings=datasets.runtime.factory.LoaderSettings(batch_size=1, num_workers=0),
        units_per_update=2,
        memory_batch=1,
        model_sha256="a" * 64,
        storage_root=str(transient_package["root"]),
    )
    for loader in (loaders.train, loaders.evaluation):
        _close_dataset(loader.dataset)
    config = {
        "task": "transient_drying",
        "task_contract": domain.tasks.registry.get_task("transient_drying").resolved_contract(),
        "data": {
            "train_dataset": transient_package["train_dataset"],
            "material_ood_datasets": [],
            "train_subset": None,
            "spatial_stride": 1,
            "coarse_shares": None,
            "mirror": False,
        },
        "model_inputs": model_inputs(),
        "temporal": {"temporal_conditioning": {"kind": "none"}, "sampling": sampling.as_dict()},
    }
    split = datasets.preprocessing.splits.admit_split(loaders.split)
    envelope = copy.deepcopy(loaders.scaling_artifact)

    admitted: Any = experiments.run._validate_saved_data_contract(config, split, envelope)
    assert admitted.digest == loaders.scaling.digest
    envelope["identity"][field] = foreign
    with pytest.raises(experiments.run.RunLifecycleError, match="Scaling artifact identity does not match"):
        experiments.run._validate_saved_data_contract(config, split, envelope)
