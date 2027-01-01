"""Run one small real study of each task from its search file to its summary, on the GPU where there is one.

Responsibilities:
  - Train and score one trial of each part and check that every grid and step the network fits is stored
  - Check that a trial that fits only after halving trains like one that fitted at once, and that one that never fits has no value
  - Check that no checkpoint outlives its scoring, also a failed one, and that no trial reads a test case

Design principles:
  - The search files are the maintained ones with fewer grids and smaller networks; training, scoring and database are the real ones

This module does NOT:
  - Check the order of draws, the value of a trial or the identity of a study, which the unit tests protect
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
import yaml
from support import configs
from support.synthetic_task import build_synthetic_selection_provenance, save_steady_package

from src import common, datasets, domain, learning
from src.analysis.evaluation import evaluation_score_runs as score_runs
from src.experiments.config import experiments_config_loader as loader
from src.experiments.tuning import experiments_tuning_space as spaces
from src.experiments.tuning import experiments_tuning_study as studies

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

pytestmark = pytest.mark.integration
_MAINTAINED = common.paths.get_project_root() / "configs" / "03_learning"
_GRID = (16, 16)
_DROPPED = {"grid_2", "grid_10", "step_4", "step_8", "rollout_share", "rollout_length"}  # what the small Dataset has no room for
_SMALL = {"width": {"low": 2, "high": 4, "step": 2}, "modes": {"low": 2, "high": 3, "step": 1}, "layers": {"low": 1, "high": 2, "step": 1}}
_NETWORK = {"n_modes": [2, 2], "hidden_channels": 2, "n_layers": 1}
_POLICY, _GPU = ("auto", studies.REFERENCE_CARD) if torch.cuda.is_available() else ("cpu", None)


def _write_tree(task: str, family: str, *, trials: int, base: Mapping[str, Any], own: Mapping[str, Any] | None = None) -> Path:
    """Write the maintained configs of one architecture as a tree of small networks and trainings and return its search file."""
    source, tree = _MAINTAINED / task, common.paths.get_project_root() / "configs" / "03_learning" / task
    raw = loader.load_yaml(source / "search.yaml")
    others = {path.stem for path in (source / "networks").glob("*.yaml")} - {family}
    for block in (raw["grid_cost"], raw["judgement"], raw["fixed"], raw["part_1"], raw["part_2"], *raw["card_seconds"].values()):
        for other in others:
            del block[other]
    common_ranges = raw["part_1"]["common"]
    raw["part_1"]["common"] = {name: entry for name, entry in common_ranges.items() if name not in _DROPPED}
    raw["part_1"][family] |= {**_SMALL, **(own or {})}
    raw["grid_cost"][family] = {1: 1.0, 2: 1.0, 5: 1.0}
    raw["reference_length"] = 16
    raw["trials"] = {"length_share": 0.5, "part_1": trials, "start_share": 1.0, "part_2": 1, "part_2_networks": 1}
    raw["judgement"]["measure"] = "mean_error"  # the one validation case may well be lost by such a network
    small = {"run": {"device": _POLICY}, "data": {"num_workers": 0, "persistent_workers": False}, "tracking": {"wandb": {"mode": "disabled"}}}
    network = loader.load_yaml(source / "networks" / f"{family}.yaml")
    network["model"]["params"] |= _NETWORK
    configs.write_yaml(tree / "base.yaml", loader.deep_merge(loader.deep_merge(loader.load_yaml(source / "base.yaml"), small), base))
    configs.write_yaml(tree / "networks" / f"{family}.yaml", network)
    physics = loader.load_yaml(source / "physics.yaml")
    if task == "transient_drying":
        physics["loss"]["physics"] |= {"interior_crop": 1, "start_h": {"dt_1": 0, "dt_2": 0, "dt_4": 0, "dt_8": None}}
    configs.write_yaml(tree / "physics.yaml", physics)
    return configs.write_yaml(tree / "search.yaml", raw)


def _publish_flow_dataset(root: Path) -> str:
    """Publish four synthetic flow cases, two of them Train and one validation, on the grid shape of the drying cases."""
    task, case_ids = domain.tasks.registry.get_task("steady_flow"), [f"flow_{index}" for index in range(4)]
    provenance = build_synthetic_selection_provenance(dataset_name="flow", sample_ids=case_ids, material_role="id")
    provenance["grid"] = {**provenance["grid"], "shape": list(_GRID)}
    count = len(task.input_names)
    fields = torch.rand((4, count + len(task.output_names), *_GRID), generator=torch.Generator().manual_seed(3))
    axis = torch.linspace(0.0, 1.0, _GRID[0])
    fields[:, task.input_names.index("y")], fields[:, task.input_names.index("x")] = torch.meshgrid(axis, axis, indexing="ij")
    sources = provenance["source_case_identities"]
    payload = datasets.contracts.identity.build_training_dataset_payload(
        task=task,
        dataset_id="flow",
        sample_ids=case_ids,
        source_selection_identity={"schema_kind": "dataset_source_selection", "source_cases": sources},
        source_metadata=[
            {"case_id": own, "simulation_case_id": source["source"]["simulation_case_id"], "material_family": "lentil", "parameters": {"a": 1.0}}
            for own, source in zip(case_ids, sources, strict=True)
        ],
        source_provenance=provenance,
        inputs=fields[:, :count].clone(),
        outputs=fields[:, count:].clone(),
    )
    save_steady_package(root / "02_datasets", payload)
    return "flow"


class _Room:
    """Let an update of more than ``items`` at once run out of memory, and record the cases the scoring reads."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, items: int) -> None:
        """Bound the updates and watch the stored cases."""
        self.items = items
        self.read: set[str] = set()
        loop, dataset = learning.training.loop, datasets.runtime.transient.TransientPhysicalDataset
        train, read = loop.train_update_groups, dataset.read_stored_case

        def bounded(model: Any, part: Any, *arguments: Any, **options: Any) -> Any:
            if part.sampler.memory_batch > self.items:
                message = "synthetic"
                raise torch.cuda.OutOfMemoryError(message)
            return train(model, part, *arguments, **options)

        def recorded(opened: Any, case_id: str) -> Any:
            self.read.add(case_id)
            return read(opened, case_id)

        monkeypatch.setattr(loop, "train_update_groups", bounded)
        monkeypatch.setattr(dataset, "read_stored_case", recorded)


def _summary(study: studies.Study) -> dict[str, Any]:
    """Return the published summary."""
    return json.loads((study.folder / studies.SUMMARY_FILENAME).read_text(encoding="utf-8"))


def _assert_scored(study: studies.Study, trial: Mapping[str, Any]) -> dict[str, Any]:
    """Check one scored trial and its folder and return the config it trained."""
    (folder,) = (study.folder / "trials").glob(f"{trial['number']:04d}__*")
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    steps = config["data"].get("time_steps_h", [None])
    assert [(own["stride"], own["step_h"]) for own in trial["predictions"]] == [(stride, step) for stride in (1, 5) for step in steps]
    assert all(np.isfinite(own["mean_error"]) and own["seconds"] > 0 and own["gpu"] == _GPU for own in trial["predictions"])
    assert all(own["two_core_seconds"] > 0 for own in trial["predictions"])
    assert trial["value"] in {own["seconds"] for own in trial["predictions"]}
    assert {json.loads(path.read_text(encoding="utf-8"))["identity"]["role"] for path in (folder / "scores").glob("*.json")} == {"validation"}
    assert json.loads((folder / "summary.json").read_text(encoding="utf-8"))["status"] == "completed"
    assert not list(study.folder.rglob("*.pt.*")) + list(study.folder.rglob("*checkpoint.pt"))
    return config


@pytest.fixture
def package(transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Return the small drying Dataset, on whose grid the search spaces build their networks; any card counts as the largest one."""
    card = studies._card
    monkeypatch.setenv("STORAGE_ROOT", str(transient_package["root"]))
    monkeypatch.setattr(spaces, "_FULL_GRID", _GRID)
    monkeypatch.setattr(studies, "_card", lambda *arguments: replace(card(*arguments), largest=True))
    return transient_package


@pytest.mark.parametrize("family", ["fno", "rno"])
def test_a_drying_study_trains_and_scores_every_trial_of_both_parts(package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """
    With physics loss and a rollout part: a draw that never fits, one whose scoring fails and is repeated, then the trial of part 2.

    The repeat has room for one item at a time and trains the same weights as the draw it repeats, which had room for all.
    """
    base = {"training": {"rollout": {"length_h": 2}}}
    own = {"update": {"low": 0, "high": 2, "step": 1}, **({"memory_window": {"low": 1, "high": 5, "step": 1}} if family == "rno" else {})}
    if family == "fno":
        own["update"] = {"low": 1, "high": 5, "step": 1}
    path = _write_tree("transient_drying", family, trials=2, base=base, own=own)
    study = studies.load_study(path, family=family, physics=True, train_dataset=package["train_dataset"])
    room = _Room(monkeypatch, items=0)
    assert studies.run_study(study, n_trials=1)["without_value"] == 1

    def fail(*_arguments: Any, **_options: Any) -> Any:
        message = "synthetic"
        raise ValueError(message)

    room.items = 64
    with monkeypatch.context() as context:
        context.setattr(score_runs, "score_predictions", fail)
        with pytest.raises(ValueError, match="synthetic"):
            studies.run_study(study)
    assert not list(study.folder.rglob("*checkpoint.pt"))
    room.items = 1
    assert studies.run_study(study)["remaining"] == 0

    trials = _summary(study)["trials"]
    assert [trial["status"] for trial in trials] == ["no_room", "failed", "scored"]
    config = _assert_scored(study, trials[2])
    assert (config["training"]["memory_batch"], config["training"]["rollout"]["memory_batch"]) == (1, 1)
    losses = []
    for number in (1, 2):
        (folder,) = (study.folder / "trials").glob(f"{number:04d}__*")
        losses.append(json.loads((folder / "summary.json").read_text(encoding="utf-8"))["best_metric"])
    assert losses[1] == pytest.approx(losses[0], rel=1e-4)

    second = replace(study, part=2)
    assert studies.run_study(second)["scored"] == 1
    summary = _summary(second)
    assert [network["trial"] for network in summary["networks"]] == [2]
    trained = _assert_scored(second, summary["trials"][0])
    assert trained["model"]["params"]["n_modes"] == config["model"]["params"]["n_modes"]
    assert trained["scheduler"]["kind"] == summary["trials"][0]["params"]["scheduler"]
    assert room.read
    assert room.read.isdisjoint(package["case_partition"]["id_test"])


def test_a_flow_study_scores_its_networks_by_the_drying_on_their_airflow(package: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Both parts end with a value on the validation cases of the drying Dataset."""
    path = _write_tree("steady_flow", "fno", trials=1, base={"training": {"memory_batch": 4}})
    dataset = _publish_flow_dataset(package["root"])
    room = _Room(monkeypatch, items=1)
    # The synthetic flow cases share no grid coordinates with the drying cases, which the airflow service's own tests require.
    monkeypatch.setattr(learning.inference.airflow, "_require_train_evidence", lambda *_arguments, **_options: None)

    study = studies.load_study(path, family="fno", train_dataset=dataset, drying_dataset=package["train_dataset"])
    for part in (study, replace(study, part=2)):
        assert studies.run_study(part)["scored"] == 1
        config = _assert_scored(part, _summary(part)["trials"][0])
        assert config["training"]["memory_batch"] == 1
    assert room.read
    assert room.read.isdisjoint(package["case_partition"]["id_test"])
