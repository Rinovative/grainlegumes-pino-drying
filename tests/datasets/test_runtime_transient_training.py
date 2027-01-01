"""Protect transient runtime items at chosen model steps and the training Dataset assembly.

Responsibilities:
  - Check that the persisted Dataset contract names the tensors a runtime item carries
  - Check pairs at every origin, disjoint complete offset chains, chain-bound windows, boundary rows, and the absence
    of the regular tail and the exact stop as transitions on a quarter-hour Dataset viewed at 0.25, 0.5 and 1 h
  - Check the pairs of several steps, unique sample ids, step-homogeneous microbatches, and the units each sampling counts
  - Check refused steps, sampling durations and views, refused views that lose a case or every Train unit at a
    step, zero-offset validation trajectories, the step-independent stored-case view, and view-preserving case
    selection
  - Check that HDF5 and PT-shard runtimes materialize the same items and stored cases from one published hourly
    package and from one published quarter-hour package at two steps on a strided grid, and that an item on every n-th
    node is that of the coarser view
  - Check that the Train loader reads ahead in order in one thread that ends with the iteration
  - Check design-kind partitions, Train subsets, spatial views, loaders, and the step-independent opening of
    material-OOD Datasets after their declared assignments

Design principles:
  - The in-memory Datasets are case indexes and shards served through the real runtime constructor;
    stored state values encode their stored position, so every item shows which states it carries
  - The quarter-hour package runs the fake-COMSOL Generation and the Dataset builder once per module
  - Case splits precede pair expansion; role leakage is the shared split contract's test

This module does NOT:
  - Train transient models or alter canonical source cases
  - Test the shared split schema or scaling cache, which both tasks share
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import os
import pickle
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import torch
import yaml
from support import generation_fixtures
from support.generation_fixtures import successful_source_case
from support.scaling import tensorizer_spec
from support.synthetic_task import UnitItems
from support.transient_package import assert_same_stored_case, patch_dataset_producer_evidence, read_source_case
from torch.utils.data import Dataset

from src import common, domain, generation
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_partition as partition
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.datasets.contracts import dataset_contracts_views as views
from src.datasets.contracts.dataset_contracts_transient import EVALUATION_SAMPLING, TransientSamplingSpec
from src.datasets.packages import dataset_packages_builder as builder
from src.datasets.packages import dataset_packages_selection as selection
from src.datasets.packages import dataset_packages_trajectory as trajectory
from src.datasets.runtime import dataset_runtime_factory as factory
from src.datasets.runtime import dataset_runtime_transient as transient
from src.datasets.runtime import dataset_runtime_transient_training as training

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


_CASES = {
    "lentil_t0": ("lentil", "train"),
    "lentil_t1": ("lentil", "train"),
    "lentil_v0": ("lentil", "validation"),
    "lentil_s0": ("lentil", "test"),
    "lentil_p0": ("lentil", "parameter_ood"),
    "chickpea_t0": ("chickpea", "train"),
    "chickpea_t1": ("chickpea", "train"),
    "chickpea_v0": ("chickpea", "validation"),
    "chickpea_s0": ("chickpea", "test"),
    "wheat_s0": ("wheat", "test"),
}
_MATERIALS = {case_id: material for case_id, (material, _kind) in _CASES.items()}
_KINDS = {case_id: kind for case_id, (_material, kind) in _CASES.items()}
_ROLES = {"lentil": "id", "chickpea": "id", "wheat": "ood"}

_INTERVAL = 0.25
# Hourly knots with a startup-ramp node at 0.5 h; the step mean differs from the endpoint average across the kinks.
_SCHEDULE = np.asarray([[0.0, 290.0, 0.010], [0.5, 320.0, 0.012], [1.0, 330.0, 0.011], [2.0, 325.0, 0.015], [3.0, 318.0, 0.013]])
_T_AMB = 293.0
# Case "a" holds 0 to 2.5 h and an exact stop at 2.6 h; case "b" ends regularly at 2 h.
_STORED = {"a": (11, 2.6), "b": (9, None)}
# In-memory Datasets by ID: stored interval and cases. "roles" holds one quarter-hour case per ID role, four for validation
# and a test case too short for any step, and "hourly" one held-out case on another stored clock, for the training-loader assembly.
_DATASETS: dict[str, tuple[float, dict[str, tuple[int, float | None]]]] = {
    "quarter": (_INTERVAL, _STORED),
    "roles": (_INTERVAL, {**dict.fromkeys(("t", "v0", "v1", "v2", "v3"), (9, None)), "s": (1, None)}),
    "hourly": (1.0, {"w": (3, None)}),
}
_ONE_STEP = TransientSamplingSpec(mode="one_step_transition")


def _record(case_id: str, count: int, stop: float | None, interval: float) -> dict[str, Any]:
    return {
        "package_case_id": case_id,
        "simulation_case_id": f"simulation_{case_id}",
        "case_input_id": f"input_{case_id}",
        "source_batch_id": "batch",
        "source_simulation_profile": "transient_drying",
        "material_family": "lentil",
        "stored_state_count": count,
        "stored_interval_h": interval,
        "t_stop_exact": (count - 1) * interval if stop is None else stop,
        "irregular_stop_time": stop,
    }


def _case_payload(case_index: int, record: dict[str, Any]) -> dict[str, Any]:
    """Return one shard case whose state values are ``100 * case_index + stored position``."""
    count, stop = record["stored_state_count"], record["irregular_stop_time"]
    states = (torch.arange(count, dtype=torch.float32) + 100.0 * case_index)[:, None, None, None].expand(count, 4, 3, 3).contiguous()
    return {
        "case_index": case_index,
        "case_record": copy.deepcopy(record),
        "states": states,
        "views": {},
        "state_time": torch.arange(count, dtype=torch.float64) * record["stored_interval_h"],
        "static": torch.zeros(7, 3, 3),
        "scalars": torch.zeros(9),
        "T_amb": _T_AMB,
        "schedule_nodes": torch.from_numpy(_SCHEDULE.copy()),
        "exact_stop_time": stop,
        "exact_stop_state": None if stop is None else torch.full((4, 3, 3), -1.0),
    }


def _in_memory_dataset(dataset_id: str) -> dict[str, Any]:
    """Return the case index, the single shard and the shard receipt of one in-memory Dataset."""
    interval, stored = _DATASETS[dataset_id]
    records = [_record(case_id, count, stop, interval) for case_id, (count, stop) in stored.items()]
    digest = hashlib.sha256(dataset_id.encode()).hexdigest()
    contract = transient_contract.TRANSIENT_STEP_CONTRACT
    return {
        "index": {
            "dataset_id": dataset_id,
            "dataset_name": dataset_id,
            "index_digest": digest,
            "configured_regular_horizon": {"value": 3.0, "unit": contract.time_unit, "source": contract.temporal.configured_horizon_source},
            "stored_interval_h": interval,
            "cases": records,
        },
        "shard": {"cases": [_case_payload(position, record) for position, record in enumerate(records)]},
        "receipt": {
            "index_digest": digest,
            "shards": [{"filename": "shard_00000.pt"}],
            "case_locator": {record["package_case_id"]: {"shard_index": 0, "case_position": position} for position, record in enumerate(records)},
        },
    }


@pytest.fixture
def quarter_hour(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., transient.TransientPTShardDataset]:
    """Serve the in-memory Datasets (the quarter-hour one by default) through the real PT runtime constructor."""
    stored = {dataset_id: _in_memory_dataset(dataset_id) for dataset_id in _DATASETS}
    loads: list[int] = []

    def load_payload(dataset_id: str, shard_index: int, **_kwargs: Any) -> dict[str, Any]:
        loads.append(shard_index)
        return stored[dataset_id]["shard"]

    monkeypatch.setattr(transient.trajectory, "load_transient_case_index", lambda path: copy.deepcopy(stored[Path(path).stem]["index"]))
    monkeypatch.setattr(transient.transient_shards, "load_transient_shard_receipt", lambda dataset_id, **_kwargs: stored[dataset_id]["receipt"])
    monkeypatch.setattr(transient.transient_shards, "load_transient_shard_payload", load_payload)
    monkeypatch.setattr(transient.transient_shards, "transient_shard_directory", lambda *_args, **_kwargs: tmp_path)

    def open_view(
        sampling: TransientSamplingSpec = _ONE_STEP,
        time_steps_h: tuple[float, ...] | None = (1.0,),
        *,
        dataset_id: str = "quarter",
        **kwargs: Any,
    ) -> transient.TransientPTShardDataset:
        dataset = transient.TransientPTShardDataset(
            f"{dataset_id}.json", sampling=sampling, time_steps_h=time_steps_h, source_root=tmp_path, **kwargs
        )
        dataset.loads = loads  # type: ignore[attr-defined]
        return dataset

    return open_view


@pytest.fixture(scope="module")
def quarter_hour_package(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """
    Publish one Dataset of two fake-COMSOL Sources stored every 0.25 h up to 2 h over hourly schedule knots.

    The output clock is authored apart from the knot clock, so stored times lie between schedule nodes; the cases
    reach their configured horizon without an exact stop. The reference stored case is read at the parity stride.
    """
    root = tmp_path_factory.mktemp("quarter-hour-package")
    storage, project, solver = root / "storage", root / "project", root / "solver"
    solver.mkdir()
    executable = generation_fixtures.write_fake_comsol(solver)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        monkeypatch.setenv("GENERATION_GIT_COMMIT", "a" * 40)
        monkeypatch.setenv("STORAGE_ROOT", str(storage))
        monkeypatch.setenv("PROJECT_ROOT", str(project))
        monkeypatch.setenv("FAKE_COMSOL_TRANSIENT_TIME_MODE", "configured_horizon")
        monkeypatch.setenv("PATH", f"{solver}{os.pathsep}{os.environ.get('PATH', os.defpath)}")
        patch_dataset_producer_evidence(monkeypatch)
        config_path, _template = generation_fixtures.make_generation_config_factory(project)(
            simulation_profile="transient_drying", executable=Path(executable.name), natural_count=2
        )
        common_path = config_path.parent / "common.yaml"
        clocks = yaml.safe_load(common_path.read_text(encoding="utf-8"))
        clocks["schedule_time"] = copy.deepcopy(clocks["time"])
        clocks["schedule_time_provenance"] = copy.deepcopy(clocks["time_provenance"])
        clocks["time"].update(stop=2.0, interval=0.25)
        common_path.write_text(yaml.safe_dump(clocks, sort_keys=False), encoding="utf-8")
        campaign = generation.cases.config.load_campaign_config(config_path)
        generation.lifecycle.create_campaign(campaign, storage_root=storage)
        input_sources: dict[str, dict[str, Any]] = {}
        for batch in campaign.batches:
            inputs = generation.cases.input_generation.generate_input_cases(batch, len(batch.case_indices), storage_root=storage)
            for case_index in batch.case_indices:
                successful_source_case(campaign.source_name, batch, case_index, storage, root / "work")
            input_sources[batch.batch_name] = {
                "input_generation_id": inputs.input_generation_id,
                "source_git_commit": "a" * 40,
                "case_indices": list(batch.case_indices),
            }
        run_id = generation.campaign.campaign_run_id(campaign, git_commit="a" * 40)
        evidence = generation.publication.campaign_evidence
        run_directory = evidence.campaign_run_directory(run_id, storage_root=storage)
        run_directory.mkdir(parents=True, exist_ok=True)
        run_manifest = generation.campaign._new_campaign_manifest(
            campaign,
            run_id=run_id,
            requested_commit="a" * 40,
            run_directory=run_directory,
            scheduler_log_directory=root / "logs",
            storage_root=storage,
            input_sources=input_sources,
        )
        common.serialization.atomic_write_json(evidence.campaign_run_manifest_path(run_id, storage_root=storage), run_manifest)
        rows = generation.publication.catalog.list_campaign_cases("transient_drying", campaign.source_name, storage_root=storage)
        request = {
            "schema_kind": selection.SELECTION_SCHEMA_KIND,
            "source_task": "transient_drying",
            "dataset_name": "quarter_hour_parity",
            "dataset_view": "transient_drying",
            "selection": {"kind": "exact"},
            "source_cases": [{key: row[key] for key in selection.SOURCE_REFERENCE_ORDER} for row in rows],
        }
        published = builder.build_dataset_selection(request, storage_root=storage, material_roles={"lentil": "id"})
    index = trajectory.load_transient_case_index(Path(published["payload_path"]))
    assert (index["stored_interval_h"], [case["stored_state_count"] for case in index["cases"]]) == (0.25, [9, 9])
    return {"root": storage, "train_dataset": published["dataset_id"], "expected_case": read_source_case(storage, index, 0, spatial_stride=2)}


def _pairs(dataset: transient.TransientPhysicalDataset) -> list[tuple[int, float, int, int]]:
    """Return every ``(case, step, start, end)`` pair the items of a view supervise, with repeats."""
    return [
        (reference.case_index, reference.time_step_h, start, end)
        for reference in dataset.item_references
        for start, end in zip(reference.positions[:-1], reference.positions[1:], strict=True)
    ]


def test_the_persisted_contract_names_exactly_the_tensors_a_runtime_item_carries() -> None:
    """The Dataset contract lists every field group of a runtime item; the reference is the stored next state over the state fields."""
    payload = transient_contract.transient_contract_payload()
    field_groups = {name for name, value in payload.items() if isinstance(value, list)}
    assert field_groups | {"time", "metadata"} == set(transient.TransientItem.__annotations__)
    assert payload["next_state"] == payload["state"]
    ((name, _purpose, fields),) = [group for group in views.sample_tensor_groups("transient_drying") if group[1] == "target"]
    assert name == "next_state"
    assert [(field.name, field.unit) for field in fields] == [(field["name"], field["unit"]) for field in payload["state"]]


@pytest.mark.parametrize("step", [0.25, 1.0])
def test_pairs_start_at_every_stored_state_and_never_reach_the_tail_or_the_exact_stop(
    quarter_hour: Callable[..., transient.TransientPTShardDataset], step: float
) -> None:
    """
    Every stored state with a successor one step later is an origin: ``count - stride`` pairs per case.

    The 1 h view of case a (0 to 2.5 h) has no pair from 1.75 h on, because no stored state lies one
    step later; the exact stop at 2.6 h is never a pair end. Items carry the stored states at their
    positions, float64-derived times, and the schedule's boundary rows at those times.
    """
    dataset = quarter_hour(time_steps_h=(step,))
    stride = round(step / _INTERVAL)
    counts = {case_index: _STORED[case_id][0] for case_index, case_id in enumerate(_STORED)}
    assert len(dataset) == sum(count - stride for count in counts.values())
    for case_index, count in counts.items():
        starts = [reference.positions[0] for reference in dataset.item_references if reference.case_index == case_index]
        assert starts == list(range(count - stride))
    schedule = domain.time_axis.PiecewiseLinearSchedule(_SCHEDULE[:, 0], _SCHEDULE[:, 1:])
    for index, reference in enumerate(dataset.item_references):
        item = dataset[index]
        start, end = reference.positions
        assert float(item["state"][0, 0, 0]) == 100.0 * reference.case_index + start
        assert float(item["next_state"][0, 0, 0]) == 100.0 * reference.case_index + end
        assert (float(item["time"]["t_n"]), float(item["time"]["t_n_plus_1"])) == (start * _INTERVAL, end * _INTERVAL)
        assert float(item["time"]["dt"]) == pytest.approx(step, abs=1e-7)
        expected = transient_contract.boundary_rows(schedule, start * _INTERVAL, end * _INTERVAL, T_amb=_T_AMB)
        torch.testing.assert_close(item["boundary"], torch.from_numpy(expected).to(torch.float32))
        assert item["boundary"].shape == (len(transient_contract.TRANSIENT_STEP_CONTRACT.step_boundary_conditioning),)
        metadata = item["metadata"]
        assert (metadata["time_step_h"], metadata["stride"], metadata["chain_offset"]) == (step, stride, start % stride)
        assert (metadata["time_index_n"], metadata["time_index_n_plus_1"], metadata["rollout_length"]) == (start, end, 1)
        assert float(item["time"]["t_n_plus_1"]) <= (counts[reference.case_index] - 1) * _INTERVAL < 2.6


def test_chains_are_disjoint_and_complete_and_windows_never_cross_them(quarter_hour: Callable[..., transient.TransientPTShardDataset]) -> None:
    """At 1 h case a forms four offset chains; chains and windows hold the one-step pairs once each, and every window stays on one chain."""
    one_step = set(_pairs(quarter_hour(time_steps_h=(1.0,))))
    trajectories = quarter_hour(TransientSamplingSpec(mode="trajectory"), time_steps_h=(1.0,))
    chained = _pairs(trajectories)
    assert len(chained) == len(set(chained)) == len(one_step)
    assert set(chained) == one_step
    assert [reference.positions for reference in trajectories.item_references if reference.case_index == 0] == [
        (0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7),
    ]  # fmt: skip
    item = trajectories[0]
    assert item["next_state"].shape == (2, 4, 3, 3)
    assert item["next_state"][:, 0, 0, 0].tolist() == [4.0, 8.0]  # the stored states after the origin 0, at positions 4 and 8 of case 0
    assert item["boundary"].shape == (2, 7)
    assert item["time"]["dt"].tolist() == [1.0, 1.0]

    sampling = TransientSamplingSpec(mode="rollout_window", rollout_length_h=1.0)
    for step in (0.25, 0.5):
        windows = quarter_hour(sampling, time_steps_h=(step,))
        stride = round(step / _INTERVAL)
        for reference in windows.item_references:
            assert all(later - earlier == stride for earlier, later in zip(reference.positions, reference.positions[1:], strict=False))
            assert reference.positions[0] % stride == reference.chain_offset
        assert sorted(_pairs(windows)) == sorted(_pairs(quarter_hour(time_steps_h=(step,))))
        sample_ids = [windows._sample_id(reference) for reference in windows.item_references]
        assert len(sample_ids) == len(set(sample_ids))


def test_a_multi_step_view_holds_the_pairs_of_every_step_and_keeps_microbatches_on_one_step(
    quarter_hour: Callable[..., transient.TransientPTShardDataset],
) -> None:
    """
    A 0.25 h and 1 h view holds the pairs of both steps; sample ids stay unique across steps and offsets.

    One sampler counts whole chains of both steps as single units and rollout windows in transitions; a
    microbatch holds chains of one step, longest first.
    """
    one_step = quarter_hour(time_steps_h=(0.25, 1.0))
    assert len(one_step) == (10 + 8) + (7 + 5)
    sample_ids = [one_step._sample_id(reference) for reference in one_step.item_references]
    assert len(set(sample_ids)) == len(sample_ids)

    sampling = TransientSamplingSpec(mode="trajectory", rollout_length_h=2.0)
    chains = quarter_hour(sampling, time_steps_h=(0.25, 1.0))
    sampler = training._unit_sampler(chains, units_per_update=8, memory_batch=4, seed=0)
    assert (sampler.unit_kind, sampler.size) == ("trajectory", len(chains))
    assert set(chains.item_unit_keys()) == {(0.25, 10), (0.25, 8), (1.0, 2), (1.0, 1)}
    sampler.begin_epoch(0)
    planned = [[(group.keys[p][0], group.lengths[p]) for p in batch] for group in sampler.groups(30) for batch in group.microbatches]  # type: ignore[index]
    assert all(len({step for step, _ in batch}) == 1 and batch == sorted(batch, reverse=True) for batch in planned)
    assert max(len(set(batch)) for batch in planned) > 1  # chains of different length share a microbatch
    windows = quarter_hour(TransientSamplingSpec(mode="rollout_window", rollout_length_h=2.0), time_steps_h=(0.25, 1.0))
    counted = training._unit_sampler(windows, units_per_update=8, memory_batch=4, seed=0)
    assert (counted.unit_kind, counted.size) == ("transition", 30)


def test_validation_views_hold_one_zero_offset_trajectory_per_case_and_step(quarter_hour: Callable[..., transient.TransientPTShardDataset]) -> None:
    """Validation and evaluation start at t = 0 on every trained step; shifted chains are training units only."""
    validation = quarter_hour(EVALUATION_SAMPLING, time_steps_h=(0.25, 0.5, 1.0), chain_view="zero_offset")
    assert [(reference.case_index, reference.time_step_h, reference.positions) for reference in validation.item_references] == [
        (case_index, step, tuple(range(0, count, round(step / _INTERVAL))))
        for case_index, (count, _stop) in enumerate(_STORED.values())
        for step in (0.25, 0.5, 1.0)
    ]
    assert {reference.chain_offset for reference in validation.item_references} == {0}


def test_a_case_takes_part_at_the_steps_that_fit_into_it(quarter_hour: Callable[..., transient.TransientPTShardDataset]) -> None:
    """
    Case b ends at 2 h, so a 2.5 h step holds no transition of it: b takes part at 0.25 h alone, and the view counts it.

    A view whose cases all end before a step is refused, else that step would silently miss from training or validation.
    """
    for sampling, chain_view in ((_ONE_STEP, "every_offset"), (EVALUATION_SAMPLING, "zero_offset")):
        view = quarter_hour(sampling, time_steps_h=(0.25, 2.5), chain_view=chain_view)
        assert {(reference.case_index, reference.time_step_h) for reference in view.item_references} == {(0, 0.25), (0, 2.5), (1, 0.25)}
        assert view.short_cases == {2.5: 1}
    with pytest.raises(ValueError, match=r"cases \['b'\] of Dataset 'quarter' form no one_step_transition item at the model steps \[2\.5\] h"):
        quarter_hour(time_steps_h=(0.25, 2.5), case_ids=("b",))


@pytest.mark.parametrize(
    ("sampling", "time_steps_h", "chain_view", "error", "match"),
    [
        (_ONE_STEP, (0.3,), "every_offset", ValueError, "not a whole multiple of the stored interval"),
        (_ONE_STEP, (1.0, 0.25), "every_offset", ValueError, "distinct steps in ascending order"),
        (_ONE_STEP, (1.0,), "zero_offset", ValueError, "zero-offset chain view selects whole trajectories"),
        (None, (1.0,), "every_offset", TypeError, "explicit transient_sampling"),
        (
            TransientSamplingSpec(mode="trajectory", rollout_length_h=1.5),
            (1.0,),
            "every_offset",
            ValueError,
            "rollout_length_h of 1.5 h is not a whole multiple of the step 1.0 h",
        ),
    ],
    ids=("step-off-the-stored-clock", "unsorted-steps", "zero-offset-pairs", "no-sampling", "truncation-off-the-step"),
)
def test_runtime_refuses_steps_off_the_stored_clock_and_malformed_views(
    quarter_hour: Callable[..., transient.TransientPTShardDataset],
    sampling: TransientSamplingSpec | None,
    time_steps_h: tuple[float, ...],
    chain_view: str,
    error: type[Exception],
    match: str,
) -> None:
    """
    A model step must be a whole multiple of the Dataset's stored interval; steps are canonical, views explicit.

    Every sampling duration must be whole model calls at every step, also a trajectory truncation that no item
    placement reads.
    """
    with pytest.raises(error, match=match):
        quarter_hour(sampling, time_steps_h=time_steps_h, chain_view=chain_view)


def test_a_steady_request_takes_no_transient_view_setting() -> None:
    """Steady requests refuse model steps before any manifest is read; transient items need steps (stored-case view test)."""
    with pytest.raises(ValueError, match="cannot include transient_sampling, time_steps_h"):
        factory.DatasetRequest(dataset_id="any", dataset_view="steady_flow", time_steps_h=(1.0,))


def test_the_stored_case_view_is_step_independent(quarter_hour: Callable[..., transient.TransientPTShardDataset]) -> None:
    """
    The scaling input yields each selected case once as the same stored case at any step list.

    A view without steps reads stored cases but refuses items; the exact stop stays stored evidence.
    """
    stored_only = quarter_hour(time_steps_h=None)
    with pytest.raises(RuntimeError, match="reads stored cases only"):
        len(stored_only)
    progress: list[tuple[int, int]] = []
    reference = list(stored_only.iter_stored_cases(progress_callback=lambda done, total: progress.append((done, total))))
    assert [case.package_case_id for case in reference] == ["a", "b"]
    assert progress == [(1, 1)]
    assert reference[0].exact_stop_time == 2.6
    for steps in ((0.25,), (0.5, 1.0)):
        for observed, expected in zip(quarter_hour(time_steps_h=steps).iter_stored_cases(), reference, strict=True):
            assert_same_stored_case(observed, expected)
    assert_same_stored_case(stored_only.read_stored_case("b"), reference[1])
    with pytest.raises(ValueError, match="not selected"):
        transient.select_transient_cases(quarter_hour(time_steps_h=None), ("a",)).read_stored_case("b")


def test_case_selection_keeps_the_view_and_lists_cases_in_dataset_order(quarter_hour: Callable[..., transient.TransientPTShardDataset]) -> None:
    """A selection keeps backend, sampling, steps, chain view and stride, binds the manifest, and closes its source."""
    source = quarter_hour(EVALUATION_SAMPLING, time_steps_h=(0.5, 1.0), chain_view="zero_offset", spatial_stride=2)
    binding = cast("Any", object())
    source.manifest_binding = binding
    source._load_shard(0)
    selected = transient.select_transient_cases(source, ("b", "a"))
    assert isinstance(selected, transient.TransientPTShardDataset)
    assert selected.stored_case_ids == ("a", "b")
    assert (selected.sampling, selected.time_steps_h, selected.chain_view, selected.spatial_stride) == (
        EVALUATION_SAMPLING,
        (0.5, 1.0),
        "zero_offset",
        2,
    )
    assert selected.manifest_binding is binding
    assert source._shard_cache == {}
    assert selected[0]["state"].shape == (4, 2, 2)
    with pytest.raises(ValueError, match="available in this runtime"):
        transient.select_transient_cases(transient.select_transient_cases(selected, ("a",)), ("b",))


def test_pt_dataset_keeps_every_opened_shard_mapped_per_process(quarter_hour: Callable[..., transient.TransientPTShardDataset]) -> None:
    """Item reads and stored-case iteration load a shard once; a worker copy maps it anew."""
    dataset = quarter_hour(time_steps_h=(0.25,))
    loads = dataset.loads  # type: ignore[attr-defined]
    for index in (0, 12, 1):
        dataset[index]
    list(dataset.iter_stored_cases())
    assert loads == [0]
    worker = pickle.loads(pickle.dumps(dataset))  # noqa: S301 -- the test's own object
    assert worker._shard_cache == {}
    worker[0]
    assert loads == [0, 0]


@pytest.mark.parametrize(
    ("package", "time_steps_h", "spatial_stride"),
    [("transient_package", (1.0,), 1), ("quarter_hour_package", (0.25, 1.0), 2)],
    ids=("hourly", "quarter-hour-strided"),
)
def test_hdf5_and_pt_runtimes_serve_the_same_items_and_stored_cases(
    request: pytest.FixtureRequest, package: str, time_steps_h: tuple[float, ...], spatial_stride: int
) -> None:
    """
    One published package gives identical items at every step and identical stored cases from its Sources and shards.

    The quarter-hour package is read at 0.25 h and 1 h, whose chains start at every offset, on a strided grid; its
    stored times lie between hourly schedule nodes. Both factories also open step-less stored-case views.
    """
    published = request.getfixturevalue(package)
    item_request = factory.DatasetRequest(
        dataset_id=published["train_dataset"],
        dataset_view="transient_drying",
        transient_sampling=TransientSamplingSpec(mode="trajectory"),
        storage_root=published["root"],
        spatial_stride=spatial_stride,
        time_steps_h=time_steps_h,
    )
    stored_request = dataclasses.replace(item_request, time_steps_h=None)
    shards = cast("transient.TransientPhysicalDataset", factory.create_dataset(item_request))
    source = factory.create_hdf5_source_dataset(item_request)
    stored_views = (
        cast("transient.TransientPhysicalDataset", factory.create_dataset(stored_request)),
        factory.create_hdf5_source_dataset(stored_request),
    )
    try:
        assert len(shards) == len(source) > 0
        assert {reference.time_step_h for reference in shards.item_references} == set(time_steps_h)
        for index in range(len(shards)):
            observed, expected = source[index], shards[index]
            assert observed["metadata"] == expected["metadata"]
            assert observed["metadata"]["spatial_stride"] == spatial_stride
            for key in ("state", "next_state", "static", "scalars", "boundary"):
                torch.testing.assert_close(observed[key], expected[key], rtol=0.0, atol=0.0)
            for key in ("t_n", "t_n_plus_1", "dt"):
                torch.testing.assert_close(observed["time"][key], expected["time"][key], rtol=0.0, atol=0.0)
        case_id = published["expected_case"].package_case_id
        for view in (source, shards, *stored_views):
            assert_same_stored_case(view.read_stored_case(case_id), published["expected_case"])
        for view in stored_views:
            with pytest.raises(RuntimeError, match="reads stored cases only"):
                len(view)
    finally:
        for view in (shards, source, *stored_views):
            view.close()


def test_an_item_asked_for_on_a_coarser_grid_is_the_item_of_that_grids_view(transient_package: dict[str, Any]) -> None:
    """Grid 5 gives the item of the view at stride 5, from the full grid and from one it is no multiple of; 2 does not tile the 16 x 16 grid."""

    def view(stride: int) -> transient.TransientPTShardDataset:
        request = factory.DatasetRequest(
            dataset_id=transient_package["train_dataset"],
            dataset_view="transient_drying",
            transient_sampling=_ONE_STEP,
            storage_root=transient_package["root"],
            spatial_stride=stride,
            time_steps_h=(1.0,),
        )
        return cast("transient.TransientPTShardDataset", factory.create_dataset(request))

    for stride in (1, 3):
        observed, expected = view(stride)[(1, 5)], view(5)[1]
        assert observed["metadata"] == expected["metadata"]
        assert expected["state"].shape[1:] == (4, 4)
        for key in ("state", "next_state", "static"):
            assert torch.equal(observed[key], expected[key])
    with pytest.raises(ValueError, match="does not tile"):
        view(1)[(0, 2)]


def test_partition_follows_the_design_kinds_in_source_order() -> None:
    """Each case's role is its material role and design kind; Train keeps source order; validation rebuilds and compares."""
    value = partition.build_fixed_partition(tuple(_CASES), material_by_case=_MATERIALS, design_kind_by_case=_KINDS, material_roles=_ROLES)
    assert {role: value[role] for role in partition.CASE_ROLES} == {
        "train": ["lentil_t0", "lentil_t1", "chickpea_t0", "chickpea_t1"],
        "validation": ["lentil_v0", "chickpea_v0"],
        "id_test": ["lentil_s0", "chickpea_s0"],
        "parameter_ood": ["lentil_p0"],
        "ood": ["wheat_s0"],
    }
    assert partition.evaluation_cases(value, "material_ood") == ("wheat_s0",)
    assert partition.evaluation_cases(value, "parameter_ood") == ("lentil_p0",)
    validated = partition.validate_fixed_partition(value, case_ids=tuple(_CASES), material_by_case=_MATERIALS, design_kind_by_case=_KINDS)
    assert validated == value
    assert partition.partition_digest(value) == partition.partition_digest(dict(value))
    with pytest.raises(ValueError, match="roles must be disjoint"):
        partition.validate_fixed_partition(
            {**value, "ood": ["lentil_t0"]}, case_ids=tuple(_CASES), material_by_case=_MATERIALS, design_kind_by_case=_KINDS
        )
    swapped = {**value, "train": ["lentil_t0", "lentil_v0", "chickpea_t0", "chickpea_t1"], "validation": ["lentil_t1", "chickpea_v0"]}
    with pytest.raises(ValueError, match="membership does not match"):
        partition.validate_fixed_partition(swapped, case_ids=tuple(_CASES), material_by_case=_MATERIALS, design_kind_by_case=_KINDS)


def test_partition_refuses_a_design_kind_its_material_role_cannot_hold_and_incomplete_evidence() -> None:
    """An OOD material holds only its test design; every case needs its material and design kind."""
    with pytest.raises(ValueError, match="which a ood material cannot hold"):
        partition.build_fixed_partition(
            ("wheat_t0",), material_by_case={"wheat_t0": "wheat"}, design_kind_by_case={"wheat_t0": "train"}, material_roles={"wheat": "ood"}
        )
    with pytest.raises(ValueError, match="exact source design kind"):
        partition.build_fixed_partition(tuple(_CASES), material_by_case=_MATERIALS, design_kind_by_case={}, material_roles=_ROLES)


def test_train_subset_takes_the_first_train_cases_of_every_id_material() -> None:
    """A Train subset is a per-material prefix in stored order; a size beyond any material's Train cases is refused.

    The whole Train role is admitted only with equal case counts per ID material; one lentil case fewer is refused,
    while its subset of one case per material stays admitted.
    """
    value = partition.build_fixed_partition(tuple(_CASES), material_by_case=_MATERIALS, design_kind_by_case=_KINDS, material_roles=_ROLES)
    assert partition.train_subset_cases(value, material_by_case=_MATERIALS, train_subset=None) == tuple(value["train"])
    assert partition.train_subset_cases(value, material_by_case=_MATERIALS, train_subset=1) == ("lentil_t0", "chickpea_t0")
    with pytest.raises(ValueError, match=r"data.train_subset 4 exceeds the Train cases of \['chickpea', 'lentil'\]"):
        partition.train_subset_cases(value, material_by_case=_MATERIALS, train_subset=4)
    unequal = {**value, "train": [case_id for case_id in value["train"] if case_id != "lentil_t1"]}
    with pytest.raises(ValueError, match=r"unequal case counts per ID material \{'chickpea': 2, 'lentil': 1\}"):
        partition.train_subset_cases(unequal, material_by_case=_MATERIALS, train_subset=None)
    assert partition.train_subset_cases(unequal, material_by_case=_MATERIALS, train_subset=1) == ("lentil_t0", "chickpea_t0")
    # A declared ID material without any Train case counts as zero in both rules.
    no_chickpea = {**value, "train": ["lentil_t0"]}
    with pytest.raises(ValueError, match=r"\{'chickpea': 0, 'lentil': 1\}"):
        partition.train_subset_cases(no_chickpea, material_by_case=_MATERIALS, train_subset=None)
    with pytest.raises(ValueError, match=r"exceeds the Train cases of \['chickpea'\]"):
        partition.train_subset_cases(no_chickpea, material_by_case=_MATERIALS, train_subset=1)


def test_boundary_preserving_spatial_view_resolves_canonical_grid() -> None:
    """Keep both physical boundaries when subsampling an asymmetric grid; a stride that is no positive integer or does not tile is refused."""
    grid, shape = training.grid_contract, (7, 11)
    assert grid.resolve_spatial_view(shape, 1) == shape
    representation = grid.resolve_spatial_representation(shape, 2)
    assert (representation.source_shape, representation.represented_shape) == (shape, (4, 6))
    assert (representation.y_indices, representation.x_indices) == ((0, 2, 4, 6), (0, 2, 4, 6, 8, 10))
    assert representation.as_dict()["index_identity_sha256"] == representation.index_identity_sha256
    assert grid.resolve_spatial_representation(shape, 1).index_identity_sha256 != representation.index_identity_sha256
    assert grid.resolve_spatial_view((251, 401), 2) == (126, 201)
    # The documented refusal fails on one axis only: 250 is not divisible by four, 400 is.
    with pytest.raises(ValueError, match="does not tile the canonical 251 x 401 grid"):
        grid.resolve_spatial_view((251, 401), 4)
    with pytest.raises(TypeError):
        grid.validate_spatial_stride(2.0)
    with pytest.raises(ValueError, match="spatial_stride"):
        grid.validate_spatial_stride(0)


def test_transient_loader_workers_preserve_order_and_runtime_flags() -> None:
    """A loader with one persistent worker keeps the sampler's item order and the configured runtime flags."""
    settings = training.factory.LoaderSettings(batch_size=2, num_workers=1, pin_memory=True, persistent_workers=True)
    sampler = training.units.UnitSampler(unit_kind="transition", cases=range(6), keys=None, units_per_update=2, memory_batch=2, seed=0)
    sampler.begin_epoch(0)
    sampler.groups(6)
    loader = training._loader(cast("Any", UnitItems(range(6))), settings, sampler=sampler, loader_seed=11, worker_seed=12)

    assert torch.cat(list(loader)).tolist() == [item for item, _, _ in sampler.order]
    assert (loader.num_workers, loader.pin_memory, loader.persistent_workers) == (1, True, True)
    cast("Any", loader._iterator)._shutdown_workers()


class _TracedItems(Dataset[int]):
    """Return the index of each pair, note it with the loading thread, and fail at the index ``bad``."""

    def __init__(self, bad: int = -1) -> None:
        self.bad = bad
        self.loaded: list[tuple[int, str]] = []

    def __getitem__(self, pair: tuple[int, int]) -> int:
        index, _grid = pair
        self.loaded.append((index, threading.current_thread().name))
        if index == self.bad:
            message = "damaged item"
            raise OSError(message)
        return index


def test_the_train_loader_reads_ahead_in_order_and_leaves_neither_a_thread_nor_a_moved_sampler() -> None:
    """Batches load in one background thread in the sampler's order, a damaged item fails at its own batch, and stopping early ends the thread."""
    sampler = training.units.UnitSampler(unit_kind="case", cases=range(8), keys=None, units_per_update=1, memory_batch=1, seed=0)
    sampler.begin_epoch(0)
    sampler.groups(8)
    state, order = sampler.state_dict(), [item for item, _, _ in sampler.order]

    def threads() -> set[str]:
        return {thread.name for thread in threading.enumerate()} & {name for _, name in items.loaded}

    items = _TracedItems()
    iterator = cast("Any", iter(factory.make_data_loader(items, factory.LoaderSettings(), batches=sampler)))
    assert int(next(iterator)) == order[0]
    assert len(threads()) == 1
    assert threading.current_thread().name not in threads()
    iterator.close()
    assert not threads()
    assert [index for index, _ in items.loaded] == order[: len(items.loaded)]
    assert len(items.loaded) <= 1 + factory._READ_AHEAD_BATCHES
    assert sampler.state_dict() == state

    items, received = _TracedItems(bad=order[4]), []
    with pytest.raises(OSError, match="damaged item"):
        received.extend(int(batch) for batch in factory.make_data_loader(items, factory.LoaderSettings(), batches=sampler))
    assert received == order[:4]
    assert not threads()


def _binding(dataset_id: str, kinds: dict[str, str], materials: dict[str, str], roles: dict[str, str]) -> identity.ManifestBinding:
    """Return the manifest binding of one in-memory Dataset with its fixed partition on the shared test grid."""
    case_ids = tuple(kinds)
    return identity.ManifestBinding(
        dataset_id=dataset_id,
        dataset_digest=hashlib.sha256(f"manifest {dataset_id}".encode()).hexdigest(),
        channel_contract_digest=views.get_view("transient_drying").contract_digest,
        case_ids=case_ids,
        physical_sources={case_id: (f"input_{case_id}", f"simulation_{case_id}") for case_id in case_ids},
        materials=materials,
        design_kinds=kinds,
        case_partition=partition.build_fixed_partition(case_ids, material_by_case=materials, design_kind_by_case=kinds, material_roles=roles),
        grid_axes_sha256="3" * 64,
    )


def test_material_ood_datasets_open_step_independently_after_their_assignments(
    quarter_hour: Callable[..., transient.TransientPTShardDataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An hourly material-OOD Dataset gives its split, leakage and grid evidence to a quarter-hour run.

    The OOD Dataset opens after the declared assignments as a stored-case view without steps, so its own stored clock
    never gates the run. The Train Dataset opens without steps for its roles, so the test case that ends before the step
    does not gate the run either, and at the run's steps once on the Train cases and once on the checkpoint cases (here one
    of the two choosing ones) for zero-offset trajectories. The split, resolved before any loader exists, names the whole half.
    """
    monkeypatch.setattr(partition, "CHECKPOINT_CASES_PER_MATERIAL", 1)
    kinds = {"t": "train", **dict.fromkeys(("v0", "v1", "v2", "v3"), "validation"), "s": "test"}
    bindings = {
        "roles": _binding("roles", kinds, dict.fromkeys(kinds, "lentil"), {"lentil": "id"}),
        "hourly": _binding("hourly", {"w": "test"}, {"w": "wheat"}, {"wheat": "ood"}),
    }
    events: list[tuple[Any, ...]] = []

    def create(request: factory.DatasetRequest) -> transient.TransientPhysicalDataset:
        events.append(("open", request.dataset_id, request.time_steps_h, request.chain_view, request.case_ids))
        dataset = quarter_hour(
            request.transient_sampling, request.time_steps_h, dataset_id=request.dataset_id, chain_view=request.chain_view, case_ids=request.case_ids
        )
        dataset.manifest_binding = bindings[request.dataset_id]
        return dataset

    def declared(task: str, train_id: str, extra_ids: Any, *, storage_root: str | None = None) -> dict[str, list[dict[str, Any]]]:
        events.append(("assignments", task, train_id, tuple(extra_ids), storage_root))
        assignment = {"dataset_id": "hourly", "role": "material_ood", "relation": "held-out material family", "assumptions": []}
        return {"material_ood": [assignment], "parameter_ood": []}

    persisted: list[Mapping[str, Any]] = []

    def persist(payload: Mapping[str, Any]) -> None:
        persisted.append(payload)
        message = "split resolved"
        raise RuntimeError(message)

    monkeypatch.setattr(training.factory, "create_dataset", create)
    monkeypatch.setattr(training.packages, "declared_evaluation_assignments", declared)
    with pytest.raises(RuntimeError, match="split resolved"):
        training.create_transient_training_loaders(
            train_dataset_id="roles",
            material_ood_dataset_ids=("hourly",),
            train_subset=None,
            tensorizer=tensorizer_spec("normalized_current_time"),
            train_sampling=_ONE_STEP,
            loader_settings=training.factory.LoaderSettings(),
            units_per_update=2,
            memory_batch=1,
            model_sha256="a" * 64,
            time_steps_h=(0.25,),
            storage_root="in-memory",
            split_persist_callback=persist,
        )
    assert events == [
        ("open", "roles", None, "every_offset", None),
        ("open", "roles", (0.25,), "every_offset", ("t",)),
        ("open", "roles", (0.25,), "zero_offset", ("v0",)),
        ("assignments", "transient_drying", "roles", ("hourly",), "in-memory"),
        ("open", "hourly", None, "every_offset", None),
    ]
    (split,) = persisted
    assert [part["dataset_id"] for part in split["dataset_identity"]["material_ood"]] == ["hourly"]
    assert split["roles"]["material_ood"]["parts"][0]["case_ids"] == ["w"]
    assert split["roles"]["train"]["case_ids"] == ["t"]
    assert split["roles"]["validation"]["case_ids"] == ["v0", "v1"]
    assert split["roles"]["confirmation"]["case_ids"] == ["v2", "v3"]
