"""Build the compact transient Source-to-Dataset package once and hand out private copies.

Responsibilities:
  - Patch test-owned Dataset producer evidence for publication tests
  - Build five fake-COMSOL Sources and one partitioned, sharded training Dataset per session
  - Read the first published case from its canonical Source as the reference stored case
  - Compare two stored cases field by field
  - Give each test a private storage, project and fake-COMSOL copy so cleanup and removal tests stay isolated

Design principles:
  - The expensive solver, admission, and publication chain runs once; every consumer reads
    byte-identical evidence
  - The Generation pipeline writes the Sources, so their ``/schedule/values`` hold the real
    knots with the startup-ramp node between them

This module does NOT:
  - Run licensed COMSOL, train models, or validate physical accuracy
"""

from __future__ import annotations

import contextlib
import copy
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest

from src import common, datasets, generation
from src.datasets.packages import dataset_packages_builder as builder
from src.datasets.packages import dataset_packages_selection as selection
from src.datasets.packages import dataset_packages_trajectory as trajectory
from support import generation_fixtures
from support.generation_fixtures import successful_source_case
from support.synthetic_task import build_synthetic_selection_provenance

if TYPE_CHECKING:
    from src.datasets.contracts.dataset_contracts_transient import StoredTransientCase

_SELECTOR_KEYS = (
    "campaign_name",
    "campaign_digest",
    "material_family",
    "case_id",
    "case_input_id",
    "simulation_case_id",
    "case_hdf5_sha256",
)
_PROJECT = "project"
_SOLVER = "solver"


def patch_dataset_producer_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide test-owned producer metadata; full source recovery has dedicated tests."""
    producer = build_synthetic_selection_provenance(dataset_name="integration", sample_ids=("case_1",))["producer_evidence"]
    monkeypatch.setattr(datasets.packages.reproduction, "held_producer_evidence", lambda **_kwargs: contextlib.nullcontext(copy.deepcopy(producer)))
    monkeypatch.setattr(datasets.packages.reproduction, "verify_current_producer", lambda *_args, **_kwargs: None)


@pytest.fixture
def _dataset_producer_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply the test-owned producer evidence for one test."""
    patch_dataset_producer_evidence(monkeypatch)


def _publish_transient_selection(
    storage_root: Path,
    *,
    source_cases: list[dict[str, str]],
    dataset_name: str,
    material_roles: dict[str, str],
) -> tuple[str, Path]:
    """Publish and reopen one exact current Dataset with a Dataset-owned partition."""
    request = {
        "schema_kind": selection.SELECTION_SCHEMA_KIND,
        "source_task": "transient_drying",
        "dataset_name": dataset_name,
        "dataset_view": "transient_drying",
        "selection": {"kind": "exact"},
        "source_cases": source_cases,
    }
    published = builder.build_dataset_selection(request, storage_root=storage_root, material_roles=material_roles)
    dataset_id = published["dataset_id"]
    manifest = datasets.packages.load_package_manifest("transient_drying", dataset_id, storage_root=storage_root)
    index_path = Path(published["payload_path"])
    index = trajectory.load_transient_case_index(index_path)
    assert manifest["dataset_id"] == index["dataset_id"] == dataset_id
    assert manifest["source_case_count"] == len(source_cases)
    return dataset_id, index_path


def read_source_case(storage_root: Path, index: dict[str, Any], case_index: int, *, spatial_stride: int = 1) -> StoredTransientCase:
    """Read one indexed case from its canonical Source HDF5 with the Dataset's stored-case reader."""
    case = index["cases"][case_index]
    path = storage_root / case["source_relative_path"]
    with h5py.File(path, "r") as handle:
        return trajectory.read_stored_transient_case(
            handle, path, case, expected_regular_horizon=index["configured_regular_horizon"]["value"], spatial_stride=spatial_stride
        )


def assert_same_stored_case(observed: StoredTransientCase, expected: StoredTransientCase) -> None:
    """Require two stored cases to hold identical identity, states, clock, conditioning, schedule nodes and exact stop."""
    assert (observed.package_case_id, observed.stored_interval_h, observed.T_amb, observed.exact_stop_time) == (
        expected.package_case_id,
        expected.stored_interval_h,
        expected.T_amb,
        expected.exact_stop_time,
    )
    for name in ("states", "state_time", "static", "scalars"):
        np.testing.assert_array_equal(getattr(observed, name), getattr(expected, name), err_msg=name)
    np.testing.assert_array_equal(observed.schedule.times_h, expected.schedule.times_h)
    np.testing.assert_array_equal(observed.schedule.values, expected.schedule.values)
    assert (observed.exact_stop_state is None) is (expected.exact_stop_state is None)
    if expected.exact_stop_state is not None:
        np.testing.assert_array_equal(observed.exact_stop_state, expected.exact_stop_state)


def _build_transient_package(root: Path) -> dict[str, Any]:
    """Build five real Source decisions (Train 2, validation 1, test 2) and one partitioned immutable training selection."""
    project_root = root / _PROJECT
    solver = root / _SOLVER
    solver.mkdir()
    # The frozen plan names the fake COMSOL by command name, so each copy solves with the one first on its own PATH.
    executable = generation_fixtures.write_fake_comsol(solver)
    factory = generation_fixtures.make_generation_config_factory(project_root)
    config_path, _ = factory(
        simulation_profile="transient_drying",
        executable=Path(executable.name),
        designs={"train": 2, "validation": 1, "test": 2},
        grid_overrides={"nx": 16, "ny": 16, "Lx": 1.5, "Ly": 1.5},
    )
    campaign = generation.cases.config.load_campaign_config(config_path)
    storage = root / "scientific-storage"
    source_root = generation.lifecycle.create_campaign(campaign, storage_root=storage)
    input_sources: dict[str, dict[str, Any]] = {}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("PATH", f"{solver}{os.pathsep}{os.environ.get('PATH', os.defpath)}")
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
    run_dir = generation.publication.campaign_evidence.campaign_run_directory(run_id, storage_root=storage)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_manifest = generation.campaign._new_campaign_manifest(
        campaign,
        run_id=run_id,
        requested_commit="a" * 40,
        run_directory=run_dir,
        scheduler_log_directory=root / "logs",
        storage_root=storage,
        input_sources=input_sources,
    )
    common.serialization.atomic_write_json(
        generation.publication.campaign_evidence.campaign_run_manifest_path(run_id, storage_root=storage), run_manifest
    )
    rows = generation.publication.catalog.list_campaign_cases("transient_drying", campaign.source_name, storage_root=storage)
    assert len(rows) == 5
    assert all(row["outcome"] == "successful" for row in rows)
    selectors = [{key: row[key] for key in _SELECTOR_KEYS} for row in rows]
    train_dataset_id, index_path = _publish_transient_selection(
        storage,
        source_cases=selectors[:4],
        dataset_name="transient_train_lifecycle",
        material_roles={"lentil": "id"},
    )
    return {
        "project_root": project_root,
        "root": storage,
        "source_root": source_root,
        "source_campaign": campaign.source_name,
        "source_selectors": selectors,
        "train_dataset": train_dataset_id,
        "case_partition": datasets.packages.load_package_manifest("transient_drying", train_dataset_id, storage_root=storage)["case_partition"],
        "expected_case": read_source_case(storage, trajectory.load_transient_case_index(index_path), 0),
    }


@pytest.fixture(scope="session")
def _transient_package_template(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build the package once under the environment the per-test fixtures provide."""
    root = tmp_path_factory.mktemp("transient-package")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        monkeypatch.setenv("GENERATION_GIT_COMMIT", "a" * 40)
        monkeypatch.setenv("STORAGE_ROOT", str(root / "storage"))
        monkeypatch.setenv("PROJECT_ROOT", str(root / _PROJECT))
        monkeypatch.setenv("FAKE_COMSOL_TRANSIENT_TIME_MODE", "short_rollout")
        patch_dataset_producer_evidence(monkeypatch)
        return _build_transient_package(root)


@pytest.fixture
def transient_package(
    _transient_package_template: dict[str, Any],
    _dataset_producer_evidence: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Return a private storage, project and fake-COMSOL copy of the session-built package for one test."""
    template = _transient_package_template
    template_root = template["project_root"].parent
    storage = tmp_path / "scientific-storage"
    # A copied package is admitted by its recorded hashes, as after a storage restore.
    shutil.copytree(template["root"], storage, symlinks=True)
    for name in (_PROJECT, _SOLVER):
        shutil.copytree(template_root / name, tmp_path / name, symlinks=True)
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path / _PROJECT))
    monkeypatch.setenv("PATH", f"{tmp_path / _SOLVER}{os.pathsep}{os.environ.get('PATH', os.defpath)}")
    monkeypatch.setenv("FAKE_COMSOL_TRANSIENT_TIME_MODE", "short_rollout")
    # A copy that writes its project or solves must never reach the template's files; each batch solves with its own values.
    plan = generation.lifecycle.load_campaign_plan("transient_drying", template["source_campaign"], storage_root=storage)
    solvers = [shutil.which(item["execution_values"]["runtime"]["executable"]) for item in (plan, *plan["batches"])]
    assert common.paths.get_project_root().resolve().is_relative_to(tmp_path.resolve())
    assert all(solver is not None and Path(solver).resolve().is_relative_to(tmp_path.resolve()) for solver in solvers)
    return {
        **copy.deepcopy({key: value for key, value in template.items() if key != "project_root"}),
        "project_root": tmp_path / _PROJECT,
        "root": storage,
        "source_root": storage / template["source_root"].relative_to(template["root"]),
    }
