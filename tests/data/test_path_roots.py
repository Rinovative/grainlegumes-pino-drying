"""Protect portable roots and the current Dataset and Experiment path contracts.

Responsibilities:
  - Check root precedence, task-qualified Dataset placement with fixed payload names, and layout-derived run and study placement
  - Check that source-tree mode demands explicit roots and never falls back to sibling defaults
  - Check the byte limit of logical path components and its absence for logical labels

Design principles:
  - Dataset identity is independent of its selected root
  - A frozen source tree never infers storage or runtime from its own location

This module does NOT:
  - Create scientific packages, runs, or runtime environments
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src import common

_PAIR = "b-a1__rollout-8__lrs-1"
_BUDGET = 40
_SEED_GROUP = f"seed-9__ep-{_BUDGET}__k-16__sch-cosine"


def _config(
    output_root: Path,
    *,
    stage: str = "a0",
    branch_id: str | None = None,
    pair: str | None = None,
    **layout_update: Any,
) -> dict[str, Any]:
    layout = {
        "task": "transient_drying",
        "dataset": "lentil-train1",
        "family": "architecture_comparison",
        "config_name": "fno_m12x12_h8_l2",
        "model_label": "fno_m12x12_h8_l2",
        "seed": 9,
        "revision": None,
        "budget_epochs": _BUDGET,
        "units_per_update": 16,
        "schedule": "cosine",
        "stage": stage,
        "pair": pair,
        "trial": None,
        "a0_id": "a" * 16,
        "branch_id": branch_id,
    }
    return {
        "run": {"layout": {**layout, **layout_update}},
        "paths": {"output_root": str(output_root)},
    }


def test_an_explicit_root_precedes_the_environment_and_the_portable_sibling_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Storage and runtime default beside the selected project root; the Dataset root lies below the selected storage."""
    monkeypatch.delenv("SOURCE_TREE_ID", raising=False)
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path / "project" / "repo"))
    for name in ("STORAGE_ROOT", "RUNTIME_ROOT"):
        monkeypatch.delenv(name, raising=False)
    assert common.paths.get_runtime_root() == tmp_path / "project/runtime"
    assert common.paths.get_datasets_root() == tmp_path / "project/storage/02_datasets"

    configured, explicit = tmp_path / "configured root", tmp_path / "explicit root"
    for name in ("STORAGE_ROOT", "RUNTIME_ROOT"):
        monkeypatch.setenv(name, str(configured))
    assert (common.paths.get_runtime_root(), common.paths.get_runtime_root(runtime_root=explicit)) == (configured, explicit)
    assert common.paths.get_datasets_root() == configured / "02_datasets"
    assert common.paths.get_datasets_root(storage_root=explicit) == explicit / "02_datasets"


_TREE_ID = "a" * 12 + "-" + "b" * 12


def _tree_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("SOURCE_TREE_ID", _TREE_ID)
    monkeypatch.setenv("PROJECT_ROOT", str(runtime / "sources" / _TREE_ID))
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("RUNTIME_ROOT", str(runtime))
    return runtime


def test_source_tree_mode_resolves_only_explicit_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tree reads its project, storage and runtime roots from the environment and derives snapshot and tree locations from them."""
    monkeypatch.delenv("SOURCE_TREE_ID", raising=False)
    assert common.paths.source_tree_id() is None
    runtime = _tree_environment(monkeypatch, tmp_path)

    assert common.paths.source_tree_id() == _TREE_ID
    assert common.paths.get_project_root() == runtime / "sources" / _TREE_ID
    assert common.paths.get_storage_root() == tmp_path / "storage"
    assert common.paths.get_runtime_root() == runtime
    assert common.paths.get_source_snapshots_root() == tmp_path / "storage/source_snapshots"
    assert common.paths.get_source_trees_root() == runtime / "sources"
    assert common.paths.is_source_tree_id(_TREE_ID)
    assert not any(common.paths.is_source_tree_id(value) for value in (_TREE_ID.upper(), _TREE_ID + "0", None))


@pytest.mark.parametrize("missing", ["PROJECT_ROOT", "STORAGE_ROOT", "RUNTIME_ROOT"])
def test_source_tree_mode_refuses_sibling_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    """Every root getter raises with the missing variable named instead of inferring it beside the tree."""
    _tree_environment(monkeypatch, tmp_path)
    monkeypatch.delenv(missing)

    for getter in (common.paths.get_project_root, common.paths.get_storage_root, common.paths.get_runtime_root):
        with pytest.raises(RuntimeError, match=f"{missing} must be set explicitly"):
            getter()


def test_source_tree_mode_requires_project_root_to_be_the_named_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PROJECT_ROOT must equal RUNTIME_ROOT/sources/<SOURCE_TREE_ID>, and the ID must be a tree name."""
    _tree_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path / "repo"))
    for getter in (common.paths.get_project_root, common.paths.get_storage_root):
        with pytest.raises(RuntimeError, match="PROJECT_ROOT must equal RUNTIME_ROOT/sources/"):
            getter()
    monkeypatch.setenv("SOURCE_TREE_ID", "not-a-tree")
    with pytest.raises(ValueError, match="SOURCE_TREE_ID must be"):
        common.paths.get_project_root()


def test_dataset_files_have_fixed_names_below_their_task(tmp_path: Path) -> None:
    """The payload is dataset.pt for steady flow and the dataset.json index for transient drying, whatever the Dataset name."""
    paths, dataset_id = common.paths, "lentil-train1-val1-test1__ref-range__sobol-seed-9300"
    assert paths.resolve_dataset_path("steady_flow", dataset_id, dataset_root=tmp_path) == tmp_path / "steady_flow" / dataset_id / "dataset.pt"
    transient = tmp_path / "transient_drying" / dataset_id
    assert paths.resolve_dataset_path("transient_drying", dataset_id, dataset_root=tmp_path) == transient / "dataset.json"
    with pytest.raises(ValueError, match="Datasets exist for the tasks"):
        paths.resolve_dataset_path("analysis", dataset_id, dataset_root=tmp_path)


def test_dataset_build_locks_are_qualified_by_task_and_bounded_for_long_names(tmp_path: Path) -> None:
    """One name under two tasks never shares a lock, and a digest key keeps the file name of a Dataset name near 255 bytes valid."""
    steady, transient = (
        common.paths.resolve_dataset_build_lock_path(task, "x" * 250, storage_root=tmp_path) for task in ("steady_flow", "transient_drying")
    )
    assert steady != transient
    assert steady.is_relative_to(common.paths.get_dataset_state_root(storage_root=tmp_path))
    assert len(steady.name.encode()) <= 255


def test_run_layout_shares_a0_group_and_separates_pairs(tmp_path: Path) -> None:
    """A0 is shared by the seed group, named by its budget, k and schedule, while every B/A1 pair owns its directory."""
    output_root = tmp_path / "03_experiments"
    branch = "b" * 16
    group = output_root / f"transient_drying/lentil-train1/architecture_comparison/fno_m12x12_h8_l2/{_SEED_GROUP}"
    other_pair = "b-a1__rollout-8__lrs-0p5"

    def run_dir(stage: str, pair: str | None = None) -> Path:
        return common.paths.resolve_config_run_dir(_config(output_root, stage=stage, pair=pair, branch_id=None if pair is None else branch))

    assert common.paths.resolve_config_experiment_dir(_config(output_root)) == group
    assert run_dir("a0") == group / "a0"
    assert run_dir("b", _PAIR) == group / _PAIR / "b"
    assert run_dir("a1", _PAIR) == group / _PAIR / "a1"
    assert run_dir("a1k-512", _PAIR) == group / _PAIR / "a1k-512"  # an A1 with its own k, beside the same B
    assert run_dir("b", other_pair) == group / other_pair / "b"
    assert common.paths.resolve_config_branch_dir(_config(output_root, stage="b", pair=_PAIR, branch_id=branch)) == group / _PAIR
    assert not group.exists()


def test_single_run_revision_and_explicit_output_root_override(tmp_path: Path) -> None:
    """A single-stage run is its seed directory, a revision suffixes it last, and an explicit root takes precedence."""
    configured_root = tmp_path / "configured"
    explicit_root = tmp_path / "explicit"
    config = _config(configured_root, stage="single")
    seed_dir = f"transient_drying/lentil-train1/architecture_comparison/fno_m12x12_h8_l2/{_SEED_GROUP}"

    assert common.paths.resolve_config_run_dir(config) == configured_root / seed_dir
    assert common.paths.resolve_config_run_dir(config, output_root=explicit_root) == explicit_root / seed_dir
    revised = _config(configured_root, stage="single", revision="fixed-loss")
    assert common.paths.resolve_config_run_dir(revised) == configured_root / f"{seed_dir}__rev-fixed-loss"


@pytest.mark.parametrize("change", [{"budget_epochs": 80}, {"units_per_update": 4}, {"schedule": "reduce-on-plateau"}])
def test_a_steady_run_with_another_budget_k_or_schedule_is_another_run(tmp_path: Path, change: dict[str, Any]) -> None:
    """Budget, k and schedule name every run, a steady one included, so another value never lands in the same directory."""
    steady = {"task": "steady_flow", "stage": "single"}

    assert common.paths.resolve_config_run_dir(_config(tmp_path, **steady)).name == _SEED_GROUP
    assert common.paths.resolve_config_run_dir(_config(tmp_path, **steady, **change)).name != _SEED_GROUP


def test_trial_layout_and_study_directory_follow_the_dataset_and_revision(tmp_path: Path) -> None:
    """Trials live in their study directory, named by the study's epoch budget and followed by its revision suffix."""
    trial = "0007__fno_m12x12_h8_l2__lr-1em3"
    config = _config(tmp_path, stage="single", family="optuna", config_name="fno_search", trial=trial, revision="long")
    study = tmp_path / f"transient_drying/lentil-train1/optuna/fno_search__ep-{_BUDGET}__rev-long"

    assert common.paths.resolve_study_dir("transient_drying", "lentil-train1", "fno_search", _BUDGET, "long", output_root=tmp_path) == study
    unrevised = common.paths.resolve_study_dir("transient_drying", "lentil-train1", "fno_search", _BUDGET, output_root=tmp_path)
    assert unrevised == study.with_name(f"fno_search__ep-{_BUDGET}")
    assert common.paths.resolve_study_dir("transient_drying", "lentil-train1", "fno_search", _BUDGET + 1, output_root=tmp_path) != unrevised
    assert common.paths.resolve_config_run_dir(config) == study / "trials" / trial
    assert common.paths.resolve_config_output_root(config, study / "trials" / trial) == tmp_path


@pytest.mark.parametrize("name", ["", "..", "nested/name", "nested\\name", " padded"])
def test_dataset_and_generation_resolvers_reject_unsafe_names(tmp_path: Path, name: str) -> None:
    """Logical identifiers cannot escape their Dataset or campaign roots."""
    for resolve in (
        lambda: common.paths.resolve_dataset_dir("steady_flow", name, dataset_root=tmp_path),
        lambda: common.paths.resolve_dataset_dir(name, "name", dataset_root=tmp_path),
        lambda: common.paths.resolve_generation_campaign_directory("steady_flow", name, storage_root=tmp_path),
    ):
        with pytest.raises(ValueError, match="single non-empty path component"):
            resolve()


@pytest.mark.parametrize(
    ("layout_update", "message"),
    [
        ({"family": "../escape"}, "single non-empty path component"),
        ({"a0_id": "A" * 16}, "lowercase 16-character content identity"),
        ({"stage": "b", "pair": _PAIR}, "Only B and A1 carry a pair and a branch identity"),
        ({"stage": "a1k-0"}, "must be a0, b, a1, a1k-<k> or single"),
        ({"family": "optuna"}, "Only single-stage runs of family 'optuna'"),
        ({"budget_epochs": 0}, "positive integer"),
    ],
)
def test_run_layout_rejects_invalid_identity_and_stage_combinations(
    tmp_path: Path,
    layout_update: dict[str, Any],
    message: str,
) -> None:
    """Run path derivation fails closed for unsafe or incoherent layout identity."""
    config = _config(tmp_path)
    config["run"]["layout"].update(layout_update)

    with pytest.raises(ValueError, match=message):
        common.paths.resolve_config_run_dir(config)


def test_run_layout_requires_the_exact_contract_keys(tmp_path: Path) -> None:
    """Extra or missing layout fields cannot silently alter saved-run identity; an earlier layout without its schedule is refused."""
    missing, extra = _config(tmp_path), _config(tmp_path, dataset_id="unused")
    missing["run"]["layout"].pop("schedule")
    for config in (missing, extra):
        with pytest.raises(ValueError, match=r"run\.layout must contain"):
            common.paths.resolve_config_run_dir(config)


def test_logical_names_are_bounded_in_utf8_bytes_and_labels_are_not() -> None:
    """A path component may use 255 UTF-8 bytes but not one more; a label that never becomes one has the same shape without the limit."""
    assert common.paths.validate_logical_name("a" * 255, label="name") == "a" * 255
    with pytest.raises(ValueError, match="255 UTF-8 bytes"):
        common.paths.validate_logical_name("\u00e4" * 128, label="name")
    assert common.paths.validate_logical_label("a" * 300, label="label") == "a" * 300
    with pytest.raises(ValueError, match="single non-empty path component"):
        common.paths.validate_logical_label("a/b", label="label")


def test_run_layout_requires_resolved_output_root() -> None:
    """A run cannot fall back to a hidden project or storage root."""
    config = {"run": _config(Path("unused"))["run"], "paths": {}}

    with pytest.raises(ValueError, match=r"config\.paths\.output_root is required"):
        common.paths.resolve_config_run_dir(config)


def test_physical_layout_root_locates_pair_records_and_refuses_another_layout(tmp_path: Path) -> None:
    """Declared suffixes locate actual roots without assuming a fixed parent depth."""
    root = tmp_path / "experiments" / "elsewhere"
    config = _config(root, stage="b", branch_id="b" * 16, pair=_PAIR)
    run_dir = common.paths.resolve_config_run_dir(config)
    run_dir.mkdir(parents=True)
    assert common.paths.resolve_config_output_root(config, run_dir) == root
    marker = run_dir.parent / "experiment.json"
    marker.write_text("{}")
    assert common.paths.resolve_experiment_record_root(marker, config["run"]["layout"], experiments_root=tmp_path / "experiments") == root
    shared_a0 = marker.parent / ".." / "a0"
    a0_config = _config(root)
    shared_a0.resolve().mkdir(parents=True)
    assert common.paths.resolve_config_output_root(a0_config, shared_a0) == root
    with pytest.raises(ValueError, match=r"layout|suffix"):
        common.paths.resolve_config_output_root(config, root / "unrelated" / "b")
