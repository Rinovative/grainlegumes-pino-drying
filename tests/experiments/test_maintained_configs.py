"""Admit every maintained learning configuration and Dataset plan through its loader.

Responsibilities:
  - Preflight each YAML under configs/03_learning with a synthetic train Dataset name
  - Validate each Optuna study against the study contract (shared cadence, pruner, search-space candidates)
  - Load each Dataset plan under configs/02_datasets and derive its Generation campaign
  - Resolve the documented matched A0/B/A1 command for every transient experiment that trains B
  - Check that every transient experiment can run on data of the maintained Generation output interval
  - Check that these experiments keep the hourly model step and its call counts (decision 246)

Design principles:
  - Maintained configurations are mutable scientific inputs: only admission is checked,
    never their current values, except the documented hourly behaviour of decision 246

This module does NOT:
  - Read or write scientific storage, resolve real Dataset IDs, or start training
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from support import optuna_trials

from src import common, datasets, domain
from src.datasets import dataset_plan
from src.experiments.config import experiments_config_loader as loader
from src.experiments.config import experiments_config_naming as naming
from src.experiments.config import experiments_config_preflight as preflight
from src.experiments.config import experiments_config_transient_plan as plan_service
from src.experiments.tuning import experiments_tuning_optuna as optuna
from src.learning.transient import learning_transient_curriculum as curriculum_contract

if TYPE_CHECKING:
    from collections.abc import Callable

_REPOSITORY = Path(__file__).resolve().parents[2]


def _admission_failures(paths: list[Path], admit: Callable[[Path], object]) -> list[str]:
    """Return one readable failure per configuration that its loader rejects."""
    failures = []
    for path in paths:
        try:
            admit(path)
        except Exception as error:  # noqa: BLE001 -- report every rejected configuration at once
            failures.append(f"{path.relative_to(_REPOSITORY)}: {type(error).__name__}: {error}")
    return failures


def _preflight_with_documented_overrides(path: Path) -> preflight.ConfigPreflight:
    """Preflight one YAML with the train Dataset the YAML leaves open."""
    return preflight.inspect_config(path, train_dataset="synthetic_dataset")


def _admit_within_the_name_limit(path: Path) -> None:
    """Preflight one YAML, then check that its file name and every path component of its planned directories fit one component.

    The directories are resolved from the config itself (a study's directory; every stage of a matched plan, else the single
    run), never taken from existing runs, so a clean workspace is covered. The composed run name is a label (W&B display
    name, records), not a path component, so it has no byte limit.
    """
    result = _preflight_with_documented_overrides(path)
    names = [path.stem]
    if result.unit_study_dir is not None:
        names += result.unit_study_dir.parts[1:]
    else:
        requested = loader.apply_training_overrides(loader.load_authored_config(path), train_dataset="synthetic_dataset")
        source = naming.config_source_from_path(path)
        if plan_service.is_matched_a1_b_config(requested):
            stages = plan_service.resolve_matched_a1_b_plan(requested, source=source).stages
        else:
            stages = (loader.resolve_config(requested, source=source),)
        for stage in stages:
            root = Path(stage["paths"]["output_root"])
            names += common.paths.resolve_config_run_dir(stage).relative_to(root).parts
    for name in names:
        common.paths.validate_logical_name(name, label=f"{path.name} name")


def _plans_that_train_b() -> list[Path]:
    """Return the maintained transient plans without the screening, whose files train A0 alone and may hold a 4 h step."""
    plans = sorted((_REPOSITORY / "configs/03_learning/transient_drying/experiments").glob("*/*.yaml"))
    return [path for path in plans if path.parent.name != "screening"]


def test_every_learning_config_passes_preflight() -> None:
    """Experiment and Optuna YAMLs resolve with the documented overrides and keep their names within one path component."""
    paths = sorted(path for path in (_REPOSITORY / "configs/03_learning").rglob("*.yaml") if path.name != "base.yaml")

    assert paths
    assert _admission_failures(paths, _admit_within_the_name_limit) == []


def test_every_optuna_study_passes_its_study_contract() -> None:
    """Each study's cadence, pruner and every declared search-space candidate validate before any trial exists."""
    paths = sorted((_REPOSITORY / "configs/03_learning").glob("*/optuna/*.yaml"))

    assert paths
    assert (
        _admission_failures(
            paths,
            lambda path: optuna.build_study_signature(
                optuna_trials.with_configured_identities(optuna.load_optuna_study_config(path, train_dataset="synthetic_dataset"))
            ),
        )
        == []
    )


def test_every_dataset_plan_loads_and_derives_its_campaign() -> None:
    """Dataset plans load and project to a Generation campaign without storage access."""
    paths = sorted((_REPOSITORY / "configs/02_datasets").rglob("*.yaml"))

    assert paths
    assert _admission_failures(paths, lambda path: dataset_plan.authored_campaign(dataset_plan.load_dataset_plan(path))) == []


def test_documented_matched_command_resolves_for_every_transient_experiment() -> None:
    """The matched A0/B/A1 overrides shown in docs/05_training.md stay admissible."""
    paths = _plans_that_train_b()

    assert paths
    assert (
        _admission_failures(
            paths,
            lambda path: preflight.inspect_config(
                path,
                train_dataset="synthetic_dataset",
                epochs=16,
                rollout_length_h=4.0,
            ),
        )
        == []
    )


def test_the_output_interval_divides_the_stop_grid_and_every_maintained_model_step() -> None:
    """Data generated from the maintained model serve every transient experiment; the studies take their step from the same base."""
    physical = yaml.safe_load((_REPOSITORY / "configs/01_generation/physical_model/common.yaml").read_text(encoding="utf-8"))
    interval, stop_grid = physical["time"]["interval"], physical["scientific_fixed_values"]["t_stop_grid"]["value"]
    paths = sorted((_REPOSITORY / "configs/03_learning/transient_drying/experiments").glob("*/*.yaml"))

    assert paths
    assert domain.time_axis.step_stride(stop_grid, interval) >= 1
    assert (
        _admission_failures(
            paths,
            lambda path: [domain.time_axis.step_stride(step, interval) for step in loader.load_authored_config(path)["data"]["time_steps_h"]],
        )
        == []
    )


def test_maintained_transient_experiments_keep_the_hourly_call_counts() -> None:
    """Decision 246 keeps the 1 h step; every B keeps 32-call windows and a 2..32 call curriculum."""
    paths = _plans_that_train_b()

    assert paths
    milestones, step = set(), 1.0
    for path in paths:
        requested = loader.apply_training_overrides(loader.load_authored_config(path), train_dataset="synthetic_dataset")
        b = plan_service.resolve_matched_a1_b_plan(requested, source=naming.config_source_from_path(path)).b
        counts = datasets.contracts.transient.TransientSamplingSpec.from_mapping(b["temporal"]["sampling"]).counts(step)
        curriculum = curriculum_contract.RolloutCurriculum(**b["training"]["curriculum"])
        assert b["data"]["time_steps_h"] == [step], path.name
        assert (counts.rollout_length, curriculum.calls(step)) == (32, (2, 4, 8, 16, 32)), path.name
        assert counts.window_stride in (None, counts.rollout_length), path.name
        assert counts.window_offset in (None, 0), path.name
        milestones.add(tuple(curriculum.milestone_fractions))
    assert len(milestones) == 1
