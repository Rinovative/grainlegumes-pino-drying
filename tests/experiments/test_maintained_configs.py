"""Admit every maintained learning configuration and Dataset plan through its loader.

Responsibilities:
  - Preflight each network under configs/03_learning with a synthetic train Dataset name
  - Load each Dataset plan under configs/02_datasets and derive its Generation campaign
  - Check that every transient network can run on data of the maintained Generation output interval

Design principles:
  - Maintained configurations are mutable scientific inputs: only admission is checked, never their current values

This module does NOT:
  - Read or write scientific storage, resolve real Dataset IDs, or start training
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from src import common, domain
from src.datasets import dataset_plan
from src.experiments.config import experiments_config_loader as loader
from src.experiments.config import experiments_config_naming as naming
from src.experiments.config import experiments_config_preflight as preflight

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
    return preflight.validate_workflow(path, requested_workflow="train", train_dataset="synthetic_dataset")


def _admit_within_the_name_limit(path: Path) -> None:
    """Preflight one YAML, then check that its file name and every path component of its planned directory fit one component.

    The directory is resolved from the config itself, never taken from existing runs, so a clean workspace is covered.
    The composed run name is a label (W&B display name, records), not a path component, so it has no byte limit.
    """
    _preflight_with_documented_overrides(path)
    requested = loader.apply_training_overrides(loader.load_authored_config(path), train_dataset="synthetic_dataset")
    resolved = loader.resolve_config(requested, source=naming.config_source_from_path(path))
    directory = common.paths.resolve_config_run_dir(resolved).relative_to(Path(resolved["paths"]["output_root"]))
    for name in (path.stem, *directory.parts):
        common.paths.validate_logical_name(name, label=f"{path.name} name")


def test_every_learning_config_passes_preflight() -> None:
    """Network YAMLs resolve with the documented overrides and keep their names within one path component."""
    paths = sorted((_REPOSITORY / "configs/03_learning").glob("*/networks/*.yaml"))

    assert paths
    assert _admission_failures(paths, _admit_within_the_name_limit) == []


def test_every_dataset_plan_loads_and_derives_its_campaign() -> None:
    """Dataset plans load and project to a Generation campaign without storage access."""
    paths = sorted((_REPOSITORY / "configs/02_datasets").rglob("*.yaml"))

    assert paths
    assert _admission_failures(paths, lambda path: dataset_plan.authored_campaign(dataset_plan.load_dataset_plan(path))) == []


def test_the_output_interval_divides_the_stop_grid_and_every_maintained_model_step() -> None:
    """Data generated from the maintained model serve every transient network; the studies take their step from the same base."""
    physical = yaml.safe_load((_REPOSITORY / "configs/01_generation/physical_model/common.yaml").read_text(encoding="utf-8"))
    interval, stop_grid = physical["time"]["interval"], physical["scientific_fixed_values"]["t_stop_grid"]["value"]
    paths = sorted((_REPOSITORY / "configs/03_learning/transient_drying/networks").glob("*.yaml"))

    assert paths
    assert domain.time_axis.step_stride(stop_grid, interval) >= 1
    assert (
        _admission_failures(
            paths,
            lambda path: [domain.time_axis.step_stride(step, interval) for step in loader.load_authored_config(path)["data"]["time_steps_h"]],
        )
        == []
    )
