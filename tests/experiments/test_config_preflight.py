"""Validate side-effect-free workflow classification on test-owned YAMLs.

Responsibilities:
  - Check side-effect-free classification of matching, wrong, and mixed workflow YAMLs
  - Check that saved-config resume is validated structurally, without the live scientific implementation

Design principles:
  - Schema content determines workflow rather than filenames

This module does NOT:
  - Execute a classified workflow or create run artifacts
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import yaml
from support import configs

from src import common
from src.experiments.config import experiments_config_loader as loader
from src.experiments.config import experiments_config_preflight as preflight

if TYPE_CHECKING:
    from pathlib import Path

_SEARCH = common.paths.get_project_root() / "configs/03_learning/steady_flow/search.yaml"


@pytest.mark.parametrize(
    ("workflow", "expected_family"),
    [
        ("train", preflight.EXPERIMENT_FAMILY),
        ("optuna", preflight.OPTUNA_FAMILY),
    ],
)
def test_matching_workflow_is_admitted(
    tmp_path: Path,
    workflow: str,
    expected_family: str,
) -> None:
    """Classify one complete artificial experiment and the maintained search file."""
    path = configs.write_config(tmp_path, configs.direct_config()) if workflow == "train" else _SEARCH
    options = {} if workflow == "train" else {"family": "uno", "train_dataset": "flow", "drying_dataset": "drying"}

    result = preflight.validate_workflow(path, requested_workflow=workflow, **options)

    assert result.family == expected_family
    assert result.task == "steady_flow"
    assert result.run_label


@pytest.mark.parametrize(
    ("requested_workflow", "payload_family"),
    [("train", "optuna"), ("optuna", "direct")],
)
def test_wrong_workflow_is_rejected(
    tmp_path: Path,
    requested_workflow: str,
    payload_family: str,
) -> None:
    """Reject cross-family dispatch by naming the launcher operation that runs the config."""
    path = configs.write_config(tmp_path, configs.direct_config()) if payload_family == "direct" else _SEARCH

    right_workflow = "optuna" if payload_family == "optuna" else "train"
    with pytest.raises(loader.ConfigError, match=rf"scripts/slurm_ml\.sh RESOURCE_OPTIONS {right_workflow} "):
        preflight.validate_workflow(path, requested_workflow=requested_workflow)


def test_mixed_root_is_never_classified_by_filename(tmp_path: Path) -> None:
    """Fail closed when one YAML root mixes experiment and search ownership."""
    payload = configs.direct_config()
    payload["trials"] = {}
    path = configs.write_yaml(tmp_path / "search.yaml", payload)

    with pytest.raises(loader.ConfigError, match="mixes experiment and search sections"):
        preflight.validate_workflow(path, requested_workflow="optuna")


def _saved_run_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Write one strict resolved config at its test-owned storage run path."""
    storage = tmp_path / "storage"
    monkeypatch.setenv("STORAGE_ROOT", str(storage))
    resolved = configs.resolve(configs.direct_config(), storage_root=storage)
    run_dir = common.paths.resolve_config_run_dir(resolved)
    run_dir.mkdir(parents=True)
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(resolved), encoding="utf-8")
    return config_path, run_dir


@pytest.mark.parametrize(
    "override",
    [
        {"length": 4},
        {"train_dataset": "another_dataset"},
        {"revision": "fixed"},
    ],
)
def test_saved_effective_resume_refuses_semantic_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    override: dict[str, Any],
) -> None:
    """Do not reinterpret a saved effective config using authored-config overrides."""
    config_path, run_dir = _saved_run_config(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="does not accept semantic overrides"):
        preflight.validate_workflow(config_path, requested_workflow="train", resume=run_dir, **override)


def test_saved_resume_preflight_does_not_recompute_layout_identity_with_the_live_implementation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The implementation that runs a saved config is chosen after the preflight, so only its structure is checked here."""
    config_path, run_dir = _saved_run_config(tmp_path, monkeypatch)
    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    saved["run"]["layout"]["model_label"] = "fno_m9x9_h8_l2"  # what a naming edit after the run does to the live label
    config_path.write_text(yaml.safe_dump(saved), encoding="utf-8")
    before = config_path.read_bytes()

    result = preflight.validate_workflow(config_path, requested_workflow="train", resume=run_dir)

    assert result.unit_run_dirs == (run_dir.resolve(),)
    assert config_path.read_bytes() == before
    with pytest.raises(loader.ConfigError, match="Model label contradicts"):
        loader.validate_resolved_config(saved)


def test_saved_resume_preflight_accepts_explicit_renamed_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An exact self-contained saved config remains usable at its renamed path."""
    config_path, run_dir = _saved_run_config(tmp_path, monkeypatch)
    before = config_path.read_bytes()
    renamed = tmp_path / "storage" / "renamed_resume_bundle"
    run_dir.rename(renamed)
    saved = renamed / "config.yaml"
    result = preflight.validate_workflow(saved, requested_workflow="train", resume=renamed)
    assert result.source_path == saved.resolve()
    assert saved.read_bytes() == before
