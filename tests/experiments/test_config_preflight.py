"""Validate side-effect-free workflow classification on test-owned YAMLs.

Responsibilities:
  - Check side-effect-free classification of matching, wrong, and mixed workflow YAMLs
  - Check that the matched overrides reach the plan resolution: a fractional window on a quarter-hour step resolves, one that
    is no whole number of calls is refused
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
    """Classify one complete artificial request for each public workflow."""
    payload = configs.direct_config() if workflow == "train" else configs.optuna_config()
    path = configs.write_config(tmp_path, payload) if workflow == "train" else configs.write_yaml(tmp_path / "study.yaml", payload)

    result = preflight.validate_workflow(path, requested_workflow=workflow)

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
    payload = configs.optuna_config() if payload_family == "optuna" else configs.direct_config()
    path = configs.write_config(tmp_path, payload) if payload_family == "direct" else configs.write_yaml(tmp_path / "study.yaml", payload)

    right_workflow = "optuna" if payload_family == "optuna" else "train"
    with pytest.raises(loader.ConfigError, match=rf"scripts/slurm_ml\.sh RESOURCE_OPTIONS {right_workflow} "):
        preflight.validate_workflow(path, requested_workflow=requested_workflow)


def test_mixed_root_is_never_classified_by_filename(tmp_path: Path) -> None:
    """Fail closed when one YAML root mixes direct and Optuna ownership."""
    payload = configs.direct_config()
    payload["study"] = {}
    path = configs.write_yaml(tmp_path / "looks_like_search.yaml", payload)

    with pytest.raises(ValueError, match="mixes normal experiment and Optuna wrapper"):
        preflight.inspect_config(path)


def test_matched_overrides_reach_loader_before_training_plan_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate the train workflow using the requested B horizon in hours, B target, and continuation scale."""
    raw = configs.transient_matched_config()
    raw["data"]["time_steps_h"] = [0.25]
    path = configs.write_config(tmp_path, raw)
    original = preflight.loader.apply_training_overrides
    captured: dict[str, Any] = {}

    def capture(raw: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return original(raw, **kwargs)

    monkeypatch.setattr(preflight.loader, "apply_training_overrides", capture)
    result = preflight.validate_workflow(path, requested_workflow="train", rollout_length_h=0.5, lr_scale=0.5)

    assert result.task == "transient_drying"
    assert (captured["rollout_length_h"], captured["lr_scale"]) == (0.5, 0.5)
    # The hourly step makes no whole number of calls of the same half hour, so the resolution of the overridden plan refuses it.
    raw["data"]["time_steps_h"] = [1.0]
    with pytest.raises(ValueError, match=r"not a whole multiple of the step 1\.0 h"):
        preflight.validate_workflow(configs.write_config(tmp_path / "hourly", raw), requested_workflow="train", rollout_length_h=0.5)


@pytest.mark.parametrize(
    "override",
    [{"rollout_length_h": 6.0}, {"lr_scale": 0.5}],
    ids=["rollout-length-h", "lr-scale"],
)
def test_matched_overrides_are_rejected_for_optuna_workflow(
    tmp_path: Path,
    override: dict[str, Any],
) -> None:
    """Keep the matched-plan overrides out of the Optuna interface."""
    path = configs.write_yaml(tmp_path / "study.yaml", configs.optuna_config())

    with pytest.raises(ValueError, match="require a transient matched_a1_b plan"):
        preflight.validate_workflow(path, requested_workflow="optuna", **override)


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
        {"epochs": 4},
        {"train_dataset": "another_dataset"},
        {"rollout_length_h": 4.0},
        {"lr_scale": 0.5},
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


def test_resume_preflight_is_train_only(tmp_path: Path) -> None:
    """Keep the exact-resume option out of the Optuna workflow."""
    path = configs.write_yaml(tmp_path / "study.yaml", configs.optuna_config())

    with pytest.raises(ValueError, match="--resume applies only to the train workflow"):
        preflight.validate_workflow(path, requested_workflow="optuna", resume=tmp_path / "run")


def test_saved_resume_preflight_does_not_recompute_layout_identity_with_the_live_implementation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The implementation that runs a saved config is chosen after the preflight, so only its structure is checked here."""
    config_path, run_dir = _saved_run_config(tmp_path, monkeypatch)
    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    saved["run"]["layout"]["a0_id"] = "f" * 16  # what a scientific edit after the run does to the live allocation digest
    config_path.write_text(yaml.safe_dump(saved), encoding="utf-8")
    before = config_path.read_bytes()

    result = preflight.validate_workflow(config_path, requested_workflow="train", resume=run_dir)

    assert result.unit_run_dirs == (run_dir.resolve(),)
    assert config_path.read_bytes() == before
    with pytest.raises(loader.ConfigError, match="Initial run layout identity"):
        loader.validate_resolved_config(saved)


def test_saved_resume_preflight_refuses_another_stage_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stage selection other than the saved stage is refused as the run service refuses it."""
    config_path, run_dir = _saved_run_config(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="only its exact saved stage"):
        preflight.validate_workflow(config_path, requested_workflow="train", resume=run_dir, train_stages=("b",))


def test_saved_resume_preflight_selects_an_a1_with_its_own_k_as_a1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The folder ``a1k-8`` shows A1's own k; the stage selection still calls the stage a1."""
    storage = tmp_path / "storage"
    monkeypatch.setenv("STORAGE_ROOT", str(storage))
    raw = configs.transient_matched_config()
    raw["training"]["a1"]["units_per_update"] = 8
    a1 = configs.resolve_plan(raw, output_root=storage / "03_experiments").a1
    run_dir = common.paths.resolve_config_run_dir(a1)
    config_path = configs.write_yaml(run_dir / "config.yaml", dict(a1))

    result = preflight.validate_workflow(config_path, requested_workflow="train", resume=run_dir, train_stages=("a1",))

    assert (run_dir.name, result.unit_run_dirs) == ("a1k-8", (run_dir.resolve(),))


def test_saved_single_resume_preflight_accepts_explicit_renamed_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An exact self-contained saved config remains usable at its renamed path."""
    config_path, run_dir = _saved_run_config(tmp_path, monkeypatch)
    before = config_path.read_bytes()
    renamed = tmp_path / "storage" / "renamed_resume_bundle"
    run_dir.rename(renamed)
    saved = renamed / "config.yaml"
    result = preflight.validate_workflow(saved, requested_workflow="train", resume=renamed)
    assert result.source_path == saved.resolve()
    assert saved.read_bytes() == before


def test_saved_branched_resume_preflight_rejects_lost_parent_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parent-linked B recovery cannot acquire direct-bundle relocation semantics."""
    storage = tmp_path / "storage"
    monkeypatch.setenv("STORAGE_ROOT", str(storage))
    plan = configs.resolve_plan(configs.transient_matched_config(), output_root=storage / "03_experiments")
    run_dir = common.paths.resolve_config_run_dir(plan.b)
    config_path = configs.write_yaml(run_dir / "config.yaml", dict(plan.b))
    before = config_path.read_bytes()
    renamed = storage / "renamed_b_bundle"
    run_dir.rename(renamed)
    saved = renamed / "config.yaml"
    with pytest.raises(ValueError, match="Physical result path contradicts"):
        preflight.validate_workflow(saved, requested_workflow="train", resume=renamed)
    assert saved.read_bytes() == before
