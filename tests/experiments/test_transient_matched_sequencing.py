"""Protect matched A0 -> B -> A1 stage sequencing, reuse, and retry admission.

Responsibilities:
  - Check ordered execution and completed-A0 reuse
  - Check that changed A0 science is refused at an existing leaf and that another epoch budget is another seed group
  - Check that an inadmissible A0 handoff prevents B allocation and that a childless failure can retry

Design principles:
  - Fake leaf execution and receipt services give deterministic evidence of what the run service dispatches
  - Parent records, saved configs, and leaf directories are real test-owned files

This module does NOT:
  - Train models, measure budgets, or validate receipt contents
  - Cover the continuation of a leaf, which the run-allocation module owns
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import pytest
from support import configs

from src import common
from src.experiments import experiments_matched_budget as budget
from src.experiments import experiments_run as run_service
from src.experiments.config import experiments_config_loader as config_loader
from src.experiments.config import experiments_config_transient_plan as plan_service
from src.learning.transient.learning_transient_handoff import HANDOFF_DIRECTORY

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    """Write one test-owned authored matched plan at its canonical task path."""
    return configs.write_config(tmp_path, configs.transient_matched_config(), canonical_root=tmp_path)


def _install_stage_fakes(monkeypatch: pytest.MonkeyPatch, *, fail_arm: str | None = None) -> tuple[list[str], list[Path]]:
    """Replace leaf execution, A0's handoff check and the receipt read; return the executed arms and the checked A0 leaves."""
    executions: list[str] = []
    handoff_checks: list[Path] = []

    def fake_execute(config: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        arm = str(config["training"]["comparison_arm"])
        executions.append(arm)
        if arm == fail_arm:
            msg = f"stage {arm} failure"
            raise RuntimeError(msg)
        return {
            "run_dir": _create_leaf(config),
            "result": {"status": "completed", "best_epoch": 1, "best_metric": 0.5},
            "device_resolution": kwargs["device_resolution"],
        }

    monkeypatch.setattr(run_service, "_run_resolved_experiment", fake_execute)
    monkeypatch.setattr(run_service, "_validate_reusable_stage_a", lambda run_dir, **_kwargs: handoff_checks.append(run_dir))
    monkeypatch.setattr(budget, "load_b_receipt", lambda *_args, **_kwargs: {"test": "receipt"})
    return executions, handoff_checks


def _requested_plan(output_root: Path) -> plan_service.MatchedA1BPlan:
    """Resolve the authored plan under one output root, as the run service does."""
    plan = configs.resolve_plan(configs.transient_matched_config(), output_root=output_root)
    return plan_service.MatchedA1BPlan(*(run_service._with_output_root(config, output_root) for config in plan.stages))


def _create_leaf(config: Mapping[str, Any]) -> Path:
    """Create one finished stage leaf with its exact saved effective config; A0 also holds its handoff."""
    run_dir = common.paths.resolve_config_run_dir(config)
    configs.write_yaml(run_dir / "config.yaml", config)
    common.serialization.atomic_write_json(common.paths.resolve_run_summary_path(run_dir), {"status": "completed"})
    if config["training"]["comparison_arm"] == "a0":
        common.serialization.atomic_write_json(run_dir / HANDOFF_DIRECTORY / "manifest.json", {})
    return run_dir


def test_selected_b_reuses_the_completed_shared_a0_without_rerunning_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_path: Path) -> None:
    """An unselected A0 is admitted through the handoff guard and never executed again."""
    executions, handoff_checks = _install_stage_fakes(monkeypatch)
    a0_dir = _create_leaf(_requested_plan(tmp_path).a0)

    outcome = run_service.run_experiment(config_path, device="cpu", output_root=tmp_path, train_stages=("b",))

    assert executions == ["b"]
    assert set(handoff_checks) == {a0_dir}
    assert outcome["stage_runs"]["a0"] == a0_dir


def test_existing_a0_with_changed_science_at_the_same_name_is_refused_with_the_revision_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_path: Path
) -> None:
    """Changed A0 science under an existing seed group is a different A0, never a continuation."""
    executions, _handoff_checks = _install_stage_fakes(monkeypatch)
    plan = _requested_plan(tmp_path)
    changed = copy.deepcopy(plan.a0)
    changed["optimizer"]["lr"] = float(plan.a0["optimizer"]["lr"]) * 2
    changed["run"]["layout"]["a0_id"] = config_loader.allocation_digest(changed)[:16]
    assert changed["run"]["layout"]["a0_id"] != plan.a0["run"]["layout"]["a0_id"]
    a0_dir = _create_leaf(changed)

    with pytest.raises(run_service.RunLifecycleError, match=r"optimizer\.lr.*--revision"):
        run_service.run_experiment(config_path, device="cpu", output_root=tmp_path, train_stages=("a0",))

    assert executions == []
    assert (a0_dir / HANDOFF_DIRECTORY / "manifest.json").is_file()


def test_another_a0_epoch_budget_trains_in_its_own_seed_group_beside_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_path: Path
) -> None:
    """A0's epoch budget names its seed group, so a different budget needs no revision and never touches the first A0."""
    executions, _handoff_checks = _install_stage_fakes(monkeypatch)
    budget_epochs = int(_requested_plan(tmp_path).a0["training"]["budget_epochs"])

    first = run_service.run_experiment(config_path, device="cpu", output_root=tmp_path, train_stages=("a0",))
    other = run_service.run_experiment(config_path, device="cpu", output_root=tmp_path, train_stages=("a0",), epochs=budget_epochs + 1)

    assert f"__ep-{budget_epochs}__" in first["run_dir"].parent.name
    assert f"__ep-{budget_epochs + 1}__" in other["run_dir"].parent.name
    assert first["run_dir"].parent.parent == other["run_dir"].parent.parent
    assert executions == ["a0", "a0"]


def test_inadmissible_a0_handoff_prevents_b_allocation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_path: Path) -> None:
    """A completed A0 without admissible handoff evidence never permits B allocation."""
    executions, _handoff_checks = _install_stage_fakes(monkeypatch)

    def reject_handoff(*_args: Any, **_kwargs: Any) -> None:
        msg = "handoff admission failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(run_service, "_validate_reusable_stage_a", reject_handoff)

    with pytest.raises(RuntimeError, match="handoff admission failure"):
        run_service.run_experiment(config_path, device="cpu", output_root=tmp_path)

    assert executions == ["a0"]


def test_a0_failure_before_allocation_allows_an_exact_fresh_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_path: Path) -> None:
    """A stage's failure ends the plan with its own error, before B and A1; the same command then runs the whole plan in strict order."""
    failed, _handoff_checks = _install_stage_fakes(monkeypatch, fail_arm="a0")

    with pytest.raises(RuntimeError, match="stage a0 failure"):
        run_service.run_experiment(config_path, device="cpu", output_root=tmp_path)

    assert failed == ["a0"]
    retried, handoff_checks = _install_stage_fakes(monkeypatch)

    outcome = run_service.run_experiment(config_path, device="cpu", output_root=tmp_path)

    assert retried == ["a0", "b", "a1"]
    assert handoff_checks
    assert [(stage, path.name) for stage, path in outcome["stage_runs"].items()] == [("a0", "a0"), ("b", "b"), ("a1", "a1")]
    assert (outcome["run_dir"], outcome["training_status"]) == (outcome["stage_runs"]["a1"], "completed")
    assert outcome["experiment_record"].is_file()
