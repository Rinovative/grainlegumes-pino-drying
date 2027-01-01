"""Exercise CLI parsing, delegation, dry-run isolation, and failure status.

Responsibilities:
  - Check CLI parsing, artifact delegation, dry-run isolation, result lines, failure status, redaction, and the Optuna logger level
  - Check that training publishes no evaluation artifact and that a bounded artifact build needs an explicitly named role

Design principles:
  - Invalid requests fail before side effects; held-out roles are evaluated only by the explicit artifact command

This module does NOT:
  - Perform production training or contact external tracking services
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import optuna
import pytest
import torch
from support import configs

from src import analysis, common, datasets, experiments, learning
from src.experiments.cli import cli_build_artifacts, cli_config_preflight, cli_optuna, cli_train
from src.experiments.tuning import experiments_tuning_study as studies

_CLI_USAGE_ERROR = 2


@pytest.mark.parametrize(
    ("main", "leading"),
    [(cli_train.main, ["experiment.yaml"]), (cli_config_preflight.main, ["train", "experiment.yaml"])],
    ids=["train", "config-preflight"],
)
def test_an_abbreviated_option_is_refused(main: Any, leading: list[str]) -> None:
    """No parser reads the start of an option as the option."""
    with pytest.raises(SystemExit) as captured:
        main([*leading, "--rev", "again"])

    assert captured.value.code == _CLI_USAGE_ERROR


def test_config_preflight_cli_forwards_its_overrides(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass the overrides through the public preflight parser and print the summary the launcher reads."""
    calls: dict[str, object] = {}

    def validate(path: str, **kwargs: object) -> SimpleNamespace:
        calls["path"] = path
        calls.update(kwargs)
        return SimpleNamespace(
            family="experiment",
            task="transient_drying",
            canonical_path="configs/03_learning/transient_drying/experiments/example.yaml",
            run_label="transient-example",
            bound_source_tree="0123456789ab-fedcba987654",
        )

    monkeypatch.setattr(experiments.config.preflight, "validate_workflow", validate)

    assert cli_config_preflight.main(["train", "example.yaml", "--length", "8", "--seed", "3", "--revision", "again"]) == 0

    assert (calls["length"], calls["seed"], calls["revision"]) == (8, 3, "again")
    assert capsys.readouterr().out.endswith("\ttransient-example\t0123456789ab-fedcba987654\n")


def _cuda_zero_resolution() -> learning.device.DeviceResolution:
    """Return a CUDA decision without querying test-host hardware."""
    device = torch.device("cuda", 0)
    metadata = learning.device.DeviceRuntimeMetadata(
        requested_policy="cuda",
        resolved_device=str(device),
        device_type="cuda",
        pytorch_version=str(torch.__version__),
        cuda_index=0,
        cuda_device_name="restricted fixture GPU",
    )
    return learning.device.DeviceResolution(
        requested_policy="cuda",
        device=device,
        device_type="cuda",
        cuda_index=0,
        metadata=metadata,
    )


def test_training_publishes_no_held_out_artifacts_and_the_artifact_cli_is_their_explicit_call(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training ends without any evaluation artifact and says so; only the separate artifact command evaluates held-out roles."""
    run_dir = tmp_path / "renamed completed bundle"
    training_call: dict[str, object] = {}
    artifact_cli_call: dict[str, object] = {}

    def capture_run(*_args: object, **kwargs: object) -> dict[str, object]:
        training_call.update(kwargs)
        return {
            "run_dir": run_dir,
            "result": {
                "status": "completed",
                "best_epoch": 1,
                "best_metric": 0.5,
                "phase_seconds": {"startup": 5.0, "training": 70.0, "validation": 12.0},
            },
            "device_resolution": _cuda_zero_resolution(),
        }

    def reject_artifacts(*_args: object, **_kwargs: object) -> object:
        pytest.fail("training reached held-out artifact evaluation")

    def capture_build(**kwargs: object) -> dict[str, object]:
        artifact_cli_call.update(kwargs)
        return {}

    monkeypatch.setattr(experiments.run, "run_experiment", capture_run)
    for name in ("cleanup_runtime", "load_prepared_run_artifacts", "build_artifacts"):
        monkeypatch.setattr(analysis.artifacts.service, name, reject_artifacts)
    with pytest.raises(SystemExit) as refused:
        cli_train.main(["experiment.yaml", "--artifacts", "selected"])
    assert refused.value.code == _CLI_USAGE_ERROR
    capsys.readouterr()

    options = "--device cpu --length 20 --train-dataset synthetic_train --seed 19 --revision fixed-loss"
    assert cli_train.main(["experiment.yaml", *options.split()]) == 0
    forwarded = {
        "device": "cpu",
        "length": 20,
        "train_dataset": "synthetic_train",
        "seed": 19,
        "revision": "fixed-loss",
    }
    assert {name: training_call[name] for name in forwarded} == forwarded
    assert "output_root" not in training_call
    final = capsys.readouterr().out.splitlines()[-1]
    assert final.startswith("Post-training artifacts: none, ID-test and OOD are evaluated only by cli_build_artifacts | total ")
    for part in ("startup 5 s", "training 1 min 10 s", "validation 12 s", "other "):
        assert part in final

    monkeypatch.setattr(analysis.artifacts.service, "build_artifacts", capture_build)
    scope = ["--runs-root", str(tmp_path), "--dataset-root", str(tmp_path / "raw")]
    assert cli_build_artifacts.main([*scope, "--device", "cuda", "--split", "material_ood"]) == 0
    assert artifact_cli_call["device_policy"] == "cuda"
    assert artifact_cli_call["dataset_root"] == tmp_path / "raw"
    # The canonical build releases exactly the named roles; without --airflow-run-dir it adds no condition C.
    assert artifact_cli_call["roles"] == ("material_ood",)
    assert artifact_cli_call["airflow_run_dir"] is None


def test_artifact_cli_task_selects_only_its_own_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve ``--task`` to that task's folder below the experiments root, never to the runs of every task."""
    roots: list[object] = []
    monkeypatch.setattr(common.paths, "get_experiments_root", lambda: tmp_path)
    monkeypatch.setattr(analysis.artifacts.service, "build_artifacts", lambda **kwargs: roots.append(kwargs["runs_root"]) or [])

    assert cli_build_artifacts.main(["--task", "transient_drying", "--dataset-root", str(tmp_path / "datasets"), "--split", "id"]) == 0
    assert roots == [tmp_path / "transient_drying"]


def test_artifact_cli_forwards_the_validation_role_and_refuses_an_unknown_or_repeated_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation is named like a held-out role, but in a call of its own; Train is no artifact role and no role is named twice."""
    command = ["--run-dir", str(tmp_path / "run"), "--dataset-root", str(tmp_path / "02_datasets")]
    assert cli_build_artifacts.main([*command, "--split", "validation", "--split", "id"]) == 1
    assert "never both" in capsys.readouterr().err  # the service refuses the pair before it even looks for the missing run
    roles: list[object] = []
    monkeypatch.setattr(analysis.artifacts.service, "build_artifacts", lambda **kwargs: roles.append(kwargs["roles"]) or [])
    assert cli_build_artifacts.main([*command, "--split", "validation"]) == 0
    assert roles == [("validation",)]
    for named, message in ((["--split", "train"], "invalid choice"), (["--split", "validation"] * 2, "at most once")):
        with pytest.raises(SystemExit) as refused:
            cli_build_artifacts.main([*command, *named])
        assert refused.value.code == _CLI_USAGE_ERROR
        assert message in capsys.readouterr().err
    assert len(roles) == 1


def test_artifact_cli_delegates_bounded_transient_scope_to_noncanonical_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward exact split/cases/device while bypassing full canonical generation."""
    captured: dict[str, object] = {}

    def capture_scoped(**kwargs: object) -> object:
        captured.update(kwargs)
        return kwargs["output_root"]

    service = analysis.artifacts.service
    monkeypatch.setattr(service, "build_scoped_transient_artifact", capture_scoped)
    monkeypatch.setattr(service, "build_artifacts", lambda **_kwargs: pytest.fail("bounded CLI reached full artifact generation"))
    run_dir = tmp_path / "run"
    output_root = tmp_path / "scoped artifact"

    roots = ["--run-dir", str(run_dir), "--dataset-root", str(tmp_path / "datasets"), "--output-root", str(output_root)]
    scope = ["--case-id", "case-a", "--case-id", "case-c", "--split", "material_ood", "--device", "cuda"]
    assert cli_build_artifacts.main([*roots, *scope, "--airflow-run-dir", str(tmp_path / "steady run")]) == 0
    assert captured == {
        "run_dir": run_dir,
        "dataset_root": tmp_path / "datasets",
        "output_root": output_root,
        "split": "material_ood",
        "case_ids": ["case-a", "case-c"],
        "device_policy": "cuda",
        "airflow_run_dir": tmp_path / "steady run",
        "time_step_h": None,  # no --time-step-h: the run's trained steps
    }


@pytest.mark.parametrize(
    "scope",
    [[], ["--one-case", "--output-root", "scoped"], ["--one-case", "--output-root", "scoped", "--split", "id", "--split", "material_ood"]],
    ids=["canonical", "bounded", "bounded-two-roles"],
)
def test_artifact_cli_evaluates_no_held_out_role_unless_the_caller_names_it(
    scope: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No build has a default role: without ``--split`` (bounded: exactly one) it is refused before any evaluation."""
    for name in ("build_artifacts", "build_scoped_transient_artifact"):
        monkeypatch.setattr(analysis.artifacts.service, name, lambda **_kwargs: pytest.fail("an unnamed held-out role reached evaluation"))

    with pytest.raises(SystemExit) as refused:
        cli_build_artifacts.main(["--run-dir", str(tmp_path / "run"), *scope])

    assert refused.value.code == _CLI_USAGE_ERROR
    assert "--split" in capsys.readouterr().err


def test_train_cli_rejects_an_impossible_seed_before_dispatch(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Name the option at the CLI boundary instead of failing later inside the run service."""
    monkeypatch.setattr(experiments.run, "run_experiment", lambda *_args, **_kwargs: pytest.fail("invalid override reached training"))

    assert cli_train.main(["unused.yaml", "--seed", "-1"]) == 1
    assert "--seed" in capsys.readouterr().err


def test_train_cli_rejects_an_invalid_override_before_any_run_is_allocated(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The public command surfaces the loader's refusal as a config error and leaves the output root untouched."""
    config_path = configs.write_config(tmp_path, configs.transient_config(), canonical_root=tmp_path)

    assert cli_train.main([str(config_path), "--length", "0"]) == 1

    error_type, _, message = capsys.readouterr().err.strip().splitlines()[-1].partition(": ")
    assert error_type.rsplit(".", 1)[-1] == "ConfigError"
    assert "training.length" in message
    assert not (tmp_path / "storage").exists()


@pytest.mark.parametrize(
    ("result", "exit_code", "fields"),
    [
        (
            {"status": "no_eligible_checkpoint", "best_epoch": None, "training_outcome": {"eligible_points": 0, "budget_progress": 1.0}},
            2,
            # The documented marker of a run without an eligible checkpoint, with the eligible validation points it counts.
            {r"unsuccessful: no eligible checkpoint\W+(\d+) eligible": 0},
        ),
        (
            {"status": "diverged", "best_epoch": 2, "best_metric": 0.5, "training_outcome": {"eligible_points": 2, "budget_progress": 0.25}},
            0,
            # The best checkpoint and the documented divergence marker with the budget share in percent.
            {r"best epoch (\d+)": 2, r"best metric (\S+)": 0.5, r"diverged at (\S+) % of the budget": 25.0},
        ),
    ],
    ids=["no-eligible-checkpoint", "diverged"],
)
def test_the_status_line_names_the_end_status_of_the_run(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, result: dict[str, Any], exit_code: int, fields: dict[str, float]
) -> None:
    """A run without an eligible checkpoint exits 2 and counts its eligible points; a diverged run keeps its best and names its budget share."""
    outcome = {"run_dir": Path("run"), "result": result, "device_resolution": _cuda_zero_resolution()}
    monkeypatch.setattr(experiments.run, "run_experiment", lambda *_args, **_kwargs: outcome)

    assert cli_train.main(["experiment.yaml"]) == exit_code

    status_line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Training status:"))
    assert status_line.removeprefix("Training status:").split()[0] == result["status"]
    for pattern, value in fields.items():
        match = re.search(pattern, status_line)
        assert match is not None, pattern
        assert float(match[1]) == pytest.approx(value, rel=1e-3)


def test_a_study_dry_run_describes_the_study_its_run_would_start_and_creates_nothing(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The options reach the study, the run gets the limits of its invocation, and the library logger stays at WARNING."""
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setattr(datasets.packages.manifest, "load_package_manifest", lambda *_args, **_options: {"dataset_digest": "d"})
    started: list[tuple[studies.Study, dict[str, object]]] = []
    monkeypatch.setattr(studies, "run_study", lambda study, **limits: started.append((study, limits)))
    search = common.paths.get_project_root() / "configs/03_learning/transient_drying/search.yaml"
    command = [str(search), "--architecture", "urno", "--physics", "--length-share", "1/4", "--train-dataset", "data", "--revision", "b"]
    previous = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.INFO)
    try:
        assert cli_optuna.main([*command, "--dry-run"]) == 0
        assert optuna.logging.get_verbosity() == optuna.logging.WARNING
    finally:
        optuna.logging.set_verbosity(previous)
    plan = json.loads(capsys.readouterr().out)
    assert not started

    assert cli_optuna.main([*command, "--n-trials", "3", "--device", "cpu"]) == 0
    [(study, limits)] = started
    assert (plan["study_name"], plan["folder"]) == ("urno_physics_part-1_share-1-4", str(study.folder))
    assert limits == {"n_trials": 3, "device": "cpu"}
    assert not (tmp_path / "storage").exists()


def test_train_cli_prints_the_result_with_storage_relative_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Show status, best epoch, metric and the run folder relative to the storage root."""
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path))
    run_dir = tmp_path / "03_experiments" / "run-a"
    monkeypatch.setattr(
        experiments.run,
        "run_experiment",
        lambda *_args, **_kwargs: {
            "run_dir": run_dir,
            "result": {"status": "completed", "best_epoch": 3, "best_metric": 0.0123456},
            "device_resolution": _cuda_zero_resolution(),
        },
    )

    assert cli_train.main(["experiment.yaml"]) == 0

    output = capsys.readouterr().out
    for expected in ("Training status: completed", "best epoch 3", "1.235e-02", "03_experiments/run-a"):
        assert expected in output
    assert str(tmp_path) not in output


def test_cli_failures_are_nonzero_and_redact_credentials(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return failure status while keeping credential-shaped values out of errors."""

    def fail_run(*_args: object, **_kwargs: object) -> dict[str, object]:
        msg = "api_key=never-disclose"
        raise RuntimeError(msg)

    def fail_build(**_kwargs: object) -> dict[str, object]:
        msg = "generation failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(experiments.run, "run_experiment", fail_run)
    monkeypatch.setattr(analysis.artifacts.service, "build_artifacts", fail_build)

    assert cli_train.main(["unused.yaml"]) == 1
    training_error = capsys.readouterr().err
    assert "RuntimeError" in training_error
    assert "api_key=<redacted>" in training_error
    assert "never-disclose" not in training_error
    assert cli_optuna.main(["unused.yaml", "--architecture", "fno"]) == 1
    assert cli_build_artifacts.main(["--runs-root", str(tmp_path), "--split", "id"]) == 1


def test_saved_effective_resume_cli_uses_run_config_without_repeating_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Send the immutable saved config and exact leaf to the existing service."""
    run_dir = tmp_path / "saved run"
    calls: dict[str, object] = {}

    def run(path: object, **kwargs: object) -> dict[str, object]:
        calls["path"] = path
        calls.update(kwargs)
        return {
            "run_dir": run_dir,
            "result": {"status": "completed", "best_epoch": 1, "best_metric": 0.5},
            "device_resolution": SimpleNamespace(device=torch.device("cpu")),
        }

    monkeypatch.setattr(experiments.run, "run_experiment", run)
    assert cli_train.main(["--resume", str(run_dir)]) == 0
    assert Path(str(calls["path"])) == run_dir / "config.yaml"
    assert calls["resume"] == str(run_dir)
    assert all(calls[key] is None for key in ("length", "train_dataset", "revision", "seed"))
