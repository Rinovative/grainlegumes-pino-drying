"""Protect the information content and redaction of the console reporting.

Responsibilities:
  - Check the run start block, the event line, the end line, the startup line and the line of a study
  - Check that every failed or interrupted run is advised the rerun of the same command
  - Check that paths are relative to the storage root and credentials never reach diagnostics

Design principles:
  - Assertions protect information content without freezing incidental prose

This module does NOT:
  - Publish W&B data or calculate training metrics
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from support import configs

from src import experiments

if TYPE_CHECKING:
    from pathlib import Path

# One rendered wall duration: ``12 s``, ``3 min 05 s`` or ``1 h 02 min``.
_DURATION = r"\b(?:\d+ h \d+ min|\d+ min \d+ s|\d+ s)\b"
_UNIT_SECONDS = {"h": 3600, "min": 60, "s": 1}


def _reporter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> experiments.console.ConsoleReporter:
    """Build a reporter whose run folder lies under a test-owned storage root."""
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path))
    return experiments.console.ConsoleReporter(
        config=configs.resolve(configs.direct_config()),
        run_dir=tmp_path / "03_experiments" / "run-a",
    )


def _field(line: str, pattern: str) -> tuple[str, ...]:
    """Return the groups of the field ``pattern`` locates in ``line``; a missing field fails the test."""
    match = re.search(pattern, line)
    assert match is not None, f"{pattern!r} locates no field in {line!r}"
    return match.groups()


def _seconds(duration: str) -> int:
    """Return the whole seconds one rendered duration shows."""
    return sum(int(value) * _UNIT_SECONDS[unit] for value, unit in re.findall(r"(\d+) (h|min|s)\b", duration))


def test_run_lines_carry_progress_information_with_storage_relative_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Show start block, event lines with budget progress and point, and the end line without absolute paths."""
    reporter = _reporter(tmp_path, monkeypatch)
    reporter.startup(resolved_device="cpu")
    start_lines = capsys.readouterr().out.splitlines()
    assert len(start_lines) <= 4
    assert reporter.config["run"]["name"] in start_lines[0]
    assert "cpu" in start_lines[0]
    assert "new run" in start_lines[0]
    assert f"seed {reporter.config['run']['seed']}" in start_lines[0]
    assert any(f"budget {reporter.config['training']['length']} cases" in line for line in start_lines)

    reporter.event(
        7,
        {
            "epoch": 2.0,
            "budget/progress": 0.5,
            "validation/point": 5.0,
            "train/loss_total": 0.03215,
            "train/loss_data": 0.03215,
            f"id/{reporter.objective_id}": 0.01234,
            "checkpoint/new_best": 1.0,
            "optimization/learning_rate": 3.88e-4,
            "system/event_duration_seconds": 12.8,
            "system/train_duration_seconds": 10.0,
            "system/id_evaluation_duration_seconds": 2.0,
            "system/train_samples_per_second": 45.0,
        },
    )
    plain_event = {"epoch": 3.0, "budget/progress": 0.55, "train/loss_total": 0.03, "train/loss_data": 0.03, "optimization/learning_rate": 3.88e-4}
    reporter.event(8, plain_event)
    # A controlled clock: training starts 4 s after the reporter, whatever this test's own setup took.
    monkeypatch.setattr(experiments.console.time, "perf_counter", lambda: reporter._started + 4.0)
    reporter.startup_phase("training_start", {"updates_per_epoch": 1})
    # A drying run ends on its supervised transitions; the line shows them, not the units, against the budget.
    budget = {
        "unit": "supervised_transitions",
        "total": 40,
        "units": 2,
        "supervised_transitions": 42,
        "train_seconds": 9.5,
        "validated_point": 10,
        "skipped_points": [],
    }
    reporter.final({"best_epoch": 2, "completed_epoch": 3, "best_metric": 0.01234, "budget": budget}, total_wall_seconds=125.0)
    evaluated, plain, _startup, end = capsys.readouterr().out.splitlines()
    assert _field(evaluated, r"\bepoch (\d+)") == ("2",)
    assert _field(evaluated, r"\bstep (\d+)") == ("7",)
    assert float(_field(evaluated, r"(\d+(?:\.\d+)?)\s*%")[0]) == pytest.approx(50.0)
    assert _field(evaluated, r"\bpoint\s+(\d+)/(\d+)") == ("5", "10")
    assert float(_field(evaluated, r"\bloss (\S+)")[0]) == pytest.approx(0.03215, rel=1e-3)
    assert float(_field(evaluated, r"\bval (\S+)\s+\*best\b")[0]) == pytest.approx(0.01234, rel=1e-3)
    assert float(_field(evaluated, r"\blr (\S+)")[0]) == pytest.approx(3.88e-4, rel=1e-3)
    assert _seconds(_field(evaluated, f"({_DURATION})")[0]) == pytest.approx(12.8, abs=0.5)
    assert float(_field(evaluated, r"(\d+(?:\.\d+)?) units/s")[0]) == pytest.approx(45.0)
    assert "val" not in plain
    assert "point" not in plain
    assert "[" not in evaluated  # a single loss term is not repeated as a component
    assert end.split()[0] == "completed"
    assert _field(end, r"\b(\d+) epochs\b") == ("3",)
    assert _field(end, r"\b(\d+) of (\d+) (\w+)") == ("42", "40", "supervised_transitions")
    assert _seconds(_field(end, rf"({_DURATION}) optimisation")[0]) == pytest.approx(budget["train_seconds"], abs=0.5)
    assert _field(end, r"\bbest epoch (\d+)") == ("2",)
    assert float(_field(end, rf"\b{re.escape(reporter.objective_id)} (\S+)")[0]) == pytest.approx(0.01234, rel=1e-3)
    seconds = {name: _seconds(_field(end, rf"\b{name} ({_DURATION})")[0]) for name in ("total", "startup", "training", "validation", "other")}
    assert seconds == {"total": 125, "startup": 4, "training": 10, "validation": 2, "other": 125 - 4 - 10 - 2}
    assert _field(end, r"\brun (\S+)") == ("03_experiments/run-a",)
    assert str(tmp_path) not in "".join(start_lines) + evaluated + plain + end


def test_start_block_names_the_loader_workers_that_actually_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A worker count capped by the allocation's CPUs shows the effective count, not the configured one."""
    reporter = _reporter(tmp_path, monkeypatch)
    reporter.config["data"]["num_workers"] = 8
    monkeypatch.setattr(experiments.config.loader.os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    reporter.startup(resolved_device="cpu")
    data_line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("data "))
    assert data_line.endswith("| workers 4")


def test_loss_components_share_the_epoch_line_only_when_several_remain(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Append compact components when more than the total loss exists."""
    reporter = _reporter(tmp_path, monkeypatch)
    reporter.event(1, {"train/loss_total": 0.03, "train/loss_data": 0.03, "train/loss_data_T": 0.0168, "train/loss_data_phi": 0.015})

    line = capsys.readouterr().out
    assert len(line.splitlines()) == 1
    assert "T 1.68e-02" in line
    assert "phi 1.50e-02" in line


def test_startup_phases_print_one_line_and_failures_name_the_last_phase(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Collect startup phases into one line and show details only for a failed startup."""
    reporter = _reporter(tmp_path, monkeypatch)
    reporter.startup_phase("dataset_resolved", {"dataset_id": "train", "cases": 2, "items": 152, "grid": "126x201", "additional_sources": 0})
    reporter.startup_phase("scaler_cache", {"state": "hit"})
    assert capsys.readouterr().out == ""
    reporter.failure(RuntimeError("boom"), status="failed")
    stopped = capsys.readouterr().err
    assert "scaler_cache" in stopped
    assert "boom" in stopped

    reporter.startup_phase("training_start", {"updates_per_epoch": 76})
    line = capsys.readouterr().out
    assert len(line.splitlines()) == 1
    for expected in ("startup", "2 Train cases", "152 items", "126x201", "scaler hit", "76 updates/epoch"):
        assert expected in line


def test_a_failed_and_an_interrupted_run_are_advised_the_same_rerun(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rerun of the same command decides whether the run continues, restarts or is refused, so every end advises it."""
    reporter = _reporter(tmp_path, monkeypatch)

    reporter.failure(RuntimeError("boom"), status="failed")
    failed = capsys.readouterr().err.splitlines()[-1]
    reporter.failure(KeyboardInterrupt(), status="interrupted")
    interrupted = capsys.readouterr().err.splitlines()[-1]

    assert "rerun the same command" in failed
    assert failed == interrupted


def test_console_failure_does_not_disclose_secrets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redact credentials from both startup and failure diagnostics; the caller owns any traceback."""
    secret = "synthetic-credential-value"  # noqa: S105 - artificial redaction sentinel
    monkeypatch.setenv("WANDB_API_KEY", secret)
    config = configs.resolve(configs.direct_config())
    reporter = experiments.console.ConsoleReporter(config=config, run_dir=tmp_path)

    reporter.startup(resolved_device="cpu")
    message = f"api_key={secret}"
    reporter.failure(RuntimeError(message), status="failed")

    captured = capsys.readouterr()
    visible = captured.out + captured.err
    assert secret not in visible
    assert "<redacted>" in captured.err
    assert "FAILED" in captured.err
    assert "Traceback" not in captured.err


def test_a_study_line_names_the_study_what_happened_and_where_its_draws_stand(capsys: pytest.CaptureFixture[str]) -> None:
    """The one line of an opening, a trial and an end carries every count of the allocation."""
    experiments.console.study_event("fno_part-1_share-1-8", "trial 4 scored", {"total": 160, "without_value": 2})
    line = capsys.readouterr().out
    assert _field(line, r"^study (\S+)") == ("fno_part-1_share-1-8",)
    assert "trial 4 scored" in line
    assert re.findall(r"\b(\d+) (total|without value)\b", line) == [("160", "total"), ("2", "without value")]
