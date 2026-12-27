"""Protect the console progress and failure context of Evaluation artifact runs.

Responsibilities:
  - Check the forward average of the completion line
  - Check that failure context is reported while the original exception escapes
  - Check the once-per-minute heartbeat

Design principles:
  - Assertions target reported values, identifiers and the line cadence, not console line layout

This module does NOT:
  - Measure scientific solver duration or publish artifact tensors
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest
import torch

from src.analysis.artifacts import analysis_artifact_performance as performance


def _reporter(*, total_cases: int) -> performance.ArtifactProgressReporter:
    return performance.ArtifactProgressReporter(
        task="transient_drying",
        run="uno_example",
        stage_label="a0",
        checkpoint_label="best",
        device=torch.device("cpu"),
        dtype="float32",
        total_cases=total_cases,
        split="id",
        output_root=Path("/workspace/artifacts/example"),
    )


def test_completion_line_averages_the_forward_time_over_every_timed_call(capsys: pytest.CaptureFixture[str]) -> None:
    """Accumulate every completed case and forward call across phases into the final forward average."""
    reporter = _reporter(total_cases=4)
    reporter.startup()
    with reporter.phase("inference"):
        for index in range(4):
            reporter.case_started(case_id=f"case_{index:04d}", material="lentil", rollout_steps=161)
            reporter.case_completed(
                case_id=f"case_{index:04d}",
                material="lentil",
                forward_calls=1370,
                timed_forward_calls=1000,
                model_forward_seconds=10.0,
            )
    capsys.readouterr()

    reporter.done()

    line = capsys.readouterr().out
    assert "4 cases" in line
    assert "forward avg 10.00 ms" in line  # 40 s over the 4000 timed calls, not the 5480 calls


def test_reused_stage_shows_no_forward_average(capsys: pytest.CaptureFixture[str]) -> None:
    """Report no forward average for a target whose cases were all admitted from a complete stage."""
    reporter = _reporter(total_cases=2)
    reporter.case_reused(case_id="case_0001", material="lentil")
    reporter.case_reused(case_id="case_0002", material="lentil")

    reporter.done()

    line = capsys.readouterr().out
    assert "2 cases" in line
    assert "forward avg" not in line


def test_failure_reports_phase_and_last_case_and_preserves_exception(capsys: pytest.CaptureFixture[str]) -> None:
    """Report where the failure happened while the exact error escapes."""
    phase = "finalization"
    reporter = _reporter(total_cases=4)
    reporter.case_started(case_id="case_0007", material="lentil", rollout_steps=161)
    message = "exact scientific failure"

    with pytest.raises(ValueError, match=message), reporter.phase(phase):
        raise ValueError(message)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert phase in captured.err
    assert "case_0007" in captured.err
    assert "/workspace/artifacts/example" in captured.err


class _Clock:
    """Controllable replacement for the module's monotonic clock."""

    def __init__(self) -> None:
        self.now = time.perf_counter()

    def __call__(self) -> float:
        return self.now


def test_running_phase_prints_a_heartbeat_at_most_once_per_minute(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report progress for a long phase no more often than every sixty seconds."""
    clock = _Clock()
    monkeypatch.setattr(performance, "perf_counter", clock)
    reporter = _reporter(total_cases=5)
    reporter.startup()
    capsys.readouterr()

    def complete(index: int, *, advance: float) -> list[str]:
        clock.now += advance
        reporter.case_completed(case_id=f"case_{index}", material="lentil", forward_calls=1, timed_forward_calls=1, model_forward_seconds=0.01)
        return capsys.readouterr().out.splitlines()

    assert complete(1, advance=61.0) != []
    assert complete(2, advance=30.0) == []
    heartbeat = complete(3, advance=31.0)
    assert len(heartbeat) == 1
    line = heartbeat[0]
    progress = re.search(r"progress (\d+)/(\d+) cases \((\d+)%\)", line)
    assert progress is not None
    assert tuple(int(value) for value in progress.groups()) == (3, 5, 60)  # completed, total, percent
    assert "lentil" in [field.strip() for field in line.split("|")]
    rate = re.search(r"(\d+\.\d+) cases/min", line)
    assert rate is not None
    assert float(rate.group(1)) == pytest.approx(3 / (122.0 / 60.0), abs=0.01)  # three cases in the 122 s the fake clock advanced
    elapsed = re.search(r"elapsed (\d+) min (\d+) s", line)
    assert elapsed is not None
    assert 60 * int(elapsed.group(1)) + int(elapsed.group(2)) == 122
    assert complete(4, advance=1.0) == []
