"""Focused contracts for non-authoritative case runtime progress.

Responsibilities:
  - Check incremental progress, the complete step history and its CSV, atomic reporting, the dispatch binding, freshness, and log resets

Design principles:
  - Progress remains non-authoritative and monitoring failures are nonfatal

This module does NOT:
  - Decide scientific success or replace persisted terminal evidence
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.runtime import generation_runtime_batch as runtime_service
from src.generation.runtime import generation_runtime_progress as progress

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return the receipt directory of one test-owned campaign run."""
    execution = tmp_path / "run/execution"
    monkeypatch.setattr(progress.campaign_evidence, "campaign_execution_directory", lambda *_args, **_kwargs: execution)
    return common.paths.resolve_generation_slurm_directory(execution)


def test_transient_parser_uses_only_complete_supported_numeric_rows() -> None:
    """Parse the last complete transient row; a row without its table heading is no evidence."""
    result = progress.ComsolProgressParser().consume(
        [
            "<---- Time-Dependent Solver 1 in Transient Drying/Transient Drying Solution",
            "Step Time Stepsize Res Jac Sol Order Tfail NLfail LinErr LinRes",
            "1 360 0.075 2 3 4 1 0 5 1e-8 2e-9",
            "2 720 0.00938 5 6 7 2 1 15 2e-8 3e-9",
            "3 1080 0.01",
        ]
    )
    expected = {
        "parser_state": "available",
        "comsol_section": "transient_drying",
        "step_index": 2,
        "simulated_time_seconds": 720.0,
        "step_size_seconds": 0.00938,
        "residual_evaluations": 5,
        "jacobian_evaluations": 6,
        "linear_solves": 7,
        "order": 2,
        "time_failures": 1,
        "nonlinear_failures": 15,
    }
    assert {name: result[name] for name in expected} == expected
    unsupported = progress.ComsolProgressParser().consume(["2 720 0.00938 5 6 7 2 1 15 2e-8 3e-9"])
    assert unsupported == {"parser_state": "unavailable"}


def test_step_history_keeps_every_complete_transient_row_and_skips_other_tables(tmp_path: Path) -> None:
    """The finished log yields the whole time-stepping history in order, without stationary, partial or unsupported rows, and the CSV keeps it all.

    COMSOL marks output steps with ``out`` after the step size; such rows count, a misplaced marker makes the row unsupported.
    """
    lines = [
        "Iter      SolEst      ResEst     Damping    Stepsize #Res #Jac #Sol   LinErr   LinRes",
        "   1          64     3.2e+04   0.0100000          65    2    1    2  2.3e-13  3.1e-15",
        "Step        Time    Stepsize      Res  Jac  Sol Order Tfail NLfail   LinErr   LinRes",
        "           Current Progress:   4 % - Assembling residual",
        "  26        3150      0.4259       83   29   83     1     0      1  1.5e-15  2.3e-15",
        "  27        3600         450 out   86   30   86     1     0      0  1.2e-15  2.2e-15",
        "  28        5400         900   96 out   32   96     1     0      0  1.2e-15  2.5e-15",
        "  29        6300",
    ]

    rows = progress.transient_step_history(lines)
    live = progress.ComsolProgressParser().consume(lines)

    assert len(progress.TRANSIENT_STEP_HISTORY_COLUMNS) == len(rows[0])
    assert rows == [(26, 3150.0, 0.4259, 83, 29, 83, 1, 0, 1, 1.5e-15, 2.3e-15), (27, 3600.0, 450.0, 86, 30, 86, 1, 0, 0, 1.2e-15, 2.2e-15)]
    assert (live["step_index"], live["simulated_time_seconds"], live["step_size_seconds"]) == (27, 3600.0, 450.0)
    assert progress.transient_step_history(lines[:2]) == []

    (tmp_path / "stdout.log").write_text("\n".join(lines), encoding="utf-8")
    runtime_service._write_solver_step_history(cast("Any", SimpleNamespace(runtime_directory=tmp_path)))
    written = (tmp_path / "solver_steps.csv").read_text(encoding="utf-8").splitlines()
    assert written[1:] == ["26,3150.0,0.4259,83,29,83,1,0,1,1.5e-15,2.3e-15", "27,3600.0,450.0,86,30,86,1,0,0,1.2e-15,2.2e-15"]


def test_stationary_parser_reports_iteration_and_raw_comsol_stage() -> None:
    """Recognize the retained stationary heading and nonlinear table."""
    parser = progress.ComsolProgressParser()

    result = parser.consume(
        [
            "<---- Stationary Solver 1 in Stationary Airflow/Stationary Airflow Solution",
            "Iter SolEst ResEst Damping Stepsize #Res #Jac #Sol LinErr LinRes",
            "4 3.6e-13 1.7e+04 1.0 5.8e-13 6 4 8 2.7e-14 6e-16",
            "---------- Current Progress: 100 % - Assembling residual",
            "malformed stationary row",
        ]
    )

    assert result["parser_state"] == "available"
    assert result["comsol_section"] == "stationary_airflow"
    assert result["nonlinear_iteration"] == 4
    assert result["comsol_progress_percent"] == 100
    assert "simulated_time_seconds" not in result


def test_reporter_is_incremental_atomic_rate_limited_and_terminal(
    tmp_path: Path,
    receipts: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve partial lines and write changes, heartbeat, and terminal state."""
    started = datetime(2026, 1, 1, tzinfo=UTC)
    clock = iter(
        (
            started,
            started,
            started + timedelta(seconds=20),
            started + timedelta(seconds=40),
            started + timedelta(seconds=321),
            started + timedelta(seconds=322),
        )
    )
    monkeypatch.setattr(progress, "_utc_now", lambda: next(clock))
    stdout = tmp_path / "stdout.log"
    initial = b"Step Time Stepsize Res Jac Sol Order Tfail NLfail LinErr LinRes\n1 0.1"
    stdout.write_bytes(initial)
    receipt = receipts / "12-3.json"
    reporter = progress.RuntimeProgressReporter("run", "12-3")
    reporter.reset_stdout(stdout)

    assert reporter.update(phase="starting_solver", force=True)
    first = json.loads(receipt.read_text(encoding="utf-8"))
    first_inode = receipt.stat().st_ino
    assert first["phase"] == "transient_drying"
    assert first["step_index"] is None

    appended = b" 0.1 2 3 4 1 0 0 0 0\n"
    with stdout.open("ab") as stream:
        stream.write(appended)
    assert reporter.update(phase="starting_solver")
    assert receipt.stat().st_ino != first_inode
    assert json.loads(receipt.read_text(encoding="utf-8"))["step_index"] == 1
    assert reporter.update(phase="starting_solver") is False
    assert reporter.update(phase="starting_solver")
    assert reporter.update(phase="completed", terminal=True)
    terminal = json.loads(receipt.read_text(encoding="utf-8"))
    assert terminal["phase"] == "completed"
    assert terminal["terminal"] is True
    assert stdout.read_bytes() == initial + appended


def test_loader_admits_only_the_requested_dispatch_and_marks_missing_malformed_and_stale(receipts: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each dispatch of one allocation reads its own receipt; every receipt fault is explicit unavailable evidence."""
    assert progress.load_runtime_progress("run", "12-3")["reason"] == "not_reported"
    assert not receipts.exists()

    recorded_at = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(progress, "_utc_now", lambda: recorded_at)
    for dispatch_key in ("12-3", "12-5"):
        assert progress.RuntimeProgressReporter("run", dispatch_key).update(phase="preparing", force=True)
        fresh = progress.load_runtime_progress("run", dispatch_key, now=recorded_at + timedelta(seconds=5))
        assert (fresh["availability"], fresh["dispatch_key"], fresh["age_seconds"], fresh["stale"]) == ("available", dispatch_key, 5.0, False)
    assert progress.load_runtime_progress("run", "12-3", now=recorded_at + timedelta(seconds=601))["stale"] is True

    (receipts / "12-5.json").replace(receipts / "12-3.json")
    assert progress.load_runtime_progress("run", "12-3")["reason"] == "foreign_dispatch"
    (receipts / "12-3.json").write_text("not json\n", encoding="utf-8")
    assert progress.load_runtime_progress("run", "12-3")["reason"] == "invalid_or_unavailable"


def test_checkout_log_reset_cannot_reuse_stale_solver_progress(tmp_path: Path, receipts: Path) -> None:
    """Reset parser offsets and state when the owned startup log is truncated."""
    receipt = receipts / "12-3.json"
    stdout = tmp_path / "stdout.log"
    stdout.write_text("Time-Dependent Solver 1 in Transient Drying\n", encoding="utf-8")
    reporter = progress.RuntimeProgressReporter("run", "12-3")
    reporter.reset_stdout(stdout)
    assert reporter.update(phase="starting_solver", force=True)
    assert json.loads(receipt.read_text(encoding="utf-8"))["phase"] == "transient_drying"

    stdout.write_text("Licensed number of users already reached\n", encoding="utf-8")
    reporter.reset_stdout(stdout)
    assert reporter.update_license_acquisition(
        window_seconds=3.0,
        window_limit_seconds=17.0,
        checkout_attempt_count=2,
        last_result="temporary_license_capacity",
        force=True,
    )

    loaded = json.loads(receipt.read_text(encoding="utf-8"))
    assert loaded["phase"] == "acquiring_comsol_license"
    assert loaded["parser_state"] == "unavailable"
    assert loaded["license_checkout_attempt_count"] == 2


@pytest.mark.integration
def test_monitoring_failure_does_not_change_the_simulated_case_path(
    generation_config_factory: Any,
    fake_comsol: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep a fake solver execution successful when no progress receipt can be written."""
    config_path, _template = generation_config_factory(executable=fake_comsol)
    campaign = generation.cases.config.load_campaign_config(config_path)
    config = campaign.batches[0]
    storage = tmp_path / "storage"
    lifecycle.create_campaign(campaign, storage_root=storage)
    generation.cases.input_generation.generate_input_cases(config, 1, storage_root=storage)
    prepared = generation.runtime.prepare_case_work_directory(config, 1, storage_root=storage, work_root=tmp_path / "work")

    receipt_directory = tmp_path / "receipts"
    receipt_directory.write_text("a file where the directory of the receipts belongs\n", encoding="utf-8")
    monkeypatch.setattr(progress, "_progress_receipt_path", lambda _run_id, key, **_kwargs: receipt_directory / f"{key}.json")

    result = generation.runtime.execute_prepared_case(
        config,
        prepared,
        cores_per_case=1,
        worker_slot=0,
        progress_reporter=progress.RuntimeProgressReporter("run", "12-3"),
        scheduler_kind="local",
    )

    assert result.canonical_case.path.is_file()
    assert (prepared.runtime_directory / "stdout.log").is_file()
