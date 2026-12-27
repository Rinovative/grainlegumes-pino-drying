"""Licence wait of one case step for a free COMSOL batch seat.

Responsibilities:
  - Check capacity classification, the bounded wait, its record, cancellation, and the outcomes that are no shortage

Design principles:
  - An exhausted wait is neither a scientific attempt nor a solver failure

This module does NOT:
  - Acquire real licenses or suppress genuine solver errors
"""

from __future__ import annotations

import json
import math
import subprocess
from typing import TYPE_CHECKING, Any, cast

import pytest

from src import generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.publication import generation_publication_attempt as attempt_service
from src.generation.runtime import generation_runtime_batch as batch_runtime
from src.generation.runtime import generation_runtime_dispatch_identity as dispatch_identity
from src.generation.runtime import generation_runtime_license as license_service

if TYPE_CHECKING:
    from pathlib import Path

_BATCH = "transient_drying__lentil__test"
_OBSERVED_CAPACITY_TEXT = """
Could not obtain license for 'Brinkman Equations (br)'.
Required product: CFD Module.
License error: -4.
Licensed number of users already reached.
Feature: COMSOL
FlexNet Licensing error:-4,132
"""


class _Clock:
    """Small monotonic clock advanced by bounded fake-process waits."""

    def __init__(self, value: float = 10.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class _WaitingProcess:
    """Fake process that remains alive while the case waits for its solver start."""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock

    @staticmethod
    def poll() -> None:
        return None

    def wait(self, timeout: float) -> int:
        self.clock.value += timeout
        command = "comsol"
        raise subprocess.TimeoutExpired(command, timeout)


def _dispatched_config(config_path: Path, storage: Path, monkeypatch: pytest.MonkeyPatch, allocation_id: str) -> tuple[Any, str]:
    """Admit the inputs of one case, bind the process to its first dispatch, and return its batch with the campaign run id."""
    campaign = generation.cases.config.load_campaign_config(config_path)
    config = campaign.batch(_BATCH)
    lifecycle.create_campaign(campaign, storage_root=storage)
    generation.cases.input_generation.generate_input_cases(config, 1, storage_root=storage)
    run_id = generation.campaign.campaign_run_id(campaign, git_commit="a" * 40)
    monkeypatch.setenv("GENERATION_CAMPAIGN_RUN_ID", run_id)
    _bind_dispatch(monkeypatch, allocation_id, 1)
    return config, run_id


def _bind_dispatch(monkeypatch: pytest.MonkeyPatch, allocation_id: str, submission_index: int) -> None:
    """Bind the process to one campaign case dispatch."""
    monkeypatch.setenv("SLURM_JOB_ID", allocation_id)
    monkeypatch.setenv("SLURM_STEP_ID", "0")
    monkeypatch.setenv("GENERATION_SUBMISSION_INDEX", str(submission_index))
    monkeypatch.setenv("GENERATION_DISPATCH_KEY", dispatch_identity.dispatch_key(allocation_id, submission_index))


def _run(config: Any, storage: Path, work: Path) -> Any:
    """Run case 1 like a campaign step."""
    return generation.runtime.run_case(config, 1, cores_per_case=1, scheduler_kind="slurm", storage_root=storage, work_root=work)


def _wait_record(config: Any, run_id: str, dispatch_key: str, storage: Path) -> dict[str, Any] | None:
    """Load the licence-wait record of one dispatch of case 1."""
    return license_service.load_license_wait(run_id, config.batch_storage_name, config.case_id(1), dispatch_key, storage_root=storage)


def test_license_capacity_classifier_is_strong_and_conservative() -> None:
    """Recognize capacity evidence without broad license/model false positives."""
    assert license_service.unavailable_license_feature(_OBSERVED_CAPACITY_TEXT) == "Brinkman Equations (br)"
    add_on = "Could not obtain license for 'Heat Transfer Module'.\nLicensed number of users already reached."
    assert license_service.unavailable_license_feature(add_on) == "Heat Transfer Module"
    terminal_messages = (
        "Required product is not licensed for this installation.",
        "Could not obtain license for 'CFD Module': invalid license file. License error: -4.",
        "Could not obtain license for 'CFD Module': product is not licensed. License error: -4.",
        "License server configuration error: host unreachable.",
        "Nonlinear solver did not converge.",
    )
    assert all(license_service.unavailable_license_feature(message) is None for message in terminal_messages)


def test_a_started_comsol_is_ended_only_after_its_start_window_and_the_wait_limit_or_at_a_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A COMSOL launched 1 s before the wait limit keeps 300 s for its first solver line; a cancellation ends it at once."""
    clock = _Clock()
    reports: list[float] = []
    monkeypatch.setattr(license_service, "START_WINDOW_SECONDS", 300.0)
    monkeypatch.setattr(batch_runtime.time, "monotonic", clock)

    def started(*, deadline: float = 11.0, first_line: float = math.inf, cancelled: bool = False) -> tuple[bool, float]:
        clock.value = 10.0
        monkeypatch.setattr(batch_runtime, "_captured_startup_text", lambda _prepared: "Stationary Solver 1" if clock() >= first_line else "")
        monkeypatch.setattr(batch_runtime, "runtime_cancellation_requested", lambda: cancelled)
        process = cast("subprocess.Popen[str]", _WaitingProcess(clock))
        solving = batch_runtime._solver_started_or_exited(process, cast("Any", None), deadline=deadline, report_wait=lambda: reports.append(clock()))
        return solving, clock()

    assert started(first_line=200.0) == (True, 200.0)
    assert started() == (False, 310.0)
    assert started(deadline=400.0) == (False, 400.0)
    assert reports
    assert started(cancelled=True) == (False, 10.0)


def test_wait_record_belongs_to_one_dispatch(tmp_path: Path) -> None:
    """Two dispatches of one allocation keep their own records."""
    identity = ("source~transient_drying~wait-record", "source~transient_drying~wait-record~lentil~test", "case_0001")
    for key, started in (("900-4", False), ("900-7", True)):
        license_service.record_license_wait(*identity, key, waited_seconds=3.0, checkout_attempts=2, solver_started=started, storage_root=tmp_path)
    for key, started in (("900-4", False), ("900-7", True)):
        record = license_service.load_license_wait(*identity, key, storage_root=tmp_path)
        assert record is not None
        assert (record["dispatch_key"], record["solver_started"]) == (key, started)
    assert license_service.load_license_wait(*identity, "900-8", storage_root=tmp_path) is None


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["license_capacity", "silent_startup"])
def test_exhausted_wait_is_no_failure_and_a_later_dispatch_solves_the_case(
    mode: str, generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wait that lasts to its limit leaves no failure evidence or scratch; the next dispatch, still starting past the limit, publishes."""
    config_path, _template = generation_config_factory(executable=fake_comsol, license_maximum_wait_seconds=0.6)
    storage, work = tmp_path / "storage", tmp_path / "work"
    config, run_id = _dispatched_config(config_path, storage, monkeypatch, "701")
    monkeypatch.setattr(license_service, "CHECKOUT_PAUSE_SECONDS", 60.0)  # longer than the wait, whose last checkout is at its limit
    monkeypatch.setenv("FAKE_COMSOL_MODE", mode)

    exhausted = _run(config, storage, work)

    assert exhausted.status == "license_wait_exhausted"
    record = _wait_record(config, run_id, "701-1", storage)
    assert record is not None
    assert record["solver_started"] is False
    assert record["waited_seconds"] >= 0.6
    assert not generation.runtime.case_failure_is_recorded(config, 1, storage_root=storage)
    assert attempt_service.latest_case_attempt(config, 1, storage_root=storage) is None
    assert not exhausted.processed_directory.exists()
    assert list(work.iterdir()) == []

    monkeypatch.setenv("FAKE_COMSOL_MODE", "success")
    monkeypatch.setenv("FAKE_COMSOL_DELAY", "1.0")
    monkeypatch.setattr(license_service, "START_WINDOW_SECONDS", 30.0)
    _bind_dispatch(monkeypatch, "702", 2)
    assert _run(config, storage, work).status == "completed"
    assert generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)


@pytest.mark.integration
def test_refused_checkouts_repeat_until_the_solver_starts(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two refused checkouts, each with COMSOL's leftover status file, are repeated; the third process solves the case."""
    config_path, _template = generation_config_factory(executable=fake_comsol, license_maximum_wait_seconds=30.0)
    storage = tmp_path / "storage"
    config, run_id = _dispatched_config(config_path, storage, monkeypatch, "711")
    monkeypatch.setenv("FAKE_COMSOL_MODE", "license_capacity_twice_then_success")

    outcome = _run(config, storage, tmp_path / "work")

    assert outcome.status == "completed"
    record = _wait_record(config, run_id, "711-1", storage)
    assert record is not None
    assert (record["checkout_attempts"], record["solver_started"]) == (3, True)
    timing = json.loads((outcome.processed_directory / "evidence" / "timing.json").read_text(encoding="utf-8"))
    assert timing["license_wait_seconds"] == record["waited_seconds"] > 0.0


@pytest.mark.integration
def test_cancellation_during_the_wait_remains_cancelled(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancellation between two checkouts ends the case as cancelled, not as an exhausted wait."""
    config_path, _template = generation_config_factory(executable=fake_comsol, license_maximum_wait_seconds=30.0)
    storage = tmp_path / "storage"
    config, run_id = _dispatched_config(config_path, storage, monkeypatch, "705")
    monkeypatch.setenv("FAKE_COMSOL_MODE", "license_capacity")
    classify = license_service.unavailable_license_feature

    def cancel_after_refusal(text: str) -> str | None:
        feature = classify(text)
        if feature is not None:
            generation.runtime.request_runtime_cancellation()
        return feature

    monkeypatch.setattr(license_service, "unavailable_license_feature", cancel_after_refusal)
    generation.runtime.reset_runtime_cancellation()
    try:
        with pytest.raises(generation.runtime.CaseInterruptedError):
            _run(config, storage, tmp_path / "work")
    finally:
        generation.runtime.reset_runtime_cancellation()

    assert _wait_record(config, run_id, "705-1", storage) is None
    attempt = attempt_service.latest_case_attempt(config, 1, storage_root=storage)
    assert attempt is not None
    assert attempt.payload["case_state"] == "cancelled"


@pytest.mark.integration
def test_disabled_license_wait_fails_the_case(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the wait off, a refused checkout is an ordinary solver failure."""
    config_path, _template = generation_config_factory(executable=fake_comsol, license_retry_enabled=False)
    storage = tmp_path / "storage"
    config, run_id = _dispatched_config(config_path, storage, monkeypatch, "706")
    monkeypatch.setenv("FAKE_COMSOL_MODE", "license_capacity")

    with pytest.raises(license_service.TemporaryLicenseCapacityError):
        _run(config, storage, tmp_path / "work")

    attempt = attempt_service.latest_case_attempt(config, 1, storage_root=storage)
    assert attempt is not None
    assert (attempt.payload["case_state"], attempt.payload["failure_stage"]) == ("failed", "solver")
    assert _wait_record(config, run_id, "706-1", storage) is None


@pytest.mark.integration
def test_valid_success_overrides_an_earlier_license_warning(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep a complete validated result successful despite an earlier warning."""
    config_path, _template = generation_config_factory(executable=fake_comsol)
    storage = tmp_path / "storage"
    config, _run_id = _dispatched_config(config_path, storage, monkeypatch, "751")
    monkeypatch.setenv("FAKE_COMSOL_MODE", "success_with_license_warning")

    assert _run(config, storage, tmp_path / "work").status == "completed"
    assert generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)
