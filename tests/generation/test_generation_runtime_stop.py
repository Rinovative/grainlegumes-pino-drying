"""Focused controlled-stop lifecycle contracts.

Responsibilities:
  - Check controlled stop, owned process escalation, and that a finished solve is left alone
  - Check that the stall rule's simulated-time minimum is recorded without changing stop control
  - Check that the stall rule applies only to a profile with a time horizon and that a runtime failure detail names the solver progress of its task

Design principles:
  - A fake clock and process make every deadline exact without waiting

This module does NOT:
  - Terminate unrelated processes
"""

from __future__ import annotations

import json
import signal
import subprocess
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.generation.runtime import generation_runtime_batch as batch_runtime
from src.generation.runtime import generation_runtime_stop as stop_service

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_TIMESTAMP = "2026-08-18T00:00:00+00:00"


@dataclass
class _Clock:
    value: float = 0.0

    def __call__(self) -> float:
        return self.value


class _Process:
    """A solver process that ends at ``exit_at`` or on the first signal in ``ends_on``; it records every signal of its group."""

    def __init__(self, clock: _Clock, *, exit_at: float | None = None, ends_on: signal.Signals = signal.SIGTERM) -> None:
        self.pid = 4172
        self.signals: list[signal.Signals] = []
        self._clock, self._exit_at, self._ends_on = clock, exit_at, ends_on
        self._returncode: int | None = None

    def poll(self) -> int | None:
        if self._returncode is None and self._exit_at is not None and self._clock() >= self._exit_at:
            self._returncode = 0
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.poll() is None:
            assert timeout is not None, "Fake process must only receive bounded waits."
            self._clock.value += timeout
        if (completed := self.poll()) is not None:
            return completed
        command = "comsol"
        raise subprocess.TimeoutExpired(command, timeout or 0.0)

    def signal_group(self, process_group_id: int, value: signal.Signals) -> None:
        assert process_group_id == self.pid
        self.signals.append(value)
        if value is self._ends_on:
            self._returncode = -int(value)


def _controller(directory: Path, clock: _Clock, process: _Process, *, timeout: float = 2400.0, **options: Any) -> stop_service.SolverStopController:
    """Return a controller of ``process`` with a 300 s reserve whose COMSOL reports a running solve."""
    (directory / stop_service.STOP_STATUS_FILENAME).write_text("1790892938336\nRunning", encoding="utf-8")
    return stop_service.SolverStopController(
        process,
        directory,
        timeout_seconds=timeout,
        graceful_stop_reserve_seconds=300.0,
        monotonic_clock=clock,
        signal_process_group=process.signal_group,
        timestamp_clock=lambda: _TIMESTAMP,
        **options,
    )


def _rule(decision: Callable[[], float | None], observation: Callable[[], float | None] | None = None) -> stop_service.StallRule:
    """Return the rule that asks for one simulated hour after 900 s."""
    return stop_service.StallRule(
        check_after_seconds=900.0, minimum_simulated_seconds=3600.0, simulated_seconds=decision, observed_simulated_seconds=observation
    )


def test_checkout_termination_uses_only_bounded_term_and_kill_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail closed if an owned checkout survives both bounded signal waits."""
    clock = _Clock()
    survivor = _Process(clock, ends_on=signal.SIGINT)
    monkeypatch.setattr(batch_runtime.os, "killpg", survivor.signal_group)
    with pytest.raises(RuntimeError, match="bounded TERM and KILL waits"):
        batch_runtime._terminate_solver_and_wait(cast("subprocess.Popen[str]", survivor))  # pyright: ignore[reportPrivateUsage]
    assert clock() == 10.0  # two waits of 5 s
    assert survivor.signals == [signal.SIGTERM, signal.SIGKILL]


def test_timeout_requests_stop_at_reserve_then_classifies_clean_controlled_exit(tmp_path: Path) -> None:
    """The stop command and its evidence are written at the reserve; a clean controlled exit remains classified as a timeout."""
    clock = _Clock()
    process = _Process(clock, exit_at=3310.0)
    result = _controller(tmp_path, clock, process, timeout=3600.0).wait_for_exit(cancellation_requested=lambda: False)

    assert (result.exit_code, result.timed_out, result.graceful_stop_requested, result.force_escalated) == (0, True, True, False)
    assert result.minimum_simulated_reached_after_seconds is None
    assert clock() == 3310.0
    assert process.signals == []
    assert (tmp_path / "solved.mph.status").read_text(encoding="utf-8") == "Stop 2\n"
    assert json.loads((tmp_path / "runtime" / "stop.json").read_text(encoding="utf-8")) == {
        "command": "Stop 2",
        "reason": "timeout",
        "requested_at": _TIMESTAMP,
        "schema_kind": "generation_runtime_stop",
    }


def test_hard_deadline_escalates_only_owned_group_until_no_process_remains(tmp_path: Path) -> None:
    """At the hard deadline Cancel, TERM and KILL follow each other, each for the owned process group only."""
    clock = _Clock()
    process = _Process(clock, ends_on=signal.SIGKILL)
    controller = _controller(tmp_path, clock, process, timeout=3600.0, escalation_wait_seconds=5.0)
    result = controller.wait_for_exit(cancellation_requested=lambda: False)

    assert clock() == 3610.0
    assert (result.timed_out, result.force_escalated) == (True, True)
    assert process.poll() == -signal.SIGKILL
    assert process.signals == [signal.SIGTERM, signal.SIGKILL]
    assert (tmp_path / "solved.mph.status").read_text(encoding="utf-8") == "Cancel\n"


def test_a_solve_finished_at_the_stop_moment_is_not_stopped(tmp_path: Path) -> None:
    """A COMSOL that reports Done when the reserve begins just exits: no stop command, no stop reason."""
    clock = _Clock()
    controller = _controller(tmp_path, clock, _Process(clock, exit_at=2100.5))
    status_path = tmp_path / stop_service.STOP_STATUS_FILENAME
    status_path.write_text("1790892938336\nDone", encoding="utf-8")
    assert controller.wait_for_exit(cancellation_requested=lambda: False) == stop_service.StopResult(0, None, False, False)
    assert status_path.read_text(encoding="utf-8") == "1790892938336\nDone"


def test_a_stalled_solver_is_stopped_after_the_check_time_with_its_own_reserve(tmp_path: Path) -> None:
    """Below the simulated minimum after the check time, the solver is stopped as stalled and escalated after one reserve, not at the timeout."""
    clock = _Clock()
    process = _Process(clock)
    result = _controller(tmp_path, clock, process, stall_rule=_rule(lambda: 54.0)).wait_for_exit(cancellation_requested=lambda: False)

    assert (result.stalled, result.timed_out, result.force_escalated) == (True, False, True)
    assert result.minimum_simulated_reached_after_seconds is None
    assert process.signals == [signal.SIGTERM]
    assert 1200.0 <= clock() < 2100.0
    assert json.loads((tmp_path / "runtime" / "stop.json").read_text(encoding="utf-8"))["reason"] == "stalled"


@pytest.mark.parametrize(("simulated", "reached_after"), [(None, None), (7200.0, 0.0)])
def test_an_unknown_or_progressing_simulated_time_never_triggers_the_stall_rule(
    tmp_path: Path, simulated: float | None, reached_after: float | None
) -> None:
    """Only a known simulated time below the minimum stops the solver; the timeout stays the backstop otherwise."""
    clock = _Clock()
    controller = _controller(tmp_path, clock, _Process(clock, exit_at=1500.0), stall_rule=_rule(lambda: simulated, lambda: simulated))
    result = controller.wait_for_exit(cancellation_requested=lambda: False)
    assert (result.reason, result.exit_code) == (None, 0)
    assert result.minimum_simulated_reached_after_seconds == reached_after


def test_recording_the_minimum_leaves_the_stall_decision_reads_unchanged(tmp_path: Path) -> None:
    """The minimum time comes from the observation reader alone, before the check time; the decision reader is read only from there on."""
    clock = _Clock()
    decision_reads: list[float] = []

    def decision_reader() -> float:
        decision_reads.append(clock())
        return 54.0

    rule = _rule(decision_reader, lambda: 5.0 * clock())
    controller = _controller(tmp_path, clock, _Process(clock), poll_interval_seconds=10.0, stall_rule=rule)
    result = controller.wait_for_exit(cancellation_requested=lambda: False)
    assert result.stalled
    assert decision_reads == [900.0]
    assert result.minimum_simulated_reached_after_seconds == 720.0


def test_a_minimum_reached_only_at_process_exit_is_recorded_by_the_final_observation(tmp_path: Path) -> None:
    """The observation reader is read once more after the process has exited, because the last solver output may arrive with the exit."""
    clock = _Clock()
    process = _Process(clock, exit_at=100.0)
    rule = _rule(lambda: 10.0, lambda: 4000.0 if process.poll() is not None else 10.0)
    result = _controller(tmp_path, clock, process, poll_interval_seconds=10.0, stall_rule=rule).wait_for_exit(cancellation_requested=lambda: False)
    assert result.reason is None
    assert result.minimum_simulated_reached_after_seconds == 100.0


def test_a_failing_observation_reader_changes_no_stop_decision(tmp_path: Path) -> None:
    """An observation error is ignored: the solver still runs to its own exit and no minimum time is invented."""
    clock = _Clock()

    def broken_reader() -> float:
        message = "stdout unreadable"
        raise OSError(message)

    rule = _rule(lambda: 7200.0, broken_reader)
    controller = _controller(tmp_path, clock, _Process(clock, exit_at=50.0), poll_interval_seconds=10.0, stall_rule=rule)
    result = controller.wait_for_exit(cancellation_requested=lambda: False)
    assert (result.reason, result.exit_code) == (None, 0)
    assert result.minimum_simulated_reached_after_seconds is None


def test_a_reserve_outside_the_timeout_is_refused() -> None:
    """The graceful-stop reserve must lie strictly inside the timeout."""
    with pytest.raises(ValueError, match="0 < graceful_stop_reserve_seconds < timeout_seconds"):
        stop_service.validate_stop_timing(timeout_seconds=3600.0, graceful_stop_reserve_seconds=3600.0)


_STALL_RULE = {"check_after_seconds": 900.0, "minimum_simulated_seconds": 3600.0}
_TRANSIENT_HEADER = "Step Time Stepsize Res Jac Sol Order Tfail NLfail LinErr LinRes\n"


def _profile_config(profile: str, *, rule: dict[str, float] | None = None) -> Any:
    """Return a config stub of ``profile``; as in the resolved configuration only the transient profile has a time section, hence a horizon."""
    scientific = {"time": {"start": 0.0, "stop": 168.0}} if profile == "transient_drying" else {}
    return cast("Any", SimpleNamespace(scientific_values=scientific, execution_values={"runtime": {} if rule is None else {"stall_stop": rule}}))


@pytest.mark.parametrize(
    ("profile", "configured", "applies"),
    [("transient_drying", _STALL_RULE, True), ("steady_flow", _STALL_RULE, False), ("transient_drying", None, False)],
)
def test_the_stall_rule_applies_only_to_a_profile_with_a_time_horizon(
    tmp_path: Path, profile: str, configured: dict[str, float] | None, applies: bool
) -> None:
    """A stationary solve never reports simulated time: with a rule configured, a steady case builds none and records no stall_progress."""
    config = _profile_config(profile, rule=configured)
    rule = batch_runtime._stall_rule(config, cast("Any", SimpleNamespace(runtime_directory=tmp_path)))  # pyright: ignore[reportPrivateUsage]
    assert (rule is not None) is applies
    for reached in (412.5, None):  # an unobserved minimum stays explicit
        result = stop_service.StopResult(0, None, False, False, reached)
        progress = batch_runtime._stall_progress(config, result)  # pyright: ignore[reportPrivateUsage]
        assert progress == ({"minimum_simulated_seconds": 3600.0, "reached_after_seconds": reached} if applies else None)


def test_the_stall_rule_records_the_minimum_with_its_own_uncached_reader(tmp_path: Path) -> None:
    """The decision reader keeps its refresh cache; the observation reader sees appended solver rows at once."""
    stdout = tmp_path / "stdout.log"
    stdout.write_text(_TRANSIENT_HEADER + "1 10 1 2 1 2 1 0 0 1e-3 1e-4\n", encoding="utf-8")
    config = _profile_config("transient_drying", rule=_STALL_RULE)
    rule = batch_runtime._stall_rule(config, cast("Any", SimpleNamespace(runtime_directory=tmp_path)))  # pyright: ignore[reportPrivateUsage]
    assert rule is not None
    assert rule.observed_simulated_seconds is not None
    assert (rule.simulated_seconds(), rule.observed_simulated_seconds()) == (10.0, 10.0)
    with stdout.open("a", encoding="utf-8") as stream:
        stream.write("2 4000 3990 4 2 4 1 0 0 1e-3 1e-4\n")
    assert (rule.simulated_seconds(), rule.observed_simulated_seconds()) == (10.0, 4000.0)


_STATIONARY_LOG = (
    "Iter SolEst ResEst Damping Stepsize #Res #Jac #Sol LinErr LinRes\n"
    "36 1e-3 1e-2 1.0 1e-3 5 3 6 1e-14 1e-16\n"
    "37 1e-4 1e-3 1.0 1e-4 6 4 8 2e-14 2e-16\n"
)
_TRANSIENT_LOG = _TRANSIENT_HEADER + "1 3600 1 2 1 2 1 0 0 1e-3 1e-4\n2 7200 1 2 1 2 1 0 0 1e-3 1e-4\n"


@pytest.mark.parametrize(
    ("profile", "reason", "solver_log", "expected"),
    [
        ("steady_flow", "solver_error", _STATIONARY_LOG, "solver_error: exited at nonlinear iteration 37 after 120 s solving"),
        ("transient_drying", "solver_error", _TRANSIENT_LOG, "solver_error: exited at 2.00 h of 168 h simulated after 120 s solving"),
        ("transient_drying", "solver_error", _STATIONARY_LOG, "solver_error: exited at nonlinear iteration 37 after 120 s solving"),
        ("steady_flow", "solver_error", "", "solver_error: exited at no progress reported after 120 s solving"),
        (
            "transient_drying",
            "stalled",
            _TRANSIENT_LOG,
            "stalled: exited at 2.00 h of 168 h simulated after 120 s solving (threshold: 1 h simulated after 900 s)",
        ),
    ],
    ids=["steady", "transient", "transient_before_its_time_steps", "no_progress", "stalled"],
)
def test_a_failure_detail_names_the_solver_progress_of_its_task(
    tmp_path: Path, profile: str, reason: batch_runtime.RuntimeFailureReason, solver_log: str, expected: str
) -> None:
    """Simulated hours of the horizon, else the last stationary iteration, else none reported; only a stalled solve adds its rule."""
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "stdout.log").write_text(solver_log, encoding="utf-8")
    config, prepared = _profile_config(profile, rule=_STALL_RULE), cast("Any", SimpleNamespace(work_directory=tmp_path))
    detail = batch_runtime._runtime_failure_detail(config, prepared, reason, 120.4, cause="exited at ")  # pyright: ignore[reportPrivateUsage]
    assert detail == expected
