"""Control one owned COMSOL process through its documented status-file protocol.

Responsibilities:
  - Validate bounded graceful-stop and hard-timeout timing contracts
  - Publish COMSOL status commands inside one owned workspace, but never over a finished solve
  - Persist concise stop-request evidence with an explicit reason and timestamp
  - Escalate an unresponsive owned process group through Cancel, TERM, and KILL
  - Stop a solver gracefully when its simulated time stalls below a configured minimum
  - Record the solving time at which the simulated time first reached that minimum, without influencing any stop decision

Design principles:
  - Graceful stopping precedes process-group escalation at the hard deadline
  - Injected time and wait boundaries make lifecycle behavior directly testable

This module does NOT:
  - Start COMSOL processes or prepare case workspaces
  - Classify solver output or publish simulation results
  - Signal process groups that were not supplied as owned solver processes
"""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from src import common

STOP_COMMAND = "Stop 2\n"
CANCEL_COMMAND = "Cancel\n"
STOP_STATUS_FILENAME = "solved.mph.status"
STOP_EVIDENCE_FILENAME = "stop.json"
STOP_EVIDENCE_SCHEMA_KIND = "generation_runtime_stop"
DEFAULT_POLL_INTERVAL_SECONDS = 0.25
DEFAULT_ESCALATION_WAIT_SECONDS = 5.0

StopReason = Literal["timeout", "stalled", "cancelled"]


class OwnedSolverProcess(Protocol):
    """Describe the owned process boundary required for stop control."""

    pid: int

    def poll(self) -> int | None:
        """Return the process status when it has exited."""
        ...

    def wait(self, timeout: float | None = None) -> int:
        """Wait for process completion and return its status."""
        ...


WaitProcess = Callable[[OwnedSolverProcess, float | None], int]
SignalProcessGroup = Callable[[int, signal.Signals], None]
MonotonicClock = Callable[[], float]
TimestampClock = Callable[[], str]
CancellationRequested = Callable[[], bool]
ProgressCallback = Callable[[], None]
SimulatedSeconds = Callable[[], float | None]


@dataclass(frozen=True, slots=True)
class StallRule:
    """
    Stop a solver whose simulated time is still below a minimum after a fixed solving time.

    Attributes
    ----------
    check_after_seconds : float
        Solving time, measured from controller construction, after which the rule applies.
    minimum_simulated_seconds : float
        Simulated time the solver must have reached by then.
    simulated_seconds : SimulatedSeconds
        Latest simulated time reported by the solver, or ``None`` while none is known.
        An unknown time never triggers the rule; the timeout remains the backstop.
    observed_simulated_seconds : SimulatedSeconds | None, optional
        Independent reader of the same solver output, used only to record when the minimum is first
        reached; it never informs a stop decision and its failures are ignored.

    """

    check_after_seconds: float
    minimum_simulated_seconds: float
    simulated_seconds: SimulatedSeconds
    observed_simulated_seconds: SimulatedSeconds | None = None

    def __post_init__(self) -> None:
        """Reject non-positive thresholds."""
        if not (self.check_after_seconds > 0.0 and self.minimum_simulated_seconds > 0.0):
            msg = "Stall rule thresholds must be positive."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class StopResult:
    """
    Describe one owned solver process after lifecycle stop control.

    Attributes
    ----------
    exit_code : int
        Final process exit status.
    reason : StopReason | None
        The accepted graceful-stop reason, if a stop was requested.
    graceful_stop_requested : bool
        Whether the COMSOL ``Stop 2`` command was published.
    force_escalated : bool
        Whether the hard deadline required ``Cancel`` and process-group signals.
    minimum_simulated_reached_after_seconds : float | None
        Solving time, measured from controller construction like ``StallRule.check_after_seconds``,
        at which the stall rule's simulated time was first observed at or above its minimum;
        ``None`` without a stall rule or when that was never observed.

    """

    exit_code: int
    reason: StopReason | None
    graceful_stop_requested: bool
    force_escalated: bool
    minimum_simulated_reached_after_seconds: float | None = None

    @property
    def timed_out(self) -> bool:
        """Return whether timeout control, rather than cancellation, ended the case."""
        return self.reason == "timeout"

    @property
    def stalled(self) -> bool:
        """Return whether the stall rule ended the case."""
        return self.reason == "stalled"


def _utc_timestamp() -> str:
    """Return one timezone-aware UTC evidence timestamp."""
    return datetime.now(UTC).isoformat()


def _default_wait(process: OwnedSolverProcess, timeout: float | None) -> int:
    """Wait through the owned process interface."""
    return process.wait(timeout=timeout)


def _default_signal_process_group(process_group_id: int, value: signal.Signals) -> None:
    """Signal one caller-owned solver process group."""
    os.killpg(process_group_id, value)


def validate_stop_timing(*, timeout_seconds: float, graceful_stop_reserve_seconds: float) -> None:
    """
    Validate one hard timeout and its earlier graceful-stop reserve.

    Parameters
    ----------
    timeout_seconds : float
        Positive hard deadline measured from solver start.
    graceful_stop_reserve_seconds : float
        Positive time reserved before the hard deadline for COMSOL controlled stop.

    Raises
    ------
    ValueError
        If the reserve is not strictly inside the timeout interval.

    """
    if timeout_seconds <= 0.0:
        msg = f"timeout_seconds must be positive, got {timeout_seconds!r}."
        raise ValueError(msg)
    if not 0.0 < graceful_stop_reserve_seconds < timeout_seconds:
        msg = (
            "graceful_stop_reserve_seconds must satisfy "
            "0 < graceful_stop_reserve_seconds < timeout_seconds; "
            f"got {graceful_stop_reserve_seconds!r} and {timeout_seconds!r}."
        )
        raise ValueError(msg)


class SolverStopController:
    """
    Control graceful stopping and hard-deadline escalation for one owned solver.

    Parameters
    ----------
    process : OwnedSolverProcess
        COMSOL process started in its own session, whose process group is its PID.
    active_work_directory : Path | str
        Exact prepared work directory owned by the active solver.
    timeout_seconds : float
        Hard solver deadline measured from controller construction.
    graceful_stop_reserve_seconds : float
        Reserved controlled-stop interval before the hard deadline.
    monotonic_clock : MonotonicClock, optional
        Monotonic clock for deadline control.
    wait_process : WaitProcess, optional
        Bounded process wait operation.
    signal_process_group : SignalProcessGroup, optional
        Owned process-group signaling operation.
    timestamp_clock : TimestampClock, optional
        UTC evidence timestamp source.
    poll_interval_seconds : float, optional
        Maximum regular wait interval.
    escalation_wait_seconds : float, optional
        Bounded wait between Cancel, TERM, and KILL escalation steps.
    stall_rule : StallRule | None, optional
        Graceful stop for a solver whose simulated time stalls; ``None`` disables it.

    """

    def __init__(
        self,
        process: OwnedSolverProcess,
        active_work_directory: Path | str,
        *,
        timeout_seconds: float,
        graceful_stop_reserve_seconds: float,
        monotonic_clock: MonotonicClock,
        wait_process: WaitProcess = _default_wait,
        signal_process_group: SignalProcessGroup = _default_signal_process_group,
        timestamp_clock: TimestampClock = _utc_timestamp,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        escalation_wait_seconds: float = DEFAULT_ESCALATION_WAIT_SECONDS,
        stall_rule: StallRule | None = None,
    ) -> None:
        """Initialize one controller for a single owned solver process group."""
        validate_stop_timing(
            timeout_seconds=timeout_seconds,
            graceful_stop_reserve_seconds=graceful_stop_reserve_seconds,
        )
        if process.pid <= 0:
            msg = f"Owned solver process PID must be positive, got {process.pid!r}."
            raise ValueError(msg)
        if poll_interval_seconds <= 0.0 or escalation_wait_seconds <= 0.0:
            msg = "poll_interval_seconds and escalation_wait_seconds must be positive."
            raise ValueError(msg)
        self._process = process
        self._status_path = Path(active_work_directory) / STOP_STATUS_FILENAME
        self._evidence_path = Path(active_work_directory) / "runtime" / STOP_EVIDENCE_FILENAME
        self._monotonic_clock = monotonic_clock
        self._wait_process = wait_process
        self._signal_process_group = signal_process_group
        self._timestamp_clock = timestamp_clock
        self._poll_interval_seconds = poll_interval_seconds
        self._escalation_wait_seconds = escalation_wait_seconds
        self._started_at = monotonic_clock()
        self._graceful_deadline = self._started_at + timeout_seconds - graceful_stop_reserve_seconds
        self._hard_deadline = self._started_at + timeout_seconds
        self._graceful_stop_reserve_seconds = graceful_stop_reserve_seconds
        self._reason: StopReason | None = None
        self._force_escalated = False
        self._stall_rule = stall_rule
        self._minimum_reached_after: float | None = None

    def request_graceful_stop(self, reason: StopReason) -> None:
        """Request a COMSOL controlled stop and persist its evidence, unless one is requested or COMSOL reports ``Done`` and only has to exit."""
        status = self._status_path.read_bytes().split() if self._status_path.is_file() else []
        if self._reason is not None or status[-1:] == [b"Done"]:
            return
        common.serialization.atomic_write_text(self._status_path, STOP_COMMAND)
        common.serialization.atomic_write_json(
            self._evidence_path,
            {
                "schema_kind": STOP_EVIDENCE_SCHEMA_KIND,
                "reason": reason,
                "requested_at": self._timestamp_clock(),
                "command": STOP_COMMAND.rstrip(),
            },
        )
        self._reason = reason

    def wait_for_exit(
        self,
        *,
        cancellation_requested: CancellationRequested,
        progress_callback: ProgressCallback = lambda: None,
    ) -> StopResult:
        """
        Wait through graceful stop and bounded hard-deadline escalation.

        Parameters
        ----------
        cancellation_requested : CancellationRequested
            Callback that reports cooperative cancellation for this owned case.
        progress_callback : ProgressCallback, optional
            Best-effort observation callback invoked after bounded wait intervals.

        Returns
        -------
        StopResult
            Final process status and the accepted stop-control outcome.

        """
        while True:
            completed = self._process.poll()
            if completed is not None:
                return self._result(completed, self._force_escalated)
            now = self._monotonic_clock()
            if cancellation_requested():
                self.request_graceful_stop("cancelled")
            elif now >= self._graceful_deadline:
                self.request_graceful_stop("timeout")
            elif self._stalled(now):
                self.request_graceful_stop("stalled")
                # A stalled solver gets the same orderly-stop reserve as a timed-out one, not the rest of its timeout.
                self._hard_deadline = min(self._hard_deadline, now + self._graceful_stop_reserve_seconds)
            if now >= self._hard_deadline:
                return self._force_stop()
            self._observe_minimum(now)
            next_deadline = self._hard_deadline if self._reason is not None or now >= self._graceful_deadline else self._graceful_deadline
            wait_seconds = min(self._poll_interval_seconds, max(0.0, next_deadline - now))
            try:
                completed = self._wait_process(self._process, wait_seconds)
            except subprocess.TimeoutExpired:
                progress_callback()
                continue
            return self._result(completed, self._force_escalated)

    def _observe_minimum(self, now: float) -> None:
        """Record when the stall rule's observation reader first reports the minimum; never affects stop control."""
        rule = self._stall_rule
        if rule is None or rule.observed_simulated_seconds is None or self._minimum_reached_after is not None:
            return
        try:
            simulated = rule.observed_simulated_seconds()
        except Exception:  # noqa: BLE001 -- calibration evidence must never change or abort stop control
            return
        if simulated is not None and simulated >= rule.minimum_simulated_seconds:
            self._minimum_reached_after = now - self._started_at

    def _stalled(self, now: float) -> bool:
        """Return whether the stall rule applies and the solver's simulated time is below its minimum."""
        rule = self._stall_rule
        if rule is None or self._reason is not None or now - self._started_at < rule.check_after_seconds:
            return False
        simulated = rule.simulated_seconds()
        return simulated is not None and simulated < rule.minimum_simulated_seconds

    def _result(self, exit_code: int, force_escalated: bool) -> StopResult:
        """Observe the minimum once more after the process exit and return the final outcome."""
        self._observe_minimum(self._monotonic_clock())
        return StopResult(exit_code, self._reason, self._reason is not None, force_escalated, self._minimum_reached_after)

    def _force_stop(self) -> StopResult:
        """Escalate the owned process group at the hard deadline; a stop without an earlier graceful request counts as a timeout."""
        if self._process.poll() is not None:
            return self._result(self._wait_process(self._process, 0.0), self._force_escalated)
        self._reason = self._reason or "timeout"
        common.serialization.atomic_write_text(self._status_path, CANCEL_COMMAND)
        self._force_escalated = True
        try:
            completed = self._wait_process(self._process, self._escalation_wait_seconds)
        except subprocess.TimeoutExpired:
            self._signal_owned_group(signal.SIGTERM)
        else:
            return self._result(completed, True)
        try:
            completed = self._wait_process(self._process, self._escalation_wait_seconds)
        except subprocess.TimeoutExpired:
            self._signal_owned_group(signal.SIGKILL)
            completed = self._wait_process(self._process, self._escalation_wait_seconds)
        return self._result(completed, True)

    def _signal_owned_group(self, value: signal.Signals) -> None:
        """Signal only the process group identified by the owned solver PID."""
        if self._process.poll() is not None:
            return
        try:
            self._signal_process_group(self._process.pid, value)
        except ProcessLookupError:
            return
