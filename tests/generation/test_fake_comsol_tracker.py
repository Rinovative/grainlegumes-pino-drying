"""Check fake-COMSOL tracker cleanup at deterministic termination boundaries.

Responsibilities:
  - Deliver SIGTERM during registration, finalizer entry and decrement.
  - Assert complete, balanced tracker records after process termination.

Design principles:
  - Exercise the emitted fixture in a separate process with test-owned paths.
  - Select lifecycle boundaries through hooks on the persisted tracker write and the
    signal mask, not through timing or the fixture's source text.

This module does NOT:
  - Execute physical COMSOL solves or change production process control.
  - Replace the Generation concurrency and cancellation contracts.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

_TERMINATION_PROBE = """
import json
import os
import runpy
import signal
import sys

script, boundary = sys.argv[1:]
sys.argv = [script, '-batchlog', 'batch.log', '-batchlogout']

state = {'registered': False, 'fired': False}
persist_tracker = json.dump
set_signal_mask = signal.pthread_sigmask

def deliver_sigterm_once():
    if not state['fired']:
        state['fired'] = True
        os.kill(os.getpid(), signal.SIGTERM)

def persist_with_hook(tracker_state, stream, *args, **kwargs):
    # Hook the persisted tracker write: a decrement about to be written (cleanup)
    # and a registration just written (registration).
    if boundary == 'cleanup' and tracker_state['active'] == 0:
        deliver_sigterm_once()
    persist_tracker(tracker_state, stream, *args, **kwargs)
    if tracker_state['active'] == 1:
        state['registered'] = True
        if boundary == 'registration':
            deliver_sigterm_once()

def set_mask_with_hook(how, signals):
    # Hook the first mask taken after registration: the finalizer entry.
    if boundary == 'finalization' and state['registered'] and how == signal.SIG_BLOCK:
        deliver_sigterm_once()
    return set_signal_mask(how, signals)

json.dump = persist_with_hook
signal.pthread_sigmask = set_mask_with_hook
runpy.run_path(script, run_name='__main__')
"""


@pytest.mark.integration
@pytest.mark.parametrize("boundary", ["registration", "finalization", "cleanup"])
def test_fake_comsol_tracker_balances_termination(
    fake_comsol: Path,
    tmp_path: Path,
    boundary: str,
) -> None:
    """Keep the live counter and persisted JSON correct across SIGTERM."""
    tracker = tmp_path / "tracker.json"
    environment = {
        **os.environ,
        "FAKE_COMSOL_MODE": "license_capacity_delayed",
        "FAKE_COMSOL_TRACKER": str(tracker),
        "FAKE_COMSOL_EXPECT_STARTS": "1",
    }
    result = subprocess.run(  # noqa: S603 -- Execute only the test-owned fixture with the maintained interpreter.
        [sys.executable, "-c", _TERMINATION_PROBE, str(fake_comsol), boundary],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 143, result.stderr
    assert json.loads(tracker.read_text(encoding="utf-8")) == {
        "active": 0,
        "maximum": 1,
        "starts": 1,
    }
