"""Classify temporary COMSOL licence capacity and record the licence wait of one case dispatch.

Responsibilities:
  - Recognize conservative floating-licence capacity signatures in captured logs
  - Persist and load the one licence-wait record of a dispatch

Design principles:
  - Licence exit codes never replace captured-text classification
  - A record is keyed by dispatch key, so several dispatches of one case stay distinct

This module does NOT:
  - Wait for a seat, launch COMSOL, or decide what a campaign does after an exhausted wait
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Final

from src import common
from src.generation.publication import generation_publication_campaign_evidence as campaign_evidence

if TYPE_CHECKING:
    from pathlib import Path

TEMPORARY_LICENSE_CAPACITY: Final = "temporary_license_capacity"
CHECKOUT_PAUSE_SECONDS: Final = 60.0  # Pause between two checkout attempts; a seat frees when another user's job ends.
# A launched COMSOL loads and meshes this long, also past the wait limit: the step limit (7 h solver, 1 h wait, 10 min margin) has room for it.
START_WINDOW_SECONDS: Final = 300.0
_FEATURE_PATTERN: Final = re.compile(
    r"Could\s+not\s+obtain\s+license\s+for\s+['\"](?P<feature>[^'\"\r\n]+)['\"]",
    flags=re.IGNORECASE,
)
_CAPACITY_PATTERN: Final = re.compile(
    r"(?:Licensed\s+number\s+of\s+users\s+already\s+reached|"
    r"License\s+error\s*:?\s*-4(?:\D|$)|"
    r"FlexNet\s+Licensing\s+error\s*:\s*-4)",
    flags=re.IGNORECASE,
)
_NON_CAPACITY_LICENSE_PATTERN: Final = re.compile(
    r"(?:invalid\s+license\s+file|fundamentally\s+not\s+licensed|"
    r"product\s+is\s+not\s+licensed|license\s+server\s+configuration)",
    flags=re.IGNORECASE,
)
_SOLVER_PROGRESS_PATTERN: Final = re.compile(
    r"(?:Time-Dependent Solver|Stationary Solver|Solution time|^\s*Step\s+Time(?:\s|$))",
    flags=re.IGNORECASE | re.MULTILINE,
)
_WAIT_SCHEMA_KIND: Final = "generation_license_wait"


class TemporaryLicenseCapacityError(RuntimeError):
    """Report that COMSOL obtained no licence seat: at its only checkout, or during the whole configured wait."""

    def __init__(
        self,
        message: str,
        *,
        work_directory: Path,
        command: tuple[str, ...],
        exit_code: int | None,
    ) -> None:
        """Initialize one classified temporary infrastructure failure."""
        super().__init__(message)
        self.work_directory = work_directory
        self.cwd = work_directory
        self.command = command
        self.exit_code = exit_code
        self.timed_out = False
        self.missing_or_invalid_artifacts: tuple[str, ...] = ()
        self.failure_stage = "solver"
        self.runtime_reason: str | None = None  # set to "solver_error" when no licence wait takes the error


def solver_progress_started(captured_text: str) -> bool:
    """Return whether bounded COMSOL evidence proves solver progress began."""
    return _SOLVER_PROGRESS_PATTERN.search(captured_text) is not None


def unavailable_license_feature(captured_text: str) -> str | None:
    """Return the licence feature without a free seat, or None unless the text shows strong floating-licence capacity evidence."""
    feature = _FEATURE_PATTERN.search(captured_text)
    if feature is None or _CAPACITY_PATTERN.search(captured_text) is None or _NON_CAPACITY_LICENSE_PATTERN.search(captured_text) is not None:
        return None
    return feature.group("feature").strip()


def _license_wait_path(
    campaign_run_id: str,
    batch_storage_name: str,
    case_id: str,
    dispatch_key: str,
    *,
    storage_root: Path | str | None,
) -> Path:
    """Return the licence-wait record of one case dispatch."""
    directory = common.paths.resolve_generation_license_case_directory(
        campaign_evidence.campaign_execution_directory(campaign_run_id, storage_root=storage_root),
        common.paths.generation_execution_key(batch_storage_name),
        case_id,
    )
    return directory / f"{dispatch_key}.json"


def record_license_wait(
    campaign_run_id: str,
    batch_storage_name: str,
    case_id: str,
    dispatch_key: str,
    *,
    waited_seconds: float,
    checkout_attempts: int,
    solver_started: bool,
    storage_root: Path | str | None,
) -> Path:
    """Record once how the licence wait of a dispatch ended: the solver started, or no seat came free in time."""
    path = _license_wait_path(campaign_run_id, batch_storage_name, case_id, dispatch_key, storage_root=storage_root)
    return common.serialization.atomic_write_json(
        path,
        {
            "schema_kind": _WAIT_SCHEMA_KIND,
            "dispatch_key": dispatch_key,
            "waited_seconds": waited_seconds,
            "checkout_attempts": checkout_attempts,
            "solver_started": solver_started,
        },
    )


def load_license_wait(
    campaign_run_id: str,
    batch_storage_name: str,
    case_id: str,
    dispatch_key: str,
    *,
    storage_root: Path | str | None,
) -> dict[str, Any] | None:
    """Return the licence-wait record of one dispatch, or None while its wait is open."""
    path = _license_wait_path(campaign_run_id, batch_storage_name, case_id, dispatch_key, storage_root=storage_root)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_kind") != _WAIT_SCHEMA_KIND or payload.get("dispatch_key") != dispatch_key:
        message = f"Licence-wait record has another schema or belongs to another dispatch: {path}"
        raise ValueError(message)
    return payload
