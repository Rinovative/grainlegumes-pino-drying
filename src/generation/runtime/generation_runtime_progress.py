"""Persist non-authoritative incremental COMSOL runtime progress for campaign cases.

Responsibilities:
  - Parse supported English COMSOL 6.4 stdout progress incrementally
  - Atomically persist one bounded operational progress receipt per campaign dispatch
  - Extract the complete transient time-stepping history of a finished solver log

Design principles:
  - Progress receipts never control solver, publication, or admission behavior; the batch runtime's stall stop reads the
    simulated time through the same parser
  - A receipt that does not name the requested dispatch reads as unavailable
  - Parser evidence reports only values explicitly emitted by COMSOL

This module does NOT:
  - Classify solver convergence, health, or failure
  - Modify campaign manifests, case data, or publication state
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src import common
from src.generation.publication import generation_publication_campaign_evidence as campaign_evidence

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

PROGRESS_HEARTBEAT_SECONDS: Final = 300.0
PROGRESS_STALE_AFTER_SECONDS: Final = 600.0
_OPTIONAL_KEYS: Final = (
    "parser_state",
    "comsol_section",
    "comsol_progress_percent",
    "step_index",
    "simulated_time_seconds",
    "step_size_seconds",
    "residual_evaluations",
    "jacobian_evaluations",
    "linear_solves",
    "order",
    "time_failures",
    "nonlinear_failures",
    "nonlinear_iteration",
    "last_solver_log_update_at",
    "license_window_seconds",
    "license_window_limit_seconds",
    "license_checkout_attempt_count",
    "last_license_result",
)
_TRANSIENT_COLUMNS: Final = (
    "Step",
    "Time",
    "Stepsize",
    "Res",
    "Jac",
    "Sol",
    "Order",
    "Tfail",
    "NLfail",
    "LinErr",
    "LinRes",
)
_OUTPUT_STEP_MARKER: Final = "out"
_STATIONARY_COLUMNS: Final = (
    "Iter",
    "SolEst",
    "ResEst",
    "Damping",
    "Stepsize",
    "#Res",
    "#Jac",
    "#Sol",
    "LinErr",
    "LinRes",
)
_PROGRESS_PATTERN: Final = re.compile(r"Current Progress:\s*([0-9]+)\s*%")
_INTEGER_PATTERN: Final = re.compile(r"[+-]?[0-9]+")


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC time."""
    return datetime.now(UTC)


def _timestamp(value: datetime) -> str:
    """Serialize one UTC timestamp with portable second precision."""
    return value.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _progress_receipt_path(run_id: str, dispatch_key: str, *, storage_root: Path | str | None) -> Path:
    """Return the progress receipt path of one dispatch in the Slurm directory of its campaign run."""
    execution_directory = campaign_evidence.campaign_execution_directory(run_id, storage_root=storage_root)
    return common.paths.resolve_generation_slurm_directory(execution_directory) / f"{dispatch_key}.json"


def _unavailable(reason: str) -> dict[str, Any]:
    """Return one explicit unavailable operational-progress view."""
    return {
        "availability": "unavailable",
        "reason": reason,
        "age_seconds": None,
        "stale": None,
    }


def _parse_integer(token: str) -> int | None:
    """Return one exact integer token."""
    return int(token) if _INTEGER_PATTERN.fullmatch(token) is not None else None


def _parse_float(token: str) -> float | None:
    """Return one finite floating-point token."""
    try:
        value = float(token)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


TRANSIENT_STEP_HISTORY_COLUMNS: Final = (
    "step",
    "time_s",
    "step_size_s",
    "residual_evaluations",
    "jacobian_evaluations",
    "linear_solves",
    "order",
    "time_failures",
    "nonlinear_failures",
    "linear_error",
    "linear_residual",
)


def _transient_row(tokens: list[str]) -> tuple[int | float, ...] | None:
    """Parse one complete numeric time-stepping row in COMSOL column order (times in seconds).

    COMSOL marks a step that stores an output time with ``out`` right after the step size; the marker carries no value.
    """
    if len(tokens) == len(_TRANSIENT_COLUMNS) + 1 and tokens[3] == _OUTPUT_STEP_MARKER:
        tokens = [*tokens[:3], *tokens[4:]]
    if len(tokens) != len(_TRANSIENT_COLUMNS):
        return None
    values = [_parse_float(token) if index in {1, 2, 9, 10} else _parse_integer(token) for index, token in enumerate(tokens)]
    if any(value is None for value in values):
        return None
    return tuple(value for value in values if value is not None)


def transient_step_history(lines: Iterable[str]) -> list[tuple[int | float, ...]]:
    """
    Return every complete transient time-stepping row of one solver log in log order.

    Parameters
    ----------
    lines : Iterable[str]
        Solver stdout lines, complete or partial.

    Returns
    -------
    list[tuple[int | float, ...]]
        Rows in ``TRANSIENT_STEP_HISTORY_COLUMNS`` order; COMSOL reports time and
        step size in seconds. Rows of other solver tables are ignored.

    """
    rows: list[tuple[int | float, ...]] = []
    table: str | None = None
    for line in lines:
        tokens = line.split()
        if tuple(tokens) == _TRANSIENT_COLUMNS:
            table = "transient"
        elif tuple(tokens) == _STATIONARY_COLUMNS:
            table = "stationary"
        elif table == "transient" and (row := _transient_row(tokens)) is not None:
            rows.append(row)
    return rows


class ComsolProgressParser:
    """Incrementally parse complete supported English COMSOL stdout lines."""

    def __init__(self) -> None:
        """Initialize unavailable evidence with no active solver table."""
        self._state: dict[str, Any] = {"parser_state": "unavailable"}
        self._table: str | None = None

    @property
    def state(self) -> dict[str, Any]:
        """Return a defensive copy of parsed raw evidence."""
        return dict(self._state)

    def mark_log_update(self, updated_at: datetime) -> None:
        """Record when at least one complete solver-log line arrived."""
        self._state["last_solver_log_update_at"] = _timestamp(updated_at)

    def _consume_transient_row(self, tokens: list[str]) -> None:
        """Consume one complete supported time-stepping row when numeric."""
        row = _transient_row(tokens)
        if row is None:
            return
        self._state.update(
            {
                "parser_state": "available",
                "comsol_section": "transient_drying",
                "step_index": row[0],
                "simulated_time_seconds": row[1],
                "step_size_seconds": row[2],
                "residual_evaluations": row[3],
                "jacobian_evaluations": row[4],
                "linear_solves": row[5],
                "order": row[6],
                "time_failures": row[7],
                "nonlinear_failures": row[8],
            }
        )

    def _consume_stationary_row(self, tokens: list[str]) -> None:
        """Consume one complete supported stationary nonlinear row when numeric."""
        if len(tokens) != len(_STATIONARY_COLUMNS):
            return
        iteration = _parse_integer(tokens[0])
        remaining = [_parse_float(token) for token in tokens[1:]]
        if iteration is None or any(value is None for value in remaining):
            return
        self._state.update(
            {
                "parser_state": "available",
                "comsol_section": "stationary_airflow",
                "nonlinear_iteration": iteration,
            }
        )

    def consume(self, lines: list[str]) -> dict[str, Any]:
        """Consume complete lines and return the updated raw evidence."""
        for line in lines:
            stripped = line.strip()
            progress = _PROGRESS_PATTERN.search(stripped)
            if progress is not None:
                self._state["parser_state"] = "available"
                self._state["comsol_progress_percent"] = int(progress.group(1))
            if "Stationary Solver" in stripped:
                self._state.update({"parser_state": "available", "comsol_section": "stationary_airflow"})
            if "Time-Dependent Solver" in stripped and "Transient Drying" in stripped:
                self._state.update({"parser_state": "available", "comsol_section": "transient_drying"})
            tokens = stripped.split()
            if tuple(tokens) == _TRANSIENT_COLUMNS:
                self._table = "transient"
                self._state.update({"parser_state": "available", "comsol_section": "transient_drying"})
                continue
            if tuple(tokens) == _STATIONARY_COLUMNS:
                self._table = "stationary"
                self._state.update({"parser_state": "available", "comsol_section": "stationary_airflow"})
                continue
            if self._table == "transient":
                self._consume_transient_row(tokens)
            elif self._table == "stationary":
                self._consume_stationary_row(tokens)
        return self.state


class RuntimeProgressReporter:
    """Observe one solver stdout file and persist operational evidence."""

    def __init__(self, run_id: str, dispatch_key: str, *, storage_root: Path | str | None = None) -> None:
        """Initialize the reporter of one dispatch without writing a receipt."""
        self._dispatch_key = dispatch_key
        self._path = _progress_receipt_path(run_id, dispatch_key, storage_root=storage_root)
        self._stdout_path: Path | None = None
        self._offset = 0
        self._trailing = b""
        self._parser = ComsolProgressParser()
        self._started_at = _utc_now()
        self._last_write_at: datetime | None = None
        self._last_signature: str | None = None
        self._license_acquisition: dict[str, Any] = {
            "license_window_seconds": None,
            "license_window_limit_seconds": None,
            "license_checkout_attempt_count": None,
            "last_license_result": None,
        }

    def reset_stdout(self, path: Path | str) -> None:
        """Start parsing at the beginning of the solver stdout file of a new launch."""
        self._stdout_path = Path(path)
        self._offset = 0
        self._trailing = b""
        self._parser = ComsolProgressParser()

    def _consume_stdout(self, now: datetime) -> None:
        """Read and parse only newly appended complete stdout lines."""
        if self._stdout_path is None:
            return
        with self._stdout_path.open("rb") as stream:
            stream.seek(self._offset)
            appended = stream.read()
        self._offset += len(appended)
        combined = self._trailing + appended
        complete, separator, trailing = combined.rpartition(b"\n")
        if not separator:
            self._trailing = combined
            return
        self._trailing = trailing
        lines = complete.decode("utf-8", errors="replace").splitlines()
        self._parser.consume(lines)
        if lines:
            self._parser.mark_log_update(now)

    def _payload(self, *, phase: str, terminal: bool, now: datetime) -> dict[str, Any]:
        """Return one complete persisted progress payload."""
        parsed = self._parser.state
        effective_phase = phase
        if phase == "starting_solver" and "comsol_section" in parsed:
            effective_phase = str(parsed["comsol_section"])
        payload: dict[str, Any] = {
            "dispatch_key": self._dispatch_key,
            "started_at": _timestamp(self._started_at),
            "updated_at": _timestamp(now),
            "elapsed_seconds": max(0.0, (now - self._started_at).total_seconds()),
            "phase": effective_phase,
            "terminal": terminal,
        }
        for key in _OPTIONAL_KEYS:
            payload[key] = self._license_acquisition.get(key, parsed.get(key))
        return payload

    def _write(self, payload: Mapping[str, Any], *, force: bool, now: datetime) -> bool:
        """Best-effort write meaningful changes or a bounded heartbeat."""
        meaningful = {
            key: value for key, value in payload.items() if key not in {"started_at", "updated_at", "elapsed_seconds", "last_solver_log_update_at"}
        }
        signature = common.serialization.canonical_json_sha256(meaningful)
        if (
            not force
            and signature == self._last_signature
            and self._last_write_at is not None
            and (now - self._last_write_at).total_seconds() < PROGRESS_HEARTBEAT_SECONDS
        ):
            return False
        try:
            common.serialization.atomic_write_json(self._path, payload)
        except Exception:  # noqa: BLE001 -- monitoring persistence cannot terminate a solver
            return False
        self._last_signature = signature
        self._last_write_at = now
        return True

    def update_license_acquisition(
        self,
        *,
        window_seconds: float,
        window_limit_seconds: float,
        checkout_attempt_count: int,
        last_result: str | None,
        force: bool = False,
    ) -> bool:
        """Persist one compact snapshot of the licence wait."""
        self._license_acquisition = {
            "license_window_seconds": window_seconds,
            "license_window_limit_seconds": window_limit_seconds,
            "license_checkout_attempt_count": checkout_attempt_count,
            "last_license_result": last_result,
        }
        return self.update(phase="acquiring_comsol_license", force=force)

    def update(self, *, phase: str, terminal: bool = False, force: bool = False) -> bool:
        """Consume appended stdout and best-effort persist current progress."""
        now = _utc_now()
        try:
            self._consume_stdout(now)
            payload = self._payload(phase=phase, terminal=terminal, now=now)
        except Exception:  # noqa: BLE001 -- monitoring parsing cannot terminate a solver
            return False
        return self._write(payload, force=force or terminal, now=now)


def load_runtime_progress(
    run_id: str,
    dispatch_key: str,
    *,
    storage_root: Path | str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """
    Load the progress receipt of one dispatch; a missing, unreadable or foreign receipt becomes an unavailable view.

    Parameters
    ----------
    run_id : str
        Exact campaign-run identifier.
    dispatch_key : str
        Exact ``<allocation>-<submission_index>`` dispatch key.
    storage_root : Path | str | None, optional
        Generation storage root.
    now : datetime | None, optional
        UTC clock override for deterministic freshness inspection.

    Returns
    -------
    dict[str, Any]
        Available progress with age/staleness or an explicit unavailable view.

    """
    try:
        payload = json.loads(_progress_receipt_path(run_id, dispatch_key, storage_root=storage_root).read_text(encoding="utf-8"))
        if payload["dispatch_key"] != dispatch_key:
            return _unavailable("foreign_dispatch")
        age = max(0.0, ((now or _utc_now()) - datetime.fromisoformat(payload["updated_at"])).total_seconds())
    except FileNotFoundError:
        return _unavailable("not_reported")
    except (OSError, KeyError, TypeError, ValueError):
        return _unavailable("invalid_or_unavailable")
    return {
        **payload,
        "availability": "available",
        "reason": None,
        "age_seconds": age,
        "stale": age > PROGRESS_STALE_AFTER_SECONDS,
    }
