"""Report the operational progress of Evaluation artifact workflows on the console.

Responsibilities:
  - Accumulate non-overlapping stage durations, completed cases and forward timing
  - Report one line per finished phase, a heartbeat at most once per minute, device and process-memory evidence

Design principles:
  - Operational telemetry is printed only and never enters an artifact
  - Missing memory observations remain unavailable rather than fabricated
  - A phase prints when it finishes, never when it starts

This module does NOT:
  - Change predictions, metrics, Dataset membership or numerical payloads
  - Generate artifacts or publish scientific completion markers
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Final

import torch

from src import common
from src.experiments import experiments_console as console

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

_KIBIBYTE: Final = 1024
_GIBIBYTE: Final = 1024**3
_MINIMUM_ETA_CASES: Final = 2
_HEARTBEAT_SECONDS: Final = 60.0
_SPLIT_LABELS: Final = {
    "id": "ID test set",
    "eval": "ID test set",
    "material_ood": "material-OOD set",
    "parameter_ood": "parameter-OOD set",
    "validation": "validation set",
}
_PHASES: Final = frozenset(
    {
        "preflight",
        "model_setup",
        "inference",
        "metrics",
        "serialization",
        "finalization",
        "validation",
        "publication",
    }
)


@dataclass(slots=True)
class ArtifactPerformanceRecorder:
    """Accumulate non-overlapping wall-clock stages."""

    _started: float = field(default_factory=perf_counter, init=False, repr=False)
    _stage_seconds: dict[str, float] = field(default_factory=dict, init=False, repr=False)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Add the duration of one block to its stage."""
        started = perf_counter()
        try:
            yield
        finally:
            self._stage_seconds[name] = self._stage_seconds.get(name, 0.0) + perf_counter() - started

    @property
    def elapsed_seconds(self) -> float:
        """Return total recorder wall time so far."""
        return perf_counter() - self._started

    @property
    def stage_seconds(self) -> Mapping[str, float]:
        """Return a read-only copy of accumulated major-phase durations."""
        return dict(self._stage_seconds)


def _peak_process_rss_bytes() -> int | None:
    """Return process peak RSS using platform-aware Unix resource units."""
    try:
        from resource import RUSAGE_SELF, getrusage  # noqa: PLC0415
    except ImportError:
        return None
    value = int(getrusage(RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * _KIBIBYTE


def current_process_rss_bytes() -> int | None:
    """Return current Linux RSS with a platform-aware Unix peak fallback."""
    statm = Path("/proc/self/statm")
    try:
        fields = statm.read_text(encoding="ascii").split()
        resident_pages = int(fields[1])
        return resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
    except (IndexError, OSError, ValueError):
        return _peak_process_rss_bytes()


def split_label(split: str) -> str:
    """Return the reader-facing name of a saved artifact split role."""
    return _SPLIT_LABELS[split]


@dataclass(slots=True)
class ArtifactProgressReporter:
    """Emit one line per finished phase, a rate-limited heartbeat, and one completion line."""

    task: str
    run: str
    stage_label: str
    checkpoint_label: str
    device: torch.device
    dtype: str
    total_cases: int
    split: str
    output_root: Path
    recorder: ArtifactPerformanceRecorder = field(default_factory=ArtifactPerformanceRecorder, init=False)
    _completed_cases: int = field(default=0, init=False, repr=False)
    _forward_calls: int = field(default=0, init=False, repr=False)
    _last_case: str | None = field(default=None, init=False, repr=False)
    _current_phase: str | None = field(default=None, init=False, repr=False)
    _failed_reported: bool = field(default=False, init=False, repr=False)
    _model_forward_seconds: float = field(default=0.0, init=False, repr=False)
    _timed_forward_calls: int = field(default=0, init=False, repr=False)
    _started_work_phases: set[str] = field(default_factory=set, init=False, repr=False)
    _completed_work_phases: set[str] = field(default_factory=set, init=False, repr=False)
    _last_output: float = field(default_factory=perf_counter, init=False, repr=False)
    _device_label: str = field(default="", init=False, repr=False)

    def _print(self, text: str, *, to_stderr: bool = False) -> None:
        """Print and flush one line, restarting the heartbeat interval."""
        print(text, file=sys.stderr if to_stderr else sys.stdout, flush=True)
        self._last_output = perf_counter()

    def startup(self) -> None:
        """Print one bounded startup line without exact manifests."""
        self._print(
            f"artifacts {self.run} | {self.task} {self.stage_label} ({self.checkpoint_label}) | {self.device} {self.dtype}"
            f" | {self.total_cases} cases | {split_label(self.split)} | out {console.display_path(self.output_root)}"
        )

    def _phase_done(self, name: str, elapsed: float, detail: str = "") -> None:
        """Print the one line of a finished phase."""
        suffix = f"  {self._device_label}" if name == "model_setup" and self._device_label else detail
        self._print(f"  {name:<13} {elapsed:6.1f} s   total {self.recorder.elapsed_seconds:.1f} s{suffix}")

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Print one line when a major phase finishes and preserve exact failures."""
        if name not in _PHASES:
            message = f"Unknown artifact phase {name!r}."
            raise ValueError(message)
        self._current_phase = name
        started = perf_counter()
        try:
            with self.recorder.stage(name):
                yield
        except BaseException:
            self.failure()
            raise
        else:
            self._phase_done(name, perf_counter() - started)
        finally:
            self._current_phase = None

    @contextmanager
    def work_phase(self, name: str) -> Iterator[None]:
        """Accumulate one interleaved case-pipeline phase; it prints once when finished."""
        if name not in _PHASES:
            message = f"Unknown artifact phase {name!r}."
            raise ValueError(message)
        self._started_work_phases.add(name)
        self._current_phase = name
        try:
            with self.recorder.stage(name):
                yield
        except BaseException:
            self.failure()
            raise
        finally:
            self._current_phase = None

    def finish_work_phase(self, name: str) -> None:
        """Report one accumulated interleaved phase exactly once."""
        if name not in self._started_work_phases or name in self._completed_work_phases:
            message = f"Artifact phase {name!r} was not started or was already completed."
            raise RuntimeError(message)
        elapsed = float(self.recorder.stage_seconds.get(name, 0.0))
        detail = f"  {self._completed_cases} cases, {self._forward_calls} forwards" if name == "inference" else ""
        self._phase_done(name, elapsed, detail)
        self._completed_work_phases.add(name)

    def device_summary(
        self,
        *,
        model_device: torch.device,
        scaler_device: torch.device,
    ) -> None:
        """Remember the PyTorch-owned device label that the model_setup line shows."""
        gpu_name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" and torch.cuda.is_available() else "CPU"
        mismatch = f" (model {model_device}, scaler {scaler_device})" if {model_device, scaler_device} != {self.device} else ""
        self._device_label = f"{gpu_name}{mismatch}"

    def case_started(
        self,
        *,
        case_id: str,
        material: str,
        rollout_steps: int,
    ) -> None:
        """Remember the running case for the failure line."""
        self._last_case = f"{case_id} ({material}, {rollout_steps} rollout steps)"

    def case_completed(
        self,
        *,
        case_id: str,
        material: str,
        forward_calls: int,
        timed_forward_calls: int,
        model_forward_seconds: float,
    ) -> None:
        """Record one case and print a heartbeat only when the last line is older than a minute."""
        self._completed_cases += 1
        self._last_case = case_id
        self._forward_calls += forward_calls
        self._timed_forward_calls += timed_forward_calls
        self._model_forward_seconds += model_forward_seconds
        if self._completed_cases == self.total_cases or perf_counter() - self._last_output < _HEARTBEAT_SECONDS:
            return
        elapsed = self.recorder.elapsed_seconds
        rate = self._cases_per_minute(elapsed)
        percent = round(100.0 * self._completed_cases / self.total_cases)
        parts = [
            f"  progress {self._completed_cases}/{self.total_cases} cases ({percent}%)",
            material,
            f"{rate:.2f} cases/min",
            f"elapsed {common.console.format_duration(elapsed)}",
        ]
        if self._completed_cases >= _MINIMUM_ETA_CASES and rate > 0.0:
            remaining = self.total_cases - self._completed_cases
            parts.append(f"eta {common.console.format_duration(60.0 * remaining / rate)}")
        parts.append(self._memory_text())
        self._print(" | ".join(parts))

    def case_reused(
        self,
        *,
        case_id: str,
        material: str,
    ) -> None:
        """Count one strictly admitted staged case without model operations."""
        self.case_completed(
            case_id=case_id,
            material=material,
            forward_calls=0,
            timed_forward_calls=0,
            model_forward_seconds=0.0,
        )

    def _cases_per_minute(self, elapsed: float) -> float:
        """Return the completed cases per minute of ``elapsed`` seconds."""
        return self._completed_cases / (elapsed / 60.0) if elapsed > 0.0 else 0.0

    def done(self) -> None:
        """Print the one-line success summary."""
        rss_peak = _peak_process_rss_bytes()
        peaks = [f"RSS peak {'unavailable' if rss_peak is None else f'{rss_peak / _GIBIBYTE:.2f} GiB'}"]
        if self.device.type == "cuda" and torch.cuda.is_available():
            peaks.insert(0, f"GPU peak {torch.cuda.max_memory_allocated(self.device) / _GIBIBYTE:.2f} GiB")
        # A target admitted from a complete stage timed no forward call, so it shows no forward average.
        timed = self._timed_forward_calls
        forward_text = f" | forward avg {1000.0 * self._model_forward_seconds / timed:.2f} ms" if timed else ""
        total = self.recorder.elapsed_seconds
        self._print(
            f"artifacts done | {self._completed_cases} cases | total {common.console.format_duration(total)}"
            f" | {self._cases_per_minute(total):.2f} cases/min{forward_text} | {' | '.join(peaks)}"
            f" | out {console.display_path(self.output_root)}"
        )

    def failure(self, *, phase: str | None = None) -> None:
        """Print one phase-aware failure line to stderr without swallowing the exception."""
        if self._failed_reported:
            return
        last_case = "" if self._last_case is None else f" | last case {self._last_case}"
        self._print(
            f"artifacts FAILED in {phase or self._current_phase or 'unknown'} | {self._completed_cases}/{self.total_cases} cases done"
            f" | elapsed {common.console.format_duration(self.recorder.elapsed_seconds)}{last_case} | out {console.display_path(self.output_root)}",
            to_stderr=True,
        )
        self._failed_reported = True

    def _memory_text(self) -> str:
        """Return one compact CPU/CUDA memory suffix for progress lines."""
        rss_bytes = current_process_rss_bytes()
        rss_text = "unavailable" if rss_bytes is None else f"{rss_bytes / _GIBIBYTE:.2f} GiB"
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return f"CPU | RSS {rss_text}"
        allocated = torch.cuda.memory_allocated(self.device) / _GIBIBYTE
        reserved = torch.cuda.memory_reserved(self.device) / _GIBIBYTE
        peak = torch.cuda.max_memory_allocated(self.device) / _GIBIBYTE
        return f"GPU {allocated:.2f}/{reserved:.2f} GiB | peak {peak:.2f} GiB | RSS {rss_text}"
