"""Protect the work table that reads completed trainings from their persisted summaries.

Responsibilities:
  - Check one work row per run for a steady run and for drying runs
  - Check that each run reports its persisted end status, a diverged one included
  - Check that a value a summary does not record reads unavailable, never zero
  - Check that attempt evidence skips attempts without optimisation seconds and marks a computing attempt that lacks it

Design principles:
  - Synthetic summaries reuse the producers' own records: the budget state and the sampler's unit evidence

This module does NOT:
  - Train, write run directories or open evaluation artifacts
"""

from __future__ import annotations

from typing import Any

from src import learning
from src.analysis.evaluation.evaluation_plot import evaluation_plot_run_summary as run_summary
from src.datasets.runtime import dataset_runtime_units as units

_PRECISION = {"parameter_dtypes": ["complex64", "float32"], "autocast_dtype": None, "tf32_matmul": False, "tf32_cudnn": True, "cudnn_autotune": True}


def _session(
    memory_batch: int, *, gpu: str | None = None, elapsed: float | None = 10.0, train_seconds: float = 1.0, driver: str | None = "550.54.15"
) -> dict[str, Any]:
    """Return one runtime session as a run records it: device facts, driver, precision and the attempt entry (none for ``elapsed=None``)."""
    cuda = {} if gpu is None else {"cuda_index": 0, "cuda_device_name": gpu, "cuda_build_version": "12.1"}
    ended = elapsed is not None
    return {
        "memory_batch": memory_batch,
        "device_type": "cpu" if gpu is None else "cuda",
        **cuda,
        "cuda_driver_version": None if gpu is None else driver,
        "precision": _PRECISION if ended else None,
        "attempt": {
            "ended_at": "2026-11-11T00:00:00+00:00" if ended else None,
            "elapsed_seconds": elapsed,
            "train_seconds": train_seconds if ended else None,
        },
    }


def _summary(task: str, budget: learning.training.budget.TrainingBudget, sessions: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    """Return a completed summary with the fields the work table reads."""
    sampler = units.UnitSampler(unit_kind="case", cases=(0, 0, 1, 2), keys=None, units_per_update=2, memory_batch=1, seed=0)
    sampler.begin_epoch(0)
    sampler.advance(sampler.groups(2)[0])
    known = all(session["attempt"]["elapsed_seconds"] is not None for session in sessions)
    return {
        "task": task,
        "run_name": f"{task}-run",
        "model_kind": "fno",
        "model_parameter_counts": {"total": 12, "trainable": 10},
        "training_work": {"optimizer_steps": 4, "gradient_predictions": 30, "forward_transitions": 90, "units": budget.units},
        "training_units": learning.training.loop.unit_evidence(sampler),
        "terminal_budget": budget.state_dict(),
        "runtime_sessions": sessions,
        "elapsed_seconds": 25.0 if known else None,
        "attempted_train_seconds": budget.train_seconds + 0.5 if known else None,
        "duration_coverage": "complete" if known else "unknown_attempts",
        **extra,
    }


def _budget(unit: str, total: int, spends: tuple[tuple[int, int, float], ...]) -> learning.training.budget.TrainingBudget:
    """Return a training budget after committing groups of (units, supervised transitions, optimisation seconds)."""
    budget = learning.training.budget.TrainingBudget(unit=unit, total=total)  # type: ignore[arg-type]
    for group_units, transitions, seconds in spends:
        budget.record_group(units=group_units, supervised_transitions=transitions, train_seconds=seconds)
    return budget


def test_work_rows_of_a_steady_run_and_of_drying_runs() -> None:
    """Each run reads its seconds, runtime, work, units and budget in its own unit."""
    transitions = _budget("supervised_transitions", 11, ((2, 11, 10.5),))
    runs = {
        "steady": (_summary("steady_flow", _budget("units", 8, ((4, 4, 1.0), (4, 4, 1.5))), [_session(4), _session(8)]), 0.01),
        "drying": (_summary("transient_drying", transitions, [_session(4, gpu="GPU")]), 0.2),
        "unknown": (_summary("transient_drying", transitions, [_session(4, gpu="GPU", elapsed=None), _session(4, gpu="GPU")]), None),
    }

    table = run_summary.build_work_table(runs)

    steady, drying, unknown = (table.loc[label].to_dict() for label in runs)
    assert (steady["optimisation_seconds"], steady["seen_units"], steady["budget"]) == (2.5, 8, 8)
    assert (steady["supervised_transitions"], steady["forward_transitions"]) == (30, 90)
    assert (steady["device"], steady["driver"], steady["cuda_build"], steady["memory_batch"]) == ("cpu", "unavailable", "unavailable", "4; 8")
    assert steady["precision"] == "complex64+float32, autocast off, TF32 matmul/cuDNN off/on, cuDNN autotune on"
    assert (steady["unit_kind"], steady["train_units"], steady["train_cases"], steady["seen_cases"]) == ("case", 4, 3, 1)
    assert (steady["units_per_update"], steady["inference_seconds_per_case"], steady["trainable_parameters"]) == (2, 0.01, 10)
    assert (drying["budget"], drying["seen_units"]) == (11, 2)
    assert (drying["budget_unit"], drying["device"], drying["driver"], drying["cuda_build"]) == ("supervised_transitions", "GPU", "550.54.15", "12.1")
    assert (drying["optimisation_seconds"], drying["total_seconds"], drying["attempted_seconds"]) == (10.5, 25.0, 11.0)
    # An attempt that ended without its end entry leaves the totals unknown; no artifact timing leaves inference unknown.
    assert (unknown["total_seconds"], unknown["attempted_seconds"], unknown["time_coverage"]) == ("unavailable", "unavailable", "unknown_attempts")
    assert (unknown["inference_seconds_per_case"], unknown["budget"]) == ("unavailable", 11)
    assert unknown["precision"] == "unavailable; complex64+float32, autocast off, TF32 matmul/cuDNN off/on, cuDNN autotune on"


def test_a_run_reports_its_persisted_end_status() -> None:
    """A run that diverged at 30 % of its transitions reads diverged from its training outcome."""
    outcome = {"status": "diverged", "budget_progress": 0.3, "eligible_points": 1, "divergence": "non-finite loss"}
    budget = _budget("supervised_transitions", 10, ((2, 3, 3.0),))
    summary = _summary("transient_drying", budget, [_session(4, gpu="GPU")], training_outcome=outcome)

    assert run_summary.build_work_table({"run": (summary, None)}).loc["run", "status"] == "diverged"


def test_attempt_evidence_marks_a_computing_attempt_without_it_and_skips_an_attempt_that_computed_nothing() -> None:
    """A GPU attempt without its driver leaves the driver partly unavailable; an attempt of zero optimisation seconds adds nothing."""
    sessions = [_session(4, gpu="V100", train_seconds=0.0, driver=None), _session(4, gpu="GPU", driver=None), _session(4, gpu="GPU")]
    summary = _summary("transient_drying", _budget("supervised_transitions", 11, ((2, 11, 10.5),)), sessions)

    row = run_summary.build_work_table({"run": (summary, None)}).loc["run"].to_dict()

    assert (row["device"], row["driver"], row["cuda_build"]) == ("GPU", "unavailable; 550.54.15", "12.1")


def test_a_summary_without_work_evidence_reads_unavailable_never_zero() -> None:
    """A summary that records none of the work quantities yields a row of unavailable values."""
    row = run_summary.build_work_table({"bare": ({"task": "steady_flow"}, None)}).loc["bare"].to_dict()

    assert set(row.values()) == {"unavailable"}
