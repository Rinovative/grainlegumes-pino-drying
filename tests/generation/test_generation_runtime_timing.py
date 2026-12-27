"""Verify terminal timing evidence loading without runtime-text parsing.

Responsibilities:
  - Check terminal timing admission and source ownership
  - Check the validated stall-progress record and its explicit availability states
  - Check that a status with an unreached target is admitted only when its last stored state is the horizon tick,
    whatever its reported t_stop_exact (transient_early_end)
  - Check that a status at or below the wet-fraction limit must be reached, while a reached one may end above it (rewetted)

Design principles:
  - Physical time and runtime evidence remain distinct; components that Generation does not persist stay unavailable

This module does NOT:
  - Parse runtime log text or invent missing timing measurements
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.generation.publication import generation_publication_storage as storage_service
from src.generation.runtime import generation_runtime_comsol_timing as comsol_timing
from src.generation.runtime import generation_runtime_timing as timing

if TYPE_CHECKING:
    from pathlib import Path

# The sidecar's unreached case ends at this test-owned horizon, so it is right-censored.
_TIME = {"start": 0.0, "stop": 96.0, "interval": 1.0}
_TOLERANCE = float(storage_service.time_classification_tolerance(_TIME))
_NOT_PERSISTED = object()


def _write_sidecars(directory: Path, *, stall_progress: Any = _NOT_PERSISTED) -> None:
    timing_payload = {
        "schema_kind": "simulation_case_timing_v2",
        "batch_id": "batch-1",
        "case_id": "case_0001",
        "case_input_id": "b" * 64,
        "simulation_case_id": "c" * 64,
        "simulation_profile": "transient_drying",
        "git_commit": "a" * 40,
        "exit_code": 0,
        "timed_out": False,
        "runtime_s": 12.0,
        "comsol_process_seconds": 12.0,
        "export_conversion_seconds": 3.0,
        "complete_execution_s": 16.0,
        "license_wait_seconds": 2.0,
        "hostname": "solver-node",
        "requested_cores": 8,
    }
    if stall_progress is not _NOT_PERSISTED:
        timing_payload["stall_progress"] = stall_progress
    solver_timing = comsol_timing.parse_comsol_batch_log_text(
        (
            "<---- Stationary Solver 1 in Stationary Airflow/Stationary Airflow Solution (sol1) -\n"
            "Solution time: 3 s.\n"
            "----- Stationary Solver 1 in Stationary Airflow/Stationary Airflow Solution (sol1) >\n"
            "<---- Time-Dependent Solver 1 in Transient Drying/Transient Drying Solution (sol2) -\n"
            "Solution time: 4 s.\n"
            "----- Time-Dependent Solver 1 in Transient Drying/Transient Drying Solution (sol2) >"
        ),
        simulation_profile="transient_drying",
    )
    timing_payload.update(solver_timing.timing_fields())
    status_payload = {
        "schema_kind": "simulation_case_status",
        "solver_success": True,
        "target_reached": False,
        "hit_t_max": True,
        "t_stop_exact": 96.0,
        "t_last_regular": 96.0,
        "has_exact_stop_state": False,
        "exact_stop_state_time": None,
        "f_wet_dm_final": 0.07,
        "runtime_s": 12.0,
        "units": {"runtime_s": "s", "t_stop_exact": "h", "t_last_regular": "h", "exact_stop_state_time": "h", "f_wet_dm_final": "1"},
        "contains_nan_or_inf": False,
        "field_shape_valid": True,
        "case_state": "successful",
        "stages": {"solver": "succeeded", "exports": "succeeded", "conversion": "succeeded", "publication": "succeeded"},
    }
    evidence = directory / "evidence"
    evidence.mkdir()
    (evidence / "timing.json").write_text(json.dumps(timing_payload), encoding="utf-8")
    (evidence / "status.json").write_text(json.dumps(status_payload), encoding="utf-8")


def _edit(directory: Path, name: str, **values: Any) -> None:
    """Overwrite fields of one sidecar."""
    path = directory / "evidence" / name
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **values}), encoding="utf-8")


def _load(directory: Path) -> timing.CaseTimingEvidence:
    """Load the timing of case_0001 of batch-1, whose processed artifacts are the sidecars."""

    def artifact(stage: str, relative_path: str) -> Any:
        assert stage == "processed"
        path = directory / relative_path
        return SimpleNamespace(path=path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    case = SimpleNamespace(
        case_id="case_0001",
        case_input_id="b" * 64,
        simulation_case_id="c" * 64,
        artifact=artifact,
    )
    batch = SimpleNamespace(
        simulation_profile="transient_drying",
        batch_id="batch-1",
        git_commit="a" * 40,
        case=lambda _case_id: case,
        scientific_config_payload=lambda: {"scientific_fixed_values": {"f_wet_dm_max": 0.05}, "time": _TIME},
    )
    return timing.load_case_timing(cast("Any", case), batch=cast("Any", batch))


def test_load_case_timing_separates_physical_and_runtime_evidence(tmp_path: Path) -> None:
    _write_sidecars(tmp_path)
    result = _load(tmp_path)
    assert (result.batch_id, result.git_commit) == ("batch-1", "a" * 40)
    assert (result.physical_duration_hours, result.target_reached, result.right_censored) == (96.0, False, True)
    assert (result.final_wet_fraction, result.target_wet_fraction_limit) == (0.07, 0.05)
    assert (result.comsol_process_seconds, result.export_conversion_seconds, result.complete_execution_seconds) == (12.0, 3.0, 16.0)
    assert (result.stationary_airflow_solver_seconds, result.transient_drying_solver_seconds) == (3.0, 4.0)
    assert result.scientific_solver_seconds == 7.0
    assert (result.solver_hostname, result.solver_requested_cores) == ("solver-node", 8)
    availability = result.as_dict()["component_timing_availability"]
    assert (availability["scientific_solver_seconds"], availability["queue_wait_seconds"]) == ("available", "unavailable_not_persisted")


@pytest.mark.parametrize(("wet", "reached"), [(0.04, False), (0.07, True)], ids=["unreached_at_the_limit", "reached_and_rewetted"])
def test_load_case_timing_requires_reached_at_the_limit_and_admits_a_rewetted_case(tmp_path: Path, wet: float, reached: bool) -> None:
    """Reached is the first crossing of the stored series: a horizon end at 0.04 must be reached, one at 0.07 may be (wet again)."""
    _write_sidecars(tmp_path)
    _edit(tmp_path, "status.json", f_wet_dm_final=wet, target_reached=reached)
    if reached:
        result = _load(tmp_path)
        assert (result.target_reached, result.right_censored, result.final_wet_fraction) == (True, False, wet)
        return
    with pytest.raises(ValueError, match="target_reached disagrees"):
        _load(tmp_path)


@pytest.mark.parametrize(
    ("reported", "last_regular", "exact_stop", "wet", "reached", "admitted"),
    [
        (50.0, 50.0, None, 0.04, True, True),
        (50.0, 50.0, None, 0.07, False, False),
        (50.0, 50.0, None, 0.07, True, False),
        (96.0 - _TOLERANCE, 95.0, 96.0 - 2.0 * _TOLERANCE, 0.07, False, False),
    ],
    ids=["reached_early", "unreached_early", "reached_but_wet_again_early", "unreached_exact_stop_reported_at_the_horizon"],
)
def test_load_case_timing_admits_an_early_stop_only_when_the_target_is_reached(
    tmp_path: Path, reported: float, last_regular: float, exact_stop: float | None, wet: float, reached: bool, admitted: bool
) -> None:
    """The stored states decide the horizon: an exact stop two tolerances before it fails though t_stop_exact lies within one.

    A reached case that is wet again ends early only at or below the limit, as the producer's status decides.
    """
    _write_sidecars(tmp_path)
    _edit(
        tmp_path,
        "status.json",
        t_stop_exact=reported,
        t_last_regular=last_regular,
        has_exact_stop_state=exact_stop is not None,
        exact_stop_state_time=exact_stop,
        f_wet_dm_final=wet,
        target_reached=reached,
        hit_t_max=False,
    )
    if admitted:
        result = _load(tmp_path)
        assert (result.target_reached, result.right_censored) == (True, False)
        return
    with pytest.raises(storage_service.TransientEarlyEndError, match="transient_early_end") as refusal:
        _load(tmp_path)
    assert refusal.value.evidence == {"t_final_h": last_regular if exact_stop is None else exact_stop, "horizon_h": 96.0}


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("timing.json", "batch_id", "replacement-batch"),
        ("timing.json", "complete_execution_s", float("nan")),
        ("status.json", "runtime_s", 13.0),
        ("status.json", "schema_kind", "other"),
        ("status.json", "has_exact_stop_state", True),
        ("status.json", "hit_t_max", False),
    ],
)
def test_load_case_timing_rejects_foreign_contradictory_and_nonfinite_evidence(tmp_path: Path, name: str, field: str, value: Any) -> None:
    _write_sidecars(tmp_path)
    _edit(tmp_path, name, **{field: value})
    with pytest.raises((TypeError, ValueError)):
        _load(tmp_path)


@pytest.mark.parametrize(
    ("stall_progress", "expected", "availability"),
    [
        ({"minimum_simulated_seconds": 3600.0, "reached_after_seconds": 412.5}, (3600.0, 412.5), "available"),
        ({"minimum_simulated_seconds": 3600.0, "reached_after_seconds": None}, (3600.0, None), "unavailable_missing"),
        (None, (None, None), "unavailable_not_applicable"),
        (_NOT_PERSISTED, (None, None), "unavailable_not_persisted"),
    ],
)
def test_load_case_timing_exposes_the_stall_progress_with_explicit_availability(
    tmp_path: Path, stall_progress: Any, expected: tuple[float | None, float | None], availability: str
) -> None:
    _write_sidecars(tmp_path, stall_progress=stall_progress)
    payload = _load(tmp_path).as_dict()
    assert (payload["stall_minimum_simulated_seconds"], payload["stall_minimum_reached_after_seconds"]) == expected
    assert payload["component_timing_availability"]["stall_progress"] == availability


@pytest.mark.parametrize(
    "stall_progress",
    [
        {"minimum_simulated_seconds": 3600.0},
        {"minimum_simulated_seconds": 0.0, "reached_after_seconds": None},
        {"minimum_simulated_seconds": 3600.0, "reached_after_seconds": -1.0},
    ],
)
def test_load_case_timing_rejects_malformed_stall_progress(tmp_path: Path, stall_progress: Any) -> None:
    _write_sidecars(tmp_path, stall_progress=stall_progress)
    with pytest.raises((TypeError, ValueError), match="stall_progress"):
        _load(tmp_path)
