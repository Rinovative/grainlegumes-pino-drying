"""Protect independent schedule-knot and output clocks.

Responsibilities:
  - Check unchanged case inputs, explicit horizon provenance, and Source publication under a separate output clock
  - Check that the authored 10 min ramp reaches the rendered COMSOL schedule CSV as one row per minute with the rejoin at exactly 600 s
  - Check refusals of knots that miss the output horizon, and that a steady campaign, which records neither clock, loads beside
    broken ones and refuses a horizon request before any time validation

Design principles:
  - The output clock (common.time) and the knot clock (common.schedule_time) are independent settings
  - A finer or shorter output grid leaves the sampled boundary schedule and its COMSOL table unchanged

This module does NOT:
  - Run licensed COMSOL or establish full-duration physical feasibility
"""

from __future__ import annotations

import copy
import csv
import io
import json
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
import yaml

from src import generation
from src.analysis.generation_inputs import generation_input_diagnostics as input_diagnostics
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cases import generation_cases_config as config_service
from src.generation.cases import generation_cases_schedule as schedule_service

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_GRID = {"nx": 9, "ny": 6}


def _edit_common(path: Path, change: Callable[[dict[str, Any]], object]) -> None:
    common_path = path.parent / "common.yaml"
    value = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    change(value)
    common_path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _coincident_clocks(common: dict[str, Any]) -> None:
    """Drop any separate schedule clock, so that common.time also owns the knots."""
    common.pop("schedule_time", None)
    common.pop("schedule_time_provenance", None)


def _separate_output_clock(path: Path, *, stop: float, interval: float) -> None:
    """Keep the authored hourly clock as schedule knots and author a separate output clock with a stop grid on it."""

    def separate(common: dict[str, Any]) -> None:
        common["schedule_time"] = copy.deepcopy(common["time"])
        common["schedule_time_provenance"] = copy.deepcopy(common["time_provenance"])
        common["time"] |= {"stop": stop, "interval": interval}
        # The loader admits only a stop grid that is a whole multiple of the output interval.
        common["scientific_fixed_values"]["t_stop_grid"]["value"] = max(1.0, interval)

    _edit_common(path, separate)


def test_a_shorter_and_finer_output_clock_keeps_the_schedule_and_every_case_input(generation_config_factory: Any, tmp_path: Path) -> None:
    """A 3 h output clock of 0.25 h beside hourly knots changes the recorded output grid and digests only.

    Ten authored ramp minutes resolve to 10 / 60 h, whose rendered CSV text reads back as the same float64 and converts to exactly 600 s.
    """
    path, _template = generation_config_factory(natural_count=1, grid_overrides=_GRID, startup_ramp_duration_h=10 / 60)
    _edit_common(path, _coincident_clocks)
    original = config_service.load_campaign_config(path).batches[0]
    _separate_output_clock(path, stop=3.0, interval=0.25)
    separate = config_service.load_campaign_config(path).batches[0]
    output_times = [0.25 * index for index in range(13)]
    assert "schedule_time" not in original.scientific_values
    assert original.scientific_values["time"] == separate.scientific_values["schedule_time"]
    assert separate.scientific_values["time"]["regular_times"] == output_times
    assert original.scientific_config_digest != separate.scientific_config_digest
    assert original.case_input_config_digest != separate.case_input_config_digest

    first = generation.cases.case.generate_case_input_bundle(original, 1, tmp_path / "original").case_payload
    bundle = generation.cases.case.generate_case_input_bundle(separate, 1, tmp_path / "separate")
    second = copy.deepcopy(bundle.case_payload)
    assert {name: first[name] for name in ("sampled_values", "input_files")} == {name: second[name] for name in ("sampled_values", "input_files")}
    handoffs = [payload["schedule_diagnostics"].pop("boundary_handoff") for payload in (first, second)]
    assert first["schedule_diagnostics"] == second["schedule_diagnostics"]
    policies = [handoff.pop("regular_output_time_policy") for handoff in handoffs]
    assert policies == [schedule_service.COINCIDENT_OUTPUT_TIME_POLICY, schedule_service.SEPARATE_OUTPUT_TIME_POLICY]
    assert handoffs[1].pop("regular_output_grid") == {"start_h": 0.0, "stop_h": 3.0, "interval_h": 0.25, "node_count": 13}
    assert handoffs[0] == handoffs[1]

    admitted = generation.cases.admission.admit_input_case(bundle.directory, source_id="separate-input", label="separate input")
    record = input_diagnostics.build_case_diagnostics(admitted)
    assert record.canonical_schedule is not None
    assert record.regular_output_schedule is not None
    assert record.canonical_schedule.shape[0] == 169
    np.testing.assert_array_equal(record.regular_output_schedule[:, 0], output_times)

    contract = bundle.case_payload["input_contract"]
    stored = generation.cases.case.read_case_inputs(bundle.directory, bundle.case_payload)
    text = generation.cases.case.render_input_files(stored, contract)[contract["schedule"]["filename"]].decode("utf-8")
    header, *rows = csv.reader(io.StringIO(text), delimiter=contract["schedule"]["delimiter"])
    assert header == ["t", "T_in_bc", "omega_in_bc"]
    times = [float(row[0]) for row in rows]
    np.testing.assert_allclose(times[:10], np.arange(10.0) / 60.0, atol=1.0e-15)
    assert times[10] * 3600.0 == 600.0
    assert times[11:] == [float(hour) for hour in range(1, 169)]


_CLOCK_DEFECTS = {
    "missing-provenance": lambda common: common.pop("schedule_time_provenance"),
    "knots-end-before-the-output": lambda common: common["schedule_time"].update(stop=2.0),
}


def test_a_steady_campaign_ignores_the_shared_clocks_and_refuses_only_a_horizon_request(generation_config_factory: Any) -> None:
    """Neither clock nor the ramp enters a steady campaign, so their defects leave it loadable; run.duration_hours is refused, an invalid one too."""
    path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=1, startup_ramp_duration_h=2.5)
    _separate_output_clock(path, stop=3.0, interval=0.5)
    for defect in _CLOCK_DEFECTS.values():
        _edit_common(path, defect)
    batch = config_service.load_campaign_config(path).batches[0]
    assert {"time", "schedule_time", "boundary_schedule"}.isdisjoint(batch.scientific_values)
    for duration in (4.0, 0.0):  # 0 h would fail time validation, which a steady campaign never reaches
        with pytest.raises(config_service.GenerationConfigError, match="supported only for transient_drying"):
            config_service.load_campaign_config(path, scientific_overrides={"duration_hours": duration})


@pytest.mark.parametrize("defect", list(_CLOCK_DEFECTS))
def test_a_transient_campaign_refuses_a_separate_schedule_clock_without_support(generation_config_factory: Any, defect: str) -> None:
    path, _template = generation_config_factory(natural_count=1)
    _separate_output_clock(path, stop=3.0, interval=0.5)
    _edit_common(path, _CLOCK_DEFECTS[defect])
    with pytest.raises(config_service.GenerationConfigError, match="schedule_time"):
        config_service.load_campaign_config(path)


def test_separate_output_clock_publishes_the_knot_table_and_its_own_grid(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 2 h output clock over hourly knots publishes the knot table; the 1.5 h ramp ends before the first output time and replaces the 1 h knot."""
    path, _template = generation_config_factory(executable=fake_comsol, natural_count=1, grid_overrides=_GRID, startup_ramp_duration_h=1.5)
    _separate_output_clock(path, stop=4.0, interval=2.0)
    campaign, storage = config_service.load_campaign_config(path), tmp_path / "storage"
    batch = campaign.batches[0]
    lifecycle.create_campaign(campaign, storage_root=storage)
    generation.cases.input_generation.generate_input_cases(batch, 1, storage_root=storage)
    monkeypatch.setenv("FAKE_COMSOL_TRANSIENT_TIME_MODE", "configured_horizon")
    monkeypatch.setenv("GENERATION_CAMPAIGN_RUN_ID", generation.campaign.campaign_run_id(campaign, git_commit="a" * 40))
    outcome = generation.runtime.run_case(batch, 1, cores_per_case=1, storage_root=storage, work_root=tmp_path / "work", scheduler_kind="local")
    assert outcome.status == "completed", outcome
    generation.runtime.validate_completed_case(batch, 1, storage_root=storage, validation_depth="routine")

    output_times = [0.0, 2.0, 4.0]
    with h5py.File(outcome.processed_directory / "case.h5", "r") as handle:
        scientific_dataset, schedule = handle["provenance/scientific_config_json"], handle["schedule/values"]
        assert isinstance(scientific_dataset, h5py.Dataset)
        assert isinstance(schedule, h5py.Dataset)
        scientific = json.loads(str(scientific_dataset.asstr()[()]))
        handoff = json.loads(str(schedule.attrs["boundary_handoff"]))
        assert set(json.loads(str(schedule.attrs["temporal_provenance"]))) == {"output_time", "schedule_time"}
        times = np.asarray(schedule)[:, 0]
        np.testing.assert_array_equal(np.asarray(handle["time"]), output_times)
    assert scientific["schedule_time"]["stop"] == 168.0
    assert handoff["regular_output_grid"] == {"start_h": 0.0, "stop_h": 4.0, "interval_h": 2.0, "node_count": 3}
    np.testing.assert_allclose(times[:90], np.arange(90.0) / 60.0, atol=1.0e-12)
    np.testing.assert_array_equal(times[90:], [1.5, *map(float, range(2, 169))])
    assert [row[0] for row in handoff["ramp_replaced_canonical_rows"]] == [1.0]
    knot_times = np.asarray(scientific["schedule_time"]["regular_times"])
    np.testing.assert_array_equal(schedule_service.regular_output_times(handoff, knot_times), output_times)
    handoff["regular_output_grid"]["stop_h"] = 5.0
    with pytest.raises(ValueError, match="stop at its last regular time"):
        schedule_service.regular_output_times(handoff, knot_times)
