"""Protect independent schedule-knot and output clocks.

Responsibilities:
  - Check unchanged case inputs, explicit horizon provenance, and Source publication with coincident and separate clocks
  - Check that the authored 10 min ramp reaches the rendered COMSOL schedule CSV as a rejoin at exactly 600 s
  - Check refusals of knots that miss the output horizon and a ramp past the knots, and that a steady campaign, which
    records neither clock, loads beside them and refuses a horizon request before any time validation
  - Check that HDF5 admission refuses node, replaced-knot, rejoin, grid, inlet-row cell count, or clock-policy evidence
    that keeps both handoff copies equal but disagrees with the knots, the ramp, the grid, or the scientific clocks, and
    clock provenance that is not the resolved record with its source records
  - Check that HDF5 admission applies the shared physical boundary-schedule rule of input admission to the stored table
  - Check that HDF5 admission refuses a disabled ramp's handoff without one of its required ramp-policy fields as
    malformed evidence
  - Check that input-batch admission at both depths and routine processed admission refuse an intact startup record of
    the earlier startup contract, and that full-depth input-batch admission binds each startup to its stored inputs

Design principles:
  - The output clock (common.time) and the knot clock (common.schedule_time) are independent settings
  - A finer or shorter output grid leaves the sampled boundary schedule and its COMSOL table unchanged
  - A legacy or replaced startup record is resealed like an intact publication, so only the startup contract or the
    re-derived startup can refuse it

This module does NOT:
  - Run licensed COMSOL or establish full-duration physical feasibility
"""

from __future__ import annotations

import copy
import csv
import io
import json
import shutil
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
import yaml

from src import common, generation
from src.analysis.generation_inputs import generation_input_diagnostics as input_diagnostics
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cases import generation_cases_config as config_service
from src.generation.cases import generation_cases_schedule as schedule_service
from src.generation.runtime import generation_runtime_batch as runtime_batch

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_HOURLY_RAMP_NODES = [0.0, 0.5, *map(float, range(1, 169))]
_EARLIER_STARTUP_CONTRACT = "current inlet-row startup contract.*regenerate"


def _coincident_clocks(path: Path) -> None:
    """Drop any separate schedule_time so the test-owned common.time also owns the knots."""
    common_path = path.parent / "common.yaml"
    value = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    value.pop("schedule_time", None)
    value.pop("schedule_time_provenance", None)
    common_path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _separate_output_clock(path: Path, *, stop: float = 3.0, interval: float = 1.0) -> None:
    """Keep the authored hourly clock as schedule knots and author a separate output clock with a stop grid on it."""
    common_path = path.parent / "common.yaml"
    value = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    value["schedule_time"] = copy.deepcopy(value["time"])
    value["schedule_time_provenance"] = copy.deepcopy(value["time_provenance"])
    value["time"]["stop"] = stop
    value["time"]["interval"] = interval
    # The loader admits only a stop grid that is a whole multiple of the output interval.
    value["scientific_fixed_values"]["t_stop_grid"]["value"] = max(1.0, interval)
    common_path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def test_short_output_preserves_full_schedule_and_sampled_case_inputs(generation_config_factory: Any, tmp_path: Path) -> None:
    path, _template = generation_config_factory(simulation_profile="transient_drying", natural_count=1, grid_overrides={"nx": 9, "ny": 6})
    _coincident_clocks(path)
    original = config_service.load_campaign_config(path).batches[0]
    _separate_output_clock(path)
    bounded = config_service.load_campaign_config(path).batches[0]
    assert "schedule_time" not in original.scientific_values
    assert original.scientific_values["time"] == bounded.scientific_values["schedule_time"]
    assert bounded.scientific_values["time"]["regular_times"] == [0.0, 1.0, 2.0, 3.0]
    assert original.case_seed(1) == bounded.case_seed(1)
    assert original.scientific_config_digest != bounded.scientific_config_digest
    assert original.case_input_config_digest != bounded.case_input_config_digest
    original_case = generation.cases.case.generate_case_input_bundle(original, 1, tmp_path / "original")
    bounded_case = generation.cases.case.generate_case_input_bundle(bounded, 1, tmp_path / "bounded")
    assert original_case.case_payload["sampled_values"] == bounded_case.case_payload["sampled_values"]
    original_diagnostics = copy.deepcopy(original_case.case_payload["schedule_diagnostics"])
    bounded_diagnostics = copy.deepcopy(bounded_case.case_payload["schedule_diagnostics"])
    original_handoff = original_diagnostics.pop("boundary_handoff")
    bounded_handoff = bounded_diagnostics.pop("boundary_handoff")
    assert original_diagnostics == bounded_diagnostics
    assert bounded_handoff.pop("regular_output_grid") == {"start_h": 0.0, "stop_h": 3.0, "interval_h": 1.0, "node_count": 4}
    assert bounded_handoff.pop("regular_output_time_policy") == schedule_service.SEPARATE_OUTPUT_TIME_POLICY
    original_handoff.pop("regular_output_time_policy")
    assert original_handoff == bounded_handoff
    admitted = generation.cases.admission.admit_input_case(bounded_case.directory, source_id="bounded-input", label="bounded input")
    record = input_diagnostics.build_case_diagnostics(admitted)
    assert record.canonical_schedule is not None
    assert record.regular_output_schedule is not None
    assert record.canonical_schedule.shape[0] == 169
    np.testing.assert_array_equal(record.regular_output_schedule[:, 0], [0.0, 1.0, 2.0, 3.0])
    assert original_case.case_payload["input_files"] == bounded_case.case_payload["input_files"]


def test_quarter_hour_output_with_hourly_knots_keeps_the_case_inputs(generation_config_factory: Any, tmp_path: Path) -> None:
    """A 0.25 h output clock leaves the hourly knot table unchanged; the authored 10 min ramp reaches the COMSOL CSV as exactly 600 s.

    Ten authored minutes (the fixture writes ``duration_minutes: 10.0``) resolve to 10 / 60 h, whose rendered CSV text reads
    back as the same float64 and converts to exactly 600 s.
    """
    path, _template = generation_config_factory(
        simulation_profile="transient_drying", natural_count=1, grid_overrides={"nx": 9, "ny": 6}, startup_ramp_duration_h=10 / 60
    )
    original = config_service.load_campaign_config(path).batches[0]
    _separate_output_clock(path, stop=168.0, interval=0.25)
    quarter = config_service.load_campaign_config(path).batches[0]
    assert quarter.scientific_values["schedule_time"]["interval"] == 1.0
    assert quarter.scientific_values["time"]["regular_times"][:3] == [0.0, 0.25, 0.5]
    original_case = generation.cases.case.generate_case_input_bundle(original, 1, tmp_path / "original")
    quarter_case = generation.cases.case.generate_case_input_bundle(quarter, 1, tmp_path / "quarter")
    assert original_case.case_payload["input_files"] == quarter_case.case_payload["input_files"]
    handoff = quarter_case.case_payload["schedule_diagnostics"]["boundary_handoff"]
    assert handoff["regular_output_grid"] == {"start_h": 0.0, "stop_h": 168.0, "interval_h": 0.25, "node_count": 673}
    assert handoff["canonical_regular_grid"]["interval_h"] == 1.0
    admitted = generation.cases.admission.admit_input_case(quarter_case.directory, source_id="quarter-input", label="quarter input")
    assert admitted.schedule is not None
    np.testing.assert_array_equal(admitted.schedule[:, 0], [0.0, 10 / 60, *_HOURLY_RAMP_NODES[2:]])
    contract = quarter_case.case_payload["input_contract"]
    stored = generation.cases.case.read_case_inputs(quarter_case.directory, quarter_case.case_payload)
    schedule_csv = generation.cases.case.render_input_files(stored, contract)[contract["schedule"]["filename"]].decode("utf-8")
    rows = list(csv.reader(io.StringIO(schedule_csv), delimiter=contract["schedule"]["delimiter"]))
    assert rows[0] == ["t", "T_in_bc", "omega_in_bc"]
    assert float(rows[2][0]) * 3600.0 == 600.0  # the rejoin row follows the start row


_CLOCK_DEFECTS = ("missing_provenance", "insufficient_coverage", "ramp_past_knots")


def _break_separate_clocks(path: Path, defect: str) -> None:
    """Write a separate 0.5 h output clock, then one clock or ramp defect that a transient campaign refuses."""
    _separate_output_clock(path, interval=0.5)
    common_path = path.parent / "common.yaml"
    value = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    if defect == "missing_provenance":
        del value["schedule_time_provenance"]
    elif defect == "insufficient_coverage":
        value["schedule_time"]["stop"] = 2.0
    else:
        operations_path = path.parent / "operations.yaml"
        operations = yaml.safe_load(operations_path.read_text(encoding="utf-8"))
        operations["boundary_schedule"]["startup_ramp"]["duration_minutes"] = 60.0 * value["schedule_time"]["stop"]
        operations_path.write_text(yaml.safe_dump(operations, sort_keys=False), encoding="utf-8")
    common_path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def test_a_steady_campaign_ignores_the_shared_clocks_and_refuses_only_a_horizon_request(generation_config_factory: Any) -> None:
    """Load a steady campaign beside a shared separate schedule clock, and refuse run.duration_hours for it, an invalid one too."""
    path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=1)
    _separate_output_clock(path, interval=0.5)
    config_service.load_campaign_config(path, require_executable=False)
    for duration in (4.0, 0.0):  # 0 h would fail time validation, which a steady campaign never reaches
        with pytest.raises(config_service.GenerationConfigError, match="supported only for transient_drying"):
            config_service.load_campaign_config(path, require_executable=False, scientific_overrides={"duration_hours": duration})


@pytest.mark.parametrize("defect", _CLOCK_DEFECTS)
def test_separate_schedule_contract_rejects_ambiguous_or_insufficient_support(generation_config_factory: Any, defect: str) -> None:
    path, _template = generation_config_factory(simulation_profile="transient_drying", natural_count=1)
    _break_separate_clocks(path, defect)
    with pytest.raises(config_service.GenerationConfigError, match="schedule_time"):
        config_service.load_campaign_config(path)


@pytest.mark.parametrize("defect", _CLOCK_DEFECTS)
def test_a_steady_campaign_loads_beside_clocks_a_transient_campaign_refuses(generation_config_factory: Any, defect: str) -> None:
    """Neither clock nor the startup ramp enters a steady campaign, so their defects leave it loadable."""
    path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=1)
    _break_separate_clocks(path, defect)
    batch = config_service.load_campaign_config(path, require_executable=False).batches[0]
    assert {"time", "schedule_time", "boundary_schedule"}.isdisjoint(batch.scientific_values)


def _publish_case(
    generation_config_factory: Any,
    fake_comsol: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    ramp_h: float,
    output_clock: tuple[float, float] | None,
    ramp_enabled: bool = True,
) -> Path:
    """Publish one fake-COMSOL case over hourly knots; ``output_clock`` (stop, interval) authors a separate output clock, None coincident clocks."""
    path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        executable=fake_comsol,
        natural_count=1,
        grid_overrides={"nx": 9, "ny": 6},
        startup_ramp_enabled=ramp_enabled,
        startup_ramp_duration_h=ramp_h,
    )
    if output_clock is None:
        _coincident_clocks(path)
    else:
        _separate_output_clock(path, stop=output_clock[0], interval=output_clock[1])
    campaign = config_service.load_campaign_config(path)
    batch = campaign.batches[0]
    storage = tmp_path / "storage"
    lifecycle.create_campaign(campaign, storage_root=storage)
    generation.cases.input_generation.generate_input_cases(batch, 1, storage_root=storage)
    monkeypatch.setenv("FAKE_COMSOL_TRANSIENT_TIME_MODE", "configured_horizon")
    monkeypatch.setenv("GENERATION_CAMPAIGN_RUN_ID", generation.campaign.campaign_run_id(campaign, git_commit="a" * 40))
    outcome = generation.runtime.run_case(batch, 1, cores_per_case=1, storage_root=storage, work_root=tmp_path / "work", scheduler_kind="local")
    assert outcome.status == "completed", outcome
    generation.runtime.validate_completed_case(batch, 1, storage_root=storage, validation_depth="routine")
    artifact = outcome.processed_directory / "case.h5"
    generation.publication.storage.validate_case_hdf5(artifact)
    return artifact


def _mutated_copy(artifact: Path, target: Path, change: Callable[[h5py.Dataset, dict[str, Any]], object]) -> Path:
    """Copy one case and let ``change`` edit its schedule table, attributes, and handoff; both handoff copies stay equal."""
    shutil.copyfile(artifact, target)
    with h5py.File(target, "r+") as handle:
        schedule = handle["schedule/values"]
        provenance = handle["provenance"]
        assert isinstance(schedule, h5py.Dataset)
        assert isinstance(provenance, h5py.Group)
        handoff = json.loads(str(schedule.attrs["boundary_handoff"]))
        change(schedule, handoff)
        schedule.attrs["boundary_handoff"] = json.dumps(handoff)
        case_dataset = provenance["case_scientific_provenance_json"]
        assert isinstance(case_dataset, h5py.Dataset)
        case_scientific = json.loads(str(case_dataset.asstr()[()]))
        case_scientific["schedule_diagnostics"]["boundary_handoff"] = handoff
        del provenance["case_scientific_provenance_json"]
        provenance.create_dataset("case_scientific_provenance_json", data=json.dumps(case_scientific), dtype=h5py.string_dtype())
    return target


def _shift_rejoin_temperature(schedule: h5py.Dataset, handoff: dict[str, Any]) -> None:
    """Move the rejoin temperature by 0.5 K in the table, the handoff row, and the startup evidence alike."""
    row = np.asarray(schedule[1], dtype=np.float64)
    row[1] += 0.5
    schedule[1] = row
    handoff["rejoin_row"][1] += 0.5
    handoff["startup_ramp"]["canonical_rejoin_temperature_K"] += 0.5


def _move_last_node(schedule: h5py.Dataset, _handoff: dict[str, Any]) -> None:
    """Move the last table node off its knot."""
    row = np.asarray(schedule[-1], dtype=np.float64)
    row[0] = 167.5
    schedule[-1] = row


def _negative_late_knot_temperature(schedule: h5py.Dataset, _handoff: dict[str, Any]) -> None:
    """Set a negative inlet temperature at the last knot, far past the startup ramp, where no knot rebuild reads it."""
    row = np.asarray(schedule[-1], dtype=np.float64)
    row[1] = -1.0
    schedule[-1] = row


def _add_inlet_row_cell(_schedule: h5py.Dataset, handoff: dict[str, Any]) -> None:
    """Record one inlet-row cell more than the grid has columns; every other startup value stays consistent."""
    handoff["startup_ramp"]["inlet_row_cell_count"] += 1


def _clock_provenance_edit(edit: Callable[[dict[str, Any]], object]) -> Callable[[h5py.Dataset, dict[str, Any]], None]:
    """Return a change that applies ``edit`` to the decoded clock provenance of the schedule table."""

    def change(schedule: h5py.Dataset, _handoff: dict[str, Any]) -> None:
        records = json.loads(str(schedule.attrs["temporal_provenance"]))
        edit(records)
        schedule.attrs["temporal_provenance"] = json.dumps(records)

    return change


def test_coincident_clock_source_refuses_separate_clock_evidence(
    generation_config_factory: Any,
    fake_comsol: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Source without schedule_time admits only the coincident-clock policy, without output grid or temporal provenance."""
    artifact = _publish_case(generation_config_factory, fake_comsol, tmp_path, monkeypatch, ramp_h=0.5, output_clock=None)
    with h5py.File(artifact, "r") as handle:
        schedule = handle["schedule/values"]
        assert isinstance(schedule, h5py.Dataset)
        handoff = json.loads(str(schedule.attrs["boundary_handoff"]))
        assert "temporal_provenance" not in schedule.attrs
        np.testing.assert_array_equal(np.asarray(schedule)[:, 0], _HOURLY_RAMP_NODES)
    assert handoff["regular_output_time_policy"] == schedule_service.COINCIDENT_OUTPUT_TIME_POLICY
    assert "regular_output_grid" not in handoff
    separate_grid = {"start_h": 0.0, "stop_h": 168.0, "interval_h": 1.0, "node_count": 169}
    for name, change in (
        (
            "separate",
            lambda _schedule, handoff: handoff.update(
                regular_output_time_policy=schedule_service.SEPARATE_OUTPUT_TIME_POLICY, regular_output_grid=separate_grid
            ),
        ),
        ("temporal", lambda schedule, _handoff: schedule.attrs.create("temporal_provenance", "{}")),
    ):
        with pytest.raises(ValueError, match="disagree with the scientific output and schedule clocks"):
            generation.publication.storage.validate_case_hdf5(_mutated_copy(artifact, tmp_path / f"{name}.h5", change))


def test_separate_output_clock_publishes_knot_table_and_refuses_inconsistent_evidence(
    generation_config_factory: Any,
    fake_comsol: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 2 h output clock over hourly knots with a 1.5 h ramp publishes the knot table; admission checks every piece of node and clock evidence.

    The ramp ends before the first output time and replaces the 1 h knot. Admission also applies the physical boundary rule
    of input admission to every stored knot, not only to those a rebuild reads, and requires one inlet-row cell per grid
    column, since the float32 static fields cannot re-derive the startup.
    """
    artifact = _publish_case(generation_config_factory, fake_comsol, tmp_path, monkeypatch, ramp_h=1.5, output_clock=(4.0, 2.0))
    output_times = np.arange(3, dtype=np.float64) * 2.0
    with h5py.File(artifact, "r") as handle:
        scientific_dataset = handle["provenance/scientific_config_json"]
        schedule = handle["schedule/values"]
        assert isinstance(scientific_dataset, h5py.Dataset)
        assert isinstance(schedule, h5py.Dataset)
        scientific = json.loads(str(scientific_dataset.asstr()[()]))
        handoff = json.loads(str(schedule.attrs["boundary_handoff"]))
        temporal_provenance = json.loads(str(schedule.attrs["temporal_provenance"]))
        table = np.asarray(schedule)
        np.testing.assert_array_equal(np.asarray(handle["time"]), output_times)
    assert scientific["schedule_time"]["stop"] == 168.0
    assert set(temporal_provenance) == {"output_time", "schedule_time"}
    assert handoff["regular_output_time_policy"] == schedule_service.SEPARATE_OUTPUT_TIME_POLICY
    assert handoff["regular_output_grid"] == {"start_h": 0.0, "stop_h": 4.0, "interval_h": 2.0, "node_count": 3}
    np.testing.assert_array_equal(table[:, 0], [0.0, 1.5, *map(float, range(2, 169))])
    assert [row[0] for row in handoff["ramp_replaced_canonical_rows"]] == [1.0]
    knot_times = np.asarray(scientific["schedule_time"]["regular_times"])
    np.testing.assert_array_equal(schedule_service.regular_output_times(handoff, knot_times), output_times)
    inconsistent_handoff = copy.deepcopy(handoff)
    inconsistent_handoff["regular_output_grid"]["stop_h"] = 5.0
    with pytest.raises(ValueError, match="stop at its last regular time"):
        schedule_service.regular_output_times(inconsistent_handoff, knot_times)
    inconsistent_handoff = copy.deepcopy(handoff)
    inconsistent_handoff["regular_output_time_policy"] = schedule_service.COINCIDENT_OUTPUT_TIME_POLICY
    with pytest.raises(ValueError, match="explicit regular output grid"):
        schedule_service.regular_output_times(inconsistent_handoff, knot_times)
    finer_grid = {"start_h": 0.0, "stop_h": 4.0, "interval_h": 1.0, "node_count": 5}
    for name, change, message in (
        ("replaced", lambda _schedule, handoff: handoff.pop("ramp_replaced_canonical_rows"), "knots the ramp replaces"),
        ("rejoin", _shift_rejoin_temperature, "rejoin node"),
        ("node", _move_last_node, "table times disagree"),
        ("temperature", _negative_late_knot_temperature, "temperature or humidity ratio is physically invalid"),
        ("cell_count", _add_inlet_row_cell, "one inlet-row cell per grid column"),
        ("grid", lambda _schedule, handoff: handoff.update(regular_output_grid=finer_grid), "actual regular output grid"),
        (
            "policy",
            lambda _schedule, handoff: handoff.update(regular_output_time_policy=schedule_service.COINCIDENT_OUTPUT_TIME_POLICY),
            "disagree with the scientific output and schedule clocks",
        ),
        ("provenance", _clock_provenance_edit(lambda records: records["schedule_time"].pop("stop")), "complete temporal provenance"),
        (
            "invented",
            _clock_provenance_edit(lambda records: records["output_time"].update(start={"evidence": "invented"})),
            "output_time.start is not a resolved provenance record",
        ),
        (
            "unreferenced",
            _clock_provenance_edit(lambda records: records["schedule_time"]["interval"].update(source_refs=[])),
            "schedule_time.interval must embed exactly its referenced source records",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            generation.publication.storage.validate_case_hdf5(_mutated_copy(artifact, tmp_path / f"{name}.h5", change))


def _drop_startup_ramp_field(field: str) -> Callable[[h5py.Dataset, dict[str, Any]], None]:
    """Return a change that removes one ramp-policy field from the startup-ramp evidence of the handoff."""

    def change(_schedule: h5py.Dataset, handoff: dict[str, Any]) -> None:
        del handoff["startup_ramp"][field]

    return change


def test_disabled_ramp_handoff_without_a_ramp_policy_field_is_refused(
    generation_config_factory: Any,
    fake_comsol: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disabled ramp's handoff still carries the ramp policy that input admission reads; a missing field is malformed evidence.

    The disabled scientific identity names only ``enabled``, so no identity check sees the missing field before the
    shared boundary-schedule validator, which needs the complete policy.
    """
    artifact = _publish_case(generation_config_factory, fake_comsol, tmp_path, monkeypatch, ramp_h=0.5, output_clock=None, ramp_enabled=False)
    for field in ("enabled", "duration_h"):
        with pytest.raises(ValueError, match="startup-ramp evidence is malformed"):
            generation.publication.storage.validate_case_hdf5(_mutated_copy(artifact, tmp_path / f"{field}.h5", _drop_startup_ramp_field(field)))

    def null_duration(_schedule: h5py.Dataset, handoff: dict[str, Any]) -> None:
        handoff["startup_ramp"]["duration_h"] = None

    with pytest.raises(ValueError, match="Startup-ramp policy must contain exactly a boolean enabled and a numeric duration_h"):
        generation.publication.storage.validate_case_hdf5(_mutated_copy(artifact, tmp_path / "null.h5", null_duration))


def _reseal_input_case(inputs: Path, storage: Path, edit: Callable[[dict[str, Any], np.ndarray], np.ndarray | None]) -> tuple[dict[str, Any], Path]:
    """Apply ``edit`` to one stored case and reseal every identity and digest that records it, as an intact publication carries them.

    ``edit`` changes the case payload in place and returns a replacement schedule table, or None to keep the stored one;
    return the changed payload and the input-generation metadata directory.
    """
    case_service = generation.cases.case
    payload_path = inputs / common.paths.GENERATION_CASE_PAYLOAD_FILENAME
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    stored = case_service.read_case_inputs(inputs, payload)
    assert stored.schedule is not None
    schedule = edit(payload, np.array(stored.schedule))
    if schedule is not None:
        payload["input_files"] = case_service._write_case_inputs(
            inputs, payload["input_contract"], fields=stored.fields, scalars=stored.scalars, schedule=schedule
        )
        payload["case_input_id"] = case_service.compute_case_input_id(payload)
        payload["simulation_case_id"] = case_service.compute_simulation_case_id(payload)
    common.serialization.atomic_write_json(payload_path, payload)
    digest = common.serialization.file_sha256(payload_path)
    reference_path = inputs / common.paths.GENERATION_INPUT_REFERENCE_FILENAME
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    reference["case_json_sha256"] = digest
    common.serialization.atomic_write_json(reference_path, reference)
    metadata = common.paths.resolve_generation_input_generation_metadata_directory(
        reference["batch_storage_name"], reference["input_generation_id"], storage_root=storage
    )
    manifest = json.loads((metadata / "input_generation_manifest.json").read_text(encoding="utf-8"))
    for record in manifest["cases"]:
        if record["case_id"] == payload["case_id"]:
            record.update({key: payload[key] for key in ("case_input_id", "simulation_case_id", "input_files")})
            record.update(case_json_sha256=digest, input_store=case_service.measure_input_store(inputs).as_dict())
    common.serialization.atomic_write_json(metadata / "input_generation_manifest.json", manifest)
    return payload, metadata


def _add_removed_dry_margin(payload: dict[str, Any], _schedule: np.ndarray) -> None:
    """Add the dry margin of the earlier startup contract to the stored startup record."""
    payload["schedule_diagnostics"]["boundary_handoff"]["startup_ramp"]["initial_equilibrium_rh_dry_margin"] = 0.05


def _add_recorded_inlet_row_cell(payload: dict[str, Any], _schedule: np.ndarray) -> None:
    """Record one inlet-row cell more than the stored moisture field has; the table and every other value stay unchanged."""
    payload["schedule_diagnostics"]["boundary_handoff"]["startup_ramp"]["inlet_row_cell_count"] += 1


def _replace_start(payload: dict[str, Any], schedule: np.ndarray) -> np.ndarray:
    """Move the recorded inlet-row RH statistics, the start RH, and the table's start row together to a drier consistent start."""
    ramp = payload["schedule_diagnostics"]["boundary_handoff"]["startup_ramp"]
    pressure = float(ramp["pressure_convention"]["value"])
    for statistic in ("minimum", "mean", "maximum"):
        ramp[f"inlet_row_equilibrium_rh_{statistic}"] -= 0.01
    ramp["startup_target_relative_humidity"] -= 0.01
    target = np.asarray([ramp["startup_target_relative_humidity"]], dtype=np.float64)
    schedule[0, 2] = schedule_service.relative_humidity_to_humidity_ratio(target, schedule[:1, 1], pressure=pressure)[0]
    ramp["startup_humidity_ratio_kg_per_kg"] = float(schedule[0, 2])
    source_temperature = np.asarray([payload["sampled_values"]["T_amb"]], dtype=np.float64)
    ramp["startup_source_relative_humidity"] = float(
        schedule_service.humidity_ratio_to_relative_humidity(schedule[:1, 2], source_temperature, pressure=pressure)[0]
    )
    extrema = schedule_service.derived_relative_humidity_extrema(schedule[:2, 1], schedule[:2, 2], pressure=pressure)
    ramp["continuous_startup_relative_humidity_minimum"], ramp["continuous_startup_relative_humidity_maximum"] = extrema
    return schedule


@pytest.mark.parametrize("edit", [_add_recorded_inlet_row_cell, _replace_start], ids=("cell_count", "replacement_start"))
def test_full_input_batch_admission_binds_each_startup_to_its_stored_inputs(
    generation_config_factory: Any, tmp_path: Path, edit: Callable[[dict[str, Any], np.ndarray], np.ndarray | None]
) -> None:
    """Refuse at full depth a resealed input batch whose startup record is not the startup of its stored float64 inputs.

    A recorded inlet-row cell count of nx + 1, and a replacement start whose inlet-row statistics, start RH, and table start
    row moved together, both satisfy the schedule validator; only the startup re-derived from the stored moisture field tells.
    """
    path, _template = generation_config_factory(simulation_profile="transient_drying", natural_count=1, grid_overrides={"nx": 9, "ny": 6})
    campaign = config_service.load_campaign_config(path)
    storage = tmp_path / "storage"
    lifecycle.create_campaign(campaign, storage_root=storage)
    batch = generation.cases.input_generation.generate_input_cases(campaign.batches[0], 1, storage_root=storage)
    case = generation.cases.admission.admit_input_batch_source(batch.metadata_directory).cases[0]
    _reseal_input_case(case.case_directory, storage, edit)

    with pytest.raises(ValueError, match="not the startup of the stored initial moisture field"):
        generation.cases.admission.admit_input_batch_source(batch.metadata_directory)


def test_admission_refuses_an_intact_startup_record_of_the_earlier_contract_at_every_depth(
    generation_config_factory: Any,
    fake_comsol: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refuse a resealed startup record that still carries the removed dry margin at every admission depth.

    Input-batch admission refuses it at evidence and full depth; routine processed admission, which skips the HDF5
    validation, refuses it through its raw input and as explicit processed case evidence.
    """
    artifact = _publish_case(generation_config_factory, fake_comsol, tmp_path, monkeypatch, ramp_h=0.5, output_clock=None)
    inputs = common.paths.resolve_generation_case_inputs_directory(artifact.parent.parent)
    legacy, metadata = _reseal_input_case(inputs, tmp_path / "storage", _add_removed_dry_margin)
    for depth in ("evidence", "full"):
        with pytest.raises(ValueError, match=_EARLIER_STARTUP_CONTRACT):
            generation.cases.admission.admit_input_batch_source(metadata, validation_depth=depth)
    for evidence in (None, legacy):
        with pytest.raises(ValueError, match=_EARLIER_STARTUP_CONTRACT):
            runtime_batch._admit_publication_directory(artifact.parent, stage="processed", validation_depth="routine", case_payload_evidence=evidence)
