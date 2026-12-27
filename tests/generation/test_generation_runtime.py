"""Canonical conversion, provenance separation, failure, and locking contracts.

Responsibilities:
  - Check conversion, attempt history, exact solver argv, publication, locks, and cancellation
  - Check that an incomplete export after COMSOL exit 0 fails the case with a persisted failed attempt, and that a
    published transient case carries its solver timing and its QA record in status.json and case.h5
  - Check that only a last stored state at the horizon counts as censored
  - Check that status admission requires a case's exact QA record and that a completed case is never solved again

Design principles:
  - Scientific and operational provenance stay separate; failures retain evidence

This module does NOT:
  - Execute licensed production solvers or generate missing canonical inputs
  - Follow a typed conversion rejection into the campaign (tests/generation/test_generation_fake_pipeline.py does)
"""

from __future__ import annotations

import json
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import h5py
import numpy as np
import pytest

from src import common, domain, generation
from src.datasets.packages import dataset_packages_generated_batch as generated_batch
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.contracts import generation_contracts_profiles as profile_contract
from src.generation.contracts import generation_contracts_scalar_handoff as scalar_handoff_contract
from src.generation.runtime import generation_runtime_batch as runtime_service
from src.generation.runtime import generation_runtime_comsol as comsol_service
from src.generation.runtime import generation_runtime_dispatch_identity as dispatch_identity
from src.generation.runtime import generation_runtime_stop as stop_service
from src.generation.runtime import generation_runtime_workspace as workspace

if TYPE_CHECKING:
    from collections.abc import Callable


def _case_config(generation_config_factory: Any, profile: str = "transient_drying", **options: Any) -> Any:
    """Return the resolved natural lentil batch of one synthetic campaign."""
    config_path, _template = generation_config_factory(simulation_profile=profile, **options)
    batch_name = generation.cases.config.build_batch_name(profile, "lentil", "test")
    return generation.cases.config.load_generation_config(config_path, only_batch=batch_name)


def _prepare_inputs(config: Any, storage: Path) -> Path:
    """Publish the campaign and the canonical input of case 1 before the worker runtime, and return the storage root."""
    lifecycle.create_campaign(generation.cases.config.load_campaign_config(config.source_path), storage_root=storage)
    generation.cases.input_generation.generate_input_cases(config, 1, storage_root=storage)
    return storage


def _run(config: Any, storage: Path) -> Any:
    """Run case 1 of ``config`` as a local worker with its scratch beside ``storage``."""
    return generation.runtime.run_case(config, 1, cores_per_case=1, storage_root=storage, work_root=storage.with_name("work"), scheduler_kind="local")


def _bind_campaign_run(
    monkeypatch: pytest.MonkeyPatch, config: Any, *, allocation_id: str = "4242", submission_index: int = 1, step_id: str = "0"
) -> str:
    """Make the process one case step of the source campaign with a complete dispatch identity, and return its run ID."""
    campaign = generation.cases.config.load_campaign_config(config.source_path)
    run_id = generation.campaign.campaign_run_id(campaign, git_commit="a" * 40)
    monkeypatch.setenv("GENERATION_CAMPAIGN_RUN_ID", run_id)
    monkeypatch.setenv("SLURM_JOB_ID", allocation_id)
    monkeypatch.setenv("SLURM_STEP_ID", step_id)
    monkeypatch.setenv("GENERATION_SUBMISSION_INDEX", str(submission_index))
    monkeypatch.setenv("GENERATION_DISPATCH_KEY", dispatch_identity.dispatch_key(allocation_id, submission_index))
    return run_id


def _latest_attempt(config: Any, storage: Path) -> Any:
    """Return the required latest attempt of case 1."""
    attempt = generation.publication.attempt.latest_case_attempt(config, 1, storage_root=storage)
    assert attempt is not None
    return attempt


def _evidence(outcome: Any, name: str) -> dict[str, Any]:
    """Return one JSON evidence file of a published case."""
    return json.loads((outcome.processed_directory / "evidence" / name).read_text(encoding="utf-8"))


def test_an_attempt_is_published_at_its_locator_with_the_dispatch_identity_of_its_campaign_step(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An attempt names its allocation, step and submission index; one outside a campaign follows it and invents no identity."""
    config = _case_config(generation_config_factory, "steady_flow", natural_count=1)
    storage = _prepare_inputs(config, tmp_path / "storage")

    def record() -> Path:
        return runtime_service.record_case_failure(
            config,
            1,
            RuntimeError("synthetic input rejection"),
            worker_slot=0,
            scheduler_kind="slurm",
            allocated_node="node01",
            work_directory=None,
            storage_root=storage,
            failure_stage="input",
        )

    with monkeypatch.context() as step:
        run_id = _bind_campaign_run(step, config, allocation_id="777", submission_index=12, step_id="5")
        receipt = record()
    directory = common.paths.resolve_generation_attempt_run_directory(config.batch_storage_name, config.case_id(1), 1, storage_root=storage)
    assert receipt == directory / "attempt.json"
    payload = generation.publication.attempt.load_attempt(directory).payload
    assert (payload["case_state"], payload["campaign_run_id"]) == ("failed", run_id)
    assert (payload["job_id"], payload["slurm_step_id"], payload["submission_index"]) == ("777", "5", 12)

    recorded = receipt.read_bytes()
    outside = generation.publication.attempt.load_attempt(record().parent)
    assert (outside.payload["attempt_index"], outside.payload["slurm_step_id"], outside.payload["submission_index"]) == (2, None, None)
    assert _latest_attempt(config, storage) == outside
    assert receipt.read_bytes() == recorded


def test_float32_conversion_requires_explicit_tolerance() -> None:
    """Protect validated conversion rather than silent precision loss."""
    values = np.asarray([1.0, 1.0e-9, 123.456789], dtype=np.float64)
    converted = generation.publication.storage.validate_float32_conversion(values, rtol=1e-6, atol=1e-12, label="synthetic")
    assert converted.dtype == np.float32
    with pytest.raises(ValueError, match="exceeds configured tolerance"):
        generation.publication.storage.validate_float32_conversion(values, rtol=0.0, atol=0.0, label="synthetic")


@pytest.mark.parametrize(("discrepancy", "expected"), [(5.0e-7, True), (3.0e-6, False)], ids=["solver_scale", "material_mismatch"])
def test_transient_bulk_moisture_admits_solver_scale_disagreement_only(generation_config_factory: Any, discrepancy: float, expected: bool) -> None:
    """Three states of four nodes with 1 kg water on 9 kg dry matter hold X_wb_bulk = 0.1; the exported series deviates."""
    config = _case_config(generation_config_factory)
    config.scientific_values["validation"]["transient_bulk_moisture"].update(rtol=8.0e-6, atol=5.0e-10)
    static = np.zeros((len(profile_contract.TRANSIENT_STATIC_FIELD_NAMES), 2, 2))
    static[profile_contract.TRANSIENT_STATIC_FIELD_NAMES.index("rho_bu_dry")] = 9.0
    states = np.zeros((3, len(profile_contract.TRANSIENT_FIELD_NAMES), 2, 2))
    for name in ("w_surf", "w_int"):
        states[:, profile_contract.TRANSIENT_FIELD_NAMES.index(name)] = 1.0
    globals_ = np.zeros((3, len(profile_contract.GLOBAL_FIELD_NAMES)))
    globals_[:, profile_contract.GLOBAL_FIELD_NAMES.index("X_wb_bulk")] = 0.1 + discrepancy

    result = generation.publication.storage.evaluate_transient_bulk_moisture_consistency(config, static, states, None, globals_, f_surf=0.4)

    assert result.matches is expected
    assert (result.rtol, result.atol) == (8.0e-6, 5.0e-10)
    np.testing.assert_allclose(result.reconstructed, 0.1, rtol=1e-12)


def test_resolved_batch_science_preserves_campaign_execution_provenance(generation_config_factory: Any, tmp_path: Path) -> None:
    """Bind batch science while the Source plan retains full execution choices."""
    config_path, _template = generation_config_factory()
    campaign = generation.cases.config.load_campaign_config(config_path)
    config = campaign.batches[0]
    root = lifecycle.create_campaign(campaign, storage_root=tmp_path / "storage")
    scientific_path = generation.runtime.initialize_batch_metadata(config, storage_root=tmp_path / "storage")
    scientific = json.loads(scientific_path.read_text(encoding="utf-8"))
    serialized = json.dumps(scientific, sort_keys=True)
    assert all(term not in serialized for term in ("max_nodes", "cores_per_case", "partition", "timeout_seconds", "wall_time"))
    assert generation.cases.config.compute_scientific_config_digest(scientific) == config.scientific_config_digest
    plan = json.loads(common.paths.resolve_generation_campaign_plan_path(root).read_text(encoding="utf-8"))
    assert plan["execution_values"] == config.execution_values
    assert generation.runtime.initialize_batch_metadata(config, storage_root=tmp_path / "storage") == scientific_path


def test_comsol_commands_use_the_exact_runtime_scalar_vector_of_the_case(generation_config_factory: Any, fake_comsol: Path, tmp_path: Path) -> None:
    """Protect exact runtime injection and parameter order."""
    config = _case_config(generation_config_factory, executable=fake_comsol)
    entries = generation.cases.case.generate_case_input_bundle(config, 1, tmp_path / "command bundle").scalar_entries
    with pytest.raises(ValueError, match="do not match the case-dependent scalars"):
        comsol_service.build_comsol_command(config, cores_per_case=2)
    assert len(entries) == 14
    assert tuple(entry.name for entry in entries) == profile_contract.TRANSIENT_SCALAR_INPUT_FIELDS
    assert all(entry.owner == "case_dependent" for entry in entries)

    command = comsol_service.build_comsol_command(config, cores_per_case=2, scalar_entries=entries)
    parameter_start = command.index("-pname")
    assert command[parameter_start : parameter_start + 6 : 2] == ["-pname", "-plist", "-pindex"]
    names = command[parameter_start + 1].split(",")
    values = command[parameter_start + 3].split(",")
    assert names[:21] == [*(entry.name for entry in entries), "Nx", "Ny", "Lx", "Ly", "Lz", "dt_out", "t_max"]
    expected_values = [scalar_handoff_contract.format_comsol_parameter(entry) for entry in entries]
    assert values[:21] == [*expected_values, "17", "11", "1.2[m]", "0.75[m]", "0.80000000000000004[m]", "1[h]", "168[h]"]
    # The template's own copies of the package-fixed values are overridden from scientific_fixed_values on every run.
    fixed = config.scientific_values["scientific_fixed_values"]
    units = {name: record["unit"] for name, record in config.scientific_values["scientific_fixed_records"].items()}
    passed = dict(zip(names[21:], values[21:], strict=True))
    assert list(passed) == list(comsol_service.TRANSIENT_FIXED_VALUE_PARAMETERS)
    for name, encoded in passed.items():
        number = scalar_handoff_contract.format_scalar_number(fixed[name])
        assert encoded == (number if units[name] == "1" else f"{number}[{units[name]}]"), name
    assert "[" not in passed["f_wet_dm_max"]
    assert passed["cp_w"].endswith("[J/(kg*K)]")
    assert command[parameter_start + 5] == ",".join(str(index) for index in range(1, 35))
    assert command[parameter_start + 6 :] == ["-np", "2", "-batchlog", "comsol_batch.log", "-batchlogout", "-usebatchlic"]

    scientific = dict(config.scientific_values)
    scientific["scientific_fixed_values"] = {key: value for key, value in fixed.items() if key != "h_ext"}
    with pytest.raises(ValueError, match="h_ext"):
        comsol_service.build_comsol_command(replace(config, scientific_values=scientific), cores_per_case=2, scalar_entries=entries)


def test_a_steady_command_has_no_parameters_and_the_fixed_output_model(generation_config_factory: Any, fake_comsol: Path) -> None:
    """The steady template owns its conditioning; solved.mph fixes the status path that stops a solve."""
    config = _case_config(generation_config_factory, "steady_flow", executable=fake_comsol)
    assert comsol_service.build_comsol_command(config, cores_per_case=16) == [
        str(fake_comsol),
        "-autosave",
        "off",
        "-recoverydir",
        "comsol/recovery",
        "-tmpdir",
        "comsol/tmp",
        "batch",
        "-inputfile",
        "model.mph",
        "-job",
        "b1",
        "-outputfile",
        "solved.mph",
        "-np",
        "16",
        "-batchlog",
        "comsol_batch.log",
        "-batchlogout",
        "-usebatchlic",
    ]


def test_missing_canonical_inputs_never_trigger_worker_generation(generation_config_factory: Any, tmp_path: Path) -> None:
    """Fail worker preparation without generating absent canonical inputs."""
    config = _case_config(generation_config_factory)
    storage = tmp_path / "missing canonical inputs"
    with pytest.raises(generation.runtime.CasePreparationError, match="Canonical input readiness is required"):
        runtime_service.prepare_case_work_directory(config, 1, storage_root=storage, work_root=tmp_path / "work")
    assert not [path for path in storage.rglob("*") if path.name in {"input_generation_manifest.json", "inputs.h5"}]


def test_solver_provenance_tracks_current_source_while_reusing_older_canonical_input(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New solver execution keeps original input bytes and its distinct source commit."""
    config = _case_config(generation_config_factory, "steady_flow", executable=fake_comsol, natural_count=1)
    input_commit, solver_commit = "a" * 40, "b" * 40
    storage = _prepare_inputs(config, tmp_path / "storage")
    reference = generation.cases.input_generation.admit_configured_input_references(config, storage_root=storage, git_commit=input_commit)
    monkeypatch.setenv("GENERATION_GIT_COMMIT", solver_commit)
    outcome = generation.runtime.run_case(
        config, 1, cores_per_case=1, storage_root=storage, work_root=tmp_path / "work", input_reference=reference[1], scheduler_kind="local"
    )
    assert outcome.status == "completed"
    publication = json.loads((outcome.processed_directory / "provenance.json").read_text(encoding="utf-8"))
    processing, timing = _evidence(outcome, "processing_provenance.json"), _evidence(outcome, "timing.json")
    assert publication["git_commit"] == input_commit
    assert _evidence(outcome, "execution_provenance.json")["git_commit"] == timing["git_commit"] == solver_commit
    assert processing["solver_git_commit"] == processing["processing_git_commit"] == solver_commit
    assert config.execution_values["runtime"]["stall_stop"] is not None
    assert timing["stall_progress"] is None  # the shared execution sets a stall rule, but a stationary solve reports no simulated time


@pytest.mark.integration
def test_a_preparation_failure_is_kept_beside_a_later_success_that_is_never_solved_again(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure without a work directory leaves durable evidence, the retry adds its result, and a third run skips the solver."""
    config = _case_config(generation_config_factory, "steady_flow", executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    run_id = _bind_campaign_run(monkeypatch, config)

    def reject_preparation(*_args: Any, **_kwargs: Any) -> NoReturn:
        message = "synthetic preparation failure"
        raise OSError(message)

    with monkeypatch.context() as scoped:
        scoped.setattr(runtime_service, "prepare_case_work_directory", reject_preparation)
        with pytest.raises(OSError, match="synthetic preparation failure"):
            _run(config, storage)
    attempt = _latest_attempt(config, storage)
    assert (attempt.payload["case_state"], attempt.payload["failure_stage"]) == ("failed", "input")
    assert "synthetic preparation failure" in attempt.payload["reason"]
    recorded = attempt.receipt_path.read_bytes()

    assert _run(config, storage).status == "completed"
    assert generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)
    monkeypatch.setenv("FAKE_COMSOL_MODE", "failure")  # a second solve would fail
    assert _run(config, storage).status == "skipped"
    assert attempt.receipt_path.read_bytes() == recorded
    assert generation.runtime.case_failure_is_recorded(config, 1, storage_root=storage, execution_run_id=run_id, git_commit="a" * 40)


@pytest.mark.integration
def test_a_solver_failure_and_a_timeout_leave_their_evidence_and_one_worker_holds_a_case(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protect evidence-first cleanup, timeout handling, and case locking."""
    config = _case_config(generation_config_factory, retain_raw_csv=True, retain_solved_model=True, executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    _bind_campaign_run(monkeypatch, config)

    monkeypatch.setenv("FAKE_COMSOL_MODE", "failure")
    with pytest.raises(generation.runtime.CaseExecutionError) as failed:
        _run(config, storage)
    assert failed.value.runtime_reason == "solver_error"
    assert not failed.value.work_directory.exists()
    attempt = _latest_attempt(config, storage)
    assert (attempt.payload["case_state"], attempt.payload["failure_stage"], attempt.payload["process_exit_code"]) == ("failed", "solver", 7)
    assert attempt.payload["template"]["sha256"] == config.template_sha256
    assert attempt.payload["retention_policy"] == "full"
    assert "payload/runtime/stdout.log" in attempt.payload["retained_inventory"]
    assert (attempt.directory / "payload/runtime/solver_steps.csv").read_text(encoding="utf-8").splitlines() == [
        "step,time_s,step_size_s,residual_evaluations,jacobian_evaluations,linear_solves,order,time_failures,nonlinear_failures,linear_error,linear_residual",
        "1,1.6355,0.42589,18,6,18,1,0,0,4.8e-16,4.6e-16",
    ]

    # Only this solve gets a limit below the 2 s of fake COMSOL's timeout mode, so a slow start never times the first one out.
    monkeypatch.setenv("FAKE_COMSOL_MODE", "timeout")
    controller, short = stop_service.SolverStopController, {"timeout_seconds": 1.0, "graceful_stop_reserve_seconds": 0.5}
    monkeypatch.setattr(stop_service, "SolverStopController", lambda *args, **options: controller(*args, **{**options, **short}))
    with pytest.raises(generation.runtime.CaseExecutionError) as timed_out:
        _run(config, storage)
    assert timed_out.value.runtime_reason == "timed_out"
    assert not timed_out.value.work_directory.exists()
    attempt = _latest_attempt(config, storage)
    assert (attempt.payload["attempt_index"], attempt.payload["case_state"], attempt.payload["timed_out"]) == (2, "timed_out", True)

    lock_path = generation.runtime.case_lock_path(config, 1, storage_root=storage)
    with common.locking.exclusive_file_lock(lock_path, blocking=False), ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            generation.runtime.run_case,
            config,
            1,
            cores_per_case=1,
            scheduler_kind="local",
            storage_root=storage,
            work_root=tmp_path / "work",
            blocking_lock=False,
        )
        with pytest.raises(common.locking.FileLockUnavailableError):
            future.result()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("mode", "launcher_status", "expected_reason"),
    [("external_sigterm", None, None), ("failure", 137, None), ("failure", 255, "solver_error")],
)
def test_signal_exit_is_unclassified_and_other_statuses_stay_solver_error(
    generation_config_factory: Any,
    fake_comsol: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    launcher_status: int | None,
    expected_reason: str | None,
) -> None:
    """Leave a signal exit unclassified so the campaign never replaces a memory-limit kill automatically; 255 is no signal."""
    executable = fake_comsol
    if launcher_status is not None:  # a launcher shell reports a signal death as 128 + signal
        executable = tmp_path / "launcher.sh"
        script = f'#!/bin/sh\n{shlex.quote(str(fake_comsol))} "$@"\nstatus=$?\ntest "$status" -eq 7 && exit {launcher_status}\nexit "$status"\n'
        executable.write_text(script, encoding="utf-8")
        executable.chmod(0o755)
    config = _case_config(generation_config_factory, executable=executable)
    storage = _prepare_inputs(config, tmp_path / "storage")
    _bind_campaign_run(monkeypatch, config)
    monkeypatch.setenv("FAKE_COMSOL_MODE", mode)

    with pytest.raises(generation.runtime.CaseExecutionError) as failed:
        _run(config, storage)

    assert failed.value.exit_code == (-15 if launcher_status is None else launcher_status)
    assert failed.value.runtime_reason == expected_reason
    assert _latest_attempt(config, storage).payload["case_state"] == "failed"


@pytest.mark.integration
def test_successful_transient_case_keeps_missing_timing_nonfatal(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep scientific success when the finalized log lacks a required phase timing."""
    config = _case_config(generation_config_factory, executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    monkeypatch.setenv("FAKE_COMSOL_MODE", "success_missing_transient_timing")

    outcome = _run(config, storage)

    assert outcome.status == "completed"
    timing = _evidence(outcome, "timing.json")
    assert timing["comsol_stationary_airflow_seconds"] == 3.5
    assert (timing["comsol_transient_drying_seconds"], timing["comsol_scientific_solver_seconds"]) == (None, None)
    assert timing["comsol_solver_timing"]["status"] == "missing"
    assert generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)


@pytest.mark.integration
def test_transient_case_records_its_timing_and_qa_publishes_a_large_water_gap_and_matches_the_dataset_stop_offset(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A case whose vapour outflow removes twice the water it lost and that ends supersaturated still publishes without a quality flag for either.

    The fake global series is rewritten as conversion reads it: m_v_gas constant, so the lost water is the fall of m_w_gr,
    and M_v_out = M_v_in + 2 * lost. The exact-stop state gets phi 1.0100000001 (float32 stores the limit 1.01 itself) and
    1.04 in two cells, so the field QA counts what case.h5 stores. The stop offset equals the Dataset completion record's
    for the same stored series.
    """
    config = _case_config(generation_config_factory, executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    storage_service = generation.publication.storage
    read_ordered = storage_service._ordered_values
    read_fields = storage_service._transient_fields
    phi = profile_contract.TRANSIENT_FIELD_NAMES.index("phi")

    def widened_gap(*args: Any) -> np.ndarray:
        values = read_ordered(*args)
        if args[2] == profile_contract.GLOBAL_EXPORT_ROLE:
            names = profile_contract.GLOBAL_FIELD_NAMES
            grain = values[:, names.index("m_w_gr")]
            values[:, names.index("m_v_gas")] = values[0, names.index("m_v_gas")]
            values[:, names.index("M_v_out")] = values[:, names.index("M_v_in")] + 2.0 * (grain[0] - grain)
        return values

    def supersaturated(*args: Any, **kwargs: Any) -> Any:
        states = read_fields(*args, **kwargs)
        exact_stop_fields = states[3]
        assert exact_stop_fields is not None  # the fake run ends with an exact stop at 1.5 h
        exact_stop_fields[phi, 0, :2] = (1.0100000001, 1.04)
        return states

    monkeypatch.setattr(storage_service, "_ordered_values", widened_gap)
    monkeypatch.setattr(storage_service, "_transient_fields", supersaturated)
    outcome = _run(config, storage)

    assert outcome.status == "completed"
    assert generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)
    timing = _evidence(outcome, "timing.json")
    assert (timing["comsol_stationary_airflow_seconds"], timing["comsol_transient_drying_seconds"]) == (3.5, 7.25)
    assert (timing["comsol_scientific_solver_seconds"], timing["comsol_solver_timing"]["status"]) == (10.75, "complete")
    assert timing["comsol_process_seconds"] == timing["runtime_s"]
    stall_rule = config.execution_values["runtime"]["stall_stop"]
    assert timing["stall_progress"] == {"minimum_simulated_seconds": float(stall_rule["minimum_simulated_seconds"]), "reached_after_seconds": None}

    status = _evidence(outcome, "status.json")
    case_hdf5 = outcome.processed_directory / "case.h5"
    with h5py.File(case_hdf5, "r") as handle:
        assert json.loads(cast("Any", handle["qa/case_qa_json"]).asstr()[()]) == status["case_qa"]
        stored_phi = np.asarray(cast("Any", handle["exact_stop/fields"])[phi])
    qa = status["case_qa"]["values"]
    assert qa["water_balance_gap_percent"] == pytest.approx(100.0)
    assert (qa["phi_max"], qa["phi_humid_cells_max"]) == (float(np.float32(1.04)), 1.0)  # 1.0100000001 is stored as the limit
    assert (qa["phi_max"], qa["phi_humid_cells_max"]) == (float(np.max(stored_phi)), float(np.count_nonzero(stored_phi > storage_service.HUMID_PHI)))
    codes = {"water_balance_tolerance_exceeded", "relative_humidity_excursion"}
    assert not [flag["code"] for flag in status["quality_flags"] if flag["code"] in codes]
    assert set(qa) == set(status["case_qa"]["units"]) >= {"energy_closure_percent", "phi_max", "inlet_g", "inlet_ratio_r"}
    interpreted = generated_batch._interpret_transient_case(
        cast("Any", SimpleNamespace(case_id="case_0001")),
        task=domain.tasks.registry.get_task("transient_drying"),
        hdf5_path=case_hdf5,
        profile_name="transient_drying",
        metadata={},
        source={},
        timing={
            "physical_duration_hours": status["t_stop_exact"],
            "final_wet_fraction": status["f_wet_dm_final"],
            "target_wet_fraction_limit": float(config.scientific_values["scientific_fixed_values"]["f_wet_dm_max"]),
            "target_reached": status["target_reached"],
            "physical_duration_availability": "available",
            "target_wet_fraction_limit_availability": "available",
        },
    )
    assert qa["stop_offset_hours"] is not None
    assert qa["stop_offset_hours"] == interpreted["completion"]["stop_offset_hours"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("variable", "value", "stage"),
    [("FAKE_COMSOL_MAPPING_EXPORT_MODE", "missing", "exports"), ("FAKE_COMSOL_EXPORT_DEFECT", "offset_global", "conversion")],
    ids=["a_missing_export_file", "a_global_series_off_the_stored_states"],
)
def test_incomplete_exports_after_comsol_exit_zero_fail_the_case_and_persist_the_failure(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str, value: str, stage: str
) -> None:
    """COMSOL exits 0 but an export is missing or does not fit the others; the attempt is recorded failed and no success exists."""
    config = _case_config(generation_config_factory, executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    _bind_campaign_run(monkeypatch, config)
    monkeypatch.setenv(variable, value)

    with pytest.raises(generation.runtime.CaseExecutionError):
        _run(config, storage)

    attempt = _latest_attempt(config, storage)
    assert (attempt.payload["case_state"], attempt.payload["failure_stage"], attempt.payload["process_exit_code"]) == (f"{stage}_failed", stage, 0)
    assert not generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)


@pytest.mark.integration
def test_only_a_last_stored_state_at_the_horizon_is_censored(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An unreached case is refused with transient_early_end before case.h5 exists unless its last stored state is the horizon tick.

    The near-horizon run stores an exact stop two time classification tolerances before the horizon and reports its t_final
    one tolerance before it. The failed attempt inventories the case output directory as the refusal left it.
    """
    config = _case_config(generation_config_factory, executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    _bind_campaign_run(monkeypatch, config)
    horizon = float(config.scientific_values["time"]["stop"])
    tolerance = float(generation.publication.storage.time_classification_tolerance(config.scientific_values["time"]))
    monkeypatch.setenv("FAKE_COMSOL_TRANSIENT_TIME_MODE", "near_horizon_exact_stop")
    monkeypatch.setenv("FAKE_COMSOL_NEAR_HORIZON_STOP", f"{horizon - 2.0 * tolerance!r},{horizon - tolerance!r}")
    with pytest.raises(generation.runtime.CaseExecutionError, match="transient_early_end") as refusal:
        _run(config, storage)
    assert refusal.value.validation_evidence == {"t_final_h": horizon - 2.0 * tolerance, "horizon_h": horizon}
    attempt = _latest_attempt(config, storage)
    assert (attempt.payload["case_state"], attempt.payload["failure_stage"]) == ("conversion_failed", "conversion")
    assert "runtime/case.h5" not in {*attempt.payload["retained_inventory"], *attempt.payload["intentionally_omitted_artifacts"]}
    assert not generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)

    monkeypatch.setenv("FAKE_COMSOL_TRANSIENT_TIME_MODE", "configured_horizon")
    status = _evidence(_run(config, storage), "status.json")
    assert (status["target_reached"], status["hit_t_max"], status["t_stop_exact"]) == (False, True, 168.0)


def _reseal_status(directory: Path, original: dict[str, Any], edit: Callable[[dict[str, Any]], object]) -> None:
    """Publish an edited copy of the original status.json and bind its digest again in provenance.json and _SUCCESS."""
    status = json.loads(json.dumps(original))
    edit(status)
    status_path = common.serialization.atomic_write_json(directory / "evidence" / "status.json", status)
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    provenance["artifacts"]["evidence/status.json"] = {
        "sha256": common.serialization.file_sha256(status_path),
        "size_bytes": status_path.stat().st_size,
    }
    provenance_path = common.serialization.atomic_write_json(directory / "provenance.json", provenance)
    success = json.loads((directory / "_SUCCESS").read_text(encoding="utf-8"))
    success["provenance_sha256"] = common.serialization.file_sha256(provenance_path)
    common.serialization.atomic_write_json(directory / "_SUCCESS", success)


@pytest.mark.integration
def test_status_admission_requires_the_exact_qa_record(generation_config_factory: Any, fake_comsol: Path, tmp_path: Path) -> None:
    """A success without its QA record, with a field missing or with a wrong unit fails admission."""
    config = _case_config(generation_config_factory, "steady_flow", executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    outcome = _run(config, storage)
    original = _evidence(outcome, "status.json")
    defects: list[Callable[[dict[str, Any]], object]] = [
        lambda status: status.pop("case_qa"),
        lambda status: status["case_qa"]["values"].pop("inlet_g"),
        lambda status: status["case_qa"]["units"].update(inlet_g="%"),
    ]
    for defect in defects:
        _reseal_status(outcome.processed_directory, original, defect)
        with pytest.raises(RuntimeError, match="per-case QA record"):
            generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)


@pytest.mark.integration
def test_a_compact_case_records_its_exports_and_only_full_depth_hashes_its_payload(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path
) -> None:
    """case.h5 names every omitted export and the case inputs, COMSOL's own files stay in the case scratch, and full depth finds a changed byte."""
    config = _case_config(generation_config_factory, "steady_flow", executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    outcome = _run(config, storage)

    execution = _evidence(outcome, "execution_provenance.json")["invocation"]
    scratch, arguments = Path(execution["working_directory"]) / "comsol", execution["arguments"]
    assert arguments[3:7] == ["-recoverydir", str(scratch / "recovery"), "-tmpdir", str(scratch / "tmp")]
    assert arguments[arguments.index("-batchlog") + 1].endswith("/runtime/comsol_batch.log")
    timing = _evidence(outcome, "timing.json")
    assert (timing["comsol_stationary_airflow_seconds"], timing["comsol_transient_drying_seconds"]) == (3.5, None)
    assert (timing["comsol_scientific_solver_seconds"], timing["comsol_solver_timing"]["status"]) == (3.5, "complete")

    case_hdf5 = outcome.processed_directory / "case.h5"
    with h5py.File(case_hdf5, "r") as handle:
        source_exports = json.loads(cast("Any", handle["provenance/source_exports_json"]).asstr()[()])
        input_files = json.loads(cast("Any", handle["provenance/input_files_json"]).asstr()[()])
    assert source_exports
    for name, evidence in source_exports.items():
        assert (evidence["configured_relative_name"], evidence["conversion_status"], evidence["retained"]) == (name, "converted", False)
        assert min(evidence["size_bytes"], evidence["row_count"], evidence["column_count"]) > 0
        assert len(evidence["sha256"]) == 64
    raw_case = generation.runtime.raw_case_directory(config, 1, storage_root=storage)
    assert input_files == json.loads((raw_case / "case.json").read_text(encoding="utf-8"))["input_files"]
    terminal = generation.runtime.admit_completed_case(config, 1, storage_root=storage, validation_depth="full")
    assert [artifact.relative_path for artifact in terminal.raw_artifacts] == ["case.json", "inputs.h5"]

    changed = bytearray(case_hdf5.read_bytes())
    changed[-1] ^= 1
    case_hdf5.write_bytes(changed)
    generation.runtime.validate_completed_case(config, 1, storage_root=storage, validation_depth="routine")
    with pytest.raises(RuntimeError, match="artifact integrity failure"):
        generation.runtime.validate_completed_case(config, 1, storage_root=storage, validation_depth="full")


@pytest.mark.integration
def test_suffixed_solver_output_is_published_canonically_before_cleanup(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publish a valid canonical solved model before removing case scratch."""
    config = _case_config(generation_config_factory, "steady_flow", executable=fake_comsol, retain_solved_model=True)
    storage = _prepare_inputs(config, tmp_path / "storage with spaces")
    valid_at_cleanup: list[bool] = []
    original_cleanup = workspace.cleanup_case_workspace

    def cleanup_after_publication(*args: Any, **kwargs: Any) -> None:
        valid_at_cleanup.append(generation.runtime.completed_case_is_valid(config, 1, storage_root=storage))
        original_cleanup(*args, **kwargs)

    monkeypatch.setattr(workspace, "cleanup_case_workspace", cleanup_after_publication)
    monkeypatch.setenv("FAKE_COMSOL_SOLVED_MODEL_MODE", "suffixed")

    outcome = _run(config, storage)

    assert outcome.status == "completed"
    assert valid_at_cleanup == [True]
    assert not outcome.work_directory.exists()
    assert (outcome.processed_directory / "evidence" / "solved.mph").stat().st_size > 0


@pytest.mark.parametrize("produced", [{}, {"solved_1.mph": b"model", "solved_2.mph": b"model"}, {"solved.mph": b""}])
def test_solver_output_must_be_exactly_one_non_empty_model(produced: dict[str, bytes], tmp_path: Path) -> None:
    """A missing, ambiguous or empty solved model is refused."""
    for name, payload in produced.items():
        (tmp_path / name).write_bytes(payload)
    with pytest.raises(FileNotFoundError, match="exactly one non-empty"):
        runtime_service._canonicalize_solved_model(tmp_path)


def test_publication_never_replaces_an_existing_result_folder(generation_config_factory: Any, fake_comsol: Path, tmp_path: Path) -> None:
    """Even an empty result folder stops the publication; the final rename alone would replace it without an error."""
    config = _case_config(generation_config_factory, "steady_flow", executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    generation.runtime.processed_case_directory(config, 1, storage_root=storage).mkdir()
    with pytest.raises(FileExistsError, match="existing completed case"):
        _run(config, storage)


@pytest.mark.integration
def test_publication_failure_records_evidence_before_scratch_cleanup(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protect fail-closed publication, evidence-first cleanup, and no completion."""
    config = _case_config(generation_config_factory, "steady_flow", executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    _bind_campaign_run(monkeypatch, config)
    original_cleanup = workspace.cleanup_case_workspace
    states_at_cleanup: list[dict[str, Any]] = []

    def fail_publication(*_args: Any, **_kwargs: Any) -> NoReturn:
        message = "synthetic publication validation failure"
        raise RuntimeError(message)

    def evidence_first_cleanup(*args: Any, **kwargs: Any) -> None:
        states_at_cleanup.append(_latest_attempt(config, storage).payload)
        original_cleanup(*args, **kwargs)

    monkeypatch.setattr(runtime_service, "publish_completed_case", fail_publication)
    monkeypatch.setattr(workspace, "cleanup_case_workspace", evidence_first_cleanup)
    with pytest.raises(RuntimeError, match="synthetic publication validation failure"):
        _run(config, storage)
    (payload,) = states_at_cleanup
    assert (payload["case_state"], payload["failure_stage"]) == ("publication_failed", "publication")
    assert (payload["solver_state"], payload["conversion_state"], payload["publication_state"]) == ("succeeded", "succeeded", "failed")
    assert not generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)


@pytest.mark.integration
def test_runtime_cancellation_terminates_solver_and_persists_cancelled_case(
    generation_config_factory: Any, fake_comsol: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protect controlled-stop cancellation, attempt evidence, and cleanup."""
    config = _case_config(generation_config_factory, "steady_flow", executable=fake_comsol)
    storage = _prepare_inputs(config, tmp_path / "storage")
    _bind_campaign_run(monkeypatch, config)
    monkeypatch.setenv("FAKE_COMSOL_MODE", "timeout")
    generation.runtime.reset_runtime_cancellation()
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_run, config, storage)
            deadline = time.monotonic() + 30.0
            while not list(tmp_path.glob("work/*/runtime/stdout.log")) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert list(tmp_path.glob("work/*/runtime/stdout.log"))  # opened right before the solver starts
            generation.runtime.request_runtime_cancellation()
            with pytest.raises(generation.runtime.CaseInterruptedError):
                future.result(timeout=10.0)
    finally:
        generation.runtime.reset_runtime_cancellation()
    attempt = _latest_attempt(config, storage)
    assert (attempt.payload["case_state"], attempt.payload["failure_stage"]) == ("cancelled", "solver")
    assert attempt.payload["process_exit_code"] is not None
    assert json.loads((attempt.directory / "payload/runtime/stop.json").read_text(encoding="utf-8"))["reason"] == "cancelled"
    assert not generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)


def test_dispatch_key_is_built_canonically_and_rejects_malformed_parts() -> None:
    """Keep one canonical key syntax for building."""
    assert dispatch_identity.dispatch_key("5001", 17) == "5001-17"
    for allocation, index in (("12_3", 1), ("12", 0)):
        with pytest.raises(ValueError, match=r"numeric Slurm job id|positive"):
            dispatch_identity.dispatch_key(allocation, index)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"SLURM_JOB_ID": None}, "SLURM_JOB_ID"),
        ({"SLURM_STEP_ID": "batch"}, "SLURM_STEP_ID"),
        ({"GENERATION_SUBMISSION_INDEX": "0"}, "GENERATION_SUBMISSION_INDEX"),
        ({"GENERATION_DISPATCH_KEY": "5001-18"}, "does not match"),
    ],
)
def test_case_dispatch_is_complete_inside_a_campaign_and_absent_outside(override: dict[str, str | None], message: str) -> None:
    """Resolve the running case step, invent no identity without a campaign run, and refuse an incomplete or contradictory step."""
    environment = {
        "GENERATION_CAMPAIGN_RUN_ID": "campaign-run",
        "SLURM_JOB_ID": "5001",
        "SLURM_STEP_ID": "3",
        "GENERATION_SUBMISSION_INDEX": "17",
        "GENERATION_DISPATCH_KEY": "5001-17",
    }
    assert dispatch_identity.current_case_dispatch(environment) == dispatch_identity.CaseDispatch("5001", "3", 17, "5001-17")
    assert dispatch_identity.current_case_dispatch({"SLURM_JOB_ID": "5001", "SLURM_STEP_ID": "3"}) is None
    contradictory = {name: value for name, value in {**environment, **override}.items() if value is not None}
    with pytest.raises(RuntimeError, match=message):
        dispatch_identity.current_case_dispatch(contradictory)
