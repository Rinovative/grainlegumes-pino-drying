"""Protect transient Evaluation sequence, rollout, and persistence contracts.

Responsibilities:
  - Check exact membership, rollout modes, validity, resumable staging, and sequence persistence
  - Check that a full rollout carries the exact persisted Dataset completion as its reference and classifies its
    prediction on its own chain, also at a step coarser than the stored interval, that a censored target ends above the limit, and
    that identical states at identical times give identical drying times and measures
  - Check that a prediction slower than the reference is measured to its own end and keeps its gap at the end of the reference also
    when it turns non-finite later, and that one lost after its crossing keeps its drying time and measures on every record
  - Check that a write refuses the identity of another record, prediction validity and predicted target evidence that the stored states do
    not give, and the completed reference or practical measures on another record than the full rollout or up to another end
  - Check that a case's conditions keep the nodes of its inlet table and of its source air
  - Check that a stored state is the reconstruction of its increment under the run's water bound and output form, and that a network
    that predicts the next state reports the same increments after loading
  - Check the evaluated step through persistence: record and chain ids, and an untrained step built and reloaded
  - Check that a partial stage continues only with the code, hardware and airflow run that started it and writes a damaged case again
  - Check condition C: predicted airflow only, paired support, exclusions and timing
  - Check condition C through the canonical and the bounded build entry point: an exclusion kept across an interruption,
    each condition's u, v, p in channel order, material-weighted reductions, speed-ups, C work counts and stage refusal
  - Check condition D beside C and independent of it: its failures with the solver's message, its cases compared, solved outside the
    comparison and failed, its one clock per setting with the speed-ups, and the reloaded errors
  - Check that a reached case of negative water keeps its mark, count, paired target error and speed-ups through the artifact,
    and that validation is built first and neither blocks nor joins the held-out release after the analysis code changed

Design principles:
  - Identity binds the coordinates of the evaluation grid; raw invalid predictions retain truthful evidence

This module does NOT:
  - Train models or authorize canonical-source cleanup
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pytest
import torch
from support import transient_evaluation
from support.scaling import model_inputs, tensorizer_spec
from support.synthetic_task import synthetic_split_payload
from torch import nn

from src import common, datasets, domain
from src.analysis import classical_solvers
from src.analysis.artifacts import analysis_artifact_classical as classical_cases
from src.analysis.artifacts import analysis_artifact_contracts as artifact_contracts
from src.analysis.artifacts import analysis_artifact_performance as artifact_performance
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.artifacts import analysis_artifact_service as artifact_service
from src.analysis.artifacts import analysis_artifact_timing as artifact_timing
from src.analysis.artifacts import analysis_artifact_transient as artifact_generator
from src.analysis.evaluation import evaluation_artifact_loader as artifact_loader
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract
from src.analysis.evaluation import evaluation_tables
from src.analysis.evaluation import evaluation_transient_artifact as artifact
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.analysis.evaluation import evaluation_transient_session as transient_session
from src.analysis.evaluation import evaluation_transient_validity as transient_validity
from src.domain.physics import domain_physics_transient_drying as physics
from src.learning.inference import learning_inference_transient as inference

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

# Strict package case IDs name the per-case NPZ files.
_CASE_ID = "lentil__case_0001__000000000001"
_CASE_B = "lentil__case_0002__000000000002"
# The trained 1 h step every built fixture role is evaluated at.
_STEP = artifact_plan.EvaluationStep(1.0, "trained_step")


def _static() -> np.ndarray:
    """Return the compact 2x2 static conditioning of the stored-case fixture."""
    static = np.zeros((7, 2, 2), dtype=np.float32)
    static[0], static[1] = np.meshgrid(
        np.asarray([0.0, 1.0], dtype=np.float32),
        np.asarray([0.0, 1.0], dtype=np.float32),
    )
    static[2] = 1.0
    static[3] = 0.5
    static[4] = 101325.0
    static[5] = 0.4
    static[6] = 100.0
    return static


def _stored_case(*, exact_stop_time: float | None = None) -> datasets.contracts.transient.StoredTransientCase:
    """Return one stored hourly case with four regular states to 3 h and an optional exact stop."""
    states = np.zeros((4, 4, 2, 2), dtype=np.float32)
    for index in range(4):
        states[index, 0] = 300.0 + index
        states[index, 1] = 0.5
        states[index, 2] = 12.0 - index
        states[index, 3] = 10.0 - index
    end = 3.0 if exact_stop_time is None else exact_stop_time
    schedule = domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, end]), np.asarray([[300.0, 0.01], [320.0, 0.02]]))
    return datasets.contracts.transient.StoredTransientCase(
        package_case_id=_CASE_ID,
        states=states,
        state_time=np.arange(4, dtype=np.float64),
        stored_interval_h=1.0,
        static=_static(),
        scalars=np.asarray([1.0, 0.5, 0.25, 25000.0, 1.0, 0.01, 1.0, 0.2, 1000.0], dtype=np.float32),
        T_amb=290.0,
        schedule=schedule,
        exact_stop_time=exact_stop_time,
        exact_stop_state=None if exact_stop_time is None else states[-1].copy(),
    )


def _admitted_source(stored: datasets.contracts.transient.StoredTransientCase, **evidence: Any) -> SimpleNamespace:
    """Return an admitted Source of ``stored`` at 0.8 m depth; its source air rises from 290 to 300 K at half the schedule, then falls to 295 K."""
    payload = {
        "schedule_diagnostics": {
            "source_air_temperature_K": [290.0, 300.0, 295.0],
            "conversion_pressure": {"value": 101325.0},
            "boundary_handoff": {"canonical_regular_grid": {"start_h": 0.0, "stop_h": float(stored.schedule.times_h[-1]), "node_count": 3}},
        },
        "spatial_diagnostics": {"geometry": {"Lz": 0.8}},
    }
    return SimpleNamespace(case=SimpleNamespace(metadata_payload=lambda: payload, material_family="lentil"), **evidence)


def _measured_source(stored: datasets.contracts.transient.StoredTransientCase) -> Any:
    """Return a stored case with the conditions the generator assembles for its practical measures."""
    return stored, artifact_generator.case_conditions(_admitted_source(stored), stored)


def test_case_conditions_read_flow_and_gauge_pressure_and_keep_the_nodes_of_the_inlet_and_of_the_source_air() -> None:
    """
    On an inlet row of 1 m the velocity rises from 0.1 to 0.3 m/s and the pressure from 50 to 150 Pa: 0.16 m^3/s and 100 Pa at 0.8 m depth.

    The start-up ramp to 2 h replaces the knot at 1.5 h, where the recorded source air turns: the turn stays, and each temperature is
    interpolated at the nodes of the other.
    """
    stored = _stored_case()
    static = _static()
    static[artifact.STATIC_ORDER.index("v"), 0] = [0.1, 0.3]
    static[artifact.STATIC_ORDER.index("p"), 0] = [50.0, 150.0]
    schedule = domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, 2.0, 3.0]), np.asarray([[300.0, 0.01], [308.0, 0.014], [320.0, 0.02]]))
    conditions = artifact_generator.case_conditions(_admitted_source(stored), replace(stored, static=static, schedule=schedule))
    assert conditions.volume_flow == pytest.approx(0.16)
    assert conditions.gauge_pressure == pytest.approx(100.0)
    np.testing.assert_allclose(conditions.hours, [0.0, 1.5, 2.0, 3.0])
    np.testing.assert_allclose(conditions.T_source, [290.0, 300.0, 300.0 - 5.0 / 3.0, 295.0])
    np.testing.assert_allclose(conditions.T_in, [300.0, 306.0, 308.0, 320.0])
    np.testing.assert_allclose(conditions.omega_in, [0.01, 0.013, 0.014, 0.02])
    assert conditions.f_surf == 0.25


def _completion(*fractions: float, stop_h: float | None = None) -> dict[str, Any]:
    """Return the completion record of the target 0.5 for hourly wet fractions, the last of them at the exact stop ``stop_h`` if one is given."""
    times = np.arange(len(fractions) - (stop_h is not None), dtype=np.float64)
    end = float(times[-1]) if stop_h is None else stop_h
    build = datasets.contracts.transient.build_completion_record
    return build(times, stop_h, np.asarray(fractions), limit=0.5, physical_duration_hours=end, final_wet_fraction=fractions[-1])


def _role(*case_ids: str, **changes: Any) -> artifact_plan.ArtifactRolePlan:
    """Return the ID role of one Dataset that holds ``case_ids``, evaluated at the trained step."""
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset", "index_digest": "a" * 64},),
        case_ids_by_source=(case_ids,),
        membership_digests=("b" * 64,),
        evaluation_step=_STEP,
    )
    return replace(role, **changes)


def _evaluation_case(dataset_role: Any = "id", *, exact_stop_time: float | None = None) -> rollout.TransientEvaluationCase:
    """Return the stored fixture case on the 1 h chain of a trained step."""
    metadata = {"material_family": "lentil", "source_batch_id": "batch"}
    stored = _stored_case(exact_stop_time=exact_stop_time)
    return rollout.assemble_transient_evaluation_case(stored, time_step_h=1.0, step_mode="trained_step", dataset_role=dataset_role, metadata=metadata)


def _dataset_identity(source_dataset_id: str = "transient_dataset") -> dict[str, Any]:
    """Return the exact per-case Dataset identity the transient producer persists."""
    return {
        "artifact_dataset_name": "transient_dataset",
        "source_dataset_id": source_dataset_id,
        "saved_membership_digests": ["b" * 64],
        "source_index_digest": "a" * 64,
    }


def _identity() -> dict[str, Any]:
    return {
        "case_id": _CASE_ID,
        "dataset_identity": _dataset_identity(),
        "dataset_role": "id",
        "evaluation_assignment": None,
        "material_family": "lentil",
        "simulation_identity": {"simulation_case_id": "case", "source_batch_id": "batch"},
        "model_kind": "rno",
        "model_parameters": {"hidden_channels": 8},
        "output_form": "increment",
        "nonnegative_water": False,
        "checkpoint_identity": {"sha256": "b" * 64},
        "model_inputs": model_inputs(),
        "boundary_representation": "both_interval_endpoints_with_startup_support",
        "scaling_identity": {"semantic_digest": "c" * 64, "horizon_hours": 168.0, "tensorizer": tensorizer_spec().as_dict()},
        "spatial_representation": artifact.build_transient_spatial_identity(_static()),
        "training_airflow_source": "comsol_reference",
        "inference_airflow_source": "comsol_reference",
        "stage_identity": {"stage": "b", "comparison_arm": "b"},
        "training_strategy": "rollout",
        "curriculum_identity": {"active_stage": 0},
        "parent_checkpoint": {"source_checkpoint_sha256": "e" * 64},
        "stage_a_handoff": {"source_checkpoint_sha256": "e" * 64},
        "matched_compute_manifest": {"planned": {}, "actual": {}},
        "pt_payload_identity": "a" * 64,
        "evaluation_config_identity": "d" * 64,
        "timing_evidence_identity": "f" * 64,
        "evaluation_step": {"time_step_h": 1.0, "step_mode": "trained_step", "stored_interval_h": 1.0},
    }


def _prediction_fields(
    *,
    predicted_states: np.ndarray,
    predicted_increments: np.ndarray,
    physical_times: np.ndarray,
    mode: artifact.EvaluationMode,
    origin_index: int,
) -> dict[str, Any]:
    """Build one internally consistent compact prediction diagnostic payload."""
    scaled_outputs = np.ascontiguousarray(predicted_increments, dtype=np.float32)
    availability = np.ones(predicted_increments.shape[0], dtype=bool)
    predicted_next = np.ascontiguousarray(predicted_states[1:], dtype=np.float32)
    return {
        "predicted_increments": scaled_outputs,
        "scaled_model_outputs": scaled_outputs,
        "prediction_available": availability,
        "prediction_nonfinite_mask": ~np.isfinite(predicted_next),
        "prediction_physical_invalid_mask": (transient_validity.prediction_physical_invalid_mask(predicted_next)),
        "prediction_validity": transient_validity.build_prediction_validity(
            scaled_model_outputs=scaled_outputs,
            decoded_physical_increments=scaled_outputs,
            reconstructed_states=predicted_next,
            prediction_available=availability,
            physical_times=physical_times,
            mode=mode,
            origin_index=origin_index,
        ),
    }


def _context() -> inference.TransientInferenceContext:
    return inference.TransientInferenceContext(
        model=nn.Identity(),
        tensorizer=cast("Any", object()),
        scaling=cast(
            "Any",
            SimpleNamespace(
                spatial_shape=(2, 2),
                regular_horizon=168.0,
                device=torch.device("cpu"),
            ),
        ),
        device=torch.device("cpu"),
        model_kind="rno",
        precision="float32",
        training_spatial_shape=(2, 2),
        evaluation_spatial_shape=(2, 2),
        architecture_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        scaling_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        trained_steps_h=(1.0,),
    )


def _checked(record: artifact.TransientSequenceRecord) -> artifact.TransientSequenceRecord:
    """Return a record that passes the check of the writer."""
    record.validate()
    return record


def _stager(
    root: Path, *, dataset_name: str = "transient_dataset", dataset_role: Any = "id", **identity: Any
) -> artifact.TransientSequenceArtifactStager:
    """Open the stage ``root`` under the resume identity ``identity``."""
    return artifact.TransientSequenceArtifactStager(root, dataset_name=dataset_name, dataset_role=dataset_role, resume_identity=identity)


def _write_artifact(
    root: Path,
    records: Sequence[artifact.TransientSequenceRecord],
    *,
    unavailable: Sequence[artifact.UnavailableHorizon] = (),
    provenance: Mapping[str, Any] | None = None,
    **stage: Any,
) -> artifact.TransientSequenceArtifactIndex:
    """Write records through the stager, one case after the other, and return the index of the finalized artifact."""
    stager = _stager(root, **stage)
    case_ids = tuple(dict.fromkeys(record.case_id for record in records))
    for case_id in case_ids:
        stager.write_case(
            [record for record in records if record.case_id == case_id],
            unavailable_horizons=[item for item in unavailable if item.case_id == case_id],
        )
    return stager.finalize(provenance=_cache_test_provenance() if provenance is None else provenance, case_ids=case_ids)


def _loaded_records(root: Path) -> list[artifact.TransientSequenceRecord]:
    """Return every record of a stored artifact, in the order of its table."""
    index = artifact.load_transient_sequence_artifact_index(root)
    records = list(index.records())
    index.close()
    return records


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        pytest.param({"dataset_backend": "pt_shards"}, "unexpected \\['dataset_backend'\\]", id="another-schema"),
        pytest.param({"case_id": _CASE_B}, "contradicts its case", id="another-case"),
        pytest.param({"spatial_representation": {"grid_identity_sha256": "0" * 64}}, "or its grid", id="another-grid"),
        pytest.param({"evaluation_assignment": {"dataset_id": "transient_dataset", "role": "id"}}, "OOD assignment", id="assignment-of-the-id-role"),
        pytest.param({"model_inputs": {**model_inputs(), "kinetics": "rates"}}, "tensorizer", id="inputs-other-than-the-scaling"),
        pytest.param({"curriculum_identity": None}, "curriculum_identity", id="stage-b-without-curriculum"),
        pytest.param({"stage_identity": {"stage": "a", "comparison_arm": "a0"}}, "curriculum_identity", id="stage-a-with-curriculum"),
    ],
)
def test_a_write_refuses_a_record_with_the_identity_of_another_one(change: dict[str, Any], refusal: str) -> None:
    """A record names its own case, role, grid and inputs, and a curriculum exactly for Stage B, which alone draws rollout horizons."""
    record = _cache_test_record(_CASE_ID, mode="autonomous_full")
    with pytest.raises(artifact.TransientSequenceArtifactError, match=refusal):
        _checked(replace(record, identity={**record.identity, **change}))
    stage_a = {"stage_identity": {"stage": "a", "comparison_arm": "a0"}, "curriculum_identity": None}
    _checked(replace(record, identity={**record.identity, **stage_a}))


def test_base_identity_distinguishes_qualified_package_and_local_generation_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use admitted scientific metadata alongside the immutable Source selector."""
    qualified = "transient_drying__chickpea__natural__case_0001"
    case = SimpleNamespace(
        case_id=qualified,
        metadata={
            "dataset_id": "transient_dataset",
            "material_family": "chickpea",
            "source_batch_id": "batch",
        },
        static_conditioning=_static(),
        evaluation_step={"time_step_h": 1.0, "step_mode": "trained_step", "stored_interval_h": 1.0},
    )
    role = _role(qualified)
    model_inputs = {"pressure": False, "equilibrium_distance": True, "kinetics": "rates"}
    task = SimpleNamespace(training_airflow_source="comsol_reference")
    scaling = SimpleNamespace(
        digest="c" * 64,
        spatial_shape=(2, 2),
        horizon=168.0,
        preprocessing={"tensorizer": {"model_inputs": model_inputs}},
    )
    monkeypatch.setattr(
        artifact_generator.experiments.config.loader,
        "validate_resolved_task_contract",
        lambda _config: task,
    )
    monkeypatch.setattr(
        artifact_generator.datasets.preprocessing.normalization.TrainScaling,
        "from_state_dict",
        lambda _state: scaling,
    )
    monkeypatch.setattr(
        artifact_generator,
        "_lineage",
        lambda _completed: {
            "stage_identity": {"stage": "a", "comparison_arm": "a0"},
            "training_strategy": "teacher_forced",
            "curriculum_identity": None,  # teacher-forced Stage A draws no rollout horizon
            "parent_checkpoint": {"source_checkpoint_sha256": "d" * 64},
            "stage_a_handoff": {"source_checkpoint_sha256": "d" * 64},
            "matched_compute_manifest": {"planned": {}, "actual": {}},
        },
    )
    monkeypatch.setattr(
        artifact_generator.sequence_artifact,
        "evaluation_protocol_identity",
        lambda _evaluation, **_step: "e" * 64,
    )
    completed = {
        "config": {
            "model_inputs": model_inputs,
            "model": {"kind": "uno", "output": "state", "nonnegative_water": True, "params": {"hidden_channels": 8}},
            "evaluation": {},
        },
        "normalizer_state": {},
        "normalizer_sha256": "f" * 64,
        "checkpoint_identity": {"epoch": 1},
        "selected_checkpoint_sha256": "1" * 64,
        "selected_checkpoint_epoch": 1,
    }
    canonical = {
        "source": {
            "simulation_case_id": "2" * 64,
            "case_input_id": "3" * 64,
            "case_id": "case_0001",
        },
        "meta": {
            "simulation_profile": "transient_drying",
            "template_sha256": "4" * 64,
        },
    }
    identity = artifact_generator._base_identity(
        completed=completed,
        role=role,
        case=cast("Any", case),
        canonical=canonical,
        pt_identity="a" * 64,
        runtime_identity={"scientific_solver_seconds": 1.0},
    )

    assert identity["case_id"] == qualified
    assert identity["model_inputs"] == model_inputs
    assert identity["simulation_identity"]["package_case_id"] == qualified
    assert identity["simulation_identity"]["generation_case_id"] == "case_0001"
    assert identity["simulation_identity"]["simulation_profile"] == "transient_drying"
    assert identity["simulation_identity"]["template_sha256"] == "4" * 64
    assert (identity["output_form"], identity["nonnegative_water"]) == ("state", True)


def test_transient_artifact_reopens_exact_manifest_source_without_terminal_parent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Bind a selected package case to its exact Source selector and design, and refuse another clock, Source or design."""
    package_case_id = "transient_drying__lentil__natural__case_0001"
    source = {
        "schema_kind": "generation_source_case_reference",
        "task": "transient_drying",
        "campaign_name": "campaign-1",
        "campaign_digest": "a" * 64,
        "material_family": "lentil",
        "case_id": "case_0001",
        "case_input_id": "b" * 64,
        "simulation_case_id": "c" * 64,
        "case_hdf5_sha256": "d" * 64,
        "source_batch_id": "batch-1",
        "case_hdf5_relative": "01_generation/transient_drying/campaign-1/materials/lentil/case_0001/case.h5",
    }
    design = {"origin": "replacement", "candidate_position": 2}
    manifest = {"source_case_identities": [{"package_case_id": package_case_id, "source": source, "design": design}]}
    admitted = SimpleNamespace(source_identity=source, design_provenance=design)
    calls: list[dict[str, Any]] = []

    def load_evidence(task: str, dataset_id: str, **_kwargs: Any) -> dict[str, Any]:
        if (task, dataset_id) != ("transient_drying", "transient_dataset"):
            pytest.fail("wrong package")
        return manifest

    monkeypatch.setattr(artifact_plan.datasets.packages, "load_package_manifest_evidence", load_evidence)

    def resolve(_task: str, selector: dict[str, Any], **_kwargs: Any) -> Any:
        calls.append(selector)
        return admitted

    monkeypatch.setattr(artifact_plan.generation.publication.catalog, "resolve_raw_case_reference", resolve)
    role = _role(package_case_id)
    sources = artifact_plan.generation_case_sources(role, task="transient_drying", storage_root=tmp_path)
    assert sources == {package_case_id: admitted}
    assert calls == [{key: source[key] for key in artifact_plan._SOURCE_SELECTOR_KEYS}]

    canonical = {"stored_case": _stored_case(), "runtime": {"scientific_solver_seconds": 1.0}}
    monkeypatch.setattr(
        artifact_generator.generated_batch,
        "interpret_admitted_transient_source_case",
        lambda value, **_kwargs: canonical if value is admitted else pytest.fail("wrong admitted case"),
    )
    dataset_case = _stored_case()
    case_record = {
        "source_hdf5_sha256": source["case_hdf5_sha256"],
        "case_input_id": source["case_input_id"],
        "simulation_case_id": source["simulation_case_id"],
        "source_batch_id": source["source_batch_id"],
        "source_relative_path": source["case_hdf5_relative"],
    }
    interpreted, runtime = artifact_generator.canonical_case_evidence(
        dataset_case,
        package_case_id=package_case_id,
        case_record=case_record,
        generation_sources=sources,
    )
    assert interpreted is canonical
    assert runtime == canonical["runtime"]
    with pytest.raises(RuntimeError, match="stored clock and exact stop disagree"):
        artifact_generator.canonical_case_evidence(
            _stored_case(exact_stop_time=3.5),
            package_case_id=package_case_id,
            case_record=case_record,
            generation_sources=sources,
        )
    with pytest.raises(ValueError, match="contradicts its admitted Source identity"):
        artifact_generator.canonical_case_evidence(
            dataset_case,
            package_case_id=package_case_id,
            case_record={**case_record, "simulation_case_id": "different"},
            generation_sources=sources,
        )
    admitted.design_provenance = {"origin": "primary"}
    with pytest.raises(ValueError, match="design evidence drifted"):
        artifact_plan.generation_case_sources(role, task="transient_drying", storage_root=tmp_path)


def test_transient_artifact_projects_generation_target_completion() -> None:
    """Exclude canonical moisture context from the completion record, admitted only when it agrees with its own series."""
    generation_completion = _completion(0.9, 0.8, 0.7, 0.6, 0.4, stop_h=3.5)
    canonical_completion = {
        **generation_completion,
        "final_bulk_moisture_wb": 0.11,
        "target_moisture_wb": 0.12,
    }

    with pytest.raises(ValueError, match="completion-record contract"):
        rollout._admit_canonical_target_completion(  # pyright: ignore[reportPrivateUsage]
            canonical_completion,
            expected_limit=0.5,
        )

    projected = artifact_generator._generation_target_completion(canonical_completion)

    assert projected == generation_completion
    admitted = rollout._admit_canonical_target_completion(  # pyright: ignore[reportPrivateUsage]
        projected,
        expected_limit=0.5,
    )
    assert (admitted.physical_duration_hours, admitted.time_to_target_hours) == (3.5, 3.25)
    assert canonical_completion["final_bulk_moisture_wb"] == pytest.approx(0.11)
    # A target time taken at the stop contradicts the record's own series.
    with pytest.raises(ValueError, match="disagree"):
        rollout._admit_canonical_target_completion(  # pyright: ignore[reportPrivateUsage]
            {**generation_completion, "time_to_target_hours": 3.5, "stop_offset_hours": 0.0},
            expected_limit=0.5,
        )
    # Generation publishes a final fraction that round-off puts up to 4 ULP above one: the record of that wet bed is admitted unchanged.
    above_one = 1.0 + 4.0 * math.ulp(1.0)
    wet = rollout._admit_canonical_target_completion(_completion(0.9, above_one), expected_limit=0.5)  # pyright: ignore[reportPrivateUsage]
    assert wet.final_wet_fraction == above_one


def test_artifact_metric_statistics_cover_every_predicted_state_and_the_endpoint_on_the_full_grid() -> None:
    """The cumulative scope sums the physical statistics of both predicted states, the endpoint scope only the last one."""
    reference = np.zeros((3, 4, *transient_evaluation.GRID_SHAPE), dtype=np.float32)
    reference[:, 0] = 300.0
    reference[:, 1] = 0.5
    reference[:, 2:] = 1.0
    predicted = reference.copy()
    predicted[1:, 0] += np.asarray([1.0, 3.0], dtype=np.float32)[:, None, None]
    record = SimpleNamespace(
        predicted_states=predicted,
        reference_states=reference,
        scalar_conditioning=np.asarray([1.0, 0.5, 0.25], dtype=np.float32),
        static_conditioning=transient_evaluation.static_conditioning(),
        available_horizon=2,
        prediction_available=np.ones(2, dtype=bool),
    )

    statistics = artifact_generator._record_metric_statistics(cast("Any", record))

    assert statistics["cumulative"]["available"] is True
    assert statistics["endpoint"]["available"] is True
    cases = {
        scope: artifact_generator.transient_metrics.TransientMetricAccumulator.from_state_dict(
            cast("dict[str, Any]", statistics[scope]["statistics"])
        ).case_statistics("case", "lentil")
        for scope in ("cumulative", "endpoint")
    }
    cells = transient_evaluation.GRID_SHAPE[0] * transient_evaluation.GRID_SHAPE[1]
    assert (cases["cumulative"].sums[0, 0], cases["endpoint"].sums[0, 0]) == (2 * cells, cells)
    assert cases["cumulative"].errors().field_mse["T"] == pytest.approx((1.0 + 9.0) / 2.0)
    assert cases["endpoint"].errors().field_mse["T"] == pytest.approx(9.0)


def test_protocol_identity_covers_complete_transient_evaluation_configuration() -> None:
    """Distinguish equal objective labels with different persisted protocol settings."""
    objective = {"id": "normalized_drying_group_macro_rmse"}
    step = {"time_step_h": 1.0, "step_mode": "trained_step"}
    first = artifact.evaluation_protocol_identity({"objective": objective, "rollout": {"origins": "early"}}, evaluation_step=step)
    second = artifact.evaluation_protocol_identity({"objective": objective, "rollout": {"origins": "all"}}, evaluation_step=step)
    assert first != second


def test_scoped_role_selection_preserves_saved_order_and_rejects_unknown_cases() -> None:
    """Keep disposable case selection bounded to exact saved role membership."""
    role = _role(
        source_dataset_ids=("additional-a", "additional-b"),
        source_identities=({"dataset_id": "additional-a"}, {"dataset_id": "additional-b"}),
        case_ids_by_source=(("case-a", "case-b"), ("case-c",)),
        membership_digests=("a" * 64, "b" * 64),
    )

    selected = artifact_generator.select_transient_role_cases(role, ("case-c", "case-a"))

    assert selected.case_ids_by_source == (("case-a",), ("case-c",))
    assert selected.membership_digests == role.membership_digests
    with pytest.raises(ValueError, match="absent from saved"):
        artifact_generator.select_transient_role_cases(role, ("missing",))


def test_scoped_dataset_load_checks_the_fixed_partition_against_the_full_saved_membership(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept a valid one-case subset of a two-case part, because only the full saved membership is held to the manifest partition."""
    saved = _role(_CASE_ID, _CASE_B)
    binding = SimpleNamespace(
        dataset_id="transient_dataset",
        case_partition={"id_test": [_CASE_ID, _CASE_B]},
        split_identity=lambda: {"dataset_id": "transient_dataset"},
    )
    representation = SimpleNamespace(spatial_stride=1)

    class Candidate(datasets.runtime.transient.TransientPhysicalDataset):
        """Stand in for a reopened full package: only its manifest binding and payload identity are read."""

        def __init__(self) -> None:
            self.manifest_binding = binding  # type: ignore[assignment]

        @property
        def payload_identity(self) -> dict[str, Any]:
            return {"index_digest": "a" * 64}

        def close(self) -> None:
            pass

    def select(_candidate: object, case_ids: tuple[str, ...]) -> SimpleNamespace:
        # Each stored case holds three hourly states, so a 2 h step has one transition and a 4 h step none.
        cases = [{"package_case_id": case_id, "stored_state_count": 3} for case_id in case_ids]
        return SimpleNamespace(
            payload={"cases": cases},
            stored_case_ids=case_ids,
            stored_interval_h=1.0,
            spatial_representation=lambda: representation,
            close=lambda: None,
        )

    monkeypatch.setattr(datasets.runtime.factory, "create_dataset", lambda _request: Candidate())
    monkeypatch.setattr(datasets.runtime.transient, "select_transient_cases", select)
    scoped = artifact_generator.select_transient_role_cases(saved, (_CASE_B,))

    load = {"storage_root": Path("unused"), "spatial_representation": cast("Any", representation), "time_step_h": 2.0}

    loaded = artifact_generator.load_role_datasets(scoped, saved_role=saved, **load)

    assert [dataset.payload["cases"][0]["package_case_id"] for dataset in loaded] == [_CASE_B]
    with pytest.raises(RuntimeError, match="fixed partition"):
        artifact_generator.load_role_datasets(scoped, saved_role=replace(saved, case_ids_by_source=((_CASE_ID,),)), **load)
    # A saved case without one transition at the evaluated step refuses the role and is named, never dropped.
    with pytest.raises(ValueError, match=rf"end before one model step of 4.0 h: \['{_CASE_B}'\]"):
        artifact_generator.load_role_datasets(scoped, saved_role=saved, **{**load, "time_step_h": 4.0})


def test_artifact_evaluation_grid_is_always_the_full_canonical_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reconcile stride-two Training evidence from the admitted split; artifact inference always runs on the full grid."""
    monkeypatch.setattr(
        artifact_generator.datasets.preprocessing.normalization.TrainScaling, "from_state_dict", lambda _state: SimpleNamespace(spatial_shape=(3, 4))
    )
    view = {"spatial_stride": 2, "canonical_ny": 5, "canonical_nx": 7, "effective_ny": 3, "effective_nx": 4}
    completed = {
        "config": {
            "task": "transient_drying",
            "data": {"spatial_stride": 2},
            "training": {"stage": "b", "comparison_arm": "b"},
        },
        "split_indices": synthetic_split_payload("transient_drying", spatial_view=view),
        "normalizer_state": {},
    }

    training, evaluation = artifact_generator.resolve_transient_artifact_spatial_representations(completed)

    assert training.spatial_stride == 2
    assert training.represented_shape == (3, 4)
    assert evaluation.spatial_stride == 1
    assert evaluation.represented_shape == (5, 7)
    monkeypatch.setattr(
        artifact_generator.datasets.preprocessing.normalization.TrainScaling, "from_state_dict", lambda _state: SimpleNamespace(spatial_shape=(5, 7))
    )
    with pytest.raises(ValueError, match="fitted scaling shape"):
        artifact_generator.resolve_transient_artifact_spatial_representations(completed)


def test_grid_identity_distinguishes_equal_shapes_with_different_coordinates() -> None:
    """The one grid identity of a case follows its coordinates, not its shape alone nor any other static field."""
    static = _static()
    shifted, other_field = static.copy(), static.copy()
    shifted[artifact.STATIC_ORDER.index("x"), 1, 1] += 0.125
    other_field[artifact.STATIC_ORDER.index("eps_bed")] += 0.125
    identity, moved, same_grid = (artifact.build_transient_spatial_identity(values) for values in (static, shifted, other_field))
    assert identity == same_grid
    assert identity != moved


def test_default_geometric_horizons_are_exact_transition_contracts() -> None:
    """Derive field order from Dataset ownership and retain mandated horizons."""
    contract = datasets.contracts.transient.TRANSIENT_STEP_CONTRACT
    assert tuple(field.name for field in contract.dynamic_state) == artifact.STATE_ORDER
    assert tuple(field.name for field in contract.static_spatial_conditioning) == artifact.STATIC_ORDER
    assert tuple(field.name for field in contract.step_boundary_conditioning) == artifact.BOUNDARY_ORDER
    assert tuple(field.name for field in contract.scalar_conditioning) == artifact.SCALAR_ORDER
    assert artifact.FIXED_HORIZONS_H == (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
    process_policy = artifact_generator._process_diagnostic_policy()
    assert process_policy["bulk_moisture"]["available"] is True
    # The artifact records the growth factor the stability diagnostic applies, whatever its value.
    diagnostic = inspect.signature(artifact_generator.transient_metrics.derive_stability_diagnostics)
    assert process_policy["stability_increment_growth_factor"] == diagnostic.parameters["growth_factor"].default
    assert process_policy["mass_balance"]["available"] is False


def test_case_assembly_admits_exactly_the_artifact_dataset_roles() -> None:
    """The rollout assembly shares the artifact's role vocabulary, so both OOD sets are evaluable."""
    for role in ("material_ood", "parameter_ood"):
        assert _evaluation_case(role).dataset_role == role
    with pytest.raises(ValueError, match="needs a role of"):
        _evaluation_case("ood")


def _install_network(
    monkeypatch: pytest.MonkeyPatch,
    next_states: Callable[[torch.Tensor, inference.TransientPreparedRequest], torch.Tensor],
    *,
    teacher_forced: Callable[[torch.Tensor, inference.TransientPreparedRequest], torch.Tensor] | None = None,
    diverges: bool = False,
) -> tuple[list[inference.TransientPreparedRequest], list[object | None]]:
    """
    Replace both inference entry points by one network and return the requests and the initial hidden states of its rollouts.

    ``next_states`` gives the states after every step of a request from the states ``[1, step, channel, Y, X]`` it holds before them, which
    an autonomous rollout repeats from its initial state. ``teacher_forced`` replaces it there; with ``diverges`` a rollout stops after
    its first call. The hidden state after ``n`` reference steps names ``n``.
    """
    requests: list[inference.TransientPreparedRequest] = []
    initial_states: list[object | None] = []

    def timing(request: inference.TransientPreparedRequest, mode: Any, calls: int) -> inference.TransientTiming:
        return inference.TransientTiming(0.02 * calls, "cpu", "float32", mode, calls, request.step_h, request.step_mode)

    def one_step(_context: Any, request: inference.TransientPreparedRequest, *, reference_states: torch.Tensor, capture: Any = ()) -> Any:
        predicted = (teacher_forced or next_states)(reference_states, request)
        return inference.TransientTeacherForcedResult(
            next_states=predicted,
            scaled_deltas=torch.zeros_like(predicted),
            output_form="increment",
            decoded_deltas=predicted - reference_states,
            step_seconds=(0.01,) * request.length,
            timing=timing(request, "one_step", request.length),
            captured_hidden={origin: f"state after {origin} transitions" if origin else None for origin in capture},
        )

    def autonomous(_context: Any, request: inference.TransientPreparedRequest, *, initial_hidden: object | None = None) -> Any:
        requests.append(request)
        initial_states.append(initial_hidden)
        predicted = next_states(request.state[:, None].repeat(1, request.length, 1, 1, 1), request)
        decoded = predicted - torch.cat((request.state[:, None], predicted[:, :-1]), dim=1)
        available = torch.ones((1, request.length), dtype=torch.bool)
        available[:, 1:] = not diverges
        return inference.TransientRolloutResult(
            states=predicted,
            scaled_deltas=predicted.clone() if diverges else torch.zeros_like(predicted),
            output_form="increment",
            timing=timing(request, "autonomous_rollout", 1 if diverges else request.length),
            decoded_deltas=predicted.clone() if diverges else decoded,
            prediction_available=available,
        )

    monkeypatch.setattr(inference, "teacher_forced_prepared_transient_diagnostic", one_step)
    monkeypatch.setattr(inference, "rollout_prepared_transient_autonomous_diagnostic", autonomous)
    return requests, initial_states


def test_rollout_modes_origins_horizons_conditioning_and_sequence_roundtrip(  # noqa: PLR0915 -- one compact rollout-to-artifact test verifies the complete persistence boundary
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Keep modes, origins, conditioning, availability, and persistence aligned."""
    case = _evaluation_case(exact_stop_time=3.5)

    def warming(before: torch.Tensor, request: inference.TransientPreparedRequest) -> torch.Tensor:
        """Return the states of a bed that warms by 1 K and loses 1 kg/m³ in every step."""
        steps = torch.arange(1.0, request.length + 1.0)[None, :, None, None, None]
        after = before.clone()
        after[:, :, :1] += steps
        after[:, :, 2:] -= steps
        return after

    autonomous_requests, initial_states = _install_network(monkeypatch, warming)
    benchmark = rollout.benchmark_transient_full_rollout(
        _context(),
        case,
        warmup_passes=2,
        repetitions=3,
    )
    assert len(autonomous_requests) == 6
    assert initial_states == [None] * 6  # a benchmarked full rollout starts cold
    assert benchmark.warmup_passes == 2
    assert benchmark.warmed_model_seconds == pytest.approx((0.06, 0.06, 0.06))
    assert all(value > 0.0 for value in benchmark.warmed_prepared_rollout_wall_seconds)
    autonomous_requests.clear()
    initial_states.clear()
    evaluated = rollout.evaluate_transient_case(
        _context(),
        case,
        source=_measured_source(_stored_case(exact_stop_time=3.5)),
        identity=_identity(),
        reference_completion=_completion(0.9, 0.8, 0.7, 0.6, 0.4, stop_h=3.5),
        target_wet_basis=0.05,
        target_fraction_limit=0.5,
    )

    teacher = [record for record in evaluated.records if record.mode == "teacher_forced_one_step"]
    full = [record for record in evaluated.records if record.mode == "autonomous_full"]
    rolling = [record for record in evaluated.records if record.mode == "rolling_origin"]
    assert len(teacher) == 3
    assert len(full) == 1
    assert {(record.origin_index, record.requested_horizon) for record in rolling} == {
        (0, 1.0),
        (0, 2.0),
        (0, "full"),
        (1, 1.0),
        (1, 2.0),
        (1, "full"),
        (2, 1.0),
        (2, "full"),
    }
    # Origins 0, 1 and 2 h leave 3, 2 and 1 calls: the applicable horizons 1 to 128 h beyond them are unavailable.
    assert len(evaluated.unavailable_horizons) == 6 + 6 + 7
    assert {item.reason for item in evaluated.unavailable_horizons} == {"requested_fixed_horizon_exceeds_case_future_support"}
    assert {(item.origin_time_h, item.available_horizon_h) for item in evaluated.unavailable_horizons} == {(0.0, 3.0), (1.0, 2.0), (2.0, 1.0)}
    assert len(autonomous_requests) == 4
    assert [request.boundary.shape[1] for request in autonomous_requests] == [3, 3, 2, 1]
    # The full rollout and the origin at 0 h start cold, every later origin from the state its own reference prefix built.
    assert initial_states == [None, None, "state after 1 transitions", "state after 2 transitions"]
    assert torch.equal(autonomous_requests[-1].boundary[0, 0], torch.from_numpy(case.boundary_conditioning[2]))
    assert full[0].elapsed_physical_time == pytest.approx(3.0)
    # The reference is the persisted completion: its crossing at 3.25 h and its exact stop at 3.5 h lie after the chain's 3 h.
    assert full[0].target["reference_available"] is True
    assert full[0].target["reference_evidence_scope"] == "canonical_completed_case"
    assert full[0].target["reference_reached"] is True
    assert full[0].target["reference_time_to_target"] == 3.25
    assert full[0].target["reference_final_time"] == pytest.approx(3.5)
    assert 3.5 not in full[0].physical_times
    assert full[0].target["predicted_censored"] is True
    assert full[0].target["predicted_final_time"] == pytest.approx(3.0)
    assert all(
        record.target["reference_evidence_scope"] == "unavailable_partial_interval" and record.target["reference_available"] is False
        for record in (*teacher, *rolling)
    )
    assert all(record.target["target_moisture_wb"] == pytest.approx(0.05) for record in evaluated.records)
    without_moisture_target = {name: value for name, value in full[0].target.items() if name != "target_moisture_wb"}
    with pytest.raises(artifact.TransientSequenceArtifactError, match=r"missing \['target_moisture_wb'\]"):
        _checked(replace(full[0], target=without_moisture_target))
    with pytest.raises(artifact.TransientSequenceArtifactError, match="first linearly interpolated crossing; rebuild"):
        _checked(replace(full[0], target={**full[0].target, "criterion": "noncanonical"}))
    # The completed reference and the measures belong to the full rollout alone; its reference ends on the stored clock or its stop.
    measures = full[0].target["measures"]
    for record, changed, refusal in (
        (rolling[0], {"measures": measures}, "Exactly the full-autonomous record"),
        (full[0], {"measures": None}, "Exactly the full-autonomous record"),
        (full[0], {"measures": {**measures, "predicted": {**measures["predicted"], "end_h": 1.0}}}, "at that side's own end"),
        (full[0], {"reference_final_time": 4.5}, "last stored time or exact stop"),
    ):
        with pytest.raises(artifact.TransientSequenceArtifactError, match=refusal):
            _checked(replace(record, target={**record.target, **changed}))
    invalid_times = full[0].physical_times.copy()
    invalid_times[1] = invalid_times[0]
    with pytest.raises(artifact.TransientSequenceArtifactError, match="zero-offset chain of the evaluated step"):
        _checked(replace(full[0], physical_times=invalid_times))

    with pytest.raises(ValueError, match="unique available records"):
        _stager(tmp_path / "duplicate").write_case((full[0], full[0]))

    stored = _write_artifact(tmp_path / "artifact", evaluated.records, unavailable=evaluated.unavailable_horizons)
    assert stored.identity_sha256
    assert len(stored.summaries) == len(evaluated.records)
    assert stored.unavailable_horizons == tuple(item.as_dict() for item in evaluated.unavailable_horizons)
    assert stored.summaries[0].identity["checkpoint_identity"] == {"sha256": "b" * 64}
    stored_full = next(record for record in stored.summaries if record.mode == "autonomous_full")
    assert stored_full.target["reference_time_to_target"] == 3.25
    assert all(summary.target["target_moisture_wb"] == pytest.approx(0.05) for summary in stored.summaries)
    artifact_timing.write_stage_timing(tmp_path / "artifact", {"report": {"measured": True}})
    with_timing = artifact.load_transient_sequence_artifact_index(tmp_path / "artifact")
    assert with_timing.identity_sha256 == stored.identity_sha256
    assert with_timing.provenance["timing"]["report"] == {"measured": True}
    assert len(tuple((tmp_path / "artifact" / "npz").glob("*.npz"))) == 1
    persisted_rows = pd.read_parquet(tmp_path / "artifact" / "artifacts.parquet")
    assert len(set(persisted_rows["payload_path"])) == 1
    for origin in (0, 1, 2):
        rolling = persisted_rows[(persisted_rows["mode"] == "rolling_origin") & (persisted_rows["origin_index"] == origin)]
        assert len(set(rolling["chain_id"])) == 1

    artifact_root = tmp_path / "artifact"
    calls: list[str] = []
    payload_loads: list[str] = []
    original_loader = artifact._record_from_row
    original_np_load = artifact.np.load

    def counted_np_load(*args: Any, **kwargs: Any) -> Any:
        payload_loads.append(str(args[0]))
        return original_np_load(*args, **kwargs)

    monkeypatch.setattr(artifact.np, "load", counted_np_load)

    def counted_loader(row: Any, payload: Any) -> artifact.TransientSequenceRecord:
        calls.append(str(row["record_id"]))
        return original_loader(row, payload)

    monkeypatch.setattr(artifact, "_record_from_row", counted_loader)
    indexed = artifact.load_transient_sequence_artifact_index(tmp_path / "artifact")
    payload_path = tmp_path / "artifact" / persisted_rows["payload_path"].iloc[0]
    assert indexed.case_ids == (_CASE_ID,)
    assert indexed.cache_size == 0
    assert calls == []
    selected_case = indexed.records(case_id=_CASE_ID)
    assert len(selected_case) == len(evaluated.records)
    assert len(calls) == len(evaluated.records)
    assert payload_loads == [str(payload_path)]
    assert indexed.cache_size == 1

    with original_np_load(payload_path, allow_pickle=False) as loaded_payload:
        corrupted_payload = {name: loaded_payload[name] for name in loaded_payload.files}

    np.savez_compressed(payload_path, **corrupted_payload, unexpected=np.asarray([1]))
    reloaded = artifact.load_transient_sequence_artifact_index(artifact_root)  # same path set: the index is admitted, the bytes are checked on open
    with pytest.raises(artifact.TransientSequenceArtifactError, match="digest changed"):
        reloaded.records(case_id=_CASE_ID)

    with pytest.raises(ValueError, match="sequence inventory"):
        artifact_generator._validate_sequence_inventory(
            tuple(record for record in stored.summaries if record.mode != "autonomous_full"),
            stored.unavailable_horizons,
            expected_cases={_CASE_ID},
            dataset_role="id",
            evaluation_step=artifact_plan.EvaluationStep(1.0, "trained_step"),
        )
    # The complete inventory is admitted at its own step.
    artifact_generator._validate_sequence_inventory(
        stored.summaries,
        stored.unavailable_horizons,
        expected_cases={_CASE_ID},
        dataset_role="id",
        evaluation_step=artifact_plan.EvaluationStep(1.0, "trained_step"),
    )


def _evaluate_exact_prediction(
    monkeypatch: pytest.MonkeyPatch, hourly: tuple[float, ...], stop_fraction: float | None, *, time_step_h: float
) -> artifact.TransientSequenceRecord:
    """
    Return the full rollout, evaluated at ``time_step_h``, of a network that predicts the stored state at every time it evaluates.

    The case is stored hourly to 2 h with the wet fractions ``hourly``, then at an exact stop at 2.5 h with ``stop_fraction``, or without one.
    Its inlet ends with it, so no step follows the reference; its target is a wet fraction of 0.05.
    """
    mode: Any = "trained_step" if time_step_h == 1.0 else "untrained_step"
    stop, fractions = (None, hourly) if stop_fraction is None else (2.5, (*hourly, stop_fraction))
    end, times = stop or 2.0, np.arange(3, dtype=np.float64)
    states = np.zeros((3, 4, 2, 2), dtype=np.float32)
    for index in range(3):
        states[index] = np.asarray([300.0 + index, 0.5, 12.0 - index, 10.0 - index], dtype=np.float32)[:, None, None]
    stored = datasets.contracts.transient.StoredTransientCase(
        package_case_id=_CASE_ID,
        states=states,
        state_time=times,
        stored_interval_h=1.0,
        static=_static(),
        scalars=np.asarray([1.0, 0.5, 0.25, 25000.0, 1.0, 0.01, 1.0, 0.2, 1000.0], dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, end]), np.asarray([[300.0, 0.01], [320.0, 0.02]])),
        exact_stop_time=stop,
        exact_stop_state=None if stop is None else states[-1].copy(),
    )
    case = rollout.assemble_transient_evaluation_case(stored, time_step_h=time_step_h, step_mode=mode, dataset_role="id", metadata={})

    def stored_next(_before: torch.Tensor, request: inference.TransientPreparedRequest) -> torch.Tensor:
        """Return the stored states at the request's next times: a prediction equal to every evaluated state."""
        return torch.from_numpy(states[np.rint(request.t_next.cpu().numpy()[0]).astype(int)])[None]

    def stored_fraction(values: np.ndarray, **_kwargs: Any) -> np.ndarray:
        """Return the stored f_wet_dm of each state, which its temperature of 300 K plus its stored position names."""
        return np.asarray(hourly)[np.rint(values[:, 0, 0, 0] - 300.0).astype(int)]

    _install_network(monkeypatch, stored_next)
    monkeypatch.setattr(rollout, "wet_fraction_series", stored_fraction)
    evaluated = rollout.evaluate_transient_case(
        _context(),
        case,
        source=_measured_source(stored),
        identity={**_identity(), "evaluation_step": case.evaluation_step},
        reference_completion=datasets.contracts.transient.build_completion_record(
            times, stop, np.asarray(fractions), limit=0.05, physical_duration_hours=end, final_wet_fraction=fractions[-1]
        ),
        target_wet_basis=0.12,
        target_fraction_limit=0.05,
    )
    return next(record for record in evaluated.records if record.mode == "autonomous_full")


@pytest.mark.parametrize("hourly", [(1.0, 0.04, 0.03), (1.0, 0.04, 0.08), (1.0, 0.5, 0.08)], ids=["dried", "dried-then-wet-again", "never-dry"])
def test_identical_states_at_identical_times_give_identical_drying_outcomes(monkeypatch: pytest.MonkeyPatch, hourly: tuple[float, ...]) -> None:
    """At the stored interval of a case without an exact stop both sides hold the same samples, so every number of the two agrees to the last bit."""
    target = _evaluate_exact_prediction(monkeypatch, hourly, None, time_step_h=1.0).target
    for name in ("reached", "censored", "time_to_target", "final_gap", "final_time"):
        assert target[f"predicted_{name}"] == target[f"reference_{name}"], name
    assert target["measures"]["predicted"] == target["measures"]["reference"]


@pytest.mark.parametrize(
    ("hourly", "stop_fraction", "reference_time_h", "predicted_time_h"),
    [
        # The limit 0.05 is crossed only between the last regular state and the exact stop: the chain never sees it.
        pytest.param((1.0, 0.08, 0.08), 0.04, 2.375, None, id="reference-crossed-after-the-last-chain-time"),
        # Crossed in the first hour: the 2 h chain interpolates its own crossing between its times 0 and 2 h.
        pytest.param((1.0, 0.04, 0.03), 0.02, 0.95 / 0.96, 2.0 * 0.95 / 0.97, id="crossed-between-chain-times"),
        # Crossed in the first hour, then wet again up to the stop: the reference stays reached with a positive final gap.
        pytest.param((1.0, 0.04, 0.08), 0.08, 0.95 / 0.96, None, id="reference-reached-then-wet-again"),
    ],
)
def test_a_coarser_step_keeps_the_exact_reference_completion_and_crosses_the_prediction_on_its_chain(
    monkeypatch: pytest.MonkeyPatch,
    hourly: tuple[float, ...],
    stop_fraction: float,
    reference_time_h: float,
    predicted_time_h: float | None,
) -> None:
    """
    At a 2 h step over hourly states with an exact stop at 2.5 h, only the prediction is classified at the chain times 0 and 2 h.

    The reference is the persisted completion: its crossing on the full stored series and the exact stop as its final time,
    reached also when it is wet again at the stop. A prediction equal to every evaluated state crosses by linear
    interpolation on its chain, or is censored with the chain's last time as its final time, a lower bound: the difference is
    the error of the step and stays visible.
    """
    full = _evaluate_exact_prediction(monkeypatch, hourly, stop_fraction, time_step_h=2.0)
    target = full.target
    np.testing.assert_array_equal(full.physical_times, [0.0, 2.0])
    assert target["reference_evidence_scope"] == "canonical_completed_case"
    assert (target["reference_reached"], target["reference_censored"], target["reference_final_time"]) == (True, False, 2.5)
    assert target["reference_time_to_target"] == pytest.approx(reference_time_h, rel=0.0, abs=1e-12)
    assert target["reference_final_gap"] == pytest.approx(stop_fraction - 0.05)
    assert target["predicted_evidence_scope"] == "regular_sequence_grid"
    assert (target["predicted_reached"], target["predicted_censored"]) == (predicted_time_h is not None, predicted_time_h is None)
    assert target["predicted_time_to_target"] == (None if predicted_time_h is None else pytest.approx(predicted_time_h))
    assert target["predicted_final_time"] == 2.0
    assert target["predicted_final_gap"] == pytest.approx(hourly[2] - 0.05)
    # Each side runs to its time to target, else the last chain time, as the work of a fan of constant power confirms.
    reference, predicted = (target["measures"][side] for side in ("reference", "predicted"))
    assert (reference["end_h"], predicted["end_h"]) == pytest.approx((reference_time_h, predicted_time_h or 2.0))
    assert predicted["fan_kwh"] / reference["fan_kwh"] == pytest.approx((predicted_time_h or 2.0) / reference_time_h)
    assert reference["moisture_gap_points"] == pytest.approx(-2.0)
    assert predicted["moisture_gap_points"] == pytest.approx(-2.0)


def _evaluate_drying(
    monkeypatch: pytest.MonkeyPatch, later_drop: float, *, first_drop: float = 1.0, switch_h: float = 3.0, schedule_h: float = 8.0
) -> tuple[rollout.TransientRolloutEvaluation, artifact.TransientSequenceRecord]:
    """
    Evaluate a network on the 3 h fixture case, whose reference is dry at 2.75 h and whose inlet is stored to ``schedule_h``.

    The bed loses ``first_drop`` kg/m³ per hour up to ``switch_h`` and ``later_drop`` after it; with the defaults 7.5 kg/m³ of 100 kg/m³ still
    lie above the 5.3 of the target at 3 h. The full rollout is returned too.
    """
    schedule = domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, schedule_h]), np.asarray([[300.0, 0.01], [320.0, 0.02]]))
    stored = replace(_stored_case(), schedule=schedule)
    case = rollout.assemble_transient_evaluation_case(stored, time_step_h=1.0, step_mode="trained_step", dataset_role="id", metadata={})

    def drying(before: torch.Tensor, request: inference.TransientPreparedRequest) -> torch.Tensor:
        """Return the states of a network that dries the bed as described."""
        drops = torch.where(request.t_next[0] > switch_h, later_drop, first_drop).cumsum(0)
        states = before.clone()
        states[:, :, 2:] -= drops[None, :, None, None, None]
        return states

    _install_network(monkeypatch, drying, teacher_forced=lambda before, _request: before.clone())
    evaluated = rollout.evaluate_transient_case(
        _context(),
        case,
        source=_measured_source(stored),
        identity=_identity(),
        reference_completion=_completion(1.0, 1.0, 0.8, 0.4),
        target_wet_basis=0.05,
        target_fraction_limit=0.5,
    )
    return evaluated, next(record for record in evaluated.records if record.mode == "autonomous_full")


@pytest.mark.parametrize(("later_drop", "calls", "drying_time_h", "marked"), [(1.0, 3, 5.5, False), (20.0, 1, 3.5, True)])
def test_a_prediction_slower_than_the_reference_is_measured_to_its_own_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, later_drop: float, calls: int, drying_time_h: float, marked: bool
) -> None:
    """
    The whole bed passes the target between 5 and 6 h, or between 3 and 4 h into negative water, after the reference at 2.75 h.

    Its error is positive, its measures end with it, its states, validity, final gap, timing and counted calls stay those of the
    reference extent, and the stored record reads back.
    """
    evaluated, full = _evaluate_drying(monkeypatch, later_drop)
    target = full.target
    assert target["predicted_time_to_target"] - target["reference_time_to_target"] == pytest.approx(drying_time_h - 2.75)
    assert artifact.target_status(target, "predicted") == ("reached", target["predicted_time_to_target"])
    assert target["predicted_negative_water"] is marked
    course = target["predicted_course"]
    assert (course["time_hours"], course["f_wet_dm"]) == (list(np.arange(4.0 + calls)), [1.0] * (3 + calls) + [0.0])
    measures = target["measures"]
    assert (measures["reference"]["end_h"], measures["predicted"]["end_h"]) == pytest.approx((2.75, drying_time_h))
    assert measures["predicted"]["fan_kwh"] / measures["reference"]["fan_kwh"] == pytest.approx(drying_time_h / 2.75)
    assert (target["predicted_final_time"], target["predicted_final_gap"], full.physical_times[-1]) == (3.0, 0.5, 3.0)
    assert (full.timing["model_calls"], evaluated.model_calls) == (3, 3 + 3 + 3 + 2 + 1)
    assert _loaded_record(tmp_path, full).target == target


def test_a_prediction_that_turns_non_finite_after_the_reference_keeps_the_final_gap_it_had_there(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Infinite at 4 h, it has no drying time and no measures, but its finite chain, its validity and its gap at the 3 h of the reference stay."""
    _evaluated, full = _evaluate_drying(monkeypatch, math.inf)
    target = full.target
    assert artifact.target_status(target, "predicted") == ("nonfinite", 4.0)
    assert (target["predicted_available"], target["predicted_time_to_target"], target["measures"]["predicted"]) == (False, None, None)
    assert (target["predicted_final_time"], target["predicted_final_gap"]) == (3.0, 0.5)
    assert full.prediction_validity["status"] == validity_contract.VALID
    assert _loaded_record(tmp_path, full).target == target


def test_a_prediction_lost_after_its_crossing_keeps_its_drying_time_and_its_measures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    The bed passes the target between 1 and 2 h and is infinite at 3 h, the end of the reference, which was dry at 2.75 h.

    Drying time, status, error and measures are those of its finite states, on the full rollout as on the rolling origin over the same states.
    The validity still names the loss at 3 h, where no final gap is left, and both readers admit the records.
    """
    evaluated, full = _evaluate_drying(monkeypatch, math.inf, first_drop=4.0, switch_h=2.0)
    slot = ("rolling_origin", 0, "full")
    rolling = next(record for record in evaluated.records if (record.mode, record.origin_index, record.requested_horizon) == slot)
    for record in (full, rolling):
        target, validity = record.target, record.prediction_validity
        assert (target["predicted_available"], target["predicted_time_to_target"]) == (True, 1.5)
        assert (target["predicted_final_gap"], target["predicted_final_time"]) == (None, None)
        assert (validity["status"], validity["first_invalid"]["physical_time"]) == (validity_contract.NONFINITE, 3.0)
    assert artifact.target_status(full.target, "predicted") == ("reached", 1.5)
    assert full.target["predicted_course"]["f_wet_dm"] == [1.0, 1.0, 0.0, None]
    measures = full.target["measures"]
    assert measures["predicted"]["fan_kwh"] / measures["reference"]["fan_kwh"] == pytest.approx(1.5 / 2.75)
    outcomes = transient_session._drying_outcomes((full,))
    assert (outcomes["target_time_error_count"], outcomes["target_time_error_mean"], outcomes["target_gap_count"]) == (1, pytest.approx(-1.25), 0)
    root = _write_chain_test_artifact(tmp_path, (full, rolling))
    assert [summary.target for summary in artifact.load_transient_sequence_artifact_index(root).summaries] == [full.target, rolling.target]
    assert [record.target for record in _loaded_records(root)] == [full.target, rolling.target]


@pytest.mark.parametrize(
    ("mode", "claimed"),
    [
        pytest.param("rolling_origin", {"predicted_final_gap": 0.25}, id="another-gap-of-a-rolling-origin"),
        pytest.param("autonomous_full", {"predicted_time_to_target": 5.0}, id="another-crossing-than-its-course"),
        pytest.param("rolling_origin", {"predicted_negative_water": True}, id="another-negative-water-mark"),
        pytest.param("autonomous_full", {"predicted_course": {"f_wet_dm": [1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.0]}}, id="other-fractions-on-its-states"),
        pytest.param("autonomous_full", {"predicted_course": {"invalid_state_count": 2}}, id="other-invalid-states"),
    ],
)
def test_a_write_refuses_predicted_evidence_that_the_stored_states_do_not_give(
    monkeypatch: pytest.MonkeyPatch, mode: str, claimed: dict[str, Any]
) -> None:
    """The bed stays wet to the end of the reference at 3 h and dries between 5 and 6 h, so its course crosses the target at 5.5 h."""
    evaluated, _full = _evaluate_drying(monkeypatch, 1.0)
    record = next(item for item in evaluated.records if item.mode == mode)
    _checked(record)
    if course := claimed.get("predicted_course"):
        claimed = {"predicted_course": {**record.target["predicted_course"], **course}}
    with pytest.raises(artifact.TransientSequenceArtifactError, match="those of the stored states"):
        _checked(replace(record, target={**record.target, **claimed}))


@pytest.mark.parametrize(("last", "outside", "invalid"), [(300.0, None, 0), (np.inf, 1.0, 3)], ids=["valid", "outside-the-bounds-and-lost"])
def test_a_course_names_its_loss_and_counts_its_invalid_states_and_reads_back(
    tmp_path: Path, last: float, outside: float | None, invalid: int
) -> None:
    """
    Over a wet bed at ``last`` K after its third call, with ``outside`` at 3000 K in one cell from 1 h on.

    Of three expected states those outside the bounds or not finite count; the course ends without a fraction where the prediction is lost.
    """
    reference = np.repeat(_cache_test_record(_CASE_ID, mode="autonomous_full", grid=(5, 5)).reference_states[:1], 4, axis=0)
    chain = reference[1:].copy()
    chain[2, 0] = last
    if outside is not None:
        chain[:, 0, 2, 2] = 3000.0
    full = _chain_test_record("autonomous_full", origin_index=0, horizon=3, reference=reference, chain=chain, requested="full")
    course = full.target["predicted_course"]
    assert (len(course["time_hours"]), course["f_wet_dm"][3] is None, course["outside_bounds_time"]) == (4, last == np.inf, outside)
    assert (course["invalid_state_count"], course["expected_state_count"]) == (invalid, 3)
    assert full.target["wet_tail_error_points"] == (None if last == np.inf else 0.0)
    assert _loaded_record(tmp_path, full).target == full.target


def test_nonfinite_evaluation_completes_all_modes_with_unavailable_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep diagnostic predictions out of strict target-domain conversion."""
    case = _evaluation_case()

    def nonfinite(before: torch.Tensor, _request: inference.TransientPreparedRequest) -> torch.Tensor:
        states = torch.full_like(before, float("nan"))
        states[:, 0, 1, 0, 0] = float("inf")
        states[:, 0, 2, 0, 0] = float("-inf")
        return states

    _install_network(monkeypatch, nonfinite, teacher_forced=lambda before, _request: before.clone(), diverges=True)
    evaluated = rollout.evaluate_transient_case(
        _context(),
        case,
        source=_measured_source(_stored_case()),
        identity=_identity(),
        reference_completion=_completion(0.9, 0.85, 0.8, 0.75),
        target_wet_basis=0.05,
        target_fraction_limit=0.5,
    )

    diagnostic = [record for record in evaluated.records if record.prediction_validity["status"] == validity_contract.NONFINITE]
    assert {record.mode for record in diagnostic} == {
        "autonomous_full",
        "rolling_origin",
    }
    assert all(record.target["predicted_available"] is False for record in diagnostic)
    assert all(record.target["predicted_unavailable_reason"] == "prediction_contains_nonfinite_model_output" for record in diagnostic)
    full = next(record for record in diagnostic if record.mode == "autonomous_full")
    assert full.target["measures"]["predicted"] is None
    assert full.target["measures"]["reference"]["moisture_gap_points"] == pytest.approx(-2.0)  # 10 against 12 kg/m^3 in 100 kg/m^3
    assert full.prediction_available.tolist() == [True, False, False]
    assert full.scaled_model_outputs is not None
    assert np.isnan(full.scaled_model_outputs[0, 0, 0, 0])
    assert np.isposinf(full.scaled_model_outputs[0, 1, 0, 0])
    assert np.isneginf(full.scaled_model_outputs[0, 2, 0, 0])
    assert evaluated.prediction_validity["status"] == validity_contract.NONFINITE
    assert evaluated.model_calls == 7


def _own_target(
    record: artifact.TransientSequenceRecord, states: np.ndarray, times: np.ndarray, *, reference_end: np.ndarray | None = None
) -> dict[str, Any]:
    """
    Return the target evidence of a fixture record that predicts ``states`` at ``times``, its predicted part as the producer derives it.

    A full rollout holds its course, up to the end of each side its measures, and the moisture error of its wet end; its reference ends at
    the last of ``times``, in ``reference_end`` or else in the last reference state of ``record``.
    """
    predicted = rollout.predicted_target_evidence(
        states, times, static=record.static_conditioning, scalars=record.scalar_conditioning, target_wet_basis=0.05, target_fraction_limit=0.5
    )
    if record.mode != "autonomous_full":
        return {**record.target, **predicted, "predicted_course": None}
    target = {**record.target, **predicted, "reference_final_time": float(times[-1])}
    names = domain.drying_measures.MEASURES
    target["measures"] = {
        side: {**dict.fromkeys(names, 1.0), "end_h": artifact.measures_end_h(target, side)} if target[f"{side}_available"] else None
        for side in ("reference", "predicted")
    }
    target["wet_tail_error_points"] = rollout.wet_tail_error_points(
        record.reference_states[-1] if reference_end is None else reference_end,
        states[-1],
        static=record.static_conditioning,
        scalars=record.scalar_conditioning,
        limit=0.5,
    )
    return target


def _restated(
    record: artifact.TransientSequenceRecord, states: np.ndarray, increments: np.ndarray | None = None, **changes: Any
) -> artifact.TransientSequenceRecord:
    """Return ``record`` predicting ``states`` beside a reference that stays at the first of them, with the validity and evidence they give."""
    fields = _prediction_fields(
        predicted_states=states,
        predicted_increments=np.diff(states, axis=0) if increments is None else increments,
        physical_times=record.physical_times,
        mode=record.mode,
        origin_index=record.origin_index,
    )
    reference = np.repeat(states[:1], len(states), axis=0)
    target = _own_target(record, states, record.physical_times, reference_end=reference[-1])
    return replace(record, reference_states=reference, predicted_states=states, target=target, **fields, **changes)


def _cache_test_record(case_id: str, *, mode: artifact.EvaluationMode, grid: tuple[int, int] = (2, 2)) -> artifact.TransientSequenceRecord:
    """Build one minimal strict record for case-payload cache coverage on a unit-spaced grid."""
    static = np.zeros((len(artifact.STATIC_ORDER), *grid), dtype=np.float32)
    static[0], static[1] = np.meshgrid(np.arange(grid[1], dtype=np.float32), np.arange(grid[0], dtype=np.float32))
    static[artifact.STATIC_ORDER.index("rho_bu_dry")] = 400.0
    identity = _identity()
    identity["case_id"] = case_id
    identity["spatial_representation"] = artifact.build_transient_spatial_identity(static)
    identity["simulation_identity"] = {"simulation_case_id": case_id, "source_batch_id": "batch"}
    full_autonomous = mode == "autonomous_full"
    physical_times = np.asarray([0.0, 1.0], dtype=np.float64)
    reference_states = np.zeros((2, len(artifact.STATE_ORDER), *grid), dtype=np.float32)
    reference_states[:, 2:] = 100.0  # 0.2 wet basis over 400 kg/m³ of dry mass: the bed stays above the 0.05 of the target
    predicted_states = reference_states.copy()
    prediction_fields = _prediction_fields(
        predicted_states=predicted_states,
        predicted_increments=np.diff(predicted_states, axis=0),
        physical_times=physical_times,
        mode=mode,
        origin_index=0,
    )
    record = artifact.TransientSequenceRecord(
        mode=mode,
        case_id=case_id,
        dataset_role="id",
        origin_index=0,
        requested_horizon="full" if full_autonomous else 1.0,
        available_horizon=1,
        trajectory_length=2,
        last_regular_time_h=1.0,
        physical_times=physical_times,
        stored_positions=np.asarray([0, 1], dtype=np.int64),
        reference_states=reference_states,
        predicted_states=predicted_states,
        reference_increments=None,
        predicted_increments=prediction_fields["predicted_increments"],
        scaled_model_outputs=prediction_fields["scaled_model_outputs"],
        prediction_available=prediction_fields["prediction_available"],
        prediction_nonfinite_mask=prediction_fields["prediction_nonfinite_mask"],
        prediction_physical_invalid_mask=(prediction_fields["prediction_physical_invalid_mask"]),
        prediction_validity=prediction_fields["prediction_validity"],
        temporal_mask=np.ones(2, dtype=bool),
        static_conditioning=static,
        boundary_conditioning=np.zeros((1, len(artifact.BOUNDARY_ORDER)), dtype=np.float32),
        scalar_conditioning=np.zeros(len(artifact.SCALAR_ORDER), dtype=np.float32),
        identity=identity,
        target={},
        timing={},
        exclusion={"excluded": False, "reason": None},
    )
    target = {
        "criterion": artifact.TARGET_CRITERION,
        "limit": 0.5,
        "target_moisture_wb": 0.05,
        "reference_evidence_scope": "canonical_completed_case" if full_autonomous else "unavailable_partial_interval",
        "predicted_evidence_scope": "regular_sequence_grid",
        "reference_available": full_autonomous,
        "reference_unavailable_reason": None if full_autonomous else "partial sequence",
        "reference_reached": False,
        "reference_censored": full_autonomous,
        "reference_time_to_target": None,
        "reference_final_gap": 0.1 if full_autonomous else None,
        "reference_final_time": None,
        "measures": None,
        "wet_tail_error_points": None,
    }
    return _checked(replace(record, target=_own_target(replace(record, target=target), predicted_states, physical_times)))


def _nonfinite_cache_test_record(case_id: str) -> artifact.TransientSequenceRecord:
    """Build one record retaining distinct raw IEEE invalid values."""
    base = _cache_test_record(case_id, mode="autonomous_full")
    scaled_outputs = np.zeros_like(base.predicted_increments)
    scaled_outputs[0, 0, 0, 0] = np.nan
    scaled_outputs[0, 1, 0, 0] = np.inf
    scaled_outputs[0, 2, 0, 0] = -np.inf
    decoded = scaled_outputs.copy()
    predicted = base.predicted_states.copy()
    with np.errstate(invalid="ignore"):
        predicted[1] = predicted[0] + decoded[0]
    availability = np.ones(1, dtype=bool)
    target = _own_target(base, predicted, base.physical_times)
    record = replace(
        base,
        predicted_states=predicted,
        predicted_increments=decoded,
        scaled_model_outputs=scaled_outputs,
        prediction_available=availability,
        prediction_nonfinite_mask=~np.isfinite(predicted[1:]),
        prediction_physical_invalid_mask=(transient_validity.prediction_physical_invalid_mask(predicted[1:])),
        prediction_validity=transient_validity.build_prediction_validity(
            scaled_model_outputs=scaled_outputs,
            decoded_physical_increments=decoded,
            reconstructed_states=predicted[1:],
            prediction_available=availability,
            physical_times=base.physical_times,
            mode=base.mode,
            origin_index=base.origin_index,
        ),
        target=target,
    )
    return _checked(record)


def _quarter_clock_record(
    mode: artifact.EvaluationMode, *, origin_index: int, calls: int, requested: Any, trajectory_length: int = 21, step_mode: str = "trained_step"
) -> artifact.TransientSequenceRecord:
    """Return one record of a case stored every 0.25 h to ``(trajectory_length - 1) / 4`` h, evaluated at that step."""
    base = _cache_test_record(_CASE_ID, mode=mode)
    positions = origin_index + np.arange(calls + 1, dtype=np.int64)
    times = positions * 0.25
    states = np.repeat(base.predicted_states[:1], calls + 1, axis=0)
    increments = np.diff(states, axis=0)
    fields = _prediction_fields(predicted_states=states, predicted_increments=increments, physical_times=times, mode=mode, origin_index=origin_index)
    step = {"time_step_h": 0.25, "step_mode": step_mode, "stored_interval_h": 0.25}
    last_regular = (trajectory_length - 1) * 0.25
    target = _own_target(base, states, times)
    record = replace(
        base,
        origin_index=origin_index,
        requested_horizon=requested,
        available_horizon=calls,
        trajectory_length=trajectory_length,
        last_regular_time_h=last_regular,
        physical_times=times,
        stored_positions=positions,
        reference_states=states,
        predicted_states=states.copy(),
        temporal_mask=np.ones(calls + 1, dtype=bool),
        boundary_conditioning=np.zeros((calls, len(artifact.BOUNDARY_ORDER)), dtype=np.float32),
        identity={**base.identity, "evaluation_step": step},
        target=target,
        **fields,
    )
    return _checked(record)


def test_record_ids_bind_their_stored_range_and_chain_ids_the_evaluated_step_and_origin_position(tmp_path: Path) -> None:
    """
    A full record of a shorter chain is another record; a chain names its step, mode and origin position, and prefixes share it.

    The summary of a record at position 16 of the 0.25 h clock names 4 h as its origin.
    """
    full = _quarter_clock_record("autonomous_full", origin_index=0, calls=20, requested="full")
    shorter = _quarter_clock_record("autonomous_full", origin_index=0, calls=16, requested="full", trajectory_length=17)
    untrained = _quarter_clock_record("autonomous_full", origin_index=0, calls=20, requested="full", step_mode="untrained_step")
    prefix = _quarter_clock_record("rolling_origin", origin_index=16, calls=1, requested=0.25)
    longest = _quarter_clock_record("rolling_origin", origin_index=16, calls=4, requested="full")

    assert full.record_id != shorter.record_id
    assert artifact._chain_id(full) == artifact._chain_id(shorter) != artifact._chain_id(untrained)
    assert artifact._chain_id(prefix) == artifact._chain_id(longest) != artifact._chain_id(full)
    summaries = _write_artifact(tmp_path / "artifact", (full, longest)).summaries
    assert {(summary.origin_index, summary.origin_time) for summary in summaries} == {(0, 0.0), (16, 4.0)}


@pytest.mark.parametrize(
    ("channel", "index", "value", "status"),
    [
        ("T", (2, 2), -1.0, validity_contract.FINITE_BUT_PHYSICALLY_INVALID),
        ("T", (2, 2), 2_001.0, validity_contract.FINITE_BUT_PHYSICALLY_INVALID),
        ("phi", (2, 2), -0.01, validity_contract.FINITE_BUT_PHYSICALLY_INVALID),
        ("phi", (2, 2), 1.11, validity_contract.FINITE_BUT_PHYSICALLY_INVALID),
        ("phi", (2, 2), 1.09, validity_contract.VALID),
        ("phi", (0, 0), 5.6, validity_contract.VALID),
        ("phi", (1, 5), -0.64, validity_contract.VALID),
        ("phi", (2, 0), 5.6, validity_contract.FINITE_BUT_PHYSICALLY_INVALID),
        ("phi", (0, 0), np.nan, validity_contract.NONFINITE),
        ("w_surf", (2, 2), -0.01, validity_contract.FINITE_BUT_PHYSICALLY_INVALID),
        ("w_int", (2, 2), -0.01, validity_contract.FINITE_BUT_PHYSICALLY_INVALID),
    ],
)
def test_prediction_validity_holds_each_field_to_its_bounds_outside_the_corner_blocks(
    channel: str, index: tuple[int, int], value: float, status: str
) -> None:
    """The phi range [0, 1.10] leaves the 2x2 corner blocks out; a non-finite value counts there too."""
    states = np.ones((1, len(artifact.STATE_ORDER), 6, 6), dtype=np.float32)
    states[:, 0] = 300.0
    states[:, 1] = 0.5
    states[(0, artifact.STATE_ORDER.index(channel), *index)] = value
    increments = np.zeros_like(states)

    validity = transient_validity.build_prediction_validity(
        scaled_model_outputs=increments,
        decoded_physical_increments=increments,
        reconstructed_states=states,
        prediction_available=np.ones(1, dtype=bool),
        physical_times=np.asarray([0.0, 1.0]),
        mode="autonomous_full",
        origin_index=0,
    )

    assert validity["status"] == status
    if status == validity_contract.FINITE_BUT_PHYSICALLY_INVALID:
        assert validity["channels"][channel]["physically_invalid_finite_count"] == 1
        assert validity["first_invalid"]["channel"] == channel


def test_each_channel_keeps_its_own_first_bound_violation_in_records_and_case_summaries() -> None:
    """T leaves its bounds at step 1 and w_surf at step 3 of one chain; a second chain moves w_surf's first time earlier."""
    states = np.ones((3, len(artifact.STATE_ORDER), 6, 6), dtype=np.float32)
    states[:, 0] = 300.0
    states[:, 1] = 0.5
    states[0:, 0, 2, 2] = 3000.0
    states[2, 2, 3, 3] = -1.0
    zeros = np.zeros_like(states)

    def record(values: np.ndarray, origin: int) -> dict[str, Any]:
        return transient_validity.build_prediction_validity(
            scaled_model_outputs=zeros,
            decoded_physical_increments=zeros,
            reconstructed_states=values,
            prediction_available=np.ones(3, dtype=bool),
            physical_times=np.arange(origin, origin + 4, dtype=np.float64),
            mode="rolling_origin",
            origin_index=origin,
        )

    first = record(states, 0)
    assert first["first_bound_violation"]["T"] == {"rollout_step": 1, "transition_index": 0, "physical_time": 1.0}
    assert first["first_bound_violation"]["w_surf"] == {"rollout_step": 3, "transition_index": 2, "physical_time": 3.0}
    assert first["first_bound_violation"]["phi"] is None
    assert first["first_invalid"]["channel"] == "T"
    earlier = states.copy()
    earlier[:, 0] = 300.0
    earlier[0, 2, 3, 3] = -1.0
    second = record(earlier, 1)
    summary = transient_validity.aggregate_case_prediction_validity(case_id="case", records=[first, second])
    assert summary["first_bound_violation"]["w_surf"] == {"rollout_step": 1, "transition_index": 1, "physical_time": 2.0}
    assert summary["first_bound_violation"]["T"] == first["first_bound_violation"]["T"]


def test_prediction_validity_counts_ieee_values_and_uncomputed_tail_exactly() -> None:
    """Count only computed model outputs and retain the first exact invalid value."""
    shape = (3, len(artifact.STATE_ORDER), 1, 2)
    scaled = np.zeros(shape, dtype=np.float32)
    decoded = np.zeros(shape, dtype=np.float32)
    states = np.zeros(shape, dtype=np.float32)
    states[:, 0] = 300.0
    states[:, 1] = 0.5
    states[:, 2:] = 1.0
    for values in (scaled, decoded, states):
        values[1, 0, 0, 0] = np.nan
        values[1, 1, 0, 0] = np.inf
        values[1, 2, 0, 0] = -np.inf
        values[2] = np.nan
    validity = transient_validity.build_prediction_validity(
        scaled_model_outputs=scaled,
        decoded_physical_increments=decoded,
        reconstructed_states=states,
        prediction_available=np.asarray([True, True, False]),
        physical_times=np.asarray([0.0, 1.0, 2.0, 3.0]),
        mode="autonomous_full",
        origin_index=0,
    )

    assert validity["status"] == validity_contract.NONFINITE
    assert validity["computed_step_count"] == 2
    assert validity["uncomputed_step_count"] == 1
    assert validity["uncomputed_value_count"] == 8
    raw_channels = validity["stages"]["raw_scaled_model_output"]["channels"]
    assert raw_channels["T"]["nan_count"] == 1
    assert raw_channels["phi"]["positive_infinity_count"] == 1
    assert raw_channels["w_surf"]["negative_infinity_count"] == 1
    assert validity["first_invalid"] == {
        "kind": "NONFINITE",
        "stage": "raw_scaled_model_output",
        "mode": "autonomous_full",
        "origin_index": 0,
        "rollout_step": 2,
        "transition_index": 1,
        "physical_time": 2.0,
        "channel": "T",
        "channel_index": 0,
        "spatial_index": [0, 0],
    }


def test_nonfinite_artifact_roundtrip_preserves_raw_values_and_unavailable_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round-trip IEEE diagnostics without filtering them into ordinary metrics."""
    record = _nonfinite_cache_test_record(_CASE_ID)
    with monkeypatch.context() as patched:
        patched.setattr(
            artifact_generator.transient_metrics.TransientMetricAccumulator,
            "update",
            lambda *_args, **_kwargs: pytest.fail("non-finite prediction reached the ordinary metric accumulator"),
        )
        statistics = artifact_generator._record_metric_statistics(record)
    for scope in ("cumulative", "endpoint"):
        assert statistics[scope]["available"] is False
        assert statistics[scope]["statistics"] is None
        assert statistics[scope]["nonfinite_value_count"] == 3

    root = tmp_path / "invalid-artifact"
    stager = _stager(root)
    stager.write_case((record,), metric_statistics={record.record_id: statistics})
    stager.finalize(provenance=_cache_test_provenance(), case_ids=(_CASE_ID,))

    indexed = artifact.load_transient_sequence_artifact_index(root)
    summary = indexed.summaries[0]
    assert summary.prediction_validity["status"] == validity_contract.NONFINITE
    assert summary.metric_statistics is not None
    assert summary.metric_statistics["cumulative"]["available"] is False
    loaded = indexed.records()[0]
    assert loaded.scaled_model_outputs is None
    assert np.array_equal(loaded.prediction_nonfinite_mask, record.prediction_nonfinite_mask)
    assert np.array_equal(loaded.prediction_physical_invalid_mask, record.prediction_physical_invalid_mask)
    assert np.array_equal(loaded.predicted_increments, np.diff(record.predicted_states, axis=0), equal_nan=True)
    assert loaded.reference_increments is not None
    assert np.array_equal(loaded.reference_increments, np.diff(record.reference_states, axis=0))
    with np.load(root / indexed.summaries[0].payload_path, allow_pickle=False) as archive:
        members = set(archive.files)
    chain = indexed.summaries[0].chain_id
    assert {name for name in members if name.startswith("chain_")} == {
        f"chain_{chain}_predicted_states",
        f"chain_{chain}_prediction_available",
    }
    assert "reference_increments" not in members


def _loaded_record(tmp_path: Path, record: artifact.TransientSequenceRecord) -> artifact.TransientSequenceRecord:
    """Persist one record and return it as loaded without raw scaled outputs."""
    root = tmp_path / "loaded"
    _write_artifact(root, (record,))
    loaded = _loaded_records(root)[0]
    assert loaded.scaled_model_outputs is None
    return loaded


@pytest.mark.parametrize(
    ("bounded", "increment", "stored", "admitted"),
    [
        (True, -3.0, 0.0, True),
        (True, 3.0, 0.0, False),
        (True, -3.0, -3.0, False),
        (True, -np.inf, -np.inf, True),
        (False, -3.0, -3.0, True),
        (False, -3.0, 0.0, False),
    ],
    ids=[
        "bounded",
        "bounded-run-stores-zero-for-positive",
        "bounded-run-stores-negative",
        "bounded-run-keeps-non-finite",
        "free",
        "free-run-stores-zero",
    ],
)
def test_a_stored_water_state_is_the_reconstruction_under_the_runs_own_water_bound(
    bounded: bool, increment: float, stored: float, admitted: bool
) -> None:
    """The identity names model.nonnegative_water: zero for a decoded state below it belongs to a bounded run alone, a negative one to a free run."""
    base = _cache_test_record(_CASE_ID, mode="autonomous_full")
    water = artifact.STATE_ORDER.index("w_int")
    states, increments = base.predicted_states.copy(), base.predicted_increments.copy()
    states[0, water], states[1, water], increments[0, water] = 0.0, stored, increment
    record = _restated(base, states, increments, identity={**base.identity, "nonnegative_water": bounded})

    if admitted:
        record.validate()
    else:
        with pytest.raises(artifact.TransientSequenceArtifactError, match="increments contradict"):
            record.validate()


# From 300.1 to -900.7 K: this float32 difference and the current state add up to a state 6e-5 K beside the next one.
_JUMP_K = np.float32(-900.7) - np.float32(300.1)


@pytest.mark.parametrize(
    ("output_form", "current", "following", "increment", "admitted"),
    [
        pytest.param("increment", 300.0, np.nextafter(np.float32(300.0), np.float32(301.0)), 0.0, False, id="increment-beside-its-sum"),
        pytest.param("state", 300.1, -900.7, _JUMP_K, True, id="difference-of-the-states"),
        pytest.param("state", 300.1, -900.7, np.nextafter(_JUMP_K, np.float32(0.0)), False, id="beside-the-difference"),
    ],
)
def test_an_increment_is_admitted_as_its_output_form_defines_it(
    output_form: str, current: float, following: float, increment: float, admitted: bool
) -> None:
    """
    An increment run's sum meets the stored next state within 2e-5 K, which a state one float32 unit (3.05e-5 K) above 300 K misses.

    A next-state run's increment is the float32 difference of its states: exactly this number is admitted, not the neighbouring one.
    """
    base = _cache_test_record(_CASE_ID, mode="autonomous_full")
    temperature = artifact.STATE_ORDER.index("T")
    reference, states, increments = base.reference_states.copy(), base.predicted_states.copy(), base.predicted_increments.copy()
    reference[:, temperature] = states[0, temperature] = current
    states[1, temperature], increments[0, temperature] = following, increment
    fields = _prediction_fields(
        predicted_states=states, predicted_increments=increments, physical_times=base.physical_times, mode=base.mode, origin_index=0
    )
    identity = {**base.identity, "output_form": output_form}
    record = replace(base, reference_states=reference, predicted_states=states, identity=identity, **fields)

    if admitted:
        record.validate()
    else:
        with pytest.raises(artifact.TransientSequenceArtifactError, match="increments contradict"):
            record.validate()


@pytest.mark.parametrize("bounded", [True, False], ids=["bounded", "free"])
def test_a_next_state_run_reports_the_same_increments_before_saving_and_after_loading(tmp_path: Path, bounded: bool) -> None:
    """
    From 100 kg/m^3 of surface water one rollout predicts -6 and another -3, so their increments are -106 and -103, bounded or not.

    Under the water bound both store zero, which gives neither increment back: the run stores them and never shares one chain between the two.
    A free run stores the predicted states alone.
    """
    water = artifact.STATE_ORDER.index("w_surf")
    records = {}
    for mode, predicted in (("autonomous_full", -6.0), ("rolling_origin", -3.0)):
        base = _cache_test_record(_CASE_ID, mode=cast("artifact.EvaluationMode", mode))
        reference, states, increments = base.reference_states.copy(), base.predicted_states.copy(), base.predicted_increments.copy()
        reference[:, water] = states[0, water] = 100.0
        states[1, water], increments[0, water] = 0.0 if bounded else predicted, predicted - 100.0
        fields = _prediction_fields(
            predicted_states=states, predicted_increments=increments, physical_times=base.physical_times, mode=base.mode, origin_index=0
        )
        identity = {**base.identity, "output_form": "state", "nonnegative_water": bounded}
        target = _own_target(base, states, base.physical_times, reference_end=reference[-1])
        records[mode] = replace(base, reference_states=reference, predicted_states=states, identity=identity, target=target, **fields)
    root = _write_chain_test_artifact(tmp_path, tuple(records.values()))

    loaded = {record.mode: record for record in _loaded_records(root)}
    for mode, record in records.items():
        assert np.array_equal(loaded[mode].predicted_increments, record.predicted_increments)
        assert np.array_equal(loaded[mode].predicted_states, record.predicted_states)
    with np.load(next((root / "npz").glob("*.npz")), allow_pickle=False) as archive:
        stored = [name for name in archive.files if name.endswith("_predicted_increments")]
    assert len(stored) == (2 if bounded else 0)


def test_a_write_refuses_a_prediction_validity_that_is_not_that_of_the_arrays() -> None:
    """A finite prediction beside the evidence of a non-finite one is refused."""
    record = _cache_test_record(_CASE_ID, mode="autonomous_full")
    foreign = _nonfinite_cache_test_record(_CASE_ID).prediction_validity
    with pytest.raises(artifact.TransientSequenceArtifactError, match="validity evidence contradicts"):
        _checked(replace(record, prediction_validity=foreign))


def _chain_test_record(
    mode: artifact.EvaluationMode,
    *,
    origin_index: int,
    horizon: int,
    reference: np.ndarray,
    chain: np.ndarray,
    requested: artifact.RequestedHorizon | None = None,
) -> artifact.TransientSequenceRecord:
    """Build one strict record that follows ``reference[origin_index]`` with the first ``horizon`` states of ``chain``, on their grid."""
    base = _cache_test_record(_CASE_ID, mode=mode, grid=cast("tuple[int, int]", reference.shape[-2:]))
    states = np.concatenate((reference[origin_index : origin_index + 1], chain[:horizon]))
    times = np.arange(origin_index, origin_index + horizon + 1, dtype=np.float64)
    fields = _prediction_fields(
        predicted_states=states,
        predicted_increments=np.diff(states, axis=0),
        physical_times=times,
        mode=mode,
        origin_index=origin_index,
    )
    target = _own_target(base, states, times, reference_end=reference[origin_index + horizon])
    record = replace(
        base,
        origin_index=origin_index,
        requested_horizon=float(horizon) if requested is None else requested,
        available_horizon=horizon,
        trajectory_length=len(reference),
        last_regular_time_h=float(len(reference) - 1),
        physical_times=times,
        stored_positions=np.arange(origin_index, origin_index + horizon + 1, dtype=np.int64),
        reference_states=reference[origin_index : origin_index + horizon + 1],
        predicted_states=states,
        temporal_mask=np.ones(horizon + 1, dtype=bool),
        boundary_conditioning=np.zeros((horizon, len(artifact.BOUNDARY_ORDER)), dtype=np.float32),
        target=target,
        **fields,
    )
    return _checked(record)


def _chain_test_case() -> tuple[tuple[np.ndarray, ...], tuple[artifact.TransientSequenceRecord, ...]]:
    """Return the distinct chains of a four-state case and its records; the full autonomous and origin-0 rolling chains are bit-identical."""
    grid = (len(artifact.STATE_ORDER), 2, 2)
    reference = np.arange(4 * 16, dtype=np.float32).reshape(4, *grid) / np.float32(200.0)
    full_chain = reference[1:] + np.float32(0.01)
    rolling_chain = reference[2:] + np.float32(0.02)
    one_step_chain = reference[3:] + np.float32(0.03)
    first_step_chain = reference[1:2] + np.float32(0.04)
    records = (
        _chain_test_record("autonomous_full", origin_index=0, horizon=3, reference=reference, chain=full_chain, requested="full"),
        _chain_test_record("rolling_origin", origin_index=0, horizon=3, reference=reference, chain=full_chain, requested="full"),
        _chain_test_record("rolling_origin", origin_index=0, horizon=1, reference=reference, chain=full_chain),
        _chain_test_record("rolling_origin", origin_index=1, horizon=2, reference=reference, chain=rolling_chain),
        _chain_test_record("teacher_forced_one_step", origin_index=0, horizon=1, reference=reference, chain=first_step_chain),
        _chain_test_record("teacher_forced_one_step", origin_index=2, horizon=1, reference=reference, chain=one_step_chain),
    )
    return (full_chain, rolling_chain, one_step_chain, first_step_chain), records


def test_chain_storage_omits_first_states_and_duplicate_chains_and_roundtrips_bit_for_bit(tmp_path: Path) -> None:
    """Store each distinct chain once without its reference first state and rebuild every record exactly."""
    chains, records = _chain_test_case()
    root = _write_chain_test_artifact(tmp_path, records)

    rows = pd.read_parquet(root / "artifacts.parquet")
    chain_ids = rows.groupby(["mode", "origin_index"])["chain_id"].agg(lambda values: tuple(set(values)))
    assert all(len(values) == 1 for values in chain_ids)
    assert chain_ids["autonomous_full", 0] == chain_ids["rolling_origin", 0]
    assert len({values[0] for values in chain_ids}) == len(chains)
    with np.load(next((root / "npz").glob("*.npz")), allow_pickle=False) as archive:
        stored = [archive[name] for name in archive.files if name.endswith("_predicted_states")]
    assert len(stored) == len(chains)
    assert all(any(np.array_equal(states, chain) for states in stored) for chain in chains)

    restored = {record.record_id: record for record in _loaded_records(root)}
    assert set(restored) == {record.record_id for record in records}
    for record in records:
        loaded = restored[record.record_id]
        assert loaded.predicted_states.dtype == np.float32
        assert np.array_equal(loaded.predicted_states.view(np.uint32), record.predicted_states.view(np.uint32))
        assert np.array_equal(loaded.reference_states.view(np.uint32), record.reference_states.view(np.uint32))
        assert np.array_equal(loaded.prediction_available, record.prediction_available)


def test_chain_storage_writer_fails_closed_when_the_rebuild_would_differ(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Refuse to publish a bundle whose stored chains would not rebuild every record bit for bit."""
    _chains, records = _chain_test_case()
    monkeypatch.setattr(artifact, "_chain_content_key", lambda _record: b"every chain looks identical")
    with pytest.raises(artifact.TransientSequenceArtifactError, match="bit for bit"):
        _stager(tmp_path / "wrong").write_case(records)


def _write_chain_test_artifact(tmp_path: Path, records: tuple[artifact.TransientSequenceRecord, ...]) -> Path:
    """Write the chain fixture as a finalized artifact and return its root."""
    root = tmp_path / "chains"
    _write_artifact(root, records)
    return root


def test_load_rejects_an_old_payload_whose_target_evidence_lacks_a_required_field(tmp_path: Path) -> None:
    """An index from before the prediction's own course is refused, never read as new."""
    field = "predicted_course"
    _chains, records = _chain_test_case()
    root = _write_chain_test_artifact(tmp_path, records)
    parquet_path = root / "artifacts.parquet"
    rows = pd.read_parquet(parquet_path)
    rows["target_json"] = [
        json.dumps({name: value for name, value in json.loads(text).items() if name != field}, sort_keys=True) for text in rows["target_json"]
    ]
    rows.to_parquet(parquet_path, index=False)
    marker_path = artifact_contracts.artifact_provenance_path(root)
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["outputs"] = artifact_contracts.artifact_output_manifest(root)
    common.serialization.atomic_write_json(marker_path, marker)
    with pytest.raises(artifact.TransientSequenceArtifactError, match=rf"missing \['{field}'\]"):
        artifact.load_transient_sequence_artifact_index(root)


def test_finite_physical_invalidity_remains_eligible_for_raw_error_metrics() -> None:
    """Separate physical warnings from arithmetic availability."""
    base = _pipeline_b_record()
    states = base.predicted_states.copy()
    states[1, 0, 2, 2] = 2_001.0
    record = _restated(base, states)
    assert record.prediction_validity["status"] == validity_contract.FINITE_BUT_PHYSICALLY_INVALID
    statistics = artifact_generator._record_metric_statistics(record)
    assert statistics["cumulative"]["available"] is True
    assert statistics["cumulative"]["statistics"] is not None


def _cache_test_provenance() -> dict[str, Any]:
    """Return the minimum provenance of an artifact fixture."""
    return {
        "producer": {"analysis_sha256": "9" * 64},
        "run": {"name": "run", "best_checkpoint_sha256": "b" * 64},
        "dataset": {"name": "transient_dataset", "role": "id", "identity": {"index_digest": "a" * 64}},
        "evaluation": {"config_identity": "d" * 64},
        "spatial_representation": {"inference_contract": "fixture"},
        "runtime": {"device": "cpu", "precision": "float32"},
        "lineage": {"strategy": "rollout"},
        "timing": {"report": {"cases": []}, "component_availability": {}},
    }


def test_streaming_stager_writes_cases_before_the_marker(tmp_path: Path) -> None:
    """Persist each case at once in its own uncompressed bundle, while the stage stays incomplete until its finalization."""
    root = tmp_path / "streamed"
    stager = _stager(root)
    marker = artifact_contracts.artifact_provenance_path(root)
    for case_id in (_CASE_ID, _CASE_B):
        stager.write_case((_cache_test_record(case_id, mode="autonomous_full"), _cache_test_record(case_id, mode="teacher_forced_one_step")))
        assert (root / artifact._case_payload_path(case_id)).is_file()
        assert not marker.exists()
    index = stager.finalize(provenance=_cache_test_provenance(), case_ids=(_CASE_ID, _CASE_B))

    assert marker.is_file()
    assert index.case_ids == (_CASE_ID, _CASE_B)
    assert sorted(path.name for path in (root / "npz").glob("*.npz")) == [f"{_CASE_ID}.npz", f"{_CASE_B}.npz"]
    with zipfile.ZipFile(root / artifact._case_payload_path(_CASE_ID)) as archive:
        assert {entry.compress_type for entry in archive.infolist()} == {zipfile.ZIP_STORED}


def _write_kept_case(stager: artifact.TransientSequenceArtifactStager, case_id: str, **evidence: Any) -> None:
    """Persist one compact 1 h case with the unavailable horizons it owes and its resume evidence."""
    records = (_cache_test_record(case_id, mode="autonomous_full"), _cache_test_record(case_id, mode="teacher_forced_one_step"))
    _slots, owed = artifact.case_inventory(
        case_id=case_id, dataset_role="id", evaluation_step=records[0].identity["evaluation_step"], trajectory_length=2, last_regular_time_h=1.0
    )
    stager.write_case(records, unavailable_horizons=owed, resume_evidence=evidence)


def test_a_resumed_stage_keeps_an_intact_case_and_writes_a_damaged_or_interrupted_one_again(tmp_path: Path) -> None:
    """
    Of two finished cases the one whose payload changed stays open, beside the partial file of its interruption; the other is not rewritten.

    The artifact lists the cases in the role's order, as without the interruption, although the first one is written last.
    """
    root = tmp_path / "resumable"
    initial = _stager(root, run="run-a")
    for case_id, calls in ((_CASE_B, 5), (_CASE_ID, 4)):
        _write_kept_case(initial, case_id, timing={"forward_calls": calls})
    kept, damaged = (root / artifact._case_payload_path(case_id) for case_id in (_CASE_ID, _CASE_B))
    kept_digest = artifact.common.serialization.file_sha256(kept)
    damaged.write_bytes(b"damaged")
    partial = damaged.with_name(f".{_CASE_B}.partial.npz")
    partial.write_bytes(b"incomplete")

    resumed = _stager(root, run="run-a")
    assert resumed.completed_case_ids == {_CASE_ID}
    assert resumed.completed_case_evidence(_CASE_ID) == {"timing": {"forward_calls": 4}}
    _write_kept_case(resumed, _CASE_B)
    index = resumed.finalize(provenance=_cache_test_provenance(), case_ids=(_CASE_B, _CASE_ID))
    assert index.case_ids == (_CASE_B, _CASE_ID)
    assert list(dict.fromkeys(item["case_id"] for item in index.unavailable_horizons)) == [_CASE_B, _CASE_ID]
    assert artifact.common.serialization.file_sha256(kept) == kept_digest
    assert not partial.exists()

    artifact.cleanup_transient_resume_metadata(root)
    assert {path.name for path in root.iterdir()} == {"artifacts.parquet", artifact_contracts.ARTIFACT_PROVENANCE_FILENAME, "npz"}
    assert len(_loaded_records(root)) == 4


_CLASSICAL_LINES = {name: f"classical_{name}_end_to_end_seconds" for name in ("fast", "accurate")}


def _generate_one_case_role(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cpu_model: str | None = "Test CPU",
    device_type: str = "cpu",
    airflow: artifact_generator.AirflowRequest | None = None,
) -> Any:
    """Run the generator for the one-case ID role into ``tmp_path / "stage"`` on the CPU ``cpu_model``, past run admission and grid resolution.

    A ``cuda`` device records one GPU model; ``airflow`` requests condition C.
    """
    role = _role(_CASE_ID)
    representation = SimpleNamespace(
        source_shape=(2, 2),
        represented_shape=(2, 2),
        spatial_stride=1,
        as_dict=lambda: {"shape": [2, 2], "spatial_stride": 1},
    )
    completed = {
        "config": {"data": {"time_steps_h": [1.0]}, "evaluation": {}, "training": {}},
        "scientific_run_name": "resume-run",
        "effective_config_digest": "b" * 64,
        "checkpoint_identity": {"checkpoint": "c" * 64},
        "selected_checkpoint_sha256": "c" * 64,
        "selected_checkpoint_epoch": 1,
        "normalizer_sha256": "d" * 64,
        "normalizer_state": {},
    }
    monkeypatch.setattr(artifact_generator, "_require_completed_transient", lambda value: value)
    monkeypatch.setattr(
        artifact_generator, "resolve_transient_artifact_spatial_representations", lambda *_args, **_kwargs: (representation, representation)
    )
    monkeypatch.setattr(artifact_generator.runtime_node, "read_cpu_model", lambda: cpu_model)
    gpu_model = "NVIDIA RTX 6000 Ada Generation" if device_type == "cuda" else None
    return artifact_generator.generate_transient_role_artifact(
        run_dir=tmp_path / "run",
        role=role,
        device_resolution=cast(
            "Any",
            SimpleNamespace(
                device=torch.device(device_type),
                as_dict=dict,
                metadata=SimpleNamespace(device_type=device_type, cuda_device_name=gpu_model, pytorch_version=torch.__version__),
            ),
        ),
        dataset_root=tmp_path / "02_datasets",
        staging_root=tmp_path / "stage",
        completed=completed,
        airflow=airflow,
    )


def _run_all_completed_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, airflow: artifact_generator.AirflowRequest | None = None
) -> dict[str, Any]:
    """Finalize exact staged cases without reopening any inference-time owner; return the resume identity the generator opened its stage with."""
    validity = _cache_test_record(_CASE_ID, mode="autonomous_full").prediction_validity
    timing_case = artifact_generator.transient_timing.TransientTimingCase(
        case_id=_CASE_ID,
        repetitions={"drying_no_rollout_model_seconds": (0.25,)},
        device="cpu",
        precision="float32",
        pt_payload_identity="a" * 64,
        warmup_passes=1,
        solver_hostname="solver-node",
        solver_requested_cores=8,
    )
    excluded = artifact_generator._excluded_pipeline_case("c_rollout_incomplete", None)
    failed = {"reason": "drying_solve_failed", "statistics": None, "target": None}
    evidence = {
        "material_family": "lentil",
        "component_availability": {},
        "timing_case": artifact_generator.asdict(timing_case),
        "prediction_validity": transient_validity.aggregate_case_prediction_validity(case_id=_CASE_ID, records=(validity,)),
        "pipeline_case": None if airflow is None else {**excluded, "classical": {"fast": failed, "accurate": failed}},
    }
    finalized: list[dict[str, Any]] = []
    resume_identities: list[dict[str, Any]] = []

    class Stager:
        completed_case_ids = frozenset({_CASE_ID})

        def __init__(self, *_args: Any, resume_identity: Mapping[str, Any], **_kwargs: Any) -> None:
            resume_identities.append(dict(resume_identity))

        def completed_case_evidence(self, value: str) -> dict[str, Any]:
            assert value == _CASE_ID
            return json.loads(json.dumps(evidence))

        def finalize(self, *, provenance: dict[str, Any], case_ids: Sequence[str]) -> object:
            assert tuple(case_ids) == (_CASE_ID,)
            finalized.append(provenance)
            return object()

    monkeypatch.setattr(artifact_generator.sequence_artifact, "TransientSequenceArtifactStager", Stager)
    monkeypatch.setattr(artifact_generator, "_role_provenance", dict)
    monkeypatch.setattr(
        artifact_generator.learning.inference.transient,
        "build_transient_inference_context",
        lambda *_args, **_kwargs: pytest.fail("all-completed resume constructed inference context"),
    )
    monkeypatch.setattr(artifact_generator, "load_role_datasets", lambda *_args, **_kwargs: pytest.fail("all-completed resume loaded Dataset"))
    monkeypatch.setattr(
        artifact_plan, "generation_case_sources", lambda *_args, **_kwargs: pytest.fail("all-completed resume loaded generation sources")
    )
    monkeypatch.setattr(artifact_generator, "materialize_case", lambda *_args, **_kwargs: pytest.fail("all-completed resume materialized a case"))

    result = _generate_one_case_role(tmp_path, monkeypatch, airflow=airflow)

    assert result is not None
    assert len(finalized) == 1
    assert finalized[0]["timing_report"] == {"cases": [json.loads(json.dumps(evidence["timing_case"]))]}
    return resume_identities[0]


_PIPELINE_GRID = (6, 6)  # the drying metrics' H1 interior needs more than 4 points per axis
_AIRFLOW_IDENTITY = {
    "name": "steady-run",
    "effective_config_digest": "e" * 64,
    "best_checkpoint_sha256": "f" * 64,
    "normalizer_sha256": "1" * 64,
    "model_sha256": "2" * 64,
    "train_dataset_id": "steady_dataset",
    "train_dataset_digest": "3" * 64,
}


def test_resume_identity_binds_the_airflow_run_identity_and_never_its_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A C stage resumes only with the same airflow run, also from a renamed folder; a B-only stage differs only by that key.

    A stage with every case written is finalized without loading a network, a Dataset or a Source.
    """
    renamed = [
        _run_all_completed_resume(tmp_path / name, monkeypatch, artifact_generator.AirflowRequest(tmp_path / name / "steady", _AIRFLOW_IDENTITY))
        for name in ("original", "renamed")
    ]
    b_only = _run_all_completed_resume(tmp_path / "b-only", monkeypatch)

    assert renamed[0] == renamed[1]
    assert renamed[0]["airflow_run"] == _AIRFLOW_IDENTITY
    assert {key for key in renamed[0] if renamed[0].get(key) != b_only.get(key)} == {"airflow_run"}


def _pipeline_b_record() -> artifact.TransientSequenceRecord:
    """Return a complete B rollout on a grid and conditioning the drying metrics accept (surface fraction, dry bulk density)."""
    record = _cache_test_record(_CASE_ID, mode="autonomous_full", grid=_PIPELINE_GRID)
    static, scalar = record.static_conditioning.copy(), record.scalar_conditioning.copy()
    static[artifact.STATIC_ORDER.index("rho_bu_dry")] = 700.0
    scalar[2] = 0.5
    return replace(record, static_conditioning=static, scalar_conditioning=scalar)


def _pipeline_case_evidence(status: str) -> dict[str, Any]:
    """
    Return JSON-safe evidence of C and D of one case: C paired with the statistics of its B record, or excluded.

    Whatever became of C, D solved the case in the fast setting, dry at 1.5 h, and failed in the accurate one.
    """
    record = _pipeline_b_record()
    reference = record.reference_states[1:]

    def statistics(offset: float, base: float) -> dict[str, object]:
        return artifact_generator._scope_statistics("cumulative", reference + offset, reference + base, record=record)

    course = {"time_hours": [0.0, 1.0, 2.0], "f_wet_dm": [1.0, 0.75, 0.25], "expected_state_count": 2}
    target = {**artifact.course_evidence(course, calls=2, limit=0.5), "predicted_course": course, "limit": 0.5}
    classical = {
        "fast": {"reason": None, "statistics": statistics(0.05, 0.0), "target": target},
        "accurate": {"reason": "drying_solve_failed: Backflow", "statistics": None, "target": None},
    }
    evidence = {
        "status": "paired",
        "reason": None,
        "airflow_relative_l2": {"u": 0.1, "v": 0.2, "p": 0.3},
        "statistics": {"c_vs_a": statistics(0.2, 0.0), "c_vs_b": statistics(0.2, 0.1), "b_vs_a": statistics(0.1, 0.0)},
    }
    if status == "excluded":
        evidence = artifact_generator._excluded_pipeline_case("c_rollout_incomplete", dict.fromkeys(("u", "v", "p"), 0.5))
    return json.loads(json.dumps({**evidence, "classical": classical}))


def _pipeline_record(cases: Mapping[str, Any]) -> dict[str, Any]:
    """Return the producer's C record of lentil cases, with unit Train scales."""
    return artifact_generator._pipeline_analysis(_AIRFLOW_IDENTITY, cases, materials=dict.fromkeys(cases, "lentil"), normalizer_state={})


def _pipeline_role(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Return the C record of a two-case lentil role, one paired and one excluded."""
    monkeypatch.setattr(artifact_generator.datasets.preprocessing.normalization.TrainScaling, "from_state_dict", lambda _state: object())
    monkeypatch.setattr(artifact_generator.contracts, "output_scales", lambda _scaling, **_kwargs: dict.fromkeys(artifact.STATE_ORDER, 1.0))
    return _pipeline_record({_CASE_ID: _pipeline_case_evidence("paired"), _CASE_B: _pipeline_case_evidence("excluded")})


def test_the_cases_of_d_are_counted_from_its_own_evidence_also_when_c_pairs_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The fast setting solved both cases and C pairs one: one is compared, one lies outside the comparison. The accurate one failed on both.

    Without the paired case D has no error, but still says that it solved the other. The upstream airflow error is the mean over u, v and p of
    the paired case only.
    """
    record = _pipeline_role(monkeypatch)
    assert record["support"] == {"case_count": 2, "paired_case_count": 1, "excluded_case_count": 1}
    assert record["upstream_airflow_relative_l2"] == {"u": 0.1, "v": 0.2, "p": 0.3}
    assert record["upstream_airflow_error"] == pytest.approx(0.2)
    metrics = record["metrics"][artifact_generator.transient_metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE]
    fast, accurate = (record["classical"][name] for name in ("fast", "accurate"))
    assert (fast["case_count"], fast["outside_case_count"], fast["failed_case_count"]) == (1, 1, 0)
    # Offsets of 0.05 (D) and 0.1 (B) from A on every channel, so the errors keep this ratio.
    assert fast["error"] == pytest.approx(0.5 * metrics["drying_surrogate_error"], rel=1e-3)
    assert accurate == {"error": None, "case_count": 0, "outside_case_count": 0, "failed_case_count": 2}

    unpaired = _pipeline_record({_CASE_B: record["cases"][_CASE_B]})
    assert unpaired["c_available"] is False
    assert unpaired["classical"]["fast"] == {"error": None, "case_count": 0, "outside_case_count": 1, "failed_case_count": 0}
    assert unpaired["classical"]["accurate"]["failed_case_count"] == 1


@pytest.mark.parametrize("outcome", ["paired", "c_rollout_incomplete", "foreign_comsol_airflow"])
def test_condition_c_rolls_out_on_the_predicted_airflow_and_pairs_only_complete_rollouts(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    """C runs on the predicted airflow, never COMSOL's; an incomplete C excludes the case, a foreign COMSOL airflow refuses.

    The steady grid is the case grid at stride 2, so only the strided selection of every channel, in u, v, p order, reaches C.
    """
    b_full = _pipeline_b_record()
    static = b_full.static_conditioning.copy()
    airflow_channels = [artifact.STATIC_ORDER.index(name) for name in ("u", "v", "p")]
    static[airflow_channels] = static[0] + np.asarray([10.0, 20.0, 30.0], dtype=np.float32)[:, None, None]  # distinct per channel
    source_shape = tuple(2 * size - 1 for size in _PIPELINE_GRID)
    predicted = torch.arange(3 * source_shape[0] * source_shape[1], dtype=torch.float32).reshape(3, *source_shape)
    reference = torch.zeros((3, *source_shape))
    reference[:, ::2, ::2] = torch.from_numpy(static[airflow_channels] + (1.0 if outcome == "foreign_comsol_airflow" else 0.0))
    prepared: list[dict[str, Any]] = []

    airflow = SimpleNamespace(
        prediction=predicted,
        reference=reference,
        fields=("u", "v", "p"),
        relative_l2={"u": 0.1, "v": 0.2, "p": 0.3},
        cold_model_seconds=0.0,
        warmed_model_seconds=(),
    )

    def prepare(*_args: Any, **kwargs: Any) -> str:
        prepared.append(kwargs)
        return "prepared"

    available = np.ones(1, dtype=bool) if outcome == "paired" else np.zeros(1, dtype=bool)
    full = SimpleNamespace(
        predicted=b_full.predicted_states + 0.1, prediction_available=available, timing=SimpleNamespace(model_calls=1, model_seconds=0.0)
    )
    benchmark = SimpleNamespace(model_calls_per_repetition=1, warmup_passes=1, repetitions=3, cold_model_seconds=0.0, warmed_model_seconds=())
    monkeypatch.setattr(artifact_generator.learning.inference.airflow, "predict_admitted_airflow", lambda *_args, **_kwargs: airflow)
    monkeypatch.setattr(artifact_generator.rollout, "prepare_transient_evaluation_case", prepare)
    monkeypatch.setattr(artifact_generator.rollout, "benchmark_transient_full_rollout", lambda *_args, **_kwargs: benchmark)
    monkeypatch.setattr(artifact_generator.rollout, "rollout_full_autonomous", lambda *_args, **_kwargs: full)
    case = SimpleNamespace(
        case_id=_CASE_ID, static_conditioning=static, transition_count=1, physical_times=np.asarray([0.0, 1.0]), last_regular_time_h=1.5
    )
    representation = SimpleNamespace(
        source_shape=source_shape, y_indices=np.arange(0, source_shape[0], 2), x_indices=np.arange(0, source_shape[1], 2)
    )

    def run() -> Any:
        return artifact_generator._run_pipeline_case(
            cast("Any", SimpleNamespace(airflow_model=object())),
            cast("Any", case),
            admitted=cast("Any", object()),
            b_full=b_full,
            representation=cast("Any", representation),
        )

    if outcome == "foreign_comsol_airflow":
        with pytest.raises(RuntimeError, match="differs from the case's own static u, v, p"):
            run()
        return
    result = run()
    evidence = result.evidence
    assert evidence["status"] == ("paired" if outcome == "paired" else "excluded")
    assert (evidence["reason"] or "").startswith("" if outcome == "paired" else outcome)
    # C's one call reached 1 h of a case stored to 1.5 h: its COMSOL ratios will be unavailable.
    assert result.support == {"represented_extent_h": 1.0, "last_regular_time_h": 1.5, "full_support": False}
    assert prepared[0]["airflow_source"] == "external"
    np.testing.assert_array_equal(prepared[0]["external_airflow"], predicted.numpy()[:, ::2, ::2])
    assert evidence["airflow_relative_l2"] == {"u": 0.1, "v": 0.2, "p": 0.3}
    assert (evidence["statistics"] is None) == (outcome != "paired")


_WIRING_GRID = (5, 7)  # unequal axes, each long enough for the drying metrics' H1 interior
_WIRING_CASES = (
    "lentil__case_0001__000000000001",  # staged first, so an interrupted build keeps it; its airflow prediction is refused
    "lentil__case_0002__000000000002",
    "lentil__case_0003__000000000003",
    "chickpea__case_0004__000000000004",
)
_WIRING_REFUSAL = "non-finite airflow"
_WIRING_COMPLETION = _completion(0.9, 0.8, 0.7, 0.6, 0.4, stop_h=3.5)
_WIRING_GENERATION_TIMING = {
    "solver_hostname": "solver-node",
    "solver_requested_cores": 8,
    "scientific_solver_seconds": 100.0,
    "comsol_process_seconds": 120.0,
    "transient_drying_solver_seconds": 80.0,
    "stationary_airflow_solver_seconds": 20.0,
    "generation_compute_end_to_end_seconds": 150.0,
}


class _InterruptedBuildError(Exception):
    """Stop a canonical build after its first case was staged, as a killed job would."""


def _wiring_stored(case_id: str) -> datasets.contracts.transient.StoredTransientCase:
    """Return one case stored hourly to 3 h (three 1 h transitions) whose COMSOL u, v and p differ by channel and by case."""
    index = int(case_id[-1])
    y, x = np.meshgrid(*(np.arange(size, dtype=np.float32) for size in _WIRING_GRID), indexing="ij")
    static = np.zeros((len(artifact.STATIC_ORDER), *_WIRING_GRID), dtype=np.float32)
    fields = {
        "x": x,
        "y": y,
        "u": 0.1 * index * (1 + x),
        "v": 0.02 * index * (1 + y),
        "p": 1000 + 10 * index + x * y,
        "eps_bed": 0.4,
        "rho_bu_dry": 700.0,
    }
    for name, values in fields.items():
        static[artifact.STATIC_ORDER.index(name)] = values
    start = np.asarray([300.0 + 0.1 * index, 0.5, 12.0, 10.0], dtype=np.float32)
    change = np.asarray([1.0, 0.0, -1.0, -1.0], dtype=np.float32)
    states = (start + np.arange(4, dtype=np.float32)[:, None] * change)[:, :, None, None] * np.ones(_WIRING_GRID, dtype=np.float32)
    return datasets.contracts.transient.StoredTransientCase(
        package_case_id=case_id,
        states=np.ascontiguousarray(states),
        state_time=np.arange(4, dtype=np.float64),
        stored_interval_h=1.0,
        static=static,
        scalars=np.asarray([1.0, 0.5, 0.25, 25000.0, 1.0, 0.01, 1.0, 0.2, 1000.0], dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, 3.5]), np.asarray([[300.0, 0.01], [320.0, 0.02]])),
        exact_stop_time=3.5,
        exact_stop_state=np.ascontiguousarray(states[-1]),
    )


def _wiring_case(
    case_id: str, step: artifact_plan.EvaluationStep = _STEP, *, dataset_role: artifact.DatasetRole = "id"
) -> rollout.TransientEvaluationCase:
    """Return the stored wiring case at ``step``."""
    metadata = {"dataset_materialization_seconds": 0.001}
    return rollout.assemble_transient_evaluation_case(
        _wiring_stored(case_id), time_step_h=step.time_step_h, step_mode=step.step_mode, dataset_role=dataset_role, metadata=metadata
    )


_WIRING_FIXED_VALUES = {
    "cp_w": 4180.0,
    "h_fg": 2.45e6,
    "D_v_air": 2.5e-5,
    "M_v": 0.018015,
    "U_wall": 0.5,
    "p_ref": 101325.0,
    "phi_clip_min": 1e-6,
    "phi_clip_max": 0.999,
    "T_kin_ref": 308.15,
}
_WIRING_SETTINGS = {"fast": {"stride": 2, "step_h": 1.0}, "accurate": {"stride": 1, "step_h": 0.25}}  # they fit the 5 x 7 wiring grid


def _wiring_flow_inputs(case_id: str) -> dict[str, np.ndarray]:
    """Return the steady inputs of one case by name: a uniform bed that is singular for the first case and has backflow at its inlet for the last."""
    index = int(case_id[-1])
    static = dict(zip(artifact.STATIC_ORDER, _wiring_stored(case_id).static, strict=True))
    permeability = np.full(_WIRING_GRID, np.nan if case_id == _WIRING_CASES[0] else -8.0)
    pressure = np.full(_WIRING_GRID, 100.0 + 10.0 * index) - (60.0 * static["x"] if case_id == _WIRING_CASES[-1] else 0.0)
    bed = {"Kxx": permeability, "Kxy": np.zeros(_WIRING_GRID), "Kyy": permeability, "eps_bed": static["eps_bed"]}
    return {"x": static["x"], "y": static["y"], **bed, "p_in_bc": pressure}


class _InProcessWorker:
    """Run D's solves in the test process, where a spawned one would cost seconds per build."""

    def submit(self, function: Any, *args: Any, **options: Any) -> SimpleNamespace:
        """Return a finished task."""
        solved = function(*args, **options)
        return SimpleNamespace(result=lambda: solved)


def _wiring_increment(request: inference.TransientPreparedRequest) -> torch.Tensor:
    """Return the fake drying model's increment per transition, driven by the request's u and v so that B and C differ."""
    u, v = request.static[0, 2], request.static[0, 3]
    return torch.stack((1.0 + u, torch.zeros_like(u), -0.5 - v, torch.full_like(u, -0.25)))


def _wiring_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """
    Stub the run, Dataset, Source and model owners of a four-case role (three lentil, one chickpea) and of one steady run.

    The generator, rollouts, metrics, timing, staging, admission and publication run unchanged. The fake drying model
    logs the request of each rollout with the u, v, p it receives; the fake airflow admission logs the cases it admits; the fake steady model
    predicts each case's COMSOL u, v, p with a per-channel bias and refuses the first case.
    """
    root = tmp_path.resolve()
    run_dir = root / "run"
    run_dir.mkdir()
    common.paths.resolve_run_config_path(run_dir).write_text(json.dumps({"run": {"name": "wiring-run"}}), encoding="utf-8")
    role = _role(*_WIRING_CASES)
    plan = artifact_plan.ArtifactPlan(
        run_dir=run_dir, run_name="wiring-run", task="transient_drying", id_role=role, ood_roles={}, evaluation_step=_STEP
    )
    completed = {
        "config": {
            "task": "transient_drying",
            "data": {"time_steps_h": [1.0]},
            "evaluation": {"metrics": ["wiring"], "objective": "wiring"},
            "training": {},
        },
        "scientific_run_name": "wiring-run",
        "effective_config_digest": "b" * 64,
        "checkpoint_identity": {"checkpoint": "c" * 64},
        "selected_checkpoint_sha256": "c" * 64,
        "selected_checkpoint_epoch": 1,
        "normalizer_sha256": "d" * 64,
        "normalizer_state": {},
        "split_indices": {},
        "summary": {},
    }
    cases = {case_id: _wiring_case(case_id) for case_id in _WIRING_CASES}
    comsol = {case_id: torch.from_numpy(case.static_conditioning[2:5].copy()) for case_id, case in cases.items()}
    sources = {
        case_id: {"campaign_name": "campaign", "material_family": case_id.split("__")[0], "case_id": f"source_{case_id[-1]}"} for case_id in cases
    }
    harness = SimpleNamespace(
        run_dir=run_dir,
        completed=completed,
        dataset_root=root / "02_datasets",
        airflow_dir=root / "steady-run",
        comsol=comsol,
        predicted={case_id: 1.1 * airflow + torch.tensor([0.01, 0.002, 5.0])[:, None, None] for case_id, airflow in comsol.items()},
        picks=[],
        interrupt=False,
    )

    def rolled(before: torch.Tensor, request: inference.TransientPreparedRequest) -> torch.Tensor:
        return before + torch.arange(1.0, request.length + 1.0)[None, :, None, None, None] * _wiring_increment(request)

    def admit(_steady: Any, *, picks: list[dict[str, str]], **_kwargs: Any) -> list[Any]:
        admitted = [next(case_id for case_id, source in sources.items() if source["case_id"] == pick["case_id"]) for pick in picks]
        harness.picks.append(admitted)
        return [SimpleNamespace(package_case_id=case_id, source_identity=dict(sources[case_id]), admitted=None) for case_id in admitted]

    def interpret(_admitted: Any, *, package_case_id: str, task: Any) -> tuple[None, torch.Tensor]:
        fields = _wiring_flow_inputs(package_case_id)
        return None, torch.from_numpy(np.stack([fields[name] for name in task.input_names]).astype(np.float32))

    def predict(_steady: Any, admitted: Any, *, repetitions: int, **_kwargs: Any) -> Any:
        case_id = admitted.package_case_id
        if case_id == _WIRING_CASES[0]:
            raise ValueError(_WIRING_REFUSAL)
        index = int(case_id[-1])
        return SimpleNamespace(
            prediction=harness.predicted[case_id],
            reference=comsol[case_id],
            fields=("u", "v", "p"),
            relative_l2={"u": 0.1 * index, "v": 0.2 * index, "p": 0.3 * index},
            cold_model_seconds=0.5,
            warmed_model_seconds=(0.25,) * repetitions,
        )

    def materialize(spec: Any, *, dataset_role: artifact.DatasetRole) -> tuple[Any, ...]:
        if harness.interrupt and spec.package_case_id != _WIRING_CASES[0]:
            raise _InterruptedBuildError
        case = _wiring_case(spec.package_case_id, spec.evaluation_step, dataset_role=dataset_role)
        return spec.package_case_id, {}, _wiring_stored(spec.package_case_id), case, "e" * 64

    def plan_at(_completed: Any, *, time_step_h: float | None = None, **_kwargs: Any) -> artifact_plan.ArtifactPlan:
        step = _STEP if time_step_h is None else artifact_plan.evaluation_step(completed, time_step_h)
        id_role = replace(role, evaluation_step=step)
        validation = replace(id_role, split="validation", dataset_role="validation")  # the same cases stand for the validation membership
        return replace(plan, id_role=id_role, validation_role=validation, evaluation_step=step)

    def base_identity(*, completed: Mapping[str, Any], role: Any, case: Any, pt_identity: str, **_kwargs: Any) -> dict[str, Any]:
        return {
            **_identity(),
            "case_id": case.case_id,
            "dataset_role": role.dataset_role,
            "material_family": case.case_id.split("__")[0],
            "dataset_identity": artifact_generator._case_dataset_identity(role, case.case_id),
            "simulation_identity": {"package_case_id": case.case_id},
            "spatial_representation": artifact.build_transient_spatial_identity(case.static_conditioning),
            "pt_payload_identity": pt_identity,
            "evaluation_config_identity": artifact.evaluation_protocol_identity(
                completed["config"]["evaluation"], evaluation_step=case.evaluation_step
            ),
            "evaluation_step": case.evaluation_step,
        }

    def build_context(*, airflow_model: Any, **_kwargs: Any) -> inference.TransientInferenceContext:
        scaling = SimpleNamespace(spatial_shape=_WIRING_GRID, regular_horizon=168.0, device=torch.device("cpu"))
        return replace(
            _context(), scaling=scaling, training_spatial_shape=_WIRING_GRID, evaluation_spatial_shape=_WIRING_GRID, airflow_model=airflow_model
        )

    representation = artifact.full_grid_representation(_WIRING_GRID)
    _run_analysis(monkeypatch, "a" * 64)
    monkeypatch.delenv(common.paths.JOB_LOG_OWNERS_ENVIRONMENT_VARIABLE, raising=False)
    for name in ("validate_completed_run", "validate_evaluable_run"):
        monkeypatch.setattr(artifact_service.experiments.run, name, lambda _path: completed)
    monkeypatch.setattr(
        artifact_service.experiments.config.loader, "validate_resolved_task_contract", lambda _config: SimpleNamespace(id="transient_drying")
    )
    monkeypatch.setattr(artifact_plan, "artifact_plan_from_completed", plan_at)
    monkeypatch.setattr(
        artifact_plan,
        "generation_case_sources",
        lambda role, **_kwargs: {case_id: _admitted_source(_wiring_stored(case_id), source_identity=sources[case_id]) for case_id in role.case_ids},
    )
    monkeypatch.setattr(artifact_loader, "_physical_split", lambda _split: {})
    monkeypatch.setattr(artifact_generator, "resolve_transient_artifact_spatial_representations", lambda _completed: (representation, representation))
    repository = {"commit": None, "dirty": None}
    parent = {
        "kind": "grouped",
        "parent_available": True,
        "parent_label": "transient_parent",
        "parent_identity_sha256": "a" * 64,
        "source_repository": repository,
        "child_source_repository": repository,
    }
    monkeypatch.setattr(artifact_generator, "_parent_experiment_evidence", lambda _completed: parent)
    monkeypatch.setattr(artifact_generator, "_lineage", lambda _completed: {"strategy": "rollout"})
    monkeypatch.setattr(artifact_generator, "_base_identity", base_identity)
    monkeypatch.setattr(
        artifact_generator, "load_role_datasets", lambda role, **_kwargs: (SimpleNamespace(case_ids=role.case_ids, close=lambda: None),)
    )
    monkeypatch.setattr(
        artifact_generator,
        "case_materialization_specs",
        lambda loaded, *, evaluation_step: tuple(
            SimpleNamespace(package_case_id=case_id, material_family=case_id.split("__")[0], evaluation_step=evaluation_step)
            for item in loaded
            for case_id in item.case_ids
        ),
    )
    monkeypatch.setattr(artifact_generator, "materialize_case", materialize)
    canonical = {"completion": _WIRING_COMPLETION, "scalar_conditioning": {"X_target_wb": 0.05}}
    monkeypatch.setattr(artifact_generator, "canonical_case_evidence", lambda *_args, **_kwargs: (canonical, dict(_WIRING_GENERATION_TIMING)))
    monkeypatch.setattr(artifact_generator.runtime_node, "read_cpu_model", lambda: "Test CPU")
    monkeypatch.setattr(artifact_generator.datasets.preprocessing.normalization.TrainScaling, "from_state_dict", lambda _state: object())
    monkeypatch.setattr(artifact_generator.contracts, "output_scales", lambda _scaling, **_kwargs: dict.fromkeys(artifact.STATE_ORDER, 1.0))
    monkeypatch.setattr(
        artifact_generator, "resolve_airflow_request", lambda path: artifact_generator.AirflowRequest(Path(path), dict(_AIRFLOW_IDENTITY))
    )
    monkeypatch.setattr(
        artifact_generator,
        "_load_airflow_model",
        lambda airflow, _resolution: SimpleNamespace(run_name="steady-run", identity=dict(airflow.identity)),
    )
    monkeypatch.setattr(artifact_generator.learning.inference.airflow, "admit_cases_airflow", admit)
    monkeypatch.setattr(artifact_generator.learning.inference.airflow, "predict_admitted_airflow", predict)
    monkeypatch.setattr(artifact_generator.generated_batch, "interpret_admitted_source_case", interpret)
    monkeypatch.setattr(datasets.packages.reproduction, "dataset_scientific_fixed_values", lambda *_args, **_kwargs: dict(_WIRING_FIXED_VALUES))
    monkeypatch.setattr(classical_solvers.drying, "SETTINGS", _WIRING_SETTINGS)
    monkeypatch.setattr(classical_cases, "one_core_worker", _InProcessWorker)
    monkeypatch.setattr(inference, "build_transient_inference_context", build_context)
    harness.requests, _initial_states = _install_network(
        monkeypatch, rolled, teacher_forced=lambda before, request: before + _wiring_increment(request)
    )
    return harness


def _wiring_canonical_build(harness: SimpleNamespace, role: artifact.DatasetRole = "id") -> dict[str, Any]:
    """Build one role of the run through the canonical entry point with condition C and return its published provenance."""
    artifact_service.build_artifacts(
        dataset_root=harness.dataset_root, roles=(role,), run_dir=harness.run_dir, device_policy="cpu", airflow_run_dir=harness.airflow_dir
    )
    step_root = common.paths.resolve_analysis_root(harness.run_dir) / role / _STEP.folder_name
    return json.loads(artifact_contracts.artifact_provenance_path(step_root).read_text(encoding="utf-8"))


def _wiring_speedup(provenance: Mapping[str, Any], name: str) -> artifact_generator.transient_timing.SpeedupSummary:
    """Return one speed-up derived from the timing cases that a published role holds."""
    return artifact_generator.transient_timing.admit_transient_timing_report(provenance["timing"]["report"]).speedups[name]


def _wiring_bounded_build(harness: SimpleNamespace, output_root: Path, *, condition_c: bool) -> dict[str, Any]:
    """Build the third case through the bounded entry point, with or without condition C, and return its published provenance."""
    artifact_service.build_scoped_transient_artifact(
        run_dir=harness.run_dir,
        dataset_root=harness.dataset_root,
        output_root=output_root,
        split="id",
        case_ids=[_WIRING_CASES[2]],
        device_policy="cpu",
        airflow_run_dir=harness.airflow_dir if condition_c else None,
    )
    return json.loads(artifact_contracts.artifact_provenance_path(output_root).read_text(encoding="utf-8"))


def test_a_canonical_c_build_keeps_an_interrupted_exclusion_and_reduces_times_and_feeds_both_conditions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Through the canonical entry point, an exclusion staged before an interruption reaches the final pipeline record.

    B rolls out on each case's COMSOL u, v, p and C on its predicted u, v, p in channel order; the C reductions weight
    cases equally within a material and materials equally; only paired cases have pipeline speed-ups; and a bounded C
    build of one case yields that case's C evidence of the canonical build.
    """
    harness = _wiring_harness(tmp_path, monkeypatch)
    refused, *paired = _WIRING_CASES
    harness.interrupt = True
    with pytest.raises(_InterruptedBuildError):
        _wiring_canonical_build(harness)
    harness.interrupt = False
    provenance = _wiring_canonical_build(harness)

    pipeline = provenance["evaluation"]["pipeline_analysis"]
    assert {name: value for name, value in pipeline["cases"][refused].items() if name != "classical"} == {
        "status": "excluded",
        "reason": f"airflow_prediction_refused: {_WIRING_REFUSAL}",
        "airflow_relative_l2": None,
        "statistics": None,
    }
    assert pipeline["support"] == {"case_count": 4, "paired_case_count": 3, "excluded_case_count": 1}
    assert harness.picks == [list(_WIRING_CASES), paired]  # the resumed build admits its open cases only
    conditions = {(case_id, "B"): harness.comsol[case_id] for case_id in _WIRING_CASES} | {
        (case_id, "C"): harness.predicted[case_id] for case_id in paired
    }
    received = [[label for label, airflow in conditions.items() if torch.equal(seen.static[0, 2:5], airflow)] for seen in harness.requests]
    assert all(len(labels) == 1 for labels in received)
    assert {labels[0] for labels in received} == set(conditions)
    # Two lentil cases and one chickpea case: lentil's mean of 0.2 and 0.3 and chickpea's 0.4 weigh one half each.
    assert pipeline["upstream_airflow_relative_l2"]["u"] == pytest.approx((0.25 + 0.4) / 2)
    metrics = pipeline["metrics"][artifact_generator.transient_metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE]

    def objective(name: str, materials: Mapping[str, str]) -> float:
        accumulator = artifact_generator.transient_metrics.TransientMetricAccumulator
        return artifact_generator.transient_metrics.drying_objective(
            (
                accumulator.from_state_dict(pipeline["cases"][case_id]["statistics"][name]).case_statistics(case_id, materials[case_id])
                for case_id in paired
            ),
            train_scales=dict.fromkeys(artifact.STATE_ORDER, 1.0),
        )

    for name, key in (("c_vs_a", "complete_pipeline_error"), ("c_vs_b", "airflow_substitution_discrepancy")):
        assert metrics[key] == pytest.approx(objective(name, {case_id: case_id.split("__")[0] for case_id in paired}))
        assert metrics[key] != pytest.approx(objective(name, dict.fromkeys(paired, "lentil")))
    # B and C differ in their increments of T only by the airflow u: C's is 1.1 * u_B + 0.01, u_B = 0.1 * i * (1 + x), so after j hours
    # (j = 1, 2, 3) their T differs by j * (0.1 * u_B + 0.01) on each of the 5 rows.
    for case_id in paired:
        delta_u = 0.01 * (int(case_id[-1]) * (1 + np.arange(7)) + 1)
        assert pipeline["cases"][case_id]["statistics"]["c_vs_b"]["field_statistics"][0][1] == pytest.approx(14 * 5 * np.sum(delta_u**2), rel=1e-4)
    for name in ("full_pipeline_solver_speedup", "comsol_process_speedup"):
        speedups = {item.case_id: item for item in _wiring_speedup(provenance, name).cases}
        assert {case_id for case_id, item in speedups.items() if item.speedup} == set(paired)
        assert speedups[refused].unavailable_reason == pipeline["cases"][refused]["reason"]
    bounded = _wiring_bounded_build(harness, tmp_path.resolve() / "bounded", condition_c=True)
    assert harness.picks[-1] == [_WIRING_CASES[2]]
    assert bounded["evaluation"]["pipeline_analysis"]["cases"] == {_WIRING_CASES[2]: pipeline["cases"][_WIRING_CASES[2]]}


def test_a_c_build_solves_d_in_its_own_process_counts_its_failures_and_sums_its_times(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    D solves each case from its own permeability, inlet pressure and first state: the first case is singular, the last has backflow.

    A failure keeps the solver's message and is counted. The solves run in the spawned process here and give what a direct call gives. The
    speed-ups are ratios of the summed times of the cases D solved, one solve each. The reloaded artifact shows D's errors, and beside B's
    its drying-time errors over the paired cases: every bed is below the target from the start, 3.25 h before COMSOL reaches it.
    """
    spawned = classical_cases.one_core_worker
    harness = _wiring_harness(tmp_path, monkeypatch)
    monkeypatch.setattr(classical_cases, "one_core_worker", spawned)
    provenance = _wiring_canonical_build(harness)
    spawned().shutdown()
    spawned.cache_clear()
    singular, *solved, backflow = _WIRING_CASES
    pipeline, timing = provenance["evaluation"]["pipeline_analysis"], provenance["timing"]
    cases = {case_id: item["classical"] for case_id, item in pipeline["cases"].items()}

    assert all(item["reason"].startswith("airflow_solve_failed: ") for item in cases[singular].values())
    assert all("Backflow" in item["reason"] for item in cases[backflow].values())
    counts = {"case_count": 2, "outside_case_count": 0, "failed_case_count": 2}
    assert all({name: entry[name] for name in counts} == counts for entry in pipeline["classical"].values())
    for case_id in solved:
        stored = _wiring_stored(case_id)
        inputs = {name: field.astype(np.float32) for name, field in _wiring_flow_inputs(case_id).items()}
        flow = classical_solvers.flow.FlowProblem.from_inputs(inputs)
        rule = {"target_wet_basis": 0.05, "target_fraction_limit": 0.5}
        fixed = physics.DryingFixedValues(**_WIRING_FIXED_VALUES)
        direct, states, _seconds = classical_cases.solve_case(stored, flow, fixed, _WIRING_SETTINGS, times=np.arange(4.0), calls=3, rule=rule)
        record = cast("Any", SimpleNamespace(static_conditioning=stored.static, scalar_conditioning=stored.scalars))
        for name, item in cases[case_id].items():
            assert item["target"] == direct[name]["target"]
            expected = cast("Any", artifact_generator._scope_statistics("cumulative", states[name], stored.states[1:], record=record))
            np.testing.assert_allclose(item["statistics"]["field_statistics"], expected["field_statistics"], rtol=1e-6)

    components = {case_id: timing["component_availability"][case_id]["classical_solver"] for case_id in solved}
    assert all((item["cores"], item["cpu_model"], item["full_support"]) == (1, "Test CPU", True) for item in components.values())
    for setting in ("fast", "accurate"):
        for reference, clock in (("solver", 100.0), ("process", 120.0)):
            speedup = _wiring_speedup(provenance, f"classical_{setting}_{reference}_speedup")
            assert (speedup.available_count, speedup.unavailable_count) == (2, 2)
            assert speedup.ratio_of_sums == pytest.approx(2 * clock / sum(item["seconds"][setting] for item in components.values()))

    loaded = artifact_loader.admit_role_artifact(harness.run_dir, harness.completed, selection_role="id", time_step_h=1.0)
    evaluation = transient_session.TransientEvaluationSession({"ID": cast("Any", loaded.data)})
    (degradation,) = evaluation.pipeline_degradation().values()
    evaluation.close()
    assert degradation.classical == pipeline["classical"]
    assert degradation.drying_time_errors == {"B/A": (3.25, 3), "D/A fast": (3.25, 2), "D/A accurate": (3.25, 2)}


def test_validation_runs_the_pipeline_conditions_and_neither_releases_nor_blocks_a_held_out_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ``validation`` publishes A, B, C and the speed-ups below ``analysis/validation``, reloads as that role, and leaves the ID role missing.

    After a change of the analysis code the held-out role is released beside the older validation artifact. Each side answers for its own
    freshness only: a rebuild of one side need not name the other side's stale artifact.
    """
    harness = _wiring_harness(tmp_path, monkeypatch)
    provenance = _wiring_canonical_build(harness, "validation")

    assert provenance["dataset"]["role"] == "validation"
    pipeline = provenance["evaluation"]["pipeline_analysis"]
    assert (pipeline["c_available"], pipeline["support"]["paired_case_count"]) == (True, 3)
    assert _wiring_speedup(provenance, "full_pipeline_solver_speedup").available_count == 3
    loaded = artifact_loader.admit_role_artifact(harness.run_dir, harness.completed, selection_role="validation", time_step_h=1.0)
    assert isinstance(loaded.data, evaluation_tables.TransientEvaluationInput)
    assert not isinstance(loaded.data.source, tuple)
    assert {(summary.dataset_role, summary.identity["evaluation_assignment"]) for summary in loaded.data.source.summaries} == {("validation", None)}
    loaded.close()
    with pytest.raises(artifact_loader.MissingEvaluationArtifactsError, match="--split id"):
        artifact_loader.admit_role_artifact(harness.run_dir, harness.completed, selection_role="id", time_step_h=1.0)

    def build(role: artifact.DatasetRole, digest: str, *, rebuild: bool = False) -> dict[str, str]:
        """Build one role with the analysis code ``digest`` and return the first digit of every published role's recorded producer."""
        _run_analysis(monkeypatch, digest * 64)
        artifact_service.build_artifacts(
            dataset_root=harness.dataset_root,
            roles=(role,),
            run_dir=harness.run_dir,
            device_policy="cpu",
            airflow_run_dir=harness.airflow_dir if role == "validation" else None,
            rebuild=rebuild,
        )
        markers = common.paths.resolve_analysis_root(harness.run_dir).glob(f"*/{_STEP.folder_name}/{artifact_contracts.ARTIFACT_PROVENANCE_FILENAME}")
        return {marker.parts[-3]: json.loads(marker.read_text(encoding="utf-8"))["producer"]["analysis_sha256"][0] for marker in markers}

    with pytest.raises(ValueError, match="implementation changed"):  # stale as the requested result itself
        build("validation", "b")
    assert build("id", "b") == {"validation": "a", "id": "b"}
    assert build("id", "c", rebuild=True) == {"validation": "a", "id": "c"}
    assert build("validation", "d", rebuild=True) == {"validation": "d", "id": "c"}


def test_a_reached_negative_water_case_keeps_its_mark_count_target_error_and_speedup_through_the_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    One lentil case falls below zero water in its first hour and so crosses the target at 0.5 h; it reloads as evidence like any other.

    Its mark and its three negative states survive persistence, its target time is paired with the reference's 3.25 h, and its
    complete rollout keeps the drying and the full-pipeline speed-up. The other cases never reach the target and stay unmarked.
    """
    harness = _wiring_harness(tmp_path, monkeypatch)
    marked, increment = _WIRING_CASES[2], _wiring_increment

    def drying(request: inference.TransientPreparedRequest) -> torch.Tensor:
        """Return the harness's increment; the marked case loses 20 kg/m³ more water per hour, on either airflow."""
        change = increment(request)
        if any(torch.equal(request.static[0, 2:5], airflows[marked]) for airflows in (harness.comsol, harness.predicted)):
            change[[artifact.STATE_ORDER.index(name) for name in ("w_surf", "w_int")]] -= 20.0
        return change

    monkeypatch.setitem(globals(), "_wiring_increment", drying)
    canonical = {"completion": _WIRING_COMPLETION, "scalar_conditioning": {"X_target_wb": 0.01}}  # below every state but the marked case's
    monkeypatch.setattr(artifact_generator, "canonical_case_evidence", lambda *_args, **_kwargs: (canonical, dict(_WIRING_GENERATION_TIMING)))
    _wiring_canonical_build(harness)

    loaded = artifact_loader.admit_role_artifact(harness.run_dir, harness.completed, selection_role="id", time_step_h=1.0)
    assert isinstance(loaded.data, evaluation_tables.TransientEvaluationInput)
    rows = loaded.data.table.rows.query("mode == 'autonomous_full'").set_index("case_id")
    assert {case_id for case_id, mark in rows["predicted_negative_water"].items() if mark} == {marked}
    assert rows.loc[marked, "prediction_validity_status"] == validity_contract.FINITE_BUT_PHYSICALLY_INVALID
    for name in ("drying_only_solver_speedup", "full_pipeline_solver_speedup"):
        assert any(item.case_id == marked and item.speedup for item in _wiring_speedup(loaded.data.table.metadata.artifact_provenance, name).cases)
    evaluation = transient_session.TransientEvaluationSession({"ID": loaded.data})
    table = evaluation.dataset_dataframe(modes=("autonomous_full",)).query("scope == 'cumulative'").set_index("material_family")
    cases = evaluation.case_dataframe(modes=("autonomous_full",)).query("scope == 'cumulative'").set_index("case_id")
    evaluation.close()
    # Reference and prediction up to their own end: 3.25 h, and 0.5 h for the marked case or the last chain time of 3 h.
    assert cases.loc[marked, "error_time_to_target"] == pytest.approx(0.5 - 3.25)
    assert np.isnan(cases["predicted_time_to_target"].drop(marked).astype(float)).all()
    ends = pd.Series({case_id: 0.5 if case_id == marked else 3.0 for case_id in cases.index})
    np.testing.assert_allclose(cases["predicted_fan_kwh"] / cases["reference_fan_kwh"], ends[cases.index] / 3.25)
    np.testing.assert_allclose(cases["error_heat_kwh"], cases["predicted_heat_kwh"] - cases["reference_heat_kwh"])
    assert (cases["error_heat_kwh"] < 0.0).all()
    assert table["bulk_moisture_negative_water_count"].to_dict() == {"lentil": 3, "chickpea": 0}
    assert table["predicted_target_negative_water_count"].to_dict() == {"lentil": 1, "chickpea": 0}
    assert table["target_time_error_count"].to_dict() == {"lentil": 1, "chickpea": 0}
    # All three states of the marked case are invalid, of the nine that the three lentil cases expect.
    assert cases["invalid_state_count"].to_dict() == {case_id: 3 * (case_id == marked) for case_id in cases.index}
    assert table["invalid_state_share"].to_dict() == {"lentil": pytest.approx(3 / 9), "chickpea": 0.0}
    assert table["wet_tail_error_count"].to_dict() == {"lentil": 3, "chickpea": 1}
    assert table.loc["lentil", "wet_tail_error_points_mae"] == pytest.approx(
        cases.query("material_family == 'lentil'")["wet_tail_error_points"].abs().mean()
    )
    assert table.loc["lentil", "target_time_error_mean"] == pytest.approx(0.5 - 3.25)


def test_an_untrained_step_is_built_into_its_labelled_folder_and_reloaded_through_the_shared_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A step the run was not trained on builds into its untrained folder, reloads as that step and is reused by a second build.

    Its 2 h chain ends at 2 h of cases stored to 3 h, so its drying clocks are not compared with COMSOL.
    """
    harness = _wiring_harness(tmp_path, monkeypatch)

    def build() -> None:
        artifact_service.build_artifacts(
            dataset_root=harness.dataset_root, roles=("id",), run_dir=harness.run_dir, device_policy="cpu", time_steps_h=[2.0]
        )

    build()
    rollouts = len(harness.requests)
    step = artifact_plan.EvaluationStep(2.0, "untrained_step")
    root = common.paths.resolve_id_analysis_dir(harness.run_dir) / step.folder_name
    provenance = json.loads(artifact_contracts.artifact_provenance_path(root).read_text(encoding="utf-8"))
    assert root.name.endswith("-untrained")
    assert provenance["evaluation"]["evaluated_step"] == step.as_dict()
    drying = _wiring_speedup(provenance, "drying_only_solver_speedup").cases
    assert {item.unavailable_reason for item in drying} == {"model_rollout_ends_before_last_stored_regular_time"}

    loaded = artifact_loader.admit_role_artifact(harness.run_dir, harness.completed, selection_role="id", time_step_h=2.0)
    assert isinstance(loaded.data, evaluation_tables.TransientEvaluationInput)
    assert not isinstance(loaded.data.source, tuple)  # an admitted role is served by its index
    summaries = loaded.data.source.summaries
    assert loaded.root == root
    assert {(summary.time_step_h, summary.step_mode) for summary in summaries} == {(2.0, "untrained_step")}
    build()
    assert len(harness.requests) == rollouts  # the second build admits the published step instead of rolling out again


def test_a_bounded_c_build_counts_its_c_work_keeps_b_and_is_never_admitted_as_the_role(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Through the bounded entry point, condition C adds exactly its forwards and model seconds to the reported progress.

    Those are the steady forwards, C's benchmark and C's full rollout; B's records stay those of a build without C, and
    the one-case artifact is refused where the complete role is read.
    """
    harness = _wiring_harness(tmp_path, monkeypatch)
    root = tmp_path.resolve()
    reported: list[dict[str, Any]] = []
    monkeypatch.setattr(artifact_performance.ArtifactProgressReporter, "case_completed", lambda _self, **work: reported.append(work))
    for name in ("b", "c"):
        _wiring_bounded_build(harness, root / name, condition_c=name == "c")

    before, after = reported  # one case per build
    # Three transitions: steady cold, warm-up and three timed forwards; a C benchmark of one cold, one warm-up and three
    # timed rollouts; one full C rollout (0.5 + 3 x 0.25 steady seconds, 0.06 per C rollout).
    assert after["forward_calls"] - before["forward_calls"] == 5 + 5 * 3 + 3
    assert after["timed_forward_calls"] - before["timed_forward_calls"] == 4 + 4 * 3 + 3
    assert after["model_forward_seconds"] - before["model_forward_seconds"] == pytest.approx(1.25 + 5 * 0.06)
    b_records = [
        next(
            summary.metric_statistics
            for summary in artifact.load_transient_sequence_artifact_index(root / name).summaries
            if summary.mode == "autonomous_full"
        )
        for name in ("b", "c")
    ]
    assert b_records[0] == b_records[1]
    with pytest.raises(artifact_loader.IncompatibleEvaluationArtifactsError, match="saved complete-case membership"):
        artifact_loader.admit_role_artifact(harness.run_dir, harness.completed, selection_role="id", root=root / "b", time_step_h=1.0)


def _run_analysis(monkeypatch: pytest.MonkeyPatch, digest: str) -> None:
    """Make ``digest`` the running transient analysis implementation."""
    running = SimpleNamespace(name="analysis_transient_drying", sha256=lambda: digest)
    monkeypatch.setitem(artifact_generator.contracts.ANALYSIS_PROJECTIONS, "transient_drying", running)


class _InferenceStartedError(Exception):
    """The generator found a case left to compute and began building its inference owners."""


def test_a_partial_stage_resumes_only_with_the_code_hardware_and_airflow_run_that_started_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another analysis digest, CPU model or airflow run refuses the stage unchanged, naming the difference and the remedy."""

    def start_inference(*_args: Any, **_kwargs: Any) -> Any:
        raise _InferenceStartedError

    monkeypatch.setattr(inference, "build_transient_inference_context", start_inference)
    monkeypatch.setattr(artifact_generator, "_load_airflow_model", lambda *_args: None)
    _run_analysis(monkeypatch, "a" * 64)
    with pytest.raises(_InferenceStartedError):
        _generate_one_case_role(tmp_path, monkeypatch)
    stage = tmp_path / "stage"
    before = {path: path.read_bytes() for path in sorted(stage.rglob("*")) if path.is_file()}

    airflow = artifact_generator.AirflowRequest(tmp_path / "steady", _AIRFLOW_IDENTITY)
    for digest, options, changed in (
        ("b", {}, "producer"),
        ("a", {"cpu_model": "Another CPU"}, "timing_hardware"),
        ("a", {"airflow": airflow}, "airflow_run"),
    ):
        _run_analysis(monkeypatch, digest * 64)
        with pytest.raises(artifact.TransientSequenceArtifactError, match=f"started with another {changed}; rerun with --rebuild"):
            _generate_one_case_role(tmp_path, monkeypatch, **cast("Any", options))
    assert {path: path.read_bytes() for path in sorted(stage.rglob("*")) if path.is_file()} == before
    with pytest.raises(_InferenceStartedError):  # the build that started the stage continues it
        _generate_one_case_role(tmp_path, monkeypatch)


def test_transient_artifact_identity_excludes_the_executing_source_tree(tmp_path: Path) -> None:
    """The scientific identity ignores runtime facts, so a differing executing tree alone never changes it."""
    identities = []
    for position, tree_id in enumerate((None, "a" * 12 + "-" + "b" * 12)):
        provenance = _cache_test_provenance()
        provenance["runtime"]["source_tree_id"] = tree_id
        records = (_cache_test_record(_CASE_ID, mode="autonomous_full"),)
        identities.append(_write_artifact(tmp_path / str(position), records, provenance=provenance).identity_sha256)
    assert identities[0] == identities[1]


def test_transient_artifact_index_lazily_opens_case_payloads_and_closes_lru_entries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Open one selected case archive lazily, reuse it, and close it on eviction."""
    first_case = _CASE_ID
    second_case = _CASE_B
    artifact_root = tmp_path / "artifact"
    records = (
        _cache_test_record(first_case, mode="autonomous_full"),
        _cache_test_record(first_case, mode="teacher_forced_one_step"),
        _cache_test_record(second_case, mode="autonomous_full"),
        _cache_test_record(second_case, mode="teacher_forced_one_step"),
    )
    _write_artifact(artifact_root, records)
    index = artifact.load_transient_sequence_artifact_index(artifact_root)

    original_np_load = artifact.np.load
    opened: list[Path] = []
    closed: list[Path] = []

    class TrackedArchive:
        def __init__(self, path: Path, archive: Any) -> None:
            self.path = path
            self.archive = archive
            self.files = archive.files

        def __getitem__(self, key: str) -> Any:
            return self.archive[key]

        def close(self) -> None:
            closed.append(self.path)
            self.archive.close()

    def counted_np_load(value: Any, *args: Any, **kwargs: Any) -> Any:
        archive = original_np_load(value, *args, **kwargs)
        path = Path(value)
        opened.append(path)
        return TrackedArchive(path, archive)

    monkeypatch.setattr(artifact.np, "load", counted_np_load)
    first_records = tuple(summary.record_id for summary in index.summaries if summary.case_id == first_case)
    second_records = tuple(summary.record_id for summary in index.summaries if summary.case_id == second_case)
    first_path = artifact_root / next(summary.payload_path for summary in index.summaries if summary.case_id == first_case)
    second_path = artifact_root / next(summary.payload_path for summary in index.summaries if summary.case_id == second_case)

    index.record(first_records[0])
    assert opened == [first_path]
    index.record(first_records[1])
    assert opened == [first_path]
    index.record(second_records[0])
    assert opened == [first_path, second_path]
    assert closed == [first_path]
    index.record(first_records[0])
    assert opened == [first_path, second_path, first_path]
    assert closed == [first_path, second_path]
    index.close()
    assert closed == [first_path, second_path, first_path]


def _write_two_case_artifact(root: Path) -> None:
    """Write a small two-case transient artifact for index admission tests."""
    _write_artifact(root, [_cache_test_record(case_id, mode="autonomous_full") for case_id in (_CASE_ID, _CASE_B)])


def test_index_refuses_a_changed_parquet_and_a_missing_or_extra_case_payload(tmp_path: Path) -> None:
    """Admit the payload set structurally: the table digest and the exact NPZ path set must match the manifest."""
    root = tmp_path / "artifact"
    _write_two_case_artifact(root)
    artifact.load_transient_sequence_artifact_index(root).close()
    payloads = sorted((root / "npz").glob("*.npz"))
    missing_bytes = payloads[0].read_bytes()

    payloads[0].unlink()
    with pytest.raises(ValueError, match="output manifest"):
        artifact.load_transient_sequence_artifact_index(root)
    payloads[0].write_bytes(missing_bytes)

    extra = root / "npz" / "extra.npz"
    extra.write_bytes(missing_bytes)
    with pytest.raises(ValueError, match="output manifest"):
        artifact.load_transient_sequence_artifact_index(root)
    extra.unlink()

    parquet = root / common.paths.ANALYSIS_ARTIFACTS_FILENAME
    parquet.write_bytes(parquet.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="output manifest"):
        artifact.load_transient_sequence_artifact_index(root)


def _counted_hashes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record every file whose bytes are hashed, the calls the digest cache answers excluded."""
    hashed: list[Path] = []
    original = common.serialization.file_sha256

    def counted(path: Path) -> str:
        hashed.append(path)
        return original(path)

    monkeypatch.setattr(common.serialization, "file_sha256", counted)
    return hashed


def test_artifact_files_are_hashed_once_across_admission_and_case_opens(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hash the Parquet table and each case bundle once, however often the artifact is admitted and opened."""
    root = tmp_path / "artifact"
    _write_two_case_artifact(root)
    monkeypatch.setattr(common.serialization, "_FILE_DIGESTS", {})
    hashed = _counted_hashes(monkeypatch)
    for _ in range(2):
        index = artifact.load_transient_sequence_artifact_index(root)
        index.records()
        index.close()

    assert sorted(hashed) == sorted([root / "artifacts.parquet", *(root / "npz").glob("*.npz")])


def test_cached_file_sha256_rehashes_when_path_size_mtime_or_inode_changes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Reuse a digest only while the file identity is unchanged."""
    monkeypatch.setattr(common.serialization, "_FILE_DIGESTS", {})
    hashed = _counted_hashes(monkeypatch)

    def rewrite(path: Path, content: bytes, mtime_ns: int) -> None:
        path.write_bytes(content)
        os.utime(path, ns=(mtime_ns, mtime_ns))

    payload = tmp_path / "payload.bin"
    rewrite(payload, b"aaaa", 1_000_000_000)
    assert common.serialization.cached_file_sha256(payload) == common.serialization.cached_file_sha256(payload) == hashlib.sha256(b"aaaa").hexdigest()
    assert len(hashed) == 1
    rewrite(payload, b"aaaaa", 1_000_000_000)  # size
    assert common.serialization.cached_file_sha256(payload) == hashlib.sha256(b"aaaaa").hexdigest()
    rewrite(payload, b"bbbbb", 2_000_000_000)  # modification time
    assert common.serialization.cached_file_sha256(payload) == hashlib.sha256(b"bbbbb").hexdigest()
    replacement = tmp_path / "replacement.bin"
    rewrite(replacement, b"ccccc", 2_000_000_000)
    replacement.replace(payload)  # inode
    assert common.serialization.cached_file_sha256(payload) == hashlib.sha256(b"ccccc").hexdigest()
    assert len(hashed) == 4


def test_independent_transient_artifact_binds_exact_content_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Admit an independent bundle, also after its folder moved, by exact scientific identity without parent placement."""
    config = {
        "task": "transient_drying",
        "run": {
            "name": "scientific-run",
            "layout": {
                "task": "transient_drying",
                "dataset": "dataset",
                "family": "experiment",
                "config_name": "fno_m2x2_h4_l1",
                "model_label": "fno_m2x2_h4_l1",
                "seed": 9,
                "revision": None,
                "budget_epochs": 3,
                "units_per_update": 2,
                "schedule": "cosine",
                "stage": "a0",
                "pair": None,
                "trial": None,
                "a0_id": "a" * 16,
                "branch_id": None,
            },
        },
        "paths": {"output_root": str(tmp_path)},
    }
    monkeypatch.setattr(artifact_generator.learning.training.checkpoint, "config_digest", common.serialization.canonical_json_sha256)
    completed = {
        "run_dir": tmp_path / "relocated-independent",
        "summary": {},
        "config": config,
        "scientific_run_name": "scientific-run",
        "checkpoint_identity": {"effective_config_digest": common.serialization.canonical_json_sha256(config)},
    }
    evidence = artifact_generator._parent_experiment_evidence(completed)
    assert evidence["kind"] == "independent"
    assert evidence["semantic_config_sha256"] == common.serialization.canonical_json_sha256(config)


def _pipeline_case_run(status: str) -> artifact_generator._PipelineCaseRun:
    """Return condition C of one case after a finite steady forward: paired, paired on a 1 h chain of a case stored to 1.5 h, or excluded."""
    benchmark = rollout.TransientRolloutBenchmark(
        case_id=_CASE_ID,
        warmup_passes=1,
        repetitions=3,
        model_clock="time.perf_counter",
        wall_clock="time.perf_counter",
        model_calls_per_repetition=1,
        cold_model_seconds=1.0,
        cold_prepared_rollout_wall_seconds=5.0,
        warmed_model_seconds=(1.0, 1.0, 1.0),
        warmed_prepared_rollout_wall_seconds=(2.0, 3.0, 4.0),
    )
    airflow = SimpleNamespace(cold_model_seconds=0.5, warmed_model_seconds=(0.25, 0.5, 0.75))
    evidence = _pipeline_case_evidence("excluded" if status == "excluded" else "paired")
    case = SimpleNamespace(physical_times=np.asarray([0.0, 1.0]), last_regular_time_h=1.5 if status == "short_chain" else 1.0)
    support = artifact_generator._represented_support(cast("Any", case), benchmark.model_calls_per_repetition)
    classical = {"available": True, "cores": 1, "cpu_model": "Test CPU", "seconds": {"fast": 3.0}, **support}
    return artifact_generator._PipelineCaseRun(evidence, cast("Any", airflow), benchmark, 0, 0, 0.0, support, classical)


def _pipeline_timing_case(pipeline: artifact_generator._PipelineCaseRun) -> artifact_generator.transient_timing.TransientTimingCase:
    """Return the generator's timing case of one C case whose COMSOL solver and process clocks are available."""
    return artifact_generator._timing_case(
        case_id=_CASE_ID,
        benchmark=cast("Any", pipeline.benchmark),
        expected_model_calls=1,
        generation_timing={
            "scientific_solver_seconds": 100.0,
            "comsol_process_seconds": 120.0,
            "solver_hostname": "solver-node",
            "solver_requested_cores": 8,
        },
        pt_identity="a" * 64,
        runtime_metadata={"resolved_device": "cpu", "processor": "cpu", "cuda_device_name": None, "python_version": "t", "pytorch_version": "t"},
        pipeline=pipeline,
    )


@pytest.mark.parametrize("status", ["paired", "short_chain", "excluded"])
def test_the_speedups_of_c_and_of_d_cover_what_each_of_them_completed_or_name_why_not(status: str) -> None:
    """
    A paired case times the pipeline as steady forward plus C rollout wall; an excluded case has no airflow line and no pipeline speed-up.

    A paired C whose chain ends before the last stored regular time keeps its clocks and the airflow line, but no COMSOL ratio. Whatever became
    of C, D took 3 s in the fast setting, so 100 s of solver and 120 s of process time are 33.3 and 40 times as long; the accurate one failed.
    """
    run = _pipeline_case_run(status)
    timed = _pipeline_timing_case(run)
    speedups = artifact_generator.transient_timing.build_transient_timing_report((timed,)).speedups
    pipeline_speedups = [speedups[name].cases[0] for name in ("full_pipeline_solver_speedup", "comsol_process_speedup")]

    if status == "paired":
        assert timed.repetitions["airflow_no_model_seconds"] == (0.25, 0.5, 0.75)
        assert timed.cold_timings["airflow_no_model_seconds"] == 0.5
        assert timed.repetitions["surrogate_pipeline_end_to_end_seconds"] == (2.25, 3.5, 4.75)
        assert timed.cold_timings["surrogate_pipeline_end_to_end_seconds"] == 5.5
        assert all(item.speedup is not None for item in pipeline_speedups)
    elif status == "short_chain":
        component = artifact_generator._pipeline_components(run)["surrogate_pipeline"]
        assert (component["represented_extent_h"], component["full_support"]) == (1.0, False)
        assert component["c_warmed_prepared_rollout_wall_seconds"] == [2.0, 3.0, 4.0]  # C's measured clocks are kept
        assert timed.repetitions["airflow_no_model_seconds"] == (0.25, 0.5, 0.75)
        assert "surrogate_pipeline_end_to_end_seconds" not in {*timed.repetitions, *timed.cold_timings}
        assert pipeline_speedups[1].speedup is None
        assert pipeline_speedups[1].unavailable_reason == "model_rollout_ends_before_last_stored_regular_time"
    else:
        assert {"airflow_no_model_seconds", "surrogate_pipeline_end_to_end_seconds"}.isdisjoint({*timed.repetitions, *timed.cold_timings})
        assert all(item.speedup is None and item.unavailable_reason == "c_rollout_incomplete" for item in pipeline_speedups)

    solver, process, accurate = (speedups[f"classical_{name}_speedup"].cases[0] for name in ("fast_solver", "fast_process", "accurate_solver"))
    assert accurate.unavailable_reason == "drying_solve_failed: Backflow"
    if status == "short_chain":  # D's solve ends with the chain too, before the last time COMSOL solved to
        assert (solver.speedup, solver.unavailable_reason) == (None, "model_rollout_ends_before_last_stored_regular_time")
    else:
        assert timed.repetitions[_CLASSICAL_LINES["fast"]] == (3.0,)
        assert (solver.speedup, process.speedup) == pytest.approx((100.0 / 3.0, 40.0))


def test_scoped_transient_artifact_rejects_output_below_run_bundle_and_an_existing_one(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep disposable debug payloads completely outside immutable run bundles and in a folder of their own."""
    run_dir = tmp_path / "completed-run"
    existing = tmp_path / "existing"
    for directory in (run_dir, existing):
        directory.mkdir()
    plan = artifact_plan.ArtifactPlan(run_dir=run_dir, run_name="scientific-run", task="transient_drying", id_role=_role(_CASE_ID), ood_roles={})
    monkeypatch.setattr(
        artifact_service.transient,
        "load_transient_artifact_plan",
        lambda _path, **_step: plan,
    )

    for output_root, refusal in ((run_dir / "debug-artifact", "outside the run"), (existing, "refusing to overwrite")):
        with pytest.raises((ValueError, FileExistsError), match=refusal):
            artifact_service.build_scoped_transient_artifact(
                run_dir=run_dir, dataset_root=tmp_path / "02_datasets", output_root=output_root, split="id"
            )


def _validate_role_records(
    monkeypatch: pytest.MonkeyPatch, role: artifact_plan.ArtifactRolePlan, identities: dict[str, dict[str, Any]], **stale: Any
) -> None:
    """Run the role-evidence validator over one record per case carrying only the given identity fields, with the ``stale`` provenance blocks."""
    completed = {
        "scientific_run_name": "test-run",
        "effective_config_digest": "b" * 64,
        "checkpoint_identity": {"task": "transient_drying"},
        "selected_checkpoint_sha256": "c" * 64,
        "selected_checkpoint_epoch": 1,
        "normalizer_sha256": "d" * 64,
        "normalizer_state": {},
        "config": {"data": {"time_steps_h": [1.0]}, "evaluation": {"metrics": [], "objective": "test"}},
    }
    # The parent run, its lineage, the grids and the sequence inventory are covered elsewhere; every other binding runs unchanged.
    shapes = {"training_shape": [2, 2], "evaluation_shape": [2, 2]}
    monkeypatch.setattr(artifact_generator, "_parent_experiment_evidence", lambda _completed: {})
    monkeypatch.setattr(artifact_generator, "_lineage", lambda _completed: {})
    monkeypatch.setattr(artifact_generator, "_role_spatial_shapes", lambda _completed: shapes)
    monkeypatch.setattr(artifact_generator, "_validate_sequence_inventory", lambda *_args, **_kwargs: None)
    protocol = artifact_generator._evaluation_protocol(completed["config"], role)
    records = tuple(
        SimpleNamespace(case_id=case_id, identity={**identity, "evaluation_config_identity": protocol["config_identity"]})
        for case_id, identity in identities.items()
    )
    provenance = {
        "dataset": role.dataset_provenance(),
        "run": artifact_generator._run_provenance(completed),
        "lineage": {},
        "spatial_representation": shapes,
        "evaluation": protocol,
        "runtime": artifact_contracts.runtime_provenance(
            {"requested_policy": "cpu", "resolved_device": "cpu", "device_type": "cpu", "pytorch_version": "test"},
            inference_batch_size=1,
        ),
        "timing": {"report": {"cases": []}, "component_availability": {}},
        **stale,
    }
    loaded = SimpleNamespace(
        dataset_name=role.dataset_name,
        dataset_role=role.dataset_role,
        provenance=provenance,
        summaries=records,
        unavailable_horizons=(),
    )
    artifact_generator._validate_transient_role_evidence(cast("Any", loaded), completed=completed, role=role)


def test_role_validator_binds_the_run_the_grid_shapes_and_the_package_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admit a role of the requested run and refuse one of another run, other grid shapes or a record of another package case."""
    role = _role(_CASE_ID)
    identities = {_CASE_ID: {"simulation_identity": {"package_case_id": _CASE_ID}, "dataset_identity": _dataset_identity()}}
    _validate_role_records(monkeypatch, role, identities)
    with pytest.raises(ValueError, match="run/checkpoint/scaling identity"):
        _validate_role_records(monkeypatch, role, identities, run={"name": "another-run"})
    with pytest.raises(ValueError, match="grid shape"):
        _validate_role_records(monkeypatch, role, identities, spatial_representation={"training_shape": [4, 4], "evaluation_shape": [4, 4]})
    identities[_CASE_ID]["simulation_identity"] = {"package_case_id": "wrong-case"}
    with pytest.raises(ValueError, match="qualified Dataset package identity"):
        _validate_role_records(monkeypatch, role, identities)


@pytest.mark.parametrize(
    "foreign",
    [
        {"artifact_dataset_name": "other-name"},
        {"source_dataset_id": "part-b", "source_index_digest": "e" * 64},
        {"saved_membership_digests": ["d" * 64, "c" * 64]},
    ],
    ids=("artifact-name", "other-part", "membership-digests"),
)
def test_role_validator_binds_each_record_to_its_owning_split_part(foreign: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse a record whose Dataset identity differs from the saved split part that owns its case, even when it is self-consistent."""
    role = _role(
        split="material_ood",
        dataset_role="material_ood",
        dataset_name="combined",
        source_dataset_ids=("part-a", "part-b"),
        source_identities=(
            {"dataset_id": "part-a", "index_digest": "a" * 64},
            {"dataset_id": "part-b", "index_digest": "e" * 64},
        ),
        case_ids_by_source=(("case-a",), ("case-b",)),
        membership_digests=("c" * 64, "d" * 64),
    )

    def identity(case_id: str, source_dataset_id: str, source_index_digest: str) -> dict[str, Any]:
        return {
            "simulation_identity": {"package_case_id": case_id},
            "dataset_identity": {
                "artifact_dataset_name": "combined",
                "source_dataset_id": source_dataset_id,
                "saved_membership_digests": ["c" * 64, "d" * 64],
                "source_index_digest": source_index_digest,
            },
        }

    identities = {"case-a": identity("case-a", "part-a", "a" * 64), "case-b": identity("case-b", "part-b", "e" * 64)}
    _validate_role_records(monkeypatch, role, identities)
    identities["case-a"]["dataset_identity"].update(foreign)
    with pytest.raises(ValueError, match="contradicts its saved split part"):
        _validate_role_records(monkeypatch, role, identities)


def _invalid_role_validity(*, valid: int, invalid: int) -> dict[str, Any]:
    """Return role validity evidence whose invalid cases lose their first state channel at step 4, at 8 h."""
    channels = {name: {"nonfinite_value_count": 0, "physically_invalid_finite_count": 0} for name in artifact.STATE_ORDER}
    channels[artifact.STATE_ORDER[0]]["physically_invalid_finite_count"] = 3
    bad = {
        "status": validity_contract.FINITE_BUT_PHYSICALLY_INVALID,
        "channels": channels,
        "first_invalid": {"rollout_step": 4, "physical_time": 8.0},
    }
    cases = {f"bad_{index}": bad for index in range(invalid)} | {f"ok_{index}": {"status": validity_contract.VALID} for index in range(valid)}
    counts = {validity_contract.VALID: valid, validity_contract.FINITE_BUT_PHYSICALLY_INVALID: invalid, validity_contract.NONFINITE: 0}
    return {"case_count": valid + invalid, "status_counts": counts, "cases": cases}


def _warning_fields(line: str) -> tuple[str, dict[str, str]]:
    """Split a ``[WARNING] <marker> | key=value | ...`` line, documented in docs/06_evaluation.md, into its marker and its fields."""
    marker, *fields = line.split(" | ")
    return marker, dict(field.split("=", 1) for field in fields)


def test_invalid_predictions_are_reported_and_summarized_as_valid_of_total(capsys: pytest.CaptureFixture[str]) -> None:
    """Name the valid count, each invalid case and its first invalid step; print nothing for valid roles."""
    validity_contract.report_invalid_predictions(_invalid_role_validity(valid=2, invalid=1))  # every count and the step and time distinct
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert _warning_fields(lines[0]) == (
        "[WARNING] artifact completed with invalid predictions",
        {"valid": "2", "finite_but_physically_invalid": "1", "nonfinite": "0"},
    )
    assert _warning_fields(lines[1]) == (
        "[WARNING] invalid prediction case",
        {
            "case": "bad_0",
            "status": "FINITE_BUT_PHYSICALLY_INVALID",
            "channels": artifact.STATE_ORDER[0],
            "first_step": "4",
            "first_time": "8.0",
        },
    )

    validity_contract.report_invalid_predictions(_invalid_role_validity(valid=2, invalid=0))
    assert capsys.readouterr().out == ""


def test_cached_transient_role_repeats_the_invalid_prediction_warning_and_timing_line(capsys: pytest.CaptureFixture[str]) -> None:
    """A later load of a cached artifact is as loud about invalid predictions as its generation was."""
    provenance = {
        "evaluation": {"prediction_validity": _invalid_role_validity(valid=1, invalid=2)},  # counts apart from each other and the timed cases
        "timing": {"report": {"cases": [{}, {}, {}]}},
    }

    artifact_service._report_admitted_target(cast("Any", SimpleNamespace(metadata=SimpleNamespace(artifact_provenance=provenance))))

    output = capsys.readouterr().out
    warning = next(line for line in output.splitlines() if line.startswith("[WARNING] artifact completed"))
    assert _warning_fields(warning) == (
        "[WARNING] artifact completed with invalid predictions",
        {"valid": "1", "finite_but_physically_invalid": "2", "nonfinite": "0"},
    )
    measured = re.search(r"runtime measured for (\d+) cases", output)
    assert measured
    assert measured[1] == "3"  # the cases of the timing report
