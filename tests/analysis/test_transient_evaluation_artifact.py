"""Protect transient Evaluation sequence, rollout, and persistence contracts.

Responsibilities:
  - Check exact membership, rollout modes, validity, resumable staging, and sequence persistence
  - Check that a full rollout carries the exact persisted Dataset completion as its reference and classifies its
    prediction on its own chain, also at a step coarser than the stored interval, and that a censored target ends above the limit
  - Check the evaluated step through persistence: stored-clock chains and unavailable hours of a drifted step, record and chain ids, kept
    cases bound to the stage's step, the scoped output lock, and an untrained step built and reloaded
  - Check condition C: predicted airflow only, paired support, exclusions, recomputed record, resume binding and timing
  - Check condition C through the canonical and the bounded build entry point: an exclusion kept across an interruption,
    each condition's u, v, p in channel order, material-weighted reductions, speed-ups, C work counts and stage refusal
  - Check that a reached case of negative water keeps its mark, count, paired target error and speed-ups through the artifact,
    that a kept case whose mark contradicts its stored states is refused, and that validation is built first and neither blocks
    nor joins the held-out release after the analysis code changed

Design principles:
  - Identity binds source and evaluation grids; raw invalid predictions retain truthful evidence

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
import shutil
import threading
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
from src.analysis.presentation.analysis_presentation_tables import snapshot_document
from src.learning.inference import learning_inference_transient as inference

if TYPE_CHECKING:
    from collections.abc import Mapping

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
        scalars=np.asarray([1.0, 0.5, 0.25, 1.0, 0.01, 1.0, 0.2, 1000.0], dtype=np.float32),
        T_amb=290.0,
        schedule=schedule,
        exact_stop_time=exact_stop_time,
        exact_stop_state=None if exact_stop_time is None else states[-1].copy(),
    )


def _evaluation_case(dataset_role: Any = "id", *, exact_stop_time: float | None = None) -> rollout.TransientEvaluationCase:
    """Return the stored fixture case on the 1 h chain of a trained step."""
    metadata = {"material_family": "lentil", "source_batch_id": "batch"}
    stored = _stored_case(exact_stop_time=exact_stop_time)
    return rollout.assemble_transient_evaluation_case(stored, time_step_h=1.0, step_mode="trained_step", dataset_role=dataset_role, metadata=metadata)


def _spatial_identity(static: np.ndarray | None = None) -> dict[str, Any]:
    """Return the exact unit-stride source-grid identity of compact sequence fixtures (2x2 by default)."""
    conditioning = _static() if static is None else np.asarray(static, dtype=np.float32)
    grid = (int(conditioning.shape[-2]), int(conditioning.shape[-1]))
    representation = datasets.contracts.grid.resolve_spatial_representation(grid, 1)
    return artifact.build_transient_spatial_identity(
        representation,
        reference_states=np.zeros((2, len(artifact.STATE_ORDER), *grid), dtype=np.float32),
        static_conditioning=conditioning,
    )


def _dataset_identity(source_dataset_id: str = "transient_dataset") -> dict[str, Any]:
    """Return the exact per-case Dataset identity the transient producer persists."""
    return {
        "artifact_dataset_name": "transient_dataset",
        "source_dataset_id": source_dataset_id,
        "saved_membership_digests": ["b" * 64],
        "source_index_digest": "a" * 64,
    }


def _identity(*, model_kind: str = "rno") -> dict[str, Any]:
    return {
        "case_id": _CASE_ID,
        "dataset_identity": _dataset_identity(),
        "dataset_role": "id",
        "evaluation_assignment": None,
        "material_family": "lentil",
        "simulation_identity": {"simulation_case_id": "case", "source_batch_id": "batch"},
        "model_kind": model_kind,
        "model_parameters": {"hidden_channels": 8},
        "nonnegative_water": False,
        "checkpoint_identity": {"sha256": "b" * 64},
        "model_inputs": model_inputs(),
        "boundary_representation": "both_interval_endpoints_with_startup_support",
        "scaling_identity": {"semantic_digest": "c" * 64, "tensorizer": tensorizer_spec().as_dict()},
        "spatial_representation": _spatial_identity(),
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


def _context(*, model_kind: Any = "rno") -> inference.TransientInferenceContext:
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
        model_kind=model_kind,
        precision="float32",
        training_spatial_shape=(2, 2),
        evaluation_spatial_shape=(2, 2),
        architecture_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        scaling_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        trained_steps_h=(1.0,),
    )


def _qualified_identity(case_id: str, material: str) -> dict[str, Any]:
    """Return one minimal case identity for fail-fast membership coverage."""
    return {
        "case_id": case_id,
        "material_family": material,
        "simulation_identity": {"package_case_id": case_id},
    }


@pytest.mark.parametrize(
    ("stage", "curriculum", "admitted"),
    [("a", None, True), ("b", None, False), ("b", {}, False), ("a", {"active_stage": 0}, False)],
    ids=["stage-a-none", "stage-b-none", "stage-b-empty", "stage-a-curriculum"],
)
def test_only_a_stage_b_sequence_identity_carries_a_curriculum(stage: str, curriculum: dict[str, Any] | None, admitted: bool) -> None:
    """Only Stage B draws rollout horizons: its sequence names its curriculum, a teacher-forced Stage A names none."""
    stage_identity = {"stage": stage, "comparison_arm": stage if stage == "b" else "a0"}
    identity = {**_identity(), "stage_identity": stage_identity, "curriculum_identity": curriculum}

    if admitted:
        assert artifact.validate_sequence_identity(identity, case_id=_CASE_ID, dataset_role="id")["curriculum_identity"] is None
    else:
        with pytest.raises(artifact.TransientSequenceArtifactError, match="curriculum_identity"):
            artifact.validate_sequence_identity(identity, case_id=_CASE_ID, dataset_role="id")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda identity: identity.update(dataset_backend="pt_shards"),
        lambda identity: identity.update(pt_payload_identity=""),
        lambda identity: identity["spatial_representation"].update(spatial_mask_identity={"shape": [2, 2], "dtype": "bool", "sha256": "0" * 64}),
    ],
    ids=["dataset-backend", "empty-payload-identity", "old-spatial-mask"],
)
def test_sequence_identity_rejects_dataset_backend_and_requires_payload_identity(mutate: Any) -> None:
    """A sequence identity names its PT payload and carries neither a storage backend nor an old artifact's spatial mask."""
    identity = _identity()
    assert artifact.validate_sequence_identity(identity, case_id=_CASE_ID, dataset_role="id")["pt_payload_identity"] == "a" * 64
    mutate(identity)
    with pytest.raises((artifact.TransientSequenceArtifactError, TypeError)):
        artifact.validate_sequence_identity(identity, case_id=_CASE_ID, dataset_role="id")


@pytest.mark.parametrize(
    "dataset_identity",
    [
        {"dataset_id": "transient_dataset", "index_digest": "a" * 64},
        {"source_dataset_id": "foreign_dataset"},
        {**_dataset_identity(), "extra": "field"},
        {key: value for key, value in _dataset_identity().items() if key != "source_index_digest"},
        {**_dataset_identity(), "source_dataset_id": ""},
        {**_dataset_identity(), "saved_membership_digests": []},
        {**_dataset_identity(), "saved_membership_digests": ["b" * 64, ""]},
        {**_dataset_identity(), "saved_membership_digests": "b" * 64},
    ],
    ids=("old-shape", "source-only", "extra-key", "missing-index-digest", "empty-source", "no-digests", "empty-digest", "digest-text"),
)
def test_sequence_identity_requires_the_exact_producer_dataset_identity(dataset_identity: dict[str, Any]) -> None:
    """Admit only the four-field Dataset identity the producer writes, with non-empty text and a non-empty digest list."""
    identity = _identity()
    artifact.validate_sequence_identity(identity, case_id=_CASE_ID, dataset_role="id")
    identity["dataset_identity"] = dataset_identity
    with pytest.raises((artifact.TransientSequenceArtifactError, TypeError)):
        artifact.validate_sequence_identity(identity, case_id=_CASE_ID, dataset_role="id")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda identity: identity["model_inputs"].pop("kinetics"),
        lambda identity: identity["model_inputs"].update(kinetics="rates"),
        lambda identity: identity["scaling_identity"].pop("tensorizer"),
    ],
    ids=["missing-switch", "other-than-the-scaling", "scaling-without-tensorizer"],
)
def test_sequence_identity_states_every_input_switch_as_its_scaling_tensorizer_does(mutate: Any) -> None:
    """An artifact claims neither an incomplete input selection nor another one than its scaling was fitted for."""
    identity = _identity()
    artifact.validate_sequence_identity(identity, case_id=_CASE_ID, dataset_role="id")
    mutate(identity)
    with pytest.raises(artifact.TransientSequenceArtifactError, match="model_inputs"):
        artifact.validate_sequence_identity(identity, case_id=_CASE_ID, dataset_role="id")


def test_fail_fast_membership_admits_colliding_local_case_labels_by_qualified_identity() -> None:
    """Keep equal material-local labels distinct through qualified Dataset identities."""
    planned = (
        ("transient_drying__chickpea__natural__case_0001", "chickpea"),
        ("transient_drying__chickpea__natural__case_0002", "chickpea"),
        ("transient_drying__lentil__natural__case_0001", "lentil"),
        ("transient_drying__lentil__natural__case_0002", "lentil"),
    )
    produced = tuple(_qualified_identity(case_id, material) for case_id, material in planned)

    admitted = artifact_generator._qualified_case_membership(
        planned=planned,
        produced=produced,
    )

    assert admitted == frozenset(planned)
    assert len(admitted) == 4


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing", "missing="),
        ("extra", "unexpected="),
        ("duplicate", "duplicate qualified"),
        ("wrong_material", "missing="),
        ("unqualified", "lost its qualified"),
    ],
)
def test_fail_fast_membership_rejects_inexact_qualified_cases(
    mutation: str,
    message: str,
) -> None:
    """Reject missing, extra, duplicate, or incorrectly qualified produced cases."""
    planned = (
        ("transient_drying__chickpea__natural__case_0001", "chickpea"),
        ("transient_drying__chickpea__natural__case_0002", "chickpea"),
        ("transient_drying__lentil__natural__case_0001", "lentil"),
        ("transient_drying__lentil__natural__case_0002", "lentil"),
    )
    produced = [_qualified_identity(case_id, material) for case_id, material in planned]
    if mutation == "missing":
        produced.pop()
    elif mutation == "extra":
        produced.append(
            _qualified_identity(
                "transient_drying__kidney_bean__natural__case_0001",
                "kidney_bean",
            )
        )
    elif mutation == "duplicate":
        produced.append(dict(produced[0]))
    elif mutation == "wrong_material":
        produced[0] = {**produced[0], "material_family": "lentil"}
    else:
        produced[0] = {
            **produced[0],
            "simulation_identity": {"package_case_id": "case_0001"},
        }

    with pytest.raises(ValueError, match=message):
        artifact_generator._qualified_case_membership(
            planned=planned,
            produced=produced,
        )


@pytest.mark.parametrize("missing_metadata", [None, "meta", "simulation_profile", "template_sha256"])
def test_base_identity_distinguishes_qualified_package_and_local_generation_case(
    monkeypatch: pytest.MonkeyPatch,
    missing_metadata: str | None,
) -> None:
    """Use admitted scientific metadata alongside the immutable Source selector."""
    qualified = "transient_drying__chickpea__natural__case_0001"
    case = SimpleNamespace(
        case_id=qualified,
        metadata={
            "dataset_id": "transient_dataset",
            "material_family": "chickpea",
            "source_batch_id": "batch",
        },
        evaluation_step={"time_step_h": 1.0, "step_mode": "trained_step", "stored_interval_h": 1.0},
    )
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset", "index_digest": "a" * 64},),
        case_ids_by_source=((qualified,),),
        membership_digests=("b" * 64,),
    )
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
            "model": {"kind": "uno", "nonnegative_water": True, "params": {"hidden_channels": 8}},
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
    if missing_metadata is not None:
        if missing_metadata == "meta":
            canonical.pop("meta")
        else:
            canonical["meta"].pop(missing_metadata)
        # Source-selector extensions cannot substitute for absent admitted metadata.
        canonical["source"].update(simulation_profile="transient_drying", template_sha256="4" * 64)
        with pytest.raises(KeyError, match=missing_metadata):
            artifact_generator._base_identity(
                completed=completed,
                role=role,
                case=cast("Any", case),
                canonical=canonical,
                pt_identity="a" * 64,
                runtime_identity={"scientific_solver_seconds": 1.0},
                spatial_representation=_spatial_identity(),
            )
        return

    identity = artifact_generator._base_identity(
        completed=completed,
        role=role,
        case=cast("Any", case),
        canonical=canonical,
        pt_identity="a" * 64,
        runtime_identity={"scientific_solver_seconds": 1.0},
        spatial_representation=_spatial_identity(),
    )

    assert identity["case_id"] == qualified
    assert identity["model_inputs"] == model_inputs
    assert identity["simulation_identity"]["package_case_id"] == qualified
    assert identity["simulation_identity"]["generation_case_id"] == "case_0001"
    assert identity["simulation_identity"]["simulation_profile"] == "transient_drying"
    assert identity["simulation_identity"]["template_sha256"] == "4" * 64
    assert identity["nonnegative_water"] is True
    assert "simulation_profile" not in canonical["source"]
    assert "template_sha256" not in canonical["source"]


def test_transient_artifact_reopens_exact_manifest_source_without_terminal_parent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Bind a selected package case to its exact Source selector and design."""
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
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({},),
        case_ids_by_source=((package_case_id,),),
        membership_digests=("a" * 64,),
    )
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
    drifted = dataset_case.states.copy()
    drifted[-1, 0] += 1.0
    with pytest.raises(RuntimeError, match="stored regular states disagree"):
        artifact_generator.canonical_case_evidence(
            replace(dataset_case, states=drifted),
            package_case_id=package_case_id,
            case_record=case_record,
            generation_sources=sources,
        )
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


def test_transient_artifact_rejects_manifest_source_drift(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Reject a current Dataset whose saved source design no longer re-admits."""
    package_case_id = _CASE_ID
    source = dict.fromkeys(artifact_plan._SOURCE_SELECTOR_KEYS, "a" * 64)
    manifest = {"source_case_identities": [{"package_case_id": package_case_id, "source": source, "design": {"origin": "primary"}}]}
    monkeypatch.setattr(artifact_plan.datasets.packages, "load_package_manifest_evidence", lambda *_args, **_kwargs: manifest)
    monkeypatch.setattr(
        artifact_plan.generation.publication.catalog,
        "resolve_raw_case_reference",
        lambda *_args, **_kwargs: SimpleNamespace(source_identity=source, design_provenance={"origin": "replacement"}),
    )
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="dataset",
        source_dataset_ids=("dataset",),
        source_identities=({},),
        case_ids_by_source=((package_case_id,),),
        membership_digests=("a" * 64,),
    )
    with pytest.raises(ValueError, match="design evidence drifted"):
        artifact_plan.generation_case_sources(role, task="transient_drying", storage_root=tmp_path)


def test_transient_artifact_projects_generation_target_completion() -> None:
    """Exclude canonical moisture context from the completion record, admitted only when it agrees with its own series."""
    generation_completion = {
        "physical_duration_hours": 3.5,
        "time_to_target_hours": 3.25,
        "target_reached": True,
        "right_censored": False,
        "stop_offset_hours": 0.25,
        "wet_fraction_series": {"time_hours": np.asarray([0.0, 3.0, 3.5]), "f_wet_dm": np.asarray([0.9, 0.75, 0.25])},
        "final_wet_fraction": 0.25,
        "target_wet_fraction_limit": 0.5,
        "physical_duration_availability": "available",
        "target_wet_fraction_limit_availability": "available",
    }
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
    assert artifact_generator._generation_target_completion(generation_completion) == generation_completion
    stop_time_series = {"time_hours": np.asarray([0.0, 3.0, 3.5]), "f_wet_dm": np.asarray([0.9, 0.75, 0.5])}
    for inconsistent in (
        {"time_to_target_hours": 3.5, "stop_offset_hours": 0.0},  # the former stop-time target against its own series
        {"wet_fraction_series": stop_time_series},
        {"stop_offset_hours": 0.5},
        {"physical_duration_hours": 3.0},
    ):
        with pytest.raises(ValueError, match=r"disagree|at or before"):
            rollout._admit_canonical_target_completion(  # pyright: ignore[reportPrivateUsage]
                {**generation_completion, **inconsistent},
                expected_limit=0.5,
            )

    roundoff_completion = {
        **generation_completion,
        "time_to_target_hours": None,
        "target_reached": False,
        "right_censored": True,
        "stop_offset_hours": None,
        "wet_fraction_series": {"time_hours": np.asarray([0.0, 3.0, 3.5]), "f_wet_dm": np.asarray([0.9, 0.8, 1.0 + 4.0 * math.ulp(1.0)])},
        "final_wet_fraction": 1.0 + 4.0 * math.ulp(1.0),
    }
    admitted_roundoff = rollout._admit_canonical_target_completion(  # pyright: ignore[reportPrivateUsage]
        roundoff_completion,
        expected_limit=0.5,
    )
    assert admitted_roundoff.final_wet_fraction == 1.0 + 4.0 * math.ulp(1.0)
    for invalid_fraction in (1.0 + 5.0 * math.ulp(1.0), 1.01):
        with pytest.raises(ValueError, match="physical range"):
            rollout._admit_canonical_target_completion(  # pyright: ignore[reportPrivateUsage]
                {**roundoff_completion, "final_wet_fraction": invalid_fraction},
                expected_limit=0.5,
            )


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
    role = artifact_plan.ArtifactRolePlan(
        split="material_ood",
        dataset_role="material_ood",
        dataset_name="combined-additional",
        source_dataset_ids=("additional-a", "additional-b"),
        source_identities=(
            {"dataset_id": "additional-a"},
            {"dataset_id": "additional-b"},
        ),
        case_ids_by_source=(("case-a", "case-b"), ("case-c",)),
        membership_digests=("a" * 64, "b" * 64),
    )

    selected = artifact_generator.select_transient_role_cases(
        role,
        ("case-c", "case-a"),
    )

    assert selected.case_ids_by_source == (("case-a",), ("case-c",))
    assert selected.membership_digests == role.membership_digests
    with pytest.raises(ValueError, match="absent from saved"):
        artifact_generator.select_transient_role_cases(role, ("missing",))


def test_scoped_dataset_load_checks_the_fixed_partition_against_the_full_saved_membership(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept a valid one-case subset of a two-case part, because only the full saved membership is held to the manifest partition."""
    saved = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset", "index_digest": "a" * 64},),
        case_ids_by_source=((_CASE_ID, _CASE_B),),
        membership_digests=("b" * 64,),
    )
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


@pytest.mark.parametrize(
    ("training_stage", "comparison_arm"),
    [("a", "a0"), ("b", "b")],
)
def test_artifact_evaluation_grid_is_always_the_full_canonical_grid(
    monkeypatch: pytest.MonkeyPatch,
    training_stage: str,
    comparison_arm: str,
) -> None:
    """Reconcile stride-two Training evidence from the admitted split; artifact inference always runs on the full grid."""
    monkeypatch.setattr(
        artifact_generator.datasets.preprocessing.normalization.TrainScaling, "from_state_dict", lambda _state: SimpleNamespace(spatial_shape=(3, 4))
    )
    view = {"spatial_stride": 2, "canonical_ny": 5, "canonical_nx": 7, "effective_ny": 3, "effective_nx": 4}
    completed = {
        "config": {
            "task": "transient_drying",
            "data": {"spatial_stride": 2},
            "training": {"stage": training_stage, "comparison_arm": comparison_arm},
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
    """Reject shape-only grid equality while leaving canonical scientific arrays unchanged."""
    state = np.zeros((2, len(artifact.STATE_ORDER), 3, 3), dtype=np.float32)
    static = np.zeros((len(artifact.STATIC_ORDER), 3, 3), dtype=np.float32)
    x_coordinates, y_coordinates = np.meshgrid(
        np.asarray([0.0, 0.5, 1.0], dtype=np.float32),
        np.asarray([0.0, 0.5, 1.0], dtype=np.float32),
    )
    static[artifact.STATIC_ORDER.index("x")] = x_coordinates
    static[artifact.STATIC_ORDER.index("y")] = y_coordinates
    state_before = state.copy()
    static_before = static.copy()
    source = artifact.full_grid_representation((3, 3))

    identity = artifact.build_transient_spatial_identity(source, reference_states=state, static_conditioning=static)
    shifted_static = static.copy()
    shifted_static[artifact.STATIC_ORDER.index("x"), 1, 1] += 0.125
    different_coordinates = artifact.build_transient_spatial_identity(source, reference_states=state, static_conditioning=shifted_static)

    assert identity["evaluation_shape"] == different_coordinates["evaluation_shape"] == [3, 3]
    assert identity["grid_identity_sha256"] != different_coordinates["grid_identity_sha256"]
    assert identity["reference_grid_identity_sha256"] == identity["prediction_grid_identity_sha256"]
    assert np.array_equal(state, state_before)
    assert np.array_equal(static, static_before)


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


def test_prepared_evaluation_case_owns_and_guards_cpu_reference_states() -> None:
    """Keep CPU reference windows immutable after one strict prepared-case admission."""
    case = _evaluation_case()
    context = _context()
    prepared = rollout.prepare_transient_evaluation_case(context, case)
    expected = prepared.reference_states.clone()

    case.reference_states[:] = -999.0
    window = rollout._prepared_request(
        prepared,
        origin=1,
        length=1,
    )

    assert torch.equal(window.state, expected[:, 1])
    prepared.reference_states.add_(1.0)
    with pytest.raises(RuntimeError, match="mutated after strict admission"):
        rollout.benchmark_transient_full_rollout(
            context,
            case,
            prepared_case=prepared,
            warmup_passes=0,
            repetitions=1,
        )


@pytest.mark.parametrize("model_kind", ["rno", "urno"])
def test_rollout_modes_origins_horizons_conditioning_and_sequence_roundtrip(  # noqa: PLR0915 -- one compact rollout-to-artifact test verifies the complete persistence boundary
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    model_kind: str,
) -> None:
    """Keep modes, origins, conditioning, availability, and persistence aligned."""
    case = _evaluation_case(exact_stop_time=3.5)
    autonomous_requests: list[inference.TransientPreparedRequest] = []
    initial_states: list[object | None] = []

    def fake_teacher_forced(
        _context: inference.TransientInferenceContext,
        request: inference.TransientPreparedRequest,
        *,
        reference_states: torch.Tensor,
        capture: Any = (),
    ) -> inference.TransientTeacherForcedResult:
        # The network carries a hidden state, so every rolling origin's warm state is requested.
        assert tuple(capture) == (0, 1, 2)
        next_states = reference_states.clone()
        next_states[:, :, 0] += 1.0
        next_states[:, :, 2:] -= 1.0
        return inference.TransientTeacherForcedResult(
            next_states=next_states,
            scaled_deltas=torch.zeros_like(reference_states),
            decoded_deltas=next_states - reference_states,
            step_seconds=(0.01,) * request.length,
            timing=inference.TransientTiming(0.01 * request.length, "cpu", "float32", "one_step", request.length, 1.0, "trained_step"),
            captured_hidden={origin: f"state after {origin} transitions" if origin else None for origin in capture},
        )

    def fake_rollout(
        _context: inference.TransientInferenceContext,
        request: inference.TransientPreparedRequest,
        *,
        initial_hidden: object | None = None,
    ) -> inference.TransientRolloutResult:
        initial_states.append(initial_hidden)
        autonomous_requests.append(request)
        current = request.state.clone()
        length = int(request.boundary.shape[1])
        states: list[torch.Tensor] = []
        for _index in range(length):
            current = current.clone()
            current[:, 0] += 1.0
            current[:, 2:] -= 1.0
            states.append(current)
        predicted = torch.stack(states, dim=1)
        sources = torch.cat((request.state[:, None], predicted[:, :-1]), dim=1)
        decoded = predicted - sources
        return inference.TransientRolloutResult(
            states=predicted,
            scaled_deltas=torch.zeros((1, length, 4, 2, 2), dtype=torch.float32),
            timing=inference.TransientTiming(0.02 * length, "cpu", "float32", "autonomous_rollout", length, 1.0, "trained_step"),
            decoded_deltas=decoded,
            prediction_available=torch.ones((1, length), dtype=torch.bool),
        )

    monkeypatch.setattr(
        inference,
        "teacher_forced_prepared_transient_diagnostic",
        fake_teacher_forced,
    )
    monkeypatch.setattr(
        inference,
        "rollout_prepared_transient_autonomous_diagnostic",
        fake_rollout,
    )
    benchmark = rollout.benchmark_transient_full_rollout(
        _context(model_kind=model_kind),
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
        _context(model_kind=model_kind),
        case,
        identity=_identity(model_kind=model_kind),
        reference_completion={
            "physical_duration_hours": 3.5,
            "time_to_target_hours": 3.25,
            "target_reached": True,
            "right_censored": False,
            "stop_offset_hours": 0.25,
            "wet_fraction_series": {"time_hours": np.asarray([0.0, 1.0, 2.0, 3.0, 3.5]), "f_wet_dm": np.asarray([0.9, 0.8, 0.7, 0.6, 0.4])},
            "final_wet_fraction": 0.4,
            "target_wet_fraction_limit": 0.5,
            "physical_duration_availability": "available",
            "target_wet_fraction_limit_availability": "available",
        },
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
        replace(full[0], target=without_moisture_target).validated()
    with pytest.raises(ValueError, match="Target moisture"):
        replace(full[0], target={**full[0].target, "target_moisture_wb": 5.0}).validated()
    wrong_criterion = dict(full[0].target)
    wrong_criterion["criterion"] = "noncanonical"
    with pytest.raises(artifact.TransientSequenceArtifactError, match="first linearly interpolated crossing; rebuild"):
        replace(full[0], target=wrong_criterion).validated()
    unsupported_time = dict(full[0].target)
    unsupported_time.update(
        {
            "predicted_available": True,
            "predicted_unavailable_reason": None,
            "predicted_reached": True,
            "predicted_censored": False,
            "predicted_time_to_target": -0.5,
            "predicted_final_gap": 0.0,
        }
    )
    with pytest.raises(artifact.TransientSequenceArtifactError, match="within the physical times"):
        replace(full[0], target=unsupported_time).validated()
    # A full record's reference is only the canonical completion, censored only above the limit and its stop on the clock.
    censored_at_limit = {"reference_reached": False, "reference_censored": True, "reference_time_to_target": None, "reference_final_gap": 0.0}
    for changed, refusal in (
        ({"reference_evidence_scope": "regular_sequence_grid"}, "reference target evidence scope is unsupported"),
        (censored_at_limit, "contradicts its signed final gap"),
        ({"reference_time_to_target": 3.6}, "cannot exceed its evidence endpoint"),
        ({"reference_final_time": 4.5}, "exact-stop interval"),
    ):
        with pytest.raises(artifact.TransientSequenceArtifactError, match=refusal):
            replace(full[0], target={**full[0].target, **changed}).validated()
    invalid_times = full[0].physical_times.copy()
    invalid_times[1] = invalid_times[0]
    with pytest.raises(artifact.TransientSequenceArtifactError, match="zero-offset chain of the evaluated step"):
        replace(full[0], physical_times=invalid_times).validated()

    provenance = {
        "producer": {"analysis_sha256": "9" * 64},
        "run": {
            "name": "run",
            "best_checkpoint_sha256": "b" * 64,
            "parent_experiment": {
                "kind": "grouped",
                "parent_available": True,
                "parent_label": "transient_parent",
                "parent_identity_sha256": "a" * 64,
                "source_repository": {"commit": None, "dirty": None},
                "child_source_repository": {"commit": None, "dirty": None},
            },
        },
        "dataset": {"name": "transient_dataset", "role": "id", "identity": {"index_digest": "a" * 64}},
        "evaluation": {"config_identity": "d" * 64},
        "spatial_representation": {"inference_contract": "fixture"},
        "runtime": {"device": "cpu", "precision": "float32"},
        "lineage": {"strategy": "rollout"},
        "timing": {"report": {"cases": []}, "component_availability": {}},
    }
    with pytest.raises(ValueError, match="unique available records"):
        artifact.write_transient_sequence_artifact(
            tmp_path / "duplicate",
            dataset_name="transient_dataset",
            dataset_role="id",
            records=(full[0], full[0]),
            provenance=provenance,
        )

    stored = artifact.write_transient_sequence_artifact(
        tmp_path / "artifact",
        dataset_name="transient_dataset",
        dataset_role="id",
        records=evaluated.records,
        unavailable_horizons=evaluated.unavailable_horizons,
        provenance=provenance,
    )
    assert stored.identity_sha256
    assert len(stored.summaries) == len(evaluated.records)
    assert stored.unavailable_horizons == tuple(item.as_dict() for item in evaluated.unavailable_horizons)
    assert stored.summaries[0].identity["checkpoint_identity"] == {"sha256": "b" * 64}
    stored_full = next(record for record in stored.summaries if record.mode == "autonomous_full")
    assert stored_full.target["reference_time_to_target"] == 3.25
    assert all(summary.target["target_moisture_wb"] == pytest.approx(0.05) for summary in stored.summaries)
    identity_before_telemetry = stored.identity_sha256
    recorder = artifact_performance.ArtifactPerformanceRecorder(
        device="cpu",
        dtype="float32",
    )
    with recorder.stage("inference"):
        recorder.increment("case_count")
        recorder.increment("forward_call_count", 3)
    artifact_timing.write_stage_timing(tmp_path / "artifact", {"operational_performance": recorder.snapshot()})
    with_telemetry = artifact.load_transient_sequence_artifact_index(tmp_path / "artifact")
    assert with_telemetry.identity_sha256 == identity_before_telemetry
    assert with_telemetry.provenance["timing"]["operational_performance"]["counts"] == {
        "case_count": 1,
        "forward_call_count": 3,
    }
    assert len(tuple((tmp_path / "artifact" / "npz").glob("*.npz"))) == 1
    persisted_rows = pd.read_parquet(tmp_path / "artifact" / "artifacts.parquet")
    assert len(set(persisted_rows["payload_path"])) == 1
    for origin in (0, 1, 2):
        rolling = persisted_rows[(persisted_rows["mode"] == "rolling_origin") & (persisted_rows["origin_index"] == origin)]
        assert len(set(rolling["chain_id"])) == 1

    artifact_root = tmp_path / "artifact"
    parquet_path = artifact_root / "artifacts.parquet"
    marker_path = artifact_root / artifact_contracts.ARTIFACT_PROVENANCE_FILENAME
    original_parquet = parquet_path.read_bytes()
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    mismatched_rows = persisted_rows.copy()
    mismatched_rows.loc[0, "case_id"] = "different-case"
    mismatched_rows.to_parquet(parquet_path, index=False)
    marker["outputs"] = artifact_contracts.artifact_output_manifest(artifact_root)
    common.serialization.atomic_write_json(marker_path, marker)
    with pytest.raises(artifact.TransientSequenceArtifactError, match="identity contradicts"):
        artifact.load_transient_sequence_artifact_index(artifact_root)
    parquet_path.write_bytes(original_parquet)
    marker["outputs"] = artifact_contracts.artifact_output_manifest(artifact_root)
    common.serialization.atomic_write_json(marker_path, marker)

    calls: list[str] = []
    payload_loads: list[str] = []
    original_loader = artifact._record_from_row
    original_np_load = artifact.np.load

    def counted_np_load(*args: Any, **kwargs: Any) -> Any:
        payload_loads.append(args[0].name)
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
    assert indexed.cache_limit == 1
    assert calls == []
    artifact.validate_transient_sequence_payload_inventory(indexed)
    assert payload_loads == [str(payload_path)]
    assert indexed.cache_size == 0
    payload_loads.clear()
    selected_case = indexed.records(case_id=_CASE_ID)
    assert len(selected_case) == len(evaluated.records)
    assert len(calls) == len(evaluated.records)
    assert payload_loads == [str(payload_path)]
    assert indexed.cache_size == 1

    with original_np_load(payload_path, allow_pickle=False) as loaded_payload:
        corrupted_payload = {name: loaded_payload[name] for name in loaded_payload.files}

    # A payload replaced after its digest check must not be parsed: the archive reads the verified handle.
    sibling = payload_path.with_name("replacement.tmp")
    with sibling.open("wb") as stream:
        np.savez_compressed(stream, **corrupted_payload, unexpected=np.asarray([1]))
    parsed: list[Any] = []

    def replacing_np_load(*args: Any, **kwargs: Any) -> Any:
        sibling.replace(payload_path)
        parsed.append(original_np_load(*args, **kwargs))
        return parsed[-1]

    original_bytes = payload_path.read_bytes()
    monkeypatch.setattr(artifact.np, "load", replacing_np_load)
    artifact.load_transient_sequence_artifact_index(artifact_root).records(case_id=_CASE_ID)
    monkeypatch.setattr(artifact.np, "load", counted_np_load)
    assert "unexpected" not in parsed[0].files
    payload_path.write_bytes(original_bytes)

    # An in-place change after the check is refused when a lazily read member would rely on it.
    lazy_payload = artifact._TransientCasePayload(
        payload_path, expected_sha256=artifact.common.serialization.file_sha256(payload_path), chain_lengths={}
    )
    with payload_path.open("ab") as appended:
        appended.write(b"\0")
    with pytest.raises(artifact.TransientSequenceArtifactError, match="cannot be read"):
        lazy_payload["reference_states"]
    lazy_payload.close()
    payload_path.write_bytes(original_bytes)

    np.savez_compressed(payload_path, **corrupted_payload, unexpected=np.asarray([1]))
    reloaded = artifact.load_transient_sequence_artifact_index(artifact_root)  # same path set: the index is admitted, the bytes are checked on open
    with pytest.raises(artifact.TransientSequenceArtifactError, match="digest changed"):
        reloaded.records(case_id=_CASE_ID)
    with pytest.raises(artifact.TransientSequenceArtifactError, match="digest changed"):  # checked before the archive is opened
        artifact.validate_transient_sequence_payload_inventory(indexed)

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
    interpolation on its chain, or is censored with the chain's last time as its final time, a lower bound.
    """
    fractions = (*hourly, stop_fraction)
    states = np.zeros((3, 4, 2, 2), dtype=np.float32)
    for index in range(3):
        states[index] = np.asarray([300.0 + index, 0.5, 12.0 - index, 10.0 - index], dtype=np.float32)[:, None, None]
    stored = datasets.contracts.transient.StoredTransientCase(
        package_case_id=_CASE_ID,
        states=states,
        state_time=np.arange(3, dtype=np.float64),
        stored_interval_h=1.0,
        static=_static(),
        scalars=np.asarray([1.0, 0.5, 0.25, 1.0, 0.01, 1.0, 0.2, 1000.0], dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, 2.5]), np.asarray([[300.0, 0.01], [320.0, 0.02]])),
        exact_stop_time=2.5,
        exact_stop_state=states[-1].copy(),
    )
    case = rollout.assemble_transient_evaluation_case(stored, time_step_h=2.0, step_mode="untrained_step", dataset_role="id", metadata={})
    completion = {
        "physical_duration_hours": 2.5,
        "time_to_target_hours": reference_time_h,
        "target_reached": True,
        "right_censored": False,
        "stop_offset_hours": 2.5 - reference_time_h,
        "wet_fraction_series": {"time_hours": np.asarray([0.0, 1.0, 2.0, 2.5]), "f_wet_dm": np.asarray(fractions)},
        "final_wet_fraction": stop_fraction,
        "target_wet_fraction_limit": 0.05,
        "physical_duration_availability": "available",
        "target_wet_fraction_limit_availability": "available",
    }

    def stored_next(request: inference.TransientPreparedRequest) -> torch.Tensor:
        """Return the stored states at the request's next times: a prediction equal to every evaluated state."""
        return torch.from_numpy(states[np.rint(request.t_next.cpu().numpy()[0]).astype(int)])[None]

    def teacher_forced(
        _context: inference.TransientInferenceContext,
        request: inference.TransientPreparedRequest,
        *,
        reference_states: torch.Tensor,
        capture: Any = (),
    ) -> inference.TransientTeacherForcedResult:
        next_states = stored_next(request)
        return inference.TransientTeacherForcedResult(
            next_states=next_states,
            scaled_deltas=torch.zeros_like(next_states),
            decoded_deltas=next_states - reference_states,
            step_seconds=(0.01,) * request.length,
            timing=inference.TransientTiming(0.01 * request.length, "cpu", "float32", "one_step", request.length, 2.0, "untrained_step"),
            captured_hidden=dict.fromkeys(capture),
        )

    def autonomous(
        _context: inference.TransientInferenceContext,
        request: inference.TransientPreparedRequest,
        *,
        initial_hidden: object | None = None,
    ) -> inference.TransientRolloutResult:
        del initial_hidden
        predicted = stored_next(request)
        return inference.TransientRolloutResult(
            states=predicted,
            scaled_deltas=torch.zeros_like(predicted),
            timing=inference.TransientTiming(0.01 * request.length, "cpu", "float32", "autonomous_rollout", request.length, 2.0, "untrained_step"),
            decoded_deltas=predicted - torch.cat((request.state[:, None], predicted[:, :-1]), dim=1),
            prediction_available=torch.ones((1, request.length), dtype=torch.bool),
        )

    def stored_fraction(values: np.ndarray, **_kwargs: Any) -> np.ndarray:
        """Return the stored f_wet_dm of each state, which its temperature of 300 K plus its stored position names."""
        return np.asarray(hourly)[np.rint(values[:, 0, 0, 0] - 300.0).astype(int)]

    monkeypatch.setattr(inference, "teacher_forced_prepared_transient_diagnostic", teacher_forced)
    monkeypatch.setattr(inference, "rollout_prepared_transient_autonomous_diagnostic", autonomous)
    monkeypatch.setattr(rollout, "wet_fraction_series", stored_fraction)
    evaluated = rollout.evaluate_transient_case(
        _context(),
        case,
        identity={**_identity(), "evaluation_step": case.evaluation_step},
        reference_completion=completion,
        target_wet_basis=0.12,
        target_fraction_limit=0.05,
    )

    full = next(record for record in evaluated.records if record.mode == "autonomous_full")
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


def test_nonfinite_evaluation_completes_all_modes_with_unavailable_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep diagnostic predictions out of strict target-domain conversion."""
    case = _evaluation_case()

    def finite_teacher_forced(
        _context: inference.TransientInferenceContext,
        request: inference.TransientPreparedRequest,
        *,
        reference_states: torch.Tensor,
        capture: Any = (),
    ) -> inference.TransientTeacherForcedResult:
        del capture
        return inference.TransientTeacherForcedResult(
            next_states=reference_states.clone(),
            scaled_deltas=torch.zeros_like(reference_states),
            decoded_deltas=torch.zeros_like(reference_states),
            step_seconds=(0.01,) * request.length,
            timing=inference.TransientTiming(0.01 * request.length, "cpu", "float32", "one_step", request.length, 1.0, "trained_step"),
            captured_hidden={},
        )

    def nonfinite_rollout(
        _context: inference.TransientInferenceContext,
        request: inference.TransientPreparedRequest,
        *,
        initial_hidden: object | None = None,
    ) -> inference.TransientRolloutResult:
        del initial_hidden
        shape = (1, request.length, 4, 2, 2)
        states = torch.full(shape, float("nan"), dtype=torch.float32)
        scaled = torch.full(shape, float("nan"), dtype=torch.float32)
        decoded = torch.full(shape, float("nan"), dtype=torch.float32)
        states[:, 0, 0, 0, 0] = float("nan")
        states[:, 0, 1, 0, 0] = float("inf")
        states[:, 0, 2, 0, 0] = float("-inf")
        scaled[:, 0].copy_(states[:, 0])
        decoded[:, 0].copy_(states[:, 0])
        available = torch.zeros((1, request.length), dtype=torch.bool)
        available[:, 0] = True
        return inference.TransientRolloutResult(
            states=states,
            scaled_deltas=scaled,
            decoded_deltas=decoded,
            prediction_available=available,
            timing=inference.TransientTiming(0.01, "cpu", "float32", "autonomous_rollout", 1, 1.0, "trained_step"),
        )

    monkeypatch.setattr(
        inference,
        "teacher_forced_prepared_transient_diagnostic",
        finite_teacher_forced,
    )
    monkeypatch.setattr(
        inference,
        "rollout_prepared_transient_autonomous_diagnostic",
        nonfinite_rollout,
    )

    evaluated = rollout.evaluate_transient_case(
        _context(),
        case,
        identity=_identity(),
        reference_completion={
            "physical_duration_hours": 3.0,
            "time_to_target_hours": None,
            "target_reached": False,
            "right_censored": True,
            "stop_offset_hours": None,
            "wet_fraction_series": {"time_hours": np.asarray([0.0, 1.0, 2.0, 3.0]), "f_wet_dm": np.asarray([0.9, 0.85, 0.8, 0.75])},
            "final_wet_fraction": 0.75,
            "target_wet_fraction_limit": 0.5,
            "physical_duration_availability": "available",
            "target_wet_fraction_limit_availability": "available",
        },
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
    assert full.prediction_available.tolist() == [True, False, False]
    assert full.scaled_model_outputs is not None
    assert np.isnan(full.scaled_model_outputs[0, 0, 0, 0])
    assert np.isposinf(full.scaled_model_outputs[0, 1, 0, 0])
    assert np.isneginf(full.scaled_model_outputs[0, 2, 0, 0])
    assert evaluated.prediction_validity["status"] == validity_contract.NONFINITE
    assert evaluated.model_calls == 7


def _cache_test_record(case_id: str, *, mode: artifact.EvaluationMode, grid: tuple[int, int] = (2, 2)) -> artifact.TransientSequenceRecord:
    """Build one minimal strict record for case-payload cache coverage on a unit-spaced grid."""
    static = np.zeros((len(artifact.STATIC_ORDER), *grid), dtype=np.float32)
    static[0], static[1] = np.meshgrid(np.arange(grid[1], dtype=np.float32), np.arange(grid[0], dtype=np.float32))
    static[artifact.STATIC_ORDER.index("rho_bu_dry")] = 400.0
    identity = _identity()
    identity["case_id"] = case_id
    identity["spatial_representation"] = _spatial_identity(static)
    identity["simulation_identity"] = {"simulation_case_id": case_id, "source_batch_id": "batch"}
    full_autonomous = mode == "autonomous_full"
    target = {
        "criterion": artifact.TARGET_CRITERION,
        "limit": 0.5,
        "target_moisture_wb": 0.05,
        "reference_evidence_scope": "canonical_completed_case" if full_autonomous else "unavailable_partial_interval",
        "predicted_evidence_scope": "regular_sequence_grid",
        "reference_available": full_autonomous,
        "predicted_available": True,
        "reference_unavailable_reason": None if full_autonomous else "partial sequence",
        "predicted_unavailable_reason": None,
        "reference_reached": False,
        "predicted_reached": False,
        "reference_censored": full_autonomous,
        "predicted_censored": True,
        "reference_time_to_target": None,
        "predicted_time_to_target": None,
        "reference_final_gap": 0.1 if full_autonomous else None,
        "predicted_final_gap": 0.1,
        "reference_final_time": 1.0 if full_autonomous else None,
        "predicted_final_time": 1.0,
        "predicted_negative_water": False,
    }
    physical_times = np.asarray([0.0, 1.0], dtype=np.float64)
    reference_states = np.zeros((2, len(artifact.STATE_ORDER), *grid), dtype=np.float32)
    predicted_states = reference_states.copy()
    prediction_fields = _prediction_fields(
        predicted_states=predicted_states,
        predicted_increments=np.diff(predicted_states, axis=0),
        physical_times=physical_times,
        mode=mode,
        origin_index=0,
    )
    return artifact.TransientSequenceRecord(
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
        target=target,
        timing={},
        exclusion={"excluded": False, "reason": None},
    ).validated()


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
    target = {
        **base.target,
        "predicted_available": False,
        "predicted_unavailable_reason": ("prediction_contains_nonfinite_model_output"),
        "predicted_reached": False,
        "predicted_censored": False,
        "predicted_time_to_target": None,
        "predicted_final_gap": None,
        "predicted_final_time": None,
    }
    return replace(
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
    ).validated()


@pytest.mark.parametrize("gap", [pytest.param(0.0, id="at-the-limit"), pytest.param(-0.1, id="below-the-limit")])
def test_a_censored_prediction_whose_final_gap_is_at_or_below_zero_is_refused(gap: float) -> None:
    """A censored prediction never crossed the limit, so its final wet fraction must lie above it; only a reached one may end anywhere."""
    record = _cache_test_record(_CASE_ID, mode="autonomous_full")
    with pytest.raises(artifact.TransientSequenceArtifactError, match="predicted censored target contradicts its signed final gap"):
        replace(record, target={**record.target, "predicted_final_gap": gap}).validated()


def test_the_negative_water_mark_is_boolean_and_belongs_to_available_predicted_evidence() -> None:
    """A mark of another type, or on evidence without a prediction, is refused."""
    record = _cache_test_record(_CASE_ID, mode="autonomous_full")
    assert replace(record, target={**record.target, "predicted_negative_water": True}).validated().target["predicted_negative_water"] is True
    unavailable = _nonfinite_cache_test_record(_CASE_ID)
    for source, mark in ((record, 1), (unavailable, True)):
        with pytest.raises(artifact.TransientSequenceArtifactError, match="negative-water mark"):
            replace(source, target={**source.target, "predicted_negative_water": mark}).validated()


# A configured step within half the time tolerance of the 0.25 h stored interval (stride 1): 20 steps are 8 µh past 5 h.
_NEAR_QUARTER_H = 0.2500004


def _quarter_clock_record(
    mode: artifact.EvaluationMode, *, origin_index: int, calls: int, requested: Any, trajectory_length: int = 21, step_mode: str = "trained_step"
) -> artifact.TransientSequenceRecord:
    """Return one record of a case stored every 0.25 h to ``(trajectory_length - 1) / 4`` h, evaluated at the step 0.2500004 h."""
    base = _cache_test_record(_CASE_ID, mode=mode)
    positions = origin_index + np.arange(calls + 1, dtype=np.int64)
    times = positions * 0.25
    states = np.zeros((calls + 1, len(artifact.STATE_ORDER), 2, 2), dtype=np.float32)
    increments = np.diff(states, axis=0)
    fields = _prediction_fields(predicted_states=states, predicted_increments=increments, physical_times=times, mode=mode, origin_index=origin_index)
    step = {"time_step_h": _NEAR_QUARTER_H, "step_mode": step_mode, "stored_interval_h": 0.25}
    last_regular = (trajectory_length - 1) * 0.25
    target = {**base.target, "predicted_final_time": float(times[-1])}
    if mode == "autonomous_full":
        target["reference_final_time"] = last_regular
    return replace(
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
    ).validated()


def test_an_admitted_step_off_its_nominal_hours_strides_the_stored_clock_in_records_summaries_and_inventory(tmp_path: Path) -> None:
    """
    The step 0.2500004 h strides the 0.25 h clock by one: its 20-call chain is a valid 5 h chain, not 8 µh past it.

    Record admission, the summary of a record at the 4 h origin and the role inventory take times from the stored clock.
    """
    full = _quarter_clock_record("autonomous_full", origin_index=0, calls=20, requested="full")
    late = _quarter_clock_record("rolling_origin", origin_index=16, calls=4, requested="full")
    root = tmp_path / "near-quarter"
    provenance = _cache_test_provenance()
    artifact.write_transient_sequence_artifact(root, dataset_name="transient_dataset", dataset_role="id", records=(full, late), provenance=provenance)
    summaries = artifact.load_transient_sequence_artifact_index(root).summaries
    assert {(summary.origin_index, summary.origin_time) for summary in summaries} == {(0, 0.0), (16, 4.0)}

    available, unavailable = artifact.rolling_inventory(
        case_id=_CASE_ID, dataset_role="id", evaluation_step=full.identity["evaluation_step"], trajectory_length=21, last_regular_time_h=5.0
    )
    slots = [
        *(("teacher_forced_one_step", origin, _NEAR_QUARTER_H, 1) for origin in range(20)),
        ("autonomous_full", 0, "full", 20),
        *(("rolling_origin", origin, horizon, calls) for origin, horizon, calls in available),
    ]
    assert {(origin, horizon) for _mode, origin, horizon, _calls in slots[21:]} >= {(8, "full"), (16, "full")}
    records = [
        SimpleNamespace(
            case_id=_CASE_ID,
            dataset_role="id",
            identity=full.identity,
            trajectory_length=21,
            last_regular_time_h=5.0,
            mode=mode,
            origin_index=origin,
            requested_horizon=horizon,
            available_horizon=calls,
        )
        for mode, origin, horizon, calls in slots
    ]
    artifact_generator._validate_sequence_inventory(
        records,
        [item.as_dict() for item in unavailable],
        expected_cases={_CASE_ID},
        dataset_role="id",
        evaluation_step=artifact_plan.EvaluationStep(_NEAR_QUARTER_H, "trained_step"),
    )


def test_the_hours_an_unavailable_horizon_has_left_at_an_admitted_step_are_the_stored_clocks_never_calls_times_the_step() -> None:
    """
    At the step 0.2500004 h on a 0.25 h clock the available hours are the stored clock's extent of the available calls.

    The one call after the only origin of a 0.25 h case, where the 0.5 h horizon needs two, reaches 0.25 h, not 0.2500004 h;
    100 available calls reaching 25 h are admitted, and hours that another call count would reach are refused.
    """
    _available, unavailable = artifact.rolling_inventory(
        case_id=_CASE_ID,
        dataset_role="id",
        evaluation_step={"time_step_h": _NEAR_QUARTER_H, "step_mode": "trained_step", "stored_interval_h": 0.25},
        trajectory_length=2,
        last_regular_time_h=0.25,
    )
    assert [(item.requested_horizon, item.available_calls, item.as_dict()["available_horizon_h"]) for item in unavailable] == [(0.5, 1, 0.25)]
    evidence: dict[str, Any] = {
        "case_id": _CASE_ID,
        "dataset_role": "id",
        "time_step_h": _NEAR_QUARTER_H,
        "origin_time_h": 0.0,
        "requested_horizon": 101 * _NEAR_QUARTER_H,
        "available_calls": 100,
        "reason": "requested_fixed_horizon_exceeds_case_future_support",
    }
    assert artifact.UnavailableHorizon(**evidence, available_horizon_h=25.0).as_dict()["available_horizon_h"] == 25.0
    with pytest.raises(artifact.TransientSequenceArtifactError, match="genuinely unsupported"):
        artifact.UnavailableHorizon(**evidence, available_horizon_h=24.75).as_dict()


def test_record_ids_bind_their_stored_range_and_chain_ids_the_evaluated_step_and_origin_position() -> None:
    """A full record of a shorter chain is another record; a chain names its step, mode and origin position, and prefixes share it."""
    full = _quarter_clock_record("autonomous_full", origin_index=0, calls=20, requested="full")
    shorter = _quarter_clock_record("autonomous_full", origin_index=0, calls=16, requested="full", trajectory_length=17)
    untrained = _quarter_clock_record("autonomous_full", origin_index=0, calls=20, requested="full", step_mode="untrained_step")
    prefix = _quarter_clock_record("rolling_origin", origin_index=16, calls=1, requested=0.25)
    longest = _quarter_clock_record("rolling_origin", origin_index=16, calls=4, requested="full")

    assert full.record_id != shorter.record_id
    assert artifact._chain_id(full) == artifact._chain_id(shorter) != artifact._chain_id(untrained)
    assert artifact._chain_id(prefix) == artifact._chain_id(longest) != artifact._chain_id(full)


@pytest.mark.parametrize(
    ("channel", "value"),
    [
        ("T", -1.0),
        ("T", 2_001.0),
        ("phi", -0.01),
        ("phi", 1.11),
        ("w_surf", -0.01),
        ("w_int", -0.01),
    ],
)
def test_prediction_validity_classifies_each_finite_field_domain(
    channel: str,
    value: float,
) -> None:
    """Count finite field-domain violations without changing raw values."""
    states = np.ones((1, len(artifact.STATE_ORDER), 6, 6), dtype=np.float32)
    states[:, 0] = 300.0
    states[:, 1] = 0.5
    channel_index = artifact.STATE_ORDER.index(channel)
    states[0, channel_index, 2, 2] = value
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

    assert validity["status"] == validity_contract.FINITE_BUT_PHYSICALLY_INVALID
    assert validity["channels"][channel]["physically_invalid_finite_count"] == 1
    assert validity["first_invalid"]["channel"] == channel
    assert states[0, channel_index, 2, 2] == value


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
    tampered = json.loads(json.dumps(first))
    tampered["first_bound_violation"]["w_surf"] = None
    with pytest.raises(ValueError, match="first bound violation"):
        transient_validity.validate_prediction_validity_document(tampered)


def _validity_states(grid: int = 6) -> np.ndarray:
    states = np.ones((1, len(artifact.STATE_ORDER), grid, grid), dtype=np.float32)
    states[:, 0] = 300.0
    states[:, 1] = 0.5
    return states


def _status_of(states: np.ndarray) -> str:
    zeros = np.zeros_like(states)
    return transient_validity.build_prediction_validity(
        scaled_model_outputs=zeros,
        decoded_physical_increments=zeros,
        reconstructed_states=states,
        prediction_available=np.ones(1, dtype=bool),
        physical_times=np.asarray([0.0, 1.0]),
        mode="autonomous_full",
        origin_index=0,
    )["status"]


@pytest.mark.parametrize(
    ("phi", "index", "status"),
    [
        (1.09, (2, 2), validity_contract.VALID),
        (5.6, (0, 0), validity_contract.VALID),
        (-0.64, (1, 5), validity_contract.VALID),
        (5.6, (2, 0), validity_contract.FINITE_BUT_PHYSICALLY_INVALID),
    ],
)
def test_physical_invalid_mask_phi_range_and_corner_blocks(phi: float, index: tuple[int, int], status: str) -> None:
    """Apply the phi range [0, 1.10] and exclude the 2x2 corner blocks."""
    states = _validity_states()
    states[0, 1, index[0], index[1]] = phi
    assert _status_of(states) == status


def test_corner_nan_remains_nonfinite() -> None:
    """Corner exclusion does not hide non-finite values."""
    states = _validity_states()
    states[0, 1, 0, 0] = np.nan
    assert _status_of(states) == validity_contract.NONFINITE


def test_prediction_validity_classifies_valid_and_complete_nonfinite_fields() -> None:
    """Distinguish all-valid support from one wholly non-finite state field."""
    states = np.ones((1, len(artifact.STATE_ORDER), 2, 2), dtype=np.float32)
    states[:, 0] = 300.0
    states[:, 1] = 0.5
    increments = np.zeros_like(states)
    valid = transient_validity.build_prediction_validity(
        scaled_model_outputs=increments,
        decoded_physical_increments=increments,
        reconstructed_states=states,
        prediction_available=np.ones(1, dtype=bool),
        physical_times=np.asarray([0.0, 1.0]),
        mode="autonomous_full",
        origin_index=0,
    )
    assert valid["status"] == validity_contract.VALID

    channel_index = artifact.STATE_ORDER.index("w_int")
    for values in (increments, states):
        values[:, channel_index] = np.nan
    nonfinite = transient_validity.build_prediction_validity(
        scaled_model_outputs=increments,
        decoded_physical_increments=increments,
        reconstructed_states=states,
        prediction_available=np.ones(1, dtype=bool),
        physical_times=np.asarray([0.0, 1.0]),
        mode="autonomous_full",
        origin_index=0,
    )
    assert nonfinite["status"] == validity_contract.NONFINITE
    assert nonfinite["channels"]["w_int"]["nan_count"] == 4
    assert nonfinite["stages"]["raw_scaled_model_output"]["channels"]["w_int"]["nan_count"] == 4
    assert np.isnan(states[:, channel_index]).all()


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
    wrong_tail = json.loads(json.dumps(validity))
    wrong_tail["uncomputed_value_count"] += 1
    with pytest.raises(ValueError, match="uncomputed count"):
        transient_validity.validate_prediction_validity_document(wrong_tail)
    wrong_first = json.loads(json.dumps(validity))
    wrong_first["first_invalid"]["transition_index"] += 1
    with pytest.raises(ValueError, match="sequence coordinates"):
        transient_validity.validate_prediction_validity_document(wrong_first)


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
    stager = artifact.TransientSequenceArtifactStager(
        root,
        dataset_name="transient_dataset",
        dataset_role="id",
    )
    stager.write_case(
        (record,),
        metric_statistics={record.record_id: statistics},
    )
    stager.finalize(provenance=_cache_test_provenance())

    indexed = artifact.load_transient_sequence_artifact_index(root)
    summary = indexed.summaries[0]
    assert summary.prediction_validity["status"] == validity_contract.NONFINITE
    assert summary.metric_statistics is not None
    assert summary.metric_statistics["cumulative"]["available"] is False
    loaded = artifact.load_transient_sequence_artifact(root).records[0]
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
    stager = artifact.TransientSequenceArtifactStager(root, dataset_name="transient_dataset", dataset_role="id")
    stager.write_case((record,))
    stager.finalize(provenance=_cache_test_provenance())
    loaded = artifact.load_transient_sequence_artifact(root).records[0]
    assert loaded.scaled_model_outputs is None
    return loaded


@pytest.mark.parametrize(
    ("bounded", "increment", "stored", "admitted"),
    [
        (True, -3.0, 0.0, True),
        (True, -3.0, -3.0, False),
        (True, -np.inf, -np.inf, True),
        (False, -3.0, -3.0, True),
        (False, -3.0, 0.0, False),
    ],
    ids=["bounded", "bounded-run-stores-negative", "bounded-run-keeps-non-finite", "free", "free-run-stores-zero"],
)
def test_a_stored_water_state_is_the_reconstruction_under_the_runs_own_water_bound(
    bounded: bool, increment: float, stored: float, admitted: bool
) -> None:
    """The identity names model.nonnegative_water: zero for a decoded state below it belongs to a bounded run alone, a negative one to a free run."""
    base = _cache_test_record(_CASE_ID, mode="autonomous_full")
    water = artifact.STATE_ORDER.index("w_int")
    states, increments = base.predicted_states.copy(), base.predicted_increments.copy()
    states[1, water], increments[0, water] = stored, increment
    fields = _prediction_fields(
        predicted_states=states, predicted_increments=increments, physical_times=base.physical_times, mode=base.mode, origin_index=0
    )
    record = replace(base, predicted_states=states, identity={**base.identity, "nonnegative_water": bounded}, **fields)

    if admitted:
        assert record.validated().identity["nonnegative_water"] is bounded
    else:
        with pytest.raises(artifact.TransientSequenceArtifactError, match="increments contradict"):
            record.validated()


def test_write_admission_requires_raw_scaled_outputs(tmp_path: Path) -> None:
    """Fresh writes validate against raw outputs before the reduced bundle drops them."""
    record = replace(_cache_test_record(_CASE_ID, mode="autonomous_full"), scaled_model_outputs=None)
    stager = artifact.TransientSequenceArtifactStager(tmp_path / "raw", dataset_name="transient_dataset", dataset_role="id")
    with pytest.raises(artifact.TransientSequenceArtifactError, match="raw scaled"):
        stager.write_case((record,))


def test_load_admission_rejects_impossible_first_invalid(tmp_path: Path) -> None:
    """First-invalid evidence must stay inside the persisted time and grid support."""
    loaded = _loaded_record(tmp_path, _nonfinite_cache_test_record(_CASE_ID))
    validity = json.loads(json.dumps(loaded.prediction_validity))
    validity["first_invalid"]["spatial_index"] = [999, 999]
    validity["first_invalid"]["physical_time"] = 999.0
    with pytest.raises(ValueError, match="first-invalid"):
        replace(loaded, prediction_validity=validity).validated()


def test_load_admission_rejects_fabricated_nonfinite_on_finite_payload(tmp_path: Path) -> None:
    """Raw-stage non-finite counts require non-finite decoded and state values."""
    loaded = _loaded_record(tmp_path, _cache_test_record(_CASE_ID, mode="autonomous_full"))
    validity = json.loads(json.dumps(loaded.prediction_validity))
    channel = validity["stages"]["raw_scaled_model_output"]["channels"][artifact.STATE_ORDER[0]]
    channel.update(finite_value_count=channel["finite_value_count"] - 1, nonfinite_value_count=1, nan_count=1)
    validity["status"] = validity_contract.NONFINITE
    validity["first_invalid"] = {
        "kind": validity_contract.NONFINITE,
        "stage": "raw_scaled_model_output",
        "mode": validity["mode"],
        "origin_index": validity["origin_index"],
        "rollout_step": 1,
        "transition_index": validity["origin_index"],
        "physical_time": float(loaded.physical_times[1]),
        "channel": artifact.STATE_ORDER[0],
        "channel_index": 0,
        "spatial_index": [0, 0],
    }
    with pytest.raises(ValueError, match="propagation"):
        replace(loaded, prediction_validity=validity).validated()


def test_load_admission_rejects_upstream_first_invalid_on_a_finite_state(tmp_path: Path) -> None:
    """A raw or decoded non-finite value must reach the persisted state at the same element."""
    loaded = _loaded_record(tmp_path, _nonfinite_cache_test_record(_CASE_ID))
    validity = json.loads(json.dumps(loaded.prediction_validity))
    assert validity["first_invalid"]["stage"] != "reconstructed_state"
    channel = validity["first_invalid"]["channel_index"]
    y_index, x_index = (int(item) for item in np.argwhere(np.isfinite(loaded.predicted_states[1, channel]))[0])
    validity["first_invalid"]["spatial_index"] = [y_index, x_index]
    with pytest.raises(ValueError, match="first-invalid evidence"):
        replace(loaded, prediction_validity=validity).validated()


@pytest.mark.parametrize(
    ("stage", "channel_index"),
    [("reconstructed_state", 0), ("raw_scaled_model_output", 1)],
)
def test_load_admission_rejects_first_invalid_after_the_earliest_persisted_nan(tmp_path: Path, stage: str, channel_index: int) -> None:
    """A persisted NaN was a raw NaN, so first-invalid evidence cannot sort after it."""
    loaded = _loaded_record(tmp_path, _nonfinite_cache_test_record(_CASE_ID))
    validity = json.loads(json.dumps(loaded.prediction_validity))
    validity["first_invalid"].update(stage=stage, channel=artifact.STATE_ORDER[channel_index], channel_index=channel_index)
    with pytest.raises(ValueError, match="first-invalid evidence"):
        replace(loaded, prediction_validity=validity).validated()


def test_load_admission_rejects_nan_claimed_where_the_state_is_infinite(tmp_path: Path) -> None:
    """NaN counts agree across stages; overflow may only add infinities of one sign."""
    loaded = _loaded_record(tmp_path, _nonfinite_cache_test_record(_CASE_ID))
    validity = json.loads(json.dumps(loaded.prediction_validity))
    for stage in ("raw_scaled_model_output", "decoded_physical_increment"):
        channel = validity["stages"][stage]["channels"][artifact.STATE_ORDER[1]]
        assert channel["positive_infinity_count"] == 1
        channel.update(nan_count=1, positive_infinity_count=0)
    with pytest.raises(ValueError, match="propagation"):
        replace(loaded, prediction_validity=validity).validated()


def test_load_admission_rejects_step_counts_contradicting_availability(tmp_path: Path) -> None:
    """Requested and computed step counts must match the persisted availability mask."""
    loaded = _loaded_record(tmp_path, _nonfinite_cache_test_record(_CASE_ID))
    validity = json.loads(json.dumps(loaded.prediction_validity))
    validity["requested_step_count"] = 2
    validity["uncomputed_step_count"] = 1
    validity["uncomputed_value_count"] = len(artifact.STATE_ORDER) * int(np.prod(loaded.predicted_states.shape[-2:]))
    with pytest.raises(ValueError, match="step counts"):
        replace(loaded, prediction_validity=validity).validated()


def _chain_test_record(
    mode: artifact.EvaluationMode,
    *,
    origin_index: int,
    horizon: int,
    reference: np.ndarray,
    chain: np.ndarray,
    requested: artifact.RequestedHorizon | None = None,
) -> artifact.TransientSequenceRecord:
    """Build one strict record that follows ``reference[origin_index]`` with the first ``horizon`` states of ``chain``."""
    base = _cache_test_record(_CASE_ID, mode=mode)
    states = np.concatenate((reference[origin_index : origin_index + 1], chain[:horizon]))
    times = np.arange(origin_index, origin_index + horizon + 1, dtype=np.float64)
    fields = _prediction_fields(
        predicted_states=states,
        predicted_increments=np.diff(states, axis=0),
        physical_times=times,
        mode=mode,
        origin_index=origin_index,
    )
    target = {**base.target, "predicted_final_time": float(times[-1])}
    if mode == "autonomous_full":
        target["reference_final_time"] = float(times[-1])
    return replace(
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
        predicted_increments=fields["predicted_increments"],
        scaled_model_outputs=fields["scaled_model_outputs"],
        prediction_available=fields["prediction_available"],
        prediction_nonfinite_mask=fields["prediction_nonfinite_mask"],
        prediction_physical_invalid_mask=fields["prediction_physical_invalid_mask"],
        prediction_validity=fields["prediction_validity"],
        temporal_mask=np.ones(horizon + 1, dtype=bool),
        boundary_conditioning=np.zeros((horizon, len(artifact.BOUNDARY_ORDER)), dtype=np.float32),
        target=target,
    ).validated()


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

    restored = {record.record_id: record for record in artifact.load_transient_sequence_artifact(root).records}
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
    stager = artifact.TransientSequenceArtifactStager(tmp_path / "wrong", dataset_name="transient_dataset", dataset_role="id")
    with pytest.raises(artifact.TransientSequenceArtifactError, match="bit for bit"):
        stager.write_case(records)


def _write_chain_test_artifact(tmp_path: Path, records: tuple[artifact.TransientSequenceRecord, ...]) -> Path:
    """Write the chain fixture as a finalized artifact and return its root."""
    root = tmp_path / "chains"
    artifact.write_transient_sequence_artifact(
        root,
        dataset_name="transient_dataset",
        dataset_role="id",
        records=records,
        provenance=_cache_test_provenance(),
    )
    return root


def _resign_chain_test_artifact(root: Path, *, rows: pd.DataFrame | None = None, payload: dict[str, np.ndarray] | None = None) -> None:
    """Replace the summary table and/or the case bundle, then rebind the row digests and the output manifest."""
    payload_path = next((root / "npz").glob("*.npz"))
    if payload is not None:
        cast("Any", np.savez)(payload_path, **payload)
    parquet_path = root / "artifacts.parquet"
    table = pd.read_parquet(parquet_path) if rows is None else rows
    table["payload_sha256"] = common.serialization.file_sha256(payload_path)
    table.to_parquet(parquet_path, index=False)
    marker_path = artifact_contracts.artifact_provenance_path(root)
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["outputs"] = artifact_contracts.artifact_output_manifest(root)
    common.serialization.atomic_write_json(marker_path, marker)


@pytest.mark.parametrize(
    ("victims", "victim_origin", "owner"),
    [
        pytest.param(("teacher_forced_one_step",), 2, None, id="unknown-owner"),
        pytest.param(("rolling_origin",), 1, ("autonomous_full", 0), id="owner-at-another-origin"),
        pytest.param(("autonomous_full", "rolling_origin"), 0, ("teacher_forced_one_step", 0), id="owner-shorter-than-alias"),
    ],
)
def test_load_rejects_chain_storage_without_a_valid_owner(
    tmp_path: Path, victims: tuple[str, ...], victim_origin: int, owner: tuple[str, int] | None
) -> None:
    """Admit a stored chain only from an owner of its case with the same origin that covers its longest horizon."""
    _chains, records = _chain_test_case()
    root = _write_chain_test_artifact(tmp_path, records)
    rows = pd.read_parquet(root / "artifacts.parquet")
    owner_chain = "0" * 24 if owner is None else rows.loc[(rows["mode"] == owner[0]) & (rows["origin_index"] == owner[1]), "chain_id"].iloc[0]
    rows.loc[rows["mode"].isin(victims) & (rows["origin_index"] == victim_origin), "chain_id"] = owner_chain
    _resign_chain_test_artifact(root, rows=rows)
    with pytest.raises(artifact.TransientSequenceArtifactError, match="prediction-chain"):
        artifact.load_transient_sequence_artifact_index(root)


def test_load_rejects_an_old_payload_whose_target_evidence_lacks_the_target_moisture(tmp_path: Path) -> None:
    """A stored index written before the wet-basis target was recorded is refused when opened, never read with a default."""
    _chains, records = _chain_test_case()
    root = _write_chain_test_artifact(tmp_path, records)
    rows = pd.read_parquet(root / "artifacts.parquet")
    rows["target_json"] = [
        json.dumps({name: value for name, value in json.loads(text).items() if name != "target_moisture_wb"}, sort_keys=True)
        for text in rows["target_json"]
    ]
    _resign_chain_test_artifact(root, rows=rows)
    with pytest.raises(artifact.TransientSequenceArtifactError, match=r"missing \['target_moisture_wb'\]"):
        artifact.load_transient_sequence_artifact_index(root)


@pytest.mark.parametrize("column", [False, True])
def test_load_rejects_a_negative_water_column_that_contradicts_the_target_evidence(tmp_path: Path, column: bool) -> None:
    """The table column only repeats the mark of the validated target evidence, so a row in which the two differ is refused."""
    _chains, records = _chain_test_case()
    marked = replace(records[0], target={**records[0].target, "predicted_negative_water": True}).validated()
    root = _write_chain_test_artifact(tmp_path, (marked, *records[1:]))
    rows = pd.read_parquet(root / "artifacts.parquet")
    assert rows["predicted_negative_water"].tolist().count(True) == 1
    rows["predicted_negative_water"] = column
    _resign_chain_test_artifact(root, rows=rows)
    with pytest.raises(artifact.TransientSequenceArtifactError, match="duplicates contradict"):
        artifact.load_transient_sequence_artifact_index(root)


def test_load_rejects_a_stored_chain_longer_than_its_longest_record(tmp_path: Path) -> None:
    """Reject an owner chain carrying an appended state and availability flag."""
    _chains, records = _chain_test_case()
    root = _write_chain_test_artifact(tmp_path, records)
    with np.load(next((root / "npz").glob("*.npz")), allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    states = max((name for name in payload if name.endswith("_predicted_states")), key=lambda name: len(payload[name]))
    available = states.replace("_predicted_states", "_prediction_available")
    payload[states] = np.concatenate((payload[states], payload[states][-1:]))
    payload[available] = np.append(payload[available], True)
    _resign_chain_test_artifact(root, payload=payload)
    index = artifact.load_transient_sequence_artifact_index(root)
    with pytest.raises(artifact.TransientSequenceArtifactError, match="stored chain length"):
        index.records()
    index.close()


def test_records_of_one_stored_chain_share_one_read_only_rebuilt_array(tmp_path: Path) -> None:
    """Rebuild each stored chain once per open case and hand its records read-only views of it."""
    _chains, records = _chain_test_case()
    root = _write_chain_test_artifact(tmp_path, records)
    index = artifact.load_transient_sequence_artifact_index(root)
    loaded = {(record.mode, record.origin_index, record.requested_horizon): record for record in index.records()}
    full = loaded["autonomous_full", 0, "full"].predicted_states
    assert np.shares_memory(full, loaded["rolling_origin", 0, "full"].predicted_states)
    assert np.shares_memory(full, loaded["rolling_origin", 0, 1].predicted_states)
    assert not np.shares_memory(full, loaded["rolling_origin", 1, 2].predicted_states)
    for array in (full, loaded["rolling_origin", 0, 1].reference_states, loaded["rolling_origin", 0, 1].prediction_available):
        with pytest.raises(ValueError, match="read-only"):
            array.fill(array.flat[0])
    index.close()


def test_finite_physical_invalidity_remains_eligible_for_raw_error_metrics() -> None:
    """Separate physical warnings from arithmetic availability."""
    predicted = np.zeros((2, 4, 2, 2), dtype=np.float32)
    predicted[:, 0] = 300.0
    predicted[:, 1] = 0.5
    predicted[:, 2:] = 1.0
    predicted[1, 0, 0, 0] = 2_001.0
    interior = np.pad(predicted, np.asarray(((0, 0), (0, 0), (2, 2), (2, 2))), mode="edge")
    decoded = np.diff(interior, axis=0)
    validity = transient_validity.build_prediction_validity(
        scaled_model_outputs=decoded,
        decoded_physical_increments=decoded,
        reconstructed_states=interior[1:],
        prediction_available=np.ones(1, dtype=bool),
        physical_times=np.asarray([0.0, 1.0]),
        mode="autonomous_full",
        origin_index=0,
    )
    assert validity["status"] == (validity_contract.FINITE_BUT_PHYSICALLY_INVALID)

    static = np.ones((7, *interior.shape[-2:]), dtype=np.float32)
    static[0], static[1] = np.meshgrid(np.arange(interior.shape[-1], dtype=np.float32), np.arange(interior.shape[-2], dtype=np.float32))
    record = SimpleNamespace(
        predicted_states=interior,
        reference_states=np.broadcast_to(interior[0], interior.shape).copy(),
        scalar_conditioning=np.asarray([1.0, 0.5, 0.25], dtype=np.float32),
        static_conditioning=static,
        available_horizon=1,
        prediction_available=np.ones(1, dtype=bool),
    )
    statistics = artifact_generator._record_metric_statistics(cast("Any", record))
    assert statistics["cumulative"]["available"] is True
    assert statistics["cumulative"]["statistics"] is not None


def test_artifact_refuses_an_identity_that_still_records_an_evaluation_stride() -> None:
    """An artifact written with the removed stride field fails the spatial-identity schema instead of being read."""
    record = _cache_test_record(_CASE_ID, mode="autonomous_full")
    spatial = {**record.identity["spatial_representation"], "evaluation_spatial_stride": 1}

    with pytest.raises(artifact.TransientSequenceArtifactError, match="spatial representation fields do not match the schema"):
        replace(record, identity={**record.identity, "spatial_representation": spatial}).validated()


def test_artifact_rejects_reference_prediction_grid_identity_disagreement() -> None:
    """Fail closed when prediction grid evidence diverges from its reference."""
    record = _cache_test_record(_CASE_ID, mode="autonomous_full")
    spatial = dict(record.identity["spatial_representation"])
    spatial["prediction_grid_identity_sha256"] = "f" * 64
    identity = {**record.identity, "spatial_representation": spatial}

    with pytest.raises(artifact.TransientSequenceArtifactError, match="Reference and prediction"):
        replace(record, identity=identity).validated()


def _cache_test_provenance() -> dict[str, Any]:
    """Return the minimum strict provenance required for a cache fixture."""
    return {
        "producer": {"analysis_sha256": "9" * 64},
        "run": {
            "name": "run",
            "best_checkpoint_sha256": "b" * 64,
            "parent_experiment": {
                "kind": "grouped",
                "parent_available": True,
                "parent_label": "transient_parent",
                "parent_identity_sha256": "a" * 64,
                "source_repository": {"commit": None, "dirty": None},
                "child_source_repository": {"commit": None, "dirty": None},
            },
        },
        "dataset": {"name": "transient_dataset", "role": "id", "identity": {"index_digest": "a" * 64}},
        "evaluation": {"config_identity": "d" * 64},
        "spatial_representation": {"inference_contract": "fixture"},
        "runtime": {"device": "cpu", "precision": "float32"},
        "lineage": {"strategy": "rollout"},
        "timing": {"report": {"cases": []}, "component_availability": {}},
    }


def test_streaming_stager_writes_cases_before_marker_and_retains_only_compact_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Persist each case once while keeping private staging incomplete until finalization."""
    root = tmp_path / "streamed"
    observed_hashes: list[Path] = []
    original_sha256 = artifact.common.serialization._stream_sha256  # the one hashing primitive behind every file digest

    def counted_sha256(stream: Any) -> str:
        observed_hashes.append(Path(stream.name))
        return original_sha256(stream)

    monkeypatch.setattr(
        artifact.common.serialization,
        "_stream_sha256",
        counted_sha256,
    )
    stager = artifact.TransientSequenceArtifactStager(
        root,
        dataset_name="transient_dataset",
        dataset_role="id",
    )
    first = (
        _cache_test_record(_CASE_ID, mode="autonomous_full"),
        _cache_test_record(_CASE_ID, mode="teacher_forced_one_step"),
    )
    second = (
        _cache_test_record(_CASE_B, mode="autonomous_full"),
        _cache_test_record(_CASE_B, mode="teacher_forced_one_step"),
    )

    stager.write_case(first)

    marker = artifact_contracts.artifact_provenance_path(root)
    first_payload = root / artifact._case_payload_path(_CASE_ID)
    assert first_payload.is_file()
    assert not marker.exists()
    assert len(stager._rows) == 2
    assert not any(isinstance(value, np.ndarray) for row in stager._rows for value in row.values())

    stager.write_case(second)
    index = stager.finalize(provenance=_cache_test_provenance())

    assert marker.is_file()
    assert index.case_ids == (_CASE_ID, _CASE_B)
    assert sorted(path.name for path in (root / "npz").glob("*.npz")) == [f"{_CASE_ID}.npz", f"{_CASE_B}.npz"]
    assert observed_hashes.count(first_payload) == 1
    assert len([path for path in observed_hashes if path.suffix == ".npz"]) == 2
    assert len([path for path in observed_hashes if path.suffix == ".parquet"]) == 1
    for payload in (root / "npz").glob("*.npz"):
        with zipfile.ZipFile(payload) as archive:
            assert {entry.compress_type for entry in archive.infolist()} == {zipfile.ZIP_STORED}


def test_stager_rejects_a_case_id_that_is_not_a_package_case_id(tmp_path: Path) -> None:
    """Refuse to name a case bundle after anything but a strict package case ID."""
    root = tmp_path / "artifact"
    stager = artifact.TransientSequenceArtifactStager(root, dataset_name="transient_dataset", dataset_role="id")

    with pytest.raises(artifact.TransientSequenceArtifactError, match="package case ID"):
        stager.write_case((_cache_test_record("not-a-package-case", mode="autonomous_full"),))
    assert not any((root / "npz").iterdir())


def test_load_rejects_a_case_bundle_named_by_another_case(tmp_path: Path) -> None:
    """Admit a case bundle only under the package case ID its summary rows declare."""
    _chains, records = _chain_test_case()
    root = _write_chain_test_artifact(tmp_path, records)
    original = root / "npz" / f"{_CASE_ID}.npz"
    renamed = original.rename(original.with_name(f"{_CASE_B}.npz"))
    rows = pd.read_parquet(root / "artifacts.parquet")
    rows["payload_path"] = f"npz/{renamed.name}"
    _resign_chain_test_artifact(root, rows=rows)

    with pytest.raises(artifact.TransientSequenceArtifactError, match="contradicts its exact case identity"):
        artifact.load_transient_sequence_artifact_index(root)


def _write_kept_case(
    stager: artifact.TransientSequenceArtifactStager,
    case_id: str,
    records: tuple[artifact.TransientSequenceRecord, ...] | None = None,
    **evidence: Any,
) -> None:
    """Persist one 1 h case, the compact one by default, with the unavailable horizons it owes and resume evidence naming its records' identity."""
    if records is None:
        records = (_cache_test_record(case_id, mode="autonomous_full"), _cache_test_record(case_id, mode="teacher_forced_one_step"))
    _slots, owed = artifact.case_inventory(
        case_id=case_id, dataset_role="id", evaluation_step=records[0].identity["evaluation_step"], trajectory_length=2, last_regular_time_h=1.0
    )
    stager.write_case(records, unavailable_horizons=owed, resume_evidence={"identity": records[0].identity, **evidence})


def test_resumable_stager_restores_completed_case_from_strict_manifest(tmp_path: Path) -> None:
    """Reuse a completed case after an interrupted stage without rewriting its bundle."""
    root = tmp_path / "resumable"
    identity = {"run": "run-a", "role": "id", "config": "a" * 64, "evaluation_step": _STEP.as_dict()}
    second = (
        _cache_test_record(_CASE_B, mode="autonomous_full"),
        _cache_test_record(_CASE_B, mode="teacher_forced_one_step"),
    )
    initial = artifact.TransientSequenceArtifactStager(
        root,
        dataset_name="transient_dataset",
        dataset_role="id",
        resume_identity=identity,
    )
    _write_kept_case(initial, _CASE_ID, timing={"forward_calls": 4})
    first_payload = root / artifact._case_payload_path(_CASE_ID)
    first_digest = artifact.common.serialization.file_sha256(first_payload)
    interrupted_payload = root / "npz" / ".interrupted.partial.npz"
    interrupted_payload.write_bytes(b"incomplete")

    resumed = artifact.TransientSequenceArtifactStager(
        root,
        dataset_name="transient_dataset",
        dataset_role="id",
        resume_identity=identity,
    )
    assert resumed.completed_case_ids == {_CASE_ID}
    assert cast("Mapping[str, Any]", resumed.completed_case_evidence(_CASE_ID))["timing"] == {"forward_calls": 4}
    assert artifact.common.serialization.file_sha256(first_payload) == first_digest
    assert not interrupted_payload.exists()
    resumed.write_case(second)
    resumed.finalize(provenance=_cache_test_provenance())

    assert artifact_contracts.artifact_provenance_path(root).is_file()
    assert not (root / artifact.TransientSequenceArtifactStager._RESUME_DESCRIPTOR).exists()
    assert not (root / artifact.TransientSequenceArtifactStager._CASE_MANIFEST_DIRECTORY).exists()


def test_a_resumed_stage_refuses_a_kept_case_evaluated_at_another_step(tmp_path: Path) -> None:
    """A finished 1 h case whose manifest and bundle sit in a 0.25 h stage is refused before reuse, naming the rebuild; at 1 h it is reused."""
    records = (_cache_test_record(_CASE_ID, mode="autonomous_full"), _cache_test_record(_CASE_ID, mode="teacher_forced_one_step"))
    _available, unavailable = artifact.rolling_inventory(
        case_id=_CASE_ID, dataset_role="id", evaluation_step=records[0].identity["evaluation_step"], trajectory_length=2, last_regular_time_h=1.0
    )
    stages = {step: tmp_path / f"stage-{step}" for step in (1.0, 0.25)}

    def open_stage(step: float) -> artifact.TransientSequenceArtifactStager:
        identity = {"evaluation_step": artifact_plan.EvaluationStep(step, "trained_step").as_dict()}
        return artifact.TransientSequenceArtifactStager(stages[step], dataset_name="transient_dataset", dataset_role="id", resume_identity=identity)

    open_stage(1.0).write_case(records, unavailable_horizons=unavailable, resume_evidence={"identity": records[0].identity})
    open_stage(0.25)
    manifest = next((stages[1.0] / artifact.TransientSequenceArtifactStager._CASE_MANIFEST_DIRECTORY).glob("case-*.json"))
    for kept in (artifact._case_payload_path(_CASE_ID), manifest.relative_to(stages[1.0])):
        shutil.copy2(stages[1.0] / kept, stages[0.25] / kept)

    assert open_stage(1.0).completed_case_ids == {_CASE_ID}
    with pytest.raises(artifact.TransientSequenceArtifactError, match=r"evaluated step.*--rebuild"):
        open_stage(0.25)


@pytest.mark.parametrize("water", [pytest.param(-100.0, id="lost-mark"), pytest.param(50.0, id="invented-mark")])
def test_a_kept_case_whose_two_copies_of_the_negative_water_mark_contradict_its_states_is_refused(tmp_path: Path, water: float) -> None:
    """
    The column and the target evidence repeat one mark, so only the stored states can contradict it.

    From 100 kg/m³ over 400 kg/m³ dry density, above the 5 % target, -100 kg/m³ crosses it through negative water and 50 kg/m³ stays above.
    """
    reference = np.full((2, len(artifact.STATE_ORDER), 2, 2), 100.0, dtype=np.float32)
    chain = np.full_like(reference[1:], water)
    records = (
        _chain_test_record("autonomous_full", origin_index=0, horizon=1, reference=reference, chain=chain, requested="full"),
        _chain_test_record("teacher_forced_one_step", origin_index=0, horizon=1, reference=reference, chain=chain),
    )

    def open_stage(mark: bool) -> artifact.TransientSequenceArtifactStager:
        identity = {"evaluation_step": _STEP.as_dict()}
        return artifact.TransientSequenceArtifactStager(
            tmp_path / str(mark), dataset_name="transient_dataset", dataset_role="id", resume_identity=identity
        )

    truth = water < 0.0
    for mark in (truth, not truth):
        marked = tuple(replace(record, target={**record.target, "predicted_negative_water": mark}) for record in records)
        _write_kept_case(open_stage(mark), _CASE_ID, marked)
    assert open_stage(truth).completed_case_ids == {_CASE_ID}
    with pytest.raises(artifact.TransientSequenceArtifactError, match=r"payload semantics conflict.*--rebuild") as refused:
        open_stage(not truth)
    assert "negative-water mark" in str(refused.value.__cause__)


def test_resumable_stager_rejects_self_digested_semantic_payload_tamper(
    tmp_path: Path,
) -> None:
    """Rebind resumed manifest claims to the raw arrays before reuse."""
    root = tmp_path / "tampered-resume"
    identity = {"run": "run-a", "role": "id", "config": "a" * 64}
    records = (
        _cache_test_record(_CASE_ID, mode="autonomous_full"),
        _cache_test_record(_CASE_ID, mode="teacher_forced_one_step"),
    )
    initial = artifact.TransientSequenceArtifactStager(
        root,
        dataset_name="transient_dataset",
        dataset_role="id",
        resume_identity=identity,
    )
    initial.write_case(records, resume_evidence={"case": _CASE_ID})
    payload_path = root / artifact._case_payload_path(_CASE_ID)
    with np.load(payload_path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    states_name = next(name for name in payload if name.endswith("_predicted_states"))
    payload[states_name] = payload[states_name].copy()
    payload[states_name][0, 0, 0, 0] = np.nan
    np.savez(payload_path, **payload)
    digest = common.serialization.file_sha256(payload_path)
    manifest_path = next((root / artifact.TransientSequenceArtifactStager._CASE_MANIFEST_DIRECTORY).glob("case-*.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["payload"]["sha256"] = digest
    for row in manifest["rows"]:
        row["payload_sha256"] = digest
    common.serialization.atomic_write_json(manifest_path, manifest)

    with pytest.raises(
        artifact.TransientSequenceArtifactError,
        match=r"payload semantics conflict.*--rebuild",
    ):
        artifact.TransientSequenceArtifactStager(
            root,
            dataset_name="transient_dataset",
            dataset_role="id",
            resume_identity=identity,
        )


def _component_evidence(timing: dict[str, Any], prediction_validity: dict[str, Any]) -> dict[str, Any]:
    """Return one case's component evidence with exactly the fields the generator writes."""
    return {
        "dataset_materialization_seconds": 0.005,
        "generation": {},
        "timing_case": timing,
        "prediction_validity": prediction_validity,
        "model_clock": "time.perf_counter",
        "wall_clock": "time.perf_counter",
        "diagnostic_benchmark": {},
        "airflow_model": {"available": False, "reason": "compatible_airflow_model_not_selected"},
        "drying_model": {"available": True, "source": "bounded_public_transient_full_rollout_benchmark"},
        "surrogate_pipeline": {"available": False, "reason": "complete_airflow_to_drying_pipeline_not_selected"},
    }


def _resume_evidence_with_timing(timing: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return JSON round-tripped resume evidence carrying one timing case, and its prediction validity."""
    case_id = _CASE_ID
    record = _cache_test_record(case_id, mode="autonomous_full")
    prediction_validity = transient_validity.aggregate_case_prediction_validity(
        case_id=case_id,
        records=(record.prediction_validity,),
    )
    identity = {**record.identity, "simulation_identity": {"package_case_id": case_id}}
    evidence = json.loads(
        json.dumps(
            {
                "schema_kind": artifact_generator._RESUME_EVIDENCE_SCHEMA_KIND,
                "case_id": case_id,
                "material_family": "lentil",
                "identity": identity,
                "spatial_identity": identity["spatial_representation"],
                "component_availability": _component_evidence(timing, prediction_validity),
                "timing_case": timing,
                "prediction_validity_records": [record.prediction_validity],
                "spatial_compatibility": {
                    "architecture": {"decision": "SUPPORTED_EXACTLY"},
                    "scaling": {"decision": "SUPPORTED_EXACTLY"},
                },
                "progress": {"rollout_steps": 1},
            }
        )
    )
    return evidence, prediction_validity


_B_ONLY_PIPELINE_REASONS = {
    "airflow_no_model_seconds": "compatible_airflow_model_not_selected",
    "surrogate_pipeline_end_to_end_seconds": "complete_airflow_to_drying_pipeline_not_selected",
}


def _resumable_timing_case() -> dict[str, Any]:
    """Return the JSON-safe form of one valid timing case of a B-only build."""
    timing_case = artifact_generator.transient_timing.TransientTimingCase(
        case_id=_CASE_ID,
        repetitions={"drying_no_rollout_model_seconds": (0.25,)},
        device="cpu",
        precision="float32",
        pt_payload_identity="a" * 64,
        warmup_passes=1,
        solver_hostname="solver-node",
        solver_requested_cores=8,
        unavailable_reasons=_B_ONLY_PIPELINE_REASONS,
    )
    return artifact_generator.asdict(timing_case)


def test_resumed_case_evidence_restores_json_timing_collections() -> None:
    """Restore tuple-valued timing evidence after its durable JSON round trip."""
    evidence, prediction_validity = _resume_evidence_with_timing(_resumable_timing_case())

    restored = artifact_generator._restore_resumed_case_evidence(
        evidence,
        case_id=_CASE_ID,
        expected_material="lentil",
        dataset_role="id",
    )

    assert restored.timing_case.repetitions == {"drying_no_rollout_model_seconds": (0.25,)}
    assert restored.prediction_validity == prediction_validity


def test_resumed_case_evidence_rejects_a_missing_payload_identity() -> None:
    """Reject resume evidence whose timing case lacks the PT payload identity instead of coercing it to text."""
    timing = {**_resumable_timing_case(), "pt_payload_identity": None}
    evidence, _ = _resume_evidence_with_timing(timing)

    with pytest.raises(TypeError, match="text fields"):
        artifact_generator._restore_resumed_case_evidence(
            evidence,
            case_id=_CASE_ID,
            expected_material="lentil",
            dataset_role="id",
        )


@pytest.mark.parametrize(
    ("identity_update", "message"),
    [({"dataset_backend": "canonical_hdf5"}, "Sequence identity fields mismatch"), ({"pt_payload_identity": "b" * 64}, "contradicts its timing")],
    ids=["identity-contract", "timing-binding"],
)
def test_resumed_case_evidence_requires_a_sequence_identity_bound_to_its_timing(identity_update: dict[str, Any], message: str) -> None:
    """Reject resume evidence whose identity breaks the sequence contract or names another PT payload than its timing."""
    evidence, _ = _resume_evidence_with_timing(_resumable_timing_case())
    evidence["identity"].update(identity_update)

    with pytest.raises(ValueError, match=message):
        artifact_generator._restore_resumed_case_evidence(
            evidence,
            case_id=_CASE_ID,
            expected_material="lentil",
            dataset_role="id",
        )


def test_resumed_case_evidence_requires_the_producers_component_fields() -> None:
    """Reject resume evidence whose component block lacks a field the generator writes, exactly as role admission does."""
    evidence, _ = _resume_evidence_with_timing(_resumable_timing_case())
    del evidence["component_availability"]["model_clock"]

    with pytest.raises(ValueError, match="lacks the producer's fields"):
        artifact_generator._restore_resumed_case_evidence(
            evidence,
            case_id=_CASE_ID,
            expected_material="lentil",
            dataset_role="id",
        )


def _role_timing_block() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return one case's persisted timing block (report plus component evidence) as a B-only build writes it, and its validity."""
    timing_case = artifact_generator.transient_timing.TransientTimingCase(
        case_id=_CASE_ID,
        repetitions={"drying_no_rollout_model_seconds": (0.25,)},
        device="cpu",
        precision="float32",
        pt_payload_identity="a" * 64,
        warmup_passes=1,
        solver_hostname="solver-node",
        solver_requested_cores=8,
        unavailable_reasons=_B_ONLY_PIPELINE_REASONS,
    )
    validity = {"status": "VALID"}
    report = artifact_generator.transient_timing.build_transient_timing_report((timing_case,))
    block = {
        "report": artifact_generator.asdict(report),
        "component_availability": {_CASE_ID: _component_evidence(artifact_generator.asdict(timing_case), validity)},
    }
    return json.loads(json.dumps(block)), validity


def _admit_role_timing(block: dict[str, Any], validity: dict[str, Any], *, record_payload_identity: str = "a" * 64) -> None:
    """Run the one role timing admission over a one-case B-only role whose sequence records name the given PT payload identity."""
    artifact_generator._validate_role_timing_evidence(
        block,
        expected_cases={_CASE_ID},
        pt_identities={_CASE_ID: {record_payload_identity}},
        expected_validity={_CASE_ID: validity},
        pipeline_cases=None,
    )


def test_role_timing_admission_accepts_the_generators_complete_block() -> None:
    """The generator's own per-case component block and report pass the one role timing admission."""
    _admit_role_timing(*_role_timing_block())


@pytest.mark.parametrize(
    ("break_block", "record_payload_identity", "message"),
    [
        (
            lambda block: block["component_availability"].update({_CASE_ID: {"prediction_validity": {"status": "VALID"}}}),
            "a" * 64,
            "lacks the producer's",
        ),
        (lambda block: block["component_availability"][_CASE_ID].update(dataset_materialization_seconds=-1.0), "a" * 64, "finite non-negative"),
        (lambda _block: None, "b" * 64, "contradicts its timing evidence"),
        (
            lambda block: block["component_availability"][_CASE_ID]["timing_case"].update(pt_payload_identity="b" * 64),
            "a" * 64,
            "contradicts its timing",
        ),
        (
            lambda block: block["component_availability"][_CASE_ID]["prediction_validity"].update(status="NONFINITE"),
            "a" * 64,
            "contradicts its timing",
        ),
        (lambda block: block["component_availability"].update({"other-case": {}}), "a" * 64, "exact case membership"),
    ],
    ids=("partial-component", "negative-duration", "foreign-record-payload", "foreign-component-timing", "foreign-validity", "foreign-membership"),
)
def test_role_timing_admission_binds_report_components_and_sequence_records(
    break_block: Any,
    record_payload_identity: str,
    message: str,
) -> None:
    """Refuse a block whose components lack producer fields or whose report, components and sequence records disagree on identity."""
    block, validity = _role_timing_block()
    break_block(block)

    with pytest.raises(ValueError, match=message):
        _admit_role_timing(block, validity, record_payload_identity=record_payload_identity)


def test_resumable_stager_rejects_symbolic_staging_root(tmp_path: Path) -> None:
    """Refuse resume writes through symbolic staging-root indirection."""
    target = tmp_path / "target"
    target.mkdir()
    symbolic = tmp_path / "resume-link"
    symbolic.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="must not be symbolic"):
        artifact.TransientSequenceArtifactStager(
            symbolic,
            dataset_name="transient_dataset",
            dataset_role="id",
            resume_identity={"run": "run-a"},
        )


def _generate_one_case_role(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cpu_model: str | None = "Test CPU",
    device_type: str = "cpu",
    bounded: bool = False,
    airflow: artifact_generator.AirflowRequest | None = None,
) -> Any:
    """Run the generator for the one-case ID role into ``tmp_path / "stage"`` on the CPU ``cpu_model``, past run admission and grid resolution.

    A ``cuda`` device records one GPU model; ``bounded`` passes the role as the saved role, as a bounded (scoped) build does;
    ``airflow`` requests condition C.
    """
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset"},),
        case_ids_by_source=((_CASE_ID,),),
        membership_digests=("a" * 64,),
        evaluation_step=_STEP,
    )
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
        saved_role=role if bounded else None,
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
    case_id = _CASE_ID
    identity = {
        "case_id": case_id,
        "material_family": "lentil",
        "simulation_identity": {"package_case_id": case_id},
        "dataset_role": "id",
        "spatial_representation": {"grid": "exact"},
    }
    resumed = artifact_generator._ResumedCaseEvidence(
        identity=identity,
        spatial_identity={"grid": "exact"},
        component_availability={},
        timing_case=cast("Any", object()),
        prediction_validity={"status": "VALID"},
        spatial_compatibility={"architecture": {"decision": "SUPPORTED_EXACTLY"}, "scaling": {"decision": "SUPPORTED_EXACTLY"}},
        material="lentil",
        rollout_steps=2,
    )
    finalized: list[dict[str, Any]] = []
    resume_identities: list[dict[str, Any]] = []

    class Stager:
        completed_case_ids = frozenset({case_id})

        def __init__(self, *_args: Any, resume_identity: Mapping[str, Any], **_kwargs: Any) -> None:
            resume_identities.append(dict(resume_identity))

        def completed_case_evidence(self, value: str) -> dict[str, Any]:
            assert value == case_id
            return {"stored": True}

        def finalize(self, *, provenance: dict[str, Any]) -> object:
            finalized.append(provenance)
            return object()

    monkeypatch.setattr(artifact_generator.sequence_artifact, "TransientSequenceArtifactStager", Stager)
    monkeypatch.setattr(artifact_generator, "_restore_resumed_case_evidence", lambda *_args, **_kwargs: resumed)
    monkeypatch.setattr(artifact_generator.transient_timing, "build_transient_timing_report", lambda _cases: {"report": "restored"})
    monkeypatch.setattr(artifact_generator, "asdict", lambda value: cast("dict[str, Any]", value))
    monkeypatch.setattr(
        artifact_generator,
        "_role_prediction_validity_evidence",
        lambda *_args, **_kwargs: {"status_counts": {"VALID": 1, "FINITE_BUT_PHYSICALLY_INVALID": 0, "NONFINITE": 0}},
    )
    monkeypatch.setattr(artifact_generator, "_role_spatial_representation_evidence", lambda **_kwargs: {"grid": "restored"})
    monkeypatch.setattr(
        artifact_generator,
        "_role_provenance",
        lambda **_kwargs: {"run": {}, "dataset": {}, "evaluation": {}, "spatial_representation": {"grid": "restored"}, "runtime": {}, "lineage": {}},
    )
    for name in ("build_transient_inference_context",):
        monkeypatch.setattr(
            artifact_generator.learning.inference.transient,
            name,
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
    return resume_identities[0]


def test_all_completed_generator_resume_skips_runtime_owners(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finalize exact staged cases without reopening any inference-time owner."""
    _run_all_completed_resume(tmp_path, monkeypatch)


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
    """A C stage resumes only with the same airflow run, also from a renamed folder; a B-only stage differs only by that key."""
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
    """Return JSON-safe C evidence of one case: paired with the statistics of its B record, or excluded."""
    if status == "excluded":
        return artifact_generator._excluded_pipeline_case("c_rollout_incomplete", dict.fromkeys(("u", "v", "p"), 0.5))
    record = _pipeline_b_record()
    reference = record.reference_states[1:]
    statistics = {
        name: artifact_generator._scope_statistics("cumulative", reference + offset, reference + base, record=record)
        for name, offset, base in (("c_vs_a", 0.2, 0.0), ("c_vs_b", 0.2, 0.1), ("b_vs_a", 0.1, 0.0))
    }
    return json.loads(
        json.dumps({"status": "paired", "reason": None, "airflow_relative_l2": {"u": 0.1, "v": 0.2, "p": 0.3}, "statistics": statistics})
    )


def _c_resume_evidence(run: artifact_generator._PipelineCaseRun) -> dict[str, Any]:
    """Return JSON round-tripped resume evidence of one C case with the generator's timing and component clocks, without its C evidence."""
    evidence, _validity = _resume_evidence_with_timing(artifact_generator.asdict(_pipeline_timing_case(run)))
    evidence["component_availability"].update(json.loads(json.dumps(artifact_generator._pipeline_components(run))))
    return evidence


def test_resumed_c_evidence_keeps_an_exclusion_and_is_required_by_a_c_build() -> None:
    """A kept case restores its C exclusion unchanged; under C, kept evidence without C evidence is refused."""
    evidence = _c_resume_evidence(_pipeline_case_run("excluded"))
    excluded = _pipeline_case_evidence("excluded")

    with pytest.raises(ValueError, match="resume evidence is incompatible"):
        artifact_generator._restore_resumed_case_evidence(evidence, case_id=_CASE_ID, expected_material="lentil", dataset_role="id", pipeline=True)
    restored = artifact_generator._restore_resumed_case_evidence(
        {**evidence, "pipeline_case": excluded}, case_id=_CASE_ID, expected_material="lentil", dataset_role="id", pipeline=True
    )

    assert restored.pipeline_case == excluded


@pytest.mark.parametrize("tamper", ["excluded_with_clocks", "composed_off_by_one_ulp"])
def test_resumed_pipeline_clocks_are_recomputed_from_their_components_under_the_c_status(tamper: str) -> None:
    """Two agreeing timing copies are not enough: the airflow and pipeline lines follow the case's C status and its component clocks."""
    evidence = _c_resume_evidence(_pipeline_case_run("paired"))
    evidence["pipeline_case"] = _pipeline_case_evidence("excluded" if tamper == "excluded_with_clocks" else "paired")

    def restore() -> None:
        artifact_generator._restore_resumed_case_evidence(evidence, case_id=_CASE_ID, expected_material="lentil", dataset_role="id", pipeline=True)

    if tamper == "composed_off_by_one_ulp":
        restore()  # the generator's own evidence of a paired case
        for timing in (evidence["timing_case"], evidence["component_availability"]["timing_case"]):
            line = timing["repetitions"]["surrogate_pipeline_end_to_end_seconds"]
            line[0] = float(np.nextafter(line[0], np.inf))

    with pytest.raises(ValueError, match="contradicts its component evidence or C status"):
        restore()


@pytest.mark.parametrize(
    ("tamper", "refusal"),
    [
        ("negative_c_wall_offset_by_the_forward", r"surrogate_pipeline\.c_warmed_prepared_rollout_wall_seconds must be 3 finite non-negative"),
        ("airflow_marked_unavailable", "airflow_model must be available with exactly the producer's fields"),
    ],
    ids=["negative-c-wall-offset-by-the-forward", "airflow-marked-unavailable"],
)
def test_paired_pipeline_clocks_compose_only_valid_available_components(tamper: str, refusal: str) -> None:
    """
    A paired case composes its lines only from two components available as the producer writes them, every clock finite and non-negative.

    A negative C wall offset by a larger steady forward, or an airflow component marked unavailable that keeps its clocks,
    leaves every composed line and both timing copies in agreement; both are refused, naming the case and the field.
    """
    evidence = _c_resume_evidence(_pipeline_case_run("paired"))
    evidence["pipeline_case"] = _pipeline_case_evidence("paired")
    components = evidence["component_availability"]
    if tamper == "negative_c_wall_offset_by_the_forward":
        components["airflow_model"]["warmed_model_seconds"][0] += 3.0
        components["surrogate_pipeline"]["c_warmed_prepared_rollout_wall_seconds"][0] -= 3.0
        for timing in (evidence["timing_case"], components["timing_case"]):
            timing["repetitions"]["airflow_no_model_seconds"][0] += 3.0
    else:
        components["airflow_model"]["available"] = False

    with pytest.raises(ValueError, match=rf"Transient case '{_CASE_ID}' {refusal}"):
        artifact_generator._restore_resumed_case_evidence(evidence, case_id=_CASE_ID, expected_material="lentil", dataset_role="id", pipeline=True)


def _pipeline_record(cases: Mapping[str, Any], airflow_run: Mapping[str, Any] = _AIRFLOW_IDENTITY) -> dict[str, Any]:
    """Return the producer's C record of lentil cases, with unit Train scales."""
    return artifact_generator._pipeline_analysis(airflow_run, cases, materials=dict.fromkeys(cases, "lentil"), normalizer_state={})


def _pipeline_role(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], list[Any]]:
    """Return the C record of a two-case lentil role (one paired, one excluded) and the saved autonomous B records it is bound to."""
    monkeypatch.setattr(artifact_generator.datasets.preprocessing.normalization.TrainScaling, "from_state_dict", lambda _state: object())
    monkeypatch.setattr(artifact_generator.contracts, "output_scales", lambda _scaling, **_kwargs: dict.fromkeys(artifact.STATE_ORDER, 1.0))
    cases = {_CASE_ID: _pipeline_case_evidence("paired"), _CASE_B: _pipeline_case_evidence("excluded")}
    saved_b = {"cumulative": {"available": True, "statistics": cases[_CASE_ID]["statistics"]["b_vs_a"]}}
    records = [
        SimpleNamespace(case_id=case_id, mode="autonomous_full", identity={"material_family": "lentil"}, metric_statistics=saved_b)
        for case_id in cases
    ]
    return _pipeline_record(cases), records


@pytest.mark.parametrize(
    "tamper", ["b_only_with_c_content", "partial_airflow_identity", "incomplete_saved_b", "b_vs_a_not_the_saved_b", "c_sample_count"]
)
def test_pipeline_admission_binds_c_evidence_to_the_saved_b_records(monkeypatch: pytest.MonkeyPatch, tamper: str) -> None:
    """A record without an airflow run is exactly the B-only one; a C record binds every paired case to its complete saved B record.

    It needs the full run identity, B/A equal to that B's statistics and C/A, C/B of that B's sample counts, even when the aggregates agree.
    """
    record, records = _pipeline_role(monkeypatch)
    cases = record["cases"]
    paired = cases[_CASE_ID]["statistics"]
    if tamper == "b_only_with_c_content":
        record = {name: value for name, value in record.items() if name != "airflow_run"}
    elif tamper == "partial_airflow_identity":
        record = _pipeline_record(cases, {"name": "steady-run"})
    elif tamper == "incomplete_saved_b":
        records[0].metric_statistics = {"cumulative": {"available": False, "statistics": None}}
    elif tamper == "b_vs_a_not_the_saved_b":
        paired["b_vs_a"] = paired["c_vs_b"]
        record = _pipeline_record(cases)
    else:
        paired["c_vs_a"]["w_gr_count"] += 1
        record = _pipeline_record(cases)

    with pytest.raises(ValueError, match=r"exactly the B-only record|run identity|saved complete autonomous B record"):
        artifact_generator._validate_pipeline_record(record, records=records, expected_cases=set(cases), completed={"normalizer_state": {}})


def test_pipeline_record_reduces_only_paired_cases_and_its_validator_recomputes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """B/A, C/A, C/B and the upstream airflow error cover the paired case only; a tampered value or a B-only record is told apart."""
    record, records = _pipeline_role(monkeypatch)
    metrics = record["metrics"][artifact_generator.transient_metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE]

    assert record["c_available"] is True
    assert record["support"] == {"case_count": 2, "paired_case_count": 1, "excluded_case_count": 1}
    assert record["upstream_airflow_relative_l2"] == {"u": 0.1, "v": 0.2, "p": 0.3}
    assert record["upstream_airflow_error"] == pytest.approx(0.2)
    assert metrics["complete_pipeline_error"] > metrics["drying_surrogate_error"] > 0
    assert metrics["airflow_substitution_discrepancy"] > 0
    validate = artifact_generator._validate_pipeline_record
    validate(record, records=records, expected_cases={_CASE_ID, "lentil__case_0002__000000000002"}, completed={"normalizer_state": {}})
    validate(artifact_generator._b_only_pipeline_analysis(), records=records, expected_cases=set(), completed={})

    tampered = json.loads(json.dumps(record))
    tampered["metrics"][artifact_generator.transient_metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE]["complete_pipeline_error"] = 0.0
    with pytest.raises(ValueError, match="contradicts its recomputation"):
        validate(tampered, records=records, expected_cases={_CASE_ID, "lentil__case_0002__000000000002"}, completed={"normalizer_state": {}})


@pytest.mark.parametrize("outcome", ["paired", "c_rollout_incomplete", "airflow_prediction_refused", "foreign_comsol_airflow"])
def test_condition_c_rolls_out_on_the_predicted_airflow_and_pairs_only_complete_rollouts(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    """C runs on the predicted airflow, never COMSOL's; a refused or incomplete C excludes the case, a foreign COMSOL airflow refuses.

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

    def predict(*_args: Any, **_kwargs: Any) -> Any:
        if outcome == "airflow_prediction_refused":
            msg = "nonfinite airflow"
            raise ValueError(msg)
        relative = {"u": 0.1, "v": 0.2, "p": 0.3}
        return SimpleNamespace(
            prediction=predicted, reference=reference, fields=("u", "v", "p"), relative_l2=relative, cold_model_seconds=0.0, warmed_model_seconds=()
        )

    def prepare(*_args: Any, **kwargs: Any) -> str:
        prepared.append(kwargs)
        return "prepared"

    available = np.ones(1, dtype=bool) if outcome == "paired" else np.zeros(1, dtype=bool)
    full = SimpleNamespace(
        predicted=b_full.predicted_states + 0.1, prediction_available=available, timing=SimpleNamespace(model_calls=1, model_seconds=0.0)
    )
    benchmark = SimpleNamespace(model_calls_per_repetition=1, warmup_passes=1, repetitions=3, cold_model_seconds=0.0, warmed_model_seconds=())
    monkeypatch.setattr(artifact_generator.learning.inference.airflow, "predict_admitted_airflow", predict)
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
    if outcome == "airflow_prediction_refused":
        assert prepared == []
        return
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
    "pea__case_0004__000000000004",
)
_WIRING_REFUSAL = "non-finite airflow"
_WIRING_COMPLETION = {
    "physical_duration_hours": 3.5,
    "time_to_target_hours": 3.25,
    "target_reached": True,
    "right_censored": False,
    "stop_offset_hours": 0.25,
    "wet_fraction_series": {"time_hours": np.asarray([0.0, 1.0, 2.0, 3.0, 3.5]), "f_wet_dm": np.asarray([0.9, 0.8, 0.7, 0.6, 0.4])},
    "final_wet_fraction": 0.4,
    "target_wet_fraction_limit": 0.5,
    "physical_duration_availability": "available",
    "target_wet_fraction_limit_availability": "available",
}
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


def _wiring_case(
    case_id: str, step: artifact_plan.EvaluationStep = _STEP, *, dataset_role: artifact.DatasetRole = "id"
) -> rollout.TransientEvaluationCase:
    """Return one case stored hourly to 3 h (three 1 h transitions) whose COMSOL u, v and p differ by channel and by case, at ``step``."""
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
    stored = datasets.contracts.transient.StoredTransientCase(
        package_case_id=case_id,
        states=np.ascontiguousarray(states),
        state_time=np.arange(4, dtype=np.float64),
        stored_interval_h=1.0,
        static=static,
        scalars=np.asarray([1.0, 0.5, 0.25, 1.0, 0.01, 1.0, 0.2, 1000.0], dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.asarray([0.0, 3.5]), np.asarray([[300.0, 0.01], [320.0, 0.02]])),
        exact_stop_time=3.5,
        exact_stop_state=np.ascontiguousarray(states[-1]),
    )
    metadata = {"dataset_materialization_seconds": 0.001}
    return rollout.assemble_transient_evaluation_case(
        stored, time_step_h=step.time_step_h, step_mode=step.step_mode, dataset_role=dataset_role, metadata=metadata
    )


def _wiring_increment(request: inference.TransientPreparedRequest) -> torch.Tensor:
    """Return the fake drying model's increment per transition, driven by the request's u and v so that B and C differ."""
    u, v = request.static[0, 2], request.static[0, 3]
    return torch.stack((1.0 + u, torch.zeros_like(u), -0.5 - v, torch.full_like(u, -0.25)))


def _wiring_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """
    Stub the run, Dataset, Source and model owners of a four-case role (three lentil, one pea) and of one steady run.

    The generator, rollouts, metrics, timing, staging, admission and publication run unchanged. The fake drying model
    logs the u, v, p each rollout receives; the fake airflow admission logs the cases it admits; the fake steady model
    predicts each case's COMSOL u, v, p with a per-channel bias and refuses the first case.
    """
    root = tmp_path.resolve()
    run_dir = root / "run"
    run_dir.mkdir()
    common.paths.resolve_run_config_path(run_dir).write_text(json.dumps({"run": {"name": "wiring-run"}}), encoding="utf-8")
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"index_digest": "a" * 64},),
        case_ids_by_source=(_WIRING_CASES,),
        membership_digests=("b" * 64,),
        evaluation_step=_STEP,
    )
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
        airflows=[],
        picks=[],
        interrupt=False,
    )

    def teacher_forced(
        _context: Any, request: inference.TransientPreparedRequest, *, reference_states: torch.Tensor, capture: Any = ()
    ) -> inference.TransientTeacherForcedResult:
        next_states = reference_states + _wiring_increment(request)
        return inference.TransientTeacherForcedResult(
            next_states=next_states,
            scaled_deltas=torch.zeros_like(reference_states),
            decoded_deltas=next_states - reference_states,
            step_seconds=(0.01,) * request.length,
            timing=inference.TransientTiming(0.01 * request.length, "cpu", "float32", "one_step", request.length, 1.0, "trained_step"),
            captured_hidden=dict.fromkeys(capture),
        )

    def rollout_diagnostic(
        _context: Any, request: inference.TransientPreparedRequest, *, initial_hidden: object | None = None
    ) -> inference.TransientRolloutResult:
        assert initial_hidden is None
        harness.airflows.append(request.static[0, 2:5].clone())
        length = request.length
        states = request.state[:, None] + torch.arange(1, length + 1, dtype=torch.float32)[None, :, None, None, None] * _wiring_increment(request)
        sources_of_steps = torch.cat((request.state[:, None], states[:, :-1]), dim=1)
        return inference.TransientRolloutResult(
            states=states,
            scaled_deltas=torch.zeros_like(states),
            timing=inference.TransientTiming(0.02 * length, "cpu", "float32", "autonomous_rollout", length, 1.0, "trained_step"),
            decoded_deltas=states - sources_of_steps,
            prediction_available=torch.ones((1, length), dtype=torch.bool),
        )

    def admit(_steady: Any, *, picks: list[dict[str, str]], **_kwargs: Any) -> list[Any]:
        admitted = [next(case_id for case_id, source in sources.items() if source["case_id"] == pick["case_id"]) for pick in picks]
        harness.picks.append(admitted)
        return [SimpleNamespace(package_case_id=case_id, source_identity=dict(sources[case_id])) for case_id in admitted]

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
        return spec.package_case_id, {}, None, _wiring_case(spec.package_case_id, spec.evaluation_step, dataset_role=dataset_role), "e" * 64

    def plan_at(_completed: Any, *, time_step_h: float | None = None, **_kwargs: Any) -> artifact_plan.ArtifactPlan:
        step = _STEP if time_step_h is None else artifact_plan.evaluation_step(completed, time_step_h)
        id_role = replace(role, evaluation_step=step)
        validation = replace(id_role, split="validation", dataset_role="validation")  # the same cases stand for the validation membership
        return replace(plan, id_role=id_role, validation_role=validation, evaluation_step=step)

    def base_identity(
        *, completed: Mapping[str, Any], role: Any, case: Any, pt_identity: str, spatial_representation: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        return {
            **_identity(),
            "case_id": case.case_id,
            "dataset_role": role.dataset_role,
            "material_family": case.case_id.split("__")[0],
            "dataset_identity": artifact_generator._case_dataset_identity(role, case.case_id),
            "simulation_identity": {"package_case_id": case.case_id},
            "spatial_representation": dict(spatial_representation),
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
        lambda role, **_kwargs: {case_id: SimpleNamespace(source_identity=sources[case_id]) for case_id in role.case_ids},
    )
    monkeypatch.setattr(artifact_loader, "_physical_split", lambda _split: {})
    monkeypatch.setattr(artifact_generator, "resolve_transient_artifact_spatial_representations", lambda _completed: (representation, representation))
    monkeypatch.setattr(artifact_generator, "_validate_role_spatial_representation", lambda *_args, **_kwargs: None)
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
    monkeypatch.setattr(inference, "build_transient_inference_context", build_context)
    monkeypatch.setattr(inference, "teacher_forced_prepared_transient_diagnostic", teacher_forced)
    monkeypatch.setattr(inference, "rollout_prepared_transient_autonomous_diagnostic", rollout_diagnostic)
    return harness


def _wiring_canonical_build(harness: SimpleNamespace, role: artifact.DatasetRole = "id") -> dict[str, Any]:
    """Build one role of the run through the canonical entry point with condition C and return its published provenance."""
    artifact_service.build_artifacts(
        dataset_root=harness.dataset_root, roles=(role,), run_dir=harness.run_dir, device_policy="cpu", airflow_run_dir=harness.airflow_dir
    )
    step_root = common.paths.resolve_analysis_root(harness.run_dir) / role / _STEP.folder_name
    return json.loads(artifact_contracts.artifact_provenance_path(step_root).read_text(encoding="utf-8"))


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
    assert pipeline["cases"][refused] == {
        "status": "excluded",
        "reason": f"airflow_prediction_refused: {_WIRING_REFUSAL}",
        "airflow_relative_l2": None,
        "statistics": None,
    }
    assert pipeline["support"] == {"case_count": 4, "paired_case_count": 3, "excluded_case_count": 1}
    assert harness.picks == [list(_WIRING_CASES), paired]  # the resumed build admits its open cases only
    assert provenance["timing"]["operational_performance"]["counts"]["reused_case_count"] == 1
    conditions = {(case_id, "B"): harness.comsol[case_id] for case_id in _WIRING_CASES} | {
        (case_id, "C"): harness.predicted[case_id] for case_id in paired
    }
    received = [[label for label, airflow in conditions.items() if torch.equal(seen, airflow)] for seen in harness.airflows]
    assert all(len(labels) == 1 for labels in received)
    assert {labels[0] for labels in received} == set(conditions)
    # Two lentil cases and one pea case: lentil's mean of 0.2 and 0.3 and pea's 0.4 weigh one half each.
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
    for name in ("full_pipeline_solver_speedup", "comsol_process_speedup"):
        speedups = {item["case_id"]: item for item in provenance["timing"]["report"]["speedups"][name]["cases"]}
        assert all(speedups[case_id]["speedup"] > 0 for case_id in paired)
        assert (speedups[refused]["speedup"], speedups[refused]["unavailable_reason"]) == (None, pipeline["cases"][refused]["reason"])
    bounded = _wiring_bounded_build(harness, tmp_path.resolve() / "bounded", condition_c=True)
    assert harness.picks[-1] == [_WIRING_CASES[2]]
    assert bounded["evaluation"]["pipeline_analysis"]["cases"] == {_WIRING_CASES[2]: pipeline["cases"][_WIRING_CASES[2]]}


def test_validation_cases_run_the_pipeline_conditions_and_the_speedup_without_releasing_a_held_out_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``validation`` publishes A, B, C and the speed-ups below ``analysis/validation``, reloads as that role, and leaves the ID role missing."""
    harness = _wiring_harness(tmp_path, monkeypatch)
    provenance = _wiring_canonical_build(harness, "validation")

    assert provenance["dataset"]["role"] == "validation"
    pipeline = provenance["evaluation"]["pipeline_analysis"]
    assert (pipeline["c_available"], pipeline["support"]["paired_case_count"]) == (True, 3)
    speedups = provenance["timing"]["report"]["speedups"]["full_pipeline_solver_speedup"]["cases"]
    assert sum(item["speedup"] is not None for item in speedups) == 3
    loaded = artifact_loader.admit_role_artifact(harness.run_dir, harness.completed, selection_role="validation", time_step_h=1.0)
    assert isinstance(loaded.data, evaluation_tables.TransientEvaluationInput)
    assert not isinstance(loaded.data.source, tuple)
    assert {(summary.dataset_role, summary.identity["evaluation_assignment"]) for summary in loaded.data.source.summaries} == {("validation", None)}
    loaded.close()
    with pytest.raises(artifact_loader.MissingEvaluationArtifactsError, match="--split id"):
        artifact_loader.admit_role_artifact(harness.run_dir, harness.completed, selection_role="id", time_step_h=1.0)


def test_validation_is_settled_first_and_neither_blocks_nor_joins_the_held_out_release_of_the_frozen_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Validation is built, the analysis code changes once more, and the held-out role is released beside the older validation artifact.

    Each side answers for its own freshness only: a rebuild of one side need not name the other side's stale artifact.
    """
    harness = _wiring_harness(tmp_path, monkeypatch)

    def build(role: artifact.DatasetRole, digest: str, *, rebuild: bool = False) -> dict[str, str]:
        """Build one role with the analysis code ``digest`` and return the first digit of every published role's recorded producer."""
        _run_analysis(monkeypatch, digest * 64)
        artifact_service.build_artifacts(
            dataset_root=harness.dataset_root, roles=(role,), run_dir=harness.run_dir, device_policy="cpu", rebuild=rebuild
        )
        markers = common.paths.resolve_analysis_root(harness.run_dir).glob(f"*/{_STEP.folder_name}/{artifact_contracts.ARTIFACT_PROVENANCE_FILENAME}")
        return {marker.parts[-3]: json.loads(marker.read_text(encoding="utf-8"))["producer"]["analysis_sha256"][0] for marker in markers}

    assert build("validation", "a") == {"validation": "a"}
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
    speedups = loaded.data.table.metadata.artifact_provenance["timing"]["report"]["speedups"]
    for name in ("drying_only_solver_speedup", "full_pipeline_solver_speedup"):
        (case,) = (item for item in speedups[name]["cases"] if item["case_id"] == marked)
        assert case["speedup"] > 0.0
    evaluation = transient_session.TransientEvaluationSession({"ID": loaded.data})
    table = evaluation.dataset_dataframe(modes=("autonomous_full",)).query("scope == 'cumulative'").set_index("material_family")
    evaluation.close()
    assert table["bulk_moisture_negative_water_count"].to_dict() == {"lentil": 3, "pea": 0}
    assert table["predicted_target_negative_water_count"].to_dict() == {"lentil": 1, "pea": 0}
    assert table["target_time_error_count"].to_dict() == {"lentil": 1, "pea": 0}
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
    rollouts = len(harness.airflows)
    step = artifact_plan.EvaluationStep(2.0, "untrained_step")
    root = common.paths.resolve_id_analysis_dir(harness.run_dir) / step.folder_name
    provenance = json.loads(artifact_contracts.artifact_provenance_path(root).read_text(encoding="utf-8"))
    assert root.name.endswith("-untrained")
    assert provenance["evaluation"]["evaluated_step"] == step.as_dict()
    drying = provenance["timing"]["report"]["speedups"]["drying_only_solver_speedup"]["cases"]
    assert {item["unavailable_reason"] for item in drying} == {"model_rollout_ends_before_last_stored_regular_time"}

    loaded = artifact_loader.admit_role_artifact(harness.run_dir, harness.completed, selection_role="id", time_step_h=2.0)
    assert isinstance(loaded.data, evaluation_tables.TransientEvaluationInput)
    assert not isinstance(loaded.data.source, tuple)  # an admitted role is served by its index
    summaries = loaded.data.source.summaries
    assert loaded.root == root
    assert {(summary.time_step_h, summary.step_mode) for summary in summaries} == {(2.0, "untrained_step")}
    build()
    assert len(harness.airflows) == rollouts  # the second build admits the published step instead of rolling out again


def test_a_bounded_c_build_counts_its_c_work_keeps_b_and_refuses_a_stage_of_another_airflow_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Through the bounded entry point, condition C adds exactly its forwards and model seconds to the operational snapshot.

    Those are the steady forwards, C's benchmark and C's full rollout; B's records stay those of a build without C, and
    a complete bounded stage of a C build is not published for a request without its airflow run.
    """
    harness = _wiring_harness(tmp_path, monkeypatch)
    root = tmp_path.resolve()
    b_only, with_c = (_wiring_bounded_build(harness, root / name, condition_c=name == "c") for name in ("b", "c"))

    before, after = (provenance["timing"]["operational_performance"] for provenance in (b_only, with_c))
    # Three transitions: steady cold, warm-up and three timed forwards; a C benchmark of one cold, one warm-up and three
    # timed rollouts; one full C rollout (0.5 + 3 x 0.25 steady seconds, 0.06 per C rollout).
    assert after["counts"]["forward_call_count"] - before["counts"]["forward_call_count"] == 5 + 5 * 3 + 3
    assert after["counts"]["timed_forward_call_count"] - before["counts"]["timed_forward_call_count"] == 4 + 4 * 3 + 3
    assert after["measurements"]["model_forward_seconds"] - before["measurements"]["model_forward_seconds"] == pytest.approx(1.25 + 5 * 0.06)
    b_records = [
        next(
            summary.metric_statistics
            for summary in artifact.load_transient_sequence_artifact_index(root / name).summaries
            if summary.mode == "autonomous_full"
        )
        for name in ("b", "c")
    ]
    assert b_records[0] == b_records[1]
    retry = root / "retry"
    shutil.copytree(root / "c", artifact_contracts.artifact_stage_path(retry))
    with pytest.raises(ValueError, match=r"records airflow run 'steady-run', but this request names no airflow run \(B only\).*--airflow-run-dir"):
        _wiring_bounded_build(harness, retry, condition_c=False)
    assert not retry.exists()


def _run_analysis(monkeypatch: pytest.MonkeyPatch, digest: str) -> None:
    """Make ``digest`` the running transient analysis implementation."""
    running = SimpleNamespace(name="analysis_transient_drying", sha256=lambda: digest)
    monkeypatch.setitem(artifact_generator.contracts.ANALYSIS_PROJECTIONS, "transient_drying", running)


def test_partial_stage_resumes_only_with_the_analysis_code_that_started_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The resume identity binds the analysis digest instead of the source tree; other analysis code refuses the stage unchanged."""
    stager = artifact.TransientSequenceArtifactStager  # the generator run below replaces the module attribute with a fake
    identities = []
    for position, digest in enumerate(("a" * 64, "b" * 64)):
        _run_analysis(monkeypatch, digest)
        identities.append(_run_all_completed_resume(tmp_path / str(position), monkeypatch))
    assert [identity["producer"] for identity in identities] == [{"analysis_sha256": "a" * 64}, {"analysis_sha256": "b" * 64}]
    assert {key for key in identities[0] if identities[0][key] != identities[1][key]} == {"producer"}
    assert "source_tree_id" not in identities[0]

    run_root = tmp_path / "partial"
    monkeypatch.setattr(artifact_generator.sequence_artifact, "TransientSequenceArtifactStager", stager)
    stager(run_root / "stage", dataset_name="transient_dataset", dataset_role="id", resume_identity=identities[0])
    before = {path: path.read_bytes() for path in sorted((run_root / "stage").rglob("*")) if path.is_file()}
    _run_analysis(monkeypatch, "b" * 64)
    with pytest.raises(ValueError, match="analysis_transient_drying implementation changed") as refused:
        _run_all_completed_resume(run_root, monkeypatch)
    recorded = re.search(r"recorded (\w+), current (\w+)", str(refused.value))
    assert recorded
    assert recorded.groups() == ("a" * 12, "b" * 12)  # the recorded and the running analysis digest, shortened
    assert "--rebuild" in str(refused.value)  # the documented hint of a full build
    assert {path: path.read_bytes() for path in sorted((run_root / "stage").rglob("*")) if path.is_file()} == before
    _run_analysis(monkeypatch, "a" * 64)
    assert _run_all_completed_resume(run_root, monkeypatch) == identities[0]


class _InferenceStartedError(Exception):
    """The generator found a case left to compute and began building its inference owners."""


class _KeptCaseReusedError(Exception):
    """The generator reached the first kept case of its stage, so the real stager admitted that case."""


def _generate_on_cpu_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_model: str | None, **options: Any) -> None:
    """Run the generator with the real stager on ``cpu_model``; it stops when inference starts or a kept case is reused.

    ``options`` (device type, bounded build) go to ``_generate_one_case_role``.
    """

    def start_inference(*_args: Any, **_kwargs: Any) -> Any:
        raise _InferenceStartedError

    def reuse_kept_case(*_args: Any, **_kwargs: Any) -> Any:
        raise _KeptCaseReusedError

    monkeypatch.setattr(artifact_generator.learning.inference.transient, "build_transient_inference_context", start_inference)
    monkeypatch.setattr(artifact_generator, "_restore_resumed_case_evidence", reuse_kept_case)
    _generate_one_case_role(tmp_path, monkeypatch, cpu_model=cpu_model, **options)


def _stage_with_a_kept_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_model: str | None, **options: Any) -> dict[Path, bytes]:
    """Let the generator open its stage on ``cpu_model``, persist the role's one case there through the real stager, return the stage files."""
    with pytest.raises(_InferenceStartedError):
        _generate_on_cpu_model(tmp_path, monkeypatch, cpu_model, **options)
    stage = tmp_path / "stage"
    recorded = artifact.recorded_resume_identity(stage)
    assert recorded is not None
    stager = artifact.TransientSequenceArtifactStager(stage, dataset_name="transient_dataset", dataset_role="id", resume_identity=recorded)
    _write_kept_case(stager, _CASE_ID)
    return {path: path.read_bytes() for path in sorted(stage.rglob("*")) if path.is_file()}


def _assert_remedy(message: str, stage: Path, *, bounded: bool) -> None:
    """Check that a refusal names the remedy of its build: ``--rebuild`` for a full one, deleting the named stage by hand for a bounded one."""
    if bounded:
        instruction = re.search(r"\bdelete\b(.+?)\bby hand\b", message)  # the documented instruction, not the diagnostic path after it
        assert instruction, message
        assert str(stage) in instruction[1].split()
        assert "--rebuild" not in message
    else:
        assert "--rebuild" in message


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_a_kept_case_resumes_only_on_the_cpu_model_that_timed_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device_type: str) -> None:
    """A kept case's timing binds the CPU model, in a CUDA build too: another model refuses the stage unchanged, the same model reuses it."""
    before = _stage_with_a_kept_case(tmp_path, monkeypatch, "Intel Xeon Gold 6248", device_type=device_type)

    with pytest.raises(artifact.TransientSequenceArtifactError, match=r"incompatible; rerun with --rebuild"):
        _generate_on_cpu_model(tmp_path, monkeypatch, "AMD EPYC 7742", device_type=device_type)
    assert {path: path.read_bytes() for path in sorted((tmp_path / "stage").rglob("*")) if path.is_file()} == before

    with pytest.raises(_KeptCaseReusedError):
        _generate_on_cpu_model(tmp_path, monkeypatch, "Intel Xeon Gold 6248", device_type=device_type)


@pytest.mark.parametrize("bounded", [False, True])
def test_a_kept_case_timed_on_an_unknown_cpu_model_is_never_resumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bounded: bool) -> None:
    """Two unreadable CPU models compare equal, so an unknown model never matches; the stage stays unchanged and the remedy fits the build."""
    before = _stage_with_a_kept_case(tmp_path, monkeypatch, None, bounded=bounded)

    with pytest.raises(artifact.TransientSequenceArtifactError, match="unknown CPU model never matches") as refused:
        _generate_on_cpu_model(tmp_path, monkeypatch, None, bounded=bounded)
    recorded = re.search(r"recorded (\w+), current (\w+)", str(refused.value))
    assert recorded
    assert recorded.groups() == ("None", "None")  # the CPU model of the kept timing and of this run
    _assert_remedy(str(refused.value), tmp_path / "stage", bounded=bounded)
    assert {path: path.read_bytes() for path in sorted((tmp_path / "stage").rglob("*")) if path.is_file()} == before


def test_a_damaged_bounded_stage_and_a_stale_analysis_name_the_remedy_of_their_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A bounded build takes no --rebuild: its stage refusal, like the analysis-code check, ends with the remedy the caller gives."""
    _stage_with_a_kept_case(tmp_path, monkeypatch, "Intel Xeon Gold 6248", bounded=True)
    # The recorded descriptor names another CPU model: its mismatch, not the sibling refusal of a missing or corrupt descriptor.
    with pytest.raises(artifact.TransientSequenceArtifactError, match=r"artifact is incompatible(?! or corrupt)") as damaged:
        _generate_on_cpu_model(tmp_path, monkeypatch, "AMD EPYC 7742", bounded=True)
    _assert_remedy(str(damaged.value), tmp_path / "stage", bounded=True)

    _run_analysis(monkeypatch, "b" * 64)
    stale = {"producer": {"analysis_sha256": "a" * 64}}
    contracts = artifact_generator.contracts
    with pytest.raises(ValueError, match="--rebuild"):  # the default remedy is a full build's
        contracts.require_current_analysis(stale, task_id="transient_drying", unit="Stage")
    with pytest.raises(ValueError, match="by hand") as bounded:
        contracts.require_current_analysis(stale, task_id="transient_drying", unit="Stage", remedy="delete the stage by hand")
    assert "--rebuild" not in str(bounded.value)


@pytest.mark.parametrize("staged_with_c", [True, False], ids=["c-stage-retried-without-option", "b-only-stage-retried-with-c"])
def test_a_partial_stage_resumes_only_with_exactly_its_recorded_airflow_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, staged_with_c: bool
) -> None:
    """A C stage refuses a retry without the option and a B-only stage a C retry; the refusal names --airflow-run-dir and changes nothing."""
    monkeypatch.setattr(artifact_generator, "_load_airflow_model", lambda *_args: None)
    airflow = artifact_generator.AirflowRequest(tmp_path / "steady", _AIRFLOW_IDENTITY)
    before = _stage_with_a_kept_case(tmp_path, monkeypatch, "Test CPU", airflow=airflow if staged_with_c else None)

    with pytest.raises(ValueError, match=r"--airflow-run-dir \(none for B only\), or rerun with --rebuild"):
        _generate_on_cpu_model(tmp_path, monkeypatch, "Test CPU", airflow=None if staged_with_c else airflow)
    assert {path: path.read_bytes() for path in sorted((tmp_path / "stage").rglob("*")) if path.is_file()} == before


def test_transient_artifact_identity_excludes_the_executing_source_tree(tmp_path: Path) -> None:
    """The scientific identity ignores runtime facts, so a differing executing tree alone never changes it."""
    identities = []
    for position, tree_id in enumerate((None, "a" * 12 + "-" + "b" * 12)):
        provenance = _cache_test_provenance()
        provenance["runtime"]["source_tree_id"] = tree_id
        stored = artifact.write_transient_sequence_artifact(
            tmp_path / str(position),
            dataset_name="transient_dataset",
            dataset_role="id",
            records=(_cache_test_record(_CASE_ID, mode="autonomous_full"),),
            provenance=provenance,
        )
        identities.append(stored.identity_sha256)
    assert identities[0] == identities[1]


def test_resumable_stager_rejects_incompatible_partial_identity(tmp_path: Path) -> None:
    """Refuse a partial stage whose exact scientific identity no longer matches."""
    root = tmp_path / "incompatible-resume"
    artifact.TransientSequenceArtifactStager(
        root,
        dataset_name="transient_dataset",
        dataset_role="id",
        resume_identity={"run": "old"},
    )
    with pytest.raises(artifact.TransientSequenceArtifactError, match="--rebuild"):
        artifact.TransientSequenceArtifactStager(
            root,
            dataset_name="transient_dataset",
            dataset_role="id",
            resume_identity={"run": "new"},
        )


def test_scoped_index_validator_requires_exact_noncanonical_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reject malformed scoped evidence before admitting selected role membership."""
    saved_role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset"},),
        case_ids_by_source=((_CASE_ID,),),
        membership_digests=("a" * 64,),
    )
    malformed = _cache_test_provenance()
    malformed["evaluation"]["scope"] = {"kind": "full"}
    malformed_root = tmp_path / "malformed-scoped"
    artifact.write_transient_sequence_artifact(
        malformed_root,
        dataset_name="transient_dataset",
        dataset_role="id",
        records=(_cache_test_record(_CASE_ID, mode="autonomous_full"),),
        provenance=malformed,
    )

    with pytest.raises(ValueError, match="exact selected-case scope"):
        artifact_generator.validate_scoped_transient_role_artifact_index(
            malformed_root,
            completed={},
            saved_role=saved_role,
        )

    scoped = _cache_test_provenance()
    scoped["evaluation"]["scope"] = {
        "kind": "selected_cases",
        "canonical_publication_eligible": False,
        "selected_case_ids": [_CASE_ID],
        "saved_case_ids_by_source": [[_CASE_ID]],
    }
    scoped_root = tmp_path / "valid-scoped"
    artifact.write_transient_sequence_artifact(
        scoped_root,
        dataset_name="transient_dataset",
        dataset_role="id",
        records=(_cache_test_record(_CASE_ID, mode="autonomous_full"),),
        provenance=scoped,
    )
    monkeypatch.setattr(
        artifact_generator,
        "_validate_transient_role_evidence",
        lambda *_args, **_kwargs: None,
    )

    admitted = artifact_generator.validate_scoped_transient_role_artifact_index(
        scoped_root,
        completed={},
        saved_role=saved_role,
    )

    assert admitted.case_ids == (_CASE_ID,)


def test_transient_artifact_index_lazily_opens_case_payloads_and_closes_lru_entries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Open one selected case archive lazily, reuse it, and close it on eviction."""
    first_case = _CASE_ID
    second_case = _CASE_B
    artifact_root = tmp_path / "artifact"
    artifact.write_transient_sequence_artifact(
        artifact_root,
        dataset_name="transient_dataset",
        dataset_role="id",
        records=(
            _cache_test_record(first_case, mode="autonomous_full"),
            _cache_test_record(first_case, mode="teacher_forced_one_step"),
            _cache_test_record(second_case, mode="autonomous_full"),
            _cache_test_record(second_case, mode="teacher_forced_one_step"),
        ),
        provenance=_cache_test_provenance(),
    )
    original_sha256 = artifact.common.serialization._stream_sha256  # the one hashing primitive behind file_sha256 and open_verified_file
    digest_paths: list[Path] = []

    def counted_sha256(stream: Any) -> str:
        digest_paths.append(Path(stream.name))
        return original_sha256(stream)

    monkeypatch.setattr(artifact.common.serialization, "_stream_sha256", counted_sha256)
    index = artifact.load_transient_sequence_artifact_index(artifact_root, cache_limit=1)
    assert digest_paths == []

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
        path = Path(value.name)
        opened.append(path)
        return TrackedArchive(path, archive)

    monkeypatch.setattr(artifact.np, "load", counted_np_load)
    first_records = tuple(summary.record_id for summary in index.summaries if summary.case_id == first_case)
    second_records = tuple(summary.record_id for summary in index.summaries if summary.case_id == second_case)
    first_path = artifact_root / next(summary.payload_path for summary in index.summaries if summary.case_id == first_case)
    second_path = artifact_root / next(summary.payload_path for summary in index.summaries if summary.case_id == second_case)

    index.record(first_records[0])
    assert digest_paths == []  # the digest recorded when this unchanged file was written is reused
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

    first_path.write_bytes(first_path.read_bytes() + b"corrupt")
    changed = artifact.load_transient_sequence_artifact_index(artifact_root)  # same path set: admitted, refused when the case opens
    with pytest.raises(artifact.TransientSequenceArtifactError, match="digest changed"):
        changed.record(first_records[0])
    changed.close()


def _write_two_case_artifact(root: Path) -> None:
    """Write a small two-case transient artifact for index admission tests."""
    artifact.write_transient_sequence_artifact(
        root,
        dataset_name="transient_dataset",
        dataset_role="id",
        records=(_cache_test_record(_CASE_ID, mode="autonomous_full"), _cache_test_record(_CASE_B, mode="autonomous_full")),
        provenance=_cache_test_provenance(),
    )


def test_index_refuses_a_changed_parquet_and_a_missing_or_extra_case_payload(tmp_path: Path) -> None:
    """Admit the payload set structurally: the table digest and the exact NPZ path set must match the manifest."""
    root = tmp_path / "artifact"
    _write_two_case_artifact(root)
    artifact.load_transient_sequence_artifact_index(root).close()
    payloads = sorted((root / "npz").glob("*.npz"))
    missing_bytes = payloads[0].read_bytes()

    payloads[0].unlink()
    with pytest.raises(artifact.TransientSequenceArtifactError, match="output manifest"):
        artifact.load_transient_sequence_artifact_index(root)
    payloads[0].write_bytes(missing_bytes)

    extra = root / "npz" / "extra.npz"
    extra.write_bytes(missing_bytes)
    with pytest.raises(artifact.TransientSequenceArtifactError, match="output manifest"):
        artifact.load_transient_sequence_artifact_index(root)
    extra.unlink()

    parquet = root / common.paths.ANALYSIS_ARTIFACTS_FILENAME
    parquet_bytes = parquet.read_bytes()
    moved = tmp_path / "elsewhere.parquet"
    parquet.rename(moved)
    parquet.symlink_to(moved)
    with pytest.raises(artifact.TransientSequenceArtifactError, match="output manifest"):
        artifact.load_transient_sequence_artifact_index(root)
    parquet.unlink()
    parquet.write_bytes(parquet_bytes)

    (root / "npz").rename(root / "npz_real")
    (root / "npz").symlink_to(root / "npz_real")
    with pytest.raises(artifact.TransientSequenceArtifactError, match="output manifest"):
        artifact.load_transient_sequence_artifact_index(root)
    (root / "npz").unlink()
    (root / "npz_real").rename(root / "npz")

    parquet.write_bytes(parquet_bytes + b"corrupt")
    with pytest.raises(artifact.TransientSequenceArtifactError, match="output manifest"):
        artifact.load_transient_sequence_artifact_index(root)


def test_artifact_files_are_hashed_once_across_admission_and_case_opens(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hash the Parquet table and each case bundle once, however often the artifact is admitted and opened."""
    root = tmp_path / "artifact"
    _write_two_case_artifact(root)
    monkeypatch.setattr(common.serialization, "_FILE_DIGESTS", {})
    original = common.serialization._stream_sha256  # the one hashing primitive behind file_sha256 and open_verified_file
    hashed: list[Path] = []

    def counted(stream: Any) -> str:
        hashed.append(Path(stream.name))
        return original(stream)

    monkeypatch.setattr(common.serialization, "_stream_sha256", counted)
    for _ in range(2):
        index = artifact.load_transient_sequence_artifact_index(root)
        index.records()
        index.close()

    assert sorted(hashed) == sorted([root / "artifacts.parquet", *(root / "npz").glob("*.npz")])


def test_cached_file_sha256_rehashes_when_path_size_mtime_or_inode_changes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Reuse a digest only while the file identity is unchanged."""
    monkeypatch.setattr(common.serialization, "_FILE_DIGESTS", {})
    hashed: list[Path] = []
    original = common.serialization._stream_sha256  # the one hashing primitive behind every file digest

    def counted(stream: Any) -> str:
        hashed.append(Path(stream.name))
        return original(stream)

    monkeypatch.setattr(common.serialization, "_stream_sha256", counted)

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


def test_separate_artifact_indexes_retain_case_local_caches_across_role_switches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Open only each owning payload and retain both role-local LRU entries."""

    def role_record(
        case_id: str,
        *,
        role: artifact.DatasetRole,
        material: str,
    ) -> artifact.TransientSequenceRecord:
        record = _cache_test_record(case_id, mode="autonomous_full")
        identity = dict(record.identity)
        identity["dataset_role"] = role
        identity["material_family"] = material
        identity["dataset_identity"] = {
            **_dataset_identity(f"dataset_{material}"),
            "source_index_digest": material.ljust(64, "a")[:64],
        }
        identity["evaluation_assignment"] = (
            None
            if role == "id"
            else {
                "dataset_id": f"dataset_{material}",
                "role": "material_ood",
                "relation": "Dataset-declared material holdout",
                "assumptions": [],
            }
        )
        return replace(
            record,
            dataset_role=role,
            identity=identity,
        ).validated()

    id_root = tmp_path / "id"
    ood_root = tmp_path / "material_ood"
    id_provenance = _cache_test_provenance()
    id_provenance["dataset"] = {
        "name": "dataset_lentil_chickpea",
        "role": "id",
        "identity": {"index_digest": "a" * 64},
    }
    ood_provenance = _cache_test_provenance()
    ood_provenance["dataset"] = {
        "name": "dataset_kidney_bean",
        "role": "material_ood",
        "identity": {"index_digest": "f" * 64},
    }
    artifact.write_transient_sequence_artifact(
        id_root,
        dataset_name="dataset_lentil_chickpea",
        dataset_role="id",
        records=(
            role_record(
                "chickpea__case_0051__000000000051",
                role="id",
                material="chickpea",
            ),
        ),
        provenance=id_provenance,
    )
    artifact.write_transient_sequence_artifact(
        ood_root,
        dataset_name="dataset_kidney_bean",
        dataset_role="material_ood",
        records=(
            role_record(
                "kidney_bean__case_0004__000000000004",
                role="material_ood",
                material="kidney_bean",
            ),
        ),
        provenance=ood_provenance,
    )
    id_index = artifact.load_transient_sequence_artifact_index(id_root)
    ood_index = artifact.load_transient_sequence_artifact_index(ood_root)
    original_np_load = artifact.np.load
    opened: list[Path] = []

    def counted_np_load(value: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(Path(value.name))
        return original_np_load(value, *args, **kwargs)

    monkeypatch.setattr(artifact.np, "load", counted_np_load)
    id_index.record(id_index.record_ids[0])
    id_index.record(id_index.record_ids[0])
    ood_index.record(ood_index.record_ids[0])
    id_index.record(id_index.record_ids[0])

    assert len(opened) == 2
    assert opened[0].is_relative_to(id_root)
    assert opened[1].is_relative_to(ood_root)
    assert id_index.cache_size == 1
    assert ood_index.cache_size == 1
    id_index.close()
    ood_index.close()


@pytest.mark.parametrize("stage", ["a0", "single"])
@pytest.mark.parametrize("relocated", [False, True])
def test_independent_transient_artifact_binds_exact_content_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    *,
    relocated: bool,
) -> None:
    """Admit independent current bundles by exact scientific identity without parent placement."""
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
                "stage": stage,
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
        "run_dir": tmp_path / "relocated-independent" if relocated else common.paths.resolve_config_run_dir(config),
        "summary": {},
        "config": config,
        "scientific_run_name": "scientific-run",
        "checkpoint_identity": {"effective_config_digest": common.serialization.canonical_json_sha256(config)},
    }
    evidence = artifact_generator._parent_experiment_evidence(completed)
    assert evidence["kind"] == "independent"
    assert evidence["semantic_config_sha256"] == common.serialization.canonical_json_sha256(config)
    assert artifact._validate_parent_experiment_evidence(evidence) == evidence
    changed = {**evidence, "semantic_config_sha256": "invalid"}
    with pytest.raises(artifact.TransientSequenceArtifactError, match="identity is invalid"):
        artifact._validate_parent_experiment_evidence(changed)
    # The run name is a label, never a path component: above 255 bytes it is admitted, a separator is still refused.
    long_name = {**evidence, "run_name": "r" * 300}
    assert artifact._validate_parent_experiment_evidence(long_name) == long_name
    with pytest.raises(ValueError, match="single non-empty path component"):
        artifact._validate_parent_experiment_evidence({**evidence, "run_name": "a/b"})


def test_parent_experiment_provenance_requires_complete_branch_evidence() -> None:
    """Require exact complete branch evidence when a child belongs to B/A1."""
    grouped = artifact._validate_parent_experiment_evidence(
        {
            "kind": "grouped",
            "parent_available": True,
            "parent_label": "transient_parent",
            "parent_identity_sha256": "b" * 64,
            "source_repository": {"commit": "c" * 40, "dirty": False},
            "child_source_repository": {"commit": "c" * 40, "dirty": True},
        }
    )
    assert grouped["parent_identity_sha256"] == "b" * 64
    with pytest.raises(artifact.TransientSequenceArtifactError, match="incomplete"):
        artifact._validate_parent_experiment_evidence(
            {
                "kind": "grouped",
                "parent_available": True,
                "parent_label": "transient_parent",
                "parent_identity_sha256": "b" * 64,
                "source_repository": {"commit": "c" * 40, "dirty": False},
            }
        )


def test_cuda_model_timing_uses_event_abstraction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Protect CUDA-event model timing without requiring a physical CUDA device."""

    class FakeEvent:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing is True

        def record(self, _stream: object) -> None:
            return None

        def synchronize(self) -> None:
            return None

        def elapsed_time(self, _other: object) -> float:
            return 12.5

    def fake_predict(
        _model: nn.Module,
        step_input: torch.Tensor,
        *,
        model_kind: str,
        hidden: object | None,
        model_call: Any,
    ) -> tuple[torch.Tensor, object | None]:
        assert model_kind == "rno"
        return cast("torch.Tensor", model_call(lambda: torch.zeros_like(step_input[:, :4]))), hidden

    cuda_context = inference.TransientInferenceContext(
        model=nn.Identity(),
        tensorizer=cast("Any", object()),
        scaling=cast("Any", SimpleNamespace()),
        device=torch.device("cuda:0"),
        model_kind="rno",
        precision="float32",
        training_spatial_shape=(2, 2),
        evaluation_spatial_shape=(2, 2),
        architecture_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        scaling_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        trained_steps_h=(1.0,),
    )
    monkeypatch.setattr(inference.rollout, "predict_step", fake_predict)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: object())
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    _prediction, _hidden, seconds = inference._timed_predict(  # pyright: ignore[reportPrivateUsage]
        cuda_context,
        torch.zeros((1, 4, 2, 2), dtype=torch.float32),
        hidden=None,
    )
    assert seconds == pytest.approx(0.0125)


def test_generator_timing_adapter_preserves_stable_runtime_and_payload_evidence() -> None:
    """Map public rollout clocks and stable Generation timing without private parsing."""
    benchmark = rollout.TransientRolloutBenchmark(
        case_id="case",
        warmup_passes=1,
        repetitions=3,
        model_clock="time.perf_counter",
        wall_clock="time.perf_counter",
        model_calls_per_repetition=3,
        cold_model_seconds=9.0,
        cold_prepared_rollout_wall_seconds=10.0,
        warmed_model_seconds=(1.0, 2.0, 3.0),
        warmed_prepared_rollout_wall_seconds=(2.0, 3.0, 4.0),
    )
    adapted = artifact_generator._timing_case(
        case_id="case",
        benchmark=benchmark,
        expected_model_calls=3,
        generation_timing={
            "comsol_process_seconds": 30.0,
            "generation_compute_end_to_end_seconds": 60.0,
            "solver_hostname": "solver-node",
            "solver_requested_cores": 8,
            "component_timing_availability": {
                "transient_drying_solver_seconds": "not_persisted",
            },
        },
        pt_identity="a" * 64,
        runtime_metadata={
            "resolved_device": "cpu",
            "processor": "test-cpu",
            "cuda_device_name": None,
            "python_version": "test",
            "pytorch_version": "test",
        },
    )
    assert adapted.repetitions["drying_no_rollout_model_seconds"] == (1.0, 2.0, 3.0)
    assert adapted.cold_timings["drying_no_rollout_model_seconds"] == 9.0
    assert adapted.repetitions["comsol_process_seconds"] == (30.0,)
    assert adapted.unavailable_reasons["airflow_no_model_seconds"] == "compatible_airflow_model_not_selected"
    assert adapted.pt_payload_identity == "a" * 64

    truncated = artifact_generator._timing_case(
        case_id="case",
        benchmark=benchmark,
        expected_model_calls=4,
        generation_timing={"solver_hostname": "solver-node", "solver_requested_cores": 8},
        pt_identity="b" * 64,
        runtime_metadata={
            "resolved_device": "cpu",
            "processor": "test-cpu",
            "cuda_device_name": None,
            "python_version": "test",
            "pytorch_version": "test",
        },
    )
    assert "drying_no_rollout_model_seconds" not in truncated.repetitions
    assert "drying_no_prepared_rollout_wall_seconds" not in truncated.repetitions
    assert truncated.unavailable_reasons["drying_no_rollout_model_seconds"] == "diagnostic_rollout_stopped_after_nonfinite_prediction"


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
    evidence = {"status": "excluded", "reason": "c_rollout_incomplete"} if status == "excluded" else {"status": "paired", "reason": None}
    case = SimpleNamespace(physical_times=np.asarray([0.0, 1.0]), last_regular_time_h=1.5 if status == "short_chain" else 1.0)
    support = artifact_generator._represented_support(cast("Any", case), benchmark.model_calls_per_repetition)
    return artifact_generator._PipelineCaseRun(cast("Any", evidence), cast("Any", airflow), benchmark, 0, 0, 0.0, support)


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
def test_full_pipeline_speedups_cover_only_paired_cases_with_the_steady_forward_plus_the_c_rollout(status: str) -> None:
    """
    A paired case times the pipeline as steady forward plus C rollout wall; an excluded case has no airflow line and no pipeline speed-up.

    A paired C whose chain ends before the last stored regular time keeps its clocks and the airflow line, but no COMSOL ratio.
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


def test_scoped_transient_artifact_rejects_output_below_run_bundle(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep disposable debug payloads completely outside immutable run bundles."""
    run_dir = tmp_path / "completed-run"
    run_dir.mkdir()
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset"},),
        case_ids_by_source=((_CASE_ID,),),
        membership_digests=("a" * 64,),
    )
    plan = artifact_plan.ArtifactPlan(run_dir=run_dir, run_name="scientific-run", task="transient_drying", id_role=role, ood_roles={})
    monkeypatch.setattr(
        artifact_service.transient,
        "load_transient_artifact_plan",
        lambda _path, **_step: plan,
    )

    with pytest.raises(ValueError, match="outside the run"):
        artifact_service.build_scoped_transient_artifact(
            run_dir=run_dir,
            dataset_root=tmp_path / "02_datasets",
            output_root=run_dir / "debug-artifact",
            split="id",
            one_case=True,
        )


class _ReachedStageReuseError(Exception):
    """Mark that scoped generation passed the staged-selection check and began reusing a complete stage."""


def _scoped_reuse_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Stub a two-case ID role at 1 h with a complete scoped stage of its first case; reusing that stage raises ``_ReachedStageReuseError``."""
    run_dir = tmp_path / "completed-run"
    run_dir.mkdir()
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset"},),
        case_ids_by_source=((_CASE_ID, _CASE_B),),
        membership_digests=("a" * 64,),
        evaluation_step=_STEP,
    )
    plan = artifact_plan.ArtifactPlan(run_dir=run_dir, run_name="scientific-run", task="transient_drying", id_role=role, ood_roles={})
    monkeypatch.setattr(artifact_service.transient, "load_transient_artifact_plan", lambda _path, **_step: plan)
    monkeypatch.setattr(
        artifact_service.experiments.run, "validate_completed_run", lambda _path: {"scientific_run_name": "scientific-run", "config": {}}
    )
    monkeypatch.setattr(artifact_service.transient, "generate_transient_role_artifact", lambda **_kwargs: pytest.fail("regenerated a complete stage"))

    def reuse(*_args: object, **_kwargs: object) -> None:
        raise _ReachedStageReuseError

    monkeypatch.setattr(artifact_service.timing, "write_stage_timing", reuse)
    target = tmp_path / "scoped"
    stage = artifact_contracts.artifact_stage_path(target)
    stage.mkdir()
    marker = artifact_contracts.artifact_provenance_path(stage)

    def write_marker(analysis_sha256: str = artifact_contracts.ANALYSIS_PROJECTIONS["transient_drying"].sha256(), step: Any = _STEP) -> None:
        evaluation = {"scope": {"selected_case_ids": [_CASE_ID]}, "evaluated_step": step.as_dict()}
        marker.write_text(json.dumps({"evaluation": evaluation, "producer": {"analysis_sha256": analysis_sha256}}), encoding="utf-8")

    def build(case_ids: list[str]) -> None:
        artifact_service.build_scoped_transient_artifact(
            run_dir=run_dir,
            dataset_root=tmp_path / "02_datasets",
            output_root=target,
            split="id",
            case_ids=case_ids,
            device_policy="cpu",
        )

    write_marker()
    return SimpleNamespace(build=build, write_marker=write_marker, target=target, marker=marker)


def test_scoped_transient_build_reuses_a_complete_stage_only_for_the_same_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A complete stage left for other cases is neither reused nor published for a new request; the same selection is reused."""
    scoped = _scoped_reuse_fixture(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match=rf"holds cases \['{_CASE_ID}'\].*selects \['{_CASE_B}'\].*--rebuild"):
        scoped.build([_CASE_B])
    assert not scoped.target.exists()
    with pytest.raises(_ReachedStageReuseError):
        scoped.build([_CASE_ID])
    # The same selection built by other analysis code is not published as this request's result.
    scoped.write_marker("0" * 64)
    with pytest.raises(ValueError, match=r"analysis_transient_drying implementation changed.*delete the stale stage"):
        scoped.build([_CASE_ID])
    assert not scoped.target.exists()


def test_a_scoped_stage_of_another_step_or_held_by_a_running_build_is_refused_before_it_is_touched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A complete stage evaluated at 0.25 h is refused by a 1 h build, not re-timed; while another build holds the output, a build is refused."""
    scoped = _scoped_reuse_fixture(tmp_path, monkeypatch)
    scoped.write_marker(step=artifact_plan.EvaluationStep(0.25, "trained_step"))
    before = scoped.marker.read_bytes()
    with pytest.raises(ValueError, match=r"evaluated at \{.*0\.25.*\}, but this request evaluates \{.*1\.0.*\}.*delete the stale stage"):
        scoped.build([_CASE_ID])
    assert scoped.marker.read_bytes() == before

    scoped.write_marker()
    held, release = threading.Event(), threading.Event()

    def hold_output() -> None:
        with common.locking.exclusive_file_lock(scoped.target.parent / f".{scoped.target.name}.scoped.lock", blocking=True):
            held.set()
            release.wait(timeout=60)

    holder = threading.Thread(target=hold_output)
    holder.start()
    try:
        assert held.wait(timeout=60)
        with pytest.raises(RuntimeError, match=r"Another scoped build into .* holds it"):
            scoped.build([_CASE_ID])
    finally:
        release.set()
        holder.join()
    assert not scoped.target.exists()


def _validate_role_records(
    monkeypatch: pytest.MonkeyPatch,
    role: artifact_plan.ArtifactRolePlan,
    identities: dict[str, dict[str, Any]],
    timing: tuple[dict[str, Any], dict[str, Any]] | None = None,
    pipeline: dict[str, Any] | None = None,
) -> None:
    """Run the complete role-evidence validator over one record per case carrying only the given identity fields.

    Without ``timing`` the independently covered role timing admission is inert; with a ``(timing block, case validity)`` pair it runs unchanged.
    The pipeline record is a B-only build's unless ``pipeline`` gives a C record.
    """
    completed = {
        "scientific_run_name": "test-run",
        "effective_config_digest": "b" * 64,
        "checkpoint_identity": {"task": "transient_drying"},
        "selected_checkpoint_sha256": "c" * 64,
        "selected_checkpoint_epoch": 1,
        "normalizer_sha256": "d" * 64,
        "normalizer_state": {},
        "config": {"data": {"time_steps_h": [1.0]}, "evaluation": {}},
    }
    role = replace(role, evaluation_step=_STEP)
    step_protocol = artifact_generator._step_protocol(completed["config"], role)
    protocol_identity = step_protocol["config_identity"]
    records = tuple(
        SimpleNamespace(
            case_id=case_id, mode="autonomous_full", metric_statistics=None, identity={**identity, "evaluation_config_identity": protocol_identity}
        )
        for case_id, identity in identities.items()
    )
    timing_block, validity = (
        ({"report": {}, "component_availability": {case_id: {"prediction_validity": {}} for case_id in identities}}, {}) if timing is None else timing
    )
    predicted_validity = {"cases": dict.fromkeys(identities, validity)}
    provenance = {
        "dataset": role.dataset_provenance(),
        "run": {
            "name": completed["scientific_run_name"],
            "effective_config_digest": completed["effective_config_digest"],
            "checkpoint_identity": completed["checkpoint_identity"],
            "best_checkpoint_sha256": completed["selected_checkpoint_sha256"],
            "best_checkpoint_epoch": completed["selected_checkpoint_epoch"],
            "normalizer_sha256": completed["normalizer_sha256"],
            "parent_experiment": {},
        },
        "lineage": {},
        "evaluation": {
            "prediction_validity": predicted_validity,
            **step_protocol,
            "metrics": None,
            "objective": None,
            "modes": list(artifact.EVALUATION_MODES),
            "rolling_origin_policy": artifact.ROLLING_ORIGIN_POLICY,
            "recurrent_state_policy": artifact.RECURRENT_STATE_POLICY,
            "process_diagnostic_policy": artifact_generator._process_diagnostic_policy(),
            "pipeline_analysis": artifact_generator._b_only_pipeline_analysis() if pipeline is None else pipeline,
        },
        "runtime": artifact_contracts.runtime_provenance(
            {"requested_policy": "cpu", "resolved_device": "cpu", "device_type": "cpu", "pytorch_version": "test"},
            inference_batch_size=1,
        ),
        "timing": {
            **timing_block,
            "operational_performance": artifact_performance.ArtifactPerformanceRecorder(device="cpu", dtype="float32").snapshot(),
        },
    }
    loaded = SimpleNamespace(
        dataset_name=role.dataset_name,
        dataset_role=role.dataset_role,
        provenance=provenance,
        summaries=records,
        unavailable_horizons=(),
    )
    # Independently covered physical/protocol services are inert here. The complete
    # role-evidence validator and its package-membership checks execute unchanged.
    monkeypatch.setattr(artifact_generator, "_parent_experiment_evidence", lambda _completed: {})
    monkeypatch.setattr(artifact_generator, "_lineage", lambda _completed: {})
    monkeypatch.setattr(artifact_generator, "_validate_role_spatial_representation", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(artifact_generator, "_validate_sequence_inventory", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(artifact_generator, "_role_prediction_validity_from_records", lambda *_args, **_kwargs: predicted_validity)
    if timing is None:
        monkeypatch.setattr(artifact_generator, "_validate_role_timing_evidence", lambda *_args, **_kwargs: None)
    artifact_generator._validate_transient_role_evidence(cast("Any", loaded), completed=completed, role=role)


@pytest.mark.parametrize(
    "simulation",
    [
        {"package_case_id": _CASE_ID, "generation_case_id": "case_0001"},
        {"package_case_id": "wrong-case"},
        None,
        [],
    ],
)
def test_role_validator_binds_exact_package_identity(
    simulation: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admit qualified membership and reject missing or conflicting simulation evidence."""
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset", "index_digest": "a" * 64},),
        case_ids_by_source=((_CASE_ID,),),
        membership_digests=("b" * 64,),
    )
    identities = {_CASE_ID: {"simulation_identity": simulation, "dataset_identity": _dataset_identity()}}
    if isinstance(simulation, dict) and simulation.get("package_case_id") == _CASE_ID:
        _validate_role_records(monkeypatch, role, identities)
    else:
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
    role = artifact_plan.ArtifactRolePlan(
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


def test_role_validator_admits_timing_only_when_it_matches_the_sequence_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """Role admission refuses incomplete component evidence and a payload identity foreign to the sequence record."""
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset", "index_digest": "a" * 64},),
        case_ids_by_source=((_CASE_ID,),),
        membership_digests=("b" * 64,),
    )
    identity = {"simulation_identity": {"package_case_id": _CASE_ID}, "dataset_identity": _dataset_identity(), "pt_payload_identity": "a" * 64}
    _validate_role_records(monkeypatch, role, {_CASE_ID: identity}, timing=_role_timing_block())

    foreign = {**identity, "pt_payload_identity": "b" * 64}
    with pytest.raises(ValueError, match="contradicts its timing evidence"):
        _validate_role_records(monkeypatch, role, {_CASE_ID: foreign}, timing=_role_timing_block())
    block, validity = _role_timing_block()
    block["component_availability"][_CASE_ID] = {"prediction_validity": validity}
    with pytest.raises(ValueError, match="lacks the producer's"):
        _validate_role_records(monkeypatch, role, {_CASE_ID: identity}, timing=(block, validity))


def test_role_admission_refuses_pipeline_clocks_of_a_case_its_c_record_excludes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Final admission runs the resume check: a case the C record excludes carries no airflow or pipeline clock, even in both copies."""
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="transient_dataset",
        source_dataset_ids=("transient_dataset",),
        source_identities=({"dataset_id": "transient_dataset", "index_digest": "a" * 64},),
        case_ids_by_source=((_CASE_ID,),),
        membership_digests=("b" * 64,),
    )
    run = _pipeline_case_run("paired")
    timing_case = _pipeline_timing_case(run)
    validity = {"status": "VALID"}
    component = {**_component_evidence(artifact_generator.asdict(timing_case), validity), **artifact_generator._pipeline_components(run)}
    report = artifact_generator.transient_timing.build_transient_timing_report((timing_case,))
    block = json.loads(json.dumps({"report": artifact_generator.asdict(report), "component_availability": {_CASE_ID: component}}))
    identity = {
        "simulation_identity": {"package_case_id": _CASE_ID},
        "dataset_identity": _dataset_identity(),
        "pt_payload_identity": "a" * 64,
        "material_family": "lentil",
    }
    excluded = _pipeline_record({_CASE_ID: _pipeline_case_evidence("excluded")})

    with pytest.raises(ValueError, match="contradicts its component evidence or C status"):
        _validate_role_records(monkeypatch, role, {_CASE_ID: identity}, timing=(block, validity), pipeline=excluded)


def test_role_validator_rejects_an_optuna_trial_before_binding_any_evidence() -> None:
    """A trial keeps no checkpoints, so evidence validation gives the steady path's refusal instead of failing on missing checkpoints."""
    layout = {
        "task": "transient_drying",
        "dataset": "dataset-id",
        "family": "optuna",
        "config_name": "fno_study",
        "model_label": "fno_m2x2_h4_l1",
        "seed": 17,
        "revision": None,
        "budget_epochs": 3,
        "units_per_update": 2,
        "schedule": "cosine",
        "stage": "single",
        "pair": None,
        "trial": "0001__fno_m2x2_h4_l1__lr-0p001",
        "a0_id": "a" * 16,
        "branch_id": None,
    }
    completed = {"config": {"task": "transient_drying", "run": {"layout": layout}}}

    with pytest.raises(ValueError, match=r"Optuna trial.*no artifacts.*parent study.*training run"):
        artifact_generator._validate_transient_role_evidence(cast("Any", object()), completed=completed, role=cast("Any", object()))


@pytest.mark.usefixtures("unencoded_figures")
def test_saved_prediction_comparison_viewers_are_read_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interact with saved-payload comparison controls without writing any file."""
    import ipywidgets as widgets  # noqa: PLC0415
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from src import analysis  # noqa: PLC0415

    root = tmp_path / "saved-predictions"
    record = _cache_test_record(_CASE_ID, mode="autonomous_full", grid=transient_evaluation.GRID_SHAPE)
    static = record.static_conditioning.copy()
    static[artifact.STATIC_ORDER.index("rho_bu_dry")] = 100.0
    scalars = record.scalar_conditioning.copy()
    scalars[artifact.SCALAR_ORDER.index("f_surf")] = 0.25
    identity = dict(record.identity)
    identity["spatial_representation"] = _spatial_identity(static)
    record = replace(record, static_conditioning=static, scalar_conditioning=scalars, identity=identity).validated()
    metadata = transient_evaluation.production_frame((transient_evaluation.sequence_record("autonomous_full", "full"),), artifact_root=str(root))
    provenance = _cache_test_provenance()
    # The shared fixture keys timing evidence by the case ID "case"; bind it to this artifact's package case ID.
    fixture = json.loads(json.dumps(metadata.table.metadata.artifact_provenance).replace('"case"', json.dumps(_CASE_ID)))
    provenance["evaluation"].update(fixture["evaluation"])
    provenance["timing"] = fixture["timing"]
    provenance["dataset"].update(metadata.table.metadata.artifact_provenance["dataset"])
    statistics = artifact_generator._record_metric_statistics(record)
    artifact.write_transient_sequence_artifact(
        root,
        dataset_name="transient_dataset",
        dataset_role="id",
        records=(record,),
        provenance=provenance,
        metric_statistics={record.record_id: statistics},
    )
    index = artifact.load_transient_sequence_artifact_index(root)
    record_of_table = evaluation_tables.TransientEvaluationMetadata(
        artifact_provenance=snapshot_document(dict(index.provenance)),
        unavailable_horizons=tuple(index.unavailable_horizons),
        scaling_state=snapshot_document(transient_evaluation.scaling_state()),
        artifact_root=str(root),
    )
    saved = evaluation_tables.TransientEvaluationInput(evaluation_tables.TransientTable(index.frame, record_of_table), index)
    evaluation = transient_session.TransientEvaluationSession({"Saved model A ID": saved, "Saved model B ID": saved})
    before = {path.relative_to(tmp_path): common.serialization.file_sha256(path) for path in tmp_path.rglob("*") if path.is_file()}
    analysis.evaluation.panel.build_transient_panel(
        session=evaluation, comparison=True, sections=("runtime", "matched_stages"), training_histories=dict
    )
    monkeypatch.setattr(common.paths, "get_storage_root", lambda: tmp_path)
    export_state: dict[str, Any] = {"fig": None}
    viewer = analysis.evaluation.panel._make_transient_runtime_viewer(session=evaluation, kind="tradeoff", export_state=export_state)
    assert isinstance(viewer, analysis.ui.panel.ViewPanel)
    selector = cast("widgets.Box", viewer.rows[0]).children[0]
    assert isinstance(selector, widgets.Dropdown)
    for _label, value in selector.options:
        selector.value = value
        assert export_state["fig"] is not None
        assert len(export_state["fig"].axes[0].collections) == 2
    sample = analysis.evaluation.panel._make_transient_sample_viewer(
        session=evaluation,
        fields=analysis.evaluation.panel._transient_channel_fields(evaluation),
        comparison=True,
        export_state=export_state,
        export_plot_name="saved_sample",
        export_title="Saved prediction comparison",
    )
    assert isinstance(sample, analysis.ui.panel.ViewPanel)
    assert index.cache_size == 1
    after = {path.relative_to(tmp_path): common.serialization.file_sha256(path) for path in tmp_path.rglob("*") if path.is_file()}
    assert after == before  # Interacting neither writes figures nor changes scientific inputs.
    evaluation.close()
    plt.close("all")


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

    provenances = [{"evaluation": {"prediction_validity": _invalid_role_validity(valid=0, invalid=2)}}]
    assert validity_contract.invalid_prediction_note(provenances) == "valid 0 of 2"
    assert validity_contract.invalid_prediction_note([{"evaluation": {"prediction_validity": _invalid_role_validity(valid=2, invalid=0)}}]) is None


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
