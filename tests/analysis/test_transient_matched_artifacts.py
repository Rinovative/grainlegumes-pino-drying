"""Bind matched transient artifacts to the real A0 parent and B supervised-transition receipt.

Responsibilities:
  - Check semantic parent digests, distinct A1 lineage, and live budget-receipt admission

Design principles:
  - Cached artifacts remain bound to immutable matched-compute evidence

This module does NOT:
  - Allocate A1 budgets or execute matched training
"""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
import yaml

from src import common
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.artifacts import analysis_artifact_transient as artifact
from src.experiments import experiments_matched_budget as matched_budget
from src.experiments import experiments_run_identity as run_identity
from src.learning.transient.learning_transient_handoff import HANDOFF_DIRECTORY

if TYPE_CHECKING:
    from pathlib import Path

    from src.analysis.evaluation.evaluation_transient_artifact import TransientSequenceArtifactIndex


def _transition_budget(total: int, spent: int) -> dict[str, Any]:
    """Return one completed B or A1 budget in supervised transitions."""
    return {
        "unit": "supervised_transitions",
        "total": total,
        "units": 6,
        "supervised_transitions": spent,
        "train_seconds": 2.5,
        "validated_point": 20,
        "skipped_points": [],
    }


def _matched_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    output_root = tmp_path / "outputs"
    pair = "b-a1__rollout-1__lrs-1"
    group = output_root / "transient_drying" / "dataset" / "matched" / "fno_m2x2_h4_l1" / "seed-9__ep-3__k-2__sch-cosine"
    branch = group / pair
    runs = {"a0": group / "a0", "b": branch / "b", "a1": branch / "a1"}
    for path in runs.values():
        path.mkdir(parents=True)
    monkeypatch.setattr(
        artifact.learning.training.checkpoint,
        "config_digest",
        lambda config: common.serialization.canonical_json_sha256({"arm": config["training"]["comparison_arm"]}),
    )

    def config(arm: str) -> dict[str, Any]:
        return {
            "task": "transient_drying",
            "run": {
                "name": arm,
                "seed": 9,
                "layout": {
                    "task": "transient_drying",
                    "dataset": "dataset",
                    "family": "matched",
                    "config_name": "fno_m2x2_h4_l1",
                    "model_label": "fno_m2x2_h4_l1",
                    "seed": 9,
                    "revision": None,
                    "budget_epochs": 3,
                    "units_per_update": 2,
                    "schedule": "cosine",
                    "stage": arm,
                    "pair": None if arm == "a0" else pair,
                    "trial": None,
                    "a0_id": "a" * 16,
                    "branch_id": None if arm == "a0" else "b" * 16,
                },
            },
            "paths": {"output_root": str(output_root)},
            "data": {
                "train_dataset": "dataset",
                "spatial_stride": 1,
                "time_steps_h": [1.0],
                "material_ood_datasets": [],
            },
            "model_inputs": {"pressure": True, "equilibrium_distance": False, "kinetics": "drawn"},
            "temporal": {"temporal_conditioning": {"kind": "normalized_current_time"}},
            "model": {"kind": "fno", "params": {"n_modes": [2, 2], "hidden_channels": 4, "n_layers": 1}},
            "evaluation": {"objective": {"id": "objective"}},
            "training": {
                "stage": "b" if arm == "b" else "a",
                "comparison_arm": arm,
                "matched_a1_b": {"role": arm, "initialization": "a0_best_full_common_fresh_controller"},
                "teacher_handoff": None if arm == "a0" else {"source_run_name": "a0"},
            },
        }

    configs = {arm: config(arm) for arm in runs}
    monkeypatch.setattr(run_identity.config_loader, "validate_resolved_config", lambda config: config)
    payload: dict[str, Any] = {
        "schema_kind": run_identity.EXPERIMENT_RECORD_SCHEMA_KIND,
        "task": "transient_drying",
        "parent_label": "matched-parent",
        "layout": configs["b"]["run"]["layout"],
        "seed": 9,
        "authored_config": {},
        "dataset_identity": {},
        "topology": "a0_to_b_and_a1",
        "children": {
            f"stage_{arm}": {
                "path": "../a0" if arm == "a0" else arm,
                "run_name": arm,
                "semantic_config_sha256": artifact.learning.training.checkpoint.config_digest(configs[arm]),
            }
            for arm in runs
        },
        "handoff": {"source_run_name": "a0", "target_run_names": ["b", "a1"]},
    }
    identity_payload = {key: value for key, value in payload.items() if key != "authored_config"}
    record = {
        **payload,
        "parent_identity_sha256": common.serialization.canonical_json_sha256(identity_payload),
        "source_repository": {"commit": None, "dirty": None},
    }
    marker = run_identity.experiment_record_path(record, output_root=output_root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(record), encoding="utf-8")
    manifest = runs["a0"] / HANDOFF_DIRECTORY / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"source_run_name": "a0", "files": {"checkpoint": {"sha256": "a" * 64}}}), encoding="utf-8")
    b_summary = {
        "status": "completed",
        "runtime_sessions": [{"device_type": "cuda", "cuda_device_name": "NVIDIA RTX 6000 Ada Generation"}],
        "terminal_controller": {"post_handoff_optimizer_steps": 4},
        "training_outcome": {"status": "completed", "budget_progress": 1.0, "eligible_points": 1, "divergence": None},
        "terminal_budget": _transition_budget(10, 12),
        "terminal_epoch": 2,
        "best_epoch": 2,
        "best_checkpoint_sha256": "b" * 64,
        "last_checkpoint_sha256": "c" * 64,
    }
    receipt = matched_budget.build_b_receipt(
        parent_identity_sha256=record["parent_identity_sha256"],
        a0_handoff_sha256=common.serialization.file_sha256(manifest),
        b_config=configs["b"],
        b_summary=b_summary,
        budget=artifact.learning.training.budget.StageBudget(**b_summary["terminal_budget"]),
        validations=[{"validation/point": 20.0, "budget/supervised_transitions": 12.0}],
    )
    matched_budget.publish_b_receipt(runs["b"], receipt)
    parent = {"source_run_name": "a0", "source_checkpoint_sha256": "a" * 64}
    completed: dict[str, dict[str, Any]] = {}
    for arm in ("b", "a1"):
        planned, actual = (10, 12) if arm == "b" else (12, 13)
        controller = {
            "arm": arm.upper(),
            "stage": "stage_b_self_fed" if arm == "b" else "stage_a_teacher_forcing",
            "teacher_handoff": parent,
            "matched_receipt_sha256": receipt["receipt_sha256"] if arm == "a1" else None,
            "best_within_budget_epoch": 1,
        }
        completed[arm] = {
            "run_dir": runs[arm],
            "scientific_run_name": arm,
            "config": configs[arm],
            "summary": {
                "run_identity": {"parent_label": "matched-parent"},
                "terminal_controller": controller,
                # Only B draws rollout horizons, so only B records a terminal curriculum.
                **({"terminal_curriculum": {"stage": 1}} if arm == "b" else {}),
                "training_outcome": {"status": "completed", "budget_progress": 1.0, "eligible_points": 1, "divergence": None},
            },
            "last_checkpoint": {"adapter_state_dict": {"controller": controller}, "budget_state_dict": _transition_budget(planned, actual)},
            "selected_checkpoint_sha256": "b" * 64 if arm == "b" else "d" * 64,
            "selected_checkpoint_epoch": 2,
            "normalizer_sha256": "e" * 64,
            "effective_config_digest": "f" * 64,
            "checkpoint_identity": {"effective_config_digest": artifact.learning.training.checkpoint.config_digest(configs[arm])},
        }
    return completed, receipt


def _persist_portable_siblings(completed: dict[str, dict[str, Any]]) -> None:
    """Write the config and summary of A0, B and A1 as a container saved them, with an output root that this storage does not have."""
    b_run = completed["b"]["run_dir"]
    for arm in ("a0", "b", "a1"):
        run = b_run.parent.parent / "a0" if arm == "a0" else b_run.parent / arm
        config = deepcopy(completed["b" if arm == "a0" else arm]["config"])
        config["run"]["name"] = config["run"]["layout"]["stage"] = config["training"]["comparison_arm"] = arm
        if arm == "a0":
            config["run"]["layout"].update(branch_id=None, pair=None)
        config["paths"] = {"output_root": "/workspace/storage/03_experiments"}
        (run / "config.yaml").write_text(yaml.safe_dump(config))
        common.serialization.atomic_write_json(
            run / "summary.json",
            {
                "status": "completed",
                "config_sha256": common.serialization.file_sha256(run / "config.yaml"),
                "checkpoint_identity": {"effective_config_digest": artifact.learning.training.checkpoint.config_digest(config)},
            },
        )


def test_current_parent_binds_semantic_digest_without_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind the saved semantic child digest independently of current Training source."""
    completed, receipt = _matched_context(tmp_path, monkeypatch)
    monkeypatch.setattr(
        artifact.learning.training.checkpoint,
        "config_digest",
        lambda _config: pytest.fail("Saved parent binding must not regenerate current Training identity"),
    )
    parent = artifact._parent_experiment_evidence(completed["a1"])
    assert parent["parent_identity_sha256"] == receipt["parent_identity_sha256"]
    assert parent["kind"] == "grouped"
    changed = deepcopy(completed["a1"])
    changed["checkpoint_identity"]["effective_config_digest"] = "0" * 64
    with pytest.raises(ValueError, match="child identity"):
        artifact._parent_experiment_evidence(changed)


def test_a1_lineage_preserves_distinct_arm_and_actual_b_receipt_in_a_moved_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Persist distinct A1 lineage backed by B's exact committed receipt, read through sibling runs whose configs name another output root."""
    completed, receipt = _matched_context(tmp_path, monkeypatch)
    _persist_portable_siblings(completed)
    b = artifact._lineage(completed["b"])
    a1 = artifact._lineage(completed["a1"])
    assert b["stage_identity"] == {"stage": "b", "comparison_arm": "b"}
    assert a1["stage_identity"] == {"stage": "a", "comparison_arm": "a1"}
    assert (b["curriculum_identity"], a1["curriculum_identity"]) == ({"stage": 1}, None)
    assert b["matched_compute_manifest"]["b_train_budget_receipt"] == receipt
    assert a1["matched_compute_manifest"]["b_train_budget_receipt"] == receipt
    assert a1["matched_compute_manifest"]["parent_experiment_sha256"] == receipt["parent_identity_sha256"]
    assert a1["training_strategy"] == "teacher_forced_matched_supervised_transitions"
    assert b["parent_checkpoint"] == a1["parent_checkpoint"]

    changed = deepcopy(completed["a1"])
    changed["summary"]["terminal_controller"]["matched_receipt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="immutable B receipt"):
        artifact._lineage(changed)


def test_cached_a1_lineage_rechecks_live_immutable_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Revalidate receipt-backed lineage before admitting a cached artifact."""
    completed, _receipt = _matched_context(tmp_path, monkeypatch)
    a1 = completed["a1"]
    role = artifact_plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="dataset",
        source_dataset_ids=("dataset",),
        source_identities=({"dataset_id": "dataset"},),
        case_ids_by_source=(("case",),),
        membership_digests=("a" * 64,),
    )
    loaded = SimpleNamespace(
        dataset_name="dataset",
        dataset_role="id",
        provenance={
            "dataset": role.dataset_provenance(),
            "run": artifact._run_provenance(a1),
            "lineage": artifact._lineage(a1),
        },
    )

    class ReachedSpatialError(Exception):
        pass

    def spatial(*_args: object, **_kwargs: object) -> None:
        raise ReachedSpatialError

    monkeypatch.setattr(artifact, "_role_spatial_shapes", spatial)
    with pytest.raises(ReachedSpatialError):
        artifact._validate_transient_role_evidence(cast("TransientSequenceArtifactIndex", loaded), completed=a1, role=role)
    loaded.provenance["lineage"]["matched_compute_manifest"]["b_train_budget_receipt"]["supervised_transitions"] = 99
    with pytest.raises(ValueError, match="lineage is stale"):
        artifact._validate_transient_role_evidence(cast("TransientSequenceArtifactIndex", loaded), completed=a1, role=role)
