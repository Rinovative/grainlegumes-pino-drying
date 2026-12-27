"""Publish and validate immutable transient teacher handoff snapshots.

Responsibilities:
  - Hard-link the selected Stage-A checkpoint and copy its scaling artifact into the snapshot
  - Bind the snapshot bytes and semantic compatibility evidence in a strict manifest
  - Validate target admission before any continuation state is restored

Design principles:
  - Publication uses a sibling temporary directory and atomic rename
  - The checkpoint link fails closed: a filesystem that cannot link publishes no snapshot instead of a second copy
  - Checkpoints are only ever replaced by rename, so a later best checkpoint of the source never changes the linked snapshot bytes
  - Existing snapshots are accepted only when byte-identical and valid
  - Compatibility separates scientific state from comparison execution policy; it binds the trained model steps
    ``data.time_steps_h``, so A0, B and A1 train on the same steps
  - The source A0's device is recorded, never required of B or A1: budgets count supervised transitions, not seconds

This module does NOT:
  - Construct models, fit scalers, or restore checkpoint state
  - Choose source runs or infer target budgets
  - Bind a B/A1 pair to one GPU model; the B receipt and run admission do

Notes:
  Snapshot layout:
    handoff/ beneath the source A0 run contains manifest.json,
    best_checkpoint.pt, and normalizer.pt. Publication hard-links the selected
    checkpoint and copies the fitted scaling artifact into a temporary sibling
    directory, then atomically renames that directory to publish the run-local
    snapshot.

"""

from __future__ import annotations

import copy
import json
import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src import common

HANDOFF_DIRECTORY = "handoff"
_MANIFEST_FILENAME = "manifest.json"
_CHECKPOINT_FILENAME = "best_checkpoint.pt"
_SCALING_FILENAME = "normalizer.pt"
_MANIFEST_KEYS = frozenset(
    {
        "source_run_name",
        "files",
        "scaling_semantic_digest",
        "task_contract_digest",
        "tensorizer_digest",
        "model_kind",
        "checkpoint_identity",
        "best_epoch",
        "global_step",
        "device",
        "compatibility",
        "target_reset_policy",
    }
)


def device_evidence(device: Mapping[str, Any]) -> dict[str, str | None]:
    """Return the exact device type and CUDA GPU model of a device record (a resolution or a runtime session)."""
    device_type = device.get("device_type")
    gpu_model = device.get("cuda_device_name")
    if (
        device_type not in {"cpu", "cuda"}
        or (device_type == "cuda" and (not isinstance(gpu_model, str) or not gpu_model))
        or (device_type == "cpu" and gpu_model is not None)
    ):
        msg = "Device evidence must be CPU or CUDA with an exact GPU model."
        raise ValueError(msg)
    return {"device_type": device_type, "cuda_device_name": gpu_model}


def compatibility_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract transient scientific compatibility while excluding comparison policy."""
    required = {"task", "task_contract", "model_inputs", "temporal", "model", "loss", "optimizer", "scheduler", "run", "data", "training"}
    missing = required.difference(config)
    if missing:
        msg = f"Transient handoff config lacks compatibility roots {sorted(missing)}."
        raise ValueError(msg)
    run = config["run"]
    training = config["training"]
    data = config["data"]
    if not all(isinstance(item, Mapping) for item in (run, training, data)):
        msg = "Transient handoff config run, data, and training must be mappings."
        raise TypeError(msg)
    if "time_steps_h" not in data:
        msg = "Transient handoff config lacks data.time_steps_h, which A0, B and A1 must share."
        raise ValueError(msg)
    return {
        "task": copy.deepcopy(config["task"]),
        "task_contract": copy.deepcopy(config["task_contract"]),
        "model_inputs": copy.deepcopy(config["model_inputs"]),
        "temporal": {key: copy.deepcopy(value) for key, value in config["temporal"].items() if key != "sampling"},
        "model": copy.deepcopy(config["model"]),
        "loss": copy.deepcopy(config["loss"]),
        "optimizer": copy.deepcopy(config["optimizer"]),
        "scheduler": copy.deepcopy(config["scheduler"]),
        "deterministic": copy.deepcopy(run.get("deterministic")),
        "seed": copy.deepcopy(run.get("seed")),
        "datasets": {
            "train_dataset": copy.deepcopy(data.get("train_dataset")),
            "material_ood_datasets": copy.deepcopy(data.get("material_ood_datasets")),
        },
        "time_steps_h": copy.deepcopy(data["time_steps_h"]),
    }


def publish_stage_a_handoff(
    run_dir: Path | str,
    *,
    source_run_name: str,
    checkpoint_identity: Mapping[str, Any],
    best_epoch: int,
    global_step: int,
    scaling_semantic_digest: str,
    task_contract_digest: str,
    tensorizer_digest: str,
    model_kind: str,
    device: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically publish one immutable Stage-A best-state handoff snapshot."""
    source = Path(run_dir)
    checkpoint = common.paths.resolve_best_checkpoint_file(source)
    scaling = common.paths.resolve_normalizer_path(source)
    if not checkpoint.is_file() or not scaling.is_file():
        msg = "Stage-A handoff requires selected best_checkpoint.pt and normalizer.pt."
        raise FileNotFoundError(msg)
    if not isinstance(source_run_name, str) or not source_run_name:
        msg = "source_run_name must be non-empty."
        raise ValueError(msg)
    if not isinstance(best_epoch, int) or best_epoch < 1 or not isinstance(global_step, int) or global_step < 0:
        msg = "Stage-A handoff best epoch and global step are invalid."
        raise ValueError(msg)
    manifest: dict[str, Any] = {
        "source_run_name": source_run_name,
        "files": {
            "checkpoint": {"filename": _CHECKPOINT_FILENAME, "sha256": common.serialization.file_sha256(checkpoint)},
            "scaling": {"filename": _SCALING_FILENAME, "sha256": common.serialization.file_sha256(scaling)},
        },
        "scaling_semantic_digest": scaling_semantic_digest,
        "task_contract_digest": task_contract_digest,
        "tensorizer_digest": tensorizer_digest,
        "model_kind": model_kind,
        "checkpoint_identity": copy.deepcopy(dict(checkpoint_identity)),
        "best_epoch": best_epoch,
        "global_step": global_step,
        "device": device_evidence(device),
        "compatibility": compatibility_payload(config),
        "target_reset_policy": {"adapter": "fresh", "selection": "fresh", "global_step": "fresh", "history": "fresh"},
    }
    destination = source / HANDOFF_DIRECTORY
    if destination.exists():
        existing = validate_stage_a_handoff(destination, target_config=config, expected_source_run_name=source_run_name)
        if existing["files"] != manifest["files"]:
            msg = "Existing Stage-A handoff is not byte-identical to the selected source artifacts."
            raise FileExistsError(msg)
        return existing
    temporary = source / f".{HANDOFF_DIRECTORY}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        os.link(checkpoint, temporary / _CHECKPOINT_FILENAME)
        shutil.copyfile(scaling, temporary / _SCALING_FILENAME)
        common.serialization.atomic_write_json(temporary / _MANIFEST_FILENAME, manifest)
        temporary.replace(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return manifest


def _validated_manifest(manifest_path: Path, *, files: Mapping[str, Path], target_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a manifest whose listed ``files`` match its digests and whose science is the target's; the one validation of both readers."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != _MANIFEST_KEYS:
        msg = "Transient handoff manifest schema is invalid."
        raise ValueError(msg)
    for name, path in files.items():
        if common.serialization.file_sha256(path) != manifest["files"][name]["sha256"]:
            msg = f"Transient handoff {name} bytes do not match its manifest."
            raise ValueError(msg)
    if manifest["compatibility"] != compatibility_payload(target_config):
        msg = "Transient handoff is scientifically incompatible with the target configuration."
        raise ValueError(msg)
    return manifest


def validate_local_teacher_handoff(
    manifest_path: Path | str,
    *,
    local_normalizer_path: Path | str,
    target_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a target-local teacher identity without reopening its source run."""
    return _validated_manifest(Path(manifest_path), files={"scaling": Path(local_normalizer_path)}, target_config=target_config)


def validate_stage_a_handoff(
    handoff_dir: Path | str,
    *,
    target_config: Mapping[str, Any],
    expected_source_run_name: str | None = None,
) -> dict[str, Any]:
    """Validate a published snapshot's bytes, its source run and its scientific compatibility."""
    path = Path(handoff_dir)
    manifest = _validated_manifest(
        path / _MANIFEST_FILENAME,
        files={"checkpoint": path / _CHECKPOINT_FILENAME, "scaling": path / _SCALING_FILENAME},
        target_config=target_config,
    )
    if expected_source_run_name is not None and manifest["source_run_name"] != expected_source_run_name:
        msg = "Transient handoff source run name disagrees with target configuration."
        raise ValueError(msg)
    return manifest
