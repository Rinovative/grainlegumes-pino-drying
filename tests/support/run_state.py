"""Publish metadata-only existing-run state for admission tests, simulate later training-code changes and resume the training loop.

Responsibilities:
  - Write the config, summary and placeholder files that read-only run admission inspects
  - Build a complete checkpoint identity that a summary records for its producer
  - Replace one task's training projection, as if its training code had changed after a run recorded it
  - Restore a last checkpoint into a training loop's components and continue it, as an attempt does

Design principles:
  - Placeholders are empty files, so admission sees existing state without any trained weights
  - Code drift is simulated through the declared projection only, so every owner that reads it sees the same change

This module does NOT:
  - Build models or data, validate checkpoints or allocate registry entries
"""

from __future__ import annotations

import hashlib
import random
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from src import common, experiments, learning

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import pytest


def drift_training_code(monkeypatch: pytest.MonkeyPatch, task: str) -> None:
    """Make the running training digest of ``task`` differ from every digest a run recorded before this call."""
    checkpoint = learning.training.checkpoint
    drifted = common.code_identity.CodeProjection(name=checkpoint.TRAINING_PROJECTIONS[task].name, files=("common/common_names.py",))
    monkeypatch.setitem(checkpoint.TRAINING_PROJECTIONS, task, drifted)
    # a process computes each digest once, so the changed code needs a function without the earlier result
    monkeypatch.setattr(checkpoint, "scientific_implementation_digest", checkpoint.scientific_implementation_digest.__wrapped__)


def resume_training(**arguments: Any) -> dict[str, Any]:
    """
    Continue the training loop of ``arguments`` from the last checkpoint in its ``save_dir``.

    Like an attempt it loads and restores the checkpoint once, and the global random streams move before the loop starts.
    """
    payload = torch.load(arguments["save_dir"] / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    part = next(part for part in arguments["parts"] if part.name == payload["training_part"])
    learning.training.checkpoint.restore_checkpoint(
        payload,
        expected_identity=arguments["checkpoint_identity"],
        model=arguments["model"],
        optimizer=arguments["optimizer"],
        scheduler=part.scheduler,
        loss=arguments["train_loss"],
        train_loader=part.loader,
        budget=arguments["budget"],
        adapter=arguments.get("adapter"),
        weight_average=arguments.get("weight_average"),
    )
    random.seed(0)
    np.random.seed(0)  # noqa: NPY002 -- the legacy global state a checkpoint holds
    torch.manual_seed(0)
    return learning.training.loop.train_loop(**arguments, resume_from=payload)


def producer_identity(task: str = "steady_flow", *, numerical_environment: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a complete checkpoint identity of one synthetic run, produced in ``numerical_environment`` or else the running one."""

    def digest(label: str) -> str:
        return hashlib.sha256(f"{task}:{label}".encode()).hexdigest()

    roles = ("train", "validation", "id_test", "material_ood", "parameter_ood")
    return {
        "identity_contract_sha256": learning.training.checkpoint.TRAINING_IDENTITY_CONTRACT_DIGEST,
        "task": task,
        "task_contract_digest": digest("task"),
        "effective_config_digest": digest("config"),
        "dataset_ids": {"train": "train-dataset", "material_ood": digest("material-ood-ids"), "parameter_ood": digest("parameter-ood-ids")},
        "dataset_fingerprints": {role: digest(f"{role}-dataset") for role in ("train", "material_ood", "parameter_ood")},
        "split_contract_digest": digest("split"),
        "split_membership_digests": {role: digest(f"{role}-membership") for role in roles},
        "normalizer_sha256": digest("normalizer"),
        "numerical_environment": dict(numerical_environment or learning.training.checkpoint.numerical_environment_identity()),
        "objective": {"id": "mse", "kind": "mse", "space": "normalized", "fields": ["p"], "reduction": "element_mean", "direction": "minimize"},
    }


def write_lightweight_run_state(
    run_dir: Path,
    config: dict[str, Any],
    *,
    status: str,
    completed_epoch: int,
    include_best: bool = True,
) -> None:
    """Publish only metadata and placeholder state needed by read-only admission inspection; the attempt history is a fresh run's."""
    run_dir.mkdir(parents=True)
    experiments.config.loader.save_yaml(config, common.paths.resolve_run_config_path(run_dir))
    common.serialization.atomic_write_json(
        common.paths.resolve_run_summary_path(run_dir),
        {
            "status": status,
            "completed_epoch": completed_epoch,
            "runtime_sessions": [],
            "duration_contract": experiments.run.RUN_DURATION_CONTRACT,
        },
    )
    common.paths.resolve_split_indices_path(run_dir).touch()
    common.paths.resolve_normalizer_path(run_dir).touch()
    common.paths.resolve_last_checkpoint_file(run_dir).touch()
    if include_best:
        common.paths.resolve_best_checkpoint_file(run_dir).touch()
