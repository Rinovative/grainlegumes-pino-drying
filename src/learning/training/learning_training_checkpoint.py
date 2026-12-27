"""Persist and restore exact training checkpoints at admitted continuation boundaries.

Responsibilities:
  - Define the current checkpoint schema and run-identity binding
  - Capture model, optimizer, schedule, loss, RNG, unit sampler, stage budget, and optional adapter and weight-average state
  - Name the weights a best checkpoint holds, the current or the averaged ones
  - Decide from the admitted config whether a run's best keeps the full training state
  - Keep schedule state out of a teacher handoff source, so a continuation inherits only optimizer state
  - Validate a checkpoint's kind, role, key set and identity before mutating runtime objects
  - Admit a checkpoint only in the numerical environment it was produced in, a continuation source in its SIF too
    (native only natively) while reading admits a native and a container checkpoint alike, and refuse another
    environment as an environment error when every other identity field matches
  - Carry the committed training-work counts across resume
  - Record a stage's divergence in its terminal last checkpoint, so a resume finalizes it instead of training on
  - Publish best and last checkpoints through atomic replacement, a new best together with its last; a failed write
    before their renames keeps the previous pair and stays an ``OSError``, also one torch hides in its archive writer
  - Declare the per-task model projection and the training projection that includes it
  - Bind run identity to the producer digests a resolved config records, never to the running code

Design principles:
  - ``last_checkpoint.pt`` is the only continuation source and always carries the full state
  - ``best_checkpoint.pt`` is the inference and artifact source; it carries the full state only
    as the matched-A0 teacher handoff source and evaluation state otherwise
  - Resume continues at the saved update-group boundary, an epoch end or inside an epoch
  - :func:`make_checkpoint` alone writes the content; a reader checks what binds it to the run, not each value again
  - Missing, extra, or mismatched state fails closed before runtime restoration; a failed restore ends the attempt

This module does NOT:
  - Allocate run directories, choose resume policy, or validate mutable run status
  - Construct models, optimizers, schedulers, losses, or dataloaders
  - Repair or reinterpret malformed checkpoints
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import random
import sys
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np
import torch
from torch import nn

from src import common, datasets

from . import learning_training_budget as budget_state

if TYPE_CHECKING:
    from torch.optim.optimizer import Optimizer
    from torch.optim.swa_utils import AveragedModel
    from torch.utils.data import DataLoader

    from .learning_training_budget import StageBudget

CheckpointRole = Literal["best", "last"]
CheckpointPayloadKind = Literal["full", "evaluation"]
CHECKPOINT_SCHEMA_KIND = "experiment_training_checkpoint_v2"
_SHA256_LENGTH: Final = 64
_CHECKPOINT_IDENTITY_KEYS: Final = frozenset(
    {
        "identity_contract_sha256",
        "task",
        "task_contract_digest",
        "effective_config_digest",
        "dataset_ids",
        "dataset_fingerprints",
        "split_contract_digest",
        "split_membership_digests",
        "normalizer_sha256",
        "numerical_environment",
        "objective",
    }
)
_NUMERICAL_ENVIRONMENT_KEYS: Final = frozenset(
    {
        "python",
        "numpy",
        "torch",
        "neuraloperator",
        "scipy",
        "h5py",
        "torch_cuda_build",
        "neuraloperator_implementation_sha256",
        "sif_sha256",
    }
)
_TRAINING_IDENTITY_CONTRACT: Final = {
    "schema_kind": "training_semantic_identity",
    "model_construction": "resolved_model_kind_and_parameters",
    "loss_construction": "resolved_data_and_physics_loss",
    # The budget belongs to the identity: a run is never extended, so resume and identity are one digest.
    "optimization": "resolved_optimizer_scheduler_and_training_including_budget",
    "preprocessing": "fitted_normalizer_artifact_sha256",
    "selection": "resolved_evaluation_objective_and_ordered_split",
    # The evaluation gate: runs of the earlier protocol, whose training also evaluated OOD, carry another digest.
    "held_out_evaluation": "never_in_training_or_tuning; id_test_and_ood_only_through_the_explicit_artifacts_call",
}
TRAINING_IDENTITY_CONTRACT_DIGEST: Final = common.serialization.canonical_json_sha256(_TRAINING_IDENTITY_CONTRACT)
_CONFIG_SEMANTIC_ROOT_KEYS: Final = frozenset(
    {
        "task",
        "task_contract",
        "producer",
        "run",
        "data",
        "model",
        "loss",
        "evaluation",
        "optimizer",
        "scheduler",
        "training",
    }
)
_CONFIG_PROVENANCE_ROOT_KEYS: Final = frozenset({"paths", "tracking"})
_RUN_SEMANTIC_KEYS: Final = frozenset({"seed", "deterministic"})
_RUN_PROVENANCE_KEYS: Final = frozenset({"device", "name", "revision", "layout"})
_DATA_SEMANTIC_KEYS: Final = frozenset({"train_dataset", "train_subset", "material_ood_datasets", "spatial_stride", "mirror"})
# A steady run also learns relative to its flow reference and from its inlet form, a transient one on its model steps: another value, another run.
_STEADY_DATA_SEMANTIC_KEYS: Final = _DATA_SEMANTIC_KEYS | {"flow_reference", "inlet_pressure"}
_TRANSIENT_DATA_SEMANTIC_KEYS: Final = _DATA_SEMANTIC_KEYS | {"time_steps_h"}
# Evaluation accumulates sufficient statistics over the whole role, so its batch size changes no selected value.
_DATA_EXECUTION_KEYS: Final = frozenset({"evaluation_batch_size", "num_workers", "pin_memory", "persistent_workers"})
PRODUCER_KEYS: Final = frozenset({"training_sha256", "model_sha256"})
_MODEL_DIRECTORIES: Final = ("datasets/contracts", "datasets/preprocessing", "datasets/runtime")
_MODEL_FILES: Final = (
    "common/common_code_identity.py",
    "common/common_serialization.py",
    "datasets/packages/dataset_packages_manifest.py",
    "domain/tasks/domain_task_registry.py",
    "domain/tasks/domain_task_spec.py",
    "generation/contracts/generation_contracts_descriptors.py",
    "generation/contracts/generation_contracts_materials.py",
    "generation/contracts/generation_contracts_porosity.py",
    "generation/contracts/generation_contracts_profiles.py",
    "generation/contracts/generation_contracts_registry.py",
    "generation/contracts/generation_contracts_vocabulary.py",
    "learning/models/learning_models_factory.py",
    "learning/models/learning_models_spectral.py",
)
_MODEL_EXEMPTIONS: Final = {
    "datasets/packages/dataset_packages_builder.py": "Dataset publication is bound by the Dataset content identity",
    "datasets/packages/dataset_packages_reproduction.py": "Dataset producer evidence is validated as evidence, not used for prediction",
    "datasets/packages/dataset_packages_selection.py": "Dataset membership is bound by the Dataset content identity",
    "generation/cases/generation_cases_config.py": "Generation config reaches a model only through Dataset content",
    "generation/contracts/generation_contracts_source.py": "producer provenance capture, not prediction",
    "learning/learning_device.py": "device choice; the numerical environment is bound separately",
    "learning/learning_device_policy.py": "device choice; the numerical environment is bound separately",
}
_STEADY_REFERENCE_EXEMPTION: Final = "steady inlet-pressure and permeability reference of the shared scaling, reached only by steady encoding"
MODEL_PROJECTIONS: Final[dict[str, common.code_identity.CodeProjection]] = {
    "steady_flow": common.code_identity.CodeProjection(
        name="model_steady_flow",
        directories=_MODEL_DIRECTORIES,
        files=(
            *_MODEL_FILES,
            # The steady scaling divides by the mean inlet pressure and reference permeability that the Brinkman module defines.
            "domain/physics/domain_physics_boundary.py",
            "domain/physics/domain_physics_brinkman.py",
            "domain/physics/domain_physics_contracts.py",
            "domain/physics/domain_physics_derivatives.py",
            "domain/tasks/domain_task_steady_flow.py",
        ),
        excluded_markers=("transient",),
        exemptions={
            **_MODEL_EXEMPTIONS,
            "learning/models/learning_models_rno_cell.py": "transient-only RNO cell, reached through the model factory's kind dispatch",
            "learning/models/learning_models_urno.py": "transient-only U-RNO, reached through the model factory's kind dispatch",
        },
    ),
    "transient_drying": common.code_identity.CodeProjection(
        name="model_transient_drying",
        directories=_MODEL_DIRECTORIES,
        files=(
            *_MODEL_FILES,
            "datasets/packages/dataset_packages_trajectory.py",
            "datasets/packages/dataset_packages_transient_shards.py",
            "domain/domain_moisture.py",
            "domain/domain_time_axis.py",
            "domain/tasks/domain_task_transient_drying.py",
            "learning/learning_temporal.py",
            "learning/models/learning_models_rno_cell.py",
            "learning/models/learning_models_urno.py",
            "learning/transient/learning_transient_contracts.py",
            "learning/transient/learning_transient_rollout.py",
            "learning/transient/learning_transient_scaling.py",
            "learning/transient/learning_transient_tensorizer.py",
        ),
        excluded_markers=("steady", "_pino"),
        exemptions={**_MODEL_EXEMPTIONS, "domain/physics/domain_physics_brinkman.py": _STEADY_REFERENCE_EXEMPTION},
    ),
}
_TRAINING_DIRECTORIES: Final = ("learning/losses", "learning/metrics", "learning/models", "learning/training")
_TRAINING_FILES: Final = (
    "common/common_random.py",
    "datasets/packages/dataset_packages_reproduction.py",
    "experiments/config/experiments_config_loader.py",
    "experiments/experiments_run.py",
)
_TRAINING_EXEMPTIONS: Final = {
    "datasets/packages/dataset_packages_builder.py": "Dataset publication is bound by the Dataset content identity",
    "datasets/packages/dataset_packages_selection.py": "Dataset membership is bound by the Dataset content identity",
    "experiments/config/experiments_config_defaults.py": "config defaults act through the resolved-config identity",
    "experiments/config/experiments_config_naming.py": "naming acts through the resolved-config identity",
    "experiments/config/experiments_config_transient_plan.py": "matched-plan config acts through the resolved-config identity",
    "generation/cases/generation_cases_config.py": "Generation config reaches training only through Dataset content",
    "generation/contracts/generation_contracts_source.py": "producer provenance capture, not training computation",
    "learning/learning_device.py": "device choice; the numerical environment is bound separately",
    "learning/learning_device_policy.py": "device choice; the numerical environment is bound separately",
}
TRAINING_PROJECTIONS: Final[dict[str, common.code_identity.CodeProjection]] = {
    "steady_flow": common.code_identity.CodeProjection(
        name="training_steady_flow",
        directories=(*_TRAINING_DIRECTORIES, "domain/physics"),
        files=_TRAINING_FILES,
        excluded_markers=("transient",),
        exemptions={
            **_TRAINING_EXEMPTIONS,
            "experiments/experiments_matched_budget.py": "transient matched-budget protocol, reached through the run module dispatch",
            "learning/learning_temporal.py": "transient time-conditioning contract, reached through the loader's transient config validation",
            "domain/domain_time_axis.py": "transient model-step tolerance, reached through the loader's config validation and the loop's step check",
            "domain/domain_moisture.py": "transient recorded laws, reached through the fixed-value reader of the transient physics loss",
        },
        includes=(MODEL_PROJECTIONS["steady_flow"],),
    ),
    "transient_drying": common.code_identity.CodeProjection(
        name="training_transient_drying",
        directories=(*_TRAINING_DIRECTORIES, "learning/transient"),
        files=(
            *_TRAINING_FILES,
            "domain/domain_moist_air.py",
            "domain/physics/domain_physics_contracts.py",
            "domain/physics/domain_physics_derivatives.py",
            "domain/physics/domain_physics_transient_drying.py",
            "experiments/experiments_matched_budget.py",
        ),
        excluded_markers=("steady", "_pino"),
        exemptions={**_TRAINING_EXEMPTIONS, "domain/physics/domain_physics_brinkman.py": _STEADY_REFERENCE_EXEMPTION},
        includes=(MODEL_PROJECTIONS["transient_drying"],),
    ),
}
_NEURALOPERATOR_PROJECTION: Final = common.code_identity.CodeProjection(name="neuraloperator", directories=(".",))
_CHECKPOINT_KEYS = frozenset(
    {
        "schema_kind",
        "checkpoint_role",
        "payload_kind",
        "identity",
        "completed_epoch",
        "next_epoch",
        "global_step",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "loss_state_dict",
        "best_metric",
        "best_epoch",
        "best_weights",
        "objective_history",
        "python_rng_state",
        "numpy_rng_state",
        "torch_cpu_rng_state",
        "torch_cuda_rng_states",
        "train_sampler_state_dict",
        "training_work",
        "budget_state_dict",
        "divergence",
        "weight_average_state_dict",
    }
)
# Committed optimizer groups, supervised predictions with a gradient, units, and distinct cases summed over updates.
TRAINING_WORK_KEYS: Final = frozenset({"optimizer_steps", "gradient_predictions", "units", "update_distinct_cases"})
# Only a full payload continues optimization. An evaluation payload keeps the remaining keys:
# completed_epoch and global_step are then the epoch (possibly a budget-ended partial one) and
# the optimizer step at which its best was evaluated, never a continuation boundary.
_CONTINUATION_KEYS: Final = frozenset(
    {
        "next_epoch",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "python_rng_state",
        "numpy_rng_state",
        "torch_cpu_rng_state",
        "torch_cuda_rng_states",
        "train_sampler_state_dict",
        "divergence",
        "weight_average_state_dict",
    }
)


class ResumeEnvironmentError(ValueError):
    """Refuse a checkpoint in another numerical environment than its producing one, which admits it; resuming binds the image too."""


def _selected_config_mapping(
    value: Any,
    *,
    semantic_keys: frozenset[str],
    ignored_keys: frozenset[str],
    label: str,
) -> dict[str, Any]:
    """Select declared semantic fields and reject unclassified config keys."""
    if not isinstance(value, Mapping):
        message = f"Training identity {label} must be a mapping."
        raise TypeError(message)
    unknown = sorted(set(value).difference(semantic_keys | ignored_keys))
    missing = sorted(semantic_keys.difference(value))
    if missing or unknown:
        message = f"Training identity {label} fields are unclassified: missing={missing}, unknown={unknown}."
        raise ValueError(message)
    return {key: copy.deepcopy(value[key]) for key in sorted(semantic_keys)}


def scientific_implementation_digest(task_id: str) -> str:
    """Bind the declared task-owned training implementation, excluding presentation.

    The task's training projection is its model projection plus the loss, metric,
    model-naming and training packages, the task's other training machinery and the
    shared run and loader modules; files owned by the other task do not participate.
    A changed digest detects changed implementation, without proving mathematical
    nonequivalence or completeness; the projection tests classify every static
    import of a member. The shared run and loader modules execute scientific choices
    and are hashed conservatively in full, so unrelated edits within those two
    modules may also invalidate compatibility. Separate CLI, Analysis and
    documentation modules remain outside this projection.

    Raises
    ------
    ValueError
        If ``task_id`` has no declared training projection.

    """
    projection = TRAINING_PROJECTIONS.get(task_id)
    if projection is None:
        message = f"No training implementation projection is declared for task {task_id!r}."
        raise ValueError(message)
    return projection.sha256()


def model_implementation_digest(task_id: str) -> str:
    """Bind the code that turns persisted weights and fitted scaling into predictions of one task.

    The task's model projection names the Dataset contracts, preprocessing and runtime
    readers with their scaling fit callers, the Generation interpretation contracts,
    the model factory and the task's tensorizer and rollout files; losses, metrics and
    the training lifecycle do not participate. The training projection includes it.

    Raises
    ------
    ValueError
        If ``task_id`` has no declared model projection.

    """
    projection = MODEL_PROJECTIONS.get(task_id)
    if projection is None:
        message = f"No model implementation projection is declared for task {task_id!r}."
        raise ValueError(message)
    return projection.sha256()


def effective_config_identity_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return positive model-training dependencies without paths or reporting.

    The implementation identity is the config's recorded ``producer`` evidence, never
    the running code, so a persisted config keeps its identity under later code changes.
    The budget, k and the schedule belong to it, so a resume continues exactly this
    identity and another budget is another run. A matched B or A1 also binds the
    ``a0_id`` of the A0 it starts from. Execution settings that change no
    selected value (loader workers, evaluation batch, ``training.memory_batch``) stay
    outside it, so a resume may change them.
    """
    keys = set(config)
    if keys == {"task", "temporal"}:
        temporal = _required_mapping(config["temporal"], label="config temporal")
        return {
            "identity_contract_sha256": TRAINING_IDENTITY_CONTRACT_DIGEST,
            "task": copy.deepcopy(config["task"]),
            "temporal": copy.deepcopy(dict(temporal)),
        }
    is_transient = config.get("task") == "transient_drying"
    transient_roots = frozenset({"model_inputs", "temporal"}) if is_transient else frozenset()
    allowed_roots = _CONFIG_SEMANTIC_ROOT_KEYS | _CONFIG_PROVENANCE_ROOT_KEYS | transient_roots
    required_roots = _CONFIG_SEMANTIC_ROOT_KEYS | transient_roots
    unknown = sorted(keys.difference(allowed_roots))
    missing = sorted(required_roots.difference(keys))
    if missing or unknown:
        message = f"Resolved training config fields are unclassified: missing={missing}, unknown={unknown}."
        raise ValueError(message)
    run = _selected_config_mapping(
        config["run"],
        semantic_keys=_RUN_SEMANTIC_KEYS,
        ignored_keys=_RUN_PROVENANCE_KEYS,
        label="run",
    )
    data = _selected_config_mapping(
        config["data"],
        semantic_keys=_TRANSIENT_DATA_SEMANTIC_KEYS if is_transient else _STEADY_DATA_SEMANTIC_KEYS,
        ignored_keys=_DATA_EXECUTION_KEYS,
        label="data",
    )
    task_contract = _required_mapping(config["task_contract"], label="config task_contract")
    required_task_contract = {"task", "digest", "data_contract_digest"}
    missing_contract = sorted(required_task_contract.difference(task_contract))
    if missing_contract:
        message = f"Training task contract is missing identity fields {missing_contract}."
        raise ValueError(message)
    training = copy.deepcopy(dict(_required_mapping(config["training"], label="config training")))
    # The memory split of an update changes only floating-point rounding, so it is execution, not science.
    training.pop("memory_batch", None)
    if is_transient and training.get("stage") == "a" and training.get("comparison_arm") == "a0":
        # A0 optimization is independent of which self-fed/teacher-forced branch follows it.
        training.pop("stage_schedule", None)
        training.pop("matched_a1_b", None)
        training.pop("teacher_handoff", None)
    payload = {
        "identity_contract_sha256": TRAINING_IDENTITY_CONTRACT_DIGEST,
        "task": copy.deepcopy(config["task"]),
        "producer": _selected_config_mapping(config["producer"], semantic_keys=PRODUCER_KEYS, ignored_keys=frozenset(), label="producer"),
        "task_contract": {key: copy.deepcopy(task_contract[key]) for key in sorted(required_task_contract)},
        "run": run,
        "data": data,
        "model": copy.deepcopy(config["model"]),
        "loss": copy.deepcopy(config["loss"]),
        "evaluation": copy.deepcopy(config["evaluation"]),
        "optimizer": copy.deepcopy(config["optimizer"]),
        "scheduler": copy.deepcopy(config["scheduler"]),
        "training": training,
    }
    if is_transient:
        payload["model_inputs"] = copy.deepcopy(config["model_inputs"])
        payload["temporal"] = copy.deepcopy(config["temporal"])
        layout = _required_mapping(config["run"], label="config run").get("layout")
        if isinstance(layout, Mapping) and common.paths.matched_stage(str(layout.get("stage"))) in {"b", "a1"}:
            # A continuation is only the same run when it starts from the same A0 lineage.
            payload["a0_id"] = layout["a0_id"]
    return payload


def config_digest(config: Mapping[str, Any]) -> str:
    """Return the dependency-scoped identity of a training config, the one contract of resume and admission."""
    return common.serialization.canonical_json_sha256(effective_config_identity_payload(config))


def _required_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    """Return one mapping value or raise with checkpoint context."""
    if not isinstance(value, Mapping):
        msg = f"Checkpoint {label} must be a mapping."
        raise TypeError(msg)
    return value


def _required_sha256(value: Any, *, label: str) -> str:
    """Return one strict lowercase SHA-256 checkpoint identity field."""
    if not isinstance(value, str) or len(value) != _SHA256_LENGTH or any(character not in "0123456789abcdef" for character in value):
        message = f"Checkpoint {label} must be one lowercase SHA-256 digest."
        raise ValueError(message)
    return value


def validate_checkpoint_identity(value: Any, *, label: str) -> dict[str, Any]:
    """
    Admit one dependency-scoped checkpoint identity of the maintained contract and return an isolated copy.

    :func:`build_checkpoint_identity` builds its values and every reader compares them with the identity it expects; only
    a checkpoint-free trial's reader takes the numerical environment from the record, so its keys are checked here.

    Raises
    ------
    TypeError
        If the identity or its numerical environment is no mapping.
    ValueError
        If its keys, its numerical environment's keys or its identity contract differ from the maintained ones.

    """
    identity = _required_mapping(value, label=label)
    keys = set(identity)
    if keys != _CHECKPOINT_IDENTITY_KEYS:
        missing = sorted(_CHECKPOINT_IDENTITY_KEYS.difference(keys))
        unknown = sorted(keys.difference(_CHECKPOINT_IDENTITY_KEYS))
        message = f"Checkpoint {label} keys do not match. Missing: {missing}. Unknown: {unknown}."
        raise ValueError(message)
    if set(_required_mapping(identity["numerical_environment"], label=f"{label}.numerical_environment")) != _NUMERICAL_ENVIRONMENT_KEYS:
        message = f"Checkpoint {label}.numerical_environment is invalid."
        raise ValueError(message)
    if identity["identity_contract_sha256"] != TRAINING_IDENTITY_CONTRACT_DIGEST:
        message = f"Checkpoint {label}.identity_contract_sha256 is not the maintained training contract."
        raise ValueError(message)
    return copy.deepcopy(dict(identity))


def numerical_environment_identity() -> dict[str, str | None]:
    """Record the actual numerical packages used by checkpoint continuation.

    This runtime evidence is separate from scientific run paths, which may be
    resolved in a different preflight environment. It never probes CUDA hardware.
    """
    versions: dict[str, str | None] = {"python": ".".join(str(part) for part in sys.version_info[:3])}
    for name in ("numpy", "torch", "neuraloperator", "scipy", "h5py"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    versions["torch_cuda_build"] = torch.version.cuda
    model_spec = importlib.util.find_spec("neuralop")
    if model_spec is not None and model_spec.origin is not None:
        model_root = Path(model_spec.origin).resolve().parent
        versions["neuraloperator_implementation_sha256"] = _NEURALOPERATOR_PROJECTION.sha256(model_root)
    else:
        versions["neuraloperator_implementation_sha256"] = None
    provenance = os.environ.get("ML_SLURM_PROVENANCE")
    sif_digest = json.loads(provenance).get("sif_sha256") if provenance is not None else None
    if sif_digest is not None:
        _required_sha256(sif_digest, label="runtime SIF")
    versions["sif_sha256"] = sif_digest
    return versions


def build_checkpoint_identity(
    config: Mapping[str, Any],
    split_indices: Mapping[str, Any],
    *,
    normalizer_sha256: str,
    persisted_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build current task, config, Dataset, split, normalizer, and objective identity."""
    task = config.get("task")
    task_contract = _required_mapping(config.get("task_contract"), label="config task_contract")
    evaluation = _required_mapping(config.get("evaluation"), label="config evaluation")
    objective = _required_mapping(evaluation.get("objective"), label="config evaluation.objective")
    task_digest = task_contract.get("digest")
    if not isinstance(task, str) or not task:
        message = "Config task must be a non-empty string for checkpoint identity."
        raise TypeError(message)
    task_digest = _required_sha256(task_digest, label="config task_contract.digest")
    normalizer_digest = _required_sha256(normalizer_sha256, label="normalizer_sha256")
    split = datasets.preprocessing.splits.admit_split(split_indices)
    if split.task != task or split.task_contract_digest != task_digest:
        message = "Split task identity must match the checkpoint config contract."
        raise ValueError(message)
    if split.extension is not None and split.extension["spatial_view"]["spatial_stride"] != config["data"]["spatial_stride"]:
        message = "Transient checkpoint split spatial stride does not match the config."
        raise ValueError(message)
    digest = common.serialization.canonical_json_sha256
    memberships = split.membership_digests()
    ood_roles = datasets.preprocessing.splits.OOD_SPLIT_ROLES
    persisted = dict(persisted_config or config)
    return validate_checkpoint_identity(
        {
            "identity_contract_sha256": TRAINING_IDENTITY_CONTRACT_DIGEST,
            "task": task,
            "task_contract_digest": task_digest,
            "effective_config_digest": config_digest(persisted),
            "dataset_ids": {
                "train": split.train.dataset_id,
                **{role: digest([part.dataset_id for part in split.ood_parts(role)]) for role in ood_roles},
            },
            "dataset_fingerprints": {
                "train": digest(dict(split.train.dataset)),
                **{role: digest([dict(part.dataset) for part in split.ood_parts(role)]) for role in ood_roles},
            },
            "split_contract_digest": digest(split.as_payload()),
            "split_membership_digests": {**memberships, **{role: digest(memberships[role]) for role in ood_roles}},
            "normalizer_sha256": normalizer_digest,
            "numerical_environment": numerical_environment_identity(),
            "objective": dict(objective),
        },
        label="built identity",
    )


def _unit_sampler(train_loader: DataLoader[Any]) -> datasets.runtime.units.UnitSampler:
    """Return the resumable unit sampler whose order, position and generator a full checkpoint carries."""
    sampler = getattr(train_loader, "batch_sampler", None)
    if not isinstance(sampler, datasets.runtime.units.UnitSampler):
        msg = "Exact resume requires a training DataLoader driven by a UnitSampler."
        raise TypeError(msg)
    return sampler


def _cuda_device_index(device: torch.device) -> int:
    """Return the already concrete CUDA index without querying runtime defaults."""
    if device.type != "cuda" or device.index is None:
        msg = f"Checkpoint CUDA state requires an indexed concrete CUDA device, got {device}."
        raise ValueError(msg)
    return device.index


def _active_cuda_devices(
    model: nn.Module,
    *,
    runtime_device: torch.device | None = None,
) -> tuple[torch.device, ...]:
    """
    Discover sorted concrete CUDA devices owned by this runtime or model.

    Only an explicitly supplied indexed runtime device and devices already
    owning model parameters or buffers participate. The helper never queries a
    process-default CUDA device or initializes availability-based fallback.
    """
    indices: set[int] = set()
    if runtime_device is not None:
        if not isinstance(runtime_device, torch.device):
            msg = f"runtime_device must be a concrete torch.device, got {runtime_device!r}."
            raise TypeError(msg)
        if runtime_device.type == "cuda":
            indices.add(_cuda_device_index(runtime_device))
    for tensors in (model.parameters(), model.buffers()):
        for tensor in tensors:
            if tensor.device.type == "cuda":
                indices.add(_cuda_device_index(tensor.device))
    return tuple(torch.device("cuda", index) for index in sorted(indices))


def _capture_cuda_rng_states(devices: tuple[torch.device, ...]) -> list[torch.Tensor]:
    """Capture RNG state only for CUDA devices used by this runtime."""
    return [torch.cuda.get_rng_state(device).clone() for device in devices]


def _set_cuda_rng_states(states: list[torch.Tensor], devices: tuple[torch.device, ...]) -> None:
    """Restore ordered CUDA RNG states onto the current active devices."""
    for state, device in zip(states, devices, strict=True):
        torch.cuda.set_rng_state(state, device=device)


def is_teacher_handoff_source(config: Mapping[str, Any]) -> bool:
    """
    Return whether an admitted run's best checkpoint is the teacher handoff source.

    Exactly the transient A0 of a ``matched_a1_b`` schedule publishes its best for
    B/A1 continuation, so only its best keeps the full training state. Steady runs,
    B, A1, and stage-A-only A0 never branch. The decision reads the admitted
    configuration, never a checkpoint payload.
    """
    if config["task"] != "transient_drying":
        return False
    training = config["training"]
    return bool(training["comparison_arm"] == "a0" and training["stage_schedule"]["mode"] == "matched_a1_b")


def best_payload_kind(config: Mapping[str, Any]) -> CheckpointPayloadKind:
    """Return the payload kind every best checkpoint of one admitted run must carry."""
    return "full" if is_teacher_handoff_source(config) else "evaluation"


def make_checkpoint(
    *,
    role: CheckpointRole,
    payload_kind: CheckpointPayloadKind,
    identity: Mapping[str, Any],
    completed_epoch: int,
    global_step: int,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Any | None,
    loss: nn.Module,
    best_metric: float | None,
    best_epoch: int | None,
    objective_history: list[dict[str, Any]],
    train_loader: DataLoader[Any],
    runtime_device: torch.device,
    training_work: Mapping[str, int],
    budget: StageBudget,
    adapter: Any | None = None,
    divergence: str | None = None,
    best_weights: str | None = None,
    weight_average: AveragedModel | None = None,
) -> dict[str, Any]:
    """
    Capture a full continuation or an evaluation-only checkpoint payload.

    Parameters
    ----------
    role : {"best", "last"}
        Enforced checkpoint lifecycle role.
    payload_kind : {"full", "evaluation"}
        ``"full"`` for every last checkpoint and the best of
        :func:`is_teacher_handoff_source` runs; ``"evaluation"`` omits optimizer,
        schedule, RNG, unit sampler and ``next_epoch``. Only a last checkpoint
        carries schedule state: a full best is a teacher handoff source, whose
        continuation starts its own schedule.
    identity : Mapping[str, Any]
        Immutable run identity from :func:`build_checkpoint_identity`.
    completed_epoch : int
        Positive one-based epoch in which the checkpoint is captured, fully or at a committed group inside it.
    global_step : int
        Number of completed optimizer steps.
    model, optimizer, scheduler, loss : Any
        Stateful runtime objects.
    best_metric : float | None
        Best finite objective so far, if any.
    best_epoch : int | None
        One-based epoch owning ``best_metric``.
    objective_history : list[dict[str, Any]]
        Ordered finite evaluation history, one entry per validation point.
    train_loader : DataLoader
        Loader whose unit sampler's epoch order, committed position and generator continue training;
        a position inside its epoch makes ``next_epoch`` that same epoch.
    runtime_device : torch.device
        Active concrete execution device. CUDA RNG is captured only for this device and
        any CUDA devices that actually own model parameters or buffers.
    training_work : Mapping[str, int]
        Committed :data:`TRAINING_WORK_KEYS` counts of this run so far.
    budget : StageBudget
        The stage budget with its committed units, optimisation seconds and validation points.
    adapter : Any | None, optional
        Task-owned batch and continuation-state adapter; mutually exclusive with a loop scaling where accepted.
    divergence : str | None, optional
        The non-finite training loss that ended the stage; only the terminal last checkpoint of a
        diverged stage carries it, so a resume finalizes the stage instead of training on.
    best_weights : str | None, optional
        The weights that own ``best_metric``, ``"current"`` or ``"averaged"``; a best checkpoint's ``model`` holds exactly
        these. Defaults to the current weights when ``best_metric`` is present.
    weight_average : torch.optim.swa_utils.AveragedModel | None, optional
        The stage's weight average, which only a last checkpoint carries: a continuation of a best starts its own.

    Returns
    -------
    dict[str, Any]
        Complete checkpoint.

    """
    if role not in {"best", "last"}:
        msg = f"Unknown checkpoint role {role!r}."
        raise ValueError(msg)
    if payload_kind not in {"full", "evaluation"} or (role == "last" and payload_kind != "full"):
        msg = f"Checkpoint payload kind {payload_kind!r} is invalid for role {role!r}; a last checkpoint is always full."
        raise ValueError(msg)
    if completed_epoch <= 0:
        msg = f"completed_epoch must be positive, got {completed_epoch}."
        raise ValueError(msg)
    if global_step < 0:
        msg = f"global_step must be non-negative, got {global_step}."
        raise ValueError(msg)
    if (best_metric is None) != (best_epoch is None):
        msg = "best_metric and best_epoch must either both be present or both be absent."
        raise ValueError(msg)
    if best_metric is not None and not math.isfinite(float(best_metric)):
        msg = f"best_metric must be finite, got {best_metric}."
        raise ValueError(msg)
    if role == "best" and best_metric is None:
        msg = "A best checkpoint requires a finite best objective."
        raise ValueError(msg)
    if not isinstance(runtime_device, torch.device) or runtime_device.type not in {"cpu", "cuda"}:
        msg = f"Checkpoint capture requires one concrete CPU or CUDA torch.device, got {runtime_device!r}."
        raise TypeError(msg)

    payload: dict[str, Any] = {
        "schema_kind": CHECKPOINT_SCHEMA_KIND,
        "checkpoint_role": role,
        "payload_kind": payload_kind,
        "identity": copy.deepcopy(dict(identity)),
        "completed_epoch": completed_epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "loss_state_dict": loss.state_dict(),
        "best_metric": None if best_metric is None else float(best_metric),
        "best_epoch": best_epoch,
        "best_weights": None if best_metric is None else best_weights or "current",
        "objective_history": copy.deepcopy(objective_history),
        "training_work": dict(training_work),
        "budget_state_dict": budget.state_dict(),
    }
    if payload_kind == "full":
        sampler = _unit_sampler(train_loader)
        active_cuda_devices = _active_cuda_devices(model, runtime_device=runtime_device)
        payload |= {
            "divergence": divergence,
            "weight_average_state_dict": None if weight_average is None else weight_average.state_dict(),
            "next_epoch": completed_epoch + (1 if sampler.epoch_complete else 0),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None and role == "last" else None,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),  # noqa: NPY002 -- exact process-global RNG state
            "torch_cpu_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_states": _capture_cuda_rng_states(active_cuda_devices),
            "train_sampler_state_dict": sampler.state_dict(),
        }
    if adapter is not None:
        payload["adapter_state_dict"] = copy.deepcopy(adapter.state_dict())
    return payload


def _partial_epoch(payload: Mapping[str, Any]) -> bool:
    """Return whether a full checkpoint stops inside its epoch's unit order."""
    state = payload["train_sampler_state_dict"]
    return bool(state["cursor"] != state["size"])


def records_completed_budget(payload: Mapping[str, Any]) -> bool:
    """
    Return whether a validated checkpoint records a completed stage budget.

    A completed budget is terminal: such a checkpoint finalizes its run and
    never continues optimization.
    """
    state = budget_state.validate_state(payload["budget_state_dict"])
    return budget_state.StageBudget(**state).complete


def recorded_history_epochs(payload: Mapping[str, Any]) -> int:
    """
    Return how many epoch history records precede one validated last checkpoint.

    An operational partial epoch publishes its checkpoint before any history
    record; a terminal epoch, ended by its budget or a divergence, records its
    history before its checkpoints.
    """
    completed_epoch = int(payload["completed_epoch"])
    if _partial_epoch(payload) and payload["divergence"] is None and not records_completed_budget(payload):
        return completed_epoch - 1
    return completed_epoch


def validate_checkpoint(
    payload: Mapping[str, Any],
    *,
    expected_identity: Mapping[str, Any],
    expected_role: CheckpointRole,
    payload_kind: CheckpointPayloadKind,
    scheduler_expected: bool,
    require_best: bool,
    adapter_expected: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """
    Require a checkpoint to be the expected run's, in kind, role, key set and identity, before any state is restored.

    :func:`make_checkpoint` alone writes these payloads, so their values are not checked again.

    Parameters
    ----------
    payload : Mapping[str, Any]
        Loaded checkpoint mapping.
    expected_identity : Mapping[str, Any]
        Exact task/config/dataset/split/objective identity for the current run.
    expected_role : {"best", "last"}
        Required lifecycle role.
    payload_kind : {"full", "evaluation"}
        Required payload kind derived from the admitted config: ``"full"`` for
        every last checkpoint, :func:`best_payload_kind` for a best checkpoint.
    scheduler_expected : bool
        Whether scheduler state must be present.
    require_best : bool
        Whether finite best-objective state is mandatory.

    adapter_expected : bool, optional
        Require task-owned adapter continuation evidence in the checkpoint.
    resume : bool, optional
        Admit the checkpoint as a continuation source: its numerical environment must
        equal the expected one exactly, ``sif_sha256`` ``None`` (native) matching only
        ``None``. Otherwise a native and a container identity are compared without
        their SIF digest.

    Returns
    -------
    dict[str, Any]
        Isolated shallow mapping admitted under the current schema.

    Raises
    ------
    TypeError
        If the identity is no mapping.
    ValueError
        If schema, identity, role, payload kind, key set, or the presence of a schedule
        or best objective contradicts the expected run contract.
    ResumeEnvironmentError
        A ``ValueError`` if a checkpoint that matches every other identity field was
        produced in another numerical environment, for a continuation source its image
        included: the environment, not the checkpoint, differs.

    Notes
    -----
    Validation mutates no runtime object.

    """
    if payload.get("schema_kind") != CHECKPOINT_SCHEMA_KIND:
        msg = (
            "Malformed or unsupported checkpoint schema_kind: "
            f"got {payload.get('schema_kind')!r}, admitted {CHECKPOINT_SCHEMA_KIND!r}. "
            "Regenerate the run."
        )
        raise ValueError(msg)
    if payload.get("checkpoint_role") != expected_role:
        msg = f"Checkpoint role mismatch: expected {expected_role!r}, got {payload.get('checkpoint_role')!r}."
        raise ValueError(msg)
    if payload_kind not in {"full", "evaluation"} or (expected_role == "last" and payload_kind != "full"):
        msg = f"Expected checkpoint payload kind {payload_kind!r} is invalid for role {expected_role!r}; a last checkpoint is always full."
        raise ValueError(msg)
    if payload.get("payload_kind") != payload_kind:
        msg = f"Checkpoint payload_kind mismatch: expected {payload_kind!r}, got {payload.get('payload_kind')!r}."
        raise ValueError(msg)
    full = payload_kind == "full"
    expected_keys = (_CHECKPOINT_KEYS if full else _CHECKPOINT_KEYS - _CONTINUATION_KEYS) | ({"adapter_state_dict"} if adapter_expected else set())
    missing = sorted(expected_keys.difference(payload))
    unknown = sorted(set(payload).difference(expected_keys))
    if missing or unknown:
        msg = f"Checkpoint {payload_kind} payload keys mismatch. Missing keys: {missing}. Unknown keys: {unknown}."
        raise ValueError(msg)
    identity = validate_checkpoint_identity(payload["identity"], label="identity")
    expected = copy.deepcopy(dict(expected_identity))
    saved_environment = identity.pop("numerical_environment")
    actual_environment = expected.pop("numerical_environment")
    # Every other field is the run's own identity: a difference there contradicts the run, whatever its environment.
    if identity != expected:
        msg = "Checkpoint run identity is incompatible with config, task, dataset, split, normalizer, or objective state."
        raise ValueError(msg)
    # Reading admits a native and a container run alike; two different containers stay apart.
    if not resume and None in (saved_environment["sif_sha256"], actual_environment["sif_sha256"]):
        saved_environment["sif_sha256"] = actual_environment["sif_sha256"] = None
    differing = ", ".join(key for key in sorted(saved_environment) if saved_environment[key] != actual_environment[key])
    if differing:
        # A checkpoint is admitted only in the numerical environment it was produced in, a continuation source in its
        # container too, the rule of the history's identity digest: the environment differs, and the producing one admits it.
        use, rule = ("Exact resume", "a native run resumes only natively") if resume else ("Reading", "a native and a container run read alike")
        msg = f"{use} requires the producing numerical environment, which differs in {differing}; {rule}."
        raise ResumeEnvironmentError(msg)

    # A full best is a teacher handoff source: its continuation starts its own schedule, so it carries none.
    if full and (scheduler_expected and expected_role == "last") != (payload["scheduler_state_dict"] is not None):
        msg = "Checkpoint schedule state is absent or present inconsistently with the resolved config and role."
        raise ValueError(msg)
    if require_best and payload["best_metric"] is None:
        msg = "Checkpoint requires a finite best objective but none is stored."
        raise ValueError(msg)
    return dict(payload)


def _staged_path(path: Path) -> Path:
    """Return the fixed hidden sibling a checkpoint is staged at before its rename."""
    return path.with_name(f".{path.name}.staged")


def save_checkpoints(*publications: tuple[Mapping[str, Any], Path | str]) -> None:
    """
    Atomically publish checkpoint payloads as one ordered group.

    Parameters
    ----------
    *publications : tuple[Mapping[str, Any], Path | str]
        Complete best- or last-checkpoint mappings with their exact role-qualified
        paths, in rename order.

    Raises
    ------
    OSError
        If a write or rename fails, also inside the archive torch writes, which torch reports
        as a ``RuntimeError`` with that ``OSError`` in its context.

    Notes
    -----
    Every payload is first published atomically to its fixed staged sibling
    (``.<name>.staged``); only then are the staged files renamed back to back, so
    a failure before the renames leaves every destination unchanged. A handled
    failure removes all staged files; a crash leaves at most one staged file per
    destination, which ``discard_staged_checkpoints`` removes before the next run.
    An end between the renames leaves a best newer than its last, which no resume admits.

    """
    staged = [(_staged_path(Path(path)), Path(path)) for _payload, path in publications]
    try:
        for (payload, _path), (temporary, _final) in zip(publications, staged, strict=True):
            common.serialization.atomic_torch_save(dict(payload), temporary)
        for temporary, final in staged:
            temporary.replace(final)
    except BaseException as error:
        discard_staged_checkpoints(*(final for _temporary, final in staged))
        # torch's archive writer reports a failed write as a RuntimeError ("unexpected pos") with the OSError in its context.
        written: BaseException | None = error if isinstance(error, Exception) else None
        seen: set[int] = set()
        while written is not None and not isinstance(written, OSError) and id(written) not in seen:
            seen.add(id(written))
            written = written.__cause__ or written.__context__
        if isinstance(written, OSError) and written is not error:
            raise type(written)(*written.args) from error
        raise


def discard_staged_checkpoints(*paths: Path) -> None:
    """Remove staged siblings, and the atomic writer's temporaries of them, left by a failure or crash."""
    for path in paths:
        staged = _staged_path(path)
        staged.unlink(missing_ok=True)
        # A kill inside atomic_torch_save leaves its randomly named temporary of the staged file.
        for candidate in staged.parent.glob(f".{staged.name}.*"):
            if common.serialization.atomic_write_temporary_destination(candidate) == staged:
                candidate.unlink(missing_ok=True)


def load_checkpoint(
    path: Path | str,
    *,
    expected_identity: Mapping[str, Any],
    expected_role: CheckpointRole,
    payload_kind: CheckpointPayloadKind,
    scheduler_expected: bool,
    require_best: bool,
    adapter_expected: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """
    Load and validate one checkpoint under the strict saved schema.

    Parameters
    ----------
    path : Path | str
        Required checkpoint path.
    expected_identity : Mapping[str, Any]
        Exact task/config/dataset/split/objective identity.
    expected_role : {"best", "last"}
        Required lifecycle role.
    payload_kind : {"full", "evaluation"}
        Required payload kind; see :func:`validate_checkpoint`.
    scheduler_expected : bool
        Whether scheduler state is required.
    require_best : bool
        Whether finite selected-best state must already exist.

    adapter_expected : bool, optional
        Require task-owned adapter continuation evidence in the checkpoint.
    resume : bool, optional
        Admit it as a continuation source; see :func:`validate_checkpoint`.

    Returns
    -------
    dict[str, Any]
        Fully validated checkpoint mapping.

    Raises
    ------
    FileNotFoundError
        If the checkpoint is absent.
    ValueError
        By :func:`validate_checkpoint`.

    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        msg = f"Required {expected_role} checkpoint not found: {checkpoint_path}"
        raise FileNotFoundError(msg)
    return validate_checkpoint(
        torch.load(checkpoint_path, map_location="cpu", weights_only=False),
        expected_identity=expected_identity,
        expected_role=expected_role,
        payload_kind=payload_kind,
        scheduler_expected=scheduler_expected,
        require_best=require_best,
        adapter_expected=adapter_expected,
        resume=resume,
    )


def restore_rng_states(payload: Mapping[str, Any], model: nn.Module) -> None:
    """Set the process-global Python, NumPy and Torch CPU streams and those of the model's CUDA devices to a full checkpoint's."""
    active_cuda_devices = _active_cuda_devices(model)
    cuda_states = payload["torch_cuda_rng_states"]
    if active_cuda_devices and cuda_states and len(cuda_states) != len(active_cuda_devices):
        msg = "Checkpoint CUDA RNG state count does not match the model runtime devices."
        raise RuntimeError(msg)
    random.setstate(cast("tuple[Any, ...]", payload["python_rng_state"]))
    np.random.set_state(cast("tuple[Any, ...]", payload["numpy_rng_state"]))  # noqa: NPY002 -- restore the exact process-global RNG state
    torch.set_rng_state(payload["torch_cpu_rng_state"])
    if active_cuda_devices and cuda_states:
        _set_cuda_rng_states(cuda_states, active_cuda_devices)


def restore_checkpoint(
    payload: Mapping[str, Any],
    *,
    expected_identity: Mapping[str, Any],
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Any | None,
    loss: nn.Module,
    train_loader: DataLoader[Any],
    budget: StageBudget | None,
    adapter: Any | None = None,
    adapter_expected: bool = False,
    continue_sampler_generator: bool = False,
    weight_average: AveragedModel | None = None,
) -> None:
    """
    Restore a last checkpoint after its identity is validated.

    A component that fails to load leaves the objects partly restored; its error
    ends the attempt that built them.

    Parameters
    ----------
    payload : Mapping[str, Any]
        Candidate strict ``last`` checkpoint.
    expected_identity : Mapping[str, Any]
        Immutable identity required by the current resumed run.
    model, optimizer, scheduler, loss : Any
        Current runtime components whose state may be replaced.
    train_loader : DataLoader
        Loader whose unit sampler receives the saved epoch order, position and generator.
    budget : StageBudget | None
        The resumed stage's budget, which receives the saved progress; ``None`` for a
        teacher handoff, whose target starts its own budget.

    adapter : Any | None, optional
        Task-owned batch and continuation-state adapter; mutually exclusive with a loop scaling where accepted.
    adapter_expected : bool, optional
        Require task-owned adapter continuation evidence in the checkpoint.
    continue_sampler_generator : bool, optional
        Adopt only the saved sampler generator at a fresh epoch, for a teacher handoff whose
        target trains on its own units.
    weight_average : torch.optim.swa_utils.AveragedModel | None, optional
        The run's weight average, which receives the saved one; the run identity binds that both have one or none has.

    Raises
    ------
    TypeError
        If checkpoint or current loader/sampler capabilities cannot support exact restore.
    RuntimeError
        If CUDA state cardinality differs or a component refuses its saved state.

    Notes
    -----
    The RNG states are restored last (:func:`restore_rng_states`).

    """
    checkpoint = validate_checkpoint(
        payload,
        expected_identity=expected_identity,
        expected_role="last",
        payload_kind="full",
        scheduler_expected=scheduler is not None,
        require_best=False,
        adapter_expected=adapter_expected,
        resume=True,
    )
    if adapter_expected and adapter is None:
        msg = "Transient checkpoint restoration requires an adapter."
        raise ValueError(msg)
    sampler = _unit_sampler(train_loader)
    sampler_state = checkpoint["train_sampler_state_dict"]

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    loss.load_state_dict(checkpoint["loss_state_dict"], strict=True)
    if adapter_expected and adapter is not None:
        adapter.load_state_dict(dict(checkpoint["adapter_state_dict"]))
    if budget is not None:
        budget.load_state_dict(checkpoint["budget_state_dict"])
    if weight_average is not None:
        # A neuraloperator model adds a metadata entry to its state that only the model itself can load.
        weight_average.load_state_dict({name: value for name, value in checkpoint["weight_average_state_dict"].items() if name != "_metadata"})
    if continue_sampler_generator:
        sampler.continue_generator(sampler_state)
    else:
        sampler.load_state_dict(sampler_state)
    restore_rng_states(checkpoint, model)


def restore_handoff_checkpoint(
    payload: Mapping[str, Any],
    *,
    expected_source_identity: Mapping[str, Any],
    model: nn.Module,
    optimizer: Optimizer,
    loss: nn.Module,
    train_loader: DataLoader[Any],
) -> None:
    """
    Restore the common state from an immutable transient teacher best checkpoint.

    The source is the best of an :func:`is_teacher_handoff_source` run, so it must
    be a full payload without schedule state; a source with schedule state is
    rejected. The target inherits the model, loss and optimizer state (AdamW moments
    and step counters) and builds its own schedule, budget and weight average; the model
    is the one the best holds, the averaged weights when they validated better. The source adapter
    state is required and validated but deliberately not applied: the target arm owns
    a fresh controller and curriculum. The target's unit sampler continues only the
    source's generator stream at a fresh epoch, because the target trains on its own units.
    """
    runtime_source_identity = copy.deepcopy(dict(expected_source_identity))
    runtime_source_identity["numerical_environment"] = numerical_environment_identity()
    common_payload = validate_checkpoint(
        payload,
        expected_identity=runtime_source_identity,
        expected_role="best",
        payload_kind="full",
        scheduler_expected=False,
        require_best=True,
        adapter_expected=True,
        resume=True,
    )
    common_payload.pop("adapter_state_dict")
    common_payload["checkpoint_role"] = "last"
    restore_checkpoint(
        common_payload,
        expected_identity=runtime_source_identity,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        loss=loss,
        train_loader=train_loader,
        budget=None,
        adapter=None,
        adapter_expected=False,
        continue_sampler_generator=True,
    )
