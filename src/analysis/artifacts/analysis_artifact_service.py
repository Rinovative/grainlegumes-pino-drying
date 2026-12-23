"""Discover, validate, rebuild, generate, and reuse split-aware run artifacts.

Responsibilities:
  - Admit completed runs by explicit current path, skipping Optuna trial leaves by their recorded layout and refusing one selected as the target
  - Skip non-completed leaves while discovering an unselected root, and refuse them when selected by name
  - Bind caches to exact checkpoint/config/normalizer/dataset/split identity
  - Stamp steady artifacts with the running analysis producer and refuse a complete target or stage of other analysis code
  - Reject partial or semantically mismatched caches without substitution
  - Rebuild only explicit exact targets and propagate every material failure
  - Build exactly the roles (held-out or validation) the explicit artifact call names, through one build flow shared by both tasks
  - Load valid artifacts read-only for notebook preparation, which never builds
  - Replace the named targets of one run by renames, all or none when a rename fails, and refuse a build beside the
    backup that a hard crash between renames left
  - Admit a ``--run-dir`` selection only as one exact completed run, never as a parent whose leaves would be discovered
  - Reuse an unpublished stage only for exactly the airflow run it records (none for B only), and keep a request's
    airflow run in the rebuild command a refusal prints
  - Let one scoped build own its output from the first stage inspection through publication, refusing a concurrent
    build and a complete stage of another evaluated step before touching the stage

Design principles:
  - Saved split membership is always required
  - Provenance is published last as the cache completion marker
  - One deterministic stage per target survives failures; the role validator of evaluation_artifact_loader admits
    the stage, every cache hit, and the published target
  - The required timing block is written into the stage before validation, so a timing failure publishes nothing
  - Rebuild publishes a validated replacement only for the requested target
  - The held-out roles of a run share one analysis producer; validation, read alone, answers for its own freshness only, so
    it is settled first, in a build of its own, and neither blocks nor joins the held-out release

This module does NOT:
  - Parse CLI arguments or choose which runs a user intends to process
  - Define scientific metrics or the Parquet/NPZ payload schema
  - Render notebook figures
"""

from __future__ import annotations

import gc
import json
import os
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from src import common, datasets, domain, experiments
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract

from . import analysis_artifact_performance as artifact_performance
from . import analysis_artifact_plan as artifact_plan
from . import contracts, generation, timing, transient

if TYPE_CHECKING:
    from src.analysis.evaluation.evaluation_artifact_loader import LoadedRunArtifacts
    from src.analysis.evaluation.evaluation_tables import SteadyTable, TransientTable
    from src.learning.learning_device import DeviceResolution

ArtifactSplit = artifact_plan.ArtifactSplit
ArtifactDatasetRole = artifact_plan.ArtifactDatasetRole


class ArtifactCacheError(RuntimeError):
    """
    Signal rejection of an existing artifact cache.

    Artifact admission raises this exception when schema, scientific identity,
    aggregate, manifest, or payload evidence cannot prove that a cache is both
    current and complete. Missing source runs/datasets and invalid caller paths
    retain their ordinary project exception types.
    """


@dataclass(frozen=True)
class ArtifactRequest:
    """
    Describe the complete request identity expected from one artifact target.

    Parameters
    ----------
    provenance : dict[str, Any]
        Canonical run, model, dataset, evaluator, physics, selection,
        generation, and runtime request evidence. Generated aggregate/results
        are deliberately absent until artifact publication.
    source_indices : tuple[int, ...]
        Exact ordered membership as positions in the ordered concatenation of the role's complete source Datasets.
    batch_size : int
        Saved resolved evaluation batch size used by online and artifact inference.
    case_ids : tuple[str, ...]
        Dataset case IDs in saved membership order; they name the per-case NPZ files.

    Notes
    -----
    Field rebinding is frozen. The provenance mapping is internal transport and
    is treated as immutable after request construction.

    """

    provenance: dict[str, Any]
    source_indices: tuple[int, ...]
    batch_size: int
    case_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _TargetBuild:
    """Task-specific steps of one locked target build; the shared flow owns staging, timing, admission and publication."""

    case_ids: tuple[str, ...]
    generate: Callable[[Path, artifact_performance.ArtifactProgressReporter], None]
    finish_stage: Callable[[Path], None]


@dataclass(frozen=True)
class _EvaluatorArtifactContract:
    """
    Carry the task-declared payload schema resolved from admitted provenance.

    Parameters
    ----------
    task_id : str
        Exact task identity copied from ``provenance.run.task``.
    input_fields, output_fields, output_units : tuple[str, ...]
        Ordered names and output units required in every Parquet row and NPZ.
    output_groups : tuple[tuple[str, tuple[str, ...]], ...]
        Ordered task-owned physical output groups.
    train_scales : dict[str, float]
        Exact Train state scales ``max(sigma, floor)`` from the saved run scaling.
    group_metric_columns : tuple[str, ...]
        Task-declared per-case physical and normalized group diagnostics.
    physics_kind : str
        Physics contract selecting generic versus steady-Brinkman payload rules.

    """

    task_id: str
    input_fields: tuple[str, ...]
    output_fields: tuple[str, ...]
    output_units: tuple[str, ...]
    output_groups: tuple[tuple[str, tuple[str, ...]], ...]
    train_scales: dict[str, float]
    group_metric_columns: tuple[str, ...]
    physics_kind: str

    @property
    def is_steady_brinkman(self) -> bool:
        """Return whether the concrete steady-flow diagnostic schema applies."""
        return self.physics_kind == domain.physics.contracts.STEADY_BRINKMAN_KIND

    @property
    def velocity_unit(self) -> str:
        """Return the shared unit of the task-owned velocity output group."""
        matching_groups = tuple(fields for group_id, fields in self.output_groups if group_id == "velocity")
        if len(matching_groups) != 1:
            msg = "Steady artifact validation requires one task-owned velocity output group."
            raise ArtifactCacheError(msg)
        unit_by_field = dict(zip(self.output_fields, self.output_units, strict=True))
        try:
            units = {unit_by_field[field] for field in matching_groups[0]}
        except KeyError as error:
            msg = "Steady artifact velocity-group fields must be declared outputs."
            raise ArtifactCacheError(msg) from error
        if len(units) != 1:
            msg = f"Steady artifact velocity-group fields must share one unit, got {sorted(units)}."
            raise ArtifactCacheError(msg)
        return next(iter(units))


# ======================================================================
# Utilities
# ======================================================================


def cleanup_runtime(device: torch.device) -> None:
    """
    Collect Python state and release CUDA caches only for a CUDA execution path.

    Parameters
    ----------
    device : torch.device
        Concrete CPU or CUDA device resolved by the artifact-service boundary.

    Raises
    ------
    TypeError
        If ``device`` is not a concrete supported ``torch.device``.

    Notes
    -----
    CPU cleanup intentionally performs no CUDA availability query or CUDA API call.

    """
    if not isinstance(device, torch.device) or device.type not in {"cpu", "cuda"}:
        msg = f"Artifact cleanup requires one concrete CPU or CUDA torch.device, got {device!r}."
        raise TypeError(msg)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _refuse_optuna_trial(run_dir: Path) -> None:
    """Refuse an explicitly selected Optuna trial leaf: trials keep no checkpoints and have no artifacts."""
    if common.paths.resolve_run_config_path(run_dir).is_file():
        contracts.refuse_optuna_trial(_load_run_config(run_dir), label=str(run_dir))


def iter_run_dirs(root: Path, *, run_names: Iterable[str] | None = None) -> Iterable[Path]:
    """Yield validated saved leaves, optionally selected by persisted scientific names.

    Without a name selection, a leaf below the root whose summary reports a status
    other than ``completed`` is skipped with one printed line; a selected name, or a
    root that is itself the run, is admitted strictly and refused with the resume
    hint. Optuna trial leaves below the root are skipped; a root that is itself a
    trial leaf is refused.
    """
    root = Path(root).expanduser()
    selected = {common.paths.validate_logical_label(name, label="run_name") for name in (run_names or ())}
    if not root.is_dir():
        msg = f"Run discovery root not found: {root}"
        raise FileNotFoundError(msg)
    markers = set(common.paths.CURRENT_RUN_REQUIRED_FILES)
    candidates: list[Path] = []
    for directory, children, filenames in os.walk(root):
        if markers.intersection(filenames):
            candidates.append(Path(directory))
            children.clear()  # Run artifacts belong to this leaf, not another saved run.
    candidates.sort()
    if root in candidates:
        _refuse_optuna_trial(root)
    found: set[str] = set()
    for candidate in candidates:
        config = _load_run_config(candidate) if common.paths.resolve_run_config_path(candidate).is_file() else None
        if config is not None and contracts.is_optuna_trial_config(config):
            continue  # Optuna trials keep no checkpoints and are never evaluated; a normal run still fails closed below.
        run_section = config.get("run") if config is not None else None
        name = run_section.get("name") if isinstance(run_section, Mapping) else None
        if selected and isinstance(name, str) and name not in selected:
            continue  # Select by name before admission so an unrelated run cannot block the selection.
        if not selected and candidate != root and common.paths.resolve_run_summary_path(candidate).is_file():
            status = experiments.run.read_run_summary(candidate).get("status")
            if isinstance(status, str) and status != "completed":
                # An unsuccessful run has no eligible checkpoint and is never resumed.
                hint = "no eligible checkpoint to evaluate" if status == "unsuccessful" else "resume it to completion to evaluate it"
                print(f"[SKIP] {name or candidate.name} | status {status} ({hint})")
                continue  # A selected name or a run root is admitted below instead and refused with the same resume hint.
        admitted = experiments.run.validate_evaluable_run(candidate)
        found.add(str(admitted["scientific_run_name"]))
        yield candidate.resolve()
    if selected - found:
        msg = f"Selected scientific run names were not found below {root}: {sorted(selected - found)}."
        raise FileNotFoundError(msg)


def _require_run_directory(run_dir: Path) -> Path:
    """Admit one directory that is itself a run, never a parent whose leaves discovery would select; refuse an Optuna trial."""
    path = Path(run_dir).expanduser().resolve()
    if not path.is_dir():
        msg = f"Run directory not found: {path}"
        raise FileNotFoundError(msg)
    if not any(item.exists() for item in common.paths.resolve_current_run_required_paths(path)):
        msg = f"--run-dir names one exact run directory, but {path} holds no run; select the runs below it with --runs-root."
        raise ValueError(msg)
    _refuse_optuna_trial(path)
    return path


def _load_run_config(run_dir: Path) -> Mapping[str, Any]:
    """Load and validate the top-level mapping in current config.yaml."""
    config_path = common.paths.resolve_run_config_path(run_dir)
    config = experiments.config.loader.load_yaml(config_path)
    if not isinstance(config, Mapping):
        msg = f"config.yaml must contain a top-level mapping: {config_path}"
        raise TypeError(msg)
    return config


def load_run_artifact_plans(run_dir: Path, *, time_steps_h: Sequence[float] | None = None) -> tuple[artifact_plan.ArtifactPlan, ...]:
    """
    Admit an evaluable run of either task and return its artifact roles from the saved split, one plan per evaluated step.

    A transient run is evaluated at ``time_steps_h``, by default at its trained steps; a step it was not trained on is
    labelled untrained. A steady run has one plan and takes no step.

    Raises
    ------
    FileNotFoundError, TypeError, ValueError, RuntimeError
        If the run is incomplete, an Optuna trial, its config disagrees with ``split_indices.pt``, or a steady run is given steps.

    """
    run_dir = Path(run_dir).expanduser().resolve()
    completed = experiments.run.validate_evaluable_run(run_dir)
    if time_steps_h is None:
        transient_run = cast("Mapping[str, Any]", completed["config"]).get("task") == "transient_drying"
        steps: tuple[float | None, ...] = tuple(artifact_plan.trained_time_steps(completed)) if transient_run else (None,)
    else:
        steps = tuple(dict.fromkeys(float(step) for step in time_steps_h))
    return tuple(artifact_plan.artifact_plan_from_completed(completed, run_dir=run_dir, time_step_h=step) for step in steps)


def _role_target(run_dir: Path, split: ArtifactSplit, time_step_h: float | None) -> artifact_plan.ArtifactRolePlan:
    """Return the role of one run and split at the evaluated step, the run's only trained step when None."""
    completed = experiments.run.validate_evaluable_run(run_dir)
    return artifact_plan.artifact_plan_from_completed(completed, run_dir=run_dir, time_step_h=time_step_h).role(split)


def _normalise_path(path: Path) -> Path:
    """Return an absolute lexical path without resolving symbolic links."""
    return Path(os.path.abspath(path.expanduser()))  # noqa: PTH100 -- lexical normalization must not follow symlinks


def _validated_artifact_target(*, run_dir: Path, save_root: Path) -> tuple[Path, Path]:
    """
    Admit one exact run-owned artifact leaf without following symlink aliases.

    Only ``analysis/id``, ``analysis/validation`` and one named ``analysis/<material_ood|parameter_ood>/<dataset>`` leaf, or
    one evaluated-step folder below one of them, are accepted. Lexical containment and every existing path component are checked
    before a destructive rebuild or publication lock path is derived.
    """
    run_root = Path(run_dir).expanduser().resolve(strict=False)
    analysis_root = _normalise_path(common.paths.resolve_analysis_root(run_root))
    target = _normalise_path(Path(save_root))
    if not analysis_root.is_relative_to(run_root) or analysis_root == run_root or not target.is_relative_to(analysis_root):
        msg = f"Refusing rebuild outside one exact artifact target: {target}"
        raise ValueError(msg)
    own_targets = {analysis_root / "id", analysis_root / "validation"}
    role_roots = {analysis_root / role for role in common.paths.ANALYSIS_OOD_ROLES}

    def is_role_target(path: Path) -> bool:
        return path in own_targets or (path.parent in role_roots and path.name not in {"", ".", ".."})

    is_step_target = artifact_plan.STEP_FOLDER_PATTERN.fullmatch(target.name) is not None and is_role_target(target.parent)
    if not is_role_target(target) and not is_step_target:
        msg = f"Refusing rebuild outside one exact artifact target: {target}"
        raise ValueError(msg)

    current = analysis_root
    for part in (Path(), *target.relative_to(analysis_root).parents[::-1], target.relative_to(analysis_root)):
        candidate = current if part == Path() else analysis_root / part
        if candidate.is_symlink():
            msg = f"Refusing rebuild outside one exact artifact target through symbolic link: {candidate}"
            raise ValueError(msg)
    return analysis_root, target


def _artifact_lock_path(*, run_dir: Path, save_root: Path) -> Path:
    """Return one centralized lock path outside an exact deletable artifact target."""
    _analysis_root, target = _validated_artifact_target(run_dir=run_dir, save_root=save_root)
    return common.paths.resolve_artifact_lock_path(target)


def _completion_marker_identity(path: Path) -> tuple[int, int, int, int] | None:
    """Return replacement-sensitive identity for one cache completion marker."""
    try:
        result = path.stat()
    except FileNotFoundError:
        return None
    return result.st_dev, result.st_ino, result.st_size, result.st_mtime_ns


def _indices_sha256(indices: Iterable[int]) -> str:
    """Hash ordered split membership without hashing dataset tensor contents."""
    return contracts.ordered_indices_sha256(indices)


def _build_artifact_request(
    *,
    run_dir: Path,
    role: artifact_plan.ArtifactRolePlan,
    device_resolution: DeviceResolution,
) -> ArtifactRequest:
    """
    Build and validate the complete semantic request for one artifact cache.

    This boundary admits the evaluable run, its exact saved split membership,
    the saved source dataset identity, the resolved task/objective, model capacity,
    normalizer, physics semantics, and runtime device decision. The current sources
    are opened and checked against that identity by inference when they are generated.
    Filesystem locations, mtimes, and byte sizes are intentionally excluded from the
    scientific identity so equivalent relocations remain comparable.

    Parameters
    ----------
    run_dir : pathlib.Path
        Evaluable run whose immutable evidence owns the artifacts.
    role : ArtifactRolePlan
        Saved ID-test, material-OOD, parameter-OOD or validation role to materialize, all sources in split order.
    device_resolution : DeviceResolution
        Already resolved execution-device decision.

    Returns
    -------
    ArtifactRequest
        Exact provenance document and complete ordered source membership.

    Raises
    ------
    RuntimeError, TypeError, ValueError
        If run evidence, dataset identity, split membership, or resolved
        semantics disagree or are incomplete.

    """
    run_dir = Path(run_dir).expanduser().resolve()
    admitted = experiments.run.validate_evaluable_run(run_dir)
    if artifact_plan.artifact_plan_from_completed(admitted, run_dir=run_dir).role(role.split) != role:
        msg = f"Requested {role.split!r} artifact role does not match the saved split of this run."
        raise RuntimeError(msg)
    run_config = admitted["config"]
    summary = admitted["summary"]
    data_cfg = run_config.get("data")
    run_cfg = run_config.get("run")
    model_cfg = run_config.get("model")
    loss_cfg = run_config.get("loss")
    evaluation_cfg = run_config.get("evaluation")
    if (
        not isinstance(data_cfg, Mapping)
        or not isinstance(run_cfg, Mapping)
        or not isinstance(model_cfg, Mapping)
        or not isinstance(loss_cfg, Mapping)
        or not isinstance(evaluation_cfg, Mapping)
    ):
        msg = f"config.yaml must contain data, run, model, loss, and evaluation mappings: {common.paths.resolve_run_config_path(run_dir)}"
        raise TypeError(msg)
    from src import learning  # noqa: PLC0415

    if not isinstance(device_resolution, learning.device.DeviceResolution):
        msg = "Artifact provenance requires one resolved runtime device decision."
        raise TypeError(msg)
    raw_batch_size = data_cfg.get("evaluation_batch_size")
    if isinstance(raw_batch_size, bool) or not isinstance(raw_batch_size, Integral) or int(raw_batch_size) <= 0:
        msg = "Evaluable run config data.evaluation_batch_size must be a positive integer."
        raise TypeError(msg)
    batch_size = int(raw_batch_size)
    task = experiments.config.loader.validate_resolved_task_contract(run_config)
    output_groups = contracts.output_group_payload(task.output_groups)
    normalizer_state = admitted.get("normalizer_state")
    if not isinstance(normalizer_state, Mapping):
        msg = "Evaluable run must contain the validated saved normalizer state."
        raise TypeError(msg)
    train_scales = contracts.output_scales(
        datasets.preprocessing.normalization.TrainScaling.from_state_dict(normalizer_state),
        output_fields=task.output_names,
    )
    source_indices = role.source_indices
    metrics = evaluation_cfg.get("metrics")
    if not isinstance(metrics, list):
        msg = "config.yaml evaluation.metrics must be a list."
        raise TypeError(msg)
    objective = experiments.config.loader.get_resolved_objective(run_config)
    physics_cfg = loss_cfg.get("physics")
    if not isinstance(physics_cfg, Mapping):
        msg = "config.yaml loss.physics must be a resolved mapping."
        raise TypeError(msg)
    physics_provenance: dict[str, Any] | None = None
    if task.physics.kind == domain.physics.contracts.STEADY_BRINKMAN_KIND:
        physics_provenance = contracts.steady_physics_provenance(task)

    raw_parameter_counts = summary.get("model_parameter_counts")
    parameter_counts: dict[str, int] | None = None
    if raw_parameter_counts is not None:
        if not isinstance(raw_parameter_counts, Mapping):
            msg = "Run summary model_parameter_counts must be a mapping when recorded."
            raise TypeError(msg)
        parameter_counts = {}
        for name in ("total", "trainable"):
            value = raw_parameter_counts.get(name)
            if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
                msg = "Run model_parameter_counts must contain positive integer total and trainable values."
                raise TypeError(msg)
            parameter_counts[name] = int(value)
    architecture = model_cfg.get("params")
    if not isinstance(architecture, Mapping):
        msg = "Resolved config model.params must be a mapping."
        raise TypeError(msg)

    model_provenance: dict[str, Any] = {
        "kind": model_cfg.get("kind"),
        "architecture": dict(architecture),
        "physics_enabled": physics_cfg.get("enabled") is True,
    }
    if parameter_counts is not None:
        model_provenance["parameter_counts"] = parameter_counts
    provenance: dict[str, Any] = {
        "producer": contracts.analysis_producer(task.id),
        "run": {
            "name": admitted["scientific_run_name"],
            "task": task.id,
            "task_contract_digest": task.contract_digest,
            "effective_config_digest": admitted["effective_config_digest"],
            "best_checkpoint_sha256": admitted["selected_checkpoint_sha256"],
            "best_checkpoint_epoch": admitted["selected_checkpoint_epoch"],
            "normalizer_sha256": admitted["normalizer_sha256"],
            "selected_checkpoint_role": admitted["selected_checkpoint_role"],
        },
        "model": model_provenance,
        "split_role": role.split,
        "dataset": role.dataset_provenance(),
        "selection": {
            "index_key": f"{role.split_role}_indices",
            "full_selected_case_count": len(source_indices),
            "effective_case_count": len(source_indices),
            "generation_limit": None,
            "full_ordered_source_indices_sha256": _indices_sha256(source_indices),
            "effective_ordered_source_indices_sha256": _indices_sha256(source_indices),
        },
        "normalizer": {
            "sha256": admitted["normalizer_sha256"],
            "identity": "saved_run_normalizer.pt",
            "fit_split": task.preprocessing.fit_split,
            "normalization": task.preprocessing.normalization,
            "output_scales": train_scales,
        },
        "evaluator": {
            "metrics": metrics,
            "objective": objective,
            "input_fields": list(task.input_names),
            "input_units": {field.name: field.unit for field in task.inputs},
            "output_fields": list(task.output_names),
            "output_units": {field.name: field.unit for field in task.outputs},
            "output_groups": output_groups,
            "physics_kind": task.physics.kind,
            "metric_evidence": contracts.metric_evidence_provenance(task),
        },
        "generation": {
            "effective_case_limit": None,
            "inference_batch_size": batch_size,
            "compression": "numpy savez_compressed",
        },
        "runtime": contracts.runtime_provenance(device_resolution.as_dict(), inference_batch_size=batch_size),
        "artifact_kind": contracts.STEADY_ARTIFACT_KIND,
    }
    if physics_provenance is not None:
        provenance["physics"] = physics_provenance
    return ArtifactRequest(
        provenance=provenance,
        source_indices=source_indices,
        batch_size=batch_size,
        case_ids=role.case_ids,
    )


def _runtime_identities(request: ArtifactRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the minimal dataset and model identities bound to timing."""
    run = request.provenance.get("run")
    if not isinstance(run, Mapping):
        msg = "Artifact request lacks timing identity provenance."
        raise TypeError(msg)
    return (
        timing.runtime_dataset_identity(request.provenance),
        {
            "run_name": run.get("name"),
            "effective_config_digest": run.get("effective_config_digest"),
            "best_checkpoint_sha256": run.get("best_checkpoint_sha256"),
        },
    )


def _report_admitted_target(table: SteadyTable | TransientTable) -> None:
    """Print the warning and timing lines both tasks share for one admitted target."""
    provenance: Mapping[str, Any] = table.metadata.artifact_provenance or {}
    report = provenance[timing.TIMING_KEY]["report"]
    validity_contract.report_invalid_predictions(provenance["evaluation"]["prediction_validity"])
    print(f"timing validated: neural-operator runtime measured for {len(report['cases'])} cases")


def _cache_has_outputs(*, save_root: Path, parquet_path: Path, npz_dir: Path) -> bool:
    """
    Detect any content that requires fail-closed cache admission.

    A non-empty target counts even when its files are unrecognized, preventing
    normal generation from overwriting interrupted or foreign content.
    """
    return any(
        (
            save_root.is_dir() and any(save_root.iterdir()),
            parquet_path.exists(),
            contracts.artifact_provenance_path(save_root).exists(),
            any(npz_dir.glob("*.npz")),
            any(save_root.glob(".*.tmp")),
            any(npz_dir.glob(".*.tmp")),
        )
    )


def _require_metadata_without_identity(raw_meta: Any, *, label: str) -> dict[str, Any]:
    """
    Parse one case metadata object while protecting authoritative identity fields.

    JSON text and mappings are accepted, but case/source/split identity keys are
    rejected because those values must come only from validated Parquet and NPZ
    scalar fields.
    """
    if not isinstance(raw_meta, str):
        msg = f"{label} metadata must be a JSON string."
        raise ArtifactCacheError(msg)
    try:
        metadata = json.loads(raw_meta)
    except json.JSONDecodeError as error:
        msg = f"{label} metadata is invalid JSON: {error}"
        raise ArtifactCacheError(msg) from error
    if not isinstance(metadata, dict):
        msg = f"{label} metadata must decode to an object."
        raise ArtifactCacheError(msg)
    reserved = {"case_index", "source_index", "split_local_index"}.intersection(metadata)
    if reserved:
        msg = f"{label} metadata duplicates reserved top-level identity fields: {sorted(reserved)}."
        raise ArtifactCacheError(msg)
    return metadata


def _require_provenance_string_list(value: Any, *, label: str) -> tuple[str, ...]:
    """Return one non-empty, duplicate-free JSON string list."""
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        msg = f"Artifact provenance {label} must be a non-empty list of strings."
        raise ArtifactCacheError(msg)
    values = tuple(value)
    if len(set(values)) != len(values):
        msg = f"Artifact provenance {label} contains duplicate field names."
        raise ArtifactCacheError(msg)
    return values


def _evaluator_artifact_contract(provenance: Mapping[str, Any]) -> _EvaluatorArtifactContract:
    """
    Resolve the exact evaluator payload contract from admitted provenance.

    Task identity, unique input/output order, units, task-owned output groups,
    raw saved training scales, declared group diagnostics, and physics kind are
    validated once and frozen for every subsequent Parquet/NPZ check.
    """
    evaluator = provenance.get("evaluator")
    if not isinstance(evaluator, Mapping):
        msg = "Artifact provenance must contain an evaluator mapping."
        raise ArtifactCacheError(msg)
    run = provenance.get("run")
    if not isinstance(run, Mapping):
        msg = "Artifact provenance must contain a run mapping."
        raise ArtifactCacheError(msg)
    task_id = run.get("task")
    if not isinstance(task_id, str) or not task_id:
        msg = "Artifact provenance run.task must be a non-empty string."
        raise ArtifactCacheError(msg)
    input_fields = _require_provenance_string_list(evaluator.get("input_fields"), label="evaluator.input_fields")
    output_fields = _require_provenance_string_list(evaluator.get("output_fields"), label="evaluator.output_fields")
    raw_units = evaluator.get("output_units")
    if not isinstance(raw_units, Mapping) or set(raw_units) != set(output_fields):
        msg = "Artifact provenance evaluator.output_units must map exactly the declared output fields."
        raise ArtifactCacheError(msg)
    if any(not isinstance(raw_units[name], str) or not raw_units[name] for name in output_fields):
        msg = "Artifact provenance evaluator.output_units values must be non-empty strings."
        raise ArtifactCacheError(msg)
    try:
        group_payload = contracts.output_group_payload(evaluator.get("output_groups", ()))
    except (TypeError, ValueError) as error:
        msg = f"Artifact evaluator output groups are invalid: {error}"
        raise ArtifactCacheError(msg) from error
    grouped_fields = tuple(field for group in group_payload for field in group["fields"])
    if grouped_fields != output_fields:
        msg = "Artifact evaluator output groups do not partition declared outputs in order."
        raise ArtifactCacheError(msg)

    normalizer = provenance.get("normalizer")
    try:
        train_scales = contracts.validated_train_scales(
            normalizer.get("output_scales") if isinstance(normalizer, Mapping) else None,
            fields=output_fields,
        )
    except (TypeError, ValueError) as error:
        msg = f"Artifact normalizer output_scales are invalid: {error}"
        raise ArtifactCacheError(msg) from error

    raw_metrics = evaluator.get("metrics")
    if not isinstance(raw_metrics, list):
        msg = "Artifact evaluator metrics must be a list."
        raise ArtifactCacheError(msg)
    group_fields = {tuple(group["fields"]) for group in group_payload}
    group_metric_columns: list[str] = []
    for metric in raw_metrics:
        if not isinstance(metric, Mapping) or metric.get("kind") not in {"group_rmse", "vector_rmse"}:
            continue
        metric_id = metric.get("id")
        raw_metric_fields = metric.get("fields")
        metric_fields = output_fields if raw_metric_fields == "all" else tuple(raw_metric_fields or ())
        if not isinstance(metric_id, str) or not metric_id or metric_fields not in group_fields:
            msg = "Artifact evaluator contains an invalid output-group diagnostic metric."
            raise ArtifactCacheError(msg)
        group_metric_columns.append(metric_id)
    if len(group_metric_columns) != len(set(group_metric_columns)):
        msg = "Artifact evaluator contains duplicate output-group diagnostic ids."
        raise ArtifactCacheError(msg)

    physics_kind = evaluator.get("physics_kind")
    if not isinstance(physics_kind, str) or not physics_kind:
        msg = "Artifact provenance evaluator.physics_kind must be a non-empty string."
        raise ArtifactCacheError(msg)
    return _EvaluatorArtifactContract(
        task_id=task_id,
        input_fields=input_fields,
        output_fields=output_fields,
        output_units=tuple(raw_units[name] for name in output_fields),
        output_groups=tuple((str(group["id"]), tuple(group["fields"])) for group in group_payload),
        train_scales=train_scales,
        group_metric_columns=tuple(group_metric_columns),
        physics_kind=physics_kind,
    )


def _require_npz_string_vector(value: np.ndarray, *, label: str) -> tuple[str, ...]:
    """Return an exact one-dimensional string vector from an NPZ payload."""
    if value.ndim != 1:
        msg = f"{label} must be a one-dimensional string array."
        raise ArtifactCacheError(msg)
    items = value.tolist()
    if not isinstance(items, list) or any(not isinstance(item, str) or not item for item in items):
        msg = f"{label} must contain only non-empty strings without object pickles."
        raise ArtifactCacheError(msg)
    return tuple(items)


def _require_finite_npz_array(value: np.ndarray, *, label: str, rank: int, finite: bool = True) -> np.ndarray:
    """Return a numeric NPZ array with the required rank; ``finite=False`` admits a non-finite prediction's values."""
    if value.ndim != rank or not np.issubdtype(value.dtype, np.number) or np.issubdtype(value.dtype, np.bool_):
        msg = f"{label} must be a rank-{rank} numeric array."
        raise ArtifactCacheError(msg)
    if finite and not np.isfinite(value).all():
        msg = f"{label} contains non-finite values."
        raise ArtifactCacheError(msg)
    return value


def _validate_npz_payload(
    path: Path,
    *,
    case_index: int,
    source_index: int,
    split_local_index: int,
    contract: _EvaluatorArtifactContract,
    prediction_validity: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...] | None]:
    """
    Validate one per-case NPZ against its row identity, validity document and evaluator contract.

    Generic tasks require exact input/output field declarations, finite raw and
    target tensors, and a stored prediction whose recomputed validity equals the
    row document. Prediction, error and residual arrays may be non-finite only for
    a NONFINITE case. Steady Brinkman tasks additionally require permeability,
    boundary pressure, coordinates, and residual arrays with the declared grid
    shape. Object arrays and undeclared keys are rejected.

    Returns
    -------
    tuple[dict[str, Any], tuple[str, ...] | None]
        Identity-free case metadata and, for Brinkman artifacts, permeability
        channel names used for cross-checking the corresponding Parquet row.

    Raises
    ------
    ArtifactCacheError
        If the file is unreadable or any schema, identity, field, unit, shape,
        finiteness, or numerical-consistency check fails.

    """
    common_fields = {
        "case_index",
        "source_index",
        "split_local_index",
        "meta",
        "pred",
        "gt",
        "err",
        "artifact_fields",
        "artifact_units",
        "x_raw",
        "y_raw",
        "input_fields",
        "output_fields",
        "output_units",
    }
    steady_fields = {
        "kappa_encoded",
        "kappa",
        "kappa_names",
        "p_in_bc",
        "coordinates",
        "Rx",
        "Ry",
        "flux_balance",
    }
    required_fields = common_fields | steady_fields if contract.is_steady_brinkman else common_fields
    try:
        with np.load(path, allow_pickle=False) as artifact:
            payload = {name: np.asarray(artifact[name]) for name in artifact.files}
    except (OSError, TypeError, ValueError, KeyError) as error:
        msg = f"Cached NPZ is unreadable or incompatible: {path}: {error}"
        raise ArtifactCacheError(msg) from error

    fields = set(payload)
    missing = required_fields.difference(fields)
    unexpected = fields.difference(required_fields)
    if missing or unexpected:
        msg = f"Cached NPZ schema mismatch for {path}: missing={sorted(missing)}, unexpected={sorted(unexpected)}."
        raise ArtifactCacheError(msg)

    actual_identity: dict[str, int] = {}
    for name in ("case_index", "source_index", "split_local_index"):
        value = payload[name]
        if value.shape != () or not np.issubdtype(value.dtype, np.integer) or np.issubdtype(value.dtype, np.bool_):
            msg = f"Cached NPZ {path} field {name!r} must be one integer scalar."
            raise ArtifactCacheError(msg)
        actual_identity[name] = int(value.item())
    expected_identity = {
        "case_index": case_index,
        "source_index": source_index,
        "split_local_index": split_local_index,
    }
    if actual_identity != expected_identity:
        msg = f"Cached NPZ identity mismatch for {path}: expected {expected_identity}, got {actual_identity}."
        raise ArtifactCacheError(msg)

    metadata = _require_metadata_without_identity(
        payload["meta"].item(),
        label=f"Cached NPZ {path}",
    )
    input_fields = _require_npz_string_vector(
        payload["input_fields"],
        label=f"Cached NPZ {path} input_fields",
    )
    output_fields = _require_npz_string_vector(
        payload["output_fields"],
        label=f"Cached NPZ {path} output_fields",
    )
    output_units = _require_npz_string_vector(
        payload["output_units"],
        label=f"Cached NPZ {path} output_units",
    )
    artifact_fields = _require_npz_string_vector(
        payload["artifact_fields"],
        label=f"Cached NPZ {path} artifact_fields",
    )
    artifact_units = _require_npz_string_vector(
        payload["artifact_units"],
        label=f"Cached NPZ {path} artifact_units",
    )
    expected_artifact_fields = (*contract.output_fields, "U") if contract.is_steady_brinkman else contract.output_fields
    expected_artifact_units = (*contract.output_units, contract.velocity_unit) if contract.is_steady_brinkman else contract.output_units
    if (
        input_fields != contract.input_fields
        or output_fields != contract.output_fields
        or output_units != contract.output_units
        or artifact_fields != expected_artifact_fields
        or artifact_units != expected_artifact_units
    ):
        msg = f"Cached NPZ declared fields or units do not match evaluator provenance: {path}"
        raise ArtifactCacheError(msg)

    finite = prediction_validity["status"] == validity_contract.VALID
    prediction = _require_finite_npz_array(payload["pred"], label=f"Cached NPZ {path} pred", rank=3, finite=finite)
    target = _require_finite_npz_array(payload["gt"], label=f"Cached NPZ {path} gt", rank=3)
    error_array = _require_finite_npz_array(payload["err"], label=f"Cached NPZ {path} err", rank=3, finite=finite)
    inputs = _require_finite_npz_array(payload["x_raw"], label=f"Cached NPZ {path} x_raw", rank=3)
    raw_targets = _require_finite_npz_array(payload["y_raw"], label=f"Cached NPZ {path} y_raw", rank=3)
    expected_prediction_channels = len(expected_artifact_fields)
    if prediction.shape != target.shape or prediction.shape != error_array.shape:
        msg = f"Cached NPZ pred/gt/err shapes differ: {path}"
        raise ArtifactCacheError(msg)
    if prediction.shape[0] != expected_prediction_channels:
        msg = f"Cached NPZ prediction channels do not match the task artifact schema: {path}"
        raise ArtifactCacheError(msg)
    recomputed = validity_contract.build_field_prediction_validity(prediction[: len(contract.output_fields)], channels=contract.output_fields)
    if recomputed != prediction_validity:
        msg = f"Cached NPZ prediction contradicts its prediction validity document: {path}"
        raise ArtifactCacheError(msg)
    if inputs.shape[0] != len(contract.input_fields) or raw_targets.shape[0] != len(contract.output_fields):
        msg = f"Cached NPZ raw tensor channels do not match declared task fields: {path}"
        raise ArtifactCacheError(msg)
    if inputs.shape[1:] != raw_targets.shape[1:] or prediction.shape[1:] != raw_targets.shape[1:]:
        msg = f"Cached NPZ raw and prediction spatial shapes differ: {path}"
        raise ArtifactCacheError(msg)
    if not np.allclose(error_array, prediction - target, rtol=1e-6, atol=1e-8, equal_nan=True):
        msg = f"Cached NPZ err is not pred - gt: {path}"
        raise ArtifactCacheError(msg)

    kappa_names: tuple[str, ...] | None = None
    if contract.is_steady_brinkman:
        spatial_shape = raw_targets.shape[1:]
        kappa_encoded = _require_finite_npz_array(
            payload["kappa_encoded"],
            label=f"Cached NPZ {path} kappa_encoded",
            rank=3,
        )
        kappa = _require_finite_npz_array(payload["kappa"], label=f"Cached NPZ {path} kappa", rank=3)
        kappa_names = _require_npz_string_vector(
            payload["kappa_names"],
            label=f"Cached NPZ {path} kappa_names",
        )
        if kappa.shape != kappa_encoded.shape or kappa.shape != (len(kappa_names), *spatial_shape):
            msg = f"Cached NPZ permeability arrays do not match kappa_names or spatial shape: {path}"
            raise ArtifactCacheError(msg)
        p_in_bc = _require_finite_npz_array(payload["p_in_bc"], label=f"Cached NPZ {path} p_in_bc", rank=3)
        if p_in_bc.shape != (1, *spatial_shape):
            msg = f"Cached NPZ p_in_bc shape does not match the task grid: {path}"
            raise ArtifactCacheError(msg)
        coordinates = _require_finite_npz_array(
            payload["coordinates"],
            label=f"Cached NPZ {path} coordinates",
            rank=3,
        )
        if coordinates.shape != (2, *spatial_shape):
            msg = f"Cached NPZ coordinates must contain x/y fields on the task grid: {path}"
            raise ArtifactCacheError(msg)
        for name in ("Rx", "Ry"):
            residual = _require_finite_npz_array(
                payload[name],
                label=f"Cached NPZ {path} {name}",
                rank=2,
                finite=finite,
            )
            if residual.shape != spatial_shape:
                msg = f"Cached NPZ {name} shape does not match the task grid: {path}"
                raise ArtifactCacheError(msg)
        flux_balance = _require_finite_npz_array(payload["flux_balance"], label=f"Cached NPZ {path} flux_balance", rank=1, finite=finite)
        if flux_balance.shape != spatial_shape[:1]:
            msg = f"Cached NPZ flux_balance must hold one value per grid row: {path}"
            raise ArtifactCacheError(msg)

    return metadata, kappa_names


def _require_parquet_string_sequence(value: Any, *, label: str) -> tuple[str, ...]:
    """Normalize a Parquet nested string sequence without accepting scalar text."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item for item in value):
        msg = f"{label} must contain a sequence of non-empty strings."
        raise ArtifactCacheError(msg)
    return tuple(value)


def _validate_staged_case_payloads(stage: Path, *, request: ArtifactRequest) -> None:
    """
    Open every staged steady NPZ once and bind its arrays and metadata to the staged rows.

    This writer-side content check complements the shared role validator, which
    binds schemas, digests, provenance and membership without opening arrays; the
    published digests then carry the checked bytes to every later cache hit and read.
    """
    contract = _evaluator_artifact_contract(request.provenance)
    rows = pd.read_parquet(stage / common.paths.ANALYSIS_ARTIFACTS_FILENAME)
    if len(rows) != len(request.source_indices):
        msg = f"Staged Parquet has {len(rows)} rows, but {len(request.source_indices)} were expected."
        raise ArtifactCacheError(msg)
    names = contracts.dataset_case_payload_filenames(request.case_ids)
    for position, (source_index, name) in enumerate(zip(request.source_indices, names, strict=True)):
        row = rows.iloc[position]
        metadata, kappa_names = _validate_npz_payload(
            stage / "npz" / name,
            case_index=source_index + 1,
            source_index=source_index,
            split_local_index=position,
            contract=contract,
            prediction_validity=validity_contract.admit_field_prediction_validity(row.loc["prediction_validity"], channels=contract.output_fields),
        )
        if _require_metadata_without_identity(row.loc["meta"], label=f"Staged Parquet row {position}") != metadata:
            msg = f"Staged Parquet and NPZ metadata differ at row {position}."
            raise ArtifactCacheError(msg)
        if contract.is_steady_brinkman and _require_parquet_string_sequence(row.loc["kappa_names"], label=f"Staged row {position}") != kappa_names:
            msg = f"Staged Parquet and NPZ kappa_names differ at row {position}."
            raise ArtifactCacheError(msg)


def _artifact_stage_root(save_root: Path) -> Path:
    """Return the one deterministic sibling stage of a target; it survives a failed build for inspection or reuse."""
    save_root.parent.mkdir(parents=True, exist_ok=True)
    return contracts.artifact_stage_path(save_root)


def _recorded_marker(marker: Path) -> object:
    """Return one parsed completion marker, or None when it is unreadable, so the freshness guard reports it as malformed."""
    try:
        return json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _clear_artifact_stage(stage: Path) -> None:
    """Remove one exact stage after refusing symbolic indirection."""
    if stage.is_symlink():
        message = f"Refusing to rebuild through a symbolic artifact stage: {stage}"
        raise ValueError(message)
    if stage.exists():
        shutil.rmtree(stage)


def _restore_published_targets(moved: Sequence[tuple[Path, Path, Path | None]]) -> list[tuple[Path, str]]:
    """Try to restore every target a failed publication touched, newest first; return each target left unrestored with its reason."""
    unrestored: list[tuple[Path, str]] = []
    for target, stage, backup in reversed(moved):
        try:
            if target.exists() and not stage.exists() and (backup is None or backup.exists()):
                target.replace(stage)  # the new role goes back to its stage
            if backup is not None and backup.exists() and not target.exists():
                backup.replace(target)
        except OSError as error:
            unrestored.append((target, f"{type(error).__name__}: {error}"))
    return unrestored


def _publish_staged_artifacts(*, run_dir: Path, stages: Sequence[tuple[Path, Path]]) -> None:
    """
    Publish validated sibling stages of one run at their exact run-owned targets, all or none.

    Every ``(save_root, staging_root)`` pair is checked before the first rename: the stage must be the deterministic
    sibling of its target and carry its provenance completion marker. A new target appears in one atomic rename. An
    existing target is first renamed to a unique backup, so it is briefly absent but never mixed. If any rename fails,
    every target this call already published is moved back to its stage and every backup back to its target before the
    exception escapes, so a run never holds some new roles beside the stale ones they were to replace. The rollback
    attempts every target even when one restore fails. A successful publication removes the backups on a best-effort
    basis. A hard crash between renames can still leave a published role or a backup; the reader refuses mixed
    producers and the next build refuses a backup.

    Raises
    ------
    ValueError
        If a stage is not the deterministic stage sibling of its target.
    ArtifactCacheError
        If a stage lacks its completion marker, or if the rollback left a target unrestored (naming each).

    """
    checked: list[tuple[Path, Path]] = []
    for save_root, staging_root in stages:
        _analysis_root, target = _validated_artifact_target(run_dir=run_dir, save_root=save_root)
        stage = _normalise_path(staging_root)
        if stage != contracts.artifact_stage_path(target):
            msg = f"Artifact staging root is not the expected sibling of the exact target: {stage}"
            raise ValueError(msg)
        if not contracts.artifact_provenance_path(stage).is_file():
            msg = f"Refusing to publish an artifact stage without its completion marker: {stage}"
            raise ArtifactCacheError(msg)
        checked.append((target, stage))

    moved: list[tuple[Path, Path, Path | None]] = []
    try:
        for target, stage in checked:
            backup = target.with_name(f".{target.name}.backup.{uuid4().hex}") if target.exists() else None
            if backup is not None:
                target.replace(backup)
            moved.append((target, stage, backup))
            stage.replace(target)
    except BaseException as error:
        unrestored = _restore_published_targets(moved)
        if unrestored:
            msg = (
                "Artifact publication failed and its rollback left unrestored: "
                + "; ".join(f"{target} ({reason})" for target, reason in unrestored)
                + ". Restore each from its backup or stage before any further build of this run."
            )
            raise ArtifactCacheError(msg) from error
        raise
    for _target, _stage, backup in moved:
        if backup is not None:
            with suppress(OSError):
                shutil.rmtree(backup)


def _progress_reporter(
    *,
    completed: Mapping[str, Any],
    task: str,
    total_cases: int,
    split: str,
    device_resolution: DeviceResolution,
    output_root: Path,
) -> artifact_performance.ArtifactProgressReporter:
    """Build and start the one progress reporter both tasks share from admitted run metadata."""
    config = completed.get("config")
    training = config.get("training") if isinstance(config, Mapping) else None
    raw_stage = training.get("comparison_arm") or training.get("stage") if isinstance(training, Mapping) else None
    reporter = artifact_performance.ArtifactProgressReporter(
        task=task,
        run=str(completed.get("scientific_run_name") or "run"),
        stage_label=str(raw_stage or "run"),
        checkpoint_label="best",
        device=device_resolution.device,
        dtype=contracts.INFERENCE_PRECISION,
        total_cases=total_cases,
        split=split,
        output_root=output_root,
    )
    reporter.startup()
    return reporter


def _require_requested_airflow(document: object, airflow: transient.AirflowRequest | None, *, unit: str, remedy: str) -> None:
    """Refuse a result whose recorded airflow run is not exactly this request's, both absent included."""
    if (mismatch := transient.describe_airflow_mismatch(contracts.recorded_airflow_run(document), airflow)) is not None:
        msg = f"{unit} {mismatch}, or {remedy}."
        raise ArtifactCacheError(msg)


def _transient_target_build(
    *,
    run_dir: Path,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
    device_resolution: DeviceResolution,
    dataset_root: Path,
    airflow: transient.AirflowRequest | None,
) -> _TargetBuild:
    """Bind the transient sequence writer, which resumes an incomplete stage case by case."""
    from src.analysis.evaluation import evaluation_transient_artifact as sequence_artifact  # noqa: PLC0415

    def generate(stage: Path, reporter: artifact_performance.ArtifactProgressReporter) -> None:
        transient.generate_transient_role_artifact(
            run_dir=run_dir,
            role=role,
            device_resolution=device_resolution,
            dataset_root=dataset_root,
            staging_root=stage,
            completed=completed,
            progress_reporter=reporter,
            airflow=airflow,
        )

    return _TargetBuild(
        case_ids=role.case_ids,
        generate=generate,
        finish_stage=sequence_artifact.cleanup_transient_resume_metadata,
    )


def _steady_target_build(
    *,
    run_dir: Path,
    task: domain.tasks.spec.TaskSpec,
    role: artifact_plan.ArtifactRolePlan,
    device_resolution: DeviceResolution,
    dataset_root: Path,
    save_root: Path,
) -> _TargetBuild:
    """Bind the steady writer; batch-amortized timing cannot resume per case, so an incomplete stage restarts whole."""
    request = _build_artifact_request(run_dir=run_dir, role=role, device_resolution=device_resolution)
    split = role.split
    storage_root = common.paths.storage_root_for_datasets_root(dataset_root)

    def generate(stage: Path, reporter: artifact_performance.ArtifactProgressReporter) -> None:
        from src import learning  # noqa: PLC0415

        _clear_artifact_stage(stage)
        timing_cases: list[dict[str, Any]] = []
        with reporter.phase("model_setup"):
            sources = artifact_plan.generation_case_sources(role, task=task.id, storage_root=storage_root)
            solver_cases = {case_id: timing.solver_case_timing(source.load_timing()) for case_id, source in sources.items()}
            model, loader, scaling, device = learning.inference.context.load_inference_context_with_resolution(
                run_dir=run_dir,
                device_resolution=device_resolution,
                dataset_root=dataset_root,
                split=role.split_role,
                batch_size=request.batch_size,
            )
        try:
            with reporter.phase("inference"):
                timing.warm_up_forward(
                    representative_batch=next(iter(loader)),
                    model=model,
                    scaling=scaling,
                    device=device,
                    passes=timing.WARMUP_PASSES,
                )
                generation.generate_artifacts(
                    task=task,
                    model=model,
                    loader=loader,
                    scaling=scaling,
                    device=device,
                    save_root=stage,
                    publication_root=save_root,
                    provenance=request.provenance,
                    case_ids=request.case_ids,
                    timing_cases=timing_cases,
                    progress_reporter=reporter,
                )
            dataset_identity, model_identity = _runtime_identities(request)
            report = timing.build_runtime_comparison(
                split_role=split,
                dataset_identity=dataset_identity,
                model_identity=model_identity,
                neural_runtime=timing.neural_runtime_metadata(device_metadata=device_resolution.as_dict(), model=model),
                batch_size=request.batch_size,
                cases=timing_cases,
                solver_cases=solver_cases,
            )
        finally:
            del model, loader, scaling
            cleanup_runtime(device)
        timing.write_stage_timing(stage, {"report": report})

    return _TargetBuild(
        case_ids=request.case_ids,
        generate=generate,
        finish_stage=lambda stage: _validate_staged_case_payloads(stage, request=request),
    )


@dataclass(frozen=True)
class _StagedTarget:
    """One validated, still unpublished stage, with the admission and progress report its publication completes."""

    save_root: Path
    stage: Path
    admit: Callable[[Path], SteadyTable | TransientTable]
    reporter: artifact_performance.ArtifactProgressReporter


def _publish_and_admit(run_dir: Path, staged: Sequence[_StagedTarget]) -> list[SteadyTable | TransientTable]:
    """Publish the validated stages of one run together, then admit and report every published target in order."""
    finished = 0
    try:
        _publish_staged_artifacts(run_dir=run_dir, stages=[(target.save_root, target.stage) for target in staged])
        frames: list[SteadyTable | TransientTable] = []
        for target in staged:
            with target.reporter.phase("publication"):
                frame = target.admit(target.save_root)
            target.reporter.done()
            finished += 1
            _report_admitted_target(frame)
            frames.append(frame)
    except BaseException:
        for target in staged[finished:]:
            target.reporter.failure()
        raise
    return frames


def _run_or_load_artifacts_locked(
    *,
    run_dir: Path,
    dataset_name: str,
    split: ArtifactSplit,
    device_resolution: DeviceResolution,
    dataset_root: Path,
    airflow: transient.AirflowRequest | None = None,
    time_step_h: float | None = None,
) -> SteadyTable | TransientTable:
    """Load or generate and publish one target of one run; the caller holds the run-wide and target locks."""
    outcome = _load_or_stage_locked(
        run_dir=run_dir,
        dataset_name=dataset_name,
        split=split,
        device_resolution=device_resolution,
        dataset_root=dataset_root,
        rebuild=False,
        airflow=airflow,
        time_step_h=time_step_h,
    )
    return _publish_and_admit(run_dir, (outcome,))[0] if isinstance(outcome, _StagedTarget) else outcome


def _load_or_stage_locked(
    *,
    run_dir: Path,
    dataset_name: str,
    split: ArtifactSplit,
    device_resolution: DeviceResolution,
    dataset_root: Path,
    rebuild: bool,
    airflow: transient.AirflowRequest | None = None,
    time_step_h: float | None = None,
) -> SteadyTable | TransientTable | _StagedTarget:
    """
    Load one valid target of a run and saved split, or generate and validate its stage without publishing it.

    Reuses existing Parquet+NPZ artifacts only after exact provenance and
    payload validation. If artifacts do not exist, runs split-aware inference via
    learning.inference.context.load_inference_context() and generates
    Parquet+NPZ artifacts via generation.generate_artifacts() into the stage.

    Parameters
    ----------
    run_dir : Path
        Current run directory satisfying the saved-run contract.
    dataset_name : str
        Logical dataset name used for artifact file naming.
    split : {"eval", "material_ood", "parameter_ood", "validation"}
        Saved split role to load: "eval" is the ID-test membership, "material_ood" and "parameter_ood"
        the declared material and parameter holdouts, "validation" the recorded validation membership.
    device_resolution : DeviceResolution
        Immutable device decision resolved once at the artifact boundary.
    dataset_root : Path
        Current final-dataset root.
    rebuild : bool
        Force staged regeneration of this target. Only the run-level rebuild passes it, after it checked that the
        rebuild names every held-out role of other analysis code, so the sibling check is skipped here.
    airflow : transient.AirflowRequest | None, optional
        The steady run of condition C (transient only); an existing target or complete stage must record the same run.
    time_step_h : float | None, optional
        Evaluated model step of a transient run in hours; None selects its only trained step.

    Returns
    -------
    SteadyTable, TransientTable or _StagedTarget
        The validated table of a valid existing target, or the validated stage the caller publishes.

    Notes
    -----
    - Artifacts cached in analysis/id, analysis/validation or analysis/<material_ood|parameter_ood>/<dataset_name>/, a transient
      role below in its evaluated step's folder dt-<step>h[-untrained]/, as artifacts.parquet plus npz/.
    - ID and OOD evaluation always use saved split membership.
    - One validator (``evaluation_artifact_loader.admit_role_artifact``) admits the stage, a cache hit and the published target.
    - The deterministic stage ``.<target>.stage`` survives a failure; a complete stage is reused only after admission,
      an incomplete one resumes per case (transient) or restarts whole (steady).
    - The timing block is written into the stage before validation, so a timing failure publishes nothing.

    """
    from src.analysis.evaluation import evaluation_artifact_loader as artifact_loader  # noqa: PLC0415

    dataset_name = common.paths.validate_logical_name(dataset_name, label="dataset_name")
    if split not in artifact_plan.ARTIFACT_SPLITS:
        msg = f"Artifact split must be one of {list(artifact_plan.ARTIFACT_SPLITS)}."
        raise ValueError(msg)
    completed = experiments.run.validate_completed_run(run_dir)
    task = experiments.config.loader.validate_resolved_task_contract(completed["config"])
    if airflow is not None and task.id != "transient_drying":
        msg = f"--airflow-run-dir adds condition C to transient_drying artifacts only; {run_dir.name} is a {task.id} run."
        raise ValueError(msg)
    plan = artifact_plan.artifact_plan_from_completed(completed, run_dir=run_dir, time_step_h=time_step_h)
    role = plan.role(split)
    if role.dataset_name != dataset_name:
        msg = f"Requested dataset {dataset_name!r} does not match the saved {split!r} artifact Dataset {role.dataset_name!r}."
        raise RuntimeError(msg)
    save_root = role.root(run_dir)
    if role.evaluation_step is not None:
        artifact_loader.refuse_step_less_artifact(role, run_dir=run_dir, airflow_run_dir=None if airflow is None else airflow.run_dir)
    label = artifact_performance.split_label(split)
    print(f"artifacts for {run_dir.name} | {label} | dataset {dataset_name}")
    print(f"      run_dir={run_dir}")
    print(f"      save_root={save_root}")

    def admit(root: Path) -> SteadyTable | TransientTable:
        try:
            artifact = artifact_loader.admit_role_artifact(
                run_dir,
                completed,
                selection_role=artifact_plan.dataset_role_of(split),
                root=root,
                time_step_h=time_step_h,
            )
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
            msg = (
                f"Artifact cache is incompatible for {run_dir.name}/{split}/{dataset_name}: {type(error).__name__}: {error}. "
                "Rerun only this exact target with --rebuild."
            )
            raise ArtifactCacheError(msg) from error
        artifact.close()  # the build reports and returns the table only, so a transient sequence index is released here
        return artifact.table

    unit = f"{run_dir.name}/{split}/{dataset_name}"
    if not rebuild and _cache_has_outputs(
        save_root=save_root, parquet_path=save_root / common.paths.ANALYSIS_ARTIFACTS_FILENAME, npz_dir=save_root / "npz"
    ):
        print(f"[VALIDATE] {run_dir.name} | {label} | {dataset_name} (existing cache)")
        frame = admit(save_root)
        # Admission validated the recorded producer as evidence; only this requested result is compared with the running code.
        contracts.require_current_analysis(frame.metadata.artifact_provenance, task_id=task.id, unit=f"Artifact {unit}")
        if airflow is not None:  # a published result is kept for a request without an airflow run, whatever it records
            _require_requested_airflow(frame.metadata.artifact_provenance, airflow, unit=f"Artifact {unit}", remedy="rerun it with --rebuild")
        print(f"[LOAD] {run_dir.name} | {label} | {dataset_name} (validated cache)")
        _report_admitted_target(frame)
        return frame
    if not rebuild and save_root.exists() and (save_root.is_symlink() or not save_root.is_dir()):
        msg = f"Artifact target is unsafe; rerun only this exact target with --rebuild: {save_root}"
        raise ArtifactCacheError(msg)
    # A held-out role generated beside one of other analysis code would leave the run with two producers; --rebuild replaces them all.
    if not rebuild and (sibling := _sibling_from_other_analysis(run_dir=run_dir, plan=plan, task_id=task.id, split=split)):
        msg = (
            f"Artifact {unit} would leave {run_dir.name} with two analysis producers: its published {sibling} artifact "
            f"comes from other analysis code; rebuild it with --split {artifact_plan.dataset_role_of(sibling)} --rebuild."
        )
        raise ArtifactCacheError(msg)
    stage_marker = contracts.artifact_provenance_path(contracts.artifact_stage_path(save_root))
    if not rebuild and stage_marker.is_file():
        # A complete stage would be published as this requested result, so it must come from the running analysis code
        # and record exactly the requested airflow run, or none for a request without one.
        contracts.require_current_analysis(_recorded_marker(stage_marker), task_id=task.id, unit=f"Artifact stage {unit}")
        _require_requested_airflow(_recorded_marker(stage_marker), airflow, unit=f"Artifact stage {unit}", remedy="rerun it with --rebuild")

    build = (
        _transient_target_build(
            run_dir=run_dir,
            completed=completed,
            role=role,
            device_resolution=device_resolution,
            dataset_root=dataset_root,
            airflow=airflow,
        )
        if task.id == "transient_drying"
        else _steady_target_build(
            run_dir=run_dir,
            task=task,
            role=role,
            device_resolution=device_resolution,
            dataset_root=dataset_root,
            save_root=save_root,
        )
    )
    reporter = _progress_reporter(
        completed=completed,
        task=task.id,
        total_cases=len(build.case_ids),
        split=split,
        device_resolution=device_resolution,
        output_root=save_root,
    )
    stage = _artifact_stage_root(save_root)
    try:
        if rebuild:
            _clear_artifact_stage(stage)
        if contracts.artifact_provenance_path(stage).is_file():
            with reporter.phase("finalization"):
                for case_id in build.case_ids:
                    reporter.case_reused(case_id=case_id, material=case_id.split("__", 1)[0])
        else:
            build.generate(stage, reporter)
        timing.write_stage_timing(stage, {"operational_performance": reporter.final_snapshot()})
        with reporter.phase("validation"):
            build.finish_stage(stage)
            admit(stage)
    except BaseException:
        reporter.failure()
        raise
    finally:
        cleanup_runtime(device_resolution.device)
    return _StagedTarget(save_root=save_root, stage=stage, admit=admit, reporter=reporter)


def run_or_load_artifacts(
    *,
    run_dir: Path,
    dataset_name: str,
    split: ArtifactSplit,
    device_resolution: DeviceResolution,
    dataset_root: Path,
    airflow: transient.AirflowRequest | None = None,
    time_step_h: float | None = None,
) -> SteadyTable | TransientTable:
    """
    Validate, reuse, or atomically generate one split-qualified artifact cache; replacing one is a run-level rebuild.

    Parameters
    ----------
    run_dir : pathlib.Path
        Current evaluable run with immutable config/checkpoint/split identity.
    dataset_name : str
        Logical dataset required by the saved split metadata.
    split : {"eval", "material_ood", "parameter_ood", "validation"}
        Saved membership role. ``eval`` publishes under ``analysis/id``, ``validation`` under ``analysis/validation``, an OOD
        role under ``analysis/<role>/<dataset>``.
    device_resolution : DeviceResolution
        Device decision resolved once before any inference allocation.
    dataset_root : pathlib.Path
        Final training-dataset root.
    airflow : transient.AirflowRequest | None, optional
        Admitted steady run (``transient.resolve_airflow_request``) whose predicted airflow adds condition C to a
        transient target; an existing target must record the same run.
    time_step_h : float | None, optional
        Evaluated model step of a transient run in hours (its folder ``dt-<step>h[-untrained]`` below the role root);
        None selects its only trained step.

    Returns
    -------
    SteadyTable | TransientTable
        The role table admitted by the shared role validator, as ``load_run_artifacts`` returns it with its validated
        record; a transient role's sequence index is closed, since the build hands on only the table.

    Raises
    ------
    ArtifactCacheError
        If existing schema, identity, aggregate, or payload evidence is invalid.
    FileNotFoundError
        If required evaluable-run evidence or a final-dataset artifact is absent.
    TypeError, ValueError, RuntimeError
        If request semantics, saved membership, device resolution, or generated
        payloads violate the current contract.

    Notes
    -----
    The shared run reader lease excludes lifecycle writers; one run-wide artifact
    lock serializes the builds of one run, and the target-specific lock marks the
    target's active writer for run inspection. A target is generated and validated in its sibling stage before it is
    published. Provenance remains the final completion marker. A held-out target is not generated beside another
    published held-out role of other analysis code, so the held-out roles of one run never gain a second producer;
    validation is checked for its own freshness only.

    """
    logical_dataset_name = common.paths.validate_logical_name(dataset_name, label="dataset_name")
    save_root = _role_target(run_dir, split, time_step_h).root(run_dir)
    with _run_artifact_locks(run_dir, (save_root,)):
        return _run_or_load_artifacts_locked(
            run_dir=run_dir,
            dataset_name=logical_dataset_name,
            split=split,
            device_resolution=device_resolution,
            dataset_root=dataset_root,
            airflow=airflow,
            time_step_h=time_step_h,
        )


def _refuse_interrupted_publication(run_dir: Path) -> None:
    """Refuse a build of a run whose analysis tree still holds the backup of an interrupted publication."""
    analysis_root = common.paths.resolve_analysis_root(run_dir)
    ood_roots = tuple(analysis_root / role for role in common.paths.ANALYSIS_OOD_ROLES)
    # A step-bound transient target's backup lies beside it, in analysis/id, analysis/validation or a folder below analysis/<OOD role>.
    ood_folders = (folder for root in ood_roots if root.is_dir() for folder in root.iterdir() if folder.is_dir())
    role_folders = (analysis_root / "id", analysis_root / "validation", *ood_folders)
    parents = (analysis_root, *ood_roots, *role_folders)
    leftovers = sorted(path for parent in parents if parent.is_dir() for path in parent.glob(".*.backup.*"))
    if leftovers:
        # A backup can hold the only copy of the replaced target, so it is never deleted or restored automatically.
        msg = (
            f"An interrupted publication left backups in {run_dir.name}: {', '.join(str(path) for path in leftovers)}. "
            "Each holds the role its build replaced: move it back if its target is missing; otherwise the target holds the newer role "
            "and the backup may be deleted, after which a read names any roles left to rebuild together. Then rerun the build."
        )
        raise ArtifactCacheError(msg)


@contextmanager
def _run_artifact_locks(run_dir: Path, save_roots: Sequence[Path]) -> Iterator[None]:
    """Hold the run reader lease, the run-wide artifact lock and the lock of every target, then refuse an interrupted publication."""
    with ExitStack() as locks:
        locks.enter_context(experiments.run.run_reader_lease(run_dir))
        # Builds of one run are serialized, so the sibling producer check still holds when a target is published.
        run_lock = common.paths.resolve_artifact_lock_path(common.paths.resolve_analysis_root(run_dir))
        locks.enter_context(common.locking.exclusive_file_lock(run_lock, blocking=True))
        for save_root in save_roots:
            locks.enter_context(common.locking.exclusive_file_lock(_artifact_lock_path(run_dir=run_dir, save_root=save_root), blocking=True))
        _refuse_interrupted_publication(run_dir)
        yield


def _require_every_stale_role_named(
    plan: artifact_plan.ArtifactPlan, roles: Sequence[ArtifactDatasetRole], airflow: transient.AirflowRequest | None
) -> None:
    """Refuse a rebuild that would leave a held-out role of other analysis code beside a held-out one it replaces; its command keeps ``airflow``."""
    from src.analysis.evaluation import evaluation_artifact_loader as artifact_loader  # noqa: PLC0415

    stale_splits = _splits_of_other_analysis(run_dir=plan.run_dir, plan=plan, task_id=plan.task, roles=roles)
    stale = [artifact_plan.dataset_role_of(split) for split in stale_splits]
    unnamed = [role for role in stale if role not in roles]
    if unnamed:
        affected: dict[ArtifactDatasetRole, Path] = {
            role.dataset_role: role.root(plan.run_dir) for role in plan.roles if role.dataset_role in roles or role.dataset_role in stale
        }
        command = artifact_loader.rebuild_command(
            run_dir=plan.run_dir,
            roots=affected,
            airflow_run_dir=None if airflow is None else airflow.run_dir,
            time_step_h=None if plan.evaluation_step is None else plan.evaluation_step.time_step_h,
        )
        msg = (
            f"Rebuilding {list(roles)} of {plan.run_dir.name} would leave its {unnamed} artifacts of other analysis code beside them, "
            f"two analysis producers in one run; rebuild every affected role together:\n  {command}"
        )
        raise ArtifactCacheError(msg)


def _rebuild_run_roles(
    *,
    plan: artifact_plan.ArtifactPlan,
    roles: Sequence[ArtifactDatasetRole],
    device_resolution: DeviceResolution,
    dataset_root: Path,
    airflow: transient.AirflowRequest | None = None,
) -> dict[str, SteadyTable | TransientTable]:
    """
    Rebuild the named roles of one run so that its held-out roles keep one analysis producer; return their tables by artifact split.

    A rebuild of a held-out role must name every held-out role of other analysis code (refused before any inference otherwise). Each
    named target is regenerated and validated in its stage; only when every stage is valid are they published together,
    all or none when a rename fails and the rollback succeeds, so a failed role never leaves a new artifact beside a
    stale sibling: its validated sibling stages stay unpublished. A failed rollback names the roles it could not
    restore, and a hard crash between renames can leave some roles published. A target a concurrent builder
    republished after this request was observed wins and is validated instead.
    """
    run_dir = plan.run_dir
    selected = [role for role in plan.roles if role.dataset_role in roles]
    save_roots = {role.split: role.root(run_dir) for role in selected}
    observed = {split: _completion_marker_identity(contracts.artifact_provenance_path(root)) for split, root in save_roots.items()}
    with _run_artifact_locks(run_dir, tuple(save_roots.values())):
        _require_every_stale_role_named(plan, roles, airflow)
        outcomes: dict[str, SteadyTable | TransientTable | _StagedTarget] = {}
        for role in selected:
            current = _completion_marker_identity(contracts.artifact_provenance_path(save_roots[role.split]))
            outcomes[role.split] = _load_or_stage_locked(
                run_dir=run_dir,
                dataset_name=role.dataset_name,
                split=role.split,
                device_resolution=device_resolution,
                dataset_root=dataset_root,
                rebuild=current is None or current == observed[role.split],
                airflow=airflow,
                time_step_h=None if role.evaluation_step is None else role.evaluation_step.time_step_h,
            )
        published = iter(_publish_and_admit(run_dir, [outcome for outcome in outcomes.values() if isinstance(outcome, _StagedTarget)]))
        return {split: next(published) if isinstance(outcome, _StagedTarget) else outcome for split, outcome in outcomes.items()}


@dataclass(frozen=True)
class ScopedTransientArtifact:
    """Report one validated noncanonical transient debug artifact."""

    root: Path
    split: ArtifactDatasetRole
    dataset_name: str
    case_ids: tuple[str, ...]
    identity_sha256: str


@dataclass(frozen=True)
class PreparedRunArtifacts:
    """
    Report read-only, path-based artifact loading.

    Parameters
    ----------
    loaded_run : LoadedRunArtifacts
        Validated run and the selected role-local artifacts.
    role_actions : dict[str, str]
        Selected role to ``reused`` or, for an explicit scoped root, ``reused_scoped_partial``.

    """

    loaded_run: LoadedRunArtifacts
    role_actions: dict[str, str]


def load_prepared_run_artifacts(
    run_dir: Path | str,
    *,
    artifact_roles: tuple[ArtifactDatasetRole, ...] | None = None,
    artifact_root_overrides: Mapping[ArtifactDatasetRole, Path | str] | None = None,
    time_step_h: float | None = None,
) -> PreparedRunArtifacts:
    """
    Load the selected valid artifacts of one run read-only; preparation never builds, rebuilds or runs inference.

    Every held-out role is released only by the explicit artifact build, and the validation role is read only when named, so a
    missing, partial, corrupt, stale or incompatible role is refused by the path loader with the command that builds exactly it.
    Existing roles are read as historical evidence whatever analysis code produced them, but the roles read from one
    run must share one producer. This service never changes lifecycle status. A transient run is read at ``time_step_h``,
    by default at its only trained step.
    """
    from src.analysis.evaluation import evaluation_artifact_loader as artifact_loader  # noqa: PLC0415

    path = Path(run_dir).expanduser().resolve()
    loaded = artifact_loader.load_run_artifacts(
        path,
        artifact_roles=artifact_roles,
        artifact_root_overrides=artifact_root_overrides,
        time_step_h=time_step_h,
    )
    overrides = {} if artifact_root_overrides is None else dict(artifact_root_overrides)
    return PreparedRunArtifacts(
        loaded_run=loaded,
        role_actions={role: "reused_scoped_partial" if role in overrides else "reused" for role in loaded.role_artifacts()},
    )


def _sibling_from_other_analysis(
    *,
    run_dir: Path,
    plan: artifact_plan.ArtifactPlan,
    task_id: str,
    split: ArtifactSplit,
) -> ArtifactSplit | None:
    """Return another published split that ``split`` shares its producer with and that comes from other analysis code, otherwise None."""
    stale = _splits_of_other_analysis(run_dir=run_dir, plan=plan, task_id=task_id, roles=(artifact_plan.dataset_role_of(split),))
    return next((sibling for sibling in stale if sibling != split), None)


def _splits_of_other_analysis(
    *, run_dir: Path, plan: artifact_plan.ArtifactPlan, task_id: str, roles: Sequence[ArtifactDatasetRole]
) -> tuple[ArtifactSplit, ...]:
    """
    Return every published held-out split, in plan order, that a build of ``roles`` would leave beside it with other analysis code.

    The held-out roles of a run are read together, so they share one producer. Validation is read alone: its artifact never
    counts here, and a build of validation alone has no split to share a producer with.
    """
    current = contracts.ANALYSIS_PROJECTIONS[task_id].sha256()
    stale: list[ArtifactSplit] = []
    for role in plan.roles if set(roles).intersection(artifact_plan.HELD_OUT_DATASET_ROLES) else ():
        marker = contracts.artifact_provenance_path(role.root(run_dir))
        if role.dataset_role not in artifact_plan.HELD_OUT_DATASET_ROLES or not marker.is_file():
            continue
        recorded = _recorded_marker(marker)
        producer = recorded.get("producer") if isinstance(recorded, Mapping) else None
        if (producer.get("analysis_sha256") if isinstance(producer, Mapping) else None) != current:
            stale.append(role.split)
    return tuple(stale)


def _publish_scoped_transient_stage(*, target: Path, stage: Path) -> None:
    """Publish one validated scoped stage without overwriting a concurrent target."""
    if target.exists() or target.is_symlink():
        message = f"Scoped artifact output appeared concurrently: {target}"
        raise FileExistsError(message)
    stage.replace(target)


@contextmanager
def _scoped_output_lock(target: Path) -> Iterator[None]:
    """Hold the one scoped build's lock on an absent ``target`` without waiting; a build already holding it refuses this one."""
    with ExitStack() as stack:
        try:
            stack.enter_context(common.locking.exclusive_file_lock(target.parent / f".{target.name}.scoped.lock", blocking=False))
        except common.locking.FileLockUnavailableError as error:
            msg = f"Another scoped build into {target} holds it; wait for that build or choose another output."
            raise RuntimeError(msg) from error
        if target.exists() or target.is_symlink():
            msg = f"Scoped artifact output already exists; refusing to overwrite it: {target}"
            raise FileExistsError(msg)
        yield


def _require_staged_selection(stage: Path, selected_role: artifact_plan.ArtifactRolePlan, airflow: transient.AirflowRequest | None = None) -> None:
    """Refuse a complete scoped stage of an earlier attempt whose cases, evaluated step, airflow run or analysis code differ from this request."""
    document = json.loads(contracts.artifact_provenance_path(stage).read_text(encoding="utf-8"))
    evaluation = document.get("evaluation") if isinstance(document, dict) else None
    scope = evaluation.get("scope") if isinstance(evaluation, dict) else None
    staged = scope.get("selected_case_ids") if isinstance(scope, dict) else None
    requested = [case_id for source_case_ids in selected_role.case_ids_by_source for case_id in source_case_ids]
    remedy = "delete the stale stage and rerun (bounded generation takes no --rebuild)."
    if staged != requested:
        msg = f"Scoped artifact stage {stage} holds cases {staged}, but this request selects {requested}; {remedy}"
        raise ValueError(msg)
    staged_step = evaluation.get("evaluated_step") if isinstance(evaluation, dict) else None
    step = None if selected_role.evaluation_step is None else selected_role.evaluation_step.as_dict()
    if step is None or staged_step != step:
        msg = f"Scoped artifact stage {stage} was evaluated at {staged_step}, but this request evaluates {step}; {remedy}"
        raise ValueError(msg)
    if (mismatch := transient.describe_airflow_mismatch(contracts.recorded_airflow_run(document), airflow)) is not None:
        msg = f"Scoped artifact stage {stage} {mismatch}, or {remedy}"
        raise ValueError(msg)
    # The complete stage would be published as this request's result, so it must come from the running analysis code.
    producer = document.get("producer") if isinstance(document, dict) else None
    common.code_identity.require_current_implementation(
        contracts.ANALYSIS_PROJECTIONS["transient_drying"],
        producer.get("analysis_sha256") if isinstance(producer, Mapping) else None,
        unit=f"Scoped artifact stage {stage}",
        remedy=remedy,
    )


def build_scoped_transient_artifact(
    *,
    run_dir: Path | str,
    dataset_root: Path | str,
    output_root: Path | str,
    split: ArtifactDatasetRole,
    case_ids: Sequence[str] | None = None,
    one_case: bool = False,
    device_policy: str = "auto",
    airflow_run_dir: Path | str | None = None,
    time_step_h: float | None = None,
) -> ScopedTransientArtifact:
    """
    Generate selected transient cases into one explicit noncanonical root; ``airflow_run_dir`` adds condition C per case.

    ``time_step_h`` is the evaluated model step in hours, by default the run's only trained step.
    """
    from src import learning  # noqa: PLC0415
    from src.analysis.evaluation import (  # noqa: PLC0415
        evaluation_transient_artifact as sequence_artifact,
    )

    if split not in artifact_plan.ARTIFACT_DATASET_ROLES:
        msg = f"Scoped transient split must be one of {list(artifact_plan.ARTIFACT_DATASET_ROLES)}."
        raise ValueError(msg)
    if not isinstance(one_case, bool):
        msg = "one_case must be boolean."
        raise TypeError(msg)
    requested = () if case_ids is None else tuple(case_ids)
    if one_case and requested:
        msg = "Select --one-case or explicit case IDs, not both."
        raise ValueError(msg)
    if not one_case and not requested:
        msg = "Scoped transient generation requires --one-case or case IDs."
        raise ValueError(msg)

    path = Path(run_dir).expanduser().resolve(strict=True)
    _refuse_optuna_trial(path)
    plan = transient.load_transient_artifact_plan(path, time_step_h=time_step_h)
    saved_role = plan.role(artifact_plan.split_of(split))
    selected_ids = saved_role.case_ids[:1] if one_case else requested
    selected_role = transient.select_transient_role_cases(
        saved_role,
        selected_ids,
    )

    target = _normalise_path(Path(output_root))
    if target == Path(target.anchor) or path.is_relative_to(target) or target.is_relative_to(path):
        msg = f"Scoped artifact output must be one narrow directory outside the run: {target}"
        raise ValueError(msg)
    canonical_analysis = _normalise_path(common.paths.resolve_analysis_root(path))
    if target.is_relative_to(canonical_analysis):
        msg = "Scoped artifacts cannot be written below the canonical run analysis root."
        raise ValueError(msg)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink() or target.parent.resolve() != target.parent:
        msg = f"Scoped artifact output parent must be one exact regular directory: {target.parent}"
        raise ValueError(msg)

    airflow = None if airflow_run_dir is None else transient.resolve_airflow_request(airflow_run_dir)
    resolution = learning.device.resolve_device(
        device_policy,
        path="device_policy",
    )
    completed = experiments.run.validate_completed_run(path)
    reporter = _progress_reporter(
        completed=completed,
        task="transient_drying",
        total_cases=len(selected_ids),
        split=split,
        device_resolution=resolution,
        output_root=target,
    )
    stage = _artifact_stage_root(target)
    loaded: sequence_artifact.TransientSequenceArtifactIndex | None = None
    try:
        # One build owns the output's stage from its first inspection through publication; a concurrent build, of any
        # step, is refused instead of sharing or rewriting the stage.
        with _scoped_output_lock(target), experiments.run.run_reader_lease(path):
            if not contracts.artifact_provenance_path(stage).is_file():
                transient.generate_transient_role_artifact(
                    run_dir=path,
                    role=selected_role,
                    saved_role=saved_role,
                    device_resolution=resolution,
                    dataset_root=dataset_root,
                    staging_root=stage,
                    completed=completed,
                    progress_reporter=reporter,
                    airflow=airflow,
                )
            else:
                _require_staged_selection(stage, selected_role, airflow)
            timing.write_stage_timing(stage, {"operational_performance": reporter.final_snapshot()})
            with reporter.phase("validation"):
                sequence_artifact.cleanup_transient_resume_metadata(stage)
                transient.validate_scoped_transient_role_artifact_index(stage, completed=completed, saved_role=saved_role).close()
            with reporter.phase("publication"):
                _publish_scoped_transient_stage(target=target, stage=stage)
                loaded = transient.validate_scoped_transient_role_artifact_index(target, completed=completed, saved_role=saved_role)
                loaded.close()  # only its identity is reported
        reporter.done()
    except BaseException:
        reporter.failure()
        raise
    finally:
        cleanup_runtime(resolution.device)
    if loaded is None:
        msg = "Scoped transient artifact validation did not complete."
        raise RuntimeError(msg)
    return ScopedTransientArtifact(
        root=target,
        split=split,
        dataset_name=selected_role.dataset_name,
        case_ids=tuple(case_id for source_case_ids in selected_role.case_ids_by_source for case_id in source_case_ids),
        identity_sha256=loaded.identity_sha256,
    )


def build_artifacts(
    *,
    dataset_root: Path,
    roles: Sequence[ArtifactDatasetRole],
    runs_root: Path | None = None,
    run_dir: Path | None = None,
    run_names: Iterable[str] | None = None,
    device_policy: str = "auto",
    rebuild: bool = False,
    airflow_run_dir: Path | None = None,
    time_steps_h: Sequence[float] | None = None,
) -> dict[str, dict[str, SteadyTable | TransientTable]]:
    """
    Build or validate exactly the named roles of each selected run at each evaluated step, keyed by run path.

    Parameters
    ----------
    dataset_root : Path
        Derived raw root containing immutable final task datasets.
    roles : Sequence[{"id", "material_ood", "parameter_ood", "validation"}]
        Either the held-out roles this call releases (``id`` is the ID test) or the unlocked ``validation`` role alone,
        which is built first. There is no default: every role is evaluated only when its caller names it.
    runs_root : Path | None, optional
        Discovery root: one run or a container of runs; a non-completed leaf below it is skipped with one line.
    run_dir : Path | None, optional
        One exact run, admitted strictly: a parent of runs, an Optuna trial or a non-completed run is refused.
        Exactly one of ``runs_root`` and ``run_dir`` is required.
    run_names : Iterable[str] | None, optional
        Persisted scientific run names below ``runs_root``; refused with ``run_dir``.
    device_policy : {"auto", "cuda", "cpu"}, optional
        Runtime policy. Auto selects usable CUDA and then CPU. CUDA is strict.
        CPU avoids CUDA queries.
    rebuild : bool, optional
        Stage and validate a replacement for each exact selected target and publish the run's replacements by renames,
        all or none when a rename fails; a failed rollback names the roles it could not restore. A hard crash between
        renames can leave some roles published: it leaves a backup, which the next build refuses, only where an existing
        target was already renamed; after only new targets were published no backup remains, and readers refuse roles
        of different producers. A rebuild of a held-out role must name every published held-out role of other analysis
        code, or the run is refused before inference. A newer concurrent publication is preserved and validated instead.
    airflow_run_dir : Path | None, optional
        Completed steady run whose predicted airflow adds condition C to every named role; it is admitted once before any
        build, a steady run's target refuses it, and an existing target that records no or another airflow run is refused.
    time_steps_h : Sequence[float] | None, optional
        Evaluated model steps of transient runs in hours, by default each run's trained steps; a step a run was not
        trained on is built as ``untrained_step`` in its labelled folder. A steady run refuses steps.

    Returns
    -------
    dict[str, dict[str, SteadyTable | TransientTable]]
        Validated tables of the named roles, keyed by run path, then by artifact split (``eval`` for the ID test), for
        a transient run by ``<split>/<step folder>``.

    Raises
    ------
    FileNotFoundError, ArtifactCacheError, TypeError, ValueError, RuntimeError
        If no or an unknown role is named, validation is named beside a held-out role, a selected run has no saved named
        role, or device resolution, run admission, saved dataset identity, cache
        validation, inference, or publication fails. Role refusals come before any build.

    Notes
    -----
    Each saved cache role is locally authoritative.

    """
    from src import learning  # noqa: PLC0415

    named = tuple(roles)
    if not named or len(set(named)) != len(named) or set(named).difference(artifact_plan.ARTIFACT_DATASET_ROLES):
        msg = f"A canonical artifact build names no known role or repeats one; name roles from {list(artifact_plan.ARTIFACT_DATASET_ROLES)}."
        raise ValueError(msg)
    if "validation" in named and len(named) > 1:
        msg = (
            "One artifact build takes either validation or held-out roles, never both, because the analysis is settled in between: build "
            "'validation' first, freeze the configurations and analysis rules, then release "
            f"{[role for role in named if role != 'validation']} in one call."
        )
        raise ValueError(msg)
    if run_dir is not None and runs_root is None and run_names is None:
        selected_dirs: Iterable[Path] = [_require_run_directory(run_dir)]
    elif runs_root is not None and run_dir is None:
        selected_dirs = iter_run_dirs(runs_root, run_names=run_names)
    else:
        msg = "A canonical artifact build selects either one exact run_dir or a runs_root with optional run_names."
        raise ValueError(msg)
    plans = [plan for path in selected_dirs for plan in load_run_artifact_plans(path, time_steps_h=time_steps_h)]
    # Every selected run must have every named role before the first inference; plan.role refuses one a run lacks.
    selected = [(plan, [role for role in plan.roles if role.dataset_role in named]) for plan in plans]
    airflow = None if airflow_run_dir is None else transient.resolve_airflow_request(airflow_run_dir)
    for plan in plans:
        for role in named:
            plan.role(artifact_plan.split_of(role))
        if rebuild:
            # Checked again under the run's locks; here it refuses before the first run is rebuilt.
            _require_every_stale_role_named(plan, named, airflow)
    device_resolution = learning.device.resolve_device(
        device_policy,
        path="device_policy",
    )
    results: dict[str, dict[str, SteadyTable | TransientTable]] = {}
    for plan, plan_roles in selected:
        common.paths.record_job_log_owner(plan.run_dir)
        step = plan.evaluation_step
        if rebuild:
            frames = _rebuild_run_roles(plan=plan, roles=named, device_resolution=device_resolution, dataset_root=dataset_root, airflow=airflow)
        else:
            frames = {
                role.split: run_or_load_artifacts(
                    run_dir=plan.run_dir,
                    dataset_name=role.dataset_name,
                    split=role.split,
                    device_resolution=device_resolution,
                    dataset_root=dataset_root,
                    airflow=airflow,
                    time_step_h=None if step is None else step.time_step_h,
                )
                for role in plan_roles
            }
        keyed = frames if step is None else {f"{split}/{step.folder_name}": frame for split, frame in frames.items()}
        results.setdefault(str(plan.run_dir.resolve()), {}).update(keyed)
        cleanup_runtime(device_resolution.device)
    return results
