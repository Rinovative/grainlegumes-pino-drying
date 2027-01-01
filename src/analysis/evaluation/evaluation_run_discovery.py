"""Discover persisted Evaluation runs without opening models or numerical arrays.

Responsibilities:
  - Recursively identify config-and-summary run leaves below an experiments root, skipping Optuna trials by their recorded layout
  - Inspect checkpoint and analysis-artifact availability without mutation, taking the recorded best digest without opening checkpoints
  - Admit available artifacts through exact run, Dataset, and payload evidence
  - List a transient run once per evaluated step: each trained step its saved config names and each untrained step one of its
    published artifacts records
  - Identify an entry's Evaluation protocol for cross-run compatibility by the digest of its persisted Evaluation config,
    which runs evaluated at different steps share
  - Return deterministic catalog evidence and bounded per-candidate issues
  - Resolve each run's model family from its saved config, or record an issue and keep the run listed without one
  - Name the rollout part of a drying run from its saved config
  - Read one completed run's work quantities (time, runtime, work, units, budget) from its summary
  - Name the distinct completed runs of labelled frames by their first frame, a run being its name and end time
  - Read one completed run's training history as its run admission admitted it, with its selected validation point and the
    start of its rollout part; the admission refuses a missing or unusable history
  - Read the keys of an Optuna study summary that the study curve and the overview use
  - Read the config and summary of every run leaf, Optuna trials included, for views that need no other file of a run

Design principles:
  - Persisted config, summary and saved split remain authoritative; current Dataset manifests are never consulted
  - Discovery never contacts tracking services or infers scientific identity
  - One malformed candidate cannot prevent inspection of other runs
  - An entry's key is its run directory and its step folder, so one run at two steps is two distinct entries
  - A work quantity the summary does not record is ``None``, never zero
  - A history is read only from an admitted completed run, bound to the epochs and points its last checkpoint counts

This module does NOT:
  - Load models, source datasets, numerical arrays, widgets, plots, or notebooks; a history read leaves checkpoint loading to the
    run admission (``experiments.run``)
  - Generate, repair, publish, or mutate any persisted evidence
  - Validate history records or study summaries beyond the keys its readers return; their producers own the schemas
  - Create storage layouts or use directory names as scientific identity
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import yaml

from src import common, datasets, domain, experiments
from src.analysis.artifacts import analysis_artifact_contracts as artifact_contracts
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.presentation import analysis_display_labels as display_labels
from src.experiments.config import experiments_config_naming as config_naming
from src.learning.models import naming
from src.learning.training import learning_training_budget as training_budget

from . import evaluation_artifact_loader as artifact_loader
from . import evaluation_transient_artifact as transient_artifact

if TYPE_CHECKING:
    from .evaluation_tables import SteadyTable, TransientTable

ArtifactState = Literal["ready", "generating", "missing", "invalid"]
RunAvailability = Literal["available", "unavailable"]

_SHA256_HEX_LENGTH = 64
# The text of a work quantity a run did not record, also inside a value joined over its attempts.
UNAVAILABLE: Final = "unavailable"
# What a damaged or contradictory record, config or summary raises; the run service refuses an unreadable summary by a RuntimeError.
_CANDIDATE_ERRORS: Final = (OSError, RuntimeError, ValueError, TypeError, LookupError, yaml.YAMLError)


@dataclass(frozen=True, slots=True)
class TrainingHistory:
    """
    Hold one completed run's admitted training history.

    ``selected_point`` is the validation point of the selected (best) checkpoint. ``epochs`` and ``validations`` are the history's
    records in order. ``rollout_start`` is where the normal part ends and the rollout part begins, in completed epochs; None for a run
    without a rollout part and one that ended before it.
    """

    run_name: str
    model_family: str
    objective_id: str
    objective_direction: str
    selected_point: int
    epochs: tuple[Mapping[str, float], ...]
    validations: tuple[Mapping[str, float], ...]
    rollout_start: float | None = None


@dataclass(frozen=True, slots=True)
class SavedRun:
    """One persisted run leaf, an Optuna trial included: its directory, resolved config and summary."""

    run_dir: Path
    config: Mapping[str, Any]
    summary: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class TrialPrediction:
    """
    One scored prediction of a trial, under the names of its record in the study summary.

    ``stride`` is its grid, ``step_h`` its model step (``None`` for the flow), ``mean_error`` and ``final_q95`` are its errors in points on
    the full grid, the latter infinite with too many invalid cases, ``full_error`` is the 95 % error expected of the network after a whole
    training, ``seconds`` is its time per case on the card named ``gpu`` that predicts many at once, and ``two_core_seconds`` its time for one
    case at a time on two threads of the processor.
    """

    stride: int
    step_h: float | None
    mean_error: float
    final_q95: float
    full_error: float
    seconds: float | None
    two_core_seconds: float
    gpu: str | None


@dataclass(frozen=True, slots=True)
class StudyTrial:
    """
    One Optuna trial of a study summary: its number, status, value and the best value within the limit so far, both in seconds per case.

    ``params`` are its sampled values and ``run_name`` is the run its directory holds. ``predictions`` holds every scored combination of
    grid and model step, trained on or not, and none for a trial without a value; ``chosen`` is the one its study judges it by. ``start``
    marks a common start trial, whose draw all studies of the architecture share.
    """

    number: int
    status: str
    value: float | None
    best_so_far: float | None
    params: Mapping[str, Any] = field(default_factory=dict)
    run_name: str | None = None
    predictions: tuple[TrialPrediction, ...] = ()
    chosen: TrialPrediction | None = None
    start: bool = False


@dataclass(frozen=True, slots=True)
class StudySummary:
    """
    The keys of one study summary the study curve and the overview read; ``error_limit_points`` bounds the ``full_error`` of its trials.

    ``identity`` is what the study was run with: among others its architecture, physics loss, ranges, judgement and Datasets.
    """

    study_name: str
    trial_counts: Mapping[str, int]
    trials: tuple[StudyTrial, ...]
    error_limit_points: float
    identity: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvaluationArtifactInspection:
    """Describe one read-only task-specific artifact target."""

    role: transient_artifact.DatasetRole
    root: Path
    state: ArtifactState
    digest: str | None
    capabilities: frozenset[str]


@dataclass(frozen=True, slots=True)
class EvaluationCheckpointInspection:
    """Describe the best checkpoint's path and its producer-recorded digest (verified at selection)."""

    best_path: Path
    best_digest: str | None


@dataclass(frozen=True, slots=True)
class EvaluationRunDiscovery:
    """Describe one persisted run leaf at one evaluated step, selected only from saved metadata."""

    task: str
    run_name: str
    run_identity_sha256: str | None
    model_label: str
    model_kind: str | None
    model_family: str | None  # Network and physics-loss family, for example urno or pi-urno; None when the saved config does not resolve it.
    architecture: tuple[tuple[str, str], ...]
    seed: int | None
    rollout: str | None  # ``rollout 50 %, 32 h`` or ``no rollout`` of a drying run; None for steady flow or a config without its training values.
    status: str
    created_at: str | None
    updated_at: str | None
    run_dir: Path
    dataset_id: str | None
    evaluation_protocol: str | None
    evaluation_config_identity: str | None
    spatial_stride: int | None
    availability: RunAvailability
    evaluable: bool
    action_enabled: bool
    checkpoints: EvaluationCheckpointInspection
    id_artifact: EvaluationArtifactInspection
    artifact_command: str
    # Per non-empty OOD role (material_ood, parameter_ood): ordered source Datasets, artifact target and assignments.
    ood_dataset_ids: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    ood_artifacts: Mapping[str, EvaluationArtifactInspection] = field(default_factory=dict)
    evaluation_assignments: Mapping[str, tuple[Mapping[str, Any], ...]] = field(default_factory=dict)
    metadata_issues: tuple[str, ...] = ()
    config_label: str | None = None
    # The step and mode its artifacts are inspected at: one entry per evaluated step of a transient run; None for steady flow.
    evaluation_step: artifact_plan.EvaluationStep | None = None
    validation_artifact: EvaluationArtifactInspection | None = None  # Listed only where one exists: no run needs it for full coverage.

    @property
    def key(self) -> str:
        """Return the catalog key of this entry: its run directory, then the folder of its evaluated step when it has one."""
        return str(self.run_dir) if self.evaluation_step is None else f"{self.run_dir}#{self.evaluation_step.folder_name}"

    def artifacts(self) -> tuple[EvaluationArtifactInspection, ...]:
        """Return the ID artifact target, every OOD artifact target and an existing validation artifact in canonical role order."""
        return (self.id_artifact, *self.ood_artifacts.values(), *(() if self.validation_artifact is None else (self.validation_artifact,)))


@dataclass(frozen=True, slots=True)
class EvaluationDiscoveryIssue:
    """Describe one bounded candidate-read failure without a traceback."""

    path: Path
    reason: str


@dataclass(frozen=True, slots=True)
class EvaluationRunCatalog:
    """Return a complete deterministic run catalog and its compact audit counts."""

    runs: tuple[EvaluationRunDiscovery, ...]
    issues: tuple[EvaluationDiscoveryIssue, ...]
    counts_by_task: Mapping[str, int]
    counts_by_status: Mapping[str, int]
    counts_by_artifact_state: Mapping[str, int]


def _mapping(value: object, *, label: str) -> Mapping[str, Any]:
    """Return one persisted mapping or raise a concise contract error."""
    if not isinstance(value, Mapping):
        message = f"{label} must be a mapping."
        raise TypeError(message)
    return value


def _optional_mapping(value: object) -> Mapping[str, Any]:
    """Return one optional persisted mapping or an empty view."""
    return value if isinstance(value, Mapping) else {}


def _read_yaml(path: Path) -> Mapping[str, Any]:
    """Read one persisted resolved config without invoking the config loader."""
    with path.open(encoding="utf-8") as stream:
        # The C parser reads the same values about ten times faster, which counts over the trials of a search.
        return _mapping(yaml.load(stream, Loader=yaml.CSafeLoader), label="config.yaml")


def _read_json(path: Path) -> Mapping[str, Any]:
    """Read one persisted JSON mapping without mutation."""
    with path.open(encoding="utf-8") as stream:
        return _mapping(json.load(stream), label=path.name)


def _text(value: object) -> str | None:
    """Return one non-empty persisted text value."""
    return value if isinstance(value, str) and value else None


def _model_label(config: Mapping[str, Any]) -> str:
    """Use the producer-owned architecture label without the seed."""
    return naming.architecture_label(config)


def _manifest_paths_are_present(outputs: object, *, root: Path) -> bool:
    """Validate manifest structure and regular-file presence without hashing bytes."""
    if not isinstance(outputs, Mapping) or set(outputs) != {"parquet", "npz"}:
        return False
    parquet = outputs["parquet"]
    npz = outputs["npz"]
    if not isinstance(parquet, Mapping) or not isinstance(npz, list) or not npz:
        return False
    entries = (parquet, *npz)
    admitted: list[Path] = []
    for entry in entries:
        if not isinstance(entry, Mapping) or set(entry) != {"path", "sha256"}:
            return False
        relative = entry["path"]
        digest = entry["sha256"]
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not isinstance(digest, str)
            or len(digest) != _SHA256_HEX_LENGTH
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            return False
        path = root / relative
        if not path.is_file() or path.is_symlink():
            return False
        admitted.append(path)
    parquet_files = tuple(path for path in admitted if path.suffix == ".parquet")
    npz_files = tuple(path for path in admitted if path.suffix == ".npz" and path.parent == root / "npz")
    return len(parquet_files) == 1 and len(npz_files) == len(npz)


def _artifact_payload_is_current(payload: Mapping[str, Any], *, root: Path, role: transient_artifact.DatasetRole, task: str) -> bool:
    """Return whether one marker has the recognized task and output paths and records the Dataset role of the inspected folder."""
    run = payload.get("run")
    run_task = _text(run.get("task")) if isinstance(run, Mapping) else None
    if task not in {value for value in (_text(payload.get("task")), run_task) if value is not None}:
        return False
    if _optional_mapping(payload.get("dataset")).get("role") != role:
        return False
    return _manifest_paths_are_present(payload.get("outputs"), root=root)


def _artifact_writer_active(root: Path) -> bool:
    """Return whether the exact canonical target currently has a writer lease."""
    lock_path = common.paths.resolve_artifact_lock_path(root)
    if not lock_path.is_file() or lock_path.is_symlink():
        return False
    try:
        with common.locking.exclusive_file_lock(lock_path, blocking=False):
            return False
    except common.locking.FileLockUnavailableError:
        return True


def _artifact(root: Path, *, role: transient_artifact.DatasetRole, task: str) -> EvaluationArtifactInspection:
    """Inspect one canonical marker, staging lease, and payload inventory without arrays."""
    stage = artifact_contracts.artifact_stage_path(root)
    staged = stage.is_dir() and not stage.is_symlink()
    if not root.exists():
        if staged:
            state: ArtifactState = "generating" if _artifact_writer_active(root) else "invalid"
            return EvaluationArtifactInspection(
                role,
                root,
                state,
                None,
                frozenset(),
            )
        return EvaluationArtifactInspection(
            role,
            root,
            "missing",
            None,
            frozenset(),
        )
    if not root.is_dir() or root.is_symlink():
        return EvaluationArtifactInspection(
            role,
            root,
            "invalid",
            None,
            frozenset(),
        )
    marker = artifact_contracts.artifact_provenance_path(root)
    if not marker.is_file() or marker.is_symlink():
        state = "generating" if staged and _artifact_writer_active(root) else "invalid"
        return EvaluationArtifactInspection(
            role,
            root,
            state,
            None,
            frozenset(),
        )
    try:
        payload = _read_json(marker)
        if not _artifact_payload_is_current(payload, root=root, role=role, task=task):
            return EvaluationArtifactInspection(
                role,
                root,
                "invalid",
                None,
                frozenset(),
            )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError):
        return EvaluationArtifactInspection(
            role,
            root,
            "invalid",
            None,
            frozenset(),
        )
    capabilities = {"aggregate", "timing"}
    if role in {"id", "validation"}:
        capabilities.add("case_fields")
    if payload.get("artifact_kind") == "transient_sequence":
        capabilities.update({"trajectory", "rollout", "case_fields"})
    return EvaluationArtifactInspection(
        role,
        root,
        "ready",
        common.serialization.file_sha256(marker),
        frozenset(capabilities),
    )


def _recorded_step(evaluation: Mapping[str, Any]) -> artifact_plan.EvaluationStep | None:
    """Return the evaluated step and mode an artifact marker's Evaluation block records, None where it records none."""
    recorded = evaluation.get("evaluated_step")
    return None if recorded is None else artifact_plan.EvaluationStep(**_mapping(recorded, label="artifact evaluated step"))


def _untrained(step: artifact_plan.EvaluationStep, trained: tuple[float, ...]) -> bool:
    """Return whether a recorded step is labelled untrained and lies off every trained step, as the run's plan would label it."""
    tolerance = domain.time_axis.TIME_TOLERANCE_H
    return step.step_mode == "untrained_step" and all(abs(step.time_step_h - value) > tolerance for value in trained)


def _untrained_steps(roots: Iterable[Path], trained: tuple[float, ...]) -> set[artifact_plan.EvaluationStep]:
    """Return every untrained step a published artifact marker records in that step's own folder below one of the role folders."""
    found: set[artifact_plan.EvaluationStep] = set()
    for folder in (child for root in roots if root.is_dir() and not root.is_symlink() for child in root.iterdir()):
        marker = artifact_contracts.artifact_provenance_path(folder)
        if not marker.is_file() or marker.is_symlink():
            continue
        try:
            step = _recorded_step(_mapping(_read_json(marker).get("evaluation"), label="artifact Evaluation"))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue  # an unreadable marker offers no step, so its artifact is not listed
        if step is not None and _untrained(step, trained) and step.folder_name == folder.name:
            found.add(step)
    return found


def _recorded_checkpoint_digest(path: Path, recorded: object) -> str | None:
    """Return the producer-recorded digest only for an exact regular file; selection verifies the bytes."""
    if not path.is_file() or path.is_symlink():
        return None
    if not isinstance(recorded, str) or len(recorded) != _SHA256_HEX_LENGTH or any(character not in "0123456789abcdef" for character in recorded):
        return None
    return recorded


def _trained_steps(task: str, data: Mapping[str, Any]) -> tuple[artifact_plan.EvaluationStep, ...]:
    """Return the trained steps a transient run's saved config names, ascending; none for steady flow or a config naming none."""
    steps = data.get("time_steps_h")
    if task != "transient_drying" or not isinstance(steps, list) or not steps:
        return ()
    try:
        return tuple(artifact_plan.EvaluationStep(float(step), "trained_step") for step in sorted(steps))
    except (TypeError, ValueError):
        return ()


def _evaluation_config_identity(evaluation: Mapping[str, Any]) -> str | None:
    """Return the digest of the complete persisted Evaluation configuration; compared runs share it whatever step they are evaluated at."""
    return common.serialization.canonical_json_sha256(evaluation) if evaluation else None


def _read_leaf(run_dir: Path) -> SavedRun:
    """Read a leaf's config and summary; refuse a leaf without the complete declared layout, a task and a name, or whose files contradict."""
    config = _read_yaml(run_dir / common.paths.RUN_CONFIG_FILENAME)
    summary = _read_json(run_dir / common.paths.RUN_SUMMARY_FILENAME)
    common.paths.resolve_config_run_dir(config)  # Validate the complete current declared layout independently of physical placement.
    task, run_name = _text(config.get("task")), _text(_mapping(config.get("run"), label="config.yaml run").get("name"))
    if task is None or run_name is None:
        message = "config.yaml must define task and run.name."
        raise ValueError(message)
    if summary.get("task") != task or summary.get("run_name") != run_name:
        message = "summary.json contradicts persisted config task or run identity."
        raise ValueError(message)
    return SavedRun(run_dir, config, summary)


def read_saved_runs(experiments_root: Path | str) -> tuple[tuple[SavedRun, ...], tuple[EvaluationDiscoveryIssue, ...]]:
    """
    Read the config and summary of every run leaf below a root, Optuna trials included, and nothing else of it.

    A leaf that cannot be read or whose files contradict each other is an issue with its reason; a leaf without a summary has not
    ended and is left out.
    """
    runs, issues = [], []
    for config_path in sorted(Path(experiments_root).rglob(common.paths.RUN_CONFIG_FILENAME)):
        run_dir = config_path.parent.resolve()
        if not (run_dir / common.paths.RUN_SUMMARY_FILENAME).is_file():
            continue
        try:
            runs.append(_read_leaf(run_dir))
        except _CANDIDATE_ERRORS as error:
            issues.append(EvaluationDiscoveryIssue(run_dir, f"{type(error).__name__}: {error}"))
    return tuple(runs), tuple(issues)


def _run_from_leaf(saved: SavedRun) -> tuple[EvaluationRunDiscovery, ...]:
    """
    Build one entry per evaluated step of a leaf from its authoritative config and summary; Optuna trials yield none.

    A transient run's steps are its trained steps and every untrained step one of its published artifacts records; a steady
    run, or a transient run whose config names no step, has one entry without a step.
    """
    run_dir, config, summary, run = saved.run_dir, saved.config, saved.summary, saved.config["run"]
    task, run_name, layout = str(config["task"]), str(run["name"]), run["layout"]
    if artifact_contracts.is_optuna_trial_config(config):
        return ()  # The validated layout identifies an Optuna trial: search evidence whose checkpoints are not kept.
    status = _text(summary.get("status"))
    if status is None:
        message = "summary.json must define status."
        raise ValueError(message)
    data_mapping = _optional_mapping(config.get("data"))
    ood_dataset_ids: dict[str, tuple[str, ...]] = {}
    assignments: dict[str, tuple[Mapping[str, Any], ...]] = {}
    ood_names: dict[transient_artifact.DatasetRole, str] = {}
    metadata_issues: tuple[str, ...] = ()
    if common.paths.resolve_split_indices_path(run_dir).is_file():  # A run that ended before its split was persisted has no OOD role.
        try:
            split = datasets.preprocessing.splits.read_saved_split(run_dir)
        except (OSError, ValueError, TypeError) as error:
            metadata_issues = (f"Saved split unavailable: {type(error).__name__}: {error}",)
        else:
            for ood_role in split.ood_roles:
                ood_dataset_ids[ood_role] = tuple(part.dataset_id for part in split.ood_parts(ood_role))
                assignments[ood_role] = split.evaluation_assignments[ood_role]
                ood_names[ood_role] = str(split.ood_name(ood_role))
    model_family: str | None = None
    try:
        model_family = config_naming.model_family(config)
    except (KeyError, TypeError) as error:  # The run stays listed without an architecture group; only its actions are withheld.
        metadata_issues = (*metadata_issues, f"Model family unavailable: {type(error).__name__}: {error}")
    model_label = run_name  # The run name labels a run whose model block does not resolve.
    try:
        model_label = _model_label(config)
    except (KeyError, TypeError, ValueError) as error:
        metadata_issues = (*metadata_issues, f"Model label unavailable: {type(error).__name__}: {error}")
    rollout: str | None = None
    try:
        rollout = display_labels.rollout_display_label(config)
    except (KeyError, TypeError) as error:
        metadata_issues = (*metadata_issues, f"Rollout part unavailable: {type(error).__name__}: {error}")
    model_mapping = _optional_mapping(config.get("model"))
    parameter_mapping = _optional_mapping(model_mapping.get("params"))
    evaluation_mapping = _optional_mapping(config.get("evaluation"))
    objective_mapping = _optional_mapping(evaluation_mapping.get("objective"))
    best = run_dir / common.paths.RUN_BEST_CHECKPOINT_FILENAME
    best_digest = _recorded_checkpoint_digest(best, summary.get("best_checkpoint_sha256"))
    run_digest = _text(summary.get("effective_config_digest"))
    role_roots = {
        "id": common.paths.resolve_id_analysis_dir(run_dir),
        "validation": common.paths.resolve_validation_analysis_dir(run_dir),
        **{role: common.paths.resolve_ood_analysis_dir(run_dir, role, name) for role, name in ood_names.items()},
    }
    trained = _trained_steps(task, data_mapping)
    untrained = _untrained_steps(role_roots.values(), tuple(step.time_step_h for step in trained)) if trained else set()
    ordered_untrained = sorted(untrained, key=lambda step: step.time_step_h)
    steps: tuple[artifact_plan.EvaluationStep | None, ...] = (*trained, *ordered_untrained) or (None,)
    evaluable = status == "completed" and best_digest is not None

    def inspect(role: transient_artifact.DatasetRole, step: artifact_plan.EvaluationStep | None) -> EvaluationArtifactInspection:
        """Inspect one role at one step, a transient role in its step folder."""
        return _artifact(role_roots[role] if step is None else role_roots[role] / step.folder_name, role=role, task=task)

    def entry(step: artifact_plan.EvaluationStep | None) -> EvaluationRunDiscovery:
        """Return the catalog entry of the run at one evaluated step."""
        id_artifact = inspect("id", step)
        ood_artifacts: dict[str, EvaluationArtifactInspection] = {role: inspect(role, step) for role in ood_names}
        validation = inspect("validation", step)
        action_enabled = (
            evaluable and not metadata_issues and any(artifact.state == "ready" for artifact in (id_artifact, *ood_artifacts.values(), validation))
        )
        return EvaluationRunDiscovery(
            task=task,
            run_name=run_name,
            run_identity_sha256=run_digest,
            model_label=model_label,
            model_kind=_text(model_mapping.get("kind")),
            model_family=model_family,
            architecture=tuple(sorted((str(key), str(value)) for key, value in parameter_mapping.items())),
            seed=run.get("seed") if isinstance(run.get("seed"), int) and not isinstance(run.get("seed"), bool) else None,
            rollout=rollout,
            status=status,
            created_at=_text(summary.get("created_at")),
            updated_at=_text(summary.get("updated_at")),
            run_dir=run_dir,
            dataset_id=_text(data_mapping.get("train_dataset")),
            evaluation_protocol=_text(objective_mapping.get("id")),
            evaluation_config_identity=_evaluation_config_identity(evaluation_mapping),
            spatial_stride=data_mapping.get("spatial_stride")
            if isinstance(data_mapping.get("spatial_stride"), int) and not isinstance(data_mapping.get("spatial_stride"), bool)
            else None,
            availability="available" if action_enabled else "unavailable",
            evaluable=evaluable,
            action_enabled=action_enabled,
            checkpoints=EvaluationCheckpointInspection(best, best_digest),
            id_artifact=id_artifact,
            ood_dataset_ids=ood_dataset_ids,
            ood_artifacts=ood_artifacts,
            evaluation_assignments=assignments,
            metadata_issues=metadata_issues,
            config_label=f"{layout['family']}/{layout['config_name']}",
            # Full coverage names every planned held-out role at this entry's step; running it is their explicit release.
            artifact_command=artifact_loader.artifact_command(
                run_dir=run_dir, roles=("id", *ood_names), time_step_h=None if step is None else step.time_step_h
            ),
            evaluation_step=step,
            validation_artifact=None if validation.state == "missing" else validation,
        )

    return tuple(entry(step) for step in steps)


def _ordered(runs: list[EvaluationRunDiscovery]) -> tuple[EvaluationRunDiscovery, ...]:
    """Order newest useful records first with stable exact-key ties."""
    return tuple(
        sorted(
            runs,
            key=lambda item: (
                item.availability == "available",
                item.updated_at or item.created_at or "",
                item.key,
            ),
            reverse=True,
        )
    )


def discover_evaluation_runs(experiments_root: Path | str) -> EvaluationRunCatalog:
    """Discover all persisted Evaluation leaves below one experiments root read-only."""
    root = Path(experiments_root).expanduser().resolve(strict=False)
    if not root.exists():
        return EvaluationRunCatalog((), (), {}, {}, {})
    saved, unread = read_saved_runs(root)
    issues = [replace(issue, reason=f"invalid run candidate: {issue.reason}") for issue in unread]
    records: list[EvaluationRunDiscovery] = []
    for leaf in saved:
        try:
            entries = _run_from_leaf(leaf)
        except _CANDIDATE_ERRORS as error:
            issues.append(EvaluationDiscoveryIssue(leaf.run_dir, f"invalid run candidate: {type(error).__name__}"))
            continue
        records.extend(entries)
        issues.extend(EvaluationDiscoveryIssue(leaf.run_dir, reason) for reason in (entries[0].metadata_issues if entries else ()))
    runs = _ordered(records)
    artifact_counts: Counter[str] = Counter(artifact.state for record in runs for artifact in record.artifacts())
    return EvaluationRunCatalog(
        runs,
        tuple(issues),
        dict(Counter(record.task for record in runs)),
        dict(Counter(record.status for record in runs)),
        dict(artifact_counts),
    )


def _distinct(values: Iterable[object]) -> str | None:
    """Join the distinct values a run's attempts recorded, in order, or ``None`` when no attempt recorded one."""
    return "; ".join(dict.fromkeys(str(value) for value in values if value is not None)) or None


def _attempt_evidence(sessions: Iterable[Mapping[str, Any]], read: Callable[[Mapping[str, Any]], object]) -> str | None:
    """
    Join one runtime fact over the attempts that computed optimisation seconds or may have (no end entry).

    An attempt that computed none is skipped. A counted attempt that did not record the fact
    contributes ``unavailable``, so another attempt's value never reads as the run's complete evidence.
    """
    counted = (session for session in sessions if _optional_mapping(session.get("attempt")).get("train_seconds") != 0.0)
    return _distinct(UNAVAILABLE if (value := read(session)) is None else value for session in counted)


def _precision_text(precision: object) -> str | None:
    """Describe one attempt's recorded precision, or ``None`` when it ended before its model existed."""
    if not isinstance(precision, Mapping):
        return None
    flags = "/".join("on" if precision[f"tf32_{kind}"] else "off" for kind in ("matmul", "cudnn"))
    autotune = "on" if precision["cudnn_autotune"] else "off"
    dtypes = "+".join(precision["parameter_dtypes"])
    return f"{dtypes}, autocast {precision['autocast_dtype'] or 'off'}, TF32 matmul/cuDNN {flags}, cuDNN autotune {autotune}"


def work_row(summary: Mapping[str, Any], *, inference_seconds_per_case: float | None = None) -> dict[str, Any]:
    """
    Return one finished training's end status and work quantities from its persisted summary.

    Parameters
    ----------
    summary : Mapping[str, Any]
        ``summary.json`` of one finished run.
    inference_seconds_per_case : float | None, optional
        Mean inference seconds per case of the run's evaluation artifact, when it has a timing report.

    Returns
    -------
    dict[str, Any]
        End status (the training outcome's), optimisation, total and attempted seconds with their coverage, device, driver, CUDA
        build, precision, trainable parameters, optimizer steps, supervised and forward transitions,
        units, Train cases, k and memory batch, budget and inference time. A value the summary
        does not record is ``None``; device, driver, CUDA build and precision join the attempts that
        computed optimisation seconds, each without its value as ``unavailable``.

    """
    sessions = [session for session in summary.get("runtime_sessions", []) if isinstance(session, Mapping)]
    work = _optional_mapping(summary.get("training_work"))
    units = _optional_mapping(summary.get("training_units"))
    raw_budget = summary.get("terminal_budget")
    budget = None if raw_budget is None else training_budget.TrainingBudget(**training_budget.validate_state(raw_budget))
    return {
        "run_name": summary.get("run_name"),
        # The training outcome is the one persisted end: completed, diverged or no_eligible_checkpoint.
        "status": _optional_mapping(summary.get("training_outcome")).get("status"),
        "model_kind": summary.get("model_kind"),
        "trainable_parameters": _optional_mapping(summary.get("model_parameter_counts")).get("trainable"),
        "optimisation_seconds": None if budget is None else budget.train_seconds,
        "total_seconds": summary.get("elapsed_seconds"),
        "attempted_seconds": summary.get("attempted_train_seconds"),
        "time_coverage": summary.get("duration_coverage"),
        "device": _attempt_evidence(sessions, lambda session: session.get("cuda_device_name") or session.get("device_type")),
        "driver": _attempt_evidence(sessions, lambda session: session.get("cuda_driver_version")),
        "cuda_build": _attempt_evidence(sessions, lambda session: session.get("cuda_build_version")),
        "precision": _attempt_evidence(sessions, lambda session: _precision_text(session.get("precision"))),
        "optimizer_steps": work.get("optimizer_steps"),
        "supervised_transitions": work.get("gradient_predictions"),
        "forward_transitions": work.get("forward_transitions"),
        "unit_kind": units.get("unit_kind"),
        "seen_units": None if budget is None else budget.units,
        "train_units": units.get("train_units"),
        "seen_cases": units.get("seen_cases"),
        "train_cases": units.get("train_cases"),
        "units_per_update": units.get("units_per_update"),
        "memory_batch": _distinct(session.get("memory_batch") for session in sessions),
        "budget": None if budget is None else budget.total,
        "budget_unit": None if budget is None else budget.unit,
        "inference_seconds_per_case": inference_seconds_per_case,
    }


def distinct_runs(frames: Mapping[str, SteadyTable | TransientTable]) -> dict[str, Mapping[str, Any]]:
    """Return the completed-run summary of each distinct run of the labelled tables (a run is its name and end time), keyed by its first table."""
    runs: dict[tuple[object, object], tuple[str, Mapping[str, Any]]] = {}
    for label, frame in frames.items():
        summary = frame.metadata.completed_run_summary
        if summary is None:
            msg = f"Evaluation table {label!r} carries no completed-run summary."
            raise ValueError(msg)
        runs.setdefault((summary.get("run_name"), summary.get("ended_at")), (label, summary))
    return dict(runs.values())


def _rollout_start(config: Mapping[str, Any], epochs: Iterable[Mapping[str, float]]) -> float | None:
    """Return the completed epochs at which a run's rollout part begins, or None; the end of the normal part ends an epoch."""
    training = config["training"]
    if config["task"] != "transient_drying" or training["normal_share"] == 1:
        return None
    normal = round(training["normal_share"] * training["length"])
    return next((float(completed) for completed, record in enumerate(epochs, 1) if record["budget/supervised_transitions"] == normal), None)


def _selected_point(best: Mapping[str, Any], last: Mapping[str, Any]) -> int:
    """Return the selected checkpoint's validation point: the first entry of the last checkpoint's objective history at its epoch and value."""
    selected = (best["best_epoch"], float(best["best_metric"]))
    for entry in last["objective_history"]:
        if entry["value"] is not None and (entry["epoch"], float(entry["value"])) == selected:
            return int(entry["point"])
    message = "The last checkpoint's objective history does not hold the selected checkpoint's epoch and value."
    raise ValueError(message)


def training_history(run_dir: Path | str, *, expected_checkpoint_sha256: str) -> TrainingHistory:
    """
    Read one completed run's training history.

    The run is admitted first (``experiments.run.saved_artifact_run_lease``: completed, digests, identities and checkpoints, with
    the numerical environment its checkpoints recorded). Under that same lease its selected checkpoint's digest must be
    ``expected_checkpoint_sha256`` (the one the loaded artifact records), so a replaced run is refused, not read. The history
    is the one that admission read under the lease, bound by the digest the run's summary recorded. The selected point is the
    first entry at the best checkpoint's epoch and value.

    A run without ``history.json`` or with a refused one fails the lease and raises ``RunLifecycleError``.

    Parameters
    ----------
    run_dir : Path | str
        Completed run leaf of either task.
    expected_checkpoint_sha256 : str
        Digest of the selected checkpoint the caller's loaded artifact records.

    Returns
    -------
    TrainingHistory
        The admitted records with the objective, the selected validation point and the start of the rollout part.

    Raises
    ------
    experiments.run.RunLifecycleError
        If the run is not an admitted completed run, also when its history is missing or refused.
    RuntimeError
        If the admitted run's selected checkpoint digest is not ``expected_checkpoint_sha256``.

    """
    with experiments.run.saved_artifact_run_lease(run_dir) as admitted:
        if admitted["selected_checkpoint_sha256"] != expected_checkpoint_sha256:
            message = (
                f"Run {Path(admitted['run_dir']).name!r} selects checkpoint {admitted['selected_checkpoint_sha256']}, "
                f"not the expected {expected_checkpoint_sha256}; load the run again."
            )
            raise RuntimeError(message)
        config, last, history = admitted["config"], admitted["last_checkpoint"], admitted["history"]
        identity, best = admitted["checkpoint_identity"], admitted["best_checkpoint"]
    return TrainingHistory(
        run_name=str(config["run"]["name"]),
        model_family=config_naming.model_family(config),
        objective_id=str(identity["objective"]["id"]),
        objective_direction=str(identity["objective"]["direction"]),
        selected_point=_selected_point(best, last),
        epochs=tuple(dict(record) for record in history["epochs"]),
        validations=tuple(dict(record) for record in history["validations"]),
        rollout_start=_rollout_start(config, history["epochs"]),
    )


def _finite_or_none(value: object, *, label: str) -> float | None:
    """Return one finite study value, or ``None`` for a trial without one."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        message = f"{label} must be a finite number or null, got {value!r}."
        raise ValueError(message)
    return float(value)


def _study_trial(record: object, *, previous: int | None) -> StudyTrial:
    """Admit one trial record after the trial numbered ``previous``."""
    trial = _mapping(record, label="study_summary.json trial")
    number, status = trial.get("number"), trial.get("status")
    if isinstance(number, bool) or not isinstance(number, int) or (previous is not None and number <= previous) or _text(status) is None:
        message = "Study summary trials need ascending integer numbers and a status text."
        raise ValueError(message)
    if not {"value", "best_objective_so_far"} <= trial.keys():
        message = f"Study summary trial {number} must record its value and best_objective_so_far, null when it has none."
        raise ValueError(message)
    predictions = tuple(TrialPrediction(**record) for record in trial.get("predictions", ()))
    return StudyTrial(
        number=number,
        status=str(status),
        value=_finite_or_none(trial["value"], label=f"Trial {number} value"),
        best_so_far=_finite_or_none(trial["best_objective_so_far"], label=f"Trial {number} best_objective_so_far"),
        params=dict(_optional_mapping(trial.get("params"))),
        run_name=_text(trial.get("run_name")),
        predictions=predictions,
        chosen=predictions[trial["chosen"]] if predictions else None,
        start=trial["start"],
    )


def read_study_summary(path: Path | str) -> StudySummary:
    """
    Read the study name, error limit, identity, trial counts and trials of one Optuna ``study_summary.json``.

    Only the keys the study curve and the overview read are checked; the tuning service owns the full schema and derives the counts
    and the best so far. Every trial records its value and best so far (null when it has none) and whether it is a common start trial
    (``start``); its sampled values, its run name and its ``predictions`` are read where it has them. A trial with predictions, each a
    record with exactly the fields of :class:`TrialPrediction`, also says which of them decides it (``chosen``).

    Raises
    ------
    TypeError
        If the summary, its counts or a trial is not a mapping, its trials are not a list, or a prediction has other fields.
    ValueError
        If a checked key is missing or invalid.
    KeyError
        If a trial does not record ``start``, one with predictions not ``chosen``, or the summary no ``identity``.

    """
    payload = _read_json(Path(path))
    study_name, limit = _text(payload.get("study_name")), _finite_or_none(payload.get("error_limit_points"), label="Study summary error_limit_points")
    if study_name is None or limit is None:
        message = "Study summary needs a study name and error_limit_points."
        raise ValueError(message)
    counts = _mapping(payload.get("trial_counts"), label="study_summary.json trial_counts")
    if any(not isinstance(key, str) or isinstance(count, bool) or not isinstance(count, int) or count < 0 for key, count in counts.items()):
        message = "Study summary trial_counts must map status texts to non-negative integers."
        raise ValueError(message)
    records = payload.get("trials")
    if not isinstance(records, list):
        message = "Study summary trials must be a list."
        raise TypeError(message)
    trials: list[StudyTrial] = []
    for record in records:
        trials.append(_study_trial(record, previous=trials[-1].number if trials else None))
    return StudySummary(study_name, dict(counts), tuple(trials), limit, payload["identity"])
