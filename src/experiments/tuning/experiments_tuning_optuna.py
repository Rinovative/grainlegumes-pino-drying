"""Run reusable Optuna studies and trial objectives.

Responsibilities:
  - Load strict study YAML with an inline experiment on the task base and a search space
  - Derive the trial budget as the study's fraction of the experiment's budget K; a transient study tunes its plan's A0 alone
  - Bind reusable studies to scientific semantic signatures, trial budget, sampler settings and Optuna version
    included, before optimization, and refuse to reopen one on another numerical environment or device model
  - Require a study that searches only physics values to equal its named supervised twin outside physics, k included
  - Enqueue the configured base as a new study's first trial and publish the study's signature last, so a study without
    one is refused; fail the trials an aborted invocation left RUNNING when the study is next opened
  - Resolve one concrete device per invocation, which every trial's config states
  - Run fresh numbered trials that report and prune at the eligible budget validation points, keyed by the point index
  - End a diverged trial pruned with a violated constraint TPE ranks last, and a trial without an eligible point pruned
  - Bind the same manifest identity and payload digests of either task, read by the one manifest reader, before the dry-run
    description or the study signature, and refuse a study whose largest searched modes do not fit that Dataset's grid
  - Supply the trial status and the best reported value and point of every terminal trial summary
  - Record the Slurm source binding of every invocation that creates or reopens a study, before its first trial
  - Classify non-finite, OOM, interrupted, duplicate and unexpected outcomes explicitly
  - Report the study: its allocation's finished, pruned, failed and remaining trials, counts per trial status, the best
    value over completed trainings, the parameter importance over trained trials, the work of every trial and the
    seconds of all invocations
  - Declare the per-task HPO code projections: its own modules plus the training projection of the study's task

Design principles:
  - ``study.n_trials`` is the study's total allocation: reopening preserves history and each invocation runs only the
    fresh trials left, with a sampler seed derived from the study seed and the stored trial count, so a reopened study
    continues reproducibly instead of repeating; every trial records that seed and every invocation the count
  - The code fixes the sampler (multivariate TPE) and the pruner (median); a study states only the pruner's start point
  - A study is validated once, when it loads; an invocation changes only its device and output root
  - One invocation runs a study at a time, holding the study's lock from opening it until its summary is published
  - A repeated trial completes with its stored value but never counts as a training towards the pruner's startup or the
    parameter importance; its value, read from a completed training of the study, may be the study's best
  - Both tasks run their trials through the one driver and the shared prepared-run lifecycle
  - Embedded requests use the experiment structure of their task; wrappers own study/search policy
  - Wrapper objective and direction derive from the embedded resolved experiment objective
  - A non-eligible validation point gets neither a report nor a pruning decision, and no value is ever invented
  - Device, output, tracking, invocation count and Dataset locations remain outside scientific identity
  - Local trial state is authoritative. W&B is an optional post-publication observer
  - Optuna imports stay lazy for help and dry-run validation

This module does NOT:
  - Parse search-space schemas. ``experiments.tuning.search_space`` owns admission
  - Execute training epochs or publish run state. ``experiments.run`` owns the run lifecycle
  - Clean repository or run state
"""

from __future__ import annotations

import copy
import functools
import gc
import importlib
import math
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol, cast

import torch
import yaml

from src import common, datasets, domain, experiments, learning
from src.experiments.config import experiments_config_naming as config_naming
from src.experiments.config import experiments_config_transient_plan as transient_plan

from . import experiments_tuning_search_space as search_space

_STUDY_SIGNATURE_ATTR = "semantic_signature"
_STUDY_SIGNATURE_PAYLOAD_ATTR = "semantic_signature_payload"
_NUMERICAL_ENVIRONMENT_ATTR = "numerical_environment"
_STUDY_SUMMARY_FILENAME = "study_summary.json"
_BEST_CONFIG_FILENAME = "best_config.yaml"
# The best trial's learning rate is exported with two significant digits (3.883614530748613e-4 -> 3.9e-4).
_ROUNDED_BEST_PATH = "optimizer.lr"
_ROUNDED_BEST_FORMAT = ".2g"
# Tracking workflow, device and seeds belong to the study, not to the config its best trial yields.
_STUDY_ONLY_PATHS = frozenset({"tracking", "run"})
_PARAMETER_IMPORTANCE_MIN_COMPLETED_TRIALS = 20
_MODEL_PARAMS_PREFIX = "model.params."
_OOM_PRUNED_MESSAGE = "Trial pruned after allocator out-of-memory failure"
OPTUNA_ROOT_KEYS = frozenset({"study", "experiment", "search_space"})
# The keys an authored study states beside its optional ``twin_of``; the pruner's start point is a validation point.
_STUDY_KEYS = frozenset({"seed", "n_trials", "budget_fraction", "n_warmup_steps"})
_TRIAL_OUTCOMES = (
    "completed",
    "pruned",
    "diverged",
    "no_eligible_checkpoint",
    "nonfinite_pruned",
    "oom_pruned",
    "failed",
    "interrupted",
    "duplicate",
    "duplicate_pruned",
)
# The violated constraint of a diverged trial; TPE ranks infeasible trials behind every feasible complete or pruned one.
_DIVERGENCE_CONSTRAINT = "diverged"
# Study user attribute prefix of every invocation's record: the stored trial count its sampler seed derives from and its
# wall seconds, ``None`` until that invocation ends.
_INVOCATIONS_ATTR = "invocation"
# Lock file in the study directory that one invocation holds from opening the study until its summary is published.
_STUDY_LOCK_FILENAME = "study.lock"
# The trial statuses whose value is the result of a completed training of the study: a duplicate carries its owner's stored value.
_BEST_STATUSES = frozenset({"completed", "duplicate"})
# Median-pruner settings of every study: pruning after 5 completed trials and only with 5 trials reported at the same point.
_MEDIAN_PRUNER_SETTINGS = {"n_startup_trials": 5, "n_min_trials": 5, "interval_steps": 1}
# TPE settings of every study: joint proposals over all parameters; trials run one at a time, so no proposal steers away from
# a trial an aborted invocation left running; and five start trials, the configured base among them, instead of the library's
# ten, which the smallest studies (8 trials) never leave.
_TPE_SETTINGS = {"multivariate": True, "constant_liar": False, "n_startup_trials": 5}
# Study key naming, relative to the study file, the supervised experiment a physics-weight study is the twin of.
_TWIN_KEY = "twin_of"
# Marks a study without the twin key, so an explicit null still counts as naming a twin.
_NO_TWIN = object()
_PHYSICS_PATH_PREFIX = "loss.physics."
# Trial user attribute naming the existing run a repeated trial answers from; a complete trial with it trained nothing.
_DUPLICATE_ATTR = "duplicate_of"
# The status a study report counts for a trial without a terminal status: running, or ended outside the trial driver.
_OPTUNA_STATE_STATUSES = {"complete": "completed", "pruned": "pruned", "fail": "failed", "running": "running", "waiting": "waiting"}
_HPO_FILES = (
    "experiments/tuning/experiments_tuning_optuna.py",
    "experiments/tuning/experiments_tuning_search_space.py",
)
_HPO_EXEMPTIONS = {"datasets/dataset_packages.py": "CLI module; Dataset administration does not act on study science"}
HPO_PROJECTIONS = {
    "steady_flow": common.code_identity.CodeProjection(
        name="hpo_steady_flow",
        files=_HPO_FILES,
        exemptions={
            **_HPO_EXEMPTIONS,
            "datasets/packages/dataset_packages_trajectory.py": "transient package index summary, reached through the transient study branch",
        },
        includes=(learning.training.checkpoint.TRAINING_PROJECTIONS["steady_flow"],),
    ),
    "transient_drying": common.code_identity.CodeProjection(
        name="hpo_transient_drying",
        files=_HPO_FILES,
        exemptions={
            **_HPO_EXEMPTIONS,
            "domain/physics/domain_physics_brinkman.py": "steady mean-inlet-pressure reference of the shared scaling, only for steady encoding",
        },
        includes=(learning.training.checkpoint.TRAINING_PROJECTIONS["transient_drying"],),
    ),
}


class TrialProtocol(search_space.TrialLike, Protocol):
    """Minimal Optuna trial surface used by the objective: the search-space suggestions plus lifecycle calls."""

    number: int

    def report(self, value: float, step: int) -> None:
        """Report an intermediate metric value."""

    def set_user_attr(self, key: str, value: Any) -> None:
        """Set a serializable trial user attribute."""

    def set_constraint(self, key: str, value: float) -> None:
        """Set one constraint value; a positive value makes the trial infeasible."""

    def should_prune(self) -> bool:
        """Return whether Optuna wants to prune this trial."""
        ...


@dataclass(frozen=True)
class OptunaStudyConfig:
    """
    Resolved Optuna study configuration.

    Parameters
    ----------
    path : Path
        Source Optuna YAML path
    study : dict[str, Any]
        Name, seed, n_trials, the pruner's start point, the budget fraction and the full
        budget K it applies to
    base_config : dict[str, Any]
        Trial experiment at the trial budget, resolved through config defaults
    search_space : tuple[search_space.SearchSpaceParameter, ...]
        Parsed search-space parameters.
    dataset_identities : dict[str, Any] | None
        Validated physical Dataset-package evidence bound before description or
        execution. Loading remains storage-independent and leaves this unset.

    Notes
    -----
    The dataclass is frozen, but nested mappings are treated as owned resolved
    values and are defensively copied by runtime-override and trial preparation
    boundaries before mutation.

    """

    path: Path
    study: dict[str, Any]
    base_config: dict[str, Any]
    search_space: tuple[search_space.SearchSpaceParameter, ...]
    dataset_identities: dict[str, Any] | None = None


@dataclass(frozen=True)
class _OptunaStudyPaths:
    """Pure resolved study paths shared by dry-run planning and execution; the study's SQLite database lives in its directory."""

    study_dir: Path
    trial_root: Path
    storage: str
    local_storage_path: Path


@dataclass
class OptunaPointReporter:
    """
    Report the held-out objective at the trial's eligible budget validation points, keyed by the fixed point index.

    Points may be missing (a group that crosses several validates once). A non-eligible
    point (``validation/eligible`` 0) gets neither a report nor a pruning decision, so the
    pruner never compares an invented value; an eligible point must carry its finite objective.
    """

    trial: TrialProtocol
    objective_id: str
    direction: str
    best_value: float | None = None
    best_point: int | None = None
    last_reported_point: int | None = None
    last_reported_objective: float | None = None

    def __call__(self, metrics: Mapping[str, float]) -> None:
        """Report one eligible validation point at its index and ask the pruner once; skip a non-eligible point."""
        if not metrics["validation/eligible"]:
            return
        point, epoch = int(metrics["validation/point"]), int(metrics["epoch"])
        value = float(metrics[f"id/{self.objective_id}"])
        if not math.isfinite(value):
            msg = f"Eligible validation point {point} (epoch {epoch}) must carry a finite id/{self.objective_id}, got {value!r}."
            raise RuntimeError(msg)
        if self.best_value is None or _is_better(value, self.best_value, self.direction):
            self.best_value = value
            self.best_point = point
        self.trial.report(value, step=point)
        self.last_reported_point, self.last_reported_objective = point, value
        if self.trial.should_prune():
            msg = f"Pruned by Optuna at validation point {point} (epoch {epoch})"
            raise _trial_pruned_error()(msg)


@dataclass(frozen=True)
class _TrainedStartupPruner:
    """
    Start an Optuna pruner only after ``n_startup_trials`` complete trials that trained.

    A repeated trial completes with its owner's stored value, so TPE does not sample
    the point again, but it trained nothing and must not count as a training towards
    the pruner's startup. It reports no point, so the pruner's comparisons at a point
    never see it either.
    """

    n_startup_trials: int
    pruner: Any

    def prune(self, study: Any, trial: Any) -> bool:
        """Return the wrapped decision once enough complete trials trained, never before."""
        complete = study.get_trials(deepcopy=False, states=(_optuna_module().trial.TrialState.COMPLETE,))
        trained = sum(1 for completed in complete if _DUPLICATE_ATTR not in completed.user_attrs)
        return trained >= self.n_startup_trials and bool(self.pruner.prune(study, trial))


def _as_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    """Validate and return a mapping value."""
    if not isinstance(value, Mapping):
        msg = f"{label} must be a mapping, got: {type(value).__name__}"
        raise TypeError(msg)
    return cast("Mapping[str, Any]", value)


def _trial_pruned_error() -> type[Exception]:
    """Return Optuna's TrialPruned exception class using a lazy import."""
    exceptions = importlib.import_module("optuna.exceptions")
    return cast("type[Exception]", exceptions.TrialPruned)


def _optuna_module() -> Any:
    """Import Optuna lazily for study creation and CLI help friendliness."""
    return importlib.import_module("optuna")


def _is_better(value: float, best: float, direction: str) -> bool:
    """Return whether value improves best under the resolved direction."""
    if direction == "maximize":
        return value > best
    if direction == "minimize":
        return value < best
    msg = f"Unknown objective direction {direction!r}."
    raise ValueError(msg)


def _require_nonempty_string(value: Any, *, label: str) -> str:
    """Return a non-empty string without coercing another scalar type."""
    if not isinstance(value, str) or not value.strip():
        msg = f"{label} must be a non-empty string, got: {value!r}"
        raise TypeError(msg)
    return value


def _require_exact_int(value: Any, *, label: str, minimum: int | None = None) -> int:
    """Return one exact integer with an optional inclusive minimum."""
    if type(value) is not int:
        msg = f"{label} must be an integer, got: {value!r}"
        raise TypeError(msg)
    if minimum is not None and value < minimum:
        msg = f"{label} must be at least {minimum}, got: {value}"
        raise ValueError(msg)
    return value


def _trial_budget_epochs(full_budget_epochs: Any, budget_fraction: Any) -> int:
    """
    Return a trial's budget in epochs: the study's fraction of the experiment's budget K.

    The fraction is an exact real in (0, 1]; the product must be a whole number of
    epochs, so no trial trains a silently rounded budget.
    """
    full = _require_exact_int(full_budget_epochs, label="the experiment's budget K in epochs", minimum=1)
    if isinstance(budget_fraction, bool) or not isinstance(budget_fraction, (int, float)) or not 0 < budget_fraction <= 1:
        msg = f"study.budget_fraction must be a number in (0, 1], got {budget_fraction!r}."
        raise ValueError(msg)
    epochs = full * budget_fraction
    if not float(epochs).is_integer():
        msg = f"study.budget_fraction {budget_fraction} of the budget K = {full} epochs is {epochs}; choose K so that the trial budget is whole."
        raise ValueError(msg)
    return int(epochs)


def _resolve_study(raw_study: Mapping[str, Any], study_name: str, *, full_budget_epochs: int) -> dict[str, Any]:
    """
    Validate the authored study settings and add the study's name and budget K.

    The name is the study config's file stem and the budget K, which the authored
    ``budget_fraction`` applies to, comes from the experiment. ``n_warmup_steps`` is the
    first of the 20 validation points at which a trial can be pruned.
    """
    if set(raw_study) != _STUDY_KEYS:
        msg = f"study must state exactly {sorted(_STUDY_KEYS)}, got {sorted(raw_study, key=str)}."
        raise ValueError(msg)
    for key, minimum in (("seed", 0), ("n_trials", 1), ("n_warmup_steps", 0)):
        _require_exact_int(raw_study[key], label=f"study.{key}", minimum=minimum)
    if raw_study["seed"] >= 2**32:
        msg = f"study.seed must fit Optuna/NumPy's 32-bit sampler domain, got {raw_study['seed']}."
        raise ValueError(msg)
    if raw_study["n_warmup_steps"] >= learning.training.budget.VALIDATION_POINTS:
        msg = f"study.n_warmup_steps counts validation points and must be below {learning.training.budget.VALIDATION_POINTS}."
        raise ValueError(msg)
    return {**raw_study, "name": common.paths.validate_logical_name(study_name, label="study.name"), "full_budget_epochs": full_budget_epochs}


def _trial_experiment(experiment: Mapping[str, Any], budget_fraction: Any) -> tuple[dict[str, Any], int]:
    """
    Return the authored experiment a trial trains and the experiment's budget K.

    A steady experiment trains ``budget_fraction`` of its ``training.budget_epochs``.
    A transient study's experiment is a matched plan on the task base; its trial is the
    plan's stage-A-only A0 over that fraction of ``training.a0.budget_epochs``, without B's budget.
    """
    transient = experiment.get("task") == "transient_drying"
    if transient and not transient_plan.is_matched_a1_b_config(experiment):
        message = "A transient study tunes the A0 of a matched plan: its experiment inherits the task base.yaml (base: ../base.yaml)."
        raise ValueError(message)
    training = _as_mapping(experiment.get("training"), label="experiment.training")
    budget_owner = _as_mapping(training.get("a0"), label="experiment.training.a0") if transient else training
    full_budget = _require_exact_int(budget_owner.get("budget_epochs"), label="the experiment's budget K in epochs", minimum=1)
    trial_budget = _trial_budget_epochs(full_budget, budget_fraction)
    if transient:
        return transient_plan.stage_a_only_experiment(experiment, budget_epochs=trial_budget), full_budget
    return experiments.config.loader.apply_epoch_budget(experiment, trial_budget), full_budget


def _validate_physics_twin(
    twin_of: Any,
    base_config: Mapping[str, Any],
    parameters: Sequence[search_space.SearchSpaceParameter],
    *,
    origin: Path,
    budget_fraction: Any,
    apply_overrides: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> None:
    """
    Require a study that searches only ``loss.physics`` values to equal its named supervised experiment outside physics.

    Such a study tunes physics on a fixed model, so it is the twin of a supervised experiment (``study.twin_of``,
    relative to the study file). That experiment, with the same overrides and trial budget, must be supervised and
    equal the study's experiment in every scientific value outside ``loss.physics``, k included. Any other study
    has no twin key, not even a null one (``twin_of`` is ``_NO_TWIN`` when the key is absent).
    """
    is_twin = all(parameter.path.startswith(_PHYSICS_PATH_PREFIX) for parameter in parameters)
    if twin_of is _NO_TWIN or not is_twin:
        if twin_of is not _NO_TWIN or is_twin:
            message = (
                "A study that searches only loss.physics values is a physics twin and must name its supervised experiment "
                f"in study.{_TWIN_KEY}; no other study names one."
            )
            raise ValueError(message)
        return
    path = origin.parent / _require_nonempty_string(twin_of, label=f"study.{_TWIN_KEY}")
    loader = experiments.config.loader
    supervised, _ = _trial_experiment(apply_overrides(loader.apply_authored_base(loader.load_yaml(path), origin=path)), budget_fraction)
    supervised = loader.resolve_config(supervised, source=config_naming.config_source_from_path(path))
    if supervised["loss"]["physics"]["enabled"]:
        message = f"study.{_TWIN_KEY} must name a supervised experiment, but {path} enables physics."
        raise ValueError(message)
    twin, reference = (learning.training.checkpoint.effective_config_identity_payload(config) for config in (base_config, supervised))
    twin["loss"], reference["loss"] = ({key: value for key, value in payload["loss"].items() if key != "physics"} for payload in (twin, reference))
    differing = sorted(key for key in twin.keys() | reference.keys() if twin.get(key) != reference.get(key))
    if differing:
        message = f"The physics twin differs from its supervised experiment {path} outside loss.physics in: {differing}."
        raise ValueError(message)


def load_optuna_study_config(
    path: Path | str,
    *,
    epochs: int | None = None,
    train_dataset: str | None = None,
    revision: str | None = None,
) -> OptunaStudyConfig:
    """
    Load and semantically validate one complete Optuna study recipe.

    The inline experiment is deep-copied onto its task base, set to the trial budget
    (``study.budget_fraction`` of its budget K; a transient plan's A0 alone), and
    resolved first; the exact parameter schemas, approved paths, supported choices and
    base-value containment are then validated against that resolved config. Nothing
    later validates the study again.

    Parameters
    ----------
    path : pathlib.Path | str
        Optuna YAML containing only ``study``, ``experiment``, and
        ``search_space`` top-level blocks.
    epochs : int | None, optional
        Replace the experiment's budget K (steady ``training.budget_epochs``, transient
        ``training.a0.budget_epochs``) before the trial budget derives from it.
    train_dataset : str | None, optional
        Replace the experiment's exact training Dataset ID before resolution.
    revision : str | None, optional
        Label of a deliberately separate study location (``run.revision``).

    Returns
    -------
    OptunaStudyConfig
        Source path, study settings with their budget K, resolved trial
        experiment, and parsed search parameters.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not identify a readable YAML file.
    KeyError
        If ``experiment`` or ``search_space`` is absent, or a required nested
        semantic field is missing.
    TypeError
        If a mapping, scalar, or search parameter has the wrong exact type.
    ValueError
        If keys, study policy, resolved experiment semantics, search schemas,
        approved paths, supported choices, or base-value containment are invalid.

    Notes
    -----
    Loading is side-effect free: it does not import Optuna, create output paths,
    open study storage, allocate trial directories, or mutate the caller's YAML
    mappings. Every failure occurs before study or trial lifecycle state exists.

    """
    source_path = Path(path)
    file_source = config_naming.config_source_from_path(source_path)
    if file_source.family not in {common.paths.OPTUNA_FAMILY, config_naming.EXTERNAL_FAMILY}:
        msg = f"Optuna YAML must live in configs/03_learning/<task>/optuna/ or outside the config tree, got {source_path}."
        raise ValueError(msg)
    study_source = config_naming.ConfigSource(file_source.task, common.paths.OPTUNA_FAMILY, file_source.name)
    raw = experiments.config.loader.load_yaml(source_path)
    raw_mapping = _as_mapping(raw, label="Optuna YAML")
    allowed_root = OPTUNA_ROOT_KEYS
    unknown_root = sorted(set(raw_mapping).difference(allowed_root))
    if unknown_root:
        msg = f"Optuna YAML contains unknown top-level key(s): {unknown_root}."
        raise ValueError(msg)

    if "experiment" not in raw_mapping:
        msg = "Optuna YAML must contain an experiment block"
        raise KeyError(msg)
    if "search_space" not in raw_mapping:
        msg = "Optuna YAML must contain a search_space block"
        raise KeyError(msg)

    # A physics twin's supervised experiment gets the same overrides, so both derive the same trial.
    apply_overrides = functools.partial(
        experiments.config.loader.apply_training_overrides, epochs=epochs, train_dataset=train_dataset, revision=revision
    )
    authored_experiment = apply_overrides(
        experiments.config.loader.apply_authored_base(_as_mapping(raw_mapping["experiment"], label="experiment"), origin=source_path)
    )
    raw_study = dict(_as_mapping(raw_mapping.get("study"), label="study"))
    twin_of = raw_study.pop(_TWIN_KEY, _NO_TWIN)
    effective_experiment, full_budget_epochs = _trial_experiment(authored_experiment, raw_study.get("budget_fraction"))
    study = _resolve_study(raw_study, study_source.name, full_budget_epochs=full_budget_epochs)
    base_config = experiments.config.loader.resolve_config(effective_experiment, source=study_source)
    if base_config["tracking"]["wandb"]["workflow"] != "optuna_trial":
        msg = "experiment.tracking.wandb.workflow must be 'optuna_trial' for an Optuna study."
        raise ValueError(msg)
    search_parameters = search_space.parse_search_space(raw_mapping["search_space"])
    search_space.validate_search_space_paths(base_config, search_parameters)
    _validate_search_space_choices(base_config, search_parameters)
    _validate_transient_study_policy(base_config, search_parameters)
    _validate_physics_twin(
        twin_of,
        base_config,
        search_parameters,
        origin=source_path,
        budget_fraction=study["budget_fraction"],
        apply_overrides=apply_overrides,
    )
    if not _task_base_path(base_config["task"]).is_file():
        msg = f"The task base {_task_base_path(base_config['task'])} that the best config is exported against is missing."
        raise ValueError(msg)

    return OptunaStudyConfig(
        path=source_path,
        study=study,
        base_config=base_config,
        search_space=search_parameters,
    )


def _trial_name_values(
    parameters: Sequence[search_space.SearchSpaceParameter],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    """Select the sampled values a trial directory name shows; model parameters live in the model label."""
    return {parameter.name: overrides[parameter.path] for parameter in parameters if not parameter.path.startswith(_MODEL_PARAMS_PREFIX)}


def _validate_search_space_choices(
    base_config: dict[str, Any],
    parameters: Sequence[search_space.SearchSpaceParameter],
) -> None:
    """
    Validate every declared endpoint or choice as a full config.

    Candidate values are applied one path at a time to the resolved base config, those that
    can fail only together in pairs (``search_space.candidate_overrides``).
    Any model, loss, device-policy, or task-contract violation fails before
    Optuna storage or a trial run is created.
    """
    for parameter in parameters:
        for overrides in search_space.candidate_overrides(parameter, parameters):
            candidate = overrides[parameter.path]
            candidate_config = search_space.apply_trial_overrides(base_config, overrides)
            candidate_config = experiments.config.loader.finalize_run_layout(
                candidate_config,
                trial=config_naming.trial_leaf(0, candidate_config, _trial_name_values((parameter,), overrides)),
            )
            try:
                experiments.config.loader.validate_resolved_config(candidate_config)
            except (KeyError, TypeError, ValueError) as error:
                msg = f"Search-space candidate {candidate!r} for {parameter.path!r} violates the resolved experiment contract: {error}"
                raise ValueError(msg) from error


def _pruner_settings(study: Mapping[str, Any]) -> dict[str, int]:
    """Return every setting the study's median pruner is built with."""
    return {**_MEDIAN_PRUNER_SETTINGS, "n_warmup_steps": study["n_warmup_steps"]}


def _scientific_base_config(base_config: Mapping[str, Any]) -> dict[str, Any]:
    """Reuse the positive completed-training dependency payload for study identity."""
    return learning.training.checkpoint.effective_config_identity_payload(base_config)


def _hpo_implementation_sha256(task_id: str) -> str:
    """Hash the Optuna policy, search admission and the study task's training implementation."""
    projection = HPO_PROJECTIONS.get(task_id)
    if projection is None:
        msg = f"No HPO implementation projection is declared for task {task_id!r}."
        raise ValueError(msg)
    return projection.sha256()


def build_study_signature(config: OptunaStudyConfig) -> dict[str, Any]:
    """
    Build the canonical invocation-independent scientific study signature.

    Parameters
    ----------
    config : OptunaStudyConfig
        Loaded study with resolved base experiment and parsed search parameters.

    Returns
    -------
    dict[str, Any]
        SHA-256 digest and canonical payload covering task,
        scientific config, search space, objective, sampler/pruner, reporting, and
        trial lifecycle policy.

    Raises
    ------
    ValueError
        If the configured Datasets are not bound to validated physical identities.

    Notes
    -----
    Device/output location and W&B settings are operational and excluded. Every
    model-selection or training semantic participates in the digest. Construction
    is deterministic and does not mutate ``config`` or touch study storage.

    """
    if config.dataset_identities is None:
        msg = "A study signature binds validated physical Dataset identities; bind the configured Datasets first."
        raise ValueError(msg)
    objective = experiments.config.loader.get_resolved_objective(config.base_config)
    dataset_roles = {"binding": "validated_physical_packages", "roles": copy.deepcopy(config.dataset_identities)}
    payload = {
        "task": {
            "id": config.base_config["task"],
            "contract_digest": config.base_config["task_contract"]["digest"],
        },
        "scientific_base_config": _scientific_base_config(config.base_config),
        "dataset_roles": dataset_roles,
        "search_space": sorted(
            search_space.search_space_summary(config.search_space),
            key=lambda item: (str(item["path"]), str(item["name"])),
        ),
        "trial_budget": {
            "full_budget_epochs": config.study["full_budget_epochs"],
            "budget_fraction": config.study["budget_fraction"],
            "budget_epochs": config.base_config["training"]["budget_epochs"],
        },
        "objective": objective,
        "direction": objective["direction"],
        # The Optuna release defines what the sampler and pruner settings do, so another release is another study.
        "sampler": {
            "kind": "tpe",
            **_TPE_SETTINGS,
            "seed": config.study["seed"],
            "invocation_seed": "derived_from_seed_and_stored_trial_count",
            "optuna_version": metadata.version("optuna"),
        },
        "pruner": {"kind": "median", **_pruner_settings(config.study)},
        "reporting": {
            "metric_source": "held_out_evaluation",
            "validation_points": learning.training.budget.VALIDATION_POINTS,
            "event_model": "budget_validation_points",
            "step": "validation_point_index",
            "non_eligible_point": "neither_reported_nor_pruned",
            "pruning_subset": "id_only",
        },
        "trial_lifecycle": {
            "outcomes": list(_TRIAL_OUTCOMES),
            "diverged": "pruned_with_violated_constraint",
            "no_eligible_checkpoint": "pruned_without_value",
            "duplicate": "complete_with_stored_value_outside_pruner_startup",
            "resume_policy": "new_trials_only",
            "orphaned_running_trial": "failed_on_reopen",
            "first_trial": "configured_base",
            "trial_count_policy": "n_trials_is_total_allocation",
            "training_seed_policy": "fixed_configured_run_seed_across_trials",
            "trial_identity_policy": "native_zero_based_optuna_number",
        },
        "hpo_implementation_sha256": _hpo_implementation_sha256(config.base_config["task"]),
    }
    return {
        "digest": common.serialization.canonical_json_sha256(payload),
        "payload": payload,
    }


def describe_optuna_study_config(config: OptunaStudyConfig) -> dict[str, Any]:
    """
    Describe a loaded study without creating runtime state.

    Parameters
    ----------
    config : OptunaStudyConfig
        Loaded study configuration.

    Returns
    -------
    dict[str, Any]
        Serializable source, study, paths, dataset/task/model identities, device
        policy, search space, objective, and complete semantic signature.

    Raises
    ------
    TypeError
        If a compact dataset-metadata component is invalid.
    ValueError
        If a Dataset is invalid or its grid cannot hold the searched modes.

    Notes
    -----
    Description reads compact model-training metadata but does not load dataset
    tensors, resolve hardware, create paths, open storage, allocate trials,
    initialize W&B, or import the Optuna SDK.

    """
    config = _bind_configured_dataset_identities(config)
    signature = build_study_signature(config)
    study_paths = _resolve_study_paths(config)
    return {
        "path": str(config.path),
        "study": config.study,
        "base_run_name": config.base_config["run"]["name"],
        "device_policy": config.base_config["run"]["device"],
        "storage": study_paths.storage,
        "study_dir": str(study_paths.study_dir),
        "trial_root": str(study_paths.trial_root),
        "task": config.base_config["task"],
        "model_kind": config.base_config["model"]["kind"],
        "dataset_roles": copy.deepcopy(config.dataset_identities),
        "objective": experiments.config.loader.get_resolved_objective(config.base_config),
        "search_space": search_space.search_space_summary(config.search_space),
        "semantic_signature": signature,
    }


def _study_dir(config: OptunaStudyConfig) -> Path:
    """Return the task-, dataset- (with its Train subset) and epoch-budget-owned study directory under the experiments root."""
    return common.paths.resolve_study_dir(
        str(config.base_config["task"]),
        experiments.config.loader.layout_dataset(config.base_config),
        str(config.study["name"]),
        config.base_config["training"]["budget_epochs"],
        config.base_config["run"].get("revision"),
        output_root=Path(config.base_config["paths"]["output_root"]),
    )


def _database_study_id(config: OptunaStudyConfig) -> str:
    """Return the storage-wide study identifier, unique across tasks, Datasets, epoch budgets and revisions."""
    return f"{config.base_config['task']}/{experiments.config.loader.layout_dataset(config.base_config)}/{_study_dir(config).name}"


def _resolve_study_paths(config: OptunaStudyConfig) -> _OptunaStudyPaths:
    """Resolve the study's SQLite database, study and trial roots without creating any path."""
    study_name = common.paths.validate_logical_name(config.study["name"], label="study.name")
    study_dir = _study_dir(config)
    local_storage_path = study_dir / f"{study_name}.db"
    return _OptunaStudyPaths(study_dir, study_dir / common.paths.STUDY_TRIALS_DIRNAME, f"sqlite:///{local_storage_path}", local_storage_path)


def _configured_dataset_identities(config: Mapping[str, Any]) -> dict[str, Any]:
    """Admit the configured Datasets and return their identities, the training Dataset's first."""
    task_id = config["task"]
    storage_root = common.paths.storage_root_for_datasets_root(config["paths"]["dataset_root"])

    def summarize(dataset_id: str) -> dict[str, Any]:
        # The one manifest reader admits the manifest and rehashes the payload digests it binds, for either task.
        manifest = datasets.packages.manifest.load_package_manifest(task_id, dataset_id, storage_root=storage_root)
        # Locations stay outside the signature, as device and output root do: the digests identify the Dataset.
        # A transient Dataset counts its cases and stored regular states; a steady study keeps its sample count alone.
        counts = datasets.packages.manifest.MANIFEST_COUNT_KEYS[task_id] if task_id == "transient_drying" else ("sample_count",)
        return {
            "dataset_id": manifest["dataset_id"],
            "dataset_view": manifest["dataset_view"],
            "dataset_digest": manifest["dataset_digest"],
            "channel_contract_digest": manifest["channel_contract_digest"],
            "manifest_schema": {"kind": manifest["schema_kind"]},
            "payload_sha256": manifest["payload_sha256"],
            "derived_payload_sha256": manifest["derived_payload_sha256"],
            **{key: manifest[key] for key in counts},
            "grid_shape": list(manifest["grid"]["shape"]),
            "source_case_count": manifest["source_case_count"],
            "materials": copy.deepcopy(manifest["materials"]),
            "source_case_identity_digest": common.serialization.canonical_json_sha256(manifest["source_case_identities"]),
            "validation": "validated_package_manifest_and_payload_digests",
        }

    return {
        "train": summarize(config["data"]["train_dataset"]),
        "material_ood": [summarize(dataset_id) for dataset_id in config["data"]["material_ood_datasets"]],
    }


def _validate_modes_on_training_grid(config: OptunaStudyConfig, canonical_shape: Sequence[int]) -> None:
    """
    Refuse a study whose largest searched modes its training grid cannot hold, by the check each training runs before it builds its model.

    The grid is the bound Train Dataset's at the study's stride, so no trial can start that this check would refuse.
    """
    shape = datasets.contracts.grid.resolve_spatial_view((canonical_shape[0], canonical_shape[1]), config.base_config["data"]["spatial_stride"])
    for overrides in search_space.largest_mode_overrides(config.search_space):
        candidate = search_space.apply_trial_overrides(config.base_config, overrides)
        try:
            learning.models.factory.validate_transient_model_spatial_shape(candidate, shape)
        except ValueError as error:
            msg = f"Search-space candidate {overrides} does not fit the training grid {shape}: {error}"
            raise ValueError(msg) from error


def _bind_configured_dataset_identities(config: OptunaStudyConfig) -> OptunaStudyConfig:
    """Bind current validated physical Dataset evidence to one study invocation, whose searched modes must fit that Dataset's grid."""
    identities = _configured_dataset_identities(config.base_config)
    _validate_modes_on_training_grid(config, identities["train"]["grid_shape"])
    return replace(config, dataset_identities=copy.deepcopy(identities))


def _build_pruner(study: Mapping[str, Any]) -> Any:
    """Build the study's median pruner, whose startup counts only trials that trained; Optuna stays lazy."""
    settings = _pruner_settings(study)
    return _TrainedStartupPruner(n_startup_trials=settings["n_startup_trials"], pruner=_optuna_module().pruners.MedianPruner(**settings))


def _invocation_sampler_seed(study: Mapping[str, Any], stored_trials: int) -> int:
    """
    Return the sampler seed of one invocation, derived from the study seed and the trials the study stores when it opens.

    A reopened study thus continues with a new random stream instead of repeating its
    first invocation's draws, and the same sequence of invocations reproduces the same trials.
    """
    return common.random.derive_subseed(study["seed"], f"optuna_sampler_after_{stored_trials}_trials") % 2**32


def _build_sampler(seed: int) -> Any:
    """Build the TPE sampler of one invocation with its derived seed; Optuna stays lazy."""
    return _optuna_module().samplers.TPESampler(seed=seed, **_TPE_SETTINGS)


def _prepare_trial_config(
    study_config: OptunaStudyConfig, trial: TrialProtocol, *, sampler_seed: int, search_signature: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample one trial at the configured fixed training seed; it records its invocation's sampler seed and its study's signature digest."""
    overrides = search_space.suggest_trial_overrides(trial, study_config.search_space)
    config = search_space.apply_trial_overrides(study_config.base_config, overrides)
    training_seed = config["run"]["seed"]
    leaf = config_naming.trial_leaf(trial.number, config, _trial_name_values(study_config.search_space, overrides))
    config = experiments.config.loader.finalize_run_layout(config, trial=leaf)
    config = experiments.config.loader.validate_resolved_config(config)
    context = {
        "study_name": str(study_config.study["name"]),
        "trial_number": trial.number,
        "training_seed": training_seed,
        "sampler_seed": sampler_seed,
        "overrides": overrides,
        "sampled_parameters": {parameter.name: copy.deepcopy(overrides[parameter.path]) for parameter in study_config.search_space},
        "search_signature": search_signature,
    }
    trial.set_user_attr("run_name", config["run"]["name"])
    trial.set_user_attr("run_seed", training_seed)
    trial.set_user_attr("sampler_seed", sampler_seed)
    trial.set_user_attr("overrides", overrides)
    return config, context


def _trial_run_dir(config: Mapping[str, Any]) -> Path:
    """Return the trial directory below its study, as the saved layout declares it."""
    return common.paths.resolve_config_run_dir(config)


def _runtime_error_is_allocation_oom(error: RuntimeError) -> bool:
    """
    Classify only established CUDA or CPU allocator OOM ``RuntimeError`` text.

    Matching is intentionally narrow so arbitrary runtime, driver, shape, and
    programming errors remain fatal rather than being mislabeled as prunable
    resource exhaustion.
    """
    message = str(error).lower()
    return (
        message.startswith("cuda out of memory")
        or "cuda error: out of memory" in message
        or "defaultcpuallocator: can't allocate memory" in message
        or "defaultcpuallocator: not enough memory" in message
        or "mmap failed: cannot allocate memory" in message
    )


def _validate_transient_study_policy(
    config: Mapping[str, Any],
    parameters: Sequence[search_space.SearchSpaceParameter],
) -> None:
    """Enforce transient Optuna search ownership: the A0 arm, the TaskSpec objective, and admitted architectures."""
    if config.get("task") != "transient_drying":
        return
    objective = experiments.config.loader.get_resolved_objective(config)
    transient_task = domain.tasks.registry.get_task("transient_drying")
    expected_metric = next(metric for metric in transient_task.default_metrics if metric.id == "normalized_drying_group_macro_rmse")
    expected_objective = expected_metric.as_dict(all_fields=transient_task.output_names)
    if objective != expected_objective:
        message = "Transient Optuna requires the TaskSpec-owned normalized drying group-macro objective."
        raise ValueError(message)
    training = _as_mapping(config["training"], label="experiment.training")
    if training["stage"] != "a" or training["comparison_arm"] != "a0":
        message = "Transient Optuna must use the immutable Stage-A A0 comparison arm."
        raise ValueError(message)
    model_paths = tuple(parameter.path for parameter in parameters if parameter.path.startswith("model."))
    if model_paths and config["model"]["kind"] not in learning.models.factory.TRANSIENT_MODEL_KINDS:
        message = "Transient Optuna architecture search admits only FNO, UNO, RNO, and U-RNO."
        raise ValueError(message)


def _trial_terminal_status(error: BaseException, trial_pruned: type[BaseException]) -> str:
    """Map a trial's exception to its terminal status; explicit classes take precedence over allocator text."""
    if isinstance(error, (KeyboardInterrupt, SystemExit)):
        return "interrupted"
    if isinstance(error, trial_pruned):
        return "pruned"
    if isinstance(error, FloatingPointError):
        return "nonfinite_pruned"
    if isinstance(error, (torch.cuda.OutOfMemoryError, MemoryError)) or (isinstance(error, RuntimeError) and _runtime_error_is_allocation_oom(error)):
        return "oom_pruned"
    return "failed"


def _duplicate_trial_outcome(config: Mapping[str, Any], trial: TrialProtocol) -> tuple[float | None, str] | None:
    """Return the stored value and owner of a trial whose exact experiment already ran.

    A trial of the same study (which fixes the epoch budget through its directory
    name) that completed its budget with the same objective supplies its stored value,
    once its run passes :func:`experiments.run.validate_completed_run`, whose refusal
    fails the trial. Any other existing owner of the identity (another study of the same epoch budget,
    an unfinished, pruned, diverged or ineligible trial) supplies no value, and the
    trial is pruned; the repeat of a diverged trial of the same study gets the same
    violated constraint. The trial's digest includes its epoch budget, so a trial
    of another budget and an ordinary steady run (whose digest is epoch-free) own other
    identities; ``None`` means the identity is new.
    """
    entry = experiments.registry.lookup(config)
    if entry is None:
        return None
    output_root = Path(config["paths"]["output_root"]).expanduser().resolve(strict=False)
    relative = entry.target.resolve(strict=False).relative_to(output_root).as_posix()
    trial.set_user_attr(_DUPLICATE_ATTR, relative)
    same_study = entry.kind == "trial" and entry.target.resolve(strict=False).parent == _trial_run_dir(config).resolve(strict=False).parent
    if not same_study:
        return None, relative
    summary = experiments.run.read_run_summary(entry.target)
    if summary.get("status") == "completed":
        # A completed owner's value is reused only through the completed-run admission of every consumer, its history included.
        summary = experiments.run.validate_completed_run(entry.target)["summary"]
    outcome = summary.get("training_outcome")
    outcome_status = outcome.get("status") if isinstance(outcome, Mapping) else None
    value = summary.get("best_metric")
    if (
        summary.get("status") == "completed"
        and outcome_status == "completed"
        and summary.get("objective") == dict(config["evaluation"]["objective"])
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ):
        return float(value), relative
    if outcome_status == "diverged":
        trial.set_constraint(_DIVERGENCE_CONSTRAINT, 1.0)
    return None, relative


def _trained_trial_status(result: Mapping[str, Any], trial: TrialProtocol) -> tuple[str, str | None]:
    """
    Return the trial status of a trained result and, for an outcome without a value, its pruning message.

    A diverged trial is pruned, so the median pruner never compares its points, and gets
    a violated constraint, so TPE ranks it behind every other trial; a trial without an
    eligible point is pruned without a value.
    """
    outcome = result["training_outcome"]
    if outcome["status"] == "completed":
        return "completed", None
    if outcome["status"] == "diverged":
        trial.set_constraint(_DIVERGENCE_CONSTRAINT, 1.0)
        return "diverged", f"Trial diverged at {outcome['budget_progress']:.3f} of its budget: {outcome['divergence']}"
    if outcome["status"] == "no_eligible_checkpoint":
        return "no_eligible_checkpoint", "Trial reached no eligible validation point, so it has no value."
    message = f"A trial cannot end with training outcome {outcome['status']!r}."
    raise RuntimeError(message)


def _trial_work(run_dir: Path, units_per_update: int) -> dict[str, Any]:
    """Return the work a trained trial spent from its terminal run summary: optimizer updates, optimisation seconds and k.

    Updates are the committed training work and seconds the attempt's measured optimisation
    clock; each is ``None`` when the summary does not record it.
    """
    summary = experiments.run.read_run_summary(run_dir)
    work = summary.get("training_work")
    return {
        "optimizer_steps": work.get("optimizer_steps") if isinstance(work, Mapping) else None,
        "train_seconds": summary.get("attempted_train_seconds"),
        "units_per_update": units_per_update,
    }


def run_trial(study_config: OptunaStudyConfig, trial: TrialProtocol, *, sampler_seed: int, search_signature: str) -> float:
    """
    Execute one trial of either task through the shared prepared-run lifecycle.

    Parameters
    ----------
    study_config : OptunaStudyConfig
        Loaded study with its runtime overrides.
    trial : TrialProtocol
        Optuna-compatible trial supplying suggestions, reports, pruning, and attrs.
    sampler_seed : int
        The seed the invocation derived for its sampler, which the trial records.
    search_signature : str
        The study's signature digest, which the trial records.

    Returns
    -------
    float
        Finite terminal held-out value of the resolved primary objective.

    Raises
    ------
    optuna.TrialPruned
        For explicit pruning, divergence (with a violated constraint), training
        without an eligible validation point, a non-finite numerical failure,
        narrowly classified OOM, or a duplicate whose stored value cannot be reused.
    BaseException
        Every other error and an interrupt propagate after the terminal publication.

    Notes
    -----
    A duplicate is answered from stored evidence before any device is resolved
    or run directory allocated. Every other trial gets a fresh study-qualified
    run leaf and never resumes. The shared lifecycle publishes the terminal
    summary with this driver's status and best reported value and point; this
    driver sets ``terminal_status``, records a trained trial's ``work`` and
    prints the one ``trial`` line of every outcome.

    """
    started = time.monotonic()
    trial_pruned = _trial_pruned_error()
    status = "failed"
    value: float | None = None
    device: torch.device | None = None
    # Setup runs inside the guarded attempt, so a refused sample still ends with a status and one trial line.
    context: Mapping[str, Any] = {"trial_number": trial.number, "sampled_parameters": {}}
    reporter: OptunaPointReporter | None = None
    trained: tuple[Path, int] | None = None

    def attempt() -> float:
        """Answer a duplicate from stored evidence, or train the trial through the shared run lifecycle."""
        nonlocal status, device, context, reporter, trained
        config, context = _prepare_trial_config(study_config, trial, sampler_seed=sampler_seed, search_signature=search_signature)
        objective = experiments.config.loader.get_resolved_objective(config)
        point_reporter = reporter = OptunaPointReporter(
            trial=trial,
            objective_id=str(objective["id"]),
            direction=str(objective["direction"]),
        )

        def report(_step: int, metrics: dict[str, float]) -> None:
            """Report each validation point to Optuna and expose the trial's best so far to W&B."""
            if "validation/point" not in metrics:
                return
            point_reporter(metrics)
            if point_reporter.best_value is not None:
                metrics["optuna/best_objective"] = point_reporter.best_value

        def best_reported(_status: str, outcome: Mapping[str, Any] | BaseException) -> dict[str, Any]:
            """Return the best reported point, with its value when the trial ended without a result that records one."""
            best = {"best_point": point_reporter.best_point}
            return {**best, "best_metric": point_reporter.best_value} if isinstance(outcome, BaseException) else best

        duplicate = _duplicate_trial_outcome(config, trial)
        if duplicate is not None:
            stored, owner = duplicate
            if stored is None:
                status = "duplicate_pruned"
                message = f"Trial duplicates the existing experiment at {owner}; it was not trained again."
                raise trial_pruned(message)
            status = "duplicate"
            return stored
        device_resolution = learning.device.resolve_device(config["run"]["device"], path="run.device")
        device = device_resolution.device
        # Preparation and execution classify a failure of the trial's run like the trial itself.
        resolve_status = functools.partial(_trial_terminal_status, trial_pruned=trial_pruned)
        run_dir = experiments.run.prepare_fresh_run(
            config, run_dir=_trial_run_dir(config), summary_extra=context, terminal_status_resolver=resolve_status
        )
        trained = (run_dir, int(config["training"]["units_per_update"]))
        result = experiments.run.execute_prepared_run(
            config,
            run_dir=run_dir,
            event_callback=report,
            summary_extra=context,
            device_resolution=device_resolution,
            terminal_status_resolver=resolve_status,
            terminal_evidence=best_reported,
        )
        status, pruned_message = _trained_trial_status(result, trial)
        if pruned_message is not None:
            raise trial_pruned(pruned_message)
        return float(result["best_metric"])

    try:
        value = attempt()
    except BaseException as error:
        if status not in {"duplicate_pruned", "diverged", "no_eligible_checkpoint"}:
            status = _trial_terminal_status(error, trial_pruned)
        if status == "failed":
            experiments.console.print_sanitized_traceback(error)
        else:
            # Pruned outcomes print no traceback; a lifecycle step that failed while recording them left notes.
            experiments.console.print_error_notes(error)
        if status == "nonfinite_pruned":
            message = f"Trial pruned after non-finite value: {error}"
            raise trial_pruned(message) from None
        if status == "oom_pruned":
            raise trial_pruned(_OOM_PRUNED_MESSAGE) from error
        raise
    else:
        return value
    finally:
        trial.set_user_attr("terminal_status", status)
        if trained is not None:
            trial.set_user_attr("work", _trial_work(*trained))
        experiments.console.optuna_trial_event(
            status,
            trial=int(context["trial_number"]),
            sampled=context["sampled_parameters"],
            duration_seconds=time.monotonic() - started,
            objective=value if value is not None or reporter is None else reporter.last_reported_objective,
            step=None if reporter is None else reporter.last_reported_point,
        )
        gc.collect()
        if device is not None and device.type == "cuda" and torch.cuda.is_initialized():
            with suppress(RuntimeError):
                torch.cuda.empty_cache()
            with suppress(RuntimeError):
                torch.cuda.reset_peak_memory_stats(device)


def create_objective(study_config: OptunaStudyConfig, *, sampler_seed: int, search_signature: str) -> Callable[[TrialProtocol], float]:
    """
    Create an Optuna objective callable for a resolved study config.

    Parameters
    ----------
    study_config : OptunaStudyConfig
        Resolved Optuna study configuration
    sampler_seed : int
        The invocation's derived sampler seed, recorded by every trial
    search_signature : str
        The study's signature digest, recorded by every trial

    Returns
    -------
    Callable[[TrialProtocol], float]
        Objective function suitable for study.optimize

    """

    def objective(trial: TrialProtocol) -> float:
        """Run one trial for Optuna's optimize loop."""
        return run_trial(study_config, trial, sampler_seed=sampler_seed, search_signature=search_signature)

    return objective


def with_runtime_overrides(
    config: OptunaStudyConfig,
    *,
    device: str | None = None,
    output_root: Path | str | None = None,
) -> OptunaStudyConfig:
    """
    Return a validated study copy with invocation-only runtime overrides.

    Parameters
    ----------
    config : OptunaStudyConfig
        Resolved study configuration to copy.
    device : str | None, optional
        Exact runtime policy applied to every trial for this invocation.
    output_root : pathlib.Path | str | None, optional
        Invocation-only study and trial output root.

    Returns
    -------
    OptunaStudyConfig
        Revalidated copy retaining unchanged scientific study semantics.

    Raises
    ------
    experiments.config.loader.ConfigError
        If the device override or resulting resolved config is invalid.

    Notes
    -----
    The input object is not mutated. This function validates requested policy but
    does not resolve hardware, create the output root, or alter the semantic study
    signature because both overrides are invocation-only.

    """
    base_config = copy.deepcopy(config.base_config)
    if device is not None:
        base_config["run"]["device"] = device
    if output_root is not None:
        base_config["paths"]["output_root"] = str(Path(output_root).expanduser())
    base_config = experiments.config.loader.validate_resolved_config(base_config)
    return replace(config, base_config=base_config, dataset_identities=None)


def _publish_new_study(study: Any, config: OptunaStudyConfig, *, signature: Mapping[str, Any], numerical_environment: Mapping[str, Any]) -> None:
    """Enqueue the configured base as a new study's first trial and publish its identity, the signature digest last as the commit mark."""
    study.enqueue_trial(_base_trial_parameters(config))
    study.set_user_attr(_NUMERICAL_ENVIRONMENT_ATTR, dict(numerical_environment))
    study.set_user_attr(_STUDY_SIGNATURE_PAYLOAD_ATTR, signature["payload"])
    study.set_user_attr(_STUDY_SIGNATURE_ATTR, signature["digest"])


def _validate_existing_study(study: Any, *, study_dir: Path, signature: Mapping[str, Any], numerical_environment: Mapping[str, Any]) -> None:
    """
    Admit an existing study only when its signature and numerical environment match.

    A study without a signature, such as one whose creation was killed, is refused by its
    folder. Name and storage identity alone never authorize adding fresh trials.
    """
    if _STUDY_SIGNATURE_ATTR not in study.user_attrs:
        msg = f"The Optuna study in {study_dir} has no semantic signature: its creation did not finish. Delete that folder to start the study again."
        raise ValueError(msg)
    required = {_STUDY_SIGNATURE_ATTR: signature["digest"], _NUMERICAL_ENVIRONMENT_ATTR: dict(numerical_environment)}
    mismatched = sorted(key for key, value in required.items() if study.user_attrs.get(key) != value)
    if mismatched:
        msg = f"Existing Optuna study semantic signature mismatch in: {mismatched}."
        raise ValueError(msg)


def _create_or_load_study(
    *,
    optuna: Any,
    study_name: str,
    direction: str,
    pruner: Any,
    sampler_for: Callable[[int], Any],
    storage: str,
) -> tuple[Any, bool, int]:
    """
    Create a study or explicitly load the exact duplicate-name study; return it, whether it existed and its stored trials.

    Creation never uses ``load_if_exists``. Only Optuna's dedicated duplicate
    exception selects the load path, and the returned boolean requires callers
    to perform semantic-signature admission before optimization. ``sampler_for``
    builds the invocation's sampler from the number of trials the study stores.
    """
    try:
        study = optuna.create_study(
            study_name=study_name,
            direction=direction,
            pruner=pruner,
            sampler=sampler_for(0),
            storage=storage,
            load_if_exists=False,
        )
    except optuna.exceptions.DuplicatedStudyError:
        study = optuna.load_study(
            study_name=study_name,
            storage=storage,
            pruner=pruner,
        )
        # The stored trials are known only once the study is loaded; the sampler continues after them.
        stored_trials = _allocated_trials(study.get_trials(deepcopy=False))
        study.sampler = sampler_for(stored_trials)
        return study, True, stored_trials
    return study, False, 0


def _trial_state_name(trial: Any) -> str:
    """Return one stable lowercase Optuna trial state name."""
    return str(getattr(getattr(trial, "state", None), "name", "unknown")).lower()


def _fail_orphaned_trials(study: Any) -> None:
    """
    Mark FAIL every trial an aborted invocation left RUNNING.

    The caller holds the study's lock, so no invocation runs a trial of this study: a RUNNING trial was left by
    one that ended without finalizing it (node loss, SIGKILL), and TPE must not keep it as pending.
    """
    states = _optuna_module().trial.TrialState
    for frozen in study.get_trials(deepcopy=False, states=(states.RUNNING,)):
        study.tell(frozen.number, state=states.FAIL)


def _base_trial_parameters(config: OptunaStudyConfig) -> dict[str, Any]:
    """Return the configured base value of every sampled parameter by its name: the study's first, counted trial."""
    return {parameter.name: copy.deepcopy(search_space.base_parameter_value(config.base_config, parameter.path)) for parameter in config.search_space}


def _allocated_trials(trials: Sequence[Any]) -> int:
    """Return the trials that used the study's allocation: all but an enqueued trial no invocation started yet."""
    return sum(_trial_state_name(trial) != "waiting" for trial in trials)


def _device_model(resolution: learning.device.DeviceResolution) -> str:
    """Return the CUDA device's name, else the device type."""
    return resolution.metadata.cuda_device_name or resolution.device_type


def _trial_status(trial: Any) -> str:
    """Return a trial's terminal status, or its Optuna state for a trial running or ended without one."""
    attrs = getattr(trial, "user_attrs", {})
    state = _trial_state_name(trial)
    if state != "running" and isinstance(attrs, Mapping) and "terminal_status" in attrs:
        return str(attrs["terminal_status"])
    return _OPTUNA_STATE_STATUSES.get(state, state)


def _study_lifecycle_summary(
    study: Any,
    *,
    config: OptunaStudyConfig,
    objective: Mapping[str, Any],
    requested_trials: int,
    reopened: bool,
    status: str,
    elapsed_seconds: float,
    include_importance: bool,
) -> dict[str, Any]:
    """
    Build one bounded study report from persisted Optuna trial and study facts.

    Trials are counted per terminal status, so diverged, ineligible and duplicate
    trials stay apart from completed and pruned ones. The best and the best so far
    after every trial come from completed trainings: a completed trial, or a duplicate,
    whose value is read from a completed training of the same study, so the best
    survives an owner whose Optuna trial crashed after its run was published; the
    earlier trial wins a tie. Parameter importance reads only the completed trials that
    trained. Each trained trial carries its work, and the study's seconds sum every
    ended invocation.
    """
    trials = sorted(study.trials, key=lambda item: int(item.number))
    states = [_trial_state_name(trial) for trial in trials]
    # The allocation counts trials by their Optuna state: a duplicate is finished, a diverged trial pruned, an aborted one failed.
    allocation = {
        "total": int(config.study["n_trials"]),
        "finished": states.count("complete"),
        "pruned": states.count("pruned"),
        "failed": states.count("fail"),
        "remaining": max(int(config.study["n_trials"]) - _allocated_trials(trials), 0),
    }
    statuses = [_trial_status(trial) for trial in trials]
    counts = dict.fromkeys((*_TRIAL_OUTCOMES, *_OPTUNA_STATE_STATUSES.values()), 0)
    for trial_status in statuses:
        counts[trial_status] = counts.get(trial_status, 0) + 1
    best: Any = None
    best_value: float | None = None
    inventory: list[dict[str, Any]] = []
    trained = [
        trial
        for trial, trial_status in zip(trials, statuses, strict=True)
        if trial_status == "completed" and trial.value is not None and _DUPLICATE_ATTR not in trial.user_attrs
    ]
    for trial, trial_status in zip(trials, statuses, strict=True):
        value = None if trial.value is None else float(trial.value)
        if trial_status in _BEST_STATUSES and value is not None and (best_value is None or _is_better(value, best_value, objective["direction"])):
            best, best_value = trial, value
        started = getattr(trial, "datetime_start", None)
        finished = getattr(trial, "datetime_complete", None)
        duration = (finished - started).total_seconds() if started is not None and finished is not None else None
        attrs = getattr(trial, "user_attrs", {})
        attrs = attrs if isinstance(attrs, Mapping) else {}
        inventory.append(
            {
                "number": int(trial.number),
                "state": _trial_state_name(trial),
                "status": trial_status,
                "value": trial.value,
                "best_objective_so_far": best_value,
                "params": copy.deepcopy(dict(getattr(trial, "params", {}))),
                "run_name": attrs.get("run_name"),
                "training_seed": attrs.get("run_seed"),
                "sampler_seed": attrs.get("sampler_seed"),
                "work": copy.deepcopy(attrs.get("work")),
                "duration_seconds": duration,
            }
        )
    invocations = [record["seconds"] for key, record in study.user_attrs.items() if key.startswith(f"{_INVOCATIONS_ATTR}/")]

    importance: dict[str, Any]
    if include_importance and len(trained) >= _PARAMETER_IMPORTANCE_MIN_COMPLETED_TRIALS and any(trial.params for trial in trained):
        optuna = _optuna_module()
        try:
            # An in-memory view of the trained trials only, so a duplicate's repeated point gets no extra weight.
            view = optuna.create_study(direction=study.direction)
            view.add_trials(trained)
            values = optuna.importance.get_param_importances(view)
        except (ImportError, RuntimeError, TypeError, ValueError) as error:
            importance = {"status": "unavailable", "reason": type(error).__name__, "values": {}}
        else:
            importance = {"status": "computed", "minimum_completed_trials": _PARAMETER_IMPORTANCE_MIN_COMPLETED_TRIALS, "values": values}
    else:
        importance = {
            "status": "not_computed",
            "reason": "insufficient_completed_trials",
            "minimum_completed_trials": _PARAMETER_IMPORTANCE_MIN_COMPLETED_TRIALS,
            "values": {},
        }

    return {
        "status": status,
        "study_name": config.study["name"],
        "task": config.base_config["task"],
        "model_kind": config.base_config["model"]["kind"],
        "objective": copy.deepcopy(dict(objective)),
        "sampler": {"kind": "tpe", **_TPE_SETTINGS, "seed": config.study["seed"]},
        "pruner": {"kind": "median", **_pruner_settings(config.study)},
        "training_seed": int(config.base_config["run"]["seed"]),
        "full_budget_epochs": config.study["full_budget_epochs"],
        "budget_fraction": config.study["budget_fraction"],
        "trial_budget_epochs": config.base_config["training"]["budget_epochs"],
        "allocation": allocation,
        "invocation_trials_requested": requested_trials,
        "continuation": "reopened" if reopened else "new",
        "attempted_trials": len(trials),
        "trial_counts": counts,
        "best_trial_number": int(best.number) if best is not None else None,
        "best_objective": best_value,
        "best_parameters": copy.deepcopy(dict(best.params)) if best is not None else {},
        "elapsed_seconds": elapsed_seconds,
        # An invocation still running, or one that ended without recording its seconds, is counted, never summed as zero.
        "study_seconds": math.fsum(seconds for seconds in invocations if seconds is not None),
        "unrecorded_invocations": sum(seconds is None for seconds in invocations),
        "parameter_importance": importance,
        "trials": inventory,
    }


def _task_base_path(task: str) -> Path:
    """Return the maintained ``base.yaml`` of one task, wherever a study file lives."""
    return Path(common.paths.get_project_root(), *config_naming.CONFIG_TREE, task, experiments.config.loader.AUTHORED_BASE_FILENAME)


def _authored_difference(
    merged: Mapping[str, Any], base: Mapping[str, Any], search_paths: Sequence[str], *, prefix: str = "", study_only: bool = False
) -> dict[str, Any]:
    """Return the leaves of ``merged`` that differ from ``base``; study-only sections keep only the searched paths."""
    result: dict[str, Any] = {}
    for key, value in merged.items():
        path = f"{prefix}.{key}" if prefix else key
        only = study_only or path in _STUDY_ONLY_PATHS
        base_value = base.get(key)
        if isinstance(value, Mapping):
            nested = _authored_difference(value, base_value if isinstance(base_value, Mapping) else {}, search_paths, prefix=path, study_only=only)
            if nested:
                result[key] = nested
        elif value != base_value or key not in base:
            if not only or any(searched == path or searched.startswith(f"{path}.") for searched in search_paths):
                result[key] = value
    return result


def _best_experiment_yaml(config: OptunaStudyConfig, summary: Mapping[str, Any], study_name: str) -> str:
    """Return the best trial and the study's K as an experiment config on the task's ``base.yaml`` that trains once copied to ``experiments/``."""
    overrides = {parameter.path: summary["best_parameters"][parameter.name] for parameter in config.search_space}
    if _ROUNDED_BEST_PATH in overrides:
        # The search stays continuous; the copied config and its name keep a learning rate of two significant digits.
        overrides[_ROUNDED_BEST_PATH] = float(format(overrides[_ROUNDED_BEST_PATH], _ROUNDED_BEST_FORMAT))
    authored = experiments.config.loader.load_yaml(config.path)["experiment"]
    # The trials derive from the study's K, an --epochs override included, so the export states that K wherever it differs from the base.
    merged = experiments.config.loader.apply_epoch_budget(
        experiments.config.loader.apply_authored_base(authored, origin=config.path), config.study["full_budget_epochs"]
    )
    overrides = search_space.resolve_search_overrides(config.base_config, overrides)
    for path, value in overrides.items():
        if path == search_space.MEMORY_WINDOW_PATH:
            # The matched plan states A0's window under its stage; the trials' single A0 stage holds it in ``temporal``.
            merged["training"]["a0"]["sampling"]["rollout_length_h"] = value
            continue
        # An omitted default is absent from the authored block: its first missing level is copied from the resolved config.
        authored_node: Any = merged
        resolved_node: Any = config.base_config
        for token in path.split("."):
            key: Any = int(token) if isinstance(authored_node, list) else token
            if isinstance(authored_node, dict) and key not in authored_node:
                authored_node[key] = copy.deepcopy(resolved_node[key])
                break
            authored_node, resolved_node = authored_node[key], resolved_node[int(token) if isinstance(resolved_node, list) else token]
        search_space.set_config_path(merged, path, value)
    base = experiments.config.loader.load_yaml(_task_base_path(config.base_config["task"]))
    task = merged.pop("task")
    best_config = search_space.apply_trial_overrides(config.base_config, overrides)
    # A transient study's experiment is its whole matched plan, so its differences also state the B and A1 settings no trial trains.
    differences = config_naming.complete_token_groups(_authored_difference(merged, base, list(overrides)), best_config)
    body = {"task": task, "base": "../../base.yaml", **experiments.config.loader.ordered_sections(differences)}
    label = config_naming.config_name(best_config, differences)
    header = (
        f"# Best trial {summary['best_trial_number']} of study {study_name}, objective {summary['best_objective']:.6g}; "
        f"copy to configs/03_learning/{task}/experiments/<group>/{label}.yaml to train it.\n"
    )
    return header + yaml.dump(body, default_flow_style=False, sort_keys=False)


def _publish_study_lifecycle_summary(paths: _OptunaStudyPaths, summary: Mapping[str, Any], config: OptunaStudyConfig) -> None:
    """Persist the best trial's config, then the summary as the commit record, in the study directory.

    The best config is built before anything is written, so a build error leaves both files untouched.
    """
    best_path = paths.study_dir / _BEST_CONFIG_FILENAME
    if summary["best_trial_number"] is None:
        best_path.unlink(missing_ok=True)
    else:
        common.serialization.atomic_write_text(best_path, _best_experiment_yaml(config, summary, paths.study_dir.name))
    common.serialization.atomic_write_json(paths.study_dir / _STUDY_SUMMARY_FILENAME, dict(summary))


def _emit_study_summary(summary: Mapping[str, Any], *, storage: str) -> None:
    """Emit one concise W&B-independent study terminal event naming the study's database and summary file."""
    experiments.console.optuna_study_event(
        str(summary["status"]),
        study=summary["study_name"],
        attempted_trials=summary["attempted_trials"],
        trial_counts=summary["trial_counts"],
        best_trial=summary["best_trial_number"],
        best_objective=summary["best_objective"],
        best_parameters=summary["best_parameters"],
        duration_seconds=summary["elapsed_seconds"],
        study_seconds=summary["study_seconds"],
        storage=storage,
        summary_file=_STUDY_SUMMARY_FILENAME,
    )


def _run_study_invocation(
    study_config: OptunaStudyConfig,
    *,
    objective: Mapping[str, Any],
    signature: Mapping[str, Any],
    numerical_environment: Mapping[str, Any],
    study_paths: _OptunaStudyPaths,
    trial_limit: int | None,
) -> Any:
    """
    Open or create the study, run this invocation's trials and publish the summary; the caller holds the study's lock.

    An existing study is admitted by its signature and fails the trials an aborted invocation left RUNNING. The
    invocation then runs what is left of ``study.n_trials``, at most ``trial_limit``.
    """
    optuna = _optuna_module()
    pruner = _build_pruner(study_config.study)
    study_name = common.paths.validate_logical_name(study_config.study["name"], label="study.name")
    study_paths.study_dir.mkdir(parents=True, exist_ok=True)
    common.paths.record_job_log_owner(study_paths.study_dir)

    def sampler_for(stored_trials: int) -> Any:
        """Build the invocation's sampler with the seed derived from the trials the study stores."""
        return _build_sampler(_invocation_sampler_seed(study_config.study, stored_trials))

    study, reopened, stored_trials = _create_or_load_study(
        optuna=optuna,
        study_name=_database_study_id(study_config),
        direction=str(objective["direction"]),
        pruner=pruner,
        sampler_for=sampler_for,
        storage=study_paths.storage,
    )
    sampler_seed = _invocation_sampler_seed(study_config.study, stored_trials)
    if reopened:
        # An existing study is continued in the tree it is bound to unless the job switched explicitly.
        experiments.source_binding.admit_continuation(
            experiments.source_binding.existing_study_run_dirs(study_config.base_config),
            study=study_paths.study_dir,
        )
        _validate_existing_study(study, study_dir=study_paths.study_dir, signature=signature, numerical_environment=numerical_environment)
        _fail_orphaned_trials(study)
    else:
        _publish_new_study(study, study_config, signature=signature, numerical_environment=numerical_environment)
    # Recorded before any trial, so a study that never reached a trial session keeps its tree.
    experiments.source_binding.record_study_session(study_paths.study_dir)
    remaining = max(int(study_config.study["n_trials"]) - _allocated_trials(study.trials), 0)
    trial_count = remaining if trial_limit is None else min(trial_limit, remaining)

    storage_label = str(study_paths.local_storage_path)
    # One record per invocation: the stored trial count its sampler seed derives from, and its seconds once it ends.
    invocation_key = f"{_INVOCATIONS_ATTR}/{uuid.uuid4().hex}"
    study.set_user_attr(invocation_key, {"stored_trials": stored_trials, "seconds": None})
    invocation_started = time.perf_counter()
    experiments.console.optuna_study_event(
        "started",
        study=study_name,
        task=study_config.base_config["task"],
        model_family=study_config.base_config["model"]["kind"],
        storage=storage_label,
        sampler="tpe",
        pruner="median",
        configured_trials=int(study_config.study["n_trials"]),
        invocation_trials=trial_count,
        budget_epochs=int(study_config.base_config["training"]["budget_epochs"]),
        full_budget_epochs=int(study_config.study["full_budget_epochs"]),
        continuation="reopened" if reopened else "new",
    )
    try:
        study.optimize(create_objective(study_config, sampler_seed=sampler_seed, search_signature=signature["digest"]), n_trials=trial_count)
    except BaseException as error:
        elapsed = time.perf_counter() - invocation_started
        try:
            study.set_user_attr(invocation_key, {"stored_trials": stored_trials, "seconds": elapsed})
        except Exception as record_error:  # noqa: BLE001 -- the error that ended the study stays the one the caller sees
            error.add_note(f"The invocation's seconds were not recorded: {record_error}")
        summary = _study_lifecycle_summary(
            study,
            config=study_config,
            objective=objective,
            requested_trials=trial_count,
            reopened=reopened,
            status="failed",
            elapsed_seconds=elapsed,
            include_importance=False,
        )
        try:
            _publish_study_lifecycle_summary(study_paths, summary, study_config)
        except Exception as publication_error:  # noqa: BLE001 -- the original study error must reach the caller
            sys.stderr.write(f"Warning: the study summary was not published after the study failed: {publication_error}\n")
        _emit_study_summary(summary, storage=storage_label)
        raise
    elapsed = time.perf_counter() - invocation_started
    study.set_user_attr(invocation_key, {"stored_trials": stored_trials, "seconds": elapsed})
    summary = _study_lifecycle_summary(
        study,
        config=study_config,
        objective=objective,
        requested_trials=trial_count,
        reopened=reopened,
        status="completed",
        elapsed_seconds=elapsed,
        include_importance=True,
    )
    _publish_study_lifecycle_summary(study_paths, summary, study_config)
    _emit_study_summary(summary, storage=storage_label)
    return study


def run_optuna_study(
    config: OptunaStudyConfig | Path | str,
    *,
    n_trials: int | None = None,
    device: str | None = None,
    output_root: Path | str | None = None,
) -> Any:
    """
    Run the fresh trials left of the study's allocation in a new or semantically identical study.

    Parameters
    ----------
    config : OptunaStudyConfig | pathlib.Path | str
        Loaded study or YAML path.
    n_trials : int | None, optional
        Positive limit on this invocation's trials; it runs at most the trials left of ``study.n_trials``, the
        study's total allocation, and all of them when omitted.
    device : str | None, optional
        Runtime-only ``auto``, ``cpu``, or strict ``cuda`` override.
    output_root : pathlib.Path | str | None, optional
        Invocation-only study database and trial-output root.

    Returns
    -------
    Any
        Optimized Optuna study object.

    Raises
    ------
    ValueError
        If an existing study has no semantic signature, or its signature or numerical environment (device model
        included) differs.
    TypeError
        If the trial limit is not an exact integer.
    RuntimeError
        If another invocation runs the same study.

    Notes
    -----
    Reopening adds fresh trial numbers. It never resumes partial run directories.
    A trial an aborted invocation left RUNNING is failed when the study is next opened.
    One invocation runs a study at a time: it holds the study's lock from opening
    the study and counting its trials until its summary is published, and a second
    invocation of the same study is refused before it opens the study.

    """
    study_config = load_optuna_study_config(config) if isinstance(config, (str, Path)) else config
    study_config = with_runtime_overrides(study_config, device=device, output_root=output_root)
    # Every trial runs on the one device resolved here, so an ``auto`` policy cannot change between trials.
    device_resolution = learning.device.resolve_device(study_config.base_config["run"]["device"], path="run.device")
    study_config = _bind_configured_dataset_identities(with_runtime_overrides(study_config, device=device_resolution.device_type))
    objective = experiments.config.loader.get_resolved_objective(study_config.base_config)
    signature = build_study_signature(study_config)
    # The device model is bound with the numerical environment, so a study runs on one GPU type.
    numerical_environment = {**learning.training.checkpoint.numerical_environment_identity(), "device_model": _device_model(device_resolution)}

    if n_trials is not None and type(n_trials) is not int:
        msg = f"Optuna n_trials must be an integer, got: {n_trials!r}"
        raise TypeError(msg)
    if n_trials is not None and n_trials <= 0:
        msg = f"Optuna n_trials must be positive, got {n_trials}."
        raise ValueError(msg)

    study_paths = _resolve_study_paths(study_config)
    study_name = common.paths.validate_logical_name(study_config.study["name"], label="study.name")
    # The study's database lives in its directory, so the lock there binds every invocation of the study.
    with ExitStack() as invocation:
        try:
            invocation.enter_context(common.locking.exclusive_file_lock(study_paths.study_dir / _STUDY_LOCK_FILENAME, blocking=False))
        except common.locking.FileLockUnavailableError as error:
            msg = (
                f"Optuna study {study_name!r} is already run by another invocation ({study_paths.study_dir}); "
                "one invocation runs a study at a time, so start this one after it ends."
            )
            raise RuntimeError(msg) from error
        return _run_study_invocation(
            study_config,
            objective=objective,
            signature=signature,
            numerical_environment=numerical_environment,
            study_paths=study_paths,
            trial_limit=n_trials,
        )
