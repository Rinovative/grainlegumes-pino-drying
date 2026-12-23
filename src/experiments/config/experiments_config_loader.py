"""Load and strictly resolve semantic experiment configurations.

Responsibilities:
  - Parse YAML mappings under the strict experiment schema
  - Merge an authored experiment's optional shared task base before validation
  - Reject unknown keys, identifiers, fields, and contradictory settings
  - Derive task-fixed channels, defaults, objective, and task-contract digest
  - Record the running training and model digests as a fresh config's ``producer`` evidence and preserve them on saved configs
  - Construct dataloaders from an already resolved configuration, capping their workers at the CPUs available to the process
  - Resolve a config's pinned Dataset folders and admit them read-only for a continuation by its loaders' steps before a
    payload, against its saved split
  - Atomically save resolved YAML and derive the run layout and observer organization from the config source

Design principles:
  - Semantic resolution is strict, path-aware, deterministic, and side-effect free
  - Task-fixed semantics and full metric definitions come only from domain.tasks
  - Executable YAMLs use one canonical section order and explicitly select their objective
  - Saved configuration identifiers never depend on Python class names

This module does NOT:
  - Define dataset storage or fingerprints. Dataset objects enforce those contracts
  - Implement physics equations or metric mathematics. Domain and learning modules do
  - Own checkpoint, resume, run-directory, or artifact lifecycle

Notes:
  Stage budgets:
    - Steady and A0 state ``training.budget_epochs``, epochs of the full Train set that the run converts to seen units.
    - ``stage_a_only`` trains A0 alone; ``training.budget_epochs`` equals the schedule's ``budget_epochs``.
    - ``matched_a1_b`` keeps A0's budget epochs K with ``budget_unit: supervised_transitions``: B stops after
      K x N supervised transitions (N those of the full Train set over every model step) and A1 after B's receipt;
      neither has an epoch cap.
  Model steps and durations:
    - A transient run trains on the model steps ``data.time_steps_h`` (hours, canonical ascending); every configured
      duration (``temporal.sampling.*_h``, ``training.curriculum.lengths_h``) is in hours and must be a whole number
      of model calls at each of them. Steady flow has no time axis and refuses the key.
  Run layout:
    - Budget epochs, units per update and schedule name every run's seed group, so another value is another run.

"""

from __future__ import annotations

import copy
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from io import StringIO
from itertools import pairwise
from pathlib import Path
from typing import Any, NoReturn, cast

import yaml

from src import common, datasets, domain, learning
from src.learning.losses import learning_losses_factory as loss_factory
from src.learning.metrics import learning_metrics as metric_registry
from src.learning.models import learning_models_factory as model_factory
from src.learning.transient.learning_transient_contracts import TransientTensorizerSpec
from src.learning.transient.learning_transient_curriculum import RolloutCurriculum

from . import experiments_config_defaults as config_defaults
from . import experiments_config_naming as config_naming


class ConfigError(ValueError):
    """
    Represent a path-qualified semantic configuration violation.

    This error is raised at raw-schema and resolved-config boundaries. Registry
    errors are wrapped as ``ConfigError`` when their meaning belongs to a YAML
    path, while unknown standalone registry lookups may still raise ``ValueError``.
    """


# The one section order of every written config: the user's choices first, ``evaluation`` last (a saved run config lists
# ``task_contract`` just before it), any other key between; see ``ordered_sections``.
CANONICAL_EXPERIMENT_SECTION_ORDER = (
    "task",
    "model",
    "data",
    "loss",
    "optimizer",
    "scheduler",
    "training",
    "run",
    "tracking",
    "model_inputs",
    "temporal",
    "evaluation",
)
_LAST_SECTIONS = ("task_contract", "evaluation")
_ROOT_KEYS = frozenset(CANONICAL_EXPERIMENT_SECTION_ORDER)
EXPERIMENT_ROOT_KEYS = _ROOT_KEYS
# An authored experiment may name its task's shared base; the base owns values every maintained file shares.
AUTHORED_BASE_KEY = "base"
AUTHORED_BASE_FILENAME = "base.yaml"
_TASK_FIXED_KEYS = frozenset(
    {
        "input_fields",
        "output_fields",
        "in_channels",
        "out_channels",
        "task_contract",
        "preprocessing",
        "physics",
        "paths",
    }
)
# Resolution records the running training and model digests here; saved configs keep them as producer evidence.
_PRODUCER_KEY = "producer"
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_ADAM_BETA_COUNT = 2
_DATA_LOSS_KEYS = frozenset({"kind", "weight"})
_DATA_KEYS = frozenset(
    {
        "train_dataset",
        "material_ood_datasets",
        "train_subset",
        "evaluation_batch_size",
        "num_workers",
        "pin_memory",
        "persistent_workers",
        "spatial_stride",
        "mirror",
    }
)
# A transient run also selects its model steps; steady flow has no time axis.
_TRANSIENT_DATA_KEYS = _DATA_KEYS | {"time_steps_h"}
_REQUIRED_TRAINING_KEYS = ("units_per_update", "memory_batch", "weight_average")
# The cosine is the standard schedule; the plateau variant exists only until the scheduler comparison.
_SCHEDULER_KEYS_BY_KIND = {"cosine": frozenset({"kind"}), "reduce_on_plateau": frozenset({"kind", "factor", "patience"})}
_PHYSICS_WEIGHT_NAMES = ("momentum_weight", "continuity_weight", "boundary_weight")
_TRANSIENT_PHYSICS_WEIGHT_NAMES = tuple(f"{term}_weight" for term in loss_factory.TRANSIENT_PHYSICS_TERMS)
# An enabled transient physics loss states every one of these keys; the code holds no default for them.
_TRANSIENT_PHYSICS_KEYS = frozenset({"enabled", "derivatives", "interior_crop", "time_scheme", "chi", "start_h", *_TRANSIENT_PHYSICS_WEIGHT_NAMES})
_RESOLVED_PATH_KEYS = frozenset(
    {
        "project_root",
        "storage_root",
        "dataset_root",
        "output_root",
    }
)
_SECTION_KEYS = {
    "run": frozenset({"seed", "revision", "deterministic", "device", "name", "layout"}),
    "data": _TRANSIENT_DATA_KEYS,  # the task-owned resolution refuses time_steps_h for steady flow
    "model": frozenset({"kind", "params", "nonnegative_water"}),  # the task-owned resolution refuses nonnegative_water for steady flow
    "loss": frozenset({"data", "physics"}),
    "evaluation": frozenset({"metrics", "objective"}),
    "optimizer": frozenset({"kind", "lr", "weight_decay", "betas", "second_moment_floor"}),
    "scheduler": frozenset({"kind", "factor", "patience"}),
    "training": frozenset(
        {
            "budget_epochs",
            "stage_schedule",
            "stage",
            "comparison_arm",
            "units_per_update",
            "memory_batch",
            "curriculum",
            "teacher_handoff",
            "matched_a1_b",
            "weight_average",
            "start_state_noise",
        }
    ),
    "tracking": frozenset({"wandb"}),
}
# Training keys only a transient stage reads; a steady run states its budget, k, memory batch and weight average alone.
_TRANSIENT_TRAINING_KEYS = _SECTION_KEYS["training"].difference({"budget_epochs", *_REQUIRED_TRAINING_KEYS})
# The training loop records an ID metric's history keys as ``id/<id>``, ``id/guardrail/one_step/<id>`` and ``id/<id>/component/<name>``,
# the longest with a relative norm's unavailable case count; an id is bounded so that each fits the history's key bound.
_LONGEST_METRIC_KEY_DECORATION = len("id/") + len(f"/component/{metric_registry.UNAVAILABLE_CASE_VALUES}")
_MAX_METRIC_ID_LENGTH = learning.training.history.MAX_METRIC_KEY_LENGTH - _LONGEST_METRIC_KEY_DECORATION


def _as_mapping(value: Any, *, path: str) -> dict[str, Any]:
    """Return a mutable mapping copy with path-rich type errors."""
    if not isinstance(value, Mapping):
        msg = f"{path} must be a mapping, got {type(value).__name__}."
        raise ConfigError(msg)
    return dict(value)


def _real_number(value: object) -> float:
    """Return one YAML value as a float: NaN for booleans and non-numbers, infinity for integers beyond the float range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.nan
    try:
        return float(value)
    except OverflowError:  # an integer beyond the float range is no finite number either
        return math.inf


def is_positive_finite(value: object) -> bool:
    """Return whether one YAML value is a positive finite real number, rejecting booleans and integers beyond the float range."""
    number = _real_number(value)
    return math.isfinite(number) and number > 0


def _non_negative_number(value: object, *, path: str) -> float:
    """Return one finite non-negative YAML number; reject booleans, numeric text and integers beyond the float range."""
    number = _real_number(value)
    if not math.isfinite(number) or number < 0:
        msg = f"{path} must be a finite non-negative number, got {value!r}."
        raise ConfigError(msg)
    return number


def _non_negative_integer(value: object, *, path: str) -> int:
    """Return one non-negative YAML integer; reject booleans, floats, and numeric text."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"{path} must be a non-negative integer, got {value!r}."
        raise ConfigError(msg)
    return value


def _reject_unknown(mapping: Mapping[str, Any], allowed: frozenset[str], *, path: str) -> None:
    """Reject keys outside one strict schema node."""
    unknown = sorted(set(mapping).difference(allowed), key=str)  # YAML admits non-string keys, which plain sorting cannot order
    if unknown:
        msg = f"{path} contains unknown key(s): {unknown}. Allowed keys: {sorted(allowed)}."
        raise ConfigError(msg)


def _exact_mapping(value: Any, keys: frozenset[str], *, path: str) -> dict[str, Any]:
    """Return a mutable copy of one schema node that states exactly ``keys``, refusing a missing or unknown key by its path."""
    mapping = _as_mapping(value, path=path)
    if set(mapping) != keys:
        msg = f"{path} must state exactly {sorted(keys)}, got {sorted(mapping, key=str)}."
        raise ConfigError(msg)
    return mapping


def _validate_input_schema(user_config: Mapping[str, Any]) -> None:  # noqa: C901, PLR0912
    """
    Reject noncanonical task-fixed overrides and unknown nested keys.

    Validation walks every user-addressable schema node before defaults are
    merged. It admits only semantic selectors, rejects derived task contracts
    and channel counts, and reports the exact dotted path of an unsupported key.
    The supplied mapping is inspected without mutation.
    """
    fixed = sorted(set(user_config).intersection(_TASK_FIXED_KEYS))
    if fixed:
        msg = f"Task-fixed config key(s) cannot be overridden: {fixed}. Select a registered task instead."
        raise ConfigError(msg)
    if _PRODUCER_KEY in user_config:
        msg = "producer is recorded from the running code when a config is resolved; an executable request must not supply it."
        raise ConfigError(msg)
    _reject_unknown(user_config, _ROOT_KEYS, path="config")

    for section, allowed in _SECTION_KEYS.items():
        if section not in user_config or user_config[section] is None:
            continue
        section_mapping = _as_mapping(user_config[section], path=section)
        _reject_unknown(section_mapping, allowed, path=section)

    raw_run = _as_mapping(user_config.get("run"), path="run")
    derived_run_keys = sorted({"name", "layout"}.intersection(raw_run))
    if derived_run_keys:
        msg = f"Derived run key(s) must not be supplied by an executable request: {derived_run_keys}."
        raise ConfigError(msg)

    model = _as_mapping(user_config.get("model"), path="model")
    params = _as_mapping(model.get("params"), path="model.params")
    fixed_channels = sorted({"in_channels", "out_channels"}.intersection(params))
    if fixed_channels:
        msg = f"model.params task-fixed channel key(s) cannot be overridden: {fixed_channels}."
        raise ConfigError(msg)

    if "loss" in user_config:
        loss = _as_mapping(user_config["loss"], path="loss")
        if "data" in loss:
            data_loss = _as_mapping(loss["data"], path="loss.data")
            _reject_unknown(data_loss, _DATA_LOSS_KEYS, path="loss.data")
        if "physics" in loss:
            physics = _as_mapping(loss["physics"], path="loss.physics")
            _reject_unknown(
                physics,
                frozenset({*_PHYSICS_WEIGHT_NAMES, *_TRANSIENT_PHYSICS_KEYS}),
                path="loss.physics",
            )
            if "derivatives" in physics:
                derivatives = _as_mapping(physics["derivatives"], path="loss.physics.derivatives")
                _reject_unknown(
                    derivatives,
                    frozenset({"kind"}),
                    path="loss.physics.derivatives",
                )
            for weight_name in (*_PHYSICS_WEIGHT_NAMES, *_TRANSIENT_PHYSICS_WEIGHT_NAMES):
                if weight_name not in physics:
                    continue
                weight = _as_mapping(physics[weight_name], path=f"loss.physics.{weight_name}")
                _reject_unknown(
                    weight,
                    frozenset({"target", "warmup"}),
                    path=f"loss.physics.{weight_name}",
                )
                if "warmup" in weight:
                    warmup = _as_mapping(weight["warmup"], path=f"loss.physics.{weight_name}.warmup")
                    _reject_unknown(
                        warmup,
                        frozenset({"kind", "budget_share"}),
                        path=f"loss.physics.{weight_name}.warmup",
                    )

    if "tracking" in user_config:
        tracking = _as_mapping(user_config["tracking"], path="tracking")
        if "wandb" in tracking:
            wandb = _as_mapping(tracking["wandb"], path="tracking.wandb")
            _reject_unknown(
                wandb,
                frozenset(
                    {
                        "mode",
                        "workflow",
                        "study",
                        "monitor",
                    }
                ),
                path="tracking.wandb",
            )
            if "monitor" in wandb:
                monitor = _as_mapping(
                    wandb["monitor"],
                    path="tracking.wandb.monitor",
                )
                _reject_unknown(
                    monitor,
                    frozenset({"enabled", "max_cases"}),
                    path="tracking.wandb.monitor",
                )

    if "evaluation" not in user_config:
        msg = "evaluation.objective is required for every executable request."
        raise ConfigError(msg)
    evaluation = _as_mapping(user_config["evaluation"], path="evaluation")
    if "metrics" in evaluation:
        metrics = evaluation["metrics"]
        if isinstance(metrics, (str, bytes)) or not isinstance(metrics, Sequence):
            msg = "evaluation.metrics must be a list of metric mappings."
            raise ConfigError(msg)
        for index, raw_metric in enumerate(metrics):
            metric = _as_mapping(raw_metric, path=f"evaluation.metrics[{index}]")
            _reject_unknown(
                metric,
                frozenset({"id", "kind", "space", "fields", "reduction"}),
                path=f"evaluation.metrics[{index}]",
            )
    if "objective" not in evaluation:
        msg = "evaluation.objective is required for every executable request."
        raise ConfigError(msg)
    objective = _as_mapping(evaluation["objective"], path="evaluation.objective")
    _reject_unknown(
        objective,
        frozenset({"id"}),
        path="evaluation.objective",
    )
    objective_id = objective.get("id")
    if not isinstance(objective_id, str) or not objective_id:
        msg = "evaluation.objective.id must be a non-empty string."
        raise ConfigError(msg)


def load_yaml(path: Path | str) -> dict[str, Any]:
    """
    Load one YAML experiment mapping under the strict schema.

    Parameters
    ----------
    path : Path or str
        YAML source path.

    Returns
    -------
    dict[str, Any]
        Raw semantic experiment mapping.

    Raises
    ------
    FileNotFoundError
        If `path` does not exist.
    ConfigError
        If the file is no valid YAML, chained from the parser's error, or the YAML root is not a mapping.

    """
    source_path = Path(path)
    if not source_path.exists():
        msg = f"Config file not found: {source_path}"
        raise FileNotFoundError(msg)
    try:
        with source_path.open(encoding="utf-8") as stream:
            payload = yaml.safe_load(stream) or {}
    except yaml.YAMLError as error:
        msg = f"Config file is no valid YAML: {source_path}: {error}"
        raise ConfigError(msg) from error
    if not isinstance(payload, Mapping):
        msg = f"YAML root must be a mapping: {source_path}"
        raise ConfigError(msg)
    return dict(payload)


def save_yaml(config: dict[str, Any], path: Path | str) -> None:
    """
    Save a resolved semantic config mapping.

    Parameters
    ----------
    config : dict[str, Any]
        Fully resolved semantic configuration.
    path : Path or str
        Destination YAML path.

    Notes
    -----
    Serialization is assembled in memory and published through atomic text
    replacement. Callers never observe a partially written config. The file
    lists the user's choices first and the contract-derived blocks last. Every
    semantic digest sorts keys and is unaffected, but the byte digest
    ``config_sha256`` of a new run's file differs from one in the earlier order;
    existing files are never rewritten.

    """
    destination = Path(path)
    stream = StringIO()
    yaml.dump(ordered_sections(config), stream, default_flow_style=False, sort_keys=False)
    common.serialization.atomic_write_text(destination, stream.getvalue())


def ordered_sections(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``config`` with its top-level keys in the canonical written order; no key is dropped or changed."""
    first = [key for key in CANONICAL_EXPERIMENT_SECTION_ORDER if key in config and key not in _LAST_SECTIONS]
    last = [key for key in _LAST_SECTIONS if key in config]
    middle = [key for key in config if key not in first and key not in last]
    return {key: config[key] for key in (*first, *middle, *last)}


def apply_authored_base(mapping: Mapping[str, Any], *, origin: Path | str) -> dict[str, Any]:
    """
    Merge the optional shared task base named by one authored experiment mapping.

    Parameters
    ----------
    mapping : Mapping[str, Any]
        Authored experiment mapping, optionally with a ``base`` key.
    origin : Path or str
        YAML file the mapping was read from; ``base`` is relative to it.

    Returns
    -------
    dict[str, Any]
        Independent mapping without ``base``; authored values override the
        base values through ``deep_merge``.

    Raises
    ------
    ConfigError
        If ``base`` does not name ``base.yaml`` in the authored file's directory
        or an enclosing directory named after the mapping's task, or if that
        base names another base.

    """
    authored = dict(mapping)
    if AUTHORED_BASE_KEY not in authored:
        return authored
    reference = authored.pop(AUTHORED_BASE_KEY)
    source = Path(origin).expanduser().resolve()
    if not isinstance(reference, str) or not reference or Path(reference).is_absolute():
        msg = f"{source}: base must be a relative path to the task's base.yaml."
        raise ConfigError(msg)
    base_path = (source.parent / reference).resolve()
    task = authored.get("task")
    if (
        base_path.name != AUTHORED_BASE_FILENAME
        or base_path.parent not in (source.parent, *source.parent.parents)
        or base_path.parent.name != task
        or not base_path.is_file()
    ):
        msg = f"{source}: base {reference!r} must name base.yaml in the enclosing {task!r} task directory."
        raise ConfigError(msg)
    shared = load_yaml(base_path)
    if AUTHORED_BASE_KEY in shared:
        msg = f"{base_path}: a task base cannot name another base."
        raise ConfigError(msg)
    return deep_merge(shared, authored)


def load_authored_config(path: Path | str) -> dict[str, Any]:
    """Load one authored experiment YAML with its optional shared task base merged."""
    return apply_authored_base(load_yaml(path), origin=path)


def deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """
    Recursively merge mappings while replacing scalar and list leaves.

    Parameters
    ----------
    base : dict[str, Any]
        Base mapping copied before merge.
    override : Mapping[str, Any]
        Values that override matching base paths.

    Returns
    -------
    dict[str, Any]
        Independent merged mapping.

    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _validated_data_loss(loss: Mapping[str, Any], *, task: domain.tasks.spec.TaskSpec) -> dict[str, Any]:
    """
    Return the canonical data-loss mapping of either task: exactly ``kind`` and ``weight``.

    Any other key is rejected, and ``kind`` must be a task-admitted state loss.
    """
    data_loss = _as_mapping(loss["data"], path="loss.data")
    if set(data_loss) != _DATA_LOSS_KEYS:
        msg = f"loss.data must state exactly {sorted(_DATA_LOSS_KEYS)}, got {sorted(data_loss)}."
        raise ConfigError(msg)
    kind = data_loss["kind"]
    if kind not in task.data_losses:
        msg = f"loss.data.kind {kind!r} is not allowed by task {task.id!r}: {list(task.data_losses)}."
        raise ConfigError(msg)
    loss_factory.resolve_data_loss_kind(kind)
    return {"kind": kind, "weight": _non_negative_number(data_loss["weight"], path="loss.data.weight")}


def _validate_loss(config: dict[str, Any], *, task: domain.tasks.spec.TaskSpec) -> None:
    """
    Resolve loss semantics against the registered task contract in place.

    The helper validates the data loss, the derivative kind, crop
    size, and the three physics-term linear warmup schedules. Canonical numeric values are written back into ``config`` only
    after their path-qualified constraints have been checked.
    """
    loss = _exact_mapping(config["loss"], _SECTION_KEYS["loss"], path="loss")
    data_loss = _validated_data_loss(loss, task=task)

    physics = _exact_mapping(loss["physics"], frozenset({"enabled", "derivatives", "interior_crop", *_PHYSICS_WEIGHT_NAMES}), path="loss.physics")
    if not isinstance(physics["enabled"], bool):
        msg = "loss.physics.enabled must be a boolean."
        raise ConfigError(msg)
    selected_physics = domain.tasks.registry.resolve_physics(task.physics.kind)
    if selected_physics != task.physics:
        msg = f"Task {task.id!r} physics registry entry does not match its task contract."
        raise ConfigError(msg)
    _validate_physics_schedules(physics, _PHYSICS_WEIGHT_NAMES)

    loss["data"] = data_loss
    loss["physics"] = physics
    config["loss"] = loss


def _validate_physics_schedules(physics: dict[str, Any], weight_names: Sequence[str]) -> None:
    """Validate, in place, the derivative kind, the interior crop and the linear warm-up schedule of every named weight, each node exactly."""
    derivatives = _exact_mapping(physics["derivatives"], frozenset({"kind"}), path="loss.physics.derivatives")
    try:
        domain.physics.contracts.validate_derivative_kind(str(derivatives["kind"]))
    except ValueError as error:
        msg = f"loss.physics.derivatives: {error}"
        raise ConfigError(msg) from error
    physics["interior_crop"] = _non_negative_integer(physics["interior_crop"], path="loss.physics.interior_crop")
    for weight_name in weight_names:
        weight_config = _exact_mapping(physics[weight_name], frozenset({"target", "warmup"}), path=f"loss.physics.{weight_name}")
        weight_config["target"] = _non_negative_number(weight_config["target"], path=f"loss.physics.{weight_name}.target")
        warmup = _exact_mapping(weight_config["warmup"], frozenset({"kind", "budget_share"}), path=f"loss.physics.{weight_name}.warmup")
        if warmup["kind"] != "linear":
            msg = f"Unknown warmup identifier {warmup['kind']!r} at loss.physics.{weight_name}.warmup.kind. Expected 'linear'."
            raise ConfigError(msg)
        share_path = f"loss.physics.{weight_name}.warmup.budget_share"
        warmup["budget_share"] = _non_negative_number(warmup["budget_share"], path=share_path)
        if warmup["budget_share"] > 1:
            msg = f"{share_path} is a share of the stage budget from 0 to 1, got {warmup['budget_share']!r}."
            raise ConfigError(msg)
        weight_config["warmup"] = warmup
        physics[weight_name] = weight_config


def _metric_fields(
    metric: dict[str, Any],
    *,
    task: domain.tasks.spec.TaskSpec,
    path: str,
) -> tuple[str, ...]:
    """
    Validate and canonicalize one metric's output-field selection.

    ``all`` expands in exact TaskSpec output order. Empty, duplicate, or unknown
    fields raise ``ConfigError`` at ``path``.
    """
    available_fields = task.metric_names if task.id == "transient_drying" else task.output_names
    raw_fields = metric.get("fields", "all")
    if raw_fields == "all":
        fields = available_fields
        metric["fields"] = list(fields)
        return fields
    if isinstance(raw_fields, (str, bytes)) or not isinstance(raw_fields, Sequence):
        msg = f"{path}.fields must be 'all' or a non-empty list of output fields."
        raise ConfigError(msg)
    fields = tuple(str(field) for field in raw_fields)
    if not fields:
        msg = f"{path}.fields must not be empty."
        raise ConfigError(msg)
    if len(fields) != len(set(fields)):
        msg = f"{path}.fields contains duplicates: {list(fields)}."
        raise ConfigError(msg)
    unknown = [field for field in fields if field not in available_fields]
    if unknown:
        msg = f"{path}.fields references unknown task metric field(s): {unknown}. Available fields: {list(available_fields)}."
        raise ConfigError(msg)
    metric["fields"] = list(fields)
    return fields


def _validate_resolved_metric_keys(config: Mapping[str, Any]) -> None:
    """
    Require every resolved metric to use the exact six-field canonical schema.

    This fail-closed pass prevents unresolved shorthand or omitted direction from
    entering saved configs before metric/objective revalidation.
    """
    evaluation = _as_mapping(config.get("evaluation"), path="evaluation")
    metrics = evaluation.get("metrics")
    if not isinstance(metrics, list):
        return
    expected_keys = {"id", "kind", "space", "fields", "reduction", "direction"}
    for index, raw_metric in enumerate(metrics):
        path = f"evaluation.metrics[{index}]"
        metric = _as_mapping(raw_metric, path=path)
        if set(metric) != expected_keys:
            msg = f"Resolved {path} must contain exactly {sorted(expected_keys)}, got {sorted(metric)}."
            raise ConfigError(msg)


def _validate_evaluation(config: dict[str, Any], *, task: domain.tasks.spec.TaskSpec) -> None:
    """
    Resolve metric declarations and materialize one complete objective in place.

    Each metric is bound to an exact tensor space, ordered field set, reduction,
    direction, and unit-compatible task contract. The selected objective becomes
    a full copy of exactly one declared metric. Partial or contradictory resolved
    objective mappings fail closed.
    """
    evaluation = _as_mapping(config["evaluation"], path="evaluation")
    raw_metrics = evaluation["metrics"]
    if not isinstance(raw_metrics, list) or not raw_metrics:
        msg = "evaluation.metrics must be a non-empty list."
        raise ConfigError(msg)

    metrics: list[dict[str, Any]] = []
    metric_by_id: dict[str, dict[str, Any]] = {}
    for index, raw_metric in enumerate(raw_metrics):
        path = f"evaluation.metrics[{index}]"
        metric = _as_mapping(raw_metric, path=path)
        metric_id = metric.get("id")
        if not isinstance(metric_id, str) or not metric_id or len(metric_id) > _MAX_METRIC_ID_LENGTH:
            msg = f"{path}.id must be a non-empty string of at most {_MAX_METRIC_ID_LENGTH} characters, got {metric_id!r}."
            raise ConfigError(msg)
        if metric_id in metric_by_id:
            msg = f"Duplicate evaluation metric id {metric_id!r} at {path}."
            raise ConfigError(msg)
        kind = str(metric.get("kind"))
        space = str(metric.get("space"))
        reduction = str(metric.get("reduction"))
        try:
            metric_kind = metric_registry.validate_metric_semantics(
                kind,
                space=space,
                reduction=reduction,
            )
        except ValueError as error:
            msg = f"{path}: {error}"
            raise ConfigError(msg) from error
        fields = _metric_fields(metric, task=task, path=path)
        try:
            metric_registry.resolve_metric_groups(task, kind=kind, fields=fields, metric_id=metric_id)
        except ValueError as error:
            msg = f"{path}: {error}"
            raise ConfigError(msg) from error
        requested_direction = metric.get("direction", metric_kind.direction)
        if requested_direction != metric_kind.direction:
            msg = f"{path}.direction {requested_direction!r} contradicts metric {kind!r} direction {metric_kind.direction!r}."
            raise ConfigError(msg)
        metric["direction"] = metric_kind.direction
        metrics.append(metric)
        metric_by_id[metric_id] = metric

    selection = _as_mapping(evaluation["objective"], path="evaluation.objective")
    objective_id = selection.get("id")
    if not isinstance(objective_id, str) or not objective_id:
        msg = "evaluation.objective.id must be a non-empty metric identifier."
        raise ConfigError(msg)
    if objective_id not in metric_by_id:
        msg = f"evaluation.objective.id {objective_id!r} is not a declared metric id. Available ids: {sorted(metric_by_id)}."
        raise ConfigError(msg)

    selected = metric_by_id[objective_id]
    objective = {
        "id": selected["id"],
        "kind": selected["kind"],
        "space": selected["space"],
        "fields": copy.deepcopy(selected["fields"]),
        "reduction": selected["reduction"],
        "direction": selected["direction"],
    }
    selection_keys = set(selection)
    if selection_keys != {"id"} and selection != objective:
        msg = f"Resolved evaluation.objective must exactly equal its selected metric definition. Expected {objective!r}, received {selection!r}."
        raise ConfigError(msg)

    evaluation["metrics"] = metrics
    evaluation["objective"] = objective
    config["evaluation"] = evaluation


def get_resolved_objective(config: Mapping[str, Any]) -> dict[str, Any]:
    """
    Return the complete canonical objective from a resolved experiment config.

    Parameters
    ----------
    config : Mapping[str, Any]
        Candidate resolved config containing ``evaluation.objective`` and the
        corresponding metric declaration.

    Returns
    -------
    dict[str, Any]
        Isolated id, kind, space, ordered fields, reduction, and direction.

    Raises
    ------
    ConfigError
        If the objective is partial, unsupported, or inconsistent with metrics.

    """
    evaluation = _as_mapping(config.get("evaluation"), path="evaluation")
    objective = _as_mapping(evaluation.get("objective"), path="evaluation.objective")
    expected_keys = {"id", "kind", "space", "fields", "reduction", "direction"}
    if set(objective) != expected_keys:
        msg = f"Resolved evaluation.objective must contain exactly {sorted(expected_keys)}, got {sorted(objective)}."
        raise ConfigError(msg)
    for key in ("id", "kind", "space", "reduction"):
        if not isinstance(objective[key], str) or not objective[key]:
            msg = f"Resolved evaluation.objective.{key} must be a non-empty string."
            raise ConfigError(msg)
    fields = objective["fields"]
    if not isinstance(fields, list) or not fields or not all(isinstance(field, str) and field for field in fields):
        msg = "Resolved evaluation.objective.fields must be a non-empty exact field list."
        raise ConfigError(msg)
    if len(fields) != len(set(fields)):
        msg = f"Resolved evaluation.objective.fields contains duplicates: {fields!r}."
        raise ConfigError(msg)
    if objective["direction"] not in {"minimize", "maximize"}:
        msg = "Resolved evaluation.objective.direction must be 'minimize' or 'maximize'."
        raise ConfigError(msg)

    metrics = evaluation.get("metrics")
    if not isinstance(metrics, list):
        msg = "Resolved evaluation.metrics must be a list."
        raise ConfigError(msg)
    selected = [metric for metric in metrics if isinstance(metric, Mapping) and metric.get("id") == objective["id"]]
    if len(selected) != 1:
        msg = f"Resolved objective id {objective['id']!r} must select exactly one evaluation metric."
        raise ConfigError(msg)
    selected_objective = {key: copy.deepcopy(selected[0].get(key)) for key in expected_keys}
    if selected_objective != objective:
        msg = "Resolved evaluation.objective does not exactly match its evaluation metric definition."
        raise ConfigError(msg)
    return copy.deepcopy(objective)


def _configured_dataset_list(data: Mapping[str, Any], *, path: str, key: str, allow_empty: bool = False) -> tuple[str, ...]:
    """Return distinct configured Dataset IDs for one task-owned selection key."""
    value = data.get(key)
    if not isinstance(value, list) or (not value and not allow_empty):
        msg = f"{path}.{key} must contain one or more logical dataset ids."
        raise ConfigError(msg)
    try:
        dataset_ids = tuple(common.paths.validate_logical_name(dataset_id, label=f"{path}.{key}[{index}]") for index, dataset_id in enumerate(value))
    except ValueError as error:
        raise ConfigError(str(error)) from error
    if len(dataset_ids) != len(set(dataset_ids)):
        msg = f"{path}.{key} must not contain duplicates."
        raise ConfigError(msg)
    return dataset_ids


def _resolve_dataset_selections(config: dict[str, Any], *, authored_data: Mapping[str, Any]) -> None:
    """Bind exact Dataset IDs and explicit Evaluation assignments before training."""
    data = _as_mapping(config["data"], path="data")
    try:
        data["train_dataset"] = common.paths.validate_logical_name(authored_data["train_dataset"], label="data.train_dataset")
    except ValueError as error:
        raise ConfigError(str(error)) from error
    key = "material_ood_datasets"
    data[key] = list(_configured_dataset_list(authored_data, path="data", key=key, allow_empty=True))
    config["data"] = data


def resolved_model_variant(config: Mapping[str, Any]) -> str:
    """Return the shared architecture label, separately from physics and stage."""
    return learning.models.naming.architecture_label(config)


def derive_wandb_organization(config: Mapping[str, Any]) -> dict[str, Any]:
    """Derive the canonical project, entity, and minimal base tags."""
    tracking = _as_mapping(config.get("tracking"), path="tracking")
    wandb = _as_mapping(tracking.get("wandb"), path="tracking.wandb")
    workflow = wandb.get("workflow")
    if workflow not in config_defaults.WANDB_WORKFLOWS:
        msg = f"tracking.wandb.workflow must be one of {list(config_defaults.WANDB_WORKFLOWS)}, got {workflow!r}."
        raise ConfigError(msg)

    task = common.paths.validate_logical_name(config.get("task"), label="task")
    variant = config_naming.model_family(config)
    if workflow == "train":
        tags = [variant]
    elif workflow == "optuna_trial":
        tags = [variant, "optuna"]
    else:
        tags = []

    if len(tags) > config_defaults.WANDB_MAX_TAGS or len(tags) != len(set(tags)):
        msg = f"Derived W&B tags must be unique and contain at most {config_defaults.WANDB_MAX_TAGS} values."
        raise ConfigError(msg)
    return {
        "project": config_defaults.WANDB_TASK_PROJECTS[task],
        "entity": config_defaults.WANDB_ENTITY,
        "tags": tags,
    }


def _validate_tracking(config: dict[str, Any], *, require_derived: bool) -> None:
    """Validate one central W&B mode and canonical derived organization."""
    tracking = _as_mapping(config["tracking"], path="tracking")
    _reject_unknown(tracking, frozenset({"wandb"}), path="tracking")
    wandb = _as_mapping(tracking.get("wandb"), path="tracking.wandb")
    _reject_unknown(
        wandb,
        frozenset(
            {
                "mode",
                "workflow",
                "project",
                "entity",
                "tags",
                "monitor",
            }
        ),
        path="tracking.wandb",
    )

    mode = wandb.get("mode")
    if mode not in {"online", "offline", "disabled"}:
        msg = "tracking.wandb.mode must be 'online', 'offline', or 'disabled'."
        raise ConfigError(msg)

    monitor = _as_mapping(wandb.get("monitor"), path="tracking.wandb.monitor")
    _reject_unknown(monitor, frozenset({"enabled", "max_cases"}), path="tracking.wandb.monitor")
    if type(monitor.get("enabled")) is not bool:
        msg = "tracking.wandb.monitor.enabled must be boolean."
        raise ConfigError(msg)
    if monitor["enabled"] and config["task"] == "transient_drying":
        msg = "tracking.wandb.monitor.enabled must be false for task 'transient_drying': the physics monitor evaluates the steady physics only."
        raise ConfigError(msg)
    value = monitor.get("max_cases")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        msg = "tracking.wandb.monitor.max_cases must be a positive integer."
        raise ConfigError(msg)

    expected = derive_wandb_organization({**config, "tracking": {"wandb": wandb}})
    if require_derived:
        differences = sorted(key for key, value in expected.items() if wandb.get(key) != value)
        if differences:
            msg = f"Resolved W&B organization is noncanonical at key(s): {differences}."
            raise ConfigError(msg)
    else:
        wandb.update(expected)
    wandb["monitor"] = monitor
    tracking["wandb"] = wandb
    config["tracking"] = tracking


def _validate_current_run_identity_schema(run: Mapping[str, Any]) -> None:
    """Validate the persisted run identity evidence."""
    if type(run.get("seed")) is not int or run["seed"] < 0:
        msg = "run.seed must be a non-negative integer."
        raise ConfigError(msg)
    if type(run.get("deterministic")) is not bool:
        msg = "run.deterministic must be boolean."
        raise ConfigError(msg)


def _validate_train_subset(data: Mapping[str, Any]) -> None:
    """Require ``data.train_subset``: null (every Train case) or a power of two N (the first N Train cases per ID material)."""
    if "train_subset" not in data:
        msg = "data.train_subset is required (null or a power of two); the task's base config owns it."
        raise ConfigError(msg)
    subset = data["train_subset"]
    if subset is not None and (isinstance(subset, bool) or not isinstance(subset, int) or subset < 1 or subset & (subset - 1)):
        msg = f"data.train_subset must be null or a power of two >= 1 (1, 2, 4, ...), got {subset!r}."
        raise ConfigError(msg)


def _validate_data_section(data: dict[str, Any], *, transient: bool) -> None:
    """Validate the data section both tasks share, the grid stride of training, scaling fit and selection included.

    A transient section also holds ``time_steps_h``, which :func:`_validate_transient_extensions` resolves.
    """
    batch_size = data.get("evaluation_batch_size")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        msg = "data.evaluation_batch_size must be a positive integer."
        raise ConfigError(msg)
    num_workers = data.get("num_workers")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        msg = "data.num_workers must be an integer >= 0."
        raise ConfigError(msg)
    if type(data.get("pin_memory")) is not bool or type(data.get("persistent_workers")) is not bool:
        msg = "data.pin_memory and data.persistent_workers must be boolean."
        raise ConfigError(msg)
    if num_workers == 0 and data["persistent_workers"]:
        msg = "data.persistent_workers requires data.num_workers > 0."
        raise ConfigError(msg)
    try:
        common.paths.validate_logical_name(data.get("train_dataset"), label="data.train_dataset")
    except ValueError as error:
        raise ConfigError(str(error)) from error
    _configured_dataset_list(data, path="data", key="material_ood_datasets", allow_empty=True)
    _validate_train_subset(data)
    if type(data.get("mirror")) is not bool:
        msg = f"data.mirror must be boolean, got {data.get('mirror')!r}; the task's base config owns it."
        raise ConfigError(msg)
    if "spatial_stride" not in data:
        msg = "data.spatial_stride is required; the task's base config owns it (1 trains on the full grid)."
        raise ConfigError(msg)
    try:
        data["spatial_stride"] = datasets.contracts.grid.validate_spatial_stride(data["spatial_stride"])
    except (TypeError, ValueError) as error:
        msg = f"data.spatial_stride: {error}"
        raise ConfigError(msg) from error
    expected = _TRANSIENT_DATA_KEYS if transient else _DATA_KEYS
    if set(data) != expected:
        msg = f"Data keys must be exactly {sorted(expected)}; membership comes from the Dataset partition."
        raise ConfigError(msg)


def _validate_scheduler(scheduler: Mapping[str, Any]) -> None:
    """Admit the cosine without parameters, or the plateau comparison variant with its factor and patience."""
    kind = scheduler.get("kind")
    if not isinstance(kind, str) or kind not in _SCHEDULER_KEYS_BY_KIND:
        msg = f"Unknown scheduler kind {kind!r}. Available: {sorted(_SCHEDULER_KEYS_BY_KIND)}, or scheduler: null for a constant rate."
        raise ConfigError(msg)
    expected = _SCHEDULER_KEYS_BY_KIND[kind]
    if set(scheduler) != expected:
        msg = f"scheduler kind {kind!r} takes exactly {sorted(expected)}, got {sorted(scheduler)}."
        raise ConfigError(msg)
    if kind == "reduce_on_plateau":
        factor, patience = scheduler["factor"], scheduler["patience"]
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 0 < factor < 1:
            msg = f"scheduler.factor must lie in (0, 1), got {factor!r}."
            raise ConfigError(msg)
        _non_negative_integer(patience, path="scheduler.patience")


def _validate_runtime_sections(config: dict[str, Any], *, require_derived_tracking: bool) -> None:
    """
    Validate all generic runtime sections after semantic resolution.

    This final pass checks optimizer/scheduler identifiers, required scheduler
    keys, positive duration, logical dataset names, optional tracking policy, and
    the exact requested device vocabulary. It validates policy only: concrete
    device resolution remains a top-level execution-service responsibility.
    """
    optimizer = _as_mapping(config["optimizer"], path="optimizer")
    if optimizer["kind"] != "adamw":
        msg = f"Unknown optimizer identifier {optimizer['kind']!r}. Available optimizers: adamw."
        raise ConfigError(msg)
    if "lr" not in optimizer:
        msg = "optimizer.lr is required."
        raise ConfigError(msg)
    betas = optimizer["betas"]
    if isinstance(betas, (str, bytes)) or not isinstance(betas, Sequence) or len(betas) != _ADAM_BETA_COUNT:
        msg = f"optimizer.betas must contain exactly two values, got {betas!r}."
        raise ConfigError(msg)

    scheduler = config.get("scheduler")
    if scheduler is not None:
        _validate_scheduler(_as_mapping(scheduler, path="scheduler"))

    training = _as_mapping(config["training"], path="training")
    missing_training = [key for key in _REQUIRED_TRAINING_KEYS if key not in training]
    if missing_training:
        msg = f"training must state {', '.join(f'training.{key}' for key in missing_training)}; the task's base config owns these values."
        raise ConfigError(msg)
    # Steady and A0 state a budget in epochs of the full Train set; a matched B or A1 trains supervised transitions and states none.
    continuation = config["task"] == "transient_drying" and training.get("comparison_arm") in {"b", "a1"}
    if continuation:
        if "budget_epochs" in training:
            msg = "training.budget_epochs does not apply to a matched B or A1; it trains supervised transitions."
            raise ConfigError(msg)
    else:
        duration = training.get("budget_epochs")
        if isinstance(duration, bool) or not isinstance(duration, int) or duration <= 0:
            msg = f"training.budget_epochs must be a positive integer, got {duration!r}."
            raise ConfigError(msg)
    for key in ("units_per_update", "memory_batch"):
        value = training[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            msg = f"training.{key} must be a positive integer, got {value!r}."
            raise ConfigError(msg)
    decay = training["weight_average"]
    if decay is not None and not 0 < _real_number(decay) < 1:
        msg = f"training.weight_average must be null or a decay in (0, 1), got {decay!r}."
        raise ConfigError(msg)
    _validate_data_section(_as_mapping(config["data"], path="data"), transient=config["task"] == "transient_drying")

    _validate_tracking(config, require_derived=require_derived_tracking)

    run = _as_mapping(config["run"], path="run")
    _validate_current_run_identity_schema(run)
    try:
        run["device"] = learning.device_policy.validate_device_policy(
            run.get("device"),
            path="run.device",
        )
    except ValueError as error:
        raise ConfigError(str(error)) from error
    # The composed run name is a label (W&B display name, records), never one path component; the revision is part of one.
    for key, validate in (("name", common.paths.validate_logical_label), ("revision", common.paths.validate_logical_name)):
        value = run.get(key)
        if value is None:
            continue
        try:
            validate(value, label=f"run.{key}")
        except ValueError as error:
            raise ConfigError(str(error)) from error


# One refusal for the matched-only training flags, whichever workflow or plan received them.
MATCHED_TRAINING_FLAGS_MESSAGE = "--rollout-length-h and --lr-scale require a transient matched_a1_b plan."
_EXACT_DATASET_DIGEST_TOKEN = re.compile(r"[0-9a-f]{16,64}\Z")


def layout_run_terms(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the budget, units per update and schedule that name a run's seed group (``run.layout``).

    The budget is the epochs of the full Train set of a steady run, an Optuna trial and
    A0; every stage of a transient seed group (A0, B and A1) carries A0's, because B and
    A1 start from that A0 and B's budget is K x N transitions with A0's K. The schedule
    is the scheduler kind, ``constant`` without one. A run never changes these terms, so
    another value is another run.
    """
    training = config["training"]
    schedule = training.get("stage_schedule")
    matched = isinstance(schedule, Mapping) and schedule.get("mode") == "matched_a1_b"
    scheduler = config.get("scheduler")
    return {
        "budget_epochs": schedule["a0_budget_epochs"] if matched else training["budget_epochs"],
        "units_per_update": training["units_per_update"],
        "schedule": common.names.text_token("constant" if scheduler is None else scheduler["kind"]),
    }


def allocation_digest(config: Mapping[str, Any], *, stage: str | None = None) -> str:
    """Identify one experiment independently of labels and paths.

    Equal digests mean the same experiment: a later start may only continue the
    run that owns it after an interruption. The digest binds the budget, k and
    the schedule, so another budget is another experiment. The first 16
    characters are the layout's ``a0_id`` of single runs and A0. An A0 excludes
    the branch-planning metadata of the B/A1 pairs that may follow it; B and A1
    include the ``a0_id`` they start from.

    Parameters
    ----------
    config : Mapping[str, Any]
        Resolved configuration.
    stage : str | None, optional
        Layout stage; defaults to ``config["run"]["layout"]["stage"]``.

    Returns
    -------
    str
        Lowercase SHA-256 digest of the scientific identity payload.

    """
    stage = config["run"]["layout"]["stage"] if stage is None else stage
    payload = learning.training.checkpoint.effective_config_identity_payload(config)
    if stage == "a0":
        training = payload["training"]
        training.pop("stage_schedule", None)
        training.pop("teacher_handoff", None)
        training.pop("matched_a1_b", None)
    return common.serialization.canonical_json_sha256(payload)


def layout_dataset(config: Mapping[str, Any]) -> str:
    """Return the run layout's Dataset directory: ``data.train_dataset``, plus ``__train-<N>`` for a ``data.train_subset`` N."""
    data = config["data"]
    subset = data["train_subset"]
    return str(data["train_dataset"]) if subset is None else f"{data['train_dataset']}__train-{subset}"


def _derive_layout(
    config: Mapping[str, Any],
    source: config_naming.ConfigSource,
    *,
    a0_id: str | None,
    branch_id: str | None,
    stage: str | None,
    pair: str | None,
    trial: str | None,
) -> dict[str, Any]:
    """Derive the complete layout and run name as a pure function of config, source and revision."""
    resolved = copy.deepcopy(dict(config))
    run = resolved["run"]
    stage = "single" if stage is None else stage
    if source.family == common.paths.OPTUNA_FAMILY and trial is None:
        # The study's base config is a template; every sampled trial re-finalizes with its own leaf.
        trial = config_naming.trial_leaf(0, resolved, {})
    run["layout"] = {
        "task": resolved["task"],
        "dataset": layout_dataset(resolved),
        "family": source.family,
        "config_name": source.name,
        "model_label": config_naming.model_label(resolved),
        "seed": run["seed"],
        "revision": run.get("revision"),
        **layout_run_terms(resolved),
        "stage": stage,
        "pair": pair,
        "trial": trial,
        "a0_id": a0_id,
        "branch_id": branch_id,
    }
    if a0_id is None:
        run["layout"]["a0_id"] = allocation_digest(resolved)[:16]
    run["name"] = config_naming.run_name(run["layout"])
    try:
        # The composed name is a label; the seed group is the one path component composed here, bounded at load like the others.
        common.paths.validate_logical_label(run["name"], label="run.name")
        if trial is None:
            common.paths.validate_logical_name(common.paths.seed_group_name(run["layout"]), label="run.layout seed group")
    except ValueError as error:
        raise ConfigError(str(error)) from error
    return resolved


def finalize_run_layout(
    config: Mapping[str, Any],
    *,
    a0_id: str | None = None,
    branch_id: str | None = None,
    stage: str | None = None,
    pair: str | None = None,
    trial: str | None = None,
) -> dict[str, Any]:
    """Re-derive a resolved config's layout and run name, keeping its config source.

    Parameters
    ----------
    config : Mapping[str, Any]
        Resolved config whose ``run.layout`` already names its source (task, family
        and config name), as produced by :func:`resolve_config`.
    a0_id, branch_id : str | None, optional
        Exact A0 and branch identities. ``a0_id`` defaults to the allocation digest.
    stage : str | None, optional
        ``single`` (default), ``a0``, ``b`` or ``a1``.
    pair : str | None, optional
        Pair key shared by a matched plan's B and A1 stages.
    trial : str | None, optional
        Optuna trial leaf; an Optuna-family config defaults to the study template leaf.

    Returns
    -------
    dict[str, Any]
        Independent copy with the re-derived ``run.layout`` and ``run.name``.

    """
    layout = _as_mapping(_as_mapping(config.get("run"), path="run").get("layout"), path="run.layout")
    try:
        source = config_naming.ConfigSource(layout["task"], layout["family"], layout["config_name"])
    except KeyError as error:
        msg = "run.layout must name its config source (task, family, config_name) before it is re-derived."
        raise ConfigError(msg) from error
    return _derive_layout(config, source, a0_id=a0_id, branch_id=branch_id, stage=stage, pair=pair, trial=trial)


def _validate_run_layout(config: Mapping[str, Any], *, verify_identity: bool) -> dict[str, Any]:
    """Share lexical validation while reserving live identity checks for execution."""
    run = _as_mapping(config.get("run"), path="run")
    layout = dict(_as_mapping(run.get("layout"), path="run.layout"))
    try:
        common.paths.resolve_config_run_dir(config)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    if (
        layout["task"] != config["task"]
        or layout["dataset"] != layout_dataset(config)
        or layout["seed"] != run["seed"]
        or layout["revision"] != run.get("revision")
        or any(layout[key] != value for key, value in layout_run_terms(config).items())
    ):
        msg = "Run layout task, dataset, seed, revision, epoch budget, units per update and schedule must match its saved configuration."
        raise ConfigError(msg)
    if verify_identity:
        if layout["model_label"] != config_naming.model_label(config):
            msg = "Model label contradicts the resolved model and physics-loss settings."
            raise ConfigError(msg)
        if layout["stage"] in {"single", "a0"}:
            expected = allocation_digest(config)[:16]
            if layout["a0_id"] != expected:
                msg = "Initial run layout identity does not match its scientific dependencies."
                raise ConfigError(msg)
    return layout


def _raise_config_error(message: str) -> NoReturn:
    """Raise one path-owned configuration violation from a constructed message."""
    raise ConfigError(message)


def _validate_transient_loss(config: dict[str, Any], *, task: domain.tasks.spec.TaskSpec) -> None:
    """Validate the transient loss: the shared data-loss mapping and either exactly disabled physics or a complete physics block."""
    loss = _exact_mapping(config["loss"], _SECTION_KEYS["loss"], path="loss")
    data = _validated_data_loss(loss, task=task)
    physics = _as_mapping(loss["physics"], path="loss.physics")
    # 0 equals False, but the loss factory tests identity, so only a boolean may select disabled or enabled physics.
    if type(physics.get("enabled")) is not bool:
        _raise_config_error(f"loss.physics.enabled must be a boolean, got {physics.get('enabled')!r}.")
    if physics.get("enabled") is not True:
        if physics != {"enabled": False}:
            _raise_config_error("Transient physics must be exactly {enabled: false} or enabled with every physics setting.")
    else:
        missing = sorted(_TRANSIENT_PHYSICS_KEYS.difference(physics))
        if missing:
            _raise_config_error(f"Enabled transient physics must state every setting; missing loss.physics keys: {missing}.")
        _reject_unknown(physics, _TRANSIENT_PHYSICS_KEYS, path="loss.physics")
        _validate_physics_schedules(physics, _TRANSIENT_PHYSICS_WEIGHT_NAMES)
        schemes = list(loss_factory.TRANSIENT_TIME_SCHEMES)
        if physics["time_scheme"] not in schemes:
            _raise_config_error(f"loss.physics.time_scheme must be one of {schemes}, got {physics['time_scheme']!r}.")
        if type(physics["chi"]) is not int or physics["chi"] not in {0, 1}:
            _raise_config_error(f"loss.physics.chi must be the integer 0 or 1, got {physics['chi']!r}.")
        physics["start_h"] = _non_negative_number(physics["start_h"], path="loss.physics.start_h")
    config["loss"] = {"data": data, "physics": physics}


def resolve_transient_stage_schedule(schedule: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve canonical transient epoch-allocation evidence."""
    raw = _as_mapping(schedule, path="training.stage_schedule")
    mode = raw.get("mode")
    if mode == "matched_a1_b":
        if set(raw) != {"mode", "budget_unit", "a0_budget_epochs"} or raw.get("budget_unit") != "supervised_transitions":
            _raise_config_error("matched_a1_b stage_schedule must be exactly {mode, budget_unit: supervised_transitions, a0_budget_epochs}.")
        if type(raw["a0_budget_epochs"]) is not int or raw["a0_budget_epochs"] < 1:
            _raise_config_error("matched_a1_b a0_budget_epochs must be a positive integer.")
        return dict(raw)
    if mode != "stage_a_only" or set(raw) != {"mode", "budget_unit", "budget_epochs"} or raw.get("budget_unit") != "units":
        _raise_config_error("training.stage_schedule must be matched_a1_b or exactly {mode: stage_a_only, budget_unit: units, budget_epochs}.")
    total = raw.get("budget_epochs")
    if type(total) is not int or total < 1:
        _raise_config_error("training.stage_schedule.budget_epochs must be a positive integer.")
    return dict(raw)


def _resolve_temporal_config(value: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the exact temporal branch of a transient experiment: both explicit Dataset sampling and Learning conditioning choices."""
    required = {"sampling", "temporal_conditioning"}
    if set(value) != required:
        message = f"Transient temporal configuration keys must be exactly {sorted(required)}."
        raise ValueError(message)
    return {
        "sampling": datasets.contracts.transient.TransientSamplingSpec.from_mapping(value["sampling"]).as_dict(),
        "temporal_conditioning": learning.temporal.TemporalConditioningSpec.from_mapping(value["temporal_conditioning"]).as_dict(),
    }


def _resolve_time_steps(value: object) -> list[float]:
    """Return ``data.time_steps_h`` canonical: distinct positive finite model steps in hours, ascending."""
    if not isinstance(value, list) or not value or not all(is_positive_finite(item) for item in value):
        _raise_config_error(f"data.time_steps_h must be a non-empty list of positive finite model steps in hours, got {value!r}.")
    steps = sorted(float(item) for item in value)
    if any(later - earlier <= domain.time_axis.TIME_TOLERANCE_H for earlier, later in pairwise(steps)):
        _raise_config_error(f"data.time_steps_h must not repeat a model step, got {value!r}.")
    return steps


def _require_whole_calls(sampling: Mapping[str, Any], *, steps: Sequence[float]) -> None:
    """Require every ``temporal.sampling`` duration to be a whole number of calls of every model step."""
    spec = datasets.contracts.transient.TransientSamplingSpec.from_mapping(sampling)
    for step in steps:
        try:
            spec.counts(step)
        except ValueError as error:
            message = f"temporal.sampling at the model step {step} h: {error}"
            raise ConfigError(message) from error


def _resolve_curriculum(value: object, *, rollout_length_h: float, steps: Sequence[float]) -> dict[str, Any]:
    """Return a Stage-B curriculum in canonical hours; its horizons fit the rollout window and are whole calls of every step."""
    curriculum = _exact_mapping(value, frozenset({"lengths_h", "milestone_fractions"}), path="training.curriculum")
    lengths, fractions = curriculum["lengths_h"], curriculum["milestone_fractions"]
    if (
        not isinstance(lengths, list)
        or not isinstance(fractions, list)
        or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in (*lengths, *fractions))
    ):
        _raise_config_error("training.curriculum.lengths_h and milestone_fractions must be lists of numbers.")
    try:
        resolved = RolloutCurriculum(lengths_h=tuple(lengths), milestone_fractions=tuple(float(item) for item in fractions))
        for step in steps:
            resolved.calls(step)
    except (TypeError, ValueError) as error:
        message = f"training.curriculum: {error}"
        raise ConfigError(message) from error
    if resolved.lengths_h[-1] > rollout_length_h + domain.time_axis.TIME_TOLERANCE_H:
        _raise_config_error("training.curriculum.lengths_h must fit temporal.sampling.rollout_length_h.")
    return resolved.as_dict()


def _validate_transient_extensions(config: dict[str, Any], *, authored: Mapping[str, Any] | None = None) -> None:
    """Resolve strict transient-only model steps, temporal, loader, and curriculum semantics.

    Every configured duration (``temporal.sampling`` and ``training.curriculum``) is in hours and must be a whole
    number of model calls at every step of ``data.time_steps_h``, which is canonicalized ascending here.
    """
    if authored is not None and "temporal" not in authored:
        _raise_config_error("Transient config requires top-level 'temporal'.")
    data = _as_mapping(config.get("data"), path="data")
    steps = _resolve_time_steps(data.get("time_steps_h"))
    config["data"] = {**data, "time_steps_h": steps}
    try:
        temporal = _resolve_temporal_config(_as_mapping(config["temporal"], path="temporal"))
        tensorizer = TransientTensorizerSpec.from_mapping(
            {"model_inputs": config["model_inputs"], "temporal_conditioning": temporal["temporal_conditioning"]}
        )
    except (TypeError, ValueError) as error:
        msg = f"temporal/model_inputs: {error}"
        raise ConfigError(msg) from error
    config["temporal"] = temporal
    training = _as_mapping(config["training"], path="training")
    stage, arm = training.get("stage"), training.get("comparison_arm")
    if stage not in {"a", "b"} or arm not in {"a0", "a1", "b"} or (stage == "a" and arm not in {"a0", "a1"}) or (stage == "b" and arm != "b"):
        _raise_config_error("Transient training stage and comparison_arm are inconsistent.")
    # Only Stage B draws rollout horizons, so only Stage B has a curriculum.
    if stage == "a" and "curriculum" in training:
        _raise_config_error("Stage A trains teacher-forced and draws no rollout horizon; only Stage B sets training.curriculum.")
    # A0 trains for its budget in epochs of the full Train set; B and A1 for supervised transitions without an epoch cap.
    required_training = {
        *(("budget_epochs",) if arm == "a0" else ()),
        "stage_schedule",
        "stage",
        "comparison_arm",
        "units_per_update",
        "memory_batch",
        "weight_average",
        *(("curriculum",) if stage == "b" else ()),
        *(("start_state_noise",) if arm == "a0" else ()),
        "teacher_handoff",
    }
    if set(training) not in (required_training, required_training | {"matched_a1_b"}):
        _raise_config_error("Transient training keys do not match the curriculum contract.")
    if arm == "a0":
        # Only A0 perturbs its start states; B feeds itself its own errors and A1 repeats the plain teacher forcing.
        training["start_state_noise"] = _non_negative_number(training["start_state_noise"], path="training.start_state_noise")
    if type(_as_mapping(config["model"], path="model").get("nonnegative_water")) is not bool:
        _raise_config_error("model.nonnegative_water must be boolean; the task's base config owns it.")
    schedule = resolve_transient_stage_schedule(_as_mapping(training["stage_schedule"], path="training.stage_schedule"))
    matched_protocol = schedule["mode"] == "matched_a1_b"
    if arm == "a0" and training["budget_epochs"] != schedule["a0_budget_epochs" if matched_protocol else "budget_epochs"]:
        _raise_config_error("training.budget_epochs must equal the resolved stage_schedule allocation.")
    sampling = temporal["sampling"]
    recurrent = model_factory.carries_hidden_state(config["model"]["kind"])
    if recurrent != (sampling["mode"] == "trajectory"):
        _raise_config_error(
            "A recurrent model carries its hidden state through whole trajectories and requires temporal.sampling.mode='trajectory'; "
            "stateless models train on one-step transitions or rollout windows."
        )
    if stage == "b" and sampling["mode"] == "one_step_transition":
        _raise_config_error("Stage B self-feeds rollout windows and cannot use one-step sampling.")
    if recurrent and sampling.get("rollout_length_h") is None:
        _raise_config_error("Trajectory sampling requires rollout_length_h, the window across which its hidden state is carried.")
    _require_whole_calls(sampling, steps=steps)
    curriculum = None if stage == "a" else _resolve_curriculum(training["curriculum"], rollout_length_h=sampling["rollout_length_h"], steps=steps)
    handoff = training["teacher_handoff"]
    if handoff is not None and (
        not isinstance(handoff, Mapping)
        or set(handoff) != {"source_run_name"}
        or not isinstance(handoff["source_run_name"], str)
        or not handoff["source_run_name"]
    ):
        _raise_config_error("training.teacher_handoff must be null or contain only source_run_name.")
    requires_handoff = arm in {"b", "a1"}
    if requires_handoff != (handoff is not None):
        _raise_config_error("B and A1 require a teacher handoff; A0 forbids one.")
    protocol = training.get("matched_a1_b")
    if matched_protocol:
        if (
            arm not in {"a0", "b", "a1"}
            or not isinstance(protocol, Mapping)
            or set(protocol) != {"role", "receipt_source_run_name", "initialization", "lr_scale"}
        ):
            _raise_config_error("matched_a1_b requires its exact stage-owned protocol mapping.")
        if protocol["role"] != arm or protocol["initialization"] != "a0_best_full_common_fresh_controller":
            _raise_config_error("matched_a1_b role or branch initialization is invalid.")
        if (arm == "a1") != (isinstance(protocol["receipt_source_run_name"], str) and bool(protocol["receipt_source_run_name"])):
            _raise_config_error("matched_a1_b A1 must name its B receipt source, other stages must not.")
        if not (protocol["lr_scale"] is None if arm == "a0" else is_positive_finite(protocol["lr_scale"])):
            _raise_config_error("matched_a1_b B and A1 require a positive continuation lr_scale; A0 must not declare one.")
    elif protocol is not None or arm != "a0":
        _raise_config_error("Outside matched_a1_b, transient training is the stage-A-only A0 protocol.")
    config["training"] = {
        **training,
        **({} if curriculum is None else {"curriculum": curriculum}),
        "teacher_handoff": None if handoff is None else {"source_run_name": handoff["source_run_name"]},
    }
    config["_transient_tensorizer"] = tensorizer


def _reject_transient_keys_for_steady(config: Mapping[str, Any]) -> None:
    """Keep the steady configuration schema byte-for-byte semantic compatible: no transient root key and no set transient training key."""
    unexpected = sorted({"model_inputs", "temporal"}.intersection(config))
    if unexpected:
        _raise_config_error(f"Steady-flow config does not admit transient root key(s): {unexpected}.")
    if "time_steps_h" in _as_mapping(config.get("data", {}), path="data"):
        _raise_config_error("Steady-flow config does not admit data.time_steps_h; steady flow has no time axis.")
    model = _as_mapping(config.get("model", {}), path="model")
    if model_factory.carries_hidden_state(model.get("kind")):
        _raise_config_error("Steady-flow config does not admit a model.kind that carries a hidden state; steady flow has no time axis.")
    if "nonnegative_water" in model:
        _raise_config_error("Steady-flow config does not admit model.nonnegative_water; steady flow predicts no water.")
    # A transient stage_schedule would name the seed group after its A0 budget (layout_run_terms) while the run trains its own.
    # A null key states nothing, and steady configs saved with one (teacher_handoff: null) keep loading.
    training = _as_mapping(config.get("training"), path="training")
    unexpected = sorted(key for key in _TRANSIENT_TRAINING_KEYS.intersection(training) if training[key] is not None)
    if unexpected:
        _raise_config_error(f"Steady-flow config does not admit transient training key(s): {unexpected}.")


def apply_epoch_budget(raw: Mapping[str, Any], epochs: int | None) -> dict[str, Any]:
    """Copy an authored request and apply an explicit budget in epochs of the full Train set.

    Steady single-stage training uses ``training.budget_epochs``. A stage-A-only A0 run
    sets ``training.budget_epochs`` and its schedule's together. A matched plan sets
    A0's ``training.a0.budget_epochs`` K, which also sets B's K x N supervised transitions;
    A1 stops at B's receipt. The budget names the run, so another budget is another run.
    """
    requested = copy.deepcopy(dict(raw))
    if epochs is None:
        return requested
    if type(epochs) is not int or epochs < 1:
        msg = "--epochs must be a positive integer."
        raise ConfigError(msg)
    training = _as_mapping(requested.get("training"), path="training")
    schedule = training.get("stage_schedule")
    if training.get("mode") == "matched_a1_b":
        training["a0"] = {**_as_mapping(training.get("a0"), path="training.a0"), "budget_epochs": epochs}
    elif isinstance(schedule, Mapping):
        training["stage_schedule"] = {**schedule, "budget_epochs": epochs}
        training["budget_epochs"] = epochs
    else:
        training["budget_epochs"] = epochs
    requested["training"] = training
    return requested


def apply_training_overrides(
    raw: Mapping[str, Any],
    *,
    epochs: int | None = None,
    train_dataset: str | None = None,
    rollout_length_h: float | None = None,
    lr_scale: float | None = None,
    revision: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Copy and bind explicit Dataset, matched-protocol, revision, seed and epoch-budget overrides.

    ``rollout_length_h`` and ``lr_scale`` apply only to an authored matched plan: the B
    window in hours (also its stride, offset 0) with its curriculum truncated to it, and the
    continuation learning-rate factor shared by B and A1 for a paired sweep. Resolution
    admits the window only as a whole multiple of every model step in ``data.time_steps_h``.
    ``revision`` names a deliberately separate output location for otherwise identical
    science and is stored as ``run.revision``. ``seed`` replaces ``run.seed`` so a replicate
    needs no further config file; it derives the layout and every seed-plan entry.
    """
    requested = copy.deepcopy(dict(raw))
    if revision is not None:
        try:
            validated_revision = common.paths.validate_logical_name(revision, label="--revision")
        except ValueError as error:
            raise ConfigError(str(error)) from error
        requested["run"] = {**_as_mapping(requested.get("run", {}), path="run"), "revision": validated_revision}
    if seed is not None:
        if type(seed) is not int or seed < 0:
            msg = "--seed must be a non-negative integer."
            raise ConfigError(msg)
        requested["run"] = {**_as_mapping(requested.get("run", {}), path="run"), "seed": seed}
    if train_dataset is not None:
        requested["data"]["train_dataset"] = common.paths.validate_logical_name(train_dataset, label="--train-dataset")
    matched = (
        requested.get("task") == "transient_drying"
        and isinstance(requested.get("training"), Mapping)
        and (requested["training"].get("mode") == "matched_a1_b")
    )
    if not matched and any(value is not None for value in (rollout_length_h, lr_scale)):
        raise ConfigError(MATCHED_TRAINING_FLAGS_MESSAGE)
    if rollout_length_h is not None:
        if not is_positive_finite(rollout_length_h):
            msg = f"--rollout-length-h must be a positive finite duration in hours, got {rollout_length_h!r}."
            raise ConfigError(msg)
        hours = float(rollout_length_h)
        stage_b = requested["training"]["b"]
        stage_b["sampling"] = (
            {"mode": "trajectory", "rollout_length_h": hours}
            if stage_b["sampling"]["mode"] == "trajectory"
            else {"mode": "rollout_window", "rollout_length_h": hours, "window_stride_h": hours, "window_offset_h": 0.0}
        )
        curriculum = stage_b["curriculum"]
        lengths = sorted({float(length) for length in curriculum["lengths_h"] if length <= hours} | {hours})
        curriculum["lengths_h"] = lengths
        curriculum["milestone_fractions"] = [index / len(lengths) for index in range(len(lengths))]
    # The matched plan resolver validates the value after binding; it is copied unchanged here.
    if lr_scale is not None:
        requested["training"]["b"]["lr_scale"] = lr_scale
        requested["training"]["a1"]["lr_scale"] = lr_scale
    return apply_epoch_budget(requested, epochs)


def _require_stated_paths(user_config: Mapping[str, Any], task_id: str) -> None:
    """Reject a config chain that omits a path the task's base owns without code default; ``scheduler: null`` trains without a scheduler."""
    missing = []
    for path in config_defaults.REQUIRED_PATHS[task_id]:
        if path.startswith("scheduler.") and "scheduler" in user_config and user_config["scheduler"] is None:
            continue
        node: Any = user_config
        for token in path.split("."):
            if not isinstance(node, Mapping) or token not in node:
                missing.append(path)
                break
            node = node[token]
    if missing:
        msg = f"Config must state {', '.join(missing)}; the task's base config owns these values and the code holds no default."
        raise ConfigError(msg)


def resolve_config(
    user_config: dict[str, Any],
    *,
    source: config_naming.ConfigSource,
    storage_root: Path | str | None = None,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """
    Strictly resolve one semantic experiment configuration.

    Parameters
    ----------
    user_config : dict[str, Any]
        Raw semantic experiment mapping.
    source : config_naming.ConfigSource
        Task, family and name of the YAML the mapping came from. The task must equal
        the config task, and an experiment family's name must be the name its settings derive.
    storage_root : Path or str or None, optional
        Explicit Dataset-reference and resolved-path root for controlled callers.
    output_root : Path or str or None, optional
        Override the experiments root that run destinations descend from.

    Returns
    -------
    dict[str, Any]
        Fully resolved configuration with task contract, digest, channels, and paths.

    Raises
    ------
    ConfigError
        If the schema, identifiers, fields, settings or config name violate the contract.
    ValueError
        If a referenced semantic identifier is not registered.

    Notes
    -----
    Exact Dataset IDs and resolved Evaluation assignments are persisted before
    training; manifests and payloads are admitted by the Dataset owner. The layout
    is a pure function of the resolved config, ``source`` and ``run.revision``.

    """
    if not isinstance(user_config, Mapping):
        msg = "Experiment config must be a mapping."
        raise ConfigError(msg)
    _validate_input_schema(user_config)
    task_id = user_config.get("task")
    if not isinstance(task_id, str) or not task_id:
        msg = "Missing required non-empty config task identifier."
        raise ConfigError(msg)
    try:
        task = domain.tasks.registry.get_task(task_id)
    except ValueError as error:
        msg = f"config.task: {error}"
        raise ConfigError(msg) from error
    if source.task != task_id:
        msg = (
            f"Task config path mismatch for {source.family}/{source.name}: source task is {source.task!r}, "
            f"but config task is {task_id!r}. Move the YAML or set its task to {source.task!r}."
        )
        raise ConfigError(msg)
    authored_data = _as_mapping(user_config.get("data"), path="data")
    required_selection_keys = ("train_dataset",)
    missing_dataset_ids = [key for key in required_selection_keys if key not in authored_data]
    if missing_dataset_ids:
        msg = f"Experiment data must explicitly select Dataset identities; missing={missing_dataset_ids}."
        raise ConfigError(msg)
    _require_stated_paths(user_config, task_id)

    effective = deep_merge(config_defaults.get_task_defaults(task_id), user_config)
    effective["task"] = task_id
    _resolve_dataset_selections(
        effective,
        authored_data=authored_data,
    )
    is_transient = task_id == "transient_drying"
    if is_transient:
        _validate_transient_extensions(effective, authored=user_config)
    else:
        _reject_transient_keys_for_steady(user_config)

    model = _as_mapping(effective["model"], path="model")
    kind = model.get("kind")
    if not isinstance(kind, str):
        msg = "model.kind is required and must be a semantic string identifier."
        raise ConfigError(msg)
    params = _as_mapping(model.get("params"), path="model.params")
    try:
        params = deep_merge(model_factory.model_defaults(kind), params)
        model_factory.validate_model_params(
            kind,
            params,
            require_channels=False,
            operator_dimensionality=task.operator_dimensionality,
        )
    except ValueError as error:
        msg = f"model: {error}"
        raise ConfigError(msg) from error
    if is_transient:
        tensorizer = effective.pop("_transient_tensorizer")
        if params["positional_embedding"] is not None:
            msg = "Transient models require model.params.positional_embedding: null because x/y are explicit channels."
            raise ConfigError(msg)
        params["in_channels"] = tensorizer.in_channels
        params["out_channels"] = 4
    else:
        params["in_channels"] = task.in_channels
        params["out_channels"] = task.out_channels
    model["params"] = params
    effective["model"] = model

    if is_transient:
        _validate_transient_loss(effective, task=task)
    else:
        _validate_loss(effective, task=task)
    _validate_evaluation(effective, task=task)
    _validate_runtime_sections(effective, require_derived_tracking=False)

    effective["task_contract"] = task.resolved_contract()
    effective["paths"] = {
        "project_root": str(common.paths.get_project_root()),
        "storage_root": str(common.paths.get_storage_root(storage_root=storage_root)),
        "dataset_root": str(common.paths.get_datasets_root(storage_root=storage_root)),
        "output_root": str(common.paths.get_experiments_root(storage_root=storage_root)),
    }
    if output_root is not None:
        effective["paths"]["output_root"] = str(Path(output_root).expanduser())
    effective[_PRODUCER_KEY] = {
        "training_sha256": learning.training.checkpoint.scientific_implementation_digest(task_id),
        "model_sha256": learning.training.checkpoint.model_implementation_digest(task_id),
    }
    config_naming.validate_config_name(source, effective)
    return _derive_layout(effective, source, a0_id=None, branch_id=None, stage=None, pair=None, trial=None)


def validate_resolved_task_contract(config: Mapping[str, Any]) -> domain.tasks.spec.TaskSpec:
    """
    Validate the persisted task contract in an effective configuration.

    Parameters
    ----------
    config : Mapping[str, Any]
        Resolved or saved semantic configuration.

    Returns
    -------
    domain.tasks.spec.TaskSpec
        Registered task matching the saved identifier and digest.

    Raises
    ------
    ConfigError
        If the complete task contract does not exactly match the registered task.
    ValueError
        If the task identifier is unknown.

    """
    task_id = config.get("task")
    if not isinstance(task_id, str):
        msg = "Resolved config must contain a string task identifier."
        raise ConfigError(msg)
    task = domain.tasks.registry.get_task(task_id)
    contract = config.get("task_contract")
    if not isinstance(contract, Mapping):
        msg = "Resolved config must contain the current task_contract."
        raise ConfigError(msg)
    expected_contract = task.resolved_contract()
    if dict(contract) != expected_contract:
        msg = f"Resolved task contract does not exactly match registered task {task_id!r}."
        raise ConfigError(msg)
    return task


def validate_resolved_config(config: Mapping[str, Any], *, verify_layout_identity: bool = True) -> dict[str, Any]:
    """
    Validate and return an isolated canonical resolved experiment config.

    Parameters
    ----------
    config : Mapping[str, Any]
        Fully resolved candidate, commonly loaded from a saved ``config.yaml``.
    verify_layout_identity : bool, optional
        Recompute the layout identity (model label, ``a0_id`` against the allocation
        digest of the config's own recorded ``producer`` evidence) with the running
        identity functions. ``False`` keeps the structural checks only; use it where the
        code that will execute the config is not yet known, never to admit execution.
        Neither mode compares the recorded producer digests with the running code: a
        saved config stays valid under later code changes, and continuations compare
        those digests themselves.

    Returns
    -------
    dict[str, Any]
        Deep-copied canonical config whose task contract, paths, model, loss,
        metrics, objective, runtime sections, and tracking policy all agree, with
        its recorded producer digests preserved unchanged.

    Raises
    ------
    ConfigError
        If required derived values are absent or any semantic section drifts.

    Notes
    -----
    Validation is read-only: it allocates no run, dataset loader, tracker, or
    device and never rewrites the supplied mapping.

    """
    return _validate_resolved_config(config, verify_layout_identity=verify_layout_identity)


def _validate_resolved_config(config: Mapping[str, Any], *, verify_layout_identity: bool) -> dict[str, Any]:
    """Validate shared saved schema/semantics and, on request, the live layout identity."""
    if not isinstance(config, Mapping):
        msg = "Resolved experiment config must be a mapping."
        raise ConfigError(msg)
    effective = copy.deepcopy(dict(config))
    task_id = effective.get("task")
    transient_roots = frozenset({"model_inputs", "temporal"})
    roots = _ROOT_KEYS if task_id == "transient_drying" else _ROOT_KEYS.difference(transient_roots)
    allowed = roots.union({"task_contract", "paths", _PRODUCER_KEY})
    missing = sorted(allowed.difference(effective))
    unknown = sorted(set(effective).difference(allowed))
    if missing or unknown:
        msg = f"Resolved config keys do not match. Missing: {missing}. Unknown: {unknown}."
        raise ConfigError(msg)
    producer = effective[_PRODUCER_KEY]
    if (
        not isinstance(producer, Mapping)
        or set(producer) != learning.training.checkpoint.PRODUCER_KEYS
        or any(not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None for value in producer.values())
    ):
        msg = "Resolved producer must record exactly training_sha256 and model_sha256 as lowercase SHA-256 digests."
        raise ConfigError(msg)
    # A config saved before model steps in hours also holds that time's task contract, so this check precedes the contract's.
    if task_id == "transient_drying" and "time_steps_h" not in _as_mapping(effective["data"], path="data"):
        msg = "Saved transient config has no data.time_steps_h: it predates model steps in hours and cannot be resumed or reused; retrain the run."
        raise ConfigError(msg)

    task = validate_resolved_task_contract(effective)
    is_transient = task.id == "transient_drying"
    _require_stated_paths(effective, task.id)
    if is_transient:
        _validate_transient_extensions(effective)
        tensorizer = effective.pop("_transient_tensorizer")
        if effective["data"]["time_steps_h"] != config["data"]["time_steps_h"]:
            msg = "Saved data.time_steps_h must be canonical: distinct float hours in ascending order."
            raise ConfigError(msg)
    else:
        _reject_transient_keys_for_steady(effective)
        tensorizer = None
    model = _as_mapping(effective["model"], path="model")
    kind = model.get("kind")
    if not isinstance(kind, str) or not kind:
        msg = "Resolved model.kind must be a non-empty semantic identifier."
        raise ConfigError(msg)
    params = _as_mapping(model.get("params"), path="model.params")
    try:
        model_factory.validate_model_params(
            kind,
            params,
            require_channels=True,
            operator_dimensionality=task.operator_dimensionality,
        )
    except ValueError as error:
        msg = f"model: {error}"
        raise ConfigError(msg) from error
    expected_in_channels = tensorizer.in_channels if tensorizer is not None else task.in_channels
    expected_out_channels = 4 if tensorizer is not None else task.out_channels
    if params.get("in_channels") != expected_in_channels or params.get("out_channels") != expected_out_channels:
        msg = "Resolved model channels do not match the task contract."
        raise ConfigError(msg)
    if tensorizer is not None and params.get("positional_embedding") is not None:
        msg = "Transient models require null positional_embedding because x/y are explicit channels."
        raise ConfigError(msg)
    model["params"] = params
    effective["model"] = model

    if is_transient:
        _validate_transient_loss(effective, task=task)
    else:
        _validate_loss(effective, task=task)
    _validate_resolved_metric_keys(effective)
    _validate_evaluation(effective, task=task)
    _validate_runtime_sections(effective, require_derived_tracking=True)
    get_resolved_objective(effective)
    _validate_run_layout(effective, verify_identity=verify_layout_identity)
    expected_run_name = config_naming.run_name(effective["run"]["layout"])
    if effective["run"]["name"] != expected_run_name:
        msg = f"Resolved run.name must equal the canonical generated leaf {expected_run_name!r}."
        raise ConfigError(msg)
    paths = _as_mapping(effective["paths"], path="paths")
    missing_paths = sorted(_RESOLVED_PATH_KEYS.difference(paths))
    unknown_paths = sorted(set(paths).difference(_RESOLVED_PATH_KEYS))
    if missing_paths or unknown_paths:
        msg = f"Resolved paths do not match the two-domain contract. Missing: {missing_paths}. Unknown: {unknown_paths}."
        raise ConfigError(msg)
    invalid_paths = sorted(key for key, value in paths.items() if not isinstance(value, str) or not value)
    if invalid_paths:
        msg = f"Resolved paths must contain non-empty strings. Invalid key(s): {invalid_paths}."
        raise ConfigError(msg)
    effective["paths"] = paths
    return effective


def load_and_resolve_config(yaml_path: Path | str) -> dict[str, Any]:
    """
    Load and strictly resolve one experiment YAML.

    Parameters
    ----------
    yaml_path : Path or str
        Semantic experiment YAML path.

    Returns
    -------
    dict[str, Any]
        Fully resolved semantic configuration.

    """
    raw = load_authored_config(yaml_path)
    return resolve_config(raw, source=config_naming.config_source_from_path(yaml_path))


def effective_num_workers(configured: int) -> int:
    """Return the configured loader workers capped at the CPUs this process may use."""
    return min(configured, len(os.sched_getaffinity(0)))


def _effective_num_workers(configured: int) -> int:
    """Cap the configured loader workers and report the cap once when it applies."""
    effective = effective_num_workers(configured)
    if effective < configured:
        print(f"data workers {effective} of {configured} configured ({len(os.sched_getaffinity(0))} CPUs)", flush=True)
    return effective


def dataset_storage_root(config: Mapping[str, Any]) -> str:
    """
    Return the storage root below which the loaders of a resolved config read its Datasets.

    Transient drying reads below ``paths.storage_root``, steady flow below the storage root whose Dataset area is
    ``paths.dataset_root``.
    """
    if config["task"] == "transient_drying":
        return str(config["paths"]["storage_root"])
    return str(common.paths.storage_root_for_datasets_root(config["paths"]["dataset_root"]))


def pinned_dataset_dirs(config: Mapping[str, Any]) -> tuple[Path, ...]:
    """Return the folders of the Datasets a resolved config pins below its loaders' storage root, the training Dataset's first."""
    dataset_root = common.paths.get_datasets_root(storage_root=dataset_storage_root(config))
    return tuple(
        common.paths.resolve_dataset_dir(str(config["task"]), dataset_id, dataset_root=dataset_root)
        for dataset_id in (config["data"]["train_dataset"], *config["data"]["material_ood_datasets"])
    )


def admit_pinned_datasets(config: Mapping[str, Any], split_indices: Mapping[str, Any]) -> None:
    """
    Admit, read-only, the Datasets a resolved config pins by its loaders' steps before they open a payload.

    The steps of :func:`create_dataloaders_from_config` for both tasks: its storage root, each pinned manifest and its
    binding, the training partition, the declared evaluation assignments, the Train grid, the role leakage, and the
    split rebuilt from them, which must equal the saved ``split_indices``. The payloads are neither opened nor rehashed,
    so their own identities and the transient item expansion are the saved split's; ``split_indices`` names every
    pinned Dataset, as a resume admission has checked.

    Raises
    ------
    ValueError, TypeError
        If a pinned Dataset contradicts its contracts or the saved split, or a manifest lacks a key or an item its schema
        reads (a ``LookupError`` of the steps that read only the manifests, which names them).
    OSError
        If a Dataset cannot be read.

    """
    task = validate_resolved_task_contract(config).id
    data_cfg = _as_mapping(config.get("data"), path="data")
    storage_root = dataset_storage_root(config)
    train_id, material_ood_ids = data_cfg["train_dataset"], tuple(data_cfg["material_ood_datasets"])
    splits = datasets.preprocessing.splits
    try:
        bindings = {
            dataset_id: datasets.contracts.identity.manifest_binding(
                datasets.packages.load_package_manifest_evidence(task, dataset_id, storage_root=storage_root)
            )
            for dataset_id in (train_id, *material_ood_ids)
        }
        train = bindings[train_id]
        fixed = datasets.contracts.partition.validate_training_partition(
            train.case_partition,
            dataset_id=train_id,
            case_ids=train.case_ids,
            material_by_case=train.materials,
            design_kind_by_case=train.design_kinds,
        )
        assignments = datasets.packages.declared_evaluation_assignments(task, train_id, material_ood_ids, storage_root=storage_root)
        datasets.contracts.identity.require_train_grid(train, [bindings[dataset_id] for dataset_id in material_ood_ids])
        parts = {
            role: [
                (
                    bindings[item["dataset_id"]],
                    datasets.contracts.partition.evaluation_cases(cast("Mapping[str, Any]", bindings[item["dataset_id"]].case_partition), role),
                    item,
                )
                for item in assignments[role]
            ]
            for role in splits.OOD_SPLIT_ROLES
        }
        splits.reject_role_leakage(
            train, fixed, {role: [(binding, case_ids) for binding, case_ids, _ in parts[role]] for role in splits.OOD_SPLIT_ROLES}
        )
    except LookupError as error:
        manifests = " or ".join(str(directory / common.paths.DATASET_MANIFEST_FILENAME) for directory in pinned_dataset_dirs(config))
        msg = f"Dataset manifest is malformed: {manifests}: {type(error).__name__}: {error}."
        raise ValueError(msg) from error
    saved = splits.admit_split(split_indices)
    saved_identities = {part.dataset_id: part.dataset for part in (saved.train, *saved.material_ood, *saved.parameter_ood)}

    def split_identity(binding: datasets.contracts.identity.ManifestBinding) -> dict[str, Any]:
        # The saved payload identity under the current manifest binding, as the payload is not opened.
        return {**saved_identities[binding.dataset_id], **binding.split_identity()}

    rebuilt = splits.build_split(
        task=task,
        train_dataset=split_identity(train),
        case_partition=fixed,
        train_subset=data_cfg["train_subset"],
        material_by_case=train.materials,
        ood_parts={role: [(split_identity(binding), case_ids, item) for binding, case_ids, item in parts[role]] for role in splits.OOD_SPLIT_ROLES},
        extension=saved.extension,
    )
    splits.resolve_split(rebuilt, split_indices)


def create_dataloaders_from_config(
    config: dict[str, Any],
    *,
    split_indices: dict[str, Any] | None = None,
    scaling_artifact: Mapping[str, Any] | None = None,
    seed_plan: Mapping[str, int],
    startup_callback: Callable[[str, Mapping[str, Any]], None] | None = None,
    split_persist_callback: Callable[[Mapping[str, Any]], None] | None = None,
    held_out_loaders: bool = False,
) -> dict[str, Any]:
    """
    Create current dataloaders after validating the resolved task contract.

    Training and tuning get the Train and validation loaders only; ID-test and OOD remain membership in the saved split.

    Parameters
    ----------
    config : dict[str, Any]
        Fully resolved experiment configuration.
    split_indices : dict[str, Any] or None, optional
        Existing split membership to reuse.
    scaling_artifact : Mapping[str, Any] or None, optional
        Restored scaling artifact (``normalizer.pt``), admitted under the run's scaling identity.
    seed_plan : Mapping[str, int]
        The run's seed plan; its labeled ``loader`` seed drives the unit sampler's order
        and its ``worker`` seed the worker randomness.
    startup_callback : Callable or None, optional
        Presentation-owned receiver for bounded semantic startup events.
    split_persist_callback : Callable or None, optional
        Persist resolved Experiment membership before fitting train-only scalers.
    held_out_loaders : bool, optional
        Also build the steady ``id_test``, ``material_ood`` and ``parameter_ood`` loaders; only the explicit
        full-data acceptance asks for them, never a training run.

    Returns
    -------
    dict[str, Any]
        Train and validation (``eval``) loaders, the held-out loaders when requested, the admitted Train scaling,
        its artifact, and resolved split membership.

    Raises
    ------
    ConfigError
        If the task contract or required data settings are invalid.
    ValueError
        If held-out loaders are requested for transient drying, whose acceptance does not use them.

    Notes
    -----
    The shared task dataset factory validates schema and fingerprint before
    splitting. Loader construction may read dataset files, fit preprocessing
    state for a fresh run, or reuse caller-supplied split and scaling state.
    The scaling cache is keyed by the config's recorded ``producer.model_sha256``
    in addition to the scaling identity. Persistence remains the run lifecycle's
    responsibility.

    """
    task = validate_resolved_task_contract(config)
    data_cfg = _as_mapping(config.get("data"), path="data")
    num_workers = _effective_num_workers(data_cfg["num_workers"])
    model_sha256 = config[_PRODUCER_KEY]["model_sha256"]
    if task.id == "transient_drying":
        if held_out_loaders:
            msg = "Transient drying has no held-out loaders; its ID-test and OOD roles are evaluated only by the artifact step."
            raise ValueError(msg)
        tensorizer = TransientTensorizerSpec.from_mapping(
            {"model_inputs": config["model_inputs"], "temporal_conditioning": config["temporal"]["temporal_conditioning"]}
        )
        settings = datasets.runtime.factory.LoaderSettings(
            batch_size=data_cfg["evaluation_batch_size"],
            num_workers=num_workers,
            pin_memory=data_cfg["pin_memory"],
            persistent_workers=data_cfg["persistent_workers"],
        )
        loaders = datasets.runtime.transient_training.create_transient_training_loaders(
            train_dataset_id=data_cfg["train_dataset"],
            material_ood_dataset_ids=data_cfg["material_ood_datasets"],
            train_subset=data_cfg["train_subset"],
            tensorizer=tensorizer,
            train_sampling=datasets.contracts.transient.TransientSamplingSpec.from_mapping(config["temporal"]["sampling"]),
            loader_settings=settings,
            units_per_update=config["training"]["units_per_update"],
            memory_batch=config["training"]["memory_batch"],
            mirror=data_cfg["mirror"],
            model_sha256=model_sha256,
            storage_root=dataset_storage_root(config),
            spatial_stride=data_cfg["spatial_stride"],
            time_steps_h=tuple(data_cfg["time_steps_h"]),
            loader_seed=seed_plan["loader"],
            worker_seed=seed_plan["worker"],
            saved_split=split_indices,
            scaling_artifact=scaling_artifact,
            startup_callback=startup_callback,
            split_persist_callback=split_persist_callback,
        )
        return {
            "train": loaders.train,
            "eval": loaders.evaluation,
            "scaling": loaders.scaling,
            "scaling_artifact": loaders.scaling_artifact,
            "split_indices": loaders.split,
            "spatial_view": loaders.spatial_view,
            "tensorizer": tensorizer,
        }
    train_loader, evaluation_loaders, train_scaling, split_indices, envelope = datasets.runtime.training.create_dataloaders(
        train_dataset_id=common.paths.validate_logical_name(data_cfg["train_dataset"], label="data.train_dataset"),
        material_ood_dataset_ids=tuple(data_cfg["material_ood_datasets"]),
        train_subset=data_cfg["train_subset"],
        task=task,
        model_sha256=model_sha256,
        storage_root=dataset_storage_root(config),
        spatial_stride=data_cfg["spatial_stride"],
        units_per_update=config["training"]["units_per_update"],
        memory_batch=config["training"]["memory_batch"],
        mirror=data_cfg["mirror"],
        evaluation_batch_size=data_cfg["evaluation_batch_size"],
        num_workers=num_workers,
        pin_memory=data_cfg["pin_memory"],
        persistent_workers=data_cfg["persistent_workers"],
        loader_seed=seed_plan["loader"],
        worker_seed=seed_plan["worker"],
        split_indices=split_indices,
        scaling_artifact=scaling_artifact,
        split_persist_callback=split_persist_callback,
        startup_callback=startup_callback,
        held_out_loaders=held_out_loaders,
    )
    return {
        "train": train_loader,
        **evaluation_loaders,
        "scaling": train_scaling,
        "scaling_artifact": envelope,
        "split_indices": split_indices,
    }
