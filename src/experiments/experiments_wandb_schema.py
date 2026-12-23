"""Define the curated W&B history projection and run organization for both tasks.

Responsibilities:
  - Map authoritative training-event metrics to the W&B sections of both tasks: Validation, Training, Physics, Weight_average
    (runs with averaged weights), Curriculum (Stage B) and Optuna (trials); a section appears when its series exist
  - Give every panel a fixed place in rows of six
  - Select the series that change during a run, for the task and the run's loss, monitor and device settings
  - Derive the terminal key that a projected evaluation series keeps
  - Apply presentation-only unit projections without recomputing scientific values
  - Derive group, job type and name of a run from its saved layout and training stage, the group within W&B's length limit

Design principles:
  - Local training and evaluation metrics remain authoritative
  - W&B history is a bounded projection, not a mirror of all telemetry; a curve that only rescales the x-axis or repeats another
    curve is not projected
  - Keys have one slash; the name starts with its place, ``<row><column>``, so alphabetical order is the layout: a column holds one
    quantity, a row one kind of value. A series without a producer leaves its place empty and moves no other panel
  - The same name means the same logic in both tasks
  - Validation holds the ID validation series alone; training and Optuna evaluate no held-out role, the artifact step evaluates OOD

This module does NOT:
  - Initialize W&B, persist opaque run IDs, or perform network operations
  - Recompute objectives, normalized errors, physical errors, or channel metrics
  - Change local training history, checkpoints, or summaries
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src import common

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_GIB: Final = float(1024**3)
_CUDA_PEAK_SOURCE: Final = "system/cuda_peak_memory_allocated_bytes"
# Training outcomes and run statuses that prune an Optuna trial.
PRUNED_OUTCOMES: Final = frozenset({"pruned", "nonfinite_pruned", "oom_pruned", "duplicate_pruned", "diverged", "no_eligible_checkpoint"})
# State fields as (panel label, field id) in column order.
_TRANSIENT_FIELDS: Final = (("phi", "phi"), ("temperature", "T"), ("w_surf", "w_surf"), ("w_int", "w_int"))
_STEADY_FIELDS: Final = (("p", "p"), ("u", "u"), ("v", "v"))
_PHYSICS_TERMS: Final = ("boundary", "continuity", "momentum")
_TRANSIENT_PHYSICS_TERMS: Final = ("boundary", "heat", "internal_water", "surface_water", "total_water", "vapour")
_STAGE_JOB_TYPES: Final = {("a", "a0"): "stage_a0", ("b", "b"): "stage_b", ("a", "a1"): "stage_a1"}
# W&B refuses a longer group name at initialization ("128 limit exceeded for GroupName"); a longer one keeps its head and a digest.
# The limit is counted in UTF-8 bytes, which bounds it whether W&B counts bytes or characters.
_GROUP_NAME_LIMIT: Final = 128
_GROUP_DIGEST_CHARS: Final = 12
# A full group holds exactly one slash, so a shortened group, marked by two, never equals a full one.
_SHORTENED_GROUP_MARKER: Final = "//"
# The only metric kind whose value comes with one component per field and group.
_COMPONENT_KIND: Final = "group_macro_rmse"
# The one-step view of a transient validation; its keys carry the metric id of the rollout view.
_ONE_STEP: Final = "guardrail/one_step/"
# The rows of the Validation section as (label, source below ``id/``); ``{objective}`` is the objective id.
_STEADY_VALIDATION: Final = (
    (
        ("objective", "{objective}"),
        *((f"normalized-{label}", f"normalized_rmse_{field}") for label, field in _STEADY_FIELDS),
        ("normalized-velocity", "normalized_velocity_vector_rmse"),
        ("relative-l2_p", "physical_relative_l2_p"),
    ),
    (
        ("relative-l2", "physical_relative_l2"),
        *((f"physical-{label}", f"physical_rmse_{field}") for label, field in _STEADY_FIELDS),
        ("physical-velocity", "physical_velocity_vector_rmse"),
        ("relative-h1", "physical_relative_h1"),
    ),
)
_TRANSIENT_VALIDATION: Final = (
    (
        ("objective", "{objective}"),
        *((f"normalized-{label}", f"{{objective}}/component/{field}") for label, field in _TRANSIENT_FIELDS),
        ("normalized-grain_moisture", "{objective}/component/grain_moisture"),
    ),
    (
        ("relative-l2", "physical_relative_l2"),
        *((f"physical-{label}", f"physical_rmse_{field}") for label, field in _TRANSIENT_FIELDS),
        ("physical-w_gr", "physical/w_gr_rmse"),
    ),
    (
        ("one_step-objective", f"{_ONE_STEP}{{objective}}"),
        *((f"one_step-{label}", f"{_ONE_STEP}normalized_rmse_{field}") for label, field in _TRANSIENT_FIELDS),
        ("relative-h1", "physical_relative_h1"),
    ),
)

# Source suffix below ``physics/id/`` to the term it monitors; the monitor producer owns the suffixes.
PHYSICS_VALIDATION_METRICS: Final = {
    "momentum_residual_mse": "momentum",
    "flux_balance_mse": "continuity",
    "pressure_boundary_mse": "boundary",
}


@dataclass(frozen=True, slots=True)
class MetricProjection:
    """Bind one authoritative source key to one W&B history key; only ``in_summary`` series keep their last value in the run summary.

    ``validation`` marks a series that exists only in validation events (every evaluation loader, the physics monitor and the
    trial's best value); the tracker deduplicates those by point index and every other series by global step.
    """

    source_key: str
    wandb_key: str
    multiplier: float = 1.0
    in_summary: bool = False
    validation: bool = False


def _is_validation_source(source_key: str) -> bool:
    """Return whether a source key is filled only at validation points."""
    prefixes = ("id/", "physics/id/", "system/id_evaluation_", "weight_average/")
    return source_key.startswith(prefixes) or source_key == "optuna/best_objective"


def _placed(section: str, *rows: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Return (source, W&B key) pairs whose keys carry the row and column of their panel."""
    return [(source, f"{section}/{row}{column}-{label}") for row, panels in enumerate(rows, 1) for column, (label, source) in enumerate(panels, 1)]


def _is_evaluated(source: str, metric_ids: set[str]) -> bool:
    """Return whether the resolved metrics fill an evaluation source; a name below a metric id is no metric of its own."""
    name = source.removeprefix("id/").removeprefix(_ONE_STEP)
    return "/" in name or name in metric_ids


def _bounded_group(group: str) -> str:
    """Return ``group`` within W&B's limit: unchanged when it fits, else its head, ``//`` and a digest of the whole name."""
    encoded = group.encode()
    if len(encoded) <= _GROUP_NAME_LIMIT:
        return group
    digest = hashlib.sha256(encoded).hexdigest()[:_GROUP_DIGEST_CHARS]
    # A cut inside a multi-byte character drops its partial bytes, so the head stays valid text within the budget.
    head = encoded[: _GROUP_NAME_LIMIT - _GROUP_DIGEST_CHARS - len(_SHORTENED_GROUP_MARKER)].decode(errors="ignore")
    return f"{head}{_SHORTENED_GROUP_MARKER}{digest}"


def selected_summary_key(source_key: str) -> str | None:
    """Return the ``selected/`` key under which the checkpoint evaluation publishes a projected source, if it does."""
    if source_key.startswith("id/"):
        return f"selected/{source_key}"
    if source_key.startswith("physics/id/"):
        return f"selected/physics/{source_key.removeprefix('physics/id/')}"
    return None


def curated_metric_projections(
    task_id: str | None,
    evaluation_metrics: Sequence[Mapping[str, Any]],
    *,
    objective_id: str,
    physics_training_enabled: bool,
    physics_monitor_enabled: bool,
    cuda_enabled: bool,
    optuna_trial: bool,
    rollout_curriculum: bool,
    weight_average_enabled: bool = False,
) -> tuple[MetricProjection, ...]:
    """Return the ordered curated history of one run; a series no producer fills is not listed.

    The transient objective and metrics are configurable (``evaluation.objective.id``, ``evaluation.metrics``), so a validation
    panel that names a metric id appears only when the resolved metrics contain it; its place stays empty otherwise.
    ``rollout_curriculum`` marks a transient run whose stage draws rollout horizons (Stage B); only it fills the horizon series.
    """
    if not isinstance(objective_id, str) or not objective_id:
        message = "W&B projection requires a non-empty objective identifier."
        raise ValueError(message)
    transient = task_id == "transient_drying"
    metric_kinds = {str(metric["id"]): metric.get("kind") for metric in evaluation_metrics}
    metric_ids = {*metric_kinds, objective_id}
    validation_rows = [
        [(label, f"id/{source.format(objective=objective_id)}") for label, source in row]
        for row in (_TRANSIENT_VALIDATION if transient else _STEADY_VALIDATION)
    ]
    pairs = [pair for pair in _placed("Validation", *validation_rows) if _is_evaluated(pair[0], metric_ids)]
    data_fields = _TRANSIENT_FIELDS if transient else (*_STEADY_FIELDS, ("velocity", "velocity"))
    pairs += _placed(
        "Training",
        (
            ("loss-total", "train/loss_total"),
            ("loss-data", "train/loss_data"),
            *((f"loss-data_{label}", f"train/loss_data_{field}") for label, field in data_fields),
        ),
        (
            ("learning_rate", "optimization/learning_rate"),
            ("optimisation_seconds", "budget/train_seconds"),
            ("units_per_second", "system/train_samples_per_second"),
            ("validation_seconds", "system/id_evaluation_duration_seconds"),
            ("cuda_peak_gib", _CUDA_PEAK_SOURCE),
            ("remaining_seconds", "system/estimated_remaining_seconds"),
        ),
    )
    if transient:
        physics_panels = [(f"loss-{term}", f"physics/train/loss_{term}") for term in _TRANSIENT_PHYSICS_TERMS]
    else:
        suffixes = {term: suffix for suffix, term in PHYSICS_VALIDATION_METRICS.items()}
        physics_panels = [
            *((f"loss-{term}", f"physics/train/loss_{term}") for term in _PHYSICS_TERMS),
            *((f"validation-{term}", f"physics/id/{suffixes[term]}") for term in _PHYSICS_TERMS),
        ]
    pairs += _placed("Physics", physics_panels)
    # The largest horizon the curriculum draws, in hours.
    pairs += _placed("Curriculum", (("horizon_h", "transient/curriculum_max_horizon_h"),))
    # The objective of the current and of the averaged weights; Validation shows the better one of every point.
    pairs += _placed("Weight_average", [(f"objective-{name}", f"weight_average/objective_{name}") for name in ("current", "averaged")])
    producers = {
        f"id/{objective_id}/component/": metric_kinds.get(objective_id) == _COMPONENT_KIND,
        _CUDA_PEAK_SOURCE: cuda_enabled,
        "physics/train/": physics_training_enabled,
        "physics/id/": physics_monitor_enabled,
        "transient/curriculum_": transient and rollout_curriculum,
        "weight_average/": weight_average_enabled,
    }
    unfilled = tuple(prefix for prefix, produced in producers.items() if not produced)
    pairs = [pair for pair in pairs if not pair[0].startswith(unfilled)]
    projections = [
        MetricProjection(
            source,
            key,
            multiplier=1.0 / _GIB if source == _CUDA_PEAK_SOURCE else 1.0,
            validation=_is_validation_source(source),
        )
        for source, key in pairs
    ]
    if optuna_trial:
        projections.append(MetricProjection("optuna/best_objective", "Optuna/best_objective", in_summary=True, validation=True))
    destinations = [projection.wandb_key for projection in projections]
    if len(destinations) != len(set(destinations)):
        message = "Curated W&B projections must have unique destination keys."
        raise RuntimeError(message)
    return tuple(projections)


def run_organization(config: Mapping[str, Any], *, workflow: str) -> tuple[str | None, str, str]:
    """Return the W&B group, job type and display name of one run.

    Training runs of both tasks share ``<family>/<config name>`` across seeds, stages and
    pairs; an Optuna study is ``<family>/<study directory>``, whose budget and revision keep
    studies apart. A group longer than W&B's limit of 128 UTF-8 bytes keeps its first 114 bytes
    (whole characters), then ``//`` and 12 hex digits of its SHA-256, so it stays one group per
    config or study and never equals an unshortened group. The job type
    is the role: ``train`` (steady), ``stage_a0``, ``stage_b``, ``stage_a1`` (transient) or
    ``optuna_trial``. Other workflows have no group.
    """
    layout = config["run"]["layout"]
    name = str(config["run"]["name"])
    if workflow == "optuna_trial":
        study = common.paths.study_group_name(layout["config_name"], layout["budget_epochs"], layout["revision"])
        return _bounded_group(f"{layout['family']}/{study}"), workflow, f"{study}__trial-{str(layout['trial']).split('__', 1)[0]}"
    if workflow != "train":
        return None, workflow, name
    group = _bounded_group(f"{layout['family']}/{layout['config_name']}")
    if config["task"] != "transient_drying":
        return group, workflow, name
    training = config["training"]
    job_type = _STAGE_JOB_TYPES.get((training.get("stage"), training.get("comparison_arm")))
    if job_type is None:
        message = f"Unsupported transient training stage/arm for W&B organization: {training.get('stage')!r}/{training.get('comparison_arm')!r}."
        raise ValueError(message)
    return group, job_type, name
