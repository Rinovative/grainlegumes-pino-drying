"""Build semantic supervised and physics-informed loss compositions.

Responsibilities:
  - Own the physics term names of both tasks, the admitted transient time schemes and the config keys of model steps
  - Build the task's group-weighted state loss with its error terms
  - Build one named composition interface for supervised and physics training

Design principles:
  - Resolved semantic identifiers select implementations without exposing class names
  - Construction is explicit and task-aware; the loss follows the device of its arguments
  - One state-loss definition and one config shape serve both tasks

This module does NOT:
  - Define task contracts, error terms or the steady physics choices. ``domain.tasks`` owns them
  - Read the fixed physical values; the caller passes the training Dataset's recorded ones
  - Implement derivatives, equations, residuals, or diagnostics. ``domain.physics`` does
  - Define evaluation metrics or dataset aggregation. ``learning.metrics`` does
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from src import common, domain

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from . import learning_losses_pino as pino
    from . import learning_losses_state as state
    from . import learning_losses_transient as transient
    from . import learning_losses_warmup as warmup

# The physics terms of each task in name order (config weights ``<term>_weight``) and the admitted transient time discretizations.
STEADY_PHYSICS_TERMS: tuple[str, ...] = ("momentum", "continuity", "boundary")
TRANSIENT_PHYSICS_TERMS: tuple[str, ...] = ("heat", "vapour", "surface_water", "internal_water", "total_water", "boundary")
TRANSIENT_TIME_SCHEMES: tuple[str, ...] = ("trapezoid", "backward_euler")


def model_step_name(step: float) -> str:
    """Return the config key of a model step in hours: ``dt_`` and the number token run names use, such as ``dt_0p25``."""
    return f"dt_{common.names.number_token(step)}"


def model_step_hours(name: object) -> float | None:
    """Return the model step in hours that a :func:`model_step_name` key states, ``None`` for any other key."""
    try:
        step = float(str(name).removeprefix("dt_").replace("p", ".").replace("em", "e-"))
    except ValueError:
        return None
    return step if 0.0 < step < math.inf and model_step_name(step) == name else None


def build_data_loss(task: domain.tasks.spec.TaskSpec) -> state.StateErrorLoss:
    """
    Build the group-weighted state loss of one task.

    Parameters
    ----------
    task : domain.tasks.spec.TaskSpec
        Task whose error terms weight the state fields in metric-field order.

    Returns
    -------
    learning_losses_state.StateErrorLoss
        Unweighted state loss of Train-scaled states.

    """
    from . import learning_losses_state as state  # noqa: PLC0415

    return state.StateErrorLoss(terms=task.error_terms, fields=task.metric_names)


def _resolved_weight(config: dict[str, Any], name: str) -> warmup.LinearWarmup:
    """
    Build one validated linear warmup from a resolved config's physics-weight node.

    Missing mappings, unknown warmup kinds, and malformed scalar values fail at
    the semantic weight name instead of silently producing a schedule. The
    returned object owns non-negative target and share validation.
    """
    from . import learning_losses_warmup as warmup  # noqa: PLC0415

    weight = config["loss"]["physics"].get(name)
    if not isinstance(weight, dict):
        msg = f"loss.physics.{name} must be a mapping."
        raise TypeError(msg)
    schedule = weight.get("warmup")
    if not isinstance(schedule, dict):
        msg = f"loss.physics.{name}.warmup must be a mapping."
        raise TypeError(msg)
    if schedule.get("kind") != "linear":
        msg = f"Unknown warmup identifier {schedule.get('kind')!r}. Expected 'linear'."
        raise ValueError(msg)
    return warmup.LinearWarmup(target=float(weight["target"]), budget_share=float(schedule["budget_share"]))


def build_training_loss(
    config: dict[str, Any],
    *,
    grid_spacing: Sequence[float] | None = None,
    fixed_values: Mapping[str, Any] | None = None,
) -> pino.SemanticComposedLoss | transient.TransientStateLoss:
    """
    Build the unified semantic training loss from resolved configuration.

    Both tasks train the same group-weighted state loss. Supervised and
    physics-informed steady configurations return the same type and named
    component interface; the task contract owns the equation, continuity, and
    boundary formulations. The caller binds the Train scaling with
    ``set_scaling``. The loss computes on the device of its arguments; its only
    own state, the warmup position, stays on the host, where it is read.

    Parameters
    ----------
    config : dict[str, Any]
        Fully resolved task, loss, and physics configuration.
    grid_spacing : Sequence[float] | None, optional
        Physical grid spacing in metres, rows then columns, checked by the caller;
        required for physics.
    fixed_values : Mapping[str, Any] | None, optional
        Resolved ``scientific_fixed_values`` of the training Dataset's Sources; required for transient physics.

    Returns
    -------
    learning_losses_pino.SemanticComposedLoss | learning_losses_transient.TransientStateLoss
        Composition with a stable named-component interface.

    Raises
    ------
    TypeError
        If required resolved mappings have invalid types.
    ValueError
        If task physics, derivatives, weights, or crop settings contradict
        their registered semantic contracts, or a needed grid spacing or
        fixed value is missing.

    """
    from . import learning_losses_pino as pino  # noqa: PLC0415

    task = domain.tasks.registry.get_task(str(config["task"]))
    loss_config = config.get("loss")
    if not isinstance(loss_config, dict):
        msg = "Resolved config must contain a loss mapping."
        raise TypeError(msg)
    data_config = loss_config.get("data")
    physics_config = loss_config.get("physics")
    if not isinstance(data_config, dict) or not isinstance(physics_config, dict):
        msg = "Resolved loss config must contain data and physics mappings."
        raise TypeError(msg)
    data_loss = build_data_loss(task)

    if task.id == "transient_drying":
        from src.domain.physics import domain_physics_transient_drying as drying  # noqa: PLC0415

        from . import learning_losses_transient as transient  # noqa: PLC0415

        if physics_config.get("enabled") is False:
            return transient.TransientStateLoss(data_loss=data_loss, data_weight=float(data_config["weight"]))
        if fixed_values is None or grid_spacing is None:
            msg = "Transient physics needs the training Dataset's fixed physical values and the grid spacing."
            raise ValueError(msg)
        return transient.TransientPhysicsLoss(
            data_loss=data_loss,
            data_weight=float(data_config["weight"]),
            fixed=drying.drying_fixed_values(fixed_values),
            derivatives=domain.physics.derivatives.build_derivative_operator(str(physics_config["derivatives"]["kind"])),
            grid_spacing=(float(grid_spacing[0]), float(grid_spacing[1])),
            interior_crop=int(physics_config["interior_crop"]),
            time_scheme=str(physics_config["time_scheme"]),
            chi=int(physics_config["chi"]),
            start_h={model_step_hours(name) or math.nan: hour for name, hour in physics_config["start_h"].items()},  # the loss refuses NaN
            weights={term: _resolved_weight(config, f"{term}_weight") for term in TRANSIENT_PHYSICS_TERMS},
        )

    if physics_config["enabled"] and grid_spacing is None:
        msg = "Steady physics needs the grid spacing."
        raise ValueError(msg)
    task_physics = domain.tasks.registry.resolve_physics(task.physics.kind)
    derivatives_config = physics_config.get("derivatives")
    if not isinstance(derivatives_config, dict):
        msg = "loss.physics.derivatives must be a mapping."
        raise TypeError(msg)
    derivatives = domain.physics.derivatives.build_derivative_operator(str(derivatives_config["kind"]))
    return pino.SemanticComposedLoss(
        data_loss=data_loss,
        data_weight=float(data_config["weight"]),
        physics_enabled=bool(physics_config["enabled"]),
        physics_kind=task_physics.kind,
        input_fields=task.input_names,
        output_fields=task.output_names,
        boundary=task_physics.boundary,
        derivatives=derivatives,
        grid_spacing=None if grid_spacing is None else (float(grid_spacing[0]), float(grid_spacing[1])),
        interior_crop=int(physics_config["interior_crop"]),
        **{f"{term}_weight": _resolved_weight(config, f"{term}_weight") for term in STEADY_PHYSICS_TERMS},
    )
