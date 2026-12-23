"""Build semantic supervised and physics-informed loss compositions.

Responsibilities:
  - Resolve the semantic data-loss identifiers shared by both tasks
  - Own the transient physics term names and admitted time schemes
  - Build the task's group-weighted state loss with its error terms and, for H1, its physical grid
  - Build one named composition interface for supervised and physics training
  - Own the rule whether a stage's physics weights ramp over their warm-up and how many passes its budget share is, for
    the loss and its startup report

Design principles:
  - Resolved semantic identifiers select implementations without exposing class names
  - Construction is explicit, task-aware, and placed on the caller-selected device
  - One state-loss definition and one config shape serve both tasks
  - B and A1 continue A0's training, so their physics weights apply their targets without a warm-up

This module does NOT:
  - Define task contracts, error terms or the steady physics choices. ``domain.tasks`` owns them
  - Read the fixed physical values; the caller passes the training Dataset's recorded ones
  - Implement derivatives, equations, residuals, or diagnostics. ``domain.physics`` does
  - Define evaluation metrics or dataset aggregation. ``learning.metrics`` does
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from src import domain

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch

    from . import learning_losses_pino as pino
    from . import learning_losses_state as state
    from . import learning_losses_transient as transient
    from . import learning_losses_warmup as warmup

DATA_LOSS_KINDS: tuple[str, ...] = ("h1", "mse")
# The transient physics terms in name order (config weights ``<term>_weight``) and the admitted time discretizations.
TRANSIENT_PHYSICS_TERMS: tuple[str, ...] = ("heat", "vapour", "surface_water", "internal_water", "total_water", "boundary")
TRANSIENT_TIME_SCHEMES: tuple[str, ...] = ("trapezoid", "backward_euler")


def resolve_data_loss_kind(kind: str) -> str:
    """Return an exact semantic data-loss identifier or raise naming the admitted ones."""
    if kind not in DATA_LOSS_KINDS:
        msg = f"Unknown loss identifier {kind!r}. Available losses: {', '.join(DATA_LOSS_KINDS)}."
        raise ValueError(msg)
    return kind


def build_data_loss(task: domain.tasks.spec.TaskSpec, kind: str, *, grid_spacing: Sequence[float] | None = None) -> state.StateErrorLoss:
    """
    Build the group-weighted state loss of one task.

    Parameters
    ----------
    task : domain.tasks.spec.TaskSpec
        Task whose error terms weight the state fields in metric-field order.
    kind : str
        ``"mse"`` or ``"h1"``.
    grid_spacing : Sequence[float] | None, optional
        Physical grid spacing in metres, rows then columns; required for ``"h1"``.

    Returns
    -------
    learning_losses_state.StateErrorLoss
        Unweighted state loss of Train-scaled states.

    """
    from . import learning_losses_state as state  # noqa: PLC0415

    return state.StateErrorLoss(
        kind=cast("state.StateLossKind", resolve_data_loss_kind(kind)),
        terms=task.error_terms,
        fields=task.metric_names,
        grid_spacing=grid_spacing,
    )


def physics_warmup_epochs(config: Mapping[str, Any], name: str) -> float:
    """
    Return the warm-up of one physics weight in passes over the full Train set: its share of the stage budget.

    Transient B and A1 continue A0, whose weights have ramped already, so they have none and start at the target.
    """
    if config["task"] == "transient_drying" and config["training"]["teacher_handoff"] is not None:
        return 0.0
    return float(config["loss"]["physics"][name]["warmup"]["budget_share"]) * int(config["training"]["budget_epochs"])


def _resolved_weight(config: dict[str, Any], name: str) -> warmup.LinearWarmup:
    """
    Build one validated linear warmup from a resolved config's physics-weight node.

    Missing mappings, unknown warmup kinds, and malformed scalar values fail at
    the semantic weight name instead of silently producing a schedule. The
    returned object owns non-negative target and epoch validation. A stage that
    continues A0 applies its target at once.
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
    return warmup.LinearWarmup(target=float(weight["target"]), epochs=physics_warmup_epochs(config, name))


def build_training_loss(
    config: dict[str, Any],
    *,
    device: torch.device,
    grid_spacing: Sequence[float] | None = None,
    fixed_values: Mapping[str, Any] | None = None,
) -> pino.SemanticComposedLoss | transient.TransientStateLoss:
    """
    Build the unified semantic training loss from resolved configuration.

    Both tasks train the same group-weighted state loss. Supervised and
    physics-informed steady configurations return the same type and named
    component interface; the task contract owns the equation, continuity, and
    boundary formulations. The caller supplies the already resolved concrete
    runtime device and binds the Train scaling with ``set_scaling``. This factory
    never performs availability fallback.

    Parameters
    ----------
    config : dict[str, Any]
        Fully resolved task, loss, and physics configuration.
    device : torch.device
        Concrete CPU or CUDA device selected by the service boundary.
    grid_spacing : Sequence[float] | None, optional
        Physical grid spacing in metres, rows then columns; required when the
        data loss is ``h1`` and for transient physics.
    fixed_values : Mapping[str, Any] | None, optional
        Resolved ``scientific_fixed_values`` of the training Dataset's Sources; required for transient physics.

    Returns
    -------
    learning_losses_pino.SemanticComposedLoss | learning_losses_transient.TransientStateLoss
        Device-bound composition with a stable named-component interface.

    Raises
    ------
    TypeError
        If the device or required resolved mappings have invalid types.
    ValueError
        If task physics, derivatives, weights, or crop settings contradict
        their registered semantic contracts.

    """
    import torch  # noqa: PLC0415

    from . import learning_losses_pino as pino  # noqa: PLC0415

    if not isinstance(device, torch.device) or device.type not in {"cpu", "cuda"}:
        msg = f"Loss construction requires one concrete CPU or CUDA torch.device, got {device!r}."
        raise TypeError(msg)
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
    data_loss = build_data_loss(task, str(data_config["kind"]), grid_spacing=grid_spacing)

    if task.id == "transient_drying":
        from src.domain.physics import domain_physics_transient_drying as drying  # noqa: PLC0415

        from . import learning_losses_transient as transient  # noqa: PLC0415

        if physics_config.get("enabled") is False:
            return transient.TransientStateLoss(data_loss=data_loss, data_weight=float(data_config["weight"])).to(device)
        if fixed_values is None or grid_spacing is None:
            msg = "Transient physics needs the training Dataset's fixed physical values and the grid spacing."
            raise ValueError(msg)
        physics_loss = transient.TransientPhysicsLoss(
            data_loss=data_loss,
            data_weight=float(data_config["weight"]),
            fixed=drying.drying_fixed_values(fixed_values),
            derivatives=domain.physics.derivatives.build_derivative_operator(str(physics_config["derivatives"]["kind"])),
            grid_spacing=(float(grid_spacing[0]), float(grid_spacing[1])),
            interior_crop=int(physics_config["interior_crop"]),
            time_scheme=str(physics_config["time_scheme"]),
            chi=int(physics_config["chi"]),
            start_h=float(physics_config["start_h"]),
            weights={term: _resolved_weight(config, f"{term}_weight") for term in TRANSIENT_PHYSICS_TERMS},
        )
        return physics_loss.to(device)

    task_physics = domain.tasks.registry.resolve_physics(task.physics.kind)
    derivatives_config = physics_config.get("derivatives")
    if not isinstance(derivatives_config, dict):
        msg = "loss.physics.derivatives must be a mapping."
        raise TypeError(msg)
    derivatives = domain.physics.derivatives.build_derivative_operator(str(derivatives_config["kind"]))
    steady_loss = pino.SemanticComposedLoss(
        data_loss=data_loss,
        data_weight=float(data_config["weight"]),
        physics_enabled=bool(physics_config["enabled"]),
        physics_kind=task_physics.kind,
        input_fields=task.input_names,
        output_fields=task.output_names,
        boundary=task_physics.boundary,
        derivatives=derivatives,
        momentum_weight=_resolved_weight(config, "momentum_weight"),
        continuity_weight=_resolved_weight(config, "continuity_weight"),
        boundary_weight=_resolved_weight(config, "boundary_weight"),
        interior_crop=int(physics_config["interior_crop"]),
    )
    return steady_loss.to(device)
