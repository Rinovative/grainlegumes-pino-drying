"""Define generic runtime defaults around task-owned semantic contracts.

Responsibilities:
  - Provide the code defaults of the keys a task's base.yaml does not state
  - Own the W&B entity, the project of each task, the tag limit and the workflow labels

Design principles:
  - A value stated in a task's base.yaml has one authority: the config chain, never a code default
  - Task-fixed scientific semantics come exclusively from the registered TaskSpec
  - Runtime defaults remain independent of concrete task field names

This module does NOT:
  - Parse or strictly validate user config. ``experiments.config.loader`` owns admission
  - Construct models, losses, metrics, or physics. Their registries own construction
  - Define dataset storage schemas or lifecycle behavior
"""

from __future__ import annotations

from typing import Any

from src import domain

RUN_DEFAULTS: dict[str, Any] = {"revision": None}

PHYSICS_LOSS_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "derivatives": {"kind": "physical"},
    "interior_crop": 2,
    "momentum_weight": {
        "target": 1.0,
        "warmup": {"kind": "linear", "budget_share": 1 / 12},
    },
    "continuity_weight": {
        "target": 1.0e3,
        "warmup": {"kind": "linear", "budget_share": 1 / 12},
    },
    "boundary_weight": {
        "target": 1.0e2,
        "warmup": {"kind": "linear", "budget_share": 1 / 12},
    },
}

WANDB_ENTITY = "Rinovative-Hub"
WANDB_TASK_PROJECTS = {
    "steady_flow": "grainlegumes-pino-airflow",
    "transient_drying": "grainlegumes-pino-drying",
}
WANDB_MAX_TAGS = 2
WANDB_WORKFLOWS = (
    "train",
    "optuna_trial",
    "tracking_validation",
)


def get_task_defaults(task_id: str) -> dict[str, Any]:
    """
    Project one registered task into generic experiment defaults.

    Parameters
    ----------
    task_id : str
        Exact registered task identifier.

    Returns
    -------
    dict[str, Any]
        Serializable defaults of the keys the task's base.yaml does not state.

    Raises
    ------
    ValueError
        If `task_id` is not registered.

    """
    domain.tasks.registry.get_task(task_id)
    if task_id == "transient_drying":
        return {
            "run": dict(RUN_DEFAULTS),
            "data": {"pin_memory": True},
            "temporal": {"sampling": {"mode": "one_step_transition"}},
            "optimizer": {"betas": [0.9, 0.999], "second_moment_floor": 1.0e-6},
            "training": {
                "stage": "a",
                "comparison_arm": "a0",
                "teacher_handoff": None,
            },
        }
    return {
        "run": dict(RUN_DEFAULTS),
        "loss": {"physics": dict(PHYSICS_LOSS_DEFAULTS)},
        "tracking": {"wandb": {"monitor": {"enabled": True, "max_cases": 4}}},
    }
