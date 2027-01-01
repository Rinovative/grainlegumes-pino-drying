"""Build compact artificial configuration requests owned by the tests.

Responsibilities:
  - Build steady and drying training requests and write temporary YAML files
  - Build a complete enabled transient physics-loss block
  - Derive the in-memory test-owned config source named like a request's model label and resolve requests with it

Design principles:
  - Each builder returns explicit test-owned values independently of production experiment files
  - Resolution helpers only supply the source; the production loader owns every other decision

This module does NOT:
  - Allocate runs or start training
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml

from src.experiments.config import experiments_config_defaults as config_defaults
from src.experiments.config import experiments_config_loader as config_loader
from src.experiments.config import experiments_config_naming as config_naming

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

TEST_FAMILY = "tests"


def direct_config(
    *,
    model_kind: str = "fno",
    physics_enabled: bool = False,
    device: str = "cpu",
    wandb_mode: str = "disabled",
    workflow: str = "train",
) -> dict[str, Any]:
    """Return a complete, artificial direct-training request owned by the tests."""
    if model_kind == "fno":
        model_params: dict[str, Any] = {
            "n_modes": [4, 5],
            "hidden_channels": 8,
            "n_layers": 2,
            "positional_embedding": None,
            "domain_padding": 0.1,
        }
    elif model_kind == "uno":
        model_params = {
            "modes_x": 4,
            "modes_y": 5,
            "hidden_channels": 8,
            "halvings": 1,
            "middle_layers": 2,
            "end_layers": False,
            "mode_ratio": 0.5,
            "positional_embedding": None,
            "domain_padding": 0.1,
        }
    else:
        message = f"Unsupported synthetic model kind: {model_kind!r}"
        raise ValueError(message)

    physics: dict[str, Any] = {"enabled": False}
    if physics_enabled:
        physics = {
            "enabled": True,
            "derivatives": {"kind": "physical"},
            "interior_crop": 1,
            "momentum_weight": {
                "target": 2.0e-3,
                "warmup": {"kind": "linear", "budget_share": 0.5},
            },
            "continuity_weight": {
                "target": 4.0e-3,
                "warmup": {"kind": "linear", "budget_share": 0.5},
            },
            "boundary_weight": {
                "target": 3.0e-3,
                "warmup": {"kind": "linear", "budget_share": 0.5},
            },
        }

    return {
        "task": "steady_flow",
        "run": {
            "seed": 17,
            "deterministic": True,
            "device": device,
        },
        "data": {
            "train_dataset": "synthetic_train",
            "material_ood_datasets": ["synthetic_ood"],
            "train_subset": None,
            "evaluation_batch_size": 2,
            "num_workers": 0,
            "pin_memory": True,
            "persistent_workers": False,
            "spatial_stride": 1,
            "coarse_shares": None,
            "flow_reference": "pressure",
            "mirror": False,
        },
        "model": {"kind": model_kind, "params": model_params},
        "loss": {
            "data": {"weight": 1.0},
            "physics": physics,
        },
        "evaluation": {"objective": {"id": "normalized_group_macro_rmse"}},
        "optimizer": {"kind": "adamw", "lr": 1.0e-3, "weight_decay": 0.0, "betas": [0.9, 0.999], "second_moment_floor": 1.0e-6},
        "scheduler": {"kind": "cosine"},
        "training": {
            "length": 6,
            "units_per_update": 2,
            "memory_batch": 2,
            "weight_average": None,
        },
        "tracking": {
            "wandb": {
                "mode": wandb_mode,
                "workflow": workflow,
                "monitor": {"max_cases": 2},
            }
        },
    }


def _transient_model_params(model_kind: str) -> dict[str, Any]:
    """Return the tiny test-owned transient architecture parameters."""
    if model_kind == "fno":
        return {
            "n_modes": [4, 5],
            "hidden_channels": 8,
            "n_layers": 2,
            "lifting_channel_ratio": 2,
            "projection_channel_ratio": 2,
            "fno_skip": "linear",
            "channel_mlp_skip": "soft-gating",
            "implementation": "factorized",
            "positional_embedding": None,
            "domain_padding": 0.1,
        }
    if model_kind == "rno":
        return {
            "n_modes": [4, 5],
            "hidden_channels": 8,
            "n_layers": 2,
            "candidate_activation": "tanh",
            "rno_skip": False,
            "lifting_channel_ratio": 2,
            "projection_channel_ratio": 2,
            "channel_mlp_skip": "soft-gating",
            "fno_skip": "linear",
            "return_sequences": False,
            "positional_embedding": None,
            "domain_padding": 0.1,
        }
    if model_kind in {"uno", "urno"}:
        return {
            "modes_x": 4,
            "modes_y": 5,
            "hidden_channels": 8,
            "halvings": 1,
            "middle_layers": 2,
            "end_layers": False,
            "mode_ratio": 0.5,
            "positional_embedding": None,
            "domain_padding": 0.1,
        }
    message = f"Unsupported synthetic transient model kind: {model_kind!r}"
    raise ValueError(message)


def transient_config(*, model_kind: str = "fno", seed: int = 17) -> dict[str, Any]:
    """Return a complete, artificial drying request of 24 transitions, half of them in its rollout part of 4 h windows."""
    recurrent = model_kind in {"rno", "urno"}
    return {
        "task": "transient_drying",
        "run": {
            "seed": seed,
            "deterministic": True,
            "device": "cpu",
        },
        "data": {
            "train_dataset": "synthetic_transient_train",
            "material_ood_datasets": ["synthetic_transient_ood"],
            "train_subset": None,
            "evaluation_batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "spatial_stride": 1,
            "coarse_shares": None,
            "mirror": False,
            "time_steps_h": [1.0],
            "time_step_shares": None,
        },
        "model_inputs": {"pressure": True, "equilibrium_distance": False, "kinetics": "drawn"},
        "temporal": {
            "sampling": {"mode": "trajectory", "rollout_length_h": 4.0} if recurrent else {"mode": "one_step_transition"},
            "temporal_conditioning": {"kind": "none"},
        },
        "loss": {
            "data": {"weight": 1.0},
            "physics": {"enabled": False},
        },
        "evaluation": {
            "objective": {
                "id": "normalized_drying_group_macro_rmse",
            }
        },
        "optimizer": {"kind": "adamw", "lr": 1.0e-3, "weight_decay": 0.0},
        "scheduler": {"kind": "cosine"},
        "tracking": {
            "wandb": {
                "mode": "disabled",
                "workflow": "train",
                "monitor": {"enabled": False, "max_cases": 1},
            }
        },
        "model": {
            "kind": model_kind,
            "output": "increment",
            "nonnegative_water": False,
            "params": _transient_model_params(model_kind),
        },
        "training": {
            "length": 24,
            "normal_share": 0.5,
            "units_per_update": 4,
            "memory_batch": 2,
            "weight_average": None,
            "start_state_noise": 0.0,
            "rollout": {"length_h": 4.0, "lr_scale": 1.0, "memory_batch": 1},
        },
    }


def transient_physics(
    *, targets: Mapping[str, float] | None = None, warmup_share: float = 0.5, time_scheme: str = "trapezoid", start_h: float = 0.0
) -> dict[str, Any]:
    """Return a complete enabled transient ``loss.physics`` block: test-owned targets (0.5 unless given), ``start_h`` at steps 1, 2 and 4 h."""
    weights = {"heat": 0.5, "vapour": 0.5, "surface_water": 0.5, "internal_water": 0.5, "total_water": 0.5, "boundary": 0.5, **(targets or {})}
    return {
        "enabled": True,
        "derivatives": {"kind": "physical"},
        "interior_crop": 1,
        "time_scheme": time_scheme,
        "chi": 1,
        "start_h": dict.fromkeys(("dt_1", "dt_2", "dt_4"), start_h),
        **{f"{term}_weight": {"target": target, "warmup": {"kind": "linear", "budget_share": warmup_share}} for term, target in weights.items()},
    }


def source_for(raw: Mapping[str, Any]) -> config_naming.ConfigSource:
    """Return the in-memory test-family source named like the file ``write_config`` writes for the request.

    That name is the model label and the learning rate, the two leaves such a file sets. A source without
    its file is not name-checked. A request too incomplete to label gets a placeholder source.
    """
    task = raw.get("task")
    try:
        effective = config_loader.deep_merge(config_defaults.get_task_defaults(str(task)), raw)
        name = config_naming.config_name(effective, {"model": raw["model"], "optimizer": {"lr": raw["optimizer"]["lr"]}})
        return config_naming.ConfigSource(str(task), TEST_FAMILY, name)
    except (KeyError, TypeError, ValueError):
        return config_naming.ConfigSource(str(task), TEST_FAMILY, "unlabelled")


def resolve(raw: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Resolve a test request under its test-family source."""
    return config_loader.resolve_config(raw, source=source_for(raw), **kwargs)


def resolve_file(path: Path) -> dict[str, Any]:
    """Load and resolve one experiment YAML under the source its path names."""
    return config_loader.resolve_config(config_loader.load_authored_config(path), source=config_naming.config_source_from_path(path))


def write_config(directory: Path, payload: Mapping[str, Any], *, canonical_root: Path | None = None, family: str = TEST_FAMILY) -> Path:
    """Write an executable request as a maintained config below ``canonical_root`` (default ``directory``).

    The request lands in that root's canonical ``configs/03_learning/<task>/`` tree: a task ``base.yaml``
    with everything except the model and the learning rate, and an ``experiments/<family>/`` file that
    sets only these two, named after them as the loader requires of every config file.
    """
    source = source_for(payload)
    tree = (directory if canonical_root is None else canonical_root) / "configs" / "03_learning" / source.task
    shared = {key: value for key, value in payload.items() if key not in {"task", "model"}}
    shared["optimizer"] = {key: value for key, value in payload["optimizer"].items() if key != "lr"}
    write_yaml(tree / "base.yaml", shared)
    authored = {"model": payload["model"], "optimizer": {"lr": payload["optimizer"]["lr"]}}
    return write_yaml(tree / "experiments" / family / f"{source.name}.yaml", {"task": source.task, "base": "../../base.yaml", **authored})


def write_yaml(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write one test-owned YAML request and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(payload), sort_keys=False), encoding="utf-8")
    return path
