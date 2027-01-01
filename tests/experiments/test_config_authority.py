"""Protect the one-authority layout of the maintained learning configurations.

Responsibilities:
  - Check that every physics-informed config names its derivative backend
  - Check that no code default holds a leaf of a task's base.yaml

Design principles:
  - Only the layout of the maintained files is checked, never their scientific values
  - Each check reads the YAML text, so a failing path names the file and the key

This module does NOT:
  - Resolve configs or exercise the loader
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from src.experiments.config import experiments_config_defaults as config_defaults

if TYPE_CHECKING:
    from collections.abc import Iterator

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
_LEARNING = _CONFIGS / "03_learning"
_TASKS = ("steady_flow", "transient_drying")
_IDENTITY_KEYS = ("task", "base")


def _load(path: Path) -> dict[str, Any]:
    """Return one YAML mapping."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _leaves(node: Any, prefix: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Yield every key path whose value is a scalar, a list or an empty mapping."""
    if isinstance(node, dict) and node:
        for key, value in node.items():
            yield from _leaves(value, (*prefix, str(key)))
    else:
        yield prefix, node


def _base_leaves(task: str) -> dict[tuple[str, ...], Any]:
    """Return the leaves of one task's base.yaml."""
    return dict(_leaves(_load(_LEARNING / task / "base.yaml")))


def _authored(task: str) -> list[tuple[str, dict[str, Any]]]:
    """Return name and the authored settings of every network and the physics loss."""
    blocks = []
    for path in (path for pattern in ("networks/*.yaml", "physics.yaml") for path in sorted((_LEARNING / task).glob(pattern))):
        stated = {key: value for key, value in _load(path).items() if key not in _IDENTITY_KEYS}
        blocks.append((path.relative_to(_LEARNING / task).as_posix(), stated))
    return blocks


def _has_path(mapping: dict[str, Any], dotted: str) -> bool:
    """Return whether a dotted key path exists in a nested mapping."""
    node: Any = mapping
    for token in dotted.split("."):
        if not isinstance(node, dict) or token not in node:
            return False
        node = node[token]
    return True


def test_physics_informed_configs_state_their_derivative_backend() -> None:
    """The __fd or __spec of a run's model label promises a backend, so the file states it instead of leaving it to a default."""
    physics_informed = []
    for name, block in _authored("steady_flow"):
        physics = block.get("loss", {}).get("physics", {})
        if physics.get("enabled") is True:
            physics_informed.append(name)
            assert physics.get("derivatives", {}).get("kind") is not None, name

    assert physics_informed


@pytest.mark.parametrize("task", _TASKS)
def test_code_defaults_hold_no_leaf_the_base_states(task: str) -> None:
    """One authority per value: the code defaults hold no leaf of the task's base.yaml."""
    defaults = config_defaults.get_task_defaults(task)

    assert [".".join(path) for path in _base_leaves(task) if _has_path(defaults, ".".join(path))] == []
