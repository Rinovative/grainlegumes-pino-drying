"""Protect the two screening designs: files that match their design table, and a table that separates the effects.

Responsibilities:
  - Compare every factor level of design.csv with the value the named config trains with, and the folder with the table
  - Check that every config equals the maintained U-NO, with physics its twin, in everything but its factors and the mode
    ratio and curriculum that follow from its row
  - Check that every factor is balanced, that no main effect mixes with another one or with a two-factor interaction, and
    that the interactions the experiment plan expects lie in different columns

Design principles:
  - One reader per factor turns a merged config into the level the table shows
  - The design is checked on the levels of the table, never on the generator that wrote it

This module does NOT:
  - Admit the files or check their names, which the maintained-config tests do for every family
  - Build networks, start training or judge the levels
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from src.experiments.config import experiments_config_loader as loader
from src.experiments.tuning import experiments_tuning_search_space as search_space

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_LEARNING = Path(__file__).resolve().parents[2] / "configs/03_learning"
_TASKS = ("steady_flow", "transient_drying")
_FACTORIAL_RUNS = 32
_CENTRE_RUNS = 4
# The deeper of the two coarsening levels, which depend on the depth: 1/2 or 1/4 with 5 layers, 1/4 or 1/8 with 7.
_DEEP_COARSENING = {"5": "4", "7": "8"}
# The two-factor interactions the experiment plan expects, in both tasks and in each.
_IN_BOTH = (("lr", "k"), ("lr", "width"), ("lr", "physics"), ("modes", "data_loss"), ("modes", "width"), ("physics", "data_loss"))
_EXPECTED_INTERACTIONS = {
    "steady_flow": (
        *_IN_BOTH,
        ("lr", "weight_decay"),
        ("inlet_pressure", "coarsening"),
        ("width", "layers"),
    ),
    "transient_drying": (
        *_IN_BOTH,
        ("physics", "steps_h"),
        ("physics", "distance"),
        ("physics", "water_bound"),
        ("physics", "noise"),
        ("kinetics", "steps_h"),
        ("kinetics", "distance"),
        ("noise", "steps_h"),
    ),
}


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


# Factor -> the leaves it sets and how a merged config shows its level.
_READERS: dict[str, tuple[tuple[str, ...], Callable[[dict[str, Any]], object]]] = {
    "lr": (("optimizer.lr",), lambda c: c["optimizer"]["lr"]),
    "k": (("training.units_per_update",), lambda c: c["training"]["units_per_update"]),
    "modes": (("model.params.modes_y", "model.params.modes_x"), lambda c: f"{c['model']['params']['modes_y']}x{c['model']['params']['modes_x']}"),
    "width": (("model.params.hidden_channels",), lambda c: c["model"]["params"]["hidden_channels"]),
    "padding": (("model.params.domain_padding",), lambda c: c["model"]["params"]["domain_padding"]),
    "data_loss": (("loss.data.kind",), lambda c: c["loss"]["data"]["kind"]),
    "physics": (("loss.physics.enabled",), lambda c: "on" if c["loss"].get("physics", {}).get("enabled") else "off"),
    "weight_decay": (("optimizer.weight_decay",), lambda c: c["optimizer"]["weight_decay"]),
    "norm": (("model.params.norm",), lambda c: c["model"]["params"]["norm"] or "none"),
    "layers": (("model.params.n_layers",), lambda c: c["model"]["params"]["n_layers"]),
    "coarsening": (("model.params.uno_scalings",), lambda c: search_space.base_parameter_value(c, search_space.COARSENING_PATH)),
    "channel_mlp": (("model.params.channel_mlp_expansion",), lambda c: c["model"]["params"]["channel_mlp_expansion"]),
    "inlet_pressure": (("data.inlet_pressure",), lambda c: c["data"]["inlet_pressure"]),
    "flow_reference": (("data.flow_reference",), lambda c: c["data"]["flow_reference"]),
    "steps_h": (("data.time_steps_h",), lambda c: "+".join(f"{step:g}" for step in c["data"]["time_steps_h"])),
    "kinetics": (("model_inputs.kinetics",), lambda c: c["model_inputs"]["kinetics"]),
    "pressure": (("model_inputs.pressure",), lambda c: _yes_no(c["model_inputs"]["pressure"])),
    "distance": (("model_inputs.equilibrium_distance",), lambda c: _yes_no(c["model_inputs"]["equilibrium_distance"])),
    "noise": (("training.a0.start_state_noise",), lambda c: c["training"]["a0"]["start_state_noise"]),
    "water_bound": (("model.nonnegative_water",), lambda c: _yes_no(c["model"]["nonnegative_water"])),
    "seed": (("run.seed",), lambda c: c["run"]["seed"]),
}


def _table(task: str) -> list[dict[str, str]]:
    """Return the rows of one design table."""
    with (_LEARNING / task / "experiments/screening/design.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _factors(rows: list[dict[str, str]]) -> list[str]:
    """Return the design columns of a table, the seed included."""
    return [name for name in rows[0] if name not in {"row", "config", "centre"}]


def _leaves(node: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return every leaf by its dotted path."""
    leaves: dict[str, Any] = {}
    for key, value in node.items():
        leaves |= _leaves(value, f"{prefix}{key}.") if isinstance(value, dict) else {f"{prefix}{key}": value}
    return leaves


def _maintained(task: str, name: str) -> dict[str, Any]:
    """Return the leaves of a task's maintained U-NO (``uno``) or of its physics-informed twin (``pi-uno``)."""
    (path,) = (_LEARNING / task / "experiments/architecture_comparison").glob(f"{name}_m*.yaml")
    return _leaves(loader.load_authored_config(path))


def _with_what_follows(maintained: dict[str, Any], row: dict[str, str]) -> dict[str, Any]:
    """
    Return the maintained leaves with the two settings that follow from a row's levels.

    96 modes on an eighth of the grid keep the 32 rows it has without padding as inner modes, and B's horizons are whole
    calls of the longest model step at equally spaced milestones.
    """
    leaves = dict(maintained)
    if (row["modes"], row.get("coarsening")) == ("96x96", "8"):
        leaves["model.params.mode_ratio"] = 32 / 96
    if "steps_h" in row:
        longest = max(float(step) for step in row["steps_h"].split("+"))
        horizons = [hours for hours in maintained["training.b.curriculum.lengths_h"] if hours % longest == 0]
        leaves["training.b.curriculum.lengths_h"] = horizons
        leaves["training.b.curriculum.milestone_fractions"] = [index / len(horizons) for index in range(len(horizons))]
    return leaves


def _same_level(shown: str, value: object) -> bool:
    """Compare a table entry with a config value, numbers by value."""
    return float(shown) == float(value) if isinstance(value, (int, float)) else shown == value


def _in_different_columns(columns: np.ndarray) -> bool:
    """Return whether the -1 and +1 columns are pairwise orthogonal, so that no two are equal, opposite or partly mixed."""
    return bool((columns.T @ columns == _FACTORIAL_RUNS * np.eye(columns.shape[1], dtype=int)).all())


@pytest.mark.parametrize("task", _TASKS)
def test_every_screening_config_trains_the_levels_of_its_design_row(task: str) -> None:
    """
    The folder holds exactly the table's configs: each trains its row's levels and otherwise the maintained U-NO.

    A row with physics takes the whole physics block of the physics-informed twin; the mode ratio and B's curriculum have
    exactly the value that follows from the row.
    """
    folder = _LEARNING / task / "experiments/screening"
    rows = _table(task)
    factors = _factors(rows)
    set_by_factors = {path for name in factors for path in _READERS[name][0]}
    maintained = {"off": _maintained(task, "uno"), "on": _maintained(task, "pi-uno")}
    for row in rows:
        config = loader.load_authored_config(folder / f"{row['config']}.yaml")
        # The centre runs share one file; --seed tells them apart.
        read = [name for name in factors if name != "seed" or row["centre"] == "no"]
        assert [name for name in read if not _same_level(row[name], _READERS[name][1](config))] == [], row["row"]
        actual, expected = _leaves(config), _with_what_follows(maintained[row["physics"]], row)
        others = {path: actual[path] for path in actual.keys() - set_by_factors}
        assert others == {path: expected[path] for path in expected.keys() - set_by_factors}, row["row"]

    assert {path.name for path in folder.glob("*.yaml")} == {f"{row['config']}.yaml" for row in rows}


@pytest.mark.parametrize("task", _TASKS)
def test_the_design_is_balanced_and_of_resolution_four(task: str) -> None:
    """
    Each factor is low and high 16 times, and every main effect is orthogonal to the others and to every product of two factors.

    The interactions the plan expects lie in different columns, so none of them hides another.
    """
    rows = _table(task)
    factorial = [row for row in rows if row["centre"] == "no"]
    centre = [row for row in rows if row["centre"] == "yes"]
    names = _factors(rows)
    columns = []
    for name in names:
        levels = [row[name] for row in factorial]
        if name == "coarsening":
            levels = [str(row[name] == _DEEP_COARSENING[row["layers"]]) for row in factorial]
        assert len(set(levels)) == 2, name
        columns.append([1 if level == levels[0] else -1 for level in levels])
    design = np.array(columns).T
    products = np.array([design[:, a] * design[:, b] for a, b in itertools.combinations(range(design.shape[1]), 2)]).T
    interactions = np.array([design[:, names.index(a)] * design[:, names.index(b)] for a, b in _EXPECTED_INTERACTIONS[task]]).T

    assert len({row["config"] for row in factorial}) == len(factorial) == _FACTORIAL_RUNS
    assert not design.sum(axis=0).any()
    assert _in_different_columns(design)
    assert not (design.T @ products).any()
    assert _in_different_columns(interactions)
    assert len({row["config"] for row in centre}) == 1
    assert len({row["seed"] for row in centre}) == len(centre) == _CENTRE_RUNS
