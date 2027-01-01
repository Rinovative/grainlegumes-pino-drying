"""Protect the search space of each task and the config that a draw from it becomes.

Responsibilities:
  - Resolve every start draw of every architecture, with and without physics loss, through the config loader
  - Check each rule from a draw to a config: shares, terms, windows, modes, equal computing time and arbitrary bounds
  - Check that every maintained network is the reference network of the pilot
  - Check the order in speed of the drawn networks of the pilot and what lies beyond a bound
  - Check that a mistake in the file is refused by the name of its place

Design principles:
  - The maintained files are the input, because they must hold together; their numbers are never asserted
  - A rule is checked on hand-written draws, and a bound on ranges of this module, so another range cannot change what a test means

This module does NOT:
  - Train, sample with a study's own sampler or read a Dataset
"""

from __future__ import annotations

import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import optuna
import pytest
import yaml

from src import common
from src.experiments.config import experiments_config_loader as loader
from src.experiments.config import experiments_config_naming as naming
from src.experiments.tuning import experiments_tuning_space as spaces

if TYPE_CHECKING:
    from collections.abc import Callable

_CONFIGS = Path(__file__).resolve().parents[2] / "configs/03_learning"
_FLOW, _DRYING = "steady_flow", "transient_drying"
_BASE_SEED = yaml.safe_load((_CONFIGS / _FLOW / "base.yaml").read_text(encoding="utf-8"))["run"]["seed"]
_FAMILIES = [(_FLOW, "fno"), (_FLOW, "uno"), *((_DRYING, family) for family in ("fno", "uno", "rno", "urno"))]
_SPACES = {task: spaces.load_search_space(task) for task in (_FLOW, _DRYING)}
_ONE_GRID = {"grid_1": 1, "grid_2": 0, "grid_5": 0, "grid_10": 0}
_ONE_STEP = {"step_1": 1, "step_2": 0, "step_4": 0, "step_8": 0}
_SHAPE = {"width": 32, "layers": 4, "halvings": 1, "middle_layers": 2, "end_layers": False, "lr": 1e-3, "update": 3, "memory_window": 4}
_SHAPE |= {"rollout_share": 0, "rollout_length": 4}

# Ranges of the drying U-NO and a draw of every name of them that lies on none of their arbitrary bounds with an effect.
_COUNT = spaces.Range(low=0, high=4, step=1)
_TERMS = ("heat", "surface_water", "internal_water", "boundary")
_RANGES = {
    "width": spaces.Range(low=16, high=64, step=8),
    "modes": spaces.Range(low=6, high=64, step=1, log=True),
    "lr": spaces.Range(low=1e-4, high=1e-2, log=True),
    "halvings": spaces.Range(low=1, high=2, step=1, fixed=("low", "high")),
    "middle_layers": spaces.Range(low=1, high=3, step=1, fixed=("low",)),
    "end_layers": spaces.Range(values=(False, True)),
    "update": spaces.Range(low=3, high=7, step=1),
    **dict.fromkeys(("grid_1", "grid_2", "grid_5", "grid_10", "step_1", "step_2", "step_4"), _COUNT),
    "step_8": replace(_COUNT, fixed=("low", "high")),
    "rollout_share": spaces.Range(low=0, high=6, step=1, fixed=("low",)),
    "rollout_length": spaces.Range(low=2, high=12, step=1),
    **{f"{term}_on": spaces.Range(values=(True, False)) for term in _TERMS},
    **{f"{term}_weight": spaces.Range(low=0.01, high=100.0, log=True) for term in _TERMS},
}
_CALM = {"width": 40, "modes": 12, "lr": 1e-3, "halvings": 2, "middle_layers": 2, "end_layers": True, "update": 5, **_ONE_STEP, "step_8": 4}
_CALM |= {**_ONE_GRID, "grid_1": 4, "rollout_share": 0, "rollout_length": 12, **{f"{term}_on": False for term in _TERMS}}
_CALM |= {**{f"{term}_weight": 1.0 for term in _TERMS}, "heat_on": True, "surface_water_weight": 100.0}  # an unused weight on a bound


def _config(task: str, family: str, values: dict[str, Any], *, physics: bool = False, length_share: float = 0.125) -> dict[str, Any]:
    """Return the authored config of one draw."""
    return spaces.experiment(_SPACES[task], family, values, physics=physics, length_share=length_share, seed=3, train_dataset="data")


def _resolved(task: str, config: dict[str, Any]) -> dict[str, Any]:
    """Resolve an authored config through the loader."""
    source = naming.ConfigSource(task, "search", "draw")
    return loader.resolve_config(loader.apply_authored_base(config, origin=_SPACES[task].path), source=source)


def _draw(task: str = _DRYING, family: str = "uno", **changes: Any) -> dict[str, Any]:
    """Return a draw of a small network with only the full grid and the 1 h step, changed where a test says so."""
    start = {name: _SHAPE.get(name, value) for name, value in spaces.start_draws(_SPACES[task], family)[0].items()}
    return {**start, **_ONE_GRID, "modes": 8, **(_ONE_STEP if task == _DRYING else {}), **changes}


def _bounded() -> spaces.SearchSpace:
    """Return the drying space whose U-NO has the ranges of this module, so the bounds of the file can move."""
    return replace(_SPACES[_DRYING], parts={1: {"uno": _RANGES}, 2: {"uno": {}}})


def test_every_start_draw_resolves_and_lies_in_its_ranges() -> None:
    """Both studies of every architecture can train each of their common start draws, and one whose coarse grid is no multiple of its finest."""
    failures = []
    for task, family in _FAMILIES:
        space = _SPACES[task]
        for index, values in enumerate(spaces.start_draws(space, family)):
            assert all(space.ranges(family)[name].holds(value) for name, value in values.items())
            for physics in (False, True):
                try:
                    _resolved(task, _config(task, family, values, physics=physics, length_share=float(space.trials["length_share"])))
                except ValueError as error:
                    failures.append(f"{task} {family} {index} physics={physics}: {error}")

    assert failures == []
    skipping = _resolved(_DRYING, _config(_DRYING, "uno", _draw(grid_1=0, grid_2=1, grid_5=1)))["data"]
    assert (skipping["spatial_stride"], skipping["coarse_shares"]) == (2, {"stride_5": 0.5})


@pytest.mark.parametrize(("task", "family"), _FAMILIES)
def test_a_trial_is_asked_for_both_parts_and_its_config_resolves(task: str, family: str) -> None:
    """Optuna accepts every range, the study without physics loss is asked no physics name, and part 2 settings reach the config."""
    space, trial = _SPACES[task], optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5)).ask()
    supervised = spaces.suggest(trial, space, family, physics=False, part=1)
    informed = spaces.suggest(trial, space, family, physics=True, part=1)
    values = {**informed, **spaces.suggest(trial, space, family, physics=True, part=2)}

    chosen = values | _ONE_GRID | {"scheduler": "reduce_on_plateau", "physics_warmup": 0.25, "boundary_on": True}
    resolved = _resolved(task, _config(task, family, chosen, physics=True))

    assert set(values) == set(space.ranges(family))
    assert informed.keys() - supervised.keys() == {name for name in informed if name.endswith(("_on", "_weight"))}
    assert resolved["optimizer"]["weight_decay"] == values["weight_decay"]
    assert resolved["scheduler"]["kind"] == "reduce_on_plateau"
    assert resolved["loss"]["physics"]["boundary_weight"]["warmup"]["budget_share"] == 0.25


def test_draws_of_the_same_training_give_the_same_config() -> None:
    """Weights count relative to each other, all 0 means all equal, and a value without effect changes nothing."""
    plain = _config(_DRYING, "uno", _draw(grid_1=0, step_1=2, step_4=2, rollout_share=0))
    same = _draw(grid_1=3, grid_2=3, grid_5=3, grid_10=3, step_1=1, step_4=1, rollout_share=0, rollout_length=7, heat_on=False, heat_weight=50.0)

    assert _config(_DRYING, "uno", same) == plain
    assert plain["data"]["coarse_shares"] == {"stride_2": 0.25, "stride_5": 0.25, "stride_10": 0.25}
    assert plain["data"]["time_step_shares"] == {"dt_1": 0.5, "dt_4": 0.5}


def test_a_grid_too_coarse_for_the_modes_has_no_share() -> None:
    """The network trains on the grids it fits on, and on all of these when only the others were drawn."""
    both, unfit = (_config(_FLOW, "fno", _draw(_FLOW, "fno", modes=60, grid_1=weight, grid_10=4))["data"] for weight in (1, 0))

    assert (both["spatial_stride"], both["coarse_shares"]) == (1, None)
    assert (unfit["spatial_stride"], unfit["coarse_shares"]) == (1, {"stride_2": 0.5})  # 60 modes need more than the 56 rows of grid 5


def test_modes_have_equal_wavelengths_and_stop_at_the_full_grid() -> None:
    """The modes along the 0.75 m go with 1.6 times as many across the 1.2 m; an edge trial beyond the full grid gets what the grid holds."""
    within, beyond = (_config(_FLOW, "uno", _draw(_FLOW, "uno", modes=modes))["model"]["params"] for modes in (50, 500))

    assert (within["modes_y"], within["modes_x"]) == (50, 80)
    assert (beyond["modes_y"], beyond["modes_x"]) == (140, 224)  # the first layer halves the padded 280 x 448 points


@pytest.mark.parametrize(("task", "family"), _FAMILIES)
def test_a_maintained_network_is_the_reference_network_of_the_pilot(task: str, family: str) -> None:
    """Finds a size changed in the file or in the draws alone; the draw leaves out ``mode_ratio``, whose default is 0.5."""
    space = _SPACES[task]
    config = _config(task, family, spaces.reference_draw(space, family))
    own, built = (_resolved(task, {**config, "model": model})["model"] for model in (space.networks[family]["model"], config["model"]))

    assert {"mode_ratio": 0.5, **own["params"]} == {"mode_ratio": 0.5, **built["params"]}
    assert own["kind"] == built["kind"]


def test_physics_terms_switch_and_weigh_what_physics_yaml_states() -> None:
    """A term that is off has weight 0 and keeps its warm-up, one that is on its factor times the stated weight; all off means all on."""
    stated = {name: term["target"] for name, term in _SPACES[_FLOW].physics.items() if name.endswith("_weight")}
    draw = _draw(_FLOW, momentum_on=False, continuity_on=False, boundary_on=False, physics_warmup=0.25) | dict.fromkeys(stated, 0.5)
    one, every = (_config(_FLOW, "uno", draw | {"continuity_on": on}, physics=True)["loss"]["physics"] for on in (True, False))

    assert {name: one[name]["target"] for name in stated} == {**dict.fromkeys(stated, 0), "continuity_weight": 0.5 * stated["continuity_weight"]}
    assert {name: every[name]["target"] for name in stated} == {name: 0.5 * weight for name, weight in stated.items()}
    assert {name for name in stated if one[name]["warmup"]["budget_share"] == 0.25} == {"continuity_weight"}


def test_updates_and_memory_hold_whole_windows_and_a_physics_loss_that_never_counts_is_left_out() -> None:
    """A rollout update holds one window at the smallest step, a memory window two calls of the longest; 8 h steps alone have no start hour."""
    draw = _draw(update=3, rollout_length=4, step_1=0, step_2=1, step_8=1)
    updates = [_config(_DRYING, "uno", draw | {"rollout_share": share})["training"]["units_per_update"] for share in (0, 2)]
    recurrent = _config(_DRYING, "rno", _draw(family="rno", update=0, memory_window=2, step_8=1, rollout_share=2))
    long_steps = _draw(step_1=0, step_8=1)

    assert updates == [8, 16]
    assert (recurrent["training"]["units_per_update"], recurrent["temporal"]["sampling"]["rollout_length_h"]) == (1, 16)
    assert _config(_DRYING, "uno", long_steps, physics=True) == _config(_DRYING, "uno", long_steps)


def test_equal_length_shares_cost_equal_computing_time() -> None:
    """The length weighs every grid by its cost, splits into whole parts, and is all that another length share changes."""
    space, draw = _SPACES[_DRYING], _draw(grid_1=1, grid_2=2, grid_5=1, rollout_share=3)
    cost = space.grid_cost["uno"]
    short, whole = (_config(_DRYING, "uno", draw, length_share=share) for share in (0.125, 1.0))
    length = short["training"]["length"]

    assert math.isclose(length * (cost[1] + 2 * cost[2] + cost[5]) / 4 / cost[2], space.reference_length / 8, abs_tol=8 * max(cost.values()))
    assert length % 8 == 0
    assert {**whole, "training": {**whole["training"], "length": length}} == short


def test_only_arbitrary_bounds_with_an_effect_are_an_edge() -> None:
    """Fixed bounds, weights of finer grids and values without effect are no edge; the coarsest trained grid is."""
    edges = {"width": 64, "lr": 9.9e-3, "rollout_share": 6, "grid_10": 1, "heat_weight": 0.01}

    assert spaces.at_edge(_bounded(), "uno", _CALM) == []
    assert set(spaces.at_edge(_bounded(), "uno", _CALM | edges)) == {*edges, "rollout_length"}


@pytest.mark.parametrize(("task", "family"), _FAMILIES)
def test_the_pilot_draws_more_networks_that_are_estimated_to_predict_fast(task: str, family: str) -> None:
    """Every fast one is estimated faster than every slow one, in the numbers the file states, and a halving makes it faster."""
    space = _SPACES[task]
    draws = spaces.pilot_draws(space, family)
    work = [spaces._prediction_work(space, _config(task, family, values)) for _physics, values in draws]
    slower = space.pilot["networks"] - space.pilot["faster"]

    assert len(work) == space.pilot["networks"]
    assert max(sorted(work)[: space.pilot["faster"]]) < min(sorted(work)[-slower:])
    if family in {"uno", "urno"}:
        same = _draw(task, family, modes=6, end_layers=True)  # modes that fit every grid after one halving and after two
        one, two = (spaces._prediction_work(space, _config(task, family, same | {"halvings": halvings})) for halvings in (1, 2))
        assert two < one


def test_beyond_a_bound_lies_a_quarter_of_the_range_in_whole_steps() -> None:
    """A number goes on by its own scale and at least one step, the farthest value first; past the coarsest grid comes the next stored one."""
    space = _bounded()
    values = _CALM | {"width": 64, "middle_layers": 3, "lr": 1e-4, "grid_1": 1, "grid_10": 2, "halvings": 1, "modes": 8}  # modes that fit 25
    width, layers, rate = ([own[name] for own in spaces.beyond_edge(space, "uno", values, name)] for name in ("width", "middle_layers", "lr"))
    grid = spaces.beyond_edge(space, "uno", values, "grid_10")

    assert width == [80, 72]  # a quarter of 48 is 1.5 steps of 8, rounded to 2
    assert layers == [4]
    assert math.isclose(rate[0], 1e-4 * 100**-0.25)
    assert grid == [{**values, "grid_25": 2}]
    coarse = spaces.experiment(space, "uno", grid[0], physics=False, length_share=1.0, seed=3, train_dataset="data")["data"]["coarse_shares"]
    assert coarse == {"stride_10": 0.4, "stride_25": 0.4}
    assert spaces.beyond_edge(space, "uno", grid[0], "grid_10") == []


@pytest.mark.parametrize(
    ("task", "change", "place"),
    [
        (
            _FLOW,
            lambda raw: raw["part_1"]["common"].update(learning_rate={"low": 1.0, "high": 2.0}),
            r"part_1\.common\.learning_rate names no setting",
        ),
        (_FLOW, lambda raw: raw["part_1"]["common"].update(lr={"low": 0.1, "high": 0.01}), r"part_1\.common\.lr needs .* low below high"),
        (_FLOW, lambda raw: raw["part_1"]["common"].update(lr={"low": 0, "high": 0.01, "log": True}), r"part_1\.common\.lr needs .* above 0"),
        (_FLOW, lambda raw: raw["part_1"]["uno"].update(width={"low": 40, "high": 64, "step": 8}), r"part_1\.uno\.width does not hold 32"),
        (_FLOW, lambda raw: raw["part_2"].pop("uno"), r"part_2 must state exactly .*'uno'"),
        (_FLOW, lambda raw: raw["part_1"]["uno"].pop("modes"), r"part_1\.uno needs a range modes"),
        (_FLOW, lambda raw: raw["part_1"]["uno"]["width"].pop("step"), r"part_1\.uno\.width needs a step"),
        (_DRYING, lambda raw: raw["part_1"]["common"].update(step_3={"low": 0, "high": 4, "step": 1}), r"part_1\.common\.step_3 names no setting"),
        (_FLOW, lambda raw: raw["pilot"].update(lengths=[0.125, 0.5]), r"pilot needs the length 1"),
        (_FLOW, lambda raw: raw["ladder"].update(networks=2.5), r"ladder\.networks must be whole numbers"),
        (_FLOW, lambda raw: raw["seeds"]["comparison"].append(raw["seeds"]["choosing"][0]), r"seeds needs every seed once"),
        (_FLOW, lambda raw: raw["seeds"]["choosing"].append(raw["seeds"]["choosing"][0]), r"seeds\.choosing must name .* none twice"),
        (_FLOW, lambda raw: raw["seeds"]["choosing"].append(_BASE_SEED), r"seeds needs every seed once"),
    ],
    ids=[
        "unknown-name",
        "low-above-high",
        "log-at-zero",
        "misses-the-network",
        "missing-architecture",
        "no-modes",
        "no-step",
        "unknown-model-step",
        "no-full-length",
        "half-a-network",
        "comparison-seed-that-chose",
        "seed-twice",
        "seed-of-the-base-again",
    ],
)
def test_a_mistake_in_the_file_is_refused_by_its_place(
    task: str, change: Callable[[dict[str, Any]], Any], place: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The person who edits the file reads which entry is wrong."""
    path = tmp_path / "configs/03_learning" / task / spaces.SEARCH_FILENAME
    shutil.copytree(_CONFIGS / task, path.parent)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setattr(common.paths, "get_project_root", lambda: tmp_path)

    with pytest.raises(loader.ConfigError, match=place):
        spaces.load_search_space(task)
