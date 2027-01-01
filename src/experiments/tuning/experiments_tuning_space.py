"""Read the one search space of a task and turn a draw from it into an authored experiment config.

Responsibilities:
  - Read and check ``configs/03_learning/<task>/search.yaml`` against the maintained networks of the task
  - Ask a trial for the values of one part and spread the common start draws and the pilot networks of an architecture evenly
  - Turn drawn values into an authored config: shares of grids and steps, physics terms, rollout, modes and equal computing time
  - Name the drawn values that lie on an arbitrary bound and return the draws beyond it
  - Return the stored grids a network fits on and the error a short training is expected to have after a whole one

Design principles:
  - A range is stated in the file alone and a default in the task's configs alone; this module holds neither
  - Two draws that mean the same training give the same config: a value without effect is dropped before anything reads it
  - Whether a network fits a grid is the answer of the model factory, never a second formula
  - Values beyond a range are turned into a config like any other, because the edge rule tries them

This module does NOT:
  - Create studies, run trials or choose networks
  - Resolve or validate the config it returns. The config loader does
"""

from __future__ import annotations

import copy
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any, Final, Literal, Protocol

import numpy as np
from scipy.stats import qmc

from src import common, datasets
from src.experiments.config import experiments_config_loader as config_loader
from src.experiments.config import experiments_config_naming as config_naming
from src.learning.losses import learning_losses_factory as loss_factory
from src.learning.models import learning_models_factory as model_factory

SEARCH_FILENAME: Final = "search.yaml"
_FULL_GRID: Final = (251, 401)  # stored points along the 0.75 m and the 1.2 m of the bed
_REFERENCE_GRID: Final = 2  # equal computing time is counted on the half grid
_REFERENCE_STEP: Final = 4  # hours; the reference network of the pilot trains on this step and the half grid alone
_MEMORY_CALLS: Final = 2  # the sampling contract refuses a memory window of fewer calls
_START_SEED: Final = 11
_PILOT_SEED: Final = 12  # another one, so no network of the pilot is a start draw
_PILOT_CANDIDATES: Final = 1024  # draws whose estimated seconds say what is fast; a power of two spreads best
_EDGE_SHARE: Final = 0.05  # a drawn real number hardly ever equals a bound, so the outer 5 % of a range count as its edge
_BEYOND_SHARE: Final = 0.25  # of the range, from its bound to the value the edge rule tries
_STUDY_KEYS: Final = ("reference_length", "grid_cost", "trials", "judgement", "card_seconds", "plateau", "part_1", "part_2", "fixed")
_STEP_KEYS: Final[Mapping[str, tuple[str, ...]]] = {  # blocks of the steps between the studies, no part of a study's identity
    "pilot": ("lengths", "lr_factors", "networks", "faster"),
    "ladder": ("networks", "drop_above"),
    "seeds": ("choosing", "pilot", "comparison"),
}
FILE_KEYS: Final = (*_STUDY_KEYS, *_STEP_KEYS)
_TRIAL_KEYS: Final = ("length_share", "part_1", "start_share", "part_2", "part_2_networks")
_JUDGED_ERRORS: Final = ("final_q95", "mean_error")
_JUDGEMENT_TERMS: Final = ("constant", "per_log_seconds", "physics", "rollout")  # and one per architecture
_FIXED_SIDES: Final = {None: (), "fixed": ("low", "high"), "fixed_low": ("low",), "fixed_high": ("high",)}
# The names that set one config value each; ``experiment`` holds the rules of modes, grid_<k>, step_<h>, <term>_on, <term>_weight and the warm-up.
_PATHS: Final = {
    "width": "model.params.hidden_channels",
    "layers": "model.params.n_layers",
    "halvings": "model.params.halvings",
    "middle_layers": "model.params.middle_layers",
    "end_layers": "model.params.end_layers",
    "mode_ratio": "model.params.mode_ratio",
    "channel_mlp_expansion": "model.params.channel_mlp_expansion",
    "output": "model.output",
    "lr": "optimizer.lr",
    "weight_decay": "optimizer.weight_decay",
    "scheduler": "scheduler.kind",
    "flow_reference": "data.flow_reference",
    "kinetics": "model_inputs.kinetics",
    "pressure": "model_inputs.pressure",
    "equilibrium_distance": "model_inputs.equilibrium_distance",
    "update": "training.units_per_update",
    "memory_window": "temporal.sampling.rollout_length_h",
    "weight_average": "training.weight_average",
    "start_state_noise": "training.start_state_noise",
    "rollout_share": "training.normal_share",
    "rollout_length": "training.rollout.length_h",
    "rollout_lr_scale": "training.rollout.lr_scale",
}
# Where the draw is not the config value itself: the config value of a draw, and the draw of a config value.
_CODES: Final = {
    "update": (lambda exponent: 2**exponent, math.log2),
    "memory_window": (lambda exponent: 2**exponent, math.log2),
    "rollout_share": (lambda eighths: 1 - eighths / 8, lambda normal: (1 - normal) * 8),
    "rollout_length": (lambda units: units * 8, lambda hours: hours / 8),
}
_WARMUP: Final = "physics_warmup"


class TrialLike(Protocol):
    """The part of an Optuna trial that asks for values."""

    def suggest_categorical(self, name: str, choices: Sequence[Any]) -> Any:
        """Suggest one of the choices."""
        ...

    def suggest_float(self, name: str, low: float, high: float, *, log: bool = False) -> float:
        """Suggest a real number."""
        ...

    def suggest_int(self, name: str, low: int, high: int, *, step: int = 1, log: bool = False) -> int:
        """Suggest a whole number."""
        ...


@dataclass(frozen=True, slots=True)
class Range:
    """The range of one name: either-or ``values``, or ``low`` to ``high``, whole numbers with a ``step``; ``fixed`` names the justified bounds."""

    values: tuple[Any, ...] = ()
    low: float = math.nan
    high: float = math.nan
    step: int | None = None
    log: bool = False
    fixed: tuple[str, ...] = ()

    def holds(self, value: Any) -> bool:
        """Return whether a draw can give ``value``."""
        if self.values or not isinstance(value, (int, float)):
            return value in self.values
        return self.low <= value <= self.high and (self.step is None or (value - self.low) % self.step == 0)

    def ask(self, trial: TrialLike, name: str) -> Any:
        """Ask a trial for a value."""
        if self.values:
            return trial.suggest_categorical(name, self.values)
        if self.step is None:
            return trial.suggest_float(name, self.low, self.high, log=self.log)
        return trial.suggest_int(name, int(self.low), int(self.high), step=self.step, log=self.log)

    def at(self, fraction: float) -> Any:
        """Return the value at a fraction in [0, 1) of the range; every whole number and every choice covers its own stretch."""
        if self.values:
            return self.values[int(fraction * len(self.values))]
        half = (self.step or 0) / 2
        low, high = self.low - half, self.high + half
        value = low * (high / low) ** fraction if self.log else low + (high - low) * fraction
        if self.step is not None:
            value = int(self.low) + self.step * round((value - self.low) / self.step)
        return min(max(value, self.low), self.high)

    def every(self) -> tuple[Any, ...]:
        """Return every value of an either-or choice or of a range of whole numbers."""
        return self.values or tuple(range(int(self.low), int(self.high) + 1, self.step or 1))

    def _place(self, value: Any) -> float:
        """Return where a number lies on the scale of the range, 0 at its low and 1 at its high bound."""
        scale = math.log if self.log else float
        return (scale(value) - scale(self.low)) / (scale(self.high) - scale(self.low))

    def on_arbitrary_bound(self, value: Any) -> bool:
        """Return whether ``value`` lies on, near or beyond a bound that is not fixed; an either-or choice has none."""
        if self.values:
            return False
        place = self._place(value)
        return ("low" not in self.fixed and place <= _EDGE_SHARE) or ("high" not in self.fixed and place >= 1 - _EDGE_SHARE)

    def beyond(self, value: Any) -> list[Any]:
        """Return the values beyond the bound next to ``value``: a quarter of the range further, of whole numbers then every one nearer to it."""
        side, start = (1, max(value, self.high)) if self._place(value) > 1 / 2 else (-1, min(value, self.low))
        far = start * (self.high / self.low) ** (side * _BEYOND_SHARE) if self.log else start + side * _BEYOND_SHARE * (self.high - self.low)
        if self.step is None:
            return [far]
        return [int(start) + side * self.step * count for count in range(max(1, round(abs(far - start) / self.step)), 0, -1)]


@dataclass(frozen=True, slots=True)
class SearchSpace:
    """The checked search space of one task; the architectures are the maintained networks of the task."""

    task: str
    path: Path  # the file; the ``base`` of an experiment is relative to it
    reference_length: int  # training length on the half grid at the whole length
    grid_cost: Mapping[str, Mapping[int, float]]  # computing time per item by architecture and grid
    trials: Mapping[str, Any]  # size of a study
    judgement: Mapping[str, Any]  # error limit, the error it bounds and the terms of ``expected_error``
    card_seconds: Mapping[str, Mapping[str, float]]  # seconds relative to the RTX 6000 Ada by part of a card's name and architecture
    plateau: Mapping[str, Any]  # factor and patience of a drawn plateau schedule
    parts: Mapping[int, Mapping[str, Mapping[str, Range]]]  # by part, architecture and name, in the order of the file
    fixed: Mapping[str, Mapping[str, Any]]  # config values by architecture that no search touches
    base: Mapping[str, Any]  # base.yaml of the task
    physics: Mapping[str, Any]  # loss.physics of its physics.yaml
    networks: Mapping[str, Mapping[str, Any]]  # the maintained network of each architecture with its base
    pilot: Mapping[str, Any]  # lengths and learning rates of the reference network, number of drawn networks and of the faster ones among them
    ladder: Mapping[str, Any]  # most networks a study trains in full, and the multiple of the limit above which one seed is enough to drop one
    seeds: Mapping[str, tuple[int, ...]]  # of the full trainings that choose; of the reference network, the base seed first; of the comparison

    def ranges(self, family: str) -> dict[str, Range]:
        """Return the ranges of both parts of one architecture."""
        return {**self.parts[1][family], **self.parts[2][family]}


def _refuse(label: str, reason: str) -> config_loader.ConfigError:
    """Return the error of one place in the file."""
    return config_loader.ConfigError(f"{label} {reason}")


def _block(raw: Any, keys: Collection[Any], *, label: str) -> dict[Any, Any]:
    """Return a mapping that states exactly ``keys``."""
    if not isinstance(raw, Mapping) or set(raw) != set(keys):
        raise _refuse(label, f"must state exactly {sorted(keys)}, got {sorted(raw, key=str) if isinstance(raw, Mapping) else raw!r}.")
    return dict(raw)


def _positive(value: Any, *, label: str) -> Any:
    """Return a positive finite number of the file."""
    if not config_loader.is_positive_finite(value):
        raise _refuse(label, f"must be a positive number, got {value!r}.")
    return value


def _parse_range(raw: Any, *, label: str) -> Range:
    """Return one range of the file, refusing by its label what is no range."""
    if isinstance(raw, Mapping) and set(raw) == {"values"} and isinstance(raw["values"], list) and raw["values"]:
        return Range(values=tuple(raw["values"]))
    if not isinstance(raw, Mapping) or not {"low", "high"} <= set(raw) <= {"low", "high", "step", "log", "edge"}:
        raise _refuse(label, f"must be {{values: [...]}} or low and high, optionally with step, log and edge, got {raw!r}.")
    low, high, step, log, edge = raw["low"], raw["high"], raw.get("step"), raw.get("log", False), raw.get("edge")
    if any(type(bound) not in {int, float} or not math.isfinite(bound) for bound in (low, high)) or low >= high:
        raise _refuse(label, f"needs two numbers with low below high, got {low!r} and {high!r}.")
    if type(log) is not bool or (log and low <= 0):
        raise _refuse(label, f"needs log true or false and a low above 0 on a log scale, got log {log!r} and low {low!r}.")
    whole = all(type(number) is int for number in (low, high, step))
    if step is not None and (not whole or step < 1 or (high - low) % step or (log and step != 1)):
        raise _refuse(label, f"needs whole bounds a multiple of a positive whole step apart, and step 1 on a log scale, got {raw!r}.")
    if edge not in _FIXED_SIDES:
        raise _refuse(label, f"has edge {edge!r}, expected fixed, fixed_low or fixed_high.")
    return Range(low=low, high=high, step=step, log=log, fixed=_FIXED_SIDES[edge])


def _numbered(names: Mapping[str, Any], group: str) -> dict[int, Any]:
    """Return the entries ``grid_<k>`` or ``step_<h>`` of a mapping by their number."""
    return {int(name.removeprefix(f"{group}_")): value for name, value in names.items() if name.startswith(f"{group}_")}


def _terms(physics: Mapping[str, Any]) -> list[str]:
    """Return the physics terms that ``physics.yaml`` keeps on, the only ones a search may switch or weigh."""
    return [name.removesuffix("_weight") for name, term in physics.items() if name.endswith("_weight") and term["target"] > 0]


def _physics_names(physics: Mapping[str, Any]) -> set[str]:
    """Return every name of a draw that only a training with physics loss reads."""
    return {_WARMUP, *(f"{term}_{kind}" for term in _terms(physics) for kind in ("on", "weight"))}


def _own_draw(name: str, network: Mapping[str, Any], physics: Mapping[str, Any]) -> Any:
    """Return the draw that gives a maintained network its own setting, raising ``KeyError`` for a name without a setting there."""
    if name in _PATHS:
        value: Any = network
        for key in _PATHS[name].split("."):
            value = value[key]
        return _CODES[name][1](value) if name in _CODES else value
    if name == "modes":
        params = network["model"]["params"]
        return params["modes_y"] if "modes_y" in params else params["n_modes"][0]
    if name == _WARMUP:
        return physics[f"{_terms(physics)[0]}_weight"]["warmup"]["budget_share"]
    if name in _physics_names(physics):
        return True if name.endswith("_on") else 1.0
    group, _, number = name.partition("_")
    if group == "grid" and number in {str(stride) for stride in (1, *datasets.contracts.grid.STORED_STRIDES)}:
        return int(int(number) == network["data"]["spatial_stride"])
    if group == "step" and number.isdecimal() and loss_factory.model_step_name(int(number)) in physics["start_h"]:
        return int(int(number) in network["data"]["time_steps_h"])
    raise KeyError(name)


def _parse_part(raw: Any, networks: Mapping[str, Mapping[str, Any]], physics: Mapping[str, Any], *, label: str) -> dict[str, dict[str, Range]]:
    """Return the ranges of one part by architecture, each checked against the maintained network it must hold."""
    blocks = _block(raw, ["common", *networks], label=label)
    part: dict[str, dict[str, Range]] = {kind: {} for kind in networks}
    for family, block in ((kind, block) for kind in networks for block in ("common", kind)):
        for name, entry in (blocks[block] or {}).items():
            where = f"{label}.{block}.{name}"
            part[family][name] = _parse_range(entry, label=where)
            try:
                own = _own_draw(name, networks[family], physics)
            except KeyError as error:
                raise _refuse(where, f"names no setting of the {family} of this task.") from error
            if (type(own) is int or name in _CODES) and part[family][name].step is None:
                raise _refuse(where, "needs a step, because its values are whole numbers.")
            if not part[family][name].holds(own):
                raise _refuse(where, f"does not hold {own!r}, the value of networks/{family}.yaml.")
    return part


def _parse_judgement(raw: Any, networks: Collection[str]) -> dict[str, Any]:
    """Return the block that judges a trial: a positive limit, the error it bounds and finite terms."""
    judgement = _block(raw, ["limit_points", "measure", *_JUDGEMENT_TERMS, *networks], label="judgement")
    _positive(judgement["limit_points"], label="judgement.limit_points")
    for name in ("measure", *_JUDGEMENT_TERMS, *networks):
        where, value = f"judgement.{name}", judgement[name]
        if name != "measure" and (type(value) not in {int, float} or not math.isfinite(value)):
            raise _refuse(where, f"must be a finite number, got {value!r}.")
        if name == "measure" and value not in _JUDGED_ERRORS:
            raise _refuse(where, f"must be one of {list(_JUDGED_ERRORS)}, got {value!r}.")
    return judgement


def _parse_steps(raw: Mapping[str, Any], base_seed: int) -> dict[str, dict[str, Any]]:
    """Return the blocks of the steps between the studies: positive numbers, the whole length among those of the pilot, and distinct seeds."""
    blocks = {name: _block(raw[name], keys, label=name) for name, keys in _STEP_KEYS.items()}
    for name, key, value in ((name, key, value) for name, block in blocks.items() for key, value in block.items()):
        where, listed = f"{name}.{key}", name == "seeds" or key in {"lengths", "lr_factors"}
        entries = value if listed and isinstance(value, list) else [value]
        whole = key not in {"lengths", "lr_factors", "drop_above"}
        if isinstance(value, list) is not listed or (whole and any(type(number) is not int for number in entries)):
            raise _refuse(where, f"must be {'a list of ' if listed else ''}{'whole ' if whole else ''}numbers, got {value!r}.")
        for number in entries:
            _positive(number, label=where)
        if len(set(entries)) < max(len(entries), 1):
            raise _refuse(where, f"must name at least one number and none twice, got {value!r}.")
    where, pilot = "pilot", blocks["pilot"]
    if 1 not in pilot["lengths"] or not pilot["faster"] <= pilot["networks"]:
        raise _refuse(where, f"needs the length 1 and at most as many faster networks as networks, got {pilot!r}.")
    where, seeds = "seeds", {name: (base_seed, *own) if name == "pilot" else tuple(own) for name, own in blocks["seeds"].items()}
    named = [seed for own in seeds.values() for seed in own]
    if len(set(named)) < len(named):
        raise _refuse(where, f"needs every seed once over all its lists, run.seed {base_seed} being the first of the pilot, got {seeds!r}.")
    blocks["seeds"] = seeds
    return blocks


def load_search_space(task: str) -> SearchSpace:
    """
    Read and check the search space of one task.

    Raises
    ------
    ConfigError
        If the file misses a block or an architecture, names an unknown setting, or a range is malformed or does
        not hold the value of the maintained network; the message names the place.

    """
    folder = Path(common.paths.get_project_root(), *config_naming.CONFIG_TREE, task)
    networks = {file.stem: config_loader.load_authored_config(file) for file in sorted((folder / config_naming.NETWORKS_FAMILY).glob("*.yaml"))}
    physics = config_loader.load_yaml(folder / "physics.yaml")["loss"]["physics"]
    raw = _block(config_loader.load_yaml(folder / SEARCH_FILENAME), FILE_KEYS, label=str(folder / SEARCH_FILENAME))
    parts = {part: _parse_part(raw[f"part_{part}"], networks, physics, label=f"part_{part}") for part in (1, 2)}
    costs = _block(raw["grid_cost"], networks, label="grid_cost")
    base = config_loader.load_yaml(folder / config_loader.AUTHORED_BASE_FILENAME)
    for family in networks:
        where = f"part_1.{family}"
        if "modes" not in parts[1][family]:
            raise _refuse(where, "needs a range modes.")
        needed = {_REFERENCE_GRID, *_numbered(parts[1][family], "grid")}
        needed |= set(datasets.contracts.grid.STORED_STRIDES).intersection(costs[family])  # a grid without a range, which the edge rule tries
        for grid, cost in _block(costs[family], needed, label=f"grid_cost.{family}").items():
            _positive(cost, label=f"grid_cost.{family}.{grid}")
    cards = {card: _block(factors, networks, label=f"card_seconds.{card}") for card, factors in raw["card_seconds"].items()}
    for card, family in ((card, family) for card in cards for family in networks):
        _positive(cards[card][family], label=f"card_seconds.{card}.{family}")
    return SearchSpace(
        task=task,
        path=folder / SEARCH_FILENAME,
        reference_length=_positive(raw["reference_length"], label="reference_length"),
        grid_cost=costs,
        trials={key: _positive(value, label=f"trials.{key}") for key, value in _block(raw["trials"], _TRIAL_KEYS, label="trials").items()},
        judgement=_parse_judgement(raw["judgement"], networks),
        card_seconds=cards,
        plateau=_block(raw["plateau"], ("factor", "patience"), label="plateau"),
        parts=parts,
        fixed=_block(raw["fixed"], networks, label="fixed"),
        base=base,
        physics=physics,
        networks=networks,
        **_parse_steps(raw, base["run"]["seed"]),
    )


def asked_ranges(space: SearchSpace, family: str, *, physics: bool, part: Literal[1, 2]) -> dict[str, Range]:
    """Return the ranges a trial of one part is asked for, in the order of the file; without ``physics`` none of the physics loss."""
    skipped = set() if physics else _physics_names(space.physics)
    return {name: drawn for name, drawn in space.parts[part][family].items() if name not in skipped}


def suggest(trial: TrialLike, space: SearchSpace, family: str, *, physics: bool, part: Literal[1, 2]) -> dict[str, Any]:
    """Ask a trial for the values of one part."""
    return {name: drawn.ask(trial, name) for name, drawn in asked_ranges(space, family, physics=physics, part=part).items()}


def _spread_draws(space: SearchSpace, family: str, *, count: int, seed: int) -> list[dict[str, Any]]:
    """Return evenly spread draws of part 1 of one architecture, the points of one scrambled Sobol sequence."""
    ranges = space.parts[1][family]
    points = qmc.Sobol(d=len(ranges), scramble=True, rng=seed).random(count).tolist()
    return [{name: drawn.at(fraction) for (name, drawn), fraction in zip(ranges.items(), point, strict=True)} for point in points]


def start_draws(space: SearchSpace, family: str) -> list[dict[str, Any]]:
    """
    Return the evenly spread first draws of part 1 of one architecture.

    They hold the names of the physics loss too, so the studies with and without it start from the same networks; the one without ignores them.
    """
    return _spread_draws(space, family, count=round(space.trials["start_share"] * space.trials["part_1"]), seed=_START_SEED)


def reference_draw(space: SearchSpace, family: str) -> dict[str, Any]:
    """Return the draw of part 1 that gives the maintained network, on the half grid alone, for the drying with 4 h steps alone and no rollout."""
    draw = {}
    for name, drawn in space.parts[1][family].items():
        own = _own_draw(name, space.networks[family], space.physics)
        draw[name] = own if drawn.step is None else round(own)  # an exponent comes back as a real number
    draw |= {f"grid_{stride}": int(stride == _REFERENCE_GRID) for stride in _numbered(draw, "grid")}
    draw |= {f"step_{hours}": int(hours == _REFERENCE_STEP) for hours in _numbered(draw, "step")}
    return draw | ({"rollout_share": 0} if "rollout_share" in draw else {})


def _prediction_work(space: SearchSpace, config: Mapping[str, Any]) -> float:
    """Return what orders the networks of an architecture by their seconds: width times grid points of all layers on the coarsest grid, per hour."""
    kind, params = config["model"]["kind"], config["model"]["params"]
    u_shaped = kind in model_factory.UNO_SCHEDULE_KINDS
    shape = [params[name] for name in ("halvings", "middle_layers", "end_layers")] if u_shaped else []
    levels = model_factory.resolve_u_shape(*shape).levels if u_shaped else (0,) * params["n_layers"]
    points = math.prod(datasets.contracts.grid.resolve_spatial_view(_FULL_GRID, fitting_grids(space, config["model"])[-1]))
    return params["hidden_channels"] * points * math.fsum(4.0**-level for level in levels) / max(config["data"].get("time_steps_h", [1.0]))


def pilot_draws(space: SearchSpace, family: str) -> list[tuple[bool, dict[str, Any]]]:
    """
    Return the drawn networks of the pilot of one architecture: whether each trains with physics loss, and its values of part 1.

    Every second one has the physics loss, in the drying every second pair a rollout part, and those of a U shape take its shapes in turn.
    ``pilot.faster`` of them come from the half of many evenly spread draws that is estimated to predict faster, the others, spread over the
    same groups, from the slower half.

    Raises
    ------
    ValueError
        If the ranges hold no draw for one of them.

    """
    ranges = space.parts[1][family]
    options: dict[str, Any] = {"length_share": 1.0, "seed": 0, "train_dataset": ""}
    shape_names = [name for name in ("halvings", "middle_layers", "end_layers") if name in ranges]
    shapes = list(product(*(ranges[name].every() for name in shape_names)))
    np.random.default_rng(_PILOT_SEED).shuffle(shapes)  # in their order the last shape value would go with the physics loss
    sides = list(product((False, True) if "rollout_share" in ranges else (False,), (False, True)))
    draws = _spread_draws(space, family, count=_PILOT_CANDIDATES, seed=_PILOT_SEED)
    work = [_prediction_work(space, experiment(space, family, values, physics=False, **options)) for values in draws]
    median = float(np.median(work))
    chosen: dict[int, tuple[bool, dict[str, Any]]] = {}
    for number in range(space.pilot["networks"]):
        (rollout, physics), shape = sides[number % len(sides)], shapes[number % len(shapes)]
        slower = number < space.pilot["networks"] - space.pilot["faster"]
        for place, values in enumerate(draws):
            alike = (work[place] > median, values.get("rollout_share", 0) > 0, tuple(values[name] for name in shape_names))
            if place in chosen or alike != (slower, rollout, shape):
                continue
            if not physics or "loss" in experiment(space, family, values, physics=True, **options):  # it has none where it would never count
                chosen[place] = (physics, values)
                break
        else:
            message = f"{space.path}: The ranges of {family} hold no network {number + 1} of the pilot (rollout {rollout}, shape {shape})."
            raise ValueError(message)
    return list(chosen.values())


def _with_effect(space: SearchSpace, family: str, values: Mapping[str, Any], *, physics: bool) -> dict[str, Any]:
    """Return the drawn values that change the training: none of a missing rollout part, a missing physics loss or a term that is off."""
    stored = {f"grid_{stride}" for stride in datasets.contracts.grid.STORED_STRIDES}  # one without a range is a value of the edge rule
    if unknown := sorted(values.keys() - space.ranges(family).keys() - stored):
        message = f"The search space {space.path} has no range {unknown} for {family}."
        raise ValueError(message)
    switches = {f"{term}_on": values[f"{term}_on"] for term in _terms(space.physics) if f"{term}_on" in values}
    if not any(switches.values()):  # every term off means every term on
        switches = dict.fromkeys(switches, True)
    idle = {f"{name.removesuffix('_on')}_weight" for name, on in switches.items() if not on}
    if not physics:
        idle |= _physics_names(space.physics)
    if values.get("rollout_share") == 0:
        idle |= {"rollout_length", "rollout_lr_scale"}
    return {name: switches.get(name, value) for name, value in values.items() if name not in idle}


def _put(config: dict[str, Any], path: str, value: Any) -> None:
    """Set the value at a dotted path of a config under construction."""
    *parents, leaf = path.split(".")
    for key in parents:
        config = config.setdefault(key, {})
    config[leaf] = value


def _fits(space: SearchSpace, model: Mapping[str, Any], stride: int) -> bool:
    """Return whether the modes of an authored model fit every ``stride``-th point of the full grid."""
    whole = {"model": {"kind": model["kind"], "params": {**space.base["model"]["params"], **model["params"]}}}
    try:
        model_factory.validate_model_spatial_shape(whole, datasets.contracts.grid.resolve_spatial_view(_FULL_GRID, stride))
    except ValueError:
        return False
    return True


def fitting_grids(space: SearchSpace, model: Mapping[str, Any]) -> list[int]:
    """Return the strides of the stored grids that the modes of an authored or resolved model fit on, the full grid first."""
    return [stride for stride in (1, *datasets.contracts.grid.STORED_STRIDES) if _fits(space, model, stride)]


def held_terms(config: Mapping[str, Any], seconds: float) -> dict[str, float]:
    """Return by name how many times each term of ``judgement`` counts for the network of a resolved config that predicts in ``seconds``."""
    held = {"constant": 1.0, config["model"]["kind"]: 1.0, "per_log_seconds": math.log(seconds)}
    return held | {"physics": float(config["loss"]["physics"]["enabled"]), "rollout": float(config["training"].get("normal_share", 1) < 1)}


def expected_error(space: SearchSpace, config: Mapping[str, Any], error: float, seconds: float, *, length_share: float) -> float:
    """
    Return the error in points that the network of a resolved ``config`` is expected to have after a whole training.

    ``error`` is what it reached after ``length_share`` of the length and ``seconds`` is the time of the prediction. The error is
    divided by the exponential of the terms of ``space.judgement`` that hold for the network; after the whole length it stays as it is.
    """
    if length_share == 1:
        return error
    return error / math.exp(math.fsum(space.judgement[name] * times for name, times in held_terms(config, seconds).items()))


def _with_settings(space: SearchSpace, family: str, drawn: Mapping[str, Any]) -> dict[str, Any]:
    """Return the fixed values of an architecture with every drawn setting and with modes capped at what the full grid holds."""
    config = config_loader.deep_merge({"model": {"kind": family, "params": {}}}, space.fixed[family])
    for name, value in drawn.items():
        if name in _PATHS:
            _put(config, _PATHS[name], _CODES[name][0](value) if name in _CODES else value)
    for along_y in range(drawn["modes"], 0, -1):
        along_x = round(along_y * (_FULL_GRID[1] - 1) / (_FULL_GRID[0] - 1))
        u_shaped = family in model_factory.UNO_SCHEDULE_KINDS
        config["model"]["params"] |= {"modes_y": along_y, "modes_x": along_x} if u_shaped else {"n_modes": [along_y, along_x]}
        if _fits(space, config["model"], 1):
            break
    return config


def _shares(weights: Mapping[int, int]) -> dict[int, float]:
    """Return the weights as shares that sum to 1, without those of weight 0; all 0 means all equal."""
    used = {key: weight for key, weight in sorted(weights.items()) if weight} or dict.fromkeys(sorted(weights), 1)
    return {key: weight / sum(used.values()) for key, weight in used.items()}


def _grid_shares(space: SearchSpace, model: Mapping[str, Any], drawn: Mapping[str, Any]) -> dict[int, float]:
    """Return the share of every trained grid; a grid that the modes of the network do not fit on has none."""
    weights = _numbered(drawn, "grid")
    shares = _shares({stride: weight for stride, weight in weights.items() if _fits(space, model, stride)})
    if not shares:
        message = f"The network {model} fits none of the grids {sorted(weights)}."
        raise ValueError(message)
    return shares


def _physics_block(space: SearchSpace, drawn: Mapping[str, Any]) -> dict[str, Any]:
    """Return the physics loss of ``physics.yaml`` with the drawn terms, weights and warm-up."""
    block = copy.deepcopy(dict(space.physics))
    for term in _terms(space.physics):
        weight = block[f"{term}_weight"]
        weight["target"] *= drawn.get(f"{term}_weight", 1.0) if drawn.get(f"{term}_on", True) else 0.0
        if weight["target"] and _WARMUP in drawn:
            weight["warmup"]["budget_share"] = drawn[_WARMUP]
    return block


def _hold_whole_windows(space: SearchSpace, config: dict[str, Any]) -> None:
    """Raise the memory window to two calls of the longest step, or the update of a network without memory to one rollout window."""
    whole = config_loader.deep_merge(dict(space.base), config)
    training, steps = whole["training"], whole["data"]["time_steps_h"]
    if model_factory.carries_hidden_state(config["model"]["kind"]):
        window = whole["temporal"]["sampling"]["rollout_length_h"]
        _put(config, _PATHS["memory_window"], max(window, _MEMORY_CALLS * max(steps)))
    elif training["normal_share"] < 1:
        calls = math.ceil(training["rollout"]["length_h"] / min(steps))
        _put(config, _PATHS["update"], max(training["units_per_update"], calls))


def experiment(
    space: SearchSpace,
    family: str,
    values: Mapping[str, Any],
    *,
    physics: bool,
    length_share: float,
    seed: int,
    train_dataset: str,
) -> dict[str, Any]:
    """
    Return the authored config of one draw, a pure function of its arguments; its ``base`` is relative to ``space.path``.

    ``values`` are those of part 1, alone or with part 2; what is not drawn keeps the task's base value.

    Raises
    ------
    ValueError
        If a value has no range in the space or the network fits none of its grids.

    Notes
    -----
    The length gives every draw the computing time of the reference length on the half grid: it is divided by the mean cost of
    the drawn grids and rounded to the nearest one whose training parts are whole. A drying draw whose steps all have a
    ``null`` start hour in ``physics.yaml`` trains without physics loss, because it would never count.

    """
    drawn = _with_effect(space, family, values, physics=physics)
    config = _with_settings(space, family, drawn)
    config |= {"task": space.task, config_loader.AUTHORED_BASE_KEY: config_loader.AUTHORED_BASE_FILENAME, "run": {"seed": seed}}
    if drawn.get("scheduler") == "reduce_on_plateau":
        config["scheduler"] |= space.plateau

    grids = _grid_shares(space, config["model"], drawn)
    finest = min(grids)
    coarse = {f"stride_{stride}": share for stride, share in grids.items() if stride != finest}
    config["data"] = {**config.get("data", {}), "train_dataset": train_dataset, "spatial_stride": finest, "coarse_shares": coarse or None}
    if weights := _numbered(drawn, "step"):
        steps = _shares(weights)
        named = {loss_factory.model_step_name(step): share for step, share in steps.items()}
        config["data"] |= {"time_steps_h": [float(step) for step in steps], "time_step_shares": named if len(named) > 1 else None}
        _hold_whole_windows(space, config)
        physics = physics and any(space.physics["start_h"][step] is not None for step in named)
    if physics:
        _put(config, "loss.physics", _physics_block(space, drawn))

    cost = space.grid_cost[family]
    length = space.reference_length * length_share * cost[_REFERENCE_GRID] / math.fsum(share * cost[grid] for grid, share in grids.items())
    parts = Fraction(config.get("training", {}).get("normal_share", 1)).denominator
    _put(config, "training.length", max(1, round(length / parts)) * parts)
    return config


def at_edge(space: SearchSpace, family: str, values: Mapping[str, Any]) -> list[str]:
    """
    Return the names whose drawn value has an effect and lies on an arbitrary bound, in the order of the file.

    The weight of a grid or step is a share, not a size: only the coarsest one of the file counts, when it is trained and its bound is not fixed.
    """
    drawn = _with_effect(space, family, values, physics=True)
    grids = _grid_shares(space, _with_settings(space, family, drawn)["model"], drawn)
    names = []
    for name, drawn_range in space.ranges(family).items():
        group = name.partition("_")[0]
        if group in {"grid", "step"}:
            numbers = _numbered(space.ranges(family), group)
            trained = grids if group == "grid" else _shares(_numbered(drawn, group))
            on_edge = name == f"{group}_{max(numbers)}" and max(numbers) in trained and not drawn_range.fixed
        else:
            on_edge = name in drawn and drawn_range.on_arbitrary_bound(drawn[name])
        if on_edge:
            names.append(name)
    return names


def beyond_edge(space: SearchSpace, family: str, values: Mapping[str, Any], name: str) -> list[dict[str, Any]]:
    """
    Return the draws in which the value :func:`at_edge` names lies beyond its bound and nothing else changes, the farthest first.

    Beyond the coarsest grid comes the next coarser stored one, with the same weight; without one, and for a model step, there is no draw.
    A draw may lie beyond what a config admits, and a grid beyond what the modes fit on.
    """
    group, _, number = name.partition("_")
    if group not in {"grid", "step"}:
        return [{**values, name: value} for value in space.ranges(family)[name].beyond(values[name])]
    strides = datasets.contracts.grid.STORED_STRIDES if group == "grid" else ()
    coarser = [f"grid_{stride}" for stride in strides if stride > int(number) and f"grid_{stride}" not in values]
    return [{**values, coarse: values[name]} for coarse in coarser[:1]]
