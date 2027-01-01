"""Say from the common start trials of the search what the physics loss and every searched setting bring.

Responsibilities:
  - Pair the start trials of the two studies of an architecture, with and without physics loss, and compare their errors
  - Estimate how strongly each searched setting alone moves the error, and which two settings act together

Design principles:
  - Only the start trials count: they spread evenly over the ranges, while Optuna chose every later trial by the results before it
  - The error is the one measured after the short training; the one expected after a whole training holds a fitted term for the physics loss
  - Measure, ranges and Datasets are those the study was run with, from its summary, never those the search file names now
  - A trial without a partner or without an error is counted, never dropped silently

This module does NOT:
  - Choose networks or settings for a training
  - Read trials that Optuna chose, or draw figures
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from itertools import chain, combinations
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd

from src.analysis.presentation import analysis_visual_semantics as visual_semantics

from . import evaluation_overview as overviews

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from . import evaluation_run_discovery as run_discovery

_CLEAR: Final = 2.0  # standard errors from no effect, the rule of the research plan
_LUCK: Final = 0.05  # chance that any of the tested pairs of settings passes as noticeable without an effect
_SPARE_TRIALS: Final = 10  # trials beyond the number of terms, below which the noise is hardly known
_ALONE: Final = 1e-9  # what the other draws leave to say about a draw, below which an effect hangs on it alone; rounding errors are smaller
_PHYSICS: Final = "physics loss"
_BOTH: Final = frozenset({False, True})  # the studies of an architecture, by whether they train with physics loss
_EITHER_OR: Final = 2  # values of an either-or setting
_RANGE_PARTS: Final = 4  # low, high, step and log of a recorded range
_STUDY_COMMAND: Final = "./scripts/slurm_ml.sh optuna configs/03_learning/{task}/search.yaml --architecture <architecture> [--physics]"


@dataclass(frozen=True, slots=True)
class _Start:
    """The start trials of one study, the range of every setting it searched and the name of the error it is judged by."""

    trials: tuple[run_discovery.StudyTrial, ...]
    ranges: Mapping[str, Sequence[Any]]
    measure: str


def _started(overview: overviews.Overview, task: str) -> dict[tuple[str, ...], dict[bool, _Start]]:
    """
    Return the start trials of a track by what two studies must share to be compared, and by whether they train with physics loss.

    The architecture comes first in the key; Dataset, part, length share, revision, the Datasets with their content and the judged error follow.
    """
    started: dict[tuple[str, ...], dict[bool, _Start]] = {}
    for study in overview.studies:
        trials = tuple(trial for trial in study.summary.trials if trial.start)
        if study.task != task or not trials:
            continue
        identity = study.summary.identity
        architecture, physics, measure = identity["architecture"], identity["physics_loss"], identity["judgement"]["measure"]
        dataset, _, folder = study.name.partition("/")
        rest = folder.removeprefix(f"{architecture}{'_physics' if physics else ''}")
        key = (architecture, dataset, rest, json.dumps(identity["datasets"], sort_keys=True), measure)
        started.setdefault(key, {})[physics] = _Start(trials, identity["ranges"], measure)
    if not any(sides.keys() == _BOTH for sides in started.values()):
        command = _STUDY_COMMAND.format(task=task)
        message = f"No {task} architecture has start trials in both of its studies, with and without physics loss. `{command}` runs one."
        raise overviews.MissingEvidenceError(message)
    return started


def _errors(trial: run_discovery.StudyTrial, measure: str) -> dict[tuple[int, float | None], float]:
    """Return the finite errors of a trial after its short training, by grid and model step."""
    errors = {(own.stride, own.step_h): float(getattr(own, measure)) for own in trial.predictions}
    return {setting: error for setting, error in errors.items() if math.isfinite(error)}


def _shared(sides: Mapping[bool, _Start]) -> tuple[str, ...]:
    """Return the settings all given studies of an architecture search, by whose values a draw is known in each."""
    first, *others = sides.values()
    return tuple(name for name in first.ranges if all(name in other.ranges for other in others))


def _draws(start: _Start, names: Sequence[str]) -> dict[tuple[Any, ...], dict[tuple[int, float | None], float]]:
    """Return the finite errors of every start draw by its values of the named settings; of a repeated draw those of the repeat that has any."""
    draws: dict[tuple[Any, ...], dict[tuple[int, float | None], float]] = {}
    for trial in start.trials:
        if trial.params.keys() >= set(names):  # a trial killed before it drew is repeated by another one
            draw = tuple(trial.params[name] for name in names)
            draws[draw] = _errors(trial, start.measure) or draws.get(draw, {})
    return draws


def _range(log_effect: float, standard_error: float) -> dict[str, Any]:
    """Return an effect on the logarithm of the error as a ratio with its range, and whether it is clear."""
    low, high = log_effect - _CLEAR * standard_error, log_effect + _CLEAR * standard_error
    verdict = "better" if high < 0.0 else "worse" if low > 0.0 else "not clear"
    return {"ratio": math.exp(log_effect), "low": math.exp(low), "high": math.exp(high), "clear": verdict}


def _strongest_first(effects: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return effects by how far their ratio lies from 1, in either direction."""
    return sorted(effects, key=lambda effect: -abs(math.log(effect["ratio"])))


def _compared(label: str, draws: Sequence[float | None]) -> dict[str, Any]:
    """Return the row of one architecture from the ratio of each of its start draws, ``None`` for one without a pair."""
    ratios = tuple(ratio for ratio in draws if ratio is not None)
    logs: Any = pd.Series(ratios, dtype=float).map(math.log)
    row = {"label": label, "pairs": len(ratios)} | _range(float(logs.mean()), float(logs.sem()))  # no spread below two pairs
    row["clear"] = {0: "no pair", 1: "one pair"}.get(len(ratios), row["clear"])
    return row | {"ratios": ratios, "unpaired": len(draws) - len(ratios)}


def physics_effect(overview: overviews.Overview, task: str) -> pd.DataFrame:
    """
    Compare the error with and without physics loss at equal settings, one row per architecture and a last one over all pairs.

    A pair is one start draw that both studies of an architecture scored. Both sides are read at the same grid and model step, the one with
    the smallest product of the two errors, which favours neither side.

    Returns
    -------
    pandas.DataFrame
        ``label``, number of ``pairs``, ``ratio`` (geometric mean of the error with over the one without physics loss), ``low`` and ``high``
        (two standard errors on either side), ``clear`` (``better``, ``worse``, ``not clear``, ``one pair`` or ``no pair``), the single
        ``ratios`` and ``unpaired``, the number of start draws without a finite error on both sides.

    Raises
    ------
    MissingEvidenceError
        If no architecture of the track has start trials in both studies.

    """
    found: dict[str, list[float | None]] = {}
    for (architecture, *_rest), sides in _started(overview, task).items():
        plain, physics = (_draws(sides[side], _shared(sides)) if side in sides else {} for side in (False, True))
        ratios = found.setdefault(architecture, [])
        for draw in dict.fromkeys((*plain, *physics)):
            without, with_loss = plain.get(draw, {}), physics.get(draw, {})
            both = [(without[setting], with_loss[setting]) for setting in without if setting in with_loss]
            first, second = min(both, key=math.prod, default=(None, None))
            ratios.append(None if first is None or second is None else second / first)
    rows = [_compared(visual_semantics.architecture_label(architecture), ratios) for architecture, ratios in found.items()]
    return pd.DataFrame([*rows, _compared(overviews.ALL_MATERIALS, list(chain.from_iterable(found.values())))])


def _is_scale(searched: Sequence[Any]) -> bool:
    """Return whether a recorded range is ``[low, high, step, log]`` and no list of values."""
    return len(searched) == _RANGE_PARTS and isinstance(searched[-1], bool)


def _has_numbers(searched: Sequence[Any]) -> bool:
    """Return whether all values of a list are numbers; off and on count as 0 and 1."""
    return all(isinstance(value, int | float) for value in searched)


def _has_places(searched: Sequence[Any]) -> bool:
    """Return whether the values of a setting have an order to place them by: a range, two values or several numbers."""
    return _is_scale(searched) or len(searched) == _EITHER_OR or (len(searched) > _EITHER_OR and _has_numbers(searched))


def _has_two_values(searched: Sequence[Any]) -> bool:
    """Return whether a setting takes two values alone: a list of two, or a range of one step such as 1 or 2 halvings."""
    if _is_scale(searched):
        low, high, step, _log = searched
        return step is not None and low + step == high
    return len(searched) == _EITHER_OR


def _place(value: Any, searched: Sequence[Any]) -> float:
    """Return where a value lies in its searched range, from -1 to 1, on the scale of the range; of two names the first is -1."""
    if not _is_scale(searched) and not _has_numbers(searched):
        return 2.0 * searched.index(value) - 1.0
    low, high, log = (searched[0], searched[1], searched[3]) if _is_scale(searched) else (min(searched), max(searched), False)
    scale = math.log if log else float
    return 2.0 * (scale(value) - scale(low)) / (scale(high) - scale(low)) - 1.0


def _fit(design: np.ndarray, response: np.ndarray, draws: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the least-squares coefficients of a design and their standard errors, refusing trials that cannot tell its terms apart.

    The two trials of a draw train the same network with and without physics loss, so what the model misses is alike in both. The standard
    errors therefore come from leaving out one whole draw at a time (jackknife around the full estimate); taken as independent, the trials
    would make them too small.
    """
    trials, terms = design.shape
    if trials < (needed := terms + _SPARE_TRIALS):
        message = f"{trials} scored {task} start trials exist, but {needed} are needed to tell the effects of the settings apart. "
        message += f"`{_STUDY_COMMAND.format(task=task)}` runs more."
        raise overviews.MissingEvidenceError(message)
    groups = [np.flatnonzero(draws == draw) for draw in np.unique(draws)]
    if apart := np.linalg.matrix_rank(design) == terms:
        inverse = np.linalg.inv(design.T @ design)
        left = [np.eye(len(own)) - design[own] @ inverse @ design[own].T for own in groups]
        apart = all(np.linalg.eigvalsh(block)[0] > _ALONE for block in left)
    if not apart:
        message = (
            f"{trials} scored {task} start trials exist, but some settings change only together or in one draw alone; more than {needed} are needed."
        )
        raise overviews.MissingEvidenceError(message)
    coefficients = inverse @ design.T @ response
    missed = response - design @ coefficients
    shifts = np.array([inverse @ design[own].T @ np.linalg.solve(block, missed[own]) for own, block in zip(groups, left, strict=True)])
    return coefficients, np.sqrt((len(groups) - 1) / len(groups) * (shifts**2).sum(axis=0))


def setting_effects(overview: overviews.Overview, task: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Estimate what each searched setting does to the error alone, and which two act together, from the start trials of a track.

    The logarithm of a trial's smallest error is fitted by least squares with an offset per architecture, every setting that all studies
    search, the physics loss, and the square of every setting with more than two values. A pair of settings is tested by adding its product.
    The standard errors take the two trials of a draw as one observation. An architecture without one of its two studies takes no part.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        The single effects, strongest first: ``setting``, ``ratio`` (error at three quarters of the searched range over that at one quarter,
        or at the second of two values, on and the larger number being the second), ``low`` and ``high`` (two standard errors) and ``clear``
        (``better``, ``worse`` or ``not clear``). ``attrs["without"]`` counts the start draws without a finite error.
        The pairs, strongest first: ``first``, ``second``, ``ratio`` (error after both changes over what the two changes, each made alone from
        the same start, multiply to), ``low``, ``high`` and ``noticeable``, which allows for the number of pairs, ``attrs["tested"]``;
        ``attrs["trials"]`` counts the trials used and ``attrs["architectures"]`` names those that took part.

    Raises
    ------
    MissingEvidenceError
        If no architecture has start trials in both studies, or the trials are too few or too alike for the number of effects.

    """
    paired = {key: sides for key, sides in _started(overview, task).items() if sides.keys() == _BOTH}
    both = list(paired.values())
    searched = [start.ranges for sides in both for start in sides.values()]
    names = [name for name in _shared(both[0]) if all(name in ranges and _has_places(ranges[name]) for ranges in searched)]
    records, errors, draws, without = [], [], [], 0
    for offset, sides in enumerate(both):
        shared = _shared(sides)
        for physics, start in sides.items():
            for draw, found in _draws(start, shared).items():
                if not found:
                    without += 1
                    continue
                values = dict(zip(shared, draw, strict=True))
                records.append([offset, *(_place(values[name], start.ranges[name]) for name in names), 1.0 if physics else -1.0])
                errors.append(math.log(min(found.values())))
                draws.append((offset, draw))
    # Two values are compared themselves, 2 apart; of a range its quarters, 1 apart.
    spans = {name: 2.0 if _has_two_values(both[0][False].ranges[name]) else 1.0 for name in names} | {_PHYSICS: 2.0}
    names.append(_PHYSICS)
    frame, response = pd.DataFrame(records, columns=["offset", *names], dtype=float), np.array(errors)
    numbers = np.array([list(dict.fromkeys(draws)).index(draw) for draw in draws])
    squares = frame[[name for name in names if spans[name] == 1.0]] ** 2
    design = np.column_stack([frame[names], squares, pd.get_dummies(frame["offset"], dtype=float)])
    coefficients, deviations = _fit(design, response, numbers, task)
    singles = [
        {"setting": overviews.words(name)} | _range(span * coefficient, span * deviation)
        for (name, span), coefficient, deviation in zip(spans.items(), coefficients, deviations, strict=False)  # the settings come first
    ]
    pairs = list(combinations(names, 2))
    needed = NormalDist().inv_cdf(1.0 - _LUCK / (2 * max(len(pairs), 1)))
    joint = []
    for first, second in pairs:
        coefficients, deviations = _fit(np.column_stack([frame[first] * frame[second], design]), response, numbers, task)
        effect, deviation, span = coefficients[0], deviations[0], spans[first] * spans[second]
        row = {"first": overviews.words(first), "second": overviews.words(second)} | _range(span * effect, span * deviation)
        joint.append(row | {"noticeable": bool(abs(effect) > needed * deviation)})
    alone, together = pd.DataFrame(_strongest_first(singles)), pd.DataFrame(_strongest_first(joint))
    alone.attrs["without"] = without
    labels = dict.fromkeys(visual_semantics.architecture_label(architecture) for architecture, *_rest in paired)
    together.attrs |= {"tested": len(pairs), "trials": len(response), "architectures": ", ".join(labels)}
    return alone, together
