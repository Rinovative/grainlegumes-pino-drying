"""Protect what the common start trials of the search say about the physics loss and the searched settings.

Responsibilities:
  - Check that a known effect of the physics loss, of single settings and of two settings together is found with its size and sign
  - Check which trials form a pair, and that every other one is counted or left out

Design principles:
  - Errors are invented from a stated formula, so every expected number is known without the code under test
  - Nothing is read from a file; a study is the summary its reader would return

This module does NOT:
  - Run a study or check the views that show the effects
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from src.analysis.evaluation import evaluation_overview as overviews
from src.analysis.evaluation import evaluation_run_discovery as discovery
from src.analysis.evaluation import evaluation_start_trials as start_trials

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

FLOW, DRYING = overviews.FLOW, overviews.DRYING
_RANGES = {"lr": [1e-4, 1e-2, None, True], "width": [16, 64, 8, False], "update": [3, 7, 1, False], "end_layers": [True, False]}
_RANGES |= {"halvings": [1, 2, 1, False]}  # two values written as a range, which have no square
_RANGES |= {"kinetics": ["a", "b", "c"]}  # names without an order, which no effect can be given for


def _trial(number: int, params: Mapping[str, Any], errors: Mapping[int, float], *, start: bool = True) -> discovery.StudyTrial:
    """Return a trial with its 95 % error by grid; its other errors are far off, so reading one of them shows."""
    predictions = tuple(discovery.TrialPrediction(stride, None, 50.0, error, 1e-3 * number, 0.1, 1.0, None) for stride, error in errors.items())
    return discovery.StudyTrial(number, "scored" if errors else "failed", None, None, params, predictions=predictions, start=start)


def _study(
    task: str, kind: str, physics: bool, trials: Sequence[discovery.StudyTrial], *, ranges: Mapping[str, Any], drying: str = "drying"
) -> overviews.Study:
    """Return a study of part 1 with the identity its producer records."""
    name = f"{kind}{'_physics' if physics else ''}_part-1_share-1-8"
    own = {"terms_on": [True, False]} if physics else {}
    identity = {"architecture": kind, "physics_loss": physics, "ranges": {**ranges, **own}, "judgement": {"measure": "final_q95"}}
    identity["datasets"] = {"transient_drying/" + drying: "digest"}
    return overviews.Study(f"flow/{name}", task, discovery.StudySummary(name, {}, tuple(trials), 0.49, identity), {})


def _overview(*studies: overviews.Study) -> overviews.Overview:
    """Return an overview that holds nothing but studies."""
    return overviews.Overview(pd.DataFrame(), {}, {}, studies, (), {}, {}, ())


def _track(draws: int) -> overviews.Overview:
    """
    Return the four studies of two architectures whose log error follows a formula of the places x from -1 to 1 of the settings.

    It is ``offset + 2 lr² + 0.3 lr - 0.6 width + 0.5 width update`` plus noise; the physics loss multiplies the error of the FNO by 0.8. Each
    study ends with a start trial without an error and with trials Optuna chose, whose tiny errors follow no formula.
    """
    studies, generator = [], np.random.default_rng(5)
    for kind, offset, factor in (("fno", 0.0, 0.8), ("uno", 1.0, 1.0)):
        points = [
            (x, int(w), int(u), bool(e), k)
            for x, w, u, e, k in zip(
                generator.uniform(-1, 1, draws),
                generator.integers(0, 7, draws),
                generator.integers(0, 5, draws),
                generator.integers(0, 2, draws),
                generator.choice(["a", "b", "c"], draws).tolist(),
                strict=True,
            )
        ]
        for physics in (False, True):
            trials = []
            for number, (x, w, u, end_layers, kinetics) in enumerate(points):
                params = {"lr": 10 ** (x - 3), "width": 16 + 8 * w, "update": 3 + u, "end_layers": end_layers, "kinetics": kinetics}
                params["halvings"] = 1 + number % 2
                params |= {"terms_on": number % 2 == 0} if physics else {}
                width, update = w / 3 - 1, u / 2 - 1
                log = offset + 2 * x**2 + 0.3 * x - 0.6 * width + 0.5 * width * update + generator.normal(0.0, 0.05)
                error = math.exp(log) * (factor if physics else 1.0)
                trials.append(_trial(number, params, {1: error, 2: 1.3 * error}))
            lost = {**trials[0].params, "lr": 5e-4}
            trials += [_trial(draws, lost, {}), *(_trial(draws + n, trials[n].params, {1: 1e-6 * n}, start=False) for n in range(1, 4))]
            studies.append(_study(DRYING, kind, physics, trials, ranges=_RANGES))
    return _overview(*studies)


def test_known_effects_are_found_with_their_size_and_sign() -> None:
    """
    Fault: a wrong scale, sign, offset or measure, a missing square that hides effects as noise, or trials of Optuna among the start trials.

    Also the two trials of a draw taken as independent: their ranges are then so narrow that the one of the width misses its true effect.
    """
    runs = _track(48)

    physics: Any = start_trials.physics_effect(runs, DRYING).set_index("label")
    assert physics["pairs"].to_dict() == {"FNO": 48, "U-NO": 48, overviews.ALL_MATERIALS: 96}
    assert physics["unpaired"].to_list() == [1, 1, 2]
    assert physics["clear"].to_list() == ["better", "not clear", "better"]
    for label, factor in (("FNO", 0.8), ("U-NO", 1.0), (overviews.ALL_MATERIALS, math.sqrt(0.8))):
        assert physics["low"][label] < factor < physics["high"][label]

    singles, pairs = start_trials.setting_effects(runs, DRYING)
    own: Any = singles.set_index("setting")
    known = {
        "learning rate": 0.3,
        "width": -0.6,
        "update size [power of two]": 0.0,
        "end layers": 0.0,
        "halvings": 0.0,
        "physics loss": math.log(0.8) / 2,
    }
    assert own.index[0] == "width"
    assert set(own.index) == set(known)  # neither a setting of one study alone nor one without an order
    for name, effect in known.items():
        assert own["low"][name] < math.exp(effect) < own["high"][name], name
    assert own["clear"]["width"] == "better"
    assert own["high"]["width"] / own["low"]["width"] < 1.3  # 1.5 where the square of the learning rate stays in the noise
    assert (singles.attrs["without"], pairs.attrs) == (4, {"tested": 15, "trials": 192, "architectures": "FNO, U-NO"})
    strongest: Any = pairs.iloc[0]
    assert pairs["noticeable"].to_list() == [True] + [False] * 14
    assert {strongest["first"], strongest["second"]} == {"width", "update size [power of two]"}
    assert strongest["low"] < math.exp(0.5) < strongest["high"]


def test_a_pair_is_one_draw_scored_on_both_sides_at_the_same_prediction() -> None:
    """
    Fault: pairs by position, by each side's own best grid, across drying Datasets or of a trial without a finite error.

    Draw 1 has its smallest product on grid 2 (0.45 against 0.6), so its ratio is 0.9 / 0.5; draw 2 was repeated and gives 0.5. Draws 3 and
    4 lack a finite error on one side, and the two U-NO studies are judged on different drying Datasets.
    """
    draws = [{"width": width} for width in (16, 24, 32, 40, 48)]
    plain = [_trial(0, draws[0], {1: 1.0, 2: 0.5}), _trial(1, draws[1], {}), _trial(2, draws[2], {1: math.inf}), _trial(3, draws[3], {1: 1.0})]
    plain += [_trial(4, draws[1], {1: 1.0}), _trial(5, draws[4], {1: 1.0}, start=False)]
    physics = [_trial(0, draws[3], {}), _trial(1, draws[2], {1: 1.0}), _trial(2, draws[1], {1: 0.5}), _trial(3, draws[0], {1: 0.6, 2: 0.9})]
    physics += [_trial(4, draws[4], {1: 9.0}, start=False)]
    physics = [dataclasses.replace(trial, params={**trial.params, "terms_on": True}) for trial in physics]
    ranges = {"width": _RANGES["width"]}
    studies = [_study(FLOW, "fno", on, trials, ranges=ranges) for on, trials in ((False, plain), (True, physics))]
    studies += [_study(FLOW, "uno", on, physics[2:3], ranges=ranges, drying=f"drying_{on}") for on in (False, True)]

    effects: Any = start_trials.physics_effect(_overview(*studies), FLOW).set_index("label")

    fno = effects.loc["FNO"]
    spread = (math.log(1.8) - math.log(0.5)) / 2  # standard error of the mean of two
    assert (fno["pairs"], fno["unpaired"], fno["ratios"]) == (2, 2, pytest.approx((1.8, 0.5)))
    assert (fno["ratio"], fno["low"]) == (pytest.approx(math.sqrt(0.9)), pytest.approx(math.sqrt(0.9) * math.exp(-2 * spread)))
    assert effects.loc["U-NO", ["pairs", "clear", "unpaired"]].to_list() == [0, "no pair", 2]
    assert effects.loc[overviews.ALL_MATERIALS, ["pairs", "unpaired"]].to_list() == [2, 4]


def test_too_few_trials_and_a_missing_study_are_said_in_one_sentence() -> None:
    """Fault: a fit through fewer or other trials than it needs, whose ranges would mean nothing, or an error that is no plain line."""
    runs = _track(4)
    with pytest.raises(overviews.MissingEvidenceError, match=r"^16 scored transient_drying start trials exist, but 21 are needed"):
        start_trials.setting_effects(runs, DRYING)
    # Widths drawn at both ends alone say nothing about a quarter and three quarters of the range.
    wide = _track(48)
    ends = [
        dataclasses.replace(trial, params={**trial.params, "width": 64 if trial.params["width"] > 40 else 16})
        for trial in wide.studies[0].summary.trials
    ]
    studies = [dataclasses.replace(own, summary=dataclasses.replace(own.summary, trials=tuple(ends))) for own in wide.studies[:2]]
    with pytest.raises(overviews.MissingEvidenceError, match="change only together"):
        start_trials.setting_effects(_overview(*studies), DRYING)
    alone = _overview(*runs.studies[::2])
    for answer in (start_trials.setting_effects, start_trials.physics_effect):
        with pytest.raises(overviews.MissingEvidenceError, match=r"slurm_ml\.sh optuna configs/03_learning/transient_drying/search\.yaml"):
            answer(alone, DRYING)
