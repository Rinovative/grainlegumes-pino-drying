"""Protect the overview of all finished networks: which files it reads, which runs it joins, their order and its statistics.

Responsibilities:
  - Check that the notebook opens no checkpoint, split or artifact and that no section fails
  - Check that seeds form one network and any other setting another, and that the order follows the plan's rule
  - Check the pairs of equal seeds, the short-to-full factor, the hours, the matrices and the charged heating plans against their definitions
  - Check that missing files give one line and an unreadable file its reason while the rest is shown

Design principles:
  - One synthetic storage root per session; a test that changes it writes its own small one
  - Expected numbers are computed from the files or by hand, never by the code under test

This module does NOT:
  - Check the pictures; the plot catalog draws every builder
"""

from __future__ import annotations

import dataclasses
import html
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import ipywidgets as widgets
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text
from support import configs, overview_runs

from src import common
from src.analysis.evaluation import evaluation_overview as overview
from src.analysis.evaluation import evaluation_overview_workspace as workspace
from src.analysis.evaluation import evaluation_run_discovery as run_discovery
from src.analysis.evaluation import evaluation_scores as scores

FLOW, DRYING = overview.FLOW, overview.DRYING
SEEDS = overview_runs.SEEDS
_V100 = "Tesla V100S-PCIE-32GB"
_LARGE = ("best_checkpoint.pt", "split_indices.pt", "analysis/artifacts/id/case_0000.npz")
_opened: list[str] | None = None


def _record_open(event: str, arguments: tuple[Any, ...]) -> None:
    """Note every file opened while a test listens; an audit hook sees each open, whichever library asks for it."""
    if _opened is not None and event == "open":
        _opened.append(str(arguments[0]))


sys.addaudithook(_record_open)


@pytest.fixture(scope="session")
def storage_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the synthetic storage root once, with the large files of a real run as unreadable placeholders."""
    root = tmp_path_factory.mktemp("overview")
    for config in overview_runs.write_storage(root).rglob("config.yaml"):
        for name in _LARGE:
            path = config.parent / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"not to be opened")
    return root


@pytest.fixture(scope="session")
def runs(storage_root: Path) -> overview.Overview:
    """Load the synthetic storage root once."""
    return overview.load_overview(storage_root)


def _texts(widget: widgets.Widget) -> str:
    """Return the HTML of a widget and all below it."""
    own = widget.value if isinstance(widget, widgets.HTML) else ""
    return own + "".join(_texts(child) for child in getattr(widget, "children", ()))


def _network(runs: overview.Overview, task: str, label: str) -> Any:
    """Return one compared network by its name."""
    networks = overview.compared_networks(runs, task)
    return networks[networks["label"] == label].iloc[0]


@pytest.mark.parametrize(("task", "plots"), [(FLOW, 12), (DRYING, 13)])
def test_the_notebook_opens_the_small_files_alone_and_shows_every_section(
    storage_root: Path, monkeypatch: pytest.MonkeyPatch, unencoded_figures: list[Any], task: str, plots: int
) -> None:
    """Airflow has no plot of training cases, as no such run exists; the search draws two."""
    monkeypatch.setattr(common.paths, "get_storage_root", lambda **_named: storage_root)
    monkeypatch.setattr(sys.modules[__name__], "_opened", [])
    notebook = json.loads((Path(__file__).resolve().parents[2] / "notebooks/05_eval_overview.ipynb").read_text(encoding="utf-8"))
    namespace: dict[str, Any] = {}
    shown = []
    for cell in (cell for cell in notebook["cells"] if cell["cell_type"] == "code"):
        *body, last = "".join(cell["source"]).splitlines(keepends=True)
        exec("".join(body), namespace)  # noqa: S102
        if "TASK" in namespace and "runs" not in namespace:
            namespace["TASK"] = task
        if last.startswith("questions."):
            shown.append(eval(last, namespace))  # noqa: S307
        else:
            exec(last, namespace)  # noqa: S102

    assert _opened is not None
    read = [path for path in _opened if path.startswith(str(storage_root))]
    assert {path.rpartition(".")[2] for path in read if "/scores/" not in path} == {"yaml", "json"}
    assert not [path for path in read if path.endswith(_LARGE)]
    assert namespace["runs"].issues == ()
    assert not [text for text in map(_texts, shown) if "View failed" in text]
    assert (len(shown), len(unencoded_figures)) == (14, plots)


def test_seeds_form_one_network_and_any_other_setting_another(tmp_path: Path) -> None:
    root = tmp_path / "03_experiments"
    plain = {"task": DRYING, "kind": "fno", "length": overview_runs.SHORT}
    for seed in SEEDS:
        overview_runs.write_run(root, configs.resolve(overview_runs.authored(**plain, seed=seed)))
    changes: tuple[tuple[str, str, Any], ...] = (
        ("run", "deterministic", False),
        ("data", "mirror", False),
        ("optimizer", "weight_decay", 0.01),
        ("training", "units_per_update", 8),
        ("training", "start_state_noise", 0.1),
        ("model", "output", "state"),
    )
    for section, name, value in changes:
        raw = overview_runs.authored(**plain)
        raw[section][name] = value
        overview_runs.write_run(root, overview_runs.resolved(raw, name))
    rows = overview.load_overview(tmp_path).rows
    seeds = sorted(tuple(sorted(group["seed"])) for _identity, group in rows.groupby("identity"))
    assert seeds == sorted([SEEDS, *[SEEDS[:1]] * len(changes)])


def test_networks_with_and_without_a_rollout_part_differ_in_that_one_part(tmp_path: Path) -> None:
    rollout = {"length_h": 32, "lr_scale": 1.0, "memory_batch": 1}
    for family, normal_share in (("plain", 1.0), ("rollout", 0.5)):
        for seed in SEEDS[:2]:
            raw = overview_runs.authored(DRYING, "fno", seed=seed)
            raw["training"] |= {"normal_share": normal_share, "units_per_update": 32, "rollout": rollout}
            config = overview_runs.resolved(raw, family)
            run_dir = overview_runs.write_run(tmp_path / "03_experiments", config)
            for role in ("validation", "confirmation"):
                overview_runs.write_score(run_dir, config, role=role)
    runs = overview.load_overview(tmp_path)
    identities = runs.rows.groupby("rollout")["identity"].agg(set)
    (reference,) = identities["rollout 50 %, 32 h"]

    effects = overview.part_effects(runs, DRYING, reference)

    assert effects[["part", "differs", "pairs"]].to_numpy().tolist() == [["rollout", "no rollout instead of rollout 50 %, 32 h", 2]]


def test_the_order_is_fastest_within_the_limit_then_error_and_nothing_missing_wins() -> None:
    rows = [
        ("fast", 0.45, 1.00, True),
        ("as fast, more accurate", 0.30, 1.09, True),
        ("slower, most accurate", 0.10, 1.20, True),
        ("within, no time", 0.05, math.nan, True),
        ("outside, better", 0.60, 0.10, False),
        ("outside, worse", 0.90, 0.01, False),
        ("infinite", math.inf, 0.001, False),
        ("missing", math.nan, 0.001, False),
    ]
    frame = pd.DataFrame(rows[::-1], columns=["name", "error", "seconds", "holds"])
    expected = ["as fast, more accurate", "fast", *[row[0] for row in rows[2:]]]
    assert overview.best_first(frame)["name"].tolist() == expected


def test_the_strongest_setting_is_found_whatever_the_form_of_its_relation_and_a_constant_one_is_left_out() -> None:
    rates = np.logspace(-4.0, -2.0, 16)
    searched = {"params:mode": "one", "params:width": [16, 32] * 8, "params:lr": rates}
    strengths = overview.setting_strengths(pd.DataFrame(searched | {"error": np.log10(rates / 1e-3) ** 2}, dtype=object))
    assert strengths.index.tolist() == ["params:lr", "params:width"]
    assert strengths["params:lr"] > 0.5 > strengths["params:width"]


def test_all_networks_hold_to_the_limit_of_the_track_where_a_study_has_a_wider_one(runs: overview.Overview) -> None:
    rows, trials = overview.all_networks(runs, FLOW), runs.rows[(runs.rows["task"] == FLOW) & runs.rows["trial"].notna()]
    between = trials[trials["holds"] & (trials["error"].astype(float) > overview.LIMITS[FLOW])]
    assert len(between) > 0
    assert not rows.loc[between.index, "holds"].any()


def test_a_part_is_compared_run_by_run_at_equal_seeds_and_a_run_without_a_partner_is_named(runs: overview.Overview) -> None:
    reference, variant = _network(runs, DRYING, "U-NO"), _network(runs, DRYING, "U-NO · without mirrored cases")
    decides = runs.rows[(runs.rows["role"] == "confirmation") & runs.rows["flow_run"].isna()]
    own, other = (
        decides[decides["identity"] == row["identity"]].set_index("seed", append=True)["error"].astype(float) for row in (variant, reference)
    )
    (lost,) = own.xs(SEEDS[-1], level="seed").index
    ours, theirs = own.droplevel(0), other.droplevel(0)
    fewer = dataclasses.replace(runs, rows=runs.rows.drop(index=lost))

    effects = overview.part_effects(fewer, DRYING, reference["identity"]).set_index("differs")

    ratios: Any = [ours[seed] / theirs[seed] for seed in SEEDS[:-1]]
    effect: Any = effects.loc["without mirrored cases"]
    assert effect["unpaired"] == f"{SEEDS[-1]}: only the reference"
    assert (effect["pairs"], effect["ratio"]) == (4, pytest.approx(math.prod(ratios) ** (1 / 4)))
    # Neither another architecture nor another number of cases is one changed part here, and the network on 1 h steps has no score at 4 h.
    assert set(effects["part"]) == {"mirrored cases", "grids", "physics loss"}
    assert "predicted with 1 h steps instead of 4 h" in effects.attrs["undecided"]


_BASE = {"grids": "1 (50%), 2 (50%)", "model steps": "4", "physics loss": True, "rollout": "rollout 50 %", "training length": 100, "width": 32}
_PATHS = {
    "grids": "data.coarse_shares",
    "model steps": "data.time_steps_h",
    "physics loss": "loss.physics.enabled",
    "rollout": "training.normal_share",
    "training length": "training.length",
    "width": "model.params.hidden_channels",
}


def _invented(changes: dict[str, dict[str, Any]], records: list[dict[str, Any]], *, plans: Any = None) -> overview.Overview:
    """
    Return an overview without files: networks by name with what they change of ``_BASE``, and scores by ``identity``, ``seed`` and ``error``.

    A score is a plain one of a drying at 4 h on validation unless its record says otherwise; its ``cases`` are the errors of its cases.
    """
    shown = {name: _BASE | {"modes": "8", "layers": "3"} | change for name, change in changes.items()}
    networks = {name: overview.Network({path: own[part] for part, path in _PATHS.items()}, "uno", own) for name, own in shown.items()}
    plain = {"task": DRYING, "family": "uno", "dataset": "data", "role": "validation", "check": "", "limit": 0.49, "holds": True, "stride": 1}
    plain |= {"step": 4.0, "invalid": 0, "seconds": 1.0, "share": 1.0, "mean_error": 0.1, "hours": 1.0, "device": "A", "train_cases": 8}
    rows = [plain | {"run": f"{own['identity']}-{own['seed']}"} | own for own in records]
    columns = [*dict.fromkeys((*(column.key for column in overview.COLUMNS), *overview._NAMES))]
    frame = pd.DataFrame([dict.fromkeys(columns) | row for row in rows], columns=columns, dtype=object).astype({"holds": bool})
    scored = {}
    for label, row in enumerate(rows):
        errors = row.get("cases", (row["error"],))
        cases = pd.DataFrame({"case_id": range(len(errors)), "material": "lentil", "mean": errors, "final": errors})
        scored[label] = scores.ScoredRun({"values": {"mean_error_interval": (0.0, 1.0)}}, cases, {})
    return overview.Overview(frame, networks, scored, (), (), {}, plans or {}, ())


def _seeded(identity: str, log_errors: tuple[float, ...], **names: Any) -> list[dict[str, Any]]:
    """Return one score per seed of the comparison from the logarithms of their errors."""
    return [{"identity": identity, "seed": seed, "error": math.exp(log), **names} for seed, log in zip(SEEDS, log_errors, strict=False)]


def test_an_effect_is_clear_beside_the_spread_of_all_repeated_networks_on_the_second_half() -> None:
    """
    Finds the spread of the few pairs in place of that of all seeds, and a verdict from the half that chose the networks.

    Around their means the logarithms deviate by 0.1 twice in the reference and in the variant and by 0.2 twice in a third network: the squares
    sum to 0.02 + 0.02 + 0.08 = 0.12 over 3 · 4 = 12 degrees of freedom, a variance of 0.01. The mean of five log ratios then has a standard
    error of sqrt(2 · 0.01 / 5) = 0.0632, and 0.12 is not clear although all five pairs agree on it. On the first half the variant is better.
    """
    spread, second = np.array([0.1, -0.1, 0.0, 0.0, 0.0]), {"role": "confirmation"}
    records = _seeded("reference", tuple(spread - 1.5)) + _seeded("reference", tuple(spread - 1.5), **second, invalid=2)
    records += _seeded("plain", tuple(spread - 1.9)) + _seeded("plain", tuple(spread - 1.38), **second)
    records += _seeded("other", tuple(2.0 * spread - 1.0)) + _seeded("other", tuple(2.0 * spread - 1.0), **second)
    records += _seeded("unscored", tuple(spread - 1.5)) + _seeded("unscored", (-1.5,), **second)
    changes: dict[str, dict[str, Any]] = {"reference": {}, "plain": {"physics loss": False}, "unscored": {"width": 64}}
    changes |= {"other": {"width": 16, "rollout": "no rollout"}}

    effects = overview.part_effects(_invented(changes, records), DRYING, "reference")

    (effect, partly) = effects.to_dict("records")
    assert (partly["part"], partly["clear"]) == ("width", "one pair")
    assert (effect["part"], effect["pairs"], effect["clear"]) == ("physics loss", 5, "not clear")
    assert (effect["ratio"], effect["standard_error"]) == (pytest.approx(math.exp(0.12)), pytest.approx(math.sqrt(0.004)))
    assert (effect["reference_invalid"], effect["invalid"]) == (2.0, 0.0)
    assert f"width 64 instead of 32 (seed {', '.join(map(str, SEEDS[1:]))})" in effects.attrs["undecided"]
    first_half = [record for record in records if "role" not in record]
    with pytest.raises(overview.MissingEvidenceError, match=r"the reference U-NO.*physics loss.*width 64"):  # all that is missing at once
        overview.part_effects(_invented(changes, first_half), DRYING, "reference")


def test_several_parts_are_shown_where_each_has_its_own_row_and_all_of_them_are_named_so() -> None:
    """Finds a length that follows from the grids as a second part, an untested part, and another training at another prediction setting in a row."""
    one_grid = {"grids": "1", "training length": 60}
    changes: dict[str, dict[str, Any]] = {
        "reference": {},
        "no physics": {"physics loss": False},
        "one grid": one_grid,
        "no rollout": {"rollout": "no rollout"},
        "two": {"physics loss": False, "rollout": "no rollout"},
        "all": {"physics loss": False, "rollout": "no rollout", **one_grid},
        "untested": {"physics loss": False, "width": 64},
    }
    halves = ("validation", "confirmation")
    records = [record for name in changes for role in halves for record in _seeded(name, (-1.0, -1.1), role=role)]
    for name in ("reference", "no rollout"):  # at another step, where both are slower
        records += [record for role in halves for record in _seeded(name, (-0.9, -0.9), role=role, step=2.0, seconds=2.0)]
    changes |= {"narrow": {"width": 16}, "narrow, no physics": {"width": 16, "physics loss": False}}  # without a score that decides
    records += [record for name in ("narrow", "narrow, no physics") for record in _seeded(name, (-1.0, -1.1))]

    table = overview.part_effects(_invented(changes, records), DRYING, "reference")
    effects = table.set_index("part")["differs"]

    assert sorted(effects.index) == ["all parts together", "grids", "model steps", "physics loss", "physics loss + rollout", "rollout"]
    assert effects["model steps"] == "predicted with 2 h steps instead of 4 h"
    assert effects["grids"].endswith("training length 60 instead of 100")
    assert table.attrs["undecided"].count("width 16 instead of 32") == 2  # alone and with the missing physics loss


def test_a_training_on_one_model_step_is_one_changed_part(tmp_path: Path) -> None:
    """Finds shares and start hours that follow from the steps as parts of their own, and a lost physics loss or another update or window as none."""
    mixture: dict[str, Any] = {"time_steps_h": [1.0, 2.0, 4.0], "time_step_shares": {"dt_1": 0.25, "dt_2": 0.25, "dt_4": 0.5}}
    for kind in ("uno", "urno"):
        for family, data, physics in (("mixture", mixture, True), ("four", {"time_steps_h": [4.0]}, True), ("two", {"time_steps_h": [2.0]}, False)):
            raw = overview_runs.authored(DRYING, kind, physics=physics)
            if family == "two" and kind == "urno":
                raw["temporal"]["sampling"]["rollout_length_h"] = 8.0
            elif family == "two":
                raw["training"]["units_per_update"] = 2
            overview_runs.write_run(tmp_path / "03_experiments", overview_runs.resolved(raw, family, **data))
    networks = {(own.family.removeprefix("pi-"), own.shown["model steps"]): own for own in overview.load_overview(tmp_path).networks.values()}

    for kind, own in (("uno", "update size"), ("urno", "memory window [h]")):
        alone = overview.changed_parts(networks[kind, "1, 2, 4"], networks[kind, "4"])
        assert alone == {"model steps": "trained with 4 h steps instead of 1, 2, 4 h"}
        assert set(overview.changed_parts(networks[kind, "1, 2, 4"], networks[kind, "2"])) == {"model steps", "physics loss", own}


def test_a_held_out_role_is_judged_by_the_mean_over_all_seeds() -> None:
    """
    Finds a verdict by the worst or by fewer seeds, cases counted once per seed, and a second score of one seed that hides the verdict.

    The shares 1, 1, 1, 0.95 and 0.8 have the mean 0.95, which holds. Over the seeds the three cases have the final errors (0 · 3 + 10 · 2) / 5
    = 4, 3 and 5, with the median 4, while the median of all 15 values is 3.
    """
    shares, held_out = (1.0, 1.0, 1.0, 0.95, 0.8), {"role": "id_test"}
    records = _seeded("judged", (-1.0,) * 5, **held_out) + _seeded("lacking", (-1.0,) * 4, **held_out)
    for record, share, first in zip(records, shares, (0.0, 0.0, 0.0, 10.0, 10.0), strict=False):
        record.update(share=share, cases=(first, 3.0, 5.0))
    records.append(records[0] | {"invalid": 1})  # the same prediction scored once more, beside the own solver
    runs = _invented({"judged": {}, "lacking": {"width": 64}}, records)

    verdicts, every = overview.held_out_scores(runs)

    (verdict,) = verdicts.to_dict("records")
    assert (verdict["Share within 0.5"], verdict["Holds"]) == (pytest.approx(0.95), True)
    assert (verdict["Mean final error [points]"], verdict["Median final error [points]"]) == (pytest.approx(4.0), pytest.approx(4.0))
    assert (len(every), verdict["Invalid cases"], every["Invalid cases"].sum()) == (10, 0, 1)


def test_one_case_alone_and_many_cases_take_the_fastest_admitted_setting_of_each_method() -> None:
    """
    Finds a setting above the limit, a time on another card, a ratio between two processors or sets of cases, and solver time as process time.

    The own solver is faster on other cases, which the networks were not timed on. Of the cases on the node one is not timed on the card.
    """
    machine = {"a": "2 cores of A", "b": "2 cores of B", "ada": overview_runs.ADA, "v100": _V100, "node": "32 cores of A"}
    rows = [
        ("Networks", "two_cores", machine["a"], 6.0, True, None),
        ("Networks", "two_cores", machine["a"], 1.0, False, None),
        ("Networks", "gpu", machine["v100"], 0.01, True, None),
        ("Networks", "gpu", machine["ada"], 0.05, True, None),
        ("Own solver", "two_cores", machine["b"], 2.0, True, None),
        ("Own solver", "node", machine["node"], 1.5, True, None),
        ("Own solver", "node", machine["node"], 0.5, True, None),
        ("COMSOL coarse", "two_cores", None, 120.0, True, 150.0),
    ]
    frame = pd.DataFrame(rows, columns=["method", "resource", "machine", "seconds", "eligible", "process_seconds"], dtype=object)

    timed: list[Any] = [{"first": seconds} for seconds in frame["seconds"]]
    timed[5] = {"first": 1.0, "second": 2.0}
    evidence = ["same"] * 6 + ["other", "same"]

    table = overview.one_case_and_many(frame.assign(setting="any", evidence=evidence, timed=timed)).set_index("Method")

    numbers = table[[name for name in table if not str(name).startswith("Setting")]].astype(float).to_numpy()
    lacks = math.nan
    expected = [[6.0, 0.05, 1.0, 1.0, lacks], [2.0, 1.5, lacks, 20.0, lacks], [120.0, lacks, 20.0, lacks, 150.0], [lacks] * 5]
    np.testing.assert_allclose(numbers, expected)


def test_a_short_training_and_a_trial_find_the_full_training_of_the_same_network(runs: overview.Overview) -> None:
    rows = runs.rows[(runs.rows["task"] == FLOW) & runs.rows["flow_run"].isna() & (runs.rows["role"] == "validation")]
    rows = rows[(rows["network"] == "U-NO") & rows["physics"].eq(False)]
    errors = rows[rows["seed"] == SEEDS[0]].pivot_table(index="width", columns="length", values="error", aggfunc="first").astype(float)
    chose: Any = rows[(rows["seed"] == overview_runs.CHOOSING) & rows["trial"].isna()]["error"].item()
    ratios = [*(errors[overview_runs.FULL] / errors[overview_runs.SHORT]), chose / rows[rows["trial"] == 3]["reached"].item()]
    row: Any = overview.short_against_full(runs, FLOW)[0].loc["uno"]
    assert (row["Pairs"], row["Factor full/short"]) == (4, pytest.approx(math.prod(ratios) ** (1 / 4)))

    (study,) = overview.full_training(runs, FLOW).values()
    trained: Any = study.set_index("Trial").loc[3]
    assert (trained["Seeds"], trained["Full: 95 % error [points]"]) == (1, pytest.approx(chose))
    assert _network(runs, FLOW, "U-NO")["seeds"] == SEEDS  # the seed that chose it is not compared
    assert trained["Expected: 95 % error [points]"] == pytest.approx(0.8 * trained["Short: 95 % error [points]"])
    assert study.set_index("Trial").loc[5, "Seeds"] == 0  # its rate rounds alike, but a full training keeps every digit
    assert study["Seconds per case"].is_monotonic_increasing


@pytest.mark.usefixtures("unencoded_figures")
def test_two_lengths_pair_only_where_nothing_else_differs_and_the_rest_is_named(tmp_path: Path) -> None:
    """Two plain runs whose rates round alike and two scores on different Datasets are no pair."""
    for kind, rate, dataset in (("fno", 3.9e-4, overview_runs.DATASET), ("uno", 3.94e-4, overview_runs.DATASET), ("pi-uno", 3.9e-4, "other")):
        for length in (overview_runs.SHORT, overview_runs.FULL):
            raw = overview_runs.authored(FLOW, kind.removeprefix("pi-"), length=length, physics=kind.startswith("pi-"))
            raw["optimizer"]["lr"] = rate if length == overview_runs.SHORT else 3.9e-4
            config = configs.resolve(raw)
            run_dir = overview_runs.write_run(tmp_path / "03_experiments", config)
            overview_runs.write_score(run_dir, config, dataset=dataset if length == overview_runs.SHORT else overview_runs.DATASET)
    overview_runs.write_run(tmp_path / "03_experiments", configs.resolve(overview_runs.authored(FLOW, "fno", physics=True)))  # not scored yet
    runs = overview.load_overview(tmp_path)

    table = overview.short_against_full(runs, FLOW)[0]

    assert (table["Network"].iloc[-1], table["Pairs"].iloc[-1]) == ("FNO", 1)
    named = _texts(workspace.short_against_full(runs, FLOW)).partition("Without a partner")[2]
    assert [name in named for name in ("PI-U-NO", " U-NO", "PI-FNO", " FNO")] == [True, True, True, False]


def test_the_hours_count_the_cases_still_drying_once_for_all_seeds_and_end_below_five(runs: overview.Overview) -> None:
    network = _network(runs, DRYING, "U-NO")
    frame = overview.errors_over_hours(runs, overview.compared_networks(runs, DRYING))["U-NO"].set_index("hour")
    assert frame.loc[[39, 40, 49], "running"].tolist() == [12, 11, 10]  # the first case ends at 39 h, the next one 9 h later
    assert (frame.index[-1], frame["running"].iloc[-1]) == (102, 5)
    last = [course[1, course[0] == 102] for label in network["rows"] for course in runs.scored[label].hourly.values()]
    assert frame["median"].iloc[-1] == pytest.approx(np.median(np.concatenate(last)))


@pytest.mark.usefixtures("unencoded_figures")
def test_the_matrices_compare_like_with_like_and_name_the_best_and_the_absent_pairs(runs: overview.Overview) -> None:
    pairs = overview.flow_drying_pairs(runs)
    flow, drying = pairs["chosen"].iloc[0][["flow", "drying"]]
    error = pairs["error"].to_dict()
    assert pairs["error"].shape == (4, 6)
    assert error[drying][flow] <= overview.CHAIN_LIMIT
    close = pairs["seconds"] < 1.1 * np.nanmin(pairs["seconds"].to_numpy())
    assert close.loc[flow, drying]
    assert error[drying][flow] == np.nanmin(pairs["error"].where(close).to_numpy())
    # Every cell of a column has the drying network's own best step, also where the pair would hold the limit at another.
    assert error["U-NO"]["FNO"] > overview.CHAIN_LIMIT
    # A flow and a drying run of different seeds are no pair.
    assert math.isnan(error["RNO"]["PI-FNO"])
    assert "PI-FNO with RNO" in _texts(workspace.flow_drying_pairs(runs))
    # A network that trained on the full grid is no evidence for a prediction finer than the training, and one seed of five no winner.
    matrix = overview.trained_on_predicted_on(runs, DRYING)["uno"]["error"]
    assert [name.partition(" of ")[0] for name in matrix.index] == ["Winner, trained on 1", "Trial 1"]
    assert matrix.isna().to_numpy().tolist() == [[False, False, True], [False, False, False]]
    # A start trial that ended without an error stands there without a number, also one without a run; one on the full grid does not.
    (study,) = [study for study in runs.studies if study.task == DRYING and not study.summary.identity["physics_loss"]]
    lost = [run_discovery.StudyTrial(30 + grid, "no_room", None, None, {"grid_1": 1 - grid, "grid_10": 4}, start=True) for grid in (0, 1)]
    failed = dataclasses.replace(study, summary=dataclasses.replace(study.summary, trials=(*study.summary.trials, *lost)))
    matrix = overview.trained_on_predicted_on(dataclasses.replace(runs, studies=(failed,)), DRYING)["uno"]["error"]
    assert [name for name, row in matrix.iterrows() if row.isna().all()] == [f"Trial 31 of {study.name}, trained on 10: no room"]


def test_scores_on_several_grids_stand_apart_and_a_pair_has_the_best_grid_of_each_network(tmp_path: Path) -> None:
    root = tmp_path / "03_experiments"
    shapes: tuple[dict[str, Any], ...] = ({}, {"halvings": 1, "middle_layers": 3}, {"halvings": 1, "middle_layers": 1, "end_layers": True})
    for seed in SEEDS:
        flow = configs.resolve(overview_runs.authored(FLOW, "fno", seed=seed))
        run_dir = overview_runs.write_run(root, flow)
        for stride in (None, 5):  # the coarser grid is the faster one and holds the limit
            overview_runs.write_score(run_dir, flow, stride=stride)
        for shape in shapes:
            drying = configs.resolve(overview_runs.authored(DRYING, "uno", seed=seed, **shape))
            run_dir = overview_runs.write_run(root, drying)
            for stride in (None, 2):
                for role in ("validation", "confirmation"):
                    overview_runs.write_score(run_dir, drying, role=role, stride=stride)
                overview_runs.write_score(run_dir, drying, role="confirmation", stride=stride, flow_config=flow)
                overview_runs.write_score(run_dir, drying, role="confirmation", stride=stride, flow_config=flow, flow_stride=5, factor=1.1)
    overview_runs.write_score(run_dir, drying, role="id_test", flow_config=flow, flow_stride=5)
    runs = overview.load_overview(tmp_path)

    rows = overview.all_networks(runs, DRYING)
    assert rows["stride"].value_counts().to_dict() == {1: 15, 2: 15}
    assert set(rows["layers"]) == {"7 (2-3)", "5 (1-3)", "5 (1-1-e)"}  # two shapes of as many layers
    chosen = runs.rows[(runs.rows["stride"] == 2) & (runs.rows["flow_stride"] == 5) & (runs.rows["role"] == "confirmation")]
    pairs = overview.flow_drying_pairs(runs)["error"]
    assert sorted(pairs.to_numpy().ravel()) == pytest.approx(sorted(chosen["error"].astype(float).groupby(chosen["identity"]).mean()))
    reference = rows[rows["layers"] == "7 (2-3)"]["identity"].iloc[0]
    assert "predicted on grid stride 1 instead of 2" in overview.part_effects(runs, DRYING, reference)["differs"].tolist()
    _verdicts, held_out = overview.held_out_scores(runs)
    assert held_out[["Airflow", "Predicted grid"]].to_numpy().tolist() == [["FNO, grid 5", "1"]]


def _write_chain(root: Path, kinds: dict[str, dict[str, Any]]) -> dict[str, tuple[dict[str, Any], Path]]:
    """Write a flow network and drying networks at every seed with their pairs on both halves, and return config and folder of the first by kind."""
    written: dict[str, tuple[dict[str, Any], Path]] = {}
    for seed in SEEDS:
        flow = configs.resolve(overview_runs.authored(FLOW, "fno", seed=seed))
        overview_runs.write_score(flow_dir := overview_runs.write_run(root, flow), flow)
        written.setdefault("flow", (flow, flow_dir))
        for kind, score in kinds.items():
            if seed not in score.get("trained", SEEDS):
                continue
            config = configs.resolve(overview_runs.authored(DRYING, kind.removeprefix("pi-"), seed=seed, physics=kind.startswith("pi-")))
            run_dir = overview_runs.write_run(root, config)
            overview_runs.write_score(run_dir, config, step_h=4.0)
            overview_runs.write_score(run_dir, config, step_h=4.0, flow_config=flow, factor=0.5)
            if seed in score["seeds"]:
                path = overview_runs.write_score(run_dir, config, step_h=4.0, role="confirmation", flow_config=flow, factor=score["factor"])
                for file in path.parent.glob(f"{path.stem}.*") if score.get("twice") else ():
                    shutil.copy(file, file.with_name(f"{path.stem}__again{file.suffix}"))
            written.setdefault(kind, (config, run_dir))
    return written


def test_the_best_pair_is_chosen_on_the_second_half_where_every_seed_counts_once(tmp_path: Path) -> None:
    """
    Finds a pair chosen on the first half, by fewer seeds or one that chose, a double or a test score, and a time without its airflow.

    The RNOs are faster than the U-NO: one lacks the score of a seed, the other one was never trained with it.
    """
    root, good = tmp_path / "03_experiments", {"seeds": SEEDS, "factor": 0.8}
    kinds = {"fno": good | {"factor": 3.0}, "rno": good | {"seeds": SEEDS[:-1]}, "pi-rno": good | {"trained": SEEDS[:-1]}}
    kinds |= {"urno": good | {"twice": True}, "uno": good}
    written = _write_chain(root, kinds)
    (drying, run_dir), (flow, flow_dir), tested = written["uno"], written["flow"], configs.resolve(overview_runs.authored(FLOW, "uno"))
    # Both networks are faster on a grid that one seed alone was scored on, and the airflow is slower in a check.
    overview_runs.write_score(run_dir, drying, step_h=4.0, stride=5)
    overview_runs.write_score(flow_dir, flow, stride=5)
    overview_runs.write_score(flow_dir, flow, checks=("last",), pace=9.0)
    overview_runs.write_run(root, tested)
    overview_runs.write_score(run_dir, drying, step_h=4.0, role="id_test", flow_config=tested)
    for task, kind in ((FLOW, "fno"), (DRYING, "uno")):  # the seed that chose both networks has no pair
        chose = configs.resolve(overview_runs.authored(task, kind, seed=overview_runs.CHOOSING))
        overview_runs.write_score(overview_runs.write_run(root, chose), chose)

    pairs = overview.flow_drying_pairs(overview.load_overview(tmp_path))

    (chosen,) = pairs["chosen"].to_dict("records")
    assert (chosen["flow"], chosen["drying"]) == ("FNO", "U-NO")
    spent = overview_runs.score_seconds(written["uno"][0], step_h=4.0) + overview_runs.score_seconds(written["flow"][0], step_h=None)
    assert chosen["seconds"] == pytest.approx(spent)
    reasons = dict(pairs["absent"][["drying", "reason"]].itertuples(index=False, name=None))
    lacking, every = f"no score of seed {SEEDS[-1]}", ", ".join(map(str, SEEDS))
    untrained = f"no first-half score of seed {SEEDS[-1]} and {lacking}"
    assert reasons == {"RNO": lacking, "PI-RNO": untrained, "U-RNO": f"several scores of seed {every}"}


def test_the_pay_off_counts_whole_nodes_and_every_finished_training(tmp_path: Path) -> None:
    """Finds hours or seconds of other cores or code, a mean over unpaired cases, a failed setting, another or a choosing pair, lost trainings."""
    root, good = tmp_path / "03_experiments", {"seeds": SEEDS, "factor": 0.8}
    written = _write_chain(root, {"uno": good, "fno": good | {"factor": 3.0}})
    diverged = configs.resolve(overview_runs.authored(DRYING, "rno"))
    overview_runs.write_run(root, diverged, status="unsuccessful")
    (flow, _flow_dir), (other, other_dir), run_dir = written["flow"], written["fno"], written["uno"][1]
    # Beside the node of 32 cores A the own solver ran on a larger one, and on the held-out role on a processor where two settings are timed.
    # The fastest setting of both sides has the error ``off``: above the limit on validation, infinite on the held-out role, where finite ones count.
    for role, seed, error, off, node, solved in (
        ("validation", SEEDS[0], 0.3, 0.8, (64, "A"), 0.94),
        ("id_test", SEEDS[1], 0.7, math.inf, (32, "B"), 0.02),
    ):
        pair = [configs.resolve(overview_runs.authored(task, kind, seed=seed)) for task, kind in ((FLOW, "fno"), (DRYING, "uno"))]
        look: dict[str, Any] = {"pair": pair, "role": role}
        networks = {"batch 1": ("a", [0.3, 0.3], error), "batch 32": ("a", [0.05, 0.03], error), "batch 128": ("a", [0.001, 0.001], off)}
        overview_runs.write_timing(run_dir, "networks", networks, resource="gpu", **look)
        for own, seconds in (((32, "A"), 1.84), (node, solved)):
            solver = {"fine": ("solver", [seconds] * 2, error)}
            if (role, own) != ("id_test", (32, "A")):
                solver["coarse"] = ("solver", [0.002] * 2, 0.8)
            overview_runs.write_timing(run_dir, "solver", solver, resource="node", node=own, **look)
        overview_runs.write_timing(run_dir, "comsol", {"own": ("COMSOL fine", [1.0], 0.0), "mesh": ("COMSOL coarse", [None, 144.48], error)}, **look)
    fast: dict[str, Any] = {"points": {"batch 1": ("b", [0.001, 0.001], 0.3)}, "resource": "gpu"}
    overview_runs.write_timing(other_dir, "networks", **fast, pair=(flow, other))
    chose = [configs.resolve(overview_runs.authored(task, kind, seed=overview_runs.CHOOSING)) for task, kind in ((FLOW, "fno"), (DRYING, "uno"))]
    overview_runs.write_timing([overview_runs.write_run(root, config) for config in chose][1], "networks", **fast, pair=chose)
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in root.rglob("summary.json")]
    hours = math.fsum(summary["elapsed_seconds"] for summary in summaries) / 3600.0
    runs = overview.load_overview(tmp_path)

    table = overview.pay_off(runs)

    # 3200 core hours on 32 cores are 100 h of a node, 144.48 s on two of them 9.03 s; the pair trained for 60 h.
    data, saved = np.array([100.0] * 6 + [50.0] * 2), np.array([9.0, 1.8, 9.0, math.nan, 9.0, 1.8, 4.485, 0.9])
    assert len(summaries) == 18
    for label, work in (("the pair", 60.0), ("all trainings", hours)):
        expected = pytest.approx((data + work) * 3600.0 / saved, abs=1, nan_ok=True)
        assert table[f"Pays from case, {label}"].to_numpy(dtype=float) == expected
    spent = table["Networks [GPU s per case]"].to_numpy(dtype=float)
    assert table["Times faster"].to_numpy(dtype=float) == pytest.approx((saved + spent) / spent, rel=1e-3, nan_ok=True)
    assert table[["Role", "Seed"]].to_numpy().tolist() == [["ID test", str(SEEDS[1])]] * 4 + [["Validation", str(SEEDS[0])]] * 4
    opponents: list[list[str | int | None]] = [["COMSOL coarse", "mesh", 1], ["Own solver", "fine", 2]] * 4
    opponents[3] = ["Own solver", None, 0]
    assert table[["Against", "Opponent setting", "Paired cases"]].to_numpy().tolist() == opponents
    without = {path: timing for path, timing in runs.timings.items() if timing["identity"]["resource"] != "node"}
    table = overview.pay_off(dataclasses.replace(runs, timings=without))
    assert table["Networks [GPU s per case]"].dropna().tolist() == pytest.approx([0.03, 0.03])
    assert table[["Pays from case, the pair", "Opponent [node s per case]", "Data [node h]"]].isna().to_numpy().all()
    other_code = {path: {**timing, "identity": timing["identity"] | {"code": timing["identity"]["method"]}} for path, timing in runs.timings.items()}
    table = overview.pay_off(dataclasses.replace(runs, timings=other_code, training_hours=[*runs.training_hours, None]))
    assert table[["Opponent setting", "All trainings [GPU h]", "Pays from case, all trainings"]].isna().to_numpy().all()


@pytest.mark.parametrize(("role", "fastest"), [("validation", 2.0), ("id_test", 1.0)])
def test_a_method_on_other_hardware_stands_apart_and_only_a_timed_setting_is_ringed(
    runs: overview.Overview, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, fastest: float
) -> None:
    """Finds two cards or nodes under one name, a ring without a time, and one that an error of a held-out role chose; validation holds the limit."""
    look: dict[str, Any] = {"pair": [configs.resolve(overview_runs.authored(task, "uno")) for task in (FLOW, DRYING)], "role": role}
    networks, solver = {"coarse": ("a", [1.0], 0.9), "fine": ("a", [2.0], 0.1)}, {"fine": ("solver", [3.0], 0.1)}
    mesh = {name: ("COMSOL coarse", [9.0], 0.1) for name in ("mesh", "tolerance")}
    files = [overview_runs.write_timing(tmp_path, "networks", networks, resource="gpu", gpu=gpu, **look) for gpu in (_V100, overview_runs.ADA)]
    files += [overview_runs.write_timing(tmp_path, "solver", solver, resource="node", node=node, **look) for node in ((32, "A"), (36, "B"))]
    chose = [configs.resolve(overview_runs.authored(task, "uno", seed=overview_runs.CHOOSING)) for task in (FLOW, DRYING)]
    chosen_by = overview_runs.write_run(tmp_path, chose[1])  # a faster pair, by which the network was chosen
    files.append(overview_runs.write_timing(chosen_by, "networks", {"coarse": ("a", [0.5], 0.1)}, resource="gpu", pair=chose, role=role))
    files.append(overview_runs.write_timing(tmp_path, "comsol", {"none": ("COMSOL fine", [None], 0.1), **mesh}, **look))
    timings = {path: json.loads(path.read_text(encoding="utf-8")) for path in files}
    by_comsol = json.loads(files[1].read_text(encoding="utf-8").replace('"seconds_per_case": 1.0', '"seconds_per_case": 0.2'))
    by_comsol["identity"]["flow_run"] = None  # a faster drying network on COMSOL's airflow is no pair
    timings[tmp_path / "comsol-airflow.json"] = by_comsol
    monkeypatch.setattr(workspace.plots, "plot_relations", draw := Mock(return_value=widgets.HTML()))

    workspace.test_results(dataclasses.replace(runs, timings=timings))

    (drawn,) = draw.call_args.args[0].values()
    ringed = {name.replace("\n", " "): x for name, x in drawn.dropna(subset="name").set_index("name")["x"].items()}
    cards, nodes = ("Networks (GPU)", f"Networks ({_V100})"), ("Own solver (32 cores of A)", "Own solver (36 cores of B)")
    assert ringed == dict.fromkeys(cards, fastest) | dict.fromkeys(nodes, 3.0) | ({} if role == "id_test" else {"COMSOL coarse": 9.0})
    other_step = json.loads(files[1].read_text(encoding="utf-8"))
    other_step["identity"]["setting"] |= {"step_h": 8.0}  # a held-out role must not choose between two steps of the networks either
    both = overview.chain_methods(dataclasses.replace(runs, timings={files[1]: timings[files[1]], tmp_path / "other-step.json": other_step}))
    assert both["eligible"].any() == (role == "validation")
    alone = overview.chain_methods(dataclasses.replace(runs, timings={files[0]: timings[files[0]]}))
    assert set(alone["name"]) == {f"Networks ({_V100})"}


def test_a_time_from_another_card_is_not_compared_and_names_the_command(tmp_path: Path) -> None:
    """Finds it in a network or in a pair, where that of a test role must not take its place."""
    root, (flow, drying) = tmp_path / "03_experiments", [configs.resolve(overview_runs.authored(task, "fno")) for task in (FLOW, DRYING)]
    run_dir = overview_runs.write_run(root, flow)
    overview_runs.write_score(run_dir, flow, gpu=_V100)
    overview_runs.write_score(run_dir, flow, role="id_test")
    overview_runs.write_score(overview_runs.write_run(root, drying), drying, role="confirmation", flow_config=flow)
    runs = overview.load_overview(tmp_path)
    seconds = runs.rows.set_index(["task", "role"])["seconds"]
    assert seconds[[(FLOW, "validation"), (DRYING, "confirmation")]].tolist() == [None, None]
    (issue,) = runs.issues
    assert f"--gres gpu:rtx6000ada:1 score {run_dir} --role validation" in issue


def test_training_hours_on_several_cards_carry_the_names_of_all(runs: overview.Overview) -> None:
    rows = runs.rows.assign(device=runs.rows["seed"].map(dict(zip(SEEDS, "ABABA", strict=True))))
    assert set(overview.compared_networks(dataclasses.replace(runs, rows=rows), FLOW)["device"]) == {"A; B"}


def test_every_trial_of_a_track_is_shown_and_the_ones_that_won_are_marked(runs: overview.Overview) -> None:
    flow, drying = (overview.all_trials(runs, task) for task in (FLOW, DRYING))
    assert (len(flow), flow.loc[flow["won"], "trial"].tolist()) == (6, [3])
    assert drying["family"].value_counts().to_dict() == {"uno": 6, "pi-uno": 6}


def test_studies_of_two_datasets_stay_two(tmp_path: Path) -> None:
    """Finds a study that takes the place of the one with the same name on another Dataset."""
    path = overview_runs.write_study(tmp_path / "03_experiments", FLOW, "uno", trials=3)
    other = path.parents[2].with_name("other") / path.relative_to(path.parents[2])
    other.parent.mkdir(parents=True)
    other.write_bytes(path.read_bytes())
    table, trials = overview.search(overview.load_overview(tmp_path), FLOW)
    assert table["Study"].tolist() == list(trials) == [f"{own.parents[2].name}/{own.parent.name}" for own in sorted((path, other))]


def test_a_faster_architecture_is_clear_only_beyond_the_stricter_of_both_factors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finds the looser factor, a winner that misses the limit in a ratio, and the physics loss counted as chance."""

    def verdicts(pi_uno: float) -> tuple[pd.DataFrame, float]:
        seconds = {"fno": 1.0, "uno": 0.4, "rno": 3.0, "urno": 0.1, "pi-fno": 1.2, "pi-uno": pi_uno, "pi-rno": 3.3, "pi-urno": 2.2}
        won = pd.DataFrame([{"family": name, "seconds": value, "holds": name != "urno", "complete": True} for name, value in seconds.items()])
        monkeypatch.setattr(overview, "compared_networks", lambda *_arguments: won)
        luck = np.std(np.log([1.2, pi_uno / 0.4, 1.1]), ddof=1) / math.sqrt(2.0)
        nothing: Any = None
        return overview.architecture_speeds(nothing, DRYING).set_index("Compared"), math.exp(2.0 * luck)

    calm, _factor = verdicts(0.5)
    assert calm["Difference"].tolist() == ["clear", "not clear", "clear", "clear"]
    assert calm["Pairs of winners"].tolist() == [2, 1, 2, 1]
    assert calm["Clear from a factor of"].tolist() == [1.6] * 4
    assert calm.loc["U-NO against FNO", "Ratio of the seconds"] == pytest.approx(math.sqrt(0.4 * 0.5 / 1.2))
    lucky, factor = verdicts(4.0)
    assert lucky.loc["RNO against FNO", "Clear from a factor of"] == pytest.approx(factor)
    assert lucky.loc["RNO against FNO", "Difference"] == "not clear"


def test_an_infinite_error_never_wins_and_hides_no_table(tmp_path: Path, unencoded_figures: list[Any]) -> None:
    root, flow = tmp_path / "03_experiments", configs.resolve(overview_runs.authored(FLOW, "fno"))
    overview_runs.write_score(overview_runs.write_run(root, flow), flow)
    for subset in (32, 64):
        for seed, invalid in zip(SEEDS, (3, 4), strict=False):  # one case of every material or more
            config = overview_runs.resolved(overview_runs.authored(DRYING, "uno", seed=seed), "cases", train_subset=subset)
            run_dir = overview_runs.write_run(root, config)
            overview_runs.write_score(run_dir, config, invalid=invalid)
            for airflow in (None, flow):
                overview_runs.write_score(run_dir, config, role="confirmation", invalid=invalid, flow_config=airflow)
    runs = overview.load_overview(tmp_path)

    assert overview.flow_drying_pairs(runs)["chosen"].empty
    with pytest.raises(overview.MissingEvidenceError):  # its architecture has no winner
        overview.trained_on_predicted_on(runs, DRYING)
    assert overview.compared_networks(runs, DRYING)["invalid"].tolist() == [7]
    sections = (workspace.training_cases(runs, DRYING), workspace.flow_drying_pairs(runs), workspace.errors_over_hours(runs, DRYING))
    text = "".join(map(_texts, sections))
    assert "View failed" not in text
    assert ">∞<" in text
    assert not [note for figure in unencoded_figures for note in figure.findobj(Text) if "best" in note.get_text()]


def test_the_hours_name_a_best_network_only_once_every_comparison_seed_is_scored(tmp_path: Path, unencoded_figures: list[Any]) -> None:
    def named() -> bool:
        unencoded_figures.clear()
        assert "View failed" not in _texts(workspace.errors_over_hours(overview.load_overview(tmp_path), DRYING))
        return any("best network" in note.get_text() for figure in unencoded_figures for note in figure.findobj(Text))

    for seed in SEEDS:
        if seed == SEEDS[-1]:
            assert not named()
        config = configs.resolve(overview_runs.authored(DRYING, "uno", seed=seed))
        overview_runs.write_score(overview_runs.write_run(tmp_path / "03_experiments", config), config)
    assert named()


def test_a_run_without_a_plain_validation_score_keeps_its_row_and_counts_as_not_scored(tmp_path: Path) -> None:
    """Its network still stands at the setting of the one seed that has a score, although more seeds have none."""
    for seed, role in zip(SEEDS[:3], ("validation", "id_test", "id_test"), strict=True):
        config = configs.resolve(overview_runs.authored(FLOW, "fno", seed=seed))
        overview_runs.write_score(overview_runs.write_run(tmp_path / "03_experiments", config), config, role=role)

    runs = overview.load_overview(tmp_path)

    assert re.findall(r"<td[^>]*>([^<]*)</td>", _texts(workspace.summary(runs)))[:3] == ["Airflow", "3", "1"]
    assert overview.all_networks(runs, FLOW)["error"].isna().tolist() == [False, True, True]
    assert overview.all_networks(runs, FLOW, by_network=True)[["seeds", "unscored"]].to_numpy().tolist() == [[SEEDS[:1], 2]]


def test_a_named_role_opens_no_result_of_another_one(tmp_path: Path) -> None:
    """Finds a held-out or confirming result that is read before the rows are chosen; none of them is readable here."""
    root, (flow, drying) = tmp_path / "03_experiments", [configs.resolve(overview_runs.authored(task, "uno")) for task in (FLOW, DRYING)]
    run_dir = overview_runs.write_run(root, drying)
    overview_runs.write_score(run_dir, drying)
    closed = [overview_runs.write_score(run_dir, drying, role=role) for role in ("confirmation", "id_test")]
    closed += [overview_runs.write_timing(run_dir, "solver", {}, pair=(flow, drying)), overview_runs.write_heating(run_dir, pair=(flow, drying))]
    for path in closed:
        path.write_text("not to be opened", encoding="utf-8")

    runs = overview.load_overview(tmp_path, role="validation")

    assert (runs.rows["error"].notna().tolist(), runs.issues) == ([True], ())
    with pytest.raises(ValueError, match="one role of"):
        overview.load_overview(tmp_path, role="test")


def test_a_heating_plan_that_breaks_a_limit_is_charged_the_constant_plan(runs: overview.Overview) -> None:
    table, deadlines = overview.heating_savings(runs)
    shown = table[["Chosen by", "Outcome", "Share of the own solver's saving (reference) [%]"]].to_numpy().tolist()
    assert shown == [["Networks", "saves", 67.0], ["Own solver", None, None], ["Networks", None, 67.0], ["Own solver", None, None]]
    assert table["Planned on"].tolist() == [overview_runs.ADA, "32 processes"] * 2
    verdict = next(value for path, value in runs.plans.items() if path.stem == "plans-0123456789ab__verdict")
    (broken,) = [load for load in verdict["loads"] if not load["methods"]["network"]["meets_limits"]]
    rows = deadlines["ID test · every 24 h · 1000 drafts · reserve network 10 %, solver 5 %"].set_index(["group", "x"])
    savings: Any = rows.loc[("Networks", broken["deadline_h"] / 24.0)]
    energy = {name: run["energy_kwh"] for name, run in broken["methods"].items()}
    assert any(value == pytest.approx(100.0 * (1.0 - energy["constant_10K"] / energy["fixed"])) for value in savings["values"])
    assert np.mean(savings["values"]) == pytest.approx(savings["centre"])


def test_all_loads_at_each_number_of_days_are_judged_by_the_own_solver() -> None:
    """
    Finds plans of other settings or with drawn deadlines in one curve, and a broken limit that costs nothing.

    The fixed plan takes 100 kWh, the constant one 120. The networks' plans take 80 and 50, and the second load dries after 90 h: with 3 days
    it is charged 120, so the mean saving is (20 - 20) / 2 = 0 %, with 4 days (20 + 50) / 2 = 35 %.
    """
    runs = [{"identity": name, "seed": SEEDS[0], "error": 0.1, "task": task} for name, task in (("flow", FLOW), ("drying", DRYING))]
    identity = {f"{name}_run": {"effective_config_digest": f"{name}-{SEEDS[0]}"} for name in ("flow", "drying")}

    def plan_file(days: tuple[int, int], drafts: int = 1000) -> dict[str, Any]:
        loads = []
        for place, (energy, end) in enumerate(((80.0, 60.0), (50.0, 90.0))):
            energies = {"network": (energy, end), "constant_10K": (120.0, 50.0), "fixed": (100.0, 50.0)}
            methods = {name: {"solver": {"energy_kwh": own, "time_h": time, "mould_share": 0.1}} for name, (own, time) in energies.items()}
            loads.append({"case_id": str(place), "deadline_h": 24.0 * days[place], "feasible": True, "methods": methods})
        settings = {"interval_h": 24, "drafts": drafts, "reserve": {"network": 0.1}, "weather": "so_far"}
        bound = identity | {"deadlines_h": {load["case_id"]: load["deadline_h"] for load in loads}}
        record = {"identity": bound, "role": "id_test", "settings": settings, "loads": loads, "seconds": {"network": 2.0}}
        return record | {"hardware": {"network": overview_runs.ADA, "solver_processes": 32}}

    files = (plan_file((4, 4)), plan_file((3, 3)), plan_file((3, 4)), plan_file((3, 3), drafts=10))
    plans = {Path(f"plans-{place}.json"): record for place, record in enumerate(files)}

    table, frames = overview.heating_by_days(_invented({"flow": {}, "drying": {}}, runs, plans=plans))

    curve, other = frames.values()
    assert curve[["x", "centre"]].to_numpy().tolist() == [[3.0, pytest.approx(0.0)], [4.0, pytest.approx(35.0)]]
    assert curve["values"].iloc[0] == pytest.approx((20.0, -20.0))
    assert (len(other), table["Violated"].tolist()) == (1, [1, 0, 1])


def test_missing_files_give_one_line_and_a_damaged_score_its_reason_while_the_rest_is_shown(tmp_path: Path) -> None:
    root = tmp_path / "03_experiments"
    damaged, sound = (configs.resolve(overview_runs.authored(FLOW, kind)) for kind in ("fno", "uno"))
    path = overview_runs.write_score(overview_runs.write_run(root, damaged), damaged)
    cases = next(path.parent.glob("*.csv"))
    cases.write_text(cases.read_text(encoding="utf-8")[:-40], encoding="utf-8")
    overview_runs.write_score(overview_runs.write_run(root, sound), sound)
    overview_runs.write_study(root, DRYING, "uno", trials=4)  # done before any drying run of its own

    runs = overview.load_overview(tmp_path)

    (issue,) = runs.issues
    assert issue.startswith(f"{path}: ")
    assert issue.count("Error: ") == 1
    assert overview.all_networks(runs, FLOW, holds=True)["network"].tolist() == ["U-NO"]
    assert issue in html.unescape(_texts(workspace.summary(runs)))
    sections = (workspace.heating_savings(runs), workspace.flow_drying_pairs(runs), workspace.short_against_full(runs, DRYING))
    for section, command in zip(sections, ("cli_heating_plans", "--flow-run", "--length"), strict=True):
        text = _texts(section)
        assert command in text
        assert "View failed" not in text
