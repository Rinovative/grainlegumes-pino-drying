"""Protect the moisture score of finished runs: its definition per case and run, its production for both tasks and its files.

Responsibilities:
  - Check the mean and final error of a case against hand values, and what a case counts from its first invalid hour on
  - Check that 5 % invalid cases leave the 95 % value finite and more make it infinite, and the counts of the drying times
  - Check that the 95 % intervals of the mean and of the 95 % value take no spread from a difference between materials
  - Check that a network trained on a part of the grid points and cases is scored on the full grid against the full Train deviations
  - Check that a finished score is reused, a score of another checkpoint is refused, and the command reports both
  - Check that the confirming validation cases are scored only when named and that each validation role takes its half
  - Check that COMSOL's own airflow scores zero, that the solver's reference is computed once for every flow network, and that a case
    without a usable airflow is invalid
  - Check that each check on a finished network is a score of its own: last state, erased memory, solver beside it, a flow network's
    airflow for a drying network, another grid of either network
  - Check that on a card a score holds the prediction seconds for the calls of its cases
  - Check that several grids and steps scored in one call give the scores of their own calls, with each case read and each grid timed once
  - Check that a grid the network does not fit is refused before any case is read
  - Check that courses of every model step are judged at every whole hour
  - Check that the solver beside a network answers for the same task, against the same reference and at the same hours

Design principles:
  - The synthetic Dataset is published by the real chain; a network with known increments stands in for a trained one, so the expected
    course follows without the code under test
  - The solver runs in its process pool, on the few cells the synthetic grid leaves it

This module does NOT:
  - Train a network, admit a run directory or judge the solver, which their own tests protect
"""

from __future__ import annotations

import contextlib
import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from support import scaling as scaling_support
from support.synthetic_task import build_synthetic_selection_provenance, save_steady_package
from torch import nn

from src import datasets, domain, experiments, learning
from src.analysis.evaluation import evaluation_chain_tempo as tempo
from src.analysis.evaluation import evaluation_score_runs as score_runs
from src.analysis.evaluation import evaluation_scores as scores
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.experiments.cli import cli_score_runs
from src.learning.transient.learning_transient_tensorizer import STEP_CHANNEL, TransientTensorizer

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_DRYING, _FLOW = "transient_drying", "steady_flow"
_GRID, _STRIDE = (16, 16), 3
_RATES = (0.0, 0.0, -1.0, -1.0)  # increment per hour of T, phi, w_surf, w_int


def _scored(*pairs: tuple[tuple[float | None, ...], tuple[float, ...]], times: tuple[float | None, float | None] = (None, None)) -> pd.DataFrame:
    """Return the rows of cases given as predicted and reference wet ends, all with the same drying times."""
    rows = []
    for index, (predicted, reference) in enumerate(pairs):
        hours = tuple(range(len(reference)))
        row, _hourly = scores.score_case(scores.Course(hours, predicted, times[0]), scores.Course(hours, reference, times[1]))
        rows.append({"case_id": f"case_{index}", "material": "lentil", **row})
    return pd.DataFrame(rows)


def test_a_case_counts_its_hours_and_from_its_first_invalid_hour_on_the_larger_error() -> None:
    """The invalid cases take the drying they missed, |20 - 16| and |20 - 14|, or the error they had, 5 points; none is within the limit."""
    truth = (20.0, 18.0, 16.0, 14.0)
    cases = _scored(
        ((20.0, 18.5, 15.8, 14.2), truth),
        ((20.0, 23.0, None, 14.0), truth),
        ((20.0, None, None, None), truth),
        ((20.0, 20.0, None, None), (20.0, 20.0, 19.9, 19.8)),
    )
    assert cases["mean"].tolist() == pytest.approx([0.3, (5 + 5 + 6) / 3, (2 + 4 + 6) / 3, 0.1])
    assert cases["final"].tolist() == pytest.approx([0.2, 6.0, 6.0, 0.2])
    assert cases["first_invalid_hour"].tolist()[1:] == [2, 1, 2]
    values = scores.summarize_cases(cases)
    assert (values["invalid_cases"], values["share_within"], values["final_q95"]) == (3, 0.25, np.inf)


def test_more_than_five_percent_invalid_cases_make_the_final_quantile_infinite_and_drying_times_are_counted() -> None:
    """One invalid case of twenty leaves the largest valid error, two do not; a target only COMSOL reaches is counted, not averaged."""
    good, lost = ((20.0, 18.4), (20.0, 18.0)), ((20.0, None), (20.0, 18.0))
    values = scores.summarize_cases(_scored(*[good] * 19, lost))
    assert values["final_q95"] == pytest.approx(0.4)
    assert values["share_within"] == pytest.approx(0.95)
    # Drawn twice, the invalid case makes the quantile infinite; as the only one of its material it is drawn once in every sample.
    assert values["final_q95_interval"] == (pytest.approx(0.4), np.inf)
    alone = scores.summarize_cases(_scored(*[good] * 19, lost).assign(material=["lentil"] * 19 + ["chickpea"]))
    assert alone["final_q95_interval"] == pytest.approx((0.4, 0.4))
    assert alone["mean_error_interval"] == pytest.approx((alone["mean_error"],) * 2)
    assert scores.summarize_cases(_scored(*[good] * 18, lost, lost))["final_q95"] == np.inf
    drying = scores.summarize_cases(pd.concat([_scored(good, times=times) for times in ((3.0, 4.0), (6.5, 4.0), (None, 4.0), (None, None))]))
    assert drying["drying_time"] == {
        "reached_too_early": 1,
        "reached_too_late": 1,
        "not_reached_although_reference_was": 1,
        "median_error_h": 1.75,
        "q95_error_h": 2.5,
    }


def test_the_interval_of_a_mean_resamples_the_cases_within_their_material() -> None:
    materials = ("lentil",) * 10 + ("chickpea",) * 10
    values = 0.3 + np.random.default_rng(3).normal(0.0, 0.05, 20)
    mean, low, high = scores.bootstrap_mean(values, materials)
    assert mean == pytest.approx(values.mean())
    assert 0.25 < low < mean < high < 0.35
    # strata: a difference between materials alone leaves no uncertainty
    assert scores.bootstrap_mean([1.0] * 10 + [3.0] * 10, materials) == pytest.approx((2.0, 2.0, 2.0))


class _Network(nn.Module):
    """
    Answer a drying network's increment ``speed * rate * dt`` on whatever grid it is given, infinity at call ``lost_at``.

    A recurrent call remembers the calls before it and answers one half more for each. With an ``air_channel`` the increment also grows
    with a tenth of that input.
    """

    def __init__(self, step_channel: int, *, lost_at: int | None, speed: float = 1.0, air_channel: int | None = None) -> None:
        super().__init__()
        self.step_channel, self.lost_at, self.speed, self.calls, self.air_channel = step_channel, lost_at, speed, 0, air_channel

    def forward(self, value: torch.Tensor, *, init_hidden_states: list[torch.Tensor] | None = None, **_options: Any) -> Any:
        self.calls += 1
        recurrent = value.ndim == 5
        fields = value[:, 0] if recurrent else value
        dt = fields[:, self.step_channel : self.step_channel + 1]
        rates = torch.full((4,), torch.inf) if self.calls == self.lost_at else self.speed * torch.tensor(_RATES)
        increment = rates.view(1, 4, 1, 1) * dt
        if self.air_channel is not None:
            increment = increment * (1.0 + 0.1 * fields[:, self.air_channel : self.air_channel + 1])
        remembered = torch.zeros_like(dt) if init_hidden_states is None else init_hidden_states[0]
        return ((increment * (1.0 + 0.5 * remembered)).unsqueeze(1), [remembered + 1.0]) if recurrent else increment


def _completed(package: dict[str, Any], task: str, dataset_id: str, name: str, **changes: Any) -> dict[str, Any]:
    """Return the evidence of a finished run on one Train case and every third grid point."""
    dataset = score_runs._open_dataset(task, dataset_id, package["root"])
    splits, binding = datasets.preprocessing.splits, dataset.manifest_binding
    split = splits.build_split(
        task=task,
        train_dataset=splits.split_dataset_identity(binding, dataset.payload_identity),
        case_partition=binding.case_partition,
        train_subset=1,
        material_by_case=binding.materials,
        ood_parts={},
        extension=None,
    )
    shape = datasets.contracts.grid.resolve_spatial_view(_GRID, _STRIDE)
    view = scaling_support.spatial_view(shape, stride=_STRIDE, canonical=_GRID)
    trained_on = {"dataset_id": dataset_id, "dataset_digest": binding.dataset_digest}
    scaling = (
        scaling_support.transient_scaling(view, dataset_identity=trained_on, horizon=dataset.configured_regular_horizon)
        if task == _DRYING
        else scaling_support._scaling(task, view=view, state_mean=0.1, state_std=2.0, membership_digest="a" * 64, dataset_identity=trained_on)
    )
    model = {"kind": "fno", "params": {"n_modes": [4, 4]}}  # fits the 4 x 4 points of stride 5, not the 2 x 2 of stride 15
    config = {"task": task, "run": {"name": name, "seed": 7}, "model": model, "data": {"time_steps_h": [1.0, 2.0]}}
    return {
        "run_dir": package["root"].parent / name,
        "config": config,
        "summary": {"model_parameter_counts": {"trainable": 12}, "terminal_budget": {"train_seconds": 1800.0}},
        "scientific_run_name": name,
        "effective_config_digest": "c" * 64,
        "selected_checkpoint_sha256": "d" * 64,
        "split_indices": split.as_payload(),
        "normalizer_state": scaling.state_dict(),
        **changes,
    }


@pytest.fixture
def runs(transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Admit the runs registered here by their folder and answer every drying network with the known increments."""
    monkeypatch.setenv("STORAGE_ROOT", str(transient_package["root"]))
    registered: dict[str, Any] = {}

    @contextlib.contextmanager
    def lease(run_dir: Path) -> Iterator[dict[str, Any]]:
        yield registered[run_dir.name]

    def context(
        *, completed: dict[str, Any], device: torch.device, checkpoint: str = "best", stride: int | None = None
    ) -> learning.inference.transient.TransientInferenceContext:
        spec = scaling_support.tensorizer_spec()
        scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(completed["normalizer_state"])
        lost_at = {"early": 1, "lost": 2, "late": 3}.get(completed["scientific_run_name"])  # the reference ends with the second call
        behaviour = {"lost_at": lost_at, "speed": 2.0 if checkpoint == "last" else 1.0}
        return learning.inference.transient.TransientInferenceContext(
            model=_Network(spec.model_channel_names.index(STEP_CHANNEL), **behaviour),
            tensorizer=TransientTensorizer(spec, scaling),
            scaling=scaling,
            device=device,
            model_kind=completed["config"]["model"]["kind"],
            precision="float32",
            trained_steps_h=(1.0, 2.0),
            stride=stride,
        )

    monkeypatch.setattr(experiments.run, "evaluable_run_lease", lease)
    monkeypatch.setattr(learning.inference.transient, "build_transient_inference_context", context)
    return registered


def test_a_drying_run_is_scored_on_the_full_grid_once(
    runs: dict[str, Any], transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The wet end, the field errors and the deviations are those of all 256 points and both Train cases; the 2 h step has the same hours."""
    dataset_id, root = transient_package["train_dataset"], transient_package["root"]
    completed = runs["drying"] = _completed(transient_package, _DRYING, dataset_id, "drying")
    run_dir = str(completed["run_dir"])
    assert cli_score_runs.main([run_dir, "--device", "cpu"]) == 0
    path = completed["run_dir"] / "scores" / f"{dataset_id}__validation.json"
    score = scores.load_run_score(path)

    dataset = score_runs._open_dataset(_DRYING, dataset_id, root)
    partition = dataset.manifest_binding.case_partition
    stored = dataset.read_stored_case(partition["validation"][0])
    whole = np.flatnonzero(stored.state_time == np.round(stored.state_time))
    hours = stored.state_time[whole]
    # The network knows the start at every third point; the fields between them are bilinear, grain water per dry mass.
    points, axis, rho = np.arange(0, _GRID[0], _STRIDE), np.arange(_GRID[0]), stored.static[6].astype(np.float64)
    per = np.stack([np.ones(_GRID)] * 2 + [rho] * 2)
    expected = (stored.states[0] + hours[:, None, None, None] * np.asarray(_RATES)[:, None, None]) / per
    for direction in (2, 3):
        expected = np.apply_along_axis(lambda line: np.interp(axis, points, line[::_STRIDE]), direction, expected)
    expected *= per
    bed: dict[str, Any] = {"static": stored.static, "scalars": stored.scalars, "limit": 0.05}
    ends = np.asarray([[rollout.wet_end_points(state, **bed) for state in course] for course in (expected, stored.states[whole])], dtype=np.float64)
    errors = (ends[0] - ends[1])[1:]
    (row,) = score.cases.to_dict("records")
    assert score.hourly[row["case_id"]][1] == pytest.approx(np.abs(errors), abs=1e-3)
    assert (row["mean"], row["signed_final"]) == pytest.approx((np.abs(errors).mean(), errors[-1]), abs=1e-3)
    train = np.stack([dataset.read_stored_case(case_id).states.astype(np.float64) for case_id in partition["train"]])
    scale = train.std(axis=(0, 1, 3, 4))
    rmse = np.sqrt(np.square(expected - stored.states[whole])[1:].mean(axis=(0, 2, 3)))
    names = ("T", "phi", "w_surf", "w_int")
    assert [score.record["train_scales"][name] for name in names] == pytest.approx(scale, rel=1e-4)
    assert [row[f"rmse_{name}"] for name in names] == pytest.approx(rmse, rel=1e-3)
    assert [row[f"normalized_rmse_{name}"] for name in names] == pytest.approx(rmse / scale, rel=1e-3)
    assert score.record["run"]["grid_points"] == np.prod(datasets.contracts.grid.resolve_spatial_view(_GRID, _STRIDE))

    coarse_path, coarse = score_runs.score_run(completed["run_dir"], step_h=2.0, device_policy="cpu")
    assert coarse_path.name == f"{dataset_id}__validation__step-2.json"
    assert coarse.hourly[row["case_id"]][0].tolist() == hours[1:].tolist()
    at_two = np.sqrt(np.square(expected - stored.states[whole])[2].mean(axis=(1, 2)))
    assert [coarse.cases[f"rmse_{name}"].item() for name in names] == pytest.approx(at_two, rel=1e-3)

    lost = runs["lost"] = _completed(transient_package, _DRYING, dataset_id, "lost")
    _path, invalid = score_runs.score_run(lost["run_dir"], device_policy="cpu")
    assert invalid.cases["first_invalid_hour"].tolist() == [2]
    undried = abs(ends[1, 0] - ends[1, 2])
    assert invalid.hourly[row["case_id"]][1] == pytest.approx([abs(errors[0]), max(undried, abs(errors[0]))], abs=1e-3)
    # Lost after the reference and before the target, a prediction keeps its errors, but its missing drying time has another reason.
    late = runs["late"] = _completed(transient_package, _DRYING, dataset_id, "late")
    (lost_later,) = score_runs.score_run(late["run_dir"], device_policy="cpu")[1].cases.to_dict("records")
    assert (lost_later["valid"], lost_later["final"], lost_later["predicted_target_status"]) == (True, row["final"], "nonfinite")

    monkeypatch.setattr(learning.inference.transient, "build_transient_inference_context", lambda **_kwargs: pytest.fail("scored again"))
    assert cli_score_runs.main([run_dir, "--device", "cpu"]) == 0
    completed["selected_checkpoint_sha256"] = "e" * 64
    capsys.readouterr()
    assert cli_score_runs.main([run_dir, "--device", "cpu"]) == 1
    assert "another checkpoint_sha256" in capsys.readouterr().err


def test_checks_on_a_finished_network_are_scores_of_their_own(
    runs: dict[str, Any], transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The last state errs differently from the best, a memory of 1 h from one that outlasts the 2 h case, and that one not from no reset.

    A network lost in the first of two memory windows counts the hours of both. A solver whose course is COMSOL's but for a lost first
    hour, solved once for all runs, is invalid beside a network with 1 h steps and also beside one with 2 h steps, which is scored at
    that hour as well. The file of a call without a check keeps its name.
    """
    dataset_id = transient_package["train_dataset"]
    completed = runs["recurrent"] = _completed(transient_package, _DRYING, dataset_id, "recurrent")
    completed["config"]["model"]["kind"] = "rno"
    completed["summary"]["last_checkpoint_sha256"] = "f" * 64
    options: dict[str, dict[str, Any]] = {
        "": {},
        "__last": {"checkpoint": "last"},
        "__reset-1": {"reset_every_h": 1.0},
        "__reset-64": {"reset_every_h": 64.0},
    }
    hourly, records = {}, {}
    for name, chosen in options.items():
        path, score = score_runs.score_run(completed["run_dir"], device_policy="cpu", **chosen)
        assert path.name == f"{dataset_id}__validation{name}.json"
        (hourly[name],), records[name] = score.hourly.values(), score.record["identity"]
    np.testing.assert_array_equal(hourly["__reset-64"], hourly[""])
    assert hourly["__reset-1"][1, 0] == hourly[""][1, 0]
    assert hourly["__reset-1"][1, 1] != hourly[""][1, 1]
    assert hourly["__last"][1, 0] != hourly[""][1, 0]
    assert (records[""]["checkpoint_sha256"], records["__last"]["checkpoint_sha256"]) == ("d" * 64, "f" * 64)
    assert "checks" not in records[""]
    early = runs["early"] = {**completed, "run_dir": completed["run_dir"].with_name("early"), "scientific_run_name": "early"}
    ((hours, _errors),) = score_runs.score_run(early["run_dir"], reset_every_h=1.0, device_policy="cpu")[1].hourly.values()
    assert hours.tolist() == hourly[""][0].tolist() == [1.0, 2.0]

    comsol, solved = score_runs.RoleCases.comsol, []

    def own_course(self: score_runs.RoleCases, airflows: dict[str, Any]) -> dict[str, scores.Course]:
        solved.append(airflows)
        courses = {case_id: score_runs.read_course(value["course"]) for case_id, value in comsol(self).items()}
        return {case_id: replace(course, wet_end=(course.wet_end[0], None, *course.wet_end[2:])) for case_id, course in courses.items()}

    monkeypatch.setattr(score_runs.RoleCases, "solve", own_course)
    stateless = runs["stateless"] = _completed(transient_package, _DRYING, dataset_id, "stateless")
    for run, step in ((completed, "1"), (stateless, "2")):
        assert cli_score_runs.main([str(run["run_dir"]), "--with-solver", "--step-h", step, "--device", "cpu"]) == 0
    for run, stem in ((completed, "validation__solver"), (stateless, "validation__step-2__solver")):
        (row,) = scores.load_run_score(run["run_dir"] / "scores" / f"{dataset_id}__{stem}.json").cases.to_dict("records")
        assert (row["solver_valid"], row["solver_first_invalid_hour"], row["final"] > 0.0) == (False, 1, True)
    assert [list(airflows.values()) for airflows in solved] == [[None]]

    with pytest.raises(ValueError, match="got a fno network"):
        score_runs.score_run(stateless["run_dir"], device_policy="cpu", reset_every_h=1.0)
    with pytest.raises(ValueError, match="--reset-every must be a positive"):
        score_runs.score_run(completed["run_dir"], device_policy="cpu", reset_every_h=0.0)


def test_a_drying_run_is_scored_on_any_grid_its_network_fits(
    runs: dict[str, Any], transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A run trained at stride 3 is scored on finer and coarser grids beside its own; the option with its own stride is no other score.

    Every call sees the points of the chosen grid alone. A stride that drops an edge or holds too few modes is refused before any case
    is read.
    """
    dataset_id, fed, forward = transient_package["train_dataset"], [], _Network.forward

    def recorded(self: _Network, value: torch.Tensor, **options: Any) -> Any:
        fed.append(tuple(value.shape[-2:]))
        return forward(self, value, **options)

    monkeypatch.setattr(_Network, "forward", recorded)
    completed = runs["drying"] = _completed(transient_package, _DRYING, dataset_id, "drying")
    run_dir, errors = completed["run_dir"], {}
    for name, options, points in (("", [], 6), ("__stride-1", ["--stride", "1"], 16), ("__stride-5", ["--stride", "5"], 4)):
        fed.clear()
        assert cli_score_runs.main([str(run_dir), *options, "--device", "cpu"]) == 0
        score = scores.load_run_score(run_dir / "scores" / f"{dataset_id}__validation{name}.json")
        assert (len(fed) > 1, set(fed), score.record["run"]["grid_points"]) == (True, {(points, points)}, points**2)
        assert score.record["identity"].get("checks", []) == ([name.removeprefix("__")] if name else [])
        errors[name] = score.cases["rmse_T"].item()
    dataset = score_runs._open_dataset(_DRYING, dataset_id, transient_package["root"])
    stored = dataset.read_stored_case(dataset.manifest_binding.case_partition["validation"][0])
    whole = np.flatnonzero((stored.state_time == np.round(stored.state_time)) & (stored.state_time > 0))
    # The rate of T is zero, so on the full grid the prediction is the start itself.
    assert errors["__stride-1"] == pytest.approx(np.sqrt(np.square(stored.states[whole, 0].astype(float) - stored.states[0, 0]).mean()), rel=1e-3)
    assert len(set(errors.values())) == 3

    monkeypatch.setattr(score_runs, "_open_dataset", lambda *_args: pytest.fail("read a Dataset"))
    monkeypatch.setattr(score_runs, "RoleCases", lambda *_args: pytest.fail("read a case"))
    assert score_runs.score_run(run_dir, stride=3, device_policy="cpu")[0].name == f"{dataset_id}__validation.json"
    refusals: tuple[tuple[dict[str, Any], str], ...] = (
        ({"stride": 2}, "every 2-th node.*does not tile"),
        ({"stride": 15}, "every 15-th node.*modes_y=4 exceeds"),
        ({"flow_run": run_dir, "flow_stride": 15}, "every 15-th node"),
        ({"flow_stride": 5}, "--flow-stride 5"),
    )
    for refused, reason in refusals:
        with pytest.raises(ValueError, match=reason):
            score_runs.score_run(run_dir, device_policy="cpu", **refused)


def test_the_prediction_seconds_are_those_of_the_best_batch_that_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a fake card a case costs least in a batch of 32; its first call and one slow repetition do not count and 128 cases do not fit."""
    clock, slow, sizes, repeated = [0.0], iter([100.0, 1.0, 100.0, 1.0] * 3), [], score_runs._repeated
    costs = {1: 1.0, 8: 2.0, 32: 4.0}

    def predict(_context: Any, batch: torch.Tensor) -> None:
        sizes.append(len(batch))
        if len(batch) not in costs:
            raise torch.cuda.OutOfMemoryError
        assert batch[:, 0].tolist() == [index % 3 for index in range(len(batch))]
        clock[0] += costs[len(batch)] * next(slow)

    monkeypatch.setattr(score_runs, "_repeated", lambda cases, size, _device: repeated(cases, size, torch.device("cpu")))
    monkeypatch.setattr(score_runs, "predict_flow", predict)
    monkeypatch.setattr(score_runs, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    context: Any = SimpleNamespace(device=torch.device("cuda"))
    assert score_runs.prediction_seconds(context, torch.arange(3.0)[:, None]) == pytest.approx(4.0 / 32)
    assert sizes == [1] * 4 + [8] * 4 + [32] * 4 + [128]


def test_a_score_on_a_card_holds_the_prediction_seconds_of_its_calls(
    runs: dict[str, Any], transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The step at which the drying network reaches the target ends the calls that count, not the hours it goes on for the score.

    The timing repeats the first step of the last request on the scored grid; without a card there is no time.
    """
    completed, fed, forward = _completed(transient_package, _DRYING, transient_package["train_dataset"], "drying"), [], _Network.forward
    runs["drying"], timed = completed, []

    def recorded(self: _Network, value: torch.Tensor, **options: Any) -> Any:
        fed.append(tuple(value.shape))
        return forward(self, value, **options)

    def on_a_card(context: Any, cases: Any) -> tuple[float, str]:
        fed.clear()
        timed.append(score_runs.prediction_seconds(context, cases))
        return timed[-1], "card"

    monkeypatch.setattr(_Network, "forward", recorded)
    without = score_runs.score_run(completed["run_dir"], device_policy="cpu")[1]
    assert (without.record["run"]["prediction_seconds"], without.record["run"]["gpu"]) == (None, None)
    monkeypatch.setattr(score_runs, "_call_speed", on_a_card)
    score = score_runs.score_run(completed["run_dir"], step_h=2.0, stride=5, device_policy="cpu")[1]
    (seconds,), (row,) = timed, score.cases.to_dict("records")
    assert (score.record["run"]["prediction_seconds"], score.record["run"]["gpu"]) == (seconds * row["calls"], "card")
    assert seconds > 0.0
    assert row["calls"] == int(np.ceil(row["predicted_drying_time_h"] / 2.0))
    assert [shape[0] for shape in fed] == [1] * (1 + score_runs.REPETITIONS)
    assert {shape[-2:] for shape in fed} == {(4, 4)}

    # On a card the score made with one stands, the other is made again.
    monkeypatch.setattr(learning.device, "resolve_device", lambda *_arguments, **_options: SimpleNamespace(device=torch.device("cuda")))
    monkeypatch.setattr(score_runs, "RoleCases", Mock(side_effect=InterruptedError))
    assert score_runs.score_run(completed["run_dir"], step_h=2.0, stride=5)[1].record == score.record
    with pytest.raises(InterruptedError):
        score_runs.score_run(completed["run_dir"])


@pytest.mark.parametrize("breaks", [False, True])
def test_the_two_core_seconds_are_those_of_one_case_on_two_threads(
    runs: dict[str, Any], transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, breaks: bool
) -> None:
    """Finds another number of threads or cases, a grid left out, and a count of threads that stays changed, also after an error."""
    completed = runs["drying"] = _completed(transient_package, _DRYING, transient_package["train_dataset"], "drying")
    fed, forward, before = [], _Network.forward, torch.get_num_threads()

    def recorded(self: _Network, value: torch.Tensor, **options: Any) -> Any:
        fed.append((torch.get_num_threads(), len(value), value.shape[-1]))
        return pytest.fail("the network breaks") if breaks else forward(self, value, **options)

    monkeypatch.setattr(_Network, "forward", recorded)
    torch.set_num_threads(3)
    try:
        with pytest.raises(pytest.fail.Exception) if breaks else contextlib.nullcontext():
            seconds = score_runs.two_core_seconds(completed["run_dir"], [3, 5])
            assert (list(seconds), min(seconds.values()) > 0.0) == ([3, 5], True)
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)
    assert set(fed) == ({(2, 1, 6)} if breaks else {(2, 1, 6), (2, 1, 4)})


def test_several_predictions_of_one_call_are_the_scores_of_their_own_calls(
    runs: dict[str, Any], transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of four predictions one is finished; the others read the case once and time each grid once. None or one named twice is refused."""
    completed = runs["drying"] = _completed(transient_package, _DRYING, transient_package["train_dataset"], "drying")
    run_dir, predictions = completed["run_dir"], [(None, None), (5, None), (5, 2.0), (None, 2.0)]
    single = [score_runs.score_run(run_dir, stride=stride, step_h=step_h, device_policy="cpu") for stride, step_h in predictions]
    for path, _score in single[1:]:
        path.unlink()
    dataset_type, read, timed = datasets.runtime.transient.TransientPhysicalDataset, [], []
    stored_case = dataset_type.read_stored_case
    monkeypatch.setattr(dataset_type, "read_stored_case", lambda self, case_id: read.append(case_id) or stored_case(self, case_id))
    monkeypatch.setattr(score_runs, "_call_speed", lambda context, _cases: timed.append(context.stride) or (2.0, "card"))
    together = score_runs.score_predictions(run_dir, predictions, device_policy="cpu")
    assert (len(read), sorted(timed, key=str)) == (1, [5, None])
    assert [path for path, _score in together] == [path for path, _score in single]
    for (_path, own), (_same, alone) in zip(together, single, strict=True):
        assert own.record["identity"] == alone.record["identity"]
        assert own.record["run"]["grid_points"] == alone.record["run"]["grid_points"]
        pd.testing.assert_frame_equal(own.cases, alone.cases)
    seconds = [(score.record["run"]["prediction_seconds"], 2.0 * score.cases["calls"].mean()) for _path, score in together]
    assert seconds[0][0] is None
    assert all(measured == expected for measured, expected in seconds[1:])
    for refused in ([], [(None, 1.0), (_STRIDE, None)]):
        with pytest.raises(ValueError, match="at least one prediction"):
            score_runs.score_predictions(run_dir, refused, device_policy="cpu")


def test_the_confirmation_cases_are_scored_only_when_named(
    runs: dict[str, Any], transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One validation case per material leaves nothing to confirm; a confirming case runs through the whole score, but no tempo measurement."""
    dataset_id = transient_package["train_dataset"]
    lone = runs["lone"] = _completed(transient_package, _DRYING, dataset_id, "lone")
    assert cli_score_runs.main([str(lone["run_dir"]), "--role", "confirmation", "--device", "cpu"]) == 1
    assert "has no confirmation cases" in capsys.readouterr().err

    # The fixture holds one validation case; taken as the confirming one, it reaches the split, the reopened Dataset and the score.
    monkeypatch.setattr(datasets.contracts.partition, "validation_halves", lambda partition, **_cases: ((), tuple(partition["validation"])))
    halved = runs["halved"] = _completed(transient_package, _DRYING, dataset_id, "halved")
    assert cli_score_runs.main([str(halved["run_dir"]), "--role", "confirmation", "--device", "cpu"]) == 0
    score = scores.load_run_score(halved["run_dir"] / "scores" / f"{dataset_id}__confirmation.json")
    assert score.cases["case_id"].tolist() == halved["split_indices"]["roles"]["confirmation"]["case_ids"]
    assert score.record["identity"]["role"] == "confirmation"
    with pytest.raises(ValueError, match="scored by cli_score_runs alone"):
        tempo.measure(halved["run_dir"], "networks", role="confirmation")


def test_a_drying_dataset_gives_each_validation_role_its_half(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A flow network's drying cases are the choosing half for validation and the rest for confirmation, never the whole role."""
    cases = ("v1", "v2", "v3")
    binding = datasets.contracts.identity.ManifestBinding(
        dataset_id="drying",
        dataset_digest="d" * 64,
        channel_contract_digest="c" * 64,
        case_ids=cases,
        physical_sources={case_id: (case_id, case_id) for case_id in cases},
        materials=dict.fromkeys(cases, "lentil"),
        design_kinds=dict.fromkeys(cases, "validation"),
        case_partition={"validation": list(cases)},
        grid_axes_sha256="a" * 64,
    )
    opened = SimpleNamespace(manifest_binding=binding, payload_identity={}, close=lambda: None)
    monkeypatch.setattr(score_runs, "_open_dataset", lambda *_args: opened)
    chosen, confirming = (score_runs._drying_role("drying", role, tmp_path) for role in ("validation", "confirmation"))
    assert (chosen.case_ids, confirming.case_ids, confirming.split_role) == (("v1", "v2"), ("v3",), "confirmation")


def test_the_last_state_of_an_unfinished_run_is_refused(tmp_path: Path) -> None:
    """An interrupted run has a last checkpoint, but it is no end of its training."""
    (tmp_path / "summary.json").write_text('{"status": "interrupted"}', encoding="utf-8")
    with pytest.raises(experiments.run.RunLifecycleError, match="must be completed"):
        score_runs.score_run(tmp_path, checkpoint="last", device_policy="cpu")


def _publish_flow_dataset(root: Path) -> str:
    """Publish four synthetic steady cases, two of them Train and one validation, on the grid shape of the drying cases."""
    task, case_ids = domain.tasks.registry.get_task(_FLOW), [f"flow_{index}" for index in range(4)]
    provenance = build_synthetic_selection_provenance(dataset_name="flow", sample_ids=case_ids, material_role="id")
    provenance["grid"] = {**provenance["grid"], "shape": list(_GRID)}
    entries = provenance["source_case_identities"]
    fields = torch.rand((4, len(task.input_names) + len(task.output_names), *_GRID), generator=torch.Generator().manual_seed(3))
    axis = torch.linspace(0.0, 1.0, _GRID[0])
    fields[:, task.input_names.index("y")], fields[:, task.input_names.index("x")] = torch.meshgrid(axis, axis, indexing="ij")
    payload = datasets.contracts.identity.build_training_dataset_payload(
        task=task,
        dataset_id="flow",
        sample_ids=case_ids,
        source_selection_identity={"schema_kind": "dataset_source_selection", "source_cases": entries},
        source_metadata=[{"case_id": case_id, "material_family": "lentil", "parameters": {"synthetic": 1.0}} for case_id in case_ids],
        source_provenance=provenance,
        inputs=fields[:, : len(task.input_names)].clone(),
        outputs=fields[:, len(task.input_names) :].clone(),
    )
    save_steady_package(root / "02_datasets", payload)
    return "flow"


def test_a_flow_run_is_scored_by_the_drying_on_its_airflow(
    runs: dict[str, Any], transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """COMSOL's airflow scores exactly zero and is dried on once for all networks, half of it does not; reversed or no air is invalid."""
    dataset_id, task = transient_package["train_dataset"], domain.tasks.registry.get_task(_FLOW)
    flow_dataset = _publish_flow_dataset(transient_package["root"])
    factors = {"exact": 1.0, "weaker": 0.5, "backwards": -1.0, "refused": None}
    digests = {name: hashlib.sha256(name.encode()).hexdigest() for name in factors}
    for name, digest in digests.items():  # a real run name alone nearly fills a file name
        identity = {"scientific_run_name": name.ljust(250, "-"), "effective_config_digest": digest}
        runs[name] = _completed(transient_package, _FLOW, flow_dataset, name, **identity)

    fed: list[tuple[int, ...]] = []

    def steady(*, run_dir: Path, stride: int | None, **_options: Any) -> learning.inference.context.SteadyModelContext:
        scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(runs[run_dir.name]["normalizer_state"])
        model = nn.Conv2d(len(task.input_names), len(task.output_names), 1)
        model.register_forward_pre_hook(lambda _module, args: fed.append(tuple(args[0].shape[-2:])))
        names = {"input_names": tuple(task.input_names), "output_names": tuple(task.output_names)}
        return learning.inference.context.SteadyModelContext(
            run_name=run_dir.name, model=model, scaling=scaling, device=torch.device("cpu"), identity={}, stride=stride, **names
        )

    predict, solve, solved = learning.inference.airflow.predict_admitted_airflow, score_runs.solve_courses, []
    reference = torch.empty(0)

    def airflow(context: Any, case: Any) -> Any:
        if context.run_name == "refused":
            message = "non-finite airflow"
            raise ValueError(message)
        nonlocal reference
        result = predict(context, case)
        reference = result.reference
        return replace(result, prediction=factors[context.run_name] * result.reference)

    def solve_from_balanced_grain(jobs: list[Any]) -> list[scores.Course]:
        # The fake start puts wet grain into dry air, which no solve converges from; half the water is near its equilibrium.
        solved.append([airflow is None for _start, airflow, *_rest in jobs])
        half = np.asarray([1.0, 1.0, 0.5, 0.5], dtype=np.float32)[:, None, None]
        return solve([(replace(start, states=start.states * half), *rest) for start, *rest in jobs])

    # The synthetic flow cases share no grid coordinates with the drying cases, which the airflow service's own tests require.
    monkeypatch.setattr(learning.inference.airflow, "_require_train_evidence", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(learning.inference.context, "load_steady_model", steady)
    monkeypatch.setattr(learning.inference.airflow, "predict_admitted_airflow", airflow)
    monkeypatch.setattr(score_runs, "solve_courses", solve_from_balanced_grain)

    results = {name: score_runs.score_run(runs[name]["run_dir"], drying_dataset=dataset_id, device_policy="cpu")[1] for name in factors}
    assert solved == [[True], [False], [False], [False], []]
    exact = results["exact"]
    assert exact.record["values"]["mean_error"] == exact.record["values"]["final_q95"] == 0.0
    assert all(not np.any(errors[1]) and errors.shape[1] > 1 for errors in exact.hourly.values())
    assert results["weaker"].record["values"]["mean_error"] > 0.0
    for name in ("backwards", "refused"):
        assert (results[name].record["values"]["invalid_cases"], results[name].record["values"]["share_within"]) == (1, 0.0)
        assert results[name].cases["first_invalid_hour"].tolist() == [1]
    assert [(row["case_id"], set(row) >= {"rmse_p", "normalized_rmse_u"}) for row in exact.record["flow_fields"]] == [("flow_2", True)]
    # Two more grids of one network are dried in one pool.
    asked: list[Any] = [(None, None), (5, None), (1, None)]
    grids = score_runs.score_predictions(runs["weaker"]["run_dir"], asked, drying_dataset=dataset_id, device_policy="cpu")
    assert solved.pop() == [False, False]
    assert [score.record["run"]["grid_points"] for _path, score in grids] == [36, 16, 256]
    assert len({score.record["values"]["mean_error"] for _path, score in grids}) == 1  # the airflow is that of the stand-in on every grid
    assert set(fed) == {(6, 6), (4, 4), (16, 16)}
    fed[:] = [points for points in fed if points == (6, 6)]

    # Beside a flow network stands the flow solver: with COMSOL's airflow it scores zero against the same reference, solved once.
    solve_flow = score_runs.classical_solvers.flow.solve_flow
    airs: list[Any] = [reference[[2, 0, 1]].numpy()]
    monkeypatch.setattr(score_runs.classical_solvers.flow, "solve_flow", lambda *_args, **_options: airs.pop())
    options: dict[str, Any] = {"drying_dataset": dataset_id, "with_solver": True, "device_policy": "cpu"}
    for name in ("weaker", "backwards"):
        (row,) = score_runs.score_run(runs[name]["run_dir"], **options)[1].cases.to_dict("records")
        assert (row["solver_valid"], row["solver_mean"], row["mean"] > 0.0) == (True, 0.0, True)
        assert row["solver_reference_drying_time_h"] == pytest.approx(row["reference_drying_time_h"], nan_ok=True)
    (cached,) = transient_package["root"].glob("03_experiments/**/validation-flow-solver-*.json")
    cached.unlink()
    monkeypatch.setattr(score_runs.classical_solvers.flow, "solve_flow", lambda *args, **options: np.nan * solve_flow(*args, **options))
    (row,) = score_runs.score_run(runs["exact"]["run_dir"], **options)[1].cases.to_dict("records")
    assert (row["valid"], row["solver_valid"], row["solver_first_invalid_hour"]) == (True, False, 1)
    with pytest.raises(ValueError, match="--drying-dataset"):
        score_runs.score_run(runs["exact"]["run_dir"], device_policy="cpu")
    with pytest.raises(ValueError, match="without --step-h and --flow-run"):
        score_runs.score_run(runs["exact"]["run_dir"], drying_dataset=dataset_id, flow_run=runs["weaker"]["run_dir"], device_policy="cpu")

    # A drying network on a flow network's airflow: on COMSOL's own it scores as on COMSOL's, on half of it not, without one not at all.
    build = learning.inference.transient.build_transient_inference_context
    spec = scaling_support.tensorizer_spec()
    channels = (spec.model_channel_names.index(STEP_CHANNEL), spec.model_channel_names.index("p"))

    def feels_the_pressure(**chosen: Any) -> learning.inference.transient.TransientInferenceContext:
        return replace(build(**chosen), model=_Network(channels[0], lost_at=None, air_channel=channels[1]))

    monkeypatch.setattr(learning.inference.transient, "build_transient_inference_context", feels_the_pressure)
    drying = runs["drying"] = _completed(transient_package, _DRYING, dataset_id, "drying")
    plain_path, plain = score_runs.score_run(drying["run_dir"], device_policy="cpu")
    chains = {}
    for name in ("exact", "weaker", "refused"):
        assert cli_score_runs.main([str(drying["run_dir"]), "--flow-run", str(runs[name]["run_dir"]), "--device", "cpu"]) == 0
        chains[name] = scores.load_run_score(plain_path.with_name(f"{dataset_id}__validation__flow-{digests[name][:12]}.json"))
    assert chains["exact"].record["identity"]["flow_run"]["effective_config_digest"] == digests["exact"]
    assert "flow_run" not in plain.record["identity"]
    assert chains["exact"].record["values"] == plain.record["values"]
    pd.testing.assert_frame_equal(chains["exact"].cases, plain.cases)
    assert chains["weaker"].record["values"]["mean_error"] != plain.record["values"]["mean_error"]
    (row,) = chains["refused"].cases.to_dict("records")
    assert (row["first_invalid_hour"], row["predicted_target_status"], np.isnan(row["rmse_T"])) == (1, "nonfinite", True)

    # On another grid the flow network runs there alone, for the drying cases and those of its own Dataset, and also under a drying network.
    assert set(fed) == {(6, 6)}
    fed.clear()
    assert cli_score_runs.main([str(runs["exact"]["run_dir"]), "--drying-dataset", dataset_id, "--stride", "5", "--device", "cpu"]) == 0
    assert (plain_path.parents[1].with_name("exact") / "scores" / f"{dataset_id}__validation__stride-5.json").is_file()
    assert fed == [(4, 4)] * 2
    chosen = ["--flow-run", str(runs["exact"]["run_dir"]), "--flow-stride", "1", "--stride", "5"]
    assert cli_score_runs.main([str(drying["run_dir"]), *chosen, "--device", "cpu"]) == 0
    chain = scores.load_run_score(plain_path.with_name(f"{dataset_id}__validation__flow-{digests['exact'][:12]}__stride-5__flow-stride-1.json"))
    assert (fed[2:], chain.record["run"]["grid_points"]) == ([(16, 16)], 16)


@pytest.mark.usefixtures("runs")
def test_a_course_of_every_step_is_judged_at_every_whole_hour(transient_package: dict[str, Any]) -> None:
    """
    A case of 5 h dried in 4 h steps goes on past its early target to 8 h and ends as wet as its 1 h course.

    A lost state takes the hours of its step, and hours that no state reaches have no wet end.
    """
    dataset_id = transient_package["train_dataset"]
    completed = _completed(transient_package, _DRYING, dataset_id, "steps")
    completed["config"]["data"]["time_steps_h"] = [1.0, 4.0]
    dataset = score_runs._open_dataset(_DRYING, dataset_id, transient_package["root"])
    stored = dataset.read_stored_case(dataset.manifest_binding.case_partition["validation"][0])
    states = np.repeat(stored.states[:1], 6, axis=0)
    longer = replace(stored, states=states, state_time=np.arange(6.0), exact_stop_time=None, exact_stop_state=None)
    # On the full grid: a coarser one restores every state but the start, so the first interval would hold the loss of the grid as well.
    built = learning.inference.transient.build_transient_inference_context(completed=completed, device=torch.device("cpu"), stride=1)
    step_channel = built.tensorizer.spec.model_channel_names.index(STEP_CHANNEL)
    # every bed is at a target of 99 %, so each rollout has reached it from its first state on
    rule = {"target_wet_basis": 0.99, "limit": 0.05, "course": {"hours": range(6)}}

    def rolled(step_h: float, *, lost_at: int | None = None, horizon_h: float = dataset.configured_regular_horizon) -> scores.Course:
        context = replace(built, model=_Network(step_channel, lost_at=lost_at), trained_steps_h=(1.0, 4.0))
        (follower,) = score_runs.follow_cases(context, [score_runs.network_case(longer, rule, None)], step_h=step_h, horizon_h=horizon_h)
        return follower.course()

    fine, coarse, lost = rolled(1.0), rolled(4.0), rolled(4.0, lost_at=2)
    assert coarse.hours == fine.hours == (0, 1, 2, 3, 4, 5)
    assert coarse.wet_end == pytest.approx(fine.wet_end, abs=0.01)
    assert np.all(np.diff(np.asarray(coarse.wet_end, dtype=np.float64)) < 0.0)
    assert lost.wet_end == (*coarse.wet_end[:5], None)
    assert rolled(4.0, horizon_h=7.0).wet_end == lost.wet_end
