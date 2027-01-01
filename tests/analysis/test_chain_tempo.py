"""Protect the whole-chain timing: what the clock covers, where each method ends, its resources, and what the comparison concludes.

Responsibilities:
  - Check the clock, the own end and the drying time of an answer, and that a coarser airflow reaches the drying and converges
  - Check the hours at which steps of any length and stopped replays are scored, and that a lost or failed answer is invalid and untimed
  - Check threads and shares of both processor resources, and one batch with lost cases against a single case
  - Check the choice of settings, which a held-out role never makes, the curves of one pair of runs, speed-up on paired cases,
    and the refused settings and resources
  - Check the prediction seconds per case at the best batch size
  - Measure every method on a published synthetic Dataset through the command, networks also on other grids, and compare the files

Design principles:
  - The hand-made bed of 21 x 21 nodes stands for a case and a finer solve of it for COMSOL
  - A network with known increments stands in for a trained one

This module does NOT:
  - Judge a measured time, or check the solvers, the score or the admission of runs, which their own tests protect
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import islice
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
import torch
from support import scaling as scaling_support
from test_artifact_classical import _FIXED, _HORIZON_H, _RULE, _flow_problem, _start
from test_run_scores import _completed, _Network, _publish_flow_dataset, runs  # noqa: F401 -- pytest finds the fixture by its name here

from src import common, datasets, domain, generation, learning
from src.analysis import classical_solvers
from src.analysis.evaluation import evaluation_chain_tempo as tempo
from src.analysis.evaluation import evaluation_scores as scores
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.experiments.cli import cli_chain_tempo
from src.learning.transient.learning_transient_tensorizer import STEP_CHANNEL, TransientTensorizer

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

_FINE, _FAST = (1, 2, 0.5), (1, 10, 1.0)


@pytest.fixture(scope="module")
def case() -> tempo.ChainCase:
    """Return the bed with the course of a fine solve up to the hour after its drying time as COMSOL's."""
    problem, start = _flow_problem(), _start()
    X, Y = np.meshgrid(problem.x, problem.y)
    bed = {"x": X, "y": Y, "Kxx": np.log10(problem.Kxx), "Kyy": np.log10(problem.Kyy), "Kxy": problem.Kxy / np.sqrt(problem.Kxx * problem.Kyy)}
    bed["p_in_bc"] = np.tile(problem.inlet_pressure, (len(Y), 1))
    rule, unknown = (_RULE["target_wet_basis"], _RULE["target_fraction_limit"]), scores.Course((0,), (20.0,), None)
    blank = tempo.ChainCase("case_1", "lentil", start, bed, _FIXED, _HORIZON_H, *rule, unknown)
    (fine,) = tempo._solve(_FINE, blank, scored=False)
    assert fine.drying_time_h is not None
    hours = tuple(range(math.ceil(fine.drying_time_h) + 3))
    blank = replace(blank, reference=scores.Course(hours, (20.0,) * len(hours), None))
    (fine,) = tempo._solve(_FINE, blank, scored=True)
    return replace(blank, reference=fine.course())


@pytest.fixture
def taken(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    """Return the list that collects every state a pass takes from the drying solver."""
    solve, states = tempo.drying_states, []
    monkeypatch.setattr(tempo, "drying_states", lambda *args, **options: (states.append(state) or state for state in solve(*args, **options)))
    return states


def _solved(case: tempo.ChainCase, setting: tuple[int, int, float]) -> dict[str, Any]:
    """Return the timed and scored row of the case with one solver setting."""
    return tempo._timed_rows(partial(tempo._solve, setting, case), 1)[0]


def test_the_clock_covers_the_preparation_and_the_timed_pass_ends_at_the_own_target(
    case: tempo.ChainCase, taken: list[np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A slow conversion of the inputs counts in every repetition; the drying time is that of the evaluation rule in both passes.

    States that come in one block, as from a card, give the same answer although the block goes on after its end.
    """
    prepare = classical_solvers.flow.FlowProblem.from_inputs
    monkeypatch.setattr(classical_solvers.flow.FlowProblem, "from_inputs", lambda values: time.sleep(0.3) or prepare(values))
    row = _solved(case, _FAST)
    assert len(row["seconds"]) == tempo.REPETITIONS
    assert min(row["seconds"]) >= 0.3
    (own,) = tempo._solve(_FAST, case, scored=False)
    taken.clear()
    (scored,) = tempo._solve(_FAST, case, scored=True)
    states = np.stack([case.start.states[0], *taken])
    bed: dict[str, Any] = {"static": case.start.static, "scalars": case.start.scalars, "target_wet_basis": case.target_wet_basis}
    evidence = rollout.predicted_target_evidence(states, scored.times[: len(states)], **bed, target_fraction_limit=case.limit)
    assert own.drying_time_h == scored.drying_time_h == row["predicted_drying_time_h"] == pytest.approx(evidence["predicted_time_to_target"])
    assert len(own.wet) == math.ceil(own.drying_time_h or 0) + 1 < len(scored.wet) == len(case.reference.hours)
    block = tempo._Answer(case, own.times, torch.device("cpu"), scored=False)
    block.add(torch.from_numpy(states[1:]))
    assert (block.wet, block.drying_time_h) == (own.wet, own.drying_time_h)
    for final in (own.final, block.final):
        assert final is not None
        np.testing.assert_array_equal(final, states[len(own.wet) - 1])


def test_a_coarser_airflow_reaches_the_drying_and_converges_and_a_failed_solve_is_lost(case: tempo.ChainCase, taken: list[np.ndarray]) -> None:
    """The final states approach those on the full-grid airflow, which is not COMSOL's; reversed air leaves no wet end after the start."""
    finals = []
    for stride in (5, 2, 1):
        tempo._solve((stride, 10, 1.0), case, scored=True)
        finals.append(taken[-1])
    coarse, middle = (np.abs(final - finals[-1]).max() for final in finals[:2])
    assert coarse > 2.0 * middle > 0.0
    row = _solved(replace(case, bed={**case.bed, "p_in_bc": -np.asarray(case.bed["p_in_bc"])}), _FAST)
    assert (row["valid"], row["first_invalid_hour"], row["predicted_drying_time_h"]) == (False, 1, None)


def _until(case: tempo.ChainCase, end_h: int) -> tempo.ChainCase:
    """Return the case with COMSOL's course cut after ``end_h``."""
    course = case.reference
    return replace(case, reference=replace(course, hours=course.hours[: end_h + 1], wet_end=course.wet_end[: end_h + 1]))


def test_a_step_of_two_hours_is_scored_at_every_hour_of_comsol(case: tempo.ChainCase) -> None:
    """The wet end at 21 h, and at the end of a course of one hour, lies midway between two outputs; beside one out of bounds there is none."""
    truth = np.asarray(case.reference.wet_end, dtype=np.float64)

    def last(end_h: int) -> float:
        return truth[end_h] + _solved(_until(case, end_h), (1, 10, 2.0))["signed_final"]

    assert last(21) == pytest.approx(0.5 * (last(20) + last(22)))
    assert last(1) == pytest.approx(0.5 * (truth[0] + last(2)))
    states = np.repeat(case.start.states, 4, axis=0)
    states[2, 1] = 2.0  # relative humidity at 4 h
    course = _until(case, 6).course(states, np.arange(4) * 2.0, None)
    assert [hour for hour, end in zip(course.hours, course.wet_end, strict=True) if end is None] == [3, 4, 5]


@pytest.mark.parametrize("failure", ["solver", "state"])
def test_a_method_lost_before_its_own_end_has_no_answer(case: tempo.ChainCase, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """A failed solve or a state that is not finite after COMSOL's end leaves the case invalid and untimed; a horizon without the target does not."""
    solve, short = tempo.drying_states, _until(case, 4)

    def lost(*problem: Any, **options: Any) -> Iterator[np.ndarray]:
        yield from islice(solve(*problem, **options), 6)
        if failure == "solver":
            raise RuntimeError(failure)
        yield np.full_like(case.start.states[0], np.nan)

    answered = _solved(replace(short, horizon_h=6.0), _FAST)
    assert (answered["valid"], len(answered["seconds"]), answered["predicted_drying_time_h"]) == (True, tempo.REPETITIONS, None)
    monkeypatch.setattr(tempo, "drying_states", lost)
    unanswered = _solved(short, _FAST)
    assert (unanswered["valid"], unanswered["seconds"], unanswered["signed_final"]) == (False, [], None)
    assert unanswered["final"] == pytest.approx(answered["final"])
    passes = iter([solve, lost, solve, solve])

    def one_lost(*problem: Any, **options: Any) -> Iterator[np.ndarray]:
        yield from next(passes)(*problem, **options)

    monkeypatch.setattr(tempo, "drying_states", one_lost)
    assert _solved(case, _FAST)["seconds"] == []  # lost in one timed pass alone


@pytest.mark.parametrize(("workers", "threads"), [(1, 2), (2, 1)])
def test_two_threads_solve_one_case_and_a_node_one_case_per_core(case: tempo.ChainCase, workers: int, threads: int) -> None:
    """Both resources give the same scores in the order of cases and settings, in processes with exactly their threads."""
    cases = [case, replace(case, case_id="case_2")]
    with tempo._workers(workers, threads) as pool:
        assert pool.submit(torch.get_num_threads).result() == threads
        points = tempo._solver_points(pool, workers, cases, [(1, 10, 0.5), (2, 5, 2.0)])
    assert [[row["case_id"] for row in point["cases"]] for point in points] == [["case_1", "case_2"]] * 2
    assert points[0]["values"]["final_q95"] == pytest.approx(_solved(case, (1, 10, 0.5))["final"])
    assert points[0]["values"]["final_q95"] != points[1]["values"]["final_q95"]


def test_a_batch_answers_each_case_as_alone_and_keeps_lost_ones_apart(case: tempo.ChainCase, monkeypatch: pytest.MonkeyPatch) -> None:
    """One case has no finite airflow and one diverges at once; the third dries as in a batch of its own."""
    spec, scaling = scaling_support.tensorizer_spec(), scaling_support.transient_scaling(scaling_support.spatial_view((21, 21)), horizon=_HORIZON_H)

    class Network(_Network):
        def forward(self, value: torch.Tensor, **options: Any) -> torch.Tensor:
            hot = value[:, spec.model_channel_names.index("T")].amax((1, 2)) > 310.0
            return torch.where(hot.view(-1, 1, 1, 1), torch.inf, 4.0 * super().forward(value, **options))

    def airflow(_steady: Any, inputs: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        return inputs[:, :1].expand(-1, 3, -1, -1).float(), 0.0, 0.0

    monkeypatch.setattr(tempo, "predict_full_grid", airflow)
    network, tensorizer = Network(spec.model_channel_names.index(STEP_CHANNEL), lost_at=None), TransientTensorizer(spec, scaling)
    steady: Any = SimpleNamespace(input_names=("p_in_bc",), output_names=("p", "u", "v"))
    place = (torch.device("cpu"), "fno", "float32", (1.0,))
    context = learning.inference.transient.TransientInferenceContext(network, tensorizer, scaling, *place, steady)
    warmer = np.asarray([20.0, 0.0, 0.0, 0.0], dtype=np.float32)[:, None, None]
    hot = replace(case, start=replace(case.start, states=case.start.states + warmer))
    still = replace(case, bed={**case.bed, "p_in_bc": np.full((21, 21), np.nan)})
    alone, *_empty = tempo._timed_rows(partial(tempo._roll, context, 1.0, [case]), 1)
    rows = tempo._timed_rows(partial(tempo._roll, context, 1.0, [still, hot, case]), 3)
    assert [row["valid"] for row in rows] == [False, False, True]
    assert [row["predicted_drying_time_h"] for row in rows[:2]] == [None, None]
    assert alone["predicted_drying_time_h"] == rows[2]["predicted_drying_time_h"] is not None
    assert rows[2]["final"] == pytest.approx(alone["final"])


@pytest.fixture
def replayed(case: tempo.ChainCase) -> dict[str, np.ndarray]:
    """Return a replay on every fourth node that stops at its target after 1.2 h, with one moisture everywhere, 0.18 and then 0.17 dry basis."""
    states = np.repeat(case.start.states, 3, axis=0)[:, :, ::4, ::4].astype(np.float64)
    states[1:, 2:] *= 0.17 / 0.18
    fields = dict(zip(("T", "phi", "w_surf", "w_int"), states.swapaxes(0, 1), strict=True))
    return {"times_h": np.array([0.0, 1.0, 1.2]), "x": case.bed["x"][0, ::4], "y": case.bed["y"][::4, 0], **fields}


def test_a_replay_is_lifted_per_dry_mass_and_goes_on_after_its_stop(case: tempo.ChainCase, replayed: dict[str, np.ndarray]) -> None:
    """The moisture stays the same between the coarse nodes, although the water density varies; after the stop it falls as in the last hour."""
    course = tempo._replay_course(_until(case, 3), replayed, 1.2)
    start, end = (100.0 * moisture / (1.0 + moisture) for moisture in (0.18, 0.17))
    assert course.drying_time_h == 1.2
    assert course.wet_end == pytest.approx([start, end, 2.0 * end - start, 3.0 * end - 2.0 * start], abs=1e-4)
    early = replayed | {name: replayed[name][[0, 2]] for name in ("T", "phi", "w_surf", "w_int")} | {"times_h": np.array([0.0, 0.4])}
    assert tempo._replay_course(_until(case, 3), early, 0.4).wet_end[1:] == (None, None, None)  # no full hour gives a rate


def test_a_failed_replay_is_an_invalid_case_and_one_without_a_result_is_refused(
    case: tempo.ChainCase, replayed: dict[str, np.ndarray], tmp_path: Path
) -> None:
    """Of three planned replays one is finished, one failed and one belongs to a case of another role, which nobody asks for."""
    replay, inputs, variant = generation.replay, {"case_input_id": "inputs"}, {"mesh": {"nx": 6, "ny": 6}}
    plan = replay.ReplayPlan("coarse", "source", tuple(replay.ReplayRun(f"lentil/case_{number}", "mesh", variant) for number in (1, 2, 3)))
    folder = common.paths.resolve_generation_replay_directory(plan.name, storage_root=tmp_path) / "lentil"
    clocks = {"both": 10.0, "comsol_process": 14.0}
    record = {"parent": {"source": "source", **inputs}, "variant": variant, "drying_time_h": 1.2, "wall_seconds": clocks}
    replay._publish(folder / "case_1" / "mesh", replayed, {**record, "cores": 2, "node": "b"})
    common.serialization.atomic_write_json(folder / "case_2" / "mesh.failed.json", {"reason": "diverged"})
    timing = SimpleNamespace(scientific_solver_seconds=100.0, complete_execution_seconds=130.0, solver_requested_cores=2, solver_hostname="a")
    cases = [replace(_until(case, 3), case_id=case_id) for case_id in ("case_1", "case_2")]
    named = {own.case_id: {"material_family": "lentil", "case_id": own.case_id, **inputs} for own in cases}
    sources = {case_id: SimpleNamespace(load_timing=lambda: timing, source_identity=identity) for case_id, identity in named.items()}
    (fine, coarse), hosts = tempo._comsol_points(cases, sources, plan, tmp_path)
    assert [(row["valid"], row["seconds"]) for row in (*fine["cases"], *coarse["cases"])] == [(True, [100.0])] * 2 + [(True, [10.0]), (False, [])]
    assert hosts == {"a", "b"}
    assert [point["process_seconds_per_case"] for point in (fine, coarse)] == [130.0, 14.0]  # without the case that has no answer
    with pytest.raises(FileNotFoundError):
        tempo._comsol_points(cases, sources, replace(plan, runs=(replace(plan.runs[0], variant="finer"),)), tmp_path)


def _timing_point(setting: str, seconds: Sequence[float | None], final: float, method: str = "flow + drying") -> dict[str, Any]:
    """Return a point of valid cases with the same final error and the given seconds, ``None`` where a case has no recorded time."""
    row = {"material": "lentil", "valid": True, "final": final, "mean": final, "reference_drying_time_h": None, "predicted_drying_time_h": None}
    clocks = [[] if value is None else [value] * 3 for value in seconds]
    return tempo._point(method, setting, [{"case_id": f"case_{index}", "seconds": clock, **row} for index, clock in enumerate(clocks)])


def test_settings_are_compared_at_the_limit_or_at_the_smallest_error_of_the_networks() -> None:
    """Hand-made curves: the fastest within 0.5 points, else the most accurate step in its fastest batch, whose error differs by rounding."""
    opponent = [_timing_point("coarse", [1.0, 1.0], 0.9), _timing_point("middle", [2.0, 6.0], 0.45), _timing_point("fine", [9.0, 9.0], 0.1)]
    good, best = (_timing_point("network", [1.0, 1.0], final) for final in (0.3, 0.05))
    steps = [("4 h, batch 8", 1.0, 1.5), ("1 h, batch 8", 2.0, 0.95001), ("1 h, batch 1", 4.0, 0.95)]
    poor = [_timing_point(setting, [seconds] * 2, final) for setting, seconds, final in steps]
    chosen = [tempo.choose_pair(networks, opponent)[:2] for networks in ([good], poor)]
    assert [[point and point["setting"] for point in pair] for pair in chosen] == [["network", "middle"], ["1 h, batch 8", "coarse"]]
    assert tempo.choose_pair([best], opponent[:1])[1] is None
    assert tempo.speed_up(np.ones(2), np.array([2.0, 6.0]), ["lentil"] * 2) == pytest.approx((4.0, 2.0, 6.0), rel=1e-4)


def test_measurements_of_the_same_runs_are_one_curve_and_compared_on_their_paired_cases(tmp_path: Path) -> None:
    """
    Two steps of one pair of runs compete, another pair of the same names stays apart, and a solver's drying run only names the cases.

    COMSOL has no clock for the case that takes the networks longest, and its replay no case that they answered.
    """
    paths = []

    def record(
        method: str,
        points: list[Any],
        *,
        run: str = "a",
        cpu: str | None = "A",
        resource: str = "two_cores",
        cores: int = 2,
        role: str = "validation",
        step_h: float = 1.0,
    ) -> None:
        identity = {"method": method, "role": role, "cases": 0, "code": 0, "resource": resource, "cpu_model": cpu, "gpu": None}
        identity["setting"] = {"step_h": step_h}
        identity |= {"drying_run": {"scientific_run_name": "drying", "effective_config_digest": run}, "flow_run": {"name": "flow"}}
        hardware = {"cores": cores, "threads": 2, "hosts": ["node"], "precision": "float32"}
        upfront = {"generation_core_hours": 100.0, "training_card_hours": 3.0} if method == "networks" else None
        paths.append(tmp_path / f"{len(paths)}.json")
        paths[-1].write_text(json.dumps({"identity": identity, "hardware": hardware, "upfront": upfront, "points": points}), encoding="utf-8")

    hourly, slow = _timing_point("1 h, batch 1", [9.0, 9000.0], 0.2), _timing_point("1:5:1", [9.0, 9000.0], 0.1, "solver")
    record("networks", [hourly])
    record("networks", [_timing_point("2 h, batch 1", [1.0, 999.0], 0.3)])
    record("networks", [hourly], run="b")
    record("networks", [hourly], resource="gpu", cores=8)
    fine = _timing_point("as generated", [100.0, None], 0.0, "COMSOL fine")
    record("comsol", [fine, _timing_point("mesh", [None, None, 50.0], 0.4, "COMSOL coarse")], cpu=None)
    record("solver", [slow])
    record("solver", [_timing_point("1:10:1", [1.0, 999.0], 0.2, "solver")], run="b")
    record("solver", [slow], cpu="B")
    record("solver", [slow], resource="node", cores=32)

    def compared() -> list[dict[str, str]]:
        text = tempo.compare(paths, tmp_path / "comparison").read_text(encoding="utf-8").partition("## Networks")[2]
        names, _rule, *lines = ([cell.strip() for cell in line.strip("|").split("|")] for line in text.strip().splitlines()[2:])
        return [dict(zip(names, line, strict=True)) for line in lines]

    columns = ("setting", "opponent setting", "paired cases", "speed-up")
    rows = compared()
    assert [[row[name] for name in columns] for row in rows] == [
        ["2 h, batch 1", "as generated", "1", "100"],
        ["2 h, batch 1", "mesh", "0", "-"],
        ["2 h, batch 1", "1:10:1", "2", "1"],
        ["-"] * 4,
        ["1 h, batch 1", "as generated", "1", "11.11"],
        ["1 h, batch 1", "mesh", "0", "-"],
        ["1 h, batch 1", "1:10:1", "2", "0.111"],
        ["-"] * 4,
        ["1 h, batch 1", "1:5:1", "2", "1"],
    ]
    limit, unknown, other = "both hold the limit", "both hold the limit; processor of COMSOL not recorded", "none: measured on different processors"
    assert [row["basis"] for row in rows] == [*[unknown, unknown, limit, other] * 2, limit]

    # On a held-out role the one named setting of each side counts whatever its error, a second one is refused, a second batch size not.
    paths.clear()
    batches = ((1, 4.0, 0.4), (8, 2.0, 0.7))
    record("networks", [_timing_point(f"1 h, batch {size}", [seconds] * 2, error) for size, seconds, error in batches], role="id_test")
    record("solver", [_timing_point("1:10:1", [8.0, 8.0], 0.9, "solver")], role="id_test")
    (row,) = compared()
    assert [row[name] for name in ("setting", "final_q95", "opponent final_q95", "speed-up")] == ["1 h, batch 8", "0.7", "0.9", "4"]
    marked = pd.read_csv(tmp_path / "comparison.csv").query("fastest_within")
    assert list(marked["setting"]) == ["1 h, batch 8", "1:10:1"]
    for method, point in (("solver", _timing_point("1:5:1", [9.0, 9.0], 0.1, "solver")), ("networks", _timing_point("2 h", [1.0, 1.0], 0.1))):
        record(method, [point], role="id_test", step_h=2.0)
        with pytest.raises(ValueError, match="one setting chosen on validation"):
            compared()
        paths.pop()


def test_settings_off_the_grid_or_clock_and_a_part_of_a_node_are_refused(
    case: tempo.ChainCase, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    Strides must tile 20 intervals, steps an hour or the horizon, before any solve; the whole node is needed and a solver has no card.

    A held-out role takes no list of solver settings, and a flow grid needs a flow network; both are refused before a run is read.
    """
    no_pool: Any = None
    for setting in ((3, 10, 1.0), (1, 3, 1.0), (1, 10, 0.3), (1, 10, 1.5), (1, 10, 3.0)):
        with pytest.raises(ValueError, match=r"tile|multiple"):
            tempo._solver_points(no_pool, 1, [case], [_FAST, setting])
    monkeypatch.setattr(tempo, "os", SimpleNamespace(sched_getaffinity=lambda _process: range(4), cpu_count=lambda: 8))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert (tempo._require_resource("solver", "two_cores"), tempo._require_resource("networks", "gpu")) == (2, 4)
    for refused in ("node", "gpu"):
        with pytest.raises(ValueError, match="is measured on"):
            tempo._require_resource("solver", refused)
    options: tuple[dict[str, Any], ...] = ({"method": "solver", "role": "id_test"}, {"method": "networks", "flow_stride": 5})
    for chosen, reason in zip(options, ("one setting chosen on validation", "--flow-stride 5"), strict=True):
        with pytest.raises(ValueError, match=reason):
            tempo.measure(tmp_path, **chosen)


def test_every_method_is_measured_once_on_the_same_cases_and_compared(
    runs: dict[str, Any],  # noqa: F811 -- the imported fixture
    transient_package: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    The records lie below the drying run, a finished one is kept, and the tables hold every method; COMSOL has no error.

    Flow and drying network were trained on the same simulations, whose core hours count once, and each for two hours on a card.
    """
    completed = runs["drying"] = _completed(transient_package, "transient_drying", transient_package["train_dataset"], "drying")
    flow = runs["flow"] = _completed(transient_package, "steady_flow", _publish_flow_dataset(transient_package["root"]), "flow")
    for run in (completed, flow):
        run["summary"] |= {"elapsed_seconds": 7200.0, "runtime_device": {"device_type": "cuda"}}
    monkeypatch.setattr(tempo, "_workers", lambda _count, _threads: contextlib.nullcontext(ThreadPoolExecutor(1)))
    monkeypatch.setattr(tempo, "os", SimpleNamespace(sched_getaffinity=lambda _process: range(2), cpu_count=lambda: 2))
    inference, admitted, flow_task = learning.inference, generation.publication.catalog.AdmittedRawCase, domain.tasks.registry.get_task("steady_flow")
    build, load, admit = inference.transient.build_transient_inference_context, admitted.load_timing, tempo.artifact_plan.generation_case_sources
    scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(flow["normalizer_state"])
    names = (tuple(flow_task.input_names), tuple(flow_task.output_names))
    network = torch.nn.Conv2d(len(names[0]), len(names[1]), 1)
    steady = inference.context.SteadyModelContext("flow", network, scaling, torch.device("cpu"), *names, {"name": "flow"})
    drying_sources: list[Any] = []

    fed: list[tuple[str, tuple[int, ...]]] = []

    def context(*, completed: dict[str, Any], device: torch.device, airflow_model: Any, stride: int | None) -> Any:
        built = replace(build(completed=completed, device=device, stride=stride), airflow_model=airflow_model)
        built.model.register_forward_pre_hook(lambda _module, args: fed.append(("drying", tuple(args[0].shape[-2:]))))
        return built

    def sources(plan: Any, *, task: str, storage_root: Path) -> Any:
        if task == "transient_drying":
            drying_sources.append(admit(plan, task=task, storage_root=storage_root))
        return drying_sources[-1]

    monkeypatch.setattr(inference.transient, "build_transient_inference_context", context)
    network.register_forward_pre_hook(lambda _module, args: fed.append(("flow", tuple(args[0].shape[-2:]))))
    monkeypatch.setattr(inference.context, "load_steady_model", lambda **options: replace(steady, stride=options.get("stride")))
    # The synthetic flow cases have no Source of their own and share no grid coordinates with the drying cases.
    monkeypatch.setattr(tempo.artifact_plan, "generation_case_sources", sources)
    monkeypatch.setattr(inference.airflow, "_require_train_evidence", lambda *_args, **_options: None)
    monkeypatch.setattr(admitted, "load_timing", lambda self: replace(load(self), solver_requested_cores=2))  # the fake COMSOL has one core
    run_dir = str(completed["run_dir"])
    grids = ["--stride", "1", "--flow-stride", "5"]  # of the 16 x 16 nodes, of which both runs were trained on 6 x 6
    networks = (["networks", run_dir, "--airflow", "comsol"], ["networks", run_dir, "--flow-run", str(flow["run_dir"]), *grids])
    commands = (*networks, ["solver", run_dir, "--settings", "1:5:1", "3:5:1"], ["comsol", run_dir])
    assert [cli_chain_tempo.main(command) for command in commands] == [0, 0, 0, 0]
    written = sorted((completed["run_dir"] / "analysis" / "tempo").glob("*.json"))
    records = {record["points"][0]["method"]: record for record in (json.loads(path.read_text(encoding="utf-8")) for path in written)}
    assert set(records) == {"airflow of COMSOL + drying", "flow + drying", "solver", "COMSOL fine"}
    alone, both = (records[name]["upfront"] for name in ("airflow of COMSOL + drying", "flow + drying"))
    assert alone["generation_core_hours"] > 0.0
    assert set(fed) == {("drying", (6, 6)), ("drying", (16, 16)), ("flow", (4, 4))}
    assert records["flow + drying"]["identity"]["setting"] == {"step_h": 1.0, "stride": 1, "flow_stride": 5}
    assert (alone["training_card_hours"], both) == (2.0, alone | {"training_card_hours": 4.0})
    capsys.readouterr()
    assert cli_chain_tempo.main(commands[0]) == 1
    assert "finished" in capsys.readouterr().err
    output = tmp_path / "comparison"
    assert cli_chain_tempo.main(["compare", *map(str, written), "--output", str(output)]) == 0
    table = {row["method"]: row for row in tempo.pd.read_csv(f"{output}.csv").to_dict("records")}
    assert [table["COMSOL fine"][name] for name in ("final_q95", "share_within", "cores")] == [0.0, 1.0, 2]
    assert set(table) == set(records)
    assert table["airflow of COMSOL + drying"]["setting"] == "1 h, batch 1"
    assert table["flow + drying"]["setting"] == "1 h, grid 1, flow grid 5, batch 1"
    assert "COMSOL fine" in (tmp_path / "comparison.md").read_text(encoding="utf-8").partition("## Networks")[2]
