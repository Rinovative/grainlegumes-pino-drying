"""Measure time and error of the whole chain from a bed to its drying time for every method, and compare them on the same cases.

Responsibilities:
  - Time networks and own solvers per case from the inputs in memory to the drying time, and read COMSOL's recorded solver times
  - Score every timing point by the moisture score of the runs and keep one JSON per measurement below the drying run
  - Join measurements into error against time and speed-ups at equal resources

Design principles:
  - One clock for all, from the inputs in memory to the restored answer; reading files, loading a network and starting a process are outside
  - The untimed warm-up is the scored pass, which goes on past COMSOL's end; the timed passes stop at the method's own end
  - Every method is scored at every hour of COMSOL, whatever its step; one that is lost before its own end is invalid and has no time
  - Every measurement runs in fresh processes, because numerical libraries read their thread count when they load
  - Settings are chosen on validation; on a held-out role every method has the one setting its caller names

This module does NOT:
  - Run COMSOL, define the score, solve an equation or train a network
  - Say from how many cases on the networks pay. The run overview does, from the hours recorded here
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import cycle, islice, product, repeat
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import pandas as pd
import torch
from scipy import optimize

from src import common, datasets, domain, experiments, learning
from src.analysis import classical_solvers
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.artifacts.analysis_artifact_classical import drying_states, require_finite
from src.analysis.artifacts.analysis_artifact_transient import admit_airflow_cases
from src.analysis.classical_solvers import classical_solvers_grid as solver_grid
from src.domain.physics import domain_physics_transient_drying as physics
from src.generation import generation_replay as replay
from src.generation.runtime import generation_runtime_node as runtime_node
from src.learning.inference.learning_inference_airflow import AIRFLOW_FIELDS, predict_full_grid

from . import evaluation_scores as scores
from . import evaluation_transient_rollout as rollout
from .evaluation_score_runs import (
    CONTINUED_CALLS,
    REPETITIONS,
    TIMED_BATCH_SIZES,
    RoleCases,
    code_identity,
    evaluated_role,
    lost_course,
    read_course,
    role_identity,
    start_of,
)
from .evaluation_transient_artifact import SCALAR_ORDER, STATE_ORDER, STATIC_ORDER

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from src.datasets.contracts.dataset_contracts_transient import StoredTransientCase
    from src.learning.inference.learning_inference_transient import TransientInferenceContext

type _Map = Mapping[str, Any]
type _Strides = tuple[int | None, int | None]  # of the drying and of the flow network, None for the grid of the training

METHODS: Final = {"networks": ("two_cores", "gpu"), "solver": ("two_cores", "node"), "comsol": ("two_cores",)}  # with their resources
SOLVER_SETTINGS: Final = tuple(product((1, 2, 5), (5, 10, 25, 50), (0.25, 0.5, 1.0, 2.0)))  # strides of airflow and drying, step in h
_CHOOSING_ROLE: Final = "validation"  # the one role whose errors may choose a setting
_TWO: Final = 2
_EQUAL_RESOURCE: Final = {"two_cores": "two_cores", "gpu": "node"}  # of the networks and of an opponent
_SAME_ERROR: Final = 0.01  # points; batches of different size differ by rounding
_TOLERANCE_H: Final = domain.time_axis.TIME_TOLERANCE_H


@dataclass(frozen=True, slots=True)
class ChainCase:
    """Hold what every method starts from in memory, and the target rule and COMSOL's course for the score."""

    case_id: str
    material: str
    start: StoredTransientCase  # the first state alone; its static u, v and p are COMSOL's airflow
    bed: Mapping[str, np.ndarray]  # inputs of the steady task on the full grid
    fixed: physics.DryingFixedValues
    horizon_h: float
    target_wet_basis: float
    limit: float
    reference: scores.Course

    def course(self, states: np.ndarray, times: np.ndarray, drying_time_h: float | None) -> scores.Course:
        """
        Return the course of a replay at COMSOL's hours, the wet end linear in time between two outputs, with its own drying time.

        A replay stops at its target. Where these hours go on, so does its wet end, at the rate of its last hour: held at the stop it would be
        the target, however wrong the replay is. One that stops within its first hour has no such rate and no wet end after its stop.
        """
        rule: dict[str, Any] = {"target_wet_basis": self.target_wet_basis, "limit": self.limit, "end_h": times[-1]}
        outputs = scores.reduce_course(states, times, static=self.start.static, scalars=self.start.scalars, **rule)
        hours, ends = self.reference.hours, np.asarray(outputs.wet_end, dtype=np.float64)  # None becomes NaN
        wet_end = np.interp(hours, outputs.hours, ends, right=np.nan)
        if drying_time_h is not None and len(ends) > 1:
            beyond = np.asarray(hours) - outputs.hours[-1]
            wet_end = np.where(beyond > 0, ends[-1] + beyond * (ends[-1] - ends[-2]), wet_end)
        return scores.Course(hours, tuple(None if math.isnan(end) else end for end in wet_end.tolist()), drying_time_h)


class _Answer(scores.CourseFollower):
    """Name the case that is followed, from its first state on; an unscored pass has no wet end and copies the final state to the host."""

    def __init__(self, case: ChainCase, times: np.ndarray, device: torch.device, *, scored: bool) -> None:
        """Take the first state, on ``device`` like all later ones; ``times`` end with the horizon."""
        rule: dict[str, Any] = {"target_wet_basis": case.target_wet_basis, "limit": case.limit, "device": device}
        super().__init__(case.start.static, case.start.scalars, times, end_h=case.reference.hours[-1] if scored else None, **rule)
        self.case = case
        self.add(torch.from_numpy(case.start.states).to(device))


def _solve(setting: tuple[int, int, float], case: ChainCase, *, scored: bool) -> list[_Answer]:
    """Solve airflow and drying of one case with one solver setting, with an output every hour or every longer step."""
    (airflow_stride, stride, step_h), start = setting, case.start
    times = np.arange(0.0, case.horizon_h + _TOLERANCE_H, max(1.0, step_h))
    answer = _Answer(case, times, torch.device("cpu"), scored=scored)
    fields = dict(zip(STATIC_ORDER, start.static.astype(np.float64), strict=True))
    try:
        problem = classical_solvers.flow.FlowProblem.from_inputs(case.bed)
        fields["p"], fields["u"], fields["v"] = require_finite(classical_solvers.flow.solve_flow(problem, stride=airflow_stride))
        grain, initial = dict(zip(SCALAR_ORDER, start.scalars.tolist(), strict=True)), start.states[0].astype(np.float64)
        x, y = fields.pop("x")[0], fields.pop("y")[:, 0]
        drying = classical_solvers.drying.DryingProblem(x, y, fields, grain, start.T_amb, start.schedule, case.fixed, initial)
        states = drying_states(drying, times, stride=stride, step_h=step_h)
        scores.follow((torch.from_numpy(state)[None, None] for state in states), [answer])
    except classical_solvers.workers.SOLVER_FAILURES as error:
        print(f"{case.case_id} is lost with setting {setting}: {error}")
        answer.lost = True
    return [answer]


def _roll(context: TransientInferenceContext, step_h: float, cases: Sequence[ChainCase], *, scored: bool) -> list[_Answer]:
    """Predict airflow and drying of the cases as one batch; without an airflow network the drying takes COMSOL's airflow."""
    steady, flows = context.airflow_model, cast("list[np.ndarray | None]", [None] * len(cases))
    if steady is not None:
        inputs = torch.stack([torch.from_numpy(np.stack([case.bed[name] for name in steady.input_names])) for case in cases])
        with torch.no_grad():
            flows = list(predict_full_grid(steady, inputs)[0].numpy()[:, [steady.output_names.index(name) for name in AIRFLOW_FIELDS]])
    usable = [index for index, flow in enumerate(flows) if flow is None or np.isfinite(flow).all()]
    answers = {}
    if usable:
        starts, horizon_h = [cases[index].start for index in usable], context.scaling.regular_horizon
        request, times = rollout.batch_request(context, starts, [flows[index] for index in usable], step_h=step_h, horizon_h=horizon_h)
        answers = {index: _Answer(cases[index], own, context.device, scored=scored) for index, own in zip(usable, times, strict=True)}
        block = 1 if context.device.type == "cpu" else CONTINUED_CALLS  # a look at the target makes a card wait
        scores.follow(rollout.roll_batch(context, request, block=block), list(answers.values()))
    for index in set(range(len(cases))) - set(usable):
        answers[index] = _Answer(cases[index], np.zeros(1), context.device, scored=scored)
        answers[index].lost = True
    return [answers[index] for index in range(len(cases))]


def _row(case: ChainCase, course: scores.Course, seconds: Sequence[float]) -> dict[str, Any]:
    """Return one case of a timing point with its score; one that is lost before its own end is invalid, and only a valid one has seconds."""
    row = scores.score_case(course, case.reference)[0]
    if course.target_status == "nonfinite":
        row |= {"valid": False, "signed_final": None}
    return {"case_id": case.case_id, "material": case.material, "seconds": list(seconds) if row["valid"] else [], **row}


def _timed_rows(run: Callable[..., list[_Answer]], share: int) -> list[dict[str, Any]]:
    """Return the scored rows of the warm-up with the seconds of each repetition, divided by ``share`` cases at once; any pass can lose a case."""
    answers, seconds = run(scored=True), []
    for _repetition in range(REPETITIONS):
        began = perf_counter()
        repeated = run(scored=False)
        seconds.append((perf_counter() - began) / share)
        for own, again in zip(answers, repeated, strict=True):
            if again.lost:
                own.lost, own.drying_time_h = True, None
    return [_row(own.case, own.course(), seconds) for own in answers]


def _point(method: str, setting: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return one timing point: the mean over the timed cases of their median seconds, its range over the repetitions, and the score."""
    seconds = np.asarray([row["seconds"] for row in rows if row["seconds"]])
    mean, spread = (float(np.median(seconds, axis=1).mean()), np.sort(seconds.mean(axis=0))[[0, -1]].tolist()) if len(seconds) else (None, None)
    values = scores.summarize_cases(pd.DataFrame(rows))
    return {"method": method, "setting": setting, "seconds_per_case": mean, "seconds_range": spread, "values": values, "cases": rows}


@contextmanager
def _workers(count: int, threads: int) -> Iterator[ProcessPoolExecutor]:
    """Give fresh processes whose numerical libraries load with ``threads`` threads."""
    with classical_solvers.workers.worker_environment(threads), ProcessPoolExecutor(count, multiprocessing.get_context("spawn")) as pool:
        yield pool


def _solver_points(pool: ProcessPoolExecutor, workers: int, cases: Sequence[ChainCase], settings: Sequence[tuple[int, int, float]]) -> list[Any]:
    """Return the points of the solver settings; the seconds of a case are its share of the ``workers`` processes that are busy at once."""
    for airflow_stride, stride, step_h in settings:  # refused before any timing: a stride off the grid and a step off the hours or the horizon
        for value, axis in product((airflow_stride, stride), (cases[0].bed["x"][0], cases[0].bed["y"][:, 0])):
            solver_grid.coarse_nodes(axis, value)
        output_h = max(1.0, step_h)
        for duration, step in ((output_h, 1.0), (output_h, step_h), (cases[0].horizon_h, output_h)):
            domain.time_axis.steps_in(duration, step, label="output interval or horizon")
    jobs = [partial(_solve, setting, case) for setting in settings for case in cases]
    padding = islice(cycle(jobs), workers - 1)  # keeps every core busy until the last job has started
    rows = (row for (row,) in pool.map(_timed_rows, [*jobs, *padding], repeat(workers)))
    return [_point("solver", f"airflow {airflow}, drying {drying}, {step:g} h", list(islice(rows, len(cases)))) for airflow, drying, step in settings]


def _network_points(cases: Sequence[ChainCase], run_dir: Path, flow_run: Path | None, step_h: float, strides: _Strides, policy: str) -> list[Any]:
    """Load the networks for the grids of ``strides`` and return their points, one per batch size."""
    resolution, steady, (stride, flow_stride) = learning.device.resolve_device(policy), None, strides
    points: list[dict[str, Any]] = []
    if flow_run is not None:
        steady = learning.inference.context.load_steady_model(run_dir=flow_run, device_resolution=resolution, stride=flow_stride)
        steady.model.eval()
    with experiments.run.evaluable_run_lease(run_dir) as completed:
        build = learning.inference.transient.build_transient_inference_context
        context = build(completed=completed, device=resolution.device, airflow_model=steady, stride=stride)
    method = f"{steady.identity['name'] if steady else 'airflow of COMSOL'} + {completed['scientific_run_name']}"
    grids = "".join(f", {name} {value}" for name, value in (("grid", stride), ("flow grid", flow_stride)) if value is not None)
    for size in [size for size in TIMED_BATCH_SIZES if size == 1 or (policy == "cuda" and size <= len(cases))]:
        try:  # the first cases fill up the last batch and are not counted again
            batches = [[*cases, *cases][start : start + size] for start in range(0, len(cases), size)]
            rows = [row for batch in batches for row in _timed_rows(partial(_roll, context, step_h, batch), size)]
        except torch.cuda.OutOfMemoryError:
            if not points:
                raise
            break
        points.append(_point(method, f"{step_h:g} h{grids}, batch {size}", rows[: len(cases)]))
    return points


def _replay_course(case: ChainCase, arrays: Mapping[str, np.ndarray], drying_time_h: float | None) -> scores.Course:
    """Return the course of a replay, whose states are interpolated to the full grid, grain water per dry mass as the solver does."""
    fields = dict(zip(STATIC_ORDER, case.start.static.astype(np.float64), strict=True))
    x, y, rho, between = fields["x"][0], fields["y"][:, 0], fields["rho_bu_dry"], solver_grid.interpolation_matrix
    lift_y, lift_x, coarse_rho = between(y, arrays["y"]), between(x, arrays["x"]), between(arrays["y"], y) @ rho @ between(arrays["x"], x).T
    scale = {"T": (1.0, 1.0), "phi": (1.0, 1.0), "w_surf": (coarse_rho, rho), "w_int": (coarse_rho, rho)}
    states = [[scale[name][1] * (lift_y @ (field / scale[name][0]) @ lift_x.T) for field in arrays[name]] for name in STATE_ORDER]
    return case.course(np.asarray(states, dtype=np.float32).swapaxes(0, 1), arrays["times_h"], drying_time_h)


def _comsol_points(cases: Sequence[ChainCase], sources: _Map, plan: replay.ReplayPlan | None, storage_root: Path) -> tuple[list[Any], set[str]]:
    """
    Return COMSOL's points from the recorded solver times of the cases and of their numerical replays, all on two cores, and the hosts.

    A point also has ``process_seconds_per_case``, the mean time of the whole run over its timed cases: for a case as generated with its
    files, for a replay that of COMSOL's process.
    """
    rows: dict[tuple[str, str], list[Any]] = {("COMSOL fine", "as generated"): []}
    whole: dict[tuple[str, str], list[float]] = {("COMSOL fine", "as generated"): []}  # seconds of the whole run of every case
    places, named = set(), {}
    for case in cases:
        timing, source = sources[case.case_id].load_timing(), sources[case.case_id].source_identity
        spent = timing.scientific_solver_seconds
        rows["COMSOL fine", "as generated"].append(_row(case, case.reference, [spent] if spent else []))
        whole["COMSOL fine", "as generated"].append(timing.complete_execution_seconds)
        places.add((timing.solver_requested_cores, timing.solver_hostname))
        named[f"{source['material_family']}/{source['case_id']}"] = case, source["case_input_id"]
    if plan is not None:
        folder = common.paths.resolve_generation_replay_directory(plan.name, storage_root=storage_root)
        for state in replay.replay_states(plan, storage_root=storage_root):
            if state.run.case not in named or set(state.run.settings) - {"mesh", "solver", "relative_tolerance"}:
                continue  # of another role, or no longer the same case
            case, inputs = named[state.run.case]
            course, seconds, process = lost_course(case.reference), [], math.nan
            if state.state != "failed":  # a failed replay has no answer; a missing one is refused by the reader
                arrays, record = replay.load_replay_result(folder / state.run.label)
                if record["parent"]["case_input_id"] != inputs:
                    message = f"Replay {state.run.label} was solved from other inputs than case {case.case_id}."
                    raise ValueError(message)
                course, seconds = _replay_course(case, arrays, record["drying_time_h"]), [record["wall_seconds"]["both"]]
                process = record["wall_seconds"]["comsol_process"]
                places.add((record["cores"], record["node"]))
            rows.setdefault(("COMSOL coarse", state.run.variant), []).append(_row(case, course, seconds))
            whole.setdefault(("COMSOL coarse", state.run.variant), []).append(process)
    if {cores for cores, _host in places} != {_TWO} or (plan is not None and len(rows) == 1):
        message = f"COMSOL is compared on two cores and with coarser replays of these cases; found {sorted(places)} and {list(rows)}."
        raise ValueError(message)
    points = []
    for name, listed in rows.items():
        timed = [seconds for seconds, row in zip(whole[name], listed, strict=True) if row["seconds"]]
        points.append(_point(*name, listed) | {"process_seconds_per_case": math.fsum(timed) / len(timed) if timed else None})
    return points, {host for _cores, host in places}


def _upfront(runs: Sequence[_Map], plan: artifact_plan.ArtifactRolePlan, storage_root: Path) -> dict[str, float | None]:
    """Return what the networks cost before their first case: core hours of COMSOL's Train cases, each once, and card hours of the runs."""
    solved = {}
    for completed in runs:
        split = datasets.preprocessing.splits.admit_split(completed["split_indices"])
        train = replace(plan, source_dataset_ids=(split.train.dataset_id,), case_ids_by_source=(split.train.case_ids,))
        for admitted in artifact_plan.generation_case_sources(train, task=split.task, storage_root=storage_root).values():
            timing = admitted.load_timing()
            solved[admitted.source_identity["simulation_case_id"]] = timing.complete_execution_seconds * timing.solver_requested_cores / 3600.0
    cards: list[Any] = [run["summary"]["elapsed_seconds"] if run["summary"]["runtime_device"]["device_type"] == "cuda" else None for run in runs]
    return {"generation_core_hours": math.fsum(solved.values()), "training_card_hours": None if None in cards else math.fsum(cards) / 3600.0}


def _chain_cases(opened: RoleCases, sources: _Map) -> list[ChainCase]:
    """Read what every method starts from into memory."""
    task, packages, drying, cases, comsol = domain.tasks.registry.get_task("steady_flow"), datasets.packages, "transient_drying", [], opened.comsol()
    recorded = partial(packages.reproduction.dataset_scientific_fixed_values, drying, storage_root=opened.storage_root)
    fixed = {name: physics.drying_fixed_values(recorded(name)) for name in opened.plan.source_dataset_ids}
    for spec in opened.specs:
        case_id, stored, rule = spec.package_case_id, spec.dataset.read_stored_case(spec.package_case_id), comsol[spec.package_case_id]
        inputs = packages.generated_batch.interpret_admitted_source_case(sources[case_id], package_case_id=case_id, task=task)[1]
        bed, horizon_h = dict(zip(task.input_names, inputs.numpy(), strict=True)), spec.dataset.configured_regular_horizon
        values = (rule["target_wet_basis"], rule["limit"], read_course(rule["course"]))
        cases.append(ChainCase(case_id, spec.material_family, start_of(stored), bed, fixed[spec.dataset.dataset_id], horizon_h, *values))
    return cases


def _require_resource(method: str, resource: str) -> int:
    """Return the cores of the measurement, refused where the method is not measured there or the allocation does not hold the resource."""
    cores, node, card = len(os.sched_getaffinity(0)), os.cpu_count() or 1, torch.cuda.is_available()
    fits = {"two_cores": cores >= _TWO or method == "comsol", "node": cores == node, "gpu": card}
    if resource not in METHODS[method] or not fits[resource]:
        message = f"{method} is measured on {' or '.join(METHODS[method])}, got {resource} with {cores} cores of a node of {node}, card: {card}."
        raise ValueError(message)
    return _TWO if resource == "two_cores" else cores


def measure(
    run_dir: Path,
    method: str,
    *,
    resource: str = "two_cores",
    role: str = "validation",
    flow_run: Path | None = None,
    step_h: float | None = None,
    stride: int | None = None,
    flow_stride: int | None = None,
    settings: Sequence[tuple[int, int, float]] = SOLVER_SETTINGS,
    replays: Path | None = None,
) -> Path:
    """
    Measure one method of :data:`METHODS` on one role of a completed drying run and return the JSON, which is never replaced.

    Naming a held-out ``role`` evaluates it. The networks take ``flow_run``, or COMSOL's airflow under that name, the trained ``step_h``, by
    default the smallest, and ``stride`` and ``flow_stride`` as :func:`evaluation_score_runs.score_run` does; the solver ``settings`` of
    airflow stride, drying stride and step in h, on a held-out role one; COMSOL a replay configuration ``replays``.
    """
    if role == "confirmation":
        message = "The confirmation cases are scored by cli_score_runs alone."
        raise ValueError(message)
    if method == "solver" and role != _CHOOSING_ROLE and len(settings) != 1:
        message = f"On the held-out role {role} the solver runs the one setting chosen on validation; name it with --settings, got {len(settings)}."
        raise ValueError(message)
    if flow_stride is not None and flow_run is None:
        message = f"--flow-stride {flow_stride} names the grid of the flow network of --flow-run, which is missing."
        raise ValueError(message)
    cores, storage_root = _require_resource(method, resource), common.paths.get_storage_root().resolve()
    replay_plan = None if replays is None else replay.load_replay_plan(replays)
    with experiments.run.evaluable_run_lease(run_dir) as completed:
        if completed["config"]["task"] != "transient_drying":
            message = "The cases come from a completed drying run; a flow run is given beside it."
            raise ValueError(message)
        runs = [completed, *([] if flow_run is None else [experiments.run.validate_evaluable_run(flow_run)])]
        admit = learning.inference.grid.admit_stride
        strides = admit(completed, stride), admit(runs[-1], flow_stride) if flow_run else None
        plan, _suffix = evaluated_role(completed, run_dir, role, step_h)
        step = cast("artifact_plan.EvaluationStep", plan.evaluation_step).time_step_h
        scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(completed["normalizer_state"])
        sources = artifact_plan.generation_case_sources(plan, task="transient_drying", storage_root=storage_root)
        opened = RoleCases(plan, learning.inference.grid.training_grid(scaling).source_shape, storage_root)
        cases = _chain_cases(opened, sources)
        for dataset in opened.opened:
            dataset.close()
        flow = None
        if flow_run is not None:
            steady = learning.inference.context.load_steady_model(run_dir=flow_run, device_resolution=learning.device.resolve_device("cpu"))
            admit_airflow_cases(steady, list(sources), generation_sources=sources, storage_root=storage_root)
            flow = dict(steady.identity)
        code, chosen = Path(__file__), {"step_h": step, "stride": strides[0], "flow_stride": strides[1]}
        identity = {
            "method": method,
            "resource": resource,
            "role": role,
            "cases": role_identity(plan),
            "drying_run": {key: completed[key] for key in ("scientific_run_name", "effective_config_digest", "selected_checkpoint_sha256")},
            "flow_run": flow,
            "setting": {"networks": chosen, "solver": list(settings), "comsol": replay_plan and asdict(replay_plan)}[method],
            "cpu_model": None if method == "comsol" else runtime_node.read_cpu_model(),
            "gpu": torch.cuda.get_device_name() if resource == "gpu" else None,
            "code": {**code_identity(), "tempo_sha256": common.serialization.python_implementation_sha256(code.parent, (code.name,))},
        }
        name = f"{plan.dataset_name}__{role}__{method}__{resource}-{common.serialization.canonical_json_sha256(identity)[:12]}.json"
        path = common.paths.resolve_analysis_root(completed["run_dir"]) / "tempo" / name
        if path.is_file():
            message = f"This measurement is finished: {path}; move it away to measure again."
            raise FileExistsError(message)
        upfront, threads, hosts = None, None, {platform.node()}
        if method == "comsol":
            points, hosts = _comsol_points(cases, sources, replay_plan, storage_root)
        else:
            upfront = _upfront(runs, plan, storage_root) if method == "networks" else None
            workers = cores if resource == "node" else 1
            with _workers(workers, cores // workers) as pool:
                threads = pool.submit(torch.get_num_threads).result()
                if method == "solver":
                    points = _solver_points(pool, workers, cases, settings)
                else:
                    policy = "cuda" if resource == "gpu" else "cpu"
                    points = pool.submit(_network_points, cases, run_dir, flow_run, step, strides, policy).result()
        hardware = {"cores": cores, "threads": threads, "hosts": sorted(hosts), "precision": "float32" if method == "networks" else "float64"}
        return common.serialization.atomic_write_json(path, {"identity": identity, "hardware": hardware, "upfront": upfront, "points": points})


def fastest_within(points: Sequence[_Map], bound: float) -> _Map | None:
    """Return the fastest timed setting whose 95 % value of the final error is within ``bound`` points."""
    fitting = [point for point in points if point["seconds_per_case"] is not None and point["values"]["final_q95"] <= bound]
    return min(fitting, key=lambda point: point["seconds_per_case"], default=None)


def choose_pair(networks: Sequence[_Map], opponent: Sequence[_Map]) -> tuple[_Map | None, _Map | None, str]:
    """Return the settings to compare and why: the fastest that hold the limit, else the networks' most accurate and the fastest as accurate."""
    ours, theirs = (fastest_within(points, scores.LIMIT_POINTS) for points in (networks, opponent))
    if ours and theirs:
        return ours, theirs, "both hold the limit"
    least = min((point["values"]["final_q95"] for point in networks if point["seconds_per_case"] is not None), default=math.inf)
    ours = ours or fastest_within(networks, least + _SAME_ERROR)
    theirs = fastest_within(opponent, ours["values"]["final_q95"]) if ours and math.isfinite(least) else None
    return ours, theirs, "at the error of the networks"


def speed_up(ours: np.ndarray, theirs: np.ndarray, materials: Sequence[str]) -> tuple[float, float, float]:
    """Return the ratio of the summed seconds of paired cases, the opponent's over the networks', and its 95 % bootstrap interval."""
    # A resampled ratio of sums exceeds r exactly where the resampled mean of (theirs - r * ours) is positive, so each end is a root in r.
    ratios = theirs / ours
    span = (float(ratios.min()) * (1.0 - 1e-6), float(ratios.max()) * (1.0 + 1e-6))
    ends = [partial(lambda end, ratio: scores.bootstrap_mean(theirs - ratio * ours, materials)[end], end) for end in (1, 2)]
    low, high = (float(optimize.root_scalar(end, bracket=span).root) for end in ends)
    return float(theirs.sum() / ours.sum()), low, high


def _comparison_row(networks: _Map, opponent: _Map, *, held_out: bool) -> dict[str, Any]:
    """Return the speed-up of one pair of curves at equal resources on the cases that are timed on both sides."""
    row = {"networks": networks["method"], "on": networks["resource"], "against": opponent["method"], "opponent on": opponent["resource"]}
    if networks["resource"] == "two_cores" and opponent["cpu_model"] not in {None, networks["cpu_model"]}:
        return {**row, "basis": "none: measured on different processors"}
    if held_out:  # each side has one setting, which counts whatever its error here, the networks in their fastest batch
        ours, theirs = (fastest_within(curve["points"], math.inf) for curve in (networks, opponent))
        basis = "the settings named for the held-out role"
    else:
        ours, theirs, basis = choose_pair(networks["points"], opponent["points"])
    if ours is None or theirs is None:
        return {**row, "basis": f"{basis}: no such setting"}
    row["basis"] = basis if opponent["cpu_model"] else f"{basis}; processor of COMSOL not recorded"
    own, other = ({case["case_id"]: case for case in point["cases"] if case["seconds"]} for point in (ours, theirs))
    paired = [case_id for case_id in own if case_id in other]
    for side, point in (("", ours), ("opponent ", theirs)):
        row |= {f"{side}setting": point["setting"], f"{side}final_q95": point["values"]["final_q95"]}
    row["paired cases"] = len(paired)
    if paired:
        spent, replaced = (np.asarray([np.median(side[case_id]["seconds"]) for case_id in paired]) for side in (own, other))
        ratio, low, high = speed_up(spent, replaced, [own[case_id]["material"] for case_id in paired])
        row |= {"speed-up": ratio, "low": low, "high": high}
    return row


def _markdown(rows: Sequence[_Map]) -> str:
    """Return rows as one Markdown table, a missing value as a hyphen."""
    table = pd.DataFrame(rows, dtype=object)
    texts = table.map(lambda value: f"{value:.4g}" if isinstance(value, float) else str(value)).where(table.notna(), "-")
    return "\n".join(f"| {' | '.join(line)} |" for line in (table.columns, ["---"] * len(table.columns), *texts.to_numpy()))


def compare(paths: Sequence[Path], output: Path) -> Path:
    """
    Join records of :func:`measure`, all of one role, its cases and one code, and return the Markdown file with both tables.

    A curve holds the settings of one method on one resource, for networks of one pair of runs. On a held-out role a curve with more than one
    setting is refused, as its errors must not choose; batch sizes of the networks are none. ``output`` has no suffix; ``.csv`` takes the
    timing points alone.
    """
    records, table = [json.loads(path.read_text(encoding="utf-8")) for path in paths], []
    curves: dict[str, dict[str, Any]] = {}
    for key in ("role", "cases", "code"):
        if any(record["identity"][key] != records[0]["identity"][key] for record in records):
            message = f"Only measurements with the same {key} are compared."
            raise ValueError(message)
    for record in records:
        identity, hardware = record["identity"], record["hardware"]
        runs = [identity["drying_run"], identity["flow_run"]] if identity["method"] == "networks" else None  # elsewhere they only name the cases
        place = {"cores": hardware["cores"], **{name: identity[name] for name in ("resource", "cpu_model", "gpu")}}
        for point in record["points"]:
            key = json.dumps([point["method"], runs, place], sort_keys=True)
            curve = curves.setdefault(key, {"method": point["method"], **place, "upfront": record["upfront"], "points": [], "settings": set()})
            curve["points"].append({**point, **hardware})
            curve["settings"].add(json.dumps(identity["setting"], sort_keys=True) if runs else point["setting"])
    held_out = records[0]["identity"]["role"] != _CHOOSING_ROLE
    if several := [f"{curve['method']} on {curve['resource']}" for curve in curves.values() if held_out and len(curve["settings"]) > 1]:
        message = f"On a held-out role every method has the one setting chosen on validation; several are measured for {several}."
        raise ValueError(message)
    bound = math.inf if held_out else scores.LIMIT_POINTS  # a held-out role chooses nothing by its errors
    for curve in curves.values():
        best = fastest_within(curve["points"], bound)
        for point in sorted(curve["points"], key=lambda item: item["seconds_per_case"] or math.inf):
            row = {name: curve[name] for name in ("method", "resource", "cpu_model", "gpu")}
            row |= {name: point[name] for name in ("cores", "threads", "precision", "hosts", "setting", "seconds_per_case", "seconds_range")}
            row |= {name: point["values"][name] for name in ("cases", "invalid_cases", "share_within", "final_q95", "mean_error")}
            table.append({**row, "drying_time_error_h": point["values"]["drying_time"]["median_error_h"], "fastest_within": point is best})
    networks, opponents = ([curve for curve in curves.values() if bool(curve["upfront"]) is own] for own in (True, False))  # only networks have it
    equal = ((own, other) for own in networks for other in opponents if other["resource"] == _EQUAL_RESOURCE[own["resource"]])
    pairs = [_comparison_row(own, other, held_out=held_out) for own, other in equal]
    text = f"## Error against time\n\n{_markdown(table)}\n\n## Networks against each opponent at equal resources\n\n{_markdown(pairs)}\n"
    common.serialization.atomic_write_text(Path(f"{output}.csv"), pd.DataFrame(table).to_csv(index=False))
    return common.serialization.atomic_write_text(Path(f"{output}.md"), text)
