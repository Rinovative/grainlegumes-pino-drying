"""Produce the moisture score of one finished run of either task on one role of a Dataset.

Responsibilities:
  - Roll a drying network autonomously over every case of the role, many at once on a card, and on until each reaches the target and has a
    state at or after the reference's last whole hour, or the horizon ends, on COMSOL's airflow or on request on that of a flow network
  - Score one run on several grids and model steps in one call that loads the network and reads the cases once
  - Dry every case of a drying Dataset with the project's solver on the airflow a flow network predicts and on COMSOL's
  - Take the field errors of the run in physical units and over the deviations of the full Train role on the full grid
  - Keep what depends on the Dataset alone once beside its analysis products: COMSOL's courses, the solver's courses on the airflow of
    COMSOL and of the flow solver, and the Train deviations
  - On request score the last saved state, a memory erased at intervals, a prediction on another grid than that of the training, or the
    solver beside a network
  - Measure the prediction seconds per case of a loaded network on many cases at once, and on a card record those of the scored grid and step
  - On request measure those of a finished run for one case at a time on two threads of the processor
  - Reuse a finished score of the same identity and refuse any other

Design principles:
  - Networks run through the maintained inference; the solver has its accurate setting where it is judged itself and a coarser one where it
    judges airflows; the score adds no numerics of its own
  - A check on a finished network changes what is scored, never how, and is part of the score's identity and file name
  - All courses that judge an airflow differ in the airflow alone, so equal airflows give the error zero
  - Network and own solver of one table have the same reference and the same hours
  - A held-out role is evaluated only when it is named
  - Case membership comes from the saved split or the Dataset's fixed partition; a case that cannot be read ends the command

This module does NOT:
  - Define the score or its files
  - Write field archives
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from dataclasses import fields as dataclass_fields
from itertools import batched, chain, groupby
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np
import torch

from src import common, datasets, domain, experiments, learning
from src.analysis import classical_solvers
from src.analysis.artifacts import analysis_artifact_contracts as contracts
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.artifacts import analysis_artifact_transient as artifact_transient
from src.analysis.artifacts.analysis_artifact_classical import drying_states, require_finite
from src.domain.physics import domain_physics_transient_drying as physics
from src.learning.models import learning_models_factory as model_factory

from . import evaluation_scores as scores
from . import evaluation_transient_rollout as rollout
from .evaluation_transient_artifact import SCALAR_ORDER, STATE_ORDER, STATIC_ORDER, full_grid_representation

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from src.datasets.contracts.dataset_contracts_transient import StoredTransientCase
    from src.datasets.preprocessing.dataset_preprocessing_splits import SplitContract
    from src.learning.inference.learning_inference import SteadyModelContext
    from src.learning.inference.learning_inference_transient import TransientInferenceContext, TransientPreparedRequest
    from src.learning.learning_device import DeviceResolution

# A stored case with COMSOL's course and target rule (``RoleCases.comsol``) and the airflow it dries on, ``None`` for COMSOL's.
type _NetworkCase = tuple[StoredTransientCase, np.ndarray, Mapping[str, Any], np.ndarray | None]
# The rows of a score, its hourly errors, the field errors of a flow network, and its prediction seconds with the card.
type _Scored = tuple[list[dict[str, Any]], dict[str, np.ndarray], list[dict[str, Any]] | None, dict[str, Any]]

_FLOW: Final = "steady_flow"
_DRYING: Final = "transient_drying"
ROLES: Final = ("validation", "confirmation", "id_test", "material_ood", "parameter_ood")
_SETTING: Final = {"setting": "accurate", **classical_solvers.drying.SETTINGS["accurate"]}  # of the solver that is itself judged against COMSOL
_JUDGE: Final = {"setting": "judge", "stride": 5, "step_h": 1.0}  # of both courses that judge an airflow, whose own errors cancel
_FLOW_STRIDE: Final = 1  # the flow solver on the full stored grid
CONTINUED_CALLS: Final = 12  # calls between two looks at the target; more waste calls, fewer make the card wait more often
_BATCH: Final = 32  # cases a card rolls at once, where they fit
TIMED_BATCH_SIZES: Final = (1, 8, 32, 128, 512)  # on a card, up to the number of cases or the first size that does not fit its memory
REPETITIONS: Final = 3  # timed calls after the warm-up
_TIMED_THREADS: Final = 2  # of the processor, for one case at a time


def _dataset_product(task: str, name: str, kind: str, identity: Mapping[str, Any], storage_root: Path, build: Callable[[], Any]) -> Any:
    """Return what depends on a Dataset alone, built once per identity, whose digest names the file."""
    folder = common.paths.resolve_analysis_root(common.paths.get_experiments_root(storage_root=storage_root) / task / name) / "scores"
    key = common.serialization.canonical_json_sha256(identity)
    path = folder / f"{kind}-{key}.json"
    with common.locking.exclusive_file_lock(folder / "locks" / f"{key}.lock", blocking=True):
        if not path.is_file():
            common.serialization.atomic_write_json(path, {"identity": identity, "content": build()})
    return json.loads(path.read_text(encoding="utf-8"))["content"]


def read_course(value: Mapping[str, Any]) -> scores.Course:
    """Return a course from its JSON form."""
    return scores.Course(tuple(value["hours"]), tuple(value["wet_end"]), value["drying_time_h"], value["lost"])


def _open_dataset(task: str, dataset_id: str, storage_root: Path) -> Any:
    """Open a complete Dataset of either task on its full grid."""
    sampling = datasets.contracts.transient.EVALUATION_SAMPLING if task == _DRYING else None
    view = cast("Any", task)
    request = datasets.runtime.factory.DatasetRequest(dataset_id, view, transient_sampling=sampling, storage_root=storage_root)
    return datasets.runtime.factory.create_dataset(request)


def _train_scales(split: SplitContract, storage_root: Path) -> dict[str, float]:
    """Return the deviation of each field over the full Train role on the full grid, every case weighing one, whatever the run trained on."""
    normalization, drying, dataset_id = datasets.preprocessing.normalization, split.task == _DRYING, split.train.dataset_id
    names = STATE_ORDER if drying else domain.tasks.registry.get_task(_FLOW).output_names

    def fit() -> dict[str, float]:
        dataset, moments = _open_dataset(split.task, dataset_id, storage_root), normalization.CaseWeightedMoments(len(names))
        datasets.preprocessing.splits.require_source_identity(
            dataset, split.train.dataset, role="train", case_ids=split.train.case_ids, train_subset=split.train_subset
        )
        positions = {case_id: position for position, case_id in enumerate(dataset.manifest_binding.case_ids)}
        for case_id in split.case_partition["train"]:
            fields = torch.from_numpy(dataset.read_stored_case(case_id).states).transpose(0, 1) if drying else dataset[positions[case_id]]["y"]
            moments.update(fields)
            moments.close_case()
        return dict(zip(names, normalization.ChannelStatistics(tuple(names), *moments.statistics()).scale.tolist(), strict=True))

    code = Path(cast("str", normalization.__file__))
    fitted_by = common.serialization.python_implementation_sha256(code.parent, (code.name,))
    identity = {"dataset": dict(split.train.dataset), "normalization_sha256": fitted_by}
    fitted = _dataset_product(split.task, dataset_id, "train-scales", identity, storage_root, fit)
    return {name: fitted[name] for name in names}  # in the order of the channels, which the sorted JSON does not keep


def _field_errors(mean_squares: Sequence[float], scales: Mapping[str, float]) -> dict[str, float]:
    """Return the RMSE of each field in physical units and over its Train deviation."""
    rmse = {name: math.sqrt(value) for name, value in zip(scales, mean_squares, strict=True)}
    return {f"rmse_{name}": error for name, error in rmse.items()} | {f"normalized_rmse_{name}": rmse[name] / scales[name] for name in rmse}


def start_of(stored: StoredTransientCase) -> StoredTransientCase:
    """Return a stored case with its first state alone, from which networks and solver begin; it does not hold the others in memory."""
    return replace(stored, states=stored.states[:1].copy(), state_time=stored.state_time[:1], exact_stop_time=None, exact_stop_state=None)


def network_case(stored: StoredTransientCase, rule: Mapping[str, Any], airflow: np.ndarray | None) -> _NetworkCase:
    """Return what the score of a network takes of a case: its start, its states at the whole hours alone, its ``rule`` and its airflow."""
    return start_of(stored), stored.states[scores.whole_hours(stored.state_time, stored.clock.extent_h)], rule, airflow


def _follow_batch(
    context: TransientInferenceContext, cases: Sequence[_NetworkCase], *, step_h: float, horizon_h: float, reset_every: int | None
) -> list[scores.CourseFollower]:
    """Roll cases as one batch from their starts to their ends and return what was followed of each."""
    starts, _references, rules, airflows = zip(*cases, strict=True)
    # A reference that goes on past the time horizon of the network is not cut there, so the request refuses it.
    last_h = max(min(horizon_h, context.scaling.regular_horizon), *(rule["course"]["hours"][-1] for rule in rules))
    request, times = rollout.batch_request(context, starts, airflows, step_h=step_h, horizon_h=last_h)
    followers = []
    for (start, reference, rule, _airflow), own in zip(cases, times, strict=True):
        target: dict[str, Any] = {name: rule[name] for name in ("target_wet_basis", "limit")} | {"end_h": rule["course"]["hours"][-1]}
        followers.append(scores.CourseFollower(start.static, start.scalars, own, reference=reference, device=context.device, **target))
    predicted = rollout.roll_batch(context, request, block=CONTINUED_CALLS, reset_every=reset_every)
    scores.follow(chain((request.state[:, None],), predicted), followers)
    return followers


def follow_cases(
    context: TransientInferenceContext, cases: Sequence[_NetworkCase], *, step_h: float, horizon_h: float, reset_every: int | None = None
) -> list[scores.CourseFollower]:
    """
    Follow cases of one time horizon on a network and return what was followed of each.

    A batch that does not fit the card is halved, down to one case. The hidden state is dropped every ``reset_every`` calls.
    """
    options: dict[str, Any] = {"step_h": step_h, "horizon_h": horizon_h, "reset_every": reset_every}
    try:
        return _follow_batch(context, cases, **options)
    except torch.cuda.OutOfMemoryError:
        if len(cases) == 1:
            raise
    half = len(cases) // 2  # after the handler, which keeps the failed batch on the card
    return [follower for part in (cases[:half], cases[half:]) for follower in follow_cases(context, part, **options)]


def _counted_calls(follower: scores.CourseFollower, reset_every: int | None) -> int:
    """
    Return the model steps of a course to its first state at the target, or to the last state of one that has none.

    A course lost on the reference counts the steps on it. One lost later counts the whole block of ``CONTINUED_CALLS`` in which it is lost;
    these blocks begin at the last whole hour of the reference and at every reset, so they do not depend on the batch.
    """
    last, lost_call = len(follower.times) - 1, len(follower.wet) - 1
    on_reference = int(np.searchsorted(follower.times, follower.hours[-1] + domain.time_axis.TIME_TOLERANCE_H, side="right")) - 1
    if follower.drying_time_h is not None:
        return int(np.searchsorted(follower.times, follower.drying_time_h - domain.time_axis.TIME_TOLERANCE_H))
    if not follower.lost or lost_call < on_reference:
        return on_reference if follower.lost else last
    span = reset_every or last + 1
    began = max(on_reference, lost_call - lost_call % span)
    return min(began + ((lost_call - began) // CONTINUED_CALLS + 1) * CONTINUED_CALLS, began - began % span + span, last)


def solve_course(
    start: StoredTransientCase,
    airflow: np.ndarray | None,
    fixed: physics.DryingFixedValues,
    end_h: int,
    horizon_h: float,
    target_wet_basis: float,
    limit: float,
    setting: Mapping[str, Any],
) -> scores.Course:
    """
    Dry one case with the project's solver from its first state, up to ``end_h`` and on to the target or the horizon.

    ``airflow`` is ``[3, Y, X]`` in the order of the airflow inference; ``None`` takes the case's own, which is COMSOL's. The course has
    no wet end from the hour on at which the solver of that ``setting`` refuses the airflow or fails.
    """
    fields = dict(zip(STATIC_ORDER, start.static.astype(np.float64), strict=True))
    if airflow is not None:
        fields |= zip(learning.inference.airflow.AIRFLOW_FIELDS, airflow.astype(np.float64), strict=True)
    x, y = fields.pop("x")[0], fields.pop("y")[:, 0]
    grain = dict(zip(SCALAR_ORDER, start.scalars.tolist(), strict=True))
    problem = classical_solvers.drying.DryingProblem(x, y, fields, grain, start.T_amb, start.schedule, fixed, start.states[0].astype(np.float64))
    times = np.arange(0.0, horizon_h + domain.time_axis.TIME_TOLERANCE_H)  # every full hour
    follower = scores.CourseFollower(start.static, start.scalars, times, target_wet_basis=target_wet_basis, limit=limit, end_h=end_h)
    states = chain(start.states[:1], drying_states(problem, times, stride=setting["stride"], step_h=setting["step_h"]))
    try:
        scores.follow((torch.tensor(state)[None, None] for state in states), [follower])
    except classical_solvers.workers.SOLVER_FAILURES:
        follower.lost = True
    return follower.course()


def solve_courses(jobs: Sequence[tuple[Any, ...]]) -> list[scores.Course]:
    """Return :func:`solve_course` of every job in order, one process with one thread per core of the allocation."""
    if not jobs:
        return []
    context = multiprocessing.get_context("spawn")  # a fresh process loads BLAS and OpenMP under the thread count set here
    workers = min(len(jobs), len(os.sched_getaffinity(0)))
    with classical_solvers.workers.worker_environment(), ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return list(pool.map(solve_course, *zip(*jobs, strict=True)))


def _drying_role(dataset_id: str, role: str, storage_root: Path) -> artifact_plan.ArtifactRolePlan:
    """Return the plan of one role of a drying Dataset from its fixed partition, with hourly courses."""
    dataset, splits = _open_dataset(_DRYING, dataset_id, storage_root), datasets.preprocessing.splits
    binding, identity = dataset.manifest_binding, splits.split_dataset_identity(dataset.manifest_binding, dataset.payload_identity)
    dataset.close()
    partition, contract = binding.case_partition, datasets.contracts.partition
    if role in ("validation", "confirmation"):
        case_ids = contract.validation_halves(partition, material_by_case=binding.materials)[role == "confirmation"]
    elif role in contract.OOD_PARTITION_ROLES:
        case_ids = contract.evaluation_cases(partition, role)
    else:
        case_ids = tuple(partition[role])
    if not case_ids:
        message = f"Drying Dataset {dataset_id!r} has no {role} cases."
        raise ValueError(message)
    split = _artifact_split(role)
    return artifact_plan.ArtifactRolePlan(
        split=split,
        dataset_role=artifact_plan.dataset_role_of(split),
        dataset_name=dataset_id,
        source_dataset_ids=(dataset_id,),
        source_identities=(identity,),
        case_ids_by_source=(case_ids,),
        membership_digests=(splits.membership_digest(role, identity, case_ids),),
        evaluation_step=artifact_plan.EvaluationStep(1.0, "trained_step"),
    )


def _artifact_split(role: str) -> artifact_plan.ArtifactSplit:
    """Return the artifact split of a role."""
    if role not in ROLES:
        message = f"A run is scored on one role of {list(ROLES)}, got {role!r}."
        raise ValueError(message)
    return cast("artifact_plan.ArtifactSplit", "eval" if role == "id_test" else role)


def role_identity(plan: artifact_plan.ArtifactRolePlan) -> dict[str, Any]:
    """Return the identity of the cases of one role."""
    return {"datasets": [dict(identity) for identity in plan.source_identities], "membership_digests": list(plan.membership_digests)}


def code_identity() -> dict[str, str]:
    """Return the digests of the analysis code of drying, which holds the solver and both networks' inference, and of the score."""
    code = Path(__file__)
    score = common.serialization.python_implementation_sha256(code.parent, (code.name, Path(scores.__file__).name))
    return {**contracts.analysis_producer(_DRYING), "scores_sha256": score}


class RoleCases:
    """Hold the cases of one role of a drying Dataset with COMSOL's courses and targets, and dry them with one setting of the solver."""

    def __init__(
        self, plan: artifact_plan.ArtifactRolePlan, grid_shape: tuple[int, int], storage_root: Path, solver: Mapping[str, Any] = _SETTING
    ) -> None:
        """Open every case of the role on the full grid; the canonical Source cases are read only for the first score of a role."""
        self.plan, self.storage_root, self.grid, self.solver = plan, storage_root, full_grid_representation(grid_shape), solver
        step = cast("artifact_plan.EvaluationStep", plan.evaluation_step)
        self.opened = artifact_transient.load_role_datasets(plan, storage_root=storage_root, spatial_representation=self.grid)
        self.specs = artifact_transient.case_materialization_specs(self.opened, evaluation_step=step)

    def _product(self, kind: str, build: Callable[[], Any], **identity: Any) -> Any:
        """Return one product of the role."""
        bound = {**role_identity(self.plan), "code": code_identity(), **identity}
        return _dataset_product(_DRYING, self.plan.dataset_name, f"{self.plan.split_role}-{kind}", bound, self.storage_root, build)

    def comsol(self) -> dict[str, dict[str, Any]]:
        """Return per case COMSOL's ``course`` with the ``target_wet_basis`` and the ``limit`` of its target."""

        def read() -> dict[str, dict[str, Any]]:
            sources = artifact_plan.generation_case_sources(self.plan, task=_DRYING, storage_root=self.storage_root)
            result = {}
            for spec in self.specs:
                case_id, stored = spec.package_case_id, spec.dataset.read_stored_case(spec.package_case_id)
                canonical, _runtime = artifact_transient.canonical_case_evidence(
                    stored, package_case_id=case_id, case_record=spec.case_record, generation_sources=sources, spatial_representation=self.grid
                )
                completion = canonical["completion"]
                rule = {"target_wet_basis": completion["target_moisture_wb"], "limit": completion["target_wet_fraction_limit"]}
                bed: dict[str, Any] = {"static": stored.static, "scalars": stored.scalars, "limit": rule["limit"]}
                positions = scores.whole_hours(stored.state_time, stored.clock.extent_h)
                wet_end = tuple(rollout.wet_end_points(stored.states[index], **bed) for index in positions)
                result[case_id] = {**rule, "course": asdict(scores.Course(tuple(range(len(wet_end))), wet_end, completion["time_to_target_hours"]))}
            return result

        return self._product("comsol", read)

    def solve(self, airflows: Mapping[str, np.ndarray | None]) -> dict[str, scores.Course]:
        """Return the solver's course of the named cases on their airflows, ``None`` being COMSOL's."""
        return self.solve_each([airflows])[0]

    def solve_each(self, methods: Sequence[Mapping[str, np.ndarray | None]]) -> list[dict[str, scores.Course]]:
        """Return :meth:`solve` for the airflows of several methods, all cases in one pool."""
        recorded, comsol = datasets.packages.reproduction.dataset_scientific_fixed_values, self.comsol()
        fixed = {name: physics.drying_fixed_values(recorded(_DRYING, name, storage_root=self.storage_root)) for name in self.plan.source_dataset_ids}
        jobs: dict[tuple[int, str], tuple[Any, ...]] = {}
        for spec in self.specs:
            case_id = spec.package_case_id
            if own := [index for index, airflows in enumerate(methods) if case_id in airflows]:
                start, rule = start_of(spec.dataset.read_stored_case(case_id)), comsol[case_id]
                span = (rule["course"]["hours"][-1], spec.dataset.configured_regular_horizon)
                values = (fixed[spec.dataset.dataset_id], *span, rule["target_wet_basis"], rule["limit"], self.solver)
                jobs |= {(index, case_id): (start, methods[index][case_id], *values) for index in own}
        courses = dict(zip(jobs, solve_courses(list(jobs.values())), strict=True))
        return [{case_id: course for (own, case_id), course in courses.items() if own == index} for index in range(len(methods))]

    def _solved(self, kind: str, airflows: Callable[[], Mapping[str, np.ndarray | None]], **setting: Any) -> dict[str, scores.Course]:
        """Return the solver's courses on ``airflows``, solved once per Dataset, role and setting."""

        def solve() -> dict[str, dict[str, Any]]:
            return {case_id: asdict(course) for case_id, course in self.solve(airflows()).items()}

        content = self._product(kind, solve, solver=self.solver, **setting)
        return {case_id: read_course(value) for case_id, value in content.items()}

    def solved_on_comsol_airflow(self) -> dict[str, scores.Course]:
        """Return the solver's course of every case on COMSOL's airflow, incomplete where the solver fails."""
        return self._solved("solver", lambda: dict.fromkeys(self.plan.case_ids))

    def solved_on_own_airflow(self) -> dict[str, scores.Course]:
        """Return the solver's course on the airflow of the project's flow solver, without the cases that have none."""

        def airflows() -> dict[str, np.ndarray | None]:
            sources = artifact_plan.generation_case_sources(self.plan, task=_DRYING, storage_root=self.storage_root)
            solved = {case_id: solver_airflow(admitted, case_id) for case_id, admitted in sources.items()}
            return {case_id: airflow for case_id, airflow in solved.items() if airflow is not None}

        return self._solved("flow-solver", airflows, flow_solver={"stride": _FLOW_STRIDE})


def solver_airflow(admitted: Any, case_id: str) -> np.ndarray | None:
    """Return the airflow ``[3, Y, X]`` of the project's flow solver for an admitted Generation case, ``None`` where it has no finite one."""
    task = domain.tasks.registry.get_task(_FLOW)
    inputs = datasets.packages.generated_batch.interpret_admitted_source_case(admitted, package_case_id=case_id, task=task)[1]
    problem = classical_solvers.flow.FlowProblem.from_inputs(dict(zip(task.input_names, inputs.numpy(), strict=True)))
    try:
        pressure, u, v = require_finite(classical_solvers.flow.solve_flow(problem, stride=_FLOW_STRIDE))
    except classical_solvers.workers.SOLVER_FAILURES as error:
        print(f"no airflow of the flow solver for {case_id}: {error}")
        return None
    return np.stack((u, v, pressure))


def lost_course(reference: scores.Course) -> scores.Course:
    """Return the course of a method without an answer, for instance without an airflow, which has the start alone."""
    return scores.Course(reference.hours, (reference.wet_end[0], *(None for _hour in reference.hours[1:])), None, lost=True)


def _solver_columns(cases: RoleCases, *, flow: bool) -> dict[str, dict[str, Any]]:
    """
    Return per case the row of the project's own solver of the network's task, its columns named ``solver_*``.

    It has the network's reference and hours: beside a drying network the drying solver on COMSOL's airflow against COMSOL, beside a flow
    network the flow solver's airflow, dried as the network's is.
    """
    references = courses = cases.solved_on_comsol_airflow()
    if flow:
        courses = cases.solved_on_own_airflow()
    else:
        references = {case_id: read_course(value["course"]) for case_id, value in cases.comsol().items()}
    columns = {}
    for case_id, reference in references.items():
        row, _errors = scores.score_case(courses.get(case_id, lost_course(reference)), reference)
        columns[case_id] = {f"solver_{name}": value for name, value in row.items()}
    return columns


def _predicted_airflows(cases: RoleCases, networks: Sequence[SteadyModelContext]) -> list[dict[str, np.ndarray]]:
    """Return for each grid of a flow network the airflow ``[3, Y, X]`` per drying case of the role, without the cases without a finite one."""
    storage_root, airflow = cases.storage_root, learning.inference.airflow
    sources: dict[str, Mapping[str, Any]] = {}
    for dataset_id in cases.plan.source_dataset_ids:
        manifest = datasets.packages.load_package_manifest_evidence(_DRYING, dataset_id, storage_root=storage_root)
        sources |= {entry["package_case_id"]: entry["source"] for entry in manifest["source_case_identities"]}
    keys = ("source_name", "material_family", "case_id")
    picks = [{key: str(sources[case_id][key]) for key in keys} for case_id in cases.plan.case_ids]
    predicted: list[dict[str, np.ndarray]] = [{} for _network in networks]
    for item in airflow.admit_cases_airflow(networks[0], task=_DRYING, picks=picks, storage_root=storage_root):  # the grid plays no part in it
        for steady, airflows in zip(networks, predicted, strict=True):
            try:
                airflows[item.package_case_id] = airflow.predict_admitted_airflow(steady, item).prediction.numpy()
            except ValueError as error:  # a non-finite airflow
                print(f"no usable airflow for {item.package_case_id}: {error}")
    return predicted


def _repeated(cases: torch.Tensor | TransientPreparedRequest, size: int, device: torch.device) -> torch.Tensor | TransientPreparedRequest:
    """Return a batch of ``size`` cases on ``device`` that repeats the given ones."""
    if isinstance(cases, torch.Tensor):
        return cases[torch.arange(size, device=cases.device) % len(cases)].to(device)
    values = {field.name: getattr(cases, field.name) for field in dataclass_fields(cases)}
    batch: dict[str, Any] = {name: _repeated(value, size, device) for name, value in values.items() if torch.is_tensor(value)}
    return replace(cases, **batch)


def prediction_seconds(context: SteadyModelContext | TransientInferenceContext, cases: torch.Tensor | TransientPreparedRequest) -> float:
    """
    Return the seconds of one call per case on the grid of the loaded ``context`` when the network predicts many cases at once.

    The clock covers a call on inputs that lie on the device, from the assembly of what the network reads to the fields on the full grid.
    A batch size counts with the median of its repeated calls after a warm-up; the best one is taken, on a processor one case at a time.
    ``cases`` are representative and repeated to fill a batch: full-grid inputs ``[case, channel, Y, X]`` of a flow network, or the request
    of a drying network, which holds its airflow and of which the first step is timed.
    """
    transient, card, best = learning.inference.transient, context.device.type == "cuda", math.inf
    if not isinstance(cases, torch.Tensor):
        cases = transient.window_transient_prepared_request(cases, origin=0, length=1)

    def call(batch: Any) -> float:
        began = perf_counter()
        if isinstance(batch, torch.Tensor):
            predict_flow(cast("SteadyModelContext", context), batch)
        else:
            transient.rollout_prepared_transient_autonomous_diagnostic(cast("TransientInferenceContext", context), batch)
        if card:
            torch.cuda.synchronize(context.device)
        return perf_counter() - began

    for size in TIMED_BATCH_SIZES if card else TIMED_BATCH_SIZES[:1]:
        try:
            batch = _repeated(cases, size, context.device)
            _warm_up, *seconds = [call(batch) for _repetition in range(1 + REPETITIONS)]
        except torch.cuda.OutOfMemoryError:
            if math.isinf(best):
                raise
            break
        del batch  # else it takes room beside the next one
        best = min(best, float(np.median(seconds)) / size)
    return best


def two_core_seconds(run_dir: Path | str, strides: Sequence[int]) -> dict[int, float]:
    """
    Return per grid the seconds of one call of a completed run for one case at a time on two threads of the processor.

    The run is loaded on the processor whatever device it was scored on, and predicts the first choosing validation case of its own
    Dataset, a drying network on COMSOL's airflow. Afterwards the process has as many threads as before.
    """
    threads, processor = torch.get_num_threads(), learning.device.resolve_device("cpu", path="device_policy")
    with experiments.run.evaluable_run_lease(run_dir) as completed:
        plan, _suffix = evaluated_role(completed, run_dir, "validation", None)
        dataset_id, case_id = plan.source_dataset_ids[0], plan.case_ids_by_source[0][0]
        dataset = _open_dataset(completed["config"]["task"], dataset_id, common.paths.get_storage_root().resolve())
        grids = {stride: learning.inference.grid.admit_stride(completed, stride) for stride in strides}
        contexts: dict[int, tuple[Any, Any]] = {}  # with the case as its network reads it
        if completed["config"]["task"] == _FLOW:
            steady = learning.inference.context.load_steady_model(run_dir=run_dir, device_resolution=processor)
            (position,) = datasets.preprocessing.splits.role_positions(dataset.identity, (case_id,), label=plan.split_role)
            inputs = dataset[position]["x"][None]
            contexts = {stride: (replace(steady, stride=grid), inputs) for stride, grid in grids.items()}
        else:
            start, step_h = start_of(dataset.read_stored_case(case_id)), cast("artifact_plan.EvaluationStep", plan.evaluation_step).time_step_h
            dataset.close()
            drying = learning.inference.transient.build_transient_inference_context(completed=completed, device=processor.device)
            for stride, own in ((stride, replace(drying, stride=grid)) for stride, grid in grids.items()):
                contexts[stride] = own, rollout.batch_request(own, [start], [None], step_h=step_h, horizon_h=step_h)[0]
        torch.set_num_threads(_TIMED_THREADS)
        try:
            return {stride: prediction_seconds(own, case) for stride, (own, case) in contexts.items()}
        finally:
            torch.set_num_threads(threads)


def _call_speed(context: Any, cases: Any) -> tuple[float, str] | None:
    """Return the seconds per case of one call on the grid of ``context`` and the card, ``None`` without a card or without ``cases``."""
    if context.device.type != "cuda" or cases is None:
        return None
    return prediction_seconds(context, cases), torch.cuda.get_device_name(context.device)


def _speed(measured: tuple[float, str] | None, calls: Sequence[int]) -> dict[str, Any]:
    """Return the prediction seconds per case that takes the mean of ``calls`` at the ``measured`` speed, and the card."""
    seconds, gpu = measured or (None, None)
    return {"prediction_seconds": None if seconds is None else seconds * float(np.mean(calls)), "gpu": gpu}


def _score_batch(
    batch: Sequence[Any],
    predictions: Sequence[tuple[TransientInferenceContext, float, int | None]],
    airflows: Mapping[str, np.ndarray] | None,
    comsol: Mapping[str, Mapping[str, Any]],
    scales: Mapping[str, float],
) -> tuple[list[list[tuple[dict[str, Any], np.ndarray]]], tuple[StoredTransientCase, np.ndarray | None] | None]:
    """
    Read cases of one time horizon once and return the row and the hourly errors of each per prediction, a context, a step and its reset.

    With them comes the start and the airflow of one case for the timing, ``None`` where every case lacks its airflow. The states read are
    released on return, before the next batch is read.
    """
    read, scored = {}, []
    for spec in batch:
        case_id = spec.package_case_id
        if airflows is None or case_id in airflows:
            airflow = None if airflows is None else airflows[case_id]
            read[case_id] = network_case(spec.dataset.read_stored_case(case_id), comsol[case_id], airflow)
    for context, step_h, reset_every in predictions:
        options: dict[str, Any] = {"step_h": step_h, "horizon_h": batch[0].dataset.configured_regular_horizon, "reset_every": reset_every}
        followed = dict(zip(read, follow_cases(context, list(read.values()), **options) if read else (), strict=True))
        rows = []
        for spec in batch:
            case_id, follower = spec.package_case_id, followed.get(spec.package_case_id)
            reference = read_course(comsol[case_id]["course"])
            row, hourly = scores.score_case(follower.course() if follower else lost_course(reference), reference)
            row |= {"calls": follower and _counted_calls(follower, reset_every)}
            errors = _field_errors(follower.mean_squares if follower else [math.nan] * len(scales), scales)
            rows.append(({"case_id": case_id, "material": spec.material_family, **row, **errors}, hourly))
        scored.append(rows)
    return scored, next(((start, airflow) for start, _reference, _rule, airflow in read.values()), None)


def _score_drying(
    cases: RoleCases,
    completed: Mapping[str, Any],
    scales: Mapping[str, float],
    device: torch.device,
    *,
    predictions: Sequence[tuple[int | None, float]],
    checkpoint: Literal["best", "last"],
    reset_every_h: float | None,
    steady: SteadyModelContext | None,
) -> list[_Scored]:
    """
    Return the score of a drying network for each stride and step of ``predictions``, on the airflow of ``steady`` or without it on COMSOL's.

    A case without a finite airflow of ``steady`` is lost from the start on. ``calls`` of a row are the model steps to the first state at the
    target, or to the last state of a course that has none; the speed counts them alone, not the airflow. The cases of a batch are read once.
    """
    if reset_every_h is not None:
        domain.time_axis.positive_hours(reset_every_h, label="--reset-every")
    build = learning.inference.transient.build_transient_inference_context
    context = build(completed=completed, device=device, checkpoint=checkpoint, stride=predictions[0][0])
    contexts = {stride: replace(context, stride=stride) for stride, _step_h in predictions}
    runs = []
    for stride, step_h in predictions:
        reset_every = None if reset_every_h is None else domain.time_axis.steps_in(reset_every_h, step_h, label="--reset-every")
        runs.append((contexts[stride], step_h, reset_every))
    airflows = None if steady is None else _predicted_airflows(cases, [steady])[0]
    tables: list[list[tuple[dict[str, Any], np.ndarray]]] = [[] for _prediction in predictions]
    comsol, timed = cases.comsol(), None
    for _horizon_h, specs in groupby(cases.specs, key=lambda spec: spec.dataset.configured_regular_horizon):
        for batch in batched(specs, _BATCH if device.type == "cuda" else 1):
            scored, last = _score_batch(batch, runs, airflows, comsol, scales)
            timed = last or timed
            for table, rows in zip(tables, scored, strict=True):
                table.extend(rows)
    measured = {}
    for stride, step_h in dict(predictions).items():  # the time of a call does not depend on the step
        own, request = contexts[stride], None
        if timed is not None:
            request, _times = rollout.batch_request(own, [timed[0]], [timed[1]], step_h=step_h, horizon_h=step_h)
        measured[stride] = _call_speed(own, request)
    found: list[_Scored] = []
    for (stride, _step_h), table in zip(predictions, tables, strict=True):
        calls = [row["calls"] for row, _hourly in table if row["calls"] is not None]
        found.append(([row for row, _hourly in table], {row["case_id"]: hourly for row, hourly in table}, None, _speed(measured[stride], calls)))
    return found


def _score_flow(
    cases: RoleCases, networks: Sequence[SteadyModelContext], plan: artifact_plan.ArtifactRolePlan, scales: Mapping[str, float]
) -> list[_Scored]:
    """
    Return the score of a flow network on each of its grids, one context per grid; all its airflows are dried in one pool.

    A drying case without a usable airflow is invalid. The field errors and the speed are those on the cases of ``plan`` in its own Dataset.
    """
    references = cases.solved_on_comsol_airflow()
    if failed := [case_id for case_id, course in references.items() if None in course.wet_end]:
        message = f"The drying solver has no complete course on COMSOL's airflow for {failed}, so no flow network is scored on them."
        raise RuntimeError(message)
    scored: list[_Scored] = []
    solved = cases.solve_each(_predicted_airflows(cases, networks))
    for courses, (fields, speed) in zip(solved, _flow_fields(networks, plan, scales, cases.storage_root), strict=True):
        rows, hourly = [], {}
        for spec in cases.specs:
            case_id, reference = spec.package_case_id, references[spec.package_case_id]
            row, hourly[case_id] = scores.score_case(courses.get(case_id, lost_course(reference)), reference)
            rows.append({"case_id": case_id, "material": spec.material_family, **row})
        scored.append((rows, hourly, fields, speed))
    return scored


def predict_flow(steady: SteadyModelContext, inputs: torch.Tensor) -> torch.Tensor:
    """Return the physical full-grid prediction of a flow network for a batch of full-grid inputs, on its device."""
    steady.model.eval()
    with torch.inference_mode():
        points = learning.inference.grid.at_grid_points(inputs, steady.grid).to(steady.device)
        reference = steady.scaling.state_reference(points)
        encoded = steady.model(steady.scaling.encode_inputs(points, reference=reference))
        return learning.inference.grid.restore_full_grid(steady.scaling.decode_state(encoded, reference=reference), steady.grid)


def _flow_fields(
    networks: Sequence[SteadyModelContext], plan: artifact_plan.ArtifactRolePlan, scales: Mapping[str, float], storage_root: Path
) -> list[tuple[list[dict[str, Any]], dict[str, Any]]]:
    """Return for each grid of a flow network its field errors on every case of the role in its own Dataset, and its speed on them."""
    tables: list[list[dict[str, Any]]] = [[] for _network in networks]
    inputs = None
    for dataset_id, identity, case_ids in zip(plan.source_dataset_ids, plan.source_identities, plan.case_ids_by_source, strict=True):
        dataset = _open_dataset(_FLOW, dataset_id, storage_root)
        datasets.preprocessing.splits.require_source_identity(dataset, identity, role=plan.split_role, case_ids=case_ids)
        for position in datasets.preprocessing.splits.role_positions(dataset.identity, case_ids, label=plan.split_role):
            item, case_id = dataset[position], dataset.identity.sample_ids[position]
            inputs, truth = item["x"][None], item["y"][None]
            for steady, rows in zip(networks, tables, strict=True):
                squares = scores.squared_errors(predict_flow(steady, inputs), truth.to(steady.device))
                errors = _field_errors((squares / math.prod(truth.shape[-2:])).tolist(), scales)
                rows.append({"case_id": case_id, "material": dataset.manifest_binding.materials[case_id], **errors})
    return [(rows, _speed(_call_speed(steady, inputs), [1])) for steady, rows in zip(networks, tables, strict=True)]


def _run_facts(completed: Mapping[str, Any], points: int, speed: Mapping[str, Any]) -> dict[str, Any]:
    """Return what a comparison of runs reads beside the errors, with the ``speed`` of the scored grid and step."""
    config, summary = completed["config"], completed["summary"]
    return {
        "network": config["model"]["kind"],
        "seed": config["run"]["seed"],
        "parameters": summary["model_parameter_counts"]["trainable"],
        "grid_points": points,
        "training_hours": summary["terminal_budget"]["train_seconds"] / 3600.0,
        **speed,
    }


def _planned_role(plans: artifact_plan.ArtifactPlan, completed: Mapping[str, Any], role: str) -> artifact_plan.ArtifactRolePlan:
    """Return one role of a run's plan; the confirming half, of which no artifact is planned, comes from the saved split."""
    split = _artifact_split(role)
    if split != "confirmation":
        return plans.role(split)
    part = datasets.preprocessing.splits.admit_split(completed["split_indices"]).confirmation
    if not part.count:
        message = f"Run {plans.run_name!r} has no {split} cases."
        raise ValueError(message)
    return replace(plans.role("validation"), split=split, case_ids_by_source=(part.case_ids,), membership_digests=(part.membership_digest,))


def evaluated_role(completed: Mapping[str, Any], run_dir: Path | str, role: str, step_h: float | None) -> tuple[artifact_plan.ArtifactRolePlan, str]:
    """Return the plan of one saved role of a run and the suffix of its files; a drying network takes a trained step, by default its smallest."""
    if completed["config"]["task"] == _FLOW:
        return _planned_role(artifact_plan.artifact_plan_from_completed(completed, run_dir=run_dir), completed, role), ""
    default = artifact_plan.default_evaluation_steps(completed)[0]
    step = default if step_h is None else artifact_plan.evaluation_step(completed, step_h)
    if step.step_mode != "trained_step":
        message = f"A run is scored with one of its trained steps {list(artifact_plan.trained_time_steps(completed))} h, got {step_h} h."
        raise ValueError(message)
    plan = _planned_role(artifact_plan.artifact_plan_from_completed(completed, run_dir=run_dir, time_step_h=step.time_step_h), completed, role)
    return plan, "" if step == default else f"__step-{common.names.number_token(step.time_step_h)}"


def _finished_score(path: Path, identity: Mapping[str, Any]) -> scores.ScoredRun:
    """Return the score at ``path``, refused where it answers another identity."""
    finished = scores.load_run_score(path)
    recorded = finished.record["identity"]
    if differing := sorted(key for key in {*recorded, *identity} if recorded.get(key) != identity.get(key)):
        message = f"The score {path} was made with another {', '.join(differing)}; move its three files away to score the run again."
        raise ValueError(message)
    return finished


def score_run(
    run_dir: Path | str,
    *,
    role: str = "validation",
    drying_dataset: str | None = None,
    flow_run: Path | str | None = None,
    step_h: float | None = None,
    checkpoint: Literal["best", "last"] = "best",
    reset_every_h: float | None = None,
    stride: int | None = None,
    flow_stride: int | None = None,
    with_solver: bool = False,
    device_policy: str = "auto",
) -> tuple[Path, scores.ScoredRun]:
    """
    Score one completed run on one role and keep the score below the run, or return the one it has.

    ``flow_run``, ``checkpoint``, ``reset_every_h``, ``stride``, ``flow_stride`` and ``with_solver`` are checks on the finished network: each
    one that differs from its default is part of the score's identity and file name.

    Parameters
    ----------
    run_dir : Path | str
        Completed run of either task, whose Datasets lie below the current storage root.
    role : str, optional
        One of :data:`ROLES`. Naming a held-out one evaluates it, as the artifact build does.
    drying_dataset : str | None, optional
        Drying Dataset on whose role a flow network is scored; required for such a run and refused for a drying network. The field errors
        are those of the same role in the run's own Dataset.
    flow_run : Path | str | None, optional
        Completed flow run on whose airflow, predicted for the same cases, a drying network dries; refused for a flow network. By default
        the drying network takes COMSOL's airflow. The reference is COMSOL's course in both.
    step_h : float | None, optional
        Trained step in h of a drying network, by default its smallest.
    checkpoint : {"best", "last"}, optional
        Saved state of the network: the one with the best validation or the current weights at the end of the training.
    reset_every_h : float | None, optional
        Erase the hidden state of a recurrent network every so many hours, a whole multiple of its step.
    stride : int | None, optional
        Predict on every so many-th node of the full grid, trained on or not, by default on the run's own grid. The errors stay those of the
        full grid.
    flow_stride : int | None, optional
        The same for the network of ``flow_run``.
    with_solver : bool, optional
        Add the columns ``solver_*``: the score of the project's own solver of the network's task against the network's reference, at the
        same hours.
    device_policy : {"auto", "cuda", "cpu"}, optional
        Runtime device policy. On a card a score made without one is made again, with its prediction seconds.

    Returns
    -------
    tuple[Path, ScoredRun]
        The JSON of the score and its content.

    Raises
    ------
    ValueError
        If the options do not fit the task, a network does not fit its grid, the run lacks the role or step, or a finished score has another
        identity.
    RuntimeError
        If a flow network is scored and the solver cannot dry a case on COMSOL's airflow.

    """
    checks: dict[str, Any] = {"flow_run": flow_run, "checkpoint": checkpoint, "reset_every_h": reset_every_h, "flow_stride": flow_stride}
    options: dict[str, Any] = {"role": role, "drying_dataset": drying_dataset, "with_solver": with_solver, "device_policy": device_policy}
    return _score(run_dir, [(stride, step_h)], **checks, **options)[0]


def score_predictions(
    run_dir: Path | str,
    predictions: Sequence[tuple[int | None, float | None]],
    *,
    role: str = "validation",
    drying_dataset: str | None = None,
    device_policy: str = "auto",
) -> list[tuple[Path, scores.ScoredRun]]:
    """
    Score one completed run on several grids and model steps at once and return the scores in the order of ``predictions``.

    Each prediction is a ``stride`` and a ``step_h`` of :func:`score_run` and gives the file its own call would give; finished ones are
    returned and the others computed together. The network is loaded once, the cases of a batch are read once, and the seconds of a call are
    measured once per grid.

    Raises
    ------
    ValueError
        If there is no prediction, two are the same, or :func:`score_run` refuses one.
    RuntimeError
        If a flow network is scored and the solver cannot dry a case on COMSOL's airflow.

    """
    return _score(run_dir, predictions, role=role, drying_dataset=drying_dataset, device_policy=device_policy)


def _score(
    run_dir: Path | str,
    predictions: Sequence[tuple[int | None, float | None]],
    *,
    role: str,
    drying_dataset: str | None,
    device_policy: str,
    flow_run: Path | str | None = None,
    checkpoint: Literal["best", "last"] = "best",
    reset_every_h: float | None = None,
    flow_stride: int | None = None,
    with_solver: bool = False,
) -> list[tuple[Path, scores.ScoredRun]]:
    """Return the score of every prediction, a stride and a step, of one run; the missing ones are computed together."""
    began = perf_counter()
    with experiments.run.evaluable_run_lease(run_dir) as completed:
        flow = completed["config"]["task"] == _FLOW
        if flow is (drying_dataset is None) or (flow and (flow_run is not None or any(step_h is not None for _stride, step_h in predictions))):
            message = "A flow network is scored with --drying-dataset and without --step-h and --flow-run, a drying network without the former."
            raise ValueError(message)
        kind = completed["config"]["model"]["kind"]
        if reset_every_h is not None and not model_factory.carries_hidden_state(kind):
            message = f"--reset-every needs a recurrent drying network, got a {kind} network."
            raise ValueError(message)
        if flow_stride is not None and flow_run is None:
            message = f"--flow-stride {flow_stride} names the grid of the flow network of --flow-run, which is missing."
            raise ValueError(message)
        named = {"last": checkpoint == "last", "solver": with_solver}
        resets = [] if reset_every_h is None else [f"reset-{common.names.number_token(reset_every_h)}"]
        network = None if flow_run is None else experiments.run.validate_evaluable_run(Path(flow_run))
        flows = [] if network is None else [f"flow-{network['effective_config_digest'][:12]}"]
        inference_grid = learning.inference.grid
        strides = [inference_grid.admit_stride(completed, stride) for stride, _step_h in predictions]
        flow_stride = None if network is None else inference_grid.admit_stride(network, flow_stride)
        storage_root = common.paths.get_storage_root().resolve()
        roles = {step_h: evaluated_role(completed, run_dir, role, step_h) for _stride, step_h in predictions}
        drying = None if drying_dataset is None else _drying_role(drying_dataset, role, storage_root)
        shared = {
            "run_name": completed["scientific_run_name"],
            "config_sha256": completed["effective_config_digest"],
            "checkpoint_sha256": completed["summary"]["last_checkpoint_sha256"] if checkpoint == "last" else completed["selected_checkpoint_sha256"],
            "role": role,
            "solver": _JUDGE if flow else _SETTING if with_solver else None,
            "code": code_identity(),
        }
        if network is not None:
            shared["flow_run"] = {key: network[key] for key in ("scientific_run_name", "effective_config_digest", "selected_checkpoint_sha256")}
        planned: dict[Path, tuple[dict[str, Any], int | None, float]] = {}  # identity, stride and step per file
        for stride, (_named, step_h) in zip(strides, predictions, strict=True):
            own, suffix = roles[step_h]
            plan, step = drying or own, cast("artifact_plan.EvaluationStep", (drying or own).evaluation_step).time_step_h
            grids = [f"{name}-{value}" for name, value in (("stride", stride), ("flow-stride", flow_stride)) if value is not None]
            checks = [name for name, chosen in named.items() if chosen] + resets + flows + grids
            identity = {**shared, "cases": role_identity(plan), "flow_cases": role_identity(own) if flow else None, "step_h": None if flow else step}
            path = common.paths.resolve_scores_dir(completed["run_dir"]) / f"{'__'.join((plan.dataset_name, role + suffix, *checks))}.json"
            planned[path] = {**identity, **({"checks": checks} if checks else {})}, stride, step
        if not predictions or len(planned) < len(predictions):
            message = f"A run is scored for at least one prediction, each a stride and a step of its own, got {list(predictions)}."
            raise ValueError(message)
        resolution: DeviceResolution = learning.device.resolve_device(device_policy, path="device_policy")
        finished = {path: _finished_score(path, identity) for path, (identity, _stride, _step) in planned.items() if path.is_file()}
        if resolution.device.type == "cuda":
            finished = {path: score for path, score in finished.items() if score.record["run"]["prediction_seconds"] is not None}
        if missing := [path for path in planned if path not in finished]:
            chosen = [planned[path][1:] for path in missing]
            split = datasets.preprocessing.splits.admit_split(completed["split_indices"])
            scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(completed["normalizer_state"])
            scales = _train_scales(split, storage_root)
            shape = inference_grid.training_grid(scaling).source_shape
            cases = RoleCases(plan, shape, storage_root, _JUDGE if flow else _SETTING)  # the plans of the steps hold the same cases
            try:
                load = learning.inference.context.load_steady_model
                if flow:
                    steady = load(run_dir=run_dir, device_resolution=resolution, checkpoint=checkpoint, stride=chosen[0][0])
                    scored = _score_flow(cases, [replace(steady, stride=stride) for stride, _step in chosen], own, scales)
                else:
                    air = None if flow_run is None else load(run_dir=flow_run, device_resolution=resolution, stride=flow_stride)
                    options: dict[str, Any] = {"checkpoint": checkpoint, "reset_every_h": reset_every_h, "steady": air}
                    scored = _score_drying(cases, completed, scales, resolution.device, predictions=chosen, **options)
                columns = _solver_columns(cases, flow=flow) if with_solver else {}
            finally:
                for dataset in cases.opened:
                    dataset.close()
            for path, (stride, _step), (rows, hourly, fields, speed) in zip(missing, chosen, scored, strict=True):
                record = {
                    "identity": planned[path][0],
                    "run": _run_facts(completed, math.prod(inference_grid.prediction_grid(scaling, stride).represented_shape), speed),
                    "train_scales": scales,
                    "flow_fields": fields,
                    "wall_seconds": perf_counter() - began,  # of the whole call, also where it made several scores
                }
                table = scores.pd.DataFrame([row | columns.get(row["case_id"], {}) for row in rows])
                scores.write_run_score(path, record, table, hourly)
                finished[path] = scores.load_run_score(path)
        return [(path, finished[path]) for path in planned]
