"""Solve airflow and drying of one stored case with the classical solvers, condition D of the airflow-to-drying pipeline, on one core.

Responsibilities:
  - Solve the airflow on the full grid from the case's permeability and inlet pressure, and the drying on it per solver setting
  - Time airflow plus drying of that solve up to the end of the reference, then follow the setting to its own end
  - Refuse a non-finite airflow or drying state and keep the message of a failed solve in place of a result, per setting
  - Start the process that solves the cases of a build in turn, with one thread per numerical library

Design principles:
  - COMSOL airflow never enters the drying
  - A setting reports at the evaluated times; its own time step is the largest whole part of the evaluated step within the setting's
  - The evaluated solve is the timed one, once per setting, as COMSOL's own time is one run; the clock covers assembly, solve and
    interpolation and leaves out reading the case, as those of the networks do
  - BLAS and OpenMP read their thread count when they load, so one core needs a process of its own, and the build keeps its threads

This module does NOT:
  - Contain numerics of the solvers, compare with a reference or run a network
  - Admit persisted evidence
"""

from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import islice
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from src import domain
from src.analysis import classical_solvers
from src.analysis.evaluation import evaluation_transient_artifact as sequence_artifact
from src.analysis.evaluation import evaluation_transient_rollout as rollout

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from src.datasets.contracts.dataset_contracts_transient import StoredTransientCase
    from src.domain.physics.domain_physics_transient_drying import DryingFixedValues

# The thread counts of OpenMP, which PyTorch follows, and of the BLAS libraries of PyTorch, NumPy and SciPy.
_ONE_THREAD: Final[Mapping[str, str]] = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
_FAILURES: Final = (RuntimeError, ValueError)  # no convergence or a singular matrix; backflow, a stride off the grid or a non-finite result


@cache
def one_core_worker() -> ProcessPoolExecutor:
    """Return the one process of a build that runs :func:`solve_case`, started with one thread per numerical library; ours keep their threads."""
    worker = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    inherited = {name: os.environ[name] for name in _ONE_THREAD if name in os.environ}
    os.environ.update(_ONE_THREAD)
    try:
        worker.submit(int)  # the first task starts the process, which takes over the environment of this moment
    finally:
        for name in _ONE_THREAD:
            del os.environ[name]
        os.environ.update(inherited)
    return worker


def _finite(values: np.ndarray) -> np.ndarray:
    """Return the result of a solver, refused where it is not finite."""
    if not np.isfinite(values).all():
        message = "The solver returned non-finite values."
        raise ValueError(message)
    return values


def _drying_states(problem: classical_solvers.drying.DryingProblem, times: np.ndarray, *, stride: int, step_h: float) -> Iterator[np.ndarray]:
    """Yield the states on the stored grid at the evaluated times after the start, each solved only when it is taken."""
    step = times[-1] / (len(times) - 1)
    parts = max(1, math.ceil(step / step_h - domain.time_axis.TIME_TOLERANCE_H))
    solver = classical_solvers.drying.VolumeSolver(problem, stride=stride)
    for state, _flows in islice(solver.run(solver.start(), end_h=times[-1], step_h=step / parts), parts - 1, None, parts):
        yield _finite(solver.fine(state))


def solve_case(
    start: StoredTransientCase,
    flow_problem: classical_solvers.flow.FlowProblem,
    fixed: DryingFixedValues,
    settings: Mapping[str, Mapping[str, Any]],
    *,
    times: np.ndarray,
    calls: int,
    rule: Mapping[str, float],
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, float]]:
    """
    Solve airflow and drying of one case with every solver setting.

    Parameters
    ----------
    start : StoredTransientCase
        The stored case, of whose states only the first is read, on the grid of ``flow_problem``.
    flow_problem : classical_solvers.flow.FlowProblem
        Permeability and inlet pressure of the case.
    fixed : DryingFixedValues
        Fixed physical values of the case's Sources.
    settings : Mapping[str, Mapping[str, Any]]
        Solver settings by name, as ``classical_solvers.drying.SETTINGS``.
    times : numpy.ndarray
        Evaluated times in h from the start to the time horizon, the same as those of the network.
    calls : int
        Evaluated steps up to the end of the reference.
    rule : Mapping[str, float]
        ``target_wet_basis``, the target moisture, and ``target_fraction_limit``, the limit of the dry-mass fraction above it.

    Returns
    -------
    tuple[dict[str, dict[str, Any]], dict[str, numpy.ndarray], dict[str, float]]
        Per setting the ``reason`` it failed, else ``None``, with the ``target`` evidence of its course up to its own end and the
        ``limit`` behind it; and of every setting that solved the case its states on the reference after the start, and the seconds of
        airflow plus drying up to there.

    """
    bed: dict[str, Any] = {"static": start.static, "scalars": start.scalars, "target_wet_basis": rule["target_wet_basis"]}
    limit, fields = rule["target_fraction_limit"], dict(zip(sequence_artifact.STATIC_ORDER, start.static.astype(np.float64), strict=True))
    began = perf_counter()
    try:
        fields["p"], fields["u"], fields["v"] = _finite(classical_solvers.flow.solve_flow(flow_problem))
    except _FAILURES as error:
        return {name: {"reason": f"airflow_solve_failed: {error}", "target": None} for name in settings}, {}, {}
    flow_seconds = perf_counter() - began
    x, y = fields.pop("x")[0], fields.pop("y")[:, 0]
    scalars, initial = dict(zip(sequence_artifact.SCALAR_ORDER, start.scalars.tolist(), strict=True)), start.states[0].astype(np.float64)
    problem = classical_solvers.drying.DryingProblem(x, y, fields, scalars, start.T_amb, start.schedule, fixed, initial)
    evidence: dict[str, dict[str, Any]] = {}
    states: dict[str, np.ndarray] = {}
    seconds: dict[str, float] = {}
    for name, setting in settings.items():
        began = perf_counter()
        try:
            steps = _drying_states(problem, times, **setting)
            course = [start.states[0], *islice(steps, calls)]
            clock = flow_seconds + perf_counter() - began
            wet = rollout.wet_fraction_series(np.stack(course), **bed)
            while wet.min() > limit and (state := next(steps, None)) is not None:
                course.append(state)
                wet = rollout.wet_fraction_series(state[None], **bed)
        except _FAILURES as error:
            evidence[name] = {"reason": f"drying_solve_failed: {error}", "target": None}
            continue
        target = rollout.predicted_target_evidence(np.stack(course), times[: len(course)], **bed, target_fraction_limit=limit)
        evidence[name] = {"reason": None, "target": {**target, "limit": limit}}
        states[name], seconds[name] = np.stack(course[1 : calls + 1]), clock
    return evidence, states, seconds
