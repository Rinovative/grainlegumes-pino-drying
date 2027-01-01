"""Follow drying beds under heater plans with a drying network or with the project's solver, from any hour of their own course.

Responsibilities:
  - Turn a heater plan and a weather into the inlet table and the energy of one case, on the airflow of a method
  - Follow many plans of one bed to their ends and leave a plan as soon as it cannot win any more
  - Drive one bed on under one plan and keep its states for a later decision and for the viewer
  - Find the earliest end that any of many plans reaches

Design principles:
  - Both methods share the end of the drying, the used lag phase, the energy and the early stop; they differ in one step of the bed alone
  - A bed is dry and a course is lost by the very rules of the moisture score, so a course the score calls invalid never wins
  - A plan is left only when it is too late, has used up a lag phase or is dearer than an admissible one that has ended, so leaving never
    changes the choice; which plans are left depends on the fixed order and chunks, never on the number of processes
  - A step depends on the state before it alone, so a bed driven in parts has the very course of one drive
  - The caller gives the weather with every call, so a method knows no other
  - Plans of one bed differ in their boundary rows alone, so a network request is prepared once per bed

This module does NOT:
  - Choose a plan, assume a weather, or set a deadline
  - Contain numerics of a network, a solver or an airflow
"""

from __future__ import annotations

import math
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Final

import numpy as np
import torch

from src import domain
from src.analysis import classical_solvers
from src.analysis.artifacts import analysis_artifact_transient as artifact_transient
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.learning.inference import learning_inference_transient as inference
from src.learning.inference.learning_inference_airflow import AIRFLOW_FIELDS

from . import evaluation_transient_metrics as transient_metrics
from . import evaluation_transient_rollout as rollout
from .evaluation_transient_artifact import SCALAR_ORDER, STATE_ORDER, STATIC_ORDER

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from concurrent.futures import Executor

    from src.datasets.contracts.dataset_contracts_transient import StoredTransientCase
    from src.domain.physics import domain_physics_transient_drying as physics
    from src.generation.generation_replay import CaseInlet

HORIZON_H: Final = 168
HOURS: Final = np.arange(HORIZON_H + 1.0)
KEPT_STRIDE: Final = classical_solvers.drying.SETTINGS["accurate"]["stride"]  # nodes of the full grid kept for the viewer: those of the check
_KEPT_EVERY_H: Final = 4
_BATCH: Final = 64  # plans a network follows at once
_CHUNK: Final = 10  # plans one solver process follows in turn
_STEP_PARTS: Final = (1, 2, 4)  # an hour whose solve fails is repeated with shorter steps
_STATIC: Final = ("static", "scalars", "t_n", "t_next", "dt")  # what the plans of a request share
_T, _PHI, _SURFACE, _INTERNAL = (STATE_ORDER.index(name) for name in ("T", "phi", "w_surf", "w_int"))
_AIRFLOW: Final = [STATIC_ORDER.index(name) for name in AIRFLOW_FIELDS]


@dataclass(frozen=True, slots=True, eq=False)
class HeatingCase:
    """
    One case with its admitted Source, its true outside air and heater, and the rule that ends its drying.

    ``start`` holds its first state alone, on the airflow of the project's flow solver in place of COMSOL's.
    """

    case_id: str
    material: str
    source: Any
    start: StoredTransientCase
    inlet: CaseInlet
    fixed: physics.DryingFixedValues
    target_wet_basis: float
    limit: float

    @property
    def truth(self) -> Weather:
        """Return the true outside air with the temperature outside the side walls of the data."""
        return Weather(self.inlet.outside_temperature, self.inlet.humidity_ratio, self.start.T_amb)


def with_airflow(start: StoredTransientCase, airflow: np.ndarray) -> StoredTransientCase:
    """Return a stored case on another ``airflow`` ``[3, Y, X]`` in the order of the airflow inference."""
    static = start.static.copy()
    static[_AIRFLOW] = airflow
    return replace(start, static=static)


@dataclass(frozen=True, slots=True, eq=False)
class Weather:
    """Outside temperature in K and humidity ratio in kg/kg at the full hours, and the ``ambient`` temperature in K outside the side walls."""

    temperature: np.ndarray
    humidity_ratio: np.ndarray
    ambient: float


@dataclass(frozen=True, slots=True, eq=False)
class Forecast:
    """
    What a method predicts for one plan from hour 0 to its end.

    ``end_h`` is infinite where the course is lost or not dry at the horizon, and the energy then runs to it. Both
    ``end_h`` and ``energy_kwh`` are NaN for a plan that was left early. ``wet_end`` is the moisture of the wet end in points at the times of
    the method, NaN outside the followed part.
    """

    end_h: float
    energy_kwh: float
    mould_share: float
    admissible: bool
    wet_end: np.ndarray


def meets_limits(time_h: Any, mould_share: Any, deadline_h: float) -> Any:
    """Return whether runs, given as numbers or arrays, are dry by a deadline without a used-up lag phase, which is one with a share of 1 or more."""
    return (time_h <= deadline_h) & (mould_share < 1.0)


@dataclass(frozen=True, slots=True, eq=False)
class _Bed:
    """What reads the states of a bed: dry bulk density and dry mass per cell ``[cell]``, and the target as wet-basis moisture."""

    rho: torch.Tensor
    mass: torch.Tensor
    f_surf: float
    target: float
    limit: float
    grid: tuple[int, int]
    kept_stride: int  # of ``grid``, whose nodes the viewer shows

    def dry_basis(self, states: torch.Tensor) -> torch.Tensor:
        """Return the dry-basis moisture ``[batch, cell]`` of states ``[batch, 4, cell]``."""
        return (self.f_surf * states[:, _SURFACE].double() + (1.0 - self.f_surf) * states[:, _INTERNAL].double()) / self.rho


@dataclass(frozen=True, slots=True, eq=False)
class _Progress:
    """
    The ``wet`` end in points, infinite for a lost bed, and the ``fraction`` of the dry mass above the target at ``hour``, both ``[batch]``.

    ``share`` is the share of the lag phase per hour and ``used`` the used one, both ``[batch, cell]``.
    """

    hour: float
    wet: torch.Tensor
    fraction: torch.Tensor
    share: torch.Tensor
    used: torch.Tensor

    @classmethod
    def begin(cls, states: torch.Tensor, bed: _Bed) -> _Progress:
        """Return the progress of beds that start in ``states``."""
        share, dry_basis = domain.drying_measures.mould_lag_share(states[:, _T], states[:, _PHI]), bed.dry_basis(states)
        # As ``rollout.wet_fraction_series`` for a batch: a cell with negative water lies below the target.
        fraction = (bed.mass * ((dry_basis > 0.0) & (dry_basis / (1.0 + dry_basis) > bed.target))).sum(1) / bed.mass.sum()
        return cls(0.0, rollout.wet_ends(dry_basis, bed.mass, limit=bed.limit), fraction, share, torch.zeros_like(share))

    def after(self, hour: float, states: torch.Tensor, bed: _Bed) -> tuple[_Progress, torch.Tensor]:
        """Return the progress at the next states and the hour each bed got dry in between, infinite for the others; the share stops there."""
        now, step = self.begin(states, bed), hour - self.hour
        held = states.isfinite().flatten(1).all(1) & now.wet.isfinite() & ~rollout.outside_bounds(states.unflatten(2, bed.grid))
        dry, ends = held & (now.fraction <= bed.limit), torch.full_like(now.wet, math.inf)
        for row in dry.nonzero()[:, 0].tolist():
            fractions = float(self.fraction[row]), float(now.fraction[row])
            crossed, _reached = domain.time_axis.first_crossing((self.hour, hour), fractions, bed.limit)
            ends[row] = math.inf if crossed is None else crossed
        width = torch.where(dry, (ends - self.hour) / step, 1.0)[:, None].to(now.share.dtype)
        used = self.used + step * width * (self.share + 0.5 * width * (now.share - self.share))
        return _Progress(hour, torch.where(held, now.wet, math.inf), now.fraction, now.share, used), ends

    def rows(self, rows: Any) -> _Progress:
        """Return the named rows."""
        return _Progress(self.hour, self.wet[rows], self.fraction[rows], self.share[rows], self.used[rows])


@dataclass(frozen=True, slots=True, eq=False)
class CourseState:
    """One driven bed at one hour: what its method goes on from, its progress and the states kept for the viewer."""

    position: int  # on the times of the method
    fields: Any
    hidden: Any
    progress: _Progress
    end_h: float = math.inf
    kept: tuple[dict[str, Any], ...] = ()

    @property
    def lost(self) -> bool:
        """Return whether the course has a state that the moisture score calls invalid."""
        return not bool(self.progress.wet.isfinite().all())

    @property
    def mould_share(self) -> float:
        """Return the largest used share of a lag phase in the bed, infinite for a lost bed."""
        return math.inf if self.lost else float(self.progress.used.max())


@dataclass(frozen=True, slots=True, eq=False)
class Heating:
    """Turn heater plans of one case into inlet tables and energies on the airflow of one method."""

    inlet: CaseInlet
    conditions: domain.drying_measures.CaseConditions

    @classmethod
    def of(cls, source: Any, inlet: CaseInlet, start: StoredTransientCase) -> Heating:
        """Return the heating of an admitted case on the airflow of ``start``, without what only drawing plans or weighing cells needs."""
        nothing = np.empty(0)
        conditions = replace(artifact_transient.case_conditions(source, start), rho_bu_dry=nothing, cell_weights=nothing)
        return cls(replace(inlet, parameter_registry={}), conditions)

    def under(self, weather: Weather, rise_K: np.ndarray) -> domain.time_axis.PiecewiseLinearSchedule:
        """Return the inlet table of one plan under a weather."""
        rows = self.inlet.table(weather.temperature, weather.humidity_ratio, rise_K)
        return domain.time_axis.PiecewiseLinearSchedule(rows[:, 0], rows[:, 1:])

    def energy(self, weather: Weather, table: domain.time_axis.PiecewiseLinearSchedule) -> Callable[[Any], Any]:
        """Return the energy of heater and fan in kWh up to any hours for the inlet table of a plan under this weather."""
        T_in, omega_in = table.at(self.conditions.hours).T
        source = np.interp(self.conditions.hours, self.inlet.hours, weather.temperature)
        return domain.drying_measures.energy_curve(replace(self.conditions, T_in=T_in, omega_in=omega_in, T_source=source))


class _Run:
    """Beds of one method that go on step by step from one state."""

    def __init__(self, state: CourseState, times: np.ndarray) -> None:
        self.fields: Any = state.fields
        self.hidden: Any = state.hidden
        self.position, self.times = state.position, times

    def advance(self) -> torch.Tensor:
        """Take one step and return the states ``[batch, 4, cell]``."""
        raise NotImplementedError

    def keep(self, rows: torch.Tensor) -> None:
        """Go on with these rows of a batch alone."""
        raise NotImplementedError


@torch.inference_mode()
def _follow(
    run: _Run, bed: _Bed, progress: _Progress, energies: Sequence[Callable[[Any], Any]], *, latest_h: float, best_kwh: float
) -> list[Forecast]:
    """
    Follow a batch of plans, each given with its energy in kWh up to any hours, to their ends.

    A plan is admissible that meets its limits with ``latest_h`` as deadline. A finite ``best_kwh``, the energy of an admissible plan, lets those
    go that cannot win any more.
    """
    times, live = run.times, np.arange(len(energies))
    spent, wet_end = np.stack([energy(times) for energy in energies]), np.full((live.size, times.size), np.nan)
    wet_end[:, run.position] = progress.wet.cpu().numpy()
    found = [Forecast(math.nan, math.nan, math.nan, False, course) for course in wet_end]
    while live.size and run.position < times.size - 1:
        states = run.advance()
        hour = times[run.position]
        progress, ends = progress.after(hour, states, bed)
        wet, end_h, mould = torch.stack((progress.wet, ends, progress.used.amax(1).double())).cpu().numpy()
        wet_end[live, run.position] = wet
        dry, lost = np.isfinite(end_h), np.isinf(wet)
        for row in np.flatnonzero(dry | lost | (run.position == times.size - 1)):
            plan, energy = live[row], float(energies[live[row]](min(end_h[row], times[-1])))
            admissible = bool(meets_limits(end_h[row], mould[row], latest_h))
            share = math.inf if math.isnan(mould[row]) else float(mould[row])
            found[plan] = Forecast(float(end_h[row]), energy, share, admissible, wet_end[plan])
            best_kwh = min(best_kwh, energy) if admissible else best_kwh
        stay = ~dry & ~lost
        if math.isfinite(best_kwh):
            stay &= meets_limits(hour, mould, latest_h) & (spent[live, run.position] <= best_kwh)
        live = live[stay]
        if live.size and not stay.all():
            rows = torch.from_numpy(np.flatnonzero(stay)).to(states.device)
            progress = progress.rows(rows)
            run.keep(rows)
    return found


def _view(bed: _Bed, states: torch.Tensor, progress: _Progress) -> dict[str, Any]:
    """Return the state of one bed for the viewer."""

    def thinned(cells: torch.Tensor) -> np.ndarray:
        return cells[0].reshape(bed.grid)[:: bed.kept_stride, :: bed.kept_stride].cpu().numpy().astype(np.float32)

    dry_basis, used = bed.dry_basis(states), progress.used
    fields = {"T": states[:, _T], "moisture": 100.0 * dry_basis / (1.0 + dry_basis), "mould": used}
    whole_bed = {"times": progress.hour, "wet_end": float(progress.wet), "mould_max": float(used.max())}
    return whole_bed | {name: thinned(cells) for name, cells in fields.items()}


@torch.inference_mode()
def _drive(run: _Run, bed: _Bed, state: CourseState, *, stop_h: float, record: bool) -> CourseState:
    """Drive one bed on to ``stop_h`` or its end; ``record`` keeps every fourth hour and the first state at or after the end."""
    progress, end_h, kept = state.progress, state.end_h, list(state.kept)
    while run.times[run.position] < stop_h and math.isinf(end_h) and progress.wet.isfinite().all():
        states = run.advance()
        progress, ends = progress.after(run.times[run.position], states, bed)
        end_h = float(ends)
        if record and (progress.hour % _KEPT_EVERY_H == 0 or math.isfinite(end_h)):
            kept.append(_view(bed, states, progress))
    return CourseState(run.position, run.fields, run.hidden, progress, end_h, tuple(kept))


def _in_chunks(count: int, size: int) -> list[list[int]]:
    """Return the positions of the plans in the order they are followed, the last one, which is the running plan, first."""
    order = [count - 1, *range(count - 1)]
    return [order[start : start + size] for start in range(0, count, size)]


# --- network -----------------------------------------------------------------


class _NetworkRun(_Run):
    """Roll the plans of one bed out as one batch, whose rows differ in state, memory and boundary."""

    def __init__(self, own: _NetworkBed, state: CourseState, weather: Weather, tables: Sequence[domain.time_axis.PiecewiseLinearSchedule]) -> None:
        super().__init__(state, own.times)
        rows = [transient_contract.boundary_rows(table, own.times[:-1], own.times[1:], T_amb=weather.ambient) for table in tables]
        boundary, count = torch.from_numpy(np.stack(rows).astype(np.float32)).to(own.request.context.device), len(tables)
        shared = {name: (values := getattr(own.request, name)).expand(count, *values.shape[1:]) for name in _STATIC}
        self.fields = state.fields.expand(count, *state.fields.shape[1:])
        self.hidden = None if state.hidden is None else [layer.expand(count, *layer.shape[1:]) for layer in state.hidden]
        self.request = replace(own.request, state=self.fields, boundary=boundary, **shared)

    def advance(self) -> torch.Tensor:
        window = inference.window_transient_prepared_request(self.request, origin=self.position, length=1, state=self.fields)
        result = inference.rollout_prepared_transient_autonomous_diagnostic(self.request.context, window, initial_hidden=self.hidden)
        self.fields, self.hidden, self.position = result.states[:, 0], result.final_hidden, self.position + 1
        return self.fields.flatten(2)

    def keep(self, rows: torch.Tensor) -> None:
        self.fields, self.hidden = self.fields[rows], None if self.hidden is None else [layer[rows] for layer in self.hidden]
        shared = {name: getattr(self.request, name)[: len(rows)] for name in _STATIC}
        self.request = replace(self.request, state=self.fields, boundary=self.request.boundary[rows], **shared)


@dataclass(frozen=True, slots=True, eq=False)
class _NetworkBed:
    """The prepared request of one case on the airflow of the flow network, with the times of its steps."""

    request: inference.TransientPreparedRequest
    times: np.ndarray
    bed: _Bed
    heating: Heating
    start: CourseState


class NetworkMethod:
    """Follow the beds of the cases with a drying network on the airflow of a flow network."""

    name: ClassVar = "network"

    def __init__(
        self,
        context: inference.TransientInferenceContext,
        cases: Sequence[HeatingCase],
        airflows: Mapping[str, np.ndarray],
        *,
        step_h: float,
    ) -> None:
        """Prepare one request per case."""
        self.beds = {case.case_id: self._prepare(context, case, airflows[case.case_id], step_h) for case in cases}

    @staticmethod
    def _prepare(context: inference.TransientInferenceContext, case: HeatingCase, airflow: np.ndarray, step_h: float) -> _NetworkBed:
        """Prepare the request of one case and read its start."""
        start = with_airflow(case.start, airflow)
        chain = rollout.assemble_transient_evaluation_case(start, time_step_h=step_h, step_mode="trained_step", dataset_role="id", metadata={})
        request = rollout.prepare_transient_evaluation_case(context, chain, airflow_source="external", external_airflow=airflow).horizon_request
        times = np.arange(request.length + 1) * step_h
        if times[-1] != HORIZON_H:
            message = f"Heating plans need a network that predicts {HORIZON_H} h in steps of {step_h:g} h, this one ends at {times[-1]:g} h."
            raise ValueError(message)
        rho = start.static[STATIC_ORDER.index("rho_bu_dry")].astype(np.float64)
        mass = rho * transient_metrics.trapezoidal_cell_weights(rho.shape)
        density, dry_mass = (torch.from_numpy(values.ravel()).to(context.device) for values in (rho, mass))
        rule = (float(start.scalars[SCALAR_ORDER.index("f_surf")]), case.target_wet_basis, case.limit)
        bed = _Bed(density, dry_mass, *rule, (rho.shape[0], rho.shape[1]), KEPT_STRIDE)
        progress = _Progress.begin(request.state.flatten(2), bed)
        first = CourseState(0, request.state, None, progress, kept=(_view(bed, request.state.flatten(2), progress),))
        return _NetworkBed(request, times, bed, Heating.of(case.source, case.inlet, start), first)

    def foresee(self, case_id: str, state: CourseState, weather: Weather, rises: np.ndarray, *, latest_h: float) -> list[Forecast]:
        """Return the forecast of every plan ``[plan, hour]`` from ``state`` on, the last plan being followed first."""
        own, best_kwh = self.beds[case_id], math.inf
        found: dict[int, Forecast] = {}
        for chunk in _in_chunks(len(rises), _BATCH):
            tables = [own.heating.under(weather, rises[plan]) for plan in chunk]
            energies = [own.heating.energy(weather, table) for table in tables]
            run, progress = _NetworkRun(own, state, weather, tables), state.progress.rows([0] * len(chunk))
            forecasts = _follow(run, own.bed, progress, energies, latest_h=latest_h, best_kwh=best_kwh)
            found |= dict(zip(chunk, forecasts, strict=True))
            best_kwh = min([best_kwh, *(forecast.energy_kwh for forecast in forecasts if forecast.admissible)])
        return [found[plan] for plan in range(len(rises))]

    def drive(self, case_id: str, state: CourseState, weather: Weather, rise_K: np.ndarray, *, stop_h: float) -> CourseState:
        """Return the bed at ``stop_h`` or at its end under one plan."""
        own = self.beds[case_id]
        run = _NetworkRun(own, state, weather, [own.heating.under(weather, rise_K)])
        return _drive(run, own.bed, state, stop_h=stop_h, record=True)


# --- own solver --------------------------------------------------------------


class _SolverRun(_Run):
    """Solve one bed hour by hour on the volumes of the solver."""

    def __init__(self, own: _SolverBed, state: CourseState, weather: Weather, rise_K: np.ndarray) -> None:
        super().__init__(state, HOURS)
        self.solver, self.step_h, self.schedule, self.ambient = own.solver, own.step_h, own.heating.under(weather, rise_K), weather.ambient

    def advance(self) -> torch.Tensor:
        solver, shifted = self.solver, replace(self.schedule, times_h=self.schedule.times_h - self.times[self.position])
        solver.problem = replace(solver.problem, schedule=shifted, T_amb=self.ambient)
        begin, self.fields = self.fields, np.full_like(self.fields, np.nan)
        for parts in _STEP_PARTS:
            solver.factors = None  # kept from the hour before, they would let the course depend on the hour at which a drive or a plan begins
            with suppress(*classical_solvers.workers.SOLVER_FAILURES):
                *_, (self.fields, _flows) = solver.run(begin, end_h=1.0, step_h=self.step_h / parts)
                break
        self.position += 1
        return torch.from_numpy(solver.nodal(self.fields)[None])


@dataclass(frozen=True, slots=True, eq=False)
class _SolverBed:
    """The solver of one case with one setting, without the fields of the full grid."""

    solver: classical_solvers.drying.VolumeSolver
    step_h: float
    bed: _Bed
    heating: Heating
    start: CourseState

    @classmethod
    def of(cls, case: HeatingCase, setting: str) -> _SolverBed:
        """Assemble the solver of a case."""
        start, options = case.start, classical_solvers.drying.SETTINGS[setting]
        fields = dict(zip(STATIC_ORDER, start.static.astype(np.float64), strict=True))
        x, y = fields.pop("x")[0], fields.pop("y")[:, 0]
        grain = dict(zip(SCALAR_ORDER, start.scalars.tolist(), strict=True))
        initial = start.states[0].astype(np.float64)
        problem = classical_solvers.drying.DryingProblem(x, y, fields, grain, start.T_amb, start.schedule, case.fixed, initial)
        solver = classical_solvers.drying.VolumeSolver(problem, stride=options["stride"])
        first = solver.start()
        solver.problem = replace(problem, static={}, initial=np.empty(0))  # stepping needs the volumes alone, and every job carries the solver
        density, dry_mass = torch.from_numpy(solver.rho_bu), torch.from_numpy(solver.volume * solver.rho_bu)
        bed = _Bed(density, dry_mass, grain["f_surf"], case.target_wet_basis, case.limit, solver.shape, 1)
        states = torch.from_numpy(solver.nodal(first)[None])
        progress = _Progress.begin(states, bed)
        begin = CourseState(0, first, None, progress, kept=(_view(bed, states, progress),))
        return cls(solver, options["step_h"], bed, Heating.of(case.source, case.inlet, start), begin)


def _solve_forecasts(own: _SolverBed, state: CourseState, weather: Weather, rises: np.ndarray, *, latest_h: float, best_kwh: float) -> list[Forecast]:
    """Return the forecasts of plans that one process follows in turn."""
    found: list[Forecast] = []
    for rise in rises:
        run = _SolverRun(own, state, weather, rise)
        energy = own.heating.energy(weather, run.schedule)
        found += _follow(run, own.bed, state.progress, [energy], latest_h=latest_h, best_kwh=best_kwh)
        best_kwh = min(best_kwh, found[-1].energy_kwh) if found[-1].admissible else best_kwh
    return found


def _solve_earliest(own: _SolverBed, weather: Weather, rises: np.ndarray, *, latest_h: float) -> float:
    """Return the earliest end of the plans without a used-up lag phase, ``latest_h`` where none ends before it."""
    for rise in rises:
        # As plans without a cost, none is left for its energy, only one that is too late or has used up a lag phase.
        run, free = _SolverRun(own, own.start, weather, rise), [np.zeros_like]
        (found,) = _follow(run, own.bed, own.start.progress, free, latest_h=latest_h, best_kwh=0.0)
        latest_h = found.end_h if found.admissible else latest_h
    return latest_h


def _solve_course(own: _SolverBed, state: CourseState, weather: Weather, rise_K: np.ndarray, *, stop_h: float, record: bool) -> CourseState:
    """Return the bed at ``stop_h`` or at its end under one plan."""
    return _drive(_SolverRun(own, state, weather, rise_K), own.bed, state, stop_h=stop_h, record=record)


def _call(job: bytes) -> bytes:
    """Run one job in a worker; plain pickling copies tensors, while that of a process pool shares them by open files."""
    function, arguments, options = pickle.loads(job)  # noqa: S301 -- written by this process
    return pickle.dumps(function(*arguments, **options))


@contextmanager
def solver_processes() -> Iterator[tuple[Executor, int]]:
    """Give one process with one thread per core of the allocation, and their number."""
    count = len(os.sched_getaffinity(0))
    context = multiprocessing.get_context("spawn")  # a fresh process loads BLAS and OpenMP under the thread count set here
    with classical_solvers.workers.worker_environment(), ProcessPoolExecutor(count, mp_context=context) as pool:
        yield pool, count


class SolverMethod:
    """Follow the beds of the cases with the project's solver on the airflow of its flow solver, plans in parallel processes."""

    name: ClassVar = "solver"

    def __init__(self, pool: Executor, cases: Sequence[HeatingCase], *, setting: str) -> None:
        """Assemble one solver per case."""
        self.pool = pool
        self.beds = {case.case_id: _SolverBed.of(case, setting) for case in cases}

    def _solve(self, function: Callable[..., Any], jobs: Sequence[tuple[Any, ...]], **options: Any) -> list[Any]:
        """Return the results of a function for the arguments of every job, one process per job."""
        running = [self.pool.submit(_call, pickle.dumps((function, job, options))) for job in jobs]
        return [pickle.loads(job.result()) for job in running]  # noqa: S301 -- written by our own workers

    def foresee(self, case_id: str, state: CourseState, weather: Weather, rises: np.ndarray, *, latest_h: float) -> list[Forecast]:
        """Return the forecast of every plan ``[plan, hour]`` from ``state`` on, the last plan being followed first."""
        (first, *others), own, best_kwh = _in_chunks(len(rises), _CHUNK), self.beds[case_id], math.inf
        found: dict[int, Forecast] = {}
        for chunks in ([first], others):  # the first chunk gives the others a plan to beat
            jobs = [(own, state, weather, rises[chunk]) for chunk in chunks]
            for chunk, forecasts in zip(chunks, self._solve(_solve_forecasts, jobs, latest_h=latest_h, best_kwh=best_kwh), strict=True):
                found |= dict(zip(chunk, forecasts, strict=True))
            best_kwh = min((forecast.energy_kwh for forecast in found.values() if forecast.admissible), default=math.inf)
        return [found[plan] for plan in range(len(rises))]

    def drive(self, case_id: str, state: CourseState, weather: Weather, rise_K: np.ndarray, *, stop_h: float, record: bool = False) -> CourseState:
        """Return the bed at ``stop_h`` or at its end under one plan; ``record`` keeps states for the viewer."""
        return self._solve(_solve_course, [(self.beds[case_id], state, weather, rise_K)], stop_h=stop_h, record=record)[0]

    def full_forecasts(self, case_id: str, weather: Weather, rises: np.ndarray) -> list[Forecast]:
        """Return the forecast of every plan from the start on, none left early."""
        own = self.beds[case_id]
        jobs = [(own, own.start, weather, rise[None]) for rise in rises]
        return [found for (found,) in self._solve(_solve_forecasts, jobs, latest_h=math.inf, best_kwh=math.inf)]

    def earliest_end(self, case_id: str, weather: Weather, rises: np.ndarray, *, latest_h: float) -> float:
        """Return the earliest end of the plans without a used-up lag phase, ``latest_h`` where none ends before it."""
        jobs = [(self.beds[case_id], weather, rises[start : start + _CHUNK]) for start in range(0, len(rises), _CHUNK)]
        return min(self._solve(_solve_earliest, jobs, latest_h=latest_h), default=latest_h)
