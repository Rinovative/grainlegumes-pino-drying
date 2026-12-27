"""Check condition D of one case: its solves against direct calls of both solvers, its own end, its failures and its process.

Responsibilities:
  - Check that D is the drying solver on the flow solver's airflow, in both settings, at evaluated steps finer and coarser than theirs
  - Check that D goes on after the reference to its own end, the first crossing on its own steps, with one clock per setting
  - Check that a failed, refused or non-finite solve keeps its message, and the other setting its result and clock
  - Check that the process of the solves has one thread per numerical library and leaves this process its own

Design principles:
  - A hand-made heterogeneous bed of 21 x 21 nodes, which both settings of the solver tile
  - The stored COMSOL airflow is another one, so a solve that used it would differ

This module does NOT:
  - Check the solvers themselves, the statistics against COMSOL or the persisted evidence
  - Judge a measured time
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch

from src import domain
from src.analysis import classical_solvers
from src.analysis.artifacts import analysis_artifact_classical as classical_cases
from src.analysis.evaluation import evaluation_transient_artifact as artifact
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.datasets.contracts.dataset_contracts_transient import StoredTransientCase
from src.domain.physics import domain_physics_transient_drying as physics

_FIXED = physics.DryingFixedValues(
    cp_w=4180.0,
    h_fg=2.45e6,
    D_v_air=2.5e-5,
    M_v=0.018015,
    U_wall=0.5,
    p_ref=101325.0,
    phi_clip_min=1e-6,
    phi_clip_max=0.999,
    T_kin_ref=308.15,
)
_SCALARS = {
    "r_surf_0": 2e-4,
    "r_int_surf": 0.2,
    "f_surf": 0.3,
    "E_a": 25000.0,
    "A_osw": 12.0,
    "B_osw": -0.05,
    "C_osw": 0.35,
    "k_gr": 0.3,
    "cp_gr_dry": 1500.0,
}
_RULE = {"target_wet_basis": 0.12, "target_fraction_limit": 0.05}
_REFERENCE_H = 4.0
_HORIZON_H = 40.0


def _start() -> StoredTransientCase:
    """Return the first state of a wet bed whose COMSOL airflow is plug flow, with an inlet to 40 h."""
    x, y = np.linspace(0.0, 1.2, 21), np.linspace(0.0, 0.75, 21)
    X, Y = np.meshgrid(x, y)
    rho = 750.0 * (1.0 - 0.05 * np.sin(4.0 * X))
    fields = {
        "x": X,
        "y": Y,
        "u": 0.0 * X,
        "v": 0.0 * X + 0.4,
        "p": 300.0 * (1.0 - Y / 0.75),
        "eps_bed": 0.4 + 0.03 * np.sin(4.0 * X),
        "rho_bu_dry": rho,
    }
    return StoredTransientCase(
        package_case_id="lentil__case_0001__000000000001",
        states=np.stack([np.full_like(X, 293.0), np.full_like(X, 0.75), 0.18 * rho, 0.18 * rho])[None].astype(np.float32),
        state_time=np.zeros(1),
        stored_interval_h=0.5,
        static=np.stack([fields[name] for name in artifact.STATIC_ORDER]).astype(np.float32),
        scalars=np.asarray([_SCALARS[name] for name in artifact.SCALAR_ORDER], dtype=np.float32),
        T_amb=288.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, _HORIZON_H]), np.array([[303.0, 0.008], [318.0, 0.008]])),
        exact_stop_time=None,
        exact_stop_state=None,
    )


def _flow_problem() -> classical_solvers.flow.FlowProblem:
    """Return a heterogeneous anisotropic bed on the stored grid."""
    X, Y = (_start().static[index].astype(np.float64) for index in range(2))
    Kxx, Kyy = 1e-8 * np.exp(0.5 * np.sin(3.0 * X + 1.0) + 0.3 * Y), 1e-8 * np.exp(0.4 * np.cos(4.0 * X * Y) - 0.2 * X)
    return classical_solvers.flow.FlowProblem(X[0], Y[:, 0], Kxx, 0.3 * np.sqrt(Kxx * Kyy) * np.sin(2.0 * X), Kyy, 200.0 + 20.0 * X[0])


def _solve(time_step_h: float = 1.0, **changes: Any) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, float]]:
    """Return evidence, states and seconds of the case at one evaluated step; ``changes`` replace the flow problem or the settings."""
    given = {"flow_problem": _flow_problem(), "settings": classical_solvers.drying.SETTINGS, **changes}
    times = np.arange(0.0, _HORIZON_H + 0.5 * time_step_h, time_step_h)
    return classical_cases.solve_case(
        _start(), given["flow_problem"], _FIXED, given["settings"], times=times, calls=round(_REFERENCE_H / time_step_h), rule=_RULE
    )


@pytest.mark.parametrize(("time_step_h", "solver_steps_h"), [(0.5, {"fast": 0.5, "accurate": 0.25}), (2.0, {"fast": 1.0, "accurate": 0.25})])
def test_d_is_the_drying_solver_on_the_flow_solvers_airflow_up_to_its_own_end(
    monkeypatch: pytest.MonkeyPatch, time_step_h: float, solver_steps_h: dict[str, float]
) -> None:
    """
    In both settings the states are those of a direct solve of airflow and drying, reported at the evaluated times.

    The reference ends at 4 h; D dries later, and its drying time is the first crossing on its own steps. On a clock of 2 s for the
    airflow and 3 s and 1 s for the two dryings, each setting's seconds are the airflow plus its own drying.
    """
    ticks = iter((0.0, 2.0, 10.0, 13.0, 20.0, 21.0))
    monkeypatch.setattr(classical_cases, "perf_counter", lambda: next(ticks))
    start = _start()
    evidence, states, seconds = _solve(time_step_h)
    assert seconds == {"fast": 5.0, "accurate": 3.0}
    p, u, v = classical_solvers.flow.solve_flow(_flow_problem())
    static = dict(zip(artifact.STATIC_ORDER, start.static.astype(np.float64), strict=True)) | {"u": u, "v": v, "p": p}
    problem = classical_solvers.drying.DryingProblem(
        x=static["x"][0],
        y=static["y"][:, 0],
        static={name: static[name] for name in ("u", "v", "p", "eps_bed", "rho_bu_dry")},
        scalars=dict(zip(artifact.SCALAR_ORDER, start.scalars.tolist(), strict=True)),
        T_amb=start.T_amb,
        schedule=start.schedule,
        fixed=_FIXED,
        initial=start.states[0].astype(np.float64),
    )
    for name, setting in classical_solvers.drying.SETTINGS.items():
        direct = classical_solvers.drying.solve_drying(
            problem, end_h=_HORIZON_H, step_h=solver_steps_h[name], output_h=time_step_h, stride=setting["stride"]
        )
        assert evidence[name]["reason"] is None
        np.testing.assert_array_equal(states[name], direct.states[1 : round(_REFERENCE_H / time_step_h) + 1])
        wet = rollout.wet_fraction_series(direct.states, static=start.static, scalars=start.scalars, target_wet_basis=_RULE["target_wet_basis"])
        crossing, _reached = domain.time_axis.first_crossing(direct.times_h, wet, _RULE["target_fraction_limit"])
        target = evidence[name]["target"]
        assert crossing is not None
        assert crossing > _REFERENCE_H
        assert (target["predicted_reached"], target["predicted_time_to_target"]) == (True, pytest.approx(crossing))
        assert target["predicted_course"]["time_hours"][-1] - time_step_h < crossing <= target["predicted_course"]["time_hours"][-1]


@pytest.mark.parametrize("failure", ["raised", "non_finite"])
def test_a_setting_that_fails_keeps_its_message_and_the_other_its_result_and_clock(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """A stride off the grid raises, non-finite states come back without a word: either way only the accurate setting has no result."""
    _evidence, undisturbed, _seconds = _solve()
    settings, solver = dict(classical_solvers.drying.SETTINGS), classical_solvers.drying.VolumeSolver
    if failure == "raised":
        settings["accurate"] = {"stride": 7, "step_h": 0.25}
    else:
        fine, coarse = solver.fine, (3, 3)  # the volumes of the fast setting
        monkeypatch.setattr(solver, "fine", lambda self, state: fine(self, state) * (1.0 if self.shape == coarse else np.nan))

    evidence, states, seconds = _solve(settings=settings)

    assert evidence["accurate"]["reason"].startswith("drying_solve_failed: ")
    assert evidence["accurate"]["target"] is None
    assert (evidence["fast"]["reason"], set(states), set(seconds)) == (None, {"fast"}, {"fast"})
    np.testing.assert_array_equal(states["fast"], undisturbed["fast"])


def test_a_singular_or_non_finite_airflow_fails_both_settings_and_a_backflow_is_refused_by_the_drying() -> None:
    """A NaN permeability has no factorization, a NaN inlet pressure a solution without a finite value; backflow is an airflow D cannot dry with."""
    problem = _flow_problem()
    for changed in ({"Kxx": np.full_like(problem.Kxx, np.nan)}, {"inlet_pressure": np.full_like(problem.x, np.nan)}):
        evidence, states, seconds = _solve(flow_problem=replace(problem, **changed))
        assert all(item["reason"].startswith("airflow_solve_failed: ") for item in evidence.values())
        assert (set(evidence), states, seconds) == ({"fast", "accurate"}, {}, {})

    evidence, states, seconds = _solve(flow_problem=replace(problem, inlet_pressure=200.0 - 400.0 * problem.x))
    refused = "drying_solve_failed: Backflow through the inlet or outlet is not covered by the drying solver."
    assert evidence == {name: {"reason": refused, "target": None} for name in ("fast", "accurate")}
    assert (states, seconds) == ({}, {})


def test_the_solves_run_in_one_process_with_one_thread_per_library_and_the_builds_settings_stay(monkeypatch: pytest.MonkeyPatch) -> None:
    """BLAS and OpenMP read their thread count from the environment when they load, so the process starts with 1 for each; ours stays as it is."""
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    monkeypatch.setenv(names[0], "3")
    monkeypatch.delenv(names[1], raising=False)
    monkeypatch.setenv(names[2], "2")
    before, threads = dict(os.environ), torch.get_num_threads()
    classical_cases.one_core_worker.cache_clear()
    worker = classical_cases.one_core_worker()
    try:
        assert [worker.submit(os.getenv, name).result() for name in names] == ["1", "1", "1"]
        assert worker.submit(torch.get_num_threads).result() == 1
        assert (dict(os.environ), torch.get_num_threads()) == (before, threads)
        assert classical_cases.one_core_worker() is worker  # one process for every case of a build
    finally:
        worker.shutdown()
        classical_cases.one_core_worker.cache_clear()
