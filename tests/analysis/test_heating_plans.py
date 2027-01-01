"""Protect the planning of heating while a bed dries: what a decision knows, what it chooses, and the path from two runs to COMSOL's verdict.

Responsibilities:
  - Check the order of the candidates, the draw of the deadlines, the admitted settings, the fixed rule per deadline and the verdict on hand values
  - Check that a bed without an admissible plan gets full heating, and that a course is dry and lost by the rules of the moisture score
  - Check that later weather changes no earlier decision and that both methods get the same new drafts within the ranges of the data
  - Check that a decision goes on from the driven state with its memory, and that leaving plans early changes no choice
  - Check that a bed driven in parts by the project's solver has the very course of one drive
  - Run plan, compare, export and judge on one synthetic Dataset

Design principles:
  - Network and solver dry by one law of the inlet air, so they agree only if batches, continuation, weather and inlet tables are right
  - The airflow of each side differs from COMSOL's, so a COMSOL airflow in the planning shows
  - Solver jobs run in this process, because a spawned one would not know the law

This module does NOT:
  - Judge networks, solver, energy, weather or replays, which their own tests protect
"""

from __future__ import annotations

import json
import math
from concurrent.futures import Executor, Future
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import test_run_scores
import torch
from test_run_scores import _completed, runs  # noqa: F401 -- pytest resolves the fixture by its name in this module
from torch import nn

from src import common, datasets, learning
from src.analysis import classical_solvers
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.evaluation import evaluation_heating_methods as methods
from src.analysis.evaluation import evaluation_heating_plans as plans
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.experiments.cli import cli_heating_plans
from src.generation import generation_replay as replay

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

_drying = classical_solvers.drying
_SOLVE = _drying.VolumeSolver.run
_LOSS, _COLD = 6e-5, 280.0  # loss of dry-basis moisture per hour and K of the inlet air above _COLD
_DAMP, _WARM = 0.0008, 300.0  # rise of the relative humidity per hour and K of the inlet air below _WARM
_LOST = 0.0  # share of its excess over the temperature outside the walls that the inlet air loses before it dries
_RESERVE = {"network": 0.1, "solver": 0.1}
_AIRFLOW = np.stack([np.full((16, 16), value, dtype=np.float32) for value in (0.0, 0.4, 20.0)])


def _forecast(end_h: float, energy: float = 1.0, *, admissible: bool = False) -> methods.Forecast:
    """Return a forecast by its values."""
    return methods.Forecast(end_h, energy, 0.5, admissible, np.array([30.0, 20.0, np.nan]))


def test_the_cheapest_admissible_plan_wins_and_no_other_is_ranked() -> None:
    """A plan left early or against a limit has no rank; at equal energy the running plan, which is the last candidate, wins."""
    good, dear, early = _forecast(90.0, 4.0, admissible=True), _forecast(80.0, 5.0, admissible=True), _forecast(70.0, 1.0)
    left = _forecast(math.nan, math.nan)
    assert plans.rank([left, early, dear, good, good], running=True) == [4, 3, 2]
    assert plans.rank([good, good], running=False) == [0, 1]


@pytest.mark.parametrize("role", ["id_test", "material_ood"])
def test_every_material_has_every_deadline_five_times(role: str) -> None:
    """A draw over all loads at once would balance the role and leave its materials uneven; the seeds give the same draw again."""
    materials = {f"{material}_{n}": material for material, number in (plans.CASES[role] or {}).items() for n in range(number)}
    deadlines = plans.draw_deadlines(materials, role)
    pairs = [(materials[case_id], hours) for case_id, hours in deadlines.items()]
    assert len(pairs) == 60
    assert {pairs.count((material, hours)) for material in set(materials.values()) for hours in plans.DEADLINES_H} == {5}
    assert deadlines == plans.draw_deadlines(materials, role)


@pytest.mark.parametrize(
    "changes",
    [{"interval_h": 0}, {"interval_h": 6}, {"interval_h": 172}, {"reserve": {"network": 0.1}}, {"reserve": {"network": 0.1, "solver": 1.0}}],
)
def test_settings_that_no_plan_can_follow_are_refused(changes: dict[str, Any]) -> None:
    """Any multiple of the network's step up to the horizon is an interval, and every method that plans needs its own reserve."""
    settings = plans.Settings(48, 5, {"network": 0.0, "solver": 0.2}, "so_far", 4.0)
    plans._require_settings(settings, plans.METHODS, None)
    with pytest.raises(ValueError, match=r"reserve in \[0, 1\)|whole multiple"):
        plans._require_settings(replace(settings, **changes), plans.METHODS, None)


def test_the_fixed_rule_breaks_at_most_one_limit_in_sixteen_feasible_cases() -> None:
    """Rule 1 is the cheapest but too late in two cases, rule 2 takes 0.6 of the constant plan and uses up the lag phase in one, which counts as 1."""

    def case(late: float, mould: float, *, earliest_h: float = 50.0) -> dict[str, Any]:
        rules = [[math.inf, 9.0, 0.0]] * len(plans.RULES)
        rules[1], rules[2], rules[plans.CONSTANT] = [late, 1.0, 0.0], [90.0, 6.0, mould], [60.0, 10.0, 0.0]
        return {"rules": rules, "earliest_h": earliest_h}

    cases = [case(100.0, 1.0), case(100.0, 0.5), *[case(90.0, 0.5)] * 14, *[case(100.0, 2.0, earliest_h=110.0)] * 3]
    chosen = {"rise_K": plans.RULES[2].rise_K, "humidity_above": plans.RULES[2].humidity_above}
    assert plans.choose_rule(cases, 96.0) == {**chosen, "violated": 1, "feasible": 16}
    # Of 15 feasible cases none may break a limit; the constant plan alone keeps them all.
    assert plans.choose_rule([cases[0], *cases[2:]], 96.0)["rise_K"] == 10.0
    # By 40 h no case is feasible, so none is judged, although every rule is late in all of them.
    assert plans.choose_rule(cases, 40.0) == {"rise_K": 10.0, "humidity_above": 0.0, "violated": 0, "feasible": 0}


@pytest.mark.parametrize(
    ("changed", "outcome", "violated"),
    [
        ([], "saves", 0),
        ([{"mould_share": 1.0}], "saves", 1),
        ([{"mould_share": 1.2}, {"time_h": 97.0}], "too many violations", 2),
        # Beside fifteen savings of 25 %, one of these puts the mean 1.96 and 2.02 standard errors above 0.
        ([{"energy_kwh": 16.8}], "unclear", 0),
        ([{"energy_kwh": 16.6}], "saves", 0),
    ],
)
def test_the_verdict_counts_mould_and_deadline_over_the_feasible_loads(changed: list[dict[str, float]], outcome: str, violated: int) -> None:
    """The fixed rule takes 8 kWh, the constant plan 10 and the solver 5; a broken limit costs 10, and the infeasible load counts nowhere."""
    own = [{"time_h": 90.0, "energy_kwh": 6.0, "mould_share": 0.5, **values} for values in (*changed, *[{}] * (16 - len(changed)))]
    energies = {"constant_10K": 10.0, "fixed": 8.0, "solver": 5.0}
    others = {role: {"time_h": 90.0, "energy_kwh": energy, "mould_share": 0.5} for role, energy in energies.items()}
    load = {"material": "lentil", "feasible": True}
    loads = [{**load, "deadline_h": 96.0 if n < 8 else 120.0, "methods": {"network": run, **others}} for n, run in enumerate(own)]
    lost = {"time_h": math.inf, "energy_kwh": 50.0, "mould_share": 3.0}
    loads.append({**load, "feasible": False, "deadline_h": 96.0, "methods": {"network": lost, **others}})
    verdict = plans.reach_verdict(loads, "id_test")
    assert (verdict["outcome"], verdict["violated"]["network"], verdict["feasible"]) == (outcome, violated, 16)
    assert plans.reach_verdict(loads, "material_ood") == {name: values for name, values in verdict.items() if name != "outcome"}
    saved = [1.0 - (10.0 if run["mould_share"] >= 1.0 or run["time_h"] > 96.0 else run["energy_kwh"]) / 8.0 for run in own]
    saving = verdict["savings"]["network_against_fixed"]
    assert (saving["all"]["mean"], saving["96"]["mean"]) == pytest.approx((np.mean(saved), np.mean(saved[:8])))
    assert saving["all"]["standard_error"] == pytest.approx(np.std(saved, ddof=1) / 4.0)
    assert verdict["share_of_solver"] == pytest.approx(8.0 * sum(saved) / (16 * 3.0))  # of the summed energies, 3 kWh per load for the solver
    with pytest.raises(ValueError, match="feasible load"):
        plans.reach_verdict(loads[-1:], "id_test")


class _Network(nn.Module):
    """Dry by the known law on the predicted pressure alone, the humidity between 0 and 1; a recurrent call dries more the more it remembers."""

    def __init__(self, names: tuple[str, ...]) -> None:
        super().__init__()
        self.pressure, *self.channels = (names.index(name) for name in ("p", "phi", "T_in_bc_step_mean", "T_amb", "rho_bu_dry", "dt"))

    def forward(self, value: torch.Tensor, *, init_hidden_states: list[torch.Tensor] | None = None, **_options: Any) -> Any:
        fields = value[:, 0] if value.ndim == 5 else value
        phi, inlet, ambient, rho, dt = (fields[:, channel : channel + 1] for channel in self.channels)
        air = inlet + _LOST * (ambient - inlet)
        remembered = torch.zeros_like(dt) if init_hidden_states is None else init_hidden_states[0]
        loss = torch.where(fields[:, self.pressure : self.pressure + 1] < 19.0, torch.inf, _LOSS * rho * (air - _COLD) * dt) * (
            1.0 + 0.005 * remembered
        )
        damp = (_DAMP * (_WARM - air) * dt).clamp(-phi, 1.0 - phi)
        increment = torch.cat((torch.zeros_like(dt), damp, -loss, -loss), dim=1)
        return (increment[:, None], [remembered + 1.0]) if value.ndim == 5 else increment


def _dry(solver: Any, state: np.ndarray, *, end_h: float, **_options: Any) -> Iterator[tuple[np.ndarray, None]]:
    """Dry by the known law in one step on the volumes of the solver, whose second field is the density of the vapour."""
    inlet = solver.problem.schedule.mean(np.array([0.0]), np.array([end_h]))[0, 0]
    air = inlet + _LOST * (solver.problem.T_amb - inlet)
    saturated = _drying._vapour(1.0, state[0], solver.fixed.M_v)
    damp = np.clip(_DAMP * (_WARM - air) * end_h * saturated, -state[1], saturated - state[1])
    loss = _LOSS * solver.rho_bu * (air - _COLD) * end_h
    yield state + np.stack((np.zeros_like(damp), damp, -loss, -loss)), None


class _Inline(Executor):
    """Run every job at once in this process."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        done: Future[Any] = Future()
        done.set_result(fn(*args, **kwargs))
        return done


@dataclass
class _World:
    """The runs, the network's context and one case with both methods on the same airflow."""

    context: Any
    case: methods.HeatingCase

    def method(self, name: str, case: methods.HeatingCase | None = None) -> Any:
        own = case or self.case
        if name == "solver":
            return methods.SolverMethod(_Inline(), [own], setting="fast")
        context = replace(self.context, model_kind="rno") if name == "recurrent" else self.context
        return methods.NetworkMethod(context, [own], {own.case_id: _AIRFLOW}, step_h=1.0)


@pytest.fixture
def world(runs: dict[str, Any], transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> _World:  # noqa: F811
    monkeypatch.setattr(test_run_scores, "_STRIDE", 1)
    # The fixture's one validation case is taken as the half that chooses settings and rules, which chose no network.
    monkeypatch.setattr(datasets.contracts.partition, "validation_halves", lambda partition, **_cases: ((), tuple(partition["validation"])))
    drying = runs["drying"] = _completed(transient_package, "transient_drying", transient_package["train_dataset"], "drying")
    runs["flow"] = {**drying, "config": {**drying["config"], "task": "steady_flow"}, "scientific_run_name": "flow"}
    real = learning.inference.transient.build_transient_inference_context(completed=drying, device=torch.device("cpu"))
    context = replace(real, model=_Network(real.tensorizer.spec.model_channel_names))
    monkeypatch.setattr(learning.inference.transient, "build_transient_inference_context", lambda **_options: context)
    for name, step_h in (("fast", 1.0), ("accurate", 0.25)):
        monkeypatch.setitem(_drying.SETTINGS, name, {"stride": 5, "step_h": step_h})
    monkeypatch.setattr(_drying.VolumeSolver, "run", _dry)
    open_cases = plans._open_cases

    def open_evenly_moist(*arguments: Any) -> list[methods.HeatingCase]:
        """Give every cell the same moisture, so the coarse volumes of the solver have the wet end of the full grid."""
        cases = open_cases(*arguments)
        for case in cases:
            case.start.states[0, 2:] = 0.22 * case.start.static[methods.STATIC_ORDER.index("rho_bu_dry")]
        return cases

    monkeypatch.setattr(plans, "_open_cases", open_evenly_moist)
    # A case name ends with the digest of its content, which every change of Generation and another processor changes: these draws leave it out.
    derive = plans.seeding.derive_seed
    monkeypatch.setattr(plans.seeding, "derive_seed", lambda seed, *names: derive(seed, *(name.rpartition("__")[0] or name for name in names)))
    plan = plans.evaluated_role(drying, drying["run_dir"], "id_test", None)[0]
    storage_root = common.paths.get_storage_root().resolve()
    sources = artifact_plan.generation_case_sources(plan, task="transient_drying", storage_root=storage_root)
    case = plans._open_cases(plan, sources, list(sources), (16, 16), storage_root)[0]
    return _World(context, replace(case, start=methods.with_airflow(case.start, _AIRFLOW)))


@pytest.mark.parametrize("name", ["network", "solver"])
def test_later_weather_changes_no_earlier_decision(world: _World, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Warmer and damper air from hour 25 on, with the wall temperature of the data, leaves the decisions at 0 and 24 h and shows at 48 h."""
    monkeypatch.setitem(globals(), "_LOST", 0.05)  # so that a method on the wall temperature of the data dries differently
    settings = plans.Settings(24, 4, _RESERVE, "so_far", 1.0)
    later = methods.HOURS > 24.0
    inlet = world.case.inlet
    air = {"outside_temperature": inlet.outside_temperature + 4.0 * later, "humidity_ratio": inlet.humidity_ratio * (1.0 + 0.1 * later)}
    changed = replace(world.case, inlet=replace(inlet, **air), start=replace(world.case.start, T_amb=world.case.start.T_amb + 3.0))
    found = [plans.plan_load(world.method(name, case), case, 168.0, settings)[1] for case in (world.case, changed)]
    first, second = ([decision.record(168.0) for decision in decisions] for decisions in found)
    assert first[:2] == second[:2]
    assert first[2]["energy_kwh"] != second[2]["energy_kwh"]
    for own, other in zip(found[0][:2], found[1][:2], strict=True):
        np.testing.assert_equal(
            (own.weather.temperature, own.weather.ambient, own.rises), (other.weather.temperature, other.weather.ambient, other.rises)
        )


def test_both_methods_plan_alike_from_fresh_drafts_within_the_ranges_of_the_data(world: _World) -> None:
    """On one airflow the common law gives both methods the same plan; every decision has new drafts after the driven hours."""
    settings = plans.Settings(24, 6, _RESERVE, "so_far", 1.0)
    (rise, own, end), (other_rise, other, other_end) = (
        plans.plan_load(world.method(name), world.case, 120.0, settings) for name in ("network", "solver")
    )
    np.testing.assert_array_equal(rise, other_rise)
    assert end.end_h == pytest.approx(other_end.end_h, abs=1e-2)
    assert len(own) == len(other) > 2
    for hour, decision, twin in zip(range(0, 168, 24), own, other, strict=False):
        assert decision.hour == hour
        np.testing.assert_array_equal(decision.rises, twin.rises)
        assert len(decision.rises) == 6 + (hour > 0)
        if hour:
            np.testing.assert_array_equal(decision.rises[:, : hour + 1], np.broadcast_to(rise[: hour + 1], (7, hour + 1)))
            assert not np.array_equal(decision.rises[0, hour + 1 :], own[0].rises[0, hour + 1 :])
    registry, drafts = world.case.inlet.parameter_registry, plans.draw_plans(world.case, 0, 300)
    bounds = {name: [registry[f"heater.{name}"][side] for side in ("lower", "upper")] for name in ("rise_mean", "rise_std")}
    assert (drafts.min(), bounds["rise_mean"][0] < drafts.mean() < bounds["rise_mean"][1] + bounds["rise_std"][1]) == (0.0, True)
    assert drafts.max() < bounds["rise_mean"][1] + 6.0 * bounds["rise_std"][1]


def test_without_an_admissible_plan_the_bed_gets_full_heating_up_to_the_next_decision(world: _World) -> None:
    """
    At hour 0 a draft that ends early breaks a limit, at hour 24 the second draft wins, and at hour 48 the method has lost its course.

    The method keeps the reserve of its own name.
    """
    case, latest, full = world.case, [], plans.full_heating(world.case)
    progress = world.method("network").beds[case.case_id].start.progress
    found = iter([[_forecast(50.0), _forecast(90.0)], [_forecast(120.0)], [_forecast(50.0), _forecast(90.0, 2.0, admissible=True), _forecast(90.0)]])

    def foresee(*_arguments: Any, latest_h: float) -> list[methods.Forecast]:
        latest.append(latest_h)
        return next(found)

    def drive(*_arguments: Any, stop_h: float) -> methods.CourseState:
        return methods.CourseState(0, None, None, replace(progress, wet=progress.wet * (math.inf if stop_h == 48 else 1.0)))

    method: Any = SimpleNamespace(name="solver", beds={case.case_id: SimpleNamespace(start=None)}, foresee=foresee, drive=drive)
    settings = plans.Settings(24, 2, {"network": 0.5, "solver": 0.25}, "so_far", 1.0)
    rise, decisions, _state = plans.plan_load(method, case, 120.0, settings)
    assert full[0] == case.inlet.parameter_registry["heater.rise_mean"]["upper"]
    np.testing.assert_array_equal(rise, np.concatenate((full[:25], plans.draw_plans(case, 24, 2)[1][25:49], full[49:])))
    np.testing.assert_array_equal(decisions[0].rise, full)
    assert [(decision.order, decision.record(120.0)["end_h"]) for decision in decisions] == [([], 120.0), ([1], 90.0)]
    assert latest == [90.0, 90.0, 96.0]


def test_a_course_with_a_value_outside_the_bounds_of_the_score_is_lost(world: _World, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cell without water dries below zero: in a corner, which the score leaves out, the plans stay admissible, elsewhere none does."""
    monkeypatch.setitem(globals(), "_DAMP", 0.0)  # so that no plan moulds
    case, rises = world.case, plans.draw_plans(world.case, 0, 3)

    def foreseen() -> tuple[list[tuple[bool, bool]], methods.CourseState]:
        method = world.method("network")
        known = case.case_id, method.beds[case.case_id].start, case.truth
        forecasts = method.foresee(*known, rises, latest_h=168.0)
        return [(own.admissible, math.isfinite(own.end_h)) for own in forecasts], method.drive(*known, rises[0], stop_h=168.0)

    case.start.states[0, 2:, 0, 0] = 0.0
    forecasts, state = foreseen()
    assert (forecasts, state.lost) == ([(True, True)] * 3, False)
    case.start.states[0, 2:, 7, 7] = 0.0
    forecasts, state = foreseen()
    assert (forecasts, state.lost, state.end_h, state.mould_share) == ([(False, False)] * 3, True, math.inf, math.inf)


def test_a_bed_gets_dry_at_the_hour_the_score_reads_from_the_same_states(world: _World) -> None:
    """Over a step of 8 h an end between two wet ends lies hours off the crossing of the mass fraction."""
    case, bed = world.case, world.method("network").beds[world.case.case_id].bed
    target, rho = case.target_wet_basis / (1.0 - case.target_wet_basis), case.start.static[methods.STATIC_ORDER.index("rho_bu_dry")]
    moisture = target * np.random.default_rng(3).uniform(1.05, 1.5, rho.shape)
    states = np.stack([case.start.states[0]] * 2)
    states[:, 2:] = (rho * np.stack((moisture, moisture - 0.9 * target)))[:, None]
    known = {"static": case.start.static, "scalars": case.start.scalars, "target_wet_basis": case.target_wet_basis}
    evidence = rollout.predicted_target_evidence(states, np.array([0.0, 8.0]), **known, target_fraction_limit=case.limit)
    first, second = torch.from_numpy(states).flatten(2).split(1)
    begun = methods._Progress.begin(first, bed)
    progress, ends = begun.after(8.0, second, bed)
    assert float(ends) == pytest.approx(evidence["predicted_time_to_target"], abs=1e-6)
    between = 8.0 * float((begun.wet - 100.0 * case.target_wet_basis) / (begun.wet - progress.wet))
    assert abs(float(ends) - between) > 2.0


@pytest.mark.parametrize("name", ["network", "recurrent", "solver"])
def test_a_decision_goes_on_from_the_driven_state_with_its_memory(world: _World, name: str) -> None:
    """A plan foreseen at hour 48 of its own drive has the course it had from the start on, and a bed that is dry stays as it is."""
    world.case.start.states[0, 1, 7, 7] = 0.75  # the dampest cell is none of the nodes kept for the viewer
    method, case = world.method(name), world.case
    rise, start = plans.draw_plans(case, 0, 1), method.beds[case.case_id].start
    (whole,) = method.foresee(case.case_id, start, case.truth, rise, latest_h=168.0)
    state = start
    for hour in (24, 48):
        state = method.drive(case.case_id, state, case.truth, rise[0], stop_h=hour)
    (rest,) = method.foresee(case.case_id, state, case.truth, rise, latest_h=168.0)
    assert whole.end_h > 48.0
    assert (rest.end_h, rest.energy_kwh, rest.mould_share) == pytest.approx((whole.end_h, whole.energy_kwh, whole.mould_share))
    np.testing.assert_allclose(rest.wet_end[48:], whole.wet_end[48:])
    assert np.isnan(rest.wet_end[:48]).all()
    for _ in range(2):
        state = method.drive(case.case_id, state, case.truth, rise[0], stop_h=168.0)
        assert (state.end_h, state.mould_share) == pytest.approx((whole.end_h, whole.mould_share))
    if name != "solver":  # its planned course keeps no states
        assert state.kept[-1]["mould_max"] == state.mould_share > state.kept[-1]["mould"].max()


@pytest.mark.parametrize("name", ["network", "recurrent", "solver"])
def test_leaving_plans_early_changes_no_choice(world: _World, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Late, mouldy and dear plans are left, also inside a batch; the choice is that among all plans, each followed alone."""
    monkeypatch.setitem(globals(), "_DAMP", 0.0016)  # so that some plans mould although they are in time
    rises, case, method = plans.draw_plans(world.case, 0, 24), world.case, world.method(name)
    full = world.method("solver").full_forecasts(case.case_id, case.truth, rises)
    latest = float(np.median([own.end_h for own in full]))
    assert any(own.end_h <= latest and own.mould_share > 1.0 for own in full)
    start = method.beds[case.case_id].start
    alone = [method.foresee(case.case_id, start, case.truth, rise[None], latest_h=latest)[0] for rise in rises]
    found = method.foresee(case.case_id, start, case.truth, rises, latest_h=latest)
    best = plans.rank(found, running=True)[0]
    assert best == plans.rank(alone, running=True)[0]
    assert (found[best].end_h, found[best].energy_kwh) == pytest.approx((alone[best].end_h, alone[best].energy_kwh))
    assert sum(math.isnan(own.end_h) for own in found) > 4


@pytest.mark.parametrize("name", ["network", "solver"])
def test_a_plan_that_ends_with_the_lag_phase_just_used_up_is_not_admissible(world: _World, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """The bed starts with a share of 1, to which its dry air adds nothing up to the end."""
    monkeypatch.setitem(globals(), "_DAMP", 0.0)
    method, case = world.method(name), world.case
    start = method.beds[case.case_id].start
    spent = replace(start, progress=replace(start.progress, used=torch.ones_like(start.progress.used)))
    found = method.foresee(case.case_id, spent, case.truth, plans.draw_plans(case, 0, 4), latest_h=168.0)
    assert [(own.end_h < 168.0, own.mould_share, own.admissible) for own in found] == [(True, 1.0, False)] * 4


@pytest.mark.parametrize("setting", ["fast", "accurate"])
def test_drives_in_parts_give_the_very_course_of_one_drive_of_the_solver(world: _World, monkeypatch: pytest.MonkeyPatch, setting: str) -> None:
    """Resumed twice under a moving inlet table, the project's own solver has every bit of one drive, and that is its run over 12 h."""
    monkeypatch.setattr(_drying.VolumeSolver, "run", _SOLVE)
    case, rise = world.case, plans.draw_plans(world.case, 0, 1)[0]
    method = methods.SolverMethod(_Inline(), [case], setting=setting)
    own = method.beds[case.case_id]
    parts, whole = own.start, method.drive(case.case_id, own.start, case.truth, rise, stop_h=12.0)
    for hour in (5.0, 9.0, 12.0):
        parts = method.drive(case.case_id, parts, case.truth, rise, stop_h=hour)
    assert parts.position == whole.position == 12
    np.testing.assert_array_equal(parts.fields, whole.fields)
    own.solver.problem = replace(own.solver.problem, schedule=own.heating.under(case.truth, rise), T_amb=case.truth.ambient)
    *_, (uninterrupted, _flows) = own.solver.run(own.start.fields, end_h=12.0, step_h=own.step_h)
    np.testing.assert_allclose(whole.fields, uninterrupted, rtol=1e-5)  # the run keeps its factors over the hours, so up to its tolerance


@pytest.mark.usefixtures("world")
def test_two_runs_give_plans_replays_and_a_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """
    The networks' plan is solved once more by COMSOL and holds; the fixed rule moulds there and so costs the constant plan.

    Both networks predict on the grid that the call names, which with the reserves is part of the plan file and its identity.
    """
    strides, build = [], learning.inference.transient.build_transient_inference_context
    monkeypatch.setattr(learning.inference.context, "load_steady_model", lambda **options: strides.append(options["stride"]))
    monkeypatch.setattr(
        learning.inference.transient, "build_transient_inference_context", lambda **options: (strides.append(options["stride"]), build(**options))[1]
    )
    airflow = SimpleNamespace(prediction=torch.from_numpy(_AIRFLOW))
    monkeypatch.setattr(learning.inference.airflow, "predict_admitted_airflow", lambda _steady, _case: airflow)
    monkeypatch.setattr(plans, "admit_airflow_cases", lambda _steady, case_ids, **_options: dict.fromkeys(case_ids))
    monkeypatch.setattr(plans, "solver_processes", lambda: nullcontext((_Inline(), 1)))
    monkeypatch.setattr(plans, "FEASIBILITY_DRAFTS", 2)
    arguments = ["plan", str(tmp_path / "drying"), str(tmp_path / "flow"), "--role", "id_test", "--device", "cpu", "--drafts", "5"]
    arguments += ["--stride", "5", "--flow-stride", "3", "--reserve", "network=0.1", "solver=0.05", "--cases"]
    assert (cli_heating_plans.main([*arguments, "lentil=2"]), "only 1 of the 2 lentil" in capsys.readouterr().err) == (1, True)
    assert cli_heating_plans.main([*arguments, "lentil=1"]) == 0, capsys.readouterr().err
    (path,) = (tmp_path / "drying/analysis/heating-plans").glob("plans-*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    (load,) = record["loads"]
    assert set(record["identity"]["cases"]) == {"confirmation", "id_test"}
    assert (load["feasible"], load["deadline_h"] in plans.DEADLINES_H, record["settings"]["interval_h"]) == (True, True, 24)
    chosen = {name: record["identity"]["settings"][name] for name in ("stride", "flow_stride", "reserve")}
    assert (strides, chosen) == ([3, 5], {"stride": 5, "flow_stride": 3, "reserve": {"network": 0.1, "solver": 0.05}})
    with np.load(path.with_suffix("") / f"{load['case_id']}.npz") as course:
        arrays = dict(course)
    for name in plans.METHODS:
        own, decisions = load["methods"][name], load["methods"][name]["decisions"]
        assert own["predicted"]["time_h"] == pytest.approx(own["solver"]["time_h"], abs=0.05)
        ends, admissible, inlets, chosen = (arrays[f"{name}__{key}"] for key in ("draft_end", "draft_admissible", "draft_inlet_T", "chosen_inlet_T"))
        assert (ends.shape, np.isnan(ends[0, -1]), inlets.shape) == ((len(decisions), 6), True, (len(decisions), 20, 169))
        # The running plan is a candidate, but only the admissible new drafts are shown.
        assert admissible[1:, -1].any()
        assert np.isfinite(inlets).all(axis=2).sum(axis=1).tolist() == admissible[:, :-1].sum(axis=1).tolist()
        np.testing.assert_array_equal(inlets[0, 0], chosen[0])
        for row, decision in enumerate(decisions):  # the driven hours of a plan have the driven inlet air, start-up ramp included
            np.testing.assert_array_equal(chosen[row, : decision["hour"] + 1], arrays[f"{name}__inlet_T"][: decision["hour"] + 1])
    for name in plans.ROLES:
        times, result = arrays[f"{name}__times"], load["methods"][name]["predicted" if name == "network" else "solver"]
        assert times[-2] < result["time_h"] <= times[-1]
        assert arrays[f"{name}__mould"].shape == arrays[f"{name}__T"].shape == (times.size, 4, 4)
        # The energy stops with the drying, before the last state.
        assert arrays[f"{name}__energy"][[0, -1]] == pytest.approx([0.0, result["energy_kwh"]])
        assert arrays[f"{name}__mould_max"][-1] == pytest.approx(result["mould_share"])

    monkeypatch.setattr(plans, "_open_cases", lambda *_arguments: pytest.fail("planned again"))
    assert cli_heating_plans.main([*arguments, "lentil=1"]) == 0
    capsys.readouterr()
    assert cli_heating_plans.main(["compare", str(tmp_path / "drying"), "--role", "id_test"]) == 0
    assert capsys.readouterr().out.count("\n") == 3

    replays = tmp_path / "heating.yaml"
    assert cli_heating_plans.main(["export", str(path), str(replays)]) == 0
    assert cli_heating_plans.main(["export", str(path), str(replays)]) == 1
    assert "never replaced" in capsys.readouterr().err
    assert cli_heating_plans.main(["judge", str(path), str(replays)]) == 1
    assert "without a result" in capsys.readouterr().err
    exported = replay.load_replay_plan(replays).runs
    series = {name: own["rise_K"] for name, own in load["methods"].items()}
    assert len(exported) == len({tuple(rises) for rises in series.values()})
    hours, shape = np.array([0.0, 20.0, 40.0]), (3, 16, 16)
    for run in exported:
        moulds = run.settings["heating"]["rise_K"] == series["fixed"]
        states = {"T": np.full(shape, 303.0), "phi": np.full(shape, 1.0 if moulds else 0.5), "times_h": hours}
        flow = {name: np.full((16, 16), value) for name, value in (("u", 0.1), ("v", 0.2), ("p", 10.0))}
        end = {"target_reached": True, "drying_time_h": 40.0, "simulated_end_h": 40.0, "variant": run.settings}
        directory = common.paths.resolve_generation_replay_directory("heating") / run.label
        directory.parent.mkdir(parents=True, exist_ok=True)
        replay._publish(directory, {**states, **flow}, {"parent": {"source": record["source"]}, **end})
    assert cli_heating_plans.main(["judge", str(path), str(replays)]) == 0, capsys.readouterr().err
    verdict = json.loads(path.with_name(f"{path.stem}__verdict.json").read_text(encoding="utf-8"))
    (judged,) = verdict["loads"]
    assert (verdict["violated"]["network"], verdict["violated"]["fixed"], judged["methods"]["fixed"]["meets_limits"]) == (0, 1, False)
    ratio = judged["methods"]["network"]["energy_kwh"] / judged["methods"]["constant_10K"]["energy_kwh"]
    assert verdict["savings"]["network_against_fixed"]["all"]["mean"] == pytest.approx(1.0 - ratio)
