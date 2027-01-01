"""Protect the rollout variants of a finished transient network: step schedules, memory lengths and their table rows.

Responsibilities:
  - Check that the plain 1 h variant, also when its schedule cuts the rollout in two, repeats the canonical full rollout bit for bit
  - Check that a coarse schedule with a fine end visits the right times with the inlet of each step and carries the hidden state
  - Check that an erased memory equals a fresh start from the same state
  - Check the errors on the common full hours, the drying time, the validity and the step-doubling difference against hand values
  - Check that a non-finite variant stops, keeps its row and leaves the errors of the other variants alone, and that a non-finite
    branch ends the step doubling
  - Check the plan of a variant on a case clock and the refusals of malformed or unfit schedules, untrained steps and a memory
    length of a network without memory
  - Check that a variant slower than its case dries as on a longer case, also in steps that only follow the case, names a target it
    never reaches or a non-finite end, keeps a drying time it had before that end, hands the network the chain's external airflow and
    never steps past the schedule or the network's horizon
  - Check that a continued call takes the inlet of its own interval, and that a bed that reached the target on the reference is not
    continued
  - Check that the moisture error of the wettest grain is that of the run score, also of a coarse step that is dry before COMSOL's last
    hour, of a lost course, of a case shorter than the step and of an erased memory
  - Check that the batch of the run score gives each case the row it has alone, also halved for a small card
  - Check the count of invalid states, those of windows that never start included
  - Check the medians with their numbers of cases, the case counts and the pooled share of invalid states the command prints

Design principles:
  - The synthetic network answers with a known increment per step, so every expected state follows by hand

This module does NOT:
  - Read a saved run or write the rows, which the transient training lifecycle test protects
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from support.scaling import STORED_SCALARS, spatial_view, tensorizer_spec, transient_scaling
from torch import nn

from src import datasets, domain
from src.analysis.evaluation import evaluation_rollout_variants as variants
from src.analysis.evaluation import evaluation_score_runs as score_runs
from src.analysis.evaluation import evaluation_scores as scores
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.experiments.cli import cli_rollout_variants
from src.learning.inference import learning_inference_transient as inference
from src.learning.transient.learning_transient_tensorizer import STEP_CHANNEL, TransientTensorizer

_INTERVAL_H = 0.5
_EXTENT_H = 7.5
_HORIZON_H = 24.0
_SHAPE = (5, 5)  # the corner blocks of the physical bounds leave a cross of cells
_STATE_SCALE = 2.0
_START = (300.0, 0.5, 60.0, 60.0)
_RATES = (0.5, 0.0, -2.0, -2.0)  # scaled increment per hour of T, phi, w_surf, w_int before the step's own curvature


class _DryingModel(nn.Module):
    """
    Answer ``(rate - relax * state) * dt * (1 + 0.1 dt)``, a recurrent call times ``1 + 0.1 * hidden``; from ``blow_up_at`` calls on infinity.

    ``state`` is the scaled input state; the hidden state counts the calls it was carried through.
    """

    def __init__(self, step_channel: int, *, relax: float = 0.0, blow_up_at: int | None = None) -> None:
        super().__init__()
        self.step_channel = step_channel
        self.relax = relax
        self.blow_up_at = blow_up_at
        self.calls = 0

    def forward(self, value: torch.Tensor, *, init_hidden_states: list[torch.Tensor] | None = None, **_options: Any) -> Any:
        self.calls += 1
        recurrent = value.ndim == 5
        fields = value[:, 0] if recurrent else value
        dt = fields[:, self.step_channel : self.step_channel + 1]
        delta = (torch.tensor(_RATES).view(1, 4, 1, 1) - self.relax * fields[:, :4]) * dt * (1.0 + 0.1 * dt)
        if self.blow_up_at is not None and self.calls >= self.blow_up_at:
            delta = delta * torch.inf
        if not recurrent:
            return delta
        hidden = torch.zeros_like(dt) if init_hidden_states is None else init_hidden_states[0]
        return (delta * (1.0 + 0.1 * hidden)).unsqueeze(1), [hidden + 1.0]


def _context(
    model_kind: str = "rno",
    *,
    trained: tuple[float, ...] = (1.0, 2.0, 4.0),
    relax: float = 0.0,
    blow_up_at: int | None = None,
    horizon: float = _HORIZON_H,
) -> inference.TransientInferenceContext:
    """Return an inference context of the synthetic network trained at 1, 2 and 4 h, or without 2 h, where no step is doubled."""
    spec = tensorizer_spec()
    scaling = transient_scaling(spatial_view(_SHAPE), state_std=_STATE_SCALE, horizon=horizon)
    return inference.TransientInferenceContext(
        model=_DryingModel(spec.model_channel_names.index(STEP_CHANNEL), relax=relax, blow_up_at=blow_up_at),
        tensorizer=TransientTensorizer(spec, scaling),
        scaling=scaling,
        device=torch.device("cpu"),
        model_kind=model_kind,  # type: ignore[arg-type]
        precision="float32",
        trained_steps_h=trained,
    )


def _stored(
    *, water: float = _START[2], drift: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0), extent_h: float = _EXTENT_H, interval_h: float = _INTERVAL_H
) -> datasets.contracts.transient.StoredTransientCase:
    """Return one stored case whose reference moves by ``drift`` per hour and whose inlet, planned to 24 h, bends every hour."""
    times = np.arange(round(extent_h / interval_h) + 1, dtype=np.float64) * interval_h
    states = np.asarray((*_START[:2], water, water)) + times[:, None] * np.asarray(drift)
    knots = np.arange(_HORIZON_H + 1.0)
    return datasets.contracts.transient.StoredTransientCase(
        package_case_id="case",
        states=np.broadcast_to(states[:, :, None, None], (*states.shape, *_SHAPE)).astype(np.float32),
        state_time=times,
        stored_interval_h=interval_h,
        static=np.full((7, *_SHAPE), 100.0, dtype=np.float32),
        scalars=np.asarray(STORED_SCALARS, dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(knots, np.column_stack((300.0 + knots**2, 0.01 + 0.001 * knots**2))),
        exact_stop_time=None,
        exact_stop_state=None,
    )


def _plan(
    text: str, hours: float = _EXTENT_H, *, model_kind: str = "rno"
) -> tuple[tuple[variants.RolloutWindow, ...], tuple[variants.RolloutWindow, ...]]:
    """Return the plan of a variant, on a half-hour case of ``hours`` and after it to 24 h, for a run trained at 1, 2, 3 and 4 h."""
    completed = {"config": {"data": {"time_steps_h": [1.0, 2.0, 3.0, 4.0]}, "model": {"kind": model_kind}}}
    return variants.plan_variant(completed, text, domain.time_axis.RegularClock(_INTERVAL_H, round(hours / _INTERVAL_H) + 1), _HORIZON_H)


def _roll(context: inference.TransientInferenceContext, text: str) -> rollout.FullAutonomousRollout:
    windows, _beyond = _plan(text)
    return variants.rollout_variant(variants.prepare_steps(context, _stored(), {window.step_h for window in windows}), windows)


def _conditions(stored: datasets.contracts.transient.StoredTransientCase) -> domain.drying_measures.CaseConditions:
    """Return the stored inlet over source air of 290 K, 0.1 m³/s at 100 Pa, which a fan moves with 0.025 kW, and the bed of the case."""
    T_in, omega_in = stored.schedule.values.T
    return domain.drying_measures.CaseConditions(
        hours=stored.schedule.times_h,
        T_in=T_in,
        omega_in=omega_in,
        T_source=np.full(T_in.size, 290.0),
        volume_flow=0.1,
        gauge_pressure=100.0,
        p_ref=101325.0,
        rho_bu_dry=stored.static[-1].astype(np.float64),
        cell_weights=np.ones(_SHAPE),
        f_surf=float(stored.scalars[2]),
    )


def _rows(context: inference.TransientInferenceContext, *texts: str, **reference: Any) -> list[dict[str, Any]]:
    """Return the table rows of the synthetic case, whose reference reaches 30 % wet basis on half of its dry mass at 3 h."""
    completion = {"target_wet_fraction_limit": 0.5, "target_moisture_wb": 0.3, "time_to_target_hours": 3.0}
    stored = _stored(**reference)
    plans = {text: _plan(text, stored.clock.extent_h) for text in texts}
    return list(variants.case_rows(context, stored, plans, completion, _conditions(stored)))


@pytest.mark.parametrize("text", ["1", "1:3,1"])
def test_the_plain_hourly_variant_repeats_the_canonical_rollout_bit_for_bit(text: str) -> None:
    """One window, and two windows joined at 3 h with the carried hidden state, give the canonical states, increments and calls."""
    context = _context()
    canonical = rollout.rollout_full_autonomous(context, variants.prepare_steps(context, _stored(), (1.0,))[1.0])
    result = _roll(context, text)
    np.testing.assert_array_equal(result.predicted, canonical.predicted)
    np.testing.assert_array_equal(result.scaled_deltas, canonical.scaled_deltas)
    np.testing.assert_array_equal(result.decoded_deltas, canonical.decoded_deltas)
    np.testing.assert_array_equal(result.prediction_available, canonical.prediction_available)
    assert result.timing.model_calls == canonical.timing.model_calls == 7


def _seen_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[float, float, np.ndarray]]:
    """Return a list that records the start, the step and the boundary row of every later network call."""
    seen: list[tuple[float, float, np.ndarray]] = []
    assemble = TransientTensorizer.assemble_step

    def spy(self: TransientTensorizer, state: Any, static: Any, boundary: torch.Tensor, scalars: Any, t_n: torch.Tensor, dt: torch.Tensor) -> Any:
        seen.append((float(t_n), float(dt), boundary[0].numpy().copy()))
        return assemble(self, state, static, boundary, scalars, t_n, dt)

    monkeypatch.setattr(TransientTensorizer, "assemble_step", spy)
    return seen


def _assert_own_inlet(stored: datasets.contracts.transient.StoredTransientCase, seen: list[tuple[float, float, np.ndarray]]) -> None:
    """Require at every recorded call the row the stored schedule gives for the interval of that call."""
    for start, step, boundary in seen:
        expected = datasets.contracts.transient.boundary_rows(stored.schedule, start, start + step, T_amb=stored.T_amb)
        np.testing.assert_array_equal(boundary, expected.astype(np.float32))


def test_a_coarse_schedule_with_a_fine_end_visits_each_time_with_the_inlet_of_its_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """4 h steps ending in 1 h steps call the network at 0, 4, 5 and 6 h, each with its own interval's boundary row and all calls remembered."""
    seen = _seen_calls(monkeypatch)
    result = _roll(_context(), "4,end=1")
    assert [(start, step) for start, step, _boundary in seen] == [(0.0, 4.0), (4.0, 1.0), (5.0, 1.0), (6.0, 1.0)]
    _assert_own_inlet(_stored(), seen)
    temperature = np.cumsum([_STATE_SCALE * _RATES[0] * step * (1.0 + 0.1 * step) * (1.0 + 0.1 * calls) for calls, (_, step, _) in enumerate(seen)])
    np.testing.assert_allclose(result.predicted[1:, 0, 0, 0], _START[0] + temperature, rtol=1e-6)


def test_an_erased_memory_equals_a_fresh_start_from_the_same_state() -> None:
    """A memory of 2 h predicts every two hours what a request without a hidden state predicts from the state reached there."""
    context = _context()
    result = _roll(context, "1,memory=2")
    request = variants.prepare_steps(context, _stored(), (1.0,))[1.0].request
    for origin in range(0, 7, 2):
        length = min(2, 7 - origin)
        window = inference.window_transient_prepared_request(
            request, origin=origin, length=length, state=torch.from_numpy(result.predicted[origin : origin + 1].copy())
        )
        fresh = inference.rollout_prepared_transient_autonomous_diagnostic(context, window)
        np.testing.assert_array_equal(result.predicted[origin + 1 : origin + length + 1], fresh.states.numpy()[0])
    assert not np.array_equal(result.predicted, _roll(context, "1").predicted)


def test_rows_compare_every_variant_on_the_common_full_hours_with_its_own_drying_time() -> None:
    """
    The plain 4 h variant leaves 4 h as the only common hour; errors, drying times and the step-doubling difference follow by hand.

    The grain is dry below 42.9 kg/m³ water: with 1 h steps (-4.4 per step) at 4 h, with 4 h steps (-22.4 per step) after one step. So the
    whole bed holds 29.2 and 24.4 kg/m³ at 7 h, COMSOL's last full hour, with 1 h steps from the start and from 4 h on, and the 4 h variant
    37.6 and 15.2 kg/m³ around it: 22.60, 19.61 and 16.73 % against the 37.5 % of the reference at 60 kg/m³.
    """
    hourly, coarse, fine_end = _rows(_context("fno"), "1", "4", "4,end=1")
    assert [row["variant"] for row in (hourly, coarse, fine_end)] == ["1", "4", "4,end=1"]
    assert [row["common_hours"] for row in (hourly, coarse, fine_end)] == [1, 1, 1]
    assert [row["model_calls"] for row in (hourly, coarse, fine_end)] == [7, 1, 4]
    assert hourly["normalized_rmse_w_surf"] == pytest.approx(4 * 2.0 * 1.1, rel=1e-5)
    assert coarse["normalized_rmse_w_surf"] == fine_end["normalized_rmse_w_surf"] == pytest.approx(4 * 2.0 * 1.4, rel=1e-5)
    assert hourly["normalized_rmse_phi"] == 0.0
    assert [row["moisture_error_signed_final"] for row in (hourly, coarse, fine_end)] == pytest.approx([-14.8994, -20.7728, -17.8859], rel=1e-4)
    assert [(row["invalid_state_count"], row["expected_state_count"]) for row in (hourly, coarse, fine_end)] == [(0, 7), (0, 1), (0, 4)]
    assert (hourly["drying_time_h"], coarse["drying_time_h"]) == pytest.approx((3.5, 2.0))
    assert (hourly["drying_time_error_h"], coarse["drying_time_error_h"]) == pytest.approx((0.5, -1.0))
    assert [(row["physically_valid"], row["invalid_since_h"]) for row in (hourly, coarse)] == [(True, None)] * 2
    # One 2 h step moves rate * 2.4, two 1 h steps rate * 2.2: 0.2 rate in Train scales, averaged over the four states.
    assert hourly["step_doubling_difference"] == coarse["step_doubling_difference"] == pytest.approx(0.2 * sum(map(abs, _RATES)) / 4, rel=1e-4)


def test_an_hourly_error_is_the_root_mean_square_over_all_common_hours() -> None:
    """Without a coarser variant every full hour to 7 h counts, the half hours of the store never."""
    (row,) = _rows(_context("fno", trained=(1.0,)), "1")
    assert row["common_hours"] == 7
    assert row["normalized_rmse_T"] == pytest.approx(0.5 * 1.1 * math.sqrt(sum(hour**2 for hour in range(1, 8)) / 7), rel=1e-5)
    assert row["step_doubling_difference"] is None


def test_step_doubling_starts_both_branches_of_a_recurrent_network_from_one_reference_state_and_hidden_state() -> None:
    """
    The pairs start at 0, 2 and 4 h from the moving reference, with the hidden state of the two 1 h steps before; the second one feeds on the first.

    Both steps depend on the state and on the calls remembered, so any other start of a branch gives another difference.
    """
    drift, relax = np.asarray((1.0, 0.01, -1.0, -2.0)), 0.01
    (row,) = _rows(_context(relax=relax), "1", drift=drift)

    def after(state: np.ndarray, dt: float, hidden: int) -> np.ndarray:
        return state + _STATE_SCALE * (np.asarray(_RATES) - relax * state / _STATE_SCALE) * dt * (1.0 + 0.1 * dt) * (1.0 + 0.1 * hidden)

    differences = []
    for hour in (0, 2, 4):
        state = np.asarray(_START) + hour * drift
        differences.append(after(after(state, 1.0, hour), 1.0, hour + 1) - after(state, 2.0, hour))
    expected = np.sqrt(np.mean(np.square(differences), axis=0)).mean() / _STATE_SCALE
    assert row["step_doubling_difference"] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("blow_up_at", [4, 5])
def test_step_doubling_ends_at_the_first_non_finite_branch(blow_up_at: int) -> None:
    """Infinity in either branch of the second pair ends the difference with that call; only the variant's own first call follows."""
    context = _context(blow_up_at=blow_up_at)
    (row,) = _rows(context, "1")
    assert row["step_doubling_difference"] is None
    assert context.model.calls == blow_up_at + 1


def test_a_non_finite_variant_stops_with_its_row_and_an_invalid_one_names_its_first_hour() -> None:
    """
    Infinity in the third 1 h call gives a row invalid since 3 h without an error or a drying time; the 4 h row before it keeps its error.

    The 4 h variant takes a second call, to 8 h, for the moisture at 7 h. A variant whose first window ends early never runs its second one.
    Negative water is invalid from its first hour on, but has its error.
    """
    finite, stopped, joined = _rows(_context("fno", trained=(1.0, 4.0), blow_up_at=5), "4", "1", "1:4,1")
    assert (finite["model_calls"], finite["physically_valid"]) == (1, True)
    assert finite["normalized_rmse_T"] == pytest.approx(4 * 0.5 * 1.4, rel=1e-5)
    assert (stopped["model_calls"], stopped["physically_valid"], stopped["invalid_since_h"]) == (3, False, 3.0)
    assert stopped["normalized_rmse_T"] is stopped["drying_time_h"] is stopped["drying_time_error_h"] is None
    assert (joined["model_calls"], joined["invalid_since_h"]) == (1, 1.0)
    (negative,) = _rows(_context("fno"), "1", water=5.0)
    assert (negative["physically_valid"], negative["invalid_since_h"]) == (False, 2.0)
    assert negative["normalized_rmse_w_int"] is not None


@pytest.mark.parametrize(
    ("text", "hours", "windows", "beyond"),
    [
        # a case shorter than the coarse step
        ("4,end=1", 3.0, [(1.0, 0, 3, True)], [(1.0, 3, 21, False)]),
        ("4", 3.0, [], [(4.0, 0, 6, True)]),
        # a case that ends inside the first entry, which goes on to its hour before the last one takes over
        ("1:8,4,end=1", 3.0, [(1.0, 0, 3, True)], [(1.0, 3, 5, False), (1.0, 8, 16, False)]),
        # its 4 h steps follow the case alone, whose hours leave their chain
        ("1:8,4", 3.5, [(1.0, 0, 3, True)], [(1.0, 3, 5, False), (4.0, 2, 4, False)]),
        # whose remainder the end covers and continues, off the chain of the coarse step
        ("4:8,end=1", 7.0, [(4.0, 0, 1, True), (1.0, 4, 3, False)], [(1.0, 7, 17, False)]),
        (
            "1:2,2,memory=4",
            7.0,
            [(1.0, 0, 2, True), (2.0, 1, 1, False), (2.0, 2, 1, True)],
            [(2.0, 3, 1, False), (2.0, 4, 2, True), (2.0, 6, 2, True), (2.0, 8, 2, True), (2.0, 10, 2, True)],
        ),
    ],
)
def test_a_variant_is_planned_on_the_case_clock_and_on_to_the_horizon(
    text: str, hours: float, windows: list[tuple[float, int, int, bool]], beyond: list[tuple[float, int, int, bool]]
) -> None:
    """A plan cuts at the hours a step ends and the memory is erased, and only the latter drops the hidden state; it ends at 24 h."""
    assert _plan(text, hours) == tuple(tuple(variants.RolloutWindow(*window) for window in part) for part in (windows, beyond))


@pytest.mark.parametrize(("text", "hours"), [("1", 7.0), ("1:8,4", 3.5), ("1,memory=4", 7.0)])
def test_a_variant_that_dries_after_its_case_dries_as_on_a_longer_case(text: str, hours: float) -> None:
    """
    A network slower than COMSOL gets a positive drying-time error, the one it has where the reference covers its drying time.

    From 100 kg/m³ the grain is dry after losing 57.1 kg/m³, long after the reference at 3 h and after the end of the case, which a 3.5 h
    case of `1:8,4` covers in 1 h steps to 3 h, the 4 h steps following it alone. The practical measures are those on the longer case too;
    the calls, errors and validity on the case itself stay those of the case.
    """
    (short,) = _rows(_context(), text, water=100.0, extent_h=hours)
    (long,) = _rows(_context(), text, water=100.0, extent_h=20.0)
    assert short["drying_time_h"] == long["drying_time_h"] > hours
    assert short["drying_time_error_h"] == short["drying_time_h"] - 3.0
    assert (short["drying_status"], short["drying_status_h"]) == ("reached", short["drying_time_h"])
    assert (short["model_calls"], long["continued_calls"]) == (hours // float(text[0]), 0)
    assert short["continued_calls"] > 0
    assert [short[name] for name in domain.drying_measures.MEASURES] == [long[name] for name in domain.drying_measures.MEASURES]
    assert (short["end_h"], short["fan_kwh"]) == pytest.approx((short["drying_time_h"], 0.025 * short["drying_time_h"]))


def test_a_doubled_step_that_only_follows_the_case_gives_no_step_doubling_difference() -> None:
    """A 1 h case takes the 2 h steps of `1:2,2` after its end alone, so no pair of branches starts on it."""
    (row,) = _rows(_context(), "1:2,2", water=100.0, extent_h=1.0)
    assert (row["step_doubling_difference"], row["model_calls"], row["drying_status"]) == (None, 1, "reached")


def _continued(
    full: rollout.FullAutonomousRollout,
    prepared: rollout.PreparedTransientEvaluationCase,
    stored: datasets.contracts.transient.StoredTransientCase,
    *,
    limit: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Continue a rollout over the reference with the steps of its own chain, as the Evaluation does; the target is 30 % wet basis."""
    case = prepared.case
    return rollout.predict_to_target(
        full,
        case.physical_times,
        ((prepared, index, False) for index in range(case.transition_count, prepared.horizon_request.length)),
        stored=stored,
        target_wet_basis=0.3,
        target_fraction_limit=limit,
        conditions=_conditions(stored),
    )


@pytest.mark.parametrize(("interval_h", "step_h"), [(0.25, 0.25), (1.0, 4.0)])
def test_every_continued_call_takes_the_inlet_of_its_own_interval(monkeypatch: pytest.MonkeyPatch, interval_h: float, step_h: float) -> None:
    """After a 7 h reference stored every 15 min or hour, the calls of a wet bed follow the stored inlet schedule to 24 h."""
    seen = _seen_calls(monkeypatch)
    stored = _stored(water=300.0, extent_h=7.0, interval_h=interval_h)
    context = _context("fno", trained=(step_h,))
    prepared = variants.prepare_steps(context, stored, (step_h,))[step_h]
    full = rollout.rollout_full_autonomous(context, prepared)
    on_reference = len(seen)
    target, _measures = _continued(full, prepared, stored)
    assert target["predicted_censored"] is True
    assert [start for start, _step, _row in seen[on_reference:]] == list(np.arange(7.0 // step_h * step_h, _HORIZON_H, step_h))
    _assert_own_inlet(stored, seen[on_reference:])


@pytest.mark.parametrize(
    ("wet_columns", "time_h", "final_gap"),
    [
        pytest.param((1, 5, 5, 5), 0.0, 0.625, id="dry-at-the-start"),
        pytest.param((5, 5, 5, 2), 3.0, 0.0, id="at-the-limit-when-the-reference-ends"),
        pytest.param((5, 1, 5, 5), 0.625 / 0.875, 0.625, id="dried-and-wet-again"),
    ],
)
def test_a_prediction_that_reached_the_target_on_the_reference_is_not_continued(
    wet_columns: tuple[int, ...], time_h: float, final_gap: float
) -> None:
    """Two of five wet columns hold the limit of 0.375 of the dry mass; no call follows a crossing on the 3 h reference, wet again or not."""
    stored = _stored(extent_h=3.0)
    context = _context("fno", trained=(1.0,))
    prepared = variants.prepare_steps(context, stored, (1.0,))[1.0]
    full = rollout.rollout_full_autonomous(context, prepared)
    for state, count in zip(full.predicted, wet_columns, strict=True):
        state[2:] = np.where(np.arange(_SHAPE[1]) < count, 100.0, 10.0)
    calls = context.model.calls
    target, measures = _continued(full, prepared, stored, limit=0.375)
    assert context.model.calls == calls
    assert target["predicted_course"]["time_hours"] == [0.0, 1.0, 2.0, 3.0]
    assert (target["predicted_time_to_target"], target["predicted_final_gap"]) == pytest.approx((time_h, final_gap))
    assert measures is not None
    assert measures["end_h"] == target["predicted_time_to_target"]


def test_the_row_of_a_variant_names_why_it_has_no_drying_time() -> None:
    """A wet bed is not dry at the 24 h horizon; a network that turns non-finite in its second call after the case is so at 9 h."""
    (wet,) = _rows(_context("fno"), "4", water=300.0)
    assert (wet["drying_time_h"], wet["drying_time_error_h"], wet["model_calls"], wet["continued_calls"]) == (None, None, 1, 5)
    assert (wet["drying_status"], wet["drying_status_h"], wet["physically_valid"]) == ("not_reached", 24.0, True)
    assert (wet["end_h"], wet["fan_kwh"]) == pytest.approx((24.0, 0.025 * 24.0))
    (broken,) = _rows(_context("fno", trained=(1.0,), blow_up_at=9), "1", water=300.0)
    assert (broken["drying_time_h"], broken["drying_status"], broken["drying_status_h"]) == (None, "nonfinite", 9.0)
    assert (broken["physically_valid"], broken["model_calls"], broken["continued_calls"]) == (True, 7, 2)
    assert broken["normalized_rmse_T"] is not None
    assert {broken[name] for name in domain.drying_measures.MEASURES} == {None}


def test_a_variant_lost_after_its_drying_time_keeps_it_with_its_measures() -> None:
    """The 1 h variant is dry at 3.5 h and infinite in its sixth call: only its state errors are missing, its row is invalid since 6 h."""
    (row,) = _rows(_context("fno", trained=(1.0,), blow_up_at=6), "1")
    assert (row["drying_status"], row["drying_status_h"], row["drying_time_error_h"]) == ("reached", pytest.approx(3.5), pytest.approx(0.5))
    assert (row["end_h"], row["fan_kwh"]) == pytest.approx((3.5, 0.025 * 3.5))
    assert (row["physically_valid"], row["invalid_since_h"], row["model_calls"], row["continued_calls"]) == (False, 6.0, 6, 0)
    assert (row["normalized_rmse_T"], row["moisture_error_first_invalid_hour"]) == (None, 6)
    assert (row["invalid_state_count"], row["expected_state_count"]) == (2, 7)


@pytest.mark.parametrize(
    ("text", "hours", "blow_up_at", "continued"),
    [
        pytest.param("4", 7.5, None, 1, id="dry-before-the-last-hour-a-coarse-step-has"),
        pytest.param("1", 7.5, 3, 0, id="lost-on-the-reference"),
        pytest.param("4", 3.0, None, 1, id="shorter-than-the-step"),
        pytest.param("1,memory=3", 7.5, None, 0, id="memory-erased-within-the-blocks-of-the-score"),
    ],
)
def test_the_moisture_error_of_a_variant_is_that_of_the_run_score(
    text: str, hours: float, blow_up_at: int | None, continued: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row holds what the score's own rollout, course and case row give for the same network, step and case, hour for hour."""
    monkeypatch.setattr(score_runs, "CONTINUED_CALLS", 2)  # so a memory of 3 h ends within a block and outlasts one
    stored, (step, _, memory) = _stored(extent_h=hours, drift=(0.0, 0.0, -1.0, -1.0)), text.partition(",memory=")
    step_h, positions = float(step), scores.whole_hours(stored.state_time, hours)
    bed: dict[str, Any] = {"static": stored.static, "scalars": stored.scalars, "limit": 0.5}
    truth = scores.Course(tuple(range(len(positions))), tuple(rollout.wet_end_points(stored.states[index], **bed) for index in positions), 3.0)
    contexts = [_context("rno" if memory else "fno", trained=(step_h,), blow_up_at=blow_up_at) for _side in ("score", "variant")]
    rule = {"target_wet_basis": 0.3, "limit": 0.5, "course": {"hours": truth.hours}}
    options: dict[str, Any] = {"step_h": step_h, "horizon_h": _HORIZON_H, "reset_every": int(memory) if memory else None}
    (follower,) = score_runs.follow_cases(contexts[0], [score_runs.network_case(stored, rule, None)], **options)
    scored, _hourly = scores.score_case(follower.course(), truth)
    (row,) = _rows(contexts[1], text, extent_h=hours, drift=(0.0, 0.0, -1.0, -1.0))
    assert row["continued_calls"] == continued
    assert {name: row[f"moisture_error_{name}"] for name in rollout.MOISTURE_ERROR} == {name: scored[name] for name in rollout.MOISTURE_ERROR}
    assert (scored["valid"], row["normalized_rmse_T"] is None) == (blow_up_at is None, blow_up_at is not None or hours < step_h)


class _HeatLimitedModel(_DryingModel):
    """Answer infinity for a case whose scaled temperature has passed 200, whatever its batch."""

    def forward(self, value: torch.Tensor, **options: Any) -> Any:
        delta, hidden = super().forward(value, **options)
        return torch.where((value[:, 0, 0].amax((1, 2)) > 200.0).view(-1, 1, 1, 1, 1), torch.inf, delta), hidden


@pytest.mark.parametrize("reset_every", [None, 5])
def test_a_batch_of_the_run_score_gives_each_case_the_row_it_has_alone(monkeypatch: pytest.MonkeyPatch, reset_every: int | None) -> None:
    """
    Cases of other length, start, density, surface share and inlet schedule, one of them shorter, follow one batch to their own ends.

    One dries on its reference and one is wet at the end of its shorter schedule. One is lost on the reference, and one after it, whose
    calls run to the end of its block; the blocks begin at its reference's end after seven calls and at the reset after ten.
    """
    context = replace(_context(), model=_HeatLimitedModel(tensorizer_spec().model_channel_names.index(STEP_CHANNEL)))
    wet, scalars = _stored(water=300.0), np.asarray(STORED_SCALARS, dtype=np.float32)
    scalars[rollout.SCALAR_ORDER.index("f_surf")] = 0.75
    knots = np.arange(18.0)
    schedule = domain.time_axis.PiecewiseLinearSchedule(knots, np.column_stack((310.0 + knots, 0.02 + 0.0 * knots)))
    grading = np.linspace(0.0, 60.0, 25, dtype=np.float32).reshape(_SHAPE)
    hotter = [replace(wet, states=wet.states + np.asarray([rise, 0.0, 0.0, 0.0], np.float32)[:, None, None]) for rise in (97.0, 90.0)]
    stored = [_stored(extent_h=3.0), replace(wet, scalars=scalars, static=wet.static + grading, schedule=schedule), *hotter]
    rules = [{"target_wet_basis": 0.3, "limit": 0.1, "course": {"hours": range(int(case.clock.extent_h) + 1)}} for case in stored]
    options: dict[str, Any] = {"step_h": 1.0, "horizon_h": _HORIZON_H, "reset_every": reset_every}

    def rows(cases: list[Any]) -> list[dict[str, Any]]:
        followers = score_runs.follow_cases(context, cases, **options)
        hours = [tuple(rule["course"]["hours"]) for _start, _reference, rule, _airflow in cases]
        truth = [scores.Course(own, (40.0,) * len(own), None) for own in hours]
        return [
            {**scores.score_case(own.course(), course)[0], "calls": score_runs._counted_calls(own, reset_every), "squares": own.mean_squares}
            for own, course in zip(followers, truth, strict=True)
        ]

    cases = [score_runs.network_case(case, rule, None) for case, rule in zip(stored, rules, strict=True)]
    together, alone = rows(cases), [row for case in cases for row in rows([case])]
    for own, single in zip(together, alone, strict=True):
        assert own.pop("squares") == pytest.approx(single.pop("squares"), rel=1e-6, nan_ok=True)
        assert own == pytest.approx(single, abs=1e-5)
    assert [row["predicted_target_status"] for row in together] == ["reached", "not_reached", "nonfinite", "nonfinite"]
    assert [row["valid"] for row in together] == [True, True, False, True]
    assert [row["calls"] for row in together[1:]] == [17, 7, 10 if reset_every else 19]

    # A card that holds one case at most rolls the same batch in halves; one that does not hold a single case ends the score.
    follow, sizes, room = score_runs._follow_batch, [], 1

    def on_a_small_card(own: Any, batch: Any, **chosen: Any) -> Any:
        sizes.append(len(batch))
        if len(batch) > room:
            raise torch.cuda.OutOfMemoryError
        return follow(own, batch, **chosen)

    monkeypatch.setattr(score_runs, "_follow_batch", on_a_small_card)
    assert [row["calls"] for row in rows(cases)] == [row["calls"] for row in together]
    assert sizes == [4, 2, 1, 1, 2, 1, 1]
    room = 0
    with pytest.raises(torch.cuda.OutOfMemoryError):
        rows(cases[:1])


def test_the_windows_a_variant_never_starts_count_their_states_as_invalid() -> None:
    """Infinite in its second call, `1:3,1` stops within its window to 3 h: that state, the one at 3 h and the four of the next window."""
    (row,) = _rows(_context("fno", trained=(1.0,), blow_up_at=2), "1:3,1")
    assert (row["model_calls"], row["invalid_state_count"], row["expected_state_count"]) == (2, 6, 7)


def test_a_continued_call_takes_the_external_airflow_and_none_passes_the_schedule_or_the_network_horizon() -> None:
    """
    A wet 37 h case at 4 h steps ends at 36 h and goes on to 40 h, the last step that fits into a 42 h schedule and a 47 h network horizon.

    The network receives the external airflow in that call as in the nine before it, never that of COMSOL; scaled for 39 h, it gets no such call.
    """
    knots = np.asarray([0.0, 42.0])
    schedule = domain.time_axis.PiecewiseLinearSchedule(knots, np.column_stack((300.0 + knots, 0.01 + 0.001 * knots)))
    stored = replace(_stored(water=300.0, extent_h=20.0), schedule=schedule)
    count = round(37.0 / _INTERVAL_H) + 1
    stored = replace(stored, states=np.repeat(stored.states[:1], count, axis=0), state_time=np.arange(count) * _INTERVAL_H)
    case = rollout.assemble_transient_evaluation_case(stored, time_step_h=4.0, step_mode="trained_step", dataset_role="id", metadata={})
    assert (case.physical_times[-1], case.horizon_times.tolist()) == (36.0, list(np.arange(0.0, 41.0, 4.0)))
    airflow = np.arange(3 * 25, dtype=np.float32).reshape(3, *_SHAPE)
    channels = [tensorizer_spec().model_channel_names.index(name) for name in ("u", "v", "p")]
    received: list[np.ndarray] = []
    for horizon_h, last in ((47.0, 40.0), (39.0, 36.0)):
        received.clear()
        context = _context("fno", horizon=horizon_h)
        context.model.register_forward_pre_hook(lambda _model, inputs: received.append(inputs[0][0, channels].numpy()))
        prepared = rollout.prepare_transient_evaluation_case(context, case, airflow_source="external", external_airflow=airflow)
        full = rollout.rollout_full_autonomous(context, prepared)
        assert len(received) == 9
        target, _measures = _continued(full, prepared, stored)
        assert (target["predicted_censored"], target["predicted_course"]["time_hours"][-1]) == (True, last)
        np.testing.assert_array_equal(received, np.stack([airflow] * round(last / 4.0)))


@pytest.mark.parametrize(
    ("text", "hours", "model_kind", "message"),
    [
        ("", 11.0, "rno", "reads STEP"),
        ("8", 11.0, "rno", "outside the trained steps"),
        ("1,memory=4", 11.0, "uno", "a uno network has none"),
        ("1,memory=0", 11.0, "rno", "memory length must be a positive"),
        ("4,memory=1", 11.0, "rno", "chain of its 4 h step"),
        ("1:8,2:6", 11.0, "rno", "chain of its 2 h step"),
        ("4:6,1", 11.0, "rno", "chain of its 4 h step"),
        ("1:5,4,end=1", 3.0, "rno", "chain of its 4 h step"),  # also where the case ends before the entry
        ("4:12,3", 11.0, "rno", "chain of its 3 h step"),  # where the case, ending inside the first entry, leaves room for it at 8 h
    ],
)
def test_a_variant_the_run_or_the_case_cannot_follow_is_refused(text: str, hours: float, model_kind: str, message: str) -> None:
    """Every step is trained and starts and stops on its chain, a step on the case too, and a memory ends between two calls."""
    with pytest.raises(ValueError, match=message):
        _plan(text, hours, model_kind=model_kind)


def test_the_command_prints_each_variant_with_its_medians_over_the_cases(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Each value has one line with the median of every variant, in the order of the call, and the number of its cases, also a value no case has.

    The case counts below them name why a case has no drying-time error. The share of invalid states pools the cases, 7 of 40 states
    where the median case has 1 of 10, and the path follows.
    """
    errors = {"4": (1.0, 2.0, 9.0), "1": (None, 0.5, None)}
    statuses = {"4": ("reached",) * 3, "1": ("not_reached", "reached", "nonfinite")}
    invalid, expected = {"4": (0, 0, 0), "1": (1, 0, 6)}, (10, 10, 20)
    rows = [
        {
            "variant": text,
            "case_id": f"case-{case}",
            "reference_drying_time_h": 5.0,
            "drying_time_error_h": values[case],
            "drying_status": statuses[text][case],
            "step_doubling_difference": None,
            "invalid_state_count": invalid[text][case],
            "expected_state_count": expected[case],
        }
        for case in range(3)
        for text, values in errors.items()
    ]
    monkeypatch.setattr(variants, "build_rollout_variants", lambda *_args, **_kwargs: ("4__1.json", rows))
    assert cli_rollout_variants.main(["--run-dir", "run", "--variant", "4", "--variant", "1"]) == 0
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert lines[:5] == [
        ["4", "1"],
        ["median", "count"] * 2,
        ["reference_drying_time_h", "5.0", "3", "5.0", "3"],
        ["drying_time_error_h", "2.0", "3", "0.5", "1"],
        ["step_doubling_difference", "NaN", "0", "NaN", "0"],
    ]
    counts = {line[0]: line[1:] for line in lines[5:] if len(line) == 3}
    assert (counts["cases"], counts["prediction_not_reached"], counts["prediction_nonfinite"]) == (["3", "3"], ["0", "1"], ["0", "1"])
    assert counts["reference_not_reached"] == ["0", "0"]
    assert counts["invalid_state_share"] == ["0.0", "0.175"]
    assert lines[-1] == ["rollout", "variants", "done:", "4__1.json"]
