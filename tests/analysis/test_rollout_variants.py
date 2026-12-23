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
  - Check the medians the command prints

Design principles:
  - The synthetic network answers with a known increment per step, so every expected state follows by hand

This module does NOT:
  - Read a saved run or write the rows, which the transient training lifecycle test protects
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
from support.scaling import STORED_SCALARS, spatial_view, tensorizer_spec, transient_scaling
from torch import nn

from src import datasets, domain
from src.analysis.evaluation import evaluation_rollout_variants as variants
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.experiments.cli import cli_rollout_variants
from src.learning.inference import learning_inference_transient as inference
from src.learning.transient.learning_transient_tensorizer import STEP_CHANNEL, TransientTensorizer

_INTERVAL_H = 0.5
_EXTENT_H = 7.5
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
        return delta * (1.0 + 0.1 * hidden), [hidden + 1.0]


def _context(
    model_kind: str = "rno", *, trained: tuple[float, ...] = (1.0, 2.0, 4.0), relax: float = 0.0, blow_up_at: int | None = None
) -> inference.TransientInferenceContext:
    """Return an inference context of the synthetic network trained at 1, 2 and 4 h, or without 2 h, where no step is doubled."""
    spec = tensorizer_spec()
    scaling = transient_scaling(spatial_view(_SHAPE), state_std=_STATE_SCALE)
    return inference.TransientInferenceContext(
        model=_DryingModel(spec.model_channel_names.index(STEP_CHANNEL), relax=relax, blow_up_at=blow_up_at),
        tensorizer=TransientTensorizer(spec, scaling),
        scaling=scaling,
        device=torch.device("cpu"),
        model_kind=model_kind,  # type: ignore[arg-type]
        precision="float32",
        training_spatial_shape=_SHAPE,
        evaluation_spatial_shape=_SHAPE,
        architecture_spatial_compatibility={},
        scaling_spatial_compatibility={},
        trained_steps_h=trained,
    )


def _stored(*, water: float = _START[2], drift: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)) -> datasets.contracts.transient.StoredTransientCase:
    """Return one stored half-hour case to 7.5 h whose reference moves by ``drift`` per hour and whose inlet bends every hour."""
    times = np.arange(round(_EXTENT_H / _INTERVAL_H) + 1, dtype=np.float64) * _INTERVAL_H
    states = np.asarray((*_START[:2], water, water)) + times[:, None] * np.asarray(drift)
    knots = np.arange(9, dtype=np.float64)
    return datasets.contracts.transient.StoredTransientCase(
        package_case_id="case",
        states=np.broadcast_to(states[:, :, None, None], (*states.shape, *_SHAPE)).astype(np.float32),
        state_time=times,
        stored_interval_h=_INTERVAL_H,
        static=np.full((7, *_SHAPE), 100.0, dtype=np.float32),
        scalars=np.asarray(STORED_SCALARS, dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(knots, np.column_stack((300.0 + knots**2, 0.01 + 0.001 * knots**2))),
        exact_stop_time=None,
        exact_stop_state=None,
    )


def _plan(text: str, hours: float = _EXTENT_H, *, model_kind: str = "rno") -> tuple[variants.RolloutWindow, ...]:
    """Return the plan of a variant for a run trained at 1, 2, 3 and 4 h on a half-hour case of ``hours``."""
    completed = {"config": {"data": {"time_steps_h": [1.0, 2.0, 3.0, 4.0]}, "model": {"kind": model_kind}}}
    return variants.plan_variant(completed, text, domain.time_axis.RegularClock(_INTERVAL_H, round(hours / _INTERVAL_H) + 1))


def _roll(context: inference.TransientInferenceContext, text: str) -> rollout.FullAutonomousRollout:
    windows = _plan(text)
    return variants.rollout_variant(variants.prepare_steps(context, _stored(), {window.step_h for window in windows}), windows)


def _rows(context: inference.TransientInferenceContext, *texts: str, **reference: Any) -> list[dict[str, Any]]:
    """Return the table rows of the synthetic case, whose reference reaches 30 % wet basis on half of its dry mass at 3 h."""
    completion = {"target_wet_fraction_limit": 0.5, "target_moisture_wb": 0.3, "time_to_target_hours": 3.0}
    return list(variants.case_rows(context, _stored(**reference), {text: _plan(text) for text in texts}, completion))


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


def test_a_coarse_schedule_with_a_fine_end_visits_each_time_with_the_inlet_of_its_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """4 h steps ending in 1 h steps call the network at 0, 4, 5 and 6 h, each with its own interval's boundary row and all calls remembered."""
    seen: list[tuple[float, float, np.ndarray]] = []
    assemble = TransientTensorizer.assemble_step

    def spy(self: TransientTensorizer, state: Any, static: Any, boundary: torch.Tensor, scalars: Any, t_n: torch.Tensor, dt: torch.Tensor) -> Any:
        seen.append((float(t_n), float(dt), boundary[0].numpy().copy()))
        return assemble(self, state, static, boundary, scalars, t_n, dt)

    monkeypatch.setattr(TransientTensorizer, "assemble_step", spy)
    result = _roll(_context(), "4,end=1")
    assert [(start, step) for start, step, _boundary in seen] == [(0.0, 4.0), (4.0, 1.0), (5.0, 1.0), (6.0, 1.0)]
    stored = _stored()
    for start, step, boundary in seen:
        expected = datasets.contracts.transient.boundary_rows(stored.schedule, start, start + step, T_amb=stored.T_amb)
        np.testing.assert_array_equal(boundary, expected.astype(np.float32))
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

    The grain is dry below 42.9 kg/m³ water: with 1 h steps (-4.4 per step) at 4 h, with 4 h steps (-22.4 per step) after one step.
    """
    hourly, coarse, fine_end = _rows(_context("fno"), "1", "4", "4,end=1")
    assert [row["variant"] for row in (hourly, coarse, fine_end)] == ["1", "4", "4,end=1"]
    assert [row["common_hours"] for row in (hourly, coarse, fine_end)] == [1, 1, 1]
    assert [row["model_calls"] for row in (hourly, coarse, fine_end)] == [7, 1, 4]
    assert hourly["normalized_rmse_w_surf"] == pytest.approx(4 * 2.0 * 1.1, rel=1e-5)
    assert coarse["normalized_rmse_w_surf"] == fine_end["normalized_rmse_w_surf"] == pytest.approx(4 * 2.0 * 1.4, rel=1e-5)
    assert hourly["normalized_rmse_phi"] == 0.0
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

    A variant whose first window ends early never runs its second one. Negative water is invalid from its first hour on, but has its error.
    """
    finite, stopped, joined = _rows(_context("fno", trained=(1.0, 4.0), blow_up_at=4), "4", "1", "1:4,1")
    assert (finite["model_calls"], finite["physically_valid"]) == (1, True)
    assert finite["normalized_rmse_T"] == pytest.approx(4 * 0.5 * 1.4, rel=1e-5)
    assert (stopped["model_calls"], stopped["physically_valid"], stopped["invalid_since_h"]) == (3, False, 3.0)
    assert stopped["normalized_rmse_T"] is stopped["drying_time_h"] is stopped["drying_time_error_h"] is None
    assert (joined["model_calls"], joined["invalid_since_h"]) == (1, 1.0)
    (negative,) = _rows(_context("fno"), "1", water=5.0)
    assert (negative["physically_valid"], negative["invalid_since_h"]) == (False, 2.0)
    assert negative["normalized_rmse_w_int"] is not None


@pytest.mark.parametrize(
    ("text", "hours", "windows"),
    [
        ("1.0000004", 4.0, [(1.0, 0, 4, True)]),  # the trained step, however it is spelled within the time tolerance
        ("4,end=1", 3.0, [(1.0, 0, 3, True)]),  # a case shorter than the coarse step
        ("1:8,4,end=1", 3.0, [(1.0, 0, 3, True)]),  # a case that ends inside the first entry
        ("4:8,end=1", 7.0, [(4.0, 0, 1, True), (1.0, 4, 3, False)]),  # whose remainder the end covers
        ("1:2,2,memory=4", 7.0, [(1.0, 0, 2, True), (2.0, 1, 1, False), (2.0, 2, 1, True)]),
    ],
)
def test_a_variant_is_planned_on_the_case_clock(text: str, hours: float, windows: list[tuple[float, int, int, bool]]) -> None:
    """A plan cuts at the hours a step ends and the memory is erased, and only the latter drops the hidden state."""
    assert _plan(text, hours) == tuple(variants.RolloutWindow(*window) for window in windows)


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
        ("1:5,4,end=1", 9.0, "rno", "chain of its 4 h step"),
        ("1:5,4,end=1", 8.0, "rno", "chain of its 4 h step"),  # also where the case leaves no room for the entry
        ("1:5,4,end=1", 3.0, "rno", "chain of its 4 h step"),  # or ends before it
        ("4:12,3", 10.0, "rno", "chain of its 3 h step"),  # also where less than one step is left at 8 h
        ("4:12,3", 11.0, "rno", "chain of its 3 h step"),  # the case ends inside the first entry, at 8 h on its chain
        ("4", 3.0, "rno", "before one step"),
    ],
)
def test_a_variant_the_run_or_the_case_cannot_follow_is_refused(text: str, hours: float, model_kind: str, message: str) -> None:
    """Every step is trained and starts and stops on its chain, a recurrent network's memory ends between two calls, and one call fits."""
    with pytest.raises(ValueError, match=message):
        _plan(text, hours, model_kind=model_kind)


def test_the_command_prints_each_variant_with_its_medians_over_the_cases(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """One line per variant in the order of the call holds the medians, a missing value left out, and the path follows."""
    errors = {"4": (1.0, 2.0, 9.0), "1": (None, 0.5, 1.5)}
    rows = [{"variant": text, "case_id": f"case-{case}", "drying_time_error_h": values[case]} for case in range(3) for text, values in errors.items()]
    monkeypatch.setattr(variants, "build_rollout_variants", lambda *_args, **_kwargs: ("4__1.json", rows))
    assert cli_rollout_variants.main(["--run-dir", "run", "--variant", "4", "--variant", "1"]) == 0
    *_header, coarse, hourly, path = capsys.readouterr().out.splitlines()
    assert (coarse.split(), hourly.split(), path) == (["4", "2.0"], ["1", "1.0"], "rollout variants done: 4__1.json")
