"""Protect that validation reports the same values for every evaluation batch size.

Responsibilities:
  - Compare every value and the per-case bound evidence of one validation between trajectories evaluated alone and all
    trajectories of a model step in one padded batch, for the four networks at several model steps
  - Check that a case that leaves the bounds or diverges only after its own end is reported as neither
  - Check that padded clocks stay admissible at a step that float32 cannot hold exactly
  - Check that metrics that share the error sums of a view equal metrics that compute their own

Design principles:
  - Real networks, tensorizer, loader and metrics on tiny synthetic trajectories of different lengths; an added push per
    case, coded in the pressure channel, decides when it leaves the bounds or diverges

This module does NOT:
  - Test the metric definitions, the bounds or the aggregation over steps by hand; their own tests do
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
from support import configs
from support.scaling import STORED_SCALARS, spatial_view, tensorizer_spec, transient_scaling
from torch.utils.data import Dataset

from src.datasets.runtime import dataset_runtime_factory as factory
from src.datasets.runtime import dataset_runtime_transient as transient
from src.datasets.runtime import dataset_runtime_transient_training as training_loaders
from src.learning.metrics import learning_metrics as metrics
from src.learning.models import learning_models_factory as model_factory
from src.learning.training import learning_training_loop as loop
from src.learning.transient.learning_transient_adapter import build_transient_training_adapter
from src.learning.transient.learning_transient_contracts import steps_end_at, times_agree

_SHAPE = (17, 21)
_STEPS_H = (1.0, 2.0, 4.0)
_STATE_SCALE = 2.0
_CPU = torch.device("cpu")
# Per case: hours, material and push. "late" ends at 4 h and would leave the bounds in call 6 and diverge in call 7;
# "early" leaves them in call 5 of 7; "diverging" has no finite state after call 3 of 6.
_CASES = {"late": (4, "A", 1.0), "early": (7, "A", 2.0), "long": (11, "B", 0.0), "short": (5, "B", 0.0), "diverging": (6, "B", 3.0)}
_WATER_PUSH = torch.tensor((0.0, -9.0, -11.5, 0.0))
_HEAT_PUSH = torch.tensor((0.0, 5.0, 0.0, 10.0))


class _Trajectories(Dataset[Any]):
    """Serve the zero-offset trajectory of every case at every model step."""

    def __init__(self, cases: tuple[str, ...]) -> None:
        self.items = [(case, step) for case in cases for step in _STEPS_H]

    def __len__(self) -> int:
        return len(self.items)

    def item_unit_keys(self) -> tuple[tuple[float, int], ...]:
        """Return the step and transition count of every item."""
        return tuple((step, int(_CASES[case][0] // step)) for case, step in self.items)

    def __getitem__(self, index: int) -> Any:
        case, step = self.items[index]
        hours, material, push = _CASES[case]
        wobble = torch.rand(hours + 1, 4, *_SHAPE, generator=torch.Generator().manual_seed(hours))
        states = (torch.tensor((300.0, 0.5, 100.0, 110.0)).view(4, 1, 1) * (1.0 + 0.01 * wobble))[:: int(step)]
        times = torch.arange(0, hours + 1, step)
        static = torch.ones(7, *_SHAPE)
        static[_channel("p") - 4] = push
        return {
            "state": states[0],
            "next_state": states[1:],
            "static": static,
            "boundary": torch.rand(len(states) - 1, 7, generator=torch.Generator().manual_seed(hours)),
            "scalars": torch.tensor(STORED_SCALARS),
            "time": {"t_n": times[: len(states) - 1], "t_n_plus_1": times[1 : len(states)], "dt": torch.full((len(states) - 1,), step)},
            "metadata": {"simulation_case_id": case, "material_family": material, "time_step_h": step},
        }


def _channel(name: str) -> int:
    """Return the position of one input channel."""
    return tensorizer_spec().model_channel_names.index(name)


class _PushedNetwork(torch.nn.Module):
    """Add the push of each row's case to a real network's bounded output, which turns infinite above 326 K, and count the calls."""

    def __init__(self, network: torch.nn.Module) -> None:
        super().__init__()
        self.network = network
        self.calls = 0

    def forward(self, value: torch.Tensor, **recurrent: Any) -> Any:
        """Return the pushed output and a recurrent network's own hidden states."""
        self.calls += 1
        result = self.network(torch.tanh(value / 100.0), **recurrent)
        raw = result[0].flatten(0, 1) if recurrent else result
        steps = value.flatten(0, 1) if recurrent else value
        push = steps[:, _channel("p"), 0, 0].round().long()
        output = 0.2 * torch.tanh(raw)
        output[:, 2] += _WATER_PUSH[push].view(-1, 1, 1)
        heat = torch.where(steps[:, :1].amax((1, 2, 3)) * _STATE_SCALE > 326.0, torch.inf, _HEAT_PUSH[push] / _STATE_SCALE)
        output[:, 0] += heat.view(-1, 1, 1)
        return (output.unflatten(0, value.shape[:2]), result[1]) if recurrent else output


def _validate(kind: str, cases: tuple[str, ...], *, batch_size: int, nonnegative_water: bool) -> tuple[dict[str, float], dict[str, Any], int]:
    """Return the values, the per-case bound evidence and the network calls of one validation."""
    raw = configs.transient_config(model_kind=kind)
    raw["data"]["time_steps_h"] = list(_STEPS_H)
    raw["model"]["nonnegative_water"] = nonnegative_water
    if kind in {"rno", "urno"}:
        raw["temporal"]["sampling"]["rollout_length_h"] = 8.0  # two calls at the longest step
    config = configs.resolve(raw)
    torch.manual_seed(3)
    model = _PushedNetwork(model_factory.build_model(config, device=_CPU))
    adapter = build_transient_training_adapter(
        config, scaling=transient_scaling(spatial_view(_SHAPE), state_std=_STATE_SCALE, horizon=20.0), device=_CPU
    )
    dataset: Any = _Trajectories(cases)
    loader = training_loaders._loader(dataset, factory.LoaderSettings(batch_size=batch_size), sampler=None, loader_seed=0, worker_seed=0)
    built = metrics.build_evaluation_metrics(config, device=_CPU, output_scales=torch.full((4,), _STATE_SCALE), grid_spacing=(0.1, 0.05))
    bound_cases: dict[str, Any] = {}
    values = loop.eval_one_epoch(model, loader, built, _CPU, adapter=adapter, bound_cases=bound_cases, time_steps_h=_STEPS_H)
    return values, bound_cases, model.calls


@pytest.mark.parametrize("nonnegative_water", [False, True])
@pytest.mark.parametrize("kind", ["fno", "uno", "rno", "urno"])
def test_a_padded_validation_reports_the_values_of_trajectories_evaluated_alone(kind: str, nonnegative_water: bool) -> None:
    """
    Trajectories of 4 to 11 hours at three model steps, alone and all in one batch per step, with and without a diverging case.

    Without it every metric and moisture value agrees; with it the counts do. The late case crosses zero water and
    diverges only in the padding, so neither is reported, while the early case crosses zero within its own hours.
    """
    complete = ("late", "early", "long", "short")
    for cases in (complete, (*complete, "diverging")):
        alone, alone_bounds, alone_calls = _validate(kind, cases, batch_size=1, nonnegative_water=nonnegative_water)
        padded, padded_bounds, padded_calls = _validate(kind, cases, batch_size=len(cases), nonnegative_water=nonnegative_water)

        assert padded_bounds == alone_bounds
        assert padded_bounds["w_surf"] == {"early": 5.0}
        assert padded["nonfinite_cases"] == len(cases) - len(complete)
        assert ("normalized_drying_group_macro_rmse" in padded) is (cases is complete)
        assert ("bounds/w_surf/clamped_cells" in padded) is nonnegative_water
        counts = {key for key in alone if key.startswith("bounds/") or "case" in key}
        assert {key: padded[key] for key in counts} == {key: alone[key] for key in counts}
        assert padded == pytest.approx(alone, rel=1e-5)
        assert padded_calls < alone_calls


def test_the_padded_clock_of_a_short_trajectory_stays_one_admissible_chain() -> None:
    """At 0.1 h, which float32 rounds, a trajectory of 3 calls continues to the 1680 calls of the longest one in the batch."""

    def item(first: int, calls: int) -> Any:
        times = 0.1 * torch.arange(first, first + calls + 1, dtype=torch.float64)
        clock = {"t_n": times[:-1].float(), "t_n_plus_1": times[1:].float(), "dt": times.diff().float()}
        states = torch.zeros(calls, 4, 1, 1)
        return {"next_state": states, "boundary": torch.zeros(calls, 7), "time": clock, "metadata": {"time_step_h": 0.1}}

    batch = transient.collate_trajectories([item(0, 1680), item(7, 3)])
    t_n, t_next, dt = (batch["time"][name] for name in ("t_n", "t_n_plus_1", "dt"))

    assert batch["transitions"].tolist() == [1680, 3]
    assert times_agree(dt, dt[:, :1])
    assert steps_end_at(t_n, dt, t_next)
    assert times_agree(t_next[:, :-1], t_n[:, 1:])


def test_metrics_that_share_a_views_error_sums_equal_metrics_that_compute_their_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every configured metric keeps its value; the shared sums are computed once without and once with the H1 spacing."""
    config = configs.resolve(configs.transient_config())
    own = metrics.build_evaluation_metrics(config, device=_CPU, output_scales=torch.tensor((2.0, 0.5, 4.0, 8.0)), grid_spacing=(0.1, 0.05))
    shared = copy.deepcopy(own)
    target = torch.rand(5, 4, *_SHAPE, generator=torch.Generator().manual_seed(1)) * torch.tensor((300.0, 1.0, 90.0, 80.0)).view(4, 1, 1)
    prediction = target * torch.tensor((1.01, 1.2, 0.7, 1.5)).view(4, 1, 1)
    cases = metrics.CaseMembership(("a", "b", "c"), ("A", "A", "B")).repeat((2, 1, 2))
    for metric in own.values():
        metric.update(prediction, target, batch_index=0, cases=cases)
    compute, spacings = metrics.field_statistics, []

    def count(*views: torch.Tensor, grid_spacing: Any) -> Any:
        spacings.append(grid_spacing)
        return compute(*views, grid_spacing=grid_spacing)

    monkeypatch.setattr(metrics, "field_statistics", count)
    statistics = metrics.ViewStatistics(prediction, target, batch_index=0)
    for metric in shared.values():
        metric.update(prediction, target, batch_index=0, cases=cases, statistics=statistics)

    assert metrics.finalize_metrics(shared) == pytest.approx(metrics.finalize_metrics(own), rel=1e-12)
    assert sorted(spacings, key=str) == [(0.1, 0.05), None]
