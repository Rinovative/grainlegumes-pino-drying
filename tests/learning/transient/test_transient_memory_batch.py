"""Protect that the loss of a unit depends neither on those computed with it nor on the grids of the others.

Responsibilities:
  - Compare the update of one-step pairs of several model steps between pairs computed alone and pairs of mixed steps together
  - Compare losses, components, gradients and transition counts of one update of the recurrent networks between trajectories
    computed alone and trajectories of different length sharing padded microbatches, in the normal part with noise and in the
    rollout part with its teacher-forced pass
  - Compare every loss component of a unit drawn on a coarser grid with that of a run on that grid, for all four networks
  - Check that the network is called for exactly the counted transitions, so no padded step is ever computed

Design principles:
  - The real sampler, loader, training loop, adapter, physics loss and networks on tiny synthetic trajectories

This module does NOT:
  - Test the window placement, the loss terms or the noise by hand; their own tests do
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from support import configs
from support.scaling import STORED_SCALARS, spatial_view, transient_scaling
from torch.optim.sgd import SGD
from torch.utils.data import Dataset, default_collate

from src import learning
from src.datasets.runtime import dataset_runtime_factory as factory
from src.datasets.runtime import dataset_runtime_transient_training as training_loaders
from src.datasets.runtime.dataset_runtime_units import UnitGroup
from src.learning.transient.learning_transient_adapter import TransientTrainingAdapter, build_transient_training_adapter
from src.learning.transient.learning_transient_start_noise import StartStateNoise

_SHAPE = (17, 21)
_CPU = torch.device("cpu")
_HOURS = (3, 11, 5, 7)  # one trajectory shorter than a four-hour window, rest windows of 1 and 3 hours
_STEPS_H = (1.0, 2.0)
_FIXED = {"cp_w": 4180.0, "h_fg": 2.4182e6, "D_v_air": 2.811e-05, "M_v": 0.01801528, "U_wall": 3.69, "p_ref": 101325.0}
_FIXED |= {"phi_clip_min": 1e-06, "phi_clip_max": 0.999, "T_kin_ref": 308.15}


class _Trajectories(Dataset[Any]):
    """Serve the zero-offset trajectory of every case at both model steps, as the Dataset runtime does."""

    sampling = SimpleNamespace(mode="trajectory")

    items = tuple((case, step) for step in _STEPS_H for case in range(len(_HOURS)))

    def item_case_indices(self) -> tuple[int, ...]:
        """Return the case of every item."""
        return tuple(case for case, _ in self.items)

    def item_unit_keys(self) -> tuple[tuple[float, int], ...]:
        """Return the step and transition count of every item."""
        return tuple((step, int(_HOURS[case] // step)) for case, step in self.items)

    def __getitem__(self, pair: tuple[int, int]) -> Any:
        case, step = self.items[pair[0]]
        generator = torch.Generator().manual_seed(case)
        nodes = (..., slice(None, None, pair[1]), slice(None, None, pair[1]))
        states = torch.rand(_HOURS[case] + 1, 4, *_SHAPE, generator=generator)[:: int(step)][nodes]
        times = torch.arange(len(states)) * step
        fields = torch.rand(7, *_SHAPE, generator=generator)[nodes]
        return {
            "state": (stored := torch.tensor((300.0, 0.5, 100.0, 110.0)).view(4, 1, 1) * (1.0 + 0.01 * states))[0],
            "next_state": stored[1:],
            "static": torch.tensor((0.4, 0.2, 0.1, 0.1, 10.0, 0.4, 600.0)).view(7, 1, 1) * (1.0 + 0.1 * fields),
            "boundary": torch.tensor((305.0, 306.0, 0.008, 0.009, 295.0, 305.5, 0.0085)) + 1e-4 * torch.rand(len(states) - 1, 7, generator=generator),
            "scalars": torch.tensor(STORED_SCALARS),
            "time": {"t_n": times[:-1], "t_n_plus_1": times[1:], "dt": times.diff()},
            "metadata": {"time_step_h": step},
        }


class _Pairs(_Trajectories):
    """Serve the last transition of every trajectory as a one-step pair."""

    sampling = SimpleNamespace(mode="one_step_transition")

    def item_unit_keys(self) -> tuple[tuple[float, int], ...]:
        """Return the step of every item and its one transition."""
        return tuple((step, 1) for _, step in self.items)

    def __getitem__(self, pair: tuple[int, int]) -> Any:
        item = super().__getitem__(pair)
        states = torch.cat((item["state"][None], item["next_state"]))
        time = {name: value[-1] for name, value in item["time"].items()}
        return {**item, "state": states[-2], "next_state": states[-1], "boundary": item["boundary"][-1], "time": time}


class _CountedNetwork(torch.nn.Module):
    """Scale a real network's inputs and outputs so that its states stay physical, and count its calls and computed steps."""

    def __init__(self, network: torch.nn.Module) -> None:
        super().__init__()
        self.network = network
        self.calls = self.steps = 0

    def forward(self, value: torch.Tensor, **recurrent: Any) -> Any:
        """Return the scaled predictions and, for a recurrent network, its own hidden states."""
        self.calls += 1
        self.steps += value.shape[:-3].numel()
        output = self.network(value / 100.0, **recurrent)
        return 0.01 * output if isinstance(output, torch.Tensor) else (0.01 * output[0], output[1])


def _parts(kind: str, *, stride: int = 1) -> tuple[TransientTrainingAdapter, Any, _CountedNetwork]:
    """Return the adapter, the data and physics loss of the grid of every ``stride``-th node and the network, the same for every stride."""
    raw = configs.transient_config(model_kind=kind)
    raw["data"]["time_steps_h"] = list(_STEPS_H)
    # Without a warm-up the physics weights hold from the first update on.
    raw["training"]["start_state_noise"], raw["loss"]["physics"] = 0.5, configs.transient_physics(warmup_share=0.0)
    config = configs.resolve(raw)
    noise = StartStateNoise(strength=0.5, increment_std=dict.fromkeys(_STEPS_H, (0.4, 0.01, 3.0, 2.0)), seed=7)
    scaling = transient_scaling(spatial_view(_SHAPE), state_std=2.0, horizon=20.0)
    adapter = build_transient_training_adapter(config, scaling=scaling, device=_CPU, start_noise=noise)
    loss: Any = learning.losses.factory.build_training_loss(config, grid_spacing=(0.01 * stride, 0.02 * stride), fixed_values=_FIXED)
    loss.set_scaling(scaling)
    torch.manual_seed(3)
    return adapter, loss, _CountedNetwork(learning.models.factory.build_model(config, device=_CPU))


def _update(kind: str, part: Any, memory_batch: int) -> tuple[dict[str, Any], list[torch.Tensor], _CountedNetwork]:
    """Return the telemetry, the gradients and the counting network of one update over all eight trajectories, the last one cut, or pairs."""
    adapter, loss, model = _parts(kind)
    dataset: Any = _Trajectories() if adapter.recurrent else _Pairs()
    sampler = training_loaders._unit_sampler(dataset, units_per_update=8, memory_batch=memory_batch, seed=3, mirror=True)
    sampler.begin_epoch(0)
    loader = training_loaders._loader(dataset, factory.LoaderSettings(), sampler=sampler, loader_seed=0, worker_seed=0)
    optimizer, gradients = SGD(model.parameters(), lr=1e-3), []
    optimizer.register_step_pre_hook(lambda *_: gradients.extend(value.grad.clone() for value in model.parameters() if value.grad is not None))
    total = sum(calls for _, calls in dataset.item_unit_keys()) - (2 if adapter.recurrent else 0)
    budget = learning.training.budget.TrainingBudget(unit="supervised_transitions", total=total)
    trained = learning.training.loop.TrainingPart(part, 0, total, loader)
    values = learning.training.loop.train_update_groups(model, trained, optimizer, loss, _CPU, adapter, budget=budget, adapter=adapter)
    (group,) = sampler._planned
    assert any(length < calls for length, (_, calls) in zip(group.lengths, group.keys, strict=True)) == adapter.recurrent  # type: ignore[misc]
    assert len({group.keys[position][0] for position in group.microbatches[0]}) == (1 if adapter.recurrent else min(memory_batch, 2))  # type: ignore[index]
    assert set(group.mirrored) == {True, False}
    assert (values["divergence"], budget.supervised_transitions) == (None, total)
    return values, gradients, model


@pytest.mark.parametrize(("kind", "part"), [("rno", "normal"), ("rno", "rollout"), ("urno", "normal"), ("urno", "rollout"), ("fno", "normal")])
def test_units_computed_together_train_like_units_computed_alone(kind: str, part: Any) -> None:
    """
    Units at two model steps, one at a time and up to four together, with noise in the normal part, mirroring and physics.

    The recurrent networks train trajectories of 1 to 11 calls, those of one step together; the FNO one-step pairs of both steps.
    """
    alone, alone_gradients, alone_model = _update(kind, part, 1)
    together, together_gradients, together_model = _update(kind, part, 4)

    assert (alone["train/microbatches"], together["train/microbatches"]) == (8.0, 2.0)
    assert alone["train/loss_boundary"] > 0.0
    compared = [name for name, value in alone.items() if isinstance(value, float) and not name.startswith("system/") and name != "train/microbatches"]
    assert {name: together[name] for name in compared} == pytest.approx({name: alone[name] for name in compared}, rel=1e-5)
    # The counts are exact, and every computed step is a counted transition: nothing runs over padding.
    assert together["train/forward_transitions"] == alone["train/forward_transitions"]
    assert together_model.steps == alone_model.steps == alone["train/forward_transitions"]
    # A stateless network computes all transitions of a teacher-forced microbatch in one call.
    assert together_model.calls < alone_model.calls
    # The gradient of a gate's one scalar bias sums terms that nearly cancel: a last-digit change of the weights moves it by 9e-5.
    for value, expected in zip(together_gradients, alone_gradients, strict=True):
        assert float((value - expected).abs().max()) <= 1e-4 * float(expected.abs().max())


def _unit_losses(kind: str, part: Any, grids: tuple[int, ...], *, run_grid: int = 1) -> list[dict[str, float]]:
    """Return the loss components of three trajectories of 3, 5 and 3 calls, each on its grid, computed one after another by one network."""
    adapter, loss, model = _parts(kind, stride=run_grid)
    dataset, items = _Trajectories(), (0, 2, 0)
    keys = tuple(dataset.item_unit_keys()[item] for item in items)
    group = UnitGroup(
        items=items,
        keys=keys,
        lengths=tuple(calls for _, calls in keys),
        size=3,
        weights=(1.0,) * 3,
        cases=items,
        microbatches=((0,), (1,), (2,)),
        mirrored=(True, False, False),
        grids=grids,
        run_grid=run_grid,
    )
    adapter.begin_group(group, self_fed=part == "rollout")
    losses = []
    for positions, pair in zip(group.microbatches, zip(items, grids, strict=True), strict=True):
        windows = [share.components for share in adapter.unit_losses(model, default_collate([dataset[pair]]), loss, positions=positions)]
        losses.append({name: sum(float(window[name]) for window in windows) for name in windows[0]})
    return losses


@pytest.mark.parametrize("part", ["normal", "rollout"])
@pytest.mark.parametrize("kind", ["fno", "uno", "rno", "urno"])
def test_a_unit_on_a_coarser_grid_trains_like_a_run_on_that_grid(kind: str, part: Any) -> None:
    """Every second node, then every node, then every second again: each unit has the data and physics loss of a run whose one grid it is."""
    fine, coarse = (_unit_losses(kind, part, (grid,) * 3, run_grid=grid) for grid in (1, 2))
    mixed = _unit_losses(kind, part, (2, 1, 2))
    assert all(coarse[0][name] != pytest.approx(fine[0][name], rel=1e-3) for name in ("data", "heat", "boundary"))
    for unit, expected in zip(mixed, (coarse[0], fine[1], coarse[2]), strict=True):
        assert unit == pytest.approx(expected, rel=1e-5, abs=0.0)
