"""Protect the training shares and evaluation views of the transient adapter.

Responsibilities:
  - Check that checkpoints are selected on whole autonomous trajectories, and that a finite rollout whose
    standardized final state overflows is an incomplete case
  - Check that the teacher-forced state loss equals the group-weighted Train-scaled increment error
  - Check RNO training on consecutive trajectory windows with a rest window, truncated gradients and warm starts of the
    self-fed windows
  - Check that every physics-loss call receives the stored start times of exactly its transitions, in later windows and in
    a unit that the end of a part cut
  - Check that a self-fed update steps alike for any memory split
  - Check that a part commits exactly its supervised transitions: single pairs, windows of mixed steps, trajectories
  - Check that a divergence, in the first group of a stretch or a later one, leaves no draw of the failed group
  - Check that RNO windows convert hours to calls of each unit's step and that a microbatch's dt must match it
  - Check that validation views carry the trained step of every row

Design principles:
  - Identity tensorizers and one-parameter networks make every window's states and shares computable by hand

This module does NOT:
  - Plan update groups or execute training campaigns
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from support.synthetic_task import UnitItems
from torch.optim.sgd import SGD
from torch.utils.data import DataLoader

from src import domain, learning
from src.datasets.runtime.dataset_runtime_units import UnitGroup, UnitSampler
from src.learning.transient import learning_transient_adapter as adapter_module
from src.learning.transient.learning_transient_adapter import TransientTrainingAdapter
from src.learning.transient.learning_transient_rollout import self_fed_rollout, teacher_forced_rollout
from src.learning.transient.learning_transient_tensorizer import TransientBatch


def _adapter(tensorizer: Any, *, model_kind: str = "fno", time_steps_h: tuple[float, ...] = (1.0,)) -> Any:
    """Return an adapter with self-fed windows of two hours; a recurrent kind trains windows of four hours in the normal part."""
    return TransientTrainingAdapter(
        tensorizer=tensorizer,
        model_kind=model_kind,
        time_steps_h=time_steps_h,
        rollout_length_h=2.0,
        memory_window_h=4.0 if model_kind in {"rno", "urno"} else None,
    )


def _group(counts: tuple[int, ...], *, steps_h: tuple[float, ...] | None = None, length: int | None = None, split: bool = False) -> UnitGroup:
    """Return one update group of equally weighted units, hourly by default, trained whole or up to ``length``, as one microbatch or one per unit."""
    positions = tuple(range(len(counts)))
    return UnitGroup(
        items=positions,
        keys=tuple(zip(steps_h or (1.0,) * len(counts), counts, strict=True)),
        lengths=tuple(length or count for count in counts),
        size=len(counts),
        weights=(1.0,) * len(counts),
        cases=positions,
        microbatches=tuple((position,) for position in positions) if split else (positions,),
    )


class _UnitMSE(torch.nn.Module):
    """Return the mean squared state error of every unit as its total."""

    def unit_components(self, prediction: torch.Tensor, *, y: torch.Tensor, x: object = None, **_evidence: object) -> dict[str, torch.Tensor]:
        """Return ``total`` per unit of ``[U, L, C, H, W]`` states; ``x`` is unused."""
        del x
        return {"total": (prediction - y).square().flatten(1).mean(dim=1)}


_STATE_MEAN = torch.tensor((300.0, 0.5, 0.1, 0.2), dtype=torch.float64).view(4, 1, 1)
_STATE_SCALE = torch.tensor((2.0, 0.5, 4.0, 8.0), dtype=torch.float64).view(4, 1, 1)


@dataclass(frozen=True)
class _StateScales:
    """Expose Train state channel names and scales as the scaling's state group."""

    names: tuple[str, ...]
    scale: torch.Tensor

    def group(self, name: str) -> _StateScales:
        """Return the state group."""
        assert name == "state"
        return self


class _TanhOperator(torch.nn.Module):
    """Predict one bounded, input-dependent scaled increment per state channel."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return 0.3 * torch.tanh(value[:, :4]) + 0.1


def test_the_teacher_forced_state_loss_is_the_group_weighted_train_scaled_increment_mse() -> None:
    """
    Train one teacher-forced step with the run's transient loss on Train-scaled reconstructed states.

    Each prediction adds its increment to the stored current state, so the Train-scaled state error
    equals the predicted scaled increment minus the stored increment over the Train scale; the
    centring cancels and the loss is the group-weighted MSE of those increment errors.
    """
    task = domain.tasks.registry.get_task("transient_drying")
    loss = learning.losses.factory.build_training_loss({"task": task.id, "loss": {"data": {"weight": 1.0}, "physics": {"enabled": False}}})
    assert isinstance(loss, learning.losses.transient.TransientStateLoss)
    loss.set_scaling(_StateScales(task.metric_names, _STATE_SCALE.flatten()))
    adapter = _adapter(
        SimpleNamespace(
            scaling=SimpleNamespace(device=torch.device("cpu"), encode_state=lambda value: (value - _STATE_MEAN) / _STATE_SCALE),
            nonnegative_water=False,
            reconstruct_next_state_diagnostic=lambda state, delta: (state + delta * _STATE_SCALE, delta * _STATE_SCALE),
            assemble_step=lambda state, *_args: state,
            tensorize=lambda raw: raw["batch"],
        )
    )
    stored = _STATE_MEAN + _STATE_SCALE * torch.arange(2 * 4 * 4 * 2 * 3, dtype=torch.float64).view(2, 4, 4, 2, 3).sin()
    batch = _stored_batch(stored)
    model = _TanhOperator()
    adapter.begin_group(_group((3, 3)), self_fed=False)
    (share,) = adapter.unit_losses(model, {"batch": batch}, loss, positions=(0, 1))
    scaled_delta = torch.stack([model(stored[:, index]) for index in range(batch.rollout_length)], dim=1)
    increment_error = scaled_delta - (stored[:, 1:] - stored[:, :-1]) / _STATE_SCALE
    field_mse = increment_error.square().movedim(2, 1).reshape(2, 4, -1).mean(dim=2)
    expected = {term.id: term.weight * field_mse[:, task.metric_names.index(term.fields[0])] for term in task.error_terms}
    assert torch.allclose(share.components["total"], torch.stack(tuple(expected.values())).sum(dim=0), rtol=1e-12)
    for name, value in expected.items():
        assert torch.allclose(share.components[f"data_{name}"], value, rtol=1e-12)
    assert (share.supervised_transitions, share.forward_transitions) == (6, 6)


class _StateRNO(torch.nn.Module):
    """Accumulate weighted inputs in a one-layer tensor state; each prediction is the new state."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, value: torch.Tensor, *, init_hidden_states: object | None, return_hidden_states: bool, keep_states_padded: bool) -> Any:
        assert return_hidden_states is True
        assert keep_states_padded is True
        states = (value[:, :, :4] * self.weight).cumsum(dim=1)
        if init_hidden_states is not None:
            states = states + init_hidden_states[0].unsqueeze(1)  # type: ignore[index]
        return states, [states[:, -1]]


def _stored_batch(stored: torch.Tensor) -> TransientBatch:
    """Build reference trajectories over stored states ``[B, L + 1, 4, H, W]``."""
    batch_size, length = stored.shape[0], stored.shape[1] - 1
    scalars = torch.zeros(batch_size, 8, dtype=stored.dtype)
    scalars[:, 0] = torch.arange(batch_size)
    return TransientBatch(
        state=stored[:, 0],
        next_state=stored[:, 1:],
        static=torch.zeros(batch_size, 7, 1, 1, dtype=stored.dtype),
        boundary=torch.zeros(batch_size, length, 7, dtype=stored.dtype),
        scalars=scalars,
        t_n=torch.arange(length, dtype=stored.dtype).expand(batch_size, -1),
        t_n_plus_1=torch.arange(1, length + 1, dtype=stored.dtype).expand(batch_size, -1),
        dt=torch.ones(batch_size, length, dtype=stored.dtype),
    )


def _trajectory_batch(batch_size: int = 2, length: int = 6, increments: torch.Tensor | None = None) -> TransientBatch:
    """Build reference trajectories from zero with the given (default unit) increments; scalar 0 numbers the samples."""
    steps = torch.ones(batch_size, length, 4, 1, 1) if increments is None else increments[:, :, None, None, None].expand(-1, -1, 4, 1, 1)
    state = torch.zeros(batch_size, 1, 4, 1, 1)
    return _stored_batch(torch.cat((state, steps.cumsum(dim=1)), dim=1))


def _identity_adapter(model_kind: str = "rno", time_steps_h: tuple[float, ...] = (1.0,)) -> Any:
    """Return an adapter with an identity tensorizer."""
    tensorizer = SimpleNamespace(
        scaling=SimpleNamespace(device=torch.device("cpu"), encode_state=lambda value: value, encode_delta=lambda value: value),
        nonnegative_water=False,
        reconstruct_next_state_diagnostic=lambda state, delta: (state + delta, delta),
        assemble_step=lambda state, *_args: torch.cat((state, torch.ones_like(state[:, :1])), dim=1),
        tensorize=lambda raw: raw["batch"],
    )
    return _adapter(tensorizer, model_kind=model_kind, time_steps_h=time_steps_h)


@pytest.mark.parametrize("model_kind", ["rno", "urno"])
def test_a_recurrent_model_trains_consecutive_windows_with_the_carried_state(model_kind: str) -> None:
    """
    Cut a six-step trajectory into a four-step window and a two-step rest window.

    The second window's carried state equals one teacher-forced pass from hour 0, and
    each window's share is its transition fraction of the unit's mean loss.
    """
    adapter = _identity_adapter(model_kind)
    model = _StateRNO()
    batch = _trajectory_batch()
    adapter.begin_group(_group((6, 6)), self_fed=False)
    shares = list(adapter.unit_losses(model, {"batch": batch}, _UnitMSE(), positions=(0, 1)))
    full = teacher_forced_rollout(model, batch, adapter.tensorizer, model_kind=model_kind)

    assert [share.supervised_transitions for share in shares] == [8, 4]
    for share, (start, length) in zip(shares, ((0, 4), (4, 2)), strict=True):
        window_error = full.normalized_prediction[:, start : start + length] - batch.next_state[:, start : start + length]
        assert torch.allclose(share.components["total"], length / 6 * window_error.square().flatten(1).mean(dim=1))


@pytest.mark.parametrize("model_kind", ["fno", "rno", "urno"])
def test_a_model_is_selected_on_the_whole_autonomous_trajectory(model_kind: str) -> None:
    """Validation rolls out all six steps from the start, never from the reference states."""
    adapter = _identity_adapter(model_kind)
    model = _TanhOperator() if model_kind == "fno" else _StateRNO()
    batch = _trajectory_batch()
    views = adapter.evaluation_step(model, batch)
    full = teacher_forced_rollout(model, batch, adapter.tensorizer, model_kind=model_kind)
    autonomous = self_fed_rollout(model, batch, adapter.tensorizer, model_kind=model_kind)
    assert views.sample_count == 2
    assert views.case_complete.tolist() == [True, True]
    assert torch.allclose(views.physical_prediction, autonomous.physical_prediction)
    assert not torch.allclose(views.physical_prediction, full.physical_prediction)


class _FlaggedIncrement(torch.nn.Module):
    """Predict the scaled increment 2e38 in every state channel of the rows whose fifth input channel is 1, none where it is 0."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return 2.0e38 * value[:, 4:5].expand(-1, 4, -1, -1)


def test_a_finite_rollout_whose_standardized_final_state_overflows_is_an_incomplete_case() -> None:
    """
    With a Train scale of 1e-7, two increments of 2e38 leave case 0 at the finite states 2e31 and 4e31.

    The first state standardizes to 2e38 and is fed back; the final one overflows float32 when standardized,
    so case 0 is incomplete although its physical rollout is finite, and case 1, without increments, is complete.
    """
    scale = 1.0e-7
    # The input flags case 0 (sample number 0) only.
    adapter = _adapter(
        SimpleNamespace(
            scaling=SimpleNamespace(device=torch.device("cpu"), encode_state=lambda value: value / scale),
            nonnegative_water=False,
            assemble_step=lambda state, _static, _boundary, scalars, _time, _dt: torch.cat(
                (state / scale, (1.0 - scalars[:, :1]).view(-1, 1, 1, 1)), dim=1
            ),
            reconstruct_next_state_diagnostic=lambda state, delta: (state + delta * scale, delta * scale),
        )
    )

    views = adapter.evaluation_step(_FlaggedIncrement(), _trajectory_batch(length=2, increments=torch.zeros(2, 2)))

    assert views.physical_prediction.isfinite().all()
    assert views.physical_prediction[0, :, 0, 0, 0].tolist() == pytest.approx([2.0e31, 4.0e31], rel=1e-6)
    assert views.case_complete.tolist() == [False, True]


def _window_loss_and_gradient(carried: float, weight: float, cumulative_inputs: tuple[float, ...]) -> tuple[float, float]:
    """
    Return the unit-increment MSE of the outputs ``carried + weight * cumulative_input`` and its derivative in ``weight``.

    Under teacher forcing with identity scaling, the state error of each transition is this increment error.
    """
    residuals = [carried + weight * value - 1.0 for value in cumulative_inputs]
    loss = sum(residual**2 for residual in residuals) / len(residuals)
    gradient = 2.0 * sum(value * residual for value, residual in zip(cumulative_inputs, residuals, strict=True)) / len(residuals)
    return loss, gradient


def test_rno_windows_consumed_like_the_training_loop_stop_gradients_at_the_boundary() -> None:
    """Backpropagate each lazily yielded window before the next; the carried state keeps no graph of the previous window."""
    adapter = _identity_adapter()
    model = _StateRNO()
    weight = model.weight.item()
    losses: list[float] = []
    gradients: list[float] = []
    adapter.begin_group(_group((6,)), self_fed=False)
    for share in adapter.unit_losses(model, {"batch": _trajectory_batch(batch_size=1)}, _UnitMSE(), positions=(0,)):
        total = share.components["total"].sum()
        losses.append(total.item())
        total.backward()
        gradient = model.weight.grad
        assert gradient is not None
        gradients.append(gradient.item())
        model.weight.grad = None

    # Reference inputs are 0..5, so the states of the first window are w * (0, 1, 3, 6) and the carried state after four
    # steps is the constant w * (0 + 1 + 2 + 3). The rest window adds w * (4, 9); its gradient is the direct term only,
    # whereas an untruncated carry would add the first window's d(state)/dw = 6. Shares weigh each window by 4/6 and 2/6.
    first_loss, first_gradient = _window_loss_and_gradient(0.0, weight, (0.0, 1.0, 3.0, 6.0))
    second_loss, second_gradient = _window_loss_and_gradient(6.0 * weight, weight, (4.0, 9.0))
    assert losses == pytest.approx([4 / 6 * first_loss, 2 / 6 * second_loss], rel=1e-5)
    assert gradients == pytest.approx([4 / 6 * first_gradient, 2 / 6 * second_gradient], rel=1e-5)


class _RecordingPhysicsLoss(torch.nn.Module):
    """Record the stored start times each physics-loss call receives and return the unit state MSE as its total."""

    physics_enabled = True

    def __init__(self) -> None:
        super().__init__()
        self.start_hours: list[list[list[float]]] = []

    def unit_components(self, prediction: torch.Tensor, *, y: torch.Tensor, x: Any = None, **_evidence: object) -> dict[str, torch.Tensor]:
        """Record ``x.start_hours`` and return ``total`` per unit of ``[U, L, C, H, W]`` states."""
        self.start_hours.append(x.start_hours.tolist())
        return {"total": (prediction - y).square().flatten(1).mean(dim=1)}


@pytest.mark.parametrize(
    ("self_fed", "model_kind", "length", "expected"),
    [
        # The normal part trains the windows (0, 4) and (4, 2) of each six-step trajectory, the rollout part (0, 2), (2, 2) and (4, 2).
        (False, "rno", None, [[[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0]], [[4.0, 5.0], [14.0, 15.0]]]),
        (True, "rno", None, [[[0.0, 1.0], [10.0, 11.0]], [[2.0, 3.0], [12.0, 13.0]], [[4.0, 5.0], [14.0, 15.0]]]),
        # The end of a part leaves a unit its first three transitions.
        (True, "fno", 3, [[[0.0, 1.0], [10.0, 11.0]], [[2.0], [12.0]]]),
    ],
    ids=["memory-windows", "rollout-windows", "cut-unit"],
)
def test_every_physics_loss_call_receives_the_stored_start_times_of_its_own_transitions(
    self_fed: bool, model_kind: str, length: int | None, expected: list[list[list[float]]]
) -> None:
    """A window that starts later in the trajectory hands the loss the t_n of exactly the transitions it evaluates."""
    adapter = _identity_adapter(model_kind)
    batch = _trajectory_batch()
    # Unit 0 starts at 0 h and unit 1 at 10 h, so every row and every slice carries its own times.
    times = torch.arange(batch.rollout_length, dtype=batch.t_n.dtype) + 10.0 * torch.arange(batch.batch_size, dtype=batch.t_n.dtype)[:, None]
    batch = replace(batch, t_n=times, t_n_plus_1=times + 1.0)
    adapter.begin_group(_group((6, 6), length=length), self_fed=self_fed)
    loss = _RecordingPhysicsLoss()

    list(adapter.unit_losses(_TanhOperator() if model_kind == "fno" else _StateRNO(), {"batch": batch}, loss, positions=(0, 1)))

    assert loss.start_hours == expected


# Every field a stored batch of equal lengths fills; only a normal part with noise adds perturbed start states.
_STORED_FIELDS = tuple(field.name for field in fields(TransientBatch) if field.name not in {"start_states", "transitions"})


def _collate_units(items: list[dict[str, TransientBatch]]) -> dict[str, TransientBatch]:
    """Stack single-unit transient batches into one microbatch."""
    parts = [item["batch"] for item in items]
    return {"batch": TransientBatch(**{name: torch.cat([getattr(part, name) for part in parts]) for name in _STORED_FIELDS})}


def _rno_epoch(part: Any, adapter: Any, loss: torch.nn.Module, *, units_per_update: int, memory_batch: int) -> tuple[dict[str, Any], float]:
    """Train one RNO epoch of two trajectories without a validation point inside; return its telemetry and the new weight."""
    batch = _trajectory_batch(2, 6, torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]]))
    items: Any = [{"batch": TransientBatch(**{name: getattr(batch, name)[row : row + 1] for name in _STORED_FIELDS})} for row in range(2)]
    sampler = UnitSampler(
        unit_kind="trajectory",
        cases=(0, 1),
        keys=((1.0, 6), (1.0, 6)),
        units_per_update=units_per_update,
        memory_batch=memory_batch,
        seed=0,
        transitions=(6, 6),
    )
    sampler.begin_epoch(0)
    model = _StateRNO()
    loader = DataLoader(UnitItems(items), batch_sampler=sampler, collate_fn=_collate_units)
    values = learning.training.loop.train_update_groups(
        model,
        learning.training.loop.TrainingPart(part, 0, 1000, loader),
        SGD(model.parameters(), lr=0.01),
        loss,
        torch.device("cpu"),
        adapter,
        budget=learning.training.budget.TrainingBudget(unit="supervised_transitions", total=1000),
        adapter=adapter,
    )
    return values, model.weight.item()


class _DivergingUnitMSE(_UnitMSE):
    """Turn non-finite after ``finite_calls`` calls; a trajectory of two windows makes two."""

    def __init__(self, finite_calls: int) -> None:
        super().__init__()
        self.finite_calls = finite_calls

    def unit_components(self, prediction: torch.Tensor, *, y: torch.Tensor, x: object = None, **_evidence: object) -> dict[str, torch.Tensor]:
        """Return the unit state error, NaN once the finite calls are used up."""
        self.finite_calls -= 1
        total = super().unit_components(prediction, y=y, x=x)["total"]
        return {"total": total if self.finite_calls >= 0 else total * torch.nan}


class _DrawingNoise:
    """Draw one seed per unit from a persisted generator like the start-state noise, and leave every state unchanged."""

    def __init__(self) -> None:
        self.generator = torch.Generator().manual_seed(3)

    def draw(self, units: int) -> tuple[int, ...]:
        """Advance the generator by one seed per unit."""
        return tuple(torch.randint(2**31, (units,), generator=self.generator).tolist())

    def perturb(self, states: torch.Tensor, **_options: Any) -> torch.Tensor:
        """Return the stored start states."""
        return states


@pytest.mark.parametrize("committed", [0, 1], ids=["in-the-first-group", "in-a-later-group"])
def test_a_divergence_returns_the_adapter_to_its_last_committed_group(committed: int) -> None:
    """A group draws its noise seeds before its loss turns non-finite; the adapter then holds the draws of the committed groups alone."""
    adapter = _identity_adapter()
    adapter.start_noise, expected = _DrawingNoise(), _DrawingNoise()
    values, _weight = _rno_epoch("normal", adapter, _DivergingUnitMSE(2 * committed), units_per_update=1, memory_batch=1)
    for _ in range(committed):
        expected.draw(1)

    assert (values["optimizer_steps"], "non-finite" in values["divergence"]) == (committed, True)
    assert torch.equal(adapter.start_noise.generator.get_state(), expected.generator.get_state())


def test_a_self_fed_rno_update_does_not_depend_on_the_memory_split() -> None:
    """The windows are fixed before the split, so 1 x 2 and 2 x 1 microbatches step alike."""
    split, whole = (_rno_epoch("rollout", _identity_adapter(), _UnitMSE(), units_per_update=2, memory_batch=size) for size in (1, 2))
    assert split[0]["train/updates"] == whole[0]["train/updates"] == 1.0
    assert split[1] == pytest.approx(whole[1], rel=1e-6)  # float32 sums of two orders
    assert split[1] != 0.5


@pytest.mark.parametrize(
    ("part", "model_kind", "chains", "units_per_update", "total", "updates"),
    [
        # Single pairs: ten make two updates of 4, and the two left over open the second epoch with two of 4 and the pair left.
        pytest.param("normal", "fno", ((1.0, 1),) * 10, 4, 17, 5, id="fno-pairs"),
        # Six hourly and seven half-hourly calls make one update each, and the second epoch another and the first of the last one's.
        pytest.param("rollout", "uno", ((1.0, 6), (0.5, 7)), 5, 22, 4, id="uno-windows-of-mixed-steps"),
        # The second epoch's update holds one whole trajectory and the first three calls of the other.
        pytest.param("rollout", "rno", ((1.0, 6), (1.0, 6)), 2, 21, 2, id="rno-cut-trajectory"),
    ],
)
def test_a_part_commits_exactly_its_supervised_transitions(
    part: Any, model_kind: str, chains: tuple[tuple[float, int], ...], units_per_update: int, total: int, updates: int
) -> None:
    """The training loop's groups supervise exactly the part's length over several epochs."""
    adapter = _identity_adapter(model_kind, (0.5, 1.0))
    items: Any = []
    for step_h, length in chains:
        chain = _trajectory_batch(batch_size=1, length=length)
        items.append({"batch": replace(chain, dt=step_h * chain.dt)})
    sampler = UnitSampler(
        unit_kind="trajectory" if model_kind == "rno" else "transition",
        cases=range(len(chains)),
        keys=chains,
        units_per_update=units_per_update,
        memory_batch=4,
        seed=0,
        transitions=[length for _, length in chains],
    )
    model = _StateRNO() if model_kind == "rno" else torch.nn.Conv2d(5, 4, 1)
    loader = DataLoader(UnitItems(items), batch_sampler=sampler, collate_fn=_collate_units)
    trained = learning.training.loop.TrainingPart(part, 0, total, loader)
    budget = learning.training.budget.TrainingBudget(unit="supervised_transitions", total=total)
    epoch = steps = 0
    while not budget.complete:
        sampler.begin_epoch(epoch)
        while not budget.complete and sampler.groups(budget.remaining):
            values = learning.training.loop.train_update_groups(
                model, trained, SGD(model.parameters(), lr=1.0e-4), _UnitMSE(), torch.device("cpu"), adapter, budget=budget, adapter=adapter
            )
            steps += values["optimizer_steps"]
            if budget.validation_due:
                budget.record_validation()
        epoch += 1

    assert (epoch, budget.supervised_transitions, steps) == (2, total, updates)


def test_rno_windows_are_hours_converted_to_calls_of_each_unit_step() -> None:
    """A four-hour window spans eight calls of a half-hour chain and four of an hourly one; a microbatch's dt must match its step."""
    adapter = _identity_adapter(time_steps_h=(0.5, 1.0))
    adapter.begin_group(_group((12, 6), steps_h=(0.5, 1.0), split=True), self_fed=False)
    assert adapter._group_windows == (((0, 8), (8, 4)), ((0, 4), (4, 2)))
    with pytest.raises(ValueError, match="of the same windows"):
        list(adapter.unit_losses(_StateRNO(), {"batch": _trajectory_batch(length=12)}, _UnitMSE(), positions=(0, 1)))

    with pytest.raises(ValueError, match=r"dt disagrees with the steps \[0\.5\] h"):
        list(adapter.unit_losses(_StateRNO(), {"batch": _trajectory_batch(batch_size=1, length=12)}, _UnitMSE(), positions=(0,)))


def test_evaluation_views_carry_the_trained_step_of_every_row() -> None:
    """Rows of a 0.1 h and an hourly chain report the configured steps, not the float32 dt; a row of another step is refused."""
    adapter = _identity_adapter(time_steps_h=(0.1, 1.0))
    batch = _trajectory_batch(length=4)
    batch.dt[0] = 0.1

    assert adapter.evaluation_step(_StateRNO(), batch).time_steps_h == (0.1, 1.0)
    batch.dt[1] = 0.25
    with pytest.raises(ValueError, match="none of the trained steps"):
        adapter.evaluation_step(_StateRNO(), batch)


def test_self_fed_rno_windows_start_from_the_detached_state_of_the_stored_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every window starts from the hidden state teacher forcing builds over the stored states before it, which carries no gradient."""
    adapter, model = _identity_adapter(), _StateRNO()
    started: list[torch.Tensor | None] = []

    def recording_self_fed(*args: Any, initial_hidden: Any = None, **options: Any) -> Any:
        started.append(None if initial_hidden is None else initial_hidden[0])
        return self_fed_rollout(*args, initial_hidden=initial_hidden, **options)

    monkeypatch.setattr(adapter_module, "self_fed_rollout", recording_self_fed)
    increments = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 1.0, 4.0, 3.0, 6.0]])
    adapter.begin_group(_group((5, 5)), self_fed=True)
    shares = list(adapter.unit_losses(model, {"batch": _trajectory_batch(2, 5, increments)}, _UnitMSE(), positions=(0, 1)))

    # A window's calls are self-fed for the loss and, where a window follows, teacher-forced for its start state.
    assert [(share.supervised_transitions, share.forward_transitions) for share in shares] == [(4, 8), (4, 8), (2, 2)]
    assert started[0] is None
    # The stored states sum the increments, and the state sums the weighted stored states before the window.
    stored = torch.cat((torch.zeros(2, 1), increments.cumsum(dim=1)), dim=1)
    for start, state in zip((2, 4), started[1:], strict=True):
        assert state is not None
        assert not state.requires_grad
        torch.testing.assert_close(state[:, 0, 0, 0], model.weight.detach() * stored[:, :start].sum(dim=1))
