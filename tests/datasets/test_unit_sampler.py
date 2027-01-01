"""Protect the resumable unit sampler that both tasks draw their optimizer updates from.

Responsibilities:
  - Check that an update closes on one grid with the item that brings it to k units, that no item is cut, and that the items
    left over open the next epoch with their marks, so every item trains once per drawn order
  - Check that microbatches hold one count of model calls, whatever the step, or whole trajectories of one step
  - Check that the transition weights give every case the same weight and every step its share, as pairs, windows and chains
  - Check that a training part ends exactly at the remaining transitions and cuts only its last item
  - Check that a mid-epoch state reproduces the remaining updates and the next epoch exactly and that foreign states are refused
  - Check that the sampler of the next part continues the generator stream, the epoch count and the seen cases in an order of its own
  - Check that the mirror decisions, grids and step draws follow the drawn item, not the grouping, with the configured shares
  - Check the count of distinct cases the committed updates cover

Design principles:
  - Synthetic unit lists only; no Dataset, loader or model

This module does NOT:
  - Test loss reduction over a group; the training-loop tests own it
"""

from __future__ import annotations

from collections import Counter, defaultdict

import pytest
import torch

from src.datasets.runtime import dataset_runtime_units as units

_CASES = (0, 0, 1, 1, 2)
# Case 1's windows have case 0's call count at another model step.
_KEYS = ((1.0, 4), (1.0, 4), (0.25, 4), (0.25, 4), (1.0, 3))
_CALLS = tuple(calls for _step, calls in _KEYS)
_TOTAL = sum(_CALLS)
_ENDLESS = 10**6


def _sampler(
    kind: units.UnitKind = "transition",
    *,
    seed: int = 3,
    memory_batch: int = 2,
    units_per_update: int = 5,
    mirror: bool = False,
    coarse_shares: dict[int, float] | None = None,
    time_step_shares: dict[float, float] | None = None,
) -> units.UnitSampler:
    """Return a sampler over five windows or trajectories of three cases (8, 8 and 3 transitions) with three keys."""
    return units.UnitSampler(
        unit_kind=kind,
        cases=_CASES,
        keys=_KEYS,
        units_per_update=units_per_update,
        memory_batch=memory_batch,
        seed=seed,
        transitions=_CALLS,
        mirror=mirror,
        coarse_shares=coarse_shares,
        time_step_shares=time_step_shares,
    )


def _drain(sampler: units.UnitSampler) -> tuple[units.UnitGroup, ...]:
    """Commit and return every remaining group of the current epoch."""
    groups = sampler.groups(_ENDLESS)
    for group in groups:
        sampler.advance(group)
    assert not sampler.groups(_ENDLESS)
    return groups


@pytest.mark.parametrize(("kind", "k"), [("transition", 5), ("trajectory", 2)])
def test_whole_items_fill_updates_of_one_grid_and_the_rest_opens_the_next_epoch(kind: units.UnitKind, k: int) -> None:
    """Three epochs train every item three times but for those the last one leaves over, each with the marks of its own draw."""
    sampler = _sampler(kind, units_per_update=k, mirror=True, coarse_shares={2: 0.5})
    trained: Counter[int] = Counter()
    weights: defaultdict[object, float] = defaultdict(float)
    rest: list[tuple[int, bool, int]] = []
    draws = 0
    for epoch in range(3):
        sampler.begin_epoch(epoch)
        assert sampler.order[: len(rest)] == rest
        draws += (len(sampler.order) - len(rest)) // len(_CASES)
        groups = _drain(sampler)
        assert groups
        for group in groups:
            assert len(set(group.grids)) == 1
            assert group.lengths == tuple(_CALLS[item] for item in group.items)
            own = group.lengths if kind == "transition" else (1,) * len(group.items)
            assert group.size == sum(own) >= k > sum(own[:-1])
            assert sorted(position for batch in group.microbatches for position in batch) == list(range(len(group.items)))
            for batch in group.microbatches:
                assert len(batch) <= 2
                assert len({_CALLS[group.items[p]] if kind == "transition" else _KEYS[group.items[p]][0] for p in batch}) == 1
            trained.update(group.items)
            for case, weight in zip(group.cases, group.weights, strict=True):
                weights[case] += weight
        rest = [sampler.order[position] for position in sampler._outside(len(groups))]
    trained.update(item for item, _, _ in rest)
    assert trained == dict.fromkeys(range(5), draws)
    # An epoch of 19 transitions or five trajectories gives every case a third of its units, a transition of case 2 the most.
    epoch_units = _TOTAL if kind == "transition" else 5
    for item, _, _ in rest:
        weights[_CASES[item]] += epoch_units / 3 * _CALLS[item] / (8, 8, 3)[_CASES[item]]
    assert weights == pytest.approx(dict.fromkeys(range(3), draws * epoch_units / 3))


def test_too_few_items_draw_further_orders_within_one_epoch() -> None:
    """Two Train cases with k = 8 make one update of four orders, so the updates of a training do not depend on its cases."""
    few = units.UnitSampler(unit_kind="case", cases=range(2), keys=None, units_per_update=8, memory_batch=8, seed=0)
    few.begin_epoch(0)
    assert ([Counter(group.items) for group in _drain(few)], few.epoch, len(few)) == ([{0: 4, 1: 4}], 0, 0)


@pytest.mark.parametrize("left", [1, 5, 7, _TOTAL - 1])
def test_the_last_group_ends_exactly_at_the_remaining_transitions(left: int) -> None:
    """Both kinds plan exactly the work left over as many epochs as it takes; only the last item is cut, to its first calls."""
    for kind in ("transition", "trajectory"):
        sampler = _sampler(kind, units_per_update=2, coarse_shares={2: 0.5})  # type: ignore[arg-type]
        lengths: list[tuple[int, int]] = []
        while work := left - sum(length for _, length in lengths):
            sampler.begin_epoch(sampler.epoch + 1)
            groups = sampler.groups(work)
            lengths += [pair for group in groups for pair in zip(group.items, group.lengths, strict=True)]
            for group in groups:
                sampler.advance(group)
        assert sum(length for _, length in lengths) == left
        assert all(length == _CALLS[item] for item, length in lengths[:-1])


@pytest.mark.parametrize(("count", "left_over"), [(23, 7), (26, 10)])
def test_the_items_no_grid_can_close_any_more_end_a_part_of_one_epoch_together(count: int, left_over: int) -> None:
    """A part as long as one order trains every case once, the last update from what is left on both grids, also when that is more than k."""
    sampler = units.UnitSampler(unit_kind="case", cases=range(count), keys=None, units_per_update=8, memory_batch=8, seed=2, coarse_shares={2: 0.5})
    sampler.begin_epoch(0)
    *_, last = groups = sampler.groups(count)
    assert sorted(item for group in groups for item in group.items) == list(range(count))
    assert (last.size, set(last.grids)) == (left_over, {1, 2})
    assert all(len({last.grids[position] for position in batch}) == 1 for batch in last.microbatches)
    # A validation right before that update does not end the epoch.
    for group in groups[:-1]:
        sampler.advance(group)
    assert sampler.groups(left_over) == (last,)


@pytest.mark.parametrize("kind", ["transition", "trajectory"])
def test_a_mid_epoch_state_reproduces_the_remaining_updates_and_rejects_foreign_states(kind: units.UnitKind) -> None:
    """A resume plans the rest of the epoch and the next one, carried items, marks and seen cases included, as the uninterrupted sampler."""
    options = {"units_per_update": 2, "mirror": True, "coarse_shares": {5: 0.3, 2: 0.4}, "time_step_shares": {1.0: 0.4, 0.25: 0.6}}
    reference = _sampler(kind, **options)  # type: ignore[arg-type]
    for epoch in range(2):
        reference.begin_epoch(epoch)
        _drain(reference)
    reference.begin_epoch(2)
    reference.advance(reference.groups(_ENDLESS)[0])
    state = reference.state_dict()

    resumed = _sampler(kind, seed=99, **options)  # type: ignore[arg-type]
    resumed.load_state_dict(state)
    resumed.begin_epoch(2)
    for epoch in (3, 4):
        assert _drain(resumed) == _drain(reference)
        assert resumed.seen_cases == reference.seen_cases
        for sampler in (reference, resumed):
            sampler.begin_epoch(epoch)
        assert resumed.state_dict() == reference.state_dict()

    old = {key: value for key, value in state.items() if key not in {"order", "committed"}} | {"permutation": [0, 1, 2, 3, 4], "cursor": 5}
    with pytest.raises(ValueError, match="another update rule"):
        resumed.load_state_dict(old)
    with pytest.raises(ValueError, match="another unit kind"):
        _sampler(kind).load_state_dict(state)


def test_the_marks_follow_the_drawn_item_and_only_configured_ones_are_drawn() -> None:
    """Order, mirror decision and grid come from the generator in this sequence, whatever k and the memory batch."""
    stream = torch.Generator().manual_seed(3)
    order = torch.randperm(5, generator=stream).tolist()
    assert _begun().order == [(item, False, 1) for item in order]
    assert torch.equal(_begun().generator.get_state(), stream.get_state())
    mirrored = (torch.rand(5, generator=stream) < 0.5).tolist()
    draws = torch.rand(5, generator=stream, dtype=torch.float64).tolist()
    expected = list(zip(order, mirrored, [2 if draw < 0.4 else 5 if draw < 0.7 else 1 for draw in draws], strict=True))
    assert all(len({mark[index] for mark in expected}) > 1 for index in (1, 2))
    for options in ({"units_per_update": 3, "memory_batch": 4}, {"units_per_update": 2, "memory_batch": 1}):
        sampler = _begun(mirror=True, coarse_shares={5: 0.3, 2: 0.4}, **options)
        assert sampler.order[:5] == expected
        for group in sampler.groups(_ENDLESS):
            assert set(zip(group.items, group.mirrored, group.grids, strict=True)) <= set(sampler.order)
            assert group.mirrored_rows((0,)) == [0] * group.mirrored[0]
        planned = [(group.items[p], group.grids[p]) for group in sampler.groups(_ENDLESS) for batch in group.microbatches for p in batch]
        assert [pair for batch in sampler for pair in batch] == planned


def _begun(**options: object) -> units.UnitSampler:
    """Return a sampler with its first epoch begun."""
    sampler = _sampler(**options)  # type: ignore[arg-type]
    sampler.begin_epoch(0)
    return sampler


def test_the_shares_are_the_probabilities_of_the_grids_above_the_grid_of_the_run() -> None:
    """Of 4000 cases of a run on every second node a fifth train on every fifth, whose spacing is 2.5 times the run's."""
    mixed = units.UnitSampler(
        unit_kind="case", cases=range(4000), keys=None, units_per_update=16, memory_batch=16, seed=1, grid=2, coarse_shares={5: 0.2}
    )
    mixed.begin_epoch(0)
    grids = Counter(grid for _, _, grid in mixed.order)
    assert {grid: count / 4000 for grid, count in grids.items()} == pytest.approx({2: 0.8, 5: 0.2}, abs=0.03)
    assert {(group.grids[0], group.spacing_factor((0,))) for group in mixed.groups(_ENDLESS)} == {(2, 1.0), (5, 2.5)}


@pytest.mark.parametrize(("kind", "window"), [("transition", 1), ("transition", 4), ("trajectory", None)], ids=["pairs", "windows", "chains"])
def test_step_shares_split_the_transitions_and_keep_every_case_equal(kind: units.UnitKind, window: int | None) -> None:
    """Over many epochs 1 h and 4 h hold 20 and 80 % of the transitions and cases of 8, 40 and 4 h weigh the same, as pairs, windows and chains."""
    items: list[tuple[int, float, int]] = []  # case, step and transitions
    for case, hours in enumerate((8, 40, 4)):
        for step in (1, 4):
            chains = [calls for offset in range(step) if (calls := (hours - offset) // step)]
            items += [(case, float(step), min(window or calls, calls - start)) for calls in chains for start in range(0, calls, window or calls)]
    sampler = units.UnitSampler(
        unit_kind=kind,
        cases=[case for case, _, _ in items],
        keys=[(step, calls) for _, step, calls in items],
        units_per_update=4,
        memory_batch=4,
        seed=5,
        transitions=[calls for _, _, calls in items],
        time_step_shares={1.0: 0.2, 4.0: 0.8},
    )
    trained: Counter[float] = Counter()
    weights: defaultdict[object, float] = defaultdict(float)
    per_transition: dict[object, set[float]] = {}
    for epoch in range(1000):
        sampler.begin_epoch(epoch)
        for group in _drain(sampler):
            for key, case, weight, calls in zip(group.keys, group.cases, group.weights, group.lengths, strict=True):
                trained[key[0]] += calls  # type: ignore[index]
                weights[case] += weight
                per_transition.setdefault(case, set()).add(round(weight / calls, 12))
    assert trained[1.0] / sum(trained.values()) == pytest.approx(0.2, abs=0.02)
    assert weights == pytest.approx(dict.fromkeys(range(3), sum(weights.values()) / 3), rel=0.03)
    # Within a case every transition weighs the same, in a long hourly chain as in a short four-hourly one.
    assert {case: len(values) for case, values in per_transition.items()} == dict.fromkeys(range(3), 1)


def test_the_next_part_continues_a_part_cut_inside_its_epoch_with_the_next_epoch_of_its_own_units() -> None:
    """The rollout part's sampler takes over the generator stream, the epoch count and the seen cases, but no item."""
    normal = _begun()
    assert (normal.case_count, normal.seen_cases) == (3, 0)
    (group,) = normal.groups(1)
    normal.advance(group)
    # The one trained transition covers one case; the update it was cut from holds two items.
    assert normal.seen_cases == group.distinct_cases == 1
    stream = torch.Generator()
    stream.set_state(normal.generator.get_state())

    rollout = units.UnitSampler(unit_kind="trajectory", cases=range(5), keys=None, units_per_update=2, memory_batch=1, seed=99)
    rollout.continue_from(normal)
    assert rollout.seen_cases == 1
    rollout.begin_epoch(1)
    assert (rollout.epoch, rollout.committed) == (1, 0)
    assert [item for item, _, _ in rollout.order] == torch.randperm(5, generator=stream).tolist()
