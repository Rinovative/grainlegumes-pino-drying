"""Draw resumable groups of Train units, one group per optimizer update, for both tasks.

Responsibilities:
  - Draw every epoch's order of the Train items with one persisted generator and, by the same generator, mark which items are
    mirrored left to right, on which grid each one trains and, with step shares, which ones take part
  - Count each item in the units of ``units_per_update``: one case, its transitions, or one whole trajectory
  - Collect the items grid by grid into updates of at least ``units_per_update`` units, an item always whole, and carry the
    items that fill no update into the next epoch with their marks
  - End a training part's last group exactly at its remaining supervised transitions
  - Split every group into memory microbatches of at most ``memory_batch`` items of one grid and one count of model calls,
    or of whole trajectories of one model step and grid, longest first
  - Weight every item by its supervised transitions, so every case counts equally per epoch and a unit weighs one on average;
    with step shares both hold for the transitions expected to take part
  - Persist and restore the marked order and the count of committed updates exactly
  - Count the distinct cases of the committed updates
  - Partition an item order into key-homogeneous batches for evaluation loaders

Design principles:
  - The updates are a pure function of the marked order, and a group, its weights and its microbatches are fixed before any of
    them is loaded, so the memory split changes only floating-point rounding
  - The position moves only when the caller commits a completed optimizer group
  - An epoch is a round that closes at least one update: too few items for one draw further orders within the same epoch
  - Step shares decide per item, not by a count per step: only that gives the exact expected share for items of any length and
    for steps with few items, where a count would round; the size of an epoch therefore varies
  - A part's end is the work its caller has left, never sampler state: the training budget owns it

This module does NOT:
  - Load items, compute losses or step optimizers
  - Choose the unit kind; the task runtime that builds the Train Dataset names it
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import compress
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import torch
from torch.utils.data import Sampler

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator, Mapping, Sequence

UnitKind = Literal["case", "transition", "trajectory"]
UNIT_KINDS: Final[tuple[UnitKind, ...]] = ("case", "transition", "trajectory")
_STATE_KEYS: Final = frozenset({"unit_kind", "size", "units_per_update", "epoch", "order", "committed", "generator_state", "seen_cases"})


@dataclass(frozen=True, slots=True)
class UnitGroup:
    """
    Describe one optimizer update before any of its items is loaded.

    ``items`` are the Dataset indices the update draws from, in drawn order; ``keys``, ``lengths``, ``weights``, ``cases``,
    ``mirrored`` and ``grids`` follow that order. A length is the count of transitions the update trains from the start of its
    item, all of them except for the last item of a training part. ``size`` counts the update's units: its transitions, or its
    cases or trajectories. The update's loss is the sum of every weight times its item's mean loss, divided by
    ``units_per_update``. ``microbatches`` hold positions into ``items``; every microbatch holds at most ``memory_batch`` items
    of one grid, which share their count of model calls or are whole trajectories of one model step in descending order of length.
    ``mirrored`` marks the items the task reflects left to right, empty for none. ``grids`` holds the stride of the stored grid
    each item trains on, empty when all train on ``run_grid``, the stride of the run.
    """

    items: tuple[int, ...]
    keys: tuple[Hashable, ...]
    lengths: tuple[int, ...]
    size: int
    weights: tuple[float, ...]
    cases: tuple[Hashable, ...]
    microbatches: tuple[tuple[int, ...], ...]
    mirrored: tuple[bool, ...] = ()
    grids: tuple[int, ...] = ()
    run_grid: int = 1

    def mirrored_rows(self, positions: Sequence[int]) -> list[int]:
        """Return the rows of the microbatch whose items sit at ``positions`` that are mirrored."""
        return [row for row, position in enumerate(positions) if self.mirrored and self.mirrored[position]]

    def spacing_factor(self, positions: Sequence[int]) -> float:
        """Return the node spacing of the microbatch whose items sit at ``positions`` as a multiple of the run's."""
        return self.grids[positions[0]] / self.run_grid if self.grids else 1.0

    @property
    def distinct_cases(self) -> int:
        """Return how many different cases the update draws from."""
        return len(set(self.cases))


def _positive_int(value: object, *, label: str) -> int:
    """Return one positive integer or raise a labelled error."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        message = f"{label} must be a positive integer, got {value!r}."
        raise ValueError(message)
    return value


def group_batches(order: Sequence[int], keys: Sequence[Hashable] | None, batch_size: int) -> list[list[int]]:
    """
    Partition an item order into batches whose items share one key.

    Parameters
    ----------
    order : Sequence[int]
        Item indices in the order they should be consumed.
    keys : Sequence[Hashable] or None
        Key of every item index; ``None`` puts all items under one key.
    batch_size : int
        Maximum items per batch.

    Returns
    -------
    list[list[int]]
        Batches that keep the relative item order within each key; a batch
        closes at ``batch_size`` items or at the end, and batches are ordered
        by their first item. With one key this is consecutive chunking.

    Raises
    ------
    ValueError
        If ``batch_size`` is not a positive integer or an index has no key.

    """
    _positive_int(batch_size, label="batch_size")
    items = list(order)
    if keys is None:
        return [items[start : start + batch_size] for start in range(0, len(items), batch_size)]
    if any(item < 0 or item >= len(keys) for item in items):
        message = "Every batched item index needs one key."
        raise ValueError(message)
    open_batches: dict[Hashable, tuple[int, list[int]]] = {}
    closed: list[tuple[int, list[int]]] = []
    for position, item in enumerate(items):
        first, batch = open_batches.setdefault(keys[item], (position, []))
        batch.append(item)
        if len(batch) == batch_size:
            closed.append((first, batch))
            del open_batches[keys[item]]
    closed.extend(open_batches.values())
    return [batch for _, batch in sorted(closed, key=lambda entry: entry[0])]


class UnitSampler(Sampler[list[Any]]):
    """
    Yield the memory microbatches of the update groups planned for one epoch, every item as its Dataset index and grid.

    Parameters
    ----------
    unit_kind : {"case", "transition", "trajectory"}
        What ``units_per_update`` counts; recorded in the persisted state. An item counted in transitions
        (a one-step pair, a rollout window) holds as many units as transitions; a case or a trajectory is one unit.
    cases : Sequence[Hashable]
        Case of every Train item, in Dataset order.
    keys : Sequence[Hashable] | None
        ``(time_step_h, transition_count)`` of every transient item, by whose step whole trajectories share a microbatch;
        ``None`` for a task without model steps.
    units_per_update : int
        ``training.units_per_update`` (k): an update closes as soon as it holds this many units.
    memory_batch : int
        ``training.memory_batch``: largest microbatch loaded at once.
    seed : int
        Seed of the generator that draws every epoch order.
    transitions : Sequence[int] | None, optional
        Supervised transitions of every item; ``None`` for one each (a steady case, a one-step pair).
    mirror : bool, optional
        ``data.mirror``: mark each drawn item as mirrored with probability one half, drawn right after its
        epoch order, so the decision depends on neither ``units_per_update`` nor ``memory_batch``.
    grid : int, optional
        ``data.spatial_stride``: the grid of every item that no coarser one draws, as a stride of the stored grid.
    coarse_shares : Mapping[int, float] | None, optional
        ``data.coarse_shares`` by stride of the stored grid: each drawn item trains on that grid with that probability,
        drawn right after the mirror decisions; ``None`` or empty draws nothing.
    time_step_shares : Mapping[float, float] | None, optional
        ``data.time_step_shares`` by model step, for transient keys: the expected share of every step in the supervised
        transitions. The step whose share is largest relative to its transitions takes part in every epoch with all its items,
        an item of another step with the probability that gives its share, drawn last; ``None`` draws nothing.

    """

    def __init__(
        self,
        *,
        unit_kind: UnitKind,
        cases: Sequence[Hashable],
        keys: Sequence[Hashable] | None,
        units_per_update: int,
        memory_batch: int,
        seed: int,
        transitions: Sequence[int] | None = None,
        mirror: bool = False,
        grid: int = 1,
        coarse_shares: Mapping[int, float] | None = None,
        time_step_shares: Mapping[float, float] | None = None,
    ) -> None:
        """Bind the items, their case weights and the update grouping."""
        if unit_kind not in UNIT_KINDS:
            message = f"unit_kind must be one of {list(UNIT_KINDS)}, got {unit_kind!r}."
            raise ValueError(message)
        if not cases:
            message = "Unit sampling requires at least one Train unit."
            raise ValueError(message)
        counts = (1,) * len(cases) if transitions is None else transitions
        self._transitions = tuple(_positive_int(count, label="item transitions") for count in counts)
        if len(self._transitions) != len(cases) or (keys is not None and len(keys) != len(cases)):
            message = "Unit keys and transitions must cover every Train item."
            raise ValueError(message)
        if isinstance(seed, bool) or not isinstance(seed, int):
            message = "Unit sampling seed must be an integer."
            raise TypeError(message)
        self.unit_kind: UnitKind = unit_kind
        self._counts_transitions = unit_kind == "transition"
        self._units = self._transitions if self._counts_transitions else (1,) * len(cases)
        self.size = sum(self._units)
        self.units_per_update = _positive_int(units_per_update, label="units_per_update")
        self.memory_batch = _positive_int(memory_batch, label="memory_batch")
        self._cases = tuple(cases)
        self._keys = (None,) * len(cases) if keys is None else tuple(keys)
        # The probability of every item to take part in an epoch; empty without step shares, where all do.
        self._chances: list[float] = []
        if time_step_shares:
            steps = [cast("tuple[float, int]", key)[0] for key in self._keys]
            supervised: Counter[float] = Counter()
            for step, count in zip(steps, self._transitions, strict=True):
                supervised[step] += count
            rates = {step: share / supervised[step] for step, share in time_step_shares.items()}
            highest = max(rates.values())
            self._chances = [rates[step] / highest for step in steps]
        # The units of an epoch and the transitions of every case in it, with step shares the expected ones.
        chances = self._chances or (1.0,) * len(cases)
        self._expected_units = sum(units * chance for units, chance in zip(self._units, chances, strict=True))
        case_transitions: dict[Hashable, float] = dict.fromkeys(self._cases, 0.0)
        for case, count, chance in zip(self._cases, self._transitions, chances, strict=True):
            case_transitions[case] += count * chance
        mean_units = self._expected_units / len(case_transitions)
        self._transition_weights = {case: mean_units / count for case, count in case_transitions.items()}
        self.generator = torch.Generator().manual_seed(seed)
        self.mirror = mirror
        self.grid = _positive_int(grid, label="grid")
        # Each coarser grid below its cumulative share.
        shares = sorted((coarse_shares or {}).items())
        self._grid_bounds = [(stride, math.fsum(share for _, share in shares[: index + 1])) for index, (stride, _) in enumerate(shares)]
        self.epoch = -1
        # Item, mirror decision and grid of every item of the epoch in drawn order, those the epoch before left over first.
        self.order: list[tuple[int, bool, int]] = []
        # The positions in the order of every update it closes, and how many of these updates are committed.
        self._updates: list[list[int]] = []
        self.committed = 0
        self._seen: set[Hashable] = set()
        self._planned: tuple[UnitGroup, ...] = ()

    def _draw(self) -> None:
        """Append a new order of the items that take part, each with its marks."""
        count = len(self._cases)
        items = torch.randperm(count, generator=self.generator).tolist()
        mirrored, grids, taking_part = [False] * count, [self.grid] * count, [True] * count
        if self.mirror:
            mirrored = (torch.rand(count, generator=self.generator) < 0.5).tolist()  # noqa: PLR2004 -- a fair coin
        if self._grid_bounds:
            draws = torch.rand(count, generator=self.generator, dtype=torch.float64).tolist()
            grids = [next((stride for stride, bound in self._grid_bounds if draw < bound), self.grid) for draw in draws]
        if self._chances:
            draws = torch.rand(count, generator=self.generator, dtype=torch.float64).tolist()
            taking_part = [draw < self._chances[item] for item, draw in zip(items, draws, strict=True)]
        self.order.extend(compress(zip(items, mirrored, grids, strict=True), taking_part))

    def _close_updates(self) -> None:
        """Collect the order grid by grid: an update closes with the item that brings its grid to k units."""
        self._updates = []
        waiting: defaultdict[int, list[int]] = defaultdict(list)
        filled: Counter[int] = Counter()
        for position, (item, _, grid) in enumerate(self.order):
            waiting[grid].append(position)
            filled[grid] += self._units[item]
            if filled[grid] >= self.units_per_update:
                self._updates.append(waiting.pop(grid))
                del filled[grid]

    def _outside(self, updates: int) -> list[int]:
        """Return the positions of the order that its first ``updates`` updates do not hold."""
        held = {position for update in self._updates[:updates] for position in update}
        return [position for position in range(len(self.order)) if position not in held]

    def begin_epoch(self, epoch: int) -> None:
        """Start an epoch, once every update of the one before is committed, with the items it left over and new orders until an update closes."""
        if epoch == self.epoch and self.order:
            return
        if epoch != self.epoch + 1 or self.committed != len(self._updates):
            message = "Unit sampler epoch progression conflicts with its committed updates."
            raise ValueError(message)
        self.order = [self.order[position] for position in self._outside(self.committed)]
        self.epoch, self.committed, self._updates = epoch, 0, []
        while not self._updates:
            self._draw()
            self._close_updates()

    def groups(self, transitions: int) -> tuple[UnitGroup, ...]:
        """
        Plan the uncommitted update groups of the current epoch over at most ``transitions`` supervised transitions.

        ``transitions`` is the work left in the training part. As soon as the items outside the whole updates that fit into it
        cover the rest, the part's last group takes the first of them in the order, whatever their grid, and cuts the last one to
        its first calls, so it ends exactly there. Without a group left the epoch is over and the part goes on with the next one.
        Iteration then yields exactly the planned microbatches.
        """
        left = _positive_int(transitions, label="transitions")
        planned: list[UnitGroup] = []
        for update in self._updates[self.committed :]:
            work = sum(self._transitions[self.order[position][0]] for position in update)
            if work > left:
                break
            planned.append(self._group(update, left))
            left -= work
        if left:
            last = self._group(self._outside(self.committed + len(planned)), left)
            if sum(last.lengths) == left:
                planned.append(last)
        self._planned = tuple(planned)
        return self._planned

    def _group(self, positions: Sequence[int], transitions: int) -> UnitGroup:
        """Return one update over the items at ``positions`` of the order, up to ``transitions`` transitions."""
        marked: list[tuple[int, bool, int]] = []
        lengths: list[int] = []
        for position in positions:
            if not transitions:
                break
            marked.append(self.order[position])
            lengths.append(min(self._transitions[marked[-1][0]], transitions))
            transitions -= lengths[-1]
        items = tuple(item for item, _, _ in marked)
        grids = tuple(grid for _, _, grid in marked)
        keys = tuple(self._keys[item] for item in items)
        cases = tuple(self._cases[item] for item in items)
        rows: Sequence[int] = range(len(items))
        kinds: list[Hashable] = [(self._transitions[item], length) for item, length in zip(items, lengths, strict=True)]
        if self.unit_kind == "trajectory":
            # Whole trajectories of one model step, whatever their length, pad each other at the end; longest first pads the least.
            rows = sorted(rows, key=lambda row: -lengths[row])
            kinds = [None if key is None else cast("tuple[Hashable, int]", key)[0] for key in keys]
        return UnitGroup(
            items=items,
            keys=keys,
            lengths=tuple(lengths),
            size=sum(lengths) if self._counts_transitions else len(items),
            weights=tuple(self._transition_weights[case] * length for case, length in zip(cases, lengths, strict=True)),
            cases=cases,
            microbatches=tuple(tuple(batch) for batch in group_batches(rows, tuple(zip(kinds, grids, strict=True)), self.memory_batch)),
            mirrored=tuple(mirrored for _, mirrored, _ in marked),
            grids=grids,
            run_grid=self.grid,
        )

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        """Yield the Dataset index and grid of every item of every microbatch that :meth:`groups` planned last, group after group."""
        return iter([[(group.items[row], group.grids[row]) for row in batch] for group in self._planned for batch in group.microbatches])

    def __len__(self) -> int:
        """Return how many microbatches :meth:`__iter__` yields."""
        return sum(len(group.microbatches) for group in self._planned)

    @property
    def case_count(self) -> int:
        """Return how many distinct cases the Train units belong to."""
        return len(set(self._cases))

    @property
    def longest_item(self) -> int:
        """Return the most supervised transitions of one item, whether or not the current epoch draws it."""
        return max(self._transitions)

    @property
    def seen_cases(self) -> int:
        """Return how many distinct cases the committed updates cover."""
        return len(self._seen)

    @property
    def updates_per_epoch(self) -> int:
        """Return the units of an epoch over k, rounded up, with step shares those of an epoch of the expected size."""
        return math.ceil(self._expected_units / self.units_per_update)

    def advance(self, group: UnitGroup) -> None:
        """Commit the next planned update group, which the caller completed."""
        self.committed += 1
        self._seen.update(group.cases)

    def state_dict(self) -> dict[str, Any]:
        """Return the exact marked order, the count of committed updates and the generator state."""
        return {
            "unit_kind": self.unit_kind,
            "size": self.size,
            "units_per_update": self.units_per_update,
            "epoch": self.epoch,
            "order": list(self.order),
            "committed": self.committed,
            "generator_state": self.generator.get_state().tolist(),
            "seen_cases": [case for case in dict.fromkeys(self._cases) if case in self._seen],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """
        Restore a state of this unit set and grouping.

        Raises
        ------
        ValueError
            If the state follows another update rule or belongs to another unit set or ``units_per_update``.

        """
        if set(state) != _STATE_KEYS:
            message = f"Unit sampler state keys must be exactly {sorted(_STATE_KEYS)}; a run saved under another update rule cannot be continued."
            raise ValueError(message)
        if (state["unit_kind"], state["size"], state["units_per_update"]) != (self.unit_kind, self.size, self.units_per_update):
            message = "Saved unit sampler state belongs to another unit kind, Train unit count or units_per_update."
            raise ValueError(message)
        self.generator.set_state(torch.tensor(state["generator_state"], dtype=torch.uint8))
        self.epoch = state["epoch"]
        self.order = list(state["order"])
        self.committed = state["committed"]
        self._close_updates()
        self._seen = set(state["seen_cases"])

    def continue_from(self, other: UnitSampler) -> None:
        """
        Go on where the sampler of another training part of the same cases stopped, also inside its epoch.

        This sampler, which drew no epoch yet, takes over the generator stream, the count of epochs and the seen cases;
        its first own order is the next epoch.
        """
        self.generator.set_state(other.generator.get_state())
        self.epoch = other.epoch
        self._seen = set(other._seen)
