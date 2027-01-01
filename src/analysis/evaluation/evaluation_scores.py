"""Define the moisture score of a finished run and keep it as one small table per run.

Responsibilities:
  - Follow the states of a case, alone or in a batch, to its end and reduce them where they lie to its course: the wet end of the bed at
    every whole hour of the reference and the drying time, on request also its field errors at these hours
  - Score a course against that of its reference per case and reduce the cases of a role to the values of a run
  - Write the files of a score and read them back under their digests
  - Give a mean over cases and the 95 % value of the final error their 95 % interval by resampling the cases within each material

Design principles:
  - Courses of every model step are scored at the same hours: between two states the wet end is linear in time between theirs
  - Every case counts: from its first unusable hour on, a case takes an error that is never smaller than its last one or that of
    grain as wet as at the start, and it never lies within the limit
  - The wet end, the drying time and the physical bounds are those of the transient Evaluation
  - The JSON is written last and holds the digests of the other files, so a score without it is unfinished

This module does NOT:
  - Load a run or a Dataset, run a network or a solver
  - Rank runs or choose between settings

Notes:
  Files of one score:
    ``<stem>.csv`` holds one row per case, ``<stem>.npz`` per case the scored hours and |e(h)| as two rows, ``<stem>.json`` the values
    of the run over all cases and per material, its identity and the digests. An infinite value is written as ``Infinity``.

"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
import torch

from src import common, domain

from . import evaluation_transient_rollout as rollout

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

# The owner's limit for the moisture at the end of drying, in points of wet-basis moisture.
LIMIT_POINTS: Final = 0.5
# The limit has to hold for 95 % of the cases, so this quantile of the final errors is within it exactly when the required share is.
CASE_QUANTILE: Final = 0.95
_BOOTSTRAP_DRAWS: Final = 10_000
_INTERVAL_DRAWS: Final = (249, 9_749)  # the 2.5 % and 97.5 % values among the ordered draws, without interpolation as one can be infinite
_DATA_SUFFIXES: Final = (".csv", ".npz")
_TOLERANCE_H: Final = domain.time_axis.TIME_TOLERANCE_H


@dataclass(frozen=True, slots=True)
class Course:
    """
    Hold the wet end of the bed in points at whole ``hours``, the start first, and the drying time in h.

    ``wet_end`` is ``None`` where the state is not finite, outside the physical bounds or without a wet end; ``drying_time_h`` is
    ``None`` where the target is not reached, with ``lost`` because a state before was not finite, be it after the last of the ``hours``.
    """

    hours: tuple[int, ...]
    wet_end: tuple[float | None, ...]
    drying_time_h: float | None
    lost: bool = False

    @property
    def target_status(self) -> str:
        """Return how the course ended, in the words of ``evaluation_transient_artifact.target_status``."""
        return "reached" if self.drying_time_h is not None else "nonfinite" if self.lost else "not_reached"


@dataclass(frozen=True, slots=True, eq=False)
class ScoredRun:
    """Hold one finished score: its ``record`` of values and identity, one row per case, and per case the hours and |e(h)|."""

    record: Mapping[str, Any]
    cases: pd.DataFrame
    hourly: Mapping[str, np.ndarray]


def whole_hours(times: np.ndarray, end_h: float) -> np.ndarray:
    """Return the positions of the whole hours up to ``end_h`` in ``times``, the start included."""
    return np.flatnonzero((np.abs(times - np.round(times)) <= _TOLERANCE_H) & (times <= end_h + _TOLERANCE_H))


def squared_errors(states: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Return per field the sum of the squared errors of states ``[time, field, Y, X]``, in float64 on their device."""
    return (states.double() - reference).square().sum((0, 2, 3))


class CourseFollower:
    """
    Follow the states of one case to its end and keep numbers alone; the states stay on their device.

    A case ends when it is lost, with the last of its ``times``, or once it has reached the target and, with an ``end_h``, has a state at or
    after the last whole hour up to it. ``end_h`` is the end of the reference in h, up to which the wet ends are read. Without it only the
    target is followed and ``final`` is the last state, on the host. ``reference`` holds the states at the whole hours from the start on for
    the field errors at those after it.
    """

    def __init__(
        self,
        static: np.ndarray,
        scalars: np.ndarray,
        times: np.ndarray,
        *,
        target_wet_basis: float,
        limit: float,
        end_h: float | None = None,
        reference: np.ndarray | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        """Start before the first state, which is given like all later ones; ``times`` end with the horizon."""
        self.bed, self.times, self.target_wet_basis, self.limit = rollout.BedReduction(static, scalars, device), times, target_wet_basis, limit
        self.hours = np.arange(0 if end_h is None else math.floor(end_h + _TOLERANCE_H) + 1)
        self.needed = 0 if end_h is None else int(np.searchsorted(times, self.hours[-1] - _TOLERANCE_H)) + 1
        self.reference = reference
        self.squares: torch.Tensor | float = 0.0
        self.compared = np.empty(0, dtype=np.int64) if reference is None else whole_hours(times, self.hours[-1])[1:]
        self.wet: list[float] = []  # of the finite states
        self.ends: list[float] = []
        self.lost = False
        self.drying_time_h: float | None = None
        self.final: np.ndarray | None = None

    @property
    def ended(self) -> bool:
        """Return whether no further state of the case counts."""
        return self.lost or len(self.wet) == len(self.times) or (self.drying_time_h is not None and len(self.wet) >= self.needed)

    def add(self, states: torch.Tensor) -> None:
        """Take the next states ``[time, 4, Y, X]`` up to the end of the case; the first one that is not finite loses it."""
        if self.ended:
            return
        first = len(self.wet)
        states = states[: len(self.times) - first]  # a batch goes on to the end of its longest case
        numbers = [self.bed.wet_fractions(states, self.target_wet_basis)]
        if len(read := states[: max(0, self.needed - first)]):
            numbers.append(self.bed.wet_ends(read, self.limit).where(~rollout.outside_bounds(read), math.nan))
        if self.reference is not None and (due := self.compared[(self.compared >= first) & (self.compared < first + len(states))]).size:
            truth = torch.from_numpy(self.reference[np.rint(self.times[due]).astype(np.int64)]).to(states.device)
            self.squares = self.squares + squared_errors(states[torch.from_numpy(due - first).to(states.device)], truth)
        values = torch.cat(numbers).tolist()
        self.ends += values[len(states) :]
        for index, fraction in enumerate(values[: len(states)]):
            self.lost = math.isnan(fraction)
            if self.lost:
                break
            self.wet.append(fraction)
            if self.drying_time_h is None and fraction <= self.limit:
                self.drying_time_h, _reached = domain.time_axis.first_crossing(self.times[: len(self.wet)], self.wet, self.limit)
            if self.ended:
                self.final = None if self.needed else states[index].cpu().numpy()
                break

    @property
    def mean_squares(self) -> list[float]:
        """Return the mean squared error of each field over the compared hours, NaN without one or where the case is lost before the last."""
        if self.reference is None or not self.compared.size or len(self.wet) + self.lost <= self.compared[-1]:
            return [math.nan] * len(rollout.STATE_ORDER)
        return torch.as_tensor(self.squares / (self.compared.size * math.prod(self.reference.shape[-2:]))).tolist()

    def course(self) -> Course:
        """Return the wet end at every whole hour up to the end of the reference, between two states linear in time, and the drying time."""
        # A state within the tolerance of an hour lies on it, so that hour takes this state alone.
        times = self.times[: len(self.ends)]
        knots = np.where(np.abs(times - np.round(times)) <= _TOLERANCE_H, np.round(times), times)
        # NaN passes to the hours between that state and its neighbours; an hour after the last state has no end either.
        wet_end = np.interp(self.hours, knots, self.ends, right=np.nan).tolist()
        values = tuple(None if math.isnan(end) else end for end in wet_end)
        return Course(tuple(self.hours.tolist()), values, self.drying_time_h, self.lost and self.drying_time_h is None)


def follow(blocks: Iterable[torch.Tensor], followers: Sequence[CourseFollower]) -> None:
    """Give the cases of a batch their next states, blocks ``[case, time, 4, Y, X]``, until every case has ended."""
    for states in blocks:
        for follower, own in zip(followers, states, strict=True):
            follower.add(own)
        if all(follower.ended for follower in followers):
            return


def reduce_course(
    states: np.ndarray, times: np.ndarray, *, end_h: float, static: np.ndarray, scalars: np.ndarray, target_wet_basis: float, limit: float
) -> Course:
    """
    Reduce the states of one case in host memory to its course.

    Parameters
    ----------
    states, times : numpy.ndarray
        States ``[time, 4, Y, X]`` on the full grid and their times in h, the start first; they may go on after ``end_h`` for the drying time.
    end_h : float
        End of the reference in h; the wet end is taken at every whole hour up to it.
    static, scalars : numpy.ndarray
        Static and scalar conditioning of the case.
    target_wet_basis, limit : float
        Target moisture and the limit of the dry-mass fraction above it.

    Returns
    -------
    Course
        The wet end at every whole hour up to ``end_h``, between two states linear in time between their wet ends, ``None`` where a state
        it takes has none or no state reaches it, and the drying time of the whole course.

    """
    follower = CourseFollower(static, scalars, times, target_wet_basis=target_wet_basis, limit=limit, end_h=end_h)
    follow((torch.tensor(state)[None, None] for state in states), [follower])
    return follower.course()


def score_case(predicted: Course, reference: Course) -> tuple[dict[str, Any], np.ndarray]:
    """
    Score one course against its reference at every hour after the start.

    From the first hour without a wet end on, each hour takes the larger of two errors: that of a grain as wet as at the start and that
    of the last hour before, which is zero where already the first hour has none.

    Returns
    -------
    tuple[dict[str, Any], numpy.ndarray]
        The row of the case: whether it is ``valid``, its ``first_invalid_hour``, ``final`` = |e| at the last hour, ``mean`` over the hours,
        ``signed_final`` of a valid case and of both sides the drying time and the target status; and the hours and |e(h)| as two rows.

    """
    hours = np.asarray(predicted.hours[1:])
    wet_end = np.asarray(reference.wet_end, dtype=np.float64)
    truth = wet_end[np.searchsorted(reference.hours, hours)]
    errors = np.asarray(predicted.wet_end[1:], dtype=np.float64) - truth  # None becomes NaN
    hourly, invalid = np.abs(errors), np.flatnonzero(np.isnan(errors))
    if invalid.size:
        first = invalid[0]
        hourly[first:] = np.maximum(np.abs(wet_end[0] - truth[first:]), hourly[first - 1] if first else 0.0)
    row = {
        "valid": not invalid.size,
        "first_invalid_hour": int(hours[invalid[0]]) if invalid.size else None,
        "final": float(hourly[-1]),
        "mean": float(hourly.mean()),
        "signed_final": None if invalid.size else float(errors[-1]),
        "reference_drying_time_h": reference.drying_time_h,
        "predicted_drying_time_h": predicted.drying_time_h,
        "reference_target_status": reference.target_status,
        "predicted_target_status": predicted.target_status,
    }
    return row, np.stack((hours.astype(np.float64), hourly))


def _case_quantiles(values: np.ndarray) -> np.ndarray:
    """Return along the last axis the smallest value that at least ``CASE_QUANTILE`` of the cases do not exceed."""
    return np.sort(values)[..., math.ceil(round(CASE_QUANTILE * values.shape[-1], 9)) - 1]  # no interpolation, which infinity does not allow


def case_quantile(values: pd.Series) -> float:
    """Return the smallest value that at least ``CASE_QUANTILE`` of the cases do not exceed."""
    return float(_case_quantiles(values.to_numpy(dtype=np.float64)))


def _bootstrap_interval(values: np.ndarray, materials: Sequence[str], statistic: Callable[[np.ndarray], np.ndarray]) -> tuple[float, float]:
    """Return the 95 % interval of a ``statistic`` along the last axis from resampled cases, drawn within each material."""
    groups, generator = np.asarray(materials), np.random.default_rng(0)  # the fixed seed gives equal values equal intervals
    parts = [values[groups == material] for material in np.unique(groups)]
    drawn = [part[generator.integers(part.size, size=(_BOOTSTRAP_DRAWS, part.size))] for part in parts]
    low, high = np.sort(statistic(np.concatenate(drawn, axis=1)))[list(_INTERVAL_DRAWS)].tolist()
    return low, high


def bootstrap_mean(values: Sequence[float] | np.ndarray, materials: Sequence[str]) -> tuple[float, float, float]:
    """Return the mean over cases and its 95 % interval from resampled cases, drawn within each material."""
    data = np.asarray(values, dtype=np.float64)
    return float(data.mean()), *_bootstrap_interval(data, materials, lambda drawn: drawn.mean(axis=-1))


def summarize_cases(cases: pd.DataFrame) -> dict[str, Any]:
    """
    Reduce the rows of a run or of one material to their values.

    Returns
    -------
    dict[str, Any]
        ``share_within`` counts the valid cases within the limit among all; ``final_q95`` takes an invalid case as infinite, ``mean_error``
        its finite mean. Their ``_interval`` is the 95 % bootstrap interval over the cases, resampled within their materials, and ``None``
        for rows without a ``material``. The drying times are compared only where both sides reach the target; a prediction that reaches it
        although its reference does not counts as too early.

    """
    valid = cases["valid"].astype(bool)
    predicted, reference = (cases[f"{side}_drying_time_h"].astype(float) for side in ("predicted", "reference"))
    gap = predicted - reference
    both, final = gap.dropna().abs(), cases["final"].where(valid, np.inf)
    mean_interval = final_interval = None
    if "material" in cases:
        materials = cases["material"].tolist()
        mean_interval = bootstrap_mean(cases["mean"].to_numpy(), materials)[1:]
        final_interval = _bootstrap_interval(final.to_numpy(dtype=np.float64), materials, _case_quantiles)
    return {
        "cases": len(cases),
        "invalid_cases": int((~valid).sum()),
        "mean_error": float(cases["mean"].mean()),
        "mean_error_interval": mean_interval,
        "share_within": float((valid & (cases["final"] <= LIMIT_POINTS)).mean()),
        "final_q95": case_quantile(final),
        "final_q95_interval": final_interval,
        "drying_time": {
            "reached_too_early": int(((gap < -_TOLERANCE_H) | (predicted.notna() & reference.isna())).sum()),
            "reached_too_late": int((gap > _TOLERANCE_H).sum()),
            "not_reached_although_reference_was": int((predicted.isna() & reference.notna()).sum()),
            "median_error_h": float(both.median()) if len(both) else None,
            "q95_error_h": case_quantile(both) if len(both) else None,
        },
    }


def write_run_score(path: Path, record: Mapping[str, Any], cases: pd.DataFrame, hourly: Mapping[str, np.ndarray]) -> None:
    """Write the table, the hourly errors and last the JSON at ``path`` with the values per material and the digests of both."""
    buffer = io.BytesIO()
    arrays: dict[str, Any] = {case_id: values.astype(np.float32) for case_id, values in hourly.items()}
    np.savez_compressed(buffer, **arrays)
    payloads = dict(zip(_DATA_SUFFIXES, (cases.to_csv(index=False).encode(), buffer.getvalue()), strict=True))
    files = {suffix: common.serialization.atomic_write_bytes(path.with_suffix(suffix), payload) for suffix, payload in payloads.items()}
    materials = {str(material): summarize_cases(group) for material, group in cases.groupby("material", sort=False)}
    digests = {suffix: common.serialization.file_sha256(file) for suffix, file in files.items()}
    common.serialization.atomic_write_json(path, {**record, "values": summarize_cases(cases), "materials": materials, "sha256": digests})


def load_run_score(path: Path | str) -> ScoredRun:
    """
    Read one finished score by its JSON.

    Raises
    ------
    ValueError
        If the table or the hourly errors are not the files the JSON was written with.

    """
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    table, arrays = (Path(path).with_suffix(suffix) for suffix in _DATA_SUFFIXES)
    if any(common.serialization.file_sha256(file) != record["sha256"][file.suffix] for file in (table, arrays)):
        message = f"The files beside {path} are not those the score was written with."
        raise ValueError(message)
    with np.load(arrays) as stored:
        hourly = dict(stored)
    return ScoredRun(record, pd.read_csv(table, float_precision="round_trip"), hourly)
