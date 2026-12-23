"""Measure the paired field-test endpoints of two cases of one task in physical units.

Responsibilities:
  - Read the fields, stored times, declared stored interval and wet fractions per stored time of one Source-format
    ``case.h5`` through the Generation field-test output reader, and its completion as the Dataset's completion-record
    builder builds and admits it on the stored hours and the exact stop: the D1 time to target and the exact stop
  - Put a transient case on a model step's grid (``on_step_grid``): its stored times that are whole multiples of the step,
    admitted at its clock's declared interval and named k times the step
  - Own the field-test regions: 16 x 16 cell patches of the interior, the wall strips and the inlet and outlet rows
  - Measure steady relative L2, patch maxima and wall-minus-core contrast of p, u, v and speed, and the same input norms
  - Measure transient RMSE and patch maxima per common stored time, increment differences over the shared stored window,
    outlet edge means and completion, plus the wet-fraction change at the window's end
  - Measure the envelope a tolerance table or a replicate needs: every endpoint plus the increments at every window end
  - Name every endpoint once and hash the endpoint code, so tolerances and verdicts share one definition

Design principles:
  - One function measures a pair, whether the second case is a field-test variant or a model prediction
  - States are compared only at stored times (in h) both cases hold, whatever either stored interval or model step; the
    shared stored window is the run of common times from the first one on at the spacing of the first two, and its
    increments are named by that interval and the window's end h, so a tolerance is always looked up over the same window
  - Field-test and validation pairs are measured on the step grid with its nominal times, so a table and a verdict at one
    step name every endpoint alike, whatever clock drift each Source's admission tolerated
  - Every time to target is the D1 crossing (``domain.time_axis.first_crossing``), each on its own samples: a Source's
    from its admitted completion record, a prediction's on its own chain; a case that becomes wet again after its first
    crossing stays reached; a censored case's final time bounds it from below, never as a value
  - An endpoint without support is missing (``None``)
  - Input-field norms, initial-hour states and the horizon wet fraction are reported but never enter a verdict

This module does NOT:
  - Read rosters, seals or trained runs, or decide verdicts
  - Validate a ``case.h5`` beyond the members it reads and its completion record; the Generation writer owns the format
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Final, cast

import h5py
import numpy as np
import torch

from src import common, datasets, domain, generation, learning

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

PATCH_CELLS: Final = 16
STEADY_OUTPUTS: Final = ("p", "u", "v", "speed")
STEADY_INPUTS: Final = ("Kxx", "Kxy", "Kyy", "eps_bed", "p_in_bc")
TRANSIENT_STATES: Final = ("T", "phi", "w_surf", "w_int")
OUTLET_STATES: Final = ("T", "phi")
DURATION: Final = "transient/duration"
WET_FRACTION_HORIZON: Final = "transient/wet_fraction_horizon"
HOUR_ATOL: Final = 1.0e-6
_HOUR_PREFIX: Final = "@h="
# Every duration is measured with the time axis's D1 crossing, on a Source's record that the Dataset contract builds and
# admits and on a prediction's target evidence from the Evaluation rollout module, whose wet fraction weights cells with the
# Evaluation metrics and converts moisture with the domain and which the table builder maps into the predicted completion; a
# steady relative L2 is the shared case metric over the floors the steady task declares, on the table builder's predicted
# fields and speed. Every module that computes a frozen endpoint is a member, so a change of any refuses frozen tables.
ENDPOINT_PROJECTION: Final = common.code_identity.CodeProjection(
    name="field_test_endpoints",
    files=(
        "analysis/evaluation/evaluation_transient_metrics.py",
        "analysis/evaluation/evaluation_transient_rollout.py",
        "analysis/field_tests/field_tests_endpoints.py",
        "analysis/field_tests/field_tests_tolerances.py",
        "datasets/contracts/dataset_contracts_transient.py",
        "domain/domain_moisture.py",
        "domain/domain_time_axis.py",
        "domain/tasks/domain_task_steady_flow.py",
        "generation/field_tests/generation_field_tests_outputs.py",
        "learning/metrics/learning_metrics.py",
    ),
)
_STEADY_TASK: Final = domain.tasks.registry.get_task("steady_flow")


@dataclass(frozen=True, slots=True)
class Completion:
    """
    D1 time to target, final time, horizon and target definition of one transient case.

    ``time_to_target`` is ``None`` when the case does not reach the target; ``final_time`` is the last time it holds (a
    Source's exact stop, a prediction's last chain time), after which a censored case can only reach the target.
    """

    time_to_target: float | None
    final_time: float
    horizon: float
    fraction_limit: float
    target_wet_basis: float


@dataclass(frozen=True, slots=True)
class CaseFields:
    """
    Hold the compared fields of one case on its ``[Y, X]`` grid, y-min the inlet row and x-min/x-max the walls.

    Attributes
    ----------
    task : str
        ``"steady_flow"`` or ``"transient_drying"``.
    fields : Mapping[str, numpy.ndarray]
        Steady outputs and inputs by name, ``[Y, X]`` in physical units; empty for a transient case.
    times : numpy.ndarray | None
        Stored hours ``[N]`` of a transient case.
    states : numpy.ndarray | None
        Stored states ``[N, 4, Y, X]`` in ``TRANSIENT_STATES`` order.
    completion : Completion | None
        Completion evidence of a transient case.
    wet_fractions : numpy.ndarray | None
        Dry-mass fraction above target ``[N]`` at each stored hour, from the case's global diagnostics; ``None`` for a
        prediction.
    interval_h : float | None
        Interval in h of the case's clock: the stored interval its Source's scientific config declares, which defines the
        clock also when it stores one regular state, or a prediction's model step; ``None`` for a steady case.

    """

    task: str
    fields: Mapping[str, np.ndarray] = field(default_factory=dict)
    times: np.ndarray | None = None
    states: np.ndarray | None = None
    completion: Completion | None = None
    wet_fractions: np.ndarray | None = None
    interval_h: float | None = None


@dataclass(frozen=True, slots=True)
class Endpoint:
    """One endpoint value with its contributor count; ``censored`` marks a duration lower bound."""

    value: float | None
    contributors: int
    verdict: bool = True
    censored: bool = False


def endpoint_code_sha256() -> str:
    """Return the syntax digest of the endpoint definitions recorded by tolerances and checked by verdicts."""
    return ENDPOINT_PROJECTION.sha256()


def read_case_fields(path: Path | str) -> CaseFields:
    """
    Read one Source-format ``case.h5`` into the compared fields of its task.

    Parameters
    ----------
    path : Path | str
        A Source ``case.h5`` or a field-test member's copy of one.

    Returns
    -------
    CaseFields
        Steady outputs, speed and inputs, or transient stored states with per-hour wet fractions, the stored interval its
        scientific config declares and the completion of the record the Dataset's ``build_completion_record`` builds and
        admits on its stored axis, as the Dataset build does: the D1 time to target of the stored f_wet_dm series (the
        stored hours, then the exact stop) and the exact stop as final time.

    Raises
    ------
    ValueError
        If the file is not a Generation source case of a supported profile, a transient case lacks its final status, or
        the Dataset completion-record validator refuses its completion record.

    """
    outputs = generation.field_tests.outputs
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("schema_kind") != "generation_source_case_hdf5":
            msg = f"{path} is not a Generation source case."
            raise ValueError(msg)
        task = str(handle.attrs["simulation_profile"])
        if task == "steady_flow":
            static = outputs.named_values(handle, "static/fields")
            values = {name: static[name] for name in ("p", "u", "v", *STEADY_INPUTS)}
            values["speed"] = np.hypot(values["u"], values["v"])
            return CaseFields(task=task, fields=values)
        if task != "transient_drying":
            msg = f"Unsupported field-test profile {task!r} in {path}."
            raise ValueError(msg)
        transient = outputs.dataset(handle, "transient/fields")
        if tuple(json.loads(str(transient.attrs["field_names"]))) != TRANSIENT_STATES:
            msg = f"{path} does not store the transient states {list(TRANSIENT_STATES)} in this order."
            raise ValueError(msg)
        final = outputs.completion(handle)
        if final is None:
            msg = f"{path} lacks the transient final status."
            raise ValueError(msg)
        times = np.asarray(outputs.dataset(handle, "time")[()], dtype=np.float64)
        exact_stop = float(outputs.dataset(handle, "exact_stop/time")[0]) if "exact_stop" in handle else None
        # The global diagnostics hold f_wet_dm at the stored hours, then at the exact stop; their own t column is not the axis.
        series = outputs.named_values(handle, "global/values", axis=-1)
        try:
            record = datasets.contracts.transient.build_completion_record(
                times,
                exact_stop,
                series["f_wet_dm"],
                limit=final.fraction_limit,
                physical_duration_hours=final.physical_duration_hours,
                final_wet_fraction=final.wet_fraction_final,
            )
        except (TypeError, ValueError) as error:
            msg = f"{path} has a completion record the Dataset validator refuses: {error}"
            raise ValueError(msg) from error
        completion = Completion(
            time_to_target=record["time_to_target_hours"],
            final_time=record["physical_duration_hours"],
            horizon=final.horizon,
            fraction_limit=record["target_wet_fraction_limit"],
            target_wet_basis=float(outputs.named_values(handle, "scalar/values")["X_target_wb"]),
        )
        wet_fractions = series["f_wet_dm"][: times.size]
        raw = outputs.dataset(handle, "provenance/scientific_config_json")[()]
        interval_h = float(json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))["time"]["interval"])
        return CaseFields(
            task=task,
            times=times,
            states=np.asarray(transient[()], dtype=np.float32),
            completion=completion,
            wet_fractions=wet_fractions,
            interval_h=interval_h,
        )


def on_step_grid(case: CaseFields, time_step_h: float | None) -> CaseFields:
    """
    Return a transient case on the grid of a model step: its stored times that are whole multiples of the step from t = 0.

    Tolerances come from predictions on that grid, so every transient pair, field-test or validation, is measured there:
    states, times and wet fractions are thinned together, while the completion stays (full-series D1 time). The clock is
    admitted at the case's declared interval, so a case of one regular state is measured too; the thinned times must lie on
    the step's grid over their whole extent and are then named ``k * time_step_h``, so a clock drift within the admitted
    tolerance never changes an endpoint name. Without a step (steady) the case is returned as stored.

    Raises
    ------
    ValueError
        If the case declares no clock interval, its stored times are not a regular clock from zero at that interval, the
        interval does not divide the model step, or the thinned times drift off the step's grid.

    """
    if time_step_h is None or case.times is None or case.states is None:
        return case
    if case.interval_h is None:
        msg = "A transient field-test case must declare the interval of its clock."
        raise ValueError(msg)
    try:
        stride = domain.time_axis.RegularClock.from_times_at(case.times, case.interval_h).stride(time_step_h)
        # A stride admitted within tolerance can still drift: each selected time must lie on the step's grid, or no endpoint matches it.
        grid = domain.time_axis.RegularClock.from_times_at(case.times[::stride], time_step_h)
    except ValueError as error:
        msg = f"A transient case stored every {case.interval_h} h cannot be measured on the {time_step_h:g} h grid of its tolerances: {error}"
        raise ValueError(msg) from error
    wet_fractions = None if case.wet_fractions is None else case.wet_fractions[::stride]
    return replace(case, times=grid.times(), states=case.states[::stride], wet_fractions=wet_fractions)


def _tile_starts(size: int) -> list[int]:
    """Return patch starts covering one axis with full patches, the last one flush with the far edge."""
    if size < PATCH_CELLS:
        msg = f"Field-test patches need at least {PATCH_CELLS} cells per axis, got {size}."
        raise ValueError(msg)
    starts = list(range(0, size - PATCH_CELLS + 1, PATCH_CELLS))
    if starts[-1] != size - PATCH_CELLS:
        starts.append(size - PATCH_CELLS)
    return starts


def patches(shape: tuple[int, int], region: str) -> Iterator[tuple[slice, slice]]:
    """
    Yield the ``(rows, columns)`` slices of the patches of one region.

    ``wall`` takes the patches of the first and last column strip, ``inlet`` and ``outlet`` those of the first and last
    row strip, and ``interior`` every other patch.
    """
    rows, columns = _tile_starts(shape[0]), _tile_starts(shape[1])
    for row in rows:
        for column in columns:
            on_wall = column in {columns[0], columns[-1]}
            on_inlet, on_outlet = row == rows[0], row == rows[-1]
            selected = {
                "wall": on_wall,
                "inlet": on_inlet,
                "outlet": on_outlet,
                "interior": not (on_wall or on_inlet or on_outlet),
            }
            if region not in selected:
                msg = f"Unknown field-test region {region!r}."
                raise ValueError(msg)
            if selected[region]:
                yield slice(row, row + PATCH_CELLS), slice(column, column + PATCH_CELLS)


def _patch_max(difference: np.ndarray, region: str, *, verdict: bool = True) -> Endpoint:
    """Return the largest patch-mean absolute difference of one region and its patch count."""
    shape = (int(difference.shape[0]), int(difference.shape[1]))
    means = [float(np.mean(np.abs(difference[rows, columns]))) for rows, columns in patches(shape, region)]
    return Endpoint(max(means) if means else None, len(means), verdict=verdict)


def _relative_l2(reference: np.ndarray, other: np.ndarray, *, floor: float) -> Endpoint:
    """Return the shared case metric's relative L2 of ``other`` against ``reference``, ``None`` below the floor."""
    sums = learning.metrics.metrics.field_statistics(torch.from_numpy(other[None, None]), torch.from_numpy(reference[None, None]))[0, 0]
    return Endpoint(learning.metrics.metrics.case_relative_norm(sums, norm="l2", floor=floor), reference.size)


def _wall_core_contrast(field_values: np.ndarray) -> float:
    """Return the mean over both wall strips minus the mean over the remaining core columns."""
    wall = np.zeros(field_values.shape[1], dtype=bool)
    wall[:PATCH_CELLS] = wall[-PATCH_CELLS:] = True
    return float(field_values[:, wall].mean() - field_values[:, ~wall].mean())


def _map_endpoints(prefix: str, a: np.ndarray, b: np.ndarray, relative: Endpoint, *, verdict: bool) -> dict[str, Endpoint]:
    """Return one map's relative L2, interior, wall and inlet patch maxima and the change of its wall-minus-core contrast."""
    result = {f"{prefix}/relative_l2": relative}
    for region in ("interior", "wall", "inlet"):
        result[f"{prefix}/patch_{region}"] = _patch_max(b - a, region, verdict=verdict)
    result[f"{prefix}/wall_core_contrast"] = Endpoint(abs(_wall_core_contrast(b) - _wall_core_contrast(a)), a.size, verdict=verdict)
    return result


def steady_endpoints(reference: CaseFields, other: CaseFields) -> dict[str, Endpoint]:
    """
    Measure every steady endpoint of ``other`` against ``reference``.

    Outputs p, u, v and speed get relative L2 (with the task's reference floors; speed uses the velocity floor), the
    largest interior, wall and inlet patch-mean absolute difference, and the change of the wall-minus-core contrast.
    The input maps get the same measures, reported only; a prediction without inputs has none.
    """
    result: dict[str, Endpoint] = {}
    for name in STEADY_OUTPUTS:
        a, b = reference.fields[name], other.fields[name]
        floor = _STEADY_TASK.reference_floor("u" if name == "speed" else name)
        result.update(_map_endpoints(f"steady/{name}", a, b, _relative_l2(a, b, floor=floor), verdict=True))
    for name in STEADY_INPUTS:
        if name in reference.fields and name in other.fields:
            a, b = reference.fields[name], other.fields[name]
            norm = float(np.linalg.norm(a))
            relative = Endpoint(float(np.linalg.norm(b - a)) / norm if norm > 0.0 else None, a.size, verdict=False)
            result.update(_map_endpoints(f"input/{name}", a, b, relative, verdict=False))
    return result


def common_hours(reference: CaseFields, other: CaseFields) -> list[tuple[int, int]]:
    """Return the index pairs of the stored hours both cases hold, in time order."""
    if reference.times is None or other.times is None:
        msg = "Transient endpoints need stored times on both cases."
        raise ValueError(msg)
    pairs: list[tuple[int, int]] = []
    for index, hour in enumerate(reference.times):
        matches = np.flatnonzero(np.abs(other.times - hour) <= HOUR_ATOL)
        if matches.size:
            pairs.append((index, int(matches[0])))
    return pairs


def hour_label(hour: float) -> str:
    """Return the endpoint suffix of one stored hour."""
    return f"{_HOUR_PREFIX}{hour:g}"


def split_hour(name: str) -> tuple[str, float | None]:
    """Return an endpoint name's quantity (channel and measure) and its stored hour or window end, None without one."""
    quantity, prefix, hour = name.partition(_HOUR_PREFIX)
    return quantity, float(hour) if prefix else None


def duration_endpoint(reference: Completion, other: Completion) -> Endpoint:
    """
    Return the difference of the D1 times to target, or the censoring lower bound when exactly one case missed the target.

    Both reached gives ``|time_to_target(other) - time_to_target(reference)|``. One censored gives its ``final_time`` minus
    the other's time to target, at least zero, flagged ``censored``: the censored case reaches the target only after its
    final time. Both censored gives no value: their wet fractions bound nothing.
    """
    first, second = reference.time_to_target, other.time_to_target
    if first is not None and second is not None:
        return Endpoint(abs(second - first), 1)
    if first is not None:
        return Endpoint(max(other.final_time - first, 0.0), 1, censored=True)
    if second is not None:
        return Endpoint(max(reference.final_time - second, 0.0), 1, censored=True)
    return Endpoint(None, 0)


def _trajectories(reference: CaseFields, other: CaseFields) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the reference's stored hours and both stored state trajectories, refusing a case without them."""
    if reference.states is None or other.states is None or reference.times is None:
        msg = "Transient endpoints need stored states on both cases."
        raise ValueError(msg)
    return reference.times, reference.states, other.states


def _shared_window(reference: CaseFields, other: CaseFields) -> tuple[list[tuple[int, int]], float | None]:
    """
    Return the shared stored window and its interval in h, ``None`` without two common hours.

    The window is the run of common stored hours from the first one on while they keep the spacing of the first two, so a
    finer clock in one case (a Source against a prediction at a longer model step) still forms a window at the common
    interval, and an irregular gap ends it.
    """
    times, _reference_states, _other_states = _trajectories(reference, other)
    window: list[tuple[int, int]] = []
    for pair in common_hours(reference, other):
        if len(window) > 1 and abs(times[pair[0]] - times[window[-1][0]] - (times[window[1][0]] - times[window[0][0]])) > HOUR_ATOL:
            break
        window.append(pair)
    return window, float(times[window[1][0]] - times[window[0][0]]) if len(window) > 1 else None


def increment_quantity(name: str, measure: str, interval: float) -> str:
    """Return the increment endpoint quantity of one state, bound to the window interval its increments span."""
    return f"transient/{name}/{measure}_over_{interval:g}h"


def _increment_squares(reference: CaseFields, other: CaseFields, window: Sequence[tuple[int, int]]) -> np.ndarray:
    """Return the spatial means of the squared increment differences over the intervals of one window, ``[interval, state]``."""
    _times, ref_states, other_states = _trajectories(reference, other)
    squares = [
        np.mean(
            (
                (other_states[b1].astype(np.float64) - other_states[b0].astype(np.float64))
                - (ref_states[a1].astype(np.float64) - ref_states[a0].astype(np.float64))
            )
            ** 2,
            axis=(-2, -1),
        )
        for (a0, b0), (a1, b1) in pairwise(window)
    ]
    return np.asarray(squares, dtype=np.float64).reshape(max(len(window) - 1, 0), len(TRANSIENT_STATES))


def _window(squares: np.ndarray, end: float, interval: float, cells: int) -> dict[str, Endpoint]:
    """Return the peak increment difference and the trajectory RMS of every state over one stored window ending at ``end``."""
    result: dict[str, Endpoint] = {}
    for channel, name in enumerate(TRANSIENT_STATES):
        column = squares[:, channel]
        contributors = int(column.size) * cells
        result[f"{increment_quantity(name, 'increment_peak', interval)}{hour_label(end)}"] = Endpoint(math.sqrt(float(column.max())), contributors)
        result[f"{increment_quantity(name, 'increment_rms', interval)}{hour_label(end)}"] = Endpoint(math.sqrt(float(column.mean())), contributors)
    return result


def _horizon_wet_fraction(reference: CaseFields, other: CaseFields, window: Sequence[tuple[int, int]]) -> Endpoint:
    """Return the wet-fraction change of both cases' states at the end of the shared stored window; unavailable without a state there."""
    if not window or reference.wet_fractions is None or other.wet_fractions is None:
        return Endpoint(None, 0, verdict=False)
    ref_index, other_index = window[-1]
    return Endpoint(abs(float(other.wet_fractions[other_index]) - float(reference.wet_fractions[ref_index])), 1, verdict=False)


def transient_endpoints(reference: CaseFields, other: CaseFields) -> dict[str, Endpoint]:
    """
    Measure every transient endpoint of ``other`` against ``reference`` at their common stored hours.

    Per state and common hour: spatial RMSE and the largest wall, inlet and outlet patch-mean absolute difference, and per
    outlet state the change of the outlet edge mean; the initial hour is reported only, because it is a rollout input
    without a yardstick. Over the shared stored window, ending at the common horizon h: the startup increment difference
    (RMS over space of the first interval), the peak increment difference (largest interval RMS) and the trajectory RMS,
    both named by h. Completion: duration (or its censoring bound), and the wet-fraction change at h, reported only.
    """
    times, ref_states, other_states = _trajectories(reference, other)
    window, interval = _shared_window(reference, other)
    squares = _increment_squares(reference, other, window)
    startup = interval is not None and window[0][0] == 0
    result: dict[str, Endpoint] = {}
    cells = int(np.prod(ref_states.shape[-2:]))
    for ref_index, other_index in common_hours(reference, other):
        verdict = ref_index != 0
        suffix = hour_label(float(times[ref_index]))
        difference = other_states[other_index].astype(np.float64) - ref_states[ref_index].astype(np.float64)
        for channel, name in enumerate(TRANSIENT_STATES):
            result[f"transient/{name}/rmse{suffix}"] = Endpoint(float(np.sqrt(np.mean(difference[channel] ** 2))), cells, verdict=verdict)
            for region in ("wall", "inlet", "outlet"):
                result[f"transient/{name}/patch_{region}{suffix}"] = _patch_max(difference[channel], region, verdict=verdict)
        for name in OUTLET_STATES:
            channel = TRANSIENT_STATES.index(name)
            result[f"transient/outlet_{name}{suffix}"] = Endpoint(float(abs(difference[channel, -1].mean())), difference.shape[-1], verdict=verdict)
    for channel, name in enumerate(TRANSIENT_STATES):
        if interval is None:
            # Without a shared stored interval there is no window: the increment endpoints are missing and block removal.
            for measure in ("increment_startup", "increment_peak", "increment_rms"):
                result[f"transient/{name}/{measure}"] = Endpoint(None, 0)
        else:
            value = math.sqrt(float(squares[0, channel])) if startup else None
            result[increment_quantity(name, "increment_startup", interval)] = Endpoint(value, cells if value is not None else 0)
    if interval is not None:
        result.update(_window(squares, float(times[window[-1][0]]), interval, cells))
    if reference.completion is None or other.completion is None:
        result[DURATION] = Endpoint(None, 0)
    else:
        result[DURATION] = duration_endpoint(reference.completion, other.completion)
    result[WET_FRACTION_HORIZON] = _horizon_wet_fraction(reference, other, window)
    return result


def endpoints(reference: CaseFields, other: CaseFields) -> dict[str, Endpoint]:
    """Measure every endpoint of the pair's task; both cases must belong to one task."""
    if reference.task != other.task:
        msg = f"Cannot compare a {reference.task} case with a {other.task} case."
        raise ValueError(msg)
    return steady_endpoints(reference, other) if reference.task == "steady_flow" else transient_endpoints(reference, other)


def envelope_endpoints(reference: CaseFields, other: CaseFields) -> dict[str, Endpoint]:
    """
    Measure every endpoint of the pair plus, for a transient pair, the increment endpoints at every shared window end.

    A tolerance table and a replicate envelope need every window end, because each comparison is judged over its own
    shared stored window.
    """
    result = endpoints(reference, other)
    if reference.task == "transient_drying":
        times, ref_states, _other_states = _trajectories(reference, other)
        window, interval = _shared_window(reference, other)
        squares = _increment_squares(reference, other, window)
        cells = int(np.prod(ref_states.shape[-2:]))
        for count in range(1, len(window)):
            result.update(_window(squares[:count], float(times[window[count][0]]), cast("float", interval), cells))
    return result
