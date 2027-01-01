"""Convert validated COMSOL tables into one canonical HDF5 case payload.

Responsibilities:
  - Map explicit profile-config headers to stable logical fields
  - Validate Cartesian static/transient data, globals, and final status once, as the exports are read
  - Reject a transient case with a negative stored or post-horizon water state (negative_water_state) and record its undershoot numbers
  - Mark a transient case reached at the first crossing of its stored f_wet_dm series through f_wet_dm_max, and reject,
    before case.h5 exists, one that ends before the horizon tick without stopping at the target (transient_early_end),
    one whose final-status f_wet_dm_final lies outside [0, 1 + FRACTION_ROUNDOFF], the bound the Dataset shares
    (transient_final_status_out_of_range; a non-finite export value fails earlier as an invalid export), and one whose
    final status and stored series end on different sides of the limit or differ beyond the Final-Status consistency
    tolerance the Dataset shares (transient_target_disagreement); t_stop_exact is the stored axis end
  - Validate float32 conversion, then write the compressed HDF5, read it back once, and publish it atomically
  - Record the stored-run water balance from the cumulative boundary masses M_v_in, M_v_out; only an accumulator off
    zero at the start or a falling M_v_out raises an advisory
  - Record one per-case QA mapping (water gap, energy closure, phi and grain-moisture extremes and the most humid cells at
    one time of the stored float32 states, stop offset, inlet g and r, air balance gap) in status.json and, for transient cases, in case.h5,
    without a verdict or a rejection, and admit a persisted one only with exactly its profile's fields and units (validate_case_qa)

Design principles:
  - CSV is a temporary adapter; case.h5 is the sole canonical case payload
  - No COMSOL tag, expression, sign convention, or filename is inferred
  - Solved fields are never clipped; a negative stored water state fails the case without tolerance
  - HDF5 field ordering, units, hashes, and identities are explicit metadata
  - The one read-back before the rename checks the written file; readers rely on its recorded SHA-256

This module does NOT:
  - Execute COMSOL, define scientific ranges, or register learning tasks
  - Preserve a parallel canonical CSV learning view

Notes:
  Profile-dependent HDF5 layout:
    - Required root groups are `coords` (`x`, `y`), `static` (`fields`), and `provenance` (scalar JSON datasets) for both profiles.
    - Steady flow adds `stationary_fixed/values`. Transient drying adds `scalar/values`, `time`, `transient/fields`, `schedule/values`,
      `global/values`, `final_status/values`, and the per-case QA record `qa/case_qa_json` (the one status.json carries).
    - Optional `exact_stop/{time,fields}` is marked diagnostic-only and remains separate from the regular `time` and `transient/fields` trajectory.
      Conversion admits it only strictly after the last regular state and before the next configured tick.
  Transient clocks:
    - `time` follows the output clock (`common.time`); `schedule/values` holds the schedule knots plus the startup-ramp
      nodes, so a finer output interval than the knot interval adds no schedule rows.
    - The table is the one input admission validated, bound here by the digest of its CSV; `temporal_provenance` is
      written only with a separate knot clock (`schedule_time`).

"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from dataclasses import dataclass
from itertools import chain, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import h5py
import numpy as np
import torch

from src import common, domain
from src.generation.cases import generation_cases_config as config_contract
from src.generation.contracts import generation_contracts_comsol_spreadsheet as spreadsheet_contract
from src.generation.contracts import generation_contracts_profiles as profiles
from src.generation.validation import generation_validation_policy as validation_policy

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.generation.cases.generation_cases_config import GenerationConfig

HDF5_SCHEMA_KIND = "generation_source_case_hdf5"
_COORDINATE_ATOL = 1e-12
_TIME_CLASSIFICATION_FACTOR = 16.0
_UNIT_INTERVAL_ROUNDOFF_ATOL = 64.0 * np.finfo(np.float64).eps
_MASS_BALANCE_PREFERRED_RELATIVE_TOLERANCE = 1.0e-6
# Final Status and the global series or the stored states are separate COMSOL exports; every Final-Status consistency
# comparison holds them equal within these tolerances, and the Dataset completion admission applies the same ones.
FINAL_STATUS_CONSISTENCY_RTOL = 1.0e-6
FINAL_STATUS_CONSISTENCY_ATOL = 1.0e-9
# Roundoff a fraction computed as a ratio may carry above one. Publication refuses a final f_wet_dm outside
# [0, 1 + FRACTION_ROUNDOFF], and the Dataset completion admission bounds its fractions by the same one.
FRACTION_ROUNDOFF = 4.0 * math.ulp(1.0)
# Start offset of M_v_in and M_v_out, and decrease of M_v_out, tolerated relative to each accumulator's own largest
# magnitude. The CSV prints binary64 at round-trip precision (17 significant digits), so export rounding (about 1e-16)
# bounds nothing; COMSOL's consistent initialization integrates both accumulators over a first sub-step before the t=0
# row (the eight template probes of item 247: start offsets of 3.4e-6 to 5.9e-5 of the inlet's and 2.9e-6 to 4.1e-5 of
# the outlet's own final mass, no decrease), which this bound admits.
_CUMULATIVE_MASS_RELATIVE_TOLERANCE = 1.0e-4
_FLOAT32_VALIDATION_CHUNK_VALUES = 1_000_000
_CASE_SCIENTIFIC_PROVENANCE_SCHEMA_KIND = "vp2_case_scientific_provenance_v2"
_WATER_STATE_FIELDS = ("w_surf", "w_int")
_SECONDS_PER_HOUR = 3600.0
# The energy balance starts at hour 1: the trapezoid rule over the stored rows misses the steep first minutes of a run.
_ENERGY_START_HOURS = 1.0
# Relative humidity above which a cell counts as humid: the per-case QA counts these cells, the gate before the production set limits them.
HUMID_PHI = 1.01
# Per-case QA fields with their units (decisions 247 D2, D10, D12 (a) and energy option (b)): recorded for the report,
# the gate and later statistics, never a reason to reject or flag a case. Every case carries the airflow fields, because
# every template solves the airflow that its static fields hold; transient cases carry all fields.
_INLET_QA_UNITS = {"inlet_g": "1/m", "inlet_g_drawn": "1/m", "inlet_ratio_r": "1", "air_balance_gap_percent": "%"}
_TRANSIENT_QA_UNITS = {
    "water_balance_gap_percent": "%",
    "energy_closure_percent": "%",
    "phi_max": "1",
    "phi_humid_cells_max": "1",
    "moisture_ratio_max": "1",
    "stop_offset_hours": "h",
    **_INLET_QA_UNITS,
}


@dataclass(frozen=True, slots=True)
class CanonicalCase:
    """One validated HDF5 payload and derived solver status."""

    path: Path
    status_path: Path
    status: dict[str, Any]
    source_export_hashes: dict[str, dict[str, Any]]


@dataclass(frozen=True, slots=True)
class TransientBulkMoistureConsistency:
    """Canonical exported-versus-reconstructed transient bulk moisture."""

    exported: np.ndarray
    reconstructed: np.ndarray
    rtol: float
    atol: float
    matches: bool


class NegativeWaterStateError(ValueError):
    """Reject a transient case whose grain water states go below zero, carrying the JSON-ready undershoot numbers."""

    reason_code: ClassVar[str] = "negative_water_state"

    def __init__(self, evidence: Mapping[str, Any], *, post_horizon_time: float | None = None) -> None:
        """Initialize the failure from its recorded numbers; the detail is a summary rounded to 6 significant digits."""
        self.evidence = dict(evidence)
        compartments = "; ".join(
            f"{name} minimum {self.evidence[name]['minimum']:g} {self.evidence[name]['unit']}, "
            f"{self.evidence[name]['negative_value_count']} negative cell values in {self.evidence[name]['negative_state_count']} states"
            for name in _WATER_STATE_FIELDS
        )
        checked = f"{self.evidence['stored_state_count']} stored states"
        if post_horizon_time is not None:
            checked += f" and the post-horizon state at t={post_horizon_time:g} h"
        super().__init__(
            f"{self.reason_code}: grain water states go below zero ({compartments}) "
            f"from t={self.evidence['first_negative_time_h']:g} h to t={self.evidence['last_negative_time_h']:g} h, "
            f"lowest at t={self.evidence['minimum_time_h']:g} h, over {checked}; the case is neither clipped nor published."
        )


class TransientEarlyEndError(ValueError):
    """Reject a transient case that ends before the horizon without stopping at the drying target, carrying both times."""

    reason_code: ClassVar[str] = "transient_early_end"

    def __init__(self, *, end_time: float, horizon: float) -> None:
        """Initialize the failure from the time of the case's last stored state and the configured horizon, both in hours."""
        self.evidence = {"t_final_h": end_time, "horizon_h": horizon}
        super().__init__(f"{self.reason_code}: the case ends at t={end_time!r} h without stopping at the target, before the horizon {horizon:g} h.")


class TransientTargetDisagreementError(ValueError):
    """Reject a transient case whose stored series and final status straddle the drying target or differ beyond their tolerance."""

    reason_code: ClassVar[str] = "transient_target_disagreement"

    def __init__(self, *, series_last: float, final: float, limit: float) -> None:
        """Initialize the failure from the last f_wet_dm of the stored series, the final-status f_wet_dm_final and f_wet_dm_max."""
        self.evidence = {"f_wet_dm_series_last": series_last, "f_wet_dm_final": final, "f_wet_dm_max": limit}
        detail = f"the stored f_wet_dm series ends at {series_last!r} and the final status f_wet_dm_final={final!r}"
        super().__init__(
            f"{self.reason_code}: {detail} lie on different sides of f_wet_dm_max={limit!r} or differ beyond the Final-Status "
            f"consistency tolerance (rtol {FINAL_STATUS_CONSISTENCY_RTOL:g}, atol {FINAL_STATUS_CONSISTENCY_ATOL:g}); the case is not published."
        )


class TransientFinalStatusOutOfRangeError(ValueError):
    """Reject a transient case whose finite final-status f_wet_dm_final lies outside [0, 1 + FRACTION_ROUNDOFF]."""

    reason_code: ClassVar[str] = "transient_final_status_out_of_range"

    def __init__(self, *, final: float) -> None:
        """Initialize the failure from f_wet_dm_final and the admitted bounds."""
        self.evidence = {"f_wet_dm_final": final, "lower_bound": 0.0, "upper_bound": 1.0 + FRACTION_ROUNDOFF}
        super().__init__(f"{self.reason_code}: f_wet_dm_final={final!r} lies outside [0, {1.0 + FRACTION_ROUNDOFF!r}]; the case is not published.")


def require_transient_end_at_horizon(
    last_regular_time: float, exact_stop_time: float | None, *, target_reached: bool, time_contract: Mapping[str, Any]
) -> bool:
    """Return ``hit_t_max`` from the stored states (no exact stop, last regular state at ``time.stop``); refuse an unreached target otherwise."""
    stop = float(time_contract["stop"])
    hit_t_max = exact_stop_time is None and abs(float(last_regular_time) - stop) <= float(time_classification_tolerance(time_contract))
    if not target_reached and not hit_t_max:
        raise TransientEarlyEndError(end_time=float(last_regular_time if exact_stop_time is None else exact_stop_time), horizon=stop)
    return hit_t_max


def time_classification_tolerance(time_contract: Mapping[str, Any]) -> float:
    """Return the numerical state-time classification tolerance."""
    scale = max(
        1.0,
        abs(float(time_contract["start"])),
        abs(float(time_contract["stop"])),
        abs(float(time_contract["interval"])),
    )
    return _TIME_CLASSIFICATION_FACTOR * np.finfo(np.float64).eps * scale


def _time_classification_basis(time_contract: Mapping[str, Any]) -> str:
    """Describe the numerical state-time classification tolerance."""
    stop = float(time_contract["stop"])
    return f"{_TIME_CLASSIFICATION_FACTOR:g}*float64_epsilon*{stop:g}h; numerical classification only"


def _contract(config: GenerationConfig, role: str) -> dict[str, Any]:
    """Return one exact resolved export mapping by logical role."""
    matches = [item for item in config.scientific_values["output_contract"]["exports"] if item["role"] == role]
    if len(matches) != 1:
        msg = f"Resolved profile requires exactly one mapping for export role {role!r}."
        raise RuntimeError(msg)
    return matches[0]


def _role_paths(exports: Sequence[Any], role: str) -> list[Path]:
    """Return collected source paths for one explicit role."""
    return [Path(item.source_path) for item in exports if item.role == role]


def _mapped_table(
    paths: Sequence[Path],
    contract: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Read explicitly mapped fields after rejecting probe-state columns."""
    role = str(contract["role"])
    expected_logical = tuple(contract["units"])
    if tuple(contract["columns"]) != expected_logical:
        unresolved = [logical for logical in expected_logical if logical not in contract["columns"]]
        message = f"Export role {role!r} cannot be ingested until mappings are confirmed for {unresolved}."
        raise RuntimeError(message)
    if not paths:
        message = f"Required export role {role!r} produced no files."
        raise FileNotFoundError(message)
    expected_units = {source: str(contract["units"][logical]) for logical, source in contract["columns"].items()}
    collected: dict[str, list[np.ndarray]] = {name: [] for name in expected_logical}
    for path in paths:
        table = spreadsheet_contract.read_comsol_spreadsheet(
            path,
            delimiter=str(contract["delimiter"]),
            expected_units=expected_units,
        )
        header = list(table.canonical_header)
        values = table.values
        if values is None:
            message = f"COMSOL Spreadsheet admission did not load numeric values: {path}"
            raise RuntimeError(message)
        missing = [source for source in contract["columns"].values() if source not in header]
        if missing:
            message = f"Export {path} is missing explicitly configured headers {missing}."
            raise ValueError(message)
        for logical, source in contract["columns"].items():
            collected[logical].append(values[:, header.index(source)])
    return {name: np.concatenate(parts) for name, parts in collected.items()}


def _expected_axes(config: GenerationConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return authoritative boundary-inclusive axes from the resolved grid."""
    grid = config.scientific_values["grid"]
    return (
        np.linspace(0.0, float(grid["Lx"]), int(grid["nx"]), dtype=np.float64),
        np.linspace(0.0, float(grid["Ly"]), int(grid["ny"]), dtype=np.float64),
    )


def _static_fields(
    config: GenerationConfig,
    exports: Sequence[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize the stationary export, one row per grid node, onto y-by-x arrays."""
    contract = _contract(config, profiles.STEADY_FLOW_EXPORT_ROLE)
    mapped = _mapped_table(_role_paths(exports, profiles.STEADY_FLOW_EXPORT_ROLE), contract)
    x_axis, y_axis = _expected_axes(config)
    x_indices = [_axis_index(float(value), x_axis, label="static x") for value in mapped["x"]]
    y_indices = [_axis_index(float(value), y_axis, label="static y") for value in mapped["y"]]
    node_count = x_axis.size * y_axis.size
    if len(x_indices) != node_count or len(set(zip(y_indices, x_indices, strict=True))) != node_count:
        msg = "Static export does not contain every node of the Cartesian grid exactly once within coordinate tolerance."
        raise ValueError(msg)
    field_names = profiles.static_field_names(config.profile.id)
    arrays: np.ndarray = np.empty((len(field_names), y_axis.size, x_axis.size), dtype=np.float64)
    arrays[:, y_indices, x_indices] = [mapped[name] for name in field_names]
    determinant = arrays[0] * arrays[2] - arrays[1] ** 2
    if np.any(arrays[0] <= 0) or np.any(arrays[2] <= 0) or np.any(determinant <= 0):
        msg = "Canonical static permeability tensor is not positive definite."
        raise ValueError(msg)
    porosity = arrays[field_names.index("eps_bed")]
    if np.any((porosity <= 0) | (porosity >= 1)):
        msg = "Canonical static porosity must lie strictly inside (0, 1)."
        raise ValueError(msg)
    return x_axis, y_axis, arrays


def _transient_time_error(**evidence: float | list[Any]) -> ValueError:
    """Return the state-time error naming what deviates, each non-empty list cut to eight entries."""
    named = {name: value[:8] if isinstance(value, list) else value for name, value in evidence.items() if value != []}
    return ValueError("Transient state-time contract violation: " + json.dumps(named, sort_keys=True, separators=(",", ":")))


def _classify_transient_times(
    times: np.ndarray,
    time_contract: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, int | None, int | None]:
    """Classify configured states, one exact stop, and one ignorable final overshoot."""
    values = np.asarray(times, dtype=np.float64)
    start = float(time_contract["start"])
    stop = float(time_contract["stop"])
    interval = float(time_contract["interval"])
    expected = np.asarray(time_contract["regular_times"], dtype=np.float64)
    tolerance = time_classification_tolerance(time_contract)
    nonfinite_count = int(np.count_nonzero(~np.isfinite(values)))
    pairs = [(before, after) for before, after in pairwise(values.tolist()) if not before < after]
    if nonfinite_count or pairs or abs(float(values[0]) - start) > tolerance:
        raise _transient_time_error(first_time_h=float(values[0]), nonfinite_time_count=nonfinite_count, nonmonotonic_pairs_h=pairs)

    positions_by_regular: dict[int, list[int]] = {}
    inside: list[int] = []
    beyond: list[int] = []
    for position, value in enumerate(values):
        regular_index = round((float(value) - start) / interval)
        regular_value = start + regular_index * interval
        if 0 <= regular_index < expected.size and abs(float(value) - regular_value) <= tolerance:
            positions_by_regular.setdefault(regular_index, []).append(position)
        elif float(value) > stop + tolerance:
            beyond.append(position)
        else:
            inside.append(position)
    duplicates = [float(expected[index]) for index, positions in positions_by_regular.items() if len(positions) > 1]
    missing = [float(expected[index]) for index in range(expected.size) if index not in positions_by_regular]
    unexpected, post_horizon = values[inside].tolist(), values[beyond].tolist()
    regular_indices = sorted(positions_by_regular)
    if (
        duplicates
        or regular_indices != list(range(len(regular_indices)))
        or len(inside) + len(beyond) > 1
        or (beyond and (beyond[0] != values.size - 1 or missing))
    ):
        raise _transient_time_error(
            duplicate_times_h=duplicates,
            missing_expected_times_h=missing,
            unexpected_inside_horizon_times_h=unexpected,
            post_horizon_times_h=post_horizon,
        )
    exact_position = inside[0] if inside else None
    post_position = beyond[0] if beyond else None
    if exact_position is not None:
        exact_time = float(values[exact_position])
        last_regular_time = float(expected[regular_indices[-1]])
        # Strictly after the last regular state and before the next configured tick.
        between_ticks = last_regular_time + tolerance < exact_time < last_regular_time + interval - tolerance
        if exact_position != values.size - 1 or not between_ticks:
            # A skipped regular state before the candidate shows as a configured tick missing before it.
            raise _transient_time_error(
                missing_expected_times_h=[time for time in missing if time < exact_time], unexpected_inside_horizon_times_h=unexpected
            )
    regular_positions = np.asarray([positions_by_regular[index][0] for index in regular_indices], dtype=np.int64)
    return expected[regular_indices], regular_positions, exact_position, post_position


def _axis_index(value: float, axis: np.ndarray, *, label: str) -> int:
    """Return one authoritative coordinate index within canonical tolerance."""
    insertion = int(np.searchsorted(axis, value))
    candidates = [index for index in (insertion - 1, insertion) if 0 <= index < axis.size]
    if not candidates:
        message = f"Export {label} coordinate {value!r} lies outside the authoritative grid."
        raise ValueError(message)
    index = min(candidates, key=lambda candidate: abs(float(axis[candidate]) - value))
    if abs(float(axis[index]) - value) > _COORDINATE_ATOL:
        message = f"Export {label} coordinate {value!r} lies outside the authoritative grid."
        raise ValueError(message)
    return index


def _transient_fields(
    config: GenerationConfig,
    exports: Sequence[Any],
    *,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float | None, np.ndarray | None, float | None, np.ndarray | None]:
    """Stream one native wide export into regular and diagnostic state arrays."""
    contract = _contract(config, profiles.TRANSIENT_RAW_EXPORT_ROLE)
    paths = _role_paths(exports, profiles.TRANSIENT_RAW_EXPORT_ROLE)
    if len(paths) != 1:
        message = "Native wide transient admission requires exactly one configured Spreadsheet export."
        raise ValueError(message)
    expected_logical = tuple(contract["units"])
    if tuple(contract["columns"]) != expected_logical:
        unresolved = [logical for logical in expected_logical if logical not in contract["columns"]]
        message = f"Export role {profiles.TRANSIENT_RAW_EXPORT_ROLE!r} cannot be ingested until mappings are confirmed for {unresolved}."
        raise RuntimeError(message)
    source_by_logical = {logical: str(source) for logical, source in contract["columns"].items()}
    expected_units = {source_by_logical[logical]: str(contract["units"][logical]) for logical in expected_logical}
    path = paths[0]
    table = spreadsheet_contract.read_comsol_spreadsheet(
        path,
        delimiter=str(contract["delimiter"]),
        include_values=False,
        repeated_temporal_descriptors=True,
    )
    groups = spreadsheet_contract.group_temporal_columns(
        table.raw_header,
        expected_units=expected_units,
    )
    numeric_rows = spreadsheet_contract.iter_comsol_spreadsheet_numeric_rows(
        path,
        delimiter=str(contract["delimiter"]),
        width=table.column_count,
    )
    try:
        first_row = next(numeric_rows)
    except StopIteration as error:
        message = "Native wide transient export contains no numeric state-time evidence."
        raise ValueError(message) from error
    source_t = source_by_logical["t"]
    observed_numeric_times = np.asarray(
        [float(first_row[group.column_index(source_t)]) for group in groups],
        dtype=np.float64,
    )
    regular_times, regular_positions, irregular_position, post_horizon_position = _classify_transient_times(
        observed_numeric_times,
        config.scientific_values["time"],
    )
    expected_rows = x_axis.size * y_axis.size
    if table.row_count != expected_rows:
        message = (
            "Native wide transient export must contain exactly one row per authoritative "
            f"grid node; expected={expected_rows}, observed={table.row_count}."
        )
        raise ValueError(message)
    regular_fields = np.full(
        (regular_times.size, len(profiles.TRANSIENT_FIELD_NAMES), y_axis.size, x_axis.size),
        np.nan,
        dtype=np.float64,
    )
    exact_stop_fields = (
        None
        if irregular_position is None
        else np.full(
            (len(profiles.TRANSIENT_FIELD_NAMES), y_axis.size, x_axis.size),
            np.nan,
            dtype=np.float64,
        )
    )
    post_horizon_fields = (
        None
        if post_horizon_position is None
        else np.full(
            (len(profiles.TRANSIENT_FIELD_NAMES), y_axis.size, x_axis.size),
            np.nan,
            dtype=np.float64,
        )
    )
    regular_target = {int(position): index for index, position in enumerate(regular_positions)}
    occupied = np.zeros((y_axis.size, x_axis.size), dtype=bool)
    time_tolerance = time_classification_tolerance(config.scientific_values["time"])
    row_count = 0
    for row in chain((first_row,), numeric_rows):
        row_count += 1
        first = groups[0]
        reference_x = float(row[first.column_index(source_by_logical["x"])])
        reference_y = float(row[first.column_index(source_by_logical["y"])])
        x_index = _axis_index(reference_x, x_axis, label="x")
        y_index = _axis_index(reference_y, y_axis, label="y")
        if occupied[y_index, x_index]:
            message = f"Native wide transient export repeats grid coordinate {(reference_x, reference_y)}."
            raise ValueError(message)
        occupied[y_index, x_index] = True
        row_numeric_times = np.asarray(
            [float(row[group.column_index(source_by_logical["t"])]) for group in groups],
            dtype=np.float64,
        )
        if not np.allclose(row_numeric_times, observed_numeric_times, rtol=0.0, atol=time_tolerance):
            message = "Native wide transient numeric t columns must be spatially constant within canonical tolerance."
            raise ValueError(message)
        # The tolerance above admits a reversed pair of states closer than twice it, and two states may share a header time.
        if np.any(np.diff(row_numeric_times) <= 0.0):
            message = "Native wide transient numeric t columns must strictly increase across states on every grid node."
            raise ValueError(message)
        for state_index, group in enumerate(groups):
            numeric_time = float(row_numeric_times[state_index])
            if not group.admits_numeric_time(numeric_time, atol=time_tolerance):
                message = f"Native wide transient numeric t disagrees with header-owned time {group.state_time:g}: observed={numeric_time!r}."
                raise ValueError(message)
            state_x = float(row[group.column_index(source_by_logical["x"])])
            state_y = float(row[group.column_index(source_by_logical["y"])])
            if abs(state_x - reference_x) > _COORDINATE_ATOL or abs(state_y - reference_y) > _COORDINATE_ATOL:
                message = f"Native wide transient x/y coordinates disagree across state {group.state_time:g}."
                raise ValueError(message)
            if state_index in regular_target:
                target = regular_fields[regular_target[state_index]]
            elif state_index == irregular_position and exact_stop_fields is not None:
                target = exact_stop_fields
            elif state_index == post_horizon_position and post_horizon_fields is not None:
                # Retain the excluded state only long enough to validate raw final evidence.
                target = post_horizon_fields
            else:
                message = "Transient state ownership is inconsistent with canonical time classification."
                raise RuntimeError(message)
            for field_index, logical in enumerate(profiles.TRANSIENT_FIELD_NAMES):
                target[field_index, y_index, x_index] = row[group.column_index(source_by_logical[logical])]
    if row_count != table.row_count:
        message = f"Native wide transient streaming lost numeric rows: inspected={table.row_count}, converted={row_count}."
        raise RuntimeError(message)
    if (
        not occupied.all()
        or not np.isfinite(regular_fields).all()
        or (exact_stop_fields is not None and not np.isfinite(exact_stop_fields).all())
        or (post_horizon_fields is not None and not np.isfinite(post_horizon_fields).all())
    ):
        message = "Native wide transient export contains an incomplete grid or non-finite admitted fields."
        raise ValueError(message)
    exact_stop_time = None if irregular_position is None else float(observed_numeric_times[irregular_position])
    post_horizon_time = None if post_horizon_position is None else float(observed_numeric_times[post_horizon_position])
    return regular_times, regular_fields, exact_stop_time, exact_stop_fields, post_horizon_time, post_horizon_fields


def _ordered_values(config: GenerationConfig, exports: Sequence[Any], role: str, names: tuple[str, ...]) -> np.ndarray:
    """Return one exact ordered global or final-status table."""
    contract = _contract(config, role)
    mapped = _mapped_table(_role_paths(exports, role), contract)
    lengths = {array.size for array in mapped.values()}
    if len(lengths) != 1:
        msg = f"Mapped export role {role!r} has inconsistent field lengths."
        raise ValueError(msg)
    values = np.column_stack([mapped[name] for name in names]).astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        msg = f"Mapped export role {role!r} contains non-finite values."
        raise ValueError(msg)
    return values


def _state_time(regular_time: np.ndarray, *later: float | None) -> np.ndarray:
    """Return the regular states' times followed by those of the later states that exist (exact stop, post-horizon state)."""
    return np.concatenate((regular_time, np.asarray([time for time in later if time is not None], dtype=np.float64)))


def _require_non_negative_water_states(
    regular_time: np.ndarray,
    regular_fields: np.ndarray,
    exact_stop_time: float | None,
    exact_stop_fields: np.ndarray | None,
    post_horizon_time: float | None,
    post_horizon_fields: np.ndarray | None,
) -> None:
    """Raise ``NegativeWaterStateError`` when a stored or the excluded post-horizon state holds a negative w_surf or w_int value."""
    # The excluded post-horizon state still counts, so the horizon admission never meets a negative state as a generic error.
    state_time = _state_time(regular_time, exact_stop_time, post_horizon_time)
    states = [*regular_fields, *(fields for fields in (exact_stop_fields, post_horizon_fields) if fields is not None)]
    evidence: dict[str, Any] = {
        "stored_state_count": int(regular_time.size) + (exact_stop_fields is not None),
        "post_horizon_state_checked": post_horizon_fields is not None,
    }
    negative_states = np.zeros(state_time.size, dtype=bool)
    lowest = np.full(state_time.size, np.inf)
    for name in _WATER_STATE_FIELDS:
        index = profiles.TRANSIENT_FIELD_NAMES.index(name)
        minima = np.asarray([np.min(state[index]) for state in states], dtype=np.float64)
        counts = np.asarray([np.count_nonzero(state[index] < 0.0) for state in states], dtype=np.int64)
        evidence[name] = {
            "unit": profiles.TRANSIENT_FIELD_UNITS[index],
            "minimum": float(minima.min()),
            "negative_value_count": int(counts.sum()),
            "negative_state_count": int(np.count_nonzero(counts)),
        }
        negative_states |= counts > 0
        lowest = np.minimum(lowest, minima)
    if not negative_states.any():
        return
    negative_times = state_time[negative_states]
    evidence["first_negative_time_h"] = float(negative_times[0])
    evidence["last_negative_time_h"] = float(negative_times[-1])
    evidence["minimum_time_h"] = float(state_time[int(np.argmin(lowest))])
    raise NegativeWaterStateError(evidence, post_horizon_time=post_horizon_time)


def transient_bulk_moisture_tolerance(
    config: GenerationConfig,
) -> tuple[float, float]:
    """Return the configured semantic tolerance for transient bulk moisture."""
    tolerance = config.scientific_values["validation"]["transient_bulk_moisture"]
    return float(tolerance["rtol"]), float(tolerance["atol"])


def evaluate_transient_bulk_moisture_consistency(
    config: GenerationConfig,
    static_fields: np.ndarray,
    regular_fields: np.ndarray,
    exact_stop_fields: np.ndarray | None,
    global_values: np.ndarray,
    *,
    f_surf: float,
) -> TransientBulkMoistureConsistency:
    """Reconstruct and compare the canonical transient bulk-moisture series."""
    rho_bu_dry = static_fields[profiles.TRANSIENT_STATIC_FIELD_NAMES.index("rho_bu_dry")]
    surface_index = profiles.TRANSIENT_FIELD_NAMES.index("w_surf")
    interior_index = profiles.TRANSIENT_FIELD_NAMES.index("w_int")
    states = iter(regular_fields) if exact_stop_fields is None else chain(iter(regular_fields), (exact_stop_fields,))
    weights = np.ones_like(rho_bu_dry, dtype=np.float64)
    weights[[0, -1], :] *= 0.5
    weights[:, [0, -1]] *= 0.5
    expected = np.asarray(
        [
            domain.moisture.bulk_wet_basis_moisture(
                domain.moisture.granular_water_content(
                    state[surface_index],
                    state[interior_index],
                    f_surf,
                ),
                rho_bu_dry,
                cell_weights=weights,
            )
            for state in states
        ],
        dtype=np.float64,
    )
    column = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("X_wb_bulk")]
    if not np.isfinite(expected).all():
        message = "Reconstructed X_wb_bulk contains non-finite values."
        raise ValueError(message)
    rtol, atol = transient_bulk_moisture_tolerance(config)
    return TransientBulkMoistureConsistency(
        exported=np.asarray(column, dtype=np.float64),
        reconstructed=expected,
        rtol=rtol,
        atol=atol,
        matches=bool(np.allclose(column, expected, rtol=rtol, atol=atol)),
    )


def _schedule_values(
    case_payload: Mapping[str, Any],
    work_directory: Path,
) -> np.ndarray:
    """Read the schedule CSV that COMSOL consumed in its work directory; its recorded digest binds the authored table."""
    spec = case_payload["input_contract"]["schedule"]
    path = work_directory / spec["filename"]
    if common.serialization.file_sha256(path) != case_payload["input_files"][path.name]["sha256"]:
        msg = "Schedule adapter bytes changed after case-input identity was computed."
        raise RuntimeError(msg)
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines(), delimiter=spec["delimiter"]))
    return np.asarray([[float(item) for item in row] for row in rows[1:]], dtype=np.float64)


def _outside_unit_interval(values: np.ndarray) -> np.ndarray:
    """Return values outside [0, 1] beyond binary64 roundoff residue."""
    return (values < -_UNIT_INTERVAL_ROUNDOFF_ATOL) | (values > 1.0 + _UNIT_INTERVAL_ROUNDOFF_ATOL)


def transient_initial_state_tolerance(config: GenerationConfig) -> tuple[float, float]:
    """Return the configured semantic tolerance for transient initial states."""
    tolerance = config.scientific_values["validation"]["transient_initial_state"]
    return float(tolerance["rtol"]), float(tolerance["atol"])


def transient_initial_state_matches(
    config: GenerationConfig,
    actual: np.ndarray,
    expected: np.ndarray,
) -> bool:
    """Return whether a solved transient initial state is semantically canonical."""
    rtol, atol = transient_initial_state_tolerance(config)
    return bool(np.allclose(actual, expected, rtol=rtol, atol=atol))


def _global_range_diagnostics(
    f_wet: np.ndarray,
    vapor_in: np.ndarray,
    vapor_out: np.ndarray,
) -> list[validation_policy.DiagnosticRecord]:
    """Return advisory finite global-range diagnostics; signed m_dot_evap is two-way sorption and has no preferred sign."""
    records: list[validation_policy.DiagnosticRecord] = []
    diagnostic_sources = ("source_export:global_timeseries.csv", "source_export:final_status.csv")
    if np.any(_outside_unit_interval(f_wet)):
        records.append(
            validation_policy.diagnostic_record(
                "physical_range_unexpected",
                severity="warning",
                stage="diagnostics",
                message="Finite global f_wet_dm values extend outside the preferred [0, 1] range.",
                metrics={"minimum": float(np.min(f_wet)), "maximum": float(np.max(f_wet))},
                thresholds={"minimum": 0.0, "maximum": 1.0},
                source_artifacts=diagnostic_sources,
            )
        )
    minimum_flows = {
        "m_dot_v_in": float(np.min(vapor_in)),
        "m_dot_v_out": float(np.min(vapor_out)),
    }
    if any(value < 0.0 for value in minimum_flows.values()):
        records.append(
            validation_policy.diagnostic_record(
                "physical_range_unexpected",
                severity="warning",
                stage="diagnostics",
                message="One or more finite exported mass-flow series use an unexpected negative sign.",
                metrics=minimum_flows,
                thresholds={"preferred_minimum": 0.0},
                source_artifacts=("source_export:global_timeseries.csv",),
            )
        )
    return records


def _water_balance(global_values: np.ndarray) -> dict[str, Any]:
    """Return the total-water closure from the first to the last stored row with the cumulative boundary masses, in kg."""
    names = profiles.GLOBAL_FIELD_NAMES

    def change(name: str) -> float:
        column = global_values[:, names.index(name)]
        return float(column[-1] - column[0])

    removed = change("M_v_out") - change("M_v_in")
    # The direct fall of the stored grain and gas water, so a small loss never cancels out of a large outflow.
    lost = -(change("m_w_gr") + change("m_v_gas"))
    closure = removed - lost
    return {
        "closure_kg": closure,
        "net_vapour_removed_kg": removed,
        "relative_closure": closure / removed if removed > 0.0 else None,
        "water_lost_kg": lost,
    }


def _water_balance_diagnostics(global_values: np.ndarray) -> list[validation_policy.DiagnosticRecord]:
    """Return the advisory for an M_v_in or M_v_out accumulator off zero at the start or M_v_out decreasing; the closure is QA only."""
    names = profiles.GLOBAL_FIELD_NAMES
    cumulative = global_values[:, [names.index("M_v_in"), names.index("M_v_out")]]
    # Per accumulator, so the larger one never hides a start offset of the smaller.
    tolerance = _CUMULATIVE_MASS_RELATIVE_TOLERANCE * np.max(np.abs(cumulative), axis=0)
    start = cumulative[0]
    # Below the running maximum, so a drop spread over several rows counts in full.
    decrease = float(np.max(np.maximum.accumulate(cumulative[:, 1]) - cumulative[:, 1]))
    if np.all(np.abs(start) <= tolerance) and decrease <= tolerance[1]:
        return []
    return [
        validation_policy.diagnostic_record(
            "water_balance_tolerance_exceeded",
            severity="warning",
            stage="diagnostics",
            message="A cumulative vapour mass M_v_in or M_v_out starts off zero, or M_v_out falls.",
            metrics={"M_v_in_start_kg": float(start[0]), "M_v_out_start_kg": float(start[1]), "M_v_out_maximum_decrease_kg": decrease},
            thresholds={"M_v_in_absolute_kg": float(tolerance[0]), "M_v_out_absolute_kg": float(tolerance[1])},
            source_artifacts=("source_export:global_timeseries.csv",),
        )
    ]


def _inlet_qa(case_payload: Mapping[str, Any], x_axis: np.ndarray, static_fields: np.ndarray, profile_id: str) -> dict[str, float | None]:
    """
    Return the airflow QA fields of the static velocity v.

    The inlet generator's realised and drawn steepness g, r = min interior v / trapezoidal mean v on the inlet row y = min, and the air
    balance gap 100 |Q_top - Q_bottom| / |Q_bottom| with Q the trapezoidal integral of v over x on the last and the first row.
    """
    boundary = case_payload["spatial_diagnostics"]["pressure_boundary"]
    v = static_fields[profiles.static_field_names(profile_id).index("v")]
    # The two wall nodes are excluded from the minimum only (prototype T31); a negative r means backflow. Without an
    # interior node (nx < 3) or with a zero row mean, r is undefined.
    interior = v[0, 1:-1]
    inflow, outflow = (float(np.trapezoid(v[row], x_axis)) for row in (0, -1))
    mean = inflow / float(x_axis[-1] - x_axis[0])
    return {
        "inlet_g": float(boundary["steepness_realised"]),
        "inlet_g_drawn": float(boundary["steepness_drawn"]),
        "inlet_ratio_r": float(np.min(interior)) / mean if interior.size and mean != 0.0 else None,
        "air_balance_gap_percent": 100.0 * abs(outflow - inflow) / abs(inflow) if inflow != 0.0 else None,
    }


def _heat_capacity_flow(config: GenerationConfig, static_fields: np.ndarray, state: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray) -> float:
    """
    Return ``Lz * integral((T - T_flow_ref) * u . grad(rho_g * C_p,g))`` over the bed in W for one stored state.

    The heat equation carries the air as ``rho_g C_p,g u . grad(T)``. The difference of the edge flows H_out - H_in is the integral of
    ``div((T - T_flow_ref) rho_g C_p,g u)``, which also holds this term, because the heat capacity of the air changes along the bed.
    """
    fixed = config.scientific_values["scientific_fixed_values"]
    names, state_names = profiles.static_field_names(profiles.TRANSIENT_DRYING_PROFILE), profiles.TRANSIENT_FIELD_NAMES
    u, v, p = (static_fields[names.index(name)].astype(np.float64) for name in ("u", "v", "p"))
    temperature, phi = (torch.as_tensor(state[state_names.index(name)], dtype=torch.float64) for name in ("T", "phi"))
    air = (phi, temperature, torch.as_tensor(p + float(fixed["p_ref"])), float(fixed["M_v"]))
    capacity = (domain.moist_air.moist_air_density(*air) * domain.moist_air.moist_air_heat_capacity(*air)).numpy()
    # Second order also at the edges, which needs three points per axis; the smallest admitted grid has two.
    along_y, along_x = np.gradient(capacity, y_axis, x_axis, edge_order=min(2, min(capacity.shape) - 1))
    flow = (temperature.numpy() - float(fixed["T_flow_ref"])) * (u * along_x + v * along_y)
    return float(config.scientific_values["grid"]["Lz"]) * float(np.trapezoid(np.trapezoid(flow, x_axis, axis=1), y_axis))


def _transient_qa(
    config: GenerationConfig,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    static_fields: np.ndarray,
    state_time: np.ndarray,
    regular_fields: np.ndarray,
    exact_stop_fields: np.ndarray | None,
    global_values: np.ndarray,
    *,
    stop_time: float,
    f_surf: float,
) -> dict[str, float | None]:
    """
    Return the transient QA fields over the stored states and the aligned global series.

    The water gap is T22's closure, |lost - net vapour removed| / lost with lost the decrease of grain and gas water;
    the energy closure is the stored-energy residual from the stored time nearest _ENERGY_START_HOURS to the last one over
    the latent heat of the grain water lost in the whole run (``None`` when none is lost or nothing is stored after that time).
    Its latent heat is h_fg times the fall of m_w_gr, which the solver integrates, and its heat flows, with the advected change of
    the air's heat capacity (:func:`_heat_capacity_flow`), are trapezoidal over the stored times;
    the stop offset is the stop minus the first crossing of f_wet_dm through f_wet_dm_max on the stored times, as the
    Dataset completion record computes it. The field extremes and the largest number of cells above HUMID_PHI in one
    state read the states as case.h5 stores them (float32). An undefined ratio is ``None``.
    """
    names = profiles.GLOBAL_FIELD_NAMES

    def column(name: str) -> np.ndarray:
        return global_values[:, names.index(name)]

    fixed = config.scientific_values["scientific_fixed_values"]
    balance = _water_balance(global_values)
    lost = balance["water_lost_kg"]
    seconds = column("t") * _SECONDS_PER_HOUR
    grain_water = column("m_w_gr")
    sink = float(fixed["h_fg"]) * float(grain_water[0] - grain_water[-1])
    start = int(np.argmin(np.abs(column("t") - _ENERGY_START_HOURS)))
    heat_flow = column("H_in") - column("H_out") - column("Q_wall") - column("S_w")
    crossing, reached = domain.time_axis.first_crossing(state_time, column("f_wet_dm"), float(fixed["f_wet_dm_max"]))
    state_names = profiles.TRANSIENT_FIELD_NAMES
    phi_index, surface, interior = (state_names.index(name) for name in ("phi", "w_surf", "w_int"))
    initial = domain.moisture.granular_water_content(regular_fields[0, surface], regular_fields[0, interior], f_surf)
    phi_max, humid_cells, ratio_max = -np.inf, 0, -np.inf
    # One state at a time, so no stacked copy of the trajectory is made.
    with np.errstate(divide="ignore", invalid="ignore"):
        for row, state in enumerate(regular_fields if exact_stop_fields is None else chain(regular_fields, (exact_stop_fields,))):
            if row >= start:
                heat_flow[row] += _heat_capacity_flow(config, static_fields, state, x_axis, y_axis)
            phi_max = max(phi_max, float(np.max(state[phi_index])))
            humid_cells = max(humid_cells, int(np.count_nonzero(state[phi_index] > HUMID_PHI)))
            water = domain.moisture.granular_water_content(state[surface], state[interior], f_surf)
            ratio_max = max(ratio_max, float(np.max(water / initial)))
    stored = float(column("E_bed")[-1] - column("E_bed")[start])
    residual = stored + float(fixed["h_fg"]) * float(grain_water[start] - grain_water[-1]) - float(np.trapezoid(heat_flow[start:], seconds[start:]))
    return {
        "water_balance_gap_percent": 100.0 * abs(balance["closure_kg"]) / lost if lost > 0.0 else None,
        "energy_closure_percent": 100.0 * residual / sink if sink != 0.0 and start < seconds.size - 1 else None,
        "phi_max": phi_max,
        "phi_humid_cells_max": float(humid_cells),
        "moisture_ratio_max": ratio_max,
        "stop_offset_hours": stop_time - crossing if reached and crossing is not None else None,
    }


def _qa_record(values: Mapping[str, float | None], units: Mapping[str, str]) -> dict[str, Any]:
    """Return the one persisted QA mapping; a value that is not finite (a zero denominator) is recorded as ``None``."""
    return {
        "values": {name: (value if (value := values[name]) is not None and np.isfinite(value) else None) for name in units},
        "units": dict(units),
    }


def validate_case_qa(record: Any, *, profile: str) -> dict[str, Any]:
    """
    Admit one persisted per-case QA record read back from status.json.

    The record must hold exactly the profile's QA fields with their units, each value a finite float or null.

    Raises
    ------
    ValueError
        If the record is not a mapping holding exactly the profile's fields and units.

    """
    units = _TRANSIENT_QA_UNITS if profile == profiles.TRANSIENT_DRYING_PROFILE else _INLET_QA_UNITS
    values = record.get("values") if isinstance(record, dict) else None
    if (
        not isinstance(record, dict)
        or not isinstance(values, dict)
        or set(record) != {"values", "units"}
        or record["units"] != units
        or set(values) != set(units)
        or any(value is not None and not (isinstance(value, float) and np.isfinite(value)) for value in values.values())
    ):
        msg = f"A {profile} per-case QA record must hold exactly the profile's QA fields with their units, each finite or null."
        raise ValueError(msg)
    return record


def _derived_final_status_values(
    static_fields: np.ndarray,
    state_fields: np.ndarray,
    global_row: np.ndarray,
    *,
    state_time: float,
    f_surf: float,
) -> dict[str, float]:
    """Derive one complete final-status row from aligned field and global evidence."""
    state_names = profiles.TRANSIENT_FIELD_NAMES
    final_water = domain.moisture.granular_water_content(
        state_fields[state_names.index("w_surf")],
        state_fields[state_names.index("w_int")],
        f_surf,
    )
    rho_bu_dry = static_fields[profiles.TRANSIENT_STATIC_FIELD_NAMES.index("rho_bu_dry")]
    final_x_wb = domain.moisture.wet_basis_moisture(final_water, rho_bu_dry)
    return {
        "t_final": state_time,
        "f_wet_dm_final": float(global_row[profiles.GLOBAL_FIELD_NAMES.index("f_wet_dm")]),
        "X_wb_bulk_final": float(global_row[profiles.GLOBAL_FIELD_NAMES.index("X_wb_bulk")]),
        "X_wb_max_final": float(np.max(final_x_wb)),
        "T_min_final": float(np.min(state_fields[state_names.index("T")])),
        "T_max_final": float(np.max(state_fields[state_names.index("T")])),
        "phi_min_final": float(np.min(state_fields[state_names.index("phi")])),
        "phi_max_final": float(np.max(state_fields[state_names.index("phi")])),
    }


def _require_aligned_series(config: GenerationConfig, exported_time: np.ndarray, global_values: np.ndarray, final_status: np.ndarray) -> None:
    """Require one global row at every exported state, a post-horizon one included, and one final-status row at the last of them."""
    tolerance = time_classification_tolerance(config.scientific_values["time"])
    global_time = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("t")]
    if global_time.shape != exported_time.shape or not np.allclose(global_time, exported_time, rtol=0.0, atol=tolerance):
        message = f"The global series must hold exactly one row at the time of each of the {exported_time.size} exported states."
        raise ValueError(message)
    final_time = final_status[:, profiles.FINAL_STATUS_FIELDS.index("t_final")]
    if final_time.shape != (1,) or abs(float(final_time[0]) - float(exported_time[-1])) > tolerance:
        message = f"Final Status must hold exactly one row at the time of the last exported state, t={float(exported_time[-1])!r} h."
        raise ValueError(message)


def _admit_transient_output_horizon(
    regular_time: np.ndarray,
    static_fields: np.ndarray,
    regular_fields: np.ndarray,
    exact_stop_time: float | None,
    exact_stop_fields: np.ndarray | None,
    post_horizon_time: float | None,
    post_horizon_fields: np.ndarray | None,
    global_values: np.ndarray,
    final_status: np.ndarray,
    *,
    f_surf: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Require the raw final status to match one post-horizon state, then exclude that state."""
    if post_horizon_time is None or post_horizon_fields is None:
        return global_values, final_status
    raw_expected = _derived_final_status_values(
        static_fields,
        post_horizon_fields,
        global_values[-1],
        state_time=post_horizon_time,
        f_surf=f_surf,
    )
    inconsistent = [
        name
        for name, observed in zip(profiles.FINAL_STATUS_FIELDS, final_status[0], strict=True)
        if not np.isclose(observed, raw_expected[name], rtol=FINAL_STATUS_CONSISTENCY_RTOL, atol=FINAL_STATUS_CONSISTENCY_ATOL)
    ]
    if inconsistent:
        message = f"The raw final status conflicts with the post-horizon state at t={post_horizon_time!r} h in {inconsistent}."
        raise ValueError(message)

    canonical_global = global_values[:-1].copy()
    canonical_values = _derived_final_status_values(
        static_fields,
        regular_fields[-1] if exact_stop_fields is None else exact_stop_fields,
        canonical_global[-1],
        state_time=float(_state_time(regular_time, exact_stop_time)[-1]),
        f_surf=f_surf,
    )
    return canonical_global, np.asarray([[canonical_values[name] for name in profiles.FINAL_STATUS_FIELDS]], dtype=np.float64)


def _transient_output_diagnostics(
    config: GenerationConfig,
    static_fields: np.ndarray,
    regular_fields: np.ndarray,
    exact_stop_fields: np.ndarray | None,
    global_values: np.ndarray,
    final_status: np.ndarray,
    *,
    f_surf: float,
) -> list[validation_policy.DiagnosticRecord]:
    """Return advisory scientific diagnostics of the series that ``_require_aligned_series`` admitted."""
    final = {name: float(value) for name, value in zip(profiles.FINAL_STATUS_FIELDS, final_status[0], strict=True)}
    records: list[validation_policy.DiagnosticRecord] = []
    diagnostic_sources = ("source_export:global_timeseries.csv", "source_export:final_status.csv")
    f_wet = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("f_wet_dm")]
    evaporation = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("m_dot_evap")]
    vapor_in = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("m_dot_v_in")]
    vapor_out = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("m_dot_v_out")]
    records.extend(_global_range_diagnostics(f_wet, vapor_in, vapor_out))
    records.extend(_water_balance_diagnostics(global_values))

    consistency_metrics: dict[str, float] = {}
    # No f_wet_dm_final comparison: _status refuses every case whose value is off the series' last one at these tolerances.
    comparisons = {"X_wb_bulk_final": float(global_values[-1, profiles.GLOBAL_FIELD_NAMES.index("X_wb_bulk")])}
    for name, expected in comparisons.items():
        observed = float(final[name])
        if not np.isclose(observed, expected, rtol=FINAL_STATUS_CONSISTENCY_RTOL, atol=FINAL_STATUS_CONSISTENCY_ATOL):
            consistency_metrics[f"{name}_observed"] = observed
            consistency_metrics[f"{name}_derived"] = expected

    static_names = profiles.TRANSIENT_STATIC_FIELD_NAMES
    rho_bu_dry = static_fields[static_names.index("rho_bu_dry")]
    x_initial = static_fields[static_names.index("X_0_db_field")]
    initial_water = rho_bu_dry * x_initial
    state_names = profiles.TRANSIENT_FIELD_NAMES
    initial_rtol, initial_atol = transient_initial_state_tolerance(config)
    initial_metrics: dict[str, float] = {}
    for name in ("w_surf", "w_int"):
        actual = regular_fields[0, state_names.index(name)]
        if not transient_initial_state_matches(config, actual, initial_water):
            initial_metrics[f"{name}_maximum_absolute_difference"] = float(np.max(np.abs(actual - initial_water)))
    if initial_metrics:
        records.append(
            validation_policy.diagnostic_record(
                "initial_state_tolerance_exceeded",
                severity="warning",
                stage="diagnostics",
                message="Solved initial moisture fields differ from the canonical reconstructed initial state.",
                metrics=initial_metrics,
                thresholds={"rtol": initial_rtol, "atol": initial_atol},
                source_artifacts=("source_export:transient_states.csv", "inputs/case.json"),
            )
        )

    final_state = regular_fields[-1] if exact_stop_fields is None else exact_stop_fields
    final_water = domain.moisture.granular_water_content(
        final_state[state_names.index("w_surf")],
        final_state[state_names.index("w_int")],
        f_surf,
    )
    final_x_wb = domain.moisture.wet_basis_moisture(final_water, rho_bu_dry)
    derived_maximum = float(np.max(final_x_wb))
    if not np.isclose(float(final["X_wb_max_final"]), derived_maximum, rtol=FINAL_STATUS_CONSISTENCY_RTOL, atol=FINAL_STATUS_CONSISTENCY_ATOL):
        consistency_metrics["X_wb_max_final_observed"] = float(final["X_wb_max_final"])
        consistency_metrics["X_wb_max_final_derived"] = derived_maximum
    final_temperature = final_state[state_names.index("T")]
    final_phi = final_state[state_names.index("phi")]
    extrema = {
        "T_min_final": float(np.min(final_temperature)),
        "T_max_final": float(np.max(final_temperature)),
        "phi_min_final": float(np.min(final_phi)),
        "phi_max_final": float(np.max(final_phi)),
    }
    for name, expected in extrema.items():
        observed = float(final[name])
        if not np.isclose(observed, expected, rtol=FINAL_STATUS_CONSISTENCY_RTOL, atol=FINAL_STATUS_CONSISTENCY_ATOL):
            consistency_metrics[f"{name}_observed"] = observed
            consistency_metrics[f"{name}_derived"] = expected
    if consistency_metrics:
        records.append(
            validation_policy.diagnostic_record(
                "final_status_consistency",
                severity="warning",
                stage="diagnostics",
                message="Finite Final Status values differ from independently reconstructed exported-state values.",
                metrics=consistency_metrics,
                thresholds={"rtol": FINAL_STATUS_CONSISTENCY_RTOL, "atol": FINAL_STATUS_CONSISTENCY_ATOL},
                source_artifacts=diagnostic_sources,
            )
        )
    # A relative humidity above one is the QA field phi_max (decision 247 D12 (a)), never a flag; a negative one stays one.
    if np.any(final_phi < -_UNIT_INTERVAL_ROUNDOFF_ATOL):
        records.append(
            validation_policy.diagnostic_record(
                "relative_humidity_excursion",
                severity="warning",
                stage="diagnostics",
                message="Solved relative humidity contains finite negative values.",
                metrics={"minimum": float(np.min(final_phi))},
                thresholds={"minimum": 0.0},
                source_artifacts=("source_export:transient_states.csv",),
            )
        )

    try:
        bulk = evaluate_transient_bulk_moisture_consistency(
            config,
            static_fields,
            regular_fields,
            exact_stop_fields,
            global_values,
            f_surf=f_surf,
        )
    except Exception as error:  # noqa: BLE001 -- optional diagnostics cannot invalidate admitted solver output
        records.append(
            validation_policy.diagnostic_record(
                "optional_diagnostic_unavailable",
                severity="warning",
                stage="diagnostics",
                message=f"Bulk-moisture reconstruction diagnostic was unavailable: {type(error).__name__}: {error}",
                source_artifacts=("source_export:transient_states.csv", "source_export:global_timeseries.csv"),
            )
        )
    else:
        if not bulk.matches:
            records.append(
                validation_policy.diagnostic_record(
                    "bulk_moisture_tolerance_exceeded",
                    severity="warning",
                    stage="diagnostics",
                    message="Exported bulk moisture differs from the weighted reconstructed series.",
                    metrics={"maximum_absolute_difference": float(np.max(np.abs(bulk.exported - bulk.reconstructed)))},
                    thresholds={"rtol": bulk.rtol, "atol": bulk.atol},
                    source_artifacts=("source_export:transient_states.csv", "source_export:global_timeseries.csv"),
                )
            )

    mass_balance = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("mt_mass_balance")]
    flow_scale = max(1.0e-30, float(np.max(np.abs(np.column_stack((evaporation, vapor_in, vapor_out))))))
    preferred = _MASS_BALANCE_PREFERRED_RELATIVE_TOLERANCE * flow_scale
    maximum_residual = float(np.max(np.abs(mass_balance)))
    if maximum_residual > preferred:
        records.append(
            validation_policy.diagnostic_record(
                "mass_balance_tolerance_exceeded",
                severity="warning",
                stage="diagnostics",
                message="Finite mass-balance residual exceeds the preferred scale-relative diagnostic tolerance.",
                metrics={"maximum_absolute_residual": maximum_residual, "flow_scale": flow_scale},
                thresholds={"relative": _MASS_BALANCE_PREFERRED_RELATIVE_TOLERANCE, "absolute": preferred},
                source_artifacts=("source_export:global_timeseries.csv",),
            )
        )
    return records


def _solver_diagnostics(
    metrics: Mapping[str, Any] | None,
) -> list[validation_policy.DiagnosticRecord]:
    """Return advisory diagnostics from final finite solver-progress evidence."""
    if metrics is None:
        return []
    records: list[validation_policy.DiagnosticRecord] = []
    for key, code, label in (
        ("time_failures", "solver_time_failure_count_high", "time-step failures"),
        ("nonlinear_failures", "solver_nonlinear_failure_count_high", "nonlinear failures"),
    ):
        value = metrics.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            records.append(
                validation_policy.diagnostic_record(
                    code,
                    severity="warning",
                    stage="diagnostics",
                    message=f"COMSOL reported {value} {label}; the solved output remains structurally admissible.",
                    metrics={key: value},
                    thresholds={"preferred_maximum": 0},
                    source_artifacts=("runtime/stdout.log",),
                )
            )
    step_size = metrics.get("step_size_seconds")
    if isinstance(step_size, (int, float)) and not isinstance(step_size, bool) and np.isfinite(step_size) and step_size > 0.0:
        records.append(
            validation_policy.diagnostic_record(
                "solver_step_size_small",
                severity="info",
                stage="diagnostics",
                message="Final accepted COMSOL step size was recorded for later quality review.",
                metrics={"final_step_size_seconds": float(step_size)},
                thresholds={},
                source_artifacts=("runtime/stdout.log",),
                quality_flag=False,
            )
        )
    return records


def validate_float32_conversion(values: np.ndarray, *, rtol: float, atol: float, label: str) -> np.ndarray:
    """Convert large fields only after explicit finite allclose validation."""
    source = np.asarray(values, dtype=np.float64)
    if not np.isfinite(source).all():
        msg = f"{label} contains non-finite values before float32 conversion."
        raise ValueError(msg)
    converted = source.astype(np.float32)
    source_flat = source.reshape(-1)
    converted_flat = converted.reshape(-1)
    maximum_error = 0.0
    for start in range(0, source_flat.size, _FLOAT32_VALIDATION_CHUNK_VALUES):
        stop = min(start + _FLOAT32_VALIDATION_CHUNK_VALUES, source_flat.size)
        restored = converted_flat[start:stop].astype(np.float64)
        source_chunk = source_flat[start:stop]
        if not np.allclose(source_chunk, restored, rtol=rtol, atol=atol):
            maximum_error = max(maximum_error, float(np.max(np.abs(source_chunk - restored))))
    if maximum_error > 0.0:
        msg = f"{label} float32 conversion exceeds configured tolerance; maximum absolute error={maximum_error}."
        raise ValueError(msg)
    return converted


def _json_attribute(value: Any) -> str:
    """Serialize structured HDF5 metadata canonically."""
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _source_hashes(
    exports: Sequence[Any],
    *,
    retention_policy: str,
    role_shapes: Mapping[str, tuple[int, int]],
) -> dict[str, dict[str, Any]]:
    """Return complete conversion evidence for every hash-admitted export."""
    if retention_policy not in {"full", "compact"}:
        message = f"Unsupported source-export retention policy: {retention_policy!r}."
        raise ValueError(message)
    role_counts: dict[str, int] = {}
    for item in exports:
        role_counts[item.role] = role_counts.get(item.role, 0) + 1
    evidence: dict[str, dict[str, Any]] = {}
    for item in exports:
        relative_name = item.relative_path.as_posix()
        shape = role_shapes.get(item.role) if role_counts[item.role] == 1 else None
        evidence[relative_name] = {
            "logical_role": item.role,
            "configured_relative_name": relative_name,
            "sha256": item.sha256,
            "size_bytes": item.size_bytes,
            "row_count": None if shape is None else shape[0],
            "column_count": None if shape is None else shape[1],
            "conversion_status": "converted",
            "retained": retention_policy == "full",
        }
    return evidence


def _status(
    config: GenerationConfig,
    *,
    transient_time: np.ndarray | None,
    exact_stop_time: float | None,
    post_horizon_time: float | None,
    final_status: np.ndarray | None,
    global_values: np.ndarray | None,
    runtime_seconds: float,
    diagnostics: Sequence[validation_policy.DiagnosticRecord],
    case_qa: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Derive status, reached at the first f_wet_dm crossing of the stored series, and keep observed QA without a pass tolerance.

    Only a reached case at or below the limit at its end may end before the horizon tick (transient_early_end otherwise);
    a final-status f_wet_dm_final outside [0, 1 + FRACTION_ROUNDOFF] (finite: the export reader refused non-finite ones) fails first, at any end
    (transient_final_status_out_of_range), and a case whose final status and stored series end on different sides of
    the limit, or differ beyond the Final-Status consistency tolerance, fails at any end (transient_target_disagreement).
    The stop is the stored axis end.
    """
    if transient_time is None or final_status is None or global_values is None:
        t_stop = None
        wet_final = None
        target_reached = None
        hit_t_max = None
        regular_states = 0
        last_regular = None
        mass_balance = None
        water_balance = None
    else:
        values = dict(zip(profiles.FINAL_STATUS_FIELDS, final_status[0], strict=True))
        wet_final = float(values["f_wet_dm_final"])
        # Checked first, so a value the Dataset completion or timing admission would refuse is named as out of range.
        if not 0.0 <= wet_final <= 1.0 + FRACTION_ROUNDOFF:
            raise TransientFinalStatusOutOfRangeError(final=wet_final)
        limit = float(config.scientific_values["scientific_fixed_values"]["f_wet_dm_max"])
        # Decision 250 (9) a: reached is the first crossing on the series the Dataset reads (every regular state, then the
        # exact stop), also when the case is wet again later; only a reached case at or below the limit may end early.
        series_wet = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("f_wet_dm")]
        target_reached = domain.time_axis.stored_series_crossing(transient_time, exact_stop_time, series_wet, limit)[1]
        # f_wet_dm_final stays COMSOL's (the Dataset compares it exactly), so it must lie on the stored series' side of the
        # limit and match its last value within the Dataset completion admission's tolerance, or the case fails here.
        series_last = float(series_wet[-1])
        matches = np.isclose(wet_final, series_last, rtol=FINAL_STATUS_CONSISTENCY_RTOL, atol=FINAL_STATUS_CONSISTENCY_ATOL)
        if (series_last <= limit) != (wet_final <= limit) or not matches:
            raise TransientTargetDisagreementError(series_last=series_last, final=wet_final, limit=limit)
        regular_states = int(transient_time.size)
        last_regular = float(transient_time[-1])
        # The stored axis end, not COMSOL's t_final (equal to it within the time tolerance, kept in case.h5): the first
        # crossing never lies after it, so the Dataset's stop offset is never negative.
        t_stop = last_regular if exact_stop_time is None else exact_stop_time
        time_contract = config.scientific_values["time"]
        stopped_at_target = target_reached and wet_final <= limit
        hit_t_max = require_transient_end_at_horizon(last_regular, exact_stop_time, target_reached=stopped_at_target, time_contract=time_contract)
        residual = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("mt_mass_balance")]
        maximum_position = int(np.argmax(np.abs(residual)))
        mass_balance = {
            "maximum_absolute": float(abs(residual[maximum_position])),
            "time_of_maximum_absolute": float(global_values[maximum_position, 0]),
            "final": float(residual[-1]),
            "unit": "kg/s",
            "acceptance_tolerance": None,
        }
        water_balance = {**_water_balance(global_values), "unit": "kg", "acceptance_tolerance": None}
    return {
        "schema_kind": "simulation_case_status",
        "solver_success": True,
        "target_reached": target_reached,
        "hit_t_max": hit_t_max,
        "t_stop_exact": t_stop,
        "t_last_regular": last_regular,
        "has_exact_stop_state": exact_stop_time is not None,
        "exact_stop_state_time": exact_stop_time,
        "post_horizon_export_state_ignored": post_horizon_time is not None,
        "ignored_post_horizon_state_time": post_horizon_time,
        "n_regular_states": regular_states,
        "n_regular_steps": max(regular_states - 1, 0),
        "raw_export_state_count": regular_states + int(exact_stop_time is not None) + int(post_horizon_time is not None),
        "canonical_state_count": regular_states + int(exact_stop_time is not None),
        "f_wet_dm_final": wet_final,
        "runtime_s": float(runtime_seconds),
        "units": {
            "t_stop_exact": "h",
            "t_last_regular": "h",
            "exact_stop_state_time": "h",
            "ignored_post_horizon_state_time": "h",
            "f_wet_dm_final": "1",
            "runtime_s": "s",
        },
        "mass_balance_qa": mass_balance,
        "water_balance_qa": water_balance,
        "case_qa": dict(case_qa),
        "contains_nan_or_inf": False,
        "field_shape_valid": True,
        "schedule_valid": None if transient_time is None else True,
        "case_state": "successful",
        "stages": {
            "solver": "succeeded",
            "exports": "succeeded",
            "conversion": "succeeded",
            "diagnostics": "complete_with_warnings" if diagnostics else "complete",
            "publication": "pending",
        },
        "diagnostics": [dict(record) for record in diagnostics],
        "quality_flags": [dict(record) for record in diagnostics if record["quality_flag"]],
        "quality_flag_count": sum(record["quality_flag"] for record in diagnostics),
    }


def _write_json_dataset(group: h5py.Group, name: str, value: Any) -> None:
    """Write one canonical JSON provenance record as UTF-8 text."""
    group.create_dataset(name, data=_json_attribute(value), dtype=h5py.string_dtype(encoding="utf-8"))


def _case_scientific_provenance(case_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return realized case science required inside the canonical HDF5 payload."""
    required = (
        "case_id",
        "case_index",
        "case_input_id",
        "simulation_case_id",
        "material_family",
        "domain_profile",
        "sampling_regime",
        "natural_support_state",
        "seed_evidence",
        "block_provenance",
        "sampled_values",
        "sampled_units",
        "coupled_selections",
        "ood",
        "spatial_diagnostics",
    )
    result = {
        "schema_kind": _CASE_SCIENTIFIC_PROVENANCE_SCHEMA_KIND,
        **{name: case_payload[name] for name in required},
    }
    if "schedule_diagnostics" in case_payload:
        result["schedule_diagnostics"] = case_payload["schedule_diagnostics"]
    return result


def _identity_attributes(case_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return the root attributes that bind a case HDF5 to its case, configuration, and template."""
    names = (
        "simulation_profile",
        "case_id",
        "material_family",
        "domain_profile",
        "sampling_regime",
        "natural_support_state",
        "case_input_id",
        "simulation_case_id",
        "scientific_config_digest",
        "export_contract_sha256",
        "airflow_source",
        "case_index",
    )
    return {**{name: case_payload[name] for name in names}, "template_sha256": case_payload["template"]["sha256"]}


def _field_attributes(names: Sequence[str], units: Sequence[str]) -> dict[str, str]:
    """Return the attributes naming the ordered fields of one dataset and their units."""
    return {"field_names": _json_attribute(list(names)), "units": _json_attribute(list(units))}


def _parameter_entries(config: GenerationConfig, case_payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return name, value, unit, and owner of the stored parameters: the steady template's fixed values or the transient case scalars."""
    return case_payload["stationary_fixed_values"] if config.profile.id == profiles.STEADY_FLOW_PROFILE else case_payload["scalar_handoff"]["entries"]


def _write_hdf5(
    path: Path,
    config: GenerationConfig,
    case_payload: Mapping[str, Any],
    *,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    static_fields: np.ndarray,
    transient_time: np.ndarray | None,
    transient_fields: np.ndarray | None,
    exact_stop_time: float | None,
    exact_stop_fields: np.ndarray | None,
    schedule_values: np.ndarray | None,
    global_values: np.ndarray | None,
    final_status: np.ndarray | None,
    source_hashes: Mapping[str, Any],
    case_qa: Mapping[str, Any],
) -> None:
    """Write one complete case payload to a private temporary path; the transient states arrive float32-validated."""
    storage = config.scientific_values["storage"]
    static_float32 = validate_float32_conversion(
        static_fields,
        rtol=float(storage["float32_rtol"]),
        atol=float(storage["float32_atol"]),
        label="static fields",
    )
    compression = {
        "compression": storage["compression"],
        "compression_opts": int(storage["compression_level"]),
        "shuffle": bool(storage["shuffle"]),
    }
    with h5py.File(path, "w") as handle:
        handle.attrs["schema_kind"] = HDF5_SCHEMA_KIND
        handle.attrs["retention_policy"] = config.execution_values["retention_policy"]
        handle.attrs.update(_identity_attributes(case_payload))
        handle.attrs["available_learning_views"] = _json_attribute(case_payload["available_learning_views"])
        provenance = handle.create_group("provenance")
        _write_json_dataset(
            provenance,
            "scientific_config_json",
            config_contract.scientific_config_identity_payload(config.scientific_values),
        )
        _write_json_dataset(
            provenance,
            "case_scientific_provenance_json",
            _case_scientific_provenance(case_payload),
        )
        _write_json_dataset(provenance, "input_files_json", case_payload["input_files"])
        _write_json_dataset(provenance, "source_exports_json", source_hashes)
        _write_json_dataset(
            provenance,
            "template_json",
            {
                "sha256": case_payload["template"]["sha256"],
                "sha256_validation": "pass",
                "comsol_internal_contract": "runtime_validation_required",
            },
        )
        if config.profile.id == profiles.TRANSIENT_DRYING_PROFILE:
            _write_json_dataset(
                provenance,
                "scalar_handoff_json",
                case_payload["scalar_handoff"],
            )
        _write_json_dataset(
            provenance,
            "stationary_fixed_ownership_json",
            case_payload["stationary_fixed_ownership"],
        )
        coordinates = handle.create_group("coords")
        x_dataset = coordinates.create_dataset("x", data=np.asarray(x_axis, dtype=np.float64))
        y_dataset = coordinates.create_dataset("y", data=np.asarray(y_axis, dtype=np.float64))
        x_dataset.attrs["unit"] = "m"
        y_dataset.attrs["unit"] = "m"
        static = handle.create_group("static")
        static_dataset = static.create_dataset(
            "fields",
            data=static_float32,
            chunks=(1, min(int(storage["chunk_y"]), y_axis.size), min(int(storage["chunk_x"]), x_axis.size)),
            **compression,
        )
        static_dataset.attrs.update(_field_attributes(profiles.static_field_names(config.profile.id), profiles.static_field_units(config.profile.id)))
        parameters = _parameter_entries(config, case_payload)
        parameter_group_name = "stationary_fixed" if config.profile.id == profiles.STEADY_FLOW_PROFILE else "scalar"
        parameter_values = np.asarray([entry["value"] for entry in parameters], dtype=np.float64)
        parameter_dataset = handle.create_group(parameter_group_name).create_dataset("values", data=parameter_values)
        parameter_dataset.attrs.update(_field_attributes([entry["name"] for entry in parameters], [entry["unit"] for entry in parameters]))
        parameter_dataset.attrs["ownership"] = _json_attribute([entry["owner"] for entry in parameters])
        if config.profile.id == profiles.STEADY_FLOW_PROFILE:
            parameter_dataset.attrs["runtime_source"] = "canonical_template"
        if config.profile.id == profiles.TRANSIENT_DRYING_PROFILE:
            if transient_time is None or transient_fields is None or schedule_values is None or global_values is None or final_status is None:
                msg = "Transient HDF5 publication requires every regular, schedule, global, and final-status value."
                raise ValueError(msg)
            time_dataset = handle.create_dataset("time", data=np.asarray(transient_time, dtype=np.float64))
            time_dataset.attrs["unit"] = "h"
            time_contract = config.scientific_values["time"]
            time_dataset.attrs["classification_atol"] = time_classification_tolerance(time_contract)
            time_dataset.attrs["classification_basis"] = _time_classification_basis(time_contract)
            transient = handle.create_group("transient")
            transient_dataset = transient.create_dataset(
                "fields",
                data=transient_fields,
                chunks=(
                    min(int(storage["chunk_time"]), transient_time.size),
                    1,
                    min(int(storage["chunk_y"]), y_axis.size),
                    min(int(storage["chunk_x"]), x_axis.size),
                ),
                **compression,
            )
            transient_dataset.attrs.update(_field_attributes(profiles.TRANSIENT_FIELD_NAMES, profiles.TRANSIENT_FIELD_UNITS))
            if exact_stop_time is not None and exact_stop_fields is not None:
                exact_stop = handle.create_group("exact_stop")
                exact_time_dataset = exact_stop.create_dataset("time", data=np.asarray([exact_stop_time], dtype=np.float64))
                exact_time_dataset.attrs["unit"] = "h"
                exact_fields_dataset = exact_stop.create_dataset(
                    "fields",
                    data=exact_stop_fields,
                    chunks=(1, min(int(storage["chunk_y"]), y_axis.size), min(int(storage["chunk_x"]), x_axis.size)),
                    **compression,
                )
                exact_fields_dataset.attrs.update(_field_attributes(profiles.TRANSIENT_FIELD_NAMES, profiles.TRANSIENT_FIELD_UNITS))
                exact_stop.attrs["usage"] = "diagnostic_only_no_training_transition"
            schedule = handle.create_group("schedule")
            schedule_dataset = schedule.create_dataset("values", data=np.asarray(schedule_values, dtype=np.float64), **compression)
            schedule_dataset.attrs.update(_field_attributes(profiles.SCHEDULE_FIELDS, profiles.SCHEDULE_UNITS))
            schedule_dataset.attrs["conversion_pressure"] = _json_attribute(case_payload["schedule_diagnostics"]["conversion_pressure"])
            schedule_dataset.attrs["humidity_conversion_owner"] = "generation_schedule"
            schedule_dataset.attrs["boundary_handoff"] = _json_attribute(case_payload["schedule_diagnostics"]["boundary_handoff"])
            if "schedule_time" in config.scientific_values:
                schedule_dataset.attrs["temporal_provenance"] = _json_attribute(
                    {
                        "output_time": config.scientific_values["time_provenance"],
                        "schedule_time": config.scientific_values["schedule_time_provenance"],
                    }
                )
            global_group = handle.create_group("global")
            global_dataset = global_group.create_dataset("values", data=np.asarray(global_values, dtype=np.float64), **compression)
            global_dataset.attrs.update(_field_attributes(profiles.GLOBAL_FIELD_NAMES, profiles.GLOBAL_FIELD_UNITS))
            final_group = handle.create_group("final_status")
            final_dataset = final_group.create_dataset("values", data=np.asarray(final_status[0], dtype=np.float64))
            final_dataset.attrs.update(_field_attributes(profiles.FINAL_STATUS_FIELDS, profiles.FINAL_STATUS_UNITS))
            _write_json_dataset(handle.create_group("qa"), "case_qa_json", case_qa)
        handle.flush()


def _verify_written_hdf5(
    path: Path,
    config: GenerationConfig,
    case_payload: Mapping[str, Any],
    *,
    state_count: int,
    schedule_count: int,
    has_exact_stop: bool,
) -> None:
    """Read the written case back once before its rename: identity attributes, names, units, shapes, and finite values."""
    grid = config.scientific_values["grid"]
    cells = (int(grid["ny"]), int(grid["nx"]))
    static_names = profiles.static_field_names(config.profile.id)
    names: tuple[str, ...]
    units: tuple[str, ...]
    axes = {"coords/x": ("m", cells[1]), "coords/y": ("m", cells[0])}
    tables: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[int, ...]]] = {
        "static/fields": (static_names, profiles.static_field_units(config.profile.id), (len(static_names), *cells))
    }
    if config.profile.id == profiles.STEADY_FLOW_PROFILE:
        names, units = profiles.STATIONARY_FIXED_FIELDS, profiles.STATIONARY_FIXED_UNITS
        tables["stationary_fixed/values"] = (names, units, (len(names),))
    else:
        axes["time"] = ("h", state_count)
        names, units = profiles.TRANSIENT_FIELD_NAMES, profiles.TRANSIENT_FIELD_UNITS
        tables["transient/fields"] = (names, units, (state_count, len(names), *cells))
        if has_exact_stop:
            axes["exact_stop/time"] = ("h", 1)
            tables["exact_stop/fields"] = (names, units, (len(names), *cells))
        names, units = profiles.TRANSIENT_SCALAR_INPUT_FIELDS, profiles.TRANSIENT_SCALAR_INPUT_UNITS
        tables["scalar/values"] = (names, units, (len(names),))
        names, units = profiles.SCHEDULE_FIELDS, profiles.SCHEDULE_UNITS
        tables["schedule/values"] = (names, units, (schedule_count, len(names)))
        names, units = profiles.GLOBAL_FIELD_NAMES, profiles.GLOBAL_FIELD_UNITS
        tables["global/values"] = (names, units, (state_count + has_exact_stop, len(names)))
        names, units = profiles.FINAL_STATUS_FIELDS, profiles.FINAL_STATUS_UNITS
        tables["final_status/values"] = (names, units, (len(names),))
    expected: dict[str, tuple[dict[str, str], tuple[int, ...]]] = {name: ({"unit": unit}, (size,)) for name, (unit, size) in axes.items()}
    expected |= {name: (_field_attributes(names, units), shape) for name, (names, units, shape) in tables.items()}
    with h5py.File(path, "r") as handle:
        wrong = [key for key, value in _identity_attributes(case_payload).items() if handle.attrs.get(key) != value]
        for name, (attributes, shape) in expected.items():
            dataset = handle.get(name)
            if (
                not isinstance(dataset, h5py.Dataset)
                or dataset.shape != shape
                or any(dataset.attrs.get(key) != value for key, value in attributes.items())
                or not all(np.isfinite(dataset[index]).all() for index in range(shape[0]))
            ):
                wrong.append(name)
    if wrong:
        msg = f"The written case HDF5 does not read back as converted; wrong identity attributes or datasets: {wrong}."
        raise ValueError(msg)


def read_transient_final_bulk_moisture(path: Path) -> float:
    """Read authoritative final bulk moisture from one canonical transient case."""
    with h5py.File(path, "r") as handle:
        final_status = handle.get("final_status/values")
        if not isinstance(final_status, h5py.Dataset):
            message = f"Case HDF5 holds no transient final status: {path}"
            raise ValueError(message)  # noqa: TRY004 -- a case of another profile, not a wrong argument type
        return float(final_status[profiles.FINAL_STATUS_FIELDS.index("X_wb_bulk_final")])


def convert_exports_to_hdf5(
    config: GenerationConfig,
    case_payload: Mapping[str, Any],
    exports: Sequence[Any],
    *,
    work_directory: Path,
    runtime_directory: Path,
    runtime_seconds: float,
    solver_metrics: Mapping[str, Any] | None = None,
) -> CanonicalCase:
    """Validate the exports once and atomically create the sole canonical payload."""
    x_axis, y_axis, static_fields = _static_fields(config, exports)
    cell_count = int(x_axis.size * y_axis.size)
    role_shapes = {profiles.STEADY_FLOW_EXPORT_ROLE: (cell_count, len(_contract(config, profiles.STEADY_FLOW_EXPORT_ROLE)["columns"]))}
    transient_time: np.ndarray | None = None
    transient_fields: np.ndarray | None = None
    exact_stop_time: float | None = None
    exact_stop_fields: np.ndarray | None = None
    post_horizon_time: float | None = None
    post_horizon_fields: np.ndarray | None = None
    schedule_values: np.ndarray | None = None
    global_values: np.ndarray | None = None
    final_status: np.ndarray | None = None
    diagnostics: list[validation_policy.DiagnosticRecord] = _solver_diagnostics(solver_metrics)
    transient_qa: dict[str, float | None] | None = None
    if config.profile.id == profiles.TRANSIENT_DRYING_PROFILE:
        transient_time, transient_fields, exact_stop_time, exact_stop_fields, post_horizon_time, post_horizon_fields = _transient_fields(
            config,
            exports,
            x_axis=x_axis,
            y_axis=y_axis,
        )
        # Decision 14.4 (a): a negative stored water state fails the case strictly, without tolerance or clipping.
        _require_non_negative_water_states(
            transient_time, transient_fields, exact_stop_time, exact_stop_fields, post_horizon_time, post_horizon_fields
        )
        f_surf = next(float(entry["value"]) for entry in _parameter_entries(config, case_payload) if entry["name"] == "f_surf")
        schedule_values = _schedule_values(
            case_payload,
            work_directory,
        )
        global_values = _ordered_values(config, exports, profiles.GLOBAL_EXPORT_ROLE, profiles.GLOBAL_FIELD_NAMES)
        final_status = _ordered_values(config, exports, profiles.FINAL_STATUS_EXPORT_ROLE, profiles.FINAL_STATUS_FIELDS)
        exported_time = _state_time(transient_time, exact_stop_time, post_horizon_time)
        _require_aligned_series(config, exported_time, global_values, final_status)
        state_columns = len(_contract(config, profiles.TRANSIENT_RAW_EXPORT_ROLE)["columns"])
        role_shapes |= {
            profiles.TRANSIENT_RAW_EXPORT_ROLE: (cell_count, exported_time.size * state_columns),
            profiles.GLOBAL_EXPORT_ROLE: (global_values.shape[0], global_values.shape[1]),
            profiles.FINAL_STATUS_EXPORT_ROLE: (final_status.shape[0], final_status.shape[1]),
        }
        global_values, final_status = _admit_transient_output_horizon(
            transient_time,
            static_fields,
            transient_fields,
            exact_stop_time,
            exact_stop_fields,
            post_horizon_time,
            post_horizon_fields,
            global_values,
            final_status,
            f_surf=f_surf,
        )
        diagnostics.extend(
            _transient_output_diagnostics(
                config,
                static_fields,
                transient_fields,
                exact_stop_fields,
                global_values,
                final_status,
                f_surf=f_surf,
            )
        )
        # One float32 conversion: case.h5 stores these arrays, and the field QA reads exactly them (1 + 1e-8 is stored as 1).
        storage = config.scientific_values["storage"]
        rtol, atol = float(storage["float32_rtol"]), float(storage["float32_atol"])
        transient_fields = validate_float32_conversion(transient_fields, rtol=rtol, atol=atol, label="regular transient fields")
        if exact_stop_fields is not None:
            exact_stop_fields = validate_float32_conversion(exact_stop_fields, rtol=rtol, atol=atol, label="exact-stop transient fields")
        transient_qa = _transient_qa(
            config,
            x_axis,
            y_axis,
            static_fields,
            _state_time(transient_time, exact_stop_time),
            transient_fields,
            exact_stop_fields,
            global_values,
            stop_time=float(transient_time[-1]) if exact_stop_time is None else exact_stop_time,
            f_surf=f_surf,
        )
    inlet_qa = _inlet_qa(case_payload, x_axis, static_fields, config.profile.id)
    case_qa = _qa_record(inlet_qa, _INLET_QA_UNITS) if transient_qa is None else _qa_record({**inlet_qa, **transient_qa}, _TRANSIENT_QA_UNITS)
    # Derived before case.h5 is written: a stopped computation is not a right-censored case, so _status refuses it here.
    status = _status(
        config,
        transient_time=transient_time,
        exact_stop_time=exact_stop_time,
        post_horizon_time=post_horizon_time,
        final_status=final_status,
        global_values=global_values,
        runtime_seconds=runtime_seconds,
        diagnostics=diagnostics,
        case_qa=case_qa,
    )
    source_hashes = _source_hashes(
        exports,
        retention_policy=config.execution_values["retention_policy"],
        role_shapes=role_shapes,
    )
    runtime_directory.mkdir(parents=True, exist_ok=True)
    destination = runtime_directory / "case.h5"
    descriptor, temporary_name = tempfile.mkstemp(prefix=".case.", suffix=".h5.tmp", dir=runtime_directory)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        _write_hdf5(
            temporary,
            config,
            case_payload,
            x_axis=x_axis,
            y_axis=y_axis,
            static_fields=static_fields,
            transient_time=transient_time,
            transient_fields=transient_fields,
            exact_stop_time=exact_stop_time,
            exact_stop_fields=exact_stop_fields,
            schedule_values=schedule_values,
            global_values=global_values,
            final_status=final_status,
            source_hashes=source_hashes,
            case_qa=case_qa,
        )
        _verify_written_hdf5(
            temporary,
            config,
            case_payload,
            state_count=0 if transient_time is None else transient_time.size,
            schedule_count=0 if schedule_values is None else schedule_values.shape[0],
            has_exact_stop=exact_stop_time is not None,
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    status_path = common.serialization.atomic_write_json(runtime_directory / "status.json", status)
    return CanonicalCase(
        path=destination,
        status_path=status_path,
        status=status,
        source_export_hashes=source_hashes,
    )
