"""Convert validated COMSOL tables into one canonical HDF5 case payload.

Responsibilities:
  - Map explicit profile-config headers to stable logical fields
  - Validate Cartesian static/transient data, schedules, globals, and final status
  - Reject a transient case with a negative stored or post-horizon water state (negative_water_state) and record its undershoot numbers
  - Mark a transient case reached at the first crossing of its stored f_wet_dm series through f_wet_dm_max, and reject,
    before case.h5 exists, one that ends before the horizon tick without stopping at the target (transient_early_end),
    one whose final-status f_wet_dm_final lies outside [0, 1 + FRACTION_ROUNDOFF], the bound the Dataset shares
    (transient_final_status_out_of_range; a non-finite export value fails earlier as an invalid export), and one whose
    final status and stored series end on different sides of the limit or differ beyond the Final-Status consistency
    tolerance the Dataset shares (transient_target_disagreement); t_stop_exact is the stored axis end
  - Validate float32 conversion before atomic compressed HDF5 publication
  - Record the stored-run water balance from the cumulative boundary masses M_v_in, M_v_out; only an accumulator off
    zero at the start or a falling M_v_out raises an advisory
  - Record one per-case QA mapping (water gap, energy closure, phi and grain-moisture extremes of the stored float32
    states, stop offset, inlet g and r) in status.json and, for transient cases, in case.h5, without a threshold or a
    rejection, and admit a persisted one only with exactly its profile's fields and units (validate_case_qa)

Design principles:
  - CSV is a temporary adapter; case.h5 is the sole canonical case payload
  - No COMSOL tag, expression, sign convention, or filename is inferred
  - Solved fields are never clipped; a negative stored water state fails the case without tolerance
  - HDF5 field ordering, units, hashes, and identities are explicit metadata

This module does NOT:
  - Execute COMSOL, define scientific ranges, or register learning tasks
  - Preserve a parallel canonical CSV learning view

Notes:
  Profile-dependent HDF5 layout:
    - Required root groups are `coords` (`x`, `y`), `static` (`fields`), and `provenance` (scalar JSON datasets) for both profiles.
    - Steady flow adds `stationary_fixed/values`. Transient drying adds `scalar/values`, `time`, `transient/fields`, `schedule/values`,
      `global/values`, `final_status/values`, and the per-case QA record `qa/case_qa_json` (the one status.json carries).
    - Optional `exact_stop/{time,fields}` is marked diagnostic-only and remains separate from the regular `time` and `transient/fields` trajectory.
      Conversion and HDF5 validation admit it by one rule: strictly after the last regular state and before the next configured tick.
  Transient clocks:
    - `time` follows the output clock (`common.time`); `schedule/values` holds the schedule knots plus the startup-ramp
      nodes, so a finer output interval than the knot interval adds no schedule rows.
    - Admission requires the clock policy, `regular_output_grid`, and `temporal_provenance` that the scientific config
      implies (all three only with `schedule_time`), checks that the declared output grid lies inside the knot support,
      and rebuilds the canonical knots from the table and the replaced-knot evidence to check node times and the rejoin.
    - The stored table then passes the shared physical boundary-schedule validator of input admission, with the
      case's own schedule diagnostics, sampled temperatures, and package-fixed reference pressure, and with the ramp
      policy that every handoff, a disabled one too, persists completely; a missing policy field is malformed evidence.
    - Each `temporal_provenance` record must be the resolved record the provenance contract rebuilds unchanged from its
      embedded source records; the persisted scientific config carries no clock provenance to compare it with.

"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import h5py
import numpy as np

from src import common, domain
from src.generation.cases import generation_cases_config as config_contract
from src.generation.cases import generation_cases_fields as fields_service
from src.generation.cases import generation_cases_schedule as schedule_service
from src.generation.contracts import generation_contracts_comsol_spreadsheet as spreadsheet_contract
from src.generation.contracts import generation_contracts_profiles as profiles
from src.generation.contracts import generation_contracts_provenance as provenance_contract
from src.generation.contracts import generation_contracts_scalar_handoff as scalar_handoff_contract
from src.generation.validation import generation_validation_policy as validation_policy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.generation.cases.generation_cases_config import GenerationConfig

HDF5_SCHEMA_KIND = "generation_source_case_hdf5"
_MINIMUM_AXIS_POINTS = 2
_TABLE_RANK = 2
_COORDINATE_ATOL = 1e-12
_STATIONARITY_RTOL = profiles.STATIONARITY_TOLERANCE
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
_SHA256_HEX_LENGTH = 64
_SHA256_CHARACTERS = frozenset("0123456789abcdef")
_CASE_SCIENTIFIC_PROVENANCE_SCHEMA_KIND = "vp2_case_scientific_provenance"
_WATER_STATE_FIELDS = ("w_surf", "w_int")
_SECONDS_PER_HOUR = 3600.0
# Per-case QA fields with their units (decisions 247 D2, D10, D12 (a) and energy option (b)): recorded for the report
# and later statistics, never compared with a threshold and never a reason to reject or flag a case. Steady cases carry
# the inlet fields only; transient cases carry all of them.
_INLET_QA_UNITS = {"inlet_g": "1/m", "inlet_g_drawn": "1/m", "inlet_ratio_r": "1"}
_TRANSIENT_QA_UNITS = {
    "water_balance_gap_percent": "%",
    "energy_closure_percent": "%",
    "phi_max": "1",
    "phi_above_one_cells_max": "1",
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

    time: np.ndarray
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


def _compression_matches(dataset: h5py.Dataset, storage: Mapping[str, Any]) -> bool:
    """Return whether one HDF5 dataset uses the configured filter contract."""
    return (
        dataset.compression == storage["compression"]
        and dataset.compression_opts == int(storage["compression_level"])
        and dataset.shuffle is bool(storage["shuffle"])
    )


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
    """Canonicalize one possibly repeated stationary export onto y-by-x arrays."""
    contract = _contract(config, profiles.STEADY_FLOW_EXPORT_ROLE)
    mapped = _mapped_table(_role_paths(exports, profiles.STEADY_FLOW_EXPORT_ROLE), contract)
    x_axis, y_axis = _expected_axes(config)
    x_values = mapped["x"]
    y_values = mapped["y"]
    coordinate_rows: dict[tuple[int, int], list[int]] = {}
    for row, (x_value, y_value) in enumerate(zip(x_values, y_values, strict=True)):
        x_index = _axis_index(float(x_value), x_axis, label="static x")
        y_index = _axis_index(float(y_value), y_axis, label="static y")
        coordinate_rows.setdefault((y_index, x_index), []).append(row)
    if len(coordinate_rows) != x_axis.size * y_axis.size:
        msg = "Static export does not contain one complete Cartesian grid within coordinate tolerance."
        raise ValueError(msg)
    repeated_allowed = False
    field_names = profiles.static_field_names(config.profile.id)
    arrays: np.ndarray = np.empty((len(field_names), y_axis.size, x_axis.size), dtype=np.float64)
    for coordinate, rows in coordinate_rows.items():
        if len(rows) != 1 and not repeated_allowed:
            msg = f"Static export repeats coordinate index {coordinate} without configured time ownership."
            raise ValueError(msg)
        y_index, x_index = coordinate
        for field_index, name in enumerate(field_names):
            candidates = mapped[name][rows]
            if not np.allclose(candidates, candidates[0], rtol=_STATIONARITY_RTOL, atol=_STATIONARITY_RTOL):
                msg = f"Supposedly stationary field {name!r} varies beyond tolerance at {coordinate}."
                raise ValueError(msg)
            arrays[field_index, y_index, x_index] = candidates[0]
    determinant = arrays[0] * arrays[2] - arrays[1] ** 2
    if np.any(arrays[0] <= 0) or np.any(arrays[2] <= 0) or np.any(determinant <= 0):
        msg = "Canonical static permeability tensor is not positive definite."
        raise ValueError(msg)
    porosity = arrays[field_names.index("eps_bed")]
    if np.any((porosity <= 0) | (porosity >= 1)):
        msg = "Canonical static porosity must lie strictly inside (0, 1)."
        raise ValueError(msg)
    return x_axis, y_axis, arrays


def _bounded_time_values(values: np.ndarray, *, limit: int = 8) -> list[float]:
    """Return a bounded, JSON-compatible view of one time collection."""
    return [float(value) for value in values[:limit]]


def _transient_time_error(
    time_contract: Mapping[str, Any],
    values: np.ndarray,
    *,
    duplicate_times: list[float] | None = None,
    nonfinite_count: int = 0,
    nonmonotonic_pairs: list[tuple[float, float]] | None = None,
    missing_expected: list[float] | None = None,
    unexpected_inside_horizon: list[float] | None = None,
    post_horizon: list[float] | None = None,
    exact_stop_candidate: float | None = None,
    final_status_consistency: str = "not_checked",
) -> None:
    """Raise one bounded error containing the complete time-axis evidence."""
    expected = np.asarray(time_contract["regular_times"], dtype=np.float64)
    duplicate_times = [] if duplicate_times is None else duplicate_times
    nonmonotonic_pairs = [] if nonmonotonic_pairs is None else nonmonotonic_pairs
    missing_expected = [] if missing_expected is None else missing_expected
    unexpected_inside_horizon = [] if unexpected_inside_horizon is None else unexpected_inside_horizon
    post_horizon = [] if post_horizon is None else post_horizon
    finite = values[np.isfinite(values)] if values.ndim == 1 else np.empty(0, dtype=np.float64)
    details = {
        "expected_start_h": float(time_contract["start"]),
        "expected_stop_h": float(time_contract["stop"]),
        "regular_state_count": int(expected.size),
        "minimum_exported_time_h": None if not finite.size else float(np.min(finite)),
        "maximum_exported_time_h": None if not finite.size else float(np.max(finite)),
        "duplicate_times_h": duplicate_times[:8],
        "nonfinite_time_count": nonfinite_count,
        "nonmonotonic_pairs_h": nonmonotonic_pairs[:8],
        "missing_expected_times_h": missing_expected[:8],
        "unexpected_inside_horizon_times_h": unexpected_inside_horizon[:8],
        "post_horizon_times_h": post_horizon[:8],
        "exact_stop_candidate_h": exact_stop_candidate,
        "final_status_consistency": final_status_consistency,
    }
    message = "Transient state-time contract violation: " + json.dumps(details, sort_keys=True, separators=(",", ":"))
    raise ValueError(message)


def _follows_last_regular_state(exact_time: float, last_regular_time: float, time_contract: Mapping[str, Any]) -> bool:
    """Return whether an exact-stop time lies strictly after the last regular state and before the next configured tick."""
    tolerance = time_classification_tolerance(time_contract)
    return last_regular_time + tolerance < exact_time < last_regular_time + float(time_contract["interval"]) - tolerance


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
    if values.ndim != 1 or not values.size:
        _transient_time_error(time_contract, values, nonfinite_count=int(values.size) if values.ndim == 1 else 0)
    nonfinite_count = int(np.count_nonzero(~np.isfinite(values)))
    pairs = [
        (float(values[index]), float(values[index + 1]))
        for index in range(max(values.size - 1, 0))
        if not np.isfinite(values[index]) or not np.isfinite(values[index + 1]) or values[index + 1] <= values[index]
    ]
    if nonfinite_count or pairs or abs(float(values[0]) - start) > tolerance:
        _transient_time_error(time_contract, values, nonfinite_count=nonfinite_count, nonmonotonic_pairs=pairs)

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
    missing_indices = [index for index in range(expected.size) if index not in positions_by_regular]
    missing = [float(expected[index]) for index in missing_indices]
    if duplicates:
        _transient_time_error(time_contract, values, duplicate_times=duplicates, missing_expected=missing)
    if not positions_by_regular or 0 not in positions_by_regular:
        _transient_time_error(time_contract, values, missing_expected=missing, unexpected_inside_horizon=_bounded_time_values(values[inside]))
    regular_indices = sorted(positions_by_regular)
    prefix = list(range(regular_indices[-1] + 1))
    if regular_indices != prefix:
        _transient_time_error(time_contract, values, missing_expected=missing, unexpected_inside_horizon=_bounded_time_values(values[inside]))
    if len(inside) > 1 or len(beyond) > 1 or (inside and beyond):
        _transient_time_error(
            time_contract,
            values,
            missing_expected=missing,
            unexpected_inside_horizon=_bounded_time_values(values[inside]),
            post_horizon=_bounded_time_values(values[beyond]),
        )
    exact_position = inside[0] if inside else None
    post_position = beyond[0] if beyond else None
    if exact_position is not None:
        exact_time = float(values[exact_position])
        if exact_position != values.size - 1 or not _follows_last_regular_state(exact_time, float(expected[regular_indices[-1]]), time_contract):
            # A skipped regular state before the candidate shows as a configured tick missing before it.
            _transient_time_error(
                time_contract,
                values,
                missing_expected=[time for time in missing if time < exact_time],
                unexpected_inside_horizon=[exact_time],
                exact_stop_candidate=exact_time,
            )
    if post_position is not None:
        post_time = float(values[post_position])
        if post_position != values.size - 1 or missing or regular_indices != list(range(expected.size)):
            _transient_time_error(
                time_contract,
                values,
                missing_expected=missing,
                post_horizon=[post_time],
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
    numeric_regular = observed_numeric_times[regular_positions]
    if not np.allclose(numeric_regular, regular_times, rtol=0.0, atol=time_tolerance):
        message = "Native wide transient regular numeric times disagree with the configured regular output times."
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


def _combined_state_time(
    regular_time: np.ndarray,
    exact_stop_time: float | None,
    exact_stop_fields: np.ndarray | None,
) -> np.ndarray:
    """Return the complete state-time axis without copying full state fields."""
    if (exact_stop_time is None) != (exact_stop_fields is None):
        message = "Exact-stop time and fields must either both be present or both be absent."
        raise ValueError(message)
    if exact_stop_time is None:
        return regular_time
    return np.concatenate((regular_time, np.asarray([exact_stop_time], dtype=np.float64)))


def _require_non_negative_water_states(
    regular_time: np.ndarray,
    regular_fields: np.ndarray,
    exact_stop_time: float | None,
    exact_stop_fields: np.ndarray | None,
    post_horizon_time: float | None,
    post_horizon_fields: np.ndarray | None,
) -> None:
    """Raise ``NegativeWaterStateError`` when a stored or the excluded post-horizon state holds a negative w_surf or w_int value."""
    state_time = _combined_state_time(regular_time, exact_stop_time, exact_stop_fields)
    states = list(regular_fields) if exact_stop_fields is None else [*regular_fields, exact_stop_fields]
    evidence: dict[str, Any] = {"stored_state_count": int(state_time.size), "post_horizon_state_checked": post_horizon_fields is not None}
    if post_horizon_time is not None and post_horizon_fields is not None:
        # The excluded state still counts, so the horizon admission never meets a negative state as a generic error.
        state_time = np.concatenate((state_time, np.asarray([post_horizon_time], dtype=np.float64)))
        states.append(post_horizon_fields)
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
    raise NegativeWaterStateError(evidence, post_horizon_time=post_horizon_time if post_horizon_fields is not None else None)


def transient_bulk_moisture_tolerance(
    config: GenerationConfig,
) -> tuple[float, float]:
    """Return the configured semantic tolerance for transient bulk moisture."""
    tolerance = config.scientific_values["validation"]["transient_bulk_moisture"]
    return float(tolerance["rtol"]), float(tolerance["atol"])


def evaluate_transient_bulk_moisture_consistency(
    config: GenerationConfig,
    static_fields: np.ndarray,
    state_time: np.ndarray,
    regular_fields: np.ndarray,
    exact_stop_fields: np.ndarray | None,
    global_values: np.ndarray,
    *,
    f_surf: float,
    time_tolerance: float,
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
    global_time = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("t")]
    if global_time.shape != state_time.shape or not np.allclose(
        global_time,
        state_time,
        rtol=0.0,
        atol=time_tolerance,
    ):
        message = "Global diagnostics must contain exactly one row for every regular and optional exact-stop state."
        raise ValueError(message)
    column = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("X_wb_bulk")]
    if not np.isfinite(expected).all():
        message = "Reconstructed X_wb_bulk contains non-finite values."
        raise ValueError(message)
    if not np.isfinite(column).all():
        message = "Exported X_wb_bulk contains non-finite values."
        raise ValueError(message)
    rtol, atol = transient_bulk_moisture_tolerance(config)
    return TransientBulkMoistureConsistency(
        time=np.asarray(state_time, dtype=np.float64),
        exported=np.asarray(column, dtype=np.float64),
        reconstructed=expected,
        rtol=rtol,
        atol=atol,
        matches=bool(np.allclose(column, expected, rtol=rtol, atol=atol)),
    )


def _stationary_fixed_values(
    case_payload: Mapping[str, Any],
    fixed_values: Mapping[str, Any],
) -> np.ndarray:
    """Validate configured package-fixed conditioning without claiming file input."""
    entries = case_payload.get("stationary_fixed_values")
    ownership = case_payload.get("stationary_fixed_ownership")
    expected_entries = [
        {
            "name": name,
            "value": fixed_values[name],
            "unit": unit,
            "owner": "package_fixed",
            "runtime_source": "canonical_template",
        }
        for name, unit in zip(
            profiles.STATIONARY_FIXED_FIELDS,
            profiles.STATIONARY_FIXED_UNITS,
            strict=True,
        )
    ]
    expected_ownership = {
        name: {
            "owner": "package_fixed",
            "unit": unit,
            "fixed_value": fixed_values[name],
        }
        for name, unit in zip(
            profiles.STATIONARY_FIXED_FIELDS,
            profiles.STATIONARY_FIXED_UNITS,
            strict=True,
        )
    }
    if entries != expected_entries or ownership != expected_ownership:
        msg = "Stationary package-fixed provenance disagrees with the configured template contract."
        raise ValueError(msg)
    sampled = case_payload.get("sampled_values")
    profile_id = case_payload.get("simulation_profile")
    if not isinstance(sampled, Mapping):
        message = "Case sampled-value provenance must be a mapping."
        raise TypeError(message)
    if profile_id == profiles.STEADY_FLOW_PROFILE:
        if any(sampled.get(name) != fixed_values[name] for name in profiles.STATIONARY_FIXED_FIELDS):
            message = "Stationary package-fixed values are missing from steady case identity provenance."
            raise ValueError(message)
    elif profile_id == profiles.TRANSIENT_DRYING_PROFILE:
        if any(name in sampled for name in (*profiles.STATIONARY_FIXED_FIELDS, "f_wet_dm_max")):
            message = "Template-fixed values cannot be duplicated into transient sampled-value provenance."
            raise ValueError(message)
    else:
        message = f"Unsupported simulation profile in fixed-value provenance: {profile_id!r}."
        raise ValueError(message)
    return np.asarray(
        [fixed_values[name] for name in profiles.STATIONARY_FIXED_FIELDS],
        dtype=np.float64,
    )


def _schedule_values(
    case_payload: Mapping[str, Any],
    work_directory: Path,
) -> np.ndarray:
    """Read the hash-admitted schedule CSV that COMSOL consumed in its work directory, without re-proving authored science."""
    spec = case_payload["input_contract"]["schedule"]
    path = work_directory / spec["filename"]
    identity = case_payload["input_files"][path.name]
    if common.serialization.file_sha256(path) != identity["sha256"] or path.stat().st_size != identity["size_bytes"]:
        msg = "Schedule adapter bytes changed after case-input identity was computed."
        raise RuntimeError(msg)
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines(), delimiter=spec["delimiter"]))
    if not rows or rows[0] != list(profiles.SCHEDULE_FIELDS):
        msg = "Schedule adapter does not match the configured primitive-column contract."
        raise ValueError(msg)
    try:
        values = np.asarray([[float(item) for item in row] for row in rows[1:]], dtype=np.float64)
    except ValueError as error:
        msg = f"Schedule adapter contains malformed values: {path}"
        raise ValueError(msg) from error
    if (
        values.ndim != _TABLE_RANK
        or values.shape[0] < 1
        or values.shape[1] != len(profiles.SCHEDULE_FIELDS)
        or not np.isfinite(values).all()
        or np.any(np.diff(values[:, 0]) <= 0.0)
    ):
        message = "Hash-admitted schedule must remain finite, two-dimensional, and strictly increasing in time."
        raise ValueError(message)
    return values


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
    """Return the inlet generator's realised and drawn steepness g and r = min interior v / trapezoidal mean v on the inlet row y = min."""
    boundary = case_payload["spatial_diagnostics"]["pressure_boundary"]
    inlet_v = static_fields[profiles.static_field_names(profile_id).index("v"), 0]
    # The two wall nodes are excluded from the minimum only (prototype T31); a negative r means backflow. Without an
    # interior node (nx < 3) or with a zero row mean, r is undefined.
    interior = inlet_v[1:-1]
    mean = float(np.trapezoid(inlet_v, x_axis)) / float(x_axis[-1] - x_axis[0])
    ratio = float(np.min(interior)) / mean if interior.size and mean != 0.0 else None
    return {"inlet_g": float(boundary["steepness_realised"]), "inlet_g_drawn": float(boundary["steepness_drawn"]), "inlet_ratio_r": ratio}


def _transient_qa(
    config: GenerationConfig,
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
    the energy closure is the stored-energy residual at the last stored time over the trapezoidal latent sink
    h_fg * m_dot_evap; the stop offset is the stop minus the first crossing of f_wet_dm through f_wet_dm_max on the
    stored times, as the Dataset completion record computes it. The field extremes read the states as case.h5 stores
    them (float32). An undefined ratio is ``None``.
    """
    names = profiles.GLOBAL_FIELD_NAMES

    def column(name: str) -> np.ndarray:
        return global_values[:, names.index(name)]

    fixed = config.scientific_values["scientific_fixed_values"]
    balance = _water_balance(global_values)
    lost = balance["water_lost_kg"]
    seconds = column("t") * _SECONDS_PER_HOUR
    latent = float(fixed["h_fg"]) * column("m_dot_evap")
    sink = float(np.trapezoid(latent, seconds))
    inflow = np.trapezoid(column("H_in") - column("H_out") - column("Q_wall") - latent - column("S_w"), seconds)
    residual = float(column("E_bed")[-1] - column("E_bed")[0] - inflow)
    crossing, reached = domain.time_axis.first_crossing(state_time, column("f_wet_dm"), float(fixed["f_wet_dm_max"]))
    state_names = profiles.TRANSIENT_FIELD_NAMES
    phi_index, surface, interior = (state_names.index(name) for name in ("phi", "w_surf", "w_int"))
    initial = domain.moisture.granular_water_content(regular_fields[0, surface], regular_fields[0, interior], f_surf)
    phi_max, above_one, ratio_max = -np.inf, 0, -np.inf
    # One state at a time, so no stacked copy of the trajectory is made.
    with np.errstate(divide="ignore", invalid="ignore"):
        for state in regular_fields if exact_stop_fields is None else chain(regular_fields, (exact_stop_fields,)):
            phi_max = max(phi_max, float(np.max(state[phi_index])))
            above_one = max(above_one, int(np.count_nonzero(state[phi_index] > 1.0)))
            water = domain.moisture.granular_water_content(state[surface], state[interior], f_surf)
            ratio_max = max(ratio_max, float(np.max(water / initial)))
    return {
        "water_balance_gap_percent": 100.0 * abs(balance["closure_kg"]) / lost if lost > 0.0 else None,
        "energy_closure_percent": 100.0 * residual / sink if sink != 0.0 else None,
        "phi_max": phi_max,
        "phi_above_one_cells_max": float(above_one),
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
    Admit one persisted per-case QA record read back from status.json or case.h5.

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


def admit_status_case_qa(status: Mapping[str, Any], *, profile: str) -> dict[str, Any] | None:
    """Admit a status's QA record; only a steady status may lack the key (published before the QA fields), a present null fails."""
    if "case_qa" not in status and profile != profiles.TRANSIENT_DRYING_PROFILE:
        return None
    return validate_case_qa(status.get("case_qa"), profile=profile)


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


def _admit_transient_output_horizon(
    config: GenerationConfig,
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
    """Validate then exclude one structurally admitted post-horizon state."""
    if (post_horizon_time is None) != (post_horizon_fields is None):
        message = "Post-horizon time and fields must either both be present or both be absent."
        raise ValueError(message)
    if post_horizon_time is None or post_horizon_fields is None:
        return global_values, final_status
    time_contract = config.scientific_values["time"]
    tolerance = time_classification_tolerance(time_contract)
    canonical_time = _combined_state_time(regular_time, exact_stop_time, exact_stop_fields)
    raw_time = np.concatenate((canonical_time, np.asarray([post_horizon_time], dtype=np.float64)))
    global_time = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("t")]
    if global_values.shape != (raw_time.size, len(profiles.GLOBAL_FIELD_NAMES)) or not np.allclose(
        global_time,
        raw_time,
        rtol=0.0,
        atol=tolerance,
    ):
        _transient_time_error(
            time_contract,
            raw_time,
            post_horizon=[post_horizon_time],
            final_status_consistency="global_axis_conflicts_with_raw_export",
        )
    expected_state_shape = (
        len(profiles.TRANSIENT_FIELD_NAMES),
        static_fields.shape[-2],
        static_fields.shape[-1],
    )
    if post_horizon_fields.shape != expected_state_shape or not np.isfinite(post_horizon_fields).all():
        _transient_time_error(
            time_contract,
            raw_time,
            post_horizon=[post_horizon_time],
            final_status_consistency="raw_post_horizon_fields_invalid",
        )
    if final_status.shape != (1, len(profiles.FINAL_STATUS_FIELDS)):
        _transient_time_error(
            time_contract,
            raw_time,
            post_horizon=[post_horizon_time],
            final_status_consistency="raw_final_status_shape_invalid",
        )
    raw_expected = _derived_final_status_values(
        static_fields,
        post_horizon_fields,
        global_values[-1],
        state_time=post_horizon_time,
        f_surf=f_surf,
    )
    raw_observed = dict(zip(profiles.FINAL_STATUS_FIELDS, final_status[0], strict=True))
    inconsistent = [
        name
        for name in profiles.FINAL_STATUS_FIELDS
        if not np.isclose(
            float(raw_observed[name]),
            raw_expected[name],
            rtol=0.0 if name == "t_final" else FINAL_STATUS_CONSISTENCY_RTOL,
            atol=tolerance if name == "t_final" else FINAL_STATUS_CONSISTENCY_ATOL,
        )
    ]
    if inconsistent:
        _transient_time_error(
            time_contract,
            raw_time,
            post_horizon=[post_horizon_time],
            final_status_consistency="raw_final_status_conflicts_with_raw_post_horizon_state:" + ",".join(inconsistent),
        )

    canonical_global = global_values[:-1].copy()
    canonical_final = final_status.copy()
    final_state = regular_fields[-1] if exact_stop_fields is None else exact_stop_fields
    canonical_values = _derived_final_status_values(
        static_fields,
        final_state,
        canonical_global[-1],
        state_time=float(canonical_time[-1]),
        f_surf=f_surf,
    )
    for index, name in enumerate(profiles.FINAL_STATUS_FIELDS):
        canonical_final[0, index] = canonical_values[name]
    return canonical_global, canonical_final


def _transient_output_diagnostics(
    config: GenerationConfig,
    static_fields: np.ndarray,
    regular_time: np.ndarray,
    regular_fields: np.ndarray,
    exact_stop_time: float | None,
    exact_stop_fields: np.ndarray | None,
    global_values: np.ndarray,
    final_status: np.ndarray,
    *,
    f_surf: float,
) -> list[validation_policy.DiagnosticRecord]:
    """Return advisory scientific diagnostics after structural admission."""
    time_tolerance = time_classification_tolerance(config.scientific_values["time"])
    state_time = _combined_state_time(regular_time, exact_stop_time, exact_stop_fields)
    if global_values.shape != (state_time.size, len(profiles.GLOBAL_FIELD_NAMES)):
        message = "Global diagnostics must contain one complete row per exported solution state."
        raise ValueError(message)
    global_time = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("t")]
    if not np.allclose(global_time, state_time, rtol=0.0, atol=time_tolerance):
        message = "Global diagnostic times do not align with the complete exported state axis."
        raise ValueError(message)
    if final_status.shape != (1, len(profiles.FINAL_STATUS_FIELDS)):
        message = "Final status export must contain exactly one complete row."
        raise ValueError(message)
    final: dict[str, float] = {
        name: float(value)
        for name, value in zip(
            profiles.FINAL_STATUS_FIELDS,
            final_status[0],
            strict=True,
        )
    }
    if abs(float(final["t_final"]) - float(state_time[-1])) > time_tolerance:
        message = "Final Status t_final must identify the actual last exported solution state."
        raise ValueError(message)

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
            state_time,
            regular_fields,
            exact_stop_fields,
            global_values,
            f_surf=f_surf,
            time_tolerance=time_tolerance,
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
    missing = [name for name in required if name not in case_payload]
    if missing:
        message = f"Case payload is missing realized HDF5 scientific provenance {missing}."
        raise ValueError(message)
    result = {
        "schema_kind": _CASE_SCIENTIFIC_PROVENANCE_SCHEMA_KIND,
        **{name: case_payload[name] for name in required},
    }
    for name in ("schedule_diagnostics",):
        if name in case_payload:
            result[name] = case_payload[name]
    return result


def _hdf5_scalar_contract(
    profile_id: str,
    admission: scalar_handoff_contract.ScalarHandoffAdmission | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return exact scalar names and units after profile-specific admission."""
    if profile_id == profiles.STEADY_FLOW_PROFILE:
        if admission is not None:
            message = "Steady HDF5 publication cannot receive a transient scalar handoff."
            raise ValueError(message)
        return profiles.STATIONARY_FIXED_FIELDS, profiles.STATIONARY_FIXED_UNITS
    if admission is None:
        message = "Transient HDF5 publication requires admitted scalar metadata."
        raise ValueError(message)
    return admission.field_names, admission.units


def _write_hdf5(
    path: Path,
    config: GenerationConfig,
    case_payload: Mapping[str, Any],
    *,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    static_fields: np.ndarray,
    scalar_values: np.ndarray,
    scalar_handoff: scalar_handoff_contract.ScalarHandoffAdmission | None,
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
    static_names = profiles.static_field_names(config.profile.id)
    static_units = profiles.static_field_units(config.profile.id)
    scalar_names, scalar_units = _hdf5_scalar_contract(
        config.profile.id,
        scalar_handoff,
    )
    with h5py.File(path, "w") as handle:
        handle.attrs["schema_kind"] = HDF5_SCHEMA_KIND
        handle.attrs["retention_policy"] = config.execution_values["retention_policy"]
        for key in (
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
        ):
            handle.attrs[key] = case_payload[key]
        case_index = case_payload["case_index"]
        if isinstance(case_index, bool) or not isinstance(case_index, int) or case_index < 1:
            message = "Case index must be a positive integer before HDF5 publication."
            raise ValueError(message)
        handle.attrs["case_index"] = case_index
        handle.attrs["template_sha256"] = case_payload["template"]["sha256"]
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
        static_dataset.attrs["field_names"] = _json_attribute(list(static_names))
        static_dataset.attrs["units"] = _json_attribute(list(static_units))
        parameter_group_name = "stationary_fixed" if config.profile.id == profiles.STEADY_FLOW_PROFILE else "scalar"
        scalar_group = handle.create_group(parameter_group_name)
        scalar_dataset = scalar_group.create_dataset(
            "values",
            data=np.asarray(scalar_values, dtype=np.float64),
        )
        scalar_dataset.attrs["field_names"] = _json_attribute(list(scalar_names))
        scalar_dataset.attrs["units"] = _json_attribute(list(scalar_units))
        if config.profile.id == profiles.STEADY_FLOW_PROFILE:
            scalar_dataset.attrs["ownership"] = _json_attribute(["package_fixed"] * len(scalar_names))
            scalar_dataset.attrs["runtime_source"] = "canonical_template"
        else:
            if scalar_handoff is None:
                message = "Transient HDF5 publication requires admitted scalar ownership."
                raise ValueError(message)
            scalar_dataset.attrs["ownership"] = _json_attribute(list(scalar_handoff.ownership))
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
            transient_dataset.attrs["field_names"] = _json_attribute(list(profiles.TRANSIENT_FIELD_NAMES))
            transient_dataset.attrs["units"] = _json_attribute(list(profiles.TRANSIENT_FIELD_UNITS))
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
                exact_fields_dataset.attrs["field_names"] = _json_attribute(list(profiles.TRANSIENT_FIELD_NAMES))
                exact_fields_dataset.attrs["units"] = _json_attribute(list(profiles.TRANSIENT_FIELD_UNITS))
                exact_stop.attrs["usage"] = "diagnostic_only_no_training_transition"
            schedule = handle.create_group("schedule")
            schedule_dataset = schedule.create_dataset("values", data=np.asarray(schedule_values, dtype=np.float64), **compression)
            schedule_dataset.attrs["field_names"] = _json_attribute(list(profiles.SCHEDULE_FIELDS))
            schedule_dataset.attrs["units"] = _json_attribute(list(profiles.SCHEDULE_UNITS))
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
            global_dataset.attrs["field_names"] = _json_attribute(list(profiles.GLOBAL_FIELD_NAMES))
            global_dataset.attrs["units"] = _json_attribute(list(profiles.GLOBAL_FIELD_UNITS))
            final_group = handle.create_group("final_status")
            final_dataset = final_group.create_dataset("values", data=np.asarray(final_status[0], dtype=np.float64))
            final_dataset.attrs["field_names"] = _json_attribute(list(profiles.FINAL_STATUS_FIELDS))
            final_dataset.attrs["units"] = _json_attribute(list(profiles.FINAL_STATUS_UNITS))
            _write_json_dataset(handle.create_group("qa"), "case_qa_json", case_qa)
        handle.flush()


def _hdf5_dataset(handle: h5py.File, name: str) -> h5py.Dataset:
    """Return one required HDF5 dataset with a path-rich type error."""
    value = handle.get(name)
    if not isinstance(value, h5py.Dataset):
        msg = f"Canonical HDF5 member {name!r} must be a dataset."
        raise TypeError(msg)
    return value


def _hdf5_text_attribute(value: Any, *, label: str) -> str:
    """Return one required textual HDF5 attribute."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if not isinstance(value, str):
        msg = f"Canonical HDF5 attribute {label!r} must be text."
        raise TypeError(msg)
    return value


def _hdf5_json_dataset(handle: h5py.File, name: str) -> Any:
    """Load one canonical JSON text dataset."""
    dataset = _hdf5_dataset(handle, name)
    if dataset.shape != ():
        msg = f"Canonical JSON provenance member {name!r} must be scalar text."
        raise ValueError(msg)
    return json.loads(_hdf5_text_attribute(dataset[()], label=name))


def _is_sha256(value: Any) -> bool:
    """Return whether a value is one canonical lowercase SHA-256 digest."""
    return isinstance(value, str) and len(value) == _SHA256_HEX_LENGTH and set(value).issubset(_SHA256_CHARACTERS)


def _safe_relative_path(value: Any, *, label: str) -> str:
    """Validate one portable repository- or artifact-relative path."""
    if not isinstance(value, str) or not value or "\\" in value:
        msg = f"{label} must be a non-empty POSIX relative path."
        raise ValueError(msg)
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts or candidate.as_posix() != value:
        msg = f"{label} must be a safe normalized POSIX relative path."
        raise ValueError(msg)
    return value


def _validate_hash_record(value: Any, *, label: str, include_role: bool) -> str | None:
    """Validate one exact portable file hash/size record and return its role."""
    expected = {"sha256", "size_bytes", "role"} if include_role else {"sha256", "size_bytes"}
    if not isinstance(value, dict) or set(value) != expected or not _is_sha256(value.get("sha256")):
        msg = f"{label} has an invalid hash record."
        raise ValueError(msg)
    size = value.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        msg = f"{label}.size_bytes must be a positive integer."
        raise ValueError(msg)
    role = value.get("role")
    if include_role and (not isinstance(role, str) or not role):
        msg = f"{label}.role must be non-empty text."
        raise ValueError(msg)
    return role if isinstance(role, str) else None


def _validate_input_file_provenance(value: Any, *, profile: str) -> None:
    """Validate exact profile-specific input-file identities."""
    expected = {"fields.csv"}
    if profile == profiles.TRANSIENT_DRYING_PROFILE:
        expected.update({"scalars.csv", "schedule.csv"})
    if not isinstance(value, dict) or set(value) != expected:
        msg = f"Canonical input-file provenance must contain exactly {sorted(expected)}."
        raise ValueError(msg)
    for filename, record in value.items():
        _validate_hash_record(record, label=f"input_files[{filename!r}]", include_role=False)


def _validate_source_export_provenance(
    value: Any,
    *,
    profile_contract: profiles.SimulationProfile,
    retention_policy: str,
) -> None:
    """Validate exact source-export conversion, shape, hash, and retention evidence."""
    if not isinstance(value, dict) or not value:
        msg = "Canonical source-export provenance must be one non-empty mapping."
        raise ValueError(msg)
    role_counts = {spec.role: 0 for spec in profile_contract.export_roles}
    expected_keys = {
        "logical_role",
        "configured_relative_name",
        "sha256",
        "size_bytes",
        "row_count",
        "column_count",
        "conversion_status",
        "retained",
    }
    for relative_path, record in value.items():
        _safe_relative_path(relative_path, label="source export path")
        if not isinstance(record, dict) or set(record) != expected_keys:
            message = f"source_exports[{relative_path!r}] has an invalid evidence record."
            raise ValueError(message)
        role = record.get("logical_role")
        row_count = record.get("row_count")
        column_count = record.get("column_count")
        if (
            role not in role_counts
            or record.get("configured_relative_name") != relative_path
            or not _is_sha256(record.get("sha256"))
            or isinstance(record.get("size_bytes"), bool)
            or not isinstance(record.get("size_bytes"), int)
            or record["size_bytes"] < 1
            or (row_count is not None and (isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 1))
            or (column_count is not None and (isinstance(column_count, bool) or not isinstance(column_count, int) or column_count < 1))
            or record.get("conversion_status") != "converted"
            or record.get("retained") is not (retention_policy == "full")
        ):
            message = f"source_exports[{relative_path!r}] has invalid conversion or retention evidence."
            raise ValueError(message)
        role_counts[str(role)] += 1
    for spec in profile_contract.export_roles:
        count = role_counts[spec.role]
        if (spec.required and count < 1) or (not spec.allow_multiple and count > 1):
            msg = f"Canonical source-export multiplicity is invalid for role {spec.role!r}: {count}."
            raise ValueError(msg)


def _dataset_is_finite(dataset: h5py.Dataset) -> bool:
    """Check a field dataset incrementally without materializing a trajectory."""
    if not dataset.shape:
        return bool(np.isfinite(np.asarray(dataset)).all())
    return all(np.isfinite(np.asarray(dataset[index])).all() for index in range(dataset.shape[0]))


def _require_group_members(handle: h5py.File, name: str, expected: set[str]) -> h5py.Group:
    """Return one group only when its direct membership is exact."""
    group = handle.get(name)
    if not isinstance(group, h5py.Group) or set(group) != expected:
        msg = f"Canonical HDF5 group {name!r} must contain exactly {sorted(expected)}."
        raise ValueError(msg)
    return group


def _dataset_contract(dataset: h5py.Dataset, *, names: tuple[str, ...], units: tuple[str, ...], label: str) -> None:
    """Validate exact ordered name and unit metadata for one dataset."""
    observed_names = json.loads(_hdf5_text_attribute(dataset.attrs.get("field_names", ""), label=f"{label}.field_names"))
    observed_units = json.loads(_hdf5_text_attribute(dataset.attrs.get("units", ""), label=f"{label}.units"))
    if observed_names != list(names) or observed_units != list(units):
        msg = f"Canonical {label} has fields {observed_names} with units {observed_units}, expected {list(names)} with {list(units)}."
        raise ValueError(msg)


def _validate_hdf5_members(handle: h5py.File, profile: str) -> None:
    """Require exact root membership for one source profile."""
    expected = {"coords", "static", "provenance"}
    if profile == profiles.STEADY_FLOW_PROFILE:
        expected.add("stationary_fixed")
    if profile == profiles.TRANSIENT_DRYING_PROFILE:
        expected |= {"scalar", "time", "transient", "schedule", "global", "final_status", "qa"}
        if "exact_stop" in handle:
            expected.add("exact_stop")
    if set(handle) != expected:
        msg = f"Canonical HDF5 group membership mismatch for profile {profile!r}: {sorted(handle)}"
        raise ValueError(msg)


def _validate_hdf5_provenance(
    handle: h5py.File,
    profile: str,
    profile_contract: profiles.SimulationProfile,
) -> tuple[dict[str, Any], str | None, scalar_handoff_contract.ScalarHandoffAdmission | None, dict[str, Any]]:
    """Validate complete scientific, input, conditioning, and template provenance."""
    expected = {
        "scientific_config_json",
        "case_scientific_provenance_json",
        "input_files_json",
        "source_exports_json",
        "template_json",
        "stationary_fixed_ownership_json",
    }
    if profile == profiles.TRANSIENT_DRYING_PROFILE:
        expected.add("scalar_handoff_json")
    _require_group_members(handle, "provenance", expected)
    scientific = _hdf5_json_dataset(handle, "provenance/scientific_config_json")
    case_scientific = _hdf5_json_dataset(
        handle,
        "provenance/case_scientific_provenance_json",
    )
    input_files = _hdf5_json_dataset(handle, "provenance/input_files_json")
    source_exports = _hdf5_json_dataset(handle, "provenance/source_exports_json")
    template = _hdf5_json_dataset(handle, "provenance/template_json")
    fixed_ownership = _hdf5_json_dataset(
        handle,
        "provenance/stationary_fixed_ownership_json",
    )
    expected_fixed = {
        name: {
            "owner": "package_fixed",
            "unit": unit,
            "fixed_value": scientific["scientific_fixed_values"][name],
        }
        for name, unit in zip(
            profiles.STATIONARY_FIXED_FIELDS,
            profiles.STATIONARY_FIXED_UNITS,
            strict=True,
        )
    }
    if not isinstance(scientific, dict) or scientific.get("simulation_profile") != profile or fixed_ownership != expected_fixed:
        msg = "Canonical HDF5 scientific or stationary-conditioning provenance is invalid."
        raise ValueError(msg)
    required_case_keys = {
        "schema_kind",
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
    }
    optional_case_keys = {"schedule_diagnostics"}
    if (
        not isinstance(case_scientific, dict)
        or not required_case_keys.issubset(case_scientific)
        or set(case_scientific).difference(required_case_keys | optional_case_keys)
        or case_scientific.get("schema_kind") != _CASE_SCIENTIFIC_PROVENANCE_SCHEMA_KIND
    ):
        msg = "Canonical HDF5 realized case-scientific provenance schema is invalid."
        raise ValueError(msg)
    matched_attributes = (
        "case_id",
        "case_input_id",
        "simulation_case_id",
        "material_family",
        "domain_profile",
        "sampling_regime",
        "natural_support_state",
    )
    if any(case_scientific[name] != handle.attrs.get(name) for name in matched_attributes) or case_scientific["case_index"] != handle.attrs.get(
        "case_index"
    ):
        msg = "Canonical HDF5 case-scientific provenance disagrees with identity attributes."
        raise ValueError(msg)
    sampled_values = case_scientific["sampled_values"]
    sampled_units = case_scientific["sampled_units"]
    block_provenance = case_scientific["block_provenance"]
    ood = case_scientific["ood"]
    if (
        not isinstance(sampled_values, dict)
        or not sampled_values
        or not isinstance(sampled_units, dict)
        or set(sampled_values) != set(sampled_units)
        or not isinstance(block_provenance, dict)
        or not block_provenance
        or not isinstance(case_scientific["seed_evidence"], dict)
        or not isinstance(case_scientific["coupled_selections"], dict)
        or not isinstance(case_scientific["spatial_diagnostics"], dict)
        or not isinstance(ood, dict)
        or ood.get("natural_support_state") != case_scientific["natural_support_state"]
    ):
        msg = "Canonical HDF5 realized values, units, seeds, blocks, diagnostics, or OOD provenance are invalid."
        raise ValueError(msg)
    diagnostics = case_scientific["spatial_diagnostics"]
    try:
        fields_service.validate_porosity_diagnostics(diagnostics["porosity"])
    except (KeyError, TypeError, ValueError) as error:
        msg_0 = "Canonical HDF5 porosity diagnostics are invalid."
        raise ValueError(msg_0) from error
    material_contract = scientific.get("material")
    if isinstance(material_contract, dict):
        active_names = material_contract.get("active_coordinate_names")
        active_blocks = material_contract.get("active_sampling_blocks")
        registry = material_contract.get("parameter_registry")
        if (
            not isinstance(active_names, list)
            or not set(active_names).issubset(sampled_values)
            or not isinstance(active_blocks, list)
            or set(active_blocks) != set(block_provenance)
            or not isinstance(registry, dict)
        ):
            msg = "Canonical HDF5 realized provenance does not cover every profile-active coordinate and block."
            raise ValueError(msg)
    if profile == profiles.TRANSIENT_DRYING_PROFILE and "schedule_diagnostics" not in case_scientific:
        msg = "Canonical transient HDF5 is missing realized schedule diagnostics."
        raise ValueError(msg)
    _validate_input_file_provenance(input_files, profile=profile)
    scalar_handoff: scalar_handoff_contract.ScalarHandoffAdmission | None = None
    if profile == profiles.TRANSIENT_DRYING_PROFILE:
        raw_handoff = _hdf5_json_dataset(
            handle,
            "provenance/scalar_handoff_json",
        )
        if (
            not isinstance(raw_handoff, dict)
            or set(raw_handoff)
            != {
                "mechanism",
                "filename",
                "fresh_per_case",
                "runtime_validation",
                "entries",
            }
            or raw_handoff.get("mechanism") != "case_local_long_form_csv"
            or raw_handoff.get("filename") != "scalars.csv"
            or raw_handoff.get("fresh_per_case") is not True
            or raw_handoff.get("runtime_validation") != "required"
        ):
            msg = "Canonical transient scalar-handoff provenance is invalid."
            raise ValueError(msg)
        scalar_identity = input_files[raw_handoff["filename"]]
        scalar_handoff = scalar_handoff_contract.admit_transient_scalar_handoff(
            raw_handoff["entries"],
            source_path=Path(raw_handoff["filename"]),
            source_filename=raw_handoff["filename"],
            sha256=scalar_identity["sha256"],
            size_bytes=scalar_identity["size_bytes"],
        )
    retention_policy = _hdf5_text_attribute(
        handle.attrs.get("retention_policy", ""),
        label="retention_policy",
    )
    if retention_policy not in {"full", "compact"}:
        message = "Canonical HDF5 retention policy is invalid."
        raise ValueError(message)
    _validate_source_export_provenance(
        source_exports,
        profile_contract=profile_contract,
        retention_policy=retention_policy,
    )
    template_sha256 = _hdf5_text_attribute(
        handle.attrs.get("template_sha256", ""),
        label="template_sha256",
    )
    expected_template = {
        "sha256": template_sha256,
        "sha256_validation": "pass",
        "comsol_internal_contract": "runtime_validation_required",
    }
    reference_template = scientific.get("reference_template")
    if "template_relative_path" in handle.attrs or reference_template != {"sha256": template_sha256}:
        msg = "Canonical HDF5 template identity must contain bytes only."
        raise ValueError(msg)
    if not _is_sha256(template_sha256) or template != expected_template:
        msg = "Canonical HDF5 persisted template identity or runtime-validation provenance is invalid."
        raise ValueError(msg)
    return scientific, None, scalar_handoff, fixed_ownership


def _validate_hdf5_static_and_parameters(
    handle: h5py.File,
    profile: str,
    scalar_handoff: scalar_handoff_contract.ScalarHandoffAdmission | None,
    scientific: Mapping[str, Any],
) -> tuple[h5py.Dataset, tuple[str, ...]]:
    """Validate configured grid, static fields, and parameter provenance."""
    _require_group_members(handle, "coords", {"x", "y"})
    _require_group_members(handle, "static", {"fields"})
    x_axis = _hdf5_dataset(handle, "coords/x")
    y_axis = _hdf5_dataset(handle, "coords/y")
    static = _hdf5_dataset(handle, "static/fields")
    if x_axis.dtype != np.float64 or y_axis.dtype != np.float64 or static.dtype != np.float32:
        msg = "Canonical coordinate/static dtypes are invalid."
        raise ValueError(msg)
    x_unit = _hdf5_text_attribute(x_axis.attrs.get("unit", ""), label="coords.x.unit")
    y_unit = _hdf5_text_attribute(y_axis.attrs.get("unit", ""), label="coords.y.unit")
    if x_unit != "m" or y_unit != "m":
        msg = "Canonical coordinate units must be explicit metres."
        raise ValueError(msg)
    grid = scientific["grid"]
    storage = scientific["storage"]
    fixed_values = scientific["scientific_fixed_values"]
    nx = int(grid["nx"])
    ny = int(grid["ny"])
    expected_x = np.linspace(0.0, float(grid["Lx"]), nx, dtype=np.float64)
    expected_y = np.linspace(0.0, float(grid["Ly"]), ny, dtype=np.float64)
    x_values = np.asarray(x_axis, dtype=np.float64)
    y_values = np.asarray(y_axis, dtype=np.float64)
    if (
        x_values.shape != expected_x.shape
        or y_values.shape != expected_y.shape
        or not np.isfinite(x_values).all()
        or not np.isfinite(y_values).all()
        or not np.allclose(x_values, expected_x, rtol=0.0, atol=_COORDINATE_ATOL)
        or not np.allclose(y_values, expected_y, rtol=0.0, atol=_COORDINATE_ATOL)
    ):
        msg = "Canonical coordinate axes disagree with the embedded configured grid."
        raise ValueError(msg)
    static_names = profiles.static_field_names(profile)
    static_units = profiles.static_field_units(profile)
    if static.shape != (len(static_names), ny, nx) or not _dataset_is_finite(static):
        msg = "Canonical static field shape or finiteness is invalid."
        raise ValueError(msg)
    expected_static_chunks = (
        1,
        min(int(storage["chunk_y"]), ny),
        min(int(storage["chunk_x"]), nx),
    )
    if not _compression_matches(static, storage) or static.chunks != expected_static_chunks:
        msg = "Canonical static compression or chunking contract is invalid."
        raise ValueError(msg)
    _dataset_contract(static, names=static_names, units=static_units, label="static")
    scalar_names: tuple[str, ...]
    scalar_units: tuple[str, ...]
    if profile == profiles.STEADY_FLOW_PROFILE:
        _require_group_members(handle, "stationary_fixed", {"values"})
        scalar = _hdf5_dataset(handle, "stationary_fixed/values")
        scalar_names = profiles.STATIONARY_FIXED_FIELDS
        scalar_units = profiles.STATIONARY_FIXED_UNITS
        scalar_values = np.asarray(scalar, dtype=np.float64)
        ownership = json.loads(
            _hdf5_text_attribute(
                scalar.attrs.get("ownership", ""),
                label="stationary_fixed.ownership",
            )
        )
        runtime_source = _hdf5_text_attribute(
            scalar.attrs.get("runtime_source", ""),
            label="stationary_fixed.runtime_source",
        )
        expected_values = np.asarray(
            [fixed_values[name] for name in scalar_names],
            dtype=np.float64,
        )
        if (
            scalar_handoff is not None
            or scalar.dtype != np.float64
            or scalar.shape != (len(scalar_names),)
            or ownership != ["package_fixed"] * len(scalar_names)
            or runtime_source != "canonical_template"
            or not np.array_equal(scalar_values, expected_values)
        ):
            msg = "Canonical configured stationary values or provenance are invalid."
            raise ValueError(msg)
        _dataset_contract(
            scalar,
            names=scalar_names,
            units=scalar_units,
            label="stationary_fixed",
        )
        return scalar, scalar_names

    if scalar_handoff is None:
        message = "Canonical transient HDF5 is missing admitted scalar provenance."
        raise ValueError(message)
    _require_group_members(handle, "scalar", {"values"})
    scalar = _hdf5_dataset(handle, "scalar/values")
    scalar_names = scalar_handoff.field_names
    scalar_units = scalar_handoff.units
    scalar_values = np.asarray(scalar, dtype=np.float64)
    ownership = json.loads(
        _hdf5_text_attribute(
            scalar.attrs.get("ownership", ""),
            label="scalar.ownership",
        )
    )
    expected_values = np.asarray(scalar_handoff.values, dtype=np.float64)
    if (
        scalar.dtype != np.float64
        or scalar.shape != (len(profiles.TRANSIENT_SCALAR_INPUT_FIELDS),)
        or scalar_names != profiles.TRANSIENT_SCALAR_INPUT_FIELDS
        or scalar_units != profiles.TRANSIENT_SCALAR_INPUT_UNITS
        or ownership != list(scalar_handoff.ownership)
        or not np.isfinite(scalar_values).all()
        or not np.array_equal(scalar_values, expected_values)
    ):
        message = "Canonical transient scalar values or handoff provenance are invalid."
        raise ValueError(message)
    _dataset_contract(
        scalar,
        names=scalar_names,
        units=scalar_units,
        label="scalar",
    )
    return scalar, scalar_names


def _validate_hdf5_regular_trajectory(
    handle: h5py.File,
    scientific: Mapping[str, Any],
) -> np.ndarray:
    """Validate the configured regular-only axis and absolute trajectory."""
    _require_group_members(handle, "transient", {"fields"})
    time = _hdf5_dataset(handle, "time")
    transient = _hdf5_dataset(handle, "transient/fields")
    time_values = np.asarray(time, dtype=np.float64)
    time_contract = scientific["time"]
    grid = scientific["grid"]
    storage = scientific["storage"]
    configured_times = np.asarray(time_contract["regular_times"], dtype=np.float64)
    tolerance = time_classification_tolerance(time_contract)
    if (
        time.dtype != np.float64
        or transient.dtype != np.float32
        or time_values.ndim != 1
        or time_values.size < 1
        or time_values.size > configured_times.size
        or not np.array_equal(time_values, configured_times[: time_values.size])
        or _hdf5_text_attribute(time.attrs.get("unit", ""), label="time.unit") != "h"
        or float(time.attrs.get("classification_atol", -1.0)) != tolerance
        or _hdf5_text_attribute(time.attrs.get("classification_basis", ""), label="time.classification_basis")
        != _time_classification_basis(time_contract)
        or not _dataset_is_finite(transient)
    ):
        msg = "Canonical regular time axis, dtypes, or classification provenance is invalid."
        raise ValueError(msg)
    time_size = time.size
    if time_size is None:
        msg = "Canonical regular time dataset must have a finite element count."
        raise ValueError(msg)
    expected_shape = (
        time_size,
        len(profiles.TRANSIENT_FIELD_NAMES),
        int(grid["ny"]),
        int(grid["nx"]),
    )
    if transient.shape != expected_shape:
        msg = "Canonical regular transient field shape is invalid."
        raise ValueError(msg)
    _dataset_contract(
        transient,
        names=profiles.TRANSIENT_FIELD_NAMES,
        units=profiles.TRANSIENT_FIELD_UNITS,
        label="transient",
    )
    expected_chunks = (
        min(int(storage["chunk_time"]), time_size),
        1,
        min(int(storage["chunk_y"]), int(grid["ny"])),
        min(int(storage["chunk_x"]), int(grid["nx"])),
    )
    if not _compression_matches(transient, storage) or transient.chunks != expected_chunks:
        msg = "Canonical transient compression or chunking contract is invalid."
        raise ValueError(msg)
    return time_values


def _validate_temporal_provenance(value: Any) -> None:
    """
    Admit the output and knot clock provenance only as the resolved records the Generation loader writes.

    The provenance contract must rebuild every record unchanged from its own embedded source records, which refuses missing
    or unknown fields, an unadmitted evidence class, and missing, unknown, or unreferenced source records.
    """
    message = "Canonical separate output and schedule horizons require complete temporal provenance"
    time_fields = {"start", "stop", "interval", "internal_steps", "irregular_stop_state"}
    if (
        not isinstance(value, Mapping)
        or set(value) != {"output_time", "schedule_time"}
        or any(
            not isinstance(records, Mapping) or set(records) != time_fields or not all(isinstance(record, Mapping) for record in records.values())
            for records in value.values()
        )
    ):
        msg = f"{message}."
        raise ValueError(msg)
    for clock, records in value.items():
        for name, record in records.items():
            label = f"temporal_provenance.{clock}.{name}"
            embedded = record.get("sources")
            compact = {key: item for key, item in record.items() if key != "sources"}
            try:
                sources = provenance_contract.validate_source_registry({"schema_kind": "generation_sources", "sources": embedded}) if embedded else {}
                rebuilt = provenance_contract.resolve_provenance(compact, sources=sources, label=label)
            except (TypeError, ValueError) as error:
                msg = f"{message}: {label} is not a resolved provenance record."
                raise ValueError(msg) from error
            if rebuilt != record:
                msg = f"{message}: {label} must embed exactly its referenced source records."
                raise ValueError(msg)


def _validate_hdf5_schedule(
    handle: h5py.File,
    scientific: Mapping[str, Any],
) -> None:
    """Validate the exact COMSOL boundary table and its clock evidence without changing regular output time."""
    _require_group_members(handle, "schedule", {"values"})
    schedule = _hdf5_dataset(handle, "schedule/values")
    values = np.asarray(schedule, dtype=np.float64)
    storage = scientific["storage"]
    if (
        schedule.dtype != np.float64
        or values.ndim != _TABLE_RANK
        or values.shape[1] != len(profiles.SCHEDULE_FIELDS)
        or not np.isfinite(values).all()
        or not _compression_matches(schedule, storage)
    ):
        msg = "COMSOL boundary schedule dtype, shape, finiteness, or compression is invalid."
        raise ValueError(msg)
    _dataset_contract(
        schedule,
        names=profiles.SCHEDULE_FIELDS,
        units=profiles.SCHEDULE_UNITS,
        label="schedule",
    )
    p_ref = float(scientific["scientific_fixed_values"]["p_ref"])
    conversion = json.loads(
        _hdf5_text_attribute(
            schedule.attrs.get("conversion_pressure", ""),
            label="schedule.conversion_pressure",
        )
    )
    conversion_owner = _hdf5_text_attribute(
        schedule.attrs.get("humidity_conversion_owner", ""),
        label="schedule.humidity_conversion_owner",
    )
    case_scientific = _hdf5_json_dataset(handle, "provenance/case_scientific_provenance_json")
    metadata = case_scientific.get("schedule_diagnostics")
    sampled_values = case_scientific.get("sampled_values")
    boundary_handoff = json.loads(
        _hdf5_text_attribute(
            schedule.attrs.get("boundary_handoff", ""),
            label="schedule.boundary_handoff",
        )
    )
    handoff_ramp = boundary_handoff.get("startup_ramp") if isinstance(boundary_handoff, Mapping) else None
    if (
        conversion
        != {
            "name": "p_ref",
            "value": p_ref,
            "unit": "Pa",
            "owner": "package_fixed",
        }
        or conversion_owner != "generation_schedule"
        or not isinstance(metadata, Mapping)
        or not isinstance(sampled_values, Mapping)
        or not isinstance(handoff_ramp, Mapping)
        or boundary_handoff != metadata.get("boundary_handoff")
    ):
        msg = "COMSOL boundary schedule provenance is invalid."
        raise ValueError(msg)
    # Every handoff, a disabled one too, persists the complete ramp policy; it is required evidence, read like input admission.
    try:
        ramp_policy = {"enabled": handoff_ramp["enabled"], "duration_h": handoff_ramp["duration_h"]}
    except KeyError as error:
        msg = f"COMSOL boundary handoff startup-ramp evidence is malformed: it lacks {error}."
        raise ValueError(msg) from error
    enabled, duration_h = ramp_policy["enabled"], ramp_policy["duration_h"]
    # The scientific identity of a disabled ramp names only `enabled`.
    if scientific.get("boundary_schedule") != {"startup_ramp": ramp_policy if enabled is True else {"enabled": enabled}}:
        msg = "COMSOL boundary handoff disagrees with active scientific startup identity."
        raise ValueError(msg)
    output_time = scientific["time"]
    separate_clocks = "schedule_time" in scientific
    knot_times = np.asarray((scientific["schedule_time"] if separate_clocks else output_time)["regular_times"], dtype=np.float64)
    expected_policy = schedule_service.SEPARATE_OUTPUT_TIME_POLICY if separate_clocks else schedule_service.COINCIDENT_OUTPUT_TIME_POLICY
    if (
        boundary_handoff.get("regular_output_time_policy") != expected_policy
        or ("regular_output_grid" in boundary_handoff) != separate_clocks
        or ("temporal_provenance" in schedule.attrs) != separate_clocks
    ):
        msg = "Canonical boundary handoff policy or schedule attributes disagree with the scientific output and schedule clocks."
        raise ValueError(msg)
    if separate_clocks:
        _validate_temporal_provenance(
            json.loads(_hdf5_text_attribute(schedule.attrs.get("temporal_provenance", ""), label="schedule.temporal_provenance"))
        )
        expected_output_grid = {
            "start_h": output_time["start"],
            "stop_h": output_time["regular_times"][-1],
            "interval_h": output_time["interval"],
            "node_count": len(output_time["regular_times"]),
        }
        if boundary_handoff.get("regular_output_grid") != expected_output_grid:
            msg = "Canonical boundary handoff disagrees with the actual regular output grid."
            raise ValueError(msg)
    expected_grid = {
        "start_h": float(knot_times[0]),
        "stop_h": float(knot_times[-1]),
        "interval_h": float(knot_times[1] - knot_times[0]),
        "node_count": int(knot_times.size),
    }
    if boundary_handoff.get("canonical_regular_grid") != expected_grid:
        msg = "Canonical boundary handoff disagrees with the configured schedule knot grid."
        raise ValueError(msg)
    # Output and knot clocks are independent: the output grid must lie inside the knot support, and the
    # table holds the knots and the ramp nodes, not a row at every output time.
    requested_times = schedule_service.regular_output_times(boundary_handoff, knot_times)
    if not np.array_equal(requested_times, np.asarray(output_time["regular_times"], dtype=np.float64)):
        msg = "Canonical boundary handoff does not declare the actual regular output times inside the schedule knot support."
        raise ValueError(msg)
    ramp_duration: float | None = None
    if enabled is True:
        if isinstance(duration_h, bool) or not isinstance(duration_h, (int, float)) or not np.isfinite(float(duration_h)):
            msg = "Canonical schedule startup support must have a finite duration."
            raise ValueError(msg)
        ramp_duration = float(duration_h)
    # One owner rebuilds the canonical knots behind the table and checks node times, replaced knots, and the rejoin.
    schedule_service.canonical_knot_rows(values, boundary_handoff, knot_times=knot_times, ramp_duration_h=ramp_duration)
    # The stored table passes the same physical boundary and derived-RH rule as input admission, from the case's own evidence.
    schedule_service.validate_comsol_boundary_schedule(
        values,
        regular_times=knot_times,
        startup_ramp=ramp_policy,
        initial_temperature=float(sampled_values["T_init"]),
        source_air_temperature=float(sampled_values["T_amb"]),
        pressure=p_ref,
        metadata=metadata,
    )
    # The published static fields are float32, so the startup is not re-derived here: raw input admission binds it to
    # the float64 initial moisture field (schedule_service.validate_startup_binding). The grid still fixes the row size.
    if enabled is True and handoff_ramp["inlet_row_cell_count"] != int(scientific["grid"]["nx"]):
        msg = "COMSOL startup evidence must record one inlet-row cell per grid column."
        raise ValueError(msg)


def _complete_hdf5_time(
    handle: h5py.File,
    regular_time: np.ndarray,
    scientific: Mapping[str, Any],
) -> np.ndarray:
    """Validate and append one optional configured diagnostic exact-stop time."""
    if "exact_stop" not in handle:
        return regular_time
    exact_group = _require_group_members(handle, "exact_stop", {"time", "fields"})
    exact_time = _hdf5_dataset(handle, "exact_stop/time")
    exact_fields = _hdf5_dataset(handle, "exact_stop/fields")
    values = np.asarray(exact_time, dtype=np.float64)
    unit = _hdf5_text_attribute(exact_time.attrs.get("unit", ""), label="exact_stop.time.unit")
    time_contract = scientific["time"]
    grid = scientific["grid"]
    storage = scientific["storage"]
    tolerance = time_classification_tolerance(time_contract)
    configured_times = np.asarray(time_contract["regular_times"], dtype=np.float64)
    separated_from_regular = values.shape == (1,) and np.min(np.abs(configured_times - values[0])) > tolerance
    expected_shape = (
        len(profiles.TRANSIENT_FIELD_NAMES),
        int(grid["ny"]),
        int(grid["nx"]),
    )
    expected_chunks = (
        1,
        min(int(storage["chunk_y"]), int(grid["ny"])),
        min(int(storage["chunk_x"]), int(grid["nx"])),
    )
    if (
        exact_time.dtype != np.float64
        or values.shape != (1,)
        or not _follows_last_regular_state(float(values[0]), float(regular_time[-1]), time_contract)
        or values[0] > float(time_contract["stop"]) + tolerance
        or not separated_from_regular
        or exact_fields.dtype != np.float32
        or exact_fields.shape != expected_shape
        or not _compression_matches(exact_fields, storage)
        or exact_fields.chunks != expected_chunks
        or not _dataset_is_finite(exact_fields)
        or unit != "h"
        or exact_group.attrs.get("usage") != "diagnostic_only_no_training_transition"
    ):
        msg = "Canonical exact-stop diagnostic contract is invalid."
        raise ValueError(msg)
    _dataset_contract(
        exact_fields,
        names=profiles.TRANSIENT_FIELD_NAMES,
        units=profiles.TRANSIENT_FIELD_UNITS,
        label="exact_stop.fields",
    )
    return np.concatenate((regular_time, values))


def _validate_hdf5_diagnostics(
    handle: h5py.File,
    complete_time: np.ndarray,
    scientific: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Validate complete global diagnostics and actual Final Status, and return the admitted per-case QA record."""
    _require_group_members(handle, "global", {"values"})
    _require_group_members(handle, "final_status", {"values"})
    global_values = _hdf5_dataset(handle, "global/values")
    final_status = _hdf5_dataset(handle, "final_status/values")
    global_array = np.asarray(global_values, dtype=np.float64)
    final_array = np.asarray(final_status, dtype=np.float64)
    storage = scientific["storage"]
    tolerance = time_classification_tolerance(scientific["time"])
    # The layout first, so a case without the current global fields is refused by name rather than by shape.
    _dataset_contract(
        global_values,
        names=profiles.GLOBAL_FIELD_NAMES,
        units=profiles.GLOBAL_FIELD_UNITS,
        label="global",
    )
    if (
        global_values.dtype != np.float64
        or global_array.shape != (complete_time.size, len(profiles.GLOBAL_FIELD_NAMES))
        or not np.isfinite(global_array).all()
        or not _compression_matches(global_values, storage)
        or not np.allclose(global_array[:, 0], complete_time, rtol=0.0, atol=tolerance)
    ):
        msg = "Canonical complete global diagnostic values or time semantics are invalid."
        raise ValueError(msg)
    if (
        final_status.dtype != np.float64
        or final_array.shape != (len(profiles.FINAL_STATUS_FIELDS),)
        or not np.isfinite(final_array).all()
        or abs(final_array[0] - complete_time[-1]) > tolerance
    ):
        msg = "Canonical final-status values or actual final time are invalid."
        raise ValueError(msg)
    _dataset_contract(
        final_status,
        names=profiles.FINAL_STATUS_FIELDS,
        units=profiles.FINAL_STATUS_UNITS,
        label="final_status",
    )
    _require_group_members(handle, "qa", {"case_qa_json"})
    return validate_case_qa(_hdf5_json_dataset(handle, "qa/case_qa_json"), profile=profiles.TRANSIENT_DRYING_PROFILE)


def _validate_hdf5_transient(
    handle: h5py.File,
    scientific: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Validate all transient-only members and return the admitted per-case QA record."""
    regular_time = _validate_hdf5_regular_trajectory(handle, scientific)
    _validate_hdf5_schedule(handle, scientific)
    complete_time = _complete_hdf5_time(handle, regular_time, scientific)
    return _validate_hdf5_diagnostics(handle, complete_time, scientific)


def validate_case_hdf5(
    path: Path,
    *,
    expected_profile: str | None = None,
    include_reuse_evidence: bool = False,
) -> dict[str, Any]:
    """Validate exact layout, provenance, units, shapes, and identities; the result carries the transient per-case QA record."""
    if not isinstance(include_reuse_evidence, bool):
        message = "include_reuse_evidence must be boolean."
        raise TypeError(message)
    if not path.is_file() or path.is_symlink():
        msg = f"Canonical case HDF5 is missing or unsafe: {path}"
        raise FileNotFoundError(msg)
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("schema_kind") != HDF5_SCHEMA_KIND:
            msg = f"Unsupported canonical case HDF5 schema: {path}"
            raise ValueError(msg)
        profile = _hdf5_text_attribute(handle.attrs.get("simulation_profile", ""), label="simulation_profile")
        if expected_profile is not None and profile != expected_profile:
            msg = f"Canonical case profile mismatch: expected {expected_profile!r}, got {profile!r}."
            raise ValueError(msg)
        profile_contract = profiles.resolve_profile(profile)
        _validate_hdf5_members(handle, profile)
        (
            scientific,
            template_relative_path,
            scalar_handoff,
            _fixed_ownership,
        ) = _validate_hdf5_provenance(
            handle,
            profile,
            profile_contract,
        )
        _validate_hdf5_static_and_parameters(
            handle,
            profile,
            scalar_handoff,
            scientific,
        )
        case_qa = _validate_hdf5_transient(handle, scientific) if profile == profiles.TRANSIENT_DRYING_PROFILE else None
        identities = {
            name: _hdf5_text_attribute(handle.attrs[name], label=name)
            for name in ("case_input_id", "simulation_case_id", "scientific_config_digest", "template_sha256")
        }
        if any(not _is_sha256(value) for value in identities.values()):
            msg = "Canonical HDF5 identity attributes are malformed."
            raise ValueError(msg)
        export_contract_sha256 = _hdf5_text_attribute(
            handle.attrs.get("export_contract_sha256", ""),
            label="export_contract_sha256",
        )
        available_views = json.loads(_hdf5_text_attribute(handle.attrs.get("available_learning_views", ""), label="available_learning_views"))
        airflow_source = _hdf5_text_attribute(handle.attrs.get("airflow_source", ""), label="airflow_source")
        retention_policy = _hdf5_text_attribute(
            handle.attrs.get("retention_policy", ""),
            label="retention_policy",
        )
        if (
            not _is_sha256(export_contract_sha256)
            or available_views != list(profile_contract.available_learning_views)
            or airflow_source != profile_contract.airflow_source
            or retention_policy not in {"full", "compact"}
        ):
            msg = "Canonical HDF5 export, learning-view, or airflow provenance is invalid."
            raise ValueError(msg)
        if config_contract.compute_scientific_config_digest(scientific) != identities["scientific_config_digest"]:
            msg = "Canonical HDF5 scientific provenance digest is inconsistent."
            raise ValueError(msg)
        if "git_commit" in handle.attrs:
            message = "Canonical HDF5 scientific content must not embed execution Git provenance."
            raise ValueError(message)
        result: dict[str, Any] = {
            "simulation_profile": profile,
            "git_commit": None,
            "template_relative_path": template_relative_path,
            "export_contract_sha256": export_contract_sha256,
            "available_learning_views": tuple(available_views),
            "airflow_source": airflow_source,
            "retention_policy": retention_policy,
            "case_qa": case_qa,
            **identities,
        }
        if include_reuse_evidence:
            result["reuse_evidence"] = {
                "case_scientific_provenance": _hdf5_json_dataset(
                    handle,
                    "provenance/case_scientific_provenance_json",
                ),
                "input_files": _hdf5_json_dataset(
                    handle,
                    "provenance/input_files_json",
                ),
                "scalar_handoff": (
                    _hdf5_json_dataset(handle, "provenance/scalar_handoff_json") if profile == profiles.TRANSIENT_DRYING_PROFILE else None
                ),
                "template": _hdf5_json_dataset(
                    handle,
                    "provenance/template_json",
                ),
            }
        return result


def read_transient_final_bulk_moisture(path: Path) -> float:
    """Read authoritative final bulk moisture from one canonical transient case."""
    if not path.is_file() or path.is_symlink():
        message = f"Canonical transient case HDF5 is missing or unsafe: {path}"
        raise FileNotFoundError(message)
    with h5py.File(path, "r") as handle:
        profile = _hdf5_text_attribute(
            handle.attrs.get("simulation_profile", ""),
            label="simulation_profile",
        )
        if profile != profiles.TRANSIENT_DRYING_PROFILE:
            message = f"Canonical final bulk moisture requires a transient-drying case, got {profile!r}."
            raise ValueError(message)
        _require_group_members(handle, "final_status", {"values"})
        final_status = _hdf5_dataset(handle, "final_status/values")
        values = np.asarray(final_status, dtype=np.float64)
        if final_status.dtype != np.float64 or values.shape != (len(profiles.FINAL_STATUS_FIELDS),) or not np.isfinite(values).all():
            message = "Canonical final-status values are invalid."
            raise ValueError(message)
        _dataset_contract(
            final_status,
            names=profiles.FINAL_STATUS_FIELDS,
            units=profiles.FINAL_STATUS_UNITS,
            label="final_status",
        )
        return float(values[profiles.FINAL_STATUS_FIELDS.index("X_wb_bulk_final")])


def convert_exports_to_hdf5(
    config: GenerationConfig,
    case_payload: Mapping[str, Any],
    exports: Sequence[Any],
    *,
    work_directory: Path,
    runtime_directory: Path,
    runtime_seconds: float,
    scalar_handoff: scalar_handoff_contract.ScalarHandoffAdmission | None = None,
    solver_metrics: Mapping[str, Any] | None = None,
) -> CanonicalCase:
    """Validate all adapters and atomically create the sole canonical payload."""
    x_axis, y_axis, static_fields = _static_fields(config, exports)
    stationary_values = _stationary_fixed_values(
        case_payload,
        config.scientific_values["scientific_fixed_values"],
    )
    if config.profile.id == profiles.STEADY_FLOW_PROFILE:
        if scalar_handoff is not None:
            message = "Steady HDF5 publication cannot receive a transient scalar handoff."
            raise ValueError(message)
        scalar_values = stationary_values
    else:
        admitted = scalar_handoff_contract.admit_case_scalar_handoff(
            case_payload,
            work_directory,
        )
        if scalar_handoff is not None and scalar_handoff != admitted:
            message = "Runtime and publication scalar admissions disagree."
            raise ValueError(message)
        scalar_handoff = admitted
        scalar_values = np.asarray(admitted.values, dtype=np.float64)
    transient_time: np.ndarray | None = None
    transient_fields: np.ndarray | None = None
    exact_stop_time: float | None = None
    exact_stop_fields: np.ndarray | None = None
    post_horizon_time: float | None = None
    post_horizon_fields: np.ndarray | None = None
    schedule_values: np.ndarray | None = None
    global_values: np.ndarray | None = None
    final_status: np.ndarray | None = None
    raw_global_shape: tuple[int, int] | None = None
    raw_final_status_shape: tuple[int, int] | None = None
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
        scalar_names = profiles.scalar_input_fields(config.profile.id)
        f_surf = float(scalar_values[scalar_names.index("f_surf")])
        schedule_values = _schedule_values(
            case_payload,
            work_directory,
        )
        global_values = _ordered_values(config, exports, profiles.GLOBAL_EXPORT_ROLE, profiles.GLOBAL_FIELD_NAMES)
        if np.any(np.diff(global_values[:, 0]) <= 0):
            msg = "Global diagnostic time must be strictly increasing."
            raise ValueError(msg)
        final_status = _ordered_values(config, exports, profiles.FINAL_STATUS_EXPORT_ROLE, profiles.FINAL_STATUS_FIELDS)
        raw_global_shape = global_values.shape
        raw_final_status_shape = final_status.shape
        global_values, final_status = _admit_transient_output_horizon(
            config,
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
                transient_time,
                transient_fields,
                exact_stop_time,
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
        # After the structural checks above, so the QA reads a global series aligned with every stored state.
        transient_qa = _transient_qa(
            config,
            _combined_state_time(transient_time, exact_stop_time, exact_stop_fields),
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
    role_shapes = {
        profiles.STEADY_FLOW_EXPORT_ROLE: (
            int(x_axis.size * y_axis.size),
            len(_contract(config, profiles.STEADY_FLOW_EXPORT_ROLE)["columns"]),
        )
    }
    if config.profile.id == profiles.TRANSIENT_DRYING_PROFILE:
        if transient_time is None or global_values is None or final_status is None:
            message = "Transient conversion completed without source-shape evidence."
            raise RuntimeError(message)
        state_count = int(transient_time.size + (exact_stop_time is not None) + (post_horizon_time is not None))
        role_shapes.update(
            {
                profiles.TRANSIENT_RAW_EXPORT_ROLE: (
                    int(x_axis.size * y_axis.size),
                    state_count * len(_contract(config, profiles.TRANSIENT_RAW_EXPORT_ROLE)["columns"]),
                ),
                profiles.GLOBAL_EXPORT_ROLE: (
                    int(raw_global_shape[0] if raw_global_shape is not None else global_values.shape[0]),
                    int(raw_global_shape[1] if raw_global_shape is not None else global_values.shape[1]),
                ),
                profiles.FINAL_STATUS_EXPORT_ROLE: (
                    int(raw_final_status_shape[0] if raw_final_status_shape is not None else final_status.shape[0]),
                    int(raw_final_status_shape[1] if raw_final_status_shape is not None else final_status.shape[1]),
                ),
            }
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
            scalar_values=scalar_values,
            scalar_handoff=scalar_handoff,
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
        validate_case_hdf5(temporary, expected_profile=config.profile.id)
        temporary.replace(destination)
        validate_case_hdf5(destination, expected_profile=config.profile.id)
    finally:
        temporary.unlink(missing_ok=True)
    status_path = common.serialization.atomic_write_json(runtime_directory / "status.json", status)
    return CanonicalCase(
        path=destination,
        status_path=status_path,
        status=status,
        source_export_hashes=source_hashes,
    )
