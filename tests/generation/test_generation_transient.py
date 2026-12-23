"""Current transient time and post-horizon physical admission contracts.

Responsibilities:
  - Check regular/exact-stop time admission and one complete post-horizon exclusion; an exact stop that follows a
    skipped regular state is refused at conversion and in case.h5
  - Check that a case reached at its first crossing but above the limit again at an end before the horizon fails with
    transient_early_end, and that a final status and a stored series that end on different sides of the limit, or on
    one side beyond the Final-Status consistency tolerance, fail with transient_target_disagreement at the horizon and
    at an exact stop
  - Check that a final-status f_wet_dm_final outside [0, 1 + FRACTION_ROUNDOFF], or NaN, fails with
    transient_final_status_out_of_range before that check, and that both edges are published
  - Check that a negative stored water state fails the conversion with its recorded undershoot numbers
  - Check that a wide export's numeric state time matches its header time within the printed decimals or as its
    five-significant-digit rendering, and fails otherwise
  - Check that a state printed with the preceding state's header time converts as the next state when its numeric time
    increases and prints as that header
  - Check that a global export without M_v_in and M_v_out is refused by name, that negative m_dot_evap draws no sign
    warning, and that the advisory water balance closes with the cumulative masses over an irregular exact stop and
    flags each accumulator off zero by its own allowance and M_v_out below its running maximum

Design principles:
  - Raw globals and final status must agree before canonical terminal projection

This module does NOT:
  - Interpolate time axes or change solver stopping controls
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import h5py
import numpy as np
import pytest

from src import generation
from src.generation.contracts import generation_contracts_profiles as profiles

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("times", "fragment"),
    [
        (np.asarray([0.0, 1.0, 3.0]), "missing_expected_times_h"),
        (np.asarray([0.0, 1.0, 1.0]), "duplicate_times_h"),
        (np.asarray([0.0, np.nan, 1.0]), "nonfinite_time_count"),
        (np.asarray([0.0, 2.0, 1.0]), "nonmonotonic_pairs_h"),
        (np.asarray([0.0, 0.5, 1.0]), "unexpected_inside_horizon_times_h"),
    ],
)
def test_transient_time_classification_rejects_malformed_axes_with_bounded_evidence(
    times: np.ndarray,
    fragment: str,
) -> None:
    """Keep malformed raw transient axes closed with actionable bounded evidence."""
    contract = {"start": 0.0, "stop": 2.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0]}

    with pytest.raises(ValueError, match=fragment) as error:
        generation.publication.storage._classify_transient_times(times, contract)

    message = str(error.value)
    assert "expected_start_h" in message
    assert "expected_stop_h" in message
    assert "regular_state_count" in message
    assert "minimum_exported_time_h" in message
    assert "maximum_exported_time_h" in message


def test_transient_time_classification_preserves_regular_and_exact_stop_contracts() -> None:
    """Keep complete regular schedules and final in-horizon exact stops canonical."""
    contract = {"start": 0.0, "stop": 2.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0]}

    regular, positions, exact_position, post_position = generation.publication.storage._classify_transient_times(
        np.asarray([0.0, 1.0, 2.0]),
        contract,
    )
    np.testing.assert_array_equal(regular, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(positions, [0, 1, 2])
    assert exact_position is None
    assert post_position is None

    regular, positions, exact_position, post_position = generation.publication.storage._classify_transient_times(
        np.asarray([0.0, 1.0, 1.5]),
        contract,
    )
    np.testing.assert_array_equal(regular, [0.0, 1.0])
    np.testing.assert_array_equal(positions, [0, 1])
    assert exact_position == 2
    assert post_position is None


def test_transient_time_classification_excludes_only_one_final_complete_schedule_overshoot() -> None:
    """Admit one final post-horizon solver state only after the entire schedule exists."""
    contract = {"start": 0.0, "stop": 2.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0]}
    regular, positions, exact_position, post_position = generation.publication.storage._classify_transient_times(
        np.asarray([0.0, 1.0, 2.0, 2.25]),
        contract,
    )
    np.testing.assert_array_equal(regular, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(positions, [0, 1, 2])
    assert exact_position is None
    assert post_position == 3

    with pytest.raises(ValueError, match="post_horizon_times_h"):
        generation.publication.storage._classify_transient_times(
            np.asarray([0.0, 1.0, 2.25]),
            contract,
        )


def _exact_stop_case(path: Path, exact_time: float) -> Path:
    """Write the exact-stop group of a 1 x 2 case at one time, valid in every other respect."""
    with h5py.File(path, "w") as handle:
        group = handle.create_group("exact_stop")
        group.attrs["usage"] = "diagnostic_only_no_training_transition"
        group.create_dataset("time", data=np.asarray([exact_time])).attrs["unit"] = "h"
        states = np.ones((len(profiles.TRANSIENT_FIELD_NAMES), 1, 2), dtype=np.float32)
        fields = group.create_dataset("fields", data=states, chunks=(1, 1, 2), compression="gzip", compression_opts=4, shuffle=True)
        fields.attrs["field_names"] = json.dumps(list(profiles.TRANSIENT_FIELD_NAMES))
        fields.attrs["units"] = json.dumps(list(profiles.TRANSIENT_FIELD_UNITS))
    return path


def test_an_exact_stop_after_a_skipped_regular_state_is_refused_at_conversion_and_in_case_h5(tmp_path: Path) -> None:
    """An irregular last state is the exact stop only before the next configured tick: 3.5 h after 1 h skips 2 h and 3 h."""
    storage = generation.publication.storage
    contract = {"start": 0.0, "stop": 4.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0, 3.0, 4.0]}
    with pytest.raises(ValueError, match=re.escape('"missing_expected_times_h":[2.0,3.0]')):
        storage._classify_transient_times(np.asarray([0.0, 1.0, 3.5]), contract)
    regular, _positions, exact_position, _post_position = storage._classify_transient_times(np.asarray([0.0, 1.0, 1.5]), contract)
    assert (regular.tolist(), exact_position) == ([0.0, 1.0], 2)

    scientific = {
        "time": contract,
        "grid": {"ny": 1, "nx": 2},
        "storage": {"compression": "gzip", "compression_level": 4, "shuffle": True, "chunk_y": 8, "chunk_x": 8},
    }
    with h5py.File(_exact_stop_case(tmp_path / "admitted.h5", 1.5), "r") as handle:
        np.testing.assert_array_equal(storage._complete_hdf5_time(handle, np.asarray([0.0, 1.0]), scientific), [0.0, 1.0, 1.5])
    with h5py.File(_exact_stop_case(tmp_path / "skipped.h5", 3.5), "r") as handle, pytest.raises(ValueError, match="exact-stop diagnostic"):
        storage._complete_hdf5_time(handle, np.asarray([0.0, 1.0]), scientific)


def test_post_horizon_state_is_excluded_from_canonical_status_and_final_evidence() -> None:
    """Keep a post-horizon target crossing out of the admitted t-max outcome."""
    contract = {"start": 0.0, "stop": 2.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0]}
    config = cast("Any", SimpleNamespace(scientific_values={"time": contract, "scientific_fixed_values": {"f_wet_dm_max": 0.05}}))
    regular_time = np.asarray([0.0, 1.0, 2.0])
    regular_fields = np.asarray(
        [
            [[[300.0]], [[0.4]], [[10.0]], [[10.0]]],
            [[[301.0]], [[0.4]], [[9.0]], [[9.0]]],
            [[[302.0]], [[0.4]], [[8.0]], [[8.0]]],
        ]
    )
    static_fields = np.zeros((len(profiles.TRANSIENT_STATIC_FIELD_NAMES), 1, 1))
    static_fields[profiles.TRANSIENT_STATIC_FIELD_NAMES.index("rho_bu_dry"), 0, 0] = 100.0
    global_values = np.zeros((4, len(profiles.GLOBAL_FIELD_NAMES)))
    global_values[:, 0] = [0.0, 1.0, 2.0, 2.25]
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("X_wb_bulk")] = [0.2, 0.18, 0.16, 0.02]
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("f_wet_dm")] = [1.0, 0.8, 0.08, 0.01]
    post_horizon_fields = np.asarray([[[299.0]], [[0.3]], [[5.0]], [[5.0]]])
    raw_final_values = {
        "t_final": 2.25,
        "f_wet_dm_final": 0.01,
        "X_wb_bulk_final": 0.02,
        "X_wb_max_final": 5.0 / 105.0,
        "T_min_final": 299.0,
        "T_max_final": 299.0,
        "phi_min_final": 0.3,
        "phi_max_final": 0.3,
    }
    final_status = np.asarray([[raw_final_values[name] for name in profiles.FINAL_STATUS_FIELDS]])
    canonical_global, canonical_final = generation.publication.storage._admit_transient_output_horizon(
        config,
        regular_time,
        static_fields,
        regular_fields,
        None,
        None,
        2.25,
        post_horizon_fields,
        global_values,
        final_status,
        f_surf=0.4,
    )
    status = generation.publication.storage._status(
        config,
        transient_time=regular_time,
        exact_stop_time=None,
        post_horizon_time=2.25,
        final_status=canonical_final,
        global_values=canonical_global,
        runtime_seconds=1.0,
        diagnostics=[],
        case_qa={},
    )

    np.testing.assert_array_equal(canonical_global[:, 0], [0.0, 1.0, 2.0])
    assert canonical_final[0, profiles.FINAL_STATUS_FIELDS.index("t_final")] == 2.0
    assert status["hit_t_max"] is True
    assert status["target_reached"] is False
    assert status["t_stop_exact"] == 2.0
    assert status["has_exact_stop_state"] is False
    assert status["post_horizon_export_state_ignored"] is True
    assert status["ignored_post_horizon_state_time"] == 2.25


def test_a_rewet_case_that_ends_before_the_horizon_above_the_limit_fails_with_transient_early_end() -> None:
    """A case reached at its first crossing (1 h) may end early only at or below the limit; wet again at 2 h, only the horizon ends it."""
    contract = {"start": 0.0, "stop": 4.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0, 3.0, 4.0]}
    config = cast("Any", SimpleNamespace(scientific_values={"time": contract, "scientific_fixed_values": {"f_wet_dm_max": 0.05}}))
    global_values = np.zeros((3, len(profiles.GLOBAL_FIELD_NAMES)))
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("t")] = [0.0, 1.0, 2.0]
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("f_wet_dm")] = [1.0, 0.04, 0.08]
    final_status = np.zeros((1, len(profiles.FINAL_STATUS_FIELDS)))
    final_status[0, [profiles.FINAL_STATUS_FIELDS.index(name) for name in ("t_final", "f_wet_dm_final")]] = [2.0, 0.08]
    storage = generation.publication.storage
    with pytest.raises(storage.TransientEarlyEndError, match="transient_early_end") as refusal:
        storage._status(
            config,
            transient_time=np.asarray([0.0, 1.0, 2.0]),
            exact_stop_time=None,
            post_horizon_time=None,
            final_status=final_status,
            global_values=global_values,
            runtime_seconds=1.0,
            diagnostics=[],
            case_qa={},
        )
    assert refusal.value.evidence == {"t_final_h": 2.0, "horizon_h": 4.0}


@pytest.mark.parametrize(
    ("exact_stop_time", "series_last", "final"),
    [(None, 0.050000001, 0.05), (1.5, 0.050000001, 0.05), (1.5, 0.05, 0.050000001), (None, 0.08, 0.09)],
    ids=[
        "unreached_at_the_horizon",
        "unreached_at_an_exact_stop",
        "reached_at_an_exact_stop_with_the_final_status_above",
        "same_side_beyond_the_final_status_tolerance",
    ],
)
def test_a_case_whose_final_status_disagrees_with_its_series_fails_with_transient_target_disagreement(
    exact_stop_time: float | None, series_last: float, final: float
) -> None:
    """
    The stored series and the final status end on different sides of f_wet_dm_max = 0.05, or differ beyond the Final-Status tolerance.

    Either is refused at either end; 0.08 and 0.09 lie on the same side, but the Dataset completion admission refuses them.
    """
    contract = {"start": 0.0, "stop": 2.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0]}
    config = cast("Any", SimpleNamespace(scientific_values={"time": contract, "scientific_fixed_values": {"f_wet_dm_max": 0.05}}))
    end = 2.0 if exact_stop_time is None else exact_stop_time
    global_values = np.zeros((3, len(profiles.GLOBAL_FIELD_NAMES)))
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("t")] = [0.0, 1.0, end]
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("f_wet_dm")] = [1.0, 0.08, series_last]
    final_status = np.zeros((1, len(profiles.FINAL_STATUS_FIELDS)))
    final_status[0, [profiles.FINAL_STATUS_FIELDS.index(name) for name in ("t_final", "f_wet_dm_final")]] = [end, final]
    storage = generation.publication.storage
    with pytest.raises(storage.TransientTargetDisagreementError, match="transient_target_disagreement") as refusal:
        storage._status(
            config,
            transient_time=np.asarray([0.0, 1.0] if exact_stop_time is not None else [0.0, 1.0, 2.0]),
            exact_stop_time=exact_stop_time,
            post_horizon_time=None,
            final_status=final_status,
            global_values=global_values,
            runtime_seconds=1.0,
            diagnostics=[],
            case_qa={},
        )
    assert refusal.value.evidence == {"f_wet_dm_series_last": series_last, "f_wet_dm_final": final, "f_wet_dm_max": 0.05}


def _status_at_the_horizon(series_last: float, final: float) -> dict[str, Any]:
    """Return the status of a case at its 2 h horizon whose f_wet_dm series ends at series_last and whose final status reports final."""
    contract = {"start": 0.0, "stop": 2.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0]}
    config = cast("Any", SimpleNamespace(scientific_values={"time": contract, "scientific_fixed_values": {"f_wet_dm_max": 0.05}}))
    global_values = np.zeros((3, len(profiles.GLOBAL_FIELD_NAMES)))
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("t")] = [0.0, 1.0, 2.0]
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("f_wet_dm")] = [1.0, 0.08, series_last]
    final_status = np.zeros((1, len(profiles.FINAL_STATUS_FIELDS)))
    final_status[0, [profiles.FINAL_STATUS_FIELDS.index(name) for name in ("t_final", "f_wet_dm_final")]] = [2.0, final]
    return generation.publication.storage._status(
        config,
        transient_time=np.asarray([0.0, 1.0, 2.0]),
        exact_stop_time=None,
        post_horizon_time=None,
        final_status=final_status,
        global_values=global_values,
        runtime_seconds=1.0,
        diagnostics=[],
        case_qa={},
    )


@pytest.mark.parametrize("final", [0.0, 1.0 + generation.publication.storage.FRACTION_ROUNDOFF], ids=["zero", "one_plus_roundoff"])
def test_a_final_wet_fraction_at_an_edge_of_its_physical_range_is_published(final: float) -> None:
    """0 and 1 + FRACTION_ROUNDOFF, each also the stored series' last value, are the edges the Dataset completion admission accepts."""
    assert _status_at_the_horizon(final, final)["f_wet_dm_final"] == final


@pytest.mark.parametrize(
    ("series_last", "final", "recorded"),
    [
        (-1e-12, -1e-12, -1e-12),
        (0.08, 1.0 + 4 * generation.publication.storage.FRACTION_ROUNDOFF, 1.0 + 4 * generation.publication.storage.FRACTION_ROUNDOFF),
    ],
    ids=["negative_matching_its_series", "above_one_beyond_roundoff"],
)
def test_a_final_wet_fraction_outside_its_physical_range_fails_with_transient_final_status_out_of_range(
    series_last: float, final: float, recorded: float
) -> None:
    """
    A final f_wet_dm the Dataset completion or timing admission refuses fails before the disagreement check, never clipped.

    -1e-12 agrees with its series and lies on its side of the limit, so only this range check refuses it; a non-finite
    export value never reaches the check, the export reader refuses it as an invalid export.
    """
    storage = generation.publication.storage
    with pytest.raises(storage.TransientFinalStatusOutOfRangeError, match="transient_final_status_out_of_range") as refusal:
        _status_at_the_horizon(series_last, final)
    assert refusal.value.evidence == {"f_wet_dm_final": recorded, "lower_bound": 0.0, "upper_bound": 1.0 + storage.FRACTION_ROUNDOFF}


def test_post_horizon_state_requires_raw_global_field_and_final_status_consistency() -> None:
    """Reject a discarded state whose raw Final Status conflicts with raw evidence."""
    contract = {"start": 0.0, "stop": 2.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0]}
    config = cast("Any", SimpleNamespace(scientific_values={"time": contract}))
    regular_time = np.asarray([0.0, 1.0, 2.0])
    regular_fields = np.ones((3, len(profiles.TRANSIENT_FIELD_NAMES), 1, 1))
    post_horizon_fields = np.ones((len(profiles.TRANSIENT_FIELD_NAMES), 1, 1))
    static_fields = np.ones((len(profiles.TRANSIENT_STATIC_FIELD_NAMES), 1, 1))
    global_values = np.zeros((4, len(profiles.GLOBAL_FIELD_NAMES)))
    global_values[:, 0] = [0.0, 1.0, 2.0, 2.25]
    raw_final_values = {
        "t_final": 2.25,
        "f_wet_dm_final": 999.0,
        "X_wb_bulk_final": 0.0,
        "X_wb_max_final": 0.5,
        "T_min_final": 1.0,
        "T_max_final": 1.0,
        "phi_min_final": 1.0,
        "phi_max_final": 1.0,
    }
    final_status = np.asarray([[raw_final_values[name] for name in profiles.FINAL_STATUS_FIELDS]])

    with pytest.raises(ValueError, match="raw_final_status_conflicts_with_raw_post_horizon_state:f_wet_dm_final"):
        generation.publication.storage._admit_transient_output_horizon(
            config,
            regular_time,
            static_fields,
            regular_fields,
            None,
            None,
            2.25,
            post_horizon_fields,
            global_values,
            final_status,
            f_surf=0.4,
        )


@pytest.mark.parametrize(
    ("last_header", "stop_time", "converts"),
    [
        ("27", 26.999911117221053, True),
        ("26.9999", 26.999911117221053, True),
        ("27", 26.9, False),
        ("27.0004", 27.0, False),
        ("26.9995", 26.9993, False),  # before the 27 h tick, so only its header time refuses it
    ],
    ids=["five_digit_rendering", "printed_decimals", "gross_disagreement", "regular_state_under_finer_header", "stop_under_finer_header"],
)
def test_wide_conversion_admits_header_time_by_printed_decimals_or_five_digit_rendering(
    tmp_path: Path, last_header: str, stop_time: float, converts: bool
) -> None:
    """The case_0016 stop at 26.999911 h under t=27 and a header within its printed decimals convert unchanged; any other numeric time fails."""
    units = {"t": "h", "x": "m", "y": "m", "T": "K", "phi": "1", "w_surf": "kg/m^3", "w_int": "kg/m^3"}
    header = [f"{logical} ({unit}) @ t={state_time}" for state_time in ("0", "9", "18", last_header) for logical, unit in units.items()]
    rows = [[value for state_time in (0.0, 9.0, 18.0, stop_time) for value in (state_time, x, 0.0, 300.0, 0.5, 10.0, 5.0)] for x in (0.0, 1.0)]
    path = tmp_path / "transient.csv"
    path.write_text(
        "% Model;model.mph\n% Dimension;2\n% Nodes;2\n% Expressions;28\n% "
        + ";".join(header)
        + "\n"
        + "".join(";".join(repr(value) for value in row) + "\n" for row in rows),
        encoding="utf-8",
    )
    contract = {"role": profiles.TRANSIENT_RAW_EXPORT_ROLE, "delimiter": ";", "columns": {name: name for name in units}, "units": units}
    time_contract = {"start": 0.0, "stop": 36.0, "interval": 9.0, "regular_times": [0.0, 9.0, 18.0, 27.0, 36.0]}
    config = cast("Any", SimpleNamespace(scientific_values={"output_contract": {"exports": [contract]}, "time": time_contract}))
    exports = [SimpleNamespace(role=profiles.TRANSIENT_RAW_EXPORT_ROLE, source_path=path)]

    def convert() -> tuple[Any, ...]:
        return generation.publication.storage._transient_fields(config, exports, x_axis=np.asarray([0.0, 1.0]), y_axis=np.asarray([0.0]))

    if not converts:
        with pytest.raises(ValueError, match=rf"{re.escape(last_header)}.*{re.escape(repr(stop_time))}"):
            convert()
        return
    regular_times, _regular_fields, exact_stop_time, exact_stop_fields, _post_time, _post_fields = convert()
    np.testing.assert_array_equal(regular_times, [0.0, 9.0, 18.0])
    assert exact_stop_time == stop_time
    assert exact_stop_fields is not None
    np.testing.assert_array_equal(exact_stop_fields[profiles.TRANSIENT_FIELD_NAMES.index("w_surf")], [[10.0, 10.0]])


_WIDE_UNITS = {"t": "h", "x": "m", "y": "m", "T": "K", "phi": "1", "w_surf": "kg/m^3", "w_int": "kg/m^3"}
_WIDE_TIME_CONTRACT = {"start": 0.0, "stop": 36.0, "interval": 9.0, "regular_times": [0.0, 9.0, 18.0, 27.0, 36.0]}
_WIDE_FIELD_BASES = {"T": 300.0, "phi": 0.5, "w_surf": 10.0, "w_int": 5.0}


def _state_field(logical: str, state: int) -> float:
    """Return a field value that differs per state, so a field taken from the other state with the same header would show."""
    return _WIDE_FIELD_BASES[logical] + 0.01 * state


def _convert_repeated_header_export(tmp_path: Path, node_times: tuple[tuple[float, ...], ...], *, state_major: bool) -> tuple[Any, ...]:
    """
    Convert a 1 x 2 native wide export whose last state prints with the preceding state's header time.

    ``node_times`` holds each grid node's numeric state times; every field takes its per-state value from ``_state_field``.
    """
    printed = (*node_times[0][:-1], node_times[0][-2])
    pairs = [(state, logical) for state in range(len(printed)) for logical in _WIDE_UNITS]
    if not state_major:
        pairs.sort(key=lambda pair: (list(_WIDE_UNITS).index(pair[1]), pair[0]))
    header = [f"{logical} ({_WIDE_UNITS[logical]}) @ t={printed[state]:.5g}" for state, logical in pairs]
    assert header.count(f"T (K) @ t={printed[-1]:.5g}") >= 2
    rows = [
        [{"t": times[state], "x": x, "y": 0.0}[logical] if logical in {"t", "x", "y"} else _state_field(logical, state) for state, logical in pairs]
        for x, times in zip((0.0, 1.0), node_times, strict=True)
    ]
    path = tmp_path / "transient.csv"
    path.write_text(
        f"% Model;model.mph\n% Dimension;2\n% Nodes;2\n% Expressions;{len(header)}\n% "
        + ";".join(header)
        + "\n"
        + "".join(";".join(repr(value) for value in row) + "\n" for row in rows),
        encoding="utf-8",
    )
    contract = {"role": profiles.TRANSIENT_RAW_EXPORT_ROLE, "delimiter": ";", "columns": {name: name for name in _WIDE_UNITS}, "units": _WIDE_UNITS}
    config = cast("Any", SimpleNamespace(scientific_values={"output_contract": {"exports": [contract]}, "time": _WIDE_TIME_CONTRACT}))
    exports = [SimpleNamespace(role=profiles.TRANSIENT_RAW_EXPORT_ROLE, source_path=path)]
    return generation.publication.storage._transient_fields(config, exports, x_axis=np.asarray([0.0, 1.0]), y_axis=np.asarray([0.0]))


@pytest.mark.parametrize("state_major", [True, False], ids=["state_major", "source_major"])
@pytest.mark.parametrize(
    ("numeric_times", "error"),
    [
        ((0.0, 9.0, 18.0, 27.0, 27.0003), None),
        ((0.0, 9.0, 18.0, 27.0, 36.0, 36.00004), None),
        ((0.0, 9.0, 18.0, 27.0003, 27.0), "nonmonotonic_pairs_h"),
        ((0.0, 9.0, 18.0, 27.0, 27.01), "disagrees with header-owned time 27"),
        ((0.0, 9.0, 18.0, 27.0, 27.0002, 27.0004), "unexpected_inside_horizon_times_h"),
    ],
    ids=["exact_stop", "post_horizon", "numeric_times_not_increasing", "numeric_time_not_printed_as_header", "two_irregular_states"],
)
def test_wide_conversion_takes_a_repeated_header_time_as_the_next_state_by_its_numeric_time(
    tmp_path: Path, numeric_times: tuple[float, ...], error: str | None, state_major: bool
) -> None:
    """A state printed with the preceding state's header time converts as the next state; its numeric time must increase and print as that header."""

    def convert() -> tuple[Any, ...]:
        return _convert_repeated_header_export(tmp_path, (numeric_times, numeric_times), state_major=state_major)

    if error is not None:
        with pytest.raises(ValueError, match=error):
            convert()
        return
    regular_times, regular_fields, exact_stop_time, exact_stop_fields, post_time, post_fields = convert()
    regular_count = len(numeric_times) - 1
    last_state = exact_stop_fields if regular_count == 4 else post_fields
    assert last_state is not None
    np.testing.assert_array_equal(regular_times, numeric_times[:-1])
    for field, logical in enumerate(profiles.TRANSIENT_FIELD_NAMES):
        np.testing.assert_array_equal(regular_fields[:, field], [[[_state_field(logical, state)] * 2] for state in range(regular_count)])
        np.testing.assert_array_equal(last_state[field], [[_state_field(logical, regular_count)] * 2])
    assert (exact_stop_time, post_time) == ((numeric_times[-1], None) if regular_count == 4 else (None, numeric_times[-1]))


def test_wide_conversion_refuses_numeric_times_that_reverse_at_a_later_grid_node(tmp_path: Path) -> None:
    """Every node's state times must increase: within the spatial tolerance two states closer than twice it could swap at a later node."""
    tolerance = float(generation.publication.storage.time_classification_tolerance(_WIDE_TIME_CONTRACT))
    first_node = (0.0, 9.0, 18.0, 27.0, 27.0 + 1.5 * tolerance)
    second_node = (0.0, 9.0, 18.0, 27.0 + 0.9 * tolerance, 27.0 + 0.6 * tolerance)

    with pytest.raises(ValueError, match="strictly increase across states on every grid node"):
        _convert_repeated_header_export(tmp_path, (first_node, second_node), state_major=True)


def _water_states(w_surf: list[list[float]], w_int: list[list[float]]) -> np.ndarray:
    """Return stored transient states on a 1 x 2 grid with the given water values per state and constant T and phi."""
    states = np.empty((len(w_surf), len(profiles.TRANSIENT_FIELD_NAMES), 1, 2))
    states[:, profiles.TRANSIENT_FIELD_NAMES.index("T")] = 300.0
    states[:, profiles.TRANSIENT_FIELD_NAMES.index("phi")] = 0.5
    states[:, profiles.TRANSIENT_FIELD_NAMES.index("w_surf"), 0] = w_surf
    states[:, profiles.TRANSIENT_FIELD_NAMES.index("w_int"), 0] = w_int
    return states


_INTERMEDIATE_NEGATIVE = (
    np.asarray([0.0, 1.0, 2.0, 3.0]),
    _water_states([[10.0, 10.0], [-0.5, 2.0], [-0.75, -0.1], [1.0, 1.0]], [[10.0, 10.0], [3.0, -0.25], [1.0, 1.0], [0.5, 1.0]]),
    None,
    None,
    None,
    None,
)
_FINAL_NEGATIVE = (
    np.asarray([0.0, 1.0]),
    _water_states([[10.0, 10.0], [5.0, 5.0]], [[10.0, 10.0], [5.0, 5.0]]),
    1.5,
    _water_states([[0.2, 0.3]], [[-0.01, 0.4]])[0],
    None,
    None,
)
_POST_HORIZON_NEGATIVE = (
    np.asarray([0.0, 1.0, 2.0]),
    _water_states([[10.0, 10.0], [5.0, 5.0], [1.0, 1.0]], [[10.0, 10.0], [5.0, 5.0], [1.0, 1.0]]),
    None,
    None,
    2.25,
    _water_states([[0.1, 0.3]], [[-0.3, 0.4]])[0],
)
_NON_NEGATIVE = (
    np.asarray([0.0, 1.0]),
    _water_states([[10.0, 10.0], [0.0, 5.0]], [[10.0, 10.0], [5.0, 0.0]]),
    None,
    None,
    2.25,
    _water_states([[0.0, 1.0]], [[1.0, 0.0]])[0],
)


@pytest.mark.parametrize(
    ("transient", "expected"),
    [
        (
            _INTERMEDIATE_NEGATIVE,
            {
                "stored_state_count": 4,
                "first_negative_time_h": 1.0,
                "last_negative_time_h": 2.0,
                "minimum_time_h": 2.0,
                "post_horizon_state_checked": False,
                "w_surf": {"unit": "kg/m^3", "minimum": -0.75, "negative_value_count": 3, "negative_state_count": 2},
                "w_int": {"unit": "kg/m^3", "minimum": -0.25, "negative_value_count": 1, "negative_state_count": 1},
            },
        ),
        (
            _FINAL_NEGATIVE,
            {
                "stored_state_count": 3,
                "first_negative_time_h": 1.5,
                "last_negative_time_h": 1.5,
                "minimum_time_h": 1.5,
                "post_horizon_state_checked": False,
                "w_surf": {"unit": "kg/m^3", "minimum": 0.2, "negative_value_count": 0, "negative_state_count": 0},
                "w_int": {"unit": "kg/m^3", "minimum": -0.01, "negative_value_count": 1, "negative_state_count": 1},
            },
        ),
        (
            _POST_HORIZON_NEGATIVE,
            {
                "stored_state_count": 3,
                "first_negative_time_h": 2.25,
                "last_negative_time_h": 2.25,
                "minimum_time_h": 2.25,
                "post_horizon_state_checked": True,
                "w_surf": {"unit": "kg/m^3", "minimum": 0.1, "negative_value_count": 0, "negative_state_count": 0},
                "w_int": {"unit": "kg/m^3", "minimum": -0.3, "negative_value_count": 1, "negative_state_count": 1},
            },
        ),
        (_NON_NEGATIVE, None),
    ],
    ids=["intermediate_state", "exact_stop_state", "post_horizon_state", "non_negative"],
)
def test_conversion_rejects_any_negative_stored_water_state_with_its_numbers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, transient: tuple[Any, ...], expected: dict[str, Any] | None
) -> None:
    """A negative w_surf or w_int value in any stored or post-horizon state fails the conversion unclipped; non-negative states pass on."""
    storage = generation.publication.storage
    profile = SimpleNamespace(id=profiles.TRANSIENT_DRYING_PROFILE)
    config = cast("Any", SimpleNamespace(profile=profile, scientific_values={"scientific_fixed_values": {}}))
    scalar_values = np.full(len(profiles.scalar_input_fields(profiles.TRANSIENT_DRYING_PROFILE)), 0.4)
    axes = (np.asarray([0.0, 1.0]), np.asarray([0.0]))
    fields = [array for array in transient if isinstance(array, np.ndarray) and array.ndim > 1]
    stored = [array.copy() for array in fields]

    def passed(*_args: Any, **_kwargs: Any) -> Any:
        message = "non-negative states reached the schedule adapter"
        raise RuntimeError(message)

    monkeypatch.setattr(storage, "_static_fields", lambda *_args: (*axes, np.ones((1, 1, 2))))
    monkeypatch.setattr(storage, "_stationary_fixed_values", lambda *_args: np.zeros(0))
    monkeypatch.setattr(storage.scalar_handoff_contract, "admit_case_scalar_handoff", lambda *_args: SimpleNamespace(values=scalar_values))
    monkeypatch.setattr(storage, "_transient_fields", lambda *_args, **_kwargs: transient)
    monkeypatch.setattr(storage, "_schedule_values", passed)

    def convert() -> None:
        storage.convert_exports_to_hdf5(config, {}, (), work_directory=tmp_path, runtime_directory=tmp_path, runtime_seconds=1.0)

    if expected is None:
        with pytest.raises(RuntimeError, match="reached the schedule adapter"):
            convert()
        return
    with pytest.raises(storage.NegativeWaterStateError) as error:
        convert()
    assert (error.value.reason_code, error.value.evidence) == ("negative_water_state", expected)
    assert str(expected["w_int"]["minimum"]) in str(error.value)
    assert (f"{expected['stored_state_count']} stored states and the post-horizon state at t=2.25 h" in str(error.value)) is expected[
        "post_horizon_state_checked"
    ]
    for array, original in zip(fields, stored, strict=True):
        np.testing.assert_array_equal(array, original)  # never clipped


def test_global_export_without_the_cumulative_vapour_masses_is_refused_by_name(tmp_path: Path) -> None:
    """An 11-column global export of the one-way template lacks M_v_in and M_v_out and fails conversion naming both."""
    units: dict[str, str] = dict(zip(profiles.GLOBAL_FIELD_NAMES, profiles.GLOBAL_FIELD_UNITS, strict=True))
    old = [name for name in profiles.GLOBAL_FIELD_NAMES if name not in {"M_v_in", "M_v_out"}]
    path = tmp_path / "global_timeseries.csv"
    path.write_text(
        f"% Model,model.mph\n% Expressions,{len(old)}\n% "
        + ",".join(f"{name} ({units[name]})" for name in old)
        + "\n"
        + "".join(",".join(repr(time + index) for index in range(len(old))) + "\n" for time in (0.0, 1.0)),
        encoding="utf-8",
    )
    contract = {"role": profiles.GLOBAL_EXPORT_ROLE, "delimiter": ",", "columns": {name: name for name in units}, "units": units}
    with pytest.raises(ValueError, match=r"missing explicitly configured headers \['M_v_in', 'M_v_out'\]"):
        generation.publication.storage._mapped_table([path], contract)


# Series overrides and whether they draw the advisory. The probe offsets are about 4.5e-5 of each accumulator's own
# final mass, as COMSOL's consistent initialization leaves at t=0. The inlet offset of 5e-5 kg lies within 1e-4 of
# the larger outlet mass but beyond 1e-4 of the inlet's own 0.01 kg. The outlet falls twice by 6e-4 kg, each step
# within its 9.2e-4 kg allowance, together 1.2e-3 kg below its running maximum.
_BALANCE_VARIANTS = {
    "closes": ({}, False),
    "probe_offset": ({"M_v_in": [4e-4, 3.6004, 7.2004, 8.6404], "M_v_out": [4e-4, 4.0004, 7.6004, 9.2004]}, False),
    "closure": ({"m_w_gr": [10.0, 9.6, 9.6, 9.43]}, False),
    "inlet_offset": ({"M_v_in": [5e-5, 0.0034, 0.0067, 0.01], "M_v_out": [0.0, 0.2, 0.4, 0.56995]}, True),
    "decreasing_outflow": ({"M_v_out": [0.0, 9.2012, 9.2006, 9.2]}, True),
}


@pytest.mark.parametrize("variant", list(_BALANCE_VARIANTS))
def test_water_balance_uses_cumulative_masses_and_stays_advisory(variant: str) -> None:
    """
    Close the stored-run water balance with M_v_in and M_v_out over regular rows and an irregular exact stop.

    The cumulative masses remove 0.56 kg net while the sampled boundary rates would remove 0.864 kg, so only the
    cumulative closure is exact. An accumulator whose start leaves zero by more than 1e-4 of its own largest value, or
    M_v_out below its running maximum by more than that, each give the one advisory record; a closure gap of any size
    is QA only, a probe-sized start offset gives none, and a negative m_dot_evap (rewetting) never gives a sign warning.
    """
    overrides, advisory = _BALANCE_VARIANTS[variant]
    series = {
        "t": [0.0, 1.0, 2.0, 2.4],
        "m_w_gr": [10.0, 9.6, 9.6, 9.44],
        "m_v_gas": [1.0, 1.0, 1.0, 1.0],
        "m_dot_evap": [1e-4, -2e-5, 3e-5, 1e-5],
        "m_dot_v_in": [1e-3] * 4,
        "m_dot_v_out": [1.1e-3] * 4,
        "M_v_in": [0.0, 3.6, 7.2, 8.64],
        "M_v_out": [0.0, 4.0, 7.6, 9.2],
        **overrides,
    }
    global_values = np.zeros((4, len(profiles.GLOBAL_FIELD_NAMES)))
    for name, values in series.items():
        global_values[:, profiles.GLOBAL_FIELD_NAMES.index(name)] = values
    static_fields = np.zeros((len(profiles.TRANSIENT_STATIC_FIELD_NAMES), 1, 1))
    static_fields[profiles.TRANSIENT_STATIC_FIELD_NAMES.index("rho_bu_dry")] = 100.0
    static_fields[profiles.TRANSIENT_STATIC_FIELD_NAMES.index("X_0_db_field")] = 0.1
    states = np.full((4, len(profiles.TRANSIENT_FIELD_NAMES), 1, 1), 10.0)
    final_status = np.zeros((1, len(profiles.FINAL_STATUS_FIELDS)))
    final_status[0, profiles.FINAL_STATUS_FIELDS.index("t_final")] = 2.4
    contract = {"start": 0.0, "stop": 3.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0, 3.0]}
    config = cast(
        "Any",
        SimpleNamespace(
            scientific_values={
                "time": contract,
                "validation": {"transient_initial_state": {"rtol": 1e-6, "atol": 1e-9}},
                "scientific_fixed_values": {"f_wet_dm_max": 0.05},
            }
        ),
    )
    storage = generation.publication.storage
    records = storage._transient_output_diagnostics(
        config, static_fields, np.asarray([0.0, 1.0, 2.0]), states[:3], 2.4, states[3], global_values, final_status, f_surf=0.4
    )
    codes = [record["code"] for record in records]
    assert "physical_range_unexpected" not in codes
    assert codes.count("water_balance_tolerance_exceeded") == advisory
    status = storage._status(
        config,
        transient_time=np.asarray([0.0, 1.0, 2.0]),
        exact_stop_time=2.4,
        post_horizon_time=None,
        final_status=final_status,
        global_values=global_values,
        runtime_seconds=1.0,
        diagnostics=records,
        case_qa={},
    )
    balance = status["water_balance_qa"]
    assert balance["net_vapour_removed_kg"] == pytest.approx(0.56)
    if variant == "closes":
        assert balance["closure_kg"] == pytest.approx(0.0, abs=1e-12)
    if variant == "closure":
        assert balance["closure_kg"] == pytest.approx(-0.01)
        assert balance["relative_closure"] == pytest.approx(-0.01 / 0.56)


def test_water_balance_without_net_removal_records_only_the_absolute_closure() -> None:
    """A run that takes up more vapour than it releases has no relative closure and no advisory from the closure alone."""
    global_values = np.zeros((2, len(profiles.GLOBAL_FIELD_NAMES)))
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("M_v_in")] = [0.0, 2.0]
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("M_v_out")] = [0.0, 1.0]
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("m_w_gr")] = [5.0, 5.5]
    storage = generation.publication.storage
    assert storage._water_balance(global_values) == {
        "closure_kg": pytest.approx(-0.5),
        "net_vapour_removed_kg": -1.0,
        "relative_closure": None,
        "water_lost_kg": -0.5,
    }
    assert storage._water_balance_diagnostics(global_values) == []
