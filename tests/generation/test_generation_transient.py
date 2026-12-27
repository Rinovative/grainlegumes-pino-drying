"""Current transient time and post-horizon physical admission contracts.

Responsibilities:
  - Check regular/exact-stop time admission and one complete post-horizon exclusion; an exact stop that follows a
    skipped regular state is refused at conversion
  - Check that a case reached at its first crossing but above the limit again at an end before the horizon fails with
    transient_early_end, and that a final status and a stored series that end on different sides of the limit, or on
    one side beyond the Final-Status consistency tolerance, fail with transient_target_disagreement
  - Check that a final-status f_wet_dm_final outside [0, 1 + FRACTION_ROUNDOFF] fails with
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

import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from src import generation
from src.generation.contracts import generation_contracts_profiles as profiles

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

storage = generation.publication.storage
_LIMIT = 0.05


def _clock(stop: float, interval: float = 1.0) -> dict[str, Any]:
    regular_times = [interval * index for index in range(round(stop / interval) + 1)]
    return {"start": 0.0, "stop": stop, "interval": interval, "regular_times": regular_times}


def _table(names: tuple[str, ...], columns: Mapping[str, Any]) -> np.ndarray:
    """Return rows over ``names`` with the given columns and zeros elsewhere."""
    table = np.zeros((len(next(iter(columns.values()))), len(names)))
    for name, values in columns.items():
        table[:, names.index(name)] = values
    return table


def _final(**values: float) -> np.ndarray:
    return _table(profiles.FINAL_STATUS_FIELDS, {name: [value] for name, value in values.items()})


@pytest.mark.parametrize(
    ("times", "fragment"),
    [
        ([0.0, 1.0, 3.0], '"missing_expected_times_h":[2.0]'),
        ([0.0, 1.5], '"missing_expected_times_h":[1.0]'),  # an irregular last state is the exact stop only before the next configured tick
        ([0.0, 1.0, np.nextafter(1.0, 2.0)], "duplicate_times_h"),
        ([0.0, np.nan, 1.0], "nonfinite_time_count"),
        ([0.0, 2.0, 1.0], "nonmonotonic_pairs_h"),
        ([0.0, 0.5, 1.0], "unexpected_inside_horizon_times_h"),
        ([0.0, 1.0, 1.2, 1.4], "unexpected_inside_horizon_times_h"),
        ([0.0, 1.0, 2.25], "post_horizon_times_h"),
    ],
)
def test_transient_time_classification_names_what_a_malformed_axis_violates(times: list[float], fragment: str) -> None:
    """A malformed raw transient axis is refused with the deviating times by kind."""
    with pytest.raises(ValueError, match=re.escape(fragment)):
        storage._classify_transient_times(np.asarray(times), _clock(2.0))


@pytest.mark.parametrize(
    ("times", "regular_count", "exact_position", "post_position"),
    [([0.0, 1.0, 2.0], 3, None, None), ([0.0, 1.0, 1.5], 2, 2, None), ([0.0, 1.0, 2.0, 2.25], 3, None, 3)],
    ids=["complete", "exact-stop", "post-horizon"],
)
def test_transient_time_classification_admits_one_irregular_last_state(
    times: list[float], regular_count: int, exact_position: int | None, post_position: int | None
) -> None:
    """Keep the regular schedule beside one final exact stop, or beside one solver state after the complete schedule."""
    regular, positions, exact, post = storage._classify_transient_times(np.asarray(times), _clock(2.0))
    assert (regular.tolist(), positions.tolist()) == (times[:regular_count], list(range(regular_count)))
    assert (exact, post) == (exact_position, post_position)


def _status(global_values: np.ndarray, final_status: np.ndarray, *, stop: float = 2.0, diagnostics: Any = (), **ends: float) -> dict[str, Any]:
    """Return the status of a case whose series ends at an ``exact_stop_time`` or before a ``post_horizon_time``, else on a regular time."""
    times = global_values[:, profiles.GLOBAL_FIELD_NAMES.index("t")]
    config = cast("Any", SimpleNamespace(scientific_values={"time": _clock(stop), "scientific_fixed_values": {"f_wet_dm_max": _LIMIT}}))
    return storage._status(
        config,
        transient_time=times[:-1] if "exact_stop_time" in ends else times,
        exact_stop_time=ends.get("exact_stop_time"),
        post_horizon_time=ends.get("post_horizon_time"),
        final_status=final_status,
        global_values=global_values,
        runtime_seconds=1.0,
        diagnostics=list(diagnostics),
        case_qa={},
    )


def _status_of(series: list[float], final: float, *, end: float = 2.0, stop: float = 2.0, **ends: float) -> dict[str, Any]:
    """Return the status of a case with states at 0 h, 1 h and ``end`` of the given f_wet_dm series and final value."""
    return _status(
        _table(profiles.GLOBAL_FIELD_NAMES, {"t": [0.0, 1.0, end], "f_wet_dm": series}),
        _final(t_final=end, f_wet_dm_final=final),
        stop=stop,
        **ends,
    )


def test_post_horizon_state_is_excluded_from_canonical_status_and_final_evidence() -> None:
    """Keep a post-horizon target crossing out of the admitted t-max outcome; its raw final status must still match the raw state."""
    regular_time = np.asarray([0.0, 1.0, 2.0])
    regular_fields = np.asarray([[[[temperature]], [[0.4]], [[w]], [[w]]] for temperature, w in ((300.0, 10.0), (301.0, 9.0), (302.0, 8.0))])
    static_fields = np.zeros((len(profiles.TRANSIENT_STATIC_FIELD_NAMES), 1, 1))
    static_fields[profiles.TRANSIENT_STATIC_FIELD_NAMES.index("rho_bu_dry")] = 100.0
    global_values = _table(
        profiles.GLOBAL_FIELD_NAMES, {"t": [0.0, 1.0, 2.0, 2.25], "X_wb_bulk": [0.2, 0.18, 0.16, 0.02], "f_wet_dm": [1.0, 0.8, 0.08, 0.01]}
    )
    raw_final = {
        "t_final": 2.25,
        "f_wet_dm_final": 0.01,
        "X_wb_bulk_final": 0.02,
        "X_wb_max_final": 5.0 / 105.0,
        "T_min_final": 299.0,
        "T_max_final": 299.0,
        "phi_min_final": 0.3,
        "phi_max_final": 0.3,
    }

    def admit(**changed: float) -> tuple[np.ndarray, np.ndarray]:
        post_horizon_fields = np.asarray([[[299.0]], [[0.3]], [[5.0]], [[5.0]]])
        final = _final(**{**raw_final, **changed})
        return storage._admit_transient_output_horizon(
            regular_time, static_fields, regular_fields, None, None, 2.25, post_horizon_fields, global_values, final, f_surf=0.4
        )

    canonical_global, canonical_final = admit()
    np.testing.assert_array_equal(canonical_global[:, 0], regular_time)
    assert canonical_final[0, profiles.FINAL_STATUS_FIELDS.index("t_final")] == 2.0
    status = _status(canonical_global, canonical_final, post_horizon_time=2.25)
    expected = {
        "hit_t_max": True,
        "target_reached": False,
        "t_stop_exact": 2.0,
        "has_exact_stop_state": False,
        "post_horizon_export_state_ignored": True,
        "ignored_post_horizon_state_time": 2.25,
    }
    assert {name: status[name] for name in expected} == expected
    with pytest.raises(ValueError, match=re.escape("conflicts with the post-horizon state at t=2.25 h in ['f_wet_dm_final']")):
        admit(f_wet_dm_final=999.0)


def test_a_rewet_case_that_ends_before_the_horizon_above_the_limit_fails_with_transient_early_end() -> None:
    """A case reached at its first crossing (1 h) may end early only at or below the limit; wet again at 2 h, only the horizon ends it."""
    with pytest.raises(storage.TransientEarlyEndError, match="transient_early_end") as refusal:
        _status_of([1.0, 0.04, 0.08], 0.08, stop=4.0)
    assert refusal.value.evidence == {"t_final_h": 2.0, "horizon_h": 4.0}


@pytest.mark.parametrize(
    ("ends", "series_last", "final"),
    [
        ({}, 0.050000001, 0.05),
        ({"exact_stop_time": 1.5}, 0.05, 0.050000001),
        ({}, 0.08, 0.09),  # the same side, but beyond the tolerance the Dataset completion admission accepts
    ],
    ids=["unreached_at_the_horizon", "reached_at_an_exact_stop_with_the_final_status_above", "same_side_beyond_the_tolerance"],
)
def test_a_case_whose_final_status_disagrees_with_its_series_fails_with_transient_target_disagreement(
    ends: dict[str, float], series_last: float, final: float
) -> None:
    with pytest.raises(storage.TransientTargetDisagreementError, match="transient_target_disagreement") as refusal:
        _status_of([1.0, 0.08, series_last], final, end=ends.get("exact_stop_time", 2.0), **ends)
    assert refusal.value.evidence == {"f_wet_dm_series_last": series_last, "f_wet_dm_final": final, "f_wet_dm_max": _LIMIT}


def test_the_final_wet_fraction_is_published_up_to_both_edges_of_its_physical_range_and_refused_beyond() -> None:
    """The edges are those of the Dataset completion admission; -1e-12 agrees with its series, so only the range check refuses it, unclipped."""
    upper = 1.0 + storage.FRACTION_ROUNDOFF
    for final in (0.0, upper):
        assert _status_of([1.0, 0.08, final], final)["f_wet_dm_final"] == final
    for series_last, final in ((-1.0e-12, -1.0e-12), (0.08, 1.0 + 4 * storage.FRACTION_ROUNDOFF)):
        with pytest.raises(storage.TransientFinalStatusOutOfRangeError, match="transient_final_status_out_of_range") as refusal:
            _status_of([1.0, 0.08, series_last], final)
        assert refusal.value.evidence == {"f_wet_dm_final": final, "lower_bound": 0.0, "upper_bound": upper}


_WIDE_UNITS = {"t": "h", "x": "m", "y": "m", "T": "K", "phi": "1", "w_surf": "kg/m^3", "w_int": "kg/m^3"}
_WIDE_FIELD_BASES = {"T": 300.0, "phi": 0.5, "w_surf": 10.0, "w_int": 5.0}


def _state_field(logical: str, state: int) -> float:
    """Return a field value that differs per state, so a field taken from the other state with the same header would show."""
    return _WIDE_FIELD_BASES[logical] + 0.01 * state


def _convert_wide_export(tmp_path: Path, headers: tuple[str, ...], times: tuple[float, ...], *, state_major: bool) -> tuple[Any, ...]:
    """Convert a 1 x 2 native wide export over a 36 h horizon whose states print ``headers`` and hold the numeric ``times``."""
    pairs = [(state, logical) for state in range(len(times)) for logical in _WIDE_UNITS]
    if not state_major:
        pairs.sort(key=lambda pair: (list(_WIDE_UNITS).index(pair[1]), pair[0]))
    lines = [f"% Model;model.mph\n% Dimension;2\n% Nodes;2\n% Expressions;{len(pairs)}"]
    lines.append("% " + ";".join(f"{logical} ({_WIDE_UNITS[logical]}) @ t={headers[state]}" for state, logical in pairs))
    for x in (0.0, 1.0):
        axes = {"x": x, "y": 0.0}
        lines.append(
            ";".join(repr(times[state] if name == "t" else axes[name] if name in axes else _state_field(name, state)) for state, name in pairs)
        )
    path = tmp_path / "transient.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    contract = {"role": profiles.TRANSIENT_RAW_EXPORT_ROLE, "delimiter": ";", "columns": {name: name for name in _WIDE_UNITS}, "units": _WIDE_UNITS}
    config = cast("Any", SimpleNamespace(scientific_values={"output_contract": {"exports": [contract]}, "time": _clock(36.0, 9.0)}))
    exports = [SimpleNamespace(role=profiles.TRANSIENT_RAW_EXPORT_ROLE, source_path=path)]
    return storage._transient_fields(config, exports, x_axis=np.asarray([0.0, 1.0]), y_axis=np.asarray([0.0]))


@pytest.mark.parametrize(
    ("headers", "times", "state_major"),
    [
        (("0", "9", "18", "27"), (0.0, 9.0, 18.0, 26.999911117221053), True),  # the case_0016 stop
        (("0", "9", "18", "26.9999"), (0.0, 9.0, 18.0, 26.999911117221053), True),
        (("0", "9", "18", "27", "27"), (0.0, 9.0, 18.0, 27.0, 27.0003), True),
        (("0", "9", "18", "27", "27"), (0.0, 9.0, 18.0, 27.0, 27.0003), False),
        (("0", "9", "18", "27", "36", "36"), (0.0, 9.0, 18.0, 27.0, 36.0, 36.00004), True),
    ],
    ids=["five_digit_rendering", "printed_decimals", "repeated_header_state_major", "repeated_header_source_major", "repeated_header_post_horizon"],
)
def test_wide_conversion_takes_every_state_by_its_numeric_time(
    tmp_path: Path, headers: tuple[str, ...], times: tuple[float, ...], state_major: bool
) -> None:
    """The last state keeps its numeric time and fields unchanged, also where its header rounds it or repeats the preceding state's."""
    regular_times, regular_fields, exact_time, exact_fields, post_time, post_fields = _convert_wide_export(
        tmp_path, headers, times, state_major=state_major
    )
    last = len(times) - 1
    assert (exact_time, post_time) == ((times[-1], None) if times[-1] < 36.0 else (None, times[-1]))
    np.testing.assert_array_equal(regular_times, times[:-1])
    last_fields = exact_fields if post_time is None else post_fields
    for field, logical in enumerate(profiles.TRANSIENT_FIELD_NAMES):
        np.testing.assert_array_equal(regular_fields[:, field], [[[_state_field(logical, state)] * 2] for state in range(last)])
        np.testing.assert_array_equal(last_fields[field], [[_state_field(logical, last)] * 2])


@pytest.mark.parametrize(
    ("headers", "times", "message"),
    [
        (("0", "9", "18", "27"), (0.0, 9.0, 18.0, 26.9), r"27.*26\.9"),
        (("0", "9", "18", "26.9995"), (0.0, 9.0, 18.0, 26.9993), r"26\.9995.*26\.9993"),  # before the 27 h tick, so only its header refuses it
        (("0", "9", "18", "27", "27"), (0.0, 9.0, 18.0, 27.0, 27.01), "disagrees with header-owned time 27"),
        (("0", "9", "18", "27", "27"), (0.0, 9.0, 18.0, 27.0003, 27.0), "nonmonotonic_pairs_h"),
    ],
    ids=["gross_disagreement", "stop_under_finer_header", "repeated_header_not_its_rendering", "repeated_header_not_increasing"],
)
def test_wide_conversion_refuses_a_numeric_time_that_its_header_does_not_print(
    tmp_path: Path, headers: tuple[str, ...], times: tuple[float, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _convert_wide_export(tmp_path, headers, times, state_major=True)


def _water_states(w_surf: list[list[float]], w_int: list[list[float]]) -> np.ndarray:
    """Return stored transient states on a 1 x 2 grid with the given water values per state and constant T and phi."""
    states = np.empty((len(w_surf), len(profiles.TRANSIENT_FIELD_NAMES), 1, 2))
    for name, values in (("T", 300.0), ("phi", 0.5), ("w_surf", w_surf), ("w_int", w_int)):
        states[:, profiles.TRANSIENT_FIELD_NAMES.index(name), 0] = values
    return states


_WET = [10.0, 10.0]


@pytest.mark.parametrize(
    ("states", "exact_time", "post_time", "expected"),
    [
        (
            _water_states([_WET, [-0.5, 2.0], [-0.75, -0.1], [1.0, 1.0]], [_WET, [3.0, -0.25], [1.0, 1.0], [0.5, 1.0]]),
            None,
            None,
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
            _water_states([_WET, _WET, [0.2, 0.3]], [_WET, _WET, [-0.01, 0.4]]),
            1.5,
            None,
            {"stored_state_count": 3, "minimum_time_h": 1.5, "post_horizon_state_checked": False},
        ),
        (
            _water_states([_WET, _WET, [0.1, 0.3]], [_WET, _WET, [-0.3, 0.4]]),
            None,
            2.25,
            {"stored_state_count": 2, "minimum_time_h": 2.25, "post_horizon_state_checked": True},
        ),
        (_water_states([_WET, [0.0, 5.0], [0.0, 1.0]], [_WET, [5.0, 0.0], [1.0, 0.0]]), None, 2.25, None),
    ],
    ids=["regular_states", "exact_stop_state", "post_horizon_state", "non_negative"],
)
def test_conversion_rejects_any_negative_stored_water_state_with_its_numbers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    states: np.ndarray,
    exact_time: float | None,
    post_time: float | None,
    expected: dict[str, Any] | None,
) -> None:
    """A negative w_surf or w_int value in any stored or post-horizon state fails the conversion unclipped; non-negative states pass on."""
    regular = states if exact_time is None and post_time is None else states[:-1]
    exact, post = (None if time is None else states[-1] for time in (exact_time, post_time))
    transient = (np.arange(float(len(regular))), regular, exact_time, exact, post_time, post)
    steady_export = {"role": profiles.STEADY_FLOW_EXPORT_ROLE, "columns": {}}
    config = cast(
        "Any",
        SimpleNamespace(
            profile=SimpleNamespace(id=profiles.TRANSIENT_DRYING_PROFILE), scientific_values={"output_contract": {"exports": [steady_export]}}
        ),
    )
    case_payload = {"scalar_handoff": {"entries": [{"name": "f_surf", "value": 0.4}]}}
    original = states.copy()

    def passed(*_args: Any, **_kwargs: Any) -> Any:
        message = "non-negative states reached the schedule adapter"
        raise RuntimeError(message)

    monkeypatch.setattr(storage, "_static_fields", lambda *_args: (np.asarray([0.0, 1.0]), np.asarray([0.0]), np.ones((1, 1, 2))))
    monkeypatch.setattr(storage, "_transient_fields", lambda *_args, **_kwargs: transient)
    monkeypatch.setattr(storage, "_schedule_values", passed)

    def convert() -> None:
        storage.convert_exports_to_hdf5(config, case_payload, (), work_directory=tmp_path, runtime_directory=tmp_path, runtime_seconds=1.0)

    if expected is None:
        with pytest.raises(RuntimeError, match="reached the schedule adapter"):
            convert()
        return
    with pytest.raises(storage.NegativeWaterStateError) as error:
        convert()
    assert error.value.reason_code == "negative_water_state"
    assert {name: error.value.evidence[name] for name in expected} == expected
    assert str(np.min(states[:, profiles.TRANSIENT_FIELD_NAMES.index("w_int")])) in str(error.value)
    np.testing.assert_array_equal(states, original)  # never clipped


def test_global_export_without_the_cumulative_vapour_masses_is_refused_by_name(tmp_path: Path) -> None:
    """An 11-column global export of the one-way template lacks M_v_in and M_v_out and fails conversion naming both."""
    units: dict[str, str] = dict(zip(profiles.GLOBAL_FIELD_NAMES, profiles.GLOBAL_FIELD_UNITS, strict=True))
    old = [name for name in profiles.GLOBAL_FIELD_NAMES if name not in {"M_v_in", "M_v_out"}]
    header = ",".join(f"{name} ({units[name]})" for name in old)
    path = tmp_path / "global_timeseries.csv"
    path.write_text(f"% Model,model.mph\n% Expressions,{len(old)}\n% {header}\n" + ",".join("1.0" for _name in old) + "\n", encoding="utf-8")
    contract = {"role": profiles.GLOBAL_EXPORT_ROLE, "delimiter": ",", "columns": {name: name for name in units}, "units": units}
    with pytest.raises(ValueError, match=r"missing explicitly configured headers \['M_v_in', 'M_v_out'\]"):
        storage._mapped_table([path], contract)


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
    global_values, final_status = _table(profiles.GLOBAL_FIELD_NAMES, series), _final(t_final=2.4)
    static_fields = np.zeros((len(profiles.TRANSIENT_STATIC_FIELD_NAMES), 1, 1))
    static_fields[profiles.TRANSIENT_STATIC_FIELD_NAMES.index("rho_bu_dry")] = 100.0
    static_fields[profiles.TRANSIENT_STATIC_FIELD_NAMES.index("X_0_db_field")] = 0.1
    states = np.full((4, len(profiles.TRANSIENT_FIELD_NAMES), 1, 1), 10.0)
    config = cast("Any", SimpleNamespace(scientific_values={"validation": {"transient_initial_state": {"rtol": 1e-6, "atol": 1e-9}}}))
    records = storage._transient_output_diagnostics(config, static_fields, states[:3], states[3], global_values, final_status, f_surf=0.4)
    codes = [record["code"] for record in records]
    assert "physical_range_unexpected" not in codes
    assert codes.count("water_balance_tolerance_exceeded") == advisory
    balance = _status(global_values, final_status, stop=3.0, diagnostics=records, exact_stop_time=2.4)["water_balance_qa"]
    assert balance["net_vapour_removed_kg"] == pytest.approx(0.56)
    if variant == "closes":
        assert balance["closure_kg"] == pytest.approx(0.0, abs=1e-12)
    if variant == "closure":
        assert balance["closure_kg"] == pytest.approx(-0.01)
        assert balance["relative_closure"] == pytest.approx(-0.01 / 0.56)


def test_water_balance_without_net_removal_records_only_the_absolute_closure() -> None:
    """A run that takes up more vapour than it releases has no relative closure and no advisory from the closure alone."""
    global_values = _table(profiles.GLOBAL_FIELD_NAMES, {"M_v_in": [0.0, 2.0], "M_v_out": [0.0, 1.0], "m_w_gr": [5.0, 5.5]})
    assert storage._water_balance(global_values) == {
        "closure_kg": pytest.approx(-0.5),
        "net_vapour_removed_kg": -1.0,
        "relative_closure": None,
        "water_lost_kg": -0.5,
    }
    assert storage._water_balance_diagnostics(global_values) == []
