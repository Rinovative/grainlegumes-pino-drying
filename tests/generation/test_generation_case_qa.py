"""Per-case QA fields, their campaign summary, and the fail-closed export-integrity branches of conversion.

Responsibilities:
  - Check each QA field on a small synthetic case with a known answer: water gap, energy closure, phi extremes,
    grain-moisture ratio, stop offset, the inlet steepness and ratio r (None without an interior inlet node) and the air
    balance gap (None without an inflow)
  - Check that a water gap and a final phi above one raise no quality flag, while a falling M_v_out still does
  - Check that a global export without one of the five energy columns is refused with the existing column error
  - Check that a field export with a missing state or grid node, and a global series or final status that misses an
    exported state each fail the conversion, and that a written case which does not read back as converted is refused
  - Check that the campaign summary lists median, minimum, maximum and the three largest cases per QA field, and n=0
    for a field without a finite value

Design principles:
  - Inputs are test-owned arrays and tables small enough to compute every expected value by hand

This module does NOT:
  - Run the conversion end to end or the case worker (tests/generation/test_generation_runtime.py does)
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import h5py
import numpy as np
import pytest

from src import generation
from src.generation import generation_campaign_status as status_service
from src.generation.contracts import generation_contracts_profiles as profiles

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_STORAGE = generation.publication.storage
_STATE_TIME = np.asarray([0.0, 1.0, 2.0])
_FIXED = {"h_fg": 2.4e6, "f_wet_dm_max": 0.05, "p_ref": 101325.0, "M_v": 0.018015, "T_flow_ref": 300.0}
_CONFIG = cast("Any", SimpleNamespace(scientific_values={"scientific_fixed_values": _FIXED, "grid": {"Lz": 0.8}}))
_X = np.asarray([0.0, 0.1, 0.2])


def _global_series(**overrides: list[float]) -> np.ndarray:
    """
    Return a three-state global series that closes both balances.

    The grain loses 0.5 kg per hour while M_v_out - M_v_in removes as much. Their latent heat is 2.4e6 J/kg * 0.5 kg = 1.2e6 J per hour,
    and E_bed rises by the trapezoid of H_in - 600 W = (2400, 3000, 2400) W over an hour less that heat, 9.72e6 - 1.2e6 = 8.52e6 J.
    f_wet_dm crosses 0.05 at 1.9 h.
    """
    series = {
        "t": [0.0, 1.0, 2.0],
        "f_wet_dm": [1.0, 0.5, 0.0],
        "m_w_gr": [10.0, 9.5, 9.0],
        "m_v_gas": [1.0, 1.0, 1.0],
        "M_v_in": [0.0, 1.0, 2.0],
        "M_v_out": [0.0, 1.5, 3.0],
        "m_dot_evap": [1.0e-3] * 3,
        "H_in": [3000.0, 3600.0, 3000.0],
        "H_out": [500.0] * 3,
        "Q_wall": [50.0] * 3,
        "S_w": [50.0] * 3,
        "E_bed": [1.0e6, 9.52e6, 18.04e6],
        **overrides,
    }
    values = np.zeros((3, len(profiles.GLOBAL_FIELD_NAMES)))
    for name, column in series.items():
        values[:, profiles.GLOBAL_FIELD_NAMES.index(name)] = column
    return values


def _states() -> np.ndarray:
    """
    Return three states of 3 x 3 cells at 300 K with equal rows.

    A row holds phi above 1.01 in two cells and at it in one, then its peak in one, and grain water five times its start in one cell.
    """
    states = np.full((3, len(profiles.TRANSIENT_FIELD_NAMES), 3, 3), 300.0)
    states[:, profiles.TRANSIENT_FIELD_NAMES.index("phi")] = np.asarray([[0.5, 0.5, 0.5], [1.01, 1.02, 1.02], [1.03, 0.9, 0.9]])[:, None]
    for name in ("w_surf", "w_int"):
        states[:, profiles.TRANSIENT_FIELD_NAMES.index(name)] = np.asarray([[10.0, 10.0, 10.0], [50.0, 8.0, 8.0], [5.0, 5.0, 5.0]])[:, None]
    return states


def _static(shape: tuple[int, int], *, v: float) -> np.ndarray:
    """Return static fields of a uniform upward flow at zero gauge pressure."""
    names = profiles.static_field_names(profiles.TRANSIENT_DRYING_PROFILE)
    fields = np.zeros((len(names), *shape))
    fields[names.index("v")] = v
    return fields


def _transient_qa(global_values: np.ndarray) -> dict[str, float | None]:
    """Return the transient QA of the synthetic states, the last one stored as the exact stop at 2 h."""
    states = _states()
    return _STORAGE._transient_qa(
        _CONFIG, _X, _X, _static((3, 3), v=0.2), _STATE_TIME, states[:2], states[2], global_values, stop_time=2.0, f_surf=0.4
    )


def test_transient_qa_fields_take_their_known_values_on_a_closing_case() -> None:
    """A closing series gives a zero water gap and energy closure; phi, humid cells at one time, moisture ratio and stop offset are exact."""
    assert _transient_qa(_global_series()) == {
        "water_balance_gap_percent": pytest.approx(0.0, abs=1e-12),
        "energy_closure_percent": pytest.approx(0.0, abs=1e-9),
        "phi_max": 1.03,
        "phi_humid_cells_max": 6.0,
        "moisture_ratio_max": pytest.approx(5.0),
        "stop_offset_hours": pytest.approx(0.1),
    }


@pytest.mark.parametrize(
    ("overrides", "name", "expected"),
    [
        ({"H_out": [524.0] * 3}, "energy_closure_percent", 3.6),  # 24 W more outflow over the 3600 s from hour 1 against 2.4e6 J of latent heat
        ({"E_bed": [0.0, 9.52e6, 18.04e6]}, "energy_closure_percent", 0.0),  # an error of the steep first hour does not count
        # 1e8 kg removed for 1e-10 kg lost: the loss is the direct fall of the stored water, never outflow minus closure.
        ({"m_w_gr": [10.0, 10.0, 10.0 - 1e-10], "M_v_out": [0.0, 1.0, 2.0 + 1e8]}, "water_balance_gap_percent", 1e20),
        ({"m_w_gr": [10.0] * 3}, "energy_closure_percent", None),  # no water lost: undefined, not a failure
        # Net wetting flips the latent heat: the residual from hour 1 is -2.4e6 J against -2.4e6 J, a signed ratio.
        ({"m_w_gr": [10.0, 10.5, 11.0]}, "energy_closure_percent", 100.0),
        ({"f_wet_dm": [1.0, 0.5, 0.2]}, "stop_offset_hours", None),  # never reaches 0.05
    ],
    ids=["perturbed_H_out", "first_hour", "tiny_loss_huge_outflow", "no_latent_sink", "net_condensation", "target_not_reached"],
)
def test_transient_qa_fields_follow_a_perturbed_series(overrides: dict[str, list[float]], name: str, expected: float | None) -> None:
    """A perturbed H_out gives its residual, a huge gap is recorded as a number, and an undefined field is None."""
    value = _transient_qa(_global_series(**overrides))[name]
    assert value == (None if expected is None else pytest.approx(expected))


def test_the_energy_closes_when_the_heat_capacity_of_the_air_changes_along_the_bed() -> None:
    """
    Dry air of 0.2 m/s warms from 290 to 310 K over 0.5 m between walls that heat it as ``rho C_p v dT/dy`` asks.

    The edge flows of ``rho C_p (T - 300 K) v`` differ from this heat, because the air gets lighter: without the term of its changing heat
    capacity they would leave 0.52 % of the latent heat, which the bed gives from its stored energy.
    """
    x, y = np.linspace(0.0, 1.2, 5), np.linspace(0.0, 0.5, 201)
    temperature = 290.0 + 40.0 * y
    capacity = (
        101325.0
        * 0.02897
        / (8.314462618 * temperature)
        * (1047.63657 - 0.372589265 * temperature + 9.45304214e-4 * temperature**2 - 6.02409443e-7 * temperature**3 + 1.2858961e-10 * temperature**4)
    )
    flow = 0.8 * 1.2 * 0.2
    wall_heat = flow * float(np.trapezoid(capacity * 40.0, y))
    edges = {"H_in": flow * capacity[0] * -10.0, "H_out": flow * capacity[-1] * 10.0}
    states = np.zeros((3, len(profiles.TRANSIENT_FIELD_NAMES), y.size, x.size))
    states[:, profiles.TRANSIENT_FIELD_NAMES.index("T")] = temperature[:, None]
    states[:, [profiles.TRANSIENT_FIELD_NAMES.index(name) for name in ("w_surf", "w_int")]] = 10.0
    series = _global_series(**{name: [value] * 3 for name, value in edges.items()}, Q_wall=[-wall_heat] * 3, S_w=[0.0] * 3, E_bed=[3e6, 1.8e6, 0.6e6])
    closure = _STORAGE._transient_qa(_CONFIG, x, y, _static((y.size, x.size), v=0.2), _STATE_TIME, states, None, series, stop_time=2.0, f_surf=0.4)[
        "energy_closure_percent"
    ]
    missing = 100.0 * 3600.0 * (edges["H_out"] - edges["H_in"] - wall_heat) / 2.4e6
    assert abs(missing) == pytest.approx(0.52, abs=0.01)
    assert closure == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize(
    ("outflow", "flagged"),
    [([0.0, 2.0, 4.0], []), ([0.0, 4.5, 4.0], ["water_balance_tolerance_exceeded"])],
    ids=["rising_outflow", "falling_outflow"],
)
def test_a_water_gap_and_final_supersaturation_raise_no_quality_flag_but_a_falling_outflow_does(outflow: list[float], flagged: list[str]) -> None:
    """A 100 % water gap and a final phi of 1.04 are QA fields, not quality flags; M_v_out below its running maximum stays one."""
    states = _states()
    states[2, profiles.TRANSIENT_FIELD_NAMES.index("phi"), 0, 0] = 1.04
    global_values = _global_series(M_v_out=outflow)
    scientific = {
        "time": {"start": 0.0, "stop": 3.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0, 3.0]},
        "validation": {"transient_initial_state": {"rtol": 1e-6, "atol": 1e-9}},
        "scientific_fixed_values": {"f_wet_dm_max": 0.05},
    }
    config = cast("Any", SimpleNamespace(scientific_values=scientific))
    static = np.ones((len(profiles.TRANSIENT_STATIC_FIELD_NAMES), 3, 3))
    final_status = np.zeros((1, len(profiles.FINAL_STATUS_FIELDS)))
    final_status[0, profiles.FINAL_STATUS_FIELDS.index("t_final")] = 2.0
    records = _STORAGE._transient_output_diagnostics(config, static, states[:2], states[2], global_values, final_status, f_surf=0.4)
    status = _STORAGE._status(
        config,
        transient_time=_STATE_TIME[:2],
        exact_stop_time=2.0,
        post_horizon_time=None,
        final_status=final_status,
        global_values=global_values,
        runtime_seconds=1.0,
        diagnostics=records,
        case_qa={},
    )
    assert _transient_qa(global_values)["water_balance_gap_percent"] == pytest.approx(100.0)
    codes = {"water_balance_tolerance_exceeded", "relative_humidity_excursion"}
    assert [flag["code"] for flag in status["quality_flags"] if flag["code"] in codes] == flagged


@pytest.mark.parametrize(
    ("inlet_v", "expected_r", "expected_gap"),
    [([0.0, 1.0, 2.0, 0.0], 1.0, 0.0), ([0.0, -0.5, 2.0, 0.0], -1.0, 100.0), ([0.0, 0.0, 0.0, 0.0], None, None), ([1.0, 1.0], None, 0.0)],
    ids=["forward", "reversed_node", "no_flow", "no_interior_node"],
)
def test_inlet_qa_reads_g_from_the_generator_record_and_r_and_the_air_balance_from_v(
    inlet_v: list[float], expected_r: float | None, expected_gap: float | None
) -> None:
    """
    The ratio r is the interior minimum of v on y = min over the trapezoidal row mean, the air gap that of the flows through both edge rows.

    A reversed node gives r < 0; no flow leaves r and the gap undefined, nx = 2 leaves r undefined. The outlet row has v = 1.
    """
    names = profiles.static_field_names(profiles.STEADY_FLOW_PROFILE)
    static = np.ones((len(names), 2, len(inlet_v)))
    static[names.index("v"), 0] = inlet_v
    payload = {"spatial_diagnostics": {"pressure_boundary": {"steepness_realised": 0.31, "steepness_drawn": 0.3}}}
    inlet = _STORAGE._inlet_qa(payload, np.arange(float(len(inlet_v))), static, profiles.STEADY_FLOW_PROFILE)
    record = _STORAGE._qa_record(inlet, _STORAGE._INLET_QA_UNITS)
    assert record == {
        "values": {
            "inlet_g": 0.31,
            "inlet_g_drawn": 0.3,
            "inlet_ratio_r": None if expected_r is None else pytest.approx(expected_r),
            "air_balance_gap_percent": None if expected_gap is None else pytest.approx(expected_gap),
        },
        "units": {"inlet_g": "1/m", "inlet_g_drawn": "1/m", "inlet_ratio_r": "1", "air_balance_gap_percent": "%"},
    }


def test_global_export_without_an_energy_column_is_refused_by_name(tmp_path: Path) -> None:
    """A global export of the template before the energy columns lacks S_w and fails with the existing missing-header error."""
    units: dict[str, str] = dict(zip(profiles.GLOBAL_FIELD_NAMES, profiles.GLOBAL_FIELD_UNITS, strict=True))
    contract = {"role": profiles.GLOBAL_EXPORT_ROLE, "delimiter": ",", "columns": {name: name for name in units}, "units": units}
    exported = [name for name in units if name != "S_w"]
    path = tmp_path / "global_timeseries.csv"
    path.write_text(
        f"% Model,model.mph\n% Expressions,{len(exported)}\n% "
        + ",".join(f"{name} ({units[name]})" for name in exported)
        + "\n"
        + "".join(",".join(repr(time + index) for index in range(len(exported))) + "\n" for time in (0.0, 1.0)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=re.escape("missing explicitly configured headers ['S_w']")):
        _STORAGE._mapped_table([path], contract)


_WIDE_UNITS = {"t": "h", "x": "m", "y": "m", "T": "K", "phi": "1", "w_surf": "kg/m^3", "w_int": "kg/m^3"}
_WIDE_TIME_CONTRACT = {"start": 0.0, "stop": 36.0, "interval": 9.0, "regular_times": [0.0, 9.0, 18.0, 27.0, 36.0]}


@pytest.mark.parametrize(
    ("times", "nodes", "message"),
    [((0.0, 18.0, 27.0), (0.0, 1.0), "missing_expected_times_h"), ((0.0, 9.0, 18.0), (0.0,), "Nodes metadata disagrees with parsed rows")],
    ids=["missing_state", "missing_grid_node"],
)
def test_a_field_export_with_a_missing_state_or_grid_node_fails(
    tmp_path: Path, times: tuple[float, ...], nodes: tuple[float, ...], message: str
) -> None:
    """A wide export that skips a regular state, or ends before its last grid node (header for two), fails."""
    header = [f"{logical} ({unit}) @ t={state_time:g}" for state_time in times for logical, unit in _WIDE_UNITS.items()]
    rows = [[value for state_time in times for value in (state_time, x, 0.0, 300.0, 0.5, 10.0, 5.0)] for x in nodes]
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
    with pytest.raises(ValueError, match=message):
        _STORAGE._transient_fields(config, exports, x_axis=np.asarray([0.0, 1.0]), y_axis=np.asarray([0.0]))


@pytest.mark.parametrize(
    ("global_values", "final_time", "message"),
    [
        (_global_series()[:2], 2.0, "The global series must hold"),
        (_global_series(t=[0.0, 1.0, 2.5]), 2.0, "The global series must hold"),
        (_global_series(), 1.0, "Final Status must hold"),
    ],
    ids=["shorter", "offset_times", "final_status_of_an_earlier_state"],
)
def test_a_global_series_or_final_status_that_misses_an_exported_state_fails(global_values: np.ndarray, final_time: float, message: str) -> None:
    """The global series holds one row at the time of every exported state, and Final Status that of the last one."""
    contract = {"start": 0.0, "stop": 3.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0, 3.0]}
    config = cast("Any", SimpleNamespace(scientific_values={"time": contract}))
    final_status = np.zeros((1, len(profiles.FINAL_STATUS_FIELDS)))
    final_status[0, profiles.FINAL_STATUS_FIELDS.index("t_final")] = final_time
    with pytest.raises(ValueError, match=message):
        _STORAGE._require_aligned_series(config, _STATE_TIME, global_values, final_status)


def _set_non_finite_cell(handle: h5py.File) -> None:
    """Make one stored field value non-finite."""
    cast("Any", handle["static/fields"])[1, 0, 1] = np.nan


@pytest.mark.parametrize(
    ("defect", "wrong"),
    [
        (None, None),
        (lambda handle: handle.attrs.update(case_input_id="other"), "case_input_id"),
        (lambda handle: handle["coords/x"].attrs.update(unit="cm"), "coords/x"),
        (lambda handle: handle.pop("stationary_fixed/values"), "stationary_fixed/values"),
        (_set_non_finite_cell, "static/fields"),
    ],
    ids=["as_converted", "identity", "unit", "missing_dataset", "non_finite"],
)
def test_the_written_case_must_read_back_as_converted(tmp_path: Path, defect: Callable[[h5py.File], object] | None, wrong: str | None) -> None:
    """The one read-back before the rename names every identity attribute or dataset that is not what the conversion wrote."""
    profile = profiles.STEADY_FLOW_PROFILE
    config = cast("Any", SimpleNamespace(profile=SimpleNamespace(id=profile), scientific_values={"grid": {"nx": 3, "ny": 2}}))
    texts = ("case_id", "material_family", "domain_profile", "sampling_regime", "natural_support_state", "case_input_id", "simulation_case_id")
    texts += ("scientific_config_digest", "export_contract_sha256", "airflow_source")
    case_payload = {**dict.fromkeys(texts, "text"), "simulation_profile": profile, "case_index": 1, "template": {"sha256": "text"}}
    names = profiles.static_field_names(profile)
    path = tmp_path / "case.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs.update(_STORAGE._identity_attributes(case_payload))
        for name, size in (("coords/x", 3), ("coords/y", 2)):
            handle.create_dataset(name, data=np.arange(float(size))).attrs["unit"] = "m"
        fields = handle.create_dataset("static/fields", data=np.ones((len(names), 2, 3), dtype=np.float32))
        fields.attrs.update(_STORAGE._field_attributes(names, profiles.static_field_units(profile)))
        fixed = handle.create_dataset("stationary_fixed/values", data=np.ones(len(profiles.STATIONARY_FIXED_FIELDS)))
        fixed.attrs.update(_STORAGE._field_attributes(profiles.STATIONARY_FIXED_FIELDS, profiles.STATIONARY_FIXED_UNITS))
        if defect is not None:
            defect(handle)
    with nullcontext() if wrong is None else pytest.raises(ValueError, match=re.escape(f"['{wrong}']")):
        _STORAGE._verify_written_hdf5(path, config, case_payload, state_count=0, schedule_count=0, has_exact_stop=False)


def test_the_campaign_summary_lists_median_extremes_and_the_three_largest_cases_per_qa_field() -> None:
    """Each recorded QA field shows its count, median, minimum, maximum and three largest successful cases; one never finite shows n=0."""
    gaps = {"case_0001": 0.02, "case_0002": 0.16, "case_0003": None, "case_0004": 0.09, "case_0005": 0.05}
    cases = [
        {
            "case_id": case_id,
            "material": "lentil",
            "state": "successful",
            "case_qa": {"water_balance_gap_percent": gap, "stop_offset_hours": None, "runtime_s": 100.0},
        }
        for case_id, gap in gaps.items()
    ]
    cases.append({"case_id": "case_0006", "material": "lentil", "state": "failed", "case_qa": {"water_balance_gap_percent": 9.0}})
    rendered = status_service.format_campaign_status_summary({"campaign_run_id": "qa", "campaign_state": "running", "cases": cases})
    section = rendered.split("Case QA of successful cases (5):\n", 1)[1].splitlines()
    gap_row = next(row for row in section if row.strip().startswith("water_balance_gap_percent:"))
    assert re.findall(r"(\w+)=(\S+)", gap_row)[:4] == [("n", "4"), ("median", "0.07"), ("min", "0.02"), ("max", "0.16")]
    assert gap_row.split("largest=", 1)[1] == "lentil/case_0002 0.16, lentil/case_0004 0.09, lentil/case_0005 0.05"
    assert any(row.strip().startswith("runtime_s: n=5") for row in section)
    censored_row = next(row for row in section if row.strip().startswith("stop_offset_hours:"))  # every case right-censored
    assert set(re.findall(r"(\w+)=(\S+)", censored_row)) == {("n", "0"), *((name, "unavailable") for name in ("median", "min", "max", "largest"))}
