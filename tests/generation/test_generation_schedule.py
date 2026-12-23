"""Protect the canonical grid-resolved transient schedule contracts.

Responsibilities:
  - Check deterministic schedules, physical limits, the inlet-row startup equilibrium, rejoin, and grid support
  - Check each startup refusal: failed inverse-Oswin and psychrometric round trips, a continuous derived RH outside
    (0, 1], tampered startup evidence, and fields of the earlier startup contract
  - Check that the output grid, the schedule knots, and the startup ramp are independent settings
  - Check that a wet-corner humidity base narrows the amplitude support under omega_max
  - Check that a humidity ratio at a relative-humidity edge of the sampling chain generates and one beyond it is refused
  - Check that an intervention on the operation block is admitted exactly when the schedule generator accepts its event
    width on the knot clock, its component weights and its amplitude edges, and that an admitted edge value generates
    its case input
  - Check that a positive amplitude below the float64 resolution of its base is refused before drawing, by the
    generator and by the replay, and that one float spacing generates
  - Check that the realized T-omega correlation admits the float64 rounding of small positive amplitudes, stays not
    applicable for a zero amplitude, and still refuses a correlation 1e-9 off at the smallest physical amplitudes

Design principles:
  - Canonical amplitudes and startup handoff stay unclipped and scientifically explicit

This module does NOT:
  - Run drying simulations or fit sorption records
"""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from support.generation_fixtures import lentil_generation_config

from src import domain, generation
from src.generation.cases import generation_cases_sampling as sampling_service
from src.generation.cases import generation_cases_schedule as schedule_service

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# A short default grid: the relative temporal scales of ``_values`` resolve on it by the grid minima. Only the support check,
# whose bounds are authored for a long waveform, runs on ``_LONG_TIME``.
_REGULAR_TIMES = [float(value) for value in range(49)]
_TIME = {
    "regular_times": _REGULAR_TIMES,
    "interval": 1.0,
}
_LONG_TIME = {
    "regular_times": [float(value) for value in range(169)],
    "interval": 1.0,
}
_FIXED = {
    "p_ref": 101325.0,
    "T_in_min": 290.15,
    "T_in_max": 313.15,
    "omega_min": 0.0025,
    "omega_max": 0.0145,
    "phi_operational_min": 0.05,
    "phi_operational_max": 0.85,
    "phi_clip_min": 1.0e-6,
    "phi_clip_max": 0.999,
}
_OSWIN = {"A_osw": 12.06202053, "B_osw": -0.0573838, "C_osw": 0.34338283}
_SEEDS = {"schedule_shared": 918273, "schedule_independent": 564738}


def _values(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "T_in_base": 308.15,
        "T_in_amp": 2.5,
        "omega_in_base": 0.0075,
        "omega_in_amp": 0.001,
        "T_amb": 293.15,
        "schedule.corr": -0.35,
        "schedule.timescale_rel": 0.12,
        "schedule.component_weights": {"smooth": 0.55, "event": 0.3, "trend": 0.15},
        "schedule.event_count": 2,
        "schedule.event_duration_rel": 0.12,
        "schedule.event_width_rel": 0.05,
    }
    values.update(overrides)
    return values


def _schedule(**overrides: Any) -> schedule_service.Schedule:
    return schedule_service.generate_schedule(
        _values(**overrides),
        _TIME,
        _FIXED,
        seeds=_SEEDS,
    )


def _policy(*, enabled: bool = True, duration_h: float = 0.5) -> dict[str, float | bool]:
    return {"enabled": enabled, "duration_h": duration_h}


def _y(shape: tuple[int, ...]) -> np.ndarray:
    """Return cell-centre y coordinates whose row 0 is the inlet row at y = min."""
    return np.broadcast_to(0.05 + 0.1 * np.arange(shape[0], dtype=np.float64)[:, np.newaxis], shape).copy()


def _initial_moisture(
    relative_humidity: np.ndarray,
    *,
    initial_temperature: float,
) -> np.ndarray:
    return domain.moisture.oswin_equilibrium_dry_basis_moisture(
        relative_humidity,
        initial_temperature,
        a_osw=_OSWIN["A_osw"],
        b_osw=_OSWIN["B_osw"],
        c_osw=_OSWIN["C_osw"],
    )


def _build_handoff(
    canonical: schedule_service.Schedule,
    *,
    initial_temperature: float = 293.15,
    source_air_temperature: float | None = None,
    equilibrium_relative_humidity: np.ndarray | None = None,
    enabled: bool = True,
    duration_h: float = 0.5,
    output_time_contract: dict[str, Any] | None = None,
) -> schedule_service.ComsolBoundarySchedule:
    if equilibrium_relative_humidity is None:
        equilibrium_relative_humidity = np.asarray(
            ((0.825, 0.852), (0.841, 0.872)),
            dtype=np.float64,
        )
    return schedule_service.build_comsol_boundary_schedule(
        canonical,
        _policy(enabled=enabled, duration_h=duration_h),
        initial_temperature=initial_temperature,
        source_air_temperature=(initial_temperature if source_air_temperature is None else source_air_temperature),
        initial_dry_basis_moisture=_initial_moisture(
            equilibrium_relative_humidity,
            initial_temperature=initial_temperature,
        ),
        bed_y_coordinates=_y(equilibrium_relative_humidity.shape),
        oswin_parameters=_OSWIN,
        pressure=float(_FIXED["p_ref"]),
        output_time_contract=output_time_contract,
    )


def _validate(handoff: schedule_service.ComsolBoundarySchedule, metadata: dict[str, Any] | None = None) -> None:
    """Validate one default ``_build_handoff`` table against its own or the given metadata."""
    schedule_service.validate_comsol_boundary_schedule(
        handoff.values,
        regular_times=np.asarray(_REGULAR_TIMES),
        startup_ramp=_policy(),
        initial_temperature=293.15,
        source_air_temperature=293.15,
        pressure=float(_FIXED["p_ref"]),
        metadata=handoff.metadata if metadata is None else metadata,
    )


def _simple_canonical(values: np.ndarray) -> schedule_service.Schedule:
    return schedule_service.Schedule(
        values=values,
        metadata={
            "temperature_operational_bounds": [_FIXED["T_in_min"], _FIXED["T_in_max"]],
            "humidity_ratio_operational_bounds": [_FIXED["omega_min"], _FIXED["omega_max"]],
            "relative_humidity_operational_bounds": [
                _FIXED["phi_operational_min"],
                _FIXED["phi_operational_max"],
            ],
        },
    )


def test_schedule_replays_deterministically() -> None:
    """Reproduce the same scientific schedule from the same explicit seeds."""
    first = _schedule()
    second = _schedule()

    np.testing.assert_array_equal(first.values, second.values)


def test_canonical_schedule_rejects_relative_humidity_above_maintained_maximum() -> None:
    """Keep the startup-only ceiling out of canonical candidate acceptance."""
    temperature = 290.15
    humidity_ratio = float(
        schedule_service.relative_humidity_to_humidity_ratio(
            np.asarray([0.86], dtype=np.float64),
            np.asarray([temperature], dtype=np.float64),
            pressure=float(_FIXED["p_ref"]),
        )[0]
    )

    with pytest.raises(ValueError, match=r"continuous operating envelope \[0\.05, 0\.85\]"):
        _schedule(
            T_in_base=temperature,
            T_in_amp=0.0,
            omega_in_base=humidity_ratio,
            omega_in_amp=0.0,
            T_amb=temperature,
        )


def test_canonical_schedule_rejects_humidity_ratio_above_maintained_maximum() -> None:
    """Keep the canonical stochastic humidity-ratio engineering envelope."""
    accepted = _schedule(omega_in_base=0.0145, omega_in_amp=0.0)
    assert float(np.max(accepted.values[:, 2])) == 0.0145

    with pytest.raises(ValueError, match="source-air engineering envelope"):
        _schedule(omega_in_base=0.0146, omega_in_amp=0.0)


def test_wet_corner_base_narrows_the_humidity_amplitude_support_instead_of_redrawing() -> None:
    """omega_max bounds base plus variation: a base in the wet OOD band near 0.0145 gets a narrowed amplitude support."""
    offered: dict[str, tuple[float, float]] = {}

    def choose(name: str, lower: float, upper: float) -> float:
        offered[name] = (lower, upper)
        return 0.0143 if name == "omega_in_base" else upper

    bounds = {
        "T_amb": {"lower": 288.15, "upper": 298.15},
        "T_in_base": {"lower": 303.15, "upper": 309.15},
        "T_in_amp": {"lower": 0.0, "upper": 8.0},
        "omega_in_base": {"lower": 0.013, "upper": 0.0145},
        "omega_in_amp": {"lower": 0.0, "upper": 0.003},
        "schedule.event_duration_rel": {"lower": 0.08, "upper": 0.16},
        "schedule.event_width_rel": {"lower": 0.02, "upper": 0.04},
    }
    values: dict[str, Any] = {}
    sampling_service._condition_operation_values(values, choose=choose, bounds=bounds, fixed=_FIXED)

    assert offered["omega_in_base"] == (0.013, 0.0145)
    assert offered["omega_in_amp"] == pytest.approx((0.0, 0.0002), abs=1.0e-15)
    operation = {name: values[name] for name in ("T_amb", "T_in_base", "T_in_amp", "omega_in_base", "omega_in_amp")}
    schedule = _schedule(**operation)
    assert float(np.max(schedule.values[:, 2])) <= _FIXED["omega_max"]


@pytest.mark.parametrize("excess", [0.0, 1.0e-9], ids=["at-the-edge", "above-the-edge"])
@pytest.mark.parametrize(
    ("relative_humidity", "at_temperature", "overrides", "fixed", "reason"),
    [
        (1.0, 288.15, {"T_amb": 288.15, "T_in_base": 308.15}, _FIXED, "phi_source_air lies outside"),
        (0.35, 303.15, {"T_amb": 298.15, "T_in_base": 303.15}, {**_FIXED, "phi_operational_max": 0.35}, "continuous operating envelope"),
        (
            1.0,
            288.15,
            {"T_amb": 288.15, "T_in_base": 288.15},
            {**_FIXED, "T_in_min": 288.15, "phi_operational_max": 1.0},
            "phi_source_air lies outside",
        ),
    ],
    ids=["source-saturation", "operating-maximum", "inlet-saturation"],
)
def test_a_humidity_ratio_at_a_relative_humidity_edge_of_the_chain_generates(
    relative_humidity: float, at_temperature: float, overrides: dict[str, float], fixed: dict[str, float], reason: str, excess: float
) -> None:
    """Generate at a humidity-ratio edge that the chain derives from relative humidity and refuse 1e-9 beyond it.

    The recomputed RH lands one rounding above its bound (1.0000000000000002 at source saturation and, with an operating
    maximum of 1, at inlet saturation; 0.35000000000000003 at the operating maximum); generator and handoff validator
    admit the 1e-12 edge slack. A humidity ratio 1e-9 above the edge puts the RH about 1e-9 (relative) above its bound.
    """
    pressure = float(_FIXED["p_ref"])
    edge = float(
        schedule_service.relative_humidity_to_humidity_ratio(np.asarray([relative_humidity]), np.asarray([at_temperature]), pressure=pressure)[0]
    )
    values = _values(**overrides, T_in_amp=0.0, omega_in_base=edge * (1.0 + excess), omega_in_amp=0.0)
    if excess == 0.0:
        _build_handoff(schedule_service.generate_schedule(values, _TIME, fixed, seeds=_SEEDS), initial_temperature=overrides["T_amb"])
    else:
        with pytest.raises(ValueError, match=reason):
            schedule_service.generate_schedule(values, _TIME, fixed, seeds=_SEEDS)


@pytest.mark.parametrize("excess", [0.0, 1.0e-9], ids=["at-the-edge", "above-the-edge"])
def test_a_startup_at_the_source_air_saturation_edge_derives_and_refuses_1e_9_beyond_it(excess: float) -> None:
    """Derive a startup whose humidity ratio is the source air's saturation ratio; its source RH recomputes above 1 by rounding.

    The start RH at T0 = 288.65 K is chosen so that its humidity ratio saturates the source air at 288.15 K; the source-RH
    bound admits the 1e-12 edge slack like the handoff.
    """
    pressure, source, initial = float(_FIXED["p_ref"]), 288.15, 288.65
    saturated = schedule_service.relative_humidity_to_humidity_ratio(np.asarray([1.0]), np.asarray([source]), pressure=pressure)
    start = float(schedule_service.humidity_ratio_to_relative_humidity(saturated, np.asarray([initial]), pressure=pressure)[0]) * (1.0 + excess)
    moisture = domain.moisture.oswin_equilibrium_dry_basis_moisture(
        np.full((2, 2), start), initial, a_osw=_OSWIN["A_osw"], b_osw=_OSWIN["B_osw"], c_osw=_OSWIN["C_osw"]
    )

    def derive() -> schedule_service.InitialEquilibriumStartup:
        return schedule_service.derive_initial_equilibrium_startup(
            moisture, _y((2, 2)), initial_temperature=initial, source_air_temperature=source, oswin_parameters=_OSWIN, pressure=pressure
        )

    if excess == 0.0:
        derive()
    else:
        with pytest.raises(ValueError, match="infeasible for the maintained source-air temperature"):
            derive()


def test_wet_inlet_row_starts_above_the_former_ceiling_without_widening_canonical_rh() -> None:
    """Start at a wet inlet-row mean above 0.90 (no ceiling) while canonical RH keeps its operating envelope."""
    initial_temperature = 293.15
    equilibrium = np.asarray(((0.93, 0.95), (0.96, 0.97)), dtype=np.float64)
    canonical = _schedule(T_amb=initial_temperature)
    canonical_values = canonical.values.copy()
    handoff = _build_handoff(canonical, initial_temperature=initial_temperature, equilibrium_relative_humidity=equilibrium)
    startup = handoff.metadata["boundary_handoff"]["startup_ramp"]

    assert startup["startup_target_relative_humidity"] == pytest.approx(0.94, abs=1.0e-12)
    assert startup["startup_target_relative_humidity"] > 0.90
    np.testing.assert_array_equal(canonical.values, canonical_values)
    assert handoff.metadata["relative_humidity_operational_bounds"] == [0.05, 0.85]


def test_deterministic_startup_may_exceed_canonical_humidity_ratio_without_clipping() -> None:
    """Apply canonical omega bounds only after the deterministic startup row."""
    initial_temperature = 303.15
    equilibrium = np.asarray(((0.80, 0.84), (0.87, 0.89)), dtype=np.float64)
    canonical = _schedule(T_amb=initial_temperature)
    canonical_values = canonical.values.copy()
    handoff = _build_handoff(
        canonical,
        initial_temperature=initial_temperature,
        equilibrium_relative_humidity=equilibrium,
    )
    startup = handoff.metadata["boundary_handoff"]["startup_ramp"]
    expected_target = float(np.mean(equilibrium[0]))
    expected_omega = float(
        schedule_service.relative_humidity_to_humidity_ratio(
            np.asarray([expected_target], dtype=np.float64),
            np.asarray([initial_temperature], dtype=np.float64),
            pressure=float(_FIXED["p_ref"]),
        )[0]
    )

    assert expected_omega > _FIXED["omega_max"]
    assert handoff.values[0, 2] == startup["startup_humidity_ratio_kg_per_kg"]
    assert startup["startup_humidity_ratio_kg_per_kg"] == pytest.approx(expected_omega, rel=1.0e-12)
    assert startup["startup_target_relative_humidity"] == pytest.approx(expected_target, abs=1.0e-12)
    np.testing.assert_array_equal(canonical.values, canonical_values)
    np.testing.assert_array_equal(handoff.values[2:], canonical.values[1:])
    assert np.all(handoff.values[1:, 2] <= _FIXED["omega_max"])


def _derive_startup(moisture: np.ndarray, y: np.ndarray, *, initial_temperature: float = 293.15) -> schedule_service.InitialEquilibriumStartup:
    return schedule_service.derive_initial_equilibrium_startup(
        moisture,
        y,
        initial_temperature=initial_temperature,
        source_air_temperature=initial_temperature,
        oswin_parameters=_OSWIN,
        pressure=float(_FIXED["p_ref"]),
    )


def test_startup_target_is_the_inverse_oswin_mean_of_the_inlet_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start at the inlet-row mean, not at the bed minimum minus a margin: the bed minimum lies in another row."""
    equilibrium = np.asarray(((0.80, 0.90), (0.70, 0.78)), dtype=np.float64)
    original = domain.moisture.oswin_equilibrium_relative_humidity
    calls = 0

    def tracked_inverse(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(domain.moisture, "oswin_equilibrium_relative_humidity", tracked_inverse)
    state = _derive_startup(_initial_moisture(equilibrium, initial_temperature=293.15), _y(equilibrium.shape))

    assert calls == 1
    assert (state.minimum, state.mean, state.maximum) == pytest.approx((0.80, 0.85, 0.90), abs=1.0e-12)
    assert state.cell_count == 2
    assert state.target_relative_humidity == state.mean
    assert state.target_relative_humidity > float(np.min(equilibrium))


def test_startup_target_must_lie_below_saturation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse an inlet-row mean of 1 instead of clipping it."""
    saturated = np.asarray(((1.0, 1.0), (0.9, 0.9)), dtype=np.float64)
    monkeypatch.setattr(domain.moisture, "oswin_equilibrium_relative_humidity", lambda *_args, **_kwargs: saturated)

    with pytest.raises(ValueError, match=r"must lie strictly inside \(0, 1\): got 1\.0"):
        _derive_startup(np.full((2, 2), 0.2), _y((2, 2)))


def test_startup_refuses_a_field_whose_row_zero_is_not_the_inlet() -> None:
    """Fail closed when row 0 is not the y = min row next to the inlet."""
    equilibrium = np.asarray(((0.80, 0.90), (0.70, 0.78)), dtype=np.float64)

    with pytest.raises(ValueError, match="inlet row must be grid row 0 at y = min"):
        _derive_startup(_initial_moisture(equilibrium, initial_temperature=293.15), _y(equilibrium.shape)[::-1])


@pytest.mark.parametrize(
    ("owner", "name", "message"),
    [
        (domain.moisture, "oswin_equilibrium_dry_basis_moisture", "inconsistent with the maintained modified-Oswin relation"),
        (schedule_service, "relative_humidity_to_humidity_ratio", "psychrometric round trip failed"),
    ],
    ids=("inverse_oswin", "psychrometric"),
)
def test_startup_refuses_a_failed_round_trip(monkeypatch: pytest.MonkeyPatch, owner: Any, name: str, message: str) -> None:
    """Refuse a start whose equilibrium field or start humidity ratio misses its round trip by more than the startup tolerance."""
    equilibrium = np.asarray(((0.80, 0.90), (0.70, 0.78)), dtype=np.float64)
    moisture = _initial_moisture(equilibrium, initial_temperature=293.15)
    original = getattr(owner, name)
    monkeypatch.setattr(owner, name, lambda *args, **kwargs: (1.0 + 1.0e-6) * original(*args, **kwargs))

    with pytest.raises(ValueError, match=message):
        _derive_startup(moisture, _y(equilibrium.shape))


@pytest.mark.parametrize(
    "moisture",
    [
        np.empty((1, 0), dtype=np.float64),
        np.asarray([[np.nan]], dtype=np.float64),
        np.asarray([[-0.1]], dtype=np.float64),
        np.asarray([0.2], dtype=np.float64),
    ],
    ids=("empty", "nan", "negative", "not_a_grid"),
)
def test_initial_equilibrium_startup_rejects_invalid_fields(
    moisture: np.ndarray,
) -> None:
    """Fail closed for empty, non-finite, physically invalid, and non-grid moisture fields."""
    with pytest.raises(ValueError, match="moisture"):
        _derive_startup(moisture, np.zeros_like(moisture))


@pytest.mark.parametrize(
    (
        "initial_temperature",
        "equilibrium_values",
        "expected_target",
        "expected_omega",
    ),
    [
        (293.15, ((0.75, 0.80), (0.859, 0.872)), 0.775, 0.011301991584801987),
        (288.37, ((0.70, 0.752), (0.827, 0.848)), 0.726, 0.007788855627705122),
    ],
)
def test_diagnostic_startup_cases_match_scientific_references(
    initial_temperature: float,
    equilibrium_values: tuple[tuple[float, float], tuple[float, float]],
    expected_target: float,
    expected_omega: float,
) -> None:
    """Match the two test-owned full-precision psychrometric startup references from the inlet-row mean."""
    equilibrium = np.asarray(equilibrium_values, dtype=np.float64)
    state = _derive_startup(
        _initial_moisture(equilibrium, initial_temperature=initial_temperature),
        _y(equilibrium.shape),
        initial_temperature=initial_temperature,
    )

    assert state.minimum == pytest.approx(float(np.min(equilibrium[0])))
    assert state.maximum == pytest.approx(float(np.max(equilibrium[0])))
    assert state.target_relative_humidity == pytest.approx(expected_target)
    assert state.startup_humidity_ratio == pytest.approx(expected_omega)
    derived = schedule_service.humidity_ratio_to_relative_humidity(
        np.asarray([state.startup_humidity_ratio]),
        np.asarray([initial_temperature]),
        pressure=float(_FIXED["p_ref"]),
    )
    assert derived[0] == pytest.approx(
        expected_target,
        abs=schedule_service.STARTUP_RELATIVE_HUMIDITY_TOLERANCE,
    )


def test_comsol_startup_handoff_preserves_canonical_schedule_and_rejoins_exactly() -> None:
    """Hourly knots with a 0.5 h ramp give the interval-fraction table; the handoff records the inlet-row start evidence."""
    canonical = _schedule()
    canonical_values = canonical.values.copy()
    initial_temperature, duration_h, pressure = 293.15, 0.5, float(_FIXED["p_ref"])
    equilibrium = np.asarray(((0.825, 0.852), (0.841, 0.872)), dtype=np.float64)

    handoff = _build_handoff(canonical, initial_temperature=initial_temperature, equilibrium_relative_humidity=equilibrium)
    produced = handoff.metadata["boundary_handoff"]["startup_ramp"]

    # Independent expectations: the inlet-row mean (0.8385) and its humidity ratio at T_init; the bed air is the source air.
    target = float(np.mean(equilibrium[0]))
    omega = float(schedule_service.relative_humidity_to_humidity_ratio(np.asarray([target]), np.asarray([initial_temperature]), pressure=pressure)[0])
    expected_evidence = {
        "inlet_row_equilibrium_rh_minimum": 0.825,
        "inlet_row_equilibrium_rh_mean": target,
        "inlet_row_equilibrium_rh_maximum": 0.852,
        "startup_target_relative_humidity": target,
        "startup_humidity_ratio_kg_per_kg": omega,
        "startup_source_relative_humidity": target,
    }
    assert {name: produced[name] for name in expected_evidence} == pytest.approx(expected_evidence, rel=1.0e-12, abs=0.0)
    assert produced["continuous_startup_relative_humidity_maximum"] == pytest.approx(target, rel=1.0e-12)  # heating only dries the ramp

    # The rejoin lies on the line to the first knot at the fraction duration / interval.
    rejoin = canonical_values[0] + duration_h / 1.0 * (canonical_values[1] - canonical_values[0])
    rejoin[0] = duration_h
    start = np.asarray((0.0, initial_temperature, produced["startup_humidity_ratio_kg_per_kg"]), dtype=np.float64)
    expected_table = np.concatenate((start[np.newaxis, :], rejoin[np.newaxis, :], canonical_values[1:]), axis=0)
    expected_handoff = {
        "representation": "comsol_linear_interpolation_table",
        "startup_ramp": {
            "policy_id": "coupled_temperature_humidity_equilibrium_inlet_row_mean",
            "enabled": True,
            "duration_h": duration_h,
            "temperature_start_policy": "use_initial_temperature_exactly",
            "humidity_start_policy": "mean_initial_equilibrium_rh_of_inlet_cell_row",
            "relative_humidity_policy": "derive_from_T_in_bc_and_omega_in_bc",
            "initial_temperature_K": initial_temperature,
            "inlet_row_equilibrium_rh_minimum": produced["inlet_row_equilibrium_rh_minimum"],
            "inlet_row_equilibrium_rh_mean": produced["inlet_row_equilibrium_rh_mean"],
            "inlet_row_equilibrium_rh_maximum": produced["inlet_row_equilibrium_rh_maximum"],
            "inlet_row_cell_count": 2,
            "startup_target_relative_humidity": produced["startup_target_relative_humidity"],
            "startup_humidity_ratio_kg_per_kg": produced["startup_humidity_ratio_kg_per_kg"],
            "startup_source_relative_humidity": produced["startup_source_relative_humidity"],
            "continuous_startup_relative_humidity_minimum": produced["continuous_startup_relative_humidity_minimum"],
            "continuous_startup_relative_humidity_maximum": produced["continuous_startup_relative_humidity_maximum"],
            "relative_humidity_tolerance": 1.0e-12,
            "canonical_rejoin_time_h": duration_h,
            "canonical_rejoin_temperature_K": float(rejoin[1]),
            "canonical_rejoin_humidity_ratio_kg_per_kg": float(rejoin[2]),
            "pressure_convention": {"name": "p_ref", "value": pressure, "unit": "Pa", "owner": "package_fixed"},
            "rejoin_policy": "linearly_interpolate_both_primitives_to_unchanged_canonical_state",
        },
        "canonical_regular_grid": {"start_h": 0.0, "stop_h": _REGULAR_TIMES[-1], "interval_h": 1.0, "node_count": len(_REGULAR_TIMES)},
        "canonical_start_row": canonical_values[0].tolist(),
        "rejoin_row": rejoin.tolist(),
        "regular_output_time_policy": "common.time.regular_times_unchanged",
    }

    np.testing.assert_array_equal(canonical.values, canonical_values)
    np.testing.assert_array_equal(handoff.values, expected_table)
    assert json.dumps(handoff.metadata["boundary_handoff"]) == json.dumps(expected_handoff)

    representative_times = np.asarray([duration_h, 1.0, 1.5, 17.25, _REGULAR_TIMES[-1] - 0.5])
    for column in (1, 2):
        original = np.interp(representative_times, canonical.values[:, 0], canonical.values[:, column])
        transformed = np.interp(representative_times, handoff.values[:, 0], handoff.values[:, column])
        np.testing.assert_allclose(transformed, original, rtol=0.0, atol=2.0e-15)


def _shift_start(startup: dict[str, Any]) -> None:
    """Move the recorded inlet-row mean and start RH together, inside the recorded row range, away from the table's start row."""
    startup["inlet_row_equilibrium_rh_mean"] += 0.001
    startup["startup_target_relative_humidity"] += 0.001


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (lambda startup: startup.update(inlet_row_equilibrium_rh_mean=startup["inlet_row_equilibrium_rh_mean"] + 0.01), "inlet-row equilibrium-mean"),
        (_shift_start, "inlet-row equilibrium-mean, round-trip"),
        (lambda startup: startup.update(initial_equilibrium_rh_dry_margin=0.05), "current inlet-row startup contract.*regenerate"),
        (lambda startup: startup.update(max_relative_humidity=0.9), "current inlet-row startup contract.*regenerate"),
    ],
    ids=("inlet_row_mean", "start_rh_round_trip", "removed_margin", "removed_ceiling"),
)
def test_handoff_validator_accepts_produced_startup_evidence_and_refuses_tampered_or_earlier_contract_evidence(
    tamper: Callable[[dict[str, Any]], object], message: str
) -> None:
    """Accept the produced evidence and refuse tampered or earlier-contract startup evidence.

    Refused are a mean that is not the start RH, a start RH that the table's start row does not reproduce
    psychrometrically, and either policy field of the earlier startup contract.
    """
    handoff = _build_handoff(_schedule())
    _validate(handoff)
    tampered = copy.deepcopy(handoff.metadata)
    tamper(tampered["boundary_handoff"]["startup_ramp"])
    with pytest.raises(ValueError, match=message):
        _validate(handoff, tampered)


@pytest.mark.parametrize("extrema", [(0.0, 0.5), (0.2, 1.0 + 1.0e-9)], ids=("zero", "above_saturation"))
def test_handoff_validator_refuses_a_continuous_relative_humidity_outside_the_physical_bound(
    monkeypatch: pytest.MonkeyPatch, extrema: tuple[float, float]
) -> None:
    """Refuse a table whose continuous derived RH, on the ramp or later, leaves (0, 1]; the bound is physical, not configured.

    Heater-only feasibility already keeps a valid table inside the bound, so the derived extrema are replaced.
    """
    handoff = _build_handoff(_schedule())
    monkeypatch.setattr(schedule_service, "derived_relative_humidity_extrema", lambda *_args, **_kwargs: extrema)

    with pytest.raises(ValueError, match="physical humidity constraints"):
        _validate(handoff)


def test_comsol_startup_ramp_interpolates_temperature_and_humidity_ratio_linearly() -> None:
    """Derive nonlinear RH only after linearly interpolating both primitives."""
    canonical_values = np.asarray(
        (
            (0.0, 302.0, 0.008),
            (1.0, 310.0, 0.010),
            (2.0, 308.0, 0.009),
        ),
        dtype=np.float64,
    )
    canonical = _simple_canonical(canonical_values)
    handoff = _build_handoff(
        canonical,
        initial_temperature=298.0,
        equilibrium_relative_humidity=np.asarray(((0.70, 0.73), (0.75, 0.72))),
    )

    np.testing.assert_array_equal(handoff.values[:, 0], (0.0, 0.5, 1.0, 2.0))
    ramp_start = handoff.values[0]
    ramp_end = handoff.values[1]
    midpoint_temperature = np.interp(0.25, handoff.values[:, 0], handoff.values[:, 1])
    midpoint_humidity_ratio = np.interp(0.25, handoff.values[:, 0], handoff.values[:, 2])
    assert midpoint_temperature == ramp_start[1] + 0.5 * (ramp_end[1] - ramp_start[1])
    assert midpoint_humidity_ratio == ramp_start[2] + 0.5 * (ramp_end[2] - ramp_start[2])
    assert ramp_end[1] == 306.0
    assert ramp_end[2] == canonical_values[0, 2] + 0.5 * (canonical_values[1, 2] - canonical_values[0, 2])

    midpoint_phi = schedule_service.humidity_ratio_to_relative_humidity(
        np.asarray([midpoint_humidity_ratio]),
        np.asarray([midpoint_temperature]),
        pressure=float(_FIXED["p_ref"]),
    )[0]
    endpoint_phi = schedule_service.humidity_ratio_to_relative_humidity(
        np.asarray((ramp_start[2], ramp_end[2])),
        np.asarray((ramp_start[1], ramp_end[1])),
        pressure=float(_FIXED["p_ref"]),
    )
    independently_interpolated_phi = 0.5 * (endpoint_phi[0] + endpoint_phi[1])
    assert midpoint_phi != independently_interpolated_phi
    assert handoff.values.shape[1] == 3


_KNOT_ROWS = np.asarray(((0.0, 302.0, 0.008), (1.0, 310.0, 0.010), (2.0, 308.0, 0.009), (3.0, 307.0, 0.0085)), dtype=np.float64)


@pytest.mark.parametrize(("duration_h", "nodes"), [(1.0, (0.0, 1.0, 2.0, 3.0)), (1.5, (0.0, 1.5, 2.0, 3.0))])
def test_startup_ramp_on_or_past_a_knot_replaces_it_and_rejoins_the_knot_schedule(duration_h: float, nodes: tuple[float, ...]) -> None:
    """Write a rejoin on a knot once and drop knots inside the ramp while recording them for validation."""
    handoff = _build_handoff(
        _simple_canonical(_KNOT_ROWS),
        initial_temperature=298.0,
        equilibrium_relative_humidity=np.asarray(((0.70, 0.73), (0.75, 0.72))),
        duration_h=duration_h,
    )

    np.testing.assert_array_equal(handoff.values[:, 0], nodes)
    knot_schedule = domain.time_axis.PiecewiseLinearSchedule(_KNOT_ROWS[:, 0], _KNOT_ROWS[:, 1:])
    np.testing.assert_array_equal(handoff.values[1, 1:], knot_schedule.at(duration_h))
    np.testing.assert_array_equal(handoff.values[2:], _KNOT_ROWS[2:])
    evidence = handoff.metadata["boundary_handoff"]
    assert evidence["ramp_replaced_canonical_rows"] == [_KNOT_ROWS[1].tolist()]
    corrupt = copy.deepcopy(handoff.metadata)
    corrupt["boundary_handoff"]["ramp_replaced_canonical_rows"][0][1] += 1.0
    with pytest.raises(ValueError, match="rejoin node"):
        schedule_service.validate_comsol_boundary_schedule(
            handoff.values,
            regular_times=_KNOT_ROWS[:, 0],
            startup_ramp=_policy(duration_h=duration_h),
            initial_temperature=298.0,
            source_air_temperature=298.0,
            pressure=float(_FIXED["p_ref"]),
            metadata=corrupt,
        )


def test_startup_ramp_ending_just_before_a_knot_keeps_that_knot() -> None:
    """Replace a knot only when it is the rejoin time within float64 roundoff, however close it follows the rejoin."""
    handoff = _build_handoff(
        _simple_canonical(_KNOT_ROWS),
        initial_temperature=298.0,
        equilibrium_relative_humidity=np.asarray(((0.70, 0.73), (0.75, 0.72))),
        duration_h=0.9999995,
    )

    np.testing.assert_array_equal(handoff.values[:, 0], (0.0, 0.9999995, 1.0, 2.0, 3.0))
    np.testing.assert_array_equal(handoff.values[2:], _KNOT_ROWS[1:])
    assert "ramp_replaced_canonical_rows" not in handoff.metadata["boundary_handoff"]


def test_decimal_knot_grid_through_a_week_is_admitted() -> None:
    """Admit a 0.3 h knot grid through 168 h in sampling and handoff validation despite float64 timestamp roundoff."""
    knots = [0.3 * index for index in range(561)]
    canonical = schedule_service.generate_schedule(_values(), {"regular_times": knots, "interval": 0.3}, _FIXED, seeds=_SEEDS)

    handoff = _build_handoff(canonical)

    np.testing.assert_array_equal(handoff.values[:, 0], [0.0, 0.5, *knots[2:]])


def test_quarter_hour_output_keeps_hourly_knot_table_and_declares_its_own_grid() -> None:
    """Admit a 0.25 h output grid inside hourly knots without adding schedule rows."""
    output_times = [0.25 * index for index in range(4 * int(_REGULAR_TIMES[-1]) + 1)]
    handoff = _build_handoff(_schedule(), output_time_contract={"regular_times": output_times, "interval": 0.25})

    np.testing.assert_array_equal(handoff.values[:, 0], [0.0, 0.5, *_REGULAR_TIMES[1:]])
    evidence = handoff.metadata["boundary_handoff"]
    assert evidence["regular_output_time_policy"] == schedule_service.SEPARATE_OUTPUT_TIME_POLICY
    assert evidence["regular_output_grid"] == {"start_h": 0.0, "stop_h": _REGULAR_TIMES[-1], "interval_h": 0.25, "node_count": len(output_times)}
    assert evidence["canonical_regular_grid"]["interval_h"] == 1.0
    np.testing.assert_array_equal(schedule_service.regular_output_times(evidence, np.asarray(_REGULAR_TIMES)), output_times)


@pytest.mark.parametrize(
    ("duration_h", "output_interval", "output_count", "message"),
    [
        (3.0, 0.25, 13, "end before the schedule knot stop"),
        (0.5, 0.25, 14, "inside the schedule knot support"),
        (0.5, 1.00000025, 4, "inside the schedule knot support"),  # 7.5e-7 h past the last knot: more than roundoff
    ],
)
def test_comsol_handoff_refuses_ramp_or_output_beyond_the_knot_support(
    duration_h: float, output_interval: float, output_count: int, message: str
) -> None:
    """Refuse a ramp that does not end before the last knot and an output grid past the knots by more than roundoff."""
    output_times = [output_interval * index for index in range(output_count)]
    with pytest.raises(ValueError, match=message):
        _build_handoff(
            _simple_canonical(_KNOT_ROWS),
            initial_temperature=298.0,
            equilibrium_relative_humidity=np.asarray(((0.70, 0.73), (0.75, 0.72))),
            duration_h=duration_h,
            output_time_contract={"regular_times": output_times, "interval": output_interval},
        )


def test_continuous_derived_relative_humidity_detects_interval_interior_extremum() -> None:
    """Evaluate the nonlinear RH extremum after linear primitive interpolation."""
    temperature = np.asarray((306.0, 296.0), dtype=np.float64)
    humidity_ratio = np.asarray((0.011, 0.006), dtype=np.float64)

    minimum, maximum = schedule_service.derived_relative_humidity_extrema(
        temperature,
        humidity_ratio,
        pressure=float(_FIXED["p_ref"]),
    )
    endpoint_phi = schedule_service.humidity_ratio_to_relative_humidity(
        humidity_ratio,
        temperature,
        pressure=float(_FIXED["p_ref"]),
    )

    assert minimum == pytest.approx(float(np.min(endpoint_phi)))
    assert maximum > float(np.max(endpoint_phi))
    assert maximum == pytest.approx(0.3652169067)


def test_disabled_comsol_startup_handoff_is_semantically_canonical() -> None:
    """Leave canonical schedule values unchanged when startup is disabled."""
    canonical = _schedule()
    handoff = _build_handoff(canonical, enabled=False)

    np.testing.assert_array_equal(handoff.values, canonical.values)


def test_comsol_startup_handoff_rejects_invalid_physical_state() -> None:
    """Reject invalid primitive startup temperature before field derivation."""
    canonical = _schedule()
    with pytest.raises(ValueError, match="physically positive"):
        schedule_service.build_comsol_boundary_schedule(
            canonical,
            _policy(),
            initial_temperature=-1.0,
            source_air_temperature=293.15,
            initial_dry_basis_moisture=np.asarray([[0.2]]),
            bed_y_coordinates=np.zeros((1, 1)),
            oswin_parameters=_OSWIN,
            pressure=float(_FIXED["p_ref"]),
        )


def test_comsol_startup_handoff_uses_cold_initial_equilibrium_state() -> None:
    """Begin at the exact cold bed temperature and the humidity ratio of the inlet-row mean equilibrium RH."""
    initial_temperature = 288.7
    canonical = _schedule(
        T_in_base=308.15,
        T_in_amp=0.0,
        omega_in_base=0.010625,
        omega_in_amp=0.0,
        T_amb=initial_temperature,
    )
    equilibrium = np.asarray(((0.825, 0.852), (0.841, 0.872)))
    handoff = _build_handoff(
        canonical,
        initial_temperature=initial_temperature,
        equilibrium_relative_humidity=equilibrium,
    )

    startup = handoff.metadata["boundary_handoff"]["startup_ramp"]
    expected_target = float(np.mean(equilibrium[0]))
    expected_omega = schedule_service.relative_humidity_to_humidity_ratio(
        np.asarray([expected_target]),
        np.asarray([initial_temperature]),
        pressure=float(_FIXED["p_ref"]),
    )[0]
    assert initial_temperature < _FIXED["T_in_min"]
    assert handoff.values[0, 1] == initial_temperature
    assert handoff.values[0, 2] == startup["startup_humidity_ratio_kg_per_kg"]
    assert startup["policy_id"] == schedule_service.STARTUP_POLICY_ID
    assert startup["inlet_row_equilibrium_rh_minimum"] == pytest.approx(float(np.min(equilibrium[0])))
    assert startup["inlet_row_equilibrium_rh_maximum"] == pytest.approx(float(np.max(equilibrium[0])))
    assert startup["startup_target_relative_humidity"] == pytest.approx(expected_target, abs=1.0e-12)
    assert startup["startup_humidity_ratio_kg_per_kg"] == pytest.approx(expected_omega, rel=1.0e-12)


def test_comsol_startup_handoff_rejects_supersaturated_source_air() -> None:
    """Refuse a start humidity ratio that would supersaturate the cooler source air under heater-only operation."""
    canonical = _simple_canonical(
        np.asarray(
            (
                (0.0, 305.0, 0.008),
                (1.0, 306.0, 0.008),
                (2.0, 307.0, 0.008),
            ),
            dtype=np.float64,
        )
    )

    with pytest.raises(ValueError, match="source-air temperature"):
        _build_handoff(
            canonical,
            initial_temperature=303.15,
            source_air_temperature=293.15,
            equilibrium_relative_humidity=np.asarray(((0.85, 0.87), (0.89, 0.90)), dtype=np.float64),
        )


def test_comsol_startup_handoff_rejects_source_air_hotter_than_inlet() -> None:
    """Fail closed instead of violating the heater-only source-air contract."""
    with pytest.raises(ValueError, match="heater-only"):
        _build_handoff(
            _schedule(),
            initial_temperature=293.15,
            source_air_temperature=294.15,
        )


@pytest.mark.parametrize(
    ("column", "invalid_value"),
    [
        (1, 289.15),
        (2, 0.015),
    ],
)
def test_comsol_handoff_rejects_operational_rejoin_violation(
    column: int,
    invalid_value: float,
) -> None:
    """Keep authored operational envelopes on the rejoin and regular nodes."""
    canonical = _schedule()
    handoff = _build_handoff(
        canonical,
        initial_temperature=288.15,
        equilibrium_relative_humidity=np.asarray(((0.825, 0.84), (0.85, 0.83))),
    )
    invalid = handoff.values.copy()
    invalid[1, column] = invalid_value

    with pytest.raises(ValueError, match=r"invalid|constraints"):
        schedule_service.validate_comsol_boundary_schedule(
            invalid,
            regular_times=np.asarray(_TIME["regular_times"], dtype=np.float64),
            startup_ramp=_policy(),
            initial_temperature=288.15,
            source_air_temperature=288.15,
            pressure=float(_FIXED["p_ref"]),
            metadata=handoff.metadata,
        )


def test_widened_symmetric_amplitude_produces_unclipped_low_temperature_tail() -> None:
    """Retain exact amplitude semantics while permitting a feasible deep excursion."""
    result = _schedule(T_in_base=303.15, T_in_amp=8.0)

    assert np.min(result.values[:, 1]) == pytest.approx(295.15)
    assert np.mean(result.values[:, 1]) == pytest.approx(303.15, abs=2.0e-13)
    assert np.max(np.abs(result.values[:, 1] - 303.15)) == pytest.approx(8.0)
    assert result.diagnostics["schedule_rejection_count"] == 0


def test_whole_schedule_is_rejected_when_exact_amplitude_cannot_be_safe() -> None:
    """Reject every unsafe candidate instead of clipping its temperature nodes."""
    with pytest.raises(ValueError, match="No feasible complete heater-only schedule"):
        _schedule(T_in_base=303.15, T_in_amp=13.5)


@pytest.mark.parametrize("correlation", [-0.7, 0.0, 0.65])
def test_positive_amplitudes_and_correlation_are_exact(correlation: float) -> None:
    """Protect exact means, amplitudes, and discrete-node Pearson correlation."""
    result = _schedule(**{"schedule.corr": correlation})
    temperature = result.values[:, 1]
    humidity_ratio = result.values[:, 2]

    assert np.mean(temperature) == pytest.approx(308.15, abs=2.0e-13)
    assert np.mean(humidity_ratio) == pytest.approx(0.0075, abs=2.0e-15)
    assert np.max(np.abs(temperature - 308.15)) == pytest.approx(2.5, abs=2.0e-13)
    assert np.max(np.abs(humidity_ratio - 0.0075)) == pytest.approx(0.001, abs=2.0e-15)
    assert result.diagnostics["T_in_amp_realization_ratio"] == pytest.approx(1.0, abs=2.0e-13)
    assert result.diagnostics["omega_in_amp_realization_ratio"] == pytest.approx(1.0, abs=2.0e-13)
    assert result.diagnostics["realized_T_omega_correlation"] == pytest.approx(correlation, abs=2.0e-12)
    correlation_error = result.diagnostics["absolute_T_omega_correlation_error"]
    assert correlation_error is not None
    assert correlation_error <= schedule_service.CORRELATION_TOLERANCE


@pytest.mark.parametrize(
    ("amplitude", "base", "column", "name"),
    [("T_in_amp", "T_in_base", 1, "T_in_bc"), ("omega_in_amp", "omega_in_base", 2, "omega_in_bc")],
    ids=["temperature", "humidity"],
)
def test_zero_amplitude_is_exactly_constant_and_correlation_is_not_applicable(amplitude: str, base: str, column: int, name: str) -> None:
    """Protect intentional zero variance without fabricated correlation.

    Only an exactly constant series makes a Pearson coefficient not applicable; 49 nodes of 308.15 K center to exact
    zeros only in the second centering pass, so the temperature case also protects that pass.
    """
    result = _schedule(**{amplitude: 0.0})

    np.testing.assert_array_equal(result.values[:, column], np.full(len(_REGULAR_TIMES), _values()[base]))
    assert result.diagnostics[f"constant_{name}"] is True
    assert result.diagnostics[f"lag1_autocorrelation_{name}"] is None
    assert result.diagnostics["realized_T_omega_correlation"] is None
    assert result.diagnostics["absolute_T_omega_correlation_error"] is None
    assert result.diagnostics[f"{amplitude}_realization_ratio"] is None


@pytest.mark.parametrize(("amplitude", "value"), [("T_in_amp", 2.0**-20), ("omega_in_amp", 2.0**-58)], ids=["temperature", "humidity"])
def test_a_small_positive_amplitude_realizes_the_correlation_within_its_float_resolution(amplitude: str, value: float) -> None:
    """Generate a probe-grid amplitude that raised RuntimeError while the other amplitude is positive.

    Rounding each realized node to float64 moves the Pearson coefficient by at most spacing(max|x|) / std(x) per signal,
    which the check admits on top of CORRELATION_TOLERANCE. The humidity value's centered norms multiply to less than
    machine epsilon, which the coefficient reported as not applicable before.
    """
    result = _schedule(**{amplitude: value})
    realized = result.diagnostics["realized_T_omega_correlation"]

    assert realized is not None
    signals = (result.values[:, 1], result.values[:, 2])
    rounding = sum(float(np.spacing(np.max(np.abs(signal))) / np.std(signal - np.mean(signal))) for signal in signals)
    assert abs(realized - _values()["schedule.corr"]) <= schedule_service.CORRELATION_TOLERANCE + rounding


def test_a_wrong_realized_correlation_is_refused_at_the_smallest_physical_amplitudes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse a realized correlation 1e-9 off schedule.corr at 0.01 K and 1e-6 kg/kg, whose rounding bound is about 1e-11."""
    construct = schedule_service._correlated_latents

    def shifted(shared: np.ndarray, independent: np.ndarray, *, correlation: float) -> tuple[np.ndarray, np.ndarray, dict[str, float | str | None]]:
        return construct(shared, independent, correlation=correlation + 1.0e-9)

    monkeypatch.setattr(schedule_service, "_correlated_latents", shifted)
    with pytest.raises(RuntimeError, match=r"realized T-omega correlation does not equal schedule\.corr"):
        _schedule(T_in_amp=0.01, omega_in_amp=1.0e-6)


@pytest.mark.parametrize("spacings", [0.25, 1.0], ids=["below-the-float-resolution", "one-float-spacing"])
@pytest.mark.parametrize(
    ("amplitude", "base", "other"),
    [("T_in_amp", "T_in_base", "omega_in_amp"), ("omega_in_amp", "omega_in_base", "T_in_amp")],
    ids=["temperature", "humidity"],
)
def test_an_amplitude_below_the_float_resolution_of_its_base_is_refused_before_drawing(
    amplitude: str, base: str, other: str, spacings: float
) -> None:
    """Refuse with ValueError, not the numerical contract's RuntimeError, an amplitude that rounds to its base; one spacing generates.

    The other amplitude is zero, so no T-omega correlation applies to the generated case.
    """
    values = {amplitude: spacings * float(np.spacing(_values()[base])), other: 0.0}
    if spacings == 1.0:
        assert _schedule(**values).diagnostics[f"{amplitude}_realization_ratio"] == 1.0
    else:
        with pytest.raises(ValueError, match=rf"{amplitude}=.* lies below the float64 resolution of {base}="):
            _schedule(**values)


def test_grid_resolution_guards_smooth_and_event_scales() -> None:
    """Reject under-resolved smooth, event-edge, and duration features."""
    distinct = {"schedule.event_duration_rel": 0.15}  # three distinct scales, so a diagnostic reported under another scale's name fails
    result = _schedule(**distinct)
    values = _values(**distinct)
    intervals = len(_REGULAR_TIMES) - 1
    assert result.diagnostics["smooth_scale_intervals"] == pytest.approx(values["schedule.timescale_rel"] * intervals)
    assert result.diagnostics["minimum_event_width_intervals"] == pytest.approx(values["schedule.event_width_rel"] * intervals)
    assert result.diagnostics["event_duration_intervals"] == pytest.approx(values["schedule.event_duration_rel"] * intervals)

    for name, value, match in (
        ("schedule.timescale_rel", 0.02, "timescale_rel"),
        ("schedule.event_width_rel", 0.005, "event_width_rel"),
        ("schedule.event_duration_rel", 0.02, "event_duration_rel"),
    ):
        with pytest.raises(ValueError, match=match):
            _schedule(**{name: value})


def test_authored_temporal_supports_must_resolve_on_the_grid() -> None:
    """Reject an authored fast tail below the canonical interval requirements."""
    supports: dict[str, dict[str, Any]] = {
        "schedule.timescale_rel": {
            "lower": 0.05,
            "upper": 0.18,
            "ood": [{"lower": 0.024, "upper": 0.036}],
        },
        "schedule.event_width_rel": {
            "lower": 0.02,
            "upper": 0.04,
            "ood": [{"lower": 0.012, "upper": 0.016}],
        },
        "schedule.event_duration_rel": {
            "lower": 0.08,
            "upper": 0.16,
            "ood": [{"lower": 0.04, "upper": 0.06}],
        },
    }
    schedule_service.validate_temporal_support_resolution(supports, _LONG_TIME)
    supports["schedule.event_width_rel"]["ood"][0]["lower"] = 0.005
    with pytest.raises(ValueError, match="event_width_rel ood"):
        schedule_service.validate_temporal_support_resolution(supports, _LONG_TIME)


_DURATION = "schedule.event_duration_rel"
_WIDTH = "schedule.event_width_rel"
_WEIGHTS = "schedule.component_weights"
_ABOVE_THE_EDGE = 1.0 + 5.0e-13  # inside the replay's former 1e-12 relative slack


def _operation_edges(config: Any, background: dict[str, float]) -> dict[str, tuple[float, float]]:
    """Return the conditional interval that the operation chain offers each parameter of case 1 under ``background``."""
    scientific = config.scientific_values
    values = sampling_service.sample_case(config, 1, intervention=background or None).values
    offered: dict[str, tuple[float, float]] = {}

    def choose(name: str, lower: float, upper: float) -> float:
        offered[name] = (lower, upper)
        return float(values[name])

    sampling_service._condition_operation_values(
        {}, choose=choose, bounds=scientific["material"]["parameter_registry"], fixed=scientific["scientific_fixed_values"]
    )
    return offered


def _admitted_and_generated(config: Any, intervention: dict[str, Any], destination: Path) -> None:
    """Generate the case input of case 1 under ``intervention`` and check that it carries the intervened values."""
    bundle = generation.cases.case.generate_case_input_bundle(config, 1, destination, intervention=intervention)
    assert {name: bundle.case_payload["sampled_values"][name] for name in intervention} == intervention


@pytest.mark.parametrize("factor", [1.0, _ABOVE_THE_EDGE], ids=["exact-half", "above-the-half"])
def test_the_replay_holds_the_event_width_to_half_the_duration_as_the_schedule_generator_does(
    generation_config_factory: Any, tmp_path: Path, factor: float
) -> None:
    # Decision 250 (10) a: the replay's slack admitted a width just above half the duration, which
    # validate_temporal_resolution always refuses at input preparation; the replay now runs that check itself.
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=2)
    registry = config.scientific_values["material"]["parameter_registry"]
    duration = max(float(registry[_DURATION]["lower"]), 2.0 * float(registry[_WIDTH]["lower"]))
    intervention = {_DURATION: duration, _WIDTH: 0.5 * duration * factor}
    if factor == 1.0:
        _admitted_and_generated(config, intervention, tmp_path / "case")
    else:
        with pytest.raises(sampling_service.InfeasibleInterventionError, match="at least twice the transition width"):
            sampling_service.sample_case(config, 1, intervention=intervention)


def test_the_replay_checks_the_temporal_resolution_on_the_knot_clock(generation_config_factory: Any) -> None:
    # With separate clocks only common.schedule_time decides: a width that both hourly clocks resolve is refused once the
    # knots alone are two-hourly, and the refusal chains the generator's own ValueError.
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=2)
    scientific = config.scientific_values
    intervention = {_WIDTH: float(scientific["material"]["parameter_registry"][_WIDTH]["lower"])}
    sampling_service.sample_case(config, 1, intervention=intervention)
    knots = scientific["schedule_time"]
    scientific["schedule_time"] = {**knots, "interval": 2.0 * float(knots["interval"]), "regular_times": knots["regular_times"][::2]}
    with pytest.raises(sampling_service.InfeasibleInterventionError, match="event_width_rel resolves below") as refusal:
        sampling_service.sample_case(config, 1, intervention=intervention)
    assert type(refusal.value.__cause__) is ValueError


@pytest.mark.parametrize("excess", [0.0, 5.0e-10], ids=["unit-sum", "above-the-unit-sum"])
def test_the_replay_holds_the_component_weights_to_the_schedule_generator_simplex(
    generation_config_factory: Any, tmp_path: Path, excess: float
) -> None:
    # The replay summed the weights to one within 1e-9 while the generator allows 1e-12; both now run the generator's check.
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=2)
    intervention = {_WEIGHTS: {"smooth": 0.5, "event": 0.25, "trend": 0.25 + excess}}
    if excess == 0.0:
        _admitted_and_generated(config, intervention, tmp_path / "case")
    else:
        with pytest.raises(sampling_service.InfeasibleInterventionError, match="sum to one") as refusal:
            sampling_service.sample_case(config, 1, intervention=intervention)
        assert type(refusal.value.__cause__) is ValueError


@pytest.mark.parametrize("factor", [1.0, _ABOVE_THE_EDGE], ids=["exact-edge", "above-the-edge"])
@pytest.mark.parametrize(
    ("amplitude", "base", "base_edge"),
    [("T_in_amp", "T_in_base", "upper"), ("omega_in_amp", "omega_in_base", "lower")],
    ids=["temperature", "humidity"],
)
def test_the_replay_compares_the_amplitude_edges_exactly(
    generation_config_factory: Any, tmp_path: Path, amplitude: str, base: str, base_edge: str, factor: float
) -> None:
    # Decision 250 (10) a: an amplitude within the slack above its envelope edge could be refused by the schedule generator's
    # exact per-attempt check. A temperature base at its registry upper makes T_in_max bind the temperature amplitude; a
    # humidity base at its registry lower makes omega_min bind the humidity amplitude.
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=2)
    registry = config.scientific_values["material"]["parameter_registry"]
    background = {base: float(registry[base][base_edge])}
    edge = _operation_edges(config, background)[amplitude][1]
    assert edge < float(registry[amplitude]["upper"])  # a conditional edge, not the registry support
    intervention = {**background, amplitude: edge * factor}
    if factor == 1.0:
        _admitted_and_generated(config, intervention, tmp_path / "case")
    else:
        with pytest.raises(sampling_service.InfeasibleInterventionError, match=rf"{amplitude}=.* lies outside its conditional support"):
            sampling_service.sample_case(config, 1, intervention=intervention)


def test_the_replay_refuses_an_amplitude_below_the_float_resolution_of_its_base(generation_config_factory: Any) -> None:
    # Inside its conditional support, T_in_amp = 1e-15 leaves T_in_base unchanged in float64; the replay runs the
    # generator's own refusal on the merged values and chains its ValueError.
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=2)
    with pytest.raises(sampling_service.InfeasibleInterventionError, match=r"T_in_amp=.* lies below the float64 resolution of T_in_base") as refusal:
        sampling_service.sample_case(config, 1, intervention={"T_in_amp": 1.0e-15})
    assert type(refusal.value.__cause__) is ValueError
