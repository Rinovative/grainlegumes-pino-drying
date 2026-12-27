"""Inlet pressure profile at a drawn steepness: the random form of the natural range, the sawtooth outside it, and the tilt bound.

Responsibilities:
  - Check that the solved inlet row of either form meets the drawn steepness, keeps its mean at the Darcy base pressure and records its QA fields
  - Check that both forms are flat at the side walls, that the random form has the drawn Gaussian correlation length, and that the
    sawtooth is the smoothed, wall-mirrored wave of its recorded ducts
  - Check that a published case rebuilds its inlet row from its record, and that the inlet stream moves no other field
  - Check that the plan view of the notebook draws both forms of the same test points at one steepness
  - Check that sampling and interventions keep the tilt within half the drawn steepness, that the replay and the generator
    compare its bound exactly, and that zero steepness gives a flat row
  - Check the refusals of a non-positive row and of a sawtooth without steepness as infeasible draws, and of a non-finite row and of
    values outside their structural domain as plain errors

Design principles:
  - The row tests call the generator on a test-owned 401-node inlet row; the sampling tests resolve a compact layered campaign
  - The reference sawtooth is built from its definition by numerical convolution, never from the cosine series of the generator

This module does NOT:
  - Run COMSOL or judge the physical admissibility of a steepness
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from support.generation_fixtures import lentil_generation_config

from src import common, generation
from src.analysis.generation_inputs.plots import generation_input_plot_boundaries as boundary_plots
from src.generation.cases import generation_cases_fields as fields
from src.generation.cases import generation_cases_sampling as sampling
from src.generation.cases import generation_cases_seeding as seeding

if TYPE_CHECKING:
    from pathlib import Path

_LENGTH_X = 1.2
_LENGTH_Y = 0.25
_X_GRID = np.meshgrid(np.linspace(0.0, _LENGTH_X, 401), np.linspace(0.0, _LENGTH_Y, 3))[0]
_FORM = "pressure_bc.form"
_LENGTH = "pressure_bc.correlation_length"
_STEEPNESS = "pressure_bc.steepness"
_TILT = "pressure_bc.linear_amp"
_BASE_VALUES: dict[str, Any] = {
    "airflow.superficial_velocity": 0.14,
    "kappa_mean": 4.0e-9,
    _STEEPNESS: 0.45,
    _TILT: 0.02,
    _FORM: "random",
    _LENGTH: 0.1,
}


def _row(**overrides: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the generated inlet row and its record for the base values with overrides."""
    values = {**_BASE_VALUES, **overrides}
    field, record = fields._pressure_boundary(_X_GRID, length_x=_LENGTH_X, length_y=_LENGTH_Y, values=values, random=np.random.default_rng(3))
    return field[0], record


def _shape(x_axis: np.ndarray, *, seed: int, **overrides: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the unscaled inlet shape of one form and the numbers it records."""
    return fields._inlet_shape(x_axis, length_x=_LENGTH_X, values={**_BASE_VALUES, **overrides}, random=np.random.default_rng(seed))


@pytest.mark.parametrize("form", ["random", "sawtooth"])
def test_the_solved_row_meets_the_drawn_steepness_with_its_mean_at_the_base_pressure(form: str) -> None:
    """The base is the Darcy loss U mu L / kappa of the bed; at 0.14 m/s, 0.25 m and 4e-9 m2 this is 161.9 Pa."""
    row, record = _row(**{_FORM: form})
    assert record["base"] == pytest.approx(0.14 * 1.85075e-5 * 0.25 / 4.0e-9, rel=1e-4)
    assert float(np.mean(row)) == pytest.approx(record["base"], rel=1e-12)
    assert (record["form"], record["steepness_drawn"]) == (form, 0.45)
    assert record["steepness_realised"] == pytest.approx(0.45, rel=1e-9)
    slopes = np.gradient(row, _X_GRID[0]) / np.mean(row)
    assert float(np.max(np.abs(slopes))) == pytest.approx(0.45, rel=1e-9)
    # The shape is scaled from a steepest slope of 1, so its scale is the steepest slope of the row without that of the tilt, 2 a / L_x.
    assert record["shape_scale"] == pytest.approx(float(np.max(np.abs(slopes - 2.0 * 0.02 / _LENGTH_X))), rel=1e-9)
    assert record["depth"] == pytest.approx(1.0 - float(np.min(row)) / float(np.mean(row)), rel=1e-12)


@pytest.mark.parametrize("form", ["random", "sawtooth"])
def test_both_forms_are_flat_at_the_side_walls(form: str) -> None:
    step = 1.0e-3
    probes = np.array([-step, step, _LENGTH_X - step, _LENGTH_X + step, 0.3, 0.7])
    shape, _record = _shape(probes, seed=1, **{_FORM: form})
    assert (shape[0], shape[2]) == pytest.approx((shape[1], shape[3]), rel=1e-9)
    assert float(np.ptp(shape)) > 0.1


def test_the_random_form_has_the_drawn_gaussian_correlation_length() -> None:
    """Away from the walls the shapes correlate as exp(-r^2 / (2 l^2)) over the distance r, less the share of the mean that a shape leaves out."""
    length = 0.03
    axis = 0.5 * _LENGTH_X + length * np.arange(3)
    draws = np.array([_shape(axis, seed=seed, **{_LENGTH: length})[0] for seed in range(4000)])
    correlation = np.corrcoef(draws, rowvar=False)[0]
    mean_share = math.sqrt(math.pi / 2.0) * length / _LENGTH_X
    assert correlation[1:] == pytest.approx((np.exp([-0.5, -2.0]) - mean_share) / (1.0 - mean_share), abs=0.04)


def test_the_sawtooth_is_the_smoothed_mirrored_wave_of_its_recorded_ducts() -> None:
    """Pressure changes linearly along each of 2 to 5 ducts and jumps back; the wave is mirrored at the walls and smoothed by 10 to 30 mm."""
    directions = set()
    for seed in range(4):
        inside = np.linspace(0.0, _LENGTH_X, 97)
        observed, record = _shape(inside, seed=seed, **{_FORM: "sawtooth"})
        ducts = record["ducts"]
        directions.add(ducts["rising"])
        assert ducts["count"] in range(2, 6)
        assert 0.0 <= ducts["phase"] < 1.0
        assert 0.01 <= ducts["smoothing_m"] <= 0.03
        step = 1.0e-4
        axis = np.arange(-_LENGTH_X, 2.0 * _LENGTH_X, step)
        mirrored = np.where(axis < 0.0, -axis, np.where(axis > _LENGTH_X, 2.0 * _LENGTH_X - axis, axis))
        wave = (ducts["count"] * mirrored / _LENGTH_X + ducts["phase"]) % 1.0
        offsets = np.arange(-0.15, 0.15 + step / 2, step)
        kernel = np.exp(-0.5 * (offsets / ducts["smoothing_m"]) ** 2)
        expected = np.interp(inside, axis, np.convolve(wave if ducts["rising"] else -wave, kernel / kernel.sum(), mode="same"))
        # The series has no constant term, which the mean-centred row never uses.
        np.testing.assert_allclose(observed - np.mean(observed), expected - np.mean(expected), atol=2.0e-3)
    assert directions == {False, True}


def test_a_case_rebuilds_its_inlet_row_from_its_record(generation_config_factory: Any, tmp_path: Path) -> None:
    """The recorded values and the recorded inlet substream give the stored row again, and that substream is no other quantity's."""
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=1)
    generation.cases.case.generate_case_input_bundle(config, 1, tmp_path / "case")
    payload = json.loads((tmp_path / "case/case.json").read_text(encoding="utf-8"))
    stored = generation.cases.case.read_case_inputs(tmp_path / "case", payload).fields
    seeds = payload["seed_evidence"]["subseeds"]
    assert len(set(seeds.values())) == len(seeds)
    nodes, row = fields.inlet_profile(config.scientific_values["grid"], payload["sampled_values"], seed=seeds["inlet"])
    np.testing.assert_array_equal((nodes, row), (stored["x"][0], stored["p_in_bc"][0]))
    assert not np.any(stored["p_in_bc"][1:])


def test_the_plan_view_draws_both_forms_of_the_same_test_points_at_their_steepness() -> None:
    plan = common.paths.get_project_root() / "configs/02_datasets/steady_flow/smoke.yaml"
    figure = boundary_plots.plan_inlet_profiles(plan, cases=2)
    try:
        natural, sawtooth = ([line.get_xydata() for line in axis.lines] for axis in figure.axes[:2])
        assert (len(natural), len(sawtooth)) == (2, 2)
        for first, second in zip(natural, sawtooth, strict=True):
            slopes = [np.max(np.abs(np.gradient(row, nodes))) for nodes, row in (np.asarray(first).T, np.asarray(second).T)]
            assert slopes[0] == pytest.approx(slopes[1], rel=1e-9)
            assert not np.allclose(first, second)
    finally:
        plt.close(figure)


def test_the_inlet_stream_moves_no_other_field(generation_config_factory: Any) -> None:
    batch = lentil_generation_config(generation_config_factory, "transient_drying")
    contract, values = batch.scientific_values["material"], sampling.sample_case(batch, 1).values

    def columns(inlet: int) -> dict[str, np.ndarray]:
        return fields.generate_spatial_fields(
            batch.profile.id,
            batch.scientific_values["grid"],
            values,
            seeds={"bed": 1, "initial_moisture": 2, "packing_scatter": 3, "inlet": inlet},
            family_bounds=contract["initial_moisture_bounds"],
            porosity_coupling=contract["porosity_coupling"],
            active_ood_unit=None,
        ).columns

    first, second = columns(4), columns(5)
    assert [name for name in first if not np.array_equal(first[name], second[name])] == ["p_in_bc"]


def test_the_replay_and_the_generator_hold_the_tilt_to_one_exact_bound(generation_config_factory: Any) -> None:
    """The replay's conditional edges keep a 1e-12 slack; the generator's own check, run by the replay, refuses exactly."""
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    bound = 1.0e-9 * _LENGTH_X / 4.0
    inside, outside = ({_STEEPNESS: 1.0e-9, _TILT: amplitude} for amplitude in (bound, bound + 5.0e-13))
    sampling.sample_case(config, 1, intervention=inside)
    assert _row(**inside)[1]["steepness_realised"] == pytest.approx(1.0e-9, abs=1e-11)
    with pytest.raises(sampling.InfeasibleInterventionError, match="exceeds the tilt bound"):
        sampling.sample_case(config, 1, intervention=outside)
    with pytest.raises(ValueError, match="exceeds the tilt bound"):
        _row(**outside)


def test_the_registry_support_keeps_its_slack_where_no_generator_domain_sits_at_the_edge(generation_config_factory: Any) -> None:
    """Product coordinates are computed floats at registry edges, so the support check keeps its slack for them."""
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    name = "permeability.anisotropy.ratio_excess"
    edge = math.nextafter(float(config.scientific_values["material"]["parameter_registry"][name]["upper"]), math.inf)
    assert sampling.canonical_intervention({name: edge}, scientific_values=config.scientific_values) == {name: edge}


def test_the_sampled_tilt_keeps_at_most_half_the_drawn_steepness(generation_config_factory: Any) -> None:
    """The tilt coordinate, here at its upper end, maps onto [-b, b] with b = min(0.03, g*L_x/4), without a redraw; zero steepness is flat."""
    science = lentil_generation_config(generation_config_factory, "transient_drying").scientific_values
    registry, parameters = science["material"]["parameter_registry"], tuple(science["sampling"]["blocks"]["airflow"]["parameters"])
    for steepness, amplitude in ((0.01, 0.01 * _LENGTH_X / 4.0), (0.3, 0.03), (0.0, 0.0)):
        units = {_STEEPNESS: steepness / float(registry[_STEEPNESS]["upper"]), _TILT: 1.0}
        values, _details = sampling._block_values(
            registry,
            "airflow",
            np.array([units.get(name, 0.5) for name in parameters]),
            parameters=parameters,
            selected_ood=frozenset(),
            unit_case=0,
            base={},
            family_bounds={},
            initial_moisture_field_constraint={},
            length_x=_LENGTH_X,
        )
        assert values[_TILT] == pytest.approx(amplitude, rel=1e-12, abs=0.0)
        row, record = _row(**values)
        assert record["steepness_realised"] == pytest.approx(values[_STEEPNESS], abs=1e-11)
        assert (float(np.ptp(row)) == 0.0) == (steepness == 0.0)


def test_an_intervention_keeps_the_tilt_within_half_the_drawn_steepness(generation_config_factory: Any) -> None:
    """Interventions replay the sampling chain, so a feasible override is exactly a value sampling could produce."""
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    gentle = {_STEEPNESS: 0.01, _TILT: 0.0}
    assert sampling.feasible_range(config, 1, _TILT, background=gentle) == pytest.approx((-0.003, 0.003))
    with pytest.raises(sampling.InfeasibleInterventionError, match=r"pressure_bc\.linear_amp=0\.03 lies outside its conditional support"):
        sampling.sample_case(config, 1, intervention={**gentle, _TILT: 0.03})


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({_STEEPNESS: 30.0}, seeding.InfeasibleDrawError, "strictly positive"),
        ({_FORM: "sawtooth", _STEEPNESS: 0.0, _TILT: 0.0}, seeding.InfeasibleDrawError, "sawtooth needs a positive steepness"),
        ({_FORM: "plateau"}, ValueError, "structural domain"),
        ({_LENGTH: 0.0}, ValueError, "structural domain"),
        ({"kappa_mean": 1.0e-320}, ValueError, "remain finite"),
    ],
    ids=["non-positive-row", "flat-sawtooth", "unknown-form", "no-correlation-length", "non-finite-row"],
)
def test_the_generator_refuses_a_row_it_cannot_represent(overrides: dict[str, Any], error: type[ValueError], message: str) -> None:
    with pytest.raises(error, match=message) as refusal:
        _row(**overrides)
    assert refusal.type is error
