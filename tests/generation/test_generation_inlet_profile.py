"""Inlet pressure profile at a drawn steepness, its tilt bound, and its plateau OOD unit.

Responsibilities:
  - Check that the solved inlet row meets the drawn steepness, keeps its mean at the base pressure and records its QA fields
  - Check near-uniform combs at a steep target, tiny targets, the wall-flat feature comb, and dips against bumps
  - Check that sampling and interventions keep the tilt within half the drawn steepness, so every sampled case, a plateau
    included, realises its drawn steepness with a positive shape scale, and zero steepness gives a flat row
  - Check that the intervention replay and the generator refuse alike through one shared check compared exactly: a cosine
    share outside [0, 1], a tilt beyond g*L_x/4, and a plateau case whose comb coefficient 1 - cos_share or steepness is
    zero, while the exact share edges, a natural pure cosine and a flat row stay admitted
  - Check that field-test ranges reach the share's exact edges and that the registry support keeps its slack elsewhere
  - Check the refusals of a comb flat to rounding and of a non-positive row
  - Check that the plateau is the one inlet OOD unit, with its width, flank and fitting feature count inside their supports

Design principles:
  - The row tests call the generator on a test-owned 401-node inlet row; the sampling and OOD tests resolve a compact layered campaign
  - The near-uniform combs, the tiny target and the gentle plateau are the review t3290 examples that earlier versions failed;
    the exact tilt edges and the plateau without contribution are the review t3408 examples, the share just outside [0, 1]
    the review t3417 example

This module does NOT:
  - Run COMSOL or judge the physical admissibility of a steepness
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml
from support.generation_fixtures import lentil_generation_config

from src import domain, generation
from src.generation.cases import generation_cases_fields as fields
from src.generation.cases import generation_cases_sampling as sampling

if TYPE_CHECKING:
    from pathlib import Path

_LENGTH_X = 1.2
_LENGTH_Y = 0.25
_X_GRID = np.meshgrid(np.linspace(0.0, _LENGTH_X, 401), np.linspace(0.0, _LENGTH_Y, 3))[0]
_BASE_VALUES: dict[str, Any] = {
    "airflow.superficial_velocity": 0.14,
    "kappa_mean": 4.0e-9,
    "pressure_bc.steepness": 0.45,
    "pressure_bc.cos_share": 0.5,
    "pressure_bc.cos_half_waves": 3,
    "pressure_bc.feature_count": 2,
    "pressure_bc.feature_sigma": 0.03,
    "pressure_bc.feature_offset": 0.3,
    "pressure_bc.feature_bump": 0,
    "pressure_bc.linear_amp": 0.02,
    "pressure_bc.plateau_width": 0.0,
}
_PLATEAU = "pressure_bc.plateau_width"
_SHARE = "pressure_bc.cos_share"
_STEEPNESS = "pressure_bc.steepness"
_TILT = "pressure_bc.linear_amp"


def _row(**overrides: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the generated inlet row and its record for the base values with overrides."""
    field, record = fields._pressure_boundary(_X_GRID, length_x=_LENGTH_X, length_y=_LENGTH_Y, values={**_BASE_VALUES, **overrides})
    return field[0], record


def _steepness(row: np.ndarray) -> float:
    """Return max|dp/dx| / mean p on the test row."""
    return float(np.max(np.abs(np.gradient(row, _X_GRID[0]))) / np.mean(row))


def _test_batch(generation_config_factory: Any) -> Any:
    """Return the natural lentil test batch of a compact layered campaign."""
    config_path, _template = generation_config_factory()
    return generation.cases.config.load_campaign_config(config_path).require_batch(material_family="lentil", sampling_regime="test")


def _unit(batch: Any, name: str, value: float) -> float:
    """Return the unit coordinate that a linear registry interval maps onto ``value``."""
    entry = batch.scientific_values["material"]["parameter_registry"][name]
    return (value - float(entry["lower"])) / (float(entry["upper"]) - float(entry["lower"]))


def _sampled_airflow(batch: Any, *, plateau_width: float = 0.0, fill: float = 0.5, **coordinates: float) -> dict[str, Any]:
    """Return the airflow block values that sampling resolves from one unit row, ``fill`` except the named coordinates."""
    parameters = tuple(batch.scientific_values["sampling"]["blocks"]["airflow"]["parameters"])
    values, _details = sampling._block_values(
        batch.scientific_values["material"]["parameter_registry"],
        "airflow",
        np.array([coordinates.get(name, fill) for name in parameters]),
        parameters=parameters,
        selected_ood=frozenset({_PLATEAU}) if plateau_width > 0.0 else frozenset(),
        unit_case=0,
        seed_base=1,
        point_index=0,
        fixed={},
        family_bounds={},
        initial_moisture_field_constraint={},
        resolved={_PLATEAU: plateau_width},
        length_x=_LENGTH_X,
    )
    return values


@pytest.mark.parametrize(
    "overrides",
    [{"pressure_bc.cos_share": 1.0}, {"pressure_bc.cos_share": 0.0}, {"pressure_bc.feature_bump": 1}],
    ids=["cosine-only", "dips-only", "mixed-bumps"],
)
def test_the_solved_row_meets_the_drawn_steepness_with_its_mean_at_the_base_pressure(overrides: dict[str, Any]) -> None:
    row, record = _row(**overrides)
    base = 0.14 * domain.physics.contracts.AIR_DYNAMIC_VISCOSITY * _LENGTH_Y / 4.0e-9
    assert record["base"] == pytest.approx(base, rel=1e-12)
    assert float(np.mean(row)) == pytest.approx(base, rel=1e-12)
    assert record["steepness_drawn"] == 0.45
    assert record["steepness_realised"] == pytest.approx(0.45, rel=1e-9)
    assert _steepness(row) == pytest.approx(0.45, rel=1e-9)
    assert record["shape_scale"] > 0.0
    assert record["feature_form"] == "gaussian"
    assert record["depth"] == pytest.approx(1.0 - float(np.min(row)) / float(np.mean(row)), rel=1e-12)


@pytest.mark.parametrize(
    ("steepness", "amplitude", "admitted"),
    [(0.0, 0.0, True), (0.0, 5.0e-13, False), (1.0e-9, 1.0e-9 * _LENGTH_X / 4.0, True), (1.0e-9, 1.0e-9 * _LENGTH_X / 4.0 + 5.0e-13, False)],
    ids=["zero-steepness-inside", "zero-steepness-outside", "small-steepness-inside", "small-steepness-outside"],
)
def test_the_replay_and_the_generator_hold_the_tilt_to_one_exact_bound(
    generation_config_factory: Any, steepness: float, amplitude: float, admitted: bool
) -> None:
    # Review t3408 finding 2: a 1e-12 slack let the replay admit tilts beyond b = g*L_x/4, which the generator may refuse.
    # The replay's conditional edges keep that slack; the generator's own check, run by the replay, refuses exactly.
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    intervention = {_STEEPNESS: steepness, _TILT: amplitude}
    if admitted:
        sampling.sample_case(config, 1, intervention=intervention)
        _inlet, record = _row(**intervention)
        assert (record["shape_scale"] > 0.0) == (steepness > 0.0)
        assert record["steepness_realised"] == pytest.approx(steepness, abs=1e-11)
    else:
        with pytest.raises(sampling.InfeasibleInterventionError, match="exceeds the tilt bound"):
            sampling.sample_case(config, 1, intervention=intervention)
        with pytest.raises(ValueError, match="exceeds the tilt bound"):
            _row(**intervention)


@pytest.mark.parametrize(
    ("plateau_width", "overrides", "refused"),
    [
        (0.2, {"pressure_bc.cos_share": 1.0}, True),
        (0.2, {_STEEPNESS: 0.0, _TILT: 0.0}, True),
        (0.0, {"pressure_bc.cos_share": 1.0}, False),
        (0.0, {_STEEPNESS: 0.0, _TILT: 0.0}, False),
    ],
    ids=["plateau-without-comb", "plateau-at-zero-steepness", "natural-pure-cosine", "natural-flat-row"],
)
def test_a_plateau_case_without_plateau_contribution_is_refused_by_the_replay_and_the_generator(
    generation_config_factory: Any, plateau_width: float, overrides: dict[str, float], refused: bool
) -> None:
    # Review t3408 finding 1: at cos_share 1 the comb coefficient is zero and at g = 0 the row is flat, so no plateau remains.
    # No natural case carries a plateau today, so the replay runs on base values that do, as a natural plateau width would give.
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    base = {**sampling.sample_case(config, 1).values, _PLATEAU: plateau_width}
    if refused:
        with pytest.raises(sampling.InfeasibleInterventionError, match="without plateau contribution"):
            sampling._apply_intervention(base, overrides, scientific_values=config.scientific_values)
        with pytest.raises(ValueError, match="without plateau contribution"):
            fields._pressure_boundary(_X_GRID, length_x=_LENGTH_X, length_y=_LENGTH_Y, values={**base, **overrides})
    else:
        values = sampling._apply_intervention(base, overrides, scientific_values=config.scientific_values)
        _field, record = fields._pressure_boundary(_X_GRID, length_x=_LENGTH_X, length_y=_LENGTH_Y, values=values)
        assert record["feature_form"] == "gaussian"
        assert record["steepness_realised"] == pytest.approx(values[_STEEPNESS], abs=1e-11)


@pytest.mark.parametrize(
    ("share", "admitted"),
    [(1.0 + 5.0e-13, False), (-5.0e-13, False), (1.0, True)],
    ids=["above-the-upper-edge", "below-the-lower-edge", "exact-upper-edge"],
)
def test_the_replay_and_the_generator_share_one_structural_domain_of_the_cosine_share(
    generation_config_factory: Any, share: float, admitted: bool
) -> None:
    # Review t3417: the registry support slack let the replay admit cos_share = 1 + 5e-13, which the structural domain refuses.
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    if admitted:
        values = sampling.sample_case(config, 1, intervention={_SHARE: share}).values
        _field, record = fields._pressure_boundary(_X_GRID, length_x=_LENGTH_X, length_y=_LENGTH_Y, values=values)
        assert record["feature_form"] == "gaussian"
        assert record["steepness_realised"] == pytest.approx(values[_STEEPNESS], abs=1e-11)
    else:
        with pytest.raises(sampling.InfeasibleInterventionError, match="structural domain"):
            sampling.sample_case(config, 1, intervention={_SHARE: share})
        with pytest.raises(ValueError, match="structural domain"):
            fields.require_inlet_shape_admissible({**_BASE_VALUES, _SHARE: share}, length_x=_LENGTH_X)


def test_the_field_test_range_of_the_cosine_share_reaches_its_exact_edges(generation_config_factory: Any) -> None:
    # Field-test challenge levels are feasible_range edges, so the share's registry edges must come back exact and admitted.
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    edges = sampling.feasible_range(config, 1, _SHARE)
    assert edges == (0.0, 1.0)
    sampling.sample_case(config, 1, intervention={_SHARE: edges[1]})


def test_the_registry_support_keeps_its_slack_where_no_generator_domain_sits_at_the_edge(generation_config_factory: Any) -> None:
    # Product coordinates are computed floats at registry edges, so the support check keeps its slack for them.
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    name = "permeability.anisotropy.ratio_excess"
    edge = math.nextafter(float(config.scientific_values["material"]["parameter_registry"][name]["upper"]), math.inf)
    assert sampling.canonical_intervention({name: edge}, scientific_values=config.scientific_values) == {name: edge}


@pytest.mark.parametrize(
    ("steepness", "amplitude"),
    [(0.01, 0.01 * _LENGTH_X / 4.0), (0.3, 0.03), (0.0, 0.0)],
    ids=["narrowed-below-0.1", "full-support-from-0.1", "flat-at-zero"],
)
def test_the_sampled_tilt_keeps_at_most_half_the_drawn_steepness(generation_config_factory: Any, steepness: float, amplitude: float) -> None:
    # Decision 250 (5): the tilt coordinate, here at its upper end, maps onto [-b, b] with b = min(0.03, g*L_x/4), no redraw.
    batch = _test_batch(generation_config_factory)
    entry = batch.scientific_values["material"]["parameter_registry"][_TILT]
    values = _sampled_airflow(batch, **{_STEEPNESS: _unit(batch, _STEEPNESS, steepness), _TILT: 1.0})
    assert values[_TILT] == pytest.approx(amplitude, rel=1e-12, abs=0.0)
    if steepness >= 4.0 * float(entry["upper"]) / _LENGTH_X:
        # From g = 0.10 1/m on, the same coordinate keeps the value of the unconditioned support.
        assert values[_TILT] == sampling._interval_value(entry, 1.0, bounds=entry)
    row, record = _row(**values)
    assert record["steepness_realised"] == pytest.approx(values[_STEEPNESS], abs=1e-11)
    assert (record["shape_scale"] > 0.0) == (steepness > 0.0)
    assert (float(np.ptp(row)) == 0.0) == (steepness == 0.0)


def test_a_gently_drawn_plateau_case_realises_its_plateau(generation_config_factory: Any) -> None:
    # Review t3290 finding 2: at g = 0.02 1/m a full +3 % tilt alone is 0.05 1/m steep and used to leave a linear row.
    batch = _test_batch(generation_config_factory)
    values = _sampled_airflow(batch, plateau_width=0.2, **{_STEEPNESS: _unit(batch, _STEEPNESS, 0.02), _TILT: 1.0})
    _inlet, record = _row(**values, **{_PLATEAU: 0.2})
    assert record["feature_form"] == "plateau"
    assert record["shape_scale"] > 0.0
    assert record["steepness_realised"] == pytest.approx(values[_STEEPNESS], abs=1e-11)


def test_an_intervention_keeps_the_tilt_within_half_the_drawn_steepness(generation_config_factory: Any) -> None:
    # Interventions replay the sampling chain, so a feasible override is exactly a value sampling could produce.
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    gentle = {_STEEPNESS: 0.01, _TILT: 0.0}
    assert sampling.feasible_range(config, 1, _TILT, background=gentle) == pytest.approx((-0.003, 0.003))
    with pytest.raises(sampling.InfeasibleInterventionError, match=r"pressure_bc\.linear_amp=0\.03 lies outside its conditional support"):
        sampling.sample_case(config, 1, intervention={**gentle, _TILT: 0.03})


@pytest.mark.parametrize("plateau_width", [0.0, 0.2], ids=["gaussian", "plateau"])
@pytest.mark.parametrize("offset", [0.0, 1.0], ids=["centre-on-left-wall", "centre-on-right-wall"])
def test_a_feature_centred_on_a_side_wall_is_flat_there(plateau_width: float, offset: float) -> None:
    step = 1.0e-3
    probes = np.array([-step, step, _LENGTH_X - step, _LENGTH_X + step])
    comb = fields._feature_comb(probes, length_x=_LENGTH_X, count=1, offset=offset, sigma=0.05, plateau_width=plateau_width)
    assert comb[0] == pytest.approx(comb[1], rel=1e-12)
    assert comb[2] == pytest.approx(comb[3], rel=1e-12)
    assert max(comb) > 0.1


def test_dips_lower_and_bumps_raise_the_row_at_the_feature_centre() -> None:
    single = {"pressure_bc.cos_share": 0.0, "pressure_bc.feature_count": 1, "pressure_bc.feature_offset": 0.5, "pressure_bc.linear_amp": 0.0}
    centre = int(np.argmin(np.abs(_X_GRID[0] - 0.5 * _LENGTH_X)))
    dips, _ = _row(**single)
    bumps, _ = _row(**single, **{"pressure_bc.feature_bump": 1})
    assert int(np.argmin(dips)) == centre
    assert int(np.argmax(bumps)) == centre


@pytest.mark.parametrize(
    "overrides",
    [
        {"pressure_bc.feature_count": 5, "pressure_bc.feature_sigma": 0.119, "pressure_bc.cos_share": 0.001},
        {_PLATEAU: 0.3, "pressure_bc.feature_count": 4, "pressure_bc.feature_sigma": 0.05, "pressure_bc.cos_share": 0.5},
    ],
    ids=["wide-gaussian-bumps", "touching-plateau-bumps"],
)
def test_a_near_uniform_bump_comb_reaches_a_steep_drawn_steepness(overrides: dict[str, Any]) -> None:
    # Review t3290 finding 1: at offset 0.501 these all-positive shapes capped g at 0.42 and 0.058 1/m under mean division.
    row, record = _row(**overrides, **{"pressure_bc.feature_offset": 0.501, "pressure_bc.feature_bump": 1, "pressure_bc.steepness": 0.55})
    assert record["steepness_realised"] == pytest.approx(0.55, rel=1e-9)
    assert _steepness(row) == pytest.approx(0.55, rel=1e-9)
    assert float(np.min(row)) > 0.0


def test_a_tiny_drawn_steepness_is_met_to_an_absolute_tolerance() -> None:
    # Review t3290 finding 3: a relative-only tolerance refused g = 1e-6 1/m below the rounding of the differenced row.
    row, record = _row(**{"pressure_bc.cos_share": 1.0, "pressure_bc.linear_amp": 0.0, "pressure_bc.steepness": 1.0e-6})
    assert record["shape_scale"] > 0.0
    assert record["steepness_realised"] == pytest.approx(1.0e-6, rel=1e-5)
    assert _steepness(row) == pytest.approx(1.0e-6, rel=1e-5)


def test_a_comb_flat_to_rounding_is_refused_rather_than_amplified() -> None:
    # Four 300 mm plateaus at offset 0.5 tile the row together with their wall images, so the comb is constant up to rounding.
    with pytest.raises(ValueError, match="relative variation"):
        _row(**{_PLATEAU: 0.3, "pressure_bc.feature_count": 4, "pressure_bc.feature_sigma": 0.05, "pressure_bc.feature_offset": 0.5})


def test_a_row_that_would_reach_zero_is_refused_without_clipping() -> None:
    # A half-wave cosine at g = 3 1/m, far above 1/L_x and the authored support, falls below zero at the side wall.
    with pytest.raises(ValueError, match="strictly positive"):
        _row(**{"pressure_bc.cos_share": 1.0, "pressure_bc.cos_half_waves": 1, "pressure_bc.linear_amp": 0.0, "pressure_bc.steepness": 3.0})


def test_the_plateau_is_the_one_inlet_ood_unit_at_valid_steepness(generation_config_factory: Any) -> None:
    config_path, _template = generation_config_factory(designs={"train": 1, "validation": 1, "test": 1, "parameter_ood": 64})
    campaign = generation.cases.config.load_campaign_config(config_path)
    batch = campaign.require_batch(material_family="lentil", sampling_regime="parameter_ood")
    units = sampling.eligible_ood_units(batch.scientific_values["material"], groups=tuple(batch.scientific_values["parameter_ood"]["groups"]))
    assert [unit["unit_id"] for unit in units if unit["unit_id"].startswith("pressure_bc.")] == [_PLATEAU]
    registry = batch.scientific_values["material"]["parameter_registry"]
    case_indices = [index for index in batch.case_indices if batch.case_assignment(index)["ood_unit_id"] == _PLATEAU]
    assert case_indices
    for case_index in case_indices:
        sample = sampling.sample_case(batch, case_index)
        values = sample.values
        assert sample.ood_provenance["active_unit_id"] == _PLATEAU
        assert values[_PLATEAU] in registry[_PLATEAU]["ood_choices"]
        assert 0.1 <= values[_PLATEAU] <= 0.3
        assert 0.01 <= values["pressure_bc.feature_sigma"] <= 0.06
        assert 0.0 <= values["pressure_bc.steepness"] <= 0.6
        # Plateaus may not touch: the count fits the features with their flanks, W + 4 sigma_flank each, side by side.
        fitting = math.floor(float(batch.scientific_values["grid"]["Lx"]) / (values[_PLATEAU] + 4.0 * values["pressure_bc.feature_sigma"]))
        assert 1 <= values["pressure_bc.feature_count"] <= min(5, max(1, fitting))
        _field, record = fields._pressure_boundary(_X_GRID, length_x=_LENGTH_X, length_y=_LENGTH_Y, values=values)
        assert record["feature_form"] == "plateau"
        # The tilt keeps at most half the drawn steepness, so every plateau case carries its plateau at the drawn steepness.
        assert abs(values[_TILT]) <= 0.25 * values[_STEEPNESS] * float(batch.scientific_values["grid"]["Lx"])
        assert record["shape_scale"] > 0.0
        assert record["steepness_realised"] == pytest.approx(values[_STEEPNESS], abs=1e-11)
    train = campaign.require_batch(material_family="lentil", sampling_regime="train")
    assert sampling.sample_case(train, train.case_indices[0]).values[_PLATEAU] == 0.0


def test_a_plateau_case_fits_its_features_side_by_side(generation_config_factory: Any) -> None:
    # Every airflow coordinate at 0.999 gives flanks of 59.95 mm, so two 300 mm plateaus fit where the authored count reaches five.
    values = _sampled_airflow(_test_batch(generation_config_factory), plateau_width=0.3, fill=0.999)
    assert values["pressure_bc.feature_sigma"] == pytest.approx(0.01 + 0.999 * 0.05)
    assert values["pressure_bc.feature_count"] == 2


def test_a_configuration_naming_a_removed_inlet_parameter_is_refused(generation_config_factory: Any) -> None:
    config_path, _template = generation_config_factory()
    path: Path = config_path.parent / "bed_fields.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["parameter_values"]["pressure_bc.sin_amp"] = {
        "lower": -0.02,
        "upper": 0.02,
        "provenance": {"evidence": "synthetic_design", "source_refs": ["pino_airflow_project"]},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match=r"pressure_bc\.sin_amp"):
        generation.cases.config.load_campaign_config(config_path)
