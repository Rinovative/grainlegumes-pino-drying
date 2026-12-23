"""Protect the merged coordinates, the scramble choice and the parameter-OOD units of the fixed designs.

Responsibilities:
  - Check that the bed and initial-moisture fields depend on the merged quantities only and that sampled cases keep their joint distribution
  - Check that a design takes the scramble whose judged columns correlate least, and that its digest binds the whole scramble record
  - Check that material, initial moisture and operation take the first columns, before the airflow block
  - Check that parameter-OOD points are dealt evenly over exactly the named units with alternating tails, also after replacements
  - Check that density records follow the OOD rule of their porosity band and change the packing of the bed only

Design principles:
  - The reference distribution is drawn from the former factor bounds, which this test holds itself, never from the registry

This module does NOT:
  - Pin production ranges, run COMSOL, or publish solver results
"""

from __future__ import annotations

import copy
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cases import generation_cases_fields as fields
from src.generation.cases import generation_cases_sampling as sampling

if TYPE_CHECKING:
    from pathlib import Path

_BED, _MOISTURE = generation.contracts.materials.FINE_LENGTH_PAIRS
_ANISOTROPY = "permeability.anisotropy.ratio_excess"
_DENSITY = "density_calibration"
_DESIGNS = {"train": 1, "validation": 1, "test": 1}
# Bounds of the factors that the designs sampled one by one before the merge: common fine length and multiplier per axis
# (both log-uniform) of the bed and the initial moisture, and anisotropy strength and maximum ratio (both uniform).
_FORMER_FINE_LENGTHS = {_BED: ((0.02, 0.07), (0.65, 1.55)), _MOISTURE: ((0.025, 0.08), (0.7, 1.4))}
_FORMER_STRENGTH, _FORMER_MAX_RATIO = (0.4, 1.0), (1.2, 2.2)


def _batch(factory: Any, regime: str, **options: Any) -> Any:
    config_path, _template = factory(**options)
    return generation.cases.config.load_campaign_config(config_path).require_batch(material_family="lentil", sampling_regime=regime)


def _ood_batch(factory: Any, units: list[str], count: int, **options: Any) -> Any:
    return _batch(factory, "parameter_ood", designs={**_DESIGNS, "parameter_ood": count}, parameter_ood_units=units, **options)


@pytest.mark.parametrize("scale", [0.7, 1.4])
def test_fields_depend_on_the_merged_quantities_only(scale: float) -> None:
    """Every factorisation of the same fine lengths and of the same ratio excess gives the same structure, moisture and tensor."""
    length_rel, stretch_x, stretch_y, strength, max_ratio = 0.04, 1.3, 0.8, 0.6, 1.9
    grid = {"length_x": 0.32, "resolution": 0.01}
    lengths = (length_rel * stretch_x, length_rel * stretch_y)

    # The three-parameter form of the generator before the merge: one common width times a multiplier per axis.
    width = fields._correlation_sigma(length_rel * scale, **grid)
    factored = fields._multiscale_background(
        (24, 33),
        sigma_coarse=fields._correlation_sigma(0.1, **grid),
        sigma_fine=(width * (stretch_x / scale), width * (stretch_y / scale)),
        coarse_weight=0.5,
        fine_weight=0.5,
        cross_scale_corr=0.4,
        random=np.random.default_rng(3),
        label="test",
    )[2]
    values: dict[str, Any] = {
        **dict(zip((*_BED, *_MOISTURE), (*lengths, *lengths), strict=True)),
        **{
            f"{owner}.structure.{name}": value
            for owner in ("bed", "initial_moisture")
            for name, value in (("coarse_len_rel", 0.1), ("coarse_weight", 0.5), ("fine_weight", 0.5), ("cross_scale_corr", 0.4))
        },
        "bed.perturbations.amplitude": 0.0,
        "initial_moisture.mean_db": 0.2,
        "initial_moisture.amplitude_db": 0.03,
        "kappa_mean": 1.0e-9,
        "kappa_cv": 0.3,
        "permeability.orientation.smooth_len_rel": 0.05,
        "permeability.orientation.jitter": 0.0,
        "permeability.anisotropy.exponent": 1.5,
        _ANISOTROPY: strength * (max_ratio - 1.0),
    }
    x_grid, y_grid = np.meshgrid(np.linspace(0.0, 0.32, 33), np.linspace(0.0, 0.23, 24))
    _structure, background, _metadata = fields._bed_structure(x_grid, y_grid, resolution=0.01, values=values, random=np.random.default_rng(3))
    np.testing.assert_allclose(factored, background, rtol=1e-9, atol=1e-12)

    moisture, _metadata = fields._initial_moisture(
        (24, 33), **grid, values=values, family_bounds={"lower": 0.0, "upper": 1.0}, random=np.random.default_rng(3)
    )
    latent = factored - np.mean(factored)
    np.testing.assert_allclose(0.2 + 0.03 * latent / np.max(np.abs(latent)), moisture, rtol=1e-9)

    def tensor(excess: float) -> np.ndarray:
        rng = np.random.default_rng(5)
        return np.stack(fields._permeability_fields(background, background, **grid, values={**values, _ANISOTROPY: excess}, random=rng)[1:4])

    np.testing.assert_allclose(tensor(strength * scale * ((max_ratio - 1.0) / scale)), tensor(values[_ANISOTROPY]), rtol=1e-12)


def test_sampled_cases_keep_the_joint_distribution_of_the_former_factors(generation_config_factory: Any) -> None:
    """Compare quantiles of the merged quantities, of each texture's aspect and area, to 2 % of their range, and the dependence of the lengths."""
    batch = _batch(generation_config_factory, "test", natural_count=1024)
    samples = [sampling.sample_case(batch, index).values for index in batch.case_indices]
    rng = np.random.default_rng(11)

    def sampled(name: str) -> np.ndarray:
        return np.array([values[name] for values in samples])

    def log_uniform(bounds: tuple[float, float]) -> np.ndarray:
        return rng.uniform(np.log(bounds[0]), np.log(bounds[1]), 400_000)

    former_excess = rng.uniform(*_FORMER_STRENGTH, 400_000) * (rng.uniform(*_FORMER_MAX_RATIO, 400_000) - 1.0)
    pairs = {"ratio excess": (sampled(_ANISOTROPY), former_excess)}
    for (name_x, name_y), (common_length, multiplier) in _FORMER_FINE_LENGTHS.items():
        length = log_uniform(common_length)
        former_x, former_y = length + log_uniform(multiplier), length + log_uniform(multiplier)
        x, y = np.log(sampled(name_x)), np.log(sampled(name_y))
        assert np.corrcoef(x, y)[0, 1] == pytest.approx(np.corrcoef(former_x, former_y)[0, 1], abs=0.02)
        pairs |= {name_x: (x, former_x), name_y: (y, former_y)}
        pairs |= {f"{name_x} aspect": (x - y, former_x - former_y), f"{name_x} area": (x + y, former_x + former_y)}
    levels = np.linspace(0.02, 0.98, 25)
    for name, (merged, former) in pairs.items():
        assert np.max(np.abs(np.quantile(merged, levels) - np.quantile(former, levels))) <= 0.02 * np.ptp(former), name


def test_an_ood_fine_length_leaves_the_other_one_natural(generation_config_factory: Any) -> None:
    """The unit of one length draws from its own tail while the length along the other axis keeps its natural support."""
    batch = _ood_batch(generation_config_factory, [*_BED, *_MOISTURE], 8)
    registry = batch.scientific_values["material"]["parameter_registry"]
    for case_index in batch.case_indices:
        values = sampling.sample_case(batch, case_index).values
        unit = batch.case_assignment(case_index)["ood_unit_id"]
        (other,) = (name for pair in (_BED, _MOISTURE) if unit in pair for name in pair if name != unit)
        assert any(tail["lower"] <= values[unit] <= tail["upper"] for tail in registry[unit]["ood"])
        assert registry[other]["lower"] <= values[other] <= registry[other]["upper"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda entry: entry.update(upper=1.3), "must equal the product"),
        (lambda entry: entry["factors"].pop(), "must be two intervals"),
        (lambda entry: entry["factors"][0].update(lower=0.0), "positive and strictly ordered"),
    ],
    ids=["support", "count", "sign"],
)
def test_factors_must_span_the_support(generation_config_factory: Any, mutate: Any, message: str) -> None:
    """A product coordinate whose authored support is not the range of its factors is refused."""
    config_path, _template = generation_config_factory()
    path = config_path.parent / "bed_fields.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(payload["parameter_values"][_ANISOTROPY])
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        generation.cases.config.load_campaign_config(config_path)


@pytest.mark.parametrize("profile", ["steady_flow", "transient_drying"])
def test_a_design_takes_the_scramble_with_the_least_correlated_judged_columns(generation_config_factory: Any, profile: str) -> None:
    """Only the columns before the airflow block decide, or all columns where none precede it; a larger request keeps the choice."""
    small = _batch(generation_config_factory, "test", simulation_profile=profile, natural_count=1)
    design = small.scientific_values["sampling"]
    scramble, dimensions = design["scramble"], design["dimensions"]
    judged = design["blocks"]["airflow"]["columns"][0] or dimensions
    assert (scramble["judged_column_count"], judged < dimensions) == (judged, profile == "transient_drying")

    def largest(index: int, columns: int) -> float:
        points = sampling.design_points(
            seed=generation.cases.seeding.derive_seed(design["design_seed"], "scramble_candidate", str(index)),
            dimensions=dimensions,
            count=scramble["judged_point_count"],
        )
        return float(np.max(np.abs(np.triu(np.corrcoef(points[:, :columns], rowvar=False), 1))))

    best = min(largest(index, judged) for index in range(scramble["candidate_count"]))
    chosen = scramble["candidate_index"]
    assert largest(chosen, judged) == pytest.approx(best, abs=1e-6)
    assert scramble["largest_pair_correlation"] == {
        "judged_columns": pytest.approx(best, abs=1e-6),
        "all_columns": pytest.approx(largest(chosen, dimensions), abs=1e-6),
    }
    large = _batch(generation_config_factory, "test", simulation_profile=profile, natural_count=4)
    assert large.scientific_values["sampling"]["scramble"] == scramble
    assert sampling.sample_case(large, 1).values == sampling.sample_case(small, 1).values


def test_the_design_digest_binds_every_field_of_the_scramble_record(generation_config_factory: Any) -> None:
    """A design whose recorded choice was changed is refused, although its seed still gives the recorded points."""
    design = _batch(generation_config_factory, "test", simulation_profile="steady_flow").scientific_values["sampling"]
    assert sampling._design_row(design, point_index=0).shape == (design["dimensions"],)
    for key, value in design["scramble"].items():
        changed = copy.deepcopy(design)
        changed["scramble"][key] = {**value, "all_columns": 0.0} if isinstance(value, dict) else value + 1
        with pytest.raises(RuntimeError, match="digest changed"):
            sampling._design_row(changed, point_index=0)


def test_material_moisture_and_operation_take_the_first_columns(generation_config_factory: Any) -> None:
    """The merged designs have 50 transient and 25 steady dimensions, with the airflow block last."""
    transient = _batch(generation_config_factory, "test").scientific_values["sampling"]
    assert list(transient["blocks"]) == ["material_properties", "initial_moisture", "operation", "airflow"]
    assert transient["dimensions"] == 50
    assert transient["blocks"]["operation"]["parameters"].index("T_amb") < transient["blocks"]["operation"]["parameters"].index("schedule.corr")
    steady = _batch(generation_config_factory, "test", simulation_profile="steady_flow").scientific_values["sampling"]
    assert (list(steady["blocks"]), steady["dimensions"]) == (["airflow"], 25)


def test_parameter_ood_points_are_dealt_evenly_over_the_named_units_and_their_tails(generation_config_factory: Any) -> None:
    """Points take the named units in turn, and the cases of a unit with two tails or records alternate between them, the lower first."""
    names = ["two_compartment_kinetics", "T_in_base", "pressure_bc.plateau_width", "kappa_cv"]
    batch = _ood_batch(generation_config_factory, names, 16)
    dealt = [batch.case_assignment(index)["ood_unit_id"] for index in batch.case_indices]
    assert dealt == names * 4
    assert batch.scientific_values["parameter_ood"]["allocation_counts"] == Counter(dealt)
    drawn = [sampling.sample_case(batch, index).ood_provenance for index in batch.case_indices]
    assert [provenance["active_unit_id"] for provenance in drawn] == dealt
    records = [provenance["active_record_id"] for provenance in drawn]
    assert records[0::4] == ["slow_internal_limited", "fast_surface_exposed"] * 2
    assert records[1::4] == ["T_in_base__tail_1", "T_in_base__tail_2"] * 2
    assert records[3::4] == ["kappa_cv__tail_1"] * 4


@pytest.mark.parametrize(
    ("designs", "units", "message"),
    [
        ({"parameter_ood": 2}, None, "must name the OOD units exactly when"),
        ({}, ["T_in_base"], "must name the OOD units exactly when"),
        ({"parameter_ood": 2}, ["T_in_base", "no.such.unit"], r"\['no\.such\.unit'\] are not profile eligible"),
        ({"parameter_ood": 2}, ["T_in_base", "T_in_base"], "unique non-empty identifiers"),
    ],
    ids=["missing", "unused", "unknown", "repeated"],
)
def test_the_named_units_are_checked_against_the_design(
    generation_config_factory: Any, designs: dict[str, int], units: list[str] | None, message: str
) -> None:
    """A campaign names existing, distinct units exactly when it has a parameter-OOD design."""
    config_path, _template = generation_config_factory(designs={**_DESIGNS, **designs})
    campaign = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    campaign["sampling"].pop("parameter_ood_units", None)
    if units is not None:
        campaign["sampling"]["parameter_ood_units"] = units
    config_path.write_text(yaml.safe_dump(campaign, sort_keys=False), encoding="utf-8")
    with pytest.raises(generation.cases.config.GenerationConfigError, match=message):
        generation.cases.config.load_campaign_config(config_path)


def test_accepted_cases_stay_balanced_over_units_and_tails_after_failures(generation_config_factory: Any, tmp_path: Path) -> None:
    """A failed primary and a failed retry leave their slot, so the accepted cases hold every unit and tail once, at the next unused points."""
    units = ["bed.structure.coarse_len_rel", "bed.perturbations.sign_bias"]
    config_path, _template = generation_config_factory(
        simulation_profile="steady_flow", designs={**_DESIGNS, "parameter_ood": 4}, parameter_ood_units=units
    )
    campaign = generation.cases.config.load_campaign_config(config_path)
    source, storage = ("steady_flow", campaign.source_name), tmp_path / "storage"
    lifecycle.create_campaign(campaign, storage_root=storage)
    batch = campaign.require_batch(material_family="lentil", sampling_regime="parameter_ood")

    def decide(case_index: int, *, failed: bool) -> None:
        """Record a terminal decision; a success names stand-in bytes at the case's canonical artifact path."""
        case_id = f"case_{case_index:04d}"
        case = common.paths.resolve_generation_campaign_case_directory(*source, "lentil", case_id, storage_root=storage)
        artifact = common.paths.resolve_generation_case_result_directory(case) / common.paths.GENERATION_RESULT_HDF5_FILENAME
        if not failed:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"stand-in")
        lifecycle.decide_candidate(
            *source,
            "lentil",
            case_id,
            outcome="failed" if failed else "successful",
            stage="validation",
            failure_class="validation" if failed else None,
            reason_code="synthetic_rejection" if failed else None,
            detail="Synthetic decision",
            case_input_id="input",
            simulation_case_id="simulation",
            case_hdf5_relative=None if failed else artifact.relative_to(storage).as_posix(),
            case_hdf5_sha256=None if failed else common.serialization.file_sha256(artifact),
            evidence={},
            storage_root=storage,
        )

    def replace_failed_slot(*, failed: bool) -> int:
        replacement = lifecycle.materialize_replacement_batch(campaign, batch.batch_id, storage_root=storage)
        generation.cases.input_generation.generate_input_cases(replacement, 1, storage_root=storage)
        decide(replacement.case_indices[0], failed=failed)
        return replacement.scientific_values["replacement_design"]["design_index"]

    for original in campaign.batches:
        generation.cases.input_generation.generate_input_cases(original, len(original.case_indices), storage_root=storage)
        for case_index in original.case_indices:
            decide(case_index, failed=case_index == batch.case_indices[1])
    lifecycle.amend_minimum_success_rate(*source, "lentil", minimum_success_rate=0.5, reason="Synthetic failures", storage_root=storage)
    assert [replace_failed_slot(failed=True), replace_failed_slot(failed=False)] == [4, 5]

    accepted = [
        row["reservation"]["sample"]["ood"]["active_record_id"]
        for row in lifecycle.candidate_records(*source, storage_root=storage)
        if row["reservation"]["batch_id"] == batch.batch_id and row["decision"]["outcome"] == "successful"
    ]
    assert sorted(accepted) == sorted(f"{unit}__tail_{tail}" for unit in units for tail in (1, 2))


def test_every_density_record_lies_where_the_ood_rule_puts_it() -> None:
    """Loose and dense porosity lie 40 % of the packing band beyond it (15 % gap plus 25 % width), at the unchanged particle density."""
    directory = generation.contracts.materials.material_config_directory()
    for family in generation.contracts.materials.available_material_families():
        material = yaml.safe_load((directory / f"{family}.yaml").read_text(encoding="utf-8"))
        band, density = material["packing_porosity_mean_support"], material["density_calibration"]
        reach = 0.4 * (band["upper"] - band["lower"])
        particle = density["reference"]["rho_bu_dry_ref"] / (1.0 - density["reference"]["eps_bed_ref"])
        observed = {record["record_id"]: (record["eps_bed_ref"], record["rho_bu_dry_ref"]) for record in density["ood_records"]}
        porosities = {"loose_low_density": band["upper"] + reach, "dense_high_density": band["lower"] - reach}
        expected = {name: pytest.approx((porosity, particle * (1.0 - porosity)), rel=1e-7) for name, porosity in porosities.items()}
        assert observed == expected, family


def test_a_density_record_is_ood_in_porosity_also_where_its_density_stays_natural(generation_config_factory: Any) -> None:
    """The rule places the porosity, so a record whose density lies inside the density support loads and keeps a positive distance."""
    config_path, _template = generation_config_factory(designs={**_DESIGNS, "parameter_ood": 2}, parameter_ood_units=[_DENSITY])
    path = generation.contracts.materials.material_config_directory() / "lentil.yaml"
    material = yaml.safe_load(path.read_text(encoding="utf-8"))
    loose, dense = material["density_calibration"]["ood_records"]
    material["density_calibration"]["rho_bu_dry_ref_support"]["upper"] = 1.05 * dense["rho_bu_dry_ref"]
    path.write_text(yaml.safe_dump(material, sort_keys=False), encoding="utf-8")
    batch = generation.cases.config.load_campaign_config(config_path).require_batch(material_family="lentil", sampling_regime="parameter_ood")
    for case_index, record in zip(batch.case_indices, (loose, dense), strict=True):
        sample = sampling.sample_case(batch, case_index)
        assert (sample.values["eps_bed_ref"], sample.values["rho_bu_dry_ref"]) == (record["eps_bed_ref"], record["rho_bu_dry_ref"])
        distances = sample.ood_provenance["selections"][_DENSITY]["component_transform_space_distances"]
        assert distances["eps_bed_ref"] == pytest.approx(0.4)
        assert sample.ood_provenance["transform_space_distance"] >= distances["eps_bed_ref"]


def _density_fields(batch: Any, values: dict[str, Any]) -> fields.SpatialFields:
    contract = batch.scientific_values["material"]
    return fields.generate_spatial_fields(
        batch.profile.id,
        batch.scientific_values["grid"],
        values,
        seeds={"bed": 1, "initial_moisture": 2, "packing_scatter": 3},
        family_bounds=contract["initial_moisture_bounds"],
        porosity_coupling=contract["porosity_coupling"],
        active_ood_unit=_DENSITY,
    )


def test_a_density_record_changes_the_packing_of_the_bed_and_nothing_else(generation_config_factory: Any) -> None:
    """Loose and dense packing differ in porosity and bulk density; permeability, inlet and moisture stay as drawn, without a porosity trend."""
    batch = _ood_batch(generation_config_factory, [_DENSITY], 2)
    natural = batch.scientific_values["material"]["packing_porosity_mean_support"]
    loose, dense = (sampling.sample_case(batch, case_index).values for case_index in batch.case_indices)
    record = ("rho_bu_dry_ref", "eps_bed_ref")
    beds = [_density_fields(batch, {**loose, **{name: values[name] for name in record}}) for values in (loose, dense)]
    for values, bed in zip((loose, dense), beds, strict=True):
        porosity = bed.columns["eps_bed"]
        density = values["rho_bu_dry_ref"] * (1.0 - porosity) / (1.0 - values["eps_bed_ref"])
        assert (np.mean(porosity), np.mean(density)) == pytest.approx((values["eps_bed_ref"], values["rho_bu_dry_ref"]), rel=1e-12)
        assert bed.metadata["porosity"]["eps_kc_trend"] is None
    means = [float(np.mean(bed.columns["eps_bed"])) for bed in beds]
    assert means[1] < natural["lower"] < natural["upper"] < means[0]
    for name in beds[0].columns.keys() - {"eps_bed"}:
        np.testing.assert_array_equal(beds[0].columns[name], beds[1].columns[name])


def test_a_clipped_bed_that_misses_its_density_record_is_a_failed_draw(generation_config_factory: Any) -> None:
    """Clipping lifts the mean porosity of a dense bed off its record, still below the natural band, and every attempt is refused."""
    batch = _ood_batch(generation_config_factory, [_DENSITY], 2)
    dense = sampling.sample_case(batch, batch.case_indices[1]).values
    clipped = {**dense, "eps_min_global": dense["eps_bed_ref"] - 0.002, "porosity.texture_amp": 0.02}
    with pytest.raises(fields.PorositySupportError, match="does not meet its density record"):
        _density_fields(batch, clipped)
