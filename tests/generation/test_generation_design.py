"""Protect the merged coordinates, the scramble choice and the parameter-OOD twins of the fixed designs.

Responsibilities:
  - Check that the bed and initial-moisture fields depend on the merged quantities only and that sampled cases keep their joint distribution
  - Check that a design takes the scramble whose judged columns correlate least, and that its digest binds all planned points and
    the whole scramble record
  - Check that material, initial moisture and operation take the first columns, before the airflow block
  - Check that parameter-OOD cases take every eligible unit in turn with alternating tails, on the test points in turn, also after replacements
  - Check that a twin counts only beside a solved base case, waits while that case is undecided, goes on over the solved test points
    alone and leaves its slot without one
  - Check that a reopened campaign replays exactly the points of its replacements and refuses keyed assignments that its science does not record
  - Check that a twin's generated inputs differ from its base's only in what its unit owns, and that the unit draws inside one of its tails
  - Check that a twin runs on the accepted support attempt of its base case, and is refused where it fails on it
    or where its unit leaves a base value no support, while a structural error stops the preparation and uses no test point
  - Check that density records follow the OOD rule of their porosity band and change the packing of the bed only
  - Check that a scalar draw outside its range records its gap and width in units of the natural width, where there is one

Design principles:
  - The reference distribution is drawn from the former factor bounds, which this test holds itself, never from the registry
  - A twin is compared with the independently generated test case, never with values the twin's own sampling returns

This module does NOT:
  - Pin production ranges, run COMSOL, or publish solver results
"""

from __future__ import annotations

import copy
import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml
from support.generation_fixtures import require_batch

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cases import generation_cases_fields as fields
from src.generation.cases import generation_cases_sampling as sampling
from src.generation.cases import generation_cases_seeding as seeding
from src.generation.cases import generation_cases_selection as selection
from src.generation.publication import generation_publication_catalog as catalog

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
    return require_batch(generation.cases.config.load_campaign_config(config_path), material_family="lentil", sampling_regime=regime)


def _twin_campaign(factory: Any, *, test: int, count: int, **options: Any) -> Any:
    config_path, _template = factory(designs={**_DESIGNS, "test": test, "parameter_ood": count}, **options)
    return generation.cases.config.load_campaign_config(config_path)


def _twins(campaign: Any) -> Any:
    return require_batch(campaign, material_family="lentil", sampling_regime="parameter_ood")


def _twins_of(batch: Any, unit: str) -> list[int]:
    """Return the cases of one unit, in slot order and hence with alternating tails."""
    return [index for index in batch.case_indices if batch.case_assignment(index)["ood_unit_id"] == unit]


def test_fields_depend_on_the_merged_quantities_only() -> None:
    """Every factorisation of the same fine lengths and of the same ratio excess gives the same structure, moisture and tensor."""
    scale, length_rel, stretch_x, stretch_y, strength, max_ratio = 0.7, 0.04, 1.3, 0.8, 0.6, 1.9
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

    # The principal ratio of the generated tensor against the two-parameter form before the merge; its geometric mean is the scalar field.
    values[_ANISOTROPY] = strength * scale * ((max_ratio - 1.0) / scale)
    kappa, kxx, kxy, kyy = fields._permeability_fields(background, background, **grid, values=values, random=np.random.default_rng(5))[:4]
    eigenvalues = np.linalg.eigvalsh(np.stack([np.stack([kxx, kxy], axis=-1), np.stack([kxy, kyy], axis=-1)], axis=-2))
    former = 1.0 + strength * (max_ratio - 1.0) * (np.abs(background) / np.max(np.abs(background))) ** 1.5
    assert np.max(former) == pytest.approx(1.54)
    np.testing.assert_allclose(eigenvalues[..., 1] / eigenvalues[..., 0], former, rtol=1e-9)
    np.testing.assert_allclose(np.sqrt(eigenvalues[..., 0] * eigenvalues[..., 1]), kappa, rtol=1e-9)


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


def test_a_fine_length_pair_must_use_the_log_transform_its_conditional_draw_assumes(generation_config_factory: Any) -> None:
    """Under a linear transform the common factor is no longer uniform given one length, so such a registry is refused."""
    config_path, _template = generation_config_factory()
    # Without tails, so that the pair rule is what refuses it, not the width rule of the tails under the other transform.
    for layer, owner, change in (
        ("registry.yaml", "parameters", lambda entry: entry.update(transform="linear")),
        ("bed_fields.yaml", "parameter_values", lambda entry: entry.pop("ood")),
    ):
        payload = yaml.safe_load((config_path.parent / layer).read_text(encoding="utf-8"))
        for name in _BED:
            change(payload[owner][name])
        (config_path.parent / layer).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="must use the log transform"):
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
    """The digest covers all planned points; a design whose recorded choice was changed is refused, although its seed still gives them."""
    design = _batch(generation_config_factory, "test", simulation_profile="steady_flow", natural_count=4).scientific_values["sampling"]
    assert design["digest_point_count"] == 4  # the next line checks the digest over this many points
    assert sampling._design_row(design, point_index=0).shape == (design["dimensions"],)
    for key, value in design["scramble"].items():
        changed = copy.deepcopy(design)
        changed["scramble"][key] = {**value, "all_columns": 0.0} if isinstance(value, dict) else value + 1
        with pytest.raises(RuntimeError, match="digest changed"):
            sampling._design_row(changed, point_index=0)


def test_material_moisture_and_operation_take_the_first_columns(generation_config_factory: Any) -> None:
    """The designs have 45 transient and 20 steady dimensions, which the blocks share out without gap or overlap, the airflow block last."""
    transient = _batch(generation_config_factory, "test").scientific_values["sampling"]
    assert list(transient["blocks"]) == ["material_properties", "initial_moisture", "operation", "airflow"]
    edges = [0, *(block["columns"][1] for block in transient["blocks"].values())]
    assert [tuple(block["columns"]) for block in transient["blocks"].values()] == list(itertools.pairwise(edges))
    assert transient["dimensions"] == edges[-1] == 45
    assert transient["blocks"]["operation"]["parameters"][:2] == ["weather.T_mean", "weather.rh_mean"]
    steady = _batch(generation_config_factory, "test", simulation_profile="steady_flow").scientific_values["sampling"]
    assert (list(steady["blocks"]), steady["dimensions"]) == (["airflow"], 20)


@pytest.mark.parametrize(("profile", "test", "two_tailed"), [("steady_flow", 64, "kappa_mean"), ("transient_drying", 32, "two_compartment_kinetics")])
def test_twins_take_every_unit_and_every_test_point_in_turn(generation_config_factory: Any, profile: str, test: int, two_tailed: str) -> None:
    """Slot i gets eligible unit i mod n in registry order and test point i mod n_test; a unit with two tails or records alternates them."""
    batch = _twins(_twin_campaign(generation_config_factory, test=test, count=128, simulation_profile=profile))
    material = batch.scientific_values["material"]
    registry = material["parameter_registry"]
    eligible = [name for name, entry in registry.items() if entry.get("ood") or entry.get("ood_choices")]
    eligible += [name for name, contract in material["coupled_ood_records"].items() if contract["records"]]
    assignments = [batch.case_assignment(index) for index in batch.case_indices]
    assert [item["ood_unit_id"] for item in assignments] == [eligible[slot % len(eligible)] for slot in range(128)]
    assert [item["design_index"] for item in assignments] == [slot % test for slot in range(128)]
    counts = Counter(item["ood_unit_id"] for item in assignments)
    assert batch.scientific_values["parameter_ood"]["allocation_counts"] == counts
    assert max(counts.values()) - min(counts.values()) <= 1
    records = [sampling.sample_case(batch, index).ood_provenance["active_record_id"] for index in _twins_of(batch, two_tailed)]
    first, second = records[:2]
    assert first != second
    assert records == ([first, second] * len(records))[: len(records)]


@pytest.mark.parametrize(
    ("unit", "changed_fields", "changed_scalars", "changed_schedule"),
    [
        ("k_gr", set(), {"k_gr"}, False),
        ("isotherm_factor", set(), {"A_osw", "B_osw"}, True),
        ("dT_init", set(), {"T_init"}, True),
        ("bed.structure.fine_len_x_rel", {"Kxx", "Kxy", "Kyy", "eps_bed"}, set(), False),
        (_DENSITY, {"eps_bed"}, {"rho_bu_dry_ref", "eps_bed_ref"}, False),
        ("pressure_bc.form", {"p_in_bc"}, set(), False),
        ("weather.T_mean", set(), {"T_amb", "T_init"}, True),
        ("heater.timescale", set(), set(), True),
    ],
    ids=["scalar", "isotherm", "start-temperature", "bed-structure", "material-record", "inlet-form", "weather", "heater"],
)
def test_a_twin_differs_from_its_base_case_only_in_what_its_unit_owns(
    generation_config_factory: Any, tmp_path: Path, unit: str, changed_fields: set[str], changed_scalars: set[str], changed_schedule: bool
) -> None:
    """Generate the twin and the test case of its base point: seeds, coordinates and every input the unit does not own agree bit for bit."""
    campaign = _twin_campaign(generation_config_factory, test=16, count=64)
    twins, naturals = _twins(campaign), require_batch(campaign, material_family="lentil", sampling_regime="test")
    case_index = _twins_of(twins, unit)[0]
    base_index = naturals.case_indices[twins.case_assignment(case_index)["design_index"]]
    twin, base = (
        generation.cases.case.generate_case_input_bundle(batch, index, tmp_path / str(index))
        for batch, index in ((twins, case_index), (naturals, base_index))
    )
    assert twin.case_payload["seed_evidence"]["subseeds"] == base.case_payload["seed_evidence"]["subseeds"]
    assert twin.case_payload["block_provenance"] == base.case_payload["block_provenance"]

    values, base_values = twin.case_payload["sampled_values"], base.case_payload["sampled_values"]
    derived = {"isotherm_factor": {"A_osw", "B_osw"}, "dT_init": {"T_init"}, "weather.T_mean": {"T_amb", "T_init"}}
    owned = {_DENSITY: {"rho_bu_dry_ref", "eps_bed_ref"}}.get(unit, {unit}) | derived.get(unit, set())
    assert {name for name in base_values if values[name] != base_values[name]} == owned
    record = twin.case_payload["ood"]["twin"]
    drawn = {name: values[name] for name in owned} if unit == _DENSITY else values[unit]
    assert record == {
        "base_design_kind": "test",
        "base_design_index": twins.case_assignment(case_index)["design_index"],
        "base_case_id": base.case_id,
        "unit": unit,
        "tail": twin.case_payload["ood"]["active_record_id"],
        "value": drawn,
    }
    assert base.case_payload["ood"]["twin"] is None

    stored, reference = (generation.cases.case.read_case_inputs(bundle.directory, bundle.case_payload) for bundle in (twin, base))
    assert {name for name in stored.fields if not np.array_equal(stored.fields[name], reference.fields[name])} == changed_fields
    assert {
        name for (name, value, _unit), (_name, old, _old) in zip(stored.scalars, reference.scalars, strict=True) if value != old
    } == changed_scalars
    assert stored.schedule is not None
    assert reference.schedule is not None
    assert np.array_equal(stored.schedule, reference.schedule) != changed_schedule


def test_a_scalar_draw_outside_its_range_records_its_separation_in_natural_widths(generation_config_factory: Any) -> None:
    """Gap and width of a tail are fractions of the natural width in the transform space; the single natural value of the heater cap has none."""
    twins = _twins(_twin_campaign(generation_config_factory, test=16, count=64))
    registry = twins.scientific_values["material"]["parameter_registry"]

    def separation(unit: str) -> dict[str, Any]:
        return sampling.sample_case(twins, _twins_of(twins, unit)[0]).ood_provenance["selections"][unit]

    names = ("transformed_gap_fraction", "transformed_width_fraction")
    for unit, transform in (("weather.T_mean", float), ("heater.timescale", math.log)):
        natural, tail = ([transform(interval[edge]) for edge in ("lower", "upper")] for interval in (registry[unit], registry[unit]["ood"][0]))
        width = natural[1] - natural[0]
        assert [separation(unit)[name] for name in names] == pytest.approx([(natural[0] - tail[1]) / width, (tail[1] - tail[0]) / width])
    cap = separation("heater.inlet_cap")
    assert cap["transformed_gap"] == pytest.approx(registry["heater.inlet_cap"]["ood"][0]["lower"] - registry["heater.inlet_cap"]["upper"])
    assert set(names).isdisjoint(cap)


@pytest.mark.parametrize("rejected", ["base", "twin"])
def test_a_twin_runs_on_the_accepted_attempt_of_its_base_case(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rejected: str
) -> None:
    """Where only the base needs a second bed the twin takes it under the same weather; a twin that its base's bed does not suit is refused."""
    campaign = _twin_campaign(generation_config_factory, test=16, count=64)
    twins, naturals = _twins(campaign), require_batch(campaign, material_family="lentil", sampling_regime="test")
    case_index = _twins_of(twins, "k_gr")[0]
    base_index = naturals.case_indices[twins.case_assignment(case_index)["design_index"]]
    natural = sampling.sample_case(naturals, base_index).values["k_gr"]
    first_seed = generation.cases.case.case_subseeds(naturals, base_index)["bed"]
    realize, message = fields._generate_spatial_fields_once, "test-owned rejection"

    def realize_or_reject(profile: str, grid: Any, values: Any, *, seeds: Any, **options: Any) -> Any:
        if seeds["bed"] == first_seed and (values["k_gr"] == natural) is (rejected == "base"):
            raise fields.PorositySupportError(message, retryable=True)
        return realize(profile, grid, values, seeds=seeds, **options)

    monkeypatch.setattr(fields, "_generate_spatial_fields_once", realize_or_reject)
    cases = generation.cases.case
    base = cases.generate_case_input_bundle(naturals, base_index, tmp_path / "base")
    if rejected == "twin":
        with pytest.raises(cases.TwinInputsRefusedError, match=message):
            cases.generate_case_input_bundle(twins, case_index, tmp_path / "twin")
        return
    twin = cases.generate_case_input_bundle(twins, case_index, tmp_path / "twin")
    for payload in (base.case_payload, twin.case_payload):
        assert payload["spatial_diagnostics"]["complete_case_support_retry"]["acceptance_attempt"] == 2
    stored, reference = (cases.read_case_inputs(bundle.directory, bundle.case_payload) for bundle in (twin, base))
    assert all(np.array_equal(stored.fields[name], values) for name, values in reference.fields.items())
    np.testing.assert_array_equal(stored.schedule, reference.schedule)


def test_a_twin_keeps_every_base_value_or_is_refused(generation_config_factory: Any, tmp_path: Path) -> None:
    """A unit draws inside one of its tails; where that leaves a value of its base case no support, the twin is refused and the value never moved."""
    campaign = _twin_campaign(generation_config_factory, test=32, count=128)
    twins, naturals = _twins(campaign), require_batch(campaign, material_family="lentil", sampling_regime="test")
    science = twins.scientific_values
    registry, cases = science["material"]["parameter_registry"], generation.cases.case
    refused = []
    for case_index in twins.case_indices:
        assignment = twins.case_assignment(case_index)
        unit = assignment["ood_unit_id"]
        own = {unit, *science["material"]["coupled_ood_records"].get(unit, {}).get("components", ())}
        base = sampling.sample_case(naturals, naturals.case_indices[assignment["design_index"]]).values
        try:
            values = sampling.sample_case(twins, case_index).values
        except seeding.InfeasibleDrawError as error:
            refused.append((case_index, str(error), {f"leaves the base value {name}={base[name]!r} no support" for name in base if name != unit}))
        else:
            changed = {name for name in base if values[name] != base[name]}
            assert {name for name in changed if registry.get(name, {}).get("kind") != "derived"} == own & set(base)
            if tails := registry.get(unit, {}).get("ood"):
                assert any(tail["lower"] <= values[unit] <= tail["upper"] for tail in tails), unit
                assert not registry[unit]["lower"] <= values[unit] <= registry[unit]["upper"], unit
    assert refused
    assert all(any(reason in message for reason in reasons) for _index, message, reasons in refused)
    with pytest.raises(cases.TwinInputsRefusedError, match="leaves the base value"):
        cases.generate_case_input_bundle(twins, refused[0][0], tmp_path / "twin")


def test_a_structural_error_of_a_twin_stops_the_preparation_and_uses_no_test_point(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A packing support that the generator does not know is no property of the draw: the error propagates and the twin stays unreserved."""
    campaign = _twin_campaign(generation_config_factory, test=1, count=1, simulation_profile="steady_flow")
    storage, prepare = tmp_path / "storage", generation.cases.input_generation.generate_input_cases
    lifecycle.create_campaign(campaign, storage_root=storage)
    reference = fields.packing_reference

    def unknown_for_a_twin(values: Any, *, active_ood_unit: str | None, **options: Any) -> dict[str, Any]:
        kind = {} if active_ood_unit is None else {"packing_scatter_support_kind": "unknown"}
        return {**reference(values, active_ood_unit=active_ood_unit, **options), **kind}

    monkeypatch.setattr(fields, "packing_reference", unknown_for_a_twin)
    *naturals, twins = campaign.batches
    for batch in naturals:
        prepare(batch, 1, storage_root=storage)
    with pytest.raises(fields.PorositySupportError, match="Unknown packing scatter support kind"):
        prepare(twins, 1, storage_root=storage)
    records = lifecycle.candidate_records("steady_flow", campaign.source_name, storage_root=storage)
    assert [row["reservation"]["sampling_regime"] for row in records] == ["train", "validation", "test"]


def test_a_count_that_repeats_a_twin_is_refused(generation_config_factory: Any) -> None:
    """With one test point the second turn over the units meets every one-tailed unit on its only base again."""
    with pytest.raises(generation.cases.config.GenerationConfigError, match="repeat a base point, unit and tail"):
        _twin_campaign(generation_config_factory, test=1, count=64, simulation_profile="steady_flow")


def _keep_units(config_path: Path, names: set[str]) -> None:
    """Remove the tails of every bed-field unit but ``names``; the permeability of the material always keeps its own."""
    path = config_path.parent / "bed_fields.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name, entry in payload["parameter_values"].items():
        if name not in names:
            entry.pop("ood", None)
            entry.pop("ood_choices", None)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _reopen(campaign: Any, storage: Path) -> Any:
    """Rebuild a campaign from its frozen files as every continuation does, through a run record with stand-in input identities."""
    stand_in = {"input_generation_id": "input", "source_git_commit": "a" * 40, "case_indices": []}
    run = generation.campaign._new_campaign_manifest(
        campaign,
        run_id=generation.campaign.campaign_run_id(campaign, git_commit="a" * 40),
        requested_commit="a" * 40,
        run_directory=storage,
        scheduler_log_directory=storage,
        storage_root=storage,
        input_sources={batch.batch_name: stand_in for batch in campaign.batches},
    )
    return lifecycle.campaign_from_frozen_run(run)


_UNITS = ["kappa_mean", "bed.perturbations.sign_bias"]


@dataclass(frozen=True)
class _TwinSource:
    """Four test cases (3 to 6) and their four twins (7 to 10), two units of two tails each, with synthetic decisions."""

    campaign: Any
    root: Path
    storage: Path

    @property
    def source(self) -> tuple[str, str]:
        return "steady_flow", self.campaign.source_name

    @property
    def twins(self) -> Any:
        return require_batch(self.campaign, material_family="lentil", sampling_regime="parameter_ood")

    def decide(self, case_index: int, *, failed: bool) -> None:
        """Record a terminal decision; a success names stand-in bytes at the case's canonical artifact path."""
        case_id = f"case_{case_index:04d}"
        case = common.paths.resolve_generation_campaign_case_directory(*self.source, "lentil", case_id, storage_root=self.storage)
        artifact = common.paths.resolve_generation_case_result_directory(case) / common.paths.GENERATION_RESULT_HDF5_FILENAME
        if not failed:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"stand-in")
        lifecycle.decide_candidate(
            *self.source,
            "lentil",
            case_id,
            outcome="failed" if failed else "successful",
            stage="validation",
            failure_class="validation" if failed else None,
            reason_code="synthetic_rejection" if failed else None,
            detail="Synthetic decision",
            case_input_id="input",
            simulation_case_id="simulation",
            case_hdf5_relative=None if failed else artifact.relative_to(self.storage).as_posix(),
            case_hdf5_sha256=None if failed else common.serialization.file_sha256(artifact),
            evidence={},
            storage_root=self.storage,
        )

    def replace_slot(self, batch: Any, *, failed: bool) -> int:
        """Plan, reserve and decide the next replacement of one batch; return its design point."""
        replacement = lifecycle.materialize_replacement_batch(self.campaign, batch.batch_id, storage_root=self.storage)
        generation.cases.input_generation.generate_input_cases(replacement, 1, storage_root=self.storage)
        self.decide(replacement.case_indices[0], failed=failed)
        point = replacement.scientific_values["replacement_design"]["design_index"]
        if batch.sampling_regime != "parameter_ood":
            return point
        twin = sampling.sample_case(replacement, replacement.case_indices[0]).ood_provenance["twin"]
        assert (twin["unit"], twin["tail"], twin["base_design_index"]) == (_UNITS[1], f"{_UNITS[1]}__tail_1", point)
        return point

    def records(self) -> list[dict[str, Any]]:
        """Return the candidates of the twin batch."""
        rows = lifecycle.candidate_records(*self.source, storage_root=self.storage)
        return [row for row in rows if row["reservation"]["batch_id"] == self.twins.batch_id]

    def selected_twins(self) -> list[str]:
        """Return the twins of the Source's exact success membership."""
        rows = lifecycle.selected_successes(*self.source, storage_root=self.storage)
        return [row["reservation"]["case_id"] for row in rows if row["reservation"]["batch_id"] == self.twins.batch_id]


def _decided_twins(generation_config_factory: Any, tmp_path: Path, *, failed: int = 0, undecided: int = 0) -> _TwinSource:
    """Decide every original but the ``undecided`` one, all as solved but the ``failed`` one, at a success rate that tolerates the later failures."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", designs={**_DESIGNS, "test": 4, "parameter_ood": 4})
    _keep_units(config_path, set(_UNITS))
    campaign, storage = generation.cases.config.load_campaign_config(config_path), tmp_path / "storage"
    world = _TwinSource(campaign, lifecycle.create_campaign(campaign, storage_root=storage), storage)
    for original in campaign.batches:
        generation.cases.input_generation.generate_input_cases(original, len(original.case_indices), storage_root=storage)
        for case_index in original.case_indices:
            if case_index != undecided:
                world.decide(case_index, failed=case_index == failed)
    lifecycle.amend_minimum_success_rate(*world.source, "lentil", minimum_success_rate=0.3, reason="Synthetic failures", storage_root=storage)
    return world


@pytest.mark.parametrize(
    ("failed", "decided"),
    [
        (False, (True, {"successful": 4, "selected": 4})),
        (True, (False, {"successful": 4, "unpaired": 1, "missing": 1, "replacement_deficit": 1})),
    ],
)
def test_a_solved_twin_waits_for_the_decision_of_its_base_case(
    generation_config_factory: Any, tmp_path: Path, *, failed: bool, decided: tuple[bool, dict[str, int]]
) -> None:
    """While test point 1 is undecided its solved twin fills no slot, and none is planned or dropped; the decision pairs it or opens its slot."""
    world = _decided_twins(generation_config_factory, tmp_path, undecided=4)

    def twin() -> tuple[bool, dict[str, int]]:
        """Return whether the twin of test point 1 counts, and the counts of its batch that are not zero."""
        rows = {row["case_id"]: row for row in catalog.list_campaign_cases(*world.source, storage_root=world.storage)}
        summary = selection.candidate_summary(world.records(), target=4)
        return rows["case_0008"]["counted"], {name: count for name, count in summary.items() if count and name != "primary"}

    assert twin() == (False, {"successful": 4, "missing": 1})
    world.decide(4, failed=failed)
    assert twin() == decided


@pytest.mark.parametrize("last_failed", [False, True])
def test_a_twin_beside_a_failed_base_is_replaced_on_the_solved_test_points(
    generation_config_factory: Any, tmp_path: Path, *, last_failed: bool
) -> None:
    """The solved twin of a failed base (test point 1) fills no slot; its unit and tail go on over the solved points, the replaced one included.

    The planning waits for the test design. When the last point fails too, the slot is dropped and no unpaired twin counts.
    """
    world = _decided_twins(generation_config_factory, tmp_path, failed=4)
    test = require_batch(world.campaign, material_family="lentil", sampling_regime="test")
    with pytest.raises(lifecycle.NoReplacementError, match="test design"):
        world.replace_slot(world.twins, failed=False)
    assert world.replace_slot(test, failed=False) == 4  # case 11 solves the point after the design in place of the failed base
    points = [world.replace_slot(world.twins, failed=True) for _point in range(3)]
    assert [*points, world.replace_slot(world.twins, failed=last_failed)] == [2, 3, 4, 0]
    with pytest.raises(lifecycle.NoReplacementError, match="deficit is closed"):
        world.replace_slot(world.twins, failed=False)

    assert world.selected_twins() == ["case_0007", "case_0009", "case_0010", *([] if last_failed else ["case_0015"])]
    bases = {row["reservation"]["case_id"]: row["base"]["reservation"]["case_id"] for row in world.records()}
    assert (bases["case_0008"], bases["case_0014"], bases["case_0015"]) == ("case_0004", "case_0011", "case_0003")
    summary = selection.candidate_summary(world.records(), target=4)
    assert (summary["selected"], summary["exhausted"]) == ((3, 1) if last_failed else (4, 0))
    assert [summary[name] for name in ("unpaired", "surplus", "missing", "replacement_deficit")] == [1, 0, 0, 0]
    first = selection.select_successes(world.records(), target=2)  # of more successes than the target the first design points count
    assert [row["reservation"]["case_id"] for row in first] == ["case_0007", "case_0009"]
    reopened = _reopen(world.campaign, world.storage).batches[len(world.campaign.batches) :]
    assert [item.scientific_values["replacement_design"]["design_index"] for item in reopened] == [4, 2, 3, 4, 0]


def test_accepted_twins_stay_balanced_over_units_and_tails_after_failures(generation_config_factory: Any, tmp_path: Path) -> None:
    """A failed twin and its failed retry leave their slot to the same unit and tail, on the next test points that pair has not used.

    A reopened campaign replays exactly these points and refuses another one, or another tail of a keyed assignment.
    """
    world = _decided_twins(generation_config_factory, tmp_path, failed=8)
    campaign, storage, source, batch, root = world.campaign, world.storage, world.source, world.twins, world.root
    # The lower tail holds only point 1; the upper tail of the unit holds point 3, which stays free for the lower one.
    assert [world.replace_slot(batch, failed=failed) for failed in (True, True, False)] == [2, 3, 0]

    reopened = _reopen(campaign, storage).batches[len(campaign.batches) :]
    assert [item.scientific_values["replacement_design"]["design_index"] for item in reopened] == [2, 3, 0]
    plan_path = common.paths.resolve_generation_campaign_plan_path(root)
    record = next(row for row in lifecycle.candidate_records(*source, storage_root=storage) if row["reservation"]["case_id"] == "case_0012")
    path = common.paths.resolve_generation_case_reservation_path(record["case_directory"])
    # The second retry on the point that the first one holds, then an upper-tail slot whose keyed assignment names the lower tail.
    design = {**record["reservation"]["design_evidence"], "design_index": 2}
    design["candidate_id"] = lifecycle._replacement_candidate_id(design)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["batches"][-1]["assignments"][str(batch.case_indices[-1])]["ood_unit_case_index"] = 0
    for altered, content, message in (
        (path, {**record["reservation"], "design_evidence": design, "design_key": design["candidate_id"]}, "design point"),
        (plan_path, plan, "assignments"),
    ):
        recorded = altered.read_bytes()
        altered.write_text(json.dumps(content), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            _reopen(campaign, storage)
        altered.write_bytes(recorded)

    accepted = [
        row["reservation"]["sample"]["ood"]["active_record_id"]
        for row in lifecycle.candidate_records(*source, storage_root=storage)
        if row["reservation"]["batch_id"] == batch.batch_id and row["decision"]["outcome"] == "successful"
    ]
    assert sorted(accepted) == sorted(f"{unit}__tail_{tail}" for unit in _UNITS for tail in (1, 2))


def test_every_density_record_lies_where_the_ood_rule_puts_it() -> None:
    """Loose and dense porosity lie 40 % of the packing band beyond it (15 % gap plus 25 % width), at the unchanged particle density."""
    directory = generation.contracts.materials.material_config_directory()
    for path in sorted(directory.glob("*.yaml")):
        family = path.stem
        material = yaml.safe_load(path.read_text(encoding="utf-8"))
        band, density = material["packing_porosity_mean_support"], material["density_calibration"]
        reach = 0.4 * (band["upper"] - band["lower"])
        particle = density["reference"]["rho_bu_dry_ref"] / (1.0 - density["reference"]["eps_bed_ref"])
        observed = {record["record_id"]: (record["eps_bed_ref"], record["rho_bu_dry_ref"]) for record in density["ood_records"]}
        porosities = {"loose_low_density": band["upper"] + reach, "dense_high_density": band["lower"] - reach}
        expected = {name: pytest.approx((porosity, particle * (1.0 - porosity)), rel=1e-7) for name, porosity in porosities.items()}
        assert observed == expected, family


def test_a_density_record_is_ood_in_porosity_also_where_its_density_stays_natural(generation_config_factory: Any) -> None:
    """The rule places the porosity, so a record whose density lies inside the density support loads and keeps a positive distance."""
    config_path, _template = generation_config_factory(designs={**_DESIGNS, "test": 32, "parameter_ood": 128})
    path = generation.contracts.materials.material_config_directory() / "lentil.yaml"
    material = yaml.safe_load(path.read_text(encoding="utf-8"))
    loose, dense = material["density_calibration"]["ood_records"]
    material["density_calibration"]["rho_bu_dry_ref_support"]["upper"] = 1.05 * dense["rho_bu_dry_ref"]
    path.write_text(yaml.safe_dump(material, sort_keys=False), encoding="utf-8")
    batch = _twins(generation.cases.config.load_campaign_config(config_path))
    for case_index, record in zip(_twins_of(batch, _DENSITY)[:2], (loose, dense), strict=True):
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
        seeds={"bed": 1, "initial_moisture": 2, "packing_scatter": 3, "inlet": 4},
        family_bounds=contract["initial_moisture_bounds"],
        porosity_coupling=contract["porosity_coupling"],
        active_ood_unit=_DENSITY,
    )


def test_a_density_record_changes_the_packing_of_the_bed_and_nothing_else(generation_config_factory: Any) -> None:
    """Loose and dense packing differ in porosity, bulk density and the water it holds; permeability, inlet and moisture stay as drawn."""
    batch = _twins(_twin_campaign(generation_config_factory, test=32, count=128))
    natural = batch.scientific_values["material"]["packing_porosity_mean_support"]
    loose, dense = (sampling.sample_case(batch, case_index).values for case_index in _twins_of(batch, _DENSITY)[:2])
    record = ("rho_bu_dry_ref", "eps_bed_ref")
    beds = [_density_fields(batch, {**loose, **{name: values[name] for name in record}}) for values in (loose, dense)]
    for values, bed in zip((loose, dense), beds, strict=True):
        porosity = bed.columns["eps_bed"]
        density = values["rho_bu_dry_ref"] * (1.0 - porosity) / (1.0 - values["eps_bed_ref"])
        assert (np.mean(porosity), np.mean(density)) == pytest.approx((values["eps_bed_ref"], values["rho_bu_dry_ref"]), rel=1e-12)
        assert bed.metadata["porosity"]["eps_kc_trend"] is None
        recorded = bed.metadata["derived_fields"]
        expected = {"rho_bu_dry_sha256": density, "w_gr_0_sha256": density * bed.columns["X_0_db_field"]}
        assert {name: recorded[name] for name in expected} == {name: fields._array_sha256(array) for name, array in expected.items()}
    means = [float(np.mean(bed.columns["eps_bed"])) for bed in beds]
    assert means[1] < natural["lower"] < natural["upper"] < means[0]
    for name in beds[0].columns.keys() - {"eps_bed"}:
        np.testing.assert_array_equal(beds[0].columns[name], beds[1].columns[name])


def test_a_clipped_bed_that_misses_its_density_record_is_a_failed_draw(generation_config_factory: Any) -> None:
    """Clipping lifts the mean porosity of a dense bed off its record, still below the natural band, and every attempt is refused."""
    batch = _twins(_twin_campaign(generation_config_factory, test=32, count=128))
    dense = sampling.sample_case(batch, _twins_of(batch, _DENSITY)[1]).values
    clipped = {**dense, "eps_min_global": dense["eps_bed_ref"] - 0.002, "porosity.texture_amp": 0.02}
    with pytest.raises(generation.cases.seeding.InfeasibleDrawError, match="does not meet its density record"):
        _density_fields(batch, clipped)
