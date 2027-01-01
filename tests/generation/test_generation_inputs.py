"""Configuration resolution, identity and the formation of the case values.

Responsibilities:
  - Check that authored science and execution values reach the resolved configuration, and that each unusable one is refused
  - Check what enters the scientific identity: the ramp, the coordinate order and the target, never a provenance note
  - Check the wall time and memory of a node job against its case steps
  - Check the isotherm factor and the start temperature, the kappa-mean OOD tails and that every morphology control acts
  - Check that a case record alone gives its weather and heater plan again

Design principles:
  - Scientific identity excludes operational provenance and binds active physical controls
  - Every refusal goes through the public campaign loader, one value per branch

This module does NOT:
  - Execute campaigns or alter maintained scientific configuration
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml

from src import generation
from src.generation.cases import generation_cases_fields as fields
from src.generation.cases import generation_cases_sampling as sampling
from src.generation.cases import generation_cases_seeding as seeding

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_load = generation.cases.config.load_campaign_config


def _edit(path: Path, mutate: Callable[[dict[str, Any]], object]) -> None:
    """Apply one in-place mutation to a test-owned YAML file."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _edit_layer(config_path: Path, layer: str, mutate: Callable[[dict[str, Any]], object]) -> None:
    """Apply one in-place mutation to a layer of a test-owned campaign."""
    _edit(config_path.parent / f"{layer}.yaml", mutate)


def _tolerance(name: str, **values: object) -> Callable[[dict[str, Any]], object]:
    return lambda common: common["validation"][name].update(values)


def _group(group: str, **values: object) -> Callable[[dict[str, Any]], object]:
    return lambda execution: execution[group].update(values)


def _rename_velocity(bed_fields: dict[str, Any]) -> None:
    values = bed_fields["parameter_values"]
    values["airflow.invented_level"] = values.pop("airflow.superficial_velocity")


_SIZE = "memory size <int>M, <int>G or <int>T"
_REFUSED: dict[str, tuple[str, Callable[[dict[str, Any]], object], str]] = {
    "unmapped export column": ("profile", lambda profile: profile["exports"][0]["columns"].update(x=None), r"exports\[0\]\.columns\.x"),
    "renamed coordinate": ("bed_fields", _rename_velocity, r"missing=\['airflow\.superficial_velocity'\], unknown=\['airflow\.invented_level'\]"),
    "product off its factors": (
        "bed_fields",
        lambda bed_fields: bed_fields["parameter_values"]["permeability.anisotropy.ratio_excess"].update(upper=1.3),
        "must equal the product",
    ),
    "initial rtol zero": ("common", _tolerance("transient_initial_state", rtol=0.0), r"initial_state\.rtol must be positive"),
    "initial atol negative": ("common", _tolerance("transient_initial_state", atol=-1.0e-10), r"initial_state\.atol must be non-negative"),
    "initial rtol not finite": ("common", _tolerance("transient_initial_state", rtol=math.nan), "must be a finite real value"),
    "initial atol boolean": ("common", _tolerance("transient_initial_state", atol=True), "must be a finite real value"),
    "initial rtol too wide": ("common", _tolerance("transient_initial_state", rtol=1.0e-3), r"initial_state\.rtol .*no greater than"),
    "initial atol too wide": ("common", _tolerance("transient_initial_state", atol=1.0e-6), r"initial_state\.atol .*no greater than"),
    "bulk rtol too wide": ("common", _tolerance("transient_bulk_moisture", rtol=1.0e-4), r"bulk_moisture\.rtol .*no greater than"),
    "bulk atol too wide": ("common", _tolerance("transient_bulk_moisture", atol=1.0e-8), r"bulk_moisture\.atol .*no greater than"),
    "stop grid between outputs": (
        "common",
        lambda common: common["scientific_fixed_values"]["t_stop_grid"].update(value=1.5),
        r"t_stop_grid \(1\.5 h\).*time\.interval \(1\.0 h\)",
    ),
    "ramp of zero": (
        "operations",
        lambda operations: operations["boundary_schedule"]["startup_ramp"].update(duration_minutes=0.0),
        "strictly positive",
    ),
    "ramp to the last knot": (
        "operations",
        lambda operations: operations["boundary_schedule"]["startup_ramp"].update(duration_minutes=10080.0),
        "end before the last schedule knot",
    ),
    "unknown ramp key": (
        "operations",
        lambda operations: operations["boundary_schedule"]["startup_ramp"].update(max_relative_humidity=0.9),
        r"startup_ramp keys are invalid: missing=\[\], unknown=\['max_relative_humidity'\]",
    ),
    "hard tail off its limit": (
        "operations",
        lambda operations: (tail := operations["parameter_values"]["weather.rh_mean"]["ood"][1]).update(upper=tail["upper"] - 0.01),
        r"weather\.rh_mean\.ood\[1\]\.hard_boundary requires the upper edge .*weather_saturation_limit = ",
    ),
    "hard tail without a limit": (
        "operations",
        lambda operations: operations["parameter_values"]["weather.T_mean"]["ood"][1].update(hard_boundary=True),
        r"weather\.T_mean\.ood\[1\]\.hard_boundary requires the upper edge .*none for this edge",
    ),
    "tail of a full period": (  # wide and distant enough for the other rules, but it repeats hours inside the range
        "operations",
        lambda operations: operations["parameter_values"]["weather.start_hour"].update(ood=[{"lower": 28.0, "upper": 34.0}]),
        r"weather\.start_hour spans one full period",
    ),
    "no node job": ("execution", _group("run", node_jobs=0), "must be an integer >= 1"),
    "fractional node jobs": ("execution", _group("run", node_jobs=1.5), "must be an integer >= 1"),
    "node jobs above the cap": ("execution", _group("run", node_jobs=5), "must be between 1 and 4"),
    "case wider than a node": ("execution", _group("run", cores_per_case=25), r"must not exceed execution\.site\.cores_per_node"),
    "wall time above 72 h": ("execution", _group("node_job", node_job_wall_time="72:00:01"), "must not exceed 72:00:00"),
    "wall time format": ("execution", _group("node_job", node_job_wall_time="6h"), "must use HH:MM:SS"),
    "case memory format": ("execution", _group("node_job", memory_per_case="1.5G"), _SIZE),
    "zero memory": ("execution", _group("node_job", node_memory_overhead="0G"), _SIZE),
    "node memory above its limit": ("execution", _group("node_job", memory_per_case="30G"), "node_memory_limit is 100G"),
    "stall check at zero": (
        "execution",
        _group("rules", stall_stop={"check_after_seconds": 0, "minimum_simulated_seconds": 3600}),
        "needs positive",
    ),
    "negative stall minimum": (
        "execution",
        _group("rules", stall_stop={"check_after_seconds": 900, "minimum_simulated_seconds": -1}),
        "needs positive",
    ),
    "licence switch no boolean": ("execution", _group("rules", license_wait={"enabled": 1, "maximum_wait_seconds": 5}), "must be boolean"),
    "licence wait negative": ("execution", _group("rules", license_wait={"enabled": True, "maximum_wait_seconds": -1}), "must be positive"),
    "licence wait absent": ("execution", _group("rules", license_wait={"enabled": True, "maximum_wait_seconds": None}), "finite real value"),
    "unknown key": ("execution", _group("site", scheduler="slurm"), r"unknown=\['scheduler'\]"),
    "missing key": ("execution", lambda execution: execution["site"].pop("comsol_module"), r"missing=\['comsol_module'\]"),
}


@pytest.mark.parametrize("name", list(_REFUSED))
def test_an_unusable_configuration_value_is_refused_by_the_loader(generation_config_factory: Any, name: str) -> None:
    layer, mutate, message = _REFUSED[name]
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, layer, mutate)
    with pytest.raises((ValueError, TypeError), match=message):
        _load(config_path)


def test_no_retry_does_not_bypass_license_wait_validation(generation_config_factory: Any) -> None:
    """The authored licence rule is validated even under the run flag that switches it off."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution", lambda execution: execution["rules"]["license_wait"].update(enabled="yes"))
    with pytest.raises(TypeError, match="must be boolean"):
        _load(config_path, execution_overrides={"no_retry": True})


def test_authored_values_are_resolved_from_their_layers(generation_config_factory: Any) -> None:
    """Resolve test-owned science and execution values, none of them the default, from their YAML owners."""
    path, _template = generation_config_factory(simulation_profile="transient_drying", natural_count=3)

    def common(layer: dict[str, Any]) -> None:
        layer["grid"].update({"nx": 17, "ny": 11, "Lx": 1.6, "Ly": 1.0})
        layer["time"].update({"start": 0.0, "stop": 84.0, "interval": 0.5})
        layer["scientific_fixed_values"]["T_flow_ref"]["value"] = 301.15
        layer["scientific_fixed_values"]["p_ref"]["value"] = 100000.0
        layer["storage"]["compression_level"] = 6

    def execution(layer: dict[str, Any]) -> None:
        layer["run"].update({"timeout_seconds": 4200, "max_admission_cases": 2, "cores_per_case": 8, "node_jobs": 4})
        layer["rules"]["license_wait"]["maximum_wait_seconds"] = 1800.0
        layer["rules"].pop("stall_stop", None)
        layer["internals"].update({"graceful_stop_reserve_seconds": 300, "poll_interval_seconds": 7})
        layer["node_job"]["node_job_wall_time"] = "02:00:00"
        layer["site"]["partition"] = "long"

    _edit(path, lambda campaign: campaign["sampling"].update(seed_base=12345))
    _edit_layer(path, "common", common)
    _edit_layer(path, "operations", lambda operations: operations["boundary_schedule"]["startup_ramp"].update(duration_minutes=10))
    _edit_layer(path, "execution", execution)
    resolved = _load(path)
    scientific = resolved.batches[0].scientific_values

    assert (resolved.total_case_count, resolved.selected_targets) == (3, {"lentil": 3})
    assert scientific["campaign_seed"] == 12345
    assert (scientific["grid"]["dx"], scientific["grid"]["dy"]) == pytest.approx((0.1, 0.1))
    # 168 intervals: the fewest on which the maintained temporal supports resolve, which the loader checks against common.time.
    assert scientific["time"]["regular_times"] == [index * 0.5 for index in range(169)]
    # Ten authored minutes resolve once to the exact float64 hours that every consumer reads.
    assert scientific["boundary_schedule"]["startup_ramp"] == {"duration_h": 10 / 60}
    assert (scientific["scientific_fixed_values"]["T_flow_ref"], scientific["scientific_fixed_values"]["p_ref"]) == (301.15, 100000.0)
    assert scientific["storage"]["compression_level"] == 6
    runtime, cluster = resolved.execution_values["runtime"], resolved.execution_values["cluster"]
    assert (runtime["timeout_seconds"], runtime["graceful_stop_reserve_seconds"]) == (4200.0, 300.0)
    assert runtime["license_wait"] == {"enabled": True, "maximum_wait_seconds": 1800.0}
    assert "stall_stop" not in runtime  # the rule is optional
    # The fixture site has 24 cores: three 8-core case steps of 1G plus the 1G overhead make a 4G node job.
    assert (cluster["concurrent_cases_per_node"], cluster["node_job_memory"]) == (3, "4G")
    assert (cluster["node_job_wall_time"], cluster["cores_per_case"], cluster["node_jobs"]) == ("02:00:00", 8, 4)
    assert resolved.execution_values["submission"] == {"max_admission_cases": 2, "poll_interval_seconds": 7}
    assert resolved.execution_values["site"]["partition"] == "long"


def test_node_job_wall_time_must_fit_one_case_start(generation_config_factory: Any) -> None:
    """A node job needs more than timeout, licence wait (12 s here), 600 s publication and 120 s step start wait, a fraction rounded up."""
    refused = generation.cases.config.GenerationConfigError
    for wall_time, licence_wait, required in (("00:22:00", False, 1320), ("00:22:12", True, 1332)):
        path, _template = generation_config_factory(timeout=600.0, node_job_wall_time=wall_time, license_retry_enabled=licence_wait)
        with pytest.raises(refused, match=str(required)):
            _load(path)
    path, _template = generation_config_factory(timeout=600.0, node_job_wall_time="00:22:01", license_retry_enabled=False)
    assert _load(path).execution_values["cluster"]["node_job_wall_time"] == "00:22:01"
    assert generation.runtime.cluster.case_step_limits(600.1) == ("00:20:01", 1321)
    with pytest.raises(refused, match="1321"):
        _load(path, execution_overrides={"case_timeout_seconds": 600.1})


def test_node_job_memory_is_rounded_up_to_whole_gib(generation_config_factory: Any) -> None:
    config_path, _template = generation_config_factory(cores_per_case=5, cores_per_node=24)
    _edit_layer(config_path, "execution", _group("node_job", memory_per_case="1500M", node_memory_overhead="600M", node_memory_limit="1T"))
    cluster = _load(config_path).execution_values["cluster"]
    # 24 // 5 = 4 case steps of 1500 MiB plus 600 MiB = 6600 MiB, which Slurm needs as 7 GiB.
    assert (cluster["concurrent_cases_per_node"], cluster["node_job_memory"], cluster["memory_per_case"]) == (4, "7G", "1500M")


@pytest.mark.parametrize("profile", ["transient_drying", "steady_flow"])
def test_the_ramp_enters_the_identity_of_the_transient_task_and_no_draw(generation_config_factory: Any, profile: str) -> None:
    """Another ramp is another transient configuration with the same cases; a steady one records no boundary schedule."""
    config_path, _template = generation_config_factory(simulation_profile=profile, natural_count=3, startup_ramp_duration_h=0.25)
    original = _load(config_path).batches[0]
    _edit_layer(config_path, "operations", lambda operations: operations["boundary_schedule"]["startup_ramp"].update(duration_minutes=22.5))
    changed = _load(config_path).batches[0]

    transient = profile == "transient_drying"
    assert changed.scientific_values.get("boundary_schedule") == ({"startup_ramp": {"duration_h": 0.375}} if transient else None)
    for name in ("scientific_config_digest", "case_input_config_digest", "batch_id"):
        assert (getattr(changed, name) != getattr(original, name)) is transient
    assert (changed.case_indices, changed.seed_base, changed.case_seed(1)) == (original.case_indices, original.seed_base, original.case_seed(1))
    assert sampling.sample_case(changed, 1) == sampling.sample_case(original, 1)


def test_sampling_coordinate_order_is_config_owned_and_identity_bound(generation_config_factory: Any) -> None:
    """Swap the registry order of two coordinates: they swap their design columns, and the design is another one."""
    config_path, _template = generation_config_factory()
    left, right = "bed.structure.cross_scale_corr", "bed.structure.fine_len_x_rel"

    def swap(registry: dict[str, Any]) -> None:
        first, second = registry["parameters"][left], registry["parameters"][right]
        first["sampling_order"], second["sampling_order"] = second["sampling_order"], first["sampling_order"]

    original = _load(config_path)
    _edit_layer(config_path, "registry", swap)
    reordered = _load(config_path)
    before, after = (campaign.batches[0].scientific_values["sampling"]["blocks"]["airflow"]["parameters"] for campaign in (original, reordered))
    assert (before.index(left), before.index(right)) == (after.index(right), after.index(left))
    assert reordered.batches[0].batch_id != original.batches[0].batch_id
    assert reordered.campaign_digest != original.campaign_digest


def test_operation_provenance_does_not_change_scientific_identity(generation_config_factory: Any) -> None:
    """Keep evidence descriptions outside generated-value identity."""
    config_path, _template = generation_config_factory()
    original = _load(config_path)
    _edit_layer(
        config_path,
        "bed_fields",
        lambda bed_fields: bed_fields["parameter_values"]["airflow.superficial_velocity"]["provenance"].update(note="Changed evidence only."),
    )
    changed = _load(config_path)
    assert changed.batches[0].scientific_values != original.batches[0].scientific_values
    assert changed.campaign_digest == original.campaign_digest
    for name in ("scientific_config_digest", "case_input_config_digest", "batch_id"):
        assert getattr(changed.batches[0], name) == getattr(original.batches[0], name)


def test_semantic_seed_derivation_is_stable() -> None:
    """Protect persisted random-substream identity across internal ownership changes."""
    assert seeding.derive_seed(12345, "generation_batch", "profile_a", "material_a", "regime_a", "evaluation_a") == 3247866607
    # A design seed and the scramble it selects fix every point of a design, so a published Source can only be continued with these.
    design_seed = seeding.design_seed(41, "lentil", "train", recipe="recipe_a")
    assert (design_seed, sampling.select_scramble(design_seed, 6, 4)[:2]) == (818987781, (39, 4059069045))


def test_practical_safe_storage_rounding_uses_half_percent_wb() -> None:
    """Round exact safe-storage evidence deterministically to the half wet-basis percentage-point grid."""
    rounding = generation.contracts.materials.practical_target_moisture_wb
    assert (rounding(0.11894), rounding(0.14315), rounding(0.135)) == pytest.approx((0.12, 0.145, 0.135))
    assert rounding(0.1325) == pytest.approx(0.135)  # the quarter point is a tie and rounds half up


def test_the_target_on_the_half_point_grid_reaches_the_solver_and_the_identity(generation_config_factory: Any, tmp_path: Path) -> None:
    config_path, _template = generation_config_factory(simulation_profile="transient_drying")
    material_path = config_path.parents[2] / "physical_model/materials/lentil.yaml"
    batches = []
    for target in (0.13, 0.125):
        _edit(material_path, lambda material, target=target: material["target_moisture"].update(target_moisture_wb=target))
        batches.append(_load(config_path).batches[0])
        bundle = generation.cases.case.generate_case_input_bundle(batches[-1], 1, tmp_path / str(target))
        assert {entry.name: entry.value for entry in bundle.scalar_entries}["X_target_wb"] == pytest.approx(target)
    whole, half = batches
    assert whole.scientific_config_digest != half.scientific_config_digest
    assert whole.case_input_config_digest != half.case_input_config_digest
    _edit(material_path, lambda material: material["target_moisture"].update(target_moisture_wb=0.1325))
    with pytest.raises(ValueError, match="half wet-basis percentage point"):
        _load(config_path)


def test_the_isotherm_factor_and_the_start_temperature_act_once_where_the_case_values_are_formed(
    generation_config_factory: Any, tmp_path: Path
) -> None:
    """The solver gets the factored isotherm and the grain's own temperature, and the start air is in equilibrium at both."""
    path, _template = generation_config_factory(natural_count=1)
    factors = {"lower": 0.9, "upper": 1.2, "nominal": 1.0, "ood": [{"lower": 1.25, "upper": 1.4}]}
    offsets = {"lower": 0.0, "upper": 10.0, "nominal": 4.0, "ood": [{"lower": 11.5, "upper": 14.0}]}
    _edit_layer(path, "bed_fields", lambda bed_fields: bed_fields["parameter_values"]["isotherm_factor"].update(factors))
    _edit_layer(path, "operations", lambda operations: operations["parameter_values"]["dT_init"].update(offsets))
    config = _load(path).batches[0]
    reference = config.scientific_values["material"]["parameter_registry"]["oswin"]["sets"][0]["values"]
    factor, warmer = 1.15, 7.5
    neutral, changed = (
        generation.cases.case.generate_case_input_bundle(config, 1, tmp_path / name, intervention=intervention)
        for name, intervention in (
            ("neutral", {"isotherm_factor": 1.0, "dT_init": 0.0}),
            ("changed", {"isotherm_factor": factor, "dT_init": warmer}),
        )
    )

    def handed(bundle: Any) -> dict[str, float]:
        return {entry.name: entry.value for entry in bundle.scalar_entries}

    ambient = changed.case_payload["sampled_values"]["T_amb"]
    assert {name: handed(neutral)[name] for name in ("A_osw", "B_osw", "T_init")} == {
        "A_osw": reference["A_osw_ref"],
        "B_osw": reference["B_osw_ref"],
        "T_init": ambient,
    }
    expected = {"A_osw": factor * reference["A_osw_ref"], "B_osw": factor * reference["B_osw_ref"], "T_init": ambient + warmer}
    assert handed(changed) == handed(neutral) | expected
    assert (changed.case_payload["sampled_values"]["isotherm_factor"], changed.case_payload["sampled_values"]["dT_init"]) == (factor, warmer)

    stored = generation.cases.case.read_case_inputs(changed.directory, changed.case_payload)
    assert stored.schedule is not None
    start_time, start_temperature, start_ratio = stored.schedule[0]
    isotherm = expected["A_osw"] + expected["B_osw"] * (ambient + warmer - 273.15)
    ratio = (100.0 * stored.fields["X_0_db_field"][0] / isotherm) ** (1.0 / reference["C_osw"])
    humidity = float(np.mean(ratio / (1.0 + ratio)))
    schedules = generation.cases.schedule
    expected_ratio = schedules.relative_humidity_to_humidity_ratio(np.asarray([humidity]), np.asarray([ambient + warmer]), pressure=101325.0)[0]
    assert (start_time, start_temperature) == (0.0, ambient + warmer)
    assert start_ratio == pytest.approx(expected_ratio, rel=1e-10)


def test_a_factored_isotherm_cites_its_material_record_beside_the_factor(generation_config_factory: Any) -> None:
    """The effective A_osw and B_osw name the sources of the factor and those of the material whose coefficients it scales."""
    config_path, _template = generation_config_factory()
    source = "chickpea_oswin_source"  # one that the factor does not cite
    _edit(
        config_path.parents[2] / "physical_model/materials/lentil.yaml",
        lambda material: material["oswin"]["provenance"].update(source_refs=[source]),
    )
    provenance = _load(config_path).batches[0].scientific_values["material"]["effective_parameter_provenance"]
    factor_sources = provenance["isotherm_factor"]["source_refs"]
    assert factor_sources
    assert source not in factor_sources
    for name in ("A_osw", "B_osw"):
        assert provenance[name]["source_refs"] == [*factor_sources, source]


def test_a_case_record_alone_gives_its_weather_and_heater_plan_again(generation_config_factory: Any, tmp_path: Path) -> None:
    """Draw the plan from case.json: sampled values, knots, seeds, pressure and the authored weather constants, both of which change it."""
    path, _template = generation_config_factory(natural_count=1)
    authored = {"weather_timescale": 50.0, "weather_saturation_limit": 0.94}

    def author(common_layer: dict[str, Any]) -> None:
        for name, value in authored.items():
            common_layer["scientific_fixed_values"][name]["value"] = value

    _edit_layer(path, "common", author)
    humidity = {"lower": 0.55, "upper": 0.85, "nominal": 0.72, "ood": [{"lower": 0.9, "upper": 0.94, "hard_boundary": True}]}
    swing = {"lower": 3.0, "upper": 8.0, "nominal": 5.0, "ood": [{"lower": 9.0, "upper": 11.0}]}
    ranges = {"weather.rh_mean": humidity, "weather.day_half_range": swing}
    _edit_layer(path, "operations", lambda operations: [operations["parameter_values"][name].update(values) for name, values in ranges.items()])
    dewy_nights = {"weather.rh_mean": 0.85, "weather.day_half_range": 7.5}
    bundle = generation.cases.case.generate_case_input_bundle(_load(path).batches[0], 1, tmp_path / "case", intervention=dewy_nights)

    case = json.loads((bundle.directory / "case.json").read_text(encoding="utf-8"))
    record, schedules = case["schedule_diagnostics"], generation.cases.schedule
    grid = record["boundary_handoff"]["canonical_regular_grid"]
    clock = {"regular_times": np.arange(grid["node_count"]) * grid["interval_h"], "interval": grid["interval_h"]}
    seeds = {name: case["seed_evidence"]["subseeds"][name] for name in schedules.SCHEDULE_STREAMS}
    recorded = {entry["name"]: entry["value"] for entry in (record["conversion_pressure"], *record["weather_constants"])}
    again = schedules.generate_schedule(case["sampled_values"], clock, recorded, seeds=seeds)

    stored = generation.cases.case.read_case_inputs(bundle.directory, case).schedule
    assert stored is not None
    assert again.metadata["source_air_temperature_K"] == record["source_air_temperature_K"]
    assert again.values[0].tolist() == record["boundary_handoff"]["canonical_start_row"]
    np.testing.assert_array_equal(again.values[1:], stored[1 - grid["node_count"] :])  # the ramp ends before the second knot
    assert {name: recorded[name] for name in authored} == authored
    for name, maintained in (("weather_timescale", 35.0), ("weather_saturation_limit", 0.95)):
        other = schedules.generate_schedule(case["sampled_values"], clock, {**recorded, name: maintained}, seeds=seeds)
        assert np.any(other.values != again.values)


def test_kappa_mean_ood_tails_map_to_their_porosity_tails_through_field_generation(generation_config_factory: Any) -> None:
    """Keep each authored permeability tail on its mapped porosity tail in the realized fields."""
    config = _load(generation_config_factory(simulation_profile="steady_flow")[0]).batches[0]
    coupling = config.scientific_values["material"]["porosity_coupling"]
    natural, tails = coupling["natural_porosity_support"], coupling["kappa_ood_porosity_supports"]
    base_values = dict(sampling.sample_case(config, 1).values)
    guards = {name: float(base_values[name]) for name in ("eps_min_global", "eps_max_global")}
    assert tails
    for direction, tail in tails.items():
        for edge in ("lower", "upper"):
            mapped = generation.contracts.porosity.solve_reference_porosity(tail[f"kappa_{edge}"], coupling["A_KC_reference"], **guards)
            assert mapped == pytest.approx(tail[f"porosity_{edge}"], rel=0.0, abs=2e-15)
        diagnostics = fields.generate_spatial_fields(
            config.profile.id,
            config.scientific_values["grid"],
            {**base_values, "kappa_mean": math.sqrt(tail["kappa_lower"] * tail["kappa_upper"])},
            seeds={"bed": 101, "packing_scatter": 303, "inlet": 505},
            family_bounds=None,
            porosity_coupling=coupling,
            active_ood_unit="kappa_mean",
        ).metadata["porosity"]
        assert diagnostics["packing_scatter_support_kind"] == f"kappa_mean_ood_{direction}"
        means = (diagnostics["eps_reference"], diagnostics["eps_bed_mean"])
        assert max(means) < natural["lower"] if direction == "lower" else min(means) > natural["upper"]
        assert guards["eps_min_global"] <= diagnostics["eps_bed_min"] < diagnostics["eps_bed_max"] <= guards["eps_max_global"]


_BED_CONTROLS = (
    *(f"bed.structure.{name}" for name in ("coarse_len_rel", "fine_len_x_rel", "fine_len_y_rel", "coarse_weight", "cross_scale_corr")),
    *(f"bed.perturbations.{name}" for name in ("amplitude", "granularity", "sign_bias")),
)
_MOISTURE_CONTROLS = (
    "initial_moisture.mean_db",
    "initial_moisture.amplitude_db",
    *(f"initial_moisture.structure.{name}" for name in ("coarse_len_rel", "fine_len_x_rel", "fine_len_y_rel", "coarse_weight", "cross_scale_corr")),
)


def test_each_sampled_morphology_control_changes_its_owned_field(generation_config_factory: Any) -> None:
    """Move each of the 15 controls to its farther feasible edge: the bed fields or the initial moisture change; a too wet field is refused."""
    batch = _load(generation_config_factory()[0]).batches[0]
    material, values = batch.scientific_values["material"], sampling.sample_case(batch, 1).values
    registry, bounds = material["parameter_registry"], material["initial_moisture_bounds"]
    mean, amplitude = values["initial_moisture.mean_db"], values["initial_moisture.amplitude_db"]
    amplitudes = registry["initial_moisture.amplitude_db"]
    edges = {name: (registry[name]["lower"], registry[name]["upper"]) for name in (*_BED_CONTROLS, *_MOISTURE_CONTROLS)}
    edges["initial_moisture.mean_db"] = (bounds["lower"] + amplitude, bounds["upper"] - amplitude)
    edges["initial_moisture.amplitude_db"] = (amplitudes["lower"], min(amplitudes["upper"], mean - bounds["lower"], bounds["upper"] - mean))
    # With a mean half an amplitude below the upper natural bound, the wettest cell would lie half an amplitude above it.
    too_wet = {**values, "initial_moisture.mean_db": bounds["upper"] - 0.5 * amplitude}
    with pytest.raises(ValueError, match="exceeds the no-clipping bound"):
        generation.contracts.materials.initial_moisture_generation_bounds(material, too_wet, active_ood_unit=None)

    def columns(**changed: float) -> dict[str, np.ndarray]:
        return fields.generate_spatial_fields(
            "transient_drying",
            batch.scientific_values["grid"],
            {**values, **changed},
            seeds={"bed": 101, "packing_scatter": 303, "initial_moisture": 404, "inlet": 505},
            family_bounds=bounds,
            porosity_coupling=material["porosity_coupling"],
            active_ood_unit=None,
        ).columns

    baseline = columns()
    for name, candidates in edges.items():
        value = max(candidates, key=lambda edge, name=name: abs(edge - values[name]))
        complement = {name.replace("coarse_weight", "fine_weight"): 1.0 - value} if name.endswith("coarse_weight") else {}
        owned = ("Kxx", "Kxy", "Kyy", "eps_bed") if name in _BED_CONTROLS else ("X_0_db_field",)
        generated = columns(**{name: value, **complement})
        scale = max(np.max(np.abs(baseline[field])) for field in owned)
        assert max(np.max(np.abs(generated[field] - baseline[field])) for field in owned) > 1e-10 * scale, name
