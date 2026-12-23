"""Final configuration, naming, ownership, sampling, and domain contracts.

Responsibilities:
  - Check config-owned sampling, source sentinels, scalar handoff, startup, stop grid, and retry policy
  - Check that raw input admission binds the recorded startup to the startup of the stored initial moisture field
  - Check the base inlet pressure derived from the sampled target superficial velocity and its OOD tail
  - Check that an OOD tail is exempt from the width rule only when it ends at its configured hard limit

Design principles:
  - Scientific identity excludes operational provenance and binds active physical controls

This module does NOT:
  - Execute campaigns or alter maintained scientific configuration
"""

from __future__ import annotations

import copy
import hashlib
import io
import math
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
import yaml

from src import common, domain, generation
from src.generation.cases import generation_cases_fields as fields
from src.generation.cases import generation_cases_sampling as sampling
from src.generation.cases import generation_cases_seeding as seeding
from src.generation.validation import generation_validation_sentinels as sentinels

if TYPE_CHECKING:
    from collections.abc import Callable

if TYPE_CHECKING:
    from pathlib import Path


def _edit_layer(config_path: Path, layer: str, mutate: Callable[[dict[str, Any]], None]) -> None:
    """Apply one in-place mutation to a test-owned layered campaign YAML file."""
    path = config_path.parent / layer
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _set_license_wait(updates: dict[str, object]) -> Callable[[dict[str, Any]], None]:
    """Return a mutation setting keys of ``rules.license_wait``."""

    def mutate(execution: dict[str, Any]) -> None:
        execution["rules"]["license_wait"].update(updates)

    return mutate


@pytest.mark.parametrize("profile", ["steady_flow", "transient_drying"])
def test_small_configuration_controls_membership_and_sampling(generation_config_factory: Any, profile: str) -> None:
    """Resolve a nondefault small source design with a stable sampling order."""
    path, _template = generation_config_factory(
        simulation_profile=profile,
        campaign_purpose="source_generation",
        natural_count=5,
    )
    campaign = generation.cases.config.load_campaign_config(path)
    assert campaign.total_case_count == 5
    assert campaign.profile.id == profile
    assert campaign.selected_targets == {"lentil": 5}
    assert campaign.dataset_packages == ()
    for batch in campaign.batches:
        design = batch.scientific_values["sampling"]
        assert (design["recipe"], design["digest_point_count"]) == (sampling.DESIGN_RECIPE, 5)
        # One sequence over all blocks: the block columns tile the design dimensions in block order.
        columns = [block["columns"] for block in design["blocks"].values()]
        assert [start for start, _stop in columns] == [0, *(stop for _start, stop in columns[:-1])]
        assert columns[-1][1] == design["dimensions"]


def test_kappa_mean_ood_tails_map_to_their_porosity_tails_through_field_generation(generation_config_factory: Any) -> None:
    """Keep each authored permeability tail on its mapped porosity tail in the realized fields."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow")
    config = generation.cases.config.load_generation_config(
        config_path,
        only_batch=generation.cases.config.build_batch_name("steady_flow", "lentil", "test"),
    )
    coupling = config.scientific_values["material"]["porosity_coupling"]
    natural = coupling["natural_porosity_support"]
    base_values = dict(sampling.sample_case(config, 1).values)
    lower_guard = float(base_values["eps_min_global"])
    upper_guard = float(base_values["eps_max_global"])
    assert set(coupling["kappa_ood_porosity_supports"]) == {"lower", "upper"}
    for direction, tail in coupling["kappa_ood_porosity_supports"].items():
        for kappa_key, porosity_key in (("kappa_lower", "porosity_lower"), ("kappa_upper", "porosity_upper")):
            mapped = generation.contracts.porosity.solve_reference_porosity(
                float(tail[kappa_key]),
                float(coupling["A_KC_reference"]),
                eps_min_global=lower_guard,
                eps_max_global=upper_guard,
            )
            assert mapped == pytest.approx(float(tail[porosity_key]), rel=0.0, abs=2e-15)
        values = {**base_values, "kappa_mean": math.sqrt(float(tail["kappa_lower"]) * float(tail["kappa_upper"]))}
        diagnostics = fields.generate_spatial_fields(
            config.profile.id,
            config.scientific_values["grid"],
            values,
            seeds={name: seeding.derive_seed(7, "kappa_ood", direction, name) for name in ("bed", "packing_scatter")},
            family_bounds=None,
            porosity_coupling=coupling,
            active_ood_unit="kappa_mean",
        ).metadata["porosity"]
        assert diagnostics["packing_scatter_support_kind"] == f"kappa_mean_ood_{direction}"
        if direction == "lower":
            assert max(diagnostics["eps_reference"], diagnostics["eps_bed_mean"]) < float(natural["lower"])
        else:
            assert min(diagnostics["eps_reference"], diagnostics["eps_bed_mean"]) > float(natural["upper"])
        assert diagnostics["eps_bed_min"] >= lower_guard
        assert diagnostics["eps_bed_max"] <= upper_guard


def test_source_sentinels_reject_wrong_purpose_profile_and_missing_natural_support_batch(
    generation_config_factory: Any,
) -> None:
    """Keep the current Source inventory and purpose admission fail-closed."""
    steady_path, _steady_template = generation_config_factory(simulation_profile="steady_flow", campaign_purpose="source_generation")
    steady = generation.cases.config.load_campaign_config(steady_path)

    with pytest.raises(ValueError, match="lacks a natural-support batch"):
        sentinels.inspect_sentinel_workload(replace(steady, batches=()))
    with pytest.raises(ValueError, match="not a Source campaign"):
        sentinels.inspect_sentinel_workload(replace(steady, campaign_purpose="other"))


def test_semantic_seed_derivation_is_stable() -> None:
    """Protect persisted random-substream identity across internal ownership changes."""
    assert (
        seeding.derive_seed(
            12345,
            "generation_batch",
            "profile_a",
            "material_a",
            "regime_a",
            "evaluation_a",
        )
        == 3247866607
    )


def test_incomplete_mapping_declaration_is_discovery_only(
    generation_config_factory: Any,
) -> None:
    """Permit structural discovery only when executable mappings are not required."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow")
    _edit_layer(config_path, "profile.yaml", lambda profile: profile["exports"][0]["columns"].update(x=None))

    campaign = generation.cases.config.load_campaign_config(config_path, require_executable=False)
    assert "x" not in campaign.batches[0].scientific_values["output_contract"]["exports"][0]["columns"]
    with pytest.raises(
        generation.cases.config.GenerationConfigError,
        match="incomplete; an explicit executable mapping declaration is required",
    ):
        generation.cases.config.load_campaign_config(config_path)


def test_parameter_ood_allocation_covers_eligible_units_evenly() -> None:
    """Project configured OOD units and allocate compact cases evenly."""
    family_contract = {
        "parameter_registry": {
            "thermal_interval": {
                "kind": "interval",
                "ood_group": "thermal",
                "ood": [{"lower": 1.0, "upper": 2.0}],
            },
            "flow_mode": {
                "kind": "categorical",
                "ood_group": "flow",
                "ood_choices": ["high"],
            },
            "inactive_interval": {
                "kind": "interval",
                "ood_group": "inactive",
                "ood": [{"lower": 3.0, "upper": 4.0}],
            },
        },
        "coupled_ood_records": {
            "sorption_record": {
                "ood_group": "thermal",
                "records": [{"A": 1.0}],
            }
        },
    }

    eligible = sampling.eligible_ood_units(
        family_contract,
        groups=("thermal", "flow"),
    )
    allocation = sampling.allocate_ood_units(eligible, case_count=7)
    counts = {unit["unit_id"]: sum(assigned["unit_id"] == unit["unit_id"] for assigned in allocation) for unit in eligible}

    assert [unit["unit_id"] for unit in eligible] == [
        "thermal_interval",
        "flow_mode",
        "sorption_record",
    ]
    assert min(counts.values()) >= 1
    assert max(counts.values()) - min(counts.values()) <= 1
    assert [assigned["unit_id"] for assigned in allocation[:3]] == [unit["unit_id"] for unit in eligible]


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("rtol", 0.0, "rtol must be positive"),
        ("rtol", -1.0e-4, "rtol must be positive"),
        ("atol", -1.0e-10, "atol must be non-negative"),
        ("rtol", float("nan"), "must be a finite real value"),
        ("atol", float("inf"), "must be a finite real value"),
        ("rtol", "1e-4", "must be a finite real value"),
        ("atol", True, "must be a finite real value"),
        ("rtol", 1.0e-3, "no greater than"),
        ("atol", 1.0e-6, "no greater than"),
    ],
)
def test_transient_initial_state_tolerance_validation(
    generation_config_factory: Any,
    key: str,
    value: object,
    message: str,
) -> None:
    """Reject malformed or unsafe semantic initial-state tolerances."""
    config_path, _template = generation_config_factory()
    common_path = config_path.parent / "common.yaml"
    common = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    common["validation"]["transient_initial_state"][key] = value
    common_path.write_text(yaml.safe_dump(common, sort_keys=False), encoding="utf-8")

    with pytest.raises(generation.cases.config.GenerationConfigError, match=message):
        generation.cases.config.load_campaign_config(config_path)


def test_startup_ramp_identity_ignores_inactive_policy_and_binds_active_behavior(
    generation_config_factory: Any,
) -> None:
    """Bind enabled ramp behavior while excluding disabled policy values from identity."""
    transient_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        startup_ramp_enabled=False,
        startup_ramp_duration_h=0.25,
    )
    disabled = generation.cases.config.load_campaign_config(transient_path).batches[0]
    operations_path = transient_path.parent / "operations.yaml"
    operations = yaml.safe_load(operations_path.read_text(encoding="utf-8"))

    operations["boundary_schedule"]["startup_ramp"]["duration_minutes"] = 22.5
    operations_path.write_text(yaml.safe_dump(operations, sort_keys=False), encoding="utf-8")
    inactive_policy_changed = generation.cases.config.load_campaign_config(transient_path).batches[0]
    assert inactive_policy_changed.scientific_values["boundary_schedule"]["startup_ramp"] == {"enabled": False, "duration_h": 0.375}
    assert inactive_policy_changed.scientific_config_digest == disabled.scientific_config_digest
    assert inactive_policy_changed.case_input_config_digest == disabled.case_input_config_digest
    assert inactive_policy_changed.batch_id == disabled.batch_id

    operations["boundary_schedule"]["startup_ramp"]["enabled"] = True
    operations_path.write_text(yaml.safe_dump(operations, sort_keys=False), encoding="utf-8")
    enabled = generation.cases.config.load_campaign_config(transient_path).batches[0]
    assert enabled.scientific_config_digest != disabled.scientific_config_digest
    assert enabled.case_input_config_digest != disabled.case_input_config_digest
    assert enabled.batch_id != disabled.batch_id

    operations["boundary_schedule"]["startup_ramp"]["duration_minutes"] = 7.5
    operations_path.write_text(yaml.safe_dump(operations, sort_keys=False), encoding="utf-8")
    active_duration_changed = generation.cases.config.load_campaign_config(transient_path).batches[0]
    assert active_duration_changed.scientific_config_digest != enabled.scientific_config_digest
    assert active_duration_changed.case_input_config_digest != enabled.case_input_config_digest
    assert active_duration_changed.batch_id != enabled.batch_id

    steady_path, _template = generation_config_factory(
        simulation_profile="steady_flow",
        startup_ramp_enabled=True,
        startup_ramp_duration_h=0.25,
    )
    original_steady = generation.cases.config.load_campaign_config(steady_path).batches[0]
    steady_operations_path = steady_path.parent / "operations.yaml"
    steady_operations = yaml.safe_load(steady_operations_path.read_text(encoding="utf-8"))
    steady_operations["boundary_schedule"]["startup_ramp"]["duration_minutes"] = 22.5
    steady_operations_path.write_text(yaml.safe_dump(steady_operations, sort_keys=False), encoding="utf-8")
    changed_steady = generation.cases.config.load_campaign_config(steady_path).batches[0]

    assert "boundary_schedule" not in changed_steady.scientific_values
    assert changed_steady.scientific_config_digest == original_steady.scientific_config_digest
    assert changed_steady.case_input_config_digest == original_steady.case_input_config_digest
    assert changed_steady.batch_id == original_steady.batch_id


@pytest.mark.parametrize("enabled", [True, False])
def test_identity_projection_refuses_a_resolved_ramp_policy_of_the_earlier_contract(generation_config_factory: Any, enabled: bool) -> None:
    """Validate a persisted resolved ramp policy before its identity projection: the removed RH ceiling is refused, active or not."""
    config_path, _template = generation_config_factory(simulation_profile="transient_drying", startup_ramp_enabled=enabled)
    scientific = copy.deepcopy(generation.cases.config.load_campaign_config(config_path).batches[0].scientific_values)
    scientific["boundary_schedule"]["startup_ramp"]["max_relative_humidity"] = 0.9

    with pytest.raises(generation.cases.config.GenerationConfigError, match="earlier startup contract"):
        generation.cases.config.compute_scientific_config_digest(scientific)


def test_identity_projection_refuses_an_incomplete_resolved_disabled_ramp_and_reprojects_a_projected_one(generation_config_factory: Any) -> None:
    """Refuse a resolved disabled ramp without duration_h, while the identity payload's disabled ramp re-projects to itself.

    The identity payload, which each case HDF5 persists, drops the provenance records that every resolved configuration carries.
    """
    config_path, _template = generation_config_factory(simulation_profile="transient_drying", startup_ramp_enabled=False)
    batch = generation.cases.config.load_campaign_config(config_path).batches[0]
    identity = generation.cases.config.scientific_config_identity_payload(batch.scientific_values)
    assert identity["boundary_schedule"] == {"startup_ramp": {"enabled": False}}
    assert generation.cases.config.scientific_config_identity_payload(identity) == identity
    assert generation.cases.config.compute_scientific_config_digest(identity) == batch.scientific_config_digest
    resolved = copy.deepcopy(batch.scientific_values)
    resolved["boundary_schedule"]["startup_ramp"] = {"enabled": False}

    with pytest.raises(generation.cases.config.GenerationConfigError, match="earlier startup contract"):
        generation.cases.config.compute_scientific_config_digest(resolved)


def test_startup_ramp_does_not_change_sampling_or_case_membership(
    generation_config_factory: Any,
) -> None:
    """Keep deterministic preprocessing outside the DoE and seed plan."""
    config_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        natural_count=3,
    )
    original = generation.cases.config.load_campaign_config(config_path).batches[0]
    original_sample = generation.cases.sampling.sample_case(original, 1)
    operations_path = config_path.parent / "operations.yaml"
    operations = yaml.safe_load(operations_path.read_text(encoding="utf-8"))
    operations["boundary_schedule"]["startup_ramp"]["duration_minutes"] = 7.5
    operations_path.write_text(
        yaml.safe_dump(operations, sort_keys=False),
        encoding="utf-8",
    )

    changed = generation.cases.config.load_campaign_config(config_path).batches[0]
    changed_sample = generation.cases.sampling.sample_case(changed, 1)

    assert changed.case_indices == original.case_indices
    assert changed.seed_base == original.seed_base
    assert changed.case_seed(1) == original.case_seed(1)
    assert changed_sample.values == original_sample.values
    assert changed_sample.units == original_sample.units
    assert changed_sample.block_provenance == original_sample.block_provenance
    assert changed_sample.coupled_selections == original_sample.coupled_selections
    assert changed.scientific_config_digest != original.scientific_config_digest


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("enabled", "true", "enabled must be boolean"),
        ("duration_minutes", 0.0, "strictly positive and end before the last schedule knot"),
        ("duration_minutes", 10080.0, "strictly positive and end before the last schedule knot"),
        ("initial_equilibrium_rh_dry_margin", 0.05, r"keys are invalid: missing=\[\], unknown=\['initial_equilibrium_rh_dry_margin'\]"),
        ("max_relative_humidity", 0.9, r"keys are invalid: missing=\[\], unknown=\['max_relative_humidity'\]"),
    ],
    ids=("enabled_text", "zero_duration", "ends_at_last_knot", "removed_margin", "removed_ceiling"),
)
def test_startup_ramp_configuration_is_strict(
    generation_config_factory: Any,
    key: str,
    value: object,
    message: str,
) -> None:
    """Reject malformed ramp values, a ramp reaching the last schedule knot (168 h, not an interval), and the removed margin and ceiling keys."""
    config_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        startup_ramp_enabled=True,
        startup_ramp_duration_h=0.25,
    )
    operations_path = config_path.parent / "operations.yaml"
    operations = yaml.safe_load(operations_path.read_text(encoding="utf-8"))
    operations["boundary_schedule"]["startup_ramp"][key] = value
    operations_path.write_text(yaml.safe_dump(operations, sort_keys=False), encoding="utf-8")

    with pytest.raises(generation.cases.config.GenerationConfigError, match=message):
        generation.cases.config.load_campaign_config(config_path)


@pytest.mark.parametrize("tamper", ["cell_count", "initial_moisture"])
def test_raw_admission_binds_the_startup_record_to_the_stored_initial_moisture(generation_config_factory: Any, tmp_path: Path, tamper: str) -> None:
    """Refuse a startup record that is self-consistent but not the startup of the stored float64 inputs.

    A recorded inlet-row cell count of nx + 1 needs no other change; a drier stored moisture field under the unchanged
    schedule is resealed into every case identity, so only the re-derived startup can tell.
    """
    config_path, _template = generation_config_factory(simulation_profile="transient_drying", natural_count=1, grid_overrides={"nx": 9, "ny": 6})
    case_service = generation.cases.case
    bundle = case_service.generate_case_input_bundle(generation.cases.config.load_campaign_config(config_path).batches[0], 1, tmp_path / "case")
    generation.cases.admission.admit_input_case(bundle.directory, source_id="bound", label="bound case")
    payload = copy.deepcopy(bundle.case_payload)
    if tamper == "cell_count":
        payload["schedule_diagnostics"]["boundary_handoff"]["startup_ramp"]["inlet_row_cell_count"] += 1
    else:
        stored = case_service.read_case_inputs(bundle.directory, payload)
        fields = {**stored.fields, "X_0_db_field": 0.99 * stored.fields["X_0_db_field"]}
        payload["input_files"] = case_service._write_case_inputs(
            bundle.directory, payload["input_contract"], fields=fields, scalars=stored.scalars, schedule=stored.schedule
        )
        payload["case_input_id"] = case_service.compute_case_input_id(payload)
        payload["simulation_case_id"] = case_service.compute_simulation_case_id(payload)
    common.serialization.atomic_write_json(bundle.directory / "case.json", payload)

    with pytest.raises(ValueError, match="not the startup of the stored initial moisture field"):
        generation.cases.admission.admit_input_case(bundle.directory, source_id="tampered", label="tampered case")


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("rules", "maximum_failed_cases", 3, r"execution\.rules keys are invalid: missing=\[\], unknown=\['maximum_failed_cases'\]"),
        ("run", "node_jobs", 0, "must be an integer >= 1"),
        ("run", "node_jobs", 1.5, "must be an integer >= 1"),
        ("run", "node_jobs", 5, "must be between 1 and 4"),
    ],
)
def test_execution_count_limits_reject_invalid_domains(
    generation_config_factory: Any,
    section: str,
    key: str,
    value: object,
    message: str,
) -> None:
    """Reject invalid node-job counts and a global failure threshold, which the per-batch minimum success rate replaces."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution.yaml", lambda execution: execution[section].update({key: value}))

    with pytest.raises(generation.cases.config.GenerationConfigError, match=message):
        generation.cases.config.load_campaign_config(config_path)


def test_execution_accepts_the_full_per_user_node_job_cap(generation_config_factory: Any) -> None:
    """The cap of four node jobs is a valid execution choice, not only the default two."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution.yaml", lambda execution: execution["run"].update({"node_jobs": 4}))

    config = generation.cases.config.load_campaign_config(config_path)

    assert config.execution_values["cluster"]["node_jobs"] == 4


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("node_job", "node_job_wall_time", "00:10:00", "must exceed"),
        ("node_job", "node_job_wall_time", "72:00:01", "must not exceed 72:00:00"),
        ("node_job", "node_job_wall_time", "6h", "must use HH:MM:SS"),
        ("node_job", "memory_per_case", "20", "memory size <int>M, <int>G or <int>T"),
        ("node_job", "memory_per_case", "1.5G", "memory size <int>M, <int>G or <int>T"),
        ("node_job", "node_memory_overhead", "0G", "memory size <int>M, <int>G or <int>T"),
        ("node_job", "node_memory_limit", "100 GB", "memory size <int>M, <int>G or <int>T"),
        ("node_job", "memory_per_case", "30G", "node_memory_limit is 100G"),
        ("run", "cores_per_case", 25, "must not exceed execution.site.cores_per_node"),
    ],
)
def test_node_job_contract_rejects_what_does_not_fit(
    generation_config_factory: Any,
    section: str,
    key: str,
    value: object,
    message: str,
) -> None:
    """Fail closed on a node job that cannot hold one case, an ill-formed size, and a node memory above its limit."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution.yaml", lambda execution: execution[section].update({key: value}))

    with pytest.raises(generation.cases.config.GenerationConfigError, match=message):
        generation.cases.config.load_campaign_config(config_path)


@pytest.mark.parametrize(("wall_time", "accepted"), [("00:21:00", False), ("00:22:00", False), ("00:22:01", True)])
def test_node_job_wall_time_must_fit_the_node_worker_case_start(generation_config_factory: Any, wall_time: str, accepted: bool) -> None:
    """A fresh node job fits one case start only above timeout + 600 s publication + 120 s step start wait (1320 s at 600 s, equality refused)."""
    config_path, _template = generation_config_factory(timeout=600.0, node_job_wall_time=wall_time)
    _time_limit, required_seconds = generation.runtime.cluster.case_step_limits(600.0)

    if not accepted:
        with pytest.raises(generation.cases.config.GenerationConfigError, match="1320"):
            generation.cases.config.load_campaign_config(config_path)
        return
    cluster = generation.cases.config.load_campaign_config(config_path).execution_values["cluster"]
    assert required_seconds == 1320
    assert generation.cases.config.parse_wall_time_seconds(cluster["node_job_wall_time"], label="test") > required_seconds


def test_node_job_wall_time_rounds_a_fractional_timeout_override_up(generation_config_factory: Any) -> None:
    """A 600.1 s timeout override needs a 00:20:01 case step and 1321 s of node time, so a wall time of exactly 1321 s is refused."""
    config_path, _template = generation_config_factory(timeout=600.0, node_job_wall_time="00:22:01")

    assert generation.runtime.cluster.case_step_limits(600.1) == ("00:20:01", 1321)
    with pytest.raises(generation.cases.config.GenerationConfigError, match="1321"):
        generation.cases.config.load_campaign_config(config_path, execution_overrides={"case_timeout_seconds": 600.1})


def test_node_job_resources_derive_concurrency_and_memory_from_the_case_step(generation_config_factory: Any) -> None:
    """Derive the concurrent case steps and the node-job memory, rounded up to whole GiB, from test-owned inputs."""
    config_path, _template = generation_config_factory(cores_per_case=5, cores_per_node=24)
    _edit_layer(
        config_path,
        "execution.yaml",
        lambda execution: execution["node_job"].update({"memory_per_case": "1500M", "node_memory_overhead": "600M", "node_memory_limit": "1T"}),
    )

    cluster = generation.cases.config.load_campaign_config(config_path).execution_values["cluster"]

    # 24 // 5 = 4 case steps of 1500 MiB plus 600 MiB = 6600 MiB, which Slurm needs as 7 GiB.
    assert cluster["concurrent_cases_per_node"] == 4
    assert cluster["node_job_memory"] == "7G"
    assert cluster["memory_per_case"] == "1500M"


@pytest.mark.parametrize(
    "option",
    [
        "--partition=long",  # an exact name with its value after an equals sign
        "--exclusive",  # an exact name without a value
        "--time-m=00:10:00",  # an unambiguous abbreviation of an owned name
        "--gre=gpu:1",  # an abbreviation of an owned family's prefix, which no exact owned name starts with
        "--mem-per-cpu=4G",  # a member of an owned option family
        "--mem 32G",  # a name and its value split by whitespace
    ],
)
def test_scheduler_options_cannot_override_pipeline_owned_allocation(generation_config_factory: Any, option: str) -> None:
    """Resources, time limits, dependencies, node selection, and GPUs are pipeline-owned, so configuration cannot carry them, abbreviated or not."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution.yaml", lambda execution: execution["node_job"].update({"scheduler_options": [option]}))

    with pytest.raises(generation.cases.config.GenerationConfigError, match="pipeline-owned allocation directives"):
        generation.cases.config.load_campaign_config(config_path)


# Every sbatch option the pipeline sets itself, written down independently of the loader's lists so that a dropped name fails here.
_PIPELINE_OWNED_SCHEDULER_OPTIONS = (
    "--parsable",
    "--nodes",
    "--ntasks",
    "--ntasks-per-node",
    "--cpus-per-task",
    "--array",
    "--chdir",
    "--job-name",
    "--partition",
    "--time",
    "--time-min",
    "--output",
    "--error",
    "--exclusive",
    "--export",
    "--nodelist",
    "--exclude",
    "--reservation",
    "--qos",
    "--dependency",
    "--comment",
    "--signal",
    "--wrap",
    "--mem",
    "--mem-per-cpu",
    "--gres",
    "--gpus-per-node",
)


def test_every_pipeline_owned_scheduler_option_name_is_listed_exactly_or_in_an_owned_family() -> None:
    """Each name the pipeline owns is an exact owned name or a member of an owned family; one dropped from the loader's lists fails here.

    Membership is checked directly: the predicate also refuses every prefix of an owned name, so a dropped ``--ntasks`` or
    ``--time`` would still read as owned through ``--ntasks-per-node`` or ``--time-min``.
    """
    config = generation.cases.config
    unlisted = [
        name
        for name in _PIPELINE_OWNED_SCHEDULER_OPTIONS
        if name not in config._SCHEDULER_OWNED_OPTIONS and not name.startswith(config._SCHEDULER_OWNED_OPTION_PREFIXES)
    ]
    assert unlisted == []


@pytest.mark.parametrize(
    ("stall_stop", "message"),
    [
        ({"check_after_seconds": 0, "minimum_simulated_seconds": 3600}, "needs positive"),
        ({"check_after_seconds": 900, "minimum_simulated_seconds": -1}, "needs positive"),
        ({"check_after_seconds": 900}, "missing"),
    ],
)
def test_execution_rejects_an_invalid_stall_rule(generation_config_factory: Any, stall_stop: dict[str, float], message: str) -> None:
    """The optional stall rule needs both positive thresholds and nothing else."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution.yaml", lambda execution: execution["rules"].update({"stall_stop": stall_stop}))

    with pytest.raises(generation.cases.config.GenerationConfigError, match=message):
        generation.cases.config.load_campaign_config(config_path)


def test_execution_without_a_stall_rule_resolves_without_one(generation_config_factory: Any) -> None:
    """An execution file without stall_stop keeps only the timeout."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution.yaml", lambda execution: execution["rules"].pop("stall_stop", None))

    campaign = generation.cases.config.load_campaign_config(config_path)

    assert "stall_stop" not in campaign.batches[0].execution_values["runtime"]


def test_valid_config_edits_are_resolved_without_source_synchronization(
    generation_config_factory: Any,
) -> None:
    """Resolve test-owned science and execution edits from their YAML owners."""
    campaign_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        natural_count=3,
        campaign_purpose="source_generation",
    )
    campaign = yaml.safe_load(campaign_path.read_text(encoding="utf-8"))
    common_path = campaign_path.parent / "common.yaml"
    common = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    operations_path = campaign_path.parent / "operations.yaml"
    operations = yaml.safe_load(operations_path.read_text(encoding="utf-8"))
    execution_path = campaign_path.parent / "execution.yaml"
    execution = yaml.safe_load(execution_path.read_text(encoding="utf-8"))

    campaign["sampling"]["seed_base"] = 12345
    common["grid"].update({"nx": 17, "ny": 11, "Lx": 1.6, "Ly": 1.0})
    common["time"].update({"start": 0.0, "stop": 84.0, "interval": 0.5})
    operations["boundary_schedule"]["startup_ramp"]["duration_minutes"] = 10
    common["scientific_fixed_values"]["T_flow_ref"]["value"] = 301.15
    common["scientific_fixed_values"]["p_ref"]["value"] = 100000.0
    common["storage"]["compression_level"] = 6
    execution["run"].update({"timeout_seconds": 4200, "max_admission_cases": 2, "cores_per_case": 8, "node_jobs": 1})
    execution["internals"].update({"graceful_stop_reserve_seconds": 300, "poll_interval_seconds": 7})
    execution["node_job"]["node_job_wall_time"] = "02:00:00"
    execution["site"]["partition"] = "long"

    renamed_campaign_path = campaign_path.with_name("lentil-d3__reference-range__lhs-s12345.yaml")
    renamed_campaign_path.write_text(
        yaml.safe_dump(campaign, sort_keys=False),
        encoding="utf-8",
    )
    common_path.write_text(
        yaml.safe_dump(common, sort_keys=False),
        encoding="utf-8",
    )
    operations_path.write_text(
        yaml.safe_dump(operations, sort_keys=False),
        encoding="utf-8",
    )
    execution_path.write_text(
        yaml.safe_dump(execution, sort_keys=False),
        encoding="utf-8",
    )

    resolved = generation.cases.config.load_campaign_config(renamed_campaign_path)
    scientific = resolved.batches[0].scientific_values

    assert resolved.total_case_count == 3
    assert resolved.selected_targets == {"lentil": 3}
    assert scientific["campaign_seed"] == 12345
    assert scientific["grid"]["dx"] == pytest.approx(0.1)
    assert scientific["grid"]["dy"] == pytest.approx(0.1)
    # 168 intervals: the fewest on which the maintained temporal supports resolve, which the loader checks against common.time.
    assert scientific["time"]["regular_times"] == [index * 0.5 for index in range(169)]
    # Ten authored minutes resolve once to the exact float64 hours that every consumer reads.
    assert scientific["boundary_schedule"]["startup_ramp"] == {"enabled": True, "duration_h": 10 / 60}
    assert scientific["scientific_fixed_values"]["T_flow_ref"] == 301.15
    assert scientific["scientific_fixed_values"]["p_ref"] == 100000.0
    assert scientific["storage"]["compression_level"] == 6
    assert resolved.execution_values["runtime"]["timeout_seconds"] == 4200.0
    assert resolved.execution_values["runtime"]["graceful_stop_reserve_seconds"] == 300.0
    cluster = resolved.execution_values["cluster"]
    assert cluster["node_job_wall_time"] == "02:00:00"
    assert (cluster["cores_per_case"], cluster["node_jobs"]) == (8, 1)
    # The fixture site has 24 cores: three 8-core case steps of 1G plus the 1G overhead make a 4G node job.
    assert (cluster["concurrent_cases_per_node"], cluster["node_job_memory"]) == (3, "4G")
    assert resolved.execution_values["submission"] == {
        "max_admission_cases": 2,
        "poll_interval_seconds": 7,
    }
    assert resolved.execution_values["site"]["partition"] == "long"


def test_sampling_coordinate_order_is_config_owned_and_identity_bound(
    generation_config_factory: Any,
) -> None:
    """Bind explicit registry coordinate order through scientific identity."""
    campaign_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        natural_count=3,
        campaign_purpose="source_generation",
    )
    registry_path = campaign_path.parent / "registry.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    original = generation.cases.config.load_campaign_config(campaign_path)
    original_batch = original.require_batch(
        material_family="lentil",
        sampling_regime="test",
    )
    original_parameters = original_batch.scientific_values["sampling"]["blocks"]["airflow"]["parameters"]

    left = "bed.structure.cross_scale_corr"
    right = "bed.structure.fine_len_x_rel"
    left_order = registry["parameters"][left]["sampling_order"]
    right_order = registry["parameters"][right]["sampling_order"]
    registry["parameters"][left]["sampling_order"] = right_order
    registry["parameters"][right]["sampling_order"] = left_order
    registry_path.write_text(
        yaml.safe_dump(registry, sort_keys=False),
        encoding="utf-8",
    )

    reordered = generation.cases.config.load_campaign_config(campaign_path)
    reordered_batch = reordered.require_batch(
        material_family="lentil",
        sampling_regime="test",
    )
    reordered_parameters = reordered_batch.scientific_values["sampling"]["blocks"]["airflow"]["parameters"]

    assert original_parameters.index(left) == reordered_parameters.index(right)
    assert original_parameters.index(right) == reordered_parameters.index(left)
    assert reordered_batch.scientific_config_digest != (original_batch.scientific_config_digest)
    assert reordered_batch.batch_id != original_batch.batch_id
    assert reordered.campaign_digest != original.campaign_digest


def test_invalid_config_combinations_report_authoritative_owner(
    generation_config_factory: Any,
) -> None:
    """Report the authored source owner for an invalid design count."""

    def expect_failure(
        mutate: Callable[[dict[str, Any]], None],
        expected_key: str | Callable[[dict[str, Any]], str],
    ) -> None:
        campaign_path, _template = generation_config_factory(
            simulation_profile="transient_drying",
            natural_count=3,
            campaign_purpose="source_generation",
        )
        campaign = yaml.safe_load(campaign_path.read_text(encoding="utf-8"))
        mutate(campaign)
        campaign_path.write_text(
            yaml.safe_dump(campaign, sort_keys=False),
            encoding="utf-8",
        )
        with pytest.raises(generation.cases.config.GenerationConfigError) as caught:
            generation.cases.config.load_campaign_config(campaign_path)
        details = generation.cases.config.validation_error_details(
            campaign_path,
            caught.value,
        )
        expected_owner = campaign_path.relative_to(common.paths.get_project_root()).as_posix()
        assert details["file"] == expected_owner
        assert details["owner_to_edit"] == expected_owner
        resolved_key = expected_key(campaign) if callable(expected_key) else expected_key
        assert details["key"] == resolved_key
        assert details["actual_value"] != "<missing>"
        assert details["expected_type_or_rule"]

    expect_failure(
        lambda campaign: campaign["sampling"]["designs"]["lentil"].__setitem__("test", 0),
        "sampling.designs.lentil.test",
    )


def test_schedule_csv_is_the_identity_bound_primitive_no_ramp_handoff(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Persist exact primitive regular support for a test-owned disabled ramp."""
    config_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        startup_ramp_enabled=False,
        startup_ramp_duration_h=0.25,
    )
    config = generation.cases.config.load_generation_config(
        config_path,
        only_batch=generation.cases.config.build_batch_name(
            "transient_drying",
            "lentil",
            "test",
        ),
    )
    bundle = generation.cases.case.generate_case_input_bundle(config, 1, tmp_path / "no_ramp_case")
    rendered = generation.cases.case.render_input_files(
        generation.cases.case.read_case_inputs(bundle.directory, bundle.case_payload),
        bundle.case_payload["input_contract"],
    )["schedule.csv"]
    header = rendered.decode("utf-8").splitlines()[0]
    schedule = np.loadtxt(io.BytesIO(rendered), delimiter=";", skiprows=1)
    regular_times = np.asarray(
        config.scientific_values["time"]["regular_times"],
        dtype=np.float64,
    )

    assert header == "t;T_in_bc;omega_in_bc"
    assert schedule.shape == (regular_times.size, 3)
    np.testing.assert_array_equal(schedule[:, 0], regular_times)
    assert regular_times[0] == 0.0
    handoff = bundle.case_payload["schedule_diagnostics"]["boundary_handoff"]
    assert handoff["startup_ramp"]["enabled"] is False
    assert handoff["rejoin_row"] is None
    np.testing.assert_array_equal(schedule[0], handoff["canonical_start_row"])
    schedule_identity = bundle.case_payload["input_files"]["schedule.csv"]
    assert schedule_identity == {"sha256": hashlib.sha256(rendered).hexdigest(), "size_bytes": len(rendered)}
    assert bundle.case_payload["input_contract"]["schedule"]["columns"] == [
        "t",
        "T_in_bc",
        "omega_in_bc",
    ]
    assert bundle.case_payload["case_input_id"] == generation.cases.case.compute_case_input_id(bundle.case_payload)
    admitted = generation.cases.admission.admit_input_case(
        bundle.directory,
        source_id="primitive-writer-reader",
        label="primitive writer-reader agreement",
    )
    assert admitted.schedule is not None
    np.testing.assert_array_equal(admitted.schedule, schedule)


def test_admission_rejects_identity_valid_stale_four_column_schedule(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Reject a stale RH column even after its stored table, input contract, and case identities are refreshed."""
    config_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        startup_ramp_enabled=False,
    )
    config = generation.cases.config.load_generation_config(
        config_path,
        only_batch=generation.cases.config.build_batch_name(
            "transient_drying",
            "lentil",
            "test",
        ),
    )
    bundle = generation.cases.case.generate_case_input_bundle(
        config,
        1,
        tmp_path / "stale_four_column_case",
    )
    payload = copy.deepcopy(bundle.case_payload)
    payload["input_contract"]["schedule"]["columns"].append("phi_in_bc")
    with h5py.File(bundle.directory / "inputs.h5", "r+") as handle:
        table = handle["schedule"]
        assert isinstance(table, h5py.Dataset)
        rows = np.asarray(table[()])
        stale = np.empty(rows.shape, dtype=[*rows.dtype.descr, ("phi_in_bc", "<f8")])
        for name in rows.dtype.names or ():
            stale[name] = rows[name]
        stale["phi_in_bc"] = 0.5
        del handle["schedule"]
        handle.create_dataset("schedule", data=stale)
    stored = generation.cases.case._load_inputs(bundle.directory, payload["input_contract"], None)
    payload["input_files"] = generation.cases.case._input_file_identities(
        generation.cases.case.render_input_files(stored, payload["input_contract"]),
    )
    payload["case_input_id"] = generation.cases.case.compute_case_input_id(payload)
    payload["simulation_case_id"] = generation.cases.case.compute_simulation_case_id(payload)
    common.serialization.atomic_write_json(bundle.directory / "case.json", payload)

    with pytest.raises(ValueError, match="Schedule adapter header is invalid"):
        generation.cases.admission.admit_input_case(
            bundle.directory,
            source_id="stale-four-column",
            label="stale four-column rejection",
        )


def test_practical_safe_storage_rounding_uses_half_percent_wb() -> None:
    """Round exact safe-storage evidence deterministically to the half wet-basis percentage-point grid."""
    rounding = generation.contracts.materials.practical_target_moisture_wb

    assert rounding(0.11894) == pytest.approx(0.12)
    assert rounding(0.14315) == pytest.approx(0.145)
    assert rounding(0.1325) == pytest.approx(0.135)  # the quarter point is a tie and rounds half up
    assert rounding(0.135) == 0.135


@pytest.mark.parametrize(
    ("target_wb", "admitted"),
    [(0.135, True), (0.1325, False), (0.13, True)],
    ids=["half-point", "quarter-point", "whole-point"],
)
def test_loader_admits_target_moisture_on_the_half_point_grid(
    generation_config_factory: Any,
    target_wb: float,
    admitted: bool,
) -> None:
    """Admit whole and half wet-basis percentage points as the target; reject any finer step."""
    config_path, _template = generation_config_factory(simulation_profile="transient_drying")
    material_path = config_path.parents[2] / "physical_model/materials/lentil.yaml"
    authored = yaml.safe_load(material_path.read_text(encoding="utf-8"))
    authored["target_moisture"]["target_moisture_wb"] = target_wb
    material_path.write_text(yaml.safe_dump(authored, sort_keys=False), encoding="utf-8")
    batch_name = generation.cases.config.build_batch_name("transient_drying", "lentil", "test")

    if admitted:
        assert generation.cases.config.load_generation_config(config_path, only_batch=batch_name).material_family == "lentil"
    else:
        with pytest.raises(ValueError, match="half wet-basis percentage point"):
            generation.cases.config.load_generation_config(config_path, only_batch=batch_name)


def test_target_reaches_scalar_handoff_and_scientific_identity(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Bind one test-owned target to case inputs and scientific identity."""
    config_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
    )
    batch_name = generation.cases.config.build_batch_name(
        "transient_drying",
        "lentil",
        "test",
    )
    original = generation.cases.config.load_generation_config(
        config_path,
        only_batch=batch_name,
    )
    material_path = config_path.parents[2] / "physical_model/materials/lentil.yaml"
    assert tmp_path in material_path.parents
    authored = yaml.safe_load(material_path.read_text(encoding="utf-8"))
    assert set(authored["target_moisture"]) == {
        "target_moisture_wb",
        "provenance",
    }
    authored["target_moisture"]["target_moisture_wb"] = 0.13
    material_path.write_text(
        yaml.safe_dump(authored, sort_keys=False),
        encoding="utf-8",
    )

    changed = generation.cases.config.load_generation_config(
        config_path,
        only_batch=batch_name,
    )
    bundle = generation.cases.case.generate_case_input_bundle(
        changed,
        1,
        tmp_path / "target-case",
    )
    assert changed.scientific_config_digest != original.scientific_config_digest
    assert changed.case_input_config_digest != original.case_input_config_digest
    assert bundle.scalar_handoff is not None
    scalar_values = dict(
        zip(
            bundle.scalar_handoff.field_names,
            bundle.scalar_handoff.values,
            strict=True,
        )
    )
    assert scalar_values["X_target_wb"] == pytest.approx(0.13)

    authored["target_moisture"]["market_acceptance_moisture_wb"] = 0.17
    material_path.write_text(
        yaml.safe_dump(authored, sort_keys=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"target_moisture.*unknown"):
        generation.cases.config.load_generation_config(
            config_path,
            only_batch=batch_name,
        )


def test_scalar_handoff_rejects_an_unknown_name(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Protect the exact scalar schema after a modified file receives a fresh hash."""
    config_path, _template = generation_config_factory(
        simulation_profile="transient_drying",
        startup_ramp_enabled=False,
    )
    config = generation.cases.config.load_generation_config(
        config_path,
        only_batch=generation.cases.config.build_batch_name(
            "transient_drying",
            "lentil",
            "test",
        ),
    )
    bundle = generation.cases.case.generate_case_input_bundle(config, 1, tmp_path / "case")
    work = tmp_path / "work"
    work.mkdir()
    rendered = generation.cases.case.render_input_files(
        generation.cases.case.read_case_inputs(bundle.directory, bundle.case_payload),
        bundle.case_payload["input_contract"],
    )
    scalar_path = work / "scalars.csv"
    content = rendered["scalars.csv"].decode("utf-8")
    assert bundle.scalar_handoff is not None
    assert bundle.scalar_handoff.field_names == generation.contracts.profiles.TRANSIENT_SCALAR_INPUT_FIELDS
    assert len(bundle.scalar_handoff.entries) == 12
    non_handoff_fields = {"T_init", "T_flow_ref", "p_ref", "p_out", "f_wet_dm_max"}
    assert non_handoff_fields.isdisjoint(bundle.scalar_handoff.field_names)
    assert all(f"{name};" not in content for name in non_handoff_fields)
    assert bundle.case_payload["sampled_values"]["T_init"] == bundle.case_payload["sampled_values"]["T_amb"]
    assert {"T_flow_ref", "p_ref", "p_out", "f_wet_dm_max"}.isdisjoint(bundle.case_payload["sampled_values"])
    registry_entry = config.scientific_values["material"]["parameter_registry"]["T_init"]
    assert registry_entry["kind"] == "derived"
    assert registry_entry["derivation"] == "copy"
    assert registry_entry["sources"] == ["T_amb"]
    field_prefix = "T_amb;"
    assert content.count(field_prefix) == 1
    scalar_path.write_text(content.replace(field_prefix, "unexpected_flow_temperature;"), encoding="utf-8")
    payload = copy.deepcopy(bundle.case_payload)
    payload["input_files"]["scalars.csv"] = {
        "sha256": common.serialization.file_sha256(scalar_path),
        "size_bytes": scalar_path.stat().st_size,
    }
    with pytest.raises(ValueError, match="missing, duplicate, unknown"):
        generation.contracts.scalar_handoff.admit_case_scalar_handoff(
            payload,
            work,
        )


def test_each_sampled_morphology_control_changes_its_owned_field(generation_config_factory: Any) -> None:
    """Protect material consumption of all 15 independent morphology controls."""
    config_path, _template = generation_config_factory()
    campaign = generation.cases.config.load_campaign_config(config_path)
    batch = campaign.require_batch(
        material_family="lentil",
        sampling_regime="test",
    )
    sample = sampling.sample_case(batch, 1)
    values = sample.values
    registry = batch.scientific_values["material"]["parameter_registry"]
    grid = batch.scientific_values["grid"]
    seeds = {"bed": 101, "packing_scatter": 303, "initial_moisture": 404}
    family_contract = batch.scientific_values["material"]
    family_bounds = family_contract["initial_moisture_bounds"]
    porosity_coupling = family_contract["porosity_coupling"]
    baseline = fields.generate_spatial_fields(
        "transient_drying",
        grid,
        values,
        seeds=seeds,
        family_bounds=family_bounds,
        porosity_coupling=porosity_coupling,
        active_ood_unit=None,
    )
    bed_names = (
        "bed.structure.coarse_len_rel",
        "bed.structure.fine_len_x_rel",
        "bed.structure.fine_len_y_rel",
        "bed.structure.coarse_weight",
        "bed.structure.cross_scale_corr",
        "bed.perturbations.amplitude",
        "bed.perturbations.granularity",
        "bed.perturbations.sign_bias",
    )
    moisture_names = (
        "initial_moisture.mean_db",
        "initial_moisture.amplitude_db",
        "initial_moisture.structure.coarse_len_rel",
        "initial_moisture.structure.fine_len_x_rel",
        "initial_moisture.structure.fine_len_y_rel",
        "initial_moisture.structure.coarse_weight",
        "initial_moisture.structure.cross_scale_corr",
    )
    observed: dict[str, float] = {}
    for name in (*bed_names, *moisture_names):
        variant = copy.deepcopy(values)
        if name == "initial_moisture.mean_db":
            amplitude = float(values["initial_moisture.amplitude_db"])
            candidates = (float(family_bounds["lower"]) + amplitude, float(family_bounds["upper"]) - amplitude)
        elif name == "initial_moisture.amplitude_db":
            mean = float(values["initial_moisture.mean_db"])
            feasible_upper = min(
                float(registry[name]["upper"]),
                mean - float(family_bounds["lower"]),
                float(family_bounds["upper"]) - mean,
            )
            candidates = (float(registry[name]["lower"]), feasible_upper)
        else:
            candidates = (float(registry[name]["lower"]), float(registry[name]["upper"]))
        variant[name] = max(candidates, key=lambda value: abs(value - float(values[name])))
        if name == "bed.structure.coarse_weight":
            variant["bed.structure.fine_weight"] = 1.0 - variant[name]
        elif name == "initial_moisture.structure.coarse_weight":
            variant["initial_moisture.structure.fine_weight"] = 1.0 - variant[name]
        generated = fields.generate_spatial_fields(
            "transient_drying",
            grid,
            variant,
            seeds=seeds,
            family_bounds=family_bounds,
            porosity_coupling=porosity_coupling,
            active_ood_unit=None,
        )
        affected_fields = ("Kxx", "Kxy", "Kyy", "eps_bed") if name in bed_names else ("X_0_db_field",)
        difference = max(float(np.max(np.abs(generated.columns[field] - baseline.columns[field]))) for field in affected_fields)
        scale = max(float(np.max(np.abs(baseline.columns[field]))) for field in affected_fields)
        observed[name] = difference / max(scale, np.finfo(np.float64).tiny)
    assert set(observed) == set(bed_names) | set(moisture_names)
    assert all(effect > 1e-10 for effect in observed.values()), observed


def test_anisotropy_ratio_excess_sets_the_principal_permeability_ratio_with_preserved_geometric_mean() -> None:
    """Pin k1/k2 = 1 + ratio_excess*|b|^exponent and sqrt(k1*k2) = kappa."""
    rng = np.random.default_rng(7)
    background = rng.standard_normal((24, 32))
    values = {
        "kappa_mean": 1.0e-9,
        "kappa_cv": 0.3,
        "permeability.orientation.smooth_len_rel": 0.05,
        "permeability.orientation.jitter": 0.0,
        "permeability.anisotropy.ratio_excess": 0.7 * (1.6 - 1.0),
        "permeability.anisotropy.exponent": 1.5,
    }
    kappa, kxx, kxy, kyy, _diagnostics = fields._permeability_fields(
        rng.standard_normal(background.shape),
        background,
        resolution=0.01,
        length_x=0.32,
        values=values,
        random=rng,
    )
    tensor = np.stack([np.stack([kxx, kxy], axis=-1), np.stack([kxy, kyy], axis=-1)], axis=-2)
    eigenvalues = np.linalg.eigvalsh(tensor)
    magnitude = np.abs(background) / np.max(np.abs(background))
    expected = 1.0 + 0.7 * (1.6 - 1.0) * magnitude**1.5
    np.testing.assert_allclose(eigenvalues[..., 1] / eigenvalues[..., 0], expected, rtol=1e-9)
    np.testing.assert_allclose(np.sqrt(eigenvalues[..., 0] * eigenvalues[..., 1]), kappa, rtol=1e-9)


def _steady_lentil_batch(generation_config_factory: Any) -> Any:
    """Load the compact natural steady-flow lentil batch."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow")
    return generation.cases.config.load_generation_config(
        config_path,
        only_batch=generation.cases.config.build_batch_name("steady_flow", "lentil", "test"),
    )


def _steady_fields(batch: Any, values: dict[str, Any], *, active_ood_unit: str | None = None) -> fields.SpatialFields:
    """Generate one steady spatial input set with fixed test-owned seeds."""
    return fields.generate_spatial_fields(
        "steady_flow",
        batch.scientific_values["grid"],
        values,
        seeds={"bed": 101, "packing_scatter": 303},
        family_bounds=None,
        porosity_coupling=batch.scientific_values["material"]["porosity_coupling"],
        active_ood_unit=active_ood_unit,
    )


@pytest.mark.parametrize(
    ("kappa_mean", "active_ood_unit", "expected_base"),
    [(4.0e-9, None, 485.8), (1.4e-8, "kappa_mean", 138.8)],
    ids=["nominal-lentil", "permeable-kappa-ood"],
)
def test_base_inlet_pressure_is_darcy_on_the_drawn_mean_permeability(
    generation_config_factory: Any, kappa_mean: float, active_ood_unit: str | None, expected_base: float
) -> None:
    """Derive the persisted base pressure v_s*mu*L_y/kappa_mean, so a more permeable bed gets a lower pressure."""
    batch = _steady_lentil_batch(generation_config_factory)
    values = {**sampling.sample_case(batch, 1).values, "airflow.superficial_velocity": 0.14, "kappa_mean": kappa_mean}
    boundary = _steady_fields(batch, values, active_ood_unit=active_ood_unit).metadata["pressure_boundary"]
    length_y = float(batch.scientific_values["grid"]["Ly"])
    assert boundary["base"] == pytest.approx(0.14 * domain.physics.contracts.AIR_DYNAMIC_VISCOSITY * length_y / kappa_mean, rel=1e-12)
    assert boundary["base"] == pytest.approx(expected_base, rel=1e-3)


def test_inlet_profile_is_the_base_pressure_times_an_unchanged_shape(generation_config_factory: Any) -> None:
    """Scale an unchanged shape by the derived base: a doubled target velocity doubles the base and the profile."""
    batch = _steady_lentil_batch(generation_config_factory)
    values = dict(sampling.sample_case(batch, 1).values)

    def inlet(**overrides: float) -> tuple[np.ndarray, float]:
        generated = _steady_fields(batch, {**values, **overrides})
        return generated.columns["p_in_bc"][0], float(generated.metadata["pressure_boundary"]["base"])

    shaped, base = inlet()
    doubled, doubled_base = inlet(**{"airflow.superficial_velocity": 2.0 * float(values["airflow.superficial_velocity"])})
    assert doubled_base == pytest.approx(2.0 * base, rel=1e-14)
    assert float(np.ptp(shaped / base)) > 0.0
    np.testing.assert_allclose(doubled / doubled_base, shaped / base, rtol=1e-14, atol=0.0)


def test_operation_ood_case_draws_the_superficial_velocity_from_its_high_tail(generation_config_factory: Any) -> None:
    """Allocate the target velocity as one operation-OOD unit whose case draws from 0.40-0.65 m/s."""
    config_path, _template = generation_config_factory(
        simulation_profile="steady_flow", designs={"train": 1, "validation": 1, "test": 1, "parameter_ood": 64}
    )
    batch = generation.cases.config.load_campaign_config(config_path).require_batch(material_family="lentil", sampling_regime="parameter_ood")
    name = "airflow.superficial_velocity"
    case_index = next(index for index in batch.case_indices if batch.case_assignment(index)["ood_unit_id"] == name)
    sample = sampling.sample_case(batch, case_index)
    (tail,) = batch.scientific_values["material"]["parameter_registry"][name]["ood"]
    assert (tail["lower"], tail["upper"]) == (0.4, 0.65)
    assert (sample.ood_provenance["active_unit_id"], sample.ood_provenance["active_ood_group"]) == (name, "operation")
    assert 0.4 <= float(sample.values[name]) <= 0.65


def test_a_renamed_sampled_coordinate_is_rejected_as_missing_and_unknown(generation_config_factory: Any) -> None:
    """Fail closed when a sampled coordinate appears under a name the schema does not know."""
    config_path, _template = generation_config_factory()

    def rename_coordinate(bed_fields: dict[str, Any]) -> None:
        parameter_values = bed_fields["parameter_values"]
        parameter_values["airflow.invented_level"] = parameter_values.pop("airflow.superficial_velocity")

    _edit_layer(config_path, "bed_fields.yaml", rename_coordinate)
    with pytest.raises(
        generation.cases.config.GenerationConfigError,
        match=r"missing=\['airflow\.superficial_velocity'\], unknown=\['airflow\.invented_level'\]",
    ):
        generation.cases.config.load_campaign_config(config_path)


def test_configured_hard_boundary_tails_end_at_their_hard_limits(generation_config_factory: Any) -> None:
    """The maintained configuration loads, and its width-exempt tails are the listed ones, each ending at its hard limit."""
    config_path, _template = generation_config_factory(simulation_profile="transient_drying")
    scientific = generation.cases.config.load_campaign_config(config_path).batches[0].scientific_values
    registry, fixed = scientific["material"]["parameter_registry"], scientific["scientific_fixed_values"]
    edges: dict[tuple[str, str], float] = {}
    for name, entry in registry.items():
        for tail in (tail for tail in entry.get("ood", []) if tail["hard_boundary"]):
            edge = "upper" if tail["lower"] > entry["upper"] else "lower"
            edges[name, edge] = tail[edge]
    limits = {
        ("omega_in_base", "upper"): fixed["omega_max"],
        ("T_in_amp", "upper"): fixed["T_in_max"] - registry["T_in_base"]["lower"],
    }
    assert edges.keys() == limits.keys()
    assert all(edges[key] == pytest.approx(limit, rel=1e-12, abs=0.0) for key, limit in limits.items())


@pytest.mark.parametrize(
    ("layer", "mutate", "message"),
    [
        pytest.param(
            "operations.yaml",
            lambda operations: operations["parameter_values"]["omega_in_base"]["ood"][0].update({"upper": 0.0144}),
            r"omega_in_base\.ood\[0\]\.hard_boundary requires the upper edge 0\.0144 .*omega_max = 0\.0145",
            id="edge-off-its-limit",
        ),
        pytest.param(
            "operations.yaml",
            lambda operations: operations["parameter_values"]["T_amb"]["ood"][1].update({"hard_boundary": True}),
            r"T_amb\.ood\[1\]\.hard_boundary requires the upper edge .*none for this edge",
            id="unlisted-coordinate",
        ),
        pytest.param(
            "common.yaml",
            lambda common: common["scientific_fixed_values"]["omega_min"].update({"boundary": {"hard_boundary": True}}),
            r"omega_min keys are invalid: missing=\[\], unknown=\['boundary'\]",
            id="boundary-record-on-omega-min",
        ),
    ],
)
def test_hard_boundary_is_refused_off_its_configured_hard_limit(
    generation_config_factory: Any, layer: str, mutate: Callable[[dict[str, Any]], None], message: str
) -> None:
    """The width-rule exemption binds to the closed hard-limit list, and the fixed humidity bounds carry no boundary record."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, layer, mutate)
    with pytest.raises(generation.cases.config.GenerationConfigError, match=message):
        generation.cases.config.load_campaign_config(config_path)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("rtol", 0.0, "rtol must be positive"),
        ("atol", -1.0e-9, "atol must be non-negative"),
        ("rtol", float("nan"), "finite real value"),
        ("rtol", 1.0e-4, "no greater than"),
        ("atol", 1.0e-8, "no greater than"),
    ],
)
def test_transient_bulk_moisture_tolerance_validation(
    generation_config_factory: Any,
    key: str,
    value: object,
    message: str,
) -> None:
    """Reject malformed or scientifically over-broad bulk tolerances."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "common.yaml", lambda common: common["validation"]["transient_bulk_moisture"].update({key: value}))

    with pytest.raises(
        generation.cases.config.GenerationConfigError,
        match=message,
    ):
        generation.cases.config.load_campaign_config(config_path)


@pytest.mark.parametrize(("t_stop_grid", "accepted"), [(1.0, True), (0.4, False), (1e308, False)])
def test_stop_grid_must_be_a_whole_multiple_of_the_output_interval(generation_config_factory: Any, t_stop_grid: float, accepted: bool) -> None:
    """The template may stop only on output times, so the stop grid is a whole number of 0.25 h output intervals; 1e308 h overflows the ratio."""
    config_path, _template = generation_config_factory(simulation_profile="transient_drying")

    def mutate(common: dict[str, Any]) -> None:
        common["time"]["interval"] = 0.25
        common["scientific_fixed_values"]["t_stop_grid"]["value"] = t_stop_grid

    _edit_layer(config_path, "common.yaml", mutate)
    if accepted:
        config = generation.cases.config.load_campaign_config(config_path).batches[0]
        assert config.scientific_values["scientific_fixed_values"]["t_stop_grid"] == t_stop_grid
        return
    both_values = rf"t_stop_grid \({re.escape(str(t_stop_grid))} h\).*time\.interval \(0\.25 h\)"
    with pytest.raises(generation.cases.config.GenerationConfigError, match=both_values):
        generation.cases.config.load_campaign_config(config_path)


@pytest.mark.parametrize(
    ("updates", "exception", "message"),
    [
        ({"enabled": 1}, TypeError, "must be boolean"),
        ({"maximum_wait_seconds": -1}, generation.cases.config.GenerationConfigError, "must be positive"),
        ({"maximum_wait_seconds": None}, generation.cases.config.GenerationConfigError, "finite real value"),
        ({"initial_delay_seconds": 60.0}, generation.cases.config.GenerationConfigError, r"unknown=\['initial_delay_seconds'\]"),
    ],
)
def test_license_retry_configuration_rejects_invalid_values(
    generation_config_factory: Any,
    updates: dict[str, object],
    exception: type[Exception],
    message: str,
) -> None:
    """Reject a non-boolean switch, a non-finite or non-positive wait budget and the removed timing keys."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution.yaml", _set_license_wait(updates))

    with pytest.raises(exception, match=message):
        generation.cases.config.load_campaign_config(config_path)


def test_license_retry_configuration_preserves_non_default_values(generation_config_factory: Any) -> None:
    """Resolve a test-owned wait budget unchanged."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution.yaml", _set_license_wait({"maximum_wait_seconds": 1800.0}))

    retry = generation.cases.config.load_campaign_config(config_path).batches[0].execution_values["runtime"]["license_wait"]
    assert retry == {"enabled": True, "maximum_wait_seconds": 1800.0}


@pytest.mark.parametrize(
    ("updates", "exception", "message"),
    [
        ({"enabled": "yes"}, TypeError, "must be boolean"),
        ({"enabled": ...}, generation.cases.config.GenerationConfigError, r"missing=\['enabled'\]"),
    ],
)
def test_no_retry_does_not_bypass_license_wait_validation(
    generation_config_factory: Any,
    updates: dict[str, object],
    exception: type[Exception],
    message: str,
) -> None:
    """The authored licence rule is validated even under the run flag that switches it off; the plain validation is the test above."""
    config_path, _template = generation_config_factory()

    def mutate(execution: dict[str, Any]) -> None:
        wait = execution["rules"]["license_wait"]
        for key, value in updates.items():
            if value is ...:
                wait.pop(key)
            else:
                wait[key] = value

    _edit_layer(config_path, "execution.yaml", mutate)

    with pytest.raises(exception, match=message):
        generation.cases.config.load_campaign_config(config_path, execution_overrides={"no_retry": True})


@pytest.mark.parametrize(
    "mutate",
    [
        lambda execution: execution.update(runtime=execution["rules"]),
        lambda execution: execution["site"].update(scheduler="slurm"),
        lambda execution: execution["site"].pop("comsol_module"),
    ],
)
def test_execution_rejects_the_old_layout_removed_keys_and_missing_keys(
    generation_config_factory: Any,
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    """Fail closed on every key outside the exact set of the execution groups, with no alias or legacy reader."""
    config_path, _template = generation_config_factory()
    _edit_layer(config_path, "execution.yaml", mutate)

    with pytest.raises(generation.cases.config.GenerationConfigError, match="keys are invalid"):
        generation.cases.config.load_campaign_config(config_path)


def test_operation_provenance_does_not_change_scientific_identity(
    generation_config_factory: Any,
) -> None:
    """Keep evidence descriptions outside generated-value identity."""
    config_path, _template = generation_config_factory()
    original = generation.cases.config.load_campaign_config(config_path)
    original_batch = original.batches[0]

    _edit_layer(
        config_path,
        "bed_fields.yaml",
        lambda bed_fields: bed_fields["parameter_values"]["airflow.superficial_velocity"]["provenance"].update(
            note="Changed evidence description only."
        ),
    )

    changed = generation.cases.config.load_campaign_config(config_path)
    changed_batch = changed.batches[0]
    assert changed_batch.scientific_values != original_batch.scientific_values
    assert changed_batch.scientific_config_digest == original_batch.scientific_config_digest
    assert changed_batch.case_input_config_digest == original_batch.case_input_config_digest
    assert changed_batch.batch_id == original_batch.batch_id
    assert changed.campaign_digest == original.campaign_digest
