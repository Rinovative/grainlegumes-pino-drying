"""Source names bind original design and physical domain, independent of selection.

Responsibilities:
  - Check canonical source names, material order, revisions, and the horizon that deviates from the configured one
  - Check that the design recipe enters every design seed and the name, and that parameter-OOD twins take the test design
  - Check that run overrides change exactly the science or the execution they name, and that a Dataset plan reuses its Source

Design principles:
  - Original design and physical domain determine identity independently of selection

This module does NOT:
  - Generate source cases or assign experiment roles
"""

import copy
import re
from typing import Any

import pytest
import yaml

from src import common
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cases import generation_cases_config as config_service
from src.generation.cases import generation_cases_sampling as sampling_service
from src.generation.cases import generation_cases_seeding as seeding
from src.generation.contracts import generation_contracts_campaign_identity as identity
from src.generation.publication import generation_publication_campaign_evidence as evidence


def test_source_name_uses_registered_material_order_design_sizes_domain_and_a_deviating_horizon() -> None:
    """The configured horizon is part of the simulation definition; a short test run is named by its own horizon."""
    sizes = {"train": 4, "validation": 2, "test": 2}
    name = identity.canonical_campaign_name({"chickpea": sizes, "lentil": sizes, "kidney_bean": {"test": 8}}, root_seed=9200, horizon_hours=None)
    assert name == "lentil-4-2-2+chickpea-4-2-2+kidney-bean-8__ref-range__sobol3-seed-9200"

    assert identity.deviating_horizon_hours(168, 168.0) is None
    deviating = identity.deviating_horizon_hours(4.5, 168.0)
    name = identity.canonical_campaign_name({"lentil": {"test": 2}}, root_seed=7, horizon_hours=deviating)
    assert name == "lentil-2__ref-range__sobol3-seed-7__h-4p5"


def test_the_recipe_enters_every_design_seed_and_twins_take_the_test_design(generation_config_factory: Any) -> None:
    """The three natural designs have their own seeds under the recipe; the parameter-OOD batch has none and records the test design."""
    designs = {"train": 1, "validation": 1, "test": 2, "parameter_ood": 4}
    campaign = config_service.load_campaign_config(generation_config_factory(simulation_profile="steady_flow", designs=designs)[0])
    assert re.fullmatch(r"lentil-1-1-2-4__ref-param-ext__sobol3-seed-\d+", campaign.campaign_name)
    batches = {batch.sampling_regime: batch for batch in campaign.batches}
    assert len({batches[kind].seed_base for kind in ("train", "validation", "test")}) == 3
    test, twins = batches["test"], batches["parameter_ood"]
    assert (twins.seed_base, twins.scientific_values["sampling"]) == (test.seed_base, test.scientific_values["sampling"])
    assert [twins.case_seed(index) for index in twins.case_indices] == [test.case_seed(index) for index in test.case_indices] * 2
    # The former recipe derived the seed of a design without its own name, so no design of the current one repeats it.
    assert batches["train"].seed_base != seeding.derive_seed(campaign.root_seed, "design", "lentil", "train")


def test_replacement_batch_locators_extend_the_original_name_and_regime_by_the_candidate_ordinal() -> None:
    """One resolver owns the batch name and locator regime of originals and canonical replacements."""
    assert config_service.resolve_batch_locators("steady_flow", "lentil", "train", {}) == ("steady_flow__lentil__train", "train")
    design = {"candidate_ordinal": 3}
    assert config_service.resolve_batch_locators("steady_flow", "lentil", "train", {"replacement_design": design}) == (
        "steady_flow__lentil__train__replacement_0003",
        "train_replacement_0003",
    )


def test_source_name_rejects_unregistered_materials_and_unsupported_design_shapes() -> None:
    for designs, message in (
        ({"unmeasured": {"test": 2}}, "registered"),
        ({"lentil": {"train": 2, "test": 2}}, "Design kinds"),
        ({"lentil": {"test": 2, "parameter_ood": 1}}, "Design kinds"),
        ({"lentil": {"test": 0}}, "positive integers"),
    ):
        with pytest.raises(ValueError, match=message):
            identity.canonical_campaign_name(designs, root_seed=1, horizon_hours=None)


def test_a_duration_override_keeps_authored_knots_and_refuses_to_outrun_them(generation_config_factory: Any) -> None:
    """Authored knots through 168 h keep their clock and provenance for every horizon inside them and refuse one past them."""
    config_path, _ = generation_config_factory(natural_count=4)
    common_path = config_path.parent / "common.yaml"
    layer = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    layer["schedule_time"], layer["schedule_time_provenance"] = dict(layer["time"]), copy.deepcopy(layer["time_provenance"])
    layer["schedule_time_provenance"]["stop"]["evidence"] = "project_baseline"  # tells the knot provenance from the output provenance
    layer["time"].update(stop=48.0, interval=0.25)
    common_path.write_text(yaml.safe_dump(layer, sort_keys=False), encoding="utf-8")
    authored = config_service.load_campaign_config(config_path).batches[0].scientific_values
    scientific = config_service.load_campaign_config(config_path, scientific_overrides={"duration_hours": 120.0}).batches[0].scientific_values
    assert scientific["time"]["regular_times"][-2:] == [119.75, 120.0]
    assert scientific["schedule_time"] == authored["schedule_time"]
    assert scientific["schedule_time_provenance"] == authored["schedule_time_provenance"]
    assert scientific["schedule_time_provenance"]["stop"]["evidence"] == "project_baseline"
    with pytest.raises(config_service.GenerationConfigError, match="knot support"):
        config_service.load_campaign_config(config_path, scientific_overrides={"duration_hours": 192.0})


def test_physical_horizons_name_their_own_sources_and_share_seeds(generation_config_factory: Any, tmp_path: Any) -> None:
    """A deviating horizon is another named Source without a revision, and keeps the seeds, the knots and the values of the same design."""
    path, _template = generation_config_factory(natural_count=4)
    authored, overrides = path.read_bytes(), {"materials": ["lentil"], "duration_hours": 4.0}
    full = config_service.load_campaign_config(path)
    short = config_service.load_campaign_config(path, scientific_overrides=overrides)
    assert path.read_bytes() == authored
    assert short.scientific_overrides == overrides
    assert "__h-" not in full.campaign_name
    assert short.campaign_name == full.campaign_name + "__h-4"
    assert short.campaign_digest != full.campaign_digest
    assert (short.selected_targets, short.root_seed) == (full.selected_targets, full.root_seed) == ({"lentil": 4}, full.root_seed)
    first, second = full.batches[0], short.batches[0]
    assert second.scientific_values["time"]["regular_times"] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert second.scientific_values["schedule_time"] == first.scientific_values["time"]
    assert second.scientific_values["grid"] == first.scientific_values["grid"]
    assert (first.seed_base, first.case_seed(1)) == (second.seed_base, second.case_seed(1))
    assert sampling_service.sample_case(first, 1).values == sampling_service.sample_case(second, 1).values
    with pytest.raises(config_service.GenerationConfigError, match="Unsupported scientific run overrides"):
        config_service.load_campaign_config(path, scientific_overrides={"cases_per_material": 2})

    storage = tmp_path / "storage"
    roots, seed_keys, candidate_seeds = set(), set(), set()
    for campaign in (full, short):
        roots.add(lifecycle.create_campaign(campaign, storage_root=storage))
        seed_keys.add(lifecycle.load_campaign_plan(campaign.profile.id, campaign.source_name, storage_root=storage)["seed_key"])
        reservation = lifecycle.reserve_candidate(
            campaign.profile.id,
            campaign.source_name,
            "lentil",
            origin="primary",
            design_key="original:1",
            candidate_position=1,
            target_slot=1,
            sample=sampling_service.sample_case(campaign.batches[0], 1).values,
            derived_seeds={"case_seed": campaign.batches[0].case_seed(1)},
            storage_root=storage,
        )
        candidate_seeds.add(reservation["candidate_seed"])
    assert (len(roots), len(seed_keys)) == (2, 1)
    assert candidate_seeds == {
        seeding.derive_seed(full.root_seed, "campaign_candidate", full.profile.id, seed_keys.pop(), "lentil", "primary", "original:1")
    }


def test_normal_resource_overrides_preserve_science_and_persist_effective_execution(generation_config_factory: Any, tmp_path: Any) -> None:
    """Resolve a bounded allocation through normal layers without changing sampling."""
    path, _ = generation_config_factory(natural_count=4, timeout=600, node_job_wall_time="01:00:00")
    original = config_service.load_campaign_config(path)
    overrides = {"node_jobs": 1, "max_admission_cases": 4, "cores_per_case": 8, "case_timeout_seconds": 1500, "no_retry": True}
    bounded = config_service.load_campaign_config(path, execution_overrides=overrides)
    assert (bounded.campaign_digest, bounded.source_name) == (original.campaign_digest, original.source_name)
    assert (bounded.batches[0].seed_base, bounded.batches[0].assignments) == (original.batches[0].seed_base, original.batches[0].assignments)
    values = bounded.execution_values
    # The case timeout never derives a node-job time: the authored 01:00:00 stays and merely has to fit 1500 s plus the margin.
    cluster = {"node_job_wall_time": "01:00:00", "cores_per_case": 8, "node_jobs": 1, "concurrent_cases_per_node": 3}
    assert {name: values["cluster"][name] for name in cluster} == cluster
    assert (values["runtime"]["timeout_seconds"], values["runtime"]["graceful_stop_reserve_seconds"]) == (1500, 300)
    assert values["runtime"]["license_wait"]["enabled"] is False
    assert values["submission"]["max_admission_cases"] == 4
    lifecycle.create_campaign(bounded, storage_root=tmp_path)
    plan = lifecycle.load_campaign_plan(bounded.profile.id, bounded.source_name, storage_root=tmp_path)
    assert plan["execution_overrides"] == overrides
    assert plan["execution_values"] == plan["batches"][0]["execution_values"] == values


@pytest.mark.parametrize(
    "overrides", [{"case_timeout_seconds": 0}, {"case_timeout_seconds": 5000}, {"node_jobs": 5}, {"cores_per_case": True}, {"no_retry": "yes"}]
)
def test_normal_resource_overrides_reject_invalid_values(generation_config_factory: Any, overrides: Any) -> None:
    """Reject malformed budgets before creating inputs or submitting jobs."""
    path, _ = generation_config_factory()
    with pytest.raises(config_service.GenerationConfigError):
        config_service.load_campaign_config(path, execution_overrides=overrides)


def test_a_revision_is_lowercase_text_joined_by_single_separators() -> None:
    """Only such labels form a Source name, which stays one filesystem component; a dot is allowed in run labels, not here (docs/07)."""
    design = "lentil-2__ref-range__sobol-seed-17"
    for label in ("fix", "v2_a+b"):
        assert identity.source_name(identity.revised_source_label(design, label), "a" * 64) == f"{design}__rev-{label}"
    for invalid in ("Upper", "dot.v2", "a__b", "-lead", "trail-", "nested/label", "", 7):
        with pytest.raises(ValueError, match="Revision"):
            identity.revision_label(invalid)
    with pytest.raises(ValueError, match="filesystem component limit"):
        identity.source_name("a" * 256, "a" * 64)


def test_a_revision_labels_the_source_and_changes_no_science(generation_config_factory: Any) -> None:
    """The authored key and the run override name the Source ``<name>__rev-LABEL`` alike, without touching seeds or the digest."""
    path, _ = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    authored = yaml.safe_load(path.read_text())
    plain = config_service.load_campaign_config(path)
    by_key = config_service.load_campaign_config(path, authored_value={**authored, "revision": "fix-1"})
    by_override = config_service.load_campaign_config(path, scientific_overrides={"revision": "fix-1"})

    def science(campaign: Any) -> tuple[Any, ...]:
        batches = [(batch.batch_id, batch.seed_base, batch.assignments) for batch in campaign.batches]
        return campaign.campaign_name, campaign.campaign_digest, lifecycle._resolved_plan(campaign)["seed_key"], batches

    assert plain.source_name == plain.campaign_name == path.stem
    assert by_key.source_name == by_override.source_name == f"{plain.campaign_name}__rev-fix-1"
    assert science(by_key) == science(by_override) == science(plain)
    assert lifecycle._resolved_plan(by_override)["scientific_overrides"] == {"revision": "fix-1"}
    for options in ({"authored_value": {**authored, "revision": "Free Label"}}, {"scientific_overrides": {"revision": "Free Label"}}):
        with pytest.raises(config_service.GenerationConfigError, match="Revision"):
            config_service.load_campaign_config(path, **options)


def test_seed_key_depends_on_scientific_design_and_not_on_the_display_name() -> None:
    """Candidate seeds survive renaming but change with design sizes, design kinds, seed base, or purpose."""
    design = {
        "task": "transient_drying",
        "domain_profile": "reference_range",
        "design_recipe": sampling_service.DESIGN_RECIPE,
        "seed_base": 9220,
        "purpose": "source_generation",
    }
    designs = {"lentil": {"test": 2}, "chickpea": {"test": 2}}
    key = seeding.campaign_seed_key(designs=designs, **design)
    assert key == seeding.campaign_seed_key(designs={"chickpea": {"test": 2}, "lentil": {"test": 2}}, **design)
    assert key != seeding.campaign_seed_key(designs={**designs, "lentil": {"test": 4}}, **design)
    assert key != seeding.campaign_seed_key(designs={**designs, "lentil": {"train": 2}}, **design)
    assert key != seeding.campaign_seed_key(designs=designs, **{**design, "seed_base": 9221})
    assert key != seeding.campaign_seed_key(designs=designs, **{**design, "purpose": "other"})


def test_dataset_plan_envelope_reuses_source_and_preserves_frozen_authorship(generation_config_factory: Any, tmp_path: Any) -> None:
    """Roles, splits and plan location stay outside the Source identity, and a run restores its campaign after its plan file is gone."""
    path, _ = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    authored = yaml.safe_load(path.read_text())
    for key in ("sources_config", "registry_config", "common_config", "operations_config", "bed_fields_config", "profile_config", "execution_config"):
        authored[key] = str((path.parent / authored[key]).resolve())
    plans = common.paths.get_project_root() / "configs/02_datasets"
    plans.mkdir(parents=True)
    first, second = plans / "first.yaml", plans / "second.yaml"
    first.write_text("materials: {lentil: {role: id}}\n")
    second.write_text("materials: {lentil: {role: ood}}\n")
    campaigns = [config_service.load_campaign_config(plan, authored_value=authored) for plan in (first, second)]
    source_name, storage = campaigns[0].source_name, tmp_path / "storage"
    assert (campaigns[1].source_name, campaigns[1].campaign_digest) == (source_name, campaigns[0].campaign_digest)
    root = lifecycle.create_campaign(campaigns[0], storage_root=storage)
    frozen = (root / "_record/campaign_plan.json").read_bytes()
    assert lifecycle.create_campaign(campaigns[1], storage_root=storage) == root
    assert (root / "_record/campaign_plan.json").read_bytes() == frozen

    plan = lifecycle.load_campaign_plan("steady_flow", source_name, storage_root=storage)
    (recorded,) = (record for record in plan["source_files"] if record["relative_path"] == "configs/02_datasets/first.yaml")
    assert recorded["content"] == first.read_text()
    manifest = {
        "campaign_run_id": f"source~steady_flow~{source_name}",
        "remote_storage_root": str(storage),
        "source_name": source_name,
        "simulation_profile": "steady_flow",
        "campaign_config": "configs/02_datasets/first.yaml",
        "execution_config_digest": common.serialization.canonical_json_sha256(plan["execution_values"]),
        "selected_batch_names": [batch.batch_name for batch in campaigns[0].batches],
        **{key: plan[key] for key in ("campaign_name", "campaign_digest", "campaign_id")},
    }
    first.unlink()
    restored = lifecycle.campaign_from_frozen_run(manifest, storage_root=storage)
    assert restored.authored_value == plan["authored_value"] == authored
    assert (restored.source_name, restored.campaign_digest) == (source_name, campaigns[0].campaign_digest)
    assert restored.batches[0].case_seed(1) == campaigns[0].batches[0].case_seed(1)


def test_a_campaign_locator_is_a_canonical_repository_path(generation_config_factory: Any) -> None:
    """A Dataset plan is admitted; a traversing, an absolute and a non-YAML locator are refused."""
    generation_config_factory(simulation_profile="steady_flow", natural_count=1)
    plan = common.paths.get_project_root() / "configs/02_datasets/plan.yaml"
    plan.parent.mkdir(parents=True)
    plan.write_text("plan: evidence\n")
    assert evidence.resolve_campaign_config_path("configs/02_datasets/plan.yaml") == plan
    for unsafe in ("configs/../plan.yaml", str(plan), "configs/02_datasets/plan.json"):
        with pytest.raises(ValueError, match="canonical generation campaign path"):
            evidence.resolve_campaign_config_path(unsafe)
