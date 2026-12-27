"""Common Generation run planning and lifecycle contracts.

Responsibilities:
  - Check that an unknown run schema is refused and that the authored-campaign plan is resolved from a Dataset plan
  - Check that the run configuration and the cases loader's layers refuse a repeated mapping key, also inside a merge
    source or as an equal spelling, keep a key that overrides a merged one, and name the repeating layer as the owner

Design principles:
  - Planning reads authored values through the public service commands

This module does NOT:
  - Prepare cases or submit scheduler jobs during planning
"""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import common
from src.generation import generation_run as run_service
from src.generation.cases import generation_cases_config as config_service
from src.generation.cli import cli_generation

COMMIT = "a" * 40


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("schema_kind: unknown\n", "Unsupported Generation run schema_kind"),
        # YAML would keep the last of two equal keys, so the run configuration is refused with the keys and the line.
        ("schema_kind: generation_source_campaign\nschema_kind: unknown\n", r"repeats the mapping keys \['schema_kind'\] at line 1"),
    ],
    ids=["unknown-schema", "repeated-key"],
)
def test_a_run_configuration_of_unknown_schema_or_with_a_repeated_key_is_refused(tmp_path: Path, text: str, message: str) -> None:
    """The run configuration is refused before a campaign is loaded from it."""
    config = tmp_path / "run.yaml"
    config.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        run_service.resolve_generation_run(config, source_commit=COMMIT, repository_root=tmp_path)


def test_a_material_layer_that_repeats_a_nested_key_is_refused_and_named(generation_config_factory: Any) -> None:
    """Every layer of the cases loader refuses a repeated key, here one nested in a material file, and names that file."""
    path, _ = generation_config_factory(simulation_profile="steady_flow")
    material_path = common.paths.get_project_root() / "configs/01_generation/physical_model/materials/lentil.yaml"
    lines = material_path.read_text(encoding="utf-8").splitlines(keepends=True)
    position = next(index for index, line in enumerate(lines) if line.strip() == "C_osw: 0.8")
    material_path.write_text("".join([*lines[: position + 1], lines[position], *lines[position + 1 :]]), encoding="utf-8")
    with pytest.raises(config_service.GenerationConfigError, match=r"materials/lentil\.yaml repeats the mapping keys \['C_osw'\] at line \d+"):
        config_service.load_campaign_config(path)


@pytest.mark.parametrize(
    ("text", "repeated"),
    [("outer: {<<: {a: 1, a: 2}}\n", r"\['a'\]"), ("switches: {yes: 1, true: 2}\n", r"\['true', 'yes'\]")],
    ids=["inline-merge-source", "equal-spellings"],
)
def test_a_key_repeated_inside_a_merge_source_or_by_an_equal_spelling_is_refused(tmp_path: Path, text: str, repeated: str) -> None:
    """A merge source is an authored mapping too, and two spellings of one key (yes and true) collapse like a repeated key."""
    with pytest.raises(config_service.GenerationConfigError, match=rf"repeats the mapping keys {repeated} at line 1"):
        config_service.load_unique_key_yaml(text, path=tmp_path / "layer.yaml")


def test_a_key_that_overrides_a_merged_key_is_kept(tmp_path: Path) -> None:
    """Overriding a merged key is what a merge is for (the corner-test points), also through an anchored mapping merged twice."""
    text = "base: &base {a: 1, b: 2}\npoint: &point {<<: *base, a: 3}\nfirst: {<<: *point, c: 4}\nsecond: {<<: *point, b: 5}\n"
    loaded = config_service.load_unique_key_yaml(text, path=tmp_path / "layer.yaml")
    assert (loaded["point"], loaded["first"], loaded["second"]) == ({"a": 3, "b": 2}, {"a": 3, "b": 2, "c": 4}, {"a": 3, "b": 5})


def test_authored_campaign_plan_dispatches_mapping_and_preserves_plan_bytes(
    generation_config_factory: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """The commands resolve and inspect an authored campaign from a Dataset plan: its work units, purpose, case count and seed."""
    path, _ = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    authored = yaml.safe_load(path.read_text())
    for key in ("sources_config", "registry_config", "common_config", "operations_config", "bed_fields_config", "profile_config", "execution_config"):
        authored[key] = str((path.parent / authored[key]).resolve())
    plan_path = common.paths.get_project_root() / "configs/02_datasets/test-plan.yaml"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text("schema_kind: dataset_plan\nroles: {lentil: train}\n")
    original = plan_path.read_bytes()
    expected = config_service.load_campaign_config(plan_path, authored_value=authored)
    (batch,) = expected.batches
    options = ["--authored-value-json", json.dumps(authored)]

    assert cli_generation.main(["resolve-generation-run", str(plan_path), "--git-commit", COMMIT, *options]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["run_kind"], payload["config_path"]) == ("campaign", "configs/02_datasets/test-plan.yaml")
    assert payload["authored_value"] == authored
    assert payload["input_identity"] == expected.campaign_digest
    assert payload["identity"] == f"source~steady_flow~{expected.source_name}"
    assert [unit["unit_id"] for unit in payload["units"]] == [f"{batch.batch_id}:case_0001", f"{batch.batch_id}:case_0002"]

    assert cli_generation.main(["validate-config", str(plan_path), *options]) == 0
    inspection = json.loads(capsys.readouterr().out)
    assert (inspection["total_case_count"], inspection["case_counts"]["derived_total"]) == (2, 2)
    assert inspection["campaign_purpose"] == expected.campaign_purpose
    assert inspection["seed_plan"]["campaign_seed"] == batch.scientific_values["campaign_seed"]
    assert plan_path.read_bytes() == original
