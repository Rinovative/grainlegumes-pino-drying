"""Common Generation run planning and lifecycle contracts.

Responsibilities:
  - Check schema-based run dispatch and the authored-campaign plan resolved from a Dataset plan
  - Check that the run configuration and the cases loader's layers refuse a repeated mapping key, also inside a merge
    source or as an equal spelling, keep a key that overrides a merged one, and name the repeating layer as the owner

Design principles:
  - Planning rejects unknown schema kinds before any loader runs

This module does NOT:
  - Prepare cases or submit scheduler jobs during planning
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from src import common
from src.generation import generation_run as run_service
from src.generation.cases import generation_cases_config as config_service
from src.generation.cli import cli_generation

COMMIT = "a" * 40


def _write_yaml(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _campaign(*, profile: str = "steady_flow", purpose: str = "source_generation") -> SimpleNamespace:
    batch = SimpleNamespace(
        batch_id=f"{profile}-batch",
        case_indices=(0, 1),
        material_family="Lentil",
        sampling_regime="test",
        profile=SimpleNamespace(id=profile),
        case_input_config_digest="input-digest",
        case_id=lambda index: f"case_{index:04d}",
        case_seed=lambda index: 100 + index,
    )
    return SimpleNamespace(
        profile=SimpleNamespace(id=profile),
        campaign_name=f"{profile}-campaign",
        campaign_digest=f"{profile}-campaign-digest",
        campaign_purpose=purpose,
        scientific_overrides={},
        execution_overrides={},
        authored_value=None,
        batches=(batch,),
        execution_values={"retention_policy": "compact"},
    )


def test_dispatches_by_schema_kind_and_builds_campaign_units(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve campaign schemas into ordered common work units."""
    config = _write_yaml(tmp_path / "mutable-name.yaml", "schema_kind: generation_source_campaign\n")
    monkeypatch.setattr(run_service.config_service, "load_campaign_config", lambda *_args, **_kwargs: _campaign())
    monkeypatch.setattr(run_service.campaign_service, "campaign_run_id", lambda *_args, **_kwargs: "durable-campaign-run")

    plan = run_service.resolve_generation_run(config, source_commit=COMMIT, repository_root=tmp_path)

    assert plan.run_kind == "campaign"
    assert plan.identity == "durable-campaign-run"
    assert [unit.unit_id for unit in plan.units] == ["steady_flow-batch:case_0000", "steady_flow-batch:case_0001"]
    assert "build_packages" not in plan.lifecycle_stages
    assert plan.to_payload()["config_identity"]


def test_rejects_unknown_top_level_schema_without_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject unknown schema kinds before invoking a specialized loader."""
    config = _write_yaml(tmp_path / "anything.yaml", "schema_kind: unknown\n")
    monkeypatch.setattr(
        run_service.config_service,
        "load_campaign_config",
        lambda *_args, **_kwargs: pytest.fail("campaign loader must not be called"),
    )

    with pytest.raises(ValueError, match="Unsupported Generation run schema_kind"):
        run_service.resolve_generation_run(config, source_commit=COMMIT, repository_root=tmp_path)


def test_a_run_configuration_that_repeats_a_key_is_refused_before_dispatch(tmp_path: Path) -> None:
    """YAML would keep the last of two equal keys, so the run configuration is refused with the keys and the line."""
    config = _write_yaml(tmp_path / "repeated.yaml", "schema_kind: generation_source_campaign\nschema_kind: unknown\n")
    with pytest.raises(ValueError, match=r"repeats the mapping keys \['schema_kind'\] at line 1"):
        run_service.resolve_generation_run(config, source_commit=COMMIT, repository_root=tmp_path)


def test_a_material_layer_that_repeats_a_nested_key_is_refused_and_named_as_the_owner(generation_config_factory: Any) -> None:
    """Every layer of the cases loader refuses a repeated key, here one nested in a material file; validate-config names that file."""
    path, _ = generation_config_factory(simulation_profile="steady_flow")
    material_path = common.paths.get_project_root() / "configs/01_generation/physical_model/materials/lentil.yaml"
    lines = material_path.read_text(encoding="utf-8").splitlines(keepends=True)
    position = next(index for index, line in enumerate(lines) if line.strip() == "C_osw: 0.8")
    material_path.write_text("".join([*lines[: position + 1], lines[position], *lines[position + 1 :]]), encoding="utf-8")
    with pytest.raises(config_service.GenerationConfigError, match=r"repeats the mapping keys \['C_osw'\] at line \d+") as refused:
        config_service.load_campaign_config(path)
    details = config_service.validation_error_details(path, refused.value)
    owner = "configs/01_generation/physical_model/materials/lentil.yaml"
    assert (details["file"], details["owner_to_edit"], details["key"], details["actual_value"]) == (owner, owner, "oswin.components.C_osw", 0.8)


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
    generation_config_factory: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Actual command parsing resolves an authored campaign from a Dataset plan."""
    path, _ = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    authored = yaml.safe_load(path.read_text())
    for key in ("sources_config", "registry_config", "common_config", "operations_config", "bed_fields_config", "profile_config", "execution_config"):
        authored[key] = str((path.parent / authored[key]).resolve())
    plan_path = common.paths.get_project_root() / "configs/02_datasets/test-plan.yaml"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text("schema_kind: dataset_plan\nroles: {lentil: train}\n")
    original = plan_path.read_bytes()
    expected = config_service.load_campaign_config(plan_path, authored_value=authored)
    assert (
        cli_generation.main(
            [
                "resolve-generation-run",
                str(plan_path),
                "--git-commit",
                COMMIT,
                "--authored-value-json",
                json.dumps(authored),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["authored_value"] == authored
    assert payload["input_identity"] == expected.campaign_digest
    assert payload["config_path"] == "configs/02_datasets/test-plan.yaml"
    assert cli_generation.main(["validate-config", str(plan_path), "--authored-value-json", json.dumps(authored)]) == 0
    inspection = json.loads(capsys.readouterr().out)
    assert inspection["total_case_count"] == 2
    assert plan_path.read_bytes() == original
