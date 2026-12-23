"""Current source design, input admission, and catalog contracts.

Responsibilities:
  - Check complete candidate publication, idempotent reuse, and frozen-input admission
  - Check the success-rate bound, the stop rule and the tolerated failures that size admission
  - Check that a plan's minimum success rate is pre-registered once, reproduced exactly on rerun and only lowered explicitly
  - Check that each rate record is one atomic record per material, read by every design of it, and absent after a failed publication
  - Check that only a plan campaign without an explicit cap records its admission cap as derived (null)

Design principles:
  - Exact candidate bytes and frozen science govern Source admission
  - The minimum success rate is policy: it never changes the Source identity or the sampling seeds

This module does NOT:
  - Execute candidates or build Dataset packages
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cases import generation_cases_selection as selection
from src.generation.contracts import generation_contracts_source as source
from src.generation.publication import generation_publication_catalog as catalog


def test_current_source_inputs_require_complete_plan_and_publish_exact_candidates(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Plan the full design before generating cases, without starting an external process."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    campaign = generation.cases.config.load_campaign_config(config_path)
    batch = campaign.batches[0]
    storage = tmp_path / "scientific-storage"
    with pytest.raises(FileNotFoundError, match=r"campaign_plan\.json"):
        generation.cases.input_generation.generate_input_cases(batch, 1, storage_root=storage)

    root = lifecycle.create_campaign(campaign, storage_root=storage)
    with (
        patch("subprocess.Popen", side_effect=AssertionError("input generation started a process")),
        patch("subprocess.run", side_effect=AssertionError("input generation started a process")),
    ):
        inputs = generation.cases.input_generation.generate_input_cases(batch, 2, storage_root=storage)
    assert inputs.metadata_directory == root / "materials" / "lentil" / "_record" / "test"
    assert inputs.raw_directory == root / "materials" / "lentil"
    assert inputs.generated_case_count == 2
    assert not list(root.rglob("input_generations"))
    references = generation.cases.input_generation.admit_configured_input_references(batch, storage_root=storage)
    assert sorted(references) == [1, 2]
    assert [references[index].case_payload()["case_id"] for index in (1, 2)] == ["case_0001", "case_0002"]
    plan = lifecycle.load_campaign_plan("steady_flow", campaign.source_name, storage_root=storage)
    assert plan["original_design_sizes"] == {"lentil": {"test": 2}}
    rows = catalog.list_campaign_cases("steady_flow", campaign.source_name, storage_root=storage)
    assert [(row["case_id"], row["outcome"]) for row in rows] == [("case_0001", "pending"), ("case_0002", "pending")]


def test_source_input_republication_is_idempotent_and_preserves_case_bytes(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Reuse exact published inputs without changing the original design."""
    config_path, _template = generation_config_factory(simulation_profile="transient_drying", natural_count=2)
    campaign = generation.cases.config.load_campaign_config(config_path)
    batch = campaign.batches[0]
    storage = tmp_path / "scientific-storage"
    root = lifecycle.create_campaign(campaign, storage_root=storage)
    first = generation.cases.input_generation.generate_input_cases(batch, 2, storage_root=storage)
    first_bytes = {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    lifecycle.create_campaign(campaign, storage_root=storage)
    second = generation.cases.input_generation.generate_input_cases(batch, 2, storage_root=storage)
    assert second.generated_case_count == 0
    assert second.reused_case_count == 2
    assert first.input_generation_id == second.input_generation_id
    assert {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()} == first_bytes


def test_input_admission_rejects_tampered_candidate_and_frozen_science(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Fail closed on changed case identity or a conflicting same-name campaign."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    campaign = generation.cases.config.load_campaign_config(config_path)
    batch = campaign.batches[0]
    storage = tmp_path / "scientific-storage"
    lifecycle.create_campaign(campaign, storage_root=storage)
    generation.cases.input_generation.generate_input_cases(batch, 2, storage_root=storage)
    references = generation.cases.input_generation.admit_configured_input_references(batch, storage_root=storage)
    case_path = references[1].case_directory / "case.json"
    original = json.loads(case_path.read_text(encoding="utf-8"))
    corrupted = {**original, "case_input_id": "0" * 64}
    common.serialization.atomic_write_json(case_path, corrupted)
    with pytest.raises((FileExistsError, ValueError, RuntimeError)):
        generation.cases.input_generation.admit_configured_input_references(batch, storage_root=storage)
    common.serialization.atomic_write_json(case_path, original)
    assert generation.cases.input_generation.admit_configured_input_references(batch, storage_root=storage)[1].case_payload() == original
    unexpected = references[1].case_directory / "solved.mph"
    unexpected.write_bytes(b"unexpected execution artifact")
    with pytest.raises((FileExistsError, ValueError, RuntimeError)):
        generation.cases.input_generation.admit_configured_input_references(batch, storage_root=storage)
    unexpected.unlink()


def test_producer_code_invalidates_reuse_but_documentation_preserves_seeds(
    generation_config_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind cache and Source identity to producing code without reseeding science."""
    executing_source = Path(source.__file__).resolve().parents[2]
    recovered = tmp_path / "producer-source"
    for relative in source.GENERATION_SOURCE_PROJECTION.members(executing_source):
        destination = recovered / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(executing_source / relative, destination)
    identity = source.input_producer_identity
    monkeypatch.setattr(source, "input_producer_identity", lambda _root=None: identity(recovered))
    source_identity = source.source_producer_identity
    monkeypatch.setattr(source, "source_producer_identity", lambda: source_identity(recovered))
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    original = generation.cases.config.load_campaign_config(config_path)
    storage = tmp_path / "science"
    lifecycle.create_campaign(original, storage_root=storage)
    first = generation.cases.input_generation.generate_input_cases(original.batches[0], 2, storage_root=storage)
    producing_file = recovered / "generation/cases/generation_cases_fields.py"
    producing_file.write_text(producing_file.read_text() + "\n# Documentation-only clarification.\n")
    documented = generation.cases.config.load_campaign_config(config_path)
    assert documented.producer_identity == original.producer_identity
    assert documented.source_name == original.source_name
    reused = generation.cases.input_generation.generate_input_cases(documented.batches[0], 2, storage_root=storage)
    assert reused.input_generation_id == first.input_generation_id
    assert reused.reused_case_count == 2

    # A changed numerical implementation is a real source edit, not a version knob.
    producing_file.write_text(producing_file.read_text().replace("import numpy as np", "import numpy as numpy_changed", 1))
    changed = generation.cases.config.load_campaign_config(config_path)
    assert changed.producer_identity != original.producer_identity
    assert changed.source_name == original.source_name
    assert changed.campaign_digest != original.campaign_digest
    with pytest.raises(ValueError, match="--revision LABEL"):
        lifecycle.create_campaign(changed, storage_root=storage)
    renamed = {**yaml.safe_load(config_path.read_text()), "revision": "updated-producer-source"}
    changed = generation.cases.config.load_campaign_config(config_path, authored_value=renamed)
    assert changed.campaign_name == original.campaign_name
    assert changed.source_name == f"{original.source_name}__rev-updated-producer-source"
    assert changed.batches[0].seed_base == original.batches[0].seed_base
    assert changed.batches[0].assignments == original.batches[0].assignments
    lifecycle.create_campaign(changed, storage_root=storage)
    regenerated = generation.cases.input_generation.generate_input_cases(changed.batches[0], 2, storage_root=storage)
    assert regenerated.input_generation_id != first.input_generation_id
    assert regenerated.generated_case_count == 2
    assert regenerated.reused_case_count == 0

    solver_file = recovered / "generation/runtime/generation_runtime_comsol.py"
    solver_file.write_text(solver_file.read_text().replace('COMSOL_JOB_TAG: Final = "b1"', 'COMSOL_JOB_TAG: Final = "b2"'))
    solver_changed = generation.cases.config.load_campaign_config(config_path, authored_value=renamed)
    assert solver_changed.source_name == changed.source_name
    assert solver_changed.campaign_digest != changed.campaign_digest
    with pytest.raises(ValueError, match="--revision LABEL"):
        lifecycle.create_campaign(solver_changed, storage_root=storage)
    assert solver_changed.producer_identity is not None
    assert changed.producer_identity is not None
    assert solver_changed.producer_identity["implementation_sha256"] == changed.producer_identity["implementation_sha256"]
    assert generation.cases.input_generation.configured_input_generation_id(solver_changed.batches[0]) == regenerated.input_generation_id
    assert solver_changed.batches[0].seed_base == changed.batches[0].seed_base


@pytest.mark.parametrize(("successful", "decided", "bound"), [(0, 1, 0.95), (1, 3, 0.8646), (3, 3, 1.0)])
def test_success_rate_bound_is_the_one_sided_clopper_pearson_upper_limit(successful: int, decided: int, bound: float) -> None:
    """Bound k of n decided candidates by the 95 % Beta quantile, and by one when every decided candidate succeeded."""
    assert selection.success_rate_upper_bound(successful, decided) == pytest.approx(bound, abs=1e-4)


@pytest.mark.parametrize(
    ("successful", "decided", "rate", "stopped"),
    [
        (0, 0, 1.0, False),  # nothing decided never stops a batch
        (0, 1, 0.9, False),  # one failure leaves the bound at 0.95
        (0, 2, 0.9, True),  # a broken batch stops after its second failure
        (1, 3, 0.8, False),  # the bound 0.865 is still at or above s
        (1, 4, 0.8, True),  # the bound 0.751 falls below s
    ],
)
def test_a_batch_is_stopped_exactly_when_its_bound_falls_below_its_minimum_success_rate(
    successful: int,
    decided: int,
    rate: float,
    stopped: bool,
) -> None:
    """Stop a batch with at least one decision whose upper bound lies below s, and never while the bound reaches s."""
    assert selection.success_rate_stopped(successful, decided, minimum_success_rate=rate) is stopped


@pytest.mark.parametrize(("count", "rate", "failures"), [(150, 0.9, 24), (30, 0.6, 30), (2, 1.0, 0)])
def test_tolerated_failures_are_the_most_a_batch_can_have_and_still_reach_its_count(count: int, rate: float, failures: int) -> None:
    """The last success is admitted at count - 1 successes and f failures; one more failure would stop the batch first."""
    assert selection.maximum_tolerated_failures(count, rate) == failures
    assert not selection.success_rate_stopped(count - 1, count - 1 + failures, minimum_success_rate=rate)
    assert selection.success_rate_stopped(count - 1, count + failures, minimum_success_rate=rate)


@pytest.mark.parametrize("rate", [1e-20, 1e-300])
def test_tolerated_failures_refuse_a_rate_too_small_for_a_bounded_cap(rate: float) -> None:
    """A rate whose tolerated failures exceed the search bound raises an actionable ValueError, never a scipy error or a hang."""
    with pytest.raises(ValueError, match="too small"):
        selection.maximum_tolerated_failures(30, rate)


def _authored(config_path: Path, rate: Any) -> dict[str, Any]:
    """Return the test campaign as an in-memory authored value that carries a Dataset plan's minimum success rate."""
    return {**yaml.safe_load(config_path.read_text(encoding="utf-8")), "minimum_success_rate": rate}


def test_a_plan_rate_is_preregistered_once_reproduced_exactly_and_only_lowered_explicitly(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """The plan's s becomes amendment one; a rerun with another s is refused; an explicit amendment lowers s and a raise is refused."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    plain = generation.cases.config.load_campaign_config(config_path)
    campaign = generation.cases.config.load_campaign_config(config_path, authored_value=_authored(config_path, 0.8))
    assert (campaign.source_name, campaign.campaign_digest, campaign.root_seed) == (plain.source_name, plain.campaign_digest, plain.root_seed)
    storage = tmp_path / "scientific-storage"
    root = lifecycle.create_campaign(campaign, storage_root=storage)
    batch = campaign.batches[0]

    def policy() -> dict[str, Any]:
        (entry,) = lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=storage)
        return entry

    assert (policy()["minimum_success_rate"], policy()["successful"], policy()["decided"], policy()["stopped"]) == (0.8, 0, 0, False)
    assert [(item["amendment_index"], item["registered_by"]) for item in policy()["amendments"]] == [(1, "plan")]
    before = {path: path.read_bytes() for path in root.rglob("amendment_*.json")}
    assert lifecycle.create_campaign(campaign, storage_root=storage) == root
    assert {path: path.read_bytes() for path in root.rglob("amendment_*.json")} == before
    other = generation.cases.config.load_campaign_config(config_path, authored_value=_authored(config_path, 0.7))
    with pytest.raises(ValueError, match=r"pre-registered per Source.*records 0\.8.*requests 0\.7"):
        lifecycle.create_campaign(other, storage_root=storage)
    with pytest.raises(ValueError, match=r"records 0\.8.*requests None"):
        lifecycle.create_campaign(plain, storage_root=storage)

    material = batch.material_family
    lowered = lifecycle.amend_minimum_success_rate(
        "steady_flow", campaign.source_name, material, minimum_success_rate=0.6, reason="Known hard corner", storage_root=storage
    )
    assert lowered == (0.8, 0.6)
    assert lifecycle.amend_minimum_success_rate(
        "steady_flow", campaign.source_name, material, minimum_success_rate=0.6, reason="Repeat", storage_root=storage
    ) == (0.6, 0.6)
    lifecycle.create_campaign(campaign, storage_root=storage)
    assert policy()["minimum_success_rate"] == 0.6
    assert [(item["registered_by"], item["minimum_success_rate"], item["reason"]) for item in policy()["amendments"]] == [
        ("plan", 0.8, "authored plan generation.minimum_success_rate"),
        ("explicit", 0.6, "Known hard corner"),
    ]
    with pytest.raises(ValueError, match="can only be lowered"):
        lifecycle.amend_minimum_success_rate(
            "steady_flow", campaign.source_name, material, minimum_success_rate=0.7, reason="Raise", storage_root=storage
        )
    with pytest.raises(ValueError, match="non-empty reason"):
        lifecycle.amend_minimum_success_rate(
            "steady_flow", campaign.source_name, material, minimum_success_rate=0.5, reason=" ", storage_root=storage
        )
    common.paths.resolve_generation_selected_pool_path(root).write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="sealed selected-success pool"):
        lifecycle.amend_minimum_success_rate(
            "steady_flow", campaign.source_name, material, minimum_success_rate=0.5, reason="After sealing", storage_root=storage
        )


def test_only_a_plan_campaign_without_an_explicit_cap_records_a_derived_admission_cap(generation_config_factory: Any) -> None:
    """A Dataset plan's campaign records null, which follows its rates; an explicit cap and a campaign without a plan keep their integer."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2, max_admission_cases=4)

    def recorded(**kwargs: Any) -> Any:
        return generation.cases.config.load_campaign_config(config_path, **kwargs).execution_values["submission"]["max_admission_cases"]

    assert recorded(authored_value=_authored(config_path, 0.8)) is None
    assert recorded(authored_value=_authored(config_path, 0.8), execution_overrides={"max_admission_cases": 4}) == 4
    assert recorded() == 4


@pytest.mark.parametrize("index", [True, 1.0])
def test_an_amendment_index_must_be_a_non_boolean_integer(generation_config_factory: Any, tmp_path: Path, index: object) -> None:
    """A JSON ``true`` or ``1.0`` amendment index is malformed history, never amendment one."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    campaign = generation.cases.config.load_campaign_config(config_path, authored_value=_authored(config_path, 0.8))
    storage = tmp_path / "scientific-storage"
    (path,) = lifecycle.create_campaign(campaign, storage_root=storage).rglob("amendment_*.json")
    common.serialization.atomic_write_json(path, {**json.loads(path.read_text(encoding="utf-8")), "amendment_index": index})
    with pytest.raises(ValueError, match="amendments are malformed"):
        lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=storage)


def test_a_source_without_a_plan_starts_at_one_and_is_lowered_through_its_campaign_handle(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """A plain Source records nothing and uses s = 1; amend-replacements lowers one material and a late plan rate is refused."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    campaign = generation.cases.config.load_campaign_config(config_path)
    storage = tmp_path / "scientific-storage"
    root = lifecycle.create_campaign(campaign, storage_root=storage)
    assert not list(root.rglob("amendment_*.json"))
    (entry,) = lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=storage)
    assert (entry["minimum_success_rate"], entry["amendments"]) == (1.0, [])
    run_id = f"source~steady_flow~{campaign.source_name}"
    amended = generation.campaign.amend_minimum_success_rate(
        run_id, "lentil", minimum_success_rate=0.5, reason="Accept a known failure", storage_root=storage
    )
    assert (amended["previous_minimum_success_rate"], amended["minimum_success_rate"]) == (1.0, 0.5)
    lifecycle.create_campaign(campaign, storage_root=storage)
    late = generation.cases.config.load_campaign_config(config_path, authored_value=_authored(config_path, 0.9))
    with pytest.raises(ValueError, match=r"records None.*requests 0\.9"):
        lifecycle.create_campaign(late, storage_root=storage)
    with pytest.raises(ValueError, match="no original batch of material"):
        generation.campaign.amend_minimum_success_rate(run_id, "faba", minimum_success_rate=0.5, reason="No such material", storage_root=storage)
    with pytest.raises(ValueError, match="canonical source campaign"):
        generation.campaign.amend_minimum_success_rate("legacy-run", "lentil", minimum_success_rate=0.5, reason="No handle", storage_root=storage)


def _three_design_campaign(generation_config_factory: Any, tmp_path: Path) -> tuple[Any, Path, Path]:
    """Create a plan campaign (s = 0.9) whose one material has a train, a validation and a test design."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", designs={"train": 1, "validation": 1, "test": 1})
    campaign = generation.cases.config.load_campaign_config(config_path, authored_value=_authored(config_path, 0.9))
    storage = tmp_path / "scientific-storage"
    return campaign, storage, lifecycle.create_campaign(campaign, storage_root=storage)


def _material_policy(campaign: Any, storage: Path) -> list[tuple[float, bool]]:
    """Return (s, stopped) of every original batch after two failures of the material (k/n 0/2: bound 0.776)."""
    failed = [{"reservation": {"material_family": "lentil"}, "decision": {"outcome": "failed"}}] * 2
    entries = lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=storage, records=failed)
    return [(entry["minimum_success_rate"], entry["stopped"]) for entry in entries]


def test_an_amendment_is_one_record_of_the_material_that_every_design_reads(generation_config_factory: Any, tmp_path: Path) -> None:
    """The plan rate and each lowering are one numbered record per material, so all designs of the material switch at once."""
    campaign, storage, root = _three_design_campaign(generation_config_factory, tmp_path)
    assert _material_policy(campaign, storage) == [(0.9, True)] * 3
    run_id = f"source~steady_flow~{campaign.source_name}"
    amended = generation.campaign.amend_minimum_success_rate(run_id, "lentil", minimum_success_rate=0.5, reason="Known corner", storage_root=storage)
    assert (amended["previous_minimum_success_rate"], amended["minimum_success_rate"]) == (0.9, 0.5)
    assert len(amended["batch_ids"]) == 3
    assert sorted(path.relative_to(root).as_posix() for path in root.rglob("amendment_*.json")) == [
        "materials/lentil/_record/amendments/amendment_0001.json",
        "materials/lentil/_record/amendments/amendment_0002.json",
    ]
    assert _material_policy(campaign, storage) == [(0.5, False)] * 3


def test_a_crash_before_the_amendment_record_is_published_keeps_the_old_rate_everywhere(
    generation_config_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An amendment whose atomic publication fails leaves no record, so every design of the material keeps the old rate."""
    campaign, storage, root = _three_design_campaign(generation_config_factory, tmp_path)
    before = {path: path.read_bytes() for path in root.rglob("amendment_*.json")}
    publish = os.link

    def crash_on_amendment(source: str, destination: str | Path) -> None:
        if Path(destination).name.startswith("amendment_"):
            msg = "Synthetic crash before publication"
            raise OSError(msg)
        publish(source, destination)

    monkeypatch.setattr(os, "link", crash_on_amendment)
    with pytest.raises(OSError, match="Synthetic crash"):
        lifecycle.amend_minimum_success_rate(
            "steady_flow", campaign.source_name, "lentil", minimum_success_rate=0.5, reason="Lost", storage_root=storage
        )
    assert {path: path.read_bytes() for path in root.rglob("amendment_*.json")} == before
    assert _material_policy(campaign, storage) == [(0.9, True)] * 3


def test_a_plan_campaign_without_its_plan_record_fails_closed_instead_of_reading_s_1(generation_config_factory: Any, tmp_path: Path) -> None:
    """The frozen plan records s, so a missing record 1 is lost evidence, never the plan-less default of 1."""
    campaign, storage, root = _three_design_campaign(generation_config_factory, tmp_path)
    (root / "materials/lentil/_record/amendments/amendment_0001.json").unlink()
    with pytest.raises(ValueError, match=r"'lentil'.*pre-registered plan rate 0\.9"):
        lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=storage)


@pytest.mark.parametrize("requested", [None, 0.7, 0.9])
def test_a_reattachment_repeats_the_frozen_rate_and_finds_its_plan_record(
    generation_config_factory: Any, tmp_path: Path, requested: float | None
) -> None:
    """The rate is outside the campaign digest: with record 1 lost, another rate is refused by the frozen plan, the same by the history."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    campaign = generation.cases.config.load_campaign_config(config_path, authored_value=_authored(config_path, 0.9))
    storage = tmp_path / "scientific-storage"
    root = lifecycle.create_campaign(campaign, storage_root=storage)
    (root / "materials/lentil/_record/amendments/amendment_0001.json").unlink()
    authored = None if requested is None else _authored(config_path, requested)
    reattached = generation.cases.config.load_campaign_config(config_path, authored_value=authored)
    message = r"'lentil'.*pre-registered plan rate 0\.9" if requested == 0.9 else rf"records 0\.9.*requests {requested}"
    with pytest.raises(ValueError, match=message):
        lifecycle.create_campaign(reattached, storage_root=storage)


@pytest.mark.parametrize("requested", [None, 0.7, 0.9])
def test_partial_input_preparation_refuses_a_lost_plan_record_before_writing_inputs(
    generation_config_factory: Any, tmp_path: Path, requested: float | None
) -> None:
    """Partial preparation reopens the frozen campaign, so the rate and every history are checked before any input exists."""
    campaign, storage, root = _three_design_campaign(generation_config_factory, tmp_path)
    (root / "materials/lentil/_record/amendments/amendment_0001.json").unlink()
    authored = None if requested is None else _authored(campaign.source_path, requested)
    reopened = generation.cases.config.load_campaign_config(campaign.source_path, authored_value=authored)
    partial = reopened.select_batches((reopened.batches[0].batch_name,))
    before = sorted(storage.rglob("*"))
    message = r"'lentil'.*pre-registered plan rate 0\.9" if requested == 0.9 else rf"records 0\.9.*requests {requested}"
    with pytest.raises(ValueError, match=message):
        generation.cases.input_generation.prepare_campaign_inputs(partial, git_commit="a" * 40, storage_root=storage)
    assert sorted(storage.rglob("*")) == before


@pytest.mark.parametrize(("source", "target"), [("amendment_0001.json", "amendment_0002.json"), ("amendment_0002.json", "amendment_0003.json")])
def test_an_amendment_file_name_must_carry_its_contiguous_index(generation_config_factory: Any, tmp_path: Path, source: str, target: str) -> None:
    """A lone ``amendment_0002.json`` holding index 1, or a gap before a renamed record, is malformed history."""
    campaign, storage, root = _three_design_campaign(generation_config_factory, tmp_path)
    lifecycle.amend_minimum_success_rate(
        "steady_flow", campaign.source_name, "lentil", minimum_success_rate=0.5, reason="Lower", storage_root=storage
    )
    directory = root / "materials/lentil/_record/amendments"
    if source == "amendment_0001.json":
        (directory / "amendment_0002.json").unlink()
    (directory / source).rename(directory / target)
    with pytest.raises(ValueError, match=r"amendments are malformed.*'lentil'"):
        lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=storage)


def test_sealing_validates_every_material_history_and_writes_no_receipt_for_an_invalid_one(
    generation_config_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sealing freezes the population evidence, so it refuses a material whose rate history is invalid before writing the pool."""
    campaign, storage, root = _three_design_campaign(generation_config_factory, tmp_path)
    monkeypatch.setattr(lifecycle, "selected_successes", lambda *_args, **_kwargs: ())  # a met target without solving cases
    (root / "materials/lentil/_record/amendments/amendment_0001.json").unlink()
    with pytest.raises(ValueError, match="pre-registered plan rate"):
        lifecycle.seal_selected_pool("steady_flow", campaign.source_name, storage_root=storage)
    assert not common.paths.resolve_generation_selected_pool_path(root).exists()


def test_an_invalid_plan_rate_is_refused_by_the_campaign_loader(generation_config_factory: Any) -> None:
    """Reject a rate outside (0, 1] at either end, a boolean (numerically inside the range) and a mapping."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    for rate in (0, 1.5, True, {"lentil": 0.9}):
        with pytest.raises(generation.cases.config.GenerationConfigError, match="0 < s <= 1"):
            generation.cases.config.load_campaign_config(config_path, authored_value=_authored(config_path, rate))


def test_a_rate_written_into_a_campaign_file_is_refused_because_it_belongs_to_plans(generation_config_factory: Any) -> None:
    """A valid rate in a campaign file is refused: only a Dataset plan pre-registers it."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=2)
    config_path.write_text(yaml.safe_dump(_authored(config_path, 0.9), sort_keys=False), encoding="utf-8")
    with pytest.raises(generation.cases.config.GenerationConfigError, match="pre-registered by a Dataset plan"):
        generation.cases.config.load_campaign_config(config_path)
