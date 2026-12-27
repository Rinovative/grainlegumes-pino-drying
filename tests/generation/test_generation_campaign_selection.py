"""Current source design, input admission, and catalog contracts.

Responsibilities:
  - Check complete candidate publication, idempotent reuse, and frozen-input admission
  - Check the one rule by which a candidate, also a twin beside its base case, fills its slot, keeps it waiting or opens it
  - Check the success-rate bound, the stop rule and the tolerated failures that size admission
  - Check that a plan's minimum success rate is pre-registered once, reproduced exactly on rerun and only lowered explicitly
  - Check that each rate record is one record per material, read by every design of it, and refused from another campaign
  - Check that only a plan campaign without an explicit cap records its admission cap as derived (null)

Design principles:
  - Exact candidate bytes and frozen science govern Source admission
  - The minimum success rate is policy: it never changes the Source identity or the sampling seeds

This module does NOT:
  - Execute candidates or build Dataset packages
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cases import generation_cases_selection as selection
from src.generation.contracts import generation_contracts_source as source
from src.generation.publication import generation_publication_catalog as catalog

inputs = generation.cases.input_generation


def _steady(factory: Any, **options: Any) -> tuple[Path, Any]:
    """Return the path and the loaded campaign of a steady lentil Source with two test cases."""
    config_path, _template = factory(simulation_profile="steady_flow", **({"natural_count": 2} if "designs" not in options else {}), **options)
    return config_path, generation.cases.config.load_campaign_config(config_path)


def test_source_inputs_need_the_complete_plan_and_republish_idempotently(generation_config_factory: Any, tmp_path: Path) -> None:
    """Plan the full design before generating cases, publish exactly its candidates, and reuse every published byte."""
    _config_path, campaign = _steady(generation_config_factory)
    batch, storage = campaign.batches[0], tmp_path / "scientific-storage"
    with pytest.raises(FileNotFoundError, match=r"campaign_plan\.json"):
        inputs.generate_input_cases(batch, 1, storage_root=storage)

    root = lifecycle.create_campaign(campaign, storage_root=storage)
    first = inputs.generate_input_cases(batch, 2, storage_root=storage)
    assert first.metadata_directory == root / "materials" / "lentil" / "_record" / "test"
    assert first.raw_directory == root / "materials" / "lentil"
    assert first.generated_case_count == 2
    references = inputs.admit_configured_input_references(batch, storage_root=storage)
    assert {index: reference.case_payload()["case_id"] for index, reference in references.items()} == {1: "case_0001", 2: "case_0002"}
    plan = lifecycle.load_campaign_plan("steady_flow", campaign.source_name, storage_root=storage)
    assert plan["original_design_sizes"] == {"lentil": {"test": 2}}
    rows = catalog.list_campaign_cases("steady_flow", campaign.source_name, storage_root=storage)
    assert [(row["case_id"], row["outcome"]) for row in rows] == [("case_0001", "pending"), ("case_0002", "pending")]

    published = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    lifecycle.create_campaign(campaign, storage_root=storage)
    second = inputs.generate_input_cases(batch, 2, storage_root=storage)
    assert (second.generated_case_count, second.reused_case_count) == (0, 2)
    assert first.input_generation_id == second.input_generation_id
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == published


def test_input_admission_rejects_a_changed_case_identity(generation_config_factory: Any, tmp_path: Path) -> None:
    """One differing field is enough, whether the case or its whole batch owns it."""
    _config_path, campaign = _steady(generation_config_factory)
    batch, storage = campaign.batches[0], tmp_path / "scientific-storage"
    lifecycle.create_campaign(campaign, storage_root=storage)
    inputs.generate_input_cases(batch, 2, storage_root=storage)
    case_path = inputs.admit_configured_input_references(batch, storage_root=storage)[1].case_directory / "case.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    for field in ("case_input_id", "batch_identity", "scientific_config_digest"):
        common.serialization.atomic_write_json(case_path, {**case, field: "0" * 64})
        with pytest.raises(FileExistsError, match="source identity disagrees with its manifest"):
            inputs.admit_configured_input_references(batch, storage_root=storage)


def test_producer_code_invalidates_reuse_but_documentation_preserves_seeds(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bind cache and Source identity to producing code without reseeding science; solver code changes the Source, not its inputs."""
    executing_source = Path(source.__file__).resolve().parents[2]
    recovered = tmp_path / "producer-source"
    for relative in source.GENERATION_SOURCE_PROJECTION.members(executing_source):
        destination = recovered / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(executing_source / relative, destination)
    identity, source_identity = source.input_producer_identity, source.source_producer_identity
    monkeypatch.setattr(source, "input_producer_identity", lambda _root=None: identity(recovered))
    monkeypatch.setattr(source, "source_producer_identity", lambda: source_identity(recovered))

    def edit(relative: str, old: str, new: str) -> None:
        text = (recovered / relative).read_text()
        assert old in text
        (recovered / relative).write_text(text.replace(old, new, 1))

    config_path, original = _steady(generation_config_factory)
    storage, load = tmp_path / "science", generation.cases.config.load_campaign_config
    lifecycle.create_campaign(original, storage_root=storage)
    first = inputs.generate_input_cases(original.batches[0], 2, storage_root=storage)
    edit("generation/cases/generation_cases_fields.py", "import numpy as np", "# Documentation-only clarification.\nimport numpy as np")
    documented = load(config_path)
    assert (documented.producer_identity, documented.source_name) == (original.producer_identity, original.source_name)
    reused = inputs.generate_input_cases(documented.batches[0], 2, storage_root=storage)
    assert (reused.input_generation_id, reused.reused_case_count) == (first.input_generation_id, 2)

    # A changed numerical implementation is a real source edit, not a version knob.
    edit("generation/cases/generation_cases_fields.py", "import numpy as np", "import numpy as numpy_changed")
    changed = load(config_path)
    assert changed.source_name == original.source_name
    assert changed.campaign_digest != original.campaign_digest
    with pytest.raises(ValueError, match="--revision LABEL"):
        lifecycle.create_campaign(changed, storage_root=storage)
    renamed = {**yaml.safe_load(config_path.read_text()), "revision": "updated-producer-source"}
    changed = load(config_path, authored_value=renamed)
    assert (changed.batches[0].seed_base, changed.batches[0].assignments) == (original.batches[0].seed_base, original.batches[0].assignments)
    lifecycle.create_campaign(changed, storage_root=storage)
    regenerated = inputs.generate_input_cases(changed.batches[0], 2, storage_root=storage)
    assert regenerated.input_generation_id != first.input_generation_id
    assert (regenerated.generated_case_count, regenerated.reused_case_count) == (2, 0)

    edit("generation/runtime/generation_runtime_comsol.py", 'COMSOL_JOB_TAG: Final = "b1"', 'COMSOL_JOB_TAG: Final = "b2"')
    solver_changed = load(config_path, authored_value=renamed)
    assert solver_changed.campaign_digest != changed.campaign_digest
    with pytest.raises(ValueError, match="--revision LABEL"):
        lifecycle.create_campaign(solver_changed, storage_root=storage)
    assert inputs.configured_input_generation_id(solver_changed.batches[0]) == regenerated.input_generation_id
    assert solver_changed.batches[0].seed_base == changed.batches[0].seed_base


@pytest.mark.parametrize(
    ("own", "base", "state"),
    [
        ("successful", None, "filled"),  # a natural case has no base case
        ("failed", None, "open"),
        ("pending", None, "waiting"),
        ("successful", "successful", "filled"),
        ("successful", "failed", "open"),
        ("successful", "pending", "waiting"),
        ("successful", "unreserved", "waiting"),
        ("failed", "pending", "open"),  # the twin itself failed, whatever becomes of its base case
        ("pending", "failed", "waiting"),  # a running twin is no failure
    ],
)
def test_a_candidate_fills_its_slot_keeps_it_waiting_or_opens_it(own: str, base: str | None, state: str) -> None:
    """Membership and replacement planning read one rule: a twin fills its slot only beside a base case that succeeded."""

    def candidate(outcome: str) -> dict[str, Any] | None:
        decision = None if outcome == "pending" else {"outcome": outcome}
        return None if outcome == "unreserved" else {"decision": decision}

    record = candidate(own)
    assert record is not None
    assert selection.slot_state(record if base is None else {**record, "base": candidate(base)}) == state


def test_a_batch_stops_when_its_clopper_pearson_bound_falls_below_its_minimum_success_rate() -> None:
    """Bound k of n decided candidates by the one-sided 95 % Beta quantile; nothing decided never stops a batch."""
    for successful, decided, bound in ((0, 1, 0.95), (1, 3, 0.8646), (3, 3, 1.0)):
        assert selection.success_rate_upper_bound(successful, decided) == pytest.approx(bound, abs=1e-4)
    # One failure leaves the bound at 0.95, the second stops; 1 of 3 has the bound 0.865, 1 of 4 has 0.751.
    for successful, decided, rate, stopped in ((0, 0, 1.0, False), (0, 1, 0.9, False), (0, 2, 0.9, True), (1, 3, 0.8, False), (1, 4, 0.8, True)):
        assert selection.success_rate_stopped(successful, decided, minimum_success_rate=rate) is stopped


def test_tolerated_failures_are_the_most_a_batch_can_have_and_still_reach_its_count() -> None:
    """The last success is admitted at count - 1 successes and f failures, one more would stop the batch; a tiny rate has no bounded cap."""
    for count, rate, failures in ((150, 0.9, 24), (30, 0.6, 30), (2, 1.0, 0)):
        assert selection.maximum_tolerated_failures(count, rate) == failures
        assert not selection.success_rate_stopped(count - 1, count - 1 + failures, minimum_success_rate=rate)
        assert selection.success_rate_stopped(count - 1, count + failures, minimum_success_rate=rate)
    with pytest.raises(ValueError, match="too small"):
        selection.maximum_tolerated_failures(30, 1e-20)


def _with_rate(config_path: Path, rate: Any, **options: Any) -> Any:
    """Load the test campaign as an in-memory authored value that carries a Dataset plan's minimum success rate."""
    authored = {**yaml.safe_load(config_path.read_text(encoding="utf-8")), "minimum_success_rate": rate}
    return generation.cases.config.load_campaign_config(config_path, authored_value=authored, **options)


def _amend(campaign: Any, storage: Path, rate: float, *, reason: str = "Known hard corner") -> tuple[float, float]:
    return lifecycle.amend_minimum_success_rate(
        "steady_flow", campaign.source_name, "lentil", minimum_success_rate=rate, reason=reason, storage_root=storage
    )


def test_a_plan_rate_is_preregistered_once_reproduced_exactly_and_only_lowered_explicitly(generation_config_factory: Any, tmp_path: Path) -> None:
    """The frozen plan holds s; a rerun with another s is refused; an explicit amendment lowers s and a raise is refused."""
    config_path, plain = _steady(generation_config_factory)
    campaign, storage = _with_rate(config_path, 0.8), tmp_path / "scientific-storage"
    assert (campaign.source_name, campaign.campaign_digest, campaign.root_seed) == (plain.source_name, plain.campaign_digest, plain.root_seed)
    root = lifecycle.create_campaign(campaign, storage_root=storage)

    def policy() -> dict[str, Any]:
        (entry,) = lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=storage)
        return {name: entry[name] for name in ("minimum_success_rate", "successful", "decided", "stopped", "amendments")}

    registered = {"minimum_success_rate": 0.8, "successful": 0, "decided": 0, "stopped": False, "amendments": []}
    assert policy() == registered
    assert lifecycle.create_campaign(campaign, storage_root=storage) == root
    with pytest.raises(ValueError, match=r"pre-registered per Source.*records 0\.8.*requests 0\.7"):
        lifecycle.create_campaign(_with_rate(config_path, 0.7), storage_root=storage)
    with pytest.raises(ValueError, match=r"records 0\.8.*requests None"):
        lifecycle.create_campaign(plain, storage_root=storage)

    assert _amend(campaign, storage, 0.6) == (0.8, 0.6)
    assert _amend(campaign, storage, 0.6, reason="Repeat") == (0.6, 0.6)
    lifecycle.create_campaign(campaign, storage_root=storage)
    amendment = {"amendment_index": 1, "minimum_success_rate": 0.6, "reason": "Known hard corner"}
    assert policy() == {**registered, "minimum_success_rate": 0.6, "amendments": [amendment]}
    with pytest.raises(ValueError, match="can only be lowered"):
        _amend(campaign, storage, 0.7)
    with pytest.raises(ValueError, match="non-empty reason"):
        _amend(campaign, storage, 0.5, reason=" ")
    common.paths.resolve_generation_selected_pool_path(root).write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="sealed selected-success pool"):
        _amend(campaign, storage, 0.5)


def test_only_a_plan_campaign_without_an_explicit_cap_records_a_derived_admission_cap(generation_config_factory: Any) -> None:
    """A Dataset plan's campaign records null, which follows its rates; an explicit cap and a campaign without a plan keep their integer."""
    config_path, plain = _steady(generation_config_factory, max_admission_cases=4)
    campaigns = (_with_rate(config_path, 0.8), _with_rate(config_path, 0.8, execution_overrides={"max_admission_cases": 4}), plain)
    assert [campaign.execution_values["submission"]["max_admission_cases"] for campaign in campaigns] == [None, 4, 4]


def test_an_amendment_of_another_campaign_is_refused(generation_config_factory: Any, tmp_path: Path) -> None:
    """A rate record that this campaign did not write never changes the rate."""
    _config_path, campaign = _steady(generation_config_factory)
    root = lifecycle.create_campaign(campaign, storage_root=tmp_path)
    _amend(campaign, tmp_path, 0.5)
    (path,) = root.rglob("amendment_*.json")
    common.serialization.atomic_write_json(path, {**json.loads(path.read_text(encoding="utf-8")), "campaign_digest": "other"})
    with pytest.raises(ValueError, match="unsupported schema or belongs to another campaign"):
        lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=tmp_path)


def test_a_source_without_a_plan_starts_at_one_and_is_lowered_through_its_campaign_handle(generation_config_factory: Any, tmp_path: Path) -> None:
    """A plain Source records nothing and uses s = 1; amend-replacements lowers one material and a late plan rate is refused."""
    config_path, campaign = _steady(generation_config_factory)
    root = lifecycle.create_campaign(campaign, storage_root=tmp_path)
    assert not list(root.rglob("amendment_*.json"))
    (entry,) = lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=tmp_path)
    assert (entry["minimum_success_rate"], entry["amendments"]) == (1.0, [])

    def amend(run_id: str, material: str) -> dict[str, Any]:
        return generation.campaign.amend_minimum_success_rate(
            run_id, material, minimum_success_rate=0.5, reason="Accept a known failure", storage_root=tmp_path
        )

    run_id = f"source~steady_flow~{campaign.source_name}"
    amended = amend(run_id, "lentil")
    assert (amended["previous_minimum_success_rate"], amended["minimum_success_rate"]) == (1.0, 0.5)
    lifecycle.create_campaign(campaign, storage_root=tmp_path)
    with pytest.raises(ValueError, match=r"records None.*requests 0\.9"):
        lifecycle.create_campaign(_with_rate(config_path, 0.9), storage_root=tmp_path)
    with pytest.raises(ValueError, match="no original batch of material"):
        amend(run_id, "faba")
    with pytest.raises(ValueError, match="canonical source campaign"):
        amend("legacy-run", "lentil")


def test_every_design_of_a_material_reads_its_one_rate_record(generation_config_factory: Any, tmp_path: Path) -> None:
    """A lowering is one numbered record per material, so all its designs switch at once; a partial preparation under another rate writes nothing."""
    config_path, plain = _steady(generation_config_factory, designs={"train": 1, "validation": 1, "test": 1})
    campaign = _with_rate(config_path, 0.9)
    root = lifecycle.create_campaign(campaign, storage_root=tmp_path)
    before = sorted(root.rglob("*"))
    with pytest.raises(ValueError, match=r"records 0\.9.*requests None"):
        inputs.prepare_campaign_inputs(plain.select_batches((plain.batches[0].batch_name,)), git_commit="a" * 40, storage_root=tmp_path)
    assert sorted(root.rglob("*")) == before

    def policy() -> list[tuple[float, bool]]:
        """Return (s, stopped) of every original batch after two failures of the material (k/n 0/2: bound 0.776)."""
        failed = [{"reservation": {"material_family": "lentil"}, "decision": {"outcome": "failed"}}] * 2
        entries = lifecycle.replacement_policy("steady_flow", campaign.source_name, storage_root=tmp_path, records=failed)
        return [(entry["minimum_success_rate"], entry["stopped"]) for entry in entries]

    assert policy() == [(0.9, True)] * 3
    _amend(campaign, tmp_path, 0.8)
    assert policy() == [(0.8, True)] * 3  # still above the bound, so only the second lowering reopens the material
    amended = generation.campaign.amend_minimum_success_rate(
        f"source~steady_flow~{campaign.source_name}", "lentil", minimum_success_rate=0.5, reason="Known corner", storage_root=tmp_path
    )
    assert len(amended["batch_ids"]) == 3
    records = sorted(path.relative_to(root).as_posix() for path in root.rglob("amendment_*.json"))
    assert records == [f"materials/lentil/_record/amendments/amendment_000{number}.json" for number in (1, 2)]
    assert policy() == [(0.5, False)] * 3


def test_an_invalid_plan_rate_and_a_rate_in_a_campaign_file_are_refused(generation_config_factory: Any) -> None:
    """Reject a rate outside (0, 1], a boolean (numerically inside the range) and a mapping; only a Dataset plan pre-registers a valid one."""
    config_path, _campaign = _steady(generation_config_factory)
    for rate in (0, 1.5, True, {"lentil": 0.9}):
        with pytest.raises(generation.cases.config.GenerationConfigError, match="0 < s <= 1"):
            _with_rate(config_path, rate)
    authored = {**yaml.safe_load(config_path.read_text(encoding="utf-8")), "minimum_success_rate": 0.9}
    config_path.write_text(yaml.safe_dump(authored, sort_keys=False), encoding="utf-8")
    with pytest.raises(generation.cases.config.GenerationConfigError, match="pre-registered by a Dataset plan"):
        generation.cases.config.load_campaign_config(config_path)
