"""Canonical input-generation storage, admission, and identity contracts.

Responsibilities:
  - Check input publication, reuse under a new commit, runtime preparation, and the dry run of the input command
  - Check that a finished case without inputs is refused unless it is a twin whose inputs were refused
  - Check that an input publication killed between its staged manifest and the end of its cleanup is finished by the next one, also
    where it extends a published batch, and that cases without a manifest block a publication
  - Check that a campaign admits exactly the inputs its run record names
  - Check the reference values of the scrambled Sobol sequence

Design principles:
  - Persisted case membership and admitted source bytes govern execution

This module does NOT:
  - Launch solvers or silently generate worker-side missing inputs
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from support.fake_slurm import Crash, crash_at
from support.generation_fixtures import lentil_generation_config

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cli import cli_generation
from src.generation.runtime import generation_runtime_preparation as runtime_preparation

if TYPE_CHECKING:
    from collections.abc import Iterable

_FAKE_GIT_COMMIT = "a" * 40
_OTHER_GIT_COMMIT = "b" * 40

inputs = generation.cases.input_generation


def _assert_only_stored_inputs(references: Iterable[Any]) -> None:
    """Require every admitted case input directory to hold its payload, reference, and input store and no CSV."""
    for reference in references:
        assert {path.name for path in reference.case_directory.iterdir()} == {"case.json", "input_reference.json", "inputs.h5"}


def test_a_request_past_the_batch_is_refused(generation_config_factory: Any, tmp_path: Path) -> None:
    config = lentil_generation_config(generation_config_factory, "steady_flow")
    with pytest.raises(ValueError, match="exceeds configured batch membership"):
        inputs.generate_input_cases(config, 2, case_start=config.case_indices[-1], storage_root=tmp_path / "storage")


def test_discovery_ignores_unmanifested_raw_directories(tmp_path: Path) -> None:
    """Use canonical metadata as the sole discovery boundary."""
    storage = tmp_path / "storage"
    source = common.paths.resolve_generation_campaign_directory("steady_flow", "unmanifested-source", storage_root=storage)
    (source / "lentil" / "case_0001").mkdir(parents=True)
    discovery = generation.cases.admission.discover_input_batches(storage)
    assert (discovery.sources, discovery.issues) == ((), ())


def test_runtime_preparation_renders_the_stored_inputs_and_never_generates(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The work directory gets the stored case and its CSV files, byte for byte as recorded, while storage keeps only the input store."""
    storage = tmp_path / "storage"
    config = lentil_generation_config(generation_config_factory, "transient_drying", storage_root=storage, natural_count=1)
    inputs.generate_input_cases(config, 1, storage_root=storage)

    def blocked(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Runtime preparation regenerated an already persisted case.")

    monkeypatch.setattr(generation.cases.case, "generate_case_input_bundle", blocked)
    prepared = runtime_preparation.prepare_case_work_directory(config, 1, storage_root=storage, work_root=tmp_path / "work")

    reference = inputs.admit_configured_input_references(config, storage_root=storage)[1]
    _assert_only_stored_inputs([reference])
    assert (reference.case_directory / "case.json").read_bytes() == (prepared.work_directory / "case.json").read_bytes()
    recorded = json.loads((reference.case_directory / "case.json").read_text())["input_files"]
    assert set(recorded) == {"fields.csv", "scalars.csv", "schedule.csv"}
    for filename, identity in recorded.items():
        rendered = (prepared.work_directory / filename).read_bytes()
        assert {"sha256": hashlib.sha256(rendered).hexdigest(), "size_bytes": len(rendered)} == identity
    assert not (prepared.work_directory / "inputs.h5").exists()


def _batch_commit(batch: Any) -> str:
    """Return the source commit recorded by one published input-batch manifest."""
    return json.loads((batch.metadata_directory / "input_generation_manifest.json").read_text())["git_commit"]


def test_commit_only_change_reuses_the_input_batch_and_keeps_its_original_commit(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new commit extends the same input batch, whose recorded commit stays the first one; any other science still conflicts."""
    storage = tmp_path / "storage"
    config = lentil_generation_config(generation_config_factory, "steady_flow", storage_root=storage)
    campaign = generation.cases.config.load_campaign_config(config.source_path)
    first = inputs.generate_input_cases(config, 2, case_start=config.case_indices[0], storage_root=storage)
    monkeypatch.setenv("GENERATION_GIT_COMMIT", _OTHER_GIT_COMMIT)

    prepared = inputs.prepare_campaign_inputs(campaign, git_commit=_OTHER_GIT_COMMIT, storage_root=storage)

    batch = prepared["batches"][0]
    assert batch["input_generation_id"] == first.input_generation_id
    assert (batch["reused_case_count"], batch["generated_case_count"]) == (2, 2)
    assert batch["source_git_commit"] == _batch_commit(first) == _FAKE_GIT_COMMIT
    admitted = inputs.admit_configured_input_references(config, storage_root=storage, validation_depth="full")
    assert set(admitted) == set(config.case_indices)
    _assert_only_stored_inputs(admitted.values())
    with pytest.raises(FileExistsError, match="its configuration or its producing code differs"):
        inputs.admit_configured_input_references(replace(config, scientific_config_digest="0" * 64), storage_root=storage)


@pytest.mark.parametrize(
    ("regime", "stage", "reason"),
    [("parameter_ood", "solver", "solver_error"), ("test", "inputs", "twin_inputs_refused")],
    ids=["twin-with-another-failure", "natural-case-under-the-reason-of-a-twin"],
)
def test_a_finished_case_without_inputs_is_refused_unless_it_is_a_refused_twin(
    generation_config_factory: Any, tmp_path: Path, regime: str, stage: str, reason: str
) -> None:
    """A decision alone does not excuse a case that its input manifest lacks: it must be a twin, and decided exactly as refused."""
    config_path, _template = generation_config_factory(
        simulation_profile="steady_flow", designs={"train": 1, "validation": 1, "test": 1, "parameter_ood": 1}
    )
    campaign, storage = generation.cases.config.load_campaign_config(config_path), tmp_path / "storage"
    lifecycle.create_campaign(campaign, storage_root=storage)
    published = {config.sampling_regime: (config, inputs.generate_input_cases(config, 1, storage_root=storage)) for config in campaign.batches}
    config, batch = published[regime]
    lifecycle.decide_candidate(
        "steady_flow",
        campaign.source_name,
        "lentil",
        config.case_id(config.case_indices[0]),
        outcome="failed",
        stage=stage,
        failure_class="validation",
        reason_code=reason,
        detail="Synthetic failure",
        case_input_id="input",
        simulation_case_id="simulation",
        case_hdf5_relative=None,
        case_hdf5_sha256=None,
        evidence={},
        storage_root=storage,
    )
    manifest_path = batch.metadata_directory / "input_generation_manifest.json"
    manifest_path.write_text(json.dumps({**json.loads(manifest_path.read_text()), "case_indices": [], "cases": []}))

    with pytest.raises(FileNotFoundError, match="missing configured cases"):
        inputs.admit_configured_input_references(config, storage_root=storage)


@pytest.mark.parametrize(("left", "earlier"), [("moves", 0), ("moves", 1), ("cleanup", 1), ("no staged manifest", 0)])
def test_a_killed_input_publication_is_finished_under_a_new_commit_and_keeps_the_original_one(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left: str, earlier: int
) -> None:
    """Only the staged manifest ends a publication: a batch that grows already has an earlier one.

    Until then the next generation moves the remaining cases; after it, or without a staged manifest, only the cleanup is left.
    """
    storage = tmp_path / "storage"
    config = lentil_generation_config(generation_config_factory, "steady_flow", storage_root=storage)
    count = len(config.case_indices)
    if earlier:
        inputs.generate_input_cases(config, earlier, storage_root=storage)
    with monkeypatch.context() as killed:
        if left == "moves":
            crash_at(killed, Path, "replace", after=True, when=lambda _staged, target: target.name == "inputs")
        else:
            crash_at(killed, shutil, "rmtree", after=False)
        with pytest.raises(Crash):
            inputs.generate_input_cases(config, count, storage_root=storage)
    transaction = common.paths.resolve_generation_input_transaction_directory(
        config.batch_storage_name, inputs.configured_input_generation_id(config), storage_root=storage
    )
    if left == "no staged manifest":
        shutil.rmtree(transaction / "meta")
    monkeypatch.setenv("GENERATION_GIT_COMMIT", _OTHER_GIT_COMMIT)

    recovered = inputs.generate_input_cases(config, count, storage_root=storage)

    assert not transaction.exists()
    assert (recovered.generated_case_count, recovered.reused_case_count) == (0, count)
    assert _batch_commit(recovered) == _FAKE_GIT_COMMIT
    references = inputs.admit_configured_input_references(config, storage_root=storage, validation_depth="full")
    assert set(references) == set(config.case_indices)
    _assert_only_stored_inputs(references.values())


def test_canonical_cases_without_a_manifest_block_a_publication_and_stay(generation_config_factory: Any, tmp_path: Path) -> None:
    """Published inputs that lost their manifest are named and never overwritten."""
    storage = tmp_path / "storage"
    config = lentil_generation_config(generation_config_factory, "steady_flow", storage_root=storage, natural_count=1)
    batch = inputs.generate_input_cases(config, 1, storage_root=storage)
    (batch.metadata_directory / "input_generation_manifest.json").unlink()
    case_directory = common.paths.resolve_generation_case_inputs_directory(batch.raw_directory / config.case_id(1))
    before = {path.name: path.read_bytes() for path in case_directory.iterdir()}

    with pytest.raises(FileExistsError, match="Unmanifested canonical input cases block publication") as refused:
        inputs.generate_input_cases(config, 1, storage_root=storage)
    assert str(case_directory) in str(refused.value)
    assert {path.name: path.read_bytes() for path in case_directory.iterdir()} == before


def test_a_campaign_admits_exactly_the_inputs_its_run_record_names(generation_config_factory: Any, tmp_path: Path) -> None:
    """The recorded generation and commit, not the current commit, select the inputs; another commit or case membership is refused."""
    storage = tmp_path / "storage"
    config = lentil_generation_config(generation_config_factory, "steady_flow", storage_root=storage, natural_count=2)
    campaign = generation.cases.config.load_campaign_config(config.source_path)
    record = {
        "batch_name": config.batch_name,
        "input_generation_id": inputs.generate_input_cases(config, 2, storage_root=storage).input_generation_id,
        "input_source_git_commit": _FAKE_GIT_COMMIT,
        "input_case_indices": [1, 2],
    }

    def admit(**changed: Any) -> dict[str, dict[int, Any]]:
        sources = generation.campaign._persisted_input_sources({"batches": [{**record, **changed}]})
        return generation.campaign._campaign_input_references(campaign, git_commit=_OTHER_GIT_COMMIT, storage_root=storage, input_sources=sources)

    assert sorted(admit()[config.batch_name]) == [1, 2]
    with pytest.raises(RuntimeError, match="are not the selected"):
        admit(input_source_git_commit=_OTHER_GIT_COMMIT)
    with pytest.raises(RuntimeError, match="case membership disagrees"):
        admit(input_case_indices=[2, 1])


def test_the_input_command_plans_its_selection_without_writes_and_reports_a_refusal(
    generation_config_factory: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run counts the cases of every batch or of one design, names the copyable launcher command, and writes nothing."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", designs={"train": 1, "validation": 1, "test": 2})
    storage = tmp_path / "storage"
    arguments = ["generate-input-cases", str(config_path), "--dry-run", "--git-commit", _FAKE_GIT_COMMIT, "--storage-root", str(storage)]

    results = []
    for selection in ([], ["--only-regime", "test", "--case-count", "1"]):
        assert cli_generation.main([*arguments, *selection]) == 0
        results.append(json.loads(capsys.readouterr().out))
    assert [(result["selected_batch_count"], result["requested_case_count"]) for result in results] == [(3, 4), (1, 1)]
    one = results[1]
    assert (one["dry_run"], one["input_only"], one["input_generation_id"]) == (True, True, None)
    assert (one["would_generate_case_count"], one["generated_case_count"]) == (1, 0)
    assert one["estimated_storage_bytes"] > 0
    campaign = config_path.relative_to(common.paths.get_project_root()).as_posix()
    assert one["equivalent_cli_command"] == f"./scripts/generation inputs {campaign} --only-regime test --case-count 1 --dry-run"

    assert cli_generation.main([*arguments, "--case-start", "2"]) == 2
    error = json.loads(capsys.readouterr().err)
    assert (error["status"], error["command"], error["error_type"]) == ("error", "generate-input-cases", "ValueError")
    assert error["message"] == "case_start requires case_count."
    assert not storage.exists()


def test_sobol_design_points_keep_their_recorded_values_and_prefixes() -> None:
    """Pin ``qmc.Sobol(d=3, scramble=True, rng=17)``, whose change would silently change every case; a longer request keeps every point."""
    reference = [
        [0.0012595346197485924, 0.05887088272720575, 0.7843553442507982],
        [0.5836238339543343, 0.6985737215727568, 0.4059986397624016],
    ]
    points = generation.cases.sampling.design_points
    assert points(seed=17, dimensions=3, count=2).tolist() == reference
    assert points(seed=17, dimensions=3, count=6)[:2].tolist() == reference
    assert points(seed=18, dimensions=3, count=2).tolist() != reference
