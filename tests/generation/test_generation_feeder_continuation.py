"""Protect the branches of one campaign feed.

Responsibilities:
  - Check that prepared replacement inputs are admitted without generating them again and invalid ones stop the feed
  - Check that a batch without its input manifest needs compute, while a broken manifest fails closed
  - Plan no replacement for a stopped batch, seal a completed pool, and refuse to continue with another Source implementation
  - Check that a recorded integer cap stays and a recorded null cap follows the current plan rates, only under a plan rate
  - Check the one-line resume summary

Design principles:
  - The persisted evidence owners are isolated around the actual feeder branching
  - Input without its manifest, which is published last, is distinct from corrupt or conflicting evidence

This module does NOT:
  - Execute Slurm, scientific simulation, or production source publication
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src import common
from src.generation import generation_campaign as service
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cases import generation_cases_input as inputs
from src.generation.cases import generation_cases_selection as selection
from src.generation.cli import cli_generation
from src.generation.contracts import generation_contracts_source as source_service
from src.generation.publication import generation_publication_catalog as catalog

_RUN = "source~steady_flow~lentil-1__ref-range__sobol-seed-9910"


@pytest.fixture
def feeder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Isolate persisted evidence owners around the actual feeder branching; a campaign without node jobs has no scheduler work."""
    original = SimpleNamespace(
        batch_id="primary", batch_name="primary", material_family="lentil", sampling_regime="test", case_indices=(1,), scientific_values={}
    )
    replacement = SimpleNamespace(
        batch_id="replacement", batch_name="replacement", material_family="lentil", case_indices=(2,), scientific_values={"replacement_design": {}}
    )
    campaign = SimpleNamespace(
        batches=(original,),
        selected_targets={"lentil": 1},
        profile=SimpleNamespace(id="steady_flow"),
        campaign_name="fixture",
        source_name="fixture__" + "a" * 16,
        producer_identity={"source_implementation_sha256": source_service.GENERATION_SOURCE_PROJECTION.sha256()},
        point_list=None,
    )
    manifest = {
        "campaign_run_id": _RUN,
        "state": "active",
        "git_commit": "a" * 40,
        "slurm_job_ids": [],
        "node_jobs": [],
        "node_job_intent": None,
        "submissions": [],
    }
    reservation = {"batch_id": "primary", "material_family": "lentil", "case_id": "case_0001", "origin": "primary"}
    state = SimpleNamespace(
        campaign=campaign,
        manifest=manifest,
        replacement=replacement,
        records=[{"reservation": reservation, "decision": None, "attempts": []}],
        admissions=[],
        generations=[],
        materializations=[],
        fills=[],
        seals=[],
        states=[],
        policy=[{"batch_id": "primary", "stopped": False, "amendments": []}],
    )
    run_directory = common.paths.resolve_generation_campaign_directory("steady_flow", _RUN.split("~")[2], storage_root=tmp_path)
    monkeypatch.setattr(service.campaign_evidence, "campaign_run_directory", lambda *_a, **_k: run_directory)
    monkeypatch.setattr(service.campaign_evidence, "load_campaign_run", lambda *_a, **_k: manifest)
    monkeypatch.setattr(service.campaign_evidence, "campaign_from_manifest", lambda _m: campaign)
    monkeypatch.setattr(lifecycle, "candidate_records", lambda *_a, **_k: state.records)
    monkeypatch.setattr(lifecycle, "replacement_policy", lambda *_a, **_k: state.policy)
    monkeypatch.setattr(lifecycle, "campaign_from_frozen_run", lambda _m: campaign)
    monkeypatch.setattr(service, "_execution_binding", lambda _m: {"submission_config": {"max_admission_cases": 4}})
    monkeypatch.setattr(service.cluster_service, "campaign_tasks", lambda _c: ())
    view = {"batch_id": "primary", "case_id": "case_0001", "state": "active"}
    monkeypatch.setattr(service, "_reconciled", lambda *_a, **_k: ([view], 0, 1))

    def fill(_m: Any, _c: Any, _v: Any, **kwargs: Any) -> dict[str, Any]:
        state.fills.append(kwargs)
        return manifest

    def set_state(_m: Any, value: str, **_kwargs: Any) -> dict[str, Any]:
        state.states.append(value)
        return {**manifest, "state": value}

    monkeypatch.setattr(service, "_fill_submission_capacity", fill)
    monkeypatch.setattr(service, "_set_campaign_state", set_state)
    monkeypatch.setattr(lifecycle, "seal_selected_pool", lambda *_a, **_k: state.seals.append(True))
    monkeypatch.setattr(lifecycle, "materialize_replacement_batch", lambda *a, **_k: state.materializations.append(a))
    monkeypatch.setattr(catalog, "campaign_cases_csv", lambda *_a, **_k: "material,case_id\n")  # no campaign tree behind the stubs
    monkeypatch.setattr(inputs, "generate_input_cases", lambda *a, **_k: state.generations.append(a))
    monkeypatch.setattr(inputs, "admit_configured_input_references", lambda *a, **k: state.admissions.append((a, k)) or {2: object()})
    return state


def test_prepared_replacement_inputs_continue_without_full_validation(feeder: SimpleNamespace) -> None:
    """A prepared replacement source is evidence-admitted before ordinary feeding and not generated again."""
    feeder.campaign.batches += (feeder.replacement,)
    assert service.resume_campaign(_RUN, storage_root=Path("unused")) is feeder.manifest
    ((_arguments, options),) = feeder.admissions
    assert (options["validation_depth"], options["git_commit"]) == ("evidence", feeder.manifest["git_commit"])
    assert not feeder.generations
    assert [fill["running_jobs"] for fill in feeder.fills] == [1]


def test_invalid_replacement_inputs_stop_the_feed(feeder: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Published evidence that is corrupt or conflicts is no missing input: no feed generates over it."""
    feeder.campaign.batches += (feeder.replacement,)

    def admit(*_a: Any, **_k: Any) -> None:
        message = "corrupt evidence"
        raise FileExistsError(message)

    monkeypatch.setattr(inputs, "admit_configured_input_references", admit)
    with pytest.raises(FileExistsError, match="corrupt evidence"):
        service.resume_campaign(_RUN)
    assert (feeder.generations, feeder.fills) == ([], [])


def test_a_stopped_batch_plans_no_replacement_and_ends_blocked(feeder: SimpleNamespace) -> None:
    """A batch below its minimum success rate gets no replacement for its failed slot; with all cases decided the campaign blocks."""
    feeder.records[0]["decision"] = {"outcome": "failed"}
    feeder.policy = [{"batch_id": "primary", "stopped": True, "amendments": []}]
    service.resume_campaign(_RUN)
    assert "blocked" in feeder.states
    assert (feeder.materializations, feeder.generations) == ([], [])


def test_a_derived_admission_cap_follows_current_rates_and_requires_a_plan_rate_for_every_original_batch() -> None:
    """A recorded integer is the cap; a recorded null is the plan default over the current rates, refused without a plan rate."""
    batches = (SimpleNamespace(batch_id="primary", case_indices=(1, 2)),)
    campaign: Any = SimpleNamespace(batches=batches, authored_value={"minimum_success_rate": 0.8})
    policy = [{"batch_id": "primary", "minimum_success_rate": 0.6}]
    assert service._admission_cap({"max_admission_cases": 4}, campaign, policy) == 4
    assert service._admission_cap({"max_admission_cases": None}, campaign, policy) == 2 + selection.maximum_tolerated_failures(2, 0.6)
    campaign.authored_value = {}
    with pytest.raises(RuntimeError, match="requires a plan with a minimum success rate"):
        service._admission_cap({"max_admission_cases": None}, campaign, policy)


def test_completed_canonical_pool_is_sealed_with_its_cases_view(feeder: SimpleNamespace) -> None:
    """Settled successful cases only require small immutable pool JSON publication and the derived cases view."""
    feeder.records[0]["decision"] = {"outcome": "successful"}
    assert service.resume_campaign(_RUN)["state"] == "complete"
    assert feeder.seals == [True]
    campaign = common.paths.resolve_generation_campaign_directory("steady_flow", feeder.campaign.source_name)
    assert (campaign / "cases.csv").read_text(encoding="utf-8") == "material,case_id\n"
    assert (feeder.generations, feeder.fills) == ([], [])


def test_changed_source_projection_refuses_continuation_before_replacement_inputs_or_reconciliation(
    feeder: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frozen campaign recorded under another Source implementation is not continued with the running code."""
    feeder.campaign.batches += (feeder.replacement,)
    recorded = feeder.campaign.producer_identity["source_implementation_sha256"]
    monkeypatch.setattr(type(source_service.GENERATION_SOURCE_PROJECTION), "sha256", lambda _self, _root=None: "0" * 64)
    with pytest.raises(ValueError, match=r"generation_source implementation changed \(recorded " + recorded[:12]):
        service.resume_campaign(_RUN)
    assert [feeder.admissions, feeder.generations, feeder.fills, feeder.states, feeder.seals] == [[], [], [], [], []]


@pytest.mark.parametrize(("manifest", "expected"), [(None, FileNotFoundError), ("{", FileExistsError)], ids=["uncommitted", "corrupt"])
def test_configured_input_owner_distinguishes_uncommitted_inputs_from_broken_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: str | None, expected: type[Exception]
) -> None:
    """Beside the shared case folder and its own configuration a batch without a manifest needs compute; a broken manifest fails closed."""
    config: Any = SimpleNamespace(batch_name="batch", batch_storage_name="source~steady_flow~lentil-1~lentil~test", case_indices=(1,))
    metadata = common.paths.resolve_generation_batch_metadata_directory(config.batch_storage_name, storage_root=tmp_path)
    metadata.mkdir(parents=True)
    (metadata / "resolved_generation_config.json").write_text("{}")
    if manifest is not None:
        (metadata / "input_generation_manifest.json").write_text(manifest)
    monkeypatch.setattr(inputs, "configured_input_generation_id", lambda _config: "input-" + "a" * 24)
    with pytest.raises(expected):
        inputs.admit_configured_input_references(config, storage_root=tmp_path)


def test_cli_resume_prints_one_summary_line_with_the_fields_the_controller_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resume prints the state, the submission counts and only the reclassifications of its own feed."""
    case = {"batch_id": "primary", "batch_name": "primary", "case_id": "case_0002", "case_index": 2}
    manifest = {
        "campaign_run_id": _RUN,
        "state": "active",
        "node_jobs": [{"job_id": "1"}],
        "submissions": [
            {"status": "not_started", "case": {**case, "case_id": "case_0001"}, "error": "reclassified by an earlier resume"},
            {"status": "not_started", "case": case, "error": "the node job ended before the ticket was published"},
        ],
    }

    def resume(*_a: Any, reclassified: list[Any], **_k: Any) -> dict[str, Any]:
        reclassified.append(manifest["submissions"][1])
        return manifest

    monkeypatch.setattr(cli_generation.campaign_runtime, "resume_campaign", resume)
    assert cli_generation.main(["resume-campaign", _RUN, "--storage-root", str(tmp_path)]) == 0
    (line,) = capsys.readouterr().out.splitlines()
    summary = json.loads(line)
    assert (summary["campaign_run_id"], summary["state"], summary["submissions"]) == (_RUN, "active", {"not_started": 2})
    assert [tuple(entry.split(": ", 1)) for entry in summary["reclassified"]] == [("case_0002", manifest["submissions"][1]["error"])]
    assert datetime.fromisoformat(summary["at"]).utcoffset() is not None
    assert summary["record"].endswith("_record/execution/run.json")
    assert "node_jobs" not in summary
