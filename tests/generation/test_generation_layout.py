"""Generation storage layout: campaign, execution, state, and case locators.

Responsibilities:
  - Check the central path resolvers that every Generation writer and reader shares
  - Check execution records keyed by material and regime and the uniqueness of those keys
  - Check the single stage state: lock and staging names carry task, campaign, material and regime
  - Check atomic per-case reservation, fail-closed allocation, and side-by-side attempt records

Design principles:
  - Locators are pure functions of the campaign tree, never of what already exists
  - Duplicate execution keys, case-ID gaps, and incomplete case directories fail closed

This module does NOT:
  - Execute COMSOL or submit Slurm jobs
  - Check record contents that other test modules own
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

import pytest

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.publication import generation_publication_attempt as attempt_service
from src.generation.runtime import generation_runtime_batch as runtime_service

if TYPE_CHECKING:
    from pathlib import Path

_CAMPAIGN = "lentil-3+chickpea-3__ref-range__lhs-seed-9220"
_BATCH = f"source~transient_drying~{_CAMPAIGN}~lentil~natural"


def test_execution_key_names_a_batch_by_material_and_regime() -> None:
    """Hash-free keys identify each batch, including replacement batches of one regime; a campaign cannot freeze two batches of one key."""
    assert common.paths.generation_execution_key(_BATCH) == "lentil-natural"
    replacement = _BATCH.replace("~natural", "~natural_replacement_0001")
    assert common.paths.generation_execution_key(replacement) == "lentil-natural_replacement_0001"
    with pytest.raises(ValueError, match="not a campaign locator"):
        common.paths.generation_execution_key("transient_drying__lentil__natural")
    lifecycle._require_unique_execution_keys([{"batch_storage_name": _BATCH}, {"batch_storage_name": _BATCH.replace("~lentil~", "~chickpea~")}])
    with pytest.raises(ValueError, match="unique material-regime execution keys"):
        lifecycle._require_unique_execution_keys([{"batch_storage_name": _BATCH}, {"batch_storage_name": _BATCH}])


def test_records_live_in_the_campaign_and_locks_and_staging_in_one_stage_state(tmp_path: Path) -> None:
    """Records resolve below _record/, cases below materials/, and every lock and staging folder below 01_generation/.state."""
    paths = common.paths
    campaign = paths.resolve_generation_campaign_directory("transient_drying", _CAMPAIGN, storage_root=tmp_path)
    assert campaign == tmp_path / "01_generation/transient_drying" / _CAMPAIGN
    execution = paths.resolve_generation_execution_directory(campaign)
    transaction = paths.resolve_generation_input_transaction_directory(_BATCH, "input-abc", storage_root=tmp_path)
    in_campaign = {
        paths.resolve_generation_campaign_plan_path(campaign): "_record/campaign_plan.json",
        paths.resolve_generation_selected_pool_path(campaign): "_record/selected_pool.json",
        paths.resolve_generation_campaign_logs_directory(campaign): "_record/logs",
        paths.resolve_generation_cases_directory(_BATCH, storage_root=tmp_path): "materials/lentil",
        paths.resolve_generation_batch_metadata_directory(_BATCH, storage_root=tmp_path): "materials/lentil/_record/natural",
        paths.resolve_generation_run_manifest_path(execution): "_record/execution/run.json",
        paths.resolve_generation_epochs_directory(execution): "_record/execution/epochs",
        paths.resolve_generation_slurm_directory(execution): "_record/execution/slurm",
        paths.resolve_generation_license_case_directory(
            execution, "lentil-natural", "case_0001"
        ): "_record/execution/license/lentil-natural/case_0001",
    }
    assert {path.relative_to(campaign).as_posix() for path in in_campaign} == set(in_campaign.values())
    assert all(path == campaign / relative for path, relative in in_campaign.items())
    stem = f"transient_drying~{_CAMPAIGN}"
    in_state = {
        paths.resolve_generation_controller_lock_path(campaign): f"locks/{stem}~controller.lock",
        paths.resolve_generation_submission_lock_path(campaign): f"locks/{stem}~submission.lock",
        paths.resolve_generation_input_lock_path(_BATCH, storage_root=tmp_path): f"locks/{stem}~lentil~natural~inputs.lock",
        paths.resolve_generation_case_lock_path(_BATCH, "case_0001", storage_root=tmp_path): f"locks/{stem}~lentil~natural~case_0001.lock",
        paths.resolve_generation_reservation_staging_directory(campaign, "lentil"): f"staging/{stem}/lentil/reservation-staging",
        paths.resolve_generation_case_publications_directory(_BATCH, storage_root=tmp_path): f"staging/{stem}/lentil/natural/publications",
        transaction: f"staging/{stem}/lentil/natural/input-transactions/input-abc",
    }
    assert all(path == tmp_path / "01_generation/.state" / relative for path, relative in in_state.items())
    metadata = transaction / "meta" / _BATCH / "input_generations" / "input-abc"
    published = paths.resolve_generation_batch_metadata_directory(_BATCH, storage_root=tmp_path)
    for directory in (metadata, published):
        assert paths.resolve_generation_input_metadata_storage_root(directory, _BATCH, "input-abc") == tmp_path
    assert paths.get_source_snapshots_root(storage_root=tmp_path) == tmp_path / "source_snapshots"
    assert paths.get_source_trees_root(runtime_root=tmp_path) == tmp_path / "sources"


def test_lock_names_are_injective_and_stay_within_one_path_component(tmp_path: Path) -> None:
    """A part holding the separator, a non-canonical campaign path, or an overlong lock name fails instead of aliasing another lock."""
    for unsafe in (tmp_path / "01_generation/transient_drying/a~b", tmp_path / "elsewhere/transient_drying/campaign"):
        with pytest.raises(ValueError, match=r"canonical Generation campaign directory|must not contain"):
            common.paths.resolve_generation_controller_lock_path(unsafe)
    long_batch = "source~transient_drying~" + "c" * 211 + "~lentil~natural"  # a valid 250-byte batch name whose case lock needs 258 bytes
    with pytest.raises(ValueError, match="255 UTF-8 bytes"):
        common.paths.resolve_generation_case_lock_path(long_batch, "case_0001", storage_root=tmp_path)
    with pytest.raises(ValueError, match=r"case_id must match case_NNNN"):  # "inputs" would name the batch's input lock
        common.paths.resolve_generation_case_lock_path(_BATCH, "inputs", storage_root=tmp_path)


def _reserve(campaign: Any, storage: Any, position: int, *, design_key: str | None = None) -> dict[str, Any]:
    """Reserve one primary candidate with a minimal frozen sample."""
    return lifecycle.reserve_candidate(
        campaign.profile.id,
        campaign.source_name,
        "lentil",
        origin="primary",
        design_key=design_key or f"natural:{position}",
        candidate_position=position,
        target_slot=position,
        sample={"position": position},
        derived_seeds={"case_seed": position},
        storage_root=storage,
    )


def _campaign(generation_config_factory: Any, tmp_path: Any, *, count: int = 4) -> tuple[Any, Any, Any]:
    """Freeze one small steady-flow campaign and return it with its storage and directory."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=count)
    campaign = generation.cases.config.load_campaign_config(config_path)
    storage = tmp_path / "storage"
    root = lifecycle.create_campaign(campaign, storage_root=storage)
    return campaign, storage, root


def test_reservation_publishes_one_case_directory_with_its_only_reservation(generation_config_factory: Any, tmp_path: Any) -> None:
    """Allocation creates contiguous case directories; an unpublished staging leftover never becomes a case and never blocks it."""
    campaign, storage, root = _campaign(generation_config_factory, tmp_path)
    staging = common.paths.resolve_generation_reservation_staging_directory(root, "lentil")
    (staging / "case_0001").mkdir(parents=True)
    (staging / "case_0001/reservation.json").write_text("{}", encoding="utf-8")
    first, second = _reserve(campaign, storage, 1), _reserve(campaign, storage, 2)
    assert (first["case_id"], second["case_id"]) == ("case_0001", "case_0002")
    assert _reserve(campaign, storage, 1) == first
    for reservation in (first, second):
        path = root / "materials/lentil" / reservation["case_id"] / "_record/reservation.json"
        assert json.loads(path.read_text(encoding="utf-8")) == reservation
    assert not any(staging.iterdir())
    records = lifecycle.candidate_records("steady_flow", campaign.source_name, storage_root=storage)
    assert [row["reservation"]["case_id"] for row in records] == ["case_0001", "case_0002"]


def test_a_repeated_reservation_with_another_design_is_refused_by_case_and_by_what_differs(generation_config_factory: Any, tmp_path: Any) -> None:
    """Only inputs that differ alone can come from another CPU type, so this refusal ends without the advice to rerun there."""
    campaign, storage, _root = _campaign(generation_config_factory, tmp_path)
    _reserve(campaign, storage, 1)
    with pytest.raises(ValueError, match=r"lentil case_0001 .* candidate_position, target_slot, sample, derived_seeds\.$"):
        _reserve(campaign, storage, 2, design_key="natural:1")


@pytest.mark.parametrize(
    ("damage", "message"),
    [("gap", "malformed or missing append-only candidate IDs"), ("incomplete", "no published reservation")],
)
def test_reservation_allocation_fails_closed_on_damaged_case_namespaces(
    generation_config_factory: Any, tmp_path: Any, damage: str, message: str
) -> None:
    """A gap in the case IDs and a case directory without its reservation are never repaired."""
    campaign, storage, root = _campaign(generation_config_factory, tmp_path)
    _reserve(campaign, storage, 1)
    _reserve(campaign, storage, 2)
    cases = root / "materials/lentil"
    if damage == "gap":
        shutil.rmtree(cases / "case_0001")
    else:
        (cases / "case_0003").mkdir()
    with pytest.raises(ValueError, match=message):
        _reserve(campaign, storage, 3)
    assert not (cases / "case_0003/_record/reservation.json").exists()


def test_classified_attempts_and_failure_bundles_live_side_by_side(
    generation_config_factory: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both attempt families share attempts/ without sharing counters or names."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=1)
    campaign = generation.cases.config.load_campaign_config(config_path)
    storage = tmp_path / "storage"
    monkeypatch.setenv("GENERATION_GIT_COMMIT", "a" * 40)
    generation.cases.input_generation.prepare_campaign_inputs(campaign, git_commit="a" * 40, storage_root=storage)
    batch = campaign.batches[0]
    monkeypatch.setenv("GENERATION_CAMPAIGN_RUN_ID", generation.campaign.campaign_run_id(campaign, git_commit="a" * 40))
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURM_STEP_ID", "0")
    monkeypatch.setenv("GENERATION_SUBMISSION_INDEX", "1")
    monkeypatch.setenv("GENERATION_DISPATCH_KEY", "4242-1")
    for reason in ("first synthetic rejection", "second synthetic rejection"):
        runtime_service.record_case_failure(
            batch,
            1,
            RuntimeError(reason),
            worker_slot=0,
            scheduler_kind="slurm",
            allocated_node="node01",
            work_directory=None,
            storage_root=storage,
            failure_stage="input",
        )

    def classify(reason_code: str) -> None:
        lifecycle.record_candidate_attempt(
            campaign.profile.id,
            campaign.source_name,
            "lentil",
            "case_0001",
            attempt_index=1,
            stage="solver",
            failure_class="solver",
            retryable=False,
            detail="classified",
            reason_code=reason_code,
            evidence={},
            storage_root=storage,
        )

    with pytest.raises(ValueError, match="typed solver reason"):  # a solver attempt names the runtime's reason, not an exception class
        classify("CaseExecutionError")
    classify("solver_error")
    attempts = common.paths.resolve_generation_attempts_directory(batch.batch_storage_name, "case_0001", storage_root=storage)
    material = common.paths.resolve_generation_material_directory("steady_flow", campaign.source_name, "lentil", storage_root=storage)
    assert attempts == material / "case_0001/_record/attempts"
    assert sorted(entry.name for entry in attempts.iterdir()) == ["attempt_0001.json", "run_0001", "run_0002"]
    assert common.paths.locate_generation_attempt_case_directory(attempts / "run_0002") == material / "case_0001"
    latest = attempt_service.latest_case_attempt(batch, 1, storage_root=storage)
    assert latest is not None
    assert (latest.directory, latest.payload["attempt_index"]) == (attempts / "run_0002", 2)
    records = lifecycle.candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage)
    assert [len(row["attempts"]) for row in records] == [1]


def test_case_locators_invert_to_their_parts_and_reject_foreign_paths(tmp_path: Any) -> None:
    """Case directories and result locators round-trip through the central inversions."""
    parts = ("transient_drying", "lentil-3__ref-range__lhs-seed-1", "lentil", "case_0002")
    case = common.paths.resolve_generation_campaign_case_directory(*parts, storage_root=tmp_path)
    location = common.paths.locate_generation_case_directory(case)
    assert (location.storage_root, location.task, location.campaign_name, location.material, location.case_id) == (tmp_path, *parts)
    relative = (common.paths.resolve_generation_case_result_directory(case) / "case.h5").relative_to(tmp_path).as_posix()
    assert relative == "01_generation/transient_drying/lentil-3__ref-range__lhs-seed-1/materials/lentil/case_0002/result/case.h5"
    parsed = common.paths.locate_generation_case_result_file(relative, "case.h5")
    assert (parsed.task, parsed.material, parsed.case_id) == ("transient_drying", "lentil", "case_0002")
    for unsafe in ("../x/case.h5", "01_generation/transient_drying/c/lentil/case_0002/result/case.h5"):
        with pytest.raises(ValueError, match="canonical Generation case result file"):
            common.paths.locate_generation_case_result_file(unsafe, "case.h5")
    with pytest.raises(ValueError, match="canonical Generation case directory"):
        common.paths.locate_generation_case_directory(tmp_path / "elsewhere/case_0001")
