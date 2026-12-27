"""Verify the artifact build flow both tasks share: staging, timing, admission and publication.

Responsibilities:
  - Check that a timing failure publishes nothing and keeps the deterministic stage
  - Check that a complete stage is reused without generation and admitted before publication
  - Check that a complete target or stage of other analysis code is refused before any change, and rebuilt on request
  - Check that one role validator refuses a corrupted steady payload on write, cache hit and read
  - Check that a target is neither generated nor rebuilt beside a published held-out role of other analysis code
  - Check that a rebuild publishes no role before every stage is valid
  - Check that a read refuses one run of two producers, and that a build completes a publication interrupted between its
    two renames
  - Check that the producer check and the publication of a target hold the run-wide artifact lock
  - Check that a condition-C request refuses a target or stage without its airflow run, and a steady run
  - Check that preparation only reads: published roles are evidence, and a missing held-out role is refused with the
    artifact command that releases exactly that role

Design principles:
  - Task writers are explicit fakes; the shared flow, stage handling and role validator run unchanged
  - The running analysis projection is a stub with a fixed digest, so recorded and running code differ explicitly

This module does NOT:
  - Run inference, COMSOL or real Dataset packages
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
import pytest
import torch

from src import common, experiments
from src.analysis.artifacts import analysis_artifact_contracts as contracts
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.artifacts import analysis_artifact_service as service
from src.analysis.evaluation import evaluation_artifact_loader as loader
from src.analysis.presentation import analysis_presentation_tables as tables

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

_CASE_ID = "lentil__case_0001__000000000001"
_ID_ROLE = artifact_plan.ArtifactRolePlan(
    split="eval",
    dataset_role="id",
    dataset_name="dataset",
    source_dataset_ids=("dataset",),
    source_identities=({"case_ids": [_CASE_ID]},),
    case_ids_by_source=((_CASE_ID,),),
    membership_digests=("m" * 64,),
)
_RUNNING_ANALYSIS = "c" * 64
_OTHER_ANALYSIS = "0" * 64


def _write_artifact(
    root: Path,
    _reporter: Any = None,
    *,
    analysis_sha256: str = _RUNNING_ANALYSIS,
    airflow_run: dict[str, Any] | None = None,
) -> None:
    """Write one tiny artifact whose completion marker binds its producer and payload digests, and any condition-C airflow run it records."""
    (root / "npz").mkdir(parents=True)
    (root / "artifacts.parquet").write_bytes(b"table")
    (root / "npz" / "case.npz").write_bytes(b"payload")
    marker: dict[str, Any] = {"producer": {"analysis_sha256": analysis_sha256}, "outputs": contracts.artifact_output_manifest(root)}
    if airflow_run is not None:
        marker["evaluation"] = {"pipeline_analysis": {"airflow_run": airflow_run}}
    contracts.artifact_provenance_path(root).write_text(json.dumps(marker), encoding="utf-8")


def _tree_bytes(root: Path) -> dict[str, bytes]:
    """Return every file below ``root`` with its bytes, to prove that a refusal changed nothing."""
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _corrupted_artifact(root: Path, _reporter: Any = None) -> None:
    """Write the tiny artifact, then change its table behind its marker (case payloads are verified when a case opens)."""
    _write_artifact(root)
    (root / "artifacts.parquet").write_bytes(b"corrupted")


def _fake_plan(monkeypatch: pytest.MonkeyPatch, task: str, *roles: artifact_plan.ArtifactRolePlan) -> None:
    """Plan every admitted run with exactly ``roles``, the ID role first."""

    def plan(_completed: Any, *, run_dir: Path, **_kwargs: Any) -> artifact_plan.ArtifactPlan:
        return artifact_plan.ArtifactPlan(
            run_dir=run_dir, run_name="run", task=task, id_role=roles[0], ood_roles={role.split: role for role in roles[1:]}
        )

    monkeypatch.setattr(service.artifact_plan, "artifact_plan_from_completed", plan)


def _fake_task(
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    generate: Callable[[Path, Any], None],
) -> None:
    """Replace run admission, the task writer and the running analysis digest; the shared flow stays real."""
    monkeypatch.setitem(contracts.ANALYSIS_PROJECTIONS, task, SimpleNamespace(name=f"analysis_{task}", sha256=lambda: _RUNNING_ANALYSIS))
    completed = {"config": {"task": task}, "summary": {}, "scientific_run_name": "run"}
    monkeypatch.setattr(service.experiments.run, "validate_completed_run", lambda _run_dir: completed)
    monkeypatch.setattr(service.experiments.run, "validate_evaluable_run", lambda _run_dir: completed)
    monkeypatch.setattr(experiments.config.loader, "validate_resolved_task_contract", lambda _config: SimpleNamespace(id=task))
    _fake_plan(monkeypatch, task, _ID_ROLE)
    build = service._TargetBuild(case_ids=(_CASE_ID,), generate=generate)
    monkeypatch.setattr(service, "_transient_target_build" if task == "transient_drying" else "_steady_target_build", lambda **_kwargs: build)


def _admitted(provenance: Any, **fields: Any) -> SimpleNamespace:
    """Return a loaded role whose empty table records only ``provenance`` and that holds no sequence index to close."""
    table = tables.AnalysisTable(pd.DataFrame(), SimpleNamespace(artifact_provenance=provenance))
    return SimpleNamespace(table=table, close=lambda: None, **fields)


def _recording_admission(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Admit every root with its recorded provenance, as the role validator does, and record the order in which the flow asked."""
    admitted: list[Path] = []

    def admit(_run_dir: Path, _completed: Any, *, root: Path, **_kwargs: Any) -> Any:
        admitted.append(root)
        return _admitted(json.loads(contracts.artifact_provenance_path(root).read_text(encoding="utf-8")))

    monkeypatch.setattr(loader, "admit_role_artifact", admit)
    monkeypatch.setattr(service, "_report_admitted_target", lambda _frame: None)
    return admitted


def _run(run_dir: Path, airflow: Any = None) -> Any:
    """Run the shared flow for the ID role, with condition C when ``airflow`` names a steady run."""
    return service.run_or_load_artifacts(
        run_dir=run_dir,
        dataset_name="dataset",
        split="eval",
        device_resolution=cast("Any", SimpleNamespace(device=torch.device("cpu"))),
        dataset_root=run_dir / "datasets",
        airflow=airflow,
    )


def test_timing_failure_publishes_nothing_and_keeps_the_stage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The writer adds the timing report to its stage before validation, so its failure leaves no published target."""
    run_dir = tmp_path.resolve() / "run"
    target = common.paths.resolve_id_analysis_dir(run_dir)

    def generate(stage: Path, reporter: Any) -> None:
        _write_artifact(stage, reporter)
        msg = "timing evidence is incomplete"
        raise ValueError(msg)

    _fake_task(monkeypatch, "steady_flow", generate)
    admitted = _recording_admission(monkeypatch)
    with pytest.raises(ValueError, match="timing evidence"):
        _run(run_dir)
    assert not target.exists()
    assert contracts.artifact_provenance_path(target.parent / ".id.stage").is_file()
    assert admitted == []


def test_complete_stage_is_reused_without_generation_and_admitted_before_publication(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A stage kept from a failed attempt is admitted and published without a new forward pass."""
    run_dir = tmp_path.resolve() / "run"
    target = common.paths.resolve_id_analysis_dir(run_dir)
    stage = target.parent / ".id.stage"
    _write_artifact(stage)
    _fake_task(monkeypatch, "transient_drying", lambda _stage, _reporter: pytest.fail("a complete stage was generated again"))
    admitted = _recording_admission(monkeypatch)

    _run(run_dir)

    assert admitted == [stage, target]
    assert not stage.exists()


def test_complete_target_of_the_running_analysis_code_is_reused_without_generation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A requested target already in place with the running analysis digest is admitted and returned unchanged."""
    run_dir = tmp_path.resolve() / "run"
    target = common.paths.resolve_id_analysis_dir(run_dir)
    _write_artifact(target)
    before = _tree_bytes(run_dir)
    _fake_task(monkeypatch, "steady_flow", lambda _stage, _reporter: pytest.fail("a fresh complete target was generated again"))
    admitted = _recording_admission(monkeypatch)

    frame = _run(run_dir)

    assert frame.metadata.artifact_provenance["producer"] == {"analysis_sha256": _RUNNING_ANALYSIS}
    assert admitted == [target]
    assert _tree_bytes(run_dir) == before


@pytest.mark.parametrize("location", ["target", "stage"])
def test_complete_target_or_stage_of_other_analysis_code_is_refused_before_any_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, location: str
) -> None:
    """Requested-result freshness: a recorded analysis digest that differs from the running code refuses reuse with the rebuild remedy."""
    run_dir = tmp_path.resolve() / "run"
    target = common.paths.resolve_id_analysis_dir(run_dir)
    _write_artifact(target if location == "target" else target.parent / ".id.stage", analysis_sha256=_OTHER_ANALYSIS)
    before = _tree_bytes(run_dir)
    _fake_task(monkeypatch, "steady_flow", lambda _stage, _reporter: pytest.fail("a stale complete result was regenerated without --rebuild"))
    admitted = _recording_admission(monkeypatch)

    with pytest.raises(ValueError, match=r"analysis_steady_flow implementation changed \(recorded 0{12}, current c{12}\);.*--rebuild"):
        _run(run_dir)

    assert _tree_bytes(run_dir) == before
    assert admitted == []


@pytest.mark.parametrize("location", ["target", "stage", "steady_run"])
def test_a_condition_c_request_refuses_results_without_its_airflow_run_and_steady_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    location: str,
) -> None:
    """A complete target or stage that records no or another airflow run is refused for a C request, as is a steady run, before any change."""
    run_dir = tmp_path.resolve() / "run"
    target = common.paths.resolve_id_analysis_dir(run_dir)
    _write_artifact(target.parent / ".id.stage" if location == "stage" else target)
    before = _tree_bytes(run_dir)
    task = "steady_flow" if location == "steady_run" else "transient_drying"
    _fake_task(monkeypatch, task, lambda _stage, _reporter: pytest.fail("a C request regenerated a result"))
    _recording_admission(monkeypatch)
    airflow = service.transient.AirflowRequest(run_dir=tmp_path / "steady", identity={"name": "steady-run"})

    refusal = "transient_drying artifacts only" if location == "steady_run" else "records the airflow run None, but this request names 'steady-run'"
    with pytest.raises((ValueError, service.ArtifactCacheError), match=refusal):
        _run(run_dir, airflow)

    assert _tree_bytes(run_dir) == before


def test_a_complete_c_stage_is_not_published_by_a_retry_without_its_airflow_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An unpublished stage is reused only for exactly its recorded airflow run: a retry without the option is refused and publishes nothing."""
    run_dir = tmp_path.resolve() / "run"
    target = common.paths.resolve_id_analysis_dir(run_dir)
    _write_artifact(target.parent / ".id.stage", airflow_run={"name": "steady-run"})
    before = _tree_bytes(run_dir)
    _fake_task(monkeypatch, "transient_drying", lambda _stage, _reporter: pytest.fail("a retry regenerated the complete stage"))
    admitted = _recording_admission(monkeypatch)

    with pytest.raises(service.ArtifactCacheError, match="records the airflow run 'steady-run', but this request names None"):
        _run(run_dir)

    assert not target.exists()
    assert _tree_bytes(run_dir) == before
    assert admitted == []


@pytest.mark.parametrize("path", ["write", "cache_hit", "read"])
def test_one_validator_refuses_a_corrupted_steady_payload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path: str) -> None:
    """Stage admission, cache hits and reads share the role validator, so each refuses a payload changed behind its marker."""
    run_dir = tmp_path.resolve() / "run"
    target = common.paths.resolve_id_analysis_dir(run_dir)
    _fake_task(monkeypatch, "steady_flow", _corrupted_artifact)
    if path != "write":
        _corrupted_artifact(target)
    if path == "read":

        @contextmanager
        def lease(_path: Path) -> Iterator[dict[str, Any]]:
            yield {"config": {"task": "steady_flow"}, "summary": {}, "scientific_run_name": "run"}

        monkeypatch.setattr(loader.experiments.run, "saved_artifact_run_lease", lease)
        with pytest.raises(loader.IncompatibleEvaluationArtifactsError, match="output manifest"):
            loader.load_run_artifacts(run_dir)
        return
    with pytest.raises(service.ArtifactCacheError, match=r"output manifest[\s\S]*--rebuild"):
        _run(run_dir)
    if path == "write":
        assert not target.exists()
        assert (target.parent / ".id.stage").is_dir()


_OTHER_ROLE = replace(_ID_ROLE, dataset_name="other", split="material_ood", dataset_role="material_ood")


def _two_role_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, task: str, generate: Callable[[Path, Any], None]) -> Path:
    """Fake one run with an ID and a material-OOD role and return its directory."""
    _fake_task(monkeypatch, task, generate)
    _fake_plan(monkeypatch, task, _ID_ROLE, _OTHER_ROLE)
    _recording_admission(monkeypatch)
    return tmp_path.resolve() / "run"


def _targets(run_dir: Path) -> tuple[Path, Path]:
    """Return the ID and material-OOD targets of the two-role run."""
    return (
        common.paths.resolve_id_analysis_dir(run_dir),
        _OTHER_ROLE.root(run_dir),
    )


def _producers(run_dir: Path) -> list[str]:
    """Return the recorded analysis producer of each published target of the two-role run."""
    markers = (contracts.artifact_provenance_path(target) for target in _targets(run_dir))
    return [json.loads(marker.read_text(encoding="utf-8"))["producer"]["analysis_sha256"] for marker in markers]


def _rebuild(run_dir: Path, roles: tuple[str, ...]) -> Mapping[str, object]:
    """Rebuild the named roles of the two-role run through the run-level rebuild."""
    return service._rebuild_run_roles(
        plan=service.artifact_plan.artifact_plan_from_completed({}, run_dir=run_dir),
        roles=cast("Any", roles),
        device_resolution=cast("Any", SimpleNamespace(device=torch.device("cpu"))),
        dataset_root=run_dir / "datasets",
    )


def test_a_missing_target_beside_a_role_of_other_analysis_code_is_refused_before_inference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Generating beside a published role of other analysis code would give the run two producers: refused before inference."""
    run_dir = _two_role_run(monkeypatch, tmp_path, "steady_flow", lambda _stage, _reporter: pytest.fail("generated beside a stale role"))
    _write_artifact(_targets(run_dir)[1], analysis_sha256=_OTHER_ANALYSIS)
    before = _tree_bytes(run_dir)

    with pytest.raises(ValueError, match=r"run/material_ood/other: analysis_steady_flow implementation changed"):
        _run(run_dir)

    assert _tree_bytes(run_dir) == before


def test_a_partial_rebuild_beside_a_stale_role_is_refused_before_inference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Rebuilding only ID while material OOD records other analysis code would leave two producers: refused before inference."""
    run_dir = _two_role_run(monkeypatch, tmp_path, "steady_flow", lambda _stage, _reporter: pytest.fail("a partial rebuild reached inference"))
    for target in _targets(run_dir):
        _write_artifact(target, analysis_sha256=_OTHER_ANALYSIS)
    before = _tree_bytes(run_dir)

    with pytest.raises(ValueError, match=r"run/material_ood/other: analysis_steady_flow implementation changed.*every other held-out role"):
        _rebuild(run_dir, ("id",))

    assert _tree_bytes(run_dir) == before


def test_a_rebuild_naming_every_stale_role_leaves_one_producer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every stale role named: both are regenerated, also over a stale stage, and the run records only the running analysis code."""
    generated: list[Path] = []

    def generate(stage: Path, reporter: Any) -> None:
        generated.append(stage)
        _write_artifact(stage, reporter)

    run_dir = _two_role_run(monkeypatch, tmp_path, "transient_drying", generate)
    stages = [contracts.artifact_stage_path(target) for target in _targets(run_dir)]
    for root in (*_targets(run_dir), stages[0]):
        _write_artifact(root, analysis_sha256=_OTHER_ANALYSIS)

    frames = _rebuild(run_dir, ("id", "material_ood"))

    assert set(frames) == {"eval", "material_ood"}
    assert generated == stages
    assert _producers(run_dir) == [_RUNNING_ANALYSIS, _RUNNING_ANALYSIS]


def test_a_failed_rebuild_publishes_no_role_beside_its_stale_siblings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every stage must be valid before the first publication: when one named role fails to stage, no new artifact replaces any target."""

    def generate(stage: Path, reporter: Any) -> None:
        if stage.name.startswith(".other"):
            msg = "material-OOD inference failed"
            raise RuntimeError(msg)
        _write_artifact(stage, reporter)

    run_dir = _two_role_run(monkeypatch, tmp_path, "steady_flow", generate)
    id_target, ood_target = _targets(run_dir)
    for target in (id_target, ood_target):
        _write_artifact(target, analysis_sha256=_OTHER_ANALYSIS)
    before = {target: _tree_bytes(target) for target in (id_target, ood_target)}

    with pytest.raises(RuntimeError, match="material-OOD inference failed"):
        _rebuild(run_dir, ("id", "material_ood"))

    assert {target: _tree_bytes(target) for target in (id_target, ood_target)} == before


def test_the_producer_check_and_publication_hold_the_run_wide_artifact_lock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Builders of both roles of one run share one lock, so a concurrent builder of other analysis code cannot pass the producer check unseen."""
    run_dir = tmp_path.resolve() / "run"
    _fake_task(monkeypatch, "steady_flow", _write_artifact)
    _recording_admission(monkeypatch)
    run_lock = common.paths.resolve_artifact_lock_path(common.paths.resolve_analysis_root(run_dir))
    owned = common.locking._THREAD_LOCK_STATE.locks  # the locks this thread holds
    held: dict[str, bool] = {}
    producer_check = service._require_one_analysis
    publish = service._publish_staged_artifacts

    def check(*args: Any, **kwargs: Any) -> None:
        held["producer_check"] = run_lock in owned
        producer_check(*args, **kwargs)

    def publish_held(**kwargs: Any) -> None:
        held["publication"] = run_lock in owned
        publish(**kwargs)

    monkeypatch.setattr(service, "_require_one_analysis", check)
    monkeypatch.setattr(service, "_publish_staged_artifacts", publish_held)
    _run(run_dir)

    assert held == {"producer_check": True, "publication": True}
    assert run_lock not in owned


_ROLE_SPLITS = {"id": "eval", "material_ood": "material_ood"}


@pytest.mark.parametrize("role", ["id", "material_ood"])
def test_preparation_never_builds_and_names_the_artifact_command_of_exactly_the_missing_role(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
) -> None:
    """Preparation only reads: a missing held-out role is refused with the explicit artifact command that releases that role alone."""
    run_dir = tmp_path.resolve()
    split = cast("Any", _ROLE_SPLITS[role])

    def missing(_path: Path, **_kwargs: Any) -> loader.LoadedRunArtifacts:
        raise loader._missing(task="steady_flow", run_name="run", run_dir=run_dir, role=split, root=run_dir / "analysis")

    monkeypatch.setattr(loader, "load_run_artifacts", missing)
    monkeypatch.setattr(service, "run_or_load_artifacts", lambda **_kwargs: pytest.fail("a preparation built an artifact"))

    with pytest.raises(loader.MissingEvaluationArtifactsError) as refused:
        service.load_prepared_run_artifacts(run_dir)

    assert str(refused.value).endswith(f"artifacts --run-dir {run_dir} --split {role}")


def test_preparation_reads_roles_of_other_analysis_code_as_evidence_and_never_rebuilds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Published roles are historical evidence: preparation reads them whatever code produced them and replaces nothing."""
    run_dir = tmp_path.resolve()
    monkeypatch.setitem(contracts.ANALYSIS_PROJECTIONS, "steady_flow", SimpleNamespace(name="analysis_steady_flow", sha256=lambda: _RUNNING_ANALYSIS))

    def artifact() -> Any:
        return _admitted({"producer": {"analysis_sha256": _OTHER_ANALYSIS}})

    loaded = loader.LoadedRunArtifacts(task="steady_flow", run_name="run", run_dir=run_dir, id_artifact=artifact(), material_ood_artifact=artifact())
    monkeypatch.setattr(loader, "load_run_artifacts", lambda _path, **_kwargs: loaded)
    monkeypatch.setattr(service, "run_or_load_artifacts", lambda **_kwargs: pytest.fail("a preparation rebuilt an artifact"))

    prepared = service.load_prepared_run_artifacts(run_dir)

    assert prepared.loaded_run is loaded
    assert prepared.role_actions == {"id": "reused", "material_ood": "reused"}


def test_a_read_of_one_run_whose_roles_carry_two_producers_is_refused_with_the_rebuild_of_every_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash after one publication, or a read across a publication, mixes producers within one run: refused on read."""
    run_dir = tmp_path.resolve() / "run"
    producers = {"id": _RUNNING_ANALYSIS, "material_ood": _OTHER_ANALYSIS}

    def load_role(role: str, *_args: Any) -> Any:
        return _admitted({"producer": {"analysis_sha256": producers[role]}}, root=tmp_path / role)

    monkeypatch.setattr(loader.experiments.config.loader, "validate_resolved_task_contract", lambda _config: SimpleNamespace(id="steady_flow"))
    monkeypatch.setattr(loader, "_saved_roles", lambda *_args: {role: role for role in producers})
    monkeypatch.setattr(loader, "_load_role", load_role)

    with pytest.raises(loader.IncompatibleEvaluationArtifactsError, match=r"two analysis producers.*--rebuild"):
        loader._load_admitted_run_artifacts(run_dir, {"summary": {}, "config": {}})


def test_a_build_after_a_crash_between_the_two_renames_publishes_the_validated_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A crash after the first rename leaves no target but its complete stage: the next build publishes it and drops the replaced role."""
    run_dir = tmp_path.resolve() / "run"
    target = common.paths.resolve_id_analysis_dir(run_dir)
    _write_artifact(target.with_name(".id.old"), analysis_sha256=_OTHER_ANALYSIS)
    _write_artifact(contracts.artifact_stage_path(target))
    _fake_task(monkeypatch, "steady_flow", lambda _stage, _reporter: pytest.fail("a complete stage was generated again"))
    _recording_admission(monkeypatch)

    frame = _run(run_dir)

    assert frame.metadata.artifact_provenance["producer"] == {"analysis_sha256": _RUNNING_ANALYSIS}
    assert [path.name for path in target.parent.iterdir()] == ["id"]
