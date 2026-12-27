"""Attempt retention, stage separation, and receipt-loading contracts.

Responsibilities:
  - Check stage-separated failure evidence, what the full and the compact retention policy keep of a failed attempt, inventory
    hashes, and the schema and identity a receipt needs to load

Design principles:
  - Retained and omitted artifacts of an attempt are both named in its receipt

This module does NOT:
  - Solve failed cases or choose production retention defaults
"""

from __future__ import annotations

import gzip
import json
from typing import TYPE_CHECKING, Any

import pytest

from src import common, generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.publication import generation_publication_attempt as attempt_service
from src.generation.runtime import generation_runtime_batch as runtime_service

if TYPE_CHECKING:
    from pathlib import Path

_MAXIMUM_LOG_BYTES = 128
_LONG_LOG = b"HEAD-" + b"x" * _MAXIMUM_LOG_BYTES + b"-TAIL\n"
_EVIDENCE = ("solver_steps.csv", "timing.json", "execution_provenance.json", "processing_provenance.json", "status.json")


def _failed_conversion(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, full_retention: bool = False
) -> tuple[attempt_service.AttemptEvidence, set[str]]:
    """Publish one attempt that failed in conversion, its solver logs longer than the bound; return it and its export paths."""
    monkeypatch.setattr(attempt_service, "_MAX_RETAINED_RUNTIME_LOG_BYTES", _MAXIMUM_LOG_BYTES)
    config_path, _template = generation_config_factory(natural_count=1, retain_raw_csv=full_retention, retain_solved_model=full_retention)
    campaign = generation.cases.config.load_campaign_config(config_path)
    (config,) = campaign.batches
    storage = tmp_path / "storage"
    lifecycle.create_campaign(campaign, storage_root=storage)
    generation.cases.input_generation.generate_input_cases(config, 1, storage_root=storage)
    prepared = runtime_service.prepare_case_work_directory(config, 1, storage_root=storage, work_root=tmp_path / "work")
    for name in ("solver.log", "stdout.log", "stderr.log"):
        (prepared.runtime_directory / name).write_bytes(_LONG_LOG)
    for name in _EVIDENCE:
        (prepared.runtime_directory / name).write_text("{}", encoding="utf-8")
    (prepared.runtime_directory / "case.h5").write_bytes(b"synthetic converted payload\n")
    (prepared.work_directory / "solved.mph").write_bytes(b"synthetic solved model\n")
    exports = [prepared.exports_directory / str(contract["pattern"]) for contract in config.scientific_values["output_contract"]["exports"]]
    for path in exports:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic export\n", encoding="utf-8")
    attempt = attempt_service.publish_case_attempt(
        config,
        1,
        campaign_run_id=generation.campaign.campaign_run_id(campaign, git_commit="a" * 40),
        case_state="conversion_failed",
        failure_stage="conversion",
        reason="synthetic conversion failure",
        solver_git_commit="a" * 40,
        processing_git_commit="a" * 40,
        work_directory=prepared.work_directory,
        storage_root=storage,
        worker_slot=0,
        scheduler_kind="slurm",
        allocated_node="node01",
        exit_code=0,
        timed_out=False,
    )
    return attempt, {path.relative_to(prepared.work_directory).as_posix() for path in exports}


@pytest.mark.parametrize(
    ("case_state", "stage", "expected"),
    [
        ("failed", "input", ["not_started"] * 5),
        ("timed_out", "solver", ["timed_out", *["not_started"] * 4]),
        ("exports_failed", "exports", ["succeeded", "failed", *["not_started"] * 3]),
        ("conversion_failed", "conversion", ["succeeded", "succeeded", "failed", "not_started", "not_started"]),
        ("publication_failed", "publication", ["succeeded", "succeeded", "succeeded", "complete", "failed"]),
    ],
)
def test_stage_states_preserve_postsolver_success(case_state: attempt_service.AttemptCaseState, stage: str, expected: list[str]) -> None:
    """Keep solver, export, conversion, diagnostics, and publication distinct."""
    names = ("solver_state", "exports_state", "conversion_state", "diagnostics_state", "publication_state")
    assert attempt_service.derive_stage_states(case_state, stage) == dict(zip(names, expected, strict=True))


def test_full_policy_retains_failure_evidence(generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain the models, exports, converted case and unbounded logs under the declared full policy."""
    attempt, exports = _failed_conversion(generation_config_factory, tmp_path, monkeypatch, full_retention=True)

    assert attempt.payload["retention_policy"] == "full"
    retained = set(attempt.payload["retained_inventory"])
    assert {f"payload/{relative}" for relative in ("model.mph", "solved.mph", "runtime/case.h5", *exports)} <= retained
    assert "payload/runtime/solver.log" not in retained  # the combined copy would repeat the retained stdout and stderr
    assert (attempt.directory / "payload/runtime/stdout.log").read_bytes() == _LONG_LOG
    assert not any(path.name == "_SUCCESS" for path in attempt.directory.rglob("*"))


def test_compact_policy_omits_large_payloads_bounds_logs_and_hashes_what_it_keeps(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure keeps bounded logs with a complete gzip copy and its provenance, and records exports, converted case and models as omitted."""
    attempt, exports = _failed_conversion(generation_config_factory, tmp_path, monkeypatch)

    assert attempt.payload["retention_policy"] == "compact"
    retained = attempt.payload["retained_inventory"]
    assert {f"payload/runtime/{name}" for name in _EVIDENCE} <= set(retained)
    omitted = {"model.mph", "solved.mph", "runtime/case.h5", *exports}
    assert {f"payload/{relative}" for relative in omitted}.isdisjoint(retained)
    assert set(attempt.payload["intentionally_omitted_artifacts"]) == omitted
    assert attempt.payload["unexpectedly_missing_artifacts"] == []
    for name in ("stdout.log", "stderr.log"):
        bounded = (attempt.directory / "payload/runtime" / name).read_bytes()
        assert len(bounded) <= _MAXIMUM_LOG_BYTES
        assert bounded.startswith(b"HEAD-")
        assert bounded.endswith(b"-TAIL\n")
        assert b"retained log middle omitted" in bounded
        assert gzip.decompress((attempt.directory / f"payload/runtime/{name}.gz").read_bytes()) == _LONG_LOG
        assert f"payload/runtime/{name}.gz" in retained
    for relative, identity in retained.items():
        assert identity["sha256"] == common.serialization.file_sha256(attempt.directory / relative)


def test_attempt_receipt_loads_only_with_its_schema_and_identity(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse a receipt of another schema, and one that names another case than its directory."""
    attempt, _exports = _failed_conversion(generation_config_factory, tmp_path, monkeypatch)
    original = json.loads(attempt.receipt_path.read_text(encoding="utf-8"))
    assert attempt_service.load_attempt(attempt.directory).payload == original == attempt.payload

    for change, message in (
        ({"schema_kind": "generation_case_attempt"}, "is not the current"),
        ({"case_id": "case_0002"}, "another case or attempt"),
    ):
        common.serialization.atomic_write_json(attempt.receipt_path, {**original, **change})
        with pytest.raises(ValueError, match=message):
            attempt_service.load_attempt(attempt.directory)
