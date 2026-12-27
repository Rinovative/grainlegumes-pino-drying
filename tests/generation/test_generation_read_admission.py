"""Exercise immutable campaign evidence across an explicit read storage mount.

Responsibilities:
  - Admit relocated frozen snapshots and campaign metadata without rewriting their origin locators
  - Reject a snapshot that is missing, changed, or outside its origin storage
  - Preserve the strict executable-template check and raw-case content and decision identity
  - Check that batch raw-case admission and exact Dataset selection read campaign-wide evidence once per Source while
    every case is still hashed and checked, and a repeated or changed case is refused

Design principles:
  - An explicit read root relocates evidence lookup while immutable identities and path containment remain enforced
  - Read admission does not make frozen execution inputs executable or weaken template validation
  - Counting wrappers delegate unchanged, so the counted admission is the real one

This module does NOT:
  - Submit Slurm work or run licensed production COMSOL simulations
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from support.generation_fixtures import successful_source_case

from src import common, generation
from src.datasets.packages import dataset_packages_planning as planning
from src.datasets.packages import dataset_packages_selection as selection
from src.generation import generation_campaign as runtime
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.publication import generation_publication_campaign_evidence as evidence
from src.generation.publication import generation_publication_catalog as catalog

# Campaign-wide reads of raw-case admission; their count must not grow with the number of admitted cases.
_CAMPAIGN_WIDE_READS = (
    (catalog, "list_campaigns"),
    (catalog, "list_campaign_cases"),
    (lifecycle, "load_campaign_plan"),
    (evidence, "load_campaign_run"),
    (lifecycle, "campaign_from_frozen_run"),
    (lifecycle, "candidate_records"),
)
_SELECTOR_KEYS = ("campaign_name", "campaign_digest", "material_family", "case_id", "case_input_id", "simulation_case_id", "case_hdf5_sha256")


def _run_record(campaign: Any, root: Path, storage: Path, tmp_path: Path, input_generation_id: str) -> tuple[Path, dict[str, Any]]:
    """Return the path and the value of a campaign run record that names an origin storage which is not mounted here."""
    (batch,) = campaign.batches
    source = {"input_generation_id": input_generation_id, "source_git_commit": "a" * 40, "case_indices": list(batch.case_indices)}
    manifest = runtime._new_campaign_manifest(
        campaign,
        run_id=runtime.campaign_run_id(campaign, git_commit="a" * 40),
        requested_commit="a" * 40,
        run_directory=root,
        scheduler_log_directory=tmp_path / "logs",
        storage_root=storage,
        input_sources={batch.batch_name: source},
    )
    manifest["remote_storage_root"] = str(tmp_path / "unmounted-origin")
    return common.paths.resolve_generation_run_manifest_path(common.paths.resolve_generation_execution_directory(root)), manifest


@pytest.fixture
def relocated_run(generation_config_factory: Any, tmp_path: Path) -> dict[str, Any]:
    """Keep frozen origin locators while publishing tiny evidence under a read root."""
    config, template = generation_config_factory(simulation_profile="steady_flow", natural_count=1)
    campaign = generation.cases.config.load_campaign_config(config)
    storage = tmp_path / "read-storage"
    root = lifecycle.create_campaign(campaign, storage_root=storage)
    path, manifest = _run_record(campaign, root, storage, tmp_path, "input-" + "a" * 24)
    relative = Path("source_snapshots") / ("b" * 12 + "-" + "b" * 12) / "snapshot.json"
    snapshot = storage / relative
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text('{"frozen":"source"}\n', encoding="utf-8")
    manifest["source_snapshot"] = {
        "path": str(Path(manifest["remote_storage_root"]) / relative),
        "sha256": common.serialization.file_sha256(snapshot),
        "source_fingerprint_sha256": "b" * 64,
    }
    common.serialization.atomic_write_json(path, manifest)
    return {
        "manifest": manifest,
        "path": path,
        "run_id": manifest["campaign_run_id"],
        "storage": storage,
        "snapshot": snapshot,
        "template": template,
        "campaign": campaign,
    }


def test_relocated_snapshot_and_frozen_metadata_are_admitted_without_rewriting(relocated_run: dict[str, Any]) -> None:
    """Read the same snapshot bytes and plan without origin mount or current template, which only an execution requires."""
    row = relocated_run
    before = row["path"].read_bytes()
    loaded = evidence.load_campaign_run(row["run_id"], storage_root=row["storage"])
    row["template"].write_bytes(b"changed executable template")
    campaign = lifecycle.campaign_from_frozen_run(loaded, require_executable=False, storage_root=row["storage"])
    assert campaign.campaign_digest == row["campaign"].campaign_digest
    assert campaign.batches[0].batch_id == row["campaign"].batches[0].batch_id
    assert loaded["remote_storage_root"] == row["manifest"]["remote_storage_root"]
    assert row["path"].read_bytes() == before
    with pytest.raises(ValueError, match=r"template|Template|sidecar"):
        lifecycle.campaign_from_frozen_run(loaded, storage_root=row["storage"])


def test_evidence_reconstruction_ignores_a_changed_source_projection(relocated_run: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Inspection reads the recorded producer identity as evidence and never compares it with the running code."""
    row = relocated_run
    recorded = row["campaign"].producer_identity["source_implementation_sha256"]
    monkeypatch.setattr(type(runtime.source_service.GENERATION_SOURCE_PROJECTION), "sha256", lambda _self, _root=None: "0" * 64)
    campaign = lifecycle.campaign_from_frozen_run(row["manifest"], require_executable=False, storage_root=row["storage"])
    assert (campaign.producer_identity or {}).get("source_implementation_sha256") == recorded


@pytest.mark.parametrize("mutation", ["outside", "changed", "missing"])
def test_relocated_snapshot_rejects_foreign_or_changed_evidence(relocated_run: dict[str, Any], mutation: str, tmp_path: Path) -> None:
    """Mount relocation never admits a path outside the origin storage, changed bytes or an absent snapshot."""
    row = relocated_run
    if mutation == "outside":
        row["manifest"]["source_snapshot"]["path"] = str(tmp_path / "outside/snapshot.json")
        common.serialization.atomic_write_json(row["path"], row["manifest"])
    elif mutation == "changed":
        row["snapshot"].write_text("changed", encoding="utf-8")
    else:
        row["snapshot"].unlink()
    with pytest.raises(ValueError, match="snapshot"):
        evidence.load_campaign_run(row["run_id"], storage_root=row["storage"])


@pytest.fixture
def two_case_source(generation_config_factory: Any, fake_comsol: Path, tmp_path: Path) -> dict[str, Any]:
    """Publish one frozen fake-solver Source of two successful cases whose origin storage and template are gone."""
    config, template = generation_config_factory(simulation_profile="steady_flow", executable=fake_comsol, natural_count=2)
    campaign = generation.cases.config.load_campaign_config(config)
    storage = tmp_path / "storage"
    root = lifecycle.create_campaign(campaign, storage_root=storage)
    batch = campaign.batches[0]
    inputs = generation.cases.input_generation.generate_input_cases(batch, len(batch.case_indices), storage_root=storage)
    for case_index in batch.case_indices:
        successful_source_case(campaign.source_name, batch, case_index, storage, tmp_path / "work")
    common.serialization.atomic_write_json(*_run_record(campaign, root, storage, tmp_path, inputs.input_generation_id))
    template.unlink()
    rows = catalog.list_campaign_cases("steady_flow", campaign.source_name, storage_root=storage)
    assert len(rows) == 2
    return {"storage": storage, "source_name": campaign.source_name, "rows": rows}


def _count_calls(monkeypatch: pytest.MonkeyPatch, targets: tuple[tuple[Any, str], ...]) -> Counter[str]:
    """Wrap each named module function so that its calls are counted and then delegated unchanged."""
    counts: Counter[str] = Counter()

    def counted(name: str, original: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            counts[name] += 1
            return original(*args, **kwargs)

        return call

    for module, name in targets:
        monkeypatch.setattr(module, name, counted(name, getattr(module, name)))
    return counts


def test_raw_case_batch_reads_campaign_evidence_once_and_checks_each_case(two_case_source: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Two cases of one Source cost the campaign-wide reads of one case, while each case is still hashed and checked."""
    storage = two_case_source["storage"]
    selectors = [{key: row[key] for key in _SELECTOR_KEYS} for row in two_case_source["rows"]]
    counts = _count_calls(monkeypatch, _CAMPAIGN_WIDE_READS)

    single = catalog.resolve_raw_case_reference("steady_flow", selectors[0], storage_root=storage)
    single_counts = dict(counts)
    counts.clear()
    admitted = catalog.resolve_raw_case_references("steady_flow", selectors, storage_root=storage)

    assert dict(counts) == single_counts
    assert len(single_counts) == len(_CAMPAIGN_WIDE_READS)
    assert [case.source_identity["case_id"] for case in admitted] == [selector["case_id"] for selector in selectors]
    assert [case.source_identity["case_hdf5_sha256"] for case in admitted] == [selector["case_hdf5_sha256"] for selector in selectors]
    assert admitted[0].source_identity == single.source_identity
    with pytest.raises(ValueError, match="repeat"):
        catalog.resolve_raw_case_references("steady_flow", [*selectors, selectors[0]], storage_root=storage)
    with pytest.raises(ValueError, match="identity disagrees at 'case_input_id'"):
        catalog.resolve_raw_case_reference("steady_flow", {**selectors[0], "case_input_id": "f" * 64}, storage_root=storage)
    admitted[1].hdf5_path.write_bytes(b"changed source payload")
    with pytest.raises(ValueError, match="HDF5 hash disagrees"):
        catalog.resolve_raw_case_references("steady_flow", selectors, storage_root=storage)


def test_an_exact_dataset_selection_lists_its_campaign_once_and_is_admitted_in_one_batch(
    two_case_source: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact picks from one Source list its cases once and keep pick order; the Dataset planner admits them through one batch call."""
    storage = two_case_source["storage"]
    picks = [
        {"source_name": two_case_source["source_name"], "material_family": row["material_family"], "case_id": row["case_id"]}
        for row in reversed(two_case_source["rows"])
    ]
    targets = ((catalog, "list_campaign_cases"), (catalog, "resolve_raw_case_references"), (catalog, "resolve_raw_case_reference"))
    counts = _count_calls(monkeypatch, targets)
    selected = selection.select_exact_cases("steady_flow", picks, storage_root=storage)
    assert counts["list_campaign_cases"] == 1
    assert [reference["case_id"] for reference in selected] == [pick["case_id"] for pick in picks]

    counts.clear()
    request = {
        "schema_kind": selection.SELECTION_SCHEMA_KIND,
        "source_task": "steady_flow",
        "dataset_name": "planner_batch_probe",
        "dataset_view": "steady_flow",
        "selection": {"kind": "exact"},
        "source_cases": [dict(reference) for reference in selected],
    }
    prepared = planning.prepare_dataset_selection(request, storage_root=storage)
    assert (counts["resolve_raw_case_references"], counts["resolve_raw_case_reference"]) == (1, 0)
    assert len(prepared.cases) == len(picks)
