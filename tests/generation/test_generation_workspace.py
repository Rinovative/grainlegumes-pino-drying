"""Disposable workspace containment and cleanup contracts.

Responsibilities:
  - Check sibling storage, unique case workspaces, the cleanup guard, and interrupted attempts

Design principles:
  - A cleanup takes only a directory that the workspace module named, directly below its root

This module does NOT:
  - Delete production storage or silently restart interrupted cases
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from src import generation
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.publication import generation_publication_attempt as attempt_service
from src.generation.runtime import generation_runtime_batch as runtime_service
from src.generation.runtime import generation_runtime_workspace as workspace

if TYPE_CHECKING:
    from pathlib import Path

    from src.generation.runtime import generation_runtime_preparation as preparation


def _steady_batch(generation_config_factory: Any, storage: Path, *, count: int) -> tuple[Any, Any]:
    """Return a steady campaign and its batch of ``count`` cases with published inputs."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=count)
    campaign = generation.cases.config.load_campaign_config(config_path)
    (config,) = campaign.batches
    lifecycle.create_campaign(campaign, storage_root=storage)
    generation.cases.input_generation.generate_input_cases(config, count, storage_root=storage)
    return campaign, config


def test_default_storage_is_the_canonical_repository_sibling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the portable default outside the repository without requiring HOME."""
    repository = tmp_path / "repo"
    repository.mkdir()
    monkeypatch.setenv("PROJECT_ROOT", str(repository))
    monkeypatch.delenv("STORAGE_ROOT", raising=False)

    assert workspace.resolve_storage_root(None, create=True) == (tmp_path / "storage").resolve()
    assert (tmp_path / "storage").is_dir()


def test_case_workspaces_are_unique_and_support_spaces(generation_config_factory: Any, tmp_path: Path) -> None:
    """Protect collision-safe case roots, exact profile-local inputs and COMSOL's own scratch folders."""
    storage, work = tmp_path / "storage root", tmp_path / "scratch root with spaces"
    _campaign, config = _steady_batch(generation_config_factory, storage, count=2)
    first, second = (runtime_service.prepare_case_work_directory(config, index, storage_root=storage, work_root=work) for index in (1, 2))
    assert first.work_directory != second.work_directory
    for prepared in (first, second):
        assert prepared.work_directory.parent == work.resolve()
        assert (prepared.work_directory / "fields.csv").is_file()
        assert (prepared.work_directory / "model.mph").is_file()
        assert not (prepared.work_directory / "scalars.csv").exists()
        assert not (prepared.work_directory / "schedule.csv").exists()
        assert (prepared.work_directory / "comsol/recovery").is_dir()
        assert (prepared.work_directory / "comsol/tmp").is_dir()
        workspace.cleanup_case_workspace(prepared.work_directory, work_root=prepared.work_root)
        assert not prepared.work_directory.exists()


def test_cleanup_removes_only_its_own_directories(tmp_path: Path) -> None:
    """The root itself, another directory, a deeper one and a link with a matching name all stay."""
    storage, work = tmp_path / "storage", tmp_path / "work"
    storage.mkdir()
    directory, root = workspace.create_case_workspace(storage_root=storage, work_root=work)
    (directory / "vp2-case-nested").mkdir()
    (root / "foreign").mkdir()
    (root / "vp2-case-link").symlink_to(storage)

    for target in (root, storage, root / "foreign", directory / "vp2-case-nested", root / "vp2-case-link"):
        with pytest.raises(ValueError, match="Refusing to remove"):
            workspace.cleanup_case_workspace(target, work_root=root)
        assert target.is_dir()

    workspace.cleanup_case_workspace(directory, work_root=root)
    assert sorted(path.name for path in root.iterdir()) == ["foreign", "vp2-case-link"]


def test_scratch_never_lies_in_storage(tmp_path: Path) -> None:
    """A scratch root inside persistent storage is refused before anything is created."""
    storage = tmp_path / "storage"
    with pytest.raises(ValueError, match="forbidden"):
        workspace.create_case_workspace(storage_root=storage, work_root=storage / "scratch")
    assert not storage.exists()


@pytest.mark.integration
def test_interrupted_case_persists_attempt_and_remains_rerunnable(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protect interruption evidence, scratch cleanup, and fresh retry identity."""
    storage = tmp_path / "storage"
    campaign, config = _steady_batch(generation_config_factory, storage, count=1)
    monkeypatch.setenv("GENERATION_CAMPAIGN_RUN_ID", generation.campaign.campaign_run_id(campaign, git_commit="a" * 40))
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURM_STEP_ID", "0")
    monkeypatch.setenv("GENERATION_SUBMISSION_INDEX", "1")
    monkeypatch.setenv("GENERATION_DISPATCH_KEY", "4242-1")
    observed: list[Path] = []

    def interrupt(_config: Any, prepared: preparation.PreparedCase, **_kwargs: Any) -> None:
        observed.append(prepared.work_directory)
        raise KeyboardInterrupt

    monkeypatch.setattr(runtime_service, "execute_prepared_case", interrupt)
    receipts: list[tuple[Path, bytes]] = []
    for attempt_index in (1, 2):
        with pytest.raises(KeyboardInterrupt):
            generation.runtime.run_case(config, 1, cores_per_case=1, storage_root=storage, work_root=tmp_path / "work", scheduler_kind="local")
        assert not observed[-1].exists()
        attempt = attempt_service.latest_case_attempt(config, 1, storage_root=storage)
        assert attempt is not None
        assert (attempt.payload["case_state"], attempt.payload["attempt_index"]) == ("interrupted", attempt_index)
        assert not generation.runtime.completed_case_is_valid(config, 1, storage_root=storage)
        receipts.append((attempt.receipt_path, attempt.receipt_path.read_bytes()))
    first_path, first_bytes = receipts[0]
    assert first_path.read_bytes() == first_bytes
