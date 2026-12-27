"""Protect completed-run admission and strict inference versus resume checkpoint roles.

Responsibilities:
  - Check completed-run admission by lifecycle status and required files, and the checkpoint a continuation needs
  - Check that weights recorded by other model code are refused before any inference state is built
  - Check that inference batches steady items with absent metadata exactly as training does

Design principles:
  - Incomplete bundles fail before reconstruction or redundant loading

This module does NOT:
  - Restore full resume state or perform production inference; the steady lifecycle test reloads a real run
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from support import configs, run_state

from src import analysis, common, experiments, learning

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("status", "with_payloads", "message"),
    [
        ("running", True, r"'running'.*Resume"),
        ("unsuccessful", True, r"'unsuccessful'.*has no result"),
        ("interrupted", False, r"'interrupted'.*Resume"),
        ("completed", False, r"evaluation evidence|best checkpoint"),
    ],
)
def test_inference_and_artifacts_admit_a_run_by_its_status_and_then_by_its_files(
    tmp_path: Path, status: str, with_payloads: bool, message: str
) -> None:
    """
    Every admission names the lifecycle status before it asks for payload files, whose presence never replaces completion.

    An unfinished run is told to resume, while a terminal unsuccessful one, which no resume can give a result, is named as having none.
    """
    run_dir = experiments.run.allocate_run_directory(tmp_path / status)
    for step in dict.fromkeys(("initializing", "running", status)):
        experiments.run.transition_run_status(run_dir, step)
    if with_payloads:
        for filename in ("config.yaml", "normalizer.pt", "split_indices.pt", "best_checkpoint.pt", "last_checkpoint.pt"):
            (run_dir / filename).touch()

    for admit in (
        lambda: learning.inference.context.load_inference_context(run_dir=run_dir, device_policy="cpu"),
        lambda: analysis.artifacts.service.load_run_artifact_plans(run_dir),
    ):
        with pytest.raises(experiments.run.RunLifecycleError, match=message):
            admit()


def test_continuation_requires_last_checkpoint_even_when_other_files_exist(tmp_path: Path) -> None:
    """
    Remove ``last_checkpoint.pt`` from an otherwise populated running run.

    Rerunning the request must be refused on the continuation artifact instead of
    substituting the selection-only best checkpoint, preserving exact optimizer/RNG
    continuation.
    """
    output_root = tmp_path / "outputs"
    config = configs.resolve(configs.direct_config(), output_root=output_root)
    run_dir = common.paths.resolve_config_run_dir(config)
    run_state.write_lightweight_run_state(run_dir, config, status="running", completed_epoch=1)
    common.paths.resolve_last_checkpoint_file(run_dir).unlink()
    request = configs.write_config(tmp_path, configs.direct_config(), canonical_root=tmp_path)

    with pytest.raises(experiments.run.RunLifecycleError, match=r"last_checkpoint\.pt"):
        experiments.run.run_experiment(request, output_root=output_root)

    assert common.paths.resolve_best_checkpoint_file(run_dir).is_file()


def test_inference_refuses_weights_of_other_model_code_before_building_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading persisted weights continues the trained computation, so a changed model digest is refused before seeding or model setup."""
    context = learning.inference.context
    producer = {"training_sha256": "a" * 64, "model_sha256": "0" * 64}
    completed_run = {"scientific_run_name": "run", "config": {"task": "steady_flow", "producer": producer}}
    monkeypatch.setattr(experiments.run, "validate_evaluable_run", lambda _run_dir: completed_run)
    monkeypatch.setattr(context, "_field_contract", lambda _config: (["source"], ["target"]))
    monkeypatch.setattr(experiments.run, "configure_reproducibility", lambda *_args, **_kwargs: pytest.fail("seeded before the model guard"))
    monkeypatch.setattr(context, "_build_model_from_config", lambda *_args, **_kwargs: pytest.fail("built a model before the guard"))

    with pytest.raises(ValueError, match="model_steady_flow implementation changed"):
        context.load_inference_context(run_dir=tmp_path / "run", device_policy="cpu")


def test_inference_loader_batches_steady_items_whose_metadata_holds_absent_values() -> None:
    """Evaluation artifacts must accept the same steady metadata that the training loader accepts."""
    items = [
        {
            "x": torch.zeros(2, 3, 3),
            "y": torch.ones(1, 3, 3),
            "meta": {"case": index, "inlet_profile": None},
            "source_index": index,
            "split_local_index": index,
        }
        for index in range(3)
    ]

    batch = next(iter(learning.inference.context._build_eval_loader(items, batch_size=2)))  # type: ignore[arg-type]

    assert batch["x"].shape == (2, 2, 3, 3)
    assert batch["meta"]["inlet_profile"] == [None, None]
    assert batch["source_index"].tolist() == [0, 1]
