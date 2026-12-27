"""Protect the Stage-A handoff snapshot's single-copy checkpoint and its immutability.

Responsibilities:
  - Check that the published checkpoint shares A0's bytes on disk and survives A0's atomic replacement unchanged
  - Check that a target trained on other model steps or network inputs is refused

Design principles:
  - Minimal synthetic bytes and configuration exercise the real publication and validation owners

This module does NOT:
  - Restore checkpoint state or check every scientific compatibility field of a handoff
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from src import common
from src.learning.transient import learning_transient_handoff as handoff

if TYPE_CHECKING:
    from pathlib import Path

_DEVICE = {"device_type": "cpu"}


def _config() -> dict[str, Any]:
    """Return the smallest configuration the compatibility payload admits."""
    return {
        "task": "transient_drying",
        "task_contract": {"digest": "t" * 64},
        "model_inputs": {"pressure": True, "equilibrium_distance": False, "kinetics": "drawn"},
        "temporal": {"sampling": {}, "horizon": 2},
        "model": {"kind": "fno"},
        "loss": {},
        "optimizer": {},
        "scheduler": {},
        "run": {"deterministic": True, "seed": 1},
        "data": {"train_dataset": "train", "material_ood_datasets": [], "time_steps_h": [0.25, 1.0]},
        "training": {},
    }


def _source_run(tmp_path: Path) -> Path:
    """Create an A0 directory holding the two files a handoff snapshots."""
    run_dir = tmp_path / "a0"
    run_dir.mkdir()
    common.paths.resolve_best_checkpoint_file(run_dir).write_bytes(b"selected best state")
    common.paths.resolve_normalizer_path(run_dir).write_bytes(b"fitted scaling")
    return run_dir


def _publish(run_dir: Path) -> dict[str, Any]:
    """Publish the snapshot with placeholder identity evidence."""
    return handoff.publish_stage_a_handoff(
        run_dir,
        source_run_name="a0",
        checkpoint_identity={"effective_config_digest": "c" * 64},
        best_epoch=1,
        global_step=0,
        scaling_semantic_digest="s" * 64,
        task_contract_digest="t" * 64,
        tensorizer_digest="z" * 64,
        model_kind="fno",
        device=_DEVICE,
        config=_config(),
    )


def test_handoff_checkpoint_shares_a0_bytes_and_survives_its_atomic_replacement(tmp_path: Path) -> None:
    """One copy on disk, and a later atomic publication of A0's best leaves the snapshot valid and unchanged."""
    run_dir = _source_run(tmp_path)
    best = common.paths.resolve_best_checkpoint_file(run_dir)
    published = run_dir / handoff.HANDOFF_DIRECTORY / "best_checkpoint.pt"

    _publish(run_dir)

    assert best.samefile(published)
    common.serialization.atomic_write_bytes(best, b"a later best state")
    assert published.read_bytes() == b"selected best state"
    assert not best.samefile(published)
    handoff.validate_stage_a_handoff(run_dir / handoff.HANDOFF_DIRECTORY, target_config=_config(), expected_source_run_name="a0")


@pytest.mark.parametrize(("section", "key", "value"), [("data", "time_steps_h", [1.0]), ("model_inputs", "pressure", False)])
def test_a_target_on_other_model_steps_or_inputs_is_incompatible(tmp_path: Path, section: str, key: str, value: object) -> None:
    """B and A1 must train on exactly the model steps and network inputs A0 was trained on."""
    run_dir = _source_run(tmp_path)
    _publish(run_dir)
    target = _config()
    target[section][key] = value
    with pytest.raises(ValueError, match="incompatible"):
        handoff.validate_stage_a_handoff(run_dir / handoff.HANDOFF_DIRECTORY, target_config=target, expected_source_run_name="a0")
