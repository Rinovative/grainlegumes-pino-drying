"""Protect the content-derived run identity: producer evidence, both training parts and execution-only settings.

Responsibilities:
  - Check that resolution records the producer digests and that saved configs keep that evidence under code drift
  - Check that memory batches stay outside the identity and that the rollout settings enter it only with a rollout part

Design principles:
  - Identity follows resolved science; execution settings and settings without effect never change it

This module does NOT:
  - Train runs, allocate registry entries or create Dataset packages
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pytest
from support import configs, run_state

from src import learning
from src.experiments import experiments_run as run_service
from src.experiments.config import experiments_config_loader as config_loader

if TYPE_CHECKING:
    from pathlib import Path


def test_resolution_records_the_running_producer_digests_and_saved_configs_keep_them_under_code_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stamp producer evidence once, refuse authored, missing or malformed evidence, and keep a saved identity when code moves."""
    checkpoint = learning.training.checkpoint
    config = configs.resolve(configs.direct_config())
    assert config["producer"] == {
        "training_sha256": checkpoint.TRAINING_PROJECTIONS["steady_flow"].sha256(),
        "model_sha256": checkpoint.MODEL_PROJECTIONS["steady_flow"].sha256(),
    }
    authored = configs.direct_config()
    authored["producer"] = copy.deepcopy(config["producer"])
    with pytest.raises(config_loader.ConfigError, match=r"Unknown key\(s\): \['producer'\]"):
        configs.resolve(authored)
    missing = copy.deepcopy(config)
    del missing["producer"]
    with pytest.raises(config_loader.ConfigError, match=r"Missing key\(s\): \['producer'\]"):
        config_loader.validate_resolved_config(missing)
    malformed = copy.deepcopy(config)
    malformed["producer"]["model_sha256"] = "0" * 63
    with pytest.raises(config_loader.ConfigError, match="lowercase SHA-256 digests"):
        config_loader.validate_resolved_config(malformed)

    with monkeypatch.context() as drift:
        run_state.drift_training_code(drift, "steady_flow")
        saved = config_loader.validate_resolved_config(copy.deepcopy(config))
        fresh = configs.resolve(configs.direct_config())
    assert saved["producer"] == config["producer"]
    assert checkpoint.config_digest(saved) == checkpoint.config_digest(config)
    # New training code is a new experiment; the model digest, and with it the scaling cache, is untouched.
    assert fresh["producer"]["model_sha256"] == config["producer"]["model_sha256"]
    assert checkpoint.config_digest(fresh) != checkpoint.config_digest(config)


def test_the_memory_batches_are_execution_only_so_runs_differing_in_them_resume_each_other(tmp_path: Path) -> None:
    """The memory splits of both parts change only rounding: digest, name and resume admission ignore them."""
    raw = configs.transient_config()
    original = configs.resolve(raw, output_root=tmp_path)
    raw["training"]["memory_batch"] += 1
    raw["training"]["rollout"]["memory_batch"] += 1
    changed = configs.resolve(raw, output_root=tmp_path)

    assert original["training"] != changed["training"]
    assert original["run"] == changed["run"]
    assert learning.training.checkpoint.config_digest(original) == learning.training.checkpoint.config_digest(changed)
    run_service.validate_resume_config(changed, original)


@pytest.mark.parametrize(("share", "same_run"), [(0.5, False), (1, True)], ids=["with-a-rollout-part", "without"])
def test_the_rollout_settings_belong_to_the_identity_only_with_a_rollout_part(share: float, same_run: bool) -> None:
    """A normal share of 1 trains the same run whatever the unused rollout settings say; otherwise they are its science."""
    raw = configs.transient_config()
    raw["training"]["normal_share"] = share
    reference = learning.training.checkpoint.config_digest(configs.resolve(raw))
    raw["training"]["rollout"]["lr_scale"] = 0.5

    assert (learning.training.checkpoint.config_digest(configs.resolve(raw)) == reference) is same_run
