"""Protect labeled subseeds and pre-construction process reproducibility controls.

Responsibilities:
  - Check stable labeled subseeds, process RNGs, deterministic controls, and model initialization order

Design principles:
  - CPU-safe fixtures test reproducibility within the current library/runtime boundary

This module does NOT:
  - Promise bitwise equality across hardware versions or restore checkpoint RNGs
"""

from __future__ import annotations

import random
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch

from src import experiments, learning

if TYPE_CHECKING:
    from pathlib import Path


def test_a_seed_plan_holds_distinct_labeled_subseeds() -> None:
    """Every run records the four component seeds, each derived from its own label."""
    plan = experiments.run.build_seed_plan(19)

    assert plan == {label: experiments.run.derive_subseed(19, label) for label in ("process", "model_init", "loader", "worker")}
    assert len(plan) == len(set(plan.values()))


def test_process_seed_reproduces_python_numpy_torch_and_model_init() -> None:
    """
    Seed CPU execution twice around Python, NumPy, Torch, and model initialization.

    Every produced value and weight must repeat exactly, establishing the process
    reproducibility boundary used before component construction.
    """

    def draws() -> list[float]:
        experiments.run.seed_process(experiments.run.derive_subseed(11, "model_init"), device=torch.device("cpu"))
        python = random.random()  # noqa: S311 -- deterministic training-seed test exercises process-global Python RNG
        numpy = float(np.random.random())  # noqa: NPY002 -- checkpoint and seeding tests exercise the process-global RNG state
        return [python, numpy, *torch.rand(3).tolist(), *torch.nn.Linear(3, 2).weight.flatten().tolist()]

    assert draws() == draws()


def test_run_numerics_keep_float32_and_follow_the_deterministic_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Toggle deterministic orchestration on and then off in one CPU process after spoiling every numeric flag.

    Torch algorithm flags must follow the setting in both directions, while TF32 and cuDNN autotuning stay
    off either way, proving the persisted flag and the numerics owner control runtime behavior.
    """
    # monkeypatch restores every process flag and the cuBLAS variable afterwards, so later tests see the state they started with.
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)
    previous_algorithms = torch.are_deterministic_algorithms_enabled()
    try:
        for deterministic in (True, False):
            monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
            monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
            monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
            experiments.run.configure_numerics(deterministic)
            assert torch.are_deterministic_algorithms_enabled() is deterministic
            assert torch.backends.cudnn.deterministic is deterministic
            assert not torch.backends.cudnn.benchmark
            assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == (False, False)
    finally:
        torch.use_deterministic_algorithms(previous_algorithms)


class _Processor:
    """Minimal serializable scaling stand-in for construction-order testing."""

    spatial_shape = (4, 4)

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return a small serializable state."""
        return {"value": torch.tensor(1)}


def test_model_subseed_is_applied_immediately_before_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Record process seeds while a stub loader is built before a deliberately stopped model build.

    The final seed must be the labeled ``model_init`` subseed and the run must fail
    cleanly, protecting model weights from RNG consumed during data construction.
    """
    config: dict[str, Any] = {
        "task": "synthetic",
        "run": {"name": "run", "seed": 23, "deterministic": True, "device": "cpu"},
        "training": {"epochs": 1, "memory_batch": 1},
        "tracking": {"wandb": {"mode": "disabled"}},
        "evaluation": {
            "objective": {
                "id": "objective",
                "kind": "objective",
                "space": "normalized",
                "fields": ["value"],
                "reduction": "element_mean",
                "direction": "minimize",
            }
        },
        "model": {"kind": "synthetic", "params": {}},
        "data": {"spatial_stride": 1, "coarse_shares": None},
        "paths": {"output_root": str(tmp_path)},
    }
    # The stub config has no resolved identity to register; this test only observes seeding order.
    monkeypatch.setattr(experiments.registry, "reserve", lambda *_args: nullcontext())
    run_dir = experiments.run.prepare_fresh_run(config, run_dir=tmp_path / "run")
    seed_calls: list[int] = []
    expected = experiments.run.build_seed_plan(23)

    def capture_seed(seed: int, *, device: torch.device) -> None:
        assert device == torch.device("cpu")
        seed_calls.append(seed)

    monkeypatch.setattr(experiments.run, "seed_process", capture_seed)
    # The stub config carries only the data stride, no optimizer or loss sections, for the start block, which consumes no randomness.
    monkeypatch.setattr(experiments.run.console.ConsoleReporter, "startup", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        experiments.run.config_loader,
        "create_dataloaders_from_config",
        # The construction-order test stays isolated from Dataset identity: the loaders hand over an opaque scaling artifact.
        lambda *_args, **_kwargs: {
            "scaling": _Processor(),
            "scaling_artifact": {"state": _Processor().state_dict()},
            "split_indices": {},
        },
    )
    monkeypatch.setattr(
        experiments.run.config_loader,
        "validate_resolved_task_contract",
        lambda _config: object(),
    )

    class ConstructionReachedError(RuntimeError):
        """Stop the orchestration immediately after the ordering assertion."""

    def build_model(_config: dict[str, Any], *, device: torch.device) -> torch.nn.Module:
        assert device == torch.device("cpu")
        assert seed_calls[-1] == expected["model_init"]
        raise ConstructionReachedError

    monkeypatch.setattr(learning.models.factory, "build_model", build_model)
    with pytest.raises(ConstructionReachedError):
        experiments.run.execute_prepared_run(
            config,
            run_dir=run_dir,
            device_resolution=learning.device.resolve_device("cpu"),
        )

    assert seed_calls == [expected["process"], expected["model_init"]]
    assert experiments.run.read_run_summary(run_dir)["status"] == "failed"
