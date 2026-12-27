"""Protect transient adapter checkpoint restore and handoff state.

Responsibilities:
  - Check exact restore and handoff of common and adapter continuation state

Design principles:
  - An incompatible payload is refused before any live state changes

This module does NOT:
  - Allocate stage runs or test the epoch history, which the shared training-history tests cover
"""

from __future__ import annotations

import hashlib
from typing import Any

import pytest
import torch
from torch import nn
from torch.optim.adamw import AdamW
from torch.utils.data import DataLoader, TensorDataset

from src import learning
from src.datasets.runtime.dataset_runtime_units import UnitSampler

_checkpoints = learning.training.checkpoint


class _StatefulLoss(nn.Module):
    """Keep a small serializable loss state for restore assertions."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.register_buffer("value", torch.tensor(value))


class _Adapter:
    """Hold one integer as the adapter's complete continuation state."""

    def __init__(self, value: int) -> None:
        self.value = value

    def state_dict(self) -> dict[str, Any]:
        """Return the adapter's complete compact continuation state."""
        return {"value": self.value}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the saved integer."""
        self.value = state["value"]


def _identity() -> dict[str, Any]:
    """Build the complete checkpoint identity of one synthetic transient run."""

    def digests(*labels: str) -> dict[str, str]:
        return {label: hashlib.sha256(label.encode()).hexdigest() for label in labels}

    datasets = ("train", "material_ood", "parameter_ood")
    return {
        "identity_contract_sha256": _checkpoints.TRAINING_IDENTITY_CONTRACT_DIGEST,
        "task": "transient_drying",
        **digests("task_contract_digest", "effective_config_digest", "split_contract_digest", "normalizer_sha256"),
        "dataset_ids": {role: f"synthetic-{role}" for role in datasets},
        "dataset_fingerprints": digests(*datasets),
        "split_membership_digests": digests(*datasets, "validation", "id_test"),
        "numerical_environment": _checkpoints.numerical_environment_identity(),
        "objective": {"id": "mse", "kind": "mse", "space": "normalized", "fields": ["w"], "reduction": "element_mean", "direction": "minimize"},
    }


def _budget(point: int = 0) -> learning.training.budget.StageBudget:
    """Return a 20-unit budget, validated at the given point with deterministic clock seconds."""
    budget = learning.training.budget.StageBudget(unit="units", total=20)
    if point:
        budget.record_group(units=point, supervised_transitions=3 * point, train_seconds=0.5 * point)
        budget.record_validation()
    return budget


def _components(seed: int, *, epochs: int = 0) -> dict[str, Any]:
    """Build compact stateful CPU components by their argument names, whose unit sampler has committed ``epochs`` complete epochs."""
    torch.manual_seed(seed)
    model = nn.Linear(2, 1)
    optimizer = AdamW(model.parameters(), lr=0.01)
    sampler = UnitSampler(unit_kind="transition", cases=(0, 0, 1, 1), keys=None, units_per_update=2, memory_batch=2, seed=seed + 1)
    loader = DataLoader(TensorDataset(torch.ones(4, 2), torch.zeros(4, 1)), batch_sampler=sampler)
    for epoch in range(epochs):
        sampler.begin_epoch(epoch)
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            torch.mean((model(x) - y).square()).backward()
            optimizer.step()
            sampler.advance(len(x))
    return {"model": model, "optimizer": optimizer, "loss": _StatefulLoss(float(seed)), "train_loader": loader}


def _capture(components: dict[str, Any], *, role: Any, epoch: int, payload_kind: Any = "full") -> dict[str, Any]:
    """Return a checkpoint captured at the end of ``epoch``, whose best is its own validation, with adapter state 3."""
    return _checkpoints.make_checkpoint(
        role=role,
        payload_kind=payload_kind,
        identity=_identity(),
        completed_epoch=epoch,
        global_step=1,
        scheduler=None,
        best_metric=0.5,
        best_epoch=epoch,
        objective_history=[{"point": epoch, "epoch": epoch, "objective_id": "mse", "value": 0.5, "bound_violations": {}}],
        runtime_device=torch.device("cpu"),
        training_work={"optimizer_steps": 1, "gradient_predictions": 2, "units": 2, "update_distinct_cases": 2},
        budget=_budget(epoch),
        adapter=_Adapter(3),
        **components,
    )


def _weights(components: dict[str, Any]) -> list[float]:
    """Return every model weight."""
    return torch.cat([value.flatten() for value in components["model"].state_dict().values()]).tolist()


def _sampler_state(components: dict[str, Any]) -> dict[str, Any]:
    """Return the persisted state of the unit sampler."""
    return components["train_loader"].batch_sampler.state_dict()


def test_restore_continues_the_saved_common_and_adapter_state_exactly() -> None:
    """Restore the budget, adapter, model and unit sampler exactly as they were saved."""
    source, target = _components(10, epochs=1), _components(20)
    adapter, budget = _Adapter(9), _budget()
    _checkpoints.restore_checkpoint(
        _capture(source, role="last", epoch=1),
        expected_identity=_identity(),
        scheduler=None,
        budget=budget,
        adapter=adapter,
        adapter_expected=True,
        **target,
    )
    assert budget.state_dict() == _budget(1).state_dict()
    assert adapter.value == 3
    assert _weights(target) == _weights(source)
    assert str(_sampler_state(target)) == str(_sampler_state(source))


def test_handoff_restore_preserves_the_complete_common_state_and_starts_a_fresh_order() -> None:
    """Continue the teacher's weights, optimizer, loss and generator stream in a fresh epoch order."""
    source, target = _components(30, epochs=2), _components(40)
    _checkpoints.restore_handoff_checkpoint(_capture(source, role="best", epoch=2), expected_source_identity=_identity(), **target)

    assert _weights(target) == _weights(source)
    assert str(target["optimizer"].state_dict()) == str(source["optimizer"].state_dict())
    assert target["loss"].value == source["loss"].value
    # The continuation adopts only the teacher's generator stream; its own order starts at a fresh epoch.
    state = _sampler_state(target)
    assert state["generator_state"] == _sampler_state(source)["generator_state"]
    assert (state["epoch"], state["permutation"], state["cursor"]) == (-1, [], 0)


def test_a_handoff_that_cannot_continue_its_teacher_is_refused_before_any_change(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Refuse a best without continuation state, one with A0's schedule, and a teacher of another library version or container.

    The handoff runs only where the teacher was produced, so another runtime is the training environment's error, which a
    rerun in the producing environment passes.
    """
    source, target, identity = _components(30, epochs=1), _components(40), _identity()
    payload, before = _capture(source, role="best", epoch=1), _weights(target)
    # A best never carries schedule state, so a continuation cannot inherit A0's schedule.
    assert payload["scheduler_state_dict"] is None

    def refuse(refused: dict[str, Any], match: str, error: type[Exception] = ValueError) -> None:
        with pytest.raises(error, match=match):
            _checkpoints.restore_handoff_checkpoint(refused, expected_source_identity=identity, **target)
        assert _weights(target) == before

    refuse(_capture(source, role="best", epoch=1, payload_kind="evaluation"), "payload_kind mismatch: expected 'full', got 'evaluation'")
    refuse({**payload, "scheduler_state_dict": {"kind": "cosine", "start_rate": 1.0e-3}}, "schedule state")
    for key, value in (("numpy", "different-producing-runtime"), ("sif_sha256", "a" * 64)):
        runtime = {**identity["numerical_environment"], key: value}
        monkeypatch.setattr(_checkpoints, "numerical_environment_identity", lambda runtime=runtime: runtime)
        refuse(payload, f"differs in {key}", _checkpoints.ResumeEnvironmentError)
