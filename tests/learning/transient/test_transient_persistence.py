"""Protect the checkpoint restore of a run with a transient adapter.

Responsibilities:
  - Check the exact restore of the common and the adapter's continuation state

Design principles:
  - Compact CPU components whose complete state is comparable by value

This module does NOT:
  - Test refused payloads, the best checkpoint or the epoch history, which the shared checkpoint and training-history tests cover
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch
from support.synthetic_task import UnitItems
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


def _budget(point: int = 0) -> learning.training.budget.TrainingBudget:
    """Return a 10-unit budget, validated at the given point with deterministic clock seconds."""
    budget = learning.training.budget.TrainingBudget(unit="units", total=10)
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
    loader = DataLoader(UnitItems(TensorDataset(torch.ones(4, 2), torch.zeros(4, 1))), batch_sampler=sampler)
    for epoch in range(epochs):
        sampler.begin_epoch(epoch)
        for group, (x, y) in zip(sampler.groups(4), loader, strict=True):
            optimizer.zero_grad(set_to_none=True)
            torch.mean((model(x) - y).square()).backward()
            optimizer.step()
            sampler.advance(group)
    return {"model": model, "optimizer": optimizer, "loss": _StatefulLoss(float(seed)), "train_loader": loader}


def _capture(components: dict[str, Any], *, epoch: int) -> dict[str, Any]:
    """Return a last checkpoint captured at the end of ``epoch``, whose best is its own validation, with adapter state 3."""
    return _checkpoints.make_checkpoint(
        role="last",
        identity=_identity(),
        completed_epoch=epoch,
        epoch_ended=True,
        global_step=1,
        scheduler=None,
        best_metric=0.5,
        best_epoch=epoch,
        objective_history=[{"point": epoch, "epoch": epoch, "objective_id": "mse", "value": 0.5, "bound_violations": {}}],
        runtime_device=torch.device("cpu"),
        training_work={"optimizer_steps": 1, "gradient_predictions": 2, "forward_transitions": 2, "units": 2, "update_distinct_cases": 2},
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
        _capture(source, epoch=1),
        expected_identity=_identity(),
        scheduler=None,
        budget=budget,
        adapter=adapter,
        **target,
    )
    assert budget.state_dict() == _budget(1).state_dict()
    assert adapter.value == 3
    assert _weights(target) == _weights(source)
    assert str(_sampler_state(target)) == str(_sampler_state(source))
