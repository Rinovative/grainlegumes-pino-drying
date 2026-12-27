"""Protect explicit matched branches, supervised-transition budgets and receipts, and exact cursor resume.

Responsibilities:
  - Check matched branches, receipts bound by their digest, exact group cursors and caps
  - Check B's K x N and A1's receipt budgets, and the one GPU model of a B/A1 pair, also for a resumed B
  - Check that a plan trains A1 on the receipt B published with its finished status, that its rerun trains only what is
    unfinished or changed, and that an A1 without a finished B is refused, naming B's step
  - Check that a failed checkpoint write, also one torch reports from inside its archive, keeps the last checkpoint intact
    and continues from it
  - Check that A1 cuts its last group to commit exactly B's transitions and validates at exactly the points B reached,
    also after a resume inside its stretch, and that only an A1 finishes with a replay
  - Check terminal group cursors, the history count of a divergence inside an epoch, and finalize-only terminal resume
  - Check that a stretch without a committed step adds no point to the tracked step history
  - Check that only the matched A0 best keeps training state, and partial-epoch evaluation bests

Design principles:
  - Committed compute and unconsumed samples determine restart boundaries

This module does NOT:
  - Choose scientific budget targets or run production matched experiments
"""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from support import configs, run_state
from torch.optim.sgd import SGD
from torch.utils.data import DataLoader, TensorDataset

from src import common, datasets
from src.experiments import experiments_matched_budget as budget
from src.experiments import experiments_run as run_service
from src.experiments import experiments_run_identity as identity
from src.experiments.cli import cli_train
from src.learning.training import learning_training_adapter as adapter_contract
from src.learning.training import learning_training_budget as stage_budget
from src.learning.training import learning_training_checkpoint as checkpoint_service
from src.learning.training import learning_training_history as epoch_history
from src.learning.training import learning_training_loop as loop
from src.learning.transient.learning_transient_handoff import HANDOFF_DIRECTORY

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        self.value += 0.25
        return self.value


def _train_loader(values: TensorDataset, *, seed: int, unit_kind: datasets.runtime.units.UnitKind = "trajectory", k: int = 1) -> DataLoader[Any]:
    """Return a loader of ``k``-unit updates (single-unit by default) driven by its unit sampler."""
    units = datasets.runtime.units
    sampler = units.UnitSampler(
        unit_kind=unit_kind, cases=range(len(values)), keys=None, units_per_update=k, memory_batch=1, seed=seed, full_set_transitions=len(values)
    )
    return DataLoader(values, batch_sampler=sampler)


class _Adapter:
    """Compute one squared-output unit loss and count the committed optimizer groups."""

    def __init__(self) -> None:
        self.groups = 0
        self.samples: list[int] = []

    def begin_group(self, group: datasets.runtime.units.UnitGroup, *, progress: float) -> None:
        del group
        assert 0.0 <= progress <= 1.0

    def unit_losses(
        self, model: torch.nn.Module, raw_batch: tuple[torch.Tensor], loss: torch.nn.Module, *, positions: tuple[int, ...]
    ) -> Iterator[adapter_contract.UnitLosses]:
        del loss
        batch = raw_batch[0]
        self.samples.append(int(batch[0, 0].item()))
        value = model(batch).square().flatten(1).mean(dim=1)
        yield adapter_contract.UnitLosses(components={"total": value}, supervised_transitions=len(positions), forward_transitions=len(positions))

    def record_optimizer_work(self, work: Any) -> None:
        assert work.microbatches > 0
        self.groups += 1


class _FailingAdapter(_Adapter):
    """Fail in the second microbatch of a group, after the first one went through forward and backward."""

    def __init__(self, error: type[Exception] = RuntimeError) -> None:
        super().__init__()
        self.error = error

    def unit_losses(
        self, model: torch.nn.Module, raw_batch: tuple[torch.Tensor], loss: torch.nn.Module, *, positions: tuple[int, ...]
    ) -> Iterator[adapter_contract.UnitLosses]:
        if self.samples:
            message = "synthetic failure in the second microbatch"
            raise self.error(message)
        yield from super().unit_losses(model, raw_batch, loss, positions=positions)


class _LoopAdapter(_Adapter):
    """Persist enough fake adapter state to exercise the real matched loop; the loop owns the stage budget."""

    # The model step in hours of every validation row, the hourly step of _matched_loop_config.
    step_h = 1.0

    def prepare_batch(self, raw: tuple[torch.Tensor], *, device: torch.device, training: bool) -> torch.Tensor:
        del training
        return raw[0].to(device)

    def state_dict(self) -> dict[str, Any]:
        return {"groups": self.groups}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.groups = state["groups"]

    def telemetry_state(self) -> dict[str, float]:
        return {"groups": float(self.groups)}

    def record_validation_work(self, seconds: float) -> None:
        del seconds

    def record_within_budget_evaluation(self, metric: float, *, epoch_index: int) -> None:
        assert metric >= 0
        assert epoch_index >= 0

    def evaluation_step(self, model: torch.nn.Module, batch: torch.Tensor) -> adapter_contract.AdapterEvaluationViews:
        prediction = model(batch).reshape(-1, 1, 1, 1, 1)
        target = torch.zeros_like(prediction)
        return adapter_contract.AdapterEvaluationViews(
            physical_prediction=prediction,
            physical_target=target,
            one_step_physical_prediction=prediction,
            sample_count=len(batch),
            processed_target_transitions=len(batch),
            case_complete=torch.ones(len(batch), dtype=torch.bool),
            bound_violations={},
            time_steps_h=(self.step_h,) * len(batch),
        )


class _WindowedLoopAdapter(_LoopAdapter):
    """Train each trajectory as two windows within its one update, as for RNO trajectories."""

    def unit_losses(
        self, model: torch.nn.Module, raw_batch: tuple[torch.Tensor], loss: torch.nn.Module, *, positions: tuple[int, ...]
    ) -> Iterator[adapter_contract.UnitLosses]:
        del loss
        for _window in range(2):
            value = 0.5 * model(raw_batch[0]).square().flatten(1).mean(dim=1)
            yield adapter_contract.UnitLosses(components={"total": value}, supervised_transitions=len(positions), forward_transitions=len(positions))


class _DivergingLoopAdapter(_LoopAdapter):
    """Diverge in the second update group, after the first one committed."""

    def unit_losses(
        self, model: torch.nn.Module, raw_batch: tuple[torch.Tensor], loss: torch.nn.Module, *, positions: tuple[int, ...]
    ) -> Iterator[adapter_contract.UnitLosses]:
        if self.samples:
            message = "synthetic non-finite loss"
            raise FloatingPointError(message)
        yield from super().unit_losses(model, raw_batch, loss, positions=positions)


class _ScaledMSELoss(torch.nn.MSELoss):
    """Accept the run's Train scaling binding without using it."""

    def set_scaling(self, scaling: object) -> None:
        del scaling


class _Metric:
    id = "mse"

    def reset(self) -> None:
        self.values: list[float] = []

    def update(self, pred: torch.Tensor, target: torch.Tensor, *, batch_index: int) -> None:
        del batch_index
        self.values.extend((pred - target).square().flatten().tolist())

    def compute(self) -> float:
        return sum(self.values) / len(self.values)

    def components(self) -> dict[str, float]:
        return {}


def _loop_identity() -> dict[str, Any]:
    def digest(name: str) -> str:
        return hashlib.sha256(name.encode()).hexdigest()

    objective = {"id": "mse", "kind": "mse", "space": "normalized", "fields": ["state"], "reduction": "element_mean", "direction": "minimize"}
    return {
        "identity_contract_sha256": checkpoint_service.TRAINING_IDENTITY_CONTRACT_DIGEST,
        "task": "transient_drying",
        "task_contract_digest": digest("task"),
        "effective_config_digest": digest("config"),
        "dataset_ids": {"train": "synthetic-train", "material_ood": "synthetic-material-ood", "parameter_ood": "synthetic-parameter-ood"},
        "dataset_fingerprints": {"train": digest("train"), "material_ood": digest("material-ood"), "parameter_ood": digest("parameter-ood")},
        "split_contract_digest": digest("split"),
        "split_membership_digests": {
            "train": digest("train-membership"),
            "validation": digest("validation-membership"),
            "id_test": digest("id-membership"),
            "material_ood": digest("material-ood-membership"),
            "parameter_ood": digest("parameter-ood-membership"),
        },
        "normalizer_sha256": digest("normalizer"),
        "numerical_environment": checkpoint_service.numerical_environment_identity(),
        "objective": objective,
    }


def test_cli_stage_parser_rejects_duplicates_and_preserves_canonical_order() -> None:
    assert cli_train._parse_stage_selection("a1,a0") == ("a0", "a1")
    assert cli_train._parse_stage_selection("all") is None
    with pytest.raises(ValueError, match="distinct"):
        cli_train._parse_stage_selection("a0,a0")
    with pytest.raises(ValueError, match="distinct"):
        cli_train._parse_stage_selection("a2")


# The one GPU model of these synthetic B/A1 pairs.
_PAIR_GPU = {"device_type": "cuda", "cuda_device_name": "NVIDIA RTX 6000 Ada Generation"}


def _b_end(*, spent: int, outcome: str = "completed", eligible: bool = True, **summary: Any) -> tuple[stage_budget.StageBudget, dict[str, Any]]:
    """Return a B's terminal budget of 20 transitions and what its terminal summary records for its receipt, updated by ``summary``."""
    terminal_budget = stage_budget.StageBudget(unit="supervised_transitions", total=20)
    if spent:
        terminal_budget.record_group(units=3, supervised_transitions=spent, train_seconds=0.5)
        terminal_budget.record_validation()
    return terminal_budget, {
        "runtime_sessions": [dict(_PAIR_GPU)],
        "training_outcome": {
            "status": outcome,
            "budget_progress": terminal_budget.progress,
            "eligible_points": int(eligible),
            "divergence": "loss is non-finite" if outcome == "diverged" else None,
        },
        "terminal_controller": {"post_handoff_optimizer_steps": 3 if spent else 0},
        "completed_epoch": 2 if spent else 0,
        "terminal_epoch": 2 if spent else 0,
        "best_epoch": 1 if eligible else None,
        "best_metric": 0.5 if eligible else None,
        **({"best_checkpoint_sha256": "c" * 64} if eligible else {}),
        "last_checkpoint_sha256": "d" * 64 if spent else None,
        **summary,
    }


def _receipt(**end: Any) -> dict[str, Any]:
    """Return the receipt of a hand-made B end (:func:`_b_end`) whose one validation lies at its terminal spend."""
    terminal_budget, summary = _b_end(**end)
    spent = terminal_budget.supervised_transitions
    return budget.build_b_receipt(
        parent_identity_sha256="a" * 64,
        a0_handoff_sha256="b" * 64,
        b_config=configs.resolve_plan(configs.transient_matched_config()).b,
        b_summary=summary,
        budget=terminal_budget,
        validations=[{"validation/point": float(terminal_budget.validated_point), "budget/supervised_transitions": float(spent)}] if spent else [],
    )


def _tree(root: Path) -> dict[Path, bytes | None]:
    """Return every directory and file below ``root`` with each file's bytes, so a check can show that nothing was written."""
    return {path: path.read_bytes() if path.is_file() else None for path in sorted(root.rglob("*"))}


@pytest.mark.parametrize(
    ("outcome", "eligible", "spent"),
    [("diverged", True, 6), ("diverged", False, 6), ("no_eligible_checkpoint", False, 21), ("diverged", False, 0)],
    ids=("diverged-with-best", "diverged-without-best", "no-eligible-checkpoint", "diverged-in-first-group"),
)
def test_receipt_records_b_actual_transitions_and_end_status_for_every_end_of_b(outcome: str, eligible: bool, spent: int) -> None:
    """B diverging at 30 % of its budget, in its first group, or ending without an eligible checkpoint still gives A1 its transitions."""
    receipt = _receipt(spent=spent, outcome=outcome, eligible=eligible)

    assert (receipt["budget_unit"], receipt["supervised_transitions"]) == ("supervised_transitions", spent)
    assert (receipt["train_seconds"], receipt["device"]) == (0.5 if spent else 0.0, _PAIR_GPU)
    assert receipt["b_status"] == outcome
    assert (receipt["b_budget_total"], receipt["b_budget_progress"]) == (20, pytest.approx(min(1.0, spent / 20)))
    assert (receipt["b_eligible_points"], receipt["b_validations"]) == (int(eligible), [[min(20, spent), spent]] if spent else [])
    assert (receipt["best_checkpoint_sha256"] is not None) is eligible
    assert (receipt["last_checkpoint_sha256"] is not None) is (spent > 0)
    assert budget.validate_b_receipt(receipt) == receipt
    # A1's budget is exactly B's actual transitions, whatever its own Train set; zero is a budget complete from the start.
    plan = configs.resolve_plan(configs.transient_matched_config())
    a1_budget = run_service._stage_budget(plan.a1, training_units={"full_set_transitions": 999, "units_per_update": 2}, matched_receipt=receipt)
    assert (a1_budget.unit, a1_budget.total, a1_budget.replay) == ("supervised_transitions", spent, receipt["b_validations"])
    assert a1_budget.complete is (spent == 0)


def test_a_receipt_is_admitted_only_with_its_digest_and_for_its_own_parent_and_a0(tmp_path: Path) -> None:
    """The digest binds every field, so an altered receipt never becomes A1's budget, and neither does one of another parent."""
    receipt = _receipt(spent=21)
    path = budget.publish_b_receipt(tmp_path, receipt)
    named = {"parent_identity_sha256": "a" * 64, "a0_handoff_sha256": "b" * 64, "b_run_name": receipt["b_run_name"]}

    assert budget.load_b_receipt(path, **named) == receipt
    for other in ("parent_identity_sha256", "a0_handoff_sha256"):
        with pytest.raises(ValueError, match="selected A0/B"):
            budget.load_b_receipt(path, **{**named, other: "e" * 64})
    budget.publish_b_receipt(tmp_path, {**receipt, "supervised_transitions": 22})
    with pytest.raises(ValueError, match="digest mismatch"):
        budget.load_b_receipt(path, **named)


def test_a_b_a1_pair_trains_on_one_gpu_model_while_a0_may_use_any() -> None:
    """
    A1 runs on its receipt's GPU model and a resumed B on its first attempt's; a fresh B and every A0 bind none.

    The receipt names one model only: a B whose attempts ran on several is refused before its receipt exists, and so is
    a B continuation, which has a checkpoint, without any recorded attempt.
    """
    other_gpu = {"device_type": "cuda", "cuda_device_name": "NVIDIA RTX A6000"}

    def on(device: dict[str, Any]) -> Any:
        return SimpleNamespace(as_dict=lambda: {**device, "cuda_index": 1})

    plan = configs.resolve_plan(configs.transient_matched_config())
    receipt = _receipt(spent=21)
    run_service._require_pair_device(plan.a1, on(_PAIR_GPU), sessions=[], matched_receipt=receipt)
    run_service._require_pair_device(plan.b, on(other_gpu), sessions=None, matched_receipt=None)
    with pytest.raises(ValueError, match="no runtime session"):
        run_service._require_pair_device(plan.b, on(_PAIR_GPU), sessions=[], matched_receipt=None)
    run_service._require_pair_device(plan.b, on(_PAIR_GPU), sessions=[{**_PAIR_GPU, "cuda_index": 0}], matched_receipt=None)
    run_service._require_pair_device(plan.a0, on(other_gpu), sessions=[dict(_PAIR_GPU)], matched_receipt=None)
    for config, sessions, matched in ((plan.a1, [], receipt), (plan.b, [dict(_PAIR_GPU)], None)):
        with pytest.raises(run_service.RunLifecycleError, match="one GPU model"):
            run_service._require_pair_device(config, on(other_gpu), sessions=sessions, matched_receipt=matched)
    with pytest.raises(run_service.RunLifecycleError, match="receipt"):
        run_service._require_pair_device(plan.a1, on(_PAIR_GPU), sessions=[], matched_receipt=None)
    with pytest.raises(ValueError, match="several devices"):
        budget.pair_device([dict(_PAIR_GPU), other_gpu])


def _fake_attempts(monkeypatch: pytest.MonkeyPatch, ends: dict[str, tuple[str, bool]] | None = None) -> list[tuple[str, dict[str, Any] | None]]:
    """
    Replace every stage's attempt by one that ends finished at once and return the trained stages with the receipt each got.

    ``ends`` names a stage's training outcome and whether it has an eligible checkpoint, completed with one by default; an
    outcome ``failed`` raises once, like a failed attempt. Allocation, admission, the finished status and B's receipt are
    real; the checkpoints that the finished-run admission and A0's branch-point gate would read are not.
    """
    trained: list[tuple[str, dict[str, Any] | None]] = []
    ends = dict(ends or {})

    def attempt(
        config: dict[str, Any],
        *,
        run_dir: Path,
        matched_receipt: dict[str, Any] | None,
        b_receipt_binding: dict[str, str] | None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        name = config["training"]["comparison_arm"]
        trained.append((name, matched_receipt))
        run_service.transition_run_status(run_dir, "running")
        outcome, eligible = ends.get(name, ("completed", True))
        if outcome == "failed":
            del ends[name]
            run_service.transition_run_status(run_dir, "failed")
            message = f"synthetic {name} failure"
            raise RuntimeError(message)
        if name == "a0":
            common.serialization.atomic_write_json(run_dir / HANDOFF_DIRECTORY / "manifest.json", {})
        cpu = {"device_type": "cpu", "cuda_device_name": None}
        terminal_budget, summary = _b_end(spent=6 if outcome == "diverged" else 21, outcome=outcome, eligible=eligible, runtime_sessions=[cpu])
        validation = {"validation/point": float(terminal_budget.validated_point), "budget/supervised_transitions": 21.0}
        common.serialization.atomic_write_json(epoch_history.history_path(run_dir), {"epochs": [], "validations": [validation]})
        status: Any = "completed" if eligible else "unsuccessful"
        run_service._end_run(run_dir, status, summary, config=config, budget=terminal_budget, b_receipt_binding=b_receipt_binding)
        return {"status": outcome, **{key: summary[key] for key in ("training_outcome", "best_epoch", "best_metric")}}

    monkeypatch.setattr(run_service, "_execute_prepared_run_locked", attempt)
    monkeypatch.setattr(run_service, "validate_finished_run", lambda run_dir: {"summary": run_service.read_run_summary(run_dir)})
    monkeypatch.setattr(run_service, "_validate_reusable_stage_a", lambda *_args, **_kwargs: None)
    return trained


def test_a_plan_trains_a1_on_the_receipt_b_published_and_its_rerun_trains_only_what_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    B publishes its receipt with its finished status, and A1 trains on exactly it.

    A rerun reports all three stages finished. The plan with another k for A1 trains one more A1 beside the first; its A0
    and B are the finished ones, and B's leaf stays as it is.
    """
    config_path = configs.write_config(tmp_path, configs.transient_matched_config(), canonical_root=tmp_path)
    trained = _fake_attempts(monkeypatch)

    runs = run_service.run_experiment(config_path)["stage_runs"]
    published = json.loads((runs["b"] / budget.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert budget.validate_b_receipt(published)["b_validations"] == [[20, 21]]
    assert trained == [("a0", None), ("b", None), ("a1", published)]
    before = _tree(runs["b"])

    rerun = run_service.run_experiment(config_path)
    assert all(outcome["already_complete"] for outcome in rerun["stage_outcomes"].values())
    raw = configs.transient_matched_config()
    raw["training"]["a1"]["units_per_update"] = 8
    assert configs.write_config(tmp_path, raw, canonical_root=tmp_path) == config_path
    own = run_service.run_experiment(config_path)

    assert own["stage_runs"] == {**runs, "a1": runs["a1"].with_name("a1k-8")}
    assert trained[3:] == [("a1", published)]
    assert _tree(runs["b"]) == before


def test_an_a1_plan_without_a_finished_b_is_refused_naming_bs_step_and_starts_no_a1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An A1-only plan whose B never started or failed is refused, naming B's step; the whole plan then trains B anew, and A1 on its receipt."""
    config_path = configs.write_config(tmp_path, configs.transient_matched_config(), canonical_root=tmp_path)
    trained = _fake_attempts(monkeypatch, {"b": ("failed", False)})
    run_service.run_experiment(config_path, train_stages=("a0",))
    with pytest.raises(run_service.RunLifecycleError, match="'not started'; run its plan with --train-stages b first"):
        run_service.run_experiment(config_path, train_stages=("a1",))
    with pytest.raises(RuntimeError, match="synthetic b failure"):
        run_service.run_experiment(config_path)

    with pytest.raises(run_service.RunLifecycleError, match="--train-stages b first"):
        run_service.run_experiment(config_path, train_stages=("a1",))
    assert [name for name, _receipt in trained] == ["a0", "b"]
    outcome = run_service.run_experiment(config_path)
    assert [name for name, _receipt in trained] == ["a0", "b", "b", "a1"]
    assert outcome["stage_outcomes"]["a0"]["already_complete"] is True


def test_a_resumed_b_on_another_gpu_model_is_refused_unchanged() -> None:
    """A resumed B is checked against its first attempt's GPU model before anything in it changes."""
    plan = configs.resolve_plan(configs.transient_matched_config())
    run_dir = run_service.prepare_fresh_run(plan.b)
    # Placeholder resume files: the admission requires them to exist and refuses the device before it reads them.
    for path in (common.paths.resolve_split_indices_path(run_dir), common.paths.resolve_normalizer_path(run_dir), run_dir / "last_checkpoint.pt"):
        path.touch()
    attempt = dict.fromkeys(run_service._ATTEMPT_KEYS)
    summary = {**run_service.read_run_summary(run_dir), "status": "interrupted", "runtime_sessions": [{**_PAIR_GPU, "attempt": attempt}]}
    common.serialization.atomic_write_json(common.paths.resolve_run_summary_path(run_dir), summary)

    before = _tree(run_dir)

    with pytest.raises(run_service.RunLifecycleError, match="one GPU model"):
        run_service._run_resolved_experiment(dict(plan.b), config_path="b.yaml", resume=run_dir)
    assert _tree(run_dir) == before


def test_each_stage_starts_its_own_budget_a0_in_full_set_units_b_in_k_times_n_a1_in_the_receipt_transitions() -> None:
    """
    A0 converts its K budget epochs at the full Train set's units, B the same K at its N transitions, A1 takes B's receipt.

    With unequal trajectory lengths N is their sum, not units x rollout: 7 units of a Train set of 23
    transitions give A0 K x 7 units and B K x 23 transitions.
    """
    plan = configs.resolve_plan(configs.transient_matched_config())
    k = plan.a0["training"]["budget_epochs"]
    units = {"full_set_units": 7, "full_set_transitions": 23, "units_per_update": 2}
    a0 = run_service._stage_budget(plan.a0, training_units=units, matched_receipt=None)
    b = run_service._stage_budget(plan.b, training_units=units, matched_receipt=None)
    a1 = run_service._stage_budget(
        plan.a1,
        training_units=units,
        matched_receipt={
            "supervised_transitions": 31,
            "b_validations": [[20, 31]],
            "time_steps_h": [1.0],
            "model_inputs": plan.b["model_inputs"],
        },
    )

    assert (a0.unit, a0.total) == ("units", k * 7)
    assert (b.unit, b.total) == ("supervised_transitions", k * 23)
    assert (a1.unit, a1.total, a1.replay) == ("supervised_transitions", 31, [[20, 31]])
    with pytest.raises(run_service.RunLifecycleError, match="receipt"):
        run_service._stage_budget(plan.a1, training_units=units, matched_receipt=None)
    with pytest.raises(run_service.RunLifecycleError, match="full Train set count"):
        run_service._stage_budget(plan.b, training_units={"full_set_units": 7}, matched_receipt=None)


@pytest.mark.parametrize(
    ("change", "units_per_update", "match"),
    [
        ({"time_steps_h": [0.5, 1.0]}, 8, r"model steps \[0\.5, 1\.0\] h"),
        ({"model_inputs": {"pressure": True, "equilibrium_distance": False, "kinetics": "rates"}}, 8, "network inputs .*rates"),
        ({}, 2, "updates of 2 units"),
    ],
    ids=["model-steps", "network-inputs", "another-k"],
)
def test_a1_spends_only_a_receipt_of_its_own_steps_and_inputs_in_updates_of_its_own_k(
    change: dict[str, Any], units_per_update: int, match: str
) -> None:
    """B's transitions and replay are A1's budget whatever A1's k; other model steps, network inputs or another counted k budget no A1."""
    raw = configs.transient_matched_config()
    raw["training"]["a1"]["units_per_update"] = 8
    a1 = configs.resolve_plan(raw).a1
    receipt = _receipt(spent=6, outcome="diverged")

    own = run_service._stage_budget(a1, training_units={"units_per_update": 8}, matched_receipt=receipt)
    assert (own.unit, own.total, own.replay) == ("supervised_transitions", 6, [[6, 6]])
    with pytest.raises(run_service.RunLifecycleError, match=match):
        run_service._stage_budget(a1, training_units={"units_per_update": units_per_update}, matched_receipt={**receipt, **change})


@pytest.mark.parametrize(("a1_end", "expected_exit"), [(("no_eligible_checkpoint", False), 2), (("diverged", True), 0)])
def test_the_exit_code_follows_the_terminal_stage_of_a_matched_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, a1_end: tuple[str, bool], expected_exit: int
) -> None:
    """A final A1 without an eligible checkpoint exits 2 even without artifacts; a diverged A1 with a result exits 0."""
    config_path = configs.write_config(tmp_path, configs.transient_matched_config(), canonical_root=tmp_path)
    _fake_attempts(monkeypatch, {"a1": a1_end})

    assert cli_train.main([str(config_path)]) == expected_exit


def test_a_diverged_a0_with_an_eligible_checkpoint_is_the_branch_point_of_b_and_a1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A0 diverged at 30 % of its budget with its best eligible checkpoint: B and A1 train, and A0's stage line keeps its divergence visible."""
    config_path = configs.write_config(tmp_path, configs.transient_matched_config(), canonical_root=tmp_path)
    trained = _fake_attempts(monkeypatch, {"a0": ("diverged", True)})

    assert cli_train.main([str(config_path)]) == 0
    assert [name for name, _receipt in trained] == ["a0", "b", "a1"]
    out = capsys.readouterr().out
    assert "Training status: completed" in out
    assert re.search(r"Stage a0 run directory: .* \| diverged at 30\.0 % of the budget", out)


@pytest.mark.parametrize("a0_status", ["diverged", "no_eligible_checkpoint"])
def test_an_a0_without_an_eligible_checkpoint_stops_the_plan_with_its_own_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, a0_status: str
) -> None:
    """A0 without an eligible checkpoint is no branch point: B and A1 never start, and the command, also rerun, exits 2."""
    config_path = configs.write_config(tmp_path, configs.transient_matched_config(), canonical_root=tmp_path)
    trained = _fake_attempts(monkeypatch, {"a0": (a0_status, False)})

    outcome = run_service.run_experiment(config_path)

    assert (tuple(outcome["stage_outcomes"]), outcome["training_status"], outcome["unrun_stages"]) == (("a0",), a0_status, ("b", "a1"))
    assert cli_train.main([str(config_path)]) == 2
    assert [name for name, _receipt in trained] == ["a0"]


def test_short_last_group_commits_once_and_excludes_loader_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two units under k = 3 form one short group of two microbatches: two transitions committed, its seconds without both loads."""
    monkeypatch.setattr(loop.time, "perf_counter", _Clock())
    dataset = TensorDataset(torch.arange(2, dtype=torch.float32).reshape(-1, 1))
    sampler = datasets.runtime.units.UnitSampler(
        unit_kind="window", cases=(0, 1), keys=None, units_per_update=3, memory_batch=1, seed=15, full_set_transitions=2
    )
    loader = DataLoader(dataset, batch_sampler=sampler)
    sampler.begin_epoch(0)
    model = torch.nn.Linear(1, 1)
    optimizer = SGD(model.parameters(), lr=0.001)
    adapter = _LoopAdapter()
    transition_budget = stage_budget.StageBudget(unit="supervised_transitions", total=100)
    result = loop.train_update_groups(
        model, loader, optimizer, torch.nn.MSELoss(), torch.device("cpu"), adapter, budget=transition_budget, adapter=adapter
    )
    assert result["optimizer_steps"] == 1
    assert result["train/last_group_units"] == 2
    assert sampler.cursor == 2
    assert (transition_budget.units, transition_budget.supervised_transitions) == (2, 2)
    # Clock reads of 0.25 each: the group starts at read 2 (0.5) and ends after its step at read 7 (1.75), less two loads of 0.25.
    assert transition_budget.train_seconds == pytest.approx(1.75 - 0.5 - 0.5)


@pytest.mark.parametrize("error", [RuntimeError, FloatingPointError])
def test_a_group_an_exception_or_a_divergence_ends_is_never_committed(error: type[Exception]) -> None:
    """A group that fails in its second microbatch leaves the budget, its optimisation seconds included, and the sampler unchanged."""
    dataset = TensorDataset(torch.arange(3, dtype=torch.float32).reshape(-1, 1))
    sampler = datasets.runtime.units.UnitSampler(
        unit_kind="window", cases=(0, 1, 2), keys=None, units_per_update=3, memory_batch=1, seed=15, full_set_transitions=3
    )
    loader = DataLoader(dataset, batch_sampler=sampler)
    sampler.begin_epoch(0)
    model = torch.nn.Linear(1, 1)
    budget = stage_budget.StageBudget(unit="supervised_transitions", total=100)

    def train() -> dict[str, Any]:
        return loop.train_update_groups(
            model,
            loader,
            SGD(model.parameters(), lr=0.001),
            torch.nn.MSELoss(),
            torch.device("cpu"),
            _FailingAdapter(error),
            budget=budget,
        )

    if error is FloatingPointError:
        # A divergence ends the stretch without raising; its group is attempted, never committed.
        result = train()
        assert result["divergence"] == "synthetic failure in the second microbatch"
        assert result["optimizer_steps"] == 0
    else:
        with pytest.raises(RuntimeError, match="second microbatch"):
            train()

    assert (budget.train_seconds, budget.units, budget.supervised_transitions, sampler.cursor) == (0.0, 0, 0, 0)


def _record_history(events: list[tuple[str, int]]) -> Callable[[int, dict[str, float] | None, dict[str, float] | None], None]:
    """Record the loop's history writes in their order: a validation record by its point, then an epoch record by its epoch."""

    def record(epoch: int, training: dict[str, float] | None, validation: dict[str, float] | None) -> None:
        if validation is not None:
            events.append(("validation", int(validation["validation/point"])))
        if training is not None:
            events.append(("history", epoch))

    return record


def _matched_loop_config(arm: str, *, time_steps_h: tuple[float, ...] = (1.0,)) -> dict[str, Any]:
    """Return the resolved-config slice the matched training loop reads for one B or A1 stage."""
    return {
        "task": "transient_drying",
        "data": {"time_steps_h": list(time_steps_h)},
        "training": {"comparison_arm": arm, "matched_a1_b": {"role": arm}},
        "evaluation": {"objective": _loop_identity()["objective"]},
        "tracking": {"wandb": {"monitor": {"enabled": False, "max_cases": 1}}},
    }


def test_train_loop_interrupted_inside_an_epoch_resumes_same_epoch_then_selects_terminal_partial_a1(tmp_path: Path) -> None:
    """
    Interrupt an A1 inside its first epoch, then resume the same epoch on the same identity to its budget end.

    The budget of two supervised transitions puts point 10 after the first group, which validates and publishes
    best and last before its observers, where the interruption strikes; the resumed second
    group reaches point 20.
    """
    values = TensorDataset(torch.tensor([[1.0], [2.0], [3.0]]))
    config = _matched_loop_config("a1")
    identity = _loop_identity()
    events: list[tuple[str, int]] = []

    def observe(step: int, *, interrupt: bool) -> None:
        events.append(("observers", step))
        if interrupt:
            raise KeyboardInterrupt

    def run(*, resume: bool) -> dict[str, Any]:
        model = torch.nn.Linear(1, 1)
        with torch.no_grad():  # a fixed start: each group moves the output towards the zero target, so the terminal point is the best
            model.weight.fill_(1.0)
            model.bias.zero_()
        optimizer = SGD(model.parameters(), lr=0.001)
        train_loader = _train_loader(values, seed=21)
        eval_loader = DataLoader(values, batch_size=1, shuffle=False, num_workers=0)
        return (run_state.resume_training if resume else loop.train_loop)(
            config=config,
            device=torch.device("cpu"),
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            eval_loader=eval_loader,
            train_loss=torch.nn.MSELoss(),
            eval_metrics={"mse": _Metric()},
            save_dir=tmp_path,
            checkpoint_identity=identity,
            adapter=_LoopAdapter(),
            epoch_state_callback=_record_history(events),
            event_callback=lambda step, _metrics: observe(step, interrupt=not resume),
            budget=stage_budget.StageBudget(unit="supervised_transitions", total=2),
        )

    with pytest.raises(KeyboardInterrupt):
        run(resume=False)
    # Point 10 inside epoch 1 is recorded before its last and observers.
    assert events == [("validation", 10), ("observers", 1)]
    saved = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert (saved["train_sampler_state_dict"]["epoch"], saved["train_sampler_state_dict"]["cursor"], saved["next_epoch"]) == (0, 1, 1)
    # The interrupted partial epoch has no history record yet, so recovery replays it.
    assert checkpoint_service.recorded_history_epochs(saved) == 0
    second = run(resume=True)
    assert second["status"] == "completed"
    assert second["best_epoch"] == 1
    assert [(entry["point"], entry["epoch"]) for entry in second["objective_history"]] == [(10, 1), (20, 1)]
    # The budget end inside epoch 1 writes its validation and epoch records before the event observers.
    assert events == [("validation", 10), ("observers", 1), ("validation", 20), ("history", 1), ("observers", 2)]
    assert [entry["point"] for entry in saved["objective_history"]] == [10]
    terminal = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert terminal["train_sampler_state_dict"]["cursor"] == 2
    assert terminal["train_sampler_state_dict"]["size"] == 3
    assert checkpoint_service.recorded_history_epochs(terminal) == 1
    # The budget-ended partial-epoch A1 best keeps evaluation state at the epoch and step it was evaluated.
    best = checkpoint_service.load_checkpoint(
        tmp_path / "best_checkpoint.pt",
        expected_identity=identity,
        expected_role="best",
        payload_kind=checkpoint_service.best_payload_kind(config),
        scheduler_expected=False,
        require_best=True,
        adapter_expected=True,
    )
    assert best["payload_kind"] == "evaluation"
    assert {"next_epoch", "optimizer_state_dict", "train_sampler_state_dict"}.isdisjoint(best)
    assert (best["completed_epoch"], best["best_epoch"], best["global_step"]) == (1, 1, terminal["global_step"])


class _FullDiskStream:
    """Stand in for a checkpoint file whose third write, inside the archive torch writes, meets a full disk."""

    def __init__(self, stream: Any) -> None:
        self._stream, self._writes = stream, 0

    def write(self, data: Any) -> int:
        self._writes += 1
        if self._writes == 3:
            raise OSError(errno.ENOSPC, "No space left on device")
        return self._stream.write(data)

    def flush(self) -> None:
        self._stream.flush()


def test_a_failed_checkpoint_write_continues_from_the_intact_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A failed checkpoint write keeps the earlier last checkpoint, from which the run continues.

    The budget end at point 20 writes its history records, then publishes its new best and last. A disk that fills inside
    the archive torch writes, which torch reports as a ``RuntimeError`` whose context is that ``OSError``, keeps the pair of
    point 10; the resume admits the history records ahead of that last, truncates them and trains the event again to the
    budget end.
    """
    values = TensorDataset(torch.tensor([[1.0], [2.0], [3.0]]))
    config = _matched_loop_config("a1")
    identity = _loop_identity()
    binding = {"task": "transient_drying", "run_name": "a1", "checkpoint_identity": identity}
    last_path = tmp_path / "last_checkpoint.pt"
    save, torch_save = checkpoint_service.save_checkpoints, torch.save
    published: list[bytes] = []
    shots = ["archive"]  # one fault, in the second publication

    def recorded_publication(*publication: Any) -> None:
        save(*publication)
        published.append(last_path.read_bytes())

    def full_disk_in_the_archive(payload: Any, stream: Any, *args: Any, **kwargs: Any) -> None:
        if len(published) == 1 and shots:
            shots.pop()
            stream = _FullDiskStream(stream)
        torch_save(payload, stream, *args, **kwargs)

    def run(initial_history: dict[str, Any] | None = None) -> dict[str, Any]:
        model = torch.nn.Linear(1, 1)
        with torch.no_grad():  # a fixed start: each group moves the output towards the zero target, so the terminal point is the best
            model.weight.fill_(1.0)
            model.bias.zero_()
        return (loop.train_loop if initial_history is None else run_state.resume_training)(
            config=config,
            device=torch.device("cpu"),
            model=model,
            optimizer=SGD(model.parameters(), lr=0.001),
            train_loader=_train_loader(values, seed=21),
            eval_loader=DataLoader(values, batch_size=1, shuffle=False, num_workers=0),
            train_loss=torch.nn.MSELoss(),
            eval_metrics={"mse": _Metric()},
            save_dir=tmp_path,
            checkpoint_identity=identity,
            adapter=_LoopAdapter(),
            epoch_state_callback=epoch_history.make_epoch_state_callback(tmp_path, **binding, initial_history=initial_history),
            budget=stage_budget.StageBudget(unit="supervised_transitions", total=2),
        )

    monkeypatch.setattr(checkpoint_service, "save_checkpoints", recorded_publication)
    monkeypatch.setattr(torch, "save", full_disk_in_the_archive)
    with pytest.raises(OSError, match="No space left on device"):
        run()
    assert (shots, last_path.read_bytes()) == ([], published[0])
    last = torch.load(last_path, map_location="cpu", weights_only=False)
    counted = {
        "completed_epoch": checkpoint_service.recorded_history_epochs(last),
        "validations": last["objective_history"],
        "global_step": last["global_step"],
    }
    ahead = epoch_history.validate_resume_history(tmp_path, **binding, **counted)
    assert ([record["validation/point"] for record in ahead["validations"]], len(ahead["epochs"])) == ([10, 20], 1)
    reconciled = epoch_history.reconcile_history(tmp_path, **binding, **counted)
    assert ([record["validation/point"] for record in reconciled["validations"]], reconciled["epochs"]) == ([10], [])
    resumed = run(initial_history=reconciled)
    assert (resumed["status"], [entry["point"] for entry in resumed["objective_history"]]) == ("completed", [10, 20])


@pytest.mark.parametrize(("mode", "kind"), [("matched_a1_b", "full"), ("stage_a_only", "evaluation")])
def test_only_the_matched_a0_best_keeps_its_training_state_for_handoff(tmp_path: Path, mode: str, kind: str) -> None:
    """The matched A0 best is the teacher handoff source; a stage-A-only A0 never branches and keeps evaluation state."""
    values = TensorDataset(torch.tensor([[1.0], [2.0], [3.0]]))
    config = {
        "task": "transient_drying",
        "data": {"time_steps_h": [1.0]},
        "training": {"budget_epochs": 1, "comparison_arm": "a0", "stage_schedule": {"mode": mode}},
        "evaluation": {"objective": _loop_identity()["objective"]},
        "tracking": {"wandb": {"monitor": {"enabled": False, "max_cases": 1}}},
    }
    model = torch.nn.Linear(1, 1)
    optimizer = SGD(model.parameters(), lr=0.001, momentum=0.9)
    result = loop.train_loop(
        config=config,
        device=torch.device("cpu"),
        model=model,
        optimizer=optimizer,
        train_loader=_train_loader(values, seed=21),
        eval_loader=DataLoader(values, batch_size=1, shuffle=False, num_workers=0),
        train_loss=torch.nn.MSELoss(),
        eval_metrics={"mse": _Metric()},
        save_dir=tmp_path,
        checkpoint_identity=_loop_identity(),
        adapter=_LoopAdapter(),
        budget=stage_budget.StageBudget(unit="units", total=3),
    )

    assert result["status"] == "completed"
    assert result["global_step"] == 3
    best = torch.load(tmp_path / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    assert best["payload_kind"] == kind == checkpoint_service.best_payload_kind(config)
    assert checkpoint_service.is_teacher_handoff_source(config) is (kind == "full")
    assert ("optimizer_state_dict" in best) is (kind == "full")
    assert "adapter_state_dict" in best
    if kind == "full":
        target = torch.nn.Linear(1, 1)
        target_optimizer = SGD(target.parameters(), lr=0.001, momentum=0.9)
        checkpoint_service.restore_handoff_checkpoint(
            best,
            expected_source_identity=_loop_identity(),
            model=target,
            optimizer=target_optimizer,
            loss=torch.nn.MSELoss(),
            train_loader=_train_loader(values, seed=5),
        )
        assert all(torch.equal(value, best["model_state_dict"][name]) for name, value in target.state_dict().items())
        assert target_optimizer.state_dict()["state"] == best["optimizer_state_dict"]["state"]


def test_a_transition_budget_validates_at_its_points_inside_epochs_and_records_the_skipped_ones(tmp_path: Path) -> None:
    """
    A B budget of 4 supervised transitions: every one-transition group crosses five of the 20 points.

    Each group validates once, right after it, also inside an epoch of three groups; the
    other crossed points are recorded as skipped, and the fourth group ends the budget at point 20.
    """
    result, _model = _windowed_terminal_loop(tmp_path, resume=False, events=[], adapter=_LoopAdapter(), budget_transitions=4)

    assert result["status"] == "completed"
    assert [(entry["point"], entry["epoch"]) for entry in result["objective_history"]] == [(5, 1), (10, 1), (15, 1), (20, 2)]
    assert (result["budget"]["units"], result["budget"]["supervised_transitions"]) == (4, 4)
    assert result["budget"]["skipped_points"] == [point for point in range(1, 20) if point % 5]
    assert result["global_step"] == 4


class _DivergingAfterGroups(_LoopAdapter):
    """Diverge in the group after ``groups`` committed ones."""

    def __init__(self, groups: int) -> None:
        super().__init__()
        self.limit, self.begun = groups, 0

    def begin_group(self, group: datasets.runtime.units.UnitGroup, *, progress: float) -> None:
        super().begin_group(group, progress=progress)
        self.begun += 1

    def unit_losses(
        self, model: torch.nn.Module, raw_batch: tuple[torch.Tensor], loss: torch.nn.Module, *, positions: tuple[int, ...]
    ) -> Iterator[adapter_contract.UnitLosses]:
        if self.begun > self.limit:
            message = "synthetic non-finite loss"
            raise FloatingPointError(message)
        yield from super().unit_losses(model, raw_batch, loss, positions=positions)


def _matched_loop(
    run_dir: Path,
    arm: str,
    stage: stage_budget.StageBudget,
    *,
    k: int,
    adapter: _LoopAdapter | None = None,
    resume: bool = False,
    interrupt: bool = False,
) -> tuple[dict[str, Any], list[list[int]]]:
    """
    Train a B (window units) or A1 (transition units) in groups of ``k`` over ten one-transition units, writing its history.

    Returns the loop result and every validation's point and committed supervised transitions; ``interrupt`` raises
    KeyboardInterrupt in the observers of the first event, after its ``last`` was published.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    values = TensorDataset(torch.arange(1.0, 11.0).reshape(-1, 1))
    model = torch.nn.Linear(1, 1)
    validations: list[list[int]] = []

    def observe(_step: int, metrics: dict[str, float]) -> None:
        if "validation/point" in metrics:
            validations.append([int(metrics["validation/point"]), int(metrics["budget/supervised_transitions"])])
        if interrupt:
            raise KeyboardInterrupt

    result = (run_state.resume_training if resume else loop.train_loop)(
        config=_matched_loop_config(arm),
        device=torch.device("cpu"),
        model=model,
        optimizer=SGD(model.parameters(), lr=0.001),
        train_loader=_train_loader(values, seed=21, unit_kind="window" if arm == "b" else "transition", k=k),
        eval_loader=DataLoader(values, batch_size=1, shuffle=False, num_workers=0),
        train_loss=torch.nn.MSELoss(),
        eval_metrics={"mse": _Metric()},
        save_dir=run_dir,
        checkpoint_identity=_loop_identity(),
        adapter=adapter or _LoopAdapter(),
        epoch_state_callback=None
        if resume
        else epoch_history.make_epoch_state_callback(run_dir, task="transient_drying", run_name=arm, checkpoint_identity=_loop_identity()),
        event_callback=observe,
        budget=stage,
    )
    return result, validations


def test_a1_cuts_its_last_group_to_commit_exactly_the_receipts_transitions(tmp_path: Path) -> None:
    """
    B diverged after 3 supervised transitions; its A1 trains groups of k = 2 transition units.

    A1's second group is cut to the one remaining transition, so A1 commits exactly the receipt's 3, not 4;
    its sampler state ends inside the epoch, between group boundaries, and a finalize-only resume accepts it.
    """
    receipt = _receipt(spent=3, outcome="diverged", eligible=False)

    def a1_budget() -> stage_budget.StageBudget:
        return stage_budget.StageBudget(unit="supervised_transitions", total=receipt["supervised_transitions"], replay=receipt["b_validations"])

    result, _validations = _matched_loop(tmp_path / "a1", "a1", a1_budget(), k=2)

    assert (result["global_step"], result["budget"]["units"], result["budget"]["supervised_transitions"]) == (2, 3, 3)
    last = tmp_path / "a1" / "last_checkpoint.pt"
    terminal = torch.load(last, map_location="cpu", weights_only=False)
    assert (terminal["train_sampler_state_dict"]["cursor"], terminal["train_sampler_state_dict"]["stop"]) == (3, 3)
    assert _matched_loop(tmp_path / "a1", "a1", a1_budget(), k=2, resume=True)[0]["budget"] == result["budget"]


def test_an_a1_resumed_inside_its_stretch_validates_at_the_remaining_replay_counts(tmp_path: Path) -> None:
    """
    B validated at 2 (point 2) and 5 (point 5) of its 20 and diverged at 7; its A1 trains groups of k = 2 transition units.

    The first stretch validates point 2 at 2 and publishes ``last`` with the stop at 7 and point 5 pending, where an
    interruption strikes; the resumed A1 validates point 5 at 6 and ends at 7.
    """
    run_dir = tmp_path / "a1"

    def a1_budget() -> stage_budget.StageBudget:
        return stage_budget.StageBudget(unit="supervised_transitions", total=7, replay=[[2, 2], [5, 5]])

    with pytest.raises(KeyboardInterrupt):
        _matched_loop(run_dir, "a1", a1_budget(), k=2, interrupt=True)
    saved = torch.load(run_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert (saved["train_sampler_state_dict"]["cursor"], saved["train_sampler_state_dict"]["stop"]) == (2, 7)

    result, validations = _matched_loop(run_dir, "a1", a1_budget(), k=2, resume=True)

    assert validations == [[5, 6]]
    assert [entry["point"] for entry in result["objective_history"]] == [2, 5]
    assert (result["global_step"], result["budget"]["supervised_transitions"]) == (4, 7)


@pytest.mark.parametrize(
    ("b_total", "diverge_after", "a1_counts"),
    [(40, None, [6, 10, 16, 20, 26, 30, 36, 40]), (150, 4, [10, 16])],
    ids=("b-completed", "b-diverged"),
)
def test_a1_replays_b_validations_with_its_own_grouping(tmp_path: Path, b_total: int, diverge_after: int | None, a1_counts: list[int]) -> None:
    """
    B trains groups of 5 transitions, A1 groups of 2: A1 validates once per recorded B validation, at its first group end at or after B's count.

    B over 40 transitions validates 8 times, at 5, 10, ..., 40, not 20 times like an A1 with its own points. B over
    150 transitions validates at 10 (point 1) and 15 (point 2) and diverges in its fifth group at 20; its A1 validates
    at 10 and 16 and ends at 20 without a validation. Both arms have the same checkpoint candidates.
    """
    adapter = None if diverge_after is None else _DivergingAfterGroups(diverge_after)
    b_budget = stage_budget.StageBudget(unit="supervised_transitions", total=b_total)
    b_result, b_validations = _matched_loop(tmp_path / "b", "b", b_budget, k=5, adapter=adapter)
    spent = b_result["budget"]["supervised_transitions"]
    receipt = budget.build_b_receipt(
        parent_identity_sha256="a" * 64,
        a0_handoff_sha256="b" * 64,
        b_config=configs.resolve_plan(configs.transient_matched_config()).b,
        b_summary=_b_end(spent=spent, training_outcome=b_result["training_outcome"])[1],
        budget=b_budget,
        validations=json.loads(epoch_history.history_path(tmp_path / "b").read_text(encoding="utf-8"))["validations"],
    )
    assert receipt["b_validations"] == b_validations

    a1_budget = stage_budget.StageBudget(unit="supervised_transitions", total=receipt["supervised_transitions"], replay=receipt["b_validations"])
    a1_result, a1_validations = _matched_loop(tmp_path / "a1", "a1", a1_budget, k=2)

    assert [point for point, _count in a1_validations] == [point for point, _count in b_validations]
    assert [count for _point, count in a1_validations] == a1_counts
    assert len(a1_result["objective_history"]) == len(b_result["objective_history"])
    assert a1_result["budget"]["supervised_transitions"] == spent


def _windowed_terminal_loop(
    tmp_path: Path,
    *,
    resume: bool,
    events: list[tuple[str, int]],
    adapter: _LoopAdapter | None = None,
    budget_transitions: int = 2,
    time_steps_h: tuple[float, ...] = (1.0,),
) -> tuple[dict[str, Any], torch.nn.Module]:
    """Run the real matched B loop; by default its budget ends with the first update group, whose two windows supervise two transitions."""
    values = TensorDataset(torch.tensor([[1.0], [2.0], [3.0]]))
    model = torch.nn.Linear(1, 1)
    result = (run_state.resume_training if resume else loop.train_loop)(
        config=_matched_loop_config("b", time_steps_h=time_steps_h),
        device=torch.device("cpu"),
        model=model,
        optimizer=SGD(model.parameters(), lr=0.001),
        train_loader=_train_loader(values, seed=21),
        eval_loader=DataLoader(values, batch_size=1, shuffle=False, num_workers=0),
        train_loss=torch.nn.MSELoss(),
        eval_metrics={"mse": _Metric()},
        save_dir=tmp_path,
        checkpoint_identity=_loop_identity(),
        adapter=_WindowedLoopAdapter() if adapter is None else adapter,
        epoch_state_callback=_record_history(events),
        event_callback=lambda step, _metrics: events.append(("observers", step)),
        budget=stage_budget.StageBudget(unit="supervised_transitions", total=budget_transitions),
    )
    return result, model


@pytest.mark.parametrize(
    ("configured", "reported", "message"),
    [((0.5, 1.0), 1.0, r"no item at the configured model step\(s\) \[0\.5\]"), ((1.0,), 0.5, r"model step 0\.5 h, which is not one of")],
    ids=("configured-step-without-item", "unconfigured-step"),
)
def test_a_validation_is_refused_unless_it_holds_exactly_the_configured_model_steps(
    tmp_path: Path, configured: tuple[float, ...], reported: float, message: str
) -> None:
    """The selection objective is the mean over exactly data.time_steps_h: a validation that misses one of them or holds another refuses."""
    adapter = _WindowedLoopAdapter()
    adapter.step_h = reported

    with pytest.raises(ValueError, match=message):
        _windowed_terminal_loop(tmp_path, resume=False, events=[], adapter=adapter, time_steps_h=configured)
    assert not (tmp_path / "best_checkpoint.pt").exists()


def test_a1_matched_to_a_b_that_diverged_in_its_first_group_runs_no_update(tmp_path: Path) -> None:
    """B's receipt holds 0 transitions, so A1's budget is complete from the start: no update, no validation, no checkpoint."""
    receipt = _receipt(spent=0, outcome="diverged", eligible=False)
    plan = configs.resolve_plan(configs.transient_matched_config())
    a1_budget = run_service._stage_budget(plan.a1, training_units={"full_set_transitions": 3, "units_per_update": 2}, matched_receipt=receipt)

    result, validations = _matched_loop(tmp_path, "a1", a1_budget, k=1)

    assert result["status"] == "no_eligible_checkpoint"
    assert result["training_outcome"] == {"status": "no_eligible_checkpoint", "budget_progress": 1.0, "eligible_points": 0, "divergence": None}
    assert (result["global_step"], result["terminal_epoch"], result["last_checkpoint_path"]) == (0, 0, None)
    assert validations == []
    assert not (tmp_path / "last_checkpoint.pt").exists()
    assert not (tmp_path / "best_checkpoint.pt").exists()


def test_resuming_a_terminal_budget_checkpoint_finalizes_without_optimizer_work(tmp_path: Path) -> None:
    """
    Resume from terminal checkpoints, as after an interruption before run finalization.

    The first update group completes the budget; its trajectory trains as two windows, which never commit loader
    progress on their own: the terminal checkpoint records the committed group (cursor 1). The terminal epoch's
    history record precedes the checkpoint, so recovery keeps it. Any further optimizer group would cross the
    completed budget, so the resume must restore and validate the published checkpoints without training, without
    new epoch events and without changing the restored parameters.
    """
    events: list[tuple[str, int]] = []
    first, _model = _windowed_terminal_loop(tmp_path, resume=False, events=events)
    assert (first["status"], first["best_epoch"]) == ("completed", 1)
    saved = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert (saved["train_sampler_state_dict"]["cursor"], saved["next_epoch"]) == (1, 1)
    assert checkpoint_service.recorded_history_epochs(saved) == events.count(("history", 1)) == 1

    resumed, model = _windowed_terminal_loop(tmp_path, resume=True, events=events)

    assert resumed["status"] == "completed"
    assert (resumed["best_epoch"], resumed["best_metric"]) == (first["best_epoch"], first["best_metric"])
    assert resumed["objective_history"] == first["objective_history"]
    assert resumed["terminal_epoch"] == saved["completed_epoch"]
    assert events == [("validation", 20), ("history", 1), ("observers", 1)]
    for name, value in model.state_dict().items():
        assert torch.equal(value, saved["model_state_dict"][name])


def test_terminal_budget_at_an_epoch_end_still_resumes_to_finalization(tmp_path: Path) -> None:
    """
    Complete the budget with the last optimizer group of an epoch.

    Its terminal checkpoint describes a complete epoch; the resume of an interrupted run
    finalizes it without a further group.
    """
    events: list[tuple[str, int]] = []
    _windowed_terminal_loop(tmp_path, resume=False, events=events, adapter=_LoopAdapter(), budget_transitions=3)
    saved = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)

    assert saved["train_sampler_state_dict"]["cursor"] == saved["train_sampler_state_dict"]["size"] == 3

    resumed, model = _windowed_terminal_loop(tmp_path, resume=True, events=events, adapter=_LoopAdapter(), budget_transitions=3)

    assert resumed["status"] == "completed"
    # One event per validation point (6, 13, 20), each recorded before its observers; the epoch record comes with point 20.
    assert events == [("validation", 6), ("observers", 1), ("validation", 13), ("observers", 2), ("validation", 20), ("history", 1), ("observers", 3)]
    for name, value in model.state_dict().items():
        assert torch.equal(value, saved["model_state_dict"][name])


def test_a_divergence_inside_an_epoch_keeps_its_history_record_for_resume_reconciliation(tmp_path: Path) -> None:
    """
    A divergence in the second group writes the partial epoch's history record before its terminal last, so recovery counts it.

    The diverged group commits no step, so the observers, and with them the step history they track, stay at step 1.
    """
    events: list[tuple[str, int]] = []
    result, _model = _windowed_terminal_loop(tmp_path, resume=False, events=events, adapter=_DivergingLoopAdapter(), budget_transitions=3)

    assert result["status"] == "diverged"
    assert [step for kind, step in events if kind == "observers"] == [1]
    terminal = torch.load(tmp_path / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert terminal["divergence"] == "synthetic non-finite loss"
    assert (terminal["train_sampler_state_dict"]["cursor"], terminal["train_sampler_state_dict"]["size"]) == (1, 3)
    assert not checkpoint_service.records_completed_budget(terminal)
    assert checkpoint_service.recorded_history_epochs(terminal) == events.count(("history", 1)) == 1


@pytest.mark.parametrize(
    ("terminal_status", "unpublished_prior_attempt"),
    [("completed", False), ("completed", True), ("unsuccessful", False), ("failed", False), ("interrupted", False)],
)
def test_attempts_record_their_seconds_and_committed_work_across_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_status: str,
    unpublished_prior_attempt: bool,
) -> None:
    """
    Record an interrupted first attempt and a resume that completes, ends unsuccessful, fails or is interrupted, each in its runtime session.

    The totals sum the attempts; after an attempt killed before its end entry they read unknown, never
    zero. A failed or interrupted resume computed groups after its newest durable state, which a later
    resume trains again, and part of the group its exception interrupted: both count in its train_seconds,
    never in the committed work. Each attempt
    starts on a fresh unit sampler, as a run start does, and records its own memory batch.
    """
    config = configs.resolve(configs.direct_config(), output_root=tmp_path)
    run_dir = run_service.prepare_fresh_run(config, run_dir=tmp_path / "run")
    scaling = SimpleNamespace(physical_state=SimpleNamespace(scale=torch.ones(1)), to=lambda _device: None)
    sampler = datasets.runtime.units.UnitSampler(unit_kind="case", cases=(0,), keys=None, units_per_update=1, memory_batch=1, seed=0)
    loaders = {
        "train": DataLoader(TensorDataset(torch.zeros(1)), batch_sampler=sampler),
        "eval": [0],
        "id_test": [0],
        "material_ood": None,
        "parameter_ood": None,
        "scaling": scaling,
        "scaling_artifact": {},
        "split_indices": {},
    }
    checkpoint_identity = {"effective_config_digest": "a" * 64}
    resume_loads: list[tuple[str, bool]] = []

    def load_last(*_args: Any, expected_role: str, resume: bool = False, **_kwargs: Any) -> dict[str, Any]:
        resume_loads.append((expected_role, resume))
        # The touched best agrees with the last, so the resume admission admits the pair.
        return {"objective_history": [], "global_step": 0, "best_metric": 0.1, "best_epoch": 1, "best_weights": "current"}

    stubs = (
        (run_service, "_grid_spacing", lambda *_args: (0.003, 0.003)),
        (run_service.config_loader, "create_dataloaders_from_config", lambda *_args, **_kwargs: loaders),
        (run_service.learning.models.factory, "build_model", lambda *_args, **_kwargs: torch.nn.Linear(1, 1)),
        (run_service.learning.losses.factory, "build_training_loss", lambda *_args, **_kwargs: _ScaledMSELoss()),
        (run_service.learning.metrics.metrics, "build_evaluation_metrics", lambda *_args, **_kwargs: {}),
        (run_service.learning.training.optim, "build_scheduler", lambda *_args, **_kwargs: None),
        (run_service.learning.training.checkpoint, "build_checkpoint_identity", lambda *_args, **_kwargs: checkpoint_identity),
        # The touched checkpoints and saved data are placeholders and the stubbed loop writes no epoch record, so a resume
        # admits the saved data as it was loaded and restores no state and no record.
        (run_service, "_read_saved_data_artifacts", lambda *_args: (SimpleNamespace(as_payload=dict), loaders["scaling_artifact"])),
        (run_service, "_validate_saved_data_contract", lambda *_args: None),
        (run_service.learning.training.checkpoint, "load_checkpoint", load_last),
        (run_service.learning.training.checkpoint, "restore_checkpoint", lambda *_args, **_kwargs: None),
        (run_service.learning.training.checkpoint, "recorded_history_epochs", lambda _payload: 0),
        (run_service.tracking, "build_monitor_membership", lambda *_args: None),
    )
    for target, name, stub in stubs:
        monkeypatch.setattr(target, name, stub)
    objective = run_service.config_loader.get_resolved_objective(config)
    result = {
        "status": "interrupted",
        "completed_epoch": 1,
        "global_step": 1,
        "training_work": {"optimizer_steps": 1, "gradient_predictions": 2},
        "best_epoch": 1,
        "best_metric": 0.1,
        "objective": objective,
        "terminal_epoch": 1,
        "terminal_metrics": {},
        "best_checkpoint_path": str(run_dir / "best_checkpoint.pt"),
        "last_checkpoint_path": str(run_dir / "last_checkpoint.pt"),
        "budget": {
            "unit": "units",
            "total": 3,
            "units": 1,
            "supervised_transitions": 1,
            "train_seconds": 0.25,
            "validated_point": 6,
            "skipped_points": [1, 2, 3, 4, 5],
        },
    }
    for filename in ("best_checkpoint.pt", "last_checkpoint.pt", "split_indices.pt"):
        (run_dir / filename).touch()
    clock = [100.0]
    monkeypatch.setattr(run_service.time, "monotonic", lambda: clock[0])

    def work(steps: int, seconds: float) -> dict[str, Any]:
        return {"optimizer_steps": steps, "gradient_predictions": steps, "units": steps, "update_distinct_cases": steps, "train_seconds": seconds}

    # Per attempt: the committed work it restores, the optimisation seconds it computes, and its newest durable work.
    plan = [
        (work(0, 0.0), 0.25, work(1, 0.25)),
        (work(1, 0.25), 1.5, work(3, 1.75) if terminal_status in {"completed", "unsuccessful"} else work(2, 1.25)),
    ]

    def measured_loop(**kwargs: Any) -> dict[str, Any]:
        running = run_service.read_run_summary(run_dir)
        assert (running["elapsed_seconds"], running["attempted_train_seconds"], running["duration_coverage"]) == (None, None, "unknown_attempts")
        assert set(running["runtime_sessions"][-1]["attempt"].values()) == {None}
        at_start, computed, durable = plan.pop(0)
        kwargs["budget"].train_seconds = at_start["train_seconds"] + computed
        kwargs["attempt_work"].at_start, kwargs["attempt_work"].durable = at_start, durable
        clock[0] += 4.0 if len(plan) == 1 else 6.0
        if result["status"] == "failed":
            message = "bounded training failure"
            raise RuntimeError(message)
        if result["status"] == "interrupted":
            message = "bounded training interrupt"
            raise KeyboardInterrupt(message)
        kwargs["epoch_state_callback"](1, None, {"validation/point": 6, "checkpoint/new_best": 1.0, f"id/{objective['id']}": 0.1})
        return dict(result)

    monkeypatch.setattr(run_service.learning.training.loop, "train_loop", measured_loop)
    resolution = run_service.learning.device.resolve_device("cpu")
    with pytest.raises(KeyboardInterrupt):
        run_service.execute_prepared_run(config, run_dir=run_dir, device_resolution=resolution)
    first = run_service.read_run_summary(run_dir)
    assert first["status"] == "interrupted"
    assert first["runtime_sessions"][0]["attempt"] | {"ended_at": None} == {
        "ended_at": None,
        "elapsed_seconds": 4.0,
        "train_seconds": 0.25,
        "work_at_start": work(0, 0.0),
        "work_at_end": work(1, 0.25),
    }
    assert first["runtime_sessions"][0]["precision"]["parameter_dtypes"] == ["float32"]
    assert (first["elapsed_seconds"], first["attempted_train_seconds"], first["duration_coverage"]) == (4.0, 0.25, "complete")
    if unpublished_prior_attempt:
        # A hard kill leaves the start entry of the "running" transition: no end entry for that attempt.
        first["runtime_sessions"][0]["attempt"] = dict.fromkeys(first["runtime_sessions"][0]["attempt"])
        first.update(elapsed_seconds=None, attempted_train_seconds=None, duration_coverage="unknown_attempts")
        common.serialization.atomic_write_json(common.paths.resolve_run_summary_path(run_dir), first)

    result.update(status=terminal_status, global_step=3, training_work={"optimizer_steps": 3, "gradient_predictions": 3})
    result["training_outcome"] = {"status": terminal_status, "budget_progress": 1.0, "eligible_points": 2, "divergence": None}
    if terminal_status == "unsuccessful":
        # The budget ended without an eligible point: the training run ends, like a completed one, with its end entry.
        result.update(status="no_eligible_checkpoint", best_epoch=None, best_metric=None)
        result["training_outcome"] = {"status": "no_eligible_checkpoint", "budget_progress": 1.0, "eligible_points": 0, "divergence": None}
    result["budget"] = {
        **result["budget"],
        "units": 3,
        "supervised_transitions": 3,
        "train_seconds": 1.75,
        "validated_point": 20,
        "skipped_points": list(range(1, 20)),
    }
    error_type = RuntimeError if terminal_status == "failed" else KeyboardInterrupt
    resumed_config = copy.deepcopy(config)
    resumed_config["training"]["memory_batch"] = config["training"]["memory_batch"] + 1
    arguments = {"config_path": common.paths.resolve_run_config_path(run_dir), "resume": run_dir, "device_resolution": resolution}
    ended = terminal_status in {"completed", "unsuccessful"}
    if ended:
        run_service._run_resolved_experiment(resumed_config, **arguments)
    else:
        with pytest.raises(error_type):
            run_service._run_resolved_experiment(resumed_config, **arguments)
    summary = run_service.read_run_summary(run_dir)
    sessions = summary["runtime_sessions"]
    # The resume admission loads the last as continuation source and reads the best, once each.
    assert resume_loads == [("last", True), ("best", False)]
    assert [session["memory_batch"] for session in sessions[-2:]] == [config["training"]["memory_batch"], resumed_config["training"]["memory_batch"]]
    assert summary["status"] == terminal_status
    second = sessions[-1]["attempt"]
    assert (second["elapsed_seconds"], second["train_seconds"], second["work_at_start"]) == (6.0, 1.5, work(1, 0.25))
    known = not unpublished_prior_attempt
    assert summary["elapsed_seconds"] == (4.0 + second["elapsed_seconds"] if known else None)
    assert summary["attempted_train_seconds"] == (0.25 + 1.5 if known else None)
    assert summary["duration_coverage"] == ("complete" if known else "unknown_attempts")
    if ended:
        # The terminal state is durable, so every computed second is committed; both ends record the stage's units.
        assert second["work_at_end"] == work(3, 1.75)
        assert summary["terminal_budget"]["train_seconds"] == 1.75
        assert summary["training_units"] == run_service.learning.training.loop.unit_evidence(sampler)
        # One result per run: its end status, budget, work and chosen checkpoint sit in its one summary.
        assert [summary[key] for key in ("training_outcome", "training_work", "best_epoch")] == [
            result[key] for key in ("training_outcome", "training_work", "best_epoch")
        ]
    if terminal_status == "completed":
        assert (summary["selected_epoch"], summary["selected_metrics"]) == (1, {f"selected/id/{objective['id']}": 0.1})
        assert summary["effective_config_digest"] == checkpoint_identity["effective_config_digest"]
    elif not ended:
        # The last 0.5 s came after the newest durable state: computed, and repeated by the next resume, never committed.
        assert second["work_at_end"] == work(2, 1.25)
        assert summary["training_work"] == {key: value for key, value in work(2, 1.25).items() if key != "train_seconds"}
    assert [event["status"] for event in summary["status_history"]][-3:] == ["interrupted", "running", terminal_status]


def _saved_matched_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str) -> tuple[Any, dict[str, Path]]:
    """Write a plan's saved stage configs with ``arm`` interrupted, serve its parent record read-only, and return the plan and its leaves."""
    raw = configs.transient_matched_config()
    plan = configs.resolve_plan(raw, output_root=tmp_path)
    selected = {"a0": plan.a0, "b": plan.b, "a1": plan.a1}
    dirs = {name: common.paths.resolve_config_run_dir(config) for name, config in selected.items()}
    source = configs.write_yaml(tmp_path / "request.yaml", raw)
    record = identity.build_transient_experiment_record(plan.a0, plan.b, stage_a1=plan.a1, config_path=source)
    for name, config in selected.items():
        configs.write_yaml(dirs[name] / "config.yaml", dict(config))
    # The stage's saved status is admitted first; an interrupted stage reaches its A0 gate.
    common.serialization.atomic_write_json(common.paths.resolve_run_summary_path(dirs[arm]), {"status": "interrupted"})
    monkeypatch.setattr(identity, "load_readonly_transient_experiment_record", lambda *_args, **_kwargs: {"record": record, "output_root": tmp_path})
    monkeypatch.setattr(
        identity,
        "resolve_readonly_experiment_child",
        lambda _record, child, **_kwargs: dirs[next(key.removeprefix("stage_") for key, value in record["children"].items() if value == child)],
    )
    return plan, dirs


@pytest.mark.parametrize("arm", ["b", "a1"])
def test_saved_effective_resume_requires_full_a0_gate_before_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str) -> None:
    """A saved-stage shortcut cannot bypass corrupt common checkpoint/handoff admission."""
    plan, dirs = _saved_matched_stages(tmp_path, monkeypatch, arm)
    calls = []

    def gate(run_dir: Path, **kwargs: Any) -> None:
        calls.append((run_dir, kwargs["requested_b"]["run"]["name"]))
        message = "Corrupt common A0 checkpoint or immutable handoff"
        raise run_service.RunLifecycleError(message)

    monkeypatch.setattr(run_service, "_validate_reusable_stage_a", gate)
    monkeypatch.setattr(run_service, "_run_resolved_experiment", lambda *_args, **_kwargs: pytest.fail("Training reached before A0 admission"))
    with pytest.raises(run_service.RunLifecycleError, match="common A0 checkpoint"):
        run_service.run_experiment(dirs[arm] / "config.yaml", resume=dirs[arm])
    assert calls == [(dirs["a0"], plan.b["run"]["name"])]


def test_a_saved_a1_resume_requires_the_receipt_of_its_finished_b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A1's saved-config resume continues only once B finished, on the receipt B published for this parent and A0."""
    _plan, dirs = _saved_matched_stages(tmp_path, monkeypatch, "a1")
    monkeypatch.setattr(run_service, "_validate_reusable_stage_a", lambda *_args, **_kwargs: None)
    manifest = common.serialization.atomic_write_json(dirs["a0"] / HANDOFF_DIRECTORY / "manifest.json", {})
    b_summary = common.paths.resolve_run_summary_path(dirs["b"])
    common.serialization.atomic_write_json(b_summary, {"status": "interrupted"})
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(run_service, "_run_resolved_experiment", lambda _requested, **kwargs: calls.append(kwargs) or {"run_dir": dirs["a1"]})

    with pytest.raises(run_service.RunLifecycleError, match="--train-stages b first"):
        run_service.run_experiment(dirs["a1"] / "config.yaml", resume=dirs["a1"])
    assert calls == []

    common.serialization.atomic_write_json(b_summary, {"status": "completed"})
    parent = identity.load_readonly_transient_experiment_record(tmp_path)["record"]["parent_identity_sha256"]
    payload = {key: value for key, value in _receipt(spent=21).items() if key != "receipt_sha256"}
    payload |= {"parent_identity_sha256": parent, "a0_handoff_sha256": common.serialization.file_sha256(manifest)}
    receipt = {**payload, "receipt_sha256": common.serialization.canonical_json_sha256(payload)}
    budget.publish_b_receipt(dirs["b"], receipt)
    run_service.run_experiment(dirs["a1"] / "config.yaml", resume=dirs["a1"])
    assert calls[0]["matched_receipt"] == receipt
