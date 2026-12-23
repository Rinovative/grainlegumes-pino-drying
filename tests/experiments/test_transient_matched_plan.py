"""Protect strict authored matched A0/B/A1 plan resolution and run identity.

Responsibilities:
  - Check exact authored schemas, derived stage names, teacher binding, and inherited A1 protocol
  - Check budget, continuation-scale, worker, stride, and sampling admission
  - Check the stage-A-only A0 contract that remains outside the matched plan
  - Check which authored values enter A0 identity and which only the branch identity
  - Check that the A0 epoch budget names the seed group shared by all stages

Design principles:
  - Derived stages preserve explicit arm identity; invalid authored values fail before any run exists
  - Test-owned plans only: maintained configurations are covered by their own admission test

This module does NOT:
  - Execute A0/B/A1 sequencing, training, or receipts
  - Apply command-line overrides
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import pytest
from support import configs

from src import common, experiments, learning
from src.experiments.config import experiments_config_loader as loader
from src.experiments.config import experiments_config_preflight as preflight
from src.experiments.config import experiments_config_transient_plan as plan_service

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_MODEL_KINDS = ("fno", "rno", "uno", "urno")
_STRIDE_TWO = 2


def _resolve(raw: dict[str, Any]) -> plan_service.MatchedA1BPlan:
    """Resolve one test-owned authored plan without checking occupied output names."""
    return configs.resolve_plan(raw)


def test_plan_derives_ordered_children_with_teacher_and_receipt_binding() -> None:
    """Derive independent validated A0/B/A1 configs whose names carry their stage."""
    plan = _resolve(configs.transient_matched_config())

    assert tuple(config["run"]["name"].rsplit("_", 1)[-1] for config in plan.stages) == ("a0", "b", "a1")
    assert [config["training"]["comparison_arm"] for config in plan.stages] == ["a0", "b", "a1"]
    assert [config["training"]["stage"] for config in plan.stages] == ["a", "b", "a"]
    assert plan.a0["training"]["teacher_handoff"] is None
    assert plan.b["training"]["teacher_handoff"] == plan.a1["training"]["teacher_handoff"] == {"source_run_name": plan.a0["run"]["name"]}
    assert plan.a1["training"]["matched_a1_b"]["receipt_source_run_name"] == plan.b["run"]["name"]
    # A0 states its budget K in epochs of the full Train set; B trains K x N supervised transitions and A1 B's receipt, without an epoch cap.
    assert "budget_epochs" in plan.a0["training"]
    assert all("budget_epochs" not in config["training"] for config in (plan.b, plan.a1))
    assert {config["training"]["stage_schedule"]["budget_unit"] for config in plan.stages} == {"supervised_transitions"}
    assert {config["training"]["stage_schedule"]["a0_budget_epochs"] for config in plan.stages} == {plan.a0["training"]["budget_epochs"]}
    for name, config in zip(("a0", "b", "a1"), plan.stages, strict=True):
        assert plan.stage(name) is config
        assert loader.validate_resolved_config(config)["run"]["name"] == config["run"]["name"]
    with pytest.raises(ValueError, match="Unknown matched training stage"):
        plan.stage("invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize("model_kind", ["fno", "rno"])
def test_a1_inherits_the_teacher_forced_protocol_of_a0(model_kind: str) -> None:
    """A1 continues A0 teacher-forced: only its learning-rate scale and memory batch are its own; every stage shares k."""
    raw = configs.transient_matched_config(model_kind=model_kind)
    raw["training"]["units_per_update"] = 3
    for stage, memory_batch in (("a0", 3), ("b", 1), ("a1", 2)):
        raw["training"][stage]["memory_batch"] = memory_batch
    plan = _resolve(raw)

    assert plan.a1["temporal"]["sampling"] == plan.a0["temporal"]["sampling"] == raw["training"]["a0"]["sampling"]
    # Teacher forcing draws no rollout horizon: A0 and A1 have no curriculum, and only B has one.
    assert "curriculum" not in plan.a0["training"]
    assert "curriculum" not in plan.a1["training"]
    assert [config["training"]["units_per_update"] for config in plan.stages] == [3] * 3
    assert [config["training"]["memory_batch"] for config in plan.stages] == [3, 1, 2]
    assert plan.a0["training"]["budget_epochs"] == raw["training"]["a0"]["budget_epochs"]
    assert plan.b["temporal"]["sampling"] == raw["training"]["b"]["sampling"]
    assert plan.b["training"]["curriculum"] == raw["training"]["b"]["curriculum"]


@pytest.mark.parametrize(
    ("mutate", "path"),
    [
        (lambda raw: raw["training"].pop("b"), "training"),
        (lambda raw: raw["training"].update(epochs=1), "training"),
        (lambda raw: raw["training"]["a0"].update(lr_scale=1.0), r"training\.a0"),
        (lambda raw: raw["training"]["a0"].update(curriculum={"lengths_h": [2.0], "milestone_fractions": [0.0]}), r"training\.a0"),
        (lambda raw: raw["training"]["b"].update(teacher_handoff=None), r"training\.b"),
        (lambda raw: raw["training"]["a1"].update(sampling={"mode": "one_step_transition"}), r"training\.a1"),
        (lambda raw: raw["temporal"].update(sampling={"mode": "one_step_transition"}), "temporal"),
        (lambda raw: raw["training"]["b"].update(train_seconds=60.0), r"training\.b"),
        (lambda raw: raw["training"]["b"].pop("memory_batch"), r"training\.b"),
        (lambda raw: raw["training"].update(memory_batch=2), "training"),
    ],
    ids=[
        "missing-b",
        "extra-training-key",
        "a0-extra-key",
        "a0-curriculum",
        "b-extra-key",
        "a1-extra-key",
        "temporal-extra-key",
        "b-seconds-budget",
        "b-without-memory-batch",
        "shared-memory-batch",
    ],
)
def test_authored_plan_schema_is_exact(mutate: Callable[[dict[str, Any]], object], path: str) -> None:
    """Fail closed when an authored node omits or adds keys; A1 cannot author its own sampling, and no stage a seconds budget."""
    raw = configs.transient_matched_config()
    mutate(raw)

    with pytest.raises(loader.ConfigError, match=rf"{path} keys must be exactly"):
        _resolve(raw)


@pytest.mark.parametrize(
    ("stage", "value"),
    [("b", 0), ("a1", float("nan")), ("b", 10**309), ("b", True)],
    ids=["non-positive", "non-finite", "beyond-float", "boolean"],
)
def test_continuation_lr_scale_must_be_positive_finite(stage: str, value: object) -> None:
    """Reject non-positive, non-finite, beyond-float and boolean learning-rate factors; both continuations share the validator."""
    raw = configs.transient_matched_config()
    raw["training"][stage]["lr_scale"] = value

    with pytest.raises(loader.ConfigError, match=rf"training\.{stage}\.lr_scale must be a positive finite"):
        _resolve(raw)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda raw: raw["training"]["a0"].update(budget_epochs=0), r"training\.a0\.budget_epochs must be a positive integer"),
        (lambda raw: raw["training"].update(units_per_update=0), r"training\.units_per_update must be a positive"),
        (lambda raw: raw["training"]["a1"].update(memory_batch=0), r"training\.memory_batch must be a positive"),
        (lambda raw: raw["data"].update(persistent_workers=True), "persistent_workers"),
        (lambda raw: raw.update(task="steady_flow"), "only for transient_drying"),
    ],
    ids=["zero-a0-budget", "zero-units", "zero-a1-memory-batch", "persistent-workers", "other-task"],
)
def test_matched_plan_rejects_unsupported_budgets_workers_and_tasks(mutate: Callable[[dict[str, Any]], object], match: str) -> None:
    """Keep the stage budgets, the update size and the loader settings explicit and fail-closed."""
    raw = configs.transient_matched_config()
    mutate(raw)

    with pytest.raises(loader.ConfigError, match=match):
        _resolve(raw)


@pytest.mark.parametrize(
    ("stage", "arm"),
    [("invalid", "a0"), ("a", "b"), ("b", "a0")],
)
def test_resolved_config_rejects_inconsistent_stage_and_arm(stage: str, arm: str) -> None:
    """Keep the stage and comparison-arm pair as one strict semantic contract."""
    config = copy.deepcopy(dict(_resolve(configs.transient_matched_config()).a0))
    config["training"]["stage"] = stage
    config["training"]["comparison_arm"] = arm

    with pytest.raises(loader.ConfigError, match="stage and comparison_arm"):
        loader.validate_resolved_config(config)


@pytest.mark.parametrize(("arm", "lr_scale"), [("a0", -1.0), ("b", 10**309)], ids=["a0-declares-one", "b-beyond-float"])
def test_resolved_config_requires_the_arm_owned_lr_scale(arm: plan_service.MatchedStageName, lr_scale: object) -> None:
    """A saved A0 declares no continuation lr_scale, a saved B a positive finite one, never an integer beyond the float range."""
    config = copy.deepcopy(dict(_resolve(configs.transient_matched_config()).stage(arm)))
    config["training"]["matched_a1_b"]["lr_scale"] = lr_scale

    with pytest.raises(loader.ConfigError, match="matched_a1_b B and A1 require a positive continuation lr_scale"):
        loader.validate_resolved_config(config)


@pytest.mark.parametrize(
    ("model_kind", "sampling"),
    [
        ("rno", {"mode": "rollout_window", "rollout_length_h": 4.0, "window_stride_h": 4.0, "window_offset_h": 0.0}),
        ("urno", {"mode": "rollout_window", "rollout_length_h": 4.0, "window_stride_h": 4.0, "window_offset_h": 0.0}),
        ("fno", {"mode": "trajectory", "rollout_length_h": 4.0}),
    ],
)
def test_sampling_follows_model_recurrence(model_kind: str, sampling: dict[str, Any]) -> None:
    """Recurrent models must see whole trajectories; stateless models must not."""
    raw = configs.transient_matched_config(model_kind=model_kind)
    raw["training"]["b"]["sampling"] = sampling

    with pytest.raises(loader.ConfigError, match="trajectory"):
        _resolve(raw)


def test_rno_trajectory_sampling_requires_its_window_length() -> None:
    """The RNO trains consecutive windows of whole trajectories, so its sampling must name their length."""
    raw = configs.transient_matched_config(model_kind="rno")
    raw["training"]["b"]["sampling"] = {"mode": "trajectory"}

    with pytest.raises(loader.ConfigError, match="rollout_length_h"):
        _resolve(raw)


@pytest.mark.parametrize("model_kind", _MODEL_KINDS)
def test_test_owned_matched_configs_preflight(tmp_path: Path, model_kind: str) -> None:
    """Preflight each supported architecture through its test-owned A0 child."""
    path = configs.write_config(tmp_path, configs.transient_matched_config(model_kind=model_kind), canonical_root=tmp_path)

    result = preflight.inspect_config(path)

    assert result.family == preflight.EXPERIMENT_FAMILY
    assert result.task == "transient_drying"
    assert result.model_kind == model_kind
    assert result.physics_enabled is False


def test_spatial_stride_is_required_authored_and_resolved_and_distinguishes_runs() -> None:
    """Refuse an authored or resolved config without the stride, and distinguish stride-two runs."""
    stride_one_raw = configs.transient_matched_config()
    missing_raw = copy.deepcopy(stride_one_raw)
    del missing_raw["data"]["spatial_stride"]
    with pytest.raises(loader.ConfigError, match=r"data\.spatial_stride is required"):
        _resolve(missing_raw)
    stride_one = _resolve(stride_one_raw)

    stride_two_raw = copy.deepcopy(stride_one_raw)
    stride_two_raw["data"]["spatial_stride"] = _STRIDE_TWO
    stride_two = _resolve(stride_two_raw)

    persisted_without_stride = copy.deepcopy(dict(stride_one.a0))
    persisted_without_stride["data"].pop("spatial_stride")
    checkpoint = learning.training.checkpoint

    with pytest.raises(loader.ConfigError, match=r"data\.spatial_stride is required"):
        loader.validate_resolved_config(persisted_without_stride)
    assert stride_two.a0["data"]["spatial_stride"] == _STRIDE_TWO
    assert stride_two.a0["run"]["layout"]["a0_id"] != stride_one.a0["run"]["layout"]["a0_id"]
    assert checkpoint.config_digest(stride_one.a0) != checkpoint.config_digest(stride_two.a0)


@pytest.mark.parametrize("value", [1.5, 0])
def test_spatial_stride_rejects_non_integer_or_non_positive_values(value: object) -> None:
    """Reject coercion and boundary-invalid stride values during config resolution."""
    raw = configs.transient_matched_config()
    raw["data"]["spatial_stride"] = value

    with pytest.raises((TypeError, ValueError), match="spatial_stride"):
        _resolve(raw)


def test_an_unknown_b_curriculum_key_is_rejected() -> None:
    """Reject a key beside the curriculum's lengths and milestones instead of ignoring it."""
    raw = configs.transient_matched_config()
    raw["training"]["b"]["curriculum"]["invented_key"] = 9

    with pytest.raises(loader.ConfigError, match=r"training\.curriculum must state exactly"):
        _resolve(raw)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw["training"]["b"]["sampling"].update(rollout_length_h=8.0, window_stride_h=8.0),
        lambda raw: raw["training"]["b"].update(lr_scale=0.5),
        lambda raw: raw["training"]["a1"].update(lr_scale=0.5),
    ],
    ids=["b-rollout", "b-lr-scale", "a1-lr-scale"],
)
def test_branch_settings_change_the_branch_but_never_the_shared_a0(mutate: Callable[[dict[str, Any]], object]) -> None:
    """B's rollout window and the continuation scales select a new branch of the same A0 checkpoint."""
    raw = configs.transient_matched_config()
    reference = _resolve(raw)
    mutate(raw)
    changed = _resolve(raw)

    assert changed.a0["run"]["layout"] == reference.a0["run"]["layout"]
    assert learning.training.checkpoint.config_digest(changed.a0) == learning.training.checkpoint.config_digest(reference.a0)
    assert changed.b["run"]["layout"]["a0_id"] == reference.b["run"]["layout"]["a0_id"]
    assert changed.b["run"]["layout"]["branch_id"] != reference.b["run"]["layout"]["branch_id"]
    assert changed.b["run"]["layout"]["branch_id"] == changed.a1["run"]["layout"]["branch_id"]


def test_stage_memory_batches_stay_outside_every_identity_and_name() -> None:
    """The three memory batches change only rounding: A0, branch, pair and run names and digests stay; the children carry their own."""
    raw = configs.transient_matched_config()
    reference = _resolve(raw)
    for stage in ("a0", "b", "a1"):
        raw["training"][stage]["memory_batch"] = 1
    changed = _resolve(raw)

    for before, after in zip(reference.stages, changed.stages, strict=True):
        assert after["run"]["name"] == before["run"]["name"]
        assert after["run"]["layout"] == before["run"]["layout"]
        assert learning.training.checkpoint.config_digest(after) == learning.training.checkpoint.config_digest(before)
        assert after["training"]["memory_batch"] == 1


def test_seed_remains_part_of_the_shared_a0_identity() -> None:
    """A different seed trains a different A0 and therefore a different branch group."""
    first = _resolve(configs.transient_matched_config(seed=17))
    second = _resolve(configs.transient_matched_config(seed=23))

    assert first.a0["run"]["layout"]["a0_id"] != second.a0["run"]["layout"]["a0_id"]
    assert first.b["run"]["layout"]["branch_id"] != second.b["run"]["layout"]["branch_id"]


@pytest.mark.parametrize("arm", ["b", "a1"])
def test_a_continuation_from_another_a0_lineage_is_another_run(arm: str) -> None:
    """B and A1 bind the A0 they start from: unchanged own settings on another A0 are refused on resume and at checkpoint admission."""
    plan = _resolve(configs.transient_matched_config())
    saved = dict(plan.b if arm == "b" else plan.a1)
    other = copy.deepcopy(saved)
    other["run"]["layout"]["a0_id"] = "f" * 16
    checkpoint = learning.training.checkpoint

    with pytest.raises(ValueError, match="a0_id"):
        experiments.run.validate_resume_config(other, saved)
    # Checkpoint admission compares the identity's effective config digest, the same identity resume compares.
    assert checkpoint.config_digest(other) != checkpoint.config_digest(saved)
    assert loader.allocation_digest(other) == checkpoint.config_digest(other)


@pytest.mark.parametrize(
    ("mutate", "group"),
    [
        (lambda raw: raw["training"]["a0"].update(budget_epochs=raw["training"]["a0"]["budget_epochs"] + 1), "seed-17__ep-{e1}__k-{k}__sch-{s}"),
        (lambda raw: raw["training"].update(units_per_update=raw["training"]["units_per_update"] + 1), "seed-17__ep-{e}__k-{k1}__sch-{s}"),
    ],
    ids=["a0-budget", "units-per-update"],
)
def test_every_matched_stage_shares_the_seed_group_named_by_a0_budget_k_and_schedule(mutate: Callable[[dict[str, Any]], object], group: str) -> None:
    """B and A1 sit in the seed group of their A0's budget, k and schedule; another value is another A0 and another group."""
    raw = configs.transient_matched_config(seed=17)
    plan = _resolve(raw)
    changed_raw = configs.transient_matched_config(seed=17)
    mutate(changed_raw)
    changed = _resolve(changed_raw)
    budget, units = plan.a0["training"]["budget_epochs"], plan.a0["training"]["units_per_update"]
    schedule = plan.a0["run"]["layout"]["schedule"]
    reference_group = f"seed-17__ep-{budget}__k-{units}__sch-{schedule}"

    assert {config["run"]["layout"]["budget_epochs"] for config in plan.stages} == {budget}
    assert {common.paths.resolve_config_experiment_dir(config).name for config in plan.stages} == {reference_group}
    assert all(f"__{reference_group}__" in f"{config['run']['name']}__" for config in plan.stages)
    expected = group.format(e=budget, e1=budget + 1, k=units, k1=units + 1, s=schedule)
    assert {common.paths.resolve_config_experiment_dir(config).name for config in changed.stages} == {expected}
    assert changed.a0["run"]["layout"]["a0_id"] != plan.a0["run"]["layout"]["a0_id"]
    assert learning.training.checkpoint.config_digest(changed.a0) != learning.training.checkpoint.config_digest(plan.a0)


def test_stage_a_only_config_resolves_as_the_single_stage_a0() -> None:
    """The Optuna base protocol is one teacher-forced A0 whose schedule total is its epoch budget."""
    resolved = configs.resolve(configs.transient_stage_a_only_config())

    assert resolved["training"]["stage"] == "a"
    assert resolved["training"]["comparison_arm"] == "a0"
    assert resolved["training"]["teacher_handoff"] is None
    assert "matched_a1_b" not in resolved["training"]
    assert resolved["training"]["budget_epochs"] == resolved["training"]["stage_schedule"]["budget_epochs"]
    assert resolved["run"]["layout"]["budget_epochs"] == resolved["training"]["budget_epochs"]
    training = resolved["training"]
    group = f"seed-17__ep-{training['budget_epochs']}__k-{training['units_per_update']}__sch-{resolved['run']['layout']['schedule']}"
    assert common.paths.resolve_config_experiment_dir(resolved).name == group


@pytest.mark.parametrize(
    ("section", "option", "value", "stages"),
    [
        ("data", "mirror", True, ("a0", "b", "a1")),
        ("model", "nonnegative_water", True, ("a0", "b", "a1")),
        ("training", "weight_average", 0.99, ("a0", "b", "a1")),
        ("a0", "start_state_noise", 0.5, ("a0",)),
    ],
)
def test_a_training_option_reaches_exactly_its_stages_and_changes_the_run_identity(
    section: str, option: str, value: object, stages: tuple[str, ...]
) -> None:
    """Every stage that trains with the option states it in its resolved config, and its digest separates it from a run without."""
    plain = configs.transient_matched_config()
    changed = configs.transient_matched_config()
    node = changed["training"]["a0"] if section == "a0" else changed[section]
    node[option] = value
    resolved, reference = configs.resolve_plan(changed), configs.resolve_plan(plain)

    owner = "training" if section == "a0" else section
    assert tuple(name for name in ("a0", "b", "a1") if resolved.stage(name)[owner].get(option) == value) == stages  # type: ignore[arg-type]
    digest = learning.training.checkpoint.config_digest
    assert digest(resolved.a0) != digest(reference.a0)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda raw: raw["training"]["b"].update(start_state_noise=0.5), "training.b"),
        (lambda raw: raw["training"]["a0"].update(start_state_noise=-0.5), r"training\.start_state_noise must be a finite non-negative"),
        (lambda raw: raw["training"].update(weight_average=1.0), r"training\.weight_average must be null or a decay"),
        (lambda raw: raw["data"].update(mirror="yes"), r"data\.mirror must be boolean"),
        (lambda raw: raw["model"].update(nonnegative_water=1), r"model\.nonnegative_water must be boolean"),
        (lambda raw: raw["model"].pop("nonnegative_water"), r"must state model\.nonnegative_water"),
    ],
)
def test_a_training_option_outside_its_range_or_stage_is_refused(mutate: Callable[[dict[str, Any]], object], match: str) -> None:
    """No option has a code default, a silent conversion or a stage that ignores it."""
    raw = configs.transient_matched_config()
    mutate(raw)

    with pytest.raises(loader.ConfigError, match=match):
        configs.resolve_plan(raw)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda training: training.update(budget_epochs=training["budget_epochs"] + 1), "training.budget_epochs must equal"),
        (lambda training: training["stage_schedule"].update(unexpected=1), "stage_a_only"),
        (
            lambda training: (
                training.update(comparison_arm="a1", teacher_handoff={"source_run_name": "a0"})
                or [training.pop(key) for key in ("budget_epochs", "start_state_noise")]  # only A0 states them
            ),
            "Outside matched_a1_b",
        ),
        (lambda training: training.update(curriculum={"lengths_h": [2.0, 4.0], "milestone_fractions": [0.0, 0.5]}), "only Stage B sets"),
    ],
    ids=["budget-differs-from-schedule", "schedule-extra-key", "continuation-arm", "teacher-forced-curriculum"],
)
def test_stage_a_only_protocol_is_exact(mutate: Callable[[dict[str, Any]], object], match: str) -> None:
    """Outside a matched plan only the exact stage-A-only A0 protocol is admitted."""
    raw = configs.transient_stage_a_only_config()
    mutate(raw["training"])

    with pytest.raises(loader.ConfigError, match=match):
        configs.resolve(raw)
