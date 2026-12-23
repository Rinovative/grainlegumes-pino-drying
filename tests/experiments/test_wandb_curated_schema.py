"""Protect the shared curated W&B history sections and the run organization of both tasks.

Responsibilities:
  - Check that steady and transient runs expose the design's sections, panel places and conditional series
  - Check the Optuna keys and which series stay in the run summary
  - Check group, job type and name of steady and transient training runs

Design principles:
  - The design table is the contract: expected key sets are written out, never read back from the producer

This module does NOT:
  - Contact W&B or define model optimization behavior
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import pytest
from support import configs

from src.experiments import experiments_wandb_schema as schema

if TYPE_CHECKING:
    from collections.abc import Mapping

_OBJECTIVE = "normalized_drying_group_macro_rmse"
# The panel tables of both tasks: every row is one line of six panels, the leading digits are row and column.
_TRANSIENT = {
    "Validation": [
        *("11-objective", "12-normalized-phi", "13-normalized-temperature"),
        *("14-normalized-w_surf", "15-normalized-w_int", "16-normalized-grain_moisture"),
        *("21-relative-l2", "22-physical-phi", "23-physical-temperature", "24-physical-w_surf", "25-physical-w_int", "26-physical-w_gr"),
        *("31-one_step-objective", "32-one_step-phi", "33-one_step-temperature", "34-one_step-w_surf", "35-one_step-w_int", "36-relative-h1"),
    ],
    "Training": [
        *("11-loss-total", "12-loss-data", "13-loss-data_phi", "14-loss-data_temperature", "15-loss-data_w_surf", "16-loss-data_w_int"),
        *("21-learning_rate", "22-optimisation_seconds", "23-units_per_second", "24-validation_seconds", "25-cuda_peak_gib", "26-remaining_seconds"),
    ],
    "Physics": ["11-loss-boundary", "12-loss-heat", "13-loss-internal_water", "14-loss-surface_water", "15-loss-total_water", "16-loss-vapour"],
    "Curriculum": ["11-horizon_h"],
}
_STEADY = {
    "Validation": [
        *("11-objective", "12-normalized-p", "13-normalized-u", "14-normalized-v", "15-normalized-velocity", "16-relative-l2_p"),
        *("21-relative-l2", "22-physical-p", "23-physical-u", "24-physical-v", "25-physical-velocity", "26-relative-h1"),
    ],
    "Training": [
        *("11-loss-total", "12-loss-data", "13-loss-data_p", "14-loss-data_u", "15-loss-data_v", "16-loss-data_velocity"),
        *("21-learning_rate", "22-optimisation_seconds", "23-units_per_second", "24-validation_seconds", "25-cuda_peak_gib", "26-remaining_seconds"),
    ],
    "Physics": [
        *("11-loss-boundary", "12-loss-continuity", "13-loss-momentum"),
        *("14-validation-boundary", "15-validation-continuity", "16-validation-momentum"),
    ],
}


def _sections(projections: tuple[schema.MetricProjection, ...]) -> dict[str, list[str]]:
    """Group the destination names by their section in emission order; every key has exactly one slash."""
    sections: dict[str, list[str]] = defaultdict(list)
    for projection in projections:
        section, slash, name = projection.wandb_key.partition("/")
        assert slash == "/"
        assert "/" not in name
        sections[section].append(name)
    return dict(sections)


def _steady(**overrides: Any) -> tuple[schema.MetricProjection, ...]:
    """Return the steady projections of a physics-informed GPU run unless overridden."""
    metrics = configs.resolve(configs.direct_config())["evaluation"]["metrics"]
    flags: dict[str, Any] = {
        "physics_training_enabled": True,
        "physics_monitor_enabled": True,
        "cuda_enabled": True,
        "optuna_trial": False,
        "rollout_curriculum": False,
    } | overrides
    return schema.curated_metric_projections("steady_flow", metrics, objective_id="normalized_group_macro_rmse", **flags)


def _transient(**overrides: Any) -> tuple[schema.MetricProjection, ...]:
    """Return the transient projections of a physics-informed self-fed (Stage B) GPU run unless overridden."""
    flags: dict[str, Any] = {
        "physics_training_enabled": True,
        "physics_monitor_enabled": False,
        "cuda_enabled": True,
        "optuna_trial": False,
        "rollout_curriculum": True,
    } | overrides
    metrics = [{"id": f"{space}_rmse_{field}"} for space in ("normalized", "physical") for field in ("T", "phi", "w_surf", "w_int")]
    metrics += [{"id": "physical_relative_h1"}, {"id": "physical_relative_l2"}, {"id": _OBJECTIVE, "kind": "group_macro_rmse"}]
    return schema.curated_metric_projections("transient_drying", metrics, objective_id=_OBJECTIVE, **flags)


def test_every_panel_has_its_place_in_rows_of_six() -> None:
    """Emit the panel tables of both tasks in place order, which is also the alphabetical order."""
    assert _sections(_steady()) == _STEADY
    assert _sections(_transient()) == _TRANSIENT
    for names in (*_STEADY.values(), *_TRANSIENT.values()):
        assert names == sorted(names)


def test_series_without_a_producer_leave_their_place_empty() -> None:
    """Drop physics, CUDA and curriculum series when the run does not produce them, and move no other panel."""
    steady = _sections(_steady(physics_training_enabled=False, cuda_enabled=False))
    unmonitored = _sections(_steady(physics_training_enabled=False, physics_monitor_enabled=False))
    teacher_forced = _sections(_transient(physics_training_enabled=False, rollout_curriculum=False))

    assert steady["Physics"] == _STEADY["Physics"][3:]
    assert steady["Training"] == [name for name in _STEADY["Training"] if name != "25-cuda_peak_gib"]
    assert unmonitored == {section: _STEADY[section] for section in ("Validation", "Training")}
    assert teacher_forced == {section: _TRANSIENT[section] for section in ("Validation", "Training")}


def test_validation_panels_follow_the_resolved_metrics() -> None:
    """List a metric's panel only when the resolved metrics contain it, and the components only for an objective that has them."""
    metrics = [metric for metric in configs.resolve(configs.direct_config())["evaluation"]["metrics"] if metric["id"] != "physical_relative_l2"]
    flags: dict[str, Any] = dict.fromkeys(
        ("physics_training_enabled", "physics_monitor_enabled", "cuda_enabled", "optuna_trial", "rollout_curriculum"), False
    )
    steady = schema.curated_metric_projections("steady_flow", metrics, objective_id="normalized_group_macro_rmse", **flags)
    transient = schema.curated_metric_projections(
        "transient_drying",
        [{"id": "normalized_rmse_phi"}, {"id": "physical_rmse_phi"}, {"id": _OBJECTIVE, "kind": "group_macro_rmse"}],
        objective_id=_OBJECTIVE,
        **flags,
    )
    single_field = schema.curated_metric_projections(
        "transient_drying", [{"id": "physical_rmse_T", "kind": "field_rmse"}], objective_id="physical_rmse_T", **flags
    )

    assert _sections(steady)["Validation"] == [name for name in _STEADY["Validation"] if name != "21-relative-l2"]
    assert _sections(transient)["Validation"] == [
        *_TRANSIENT["Validation"][:6],
        *("22-physical-phi", "26-physical-w_gr", "31-one_step-objective", "32-one_step-phi"),
    ]
    assert _sections(single_field)["Validation"] == ["11-objective", "23-physical-temperature", "26-physical-w_gr", "31-one_step-objective"]


@pytest.mark.parametrize("task", ["steady", "transient"])
def test_destinations_are_unique_and_only_optuna_keeps_its_summary_value(task: str) -> None:
    """Map each destination once; only the Optuna series keeps its last value in the summary."""
    projections = (_steady if task == "steady" else _transient)(optuna_trial=True)
    destinations = [projection.wandb_key for projection in projections]
    by_destination = {projection.wandb_key: projection for projection in projections}

    assert len(destinations) == len(set(destinations))
    assert _sections(projections)["Optuna"] == ["best_objective"]
    assert {key for key, projection in by_destination.items() if projection.in_summary} == {"Optuna/best_objective"}
    assert by_destination["Training/25-cuda_peak_gib"].multiplier * 1024**3 == 1.0
    assert "Optuna" not in _sections(_steady())
    assert "Optuna" not in _sections(_transient())


def test_producer_source_keys_feed_the_curated_series() -> None:
    """Read the loops' own source names so a series never stays defined but empty."""
    steady = {projection.source_key for projection in _steady()}
    transient = {projection.source_key for projection in _transient()}
    assert {
        "id/normalized_rmse_p",
        "id/physical_relative_l2_p",
        "physics/id/flux_balance_mse",
        "physics/train/loss_continuity",
        "system/estimated_remaining_seconds",
    } <= steady
    assert {
        f"id/{_OBJECTIVE}/component/grain_moisture",
        "id/physical/w_gr_rmse",  # the loop's physical grain-moisture RMSE
        "id/physical_rmse_T",
        f"id/guardrail/one_step/{_OBJECTIVE}",  # the loop's one-step guardrail of the ID role
        "id/guardrail/one_step/normalized_rmse_phi",
        "physics/train/loss_vapour",
        "transient/curriculum_max_horizon_h",
        "system/id_evaluation_duration_seconds",
    } <= transient


def test_terminal_values_keep_the_selected_keys_of_projected_series_only() -> None:
    """Derive the checkpoint-evaluation keys from the projection: evaluation and monitor series, nothing else."""
    keys = {schema.selected_summary_key(projection.source_key) for projection in _steady()} - {None}

    assert {"selected/id/normalized_rmse_p", "selected/physics/flux_balance_mse"} <= keys
    assert "selected/id/physical_relative_l2_u" not in keys
    assert schema.selected_summary_key("train/loss_total") is None
    assert schema.selected_summary_key("physics/train/loss_momentum") is None


def test_projection_requires_an_objective() -> None:
    """Reject a projection without the objective of its first panel."""
    with pytest.raises(ValueError, match="objective"):
        schema.curated_metric_projections(
            "transient_drying",
            [],
            objective_id="",
            physics_training_enabled=False,
            physics_monitor_enabled=False,
            cuda_enabled=False,
            optuna_trial=False,
            rollout_curriculum=False,
        )


def test_steady_training_run_is_grouped_by_family_and_config() -> None:
    """Group every seed of one config together and keep the seed in the run name only."""
    first = configs.resolve(configs.direct_config())
    other_seed = configs.direct_config()
    other_seed["run"]["seed"] = 18
    second = configs.resolve(other_seed)
    layout = first["run"]["layout"]

    group, job_type, name = schema.run_organization(first, workflow="train")
    other_group, _, other_name = schema.run_organization(second, workflow="train")

    assert group is not None
    assert group == other_group == f"{layout['family']}/{layout['config_name']}"
    assert (job_type, name) == ("train", first["run"]["name"])
    assert other_name != name
    assert "seed" not in group


def test_transient_stages_share_group_and_use_distinct_job_types() -> None:
    """Keep A0, B and A1 of one config in one group; opaque Dataset IDs stay out of it."""
    raw = configs.transient_matched_config()
    raw["data"]["train_dataset"] = "transient_drying__synthetic_family__id__0123456789abcdef"
    plan = configs.resolve_plan(raw)
    stages = {"a0": plan.a0, "b": plan.b, "a1": plan.a1}
    organization = {name: schema.run_organization(stage, workflow="train") for name, stage in stages.items()}
    layout = plan.a0["run"]["layout"]
    group = organization["a0"][0]

    assert group is not None
    assert group == f"{layout['family']}/{layout['config_name']}"
    assert {group_label for group_label, _job, _name in organization.values()} == {group}
    assert {name: job for name, (_group, job, _name) in organization.items()} == {"a0": "stage_a0", "b": "stage_b", "a1": "stage_a1"}
    assert {name: run_name for name, (_group, _job, run_name) in organization.items()} == {
        name: stage["run"]["name"] for name, stage in stages.items()
    }
    assert "0123456789abcdef" not in group
    assert "seed" not in group


def _organize(config: Mapping[str, Any], workflow: str = "train", **layout: Any) -> tuple[str | None, str, str]:
    """Organize ``config`` with its saved layout updated by ``layout``."""
    run = {**config["run"], "layout": {**config["run"]["layout"], **layout}}
    return schema.run_organization({**config, "run": run}, workflow=workflow)


def _shortened(group: str) -> str:
    """Return the documented shortened form: 114 bytes of head, ``//`` and 12 hex digits of the full group's SHA-256."""
    encoded = group.encode()
    return f"{encoded[:114].decode(errors='ignore')}//{hashlib.sha256(encoded).hexdigest()[:12]}"


def test_long_group_is_bounded_and_shared_by_stages() -> None:
    """Keep a group above W&B's 128 bytes one group per config: its head, ``//`` and a digest; 128 bytes stay unchanged."""
    plan = configs.resolve_plan(configs.transient_matched_config())
    family = plan.a0["run"]["layout"]["family"]
    fitting = "x" * (128 - len(family) - 1)
    long_name = "x" * 150

    groups = {_organize(stage, config_name=long_name)[0] for stage in (plan.a0, plan.b, plan.a1)}
    other_tail = _organize(plan.a0, config_name=f"{long_name[:-1]}y")[0]

    assert _organize(plan.a0, config_name=fitting)[0] == f"{family}/{fitting}"
    assert groups == {_shortened(f"{family}/{long_name}")}
    assert other_tail == _shortened(f"{family}/{long_name[:-1]}y") != _shortened(f"{family}/{long_name}")
    assert _organize(plan.a0, config_name=long_name)[2] == plan.a0["run"]["name"]


def test_long_group_is_cut_at_whole_characters() -> None:
    """Count the limit in UTF-8 bytes and never split a character in the head."""
    config = configs.resolve(configs.direct_config())
    family = config["run"]["layout"]["family"]
    name = "a" * ((114 - len(family)) % 2) + "é" * 100  # the 114-byte cut falls inside an "é"

    group = _organize(config, config_name=name)[0]

    assert group == _shortened(f"{family}/{name}")
    assert group is not None
    assert len(group.encode()) == 127


def test_long_optuna_study_group_is_bounded_and_shared_by_trials() -> None:
    """Keep the trials of a long study in one shortened group, under their own trial names."""
    config = configs.resolve(configs.direct_config())
    family = config["run"]["layout"]["family"]
    study = {"config_name": "s" * 150, "budget_epochs": 4, "revision": None}

    trials = [_organize(config, "optuna_trial", **study, trial=f"{number:04d}__x") for number in (1, 2)]

    assert {group for group, _job, _name in trials} == {_shortened(f"{family}/{'s' * 150}__ep-4")}
    assert [name for _group, _job, name in trials] == [f"{'s' * 150}__ep-4__trial-0001", f"{'s' * 150}__ep-4__trial-0002"]


def test_unsupported_transient_stage_is_rejected() -> None:
    """Fail closed on a stage and arm pair without a job type."""
    a0 = configs.resolve_plan(configs.transient_matched_config()).a0
    config = {**a0, "training": {**a0["training"], "stage": "b"}}  # stage b with the A0 arm is no transient stage

    with pytest.raises(ValueError, match="stage/arm"):
        schema.run_organization(config, workflow="train")


def test_other_workflows_have_no_group() -> None:
    """Leave acceptance workflows ungrouped under their own job type."""
    config = configs.resolve(configs.direct_config())

    assert schema.run_organization(config, workflow="tracking_validation") == (None, "tracking_validation", config["run"]["name"])
