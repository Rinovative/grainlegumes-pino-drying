"""Protect the shared curated W&B history sections and the run organization of both tasks.

Responsibilities:
  - Check that steady and transient runs expose the design's sections, panel places and conditional series
  - Check that every key is unique and that the card's memory shows in GiB
  - Check group, job type and name of training runs, the bounded form of a long group and the ungrouped workflows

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
        "31-relative-h1",
    ],
    "Training": [
        *("11-loss-total", "12-loss-data", "13-loss-data_phi", "14-loss-data_temperature", "15-loss-data_w_surf", "16-loss-data_w_int"),
        *("21-learning_rate", "22-optimisation_seconds", "23-units_per_second", "24-validation_seconds", "25-cuda_peak_gib", "26-remaining_seconds"),
    ],
    "Physics": ["11-loss-boundary", "12-loss-heat", "13-loss-internal_water", "14-loss-surface_water", "15-loss-total_water", "16-loss-vapour"],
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
    } | overrides
    return schema.curated_metric_projections("steady_flow", metrics, objective_id="normalized_group_macro_rmse", **flags)


def _transient(**overrides: Any) -> tuple[schema.MetricProjection, ...]:
    """Return the transient projections of a physics-informed GPU run unless overridden."""
    flags: dict[str, Any] = {
        "physics_training_enabled": True,
        "physics_monitor_enabled": False,
        "cuda_enabled": True,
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
    """Drop physics and CUDA series when the run does not produce them, and move no other panel."""
    steady = _sections(_steady(physics_training_enabled=False, cuda_enabled=False))
    unmonitored = _sections(_steady(physics_training_enabled=False, physics_monitor_enabled=False))
    supervised = _sections(_transient(physics_training_enabled=False))

    assert steady["Physics"] == _STEADY["Physics"][3:]
    assert steady["Training"] == [name for name in _STEADY["Training"] if name != "25-cuda_peak_gib"]
    assert unmonitored == {section: _STEADY[section] for section in ("Validation", "Training")}
    assert supervised == {section: _TRANSIENT[section] for section in ("Validation", "Training")}


def test_validation_panels_follow_the_resolved_metrics() -> None:
    """List a metric's panel only when the resolved metrics contain it, and the components only for an objective that has them."""
    metrics = [metric for metric in configs.resolve(configs.direct_config())["evaluation"]["metrics"] if metric["id"] != "physical_relative_l2"]
    flags: dict[str, Any] = dict.fromkeys(("physics_training_enabled", "physics_monitor_enabled", "cuda_enabled"), False)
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
    assert _sections(transient)["Validation"] == [*_TRANSIENT["Validation"][:6], "22-physical-phi", "26-physical-w_gr"]
    assert _sections(single_field)["Validation"] == ["11-objective", "23-physical-temperature", "26-physical-w_gr"]


@pytest.mark.parametrize("task", ["steady", "transient"])
def test_destinations_are_unique_and_memory_shows_in_gib(task: str) -> None:
    """Map each destination once, the bytes of the card in GiB."""
    projections = (_steady if task == "steady" else _transient)()
    by_destination = {projection.wandb_key: projection for projection in projections}

    assert len(by_destination) == len(projections)
    assert by_destination["Training/25-cuda_peak_gib"].multiplier * 1024**3 == 1.0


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
        "physics/train/loss_vapour",
        "system/id_evaluation_duration_seconds",
    } <= transient


def test_terminal_values_keep_the_selected_keys_of_projected_series_only() -> None:
    """Derive the checkpoint-evaluation keys from the projection: evaluation and monitor series, nothing else."""
    keys = {schema.selected_summary_key(projection.source_key) for projection in _steady()} - {None}

    assert {"selected/id/normalized_rmse_p", "selected/physics/flux_balance_mse"} <= keys
    assert "selected/id/physical_relative_l2_u" not in keys
    assert schema.selected_summary_key("train/loss_total") is None
    assert schema.selected_summary_key("physics/train/loss_momentum") is None


def test_the_seeds_of_a_config_share_one_group_under_their_own_run_names() -> None:
    """Two replicates of a drying config differ in their display name alone."""
    runs = [configs.resolve(configs.transient_config(seed=seed)) for seed in (1, 2)]
    layout = runs[0]["run"]["layout"]

    organized = [schema.run_organization(run, workflow="train") for run in runs]

    assert organized == [(f"{layout['family']}/{layout['config_name']}", "train", run["run"]["name"]) for run in runs]
    assert runs[0]["run"]["name"] != runs[1]["run"]["name"]


def _organize(config: Mapping[str, Any], *, config_name: str) -> tuple[str | None, str, str]:
    """Organize ``config`` under another config name in its saved layout."""
    run = {**config["run"], "layout": {**config["run"]["layout"], "config_name": config_name}}
    return schema.run_organization({**config, "run": run}, workflow="train")


def _shortened(group: str) -> str:
    """Return the documented shortened form: 114 bytes of head, ``//`` and 12 hex digits of the full group's SHA-256."""
    return f"{group[:114]}//{hashlib.sha256(group.encode()).hexdigest()[:12]}"


def test_a_long_group_is_bounded_and_stays_one_group_per_config() -> None:
    """Keep a group above W&B's 128 bytes one group per config: its head, ``//`` and a digest; 128 bytes stay unchanged."""
    config = configs.resolve(configs.direct_config())
    family = config["run"]["layout"]["family"]
    fitting = "x" * (128 - len(family) - 1)
    long_name = "x" * 150

    group, _job_type, name = _organize(config, config_name=long_name)
    other_tail = _organize(config, config_name=f"{long_name[:-1]}y")[0]

    assert _organize(config, config_name=fitting)[0] == f"{family}/{fitting}"
    assert group == _shortened(f"{family}/{long_name}")
    assert other_tail == _shortened(f"{family}/{long_name[:-1]}y") != group
    assert name == config["run"]["name"]


def test_other_workflows_have_no_group() -> None:
    """Leave acceptance workflows ungrouped under their own job type."""
    config = configs.resolve(configs.direct_config())

    assert schema.run_organization(config, workflow="tracking_validation") == (None, "tracking_validation", config["run"]["name"])
