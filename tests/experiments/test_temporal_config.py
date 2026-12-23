"""Explicit transient temporal configuration, model steps and identity contracts.

Responsibilities:
  - Check explicit temporal policies in hours and sampling/conditioning identity changes
  - Check the resolution of ``data.time_steps_h`` and the whole-multiple rule for every configured duration
  - Check that the model steps bind the allocation digest, resume, the run name token and the saved-config admission

Design principles:
  - Missing policies fail rather than being inferred
  - Each refusal branch is one small synthetic request

This module does NOT:
  - Construct temporal tensors or execute rollout training
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from support import configs

from src import datasets, experiments, learning
from src.experiments.config import experiments_config_loader as loader
from src.experiments.config import experiments_config_naming as naming


def _temporal_config(*, sampling: dict[str, object], conditioning: str) -> dict[str, object]:
    """Resolve one complete test-owned temporal experiment branch."""
    return loader._resolve_temporal_config(
        {
            "sampling": sampling,
            "temporal_conditioning": {"kind": conditioning},
        }
    )


def _stage_a_only(steps: list[Any]) -> dict[str, Any]:
    """Return the compact stage-A-only request with the given model steps."""
    raw = configs.transient_stage_a_only_config()
    raw["data"]["time_steps_h"] = steps
    return raw


def test_temporal_config_requires_both_explicit_policies() -> None:
    """Reject missing modes and serialize exact one-step and rollout choices in hours."""
    one_step = _temporal_config(
        sampling={"mode": "one_step_transition"},
        conditioning="normalized_current_time",
    )
    rollout = _temporal_config(
        sampling={
            "mode": "rollout_window",
            "rollout_length_h": 4,
            "window_stride_h": 2,
            "window_offset_h": 1,
        },
        conditioning="none",
    )

    assert one_step == {
        "sampling": {"mode": "one_step_transition"},
        "temporal_conditioning": {"kind": "normalized_current_time"},
    }
    assert rollout["sampling"] == {
        "mode": "rollout_window",
        "rollout_length_h": 4.0,
        "window_stride_h": 2.0,
        "window_offset_h": 1.0,
    }
    assert rollout["temporal_conditioning"] == {"kind": "none"}
    with pytest.raises(ValueError, match="keys must be exactly"):
        loader._resolve_temporal_config({"sampling": {"mode": "one_step_transition"}})
    with pytest.raises(ValueError, match="rollout_length_h"):
        loader._resolve_temporal_config({"sampling": {"mode": "rollout_window"}, "temporal_conditioning": {"kind": "none"}})
    with pytest.raises(TypeError, match="explicit transient_sampling"):
        datasets.runtime.factory.DatasetRequest(
            dataset_id="synthetic_transient",
            dataset_view="transient_drying",
        )
    with pytest.raises(ValueError, match="cannot include transient_sampling"):
        datasets.runtime.factory.DatasetRequest(
            dataset_id="synthetic_steady",
            dataset_view="steady_flow",
            transient_sampling=datasets.contracts.transient.TransientSamplingSpec(mode="one_step_transition"),
        )


def test_sampling_and_conditioning_changes_update_run_and_resume_identity() -> None:
    """Bind temporal policy, window values, and conditioning mode to identities."""
    one_step = {
        "task": "transient_drying",
        "temporal": _temporal_config(
            sampling={"mode": "one_step_transition"},
            conditioning="normalized_current_time",
        ),
    }
    rollout = {
        "task": "transient_drying",
        "temporal": _temporal_config(
            sampling={
                "mode": "rollout_window",
                "rollout_length_h": 4,
                "window_stride_h": 1,
                "window_offset_h": 0,
            },
            conditioning="normalized_current_time",
        ),
    }
    no_conditioning = {
        "task": "transient_drying",
        "temporal": _temporal_config(
            sampling={"mode": "one_step_transition"},
            conditioning="none",
        ),
    }

    for changed in (rollout, no_conditioning):
        assert learning.training.checkpoint.config_digest(one_step) != learning.training.checkpoint.config_digest(changed)


def test_model_steps_resolve_canonical_ascending_hours() -> None:
    """An unordered list of integer and float hours resolves to distinct ascending floats."""
    resolved = configs.resolve(_stage_a_only([1, 0.25]))

    assert resolved["data"]["time_steps_h"] == [0.25, 1.0]
    assert all(type(step) is float for step in resolved["data"]["time_steps_h"])


@pytest.mark.parametrize(
    "steps",
    [[], [1.0, 1.0], [0.0], [-0.5], [True], [10**309], "1.0"],
    ids=["empty", "duplicate", "zero", "negative", "bool", "beyond-float", "not-a-list"],
)
def test_model_steps_refuse_invalid_lists(steps: Any) -> None:
    """Every malformed step list is refused by its path."""
    with pytest.raises(loader.ConfigError, match=r"data\.time_steps_h"):
        configs.resolve(_stage_a_only(steps))


def test_transient_requires_and_steady_refuses_model_steps() -> None:
    """A transient chain without steps names the path; steady flow has no time axis."""
    transient = configs.transient_stage_a_only_config()
    del transient["data"]["time_steps_h"]
    steady = configs.direct_config()
    steady["data"]["time_steps_h"] = [1.0]

    with pytest.raises(loader.ConfigError, match=r"data\.time_steps_h"):
        configs.resolve(transient)
    with pytest.raises(loader.ConfigError, match="steady flow has no time axis"):
        configs.resolve(steady)


def test_durations_must_be_whole_calls_of_every_step() -> None:
    """A sampling window or curriculum horizon that is not a whole multiple of a step is refused; whole multiples resolve."""
    rno = configs.transient_stage_a_only_config(model_kind="rno")
    rno["data"]["time_steps_h"] = [1.0, 1.5]
    plan = configs.transient_matched_config()
    plan["data"]["time_steps_h"] = [0.5, 1.0]

    with pytest.raises(loader.ConfigError, match=r"temporal\.sampling at the model step 1\.5 h"):
        configs.resolve(rno)
    assert configs.resolve_plan(copy.deepcopy(plan)).b["data"]["time_steps_h"] == [0.5, 1.0]
    # B's 8 h window is two calls of a 4 h step, but its 2 h curriculum horizon is half a call.
    plan["data"]["time_steps_h"] = [4.0]
    plan["training"]["b"]["sampling"] = {"mode": "rollout_window", "rollout_length_h": 8.0, "window_stride_h": 8.0, "window_offset_h": 0.0}
    with pytest.raises(loader.ConfigError, match=r"training\.curriculum: .*not a whole multiple"):
        configs.resolve_plan(plan)


def test_model_steps_bind_allocation_digest_resume_and_name_token() -> None:
    """Two runs differing only in their steps are two experiments, neither resumes the other; an authored step list names its config."""
    hourly = configs.resolve(_stage_a_only([1.0]))
    quarter = configs.resolve(_stage_a_only([0.25, 1.0]))

    assert loader.allocation_digest(hourly) != loader.allocation_digest(quarter)
    assert learning.training.checkpoint.config_digest(hourly) != learning.training.checkpoint.config_digest(quarter)
    with pytest.raises(ValueError, match=r"data\.time_steps_h"):
        experiments.run.validate_resume_config(quarter, hourly)
    assert naming.config_name(quarter, {"data": {"time_steps_h": [1, 0.25]}}).endswith("__dt-0p25-1")
    # Every step keeps its digits: 0.2501 h is another step than 0.25 h and names another config.
    assert naming.config_name(quarter, {"data": {"time_steps_h": [0.2501]}}).endswith("__dt-0p2501")


def _legacy_task_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Return the transient task contract of a run saved before model steps: startup-support inputs instead of the step means."""
    startup = [
        ("startup_support_time_offset", "h"),
        ("T_in_bc_startup_support", "K"),
        ("omega_in_bc_startup_support", "kg/kg"),
        ("startup_support_present", "1"),
    ]
    inputs = []
    for field in contract["inputs"]:
        if not field["name"].endswith("_step_mean"):
            inputs.append(field)
        if field["name"] == "T_amb":
            inputs += [{**field, "name": name, "unit": unit} for name, unit in startup]
    return {**contract, "inputs": inputs}


def test_saved_config_without_model_steps_is_refused_for_retraining() -> None:
    """A transient config saved before model steps in hours, with that contract's startup-support inputs, is refused naming retraining."""
    saved = configs.resolve(configs.transient_stage_a_only_config())
    del saved["data"]["time_steps_h"]
    saved["task_contract"] = _legacy_task_contract(saved["task_contract"])

    with pytest.raises(loader.ConfigError, match="retrain the run"):
        loader.validate_resolved_config(saved, verify_layout_identity=False)
