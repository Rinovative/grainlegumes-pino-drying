"""Explicit transient temporal configuration, model steps and identity contracts.

Responsibilities:
  - Check explicit temporal policies in hours and sampling/conditioning identity changes
  - Check the resolution of ``data.time_steps_h`` and the whole-multiple rule for every configured duration
  - Check the rules of the two training parts: share, window, update size, start rate and memory batch
  - Check that the model steps bind the allocation digest, resume and the run name token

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


def _with_steps(steps: list[Any]) -> dict[str, Any]:
    """Return the compact drying request without a rollout part and with the given model steps."""
    raw = configs.transient_config()
    raw["training"]["normal_share"] = 1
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
    resolved = configs.resolve(_with_steps([1, 0.25]))

    assert resolved["data"]["time_steps_h"] == [0.25, 1.0]
    assert all(type(step) is float for step in resolved["data"]["time_steps_h"])


@pytest.mark.parametrize("steps", [[], [1.0, 1.0], [0.0], "1.0"], ids=["empty", "duplicate", "zero", "not-a-list"])
def test_model_steps_refuse_invalid_lists(steps: Any) -> None:
    """Every malformed step list is refused by its path."""
    with pytest.raises(loader.ConfigError, match=r"data\.time_steps_h"):
        configs.resolve(_with_steps(steps))


def test_a_memory_window_must_be_whole_calls_of_every_step() -> None:
    """A window that is not a whole multiple of a step is refused with the step named."""
    rno = configs.transient_config(model_kind="rno")
    rno["data"]["time_steps_h"] = [1.0, 1.5]

    with pytest.raises(loader.ConfigError, match=r"temporal\.sampling at the model step 1\.5 h"):
        configs.resolve(rno)


@pytest.mark.parametrize(("model_kind", "other"), [("urno", "fno"), ("fno", "urno")])
def test_the_sampling_of_the_normal_part_follows_model_recurrence(model_kind: str, other: str) -> None:
    """Recurrent models must see whole trajectories; stateless models must not."""
    raw = configs.transient_config(model_kind=model_kind)
    raw["temporal"]["sampling"] = configs.transient_config(model_kind=other)["temporal"]["sampling"]

    with pytest.raises(loader.ConfigError, match="trajectory"):
        configs.resolve(raw)


@pytest.mark.parametrize(
    ("training", "match"),
    [
        ({"normal_share": 0}, r"training\.normal_share must be a number in \(0, 1\]"),
        ({"normal_share": 0.3}, r"training\.normal_share 0\.3 of the length 24 is 7\.2; the part must be whole"),
        ({"units_per_update": 3}, r"training\.units_per_update 3 must hold one whole rollout window"),
        ({"start_state_noise": -0.5}, r"training\.start_state_noise must be a finite non-negative"),
        ({"rollout": {"length_h": 4.5, "lr_scale": 1.0, "memory_batch": 1}}, r"training\.rollout\.length_h.*not a whole multiple"),
        ({"rollout": {"length_h": 4.0, "lr_scale": 0, "memory_batch": 1}}, r"training\.rollout\.lr_scale must be a positive finite"),
        ({"rollout": {"length_h": 4.0, "lr_scale": 1.0, "memory_batch": 0}}, r"training\.rollout\.memory_batch must be a positive integer"),
        ({"rollout": {"horizon_h": 4.0, "growing": True, "lr_scale": 1.0, "memory_batch": 1}}, r"training\.rollout must state exactly"),
    ],
    ids=["zero-share", "fractional-part", "update-below-a-window", "noise", "window-between-steps", "lr-scale", "memory-batch", "unknown-key"],
)
def test_impossible_training_parts_are_refused_before_a_run_exists(training: dict[str, Any], match: str) -> None:
    """Every rule of the two parts has its own refusal by the path of its key."""
    raw = configs.transient_config()
    raw["training"].update(training)

    with pytest.raises(loader.ConfigError, match=match):
        configs.resolve(raw)


@pytest.mark.parametrize(("model_kind", "share"), [("rno", 0.5), ("fno", 1)], ids=["trajectories-of-a-recurrent-model", "no-rollout-part"])
def test_an_update_below_a_window_is_admitted_where_no_window_can_be_cut(model_kind: str, share: float) -> None:
    """A recurrent update holds whole trajectories, and a training without a rollout part has no window; the saved config resolves to itself."""
    raw = configs.transient_config(model_kind=model_kind)
    raw["training"].update(units_per_update=1, normal_share=share)

    resolved = configs.resolve(raw)

    assert loader.validate_resolved_config(copy.deepcopy(resolved)) == resolved


def test_model_steps_bind_allocation_digest_resume_and_name_token() -> None:
    """Two runs differing only in their steps are two experiments, neither resumes the other; an authored step list names its config."""
    hourly = configs.resolve(_with_steps([1.0]))
    quarter = configs.resolve(_with_steps([0.25, 1.0]))

    assert loader.allocation_digest(hourly) != loader.allocation_digest(quarter)
    assert learning.training.checkpoint.config_digest(hourly) != learning.training.checkpoint.config_digest(quarter)
    with pytest.raises(ValueError, match=r"data\.time_steps_h"):
        experiments.run.validate_resume_config(quarter, hourly)
    assert naming.config_name(quarter, {"data": {"time_steps_h": [1, 0.25]}}).endswith("__dt-0p25-1")
    # Every step keeps its digits: 0.2501 h is another step than 0.25 h and names another config.
    assert naming.config_name(quarter, {"data": {"time_steps_h": [0.2501]}}).endswith("__dt-0p2501")
