"""Protect command-line training overrides applied to authored configurations.

Responsibilities:
  - Check that --length replaces the authored length of either task alone
  - Check that a negative replicate seed is refused

Design principles:
  - Overrides copy the authored request and the result must still resolve through its loader
  - Overrides only bind values; the resolver rejects invalid ones before any run identity exists

This module does NOT:
  - Parse command-line text or dispatch training
  - Resolve saved-effective resume, which refuses every semantic override
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from support import configs

from src.experiments.config import experiments_config_loader as loader


@pytest.mark.parametrize("raw_factory", [configs.transient_config, configs.direct_config], ids=["drying", "steady"])
def test_the_length_override_replaces_only_the_authored_length(raw_factory: Any) -> None:
    """--length binds the whole training length, of a drying the one its normal share splits; everything else stays."""
    raw = raw_factory()
    before = copy.deepcopy(raw)

    changed = loader.apply_training_overrides(raw, length=20)

    assert raw == before
    assert changed == {**raw, "training": {**raw["training"], "length": 20}}
    assert configs.resolve(changed)["training"]["length"] == 20


def test_a_negative_replicate_seed_is_refused() -> None:
    """Reject it before any layout or seed plan derives from it."""
    with pytest.raises(loader.ConfigError, match="--seed must be a non-negative integer"):
        loader.apply_training_overrides(configs.direct_config(), seed=-1)
