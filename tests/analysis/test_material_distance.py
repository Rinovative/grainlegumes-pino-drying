"""Protect the distance of a material from the Train materials.

Responsibilities:
  - Check the distance in Train standard deviations, its mean and maximum, and that a property without Train spread does not count
  - Check that the property values are the ones Generation draws, the bed porosity with its trend and scatter included
  - Check that a plan draws the same number of natural cases of every material and reports the target moisture separately

Design principles:
  - The measure itself is checked on test-owned samples, the drawn values against the inputs generated for the same case

This module does NOT:
  - Judge which material of a maintained plan is far from Train
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

from src import common, generation
from src.analysis.generation_inputs import generation_input_material_distance as material_distance

if TYPE_CHECKING:
    from pathlib import Path


def _samples() -> dict[str, pd.DataFrame]:
    """Return two drawn cases of two Train materials, which share one fixed property, and of one material outside of them."""
    return {
        "a": pd.DataFrame({"Moved": [0.0, 2.0], "Near": [0.0, 4.0], "Fixed": [0.1, 0.1]}),
        "b": pd.DataFrame({"Moved": [1.0, 3.0], "Near": [0.0, 4.0], "Fixed": [0.1, 0.1]}),
        "far": pd.DataFrame({"Moved": [5.0, 6.0], "Near": [2.0, 4.0], "Fixed": [0.7, 0.7]}),
    }


def test_distances_count_train_standard_deviations_of_the_properties_that_vary_over_train() -> None:
    """Train has mean 1.5 and variance 1.25 of the moved property, 2 and 4 of the near one, and no unit for the fixed one."""
    result = material_distance.material_distances(_samples(), train=["a", "b"])
    moved, near = 4.0 / math.sqrt(1.25), 0.5
    assert list(result.distances["far"]) == [pytest.approx(moved), pytest.approx(near), "unavailable"]
    assert list(result.distances.loc["Fixed"]) == ["unavailable"] * 3
    assert dict(result.summary.loc["far"]) == pytest.approx({"Mean": (moved + near) / 2.0, "Maximum": moved, "Contributing properties": 2})


@pytest.mark.parametrize("train", [[], ["missing"]])
def test_the_train_materials_must_be_drawn(train: list[str]) -> None:
    with pytest.raises(ValueError, match="Train materials"):
        material_distance.material_distances(_samples(), train=train)


def test_the_property_values_are_those_the_inputs_of_the_case_are_generated_with(generation_config_factory: Any, tmp_path: Path) -> None:
    config_path, _template = generation_config_factory(natural_count=2)
    (batch,) = generation.cases.config.load_campaign_config(config_path).batches
    drawn = material_distance.drawn_properties(batch)
    payload = generation.cases.case.generate_case_input_bundle(batch, 2, tmp_path / "case").case_payload
    assert drawn.shape == (2, 12)
    assert drawn["Permeability · Scale"][1] == math.log(payload["sampled_values"]["kappa_mean"])
    assert drawn["Porosity · Mean of the bed"][1] == payload["spatial_diagnostics"]["porosity"]["eps_reference"]


def test_a_plan_draws_the_same_number_of_natural_cases_of_every_material(monkeypatch: pytest.MonkeyPatch) -> None:
    """The counts and the parameter OOD of the plan do not enter; the target moisture stands beside the distances."""
    plans = common.paths.get_project_root() / "configs/02_datasets"
    original, drawn = material_distance.drawn_properties, []

    def record(batch: Any) -> pd.DataFrame:
        drawn.append((batch.sampling_regime, len(batch.case_indices)))
        return original(batch)

    monkeypatch.setattr(material_distance, "_CASES_PER_MATERIAL", 3)
    monkeypatch.setattr(material_distance, "drawn_properties", record)
    result = material_distance.plan_material_distances(plans / "transient_drying/smoke.yaml")
    assert drawn == [("test", 3)] * len(result.summary)
    assert list(result.distances.columns) == list(result.summary.index)
    assert result.summary["Target moisture, wet basis [-]"].between(0.0, 1.0).all()
    with pytest.raises(ValueError, match="transient_drying plan"):
        material_distance.plan_material_distances(plans / "steady_flow/smoke.yaml")
