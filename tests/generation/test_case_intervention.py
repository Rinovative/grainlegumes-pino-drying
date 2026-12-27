"""Protect the sampling intervention: one declared change of a sampled case, admitted or refused by its support.

Responsibilities:
  - Check an accepted override, an infeasible value, an unknown parameter, and a conditional support edge
  - Check that the scope check refuses undeclared changes
  - Check that a case with another heater plan is prepared for COMSOL from its own bundle, without a Source

Design principles:
  - Values come from the batch's own registry and feasible ranges, never from production constants

This module does NOT:
  - Run COMSOL
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from support.generation_fixtures import lentil_generation_config

from src.generation.cases import generation_cases_case as case_service
from src.generation.cases import generation_cases_sampling as sampling
from src.generation.runtime import generation_runtime_preparation as preparation

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_ANISOTROPY = "permeability.anisotropy.ratio_excess"
_HEATER = "heater.rise_mean"
_CHAINS = (
    ("bed.structure.fine_len_x_rel", "bed.structure.fine_len_y_rel"),
    ("initial_moisture.structure.fine_len_x_rel", "initial_moisture.structure.fine_len_y_rel"),
    ("initial_moisture.mean_db", "initial_moisture.amplitude_db"),
)


def _registry(config: Any) -> dict[str, Any]:
    return config.scientific_values["material"]["parameter_registry"]


def test_an_accepted_override_changes_only_the_declared_primitive_and_its_dependents(
    generation_config_factory: Callable[..., tuple[Path, Path]],
) -> None:
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    base = sampling.sample_case(config, 1)
    lower, upper = sampling.feasible_range(config, 1, _ANISOTROPY)
    value = lower + 0.25 * (upper - lower)
    assert value != base.values[_ANISOTROPY]
    intervened = sampling.sample_case(config, 1, intervention={_ANISOTROPY: value})
    assert intervened.values[_ANISOTROPY] == value
    sampling.require_intervention_scope(_registry(config), base.values, intervened.values, declared=frozenset({_ANISOTROPY}))
    assert {name for name in base.values if base.values[name] != intervened.values[name]} == {_ANISOTROPY}
    with pytest.raises(sampling.InterventionScopeError):
        sampling.require_intervention_scope(_registry(config), base.values, intervened.values, declared=frozenset())


@pytest.mark.parametrize("name", ["no.such.parameter", "T_init"])
def test_an_unknown_or_derived_parameter_is_refused(generation_config_factory: Callable[..., tuple[Path, Path]], name: str) -> None:
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=2)
    with pytest.raises(sampling.UnknownInterventionParameterError):
        sampling.sample_case(config, 1, intervention={name: 1.0})


def test_a_value_outside_the_registry_support_is_infeasible(generation_config_factory: Callable[..., tuple[Path, Path]]) -> None:
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    entry = _registry(config)[_ANISOTROPY]
    above = float(entry["upper"]) + 0.5 * (float(entry["upper"]) - float(entry["lower"]))
    with pytest.raises(sampling.InfeasibleInterventionError):
        sampling.sample_case(config, 1, intervention={_ANISOTROPY: above})


def test_the_feasible_range_stops_at_a_conditional_edge_and_a_value_beyond_it_is_infeasible(
    generation_config_factory: Callable[..., tuple[Path, Path]],
) -> None:
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=2)
    registry = _registry(config)
    # Move a chain companion to each of its feasible edges until the dependent's range is cut short of its registry support.
    edges = []
    for driver, target in _CHAINS:
        for driver_value in sampling.feasible_range(config, 1, driver):
            lower, upper = sampling.feasible_range(config, 1, target, background={driver: driver_value})
            reg_lower, reg_upper = float(registry[target]["lower"]), float(registry[target]["upper"])
            if upper < reg_upper * (1 - 1e-6):
                edges.append((driver, driver_value, target, upper, upper + 0.01 * (reg_upper - upper)))
            if lower > reg_lower * (1 + 1e-6):
                edges.append((driver, driver_value, target, lower, lower - 0.01 * (lower - reg_lower)))
    assert edges
    for driver, driver_value, target, edge, beyond in edges:
        accepted = sampling.sample_case(config, 1, intervention={driver: driver_value, target: edge})
        assert accepted.values[target] == edge
        with pytest.raises(sampling.InfeasibleInterventionError):
            sampling.sample_case(config, 1, intervention={driver: driver_value, target: beyond})


def test_the_same_case_with_another_heater_plan_is_prepared_for_comsol_from_its_bundle(
    generation_config_factory: Callable[..., tuple[Path, Path]], tmp_path: Path
) -> None:
    """The changed plan reaches the files COMSOL reads, the bed stays the same; a bundle of another batch is refused."""
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=2)
    lower, upper = sampling.feasible_range(config, 1, _HEATER)
    texts = {}
    for name, value in (("low", lower + 0.25 * (upper - lower)), ("high", lower + 0.75 * (upper - lower))):
        bundle = case_service.generate_case_input_bundle(config, 1, tmp_path / name, intervention={_HEATER: value})
        prepared = preparation.prepare_bundle_work_directory(config, tmp_path / name, storage_root=tmp_path / "storage", work_root=tmp_path / "work")
        assert prepared.bundle.case_input_id == bundle.case_input_id
        texts[name] = {path.name: path.read_bytes() for path in prepared.work_directory.glob("*.csv")}
    assert {name for name in texts["low"] if texts["low"][name] != texts["high"][name]} == {"schedule.csv"}
    steady = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=2)
    with pytest.raises(ValueError, match="belongs to batch"):
        preparation.prepare_bundle_work_directory(steady, tmp_path / "low", storage_root=tmp_path / "storage", work_root=tmp_path / "work")
