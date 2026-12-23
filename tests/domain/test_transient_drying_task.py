"""Protect the registered transient-drying task contract.

Responsibilities:
  - Check the input switches, registered transient metrics, serialization, and steady payload compatibility
  - Check that the registered data contract keeps its digest and only the complete contract binds the input alternatives
  - Bind the input transforms and the isotherm's humidity clip to the maintained Generation configuration

Design principles:
  - Task declarations retain authoritative field and metric contracts

This module does NOT:
  - Implement drying solvers or perform transient training
"""

from dataclasses import replace
from typing import Any

import pytest
import yaml

from src import common, datasets, domain

_OPTIONAL_KEYS = {"metric_fields", "temporal_conditioning_kinds", "training_airflow_source"}
# The registered data contract from before the input switches; no choice of network inputs may change it.
_DATA_CONTRACT_DIGEST = "ca22e2bc6ceb0b3bda83c70a4f032f390087269142f39b9c20b3b338b7a43020"


def _physical_model(name: str) -> dict[str, Any]:
    """Return one maintained physical-model YAML file."""
    path = common.paths.get_project_root() / "configs/01_generation/physical_model" / name
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"pressure": 1}, TypeError, "model_inputs.pressure"),
        ({"equilibrium_distance": "yes"}, TypeError, "model_inputs.equilibrium_distance"),
        ({"kinetics": "both"}, ValueError, "model_inputs.kinetics"),
        ({"profile": "complete"}, ValueError, "exactly"),
    ],
)
def test_model_inputs_admit_only_their_three_switches(changes: dict[str, Any], error: type[Exception], match: str) -> None:
    """Every switch has its type, and no further key is admitted."""
    selection = {"pressure": True, "equilibrium_distance": False, "kinetics": "drawn"}
    model_inputs = domain.tasks.transient_drying.ModelInputs
    assert model_inputs.from_mapping(selection).as_dict() == selection
    with pytest.raises(error, match=match):
        model_inputs.from_mapping(selection | changes)


def test_transient_drying_registers_authoritative_fields_and_metrics() -> None:
    """Keep transient channels, reconstructions, and objective semantics distinct."""
    task = domain.tasks.registry.get_task("transient_drying")

    assert task.preprocessing.normalization == domain.tasks.registry.get_task("steady_flow").preprocessing.normalization

    assert task.output_names == ("delta_T", "delta_phi", "delta_w_surf", "delta_w_int")
    assert task.metric_names == ("T", "phi", "w_surf", "w_int")
    assert tuple(field for group in task.output_groups for field in group.fields) == task.metric_names
    assert task.temporal_conditioning_kinds == ("none", "normalized_current_time")

    objective = next(metric for metric in task.default_metrics if metric.id == "normalized_drying_group_macro_rmse")
    assert (objective.kind, objective.space, objective.fields, objective.reduction, objective.direction) == (
        "group_macro_rmse",
        "physical",
        task.metric_names,
        "material_case_mean",
        "minimize",
    )
    assert {term.id: term.weight for term in task.error_terms} == {"T": 1 / 3, "phi": 1 / 3, "w_surf": 1 / 6, "w_int": 1 / 6}


def test_only_the_complete_contract_binds_the_input_alternatives() -> None:
    """The data contract keeps its registered digest with or without a model-only alternative, each of which the complete contract names."""
    task = domain.tasks.registry.get_task("transient_drying")
    fewer = replace(task, input_alternatives=task.input_alternatives[1:])

    assert task.data_contract_digest == fewer.data_contract_digest == _DATA_CONTRACT_DIGEST
    assert task.contract_payload()["input_alternatives"] == [field.as_dict() for field in task.input_alternatives]
    assert task.contract_digest != fewer.contract_digest


def test_drawn_scalars_take_the_transform_they_are_drawn_in_and_only_the_humidity_slope_and_the_rates_add_a_log() -> None:
    """Every stored scalar that is an input is standardized in its registry transform; all others but dw_eq/dphi and the rates stay linear."""
    task = domain.tasks.registry.get_task("transient_drying")
    candidates = (*task.inputs, *task.input_alternatives)
    parameters = _physical_model("registry.yaml")["parameters"]
    drawn = [field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.scalar_conditioning if field.name in task.input_names]
    expected = {name: parameters[name]["transform"] for name in drawn}
    expected |= dict.fromkeys(("dw_eq_dphi", "surface_evaporation_rate", "internal_exchange_rate"), "log")
    transforms = {field.name: domain.tasks.spec.TRAIN_TRANSFORMS[field.representation] for field in candidates}

    assert drawn == ["r_surf_0", "r_int_surf", "f_surf", "k_gr", "cp_gr_dry"]
    assert {name: transform for name, transform in transforms.items() if transform != "identity"} == expected
    assert [field.name for field in candidates if field.role == "state_derived"] == ["w_eq", "dw_eq_dT", "dw_eq_dphi", "equilibrium_distance"]
    with pytest.raises(ValueError, match="unsupported transform"):
        domain.tasks.spec.FieldSpec("T", "state", "K", "sqrt_before_train_normalization")


def test_the_network_isotherm_clips_at_the_configured_bounds() -> None:
    """The equilibrium-water inputs clip the humidity where the maintained template does."""
    fixed = _physical_model("common.yaml")["scientific_fixed_values"]
    configured = (fixed["phi_clip_min"]["value"], fixed["phi_clip_max"]["value"])
    assert configured == domain.moisture.PHI_CLIP_BOUNDS


def test_transient_task_serialization_and_steady_payload_compatibility() -> None:
    """Persist transient extensions without adding absent optional keys to steady payloads."""
    transient = domain.tasks.registry.get_task("transient_drying")
    steady = domain.tasks.registry.get_task("steady_flow")

    assert transient.resolved_contract()["digest"] == transient.contract_digest
    assert transient.resolved_contract()["data_contract_digest"] == transient.data_contract_digest
    assert _OPTIONAL_KEYS.issubset(transient.contract_payload())
    assert _OPTIONAL_KEYS.isdisjoint(steady.contract_payload())
    assert _OPTIONAL_KEYS.isdisjoint(steady.data_contract_payload())
