"""Protect the immutable registered task and its derived semantic contract.

Responsibilities:
  - Check registered fields, metric groups, immutable registry, serialization, and declaration
    rejection

Design principles:
  - Task-owned ordered declarations fail closed on schema or semantic drift

This module does NOT:
  - Compute Dataset content identity or resolve whole experiments
"""

from dataclasses import replace

import pytest

from src import domain


def test_steady_flow_contract_is_task_owned_and_scientifically_complete() -> None:
    """Protect the task's physical output groups, units, and objective meaning."""
    task = domain.tasks.registry.get_task("steady_flow")

    assert task.in_channels == len(task.input_names)
    assert task.out_channels == len(task.output_names)
    assert task.preprocessing.fit_split == "train"
    assert task.operator_dimensionality == len(task.operator_axes)

    groups = {group.id: group for group in task.output_groups}
    assert {group_id: group.fields for group_id, group in groups.items()} == {
        "pressure": ("p",),
        "velocity": ("u", "v"),
    }
    assert tuple(field for group in task.output_groups for field in group.fields) == task.output_names
    assert task.field("p").unit == "Pa"
    assert {task.field(field).unit for field in groups["velocity"].fields} == {"m/s"}

    objective = next(metric for metric in task.default_metrics if metric.kind == "group_macro_rmse")
    assert objective.id == "normalized_group_macro_rmse"
    assert (objective.space, objective.fields, objective.reduction, objective.direction) == (
        "physical",
        task.output_names,
        "material_case_mean",
        "minimize",
    )
    assert {term.id: (term.fields, term.weight) for term in task.error_terms} == {"p": (("p",), 0.5), "velocity": (("u", "v"), 0.5)}
    normalized_vector = next(metric for metric in task.default_metrics if metric.kind == "group_rmse")
    physical_vector = next(metric for metric in task.default_metrics if metric.kind == "vector_rmse")
    assert normalized_vector.fields == physical_vector.fields == groups["velocity"].fields

    resolved = task.resolved_contract()
    assert resolved["digest"] == task.contract_digest
    assert resolved["data_contract_digest"] == task.data_contract_digest
    data_contract = task.data_contract_payload()
    assert "default_metrics" not in data_contract
    assert "output_groups" not in data_contract


def test_public_domain_exports_resolve_and_unknown_tasks_fail() -> None:
    """Resolve canonical public names and reject unknown task names."""
    assert domain.tasks.registry.get_task("steady_flow").id == "steady_flow"
    with pytest.raises(ValueError, match="Unknown task"):
        domain.tasks.registry.get_task("unregistered_task")


def test_task_declarations_refuse_another_layout_repeated_names_and_misfitting_metrics(
    synthetic_task: domain.tasks.spec.TaskSpec,
) -> None:
    """A task keeps the 2D layout and unique names; its metrics, floors and groups fit its metric fields."""
    foreign_metrics = domain.tasks.spec.field_metric_specs(("feature_a",))
    for change, message in (
        ({"tensor_layout": ("channel", "batch", "y", "x")}, "current 2D layout"),
        ({"inputs": synthetic_task.inputs[:1] * 2}, "duplicate field names"),
        ({"default_metrics": foreign_metrics}, "unknown output fields"),
        ({"reference_floors": synthetic_task.reference_floors[:1]}, "reference floors must hold"),
        ({"output_groups": synthetic_task.output_groups[::-1]}, "output groups must hold"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(synthetic_task, **change)
