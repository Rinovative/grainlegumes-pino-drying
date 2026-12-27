"""Verify steady-flow artifact generation against current provenance.

Responsibilities:
  - Check field and unit propagation, normalized statistics, dimensionless physics, and permeability reconstruction
  - Check the published evidence of a non-finite case, the refusal of a changed payload or table, and the case payload names
  - Check the role plan of an admitted split and that a build evaluates only the roles its caller names

Design principles:
  - Task-owned semantics remain consistent across batch partitions

This module does NOT:
  - Test cache locking races or visualization behavior
"""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pytest
import torch
from support.scaling import steady_scaling
from support.synthetic_task import synthetic_split_payload
from torch import nn

from src import analysis, datasets, domain, learning
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract

if TYPE_CHECKING:
    from pathlib import Path

# Campaign-local case number 3 and global Dataset position 5 differ on purpose.
_CASE_ID = "lentil__case_0003__fe83e052fbf2"
_OTHER_CASE_ID = "field_pea__case_0001__0123456789ab"
_THIRD_CASE_ID = "chickpea__case_0002__abcdef012345"
_STEADY_SHAPE = (9, 11)
_STEADY_INLET_PRESSURE = 2.0
_NONFINITE_INDEX = (3, 4)


class _SteadyProjection(nn.Module):
    """Return a deterministic task-ordered manufactured steady-flow state."""

    def __init__(self, task: domain.tasks.spec.TaskSpec) -> None:
        super().__init__()
        self.task = task

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Construct pressure and velocity values by TaskSpec field names."""
        x_values = value[:, self.task.input_names.index("x")]
        y_values = value[:, self.task.input_names.index("y")]
        zeros = torch.zeros_like(x_values)
        pressure = next(group for group in self.task.output_groups if group.id == "pressure")
        velocity = next(group for group in self.task.output_groups if group.id == "velocity")
        output_by_field = dict.fromkeys(self.task.output_names, zeros)
        output_by_field[pressure.fields[0]] = x_values
        output_by_field[velocity.fields[0]] = x_values
        # A height-dependent v makes the cross-section flux balance observable.
        output_by_field[velocity.fields[1]] = 1e-3 * y_values
        return torch.stack([output_by_field[field] for field in self.task.output_names], dim=1)


class _NonfiniteSteadyProjection(_SteadyProjection):
    """Return the manufactured state with one NaN ``u`` value in the last case of each batch."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Replace exactly one velocity value by NaN without touching other cases."""
        output = super().forward(value)
        output[-1, self.task.output_names.index("u"), *_NONFINITE_INDEX] = float("nan")
        return output


def _attach_objective_contract(
    provenance: dict[str, Any],
    *,
    task: domain.tasks.spec.TaskSpec,
    train_scale: float,
) -> None:
    """Attach task-owned groups and the saved-normalizer evidence of one common Train scale in place."""
    selection = provenance["selection"]
    count = selection.get("effective_case_count")
    digest = selection.get("effective_ordered_source_indices_sha256")
    selection.update(
        {
            "full_selected_case_count": count,
            "generation_limit": None,
            "full_ordered_source_indices_sha256": digest,
        }
    )
    provenance["evaluator"].update(
        {
            "metrics": [metric.as_dict(all_fields=task.output_names) for metric in task.default_metrics],
            "objective": next(metric for metric in task.default_metrics if metric.kind == "group_macro_rmse").as_dict(all_fields=task.output_names),
            "output_groups": analysis.artifacts.contracts.output_group_payload(task.output_groups),
            "metric_evidence": analysis.artifacts.contracts.metric_evidence_provenance(task),
        }
    )
    provenance["normalizer"] = {
        "output_scales": dict.fromkeys(task.output_names, train_scale),
    }


def _steady_artifact(
    tmp_path: Path,
    model: nn.Module,
    *,
    case_ids: tuple[str, ...] = (_CASE_ID,),
    target: torch.Tensor | None = None,
    call_case_ids: tuple[str, ...] | None = None,
    source_meta: dict[str, Any] | None = None,
    partition: tuple[int, ...] | None = None,
    train_scale: float = 1.0,
) -> tuple[pd.DataFrame, Path, dict[str, Any]]:
    """Generate one steady artifact of manufactured cases, batched by ``partition``, and return its rows, root and request provenance."""
    task = domain.tasks.steady_flow.STEADY_FLOW
    y_values = torch.linspace(0.0, 1.0, _STEADY_SHAPE[0])
    x_values = torch.linspace(0.0, 2.0, _STEADY_SHAPE[1])
    y_grid, x_grid = torch.meshgrid(y_values, x_values, indexing="ij")
    zeros = torch.zeros_like(x_grid)
    coordinate_values = iter((x_grid, y_grid))
    input_by_field: dict[str, torch.Tensor] = {}
    for field in task.inputs:
        if field.role == "coordinate":
            input_by_field[field.name] = next(coordinate_values)
        elif field.role == "permeability" and "cross_component" in field.representation:
            input_by_field[field.name] = zeros
        elif field.role == "permeability":
            input_by_field[field.name] = torch.full_like(x_grid, -4.0)
        elif field.role == "porosity":
            input_by_field[field.name] = 0.25 + 0.25 * x_grid
        elif field.role == "boundary":
            input_by_field[field.name] = torch.where(y_grid == y_grid.amin(), _STEADY_INLET_PRESSURE, 0.0)
        else:
            msg = f"unsupported steady-flow fixture role: {field.role}"
            raise AssertionError(msg)
    count = len(case_ids)
    inputs = torch.stack([input_by_field[field] for field in task.input_names], dim=0).unsqueeze(0).repeat(count, 1, 1, 1)
    targets = torch.zeros((count, task.out_channels, *_STEADY_SHAPE)) if target is None else target.expand(count, -1, -1, -1)
    sample_ids = [f"manufactured-{index}" for index in range(count)]
    bounds = np.cumsum((0, *(partition or (count,)))).tolist()
    loader = [
        {
            "x": inputs[start:stop],
            "y": targets[start:stop],
            "source_index": torch.arange(start, stop),
            "split_local_index": torch.arange(start, stop),
            "meta": source_meta
            or {
                "sample_id": sample_ids[start:stop],
                "simulation_case_id": list(case_ids[start:stop]),
                "material_family": ["lentil"] * (stop - start),
            },
        }
        for start, stop in itertools.pairwise(bounds)
    ]
    root = tmp_path / "steady"
    provenance = {
        "run": {"name": "steady", "task": task.id},
        "model": {"parameter_counts": {"total": 1, "trainable": 1}},
        "split_role": "eval",
        "dataset": _role_plan(case_ids).dataset_provenance(),
        "selection": {
            "effective_case_count": count,
            "effective_ordered_source_indices_sha256": analysis.artifacts.contracts.ordered_indices_sha256(range(count)),
        },
        "evaluator": {
            "input_fields": list(task.input_names),
            "input_units": {field.name: field.unit for field in task.inputs},
            "output_fields": list(task.output_names),
            "output_units": {field.name: field.unit for field in task.outputs},
            "physics_kind": task.physics.kind,
        },
        "physics": analysis.artifacts.contracts.steady_physics_provenance(task),
    }
    _attach_objective_contract(provenance, task=task, train_scale=train_scale)
    table, _parquet_path = analysis.artifacts.generation.generate_artifacts(
        task=task,
        model=model,
        loader=loader,
        scaling=steady_scaling(_STEADY_SHAPE, state_std=train_scale),
        device=torch.device("cpu"),
        save_root=root,
        provenance=provenance,
        case_ids=list(case_ids if call_case_ids is None else call_case_ids),
    )
    return table.rows, root, provenance


def _role_plan(case_ids: tuple[str, ...]) -> Any:
    """Return a one-source ID role over ``case_ids`` in their given order."""
    return analysis.artifacts.plan.ArtifactRolePlan(
        split="eval",
        dataset_role="id",
        dataset_name="steady",
        source_dataset_ids=("steady",),
        source_identities=({"dataset_id": "steady", "case_ids": list(case_ids)},),
        case_ids_by_source=(tuple(case_ids),),
        membership_digests=("c" * 64,),
    )


def test_steady_artifact_stores_dimensionless_physics_semantics(tmp_path: Path) -> None:
    """
    Keep momentum, flux-balance, and pressure-boundary artifacts explicit.

    Every scalar must be the declared reduction of its stored residual array or
    boundary values, scaled by the prescribed inlet pressure.
    """
    task = domain.tasks.steady_flow.STEADY_FLOW
    groups_by_id = {group.id: group for group in task.output_groups}
    (pressure_field,) = groups_by_id["pressure"].fields
    velocity_fields = groups_by_id["velocity"].fields
    pressure_index = task.output_names.index(pressure_field)
    velocity_indices = [task.output_names.index(field) for field in velocity_fields]
    velocity_units = {task.field(field).unit for field in velocity_fields}
    assert len(velocity_units) == 1
    velocity_unit = next(iter(velocity_units))
    height, width = _STEADY_SHAPE
    inlet_pressure = _STEADY_INLET_PRESSURE
    frame, root, _provenance = _steady_artifact(tmp_path, _SteadyProjection(task))
    row = frame.iloc[0]
    required_scalars = {
        "momentum_residual_mse",
        "flux_balance_mse",
        "pressure_boundary_mse",
        "pressure_inlet_mse",
        "pressure_outlet_mean_square",
    }
    assert required_scalars.issubset(frame.columns)
    payload_path = analysis.artifacts.contracts.resolve_case_payload_path(root, row["npz_path"])
    with np.load(payload_path, allow_pickle=False) as payload:
        assert {"Rx", "Ry", "flux_balance", "coordinates"}.issubset(payload.files)
        for name, shape in (("Rx", (height, width)), ("Ry", (height, width)), ("flux_balance", (height,))):
            assert payload[name].shape == shape
            assert np.issubdtype(payload[name].dtype, np.floating)
            assert np.isfinite(payload[name]).all()
        crop = analysis.artifacts.contracts.EVAL_PAD
        interior = np.s_[crop:-crop, crop:-crop]
        expected_momentum = float(np.mean(payload["Rx"][interior] ** 2 + payload["Ry"][interior] ** 2))
        assert row["momentum_residual_mse"] == pytest.approx(expected_momentum)
        assert row["flux_balance_mse"] == pytest.approx(float(np.mean(payload["flux_balance"] ** 2)))
        assert row["flux_balance_mse"] > 0.0
        expected_speed = np.sqrt(np.square(payload["pred"][velocity_indices]).sum(axis=0))
        np.testing.assert_allclose(payload["pred"][-1], expected_speed)
        assert payload["artifact_units"][-1] == velocity_unit
        pressure = payload["pred"][pressure_index]
        pressure_boundary = payload["p_in_bc"][0]
        expected_inlet = float(np.mean((pressure[0] - pressure_boundary[0]) ** 2)) / inlet_pressure**2
        expected_outlet_mean_square = float(np.mean(pressure[-1]) / inlet_pressure) ** 2
        outlet_pointwise_mse = float(np.mean(pressure[-1] ** 2)) / inlet_pressure**2
    assert row["pressure_inlet_mse"] == pytest.approx(expected_inlet)
    assert row["pressure_outlet_mean_square"] == pytest.approx(expected_outlet_mean_square)
    assert row["pressure_outlet_mean_square"] != pytest.approx(outlet_pointwise_mse)
    assert row["pressure_boundary_mse"] == pytest.approx(row["pressure_inlet_mse"] + row["pressure_outlet_mean_square"])


def test_steady_artifact_relative_h1_is_the_shared_case_metric_in_metres(tmp_path: Path) -> None:
    """
    Bind the artifact ``physical_relative_h1`` to the shared per-case relative H1.

    The case value is the group-weighted mean of the per-field relative H1 of the shared
    statistics with the physical spacing (dy, dx) = (1/8, 1/5) m read from the inputs.
    """
    task = domain.tasks.steady_flow.STEADY_FLOW
    y_values = torch.linspace(0.0, 1.0, _STEADY_SHAPE[0])
    x_values = torch.linspace(0.0, 2.0, _STEADY_SHAPE[1])
    y_grid, x_grid = torch.meshgrid(y_values, x_values, indexing="ij")
    target = torch.stack([1.0 + 0.3 * (index + 1) * torch.sin(2.0 * x_grid + y_grid) + y_grid**2 for index in range(task.out_channels)]).unsqueeze(0)
    model = _SteadyProjection(task)
    frame, _root, _provenance = _steady_artifact(tmp_path, model, target=target)

    inputs = {"x": x_grid[None, None], "y": y_grid[None, None]}
    # The identity scaling leaves the model's dimensionless output to be multiplied by the case's inlet pressure P.
    encoded = torch.cat([inputs[name] if name in inputs else torch.zeros_like(x_grid)[None, None] for name in task.input_names], dim=1)
    prediction = _STEADY_INLET_PRESSURE * model(encoded)
    metrics = learning.metrics.metrics
    sums = metrics.field_statistics(prediction.double(), target.double(), grid_spacing=(0.125, 0.2))[0]
    per_field = {
        field: metrics.case_relative_norm(sums[index], norm="h1", floor=task.reference_floor(field)) for index, field in enumerate(task.output_names)
    }
    assert frame["physical_relative_h1"].iloc[0] == pytest.approx(metrics.group_weighted_mean(per_field, task.output_groups), rel=1e-5)


def test_steady_artifact_rows_and_objective_do_not_depend_on_the_batch_partition(tmp_path: Path) -> None:
    """
    Keep per-case rows and the group objective independent of how distinct cases are batched.

    Unequal batches must neither weight batches equally nor assign one case's metrics to another.
    """
    task = domain.tasks.steady_flow.STEADY_FLOW
    case_ids = (_CASE_ID, _OTHER_CASE_ID, _THIRD_CASE_ID)
    y_values = torch.linspace(0.0, 1.0, _STEADY_SHAPE[0])
    x_values = torch.linspace(0.0, 2.0, _STEADY_SHAPE[1])
    y_grid, x_grid = torch.meshgrid(y_values, x_values, indexing="ij")
    channels = torch.arange(1, task.out_channels + 1, dtype=torch.float32)[:, None, None]
    target = torch.stack([1.0 + 0.4 * (case + 1) * torch.sin(channels * x_grid + y_grid) for case in range(len(case_ids))])
    model = _SteadyProjection(task)
    whole, whole_root, _provenance = _steady_artifact(tmp_path / "whole", model, case_ids=case_ids, target=target)
    split, split_root, _provenance = _steady_artifact(tmp_path / "split", model, case_ids=case_ids, target=target, partition=(2, 1))

    metric_columns = [column for column in whole.columns if whole[column].dtype.kind == "f"]
    assert whole["physical_relative_l2"].nunique() == len(case_ids)
    pd.testing.assert_frame_equal(split[metric_columns], whole[metric_columns], rtol=1e-6)
    whole_value, split_value = (
        json.loads(analysis.artifacts.contracts.artifact_provenance_path(root).read_text(encoding="utf-8"))["aggregate"]["value"]
        for root in (whole_root, split_root)
    )
    assert split_value == pytest.approx(whole_value, rel=1e-9)


def test_steady_artifact_normalizes_the_velocity_group_by_the_root_of_its_squared_train_scales(tmp_path: Path) -> None:
    """With a Train scale of 2 for u and v, the group RMSE is their physical RMSE over sqrt(2**2 + 2**2); the aggregate holds that physical RMSE."""
    frame, root, _provenance = _steady_artifact(tmp_path, _SteadyProjection(domain.tasks.steady_flow.STEADY_FLOW), train_scale=2.0)
    row = frame.iloc[0]
    physical = np.hypot(row["physical_rmse_u"], row["physical_rmse_v"])
    assert physical > 1.0
    assert row["normalized_velocity_vector_rmse"] == pytest.approx(physical / np.sqrt(8.0))
    stored = json.loads(analysis.artifacts.contracts.artifact_provenance_path(root).read_text(encoding="utf-8"))
    assert stored["aggregate"]["group_statistics"]["velocity"]["physical_rmse"] == pytest.approx(physical)


def test_steady_artifact_rejects_case_ids_not_matching_membership(tmp_path: Path) -> None:
    """Reject case IDs that do not cover the saved membership one to one before any payload is written."""
    with pytest.raises(ValueError, match="exactly match"):
        _steady_artifact(tmp_path, _SteadyProjection(domain.tasks.steady_flow.STEADY_FLOW), call_case_ids=(_CASE_ID, _OTHER_CASE_ID))
    assert not (tmp_path / "steady").exists()


def test_steady_artifact_rejects_source_metadata_duplicating_artifact_identity(tmp_path: Path) -> None:
    """Reject a forged ``case_index`` in source metadata so it cannot replace the membership-derived identity."""
    with pytest.raises(KeyError, match="reserved artifact identity"):
        _steady_artifact(tmp_path, _SteadyProjection(domain.tasks.steady_flow.STEADY_FLOW), source_meta={"case_index": 99})


def test_steady_artifact_publishes_a_nonfinite_case_with_counts_instead_of_values(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Classify a non-finite steady prediction, store it unchanged and report counts instead of metric values."""
    task = domain.tasks.steady_flow.STEADY_FLOW
    case_ids = (_CASE_ID, _OTHER_CASE_ID)
    frame, root, _provenance = _steady_artifact(tmp_path, _NonfiniteSteadyProjection(task), case_ids=case_ids)

    documents = [json.loads(text) for text in frame["prediction_validity"]]
    assert [document["status"] for document in documents] == [validity_contract.VALID, validity_contract.NONFINITE]
    assert documents[1]["channels"]["u"]["nan_count"] == 1
    assert documents[1]["first_invalid"] == {"kind": "NONFINITE", "channel": "u", "channel_index": 1, "spatial_index": list(_NONFINITE_INDEX)}
    record_metrics = ["physical_rmse_u", "momentum_residual_mse", "physical_squared_error_p", "normalized_rmse_v", "normalized_velocity_vector_rmse"]
    assert np.isfinite(frame.loc[0, record_metrics].to_numpy(dtype=float)).all()
    assert np.isnan(frame.loc[1, [*record_metrics, "physical_relative_l2"]].to_numpy(dtype=float)).all()
    assert frame.loc[1, "physical_count_u"] == _STEADY_SHAPE[0] * _STEADY_SHAPE[1]
    with np.load(root / "npz" / f"{_OTHER_CASE_ID}.npz", allow_pickle=False) as payload:
        assert np.isnan(payload["pred"][1, *_NONFINITE_INDEX])

    stored = json.loads(analysis.artifacts.contracts.artifact_provenance_path(root).read_text(encoding="utf-8"))
    aggregate = stored["aggregate"]
    required = len(case_ids) * len(task.output_names) * _STEADY_SHAPE[0] * _STEADY_SHAPE[1]
    unavailable = (aggregate["value"], aggregate["field_metrics"], aggregate["relative_unavailable_cases"], aggregate["group_statistics"])
    assert (aggregate["available"], *unavailable) == (False, None, None, None, None)
    assert [aggregate[name] for name in ("required_value_count", "computed_value_count", "finite_value_count", "nonfinite_value_count")] == [
        required,
        required,
        required - 1,
        1,
    ]
    evidence = stored["evaluation"]["prediction_validity"]
    assert evidence["status_counts"] == {"VALID": 1, "FINITE_BUT_PHYSICALLY_INVALID": 0, "NONFINITE": 1}

    loaded = analysis.evaluation.artifact_loader._read_artifact_root(root)
    assert loaded.metadata.normalized_group_macro_rmse == aggregate

    capsys.readouterr()
    validity_contract.report_invalid_predictions(evidence)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "[WARNING] artifact completed with invalid predictions | valid=1 | finite_but_physically_invalid=0 | nonfinite=1"
    assert f"case={_OTHER_CASE_ID} | status=NONFINITE | channels=u | first_channel=u | first_index=[3, 4]" in lines[1]


def test_steady_load_checks_structure_only_and_each_payload_digest_when_its_case_opens(tmp_path: Path) -> None:
    """A never-opened changed payload does not block the load; structure and Parquet changes do."""
    task = domain.tasks.steady_flow.STEADY_FLOW
    _frame, root, _provenance = _steady_artifact(tmp_path, _SteadyProjection(task), case_ids=(_CASE_ID, _OTHER_CASE_ID))
    loader = analysis.evaluation.artifact_loader
    untouched = root / "npz" / f"{_OTHER_CASE_ID}.npz"
    original = untouched.read_bytes()
    untouched.write_bytes(original + b"changed")
    frame = loader._read_artifact_root(root)
    analysis.evaluation.case.load_case(frame, 0)
    with pytest.raises(ValueError, match="Steady case payload digest changed"):
        analysis.evaluation.case.load_case(frame, 1)
    untouched.write_bytes(original)

    extra = root / "npz" / "extra.npz"
    extra.write_bytes(original)
    with pytest.raises(ValueError, match="output manifest does not match"):
        loader._read_artifact_root(root)
    extra.unlink()
    loader._read_artifact_root(root)

    parquet = root / "artifacts.parquet"
    parquet.write_bytes(parquet.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="output manifest does not match"):
        loader._read_artifact_root(root)


def test_physical_cross_permeability_is_reconstructed_from_its_ratio() -> None:
    """
    Reconstruct physical cross-permeability from its encoded ratio.

    The original tensor must remain unchanged while ``kxy`` is scaled by the
    diagonal permeability convention into square metres for artifact consumers.
    """
    encoded = torch.tensor([[[[-2.0]], [[0.25]], [[-4.0]]]])
    permeability = analysis.artifacts.generation.extract_kappa(
        encoded,
        input_fields=["Kxx", "Kxy", "Kyy"],
        kappa_names=["Kxx", "Kxy", "Kyy"],
    )

    assert torch.equal(permeability["kappa_encoded"], encoded)
    assert permeability["kappa"][0, :, 0, 0].tolist() == pytest.approx([1e-2, 2.5e-4, 1e-4])


def test_dataset_case_payload_filenames_drop_dataset_qualifier_and_reject_repeats() -> None:
    """Combined evaluation Datasets keep the package case ID as file name and cannot repeat one; nothing but such an ID names a file."""
    with pytest.raises(ValueError, match="package case ID"):
        analysis.artifacts.contracts.case_payload_filename("lentil__case_0003__fe83e052fbf")  # one hex digit short of the 12
    assert analysis.artifacts.contracts.case_payload_filename(_CASE_ID) == f"{_CASE_ID}.npz"
    other = "field_pea__case_0001__0123456789ab"
    names = analysis.artifacts.contracts.dataset_case_payload_filenames([f"ood_a::{_CASE_ID}", other])
    assert names == (f"{_CASE_ID}.npz", f"{other}.npz")
    with pytest.raises(ValueError, match="duplicate case payload names"):
        analysis.artifacts.contracts.dataset_case_payload_filenames([f"ood_a::{_CASE_ID}", f"ood_b::{_CASE_ID}"])


def test_artifact_batch_preserves_distinct_grouped_runs_with_equal_leaf_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep independent experiment/trial outputs separate despite equal scientific names, and record each processed run as a job log owner."""
    service = analysis.artifacts.service
    root = tmp_path / "experiments"
    runs = tuple(root / experiment / "fno" / ("a" * 16) / "single" for experiment in ("first", "second"))
    for run in runs:
        run.mkdir(parents=True)
        (run / "config.yaml").write_text(json.dumps({"run": {"name": "same-scientific-name"}}))
    monkeypatch.setattr(service.experiments.run, "validate_evaluable_run", lambda _run: {"scientific_run_name": "same-scientific-name"})
    assert tuple(service.iter_run_dirs(root, run_names=("same-scientific-name",))) == runs
    monkeypatch.setattr(
        service,
        "load_run_artifact_plans",
        lambda run, **_kwargs: (
            analysis.artifacts.plan.ArtifactPlan(
                run_dir=run,
                run_name="same-scientific-name",
                task="steady_flow",
                id_role=_role_plan(("case",)),
                ood_roles={},
            ),
        ),
    )
    monkeypatch.setattr(
        service,
        "run_or_load_artifacts",
        lambda **kwargs: analysis.presentation.tables.AnalysisTable(pd.DataFrame({"run": [str(kwargs["run_dir"])]}), None),
    )
    monkeypatch.setattr(service, "cleanup_runtime", lambda _device: None)
    owners_file = tmp_path / "owners"
    monkeypatch.setenv("JOB_LOG_OWNERS_FILE", str(owners_file))
    outputs = service.build_artifacts(runs_root=root, dataset_root=tmp_path / "datasets", device_policy="cpu", roles=("id",))
    assert set(outputs) == {str(run.resolve()) for run in runs}
    for run in runs:
        assert outputs[str(run.resolve())]["eval"].rows["run"].tolist() == [str(run)]
    assert owners_file.read_text(encoding="utf-8").splitlines() == [str(run.resolve()) for run in runs]


def test_a_canonical_build_evaluates_only_the_roles_its_caller_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No role is released by default: an empty request, validation beside a held-out role or a role the run lacks is refused before any build."""
    service = analysis.artifacts.service
    run = tmp_path / "run"
    run.mkdir()
    material = replace(_role_plan(("ood-case",)), split="material_ood", dataset_role="material_ood", dataset_name="ood")
    validation = replace(_role_plan(("validation-case",)), split="validation", dataset_role="validation")
    monkeypatch.setattr(service, "iter_run_dirs", lambda root, **_kwargs: iter((root,)))
    monkeypatch.setattr(
        service,
        "load_run_artifact_plans",
        lambda path, **_kwargs: (
            analysis.artifacts.plan.ArtifactPlan(
                run_dir=path,
                run_name="run",
                task="steady_flow",
                id_role=_role_plan(("case",)),
                ood_roles={"material_ood": material},
                validation_role=validation,
            ),
        ),
    )
    built: list[str] = []
    monkeypatch.setattr(service, "run_or_load_artifacts", lambda **kwargs: built.append(kwargs["split"]) or pd.DataFrame())
    monkeypatch.setattr(service, "cleanup_runtime", lambda _device: None)
    monkeypatch.setenv("JOB_LOG_OWNERS_FILE", str(tmp_path / "owners"))

    for refused in ((), ("validation", "validation"), ("train",)):
        with pytest.raises(ValueError, match="names no known role or repeats one"):
            service.build_artifacts(runs_root=run, dataset_root=tmp_path, device_policy="cpu", roles=cast("Any", refused))
    with pytest.raises(ValueError, match=r"never both.*'validation' first.*freeze.*release \['material_ood'\]"):
        service.build_artifacts(runs_root=run, dataset_root=tmp_path, device_policy="cpu", roles=("material_ood", "validation"))
    with pytest.raises(FileNotFoundError, match="no saved parameter_ood artifact role"):
        service.build_artifacts(runs_root=run, dataset_root=tmp_path, device_policy="cpu", roles=("id", "parameter_ood"))
    assert built == []

    for role in ("material_ood", "validation"):
        outputs = service.build_artifacts(runs_root=run, dataset_root=tmp_path, device_policy="cpu", roles=(role,))
        assert built.pop() == role
        assert built == []
        assert set(outputs[str(run.resolve())]) == {role}


@pytest.mark.parametrize(("task", "part_count"), [("steady_flow", 0), ("steady_flow", 2), ("transient_drying", 2)])
def test_artifact_plan_projects_the_admitted_split_of_either_task(tmp_path: Path, task: str, part_count: int) -> None:
    """Plan the ID role and each OOD role over its split parts in split order, and no role for an empty part."""
    parts = (("ood_b", ("pea__case_0002__00000000000b",)), ("ood_a", ("chickpea__case_0001__00000000000a",)))[:part_count]
    parameter = ("lentil__case_0009__000000000009",)[: min(part_count, 1)]
    split = synthetic_split_payload(task, material_ood=parts, parameter_ood=parameter)
    data = {"train_dataset": "train_data", "time_steps_h": [1.0]}
    completed = {"config": {"task": task, "run": {"name": "scientific-run"}, "data": data}, "split_indices": split}
    plan = analysis.artifacts.plan.artifact_plan_from_completed(completed, run_dir=tmp_path)
    assert plan.id_role.source_dataset_ids == ("train_data",)
    assert plan.id_role.case_ids == tuple(split["roles"]["id_test"]["case_ids"])
    step_folder = () if task == "steady_flow" else ("dt-1h",)
    validation = plan.role("validation")
    assert validation.case_ids == tuple(split["roles"]["validation"]["case_ids"])
    assert validation.split_role == "validation"
    assert validation.root(tmp_path) == tmp_path.joinpath("analysis", "validation", *step_folder)
    if not part_count:
        assert dict(plan.ood_roles) == {}
        assert plan.held_out_roles == ("id",)
        for split_name in ("material_ood", "parameter_ood"):
            with pytest.raises(FileNotFoundError, match=f"no saved {split_name} artifact role"):
                plan.role(split_name)
        return
    assert plan.held_out_roles == ("id", "material_ood", "parameter_ood")  # a read that names no role never takes validation
    role = plan.role("material_ood")
    assert role.source_dataset_ids == ("ood_b", "ood_a")
    assert role.case_source_dataset_ids == ("ood_b", "ood_a")
    assert role.dataset_name == datasets.contracts.identity.combined_dataset_id(("ood_b", "ood_a"))
    assert [item["dataset_id"] for item in role.evaluation_assignments] == ["ood_b", "ood_a"]
    parameter_role = plan.role("parameter_ood")
    assert parameter_role.source_dataset_ids == ("train_data",)
    assert parameter_role.case_ids == parameter
    assert parameter_role.root(tmp_path) == tmp_path.joinpath("analysis", "parameter_ood", "train_data", *step_folder)


def test_source_indices_offset_each_source_by_the_complete_datasets_before_it() -> None:
    """Two sources of 3 and 2 cases select a2 and then b2, b1: positions 1, then 3 + 1 and 3 + 0 in the concatenated Datasets."""
    identities = ({"dataset_id": "a", "case_ids": ["a1", "a2", "a3"]}, {"dataset_id": "b", "case_ids": ["b1", "b2"]})
    role = replace(_role_plan(()), source_dataset_ids=("a", "b"), source_identities=identities, case_ids_by_source=(("a2",), ("b2", "b1")))
    assert role.source_indices == (1, 4, 3)


def test_artifact_plan_refuses_material_ood_parts_sharing_a_case_id(tmp_path: Path) -> None:
    """Prevent material-OOD parts from colliding in case payload and timing identities."""
    shared = ("chickpea__case_0001__00000000000a",)
    split = synthetic_split_payload("steady_flow", material_ood=(("ood_a", shared), ("ood_b", shared)))
    completed = {"config": {"task": "steady_flow", "run": {"name": "run"}, "data": {"train_dataset": "train_data"}}, "split_indices": split}
    with pytest.raises(ValueError, match="share package case IDs"):
        analysis.artifacts.plan.artifact_plan_from_completed(completed, run_dir=tmp_path)
