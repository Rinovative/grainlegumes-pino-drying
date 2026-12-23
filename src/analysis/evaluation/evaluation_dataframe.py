"""Build and compare steady evaluation tables from the current artifact contract.

Responsibilities:
  - Admit only exact current artifact tables and provenance metadata
  - Treat complete provenance as table and attached provenance agreeing, not as run, timing, or role admission
  - Preserve exact normalized_group_macro_rmse sufficient-statistic aggregates
  - Admit per-case prediction validity: NaN metrics only for non-finite predictions
  - Flatten source metadata without colliding with authoritative columns
  - Validate task, objective, units, formulas, role, membership and recorded analysis producer before plots
  - Hold the material cuts of a pooled series to one exact grid, as the cases of one artifact are

Design principles:
  - An evaluation table pairs its rows with one immutable SteadyEvaluationMetadata record; nested documents are
    read-only snapshots shared by reference
  - An exact-grid proof is reused only through the session that binds the table, after its payload witnesses still match
  - Plot modules consume this module instead of recreating scientific identities
  - Per-case relative metrics remain secondary to the runtime primary objective
  - Architecture and physics enablement are comparison dimensions

This module does NOT:
  - Generate, repair, or publish artifact payloads
  - Read artifact roots or admit them against a run, timing, or role; evaluation_artifact_loader does
  - Parse per-case NPZ arrays or render scientific visualizations
  - Infer compatibility from run names, paths, or architecture similarity
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.analysis.artifacts import contracts
from src.analysis.presentation import analysis_display_grid as display_grid
from src.analysis.presentation import analysis_display_labels as display_labels
from src.analysis.presentation import analysis_presentation_tables as tables

from . import evaluation_case as cases
from . import evaluation_prediction_validity as validity_contract
from . import evaluation_tables as table_records

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from src.analysis.artifacts.analysis_artifact_tables import RawSteadyTable

    from .evaluation_session import EvaluationSession
    from .evaluation_tables import SteadyTable

_STORED_ROLES = frozenset({"eval", "material_ood", "parameter_ood", "validation"})  # the split roles a steady artifact saves
PRIMARY_OBJECTIVE_ID = "normalized_group_macro_rmse"
PRIMARY_OBJECTIVE_DEFINITION = {
    "id": PRIMARY_OBJECTIVE_ID,
    "kind": "group_macro_rmse",
    "space": "physical",
    "reduction": "material_case_mean",
    "direction": "minimize",
}
STEADY_PHYSICS_METRICS = (
    "momentum_residual_mse",
    "flux_balance_mse",
    "pressure_boundary_mse",
)
PRESSURE_BOUNDARY_METRICS = (
    "pressure_inlet_mse",
    "pressure_outlet_mean_square",
    "pressure_boundary_mse",
)
_BASE_ARTIFACT_COLUMNS = frozenset(
    {
        "task_id",
        "output_fields",
        "output_units",
        "case_index",
        "source_index",
        "source_dataset_id",
        "split_local_index",
        "npz_path",
        "meta",
        "inference_time_ms",
        "prediction_validity",
    }
)
_MAX_FLATTENED_SEQUENCE_LENGTH = 4
_MINIMUM_DIRECT_MODEL_COMPARISON = 2
_OUTPUT_GROUP_ENTRY_LENGTH = 2
_STEADY_PHYSICS_COLUMNS = frozenset(
    {
        *STEADY_PHYSICS_METRICS,
        *PRESSURE_BOUNDARY_METRICS,
    }
)


@dataclass(frozen=True, slots=True)
class _ExactGridCache:
    """Exact grids admitted against a table's payload witnesses, held in the binding of the session that owns the table."""

    witnesses: tuple[tuple[str, int, int], ...]
    members: tuple[tuple[int, int, int], ...]
    grids: tuple[display_grid.SpatialGridIdentity, ...]


class ComparisonCompatibilityError(ValueError):
    """
    Signal that admitted artifacts cannot answer one shared scientific question.

    Raised by comparison and plot-admission boundaries for incompatible task,
    objective, schema, field/unit, dataset-membership, or physics-formula
    identities. It is distinct from malformed raw value errors, which retain
    ``TypeError`` or ``ValueError`` during individual artifact admission.
    """


def output_group_fields(frame: SteadyTable, *, group_id: str) -> tuple[str, ...]:
    """
    Return one validated task-owned output group's declared fields.

    Parameters
    ----------
    frame : SteadyTable
        Admitted evaluation table carrying canonical output groups.
    group_id : str
        Exact semantic group identifier declared by the authoritative TaskSpec.

    Returns
    -------
    tuple[str, ...]
        Non-empty group fields in task-declared order.

    Raises
    ------
    TypeError
        If the requested identifier is not a non-empty string.
    ComparisonCompatibilityError
        If canonical group evidence is absent, malformed, or ambiguous.

    """
    if not isinstance(group_id, str) or not group_id:
        msg = "Output group identifier must be a non-empty string."
        raise TypeError(msg)
    raw_groups = frame.metadata.output_groups
    if not isinstance(raw_groups, tuple):
        msg = "Evaluation frame does not carry canonical task-owned output groups."
        raise ComparisonCompatibilityError(msg)
    matches: list[tuple[str, ...]] = []
    for item in raw_groups:
        if not isinstance(item, tuple) or len(item) != _OUTPUT_GROUP_ENTRY_LENGTH:
            msg = "Evaluation frame output-group evidence is malformed."
            raise ComparisonCompatibilityError(msg)
        candidate_id, candidate_fields = item
        if (
            not isinstance(candidate_id, str)
            or not isinstance(candidate_fields, tuple)
            or not candidate_fields
            or any(not isinstance(field, str) or not field for field in candidate_fields)
        ):
            msg = "Evaluation frame output-group evidence is malformed."
            raise ComparisonCompatibilityError(msg)
        if candidate_id == group_id:
            matches.append(candidate_fields)
    if len(matches) != 1:
        msg = f"Evaluation frame must declare exactly one output group {group_id!r}."
        raise ComparisonCompatibilityError(msg)
    return matches[0]


def single_output_group_field(frame: SteadyTable, *, group_id: str) -> str:
    """Return the sole field of one task-owned scalar output group."""
    fields = output_group_fields(frame, group_id=group_id)
    if len(fields) != 1:
        msg = f"Evaluation output group {group_id!r} must contain exactly one scalar field."
        raise ComparisonCompatibilityError(msg)
    return fields[0]


def _mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    """Return one mapping or fail at its semantic label."""
    if not isinstance(value, Mapping):
        msg = f"{label} must be a mapping."
        raise TypeError(msg)
    return value


def _string_sequence(
    value: Any,
    *,
    label: str,
    require_unique: bool = False,
) -> tuple[str, ...]:
    """
    Normalize one list/tuple/NumPy sequence to non-empty strings.

    Scalars, blank elements, and malformed containers fail. Callers may request
    duplicate rejection for semantic field-name contracts while units may repeat.
    """
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or not value or any(not isinstance(item, str) or not item for item in value):
        msg = f"{label} must be a non-empty sequence of strings."
        raise TypeError(msg)
    result = tuple(value)
    if require_unique and len(result) != len(set(result)):
        msg = f"{label} contains duplicate names."
        raise ValueError(msg)
    return result


def _validate_metric_values(frame: pd.DataFrame, columns: set[str], *, counts: frozenset[str], valid: np.ndarray) -> None:
    """
    Require finite non-negative metrics for valid predictions, and NaN for every non-count metric otherwise.

    A per-case relative norm may also be NaN for a valid prediction: its reference is below the floor.
    """
    for column in sorted(columns):
        values = frame[column].tolist()
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
            msg = f"Evaluation artifact metric {column!r} must contain real scalar values."
            raise TypeError(msg)
        numeric = np.asarray(values, dtype=float)
        reported = (valid & ~np.isnan(numeric)) if column in contracts.RELATIVE_CASE_COLUMNS else valid | (column in counts)
        if not np.isfinite(numeric[reported]).all() or (numeric[reported] < 0.0).any() or not np.isnan(numeric[~reported]).all():
            msg = f"Evaluation artifact metric {column!r} must be finite and non-negative for valid predictions and NaN otherwise."
            raise ValueError(msg)


def _validate_membership(frame: pd.DataFrame) -> None:
    """
    Prove source, split-local, and case identity columns encode saved membership.

    Values must be exact integers. Split-local positions are contiguous from zero,
    case IDs equal source index plus one, and source membership has no duplicates.
    """
    values = {name: frame[name].tolist() for name in ("source_index", "split_local_index", "case_index")}
    flattened = tuple(value for column in values.values() for value in column)
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in flattened):
        msg = "Artifact identity columns must contain integers."
        raise TypeError(msg)
    source = tuple(int(value) for value in values["source_index"])
    local = tuple(int(value) for value in values["split_local_index"])
    cases = tuple(int(value) for value in values["case_index"])
    if local != tuple(range(len(frame))):
        msg = "Artifact split_local_index values must preserve contiguous membership order."
        raise ValueError(msg)
    if cases != tuple(value + 1 for value in source):
        msg = "Artifact case_index values must equal source_index + 1."
        raise ValueError(msg)
    if len(set(source)) != len(source):
        msg = "Artifact source_index membership contains duplicates."
        raise ValueError(msg)


def _declared_group_metric_columns(provenance: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Return persisted per-case group metric ids from evaluator provenance."""
    if provenance is None:
        return ()
    evaluator = _mapping(provenance.get("evaluator"), label="provenance.evaluator")
    metrics = evaluator.get("metrics")
    if not isinstance(metrics, list):
        msg = "Artifact evaluator metrics must be a list."
        raise TypeError(msg)
    columns: list[str] = []
    for metric in metrics:
        if not isinstance(metric, Mapping) or metric.get("kind") not in {"group_rmse", "vector_rmse"}:
            continue
        metric_id = metric.get("id")
        if not isinstance(metric_id, str) or not metric_id:
            msg = "Artifact evaluator group metric ids must be non-empty strings."
            raise TypeError(msg)
        columns.append(metric_id)
    if len(columns) != len(set(columns)):
        msg = "Artifact evaluator contains duplicate group metric ids."
        raise ValueError(msg)
    return tuple(columns)


def _validate_artifact_table(
    frame: pd.DataFrame,
    *,
    provenance: Mapping[str, Any] | None,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """
    Admit one non-empty Parquet frame against the closed current contract.

    The validator fixes task/output semantics from the first row, requires them
    on every row, rejects every unexpected column, verifies finite non-negative
    metrics, and proves exact saved membership order.
    """
    if not frame.columns.is_unique:
        duplicates = sorted(set(frame.columns[frame.columns.duplicated()].tolist()))
        msg = f"Evaluation DataFrame contains duplicate columns: {duplicates}."
        raise ValueError(msg)
    if frame.empty:
        msg = "Evaluation artifact table must contain at least one case."
        raise ValueError(msg)
    missing_base = sorted(_BASE_ARTIFACT_COLUMNS.difference(frame.columns))
    if missing_base:
        msg = f"Evaluation artifact table is missing required schema columns: {missing_base}."
        raise ValueError(msg)

    task_values = frame["task_id"].tolist()
    if any(not isinstance(value, str) or not value for value in task_values) or len(set(task_values)) != 1:
        msg = "Evaluation artifact table must contain one non-empty task_id."
        raise ValueError(msg)
    task_id = str(task_values[0])
    output_fields = _string_sequence(
        frame.iloc[0].loc["output_fields"],
        label="output_fields",
        require_unique=True,
    )
    output_units = _string_sequence(frame.iloc[0].loc["output_units"], label="output_units")
    if len(output_fields) != len(output_units):
        msg = "Evaluation artifact output_fields and output_units lengths differ."
        raise ValueError(msg)
    for row_index in range(len(frame)):
        row_fields = _string_sequence(
            frame.iloc[row_index].loc["output_fields"],
            label=f"row {row_index} output_fields",
            require_unique=True,
        )
        row_units = _string_sequence(
            frame.iloc[row_index].loc["output_units"],
            label=f"row {row_index} output_units",
        )
        if row_fields != output_fields or row_units != output_units:
            msg = "Evaluation artifact output fields or units change across case rows."
            raise ValueError(msg)

    statistics = {column for field in output_fields for column in contracts.case_statistic_columns(field)}
    metrics = {*statistics, *contracts.case_metric_columns(output_fields), *_declared_group_metric_columns(provenance)}
    expected = set(_BASE_ARTIFACT_COLUMNS | metrics)
    if task_id == "steady_flow":
        steady = set(_STEADY_PHYSICS_COLUMNS | {"physical_rmse_speed_magnitude", "kappa_names"})
        expected.update(steady)
        metrics.update(_STEADY_PHYSICS_COLUMNS | {"physical_rmse_speed_magnitude"})
    missing = sorted(expected.difference(frame.columns))
    unexpected = sorted(set(frame.columns).difference(expected))
    if missing or unexpected:
        msg = f"Evaluation artifact table schema mismatch: missing={missing}, unexpected={unexpected}."
        raise ValueError(msg)
    documents = [validity_contract.admit_field_prediction_validity(text, channels=output_fields) for text in frame["prediction_validity"]]
    _validate_metric_values(
        frame,
        metrics,
        counts=contracts.element_count_columns(output_fields),
        valid=np.asarray([document["status"] == validity_contract.VALID for document in documents], dtype=bool),
    )
    _validate_membership(frame)
    return task_id, output_fields, output_units


def _parse_meta(value: Any) -> dict[str, Any]:
    """
    Normalize mapping or JSON-text metadata to one object.

    Invalid JSON, non-object results, and unsupported input types fail rather than
    being stringified into unstable sensitivity columns.
    """
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str):
        msg = f"Artifact meta must be a JSON object or mapping, got {type(value).__name__}."
        raise TypeError(msg)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        msg = "Artifact meta must contain valid JSON."
        raise ValueError(msg) from error
    if not isinstance(parsed, dict):
        msg = f"Artifact meta JSON must decode to an object, got {type(parsed).__name__}."
        raise TypeError(msg)
    return parsed


def _to_scalar(value: Any) -> Any:
    """Convert scalar NumPy arrays to native values."""
    if isinstance(value, np.ndarray) and (value.ndim == 0 or value.size == 1):
        return value.item()
    return value


def flatten_meta_scalars(
    obj: Any,
    *,
    prefix: str = "",
    out: dict[str, float | int | bool | str] | None = None,
) -> dict[str, float | int | bool | str]:
    """
    Flatten stable scalar source metadata into underscore-delimited columns.

    Parameters
    ----------
    obj : Any
        Nested mappings, short sequences, NumPy scalars, or scalar leaves.
    prefix : str, optional
        Existing column-name prefix used for recursive calls.
    out : dict[str, float | int | bool | str] | None, optional
        Destination mapping. When supplied, it is mutated and returned.

    Returns
    -------
    dict[str, float | int | bool | str]
        Scalar leaves keyed by flattened paths.

    Notes
    -----
    Singleton sequences unwrap. Sequences of length two through four receive
    numeric suffixes. Longer sequences, non-scalar arrays, unsupported leaves,
    and unprefixed scalar roots are deliberately omitted.

    """
    result = {} if out is None else out
    value = _to_scalar(obj)
    if isinstance(value, Mapping):
        for key, item in value.items():
            new_prefix = f"{prefix}_{key}" if prefix else str(key)
            flatten_meta_scalars(item, prefix=new_prefix, out=result)
    elif isinstance(value, (list, tuple)):
        if len(value) == 1:
            flatten_meta_scalars(value[0], prefix=prefix, out=result)
        elif len(value) <= _MAX_FLATTENED_SEQUENCE_LENGTH:
            for index, item in enumerate(value):
                flatten_meta_scalars(item, prefix=f"{prefix}_{index}", out=result)
    elif isinstance(value, (int, float, bool, str)) and prefix:
        result[prefix] = value
    return result


def _aggregate_contract(
    provenance: Mapping[str, Any],
    *,
    output_fields: tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, float]]:
    """Return task groups, the saved Train state scales and the reference floors from provenance."""
    evaluator = _mapping(provenance.get("evaluator"), label="provenance.evaluator")
    groups = contracts.output_group_payload(evaluator.get("output_groups", ()))
    grouped_fields = tuple(field for group in groups for field in group["fields"])
    if grouped_fields != output_fields:
        msg = "Artifact output groups do not partition TaskSpec output fields in order."
        raise ComparisonCompatibilityError(msg)
    normalizer = _mapping(provenance.get("normalizer"), label="provenance.normalizer")
    raw_scales = _mapping(normalizer.get("output_scales"), label="provenance.normalizer.output_scales")
    if set(raw_scales) != set(output_fields):
        msg = "Artifact Train scales do not map exactly the output fields."
        raise ComparisonCompatibilityError(msg)
    evidence = _mapping(evaluator.get("metric_evidence"), label="provenance.evaluator.metric_evidence")
    floors = contracts.validated_train_scales(evidence.get("reference_floors"), fields=output_fields, label="reference floor")
    return groups, contracts.validated_train_scales(raw_scales, fields=output_fields), floors


def _validated_provenance(
    provenance: Mapping[str, Any],
    *,
    task_id: str,
    output_fields: tuple[str, ...],
    output_units: tuple[str, ...],
    aggregate: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Admit the provenance fields consumed by the public analysis surface.

    Task/field/unit contracts, group objective, aggregate evidence, split
    role, dataset fingerprint, and positive model counts must agree with the
    already validated Parquet table. Scientific contradictions raise
    :class:`ComparisonCompatibilityError`.
    """
    payload = dict(provenance)
    run = _mapping(payload.get("run"), label="provenance.run")
    evaluator = _mapping(payload.get("evaluator"), label="provenance.evaluator")
    if run.get("task") != task_id:
        msg = "Artifact provenance task identity contradicts the Parquet table."
        raise ComparisonCompatibilityError(msg)
    input_fields = _string_sequence(
        evaluator.get("input_fields"),
        label="provenance.evaluator.input_fields",
        require_unique=True,
    )
    raw_input_units = _mapping(evaluator.get("input_units"), label="provenance.evaluator.input_units")
    input_units = tuple(raw_input_units.get(field) for field in input_fields)
    if any(not isinstance(unit, str) or not unit for unit in input_units):
        msg = "Artifact provenance input units must cover every declared input field."
        raise ComparisonCompatibilityError(msg)
    if _string_sequence(evaluator.get("output_fields"), label="provenance.evaluator.output_fields", require_unique=True) != output_fields:
        msg = "Artifact provenance output fields contradict the Parquet table."
        raise ComparisonCompatibilityError(msg)
    raw_units = _mapping(evaluator.get("output_units"), label="provenance.evaluator.output_units")
    if tuple(raw_units.get(field) for field in output_fields) != output_units:
        msg = "Artifact provenance output units contradict the Parquet table."
        raise ComparisonCompatibilityError(msg)

    objective = _mapping(evaluator.get("objective"), label="provenance.evaluator.objective")
    actual_objective = {key: objective.get(key) for key in PRIMARY_OBJECTIVE_DEFINITION}
    if actual_objective != PRIMARY_OBJECTIVE_DEFINITION:
        msg = f"Artifact primary objective is incompatible: {actual_objective!r}."
        raise ComparisonCompatibilityError(msg)
    objective_fields = objective.get("fields")
    resolved_fields = output_fields if objective_fields == "all" else _string_sequence(objective_fields, label="provenance objective fields")
    if resolved_fields != output_fields:
        msg = "Artifact primary objective fields do not match TaskSpec output semantics."
        raise ComparisonCompatibilityError(msg)
    output_groups, _train_scales, _floors = _aggregate_contract(payload, output_fields=output_fields)
    if output_groups != aggregate.get("groups"):
        msg = "Artifact aggregate output groups contradict evaluator provenance."
        raise ComparisonCompatibilityError(msg)

    stored_aggregate = _mapping(payload.get("aggregate"), label="provenance.aggregate")
    if dict(stored_aggregate) != dict(aggregate):
        msg = "Artifact provenance aggregate does not match exact Parquet sufficient statistics."
        raise ComparisonCompatibilityError(msg)

    split_role = payload.get("split_role")
    if split_role not in _STORED_ROLES:
        msg = f"Artifact split_role must be explicit eval, material_ood, parameter_ood or validation, got {split_role!r}."
        raise ComparisonCompatibilityError(msg)
    selection = _mapping(payload.get("selection"), label="provenance.selection")
    effective_count = selection.get("effective_case_count")
    if isinstance(effective_count, bool) or not isinstance(effective_count, Integral) or int(effective_count) <= 0:
        msg = "Artifact selection effective_case_count must be positive."
        raise TypeError(msg)
    dataset = _mapping(payload.get("dataset"), label="provenance.dataset")
    if not isinstance(dataset.get("source_identities"), list) or not dataset["source_identities"]:
        msg = "Artifact provenance dataset must bind at least one source Dataset identity."
        raise TypeError(msg)
    if payload.get("physics") is not None:
        _mapping(payload["physics"], label="provenance.physics")

    model = _mapping(payload.get("model"), label="provenance.model")
    counts = _mapping(model.get("parameter_counts"), label="provenance.model.parameter_counts")
    for name in ("total", "trainable"):
        value = counts.get(name)
        if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
            msg = f"Exact model parameter count {name!r} must be a positive integer."
            raise TypeError(msg)
    if int(counts["trainable"]) > int(counts["total"]):
        msg = "Trainable parameter count cannot exceed total parameter count."
        raise ValueError(msg)
    return payload


def _build_steady_metadata(
    *,
    task_id: str,
    output_fields: tuple[str, ...],
    output_units: tuple[str, ...],
    aggregate: Mapping[str, Any] | None,
    provenance: Mapping[str, Any] | None,
    artifact_root: str | None,
) -> table_records.SteadyEvaluationMetadata:
    """
    Return the authoritative analysis contract of one evaluation table.

    A table-only record carries task and field evidence and ``provenance_complete=False``. Complete provenance
    additionally binds input fields and units, output groups, scales, floors and split role after validation; its nested
    documents are read-only snapshots that derived tables share by reference.
    """
    if provenance is None:
        return table_records.SteadyEvaluationMetadata(
            task_id=task_id,
            output_fields=output_fields,
            output_units=output_units,
            provenance_complete=False,
            artifact_root=artifact_root,
            normalized_group_macro_rmse=aggregate,
        )
    if aggregate is None:
        msg = "Complete artifact provenance requires a finalized group objective."
        raise RuntimeError(msg)
    validated = _validated_provenance(
        provenance,
        task_id=task_id,
        output_fields=output_fields,
        output_units=output_units,
        aggregate=aggregate,
    )
    evaluator = _mapping(validated["evaluator"], label="provenance.evaluator")
    input_fields = _string_sequence(evaluator["input_fields"], label="provenance.evaluator.input_fields", require_unique=True)
    input_units = _mapping(evaluator["input_units"], label="provenance.evaluator.input_units")
    output_groups, train_scales, reference_floors = _aggregate_contract(validated, output_fields=output_fields)
    return table_records.SteadyEvaluationMetadata(
        task_id=task_id,
        output_fields=output_fields,
        output_units=output_units,
        provenance_complete=True,
        artifact_root=artifact_root,
        artifact_provenance=validated,
        input_fields=input_fields,
        input_units=tuple(str(input_units[field]) for field in input_fields),
        output_groups=tuple((str(group["id"]), tuple(group["fields"])) for group in output_groups),
        train_scales=train_scales,
        reference_floors=reference_floors,
        dataset_role=validated["split_role"],
        normalized_group_macro_rmse=aggregate,
    )


def build_eval_df(frame_raw: pd.DataFrame | RawSteadyTable) -> SteadyTable:
    """
    Validate and expand one raw artifact table through the authoritative path.

    Parameters
    ----------
    frame_raw : pandas.DataFrame | RawSteadyTable
        Non-empty current-schema Parquet rows, bare or paired with the writer's or reader's root and provenance, which
        are retained only after validation. Incidental pandas attrs of the rows are ignored and never reach the table.

    Returns
    -------
    SteadyTable
        A copy of the rows without the JSON ``meta`` column, augmented by stable flattened scalar metadata, paired with
        the authoritative schema, task and field record. Complete provenance additionally supplies the finalized
        objective. Nested documents are read-only snapshots; change one by building a new record.

    Raises
    ------
    KeyError, TypeError, ValueError, ComparisonCompatibilityError
        If the closed table schema, membership, metric evidence, metadata names,
        provenance, or aggregate contract is invalid.

    Notes
    -----
    Metadata may not collide with authoritative table columns. The input frame is
    not mutated. Provenance-free inputs remain explicitly table-only. Complete
    provenance means table and attached provenance agree; admission against the
    run, timing, and role happens only in ``evaluation_artifact_loader``.

    """
    if isinstance(frame_raw, tables.AnalysisTable):
        frame_raw, provenance, artifact_root = frame_raw.rows, frame_raw.metadata.artifact_provenance, frame_raw.metadata.artifact_root
    else:
        provenance, artifact_root = None, None
    frame_raw = tables.detached_rows(frame_raw)  # before the first column access, which would deep-copy incidental attrs
    task_id, output_fields, output_units = _validate_artifact_table(
        frame_raw,
        provenance=provenance,
    )
    aggregate: dict[str, Any] | None = None
    if provenance is not None:
        groups, train_scales, reference_floors = _aggregate_contract(provenance, output_fields=output_fields)
        aggregate = contracts.aggregate_normalized_group_macro_rmse(
            frame_raw,
            output_groups=groups,
            train_scales=train_scales,
            reference_floors=reference_floors,
        )
        if provenance.get("evaluation") != {"prediction_validity": validity_contract.table_role_prediction_validity(frame_raw)}:
            msg = "Artifact provenance prediction validity does not match the Parquet validity documents."
            raise ComparisonCompatibilityError(msg)
    metadata = _build_steady_metadata(
        task_id=task_id,
        output_fields=output_fields,
        output_units=output_units,
        aggregate=aggregate,
        provenance=provenance,
        artifact_root=None if artifact_root is None else str(artifact_root),
    )

    frame = frame_raw.copy()
    meta_features = frame["meta"].apply(lambda value: flatten_meta_scalars(_parse_meta(value)))
    metadata_frame = pd.DataFrame(meta_features.tolist(), index=frame.index)
    collisions = sorted(set(frame.columns).intersection(metadata_frame.columns))
    if collisions:
        msg = f"Artifact metadata collides with authoritative table columns: {collisions}."
        raise ValueError(msg)
    frame = pd.concat([frame.drop(columns=["meta"]), metadata_frame], axis=1)
    if not frame.columns.is_unique:
        duplicates = sorted(set(frame.columns[frame.columns.duplicated()].tolist()))
        msg = f"Evaluation DataFrame contains duplicate columns: {duplicates}."
        raise ValueError(msg)
    return tables.AnalysisTable(rows=frame, metadata=metadata)


def require_complete_provenance(frame: SteadyTable) -> Mapping[str, Any]:
    """
    Return the complete provenance recorded for an evaluation table.

    Parameters
    ----------
    frame : SteadyTable
        Table produced by :func:`build_eval_df` with complete provenance.

    Returns
    -------
    Mapping[str, Any]
        Current provenance used for comparison and scientific labels.

    Raises
    ------
    ComparisonCompatibilityError
        If provenance validation was bypassed or the record lacks its provenance.

    Notes
    -----
    Complete provenance means the table and its attached provenance agree. It does
    not prove admission against a run, its timing, or its role; that happens only
    in ``evaluation_artifact_loader``.

    """
    if frame.metadata.provenance_complete is not True:
        msg = "This analysis requires an evaluation table loaded with complete artifact provenance."
        raise ComparisonCompatibilityError(msg)
    provenance = frame.metadata.artifact_provenance
    if not isinstance(provenance, Mapping):
        msg = "Evaluation table lost its artifact provenance mapping."
        raise ComparisonCompatibilityError(msg)
    return provenance


def field_units(frame: SteadyTable) -> dict[str, str]:
    """
    Return TaskSpec output units in exact declared field order.

    The mapping is reconstructed only from the validated record. Missing
    or misaligned field/unit sequences fail before plots can label mixed units.
    """
    fields = frame.metadata.output_fields
    units = frame.metadata.output_units
    if not fields or len(fields) != len(units):
        msg = "Evaluation table has no valid output field/unit contract."
        raise ValueError(msg)
    return dict(zip(fields, units, strict=True))


def reference_floor(frame: SteadyTable, component_fields: tuple[str, ...]) -> float:
    """
    Return the reference-RMS floor of one learned field, or of a vector magnitude over its components.

    Below the floor a relative error is unavailable, never stabilised; a magnitude takes its
    largest component floor.
    """
    floors = frame.metadata.reference_floors
    if floors is None or not component_fields or any(field not in floors for field in component_fields):
        msg = f"Evaluation table has no reference floor for {component_fields}."
        raise ValueError(msg)
    return max(float(floors[field]) for field in component_fields)


def dataset_role(frame: SteadyTable) -> str:
    """
    Return the shared display label of the explicit saved split role (``ID``, ``Material OOD``, ``Parameter OOD``).

    Any other or missing role is disclosed as ``unspecified`` rather than inferred from a
    dataset or run name.
    """
    role = frame.metadata.dataset_role
    return display_labels.evaluation_role_display_label(role) if isinstance(role, str) and role in _STORED_ROLES else "unspecified"


def _comparison_identity(provenance: Mapping[str, Any], *, physics: bool) -> dict[str, Any]:
    """
    Build the exact role-local identity used for scientific comparison admission.

    Task/objective/schema/field/unit and dataset/effective-membership evidence,
    and the materials a dataset cut chose, always participate. When ``physics`` is requested, residual equations,
    derivative/crop settings, boundary semantics, and array definitions join the
    identity. Architecture and physics-loss settings deliberately do not.
    """
    evaluator = _mapping(provenance.get("evaluator"), label="provenance.evaluator")
    identity: dict[str, Any] = {
        "task": provenance.get("run", {}).get("task"),
        "task_contract_digest": provenance.get("run", {}).get("task_contract_digest"),
        "objective": evaluator.get("objective"),
        "input_fields": evaluator.get("input_fields"),
        "input_units": evaluator.get("input_units"),
        "output_fields": evaluator.get("output_fields"),
        "output_units": evaluator.get("output_units"),
        "metric_evidence": evaluator.get("metric_evidence"),
        "split_role": provenance.get("split_role"),
        "dataset": provenance.get("dataset"),
        "effective_membership_digest": provenance.get("selection", {}).get("effective_ordered_source_indices_sha256"),
        "effective_case_count": provenance.get("selection", {}).get("effective_case_count"),
        "material_families": provenance.get("selection", {}).get("material_families"),
    }
    if physics:
        raw_physics = _mapping(provenance.get("physics"), label="provenance.physics")
        identity["physics"] = {
            "equation_kind": raw_physics.get("equation_kind"),
            "continuity_kind": raw_physics.get("continuity_kind"),
            "boundary_condition_kind": raw_physics.get("boundary_condition_kind"),
            "scales": raw_physics.get("scales"),
            "derivatives": raw_physics.get("derivatives"),
            "interior_crop": raw_physics.get("interior_crop"),
            "scalar_definitions": raw_physics.get("scalar_definitions"),
            "array_definitions": raw_physics.get("array_definitions"),
            "residual_evaluation_region": raw_physics.get("residual_evaluation_region"),
        }
    return identity


def _group_name(group: tuple[str, tuple[str, ...] | None]) -> str:
    """Name one comparison dataset by its split role and, for a dataset cut, its materials."""
    role, materials = group
    return repr(role) if materials is None else f"{role!r} {list(materials)}"


def _require_one_artifact_grid(members: tuple[tuple[int, int, int], ...], grids: tuple[display_grid.SpatialGridIdentity, ...]) -> None:
    """Reject a mixed representation within one artifact, even for one model."""
    reference = grids[0]
    for member, grid in zip(members[1:], grids[1:], strict=True):
        try:
            display_grid.require_common_grid(reference, grid)
        except ValueError as error:
            msg = f"One Evaluation artifact mixes incompatible grids between its first case and case {member}: {error}"
            raise ComparisonCompatibilityError(msg) from error


def _exact_comparison_grids(
    frame: SteadyTable, *, session: EvaluationSession | None
) -> tuple[tuple[tuple[int, int, int], ...], tuple[display_grid.SpatialGridIdentity, ...]]:
    """Read each exact coordinate member once, reusing a proof the binding session holds after checking payload witnesses."""
    rows, metadata = frame.rows, frame.metadata
    paths = tuple(Path(value).resolve() for value in rows["npz_path"])
    witnesses = tuple((str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in paths)
    members = tuple(
        (int(case), int(source), int(split))
        for case, source, split in zip(rows["case_index"], rows["source_index"], rows["split_local_index"], strict=True)
    )
    cached = None if session is None else session.grid_proof(frame)
    if cached is not None:
        if not isinstance(cached, _ExactGridCache):
            msg = "Evaluation exact-grid cache is malformed; reload the artifact."
            raise ComparisonCompatibilityError(msg)
        if cached.witnesses != witnesses or cached.members != members:
            msg = "Evaluation payloads or case membership changed after exact grid admission; reload the artifact."
            raise ComparisonCompatibilityError(msg)
        _require_one_artifact_grid(cached.members, cached.grids)
        return cached.members, cached.grids
    grids: list[display_grid.SpatialGridIdentity] = []
    coordinate_units = cases._coordinate_units(frame)  # noqa: SLF001
    field_order = metadata.output_fields
    artifact_root = metadata.artifact_root or ""
    for path, witness in zip(paths, witnesses, strict=True):
        try:
            with (
                contracts.open_verified_case_payload(artifact_root, metadata.artifact_provenance or {}, path) as handle,
                np.load(handle, allow_pickle=False) as payload,
            ):
                if "coordinates" not in payload.files:
                    msg = f"Current Evaluation artifact {path} lacks its exact coordinate member; rebuild the artifact."
                    raise ComparisonCompatibilityError(msg)
                coordinates = payload["coordinates"]
            current = path.stat()
            if (str(path), current.st_size, current.st_mtime_ns) != witness:
                msg = f"Evaluation payload changed during exact grid admission: {path}"
                raise ComparisonCompatibilityError(msg)
        except (OSError, ValueError) as error:
            msg = f"Evaluation coordinate member cannot be admitted from {path}: {error}"
            raise ComparisonCompatibilityError(msg) from error
        try:
            grids.append(display_grid.spatial_grid_identity(coordinates, coordinate_units=coordinate_units, field_order=field_order))
        except ValueError as error:
            msg = f"Evaluation coordinate member has an invalid grid in {path}: {error}"
            raise ComparisonCompatibilityError(msg) from error
    result = (members, tuple(grids))
    _require_one_artifact_grid(*result)
    if session is not None:
        session.remember_grid_proof(frame, _ExactGridCache(witnesses, *result))
    return result


def validate_comparison(
    datasets: Mapping[str, SteadyTable],
    *,
    require_physics: bool = False,
    verify_grid: bool = True,
    session: EvaluationSession | None = None,
) -> None:
    """
    Reject incompatible artifact groups before plotting or aggregation.

    Parameters
    ----------
    datasets : Mapping[str, SteadyTable]
        Non-empty labelled tables with complete admitted provenance.
    require_physics : bool, optional
        Also require the maintained steady-flow task and exact physics
        equation, derivative, crop, boundary, and array definitions.
    verify_grid : bool, optional
        Compare every matched steady case's exact coordinate member before a
        numerical comparison. Panel construction may defer this payload work.
    session : EvaluationSession | None, optional
        Session binding every table, whose exact-grid proofs are reused after their witnesses still match; without
        one, the grids are proved anew.

    Raises
    ------
    TypeError, ValueError
        If labels or the dataset mapping are malformed.
    ComparisonCompatibilityError
        If frames lack complete provenance or disagree on required identities.

    Notes
    -----
    ID and OOD roles may coexist, validation stands beside no other role. Within
    each dataset (a split role and, for a dataset cut, the materials it chose),
    dataset fingerprint and saved effective membership must match; one role holds
    either whole frames or cuts, never both. Across datasets, task/objective/schema/field/
    unit semantics still agree. Architecture, hyperparameters, and physics
    enablement remain comparison dimensions, not blockers. All frames, within
    and across roles, must record one valid analysis producer; the recorded
    value is never compared with the running analysis code.

    """
    if not datasets:
        msg = "At least one evaluation dataset is required."
        raise ValueError(msg)
    # One dataset is one split role and, for a dataset cut, the materials it chose; exact membership is compared per dataset.
    grouped: dict[tuple[str, tuple[str, ...] | None], list[tuple[str, dict[str, Any]]]] = {}
    frames_by_group: dict[tuple[str, tuple[str, ...] | None], list[tuple[str, SteadyTable]]] = {}
    provenances: dict[str, Mapping[str, Any]] = {}
    for label, frame in datasets.items():
        if not isinstance(label, str) or not label:
            msg = "Evaluation dataset labels must be non-empty strings."
            raise TypeError(msg)
        provenance = provenances[label] = require_complete_provenance(frame)
        if require_physics and frame.metadata.task_id != "steady_flow":
            msg = f"Physics plots are unavailable for task {frame.metadata.task_id!r}."
            raise ComparisonCompatibilityError(msg)
        identity = _comparison_identity(provenance, physics=require_physics)
        materials = identity["material_families"]
        group = (str(provenance.get("split_role")), None if materials is None else tuple(materials))
        grouped.setdefault(group, []).append((label, identity))
        frames_by_group.setdefault(group, []).append((label, frame))
    try:
        contracts.refuse_validation_beside_held_out(role for role, _materials in grouped)
        contracts.require_common_analysis_producer(provenances)
    except ValueError as error:
        raise ComparisonCompatibilityError(str(error)) from error
    # A whole frame and a cut of one role would sit in different groups and never be compared on membership or grids.
    mixed = {role for role, materials in grouped if materials is None} & {role for role, materials in grouped if materials is not None}
    if mixed:
        msg = f"Role {min(mixed)!r} holds both whole artifact frames and dataset cuts; compare one kind per role."
        raise ComparisonCompatibilityError(msg)

    reference_global: dict[str, Any] | None = None
    for group, entries in grouped.items():
        first_label, first = entries[0]
        for label, identity in entries[1:]:
            if identity != first:
                msg = (
                    f"Incompatible {_group_name(group)} artifacts: {first_label!r} and {label!r} "
                    "differ in task/objective/schema/formulas/units/dataset/membership."
                )
                raise ComparisonCompatibilityError(msg)
        shared_contract = {
            key: first[key]
            for key in (
                "task",
                "task_contract_digest",
                "objective",
                "input_fields",
                "input_units",
                "output_fields",
                "output_units",
                "metric_evidence",
            )
        }
        if reference_global is None:
            reference_global = shared_contract
        elif shared_contract != reference_global:
            msg = "ID and OOD artifact groups use incompatible task/objective/schema/field/unit contracts."
            raise ComparisonCompatibilityError(msg)
    if verify_grid:
        for group, group_frames in frames_by_group.items():
            admitted = [(name, *_exact_comparison_grids(frame, session=session)) for name, frame in group_frames]
            if len(admitted) < _MINIMUM_DIRECT_MODEL_COMPARISON:
                continue
            reference_name, reference_members, reference_grids = admitted[0]
            for name, members, grids in admitted[1:]:
                # The split-local position is source evidence of each model's saved order, not part of the case identity.
                if [member[:2] for member in members] != [member[:2] for member in reference_members]:
                    msg = f"Models {reference_name!r} and {name!r} have different exact {_group_name(group)} case/source membership."
                    raise ComparisonCompatibilityError(msg)
                for member, left, right in zip(members, reference_grids, grids, strict=True):
                    try:
                        display_grid.require_common_grid(left, right)
                    except ValueError as error:
                        msg = f"Models {reference_name!r} and {name!r} have incompatible grid for case {member}: {error}"
                        raise ComparisonCompatibilityError(msg) from error


def validate_pooled_grids(datasets: Mapping[str, SteadyTable], pools: Iterable[Sequence[str]], *, session: EvaluationSession | None = None) -> None:
    """
    Reject a pooled series whose material cuts do not all lie on one exact grid.

    ``pools`` lists the keys of each pooled series: one cut per material of one model's role. Each cut passes
    ``validate_comparison`` alone, so the cases of all cuts of a series are held to one grid together, as the cases of one
    artifact are. A supplied session that binds the cuts serves their exact-grid proofs, as in ``validate_comparison``.

    Raises
    ------
    ComparisonCompatibilityError
        If the cases of one pooled series lie on incompatible grids; the message names its materials.

    """
    for keys in pools:
        admitted = [_exact_comparison_grids(datasets[key], session=session) for key in keys]
        try:
            _require_one_artifact_grid(
                tuple(member for members, _grids in admitted for member in members),
                tuple(grid for _members, grids in admitted for grid in grids),
            )
        except ComparisonCompatibilityError as error:
            materials = [material for key in keys for material in require_complete_provenance(datasets[key])["selection"]["material_families"]]
            msg = f"Pooled materials {materials} lie on incompatible grids; show them separately. {error}"
            raise ComparisonCompatibilityError(msg) from error


def numeric_metadata_columns(frame: SteadyTable) -> tuple[str, ...]:
    """
    Return source-metadata columns eligible for sensitivity controls.

    Parameters
    ----------
    frame : SteadyTable
        Evaluation table after metadata flattening.

    Returns
    -------
    tuple[str, ...]
        First-seen DataFrame order of non-authoritative columns with at least one
        value coercible to a finite numeric candidate.

    Notes
    -----
    Identity, per-case statistic and metric, physics and boundary
    columns are excluded. Callers that require complete finite rows must validate
    the returned columns more strictly for their own analysis.

    """
    reserved = set(_BASE_ARTIFACT_COLUMNS)
    reserved.discard("meta")
    fields = frame.metadata.output_fields
    reserved.update(
        {
            "physical_rmse_speed_magnitude",
            *STEADY_PHYSICS_METRICS,
            *PRESSURE_BOUNDARY_METRICS,
            *contracts.case_metric_columns(fields),
            *(column for field in fields for column in contracts.case_statistic_columns(field)),
        }
    )
    provenance = frame.metadata.artifact_provenance
    if provenance is not None:
        reserved.update(_declared_group_metric_columns(provenance))
    columns: list[str] = []
    for column in frame.rows.columns:
        if column in reserved:
            continue
        source = frame.rows[column]
        if not isinstance(source, pd.Series):
            msg = "Numeric metadata discovery requires unique scalar-valued columns."
            raise TypeError(msg)
        values = pd.to_numeric(source, errors="coerce")
        if not isinstance(values, pd.Series):
            msg = "Numeric metadata discovery requires a pandas Series."
            raise TypeError(msg)
        if values.notna().any():
            columns.append(str(column))
    return tuple(columns)
