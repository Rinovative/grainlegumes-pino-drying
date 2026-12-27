"""Expose small, current-native presentation data shared by evaluation views.

Responsibilities:
  - Map canonical TaskSpec fields and vector groups to concise display fields
  - Derive case-level display arrays without changing canonical case identity
  - Build regular plotting coordinates from admitted shape and physical extent
  - Select and label supported scientific metadata parameters consistently
  - Select a deterministic parameter-centre reference case

Design principles:
  - Canonical artifact fields, groups, units, and membership remain authoritative
  - Derived magnitudes are explicit TaskSpec group views, never stored aliases
  - Metadata filtering is shared and exact rather than plot-local and heuristic
  - Plotting coordinates affect display geometry only, never scientific values

This module does NOT:
  - Load models, infer, generate, repair, mutate, or admit artifacts
  - Create an alternate dataframe or compatibility API
  - Own public view composition or plot-specific widget behavior
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from src.analysis.presentation.analysis_field_labels import VELOCITY_MAGNITUDE_KEY, VELOCITY_MAGNITUDE_LABEL, field_label, metric_label

from . import evaluation_dataframe as dataframe
from . import evaluation_transient_artifact as transient_artifact

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from .evaluation_case import EvaluationCase
    from .evaluation_tables import SteadyTable, TransientTable

_FIELD_LABELS: Mapping[str, str] = {
    "p": "p",
    "u": "u",
    "v": "v",
    "pressure": "p",
    "velocity_x": "u",
    "velocity_y": "v",
}
_GROUP_LABELS: Mapping[str, str] = {"velocity": VELOCITY_MAGNITUDE_LABEL}
_METADATA_PREFIXES = ("geometry_", "parameters_")
_MINIMUM_MAGNITUDE_COMPONENTS = 2
PARAMETER_VARIATION_ATOL = 1e-12
PARAMETER_VARIATION_RTOL = 1e-9
_MINIMUM_VARIATION_VALUES = 2


@dataclass(frozen=True, slots=True)
class ParameterPresentation:
    """Describe one sampled input in canonical source-generation order."""

    column: str
    label: str
    group: str
    order: int
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class ParameterSelection:
    """Return included parameters and internally useful omission reasons."""

    included: tuple[str, ...]
    omitted: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class TransientDisplayField:
    """Describe one stored transient state or the derived grain moisture."""

    key: str
    label: str
    unit: str
    stored: bool


_PARAMETER_PRESENTATION = (
    # gen_structure_field: correlated background, then multiscale combination.
    ParameterPresentation("parameters_bed.structure.coarse_len_rel", "Coarse correlation length", "Spatial background", 10),
    ParameterPresentation("parameters_bed.structure.fine_len_x_rel", "Fine correlation length x", "Spatial background", 20),
    ParameterPresentation("parameters_bed.structure.fine_len_y_rel", "Fine correlation length y", "Spatial background", 25),
    ParameterPresentation("parameters_bed.structure.coarse_weight", "Coarse-scale weight", "Spatial background", 30),
    ParameterPresentation("parameters_bed.structure.fine_weight", "Fine-scale weight", "Spatial background", 40),
    ParameterPresentation("parameters_bed.structure.cross_scale_corr", "Cross-scale correlation", "Spatial background", 70),
    # Localized structures are applied after the background field.
    ParameterPresentation("parameters_bed.perturbations.amplitude", "Perturbation amplitude", "Structures and texture", 110),
    ParameterPresentation("parameters_bed.perturbations.granularity", "Perturbation granularity", "Structures and texture", 120),
    ParameterPresentation("parameters_bed.perturbations.sign_bias", "Perturbation sign bias", "Structures and texture", 130),
    # Permeability mapping/tensor construction precedes porosity construction.
    ParameterPresentation("parameters_kappa_mean", "Permeability scale", "Material and properties", 210, "m²"),
    ParameterPresentation("parameters_kappa_cv", "Relative permeability variation", "Material and properties", 220),
    ParameterPresentation("parameters_permeability.anisotropy.ratio_excess", "Anisotropy ratio excess", "Material and properties", 230),
    ParameterPresentation("parameters_permeability.anisotropy.exponent", "Anisotropy exponent", "Material and properties", 240),
    ParameterPresentation("parameters_permeability.orientation.smooth_len_rel", "Orientation smoothing length", "Material and properties", 260),
    ParameterPresentation("parameters_permeability.orientation.jitter", "Orientation jitter", "Material and properties", 270),
    ParameterPresentation("parameters_porosity.smooth_len_rel", "Porosity smoothing length", "Material and properties", 280),
    ParameterPresentation("parameters_porosity.texture_amp", "Porosity texture amplitude", "Material and properties", 290),
    # The inlet profile draws its shape, solves its scale to the drawn steepness, adds the tilt, and normalises the row mean
    # to the base pressure derived from the target velocity.
    ParameterPresentation("parameters_pressure_bc.steepness", "Inlet steepness", "Boundary conditions", 400, "1/m"),
    ParameterPresentation("parameters_pressure_bc.correlation_length", "Inlet correlation length", "Boundary conditions", 410, "m"),
    ParameterPresentation("parameters_pressure_bc.linear_amp", "Inlet linear tilt", "Boundary conditions", 480),
    ParameterPresentation("parameters_airflow.superficial_velocity", "Target superficial velocity", "Boundary conditions", 490, "m/s"),
)
_PARAMETER_BY_COLUMN = {spec.column: spec for spec in _PARAMETER_PRESENTATION}
_STRUCTURAL_METADATA_LEAVES = frozenset({"dx", "dy", "lx", "ly", "nx", "ny", "res"})


@dataclass(frozen=True, slots=True)
class DisplayField:
    """Describe one canonical learned field or TaskSpec vector magnitude."""

    key: str
    label: str
    unit: str
    component_fields: tuple[str, ...]
    metric_column: str

    @property
    def is_magnitude(self) -> bool:
        """Return whether this display field is a vector-group magnitude."""
        return len(self.component_fields) > 1

    @property
    def _table_key(self) -> str:
        """Return the shared field-table key that names this display field."""
        return VELOCITY_MAGNITUDE_KEY if self.is_magnitude and self.key == "velocity_magnitude" else self.label

    @property
    def matplotlib_label(self) -> str:
        """Return the Matplotlib label of this display field in the active label style."""
        return field_label(self._table_key, mathtext=True)

    def metric_label(self, metric: str) -> str:
        """Return a metric of this display field in the active label style, such as ``RMSE(p)``."""
        return metric_label(metric, self._table_key, mathtext=True)


def _field_units(frame: SteadyTable) -> dict[str, str]:
    """Return the validated canonical output-field unit mapping."""
    return dataframe.field_units(frame)


def display_fields(frame: SteadyTable) -> tuple[DisplayField, ...]:
    """Return learned outputs followed by supported TaskSpec group magnitudes."""
    units = _field_units(frame)
    fields = frame.metadata.output_fields
    result = [
        DisplayField(
            key=field,
            label=_FIELD_LABELS.get(field, field),
            unit=units[field],
            component_fields=(field,),
            metric_column=f"normalized_rmse_{field}",
        )
        for field in fields
    ]
    for group_id, group_fields_value in frame.metadata.output_groups or ():
        group_fields = tuple(group_fields_value)
        if group_id not in _GROUP_LABELS or len(group_fields) < _MINIMUM_MAGNITUDE_COMPONENTS:
            continue
        if any(field not in units for field in group_fields):
            message = f"Output group {group_id!r} contains an undeclared learned field."
            raise dataframe.ComparisonCompatibilityError(message)
        group_units = {units[field] for field in group_fields}
        if len(group_units) != 1:
            message = f"Output group {group_id!r} cannot form a magnitude across unlike physical units."
            raise dataframe.ComparisonCompatibilityError(message)
        metric_column = f"normalized_{group_id}_vector_rmse"
        if metric_column not in frame.rows.columns:
            continue
        result.append(
            DisplayField(
                key=f"{group_id}_magnitude",
                label=_GROUP_LABELS[group_id],
                unit=next(iter(group_units)),
                component_fields=group_fields,
                metric_column=metric_column,
            )
        )
    return tuple(result)


def shared_display_fields(frames: Sequence[SteadyTable]) -> tuple[DisplayField, ...]:
    """Return identical display-field semantics shared by every supplied frame."""
    if not frames:
        msg = "At least one evaluation frame is required."
        raise ValueError(msg)
    first = display_fields(frames[0])
    signature = tuple((field.key, field.label, field.unit, field.component_fields) for field in first)
    for frame in frames[1:]:
        current = display_fields(frame)
        if tuple((field.key, field.label, field.unit, field.component_fields) for field in current) != signature:
            msg = "Compared artifacts expose different display-field semantics."
            raise dataframe.ComparisonCompatibilityError(msg)
    return first


def case_field(
    case: EvaluationCase,
    field: DisplayField,
    *,
    source: Literal["reference", "prediction"],
) -> np.ndarray:
    """Return one learned case field or its declared vector-group magnitude."""
    values = case.reference if source == "reference" else case.prediction
    try:
        indices = tuple(case.fields.index(component) for component in field.component_fields)
    except ValueError as error:
        message = f"Case does not expose every component of display field {field.key!r}."
        raise dataframe.ComparisonCompatibilityError(message) from error
    if len(indices) == 1:
        return values[indices[0]]
    return np.sqrt(np.sum(values[np.asarray(indices)] ** 2, axis=0))


def display_grid(case: EvaluationCase) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return equally spaced 1-D and mesh coordinates from admitted extent/shape."""
    height, width = case.shape
    x_values = np.asarray(case.coordinates[0], dtype=float)
    y_values = np.asarray(case.coordinates[1], dtype=float)
    x = np.linspace(float(np.min(x_values)), float(np.max(x_values)), width)
    y = np.linspace(float(np.min(y_values)), float(np.max(y_values)), height)
    x_grid, y_grid = np.meshgrid(x, y)
    return x, y, x_grid, y_grid


def effectively_constant(values: np.ndarray) -> tuple[bool, float]:
    """Return near-constant status and the shared scale-aware tolerance."""
    numeric = np.asarray(values, dtype=float)
    if numeric.size < _MINIMUM_VARIATION_VALUES:
        return True, PARAMETER_VARIATION_ATOL
    if not np.isfinite(numeric).all():
        msg = "Variation checks require finite numeric values."
        raise ValueError(msg)
    scale = max(float(np.max(np.abs(numeric))), 1.0)
    tolerance = PARAMETER_VARIATION_ATOL + PARAMETER_VARIATION_RTOL * scale
    return float(np.ptp(numeric)) <= tolerance, tolerance


def _finite_variable(frame: pd.DataFrame, column: str, *, max_cases: int | None) -> tuple[bool, str]:
    """Apply the shared finite and near-constant policy to one admitted prefix."""
    selected = frame if max_cases is None else frame.iloc[:max_cases]
    values = np.asarray(pd.to_numeric(selected[column], errors="raise"), dtype=float)
    if values.size < _MINIMUM_VARIATION_VALUES:
        return False, "fewer than two admitted finite values"
    if not np.isfinite(values).all():
        return False, "contains non-finite values"
    constant, tolerance = effectively_constant(values)
    if constant:
        return False, f"constant within tolerance {tolerance:.3g}"
    return True, ""


def metadata_parameter_selection(
    frames: Sequence[SteadyTable],
    *,
    max_cases: int | None = None,
) -> ParameterSelection:
    """Filter and order parameters through one source-generation contract."""
    if not frames:
        msg = "At least one evaluation frame is required."
        raise ValueError(msg)
    if max_cases is not None and (isinstance(max_cases, bool) or not isinstance(max_cases, int) or max_cases <= 0):
        msg = "max_cases must be a positive integer when supplied."
        raise ValueError(msg)
    candidates = tuple(dataframe.numeric_metadata_columns(frames[0]))
    shared = set(candidates)
    for frame in frames[1:]:
        shared.intersection_update(dataframe.numeric_metadata_columns(frame))
    omitted: dict[str, str] = {}
    included: list[str] = []
    for column in candidates:
        if column not in shared:
            omitted[column] = "not shared by every displayed dataset"
            continue
        lowered = column.lower()
        leaf = lowered.removeprefix("geometry_").removeprefix("parameters_")
        if lowered.startswith("geometry_") or leaf in _STRUCTURAL_METADATA_LEAVES:
            omitted[column] = "fixed structural/grid metadata"
            continue
        if column not in _PARAMETER_BY_COLUMN:
            omitted[column] = "not a registered sampled sensitivity parameter"
            continue
        reasons = []
        for frame in frames:
            variable, reason = _finite_variable(frame.rows, column, max_cases=max_cases)
            if not variable:
                reasons.append(reason)
        if reasons:
            omitted[column] = "; ".join(dict.fromkeys(reasons))
            continue
        included.append(column)
    included.sort(key=lambda column: _PARAMETER_BY_COLUMN[column].order)
    return ParameterSelection(tuple(included), omitted)


def metadata_parameters(
    frames: Sequence[SteadyTable],
    *,
    max_cases: int | None = None,
) -> tuple[str, ...]:
    """Return shared variable inputs in canonical source-application order."""
    return metadata_parameter_selection(frames, max_cases=max_cases).included


def metadata_label(column: str) -> str:
    """Return the canonical concise label, including units when declared."""
    spec = _PARAMETER_BY_COLUMN.get(column)
    if spec is not None:
        return f"{spec.label} [{spec.unit}]" if spec.unit else spec.label
    for prefix in _METADATA_PREFIXES:
        if column.startswith(prefix):
            return column[len(prefix) :]
    return column


def reference_case_position(frame: SteadyTable, parameters: Sequence[str] | None = None) -> int:
    """Return the saved row position nearest the standardized parameter median."""
    columns = tuple(parameters) if parameters is not None else metadata_parameters((frame,))
    if not columns:
        return len(frame.rows) // 2
    values = frame.rows.loc[:, list(columns)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        msg = "Reference-case metadata must be finite."
        raise ValueError(msg)
    center = np.median(values, axis=0)
    scale = np.std(values, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    distances = np.sum(((values - center) / scale) ** 2, axis=1)
    return int(np.argmin(distances))


def case_number(frame: pd.DataFrame, row_position: int) -> int:
    """Return the canonical persisted case number at one saved row position."""
    if isinstance(row_position, bool) or not isinstance(row_position, int) or not 0 <= row_position < len(frame):
        msg = "row_position is outside the artifact membership."
        raise IndexError(msg)
    value = frame.iloc[row_position]["case_index"]
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = "case_index must be an integer."
        raise TypeError(msg)
    return int(value)


def transient_display_fields(frames: Iterable[TransientTable]) -> tuple[TransientDisplayField, ...]:
    """
    Return the display fields of transient tables: the stored states, then the grain moisture derived from the two water states.

    Raises
    ------
    ComparisonCompatibilityError
        If a table's objective covers other fields than the transient states.

    """
    for frame in frames:
        objective_fields = frame.metadata.artifact_provenance.get("evaluation", {}).get("objective", {}).get("fields", transient_artifact.STATE_ORDER)
        if tuple(objective_fields) != transient_artifact.STATE_ORDER:
            msg = f"Transient artifact objective covers {tuple(objective_fields)}, not the states {transient_artifact.STATE_ORDER}."
            raise dataframe.ComparisonCompatibilityError(msg)
    units = dict(zip(transient_artifact.STATE_ORDER, transient_artifact.STATE_UNITS, strict=True))
    stored = tuple(TransientDisplayField(key, field_label(key, control=True), unit, stored=True) for key, unit in units.items())
    return (*stored, TransientDisplayField("w_gr", field_label("w_gr", control=True), units["w_surf"], stored=False))
