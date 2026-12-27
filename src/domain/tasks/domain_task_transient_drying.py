"""Declare the authoritative two-dimensional transient grain-drying task contract.

Responsibilities:
  - Define the ordered inputs, their model-only alternatives, the switches that select the network inputs from both, and
    reconstructed-state metrics
  - Bind transient field units and representations to Dataset runtime semantics
  - Declare data-only training defaults without executable dataset selection
  - Own the physical-bound diagnostic of reconstructed states shared by training validation and artifacts

Design principles:
  - Increment outputs remain distinct from reconstructed evaluation fields
  - Every selection of inputs keeps the declared channel order and the explicit coordinates
  - The data contract names the inputs alone, no switch and no alternative, so another choice of network inputs leaves
    every Dataset identity as it is
  - Physics selection is explicit even when no residual is supported
  - A finite physical-bound violation is a diagnostic: it never stops a rollout, clamps a value or decides eligibility

This module does NOT:
  - Materialize transient Dataset samples or normalize tensors
  - Implement recurrence, rollout, loss, metric, or physics equations
  - Select executable dataset packages or training configurations
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, Final, Literal, get_args

import numpy as np

from .domain_task_spec import (
    TRAIN_SCALING_KIND,
    FieldSpec,
    MetricSpec,
    OutputGroupSpec,
    PhysicsSpec,
    PreprocessingSpec,
    ReferenceFloorSpec,
    TaskSpec,
    field_metric_specs,
)

_TRANSIENT_INPUTS = (
    FieldSpec("T", "state", "K", "identity_before_train_normalization"),
    FieldSpec("phi", "state", "1", "identity_before_train_normalization"),
    FieldSpec("w_surf", "state", "kg/m^3", "identity_before_train_normalization"),
    FieldSpec("w_int", "state", "kg/m^3", "identity_before_train_normalization"),
    FieldSpec("x", "coordinate", "m", "identity_before_train_normalization"),
    FieldSpec("y", "coordinate", "m", "identity_before_train_normalization"),
    FieldSpec("u", "airflow", "m/s", "identity_before_train_normalization"),
    FieldSpec("v", "airflow", "m/s", "identity_before_train_normalization"),
    FieldSpec("p", "airflow", "Pa", "identity_before_train_normalization"),
    FieldSpec("eps_bed", "porosity", "1", "identity_before_train_normalization"),
    FieldSpec("rho_bu_dry", "material", "kg/m^3", "identity_before_train_normalization"),
    FieldSpec("T_in_bc_t_n", "boundary", "K", "identity_before_train_normalization"),
    FieldSpec("T_in_bc_t_n_plus_1", "boundary", "K", "identity_before_train_normalization"),
    FieldSpec("omega_in_bc_t_n", "boundary", "kg/kg", "identity_before_train_normalization"),
    FieldSpec("omega_in_bc_t_n_plus_1", "boundary", "kg/kg", "identity_before_train_normalization"),
    FieldSpec("T_amb", "boundary", "K", "identity_before_train_normalization"),
    FieldSpec("T_in_bc_step_mean", "boundary", "K", "identity_before_train_normalization"),
    FieldSpec("omega_in_bc_step_mean", "boundary", "kg/kg", "identity_before_train_normalization"),
    # The drawn material scalars are standardized in the space they are drawn in, the transforms of registry.yaml.
    FieldSpec("r_surf_0", "material", "1/s", "log_before_train_normalization"),
    FieldSpec("r_int_surf", "material", "1", "log_before_train_normalization"),
    FieldSpec("f_surf", "material", "1", "logit_before_train_normalization"),
    FieldSpec("E_a", "material", "J/mol", "identity_before_train_normalization"),
    # The equilibrium water of the current state replaces the stored Oswin coefficients; its humidity slope grows by decades.
    FieldSpec("w_eq", "state_derived", "kg/m^3", "identity_before_train_normalization"),
    FieldSpec("dw_eq_dT", "state_derived", "kg/(m^3*K)", "identity_before_train_normalization"),
    FieldSpec("dw_eq_dphi", "state_derived", "kg/m^3", "log_before_train_normalization"),
    FieldSpec("k_gr", "material", "W/(m*K)", "log_before_train_normalization"),
    FieldSpec("cp_gr_dry", "material", "J/(kg*K)", "log_before_train_normalization"),
)
_INPUT_ALTERNATIVES = (
    # The coefficients of the water equations at T_kin_ref: m_evap = rate (w_surf - w_eq) and j_int = rate (w_int - w_surf);
    # E_a, which stays an input beside them, takes both to the local temperature.
    FieldSpec("surface_evaporation_rate", "material", "1/s", "log_before_train_normalization"),
    FieldSpec("internal_exchange_rate", "material", "1/s", "log_before_train_normalization"),
    # w_surf - w_eq, the signed driving difference of the evaporation.
    FieldSpec("equilibrium_distance", "state_derived", "kg/m^3", "identity_before_train_normalization"),
)

Kinetics = Literal["drawn", "rates"]
# The drawn scalars and the rates that take their places.
_RATES: Final = {"r_surf_0": "surface_evaporation_rate", "r_int_surf": "internal_exchange_rate"}


@dataclass(frozen=True, slots=True)
class ModelInputs:
    """
    Select the network inputs from the task's inputs and their alternatives.

    Attributes
    ----------
    pressure : bool
        Whether the network sees the static pressure ``p``; physics loss and artifacts read it either way.
    equilibrium_distance : bool
        Whether the network sees ``w_surf - w_eq`` of the current state.
    kinetics : {"drawn", "rates"}
        Whether it sees the drawn scalars ``r_surf_0`` and ``r_int_surf`` or the two rates the equations form from them at
        ``T_kin_ref``; it sees the activation energy ``E_a`` either way.

    Raises
    ------
    TypeError
        If a switch is not a boolean.
    ValueError
        If the kinetics are neither ``drawn`` nor ``rates``.

    """

    pressure: bool
    equilibrium_distance: bool
    kinetics: Kinetics

    def __post_init__(self) -> None:
        """Reject switches of another type and unknown kinetics."""
        for name in ("pressure", "equilibrium_distance"):
            if not isinstance(getattr(self, name), bool):
                msg = f"model_inputs.{name} must be true or false, got {getattr(self, name)!r}."
                raise TypeError(msg)
        if self.kinetics not in get_args(Kinetics):
            msg = f"model_inputs.kinetics must be one of {list(get_args(Kinetics))}, got {self.kinetics!r}."
            raise ValueError(msg)

    @classmethod
    def from_mapping(cls, value: object) -> ModelInputs:
        """Admit one serialized selection that states every switch."""
        required = {field.name for field in fields(cls)}
        if not isinstance(value, Mapping) or set(value) != required:
            msg = f"model_inputs must be a mapping with exactly {sorted(required)}, got {value!r}."
            raise ValueError(msg)
        return cls(**value)

    def as_dict(self) -> dict[str, Any]:
        """Return the serialized selection."""
        return asdict(self)

    @property
    def field_names(self) -> tuple[str, ...]:
        """Return the selected input fields in task order, the rates in the places of the drawn scalars and the distance after ``dw_eq_dphi``."""
        names = [field.name for field in _TRANSIENT_INPUTS if self.pressure or field.name != "p"]
        if self.kinetics == "rates":
            names = [_RATES.get(name, name) for name in names]
        if self.equilibrium_distance:
            names.insert(names.index("dw_eq_dphi") + 1, "equilibrium_distance")
        return tuple(names)


TRANSIENT_DRYING = TaskSpec(
    id="transient_drying",
    inputs=_TRANSIENT_INPUTS,
    input_alternatives=_INPUT_ALTERNATIVES,
    # The entry the data contract was registered with; its digest covers it, and no network input depends on it.
    data_profile=("canonical_physics_complete", "explicit_x_y"),
    outputs=(
        FieldSpec("delta_T", "state", "K", "next_state_minus_current_state"),
        FieldSpec("delta_phi", "state", "1", "next_state_minus_current_state"),
        FieldSpec("delta_w_surf", "state", "kg/m^3", "next_state_minus_current_state"),
        FieldSpec("delta_w_int", "state", "kg/m^3", "next_state_minus_current_state"),
    ),
    metric_fields=(
        FieldSpec("T", "state", "K", "reconstructed_current_plus_predicted_increment"),
        FieldSpec("phi", "state", "1", "reconstructed_current_plus_predicted_increment"),
        FieldSpec("w_surf", "state", "kg/m^3", "reconstructed_current_plus_predicted_increment"),
        FieldSpec("w_int", "state", "kg/m^3", "reconstructed_current_plus_predicted_increment"),
    ),
    output_groups=(
        OutputGroupSpec("temperature", ("T",)),
        OutputGroupSpec("humidity", ("phi",)),
        OutputGroupSpec("grain_moisture", ("w_surf", "w_int")),
    ),
    tensor_layout=("batch", "channel", "y", "x"),
    operator_axes=(2, 3),
    normalization_axes=(0, 2, 3),
    preprocessing=PreprocessingSpec(normalization=TRAIN_SCALING_KIND, fit_split="train"),
    reference_floors=(
        ReferenceFloorSpec("T", 1.0),
        ReferenceFloorSpec("phi", 1.0e-3),
        ReferenceFloorSpec("w_surf", 0.1),
        ReferenceFloorSpec("w_int", 0.1),
    ),
    data_losses=("mse", "h1"),
    default_metrics=(
        MetricSpec(
            id="normalized_drying_group_macro_rmse",
            kind="group_macro_rmse",
            space="physical",
            fields=("T", "phi", "w_surf", "w_int"),
            reduction="material_case_mean",
            direction="minimize",
        ),
        *field_metric_specs(("T", "phi", "w_surf", "w_int")),
    ),
    physics=PhysicsSpec(
        kind="none",
        equation_set="data_only",
        continuity="none",
        boundary="none",
    ),
    temporal_conditioning_kinds=("none", "normalized_current_time"),
    training_airflow_source="comsol_reference",
)

# Gross divergence screens of the reconstructed state (T, phi, w_surf, w_int), not physical admissibility; see docs/06.
TEMPERATURE_RANGE_K: Final = (0.0, 2_000.0)
PHI_RANGE: Final = (0.0, 1.10)
EXCLUDED_CORNER_BLOCK: Final = 2


def physical_invalid_mask(states: np.ndarray) -> np.ndarray:
    """
    Return the finite reconstructed values outside the maintained field domains.

    ``states`` holds the channels ``(T, phi, w_surf, w_int)`` on axis ``-3`` and the
    grid on the last two axes. Inclusive bounds: T in [0, 2000] K, phi in [0, 1.10],
    non-negative moisture. The 2x2 corner blocks are excluded, and non-finite values
    are never physically invalid (they are counted separately).
    """
    array = np.asarray(states)
    finite = np.isfinite(array)
    invalid = np.zeros(array.shape, dtype=bool)
    lower, upper = TEMPERATURE_RANGE_K
    invalid[..., 0, :, :] = finite[..., 0, :, :] & ((array[..., 0, :, :] < lower) | (array[..., 0, :, :] > upper))
    invalid[..., 1, :, :] = finite[..., 1, :, :] & ((array[..., 1, :, :] < PHI_RANGE[0]) | (array[..., 1, :, :] > PHI_RANGE[1]))
    invalid[..., 2:, :, :] = finite[..., 2:, :, :] & (array[..., 2:, :, :] < 0.0)
    block = EXCLUDED_CORNER_BLOCK
    for rows in (slice(None, block), slice(-block, None)):
        for columns in (slice(None, block), slice(-block, None)):
            invalid[..., rows, columns] = False
    return invalid
