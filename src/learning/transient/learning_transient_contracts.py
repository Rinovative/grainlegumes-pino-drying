"""Define immutable transient model-input and output-form contracts.

Responsibilities:
  - Bind tensorization to the registered transient task and Dataset contract
  - Declare exact model channel ordering: selected input fields, the step channel, optional current time
  - Derive the equilibrium-water inputs of a state, which stand where the Dataset stores the Oswin coefficients, and
    the material inputs of a case, with the kinetics as drawn or as the rates of the equations
  - Name the two forms of the raw model output
  - Serialize the model-facing contract for scaling and checkpoint identity
  - Compare float times and steps in hours: values cast from one stored or configured value within the time
    tolerance, the float end ``t_n + dt`` of a step within the tolerance plus the rounding of its own operands

Design principles:
  - The task owns the input fields, their alternatives, the order and the switches that select from them
  - The existing temporal-policy owner remains authoritative
  - The step and optional time channels are no task fields; every model sees its step
  - A rounding allowance comes only from the actual operands of a float sum, element by element, never from a
    multiple of the dtype's epsilon at the compared magnitude

This module does NOT:
  - Fit scaling statistics or materialize Dataset samples
  - Define another temporal-conditioning vocabulary
  - Execute model inference or training
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import torch

from src import datasets, domain
from src.domain.tasks.domain_task_transient_drying import ModelInputs
from src.learning.learning_temporal import TemporalConditioningSpec

# The model step in hours, unscaled: one hour is its fixed physical scale.
STEP_CHANNEL: Final = "dt"
# Each ``model.output``: the network predicts the scaled increment or the next state in the Train state scaling.
OUTPUT_FORMS: Final = ("increment", "state")
# The stored isotherm coefficients and the equilibrium-water inputs that take their three places in the input order.
_OSWIN_COEFFICIENTS: Final[tuple[str, ...]] = ("A_osw", "B_osw", "C_osw")
_EQUILIBRIUM_WATER: Final[tuple[str, ...]] = ("w_eq", "dw_eq_dT", "dw_eq_dphi")


@dataclass(frozen=True, slots=True)
class TransientTensorizerSpec:
    """
    Describe one exact transient model channel contract.

    Parameters
    ----------
    model_inputs : ModelInputs
        Task-owned selection of the network inputs.
    temporal_conditioning : TemporalConditioningSpec
        Existing task-supported model-facing time policy.

    Raises
    ------
    TypeError
        If the input selection or temporal conditioning is not an admitted policy object.
    ValueError
        If the task does not support the temporal conditioning.
    RuntimeError
        If task and Dataset field ordering disagree.

    """

    model_inputs: ModelInputs
    temporal_conditioning: TemporalConditioningSpec

    def __post_init__(self) -> None:
        """Require admitted policies and the Dataset field contract."""
        if not isinstance(self.model_inputs, ModelInputs) or not isinstance(self.temporal_conditioning, TemporalConditioningSpec):
            message = "model_inputs must be ModelInputs and temporal_conditioning a TemporalConditioningSpec."
            raise TypeError(message)
        task = domain.tasks.registry.get_task("transient_drying")
        if self.temporal_conditioning.kind not in task.temporal_conditioning_kinds:
            message = f"Task {task.id!r} does not support temporal conditioning {self.temporal_conditioning.kind!r}."
            raise ValueError(message)
        contract = datasets.contracts.transient.TRANSIENT_STEP_CONTRACT
        groups = (
            contract.dynamic_state,
            contract.static_spatial_conditioning,
            contract.step_boundary_conditioning,
            contract.scalar_conditioning,
        )
        derived: dict[str, str] = dict(zip(_OSWIN_COEFFICIENTS, _EQUILIBRIUM_WATER, strict=True))
        expected = tuple(derived.get(field.name, field.name) for group in groups for field in group)
        if task.input_names != expected:
            message = "Transient task inputs disagree with TRANSIENT_STEP_CONTRACT field ordering."
            raise RuntimeError(message)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> TransientTensorizerSpec:
        """Admit one strict serialized tensorizer selection."""
        if not isinstance(value, Mapping):
            message = "Transient tensorizer selection must be a mapping."
            raise TypeError(message)
        required = {"model_inputs", "temporal_conditioning"}
        if set(value) != required:
            message = f"Transient tensorizer selection keys must be exactly {sorted(required)}."
            raise ValueError(message)
        temporal = value["temporal_conditioning"]
        if not isinstance(temporal, Mapping):
            message = "Transient temporal conditioning must be a mapping."
            raise TypeError(message)
        return cls(
            model_inputs=ModelInputs.from_mapping(value["model_inputs"]),
            temporal_conditioning=TemporalConditioningSpec.from_mapping(temporal),
        )

    @property
    def model_channel_names(self) -> tuple[str, ...]:
        """Return the selected input fields, the step channel ``dt``, and optional normalized current time."""
        fields = (*self.model_inputs.field_names, STEP_CHANNEL)
        if self.temporal_conditioning.kind == "normalized_current_time":
            return (*fields, "normalized_current_time")
        return fields

    @property
    def in_channels(self) -> int:
        """Return the derived model input channel count."""
        return len(self.model_channel_names)

    @property
    def positional_embedding(self) -> None:
        """Require explicit coordinate channels instead of a model embedding."""
        return None

    def selection_dict(self) -> dict[str, object]:
        """Return the minimal reconstructable tensorizer selection."""
        return {
            "model_inputs": self.model_inputs.as_dict(),
            "temporal_conditioning": self.temporal_conditioning.as_dict(),
        }

    def as_dict(self) -> dict[str, object]:
        """Return the complete persisted tensorizer identity."""
        return {
            **self.selection_dict(),
            "model_channel_names": list(self.model_channel_names),
            "positional_embedding": None,
        }


def material_inputs(scalars: torch.Tensor, names: tuple[str, ...]) -> torch.Tensor:
    """
    Return the named physical material inputs ``[..., len(names)]`` of stored scalars ``[..., 9]`` in contract order.

    The two rates are the coefficients of ``evaporation_rate`` and ``internal_transfer`` in the drying equations at
    ``T_kin_ref``: ``f_surf r_surf_0`` and ``(1 - f_surf) r_int_surf r_surf_0``, both in 1/s.
    """
    contract = datasets.contracts.transient.TRANSIENT_STEP_CONTRACT
    material = dict(zip((field.name for field in contract.scalar_conditioning), scalars.unbind(-1), strict=True))
    material["surface_evaporation_rate"] = material["f_surf"] * material["r_surf_0"]
    material["internal_exchange_rate"] = (1.0 - material["f_surf"]) * material["r_int_surf"] * material["r_surf_0"]
    return torch.stack([material[name] for name in names], dim=-1)


def equilibrium_inputs(states: torch.Tensor, static: torch.Tensor, scalars: torch.Tensor, names: tuple[str, ...]) -> torch.Tensor:
    """
    Return the named physical state-derived inputs of each given state.

    Parameters
    ----------
    states : torch.Tensor
        Current physical states ``[N, 4, Y, X]``: the network's own ones in a rollout, the stored ones in the fit.
    static : torch.Tensor
        Static conditioning ``[N, 7, Y, X]``, or ``[7, Y, X]`` of the one case all states belong to.
    scalars : torch.Tensor
        Stored scalar conditioning ``[N, 9]``, or ``[9]`` of that one case.
    names : tuple[str, ...]
        Requested ones of ``w_eq``, ``dw_eq_dT``, ``dw_eq_dphi`` and ``equilibrium_distance`` (``w_surf - w_eq``).

    Returns
    -------
    torch.Tensor
        Channels ``[N, len(names), Y, X]`` in the order of ``names``. A product that overflows for a diverged state is
        infinite; its encoding saturates.

    """
    contract = datasets.contracts.transient.TRANSIENT_STEP_CONTRACT
    state = dict(zip((field.name for field in contract.dynamic_state), states.unbind(-3), strict=True))
    fields = dict(zip((field.name for field in contract.static_spatial_conditioning), static.unbind(-3), strict=True))
    material = dict(zip((field.name for field in contract.scalar_conditioning), scalars[..., None, None].unbind(-3), strict=True))
    a_osw, b_osw, c_osw = (material[name] for name in _OSWIN_COEFFICIENTS)
    water = domain.moisture.equilibrium_water_fields(state["phi"], state["T"], fields["rho_bu_dry"], a_osw=a_osw, b_osw=b_osw, c_osw=c_osw)
    derived: dict[str, torch.Tensor] = dict(zip(_EQUILIBRIUM_WATER, water, strict=True))
    derived["equilibrium_distance"] = state["w_surf"] - derived["w_eq"]
    return torch.stack([derived[name] for name in names], dim=-3)


def _half_unit(value: torch.Tensor) -> torch.Tensor:
    """Return half the gap above each ``|value|`` in its dtype, the largest error of rounding a real number to it."""
    magnitude = value.abs()
    # Step toward the largest finite value rather than infinity, so the allowance stays finite at the top of the range.
    return 0.5 * (torch.nextafter(magnitude, magnitude.new_tensor(torch.finfo(magnitude.dtype).max)) - magnitude)


def times_agree(first: torch.Tensor, second: torch.Tensor | float) -> bool:
    """
    Return whether float times or steps in hours agree element-wise within ``domain.time_axis.TIME_TOLERANCE_H``.

    For values that are each rounded once to their dtype from one stored time, one float64 difference of stored
    times or one configured step: the shared endpoint of two joined transitions, the steps of one chain, and a step
    with its configured value. Two such values that agree within the tolerance before rounding agree within it plus
    half a unit in the last place of each after rounding, which this allowance admits: in float32 a 16.2 h step
    resolves to 1.9e-6 h, so two steps of one chain within the stored clock's budget can round to neighbouring
    floats, while times four units apart at 168 h (6.1e-5 h) stay two times. Compare the float end of a step, a sum
    rounded once more, with :func:`steps_end_at`.
    """
    other = torch.as_tensor(second, dtype=first.dtype, device=first.device)
    rounding = _half_unit(first) + _half_unit(other)
    return bool(((first - other).abs() <= domain.time_axis.TIME_TOLERANCE_H + rounding).all())


def steps_end_at(t_n: torch.Tensor, dt: torch.Tensor, t_next: torch.Tensor) -> bool:
    """
    Return whether every float step ``t_n + dt`` ends at ``t_next`` in hours, element-wise after broadcasting.

    ``t_n``, ``dt`` and ``t_next`` are each rounded once from float64 stored times and their difference, and their
    sum is rounded once more, so the end agrees within ``domain.time_axis.TIME_TOLERANCE_H`` plus half a unit in the
    last place of each of these four values, taken from the value itself. In float32 at 168 h that allowance is
    about 2.4e-5 h: the 0.1 h step from 64.0 h to 64.1 h passes, a 0.10006 h step from 167.9 h to 168.0 h does not.
    """
    end = t_n + dt
    rounding = _half_unit(t_n) + _half_unit(dt) + _half_unit(t_next) + _half_unit(end)
    return bool(((end - t_next).abs() <= domain.time_axis.TIME_TOLERANCE_H + rounding).all())
