"""Fit the transient Train scaling from the stored Train cases, one case at a time and independent of any model step.

Responsibilities:
  - Admit each selected Train case once as one step-independent ``StoredTransientCase`` on one shared grid
  - Accumulate case-equal statistics: every regular state, its derived grain moisture and its equilibrium-water inputs, the
    inlet humidity ratio of the schedule at every regular state time, static fields and material scalars once per case
  - Build the common Train scaling of both tasks from those statistics under the transient fit policy

Design principles:
  - Statistics consume stored Train states only; no state is reconstructed from a float32 increment
  - Every Train case weighs one; its regular states weigh equally within it; the exact stop is never used
  - The fit sees no model step, so the same Train cases and spatial view give the same statistics at every step

This module does NOT:
  - Load HDF5 or PT shards or select Dataset memberships
  - Define, persist or apply the scaling state; ``datasets.preprocessing.normalization`` owns it for both tasks

Notes:
  Fit policy ``case_equal_regular_states_schedule_at_regular_times``:
    - A case with S regular states contributes each of them with weight 1 / S inside the case; ``w_gr`` uses the
      ``f_surf`` of the case, the equilibrium-water inputs its isotherm and density, in the tensorizer's float32.
    - The material and equilibrium-water inputs that the tensorizer of the preprocessing selects contribute their
      transformed values (``normalization.transform_channels``).
    - The inlet humidity ratio contributes the stored schedule evaluated at the same S regular times, so redundant
      schedule knots and the model step do not change it.

"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final

import torch

from src import datasets, domain

from .learning_transient_contracts import equilibrium_inputs, material_inputs

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

_TASK: Final = "transient_drying"


def _positive_horizon(value: Any) -> float:
    """Return one positive finite configured horizon."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
        message = "horizon must be one positive finite number."
        raise ValueError(message)
    return float(value)


def fit_transient_scaling(
    cases: Iterable[datasets.contracts.transient.StoredTransientCase],
    *,
    preprocessing: Mapping[str, Any],
    dataset_identity: Mapping[str, Any],
    train_membership_digest: str,
    horizon: float,
) -> datasets.preprocessing.normalization.TrainScaling:
    """
    Fit the case-equal transient scaling from the stored Train cases only.

    Parameters
    ----------
    cases : Iterable[StoredTransientCase]
        Each selected Train case exactly once, on the training spatial view.
    preprocessing : Mapping[str, Any]
        The transient preprocessing specification; it must name the transient fit policy and the tensorizer.
    dataset_identity : Mapping[str, Any]
        Dataset identity the scaling binds.
    train_membership_digest : str
        SHA-256 of the Train membership.
    horizon : float
        Configured regular horizon in hours; every case's last regular time must lie within it.

    Returns
    -------
    TrainScaling
        The fitted transient scaling.

    Raises
    ------
    TypeError
        If a case is not a ``StoredTransientCase``.
    ValueError
        If no case is given, a case repeats, cases disagree on the grid, a case extends past the horizon, or the
        preprocessing does not name the transient fit policy.

    """
    normalization = datasets.preprocessing.normalization
    resolved_horizon = _positive_horizon(horizon)
    contract = datasets.contracts.transient
    state_names = tuple(field.name for field in contract.TRANSIENT_STEP_CONTRACT.dynamic_state)
    f_surf_index = tuple(field.name for field in contract.TRANSIENT_STEP_CONTRACT.scalar_conditioning).index("f_surf")
    omega_column = contract.INLET_SCHEDULE_PRIMITIVES.index("omega_in_bc")
    groups = normalization.expected_groups(_TASK, preprocessing.get("tensorizer"))
    moments = {name: normalization.CaseWeightedMoments(len(channels)) for name, channels in groups.items()}
    seen: set[str] = set()
    spatial_shape: tuple[int, int] | None = None
    for case in cases:
        if not isinstance(case, contract.StoredTransientCase):
            message = "Transient scaling consumes StoredTransientCase objects only."
            raise TypeError(message)
        if case.package_case_id in seen:
            message = f"Transient scaling received Train case {case.package_case_id!r} twice."
            raise ValueError(message)
        seen.add(case.package_case_id)
        shape = (int(case.states.shape[2]), int(case.states.shape[3]))
        if spatial_shape not in {None, shape}:
            message = "Transient scaling Train cases do not share one spatial shape."
            raise ValueError(message)
        spatial_shape = shape
        if float(case.state_time[-1]) > resolved_horizon + domain.time_axis.TIME_TOLERANCE_H:
            message = f"Train case {case.package_case_id!r} extends past the configured horizon {resolved_horizon} h."
            raise ValueError(message)
        states = torch.from_numpy(case.states)
        f_surf = float(case.scalars[f_surf_index])
        surface, internal = case.states[:, state_names.index("w_surf")], case.states[:, state_names.index("w_int")]
        grain = domain.moisture.granular_water_content(surface, internal, f_surf)
        omega = case.schedule.at(case.state_time)[:, omega_column]
        moments["state"].update(states.transpose(0, 1))
        moments["grain_moisture"].update(torch.from_numpy(grain).unsqueeze(0))
        moments["omega_boundary"].update(torch.from_numpy(omega).unsqueeze(0))
        static, scalars = torch.from_numpy(case.static), torch.from_numpy(case.scalars)
        equilibrium = equilibrium_inputs(states, static, scalars, groups["equilibrium"])
        moments["equilibrium"].update(normalization.transform_channels(equilibrium, groups["equilibrium"], dim=1).transpose(0, 1))
        moments["static"].update(static)
        moments["scalar"].update(normalization.transform_channels(material_inputs(scalars, groups["scalar"]), groups["scalar"], dim=-1))
        for moment in moments.values():
            moment.close_case()
    if spatial_shape is None:
        message = "Transient scaling fit requires at least one Train case."
        raise ValueError(message)
    return normalization.build_scaling(
        _TASK,
        preprocessing=preprocessing,
        dataset_identity=dataset_identity,
        train_membership_digest=train_membership_digest,
        spatial_shape=spatial_shape,
        moments=moments,
        horizon=resolved_horizon,
    )
