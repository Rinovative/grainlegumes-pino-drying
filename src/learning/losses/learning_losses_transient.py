"""Compose the transient drying loss on reconstructed Train-scaled states and, for PI twins, the drying residuals.

Responsibilities:
  - Apply the shared group-weighted state loss to predicted and reference states
  - Apply one explicit data weight
  - Expose named total, data, and per-term data components for every training unit
  - Add six scaled drying-residual terms with linear warm-up for physics-informed runs, evaluating only the
    equations of terms with a positive weight and counting only transitions from the start time of their model step
  - Bind the Dataset's fixed physical values to the loss state, refusing other values on restore

Design principles:
  - The data term is the state error alone; under teacher forcing it equals the Train-scaled increment error
  - The data-only loss keeps no state; only the physics loss owns the warm-up position and fixed values
  - Residuals are evaluated on the physical states the rollout reconstructed, never on a decoded copy
  - Stored inputs and the crop are checked before any residual, and their refusal is an error; a domain refusal while
    evaluating can then only come from the model's predicted states and is a divergence

This module does NOT:
  - Reconstruct states, choose curricula, or run model recurrence
  - Define the state loss or its weights; ``losses.state`` and the task's error terms own them
  - Define the drying equations; ``domain.physics.transient_drying`` owns them

Notes:
  Physics terms per transition n -> n+1 with rates (s_{n+1} - s_n) / dt:
    backward_euler  R = storage(s_{n+1}) + operator(s_{n+1})
    trapezoid       R = (storage(s_n) + operator(s_n) + storage(s_{n+1}) + operator(s_{n+1})) / 2
    boundary        edge residuals of s_{n+1} with the inlet values at t_{n+1}, one-sided finite differences always.
  Scales per case from inputs only: S_w = r_surf_0 * mean(rho_bu_dry), the rate at T_kin_ref, for the four water equations,
  S_T = h_fg * S_w for heat, and S * L_y for the boundary fluxes. A term is the mean of (R / S)^2 over the
  cropped interior (boundary: over the edges) and the unit's transitions.
  Start time: every model step has its own hour. A transition counts when its stored start t_n lies at or after the
  hour of its step (dt_hours) minus TIME_TOLERANCE_H, compared in float64; every other transition, all of a step
  without an hour included, contributes exactly zero to every term and no gradient, and a term stays the mean over
  all of the unit's transitions. Evaluation, input checks and the divergence refusal still cover every transition.

"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor, nn

from src import datasets, domain
from src.domain.physics import domain_physics_transient_drying as drying

from .learning_losses_factory import TRANSIENT_PHYSICS_TERMS, TRANSIENT_TIME_SCHEMES

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .learning_losses_state import StateErrorLoss, StateScaling
    from .learning_losses_warmup import LinearWarmup

_SECONDS_PER_HOUR = 3600.0
_CONTRACT = datasets.contracts.transient.TRANSIENT_STEP_CONTRACT
_STATE = tuple(field.name for field in _CONTRACT.dynamic_state)
_STATIC = tuple(field.name for field in _CONTRACT.static_spatial_conditioning)
_SCALARS = tuple(field.name for field in _CONTRACT.scalar_conditioning)
_BOUNDARY = tuple(field.name for field in _CONTRACT.step_boundary_conditioning)
_CASE_FIELDS = ("eps_bed", "rho_bu_dry", "u", "v", "p")
# Every term but the boundary names one interior equation of ``DryingTerms``.
_INTERIOR_TERMS = TRANSIENT_PHYSICS_TERMS[:-1]


@dataclass(frozen=True, slots=True)
class TransientPhysicsInputs:
    """
    Hold the physical evidence of one rollout the drying residuals need.

    ``current`` and ``prediction`` are ``[U, L, 4, Y, X]`` start and predicted end states of every transition;
    ``static`` is ``[U, 7, Y, X]``, ``scalars`` ``[U, 9]``,``boundary`` ``[U, L, 7]`` and ``dt_hours`` ``[U, L]``,
    in the channel order of the transient step contract; ``start_hours`` ``[U, L]`` is each transition's stored start
    time t_n in hours. ``stored_current`` is true when every start state is a stored reference state (teacher forcing)
    and false when only the first one is (self-fed rollouts).
    """

    current: Tensor
    prediction: Tensor
    static: Tensor
    scalars: Tensor
    boundary: Tensor
    dt_hours: Tensor
    start_hours: Tensor
    stored_current: bool


def _real_number(value: object) -> float:
    """Return one setting as a float: NaN for booleans and non-numbers, infinity for integers beyond the float range."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return math.nan
    try:
        return float(value)
    except OverflowError:  # an integer beyond the float range is no finite number either
        return math.inf


class TransientStateLoss(nn.Module):
    """Weight the shared state loss of reconstructed drying states and expose one component per error term."""

    physics_enabled = False

    def __init__(self, *, data_loss: StateErrorLoss, data_weight: float = 1.0) -> None:
        """Validate the data weight and retain the shared state loss."""
        super().__init__()
        weight = _real_number(data_weight)
        if not math.isfinite(weight) or weight < 0.0:
            message = "data_weight must be a non-negative finite number."
            raise ValueError(message)
        self.data_loss = data_loss
        self.data_weight = weight

    @property
    def component_names(self) -> tuple[str, ...]:
        """Return the exact ordered named loss-component interface."""
        return ("total", "data", *(f"data_{term.id}" for term in self.data_loss.terms))

    def set_scaling(self, scaling: StateScaling) -> None:
        """Bind the run's Train state scales to the shared state loss."""
        self.data_loss.set_scaling(scaling)

    def unit_components(self, prediction: torch.Tensor, *, y: torch.Tensor, x: Any = None, spacing_factor: float = 1.0) -> dict[str, torch.Tensor]:
        """
        Return every named applied component ``[U]`` of Train-scaled predicted and reference states ``[U, L, 4, Y, X]``.

        The state error does not depend on the node spacing, so ``spacing_factor`` counts only for physics residuals.
        """
        del x, spacing_factor
        contributions = self.data_loss.unit_term_contributions(prediction, y)
        terms = {f"data_{name}": self.data_weight * value for name, value in contributions.items()}
        data = torch.stack(list(terms.values())).sum(dim=0)
        return {"total": data, "data": data, **terms}

    def forward(self, prediction: torch.Tensor, y: torch.Tensor, *, x: Any = None) -> torch.Tensor:
        """Return the differentiable total transient loss averaged over the units."""
        return self.unit_components(prediction, y=y, x=x)["total"].mean()


def _state(values: Tensor) -> drying.DryingState:
    """Bind ``[N, 4, Y, X]`` contract channels to the drying state."""
    return drying.DryingState(**{name: values[:, index] for index, name in enumerate(_STATE)})


class TransientPhysicsLoss(TransientStateLoss):
    """
    Add the scaled drying residuals of every transition to the transient data loss.

    Parameters
    ----------
    data_loss, data_weight
        As for :class:`TransientStateLoss`.
    fixed : domain.physics.transient_drying.DryingFixedValues
        Fixed physical values of the training Dataset's Sources.
    derivatives : domain.physics.derivatives.DerivativeOperator
        Interior derivative backend; the boundary always uses one-sided finite differences.
    grid_spacing : tuple[float, float]
        Run grid spacing in metres, rows then columns.
    interior_crop : int
        Cells removed from every edge of the interior residual fields.
    time_scheme : str
        One of ``TRANSIENT_TIME_SCHEMES``.
    chi : int
        0 or 1, passed to the vapour storage.
    start_h : Mapping[float, float | None]
        Physics start time in hours by model step in hours: a transition whose stored start t_n lies below the time
        of its step (beyond the time tolerance), or whose step has ``None``, contributes zero to every term and no
        gradient.
    weights : Mapping[str, LinearWarmup]
        One schedule per name of ``TRANSIENT_PHYSICS_TERMS``.

    """

    physics_enabled = True

    def __init__(
        self,
        *,
        data_loss: StateErrorLoss,
        data_weight: float,
        fixed: drying.DryingFixedValues,
        derivatives: domain.physics.derivatives.DerivativeOperator,
        grid_spacing: tuple[float, float],
        interior_crop: int,
        time_scheme: str,
        chi: int,
        start_h: Mapping[float, float | None],
        weights: Mapping[str, LinearWarmup],
    ) -> None:
        """Validate the physics settings and register the checkpointed warm-up position."""
        super().__init__(data_loss=data_loss, data_weight=data_weight)
        if time_scheme not in TRANSIENT_TIME_SCHEMES:
            msg = f"Unknown transient time scheme {time_scheme!r}; admitted: {TRANSIENT_TIME_SCHEMES}."
            raise ValueError(msg)
        if chi not in {0, 1} or isinstance(chi, bool):
            msg = f"chi must be 0 or 1, got {chi!r}."
            raise ValueError(msg)
        if isinstance(interior_crop, bool) or not isinstance(interior_crop, int) or interior_crop < 0:
            msg = f"interior_crop must be a non-negative integer, got {interior_crop!r}."
            raise ValueError(msg)
        if not all(0.0 < _real_number(step) < math.inf and (at is None or 0.0 <= _real_number(at) < math.inf) for step, at in start_h.items()):
            msg = f"start_h must map positive model steps to non-negative finite hours or None, got {start_h!r}."
            raise ValueError(msg)
        if set(weights) != set(TRANSIENT_PHYSICS_TERMS):
            msg = f"Transient physics needs one schedule per term {TRANSIENT_PHYSICS_TERMS}, got {sorted(weights)}."
            raise ValueError(msg)
        if _CONTRACT.time_unit != "h":
            msg = f"The transient step contract must count time in hours, got {_CONTRACT.time_unit!r}."
            raise ValueError(msg)
        self.fixed = fixed
        self.derivatives = derivatives
        self.boundary_derivatives = domain.physics.derivatives.build_derivative_operator("physical")
        self.spacing_y, self.spacing_x = (float(value) for value in grid_spacing)
        self.interior_crop = interior_crop
        self.time_scheme = time_scheme
        self.chi: Literal[0, 1] = 1 if chi == 1 else 0
        self.start_h = {float(step): math.inf if at is None else float(at) for step, at in start_h.items()}  # no start lies at infinity
        self.schedules = {term: weights[term] for term in TRANSIENT_PHYSICS_TERMS}
        self.register_buffer("progress", torch.zeros((), dtype=torch.float64), persistent=True)

    @property
    def physics_terms(self) -> tuple[str, ...]:
        """Return the ordered names of the weighted physics components."""
        return TRANSIENT_PHYSICS_TERMS

    @property
    def component_names(self) -> tuple[str, ...]:
        """Return the exact ordered named loss-component interface."""
        return (*super().component_names, *TRANSIENT_PHYSICS_TERMS)

    def get_extra_state(self) -> dict[str, Any]:
        """Return the fixed physical values the residuals were trained with."""
        return {"fixed_values": dataclasses.asdict(self.fixed)}

    def set_extra_state(self, state: Any) -> None:
        """Refuse a saved loss state whose fixed physical values differ from this run's."""
        if state != self.get_extra_state():
            msg = "Saved transient physics loss state was trained with other fixed physical values than this run's Dataset records."
            raise ValueError(msg)

    def set_progress(self, progress: float) -> None:
        """
        Set the checkpointed warm-up position: the committed fraction of the training budget.

        Booleans and negative or non-finite positions raise ``ValueError``.
        """
        if not 0.0 <= _real_number(progress) < math.inf:
            msg = f"progress must be a finite non-negative number, got {progress!r}."
            raise ValueError(msg)
        self.progress.fill_(progress)

    def component_weights(self, *, progress: float | None = None) -> dict[str, float]:
        """Return the data weight and the scheduled physics weights at ``progress`` or the checkpointed position."""
        position = float(self.progress.item()) if progress is None else progress
        return {"data": self.data_weight, **{term: schedule.value(position) for term, schedule in self.schedules.items()}}

    def telemetry_state(self, *, progress: float | None = None) -> dict[str, float]:
        """Return the applied physics weights and warm-up fractions."""
        position = float(self.progress.item()) if progress is None else progress
        telemetry: dict[str, float] = {}
        for term, schedule in self.schedules.items():
            telemetry[f"weight_{term}"] = schedule.value(position)
            telemetry[f"warmup_{term}_fraction"] = schedule.fraction(position)
        return telemetry

    def unit_components(self, prediction: Tensor, *, y: Tensor, x: Any = None, spacing_factor: float = 1.0) -> dict[str, Tensor]:
        """
        Return the data components and the weighted physics terms ``[U]``; ``x`` must be :class:`TransientPhysicsInputs`.

        The nodes of ``x`` and the states lie ``spacing_factor`` times as far apart as the run's; the crop counts cells of their own grid.

        Raises
        ------
        FloatingPointError
            If the drying equations refuse the model's predicted states (a divergence), with that refusal as its cause.
        ValueError
            If the interior crop empties the grid, the stored start states, case or inlet values leave the equations' domain
            (``DryingDomainError``), a stored interval is not finite and positive or no model step of ``start_h``, or a
            stored ``r_surf_0`` or mean ``rho_bu_dry`` is not positive.

        """
        if not isinstance(x, TransientPhysicsInputs):
            msg = "The transient physics loss requires TransientPhysicsInputs as x."
            raise TypeError(msg)
        # The crop is configuration: a grid it empties is refused at every batch, also while the warm-up weights are zero.
        domain.physics.derivatives.crop_interior(x.prediction, self.interior_crop)
        components = super().unit_components(prediction, y=y)
        weights = self.component_weights()
        active = tuple(term for term in TRANSIENT_PHYSICS_TERMS if weights[term] > 0.0)
        values: dict[str, Tensor] = {}
        if active:
            case, inlet = self._case(x, *x.prediction.shape[:2])
            starts = self._require_stored(x, case, inlet)
            try:
                values = self._unit_terms(x, active, case, inlet, starts, spacing_factor=spacing_factor)
            except drying.DryingDomainError as error:
                msg = f"The drying residuals refused the predicted states: {error}"
                raise FloatingPointError(msg) from error
        zeros = prediction.new_zeros(prediction.shape[0])
        for term in TRANSIENT_PHYSICS_TERMS:
            components[term] = weights[term] * values.get(term, zeros)
        components["total"] = components["data"] + torch.stack([components[term] for term in TRANSIENT_PHYSICS_TERMS]).sum(dim=0)
        return components

    def _case(self, x: TransientPhysicsInputs, units: int, length: int) -> tuple[drying.DryingCase, tuple[Tensor, Tensor]]:
        """Return the flattened ``[U * L]`` case inputs and the inlet T and omega at every transition's end."""

        def repeat(value: Tensor) -> Tensor:
            return value.unsqueeze(1).expand(units, length, *value.shape[1:]).reshape(units * length, *value.shape[1:])

        static = repeat(x.static)
        scalars = repeat(x.scalars).view(units * length, -1, 1, 1)
        boundary = x.boundary.reshape(units * length, -1, 1, 1)
        case = drying.DryingCase(
            **{name: static[:, _STATIC.index(name)] for name in _CASE_FIELDS},
            T_amb=boundary[:, _BOUNDARY.index("T_amb")],
            **{name: scalars[:, index] for index, name in enumerate(_SCALARS)},
        )
        return case, (boundary[:, _BOUNDARY.index("T_in_bc_t_n_plus_1")], boundary[:, _BOUNDARY.index("omega_in_bc_t_n_plus_1")])

    def _require_stored(self, x: TransientPhysicsInputs, case: drying.DryingCase, inlet: tuple[Tensor, Tensor]) -> Tensor:
        """
        Return the start hour ``[U * L]`` of every transition's model step, infinity for a step without one.

        Refuses stored start states, case or inlet values outside the equations' domain, intervals or scale factors
        not finite and positive, and an interval that is no model step of ``start_h``.
        """
        # Teacher forcing starts every transition from a stored state, a self-fed rollout only the first of its window.
        stored = x.current if x.stored_current else x.current[:, :1].expand_as(x.current)
        drying.validate_inputs(_state(stored.flatten(0, 1)), case, self.fixed, inlet=inlet)
        intervals = x.dt_hours.reshape(-1).to(torch.float64)
        starts = torch.full_like(intervals, math.nan)
        for step, at in self.start_h.items():
            starts = torch.where((intervals - step).abs() <= domain.time_axis.TIME_TOLERANCE_H, at, starts)
        # Both factors of S_w are finite now and each must be positive; one host synchronization checks them with the intervals.
        scales = (case.r_surf_0 > 0.0).all() & (case.rho_bu_dry.mean(dim=(-2, -1)) > 0.0).all()
        positive = ((x.dt_hours > 0.0) & x.dt_hours.isfinite()).all()
        intervals_valid, steps_known, scales_valid = torch.stack((positive, ~starts.isnan().any(), scales)).tolist()
        if not intervals_valid:
            msg = "Transient physics needs finite positive stored intervals dt_hours."
            raise ValueError(msg)
        if not steps_known:
            msg = f"Transient physics has no start time for a stored interval dt_hours; it was built for the model steps {list(self.start_h)} h."
            raise ValueError(msg)
        if not scales_valid:
            msg = "Transient physics needs a positive stored r_surf_0 and mean rho_bu_dry in every case; their product scales every residual."
            raise ValueError(msg)
        return starts

    def _unit_terms(
        self,
        x: TransientPhysicsInputs,
        active: tuple[str, ...],
        case: drying.DryingCase,
        inlet: tuple[Tensor, Tensor],
        starts: Tensor,
        *,
        spacing_factor: float,
    ) -> dict[str, Tensor]:
        """Return the unweighted mean squared scaled residual ``[U]`` of every active term."""
        units, length = x.prediction.shape[:2]
        spacing_x, spacing_y = spacing_factor * self.spacing_x, spacing_factor * self.spacing_y
        # Compared in float64, since one float32 step of the stored times exceeds the time tolerance from 16 h on.
        counted = x.start_hours.to(torch.float64).reshape(-1) >= starts - domain.time_axis.TIME_TOLERANCE_H
        # Every transition is evaluated, an uncounted one on detached states: the residuals never mix transitions, so even
        # its non-finite residual sends no gradient to the states, and the counted transitions keep theirs.
        rows = counted.view(units, length, 1, 1, 1)
        start, end = (_state(torch.where(rows, value, value.detach()).flatten(0, 1)) for value in (x.current, x.prediction))
        water_scale = case.r_surf_0 * case.rho_bu_dry.mean(dim=(-2, -1), keepdim=True)
        heat_scale = self.fixed.h_fg * water_scale
        height = (x.prediction.shape[-2] - 1) * spacing_y

        def unit_mean(per_transition: Tensor) -> Tensor:
            # Replacing, not multiplying, keeps a non-finite value of an uncounted transition out of the term.
            return torch.where(counted, per_transition, torch.zeros_like(per_transition)).view(units, length).mean(dim=1)

        values: dict[str, Tensor] = {}
        interior = tuple(term for term in _INTERIOR_TERMS if term in active)
        if interior:
            dt = (x.dt_hours.reshape(-1) * _SECONDS_PER_HOUR).view(-1, 1, 1)
            rates = drying.DryingState(**{name: (getattr(end, name) - getattr(start, name)) / dt for name in _STATE})

            def evaluate(state: drying.DryingState) -> drying.DryingTerms:
                storage = drying.interior_storage(state, rates, case, self.fixed, chi=self.chi, equations=interior)
                return storage + drying.interior_operator(state, case, self.fixed, self.derivatives, spacing_x, spacing_y, equations=interior)

            # The trapezoid averages the residuals at both ends; backward Euler evaluates the end alone.
            residual, share = (evaluate(end), 1.0) if self.time_scheme == "backward_euler" else (evaluate(start) + evaluate(end), 0.5)
            for term in interior:
                scaled = share * getattr(residual, term) / (heat_scale if term == "heat" else water_scale)
                cropped = domain.physics.derivatives.crop_interior(scaled, self.interior_crop)
                values[term] = unit_mean(cropped.square().mean(dim=(-2, -1)))
        if "boundary" in active:
            edges = drying.boundary_residuals(
                end, case, self.fixed, self.boundary_derivatives, spacing_x, spacing_y, T_in=inlet[0], omega_in=inlet[1]
            )
            squares = [
                (getattr(edges, item.name) / ((heat_scale if item.name.endswith("_heat") else water_scale) * height).flatten(1)).square().mean(dim=1)
                for item in dataclasses.fields(edges)
            ]
            values["boundary"] = unit_mean(torch.stack(squares).mean(dim=0))
        return values
