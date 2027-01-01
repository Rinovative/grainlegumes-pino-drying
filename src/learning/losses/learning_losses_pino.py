"""Compose supervised and task-owned physics-informed loss components.

Responsibilities:
  - Combine named data, momentum, continuity, and boundary contributions
  - Apply one explicit weight and deterministic warmup per physics term
  - Construct physical tensor views once for domain-owned physics evaluators
  - Expose named components for every case of a batch and reusable domain diagnostics

Design principles:
  - Named loss components remain stable across supervised and physics-enabled runs
  - Normalized predictions are converted to physical views explicitly and once
  - Warmup is a function of the committed fraction of the training budget alone

This module does NOT:
  - Define equations, derivatives, residuals, or boundaries. ``domain`` owns them
  - Parse semantic config or select implementations. ``losses.factory`` owns selection
  - Define or aggregate dataset metrics. ``learning.metrics`` owns evaluation
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor, nn

from src import domain

from .learning_losses_state import StateErrorLoss, StateScaling

if TYPE_CHECKING:
    from collections.abc import Collection

    from .learning_losses_warmup import LinearWarmup


class PhysicalScaling(StateScaling, Protocol):
    """Define the Train-scaling surface that the data and physics terms need."""

    def decode_inputs(self, value: Tensor, *, reference: Tensor | None = None) -> Tensor:
        """Return physical model inputs from standardized ones and the per-case reference."""
        ...

    def decode_state(self, value: Tensor, *, reference: Tensor | None = None) -> Tensor:
        """Return physical states from standardized ones and the per-case reference."""
        ...


class SemanticComposedLoss(nn.Module):
    """
    Compose one supervised or physics-informed semantic training objective.

    Named returned contributions are already weighted, so ``total`` is exactly
    the sum of ``data``, ``momentum``, ``continuity``, and ``boundary``. The
    physics terms are dimensionless domain diagnostics, each with its own
    schedule. Disabled physics components remain present as scalar zeros,
    giving supervised and physics-informed training one stable interface. A
    term whose weight is zero is such a zero and costs no evaluation.

    Parameters
    ----------
    data_loss : StateErrorLoss
        Group-weighted state loss of Train-scaled fields.
    data_weight : float
        Explicit supervised contribution weight.
    physics_enabled : bool
        Whether to evaluate domain physics.
    physics_kind : str
        Task-owned domain physics identifier.
    input_fields, output_fields : tuple[str, ...]
        Exact task field declarations used for name-based domain binding.
    boundary : str
        Task-owned boundary formulation identifier.
    derivatives : domain.physics.derivatives.DerivativeOperator
        Explicit numerical derivative backend.
    momentum_weight, continuity_weight, boundary_weight : LinearWarmup
        Deterministic schedules of the three physics terms.
    grid_spacing : tuple[float, float] | None
        The run's checked physical grid spacing in m along rows and columns; ``None`` only without physics.
    interior_crop : int
        Interior crop applied by the domain momentum reduction.

    """

    def __init__(
        self,
        *,
        data_loss: StateErrorLoss,
        data_weight: float,
        physics_enabled: bool,
        physics_kind: str,
        input_fields: tuple[str, ...],
        output_fields: tuple[str, ...],
        boundary: str,
        derivatives: domain.physics.derivatives.DerivativeOperator,
        momentum_weight: LinearWarmup,
        continuity_weight: LinearWarmup,
        boundary_weight: LinearWarmup,
        grid_spacing: tuple[float, float] | None,
        interior_crop: int,
    ) -> None:
        """
        Validate composition inputs, resolve physics, and register the warmup position.

        The position becomes persistent module state, whereas the Train scaling
        remains runtime-only.
        """
        super().__init__()
        if data_weight < 0:
            msg = f"data_weight must be non-negative, got {data_weight}."
            raise ValueError(msg)
        if interior_crop < 0:
            msg = f"interior_crop must be non-negative, got {interior_crop}."
            raise ValueError(msg)
        if boundary != domain.physics.contracts.PRESSURE_BOUNDARY_KIND:
            msg = f"Unknown pressure boundary identifier {boundary!r}. Expected {domain.physics.contracts.PRESSURE_BOUNDARY_KIND!r}."
            raise ValueError(msg)
        self.data_loss = data_loss
        self.data_weight = float(data_weight)
        self.physics_enabled = bool(physics_enabled)
        self.physics_kind = physics_kind
        self.input_fields = tuple(input_fields)
        self.output_fields = tuple(output_fields)
        self.boundary = boundary
        self.derivatives = derivatives
        self.schedules = {"momentum": momentum_weight, "continuity": continuity_weight, "boundary": boundary_weight}
        self.interior_crop = int(interior_crop)
        self.grid_spacing = grid_spacing
        self._physics_evaluator = domain.physics.brinkman.resolve_physics_evaluator(physics_kind)
        self.scaling: PhysicalScaling | None = None
        self.register_buffer("progress", torch.zeros((), dtype=torch.float64), persistent=True)

    @property
    def physics_terms(self) -> tuple[str, ...]:
        """Return the ordered names of the weighted physics components."""
        return tuple(self.schedules)

    @property
    def component_names(self) -> tuple[str, ...]:
        """Return the exact ordered named loss-component interface."""
        terms = self.data_loss.terms
        shares = [field for term in terms if len(term.fields) > 1 for field in term.fields]
        return ("total", "data", *(f"data_{term.id}" for term in terms), *(f"data_{field}" for field in shares), *self.physics_terms)

    def set_scaling(self, scaling: PhysicalScaling) -> None:
        """
        Attach the run's Train scaling: it weighs the velocity vector in the data term and rebuilds the physical views of the physics terms.

        Parameters
        ----------
        scaling : PhysicalScaling
            Admitted Train scaling of the run on the training device.

        """
        self.data_loss.set_scaling(scaling)
        self.scaling = scaling

    def set_progress(self, progress: float) -> None:
        """
        Set the persistent warmup position: the committed fraction of the training budget.

        The scalar buffer is checkpointed with the loss module. Booleans and
        negative or non-finite positions raise ``ValueError``.
        """
        if isinstance(progress, bool) or not isinstance(progress, (int, float)) or not 0 <= progress < float("inf"):
            msg = f"progress must be a finite non-negative number, got {progress!r}."
            raise ValueError(msg)
        self.progress.fill_(progress)

    def _position(self, progress: float | None) -> float:
        """Return the explicit or checkpointed warmup position."""
        return float(self.progress.item()) if progress is None else progress

    def component_weights(self, *, progress: float | None = None) -> dict[str, float]:
        """
        Return explicit weights for every named non-total component.

        ``progress`` overrides the checkpointed warmup position for this query.
        Disabled physics keeps its stable component keys with zero weights.
        """
        position = self._position(progress)
        weights = {"data": self.data_weight}
        for term in self.physics_terms:
            weights[term] = self.schedules[term].value(position) if self.physics_enabled else 0.0
        return weights

    def telemetry_state(self, *, progress: float | None = None) -> dict[str, float]:
        """
        Return applied physics weights and warmup fractions at one warmup position.

        Supervised configurations return no synthetic physics telemetry.
        """
        if not self.physics_enabled:
            return {}
        position = self._position(progress)
        telemetry: dict[str, float] = {}
        for term in self.physics_terms:
            telemetry[f"weight_{term}"] = self.schedules[term].value(position)
            telemetry[f"warmup_{term}_fraction"] = self.schedules[term].fraction(position)
        return telemetry

    def compute_physics_diagnostics(
        self,
        pred: Tensor,
        *,
        x: Tensor,
        reference: Tensor | None = None,
        terms: Collection[str] | None = None,
        spacing_factor: float = 1.0,
    ) -> domain.physics.brinkman.BrinkmanDiagnostics:
        """
        Evaluate domain-owned physics on the physical views of normalized model tensors.

        Parameters
        ----------
        pred : torch.Tensor
            Normalized model outputs.
        x : torch.Tensor
            Normalized model inputs.
        reference : torch.Tensor or None, optional
            Per-case reference (``state_reference`` of the scaling) the batch was encoded with; the steady scaling requires it.
        terms : Collection[str] or None, optional
            Physics terms to evaluate; ``None`` evaluates all of them.
        spacing_factor : float, optional
            Node spacing of the tensors as a multiple of ``grid_spacing``.

        Returns
        -------
        domain.physics.brinkman.BrinkmanDiagnostics
            Reusable full-field and dimensionless scalar diagnostics.

        """
        if self.scaling is None:
            msg = "Physics diagnostics require the run's Train scaling."
            raise RuntimeError(msg)
        inputs_physical = self.scaling.decode_inputs(x, reference=reference)
        outputs_physical = self.scaling.decode_state(pred, reference=reference)
        return self._physics_evaluator(
            inputs_physical,
            outputs_physical,
            input_fields=self.input_fields,
            output_fields=self.output_fields,
            derivatives=self.derivatives,
            boundary=self.boundary,
            interior_crop=self.interior_crop,
            grid_spacing=None if self.grid_spacing is None else (spacing_factor * self.grid_spacing[0], spacing_factor * self.grid_spacing[1]),
            terms=terms,
        )

    def unit_components(
        self,
        pred: Tensor,
        *,
        x: Tensor | None,
        y: Tensor,
        progress: float | None = None,
        reference: Tensor | None = None,
        spacing_factor: float = 1.0,
    ) -> dict[str, Tensor]:
        """
        Compute named weighted loss components for every case of a batch.

        Parameters
        ----------
        pred : torch.Tensor
            Normalized prediction tensor ``[U, C, Y, X]``, one case per unit.
        x : torch.Tensor or None
            Normalized task inputs, required only when physics is enabled.
        y : torch.Tensor
            Normalized supervised target tensor.
        reference : torch.Tensor or None, optional
            Per-case reference of the batch's encoding, used only to decode for the physics terms.
        progress : float or None, optional
            Explicit warmup position as a budget fraction. Defaults to the checkpointed one.
        spacing_factor : float, optional
            Node spacing of the batch, as for :meth:`compute_physics_diagnostics`; only the physics terms use it.

        Returns
        -------
        dict[str, torch.Tensor]
            ``total``, ``data``, the informational data parts (``data_<term id>`` and the field shares of vector terms, each
            weighted by the data weight and not counted again in ``total``), ``momentum``, ``continuity``, and ``boundary``
            contributions ``[U]``. The data term is each case's own value; a
            physics term is the batch mean given to every case, so with equal case
            weights its sum over the cases equals the sum of the per-case values.

        """
        if pred.shape != y.shape:
            msg = f"Prediction and target shapes must match, got {tuple(pred.shape)} and {tuple(y.shape)}."
            raise ValueError(msg)
        weights = self.component_weights(progress=progress)
        data_terms, data_shares = self.data_loss.unit_contributions_with_shares(pred, y)
        components = {"data": weights["data"] * torch.stack(list(data_terms.values())).sum(dim=0)}
        # Informational parts of the data loss: they are not added to the total.
        components |= {f"data_{name}": weights["data"] * value for name, value in data_terms.items()}
        components |= {f"data_{field}": weights["data"] * share for shares in data_shares.values() for field, share in shares.items()}
        units = pred.shape[0]
        values = dict.fromkeys(self.physics_terms, pred.new_zeros(units))
        if self.physics_enabled:
            if x is None:
                msg = "Physics-informed loss requires the normalized input tensor x."
                raise ValueError(msg)
            # As in the drying loss, a term whose weight is zero at this warm-up position is not evaluated.
            active = tuple(term for term in self.physics_terms if weights[term] > 0.0)
            if active:
                diagnostics = self.compute_physics_diagnostics(pred, x=x, reference=reference, terms=active, spacing_factor=spacing_factor)
                values |= {term: getattr(diagnostics, f"{term}_mse").expand(units) for term in active}
        for term in self.physics_terms:
            components[term] = weights[term] * values[term]
        total = components["data"] + components["momentum"] + components["continuity"] + components["boundary"]
        return {"total": total, **components}

    def forward(
        self,
        pred: Tensor,
        y: Tensor | None = None,
        *,
        x: Tensor | None = None,
        progress: float | None = None,
        reference: Tensor | None = None,
    ) -> Tensor:
        """Return the scalar total averaged over the batch; ``y`` is mandatory and physics also needs ``x`` and ``reference``."""
        if y is None:
            msg = "SemanticComposedLoss requires a target tensor y."
            raise ValueError(msg)
        return self.unit_components(pred, x=x, y=y, progress=progress, reference=reference)["total"].mean()
