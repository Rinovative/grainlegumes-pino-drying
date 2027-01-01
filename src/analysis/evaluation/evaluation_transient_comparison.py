"""Compare drying runs on shared cases and hold the paired airflow-to-drying evidence.

Responsibilities:
  - Require runs of one comparison to evaluate identical role membership
  - Calculate paired airflow-degradation metrics, retain truthful unavailable C evidence and hold the classical solver's beside them

Design principles:
  - A complete-pipeline error is only read beside the drying-only error of the same cases
  - An absent condition C carries its exact reason

This module does NOT:
  - Load checkpoints, run models, or calculate downstream error metrics
  - Treat absent compatible Airflow evidence as zero degradation
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real


@dataclass(frozen=True, slots=True)
class SharedRoleMembership:
    """Store exact transient dataset membership evidence for one selected role."""

    dataset_name: str
    source_dataset_ids: tuple[str, ...]
    membership_digests: tuple[str, ...]
    case_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AirflowDegradationMetrics:
    """
    Store B/A, C/A, and C/B downstream errors without causal overclaiming, and those of the classical solver, condition D, beside them.

    B/A is None only where a B rollout is not finite, C pairs no case and D still has its own evidence. ``classical`` holds per solver
    setting its ``error`` D/A, None without a compared case, and how many cases it is compared on (``case_count``), solved where C pairs no
    rollouts (``outside_case_count``) and failed on (``failed_case_count``); it does not depend on C, and ``classical_unavailable_reason``
    names why there is none. ``drying_time_errors`` holds for B/A and each D/A the mean absolute error of the time to target in h over the
    compared cases in which both reach it, with their number.
    """

    metric_id: str
    drying_surrogate_error: float | None
    complete_pipeline_error: float | None
    airflow_substitution_discrepancy: float | None
    signed_airflow_degradation: float | None
    airflow_degradation_ratio: float | None
    upstream_airflow_error: float | None
    c_available: bool
    c_unavailable_reason: str | None
    classical: dict[str, dict[str, float | None]] = field(default_factory=dict)
    classical_unavailable_reason: str | None = None
    drying_time_errors: dict[str, tuple[float, int]] = field(default_factory=dict)


def _nonnegative(value: float, *, label: str) -> float:
    """Validate one finite non-negative error."""
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = f"{label} must be a real number."
        raise TypeError(msg)
    result = float(value)
    if result < 0.0 or not math.isfinite(result):
        msg = f"{label} must be finite and non-negative."
        raise ValueError(msg)
    return result


def validate_shared_role_membership(
    *,
    role: str,
    memberships: tuple[SharedRoleMembership, ...],
) -> SharedRoleMembership:
    """Require every comparison run of either task to evaluate identical role membership."""
    if any(membership != memberships[0] for membership in memberships):
        msg = f"Comparison runs disagree on exact {role!r} dataset membership; select runs evaluated on the same cases."
        raise ValueError(msg)
    return memberships[0]


def build_airflow_degradation_metrics(
    *,
    metric_id: str,
    drying_surrogate_error: float | None,
    complete_pipeline_error: float | None,
    airflow_substitution_discrepancy: float | None,
    upstream_airflow_error: float | None,
    epsilon: float = 1.0e-12,
    unavailable_reason: str | None = None,
) -> AirflowDegradationMetrics:
    """Calculate paired downstream degradation or retain exact unavailable-C evidence."""
    if not metric_id:
        msg = "Pipeline degradation requires one explicit metric identifier."
        raise ValueError(msg)
    baseline = None if drying_surrogate_error is None else _nonnegative(drying_surrogate_error, label="drying surrogate error")
    if not isinstance(epsilon, Real) or isinstance(epsilon, bool) or not 0.0 < float(epsilon) < float("inf"):
        msg = "Pipeline degradation epsilon must be finite and positive."
        raise ValueError(msg)
    upstream = None if upstream_airflow_error is None else _nonnegative(upstream_airflow_error, label="upstream airflow error")
    if complete_pipeline_error is None or airflow_substitution_discrepancy is None:
        if complete_pipeline_error is not None or airflow_substitution_discrepancy is not None or not unavailable_reason:
            msg = "Unavailable C requires both C/A and C/B to be absent with one exact reason."
            raise ValueError(msg)
        return AirflowDegradationMetrics(
            metric_id,
            baseline,
            None,
            None,
            None,
            None,
            upstream,
            False,
            unavailable_reason,
        )
    if unavailable_reason is not None or baseline is None:
        msg = "Available C metrics need B/A and must not carry an unavailable reason."
        raise ValueError(msg)
    complete = _nonnegative(complete_pipeline_error, label="complete pipeline error")
    discrepancy = _nonnegative(airflow_substitution_discrepancy, label="airflow substitution discrepancy")
    return AirflowDegradationMetrics(
        metric_id,
        baseline,
        complete,
        discrepancy,
        complete - baseline,
        complete / max(baseline, float(epsilon)),
        upstream,
        True,
        None,
    )
