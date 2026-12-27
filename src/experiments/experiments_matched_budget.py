"""Publish immutable B budget receipts for matched A0/B/A1 comparisons.

Responsibilities:
  - Bind ended B work, counted in the supervised transitions of its budget over its model steps, to the exact parent
    identity, A0 handoff and model steps
  - Record B's actual supervised transitions, budget total, progress, eligible points and end status (completed, diverged,
    no eligible checkpoint), the comparison's one source of B's end, so A1 always gets them
  - Record B's validation schedule from its history, which A1 replays
  - Report B's optimisation seconds, which budget nothing, and bind the one GPU model of the B/A1 pair
  - Read a receipt by its digest and the parent, A0 handoff and B it must name

Design principles:
  - B writes its receipt once, right before its finished status, so every finished B has one
  - A canonical JSON digest binds the complete receipt payload; a reader checks it instead of the fields

This module does NOT:
  - Measure training time or execute B or A1 optimization
  - Decide when B ended or select a checkpoint; the run lifecycle does
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src import common
from src.learning.transient import learning_transient_handoff as transient_handoff

from . import experiments_run_identity as run_identity

if TYPE_CHECKING:
    from src.learning.training import learning_training_budget as stage_budget

RECEIPT_NAME = "b_train_budget_receipt.json"
_SCHEMA_KIND = "matched_a1_b_train_budget"
_PROTOCOL_MATCHED = "matched_a1_b"
_BUDGET_UNIT = "supervised_transitions"


def pair_device(sessions: object) -> dict[str, str | None]:
    """
    Return the one GPU model every attempt of a B ran on, which its A1 must use too.

    A B/A1 pair trains on one GPU model, so its reported time ratio compares like with
    like; run admission refuses a B attempt on another model, and a B whose runtime
    sessions name several is refused here.
    """
    if not isinstance(sessions, list) or not sessions or not all(isinstance(session, Mapping) for session in sessions):
        msg = "B records no runtime session of its attempts, so their GPU model is unknown."
        raise ValueError(msg)
    devices = {json.dumps(transient_handoff.device_evidence(session), sort_keys=True) for session in sessions}
    if len(devices) != 1:
        msg = f"B trained on several devices {sorted(devices)}; a B/A1 pair trains on one GPU model."
        raise ValueError(msg)
    return json.loads(devices.pop())


def build_b_receipt(
    *,
    parent_identity_sha256: str,
    a0_handoff_sha256: str,
    b_config: Mapping[str, Any],
    b_summary: Mapping[str, Any],
    budget: stage_budget.StageBudget,
    validations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """
    Bind terminal B optimization work and B's end status to its exact common A0 branch point.

    ``b_summary`` is the terminal summary B is about to publish, ``budget`` its terminal
    budget and ``validations`` the validation records of its history. The receipt records
    B's actual committed supervised transitions also when B diverged or has no eligible
    checkpoint, so A1 always trains exactly these transitions. Example: B diverges at 30 % of
    its budget; the receipt holds those transitions and A1 trains them; a B that diverged in its
    first group holds 0, and its A1 runs no update. B's optimisation seconds are only reported.
    """
    protocol = b_config["training"].get("matched_a1_b")
    if protocol is None or protocol["role"] != "b" or budget.unit != _BUDGET_UNIT:
        msg = "A B budget receipt requires matched B training under the matched_a1_b protocol, budgeted in supervised transitions."
        raise ValueError(msg)
    outcome = b_summary["training_outcome"]
    payload = {
        "schema_kind": _SCHEMA_KIND,
        "protocol": _PROTOCOL_MATCHED,
        "budget_unit": _BUDGET_UNIT,
        "supervised_transitions": budget.supervised_transitions,
        "train_seconds": budget.train_seconds,
        "device": pair_device(b_summary["runtime_sessions"]),
        "parent_identity_sha256": parent_identity_sha256,
        "a0_handoff_sha256": a0_handoff_sha256,
        "a0_run_name": b_config["training"]["teacher_handoff"]["source_run_name"],
        "b_run_name": b_config["run"]["name"],
        "dataset_identity": run_identity.dataset_identity_evidence(b_config),
        "model_inputs": b_config["model_inputs"],
        "temporal_conditioning": b_config["temporal"]["temporal_conditioning"],
        "spatial_stride": b_config["data"]["spatial_stride"],
        # B's model steps: its supervised transitions count pairs of every one of them.
        "time_steps_h": b_config["data"]["time_steps_h"],
        "model": b_config["model"],
        "objective": b_config["evaluation"]["objective"],
        "initialization": protocol["initialization"],
        # B's end as the comparison reads it, also when B has no artifact of its own.
        "b_status": outcome["status"],
        "b_budget_total": budget.total,
        "b_budget_progress": outcome["budget_progress"],
        "b_eligible_points": outcome["eligible_points"],
        # B's checkpoint candidates: A1 validates once per entry, at its first group end at or after the count.
        "b_validations": [[int(record["validation/point"]), int(record["budget/supervised_transitions"])] for record in validations],
        "optimizer_steps": b_summary["terminal_controller"]["post_handoff_optimizer_steps"],
        "terminal_epoch": b_summary["terminal_epoch"],
        "best_epoch": b_summary["best_epoch"],
        "best_checkpoint_sha256": b_summary.get("best_checkpoint_sha256"),
        "last_checkpoint_sha256": b_summary["last_checkpoint_sha256"],
    }
    return {**payload, "receipt_sha256": common.serialization.canonical_json_sha256(payload)}


def validate_b_receipt(value: object) -> dict[str, Any]:
    """Admit a receipt by its schema and by the digest that binds its complete payload."""
    if not isinstance(value, dict) or value.get("schema_kind") != _SCHEMA_KIND:
        msg = "B train budget receipt schema is unsupported."
        raise ValueError(msg)
    payload = {key: item for key, item in value.items() if key != "receipt_sha256"}
    if value.get("receipt_sha256") != common.serialization.canonical_json_sha256(payload):
        msg = "B train budget receipt digest mismatch."
        raise ValueError(msg)
    return dict(value)


def publish_b_receipt(run_dir: Path | str, receipt: Mapping[str, Any]) -> Path:
    """Publish a receipt atomically in its B's leaf before B's finished status, or as a starting A1's own copy."""
    return common.serialization.atomic_write_json(Path(run_dir) / RECEIPT_NAME, receipt)


def load_b_receipt(
    path: Path | str,
    *,
    parent_identity_sha256: str,
    a0_handoff_sha256: str,
    b_run_name: str,
) -> dict[str, Any]:
    """Read a receipt that names exactly the given parent, A0 branch point and B."""
    source = Path(path)
    if not source.is_file():
        msg = f"B budget receipt is absent: {source}"
        raise FileNotFoundError(msg)
    receipt = validate_b_receipt(json.loads(source.read_text(encoding="utf-8")))
    if (
        receipt["parent_identity_sha256"] != parent_identity_sha256
        or receipt["a0_handoff_sha256"] != a0_handoff_sha256
        or receipt["b_run_name"] != b_run_name
    ):
        msg = "B budget receipt does not match the selected A0/B parent identity."
        raise ValueError(msg)
    return receipt
