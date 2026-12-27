"""Derive campaign success deficits, success-rate stops and selected membership from candidate evidence.

Responsibilities:
  - Count successful, terminal-failed, active, retryable, and surplus candidates, solved twins without a pair and dropped twin slots
  - Determine the replacement deficit without oversubmitting active work
  - Decide by one rule whether a candidate fills its slot, waits or leaves it open: a parameter-OOD twin fills it only beside a base
    case that succeeded, and a twin slot without a further test point is dropped
  - Bound a batch's success rate from its decided candidates and decide whether the batch is stopped
  - Derive the most failures a batch can have and still reach its count, and the default admission cap they sum to
  - Select exact successful targets in stable design order

Design principles:
  - An operational attempt failure does not create a replacement deficit
  - Only terminal decisions count towards the success rate; undecided candidates never do
  - A candidate's immutable local ID is distinct from its target success slot
  - Selection is independent of job completion order

This module does NOT:
  - Persist cases, create designs, submit jobs, or infer solver success
  - Own the minimum success rate itself, which the campaign records as amendments

Notes:
  Success-rate stop:
    - k is the number of successful and n the number of decided (successful or failed) candidates of one material,
      pooled over all its designs; the campaign lifecycle passes that material's records. A solved twin is a success here, also
      when its base case failed and it fills no slot, because the rate judges the solver.
    - The bound is the one-sided Clopper-Pearson upper bound at SUCCESS_RATE_CONFIDENCE: Beta quantile (k + 1, n - k), 1 for k == n.
    - A batch is stopped while n >= 1 and the bound is below its minimum success rate s.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, Literal

from scipy.stats import beta as beta_distribution

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

SUCCESS_RATE_CONFIDENCE: Final = 0.95
# A plan admits count + f fresh candidates per batch; f beyond a million is no realistic campaign and a misconfigured rate.
MAXIMUM_TOLERATED_FAILURES_BRACKET: Final = 2**20


def _design_order(record: Mapping[str, Any]) -> tuple[int, int, str]:
    """Order the original design points before their replacements, each by candidate position."""
    reservation = record["reservation"]
    return (
        0 if reservation["origin"] == "primary" else 1,
        int(reservation["candidate_position"]),
        str(reservation["case_id"]),
    )


def select_successes(records: Sequence[Mapping[str, Any]], *, target: int) -> tuple[Mapping[str, Any], ...]:
    """Return exact target successes only after all candidate outcomes settle."""
    if isinstance(target, bool) or not isinstance(target, int) or target < 1:
        msg = "Selected-success target must be positive."
        raise ValueError(msg)
    if any(slot_state(record) == "waiting" for record in records):
        msg = "Cannot finalize selection while a reserved candidate, or the base case of a solved twin, is undecided."
        raise RuntimeError(msg)
    successful = sorted((record for record in records if slot_state(record) == "filled"), key=_design_order)
    if missing_successes(records, target=target) > 0:
        msg = f"Only {len(successful)} successful candidates satisfy a target of {target}."
        raise RuntimeError(msg)
    return tuple(successful[:target])


def slot_state(record: Mapping[str, Any]) -> Literal["filled", "waiting", "open"]:
    """Return what a candidate does for its target slot, the one rule that membership and the planning of replacements read.

    A success fills the slot, that of a parameter-OOD twin only beside a successful ``base`` case. The slot is open again once
    the candidate or that base case failed, and waits while either is undecided or the base case is not reserved yet.
    """
    for candidate in (record, record["base"]) if "base" in record else (record,):
        if candidate is None or candidate["decision"] is None:
            return "waiting"
        if candidate["decision"]["outcome"] != "successful":
            return "open"
    return "filled"


def missing_successes(records: Sequence[Mapping[str, Any]], *, target: int) -> int:
    """Count the slots of one batch that a candidate can still fill: its target without its filled and its ``exhausted`` twin slots."""
    return target - sum(slot_state(record) == "filled" for record in records) - sum(bool(record.get("exhausted")) for record in records)


def unfilled_originals[R: Mapping[str, Any]](records: Sequence[R]) -> list[R]:
    """Return one batch's originals by case ID whose slot is open and a further design point can fill."""
    held = {record["reservation"]["target_slot"] for record in records if slot_state(record) != "open"}
    originals = [record for record in records if record["reservation"]["origin"] == "primary" and not record.get("exhausted")]
    return sorted((row for row in originals if row["reservation"]["target_slot"] not in held), key=lambda row: row["reservation"]["case_id"])


def replacement_deficit(records: Sequence[Mapping[str, Any]], *, target: int) -> int:
    """Count unfilled success slots after accounting for all that wait for a decision."""
    if isinstance(target, bool) or not isinstance(target, int) or target < 1:
        msg = "Selected-success target must be positive."
        raise ValueError(msg)
    primary = [record for record in records if record["reservation"]["origin"] == "primary"]
    if len(primary) < target:
        return 0
    waiting = sum(slot_state(record) == "waiting" for record in records)
    return max(0, missing_successes(records, target=target) - waiting)


def decided_counts(records: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """Return ``(k, n)``: the successful and the decided (successful or failed) candidates of one batch."""
    outcomes = [record["decision"]["outcome"] for record in records if record["decision"] is not None]
    return outcomes.count("successful"), len(outcomes)


def success_rate_upper_bound(successful: int, decided: int) -> float:
    """Return the one-sided Clopper-Pearson upper bound of a success rate from ``successful`` of ``decided`` candidates."""
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (successful, decided)) or not 0 <= successful <= decided:
        msg = "Success-rate counts must be integers with 0 <= successful <= decided."
        raise ValueError(msg)
    if successful == decided:
        return 1.0
    return float(beta_distribution.ppf(SUCCESS_RATE_CONFIDENCE, successful + 1, decided - successful))


def success_rate_stopped(successful: int, decided: int, *, minimum_success_rate: float) -> bool:
    """Return whether a batch with ``successful`` of ``decided`` candidates falls below its minimum success rate."""
    return decided >= 1 and success_rate_upper_bound(successful, decided) < minimum_success_rate


def maximum_tolerated_failures(count: int, minimum_success_rate: float) -> int:
    """Return the most failures f with which a batch of ``count`` originals can still complete.

    The batch completes when its last success is admitted at ``count - 1`` successes and f failures, so f is the largest
    failure count whose bound over those ``count - 1 + f`` decided candidates stays at or above ``minimum_success_rate``.
    The bound falls monotonically in f, so a doubling search brackets f and a bisection finds it; a rate whose f reaches
    ``MAXIMUM_TOLERATED_FAILURES_BRACKET`` raises ``ValueError``.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or not 0.0 < minimum_success_rate <= 1.0:
        msg = "A batch count must be a positive integer and its minimum success rate lie in (0, 1]."
        raise ValueError(msg)

    def admits(failures: int) -> bool:
        return success_rate_upper_bound(count - 1, count - 1 + failures) >= minimum_success_rate

    low, high = 0, 1
    while admits(high):
        if high >= MAXIMUM_TOLERATED_FAILURES_BRACKET:
            msg = (
                f"Minimum success rate {minimum_success_rate} is too small for a bounded admission cap: "
                f"a batch of {count} originals would tolerate at least {high} failures."
            )
            raise ValueError(msg)
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if admits(middle) else (low, middle)
    return low


def default_admission_cap(batches: Iterable[tuple[int, float]]) -> int:
    """Return the fresh candidates a plan admits by default: each ``(count, rate)`` batch's count plus the failures it tolerates."""
    return sum(count + maximum_tolerated_failures(count, rate) for count, rate in batches)


def candidate_summary(records: Sequence[Mapping[str, Any]], *, target: int) -> dict[str, Any]:
    """Report candidate fates, selection and the replacement deficit.

    ``successful`` counts what the solver solved, so it holds the ``unpaired`` twins, whose base case failed, although they
    fill no slot; ``exhausted`` counts the twin slots that no test point is left for.
    """
    selected: tuple[Mapping[str, Any], ...]
    try:
        selected = select_successes(records, target=target)
    except RuntimeError:
        selected = ()
    counts = {
        "primary": 0,
        "replacement": 0,
        "successful": 0,
        "unpaired": 0,
        "terminal_failed": 0,
        "active": 0,
        "retryable": 0,
        "pending_validation": 0,
        "active_or_retryable": 0,
        "selected": len(selected),
        "surplus": 0,
        "replacement_deficit": replacement_deficit(records, target=target),
        "missing": max(0, missing_successes(records, target=target)),
        "exhausted": sum(bool(record.get("exhausted")) for record in records),
    }
    for record in records:
        reservation = record["reservation"]
        decision = record["decision"]
        counts[reservation["origin"]] += 1
        if decision is None:
            counts["active_or_retryable"] += 1
            attempts = record.get("attempts", ())
            latest = attempts[-1] if attempts else None
            if latest is not None and latest.get("retryable") is True:
                counts["retryable"] += 1
            elif latest is not None and latest.get("stage") == "validation":
                counts["pending_validation"] += 1
            else:
                counts["active"] += 1
        elif decision["outcome"] == "successful":
            counts["successful"] += 1
            counts["unpaired"] += slot_state(record) == "open"
        else:
            counts["terminal_failed"] += 1
    counts["surplus"] = max(0, counts["successful"] - counts["unpaired"] - target)
    return counts
