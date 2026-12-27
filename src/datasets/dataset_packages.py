"""Expose the canonical Dataset package builder identity and supported package CLI.

Responsibilities:
  - Preserve the persisted package-builder callable identity
  - Delegate package build and inspection operations
  - Parse the supported run (Dataset plan) and inspect commands
  - Submit a Dataset plan run from the live checkout as its own driver job, and run it as the driver inside the source tree
  - Count the pairs of a parameter-OOD twin and its base case that a Dataset holds per material, unit and tail, and say what its
    Source's evidence shows of the missing ones
  - Summarize a finished driver run in words and report an expected failure as one plain line instead of a traceback

Design principles:
  - The facade remains thin while its qualified public identity stays stable
  - Package construction and runtime validation each have one responsible owner
  - Inspection prints what the manifest records in words, or the complete report as JSON
  - The driver summary reads the validated Dataset manifest, so it states the published evidence rather than the producer's counters

This module does NOT:
  - Implement package publication or Dataset loading
  - Duplicate manifest, identity, or runtime validation logic
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

_LOGIN_INTERPRETER = "../runtime/venvs/native/bin/python"  # project layout: the command runs from the repo/ checkout
_SCHEMA_EXPORTS = frozenset({"DATASET_PACKAGE_SCHEMA_KIND"})
# What a Dataset shows of one twin slot of its Source, ranked: the slot takes the highest state among its candidates.
_PAIR_STATES = ("not decided", "not in this Dataset", "no test point left", "valid")


def __getattr__(name: str) -> object:
    """Resolve one manifest schema constant without introducing a facade cycle."""
    if name not in _SCHEMA_EXPORTS:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    from .packages import dataset_packages_manifest as package_manifest  # noqa: PLC0415

    value = getattr(package_manifest, name)
    globals()[name] = value
    return value


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    DATASET_PACKAGE_SCHEMA_KIND: str


def build_dataset_selection(
    request: Mapping[str, Any],
    *,
    storage_root: Path | str | None = None,
) -> dict[str, Any]:
    """Publish one exact ordered Dataset selection from admitted source cases."""
    from .packages import dataset_packages_builder as builder  # noqa: PLC0415

    return builder.build_dataset_selection(request, storage_root=storage_root)


def inspect_dataset_package(
    task: str,
    dataset_id: str,
    *,
    storage_root: Path | str | None = None,
) -> dict[str, Any]:
    """Report the Sources, plans, code snapshot and environment one Dataset came from."""
    from .packages import dataset_packages_reproduction as reproduction  # noqa: PLC0415

    return reproduction.inspect_dataset_reproduction(task, dataset_id, storage_root=storage_root)


def _source_outcome_lines(outcomes: list[Mapping[str, Any]]) -> list[str]:
    """Show the original-candidate failure rate, replacement use and achieved success rate of every contributing Source."""
    result: list[str] = []
    for outcome in outcomes:
        result.append(f"Source outcomes of {outcome['source_name']} (full candidate table in --json):")
        for material, counts in outcome["materials"].items():
            policy = [item for item in outcome["replacement_policy"] if item["material_family"] == material]
            achieved = ", ".join(
                f"{item['successful']}/{item['decided']} decided successful against minimum {item['minimum_success_rate']:g}"
                f"{' (stopped)' if item['stopped'] else ''}"
                for item in policy
            )
            original, failed = counts["original_candidates"], counts["original_failed"]
            rate = f"{failed / original:.1%}" if original else "n/a"
            result.append(
                f"  {material}: original candidates failed {failed}/{original} ({rate}); "
                f"replacements used {counts['replacement_candidates']} (failed {counts['replacement_failed']}); "
                f"successful {counts['successful']}; {achieved}"
            )
    return result


def _twin_pair_lines(outcomes: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]], *, missing_only: bool = False) -> list[str]:
    """Count the pairs a Dataset holds, a twin with its base case, of the twin slots of its Sources per material, unit and tail.

    ``cases`` are the Dataset's own cases with their ``source`` identity and ``design`` evidence. What is known of a missing
    pair comes from the candidates of the Source: no test point is left only for a slot recorded as exhausted.
    """
    designs = {(case["source"]["source_name"], case["source"]["material_family"], case["source"]["case_id"]): case["design"] for case in cases}
    groups: dict[tuple[str, str, str], dict[tuple[str, int], int]] = {}
    for outcome in outcomes:
        for item in (candidate for candidate in outcome["candidates"] if "ood_unit" in candidate):
            owner, slot = (outcome["source_name"], item["material_family"]), (outcome["source_name"], item["target_slot"])
            base = designs.get((*owner, item["case_id"]), {}).get("twin", {}).get("base_case_id")
            state = 3 if (*owner, base) in designs else 2 if item["exhausted"] else 1 if item["selected"] else 0
            slots = groups.setdefault((item["material_family"], item["ood_unit"], item["ood_tail"]), {})
            slots[slot] = max(slots.get(slot, 0), state)
    lines = []
    for (material, unit, tail), slots in groups.items():
        counts = Counter(_PAIR_STATES[state] for state in slots.values())
        missing = ", ".join(f"{counts[state]} {state}" for state in reversed(_PAIR_STATES[:-1]) if counts[state])
        if missing or not missing_only:
            lines.append(f"  {material} {unit} ({tail}): {counts['valid']} of {len(slots)}" + (f", missing: {missing}" if missing else ""))
    return ["Valid twin pairs per material, unit and tail:", *lines] if lines else []


def _payload_counts(record: Mapping[str, Any]) -> str:
    """Name the payload counts the manifest of the record's Dataset view states, in its declared order."""
    from .packages import dataset_packages_manifest as package_manifest  # noqa: PLC0415

    labels = {"sample_count": "samples", "transition_count": "transitions", "case_count": "cases", "regular_state_count": "stored regular states"}
    return "; ".join(f"{record[key]} {labels[key]}" for key in package_manifest.MANIFEST_COUNT_KEYS[record["dataset_view"]])


def format_dataset_inspection(report: Mapping[str, Any]) -> str:
    """Present in words what one Dataset came from: its contents, plan, Sources, producing code and environment."""
    from .contracts import dataset_contracts_partition as partition_contract  # noqa: PLC0415

    selection, fixed, invocation = report["selection"], report["case_partition"], report["plan_invocation"]
    targets = selection.get("target_counts", {})
    counts = [f"{material} ({', '.join(f'{kind} {count}' for kind, count in kinds.items())})" for material, kinds in targets.items()]
    cases = report["source_case_identities"]
    lines = [
        f"Dataset: {report['dataset_id']} ({report['dataset_view']})",
        f"Contents: {report['source_case_count']} Source cases; {_payload_counts(report)}",
        f"Selection: {'; '.join([selection['kind'], *counts])}",
        f"Grid shape: {report['grid']['shape']}",
    ]
    if fixed is None:
        lines.append("Fixed roles: none; this selection does not come from a Dataset plan")
    else:
        lines += [
            "Fixed roles (from the design kinds): " + ", ".join(f"{role}={len(fixed[role])}" for role in partition_contract.CASE_ROLES),
            f"Material roles: {', '.join(f'{material}={role}' for material, role in fixed['material_roles'].items())}",
        ]
    lines += [*_source_outcome_lines(report["source_outcomes"]), *_twin_pair_lines(report["source_outcomes"], cases)]
    if invocation:
        # The recorded vector is the driver's; the plan runs from the login node, which freezes the source and submits a new driver.
        command = shlex.join([_LOGIN_INTERPRETER, *invocation[1:]])
        lines.append(f"Re-run Dataset plan (login node, from repo/; it submits its own driver job): {command}")
    lines += ["", "Source cases, in Dataset order:"]
    lines += [
        f"  {number}. {case['package_case_id']} | {case['source']['source_name']} | {case['design']['design_kind']} "
        f"position {case['design']['candidate_position']}, seed {case['design']['candidate_seed']}"
        for number, case in enumerate(cases, 1)
    ]
    snapshot, environment = report["producer_evidence"]["source_snapshot"], report["producer_evidence"]["environment"]
    lines += [
        "",
        *(f"Source plan of {name}: {plan['state']}, {plan['path']}" for name, plan in report["source_plans"].items()),
        f"Code snapshot: {report['code_snapshot']['state']}, {report['code_snapshot']['path']} (base commit {snapshot['git_commit']})",
        f"Environment: Python {environment['python']}, {environment['platform']}, "
        + ", ".join(f"{name} {version}" for name, version in environment["packages"].items()),
        f"Conversion code digest: {report['builder_identity']['implementation_sha256']}",
        "The plans and the snapshot manifest were hashed; the payload and the Source HDF5 files were not. --json prints the complete report.",
    ]
    return "\n".join(lines)


def format_run_summary(result: Mapping[str, Any], *, seconds: float) -> str:
    """Present the outcome of one Dataset plan run in the driver: the published Dataset, its split, the failures and the time taken."""
    from src import common  # noqa: PLC0415

    from .contracts import dataset_contracts_partition as partition_contract  # noqa: PLC0415
    from .packages import dataset_packages_manifest as manifests  # noqa: PLC0415

    duration = common.console.format_duration(seconds)
    if result["status"] != "OK":
        return "\n".join(
            (
                f"DATASET {result['status']}: Source {result['source_run']} is not complete, no Dataset published",
                f"Next: {result['next']}",
                f"Duration: {duration}",
            )
        )
    published = result["dataset"]
    storage = Path(published["dependency_storage_root"])
    manifest = manifests.load_package_manifest_evidence(published["dataset_view"], published["dataset_id"], storage_root=storage)
    fixed = manifest["case_partition"]
    split = (
        "unavailable"
        if fixed is None
        else "  ".join(f"{role} {len(fixed[role])}" for role in partition_contract.CASE_ROLES)
        + f"  ({', '.join(f'{material}={role}' for material, role in fixed['material_roles'].items())})"
    )
    candidates = [candidate for outcome in manifest["source_outcomes"] for candidate in outcome["candidates"]]
    # Every replacement names its slot's failed primary; as on the live board, a failed case's successor is the first later
    # replacement of the same slot, so a slot whose first replacement failed too reads as a chain.
    slots: dict[tuple[str, str], list[str]] = {}
    for item in candidates:
        if item["origin"] == "replacement":
            slots.setdefault((item["material_family"], item["parent_failed_case_id"]), []).append(item["case_id"])

    def successor(item: Mapping[str, Any]) -> str | None:
        slot = slots.get((item["material_family"], item["parent_failed_case_id"] or item["case_id"]), [])
        return min((case_id for case_id in slot if case_id > item["case_id"]), default=None)

    failures = [
        f"  {item['material_family']} {item['case_id']}: {item['failure_stage']} failure ({item['reason_code']}), "
        + (f"replaced by {replacement}" if (replacement := successor(item)) else "no replacement")
        for item in candidates
        if item["outcome"] == "failed"
    ]
    lines = [
        f"DATASET COMPLETE: {published['dataset_id']} ({published['dataset_view']})",
        f"Published: {Path(published['manifest_path']).parent.relative_to(storage)}",
        f"Contents: {published['source_case_count']} Source cases; {_payload_counts(published)}",
        f"Split: {split}",
        "Failures:" + ("" if failures else " none"),
        *failures,
        *_twin_pair_lines(manifest["source_outcomes"], manifest["source_case_identities"], missing_only=True),
        f"Duration: {duration}",
    ]
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    """Build the Dataset package build and inspection CLI."""
    parser = argparse.ArgumentParser(description="Build or inspect immutable dataset packages")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run/reuse one normal Dataset plan through Generation, fixed split and PT")
    run.add_argument("plan", type=Path)
    run.add_argument("--dry-run", action="store_true", help="read-only effective plan; no Source admission or scientific writes")
    run.add_argument(
        "--revision",
        metavar="LABEL",
        help="label appended as __rev-LABEL to the Dataset name for a deliberately separate Dataset; the Source is reused",
    )
    run.add_argument(
        "--new-source",
        action="store_true",
        help="with --revision: also simulate the Source afresh as <default Source name>__rev-LABEL instead of reusing the default Source",
    )
    run.add_argument("--duration-hours", type=float)
    run.add_argument(
        "--continue-with-current-code",
        action="store_true",
        help="continue an existing campaign with the current code instead of its bound source tree",
    )
    for flag in ("node-jobs", "max-admission-cases", "cores-per-case", "case-timeout-seconds"):
        run.add_argument(f"--{flag}", type=int)
    run.add_argument("--driver-partition", default="standard", help="Slurm partition of the submitted driver job: standard or long")
    run.add_argument("--driver-time", default="06:00:00", help="time limit of the submitted driver job as [D-]HH:MM:SS")
    run.add_argument("--no-retry", action="store_true", default=None)

    inspect = commands.add_parser("inspect", help="inspect one immutable package")
    inspect.add_argument("task", help="Dataset task directory below 02_datasets (steady_flow or transient_drying)")
    inspect.add_argument("dataset_id")
    inspect.add_argument("--storage-root", type=Path)
    inspect.add_argument("--json", action="store_true", help="print the complete report as JSON")
    return parser


def _run_plan(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> int:
    """Preview, submit, or run one Dataset plan; an expected failure ends as one plain report instead of a traceback."""
    from src.generation import controller as controller_service  # noqa: PLC0415

    from . import dataset_plan  # noqa: PLC0415

    if arguments.new_source and arguments.revision is None:
        parser.error("--new-source requires --revision LABEL: the revision names the new Source")
    try:
        plan = dataset_plan.load_dataset_plan(
            arguments.plan,
            revision=arguments.revision,
            new_source=arguments.new_source,
            duration_hours=arguments.duration_hours,
        )
    except ValueError as error:
        print(f"FAILED: Dataset plan: {error}", file=sys.stderr)
        return 1
    execution = {
        key: getattr(arguments, key)
        for key in ("node_jobs", "max_admission_cases", "cores_per_case", "case_timeout_seconds", "no_retry")
        if getattr(arguments, key) is not None
    }
    try:
        if arguments.dry_run:
            # First stdout line: the Source run identity and the Slurm footprint of a run; the effective plan follows.
            footprint = dataset_plan.preview_scheduler_footprint(
                plan, execution_overrides=execution, driver_time=arguments.driver_time, driver_partition=arguments.driver_partition
            )
            print(json.dumps(footprint, sort_keys=True))
            result = dataset_plan.preview_dataset_plan(plan, execution_overrides=execution)
        else:
            invocation = [sys.executable, "-m", "src.datasets.dataset_packages", *sys.argv[1:]]
            from src import common  # noqa: PLC0415

            if common.paths.source_tree_id() is None:
                # Started in the live checkout on the login node: freeze the source and submit the driver to run from the campaign's tree.
                result = dataset_plan.submit_dataset_plan(
                    arguments.plan,
                    plan,
                    invocation=invocation,
                    driver_partition=arguments.driver_partition,
                    driver_time=arguments.driver_time,
                    execution_overrides=execution,
                    continue_with_current_code=arguments.continue_with_current_code,
                )
            else:
                started = time.monotonic()
                result = dataset_plan.run_dataset_plan(
                    arguments.plan,
                    plan,
                    invocation=invocation,
                    execution_overrides=execution,
                )
                print(format_run_summary(result, seconds=time.monotonic() - started))
                return 0
    except controller_service.GenerationControllerError as error:
        print(error.report(), file=sys.stderr)
        return 1
    print(json.dumps(result, default=str, sort_keys=True, indent=2))
    return 0


def main() -> int:
    """Execute one Dataset plan run or inspection command."""
    parser = _build_parser()
    arguments = parser.parse_args()
    if arguments.command == "run":
        return _run_plan(parser, arguments)
    report = inspect_dataset_package(arguments.task, arguments.dataset_id, storage_root=arguments.storage_root)
    print(json.dumps(report, sort_keys=True, indent=2) if arguments.json else format_dataset_inspection(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
