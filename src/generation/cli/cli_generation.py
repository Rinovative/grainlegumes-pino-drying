"""Expose the profile-qualified generation services through one thin command line.

Responsibilities:
  - Parse explicit configuration, case, campaign, and publication commands
  - Dispatch reusable generation services without duplicating their domain logic
  - Emit machine-readable command results to their callers and one plain line per case and node-worker outcome to the node log
  - Print one summary line for a campaign resume; its manifest stays in the campaign's execution record
  - Link a campaign node job's own logs into its campaign when the node worker starts
  - Propagate terminal failures

Design principles:
  - Scientific, execution, and storage choices remain explicit command inputs
  - Validation and lifecycle authority stay in the responsible source services

This module does NOT:
  - Define scientific values, sampling behavior, COMSOL mappings, or data schemas
  - Implement simulation, scheduling, persistence, or cleanup domain logic
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import shlex
import signal
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src import common
from src.generation import generation_campaign as campaign_runtime
from src.generation import generation_run as run_service
from src.generation.cases import generation_cases_config as config_service
from src.generation.cases import generation_cases_input as input_service
from src.generation.contracts import generation_contracts_vocabulary as vocabulary
from src.generation.publication import generation_publication_campaign_evidence as campaign_evidence
from src.generation.runtime import generation_runtime_batch as runtime_service
from src.generation.runtime import generation_runtime_cluster as cluster_service
from src.generation.runtime import generation_runtime_host as host_service
from src.generation.runtime import generation_runtime_node as node_service

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_PROCESS_STARTED = time.monotonic()  # one command is one process, so this is the start of a case step


def _case_label(args: argparse.Namespace) -> str:
    """Return ``<material> <case id>`` of the campaign case a command runs, from its ``<profile>__<material>__<regime>[__...]`` batch name."""
    parts = args.batch_name.split("__")
    material = parts[1] if len(parts) > 2 else args.batch_name  # noqa: PLR2004 -- the material is the second of at least three name parts
    return f"{material} case_{args.case_index:04d}"


def _case_end_line(args: argparse.Namespace, status: str, reason: str | None = None) -> str:
    """Return the one searchable line that ends a case step in the node log: end time, duration and, for a failure, its reason."""
    duration = common.console.format_duration(time.monotonic() - _PROCESS_STARTED)
    line = f"CASE END {_case_label(args)} {status} at {common.console.format_timestamp()} after {duration}"
    return line if reason is None else f"{line}: {reason}"


def _resume_summary(manifest: Mapping[str, Any], *, reclassified: Sequence[Mapping[str, Any]], storage_root: Path | None) -> dict[str, Any]:
    """Return the one-line outcome of a campaign resume; the full manifest stays in the campaign's execution record.

    The controller reads the identity and the state from this line. Each dispatch record that this resume's feed
    ``reclassified`` as not started, collected inside its feeder lock, shows up with its reason instead of the whole
    record list.
    """
    run_directory = campaign_evidence.campaign_run_directory(manifest["campaign_run_id"], storage_root=storage_root)
    return {
        "at": common.console.format_timestamp(),
        "campaign_run_id": manifest["campaign_run_id"],
        "state": manifest["state"],
        "submissions": dict(collections.Counter(record["status"] for record in manifest["submissions"])),
        "reclassified": [f"{record['case']['case_id']}: {record['error']}" for record in reclassified],
        "record": str(common.paths.resolve_generation_run_manifest_path(common.paths.resolve_generation_execution_directory(run_directory))),
    }


def _add_storage_arguments(parser: argparse.ArgumentParser, *, include_work: bool = False) -> None:
    """Add shared storage and optional work-root boundaries."""
    parser.add_argument("--storage-root", type=Path)
    if include_work:
        parser.add_argument("--work-root", type=Path)


_WORKFLOW_PROGRESS_FIELDS = (
    "operation",
    "campaign_run_id",
    "dataset_id",
    "files_validated",
    "files_total",
    "bytes_validated",
    "bytes_total",
    "packages_completed",
    "packages_total",
    "batches_completed",
    "batches_total",
    "cases_completed",
    "cases_total",
    "generated_cases",
    "reused_cases",
    "cases_packed",
    "source_bytes_read",
    "shards_completed",
    "shards_total",
    "bytes_written",
    "training_payloads_completed",
    "training_payloads_total",
    "work_units_admitted",
    "work_units_total",
    "scheduler_submissions",
    "jobs_running",
    "jobs_pending",
    "jobs_terminal",
    "heartbeat",
    "source_host_dependency",
    "eta",
)


def _print_workflow_progress(event: Mapping[str, Any]) -> None:
    """Emit one bounded human-readable workflow progress line to stderr."""
    fields = []
    for name in _WORKFLOW_PROGRESS_FIELDS:
        value = event.get(name)
        if isinstance(value, bool):
            rendered = str(value).lower()
        elif isinstance(value, int | float | str):
            rendered = str(value)
        else:
            continue
        if any(character in rendered for character in "\r\n\t"):
            continue
        fields.append(f"{name}={shlex.quote(rendered)}")
    print(
        "progress " + " ".join(fields),
        file=sys.stderr,
        flush=True,
    )


def _add_batch_selection(parser: argparse.ArgumentParser) -> None:
    """Add the optional selection of one predeclared campaign batch."""
    parser.add_argument("--only-batch")


def _add_scientific_overrides(parser: argparse.ArgumentParser) -> None:
    """Expose the material-subset and physical-duration overrides and the Source revision."""
    parser.add_argument("--materials", nargs="+")
    parser.add_argument("--duration-hours", type=float)
    parser.add_argument("--revision")


def _add_execution_overrides(parser: argparse.ArgumentParser) -> None:
    """Expose explicit ordinary concurrency, CPU and failure-budget controls."""
    parser.add_argument("--node-jobs", type=int)
    parser.add_argument("--max-admission-cases", type=int)
    parser.add_argument("--cores-per-case", type=int)
    parser.add_argument("--case-timeout-seconds", type=float)
    parser.add_argument("--no-retry", action="store_true")


def _execution_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Return requested resource values separately from scientific overrides."""
    result = {
        key: getattr(args, key)
        for key in ("node_jobs", "max_admission_cases", "cores_per_case", "case_timeout_seconds")
        if getattr(args, key, None) is not None
    }
    if getattr(args, "no_retry", False):
        result["no_retry"] = True
    return result


def _scientific_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Return explicitly supplied scientific values without inventing defaults."""
    return {key: getattr(args, key) for key in ("materials", "duration_hours", "revision") if getattr(args, key, None) is not None}


def _add_campaign_execution_arguments(parser: argparse.ArgumentParser) -> None:
    """Add exact campaign selection and source-identity arguments."""
    parser.add_argument("config", type=Path)
    parser.add_argument("--authored-value-json", type=json.loads)
    _add_batch_selection(parser)
    parser.add_argument("--git-commit", required=True)
    _add_scientific_overrides(parser)
    _add_execution_overrides(parser)
    _add_storage_arguments(parser)


def _build_parser() -> argparse.ArgumentParser:
    """Build the complete generation command parser."""
    parser = argparse.ArgumentParser(description="Generate and run isolated profile-qualified COMSOL cases")
    subparsers = parser.add_subparsers(dest="command", required=True)

    resolve_run = subparsers.add_parser(
        "resolve-generation-run",
        help="resolve one campaign into the immutable run plan",
    )
    resolve_run.add_argument("config", type=Path)
    resolve_run.add_argument("--authored-value-json", type=json.loads)
    resolve_run.add_argument("--git-commit", required=True)
    _add_scientific_overrides(resolve_run)
    _add_execution_overrides(resolve_run)

    validate = subparsers.add_parser("validate-config", help="validate one generation configuration")
    validate.add_argument("config", type=Path)
    validate.add_argument("--authored-value-json", type=json.loads)
    _add_batch_selection(validate)
    _add_scientific_overrides(validate)
    _add_execution_overrides(validate)

    input_cases = subparsers.add_parser(
        "generate-input-cases",
        help="generate canonical batch-oriented input-only cases",
    )
    input_cases.add_argument("config", type=Path)
    input_cases.add_argument("--only-batch")
    input_cases.add_argument("--only-regime", choices=vocabulary.DESIGN_KINDS)
    input_cases.add_argument("--case-count", type=int)
    input_cases.add_argument("--case-start", type=int)
    input_cases.add_argument("--dry-run", action="store_true")
    input_cases.add_argument("--git-commit", required=True)
    input_cases.add_argument("--storage-root", type=Path, required=True)

    campaign_case = subparsers.add_parser(
        "run-campaign-case",
        help="run one exact campaign case in its persisted Slurm job",
    )
    campaign_case.add_argument("campaign_run_id")
    campaign_case.add_argument("batch_name")
    campaign_case.add_argument("case_index", type=int)
    _add_storage_arguments(campaign_case, include_work=True)

    prepare_campaign_inputs = subparsers.add_parser(
        "prepare-campaign-inputs",
        help="prepare or reuse exact canonical inputs before submission",
    )
    _add_campaign_execution_arguments(prepare_campaign_inputs)

    submit_campaign = subparsers.add_parser(
        "submit-campaign",
        help="submit and persist one exact-commit campaign run",
    )
    _add_campaign_execution_arguments(submit_campaign)
    submit_campaign.add_argument(
        "--inputs-prepared",
        action="store_true",
        help="admit immutable inputs prepared by the immediately preceding workflow stage",
    )

    campaign_status = subparsers.add_parser("campaign-status", help="reconstruct persistent campaign and scheduler status")
    campaign_status.add_argument("campaign_run_id")
    _add_storage_arguments(campaign_status)

    cancel = subparsers.add_parser(
        "cancel-campaign",
        help="cancel every persisted Slurm attempt",
    )
    cancel.add_argument("campaign_run_id")
    cancel.add_argument("--force", action="store_true")
    _add_storage_arguments(cancel)

    declare_failure = subparsers.add_parser(
        "declare-candidate-failure",
        help="explicitly terminalize one exhausted scientific candidate after scheduler reconciliation",
    )
    declare_failure.add_argument("campaign_run_id")
    declare_failure.add_argument("material")
    declare_failure.add_argument("case_id")
    declare_failure.add_argument("--reason-code", required=True)
    declare_failure.add_argument("--detail", required=True)
    _add_storage_arguments(declare_failure)

    amend_replacements = subparsers.add_parser(
        "amend-replacement-pool",
        help="explicitly lower one material's minimum success rate for all its original batches, with its reason",
    )
    amend_replacements.add_argument("campaign_run_id")
    amend_replacements.add_argument("--material", required=True)
    amend_replacements.add_argument("--minimum-success-rate", type=float, required=True, help="new rate s, 0 < s <= 1, below the current one")
    amend_replacements.add_argument("--reason", required=True)
    _add_storage_arguments(amend_replacements)

    resume = subparsers.add_parser(
        "resume-campaign",
        help="advance one case through the campaign resume matrix",
    )
    resume.add_argument("campaign_run_id")
    _add_storage_arguments(resume)

    interruption = subparsers.add_parser(
        "record-worker-interruption",
        help="persist best-effort Slurm worker interruption evidence",
    )
    interruption.add_argument("campaign_run_id")
    interruption.add_argument("--signal", required=True)
    interruption.add_argument("--exit-code", type=int, required=True)
    _add_storage_arguments(interruption)

    node_worker = subparsers.add_parser(
        "run-node-worker",
        help="run the generic ticket worker inside one Slurm node job",
    )
    node_worker.add_argument("node_directory", type=Path)
    node_worker.add_argument("--cores", type=int, required=True)

    return parser


def _summary(config: config_service.GenerationConfig) -> dict[str, Any]:
    """Return one concise configuration preflight summary."""
    return {
        "simulation_profile": config.profile.id,
        "material_family": config.material_family,
        "domain_profile": config.scientific_values["domain_profile"],
        "sampling_regime": config.sampling_regime,
        "batch_name": config.batch_name,
        "batch_id": config.batch_id,
        "batch_storage_name": config.batch_storage_name,
        "batch_identity": config.batch_identity,
        "case_count": config.scientific_values["case_count"],
        "seed_base": config.seed_base,
        "template_path": str(config.template_path),
        "template_sha256": config.template_sha256,
    }


def _campaign_case_counts(campaign: config_service.CampaignConfig) -> dict[str, Any]:
    """Return batch, regime, and material counts from resolved batches."""
    by_batch: dict[str, int] = {}
    by_sampling_regime: dict[str, dict[str, int]] = {}
    by_material: dict[str, dict[str, int]] = {}
    for batch in campaign.batches:
        count = int(batch.scientific_values["case_count"])
        by_batch[batch.batch_name] = count
        by_sampling_regime.setdefault(batch.sampling_regime, {})[batch.material_family] = count
        material_counts = by_material.setdefault(batch.material_family, {})
        material_counts[batch.sampling_regime] = count
        material_counts["total"] = int(material_counts.get("total", 0)) + count
    return {
        "by_batch": by_batch,
        "by_sampling_regime": by_sampling_regime,
        "by_material": by_material,
        "derived_total": campaign.total_case_count,
    }


def _campaign_seed_plan(campaign: config_service.CampaignConfig) -> dict[str, Any]:
    """Return every authored and derived campaign-level sampling seed."""
    return {
        "campaign_seed": campaign.root_seed,
        "batches": {batch.batch_name: {"design_seed": batch.seed_base} for batch in campaign.batches},
        "case_seed_derivation": "design_seed_and_design_index",
    }


def _parameter_ood_summary(campaign: config_service.CampaignConfig) -> dict[str, Any]:
    """Return resolved eligible units and deterministic case allocations."""
    first_policy = campaign.batches[0].scientific_values["parameter_ood"]
    policy_keys = (
        "groups",
        "units_per_case",
        "allocation_strategy",
        "eligibility_source",
    )
    batches: dict[str, Any] = {}
    for batch in campaign.batches:
        if batch.sampling_regime != "parameter_ood":
            continue
        resolved = batch.scientific_values["parameter_ood"]
        batches[batch.batch_name] = {
            "material_family": batch.material_family,
            "case_count": len(batch.case_indices),
            "eligible_units": resolved["eligible_units"],
            "allocation_counts": resolved["allocation_counts"],
            "case_allocation": resolved["case_allocation"],
        }
    return {
        "policy": {name: first_policy[name] for name in policy_keys},
        "batches": batches,
    }


def _campaign_summary(campaign: config_service.CampaignConfig) -> dict[str, Any]:
    """Return the complete resolved campaign inspection view."""
    case_counts = _campaign_case_counts(campaign)
    material_inventory = list(campaign.material_inventory)
    return {
        "campaign_name": campaign.campaign_name,
        "source_name": campaign.source_name,
        "campaign_id": campaign.campaign_id,
        "campaign_digest": campaign.campaign_digest,
        "campaign_purpose": campaign.campaign_purpose,
        "simulation_profile": campaign.profile.id,
        "source_path": str(campaign.source_path),
        "material_inventory": material_inventory,
        "domain_profile": campaign.domain_profile,
        "original_design_sizes": copy.deepcopy(campaign.designs),
        "case_counts": case_counts,
        "total_case_count": campaign.total_case_count,
        "counts": case_counts["by_batch"],
        "seed_plan": _campaign_seed_plan(campaign),
        "seeds": {batch.batch_name: batch.seed_base for batch in campaign.batches},
        "design_recipe": campaign.batches[0].scientific_values["sampling"]["recipe"],
        "parameter_ood": _parameter_ood_summary(campaign),
        "selected_batches": [_summary(batch) for batch in campaign.batches],
        "profile": {
            "id": campaign.profile.id,
            "available_learning_views": list(campaign.profile.available_learning_views),
            "airflow_source": campaign.profile.airflow_source,
            "template_path": str(campaign.template_path),
            "template_sha256": campaign.template_sha256,
        },
        "execution_resources": {
            "site": campaign.execution_values["site"],
            "runtime": campaign.execution_values["runtime"],
            "submission": campaign.execution_values["submission"],
            "cluster": campaign.execution_values["cluster"],
            "retention_policy": campaign.execution_values["retention_policy"],
        },
    }


def _dispatch(args: argparse.Namespace) -> int:  # noqa: PLR0911 -- thin CLI command dispatch
    """Dispatch one parsed command to its authoritative service."""
    if args.command == "resolve-generation-run":
        run_plan = run_service.resolve_generation_run(
            args.config,
            authored_value=args.authored_value_json,
            source_commit=args.git_commit,
            scientific_overrides=_scientific_overrides(args),
            execution_overrides=_execution_overrides(args),
        )
        print(json.dumps(run_plan.to_payload(), sort_keys=True))
        return 0
    if args.command == "validate-config" and args.only_batch is None:
        campaign = config_service.load_campaign_config(
            args.config,
            authored_value=args.authored_value_json,
            scientific_overrides=_scientific_overrides(args),
            execution_overrides=_execution_overrides(args),
        )
        print(json.dumps(_campaign_summary(campaign), sort_keys=True))
        return 0
    if args.command == "campaign-status":
        print(json.dumps(campaign_runtime.campaign_status(args.campaign_run_id, storage_root=args.storage_root), sort_keys=True))
        return 0
    if args.command == "cancel-campaign":
        receipt = campaign_runtime.cancel_campaign(
            args.campaign_run_id,
            storage_root=args.storage_root,
            force=args.force,
        )
        print(json.dumps(receipt, sort_keys=True))
        return 0
    if args.command == "declare-candidate-failure":
        path = campaign_runtime.declare_candidate_failure(
            args.campaign_run_id,
            args.material,
            args.case_id,
            reason_code=args.reason_code,
            detail=args.detail,
            storage_root=args.storage_root,
        )
        print(path)
        return 0
    if args.command == "amend-replacement-pool":
        amendment = campaign_runtime.amend_minimum_success_rate(
            args.campaign_run_id,
            args.material,
            minimum_success_rate=args.minimum_success_rate,
            reason=args.reason,
            storage_root=args.storage_root,
        )
        print(json.dumps(amendment, sort_keys=True))
        return 0
    if args.command == "resume-campaign":
        reclassified: list[Mapping[str, Any]] = []
        manifest = campaign_runtime.resume_campaign(
            args.campaign_run_id,
            storage_root=args.storage_root,
            reclassified=reclassified,
        )
        print(json.dumps(_resume_summary(manifest, reclassified=reclassified, storage_root=args.storage_root), sort_keys=True))
        return 0
    if args.command == "record-worker-interruption":
        path = campaign_runtime.record_worker_interruption(
            args.campaign_run_id,
            storage_root=args.storage_root,
            signal_name=args.signal,
            exit_code=args.exit_code,
        )
        print(path)
        return 0
    if args.command == "run-node-worker":
        _link_node_job_logs(args)
        node_result = node_service.run_node_worker(args.node_directory, cores=args.cores)
        print(f"Node worker ended: {node_result.detail} ({node_result.reason}); steps started {node_result.started}, finished {node_result.finished}")
        return node_result.exit_code
    if args.command == "run-campaign-case":
        outcome = campaign_runtime.run_campaign_case_job(
            args.campaign_run_id,
            args.batch_name,
            args.case_index,
            storage_root=args.storage_root,
            work_root=args.work_root,
        )
        print(_case_end_line(args, outcome.status))
        return 0
    if args.command in {"prepare-campaign-inputs", "submit-campaign"}:
        campaign = config_service.load_campaign_config(
            args.config,
            authored_value=args.authored_value_json,
            scientific_overrides=_scientific_overrides(args),
            execution_overrides=_execution_overrides(args),
        )
        campaign = campaign.select_batches(None if args.only_batch is None else (args.only_batch,))
        if args.command == "prepare-campaign-inputs":
            readiness = input_service.prepare_campaign_inputs(
                campaign,
                git_commit=args.git_commit,
                storage_root=args.storage_root,
                progress=_print_workflow_progress,
            )
            print(f"canonical-inputs\t{readiness['generated_case_count']}\t{readiness['reused_case_count']}")
            return 0
        manifest = campaign_runtime.submit_campaign(
            campaign,
            git_commit=args.git_commit,
            storage_root=args.storage_root,
            progress=_print_workflow_progress,
            inputs_prepared=args.inputs_prepared,
            max_admission_cases=args.max_admission_cases,
        )
        print(json.dumps(manifest, sort_keys=True))
        return 0
    if args.command == "generate-input-cases":
        action = "dry_run" if args.dry_run else "execute"
        response = input_service.run_campaign_input_generation(
            input_service.CampaignInputGenerationRequest(
                campaign_config=args.config,
                storage_root=args.storage_root,
                action=action,
                only_batch=args.only_batch,
                only_regime=args.only_regime,
                case_start=args.case_start,
                case_count=args.case_count,
                git_commit=args.git_commit,
            )
        )
        print(json.dumps(response, sort_keys=True))
        return 0
    if args.command == "validate-config":
        config = config_service.load_generation_config(args.config, only_batch=args.only_batch)
        print(json.dumps(_summary(config), sort_keys=True))
        return 0
    message = f"Unsupported generation command: {args.command!r}."
    raise ValueError(message)


def _cli_error_payload(
    args: argparse.Namespace,
    error: Exception,
) -> dict[str, Any]:
    """Return one concise contextual error record for the CLI boundary."""
    context: dict[str, Any] = {}
    for name in (
        "campaign_run_id",
        "steady_campaign_run_id",
        "transient_campaign_run_id",
        "batch_name",
        "case_id",
        "case_index",
        "config",
        "storage_root",
    ):
        value = getattr(args, name, None)
        if value is not None:
            context[name] = str(value)
    for name in (
        "failure_stage",
        "work_directory",
        "cwd",
        "missing_or_invalid_artifacts",
    ):
        value = getattr(error, name, None)
        if value is not None:
            context[name] = [str(item) for item in value] if isinstance(value, (list, tuple)) else str(value)
    return {
        "status": "error",
        "command": args.command,
        "stage": str(getattr(error, "failure_stage", args.command)),
        "error_type": type(error).__name__,
        "message": str(error),
        "context": context,
    }


def _link_node_job_logs(args: argparse.Namespace) -> None:
    """Hard-link this node job's own logs into its campaign, when the node directory belongs to one."""
    try:
        campaign_directory = campaign_evidence.node_job_campaign_directory(args.node_directory)
        if campaign_directory is not None:
            templates = cluster_service.node_job_log_templates(common.paths.get_runtime_root().resolve())
            host_service.link_job_logs(campaign_directory, host_service.job_log_files(templates))
    except Exception as error:  # noqa: BLE001 -- a log link never fails a job
        print(f"Warning: could not link the node job logs: {error}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    """Run one generation command and translate failures to process status two."""
    args = _build_parser().parse_args(argv)
    previous_term: Any = None
    if args.command == "run-campaign-case":
        previous_term = signal.getsignal(signal.SIGTERM)
        signal.signal(
            signal.SIGTERM,
            lambda _signum, _frame: runtime_service.request_runtime_cancellation(),
        )
    try:
        return _dispatch(args)
    except Exception as error:  # noqa: BLE001 -- CLI boundary reports actionable domain errors
        classified = False
        if args.command == "run-campaign-case":
            # Nothing parses this step's output. The reason is stated in words, and a stop the runtime classified itself
            # (stall, timeout, solver error) is fully stated by that line and gets no JSON error event.
            reason = str(error).splitlines()[0] if str(error) else type(error).__name__
            print(f"{_case_label(args)} stopped: {reason}", file=sys.stderr)
            print(_case_end_line(args, "interrupted" if isinstance(error, runtime_service.CaseInterruptedError) else "failed", reason))
            classified = getattr(error, "runtime_reason", None) is not None
        if not classified:
            print(
                json.dumps(
                    _cli_error_payload(args, error),
                    ensure_ascii=True,
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
        return 2
    finally:
        if args.command == "run-node-worker":
            _link_node_job_logs(args)  # last, after this process's own failure report: the .err is empty at the start link
        if previous_term is not None:
            signal.signal(signal.SIGTERM, previous_term)


if __name__ == "__main__":
    raise SystemExit(main())
