"""Parse training CLI arguments and delegate to the reusable run service.

Responsibilities:
  - Parse config, resume, device, length, dataset, seed, and revision arguments
  - Report the training result and that training publishes no evaluation artifacts
  - Report a refusal by the run lifecycle with its reason alone and any other failure with its sanitized traceback
  - Return a non-zero process result for training failures

Design principles:
  - Parser and dispatch code stays thin and import-light
  - Options are never abbreviated: an option such as ``--rev`` is refused, never read as a longer one
  - Runtime overrides are forwarded without semantic reinterpretation
  - Training never evaluates a held-out role; ID test and OOD come only from the separate artifact command
  - Material lifecycle failures remain visible to shell and scheduler callers

This module does NOT:
  - Allocate, seed, persist, resume, or train runs. ``experiments.run`` owns lifecycle
  - Build or validate artifacts. ``cli_build_artifacts`` is the explicit held-out evaluation
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import cli_device


def _build_parser() -> argparse.ArgumentParser:
    """Build the training argument parser."""
    parser = argparse.ArgumentParser(description="Train a neural operator model from config", allow_abbrev=False)
    parser.add_argument(
        "config_path",
        nargs="?",
        type=str,
        help="Experiment YAML. Rerunning it continues an interrupted or failed run automatically; omit it with --resume",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Continue one saved run exactly from its own saved config and last_checkpoint.pt (no CONFIG)",
    )
    cli_device.add_device_argument(parser, default=None, help_prefix="Override run.device")
    parser.add_argument(
        "--length",
        type=int,
        help=(
            "Set training.length in cases (steady) or supervised transitions (drying, both parts together);"
            " it names the run, so another length is another run"
        ),
    )
    parser.add_argument(
        "--train-dataset",
        help="Override the exact training Dataset ID",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Replicate seed replacing run.seed; the run lands in its own seed-N leaf and derives its seed plan from N",
    )
    parser.add_argument(
        "--revision",
        help="Label of a deliberately separate output location for otherwise identical science (stored as run.revision)",
    )
    return parser


def _print_training_failure(error: Exception) -> None:
    """Report a refusal by the run lifecycle with its reason alone and any other failure with its sanitized traceback."""
    from src.experiments import experiments_console  # noqa: PLC0415
    from src.experiments import experiments_run as run_service  # noqa: PLC0415
    from src.experiments import experiments_run_registry as run_registry  # noqa: PLC0415

    if isinstance(error, (run_service.RunLifecycleError, run_registry.IdenticalExperimentError)):
        print(f"Run admission rejected: {experiments_console.sanitized_exception_message(error)}", file=sys.stderr)
        return
    print("Training failed. Sanitized traceback follows.", file=sys.stderr, flush=True)
    experiments_console.print_sanitized_traceback(error)


def main(argv: list[str] | None = None) -> int:
    """
    Start a run, or continue an unfinished one, and return its process result.

    Parameters
    ----------
    argv : list[str] | None, optional
        Explicit argument vector. ``None`` uses the process arguments.

    Returns
    -------
    int
        ``0`` after completed training, ``2`` without a result, ``1`` for a
        caught training failure, and ``130`` when interrupted.

    Notes
    -----
    The reusable run service owns allocation, persistence, device resolution,
    training, and resume. Training publishes no evaluation artifact: ID test and
    OOD are evaluated only by the separate ``cli_build_artifacts`` call once
    configurations and analysis rules are frozen. Parser usage errors raise
    ``SystemExit`` directly.

    """
    started = time.monotonic()
    args = _build_parser().parse_args(argv)
    if args.config_path is not None and args.resume is not None:
        _build_parser().error("--resume continues a saved run from its own config; rerun CONFIG without --resume to continue it")
    if args.config_path is None:
        if args.resume is None:
            _build_parser().error("config_path is required unless --resume identifies a saved run")
        args.config_path = str(Path(args.resume).expanduser() / "config.yaml")
    try:
        from src.experiments import experiments_run  # noqa: PLC0415

        if args.seed is not None and args.seed < 0:
            msg = "--seed must be a non-negative integer."
            raise ValueError(msg)  # noqa: TRY301 -- thin CLI boundary translates argument-contract failures to process status

        outcome = experiments_run.run_experiment(
            args.config_path,
            resume=args.resume,
            device=args.device,
            length=args.length,
            train_dataset=args.train_dataset,
            seed=args.seed,
            revision=args.revision,
        )
    except KeyboardInterrupt:
        print("Training interrupted.", file=sys.stderr)
        return 130
    except Exception as error:  # noqa: BLE001
        _print_training_failure(error)
        return 1

    from src.experiments import experiments_console as console  # noqa: PLC0415

    result = outcome["result"]
    run_dir = outcome["run_dir"]
    outcome_record = result.get("training_outcome") or {}
    if result.get("best_epoch") is None:
        best = f" | unsuccessful: no eligible checkpoint ({outcome_record.get('eligible_points', 0)} eligible validation points)"
    else:
        best = f" | best epoch {result['best_epoch']} | best metric {result['best_metric']:.3e}"
    if result["status"] == "diverged":
        best += f" | diverged at {100.0 * float(outcome_record['budget_progress']):.1f} % of the budget"
    print(f"Training status: {result['status']}{best} | run {console.display_path(run_dir)}")
    # Training never evaluates a held-out role; the release of ID test and OOD is the explicit artifact command.
    durations = console.duration_summary(time.monotonic() - started, result.get("phase_seconds", {}))
    print(f"Post-training artifacts: none, ID-test and OOD are evaluated only by cli_build_artifacts | {durations}")
    return 2 if result.get("best_epoch") is None else 0


if __name__ == "__main__":
    raise SystemExit(main())
