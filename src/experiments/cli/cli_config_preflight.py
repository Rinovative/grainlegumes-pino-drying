"""Expose host-safe configuration workflow preflight on the command line.

Responsibilities:
  - Parse the requested train or Optuna workflow, its configuration path and the options that workflow knows
  - Delegate semantic validation and emit a tab-delimited configuration summary ending in the bound source tree or ``-``
  - Return exit status 2 for validation failures or unsafe summary fields

Design principles:
  - Configuration services are imported only after argument parsing
  - Options are never abbreviated: an option such as ``--rev`` is refused, never read as a longer one
  - Output fields reject tabs and newlines before machine-readable publication

This module does NOT:
  - Resolve scientific configuration independently of the preflight service
  - Allocate runs, submit jobs, or start training or optimization
"""

from __future__ import annotations

import argparse
import sys

from . import cli_optuna

_NO_SOURCE_TREE = "-"


def _build_parser() -> argparse.ArgumentParser:
    """Build the config-family preflight parser."""
    parser = argparse.ArgumentParser(
        description="Classify and strictly validate a train or Optuna config without runtime allocation",
        allow_abbrev=False,
    )
    workflows = parser.add_subparsers(dest="requested_workflow", required=True, metavar="{train,optuna}")
    train = workflows.add_parser("train", allow_abbrev=False)
    train.add_argument("path")
    train.add_argument("--length", type=int, help="Explicit training length of the run")
    train.add_argument("--train-dataset")
    train.add_argument("--revision", help="Label of a deliberately separate output location")
    train.add_argument("--seed", type=int, help="Replicate seed replacing run.seed")
    train.add_argument("--resume", help="Exact run directory for explicit training resume")
    cli_optuna.add_study_arguments(workflows.add_parser("optuna", allow_abbrev=False))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Validate one requested workflow and emit a tab-delimited host summary."""
    options = vars(_build_parser().parse_args(argv))
    try:
        from src.experiments.config import experiments_config_preflight as preflight  # noqa: PLC0415

        result = preflight.validate_workflow(**options)
    except Exception as error:  # noqa: BLE001
        print(str(error), file=sys.stderr)
        return 2
    values = (result.family, result.task, result.canonical_path, result.run_label, result.bound_source_tree or _NO_SOURCE_TREE)
    if any("\t" in value or "\n" in value for value in values):
        print("Configuration preflight fields contain unsupported control characters.", file=sys.stderr)
        return 2
    print("\t".join(values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
