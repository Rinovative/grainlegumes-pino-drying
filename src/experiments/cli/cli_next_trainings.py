"""Print which trainings a step between the studies needs next, and write their configs.

Responsibilities:
  - Define the options that name a step and the Datasets of its studies
  - Print the table of the step with the commands that start, continue or score its trainings
  - Report a refusal with its reason

Design principles:
  - A repeated call gives the same answer; what is done is read from storage
  - Parser and dispatch code stays thin and import-light

This module does NOT:
  - Decide what comes next. ``experiments.tuning.steps`` owns the rules
  - Start a job
"""

from __future__ import annotations

import argparse
import sys


def _build_parser() -> argparse.ArgumentParser:
    """Build the parser of the command."""
    parser = argparse.ArgumentParser(description="Name the next trainings of a step and write their configs", allow_abbrev=False)
    parser.add_argument("path", help="Search file of the task, configs/03_learning/<task>/search.yaml")
    parser.add_argument("step", choices=("reference", "drawn", "judgement", "ladder", "swap", "edge", "compare"), help="Step of the plan")
    parser.add_argument("--train-dataset", required=True, help="Dataset the networks train on")
    parser.add_argument("--drying-dataset", help="Steady flow only: drying Dataset on whose validation cases the networks are scored")
    parser.add_argument("--length-share", help="Share of a whole training the short trainings have, such as 1/4; the search file names the default")
    parser.add_argument("--revision", help="Label of the studies, where they were started with one")
    parser.add_argument("--dry-run", action="store_true", help="Write no config")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print the step and return ``0``, or ``1`` after a refusal."""
    options = vars(_build_parser().parse_args(argv))
    try:
        from src.experiments.tuning import experiments_tuning_steps as steps  # noqa: PLC0415

        print(steps.next_trainings(options.pop("path"), options.pop("step"), **options))
    except Exception as error:  # noqa: BLE001
        from src.experiments import experiments_console  # noqa: PLC0415

        print(f"No next training: {type(error).__name__}: {experiments_console.sanitized_exception_message(error)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
