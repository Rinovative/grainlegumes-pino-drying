"""Run or describe one study of the hyperparameter search from the command line.

Responsibilities:
  - Define the options that name a study, for this command and its preflight
  - Print a study without starting it
  - Delegate the study to experiments.tuning.study and keep the Optuna library logger at WARNING

Design principles:
  - The search file of the task is the config; the options only choose among its studies and set the resources
  - The study lines come from the console reporter, not from the library logger

This module does NOT:
  - Create, continue or judge studies. ``experiments.tuning.study`` owns them
  - Admit option values that depend on the search file
"""

from __future__ import annotations

import argparse
import json
import sys

from . import cli_device


def add_study_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the search file and the options that name one of its studies; their names are the arguments of ``load_study``."""
    parser.add_argument("path", help="Search file of the task, configs/03_learning/<task>/search.yaml")
    parser.add_argument("--architecture", dest="family", required=True, help="Architecture of the study: fno, uno, and for drying rno or urno")
    parser.add_argument("--physics", action="store_true", help="Search with physics loss")
    parser.add_argument("--part", type=int, choices=(1, 2), default=1, help="Part of the search; 2 starts from the finished part 1")
    parser.add_argument("--length-share", help="Share of a whole training each trial gets, such as 1/8; the search file names the default")
    parser.add_argument("--train-dataset", help="Dataset the trials train on")
    parser.add_argument("--drying-dataset", help="Flow studies only: drying Dataset on whose validation cases the networks are scored")
    parser.add_argument("--revision", help="Label of a deliberately separate study beside an otherwise identical one")


def _build_parser() -> argparse.ArgumentParser:
    """Build the parser of the study command."""
    parser = argparse.ArgumentParser(description="Run the trials a study of the hyperparameter search still lacks", allow_abbrev=False)
    add_study_arguments(parser)
    parser.add_argument("--dry-run", action="store_true", help="Print the study without creating anything")
    parser.add_argument("--n-trials", type=int, help="Run at most this many trials, by default all that are left")
    cli_device.add_device_argument(parser, default=None, help_prefix="Override run.device for all trials")
    return parser


def main(argv: list[str] | None = None) -> int:
    """
    Describe or run a study and return its process result.

    Parameters
    ----------
    argv : list[str] | None, optional
        Explicit argument vector. ``None`` uses the process arguments.

    Returns
    -------
    int
        ``0`` for a description or an invocation that ended by itself, ``1`` for a failure, and ``130`` for an interruption.

    """
    parser = _build_parser()
    options = vars(parser.parse_args(argv))
    dry_run, n_trials, device = (options.pop(name) for name in ("dry_run", "n_trials", "device"))
    if n_trials is not None and n_trials < 1:
        parser.error("--n-trials must be a positive integer.")
    try:
        import optuna  # noqa: PLC0415

        from src.experiments.tuning import experiments_tuning_study as studies  # noqa: PLC0415

        # Our own study lines replace the library's INFO lines; its warnings and errors stay.
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = studies.load_study(**options)
        if dry_run:
            print(json.dumps(studies.describe_study(study), indent=2))
        else:
            studies.run_study(study, n_trials=n_trials, device=device)
    except KeyboardInterrupt:
        print("Study interrupted.", file=sys.stderr)
        return 130
    except Exception as error:  # noqa: BLE001
        from src.experiments import experiments_console  # noqa: PLC0415

        print(f"Study failed: {type(error).__name__}: {experiments_console.sanitized_exception_message(error)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
