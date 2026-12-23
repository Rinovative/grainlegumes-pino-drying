"""Parse rollout-variant arguments, delegate the rollouts of one finished transient run and print their medians.

Responsibilities:
  - Take one run directory, its variants and the device policy
  - Print one line per variant with the medians over the cases, then the path of the written rows
  - Report every refusal and inference failure as exit 1

Design principles:
  - The rollouts cover the recorded validation cases only, so no option names a role
  - Parser and dispatch code stays thin and import-light

This module does NOT:
  - Parse the variant notation, run inference or write the rows. ``analysis`` owns that service
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import cli_device


def _build_parser() -> argparse.ArgumentParser:
    """Build the rollout-variant parser."""
    parser = argparse.ArgumentParser(description="Compare step schedules and memory lengths of one finished transient run on its validation cases.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed transient run directory.")
    parser.add_argument(
        "--variant",
        dest="variants",
        action="append",
        required=True,
        help=(
            "STEP[:UNTIL],...[,end=STEP][,memory=HOURS] in hours, may be repeated: 1 | 4,end=1 (4 h steps, the rest of the case in 1 h "
            "steps) | 1:8,4 (1 h steps until 8 h) | 1,memory=16 (hidden state erased every 16 h). Every step must be a trained one."
        ),
    )
    cli_device.add_device_argument(parser, default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, write the rows, print the medians and return ``0``, or ``1`` after a refusal or a failure."""
    args = _build_parser().parse_args(argv)
    try:
        import pandas as pd  # noqa: PLC0415

        from src import analysis  # noqa: PLC0415

        path, rows = analysis.evaluation.rollout_variants.build_rollout_variants(args.run_dir, args.variants, device_policy=args.device)
    except Exception as error:  # noqa: BLE001
        print(f"Rollout variants failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(pd.DataFrame(rows).groupby("variant", sort=False).median(numeric_only=True).to_string())
    print(f"rollout variants done: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
