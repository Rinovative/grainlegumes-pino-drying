"""Parse drying-forecast arguments, delegate the forecast of one Dataset plan and print its tables.

Responsibilities:
  - Take one Dataset plan, the number of solver processes and an optional COMSOL folder to compare with
  - Print the counts per material and design kind, then the listed cases and drying-time differences of a comparison, then the folder
  - Report every refusal and failure of the command as exit 1; a single failed case is a row of the forecast

Design principles:
  - The number of processes is explicit, because the command runs in a CPU allocation
  - Parser and dispatch code stays thin and import-light

This module does NOT:
  - Plan cases, solve them or read results. ``analysis`` owns that service
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    """Build the drying-forecast parser."""
    parser = argparse.ArgumentParser(description="Forecast with the project's own solvers which planned drying cases finish within the horizon.")
    parser.add_argument("plan", type=Path, help="Transient Dataset plan YAML.")
    parser.add_argument("--workers", type=int, required=True, help="Solver processes of one core each; at most the cores of the allocation.")
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Folder of a built Dataset or of a Source of this plan; an existing forecast of the plan is then read, not solved again.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run the forecast, print its tables and return ``0``, or ``1`` after a refusal or a failure."""
    args = _build_parser().parse_args(argv)
    try:
        import pandas as pd  # noqa: PLC0415

        from src import analysis  # noqa: PLC0415

        result = analysis.generation_inputs.forecast.forecast_plan(args.plan, workers=args.workers, compare=args.compare)
    except Exception as error:  # noqa: BLE001
        print(f"Drying forecast failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(pd.DataFrame(result["counts"]).to_string(index=False))
    if result["listed"] is not None:
        print(f"\nCases without a comparison or in disagreement: {len(result['listed'])}")
        if result["listed"]:
            print(pd.DataFrame(result["listed"]).to_string(index=False))
        print("\nAbsolute drying-time differences over the cases both finish:")
        print(pd.DataFrame(result["times"]).to_string(index=False) if result["times"] else "none")
    print(f"drying forecast done: {result['directory']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
