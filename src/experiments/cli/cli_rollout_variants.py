"""Parse rollout-variant arguments, delegate the rollouts of one finished transient run and print their medians.

Responsibilities:
  - Take one run directory, its variants and the device policy
  - Print every value with the median of each variant and the number of its cases, then the case counts, those without a drying time by
    name, then the share of invalid states over all cases, then the path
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
    purpose = "Compare step schedules and memory lengths of one finished transient run on its validation cases."
    parser = argparse.ArgumentParser(description=purpose, allow_abbrev=False)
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
    """Parse the arguments, write the rows, print medians, counts and shares and return ``0``, or ``1`` after a refusal or a failure."""
    args = _build_parser().parse_args(argv)
    try:
        import pandas as pd  # noqa: PLC0415

        from src import analysis  # noqa: PLC0415

        path, rows = analysis.evaluation.rollout_variants.build_rollout_variants(args.run_dir, args.variants, device_policy=args.device)
    except Exception as error:  # noqa: BLE001
        print(f"Rollout variants failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    table = pd.DataFrame(rows).set_index("variant")
    values = table.drop(columns=["case_id", "drying_status"]).astype(float)  # a value that no case has keeps its line
    groups = values.groupby(level=0, sort=False)
    print(pd.concat({text: pd.DataFrame({"median": group.median(), "count": group.count()}) for text, group in groups}, axis=1).to_string())
    counts = pd.DataFrame(
        {
            "cases": 1,
            "prediction_not_reached": table["drying_status"] == "not_reached",
            "prediction_nonfinite": table["drying_status"] == "nonfinite",
            "reference_not_reached": values["reference_drying_time_h"].isna(),
        }
    )
    print("\nCases of each variant and those whose prediction or reference has no drying time:")
    print(counts.groupby(level=0, sort=False).sum().T.to_string())
    states = values[["invalid_state_count", "expected_state_count"]].groupby(level=0, sort=False).sum()
    shares = (states["invalid_state_count"] / states["expected_state_count"]).to_frame("invalid_state_share")
    print("\nShare of invalid states of each variant over all its cases:")
    print(shares.T.to_string())
    print(f"rollout variants done: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
