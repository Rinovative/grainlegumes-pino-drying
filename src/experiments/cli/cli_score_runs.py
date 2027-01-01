"""Parse score arguments, delegate the score of each finished run and print one line per run.

Responsibilities:
  - Take the run directories, the role, the drying Dataset of flow networks, the flow run of drying networks, the model step, the checks
    and the device policy
  - Print the values and the file of every run after all of them were scored, with the solver its table per unit, a failed run with its reason
  - Report any failed run as exit 1

Design principles:
  - A run that fails does not keep the later ones from their scores
  - Parser and dispatch code stays thin and import-light

This module does NOT:
  - Run inference or a solver, define the score or write its files. ``analysis`` owns that service
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import cli_device


def _build_parser() -> argparse.ArgumentParser:
    """Build the score parser."""
    parser = argparse.ArgumentParser(description="Score finished runs by the moisture error at the wet end of the bed.")
    parser.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR", help="Completed run directory of either task.")
    parser.add_argument(
        "--role",
        default="validation",
        choices=("validation", "confirmation", "id_test", "material_ood", "parameter_ood"),
        help="Role whose cases are scored; naming a held-out role (all but validation) evaluates it (default: validation).",
    )
    parser.add_argument("--drying-dataset", default=None, help="Drying Dataset on whose cases flow networks are scored; required for them alone.")
    parser.add_argument(
        "--flow-run",
        type=Path,
        default=None,
        help="Completed flow run directory on whose airflow drying networks are scored (default: COMSOL's airflow).",
    )
    parser.add_argument("--step-h", type=float, default=None, help="Trained step in hours of drying networks (default: the smallest).")
    parser.add_argument("--checkpoint", default="best", choices=("best", "last"), help="Saved state of the network (default: best).")
    parser.add_argument(
        "--reset-every",
        default=None,
        choices=("1h", "4h", "16h", "64h"),
        help="Erase the hidden state of recurrent drying networks at this interval (default: never).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        metavar="K",
        help="Predict on every K-th node of the stored grid, trained on or not, and compare on the full one (default: the run's own grid).",
    )
    parser.add_argument("--flow-stride", type=int, default=None, metavar="K", help="The same for the flow network of --flow-run.")
    parser.add_argument(
        "--with-solver",
        action="store_true",
        help="Score the project's own solver of the network's task beside the network and print both per material or moved quantity; "
        "parameter_ood takes its partners from the same call with --role id_test.",
    )
    cli_device.add_device_argument(parser, default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, score the runs in turn, print one line per run and return ``0``, or ``1`` after any failure."""
    args = _build_parser().parse_args(argv)
    from src import analysis  # noqa: PLC0415

    lines, failed = [], False
    for run_dir in args.run_dirs:
        try:
            path, score = analysis.evaluation.score_runs.score_run(
                run_dir,
                role=args.role,
                drying_dataset=args.drying_dataset,
                flow_run=args.flow_run,
                step_h=args.step_h,
                checkpoint=args.checkpoint,
                reset_every_h=args.reset_every and float(args.reset_every.removesuffix("h")),
                stride=args.stride,
                flow_stride=args.flow_stride,
                with_solver=args.with_solver,
                device_policy=args.device,
            )
            units = analysis.evaluation.ood.score_units(path).T.to_string(header=False) if args.with_solver else ""
        except Exception as error:  # noqa: BLE001 -- the later runs are still scored
            failed = True
            print(f"Score failed for {run_dir}: {type(error).__name__}: {error}", file=sys.stderr)
            lines.append(f"{run_dir}: failed")
            continue
        values = score.record["values"]
        names = ("mean_error", "final_q95")
        mean, final = (f"{values[name]:.3f} ({' to '.join(f'{end:.3f}' for end in values[f'{name}_interval'])})" for name in names)
        lines.append(
            f"{score.record['identity']['run_name']}: mean error {mean} points, final q95 {final}, "
            f"within the limit {values['share_within']:.1%} of {values['cases']}, invalid {values['invalid_cases']}: {path}"
        )
        lines += [units] if units else []
    print("\n".join(lines))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
