"""Parse whole-chain timing arguments, delegate one measurement or the comparison of several and print the written file.

Responsibilities:
  - Take the drying run, one method with its options and its resource, or the measurements to compare
  - Report every refusal and failure as exit 1

Design principles:
  - A networks measurement names its airflow, so COMSOL's is never taken unasked
  - Parser and dispatch code stays thin and import-light; the service alone judges roles, resources and settings

This module does NOT:
  - Time a method, score it or write a file. ``analysis`` owns that service
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _solver_setting(text: str) -> tuple[int, int, float]:
    """Return the solver setting ``AIRFLOW:DRYING:STEP``, two strides and the time step in hours."""
    airflow, stride, step = text.split(":")
    return int(airflow), int(stride), float(step)


def _build_parser() -> argparse.ArgumentParser:
    """Build the parser with one command per way to measure and one to compare."""
    parser = argparse.ArgumentParser(description="Time every method from a described bed to the drying time and compare them on the same cases.")
    commands = parser.add_subparsers(dest="method", required=True)
    measured = argparse.ArgumentParser(add_help=False)
    measured.add_argument("run_dir", type=Path, metavar="RUN_DIR", help="Completed drying run that names the cases.")
    roles = "validation (default), or id_test, material_ood, parameter_ood; naming a held-out role evaluates it."
    measured.add_argument("--role", default="validation", help=roles)
    measured.add_argument("--resource", default="two_cores", help="two_cores (default), for networks also gpu, for the solver also node.")
    networks, solver, comsol = (
        commands.add_parser(name, parents=[measured], help=f"Measure {name}.", allow_abbrev=False) for name in ("networks", "solver", "comsol")
    )
    airflow = networks.add_mutually_exclusive_group(required=True)
    airflow.add_argument("--flow-run", type=Path, help="Completed flow run that predicts the airflow.")
    airflow.add_argument("--airflow", choices=("comsol",), help="Take the airflow of COMSOL, untimed and marked.")
    networks.add_argument("--step-h", type=float, help="Trained step in hours of the drying network (default: the smallest).")
    grid = "Predict on every K-th node of the stored grid and compare on the full one (default: the run's own grid)."
    networks.add_argument("--stride", type=int, metavar="K", help=grid)
    networks.add_argument("--flow-stride", type=int, metavar="K", help="The same for the flow network of --flow-run.")
    strides = "Airflow stride, drying stride and step in h (default: all); on a held-out role the one setting chosen on validation."
    solver.add_argument("--settings", type=_solver_setting, nargs="+", default=argparse.SUPPRESS, metavar="A:D:H", help=strides)
    comsol.add_argument("--replays", type=Path, help="Replay configuration whose coarser solves are read too.")
    compare = commands.add_parser("compare", help="Join measurements of the same cases into one comparison.")
    compare.add_argument("paths", type=Path, nargs="+", metavar="JSON", help="Written measurements.")
    compare.add_argument("--output", type=Path, required=True, help="Path of the tables without suffix; .md and .csv are written.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, measure or compare, print the file and return ``0``, or ``1`` after a refusal or a failure."""
    options = vars(_build_parser().parse_args(argv))
    options.pop("airflow", None)
    try:
        from src.analysis.evaluation import evaluation_chain_tempo as tempo  # noqa: PLC0415

        path = tempo.compare(options["paths"], options["output"]) if options["method"] == "compare" else tempo.measure(**options)
    except Exception as error:  # noqa: BLE001
        print(f"Chain tempo failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
