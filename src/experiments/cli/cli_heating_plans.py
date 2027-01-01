"""Parse heating-plan arguments, delegate planning, comparison, export or verdict and print its result.

Responsibilities:
  - Take the runs, the role and the settings of the plans, the target of an export and the replays of a verdict
  - Print the plan files of a run and the savings of a verdict as Markdown tables
  - Report every refusal and failure as exit 1

Design principles:
  - Planning names its role explicitly, which for the ID test releases held-out cases
  - Parser and dispatch code stays thin and import-light

This module does NOT:
  - Predict, choose or judge plans. ``analysis`` owns that service
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import cli_device

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_SAVINGS = tuple(f"{method}_against_{other}" for method in ("network", "solver") for other in ("constant_10K", "fixed"))


def _case_number(text: str) -> tuple[str, int]:
    """Return material and number of ``MATERIAL=NUMBER``."""
    material, _, number = text.partition("=")
    if not number.isdecimal() or not int(number):
        message = f"expected MATERIAL=NUMBER with a positive number, got {text!r}"
        raise argparse.ArgumentTypeError(message)
    return material, int(number)


def _reserve(text: str) -> tuple[str, float]:
    """Return method and share of ``METHOD=SHARE``; the parser refuses what is no number."""
    method, _, share = text.partition("=")
    return method, float(share)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Return a Markdown table."""
    return "\n".join(f"| {' | '.join(cells)} |" for cells in (header, ["---"] * len(header), *rows))


def _comparison(files: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> str:
    """Return one row per plan file with its settings and the results of the check with the project's solver."""
    rows = []
    for record, compared in files:
        settings, feasible = record["settings"], compared["feasible"]
        chosen = [f"{settings[name]:g}" for name in ("interval_h", "drafts")]
        chosen += [f"{settings['reserve'][method]:g}" if method in settings["reserve"] else "-" for method in ("network", "solver")]
        steps = [f"{settings['step_h']:g}", *(str(settings[name] or "training") for name in ("stride", "flow_stride"))]
        deadlines = ", ".join(f"{hours:g}" for hours in sorted({load["deadline_h"] for load in record["loads"]}))
        saved = [compared["savings"].get(name, {}).get("all") for name in _SAVINGS]
        violated = [f"{compared['violated'][method]} of {feasible}" if method in compared["violated"] else "-" for method in ("network", "solver")]
        seconds = [f"{record['seconds'][method]:.0f}" if method in record["seconds"] else "-" for method in ("network", "solver")]
        rows.append([*chosen, settings["weather"], *steps, deadlines, *(f"{own['mean']:.1%}" if own else "-" for own in saved)])
        rows[-1] += [_share(compared), *violated, *seconds]
    names = [*(name.replace("_", " ") for name in _SAVINGS), "share of the solver's saving"]
    reserves, *measures = ([f"{method} {measure}" for method in ("network", "solver")] for measure in ("reserve", "violated", "seconds"))
    settled = ["interval h", "drafts", *reserves, "weather", "step h", "stride", "flow stride", "deadlines h"]
    return _table([*settled, *names, *measures[0], *measures[1]], rows)


def _share(compared: Mapping[str, Any]) -> str:
    """Return the energy the networks save over that the solver saves with the same drafts, a dash without one."""
    return "-" if compared["share_of_solver"] is None else f"{compared['share_of_solver']:.0%}"


def _verdict(verdict: Mapping[str, Any]) -> str:
    """Return the savings per deadline, the share of the solver's saving, the violations and the outcome, which unseen materials do not have."""
    rows = [
        [name.replace("_", " "), group, f"{own['mean']:.1%}", f"{own['standard_error']:.1%}", str(own["loads"])]
        for name, groups in verdict["savings"].items()
        for group, own in groups.items()
    ]
    violated = ", ".join(f"{role} {number}" for role, number in verdict["violated"].items())
    table = _table(["saving", "deadline h", "mean", "standard error", "loads"], rows)
    outcome = f"Networks: **{verdict['outcome']}**. " if "outcome" in verdict else ""
    share = f"Share of the solver's saving: {_share(verdict)}."
    return f"{table}\n\n{outcome}{share} Limits broken in {verdict['feasible']} feasible loads: {violated}."


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run one command, print its result and return ``0``, or ``1`` after a refusal or a failure."""
    parser = argparse.ArgumentParser(description="Plan the heating of drying loads and judge the plans on COMSOL.")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Plan and drive every load of one role.")
    plan.add_argument("drying_run", type=Path, help="Completed drying run, whose split gives the cases.")
    plan.add_argument("flow_run", type=Path, help="Completed flow run.")
    plan.add_argument("--interval-h", type=int, default=24, help="Hours between two decisions (default: 24).")
    plan.add_argument("--drafts", type=int, default=1000, help="New heater plans per decision (default: 1000).")
    text = "Share of the time left kept in reserve, one per method that plans (default: 0.1 each)."
    plan.add_argument("--reserve", type=_reserve, nargs="+", metavar="METHOD=SHARE", help=text)
    plan.add_argument("--weather", choices=("so_far", "known"), default="so_far", help="Weather a decision knows (default: so_far).")
    plan.add_argument("--step-h", type=float, help="Trained step of the drying network in h (default: its smallest).")
    for option, name in (("--stride", "drying"), ("--flow-stride", "flow")):
        plan.add_argument(option, type=int, help=f"Let the {name} network predict on every so many-th node (default: its training grid).")
    plan.add_argument("--methods", nargs="+", choices=("network", "solver"), default=("network", "solver"), help="Methods that plan (default: both).")
    plan.add_argument("--deadline-h", type=float, help="One deadline for every load (default: 96, 120, 144 or 168 h, drawn per load).")
    plan.add_argument("--cases", type=_case_number, nargs="+", metavar="MATERIAL=NUMBER", help="Cases per material (default: those of the role).")
    cli_device.add_device_argument(plan, default="auto")
    compare = commands.add_parser("compare", help="Compare the plan files of a run by the project's solver.")
    compare.add_argument("drying_run", type=Path, help="Drying run with plan files.")
    for command in (plan, compare):
        text = "Role of the loads; id_test and material_ood release held-out cases."
        command.add_argument("--role", required=True, choices=("confirmation", "id_test", "material_ood"), help=text)
    for name, text, second in (("export", "Write the replays of a plan file.", "New"), ("judge", "Judge the replays of a plan file.", "Exported")):
        command = commands.add_parser(name, help=text)
        command.add_argument("plans", type=Path, help="JSON of the plans.")
        command.add_argument("replays", type=Path, help=f"{second} replay configuration YAML.")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        from src.analysis.evaluation import evaluation_heating_plans as plans  # noqa: PLC0415

        if command == "plan":
            runs, device = (args.pop("drying_run"), args.pop("flow_run")), args.pop("device")
            numbers, reserve = (dict(args.pop(option) or {}) or None for option in ("cases", "reserve"))
            path, record = plans.plan_heating(*runs, numbers=numbers, reserve=reserve, device_policy=device, **args)
            print(f"{_comparison([(record, plans.compare_loads(plans.checked_loads(record)))])}\n\n{path}")
        elif command == "compare":
            print(_comparison(plans.compare_plans(**args)))
        elif command == "export":
            print(f"{len(plans.export_replays(args['plans'], args['replays']).runs)} replays: {args['replays']}")
        else:
            path, verdict = plans.judge_plans(args["plans"], args["replays"])
            print(f"{_verdict(verdict)}\n\n{path}")
    except Exception as error:  # noqa: BLE001
        print(f"Heating plans failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
