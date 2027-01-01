"""Run or list the replays of one configuration.

Responsibilities:
  - Parse the replay command and hand it to the replay service
  - Print the state of every run and return exit status 2 when one is not done
  - Turn SIGTERM into an orderly stop of the running solves

Design principles:
  - COMSOL starts only inside a Slurm allocation; listing works everywhere and starts nothing

This module does NOT:
  - Define variants, admit parents, or write results
  - Submit Slurm jobs or load modules
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from typing import TYPE_CHECKING

from src.generation import generation_replay as replay_service
from src.generation.runtime import generation_runtime_batch as batch_runtime

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run one replay command and return its exit status."""
    parser = argparse.ArgumentParser(description="Solve stored transient cases again, each with one declared variant.")
    parser.add_argument("config", help="replay configuration, for example configs/01_generation/replays/demo_coarse_mesh.yaml")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--workers", type=int, help="solve every run without a result, this many at a time")
    action.add_argument("--list", action="store_true", help="print every run with its state and start nothing")
    action.add_argument("--module", action="store_true", help="print the COMSOL environment module of the parent cases and start nothing")
    parser.add_argument("--storage-root", help="storage root; default is the project's")
    parser.add_argument("--work-root", help="scratch root; default is TMPDIR of the Slurm job")
    args = parser.parse_args(argv)
    try:
        plan = replay_service.load_replay_plan(args.config)
        if args.module:
            print(replay_service.comsol_module(plan, storage_root=args.storage_root))
            return 0
        if args.list:
            states = replay_service.replay_states(plan, storage_root=args.storage_root)
        elif not os.environ.get("SLURM_JOB_ID"):
            parser.error("replays run only inside a Slurm allocation; submit scripts/generation_replay.sh")
        else:
            signal.signal(signal.SIGTERM, lambda _signum, _frame: batch_runtime.request_runtime_cancellation())
            states = replay_service.run_replays(plan, workers=args.workers, storage_root=args.storage_root, work_root=args.work_root)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Replay refused: {error}", file=sys.stderr)
        return 2
    for state in states:
        print(f"{state.state:8}{state.run.label}{f'  {state.reason}' if state.reason else ''}")
    return 0 if args.list or all(state.state == "done" for state in states) else 2


if __name__ == "__main__":
    raise SystemExit(main())
