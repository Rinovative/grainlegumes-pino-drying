"""Parse the arguments of the learning-rate test and print the rates of one config.

Responsibilities:
  - Take one training config, its training Dataset and the device policy
  - Print the rates of the steepest fall, of the minimum and of the break, and the path of the curve

Design principles:
  - Parser and dispatch code stays thin and import-light
  - The config is resolved and refused exactly as for training

This module does NOT:
  - Train, judge a loss curve or write files. ``experiments_rate_test`` owns that
"""

from __future__ import annotations

import argparse
import sys

from . import cli_device


def _build_parser() -> argparse.ArgumentParser:
    """Build the parser of the learning-rate test."""
    description = "Train one config for 200 updates with a learning rate that rises from 1e-6 to 1 and report where it breaks"
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("config_path", help="Experiment YAML; a drying config trains its normal part")
    parser.add_argument("--train-dataset", required=True, help="Exact training Dataset ID")
    cli_device.add_device_argument(parser, default=None, help_prefix="Override run.device")
    return parser


def _rate_text(rate: float | None, missing: str) -> str:
    """Return a rate with two significant digits, or ``missing``."""
    return missing if rate is None else f"{rate:.1e}"


def main(argv: list[str] | None = None) -> int:
    """Test one config and return ``0``, or ``2`` for a refused config; a failing test ends the command with its error."""
    args = _build_parser().parse_args(argv)
    from src import experiments, learning  # noqa: PLC0415

    loader = experiments.config.loader
    try:
        raw = loader.apply_training_overrides(loader.load_authored_config(args.config_path), train_dataset=args.train_dataset)
        if args.device is not None:
            raw["run"]["device"] = args.device
        config = loader.resolve_config(raw, source=experiments.config.naming.config_source_from_path(args.config_path))
    except (OSError, ValueError) as error:
        print(f"Refused: {error}", file=sys.stderr)
        return 2
    device = learning.device.resolve_device(config["run"]["device"]).device
    path, curve = experiments.rate_test.run_rate_test(config, device=device)
    steepest, minimum, broken = experiments.rate_test.curve_rates(curve)
    print(
        f"Steepest fall {_rate_text(steepest, 'none')} | minimum {_rate_text(minimum, 'none')} | break {_rate_text(broken, 'none up to 1')}\n{path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
