"""
Command-line entry points for experiment workflows.

Executable modules:
- cli_build_artifacts: artifact-generation command
- cli_config_preflight: configuration-preflight command
- cli_device: shared --device argument of the training, Optuna, artifact and rollout-variant commands (no command of its own)
- cli_optuna: Optuna-study command
- cli_probe: container and device probe command
- cli_rollout_variants: rollout-variant table of one finished transient run
- cli_train: model-training command
"""

__all__: list[str] = []
