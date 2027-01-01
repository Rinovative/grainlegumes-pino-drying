"""
Command-line entry points for experiment workflows.

Executable modules:
- cli_build_artifacts: artifact-generation command
- cli_chain_tempo: whole-chain time and error of every method, and their comparison
- cli_config_preflight: configuration-preflight command
- cli_device: shared --device argument of the training, Optuna, artifact and rollout-variant commands (no command of its own)
- cli_forecast_drying: drying forecast of the planned cases of one Dataset plan with the project's own solvers
- cli_heating_plans: heating plans of networks and solver, their comparison, replays and verdict
- cli_next_trainings: next trainings of a step between the studies, with their configs
- cli_optuna: Optuna-study command
- cli_probe: container and device probe command
- cli_rate_test: learning rate at which the training of one config breaks
- cli_rollout_variants: rollout-variant table of one finished transient run
- cli_score_runs: moisture scores of finished runs of either task
- cli_train: model-training command
"""

__all__: list[str] = []
