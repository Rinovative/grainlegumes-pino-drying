"""
Evaluation of persisted model predictions and scientific evidence.

Provides:
- artifact_loader: strict path-based evaluable-run artifact access
- case: case-level prediction artifact access
- chain_tempo: whole-chain time and error of every method on the same cases
- dataframe: aggregate evaluation-table construction
- heating_methods: drying beds followed under heater plans by a drying network or the project's solver
- heating_plans: heating planned anew while a bed dries, by networks and solver, and its verdict on COMSOL
- heating_viewer: notebook panel of the heating plans of all drying runs
- ood: parameter-OOD twins against their ID-test partners
- overview: tables that compare all finished networks from their small run files
- overview_workspace: notebook sections of the overview, one per question of the research plan
- panel: interactive evaluation notebook panel
- presentation: current-native field, grid, and metadata presentation data
- plots: scientific evaluation visualizations
- rollout_variants: step-schedule and memory-length variants of a finished network on its validation cases
- run_discovery: read-only persisted-run and artifact discovery, and completed-run work rows
- score_runs: production of the moisture score of one finished run of either task
- scores: definition, files and pooling of moisture scores, and the resampled interval of a mean over cases
- selection: synchronized task-aware notebook selection state
- session: bounded steady evaluation-case and numerical-summary reuse
- start_trials: effect of the physics loss and of every searched setting, from the common start trials of the search
- tables: typed metadata records, table aliases and the transient runtime envelope of evaluation tables
- transient_artifact: strict sequence-artifact persistence and admission
- transient_comparison: shared-membership and Airflow-to-Drying comparison contracts
- transient_metrics: sequence-aware Drying metrics and diagnostics
- transient_rollout: teacher-forced, autonomous, and rolling-origin inference
- transient_session: bounded sequence reductions and tracking summaries
- transient_timing: admitted runtime components and speedup formulas
- workflow: task-aware run preparation, reporting, and panel composition
- workspace: automatic EDA-aligned notebook entry points
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import evaluation_artifact_loader as artifact_loader
    from . import evaluation_case as case
    from . import evaluation_chain_tempo as chain_tempo
    from . import evaluation_dataframe as dataframe
    from . import evaluation_heating_methods as heating_methods
    from . import evaluation_heating_plans as heating_plans
    from . import evaluation_heating_viewer as heating_viewer
    from . import evaluation_ood as ood
    from . import evaluation_overview as overview
    from . import evaluation_overview_workspace as overview_workspace
    from . import evaluation_panel as panel
    from . import evaluation_plot as plots
    from . import evaluation_presentation as presentation
    from . import evaluation_rollout_variants as rollout_variants
    from . import evaluation_run_discovery as run_discovery
    from . import evaluation_score_runs as score_runs
    from . import evaluation_scores as scores
    from . import evaluation_selection as selection
    from . import evaluation_session as session
    from . import evaluation_start_trials as start_trials
    from . import evaluation_tables as tables
    from . import evaluation_transient_artifact as transient_artifact
    from . import evaluation_transient_comparison as transient_comparison
    from . import evaluation_transient_metrics as transient_metrics
    from . import evaluation_transient_rollout as transient_rollout
    from . import evaluation_transient_session as transient_session
    from . import evaluation_transient_timing as transient_timing
    from . import evaluation_workflow as workflow
    from . import evaluation_workspace as workspace

_MODULES = {
    "artifact_loader": "evaluation_artifact_loader",
    "case": "evaluation_case",
    "chain_tempo": "evaluation_chain_tempo",
    "dataframe": "evaluation_dataframe",
    "heating_methods": "evaluation_heating_methods",
    "heating_plans": "evaluation_heating_plans",
    "heating_viewer": "evaluation_heating_viewer",
    "ood": "evaluation_ood",
    "overview": "evaluation_overview",
    "overview_workspace": "evaluation_overview_workspace",
    "panel": "evaluation_panel",
    "plots": "evaluation_plot",
    "presentation": "evaluation_presentation",
    "rollout_variants": "evaluation_rollout_variants",
    "run_discovery": "evaluation_run_discovery",
    "score_runs": "evaluation_score_runs",
    "scores": "evaluation_scores",
    "selection": "evaluation_selection",
    "session": "evaluation_session",
    "start_trials": "evaluation_start_trials",
    "tables": "evaluation_tables",
    "transient_artifact": "evaluation_transient_artifact",
    "transient_comparison": "evaluation_transient_comparison",
    "transient_metrics": "evaluation_transient_metrics",
    "transient_rollout": "evaluation_transient_rollout",
    "transient_session": "evaluation_transient_session",
    "transient_timing": "evaluation_transient_timing",
    "workflow": "evaluation_workflow",
    "workspace": "evaluation_workspace",
}
__all__ = [
    "artifact_loader",
    "case",
    "chain_tempo",
    "dataframe",
    "heating_methods",
    "heating_plans",
    "heating_viewer",
    "ood",
    "overview",
    "overview_workspace",
    "panel",
    "plots",
    "presentation",
    "rollout_variants",
    "run_discovery",
    "score_runs",
    "scores",
    "selection",
    "session",
    "start_trials",
    "tables",
    "transient_artifact",
    "transient_comparison",
    "transient_metrics",
    "transient_rollout",
    "transient_session",
    "transient_timing",
    "workflow",
    "workspace",
]


def __getattr__(name: str) -> object:
    """Resolve one declared public name on first access."""
    module_name = _MODULES.get(name)
    if module_name is None:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    module = import_module(f"{__name__}.{module_name}")
    globals()[name] = module
    return module
