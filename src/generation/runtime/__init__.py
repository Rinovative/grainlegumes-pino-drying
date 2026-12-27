"""
Native solver, workspace, cluster, and single-batch execution services.

Provides:
- batch: single-case execution, publication, and admission
- cluster: scheduler planning and submission
- host: admitted host processes and scheduled service commands
- license: floating-license capacity classification and licence-wait record
- comsol: fixed COMSOL command and workspace-name conventions
- comsol_timing: structural COMSOL scientific solver timing
- dispatch_identity: campaign case dispatch-key syntax and step-environment identity
- preparation: isolated model and case-workspace preparation
- progress: non-authoritative case runtime progress parsing and persistence
- timing: admitted completed-case runtime and physical-duration timing evidence
- stop: controlled COMSOL status-file stop and force escalation
- workspace: bounded scratch and publication staging
- CASE_FAILURE_SCHEMA_KIND: canonical persisted case-failure schema kind
- CaseExecutionError: structured case-execution failure
- CaseInterruptedError: cooperative case-cancellation failure
- CollectedExport: validated raw export identity
- ExecutionResult: successful solver and conversion result
- CaseRunOutcome: completed or reused case outcome
- ArtifactEvidence: hash-validated terminal artifact evidence
- TerminalCaseEvidence: admitted terminal case evidence
- CasePreparationError: isolated case-preparation failure
- PreparedCase: prepared isolated case workspace
- reset_runtime_cancellation: clear worker cancellation state
- runtime_cancellation_requested: inspect worker cancellation state
- request_runtime_cancellation: gracefully stop active worker solvers
- case_lock_path: persistent case-lock path resolution
- raw_case_directory: canonical input directory of a case (the raw publication stage)
- processed_case_directory: canonical result directory of a case (the processed publication stage)
- batch_meta_directory: canonical batch-metadata directory resolution
- initialize_batch_metadata: immutable batch-metadata publication
- resolve_comsol_executable: configured COMSOL executable resolution
- build_comsol_command: safe single-node COMSOL command construction
- collect_exports: explicit raw-export collection
- execute_prepared_case: isolated solver execution and conversion
- prepare_case_work_directory: isolated case-workspace preparation
- record_case_failure: durable failed-case evidence publication
- case_failure_is_recorded: failed-case evidence admission
- validate_completed_case: completed-case publication validation
- admit_completed_case: case-local completed-publication admission
- completed_case_is_valid: completed-case validity inspection
- publish_completed_case: atomic completed-case publication
- run_case: one-case execution and terminal publication
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import generation_runtime_batch as batch
    from . import generation_runtime_cluster as cluster
    from . import generation_runtime_comsol as comsol
    from . import generation_runtime_comsol_timing as comsol_timing
    from . import generation_runtime_dispatch_identity as dispatch_identity
    from . import generation_runtime_host as host
    from . import generation_runtime_license as license  # noqa: A004 -- public service name
    from . import generation_runtime_preparation as preparation
    from . import generation_runtime_progress as progress
    from . import generation_runtime_stop as stop
    from . import generation_runtime_timing as timing
    from . import generation_runtime_workspace as workspace
    from .generation_runtime_batch import (
        CASE_FAILURE_SCHEMA_KIND,
        ArtifactEvidence,
        CaseExecutionError,
        CaseInterruptedError,
        CaseRunOutcome,
        CollectedExport,
        ExecutionResult,
        TerminalCaseEvidence,
        admit_completed_case,
        batch_meta_directory,
        case_failure_is_recorded,
        case_lock_path,
        collect_exports,
        completed_case_is_valid,
        execute_prepared_case,
        initialize_batch_metadata,
        processed_case_directory,
        publish_completed_case,
        raw_case_directory,
        record_case_failure,
        request_runtime_cancellation,
        reset_runtime_cancellation,
        run_case,
        runtime_cancellation_requested,
        validate_completed_case,
    )
    from .generation_runtime_comsol import build_comsol_command, resolve_comsol_executable
    from .generation_runtime_preparation import (
        CasePreparationError,
        PreparedCase,
        prepare_case_work_directory,
    )

_MODULES = {
    "batch": "generation_runtime_batch",
    "cluster": "generation_runtime_cluster",
    "comsol": "generation_runtime_comsol",
    "comsol_timing": "generation_runtime_comsol_timing",
    "dispatch_identity": "generation_runtime_dispatch_identity",
    "host": "generation_runtime_host",
    "license": "generation_runtime_license",
    "preparation": "generation_runtime_preparation",
    "progress": "generation_runtime_progress",
    "timing": "generation_runtime_timing",
    "stop": "generation_runtime_stop",
    "workspace": "generation_runtime_workspace",
}
_BATCH_EXPORTS = frozenset(
    {
        "CASE_FAILURE_SCHEMA_KIND",
        "ArtifactEvidence",
        "CaseExecutionError",
        "CaseInterruptedError",
        "CaseRunOutcome",
        "CollectedExport",
        "ExecutionResult",
        "TerminalCaseEvidence",
        "admit_completed_case",
        "batch_meta_directory",
        "case_failure_is_recorded",
        "case_lock_path",
        "collect_exports",
        "completed_case_is_valid",
        "execute_prepared_case",
        "initialize_batch_metadata",
        "processed_case_directory",
        "publish_completed_case",
        "raw_case_directory",
        "record_case_failure",
        "request_runtime_cancellation",
        "reset_runtime_cancellation",
        "run_case",
        "runtime_cancellation_requested",
        "validate_completed_case",
    }
)
_COMSOL_EXPORTS = frozenset({"build_comsol_command", "resolve_comsol_executable"})
_PREPARATION_EXPORTS = frozenset(
    {
        "CasePreparationError",
        "PreparedCase",
        "prepare_case_work_directory",
    }
)
__all__ = [
    "CASE_FAILURE_SCHEMA_KIND",
    "ArtifactEvidence",
    "CaseExecutionError",
    "CaseInterruptedError",
    "CasePreparationError",
    "CaseRunOutcome",
    "CollectedExport",
    "ExecutionResult",
    "PreparedCase",
    "TerminalCaseEvidence",
    "admit_completed_case",
    "batch",
    "batch_meta_directory",
    "build_comsol_command",
    "case_failure_is_recorded",
    "case_lock_path",
    "cluster",
    "collect_exports",
    "completed_case_is_valid",
    "comsol",
    "comsol_timing",
    "dispatch_identity",
    "execute_prepared_case",
    "host",
    "initialize_batch_metadata",
    "license",
    "preparation",
    "prepare_case_work_directory",
    "processed_case_directory",
    "progress",
    "publish_completed_case",
    "raw_case_directory",
    "record_case_failure",
    "request_runtime_cancellation",
    "reset_runtime_cancellation",
    "resolve_comsol_executable",
    "run_case",
    "runtime_cancellation_requested",
    "stop",
    "timing",
    "validate_completed_case",
    "workspace",
]


def __getattr__(name: str) -> object:
    """Resolve one declared runtime module or stable operation."""
    module_name = _MODULES.get(name)
    if module_name is not None:
        value = import_module(f"{__name__}.{module_name}")
    elif name in _BATCH_EXPORTS:
        value = getattr(import_module(f"{__name__}.generation_runtime_batch"), name)
    elif name in _COMSOL_EXPORTS:
        value = getattr(import_module(f"{__name__}.generation_runtime_comsol"), name)
    elif name in _PREPARATION_EXPORTS:
        value = getattr(import_module(f"{__name__}.generation_runtime_preparation"), name)
    else:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    globals()[name] = value
    return value
