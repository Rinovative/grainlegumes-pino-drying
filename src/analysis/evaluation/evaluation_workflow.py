"""Prepare portable evaluation sessions and panels from concise run selections.

Responsibilities:
  - Normalize explicit current run paths and optional presentation labels; runs labelled alike are told apart by their
    first separating run name, directory leaf, path or evaluated step
  - Load the selected roles read-only at each selection's evaluated step and refuse an artifact that records another step or
    step mode; a missing or incompatible role is refused with its exact artifact command
  - Admit each requested role on its own and report every refused role with its reason
  - Compose session-owned role contexts for single-run or comparison panels
  - Return concise lifecycle, checkpoint, and artifact reporting
  - Give the transient panel a lazy loader of each loaded run's training history, read only when its view opens
  - Give the transient panel each run's explicit label by frame name, which ends its case titles

Design principles:
  - Notebook cells expose choices while reusable orchestration remains in source
  - A role the selected runs cannot share is refused alone: the other roles load and the session holds only admitted roles
  - Scientific run identity and mutable storage identity remain visibly separate
  - Presentation labels never participate in artifact or numerical identity
  - Every artifact and frame is keyed by its run, evaluated step and role, so one run selected at two steps loads both
  - Failed preparation, an interrupt included, disposes an assembled panel before it closes the session created before the
    failure, and closes the sequence indexes of every loaded transient role no session took over; a refused role's index is
    closed at once
  - Steady contexts hold the session's typed tables; a transient session receives each role's table beside its sequence source

This module does NOT:
  - Admit runs, reconstruct models, generate or rebuild payloads, or publish artifacts; held-out roles are evaluated
    only by the explicit artifact call
  - Choose datasets, roles, labels, or sections for users
  - Contact tracking services or mutate run lifecycle evidence
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

from src import analysis

if TYPE_CHECKING:
    import ipywidgets as widgets

    from src.analysis.artifacts.analysis_artifact_plan import EvaluationStep
    from src.analysis.artifacts.analysis_artifact_service import PreparedRunArtifacts
    from src.analysis.evaluation.evaluation_artifact_loader import LoadedEvaluationArtifact, LoadedRunArtifacts
    from src.analysis.evaluation.evaluation_panel import EvaluationContext
    from src.analysis.evaluation.evaluation_run_discovery import TrainingHistory
    from src.analysis.evaluation.evaluation_selection import EvaluationProtocol, EvaluationSelectionState
    from src.analysis.evaluation.evaluation_session import EvaluationSession
    from src.analysis.evaluation.evaluation_tables import SteadyTable, TransientEvaluationInput
    from src.analysis.evaluation.evaluation_transient_comparison import SharedRoleMembership
    from src.analysis.evaluation.evaluation_transient_session import TransientEvaluationSession
    from src.analysis.ui.analysis_ui_notebook import WidthScope

ArtifactSelectionRole = Literal["id", "material_ood", "parameter_ood", "validation"]
_SELECTION_ROLES: tuple[ArtifactSelectionRole, ...] = ("id", "material_ood", "parameter_ood", "validation")
_MINIMUM_COMPARISON_RUNS = 2


@dataclass(frozen=True, slots=True)
class EvaluationRunSelection:
    """
    Select one current run directory and optional presentation label.

    Parameters
    ----------
    run_dir : pathlib.Path | str
        Exact current direct-run or Optuna-trial directory.
    label : str | None, optional
        Presentation-only label. The storage alias is used when omitted.
    evaluation_step : EvaluationStep | None, optional
        Evaluated model step and step mode of a transient run, as discovery lists it; every loaded artifact must record
        exactly this step. None reads a transient run's only trained step and is refused for a run trained on several.

    """

    run_dir: Path | str
    label: str | None = None
    evaluation_step: EvaluationStep | None = None


@dataclass(frozen=True, slots=True)
class EvaluationContextSpec:
    """
    Describe one ordered dataset context backed by an artifact role.

    Parameters
    ----------
    key : str
        Stable panel-local context key.
    label : str
        User-facing dataset context label.
    artifact_role : {"id", "material_ood", "parameter_ood", "validation"}
        Selected run artifact role supplying each model frame.

    """

    key: str
    label: str
    artifact_role: ArtifactSelectionRole


@dataclass(frozen=True, slots=True)
class PreparedEvaluationWorkflow:
    """Hold task-aware prepared artifacts, live session, panel, and report evidence."""

    prepared_runs: tuple[PreparedRunArtifacts, ...]
    task: str
    session: EvaluationSession | TransientEvaluationSession
    contexts: tuple[EvaluationContext, ...]
    panel: widgets.Widget
    report: tuple[dict[str, Any], ...]
    summary_text: str
    refused_roles: Mapping[str, str] = MappingProxyType({})

    def close(self) -> None:
        """Release all session-owned case and numerical state."""
        self.session.close()


def _normalized_selections(
    run_selections: Sequence[EvaluationRunSelection],
) -> tuple[tuple[EvaluationRunSelection, Path], ...]:
    """Validate selections and resolve explicit current paths."""
    if isinstance(run_selections, (str, bytes)) or not isinstance(run_selections, Sequence) or not run_selections:
        msg = "run_selections must be a non-empty ordered sequence."
        raise TypeError(msg)
    normalized: list[tuple[EvaluationRunSelection, Path]] = []
    for position, selection in enumerate(run_selections):
        if not isinstance(selection, EvaluationRunSelection):
            msg = f"run_selections[{position}] must be an EvaluationRunSelection."
            raise TypeError(msg)
        if selection.label is not None and (not isinstance(selection.label, str) or not selection.label.strip()):
            msg = f"run_selections[{position}].label must be non-blank text or None."
            raise ValueError(msg)
        normalized.append(
            (
                selection,
                Path(selection.run_dir).expanduser().resolve(),
            )
        )
    return tuple(normalized)


def _selected_artifact(
    loaded: LoadedRunArtifacts,
    role: ArtifactSelectionRole,
) -> LoadedEvaluationArtifact:
    """Return one role guaranteed by artifact preparation."""
    artifact = loaded.artifact(role)
    if artifact is None:
        msg = f"Prepared run is missing its selected {role!r} artifact: {loaded.run_dir}"
        raise RuntimeError(msg)
    return artifact


def _require_evaluated_step(loaded: LoadedRunArtifacts, step: EvaluationStep | None) -> None:
    """Refuse a loaded role artifact whose provenance records another evaluated step or step mode than the selection names."""
    for role in () if step is None else _SELECTION_ROLES:
        if (artifact := loaded.artifact(role)) is None:
            continue
        provenance = _required_mapping(artifact.table.metadata.artifact_provenance, label="artifact provenance")
        evaluation = _required_mapping(provenance.get("evaluation"), label="artifact Evaluation")
        recorded = _required_mapping(evaluation.get("evaluated_step"), label="artifact evaluated step")
        if analysis.artifacts.plan.EvaluationStep(**recorded) != step:
            msg = f"The {role!r} artifact of {loaded.run_dir} records evaluated step {dict(recorded)}, not the selected {step}."
            raise ValueError(msg)


def _display_label(
    selection: EvaluationRunSelection,
    loaded: LoadedRunArtifacts,
) -> str:
    """Return the presentation label: the selection label or the run's storage alias."""
    return selection.label.strip() if selection.label is not None else loaded.storage_alias


def _frame_name(display_label: str, role: str) -> str:
    """Return the shown name of one run's transient session frame of one role (``FNO · seed 9 · Material OOD``): its one builder."""
    return f"{display_label} · {analysis.presentation.display_labels.evaluation_role_display_label(role)}"


def _required_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    """Return one required mapping from admitted transient provenance."""
    if not isinstance(value, Mapping):
        msg = f"{label} must be a mapping."
        raise TypeError(msg)
    return value


def _transient_input(artifact: LoadedEvaluationArtifact) -> TransientEvaluationInput:
    """Return the transient envelope (table and sequence source) of one admitted transient role."""
    if not isinstance(artifact.data, analysis.evaluation.tables.TransientEvaluationInput):
        msg = "Transient comparison requires an admitted transient artifact."
        raise TypeError(msg)
    return artifact.data


def _role_membership(artifact: LoadedEvaluationArtifact) -> SharedRoleMembership:
    """Return the exact source Datasets and case membership both tasks persist in one admitted artifact's provenance."""
    dataset = _required_mapping(artifact.table.metadata.artifact_provenance, label="artifact provenance")["dataset"]
    return analysis.evaluation.transient_comparison.SharedRoleMembership(
        dataset_name=dataset["name"],
        source_dataset_ids=tuple(dataset["source_dataset_ids"]),
        membership_digests=tuple(dataset["membership_digests"]),
        case_ids=tuple(sorted(case for group in dataset["case_ids_by_source"] for case in group)),
    )


def _validate_shared_membership(
    loaded_runs: Sequence[LoadedRunArtifacts],
    *,
    roles: Sequence[ArtifactSelectionRole],
) -> None:
    """Refuse a multi-run comparison whose runs disagree on any role's exact membership."""
    if len(loaded_runs) < _MINIMUM_COMPARISON_RUNS:
        return
    for role in roles:
        analysis.evaluation.transient_comparison.validate_shared_role_membership(
            role=role,
            memberships=tuple(_role_membership(_selected_artifact(loaded, role)) for loaded in loaded_runs),
        )


def _lazy_transient_histories(
    *, loaded_runs: Sequence[LoadedRunArtifacts], display_labels: Sequence[str]
) -> Callable[[], Mapping[str, TrainingHistory]]:
    """
    Return a loader of every loaded run's training history by display label, which opens no run before it is called.

    Nothing is kept: every call reads each run again under its lease, bound to the selected checkpoint digest the loaded
    artifact records, so a replaced run raises ``RuntimeError`` instead of showing an old or foreign history. A transient run
    whose history is missing or refused fails its admission with ``RunLifecycleError``; the loader lets that through.
    """

    def load() -> Mapping[str, TrainingHistory]:
        return {
            label: analysis.evaluation.run_discovery.training_history(loaded.run_dir, expected_checkpoint_sha256=loaded.selected_checkpoint_sha256)
            for label, loaded in zip(display_labels, loaded_runs, strict=True)
        }

    return load


def _report_row(
    prepared: PreparedRunArtifacts,
    *,
    artifact_roles: tuple[ArtifactSelectionRole, ...],
    display_label: str,
) -> dict[str, Any]:
    """Build one concise JSON-friendly notebook report row."""
    loaded = prepared.loaded_run
    artifacts = {role: _selected_artifact(loaded, role) for role in artifact_roles}
    return {
        "display_label": display_label,
        "scientific_run_name": loaded.scientific_run_name,
        "storage_alias": loaded.storage_alias,
        "run_dir": str(loaded.run_dir),
        "selected_checkpoint_role": loaded.selected_checkpoint_role,
        "selected_checkpoint_epoch": loaded.selected_checkpoint_epoch,
        "selected_checkpoint_sha256": loaded.selected_checkpoint_sha256,
        "artifact_roles": list(artifact_roles),
        "artifact_roots": {role: str(artifact.root) for role, artifact in artifacts.items()},
        "artifact_actions": dict(prepared.role_actions),
    }


def _require_shared_case_ids(case_ids: tuple[str, ...]) -> tuple[str, ...]:
    """Return one non-empty exact shared case inventory."""
    if not case_ids:
        msg = "Selected Evaluation artifacts share no exact case identities."
        raise ValueError(msg)
    return case_ids


def _transient_selection_case_ids(
    session: TransientEvaluationSession,
    *,
    display_labels: Sequence[str],
    roles: Sequence[ArtifactSelectionRole],
    single_model: bool,
) -> tuple[str, ...]:
    """Return a partitioned union for one run or role-local intersections for models."""
    if single_model:
        return tuple(entry.case_id for entry in session.partitioned_case_inventory())
    selected: list[str] = []
    for role in roles:
        frame_names = tuple(_frame_name(label, role) for label in display_labels)
        shared = set(session.case_ids(frame_names[0]))
        for frame_name in frame_names[1:]:
            shared.intersection_update(session.case_ids(frame_name))
        selected.extend(_require_shared_case_ids(tuple(case_id for case_id in session.case_ids(frame_names[0]) if case_id in shared)))
    if len(selected) != len(set(selected)):
        msg = "Comparison artifact roles contain ambiguous duplicate exact case identities."
        raise ValueError(msg)
    return tuple(selected)


def _steady_selection_case_ids(
    artifacts: Mapping[tuple[Path, EvaluationStep | None, ArtifactSelectionRole], LoadedEvaluationArtifact],
) -> tuple[str, ...]:
    """Return each role's cases shared by every run, role after role, each case once."""
    selected: dict[int, None] = {}
    for role in dict.fromkeys(key[-1] for key in artifacts):
        frames = [artifact.table.rows for key, artifact in artifacts.items() if key[-1] == role]
        shared = set.intersection(*({int(value) for value in frame["case_index"]} for frame in frames))
        selected.update(dict.fromkeys(sorted(shared)))
    return _require_shared_case_ids(tuple(str(case_id) for case_id in selected))


def _bind_steady_capabilities(
    selection_state: EvaluationSelectionState,
    artifacts: Mapping[tuple[Path, EvaluationStep | None, ArtifactSelectionRole], LoadedEvaluationArtifact],
) -> None:
    """Bind exact steady channels and the role-wise shared case membership once."""
    display_fields = analysis.evaluation.presentation.shared_display_fields(tuple(_steady_table(artifact) for artifact in artifacts.values()))
    selection_state.bind_capabilities(
        analysis.evaluation.selection.EvaluationViewCapabilities(
            task="steady_flow",
            channels=tuple(field.key for field in display_fields),
            case_ids=_steady_selection_case_ids(artifacts),
        )
    )


def _admit_roles(
    requested: Sequence[ArtifactSelectionRole], loaded_runs: Sequence[LoadedRunArtifacts], *, task: str
) -> tuple[tuple[ArtifactSelectionRole, ...], dict[str, str]]:
    """
    Return the requested roles the runs hold and can share, and the reason of each role they hold but cannot share.

    A role stands or falls alone: some runs holding it, different exact membership, or (steady) no case shared by
    every run refuse that role only. Malformed evidence is not a refusal and still raises.
    """
    admitted: list[ArtifactSelectionRole] = []
    refused: dict[str, str] = {}
    for role in requested:
        if not any(loaded.artifact(role) is not None for loaded in loaded_runs):
            continue
        if not all(loaded.artifact(role) is not None for loaded in loaded_runs):
            refused[role] = f"Selected runs disagree on {role!r} artifact-role availability."
            continue
        try:
            _validate_shared_membership(loaded_runs, roles=(role,))
            if task == "steady_flow":
                _steady_selection_case_ids({(loaded.run_dir, None, role): _selected_artifact(loaded, role) for loaded in loaded_runs})
        except ValueError as error:
            refused[role] = str(error)
        else:
            admitted.append(role)
    return tuple(admitted), refused


def prepare_evaluation_workflow(
    run_selections: Sequence[EvaluationRunSelection],
    context_specs: Sequence[EvaluationContextSpec],
    *,
    artifact_roles: tuple[ArtifactSelectionRole, ...] | None = None,
    sections: Sequence[str] | str = "all",
    selection_state: EvaluationSelectionState | None = None,
    widths: WidthScope | None = None,
    refused_roles: Mapping[str, str] | None = None,
) -> PreparedEvaluationWorkflow:
    """
    Prepare one steady or transient Evaluation workflow through task-owned sessions.

    The workflow only reads published artifacts and never builds one. Each requested role is admitted on its own:
    a refused role does not fail the others, it is reported in ``refused_roles`` with its reason, and the session
    holds only admitted roles. ``refused_roles`` given by the caller names roles it refused before loading; they are
    carried into the result and the panel unchanged. ``widths`` is the notebook's width scope.
    """
    normalized_selections = _normalized_selections(run_selections)
    requested_roles = None if artifact_roles is None else tuple(artifact_roles)
    loading: list[PreparedRunArtifacts] = []
    try:
        for selection, path in normalized_selections:
            loading.append(
                analysis.artifacts.service.load_prepared_run_artifacts(
                    path,
                    artifact_roles=requested_roles,
                    time_step_h=None if selection.evaluation_step is None else selection.evaluation_step.time_step_h,
                )
            )
        return _prepare_loaded_workflow(
            tuple(loading),
            normalized_selections,
            context_specs,
            requested_roles=requested_roles,
            sections=sections,
            selection_state=selection_state,
            widths=widths,
            refused_roles=refused_roles,
        )
    except BaseException:  # an interrupt too
        # Until a session takes them over, the admitted sequence indexes of every loaded role belong to this call.
        _close_roles(prepared.loaded_run for prepared in loading)
        raise


def _close_roles(loaded_runs: Iterable[LoadedRunArtifacts], roles: Sequence[ArtifactSelectionRole] = _SELECTION_ROLES) -> None:
    """Close the transient sequence indexes of the given roles of loaded runs that no session holds; a steady role holds none."""
    for loaded in loaded_runs:
        for role in roles:
            if (artifact := loaded.artifact(role)) is not None:
                artifact.close()


def _steady_table(artifact: LoadedEvaluationArtifact) -> SteadyTable:
    """Return the steady table of one admitted steady role."""
    if isinstance(artifact.data, analysis.evaluation.tables.TransientEvaluationInput):
        msg = "A steady Evaluation context requires an admitted steady artifact."
        raise TypeError(msg)
    return artifact.data


def _prepare_loaded_workflow(
    prepared_runs: tuple[PreparedRunArtifacts, ...],
    normalized_selections: Sequence[tuple[EvaluationRunSelection, Path]],
    context_specs: Sequence[EvaluationContextSpec],
    *,
    requested_roles: tuple[ArtifactSelectionRole, ...] | None,
    sections: Sequence[str] | str,
    selection_state: EvaluationSelectionState | None,
    widths: WidthScope | None,
    refused_roles: Mapping[str, str] | None,
) -> PreparedEvaluationWorkflow:
    """Admit the roles of the loaded runs and hand them to one task session and its panel; the caller closes them on failure."""
    loaded_runs = tuple(prepared.loaded_run for prepared in prepared_runs)
    for (selection, _path), loaded in zip(normalized_selections, loaded_runs, strict=True):
        _require_evaluated_step(loaded, selection.evaluation_step)
    # One run evaluated at two steps is two selections: each artifact and frame is keyed by its run, its step and its role.
    run_keys = tuple((loaded.run_dir, item[0].evaluation_step) for item, loaded in zip(normalized_selections, loaded_runs, strict=True))
    tasks = {loaded.task for loaded in loaded_runs}
    if len(tasks) != 1:
        msg = "One Evaluation workflow cannot mix task identities."
        raise ValueError(msg)
    task = next(iter(tasks))
    if task not in {"steady_flow", "transient_drying"}:
        msg = f"Unsupported Evaluation task {task!r}."
        raise ValueError(msg)

    selected_roles: tuple[ArtifactSelectionRole, ...] = requested_roles if requested_roles is not None else _SELECTION_ROLES
    if set(selected_roles).difference(_SELECTION_ROLES):
        msg = f"Selected Evaluation roles contradict task {task!r}."
        raise ValueError(msg)
    roles, own_refusals = _admit_roles(selected_roles, loaded_runs, task=task)
    _close_roles(loaded_runs, [role for role in _SELECTION_ROLES if role not in roles])  # no session holds a refused role
    refused = {**(refused_roles or {}), **own_refusals}
    if not roles:
        msg = "No requested Evaluation artifact role is available across every selected run."
        if refused:
            msg += " " + "; ".join(f"{role}: {reason}" for role, reason in refused.items())
        raise ValueError(msg)

    # Runs shown alike (one label, or one directory leaf) keep their own frames: the first separating run fact tells them apart.
    display_labels = analysis.presentation.display_labels.unique_display_labels(
        tuple(_display_label(selection, loaded) for (selection, _path), loaded in zip(normalized_selections, loaded_runs, strict=True)),
        tuple(
            (loaded.scientific_run_name, loaded.storage_alias, str(loaded.run_dir), "" if step is None else step.folder_name)
            for loaded, (_run_dir, step) in zip(loaded_runs, run_keys, strict=True)
        ),
    )
    if len(display_labels) != len(set(display_labels)):
        msg = "Evaluation presentation labels must be unique."
        raise ValueError(msg)
    # A run selected by its path alone is labelled by its storage alias, which steady titles never name.
    unnamed_models = {label for (selection, _path), label in zip(normalized_selections, display_labels, strict=True) if selection.label is None}
    artifacts: dict[tuple[Path, EvaluationStep | None, ArtifactSelectionRole], LoadedEvaluationArtifact] = {
        (*key, role): _selected_artifact(loaded, role) for key, loaded in zip(run_keys, loaded_runs, strict=True) for role in roles
    }
    # Steady contexts name the session's tables; a transient panel reads its frames from its session alone.
    contexts = (
        ()
        if task == "transient_drying"
        else tuple(
            analysis.evaluation.panel.EvaluationContext(
                key=spec.key,
                label=spec.label,
                datasets={label: _steady_table(artifacts[(*key, spec.artifact_role)]) for label, key in zip(display_labels, run_keys, strict=True)},
            )
            for spec in context_specs
            if spec.artifact_role in roles
        )
    )

    panel: widgets.Widget | None = None
    session: EvaluationSession | TransientEvaluationSession
    if task == "transient_drying":
        session = analysis.evaluation.transient_session.TransientEvaluationSession(
            {
                _frame_name(display_label, role): _transient_input(artifacts[(*key, role)])
                for display_label, key in zip(display_labels, run_keys, strict=True)
                for role in roles
            }
        )
    else:
        frames = {f"{run_dir}:{role}": _steady_table(artifact) for (run_dir, _step, role), artifact in artifacts.items()}
        session = analysis.evaluation.session.EvaluationSession(frames)
    try:
        if task == "transient_drying":
            transient_session = cast("TransientEvaluationSession", session)
            if selection_state is not None:
                ordered_cases = _transient_selection_case_ids(
                    transient_session,
                    display_labels=display_labels,
                    roles=roles,
                    single_model=len(loaded_runs) == 1,
                )
                inputs = tuple(_transient_input(artifact) for artifact in artifacts.values())
                summaries = tuple(
                    summary
                    for envelope in inputs
                    if isinstance(envelope.source, analysis.evaluation.transient_artifact.TransientSequenceArtifactIndex)
                    for summary in envelope.source.summaries
                )
                protocols = cast(
                    "tuple[EvaluationProtocol, ...]",
                    tuple(dict.fromkeys(summary.mode for summary in summaries)),
                )
                horizons = tuple(dict.fromkeys(summary.requested_horizon for summary in summaries))
                fields = analysis.evaluation.presentation.transient_display_fields(envelope.table for envelope in inputs)
                selection_state.bind_capabilities(
                    analysis.evaluation.selection.EvaluationViewCapabilities(
                        task="transient_drying",
                        channels=tuple(field.key for field in fields),
                        case_ids=ordered_cases,
                        protocols=protocols,
                        horizons=horizons,
                    )
                )
            panel = analysis.evaluation.panel.build_transient_panel(
                session=transient_session,
                sections=sections,
                comparison=len(loaded_runs) > 1,
                training_histories=_lazy_transient_histories(loaded_runs=loaded_runs, display_labels=display_labels),
                selection_state=selection_state,
                widths=widths,
                refused_roles=refused,
                # Titles name a run by the label its caller gave (the workspace's short label), never by a storage alias.
                frame_runs={
                    _frame_name(label, role): analysis.evaluation.panel.FrameRun(label, named=selection.label is not None)
                    for (selection, _path), label in zip(normalized_selections, display_labels, strict=True)
                    for role in roles
                },
            )
        elif len(loaded_runs) == 1:
            if selection_state is not None:
                _bind_steady_capabilities(selection_state, artifacts)
            panel = analysis.evaluation.panel.build_single_model_panel(
                session=cast("EvaluationSession", session),
                contexts=contexts,
                sections=sections,
                selection_state=selection_state,
                widths=widths,
                unnamed_models=unnamed_models,
            )
        else:
            if selection_state is not None:
                _bind_steady_capabilities(selection_state, artifacts)
            panel = analysis.evaluation.panel.build_comparison_panel(
                session=cast("EvaluationSession", session),
                contexts=contexts,
                sections=sections,
                selection_state=selection_state,
                widths=widths,
                refused_roles=refused,
                unnamed_models=unnamed_models,
            )
        report = tuple(
            _report_row(prepared, artifact_roles=roles, display_label=display_label)
            for prepared, display_label in zip(prepared_runs, display_labels, strict=True)
        )
    except BaseException:  # an interrupt too: the caller then closes the roles
        _dispose(panel, session.close)
        raise
    return PreparedEvaluationWorkflow(
        prepared_runs=prepared_runs,
        task=task,
        session=session,
        contexts=contexts,
        panel=panel,
        report=report,
        summary_text="",
        refused_roles=MappingProxyType(refused),
    )


def _workflow_summary(workflow: PreparedEvaluationWorkflow) -> str:
    """Build concise plain Evaluation preparation evidence for notebook display."""
    roles = ", ".join(workflow.report[0]["artifact_roles"])
    rows = [
        f"- {row['display_label']}: scientific run {row['scientific_run_name']}; "
        f"checkpoint {row['selected_checkpoint_role']}; actions {row['artifact_actions']}"
        for row in workflow.report
    ]
    header = (
        f"Evaluation workspace summary\n\nTask: {workflow.task}\nSelected runs: {len(workflow.prepared_runs)}\nArtifact roles: {roles}\n\nRuns:\n"
    )
    return header + "\n".join(rows)


def _validated_expected_task(expected_task: str) -> str:
    """Return one supported task expectation before artifact preparation starts."""
    if expected_task not in {"steady_flow", "transient_drying"}:
        msg = f"Evaluation workspace expected_task is unsupported: {expected_task!r}."
        raise ValueError(msg)
    return expected_task


def _default_context_specs() -> tuple[EvaluationContextSpec, ...]:
    """Return the ID, the optional material-OOD and parameter-OOD and the validation notebook contexts."""
    return (
        EvaluationContextSpec("id", "ID", "id"),
        EvaluationContextSpec("material_ood", "Material OOD", "material_ood"),
        EvaluationContextSpec("parameter_ood", "Parameter OOD", "parameter_ood"),
        EvaluationContextSpec("validation", "Validation", "validation"),
    )


def _with_expected_task(workflow: PreparedEvaluationWorkflow, *, expected_task: str) -> PreparedEvaluationWorkflow:
    """Bind one notebook workspace to its expected saved task; on a mismatch or any failure, dispose its panel and close it."""
    if workflow.task != expected_task:
        _dispose(workflow.panel, workflow.close)
        msg = f"Evaluation workspace expected task {expected_task!r}, got {workflow.task!r}."
        raise ValueError(msg)
    try:
        summary_text = _workflow_summary(workflow)
    except BaseException:
        _dispose(workflow.panel, workflow.close)
        raise
    return replace(workflow, summary_text=summary_text)


def _dispose(panel: widgets.Widget | None, close: Callable[[], None]) -> None:
    """Close an assembled panel, whose views and callbacks read the session, then the session (``close``) whatever happens."""
    try:
        if panel is not None:
            analysis.evaluation.panel.close_panel(panel)
    finally:
        close()


def prepare_single_model_evaluation_workspace(
    run_dir: Path | str,
    *,
    label: str | None = None,
    evaluation_step: EvaluationStep | None = None,
    expected_task: str = "transient_drying",
    artifact_roles: tuple[ArtifactSelectionRole, ...] | None = None,
    sections: Sequence[str] | str = "all",
    selection_state: EvaluationSelectionState | None = None,
    widths: WidthScope | None = None,
) -> PreparedEvaluationWorkflow:
    """Prepare one notebook-facing Evaluation workspace with task-owned contexts at the run's evaluated step (``EvaluationRunSelection``)."""
    task = _validated_expected_task(expected_task)
    workflow = prepare_evaluation_workflow(
        (
            EvaluationRunSelection(
                run_dir=run_dir,
                label=label,
                evaluation_step=evaluation_step,
            ),
        ),
        _default_context_specs(),
        artifact_roles=artifact_roles,
        sections=sections,
        selection_state=selection_state,
        widths=widths,
    )
    return _with_expected_task(workflow, expected_task=task)


def prepare_model_comparison_evaluation_workspace(
    run_dirs: Sequence[Path | str],
    *,
    labels: Sequence[str | None] | None = None,
    evaluation_steps: Sequence[EvaluationStep | None] | None = None,
    expected_task: str = "transient_drying",
    artifact_roles: tuple[ArtifactSelectionRole, ...] | None = None,
    sections: Sequence[str] | str = "all",
    selection_state: EvaluationSelectionState | None = None,
    widths: WidthScope | None = None,
    refused_roles: Mapping[str, str] | None = None,
) -> PreparedEvaluationWorkflow:
    """
    Prepare an ordered multi-run notebook workspace with task-owned contexts; see ``prepare_evaluation_workflow`` for the roles.

    ``evaluation_steps`` gives each run's evaluated step in order (``EvaluationRunSelection``); one run may appear at several.
    """
    task = _validated_expected_task(expected_task)
    if isinstance(run_dirs, (str, bytes)) or not isinstance(run_dirs, Sequence) or len(run_dirs) < _MINIMUM_COMPARISON_RUNS:
        msg = "Model-comparison Evaluation workspace requires at least two ordered run paths."
        raise ValueError(msg)
    if isinstance(labels, (str, bytes)):
        msg = "Model-comparison labels must be an ordered sequence or None."
        raise TypeError(msg)
    resolved_labels = (None,) * len(run_dirs) if labels is None else tuple(labels)
    steps = (None,) * len(run_dirs) if evaluation_steps is None else tuple(evaluation_steps)
    if len(resolved_labels) != len(run_dirs) or len(steps) != len(run_dirs):
        msg = "Model-comparison labels and evaluated steps must match the ordered run-path count."
        raise ValueError(msg)
    selections = tuple(
        EvaluationRunSelection(run_dir=run_dir, label=label, evaluation_step=step)
        for run_dir, label, step in zip(run_dirs, resolved_labels, steps, strict=True)
    )
    workflow = prepare_evaluation_workflow(
        selections,
        _default_context_specs(),
        artifact_roles=artifact_roles,
        sections=sections,
        selection_state=selection_state,
        widths=widths,
        refused_roles=refused_roles,
    )
    return _with_expected_task(workflow, expected_task=task)
