"""Prepare portable evaluation sessions and panels from concise run selections.

Responsibilities:
  - Normalize explicit current run paths and optional presentation labels; runs labelled alike are told apart by their
    first separating run name, directory leaf, path or evaluated step
  - Load the selected roles read-only at each selection's evaluated step and refuse an artifact that records another step or
    step mode; a missing or incompatible role is refused with its exact artifact command
  - Admit each requested role on its own and report every refused role with its reason
  - Compose session-owned role contexts for single-run or comparison panels
  - Admit a matched B or A1 without an eligible checkpoint into the A0/A1/B comparison from its finished run
  - Return concise lifecycle, checkpoint, artifact, and device reporting
  - Give the transient panel a lazy loader of each loaded stage's training history, read only when its view opens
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
  - A closed workflow releases its cached matched-compute table and refuses to build it again
  - Steady contexts hold the session's typed tables; a transient session receives each role's table beside its sequence source

This module does NOT:
  - Admit runs, reconstruct models, generate or rebuild payloads, or publish artifacts; held-out roles are evaluated
    only by the explicit artifact call
  - Choose datasets, roles, labels, sections, or devices for users
  - Contact tracking services or mutate run lifecycle evidence
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

import pandas as pd

from src import analysis, common, experiments
from src.analysis.presentation import analysis_compute as compute
from src.experiments import experiments_matched_budget as matched_budget
from src.learning.training import learning_training_budget as stage_budget
from src.learning.transient import learning_transient_handoff as transient_handoff

if TYPE_CHECKING:
    import ipywidgets as widgets

    from src.analysis.artifacts.analysis_artifact_plan import EvaluationStep
    from src.analysis.artifacts.analysis_artifact_service import PreparedRunArtifacts
    from src.analysis.evaluation.evaluation_artifact_loader import LoadedEvaluationArtifact, LoadedRunArtifacts
    from src.analysis.evaluation.evaluation_panel import EvaluationContext
    from src.analysis.evaluation.evaluation_run_discovery import StageHistory
    from src.analysis.evaluation.evaluation_selection import EvaluationProtocol, EvaluationSelectionState
    from src.analysis.evaluation.evaluation_session import EvaluationSession
    from src.analysis.evaluation.evaluation_tables import MatchedPerformanceTable, SteadyTable, TransientEvaluationInput
    from src.analysis.evaluation.evaluation_transient_comparison import LineageComparison
    from src.analysis.evaluation.evaluation_transient_session import TransientEvaluationSession
    from src.analysis.presentation.analysis_compute import AnalysisComputePreference
    from src.analysis.ui.analysis_ui_notebook import WidthScope

ArtifactSelectionRole = Literal["id", "material_ood", "parameter_ood", "validation"]
_SELECTION_ROLES: tuple[ArtifactSelectionRole, ...] = ("id", "material_ood", "parameter_ood", "validation")
_TRAINING_COMPARISON_ARM_COUNT = 3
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
    artifact_roots : Mapping | None, optional
        Explicit scoped transient roots by role.
    evaluation_step : EvaluationStep | None, optional
        Evaluated model step and step mode of a transient run, as discovery lists it; every loaded artifact must record
        exactly this step. None reads a transient run's only trained step and is refused for a run trained on several.

    """

    run_dir: Path | str
    label: str | None = None
    artifact_roots: Mapping[ArtifactSelectionRole, Path | str] | None = None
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


@dataclass(eq=False, slots=True)
class _MatchedPerformanceLoader:
    """Build the matched-compute table of a transient comparison once, when first requested, without opening sequence payloads."""

    session: TransientEvaluationSession
    loaded_runs: Sequence[LoadedRunArtifacts]
    display_labels: Sequence[str]
    lineage: LineageComparison
    table: MatchedPerformanceTable | None = None
    closed: bool = False

    def __call__(self) -> MatchedPerformanceTable | None:
        """Return the table, built from the session's ID summaries on the first request; a closed loader refuses."""
        if self.closed:
            msg = "The matched-compute performance of a closed Evaluation workflow is released; prepare the workflow again."
            raise RuntimeError(msg)
        if self.table is None:
            self.table = _transient_performance_frame(
                self.session, loaded_runs=self.loaded_runs, display_labels=self.display_labels, lineage=self.lineage
            )
        return self.table

    def close(self) -> None:
        """Drop the cached table and refuse every later request."""
        self.table, self.closed = None, True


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
    transient_lineage: LineageComparison | None = None
    matched_stage_unavailable_reason: str | None = None
    refused_roles: Mapping[str, str] = MappingProxyType({})
    _transient_performance_loader: _MatchedPerformanceLoader | None = None

    @property
    def transient_performance(self) -> MatchedPerformanceTable | None:
        """Load and cache matched-compute performance only when explicitly requested; a closed workflow refuses."""
        if self._transient_performance_loader is None:
            return None
        return self._transient_performance_loader()

    def close(self) -> None:
        """Release the cached matched-compute table and all session-owned case and numerical state."""
        if self._transient_performance_loader is not None:
            self._transient_performance_loader.close()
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
        roots = {} if selection.artifact_roots is None else dict(selection.artifact_roots)
        if set(roots).difference(_SELECTION_ROLES):
            msg = f"run_selections[{position}].artifact_roots contains an unsupported role."
            raise ValueError(msg)
        normalized.append(
            (
                selection,
                Path(selection.run_dir).expanduser().resolve(),
            )
        )
    return tuple(normalized)


def _unsuccessful(run_dir: Path) -> bool:
    """Return whether a selected run ended without an eligible checkpoint (lifecycle ``unsuccessful``)."""
    if not common.paths.resolve_run_summary_path(run_dir).is_file():
        return False
    return experiments.run.read_run_summary(run_dir).get("status") == "unsuccessful"


def _normalized_context_specs(
    context_specs: Sequence[EvaluationContextSpec],
    *,
    artifact_roles: tuple[ArtifactSelectionRole, ...],
) -> tuple[EvaluationContextSpec, ...]:
    """Validate ordered context declarations and retain selected roles."""
    if isinstance(context_specs, (str, bytes)) or not isinstance(context_specs, Sequence) or not context_specs:
        msg = "context_specs must be a non-empty ordered sequence."
        raise TypeError(msg)
    normalized: list[EvaluationContextSpec] = []
    for position, spec in enumerate(context_specs):
        if not isinstance(spec, EvaluationContextSpec):
            msg = f"context_specs[{position}] must be an EvaluationContextSpec."
            raise TypeError(msg)
        if not spec.key.strip() or not spec.label.strip():
            msg = f"context_specs[{position}] requires non-blank key and label text."
            raise ValueError(msg)
        if spec.artifact_role in artifact_roles:
            normalized.append(spec)
    if not normalized:
        msg = "No evaluation context selects one of the requested artifact roles."
        raise ValueError(msg)
    keys = tuple(spec.key for spec in normalized)
    labels = tuple(spec.label for spec in normalized)
    if len(keys) != len(set(keys)) or len(labels) != len(set(labels)):
        msg = "Selected evaluation context keys and labels must each be unique."
        raise ValueError(msg)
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
    """Return the shown name of one run's transient session frame of one role (``FNO · B · seed 9 · Material OOD``): its one builder."""
    return f"{display_label} · {analysis.presentation.display_labels.evaluation_role_display_label(role)}"


def _required_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    """Return one required mapping from admitted transient provenance."""
    if not isinstance(value, Mapping):
        msg = f"{label} must be a mapping."
        raise TypeError(msg)
    return value


def _required_text(value: Any, *, label: str) -> str:
    """Return one required non-empty identity string."""
    if not isinstance(value, str) or not value:
        msg = f"{label} must be non-empty text."
        raise TypeError(msg)
    return value


def _required_nonnegative_int(value: Any, *, label: str) -> int:
    """Return one exact non-negative persisted counter."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"{label} must be one non-negative integer."
        raise TypeError(msg)
    return value


def _lineage_of(loaded: LoadedRunArtifacts) -> Mapping[str, Any]:
    """Return one run's persisted transient lineage from its ID artifact."""
    provenance = _required_mapping(_selected_artifact(loaded, "id").table.metadata.artifact_provenance, label="transient artifact provenance")
    return _required_mapping(provenance.get("lineage"), label="transient lineage")


def _transient_input(artifact: LoadedEvaluationArtifact) -> TransientEvaluationInput:
    """Return the transient envelope (table and sequence source) of one admitted transient role."""
    if not isinstance(artifact.data, analysis.evaluation.tables.TransientEvaluationInput):
        msg = "Transient comparison requires an admitted transient artifact."
        raise TypeError(msg)
    return artifact.data


def _matched_receipt(loaded: LoadedRunArtifacts) -> dict[str, Any] | None:
    """Return the validated B receipt a matched B or A1 artifact carries, or ``None`` for A0."""
    matched = _required_mapping(_lineage_of(loaded).get("matched_compute_manifest"), label="transient matched-compute manifest")
    evidence = matched.get("b_train_budget_receipt")
    return None if evidence is None else matched_budget.validate_b_receipt(dict(_required_mapping(evidence, label="B train budget receipt")))


def _transient_arm_evidence(loaded: LoadedRunArtifacts) -> Any:
    """Extract one strict training-arm comparison record from admitted ID evidence."""
    envelope = _transient_input(_selected_artifact(loaded, "id"))
    provenance = _required_mapping(envelope.table.metadata.artifact_provenance, label="transient artifact provenance")
    lineage = _required_mapping(provenance.get("lineage"), label="transient lineage")
    stage = _required_mapping(lineage.get("stage_identity"), label="transient stage identity")
    arm_id = _required_text(stage.get("comparison_arm"), label="transient comparison arm")
    arm = {"a0": "A0", "a1": "A1", "b": "B"}.get(arm_id)
    if arm is None:
        msg = f"Unsupported transient comparison arm {arm_id!r}."
        raise ValueError(msg)
    source = envelope.source
    if isinstance(source, tuple) and source:
        identity_evidence = source[0].identity
    elif isinstance(source, analysis.evaluation.transient_artifact.TransientSequenceArtifactIndex) and source.summaries:
        identity_evidence = source.summaries[0].identity
    else:
        msg = "Transient comparison requires admitted sequence evidence."
        raise TypeError(msg)
    identity = _required_mapping(identity_evidence, label="transient sequence identity")
    parent = _required_mapping(lineage.get("parent_checkpoint"), label="transient parent checkpoint")
    dataset = _required_mapping(provenance.get("dataset"), label="transient Dataset provenance")
    scaling = _required_mapping(identity.get("scaling_identity"), label="transient scaling identity")
    matched = _required_mapping(lineage.get("matched_compute_manifest"), label="transient matched-compute manifest")
    controller = _required_mapping(matched.get("actual"), label="transient terminal controller")
    budget = _required_mapping(matched.get("budget"), label="transient terminal budget")
    clock_kind = _required_text(budget.get("unit"), label="transient budget unit")
    receipt = _matched_receipt(loaded)
    if arm != "A0" and receipt is None:
        msg = "B/A1 lineage comparison requires the validated immutable matched_a1_b B budget receipt."
        raise ValueError(msg)
    expected_controller = {
        "A0": ("A0", "stage_a_teacher_forcing", "units"),
        "A1": ("A1", "stage_a_teacher_forcing", "supervised_transitions"),
        "B": ("B", "stage_b_self_fed", "supervised_transitions"),
    }[arm]
    observed_controller = (
        controller.get("arm"),
        controller.get("stage"),
        clock_kind,
    )
    if observed_controller != expected_controller or stage.get("stage") not in ({"b"} if arm == "B" else {"a"}):
        msg = f"{arm} terminal controller identity is incompatible."
        raise ValueError(msg)
    best_epoch = _required_nonnegative_int(
        controller.get("best_within_budget_epoch"),
        label=f"{arm} best-within-budget epoch",
    )
    try:
        terminal_budget = stage_budget.StageBudget(**stage_budget.validate_state(budget))
    except (TypeError, ValueError) as error:
        msg = f"{arm} budget state is invalid: {error}"
        raise ValueError(msg) from error
    # B's end comes from its receipt, the comparison's one source of it; A0 and A1 report their own training outcome.
    outcome = (
        {"status": receipt["b_status"], "budget_progress": receipt["b_budget_progress"], "eligible_points": receipt["b_eligible_points"]}
        if arm == "B" and receipt is not None
        else _required_mapping(matched.get("training_outcome"), label="transient training outcome")
    )
    if (not terminal_budget.complete and outcome.get("status") != "diverged") or loaded.selected_checkpoint_epoch != best_epoch + 1:
        msg = f"{arm} selected checkpoint does not match its best-within-budget evidence of a completed or diverged stage."
        raise ValueError(msg)
    total, spent = float(terminal_budget.total), terminal_budget.spent
    best_checkpoint_id = f"{loaded.selected_checkpoint_sha256}@epoch={loaded.selected_checkpoint_epoch}"
    if receipt is None:
        planned = 0.0
        actual = 0.0
        overrun = 0.0
    else:
        run = _required_mapping(provenance.get("run"), label="transient run provenance")
        parent_experiment = _required_mapping(run.get("parent_experiment"), label="matched parent experiment provenance")
        parent_experiment_sha256 = _required_text(parent_experiment.get("parent_identity_sha256"), label="matched parent experiment identity")
        if (
            parent_experiment.get("kind") != "grouped"
            or parent_experiment_sha256 != receipt["parent_identity_sha256"]
            or matched.get("parent_experiment_sha256") != parent_experiment_sha256
            or parent.get("source_run_name") != receipt["a0_run_name"]
        ):
            msg = "Matched B/A1 receipt contradicts the common A0 parent experiment."
            raise ValueError(msg)
        planned, actual = total, spent
        if (
            arm == "B" and (actual != receipt["supervised_transitions"] or loaded.selected_checkpoint_sha256 != receipt["best_checkpoint_sha256"])
        ) or (
            arm == "A1" and (planned != receipt["supervised_transitions"] or controller.get("matched_receipt_sha256") != receipt["receipt_sha256"])
        ):
            msg = f"{arm} committed budget contradicts the immutable B receipt."
            raise ValueError(msg)
        overrun = actual - planned
    comparison = analysis.evaluation.transient_comparison
    return comparison.TrainingArmEvidence(
        arm=arm,
        parent_id=common.serialization.canonical_json_sha256(parent),
        architecture_id=common.serialization.canonical_json_sha256(
            {
                "kind": identity.get("model_kind"),
                "parameters": identity.get("model_parameters"),
            }
        ),
        dataset_id=common.serialization.canonical_json_sha256(
            {
                "name": dataset.get("name"),
                "source_dataset_ids": dataset.get("source_dataset_ids"),
            }
        ),
        split_id=common.serialization.canonical_json_sha256(
            _required_mapping(envelope.table.metadata.physical_split, label="transient physical split")
        ),
        model_inputs_id=common.serialization.canonical_json_sha256(_required_mapping(identity.get("model_inputs"), label="transient model inputs")),
        scaling_id=_required_text(scaling.get("semantic_digest"), label="transient scaling digest"),
        boundary_representation_id=_required_text(
            identity.get("boundary_representation"),
            label="transient boundary representation",
        ),
        strategy=_required_text(lineage.get("training_strategy"), label="transient training strategy"),
        planned_post_handoff_compute=planned,
        actual_post_handoff_compute=actual,
        safe_boundary_overrun=overrun,
        clock_kind=clock_kind,
        budget_complete=terminal_budget.complete,
        training_status=_required_text(outcome.get("status"), label=f"{arm} training outcome status"),
        budget_progress=float(outcome["budget_progress"]),
        eligible_points=_required_nonnegative_int(outcome.get("eligible_points"), label=f"{arm} eligible points"),
        best_within_budget_checkpoint_id=best_checkpoint_id,
        parent_experiment_sha256=(
            _required_text(matched.get("parent_experiment_sha256"), label="matched parent experiment identity")
            if matched.get("parent_experiment_sha256") is not None
            else None
        ),
        receipt_sha256=(str(receipt["receipt_sha256"]) if receipt is not None else None),
        a0_handoff_sha256=str(receipt["a0_handoff_sha256"]) if receipt is not None else _own_handoff_sha256(loaded.run_dir),
    )


def _own_handoff_sha256(run_dir: Path) -> str | None:
    """Return the digest of the handoff manifest an A0 published for its B and A1, or ``None`` without one."""
    manifest = run_dir / transient_handoff.HANDOFF_DIRECTORY / "manifest.json"
    return common.serialization.file_sha256(manifest) if manifest.is_file() and not manifest.is_symlink() else None


def _role_membership(artifact: LoadedEvaluationArtifact) -> Any:
    """Extract the exact source Datasets and case membership both tasks persist in one admitted artifact's provenance."""
    provenance = _required_mapping(artifact.table.metadata.artifact_provenance, label="artifact provenance")
    dataset = _required_mapping(provenance.get("dataset"), label="artifact Dataset provenance")
    return analysis.evaluation.transient_comparison.SharedRoleMembership(
        dataset_name=_required_text(dataset.get("name"), label="artifact Dataset name"),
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


def _receipt_arm(receipt: Mapping[str, Any]) -> Any:
    """Return B without an eligible checkpoint as its receipt records its end: no artifact, no result."""
    return analysis.evaluation.transient_comparison.UnavailableArm(
        arm="B",
        training_status=str(receipt["b_status"]),
        budget_progress=float(receipt["b_budget_progress"]),
        eligible_points=int(receipt["b_eligible_points"]),
        receipt_sha256=str(receipt["receipt_sha256"]),
        a0_handoff_sha256=str(receipt["a0_handoff_sha256"]),
    )


def _unavailable_arm(run_dir: Path) -> tuple[Any, dict[str, Any]]:
    """
    Return a matched B or A1 without an eligible checkpoint, from its validated finished run, and its receipt.

    The run has no artifact; its end comes from its admitted terminal summary
    (``experiments.run.validate_finished_run``), B's from its receipt, the one source of B's end.
    A B's receipt must be the one its admitted end builds (``build_b_receipt``), so a receipt
    copied from another B is refused; an A1's receipt is bound by its terminal controller
    during that admission.
    """
    finished = experiments.run.validate_finished_run(run_dir)
    protocol = finished["config"]["training"].get("matched_a1_b")
    role = None if protocol is None else protocol["role"]
    if finished["summary"]["status"] != "unsuccessful" or role not in {"a1", "b"}:
        msg = f"Only a matched B or A1 without an eligible checkpoint enters a comparison without artifacts: {run_dir}"
        raise ValueError(msg)
    source = run_dir / matched_budget.RECEIPT_NAME
    if source.is_symlink() or not source.is_file():
        msg = f"Matched {role.upper()} without artifacts lacks its B budget receipt: {source}"
        raise FileNotFoundError(msg)
    receipt = matched_budget.validate_b_receipt(json.loads(source.read_text(encoding="utf-8")))
    if role == "b":
        expected = matched_budget.build_b_receipt(
            parent_identity_sha256=receipt["parent_identity_sha256"],
            a0_handoff_sha256=receipt["a0_handoff_sha256"],
            b_config=finished["config"],
            finished_b=finished,
        )
        if expected != receipt:
            msg = f"The B budget receipt in {run_dir} is not the receipt of this B's admitted end."
            raise ValueError(msg)
        return _receipt_arm(receipt), receipt
    outcome = finished["summary"]["training_outcome"]
    arm = analysis.evaluation.transient_comparison.UnavailableArm(
        arm="A1",
        training_status=str(outcome["status"]),
        budget_progress=float(outcome["budget_progress"]),
        eligible_points=int(outcome["eligible_points"]),
        receipt_sha256=str(receipt["receipt_sha256"]),
        a0_handoff_sha256=str(receipt["a0_handoff_sha256"]),
    )
    return arm, receipt


def _transient_lineage(loaded_runs: Sequence[LoadedRunArtifacts], *, unavailable_runs: Sequence[Path] = ()) -> tuple[Any | None, str | None]:
    """
    Return an admitted A0/A1/B lineage comparison or the reason none applies.

    A selection that is not one A0/A1/B set of shared immutable lineage has no
    matched stage (reason string). Malformed arm evidence, and contradictory
    evidence of a set that does share its lineage, fail closed. A matched B or A1
    without an eligible checkpoint has no artifact: it enters from its finished run
    (``unavailable_runs``), and an absent B from the receipt of A1, when the receipt
    records no eligible checkpoint of B.
    """
    arm_ids = [
        _required_mapping(_lineage_of(loaded).get("stage_identity"), label="transient stage identity").get("comparison_arm") for loaded in loaded_runs
    ]
    unavailable = [_unavailable_arm(Path(run_dir)) for run_dir in unavailable_runs]
    names = sorted([*(str(arm_id).upper() for arm_id in arm_ids), *(arm.arm for arm, _receipt in unavailable)])
    if names not in (["A0", "A1", "B"], ["A0", "A1"]) or "a0" not in arm_ids:
        return None, "the selected runs are not one A0, A1 and B training-stage set (B may be absent only without an eligible checkpoint)"
    by_name: dict[str, Any] = {arm.arm: arm for arm in (_transient_arm_evidence(loaded) for loaded in loaded_runs)}
    by_name.update({arm.arm: arm for arm, _receipt in unavailable})
    if "B" not in by_name:
        # A B without an eligible checkpoint enters from the receipt its A1 trained on.
        receipts = [*(_matched_receipt(loaded) for loaded in loaded_runs), *(receipt for arm, receipt in unavailable if arm.arm == "A1")]
        receipt = next(receipt for receipt in receipts if receipt is not None)
        if receipt["best_checkpoint_sha256"] is not None:
            return None, "a matched training-stage comparison needs B's run unless B has no eligible checkpoint"
        by_name["B"] = _receipt_arm(receipt)
    comparison = analysis.evaluation.transient_comparison
    mismatch = comparison.matched_lineage_mismatch(a0=by_name["A0"], a1=by_name["A1"], b=by_name["B"])
    if mismatch is not None:
        return None, mismatch
    return comparison.validate_matched_a1_b_lineage_comparison(a0=by_name["A0"], a1=by_name["A1"], b=by_name["B"]), None


def _transient_performance_frame(
    session: TransientEvaluationSession,
    *,
    loaded_runs: Sequence[LoadedRunArtifacts],
    display_labels: Sequence[str],
    lineage: LineageComparison | None,
) -> MatchedPerformanceTable | None:
    """Attach factual arm and compute evidence to every transient ID summary row, the lineage's comparisons in its record."""
    if lineage is None:
        return None
    summaries = session.dataset_dataframe()
    frames: list[pd.DataFrame] = []
    for loaded, display_label in zip(loaded_runs, display_labels, strict=True):
        evidence = _transient_arm_evidence(loaded)
        # A row without records (a rolling horizon the material never reaches) has no error to set against compute.
        selected = summaries.loc[(summaries["frame"] == _frame_name(display_label, "id")) & (summaries["contributing_record_count"] > 0)].copy()
        if selected.empty:
            msg = f"Transient comparison lacks ID summaries for {display_label!r}."
            raise RuntimeError(msg)
        selected["comparison_arm"] = evidence.arm
        selected["training_strategy"] = evidence.strategy
        selected["planned_post_handoff_compute"] = evidence.planned_post_handoff_compute
        selected["optimizer_device_compute"] = evidence.actual_post_handoff_compute
        selected["training_compute"] = evidence.actual_post_handoff_compute
        selected["safe_boundary_overrun"] = evidence.safe_boundary_overrun
        selected["compute_clock"] = evidence.clock_kind
        selected["training_status"] = evidence.training_status
        selected["checkpoint_role"] = "stage_a_handoff" if evidence.arm == "A0" else "best_within_budget"
        selected["checkpoint_identity"] = evidence.best_within_budget_checkpoint_id
        frames.append(selected)
    metadata = analysis.evaluation.tables.MatchedPerformanceMetadata(
        primary_comparison=lineage.primary_comparison, separate_comparison=lineage.separate_comparison
    )
    return analysis.presentation.tables.AnalysisTable(pd.concat(frames, ignore_index=True), metadata)


def _lazy_transient_histories(
    *, loaded_runs: Sequence[LoadedRunArtifacts], display_labels: Sequence[str]
) -> Callable[[], Mapping[str, StageHistory]]:
    """
    Return a loader of every loaded stage's training history by display label, which opens no run before it is called.

    Nothing is kept: every call reads each stage again under its run lease, bound to the selected checkpoint digest the loaded
    artifact records, so a replaced run raises ``RuntimeError`` instead of showing an old or foreign history. A transient stage
    whose history is missing or refused fails the run's admission with ``RunLifecycleError``; the loader lets that through.
    """

    def load() -> Mapping[str, StageHistory]:
        return {
            label: analysis.evaluation.run_discovery.stage_history(loaded.run_dir, expected_checkpoint_sha256=loaded.selected_checkpoint_sha256)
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
    evaluation_compute_device: str | AnalysisComputePreference = "auto",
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
    requested_device = (
        evaluation_compute_device.requested if isinstance(evaluation_compute_device, compute.AnalysisComputePreference) else evaluation_compute_device
    )
    compute.admit_analysis_request(requested_device)
    selected = _normalized_selections(run_selections)
    # A run that ended without an eligible checkpoint has no artifact; it enters only the matched comparison.
    unavailable_runs = tuple(path for _selection, path in selected if _unsuccessful(path))
    normalized_selections = tuple(item for item in selected if item[1] not in unavailable_runs)
    if not normalized_selections:
        msg = "An Evaluation workflow needs at least one selected run with artifacts."
        raise ValueError(msg)
    requested_roles = None if artifact_roles is None else tuple(artifact_roles)
    loading: list[PreparedRunArtifacts] = []
    try:
        for selection, path in normalized_selections:
            loading.append(
                analysis.artifacts.service.load_prepared_run_artifacts(
                    path,
                    artifact_roles=requested_roles,
                    artifact_root_overrides=selection.artifact_roots,
                    time_step_h=None if selection.evaluation_step is None else selection.evaluation_step.time_step_h,
                )
            )
        return _prepare_loaded_workflow(
            tuple(loading),
            normalized_selections,
            context_specs,
            requested_roles=requested_roles,
            unavailable_runs=unavailable_runs,
            evaluation_compute_device=evaluation_compute_device,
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
    unavailable_runs: tuple[Path, ...],
    evaluation_compute_device: str | AnalysisComputePreference,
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
    if unavailable_runs and task != "transient_drying":
        msg = "Only a matched transient comparison admits a selected run without an eligible checkpoint."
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
    specs = _normalized_context_specs(context_specs, artifact_roles=roles)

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
            for spec in specs
        )
    )

    transient_performance_loader: _MatchedPerformanceLoader | None = None
    lineage: LineageComparison | None = None
    matched_stage_unavailable_reason: str | None = None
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
            # The lineage comparison is read from the ID artifacts: without an admitted ID role it has none.
            lineage, matched_stage_unavailable_reason = (
                _transient_lineage(loaded_runs, unavailable_runs=unavailable_runs)
                if "id" in roles
                else (None, "the controlled stage evidence is read from the ID role, which is not admitted for the selected runs")
            )
            if lineage is not None:
                transient_performance_loader = _MatchedPerformanceLoader(transient_session, loaded_runs, display_labels, lineage)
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
                channel_resolution = analysis.evaluation.presentation.transient_channel_resolution(tuple(envelope.table for envelope in inputs))
                selection_state.bind_capabilities(
                    analysis.evaluation.selection.EvaluationViewCapabilities(
                        task="transient_drying",
                        channels=channel_resolution.keys,
                        case_ids=ordered_cases,
                        protocols=protocols,
                        horizons=horizons,
                    )
                )
            panel = analysis.evaluation.panel.build_transient_panel(
                session=transient_session,
                sections=sections,
                comparison=len(loaded_runs) > 1,
                training_performance=transient_performance_loader,
                training_lineage=lineage,
                training_histories=_lazy_transient_histories(loaded_runs=loaded_runs, display_labels=display_labels),
                matched_stage_unavailable_reason=matched_stage_unavailable_reason,
                selection_state=selection_state,
                evaluation_compute_device=evaluation_compute_device,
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
        transient_lineage=lineage,
        matched_stage_unavailable_reason=matched_stage_unavailable_reason,
        refused_roles=MappingProxyType(refused),
        _transient_performance_loader=transient_performance_loader,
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
    artifact_roots: Mapping[ArtifactSelectionRole, Path | str] | None = None,
    evaluation_compute_device: str | AnalysisComputePreference = "auto",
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
                artifact_roots=artifact_roots,
                evaluation_step=evaluation_step,
            ),
        ),
        _default_context_specs(),
        artifact_roles=artifact_roles,
        evaluation_compute_device=evaluation_compute_device,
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
    evaluation_compute_device: str | AnalysisComputePreference = "auto",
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
        evaluation_compute_device=evaluation_compute_device,
        sections=sections,
        selection_state=selection_state,
        widths=widths,
        refused_roles=refused_roles,
    )
    return _with_expected_task(workflow, expected_task=task)
