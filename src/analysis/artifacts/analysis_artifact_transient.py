"""Generate and validate transient sequence artifacts through current project owners.

Responsibilities:
  - Reopen the parts of a shared artifact role plan and enforce their saved identity and complete-case membership
  - Generate bounded case inference, metric and timing evidence through maintained owners
  - Cross-check each whole stored Dataset case against its canonical Generation case on the Evaluation grid: every
    regular state and time, the clock and exact stop, the schedule nodes, T_amb, the static and scalar conditioning
  - Record the extent B's and C's completed model calls reached; compare drying and full-pipeline clocks with COMSOL
    only when that extent is the last stored regular time, keeping the measured clocks either way
  - Delegate sequence staging and validate canonical or explicit selected-case artifacts
  - Bind role-level prediction-validity evidence to exact role membership
  - Stamp the running analysis producer and resume a partial stage only under the analysis code and on the timing
    hardware that started it, never on an unknown CPU model
  - On request, run condition C per case (the drying surrogate on the airflow a steady run predicts) and record its
    paired C/A, C/B and B/A errors, the upstream airflow error and the full-pipeline timing of paired cases
  - Admit C evidence only bound to the saved autonomous B records, and its timing lines, at resume as at admission,
    only as recomputed from the validated component clocks under the case's C status

Design principles:
  - Saved membership order and training identity bind every artifact role
  - Training and Evaluation spatial representations remain explicit
  - Scoped subsets never claim complete canonical publication eligibility
  - C never uses COMSOL airflow and B never predicted airflow; a case C cannot run is excluded with its reason, B unaffected
  - The airflow run is bound by its recorded identity, never its folder; its directory is only a runtime locator

This module does NOT:
  - Implement models, scaling or alternative Dataset storage readers
  - Publish the final run-owned target or contact tracking services
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from src import common, datasets, domain, experiments, learning
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract
from src.analysis.evaluation import evaluation_transient_artifact as sequence_artifact
from src.analysis.evaluation import evaluation_transient_metrics as transient_metrics
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.analysis.evaluation import evaluation_transient_timing as transient_timing
from src.analysis.evaluation import evaluation_transient_validity as transient_validity
from src.datasets.packages import dataset_packages_generated_batch as generated_batch
from src.experiments import experiments_matched_budget as matched_budget
from src.experiments import experiments_run_identity as run_identity
from src.generation.runtime import generation_runtime_node as runtime_node
from src.learning.transient import learning_transient_handoff as transient_handoff

from . import analysis_artifact_contracts as contracts
from . import analysis_artifact_performance as artifact_performance
from . import analysis_artifact_plan as artifact_plan
from . import analysis_artifact_timing as artifact_timing

if TYPE_CHECKING:
    from src.datasets.runtime.dataset_runtime_transient import TransientPhysicalDataset
    from src.learning.inference.learning_inference import SteadyModelContext
    from src.learning.learning_device import DeviceResolution

_TIMING_REPETITIONS = 3
_RESUME_EVIDENCE_SCHEMA_KIND = "evaluation_transient_resume_case"
# Per-case component evidence the generator writes next to its timing report; resume and role admission both require exactly these fields.
_COMPONENT_TEXT_FIELDS = ("model_clock", "wall_clock")
_COMPONENT_MAPPING_FIELDS = (
    "generation",
    "timing_case",
    "prediction_validity",
    "diagnostic_benchmark",
    "airflow_model",
    "drying_model",
    "surrogate_pipeline",
)
_COMPONENT_EVIDENCE_FIELDS = frozenset({"dataset_materialization_seconds", *_COMPONENT_TEXT_FIELDS, *_COMPONENT_MAPPING_FIELDS})
_CANONICAL_COMPLETION_CONTEXT_FIELDS = frozenset(
    {
        "final_bulk_moisture_wb",
        "target_moisture_wb",
    }
)
# The drying benchmark's warm-up count, so the airflow and drying components are warmed alike.
_AIRFLOW_WARMUP_PASSES = 1
_PIPELINE_CONDITIONS = ("A_comsol_reference", "B_drying_on_comsol_airflow", "C_drying_on_airflow_no")
_PIPELINE_CASE_FIELDS = frozenset({"status", "reason", "airflow_relative_l2", "statistics"})
_PIPELINE_STATISTICS = frozenset({"c_vs_a", "c_vs_b", "b_vs_a"})
_PIPELINE_COMPOSITION = "per repetition: warmed steady forward plus warmed prepared drying rollout wall on the predicted airflow"
# The airflow and full-pipeline timing lines with their reasons in a build without an airflow run.
_PIPELINE_TIMING_REASONS = {
    "airflow_no_model_seconds": "compatible_airflow_model_not_selected",
    "surrogate_pipeline_end_to_end_seconds": "complete_airflow_to_drying_pipeline_not_selected",
}
# Why a complete rollout is not compared with COMSOL: its chain ends before the last stored regular time COMSOL solved to.
_SHORT_CHAIN_REASON = "model_rollout_ends_before_last_stored_regular_time"
# The cold and warmed clock fields of the airflow and full-pipeline components, the inputs of a paired case's timing lines.
_PIPELINE_COMPONENT_CLOCKS = {
    "airflow_model": ("cold_model_seconds", "warmed_model_seconds"),
    "surrogate_pipeline": ("c_cold_prepared_rollout_wall_seconds", "c_warmed_prepared_rollout_wall_seconds"),
}
# The extent C's benchmark calls reached, kept in its available component; its COMSOL ratios need the last stored regular time.
_C_SUPPORT_FIELDS = ("represented_extent_h", "last_regular_time_h", "full_support")


@dataclass(frozen=True, slots=True)
class AirflowRequest:
    """The steady run whose predicted airflow drives condition C: its recorded identity and its directory, a locator only."""

    run_dir: Path
    identity: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _PipelineCaseRun:
    """Condition C of one case: its persisted evidence, the airflow and C benchmark behind its timing, its work and the extent C reached."""

    evidence: Mapping[str, Any]
    airflow: learning.inference.airflow.CaseAirflow | None
    benchmark: rollout.TransientRolloutBenchmark | None
    forward_calls: int
    timed_forward_calls: int
    model_seconds: float
    support: Mapping[str, Any] | None = None


def resolve_airflow_request(run_dir: Path | str) -> AirflowRequest:
    """
    Admit the steady run whose predicted airflow drives condition C, by its recorded identity.

    Raises
    ------
    ValueError
        If the directory is not a completed steady_flow run ("C requested but unavailable").

    """
    path = Path(run_dir).expanduser().resolve()
    try:
        identity = learning.inference.context.steady_run_identity(experiments.run.validate_evaluable_run(path))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        message = f"C requested but unavailable: --airflow-run-dir {path} is not a completed steady_flow run: {error}"
        raise ValueError(message) from error
    return AirflowRequest(run_dir=path, identity=identity)


def describe_airflow_mismatch(recorded: object, airflow: AirflowRequest | None) -> str | None:
    """
    Return how a result's recorded airflow run differs from this request's, both absent included, or None when equal.

    Callers refuse an unpublished stage on any difference; the text names both runs and the remedy of repeating the
    recorded run's ``--airflow-run-dir`` (none for B only).
    """
    requested = None if airflow is None else dict(airflow.identity)
    if recorded == requested:
        return None

    def label(identity: object) -> str:
        name = identity.get("name") if isinstance(identity, Mapping) else identity
        return "no airflow run (B only)" if identity is None else f"airflow run {name!r}"

    return f"records {label(recorded)}, but this request names {label(requested)}; repeat the recorded run's --airflow-run-dir (none for B only)"


def _generation_target_completion(completion: Mapping[str, Any]) -> dict[str, Any]:
    """Project Generation-owned target evidence from one canonical case record."""
    return {field: value for field, value in completion.items() if field not in _CANONICAL_COMPLETION_CONTEXT_FIELDS}


def _process_diagnostic_policy() -> dict[str, Any]:
    """Return the immutable process-diagnostic availability and reduction policy."""
    return {
        "bulk_moisture": {
            "available": True,
            "cell_weighting": transient_metrics.BULK_MOISTURE_CELL_WEIGHTING,
            "invalid_state_policy": transient_metrics.BULK_MOISTURE_INVALID_POLICY,
        },
        "temperature_plausibility_range_kelvin": list(transient_metrics.TEMPERATURE_PLAUSIBILITY_RANGE_K),
        "stability_increment_growth_factor": transient_metrics.STABILITY_GROWTH_FACTOR,
        "mass_balance": {
            "available": False,
            "reason": "sequence_artifact_lacks_gas_water_storage_and_boundary_mass_flux_series",
        },
    }


def _reject_trial(completed: Mapping[str, Any]) -> None:
    """Refuse Optuna trial evidence through the shared artifact refusal of both tasks."""
    contracts.refuse_optuna_trial(completed.get("config"), label=f"Run {completed.get('scientific_run_name')}")


def _require_completed_transient(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Require already-admitted completed transient-run evidence without reopening files."""
    config = value.get("config")
    if not isinstance(config, Mapping) or config.get("task") != "transient_drying":
        message = "Transient artifact generation requires admitted completed transient_drying evidence."
        raise RuntimeError(message)
    _reject_trial(value)
    return value


def _completed_transient(run_dir: Path | str) -> dict[str, Any]:
    """Admit one completed transient run and reject static bundles."""
    completed = experiments.run.validate_completed_run(run_dir)
    _require_completed_transient(completed)
    return completed


def load_transient_artifact_plan(run_dir: Path | str, *, time_step_h: float | None = None) -> artifact_plan.ArtifactPlan:
    """Admit a completed transient run and return its artifact role plan at the evaluated step, by default its only trained step."""
    path = Path(run_dir).expanduser().resolve()
    return artifact_plan.artifact_plan_from_completed(_completed_transient(path), run_dir=path, time_step_h=time_step_h)


def select_transient_role_cases(
    role: artifact_plan.ArtifactRolePlan,
    case_ids: Sequence[str],
) -> artifact_plan.ArtifactRolePlan:
    """Return one saved-order role subset for disposable scoped generation."""
    selected = tuple(case_ids)
    if not selected or any(not isinstance(case_id, str) or not case_id for case_id in selected) or len(selected) != len(set(selected)):
        message = "Scoped transient case IDs must be unique non-empty strings."
        raise ValueError(message)
    available = {case_id for source_case_ids in role.case_ids_by_source for case_id in source_case_ids}
    missing = tuple(case_id for case_id in selected if case_id not in available)
    if missing:
        message = f"Scoped transient cases are absent from saved {role.dataset_role} membership: {missing}."
        raise ValueError(message)
    requested = set(selected)
    groups = tuple(tuple(case_id for case_id in source_case_ids if case_id in requested) for source_case_ids in role.case_ids_by_source)
    return replace(role, case_ids_by_source=groups)


def _training_spatial_representation(
    completed: Mapping[str, Any],
) -> datasets.contracts.grid.SpatialRepresentation:
    """Reconcile the resolved Training stride, the admitted split's spatial view and the fitted scaling shape."""
    _require_completed_transient(completed)
    config = cast("Mapping[str, Any]", completed["config"])
    data = config.get("data")
    normalizer_state = completed.get("normalizer_state")
    if not isinstance(data, Mapping) or not isinstance(normalizer_state, Mapping):
        message = "Transient artifact grid preflight requires config and scaling evidence."
        raise TypeError(message)
    stride = datasets.contracts.grid.validate_spatial_stride(data["spatial_stride"])
    split = datasets.preprocessing.splits.admit_split(completed["split_indices"])
    view = cast("Mapping[str, Any]", split.extension)["spatial_view"]
    if view["spatial_stride"] != stride:
        message = "Resolved Training stride contradicts the admitted split spatial view."
        raise ValueError(message)
    representation = datasets.contracts.grid.resolve_spatial_representation((view["canonical_ny"], view["canonical_nx"]), stride)
    represented_shape = (view["effective_ny"], view["effective_nx"])
    scaling_shape = datasets.preprocessing.normalization.TrainScaling.from_state_dict(normalizer_state).spatial_shape
    if representation.represented_shape != represented_shape or scaling_shape != represented_shape:
        message = "Training-grid shape contradicts the split spatial view or the fitted scaling shape."
        raise ValueError(message)
    return representation


def resolve_transient_artifact_spatial_representations(
    completed: Mapping[str, Any],
) -> tuple[
    datasets.contracts.grid.SpatialRepresentation,
    datasets.contracts.grid.SpatialRepresentation,
]:
    """Resolve the authoritative Training grid and the full canonical Evaluation grid."""
    training = _training_spatial_representation(completed)
    return training, sequence_artifact.full_grid_representation(training.source_shape)


def load_role_datasets(
    role: artifact_plan.ArtifactRolePlan,
    *,
    storage_root: Path,
    spatial_representation: datasets.contracts.grid.SpatialRepresentation,
    time_step_h: float,
    saved_role: artifact_plan.ArtifactRolePlan | None = None,
) -> tuple[TransientPhysicalDataset, ...]:
    """
    Open each package's stored cases, check it against its saved split part, select its cases and admit them at the step.

    ``saved_role`` is the complete saved role of a scoped ``role`` subset; each package is checked against its full
    saved membership, never against the subset. Cases are assembled from their stored clocks, so the view serves stored
    cases only; a saved case without one transition at the evaluated step refuses the role, naming the cases.
    """
    loaded: list[TransientPhysicalDataset] = []
    for dataset_id, expected_identity, saved_case_ids, case_ids in zip(
        role.source_dataset_ids,
        role.source_identities,
        (role if saved_role is None else saved_role).case_ids_by_source,
        role.case_ids_by_source,
        strict=True,
    ):
        if not case_ids:
            continue
        request = datasets.runtime.factory.DatasetRequest(
            dataset_id=dataset_id,
            dataset_view="transient_drying",
            transient_sampling=datasets.contracts.transient.EVALUATION_SAMPLING,
            storage_root=storage_root,
            spatial_stride=spatial_representation.spatial_stride,
        )
        candidate = datasets.runtime.factory.create_dataset(request)
        if not isinstance(candidate, datasets.runtime.transient.TransientPhysicalDataset):
            message = "Transient artifact Dataset factory returned a non-transient runtime."
            raise TypeError(message)
        # The full package is checked before selection, so a drifted Dataset is refused like a steady one.
        try:
            datasets.preprocessing.splits.require_source_identity(candidate, expected_identity, role=role.split_role, case_ids=saved_case_ids)
            selected = datasets.runtime.transient.select_transient_cases(candidate, case_ids)
        except BaseException:
            candidate.close()
            raise
        if selected.spatial_representation() != spatial_representation:
            selected.close()
            message = f"Current package {dataset_id!r} cannot materialize the requested exact Evaluation grid."
            raise RuntimeError(message)
        if selected.stored_case_ids != case_ids:
            selected.close()
            message = f"Current package {dataset_id!r} contradicts saved complete-case membership."
            raise RuntimeError(message)
        records = {str(record["package_case_id"]): record for record in selected.payload["cases"]}
        interval = selected.stored_interval_h
        counts = {case_id: int(records[case_id]["stored_state_count"]) for case_id in case_ids}
        if short := [case_id for case_id, count in counts.items() if not domain.time_axis.RegularClock(interval, count).chains(time_step_h)]:
            selected.close()
            message = f"Saved {role.dataset_role} cases of {dataset_id!r} end before one model step of {time_step_h} h: {short}."
            raise ValueError(message)
        loaded.append(selected)
    return tuple(loaded)


@dataclass(frozen=True, slots=True)
class TransientCaseMaterialization:
    """Bind one selected stored case to its Dataset and the evaluated step it is assembled at."""

    dataset: TransientPhysicalDataset
    package_case_id: str
    case_record: Mapping[str, Any]
    evaluation_step: artifact_plan.EvaluationStep
    material_family: str
    pt_identity: str


def case_materialization_specs(
    sources: Sequence[TransientPhysicalDataset],
    *,
    evaluation_step: artifact_plan.EvaluationStep,
) -> tuple[TransientCaseMaterialization, ...]:
    """Build exact selected stored-case plans without reading numerical payloads."""
    result: list[TransientCaseMaterialization] = []
    for dataset in sources:
        case_records = {str(case_record["package_case_id"]): case_record for case_record in dataset.payload["cases"]}
        pt_identity = common.serialization.canonical_json_sha256(
            datasets.packages.transient_shards.load_transient_shard_receipt(
                dataset.dataset_id,
                storage_root=dataset.source_root,
                validation_depth="evidence",
            )
        )
        for package_case_id in dataset.stored_case_ids:
            case_record = case_records[package_case_id]
            material = case_record.get("material_family")
            if not isinstance(material, str) or not material:
                message = f"Transient package case {package_case_id!r} lacks material_family."
                raise TypeError(message)
            result.append(
                TransientCaseMaterialization(
                    dataset=dataset,
                    package_case_id=package_case_id,
                    case_record=case_record,
                    evaluation_step=evaluation_step,
                    material_family=material,
                    pt_identity=pt_identity,
                )
            )
    if not result:
        message = "Saved transient artifact membership selected no complete cases."
        raise RuntimeError(message)
    return tuple(result)


def materialize_case(
    spec: TransientCaseMaterialization,
    *,
    dataset_role: sequence_artifact.DatasetRole,
) -> tuple[str, Mapping[str, Any], datasets.contracts.transient.StoredTransientCase, rollout.TransientEvaluationCase, str]:
    """Read one selected stored case and assemble it on the zero-offset chain of its evaluated step; the stored case is returned too."""
    materialization_started = perf_counter()
    stored = spec.dataset.read_stored_case(spec.package_case_id)
    materialization_seconds = perf_counter() - materialization_started
    case = rollout.assemble_transient_evaluation_case(
        stored,
        time_step_h=spec.evaluation_step.time_step_h,
        step_mode=spec.evaluation_step.step_mode,
        dataset_role=dataset_role,
        metadata={
            "material_family": spec.material_family,
            "source_batch_id": spec.case_record.get("source_batch_id"),
            "dataset_materialization_seconds": materialization_seconds,
        },
    )
    return spec.package_case_id, spec.case_record, stored, case, spec.pt_identity


def canonical_case_evidence(
    dataset_case: datasets.contracts.transient.StoredTransientCase,
    *,
    package_case_id: str,
    case_record: Mapping[str, Any],
    generation_sources: Mapping[str, Any],
    spatial_representation: datasets.contracts.grid.SpatialRepresentation | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Cross-check one stored Dataset case against its canonical Generation case, independently of the evaluated step.

    Every stored regular state and time, the clock and exact stop, the schedule nodes, ``T_amb`` and the static and scalar
    conditioning must agree on the Evaluation grid, so no evaluated chain hides a difference between its positions.
    """
    admitted = generation_sources.get(package_case_id)
    if admitted is None:
        message = f"Transient package case lacks its exact admitted Source identity: {package_case_id!r}."
        raise ValueError(message)
    source = admitted.source_identity
    if (
        case_record.get("source_hdf5_sha256") != source["case_hdf5_sha256"]
        or case_record.get("case_input_id") != source["case_input_id"]
        or case_record.get("simulation_case_id") != source["simulation_case_id"]
        or case_record.get("source_batch_id") != source["source_batch_id"]
        or case_record.get("source_relative_path") != source["case_hdf5_relative"]
    ):
        message = f"Transient package case contradicts its admitted Source identity: {package_case_id!r}."
        raise ValueError(message)
    task = domain.tasks.registry.get_task("transient_drying")
    canonical = generated_batch.interpret_admitted_transient_source_case(admitted, task=task)
    stored = cast("datasets.contracts.transient.StoredTransientCase", canonical["stored_case"])
    representation = spatial_representation
    if representation is None:
        representation = datasets.contracts.grid.resolve_spatial_representation(cast("tuple[int, int]", stored.states.shape[-2:]), 1)
    if stored.states.shape[-2:] != representation.source_shape or stored.static.shape[-2:] != representation.source_shape:
        message = f"Canonical Generation grid contradicts artifact source-grid identity for {package_case_id!r}."
        raise RuntimeError(message)

    def crop(values: np.ndarray | None) -> np.ndarray:
        """Return values on the Evaluation grid, an absent exact-stop state as an empty array."""
        if values is None:
            return np.empty(0)
        return np.take(np.take(values, representation.y_indices, axis=-2), representation.x_indices, axis=-1)

    def clock(case: datasets.contracts.transient.StoredTransientCase) -> np.ndarray:
        return np.asarray((case.stored_interval_h, case.clock.extent_h, np.nan if case.exact_stop_time is None else case.exact_stop_time))

    def schedule_nodes(case: datasets.contracts.transient.StoredTransientCase) -> np.ndarray:
        return np.column_stack((case.schedule.times_h, case.schedule.values))

    exact_stop = np.empty(0) if dataset_case.exact_stop_state is None else dataset_case.exact_stop_state
    comparisons = (
        (clock(stored), clock(dataset_case), "stored clock and exact stop"),
        (stored.state_time, dataset_case.state_time, "stored regular times"),
        (crop(stored.states), dataset_case.states, "stored regular states"),
        (crop(stored.exact_stop_state), exact_stop, "exact-stop state"),
        (schedule_nodes(stored), schedule_nodes(dataset_case), "inlet schedule nodes"),
        (np.asarray(stored.T_amb), np.asarray(dataset_case.T_amb), "ambient temperature"),
        (crop(stored.static), dataset_case.static, "static conditioning"),
        (np.asarray(stored.scalars), np.asarray(dataset_case.scalars), "material scalars"),
    )
    for observed, expected, label in comparisons:
        if observed.shape != expected.shape or not np.allclose(observed, expected, rtol=0.0, atol=2.0e-5, equal_nan=True):
            message = f"Transient Dataset and canonical Generation {label} disagree for {package_case_id!r}."
            raise RuntimeError(message)
    return canonical, canonical["runtime"]


def _matched_budget_receipt(completed: Mapping[str, Any], parent: Mapping[str, Any]) -> dict[str, Any]:
    """Bind a matched B/A1 leaf to the immutable B receipt and common A0 manifest."""
    config = cast("Mapping[str, Any]", completed["config"])
    run_dir = cast("Path", completed["run_dir"])
    training = cast("Mapping[str, Any]", config["training"])
    protocol = cast("Mapping[str, Any]", training["matched_a1_b"])
    parent_evidence = _parent_experiment_evidence(completed)
    if parent_evidence["kind"] != "grouped":
        msg = "Matched branch artifact requires its validated grouped parent experiment."
        raise ValueError(msg)
    record_path = run_dir.parent / "experiment.json"
    if record_path.is_symlink() or not record_path.is_file():
        msg = "Matched branch parent experiment record is absent or unsafe."
        raise FileNotFoundError(msg)
    output_root = common.paths.resolve_config_output_root(config, run_dir)
    located = run_identity.load_readonly_transient_experiment_record(record_path, experiments_root=output_root)
    record = located["record"]
    if record.get("topology") != "a0_to_b_and_a1":
        msg = "Matched branch artifact requires the declared A0 matched-branch topology."
        raise ValueError(msg)
    children = cast("Mapping[str, Mapping[str, Any]]", record["children"])
    child_paths = {
        role: run_identity.resolve_readonly_experiment_child(record, child, marker=record_path, output_root=output_root)
        for role, child in children.items()
    }
    a0_run = child_paths["stage_a0"]
    b_run = child_paths["stage_b"]
    manifest_path = a0_run / transient_handoff.HANDOFF_DIRECTORY / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        msg = "Matched branch common A0 handoff manifest is absent or unsafe."
        raise FileNotFoundError(msg)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_run_name") != parent.get("source_run_name") or manifest.get("files", {}).get("checkpoint", {}).get(
        "sha256"
    ) != parent.get("source_checkpoint_sha256"):
        msg = "Matched branch teacher identity contradicts the common A0 handoff manifest."
        raise ValueError(msg)
    receipt = matched_budget.load_b_receipt(
        b_run / matched_budget.RECEIPT_NAME,
        parent_identity_sha256=str(record["parent_identity_sha256"]),
        a0_handoff_sha256=common.serialization.file_sha256(manifest_path),
        b_run_name=str(children["stage_b"]["run_name"]),
    )
    arm = training["comparison_arm"]
    expected_child_path = child_paths["stage_b" if arm == "b" else "stage_a1"]
    if run_dir.resolve() != expected_child_path or receipt["a0_run_name"] != children["stage_a0"]["run_name"]:
        msg = "Matched branch receipt does not bind the selected parent child and A0 source."
        raise ValueError(msg)
    if arm == "a1":
        local = matched_budget.load_b_receipt(
            run_dir / matched_budget.RECEIPT_NAME,
            parent_identity_sha256=str(record["parent_identity_sha256"]),
            a0_handoff_sha256=common.serialization.file_sha256(manifest_path),
            b_run_name=str(children["stage_b"]["run_name"]),
        )
        if local != receipt:
            msg = "Companion local matched budget receipt differs from immutable B source."
            raise ValueError(msg)
    if (
        receipt["dataset_identity"] != run_identity.dataset_identity_evidence(config)
        or receipt["model_inputs"] != config["model_inputs"]
        or receipt["temporal_conditioning"] != config["temporal"]["temporal_conditioning"]
        or receipt["spatial_stride"] != config["data"]["spatial_stride"]
        or receipt["time_steps_h"] != config["data"]["time_steps_h"]
        or receipt["model"] != config["model"]
        or receipt["objective"] != config["evaluation"]["objective"]
        or receipt["initialization"] != protocol["initialization"]
    ):
        msg = "Matched branch receipt contradicts saved scientific configuration."
        raise ValueError(msg)
    if arm == "b" and receipt["best_checkpoint_sha256"] != completed["selected_checkpoint_sha256"]:
        msg = "B receipt selected checkpoint differs from artifact checkpoint."
        raise ValueError(msg)
    return receipt


def _lineage(completed: Mapping[str, Any]) -> dict[str, Any]:
    """Project immutable Training strategy, handoff, curriculum, and compute evidence."""
    config = completed.get("config")
    summary = completed.get("summary")
    last_checkpoint = completed.get("last_checkpoint")
    if not isinstance(config, Mapping) or not isinstance(summary, Mapping) or not isinstance(last_checkpoint, Mapping):
        message = "Completed transient lineage requires admitted config, summary, and last checkpoint."
        raise TypeError(message)
    training = config.get("training")
    adapter_state = last_checkpoint.get("adapter_state_dict")
    if not isinstance(training, Mapping) or not isinstance(adapter_state, Mapping):
        message = "Completed transient lineage lacks Training or adapter evidence."
        raise TypeError(message)
    checkpoint_controller = adapter_state.get("controller")
    terminal_controller = summary.get("terminal_controller")
    # Only Stage B draws rollout horizons, so only a B records a terminal curriculum.
    terminal_curriculum = summary.get("terminal_curriculum")
    if (
        not isinstance(checkpoint_controller, Mapping)
        or not isinstance(terminal_controller, Mapping)
        or (training.get("stage") == "b") != isinstance(terminal_curriculum, Mapping)
    ):
        message = "Completed transient summary lacks terminal controller evidence, or curriculum evidence is not exactly Stage B's."
        raise TypeError(message)
    stage = training.get("stage")
    arm = training.get("comparison_arm")
    expected_arm = {"a0": "A0", "a1": "A1", "b": "B"}
    if stage not in {"a", "b"} or arm not in expected_arm or checkpoint_controller.get("arm") != expected_arm[arm]:
        message = "Completed transient stage/comparison arm identity is unsupported or contradictory."
        raise ValueError(message)
    matched = training.get("matched_a1_b")
    if matched is not None and (not isinstance(matched, Mapping) or matched.get("role") != arm):
        msg = "Completed matched branch role contradicts its comparison arm."
        raise ValueError(msg)
    if arm == "a1" and matched is None:
        msg = "A1 lineage requires its explicitly selected matched_a1_b protocol."
        raise ValueError(msg)
    teacher_handoff = checkpoint_controller.get("teacher_handoff")
    if arm == "a0":
        if teacher_handoff is not None:
            message = "A0 lineage must not consume a teacher handoff."
            raise ValueError(message)
        task = experiments.config.loader.validate_resolved_task_contract(config)
        scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(cast("Mapping[str, Any]", completed["normalizer_state"]))
        model = cast("Mapping[str, Any]", config["model"])
        parent = {
            "source_run_name": completed["scientific_run_name"],
            "source_checkpoint_sha256": completed["selected_checkpoint_sha256"],
            "source_scaling_sha256": completed["normalizer_sha256"],
            "task_contract_sha256": task.contract_digest,
            "tensorizer_sha256": common.serialization.canonical_json_sha256(scaling.preprocessing["tensorizer"]),
            "model_kind": model["kind"],
        }
    else:
        if not isinstance(teacher_handoff, Mapping):
            message = "A1 and B lineage require checkpoint-persisted teacher-handoff identity."
            raise TypeError(message)
        parent = dict(teacher_handoff)
    strategy = "rollout" if arm == "b" else "teacher_forced_matched_supervised_transitions" if arm == "a1" else "stage_a_teacher_forced"
    # The last checkpoint's budget is authoritative; validate_completed_run already required the summary to equal it.
    budget = learning.training.budget.StageBudget(**learning.training.budget.validate_state(last_checkpoint["budget_state_dict"]))
    # validate_completed_run admitted the outcome; a diverged stage ends before its budget with its best eligible checkpoint.
    outcome = cast("Mapping[str, Any]", summary["training_outcome"])
    if (not budget.complete and outcome["status"] != "diverged") or budget.unit != ("units" if arm == "a0" else "supervised_transitions"):
        msg = "Completed transient lineage requires A0's unit budget or B/A1's supervised-transition budget, complete unless the stage diverged."
        raise ValueError(msg)
    manifest: dict[str, Any] = {
        "planned": None if matched is None else dict(matched),
        "actual": dict(terminal_controller),
        "budget": budget.state_dict(),
        "training_outcome": dict(outcome),
    }
    if matched is not None:
        if arm == "a0":
            parent_evidence = _parent_experiment_evidence(completed)
            if parent_evidence["kind"] != "independent":
                msg = "Matched A0 requires its exact shared A0 content identity."
                raise ValueError(msg)
            manifest["a0_semantic_config_sha256"] = parent_evidence["semantic_config_sha256"]
        else:
            receipt = _matched_budget_receipt(completed, parent)
            planned = budget.total
            actual = budget.supervised_transitions
            if (arm == "b" and actual != receipt["supervised_transitions"]) or (
                arm == "a1"
                and (planned != receipt["supervised_transitions"] or checkpoint_controller.get("matched_receipt_sha256") != receipt["receipt_sha256"])
            ):
                msg = "Matched branch terminal budget contradicts the immutable B receipt."
                raise ValueError(msg)
            manifest["parent_experiment_sha256"] = receipt["parent_identity_sha256"]
            manifest["b_train_budget_receipt"] = receipt
    return {
        "stage_identity": {"stage": stage, "comparison_arm": arm},
        "training_strategy": strategy,
        "curriculum_identity": dict(terminal_curriculum) if isinstance(terminal_curriculum, Mapping) else None,
        "parent_checkpoint": parent,
        "stage_a_handoff": parent,
        "matched_compute_manifest": manifest,
    }


def _qualified_case_membership(
    *,
    planned: Sequence[tuple[str, str]],
    produced: Sequence[Mapping[str, Any]] | None = None,
) -> frozenset[tuple[str, str]]:
    """Require exact material-qualified produced cases before metric serialization."""

    def admit_pairs(
        values: Sequence[tuple[str, str]],
        *,
        label: str,
    ) -> frozenset[tuple[str, str]]:
        if any(not isinstance(case_id, str) or not case_id or not isinstance(material, str) or not material for case_id, material in values):
            message = f"Transient artifact {label} case membership must use non-empty qualified identities and materials."
            raise TypeError(message)
        admitted = frozenset(values)
        if len(admitted) != len(values):
            message = f"Transient artifact {label} case membership contains duplicate qualified identities."
            raise ValueError(message)
        return admitted

    expected = admit_pairs(planned, label="planned")
    if produced is None:
        return expected
    actual_values: list[tuple[str, str]] = []
    for identity in produced:
        if not isinstance(identity, Mapping):
            message = "Transient artifact produced case identity must be a mapping."
            raise TypeError(message)
        case_id = identity.get("case_id")
        material = identity.get("material_family")
        simulation = identity.get("simulation_identity")
        package_case_id = simulation.get("package_case_id") if isinstance(simulation, Mapping) else None
        if (
            not isinstance(case_id, str)
            or not case_id
            or not isinstance(package_case_id, str)
            or package_case_id != case_id
            or not isinstance(material, str)
            or not material
        ):
            message = "Transient artifact produced case lost its qualified Dataset package identity or material."
            raise ValueError(message)
        actual_values.append((package_case_id, material))
    actual = admit_pairs(actual_values, label="produced")
    if actual != expected:
        missing = sorted(expected.difference(actual))
        unexpected = sorted(actual.difference(expected))
        message = f"Transient artifact produced case membership contradicts its exact selected split: missing={missing}, unexpected={unexpected}."
        raise ValueError(message)
    return actual


def _case_dataset_identity(role: artifact_plan.ArtifactRolePlan, case_id: str) -> dict[str, Any]:
    """Derive one case's persisted Dataset identity from its owning saved split part; the producer and the role admission share it."""
    for dataset_id, source_identity, case_ids in zip(role.source_dataset_ids, role.source_identities, role.case_ids_by_source, strict=True):
        if case_id in case_ids:
            return {
                "artifact_dataset_name": role.dataset_name,
                "source_dataset_id": dataset_id,
                "saved_membership_digests": list(role.membership_digests),
                "source_index_digest": source_identity["index_digest"],
            }
    message = f"Case {case_id!r} is absent from saved {role.dataset_role} membership."
    raise ValueError(message)


def _base_identity(
    *,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
    case: rollout.TransientEvaluationCase,
    canonical: Mapping[str, Any],
    pt_identity: str,
    runtime_identity: Mapping[str, Any],
    spatial_representation: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the exact per-case sequence identity from completed owners."""
    config = cast("Mapping[str, Any]", completed["config"])
    task = experiments.config.loader.validate_resolved_task_contract(config)
    scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(cast("Mapping[str, Any]", completed["normalizer_state"]))
    model = config.get("model")
    if not isinstance(model, Mapping) or not isinstance(model.get("params"), Mapping):
        message = "Completed transient model identity is invalid."
        raise TypeError(message)
    lineage = _lineage(completed)
    source = canonical["source"]
    metadata = canonical["meta"]
    dataset_identity = _case_dataset_identity(role, case.case_id)
    return {
        "case_id": case.case_id,
        "dataset_identity": dataset_identity,
        "dataset_role": role.dataset_role,
        "evaluation_assignment": next(
            (dict(assignment) for assignment in role.evaluation_assignments if assignment["dataset_id"] == dataset_identity["source_dataset_id"]),
            None,
        ),
        "material_family": str(case.metadata["material_family"]),
        "simulation_identity": {
            "simulation_case_id": source["simulation_case_id"],
            "case_input_id": source["case_input_id"],
            "source_batch_id": case.metadata["source_batch_id"],
            "package_case_id": case.case_id,
            "generation_case_id": source["case_id"],
            "simulation_profile": metadata["simulation_profile"],
            "template_sha256": metadata["template_sha256"],
        },
        "model_kind": model["kind"],
        "model_parameters": dict(model["params"]),
        "nonnegative_water": model["nonnegative_water"],
        "checkpoint_identity": {
            "identity": dict(cast("Mapping[str, Any]", completed["checkpoint_identity"])),
            "best_checkpoint_sha256": completed["selected_checkpoint_sha256"],
            "best_checkpoint_epoch": completed["selected_checkpoint_epoch"],
        },
        "model_inputs": dict(config["model_inputs"]),
        "boundary_representation": datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.boundary_interval_representation,
        "scaling_identity": {
            "semantic_digest": scaling.digest,
            "normalizer_sha256": completed["normalizer_sha256"],
            "spatial_shape": list(scaling.spatial_shape),
            "horizon_hours": scaling.horizon,
            "tensorizer": scaling.preprocessing["tensorizer"],
        },
        "spatial_representation": dict(spatial_representation),
        "training_airflow_source": task.training_airflow_source,
        "inference_airflow_source": "comsol_reference",
        **lineage,
        "pt_payload_identity": pt_identity,
        "evaluation_config_identity": sequence_artifact.evaluation_protocol_identity(
            cast("Mapping[str, Any]", config["evaluation"]), evaluation_step=case.evaluation_step
        ),
        "timing_evidence_identity": common.serialization.canonical_json_sha256(runtime_identity),
        "evaluation_step": case.evaluation_step,
    }


def _timing_case(
    *,
    case_id: str,
    benchmark: rollout.TransientRolloutBenchmark,
    expected_model_calls: int,
    generation_timing: Mapping[str, Any],
    pt_identity: str,
    runtime_metadata: Mapping[str, Any],
    pipeline: _PipelineCaseRun | None = None,
    full_support: bool = True,
) -> transient_timing.TransientTimingCase:
    """
    Adapt only complete public rollout clocks plus stable Generation timing, and the clocks of condition C when it ran.

    A rollout whose chain ends before the last stored regular time covers less physical time than COMSOL solved, so its
    drying clocks are recorded unavailable instead of compared.
    """
    if (
        isinstance(expected_model_calls, bool)
        or not isinstance(expected_model_calls, int)
        or not 1 <= benchmark.model_calls_per_repetition <= expected_model_calls
    ):
        message = "Transient timing adaptation requires bounded factual model-call support."
        raise ValueError(message)
    complete_rollout = benchmark.model_calls_per_repetition == expected_model_calls and full_support
    repetitions: dict[str, tuple[float, ...]] = {}
    cold: dict[str, float] = {}
    if complete_rollout:
        repetitions["drying_no_prepared_rollout_wall_seconds"] = benchmark.warmed_prepared_rollout_wall_seconds
        cold["drying_no_prepared_rollout_wall_seconds"] = benchmark.cold_prepared_rollout_wall_seconds
    if complete_rollout and all(value > 0.0 for value in benchmark.warmed_model_seconds):
        repetitions["drying_no_rollout_model_seconds"] = benchmark.warmed_model_seconds
        if benchmark.cold_model_seconds > 0.0:
            cold["drying_no_rollout_model_seconds"] = benchmark.cold_model_seconds

    source_by_component = {
        "comsol_transient_drying_seconds": "transient_drying_solver_seconds",
        "comsol_scientific_solver_seconds": "scientific_solver_seconds",
        "comsol_stationary_airflow_seconds": "stationary_airflow_solver_seconds",
        "comsol_process_seconds": "comsol_process_seconds",
        "generation_compute_end_to_end_seconds": "generation_compute_end_to_end_seconds",
    }
    source_availability = generation_timing.get("component_timing_availability")
    availability = source_availability if isinstance(source_availability, Mapping) else {}
    unavailable = {
        component: "not_available_from_current_evidence" for component in transient_timing.TIMING_COMPONENTS if component not in repetitions
    }
    if not complete_rollout:
        stopped = benchmark.model_calls_per_repetition < expected_model_calls
        reason = "diagnostic_rollout_stopped_after_nonfinite_prediction" if stopped else _SHORT_CHAIN_REASON
        unavailable["drying_no_prepared_rollout_wall_seconds"] = reason
        unavailable["drying_no_rollout_model_seconds"] = reason
    for component, source in source_by_component.items():
        value = generation_timing.get(source)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and float(value) > 0.0:
            repetitions[component] = (float(value),)
            unavailable.pop(component, None)
        else:
            unavailable[component] = str(availability.get(source, f"{source}_unavailable"))
    if "drying_no_rollout_model_seconds" not in repetitions:
        unavailable.setdefault(
            "drying_no_rollout_model_seconds",
            "model_clock_resolution_did_not_produce_a_positive_duration",
        )
    pipeline_repetitions, pipeline_cold, pipeline_unavailable = _pipeline_timing(
        _pipeline_components(pipeline), None if pipeline is None else pipeline.evidence, case_id=case_id
    )
    repetitions.update(pipeline_repetitions)
    cold.update(pipeline_cold)
    for line in pipeline_repetitions:
        unavailable.pop(line)
    unavailable.update(pipeline_unavailable)

    processor = runtime_metadata.get("processor")
    cpu = str(processor) if isinstance(processor, str) and processor else "unknown"
    gpu_value = runtime_metadata.get("cuda_device_name")
    gpu = str(gpu_value) if isinstance(gpu_value, str) and gpu_value else None
    return transient_timing.TransientTimingCase(
        case_id=case_id,
        repetitions=repetitions,
        device=str(runtime_metadata["resolved_device"]),
        precision="float32",
        pt_payload_identity=pt_identity,
        warmup_passes=benchmark.warmup_passes,
        solver_hostname=str(generation_timing["solver_hostname"]),
        solver_requested_cores=int(generation_timing["solver_requested_cores"]),
        batch_size=1,
        cpu=cpu,
        gpu=gpu,
        software_versions={
            "python": str(runtime_metadata["python_version"]),
            "pytorch": str(runtime_metadata["pytorch_version"]),
            "numpy": str(np.__version__),
        },
        cold_timings=cold,
        unavailable_reasons=unavailable,
    )


def _represented_support(case: rollout.TransientEvaluationCase, model_calls: int) -> dict[str, Any]:
    """Return the time a rollout reached after its completed model calls and whether that is the last stored regular time."""
    extent = float(case.physical_times[model_calls])
    last_regular = float(case.last_regular_time_h)
    return {"represented_extent_h": extent, "last_regular_time_h": last_regular, "full_support": _reaches(extent, last_regular)}


def _reaches(extent_h: float, last_regular_time_h: float) -> bool:
    """Return whether a represented extent is the last stored regular time, the extent COMSOL solved."""
    return abs(last_regular_time_h - extent_h) <= domain.time_axis.TIME_TOLERANCE_H


def diagnostic_benchmark(case: rollout.TransientEvaluationCase, benchmark: rollout.TransientRolloutBenchmark) -> dict[str, Any]:
    """
    Return one rollout's timing evidence: its step and mode, model calls, cold and warm clocks and the extent its calls reached.

    ``full_support`` states whether the completed calls reach the last stored regular time, the extent COMSOL solved;
    only then are the drying clocks compared with COMSOL. The measured clocks are kept either way.
    """
    return {
        "time_step_h": case.time_step_h,
        "step_mode": case.step_mode,
        **_represented_support(case, benchmark.model_calls_per_repetition),
        "requested_model_calls_per_repetition": case.transition_count,
        "actual_model_calls_per_repetition": benchmark.model_calls_per_repetition,
        "complete_rollout": benchmark.model_calls_per_repetition == case.transition_count,
        "cold_model_seconds": benchmark.cold_model_seconds,
        "cold_prepared_rollout_wall_seconds": benchmark.cold_prepared_rollout_wall_seconds,
        "warmed_model_seconds": list(benchmark.warmed_model_seconds),
        "warmed_prepared_rollout_wall_seconds": list(benchmark.warmed_prepared_rollout_wall_seconds),
    }


def _finite_nonnegative(value: object) -> bool:
    """Return whether ``value`` is a finite non-negative real number (never a boolean): one duration or relative error."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(value)) and value >= 0


def _pipeline_timing(
    components: Mapping[str, Any],
    pipeline_case: Mapping[str, Any] | None,
    *,
    case_id: str,
) -> tuple[dict[str, tuple[float, ...]], dict[str, float], dict[str, str]]:
    """
    Derive one case's airflow and full-pipeline timing lines from its component evidence under its C status.

    The generator and both admissions (resume and role) share it. Only a paired case has the lines: the warmed and cold
    steady forward, and per repetition its sum with C's prepared-rollout wall, which compares with COMSOL only when C's
    calls reached the last stored regular time (otherwise that line is unavailable with the reason, the clocks are kept).
    Every other case of a C build has C's exclusion as their reason, a build without an airflow run its own reasons. A
    paired case's two components must be available exactly as the producer writes them, with one cold and
    ``_TIMING_REPETITIONS`` warmed finite non-negative durations each and C's reached extent, so that no invalid clock or
    support hides in a valid sum; otherwise the refusal names the case and the field.
    """
    if pipeline_case is None or pipeline_case["status"] != "paired":
        reasons = _PIPELINE_TIMING_REASONS if pipeline_case is None else dict.fromkeys(_PIPELINE_TIMING_REASONS, str(pipeline_case["reason"]))
        return {}, {}, dict(reasons)
    clocks: dict[str, tuple[float, tuple[float, ...]]] = {}
    for name, (cold_field, warmed_field) in _PIPELINE_COMPONENT_CLOCKS.items():
        component = components[name]
        cold, warmed = component.get(cold_field), component.get(warmed_field)
        support = {key: component.get(key) for key in _C_SUPPORT_FIELDS} if name == "surrogate_pipeline" else None
        if component.get("available") is not True or component != _available_component(name, cold, warmed, support=support):
            message = f"Transient case {case_id!r} {name} must be available with exactly the producer's fields."
            raise ValueError(message)
        for field, values, count in ((cold_field, [cold], 1), (warmed_field, warmed, _TIMING_REPETITIONS)):
            if not isinstance(values, list) or len(values) != count or not all(_finite_nonnegative(value) for value in values):
                message = f"Transient case {case_id!r} {name}.{field} must be {count} finite non-negative duration(s)."
                raise ValueError(message)
        clocks[name] = (float(cold), tuple(float(seconds) for seconds in warmed))
    support = components["surrogate_pipeline"]
    extent, last_regular = support["represented_extent_h"], support["last_regular_time_h"]
    if not (_finite_nonnegative(extent) and _finite_nonnegative(last_regular) and support["full_support"] is _reaches(extent, last_regular)):
        message = f"Transient case {case_id!r} surrogate_pipeline must state the extent C reached and whether it is the last regular time."
        raise ValueError(message)
    (cold_forward, forwards), (cold_wall, walls) = clocks["airflow_model"], clocks["surrogate_pipeline"]
    repetitions, cold_lines = {"airflow_no_model_seconds": forwards}, {"airflow_no_model_seconds": cold_forward}
    if not support["full_support"]:
        return repetitions, cold_lines, {"surrogate_pipeline_end_to_end_seconds": _SHORT_CHAIN_REASON}
    repetitions["surrogate_pipeline_end_to_end_seconds"] = tuple(forward + wall for forward, wall in zip(forwards, walls, strict=True))
    cold_lines["surrogate_pipeline_end_to_end_seconds"] = cold_forward + cold_wall
    return repetitions, cold_lines, {}


def _available_component(name: str, cold: object, warmed: object, *, support: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the available airflow or full-pipeline component with its clocks, and C's reached extent, exactly as the producer writes it."""
    fixed = (
        {"source": "steady_operator_forward_benchmark", "clock": "time.perf_counter between device synchronizations"}
        if name == "airflow_model"
        else {"composition": _PIPELINE_COMPOSITION, **dict(support or {})}
    )
    cold_field, warmed_field = _PIPELINE_COMPONENT_CLOCKS[name]
    return {"available": True, **fixed, cold_field: cold, warmed_field: warmed}


def _pipeline_components(pipeline: _PipelineCaseRun | None) -> dict[str, dict[str, Any]]:
    """Return the per-case component evidence of the airflow model and the full surrogate pipeline."""
    if pipeline is None:
        return {
            "airflow_model": {"available": False, "reason": _PIPELINE_TIMING_REASONS["airflow_no_model_seconds"]},
            "surrogate_pipeline": {"available": False, "reason": _PIPELINE_TIMING_REASONS["surrogate_pipeline_end_to_end_seconds"]},
        }
    airflow, benchmark = pipeline.airflow, pipeline.benchmark
    components: dict[str, dict[str, Any]] = {name: {"available": False, "reason": pipeline.evidence["reason"]} for name in _PIPELINE_COMPONENT_CLOCKS}
    if airflow is not None:
        components["airflow_model"] = _available_component("airflow_model", airflow.cold_model_seconds, list(airflow.warmed_model_seconds))
    if airflow is not None and benchmark is not None and pipeline.evidence["status"] == "paired":
        walls = list(benchmark.warmed_prepared_rollout_wall_seconds)
        cold = benchmark.cold_prepared_rollout_wall_seconds
        components["surrogate_pipeline"] = _available_component("surrogate_pipeline", cold, walls, support=pipeline.support)
    return components


def _load_airflow_model(airflow: AirflowRequest, device_resolution: DeviceResolution) -> SteadyModelContext:
    """Load the requested steady run on the build's device and require the identity the build was requested with."""
    try:
        steady = learning.inference.context.load_steady_model(run_dir=airflow.run_dir, device_resolution=device_resolution)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        message = f"C requested but unavailable: airflow run {airflow.identity['name']} does not load: {error}"
        raise ValueError(message) from error
    if dict(steady.identity) != dict(airflow.identity):
        message = f"Airflow run at {airflow.run_dir} changed after the build admitted it; rerun the build."
        raise RuntimeError(message)
    return steady


def _admit_airflow_cases(
    steady: SteadyModelContext,
    case_ids: Sequence[str],
    *,
    generation_sources: Mapping[str, Any],
    storage_root: Path,
) -> dict[str, learning.inference.airflow.AdmittedAirflowCase]:
    """
    Admit the open cases for steady airflow at once and bind each to its Dataset manifest Source record.

    The picks come from each case's manifest record, never from a folder name, and the admitted Source identity must
    equal that record. Any run-level incompatibility (outputs, Train manifest, grid, stationary conditioning) refuses the
    build as "C requested but unavailable" before any inference.
    """
    sources = [generation_sources[case_id].source_identity for case_id in case_ids]
    picks = [
        {"source_name": source["campaign_name"], "material_family": source["material_family"], "case_id": source["case_id"]} for source in sources
    ]
    try:
        admitted = learning.inference.airflow.admit_cases_airflow(steady, task="transient_drying", picks=picks, storage_root=storage_root)
    except (RuntimeError, ValueError) as error:
        message = f"C requested but unavailable: airflow run {steady.run_name} does not fit these cases: {error}"
        raise ValueError(message) from error
    for case_id, source, item in zip(case_ids, sources, admitted, strict=True):
        if dict(item.source_identity) != dict(source):
            message = f"Steady airflow admission of case {case_id!r} names another Source case than its Dataset manifest record."
            raise RuntimeError(message)
    return dict(zip(case_ids, admitted, strict=True))


def _excluded_pipeline_case(reason: str, relative_l2: Mapping[str, float | None] | None) -> dict[str, Any]:
    """Return the C evidence of a case C cannot use, with its reason and any upstream airflow error."""
    return {"status": "excluded", "reason": reason, "airflow_relative_l2": None if relative_l2 is None else dict(relative_l2), "statistics": None}


def _run_pipeline_case(
    context: learning.inference.transient.TransientInferenceContext,
    case: rollout.TransientEvaluationCase,
    *,
    admitted: learning.inference.airflow.AdmittedAirflowCase,
    b_full: sequence_artifact.TransientSequenceRecord,
    representation: datasets.contracts.grid.SpatialRepresentation,
) -> _PipelineCaseRun:
    """
    Run condition C for one case: steady airflow on the full grid, then the drying surrogate on it over all transitions.

    A refused airflow prediction or an incomplete B or C rollout excludes the case from C with its reason, never replacing
    the prediction by COMSOL airflow; a steady COMSOL airflow that is not the case's own static u, v, p is a contract
    violation. C/A, C/B and B/A are cumulative statistics of the complete autonomous rollouts against A and B.
    """
    steady = context.airflow_model
    if steady is None:
        message = "Condition C requires the transient context's airflow model."
        raise RuntimeError(message)
    steady_calls = 1 + _AIRFLOW_WARMUP_PASSES + _TIMING_REPETITIONS
    try:
        airflow = learning.inference.airflow.predict_admitted_airflow(
            steady, admitted, warmup_passes=_AIRFLOW_WARMUP_PASSES, repetitions=_TIMING_REPETITIONS
        )
    except ValueError as error:
        return _PipelineCaseRun(_excluded_pipeline_case(f"airflow_prediction_refused: {error}", None), None, None, steady_calls, 0, 0.0)
    if tuple(airflow.prediction.shape[-2:]) != representation.source_shape:
        message = f"Steady airflow of case {case.case_id!r} is not on the case's canonical grid {representation.source_shape}."
        raise RuntimeError(message)

    def on_evaluation_grid(field: Any) -> np.ndarray:
        return np.take(np.take(field.numpy(), representation.y_indices, axis=-2), representation.x_indices, axis=-1)

    static_airflow = case.static_conditioning[[sequence_artifact.STATIC_ORDER.index(name) for name in airflow.fields]]
    # Exact: the case's static u, v, p are this COMSOL reference airflow, so any difference means another case.
    if not np.array_equal(on_evaluation_grid(airflow.reference), static_airflow):
        message = f"Steady COMSOL airflow of case {case.case_id!r} differs from the case's own static u, v, p."
        raise RuntimeError(message)
    prepared = rollout.prepare_transient_evaluation_case(
        context, case, airflow_source="external", external_airflow=on_evaluation_grid(airflow.prediction)
    )
    benchmark = rollout.benchmark_transient_full_rollout(
        context, case, airflow_source="external", prepared_case=prepared, repetitions=_TIMING_REPETITIONS
    )
    full = rollout.rollout_full_autonomous(context, prepared)
    calls = benchmark.model_calls_per_repetition
    relative_l2 = dict(airflow.relative_l2)
    c_states, b_states, a_states = full.predicted[1:], b_full.predicted_states[1:], b_full.reference_states[1:]
    # Complete means every transition computed and finite, as the B record's cumulative support that admission binds to.
    if not bool(full.prediction_available.all()) or not bool(np.isfinite(c_states).all()):
        evidence = _excluded_pipeline_case("c_rollout_incomplete", relative_l2)
    elif not bool(b_full.prediction_available.all()) or not bool(np.isfinite(b_states).all()):
        evidence = _excluded_pipeline_case("b_rollout_incomplete", relative_l2)
    else:
        evidence = {
            "status": "paired",
            "reason": None,
            "airflow_relative_l2": relative_l2,
            "statistics": {
                "c_vs_a": _scope_statistics("cumulative", c_states, a_states, record=b_full),
                "c_vs_b": _scope_statistics("cumulative", c_states, b_states, record=b_full),
                "b_vs_a": _scope_statistics("cumulative", b_states, a_states, record=b_full),
            },
        }
    return _PipelineCaseRun(
        evidence=evidence,
        airflow=airflow,
        benchmark=benchmark,
        forward_calls=steady_calls + calls * (1 + benchmark.warmup_passes + benchmark.repetitions) + full.timing.model_calls,
        timed_forward_calls=1 + _TIMING_REPETITIONS + calls * (1 + benchmark.repetitions) + full.timing.model_calls,
        model_seconds=(
            airflow.cold_model_seconds
            + sum(airflow.warmed_model_seconds)
            + benchmark.cold_model_seconds
            + sum(benchmark.warmed_model_seconds)
            + float(full.timing.model_seconds)
        ),
        support=_represented_support(case, calls),
    )


def _admit_pipeline_case(value: object, *, case_id: str) -> dict[str, Any]:
    """Admit one case's persisted C evidence: paired with three restorable statistics, or excluded with a reason."""
    message = f"Pipeline C evidence of case {case_id!r} is malformed."
    if not isinstance(value, Mapping) or set(value) != _PIPELINE_CASE_FIELDS:
        raise ValueError(message)
    relative, statistics, reason = value["airflow_relative_l2"], value["statistics"], value["reason"]
    relative_valid = relative is None or (
        isinstance(relative, Mapping)
        and set(relative) == set(learning.inference.airflow.AIRFLOW_FIELDS)
        and all(item is None or _finite_nonnegative(item) for item in relative.values())
    )
    if value["status"] == "paired":
        valid = reason is None and relative is not None and isinstance(statistics, Mapping) and set(statistics) == _PIPELINE_STATISTICS
    else:
        valid = value["status"] == "excluded" and isinstance(reason, str) and bool(reason) and statistics is None
    if not (valid and relative_valid):
        raise ValueError(message)
    admitted = json.loads(json.dumps(value, allow_nan=False))
    for state in (admitted["statistics"] or {}).values():
        transient_metrics.TransientMetricAccumulator.from_state_dict(state)
    return cast("dict[str, Any]", admitted)


def _b_only_pipeline_analysis() -> dict[str, Any]:
    """Return the pipeline record of a build without an airflow run: C unavailable with its reasons."""
    return {
        "conditions": list(_PIPELINE_CONDITIONS),
        "c_available": False,
        "c_unavailable_reasons": [
            "compatible_airflow_checkpoint_not_selected",
            "compatible_airflow_normalizer_not_selected",
            "compatible_airflow_task_and_case_mapping_not_selected",
        ],
        "fabricated_prediction_count": 0,
    }


def _pipeline_analysis(
    airflow_run: Mapping[str, Any],
    cases: Mapping[str, Any],
    *,
    materials: Mapping[str, str],
    normalizer_state: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Build the role's pipeline record of condition C from its per-case evidence; the producer and the validator share it.

    Every value covers the paired cases only (complete B and C rollouts), cases equal within a material and materials
    equal: B/A, C/A and C/B as the drying objective, and the upstream airflow error per field and as their mean.
    """
    admitted = {case_id: _admit_pipeline_case(cases[case_id], case_id=case_id) for case_id in sorted(cases)}
    paired = [case_id for case_id, item in admitted.items() if item["status"] == "paired"]
    fields = learning.inference.airflow.AIRFLOW_FIELDS
    upstream = {
        field: learning.metrics.metrics.material_case_mean(
            (materials[case_id], admitted[case_id]["airflow_relative_l2"][field]) for case_id in paired
        )
        if paired
        else None
        for field in fields
    }
    values = [value for value in upstream.values() if value is not None]
    record: dict[str, Any] = {
        "conditions": list(_PIPELINE_CONDITIONS),
        "c_available": bool(paired),
        "c_unavailable_reasons": [] if paired else ["no_case_with_complete_b_and_c_rollouts"],
        "fabricated_prediction_count": 0,
        "airflow_run": dict(airflow_run),
        "support": {"case_count": len(admitted), "paired_case_count": len(paired), "excluded_case_count": len(admitted) - len(paired)},
        "cases": admitted,
        "upstream_airflow_relative_l2": upstream,
        "upstream_airflow_error": sum(values) / len(values) if len(values) == len(fields) else None,
    }
    if paired:
        scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(normalizer_state)
        scales = contracts.output_scales(scaling, output_fields=sequence_artifact.STATE_ORDER)

        def objective(name: str) -> float:
            states = (admitted[case_id]["statistics"][name] for case_id in paired)
            return transient_metrics.drying_objective(
                (
                    transient_metrics.TransientMetricAccumulator.from_state_dict(state).case_statistics(case_id, materials[case_id])
                    for case_id, state in zip(paired, states, strict=True)
                ),
                train_scales=scales,
            )

        record["metrics"] = {
            transient_metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE: {
                "drying_surrogate_error": objective("b_vs_a"),
                "complete_pipeline_error": objective("c_vs_a"),
                "airflow_substitution_discrepancy": objective("c_vs_b"),
            }
        }
    return record


def _parent_experiment_evidence(completed: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact admitted parent Experiment for a current transient run."""
    run_dir = completed.get("run_dir")
    summary = completed.get("summary")
    config = completed.get("config")
    if not isinstance(run_dir, Path) or not isinstance(summary, Mapping) or not isinstance(config, Mapping):
        message = "Completed transient evidence lacks its canonical run path, summary, or config."
        raise TypeError(message)
    checkpoint_identity = completed.get("checkpoint_identity")
    saved_digest = checkpoint_identity.get("effective_config_digest") if isinstance(checkpoint_identity, Mapping) else None
    if not isinstance(saved_digest, str) or re.fullmatch(r"[0-9a-f]{64}", saved_digest) is None:
        message = "Completed transient parent binding requires a valid saved config identity."
        raise ValueError(message)
    run_evidence = summary.get("run_identity")
    child_source: dict[str, Any] | None = None
    if isinstance(run_evidence, Mapping):
        source = run_evidence.get("source_repository")
        if isinstance(source, Mapping):
            child_source = dict(source)
    layout = config.get("run", {}).get("layout")
    if not isinstance(layout, Mapping):
        message = "Completed transient run lacks its derived storage layout."
        raise TypeError(message)
    if layout["stage"] in {"a0", "single"}:
        return {
            "kind": "independent",
            "layout": dict(layout),
            "run_name": completed["scientific_run_name"],
            "semantic_config_sha256": saved_digest,
            "source_repository": child_source,
        }
    output_root = common.paths.resolve_config_output_root(config, run_dir)
    marker = run_dir.parent / "experiment.json"
    if not marker.exists():
        message = "Current transient parent Experiment record is absent."
        raise FileNotFoundError(message)
    if not marker.is_file() or marker.is_symlink():
        message = f"Transient parent experiment record is unsafe: {marker}."
        raise ValueError(message)
    located = run_identity.load_readonly_transient_experiment_record(marker, experiments_root=output_root)
    record = located["record"]
    matching_children = [
        child
        for child in record["children"].values()
        if run_identity.resolve_readonly_experiment_child(record, child, marker=marker, output_root=output_root) == run_dir.resolve()
    ]
    if len(matching_children) != 1:
        message = "Transient parent experiment does not bind the exact completed child path."
        raise ValueError(message)
    child = matching_children[0]
    digest_key = "semantic_config_sha256"
    expected_digest = saved_digest
    if child["run_name"] != completed.get("scientific_run_name") or child.get(digest_key) != expected_digest:
        message = "Transient parent experiment child identity contradicts the completed run."
        raise ValueError(message)
    return {
        "kind": "grouped",
        "parent_available": True,
        "parent_label": record["parent_label"],
        "parent_identity_sha256": record["parent_identity_sha256"],
        "source_repository": dict(record["source_repository"]),
        "child_source_repository": child_source,
    }


def _scope_statistics(
    scope: str,
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    record: sequence_artifact.TransientSequenceRecord,
) -> dict[str, object]:
    """Accumulate the float64 sufficient statistics of aligned physical states under one case record's conditioning."""
    accumulator = transient_metrics.TransientMetricAccumulator(scope=scope)
    accumulator.update(
        physical_prediction=prediction,
        physical_reference=reference,
        f_surf=np.asarray(record.scalar_conditioning[2]),
        rho_bu_dry=record.static_conditioning[sequence_artifact.STATIC_ORDER.index("rho_bu_dry")],
        spacing=transient_metrics.grid_spacing(record.static_conditioning),
    )
    return accumulator.state_dict()


def _record_metric_statistics(record: sequence_artifact.TransientSequenceRecord) -> dict[str, Mapping[str, object]]:
    """Build full-support errors or explicit unavailability plus raw diagnostics."""
    result: dict[str, Mapping[str, object]] = {}
    cumulative_prediction = record.predicted_states[1:]
    cumulative_reference = record.reference_states[1:]
    for scope in ("cumulative", "endpoint"):
        selection = np.arange(record.available_horizon) if scope == "cumulative" else np.asarray([record.available_horizon - 1])
        prediction = cumulative_prediction[selection]
        reference = cumulative_reference[selection]
        available_steps = record.prediction_available[selection]
        required_count = int(prediction.size)
        computed_count = int(available_steps.sum() * prediction.shape[1] * prediction.shape[2] * prediction.shape[3])
        finite_count = int(np.isfinite(prediction[available_steps]).sum())
        support = validity_contract.support_evidence(required=required_count, computed=computed_count, finite=finite_count)
        statistics: Mapping[str, object] | None = None
        if support["available"]:
            statistics = _scope_statistics(scope, prediction, reference, record=record)
        result[scope] = {**support, "statistics": statistics}
    computed_steps = int(record.prediction_available.sum())
    computed_states = record.predicted_states[: computed_steps + 1]
    result["diagnostics"] = {
        "classification": "PHYSICAL_VALIDITY_METRIC",
        "plausibility": asdict(
            transient_metrics.derive_plausibility_diagnostics(
                computed_states[1:],
                temperature_range=transient_metrics.TEMPERATURE_PLAUSIBILITY_RANGE_K,
            )
        ),
        "stability": asdict(transient_metrics.derive_stability_diagnostics(computed_states)),
    }
    return result


def _timing_case_from_resume(
    value: Any,
    *,
    case_id: str,
) -> transient_timing.TransientTimingCase:
    """Restore one strict timing case from JSON-safe resume evidence."""
    if not isinstance(value, Mapping) or set(value) != set(transient_timing.TransientTimingCase.__dataclass_fields__):
        message = "Resumed transient timing-case fields are invalid."
        raise ValueError(message)
    repetitions = value["repetitions"]
    if not isinstance(repetitions, Mapping):
        message = "Resumed transient timing repetitions must be a mapping."
        raise TypeError(message)
    text_fields = ("case_id", "device", "precision", "pt_payload_identity", "cpu", "solver_hostname")
    if any(not isinstance(value[name], str) or not value[name] for name in text_fields):
        message = "Resumed transient timing-case text fields are invalid."
        raise TypeError(message)
    restored = transient_timing.TransientTimingCase(
        case_id=str(value["case_id"]),
        repetitions={str(name): tuple(float(item) for item in values) for name, values in repetitions.items()},
        device=str(value["device"]),
        precision=str(value["precision"]),
        pt_payload_identity=str(value["pt_payload_identity"]),
        warmup_passes=int(value["warmup_passes"]),
        solver_hostname=str(value["solver_hostname"]),
        solver_requested_cores=int(value["solver_requested_cores"]),
        batch_size=int(value["batch_size"]),
        cpu=str(value["cpu"]),
        gpu=None if value["gpu"] is None else str(value["gpu"]),
        software_versions={
            str(name): str(item)
            for name, item in cast(
                "Mapping[str, Any]",
                value["software_versions"],
            ).items()
        },
        cold_timings={
            str(name): float(item)
            for name, item in cast(
                "Mapping[str, Any]",
                value["cold_timings"],
            ).items()
        },
        unavailable_reasons={
            str(name): str(item)
            for name, item in cast(
                "Mapping[str, Any]",
                value["unavailable_reasons"],
            ).items()
        },
    )
    if restored.case_id != case_id:
        message = "Resumed transient timing evidence contradicts its case."
        raise ValueError(message)
    transient_timing.build_transient_timing_report((restored,))
    return restored


def _bind_case_timing_evidence(
    component: object,
    *,
    case_id: str,
    pt_payload_identities: set[object],
    timing_case: transient_timing.TransientTimingCase,
    prediction_validity: Mapping[str, Any],
    pipeline_case: Mapping[str, Any] | None,
) -> None:
    """
    Require one case's component evidence to carry the producer's fields and agree with its timing case, sequence identity and validity.

    Resume and role admission share it: the airflow and full-pipeline lines of the timing case are recomputed from the
    validated component clocks under the case's C status (``pipeline_case``, None in a build without an airflow run).
    """
    if (
        not isinstance(component, Mapping)
        or set(component) != _COMPONENT_EVIDENCE_FIELDS
        or any(not isinstance(component[name], Mapping) for name in _COMPONENT_MAPPING_FIELDS)
        or any(not isinstance(component[name], str) or not component[name] for name in _COMPONENT_TEXT_FIELDS)
        or not _finite_nonnegative(component["dataset_materialization_seconds"])
    ):
        message = f"Transient case {case_id!r} component timing evidence lacks the producer's fields or a finite non-negative duration."
        raise ValueError(message)
    if (
        timing_case.case_id != case_id
        or pt_payload_identities != {timing_case.pt_payload_identity}
        or component["prediction_validity"] != prediction_validity
        or common.serialization.canonical_json_sha256(component["timing_case"]) != common.serialization.canonical_json_sha256(asdict(timing_case))
    ):
        message = f"Transient case {case_id!r} contradicts its timing evidence: sequence identity, timing case and component evidence must agree."
        raise ValueError(message)
    expected = _pipeline_timing(component, pipeline_case, case_id=case_id)
    actual = tuple(
        {line: values[line] for line in _PIPELINE_TIMING_REASONS if line in values}
        for values in (timing_case.repetitions, timing_case.cold_timings, timing_case.unavailable_reasons)
    )
    b_only_components = {name: component[name] for name in ("airflow_model", "surrogate_pipeline")} == _pipeline_components(None)
    if actual != expected or (pipeline_case is None and not b_only_components):
        message = f"Transient case {case_id!r} timing contradicts its component evidence or C status."
        raise ValueError(message)


def _validate_role_timing_evidence(
    timing_block: Mapping[str, Any],
    *,
    expected_cases: set[str],
    pt_identities: Mapping[str, set[object]],
    expected_validity: Mapping[str, Mapping[str, Any]],
    pipeline_cases: Mapping[str, Mapping[str, Any]] | None,
) -> None:
    """Admit the role's timing report and bind every report case to its component evidence, sequence record identity and C status."""
    component_evidence = timing_block["component_availability"]
    if not isinstance(component_evidence, Mapping) or set(component_evidence) != expected_cases:
        message = "Transient artifact timing-component evidence does not cover exact case membership."
        raise ValueError(message)
    report = transient_timing.admit_transient_timing_report(cast("Mapping[str, object]", timing_block["report"]))
    if {case.case_id for case in report.cases} != expected_cases:
        message = "Transient timing report does not cover exact saved complete-case membership."
        raise ValueError(message)
    for case in report.cases:
        _bind_case_timing_evidence(
            component_evidence[case.case_id],
            case_id=case.case_id,
            pt_payload_identities=pt_identities[case.case_id],
            timing_case=case,
            prediction_validity=expected_validity[case.case_id],
            pipeline_case=None if pipeline_cases is None else pipeline_cases[case.case_id],
        )


@dataclass(frozen=True, slots=True)
class _ResumedCaseEvidence:
    """Hold strictly restored generator state for one completed staged case."""

    identity: Mapping[str, Any]
    spatial_identity: Mapping[str, Any]
    component_availability: Mapping[str, Any]
    timing_case: transient_timing.TransientTimingCase
    prediction_validity: Mapping[str, Any]
    spatial_compatibility: Mapping[str, Any]
    material: str
    rollout_steps: int
    pipeline_case: Mapping[str, Any] | None = None


def _restore_resumed_case_evidence(
    value: Any,
    *,
    case_id: str,
    expected_material: str | None,
    dataset_role: sequence_artifact.DatasetRole,
    pipeline: bool = False,
) -> _ResumedCaseEvidence:
    """Restore exact compact case evidence without Dataset or model execution; ``pipeline`` requires the case's C evidence."""
    required = {
        *(("pipeline_case",) if pipeline else ()),
        "schema_kind",
        "case_id",
        "material_family",
        "identity",
        "spatial_identity",
        "component_availability",
        "timing_case",
        "prediction_validity_records",
        "spatial_compatibility",
        "progress",
    }
    if not isinstance(value, Mapping) or set(value) != required:
        message = "Transient staged case resume evidence is incompatible."
        raise ValueError(message)
    material = value["material_family"]
    if (
        value["schema_kind"] != _RESUME_EVIDENCE_SCHEMA_KIND
        or value["case_id"] != case_id
        or not isinstance(material, str)
        or not material
        or (expected_material is not None and material != expected_material)
    ):
        message = "Transient staged case resume identity is incompatible."
        raise ValueError(message)
    identity = value["identity"]
    spatial_identity = value["spatial_identity"]
    component = value["component_availability"]
    raw_validity = value["prediction_validity_records"]
    spatial_compatibility = value["spatial_compatibility"]
    progress = value["progress"]
    if (
        not isinstance(identity, Mapping)
        or not isinstance(spatial_identity, Mapping)
        or not isinstance(component, Mapping)
        or not isinstance(raw_validity, list)
        or not raw_validity
        or not all(isinstance(item, Mapping) for item in raw_validity)
        or not isinstance(spatial_compatibility, Mapping)
        or set(spatial_compatibility) != {"architecture", "scaling"}
        or any(not isinstance(spatial_compatibility[name], Mapping) or not spatial_compatibility[name] for name in ("architecture", "scaling"))
        or not isinstance(progress, Mapping)
        or set(progress) != {"rollout_steps"}
    ):
        message = "Transient staged case resume payload is incompatible."
        raise ValueError(message)
    _qualified_case_membership(
        planned=((case_id, material),),
        produced=(identity,),
    )
    identity = sequence_artifact.validate_sequence_identity(identity, case_id=case_id, dataset_role=dataset_role)
    rollout_steps = progress["rollout_steps"]
    if isinstance(rollout_steps, bool) or not isinstance(rollout_steps, int) or rollout_steps < 1:
        message = "Resumed transient rollout-step evidence is invalid."
        raise ValueError(message)
    prediction_validity = transient_validity.aggregate_case_prediction_validity(
        case_id=case_id,
        records=cast(
            "Sequence[Mapping[str, Any]]",
            raw_validity,
        ),
    )
    timing_case = _timing_case_from_resume(
        value["timing_case"],
        case_id=case_id,
    )
    if spatial_identity != identity.get("spatial_representation"):
        message = "Resumed transient spatial identity contradicts its case identity."
        raise ValueError(message)
    pipeline_case = _admit_pipeline_case(value["pipeline_case"], case_id=case_id) if pipeline else None
    _bind_case_timing_evidence(
        component,
        case_id=case_id,
        pt_payload_identities={identity["pt_payload_identity"]},
        timing_case=timing_case,
        prediction_validity=prediction_validity,
        pipeline_case=pipeline_case,
    )
    return _ResumedCaseEvidence(
        identity=dict(identity),
        spatial_identity=dict(spatial_identity),
        component_availability=dict(component),
        timing_case=timing_case,
        prediction_validity=prediction_validity,
        spatial_compatibility={name: dict(cast("Mapping[str, Any]", spatial_compatibility[name])) for name in ("architecture", "scaling")},
        material=material,
        rollout_steps=rollout_steps,
        pipeline_case=pipeline_case,
    )


def _role_prediction_validity_evidence(
    cases: Mapping[str, Mapping[str, Any]],
    *,
    expected_case_ids: set[str],
) -> dict[str, Any]:
    """Build exact role-level prediction status counts and per-case evidence."""
    if set(cases) != expected_case_ids:
        message = "Transient prediction-validity cases contradict role membership."
        raise ValueError(message)
    return validity_contract.role_prediction_validity(cases)


def _role_spatial_representation_evidence(
    *,
    completed: Mapping[str, Any],
    training: datasets.contracts.grid.SpatialRepresentation,
    evaluation: datasets.contracts.grid.SpatialRepresentation,
    spatial_compatibility: Mapping[str, Any],
    case_grids: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Build exact role-level Training/Evaluation grid and compatibility evidence."""
    if training.source_shape != evaluation.source_shape:
        message = "Training and Evaluation representations must share one canonical source grid."
        raise ValueError(message)
    if (
        not isinstance(spatial_compatibility, Mapping)
        or set(spatial_compatibility) != {"architecture", "scaling"}
        or any(not isinstance(spatial_compatibility[name], Mapping) or not spatial_compatibility[name] for name in ("architecture", "scaling"))
    ):
        message = "Transient spatial compatibility evidence is incomplete."
        raise ValueError(message)
    return {
        "inference_contract": "transient_physical_rollout_evaluation_grid",
        "source_grid": {
            "shape": list(training.source_shape),
            "owner": "canonical_generation_dataset_package",
        },
        "training_grid": training.as_dict(),
        "evaluation_grid": evaluation.as_dict(),
        "checkpoint_identity": {
            "identity": dict(cast("Mapping[str, Any]", completed["checkpoint_identity"])),
            "best_checkpoint_sha256": completed["selected_checkpoint_sha256"],
            "best_checkpoint_epoch": completed["selected_checkpoint_epoch"],
        },
        "architecture_compatibility": dict(cast("Mapping[str, Any]", spatial_compatibility["architecture"])),
        "scaling_compatibility": dict(cast("Mapping[str, Any]", spatial_compatibility["scaling"])),
        "field_alignment": {
            "dynamic_fields": list(sequence_artifact.STATE_ORDER),
            "static_fields": list(sequence_artifact.STATIC_ORDER),
            "coordinates": ["x", "y"],
            "model_input": "evaluation_grid",
            "reference": "evaluation_grid",
            "prediction": "evaluation_grid",
            "interpolation": "forbidden",
        },
        "case_grids": {case_id: dict(case_grids[case_id]) for case_id in sorted(case_grids)},
    }


def _step_protocol(config: Mapping[str, Any], role: artifact_plan.ArtifactRolePlan) -> dict[str, Any]:
    """Return the role's evaluated step, its protocol identity and the fixed horizons evaluated or not applicable at it."""
    if role.evaluation_step is None:
        message = "A transient artifact role must name its evaluated model step."
        raise ValueError(message)
    step = role.evaluation_step.as_dict()
    applicable, not_applicable = sequence_artifact.applicable_horizons_h(role.evaluation_step.time_step_h)
    return {
        "config_identity": sequence_artifact.evaluation_protocol_identity(cast("Mapping[str, Any]", config["evaluation"]), evaluation_step=step),
        "evaluated_step": step,
        "fixed_horizons_h": {"applicable": list(applicable), "not_applicable": list(not_applicable)},
    }


def _role_provenance(
    *,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
    device_resolution: DeviceResolution,
    component_availability: Mapping[str, Any],
    timing_report: Mapping[str, Any],
    prediction_validity: Mapping[str, Any],
    spatial_representation: Mapping[str, Any],
    pipeline_analysis: Mapping[str, Any],
    saved_role: artifact_plan.ArtifactRolePlan | None = None,
    airflow: AirflowRequest | None = None,
) -> dict[str, Any]:
    """Build role-level run, Dataset, Evaluation, runtime, and lineage provenance; the airflow run's directory is runtime only."""
    config = cast("Mapping[str, Any]", completed["config"])
    runtime = contracts.runtime_provenance(device_resolution.as_dict(), inference_batch_size=1)
    if airflow is not None:
        runtime["airflow_run_dir"] = str(airflow.run_dir)
    scope = None
    if saved_role is not None:
        selected_case_ids = [case_id for source_case_ids in role.case_ids_by_source for case_id in source_case_ids]
        scope = {
            "kind": "selected_cases",
            "selected_case_ids": selected_case_ids,
            "saved_case_ids_by_source": [list(values) for values in saved_role.case_ids_by_source],
            "canonical_publication_eligible": False,
        }
    result = {
        "producer": contracts.analysis_producer("transient_drying"),
        "run": {
            "name": completed["scientific_run_name"],
            "effective_config_digest": completed["effective_config_digest"],
            "checkpoint_identity": dict(cast("Mapping[str, Any]", completed["checkpoint_identity"])),
            "best_checkpoint_sha256": completed["selected_checkpoint_sha256"],
            "best_checkpoint_epoch": completed["selected_checkpoint_epoch"],
            "normalizer_sha256": completed["normalizer_sha256"],
            "parent_experiment": _parent_experiment_evidence(completed),
        },
        "dataset": role.dataset_provenance(),
        "evaluation": {
            **_step_protocol(config, role),
            "metrics": config["evaluation"]["metrics"],
            "objective": config["evaluation"]["objective"],
            "modes": list(sequence_artifact.EVALUATION_MODES),
            "rolling_origin_policy": sequence_artifact.ROLLING_ORIGIN_POLICY,
            "recurrent_state_policy": sequence_artifact.RECURRENT_STATE_POLICY,
            "process_diagnostic_policy": _process_diagnostic_policy(),
            "prediction_validity": dict(prediction_validity),
            "pipeline_analysis": dict(pipeline_analysis),
        },
        "spatial_representation": dict(spatial_representation),
        "runtime": runtime,
        "lineage": _lineage(completed),
        "timing": {"report": dict(timing_report), "component_availability": dict(component_availability)},
    }
    if scope is not None:
        result["evaluation"]["scope"] = scope
    return result


def generate_transient_role_artifact(  # noqa: C901, PLR0912, PLR0915
    *,
    run_dir: Path | str,
    role: artifact_plan.ArtifactRolePlan,
    device_resolution: DeviceResolution,
    dataset_root: Path | str,
    staging_root: Path | str,
    completed: Mapping[str, Any] | None = None,
    saved_role: artifact_plan.ArtifactRolePlan | None = None,
    progress_reporter: artifact_performance.ArtifactProgressReporter | None = None,
    airflow: AirflowRequest | None = None,
) -> sequence_artifact.TransientSequenceArtifactIndex:
    """Generate one role through bounded case inference, metrics, and staging; ``airflow`` adds condition C per case."""
    preflight_phase = nullcontext() if progress_reporter is None else progress_reporter.phase("preflight")
    with preflight_phase:
        admitted_completed = _completed_transient(run_dir) if completed is None else _require_completed_transient(completed)
        config = cast("Mapping[str, Any]", admitted_completed["config"])
        training_representation, evaluation_representation = resolve_transient_artifact_spatial_representations(admitted_completed)
        print(f"artifact grid {evaluation_representation.source_shape} -> {evaluation_representation.represented_shape}")
        storage_root = common.paths.storage_root_for_datasets_root(dataset_root)
    datasets_for_role: tuple[TransientPhysicalDataset, ...] = ()
    context: Any | None = None
    generation_sources: Mapping[str, Any] | None = None
    runtime_metadata: Mapping[str, Any] | None = None
    component_availability: dict[str, Any] = {}
    timing_cases: list[transient_timing.TransientTimingCase] = []
    produced_case_identities: list[Mapping[str, Any]] = []
    case_spatial_identities: dict[str, Mapping[str, Any]] = {}
    case_prediction_validity: dict[str, Mapping[str, Any]] = {}
    pipeline_cases: dict[str, Mapping[str, Any]] = {}
    airflow_cases: dict[str, learning.inference.airflow.AdmittedAirflowCase] = {}
    index: sequence_artifact.TransientSequenceArtifactIndex | None = None
    try:
        expected_case_ids = {case_id for case_ids in role.case_ids_by_source for case_id in case_ids}
        if len(expected_case_ids) != sum(len(case_ids) for case_ids in role.case_ids_by_source):
            message = "Transient artifact saved role contains duplicate case identities."
            raise ValueError(message)
        if role.evaluation_step is None:
            message = "A transient artifact role must name its evaluated model step."
            raise ValueError(message)
        step = artifact_plan.admit_evaluation_step(admitted_completed, role.evaluation_step)
        cpu_model = runtime_node.read_cpu_model()
        resume_identity = {
            "run_name": admitted_completed["scientific_run_name"],
            "resolved_config_sha256": run_identity.resolved_config_digest(config),
            "effective_config_digest": admitted_completed["effective_config_digest"],
            "checkpoint": {
                "identity": dict(
                    cast(
                        "Mapping[str, Any]",
                        admitted_completed["checkpoint_identity"],
                    )
                ),
                "selected_checkpoint_sha256": admitted_completed["selected_checkpoint_sha256"],
                "selected_checkpoint_epoch": admitted_completed["selected_checkpoint_epoch"],
            },
            "normalizer_sha256": admitted_completed["normalizer_sha256"],
            "role": {
                "split": role.split,
                "dataset_name": role.dataset_name,
                "dataset_role": role.dataset_role,
                "source_dataset_ids": list(role.source_dataset_ids),
                "source_identities": [dict(value) for value in role.source_identities],
                "case_ids_by_source": [list(case_ids) for case_ids in role.case_ids_by_source],
                "membership_digests": list(role.membership_digests),
            },
            # Kept cases were evaluated on one step's chains; a stage of another temporal support is never resumed.
            "evaluation_step": step.as_dict(),
            "evaluation_protocol_identity": sequence_artifact.evaluation_protocol_identity(
                cast("Mapping[str, Any]", config["evaluation"]), evaluation_step=step.as_dict()
            ),
            "evaluation_spatial_representation": (evaluation_representation.as_dict()),
            # Kept cases carry their timing, in a CUDA build too with host-side materialization and wall-clock seconds,
            # so a resumed stage must run on the same CPU and GPU models and PyTorch build.
            "timing_hardware": {
                "device_type": device_resolution.metadata.device_type,
                "cpu_model": cpu_model,
                "cuda_device_name": device_resolution.metadata.cuda_device_name,
                "pytorch_version": device_resolution.metadata.pytorch_version,
            },
            # Kept cases were computed by one analysis implementation; a stage started by other analysis code is not resumed.
            "producer": contracts.analysis_producer("transient_drying"),
        }
        if airflow is not None:
            # Kept C evidence was computed with one airflow run; a stage of another run or of B only is not resumed.
            resume_identity["airflow_run"] = dict(airflow.identity)
        # A bounded (scoped) build takes no --rebuild, so its stage is deleted by hand instead.
        resume_remedy = f"delete the bounded stage {staging_root} by hand, then rerun" if saved_role is not None else "rerun with --rebuild"
        recorded_identity = sequence_artifact.recorded_resume_identity(staging_root)
        if recorded_identity is not None:
            contracts.require_current_analysis(
                recorded_identity, task_id="transient_drying", unit=f"Partial transient artifact stage {staging_root}", remedy=resume_remedy
            )
            if (mismatch := describe_airflow_mismatch(recorded_identity.get("airflow_run"), airflow)) is not None:
                message = f"Partial transient artifact stage {staging_root} {mismatch}, or {resume_remedy}."
                raise sequence_artifact.TransientSequenceArtifactError(message)
            recorded_hardware = recorded_identity.get("timing_hardware")
            recorded_cpu_model = recorded_hardware.get("cpu_model") if isinstance(recorded_hardware, Mapping) else None
            if recorded_cpu_model is None or cpu_model is None:
                # Two unreadable /proc/cpuinfo files would compare equal, so an unknown model never matches any model.
                message = (
                    f"Partial transient artifact stage {staging_root} is not resumed: an unknown CPU model never matches "
                    f"(recorded {recorded_cpu_model!r}, current {cpu_model!r}), so its kept timings may come from other hardware; "
                    f"{resume_remedy}."
                )
                raise sequence_artifact.TransientSequenceArtifactError(message)
        stager = sequence_artifact.TransientSequenceArtifactStager(
            staging_root,
            dataset_name=role.dataset_name,
            dataset_role=role.dataset_role,
            resume_identity=resume_identity,
            resume_remedy=resume_remedy,
        )
        completed_case_ids = stager.completed_case_ids
        if not completed_case_ids.issubset(expected_case_ids):
            message = f"Transient resume manifests contain cases outside the exact saved role; {resume_remedy}."
            raise ValueError(message)
        all_cases_resumed = completed_case_ids == expected_case_ids
        resumed_cases: dict[str, _ResumedCaseEvidence] = {}
        spatial_compatibility: Mapping[str, Any] | None = None
        if all_cases_resumed:
            for case_id in sorted(expected_case_ids):
                resumed = _restore_resumed_case_evidence(
                    stager.completed_case_evidence(case_id),
                    case_id=case_id,
                    expected_material=None,
                    dataset_role=role.dataset_role,
                    pipeline=airflow is not None,
                )
                resumed_cases[case_id] = resumed
            planned_membership = [(case_id, resumed_cases[case_id].material) for case_id in sorted(expected_case_ids)]
            specs: tuple[TransientCaseMaterialization, ...] = ()
        else:
            model_phase = nullcontext() if progress_reporter is None else progress_reporter.phase("model_setup")
            with model_phase:
                # The steady model loads first, so the transient context's numerics then govern its forwards too.
                steady = None if airflow is None else _load_airflow_model(airflow, device_resolution)
                context = learning.inference.transient.build_transient_inference_context(
                    completed=admitted_completed,
                    device=device_resolution.device,
                    precision="float32",
                    evaluation_spatial_shape=evaluation_representation.represented_shape,
                    airflow_model=steady,
                )
                generation_sources = artifact_plan.generation_case_sources(role, task="transient_drying", storage_root=storage_root)
                if steady is not None:
                    open_case_ids = [case_id for case_ids in role.case_ids_by_source for case_id in case_ids if case_id not in completed_case_ids]
                    airflow_cases = _admit_airflow_cases(steady, open_case_ids, generation_sources=generation_sources, storage_root=storage_root)
                datasets_for_role = load_role_datasets(
                    role,
                    storage_root=storage_root,
                    spatial_representation=evaluation_representation,
                    time_step_h=step.time_step_h,
                    saved_role=saved_role,
                )
                runtime_metadata = artifact_timing.neural_runtime_metadata(
                    device_metadata=device_resolution.as_dict(),
                    model=context.model,
                )
                if progress_reporter is not None:
                    model_parameter = next(context.model.parameters(), None)
                    model_device = context.device if model_parameter is None else model_parameter.device
                    progress_reporter.device_summary(model_device=model_device, scaler_device=context.scaling.device)
            specs = case_materialization_specs(datasets_for_role, evaluation_step=step)
            planned_membership = [(spec.package_case_id, spec.material_family) for spec in specs]
        admitted_planned = _qualified_case_membership(planned=planned_membership)
        if {case_id for case_id, _material in admitted_planned} != expected_case_ids:
            message = "Transient artifact selected cases contradict the exact saved split before inference."
            raise ValueError(message)
        if all_cases_resumed:
            for case_id in sorted(expected_case_ids):
                resumed = resumed_cases[case_id]
                if spatial_compatibility is None:
                    spatial_compatibility = resumed.spatial_compatibility
                elif spatial_compatibility != resumed.spatial_compatibility:
                    message = "Resumed transient spatial compatibility evidence conflicts across cases."
                    raise ValueError(message)
                produced_case_identities.append(resumed.identity)
                case_spatial_identities[case_id] = resumed.spatial_identity
                component_availability[case_id] = dict(resumed.component_availability)
                timing_cases.append(resumed.timing_case)
                case_prediction_validity[case_id] = dict(resumed.prediction_validity)
                if resumed.pipeline_case is not None:
                    pipeline_cases[case_id] = resumed.pipeline_case
                if progress_reporter is not None:
                    progress_reporter.case_reused(case_id=case_id, material=resumed.material)
        for spec in specs:
            package_case_id = spec.package_case_id
            if package_case_id in stager.completed_case_ids:
                stored = stager.completed_case_evidence(package_case_id)
                resumed = _restore_resumed_case_evidence(
                    stored,
                    case_id=package_case_id,
                    expected_material=spec.material_family,
                    dataset_role=role.dataset_role,
                    pipeline=airflow is not None,
                )
                if package_case_id in case_spatial_identities:
                    message = "Transient resume produced duplicate case evidence."
                    raise ValueError(message)
                if spatial_compatibility is None:
                    spatial_compatibility = resumed.spatial_compatibility
                elif spatial_compatibility != resumed.spatial_compatibility:
                    message = "Resumed transient spatial compatibility evidence conflicts across cases."
                    raise ValueError(message)
                produced_case_identities.append(resumed.identity)
                case_spatial_identities[package_case_id] = resumed.spatial_identity
                component_availability[package_case_id] = dict(resumed.component_availability)
                timing_cases.append(resumed.timing_case)
                case_prediction_validity[package_case_id] = dict(resumed.prediction_validity)
                if resumed.pipeline_case is not None:
                    pipeline_cases[package_case_id] = resumed.pipeline_case
                if progress_reporter is not None:
                    progress_reporter.case_reused(
                        case_id=package_case_id,
                        material=resumed.material,
                    )
                continue

            if context is None or generation_sources is None or runtime_metadata is None:
                message = "Incomplete transient resume lacks inference owners."
                raise RuntimeError(message)
            fresh_spatial_compatibility = {
                "architecture": dict(context.architecture_spatial_compatibility),
                "scaling": dict(context.scaling_spatial_compatibility),
            }
            if spatial_compatibility is None:
                spatial_compatibility = fresh_spatial_compatibility
            elif spatial_compatibility != fresh_spatial_compatibility:
                message = "Transient spatial compatibility evidence conflicts across resumed and new cases."
                raise ValueError(message)
            inference_phase = nullcontext() if progress_reporter is None else progress_reporter.work_phase("inference")
            with inference_phase:
                package_case_id, case_record, stored_case, case, pt_identity = materialize_case(spec, dataset_role=role.dataset_role)
                canonical, runtime_identity = canonical_case_evidence(
                    stored_case,
                    package_case_id=package_case_id,
                    case_record=case_record,
                    generation_sources=generation_sources,
                    spatial_representation=evaluation_representation,
                )
                completion = canonical["completion"]
                target_limit = completion.get("target_wet_fraction_limit")
                target_wet_basis = canonical["scalar_conditioning"].get("X_target_wb")
                if (
                    isinstance(target_limit, bool)
                    or not isinstance(target_limit, (int, float))
                    or isinstance(target_wet_basis, bool)
                    or not isinstance(target_wet_basis, (int, float))
                ):
                    message = f"Canonical target evidence is unavailable for transient case {package_case_id!r}."
                    raise TypeError(message)
                case_spatial_identity = sequence_artifact.build_transient_spatial_identity(
                    evaluation_representation,
                    reference_states=case.reference_states,
                    static_conditioning=case.static_conditioning,
                )
                identity = _base_identity(
                    completed=admitted_completed,
                    role=role,
                    case=case,
                    canonical=canonical,
                    pt_identity=pt_identity,
                    runtime_identity=runtime_identity,
                    spatial_representation=case_spatial_identity,
                )
                if case.case_id in case_spatial_identities:
                    message = f"Transient artifact produced duplicate spatial identity for case {case.case_id!r}."
                    raise ValueError(message)
                case_spatial_identities[case.case_id] = case_spatial_identity
                _qualified_case_membership(
                    planned=(
                        (
                            spec.package_case_id,
                            spec.material_family,
                        ),
                    ),
                    produced=(identity,),
                )
                material = str(identity["material_family"])
                produced_case_identities.append(identity)
                if progress_reporter is not None:
                    progress_reporter.case_started(
                        case_id=case.case_id,
                        material=material,
                        rollout_steps=case.transition_count,
                    )
                prepared_case = rollout.prepare_transient_evaluation_case(
                    context,
                    case,
                )
                benchmark = rollout.benchmark_transient_full_rollout(
                    context,
                    case,
                    prepared_case=prepared_case,
                    repetitions=_TIMING_REPETITIONS,
                )
                evaluated = rollout.evaluate_transient_case(
                    context,
                    case,
                    identity=identity,
                    reference_completion=(_generation_target_completion(completion)),
                    target_wet_basis=float(target_wet_basis),
                    target_fraction_limit=float(target_limit),
                    prepared_case=prepared_case,
                )
                pipeline = None
                if airflow is not None:
                    pipeline = _run_pipeline_case(
                        context,
                        case,
                        admitted=airflow_cases[package_case_id],
                        b_full=next(record for record in evaluated.records if record.mode == "autonomous_full"),
                        representation=evaluation_representation,
                    )
                    pipeline_cases[package_case_id] = pipeline.evidence
                diagnostic = diagnostic_benchmark(case, benchmark)
                timing_case = _timing_case(
                    case_id=case.case_id,
                    benchmark=benchmark,
                    expected_model_calls=case.transition_count,
                    generation_timing=runtime_identity,
                    pt_identity=pt_identity,
                    runtime_metadata=runtime_metadata,
                    pipeline=pipeline,
                    full_support=diagnostic["full_support"],
                )
                timing_cases.append(timing_case)
                case_prediction_validity[case.case_id] = dict(evaluated.prediction_validity)
                component_availability[case.case_id] = {
                    "dataset_materialization_seconds": case.metadata["dataset_materialization_seconds"],
                    "generation": dict(runtime_identity),
                    "timing_case": asdict(timing_case),
                    "prediction_validity": dict(evaluated.prediction_validity),
                    "model_clock": benchmark.model_clock,
                    "wall_clock": benchmark.wall_clock,
                    "diagnostic_benchmark": diagnostic,
                    "drying_model": {
                        "available": True,
                        "source": ("bounded_public_transient_full_rollout_benchmark"),
                    },
                    **_pipeline_components(pipeline),
                }
                # The work counter includes condition C: steady forwards, its benchmark and its rollout.
                benchmark_calls = benchmark.model_calls_per_repetition * (1 + benchmark.warmup_passes + benchmark.repetitions)
                benchmark_timed_calls = benchmark.model_calls_per_repetition * (1 + benchmark.repetitions)
                evaluated_calls = evaluated.model_calls
                if pipeline is not None:
                    benchmark_calls += pipeline.forward_calls
                    benchmark_timed_calls += pipeline.timed_forward_calls
                unique_timed_records = tuple(
                    record for record in evaluated.records if record.mode != "rolling_origin" or record.requested_horizon == "full"
                )
                evaluated_model_seconds = sum(
                    float(seconds)
                    for record in unique_timed_records
                    if isinstance(
                        seconds := record.timing.get("seconds"),
                        (int, float),
                    )
                )
                benchmark_model_seconds = benchmark.cold_model_seconds + sum(benchmark.warmed_model_seconds)
                if pipeline is not None:
                    benchmark_model_seconds += pipeline.model_seconds
                unique_validity_records = [dict(record.prediction_validity) for record in unique_timed_records]
                rollout_steps = case.transition_count
                del prepared_case, canonical, stored_case
            metrics_phase = nullcontext() if progress_reporter is None else progress_reporter.work_phase("metrics")
            with metrics_phase:
                case_statistics = {record.record_id: _record_metric_statistics(record) for record in evaluated.records}
            serialization_phase = nullcontext() if progress_reporter is None else progress_reporter.work_phase("serialization")
            with serialization_phase:
                stager.write_case(
                    evaluated.records,
                    unavailable_horizons=(evaluated.unavailable_horizons),
                    metric_statistics=case_statistics,
                    resume_evidence={
                        "schema_kind": _RESUME_EVIDENCE_SCHEMA_KIND,
                        "case_id": package_case_id,
                        "material_family": material,
                        "identity": dict(identity),
                        "spatial_identity": dict(case_spatial_identity),
                        "component_availability": dict(component_availability[package_case_id]),
                        "timing_case": asdict(timing_case),
                        "prediction_validity_records": (unique_validity_records),
                        "spatial_compatibility": dict(cast("Mapping[str, Any]", spatial_compatibility)),
                        "progress": {
                            "rollout_steps": rollout_steps,
                        },
                        **({} if pipeline is None else {"pipeline_case": dict(pipeline.evidence)}),
                    },
                )
            if progress_reporter is not None:
                progress_reporter.case_completed(
                    case_id=case.case_id,
                    material=material,
                    forward_calls=(benchmark_calls + evaluated_calls),
                    timed_forward_calls=(benchmark_timed_calls + evaluated_calls),
                    model_forward_seconds=(benchmark_model_seconds + evaluated_model_seconds),
                )
            del evaluated, case_statistics, case
        finalization_phase = nullcontext() if progress_reporter is None else progress_reporter.phase("finalization")
        with finalization_phase:
            _qualified_case_membership(
                planned=planned_membership,
                produced=produced_case_identities,
            )
            timing_report = asdict(
                transient_timing.build_transient_timing_report(timing_cases),
            )
            prediction_validity = _role_prediction_validity_evidence(
                case_prediction_validity,
                expected_case_ids=expected_case_ids,
            )
            if spatial_compatibility is None:
                message = "Transient role has no spatial compatibility evidence."
                raise RuntimeError(message)
            role_spatial_evidence = _role_spatial_representation_evidence(
                completed=admitted_completed,
                training=training_representation,
                evaluation=evaluation_representation,
                spatial_compatibility=cast("Mapping[str, Any]", spatial_compatibility),
                case_grids=case_spatial_identities,
            )
            provenance = _role_provenance(
                completed=admitted_completed,
                role=role,
                device_resolution=device_resolution,
                component_availability=component_availability,
                timing_report=timing_report,
                prediction_validity=prediction_validity,
                spatial_representation=role_spatial_evidence,
                pipeline_analysis=(
                    _b_only_pipeline_analysis()
                    if airflow is None
                    else _pipeline_analysis(
                        airflow.identity,
                        pipeline_cases,
                        materials={str(identity["case_id"]): str(identity["material_family"]) for identity in produced_case_identities},
                        normalizer_state=cast("Mapping[str, Any]", admitted_completed["normalizer_state"]),
                    )
                ),
                saved_role=saved_role,
                airflow=airflow,
            )
            index = stager.finalize(provenance=provenance)
    finally:
        for dataset in datasets_for_role:
            dataset.close()
    if progress_reporter is not None:
        started_phases = progress_reporter.recorder.stage_seconds
        for phase_name in ("inference", "metrics", "serialization"):
            if phase_name in started_phases:
                progress_reporter.finish_work_phase(phase_name)
        progress_reporter.update_cuda_peaks()
    if index is None:
        message = "Transient artifact staging did not finalize."
        raise RuntimeError(message)
    return index


def _sequence_value(record: object, name: str) -> Any:
    """Read one common eager-record or manifest-summary field."""
    try:
        return getattr(record, name)
    except AttributeError as error:
        message = f"Transient sequence evidence lacks {name!r}."
        raise TypeError(message) from error


def _role_prediction_validity_from_records(
    records: Sequence[object],
    *,
    expected_case_ids: set[str],
) -> dict[str, Any]:
    """Rebuild role validity from the unique persisted prediction chains."""
    by_case: dict[str, list[Mapping[str, Any]]] = {case_id: [] for case_id in expected_case_ids}
    for record in records:
        case_id = str(_sequence_value(record, "case_id"))
        mode = str(_sequence_value(record, "mode"))
        requested_horizon = _sequence_value(record, "requested_horizon")
        if mode == "rolling_origin" and requested_horizon != "full":
            continue
        if case_id not in by_case:
            message = "Transient prediction validity includes an unexpected case."
            raise ValueError(message)
        validity = _sequence_value(record, "prediction_validity")
        if not isinstance(validity, Mapping):
            message = "Transient sequence prediction validity must be a mapping."
            raise TypeError(message)
        by_case[case_id].append(validity)
    case_evidence = {
        case_id: transient_validity.aggregate_case_prediction_validity(
            case_id=case_id,
            records=values,
        )
        for case_id, values in by_case.items()
    }
    return _role_prediction_validity_evidence(
        case_evidence,
        expected_case_ids=expected_case_ids,
    )


def _validate_sequence_inventory(
    records: Sequence[object],
    unavailable_horizons: Sequence[Mapping[str, Any]],
    *,
    expected_cases: set[str],
    dataset_role: sequence_artifact.DatasetRole,
    evaluation_step: artifact_plan.EvaluationStep,
) -> None:
    """Require the exact generated mode, origin, horizon, and unavailability inventory at the role's evaluated step."""
    step_h = evaluation_step.time_step_h
    if (
        {str(_sequence_value(record, "case_id")) for record in records} != expected_cases
        or any(_sequence_value(record, "dataset_role") != dataset_role for record in records)
        or any(
            (step := cast("Mapping[str, Any]", _sequence_value(record, "identity"))["evaluation_step"])["time_step_h"] != step_h
            or step["step_mode"] != evaluation_step.step_mode
            for record in records
        )
    ):
        message = "Transient artifact sequence inventory contradicts saved case membership, role or evaluated step."
        raise ValueError(message)
    expected_records: set[tuple[str, str, int, float | str, int]] = set()
    expected_unavailable: set[str] = set()
    for case_id in expected_cases:
        case_records = tuple(record for record in records if _sequence_value(record, "case_id") == case_id)
        supports = {
            (
                int(_sequence_value(record, "trajectory_length")),
                float(_sequence_value(record, "last_regular_time_h")),
                cast("Mapping[str, Any]", _sequence_value(record, "identity"))["evaluation_step"]["stored_interval_h"],
            )
            for record in case_records
        }
        if len(supports) != 1:
            message = f"Transient artifact sequence inventory has inconsistent chain support for {case_id!r}."
            raise ValueError(message)
        trajectory_length, last_regular_time_h, interval_h = next(iter(supports))
        slots, unavailable = sequence_artifact.case_inventory(
            case_id=case_id,
            dataset_role=dataset_role,
            evaluation_step={**evaluation_step.as_dict(), "stored_interval_h": interval_h},
            trajectory_length=trajectory_length,
            last_regular_time_h=last_regular_time_h,
        )
        expected_records.update((case_id, *slot) for slot in slots)
        expected_unavailable.update(common.serialization.canonical_json_sha256(item.as_dict()) for item in unavailable)
    actual_records = {
        (
            str(_sequence_value(record, "case_id")),
            str(_sequence_value(record, "mode")),
            int(_sequence_value(record, "origin_index")),
            _sequence_value(record, "requested_horizon"),
            int(_sequence_value(record, "available_horizon")),
        )
        for record in records
    }
    if len(actual_records) != len(records) or actual_records != expected_records:
        message = "Transient artifact sequence inventory lacks or adds required mode/origin/horizon records."
        raise ValueError(message)
    actual_unavailable = {common.serialization.canonical_json_sha256(item) for item in unavailable_horizons}
    if len(actual_unavailable) != len(unavailable_horizons) or actual_unavailable != expected_unavailable:
        message = "Transient artifact sequence inventory has incomplete or contradictory horizon-unavailability evidence."
        raise ValueError(message)


def _validate_role_spatial_representation(
    loaded: sequence_artifact.LoadedTransientSequenceArtifact | sequence_artifact.TransientSequenceArtifactIndex,
    *,
    completed: Mapping[str, Any],
    expected_cases: set[str],
) -> None:
    """Bind role and record grid evidence to exact completed-run spatial owners."""
    evidence = loaded.provenance.get("spatial_representation")
    required = {
        "inference_contract",
        "source_grid",
        "training_grid",
        "evaluation_grid",
        "checkpoint_identity",
        "architecture_compatibility",
        "scaling_compatibility",
        "field_alignment",
        "case_grids",
    }
    if not isinstance(evidence, Mapping) or set(evidence) != required:
        message = "Transient artifact role spatial evidence does not match the current schema."
        raise ValueError(message)
    training, evaluation = resolve_transient_artifact_spatial_representations(completed)
    expected_checkpoint = {
        "identity": dict(cast("Mapping[str, Any]", completed["checkpoint_identity"])),
        "best_checkpoint_sha256": completed["selected_checkpoint_sha256"],
        "best_checkpoint_epoch": completed["selected_checkpoint_epoch"],
    }
    expected_fields = {
        "dynamic_fields": list(sequence_artifact.STATE_ORDER),
        "static_fields": list(sequence_artifact.STATIC_ORDER),
        "coordinates": ["x", "y"],
        "model_input": "evaluation_grid",
        "reference": "evaluation_grid",
        "prediction": "evaluation_grid",
        "interpolation": "forbidden",
    }
    if (
        evidence["inference_contract"] != "transient_physical_rollout_evaluation_grid"
        or evidence["source_grid"] != {"shape": list(training.source_shape), "owner": "canonical_generation_dataset_package"}
        or evidence["training_grid"] != training.as_dict()
        or evidence["evaluation_grid"] != evaluation.as_dict()
        or evidence["checkpoint_identity"] != expected_checkpoint
        or evidence["field_alignment"] != expected_fields
    ):
        message = "Transient artifact role spatial identity is stale or incompatible."
        raise ValueError(message)
    scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(cast("Mapping[str, Any]", completed["normalizer_state"]))
    expected_scaling = scaling.assess_spatial_compatibility(evaluation.represented_shape)
    if evidence["scaling_compatibility"] != expected_scaling:
        message = "Transient artifact scaling compatibility decision is stale or incompatible."
        raise ValueError(message)
    config = cast("Mapping[str, Any]", completed["config"])
    expected_architecture = learning.models.factory.assess_transient_model_spatial_compatibility(
        config,
        training_shape=training.represented_shape,
        evaluation_shape=evaluation.represented_shape,
    )
    architecture = evidence["architecture_compatibility"]
    if not isinstance(architecture, Mapping):
        message = "Transient artifact architecture compatibility evidence must be a mapping."
        raise TypeError(message)
    if architecture.get("decision") not in {"SUPPORTED_EXACTLY", "SUPPORTED_WITH_CONTRACT"}:
        message = "Transient artifact architecture compatibility is unresolved or unsupported."
        raise ValueError(message)
    expected_without_proof = {key: value for key, value in expected_architecture.items() if key != "forward_output_shape_proof"}
    actual_without_proof = {key: value for key, value in architecture.items() if key != "forward_output_shape_proof"}
    if actual_without_proof != expected_without_proof:
        message = "Transient artifact architecture compatibility decision is stale or incompatible."
        raise ValueError(message)
    proof = architecture.get("forward_output_shape_proof")
    if evaluation.represented_shape == training.represented_shape:
        if proof != "checkpoint_training_shape_contract":
            message = "Exact-shape artifact inference lacks its checkpoint Training-shape proof."
            raise ValueError(message)
    else:
        model = config.get("model")
        params = model.get("params") if isinstance(model, Mapping) else None
        input_channels = params.get("in_channels") if isinstance(params, Mapping) else None
        if not isinstance(model, Mapping) or isinstance(input_channels, bool) or not isinstance(input_channels, int) or input_channels < 1:
            message = "Cross-resolution artifact proof requires resolved model kind and positive in_channels."
            raise TypeError(message)
        expected_proof = {
            "kind": "synthetic_single_step_exact_output",
            "input_shape": [1, input_channels, *evaluation.represented_shape],
            "output_shape": [1, len(sequence_artifact.STATE_ORDER), *evaluation.represented_shape],
            "hidden_state_scope": "single_request" if learning.models.factory.carries_hidden_state(model.get("kind")) else "not_applicable",
        }
        if proof != expected_proof:
            message = "Cross-resolution artifact inference lacks exact requested-grid output-shape proof."
            raise ValueError(message)
    case_grids = evidence["case_grids"]
    if not isinstance(case_grids, Mapping) or set(case_grids) != expected_cases:
        message = "Transient artifact case-grid provenance does not cover exact case membership."
        raise ValueError(message)
    records: Sequence[object] = loaded.records if isinstance(loaded, sequence_artifact.LoadedTransientSequenceArtifact) else loaded.summaries
    for record in records:
        case_id = str(_sequence_value(record, "case_id"))
        identity = cast("Mapping[str, Any]", _sequence_value(record, "identity"))
        case_grid = identity.get("spatial_representation")
        if case_grid != case_grids.get(case_id):
            message = "Transient artifact record and role-level case-grid identities disagree."
            raise ValueError(message)
        if (
            not isinstance(case_grid, Mapping)
            or case_grid.get("source_shape") != list(evaluation.source_shape)
            or case_grid.get("evaluation_shape") != list(evaluation.represented_shape)
            or case_grid.get("index_identity_sha256") != evaluation.index_identity_sha256
            or case_grid.get("reference_grid_identity_sha256") != case_grid.get("prediction_grid_identity_sha256")
        ):
            message = "Transient artifact case grid contradicts the requested Evaluation representation."
            raise ValueError(message)


def _saved_b_statistics(record: object) -> object:
    """Return the cumulative statistics of a saved autonomous B record, None unless every transition is computed and finite."""
    if isinstance(record, sequence_artifact.TransientSequenceRecord):
        cumulative: object = _record_metric_statistics(record)["cumulative"]
    else:
        statistics = _sequence_value(record, "metric_statistics") if record is not None else None
        cumulative = statistics.get("cumulative") if isinstance(statistics, Mapping) else None
    return cumulative.get("statistics") if isinstance(cumulative, Mapping) and cumulative.get("available") is True else None


def _sample_counts(state: Mapping[str, Any]) -> tuple[object, ...]:
    """Return the scope and sample counts of one case's sufficient statistics: per field, and its moisture and state counts."""
    columns = [learning.metrics.metrics.CASE_STATISTICS.index(name) for name in ("count", "h1_count")]
    fields = [[row[column] for column in columns] for row in state["field_statistics"]]
    return state["scope"], fields, state["w_gr_count"], state["bulk_moisture_valid_count"] + state["bulk_moisture_unavailable_count"]


def _validate_pipeline_record(
    pipeline: Mapping[str, Any],
    *,
    records: Sequence[object],
    expected_cases: set[str],
    completed: Mapping[str, Any],
) -> Mapping[str, Mapping[str, Any]] | None:
    """
    Admit the role's pipeline record and return its per-case C evidence, None for a record without an airflow run.

    That record must be exactly the B-only record. A C record names the complete airflow run identity, binds every
    paired case to its saved complete autonomous B record (B/A equal to that record's statistics, C/A and C/B of its
    scope and sample counts) and must equal its recomputation from the per-case evidence.
    """
    if "airflow_run" not in pipeline:
        if dict(pipeline) != _b_only_pipeline_analysis():
            message = "Transient pipeline record without an airflow run must be exactly the B-only record."
            raise ValueError(message)
        return None
    cases = pipeline.get("cases")
    airflow_run = pipeline["airflow_run"]
    if not isinstance(cases, Mapping) or set(cases) != expected_cases:
        message = "Transient pipeline C evidence does not cover exact case membership."
        raise ValueError(message)
    if (
        not isinstance(airflow_run, Mapping)
        or set(airflow_run) != learning.inference.context.STEADY_RUN_IDENTITY_FIELDS
        or any(not isinstance(value, str) or not value for value in airflow_run.values())
    ):
        message = "Transient pipeline C record lacks the complete airflow run identity."
        raise ValueError(message)
    materials = {
        str(_sequence_value(record, "case_id")): str(cast("Mapping[str, Any]", _sequence_value(record, "identity"))["material_family"])
        for record in records
    }
    expected = _pipeline_analysis(airflow_run, cases, materials=materials, normalizer_state=cast("Mapping[str, Any]", completed["normalizer_state"]))
    saved_b = {str(_sequence_value(record, "case_id")): record for record in records if _sequence_value(record, "mode") == "autonomous_full"}
    for case_id, case in expected["cases"].items():
        statistics = case["statistics"]
        if case["status"] == "paired" and (
            _saved_b_statistics(saved_b.get(case_id)) != statistics["b_vs_a"]
            or any(_sample_counts(statistics[name]) != _sample_counts(statistics["b_vs_a"]) for name in ("c_vs_a", "c_vs_b"))
        ):
            message = f"Transient pipeline C evidence of case {case_id!r} is not bound to its saved complete autonomous B record."
            raise ValueError(message)
    if json.loads(json.dumps(expected, allow_nan=False)) != json.loads(json.dumps(dict(pipeline), allow_nan=False)):
        message = "Transient pipeline C record contradicts its recomputation from per-case evidence."
        raise ValueError(message)
    return cast("Mapping[str, Mapping[str, Any]]", expected["cases"])


def _validate_transient_role_evidence(
    loaded: (sequence_artifact.LoadedTransientSequenceArtifact | sequence_artifact.TransientSequenceArtifactIndex),
    *,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
    bounded: bool = False,
) -> None:
    """Bind eager or indexed sequence evidence to one exact completed run role; ``bounded`` names a scoped artifact in its refusals."""
    _reject_trial(completed)
    loaded_role = (loaded.dataset_name, loaded.dataset_role)
    if loaded.provenance["dataset"] != role.dataset_provenance() or loaded_role != (role.dataset_name, role.dataset_role):
        message = "Transient artifact Dataset provenance contradicts saved complete-case membership."
        raise ValueError(message)
    run = loaded.provenance["run"]
    expected_run = {
        "name": completed["scientific_run_name"],
        "effective_config_digest": completed["effective_config_digest"],
        "checkpoint_identity": dict(cast("Mapping[str, Any]", completed["checkpoint_identity"])),
        "best_checkpoint_sha256": completed["selected_checkpoint_sha256"],
        "best_checkpoint_epoch": completed["selected_checkpoint_epoch"],
        "normalizer_sha256": completed["normalizer_sha256"],
        "parent_experiment": _parent_experiment_evidence(completed),
    }
    if run != expected_run:
        message = "Transient artifact run/checkpoint/scaling identity is stale or incompatible."
        raise ValueError(message)
    if loaded.provenance.get("lineage") != _lineage(completed):
        message = "Transient artifact Training lineage is stale or incompatible."
        raise ValueError(message)
    expected_cases = {case_id for case_ids in role.case_ids_by_source for case_id in case_ids}
    _validate_role_spatial_representation(loaded, completed=completed, expected_cases=expected_cases)
    records: Sequence[object] = loaded.records if isinstance(loaded, sequence_artifact.LoadedTransientSequenceArtifact) else loaded.summaries
    if role.evaluation_step is None:
        message = "A transient artifact role must name its evaluated model step."
        raise ValueError(message)
    _validate_sequence_inventory(
        records,
        loaded.unavailable_horizons,
        expected_cases=expected_cases,
        dataset_role=role.dataset_role,
        evaluation_step=artifact_plan.admit_evaluation_step(completed, role.evaluation_step),
    )
    simulation_records: set[str] = set()
    pt_identities: defaultdict[str, set[object]] = defaultdict(set)
    for record in records:
        record_case_id = str(_sequence_value(record, "case_id"))
        identity = cast("Mapping[str, Any]", _sequence_value(record, "identity"))
        simulation = identity.get("simulation_identity")
        package_case_id = simulation.get("package_case_id") if isinstance(simulation, Mapping) else None
        if package_case_id != record_case_id:
            message = "Transient artifact sequence record lost its qualified Dataset package identity."
            raise ValueError(message)
        if identity.get("dataset_identity") != _case_dataset_identity(role, record_case_id):
            message = "Transient artifact sequence record names a Dataset source that contradicts its saved split part."
            raise ValueError(message)
        simulation_records.add(record_case_id)
        pt_identities[record_case_id].add(identity.get("pt_payload_identity"))
    if simulation_records != expected_cases:
        message = "Transient artifact sequence records do not cover exact saved complete-case membership."
        raise ValueError(message)
    evaluation = loaded.provenance.get("evaluation")
    if not isinstance(evaluation, Mapping):
        message = "Transient artifact Evaluation provenance must be a mapping."
        raise TypeError(message)
    expected_prediction_validity = _role_prediction_validity_from_records(
        records,
        expected_case_ids=expected_cases,
    )
    if evaluation.get("prediction_validity") != expected_prediction_validity:
        message = "Transient role prediction validity contradicts persisted sequence evidence."
        raise ValueError(message)
    completed_config = completed.get("config")
    if not isinstance(completed_config, Mapping):
        message = "Completed transient evidence must retain its resolved configuration."
        raise TypeError(message)
    evaluation_config = completed_config.get("evaluation")
    if not isinstance(evaluation_config, Mapping):
        message = "Completed transient configuration must retain Evaluation settings."
        raise TypeError(message)
    step_protocol = _step_protocol(completed_config, role)
    expected_protocol_identity = step_protocol["config_identity"]
    expected_protocol = {
        **step_protocol,
        "metrics": evaluation_config.get("metrics"),
        "objective": evaluation_config.get("objective"),
        "modes": list(sequence_artifact.EVALUATION_MODES),
        "rolling_origin_policy": sequence_artifact.ROLLING_ORIGIN_POLICY,
        "recurrent_state_policy": sequence_artifact.RECURRENT_STATE_POLICY,
    }
    if any(evaluation.get(key) != value for key, value in expected_protocol.items()):
        message = "Transient artifact Evaluation protocol is stale or incompatible."
        raise ValueError(message)
    record_protocol_identities = {
        cast("Mapping[str, Any]", _sequence_value(record, "identity")).get("evaluation_config_identity") for record in records
    }
    if record_protocol_identities != {expected_protocol_identity}:
        message = "Transient sequence records contradict the completed-run Evaluation protocol."
        raise ValueError(message)
    if evaluation.get("process_diagnostic_policy") != _process_diagnostic_policy():
        message = "Transient artifact process-diagnostic policy is stale or incompatible."
        raise ValueError(message)
    pipeline = evaluation.get("pipeline_analysis")
    if not isinstance(pipeline, Mapping):
        message = "Transient artifact pipeline record must be a mapping."
        raise TypeError(message)
    pipeline_cases = _validate_pipeline_record(pipeline, records=records, expected_cases=expected_cases, completed=completed)
    if contracts.validate_runtime_provenance(loaded.provenance.get("runtime")) != 1:
        message = "Transient artifacts are generated one rollout case at a time (inference_batch_size 1)."
        raise ValueError(message)
    timing_block = artifact_timing.timing_block(loaded.provenance, records=frozenset({"report", "component_availability"}), bounded=bounded)
    _validate_role_timing_evidence(
        timing_block,
        expected_cases=expected_cases,
        pt_identities=pt_identities,
        expected_validity=expected_prediction_validity["cases"],
        pipeline_cases=pipeline_cases,
    )


def validate_transient_role_artifact(
    root: Path | str,
    *,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
) -> sequence_artifact.LoadedTransientSequenceArtifact:
    """Admit every payload and bind it to exact completed-run role evidence."""
    loaded = sequence_artifact.load_transient_sequence_artifact(root)
    _validate_transient_role_evidence(loaded, completed=completed, role=role)
    return loaded


def validate_staged_transient_role_artifact(
    index: sequence_artifact.TransientSequenceArtifactIndex,
    *,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
) -> sequence_artifact.TransientSequenceArtifactIndex:
    """Bind writer-admitted private staging evidence without rereading payload bytes."""
    if not isinstance(
        index,
        sequence_artifact.TransientSequenceArtifactIndex,
    ):
        message = "Transient staging validation requires one admitted sequence index."
        raise TypeError(message)
    sequence_artifact.validate_transient_sequence_payload_inventory(index)
    _validate_transient_role_evidence(index, completed=completed, role=role)
    return index


def validate_scoped_transient_role_artifact_index(
    root: Path | str,
    *,
    completed: Mapping[str, Any],
    saved_role: artifact_plan.ArtifactRolePlan,
) -> sequence_artifact.TransientSequenceArtifactIndex:
    """Admit one exact selected-case subset without treating it as canonical coverage."""
    loaded = sequence_artifact.load_transient_sequence_artifact_index(root)
    evaluation = loaded.provenance.get("evaluation")
    scope = evaluation.get("scope") if isinstance(evaluation, Mapping) else None
    if not isinstance(scope, Mapping) or set(scope) != {
        "kind",
        "canonical_publication_eligible",
        "selected_case_ids",
        "saved_case_ids_by_source",
    }:
        message = "Scoped transient artifact lacks its exact selected-case scope."
        raise ValueError(message)
    selected_case_ids = scope["selected_case_ids"]
    saved_case_ids = scope["saved_case_ids_by_source"]
    if (
        scope["kind"] != "selected_cases"
        or scope["canonical_publication_eligible"] is not False
        or saved_case_ids != [list(values) for values in saved_role.case_ids_by_source]
        or not isinstance(selected_case_ids, list)
        or not selected_case_ids
        or len(selected_case_ids) != len(set(selected_case_ids))
        or any(not isinstance(case_id, str) or not case_id for case_id in selected_case_ids)
    ):
        message = "Scoped transient artifact scope contradicts saved role evidence."
        raise ValueError(message)
    selected_role = select_transient_role_cases(
        saved_role,
        selected_case_ids,
    )
    sequence_artifact.validate_transient_sequence_payload_inventory(loaded)
    _validate_transient_role_evidence(loaded, completed=completed, role=selected_role, bounded=True)
    return loaded


def validate_transient_role_artifact_index(
    root: Path | str,
    *,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
) -> sequence_artifact.TransientSequenceArtifactIndex:
    """Admit manifest evidence without opening numerical arrays until selected."""
    loaded = sequence_artifact.load_transient_sequence_artifact_index(root)
    return validate_staged_transient_role_artifact(loaded, completed=completed, role=role)
