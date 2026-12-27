"""Generate and validate transient sequence artifacts through current project owners.

Responsibilities:
  - Reopen the parts of a shared artifact role plan and enforce their saved identity and complete-case membership
  - Generate bounded case inference, metric and timing evidence through maintained owners
  - Cross-check each whole stored Dataset case against its canonical Generation case on the Evaluation grid: every
    regular state and time, the clock and exact stop, the schedule nodes, T_amb, the static and scalar conditioning
  - Assemble the inlet air, source-air temperature and airflow behind each case's practical measures
  - Record the extent B's and C's completed model calls reached; compare drying and full-pipeline clocks with COMSOL
    only when that extent is the last stored regular time, keeping the measured clocks either way
  - Delegate sequence staging and bind canonical or explicit selected-case artifacts to the run, Dataset role and
    Evaluation protocol they must answer; their bytes are bound by digests, not computed again
  - Stamp the running analysis producer and resume a partial stage only under the identity that started it (run, role,
    step, analysis code, timing hardware and airflow run)
  - On request, run condition C per case (the drying surrogate on the airflow a steady run predicts) and record its
    paired C/A, C/B and B/A errors, the upstream airflow error and the full-pipeline timing of paired cases
  - With condition C also solve D per case, whatever became of C (the classical solvers for airflow and drying, per solver
    setting), and record its error against A, the drying time of its own course and its clock

Design principles:
  - Saved membership order and training identity bind every artifact role
  - Training and Evaluation spatial representations remain explicit
  - A selected-case subset records its own case membership, so it is never admitted as the complete role
  - C never uses COMSOL airflow and B never predicted airflow; a case C cannot run is excluded with its reason, B unaffected
  - The classical solver is a competitor, never a reference: a case it cannot solve keeps its message and is counted, never replaced
  - The airflow run is bound by its recorded identity, never its folder

This module does NOT:
  - Implement models, scaling or alternative Dataset storage readers
  - Publish the final run-owned target or contact tracking services
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from src import common, datasets, domain, experiments, learning
from src.analysis import classical_solvers
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract
from src.analysis.evaluation import evaluation_transient_artifact as sequence_artifact
from src.analysis.evaluation import evaluation_transient_metrics as transient_metrics
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.analysis.evaluation import evaluation_transient_timing as transient_timing
from src.datasets.packages import dataset_packages_generated_batch as generated_batch
from src.domain.physics import domain_physics_transient_drying as physics
from src.experiments import experiments_matched_budget as matched_budget
from src.experiments import experiments_run_identity as run_identity
from src.generation.runtime import generation_runtime_node as runtime_node
from src.learning.transient import learning_transient_handoff as transient_handoff

from . import analysis_artifact_classical as classical_cases
from . import analysis_artifact_contracts as contracts
from . import analysis_artifact_performance as artifact_performance
from . import analysis_artifact_plan as artifact_plan
from . import analysis_artifact_timing as artifact_timing

if TYPE_CHECKING:
    from src.datasets.runtime.dataset_runtime_transient import TransientPhysicalDataset
    from src.learning.inference.learning_inference import SteadyModelContext
    from src.learning.learning_device import DeviceResolution

_TIMING_REPETITIONS = 3
_CANONICAL_COMPLETION_CONTEXT_FIELDS = frozenset(
    {
        "final_bulk_moisture_wb",
        "target_moisture_wb",
    }
)
# The drying benchmark's warm-up count, so the airflow and drying components are warmed alike.
_AIRFLOW_WARMUP_PASSES = 1
_PIPELINE_CONDITIONS = ("A_comsol_reference", "B_drying_on_comsol_airflow", "C_drying_on_airflow_no", "D_classical")
_PIPELINE_COMPOSITION = "per repetition: warmed steady forward plus warmed prepared drying rollout wall on the predicted airflow"
# The airflow and full-pipeline timing lines with their reasons in a build without an airflow run, and the reason of D's lines there.
_PIPELINE_TIMING_REASONS = {
    "airflow_no_model_seconds": "compatible_airflow_model_not_selected",
    "surrogate_pipeline_end_to_end_seconds": "complete_airflow_to_drying_pipeline_not_selected",
}
_CLASSICAL_NOT_RUN = "classical_solver_runs_only_with_an_airflow_run"
# Why a complete rollout is not compared with COMSOL: its chain ends before the last stored regular time COMSOL solved to.
_SHORT_CHAIN_REASON = "model_rollout_ends_before_last_stored_regular_time"


@dataclass(frozen=True, slots=True)
class AirflowRequest:
    """The steady run whose predicted airflow drives condition C: its recorded identity and its directory, a locator only."""

    run_dir: Path
    identity: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _PipelineCaseRun:
    """Conditions C and D of one case: their evidence, the airflow and benchmark behind C's timing, C's work and extent, and D's clocks."""

    evidence: Mapping[str, Any]
    airflow: learning.inference.airflow.CaseAirflow | None
    benchmark: rollout.TransientRolloutBenchmark | None
    forward_calls: int
    timed_forward_calls: int
    model_seconds: float
    support: Mapping[str, Any] | None = None
    classical: Mapping[str, Any] | None = None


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


def case_conditions(admitted: Any, stored: datasets.contracts.transient.StoredTransientCase) -> domain.drying_measures.CaseConditions:
    """
    Return the inlet air, the airflow and the bed of one stored case for its practical measures.

    The inlet air is the case's stored schedule, the airflow its COMSOL velocity and gauge pressure on the inlet row over the box
    depth, the bed that of the admitted Source and the source air that of its schedule record. The nodes are those of inlet and
    source air, because a start-up ramp replaces weather knots in the inlet table at which the source air still turns.
    """
    payload = admitted.case.metadata_payload()
    record = payload["schedule_diagnostics"]
    grid = record["boundary_handoff"]["canonical_regular_grid"]
    knots = np.linspace(grid["start_h"], grid["stop_h"], grid["node_count"])
    hours = np.union1d(stored.schedule.times_h, knots)
    T_in, omega_in = stored.schedule.at(hours).T
    static = dict(zip(sequence_artifact.STATIC_ORDER, stored.static.astype(np.float64), strict=True))
    x = static["x"][0]
    return domain.drying_measures.CaseConditions(
        hours=hours,
        T_in=T_in,
        omega_in=omega_in,
        T_source=np.interp(hours, knots, record["source_air_temperature_K"]),
        volume_flow=float(payload["spatial_diagnostics"]["geometry"]["Lz"] * np.trapezoid(static["v"][0], x)),
        gauge_pressure=float(np.trapezoid(static["p"][0], x) / (x[-1] - x[0])),
        p_ref=float(record["conversion_pressure"]["value"]),
        rho_bu_dry=static["rho_bu_dry"],
        cell_weights=transient_metrics.trapezoidal_cell_weights(static["rho_bu_dry"].shape),
        f_surf=float(stored.scalars[sequence_artifact.SCALAR_ORDER.index("f_surf")]),
    )


def _matched_budget_receipt(completed: Mapping[str, Any], parent: Mapping[str, Any]) -> dict[str, Any]:
    """Bind a matched B/A1 leaf to the immutable B receipt and common A0 manifest."""
    config = cast("Mapping[str, Any]", completed["config"])
    run_dir = cast("Path", completed["run_dir"])
    parent_evidence = _parent_experiment_evidence(completed)
    if parent_evidence["kind"] != "grouped":
        msg = "Matched branch artifact requires its validated grouped parent experiment."
        raise ValueError(msg)
    record_path = run_dir.parent / "experiment.json"
    output_root = common.paths.resolve_config_output_root(config, run_dir)
    located = run_identity.load_readonly_transient_experiment_record(record_path, experiments_root=output_root)
    record = located["record"]
    if record.get("topology") != "a0_to_b_and_a1":
        msg = "Matched branch artifact requires the declared A0 matched-branch topology."
        raise ValueError(msg)
    children = run_identity.experiment_children(record, config)
    a0_run, b_run = (
        run_identity.resolve_readonly_experiment_child(record, children[stage], marker=record_path, output_root=output_root)
        for stage in ("stage_a0", "stage_b")
    )
    manifest_path = a0_run / transient_handoff.HANDOFF_DIRECTORY / "manifest.json"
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
    if config["training"]["comparison_arm"] == "b" and receipt["best_checkpoint_sha256"] != completed["selected_checkpoint_sha256"]:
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
        "output_form": model["output"],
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
        "spatial_representation": sequence_artifact.build_transient_spatial_identity(case.static_conditioning),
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
    pipeline_repetitions, pipeline_cold, pipeline_unavailable = _pipeline_timing(pipeline)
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
    full_support = abs(last_regular - extent) <= domain.time_axis.TIME_TOLERANCE_H
    return {"represented_extent_h": extent, "last_regular_time_h": last_regular, "full_support": full_support}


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


def _pipeline_timing(pipeline: _PipelineCaseRun | None) -> tuple[dict[str, tuple[float, ...]], dict[str, float], dict[str, str]]:
    """
    Return one case's timing lines of C and D: the durations of each available line, the cold values, and the reason of each missing line.

    C's lines are the steady forward and, per repetition, its sum with C's prepared-rollout wall. Only a paired case has them, any other
    has C's exclusion as their reason. D has one line per solver setting, the one timed solve of airflow plus drying, whatever became of
    C; a failed setting has the solver's message as its reason. A clock compares with COMSOL only when the chain reached the last stored
    regular time.
    """
    if pipeline is None:
        return {}, {}, {**_PIPELINE_TIMING_REASONS, **dict.fromkeys(transient_timing.CLASSICAL_COMPONENTS.values(), _CLASSICAL_NOT_RUN)}
    repetitions: dict[str, tuple[float, ...]] = {}
    cold: dict[str, float] = {}
    unavailable: dict[str, str] = {}
    airflow, benchmark = pipeline.airflow, pipeline.benchmark
    if airflow is None or benchmark is None or pipeline.evidence["status"] != "paired":
        unavailable.update(dict.fromkeys(_PIPELINE_TIMING_REASONS, str(pipeline.evidence["reason"])))
    else:
        repetitions["airflow_no_model_seconds"] = tuple(airflow.warmed_model_seconds)
        cold["airflow_no_model_seconds"] = airflow.cold_model_seconds
        if pipeline.support is not None and pipeline.support["full_support"]:
            walls = benchmark.warmed_prepared_rollout_wall_seconds
            repetitions["surrogate_pipeline_end_to_end_seconds"] = tuple(
                forward + wall for forward, wall in zip(airflow.warmed_model_seconds, walls, strict=True)
            )
            cold["surrogate_pipeline_end_to_end_seconds"] = airflow.cold_model_seconds + benchmark.cold_prepared_rollout_wall_seconds
        else:
            unavailable["surrogate_pipeline_end_to_end_seconds"] = _SHORT_CHAIN_REASON
    classical = pipeline.classical or {}
    for name, line in transient_timing.CLASSICAL_COMPONENTS.items():
        reason = pipeline.evidence["classical"][name]["reason"]
        if reason is None and classical["full_support"]:
            repetitions[line] = (classical["seconds"][name],)
        else:
            unavailable[line] = reason or _SHORT_CHAIN_REASON
    return repetitions, cold, unavailable


def _pipeline_components(pipeline: _PipelineCaseRun | None) -> dict[str, dict[str, Any]]:
    """Return the per-case component evidence of the airflow model, the full surrogate pipeline and the classical solver."""
    if pipeline is None:
        return {
            "airflow_model": {"available": False, "reason": _PIPELINE_TIMING_REASONS["airflow_no_model_seconds"]},
            "surrogate_pipeline": {"available": False, "reason": _PIPELINE_TIMING_REASONS["surrogate_pipeline_end_to_end_seconds"]},
            "classical_solver": {"available": False, "reason": _CLASSICAL_NOT_RUN},
        }
    airflow, benchmark = pipeline.airflow, pipeline.benchmark
    airflow_model: dict[str, Any] = {"available": False, "reason": pipeline.evidence["reason"]}
    surrogate_pipeline = dict(airflow_model)
    if airflow is not None:
        airflow_model = {
            "available": True,
            "source": "steady_operator_forward_benchmark",
            "clock": "time.perf_counter between device synchronizations",
            "cold_model_seconds": airflow.cold_model_seconds,
            "warmed_model_seconds": list(airflow.warmed_model_seconds),
        }
    if benchmark is not None and pipeline.evidence["status"] == "paired":
        surrogate_pipeline = {
            "available": True,
            "composition": _PIPELINE_COMPOSITION,
            **dict(pipeline.support or {}),
            "c_cold_prepared_rollout_wall_seconds": benchmark.cold_prepared_rollout_wall_seconds,
            "c_warmed_prepared_rollout_wall_seconds": list(benchmark.warmed_prepared_rollout_wall_seconds),
        }
    return {"airflow_model": airflow_model, "surrogate_pipeline": surrogate_pipeline, "classical_solver": dict(pipeline.classical or {})}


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


def _add_classical_case(
    run: _PipelineCaseRun,
    prepared: rollout.PreparedTransientEvaluationCase,
    stored: datasets.contracts.transient.StoredTransientCase,
    *,
    admitted: learning.inference.airflow.AdmittedAirflowCase,
    fixed: Mapping[str, Any],
    b_full: sequence_artifact.TransientSequenceRecord,
) -> _PipelineCaseRun:
    """
    Solve condition D for one case and return ``run`` with D's evidence and clocks beside those of C, on which D does not depend.

    Every solver setting solves airflow and drying in the build's one-core process, up to its own end within the steps B has. One that
    fails has the solver's message as its reason and neither statistics against A nor drying evidence nor a clock. ``prepared`` is B's
    case, ``admitted`` names its Source with permeability and inlet pressure, and ``fixed`` holds the fixed values its Dataset records.
    """
    case, task = prepared.case, domain.tasks.registry.get_task(datasets.preprocessing.normalization.STEADY_TASK)
    inputs = generated_batch.interpret_admitted_source_case(admitted.admitted, package_case_id=case.case_id, task=task)[1]
    solved = classical_cases.one_core_worker().submit(
        classical_cases.solve_case,
        replace(stored, states=stored.states[:1], state_time=stored.state_time[:1], exact_stop_time=None, exact_stop_state=None),
        classical_solvers.flow.FlowProblem.from_inputs(dict(zip(task.input_names, inputs.numpy(), strict=True))),
        physics.drying_fixed_values(fixed),
        classical_solvers.drying.SETTINGS,
        times=case.horizon_times[: prepared.horizon_request.length + 1],
        calls=case.transition_count,
        rule={"target_wet_basis": b_full.target["target_moisture_wb"], "target_fraction_limit": b_full.target["limit"]},
    )
    evidence, states, seconds = solved.result()
    for name, item in evidence.items():
        item["statistics"] = _scope_statistics("cumulative", states[name], b_full.reference_states[1:], record=b_full) if name in states else None
    clocks = {"available": bool(seconds), "cores": 1, "cpu_model": runtime_node.read_cpu_model(), "seconds": seconds}
    return replace(run, evidence={**run.evidence, "classical": evidence}, classical={**clocks, **_represented_support(case, case.transition_count)})


def _b_only_pipeline_analysis() -> dict[str, Any]:
    """Return the pipeline record of a build without an airflow run: C and D unavailable, each with its reasons."""
    return {
        "conditions": list(_PIPELINE_CONDITIONS),
        "c_available": False,
        "c_unavailable_reasons": [
            "compatible_airflow_checkpoint_not_selected",
            "compatible_airflow_normalizer_not_selected",
            "compatible_airflow_task_and_case_mapping_not_selected",
        ],
        "classical_unavailable_reason": _CLASSICAL_NOT_RUN,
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
    Build the role's pipeline record of conditions C and D from its per-case evidence.

    Every value covers the paired cases only (complete B and C rollouts), cases equal within a material and materials
    equal: B/A, C/A, C/B and D/A per solver setting as the drying objective, and the upstream airflow error per field and as their
    mean. Of all cases, whatever became of C, ``classical`` counts per setting the paired ones D solved, which D/A compares, those it
    solved outside this comparison, and those its solver failed on.
    """
    paired = [case_id for case_id in sorted(cases) if cases[case_id]["status"] == "paired"]
    fields = learning.inference.airflow.AIRFLOW_FIELDS
    upstream = {
        field: learning.metrics.metrics.material_case_mean((materials[case_id], cases[case_id]["airflow_relative_l2"][field]) for case_id in paired)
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
        "support": {"case_count": len(cases), "paired_case_count": len(paired), "excluded_case_count": len(cases) - len(paired)},
        "cases": dict(cases),
        "upstream_airflow_relative_l2": upstream,
        "upstream_airflow_error": sum(values) / len(values) if len(values) == len(fields) else None,
        "classical": {},
    }

    def objective(states: Mapping[str, Mapping[str, Any]]) -> float:
        scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(normalizer_state)
        cases = (
            transient_metrics.TransientMetricAccumulator.from_state_dict(state).case_statistics(case_id, materials[case_id])
            for case_id, state in states.items()
        )
        return transient_metrics.drying_objective(cases, train_scales=contracts.output_scales(scaling, output_fields=sequence_artifact.STATE_ORDER))

    if paired:
        statistics = {name: {case_id: cases[case_id]["statistics"][name] for case_id in paired} for name in ("b_vs_a", "c_vs_a", "c_vs_b")}
        record["metrics"] = {
            transient_metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE: {
                "drying_surrogate_error": objective(statistics["b_vs_a"]),
                "complete_pipeline_error": objective(statistics["c_vs_a"]),
                "airflow_substitution_discrepancy": objective(statistics["c_vs_b"]),
            }
        }
    for name in classical_solvers.drying.SETTINGS:
        solved = {case_id: item["classical"][name]["statistics"] for case_id, item in cases.items() if item["classical"][name]["reason"] is None}
        compared = {case_id: solved[case_id] for case_id in paired if case_id in solved}
        counts = {"case_count": len(compared), "outside_case_count": len(solved) - len(compared), "failed_case_count": len(cases) - len(solved)}
        record["classical"][name] = {"error": objective(compared) if compared else None, **counts}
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
    located = run_identity.load_readonly_transient_experiment_record(marker, experiments_root=output_root)
    record = located["record"]
    matching_children = [
        child
        for child in run_identity.experiment_children(record, config).values()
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


def _role_spatial_shapes(completed: Mapping[str, Any]) -> dict[str, list[int]]:
    """Return the Training and Evaluation shapes of a run, recorded with every role and compared when it is read."""
    training, evaluation = resolve_transient_artifact_spatial_representations(completed)
    return {"training_shape": list(training.represented_shape), "evaluation_shape": list(evaluation.represented_shape)}


def _run_provenance(completed: Mapping[str, Any]) -> dict[str, Any]:
    """Return the identity of the completed run, recorded with every role and compared when it is read."""
    return {
        "name": completed["scientific_run_name"],
        "effective_config_digest": completed["effective_config_digest"],
        "checkpoint_identity": dict(cast("Mapping[str, Any]", completed["checkpoint_identity"])),
        "best_checkpoint_sha256": completed["selected_checkpoint_sha256"],
        "best_checkpoint_epoch": completed["selected_checkpoint_epoch"],
        "normalizer_sha256": completed["normalizer_sha256"],
        "parent_experiment": _parent_experiment_evidence(completed),
    }


def _evaluation_protocol(config: Mapping[str, Any], role: artifact_plan.ArtifactRolePlan) -> dict[str, Any]:
    """Return the role's evaluated step with its fixed horizons and the Evaluation policies, recorded with it and compared when it is read."""
    if role.evaluation_step is None:
        message = "A transient artifact role must name its evaluated model step."
        raise ValueError(message)
    step = role.evaluation_step.as_dict()
    applicable, not_applicable = sequence_artifact.applicable_horizons_h(role.evaluation_step.time_step_h)
    return {
        "config_identity": sequence_artifact.evaluation_protocol_identity(cast("Mapping[str, Any]", config["evaluation"]), evaluation_step=step),
        "evaluated_step": step,
        "fixed_horizons_h": {"applicable": list(applicable), "not_applicable": list(not_applicable)},
        "metrics": config["evaluation"]["metrics"],
        "objective": config["evaluation"]["objective"],
        "modes": list(sequence_artifact.EVALUATION_MODES),
        "rolling_origin_policy": sequence_artifact.ROLLING_ORIGIN_POLICY,
        "recurrent_state_policy": sequence_artifact.RECURRENT_STATE_POLICY,
        "process_diagnostic_policy": _process_diagnostic_policy(),
    }


def _role_provenance(
    *,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
    device_resolution: DeviceResolution,
    component_availability: Mapping[str, Any],
    timing_report: Mapping[str, Any],
    prediction_validity: Mapping[str, Any],
    pipeline_analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Build role-level run, Dataset, Evaluation, runtime, and lineage provenance."""
    return {
        "producer": contracts.analysis_producer("transient_drying"),
        "run": _run_provenance(completed),
        "dataset": role.dataset_provenance(),
        "evaluation": {
            **_evaluation_protocol(cast("Mapping[str, Any]", completed["config"]), role),
            "prediction_validity": dict(prediction_validity),
            "pipeline_analysis": dict(pipeline_analysis),
        },
        "spatial_representation": _role_spatial_shapes(completed),
        "runtime": contracts.runtime_provenance(device_resolution.as_dict(), inference_batch_size=1),
        "lineage": _lineage(completed),
        "timing": {"report": dict(timing_report), "component_availability": dict(component_availability)},
    }


def generate_transient_role_artifact(  # noqa: PLR0915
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
    """Generate one role through bounded case inference, metrics, and staging; ``airflow`` adds conditions C and D per case."""
    preflight_phase = nullcontext() if progress_reporter is None else progress_reporter.phase("preflight")
    with preflight_phase:
        admitted_completed = _completed_transient(run_dir) if completed is None else _require_completed_transient(completed)
        config = cast("Mapping[str, Any]", admitted_completed["config"])
        _training, evaluation_representation = resolve_transient_artifact_spatial_representations(admitted_completed)
        print(f"artifact grid {evaluation_representation.source_shape} -> {evaluation_representation.represented_shape}")
        storage_root = common.paths.storage_root_for_datasets_root(dataset_root)
    datasets_for_role: tuple[TransientPhysicalDataset, ...] = ()
    context: Any | None = None
    generation_sources: Mapping[str, Any] | None = None
    runtime_metadata: Mapping[str, Any] | None = None
    airflow_cases: dict[str, learning.inference.airflow.AdmittedAirflowCase] = {}
    fixed_values: dict[str, Mapping[str, Any]] = {}
    specs: tuple[TransientCaseMaterialization, ...] = ()
    try:
        if role.evaluation_step is None:
            message = "A transient artifact role must name its evaluated model step."
            raise ValueError(message)
        step = artifact_plan.admit_evaluation_step(admitted_completed, role.evaluation_step)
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
            # Kept cases carry their timing, in a CUDA build too with host-side materialization and wall-clock seconds,
            # so a resumed stage must run on the same CPU and GPU models and PyTorch build.
            "timing_hardware": {
                "device_type": device_resolution.metadata.device_type,
                "cpu_model": runtime_node.read_cpu_model(),
                "cuda_device_name": device_resolution.metadata.cuda_device_name,
                "pytorch_version": device_resolution.metadata.pytorch_version,
            },
            # Kept cases were computed by one analysis implementation; a stage started by other analysis code is not resumed.
            "producer": contracts.analysis_producer("transient_drying"),
        }
        if airflow is not None:
            # Kept C evidence was computed with one airflow run; a stage of another run or of B only is not resumed.
            resume_identity["airflow_run"] = dict(airflow.identity)
        stager = sequence_artifact.TransientSequenceArtifactStager(
            staging_root,
            dataset_name=role.dataset_name,
            dataset_role=role.dataset_role,
            resume_identity=resume_identity,
        )
        if progress_reporter is not None:
            for case_id in sorted(stager.completed_case_ids):
                progress_reporter.case_reused(case_id=case_id, material=stager.completed_case_evidence(case_id)["material_family"])
        open_case_ids = [case_id for case_id in role.case_ids if case_id not in stager.completed_case_ids]
        if open_case_ids:
            model_phase = nullcontext() if progress_reporter is None else progress_reporter.phase("model_setup")
            with model_phase:
                # The steady model loads first, so the transient context's numerics then govern its forwards too.
                steady = None if airflow is None else _load_airflow_model(airflow, device_resolution)
                context = learning.inference.transient.build_transient_inference_context(
                    completed=admitted_completed,
                    device=device_resolution.device,
                    evaluation_spatial_shape=evaluation_representation.represented_shape,
                    airflow_model=steady,
                )
                generation_sources = artifact_plan.generation_case_sources(role, task="transient_drying", storage_root=storage_root)
                if steady is not None:
                    airflow_cases = _admit_airflow_cases(steady, open_case_ids, generation_sources=generation_sources, storage_root=storage_root)
                    recorded = datasets.packages.reproduction.dataset_scientific_fixed_values
                    fixed_values = {name: recorded("transient_drying", name, storage_root=storage_root) for name in role.source_dataset_ids}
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
            specs = tuple(
                spec for spec in case_materialization_specs(datasets_for_role, evaluation_step=step) if spec.package_case_id in open_case_ids
            )
        for spec in specs:
            if context is None or generation_sources is None or runtime_metadata is None:
                message = "Open transient cases lack their inference owners."
                raise RuntimeError(message)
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
                identity = _base_identity(
                    completed=admitted_completed,
                    role=role,
                    case=case,
                    canonical=canonical,
                    pt_identity=pt_identity,
                    runtime_identity=runtime_identity,
                )
                material = str(identity["material_family"])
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
                    source=(stored_case, case_conditions(generation_sources[package_case_id], stored_case)),
                    identity=identity,
                    reference_completion=(_generation_target_completion(completion)),
                    target_wet_basis=float(target_wet_basis),
                    target_fraction_limit=float(target_limit),
                    prepared_case=prepared_case,
                )
                b_full = next(record for record in evaluated.records if record.mode == "autonomous_full")
                pipeline = None
                if airflow is not None:
                    admitted, fixed = airflow_cases[package_case_id], fixed_values[identity["dataset_identity"]["source_dataset_id"]]
                    pipeline = _run_pipeline_case(context, case, admitted=admitted, b_full=b_full, representation=evaluation_representation)
                    pipeline = _add_classical_case(pipeline, prepared_case, stored_case, admitted=admitted, fixed=fixed, b_full=b_full)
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
                component_evidence = {
                    "dataset_materialization_seconds": case.metadata["dataset_materialization_seconds"],
                    "generation": dict(runtime_identity),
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
                continued_calls = max(0, len(b_full.target["predicted_course"]["time_hours"]) - b_full.physical_times.size)  # untimed work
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
                        "material_family": material,
                        "component_availability": component_evidence,
                        "timing_case": asdict(timing_case),
                        "prediction_validity": dict(evaluated.prediction_validity),
                        "pipeline_case": None if pipeline is None else dict(pipeline.evidence),
                    },
                )
            if progress_reporter is not None:
                progress_reporter.case_completed(
                    case_id=case.case_id,
                    material=material,
                    forward_calls=(benchmark_calls + evaluated_calls + continued_calls),
                    timed_forward_calls=(benchmark_timed_calls + evaluated_calls),
                    model_forward_seconds=(benchmark_model_seconds + evaluated_model_seconds),
                )
            del evaluated, case_statistics, case
        finalization_phase = nullcontext() if progress_reporter is None else progress_reporter.phase("finalization")
        with finalization_phase:
            evidence = {case_id: stager.completed_case_evidence(case_id) for case_id in role.case_ids}
            timing_report = {"cases": [item["timing_case"] for item in evidence.values()]}
            transient_timing.admit_transient_timing_report(timing_report)
            provenance = _role_provenance(
                completed=admitted_completed,
                role=role,
                device_resolution=device_resolution,
                component_availability={case_id: item["component_availability"] for case_id, item in evidence.items()},
                timing_report=timing_report,
                prediction_validity=validity_contract.role_prediction_validity(
                    {case_id: item["prediction_validity"] for case_id, item in evidence.items()}
                ),
                pipeline_analysis=(
                    _b_only_pipeline_analysis()
                    if airflow is None
                    else _pipeline_analysis(
                        airflow.identity,
                        {case_id: item["pipeline_case"] for case_id, item in evidence.items()},
                        materials={case_id: item["material_family"] for case_id, item in evidence.items()},
                        normalizer_state=cast("Mapping[str, Any]", admitted_completed["normalizer_state"]),
                    )
                ),
            )
            index = stager.finalize(provenance=provenance, case_ids=role.case_ids)
    finally:
        for dataset in datasets_for_role:
            dataset.close()
    if progress_reporter is not None:
        started_phases = progress_reporter.recorder.stage_seconds
        for phase_name in ("inference", "metrics", "serialization"):
            if phase_name in started_phases:
                progress_reporter.finish_work_phase(phase_name)
    return index


def _validate_sequence_inventory(
    records: Sequence[sequence_artifact.TransientSequenceRecordSummary],
    unavailable_horizons: Sequence[Mapping[str, Any]],
    *,
    expected_cases: set[str],
    dataset_role: sequence_artifact.DatasetRole,
    evaluation_step: artifact_plan.EvaluationStep,
) -> None:
    """Require the exact generated mode, origin, horizon, and unavailability inventory at the role's evaluated step."""
    step_h = evaluation_step.time_step_h
    if (
        {record.case_id for record in records} != expected_cases
        or any(record.dataset_role != dataset_role for record in records)
        or any(
            (step := record.identity["evaluation_step"])["time_step_h"] != step_h or step["step_mode"] != evaluation_step.step_mode
            for record in records
        )
    ):
        message = "Transient artifact sequence inventory contradicts saved case membership, role or evaluated step."
        raise ValueError(message)
    expected_records: set[tuple[str, str, int, float | str, int]] = set()
    expected_unavailable: set[str] = set()
    for case_id in expected_cases:
        supports = {
            (record.trajectory_length, record.last_regular_time_h, record.identity["evaluation_step"]["stored_interval_h"])
            for record in records
            if record.case_id == case_id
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
    actual_records = {(record.case_id, record.mode, record.origin_index, record.requested_horizon, record.available_horizon) for record in records}
    if len(actual_records) != len(records) or actual_records != expected_records:
        message = "Transient artifact sequence inventory lacks or adds required mode/origin/horizon records."
        raise ValueError(message)
    actual_unavailable = {common.serialization.canonical_json_sha256(item) for item in unavailable_horizons}
    if len(actual_unavailable) != len(unavailable_horizons) or actual_unavailable != expected_unavailable:
        message = "Transient artifact sequence inventory has incomplete or contradictory horizon-unavailability evidence."
        raise ValueError(message)


def _validate_transient_role_evidence(
    loaded: sequence_artifact.TransientSequenceArtifactIndex,
    *,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
) -> None:
    """Bind one artifact to the exact completed run role it must answer."""
    _reject_trial(completed)
    provenance = loaded.provenance
    loaded_role = (loaded.dataset_name, loaded.dataset_role)
    if provenance["dataset"] != role.dataset_provenance() or loaded_role != (role.dataset_name, role.dataset_role):
        message = "Transient artifact Dataset provenance contradicts saved complete-case membership."
        raise ValueError(message)
    if provenance["run"] != _run_provenance(completed):
        message = "Transient artifact run/checkpoint/scaling identity is stale or incompatible."
        raise ValueError(message)
    if provenance.get("lineage") != _lineage(completed):
        message = "Transient artifact Training lineage is stale or incompatible."
        raise ValueError(message)
    if provenance.get("spatial_representation") != _role_spatial_shapes(completed):
        message = "Transient artifact Training or Evaluation grid shape is stale or incompatible."
        raise ValueError(message)
    if role.evaluation_step is None:
        message = "A transient artifact role must name its evaluated model step."
        raise ValueError(message)
    _validate_sequence_inventory(
        loaded.summaries,
        loaded.unavailable_horizons,
        expected_cases=set(role.case_ids),
        dataset_role=role.dataset_role,
        evaluation_step=artifact_plan.admit_evaluation_step(completed, role.evaluation_step),
    )
    protocol = _evaluation_protocol(cast("Mapping[str, Any]", completed["config"]), role)
    evaluation = provenance["evaluation"]
    if any(evaluation.get(key) != value for key, value in protocol.items()):
        message = "Transient artifact Evaluation protocol is stale or incompatible."
        raise ValueError(message)
    for record in loaded.summaries:
        if record.identity["simulation_identity"].get("package_case_id") != record.case_id:
            message = "Transient artifact sequence record lost its qualified Dataset package identity."
            raise ValueError(message)
        if record.identity["dataset_identity"] != _case_dataset_identity(role, record.case_id):
            message = "Transient artifact sequence record names a Dataset source that contradicts its saved split part."
            raise ValueError(message)
        if record.identity["evaluation_config_identity"] != protocol["config_identity"]:
            message = "Transient sequence records contradict the completed-run Evaluation protocol."
            raise ValueError(message)
    if contracts.validate_runtime_provenance(provenance.get("runtime")) != 1:
        message = "Transient artifacts are generated one rollout case at a time (inference_batch_size 1)."
        raise ValueError(message)
    artifact_timing.timing_block(provenance, records=frozenset({"report", "component_availability"}))


def validate_transient_role_artifact_index(
    root: Path | str,
    *,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
) -> sequence_artifact.TransientSequenceArtifactIndex:
    """Admit manifest evidence without opening or hashing a case payload until one of its records is read."""
    loaded = sequence_artifact.load_transient_sequence_artifact_index(root)
    _validate_transient_role_evidence(loaded, completed=completed, role=role)
    return loaded
