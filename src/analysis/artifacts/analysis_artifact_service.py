"""Discover, validate, rebuild, generate, and reuse split-aware run artifacts.

Responsibilities:
  - Admit completed runs by explicit current path, skipping Optuna trial leaves by their recorded layout and refusing one selected as the target
  - Skip non-completed leaves while discovering an unselected root, and refuse them when selected by name
  - Bind caches to exact checkpoint/config/normalizer/dataset/split identity
  - Stamp steady artifacts with the running analysis producer
  - Reject partial or semantically mismatched caches without substitution
  - Rebuild only explicit exact targets and propagate every material failure
  - Build exactly the roles (held-out or validation) the explicit artifact call names, through one build flow shared by both tasks
  - Load valid artifacts read-only for notebook preparation, which never builds
  - Replace the named targets of one run by renames once every stage of the build is valid
  - Admit a ``--run-dir`` selection only as one exact completed run, never as a parent whose leaves would be discovered
  - Check once, at the start of a build and under the run's locks, that every reused or neighbouring held-out result comes
    from the running analysis code and that a reused one records the requested airflow run
  - Build selected transient cases into a new folder outside the run for debugging, without lock, reuse or resume

Design principles:
  - Saved split membership is always required
  - Provenance is published last as the cache completion marker
  - One deterministic stage per target survives failures; the role validator of evaluation_artifact_loader admits
    the stage, every cache hit, and the published target
  - The timing report is written into the stage before validation, so a timing failure publishes nothing
  - Rebuild publishes a validated replacement only for the requested target
  - The held-out roles of a run share one analysis producer; validation, read alone, answers for its own freshness only, so
    it is settled first, in a build of its own, and neither blocks nor joins the held-out release

This module does NOT:
  - Parse CLI arguments or choose which runs a user intends to process
  - Define scientific metrics or the Parquet/NPZ payload schema
  - Render notebook figures
"""

from __future__ import annotations

import gc
import json
import os
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from src import common, domain, experiments
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract

from . import analysis_artifact_performance as artifact_performance
from . import analysis_artifact_plan as artifact_plan
from . import contracts, generation, timing, transient

if TYPE_CHECKING:
    from src.analysis.evaluation.evaluation_artifact_loader import LoadedRunArtifacts
    from src.analysis.evaluation.evaluation_tables import SteadyTable, TransientTable
    from src.learning.learning_device import DeviceResolution

ArtifactSplit = artifact_plan.ArtifactSplit
ArtifactDatasetRole = artifact_plan.ArtifactDatasetRole


class ArtifactCacheError(RuntimeError):
    """
    Signal rejection of an existing artifact cache.

    Artifact admission raises this exception when schema, scientific identity,
    aggregate, manifest, or payload evidence cannot prove that a cache is both
    current and complete. Missing source runs/datasets and invalid caller paths
    retain their ordinary project exception types.
    """


@dataclass(frozen=True, slots=True)
class _TargetBuild:
    """Task-specific steps of one locked target build; the shared flow owns staging, admission and publication."""

    case_ids: tuple[str, ...]
    generate: Callable[[Path, artifact_performance.ArtifactProgressReporter], None]
    finish_stage: Callable[[Path], None] | None = None


# ======================================================================
# Utilities
# ======================================================================


def cleanup_runtime(device: torch.device) -> None:
    """
    Collect Python state and release CUDA caches only for a CUDA execution path.

    Parameters
    ----------
    device : torch.device
        Concrete CPU or CUDA device resolved by the artifact-service boundary.

    Raises
    ------
    TypeError
        If ``device`` is not a concrete supported ``torch.device``.

    Notes
    -----
    CPU cleanup intentionally performs no CUDA availability query or CUDA API call.

    """
    if not isinstance(device, torch.device) or device.type not in {"cpu", "cuda"}:
        msg = f"Artifact cleanup requires one concrete CPU or CUDA torch.device, got {device!r}."
        raise TypeError(msg)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _refuse_optuna_trial(run_dir: Path) -> None:
    """Refuse an explicitly selected Optuna trial leaf: trials keep no checkpoints and have no artifacts."""
    if common.paths.resolve_run_config_path(run_dir).is_file():
        contracts.refuse_optuna_trial(_load_run_config(run_dir), label=str(run_dir))


def iter_run_dirs(root: Path, *, run_names: Iterable[str] | None = None) -> Iterable[Path]:
    """Yield validated saved leaves, optionally selected by persisted scientific names.

    Without a name selection, a leaf below the root whose summary reports a status
    other than ``completed`` is skipped with one printed line; a selected name, or a
    root that is itself the run, is admitted strictly and refused with the resume
    hint. Optuna trial leaves below the root are skipped; a root that is itself a
    trial leaf is refused.
    """
    root = Path(root).expanduser()
    selected = {common.paths.validate_logical_label(name, label="run_name") for name in (run_names or ())}
    if not root.is_dir():
        msg = f"Run discovery root not found: {root}"
        raise FileNotFoundError(msg)
    markers = set(common.paths.CURRENT_RUN_REQUIRED_FILES)
    candidates: list[Path] = []
    for directory, children, filenames in os.walk(root):
        if markers.intersection(filenames):
            candidates.append(Path(directory))
            children.clear()  # Run artifacts belong to this leaf, not another saved run.
    candidates.sort()
    if root in candidates:
        _refuse_optuna_trial(root)
    found: set[str] = set()
    for candidate in candidates:
        config = _load_run_config(candidate) if common.paths.resolve_run_config_path(candidate).is_file() else None
        if config is not None and contracts.is_optuna_trial_config(config):
            continue  # Optuna trials keep no checkpoints and are never evaluated; a normal run still fails closed below.
        run_section = config.get("run") if config is not None else None
        name = run_section.get("name") if isinstance(run_section, Mapping) else None
        if selected and isinstance(name, str) and name not in selected:
            continue  # Select by name before admission so an unrelated run cannot block the selection.
        if not selected and candidate != root and common.paths.resolve_run_summary_path(candidate).is_file():
            status = experiments.run.read_run_summary(candidate).get("status")
            if isinstance(status, str) and status != "completed":
                # An unsuccessful run has no eligible checkpoint and is never resumed.
                hint = "no eligible checkpoint to evaluate" if status == "unsuccessful" else "resume it to completion to evaluate it"
                print(f"[SKIP] {name or candidate.name} | status {status} ({hint})")
                continue  # A selected name or a run root is admitted below instead and refused with the same resume hint.
        admitted = experiments.run.validate_evaluable_run(candidate)
        found.add(str(admitted["scientific_run_name"]))
        yield candidate.resolve()
    if selected - found:
        msg = f"Selected scientific run names were not found below {root}: {sorted(selected - found)}."
        raise FileNotFoundError(msg)


def _require_run_directory(run_dir: Path) -> Path:
    """Admit one directory that is itself a run, never a parent whose leaves discovery would select; refuse an Optuna trial."""
    path = Path(run_dir).expanduser().resolve()
    if not path.is_dir():
        msg = f"Run directory not found: {path}"
        raise FileNotFoundError(msg)
    if not any(item.exists() for item in common.paths.resolve_current_run_required_paths(path)):
        msg = f"--run-dir names one exact run directory, but {path} holds no run; select the runs below it with --runs-root."
        raise ValueError(msg)
    _refuse_optuna_trial(path)
    return path


def _load_run_config(run_dir: Path) -> Mapping[str, Any]:
    """Load and validate the top-level mapping in current config.yaml."""
    config_path = common.paths.resolve_run_config_path(run_dir)
    config = experiments.config.loader.load_yaml(config_path)
    if not isinstance(config, Mapping):
        msg = f"config.yaml must contain a top-level mapping: {config_path}"
        raise TypeError(msg)
    return config


def load_run_artifact_plans(run_dir: Path, *, time_steps_h: Sequence[float] | None = None) -> tuple[artifact_plan.ArtifactPlan, ...]:
    """
    Admit an evaluable run of either task and return its artifact roles from the saved split, one plan per evaluated step.

    A transient run is evaluated at ``time_steps_h``, by default at its trained steps; a step it was not trained on is
    labelled untrained. A steady run has one plan and takes no step.

    Raises
    ------
    FileNotFoundError, TypeError, ValueError, RuntimeError
        If the run is incomplete, an Optuna trial, its config disagrees with ``split_indices.pt``, or a steady run is given steps.

    """
    run_dir = Path(run_dir).expanduser().resolve()
    completed = experiments.run.validate_evaluable_run(run_dir)
    if time_steps_h is None:
        transient_run = cast("Mapping[str, Any]", completed["config"]).get("task") == "transient_drying"
        steps: tuple[float | None, ...] = tuple(artifact_plan.trained_time_steps(completed)) if transient_run else (None,)
    else:
        steps = tuple(dict.fromkeys(float(step) for step in time_steps_h))
    return tuple(artifact_plan.artifact_plan_from_completed(completed, run_dir=run_dir, time_step_h=step) for step in steps)


def _validated_artifact_target(*, run_dir: Path, save_root: Path) -> Path:
    """
    Admit one exact run-owned artifact leaf before its lock path is derived or a rebuild replaces it.

    Only ``analysis/id``, ``analysis/validation`` and one named ``analysis/<material_ood|parameter_ood>/<dataset>`` leaf, or
    one evaluated-step folder below one of them, are accepted.
    """
    analysis_root = common.paths.resolve_analysis_root(Path(run_dir).expanduser().resolve())
    target = Path(save_root).expanduser().resolve()
    own_targets = {analysis_root / "id", analysis_root / "validation"}
    role_roots = {analysis_root / role for role in common.paths.ANALYSIS_OOD_ROLES}

    def is_role_target(path: Path) -> bool:
        return path in own_targets or path.parent in role_roots

    is_step_target = artifact_plan.STEP_FOLDER_PATTERN.fullmatch(target.name) is not None and is_role_target(target.parent)
    if not is_role_target(target) and not is_step_target:
        msg = f"Refusing rebuild outside one exact artifact target: {target}"
        raise ValueError(msg)
    return target


def _artifact_lock_path(*, run_dir: Path, save_root: Path) -> Path:
    """Return one centralized lock path outside an exact deletable artifact target."""
    return common.paths.resolve_artifact_lock_path(_validated_artifact_target(run_dir=run_dir, save_root=save_root))


def _steady_request_provenance(
    completed: Mapping[str, Any], role: artifact_plan.ArtifactRolePlan, device_resolution: DeviceResolution
) -> dict[str, Any]:
    """Return the provenance one saved role of an admitted steady run is generated with; the writer adds its results."""
    sections = contracts.steady_role_provenance(completed, role)
    return {
        "producer": contracts.analysis_producer(sections["run"]["task"]),
        **sections,
        "runtime": contracts.runtime_provenance(device_resolution.as_dict(), inference_batch_size=sections["generation"]["inference_batch_size"]),
    }


def _report_admitted_target(table: SteadyTable | TransientTable) -> None:
    """Print the warning and timing lines both tasks share for one admitted target."""
    provenance: Mapping[str, Any] = table.metadata.artifact_provenance or {}
    report = provenance[timing.TIMING_KEY]["report"]
    validity_contract.report_invalid_predictions(provenance["evaluation"]["prediction_validity"])
    print(f"timing validated: neural-operator runtime measured for {len(report['cases'])} cases")


def _artifact_stage_root(save_root: Path) -> Path:
    """Return the one deterministic sibling stage of a target; it survives a failed build for inspection or reuse."""
    save_root.parent.mkdir(parents=True, exist_ok=True)
    return contracts.artifact_stage_path(save_root)


def _clear_artifact_stage(stage: Path) -> None:
    """Remove one exact stage."""
    if stage.exists():
        shutil.rmtree(stage)


def _publish_staged_artifacts(*, run_dir: Path, save_roots: Sequence[Path]) -> None:
    """
    Publish the validated sibling stage of every exact run-owned target of one run.

    A new target appears in one atomic rename. An existing one is first renamed to its sibling ``.<target>.old``, which is
    deleted once the stage took its place, so a target is briefly absent but never mixed.
    """
    for save_root in save_roots:
        target = _validated_artifact_target(run_dir=run_dir, save_root=save_root)
        replaced = target.with_name(f".{target.name}.old")
        if target.exists():
            if replaced.exists():
                shutil.rmtree(replaced)
            target.replace(replaced)
        contracts.artifact_stage_path(target).replace(target)
        shutil.rmtree(replaced, ignore_errors=True)


def _progress_reporter(
    *,
    completed: Mapping[str, Any],
    task: str,
    total_cases: int,
    split: str,
    device_resolution: DeviceResolution,
    output_root: Path,
) -> artifact_performance.ArtifactProgressReporter:
    """Build and start the one progress reporter both tasks share from admitted run metadata."""
    config = completed.get("config")
    training = config.get("training") if isinstance(config, Mapping) else None
    raw_stage = training.get("comparison_arm") or training.get("stage") if isinstance(training, Mapping) else None
    reporter = artifact_performance.ArtifactProgressReporter(
        task=task,
        run=str(completed.get("scientific_run_name") or "run"),
        stage_label=str(raw_stage or "run"),
        checkpoint_label="best",
        device=device_resolution.device,
        dtype=contracts.INFERENCE_PRECISION,
        total_cases=total_cases,
        split=split,
        output_root=output_root,
    )
    reporter.startup()
    return reporter


def _transient_target_build(
    *,
    run_dir: Path,
    completed: Mapping[str, Any],
    role: artifact_plan.ArtifactRolePlan,
    device_resolution: DeviceResolution,
    dataset_root: Path,
    airflow: transient.AirflowRequest | None,
) -> _TargetBuild:
    """Bind the transient sequence writer, which resumes an incomplete stage case by case."""
    from src.analysis.evaluation import evaluation_transient_artifact as sequence_artifact  # noqa: PLC0415

    def generate(stage: Path, reporter: artifact_performance.ArtifactProgressReporter) -> None:
        transient.generate_transient_role_artifact(
            run_dir=run_dir,
            role=role,
            device_resolution=device_resolution,
            dataset_root=dataset_root,
            staging_root=stage,
            completed=completed,
            progress_reporter=reporter,
            airflow=airflow,
        )

    return _TargetBuild(
        case_ids=role.case_ids,
        generate=generate,
        finish_stage=sequence_artifact.cleanup_transient_resume_metadata,
    )


def _steady_target_build(
    *,
    run_dir: Path,
    completed: Mapping[str, Any],
    task: domain.tasks.spec.TaskSpec,
    role: artifact_plan.ArtifactRolePlan,
    device_resolution: DeviceResolution,
    dataset_root: Path,
    save_root: Path,
) -> _TargetBuild:
    """Bind the steady writer; batch-amortized timing cannot resume per case, so an incomplete stage restarts whole."""
    provenance = _steady_request_provenance(completed, role, device_resolution)
    batch_size = provenance["generation"]["inference_batch_size"]
    storage_root = common.paths.storage_root_for_datasets_root(dataset_root)

    def generate(stage: Path, reporter: artifact_performance.ArtifactProgressReporter) -> None:
        from src import learning  # noqa: PLC0415

        _clear_artifact_stage(stage)
        timing_cases: list[dict[str, Any]] = []
        with reporter.phase("model_setup"):
            sources = artifact_plan.generation_case_sources(role, task=task.id, storage_root=storage_root)
            solver_cases = {case_id: timing.solver_case_timing(source.load_timing()) for case_id, source in sources.items()}
            model, loader, scaling, device = learning.inference.context.load_inference_context_with_resolution(
                run_dir=run_dir,
                device_resolution=device_resolution,
                dataset_root=dataset_root,
                split=role.split_role,
                batch_size=batch_size,
            )
        try:
            with reporter.phase("inference"):
                timing.warm_up_forward(
                    representative_batch=next(iter(loader)),
                    model=model,
                    scaling=scaling,
                    device=device,
                    passes=timing.WARMUP_PASSES,
                )
                generation.generate_artifacts(
                    task=task,
                    model=model,
                    loader=loader,
                    scaling=scaling,
                    device=device,
                    save_root=stage,
                    publication_root=save_root,
                    provenance=provenance,
                    case_ids=role.case_ids,
                    timing_cases=timing_cases,
                    progress_reporter=reporter,
                )
            report = timing.build_runtime_comparison(
                split_role=role.split,
                dataset_identity=timing.runtime_dataset_identity(provenance),
                model_identity=timing.runtime_model_identity(provenance),
                neural_runtime=timing.neural_runtime_metadata(device_metadata=device_resolution.as_dict(), model=model),
                batch_size=batch_size,
                cases=timing_cases,
                solver_cases=solver_cases,
            )
        finally:
            del model, loader, scaling
            cleanup_runtime(device)
        timing.write_stage_timing(stage, {"report": report})

    return _TargetBuild(case_ids=role.case_ids, generate=generate)


@dataclass(frozen=True)
class _StagedTarget:
    """One validated, still unpublished stage, with the admission and progress report its publication completes."""

    save_root: Path
    admit: Callable[[Path], SteadyTable | TransientTable]
    reporter: artifact_performance.ArtifactProgressReporter


def _publish_and_admit(run_dir: Path, staged: Sequence[_StagedTarget]) -> list[SteadyTable | TransientTable]:
    """Publish the validated stages of one run together, then admit and report every published target in order."""
    finished = 0
    try:
        _publish_staged_artifacts(run_dir=run_dir, save_roots=[target.save_root for target in staged])
        frames: list[SteadyTable | TransientTable] = []
        for target in staged:
            with target.reporter.phase("publication"):
                frame = target.admit(target.save_root)
            target.reporter.done()
            finished += 1
            _report_admitted_target(frame)
            frames.append(frame)
    except BaseException:
        for target in staged[finished:]:
            target.reporter.failure()
        raise
    return frames


def _load_or_stage_locked(
    *,
    run_dir: Path,
    dataset_name: str,
    split: ArtifactSplit,
    device_resolution: DeviceResolution,
    dataset_root: Path,
    rebuild: bool,
    airflow: transient.AirflowRequest | None = None,
    time_step_h: float | None = None,
) -> SteadyTable | TransientTable | _StagedTarget:
    """
    Load one valid target of a run and saved split, or generate and validate its stage without publishing it.

    Reuses existing Parquet+NPZ artifacts only after exact provenance and
    payload validation. If artifacts do not exist, runs split-aware inference via
    learning.inference.context.load_inference_context() and generates
    Parquet+NPZ artifacts via generation.generate_artifacts() into the stage.

    Parameters
    ----------
    run_dir : Path
        Current run directory satisfying the saved-run contract.
    dataset_name : str
        Logical dataset name used for artifact file naming.
    split : {"eval", "material_ood", "parameter_ood", "validation"}
        Saved split role to load: "eval" is the ID-test membership, "material_ood" and "parameter_ood"
        the declared material and parameter holdouts, "validation" the recorded validation membership.
    device_resolution : DeviceResolution
        Immutable device decision resolved once at the artifact boundary.
    dataset_root : Path
        Current final-dataset root.
    rebuild : bool
        Force staged regeneration of this target.
    airflow : transient.AirflowRequest | None, optional
        The steady run of condition C (transient only).
    time_step_h : float | None, optional
        Evaluated model step of a transient run in hours; None selects its only trained step.

    Returns
    -------
    SteadyTable, TransientTable or _StagedTarget
        The validated table of a valid existing target, or the validated stage the caller publishes.

    Notes
    -----
    - Artifacts cached in analysis/id, analysis/validation or analysis/<material_ood|parameter_ood>/<dataset_name>/, a transient
      role below in its evaluated step's folder dt-<step>h[-untrained]/, as artifacts.parquet plus npz/.
    - ID and OOD evaluation always use saved split membership.
    - One validator (``evaluation_artifact_loader.admit_role_artifact``) admits the stage, a cache hit and the published target.
    - The deterministic stage ``.<target>.stage`` survives a failure; a complete stage is reused only after admission,
      an incomplete one resumes per case (transient) or restarts whole (steady).
    - The writer puts the timing report into the stage before validation, so a timing failure publishes nothing.
    - The caller ran ``_require_one_analysis`` under its locks, so every existing result here fits the request.

    """
    from src.analysis.evaluation import evaluation_artifact_loader as artifact_loader  # noqa: PLC0415

    dataset_name = common.paths.validate_logical_name(dataset_name, label="dataset_name")
    if split not in artifact_plan.ARTIFACT_SPLITS:
        msg = f"Artifact split must be one of {list(artifact_plan.ARTIFACT_SPLITS)}."
        raise ValueError(msg)
    completed = experiments.run.validate_completed_run(run_dir)
    task = experiments.config.loader.validate_resolved_task_contract(completed["config"])
    role = artifact_plan.artifact_plan_from_completed(completed, run_dir=run_dir, time_step_h=time_step_h).role(split)
    if role.dataset_name != dataset_name:
        msg = f"Requested dataset {dataset_name!r} does not match the saved {split!r} artifact Dataset {role.dataset_name!r}."
        raise RuntimeError(msg)
    save_root = role.root(run_dir)
    label = artifact_performance.split_label(split)
    print(f"artifacts for {run_dir.name} | {label} | dataset {dataset_name}")
    print(f"      run_dir={run_dir}")
    print(f"      save_root={save_root}")

    def admit(root: Path) -> SteadyTable | TransientTable:
        try:
            artifact = artifact_loader.admit_role_artifact(
                run_dir,
                completed,
                selection_role=artifact_plan.dataset_role_of(split),
                root=root,
                time_step_h=time_step_h,
            )
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
            msg = (
                f"Artifact cache is incompatible for {run_dir.name}/{split}/{dataset_name}: {type(error).__name__}: {error}. "
                "Rerun only this exact target with --rebuild."
            )
            raise ArtifactCacheError(msg) from error
        artifact.close()  # the build reports and returns the table only, so a transient sequence index is released here
        return artifact.table

    # Any content counts, so an interrupted or foreign target is refused by its admission, never overwritten.
    if not rebuild and save_root.is_dir() and any(save_root.iterdir()):
        print(f"[VALIDATE] {run_dir.name} | {label} | {dataset_name} (existing cache)")
        frame = admit(save_root)
        print(f"[LOAD] {run_dir.name} | {label} | {dataset_name} (validated cache)")
        _report_admitted_target(frame)
        return frame

    build = (
        _transient_target_build(
            run_dir=run_dir,
            completed=completed,
            role=role,
            device_resolution=device_resolution,
            dataset_root=dataset_root,
            airflow=airflow,
        )
        if task.id == "transient_drying"
        else _steady_target_build(
            run_dir=run_dir,
            completed=completed,
            task=task,
            role=role,
            device_resolution=device_resolution,
            dataset_root=dataset_root,
            save_root=save_root,
        )
    )
    reporter = _progress_reporter(
        completed=completed,
        task=task.id,
        total_cases=len(build.case_ids),
        split=split,
        device_resolution=device_resolution,
        output_root=save_root,
    )
    stage = _artifact_stage_root(save_root)
    try:
        if rebuild:
            _clear_artifact_stage(stage)
        if contracts.artifact_provenance_path(stage).is_file():
            with reporter.phase("finalization"):
                for case_id in build.case_ids:
                    reporter.case_reused(case_id=case_id, material=case_id.split("__", 1)[0])
        else:
            build.generate(stage, reporter)
        with reporter.phase("validation"):
            if build.finish_stage is not None:
                build.finish_stage(stage)
            admit(stage)
    except BaseException:
        reporter.failure()
        raise
    finally:
        cleanup_runtime(device_resolution.device)
    return _StagedTarget(save_root=save_root, admit=admit, reporter=reporter)


def run_or_load_artifacts(
    *,
    run_dir: Path,
    dataset_name: str,
    split: ArtifactSplit,
    device_resolution: DeviceResolution,
    dataset_root: Path,
    airflow: transient.AirflowRequest | None = None,
    time_step_h: float | None = None,
) -> SteadyTable | TransientTable:
    """
    Validate, reuse, or atomically generate one split-qualified artifact cache; replacing one is a run-level rebuild.

    Parameters
    ----------
    run_dir : pathlib.Path
        Current evaluable run with immutable config/checkpoint/split identity.
    dataset_name : str
        Logical dataset required by the saved split metadata.
    split : {"eval", "material_ood", "parameter_ood", "validation"}
        Saved membership role. ``eval`` publishes under ``analysis/id``, ``validation`` under ``analysis/validation``, an OOD
        role under ``analysis/<role>/<dataset>``.
    device_resolution : DeviceResolution
        Device decision resolved once before any inference allocation.
    dataset_root : pathlib.Path
        Final training-dataset root.
    airflow : transient.AirflowRequest | None, optional
        Admitted steady run (``transient.resolve_airflow_request``) whose predicted airflow adds condition C to a
        transient target; an existing target must record the same run.
    time_step_h : float | None, optional
        Evaluated model step of a transient run in hours (its folder ``dt-<step>h[-untrained]`` below the role root);
        None selects its only trained step.

    Returns
    -------
    SteadyTable | TransientTable
        The role table admitted by the shared role validator, as ``load_run_artifacts`` returns it with its validated
        record; a transient role's sequence index is closed, since the build hands on only the table.

    Raises
    ------
    ArtifactCacheError
        If existing schema, identity, aggregate, or payload evidence is invalid.
    FileNotFoundError
        If required evaluable-run evidence or a final-dataset artifact is absent.
    TypeError, ValueError, RuntimeError
        If request semantics, saved membership, device resolution, or generated
        payloads violate the current contract.

    Notes
    -----
    The shared run reader lease excludes lifecycle writers; one run-wide artifact
    lock serializes the builds of one run, and the target-specific lock marks the
    target's active writer for run inspection. A target is generated and validated in its sibling stage before it is
    published. Provenance remains the final completion marker. A held-out target is not generated beside another
    published held-out role of other analysis code, so the held-out roles of one run never gain a second producer;
    validation is checked for its own freshness only.

    """
    completed = experiments.run.validate_evaluable_run(run_dir)
    plan = artifact_plan.artifact_plan_from_completed(completed, run_dir=run_dir, time_step_h=time_step_h)
    with _run_artifact_locks(run_dir, (plan.role(split).root(run_dir),)):
        _require_one_analysis(plan, (artifact_plan.dataset_role_of(split),), airflow, rebuild=False)
        outcome = _load_or_stage_locked(
            run_dir=run_dir,
            dataset_name=dataset_name,
            split=split,
            device_resolution=device_resolution,
            dataset_root=dataset_root,
            rebuild=False,
            airflow=airflow,
            time_step_h=time_step_h,
        )
        return _publish_and_admit(run_dir, (outcome,))[0] if isinstance(outcome, _StagedTarget) else outcome


@contextmanager
def _run_artifact_locks(run_dir: Path, save_roots: Sequence[Path]) -> Iterator[None]:
    """Hold the run reader lease, the run-wide artifact lock and the lock of every target."""
    with ExitStack() as locks:
        locks.enter_context(experiments.run.run_reader_lease(run_dir))
        # Builds of one run are serialized, so the producer check still holds when a target is published.
        run_lock = common.paths.resolve_artifact_lock_path(common.paths.resolve_analysis_root(run_dir))
        locks.enter_context(common.locking.exclusive_file_lock(run_lock, blocking=True))
        for save_root in save_roots:
            locks.enter_context(common.locking.exclusive_file_lock(_artifact_lock_path(run_dir=run_dir, save_root=save_root), blocking=True))
        yield


def _require_one_analysis(
    plan: artifact_plan.ArtifactPlan, roles: Sequence[ArtifactDatasetRole], airflow: transient.AirflowRequest | None, *, rebuild: bool
) -> None:
    """
    Refuse, before any inference, to reuse or stay beside a result of other analysis code, or to reuse one of another airflow run.

    The held-out roles of a run are read together, so a build of one counts every published one it does not replace; validation is
    read alone and counts for itself only. A named role that is not rebuilt is reused from its target or else its complete stage:
    a stage only for exactly the requested airflow run, a published target also by a request that names none.
    """
    if airflow is not None and plan.task != "transient_drying":
        msg = f"--airflow-run-dir adds condition C to transient_drying artifacts only; {plan.run_dir.name} is a {plan.task} run."
        raise ValueError(msg)
    held_out = set(artifact_plan.HELD_OUT_DATASET_ROLES)
    counted = {*roles, *(held_out if held_out.intersection(roles) else ())}
    for role in plan.roles:
        named = role.dataset_role in roles
        if role.dataset_role not in counted or (named and rebuild):
            continue
        target = role.root(plan.run_dir)
        marker = contracts.artifact_provenance_path(target)
        staged = named and not marker.is_file()
        if staged:
            marker = contracts.artifact_provenance_path(contracts.artifact_stage_path(target))
        if not marker.is_file():
            continue
        document = json.loads(marker.read_text(encoding="utf-8"))
        unit = f"Artifact {'stage ' if staged else ''}{plan.run_dir.name}/{role.split}/{role.dataset_name}"
        contracts.require_current_analysis(document, task_id=plan.task, unit=unit)
        recorded, requested = contracts.recorded_airflow_run(document), None if airflow is None else dict(airflow.identity)
        if named and (staged or airflow is not None) and recorded != requested:
            names = [identity.get("name") if isinstance(identity, Mapping) else None for identity in (recorded, requested)]
            msg = f"{unit} records the airflow run {names[0]!r}, but this request names {names[1]!r} (None is B only); {contracts.REBUILD_REMEDY}."
            raise ArtifactCacheError(msg)


def _rebuild_run_roles(
    *,
    plan: artifact_plan.ArtifactPlan,
    roles: Sequence[ArtifactDatasetRole],
    device_resolution: DeviceResolution,
    dataset_root: Path,
    airflow: transient.AirflowRequest | None = None,
) -> dict[str, SteadyTable | TransientTable]:
    """
    Rebuild the named roles of one run so that its held-out roles keep one analysis producer; return their tables by artifact split.

    A rebuild of a held-out role must name every held-out role of other analysis code (refused before any inference otherwise). Each
    named target is regenerated and validated in its stage; only when every stage is valid are they published together,
    so a failed role never leaves a new artifact beside a stale sibling: its validated sibling stages stay unpublished.
    """
    run_dir = plan.run_dir
    selected = [role for role in plan.roles if role.dataset_role in roles]
    with _run_artifact_locks(run_dir, tuple(role.root(run_dir) for role in selected)):
        _require_one_analysis(plan, roles, airflow, rebuild=True)
        outcomes = [
            _load_or_stage_locked(
                run_dir=run_dir,
                dataset_name=role.dataset_name,
                split=role.split,
                device_resolution=device_resolution,
                dataset_root=dataset_root,
                rebuild=True,
                airflow=airflow,
                time_step_h=None if role.evaluation_step is None else role.evaluation_step.time_step_h,
            )
            for role in selected
        ]
        # A rebuild loads no existing target, so every outcome is a stage.
        frames = _publish_and_admit(run_dir, cast("list[_StagedTarget]", outcomes))
        return dict(zip((role.split for role in selected), frames, strict=True))


@dataclass(frozen=True)
class PreparedRunArtifacts:
    """
    Report read-only, path-based artifact loading.

    Parameters
    ----------
    loaded_run : LoadedRunArtifacts
        Validated run and the selected role-local artifacts.
    role_actions : dict[str, str]
        Selected role to ``reused``.

    """

    loaded_run: LoadedRunArtifacts
    role_actions: dict[str, str]


def load_prepared_run_artifacts(
    run_dir: Path | str,
    *,
    artifact_roles: tuple[ArtifactDatasetRole, ...] | None = None,
    time_step_h: float | None = None,
) -> PreparedRunArtifacts:
    """
    Load the selected valid artifacts of one run read-only; preparation never builds, rebuilds or runs inference.

    Every held-out role is released only by the explicit artifact build, and the validation role is read only when named, so a
    missing, partial, corrupt, stale or incompatible role is refused by the path loader with the command that builds exactly it.
    Existing roles are read as historical evidence whatever analysis code produced them, but the roles read from one
    run must share one producer. This service never changes lifecycle status. A transient run is read at ``time_step_h``,
    by default at its only trained step.
    """
    from src.analysis.evaluation import evaluation_artifact_loader as artifact_loader  # noqa: PLC0415

    path = Path(run_dir).expanduser().resolve()
    loaded = artifact_loader.load_run_artifacts(path, artifact_roles=artifact_roles, time_step_h=time_step_h)
    return PreparedRunArtifacts(loaded_run=loaded, role_actions=dict.fromkeys(loaded.role_artifacts(), "reused"))


def build_scoped_transient_artifact(
    *,
    run_dir: Path | str,
    dataset_root: Path | str,
    output_root: Path | str,
    split: ArtifactDatasetRole,
    case_ids: Sequence[str] | None = None,
    device_policy: str = "auto",
    airflow_run_dir: Path | str | None = None,
    time_step_h: float | None = None,
) -> Path:
    """
    Generate selected cases of one transient role, by default its first saved one, into a new folder for debugging and return it.

    The folder is written in place and carries its completion marker last; a failed build leaves it incomplete and is never
    continued. It records its own case membership, so no reader admits it as the role. ``airflow_run_dir`` adds condition C per
    case; ``time_step_h`` is the evaluated model step in hours, by default the run's only trained step.
    """
    from src import learning  # noqa: PLC0415
    from src.analysis.evaluation import evaluation_transient_artifact as sequence_artifact  # noqa: PLC0415

    path = Path(run_dir).expanduser().resolve(strict=True)
    _refuse_optuna_trial(path)
    saved_role = transient.load_transient_artifact_plan(path, time_step_h=time_step_h).role(artifact_plan.split_of(split))
    selected_role = transient.select_transient_role_cases(saved_role, saved_role.case_ids[:1] if case_ids is None else case_ids)

    target = Path(output_root).expanduser().resolve()
    if path.is_relative_to(target) or target.is_relative_to(path):
        msg = f"Scoped artifact output must be one narrow directory outside the run: {target}"
        raise ValueError(msg)
    if target.exists():
        msg = f"Scoped artifact output already exists; refusing to overwrite it: {target}"
        raise FileExistsError(msg)

    airflow = None if airflow_run_dir is None else transient.resolve_airflow_request(airflow_run_dir)
    resolution = learning.device.resolve_device(
        device_policy,
        path="device_policy",
    )
    completed = experiments.run.validate_completed_run(path)
    reporter = _progress_reporter(
        completed=completed,
        task="transient_drying",
        total_cases=len(selected_role.case_ids),
        split=split,
        device_resolution=resolution,
        output_root=target,
    )
    try:
        with experiments.run.run_reader_lease(path):
            transient.generate_transient_role_artifact(
                run_dir=path,
                role=selected_role,
                saved_role=saved_role,
                device_resolution=resolution,
                dataset_root=dataset_root,
                staging_root=target,
                completed=completed,
                progress_reporter=reporter,
                airflow=airflow,
            )
            with reporter.phase("validation"):
                sequence_artifact.cleanup_transient_resume_metadata(target)
                transient.validate_transient_role_artifact_index(target, completed=completed, role=selected_role).close()
        reporter.done()
    except BaseException:
        reporter.failure()
        raise
    finally:
        cleanup_runtime(resolution.device)
    return target


def build_artifacts(
    *,
    dataset_root: Path,
    roles: Sequence[ArtifactDatasetRole],
    runs_root: Path | None = None,
    run_dir: Path | None = None,
    run_names: Iterable[str] | None = None,
    device_policy: str = "auto",
    rebuild: bool = False,
    airflow_run_dir: Path | None = None,
    time_steps_h: Sequence[float] | None = None,
) -> dict[str, dict[str, SteadyTable | TransientTable]]:
    """
    Build or validate exactly the named roles of each selected run at each evaluated step, keyed by run path.

    Parameters
    ----------
    dataset_root : Path
        Derived raw root containing immutable final task datasets.
    roles : Sequence[{"id", "material_ood", "parameter_ood", "validation"}]
        Either the held-out roles this call releases (``id`` is the ID test) or the unlocked ``validation`` role alone,
        which is built first. There is no default: every role is evaluated only when its caller names it.
    runs_root : Path | None, optional
        Discovery root: one run or a container of runs; a non-completed leaf below it is skipped with one line.
    run_dir : Path | None, optional
        One exact run, admitted strictly: a parent of runs, an Optuna trial or a non-completed run is refused.
        Exactly one of ``runs_root`` and ``run_dir`` is required.
    run_names : Iterable[str] | None, optional
        Persisted scientific run names below ``runs_root``; refused with ``run_dir``.
    device_policy : {"auto", "cuda", "cpu"}, optional
        Runtime policy. Auto selects usable CUDA and then CPU. CUDA is strict.
        CPU avoids CUDA queries.
    rebuild : bool, optional
        Stage and validate a replacement for each exact selected target, then publish the run's replacements by renames.
        A crash between renames can leave some roles published; readers refuse roles of different producers until the
        remaining ones are rebuilt. A rebuild of a held-out role must name every published held-out role of other analysis
        code, or the run is refused before inference.
    airflow_run_dir : Path | None, optional
        Completed steady run whose predicted airflow adds condition C to every named role; it is admitted once before any
        build, a steady run's target refuses it, and an existing target that records no or another airflow run is refused.
    time_steps_h : Sequence[float] | None, optional
        Evaluated model steps of transient runs in hours, by default each run's trained steps; a step a run was not
        trained on is built as ``untrained_step`` in its labelled folder. A steady run refuses steps.

    Returns
    -------
    dict[str, dict[str, SteadyTable | TransientTable]]
        Validated tables of the named roles, keyed by run path, then by artifact split (``eval`` for the ID test), for
        a transient run by ``<split>/<step folder>``.

    Raises
    ------
    FileNotFoundError, ArtifactCacheError, TypeError, ValueError, RuntimeError
        If no or an unknown role is named, validation is named beside a held-out role, a selected run has no saved named
        role, or device resolution, run admission, saved dataset identity, cache
        validation, inference, or publication fails. Role refusals come before any build.

    Notes
    -----
    Each saved cache role is locally authoritative.

    """
    from src import learning  # noqa: PLC0415

    named = tuple(roles)
    if not named or len(set(named)) != len(named) or set(named).difference(artifact_plan.ARTIFACT_DATASET_ROLES):
        msg = f"A canonical artifact build names no known role or repeats one; name roles from {list(artifact_plan.ARTIFACT_DATASET_ROLES)}."
        raise ValueError(msg)
    if "validation" in named and len(named) > 1:
        msg = (
            "One artifact build takes either validation or held-out roles, never both, because the analysis is settled in between: build "
            "'validation' first, freeze the configurations and analysis rules, then release "
            f"{[role for role in named if role != 'validation']} in one call."
        )
        raise ValueError(msg)
    if run_dir is not None and runs_root is None and run_names is None:
        selected_dirs: Iterable[Path] = [_require_run_directory(run_dir)]
    elif runs_root is not None and run_dir is None:
        selected_dirs = iter_run_dirs(runs_root, run_names=run_names)
    else:
        msg = "A canonical artifact build selects either one exact run_dir or a runs_root with optional run_names."
        raise ValueError(msg)
    plans = [plan for path in selected_dirs for plan in load_run_artifact_plans(path, time_steps_h=time_steps_h)]
    # Every selected run must have every named role before the first inference; plan.role refuses one a run lacks.
    selected = [(plan, [role for role in plan.roles if role.dataset_role in named]) for plan in plans]
    airflow = None if airflow_run_dir is None else transient.resolve_airflow_request(airflow_run_dir)
    for plan in plans:
        for role in named:
            plan.role(artifact_plan.split_of(role))
    device_resolution = learning.device.resolve_device(
        device_policy,
        path="device_policy",
    )
    results: dict[str, dict[str, SteadyTable | TransientTable]] = {}
    for plan, plan_roles in selected:
        common.paths.record_job_log_owner(plan.run_dir)
        step = plan.evaluation_step
        if rebuild:
            frames = _rebuild_run_roles(plan=plan, roles=named, device_resolution=device_resolution, dataset_root=dataset_root, airflow=airflow)
        else:
            frames = {
                role.split: run_or_load_artifacts(
                    run_dir=plan.run_dir,
                    dataset_name=role.dataset_name,
                    split=role.split,
                    device_resolution=device_resolution,
                    dataset_root=dataset_root,
                    airflow=airflow,
                    time_step_h=None if step is None else step.time_step_h,
                )
                for role in plan_roles
            }
        keyed = frames if step is None else {f"{split}/{step.folder_name}": frame for split, frame in frames.items()}
        results.setdefault(str(plan.run_dir.resolve()), {}).update(keyed)
        cleanup_runtime(device_resolution.device)
    return results
