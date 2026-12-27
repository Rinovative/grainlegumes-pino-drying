"""Load strict path-selected evaluation artifacts without generation or inference.

Responsibilities:
  - Admit one explicit current run directory independently of its storage alias
  - Derive exact ID and OOD roots from authoritative saved split identity
  - Validate artifact schemas, payload digests, provenance, membership, and the required timing block
  - Read artifact roots only inside the admitting path, since table provenance does not prove run, timing, or role
  - Serve as the one role validator for private stages, cache hits, and reads of both tasks
  - Return a comparison-ready steady table with its admitted role record, or a transient table beside its sequence index,
    with stable canonical identity digests
  - Close the sequence indexes it admitted when a multi-role read fails
  - Report the host command that builds exactly a missing role, and the form of the rebuild command for an incompatible one
  - Refuse a run whose canonical roles, read together, record different analysis producers
  - Read a transient role at one evaluated model step; the command of a missing role names the step round-trippably, so it
    builds exactly its folder

Design principles:
  - Scientific run and saved-split evidence remain the source of artifact identity
  - ID, OOD and validation roles are explicit and cannot substitute for one another; validation is read alone, so no
    consumer draws its cases beside held-out ones
  - Artifact admission is read-only, exact, and fail-closed
  - Presentation labels and operational runtime facts remain outside scientific identity

This module does NOT:
  - Import artifact generation, reconstruct models, or execute inference
  - Create, repair, rebuild, publish, or remove artifact payloads
  - Open steady NPZ arrays; the manifest digests bind them to what the writer stored
  - Render figures or manage evaluation-session caches

Notes:
  Role admission:
    - Steady ID and OOD roles come from the saved split contract and are admitted independently under their exact run-owned roots.
    - Transient drying uses a separate sequence-index path for ID, material-OOD and parameter-OOD roles.
  Timing:
    - Both tasks carry a required top-level timing block outside scientific identity. A missing or contradictory block refuses the role.

"""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from src import common, datasets, experiments
from src.analysis.artifacts import contracts
from src.analysis.artifacts import plan as artifact_plan
from src.analysis.artifacts import tables as artifact_tables
from src.analysis.artifacts import timing as artifact_timing
from src.analysis.presentation import analysis_presentation_tables as tables

from . import evaluation_dataframe as dataframe
from . import evaluation_tables as table_records

if TYPE_CHECKING:
    from src.analysis.artifacts.analysis_artifact_tables import RawSteadyTable

    from .evaluation_tables import SteadyTable, TransientEvaluationInput, TransientTable

ArtifactRole = artifact_plan.ArtifactSplit
ArtifactSelectionRole = artifact_plan.ArtifactDatasetRole

__all__ = [
    "ArtifactRole",
    "ArtifactSelectionRole",
    "EvaluationArtifactLoadError",
    "IncompatibleEvaluationArtifactsError",
    "LoadedEvaluationArtifact",
    "LoadedRunArtifacts",
    "MissingEvaluationArtifactsError",
    "admit_role_artifact",
    "load_run_artifacts",
]


class EvaluationArtifactLoadError(RuntimeError):
    """
    Represent failure to admit run-owned evaluation artifacts.

    Parameters
    ----------
    message : str
        Human-readable admission failure and recovery guidance.
    role : {"eval", "material_ood", "parameter_ood"} | None
        Rejected artifact role when the failure is role-local.
    run_dir : pathlib.Path | None
        Exact current run directory when it is known.

    Notes
    -----
    Missing and incompatible targets use distinct subclasses so notebook callers
    can present the appropriate host-side recovery command without inspecting
    exception text.

    """

    def __init__(self, message: str, *, role: ArtifactRole | None = None, run_dir: Path | None = None) -> None:
        """Initialize the message and structured recovery context."""
        super().__init__(message)
        self.role = role
        self.run_dir = run_dir


class MissingEvaluationArtifactsError(EvaluationArtifactLoadError):
    """
    Represent absence of a required ID or OOD artifact target.

    Notes
    -----
    This error is reserved for an absent or empty target. Partial targets are
    incompatible because normal artifact generation must not trust them.

    """


class IncompatibleEvaluationArtifactsError(EvaluationArtifactLoadError):
    """
    Represent a stale, partial, changed, or contradictory artifact target.

    Notes
    -----
    The associated message identifies the rejected role and gives the form of the
    host-side rebuild command.

    """


@dataclass(frozen=True, slots=True)
class LoadedEvaluationArtifact:
    """
    Store one validated role-local artifact owned by an evaluable run.

    Parameters
    ----------
    split_role : {"eval", "material_ood", "parameter_ood"}
        Exact saved split role represented by the artifact.
    dataset_name : str
        Canonical saved dataset identity for the role.
    root : pathlib.Path
        Exact resolved run-owned artifact root.
    data : SteadyTable | TransientEvaluationInput
        Comparison-ready steady table with its admitted record, or the transient table beside its sequence index.
    identity_sha256 : str
        Canonical SHA-256 digest of the complete validated provenance document.

    """

    split_role: ArtifactRole
    dataset_name: str
    root: Path
    data: SteadyTable | TransientEvaluationInput
    identity_sha256: str

    @property
    def table(self) -> SteadyTable | TransientTable:
        """Return the presentation table of the role: the steady table itself, or the transient envelope's table."""
        return self.data.table if isinstance(self.data, table_records.TransientEvaluationInput) else self.data

    def close(self) -> None:
        """Close the admitted sequence index of a transient role, for a role nobody hands on; a steady role holds none."""
        if isinstance(self.data, table_records.TransientEvaluationInput) and not isinstance(self.data.source, tuple):
            self.data.source.close()


@dataclass(frozen=True, slots=True)
class LoadedRunArtifacts:
    """
    Store validated ID and OOD artifacts for one scientifically identified run.

    Parameters
    ----------
    task : str
        Canonical registered task identifier.
    run_name : str
        Immutable scientific run name used for persisted identity.
    run_dir : pathlib.Path
        Exact resolved current run directory.
    id_artifact : LoadedEvaluationArtifact
        Artifact bound to saved ID-test membership and ``analysis/id``.
    material_ood_artifact, parameter_ood_artifact : LoadedEvaluationArtifact
        Artifacts bound to saved material-OOD and parameter-OOD membership and their named roots.
    validation_artifact : LoadedEvaluationArtifact
        Artifact bound to the recorded validation membership and ``analysis/validation``, never beside a held-out one.

    """

    task: str
    run_name: str
    run_dir: Path
    id_artifact: LoadedEvaluationArtifact | None
    material_ood_artifact: LoadedEvaluationArtifact | None = None
    parameter_ood_artifact: LoadedEvaluationArtifact | None = None
    validation_artifact: LoadedEvaluationArtifact | None = None
    selected_checkpoint_role: str = "best"
    selected_checkpoint_epoch: int | None = None
    selected_checkpoint_sha256: str = ""
    summary: Mapping[str, Any] | None = None

    @property
    def scientific_run_name(self) -> str:
        """Return the immutable scientific identity saved in config.yaml."""
        return self.run_name

    @property
    def storage_alias(self) -> str:
        """Return the mutable current directory leaf used for storage."""
        return self.run_dir.name

    def artifact(self, role: ArtifactSelectionRole) -> LoadedEvaluationArtifact | None:
        """Return the loaded artifact of one Dataset role, ``None`` when it was not selected or does not exist."""
        return cast("LoadedEvaluationArtifact | None", getattr(self, f"{role}_artifact"))

    def role_artifacts(self) -> dict[ArtifactSelectionRole, LoadedEvaluationArtifact]:
        """Return every loaded artifact keyed by its Dataset role, in canonical role order."""
        return {role: artifact for role in artifact_plan.ARTIFACT_DATASET_ROLES if (artifact := self.artifact(role)) is not None}


@dataclass(frozen=True, slots=True)
class _SavedRole:
    """
    Store authoritative saved-run evidence for one artifact role.

    Parameters
    ----------
    plan : ArtifactRolePlan
        Saved role with every source Dataset identity and ordered membership, in split order.
    root : pathlib.Path
        Exact resolved run-owned artifact root for the role.

    """

    plan: artifact_plan.ArtifactRolePlan
    root: Path

    @property
    def split_role(self) -> ArtifactRole:
        """Return the persisted artifact split of the role."""
        return self.plan.split

    @property
    def dataset_name(self) -> str:
        """Return the role's artifact Dataset name."""
        return self.plan.dataset_name

    @property
    def source_indices(self) -> tuple[int, ...]:
        """Return the exact ordered saved membership as positions in the concatenated sources."""
        return self.plan.source_indices


def _mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    """
    Return one mapping with a path-qualified error.

    Parameters
    ----------
    value : Any
        Candidate mapping value.
    label : str
        Semantic path used in validation failures.

    Returns
    -------
    collections.abc.Mapping
        The admitted mapping without copying it.

    Raises
    ------
    TypeError
        If ``value`` is not a mapping.

    """
    if not isinstance(value, Mapping):
        msg = f"{label} must be a mapping."
        raise TypeError(msg)
    return value


def artifact_command(
    *,
    run_dir: Path,
    roles: Sequence[artifact_plan.ArtifactDatasetRole],
    time_step_h: float | None = None,
) -> str:
    """Return the host wrapper command that builds exactly ``roles`` of one current run, at one evaluated step when given."""
    selection = "".join(f" --split {role}" for role in roles)
    # repr round-trips the float, so the command builds exactly this step's folder (0.2500004 never becomes 0.25).
    step = "" if time_step_h is None else f" --time-step-h {float(time_step_h)!r}"
    return (
        "./scripts/slurm_ml.sh --mode cpu --partition standard --cpus-per-task 4 "
        "--mem 16G --time 02:00:00 artifacts --run-dir "
        f"{shlex.quote(str(run_dir))}{selection}{step}"
    )


def _missing(
    *, task: str, run_name: str, run_dir: Path, role: ArtifactRole, root: Path, time_step_h: float | None = None
) -> MissingEvaluationArtifactsError:
    """
    Build an actionable missing-artifact failure.

    Parameters
    ----------
    task, run_name : str
        Canonical completed-run selection.
    run_dir : pathlib.Path
        Exact current run directory used by the recovery command.
    role : {"eval", "material_ood", "parameter_ood"}
        Missing saved split role.
    root : pathlib.Path
        Exact expected artifact root.
    time_step_h : float | None, optional
        Evaluated model step of a transient role, named in the command.

    Returns
    -------
    MissingEvaluationArtifactsError
        Failure carrying the generic host-side build command.

    """
    command = artifact_command(run_dir=run_dir, roles=(artifact_plan.dataset_role_of(role),), time_step_h=time_step_h)
    return MissingEvaluationArtifactsError(
        f"Evaluation artifacts are missing for run {task}/{run_name} ({role} expected at {root}).\nBuild them locally:\n  {command}",
        role=role,
        run_dir=run_dir,
    )


def _incompatible(
    *,
    task: str,
    run_name: str,
    run_dir: Path,
    role: ArtifactRole,
    root: Path,
    reason: str,
) -> IncompatibleEvaluationArtifactsError:
    """
    Build an actionable incompatible-artifact failure.

    Parameters
    ----------
    task, run_name : str
        Canonical completed-run selection.
    run_dir : pathlib.Path
        Exact current run directory.
    role : {"eval", "material_ood", "parameter_ood"}
        Rejected saved split role.
    root : pathlib.Path
        Exact observed artifact root.
    reason : str
        Path-qualified admission failure.

    Returns
    -------
    IncompatibleEvaluationArtifactsError
        Failure carrying the form of the rebuild command.

    """
    return IncompatibleEvaluationArtifactsError(
        f"Evaluation artifacts are incompatible with run {task}/{run_name} ({role} at {root}): {reason}\nTo use it, {contracts.REBUILD_REMEDY}.",
        role=role,
        run_dir=run_dir,
    )


def _saved_roles(run_dir: Path, admitted: Mapping[str, Any]) -> dict[ArtifactSelectionRole, _SavedRole]:
    """Resolve every role of a steady run's artifact plan (ID test, planned OOD roles, validation), keyed by Dataset role."""
    plan = artifact_plan.artifact_plan_from_completed(admitted, run_dir=run_dir)
    return {role.dataset_role: _SavedRole(plan=role, root=role.root(run_dir).absolute()) for role in plan.roles}


def _validate_payload_membership(
    *,
    frame: pd.DataFrame,
    provenance: Mapping[str, Any],
    role: _SavedRole,
) -> None:
    """
    Bind table rows and manifest NPZ paths to exact saved membership.

    Parameters
    ----------
    frame : pandas.DataFrame
        Current-schema evaluation table.
    provenance : collections.abc.Mapping
        Complete admitted artifact provenance.
    role : _SavedRole
        Authoritative role identity, ordered membership and root.

    Raises
    ------
    ValueError
        If row identities, case paths, or output-manifest membership disagree.

    Notes
    -----
    Validation uses persisted scalar identities and file digests. It never opens
    or decompresses the NPZ arrays.

    """
    source_indices = tuple(int(value) for value in frame["source_index"].tolist())
    split_local_indices = tuple(int(value) for value in frame["split_local_index"].tolist())
    case_indices = tuple(int(value) for value in frame["case_index"].tolist())
    if source_indices != role.source_indices:
        msg = "Artifact Parquet ordered source_index values do not match saved membership."
        raise ValueError(msg)
    if split_local_indices != tuple(range(len(source_indices))):
        msg = "Artifact Parquet split_local_index values do not preserve saved membership order."
        raise ValueError(msg)
    expected_case_indices = tuple(source_index + 1 for source_index in source_indices)
    if case_indices != expected_case_indices:
        msg = "Artifact Parquet case_index values do not match saved source identities."
        raise ValueError(msg)
    if tuple(frame["source_dataset_id"].tolist()) != role.plan.case_source_dataset_ids:
        msg = "Artifact Parquet source_dataset_id values do not name each case's saved source Dataset."
        raise ValueError(msg)

    case_files = contracts.dataset_case_payload_filenames(role.plan.case_ids)
    if tuple(Path(value).name for value in frame["npz_path"].tolist()) != case_files:
        msg = "Artifact Parquet NPZ paths do not identify exact run-owned case payloads."
        raise ValueError(msg)
    if sorted(contracts.manifest_npz_digests(provenance["outputs"])) != sorted(f"npz/{name}" for name in case_files):
        msg = "Artifact manifest NPZ membership does not match saved source membership."
        raise ValueError(msg)


def _bind_artifact_to_run(*, frame: SteadyTable, role: _SavedRole, admitted: Mapping[str, Any]) -> str:
    """
    Bind one admitted artifact to its authoritative evaluable run.

    Parameters
    ----------
    frame : SteadyTable
        Evaluation table with complete admitted provenance.
    role : _SavedRole
        Authoritative saved role and artifact root.
    admitted : collections.abc.Mapping
        Completed-run evidence from the run admission gate.

    Returns
    -------
    str
        Canonical SHA-256 digest of the validated artifact identity.

    Raises
    ------
    TypeError, ValueError, ComparisonCompatibilityError
        If the artifact kind, the recorded identity, the payload membership, the runtime or the timing disagrees.

    """
    provenance = dataframe.require_complete_provenance(frame)
    if provenance.get("artifact_kind") != contracts.STEADY_ARTIFACT_KIND:
        msg = f"Artifact kind must be {contracts.STEADY_ARTIFACT_KIND!r} for a steady role."
        raise ValueError(msg)
    # The producer is recorded evidence, so a role of other analysis code stays readable; everything else must be this run's.
    expected = contracts.artifact_identity_payload({**contracts.steady_role_provenance(admitted, role.plan), "producer": provenance.get("producer")})
    recorded = contracts.artifact_identity_payload(provenance)
    if recorded != expected:
        differing = sorted(name for name in expected.keys() | recorded.keys() if recorded.get(name) != expected.get(name))
        msg = f"Artifact provenance does not match the saved run role in {differing}."
        raise ValueError(msg)
    _validate_payload_membership(frame=frame.rows, provenance=provenance, role=role)
    if contracts.validate_runtime_provenance(provenance.get("runtime")) != expected["generation"]["inference_batch_size"]:
        msg = "Artifact runtime inference batch size does not match the evaluable run evaluation batch size."
        raise ValueError(msg)
    timing = artifact_timing.timing_block(provenance, records=frozenset({"report"}))
    _validate_runtime_comparison_binding(timing["report"], frame=frame, role=role)
    return contracts.artifact_identity_digest(provenance)


def _validate_runtime_comparison_binding(
    value: Any,
    *,
    frame: SteadyTable,
    role: _SavedRole,
) -> dict[str, Any]:
    """Bind the required timing report to exact run, Dataset, role, and cases."""
    payload = artifact_timing.validate_runtime_comparison(value)
    provenance = dataframe.require_complete_provenance(frame)
    runtime = _mapping(provenance.get("runtime"), label="artifact provenance runtime")
    expected_dataset = artifact_timing.runtime_dataset_identity(provenance)
    cases = payload["cases"]
    if payload["dataset_identity"] != expected_dataset or payload["model_identity"] != artifact_timing.runtime_model_identity(provenance):
        msg = "Runtime comparison disagrees with exact artifact Dataset or checkpoint identity."
        raise ValueError(msg)
    if payload["split_role"] != role.split_role or payload["measurement"]["batch_size"] != runtime.get("inference_batch_size"):
        msg = "Runtime comparison disagrees with the artifact role or evaluation batch size."
        raise ValueError(msg)
    if tuple(case["source_index"] for case in cases) != tuple(int(value) for value in frame.rows["source_index"]):
        msg = "Runtime comparison source membership disagrees with the artifact."
        raise ValueError(msg)
    if tuple(case["case_id"] for case in cases) != role.plan.case_ids:
        msg = "Runtime comparison case identity disagrees with the saved Dataset."
        raise ValueError(msg)
    return payload


def _read_artifact_root(artifact_root: str | Path) -> SteadyTable:
    """
    Read one explicit artifact root and its manifest-declared Parquet payload.

    The table carries complete provenance (table and provenance agree) but is not
    admitted against a run, timing, or role; callers bind it with
    ``_bind_artifact_to_run``. Never scans for alternate tables or sidecars.

    Raises
    ------
    OSError, ValueError, ComparisonCompatibilityError
        If provenance is unreadable, the manifest does not match the payload
        files, or table/provenance contracts disagree.

    """
    root = Path(artifact_root).resolve()
    provenance = json.loads(contracts.artifact_provenance_path(root).read_text(encoding="utf-8"))
    contracts.require_output_structure(root, provenance["outputs"])
    raw: RawSteadyTable = tables.AnalysisTable(
        # Parquet may restore attrs a writer once stored
        rows=tables.detached_rows(pd.read_parquet(root / common.paths.ANALYSIS_ARTIFACTS_FILENAME)),
        metadata=artifact_tables.RawSteadyMetadata(artifact_root=str(root), artifact_provenance=provenance),
    )
    frame = dataframe.build_eval_df(raw)
    frame.rows.loc[:, "npz_path"] = [str(contracts.resolve_case_payload_path(root, stored)) for stored in frame.rows["npz_path"].tolist()]
    return frame


def _load_role(role: _SavedRole, run_dir: Path, admitted: Mapping[str, Any]) -> LoadedEvaluationArtifact:
    """
    Load and bind one exact steady role without NPZ array access or mutation.

    Parameters
    ----------
    role : _SavedRole
        Authoritative saved role identity and target root.
    run_dir : pathlib.Path
        Exact current run directory owning the artifacts.
    admitted : collections.abc.Mapping
        Completed-run evidence from the run admission gate.

    Returns
    -------
    LoadedEvaluationArtifact
        Role-local frame, root, dataset identity, and canonical digest.

    Raises
    ------
    MissingEvaluationArtifactsError
        If the exact role target is absent or empty.
    IncompatibleEvaluationArtifactsError
        If the target is partial, unreadable, changed, or contradictory.

    """
    root = role.root
    target: dict[str, Any] = {
        "task": admitted["config"]["task"],
        "run_name": str(admitted["scientific_run_name"]),
        "run_dir": run_dir,
        "role": role.split_role,
        "root": root,
    }
    provenance_path = contracts.artifact_provenance_path(root)
    if not provenance_path.is_file():
        if not root.exists() or not any(root.iterdir()):
            raise _missing(**target)
        raise _incompatible(**target, reason=f"partial artifact target has no completion marker {provenance_path.name}")
    try:
        frame = _read_artifact_root(root)
        identity_sha256 = _bind_artifact_to_run(frame=frame, role=role, admitted=admitted)
    except Exception as error:
        raise _incompatible(**target, reason=f"{type(error).__name__}: {error}") from error
    metadata = replace(
        frame.metadata,
        artifact_root=str(root.resolve()),
        artifact_kind="steady_field",
        completed_run_config=admitted["config"],
        completed_run_summary=admitted["summary"],
    )
    return LoadedEvaluationArtifact(
        split_role=role.split_role,
        dataset_name=role.dataset_name,
        root=root,
        data=tables.AnalysisTable(rows=frame.rows, metadata=metadata),
        identity_sha256=identity_sha256,
    )


def _physical_split(split: Mapping[str, Any]) -> dict[str, Any]:
    """Return the admitted split's Dataset identities and role memberships, without the task's item expansion."""
    payload = datasets.preprocessing.splits.admit_split(split).as_payload()
    return {"dataset_identity": payload["dataset_identity"], "roles": payload["roles"]}


def _transient_role_artifact(
    run_dir: Path,
    admitted: Mapping[str, Any],
    plan: artifact_plan.ArtifactPlan,
    *,
    selection_role: ArtifactSelectionRole,
    root: Path | str | None = None,
) -> LoadedEvaluationArtifact:
    """Admit one transient sequence role at its canonical root or a private stage."""
    from src.analysis.artifacts import transient  # noqa: PLC0415

    split_role = artifact_plan.split_of(selection_role)
    if split_role not in {"eval", "validation"} and split_role not in plan.ood_roles:
        raise _missing(
            task="transient_drying",
            run_name=plan.run_name,
            run_dir=run_dir,
            role=split_role,
            root=common.paths.resolve_analysis_root(run_dir) / split_role,
        )
    role_plan = plan.role(split_role)
    step_h = None if role_plan.evaluation_step is None else role_plan.evaluation_step.time_step_h
    target = role_plan.root(run_dir).absolute() if root is None else Path(root).expanduser().resolve()
    identity: dict[str, Any] = {"task": "transient_drying", "run_name": plan.run_name, "run_dir": run_dir, "role": split_role, "root": target}
    marker = contracts.artifact_provenance_path(target)
    if not marker.is_file():
        if not target.exists() or not any(target.iterdir()):
            raise _missing(**identity, time_step_h=step_h)
        raise _incompatible(**identity, reason=f"partial sequence artifact has no completion marker {marker.name}")
    try:
        loaded = transient.validate_transient_role_artifact_index(target, completed=admitted, role=role_plan)
    except Exception as error:
        raise _incompatible(**identity, reason=f"{type(error).__name__}: {error}") from error
    try:
        metadata = table_records.TransientEvaluationMetadata(
            artifact_provenance=loaded.provenance,
            unavailable_horizons=tuple(loaded.unavailable_horizons),
            scaling_state=admitted["normalizer_state"],
            artifact_root=str(target.resolve()),
            completed_run_config=cast("Mapping[str, Any]", admitted["config"]),
            completed_run_summary=_mapping(admitted.get("summary"), label="completed transient summary"),
            physical_split=_physical_split(_mapping(admitted.get("split_indices"), label="admitted transient split")),
        )
    except BaseException:
        loaded.close()  # the index was admitted here and nobody else holds it yet
        raise
    # The sequence index is a runtime object of the digest-owned transient artifact module; the envelope keeps it beside the table.
    return LoadedEvaluationArtifact(
        split_role=split_role,
        dataset_name=role_plan.dataset_name,
        root=target,
        data=table_records.TransientEvaluationInput(
            table=tables.AnalysisTable(rows=tables.detached_rows(loaded.frame), metadata=metadata), source=loaded
        ),
        identity_sha256=loaded.identity_sha256,
    )


def _require_role_selection(artifact_roles: tuple[ArtifactSelectionRole, ...]) -> None:
    """Refuse an empty, repeated or unknown artifact role selection, and validation beside a held-out role, so no figure mixes the two."""
    if not artifact_roles or len(set(artifact_roles)) != len(artifact_roles) or set(artifact_roles).difference(artifact_plan.ARTIFACT_DATASET_ROLES):
        msg = f"artifact_roles must contain unique values from {list(artifact_plan.ARTIFACT_DATASET_ROLES)}."
        raise ValueError(msg)
    contracts.refuse_validation_beside_held_out(artifact_roles)


def _require_one_producer(run_dir: Path, loaded: Mapping[ArtifactSelectionRole, LoadedEvaluationArtifact]) -> None:
    """
    Refuse a run whose canonical roles, read together, record different analysis producers.

    Roles of other analysis code are read as evidence, but one run must not mix producers: a crash between the renames
    of a rebuild, or a read that straddles a publication, would otherwise pair roles of two codes. Roles of one producer
    from two builds are equivalent evidence, because each role is bound to the run's checkpoint, configuration,
    normalizer and Dataset before this check. The reader may retry; a persistent mix is repaired by rebuilding every role read.
    """
    try:
        contracts.require_common_analysis_producer({role: artifact.table.metadata.artifact_provenance for role, artifact in loaded.items()})
    except ValueError as error:
        msg = f"The artifacts of {run_dir.name} carry two analysis producers: {error}"
        raise IncompatibleEvaluationArtifactsError(msg, run_dir=run_dir) from error


def _load_admitted_transient_run_artifacts(
    run_dir: Path,
    admitted: Mapping[str, Any],
    *,
    artifact_roles: tuple[ArtifactSelectionRole, ...],
    time_step_h: float | None = None,
) -> LoadedRunArtifacts:
    """Load completed transient sequence roles at one evaluated step without static artifact assumptions."""
    plan = artifact_plan.artifact_plan_from_completed(admitted, run_dir=run_dir, time_step_h=time_step_h)
    _require_role_selection(artifact_roles)
    loaded: dict[ArtifactSelectionRole, LoadedEvaluationArtifact] = {}
    try:
        for selection_role in artifact_plan.ARTIFACT_DATASET_ROLES:
            if selection_role in artifact_roles:
                loaded[selection_role] = _transient_role_artifact(run_dir, admitted, plan, selection_role=selection_role)
        _require_one_producer(run_dir, loaded)
    except BaseException:
        for artifact in loaded.values():  # nobody holds the indexes admitted before the failure
            artifact.close()
        raise
    summary = _mapping(admitted.get("summary"), label="completed transient summary")
    return LoadedRunArtifacts(
        task="transient_drying",
        run_name=plan.run_name,
        run_dir=run_dir,
        id_artifact=loaded.get("id"),
        material_ood_artifact=loaded.get("material_ood"),
        parameter_ood_artifact=loaded.get("parameter_ood"),
        validation_artifact=loaded.get("validation"),
        selected_checkpoint_role=str(admitted["selected_checkpoint_role"]),
        selected_checkpoint_epoch=int(admitted["selected_checkpoint_epoch"]),
        selected_checkpoint_sha256=str(admitted["selected_checkpoint_sha256"]),
        summary=deepcopy(dict(summary)),
    )


def _load_admitted_run_artifacts(
    run_dir: Path,
    admitted: Mapping[str, Any],
    *,
    artifact_roles: tuple[ArtifactSelectionRole, ...] | None = None,
    time_step_h: float | None = None,
) -> LoadedRunArtifacts:
    """Load the named roles, by default every held-out one, of one already admitted run path, a transient run's at one evaluated step."""
    run_dir = run_dir.expanduser().resolve()
    task_spec = experiments.config.loader.validate_resolved_task_contract(_mapping(admitted.get("config"), label="evaluable config"))
    if task_spec.id == "transient_drying":
        selected_roles: tuple[ArtifactSelectionRole, ...]
        if artifact_roles is None:
            selected_roles = artifact_plan.artifact_plan_from_completed(admitted, run_dir=run_dir, time_step_h=time_step_h).held_out_roles
        else:
            selected_roles = artifact_roles
        return _load_admitted_transient_run_artifacts(run_dir, admitted, artifact_roles=selected_roles, time_step_h=time_step_h)
    if time_step_h is not None:
        msg = "Evaluated steps are supported only for transient artifacts."
        raise ValueError(msg)
    saved_roles = _saved_roles(run_dir, admitted)
    if artifact_roles is None:
        artifact_roles = tuple(role for role in artifact_plan.HELD_OUT_DATASET_ROLES if role in saved_roles)
    _require_role_selection(artifact_roles)
    unplanned = [role for role in artifact_roles if role not in saved_roles]
    if unplanned:
        msg = f"Evaluable run has no saved {unplanned[0]} role."
        raise ValueError(msg)
    loaded: dict[ArtifactSelectionRole, LoadedEvaluationArtifact] = {
        role: _load_role(saved_roles[role], run_dir, admitted) for role in artifact_roles
    }
    _require_one_producer(run_dir, loaded)
    return LoadedRunArtifacts(
        task=task_spec.id,
        run_name=str(admitted["scientific_run_name"]),
        run_dir=run_dir,
        id_artifact=loaded.get("id"),
        material_ood_artifact=loaded.get("material_ood"),
        parameter_ood_artifact=loaded.get("parameter_ood"),
        validation_artifact=loaded.get("validation"),
        selected_checkpoint_role=str(admitted["selected_checkpoint_role"]),
        selected_checkpoint_epoch=int(admitted["selected_checkpoint_epoch"]),
        selected_checkpoint_sha256=str(admitted["selected_checkpoint_sha256"]),
        summary=deepcopy(dict(admitted["summary"])),
    )


def admit_role_artifact(
    run_dir: Path | str,
    admitted: Mapping[str, Any],
    *,
    selection_role: ArtifactSelectionRole,
    root: Path | str | None = None,
    time_step_h: float | None = None,
) -> LoadedEvaluationArtifact:
    """
    Admit one role artifact through the authoritative validator of its task, a transient role at one evaluated step.

    Parameters
    ----------
    run_dir : pathlib.Path | str
        Completed run that owns the role.
    admitted : collections.abc.Mapping
        Completed-run evidence from the run admission gate.
    selection_role : {"id", "material_ood", "parameter_ood"}
        Saved role whose exact membership the artifact must carry.
    root : pathlib.Path | str | None, optional
        Private build stage to admit instead of the canonical role root; the saved
        membership still applies unchanged.
    time_step_h : float | None, optional
        Evaluated model step of a transient role in hours; None selects the run's only trained step.

    Returns
    -------
    LoadedEvaluationArtifact
        The role with the same table record (or transient envelope) the read path returns.

    Raises
    ------
    MissingEvaluationArtifactsError, IncompatibleEvaluationArtifactsError
        If the target is absent, partial, or contradicts any bound evidence.

    Notes
    -----
    The artifact service admits each stage before publication, each cache hit and
    each published target through this function, so write, cache and read share
    one validator.

    """
    path = Path(run_dir).expanduser().resolve()
    task_spec = experiments.config.loader.validate_resolved_task_contract(_mapping(admitted.get("config"), label="evaluable config"))
    if task_spec.id == "transient_drying":
        plan = artifact_plan.artifact_plan_from_completed(admitted, run_dir=path, time_step_h=time_step_h)
        return _transient_role_artifact(path, admitted, plan, selection_role=selection_role, root=root)
    role = _saved_roles(path, admitted).get(selection_role)
    if role is None:
        msg = f"Evaluable run has no saved {selection_role} role."
        raise ValueError(msg)
    return _load_role(role if root is None else replace(role, root=Path(root).expanduser().absolute()), path, admitted)


def load_run_artifacts(
    run_dir: Path | str,
    *,
    artifact_roles: tuple[ArtifactSelectionRole, ...] | None = None,
    time_step_h: float | None = None,
) -> LoadedRunArtifacts:
    """
    Load strict artifacts from one explicit current run directory: by default its held-out roles, the validation role only named alone.

    The directory may be a direct run or Optuna trial at any current location.
    Its leaf is a storage alias; immutable scientific identity comes only from
    validated ``config.yaml`` and ``summary.json`` evidence. A transient run is read at ``time_step_h``, by default at
    its only trained step.
    """
    path = Path(run_dir).expanduser().resolve()
    with experiments.run.saved_artifact_run_lease(path) as admitted:
        return _load_admitted_run_artifacts(path, admitted, artifact_roles=artifact_roles, time_step_h=time_step_h)
