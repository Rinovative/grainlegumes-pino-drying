"""Resolve which Datasets and cases each artifact role of an evaluable run covers, the same way for both tasks.

Responsibilities:
  - Project the admitted split of a completed run into its held-out roles (ID test and the non-empty material-OOD and
    parameter-OOD roles) and its validation role, the choosing half of the Dataset's validation cases
  - Keep every OOD Evaluation source in split order with its identity, ordered cases, membership digest and assignment
  - Name each role's artifact Dataset and folder and project its shared provenance block
  - Re-admit each role member's Generation source case through its saved Dataset manifest selector
  - Bind a transient plan to one evaluated model step: a trained step of the run, or an explicitly requested
    untrained step, with its own artifact folder

Design principles:
  - The persisted split, admitted by the one split loader, is the only membership authority
  - Both tasks share one role plan; task readers only open and check the parts it names
  - An empty OOD role is not planned, so it gets no folder, artifact or metric
  - The validation role is no held-out role: it is read only when named, never as part of a run's held-out roles
  - A member without exactly one admitted Generation source is refused, never skipped
  - The run's resolved ``data.time_steps_h`` alone decides whether a step is trained; a step is never relabelled

This module does NOT:
  - Open Dataset tensor payloads, run inference or write artifacts
  - Admit run bundles; callers pass already admitted completed-run evidence
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src import common, datasets, domain, generation

# ``confirmation`` is in no tuple below: no artifact is built of it, only run scores and heating plans read it, under the validation role.
ArtifactSplit = Literal["eval", "material_ood", "parameter_ood", "validation", "confirmation"]
ArtifactDatasetRole = Literal["id", "material_ood", "parameter_ood", "validation"]
StepMode = Literal["trained_step", "untrained_step"]
STEP_MODES: tuple[StepMode, ...] = ("trained_step", "untrained_step")
# The folder names EvaluationStep.folder_name produces, admitted as artifact leaves below a role root.
STEP_FOLDER_PATTERN = re.compile(r"dt-[0-9a-z]+h(-untrained)?")
# Artifact splits in canonical order; an OOD split and the validation split name their Dataset role and saved split role alike.
ARTIFACT_SPLITS: tuple[ArtifactSplit, ...] = ("eval", "material_ood", "parameter_ood", "validation")
HELD_OUT_DATASET_ROLES: tuple[ArtifactDatasetRole, ...] = ("id", "material_ood", "parameter_ood")
ARTIFACT_DATASET_ROLES: tuple[ArtifactDatasetRole, ...] = (*HELD_OUT_DATASET_ROLES, "validation")
SOURCE_SELECTOR_KEYS = (
    "campaign_name",
    "campaign_digest",
    "material_family",
    "case_id",
    "case_input_id",
    "simulation_case_id",
    "case_hdf5_sha256",
)


def dataset_role_of(split: ArtifactSplit) -> ArtifactDatasetRole:
    """Return the Dataset role of one artifact split: ``id`` for ``eval``, ``validation`` for ``confirmation``, the split itself otherwise."""
    if split == "confirmation":
        return "validation"
    return "id" if split == "eval" else split


def split_of(dataset_role: ArtifactDatasetRole) -> ArtifactSplit:
    """Return the artifact split of one Dataset role: ``eval`` for ``id``, the role itself otherwise."""
    return "eval" if dataset_role == "id" else dataset_role


@dataclass(frozen=True, slots=True)
class EvaluationStep:
    """One evaluated transient model step in hours and whether the run was trained on it."""

    time_step_h: float
    step_mode: StepMode

    def __post_init__(self) -> None:
        """Admit a positive step in hours and a known step mode."""
        object.__setattr__(self, "time_step_h", domain.time_axis.positive_hours(self.time_step_h, label="evaluated model step"))
        if self.step_mode not in STEP_MODES:
            msg = f"Evaluated step mode must be one of {list(STEP_MODES)}, got {self.step_mode!r}."
            raise ValueError(msg)

    @property
    def folder_name(self) -> str:
        """Return the artifact folder of this step: ``dt-0p25h``, or ``dt-0p5h-untrained`` for an untrained step."""
        suffix = "" if self.step_mode == "trained_step" else "-untrained"
        return f"dt-{common.names.number_token(self.time_step_h)}h{suffix}"

    def as_dict(self) -> dict[str, Any]:
        """Return the persisted step evidence."""
        return {"time_step_h": self.time_step_h, "step_mode": self.step_mode}


def trained_time_steps(completed: Mapping[str, Any]) -> tuple[float, ...]:
    """Return the trained model steps of an admitted transient run from its resolved ``data.time_steps_h``."""
    config = completed.get("config")
    data = config.get("data") if isinstance(config, Mapping) else None
    steps = data.get("time_steps_h") if isinstance(data, Mapping) else None
    if not isinstance(steps, (list, tuple)) or not steps:
        msg = "Completed transient run lacks data.time_steps_h; runs trained before model steps in hours are not evaluated. Retrain it."
        raise ValueError(msg)
    return tuple(domain.time_axis.positive_hours(step, label="data.time_steps_h entry") for step in steps)


def evaluation_step(completed: Mapping[str, Any], time_step_h: float) -> EvaluationStep:
    """Return one requested step labelled by the run: ``trained_step`` when it is a trained step, ``untrained_step`` otherwise."""
    step = domain.time_axis.positive_hours(time_step_h, label="evaluated model step")
    trained = [value for value in trained_time_steps(completed) if abs(value - step) <= domain.time_axis.TIME_TOLERANCE_H]
    return EvaluationStep(trained[0], "trained_step") if trained else EvaluationStep(step, "untrained_step")


def admit_evaluation_step(completed: Mapping[str, Any], step: EvaluationStep) -> EvaluationStep:
    """Refuse a step whose mode contradicts the run's trained steps: a trained step is never evaluated as untrained."""
    expected = evaluation_step(completed, step.time_step_h)
    if expected != step:
        msg = (
            f"Evaluated step {step.time_step_h} h labelled {step.step_mode!r} contradicts the run's trained steps "
            f"{list(trained_time_steps(completed))} h; it is evaluated only as {expected.step_mode!r}."
        )
        raise ValueError(msg)
    return expected


def default_evaluation_steps(completed: Mapping[str, Any]) -> tuple[EvaluationStep, ...]:
    """Return the default artifact targets of a transient run: each of its trained steps."""
    return tuple(EvaluationStep(step, "trained_step") for step in trained_time_steps(completed))


@dataclass(frozen=True, slots=True)
class ArtifactRolePlan:
    """Bind one artifact role to its ordered source Datasets, their identities, saved case membership and, for transient, evaluated step."""

    split: ArtifactSplit
    dataset_role: ArtifactDatasetRole
    dataset_name: str
    source_dataset_ids: tuple[str, ...]
    source_identities: tuple[Mapping[str, Any], ...]
    case_ids_by_source: tuple[tuple[str, ...], ...]
    membership_digests: tuple[str, ...]
    evaluation_assignments: tuple[Mapping[str, Any], ...] = ()
    evaluation_step: EvaluationStep | None = None

    @property
    def split_role(self) -> datasets.preprocessing.splits.SplitRole:
        """Return the saved split role this artifact role reopens."""
        return "id_test" if self.split == "eval" else self.split

    def root(self, run_dir: Path | str) -> Path:
        """Return this role's folder below ``analysis``: ``id``, ``validation`` or ``<OOD role>/<dataset name>``, plus the evaluated step's folder."""
        if self.split == "validation":
            role_root = common.paths.resolve_validation_analysis_dir(run_dir)
        elif self.split == "eval":
            role_root = common.paths.resolve_id_analysis_dir(run_dir)
        else:
            role_root = common.paths.resolve_ood_analysis_dir(run_dir, self.split, self.dataset_name)
        return role_root if self.evaluation_step is None else role_root / self.evaluation_step.folder_name

    @property
    def case_ids(self) -> tuple[str, ...]:
        """Return member case IDs in split order across all sources."""
        return tuple(case_id for case_ids in self.case_ids_by_source for case_id in case_ids)

    @property
    def case_source_dataset_ids(self) -> tuple[str, ...]:
        """Return the source Dataset ID of every member case in split order."""
        return tuple(dataset_id for dataset_id, case_ids in zip(self.source_dataset_ids, self.case_ids_by_source, strict=True) for _ in case_ids)

    @property
    def source_indices(self) -> tuple[int, ...]:
        """Return member positions in the ordered concatenation of the sources' complete Datasets."""
        positions: list[int] = []
        offset = 0
        for identity, case_ids in zip(self.source_identities, self.case_ids_by_source, strict=True):
            position_by_id = {case_id: index for index, case_id in enumerate(identity["case_ids"])}
            positions.extend(offset + position_by_id[case_id] for case_id in case_ids)
            offset += len(identity["case_ids"])
        return tuple(positions)

    def dataset_provenance(self) -> dict[str, Any]:
        """Return the artifact provenance ``dataset`` block both tasks persist for this role."""
        return {
            "name": self.dataset_name,
            "role": self.dataset_role,
            "source_dataset_ids": list(self.source_dataset_ids),
            "source_identities": [dict(value) for value in self.source_identities],
            "case_ids_by_source": [list(values) for values in self.case_ids_by_source],
            "membership_digests": list(self.membership_digests),
            "evaluation_assignments": [dict(value) for value in self.evaluation_assignments],
        }


@dataclass(frozen=True, slots=True)
class ArtifactPlan:
    """Bind one completed run of either task to its ID-test role, its non-empty OOD Evaluation roles and its validation role."""

    run_dir: Path
    run_name: str
    task: str
    id_role: ArtifactRolePlan
    ood_roles: Mapping[ArtifactSplit, ArtifactRolePlan]
    evaluation_step: EvaluationStep | None = None
    validation_role: ArtifactRolePlan | None = None

    @property
    def roles(self) -> tuple[ArtifactRolePlan, ...]:
        """Return the ID-test role, every planned OOD role and the validation role in canonical order."""
        return (self.id_role, *self.ood_roles.values(), *(() if self.validation_role is None else (self.validation_role,)))

    @property
    def held_out_roles(self) -> tuple[ArtifactDatasetRole, ...]:
        """Return the held-out Dataset roles this run has, in canonical order, which a read takes when it names none."""
        return tuple(role.dataset_role for role in self.roles if role.dataset_role in HELD_OUT_DATASET_ROLES)

    def role(self, split: ArtifactSplit) -> ArtifactRolePlan:
        """Return the role of one artifact split, refusing a role the run does not have."""
        if split not in ARTIFACT_SPLITS:
            msg = f"Unknown artifact split {split!r}."
            raise ValueError(msg)
        for role in self.roles:
            if role.split == split:
                return role
        msg = f"Run {self.run_name!r} has no saved {split} artifact role."
        raise FileNotFoundError(msg)


def _role_plan(
    *,
    split: ArtifactSplit,
    dataset_role: ArtifactDatasetRole,
    dataset_name: str,
    parts: Sequence[datasets.preprocessing.splits.SplitRoleEvidence],
    assignments: Sequence[Mapping[str, Any]],
    step: EvaluationStep | None,
) -> ArtifactRolePlan:
    """Build one role plan from admitted split parts in their persisted order."""
    case_ids = [case_id for part in parts for case_id in part.case_ids]
    if len(case_ids) != len(set(case_ids)):
        msg = f"Saved {dataset_role} sources share package case IDs; artifact case payloads would collide."
        raise ValueError(msg)
    dataset_ids = tuple(part.dataset_id for part in parts)
    return ArtifactRolePlan(
        split=split,
        dataset_role=dataset_role,
        dataset_name=dataset_name,
        source_dataset_ids=dataset_ids,
        source_identities=tuple(dict(part.dataset) for part in parts),
        case_ids_by_source=tuple(part.case_ids for part in parts),
        membership_digests=tuple(part.membership_digest for part in parts),
        evaluation_assignments=tuple(dict(item) for item in assignments),
        evaluation_step=step,
    )


def generation_case_sources(role: ArtifactRolePlan, *, task: str, storage_root: Path) -> dict[str, Any]:
    """Re-admit every role member's Generation source case through its exact saved Dataset manifest selector."""
    result: dict[str, Any] = {}
    for dataset_id, selected_case_ids in zip(role.source_dataset_ids, role.case_ids_by_source, strict=True):
        manifest = datasets.packages.load_package_manifest_evidence(task, dataset_id, storage_root=storage_root)
        entries = manifest.get("source_case_identities")
        if not isinstance(entries, list):
            message = "Dataset manifest lacks current Source case identities."
            raise TypeError(message)
        by_case = {entry["package_case_id"]: entry for entry in entries}
        if len(by_case) != len(entries):
            message = "Dataset manifest repeats a package case identity."
            raise ValueError(message)
        for package_case_id in selected_case_ids:
            if package_case_id in result or package_case_id not in by_case:
                message = f"Artifact package case has no unique saved Source identity: {package_case_id!r}."
                raise ValueError(message)
            entry = by_case[package_case_id]
            source = entry["source"]
            admitted = generation.publication.catalog.resolve_raw_case_reference(
                task,
                {key: source[key] for key in SOURCE_SELECTOR_KEYS},
                storage_root=storage_root,
            )
            if admitted.source_identity != source or admitted.design_provenance != entry["design"]:
                message = f"Package Source or design evidence drifted for {package_case_id!r}."
                raise ValueError(message)
            result[package_case_id] = admitted
    return result


def artifact_plan_from_completed(completed: Mapping[str, Any], *, run_dir: Path | str, time_step_h: float | None = None) -> ArtifactPlan:
    """
    Project admitted completed-run evidence of either task into its artifact roles.

    Parameters
    ----------
    completed : Mapping[str, Any]
        Evidence returned by the evaluable- or completed-run admission (``config`` and ``split_indices``).
    run_dir : pathlib.Path | str
        Run directory the plan binds.
    time_step_h : float | None, optional
        Evaluated model step of a transient run in hours, labelled by :func:`evaluation_step`; ``None`` selects the
        run's only trained step. A steady run takes none.

    Returns
    -------
    ArtifactPlan
        ID-test role over the training Dataset and one role per non-empty OOD Evaluation role (``material_ood``,
        ``parameter_ood``) over its sources in split order, and the recorded validation role, each bound to the evaluated step.

    Raises
    ------
    TypeError, ValueError
        If the evidence is not shaped like an admitted run (config-to-split agreement belongs to that admission), a
        steady run names a step, or a transient run trained at several steps names none.

    """
    config = completed.get("config")
    raw_split = completed.get("split_indices")
    if not isinstance(config, Mapping) or not isinstance(raw_split, Mapping):
        msg = "Artifact planning requires admitted completed-run config and split evidence."
        raise TypeError(msg)
    run = config.get("run")
    if not isinstance(run, Mapping) or not isinstance(run.get("name"), str):
        msg = "Completed-run config lacks its scientific run name."
        raise TypeError(msg)
    split = datasets.preprocessing.splits.admit_split(raw_split)
    step: EvaluationStep | None = None
    if split.task == "transient_drying":
        if time_step_h is not None:
            step = evaluation_step(completed, time_step_h)
        elif len(trained := default_evaluation_steps(completed)) == 1:
            step = trained[0]
        else:
            msg = f"Run {run['name']} was trained at the steps {[item.time_step_h for item in trained]} h; name the evaluated step."
            raise ValueError(msg)
    elif time_step_h is not None:
        msg = f"Only a transient run evaluates a model step; {run['name']} is a {split.task} run."
        raise ValueError(msg)
    id_role = _role_plan(split="eval", dataset_role="id", dataset_name=split.id_test.dataset_id, parts=(split.id_test,), assignments=(), step=step)
    validation = split.validation
    validation_role = _role_plan(
        split="validation", dataset_role="validation", dataset_name=validation.dataset_id, parts=(validation,), assignments=(), step=step
    )
    ood_roles: dict[ArtifactSplit, ArtifactRolePlan] = {
        role: _role_plan(
            split=role,
            dataset_role=role,
            dataset_name=str(split.ood_name(role)),
            parts=split.ood_parts(role),
            assignments=split.evaluation_assignments[role],
            step=step,
        )
        for role in split.ood_roles
    }
    return ArtifactPlan(
        run_dir=Path(run_dir).expanduser().resolve(),
        run_name=str(run["name"]),
        task=split.task,
        id_role=id_role,
        ood_roles=ood_roles,
        evaluation_step=step,
        validation_role=validation_role,
    )
