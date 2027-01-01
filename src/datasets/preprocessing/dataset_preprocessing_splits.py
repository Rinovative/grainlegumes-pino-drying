"""Own the one persisted Experiment split schema of both tasks and its admission.

Responsibilities:
  - Build the split of a run from manifest-bound Dataset identities and the Dataset-owned fixed partition
  - Admit a persisted split with one function for both tasks, read a run's saved split and expose immutable role evidence
  - Name each OOD Evaluation role (material OOD, parameter OOD) from its ordered parts for every artifact producer and reader
  - Replay a saved split only when it equals the split rebuilt from the current Datasets
  - Refuse a reopened source Dataset whose identity or fixed partition contradicts its saved split part
  - Construct identity-preserving ordered combinations of evaluation Datasets

Design principles:
  - Train, validation, confirmation and ID-test follow the Dataset-owned fixed case partition in its recorded order
  - Train is the whole Train role or, with ``train_subset`` N, the first N Train cases per ID material in that order
  - Validation and confirmation are the choosing and confirming halves of the partition's validation cases; confirmation
    is held out like the test roles
  - Every OOD Evaluation source keeps its own Dataset identity, case membership and assignment; ``material_ood`` holds
    the material-OOD cases of the training Dataset and of every configured material-OOD Dataset, ``parameter_ood`` only
    the training Dataset's parameter-OOD cases; an empty role has no parts
  - The shared core binds manifest identity and case membership; one task extension holds only the transient item expansion
  - A split is step-independent: its sampling durations are hours, and the run binds its own model steps
  - Admission checks the schema, the task and channel contract, disjoint roles against the partition, membership digests and the
    OOD rules; a resume compares the whole saved split with the rebuilt one, and a finished run binds the file's digest

This module does NOT:
  - Fit preprocessing or construct DataLoaders
  - Write split payloads or resolve experiment configuration
  - Choose Dataset roles; Dataset manifests own the fixed partition and the declared OOD cases

Notes:
  Persisted payload (``split_indices.pt``):
    ``schema_kind``, ``task``, ``task_contract_digest``, ``train_subset``, ``case_partition``,
    ``case_partition_digest``, ``dataset_identity`` (``train`` and the ordered ``material_ood`` and ``parameter_ood``
    lists), ``roles`` (``train``, ``validation``, ``confirmation``, ``id_test``, ``material_ood.parts`` and
    ``parameter_ood.parts``, each with ordered ``case_ids`` and a ``membership_digest``), ``evaluation_assignments`` (per OOD role, one per part) and
    ``extension`` (``None`` for steady flow; the transient tensorizer selection, Train and evaluation sampling and
    spatial view).
  A Dataset identity is the manifest binding (``dataset_id``, ``dataset_digest``, ``channel_contract_digest``,
  ordered ``case_ids``) plus the identity its payload format states (steady ``fingerprint`` and ``spatial_shape``;
  transient case-index ``index_digest`` and ``configured_regular_horizon``).

"""

from __future__ import annotations

import copy
import hashlib
import json
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import torch
from torch import Tensor
from torch.utils.data import Dataset

from src import common, domain
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_partition as partition_contract
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.datasets.contracts import dataset_contracts_views as views

if TYPE_CHECKING:
    from collections.abc import Sized
    from pathlib import Path


SPLIT_SCHEMA_KIND: Final = "experiment_case_split"
SplitRole = Literal["train", "validation", "confirmation", "id_test", "material_ood", "parameter_ood"]
OodRole = Literal["material_ood", "parameter_ood"]
ID_SPLIT_ROLES: tuple[SplitRole, ...] = ("train", "validation", "confirmation", "id_test")
# The fixed-partition roles behind them: the partition's validation cases hold both halves.
_PARTITION_ID_ROLES: Final = ("train", "validation", "id_test")
OOD_SPLIT_ROLES: tuple[OodRole, ...] = ("material_ood", "parameter_ood")
_SPLIT_KEYS: Final = frozenset(
    {
        "schema_kind",
        "task",
        "task_contract_digest",
        "train_subset",
        "case_partition",
        "case_partition_digest",
        "dataset_identity",
        "roles",
        "evaluation_assignments",
        "extension",
    }
)


@dataclass(frozen=True, slots=True)
class SplitRoleEvidence:
    """Immutable Dataset identity and ordered case membership of one split role or Evaluation source."""

    name: SplitRole
    dataset: Mapping[str, Any]
    case_ids: tuple[str, ...]
    membership_digest: str

    @property
    def dataset_id(self) -> str:
        """Return the logical Dataset ID of this role's source."""
        return str(self.dataset["dataset_id"])

    @property
    def count(self) -> int:
        """Return the number of member cases."""
        return len(self.case_ids)

    @property
    def full_count(self) -> int:
        """Return the number of cases in the complete source Dataset."""
        return len(self.dataset["case_ids"])

    @property
    def index_values(self) -> tuple[int, ...]:
        """Return member positions in the source Dataset's ordered cases."""
        position_by_id = {case_id: index for index, case_id in enumerate(self.dataset["case_ids"])}
        return tuple(position_by_id[case_id] for case_id in self.case_ids)

    @property
    def indices(self) -> Tensor:
        """Return an isolated CPU ``long`` tensor of member positions in persisted order."""
        return torch.tensor(self.index_values, dtype=torch.long)


@dataclass(frozen=True, slots=True)
class SplitContract:
    """Immutable admitted split with role-oriented evidence access for both tasks."""

    task: str
    task_contract_digest: str
    train_subset: int | None
    case_partition: Mapping[str, Any]
    case_partition_digest: str
    train: SplitRoleEvidence
    validation: SplitRoleEvidence
    confirmation: SplitRoleEvidence
    id_test: SplitRoleEvidence
    material_ood: tuple[SplitRoleEvidence, ...]
    parameter_ood: tuple[SplitRoleEvidence, ...]
    evaluation_assignments: Mapping[OodRole, tuple[Mapping[str, Any], ...]]
    extension: Mapping[str, Any] | None

    @property
    def roles(self) -> tuple[SplitRole, ...]:
        """Return the fixed-partition roles in canonical order."""
        return ID_SPLIT_ROLES

    def role(self, name: SplitRole) -> SplitRoleEvidence:
        """Return immutable evidence for one fixed-partition role."""
        if name not in ID_SPLIT_ROLES:
            msg = f"Split role {name!r} is not a fixed-partition role; OOD Evaluation sources are listed separately."
            raise ValueError(msg)
        return cast("SplitRoleEvidence", getattr(self, name))

    def ood_parts(self, name: OodRole) -> tuple[SplitRoleEvidence, ...]:
        """Return the ordered sources of one OOD Evaluation role; an empty role has none."""
        if name not in OOD_SPLIT_ROLES:
            msg = f"Split role {name!r} is not an OOD Evaluation role."
            raise ValueError(msg)
        return cast("tuple[SplitRoleEvidence, ...]", getattr(self, name))

    @property
    def ood_roles(self) -> tuple[OodRole, ...]:
        """Return the non-empty OOD Evaluation roles in canonical order; only these are evaluated."""
        return tuple(role for role in OOD_SPLIT_ROLES if self.ood_parts(role))

    def ood_name(self, name: OodRole) -> str | None:
        """Return the artifact Dataset name of one OOD Evaluation role from its parts in split order, if any."""
        parts = self.ood_parts(name)
        return identity.combined_dataset_id(tuple(part.dataset_id for part in parts)) if parts else None

    def membership_digests(self) -> dict[str, Any]:
        """Return every role's ordered-membership digest, OOD sources in order."""
        return {
            **{role: self.role(role).membership_digest for role in ID_SPLIT_ROLES},
            **{role: [part.membership_digest for part in self.ood_parts(role)] for role in OOD_SPLIT_ROLES},
        }

    def as_payload(self) -> dict[str, Any]:
        """Reproduce the caller-owned ``split_indices.pt`` payload."""

        def membership(evidence: SplitRoleEvidence) -> dict[str, Any]:
            return {"case_ids": list(evidence.case_ids), "membership_digest": evidence.membership_digest}

        return copy.deepcopy(
            {
                "schema_kind": SPLIT_SCHEMA_KIND,
                "task": self.task,
                "task_contract_digest": self.task_contract_digest,
                "train_subset": self.train_subset,
                "case_partition": dict(self.case_partition),
                "case_partition_digest": self.case_partition_digest,
                "dataset_identity": {
                    "train": dict(self.train.dataset),
                    **{role: [dict(part.dataset) for part in self.ood_parts(role)] for role in OOD_SPLIT_ROLES},
                },
                "roles": {
                    **{role: membership(self.role(role)) for role in ID_SPLIT_ROLES},
                    **{role: {"parts": [membership(part) for part in self.ood_parts(role)]} for role in OOD_SPLIT_ROLES},
                },
                "evaluation_assignments": {role: [dict(item) for item in self.evaluation_assignments[role]] for role in OOD_SPLIT_ROLES},
                "extension": None if self.extension is None else dict(self.extension),
            }
        )


def role_positions(source: identity.DatasetIdentity, case_ids: Sequence[str], *, label: str) -> tuple[int, ...]:
    """Map ordered Dataset case IDs to positions in one verified identity."""
    position_by_id = {sample_id: index for index, sample_id in enumerate(source.sample_ids)}
    try:
        return tuple(position_by_id[case_id] for case_id in case_ids)
    except KeyError as error:
        msg = f"Split role {label!r} references case {error.args[0]!r}, which {source.dataset_id!r} does not contain."
        raise ValueError(msg) from error


class _CombinedIdentityDataset(Dataset[Mapping[str, Any]]):
    """Concatenate independent evaluation packages under one derived loader identity."""

    def __init__(self, sources: list[Dataset[Mapping[str, Any]]]) -> None:
        """Validate compatible component identities and bind ordered membership."""
        if not sources:
            msg = "Combined OOD dataset requires at least one component."
            raise ValueError(msg)
        identities = [getattr(source, "identity", None) for source in sources]
        if not all(isinstance(item, identity.DatasetIdentity) for item in identities):
            msg = "Every combined OOD component must expose a verified DatasetIdentity."
            raise TypeError(msg)
        typed = cast("list[identity.DatasetIdentity]", identities)
        first = typed[0]
        if any(
            item.task != first.task or item.data_contract_digest != first.data_contract_digest or item.spatial_shape != first.spatial_shape
            for item in typed[1:]
        ):
            msg = "Combined OOD packages must share task, learned-data contract, and spatial shape."
            raise ValueError(msg)
        input_fields = [getattr(source, "input_fields", None) for source in sources]
        output_fields = [getattr(source, "output_fields", None) for source in sources]
        if any(value != input_fields[0] for value in input_fields[1:]) or any(value != output_fields[0] for value in output_fields[1:]):
            msg = "Combined OOD packages must share input and output field order."
            raise ValueError(msg)
        self.input_fields = input_fields[0]
        self.output_fields = output_fields[0]
        self.sources = tuple(sources)
        self.offsets: list[tuple[int, int]] = []
        sample_ids: list[str] = []
        metadata: list[dict[str, Any]] = []
        total = 0
        for source, item in zip(sources, typed, strict=True):
            start = total
            total += len(cast("Sized", source))
            self.offsets.append((start, total))
            sample_ids.extend(f"{item.dataset_id}::{sample_id}" for sample_id in item.sample_ids)
            if item.source_metadata is not None:
                metadata.extend(item.source_metadata)
        payload = json.dumps(
            {
                "components": [
                    {
                        "dataset_id": item.dataset_id,
                        "fingerprint": item.fingerprint,
                        "sample_ids": item.sample_ids,
                    }
                    for item in typed
                ]
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        self.identity = identity.DatasetIdentity(
            dataset_id=identity.combined_dataset_id(tuple(item.dataset_id for item in typed)),
            task=first.task,
            data_contract_digest=first.data_contract_digest,
            fingerprint=hashlib.sha256(payload).hexdigest(),
            sample_ids=tuple(sample_ids),
            sample_count=len(sample_ids),
            spatial_shape=first.spatial_shape,
            source_metadata=tuple(metadata) if len(metadata) == len(sample_ids) else None,
            source_provenance={"component_dataset_ids": [item.dataset_id for item in typed]},
        )

    def __len__(self) -> int:
        """Return combined OOD sample count."""
        return self.identity.sample_count

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        """Return one component sample in configured package order."""
        if index < 0:
            index += len(self)
        for source, (start, stop) in zip(self.sources, self.offsets, strict=True):
            if start <= index < stop:
                return source[index - start]
        raise IndexError(index)


def combine_identity_datasets(sources: Sequence[Dataset[Mapping[str, Any]]]) -> Dataset[Mapping[str, Any]]:
    """Return one verified dataset or an identity-bound ordered combination."""
    normalized = list(sources)
    if not normalized:
        msg = "At least one dataset package is required."
        raise ValueError(msg)
    if not all(isinstance(getattr(source, "identity", None), identity.DatasetIdentity) for source in normalized):
        msg = "Every dataset package must expose a verified DatasetIdentity."
        raise TypeError(msg)
    return normalized[0] if len(normalized) == 1 else _CombinedIdentityDataset(normalized)


def split_dataset_identity(binding: identity.ManifestBinding, payload_identity: Mapping[str, Any]) -> dict[str, Any]:
    """Return the persisted split identity of one runtime: its manifest binding plus its payload-format identity."""
    return copy.deepcopy({**binding.split_identity(), **dict(payload_identity)})


def require_source_identity(
    runtime: Any,
    expected: Mapping[str, Any],
    *,
    role: SplitRole,
    case_ids: Sequence[str],
    train_subset: int | None = None,
) -> None:
    """
    Refuse a reopened source Dataset whose identity or fixed partition differs from its saved split part.

    Parameters
    ----------
    runtime
        The reopened full-package runtime, carrying its ``manifest_binding`` and ``payload_identity``.
    expected
        The saved split part's Dataset identity.
    role
        The saved split role of the part; its partition entry is the role itself, except the material-OOD (``ood``)
        cases for a material-OOD part, the run's Train subset for a Train part and one half of the validation cases
        for a validation or confirmation part.
    case_ids
        The saved ordered case membership of the part.
    train_subset
        The saved split's ``train_subset``, read only for a Train part: the part must equal the first ``train_subset``
        Train cases per ID material in stored order, or the whole Train role for ``None``.

    Raises
    ------
    RuntimeError
        If the runtime's Dataset ID, manifest digest, channel contract, ordered case IDs or payload identity
        (steady fingerprint and spatial shape; transient index digest and horizon) differ from ``expected``, or the
        current manifest's fixed partition does not hold exactly ``case_ids`` for the part's role.

    """
    binding = getattr(runtime, "manifest_binding", None)
    if binding is None or split_dataset_identity(binding, runtime.payload_identity) != dict(expected):
        msg = f"Current package {expected.get('dataset_id')!r} contradicts its saved split Dataset identity."
        raise RuntimeError(msg)
    partition = binding.case_partition
    if not isinstance(partition, Mapping):
        consistent = False
    elif role in OOD_SPLIT_ROLES:
        consistent = partition_contract.evaluation_cases(partition, role) == tuple(case_ids)
    elif role == "train":
        try:
            selected = partition_contract.train_subset_cases(partition, material_by_case=binding.materials, train_subset=train_subset)
        except ValueError:
            selected = None
        consistent = selected == tuple(case_ids)
    elif role in ("validation", "confirmation"):
        halves = partition_contract.validation_halves(partition, material_by_case=binding.materials)
        consistent = halves[role == "confirmation"] == tuple(case_ids)
    else:
        consistent = partition.get(role) == list(case_ids)
    if not consistent:
        msg = f"Saved {role} membership of {binding.dataset_id!r} contradicts the Dataset's fixed partition."
        raise RuntimeError(msg)


def reject_role_leakage(
    train: identity.ManifestBinding,
    case_partition: Mapping[str, Any],
    ood_parts: Mapping[OodRole, Sequence[tuple[identity.ManifestBinding, Sequence[str]]]],
) -> None:
    """
    Refuse role leakage for both tasks: shared physical cases, misplaced parameter-OOD cases and reused Train materials.

    Raises
    ------
    ValueError
        If two roles or parts contain the same case input or simulation, a Train, validation or ID-test case comes
        from a parameter-OOD design, or a case of a ``material_ood`` part has a material family of the Train cases
        (the family-holdout rule does not apply to ``parameter_ood``, which holds ID materials by design).

    """
    roles: list[tuple[str, identity.ManifestBinding, Sequence[str]]] = [(role, train, case_partition[role]) for role in _PARTITION_ID_ROLES]
    misplaced = [case_id for _role, _binding, case_ids in roles for case_id in case_ids if train.design_kinds[case_id] == "parameter_ood"]
    if misplaced:
        msg = f"Experiment Train, validation or ID-test holds parameter-OOD cases {misplaced[:3]}."
        raise ValueError(msg)
    roles += [
        (f"{role}[{index}]", binding, case_ids) for role in OOD_SPLIT_ROLES for index, (binding, case_ids) in enumerate(ood_parts.get(role, ()))
    ]
    seen: set[str] = set()
    for label, binding, case_ids in roles:
        tokens = {token for case_id in case_ids for token in binding.physical_sources[case_id]}
        if seen & tokens:
            msg = f"Experiment {label} reuses a physical source case from another role."
            raise ValueError(msg)
        seen |= tokens
    train_materials = {train.materials[case_id] for case_id in case_partition["train"]}
    for binding, case_ids in ood_parts.get("material_ood", ()):
        if train_materials & {binding.materials[case_id] for case_id in case_ids}:
            msg = "Declared material-OOD evaluation reuses a training material family."
            raise ValueError(msg)


def resolved_event(split: SplitContract, *, items: int, grid: Sequence[int]) -> dict[str, Any]:
    """Return the ``dataset_resolved`` startup fields both tasks report for a resolved split."""
    return {
        "dataset_id": split.train.dataset_id,
        "cases": split.train.count,
        "items": items,
        "grid": "x".join(map(str, grid)),
        **{f"{role}_sources": len(split.ood_parts(role)) for role in OOD_SPLIT_ROLES},
    }


def membership_digest(role: str, dataset: Mapping[str, Any], case_ids: Sequence[str]) -> str:
    """Bind one ordered case membership to its role and source manifest digest."""
    return common.serialization.canonical_json_sha256({"role": role, "dataset_digest": dataset["dataset_digest"], "case_ids": list(case_ids)})


def build_split(
    *,
    task: str,
    train_dataset: Mapping[str, Any],
    case_partition: Mapping[str, Any],
    train_subset: int | None,
    material_by_case: Mapping[str, str],
    ood_parts: Mapping[OodRole, Sequence[tuple[Mapping[str, Any], Sequence[str], Mapping[str, Any]]]],
    extension: Mapping[str, Any] | None,
) -> SplitContract:
    """
    Build and admit the split of one run from manifest-bound Dataset identities.

    Parameters
    ----------
    task : str
        Registered task ID.
    train_dataset : Mapping[str, Any]
        Split identity of the training Dataset (:func:`split_dataset_identity`).
    case_partition : Mapping[str, Any]
        The training Dataset's validated fixed case partition.
    train_subset : int | None
        The run's ``data.train_subset``: ``None`` trains on the whole Train role, N on the first N Train cases per ID material.
    material_by_case : Mapping[str, str]
        Material family of every training Dataset case.
    ood_parts : Mapping[OodRole, Sequence[tuple[Mapping[str, Any], Sequence[str], Mapping[str, Any]]]]
        Per OOD Evaluation role, ordered ``(split identity, declared case IDs, evaluation assignment)`` per source; a
        missing role has no parts.
    extension : Mapping[str, Any] | None
        Task extension: ``None`` for steady flow, the transient item expansion otherwise.

    Returns
    -------
    SplitContract
        The admitted split.

    """
    registered = domain.tasks.registry.get_task(task)

    def membership(role: str, dataset: Mapping[str, Any], case_ids: Sequence[str]) -> dict[str, Any]:
        return {"case_ids": list(case_ids), "membership_digest": membership_digest(role, dataset, case_ids)}

    choosing, confirming = partition_contract.validation_halves(case_partition, material_by_case=material_by_case)
    members = {
        "train": partition_contract.train_subset_cases(case_partition, material_by_case=material_by_case, train_subset=train_subset),
        "validation": choosing,
        "confirmation": confirming,
        "id_test": case_partition["id_test"],
    }
    ood_identities: dict[str, Any] = {role: [dict(dataset) for dataset, _, _ in ood_parts.get(role, ())] for role in OOD_SPLIT_ROLES}
    id_memberships: dict[str, Any] = {role: membership(role, train_dataset, members[role]) for role in ID_SPLIT_ROLES}
    ood_memberships: dict[str, Any] = {
        role: {"parts": [membership(role, dataset, case_ids) for dataset, case_ids, _ in ood_parts.get(role, ())]} for role in OOD_SPLIT_ROLES
    }
    payload = {
        "schema_kind": SPLIT_SCHEMA_KIND,
        "task": task,
        "task_contract_digest": registered.contract_digest,
        "train_subset": train_subset,
        "case_partition": copy.deepcopy(dict(case_partition)),
        "case_partition_digest": partition_contract.partition_digest(case_partition),
        "dataset_identity": {"train": dict(train_dataset), **ood_identities},
        "roles": {**id_memberships, **ood_memberships},
        "evaluation_assignments": {role: [dict(assignment) for _, _, assignment in ood_parts.get(role, ())] for role in OOD_SPLIT_ROLES},
        "extension": None if extension is None else dict(extension),
    }
    return admit_split(payload)


def read_saved_split(run_dir: Path | str) -> SplitContract:
    """
    Load and admit the split persisted in one run directory.

    Raises
    ------
    FileNotFoundError
        If the run has no saved split.
    ValueError, TypeError
        If the file is unreadable or its payload is not an admissible split.

    """
    path = common.paths.resolve_split_indices_path(run_dir)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (RuntimeError, EOFError, pickle.UnpicklingError) as error:
        msg = f"Saved split is unreadable: {path}."
        raise ValueError(msg) from error
    return admit_split(payload)


def resolve_split(rebuilt: SplitContract, saved: Mapping[str, Any] | None) -> SplitContract:
    """Return the rebuilt split after refusing a saved split that does not equal it exactly."""
    if saved is not None and admit_split(saved) != rebuilt:
        msg = "Saved split does not match the current Dataset manifests, partition, evaluation membership or item expansion."
        raise ValueError(msg)
    return rebuilt


def _admit_part(value: Mapping[str, Any], *, role: SplitRole, dataset: Mapping[str, Any], task: str, label: str) -> SplitRoleEvidence:
    """Bind one ordered case membership to its source identity and the task's channel contract."""
    if dataset["channel_contract_digest"] != views.get_view(task).contract_digest:
        msg = f"Split {label} Dataset channel contract disagrees with the task's Dataset view; {transient_contract.REPUBLISH_GUIDANCE}"
        raise ValueError(msg)
    if value["membership_digest"] != membership_digest(role, dataset, value["case_ids"]):
        msg = f"Split {label} membership digest mismatch."
        raise ValueError(msg)
    return SplitRoleEvidence(name=role, dataset=dataset, case_ids=tuple(value["case_ids"]), membership_digest=value["membership_digest"])


def _admit_ood_role(
    value: Mapping[str, Any], *, role: OodRole, train_dataset: Mapping[str, Any], partition: Mapping[str, Any]
) -> tuple[SplitRoleEvidence, ...]:
    """Admit the ordered sources of one OOD Evaluation role."""
    parts = tuple(
        _admit_part(part, role=role, dataset=dataset, task=value["task"], label=f"{role}[{index}]")
        for index, (dataset, part) in enumerate(zip(value["dataset_identity"][role], value["roles"][role]["parts"], strict=True))
    )
    if len({part.dataset_id for part in parts}) != len(parts):
        msg = f"split_indices.pt {role} parts must come from distinct Datasets."
        raise ValueError(msg)
    train_id = train_dataset["dataset_id"]
    declared = partition_contract.evaluation_cases(partition, role)
    for part in parts:
        if part.dataset_id == train_id and (dict(part.dataset) != dict(train_dataset) or part.case_ids != declared):
            msg = f"split_indices.pt {role} part of the training Dataset must hold exactly its declared {role} cases."
            raise ValueError(msg)
    # Only the training Dataset contributes parameter-OOD cases, and it does whenever its partition declares them.
    if role == "parameter_ood" and [part.dataset_id for part in parts] != ([train_id] if declared else []):
        msg = "split_indices.pt parameter_ood must be exactly the training Dataset's declared parameter-OOD cases."
        raise ValueError(msg)
    return parts


def admit_split(value: Mapping[str, Any]) -> SplitContract:
    """
    Admit one persisted split of either task.

    Parameters
    ----------
    value : Mapping[str, Any]
        Current ``split_indices.pt`` payload.

    Returns
    -------
    SplitContract
        Immutable task, Dataset identity, partition, membership and extension evidence.

    Raises
    ------
    ValueError
        If the schema, the task or channel contract, the partition or a membership disagrees with the current contract.

    """
    if set(value) != _SPLIT_KEYS or value["schema_kind"] != SPLIT_SCHEMA_KIND or set(value["roles"]) != {*ID_SPLIT_ROLES, *OOD_SPLIT_ROLES}:
        msg = f"split_indices.pt does not match the current {SPLIT_SCHEMA_KIND!r} schema."
        raise ValueError(msg)
    value = copy.deepcopy(dict(value))
    task, train_subset, partition = value["task"], value["train_subset"], value["case_partition"]
    if value["task_contract_digest"] != domain.tasks.registry.get_task(task).contract_digest:
        msg = f"split_indices.pt task_contract_digest does not match the current registered task {task!r}."
        raise ValueError(msg)
    if value["case_partition_digest"] != partition_contract.partition_digest(partition):
        msg = "split_indices.pt case partition digest mismatch."
        raise ValueError(msg)
    train_dataset = value["dataset_identity"]["train"]
    evidence = {role: _admit_part(value["roles"][role], role=role, dataset=train_dataset, task=task, label=role) for role in ID_SPLIT_ROLES}
    partition_contract.require_disjoint_roles(partition)
    saved_train = set(evidence["train"].case_ids)
    choosing = set(evidence["validation"].case_ids)
    # Without per-case materials only order and containment of a Train subset and of the validation halves (together the whole
    # validation role, each case once) are checkable here; the training rebuild and every reopen (require_source_identity) bind
    # them exactly against the Dataset's materials.
    expected = {
        "train": [case_id for case_id in partition["train"] if train_subset is None or case_id in saved_train],
        "validation": [case_id for case_id in partition["validation"] if case_id in choosing],
        "confirmation": [case_id for case_id in partition["validation"] if case_id not in choosing],
        "id_test": list(partition["id_test"]),
    }
    for role in ID_SPLIT_ROLES:
        if list(evidence[role].case_ids) != expected[role]:
            msg = f"split_indices.pt {role} membership disagrees with the Dataset case partition."
            raise ValueError(msg)
    return SplitContract(
        task=task,
        task_contract_digest=value["task_contract_digest"],
        train_subset=train_subset,
        case_partition=partition,
        case_partition_digest=value["case_partition_digest"],
        train=evidence["train"],
        validation=evidence["validation"],
        confirmation=evidence["confirmation"],
        id_test=evidence["id_test"],
        material_ood=_admit_ood_role(value, role="material_ood", train_dataset=train_dataset, partition=partition),
        parameter_ood=_admit_ood_role(value, role="parameter_ood", train_dataset=train_dataset, partition=partition),
        evaluation_assignments={role: tuple(value["evaluation_assignments"][role]) for role in OOD_SPLIT_ROLES},
        extension=value["extension"],
    )
