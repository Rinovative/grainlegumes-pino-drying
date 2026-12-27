"""Define the buildable Dataset views and the tensor groups of their samples.

Responsibilities:
  - Register steady-flow and transient-drying Dataset-view identities
  - Give the ordered input and target groups of one sample with the fields of the authoritative contracts
  - Declare each view's parameter-OOD groups, both tasks alike, as static constants of the profile-active registry groups

Design principles:
  - Trainable-task registration remains owned by ``src.domain.tasks``
  - Generation supplies source-profile and membership vocabulary
  - Digests and fields stay those of the authoritative contracts; no third contract is serialized

This module does NOT:
  - Build packages, load HDF5 data, or register transient training behavior
  - Infer parameter relevance from filenames or mutable campaign membership
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, cast

from src import domain, generation

from . import dataset_contracts_transient as transient_contract

DatasetViewId = Literal["steady_flow", "transient_drying"]
IdMembership: TypeAlias = generation.contracts.IdMembership  # noqa: UP040 -- public runtime aliases must remain their concrete typing or class objects
SampleTensorGroup = tuple[str, Literal["conditioning", "target"], tuple[domain.tasks.spec.FieldSpec | transient_contract.DataField, ...]]

ID_MEMBERSHIPS: Final = cast("tuple[IdMembership, ...]", generation.contracts.id_memberships())

_PROFILE_CONTRACTS: Final = tuple(
    generation.contracts.get_profile_contract(profile_id) for profile_id in generation.contracts.available_profile_ids()
)


@dataclass(frozen=True, slots=True)
class DatasetViewSpec:
    """Describe one buildable Dataset view and its source relevance contract.

    ``parameter_ood_blocks`` are the registry ``ood_group`` names active for the profile that simulates the task; a test
    compares them with the groups Generation records in a parameter-OOD batch, so registry drift fails a test, not a run.
    """

    id: DatasetViewId
    registered_task_id: str
    source_profiles: tuple[str, ...]
    parameter_ood_blocks: tuple[str, ...]
    contract_digest: str


def _source_profiles(view_id: DatasetViewId) -> tuple[str, ...]:
    """Return profiles that advertise one learning view in canonical order."""
    return tuple(contract.id for contract in _PROFILE_CONTRACTS if view_id in contract.available_learning_views)


def _steady_contract_digest() -> str:
    """Return the registered task's learned-data contract digest."""
    return domain.tasks.registry.get_task("steady_flow").data_contract_digest


_VIEWS: Final = MappingProxyType(
    {
        "steady_flow": DatasetViewSpec(
            id="steady_flow",
            registered_task_id="steady_flow",
            source_profiles=_source_profiles("steady_flow"),
            parameter_ood_blocks=("bed", "operation"),
            contract_digest=_steady_contract_digest(),
        ),
        "transient_drying": DatasetViewSpec(
            id="transient_drying",
            registered_task_id="transient_drying",
            source_profiles=_source_profiles("transient_drying"),
            parameter_ood_blocks=("bed", "operation", "initial_moisture", "material_properties"),
            contract_digest=transient_contract.transient_contract_digest(),
        ),
    }
)


def available_views() -> tuple[DatasetViewId, ...]:
    """Return buildable Dataset-view identifiers in deterministic order."""
    return tuple(cast("DatasetViewId", name) for name in sorted(_VIEWS))


def get_view(view_id: str) -> DatasetViewSpec:
    """Resolve one exact buildable Dataset-view identifier."""
    try:
        return _VIEWS[view_id]
    except KeyError as error:
        available = ", ".join(available_views())
        message = f"Unknown dataset view {view_id!r}. Available views: {available}."
        raise ValueError(message) from error


def sample_tensor_groups(view_id: str) -> tuple[SampleTensorGroup, ...]:
    """Return the ``(name, purpose, fields)`` groups of the tensors one sample of a view holds, inputs before targets."""
    view = get_view(view_id)
    if view.id == "steady_flow":
        task = domain.tasks.registry.get_task(view.registered_task_id)
        outputs = {field.name: field for field in task.outputs}
        targets: tuple[SampleTensorGroup, ...] = tuple(
            (group.id, "target", tuple(outputs[name] for name in group.fields)) for group in task.output_groups
        )
        return (("inputs", "conditioning", tuple(task.inputs)), *targets)
    contract = transient_contract.TRANSIENT_STEP_CONTRACT
    return (
        ("state", "conditioning", contract.dynamic_state),
        ("static", "conditioning", contract.static_spatial_conditioning),
        ("boundary", "conditioning", contract.step_boundary_conditioning),
        ("scalars", "conditioning", contract.scalar_conditioning),
        ("next_state", "target", contract.dynamic_state),
    )


def validate_view_for_profile(view_id: str, profile_id: str) -> DatasetViewSpec:
    """Resolve a view and require the selected simulation profile to provide it."""
    view = get_view(view_id)
    if profile_id not in view.source_profiles:
        message = f"Dataset view {view.id!r} is unavailable from simulation profile {profile_id!r}."
        raise ValueError(message)
    return view
