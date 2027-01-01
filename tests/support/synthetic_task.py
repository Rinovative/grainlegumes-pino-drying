"""Build synthetic task declarations and exact test-owned selection provenance.

Responsibilities:
  - Construct an unregistered three-input/two-output TaskSpec and steady-source provenance
  - Describe an artificial steady Dataset the way metadata admission summarizes it
  - Build an admitted split payload of either task over synthetic Dataset identities
  - Serve indexable items to a loader that a unit sampler drives

Design principles:
  - Neutral fields expose hardcoded task assumptions; provenance uses deterministic case-bound
    digests

This module does NOT:
  - Register a production task, train it, or publish scientific packages
"""

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from src import common, domain
from src.datasets.contracts import dataset_contracts_identity as dataset_identity
from src.datasets.contracts import dataset_contracts_partition as partition_contract
from src.datasets.contracts import dataset_contracts_views as views
from src.datasets.packages import dataset_packages_reproduction as reproduction


class UnitItems(Dataset[Any]):
    """Serve the ``(index, grid)`` pairs of a unit sampler from indexable items, the same ones on every grid."""

    def __init__(self, items: Any) -> None:
        """Keep the items."""
        self.items = items

    def __getitem__(self, pair: tuple[int, int]) -> Any:
        """Return the item a pair names."""
        return self.items[pair[0]]


def build_synthetic_selection_provenance(
    *,
    dataset_name: str,
    sample_ids: Sequence[str],
    material_family: str = "lentil",
    material_role: str | None = None,
) -> dict[str, Any]:
    """
    Return current Dataset provenance for bounded synthetic cases.

    ``material_role`` ``"id"`` assigns a fixed Train/validation/ID-test partition
    (two, one and one cases for four cases), ``"ood"`` holds every case out, and
    ``None`` leaves the selection role-neutral.
    """
    task = domain.tasks.registry.get_task("steady_flow")
    view = views.get_view("steady_flow")

    def digest(label: str) -> str:
        return hashlib.sha256(f"{dataset_name}:{label}".encode()).hexdigest()

    kinds = _synthetic_design_kinds(len(sample_ids), material_role=material_role)
    cases = []
    for position, case_id in enumerate(sample_ids):
        cases.append(
            {
                "package_case_id": case_id,
                "source": {
                    "task": "steady_flow",
                    "campaign_name": f"{dataset_name}_synthetic_source",
                    "source_name": f"{dataset_name}_synthetic_source",
                    "campaign_digest": digest("campaign"),
                    "source_plan_sha256": digest("plan"),
                    "material_family": material_family,
                    "domain_profile": "reference_range",
                    "source_batch_id": "synthetic_batch",
                    "case_id": case_id,
                    "case_input_id": digest(f"{case_id}:input"),
                    "simulation_case_id": digest(f"{case_id}:simulation"),
                    "case_hdf5_relative": f"{case_id}/case.h5",
                    "case_hdf5_sha256": digest(f"{case_id}:hdf5"),
                    "reservation_sha256": digest(f"{case_id}:reservation"),
                    "decision_sha256": digest(f"{case_id}:decision"),
                    "selected_pool_sha256": None,
                },
                "design": {
                    "design_recipe": "scrambled_sobol_single_sequence",
                    "design_kind": kinds[position],
                    "original_design_size": len(sample_ids),
                    "candidate_position": position,
                    "origin": "primary",
                    "root_seed": 7,
                    "candidate_seed": position + 1,
                    "derived_seeds": {},
                    "design_evidence": {},
                },
            }
        )
    return {
        "schema_kind": "dataset_selection_manifest",
        "dataset_name": dataset_name,
        "dataset_view": "steady_flow",
        "registered_task_id": task.id,
        "source_task": "steady_flow",
        "materials": [material_family],
        "channel_contract": {
            "input": [field.as_dict() for field in task.inputs],
            "target": [field.as_dict() for field in task.outputs],
            "tensor_layout": list(task.tensor_layout),
        },
        "channel_contract_digest": view.contract_digest,
        "selection": {"kind": "exact"},
        "case_partition": _synthetic_partition(sample_ids, material_family=material_family, material_role=material_role),
        "plan_invocation": None,
        # Every synthetic Dataset lies on the same 8 x 8 coordinate grid.
        "grid": {"shape": [8, 8], "axes_sha256": hashlib.sha256(b"synthetic 8 x 8 grid").hexdigest()},
        "source_case_identities": cases,
        "source_outcomes": [
            {
                "source_name": f"{dataset_name}_synthetic_source",
                "campaign_digest": digest("campaign"),
                "replacement_policy": [],
                "materials": {
                    material_family: {
                        "original_candidates": len(sample_ids),
                        "original_failed": 0,
                        "replacement_candidates": 0,
                        "replacement_failed": 0,
                        "successful": len(sample_ids),
                        "pending": 0,
                    }
                },
                "candidates": [
                    {
                        "case_id": case_id,
                        "material_family": material_family,
                        "sampling_regime": kinds[position],
                        "origin": "primary",
                        "candidate_position": position,
                        "target_slot": position,
                        "parent_failed_case_id": None,
                        "outcome": "successful",
                        "selected": True,
                        "failure_stage": None,
                        "failure_class": None,
                        "reason_code": None,
                    }
                    for position, case_id in enumerate(sample_ids)
                ],
            }
        ],
        "builder_identity": {
            **dataset_identity.dataset_conversion_contract_identity("steady_flow"),
            "implementation_sha256": reproduction.conversion_implementation_sha256("steady_flow"),
        },
        "producer_evidence": {
            "source_snapshot": {
                "relative_path": (f"source_snapshots/{'a' * 40}-{'b' * 64}/snapshot.json"),
                "sha256": digest("snapshot"),
                "git_commit": "a" * 40,
                "source_fingerprint_sha256": "b" * 64,
            },
            "environment": {
                "python": "test-fixture",
                "platform": "test-fixture",
                "packages": {},
            },
        },
    }


def _synthetic_design_kinds(count: int, *, material_role: str | None) -> list[str]:
    """Return the design kind of each synthetic case: an ID material's first half Train, one validation, the rest test."""
    if material_role != "id":
        return ["test"] * count
    half = max(1, count // 2)
    return ["train"] * half + ["validation"] * min(1, count - half) + ["test"] * max(0, count - half - 1)


def _synthetic_partition(
    sample_ids: Sequence[str],
    *,
    material_family: str,
    material_role: str | None,
) -> dict[str, Any] | None:
    """Build one fixed synthetic Dataset partition through the production contract."""
    if material_role is None:
        return None
    case_ids = list(sample_ids)
    return partition_contract.build_fixed_partition(
        case_ids,
        material_by_case=dict.fromkeys(case_ids, material_family),
        design_kind_by_case=dict(zip(case_ids, _synthetic_design_kinds(len(case_ids), material_role=material_role), strict=True)),
        material_roles={material_family: material_role},
    )


def build_synthetic_task() -> domain.tasks.spec.TaskSpec:
    """
    Return a coherent task with distinct fields, per-field metrics, and no physics.

    Returns
    -------
    domain.tasks.spec.TaskSpec
        Unregistered two-output contract used to prove consumers derive channel
        counts, names, units, and metric definitions from TaskSpec.

    Notes
    -----
    The fixture intentionally simplifies production assumptions: fields use
    arbitrary units, preprocessing uses generic standardization, dataset IDs are
    non-executable labels, and physics kind/equations/boundary are ``none``.

    """
    spec = domain.tasks.spec
    return spec.TaskSpec(
        id="synthetic_field_task",
        inputs=(
            spec.FieldSpec("feature_a", "state", "unit_in_a", "identity"),
            spec.FieldSpec("feature_b", "state", "unit_in_b", "identity"),
            spec.FieldSpec("feature_c", "state", "unit_in_c", "identity"),
        ),
        outputs=(
            spec.FieldSpec("response_a", "state", "unit_out_a", "identity"),
            spec.FieldSpec("response_b", "state", "unit_out_b", "identity"),
        ),
        output_groups=(
            spec.OutputGroupSpec("quantity_a", ("response_a",)),
            spec.OutputGroupSpec("quantity_b", ("response_b",)),
        ),
        tensor_layout=("batch", "channel", "y", "x"),
        operator_axes=(2, 3),
        normalization_axes=(0, 2, 3),
        preprocessing=spec.PreprocessingSpec(normalization=spec.TRAIN_SCALING_KIND, fit_split="train"),
        reference_floors=(spec.ReferenceFloorSpec("response_a", 1.0e-6), spec.ReferenceFloorSpec("response_b", 1.0e-6)),
        default_metrics=(
            spec.MetricSpec(
                id="normalized_group_macro_rmse",
                kind="group_macro_rmse",
                space="physical",
                fields=("response_a", "response_b"),
                reduction="material_case_mean",
                direction="minimize",
            ),
            *spec.field_metric_specs(("response_a", "response_b")),
        ),
        physics=spec.PhysicsSpec(
            kind="none",
            equation_set="none",
            continuity="none",
            boundary="none",
        ),
    )


def save_steady_package(dataset_root: Path, payload: dict[str, Any]) -> Path:
    """Publish one bounded synthetic steady payload with its current Dataset manifest."""
    dataset_id = str(payload["dataset_id"])
    task = domain.tasks.registry.get_task(str(payload["task"]))
    metadata_dir = common.paths.resolve_dataset_dir("steady_flow", dataset_id, dataset_root=dataset_root)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    destination = common.paths.resolve_dataset_path("steady_flow", dataset_id, dataset_root=dataset_root)
    common.serialization.atomic_torch_save(payload, destination)
    identity = dataset_identity.validate_training_dataset_payload(payload, task=task)
    provenance = payload["source_provenance"]
    resolved_id, resolved_digest = dataset_identity.package_identity_from_provenance(provenance)
    if resolved_id != dataset_id or identity.source_selection_identity is None:
        msg = "Synthetic steady payload does not bind its selection provenance."
        raise ValueError(msg)
    manifest = {
        **provenance,
        "dataset_id": resolved_id,
        "dataset_digest": resolved_digest,
        "payload_filename": destination.name,
        "source_case_count": len(provenance["source_case_identities"]),
        "sample_count": identity.sample_count,
        "transition_count": 0,
        "payload_sha256": common.serialization.file_sha256(destination),
        "derived_payload_sha256": None,
    }
    common.serialization.atomic_write_json(metadata_dir / common.paths.DATASET_MANIFEST_FILENAME, manifest)
    return destination


def synthetic_split_payload(
    task: str,
    *,
    train_dataset: str = "train_data",
    material_ood: Sequence[tuple[str, Sequence[str]]] = (("ood_data", ("chickpea__case_0001__00000000000a",)),),
    parameter_ood: Sequence[str] = (),
    spatial_view: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """
    Return one admitted current split payload of either task over synthetic Dataset identities.

    The training Dataset holds four lentil cases split two/one/one plus the ``parameter_ood`` lentil cases it declares
    parameter-OOD; each ``material_ood`` entry is one evaluation-only Dataset whose listed cases are all declared OOD,
    kept in the given order. A transient split uses ``spatial_view`` or a canonical 4 x 4 view.
    """
    from src.datasets.contracts.dataset_contracts_transient import TRANSIENT_STEP_CONTRACT  # noqa: PLC0415
    from src.datasets.preprocessing import dataset_preprocessing_splits as splits  # noqa: PLC0415 -- imports Torch
    from src.learning.transient.learning_transient_contracts import TransientTensorizerSpec  # noqa: PLC0415

    horizon = {"value": 1.0, "unit": TRANSIENT_STEP_CONTRACT.time_unit, "source": TRANSIENT_STEP_CONTRACT.temporal.configured_horizon_source}
    payload_identity: dict[str, Any] = (
        {"fingerprint": "f" * 64, "spatial_shape": [8, 8]}
        if task == "steady_flow"
        else {"index_digest": "e" * 64, "configured_regular_horizon": horizon}
    )

    def identity(dataset_id: str, case_ids: Sequence[str], digest: str) -> dict[str, Any]:
        core = {"dataset_id": dataset_id, "dataset_digest": digest * 64, "channel_contract_digest": views.get_view(task).contract_digest}
        return core | {"case_ids": list(case_ids)} | payload_identity

    def assignment(dataset_id: str, role: str = "material_ood") -> dict[str, Any]:
        return {"dataset_id": dataset_id, "role": role, "relation": "declared holdout", "assumptions": []}

    train_cases = [f"lentil__case_{index:04d}__{index:012x}" for index in range(1, 5)]
    source_cases = [*train_cases, *parameter_ood]
    partition = partition_contract.build_fixed_partition(
        source_cases,
        material_by_case=dict.fromkeys(source_cases, "lentil"),
        design_kind_by_case=dict(
            zip(source_cases, [*_synthetic_design_kinds(len(train_cases), material_role="id"), *["parameter_ood"] * len(parameter_ood)], strict=True)
        ),
        material_roles={"lentil": "id"},
    )
    parts = [(identity(name, cases, str(index + 1)), list(cases), assignment(name)) for index, (name, cases) in enumerate(material_ood)]
    train_identity = identity(train_dataset, source_cases, "0")
    parameter_parts = [(train_identity, list(parameter_ood), assignment(train_dataset, "parameter_ood"))] if parameter_ood else []
    sampling = {"mode": "one_step_transition"}
    extension = (
        None
        if task == "steady_flow"
        else {
            "tensorizer": TransientTensorizerSpec.from_mapping(
                {
                    "model_inputs": {"pressure": True, "equilibrium_distance": False, "kinetics": "drawn"},
                    "temporal_conditioning": {"kind": "none"},
                }
            ).selection_dict(),
            "sampling": sampling,
            "evaluation_sampling": {"mode": "trajectory"},
            "spatial_view": dict(spatial_view or {"spatial_stride": 1, "canonical_ny": 4, "canonical_nx": 4, "effective_ny": 4, "effective_nx": 4}),
        }
    )
    split = splits.build_split(
        task=task,
        train_dataset=train_identity,
        case_partition=partition,
        train_subset=None,
        material_by_case=dict.fromkeys(source_cases, "lentil"),
        ood_parts={"material_ood": parts, "parameter_ood": parameter_parts},
        extension=extension,
    )
    return split.as_payload()


def admitted_manifest(task: str, dataset_id: str, **_roots: Path) -> dict[str, Any]:
    """Return the manifest evidence the one manifest reader admits for an artificial Dataset; a transient one counts cases and states."""
    counts = {"case_count": 2, "regular_state_count": 8} if task == "transient_drying" else {"sample_count": 4}
    return {
        "dataset_id": dataset_id,
        "dataset_view": task,
        "dataset_digest": "d" * 64,
        "channel_contract_digest": "b" * 64,
        "schema_kind": "dataset_selection_manifest",
        "payload_sha256": "a" * 64,
        "derived_payload_sha256": "c" * 64 if task == "transient_drying" else None,
        **counts,
        "grid": {"shape": [16, 16], "axes_sha256": "e" * 64},
        "source_case_count": 2,
        "materials": ["lentil", "chickpea"],
        "source_case_identities": [{"case_id": "case_a"}, {"case_id": "case_b"}],
    }
