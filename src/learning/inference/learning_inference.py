"""Rebuild deterministic model inference contexts from saved run artifacts.

Responsibilities:
  - Resolve the saved task contract and reconstruct the semantic model kind
  - Load saved model weights only when the run's recorded model digest equals the running model code
  - Rebuild the saved Train scaling on the inference device
  - Return a steady run's model and Train scaling without a split, for inference on cases outside its Datasets, with
    its recorded identity of a fixed field set
  - Reopen each saved split part through the shared runtime factory and refuse drift from its saved identity
  - Build deterministic split-aware evaluation datasets and dataloaders
  - Validate saved field contracts against model and dataset channels

Design principles:
  - Inference mirrors the saved training configuration
  - The exact scaling state admitted by evaluable-run validation is rebuilt without refitting
  - Saved split indices are applied before evaluation loaders are built
  - Field order checks fail fast on incompatible artifacts

This module does NOT:
  - Train or optimize models. ``learning.training`` owns execution
  - Generate analysis artifacts. ``analysis.artifacts`` owns publication
  - Allocate or transition run directories. ``experiments.run`` owns lifecycle state

Notes:
  Saved-run contract:
    Completed-run layout:
      run_dir/
        config.yaml
        normalizer.pt
        best_checkpoint.pt
        last_checkpoint.pt
        split_indices.pt
        summary.json
    Only completed runs are admitted; resume an interrupted run to completion first.
    Inference sequence:
      1. Load the saved resolved configuration
      2. Reconstruct the model and load best-checkpoint weights, or on request of ``load_steady_model`` those of the last one
      3. Rebuild the admitted Train scaling without refitting; ``load_steady_model`` stops here
      4. Admit the requested saved train, evaluation, or OOD membership, reopen its parts by Dataset ID and apply it
      5. Build the deterministic loader and return it with the model, scaling, and device

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src import common, datasets, experiments, learning

from .. import learning_device  # noqa: TID252
from ..models import learning_models_factory  # noqa: TID252
from . import learning_inference_grid as inference_grid

if TYPE_CHECKING:
    from collections.abc import Sized

    from src.datasets.contracts.dataset_contracts_grid import SpatialRepresentation


# ======================================================================
# RUN CONTRACT
# ======================================================================

SplitRole = Literal["train", "validation", "id_test", "material_ood", "parameter_ood"]
_MODEL_CHANGED_REMEDY = "evaluate it with the model code it was trained with or train a new run with --revision <label>"


@dataclass(frozen=True)
class SplitSelection:
    """
    Carry one immutable saved-split selection into dataset reconstruction.

    Attributes
    ----------
    role : {"train", "validation", "id_test", "material_ood", "parameter_ood"}
        Semantic saved membership being reconstructed.
    evidence : tuple[datasets.preprocessing.splits.SplitRoleEvidence, ...]
        Admitted source identity and ordered membership of each part; one part for the fixed-partition roles,
        one per OOD Evaluation source otherwise.
    train_subset : int | None
        The saved split's ``train_subset``, against which a reopened Train part is checked.

    """

    role: SplitRole
    evidence: tuple[datasets.preprocessing.splits.SplitRoleEvidence, ...]
    train_subset: int | None

    @property
    def indices(self) -> torch.Tensor:
        """Return isolated ordered positions in the ordered combination of the parts' complete Datasets."""
        positions: list[int] = []
        offset = 0
        for part in self.evidence:
            positions.extend(offset + position for position in part.index_values)
            offset += part.full_count
        return torch.tensor(positions, dtype=torch.long)


@dataclass(frozen=True, slots=True)
class SteadyModelContext:
    """
    Carry one completed steady run's model and Train scaling, independent of any saved split.

    Attributes
    ----------
    run_name : str
        The run's scientific run name.
    model : nn.Module
        Model on ``device`` with the weights of the best checkpoint, or of the last where the caller asked for it.
    scaling : datasets.preprocessing.normalization.TrainScaling
        Admitted Train scaling on ``device``. Its ``dataset_identity`` is the run's Train Dataset (ID and manifest
        digest), whose manifest records the coordinate grid the run was trained on.
    device : torch.device
        Inference device.
    input_names, output_names : tuple[str, ...]
        Ordered model input and output channels of the run's task contract.
    identity : Mapping[str, Any]
        The run's recorded identity from :func:`steady_run_identity`, never its folder name.
    stride : int | None
        Stride of the grid the model predicts on, ``None`` for the one of its training.

    """

    run_name: str
    model: nn.Module
    scaling: datasets.preprocessing.normalization.TrainScaling
    device: torch.device
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    identity: Mapping[str, Any]
    stride: int | None = None

    @property
    def grid(self) -> SpatialRepresentation:
        """Return the grid on which the model runs, as a view of the full canonical grid of inputs and predictions."""
        return inference_grid.prediction_grid(self.scaling, self.stride)


@dataclass(frozen=True, slots=True)
class _SteadyRunAdmission:
    """One admitted steady run with its device, field contract and model seed, before its model is built."""

    evidence: dict[str, Any]
    device: torch.device
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    model_seed: int


class IndexedSubset(Dataset[dict[str, Any]]):
    """
    Present an ordered saved-split view without losing source-case identity.

    Construction copies a unique, non-empty, in-bounds integer index vector to
    CPU. Each returned mapping preserves the underlying sample and adds its
    immutable ``source_index`` plus contiguous ``split_local_index``. Callers can
    therefore distinguish dataset identity from evaluation order.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Source dataset already admitted against its saved fingerprint.
    source_indices : torch.Tensor
        Unique non-empty one-dimensional integer membership in desired order.

    Raises
    ------
    TypeError
        If indices are not integral or source samples are not mappings.
    ValueError
        If membership is empty, multidimensional, or contains duplicates.
    IndexError
        If any source index lies outside the dataset.

    """

    def __init__(self, dataset: Dataset[Any], source_indices: torch.Tensor) -> None:
        """
        Validate and copy membership before exposing the subset.

        The stored index vector is an owned CPU ``long`` clone, so later caller
        mutation cannot change saved-split membership or evaluation order.
        """
        if source_indices.ndim != 1:
            msg = f"source_indices must be one-dimensional, got shape {tuple(source_indices.shape)}."
            raise ValueError(msg)
        if source_indices.dtype == torch.bool or source_indices.is_floating_point() or source_indices.is_complex():
            msg = f"source_indices must contain integers, got dtype {source_indices.dtype}."
            raise TypeError(msg)
        if source_indices.numel() == 0:
            msg = "source_indices must not be empty."
            raise ValueError(msg)
        if torch.unique(source_indices).numel() != source_indices.numel():
            msg = "source_indices must not contain duplicates."
            raise ValueError(msg)

        normalized_indices = source_indices.to(dtype=torch.long, device="cpu").clone()
        min_index = int(normalized_indices.min().item())
        max_index = int(normalized_indices.max().item())
        dataset_size = len(cast("Sized", dataset))
        if min_index < 0 or max_index >= dataset_size:
            msg = f"source_indices are out of bounds for dataset size {dataset_size}. The observed index range is {min_index}..{max_index}."
            raise IndexError(msg)

        self.dataset = dataset
        self.source_indices = normalized_indices

    def __len__(self) -> int:
        """Return the number of selected samples."""
        return int(self.source_indices.numel())

    def __getitem__(self, split_local_index: int) -> dict[str, Any]:
        """
        Return one source mapping with both evaluation and dataset identity.

        Type/bounds, mapping shape, and reserved-key ownership are checked before
        a copied sample receives ``split_local_index`` and ``source_index``.
        """
        if not isinstance(split_local_index, int) or isinstance(split_local_index, bool):
            msg = f"split_local_index must be an integer, got {type(split_local_index).__name__}."
            raise TypeError(msg)
        if split_local_index < 0 or split_local_index >= len(self):
            msg = f"split_local_index {split_local_index} is out of bounds for split size {len(self)}."
            raise IndexError(msg)

        source_index = int(self.source_indices[split_local_index].item())
        source_sample = self.dataset[source_index]
        if not isinstance(source_sample, Mapping):
            msg = f"IndexedSubset source samples must be mappings, got {type(source_sample).__name__}."
            raise TypeError(msg)
        reserved_keys = {"split_local_index", "source_index"}.intersection(source_sample)
        if reserved_keys:
            msg = f"Source sample contains reserved identity keys: {sorted(reserved_keys)}."
            raise KeyError(msg)

        sample = dict(source_sample)
        sample["split_local_index"] = split_local_index
        sample["source_index"] = source_index
        return sample


# ======================================================================
# CONFIG AND SPLIT LOADING
# ======================================================================


def _validate_split_role(split: str) -> SplitRole:
    """Validate the requested split role; the held-back ``confirmation`` half gets run scores and heating plans, no artifact."""
    allowed_roles = get_args(SplitRole)
    if split not in allowed_roles:
        msg = f"Unknown inference split {split!r}. Expected one of: {', '.join(allowed_roles)}."
        raise ValueError(msg)
    return cast("SplitRole", split)


def _select_split(*, split_indices: Mapping[str, Any], split: str) -> SplitSelection:
    """Bind one requested split role to its admitted ordered parts; run admission already bound them to ``config.yaml``."""
    role = _validate_split_role(split)
    split_contract = datasets.preprocessing.splits.admit_split(split_indices)
    parts = split_contract.ood_parts(role) if role in datasets.preprocessing.splits.OOD_SPLIT_ROLES else (split_contract.role(role),)
    if not parts:
        msg = f"Saved split has no {role!r} membership."
        raise ValueError(msg)
    return SplitSelection(role=role, evidence=tuple(parts), train_subset=split_contract.train_subset)


def _open_split_sources(selection: SplitSelection, *, dataset_root: Path) -> list[datasets.runtime.steady.SteadyFlowDataset]:
    """Open each saved part's current package through the shared runtime factory and refuse one whose identity drifted."""
    storage_root = common.paths.storage_root_for_datasets_root(dataset_root)
    packages = []
    for part in selection.evidence:
        request = datasets.runtime.factory.DatasetRequest(dataset_id=part.dataset_id, dataset_view="steady_flow", storage_root=storage_root)
        package = datasets.runtime.factory.create_dataset(request)
        if not isinstance(package, datasets.runtime.steady.SteadyFlowDataset):
            msg = "Steady Dataset factory returned an unexpected runtime."
            raise TypeError(msg)
        datasets.preprocessing.splits.require_source_identity(
            package, part.dataset, role=part.name, case_ids=part.case_ids, train_subset=selection.train_subset
        )
        packages.append(package)
    return packages


# ======================================================================
# MODEL RECONSTRUCTION
# ======================================================================
def _model_section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """
    Return the resolved model section after validating its required shape.

    ``model.kind`` and a mapping-valued ``model.params`` must already exist.
    Reconstruction never supplies architecture defaults for a saved run.
    """
    model_cfg = config.get("model")
    if not isinstance(model_cfg, Mapping):
        msg = "Run config must contain a mapping at model."
        raise TypeError(msg)
    if "kind" not in model_cfg:
        msg = "Run config missing model.kind."
        raise KeyError(msg)
    params = model_cfg.get("params")
    if not isinstance(params, Mapping):
        msg = "Run config must contain a mapping at model.params."
        raise TypeError(msg)
    return model_cfg


def _field_contract(config: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Return exact fields from the validated registered task contract."""
    task = experiments.config.loader.validate_resolved_task_contract(config)
    return list(task.input_names), list(task.output_names)


def _build_model_from_config(config: dict[str, Any], *, device: torch.device) -> nn.Module:
    """
    Reconstruct a neural-operator model from the resolved run config.

    Parameters
    ----------
    config : dict[str, Any]
        Resolved run configuration loaded from `config.yaml`.
    device : torch.device
        Device to place the model on.

    Returns
    -------
    nn.Module
        Fully initialized model.

    Raises
    ------
    ValueError
        If the architecture type is unknown.

    """
    _model_section(config)
    return learning_models_factory.build_model(config, device=device)


# ======================================================================
# DATA LOADER
# ======================================================================
def _build_eval_loader(dataset: Dataset[Any], batch_size: int) -> DataLoader:
    """
    Build a deterministic evaluation DataLoader for a selected saved split.

    Parameters
    ----------
    dataset : Dataset
        Dataset containing the selected saved split membership.
    batch_size : int
        Evaluation batch size.

    Returns
    -------
    DataLoader
        Deterministic DataLoader with no shuffling.

    Notes
    -----
    The runtime factory owns batch collation, so steady items whose metadata holds
    absent values batch exactly as they do in training.

    """
    return datasets.runtime.factory.make_data_loader(dataset, datasets.runtime.factory.LoaderSettings(batch_size=batch_size))


# ======================================================================
# STEADY MODEL ADMISSION
# ======================================================================
def _admit_steady_run(run_dir: Path, device_resolution: learning_device.DeviceResolution) -> _SteadyRunAdmission:
    """Admit one completed steady run up to its model build: evidence, model-code and task guards, fields and seeds."""
    if not isinstance(device_resolution, learning_device.DeviceResolution):
        msg = f"Inference requires one DeviceResolution, got {device_resolution!r}."
        raise TypeError(msg)
    device = device_resolution.device
    evaluable_run = experiments.run.validate_evaluable_run(run_dir)

    cfg = evaluable_run["config"]
    # Loading the weights continues the trained computation, so the recorded model code must be the running one.
    common.code_identity.require_current_implementation(
        learning.training.checkpoint.MODEL_PROJECTIONS[cfg["task"]],
        cfg["producer"]["model_sha256"],
        unit=f"Run {evaluable_run['scientific_run_name']}",
        remedy=_MODEL_CHANGED_REMEDY,
    )
    if cfg["task"] != datasets.preprocessing.normalization.STEADY_TASK:
        msg = f"Run {evaluable_run['scientific_run_name']} belongs to task {cfg['task']!r}; steady inference loads steady_flow runs only."
        raise ValueError(msg)
    input_channels, output_channels = _field_contract(cfg)
    seed_plan = experiments.run.configure_reproducibility(cfg, device=device)
    return _SteadyRunAdmission(evaluable_run, device, tuple(input_channels), tuple(output_channels), seed_plan["model_init"])


def _build_steady_model(
    admission: _SteadyRunAdmission, checkpoint: Literal["best", "last"] = "best", stride: int | None = None
) -> SteadyModelContext:
    """Build the admitted run's model under its model seed, guard its channels and load its weights and Train scaling."""
    evaluable_run, device = admission.evidence, admission.device
    input_channels, output_channels = list(admission.input_names), list(admission.output_names)
    experiments.run.seed_process(admission.model_seed, device=device)
    model = _build_model_from_config(evaluable_run["config"], device=device)
    # ------------------------------
    # HARD GUARDS: field contract <-> model
    # ------------------------------
    if getattr(model, "in_channels", None) is not None and model.in_channels != len(input_channels):
        msg = f"in_channels mismatch: model.in_channels={model.in_channels} vs field contract={len(input_channels)} ({input_channels})"
        raise RuntimeError(msg)

    if getattr(model, "out_channels", None) is not None and model.out_channels != len(output_channels):
        msg = f"out_channels mismatch: model.out_channels={model.out_channels} vs field contract={len(output_channels)} ({output_channels})"
        raise RuntimeError(msg)

    model.load_state_dict(evaluable_run[f"{checkpoint}_checkpoint"]["model_state_dict"], strict=True)
    model = model.to(device)

    scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(evaluable_run["normalizer_state"]).to(device)
    return SteadyModelContext(
        run_name=str(evaluable_run["scientific_run_name"]),
        model=model,
        scaling=scaling,
        device=device,
        input_names=admission.input_names,
        output_names=admission.output_names,
        identity=steady_run_identity(evaluable_run),
        stride=stride,
    )


# ======================================================================
# PUBLIC INFERENCE ENTRY POINTS
# ======================================================================
def steady_run_identity(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """
    Return the recorded identity of one admitted steady run: name, configuration, checkpoint, scaling and model code.

    Every value comes from the run's recorded evidence, so a renamed run folder keeps its identity.

    Raises
    ------
    ValueError
        If the evidence belongs to another task.

    """
    config = evidence["config"]
    if config["task"] != datasets.preprocessing.normalization.STEADY_TASK:
        msg = f"Run {evidence['scientific_run_name']} belongs to task {config['task']!r}, not to steady_flow."
        raise ValueError(msg)
    train = datasets.preprocessing.normalization.TrainScaling.from_state_dict(evidence["normalizer_state"]).dataset_identity
    return {
        "name": str(evidence["scientific_run_name"]),
        "effective_config_digest": evidence["effective_config_digest"],
        "best_checkpoint_sha256": evidence["selected_checkpoint_sha256"],
        "normalizer_sha256": evidence["normalizer_sha256"],
        "model_sha256": config["producer"]["model_sha256"],
        "train_dataset_id": str(train["dataset_id"]),
        "train_dataset_digest": str(train["dataset_digest"]),
    }


def load_steady_model(
    *,
    run_dir: str | Path,
    device_resolution: learning_device.DeviceResolution,
    checkpoint: Literal["best", "last"] = "best",
    stride: int | None = None,
) -> SteadyModelContext:
    """
    Rebuild a completed steady run's model and Train scaling without any saved split or Dataset.

    The run is admitted like :func:`load_inference_context_with_resolution` admits it: evaluable-run validation, the
    model-code guard, seeding, the model build, the channel guards, the checkpoint's weights and the saved Train
    scaling, never refitted.

    Parameters
    ----------
    run_dir : str | Path
        Completed steady run directory.
    device_resolution : learning_device.DeviceResolution
        Immutable runtime decision resolved by the inference boundary.
    checkpoint : {"best", "last"}, optional
        Checkpoint whose weights are loaded. The context's ``identity`` names the best one in either case.
    stride : int | None, optional
        Stride of the grid the model predicts on, as :func:`learning_inference_grid.admit_stride` admitted it; by default its training grid.

    Returns
    -------
    SteadyModelContext
        The run's model, Train scaling, device, field contract and run name.

    Raises
    ------
    TypeError
        If ``device_resolution`` is not a DeviceResolution.
    ValueError
        If the run is not a steady_flow run or its recorded model code differs from the running one.
    RuntimeError
        If the model channels contradict the run's field contract.

    """
    return _build_steady_model(_admit_steady_run(Path(run_dir), device_resolution), checkpoint, stride)


def load_inference_context_with_resolution(
    *,
    run_dir: str | Path,
    device_resolution: learning_device.DeviceResolution,
    dataset_root: str | Path | None = None,
    split: SplitRole | str = "id_test",
    batch_size: int = 1,
) -> tuple[nn.Module, DataLoader, datasets.preprocessing.normalization.TrainScaling, torch.device]:
    """
    Rebuild a split-aware inference context on one service-resolved device.

    This lower-level service reconstructs the model from ``config.yaml``, loads
    weights from ``best_checkpoint.pt``, rebuilds the saved ``normalizer.pt`` Train scaling
    state, loads `split_indices.pt`, and builds a deterministic loader for the
    requested saved split. It never refits preprocessing statistics during
    inference.

    Parameters
    ----------
    run_dir : str | Path
        Path to a saved run directory containing `config.yaml`,
        `normalizer.pt`, `best_checkpoint.pt`, and `split_indices.pt`.
    device_resolution : learning_device.DeviceResolution
        Immutable runtime decision resolved by the inference or artifact boundary.
    dataset_root : str | Path | None, optional
        Current explicit dataset root, which must be the ``02_datasets`` area of a storage root; each saved logical
        Dataset ID is opened under it through its manifest, and the opened identity and fixed partition must equal
        the saved split part. Defaults to the central dataset-root resolution.
    split : {"train", "validation", "id_test", "material_ood", "parameter_ood"}, optional
        Saved split role to load. Train, validation and ID-test use the saved
        training Dataset membership; ``material_ood`` and ``parameter_ood`` use the saved holdout membership against the evaluation
        final dataset recorded by training. Default is `eval`.
    batch_size : int, optional
        Evaluation batch size. Default is 1.

    Returns
    -------
    tuple[nn.Module, DataLoader, TrainScaling, torch.device]
        model : nn.Module
            Loaded neural operator model.
        loader : DataLoader
            Deterministic evaluation loader over the selected saved split.
        scaling : TrainScaling
            Train scaling rebuilt from `normalizer.pt`.
        device : torch.device
            Device used for inference.

    Raises
    ------
    RuntimeError
        If saved run, field, dataset, or split identities are incompatible.
    TypeError
        If the supplied resolution or saved artifact shapes have invalid types.
    ValueError
        If the requested split role is unknown or has invalid membership.
    FileNotFoundError
        If required evaluable-run evidence or a dataset artifact is absent.

    """
    current_dataset_root = Path(dataset_root).expanduser() if dataset_root is not None else common.paths.get_datasets_root()
    # One admission serves split and model, and the split is refused before any model is built.
    admission = _admit_steady_run(Path(run_dir), device_resolution)
    split_selection = _select_split(split_indices=admission.evidence["split_indices"], split=str(split))
    steady = _build_steady_model(admission)
    input_channels, output_channels = list(steady.input_names), list(steady.output_names)

    source_dataset = datasets.preprocessing.splits.combine_identity_datasets(_open_split_sources(split_selection, dataset_root=current_dataset_root))
    # ------------------------------
    # HARD GUARDS: field contract <-> dataset
    # ------------------------------
    ds_in = getattr(source_dataset, "input_fields", None)
    ds_out = getattr(source_dataset, "output_fields", None)

    if ds_in is not None and list(ds_in) != list(input_channels):
        msg = f"Dataset input field contract mismatch.\nExpected: {input_channels}\nGot: {list(ds_in)}"
        raise RuntimeError(msg)

    if ds_out is not None and list(ds_out) != list(output_channels):
        msg = f"Dataset output field contract mismatch.\nExpected: {output_channels}\nGot: {list(ds_out)}"
        raise RuntimeError(msg)

    selected_dataset = IndexedSubset(source_dataset, split_selection.indices)
    loader = _build_eval_loader(selected_dataset, batch_size=batch_size)

    return steady.model, loader, steady.scaling, steady.device


def load_inference_context(
    *,
    run_dir: str | Path,
    dataset_root: str | Path | None = None,
    split: SplitRole | str = "id_test",
    batch_size: int = 1,
    device_policy: str = "auto",
) -> tuple[nn.Module, DataLoader, datasets.preprocessing.normalization.TrainScaling, torch.device]:
    """
    Resolve a device once and rebuild a complete saved-run inference context.

    Parameters
    ----------
    run_dir : str | Path
        Completed saved run directory.
    dataset_root : str | Path | None, optional
        Current dataset root; must be the ``02_datasets`` area of a storage root, under which the factory opens each saved Dataset.
    split : {"train", "validation", "id_test", "material_ood", "parameter_ood"}, optional
        Saved split role.
    batch_size : int, optional
        Inference batch size.
    device_policy : {"auto", "cuda", "cpu"}, optional
        Runtime policy. Auto selects usable CUDA and then CPU. CUDA is strict.
        CPU avoids CUDA queries.

    Returns
    -------
    tuple[nn.Module, DataLoader, TrainScaling, torch.device]
        Loaded model, saved-membership-ordered loader, saved Train scaling, and concrete device.

    """
    resolution = learning_device.resolve_device(
        device_policy,
        path="device_policy",
    )
    return load_inference_context_with_resolution(
        run_dir=run_dir,
        device_resolution=resolution,
        dataset_root=dataset_root,
        split=split,
        batch_size=batch_size,
    )
