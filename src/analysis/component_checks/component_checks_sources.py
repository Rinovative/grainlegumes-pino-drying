"""Load membership-filtered published reference cases and maintained settings without changing them.

Responsibilities:
  - Resolve the Train or validation membership of a Dataset from its manifest partition
  - Materialize steady-flow Dataset cases as task-ordered physical tensors
  - Rebuild exact float64 Cartesian coordinates from float32 Dataset grids
  - Read transient stored cases (regular states on the stored clock and the inlet schedule)
    through the canonical HDF5 runtime, independent of any model step
  - Give a case at the training points of each grid of the plan and tabulate one check on all of them
  - Read COMSOL global balance series and case constants from admitted sources
  - Read the wall condition from the COMSOL template the sources record, where the repository still has it
  - Give the reason of the Dataset readers when they refuse a Dataset
  - Merge maintained learning configurations over the task defaults for read-only inspection

Design principles:
  - The published manifest owns membership, the Dataset runtimes own conversion and source admission
  - Only Train or validation membership (of the validation cases the choosing half) is admitted, filtered before any case limit
  - Drying cases are selected from the manifest first, so no Source file of another case is opened
  - The Dataset runtime hashes every selected Source file at admission; the balances are read from the files it admitted
  - Field and unit order of every persisted array is checked, never assumed
  - The training points are those of the grid contract, taken as in training, so a check on them runs on an ordinary case

This module does NOT:
  - Build, publish, repair, or delete Datasets, sources, artifacts, or configurations
  - Admit ID-test or OOD cases
  - Evaluate residuals or balances, or render figures
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast, get_args
from xml.etree import ElementTree as ET

import h5py
import numpy as np
import pandas as pd
import torch

from src import common, datasets, domain, experiments, generation, learning
from src.domain.physics import domain_physics_transient_drying as drying

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from torch import Tensor

Membership = Literal["train", "validation"]
MEMBERSHIPS: Final[tuple[str, ...]] = get_args(Membership)
_STEADY_TASK_ID: Final = "steady_flow"
_TRANSIENT_TASK_ID: Final = "transient_drying"
# The strides of the four grids the plan trains on, with the names the tables give them.
TRAINING_GRIDS: Final = {1: "full grid", 2: "half grid", 5: "fifth grid", 10: "tenth grid"}
_COORDINATE_ULP_TOLERANCE = 1.0
# The fixed values of the drying equations and the wet dry-mass fraction that ends a case, all recorded positive.
_FIXED_VALUES = (*(item.name for item in fields(drying.DryingFixedValues)), "f_wet_dm_max")


@dataclass(frozen=True, slots=True)
class MaintainedConfig:
    """
    Hold one maintained learning configuration merged over its task defaults.

    Attributes
    ----------
    name : str
        Path relative to the task configuration directory.
    kind : {"network", "physics"}
        Network file or the task's physics loss.
    config : dict[str, Any]
        Authored values merged over the task defaults; run-time values such as
        Dataset identities stay unresolved.

    """

    name: str
    kind: str
    config: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SteadyReference:
    """
    Hold published steady-flow reference cases as task-ordered tensors.

    Attributes
    ----------
    dataset_id : str
        Immutable published Dataset identifier.
    membership : {"train", "validation"}
        Dataset partition role of every case.
    case_ids, material_families, template_sha256 : tuple[str, ...]
        Package case identifiers, their material families and the digest of the COMSOL template each records, in tensor order.
    input_fields, output_fields : tuple[str, ...]
        Task-owned channel names of ``inputs`` and ``outputs``.
    inputs, outputs : torch.Tensor
        Published float32 ``[case, channel, y, x]`` tensors exactly as training
        reads them before normalization.

    """

    dataset_id: str
    membership: Membership
    case_ids: tuple[str, ...]
    material_families: tuple[str, ...]
    template_sha256: tuple[str, ...]
    input_fields: tuple[str, ...]
    output_fields: tuple[str, ...]
    inputs: Tensor
    outputs: Tensor

    def tensors(self, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """
        Return ``(inputs, outputs)`` in one evaluation precision.

        Parameters
        ----------
        dtype : torch.dtype
            ``torch.float32`` returns the published tensors unchanged.
            ``torch.float64`` casts every channel and replaces ``x`` and ``y``
            with exact uniform float64 grids through the stored endpoints.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            New or shared tensors; callers must not mutate them.

        Raises
        ------
        ValueError
            If ``dtype`` is unsupported or a rebuilt coordinate differs from a
            stored float32 coordinate by more than one float32 ulp.

        """
        if dtype == torch.float32:
            return self.inputs, self.outputs
        if dtype != torch.float64:
            msg = f"Steady reference tensors support float32 or float64, got {dtype}."
            raise ValueError(msg)
        inputs = self.inputs.to(torch.float64)
        for name, axis in (("x", -1), ("y", -2)):
            index = self.input_fields.index(name)
            inputs[:, index] = uniform_float64_coordinate(self.inputs[:, index], axis=axis)
        return inputs, self.outputs.to(torch.float64)

    def extent(self, case_index: int) -> tuple[float, float, float, float]:
        """Return the physical ``(x_min, x_max, y_min, y_max)`` of one case in m."""
        x = self.inputs[case_index, self.input_fields.index("x")]
        y = self.inputs[case_index, self.input_fields.index("y")]
        return float(x.min()), float(x.max()), float(y.min()), float(y.max())


@dataclass(frozen=True, slots=True)
class TransientReferenceCase:
    """
    Hold one complete transient reference trajectory and its COMSOL balances.

    Attributes
    ----------
    dataset_id, case_id, material_family : str
        Dataset, package case, and material identity.
    membership : {"train", "validation"}
        Dataset partition role of the case.
    time_hours : numpy.ndarray
        Regular stored-state times ``[T]`` in h on the Dataset's stored clock.
    stored_interval_h : float
        The Dataset's stored interval in h; model steps are whole multiples of it.
    states : dict[str, numpy.ndarray]
        ``T``, ``phi``, ``w_surf``, and ``w_int`` as float32 ``[T, y, x]``.
    static : dict[str, numpy.ndarray]
        ``x``, ``y``, ``u``, ``v``, ``p``, ``eps_bed``, and ``rho_bu_dry`` as
        float64 ``[y, x]`` fields.
    inlet_schedule : domain.time_axis.PiecewiseLinearSchedule
        The case's stored inlet schedule with value columns ``T_in_bc`` and ``omega_in_bc``.
    scalars : dict[str, float]
        Case-level material scalars of the Dataset contract.
    global_series : dict[str, numpy.ndarray]
        COMSOL global series keyed by Generation name, including the
        diagnostic exact-stop row when present.
    constants : dict[str, float]
        Case-recorded thickness ``Lz``, the fixed values of the drying equations and the wet fraction ``f_wet_dm_max`` that ends a case.
    T_amb : float
        Ambient temperature in K.
    exact_stop_time : float | None
        Irregular stop time in h, if the case stopped before the horizon.
    template_sha256 : str
        Digest of the COMSOL template the source records.

    """

    dataset_id: str
    case_id: str
    material_family: str
    membership: Membership
    time_hours: np.ndarray
    stored_interval_h: float
    states: dict[str, np.ndarray]
    static: dict[str, np.ndarray]
    inlet_schedule: domain.time_axis.PiecewiseLinearSchedule
    scalars: dict[str, float]
    global_series: dict[str, np.ndarray]
    constants: dict[str, float]
    T_amb: float
    exact_stop_time: float | None
    template_sha256: str


def at_stride[Case: (SteadyReference, TransientReferenceCase)](case: Case, stride: int) -> Case:
    """Return a case as a run on the training grid of ``stride`` sees it: every field and coordinate at its training points, unsmoothed."""

    def thin(field: Tensor) -> Tensor:
        """Return the training points of one full-grid field by the grid contract, which refuses a stride that drops an edge."""
        grid = datasets.contracts.grid.resolve_spatial_representation((field.shape[-2], field.shape[-1]), stride)
        return learning.inference.grid.at_grid_points(field, grid)

    if isinstance(case, SteadyReference):
        return replace(case, inputs=thin(case.inputs), outputs=thin(case.outputs))
    states, static = ({name: thin(torch.from_numpy(field)).numpy() for name, field in fields.items()} for fields in (case.states, case.static))
    return replace(case, states=states, static=static)


def on_training_grids[Case: (SteadyReference, TransientReferenceCase)](
    cases: Sequence[Case], measure: Callable[[Case], pd.DataFrame]
) -> pd.DataFrame:
    """Return the table ``measure`` makes of every case on each of :data:`TRAINING_GRIDS`, whose ``stride`` is the outer index level."""
    return pd.concat({stride: pd.concat([measure(at_stride(case, stride)) for case in cases]) for stride in TRAINING_GRIDS}, names=["stride"])


def uniform_float64_coordinate(coordinate: Tensor, *, axis: int) -> Tensor:
    """
    Rebuild an exact uniform float64 coordinate grid from a float32 grid.

    Parameters
    ----------
    coordinate : torch.Tensor
        Stored float32 coordinate field ``[case, y, x]``.
    axis : int
        ``-1`` for x or ``-2`` for y.

    Returns
    -------
    torch.Tensor
        Float64 ``low + (high - low) * i / (n - 1)`` per case with the input shape.

    Raises
    ------
    ValueError
        If the axis is invalid or the rebuilt grid deviates from the stored
        values by more than one float32 ulp, i.e. the grid is not uniform.

    Notes
    -----
    The domain spacing admission adds a dtype-scaled roundoff allowance. A
    float32 grid cast to float64 keeps its float32 quantization but receives a
    float64 allowance and is rejected, so float64 evaluation needs exact grids.

    """
    if axis not in (-1, -2) or coordinate.ndim != 3:  # noqa: PLR2004 -- [case, y, x]
        msg = "Coordinate rebuild requires a [case, y, x] tensor and axis -1 or -2."
        raise ValueError(msg)
    work = coordinate.to(torch.float64)
    count = work.shape[axis]
    low = work.amin(dim=(-2, -1), keepdim=True)
    high = work.amax(dim=(-2, -1), keepdim=True)
    ramp = torch.arange(count, dtype=torch.float64, device=work.device)
    ramp = ramp.view(1, 1, count) if axis == -1 else ramp.view(1, count, 1)
    rebuilt = (low + (high - low) * ramp / (count - 1)).expand_as(work).clone()
    ulp = torch.finfo(torch.float32).eps * work.abs().amax().clamp_min(1.0)
    deviation = (rebuilt.to(torch.float32).to(torch.float64) - work).abs().amax()
    if bool((deviation > _COORDINATE_ULP_TOLERANCE * ulp).item()):
        msg = f"Stored coordinates are not a uniform grid: rebuilt values deviate by {float(deviation):.3e}."
        raise ValueError(msg)
    return rebuilt


def select_membership_cases(
    partition: Mapping[str, Any] | None,
    membership: str,
    *,
    dataset_id: str,
    max_cases: int | None = None,
) -> tuple[str, ...]:
    """
    Return the case IDs of one Train or validation membership, a limited selection balanced over its materials.

    Parameters
    ----------
    partition : Mapping[str, Any] or None
        The Dataset manifest's ``case_partition``.
    membership : str
        ``"train"`` or ``"validation"`` (its choosing half); ID-test and OOD roles are refused.
    dataset_id : str
        Dataset identifier for error messages.
    max_cases : int, optional
        Cases kept after the membership filter, the leading ones of every material in turn; all when omitted.

    Returns
    -------
    tuple[str, ...]
        Case IDs in stored partition order; a package case ID starts with its material family.

    Raises
    ------
    ValueError
        If the role is not admitted, ``max_cases`` is not positive, or the
        Dataset has no partition or no case of that membership.

    """
    if membership not in MEMBERSHIPS:
        msg = f"Component checks read only {list(MEMBERSHIPS)} membership, got {membership!r}; test and OOD cases stay unseen."
        raise ValueError(msg)
    if max_cases is not None and max_cases < 1:
        msg = "max_cases must be positive when given."
        raise ValueError(msg)
    cases = None if partition is None else partition.get(membership)
    if partition is None or not cases:
        msg = f"Dataset {dataset_id!r} has no {membership} membership in its case partition."
        raise ValueError(msg)
    case_ids = tuple(str(case) for case in cases)
    if membership == "validation":  # the choosing half alone, as every run reads it
        materials = {case_id: case_id.split("__")[0] for case_id in case_ids}
        case_ids = datasets.contracts.partition.validation_halves(partition, material_by_case=materials)[0]
    seen: Counter[str] = Counter()
    turns: list[tuple[int, int]] = []
    for position, case_id in enumerate(case_ids):
        material = case_id.split("__")[0]
        turns.append((seen[material], position))
        seen[material] += 1
    return tuple(case_ids[position] for position in sorted(position for _turn, position in sorted(turns)[:max_cases]))


def select_published_cases(task: str, dataset_id: str, membership: str, *, storage_root: Path | str | None, max_cases: int | None) -> tuple[str, ...]:
    """Return :func:`select_membership_cases` of a published Dataset from its manifest alone, so that a reader opens only their files."""
    manifest = datasets.packages.load_package_manifest_evidence(task, dataset_id, storage_root=storage_root)
    return select_membership_cases(manifest["case_partition"], membership, dataset_id=dataset_id, max_cases=max_cases)


def membership_caption(membership: str, case_ids: Sequence[str]) -> str:
    """Return a table caption naming the membership and its case count; the notebook shows the Dataset id once."""
    return f"{membership} membership · {len(case_ids)} cases"


def refusal(read: Callable[[], object]) -> str | None:
    """
    Return why the Dataset readers refuse what ``read`` reads, in their own words, or None once it is read.

    They raise ValueError, the base of their typed contract errors, for a broken contract and FileNotFoundError for a missing file; any
    other error passes.
    """
    try:
        read()
    except (ValueError, FileNotFoundError) as error:
        return str(error)
    return None


def recorded_slip(template_sha256: Iterable[str]) -> bool | None:
    """
    Return whether the air slips along the side walls of the COMSOL template that the cases record.

    None when they record several templates, when no template of the repository has their digest, or when its wall has another condition.
    """
    recorded, templates = set(template_sha256), generation.cases.config.discover_profile_template_identities().values()
    path = next((template.absolute_path for template in templates if {template.sha256} == recorded), None)
    if path is None:
        return None
    with zipfile.ZipFile(path) as archive:
        model = ET.fromstring(archive.read("dmodel.xml"))  # noqa: S314 -- a repository file bound by the recorded digest
    wall = model.find(".//PhysicsFeature[@tag='wallbc1']/param[@param='BoundaryCondition']")
    return {"1|1,'Slip'": True, "1|1,'NoSlip'": False}.get("" if wall is None else wall.get("value", ""))


def _learning_config_root(task: str, config_root: Path | str | None) -> Path:
    """Return the maintained learning configuration directory of one task."""
    return Path(config_root) if config_root is not None else common.paths.get_project_root() / "configs" / "03_learning" / task


def maintained_base_config(task: str) -> dict[str, Any]:
    """Return the task's shared ``base.yaml`` merged over the task defaults."""
    loader = experiments.config.loader
    base = loader.load_yaml(_learning_config_root(task, None) / loader.AUTHORED_BASE_FILENAME)
    return loader.deep_merge(experiments.config.defaults.get_task_defaults(task), base)


def iter_maintained_configs(task: str, *, config_root: Path | str | None = None) -> Iterator[MaintainedConfig]:
    """
    Yield every network and the physics loss of one task, merged over the task defaults.

    Notes
    -----
    Each file is merged with its task base through the authoritative
    authored-config loader and then over the task defaults with the loader's
    merge; run-time values such as Dataset identities are not resolved.

    """
    loader = experiments.config.loader
    root = _learning_config_root(task, config_root)
    physics = {"task": task, loader.AUTHORED_BASE_KEY: loader.AUTHORED_BASE_FILENAME}
    for kind, pattern, shared in (("network", "networks/*.yaml", {}), ("physics", "physics.yaml", physics)):
        for path in sorted(root.glob(pattern)):
            authored = loader.load_yaml(path) | shared
            yield MaintainedConfig(
                name=str(path.relative_to(root)),
                kind=kind,
                config=loader.deep_merge(experiments.config.defaults.get_task_defaults(task), loader.apply_authored_base(authored, origin=path)),
            )


def load_steady_reference(
    dataset_id: str,
    *,
    membership: Membership,
    storage_root: Path | str | None = None,
    max_cases: int | None = None,
) -> SteadyReference:
    """
    Load published steady-flow cases of one membership through the Dataset runtime.

    Parameters
    ----------
    dataset_id : str
        Published steady-flow Dataset identifier.
    membership : {"train", "validation"}
        Partition role whose cases are loaded.
    storage_root : pathlib.Path or str, optional
        Scientific storage root; defaults to the canonical resolution.
    max_cases : int, optional
        Membership cases to keep, balanced over the materials; all when omitted.

    Returns
    -------
    SteadyReference
        Float32 task-ordered inputs and outputs of the selected cases.

    Raises
    ------
    ValueError
        If the membership is not admitted or absent, or ``max_cases`` is not positive.

    Notes
    -----
    A steady Dataset is one tensor file, which its runtime reads and verifies as a whole before
    the selection is taken; no Source file is opened.

    """
    factory = datasets.runtime.factory
    dataset = factory.create_dataset(factory.DatasetRequest(dataset_id=dataset_id, dataset_view=_STEADY_TASK_ID, storage_root=storage_root))
    if not isinstance(dataset, datasets.runtime.steady.SteadyFlowDataset) or dataset.manifest_binding is None:
        msg = f"Dataset {dataset_id!r} did not resolve to a manifest-bound steady-flow runtime."
        raise TypeError(msg)
    case_ids = select_membership_cases(dataset.manifest_binding.case_partition, membership, dataset_id=dataset_id, max_cases=max_cases)
    positions = datasets.preprocessing.splits.role_positions(dataset.identity, case_ids, label=membership)
    items = [dataset[index] for index in positions]
    metadata: list[Mapping[str, object]] = [item["meta"] for item in items]
    if tuple(str(meta["case_id"]) for meta in metadata) != case_ids:
        msg = f"Steady Dataset {dataset_id!r} returned cases that differ from its {membership} membership."
        raise ValueError(msg)
    task = domain.tasks.registry.get_task(_STEADY_TASK_ID)
    return SteadyReference(
        dataset_id=dataset_id,
        membership=membership,
        case_ids=case_ids,
        material_families=tuple(str(meta["material_family"]) for meta in metadata),
        template_sha256=tuple(str(meta["template_sha256"]) for meta in metadata),
        input_fields=tuple(task.input_names),
        output_fields=tuple(task.output_names),
        inputs=torch.stack([item["x"] for item in items]),
        outputs=torch.stack([item["y"] for item in items]),
    )


def _named_array(handle: h5py.File, name: str, *, names: tuple[str, ...], units: tuple[str, ...]) -> np.ndarray:
    """Read one finite HDF5 array after checking its exact field and unit order."""
    dataset = handle.get(name)
    if not isinstance(dataset, h5py.Dataset):
        msg = f"Source HDF5 member {name!r} must be a dataset."
        raise TypeError(msg)
    decode = datasets.packages.trajectory.decode_json_string_list
    stored_names = tuple(decode(dataset.attrs.get("field_names"), label=f"{name}/field_names"))
    stored_units = tuple(decode(dataset.attrs.get("units"), label=f"{name}/units"))
    if stored_names != names or stored_units != units:
        msg = f"Source HDF5 member {name!r} has field order {stored_names} and units {stored_units}, expected {names} and {units}."
        raise ValueError(msg)
    values = np.asarray(dataset, dtype=np.float64)
    if not np.isfinite(values).all():
        msg = f"Source HDF5 member {name!r} contains non-finite values."
        raise ValueError(msg)
    return values


def _case_constants(handle: h5py.File) -> dict[str, float]:
    """Read case-recorded geometry and gas constants from the source's scientific configuration."""
    config: Mapping[str, Any] = json.loads(cast("h5py.Dataset", handle["provenance/scientific_config_json"])[()])
    fixed = config["scientific_fixed_values"]
    constants = {"Lz": float(config["grid"]["Lz"]), **{name: float(fixed[name]) for name in _FIXED_VALUES}}
    if not all(np.isfinite(value) and value > 0 for value in constants.values()):
        msg = "Source case constants must be finite and positive."
        raise ValueError(msg)
    return constants


def _read_source_balances(path: Path) -> tuple[dict[str, np.ndarray], dict[str, float], str]:
    """Read the global series, constants and recorded template digest of one source the Dataset runtime admitted."""
    profiles = generation.contracts.profiles
    with h5py.File(path, "r") as handle:
        values = _named_array(handle, "global/values", names=tuple(profiles.GLOBAL_FIELD_NAMES), units=tuple(profiles.GLOBAL_FIELD_UNITS))
        constants, template = _case_constants(handle), str(handle.attrs["template_sha256"])
    return {name: np.ascontiguousarray(values[:, index]) for index, name in enumerate(profiles.GLOBAL_FIELD_NAMES)}, constants, template


def iter_transient_reference_cases(
    dataset_id: str,
    *,
    membership: Membership,
    storage_root: Path | str | None = None,
    max_cases: int | None = None,
) -> Iterator[TransientReferenceCase]:
    """
    Yield complete transient reference cases of one membership one at a time.

    Parameters
    ----------
    dataset_id : str
        Published transient Dataset identifier.
    membership : {"train", "validation"}
        Partition role whose cases are yielded.
    storage_root : pathlib.Path or str, optional
        Scientific storage root; defaults to the canonical resolution.
    max_cases : int, optional
        Membership cases to yield, balanced over the materials; all when omitted.

    Yields
    ------
    TransientReferenceCase
        One case with full-resolution states, statics, and COMSOL balances.

    Raises
    ------
    ValueError
        If the membership is not admitted or absent, ``max_cases`` is not
        positive, or a source fails its hash or contract.

    Notes
    -----
    Trajectories come from the canonical-HDF5 Dataset runtime at spatial
    stride one. The COMSOL global series are not part of the Dataset contract;
    they are read from the same source, whose hash the runtime checked at admission.

    """
    factory = datasets.runtime.factory
    contract = datasets.contracts.transient
    case_ids = select_published_cases(_TRANSIENT_TASK_ID, dataset_id, membership, storage_root=storage_root, max_cases=max_cases)
    dataset = factory.create_hdf5_source_dataset(
        factory.DatasetRequest(
            dataset_id=dataset_id,
            dataset_view=_TRANSIENT_TASK_ID,
            case_ids=case_ids,
            transient_sampling=contract.TransientSamplingSpec(mode="trajectory"),
            storage_root=storage_root,
        )
    )
    step = contract.TRANSIENT_STEP_CONTRACT
    state_names = tuple(field.name for field in step.dynamic_state)
    static_names = tuple(field.name for field in step.static_spatial_conditioning)
    scalar_names = tuple(field.name for field in step.scalar_conditioning)
    try:
        by_id = {str(case["package_case_id"]): case for case in dataset.payload["cases"]}
        for case_id in case_ids:
            case = by_id[case_id]
            stored = dataset.read_stored_case(case_id)
            global_series, constants, template = _read_source_balances(dataset.source_root / str(case["source_relative_path"]))
            yield TransientReferenceCase(
                dataset_id=dataset_id,
                case_id=case_id,
                material_family=str(case["material_family"]),
                membership=membership,
                time_hours=stored.state_time,
                stored_interval_h=stored.stored_interval_h,
                states={name: stored.states[:, index] for index, name in enumerate(state_names)},
                static={name: np.asarray(stored.static[index], dtype=np.float64) for index, name in enumerate(static_names)},
                inlet_schedule=stored.schedule,
                scalars={name: float(stored.scalars[index]) for index, name in enumerate(scalar_names)},
                global_series=global_series,
                constants=constants,
                T_amb=stored.T_amb,
                exact_stop_time=stored.exact_stop_time,
                template_sha256=template,
            )
    finally:
        dataset.close()
