"""Lazily materialize physical-unit transient items at chosen model steps from step-independent stored cases.

Responsibilities:
  - Admit one step-independent case index, its selected cases, and the requested model steps with the sampling
    counts and the step coverage of the view
  - Expand the pairs, offset chains, and rollout windows of every selected case and step into item references
  - Materialize one-step pairs, rollout windows, or whole chains with boundary rows from each case's inlet schedule
  - Read one selected stored case whole, and iterate the selected cases once each for the Train scaling fit
  - Apply one validated boundary-preserving spatial view to every spatial field, for a single shard item also another one
  - Collate whole trajectories of one model step to the longest one, with each row's own transition count
  - Own process-local shard mappings

Design principles:
  - One expansion of pairs and chains feeds both the canonical HDF5 and the PT-shard backend
  - Every stored regular state is a pair origin; windows and trajectories never cross offset chains
  - No view loses a requested step; a case shorter than a step takes no part at it, and the view counts such cases
  - The exact stop is stored evidence only: never a pair end, window state, or trajectory state
  - Every item carries the stored next states it ends at, never a reconstruction from increments
  - Time differences come from float64 stored times before the float32 conversion
  - Source HDF5 files are opened and closed per read; opened shards stay mapped for the process lifetime
  - Worker serialization never carries open shard mappings

This module does NOT:
  - Build or publish case indexes or shards
  - Choose model steps, fit normalization, train models, or execute autoregressive model rollouts

Notes:
  Views:
    A runtime opened with ``time_steps_h`` is model-facing: its items follow ``sampling`` at every
    step. Without steps it reads stored cases only and refuses item access. Each step must be a
    whole multiple of the Dataset's stored interval and turn every sampling duration into whole
    model calls. A model-facing view needs at least one item at every step; ``short_cases`` counts per
    step the selected cases that end before one transition of it.
  Item references:
    A reference holds the case, the model step and its stride on the stored clock, the chain offset,
    and the stored positions of its states: two for a one-step pair, ``L + 1`` for ``L`` model calls
    of a window or trajectory, all on one offset chain. The ``zero_offset`` chain view keeps only the
    chain that starts at ``t = 0`` and admits only whole-trajectory sampling.
  Sample identity:
    ``<case>__dt_<step>h__offset_<o>__<first>_<last>`` with the step in hours to six decimals and
    the first and last stored positions, unique across steps, offsets, and starts.

"""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, TypedDict, cast

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from src import common, domain
from src.datasets.contracts import dataset_contracts_grid as grid_contract
from src.datasets.contracts import dataset_contracts_identity as identity
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.datasets.packages import dataset_packages_trajectory as trajectory
from src.datasets.packages import dataset_packages_transient_shards as transient_shards

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

ChainView = Literal["every_offset", "zero_offset"]
CHAIN_VIEWS: Final[tuple[ChainView, ...]] = ("every_offset", "zero_offset")
_TRANSIENT_FIELD_RANK: Final = 4


class TransientTime(TypedDict):
    """Expose the stored times of an item and their float64-derived differences as tensors in hours."""

    t_n: torch.Tensor
    t_n_plus_1: torch.Tensor
    dt: torch.Tensor


class TransientMetadata(TypedDict):
    """Describe one item's case, model step, chain, and stored positions without duplicating time values."""

    dataset_id: str
    dataset_name: str
    sample_id: str
    sample_mode: transient_contract.TransientSampleMode
    rollout_length: int
    simulation_case_id: str
    case_input_id: str
    source_batch_id: str
    source_simulation_profile: str
    material_family: str
    time_step_h: float
    stride: int
    chain_offset: int
    time_index_n: int
    time_index_n_plus_1: int
    stored_state_count: int
    has_exact_stop_state: bool
    t_stop_exact: float
    spatial_stride: int
    canonical_spatial_shape: tuple[int, int]
    effective_spatial_shape: tuple[int, int]


class TransientItem(TypedDict):
    """Expose one unnormalized physical transient item for default collation."""

    state: torch.Tensor
    static: torch.Tensor
    boundary: torch.Tensor
    scalars: torch.Tensor
    time: TransientTime
    next_state: torch.Tensor
    metadata: TransientMetadata


@dataclass(frozen=True, slots=True)
class TransientItemReference:
    """
    Bind one runtime item to its case, model step, offset chain, and stored state positions.

    ``positions`` are ascending stored positions spaced by ``stride``, all on the chain
    ``chain_offset``; the item has ``len(positions) - 1`` model calls.
    """

    case_index: int
    time_step_h: float
    stride: int
    chain_offset: int
    positions: tuple[int, ...]

    @property
    def transitions(self) -> int:
        """Return the model calls of this item."""
        return len(self.positions) - 1


def validate_time_steps(value: object) -> tuple[float, ...]:
    """
    Return one canonical model-step list in hours.

    Raises
    ------
    ValueError
        If the value is not a non-empty tuple of positive finite hours in strictly ascending order.

    """
    if not isinstance(value, tuple) or not value:
        message = f"time_steps_h must be a non-empty tuple of model steps in hours, got {value!r}."
        raise ValueError(message)
    steps = tuple(domain.time_axis.positive_hours(step, label="time_steps_h entry") for step in value)
    if any(later - earlier <= domain.time_axis.TIME_TOLERANCE_H for earlier, later in pairwise(steps)):
        message = f"time_steps_h must hold distinct steps in ascending order, got {value!r}."
        raise ValueError(message)
    return steps


def validate_view(
    sampling: object,
    time_steps_h: object,
    chain_view: object,
) -> tuple[transient_contract.TransientSamplingSpec, tuple[float, ...] | None, ChainView]:
    """
    Validate one transient runtime view: its sampling, optional model steps, and chain view.

    Raises
    ------
    TypeError
        If ``sampling`` is not one validated ``TransientSamplingSpec``.
    ValueError
        If the steps are malformed, a sampling duration is not whole model calls at every step,
        the chain view is unknown, or the zero-offset chain view is requested for anything but
        whole-trajectory sampling at given steps.

    """
    if not isinstance(sampling, transient_contract.TransientSamplingSpec):
        message = "Transient views require one explicit transient_sampling specification."
        raise TypeError(message)
    steps = None if time_steps_h is None else validate_time_steps(time_steps_h)
    for step in steps or ():
        # Every duration must be whole calls at every step, also where no chain or window placement reads it.
        sampling.window_calls(step)
    if chain_view not in CHAIN_VIEWS:
        message = f"chain_view must be one of {list(CHAIN_VIEWS)}, got {chain_view!r}."
        raise ValueError(message)
    if chain_view == "zero_offset" and (sampling.mode != "trajectory" or steps is None):
        message = "The zero-offset chain view selects whole trajectories at given time_steps_h only."
        raise ValueError(message)
    return sampling, steps, cast("ChainView", chain_view)


def expand_item_references(
    case_state_counts: Sequence[tuple[int, int]],
    *,
    stored_interval_h: float,
    sampling: transient_contract.TransientSamplingSpec,
    time_steps_h: Sequence[float],
    chain_view: ChainView,
) -> tuple[TransientItemReference, ...]:
    """
    Return the item references of every case and model step, case by case, then step by step.

    Parameters
    ----------
    case_state_counts : Sequence[tuple[int, int]]
        ``(case_index, stored regular state count)`` of every selected case in Dataset order.
    stored_interval_h : float
        The Dataset's stored interval in hours.
    sampling : TransientSamplingSpec
        One-step pairs at every start, whole chains, or consecutive rollout windows along each chain.
    time_steps_h : Sequence[float]
        Model steps in hours, each a whole multiple of ``stored_interval_h``.
    chain_view : {"every_offset", "zero_offset"}
        Every offset chain, or only the chain starting at ``t = 0``.

    Returns
    -------
    tuple[TransientItemReference, ...]
        Pairs ordered by start, chains by offset and windows by start within their chain; a case
        without a pair at a step contributes nothing at that step.

    """
    references: list[TransientItemReference] = []
    for case_index, count in case_state_counts:
        clock = domain.time_axis.RegularClock(stored_interval_h, count)
        for step in time_steps_h:
            stride = clock.stride(step)
            if sampling.mode == "one_step_transition":
                references.extend(
                    TransientItemReference(case_index, step, stride, int(start) % stride, (int(start), int(start) + stride))
                    for start in clock.pair_starts(step)
                )
                continue
            chains = clock.chains(step)
            calls = sampling.window_calls(step)
            for chain in chains[:1] if chain_view == "zero_offset" else chains:
                positions = tuple(int(position) for position in chain)
                if sampling.mode == "trajectory" or calls is None:
                    references.append(TransientItemReference(case_index, step, stride, positions[0], positions))
                    continue
                references.extend(
                    TransientItemReference(case_index, step, stride, positions[0], positions[start : start + length + 1])
                    for start, length in transient_contract.consecutive_windows(len(positions) - 1, window=calls)
                )
    return tuple(references)


class TransientPhysicalDataset(Dataset[TransientItem]):
    """Expose transient stored cases and, at given model steps, items in unnormalized physical units from canonical HDF5."""

    sampling: transient_contract.TransientSamplingSpec
    time_steps_h: tuple[float, ...] | None
    chain_view: ChainView

    def __init__(
        self,
        index_path: Path | str,
        *,
        sampling: transient_contract.TransientSamplingSpec,
        time_steps_h: tuple[float, ...] | None,
        chain_view: ChainView = "every_offset",
        source_root: Path | str | None = None,
        spatial_stride: int = 1,
        case_ids: Sequence[str] | None = None,
    ) -> None:
        """Validate index and source identities of the selected cases without retaining open HDF5 handles."""
        self._admit_index(
            index_path,
            sampling=sampling,
            time_steps_h=time_steps_h,
            chain_view=chain_view,
            source_root=source_root,
            spatial_stride=spatial_stride,
            case_ids=case_ids,
            storage_backend="canonical_hdf5",
        )
        self._source_paths: dict[int, Path] = {}
        for case_index in self._case_indices:
            case = self.payload["cases"][case_index]
            path = self.source_root / case["source_relative_path"]
            identity.require_admitted_source_bytes(path, case["source_hdf5_sha256"])
            self._source_paths[case_index] = path

    def _admit_index(
        self,
        index_path: Path | str,
        *,
        sampling: transient_contract.TransientSamplingSpec,
        time_steps_h: tuple[float, ...] | None,
        chain_view: ChainView,
        source_root: Path | str | None,
        spatial_stride: int,
        case_ids: Sequence[str] | None,
        storage_backend: str,
    ) -> None:
        """Validate the view and bind the case index, case selection, and item references shared by every backend."""
        self.sampling, self.time_steps_h, self.chain_view = validate_view(sampling, time_steps_h, chain_view)
        self.index_path = Path(index_path).expanduser().resolve()
        self.source_root = common.paths.get_storage_root(storage_root=source_root).expanduser().resolve()
        self.payload = trajectory.load_transient_case_index(self.index_path)
        self.spatial_stride = grid_contract.validate_spatial_stride(spatial_stride)
        self.storage_backend = storage_backend
        self.manifest_binding: identity.ManifestBinding | None = None
        self._spatial_view: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._spatial_representation: grid_contract.SpatialRepresentation | None = None
        index_of = {str(case["package_case_id"]): position for position, case in enumerate(self.payload["cases"])}
        if case_ids is None:
            self._case_indices = tuple(range(len(index_of)))
        else:
            if not set(case_ids) <= set(index_of):
                message = "Transient case selection must hold package case IDs of this Dataset."
                raise ValueError(message)
            self._case_indices = tuple(sorted(index_of[case_id] for case_id in case_ids))
        self._item_references: tuple[TransientItemReference, ...] = ()
        self.short_cases: dict[float, int] = {}
        if self.time_steps_h is None:
            return
        for step in self.time_steps_h:
            try:
                domain.time_axis.step_stride(step, self.stored_interval_h)
            except ValueError as error:
                interval = self.stored_interval_h
                message = f"Model step {step} h is not a whole multiple of the stored interval {interval} h of Dataset {self.dataset_id!r}."
                raise ValueError(message) from error
        self._item_references = expand_item_references(
            [(case_index, self._state_count(case_index)) for case_index in self._case_indices],
            stored_interval_h=self.stored_interval_h,
            sampling=self.sampling,
            time_steps_h=self.time_steps_h,
            chain_view=self.chain_view,
        )
        self._require_step_coverage()

    def _require_step_coverage(self) -> None:
        """
        Refuse a model-facing view that loses a requested step, and count per step the selected cases too short for it.

        A case takes part at every step it has a transition of, so a case that dries within one long step trains and is
        validated at the shorter ones alone.
        """
        covered: dict[float, set[int]] = {step: set() for step in self._require_steps()}
        for reference in self._item_references:
            covered[reference.time_step_h].add(reference.case_index)
        empty = [step for step, cases in covered.items() if not cases]
        if empty:
            message = (
                f"The selected cases {list(self.stored_case_ids)} of Dataset {self.dataset_id!r} form no {self.sampling.mode} item "
                f"at the model steps {empty} h; every model step needs at least one."
            )
            raise ValueError(message)
        self.short_cases = {step: len(self._case_indices) - len(cases) for step, cases in covered.items() if len(cases) < len(self._case_indices)}

    @property
    def dataset_id(self) -> str:
        """Return the immutable package dataset identifier."""
        return str(self.payload["dataset_id"])

    @property
    def configured_regular_horizon(self) -> float:
        """Return the Generation-configured temporal normalization horizon."""
        return float(self.payload["configured_regular_horizon"]["value"])

    @property
    def stored_interval_h(self) -> float:
        """Return the Dataset's stored interval in hours."""
        return float(self.payload["stored_interval_h"])

    @property
    def payload_identity(self) -> dict[str, Any]:
        """Return the step-independent identity the case index states about itself, as bound into splits."""
        return {"index_digest": str(self.payload["index_digest"]), "configured_regular_horizon": dict(self.payload["configured_regular_horizon"])}

    @property
    def stored_case_ids(self) -> tuple[str, ...]:
        """Return the selected package case IDs in Dataset order."""
        return tuple(str(self.payload["cases"][case_index]["package_case_id"]) for case_index in self._case_indices)

    def _state_count(self, case_index: int) -> int:
        """Return the stored regular state count of one indexed case."""
        return int(self.payload["cases"][case_index]["stored_state_count"])

    def _selected_case_index(self, package_case_id: str) -> int:
        """Return the index position of one selected package case."""
        for case_index in self._case_indices:
            if self.payload["cases"][case_index]["package_case_id"] == package_case_id:
                return case_index
        message = f"Transient package case {package_case_id!r} is not selected by this runtime."
        raise ValueError(message)

    def _require_steps(self) -> tuple[float, ...]:
        """Return the model steps of a model-facing view, refusing a stored-case view."""
        if self.time_steps_h is None:
            message = "This transient runtime reads stored cases only; items need a view opened with time_steps_h."
            raise RuntimeError(message)
        return self.time_steps_h

    @property
    def item_references(self) -> tuple[TransientItemReference, ...]:
        """Return the case, step, chain, and stored positions of every item in item order."""
        self._require_steps()
        return self._item_references

    def spatial_view(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return canonical and effective ``(Y, X)`` shapes without reading fields."""
        if self._spatial_view is not None:
            return self._spatial_view
        path = self._source_paths[self._case_indices[0]]
        with h5py.File(path, "r") as handle:
            fields = trajectory.require_hdf5_dataset(handle, "transient/fields")
            if fields.ndim != _TRANSIENT_FIELD_RANK:
                message = f"Transient source spatial tensor rank is invalid: {path}."
                raise trajectory.TransientDataContractError(message)
            canonical = (int(fields.shape[2]), int(fields.shape[3]))
        effective = grid_contract.resolve_spatial_view(canonical, self.spatial_stride)
        self._spatial_view = (canonical, effective)
        return self._spatial_view

    def spatial_representation(self) -> grid_contract.SpatialRepresentation:
        """Return the cached exact canonical-grid index representation."""
        if self._spatial_representation is not None:
            return self._spatial_representation
        canonical, effective = self.spatial_view()
        representation = grid_contract.resolve_spatial_representation(
            canonical,
            self.spatial_stride,
        )
        if representation.represented_shape != effective:
            message = "Transient runtime spatial shape contradicts its exact index representation."
            raise RuntimeError(message)
        self._spatial_representation = representation
        return representation

    def _sample_id(self, reference: TransientItemReference) -> str:
        """Return the item identity unique across steps, offsets, and starts."""
        case_id = self.payload["cases"][reference.case_index]["package_case_id"]
        first, last = reference.positions[0], reference.positions[-1]
        return f"{case_id}__dt_{reference.time_step_h:.6f}h__offset_{reference.chain_offset:04d}__{first:05d}_{last:05d}"

    def __len__(self) -> int:
        """Return the deterministic item count of the model-facing view."""
        return len(self.item_references)

    def item_case_indices(self) -> tuple[int, ...]:
        """Return the package case index of every item."""
        return tuple(reference.case_index for reference in self.item_references)

    def item_unit_keys(self) -> tuple[tuple[float, int], ...]:
        """Return the ``(time_step_h, transition_count)`` key of every item, by which microbatches form."""
        return tuple((reference.time_step_h, reference.transitions) for reference in self.item_references)

    def close(self) -> None:
        """Release process-local runtime resources; the HDF5 runtime holds none between reads."""

    @staticmethod
    def _finite_tensor(
        array: Any,
        *,
        label: str,
        path: Path,
        validate_values: bool = True,
    ) -> torch.Tensor:
        """Return one contiguous float32 tensor, scanning values when required."""
        if isinstance(array, torch.Tensor):
            if (
                array.device.type != "cpu"
                or array.dtype != torch.float32
                or array.is_complex()
                or (validate_values and not bool(torch.isfinite(array).all()))
            ):
                message = f"Transient {label} contains invalid selected tensor values: {path}."
                raise trajectory.TransientDataContractError(message)
            return array if array.is_contiguous() else array.contiguous()
        converted = np.asarray(array, dtype=np.float32)
        if validate_values and not np.isfinite(converted).all():
            message = f"Transient {label} contains non-finite selected values: {path}."
            raise trajectory.TransientDataContractError(message)
        return torch.from_numpy(np.ascontiguousarray(converted))

    def _read_stored_case(self, case_index: int) -> transient_contract.StoredTransientCase:
        """Read one admitted case from its canonical Source HDF5 in the runtime's spatial view."""
        path = self._source_paths[case_index]
        with h5py.File(path, "r") as handle:
            return trajectory.read_stored_transient_case(
                handle,
                path,
                str(self.payload["cases"][case_index]["package_case_id"]),
                spatial_stride=self.spatial_stride,
            )

    def read_stored_case(self, package_case_id: str) -> transient_contract.StoredTransientCase:
        """
        Read every stored regular state, the inlet schedule, and the exact stop of one selected case.

        Raises
        ------
        ValueError
            If the case is not selected by this runtime or its stored payload violates the stored-case contract.

        """
        if not isinstance(package_case_id, str) or not package_case_id:
            message = "package_case_id must be a non-empty string."
            raise ValueError(message)
        return self._read_stored_case(self._selected_case_index(package_case_id))

    def __getitem__(self, index: int) -> TransientItem:
        """Read one case from its Source HDF5 and materialize one item at its stored positions."""
        reference = self.item_references[index]
        stored = self._read_stored_case(reference.case_index)
        positions = list(reference.positions)
        return self._materialize_item(
            reference,
            spatial_stride=self.spatial_stride,
            states=stored.states[positions],
            static=stored.static,
            scalars=stored.scalars,
            times=stored.state_time[positions],
            schedule=stored.schedule,
            T_amb=stored.T_amb,
            source_label=self._source_paths[reference.case_index],
        )

    def _materialize_item(
        self,
        reference: TransientItemReference,
        *,
        spatial_stride: int,
        states: Any,
        static: Any,
        scalars: Any,
        times: np.ndarray,
        schedule: domain.time_axis.PiecewiseLinearSchedule,
        T_amb: float,
        source_label: Path,
        validate_values: bool = True,
    ) -> TransientItem:
        """Build one backend-independent TransientItem from the states at its stored positions on every ``spatial_stride``-th canonical node.

        The ``static`` and ``scalars`` tensors may share memory with the process-local shard cache
        (copying would slow loading); consumers must treat them as read-only and never modify them in place.
        """
        times = np.asarray(times, dtype=np.float64)
        boundary_rows = transient_contract.boundary_rows(schedule, times[:-1], times[1:], T_amb=T_amb)
        tensors = {
            label: self._finite_tensor(value, label=label, path=source_label, validate_values=validate_values)
            for label, value in (
                ("state sequence", states),
                ("boundary conditioning", boundary_rows),
                ("current time", times[:-1]),
                ("next time", times[1:]),
                ("time increment", np.diff(times)),
                ("static conditioning", static),
                ("scalar conditioning", scalars),
            )
        }
        sequence = tensors["state sequence"]
        one_step = self.sampling.mode == "one_step_transition"

        def shaped(tensor: torch.Tensor) -> torch.Tensor:
            return tensor[0] if one_step else tensor

        case = self.payload["cases"][reference.case_index]
        item: TransientItem = {
            "state": sequence[0],
            "static": tensors["static conditioning"],
            "boundary": shaped(tensors["boundary conditioning"]),
            "scalars": tensors["scalar conditioning"],
            "time": {
                "t_n": shaped(tensors["current time"]),
                "t_n_plus_1": shaped(tensors["next time"]),
                "dt": shaped(tensors["time increment"]),
            },
            "next_state": sequence[1] if one_step else sequence[1:],
            "metadata": {
                "dataset_id": str(self.payload["dataset_id"]),
                "dataset_name": str(self.payload["dataset_name"]),
                "sample_id": self._sample_id(reference),
                "sample_mode": self.sampling.mode,
                "rollout_length": reference.transitions,
                "simulation_case_id": str(case["simulation_case_id"]),
                "case_input_id": str(case["case_input_id"]),
                "source_batch_id": str(case["source_batch_id"]),
                "source_simulation_profile": str(case["source_simulation_profile"]),
                "material_family": str(case["material_family"]),
                "time_step_h": reference.time_step_h,
                "stride": reference.stride,
                "chain_offset": reference.chain_offset,
                "time_index_n": reference.positions[0],
                "time_index_n_plus_1": reference.positions[-1],
                "stored_state_count": int(case["stored_state_count"]),
                "has_exact_stop_state": case["irregular_stop_time"] is not None,
                "t_stop_exact": float(case["t_stop_exact"]),
                "spatial_stride": spatial_stride,
                "canonical_spatial_shape": self.spatial_view()[0],
                "effective_spatial_shape": (int(sequence.shape[-2]), int(sequence.shape[-1])),
            },
        }
        return item


class TransientPTShardDataset(TransientPhysicalDataset):
    """Expose the same stored cases and items from validated Dataset-bound PT shards."""

    def __init__(
        self,
        index_path: Path | str,
        *,
        sampling: transient_contract.TransientSamplingSpec,
        time_steps_h: tuple[float, ...] | None,
        chain_view: ChainView = "every_offset",
        source_root: Path | str | None = None,
        spatial_stride: int = 1,
        case_ids: Sequence[str] | None = None,
    ) -> None:
        """Admit shard evidence without opening canonical source HDF5 files."""
        self._admit_index(
            index_path,
            sampling=sampling,
            time_steps_h=time_steps_h,
            chain_view=chain_view,
            source_root=source_root,
            spatial_stride=spatial_stride,
            case_ids=case_ids,
            storage_backend="pt_shards",
        )
        self._process_id: int | None = None
        self._shard_cache: dict[int, dict[str, Any]] = {}
        self._shard_receipt = transient_shards.load_transient_shard_receipt(self.dataset_id, storage_root=self.source_root)
        if self._shard_receipt["index_digest"] != self.payload["index_digest"]:
            message = "Transient PT shard receipt does not bind the selected case index."
            raise trajectory.TransientDataContractError(message)

    def _clear_shard_cache(self) -> None:
        """Release every process-local mmap-backed shard payload reference."""
        self._shard_cache.clear()

    def close(self) -> None:
        """Release process-local shard mappings."""
        self._clear_shard_cache()
        self._process_id = None

    def _ensure_process(self) -> None:
        """Discard inherited shard mappings in another process."""
        process_id = os.getpid()
        if self._process_id != process_id:
            self._clear_shard_cache()
            self._process_id = process_id

    def _load_shard(self, shard_index: int) -> dict[str, Any]:
        """Return one shard admitted by its receipt, keeping it mapped for the life of the process."""
        self._ensure_process()
        cached = self._shard_cache.get(shard_index)
        if cached is not None:
            return cached
        payload = transient_shards.load_transient_shard_payload(
            self.dataset_id,
            shard_index,
            storage_root=self.source_root,
            receipt=self._shard_receipt,
        )
        self._shard_cache[shard_index] = payload
        return payload

    def _shard_index(self, case_index: int) -> int:
        """Return the shard that holds one indexed case."""
        return int(self._shard_receipt["case_locator"][str(self.payload["cases"][case_index]["package_case_id"])]["shard_index"])

    def _admit_spatial_view(self, case_payload: Mapping[str, Any]) -> tuple[tuple[int, int], tuple[int, int]]:
        """Bind one shard case to the configured boundary-preserving view."""
        states = case_payload.get("states")
        if not isinstance(states, torch.Tensor) or states.ndim != _TRANSIENT_FIELD_RANK:
            message = "Transient shard state tensor rank is invalid."
            raise trajectory.TransientDataContractError(message)
        canonical = (int(states.shape[2]), int(states.shape[3]))
        effective = grid_contract.resolve_spatial_view(canonical, self.spatial_stride)
        observed = (canonical, effective)
        if self._spatial_view is not None and self._spatial_view != observed:
            message = "Transient shard cases do not share one canonical spatial view."
            raise trajectory.TransientDataContractError(message)
        self._spatial_view = observed
        return observed

    def _shard_case(self, case_index: int) -> Mapping[str, Any]:
        """Return one admitted shard case payload from its process-local shard mapping."""
        case = self.payload["cases"][case_index]
        location = self._shard_receipt["case_locator"][str(case["package_case_id"])]
        case_payload = self._load_shard(int(location["shard_index"]))["cases"][int(location["case_position"])]
        if case_payload["case_index"] != case_index or case_payload["case_record"] != case:
            message = f"Transient shard case lookup conflicts for {case['package_case_id']!r}."
            raise trajectory.TransientDataContractError(message)
        self._admit_spatial_view(case_payload)
        return case_payload

    def spatial_view(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return canonical and effective ``(Y, X)`` shapes from the first selected case's shard."""
        if self._spatial_view is not None:
            return self._spatial_view
        return self._admit_spatial_view(self._shard_case(self._case_indices[0]))

    def _read_stored_case(self, case_index: int) -> transient_contract.StoredTransientCase:
        """Return one admitted shard case as a stored case in the runtime's spatial view."""
        return transient_shards.stored_case_from_shard(self._shard_case(case_index), spatial_stride=self.spatial_stride)

    def iter_stored_cases(
        self,
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> Iterator[transient_contract.StoredTransientCase]:
        """
        Yield every selected case once as a stored case, shard by shard in canonical order.

        The iteration is independent of the view's sampling and model steps; it is the Train
        scaling fit's input. ``progress_callback(completed_shards, total_shards)`` runs after
        the last case of each shard.

        Raises
        ------
        TransientDataContractError
            If the selected cases revisit a shard out of canonical order.

        """
        shards = [self._shard_index(case_index) for case_index in self._case_indices]
        sequence = [shard for position, shard in enumerate(shards) if position == 0 or shards[position - 1] != shard]
        if len(sequence) != len(set(sequence)):
            message = "Transient stored-case iteration revisits a prior shard out of canonical order."
            raise trajectory.TransientDataContractError(message)
        completed = 0
        for position, case_index in enumerate(self._case_indices):
            yield self._read_stored_case(case_index)
            if position + 1 == len(shards) or shards[position + 1] != shards[position]:
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, len(sequence))

    def __getitem__(self, index: int | tuple[int, int]) -> TransientItem:
        """
        Materialize one item from exactly one whole-case shard at its stored positions.

        ``(index, stride)`` reads the item from the view of that stride of the canonical grid instead of the runtime's own.
        """
        index, stride = index if isinstance(index, tuple) else (index, self.spatial_stride)
        reference = self.item_references[index]
        case_payload = self._shard_case(reference.case_index)
        positions = list(reference.positions)
        fields = transient_shards.spatial_fields(case_payload, stride)
        nodes = case_payload["schedule_nodes"].numpy()
        source_label = transient_shards.transient_shard_directory(self.dataset_id, storage_root=self.source_root) / str(
            self._shard_receipt["shards"][self._shard_index(reference.case_index)]["filename"]
        )
        return self._materialize_item(
            reference,
            spatial_stride=stride,
            states=fields["states"][positions],
            static=fields["static"],
            scalars=case_payload["scalars"],
            times=case_payload["state_time"][positions].numpy(),
            schedule=domain.time_axis.PiecewiseLinearSchedule(nodes[:, 0], nodes[:, 1:]),
            T_amb=float(case_payload["T_amb"]),
            source_label=source_label,
            validate_values=False,
        )

    def __getstate__(self) -> dict[str, Any]:
        """Exclude mmap-backed shard payloads from worker serialization."""
        state = dict(self.__dict__)
        state["_process_id"] = None
        state["_shard_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore one worker-local dataset without inherited shard mappings."""
        self.__dict__.update(state)
        self._process_id = None
        self._shard_cache = {}


def select_transient_cases(
    dataset: TransientPhysicalDataset,
    package_case_ids: Sequence[str],
) -> TransientPhysicalDataset:
    """
    Reconstruct one same-backend runtime restricted to selected package cases.

    The selected runtime keeps the storage backend, sampling, model steps, chain view, source
    root, and spatial stride, and lists its cases in Dataset order. The original runtime remains
    usable when replacement admission fails and is closed after success.

    Raises
    ------
    ValueError
        If an ID is not selected by ``dataset``.

    """
    if not set(package_case_ids) <= set(dataset.stored_case_ids):
        message = "Transient case selection must contain package case IDs available in this runtime."
        raise ValueError(message)
    replacement = type(dataset)(
        dataset.index_path,
        sampling=dataset.sampling,
        time_steps_h=dataset.time_steps_h,
        chain_view=dataset.chain_view,
        source_root=dataset.source_root,
        spatial_stride=dataset.spatial_stride,
        case_ids=package_case_ids,
    )
    replacement.manifest_binding = dataset.manifest_binding
    dataset.close()
    return replacement


def _repeat_last(values: Sequence[torch.Tensor]) -> torch.Tensor:
    """Stack ``[L_i, ...]`` tensors to ``[B, max L_i, ...]``, repeating the last entry of every shorter one."""
    result = values[0].new_empty((len(values), max(map(len, values)), *values[0].shape[1:]))
    for row, value in enumerate(values):
        result[row, : len(value)] = value
        result[row, len(value) :] = value[-1]
    return result


def collate_trajectories(batch: list[TransientItem]) -> dict[str, Any]:
    """
    Collate whole trajectories of one model step, padding the shorter ones at their end to the longest.

    ``transitions`` ``[B]`` counts every row's own transitions. The entries after them continue the row's clock and
    repeat its last state and boundary values: admissible model inputs of one chain, but no evidence.
    """
    stacked = default_collate([{key: value for key, value in item.items() if key not in {"next_state", "boundary", "time"}} for item in batch])
    time = {name: _repeat_last([cast("Mapping[str, torch.Tensor]", item["time"])[name] for item in batch]) for name in ("t_n", "t_n_plus_1", "dt")}
    transitions = torch.tensor([len(item["next_state"]) for item in batch])
    # Float64 times from the row's own end, so a padded step is rounded once like a stored one.
    calls_after_end = torch.arange(1, time["dt"].shape[1] + 1) - transitions[:, None]
    end = time["t_n_plus_1"][:, -1:].double()
    step = torch.tensor([item["metadata"]["time_step_h"] for item in batch], dtype=torch.float64)[:, None]
    for name, calls in (("t_n", calls_after_end - 1), ("t_n_plus_1", calls_after_end)):
        time[name] = torch.where(calls_after_end > 0, (end + calls * step).to(time[name].dtype), time[name])
    return {
        **stacked,
        "next_state": _repeat_last([item["next_state"] for item in batch]),
        "boundary": _repeat_last([item["boundary"] for item in batch]),
        "time": time,
        "transitions": transitions,
    }
