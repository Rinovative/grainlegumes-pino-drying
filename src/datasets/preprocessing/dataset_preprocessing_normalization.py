"""Own the one Train-fitted channel scaling of both tasks: case-equal streaming statistics, persisted state and encodings.

Responsibilities:
  - Accumulate case-equal population moments without retaining Train tensors
  - Fit the steady scaling from Train cases, one case at a time
  - Hold, validate, serialize and digest the one persisted scaling state of both tasks
  - Encode and decode states, increments, static fields, scalars, equilibrium-water inputs, boundary values and steady
    model inputs with the Train scale
  - Nondimensionalize the steady representation by each case's mean prescribed inlet pressure P, alone or with the
    reference permeability of its bed
  - State the preprocessing specification that the shared scaling identity binds

Design principles:
  - Every Train case has weight one in the fit; the values within one case weigh equally
  - The scale of a channel is its population standard deviation sigma, without a floor. A channel that is constant over Train up
    to its float32 rounding carries no information: the fit alone knows its stored level, records sigma as 0, and its scale is 1
  - A boundary value of a state uses that state's mean and scale: steady ``p_in_bc`` on the inlet row the scale of ``p``, the
    transient inlet temperatures (endpoints and step mean) and the ambient temperature the scale of ``T``; the inlet humidity
    ratios (endpoints and step mean) share the fitted ``omega_boundary`` scale. Over the full height ``p_in_bc`` is an input
    with its own statistics
  - A transient scalar or state-derived input is fitted and standardized in the transform its task field names (identity,
    log or logit); the task contract digest binds the transforms, so statistics of other transforms are refused
  - The transient preprocessing names its fit policy, so the scaling identity tells apart scalings fitted under different policies
  - The steady network sees and learns quotients of a per-case reference; the reference is never a model input, every
    steady encode and decode takes it explicitly, and the physical state statistics stay available for metrics and selection
  - The steady preprocessing names its reference and its inlet form, so the scaling identity refuses one fitted with another
  - Increments use the state scale without centering, so exact zeros stay zero
  - Persisted values are device-independent JSON-compatible lists, so digests do not depend on the runtime device
  - The envelope of the scaling service binds the state to its identity; the state repeats it so that its readers can decode alone
  - A state of another schema is refused, never converted

This module does NOT:
  - Choose split membership, load Datasets or construct DataLoaders
  - Read the stored transient Train cases; the transient fit owns that and builds this state
  - Cache, envelope or persist scaling artifacts; the shared scaling service owns that

Notes:
  Steady representation, P the mean of p_in_bc over the domain's inlet mask (domain.physics.brinkman):
    encoded input p_in_bc = (p_in_bc/P - mean_p)/scale_p, encoded state = (y/D - mean)/scale, decoding the exact inverse.
    D is P for p. For u and v it is P with ``data.flow_reference: pressure`` and P kappa_ref/(mu L_y) with
    ``permeability``, which also subtracts log10 kappa_ref from the log10 permeabilities Kxx and Kyy, in float64
    (:meth:`SteadyChannels.quotients`).
    With ``data.inlet_pressure: full_height`` the encoding repeats the inlet row of p_in_bc on every row and mean_p and
    scale_p are those of this field over P. Callers give and get back the Dataset's field, zero above the inlet row.
    The Darcy-Brinkman equations are linear with homogeneous other boundary conditions and outlet gauge 0, so the
    physical (p, u, v) scale exactly with the inlet pressure and the dimensionless fields do not depend on its level.
    In the Darcy limit (u, v) also scale with the permeability; the second reference makes that exact for the network.
  Channel groups:
    - steady_flow: ``state`` (the dimensionless outputs that the encoding standardizes), ``static`` (every input relative to
      the reference, ``p_in_bc`` only over the full height) and ``physical_state`` (the physical outputs, for metrics and
      selection)
    - transient_drying: ``state``, ``static`` (all stored fields, ``p`` also when it is no input), ``scalar`` (the
      selected material scalars or rates, never the isotherm coefficients), ``equilibrium`` (the equilibrium water of a
      state, its two derivatives and, when selected, the distance of the surface water to it), ``omega_boundary``
      (inlet humidity ratio of the schedule at the regular state times) and ``grain_moisture`` (the derived w_gr, used
      only by diagnostics)

"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Final, NamedTuple, cast

import torch

from src import domain
from src.datasets.contracts import dataset_contracts_transient as transient_contract

SCALING_SCHEMA_KIND: Final = "train_channel_scaling"
PREPROCESSING_KIND: Final = domain.tasks.spec.TRAIN_SCALING_KIND
# A Train deviation of at most this multiple of the largest stored magnitude of its channel is rounding, and the channel is constant. In units
# of the float32 epsilon times that magnitude, rounding moves a constant quantity by half a unit each in the stored value, the derived value and
# the persisted mean, by up to 3 in the float32 mean P and by up to 9 in the stored logs of kappa_ref, which the power of ten magnifies: 14 in all.
CONSTANT_TOLERANCE: Final = 16.0 * torch.finfo(torch.float32).eps
# Smallest state-derived value in kg/m^3 whose logarithm is taken; dw_eq/dphi of the six materials stays four decades above it.
STATE_DERIVED_LOG_FLOOR: Final = 1.0e-3
# Largest magnitude of an encoded state-derived input, in Train scales; physical states stay decades below it, diverged ones saturate.
STATE_DERIVED_ENCODED_LIMIT: Final = 1.0e6
STEADY_TASK: Final = "steady_flow"
TRANSIENT_TASK: Final = "transient_drying"
STEADY_BOUNDARY_STATES: Final = MappingProxyType({"p_in_bc": "p"})
# The state reference the steady preprocessing names for each ``data.flow_reference``, so a state of another representation is refused.
STEADY_STATE_REFERENCES: Final = MappingProxyType({"pressure": "mean_inlet_pressure", "permeability": "mean_inlet_pressure_and_permeability"})
# Inputs that hold the log10 permeability, from which the permeability reference takes log10 kappa_ref.
_STEADY_LOG_PERMEABILITIES: Final = frozenset({"Kxx", "Kyy"})
# Each ``data.inlet_pressure``: the prescribed inlet pressure on the inlet row, as the Dataset stores it, or that row repeated on every row.
STEADY_INLET_FORMS: Final = ("inlet_row", "full_height")
_STATE_KEYS: Final = frozenset(
    {
        "schema_kind",
        "task",
        "task_contract_digest",
        "preprocessing",
        "dataset_identity",
        "train_membership_digest",
        "constant_tolerance",
        "train_case_count",
        "spatial_shape",
        "horizon",
        "groups",
    }
)
_SPATIAL_RANKS: Final = frozenset({4, 5})
_SPATIAL_BATCH_RANK: Final = 4
_VECTOR_BATCH_RANK: Final = 2
_UNBATCHED_SPATIAL_RANK: Final = 3
_SPATIAL_AXES: Final = 2
# The transient fit policy the preprocessing names: every regular state and the schedule at the regular times, case-equal.
TRANSIENT_FIT_POLICY: Final = "case_equal_regular_states_schedule_at_regular_times"


def _boundary_sources() -> tuple[str, ...]:
    """Return the statistics source of each transient boundary field: the ``T`` state or the inlet humidity ratio."""
    sources = []
    for field in transient_contract.TRANSIENT_STEP_CONTRACT.step_boundary_conditioning:
        if field.name == "T_amb" or field.name.startswith("T_in_bc_"):
            sources.append("T")
        elif field.name.startswith("omega_in_bc_"):
            sources.append("omega_in_bc")
        else:
            message = f"Transient boundary field {field.name!r} has no Train scaling source."
            raise RuntimeError(message)
    return tuple(sources)


_BOUNDARY_SOURCES: Final = _boundary_sources()
_INLET_PRESSURE: Final = domain.tasks.registry.get_task(STEADY_TASK).input_names.index("p_in_bc")


def expected_groups(task: str, preprocessing: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """
    Return the ordered channel names of every scaling group of one task under its preprocessing specification.

    The transient ones follow the tensorizer's ``model_inputs``; the inlet pressure over the full height is a fitted steady input.
    """
    if task == STEADY_TASK:
        spec = domain.tasks.registry.get_task(STEADY_TASK)
        fitted = preprocessing.get("inlet_pressure") == "full_height"
        return {
            "state": spec.output_names,
            "static": tuple(name for name in spec.input_names if fitted or name not in STEADY_BOUNDARY_STATES),
            "physical_state": spec.output_names,
        }
    if task == TRANSIENT_TASK:
        contract = transient_contract.TRANSIENT_STEP_CONTRACT
        spec = domain.tasks.registry.get_task(TRANSIENT_TASK)
        selection = domain.tasks.transient_drying.ModelInputs.from_mapping((preprocessing.get("tensorizer") or {}).get("model_inputs"))
        selected = [spec.field(name) for name in selection.field_names]
        static = tuple(field.name for field in contract.static_spatial_conditioning)
        return {
            "state": tuple(field.name for field in contract.dynamic_state),
            "static": static,
            "scalar": tuple(field.name for field in selected if field.role == "material" and field.name not in static),
            "equilibrium": tuple(field.name for field in selected if field.role == "state_derived"),
            "omega_boundary": ("omega_in_bc",),
            "grain_moisture": ("w_gr",),
        }
    message = f"Train scaling is defined for {STEADY_TASK!r} and {TRANSIENT_TASK!r}, not {task!r}."
    raise ValueError(message)


def transform_channels(value: torch.Tensor, names: tuple[str, ...], *, dim: int) -> torch.Tensor:
    """
    Return transient input channels in the space in which the Train scaling fits and standardizes them.

    Parameters
    ----------
    value : torch.Tensor
        Physical values with one channel per name on axis ``dim``.
    names : tuple[str, ...]
        Transient task input names, whose representations name their transforms.
    dim : int
        Channel axis.

    Returns
    -------
    torch.Tensor
        Natural logarithm, logit or unchanged value per channel. The logarithm of a state-derived channel takes
        ``STATE_DERIVED_LOG_FLOOR`` for smaller values, which only an extreme predicted temperature reaches; a material
        input outside the domain of its transform turns non-finite, which the fit and the encoder refuse.

    """
    task = domain.tasks.registry.get_task(TRANSIENT_TASK)
    channels = []
    for name, channel in zip(names, value.unbind(dim), strict=True):
        field = task.field(name)
        transform = domain.tasks.spec.TRAIN_TRANSFORMS[field.representation]
        if transform == "log":
            channels.append((channel.clamp_min(STATE_DERIVED_LOG_FLOOR) if field.role == "state_derived" else channel).log())
        else:
            channels.append(channel.logit() if transform == "logit" else channel)
    return torch.stack(channels, dim=dim)


def _finite_float_tensor(value: Any, *, label: str) -> torch.Tensor:
    """Return an isolated finite contiguous real floating tensor."""
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.is_complex():
        message = f"{label} must be one real floating-point tensor."
        raise TypeError(message)
    if not bool(torch.isfinite(value).all().item()):
        message = f"{label} must contain only finite values."
        raise ValueError(message)
    return value.detach().clone().contiguous()


def _concrete_device(value: torch.device | str) -> torch.device:
    """Return one concrete supported runtime device."""
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        message = f"Train scaling requires CPU or CUDA, got {device}."
        raise ValueError(message)
    if device.type == "cuda" and device.index is None:
        message = "Train scaling requires an indexed CUDA device."
        raise ValueError(message)
    return device


def train_item_tensor(item: Mapping[str, Any], name: str) -> torch.Tensor:
    """Return one detached finite contiguous float32 CPU copy of a Train item tensor."""
    value = item.get(name)
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.is_complex():
        message = f"Train item {name} must be one real floating-point tensor."
        raise TypeError(message)
    tensor = value.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    if not bool(torch.isfinite(tensor).all().item()):
        message = f"Train item {name} must contain only finite values."
        raise ValueError(message)
    return tensor


def _steady_reference(inputs: torch.Tensor, kind: Any, *, offset: int = 0) -> torch.Tensor:
    """
    Return the detached steady reference of physical inputs ``[B, C, Y, X]``, refusing a non-positive divisor.

    ``kind`` is the state reference the preprocessing names. Relative to the pressure alone the columns are P for the pressure and P
    for the velocities, ``[B, 2]`` in the dtype of ``inputs``. With the permeability they are P, P kappa_ref/(mu L_y) and the log10
    kappa_ref that is subtracted from the log permeabilities, ``[B, 3]`` in float64.
    """
    names = domain.tasks.registry.get_task(STEADY_TASK).input_names
    with torch.no_grad():
        pressure = domain.physics.brinkman.mean_inlet_pressure(inputs, input_fields=names)
        columns = [pressure, pressure]
        if kind == STEADY_STATE_REFERENCES["permeability"]:
            log10_permeability, velocity_per_pressure = domain.physics.brinkman.permeability_reference(inputs, input_fields=names)
            columns = [pressure, pressure * velocity_per_pressure, log10_permeability]
    reference = torch.stack(columns, dim=1)
    divisors = reference[:, :2]
    invalid = ~(torch.isfinite(divisors) & (divisors > 0)).all(dim=1)
    if bool(invalid.any().item()):
        position = int(invalid.nonzero()[0, 0].item())
        message = (
            f"Steady case {offset + position} has mean prescribed inlet pressure {float(divisors[position, 0])} and velocity divisor "
            f"{float(divisors[position, 1])}; the steady representation divides by them, so both must be finite and positive."
        )
        raise ValueError(message)
    return reference


class SteadyChannels(NamedTuple):
    """
    Hold what a steady reference does to each channel, as ``[B, C, 1, 1]`` views: ``y/state_divisor`` and ``(x - input_offset)/input_divisor``.

    Relative to the pressure alone there is no offset, and no input is shifted. ``full_height`` tells the inlet form of the network's input.
    """

    state_divisor: torch.Tensor
    input_divisor: torch.Tensor
    input_offset: torch.Tensor | None
    full_height: bool

    def quotients(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Return physical inputs in the inlet form and the quotients the network sees: the one transform of the fit, the encoding and the validator.

        The centering is taken in the float64 of the offset, so a centered log carries the rounding of the stored logs alone. The inlet row is
        grid row 0, because every reference requires a y that increases with the row.
        """
        if self.full_height:
            inlet_row = inputs[:, _INLET_PRESSURE, :1]
            inputs = inputs.clone()
            inputs[:, _INLET_PRESSURE] = inlet_row
        centered = inputs if self.input_offset is None else (inputs - self.input_offset).to(inputs.dtype)
        return centered / self.input_divisor

    def physical(self, quotients: torch.Tensor) -> torch.Tensor:
        """Return the physical inputs of :meth:`quotients` as the Dataset stores them, the inlet pressure zero above the inlet row."""
        inputs = quotients * self.input_divisor
        if self.input_offset is not None:
            inputs = (inputs + self.input_offset).to(quotients.dtype)
        if self.full_height:
            inputs[:, _INLET_PRESSURE, 1:] = 0.0
        return inputs


def steady_channels(reference: torch.Tensor, *, inlet_pressure: Any) -> SteadyChannels:
    """
    Return the float32 divisors of a steady reference per channel and, from the third column of one with the permeability, the offset.

    ``inlet_pressure`` is the inlet form the preprocessing names.
    """
    task = domain.tasks.registry.get_task(STEADY_TASK)
    pressure, velocity, *log10_permeability = reference.unbind(dim=1)
    one, zero = torch.ones_like(pressure), torch.zeros_like(pressure)

    def views(channels: Iterable[torch.Tensor]) -> torch.Tensor:
        """Return per-case channel values as one ``[B, C, 1, 1]`` view."""
        return torch.stack(list(channels), dim=1)[..., None, None]

    offset = views(log10_permeability[0] if name in _STEADY_LOG_PERMEABILITIES else zero for name in task.input_names) if log10_permeability else None
    return SteadyChannels(
        state_divisor=views(pressure if name == "p" else velocity for name in task.output_names).float(),
        input_divisor=views(pressure if name in STEADY_BOUNDARY_STATES else one for name in task.input_names).float(),
        input_offset=offset,
        full_height=inlet_pressure == "full_height",
    )


def resolved_deviation(std: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """
    Return Train deviations with an exact 0 for every constant channel, whose values carry no information beyond their float32 rounding.

    Parameters
    ----------
    std : torch.Tensor
        Population standard deviation of every channel.
    level : torch.Tensor
        Largest magnitude of its stored values; for a centered channel that of the values before the centering.

    Returns
    -------
    torch.Tensor
        ``std``, but 0 where it is at most ``CONSTANT_TOLERANCE * level``.

    """
    return torch.where(std <= CONSTANT_TOLERANCE * level, 0.0, std)


class CaseWeightedMoments:
    """
    Stream population moments in which every case weighs one and the values within one case weigh equally.

    Values join the open case through an exact parallel merge; :meth:`close_case` merges the open case's
    mean and population variance into the running moments with weight one. The result equals the mean
    and population variance over all values weighted by ``1 / (cases * values of their case)``. The largest
    stored magnitude of every channel tells a constant channel from an informative one (:func:`resolved_deviation`).
    """

    def __init__(self, channels: int) -> None:
        """Initialize empty float64 channel moments."""
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            message = "Case-weighted moment channels must be a positive integer."
            raise ValueError(message)
        self._channels = channels
        self._case_count = 0
        self._mean = torch.zeros(channels, dtype=torch.float64)
        self._m2 = torch.zeros(channels, dtype=torch.float64)
        self._level = torch.zeros(channels, dtype=torch.float64)
        self._open_count = 0
        self._open_mean = torch.zeros(channels, dtype=torch.float64)
        self._open_m2 = torch.zeros(channels, dtype=torch.float64)

    @property
    def case_count(self) -> int:
        """Return the number of closed cases."""
        return self._case_count

    def update(self, value: torch.Tensor, *, stored: torch.Tensor | None = None) -> None:
        """Merge one finite CPU tensor whose leading axis is channel into the open case; ``stored`` holds the values it was centered from, if any."""
        if value.ndim < 1 or value.shape[0] != self._channels:
            message = f"Case-weighted moments require a leading channel axis of length {self._channels}."
            raise ValueError(message)
        flattened = value.reshape(self._channels, -1).to(dtype=torch.float64)
        chunk_count = int(flattened.shape[1])
        if chunk_count == 0:
            return
        chunk_variance, chunk_mean = torch.var_mean(flattened, dim=1, correction=0)
        total = self._open_count + chunk_count
        delta = chunk_mean - self._open_mean
        self._open_mean = self._open_mean + delta * (chunk_count / total)
        self._open_m2 = self._open_m2 + chunk_variance * chunk_count + delta.square() * (self._open_count * chunk_count / total)
        self._open_count = total
        self._level = torch.maximum(self._level, (value if stored is None else stored).reshape(self._channels, -1).abs().amax(dim=1))

    def close_case(self) -> None:
        """Merge the open case with weight one and start the next case."""
        if self._open_count == 0:
            message = "A case must contribute at least one value before it closes."
            raise ValueError(message)
        case_variance = self._open_m2 / self._open_count
        self._case_count += 1
        delta = self._open_mean - self._mean
        self._mean = self._mean + delta / self._case_count
        self._m2 = self._m2 + case_variance + delta.square() * ((self._case_count - 1) / self._case_count)
        self._open_count = 0
        self._open_mean = torch.zeros(self._channels, dtype=torch.float64)
        self._open_m2 = torch.zeros(self._channels, dtype=torch.float64)

    def statistics(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return float32 case-equal population mean and standard deviation vectors, with the deviation 0 for a constant channel."""
        if self._case_count < 1 or self._open_count:
            message = "Case-weighted statistics require at least one closed case and no open one."
            raise ValueError(message)
        variance = (self._m2 / self._case_count).clamp_min(0.0)
        return self._mean.to(dtype=torch.float32), resolved_deviation(torch.sqrt(variance), self._level).to(dtype=torch.float32)


@dataclass(frozen=True, slots=True)
class ChannelStatistics:
    """Hold the ordered names, Train mean and population standard deviation of one channel group."""

    names: tuple[str, ...]
    mean: torch.Tensor
    std: torch.Tensor

    def __post_init__(self) -> None:
        """Isolate the tensors and require one finite value per name and a non-negative standard deviation."""
        if not isinstance(self.names, tuple) or not self.names or len(set(self.names)) != len(self.names):
            message = "Channel names must be a non-empty tuple of unique names."
            raise ValueError(message)
        if any(not isinstance(name, str) or not name for name in self.names):
            message = "Channel names must be non-empty strings."
            raise ValueError(message)
        mean = _finite_float_tensor(self.mean, label="mean")
        std = _finite_float_tensor(self.std, label="std")
        if tuple(mean.shape) != (len(self.names),) or tuple(std.shape) != (len(self.names),):
            message = f"Channel statistics of {list(self.names)} must have shape ({len(self.names)},)."
            raise ValueError(message)
        if mean.device != std.device or mean.dtype != std.dtype:
            message = "Channel mean and std must share device and dtype."
            raise ValueError(message)
        if not bool((std >= 0).all().item()):
            message = "Channel standard deviations must be non-negative."
            raise ValueError(message)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    @property
    def scale(self) -> torch.Tensor:
        """Return the operational scale: the deviation, or 1 for a constant channel, whose recorded deviation is 0."""
        return torch.where(self.std == 0, 1.0, self.std)

    def to(self, device: torch.device) -> ChannelStatistics:
        """Return the same statistics on one device."""
        return ChannelStatistics(names=self.names, mean=self.mean.to(device=device), std=self.std.to(device=device))

    def as_dict(self) -> dict[str, Any]:
        """Serialize names and CPU values."""
        return {"names": list(self.names), "mean": self.mean.detach().cpu().tolist(), "std": self.std.detach().cpu().tolist()}


def _channel_view(parameter: torch.Tensor, value: torch.Tensor, *, channels: int) -> torch.Tensor:
    """Return one per-channel parameter view for BCHW or BLCHW values."""
    if value.ndim not in _SPATIAL_RANKS or value.shape[-3] != channels:
        message = f"Expected rank-four or rank-five tensor with {channels} channels at axis -3, got {tuple(value.shape)}."
        raise ValueError(message)
    shape = [1] * value.ndim
    shape[-3] = channels
    return parameter.view(*shape)


def _runtime_value(value: Any, *, label: str, device: torch.device, dtype: torch.dtype, require_finite: bool = True) -> torch.Tensor:
    """Require one real runtime tensor on the scaling's device and dtype, finite unless the caller admits IEEE values."""
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.is_complex():
        message = f"{label} must be one real floating-point tensor."
        raise TypeError(message)
    if require_finite and not bool(torch.isfinite(value).all().item()):
        message = f"{label} must contain only finite values."
        raise ValueError(message)
    if value.device != device or value.dtype != dtype:
        message = f"{label} must use scaling device/dtype {device}/{dtype}, got {value.device}/{value.dtype}."
        raise ValueError(message)
    return value


def _positive_shape(value: Any, *, label: str) -> tuple[int, int]:
    """Return one exact positive ``(Y, X)`` shape."""
    if (
        not isinstance(value, tuple)
        or len(value) != _SPATIAL_AXES
        or any(isinstance(axis, bool) or not isinstance(axis, int) or axis < 1 for axis in value)
    ):
        message = f"{label} must be one exact (Y, X) tuple of positive integers."
        raise ValueError(message)
    return value


@dataclass(frozen=True, slots=True)
class TrainScaling:
    """
    Persist the Train-only channel scaling of one run, the same way for both tasks.

    All tensors share one device and dtype. The serialized state always holds
    device-independent JSON-compatible CPU values, so its digest does not change
    when a runtime copy moves between supported devices.
    """

    task: str
    task_contract_digest: str
    preprocessing: Mapping[str, Any]
    dataset_identity: Mapping[str, Any]
    train_membership_digest: str
    train_case_count: int
    spatial_shape: tuple[int, int]
    groups: Mapping[str, ChannelStatistics]
    horizon: float | None = None

    def __post_init__(self) -> None:
        """Isolate the mappings and refuse another task contract, grid or channel groups than the preprocessing names."""
        if self.task_contract_digest != domain.tasks.registry.get_task(self.task).contract_digest:
            message = f"Scaling task contract does not match {self.task}."
            raise ValueError(message)
        view = self.preprocessing["spatial_view"]
        if (view["effective_ny"], view["effective_nx"]) != self.spatial_shape:
            message = "Scaling spatial_shape does not match the effective grid of its preprocessing spatial view."
            raise ValueError(message)
        expected = expected_groups(self.task, self.preprocessing)
        observed = {name: statistics.names for name, statistics in self.groups.items()}
        if observed != expected:
            message = f"Scaling groups {observed} do not match the {self.task} channel groups {expected}."
            raise ValueError(message)
        object.__setattr__(self, "preprocessing", MappingProxyType(copy.deepcopy(dict(self.preprocessing))))
        object.__setattr__(self, "dataset_identity", MappingProxyType(copy.deepcopy(dict(self.dataset_identity))))
        object.__setattr__(self, "groups", MappingProxyType({name: self.groups[name] for name in expected}))

    @property
    def device(self) -> torch.device:
        """Return the shared runtime tensor device."""
        return self.groups["state"].mean.device

    @property
    def dtype(self) -> torch.dtype:
        """Return the shared runtime tensor dtype."""
        return self.groups["state"].mean.dtype

    @property
    def state_scale(self) -> torch.Tensor:
        """Return the scale of the encoded states (steady: dimensionless) that the data loss and decoding use."""
        return self.groups["state"].scale

    @property
    def physical_state(self) -> ChannelStatistics:
        """Return the Train statistics of the physical states, whose scale metric normalization and checkpoint selection divide by."""
        return self.groups["physical_state"] if self.task == STEADY_TASK else self.groups["state"]

    @property
    def regular_horizon(self) -> float:
        """Return the configured regular time horizon of the transient scaling."""
        if self.horizon is None:
            message = f"The {self.task} scaling carries no time horizon."
            raise ValueError(message)
        return self.horizon

    def group(self, name: str) -> ChannelStatistics:
        """Return one channel group of this task."""
        try:
            return self.groups[name]
        except KeyError as error:
            message = f"The {self.task} scaling has no {name!r} group."
            raise ValueError(message) from error

    @property
    def digest(self) -> str:
        """Return the device-independent SHA-256 of all persisted evidence."""
        encoded = json.dumps(self.state_dict(), ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def state_dict(self) -> dict[str, Any]:
        """Serialize exact identity and detached CPU statistics."""
        return {
            "schema_kind": SCALING_SCHEMA_KIND,
            "task": self.task,
            "task_contract_digest": self.task_contract_digest,
            "preprocessing": copy.deepcopy(dict(self.preprocessing)),
            "dataset_identity": copy.deepcopy(dict(self.dataset_identity)),
            "train_membership_digest": self.train_membership_digest,
            "constant_tolerance": CONSTANT_TOLERANCE,
            "train_case_count": self.train_case_count,
            "spatial_shape": list(self.spatial_shape),
            "horizon": self.horizon,
            "groups": {name: statistics.as_dict() for name, statistics in self.groups.items()},
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> TrainScaling:
        """
        Rebuild the scaling from one JSON-compatible state, whose identity its envelope binds.

        Raises
        ------
        ValueError
            If the state is not of the current ``train_channel_scaling`` schema and constant-channel tolerance, or its
            task contract, grid or channel groups disagree.

        """
        if set(state) != _STATE_KEYS or state["schema_kind"] != SCALING_SCHEMA_KIND or state["constant_tolerance"] != CONSTANT_TOLERANCE:
            message = f"Scaling state does not match the current {SCALING_SCHEMA_KIND!r} schema."
            raise ValueError(message)
        return cls(
            task=state["task"],
            task_contract_digest=state["task_contract_digest"],
            preprocessing=state["preprocessing"],
            dataset_identity=state["dataset_identity"],
            train_membership_digest=state["train_membership_digest"],
            train_case_count=state["train_case_count"],
            spatial_shape=tuple(state["spatial_shape"]),
            horizon=state["horizon"],
            groups={
                name: ChannelStatistics(
                    names=tuple(value["names"]),
                    mean=torch.as_tensor(value["mean"], dtype=torch.float32),
                    std=torch.as_tensor(value["std"], dtype=torch.float32),
                )
                for name, value in state["groups"].items()
            },
        )

    def to(self, device: torch.device | str) -> TrainScaling:
        """Return an equivalent runtime scaling on one concrete device."""
        target = _concrete_device(device)
        return replace(self, groups={name: statistics.to(target) for name, statistics in self.groups.items()})

    def assess_spatial_compatibility(self, evaluation_shape: tuple[int, int]) -> dict[str, Any]:
        """Describe exact or broadcast-safe use on one evaluation grid."""
        shape = _positive_shape(evaluation_shape, label="evaluation_shape")
        decision = "SUPPORTED_EXACTLY" if shape == self.spatial_shape else "SUPPORTED_WITH_CONTRACT"
        return {
            "decision": decision,
            "training_shape": list(self.spatial_shape),
            "evaluation_shape": list(shape),
            "statistics_scope": "channelwise_pointwise_broadcastable",
            "shape_specific_values": [],
            "fitted_statistics_mutated": False,
            "reason": (
                "Evaluation shape equals the admitted Training shape."
                if decision == "SUPPORTED_EXACTLY"
                else "All admitted fitted statistics are channel vectors and broadcast pointwise without spatial interpolation."
            ),
        }

    def _value(self, value: Any, *, label: str, require_finite: bool = True) -> torch.Tensor:
        """Admit one runtime tensor on this scaling's device and dtype."""
        return _runtime_value(value, label=label, device=self.device, dtype=self.dtype, require_finite=require_finite)

    def state_reference(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Return the per-case reference of physical steady model inputs ``[B, C, Y, X]``, by the state reference the preprocessing names.

        ``[B, 2]`` holds the mean prescribed inlet pressure P and the velocity divisor; with the permeability ``[B, 3]`` adds the log10
        reference permeability and is float64. Every steady encode and decode of the same cases takes it.

        Raises
        ------
        ValueError
            For the transient task, or if a divisor of a case is not finite and positive (naming its batch position).

        """
        if self.task != STEADY_TASK:
            message = f"Only the steady representation has a per-case state reference, not {self.task}."
            raise ValueError(message)
        return _steady_reference(self._value(inputs, label="physical model inputs"), self.preprocessing["state_reference"])

    def _per_case(self, reference: torch.Tensor | None, value: torch.Tensor) -> SteadyChannels | None:
        """Return the channel views of the steady reference of BCHW values; the transient encoding takes none."""
        if self.task != STEADY_TASK:
            if reference is not None:
                message = "The transient encoding takes no per-case reference; only the steady representation divides by one."
                raise ValueError(message)
            return None
        if reference is None:
            message = "The steady encoding requires the per-case reference (state_reference of the physical inputs)."
            raise ValueError(message)
        centered = self.preprocessing["state_reference"] == STEADY_STATE_REFERENCES["permeability"]
        tensor = _runtime_value(reference, label="steady reference", device=self.device, dtype=torch.float64 if centered else self.dtype)
        expected = (value.shape[0], 3 if centered else 2)
        if value.ndim != _SPATIAL_BATCH_RANK or tuple(tensor.shape) != expected or not bool((tensor[:, :2] > 0).all().item()):
            message = (
                f"The steady reference of BCHW values holds two positive divisors per case and, with the permeability, an offset: "
                f"{expected}, got {tuple(tensor.shape)}."
            )
            raise ValueError(message)
        return steady_channels(tensor, inlet_pressure=self.preprocessing["inlet_pressure"])

    def encode_state(self, value: torch.Tensor, *, reference: torch.Tensor | None = None) -> torch.Tensor:
        """Standardize physical state channels of a BCHW or BLCHW tensor; steady states are divided by ``reference`` first."""
        tensor = self._value(value, label="state")
        per_case = self._per_case(reference, tensor)
        if per_case is not None:
            tensor = tensor / per_case.state_divisor
        state = self.groups["state"]
        channels = len(state.names)
        return (tensor - _channel_view(state.mean, tensor, channels=channels)) / _channel_view(state.scale, tensor, channels=channels)

    def decode_state(self, value: torch.Tensor, *, reference: torch.Tensor | None = None) -> torch.Tensor:
        """Return physical states from standardized ones, steady ones times ``reference``; non-finite outputs pass through."""
        tensor = self._value(value, label="standardized state", require_finite=False)
        per_case = self._per_case(reference, tensor)
        state = self.groups["state"]
        channels = len(state.names)
        decoded = tensor * _channel_view(state.scale, tensor, channels=channels) + _channel_view(state.mean, tensor, channels=channels)
        return decoded if per_case is None else decoded * per_case.state_divisor

    def encode_delta(self, value: torch.Tensor) -> torch.Tensor:
        """Scale increments with the state scale without centering, so exact zeros stay zero."""
        tensor = self._value(value, label="increment")
        return tensor / _channel_view(self.state_scale, tensor, channels=len(self.groups["state"].names))

    def decode_delta(self, value: torch.Tensor) -> torch.Tensor:
        """Return physical increments from scaled ones; non-finite outputs pass through like those of :meth:`decode_state`."""
        tensor = self._value(value, label="scaled increment", require_finite=False)
        return tensor * _channel_view(self.state_scale, tensor, channels=len(self.groups["state"].names))

    def encode_static(self, value: torch.Tensor) -> torch.Tensor:
        """Standardize static spatial channels of shape ``[B, C, Y, X]``."""
        tensor = self._value(value, label="static conditioning")
        static = self.groups["static"]
        if tensor.ndim != _SPATIAL_BATCH_RANK:
            message = f"Static conditioning must have shape [B,{len(static.names)},Y,X]."
            raise ValueError(message)
        channels = len(static.names)
        return (tensor - _channel_view(static.mean, tensor, channels=channels)) / _channel_view(static.scale, tensor, channels=channels)

    def encode_scalars(self, value: torch.Tensor) -> torch.Tensor:
        """Standardize the physical material inputs ``[B, G]`` of the ``scalar`` group, each in its transform."""
        tensor = self._value(value, label="scalar conditioning")
        scalar = self.group("scalar")
        channels = len(scalar.names)
        if tensor.ndim != _VECTOR_BATCH_RANK or tensor.shape[1] != channels:
            message = f"Scalar conditioning must have shape [B,{channels}]."
            raise ValueError(message)
        transformed = self._value(transform_channels(tensor, scalar.names, dim=-1), label="transformed scalar conditioning")
        return (transformed - scalar.mean.view(1, -1)) / scalar.scale.view(1, -1)

    def encode_equilibrium(self, value: torch.Tensor) -> torch.Tensor:
        """
        Standardize the equilibrium-water inputs ``[B, C, Y, X]`` of the current state, each in its transform.

        The result saturates at ``STATE_DERIVED_ENCODED_LIMIT``, so it is finite for every finite state: also where the
        physical value of a diverged one overflowed to infinity and where its division by a small Train scale would.
        """
        tensor = self._value(value, label="equilibrium-water inputs", require_finite=False)
        group = self.group("equilibrium")
        channels = len(group.names)
        transformed = transform_channels(tensor, group.names, dim=-3)
        encoded = (transformed - _channel_view(group.mean, tensor, channels=channels)) / _channel_view(group.scale, tensor, channels=channels)
        return encoded.clamp(-STATE_DERIVED_ENCODED_LIMIT, STATE_DERIVED_ENCODED_LIMIT)

    def encode_boundary(self, value: torch.Tensor) -> torch.Tensor:
        """
        Standardize transient step boundary rows ``[B, 7]`` in contract order.

        Inlet temperatures (both endpoints and the step mean) and the ambient temperature share the Train
        state mean and scale of ``T``; inlet humidity ratios (both endpoints and the step mean) share the
        fitted ``omega_boundary`` mean and scale.
        """
        tensor = self._value(value, label="boundary conditioning")
        if tensor.ndim != _VECTOR_BATCH_RANK or tensor.shape[1] != len(_BOUNDARY_SOURCES):
            message = f"Boundary conditioning must have shape [B,{len(_BOUNDARY_SOURCES)}]."
            raise ValueError(message)
        state, omega = self.groups["state"], self.group("omega_boundary")
        temperature = state.names.index("T")
        sources = {"T": (state.mean[temperature], state.scale[temperature]), "omega_in_bc": (omega.mean[0], omega.scale[0])}
        mean = torch.stack([sources[source][0] for source in _BOUNDARY_SOURCES])
        scale = torch.stack([sources[source][1] for source in _BOUNDARY_SOURCES])
        return (tensor - mean.view(1, -1)) / scale.view(1, -1)

    def input_affine(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the per-input mean and scale of the steady model inputs, a boundary input (divided by P) without fitted ones taking its state's."""
        if self.task != STEADY_TASK:
            message = "Model-input encoding applies to steady_flow; the transient tensorizer assembles its inputs."
            raise ValueError(message)
        static, state = self.groups["static"], self.groups["state"]
        means: list[torch.Tensor] = []
        scales: list[torch.Tensor] = []
        for name in domain.tasks.registry.get_task(STEADY_TASK).input_names:
            source, channel = (static, name) if name in static.names else (state, STEADY_BOUNDARY_STATES[name])
            index = source.names.index(channel)
            means.append(source.mean[index])
            scales.append(source.scale[index])
        return torch.stack(means), torch.stack(scales)

    def encode_inputs(self, value: torch.Tensor, *, reference: torch.Tensor | None = None) -> torch.Tensor:
        """
        Standardize steady model inputs ``[B, C, Y, X]``, given as the Dataset stores them, relative to ``reference``.

        ``p_in_bc/P`` uses the mean and scale of ``p/P`` on the inlet row and its own over the full height.
        """
        tensor = self._value(value, label="model inputs")
        mean, scale = self.input_affine()
        tensor = cast("SteadyChannels", self._per_case(reference, tensor)).quotients(tensor)
        return (tensor - _channel_view(mean, tensor, channels=mean.numel())) / _channel_view(scale, tensor, channels=scale.numel())

    def decode_inputs(self, value: torch.Tensor, *, reference: torch.Tensor | None = None) -> torch.Tensor:
        """Return physical steady model inputs from standardized ones, the exact inverse of :meth:`encode_inputs`."""
        tensor = self._value(value, label="standardized model inputs")
        mean, scale = self.input_affine()
        decoded = tensor * _channel_view(scale, tensor, channels=scale.numel()) + _channel_view(mean, tensor, channels=mean.numel())
        return cast("SteadyChannels", self._per_case(reference, tensor)).physical(decoded)


def preprocessing_spec(
    task: str,
    *,
    spatial_view: Mapping[str, int],
    tensorizer: Mapping[str, Any] | None = None,
    flow_reference: str | None = None,
    inlet_pressure: str | None = None,
) -> dict[str, Any]:
    """
    Return the preprocessing specification that the shared scaling identity binds.

    Parameters
    ----------
    task : str
        Task identifier.
    spatial_view : Mapping[str, int]
        Canonical and effective grid evidence of the configured ``data.spatial_stride``.
    tensorizer : Mapping[str, Any] | None, optional
        The transient tensorizer identity; required for the transient task and refused for steady flow.
    flow_reference : str | None, optional
        ``data.flow_reference``, a key of ``STEADY_STATE_REFERENCES``; required for steady flow and refused for the transient task.
    inlet_pressure : str | None, optional
        ``data.inlet_pressure``, one of ``STEADY_INLET_FORMS``; required and refused like ``flow_reference``.

    """
    if (task == TRANSIENT_TASK) != (tensorizer is not None):
        message = "A tensorizer identity belongs to the transient preprocessing specification only."
        raise ValueError(message)
    if flow_reference not in (STEADY_STATE_REFERENCES if task == STEADY_TASK else (None,)):
        message = f"Steady preprocessing names one flow reference of {list(STEADY_STATE_REFERENCES)}, {TRANSIENT_TASK} none; got {flow_reference!r}."
        raise ValueError(message)
    if inlet_pressure not in (STEADY_INLET_FORMS if task == STEADY_TASK else (None,)):
        message = f"Steady preprocessing names one inlet form of {list(STEADY_INLET_FORMS)}, {TRANSIENT_TASK} none; got {inlet_pressure!r}."
        raise ValueError(message)
    spec: dict[str, Any] = {"kind": PREPROCESSING_KIND, "spatial_view": dict(spatial_view)}
    if flow_reference is not None:
        spec |= {"state_reference": STEADY_STATE_REFERENCES[flow_reference], "inlet_pressure": inlet_pressure}
    if tensorizer is not None:
        spec |= {"tensorizer": dict(tensorizer), "fit_policy": TRANSIENT_FIT_POLICY}
    expected_groups(task, spec)
    return spec


def build_scaling(
    task: str,
    *,
    preprocessing: Mapping[str, Any],
    dataset_identity: Mapping[str, Any],
    train_membership_digest: str,
    spatial_shape: tuple[int, int],
    moments: Mapping[str, CaseWeightedMoments],
    horizon: float | None = None,
) -> TrainScaling:
    """Assemble one scaling from the finished case-weighted moments of every group of the task."""
    names = expected_groups(task, preprocessing)
    counts = {moment.case_count for moment in moments.values()}
    if set(moments) != set(names) or len(counts) != 1:
        message = f"Scaling fit must close the same cases in every group of {task}: {sorted(names)}."
        raise ValueError(message)
    groups = {}
    for name, channels in names.items():
        mean, std = moments[name].statistics()
        groups[name] = ChannelStatistics(names=channels, mean=mean, std=std)
    return TrainScaling(
        task=task,
        task_contract_digest=domain.tasks.registry.get_task(task).contract_digest,
        preprocessing=preprocessing,
        dataset_identity=dataset_identity,
        train_membership_digest=train_membership_digest,
        train_case_count=counts.pop(),
        spatial_shape=spatial_shape,
        groups=groups,
        horizon=horizon,
    )


def fit_steady_scaling(
    items: Iterable[Mapping[str, Any]],
    *,
    preprocessing: Mapping[str, Any],
    dataset_identity: Mapping[str, Any],
    train_membership_digest: str,
) -> TrainScaling:
    """
    Fit the steady scaling from Train items, each one complete case, without concatenating them.

    Every item holds inputs ``x`` ``[C_in, Y, X]`` and outputs ``y`` ``[C_out, Y, X]`` of one case, so
    every case weighs one. The ``state`` and ``static`` moments are fitted on the quotients of the state
    reference the preprocessing names, the ``physical_state`` moments on ``y``. ``p_in_bc`` on the inlet row is not
    fitted, ``p_in_bc/P`` is encoded with the dimensionless state scale of ``p``; over the full height it is a
    ``static`` channel, fitted in that form.
    """
    task = domain.tasks.registry.get_task(STEADY_TASK)
    names = expected_groups(STEADY_TASK, preprocessing)
    static_indices = [task.input_names.index(name) for name in names["static"]]
    moments = {name: CaseWeightedMoments(len(channels)) for name, channels in names.items()}
    spatial_shape: tuple[int, int] | None = None
    for position, item in enumerate(items):
        if not isinstance(item, Mapping):
            message = "Steady scaling items must be mappings."
            raise TypeError(message)
        inputs, outputs = train_item_tensor(item, "x"), train_item_tensor(item, "y")
        if inputs.ndim != _UNBATCHED_SPATIAL_RANK or outputs.ndim != _UNBATCHED_SPATIAL_RANK:
            message = "Steady scaling items must be unbatched [C, Y, X] tensors."
            raise ValueError(message)
        shape = (int(inputs.shape[1]), int(inputs.shape[2]))
        if inputs.shape[0] != task.in_channels or tuple(outputs.shape) != (task.out_channels, *shape) or spatial_shape not in {None, shape}:
            message = "Steady scaling items must share one grid and carry the task's input and output channels."
            raise ValueError(message)
        spatial_shape = shape
        reference = _steady_reference(inputs[None], preprocessing.get("state_reference"), offset=position)
        per_case = steady_channels(reference, inlet_pressure=preprocessing.get("inlet_pressure"))
        # A centered log permeability is as coarse as its stored absolute value.
        stored = (inputs[None] / per_case.input_divisor)[0, static_indices]
        moments["static"].update(per_case.quotients(inputs[None])[0, static_indices], stored=stored)
        moments["state"].update(outputs / per_case.state_divisor[0])
        moments["physical_state"].update(outputs)
        for moment in moments.values():
            moment.close_case()
    if spatial_shape is None:
        message = "Steady scaling fit requires at least one Train case."
        raise ValueError(message)
    return build_scaling(
        STEADY_TASK,
        preprocessing=preprocessing,
        dataset_identity=dataset_identity,
        train_membership_digest=train_membership_digest,
        spatial_shape=spatial_shape,
        moments=moments,
    )
