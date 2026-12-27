"""Construct FNO, UNO, and capability-gated RNO and U-RNO models from resolved experiment configs.

Responsibilities:
  - Build FNO models from channel, mode and layer settings
  - Build UNO models with configured mode schedules and the project-owned spectral layer
  - Build neuraloperator RNO models with the project-owned tanh-candidate cell when the installed dependency exposes the RNO
  - Build U-RNO models: the configured UNO with gated memory on the layers that stay on its coarsest grid
  - State which model kinds carry a hidden state, the one property that rollouts, sampling and inference ask
  - Declare the maintained neuraloperator UNO resampling semantics
  - Validate the model parameters once, for config admission, and the spectral modes against a concrete grid
  - Resolve semantic model identifiers from strict registries

Design principles:
  - Neuraloperator provides the architecture implementations
  - Parameter passing stays explicit and traceable
  - Semantic identifiers remain independent of implementation class names
  - Device placement happens only when requested by the caller

This module does NOT:
  - Implement FNO, UNO, or RNO architectures. ``neuraloperator`` supplies them; only the RNO cell variant lives in ``learning_models_rno_cell``,
    the U-RNO forward pass in ``learning_models_urno`` and the spectral layer of the U-shaped kinds in ``learning_models_spectral``
  - Orchestrate training. ``learning.training.loop`` owns execution
  - Derive task channels or axes. Task contracts and config resolution own them
"""

from __future__ import annotations

import copy
import importlib
import io
import itertools
import math
import operator
import sys
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import torch
    from neuralop.models import FNO, UNO

_SKIP_CONNECTIONS: Final = ("linear", "identity", "soft-gating")
_UNO_LAYERS_5 = 5
_UNO_LAYERS_7 = 7
_MIN_UNO_MODE = 8
_FNO_MODE_DIMENSIONS = 2
_UNO_SPATIAL_DIMENSIONS = 2
# Halving, keeping and doubling an axis multiply without rounding, so the products and the coarsest grid of a schedule are exact.
_UNO_SCALING_FACTORS: Final = (0.5, 1.0, 2.0)
_UNO_COARSENING_HALVINGS: Final = {2: 1, 4: 2, 8: 3}
_UNO_DEFAULT_COARSENING: Final = {_UNO_LAYERS_5: 2, _UNO_LAYERS_7: 4}
# The block normalizations the plan compares, passed to neuraloperator, which gives ``group_norm`` one group.
_BLOCK_NORMS: Final = (None, "group_norm")
# Kinds built from the U-NO parameters: layer-wise [y, x] scalings, modes_y and modes_x with a mode ratio, bicubic resampling.
UNO_SCHEDULE_KINDS: Final = frozenset({"uno", "urno"})


def coarsened_uno_scalings(n_layers: int, coarsening: int) -> list[list[float]]:
    """
    Return the symmetric UNO schedule whose coarsest grid has 1/``coarsening`` (2, 4 or 8) of the resolution on both axes.

    As many layers halve the grid as double it back, the doublings last. The layers between them stay on the coarsest grid,
    where the U-RNO keeps its memory, except that the first layer stays on the input grid when at least two are left. A
    depth that leaves none between them raises ``ValueError``.
    """
    halvings = _UNO_COARSENING_HALVINGS.get(coarsening, n_layers)
    staying = n_layers - 2 * halvings
    if n_layers not in _UNO_DEFAULT_COARSENING or staying < 1:
        msg = f"No UNO schedule reaches coarsening {coarsening} with {n_layers} layers: use 2, 4 or 8, and 8 only with {_UNO_LAYERS_7} layers."
        raise ValueError(msg)
    leading = min(1, staying - 1)
    factors = [1.0] * leading + [0.5] * halvings + [1.0] * (staying - leading) + [2.0] * halvings
    return [[factor, factor] for factor in factors]


def resolve_uno_scalings(
    n_layers: int,
    uno_scalings: list[list[float]] | None,
) -> list[list[float]]:
    """Return validated explicit or layer-derived UNO spatial scalings: 0.5, 1 or 2 per layer and axis, multiplying to 1 on each axis."""
    if not isinstance(n_layers, int) or n_layers not in _UNO_DEFAULT_COARSENING:
        msg = f"UNO supports exactly {_UNO_LAYERS_5} or {_UNO_LAYERS_7} layers, got {n_layers!r}."
        raise ValueError(msg)

    selected = coarsened_uno_scalings(n_layers, _UNO_DEFAULT_COARSENING[n_layers]) if uno_scalings is None else uno_scalings
    if len(selected) != n_layers:
        msg = f"uno_scalings length must match n_layers={n_layers}, got {len(selected)}."
        raise ValueError(msg)

    resolved: list[list[float]] = []
    for index, pair in enumerate(selected):
        if not isinstance(pair, (list, tuple)) or len(pair) != _UNO_SPATIAL_DIMENSIONS:
            msg = f"uno_scalings[{index}] must contain exactly two spatial scaling values, got {pair!r}."
            raise ValueError(msg)
        values: list[float] = []
        for axis, value in zip(("y", "x"), pair, strict=True):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                msg = f"uno_scalings[{index}][{axis}] must be one of {list(_UNO_SCALING_FACTORS)}, got {value!r}."
                raise TypeError(msg)
            numeric = float(value)
            if numeric not in _UNO_SCALING_FACTORS:
                msg = f"uno_scalings[{index}][{axis}] must be one of {list(_UNO_SCALING_FACTORS)}, got {value!r}."
                raise ValueError(msg)
            values.append(numeric)
        resolved.append(values)
    # The last layer lands on the input grid, which every loss and rollout step compares with, only when the scalings cancel out.
    cumulative = [math.prod(axis) for axis in zip(*resolved, strict=True)]
    if cumulative != [1.0, 1.0]:
        msg = f"uno_scalings must multiply to 1 on each axis, so that the output keeps the input grid, got [y, x] products {cumulative}."
        raise ValueError(msg)
    return resolved


def resolve_urno_recurrent_layers(n_layers: int, uno_scalings: list[list[float]] | None) -> tuple[int, ...]:
    """
    Return the layers that carry a hidden state in a U-RNO: those that stay on the coarsest grid of the UNO schedule.

    The layer that downsamples onto the coarsest grid and the one that leaves it stay feed-forward. A schedule that
    never coarsens or only passes through its coarsest grid has no such bottleneck and raises ``ValueError``.
    """
    scalings = resolve_uno_scalings(n_layers, uno_scalings)
    areas = list(itertools.accumulate((y * x for y, x in scalings), operator.mul))
    coarsest = min(areas)  # at most 1, the input grid the schedule returns to
    layers = tuple(index for index, (pair, area) in enumerate(zip(scalings, areas, strict=True)) if pair == [1.0, 1.0] and area == coarsest)
    if coarsest == 1.0 or not layers:
        msg = f"U-RNO needs a schedule that coarsens and keeps at least one layer on its coarsest grid, got {scalings}."
        raise ValueError(msg)
    return layers


def build_fno(
    in_channels: int,
    out_channels: int,
    n_modes: list[int] | tuple[int, int],
    hidden_channels: int,
    n_layers: int,
    positional_embedding: str | None,
    domain_padding: float | None,
    lifting_channel_ratio: float = 2,
    projection_channel_ratio: float = 2,
    fno_skip: str = "linear",
    channel_mlp_skip: str = "soft-gating",
    channel_mlp_expansion: float = 0.5,
    norm: str | None = None,
    implementation: str = "factorized",
    device: torch.device | str | None = None,
) -> FNO:
    """
    Build a Fourier Neural Operator (FNO) model.

    Parameters
    ----------
    in_channels : int
        Number of input channels
    out_channels : int
        Number of output channels
    n_modes : list[int] | tuple[int, ...]
        Number of Fourier modes for each spatial dimension
    hidden_channels : int
        Number of hidden channels
    n_layers : int
        Number of Fourier layers
    positional_embedding : str | None
        Neuraloperator positional embedding; ``None`` disables it
    domain_padding : float | None
        Symmetric zero padding per side as a fraction of the lifted field; ``None`` disables it
    lifting_channel_ratio : float, optional
        Channel ratio for lifting layer (default: 2)
    projection_channel_ratio : float, optional
        Channel ratio for projection layer (default: 2)
    fno_skip : str, optional
        Skip connection type for FNO blocks (default: "linear")
    channel_mlp_skip : str, optional
        Skip connection type for channel MLP (default: "soft-gating")
    channel_mlp_expansion : float, optional
        Width of each block's channel MLP relative to ``hidden_channels`` (default: 0.5)
    norm : str | None, optional
        Neuraloperator block normalization, ``"group_norm"`` with one group; ``None`` disables it (default: None)
    implementation : str, optional
        Implementation type (default: "factorized")
    device : torch.device | str | None, optional
        Device to place model on (default: None - caller handles)

    Returns
    -------
    FNO
        Initialized FNO model

    """
    from neuralop.models import FNO  # noqa: PLC0415

    kwargs: dict[str, Any] = {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "n_modes": tuple(n_modes),
        "hidden_channels": hidden_channels,
        "n_layers": n_layers,
        "lifting_channel_ratio": lifting_channel_ratio,
        "projection_channel_ratio": projection_channel_ratio,
        "fno_skip": fno_skip,
        "channel_mlp_skip": channel_mlp_skip,
        "channel_mlp_expansion": channel_mlp_expansion,
        "norm": norm,
        "implementation": implementation,
        "positional_embedding": positional_embedding,
        "domain_padding": domain_padding,
    }
    model = FNO(**kwargs)

    if device is not None:
        model.to(device)

    return model


@contextmanager
def _filter_uno_constructor_stdout() -> Iterator[None]:
    """Suppress only neuraloperator's known UNO skip-option debug lines."""
    captured = io.StringIO()
    known_noise = {f"{name}={value!r}" for name in ("fno_skip", "channel_mlp_skip") for value in (*_SKIP_CONNECTIONS, None)}
    try:
        with redirect_stdout(captured):
            yield
    finally:
        for line in captured.getvalue().splitlines(keepends=True):
            if line.rstrip("\r\n") not in known_noise:
                sys.stdout.write(line)


def _validate_transient_axis_modes(
    *,
    label: str,
    n_modes: tuple[int, int],
    spatial_shape: tuple[int, int],
) -> None:
    """Require [Y, X] spectral modes to fit one concrete grid: Y modes its points, X modes its n // 2 + 1 bins of the library's real FFT."""
    y_size, x_size = spatial_shape
    y_modes, x_modes = n_modes
    if y_modes > y_size:
        message = f"{label} modes_y={y_modes} exceeds admitted Y axis {y_size}."
        raise ValueError(message)
    if x_modes // 2 > x_size // 2:
        message = f"{label} modes_x={x_modes} exceeds the {x_size // 2 + 1} spectral bins of the admitted X axis {x_size}."
        raise ValueError(message)


def _uno_mode_schedule(
    *,
    n_layers: int,
    modes_y: int,
    modes_x: int,
    mode_ratio: float,
) -> list[list[int]]:
    """Build the authoritative UNO [Y, X] spectral-mode schedule."""
    mid_y = max(_MIN_UNO_MODE, int(modes_y * mode_ratio))
    mid_x = max(_MIN_UNO_MODE, int(modes_x * mode_ratio))
    middle = [[mid_y, mid_x]] * (n_layers - 2)
    return [[modes_y, modes_x], *middle, [modes_y, modes_x]]


def _scaled_axis_size(size: int, scale: float) -> int:
    """Return neuraloperator's positive integer resampling target size."""
    return max(1, round(size * scale))


def validate_transient_model_spatial_shape(
    config: Mapping[str, Any],
    spatial_shape: tuple[int, int],
) -> None:
    """
    Validate a transient model's spectral modes against Train-admitted [Y, X], and a U-shaped model's in either task.

    A grid cuts the modes it cannot hold without notice. A U-shaped model is checked block by block on the coarser of the two
    domain-padded grids between which a layer changes, where a strong coarsening leaves few points. The parameters themselves
    were admitted by :func:`validate_model_params`.
    """
    kind, params = config["model"]["kind"], config["model"]["params"]
    if config["task"] != "transient_drying" and kind not in UNO_SCHEDULE_KINDS:
        return
    if kind in {"fno", "rno"}:
        modes_y, modes_x = params["n_modes"]
        _validate_transient_axis_modes(
            label=kind.upper(),
            n_modes=(modes_y, modes_x),
            spatial_shape=spatial_shape,
        )
    elif kind in UNO_SCHEDULE_KINDS:
        n_layers = params["n_layers"]
        scalings = resolve_uno_scalings(n_layers, params.get("uno_scalings"))
        padding = params.get("domain_padding") or 0.0
        grid = (spatial_shape[0] + 2 * round(padding * spatial_shape[0]), spatial_shape[1] + 2 * round(padding * spatial_shape[1]))
        shape = grid
        for index, block_modes in enumerate(
            _uno_mode_schedule(
                n_layers=n_layers,
                modes_y=params["modes_y"],
                modes_x=params["modes_x"],
                mode_ratio=params.get("mode_ratio", 0.5),
            )
        ):
            scale_y, scale_x = scalings[index]
            # The last layer returns to the input grid itself, which halving and doubling an odd size would miss.
            output_shape = grid if index == n_layers - 1 else (_scaled_axis_size(shape[0], scale_y), _scaled_axis_size(shape[1], scale_x))
            _validate_transient_axis_modes(
                label=f"{kind.upper()} block {index}",
                n_modes=(block_modes[0], block_modes[1]),
                spatial_shape=(min(shape[0], output_shape[0]), min(shape[1], output_shape[1])),
            )
            shape = output_shape


def assess_transient_model_spatial_compatibility(
    config: Mapping[str, Any],
    *,
    training_shape: tuple[int, int],
    evaluation_shape: tuple[int, int],
) -> dict[str, Any]:
    """
    Return the record of both grids once the evaluation grid holds the model's modes; the training checked its own grid at its start.

    The parameters of every kind are independent of the grid, so the modes alone decide; a grid that cannot hold them raises ``ValueError``.
    """
    validate_transient_model_spatial_shape(config, evaluation_shape)
    return {
        "decision": "SUPPORTED_EXACTLY" if evaluation_shape == training_shape else "SUPPORTED_WITH_CONTRACT",
        "training_shape": list(training_shape),
        "evaluation_shape": list(evaluation_shape),
    }


def build_uno(
    in_channels: int,
    out_channels: int,
    n_layers: int,
    hidden_channels: int,
    modes_x: int,
    modes_y: int,
    positional_embedding: str | None,
    domain_padding: float | None,
    mode_ratio: float = 0.5,
    uno_scalings: list[list[float]] | None = None,
    lifting_channel_ratio: float = 2,
    projection_channel_ratio: float = 2,
    channel_mlp_skip: str = "linear",
    channel_mlp_expansion: float = 0.5,
    norm: str | None = None,
    device: torch.device | str | None = None,
) -> UNO:
    """
    Build a U-shaped Neural Operator (UNO) model.

    Parameters
    ----------
    in_channels : int
        Number of input channels
    out_channels : int
        Number of output channels
    n_layers : int
        Number of UNO layers
    hidden_channels : int
        Number of hidden channels
    modes_x : int
        Base number of Fourier modes in x-direction
    modes_y : int
        Base number of Fourier modes in y-direction
    positional_embedding : str | None
        Neuraloperator positional embedding; ``None`` disables it
    domain_padding : float | None
        Symmetric zero padding per side as a fraction of the lifted field; ``None`` disables it
    mode_ratio : float, optional
        Ratio for computing intermediate layer modes (default: 0.5)
    uno_scalings : list[list[float]] | None, optional
        Layer-specific spatial scalings (default: None - auto-computed)
    lifting_channel_ratio : float, optional
        Lifting width relative to ``hidden_channels`` (default: 2)
    projection_channel_ratio : float, optional
        Projection width relative to ``hidden_channels`` (default: 2)
    channel_mlp_skip : str, optional
        Skip connection type for channel MLP (default: "linear")
    channel_mlp_expansion : float, optional
        Width of each block's channel MLP relative to ``hidden_channels`` (default: 0.5)
    norm : str | None, optional
        Neuraloperator block normalization, ``"group_norm"`` with one group; ``None`` disables it (default: None)
    device : torch.device | str | None, optional
        Device to place model on (default: None - caller handles)

    Returns
    -------
    UNO
        Initialized UNO model

    """
    from neuralop.models import UNO  # noqa: PLC0415

    # Imported here for the reason given in build_rno.
    from . import learning_models_spectral as spectral  # noqa: PLC0415

    uno_scalings = resolve_uno_scalings(n_layers, uno_scalings)

    uno_n_modes = _uno_mode_schedule(
        n_layers=n_layers,
        modes_y=modes_y,
        modes_x=modes_x,
        mode_ratio=mode_ratio,
    )

    uno_out_channels = [hidden_channels] * n_layers

    constructor_options: dict[str, Any] = {
        "positional_embedding": positional_embedding,
        "domain_padding": domain_padding,
        "channel_mlp_skip": channel_mlp_skip,
    }
    with _filter_uno_constructor_stdout():
        model = UNO(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
            n_layers=n_layers,
            uno_out_channels=uno_out_channels,
            uno_n_modes=uno_n_modes,
            uno_scalings=uno_scalings,
            lifting_channels=int(lifting_channel_ratio * hidden_channels),
            projection_channels=int(projection_channel_ratio * hidden_channels),
            channel_mlp_expansion=channel_mlp_expansion,
            norm=norm,
            integral_operator=spectral.ResizingSpectralConv,
            **constructor_options,
        )

    if device is not None:
        model.to(device)

    return model


def build_rno(
    in_channels: int,
    out_channels: int,
    n_modes: list[int] | tuple[int, int],
    hidden_channels: int,
    candidate_activation: str,
    positional_embedding: str | None,
    domain_padding: float | None,
    n_layers: int = 4,
    rno_skip: bool = False,
    lifting_channel_ratio: float = 2,
    projection_channel_ratio: float = 2,
    channel_mlp_skip: str = "soft-gating",
    fno_skip: str = "linear",
    channel_mlp_expansion: float = 0.5,
    norm: str | None = None,
    return_sequences: bool = False,
    device: torch.device | str | None = None,
) -> torch.nn.Module:
    """Build the neuraloperator recurrent neural operator with the project-owned tanh-candidate cell, the one admitted ``candidate_activation``."""
    del candidate_activation
    rno_builder = _resolve_rno_builder()
    if rno_builder is None:
        message = "The installed neuraloperator package does not expose RNO support."
        raise RuntimeError(message)
    model = rno_builder(
        n_modes=tuple(n_modes),
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=hidden_channels,
        n_layers=n_layers,
        rno_skip=rno_skip,
        lifting_channel_ratio=lifting_channel_ratio,
        projection_channel_ratio=projection_channel_ratio,
        positional_embedding=positional_embedding,
        domain_padding=domain_padding,
        channel_mlp_skip=channel_mlp_skip,
        fno_skip=fno_skip,
        channel_mlp_expansion=channel_mlp_expansion,
        norm=norm,
        return_sequences=return_sequences,
    )
    # Imported here because the cell module needs neuralop.layers at import time, and
    # available_model_kinds() must keep working when the dependency lacks the RNO.
    from . import learning_models_rno_cell as rno_cell  # noqa: PLC0415

    rno_cell.use_tanh_candidate_cells(model, n_layers=n_layers)
    if device is not None:
        model.to(device)
    return model


def build_urno(*, device: torch.device | str | None = None, **uno_params: Any) -> torch.nn.Module:
    """Build the UNO of ``uno_params``, the parameters of :func:`build_uno`, with gated memory on its coarsest layers."""
    recurrent_layers = resolve_urno_recurrent_layers(uno_params["n_layers"], uno_params.get("uno_scalings"))
    network = build_uno(**uno_params)
    # Imported here for the reason given in build_rno.
    from . import learning_models_urno as urno  # noqa: PLC0415

    model = urno.URNO(network, recurrent_layers=recurrent_layers, norm=uno_params.get("norm"))
    if device is not None:
        model.to(device)
    return model


def _resolve_rno_builder() -> Callable[..., torch.nn.Module] | None:
    """Return the neuraloperator RNO constructor when exposed."""
    try:
        models = importlib.import_module("neuralop.models")
    except ImportError:
        return None
    builder = getattr(models, "RNO", None)
    if not callable(builder):
        return None
    return cast("Callable[..., torch.nn.Module]", builder)


def _rno_is_available() -> bool:
    """Return whether the installed neuraloperator exposes the RNO."""
    return _resolve_rno_builder() is not None


@dataclass(frozen=True, slots=True)
class ModelKindSpec:
    """
    Describe one semantic model kind.

    Attributes
    ----------
    kind : str
        Canonical saved configuration identifier.
    builder : Callable[..., torch.nn.Module]
        Internal model-construction callable.
    defaults : Mapping[str, Any]
        Immutable implementation defaults.
    allowed_params : frozenset[str]
        Accepted resolved model parameter names.
    required_params : frozenset[str]
        Required resolved model parameter names.
    carries_hidden_state : bool
        Whether the model is called step by step with the hidden state of the preceding step.

    """

    kind: str
    builder: Callable[..., torch.nn.Module]
    defaults: Mapping[str, Any]
    allowed_params: frozenset[str]
    required_params: frozenset[str]
    carries_hidden_state: bool = False


# Settings of every Fourier block that all kinds share, with neuraloperator's own defaults.
_BLOCK_DEFAULTS: Final = MappingProxyType({"channel_mlp_expansion": 0.5, "norm": None})
_UNO_SPEC: Final = ModelKindSpec(
    kind="uno",
    builder=build_uno,
    defaults=MappingProxyType(
        {
            "lifting_channel_ratio": 2,
            "projection_channel_ratio": 2,
            "channel_mlp_skip": "linear",
            **_BLOCK_DEFAULTS,
        }
    ),
    allowed_params=frozenset(
        {
            "in_channels",
            "out_channels",
            "n_layers",
            "hidden_channels",
            "modes_x",
            "modes_y",
            "mode_ratio",
            "uno_scalings",
            "lifting_channel_ratio",
            "projection_channel_ratio",
            "channel_mlp_skip",
            "positional_embedding",
            "domain_padding",
            *_BLOCK_DEFAULTS,
        }
    ),
    required_params=frozenset(
        {
            "in_channels",
            "out_channels",
            "n_layers",
            "hidden_channels",
            "modes_x",
            "modes_y",
            "positional_embedding",
            "domain_padding",
        }
    ),
)
# A U-shaped decoder layer reads its horizontal skip beside its input, twice its own width: "soft-gating" fails to build there, "identity" to run.
_UNO_CHANNEL_MLP_SKIPS: Final = ("linear",)
_MODEL_KINDS = MappingProxyType(
    {
        "fno": ModelKindSpec(
            kind="fno",
            builder=build_fno,
            defaults=MappingProxyType(
                {
                    "lifting_channel_ratio": 2,
                    "projection_channel_ratio": 2,
                    "fno_skip": "linear",
                    "channel_mlp_skip": "soft-gating",
                    "implementation": "factorized",
                    **_BLOCK_DEFAULTS,
                }
            ),
            allowed_params=frozenset(
                {
                    "in_channels",
                    "out_channels",
                    "n_modes",
                    "hidden_channels",
                    "n_layers",
                    "lifting_channel_ratio",
                    "projection_channel_ratio",
                    "fno_skip",
                    "channel_mlp_skip",
                    "implementation",
                    "positional_embedding",
                    "domain_padding",
                    *_BLOCK_DEFAULTS,
                }
            ),
            required_params=frozenset(
                {
                    "in_channels",
                    "out_channels",
                    "n_modes",
                    "hidden_channels",
                    "n_layers",
                    "positional_embedding",
                    "domain_padding",
                }
            ),
        ),
        "uno": _UNO_SPEC,
        # The U-RNO admits exactly the UNO parameters: its recurrent layers follow from the schedule, its candidate is always tanh.
        "urno": replace(_UNO_SPEC, kind="urno", builder=build_urno, carries_hidden_state=True),
        "rno": ModelKindSpec(
            kind="rno",
            builder=build_rno,
            defaults=MappingProxyType(
                {
                    "n_layers": 4,
                    "rno_skip": False,
                    "lifting_channel_ratio": 2,
                    "projection_channel_ratio": 2,
                    "channel_mlp_skip": "soft-gating",
                    "fno_skip": "linear",
                    "return_sequences": False,
                    **_BLOCK_DEFAULTS,
                }
            ),
            allowed_params=frozenset(
                {
                    "in_channels",
                    "out_channels",
                    "n_modes",
                    "hidden_channels",
                    "n_layers",
                    "candidate_activation",
                    "rno_skip",
                    "lifting_channel_ratio",
                    "projection_channel_ratio",
                    "positional_embedding",
                    "domain_padding",
                    "channel_mlp_skip",
                    "fno_skip",
                    "return_sequences",
                    *_BLOCK_DEFAULTS,
                }
            ),
            required_params=frozenset(
                {"in_channels", "out_channels", "n_modes", "hidden_channels", "candidate_activation", "positional_embedding", "domain_padding"}
            ),
            carries_hidden_state=True,
        ),
    }
)
# Every registered kind serves transient drying; kinds that carry a hidden state serve no other task.
TRANSIENT_MODEL_KINDS: Final = frozenset(_MODEL_KINDS)


def carries_hidden_state(kind: object) -> bool:
    """Return whether a model kind is recurrent; an unregistered kind is not, and its admission refuses it elsewhere."""
    return isinstance(kind, str) and kind in _MODEL_KINDS and _MODEL_KINDS[kind].carries_hidden_state


def available_model_kinds() -> tuple[str, ...]:
    """
    Return registered semantic model identifiers.

    Returns
    -------
    tuple[str, ...]
        Exact model kinds accepted by the factory.

    """
    recurrent_available = _rno_is_available()
    return tuple(sorted(kind for kind, spec in _MODEL_KINDS.items() if recurrent_available or not spec.carries_hidden_state))


def resolve_model_kind(kind: str) -> ModelKindSpec:
    """
    Resolve an exact semantic model identifier.

    Parameters
    ----------
    kind : str
        Canonical model kind.

    Returns
    -------
    ModelKindSpec
        Immutable model schema and implementation descriptor.

    Raises
    ------
    ValueError
        If `kind` is not registered.

    """
    try:
        return _MODEL_KINDS[kind]
    except KeyError as error:
        available = ", ".join(available_model_kinds())
        msg = f"Unknown model identifier {kind!r}. Available models: {available}."
        raise ValueError(msg) from error


def model_defaults(kind: str) -> dict[str, Any]:
    """
    Return an isolated copy of defaults owned by a model kind.

    Parameters
    ----------
    kind : str
        Canonical model kind.

    Returns
    -------
    dict[str, Any]
        Mutable copy of the registered model defaults.

    Raises
    ------
    ValueError
        If `kind` is not registered.

    """
    return copy.deepcopy(dict(resolve_model_kind(kind).defaults))


def validate_model_params(
    kind: str,
    params: Mapping[str, Any],
    *,
    require_channels: bool,
    operator_dimensionality: int,
) -> None:
    """
    Validate model parameters against a semantic model schema.

    Parameters
    ----------
    kind : str
        Canonical model kind.
    params : Mapping[str, Any]
        Candidate model parameter mapping.
    require_channels : bool
        Whether derived input/output channel parameters must already be present.
    operator_dimensionality : int
        Number of task-owned spatial operator axes.

    Raises
    ------
    ValueError
        If the model kind, parameter names, required values, or mode shape are invalid.

    """
    spec = resolve_model_kind(kind)
    if operator_dimensionality != _FNO_MODE_DIMENSIONS:
        msg = f"Model kind {kind!r} currently supports exactly two operator axes, got {operator_dimensionality}."
        raise ValueError(msg)
    unknown = sorted(set(params).difference(spec.allowed_params))
    if unknown:
        msg = f"model.params contains unknown key(s) for {kind!r}: {unknown}."
        raise ValueError(msg)

    required = set(spec.required_params)
    if not require_channels:
        required.difference_update({"in_channels", "out_channels"})
    missing = sorted(required.difference(params))
    if missing:
        msg = f"model.params is missing required key(s) for {kind!r}: {missing}."
        raise ValueError(msg)

    if kind in {"fno", "rno"}:
        n_modes = params["n_modes"]
        listed = isinstance(n_modes, (list, tuple)) and len(n_modes) == operator_dimensionality
        if not listed or any(type(mode) is not int or mode < 1 for mode in n_modes):
            msg = f"model.params.n_modes must contain exactly {operator_dimensionality} positive integers for this task, got: {n_modes!r}."
            raise ValueError(msg)

    if kind == "rno" and params.get("return_sequences", False) is not False:
        message = "model.params.return_sequences must be false for RNO; transient rollouts carry the hidden state explicitly."
        raise ValueError(message)

    if kind == "rno" and params.get("rno_skip", False) is not False:
        # neuraloperator returns skip-added intermediate states as hidden states,
        # so step-wise carry would diverge from its own full-sequence recurrence.
        message = "model.params.rno_skip must be false for RNO; skip-added hidden states break the step-wise hidden-state carry."
        raise ValueError(message)

    if kind == "rno" and params.get("candidate_activation") != "tanh":
        message = "model.params.candidate_activation must be 'tanh' for RNO; the project cell bounds the hidden state."
        raise ValueError(message)

    if params.get("norm") not in _BLOCK_NORMS:
        message = f"model.params.norm must be null or 'group_norm', got {params['norm']!r}."
        raise ValueError(message)

    expansion = params.get("channel_mlp_expansion", _BLOCK_DEFAULTS["channel_mlp_expansion"])
    if type(expansion) not in {int, float} or not math.isfinite(expansion) or round(params["hidden_channels"] * expansion) < 1:
        message = (
            "model.params.channel_mlp_expansion must be a positive finite number that leaves the channel MLP a channel, "
            f"got {expansion!r} at hidden_channels {params['hidden_channels']!r}."
        )
        raise ValueError(message)

    for name in ("fno_skip", "channel_mlp_skip"):
        if params.get(name, "linear") not in _SKIP_CONNECTIONS:
            message = f"model.params.{name} must be one of {list(_SKIP_CONNECTIONS)}, got {params[name]!r}."
            raise ValueError(message)

    if kind in UNO_SCHEDULE_KINDS and params.get("channel_mlp_skip", "linear") not in _UNO_CHANNEL_MLP_SKIPS:
        message = (
            f"model.params.channel_mlp_skip must be one of {list(_UNO_CHANNEL_MLP_SKIPS)} for U-NO and U-RNO, got {params['channel_mlp_skip']!r}: "
            "their decoder layers read the horizontal skip beside their input, and only these skips map the doubled width back."
        )
        raise ValueError(message)

    if kind in UNO_SCHEDULE_KINDS:
        modes = (params["modes_y"], params["modes_x"])
        if any(type(mode) is not int or mode < 1 for mode in modes):
            message = f"model.params.modes_y and modes_x must be positive integers, got {modes}."
            raise ValueError(message)
        ratio = params.get("mode_ratio", 0.5)
        if type(ratio) not in {int, float} or not 0 < ratio < math.inf:
            message = f"model.params.mode_ratio must be one positive finite number, got {ratio!r}."
            raise ValueError(message)
        resolve_uno_scalings(params["n_layers"], params.get("uno_scalings"))
        if kind == "urno":
            resolve_urno_recurrent_layers(params["n_layers"], params.get("uno_scalings"))


def build_model(config: dict[str, Any], *, device: torch.device) -> torch.nn.Module:
    """
    Build a registered semantic model from a resolved configuration.

    Parameters
    ----------
    config : dict[str, Any]
        Resolved configuration, whose model kind and parameters the config loader admitted with :func:`validate_model_params`.
    device : torch.device
        Concrete device resolved by the top-level runtime service.

    Returns
    -------
    torch.nn.Module
        Constructed implementation of the configured kind.

    """
    model = config["model"]
    return resolve_model_kind(model["kind"]).builder(**model["params"], device=device)
