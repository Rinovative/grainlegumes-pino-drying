"""Construct FNO, UNO, and capability-gated RNO and U-RNO models from resolved experiment configs.

Responsibilities:
  - Build FNO models from channel, mode and layer settings
  - Build UNO models with configured modes and the project-owned spectral layer
  - Build neuraloperator RNO models with the project-owned tanh-candidate cell when the installed dependency exposes the RNO
  - Build U-RNO models: the configured UNO with gated memory on the layers that stay on its coarsest grid
  - State which model kinds carry a hidden state, the one property that rollouts, sampling and inference ask
  - Derive the layers, grids and horizontal skips of a U shape from its halvings, middle layers and end layers
  - Validate the model parameters once, for config admission, and the spectral modes against a concrete grid
  - State the periodic box that the domain padding puts around the bed
  - Resolve semantic model identifiers from strict registries

Design principles:
  - Neuraloperator provides the architecture implementations
  - Parameter passing stays explicit and traceable
  - Semantic identifiers remain independent of implementation class names
  - Device placement happens only when requested by the caller

This module does NOT:
  - Implement FNO, UNO, or RNO architectures. ``neuraloperator`` supplies them; only the RNO cell variant lives in ``learning_models_rno_cell``,
    the memory of the U-RNO in ``learning_models_urno``, the spectral layer and the pass of the U-shaped kinds in
    ``learning_models_spectral`` and the domain padding of every kind in ``learning_models_padding``
  - Orchestrate training. ``learning.training.loop`` owns execution
  - Derive task channels or axes. Task contracts and config resolution own them
"""

from __future__ import annotations

import copy
import importlib
import io
import itertools
import math
import sys
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    import torch
    from neuralop.models import FNO

    from .learning_models_spectral import LevelUNO

_SKIP_CONNECTIONS: Final = ("linear", "identity", "soft-gating")
_FNO_MODE_DIMENSIONS = 2
_U_HALVINGS: Final = (1, 2)
# ``erased`` starts every step of a recurrent layer from its learned constant initial state.
_MEMORIES: Final = ("carried", "erased")
# The block normalizations the plan compares, passed to neuraloperator, which gives ``group_norm`` one group.
_BLOCK_NORMS: Final = (None, "group_norm")
# Kinds built from the U-NO parameters: the three numbers of a U shape, modes_y and modes_x with a mode ratio.
UNO_SCHEDULE_KINDS: Final = frozenset({"uno", "urno"})


@dataclass(frozen=True, slots=True)
class UShape:
    """
    Layers of one U shape: an own-grid layer if asked for, the halvings, the middle layers, the doublings, an own-grid layer.

    Attributes
    ----------
    levels : tuple[int, ...]
        Number of halvings between the own grid and the output grid of each layer.
    skips : Mapping[int, int]
        Layer that reads a horizontal skip, mapped to the layer whose output it reads.
    middle : range
        Layers that stay on the coarsest grid, the recurrent ones of a U-RNO; none of them gives or reads a skip.

    """

    levels: tuple[int, ...]
    skips: Mapping[int, int]
    middle: range


def resolve_u_shape(halvings: int, middle_layers: int, end_layers: bool) -> UShape:
    """
    Return the U shape that halves both axes ``halvings`` times and has ``middle_layers`` on the coarsest grid.

    Raises
    ------
    ValueError
        If ``halvings`` is not 1 or 2, ``middle_layers`` no whole number from 1 on or ``end_layers`` no boolean.

    """
    counted = type(halvings) is int and halvings in _U_HALVINGS and type(middle_layers) is int and middle_layers >= 1
    if not counted or type(end_layers) is not bool:
        msg = (
            f"A U shape needs halvings from {list(_U_HALVINGS)}, one or more middle_layers and end_layers true or false, "
            f"got {halvings!r}, {middle_layers!r} and {end_layers!r}."
        )
        raise ValueError(msg)
    end = (0,) * end_layers
    levels = (*end, *range(1, halvings + 1), *(halvings,) * middle_layers, *reversed(range(halvings)), *end)
    first_middle = end_layers + halvings
    skips = {len(levels) - 1 - source: source for source in range(first_middle)}
    if any(levels[source] != levels[reader - 1] for reader, source in skips.items()):
        msg = f"A horizontal skip must join layers of one grid, got the levels {levels} and the skips {skips}."
        raise RuntimeError(msg)
    return UShape(levels, MappingProxyType(skips), range(first_middle, first_middle + middle_layers))


def level_grids(grid: Sequence[int], halvings: int) -> list[list[int]]:
    """Return the own grid of a U shape and the grid after each halving, every axis rounded to whole nodes."""
    grids = [list(grid)]
    for _ in range(halvings):
        grids.append([max(1, round(size / 2)) for size in grids[-1]])
    return grids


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
        Mean zero padding per side as a share of the bed length (:func:`box_margins`); ``None`` disables it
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
    }
    model = FNO(**kwargs)
    _put_into_box(model, domain_padding)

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


def _validate_axis_modes(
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
    """
    Return the [Y, X] modes of each layer of a U shape: the first and the last layer keep the outer ones, all others the inner ones.

    With end layers these two are the own-grid layers, so the first halving and the last doubling, which also touch the own
    grid, keep inner modes; without them they are the first halving and the last doubling. The inner modes are
    ``mode_ratio`` times the outer ones, rounded down, at least one.
    """
    inner = [max(int(outer * mode_ratio), 1) for outer in (modes_y, modes_x)]
    middle = [inner] * (n_layers - 2)
    return [[modes_y, modes_x], *middle, [modes_y, modes_x]]


def box_margins(points: int, padding: float | None) -> tuple[int, int]:
    """
    Return the zero nodes before and after the ``points`` nodes of one axis.

    They fill a periodic box that is ``1 + 2 * padding`` times as long as the bed, the distance between its first and its last
    node, rounded to whole grid intervals; without padding the grid itself is the box. At 0.06 the full grid of 251 x 401 nodes and
    every other node of it get exactly the same period, as 280 x 448 and 140 x 224 nodes, whose small prime factors suit the FFT.
    A Fourier layer does not depend on where the bed lies in its box.
    A third of the gap goes before the bed, because that splits the gaps of 30, 48, 15 and 24 intervals into whole numbers: the nodes of
    the half grid are then every other node of the full one in the box too.
    """
    added = max(0, round((points - 1) * (1 + 2 * (padding or 0.0))) - points)
    before = (added + 1) // 3
    return before, added - before


def _put_into_box(model: Any, domain_padding: float | None) -> None:
    """Give a library network, built without padding, the project's zero padding."""
    # Imported here for the reason given in build_rno.
    from . import learning_models_padding as box  # noqa: PLC0415

    model.domain_padding = box.BoxPadding(domain_padding) if domain_padding else None


def validate_model_spatial_shape(
    config: Mapping[str, Any],
    spatial_shape: tuple[int, int],
) -> None:
    """
    Validate a model's spectral modes against the domain-padded grid of the Train-admitted [Y, X].

    A grid cuts the modes it cannot hold without notice. A U-shaped model is checked block by block on the coarser of the two
    padded grids between which a layer changes, where a strong coarsening leaves few points. The parameters themselves
    were admitted by :func:`validate_model_params`.
    """
    kind, params = config["model"]["kind"], config["model"]["params"]
    rows, columns = (points + sum(box_margins(points, params.get("domain_padding"))) for points in spatial_shape)
    grid = (rows, columns)
    if kind in {"fno", "rno"}:
        modes_y, modes_x = params["n_modes"]
        _validate_axis_modes(label=kind.upper(), n_modes=(modes_y, modes_x), spatial_shape=grid)
    elif kind in UNO_SCHEDULE_KINDS:
        levels = resolve_u_shape(params["halvings"], params["middle_layers"], params["end_layers"]).levels
        grids = level_grids(grid, params["halvings"])
        schedule = _uno_mode_schedule(
            n_layers=len(levels), modes_y=params["modes_y"], modes_x=params["modes_x"], mode_ratio=params.get("mode_ratio", 0.5)
        )
        for index, ((modes_y, modes_x), adjacent) in enumerate(zip(schedule, itertools.pairwise((0, *levels)), strict=True)):
            rows, columns = grids[max(adjacent)]
            _validate_axis_modes(label=f"{kind.upper()} block {index}", n_modes=(modes_y, modes_x), spatial_shape=(rows, columns))


def build_uno(
    in_channels: int,
    out_channels: int,
    halvings: int,
    middle_layers: int,
    end_layers: bool,
    hidden_channels: int,
    modes_x: int,
    modes_y: int,
    positional_embedding: str | None,
    domain_padding: float | None,
    mode_ratio: float = 0.5,
    lifting_channel_ratio: float = 2,
    projection_channel_ratio: float = 2,
    channel_mlp_skip: str = "linear",
    channel_mlp_expansion: float = 0.5,
    norm: str | None = None,
    device: torch.device | str | None = None,
) -> LevelUNO:
    """
    Build a U-shaped Neural Operator (UNO) model.

    Parameters
    ----------
    in_channels : int
        Number of input channels
    out_channels : int
        Number of output channels
    halvings : int
        Number of layers that halve both axes of the grid, and of layers that double them back: 1 or 2
    middle_layers : int
        Number of layers that stay on the coarsest grid: 1, 2 or 3
    end_layers : bool
        Whether one further layer each works on the own grid before the first halving and after the last doubling
    hidden_channels : int
        Number of hidden channels
    modes_x : int
        Base number of Fourier modes in x-direction
    modes_y : int
        Base number of Fourier modes in y-direction
    positional_embedding : str | None
        Neuraloperator positional embedding; ``None`` disables it
    domain_padding : float | None
        Mean zero padding per side as a share of the bed length (:func:`box_margins`); ``None`` disables it
    mode_ratio : float, optional
        Share of the outer modes that all layers but the first and the last keep (default: 0.5)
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
    LevelUNO
        Initialized UNO model

    """
    # Imported here for the reason given in build_rno.
    from . import learning_models_spectral as spectral  # noqa: PLC0415

    shape = resolve_u_shape(halvings, middle_layers, end_layers)
    n_layers = len(shape.levels)
    constructor_options: dict[str, Any] = {
        "positional_embedding": positional_embedding,
        "channel_mlp_skip": channel_mlp_skip,
    }
    with _filter_uno_constructor_stdout():
        model = spectral.LevelUNO(
            levels=shape.levels,
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
            n_layers=n_layers,
            uno_out_channels=[hidden_channels] * n_layers,
            uno_n_modes=_uno_mode_schedule(n_layers=n_layers, modes_y=modes_y, modes_x=modes_x, mode_ratio=mode_ratio),
            uno_scalings=[[2.0 ** (before - after)] * 2 for before, after in itertools.pairwise((0, *shape.levels))],
            horizontal_skips_map=dict(shape.skips),
            lifting_channels=int(lifting_channel_ratio * hidden_channels),
            projection_channels=int(projection_channel_ratio * hidden_channels),
            channel_mlp_expansion=channel_mlp_expansion,
            norm=norm,
            integral_operator=spectral.ResizingSpectralConv,
            **constructor_options,
        )
    _put_into_box(model, domain_padding)

    if device is not None:
        model.to(device)

    return model


def build_rno(
    in_channels: int,
    out_channels: int,
    n_modes: list[int] | tuple[int, int],
    hidden_channels: int,
    n_layers: int,
    candidate_activation: str,
    positional_embedding: str | None,
    domain_padding: float | None,
    memory: str = "carried",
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
    """
    Build the neuraloperator recurrent neural operator with the project-owned tanh-candidate cell, the one admitted ``candidate_activation``.

    With ``memory`` ``"erased"`` every step starts from the learned constant initial states, whatever states a call passes.
    """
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
        channel_mlp_skip=channel_mlp_skip,
        fno_skip=fno_skip,
        channel_mlp_expansion=channel_mlp_expansion,
        norm=norm,
        return_sequences=return_sequences,
    )
    # Imported here because the cell module needs neuralop.layers at import time, and
    # available_model_kinds() must keep working when the dependency lacks the RNO.
    from . import learning_models_rno_cell as rno_cell  # noqa: PLC0415

    rno_cell.use_tanh_candidate_cells(model, n_layers=n_layers, erased=memory == "erased")
    _put_into_box(model, domain_padding)
    if device is not None:
        model.to(device)
    return model


def build_urno(*, memory: str = "carried", device: torch.device | str | None = None, **uno_params: Any) -> torch.nn.Module:
    """Build the UNO of ``uno_params``, the parameters of :func:`build_uno`, with the RNO's ``memory`` in all its middle layers."""
    middle = resolve_u_shape(uno_params["halvings"], uno_params["middle_layers"], uno_params["end_layers"]).middle
    network = build_uno(**uno_params)
    # Imported here for the reason given in build_rno.
    from . import learning_models_urno as urno  # noqa: PLC0415

    model = urno.URNO(network, recurrent_layers=middle, erased=memory == "erased", norm=uno_params.get("norm"))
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
        Whether the model reads a sequence of steps and continues from the hidden state of the preceding call.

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
            "halvings",
            "middle_layers",
            "end_layers",
            "hidden_channels",
            "modes_x",
            "modes_y",
            "mode_ratio",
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
            "halvings",
            "middle_layers",
            "end_layers",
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
        # The U-RNO adds only its memory to the UNO parameters: its recurrent layers are the middle ones, its candidate is always tanh.
        "urno": replace(
            _UNO_SPEC,
            kind="urno",
            builder=build_urno,
            defaults=MappingProxyType({**_UNO_SPEC.defaults, "memory": "carried"}),
            allowed_params=_UNO_SPEC.allowed_params | {"memory"},
            carries_hidden_state=True,
        ),
        "rno": ModelKindSpec(
            kind="rno",
            builder=build_rno,
            defaults=MappingProxyType(
                {
                    "memory": "carried",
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
                    "memory",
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
                {
                    "in_channels",
                    "out_channels",
                    "n_modes",
                    "hidden_channels",
                    "n_layers",
                    "candidate_activation",
                    "positional_embedding",
                    "domain_padding",
                }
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

    if kind not in UNO_SCHEDULE_KINDS and (type(params["n_layers"]) is not int or params["n_layers"] < 1):
        message = f"model.params.n_layers must be a whole number from 1 on, got {params['n_layers']!r}."
        raise ValueError(message)

    if params.get("memory", "carried") not in _MEMORIES:
        message = f"model.params.memory must be one of {list(_MEMORIES)}, got {params['memory']!r}."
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
        resolve_u_shape(params["halvings"], params["middle_layers"], params["end_layers"])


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
