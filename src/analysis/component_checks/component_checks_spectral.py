"""Measure how Fourier modes represent reference fields directly, and spatial-stride floors.

Responsibilities:
  - Read off the installed neuraloperator spectral layer which Fourier coefficients it keeps
  - Apply the models' zero domain padding before truncation and remove it after, and compare zeros with two other fills
  - Tabulate relative and edge-band truncation errors over mode counts, paddings, and maintained mode pairs
  - Diagnose how well the modes of one padded layer can represent the targets directly: the best approximation inside the field,
    per case for mode pairs along and across the flow
  - Inventory the maintained mode counts and domain padding of every learning configuration
  - Reconstruct endpoint-preserving stride views bilinearly and report their full-grid error
  - Encode steady cases and drying transitions as a network sees and learns them

Design principles:
  - The kept set comes from the installed SpectralConv itself; the padding is that of the built networks
  - Both Fourier checks are diagnoses, no limits of a network: it truncates lifted features, not the raw fields, and its skip
    connections and nonlinearities can carry and create higher frequencies
  - Stride views and their restoration are those of the inference service, never a second one
  - Transient increments are the pairs of one declared model step on the case's stored clock

This module does NOT:
  - Train, build models, or choose a mode count, padding, or stride
  - Load Datasets or render figures

Notes:
  Kept set of n_modes = (m_y, m_x) on a padded (n_y, n_x) grid, as neuralop 2.0 has it:
    y, full FFT after fftshift: frequencies -(m_y // 2) .. m_y // 2 - 1 + m_y % 2
    x, rFFT on the last axis: indices 0 .. m_x // 2, i.e. m_x // 2 + 1 coefficients
  Padding: zero nodes up to a box 1 + 2 p times as long as the bed, in whole intervals (``box_margins`` of the model factory).
  Fields are normalised as in training (steady out-normaliser, transient state encoding and
  increment scale, fitted on Train cases), without per-sample centring, so the jump
  from a nonzero sample mean to the zero padding counts; errors are divided by the mean
  square of the normalised channel. The edge band holds the cells within EDGE_CELLS of the
  nearest edge. Stride floors divide the per-frame RMSE by the case's channel standard
  deviation (states) or RMS (increments) over all stored times.
  Best approximation: least squares on the field's own nodes by the real waves of the kept coefficients, with the padded
  length N as period. A layer may fill the padding freely, so this is the smallest error of one spectral
  convolution on its own, unlike the truncation of a zero-padded field. The highest y frequency k of an even m_y is kept with
  one sign only: beside l > 0 it gives cos(k y + l x) and sin(k y + l x), never the waves with -l, so the space is no product
  of a y and an x space.
  Seen on the field alone the padded waves are nearly dependent; directions whose singular value lies below BASIS_CUTOFF of the
  largest, which only coefficients a million times the field would reach, are left out. The error is divided by the field's
  variation about its sample means; the constant is one of the modes, so scale and offset of a channel cancel.

"""

from __future__ import annotations

import math
from functools import cache
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
import torch
from neuralop.layers.spectral_convolution import SpectralConv
from torch.nn import functional

from src import common, datasets, domain, learning
from src.learning import transient as transient_learning
from src.learning.models import learning_models_factory as model_factory

from . import component_checks_sources as sources
from . import component_checks_steady as steady

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    from src.datasets.preprocessing.dataset_preprocessing_normalization import TrainScaling

    from .component_checks_sources import SteadyReference, TransientReferenceCase

MODE_COUNTS: Final = (4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 400)
PADDINGS: Final = (0.0, 0.1)
EDGE_CELLS: Final = 2
TIME_SAMPLES: Final = 16
# The candidates of the best approximation: every padding with the plan's modes along (y) and across (x) the flow, in rising number of weights.
APPROXIMATION_PADDINGS: Final = (0.0, 0.025, 0.06, 0.1, 0.2, 0.3)
APPROXIMATION_MODES: Final = ((20, 32), (30, 48), (40, 64), (60, 96), (80, 128))
APPROXIMATION_ORIGINS: Final = 4
BASIS_CUTOFF: Final = 1e-6
# The fills of the domain padding under their PyTorch names, the models' zeros first.
PADDING_FILLS: Final = {"zeros": "constant", "edge value": "replicate", "mirror": "reflect"}
ModePair = tuple[int | None, int | None]


@cache
def kept_mode_share(shape: tuple[int, int], modes: ModePair) -> Tensor:
    """
    Return the share ``[y, x // 2 + 1]`` of every rFFT coefficient that the installed spectral layer passes on with unit weights.

    The layer answers a unit impulse, whose coefficients are all one. A share is one or zero; one half marks a coefficient of
    a self-conjugate x column of which the layer keeps only the opposite y frequency.

    Parameters
    ----------
    shape : tuple[int, int]
        Padded spatial ``(y, x)`` shape the layer transforms.
    modes : tuple[int | None, int | None]
        ``n_modes`` ``(m_y, m_x)``; ``None`` keeps every coefficient of that axis.

    """
    impulse = torch.zeros(1, 1, *shape)
    impulse[0, 0, 0, 0] = 1.0
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        layer = SpectralConv(1, 1, [size if count is None else count for size, count in zip(shape, modes, strict=True)], bias=False)
        layer.weight.tensor.fill_(1.0)
        return (2.0 * torch.fft.rfft2(layer(impulse))[0, 0].real.to(torch.float64)).round() / 2.0


def truncate_to_modes(field: Tensor, modes: ModePair, *, padding: float, fill: str = "zeros") -> Tensor:
    """Pad ``[..., y, x]`` with one of :data:`PADDING_FILLS`, by default the models' zeros, keep the layer's Fourier modes, and crop back."""
    height, width = field.shape[-2:]
    (above, below), (left, right) = (model_factory.box_margins(points, padding) for points in (height, width))
    padded = functional.pad(field, (left, right, above, below), mode=PADDING_FILLS[fill])
    spectrum = torch.fft.rfftn(padded, dim=(-2, -1)) * kept_mode_share((padded.shape[-2], padded.shape[-1]), modes)
    restored = torch.fft.irfftn(spectrum, s=padded.shape[-2:], dim=(-2, -1))
    return restored[..., above : above + height, left : left + width]


def _orthonormal(vectors: Tensor) -> Tensor:
    """Return an orthonormal basis of the columns without the directions below :data:`BASIS_CUTOFF`."""
    left, values, _ = torch.linalg.svd(vectors, full_matrices=False)
    return left[:, values > BASIS_CUTOFF * values[:1]]


@cache
def _layer_basis(shape: tuple[int, int], modes: tuple[int, int], padding: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Return orthonormal bases of the fields a padded layer can output, seen on the field's nodes.

    ``along`` ``[y, a]`` holds the y waves kept with both signs and ``across`` ``[x, b]`` the kept x waves; the layer reaches all
    their products. ``crest`` ``[y, c]`` holds what the y frequency kept with one sign adds to ``along``; of its products with
    ``across`` the layer reaches only the combinations ``edge`` ``[c * b, d]``.
    """
    height, width = shape
    periods = (height + sum(model_factory.box_margins(height, padding)), width + sum(model_factory.box_margins(width, padding)))
    kept = kept_mode_share(periods, modes) == 1.0
    rows = torch.fft.fftfreq(periods[0], d=1.0 / periods[0], dtype=torch.float64).round()[kept.any(dim=1)]
    paired = torch.isin(-rows, rows)

    def waves(axis: int, frequencies: Tensor) -> list[Tensor]:
        """Return cosine and sine ``[node, frequency]`` of one axis."""
        phase = 2.0 * math.pi / periods[axis] * torch.outer(torch.arange(shape[axis], dtype=torch.float64), frequencies)
        return [phase.cos(), phase.sin()]

    waves_x = waves(1, kept.any(dim=0).nonzero()[:, 0].to(torch.float64))
    along, across = _orthonormal(torch.cat(waves(0, rows[paired]), dim=1)), _orthonormal(torch.cat(waves_x, dim=1))
    single = torch.cat(waves(0, rows[~paired]), dim=1)
    crest = _orthonormal(single - along @ (along.T @ single))
    (cos_y, sin_y), (cos_x, sin_x) = (crest.T @ single).chunk(2, dim=1), (across.T @ wave for wave in waves_x)
    # cos(k y + l x) and sin(k y + l x) as products of the two axes.
    sums = [torch.kron(cos_y, cos_x) - torch.kron(sin_y, sin_x), torch.kron(sin_y, cos_x) + torch.kron(cos_y, sin_x)]
    return along, across, crest, _orthonormal(torch.cat(sums, dim=1))


def _best_approximation_error(fields: Tensor, modes: tuple[int, int], *, padding: float) -> Tensor:
    """Return the per-channel mean squared error of the best approximation of ``[sample, channel, y, x]`` by the layer's modes."""
    along, across, crest, edge = _layer_basis((fields.shape[-2], fields.shape[-1]), modes, padding)
    seen = fields @ across
    captured = (along.T @ seen).square().sum(dim=(-2, -1)) + ((crest.T @ seen).flatten(-2) @ edge).square().sum(dim=-1)
    return (fields.square().sum(dim=(-2, -1)) - captured).clamp_min(0.0).mean(dim=0) / (fields.shape[-2] * fields.shape[-1])


def truncation_errors(
    fields: Tensor,
    names: Sequence[str],
    *,
    mode_counts: Sequence[int] = MODE_COUNTS,
    paddings: Sequence[float] = PADDINGS,
    mode_pairs: Sequence[tuple[str, tuple[int, int]]] = (),
) -> pd.DataFrame:
    """
    Tabulate truncation errors of normalised fields pooled over their leading dimension.

    Parameters
    ----------
    fields : torch.Tensor
        ``[sample, channel, y, x]`` values normalised as in training and not
        centred per sample; samples are pooled, e.g. the time frames of one case.
        Per-axis curves keep only mode counts below the padded axis size.
    names : Sequence[str]
        Channel names.
    mode_counts : Sequence[int], optional
        Mode counts of the per-axis curves; the other axis keeps every mode.
    paddings : Sequence[float], optional
        Domain-padding fractions per side.
    mode_pairs : Sequence[tuple[str, tuple[int, int]]], optional
        Labelled ``(m_y, m_x)`` pairs, e.g. of maintained configurations.

    Returns
    -------
    pandas.DataFrame
        Rows with ``field``, ``axis`` (``y``, ``x`` or ``config``), ``config``,
        ``modes_y``, ``modes_x`` (``None``: all kept), ``padding``,
        ``relative_l2`` and ``edge_relative`` (RMS error over the whole field
        and over the edge band, each divided by the channel's root mean square),
        and for the pairs ``best_l2``, the RMS error of the best approximation
        by those modes divided by the RMS variation about the sample means.

    """
    work = fields.to(torch.float64)
    shape = (work.shape[-2], work.shape[-1])
    edge = torch.from_numpy(steady.edge_distance(shape) <= EDGE_CELLS)
    scale = work.square().mean(dim=(0, -2, -1))
    centred = work - work.mean(dim=(-2, -1), keepdim=True)
    variation = centred.square().mean(dim=(0, -2, -1))
    rows: list[dict[str, object]] = []
    for padding in paddings:
        height, width = (size + sum(model_factory.box_margins(size, padding)) for size in shape)
        candidates: list[tuple[str, str | None, ModePair]] = [
            *(("y", None, (count, None)) for count in mode_counts if count < height),
            *(("x", None, (None, count)) for count in mode_counts if count // 2 + 1 < width // 2 + 1),
            *(("config", label, pair) for label, pair in mode_pairs),
        ]
        for axis, label, modes in candidates:
            error = (truncate_to_modes(work, modes, padding=padding) - work).square()
            total = np.sqrt(steady.relative_to(error.mean(dim=(0, -2, -1)), scale))
            band = np.sqrt(steady.relative_to(error[..., edge].mean(dim=(0, -1)), scale))
            best = np.full(len(names), np.nan)
            if modes[0] is not None and modes[1] is not None:
                best = np.sqrt(steady.relative_to(_best_approximation_error(centred, (modes[0], modes[1]), padding=padding), variation))
            rows.extend(
                {
                    "field": name,
                    "axis": axis,
                    "config": label,
                    "modes_y": modes[0],
                    "modes_x": modes[1],
                    "padding": padding,
                    "relative_l2": total[index],
                    "edge_relative": band[index],
                    "best_l2": best[index],
                }
                for index, name in enumerate(names)
            )
    return pd.DataFrame(rows)


def maintained_mode_settings(task: str) -> pd.DataFrame:
    """
    Inventory the ``[Y, X]`` mode counts and domain padding of the network files.

    Returns
    -------
    pandas.DataFrame
        One row per network (the Optuna studies vary its modes): ``config``,
        ``model``, ``modes_y``, ``modes_x`` (FNO/RNO ``n_modes``, U-NO/U-RNO
        ``modes_y``/``modes_x`` of its first layer) and ``domain_padding``,
        each over the model kind's defaults as the architecture label reads them.

    """
    rows: list[dict[str, object]] = []
    for item in sources.iter_maintained_configs(task):
        if item.kind != "network":
            continue
        kind = item.config["model"]["kind"]
        params = {**model_factory.model_defaults(kind), **item.config["model"].get("params", {})}
        modes = (params["modes_y"], params["modes_x"]) if kind in model_factory.UNO_SCHEDULE_KINDS else params["n_modes"]
        rows.append(
            {
                "config": item.name,
                "model": kind,
                "modes_y": int(modes[0]),
                "modes_x": int(modes[1]),
                "domain_padding": params.get("domain_padding"),
            }
        )
    return pd.DataFrame(rows)


def _mode_pairs(settings: pd.DataFrame) -> list[tuple[str, tuple[int, int]]]:
    """Return one labelled ``(m_y, m_x)`` pair per distinct maintained setting."""
    pairs: dict[tuple[int, int], str] = {}
    for model, modes_y, modes_x in zip(settings["model"], settings["modes_y"], settings["modes_x"], strict=True):
        pairs.setdefault((int(modes_y), int(modes_x)), f"{model} {int(modes_y)}x{int(modes_x)}")
    return [(label, pair) for pair, label in pairs.items()]


def encoded_steady(reference: SteadyReference, *, train: SteadyReference) -> tuple[Tensor, Tensor]:
    """Return the inputs and outputs of ``reference`` as the network sees them, scaled with the fit on the Train cases ``train``."""
    if train.membership != "train":
        message = f"The steady scaling is fitted on Train cases only, got a reference of the {train.membership} membership."
        raise ValueError(message)
    normalization = datasets.preprocessing.normalization
    grid_shape = (int(reference.outputs.shape[-2]), int(reference.outputs.shape[-1]))
    spatial_view = datasets.contracts.grid.resolve_spatial_representation(grid_shape, 1).view_evidence()
    scaling = normalization.fit_steady_scaling(
        ({"x": inputs, "y": outputs} for inputs, outputs in zip(train.inputs, train.outputs, strict=True)),
        preprocessing=normalization.preprocessing_spec(normalization.STEADY_TASK, spatial_view=spatial_view, flow_reference="pressure"),
        dataset_identity={"dataset_id": train.dataset_id, "membership": train.membership},
        train_membership_digest=common.serialization.canonical_json_sha256(list(train.case_ids)),
    )
    inputs, outputs = reference.inputs.to(scaling.dtype), reference.outputs.to(scaling.dtype)
    per_case = scaling.state_reference(inputs)
    return scaling.encode_inputs(inputs, reference=per_case), scaling.encode_state(outputs, reference=per_case)


def padding_fill_errors(samples: Mapping[str, Tensor], *, modes: tuple[int, int], padding: float) -> pd.DataFrame:
    """
    Compare the fills of the domain padding by what the kept modes lose of the scaled fields.

    Parameters
    ----------
    samples : Mapping[str, torch.Tensor]
        Package case ID to its fields ``[sample, channel, y, x]`` as the network sees them, inputs or outputs.
    modes : tuple[int, int]
        Kept modes ``(m_y, m_x)``.
    padding : float
        Domain-padding fraction per side.

    Returns
    -------
    pandas.DataFrame
        Index ``case``, columns ``(region, fill)``: the RMS error over all channels in Train deviations, over the ``whole`` field and
        over its ``edge`` band of :data:`EDGE_CELLS`, for every fill of :data:`PADDING_FILLS`.

    """
    rows: dict[str, dict[tuple[str, str], float]] = {}
    for case, fields in samples.items():
        work, rows[case] = fields.to(torch.float64), {}
        band = torch.from_numpy(steady.edge_distance(tuple(work.shape)) <= EDGE_CELLS)
        for fill in PADDING_FILLS:
            error = (truncate_to_modes(work, modes, padding=padding, fill=fill) - work).square()
            rows[case]["whole", fill], rows[case]["edge", fill] = (float(part.mean().sqrt()) for part in (error, error[..., band]))
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("case").rename_axis(["region", "fill"], axis=1)


def steady_truncation_errors(reference: SteadyReference, settings: pd.DataFrame, *, train: SteadyReference) -> pd.DataFrame:
    """
    Return :func:`truncation_errors` of every steady output field, per case, with the maintained mode pairs.

    The outputs pass through the state encoding of the training scaling, fitted case-equal on ``train``, so the spectra are those of
    the dimensionless fields the network learns relative to the inlet pressure. ``train`` holds Train cases of the same Dataset, any
    other membership is refused; for a reference of Train cases it is the reference itself.
    """
    _, outputs = encoded_steady(reference, train=train)
    frames = [
        truncation_errors(outputs[index : index + 1], reference.output_fields, mode_pairs=_mode_pairs(settings)).assign(case=case_id)
        for index, case_id in enumerate(reference.case_ids)
    ]
    return pd.concat(frames, ignore_index=True)


def strided_states(case: TransientReferenceCase, spatial_stride: int) -> Tensor:
    """Return the float32 case states ``[time, channel, y, x]`` at the training points of ``spatial_stride``."""
    return torch.stack([torch.from_numpy(values) for values in sources.at_stride(case, spatial_stride).states.values()], dim=1).to(torch.float32)


def model_step_stride(case: TransientReferenceCase, time_step_h: float) -> int:
    """
    Return the stored positions one model step spans on a case's stored clock.

    Raises
    ------
    ValueError
        If the step is not a whole multiple of the stored interval or the case has no pair at it.

    """
    clock = domain.time_axis.RegularClock.from_times_at(case.time_hours, case.stored_interval_h)
    if clock.pair_starts(time_step_h).size == 0:
        message = f"Case {case.case_id} ends before one model step of {time_step_h} h; it has no pair at that step."
        raise ValueError(message)
    return clock.stride(time_step_h)


def transient_truncation_errors(
    case: TransientReferenceCase,
    *,
    scaling: TrainScaling,
    spatial_stride: int,
    time_step_h: float,
    settings: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return :func:`truncation_errors` of states and increments at the training stride for one case.

    At most :data:`TIME_SAMPLES` evenly spaced pair origins are pooled; the increments
    are the pairs of the model step ``time_step_h`` starting there. States pass through
    the scaling's state encoding and increments through its increment scale.
    """
    step_stride = model_step_stride(case, time_step_h)
    states = strided_states(case, spatial_stride).to(scaling.dtype)
    origins = states.shape[0] - step_stride
    picks = np.unique(np.linspace(0, origins - 1, min(TIME_SAMPLES, origins)).round().astype(int))
    names = tuple(case.states)
    pairs = _mode_pairs(settings)
    encoded_states = scaling.encode_state(states[picks])
    encoded_increments = scaling.encode_delta(states[picks + step_stride] - states[picks])
    return pd.concat(
        [
            truncation_errors(encoded_states, names, mode_pairs=pairs).assign(quantity="state"),
            truncation_errors(encoded_increments, names, mode_pairs=pairs).assign(quantity="increment"),
        ],
        ignore_index=True,
    ).assign(case=case.case_id)


def approximation_errors(samples: Mapping[str, Tensor], names: Sequence[str]) -> pd.DataFrame:
    """
    Tabulate per case the best approximation of its fields over :data:`APPROXIMATION_MODES` and :data:`APPROXIMATION_PADDINGS`.

    Parameters
    ----------
    samples : Mapping[str, torch.Tensor]
        Package case ID to the physical ``[sample, channel, y, x]`` targets: the outputs of a steady case or its
        :func:`increment_targets`.
    names : Sequence[str]
        Channel names.

    Returns
    -------
    pandas.DataFrame
        Index ``case``, columns ``(modes, padding)`` with ``modes`` as ``"y x x"``: ``best_l2`` of the case's worst channel, i.e.
        the share of the target's variation that the modes alone do not represent.

    """
    pairs = [(f"{modes_y} x {modes_x}", (modes_y, modes_x)) for modes_y, modes_x in APPROXIMATION_MODES]
    options: dict[str, Any] = {"mode_counts": (), "paddings": APPROXIMATION_PADDINGS, "mode_pairs": pairs}
    rows = pd.concat([truncation_errors(fields, names, **options).assign(case=case) for case, fields in samples.items()])
    table = rows.rename(columns={"config": "modes"}).pivot_table(index="case", columns=["modes", "padding"], values="best_l2", aggfunc="max")
    return table[[(label, padding) for label, _pair in pairs for padding in APPROXIMATION_PADDINGS]]


def _target_origins(case: TransientReferenceCase, step_stride: int) -> np.ndarray:
    """Return :data:`APPROXIMATION_ORIGINS` stored start positions, evenly spaced from the second model step to the last."""
    last = case.time_hours.size - step_stride - 1
    return np.unique(np.linspace(min(step_stride, last), last, APPROXIMATION_ORIGINS).round().astype(int))


def increment_targets(case: TransientReferenceCase, *, time_step_h: float) -> Tensor:
    """Return :data:`APPROXIMATION_ORIGINS` state increments ``[origin, channel, y, x]``, evenly spaced from the second model step to the last."""
    step_stride = model_step_stride(case, time_step_h)
    states, origins = strided_states(case, 1).to(torch.float64), _target_origins(case, step_stride)
    return states[origins + step_stride] - states[origins]


def encoded_transitions(case: TransientReferenceCase, *, scaling: TrainScaling, time_step_h: float) -> tuple[Tensor, Tensor]:
    """Return the inputs a network sees at the starts of :func:`increment_targets`, its states first, and the scaled increments it learns there."""
    contract, origins = datasets.contracts.transient, _target_origins(case, model_step_stride(case, time_step_h))
    step, hours = contract.TRANSIENT_STEP_CONTRACT, case.time_hours[origins]
    static = np.stack([case.static[field.name] for field in step.static_spatial_conditioning])
    given = {
        "current_state": strided_states(case, 1).numpy()[origins],
        "static": np.broadcast_to(static, (origins.size, *static.shape)),
        "boundary": contract.boundary_rows(case.inlet_schedule, hours, hours + time_step_h, T_amb=case.T_amb),
        "scalars": np.tile([case.scalars[field.name] for field in step.scalar_conditioning], (origins.size, 1)),
        "t_n": hours,
        "dt": np.full(origins.size, time_step_h),
    }
    selection = {name: scaling.preprocessing["tensorizer"][name] for name in ("model_inputs", "temporal_conditioning")}
    spec = transient_learning.contracts.TransientTensorizerSpec.from_mapping(selection)
    tensorizer = transient_learning.tensorizer.TransientTensorizer(spec, scaling)
    inputs = tensorizer.assemble_step(**{name: torch.tensor(value, dtype=scaling.dtype) for name, value in given.items()})
    return inputs, scaling.encode_delta(increment_targets(case, time_step_h=time_step_h).to(scaling.dtype))


def stride_floor(case: TransientReferenceCase, *, time_steps_h: Sequence[float]) -> pd.DataFrame:
    """
    Tabulate the full-grid reconstruction error of each :data:`component_checks_sources.TRAINING_GRIDS` view of one case.

    Returns
    -------
    pandas.DataFrame
        Rows with ``case``, ``stride``, ``step_h``, ``field`` and ``max_normalized_rmse``, the maximum over stored times. ``step_h`` zero stands
        for the states themselves, every step of ``time_steps_h`` for the changes over it from every stored start; a case shorter than a step
        has no row for it.

    Notes
    -----
    Predictions of a stride run are restored to the full grid the same way, grain water per dry mass, so this is the error such a run keeps
    there with a perfect network. The changes are those between two restored states, as in a rollout; a single step from a stored state keeps
    the error of the states.

    """
    grid, density = learning.inference.grid, torch.from_numpy(case.static["rho_bu_dry"])
    lags = {0.0: 0, **{step_h: domain.time_axis.step_stride(step_h, case.stored_interval_h) for step_h in time_steps_h}}
    rows: list[dict[str, object]] = []
    for stride in sources.TRAINING_GRIDS:
        view = datasets.contracts.grid.resolve_spatial_representation((density.shape[0], density.shape[1]), stride)
        for name, values in case.states.items():
            states, dry = torch.from_numpy(values), density if name in ("w_surf", "w_int") else None
            for step_h, lag in lags.items():
                if lag >= case.time_hours.size:
                    continue
                channel = states[lag:] - states[:-lag] if lag else states
                rebuilt = grid.restore_full_grid(grid.at_grid_points(channel, view), view, density=dry)
                rmse = (rebuilt - channel).square().mean(dim=(-2, -1)).sqrt()
                scale = float(channel.square().mean().sqrt() if lag else channel.std())
                error = float(steady.relative_to(float(rmse.max()), scale))
                rows.append({"case": case.case_id, "stride": stride, "step_h": step_h, "field": name, "max_normalized_rmse": error})
    return pd.DataFrame(rows)
