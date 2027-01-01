"""Serve explicit physical transient-drying inference from completed run evidence.

Responsibilities:
  - Reconstruct a transient model, tensorizer, and fitted scaling artifact from one completed run
  - Refuse saved weights whose recorded model digest differs from the running model code before building any state
  - Validate explicit physical request evidence of one model step once, each row one chain
  - Admit a request's step as a trained or an explicitly untrained step of the run and record both in every result
  - Apply the admitted airflow-source policy without mutating caller tensors
  - Execute stateless or recurrent model calls at the points of the context's grid alone and return the physical states,
    restored to the full canonical grid of the request, with factual timing
  - Build the hidden state of recurrent models over reference prefixes for warm one-step and rolling-origin diagnostics
  - Carry an already loaded steady airflow model on the context's device, under the transient run's numerics

Design principles:
  - Completed-run admission is the sole persisted-artifact read boundary; a run without ``data.time_steps_h`` is refused
  - A step outside the trained steps runs only under the explicit ``untrained_step`` mode, never silently
  - Tensorizer and scaling artifacts remain authoritative for channel assembly and reconstruction
  - A recurrent request starts with no hidden state and carries it only within that request, unless the caller passes one
    built over the earlier part of the same trajectory
  - The grid of the prediction belongs to the context, the training grid unless the context was built for another stride
  - Fed-back and hidden states stay at the points of that grid; a rollout that continues a restored state reads back exactly them
  - Model timing excludes request validation, transfer, tensorization, scaling, reconstruction and restoration

This module does NOT:
  - Load Dataset packages, resolve saved splits, or refit scaling state
  - Alter the steady inference tuple API
  - Claim speedup, benchmark performance, or execute training
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from torch import nn

from src import common, datasets, domain, experiments, learning
from src.learning.models import learning_models_factory as model_factory
from src.learning.transient import learning_transient_rollout as rollout
from src.learning.transient.learning_transient_contracts import TransientTensorizerSpec, steps_end_at, times_agree
from src.learning.transient.learning_transient_tensorizer import TransientTensorizer

from . import learning_inference_grid as inference_grid

if TYPE_CHECKING:
    from src.datasets.contracts.dataset_contracts_grid import SpatialRepresentation

    from .learning_inference import SteadyModelContext

_MODEL_CHANGED_REMEDY = "evaluate it with the model code it was trained with or train a new run with --revision <label>"
_TIME_ATOL = domain.time_axis.TIME_TOLERANCE_H
AirflowSource = Literal["comsol_reference", "external"]
TransientStepMode = Literal["trained_step", "untrained_step"]
_STEP_MODES = ("trained_step", "untrained_step")


@dataclass(frozen=True, slots=True)
class TransientInferenceContext:
    """
    Hold one completed-run transient model, its trained model steps in hours, and its admitted preprocessing evidence.

    ``stride`` is that of the grid it predicts on, ``None`` the one of its training.
    """

    model: nn.Module
    tensorizer: TransientTensorizer
    scaling: datasets.preprocessing.normalization.TrainScaling
    device: torch.device
    model_kind: rollout.ModelKind
    precision: Literal["float32"]
    trained_steps_h: tuple[float, ...]
    airflow_model: SteadyModelContext | None = None
    stride: int | None = None

    @property
    def grid(self) -> SpatialRepresentation:
        """Return the grid on which the network runs, as a view of the full canonical grid of requests and results."""
        return inference_grid.prediction_grid(self.scaling, self.stride)


@dataclass(frozen=True, slots=True)
class TransientPreparedRequest:
    """
    Hold one transient request of one model step on its inference device, as :func:`prepare_transient_request` admitted it.

    ``state`` is on the full canonical grid, ``static`` holds the grid points the network reads. ``dry_density`` is the full-grid dry bulk
    density ``[B,1,1,Y,X]`` that restores the grain water of a coarser grid, ``None`` on the full one.
    """

    context: TransientInferenceContext
    state: torch.Tensor
    static: torch.Tensor
    dry_density: torch.Tensor | None
    boundary: torch.Tensor
    scalars: torch.Tensor
    t_n: torch.Tensor
    t_next: torch.Tensor
    dt: torch.Tensor
    step_h: float
    step_mode: TransientStepMode

    @property
    def length(self) -> int:
        """Return the exact request transition count."""
        return int(self.boundary.shape[1])


@dataclass(frozen=True, slots=True)
class TransientTiming:
    """Describe factual elapsed model-call time for one transient request at its model step and step mode."""

    model_seconds: float
    device: str
    precision: Literal["float32"]
    mode: Literal["one_step", "autonomous_rollout"]
    model_calls: int
    step_h: float
    step_mode: TransientStepMode


@dataclass(frozen=True, slots=True)
class TransientRolloutResult:
    """
    Return autonomous physical states, raw model outputs, model timing and the hidden state after the last call.

    ``output_form`` is the run's ``model.output`` and says what the raw ``scaled_deltas`` are: ``increment``, the scaled increments, or
    ``state``, the next states before the water bound in the Train state scaling. ``decoded_deltas`` are physical increments in either form.
    """

    states: torch.Tensor
    scaled_deltas: torch.Tensor
    output_form: str
    timing: TransientTiming
    decoded_deltas: torch.Tensor
    prediction_available: torch.Tensor
    final_hidden: object | None = None


@dataclass(frozen=True, slots=True)
class TransientTeacherForcedResult:
    """
    Return warm one-step diagnostics over a reference trajectory.

    Step ``k`` predicts from the reference state ``k`` with the hidden state
    built over reference steps ``0..k-1``. ``captured_hidden`` maps requested
    step counts to that state; ``0`` is the model's own initial state.
    ``output_form`` says what the raw ``scaled_deltas`` are, as in
    :class:`TransientRolloutResult`; ``decoded_deltas`` are physical increments in either form.
    """

    next_states: torch.Tensor
    scaled_deltas: torch.Tensor
    output_form: str
    decoded_deltas: torch.Tensor
    step_seconds: tuple[float, ...]
    timing: TransientTiming
    captured_hidden: Mapping[int, object | None]


_STATE_BATCH_RANK = 4
_STATE_CHANNEL_COUNT = 4
_BOUNDARY_CHANNEL_COUNT = len(datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.step_boundary_conditioning)
_SCALAR_CHANNEL_COUNT = len(datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.scalar_conditioning)
_BOUNDARY_BATCH_RANK = 3
_WATER_START = [field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.dynamic_state].index("w_surf")  # w_int follows it
_DENSITY_INDEX = [field.name for field in datasets.contracts.transient.TRANSIENT_STEP_CONTRACT.static_spatial_conditioning].index("rho_bu_dry")


def _place_model_float32(model: nn.Module, *, device: torch.device) -> nn.Module:
    """Place real and complex model state at float32-equivalent precision."""
    model.to(device=device)
    converted_state: dict[str, object] = {}
    for name, value in model.state_dict().items():
        if not isinstance(value, torch.Tensor):
            converted_state[name] = value
        elif value.is_complex():
            converted_state[name] = value.to(device=device, dtype=torch.complex64)
        elif value.is_floating_point():
            converted_state[name] = value.to(device=device, dtype=torch.float32)
        else:
            converted_state[name] = value.to(device=device)
    model.load_state_dict(converted_state, strict=True, assign=True)
    for name, value in (*model.named_parameters(), *model.named_buffers()):
        if value.device != device:
            msg = f"Transient inference model tensor {name!r} is not on the resolved device."
            raise RuntimeError(msg)
        expected = torch.complex64 if value.is_complex() else torch.float32 if value.is_floating_point() else value.dtype
        if value.dtype != expected:
            msg = f"Transient inference model tensor {name!r} violates float32-equivalent precision."
            raise RuntimeError(msg)
    return model


def _trained_steps(config: Mapping[str, Any]) -> tuple[float, ...]:
    """Return the run's trained model steps in hours from its resolved ``data.time_steps_h``."""
    data = config.get("data")
    steps = data.get("time_steps_h") if isinstance(data, Mapping) else None
    if (
        not isinstance(steps, (list, tuple))
        or not steps
        or any(isinstance(step, bool) or not isinstance(step, (int, float)) or not float(step) > _TIME_ATOL for step in steps)
    ):
        msg = "Completed transient run lacks positive data.time_steps_h; runs trained before model steps in hours are not read. Retrain it."
        raise RuntimeError(msg)
    return tuple(float(step) for step in steps)


def _step_mode(context: TransientInferenceContext, step_h: float) -> TransientStepMode:
    """
    Return the mode the request step ``step_h`` runs under: ``trained_step`` for one of the context's trained steps, else ``untrained_step``.

    The declared float64 step names the step, compared with the configured trained steps within the time tolerance
    alone; the float32 ``dt``, whose resolution is coarser than the tolerance above about 8 h, is only evidence checked
    against it, so a step one float32 unit off a trained step is never taken for that step.
    """
    return "trained_step" if any(abs(step_h - step) <= _TIME_ATOL for step in context.trained_steps_h) else "untrained_step"


def _admit_step(context: TransientInferenceContext, step_h: float, step_mode: object) -> TransientStepMode:
    """Admit the declared request step ``step_h`` under its explicit mode against the context's trained steps."""
    if step_mode not in _STEP_MODES:
        msg = f"step_mode must be one of {list(_STEP_MODES)}, got {step_mode!r}."
        raise ValueError(msg)
    if _step_mode(context, step_h) != step_mode:
        relation = "is not" if step_mode == "trained_step" else "is"
        msg = f"Request step {step_h} h {relation} one of the trained steps {list(context.trained_steps_h)} h, so it is not a {step_mode} request."
        raise ValueError(msg)
    return cast("TransientStepMode", step_mode)


def build_transient_inference_context(
    *,
    completed: Mapping[str, Any],
    device: str | torch.device = "cpu",
    airflow_model: SteadyModelContext | None = None,
    checkpoint: Literal["best", "last"] = "best",
    stride: int | None = None,
) -> TransientInferenceContext:
    """
    Build one inference context from already admitted completed-run evidence, with the weights of its best or last checkpoint.

    The caller retains ownership of completed-run admission. This construction
    checks that the weights are of the running model code and that the scaling
    belongs to the run's tensorizer.
    An ``airflow_model`` (a steady run that predicts the airflow of condition C) is
    loaded before this call, so the transient run's numerics set here also govern
    its forwards; it must sit on the context's device. The network predicts on
    every ``stride``-th node as :func:`learning_inference_grid.admit_stride`
    admitted it, for ``None`` on its training grid.
    """
    config = completed.get("config")
    if not isinstance(config, Mapping) or config.get("task") != "transient_drying":
        msg = "Transient inference requires admitted completed transient_drying evidence."
        raise RuntimeError(msg)
    # Loading the weights continues the trained computation, so the recorded model code must be the running one.
    common.code_identity.require_current_implementation(
        learning.training.checkpoint.MODEL_PROJECTIONS["transient_drying"],
        config["producer"]["model_sha256"],
        unit=f"Run {completed['scientific_run_name']}",
        remedy=_MODEL_CHANGED_REMEDY,
    )
    trained_steps_h = _trained_steps(config)
    scaling = datasets.preprocessing.normalization.TrainScaling.from_state_dict(completed["normalizer_state"])
    resolved_device = device if isinstance(device, torch.device) else learning.device.resolve_device(device, path="transient inference device").device
    if airflow_model is not None and airflow_model.device != resolved_device:
        msg = f"Airflow model of run {airflow_model.run_name} is on {airflow_model.device}, not on the transient device {resolved_device}."
        raise ValueError(msg)
    scaling = scaling.to(resolved_device)
    spec = TransientTensorizerSpec.from_mapping(
        {"model_inputs": config["model_inputs"], "temporal_conditioning": config["temporal"]["temporal_conditioning"]}
    )
    if spec.as_dict() != scaling.preprocessing.get("tensorizer"):
        msg = "Completed transient config tensorizer disagrees with admitted scaling artifact."
        raise RuntimeError(msg)
    # The run's numerics hold for its predictions too; artifact generation can start in a fresh process.
    experiments.run.configure_numerics(bool(config["run"]["deterministic"]))
    model_config = config["model"]
    model = model_factory.build_model(dict(config), device=resolved_device)
    model.load_state_dict(completed[f"{checkpoint}_checkpoint"]["model_state_dict"], strict=True)
    model = _place_model_float32(model, device=resolved_device)
    model.eval()
    return TransientInferenceContext(
        model=model,
        tensorizer=TransientTensorizer(spec, scaling, nonnegative_water=model_config["nonnegative_water"], output=model_config["output"]),
        scaling=scaling,
        device=resolved_device,
        model_kind=model_config["kind"],
        precision="float32",
        trained_steps_h=trained_steps_h,
        airflow_model=airflow_model,
        stride=stride,
    )


def _require_request_tensor(value: object, *, label: str) -> torch.Tensor:
    """Require one finite float32 tensor without moving or copying caller data."""
    if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
        msg = f"Transient inference {label} must be one torch.float32 tensor."
        raise TypeError(msg)
    if not bool(torch.isfinite(value).all().item()):
        msg = f"Transient inference {label} must contain only finite values."
        raise ValueError(msg)
    return value


def _request_step(*, t_n: torch.Tensor, t_next: torch.Tensor, dt: torch.Tensor, step_h: object) -> float:
    """Return the declared model step in hours of request times ``[B,L]`` whose every row is one chain at that step."""
    step = domain.time_axis.positive_hours(step_h, label="request step_h")
    if not step > _TIME_ATOL or not times_agree(dt, step) or not steps_end_at(t_n, dt, t_next):
        msg = "Transient inference requires one positive model step per request: every dt equal to step_h and dt = t_next - t_n."
        raise ValueError(msg)
    if not times_agree(t_next[:, :-1], t_n[:, 1:]):
        msg = "Transient inference requires one chain per request row: every t_n must equal the previous t_next."
        raise ValueError(msg)
    return step


def _validate_request(
    *,
    state: torch.Tensor,
    static: torch.Tensor,
    boundary: torch.Tensor,
    scalars: torch.Tensor,
    t_n: torch.Tensor,
    t_next: torch.Tensor,
    dt: torch.Tensor,
    step_h: object,
    external_airflow: torch.Tensor | None,
    airflow_source: AirflowSource,
    spatial_shape: tuple[int, int],
    horizon: float,
) -> float:
    """Validate exact source-side physical transient request evidence and return its declared model step in hours."""
    tensors = {
        "state": state,
        "static": static,
        "boundary": boundary,
        "scalars": scalars,
        "t_n": t_n,
        "t_next": t_next,
        "dt": dt,
    }
    for label, value in tensors.items():
        _require_request_tensor(value, label=label)
    if state.ndim != _STATE_BATCH_RANK or state.shape[1] != _STATE_CHANNEL_COUNT:
        msg = "Transient inference state must have shape [B,4,Y,X]."
        raise ValueError(msg)
    batch_size, _, height, width = state.shape
    if min(batch_size, height, width) < 1:
        msg = "Transient inference state must have non-empty B, Y, and X axes."
        raise ValueError(msg)
    if (height, width) != spatial_shape:
        msg = "Transient inference state spatial shape must match the run's full canonical grid."
        raise ValueError(msg)
    if static.shape != (batch_size, 7, height, width):
        msg = "Transient inference static must have shape [B,7,Y,X]."
        raise ValueError(msg)
    if (
        boundary.ndim != _BOUNDARY_BATCH_RANK
        or boundary.shape[0] != batch_size
        or boundary.shape[2] != _BOUNDARY_CHANNEL_COUNT
        or boundary.shape[1] < 1
    ):
        msg = f"Transient inference boundary must have non-empty shape [B,L,{_BOUNDARY_CHANNEL_COUNT}]."
        raise ValueError(msg)
    length = int(boundary.shape[1])
    if scalars.shape != (batch_size, _SCALAR_CHANNEL_COUNT):
        msg = f"Transient inference scalars must have shape [B,{_SCALAR_CHANNEL_COUNT}]."
        raise ValueError(msg)
    if any(value.shape != (batch_size, length) for value in (t_n, t_next, dt)):
        msg = "Transient inference t_n, t_next, and dt must each have shape [B,L]."
        raise ValueError(msg)
    source_device = state.device
    if any(value.device != source_device for value in tensors.values()):
        msg = "Transient inference request tensors must share one source device."
        raise ValueError(msg)
    if airflow_source == "external":
        external = _require_request_tensor(external_airflow, label="external_airflow")
        if external.shape != (batch_size, 3, height, width) or external.device != source_device:
            msg = "external_airflow must have shape [B,3,Y,X] on the request source device."
            raise ValueError(msg)
    elif external_airflow is not None:
        msg = "comsol_reference airflow does not accept external_airflow."
        raise ValueError(msg)
    step = _request_step(t_n=t_n, t_next=t_next, dt=dt, step_h=step_h)
    if bool((t_n < -_TIME_ATOL).any()) or bool((t_next > horizon + _TIME_ATOL).any()):
        msg = "Transient inference time evidence must remain within the admitted scaling horizon."
        raise ValueError(msg)
    return step


def _owned_runtime_inputs(
    *,
    context: TransientInferenceContext,
    state: torch.Tensor,
    static: torch.Tensor,
    boundary: torch.Tensor,
    scalars: torch.Tensor,
    t_n: torch.Tensor,
    t_next: torch.Tensor,
    dt: torch.Tensor,
    external_airflow: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Place validated request data on the context device, static fields at its grid points and an external airflow in place of theirs."""
    static = inference_grid.at_grid_points(static, context.grid)
    runtime_values = tuple(value.to(device=context.device, dtype=torch.float32) for value in (state, static, boundary, scalars, t_n, t_next, dt))
    runtime_state, runtime_static, runtime_boundary, runtime_scalars, runtime_t_n, runtime_t_next, runtime_dt = runtime_values
    if external_airflow is not None:
        runtime_airflow = inference_grid.at_grid_points(external_airflow, context.grid).to(
            device=context.device,
            dtype=torch.float32,
        )
        runtime_static = runtime_static.clone()
        runtime_static[:, 2:5] = runtime_airflow
    return runtime_state, runtime_static, runtime_boundary, runtime_scalars, runtime_t_n, runtime_t_next, runtime_dt


def prepare_transient_request(
    context: TransientInferenceContext,
    *,
    state: torch.Tensor,
    static: torch.Tensor,
    boundary: torch.Tensor,
    scalars: torch.Tensor,
    t_n: torch.Tensor,
    t_next: torch.Tensor,
    dt: torch.Tensor,
    step_h: float,
    step_mode: TransientStepMode = "trained_step",
    airflow_source: AirflowSource = "comsol_reference",
    external_airflow: torch.Tensor | None = None,
) -> TransientPreparedRequest:
    """
    Strictly validate one request once and place its tensors for reuse.

    A request runs one model step, declared as the float64 ``step_h`` the caller configured:
    every ``dt`` agrees with it within the time tolerance plus the float rounding of both,
    ``t_n + dt`` ends at ``t_next`` within it plus the rounding of the float operands, and
    each row is one chain whose joints agree within the tolerance alone. ``state``, ``static``
    and ``external_airflow`` come on the full canonical grid, whatever the grid of the prediction.
    ``step_mode="trained_step"`` requires ``step_h`` to be one of the context's trained
    steps within the tolerance, ``"untrained_step"`` requires it to be none of them; the
    step and its mode are recorded in the prepared request and every result's timing.

    Raises
    ------
    ValueError
        If the request evidence is malformed, holds more than one step, or its step
        contradicts ``step_mode``.

    """
    step = _validate_request(
        state=state,
        static=static,
        boundary=boundary,
        scalars=scalars,
        t_n=t_n,
        t_next=t_next,
        dt=dt,
        step_h=step_h,
        external_airflow=external_airflow,
        airflow_source=airflow_source,
        spatial_shape=context.grid.source_shape,
        horizon=context.scaling.regular_horizon,
    )
    resolved_mode = _admit_step(context, step, step_mode)
    values = _owned_runtime_inputs(
        context=context,
        state=state,
        static=static,
        boundary=boundary,
        scalars=scalars,
        t_n=t_n,
        t_next=t_next,
        dt=dt,
        external_airflow=external_airflow,
    )
    owned = tuple(value.clone() for value in values)
    runtime_state, runtime_static, runtime_boundary, runtime_scalars, runtime_t_n, runtime_t_next, runtime_dt = owned
    coarse = context.grid.spatial_stride > 1
    return TransientPreparedRequest(
        context=context,
        state=runtime_state,
        static=runtime_static,
        dry_density=static[:, _DENSITY_INDEX, None, None].to(context.device, copy=True) if coarse else None,
        boundary=runtime_boundary,
        scalars=runtime_scalars,
        t_n=runtime_t_n,
        t_next=runtime_t_next,
        dt=runtime_dt,
        step_h=step,
        step_mode=resolved_mode,
    )


def _require_prepared_request(
    context: TransientInferenceContext,
    request: TransientPreparedRequest,
) -> None:
    """Require one request prepared for exactly the active inference context."""
    if request.context is not context:
        msg = "Prepared transient request must belong to the exact inference context."
        raise TypeError(msg)


def window_transient_prepared_request(
    request: TransientPreparedRequest,
    *,
    origin: int,
    length: int,
    state: torch.Tensor | None = None,
) -> TransientPreparedRequest:
    """Return one zero-copy case-local window from already-admitted runtime inputs."""
    if (
        isinstance(origin, bool)
        or not isinstance(origin, int)
        or isinstance(length, bool)
        or not isinstance(length, int)
        or origin < 0
        or length < 1
        or origin + length > request.length
    ):
        msg = "Prepared transient window must lie inside the admitted request."
        raise ValueError(msg)
    selected_state = request.state if state is None else state
    if origin and state is None:
        msg = "A nonzero prepared transient origin requires its exact current state."
        raise ValueError(msg)
    if (
        not isinstance(selected_state, torch.Tensor)
        or selected_state.shape != request.state.shape
        or selected_state.device != request.context.device
        or selected_state.dtype != torch.float32
    ):
        msg = "Prepared transient window state contradicts runtime shape or placement."
        raise ValueError(msg)
    stop = origin + length
    return replace(
        request,
        state=selected_state,
        boundary=request.boundary[:, origin:stop],
        t_n=request.t_n[:, origin:stop],
        t_next=request.t_next[:, origin:stop],
        dt=request.dt[:, origin:stop],
    )


class _ModelCallTimer:
    """Measure only dispatched model calls and synchronize CUDA once per request."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._cpu_calls: list[float] = []
        self._cuda_events: list[tuple[Any, Any]] = []

    def measure(self, invoke: Callable[[], object]) -> object:
        """Measure one model dispatch without input assembly or state reconstruction."""
        if self._device.type == "cuda":
            stream = torch.cuda.current_stream(self._device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            result = invoke()
            end.record(stream)
            self._cuda_events.append((start, end))
            return result
        started = perf_counter()
        result = invoke()
        self._cpu_calls.append(perf_counter() - started)
        return result

    def call_seconds(self) -> tuple[float, ...]:
        """Return model-only seconds of every measured call after one bounded completion wait."""
        if self._device.type == "cuda":
            if not self._cuda_events:
                return ()
            self._cuda_events[-1][1].synchronize()
            calls = tuple(float(start.elapsed_time(end)) / 1000.0 for start, end in self._cuda_events)
        else:
            calls = tuple(self._cpu_calls)
        if any(seconds < 0.0 for seconds in calls):
            msg = "Transient inference measured negative model time."
            raise RuntimeError(msg)
        return calls

    def finish(self) -> float:
        """Return aggregate model-only seconds after one bounded completion wait."""
        return sum(self.call_seconds())


def _timing(*, seconds: float, request: TransientPreparedRequest, mode: Literal["one_step", "autonomous_rollout"], calls: int) -> TransientTiming:
    """Build factual timing metadata of one request, with its step and mode, without derived performance claims."""
    return TransientTiming(
        model_seconds=seconds,
        device=str(request.context.device),
        precision=request.context.precision,
        mode=mode,
        model_calls=calls,
        step_h=request.step_h,
        step_mode=request.step_mode,
    )


def _restored_chain(
    request: TransientPreparedRequest, states: torch.Tensor, outputs: torch.Tensor, increments: torch.Tensor, *, currents: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return next states, raw outputs and decoded increments ``[B,L,4,Y,X]`` of the context's grid points on the full grid.

    States are bilinear between the grid points, their grain water per dry mass; the raw outputs are bilinear as they are. ``currents``
    holds the full-grid states the first steps start from; every later step starts from the restored state before it. The increment
    between the grid points leads from that state to the restored next one, and in the output form ``increment`` that state is, as at the
    grid points, the float32 sum of both, so states and increments agree at every cell however large a diverged value is.
    """
    context, grid = request.context, request.context.grid
    if grid.spatial_stride == 1:
        return states, outputs, increments
    air, water = states[:, :, :_WATER_START], states[:, :, _WATER_START:]
    restored = (inference_grid.restore_full_grid(air, grid), inference_grid.restore_full_grid(water, grid, density=request.dry_density))
    full_states = torch.cat(restored, dim=2)
    full_increments = torch.empty_like(full_states)
    for index in range(states.shape[1]):
        current = currents[:, index] if index < currents.shape[1] else full_states[:, index - 1]
        full_increments[:, index] = full_states[:, index] - current
        if context.tensorizer.output == "increment":
            full_states[:, index] = current + full_increments[:, index]
            inference_grid.at_grid_points(full_states[:, index], grid).copy_(states[:, index])
    inference_grid.at_grid_points(full_increments, grid).copy_(increments)
    full_outputs = inference_grid.restore_full_grid(outputs, grid)
    if context.device.type == "cuda":
        # A caller's wall clock around the rollout then contains the restoration, which no later step waits for.
        torch.cuda.synchronize(context.device)
    return full_states, full_outputs, full_increments


def teacher_forced_prepared_transient_diagnostic(
    context: TransientInferenceContext,
    request: TransientPreparedRequest,
    *,
    reference_states: torch.Tensor,
    capture: Iterable[int] = (),
) -> TransientTeacherForcedResult:
    """
    Predict every step from its reference state while carrying the hidden state of a recurrent model.

    Parameters
    ----------
    context : TransientInferenceContext
        Active inference context.
    request : TransientPreparedRequest
        Admitted request starting at its trajectory's first transition.
    reference_states : torch.Tensor
        Reference current states ``[B,L,4,Y,X]`` for every request step; the
        first equals ``request.state``.
    capture : Iterable[int], optional
        Step counts after which the hidden state is returned.

    Returns
    -------
    TransientTeacherForcedResult
        Raw outputs, reconstructed one-step states, per-call model seconds, and
        the captured states. Stateless models return no hidden state.

    Raises
    ------
    ValueError
        If reference states or capture positions contradict the request.

    """
    _require_prepared_request(context, request)
    expected_shape = (request.state.shape[0], request.length, *request.state.shape[1:])
    if (
        not isinstance(reference_states, torch.Tensor)
        or reference_states.shape != expected_shape
        or reference_states.device != context.device
        or reference_states.dtype != torch.float32
        or not torch.equal(reference_states[:, 0], request.state)
    ):
        msg = "Teacher-forced reference states must align with the prepared request."
        raise ValueError(msg)
    positions = frozenset(capture)
    if any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= request.length for value in positions):
        msg = "Captured hidden-state positions must be step counts within the request."
        raise ValueError(msg)
    if positions and not model_factory.carries_hidden_state(context.model_kind):
        msg = "Stateless transient models expose no hidden state."
        raise ValueError(msg)
    grid_states = inference_grid.at_grid_points(reference_states, context.grid)
    next_states, scaled_deltas, decoded_deltas = (torch.empty_like(grid_states) for _ in range(3))
    hidden: object | None = None
    captured: dict[int, object | None] = {0: None} if 0 in positions else {}
    timer = _ModelCallTimer(context.device)
    with torch.inference_mode():
        for index in range(request.length):
            current = grid_states[:, index]
            step_input = context.tensorizer.assemble_step(
                current,
                request.static,
                request.boundary[:, index],
                request.scalars,
                request.t_n[:, index],
                request.dt[:, index],
            )
            scaled_delta, hidden = rollout.predict_step(
                context.model,
                step_input,
                model_kind=context.model_kind,
                hidden=hidden,
                model_call=timer.measure,
            )
            scaled_delta = scaled_delta.to(device=context.scaling.device, dtype=torch.float32)
            next_state, decoded_delta = context.tensorizer.reconstruct_next_state_diagnostic(current, scaled_delta)
            scaled_deltas[:, index].copy_(scaled_delta)
            decoded_deltas[:, index].copy_(decoded_delta)
            next_states[:, index].copy_(next_state)
            if index + 1 in positions:
                captured[index + 1] = hidden
        next_states, scaled_deltas, decoded_deltas = _restored_chain(request, next_states, scaled_deltas, decoded_deltas, currents=reference_states)
    step_seconds = timer.call_seconds()
    return TransientTeacherForcedResult(
        next_states=next_states,
        scaled_deltas=scaled_deltas,
        output_form=context.tensorizer.output,
        decoded_deltas=decoded_deltas,
        step_seconds=step_seconds,
        timing=_timing(seconds=sum(step_seconds), request=request, mode="one_step", calls=request.length),
        captured_hidden=captured,
    )


def rollout_prepared_transient_autonomous_diagnostic(
    context: TransientInferenceContext,
    request: TransientPreparedRequest,
    *,
    initial_hidden: object | None = None,
) -> TransientRolloutResult:
    """
    Preserve each case's computed prediction prefix and stop that case before non-finite feedback.

    The other cases of the request continue (see :func:`rollout.autonomous_rollout`).
    ``initial_hidden`` continues a hidden state built over the earlier part of the same
    trajectory: over its reference prefix by :func:`teacher_forced_prepared_transient_diagnostic`,
    or over its own predictions, as the ``final_hidden`` of the preceding request.
    """
    _require_prepared_request(context, request)
    timer = _ModelCallTimer(context.device)
    with torch.inference_mode():
        result = rollout.autonomous_rollout(
            context.model,
            context.tensorizer,
            state=inference_grid.at_grid_points(request.state, context.grid),
            static=request.static,
            boundary=request.boundary,
            scalars=request.scalars,
            t_n=request.t_n,
            dt=request.dt,
            model_kind=context.model_kind,
            initial_hidden=initial_hidden,
            model_call=timer.measure,
        )
        states, scaled_deltas, decoded_deltas = _restored_chain(
            request, result.physical_prediction, result.scaled_delta, result.decoded_delta, currents=request.state.unsqueeze(1)
        )
    return TransientRolloutResult(
        states=states,
        scaled_deltas=scaled_deltas,
        output_form=context.tensorizer.output,
        timing=_timing(seconds=timer.finish(), request=request, mode="autonomous_rollout", calls=int(result.prediction_available.any(0).sum())),
        decoded_deltas=decoded_deltas,
        prediction_available=result.prediction_available,
        final_hidden=result.final_hidden,
    )
