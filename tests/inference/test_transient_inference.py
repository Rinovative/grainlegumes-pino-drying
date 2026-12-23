"""Protect completed-run transient inference reconstruction and explicit physical requests.

Responsibilities:
  - Check saved reconstruction, explicit requests, runtime placement, rollout recurrence, and timing
  - Check that a request holds one step, admitted as a trained or an explicitly untrained step and recorded in its results
  - Check that every regular step up to 168 h forms one request, that a joint or a step end that misses by more
    than float32 rounding late in a case is refused, and that a prepared request relabeled after admission is refused
  - Check that weights recorded by other model code are refused before any inference state is built
  - Check that a steady airflow model passed to the context runs under the transient run's numerics on its device

Design principles:
  - Saved scaling is reused without fitting; invalid feedback retains diagnostic evidence

This module does NOT:
  - Train transient models or generate reference physics
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypedDict, cast

import pytest
import torch
from support.scaling import STORED_SCALARS, model_inputs, spatial_view, tensorizer_spec, transient_scaling
from torch import nn

from src import domain, experiments, learning
from src.learning.inference import learning_inference_transient as transient
from src.learning.transient import learning_transient_rollout as rollout
from src.learning.transient.learning_transient_tensorizer import TransientTensorizer

if TYPE_CHECKING:
    from src.datasets.preprocessing.dataset_preprocessing_normalization import TrainScaling

# Float32 resolves 2**-16 h between 128 h and 256 h; times four units apart there are distinct stored times.
_FOUR_FLOAT32_UNITS_LATE_H = 4 * 2.0**-16


class _IncrementModel(nn.Module):
    def __init__(self, *, use_airflow: bool = False, output_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.use_airflow = use_airflow
        self.output_dtype = output_dtype
        self.hidden_inputs: list[object | None] = []
        self.weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.spectral_weight = nn.Parameter(torch.tensor(1.0 + 2.0j, dtype=torch.complex128))

    def forward(self, value: torch.Tensor, **kwargs: object) -> torch.Tensor | tuple[torch.Tensor, int]:
        if value.ndim == 5:
            hidden = kwargs["init_hidden_states"]
            self.hidden_inputs.append(hidden)
            if hidden is not None and not isinstance(hidden, int):
                message = "Synthetic hidden state must be an integer or null."
                raise TypeError(message)
            current = value[:, 0, :4]
            next_hidden = 0 if hidden is None else hidden + 1
            return (current + 1.0).to(self.output_dtype), next_hidden
        if self.use_airflow:
            return value[:, 6:7].expand(-1, 4, -1, -1).to(self.output_dtype)
        return (value[:, :4] + 1.0).to(self.output_dtype)


class _SecondStepNonfiniteModel(_IncrementModel):
    """Emit distinct IEEE invalid values on the second model dispatch."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, value: torch.Tensor, **kwargs: object) -> torch.Tensor:
        output = super().forward(value, **kwargs)
        if not isinstance(output, torch.Tensor):
            message = "Synthetic FNO model unexpectedly returned hidden state."
            raise TypeError(message)
        self.calls += 1
        if self.calls == 2:
            output = output.clone()
            output[:, 0, 0, 0] = float("nan")
            output[:, 1, 0, 0] = float("inf")
            output[:, 2, 0, 0] = float("-inf")
        return output


def _scaling(view: dict[str, int] | None = None, *, horizon: float = 8.0) -> TrainScaling:
    """Return the unit transient scaling of the base model inputs, on a 2 x 3 grid by default."""
    return transient_scaling(spatial_view((2, 3)) if view is None else view, dataset_identity={"synthetic": "inference"}, horizon=horizon)


def _tensorizer(scaling: TrainScaling) -> TransientTensorizer:
    """Return the base tensorizer that the support scaling binds."""
    return TransientTensorizer(tensorizer_spec(), scaling)


def _context(model: nn.Module, *, model_kind: str = "fno", horizon: float = 8.0) -> transient.TransientInferenceContext:
    scaling = _scaling(horizon=horizon)
    return transient.TransientInferenceContext(
        model=model.eval(),
        tensorizer=_tensorizer(scaling),
        scaling=scaling,
        device=torch.device("cpu"),
        model_kind=model_kind,  # type: ignore[arg-type]
        precision="float32",
        training_spatial_shape=scaling.spatial_shape,
        evaluation_spatial_shape=scaling.spatial_shape,
        architecture_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        scaling_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        trained_steps_h=(0.5, 1.0),
    )


class _Request(TypedDict):
    state: torch.Tensor
    static: torch.Tensor
    boundary: torch.Tensor
    scalars: torch.Tensor
    t_n: torch.Tensor
    t_next: torch.Tensor
    dt: torch.Tensor
    step_h: float


def _chain_request(stored_times: torch.Tensor) -> _Request:
    """Return one request row per chain of float64 stored times ``[B, L+1]``, cast to float32 after their difference like the runtime."""
    rows, length = stored_times.shape[0], stored_times.shape[1] - 1
    return {
        "state": torch.zeros(rows, 4, 2, 3),
        "static": torch.arange(7, dtype=torch.float32).view(1, 7, 1, 1).repeat(rows, 1, 2, 3),
        "boundary": torch.zeros(rows, length, 7),
        "scalars": torch.tensor(STORED_SCALARS).repeat(rows, 1),
        "t_n": stored_times[:, :-1].float(),
        "t_next": stored_times[:, 1:].float(),
        "dt": stored_times.diff(dim=1).float(),
        "step_h": float(stored_times[0, 1] - stored_times[0, 0]),
    }


def _request(length: int = 3, *, dt: float = 1.0, start_h: float = 0.0) -> _Request:
    """Return one request of a chain at step ``dt`` from ``start_h``."""
    return _chain_request(start_h + torch.arange(length + 1, dtype=torch.float64).view(1, -1) * dt)


def _producer(*, model_sha256: str | None = None) -> dict[str, str]:
    """Return run producer evidence recording the running transient model code unless another digest is given."""
    digest = learning.training.checkpoint.model_implementation_digest("transient_drying") if model_sha256 is None else model_sha256
    return {"training_sha256": "a" * 64, "model_sha256": digest}


def test_context_refuses_weights_of_other_model_code_before_reading_scaling_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading persisted weights continues the trained computation, so a changed model digest is refused before any state is built."""
    completed = {"scientific_run_name": "run", "config": {"task": "transient_drying", "producer": _producer(model_sha256="0" * 64)}}
    monkeypatch.setattr(transient.model_factory, "build_model", lambda *_args, **_kwargs: pytest.fail("built a model before the guard"))

    with pytest.raises(ValueError, match="model_transient_drying implementation changed"):
        transient.build_transient_inference_context(completed=completed)


def test_completed_loader_uses_admitted_scaling_and_best_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load only admitted transient bundle state and validate its spatial model contract first."""
    scaling = _scaling()
    model = _IncrementModel()
    config: dict[str, Any] = {
        "task": "transient_drying",
        "producer": _producer(),
        "run": {"deterministic": False},
        "data": {"time_steps_h": [0.25, 1.0]},
        "model_inputs": model_inputs(),
        "temporal": {"temporal_conditioning": {"kind": "none"}},
        "model": {"kind": "fno", "nonnegative_water": False, "params": {}},
    }
    completed = {
        "scientific_run_name": "run",
        "config": config,
        "normalizer_state": scaling.state_dict(),
        "best_checkpoint": {"model_state_dict": model.state_dict()},
    }
    observed: list[tuple[dict[str, Any], tuple[int, int]]] = []
    monkeypatch.setattr(experiments.run, "validate_evaluable_run", lambda _run_dir: completed)
    monkeypatch.setattr(transient.model_factory, "validate_transient_model_spatial_shape", lambda cfg, shape: observed.append((cfg, shape)))
    monkeypatch.setattr(transient.model_factory, "build_model", lambda _cfg, *, device: model.to(device))

    context = transient.load_transient_inference_context(run_dir="synthetic", device="cpu")

    assert context.model is model
    assert context.trained_steps_h == (0.25, 1.0)
    assert context.scaling.spatial_shape == (2, 3)
    assert observed == [(config, (2, 3))]
    assert context.model.training is False
    assert context.model.weight.dtype == torch.float32
    assert context.model.spectral_weight.dtype == torch.complex64
    assert context.model.spectral_weight.imag.item() == pytest.approx(2.0)
    monkeypatch.setattr(
        transient.model_factory,
        "validate_transient_model_spatial_shape",
        lambda _config, _shape: (_ for _ in ()).throw(ValueError("invalid spatial modes")),
    )
    with pytest.raises(ValueError, match="spatial modes"):
        transient.load_transient_inference_context(run_dir="synthetic")
    with pytest.raises(ValueError, match="float32"):
        transient.load_transient_inference_context(run_dir="synthetic", precision="float16")
    completed["config"] = {**config, "data": {}}
    with pytest.raises(RuntimeError, match=r"data\.time_steps_h"):
        transient.load_transient_inference_context(run_dir="synthetic")
    monkeypatch.setattr(transient.model_factory, "validate_transient_model_spatial_shape", lambda _config, _shape: None)
    # A config whose switches keep the channel count still names other inputs than the ones the run was fitted on.
    completed["config"] = {**config, "model_inputs": model_inputs(kinetics="rates")}
    with pytest.raises(RuntimeError, match="tensorizer disagrees"):
        transient.load_transient_inference_context(run_dir="synthetic")
    completed["config"] = {**config, "task": "steady_flow"}
    with pytest.raises(RuntimeError, match="transient_drying"):
        transient.load_transient_inference_context(run_dir="synthetic")


def test_context_applies_the_run_numerics_before_building_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Artifact generation can build a context in a fresh process, so the context itself sets float32 and no autotuning."""
    scaling = _scaling()
    model = _IncrementModel()
    config: dict[str, Any] = {
        "task": "transient_drying",
        "producer": _producer(),
        "run": {"deterministic": False},
        "data": {"time_steps_h": [1.0]},
        "model_inputs": model_inputs(),
        "temporal": {"temporal_conditioning": {"kind": "none"}},
        "model": {"kind": "fno", "nonnegative_water": False, "params": {}},
    }
    completed = {
        "scientific_run_name": "run",
        "config": config,
        "normalizer_state": scaling.state_dict(),
        "best_checkpoint": {"model_state_dict": model.state_dict()},
    }
    flags_at_build: list[tuple[bool, bool, bool]] = []

    def build(_cfg: object, *, device: torch.device) -> nn.Module:
        backends = torch.backends
        flags_at_build.append((backends.cuda.matmul.allow_tf32, backends.cudnn.allow_tf32, backends.cudnn.benchmark))
        return model.to(device)

    monkeypatch.setattr(transient.model_factory, "validate_transient_model_spatial_shape", lambda _cfg, _shape: None)
    monkeypatch.setattr(transient.model_factory, "build_model", build)
    # monkeypatch restores every process flag the policy changes, so later tests see the state they started with.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)
    previous_algorithms = torch.are_deterministic_algorithms_enabled()
    try:
        transient.build_transient_inference_context(completed=completed)
    finally:
        torch.use_deterministic_algorithms(previous_algorithms)

    assert flags_at_build == [(False, False, False)]


def test_airflow_model_loaded_before_the_context_runs_under_the_transient_numerics(monkeypatch: pytest.MonkeyPatch) -> None:
    """A steady model of condition C, loaded first under its own run's numerics, ends under the transient run's setting on the same device."""
    scaling = _scaling()
    model = _IncrementModel()
    completed = {
        "scientific_run_name": "run",
        "config": {
            "task": "transient_drying",
            "producer": _producer(),
            "run": {"deterministic": True},
            "data": {"time_steps_h": [1.0]},
            "model_inputs": model_inputs(),
            "temporal": {"temporal_conditioning": {"kind": "none"}},
            "model": {"kind": "fno", "nonnegative_water": False, "params": {}},
        },
        "normalizer_state": scaling.state_dict(),
        "best_checkpoint": {"model_state_dict": model.state_dict()},
    }
    monkeypatch.setattr(transient.model_factory, "validate_transient_model_spatial_shape", lambda _cfg, _shape: None)
    monkeypatch.setattr(transient.model_factory, "build_model", lambda _cfg, *, device: model.to(device))
    # monkeypatch restores every process flag the policy changes.
    for owner, name in ((torch.backends.cudnn, "deterministic"), (torch.backends.cudnn, "benchmark"), (torch.backends.cudnn, "allow_tf32")):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    steady = cast("Any", SimpleNamespace(run_name="steady", device=torch.device("cpu")))
    previous_algorithms = torch.are_deterministic_algorithms_enabled()
    try:
        experiments.run.configure_numerics(False)  # the steady run's own setting, applied while it loaded
        context = transient.build_transient_inference_context(completed=completed, airflow_model=steady)
        deterministic_after = torch.are_deterministic_algorithms_enabled()
        elsewhere = cast("Any", SimpleNamespace(run_name="steady", device=torch.device("meta")))
        with pytest.raises(ValueError, match="not on the transient device"):
            transient.build_transient_inference_context(completed=completed, airflow_model=elsewhere)
    finally:
        torch.use_deterministic_algorithms(previous_algorithms)

    assert context.airflow_model is steady
    assert deterministic_after is True


def test_stride_two_trained_rno_admits_original_grid_without_refitting_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regress the real artifact failure through exact cross-grid model and scaler proof."""
    training_shape, canonical_shape = (3, 5), (5, 9)
    scaling = _scaling(spatial_view(training_shape, stride=2, canonical=canonical_shape))
    model = _IncrementModel()
    observed_model_inputs: list[tuple[int, ...]] = []

    def capture_model_input(_module: nn.Module, args: tuple[object, ...]) -> None:
        value = args[0]
        assert isinstance(value, torch.Tensor)
        observed_model_inputs.append(tuple(value.shape))

    model.register_forward_pre_hook(capture_model_input)
    config: dict[str, Any] = {
        "task": "transient_drying",
        "producer": _producer(),
        "run": {"deterministic": False},
        "data": {"time_steps_h": [1.0]},
        "model_inputs": model_inputs(),
        "temporal": {"temporal_conditioning": {"kind": "none"}},
        "model": {
            "kind": "rno",
            "nonnegative_water": False,
            "params": {"in_channels": 27, "n_modes": [3, 3]},
        },
    }
    completed = {
        "scientific_run_name": "run",
        "config": config,
        "normalizer_state": scaling.state_dict(),
        "best_checkpoint": {"model_state_dict": model.state_dict()},
        "checkpoint_identity": {"epoch": 7},
        "selected_checkpoint_sha256": "b" * 64,
        "selected_checkpoint_epoch": 7,
    }
    monkeypatch.setattr(transient.model_factory, "build_model", lambda _cfg, *, device: model.to(device))

    context = transient.build_transient_inference_context(
        completed=completed,
        evaluation_spatial_shape=canonical_shape,
    )

    assert context.training_spatial_shape == training_shape
    assert context.evaluation_spatial_shape == canonical_shape
    assert context.architecture_spatial_compatibility["decision"] == "SUPPORTED_WITH_CONTRACT"
    assert context.architecture_spatial_compatibility["forward_output_shape_proof"]["output_shape"] == [1, 4, *canonical_shape]
    assert context.scaling_spatial_compatibility["decision"] == "SUPPORTED_WITH_CONTRACT"
    assert context.scaling.spatial_shape == training_shape
    assert context.scaling.digest == scaling.digest

    request: _Request = {
        "state": torch.zeros(1, 4, *canonical_shape),
        "static": torch.zeros(1, 7, *canonical_shape),
        "boundary": torch.zeros(1, 1, 7),
        "scalars": torch.tensor([STORED_SCALARS]),
        "t_n": torch.zeros(1, 1),
        "t_next": torch.ones(1, 1),
        "dt": torch.ones(1, 1),
        "step_h": 1.0,
    }
    result = transient.predict_transient_step(context, **request)
    assert observed_model_inputs == [(1, 1, 27, *canonical_shape), (1, 1, 27, *canonical_shape)]
    assert result.next_state.shape == (1, 4, *canonical_shape)


def test_cross_resolution_incompatibility_fails_before_model_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject retained modes that do not fit the requested grid before case inference."""
    scaling = _scaling(spatial_view((6, 9), stride=2, canonical=(11, 17)))
    model = _IncrementModel()
    completed = {
        "scientific_run_name": "run",
        "config": {
            "task": "transient_drying",
            "producer": _producer(),
            "data": {"spatial_stride": 2, "time_steps_h": [1.0]},
            "model_inputs": model_inputs(),
            "temporal": {"temporal_conditioning": {"kind": "none"}},
            "model": {"kind": "rno", "params": {"in_channels": 20, "n_modes": [4, 4]}},
        },
        "normalizer_state": scaling.state_dict(),
        "best_checkpoint": {"model_state_dict": model.state_dict()},
        "checkpoint_identity": {"epoch": 7},
        "selected_checkpoint_sha256": "b" * 64,
        "selected_checkpoint_epoch": 7,
    }
    monkeypatch.setattr(
        transient.model_factory,
        "build_model",
        lambda *_args, **_kwargs: pytest.fail("incompatible preflight reached model setup"),
    )

    # The four retained Y modes fit the six-row Training grid but exceed the three rows of the requested grid.
    with pytest.raises(ValueError, match=r"modes_y=4 exceeds admitted Y axis 3\b") as refusal:
        transient.build_transient_inference_context(
            completed=completed,
            evaluation_spatial_shape=(3, 5),
        )
    message = str(refusal.value)
    assert f"Training shape={(6, 9)}" in message
    assert f"Evaluation shape={(3, 5)}" in message
    assert "b" * 64 in message  # the selected checkpoint the refusal names


def test_context_rejects_an_optuna_trial_before_reading_scaling_evidence() -> None:
    """A trial keeps no checkpoints, so inference names that instead of failing on the missing scaling evidence."""
    completed = {"config": {"task": "transient_drying", "run": {"layout": {"trial": "0000__study"}}}}

    with pytest.raises(RuntimeError, match="trials keep no checkpoints"):
        transient.build_transient_inference_context(completed=completed)


def test_request_validation_rejects_shape_dtype_placement_and_time_contracts() -> None:
    """Reject malformed physical requests before tensorization or model execution."""
    context = _context(_IncrementModel())
    request = _request()
    bad_dtype: _Request = {**request, "state": request["state"].to(torch.float64)}
    with pytest.raises(TypeError, match="float32"):
        transient.predict_transient_step(context, **bad_dtype)
    bad_shape: _Request = {**request, "boundary": torch.zeros(1, 3, 8)}
    with pytest.raises(ValueError, match="boundary"):
        transient.predict_transient_step(context, **bad_shape)
    bad_time: _Request = {**request, "dt": torch.full((1, 3), 2.0)}
    with pytest.raises(ValueError, match="dt = t_next - t_n"):
        transient.predict_transient_step(context, **bad_time)
    nonfinite: _Request = {**request, "scalars": torch.full((1, 8), float("nan"))}
    with pytest.raises(ValueError, match="finite"):
        transient.predict_transient_step(context, **nonfinite)
    negative_time: _Request = {
        **request,
        "t_n": torch.arange(-1, 2, dtype=torch.float32).view(1, 3),
        "t_next": torch.arange(0, 3, dtype=torch.float32).view(1, 3),
    }
    with pytest.raises(ValueError, match="horizon"):
        transient.predict_transient_step(context, **negative_time)
    past_horizon: _Request = {
        **request,
        "t_n": torch.arange(8, 11, dtype=torch.float32).view(1, 3),
        "t_next": torch.arange(9, 12, dtype=torch.float32).view(1, 3),
    }
    with pytest.raises(ValueError, match="horizon"):
        transient.predict_transient_step(context, **past_horizon)


def test_request_step_is_admitted_by_its_explicit_trained_or_untrained_mode() -> None:
    """A trained step runs as trained_step, any other step only as untrained_step; both are recorded; one request has one step."""
    context = _context(_IncrementModel())
    trained = transient.prepare_transient_request(context, **_request(3, dt=0.5))
    assert (trained.step_h, trained.step_mode) == (0.5, "trained_step")
    timing = transient.rollout_prepared_transient_autonomous(context, trained).timing
    assert (timing.step_h, timing.step_mode) == (0.5, "trained_step")

    with pytest.raises(ValueError, match="is not one of the trained steps"):
        transient.prepare_transient_request(context, **_request(3, dt=0.25))
    untrained = transient.prepare_transient_request(context, **_request(3, dt=0.25), step_mode="untrained_step")
    step = transient.predict_prepared_transient_step(context, transient.window_transient_prepared_request(untrained, origin=0, length=1))
    assert (step.timing.step_h, step.timing.step_mode) == (0.25, "untrained_step")
    with pytest.raises(ValueError, match="is one of the trained steps"):
        transient.prepare_transient_request(context, **_request(3), step_mode="untrained_step")

    mixed = _request(2, dt=0.5)
    mixed["dt"][0, 1] = 1.0
    mixed["t_next"][0, 1] = mixed["t_n"][0, 1] + 1.0
    with pytest.raises(ValueError, match="one positive model step per request"):
        transient.prepare_transient_request(context, **mixed)


def test_the_declared_float64_step_names_the_mode_where_float32_dt_cannot() -> None:
    """
    A step one float32 unit above a 16 h trained step is untrained, though its dt agrees with 16 h at float32 resolution.

    The declared step decides the mode; dt is evidence checked against it, so a declared step its dt does not carry is refused.
    """
    context = dataclasses.replace(_context(_IncrementModel(), horizon=168.0), trained_steps_h=(16.0,))
    near = _request(2, dt=16.0 + 2.0**-19)
    assert transient.prepare_transient_request(context, **near, step_mode="untrained_step").step_mode == "untrained_step"
    with pytest.raises(ValueError, match="is not one of the trained steps"):
        transient.prepare_transient_request(context, **near)
    trained = transient.prepare_transient_request(context, **{**near, "step_h": 16.0})
    assert (trained.step_h, trained.step_mode) == (16.0, "trained_step")
    with pytest.raises(ValueError, match="every dt equal to step_h"):
        transient.prepare_transient_request(context, **{**near, "step_h": 16.5}, step_mode="untrained_step")


@pytest.mark.parametrize("step", [0.1, 0.25, 0.3, 1.0])
def test_every_float32_step_of_a_regular_axis_up_to_168_h_forms_one_request(step: float) -> None:
    """Every transition and joint of a regular axis up to 168 h, as two-transition rows, is one request of that trained step."""
    stored = torch.arange(domain.time_axis.steps_in(168.0, step) + 1, dtype=torch.float64) * step
    context = dataclasses.replace(_context(_IncrementModel(), horizon=168.0), trained_steps_h=(step,))

    prepared = transient.prepare_transient_request(context, **_chain_request(stored.unfold(0, 3, 1)))

    assert (prepared.step_h, prepared.step_mode) == (pytest.approx(step), "trained_step")


def test_a_request_whose_transitions_do_not_join_is_refused() -> None:
    """Rows [167.7, 167.8] and [167.8, 167.9] h, the second moved four float32 units later, each hold dt = 0.1 h but do not join."""
    gap = _request(2, dt=0.1, start_h=167.7)
    gap["t_n"][0, 1] += _FOUR_FLOAT32_UNITS_LATE_H
    gap["t_next"][0, 1] += _FOUR_FLOAT32_UNITS_LATE_H
    with pytest.raises(ValueError, match="one chain"):
        transient.prepare_transient_request(_context(_IncrementModel(), horizon=168.0), **gap, step_mode="untrained_step")


def test_a_request_step_that_misses_its_end_by_more_than_float32_rounding_is_refused() -> None:
    """A 0.10006 h step from 167.9 h ends four float32 units past 168.0 h, beyond the rounding of its operands there."""
    wrong = _request(1, dt=0.1, start_h=167.9)
    wrong["dt"].fill_(0.10006)
    with pytest.raises(ValueError, match="dt = t_next - t_n"):
        transient.prepare_transient_request(_context(_IncrementModel(), horizon=168.0), **wrong, step_mode="untrained_step")


@pytest.mark.parametrize(("dt", "mode", "relabel"), [(0.25, "untrained_step", {"step_mode": "trained_step"}), (0.5, "trained_step", {"step_h": 1.0})])
def test_a_prepared_request_relabeled_after_admission_is_refused(dt: float, mode: transient.TransientStepMode, relabel: dict[str, Any]) -> None:
    """A replaced step or mode keeps the owner token and tensor versions, so both are checked again before execution."""
    context = _context(_IncrementModel())
    relabeled = dataclasses.replace(transient.prepare_transient_request(context, **_request(3, dt=dt), step_mode=mode), **relabel)

    with pytest.raises(RuntimeError, match="disagrees with its admitted step and mode"):
        transient.rollout_prepared_transient_autonomous(context, relabeled)


def test_a_prepared_request_relabeled_in_step_and_mode_together_is_refused_before_execution_and_windowing() -> None:
    """Step and mode replaced together stay consistent with dt and the trained steps, so only the admission record refuses them."""
    context = dataclasses.replace(_context(_IncrementModel(), horizon=168.0), trained_steps_h=(16.0,))
    admitted = transient.prepare_transient_request(context, **_request(2, dt=16.0 + 2.0**-19), step_mode="untrained_step")
    relabeled = dataclasses.replace(admitted, step_h=16.0, step_mode="trained_step")

    with pytest.raises(RuntimeError, match="disagrees with its admitted step and mode"):
        transient.rollout_prepared_transient_autonomous(context, relabeled)
    with pytest.raises(RuntimeError, match="disagrees with its admitted step and mode"):
        transient.window_transient_prepared_request(relabeled, origin=0, length=1)


def test_airflow_policy_preserves_comsol_and_replaces_only_airflow_without_mutation() -> None:
    """Use static u/v/p only when external airflow is explicitly selected."""
    context = _context(_IncrementModel(use_airflow=True))
    request = _request(1)
    static_before = request["static"].clone()
    comsol = transient.predict_transient_step(context, **request)
    external = torch.full((1, 3, 2, 3), 9.0)
    external_result = transient.predict_transient_step(
        context,
        **request,
        airflow_source="external",
        external_airflow=external,
    )
    assert torch.equal(request["static"], static_before)
    assert torch.allclose(comsol.scaled_delta, torch.full((1, 4, 2, 3), 2.0))
    assert torch.allclose(external_result.scaled_delta, torch.full((1, 4, 2, 3), 9.0))
    with pytest.raises(ValueError, match="does not accept"):
        transient.predict_transient_step(context, **request, external_airflow=external)


def test_prepared_request_owns_runtime_tensors_and_windows_without_recopies() -> None:
    """Own admitted inputs once and reuse zero-copy conditioning windows."""
    context = _context(_IncrementModel())
    request = _request(3)
    prepared = transient.prepare_transient_request(context, **request)

    assert prepared.context is context
    assert prepared.state.device == context.device
    assert prepared.state.dtype == torch.float32
    assert prepared.state.data_ptr() != request["state"].data_ptr()
    request["state"].add_(9.0)
    assert torch.count_nonzero(prepared.state) == 0

    current = torch.full_like(prepared.state, 2.0)
    window = transient.window_transient_prepared_request(
        prepared,
        origin=1,
        length=2,
        state=current,
    )
    assert window.static.data_ptr() == prepared.static.data_ptr()
    assert window.boundary.untyped_storage().data_ptr() == prepared.boundary.untyped_storage().data_ptr()
    assert window.boundary.shape == (1, 2, 7)

    result = transient.rollout_prepared_transient_autonomous(context, window)

    assert result.states.device == context.device
    assert result.states.dtype == torch.float32
    assert torch.allclose(result.states[:, 1], torch.full((1, 4, 2, 3), 11.0))


def test_prepared_request_rejects_post_admission_mutation() -> None:
    """Reject mutable prepared evidence before scaler or model execution."""
    context = _context(_IncrementModel())
    prepared = transient.prepare_transient_request(context, **_request(2))
    prepared.static.add_(1.0)

    with pytest.raises(RuntimeError, match="mutated after strict admission"):
        transient.rollout_prepared_transient_autonomous(context, prepared)


def test_diagnostic_rollout_preserves_ieee_values_and_stops_before_invalid_feedback() -> None:
    """Keep raw invalid output, mark its computed prefix, and never feed it back."""
    strict_context = _context(_SecondStepNonfiniteModel())
    strict_request = transient.prepare_transient_request(
        strict_context,
        **_request(3),
    )
    with pytest.raises(FloatingPointError, match="finite"):
        transient.rollout_prepared_transient_autonomous(
            strict_context,
            strict_request,
        )

    model = _SecondStepNonfiniteModel()
    context = _context(model)
    prepared = transient.prepare_transient_request(context, **_request(3))
    result = transient.rollout_prepared_transient_autonomous_diagnostic(
        context,
        prepared,
    )

    assert model.calls == 2
    assert result.timing.model_calls == 2
    assert result.prediction_available is not None
    assert result.prediction_available.tolist() == [[True, True, False]]
    assert result.decoded_deltas is not None
    assert torch.isnan(result.scaled_deltas[0, 1, 0, 0, 0])
    assert torch.isposinf(result.scaled_deltas[0, 1, 1, 0, 0])
    assert torch.isneginf(result.scaled_deltas[0, 1, 2, 0, 0])
    assert torch.isnan(result.states[:, 2]).all()
    assert torch.isnan(result.scaled_deltas[:, 2]).all()
    assert torch.isnan(result.decoded_deltas[:, 2]).all()


def test_one_step_and_autonomous_recurrence_cast_deltas_and_report_cpu_timing() -> None:
    """Reconstruct the non-RNO recurrence from float32 deltas and factual CPU timing."""
    context = _context(_IncrementModel(output_dtype=torch.float64))
    request = _request(3)
    step = transient.predict_transient_step(context, **request)
    rollout = transient.rollout_transient_autonomous(context, **request)
    assert step.scaled_delta.dtype == torch.float32
    assert torch.allclose(step.next_state, torch.ones(1, 4, 2, 3))
    assert torch.allclose(rollout.states[:, 0], torch.ones(1, 4, 2, 3))
    assert torch.allclose(rollout.states[:, 2], torch.full((1, 4, 2, 3), 7.0))
    assert rollout.timing.device == "cpu"
    assert rollout.timing.model_calls == 3
    assert rollout.timing.model_seconds >= 0.0


def test_autonomous_rollout_preallocates_outputs_without_list_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain exact recurrence while avoiding a second full trajectory allocation."""

    class _Tensorizer:
        def assemble_step(
            self,
            current: torch.Tensor,
            _static: torch.Tensor,
            _boundary: torch.Tensor,
            _scalars: torch.Tensor,
            _time: torch.Tensor,
            _dt: torch.Tensor,
        ) -> torch.Tensor:
            return current

        def reconstruct_next_state(
            self,
            current: torch.Tensor,
            delta: torch.Tensor,
        ) -> torch.Tensor:
            return current + delta

    scaling = SimpleNamespace(
        spatial_shape=(2, 3),
        regular_horizon=8.0,
        device=torch.device("cpu"),
    )
    context = transient.TransientInferenceContext(
        model=_IncrementModel().eval(),
        tensorizer=cast("Any", _Tensorizer()),
        scaling=cast("Any", scaling),
        device=torch.device("cpu"),
        model_kind="fno",
        precision="float32",
        training_spatial_shape=(2, 3),
        evaluation_spatial_shape=(2, 3),
        architecture_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        scaling_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        trained_steps_h=(1.0,),
    )
    request = _request(3)
    monkeypatch.setattr(
        torch,
        "stack",
        lambda *_args, **_kwargs: pytest.fail(
            "autonomous inference used list-to-stack accumulation",
        ),
    )

    result = transient.rollout_transient_autonomous(context, **request)

    assert result.states.shape == (1, 3, 4, 2, 3)
    assert result.scaled_deltas.shape == result.states.shape
    assert torch.allclose(result.states[:, 2], torch.full((1, 4, 2, 3), 7.0))


def test_cuda_rollout_timing_preserves_model_call_boundaries_with_one_completion_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Aggregate per-dispatch CUDA events with one bounded completion wait."""

    class _Tensorizer:
        def assemble_step(
            self,
            current: torch.Tensor,
            _static: torch.Tensor,
            _boundary: torch.Tensor,
            _scalars: torch.Tensor,
            _time: torch.Tensor,
            _dt: torch.Tensor,
        ) -> torch.Tensor:
            return current

        def reconstruct_next_state(self, current: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
            return current + delta

    events: list[str] = []

    class _Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing

        def record(self, _stream: object) -> None:
            events.append("record")

        def synchronize(self) -> None:
            events.append("synchronize")

        def elapsed_time(self, _other: object) -> float:
            return 12.5

    request = _request(3)
    scaling = SimpleNamespace(spatial_shape=(2, 3), regular_horizon=8.0, device=torch.device("cpu"))
    context = transient.TransientInferenceContext(
        model=_IncrementModel().eval(),
        tensorizer=cast("Any", _Tensorizer()),
        scaling=cast("Any", scaling),
        device=torch.device("cuda", 7),
        model_kind="fno",
        precision="float32",
        training_spatial_shape=(2, 3),
        evaluation_spatial_shape=(2, 3),
        architecture_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        scaling_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        trained_steps_h=(1.0,),
    )
    monkeypatch.setattr(
        transient,
        "_owned_runtime_inputs",
        lambda **_kwargs: (
            request["state"],
            request["static"],
            request["boundary"],
            request["scalars"],
            request["t_n"],
            request["t_next"],
            request["dt"],
        ),
    )
    monkeypatch.setattr(
        transient,
        "_require_prepared_request",
        lambda _context, _request: None,
    )
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: pytest.fail("rollout used global CUDA synchronization"))

    result = transient.rollout_transient_autonomous(context, **request)

    assert events == ["record", "record", "record", "record", "record", "record", "synchronize"]
    assert result.timing.model_seconds == pytest.approx(0.0375)
    assert result.timing.model_calls == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
def test_cuda_runtime_prepares_cpu_request_and_retains_rollout_state() -> None:
    """Move one CPU request once and retain model and rollout tensors on the runtime device."""
    device = torch.device("cuda", torch.cuda.current_device())
    model = _IncrementModel().to(device).eval()
    scaling = _scaling().to(device)
    context = transient.TransientInferenceContext(
        model=model,
        tensorizer=_tensorizer(scaling),
        scaling=scaling,
        device=device,
        model_kind="fno",
        precision="float32",
        training_spatial_shape=(2, 3),
        evaluation_spatial_shape=(2, 3),
        architecture_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        scaling_spatial_compatibility={"decision": "SUPPORTED_EXACTLY"},
        trained_steps_h=(1.0,),
    )
    model_input_devices: list[torch.device] = []

    def capture_model_input(_module: nn.Module, args: tuple[object, ...]) -> None:
        value = args[0]
        assert isinstance(value, torch.Tensor)
        model_input_devices.append(value.device)

    handle = model.register_forward_pre_hook(capture_model_input)
    request = _request(3)

    try:
        result = transient.rollout_transient_autonomous(context, **request)
    finally:
        handle.remove()

    request_tensors = (
        request["state"],
        request["static"],
        request["boundary"],
        request["scalars"],
        request["t_n"],
        request["t_next"],
        request["dt"],
    )
    assert all(value.device.type == "cpu" for value in request_tensors)
    assert model_input_devices == [device, device, device]
    assert result.states.device == device
    assert result.scaled_deltas.device == device


@pytest.mark.parametrize("model_kind", ["rno", "urno"])
def test_recurrent_models_carry_hidden_within_each_rollout_and_reset_between_public_requests(model_kind: str) -> None:
    """Keep the state of a recurrent model request-local while FNO/UNO remain stateless."""
    model = _IncrementModel()
    context = _context(model, model_kind=model_kind)
    request = _request(3)
    first = transient.rollout_transient_autonomous(context, **request)
    second = transient.rollout_transient_autonomous(context, **request)
    assert first.states.shape == (1, 3, 4, 2, 3)
    assert second.states.shape == first.states.shape
    assert model.hidden_inputs == [None, 0, 1, None, 0, 1]


def test_predict_step_rejects_nonfloating_outputs_and_times_only_model_invocation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep model timing wrappers outside input/output validation while rejecting invalid outputs."""
    input_value = torch.zeros(1, 5, 2, 3)

    class _OutputModel(nn.Module):
        def __init__(self, output: torch.Tensor, events: list[str] | None = None) -> None:
            super().__init__()
            self.output = output
            self.events = events

        def forward(self, _value: torch.Tensor) -> torch.Tensor:
            if self.events is not None:
                self.events.append("model")
            return self.output

    for output in (torch.zeros(1, 4, 2, 3, dtype=torch.int64), torch.zeros(1, 4, 2, 3, dtype=torch.complex64)):
        with pytest.raises(TypeError, match="real floating"):
            rollout.predict_step(_OutputModel(output), input_value, model_kind="fno", hidden=None)

    events: list[str] = []
    original_require_prediction = rollout._require_prediction

    def observe_validation(value: object, *, batch_size: int, height: int, width: int) -> torch.Tensor:
        events.append("validation")
        return original_require_prediction(value, batch_size=batch_size, height=height, width=width)

    def timing_wrapper(invoke: object) -> object:
        events.append("before")
        result = invoke()  # type: ignore[operator]
        events.append("after")
        return result

    monkeypatch.setattr(rollout, "_require_prediction", observe_validation)
    prediction, hidden = rollout.predict_step(
        _OutputModel(torch.zeros(1, 4, 2, 3), events),
        input_value,
        model_kind="fno",
        hidden=None,
        model_call=timing_wrapper,
    )
    assert prediction.shape == (1, 4, 2, 3)
    assert hidden is None
    assert events == ["before", "model", "after", "validation"]


def test_registered_airflow_default_rejects_task_policy_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve the default only from the transient TaskSpec and fail if it changes."""
    context = _context(_IncrementModel())
    monkeypatch.setattr(transient.domain.tasks.registry, "get_task", lambda _task_id: SimpleNamespace(training_airflow_source="external"))
    with pytest.raises(RuntimeError, match="comsol_reference"):
        transient.predict_transient_step(context, **_request(1))


@pytest.mark.parametrize("model_kind", ["rno", "urno"])
def test_warm_teacher_forced_diagnostic_builds_the_reference_prefix_state(model_kind: str) -> None:
    """Predict every step from its reference state and continue rolling origins from the captured state."""
    model = _IncrementModel()
    context = _context(model, model_kind=model_kind)
    request = transient.prepare_transient_request(context, **_request(3))
    reference = torch.stack([torch.full((1, 4, 2, 3), float(step)) for step in range(3)], dim=1)
    warm = transient.teacher_forced_prepared_transient_diagnostic(context, request, reference_states=reference, capture=(0, 2))

    assert model.hidden_inputs == [None, 0, 1]
    assert dict(warm.captured_hidden) == {0: None, 2: 1}
    assert len(warm.step_seconds) == 3
    assert warm.timing.model_calls == 3
    for step in range(3):
        cold = transient.predict_prepared_transient_step(
            context, transient.window_transient_prepared_request(request, origin=step, length=1, state=reference[:, step])
        )
        assert torch.allclose(warm.next_states[:, step], cold.next_state)

    origin = transient.window_transient_prepared_request(request, origin=2, length=1, state=reference[:, 2])
    transient.rollout_prepared_transient_autonomous_diagnostic(context, origin, initial_hidden=warm.captured_hidden[2])
    assert model.hidden_inputs[-1] == 1
    with pytest.raises(ValueError, match="align with the prepared request"):
        transient.teacher_forced_prepared_transient_diagnostic(context, request, reference_states=reference + 1.0)
