"""Protect completed-run transient inference reconstruction and explicit physical requests.

Responsibilities:
  - Check saved reconstruction, explicit requests, runtime placement, rollout recurrence, and timing
  - Check that a request holds one step, admitted as a trained or an explicitly untrained step and recorded in its results
  - Check that every regular step up to 168 h forms one request and that a joint or a step end that misses by more
    than float32 rounding late in a case is refused
  - Check that a network runs at the points of its prediction grid alone, that of its training or another one, that its fields come
    back bilinearly on the full grid, grain water per dry mass, and that a drying network reads the restored airflow of a steady run at
    another stride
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
from support import scaling as scaling_support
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
            current = value[:, :, :4]
            next_hidden = 0 if hidden is None else hidden + 1
            return current + 1.0, next_hidden
        if self.use_airflow:
            return value[:, 6:7].expand(-1, 4, -1, -1)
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


def _completed(scaling: TrainScaling, network: nn.Module, **changes: Any) -> dict[str, Any]:
    """Return the evidence of a completed FNO run of the base model inputs; ``changes`` replace whole config sections."""
    config = {
        "task": "transient_drying",
        "producer": _producer(),
        "run": {"deterministic": False},
        "data": {"time_steps_h": [1.0]},
        "model_inputs": model_inputs(),
        "temporal": {"temporal_conditioning": {"kind": "none"}},
        "model": {"kind": "fno", "output": "increment", "nonnegative_water": False, "params": {}},
        **changes,
    }
    return {
        "scientific_run_name": "run",
        "config": config,
        "normalizer_state": scaling.state_dict(),
        "best_checkpoint": {"model_state_dict": network.state_dict()},
    }


def test_context_refuses_weights_of_other_model_code_before_reading_scaling_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading persisted weights continues the trained computation, so a changed model digest is refused before any state is built."""
    completed = {"scientific_run_name": "run", "config": {"task": "transient_drying", "producer": _producer(model_sha256="0" * 64)}}
    monkeypatch.setattr(transient.model_factory, "build_model", lambda *_args, **_kwargs: pytest.fail("built a model before the guard"))

    with pytest.raises(ValueError, match="model_transient_drying implementation changed"):
        transient.build_transient_inference_context(completed=completed)


@pytest.mark.parametrize(("output", "next_state"), [("increment", 11.0), ("state", 6.0)])
def test_completed_loader_uses_admitted_scaling_best_checkpoint_and_output_form(
    monkeypatch: pytest.MonkeyPatch, output: str, next_state: float
) -> None:
    """
    Load only admitted transient bundle state.

    From the state 5 the network returns 6, which the run's own output form reads as the increment to 11 or as the next state; every
    result names that form beside the raw 6.
    """
    scaling = _scaling()
    model = _IncrementModel()
    form = {"kind": "fno", "output": output, "nonnegative_water": False, "params": {}}
    completed = _completed(scaling, model, data={"time_steps_h": [0.25, 1.0]}, model=form)
    config = completed["config"]
    monkeypatch.setattr(transient.model_factory, "build_model", lambda _cfg, *, device: model.to(device))

    context = transient.build_transient_inference_context(completed=completed)

    assert context.model is model
    assert context.trained_steps_h == (0.25, 1.0)
    assert context.scaling.spatial_shape == (2, 3)
    assert context.model.training is False
    assert context.model.weight.dtype == torch.float32
    assert context.model.spectral_weight.dtype == torch.complex64
    assert context.model.spectral_weight.imag.item() == pytest.approx(2.0)
    completed["last_checkpoint"] = {"model_state_dict": {**model.state_dict(), "weight": torch.tensor(3.0)}}
    assert transient.build_transient_inference_context(completed=completed, checkpoint="last").model.weight.item() == 3.0
    request: _Request = {**_request(1), "state": torch.full((1, 4, 2, 3), 5.0)}
    prepared = transient.prepare_transient_request(context, **request)
    diagnostic = transient.rollout_prepared_transient_autonomous_diagnostic(context, prepared)
    assert torch.equal(diagnostic.states, torch.full((1, 1, 4, 2, 3), next_state))
    assert torch.equal(diagnostic.scaled_deltas, torch.full((1, 1, 4, 2, 3), 6.0))
    for result in (
        diagnostic,
        transient.teacher_forced_prepared_transient_diagnostic(context, prepared, reference_states=prepared.state.unsqueeze(1)),
    ):
        assert result.output_form == output
    # A config whose switches keep the channel count still names other inputs than the ones the run was fitted on.
    for change, message in (
        ({"data": {}}, r"data\.time_steps_h"),
        ({"model_inputs": model_inputs(kinetics="rates")}, "tensorizer disagrees"),
        ({"task": "steady_flow"}, "transient_drying"),
    ):
        completed["config"] = {**config, **change}
        with pytest.raises(RuntimeError, match=message):
            transient.build_transient_inference_context(completed=completed)


def test_context_applies_the_run_numerics_before_building_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Artifact generation can build a context in a fresh process, so the context itself sets float32 and no autotuning."""
    model = _IncrementModel()
    completed = _completed(_scaling(), model)
    flags_at_build: list[tuple[bool, bool, bool]] = []

    def build(_cfg: object, *, device: torch.device) -> nn.Module:
        backends = torch.backends
        flags_at_build.append((backends.cuda.matmul.allow_tf32, backends.cudnn.allow_tf32, backends.cudnn.benchmark))
        return model.to(device)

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
    model = _IncrementModel()
    completed = _completed(_scaling(), model, run={"deterministic": True})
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


def _stride_two_context(
    monkeypatch: pytest.MonkeyPatch, model: nn.Module, *, view: dict[str, int] | None = None, stride: int | None = None
) -> tuple[transient.TransientInferenceContext, list[torch.Tensor]]:
    """
    Return the context of an RNO run on stride two of a 5 x 9 grid, and the list its later network inputs ``[C, Y, X]`` are added to.

    The run was trained there, or on ``view`` and predicts at ``stride``.
    """
    seen: list[torch.Tensor] = []
    model.register_forward_pre_hook(lambda _module, args: seen.append(args[0][0, 0].clone()))
    rno = {"kind": "rno", "output": "increment", "nonnegative_water": False, "params": {}}
    monkeypatch.setattr(transient.model_factory, "build_model", lambda _cfg, *, device: model.to(device))
    completed = _completed(_scaling(spatial_view((3, 5), stride=2, canonical=(5, 9)) if view is None else view), model, model=rno)
    return transient.build_transient_inference_context(completed=completed, stride=stride), seen


@pytest.mark.parametrize("trained_at", [2, 1, 4])
def test_a_prediction_at_stride_two_sees_its_grid_points_and_restores_its_states_bilinearly(monkeypatch: pytest.MonkeyPatch, trained_at: int) -> None:
    """
    Every call sees the 3 x 5 grid points of the static fields and of its own state, also after a training on another grid.

    Results are on the 5 x 9 grid. From the state s the network returns s + 1, so a step gives 2 s + 1 at the grid points. The start
    state is not bilinear, so a network on the full grid gives other values between them. Grain water is bilinear per dry mass, whose
    density varies from node to node. States and increments agree at every cell, also over reference states.
    """
    view = spatial_view((4 // trained_at + 1, 8 // trained_at + 1), stride=trained_at, canonical=(5, 9))
    context, seen = _stride_two_context(monkeypatch, _IncrementModel(), view=view, stride=None if trained_at == 2 else 2)
    generator = torch.Generator().manual_seed(1)
    start, static = torch.rand(1, 4, 5, 9, generator=generator), 0.5 + torch.rand(1, 7, 5, 9, generator=generator)
    prepared = transient.prepare_transient_request(context, **{**_request(2), "state": start, "static": static})

    result = transient.rollout_prepared_transient_autonomous_diagnostic(context, prepared)

    nodes = result.states[0, :, :, ::2, ::2]
    assert [tuple(value.shape[-2:]) for value in seen] == [(3, 5), (3, 5)]
    for value, state in zip(seen, (start[0, :, ::2, ::2], nodes[0]), strict=True):
        assert torch.equal(value[:4], state)
        assert torch.equal(value[6], static[0, 2, ::2, ::2])
    torch.testing.assert_close(nodes[0], 2.0 * start[0, :, ::2, ::2] + 1.0)
    torch.testing.assert_close(nodes[1], 2.0 * nodes[0] + 1.0)
    states = result.states[0]
    linear = states / torch.stack([torch.ones(5, 9)] * 2 + [static[0, 6]] * 2)
    torch.testing.assert_close(linear[:, :, 1::2], (linear[:, :, :-1:2] + linear[:, :, 2::2]) / 2.0)
    torch.testing.assert_close(linear[..., 1::2], (linear[..., :-1:2] + linear[..., 2::2]) / 2.0)
    torch.testing.assert_close(torch.cat((start, states[:1])) + result.decoded_deltas[0], states)

    reference = torch.stack((start, start + 1.0), dim=1)
    forced = transient.teacher_forced_prepared_transient_diagnostic(context, prepared, reference_states=reference)
    assert torch.equal(seen[-1][:4], reference[0, 1, :, ::2, ::2])
    torch.testing.assert_close(forced.next_states[:, :, :, ::2, ::2], 2.0 * reference[..., ::2, ::2] + 1.0)
    torch.testing.assert_close(reference + forced.decoded_deltas, forced.next_states)


def test_the_drying_network_reads_the_restored_airflow_of_a_steady_run_of_another_stride(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A steady network trained on the full 5 x 9 grid predicts at stride 4 and feeds a drying network on the 3 x 5 points of stride 2.

    The one gives the other its fields through the full grid.
    """
    task = domain.tasks.steady_flow.STEADY_FLOW
    fed: list[tuple[int, ...]] = []

    class _Airflow(nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            fed.append(tuple(value.shape[-2:]))
            return torch.arange(1.0, 1.0 + len(task.output_names) * value[0, 0].numel()).square().view(1, -1, *value.shape[-2:])

    statistics: dict[str, Any] = {"state_mean": 0.0, "state_std": 1.0, "membership_digest": "a" * 64, "dataset_identity": {}}
    steady = learning.inference.context.SteadyModelContext(
        run_name="steady",
        model=_Airflow(),
        scaling=scaling_support._scaling("steady_flow", view=spatial_view((5, 9)), **statistics),
        device=torch.device("cpu"),
        input_names=tuple(task.input_names),
        output_names=tuple(task.output_names),
        identity={},
        stride=4,
    )
    converted = (None, scaling_support.steady_inputs(1, (5, 9))[0], torch.ones(len(task.output_names), 5, 9), None, None)
    monkeypatch.setattr(learning.inference.airflow.datasets.packages.generated_batch, "interpret_admitted_source_case", lambda *_a, **_k: converted)
    admitted = learning.inference.airflow.AdmittedAirflowCase(admitted=cast("Any", None), package_case_id="case", source_identity={})
    airflow = learning.inference.airflow.predict_admitted_airflow(steady, admitted).prediction
    context, seen = _stride_two_context(monkeypatch, _IncrementModel())
    request: _Request = {**_request(1), "state": torch.zeros(1, 4, 5, 9), "static": torch.zeros(1, 7, 5, 9)}

    prepared = transient.prepare_transient_request(context, **request, airflow_source="external", external_airflow=airflow[None])
    transient.rollout_prepared_transient_autonomous_diagnostic(context, prepared)

    assert fed == [(2, 3)]
    torch.testing.assert_close(airflow[:, 2, ::4], (airflow[:, 0, ::4] + airflow[:, 4, ::4]) / 2.0)
    assert torch.equal(seen[0][6:9], airflow[:, ::2, ::2])


def test_request_validation_rejects_shape_dtype_placement_and_time_contracts() -> None:
    """Reject malformed physical requests before tensorization or model execution."""
    context = _context(_IncrementModel())
    request = _request()
    nonfinite = request["state"].clone()
    nonfinite[0, 0, 0, 0] = float("nan")
    refused: tuple[tuple[dict[str, Any], type[Exception], str], ...] = (
        ({"state": request["state"].to(torch.float64)}, TypeError, "float32"),
        ({"boundary": torch.zeros(1, 3, 8)}, ValueError, "boundary"),
        ({"state": nonfinite}, ValueError, "finite"),
        ({"dt": torch.full((1, 3), 2.0)}, ValueError, "dt = t_next - t_n"),
        (dict(_request(start_h=-1.0)), ValueError, "horizon"),
        (dict(_request(start_h=8.0)), ValueError, "horizon"),
    )
    for change, error, message in refused:
        with pytest.raises(error, match=message):
            transient.prepare_transient_request(context, **{**request, **change})


def test_request_step_is_admitted_by_its_explicit_trained_or_untrained_mode() -> None:
    """A trained step runs as trained_step, any other step only as untrained_step; both are recorded; one request has one step."""
    context = _context(_IncrementModel())
    trained = transient.prepare_transient_request(context, **_request(3, dt=0.5))
    assert (trained.step_h, trained.step_mode) == (0.5, "trained_step")
    timing = transient.rollout_prepared_transient_autonomous_diagnostic(context, trained).timing
    assert (timing.step_h, timing.step_mode) == (0.5, "trained_step")

    with pytest.raises(ValueError, match="is not one of the trained steps"):
        transient.prepare_transient_request(context, **_request(3, dt=0.25))
    untrained = transient.prepare_transient_request(context, **_request(3, dt=0.25), step_mode="untrained_step")
    window = transient.window_transient_prepared_request(untrained, origin=0, length=1)
    timing = transient.rollout_prepared_transient_autonomous_diagnostic(context, window).timing
    assert (timing.step_h, timing.step_mode) == (0.25, "untrained_step")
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


@pytest.mark.parametrize("step", [0.1, 0.25])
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


def test_airflow_policy_preserves_comsol_and_replaces_only_airflow_without_mutation() -> None:
    """Use static u/v/p only when external airflow is explicitly selected."""
    context = _context(_IncrementModel(use_airflow=True))
    request = _request(1)
    static_before = request["static"].clone()
    external = torch.full((1, 3, 2, 3), 9.0)
    comsol = transient.prepare_transient_request(context, **request)
    replaced = transient.prepare_transient_request(context, **request, airflow_source="external", external_airflow=external)
    assert torch.equal(request["static"], static_before)
    for prepared, expected in ((comsol, 2.0), (replaced, 9.0)):
        result = transient.rollout_prepared_transient_autonomous_diagnostic(context, prepared)
        assert torch.allclose(result.scaled_deltas, torch.full((1, 1, 4, 2, 3), expected))
    with pytest.raises(ValueError, match="does not accept"):
        transient.prepare_transient_request(context, **request, external_airflow=external)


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

    result = transient.rollout_prepared_transient_autonomous_diagnostic(context, window)

    assert result.states.device == context.device
    assert result.states.dtype == torch.float32
    assert torch.allclose(result.states[:, 1], torch.full((1, 4, 2, 3), 11.0))


def test_diagnostic_rollout_preserves_ieee_values_and_stops_before_invalid_feedback() -> None:
    """Keep raw invalid output, mark its computed prefix, and never feed it back."""
    model = _SecondStepNonfiniteModel()
    context = _context(model)
    prepared = transient.prepare_transient_request(context, **_request(3))
    result = transient.rollout_prepared_transient_autonomous_diagnostic(
        context,
        prepared,
    )

    assert model.calls == 2
    assert result.timing.model_calls == 2
    assert result.prediction_available.tolist() == [[True, True, False]]
    assert torch.isnan(result.scaled_deltas[0, 1, 0, 0, 0])
    assert torch.isposinf(result.scaled_deltas[0, 1, 1, 0, 0])
    assert torch.isneginf(result.scaled_deltas[0, 1, 2, 0, 0])
    assert torch.isnan(result.states[:, 2]).all()
    assert torch.isnan(result.scaled_deltas[:, 2]).all()
    assert torch.isnan(result.decoded_deltas[:, 2]).all()


def test_autonomous_recurrence_reports_cpu_timing() -> None:
    """Reconstruct the non-RNO recurrence in float32 and report factual CPU timing."""
    context = _context(_IncrementModel())
    rollout = transient.rollout_prepared_transient_autonomous_diagnostic(context, transient.prepare_transient_request(context, **_request(3)))
    assert rollout.scaled_deltas.dtype == torch.float32
    assert torch.allclose(rollout.states[:, 0], torch.ones(1, 4, 2, 3))
    assert torch.allclose(rollout.states[:, 2], torch.full((1, 4, 2, 3), 7.0))
    assert rollout.timing.device == "cpu"
    assert rollout.timing.model_calls == 3
    assert rollout.timing.model_seconds >= 0.0


def test_cuda_rollout_timing_preserves_model_call_boundaries_with_one_completion_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Aggregate per-dispatch CUDA events with one bounded completion wait; fake events of 12.5 ms stand in for the device."""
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
    context = dataclasses.replace(_context(_IncrementModel()), device=torch.device("cuda", 7))
    owned = (*(request[name] for name in ("state", "static", "boundary", "scalars", "t_n", "t_next", "dt")),)
    monkeypatch.setattr(transient, "_owned_runtime_inputs", lambda **_kwargs: owned)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: pytest.fail("rollout used global CUDA synchronization"))

    result = transient.rollout_prepared_transient_autonomous_diagnostic(context, transient.prepare_transient_request(context, **request))

    assert events == ["record", "record", "record", "record", "record", "record", "synchronize"]
    assert result.timing.model_seconds == pytest.approx(0.0375)
    assert result.timing.model_calls == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
def test_cuda_runtime_prepares_cpu_request_and_retains_rollout_state() -> None:
    """Move one CPU request once and retain model and rollout tensors on the runtime device."""
    device = torch.device("cuda", torch.cuda.current_device())
    model = _IncrementModel().to(device)
    scaling = _scaling().to(device)
    context = dataclasses.replace(_context(model), tensorizer=_tensorizer(scaling), scaling=scaling, device=device)
    model_input_devices: list[torch.device] = []
    model.register_forward_pre_hook(lambda _module, args: model_input_devices.append(args[0].device))
    request = _request(3)

    result = transient.rollout_prepared_transient_autonomous_diagnostic(context, transient.prepare_transient_request(context, **request))

    assert request["state"].device.type == "cpu"
    assert model_input_devices == [device, device, device]
    assert result.states.device == device
    assert result.scaled_deltas.device == device


@pytest.mark.parametrize("model_kind", ["rno", "urno"])
def test_recurrent_models_carry_hidden_within_each_rollout_and_reset_between_rollouts(model_kind: str) -> None:
    """Keep the state of a recurrent model request-local while FNO/UNO remain stateless."""
    model = _IncrementModel()
    context = _context(model, model_kind=model_kind)
    request = transient.prepare_transient_request(context, **_request(3))
    first = transient.rollout_prepared_transient_autonomous_diagnostic(context, request)
    second = transient.rollout_prepared_transient_autonomous_diagnostic(context, request)
    assert first.states.shape == (1, 3, 4, 2, 3)
    assert second.states.shape == first.states.shape
    assert model.hidden_inputs == [None, 0, 1, None, 0, 1]


def test_predict_step_times_the_model_call_alone_and_rejects_a_complex_output() -> None:
    """The timing wrapper receives the raw model output; its validation follows outside the timed call."""
    seen: list[torch.dtype] = []

    def timed(invoke: Any) -> Any:
        output = invoke()
        seen.append(output.dtype)
        return output

    def predict(dtype: torch.dtype) -> tuple[torch.Tensor, object]:
        model = _IncrementModel(output_dtype=dtype)
        return rollout.predict_step(model, torch.zeros(1, 5, 2, 3), model_kind="fno", hidden=None, model_call=timed)

    prediction, hidden = predict(torch.float32)
    assert (prediction.shape, hidden) == ((1, 4, 2, 3), None)
    with pytest.raises(TypeError, match="real floating"):
        predict(torch.complex64)
    assert seen == [torch.float32, torch.complex64]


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
        cold = transient.rollout_prepared_transient_autonomous_diagnostic(
            context, transient.window_transient_prepared_request(request, origin=step, length=1, state=reference[:, step])
        )
        assert torch.allclose(warm.next_states[:, step], cold.states[:, 0])

    origin = transient.window_transient_prepared_request(request, origin=2, length=1, state=reference[:, 2])
    transient.rollout_prepared_transient_autonomous_diagnostic(context, origin, initial_hidden=warm.captured_hidden[2])
    assert model.hidden_inputs[-1] == 1
    with pytest.raises(ValueError, match="align with the prepared request"):
        transient.teacher_forced_prepared_transient_diagnostic(context, request, reference_states=reference + 1.0)
