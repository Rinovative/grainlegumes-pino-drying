"""Exercise semantic registry lookup and model construction boundaries.

Responsibilities:
  - Check semantic lookup, constructors, and the limits of the axes, the depth and the U shape
  - Check the block normalization, the channel MLP width and the skips, with their refusals
  - Check that group normalization keeps cases and time steps apart
  - Check that the RNO is the library's with a bounded tanh candidate cell, that a sequence call of the RNO and U-RNO is
    their step-wise pass and that an erased memory lets nothing through from step to step
  - Check that the mode limit on X is the number of spectral bins the installed library trains
  - Check that FNO, U-NO, RNO and U-RNO couple no samples, so a k x 1 and a 1 x k memory split give one gradient

Design principles:
  - Supplied devices and explicit architecture capabilities govern construction

This module does NOT:
  - Train models or select scientific architecture defaults
"""

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import neuralop.models
import pytest
import torch
from support import configs

from src import domain, experiments, learning
from src.learning.models import learning_models_padding as box
from src.learning.models import learning_models_rno_cell as rno_cell
from src.learning.transient import learning_transient_rollout as rollout


@pytest.mark.parametrize(
    ("resolver", "message"),
    [
        (learning.models.factory.resolve_model_kind, "Unknown model identifier"),
        (learning.metrics.metrics.resolve_metric_kind, "Unknown metric identifier"),
        (domain.tasks.registry.resolve_physics, "Unknown physics identifier"),
    ],
)
def test_unknown_semantic_identifier_fails_at_registry_boundary(
    resolver: Callable[[str], object],
    message: str,
) -> None:
    """Reject a neutral unknown value without depending on registry inventory."""
    with pytest.raises(ValueError, match=message):
        resolver("artificial-unsupported-id")


def test_model_validation_rejects_unsupported_axes() -> None:
    """An operator has exactly two axes."""
    with pytest.raises(ValueError, match="exactly two operator axes"):
        learning.models.factory.validate_model_params(
            "fno", {**_KIND_PARAMS["fno"], "n_modes": [8, 8, 8]}, require_channels=False, operator_dimensionality=3
        )


def test_model_factory_uses_only_supplied_concrete_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build on explicit CPU without querying CUDA or resolving a policy token."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("model factory queried CUDA availability"))
    model = learning.models.factory.build_model(configs.resolve(configs.direct_config()), device=torch.device("cpu"))
    assert {parameter.device for parameter in model.parameters()} == {torch.device("cpu")}


_U_SHAPED: dict[str, Any] = {"modes_x": 8, "modes_y": 8, "hidden_channels": 4, "halvings": 1, "middle_layers": 2, "end_layers": True}
_KIND_PARAMS: dict[str, dict[str, Any]] = {
    "fno": {"n_modes": [2, 2], "hidden_channels": 4, "n_layers": 2},
    "uno": {**_U_SHAPED},
    "rno": {"n_modes": [2, 2], "hidden_channels": 4, "n_layers": 2, "candidate_activation": "tanh"},
    "urno": {**_U_SHAPED},
}
for _params in _KIND_PARAMS.values():
    _params |= {"positional_embedding": None, "domain_padding": 0.1}


def _validate(kind: str, *, without: str | None = None, **overrides: Any) -> None:
    """Validate the compact parameters of a kind with overrides and without one key."""
    params = {key: value for key, value in {**_KIND_PARAMS[kind], **overrides}.items() if key != without}
    learning.models.factory.validate_model_params(kind, params, require_channels=False, operator_dimensionality=2)


@pytest.mark.parametrize("kind", ["fno", "uno", "rno", "urno"])
def test_model_params_require_explicit_embedding_and_padding(kind: str) -> None:
    """Refuse a model that leaves the positional embedding or the domain padding to a library default."""
    _validate(kind)
    for key in ("positional_embedding", "domain_padding"):
        with pytest.raises(ValueError, match=rf"missing required key.*{key}"):
            _validate(kind, without=key)


def test_the_periodic_box_has_the_same_period_on_the_full_and_on_the_half_grid() -> None:
    """At 6 % per side the box is 12 % longer than the bed on both grids; without padding it is the grid itself, never a node less."""
    margins = learning.models.factory.box_margins
    assert [points + sum(margins(points, 0.06)) for points in (251, 401, 126, 201)] == [280, 448, 140, 224]
    assert [margins(points, 0.06)[0] for points in (251, 401)] == [2 * margins(points, 0.06)[0] for points in (126, 201)]
    assert (margins(251, 0.06), margins(9, None), margins(2, 0.1)) == ((10, 19), (0, 0), (0, 0))


def test_the_padding_puts_zeros_around_the_bed_and_cuts_the_same_nodes_out_again() -> None:
    """26 x 31 nodes at 20 % per side lie in a box of 35 x 42 nodes, with a third of the gap before the bed."""
    bed = 1.0 + torch.rand(2, 3, 26, 31, generator=torch.Generator().manual_seed(0))
    padding = box.BoxPadding(0.2)
    padded = padding.pad(bed)
    assert padded.shape == (2, 3, 35, 42)
    assert torch.equal(padded[..., 3:29, 4:35], bed)
    assert float(padded.sum()) == pytest.approx(float(bed.sum()))
    assert torch.equal(padding.unpad(padded), bed)


@pytest.mark.parametrize("kind", ["fno", "uno", "rno", "urno"])
def test_every_kind_works_in_the_box_and_answers_on_the_nodes_of_the_bed(kind: str) -> None:
    """No kind keeps the library's own padding, and none returns a padded field; zero padding gives the grid itself."""
    params = {"in_channels": 3, "out_channels": 2, **_KIND_PARAMS[kind]}
    model = learning.models.factory.build_model({"model": {"kind": kind, "params": params}}, device=torch.device("cpu"))
    assert isinstance(getattr(model, "network", model).domain_padding, box.BoxPadding)
    sequence = torch.randn(1, 1, 3, 26, 31)
    assert model(sequence if learning.models.factory.carries_hidden_state(kind) else sequence[0]).shape[-3:] == (2, 26, 31)
    unpadded = learning.models.factory.build_model({"model": {"kind": kind, "params": {**params, "domain_padding": 0.0}}}, device=torch.device("cpu"))
    assert getattr(unpadded, "network", unpadded).domain_padding is None


def test_builders_pass_domain_padding_and_uno_sizes_its_channel_mlps_from_the_hidden_width() -> None:
    """FNO, U-NO and RNO receive the padding; U-NO lifting and projection widths follow their ratios like the FNO's."""
    fno, rno, default_uno = (
        learning.models.factory.resolve_model_kind(kind).builder(in_channels=3, out_channels=2, **_KIND_PARAMS[kind])
        for kind in ("fno", "rno", "uno")
    )
    ratios = {"lifting_channel_ratio": 3, "projection_channel_ratio": 1.5}
    uno: Any = learning.models.factory.build_uno(in_channels=3, out_channels=2, **ratios, **_KIND_PARAMS["uno"])

    assert [getattr(model.domain_padding, "domain_padding", None) for model in (fno, rno, uno)] == [0.1, 0.1, 0.1]
    assert [model.positional_embedding for model in (fno, rno, uno)] == [None, None, None]
    assert (uno.lifting.fcs[0].out_channels, uno.projection.fcs[0].out_channels) == (12, 6)
    assert (default_uno.lifting.fcs[0].out_channels, default_uno.projection.fcs[0].out_channels) == (8, 8)


@pytest.mark.parametrize("kind", ["fno", "uno", "rno", "urno"])
def test_every_kind_trains_with_group_norm_and_a_full_width_channel_mlp_and_names_both(kind: str) -> None:
    """The base values add no norm and halve the channel MLP; group_norm puts one group behind both paths of every Fourier block."""
    raw = configs.transient_config(model_kind=kind)

    def blocks(config: dict[str, Any]) -> tuple[torch.nn.Module, list[Any]]:
        model = learning.models.factory.build_model(config, device=torch.device("cpu"))
        return model, [module for module in model.modules() if isinstance(module, rno_cell.rno_block.FNOBlocks)]

    base = configs.resolve(raw)
    _, plain = blocks(base)
    assert {(block.norm, block.channel_mlp[0].fcs[0].out_channels) for block in plain} == {(None, 4)}  # width 8, halved

    raw["model"]["params"] |= {"norm": "group_norm", "channel_mlp_expansion": 1.0}
    config = configs.resolve(raw)
    model, normed = blocks(config)
    channels = config["model"]["params"]["in_channels"]
    model(torch.randn((2, 2, channels, 12, 12) if kind in {"rno", "urno"} else (2, channels, 12, 12))).square().mean().backward()

    assert len(normed) == len(plain)
    for block in normed:
        assert len(block.norm) == 2 * block.n_layers
        assert {(type(norm), norm.num_groups, norm.num_channels) for norm in block.norm} == {(torch.nn.GroupNorm, 1, 8)}
        assert all(norm.weight.grad is not None and bool(norm.weight.grad.isfinite().all()) for norm in block.norm)
        assert {mlp.fcs[0].out_channels for mlp in block.channel_mlp} == {8}
    label = learning.models.naming.architecture_label(config)
    assert label == f"{learning.models.naming.architecture_label(base)}__channel-mlp-expansion-1__norm-group-norm"
    digest = learning.training.checkpoint.config_digest
    assert digest(config) != digest(base)


@pytest.mark.parametrize("kind", ["fno", "rno"])
def test_group_norm_keeps_cases_and_time_steps_apart(kind: str) -> None:
    """
    A normalized model gives a case the same output alone as beside a case of 100 times its scale.

    A stateless model reads every time step as such a case; an RNO reaches the output of a whole sequence step by step.
    """
    torch.manual_seed(0)
    model = learning.models.factory.resolve_model_kind(kind).builder(**_KIND_PARAMS[kind], in_channels=3, out_channels=4, norm="group_norm")
    inputs = torch.randn((2, 3, 3, 12, 12) if kind == "rno" else (2, 3, 12, 12), generator=torch.Generator().manual_seed(1))
    inputs[1] *= 100.0

    with torch.no_grad():
        together = model(inputs)
        torch.testing.assert_close(model(inputs[:1]), together[:1])
        if kind == "rno":
            inputs[:, 1] *= 10.0  # a step of another scale inside the sequence
            prediction, hidden = torch.empty(0), None
            for step in range(inputs.shape[1]):
                prediction, hidden = rollout.predict_step(model, inputs[:, step], model_kind=kind, hidden=hidden)
            torch.testing.assert_close(prediction, model(inputs)[:, -1])


@pytest.mark.parametrize(
    ("kind", "override", "message"),
    [
        ("fno", {"norm": "batch_norm"}, "norm must be null or 'group_norm'"),
        ("fno", {"channel_mlp_expansion": float("nan")}, "channel_mlp_expansion must be a positive finite"),
        ("fno", {"channel_mlp_expansion": 0.1}, "channel_mlp_expansion must be a positive finite"),
        ("uno", {"channel_mlp_skip": "identity"}, "channel_mlp_skip must be one of"),
        ("urno", {"channel_mlp_skip": "soft-gating"}, "channel_mlp_skip must be one of"),
        ("rno", {"return_sequences": True}, "return_sequences must be false"),
        ("rno", {"rno_skip": True}, "rno_skip must be false"),
        ("rno", {"candidate_activation": "selu"}, "candidate_activation must be 'tanh'"),
        ("fno", {"n_layers": 0}, "n_layers must be a whole number"),
        ("urno", {"memory": "reset"}, "memory must be one of"),
        ("uno", {"memory": "erased"}, "unknown key.*memory"),
        ("uno", {"uno_scalings": [[1, 1]] * 6}, "unknown key.*uno_scalings"),
        ("urno", {"n_layers": 5}, "unknown key.*n_layers"),
        ("uno", {"halvings": 3}, "A U shape needs halvings"),
        ("uno", {"halvings": True}, "A U shape needs halvings"),
        ("urno", {"middle_layers": 0}, "A U shape needs halvings"),
        ("uno", {"end_layers": 1}, "A U shape needs halvings"),
    ],
)
def test_settings_no_model_of_the_plan_uses_are_refused(kind: str, override: dict[str, Any], message: str) -> None:
    """
    Refuse other norms, a channel MLP whose width rounds to no channel, skips, sequences or cells a kind cannot run, and other shapes.

    A U-shaped decoder layer reads its horizontal skip beside its input, and only the linear channel MLP skip maps that
    doubled width back.
    """
    with pytest.raises(ValueError, match=message):
        _validate(kind, **override)


@pytest.mark.parametrize(("task", "kind"), [("steady_flow", "uno"), ("transient_drying", "urno")])
def test_the_modes_of_a_u_shape_must_fit_every_grid_a_layer_touches(task: str, kind: str) -> None:
    """
    Without padding 38 x 50 nodes halve to 19 x 25 and 10 x 12: 10 inner rows fit there and 13 inner columns share its 7 bins.

    The second halving is the first layer on that grid. The outer modes meet the half grid in a first layer that halves, but
    only the own grid in one that stays there.
    """
    params = {"modes_y": 19, "modes_x": 25, "halvings": 2, "middle_layers": 1, "end_layers": False, "mode_ratio": 0.53, "domain_padding": None}
    config = {"task": task, "model": {"kind": kind, "params": params}}

    def check(**changes: Any) -> None:
        learning.models.factory.validate_model_spatial_shape({**config, "model": {"kind": kind, "params": {**params, **changes}}}, (38, 50))

    check()
    with pytest.raises(ValueError, match="block 1 modes_y=11 exceeds admitted Y axis 10"):
        check(mode_ratio=0.58)
    with pytest.raises(ValueError, match="block 1 modes_x=14 exceeds the 7 spectral bins"):
        check(modes_y=17, mode_ratio=0.56)
    with pytest.raises(ValueError, match="block 0 modes_y=20 exceeds admitted Y axis 19"):
        check(modes_y=20, mode_ratio=0.5)
    check(modes_y=38, modes_x=51, mode_ratio=0.25, end_layers=True)
    with pytest.raises(ValueError, match="block 0 modes_y=39 exceeds admitted Y axis 38"):
        check(modes_y=39, mode_ratio=0.25, end_layers=True)


@pytest.mark.parametrize(("points", "modes", "fits"), [(60, 61, True), (60, 62, False), (61, 61, True)])
def test_the_x_axis_admits_exactly_the_modes_whose_spectral_bins_the_library_trains(points: int, modes: int, fits: bool) -> None:
    """The real FFT gives n // 2 + 1 bins on X, so 61 modes fit 60 points as they fit 61; the bin a 62nd mode adds gets no gradient."""
    from neuralop.layers.spectral_convolution import SpectralConv  # noqa: PLC0415

    convolution = SpectralConv(1, 1, (4, modes))
    convolution(torch.randn(1, 1, 8, points, generator=torch.Generator().manual_seed(0))).square().sum().backward()
    (weight,) = (parameter for parameter in convolution.parameters() if parameter.is_complex())
    assert weight.grad is not None
    assert bool((weight.grad.abs().amax(dim=(0, 1, 2)) > 0).all()) is fits

    config = {"task": "transient_drying", "model": {"kind": "fno", "params": {"n_modes": [4, modes]}}}
    with nullcontext() if fits else pytest.raises(ValueError, match="modes_x=62 exceeds"):
        learning.models.factory.validate_model_spatial_shape(config, (8, points))


@pytest.mark.parametrize("task", ["steady_flow", "transient_drying"])
def test_modes_of_a_flat_network_may_fill_both_axes_of_the_padded_grid(task: str) -> None:
    """11 x 17 points with 20 % padding give 14 x 22: 14 and 23 modes, 12 bins, fit in either task, one more on an axis does not."""
    params: dict[str, Any] = {"n_modes": [14, 23], "domain_padding": 0.2}
    config = {"task": task, "model": {"kind": "fno", "params": params}}
    learning.models.factory.validate_model_spatial_shape(config, (11, 17))
    params["n_modes"] = [15, 8]
    with pytest.raises(ValueError, match="modes_y"):
        learning.models.factory.validate_model_spatial_shape(config, (11, 17))
    params["n_modes"] = [5, 24]
    with pytest.raises(ValueError, match="modes_x"):
        learning.models.factory.validate_model_spatial_shape(config, (11, 17))


def test_the_inner_modes_are_the_same_share_of_the_outer_ones_at_every_size() -> None:
    """The first and the last layer keep the outer modes and the middle one half of them, rounded down, also in a small network."""
    schedule = learning.models.factory._uno_mode_schedule
    assert schedule(n_layers=3, mode_ratio=0.5, modes_y=30, modes_x=13) == [[30, 13], [15, 6], [30, 13]]


def test_one_architecture_label_is_reused_across_config_run_and_display() -> None:
    """Stage, physics, seed and optimizer remain distinct from architecture display."""
    config = configs.resolve(configs.direct_config())
    label = learning.models.naming.architecture_label(config)
    assert config["run"]["layout"]["model_label"] == label  # Without physics the model label is the architecture label.
    assert label in config["run"]["name"]
    assert experiments.config.loader.resolved_model_variant(config) == label
    config["run"]["seed"] += 1
    config["optimizer"]["lr"] *= 2
    config["loss"]["physics"]["enabled"] = True
    assert learning.models.naming.architecture_label(config) == label


def _build_rno(**overrides: Any) -> Any:
    """Build one seeded compact RNO."""
    torch.manual_seed(0)
    return learning.models.factory.build_rno(in_channels=3, out_channels=4, **{**_KIND_PARAMS["rno"], **overrides})


def test_the_rno_is_the_library_network_with_only_the_activation_swapped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same seed gives the library's state_dict; its pass in our box with tanh for SELU gives our last prediction and states."""
    model = _build_rno(positional_embedding="grid", domain_padding=0.25)
    torch.manual_seed(0)
    plain: Any = neuralop.models.RNO(
        n_modes=(2, 2),
        in_channels=3,
        out_channels=4,
        hidden_channels=4,
        n_layers=2,
        rno_skip=False,
        lifting_channel_ratio=2,
        projection_channel_ratio=2,
        positional_embedding="grid",
        channel_mlp_skip="soft-gating",
        fno_skip="linear",
        return_sequences=False,
    )
    plain.domain_padding = box.BoxPadding(0.25)
    ours, library = model.state_dict(), plain.state_dict()
    assert list(ours) == list(library)
    assert all(torch.equal(ours[name], value) for name, value in library.items() if isinstance(value, torch.Tensor))
    sequence = torch.randn(2, 5, 3, 8, 8)
    with torch.no_grad():
        predictions, states = model(sequence, return_hidden_states=True, keep_states_padded=True)
        monkeypatch.setattr(rno_cell.rno_block.F, "selu", torch.tanh)
        expected, expected_states = plain(sequence, return_hidden_states=True, keep_states_padded=True)
    torch.testing.assert_close(predictions[:, -1], expected)
    torch.testing.assert_close(states, expected_states)
    with pytest.raises(RuntimeError, match="found TanhCandidateRNOCell"):
        rno_cell.use_tanh_candidate_cells(model, n_layers=2, erased=False)
    with pytest.raises(RuntimeError, match="found 2"):
        rno_cell.use_tanh_candidate_cells(plain, n_layers=3, erased=False)


def test_tanh_candidate_cell_keeps_hidden_state_bounded() -> None:
    """Hold |h| <= max(1, |h0|) at every step even under large random inputs."""
    cell = next(module for module in _build_rno(n_layers=1).modules() if isinstance(module, rno_cell.TanhCandidateRNOCell))
    hidden = 3.0 * torch.randn(2, 4, 6, 6)
    with torch.no_grad():
        states, last = cell(10.0 * torch.randn(2, 256, 4, 6, 6), hidden)
    previous = torch.cat((hidden.unsqueeze(1), states[:, :-1]), dim=1)
    assert bool((states.abs() <= previous.abs().clamp(min=1.0) + 1e-6).all())
    assert torch.equal(last, states[:, -1])


@pytest.mark.parametrize("memory", ["carried", "erased"])
@pytest.mark.parametrize("kind", ["rno", "urno"])
def test_a_sequence_call_equals_the_production_steps_and_only_a_carried_memory_passes_anything_on(kind: str, memory: str) -> None:
    """
    Every prediction, the last states and all gradients agree, from the learned initial state and from a given one.

    A carried memory answers the given state and the order of the steps. An erased one ignores the state, answers steps in
    another order with the same predictions in that order, in one call and step by step, and has the same parameters.
    """
    torch.manual_seed(0)
    builder = learning.models.factory.resolve_model_kind(kind).builder
    model = builder(**_KIND_PARAMS[kind], in_channels=3, out_channels=4, memory=memory)
    sequence, order = torch.randn(2, 5, 3, 16, 20), [3, 0, 4, 2, 1]
    with torch.no_grad():
        _, given = rollout.predict_step(model, torch.randn(2, 3, 16, 20), model_kind=kind, hidden=None)

    def stepped(hidden: object | None, sequence: torch.Tensor = sequence) -> tuple[torch.Tensor, Any]:
        predictions = []
        for step in range(sequence.shape[1]):
            prediction, hidden = rollout.predict_step(model, sequence[:, step], model_kind=kind, hidden=hidden)
            predictions.append(prediction)
        return torch.stack(predictions, dim=1), hidden

    def whole(hidden: object | None, sequence: torch.Tensor = sequence) -> tuple[torch.Tensor, Any]:
        return model(sequence, init_hidden_states=hidden, return_hidden_states=True, keep_states_padded=True)

    results = []
    for initial in (None, given):
        for run in (stepped, whole):
            model.zero_grad()
            predictions, states = run(initial)
            (predictions.square().mean() + sum(state.square().mean() for state in states)).backward()
            results.append([predictions.detach(), *(state.detach() for state in states), *(value.grad.clone() for value in _trained(model))])
        torch.testing.assert_close(results[-1], results[-2], rtol=1e-4, atol=1e-6)
    erased = memory == "erased"
    assert torch.allclose(results[0][0], results[-1][0], atol=1e-6) is erased
    with torch.no_grad():
        for run in (stepped, whole):
            assert torch.allclose(run(given, sequence[:, order])[0], results[0][0][:, order], atol=1e-6) is erased
    assert [value.shape for value in model.parameters()] == [
        value.shape for value in builder(**_KIND_PARAMS[kind], in_channels=3, out_channels=4).parameters()
    ]


def _trained(model: torch.nn.Module) -> list[Any]:
    """Return the parameters that received a gradient."""
    return [value for value in model.parameters() if value.grad is not None]


def test_the_label_names_an_erased_memory_but_not_the_single_admitted_candidate_activation() -> None:
    """The required tanh candidate names no alternative and the carried memory is the default, so neither is a label switch."""
    params = {**_KIND_PARAMS["rno"], "memory": "carried"}
    assert learning.models.naming.architecture_label({"model": {"kind": "rno", "params": params}}) == "rno_m2x2_h4_l2_p0p1"
    params["memory"] = "erased"
    assert learning.models.naming.architecture_label({"model": {"kind": "rno", "params": params}}) == "rno_m2x2_h4_l2_p0p1__memory-erased"


@pytest.mark.parametrize("model_kind", ["fno", "uno", "rno", "urno"])
def test_every_transient_model_gives_the_same_gradient_for_k_x_1_and_1_x_k(model_kind: str) -> None:
    """
    One update of k = 3 units in one microbatch or in three of one gives the same gradient on CPU.

    The loop divides each unit loss by the planned k, so the memory batch is execution only
    exactly when no layer couples the samples of a microbatch; the RNO and U-RNO read a two-step sequence.
    """
    config = configs.resolve(configs.transient_config(model_kind=model_kind))
    torch.manual_seed(0)
    model = learning.models.factory.build_model(config, device=torch.device("cpu"))
    channels = config["model"]["params"]["in_channels"]
    shape = (3, 2, channels, 12, 12) if model_kind in {"rno", "urno"} else (3, channels, 12, 12)
    inputs = torch.randn(shape, generator=torch.Generator().manual_seed(1))

    def gradient(microbatch: int) -> list[torch.Tensor]:
        model.zero_grad()
        for start in range(0, len(inputs), microbatch):
            (model(inputs[start : start + microbatch]).square().flatten(1).mean(dim=1).sum() / len(inputs)).backward()
        return [parameter.grad.clone() for parameter in model.parameters() if parameter.grad is not None]

    whole, split = gradient(3), gradient(1)

    assert len(whole) == len(split) > 0
    for together, apart in zip(whole, split, strict=True):
        torch.testing.assert_close(together, apart, rtol=1e-4, atol=1e-6)
