"""Exercise semantic registry lookup and model construction boundaries.

Responsibilities:
  - Check semantic lookup, constructors, axis, depth and U-shaped schedule limits, and cross-resolution admission
  - Check the block normalization, the channel MLP width, the skips and the schedule of a coarsening, with their refusals
  - Check that group normalization keeps cases and time steps apart
  - Check that the RNO is the library's with a bounded tanh candidate cell, and that its step-wise carry is its sequence pass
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
from src.learning.models import learning_models_rno_cell as rno_cell
from src.learning.transient import learning_transient_rollout as rollout


@pytest.mark.parametrize(
    ("resolver", "message"),
    [
        (learning.models.factory.resolve_model_kind, "Unknown model identifier"),
        (learning.losses.factory.resolve_data_loss_kind, "Unknown loss identifier"),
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


def test_model_validation_rejects_unsupported_axes_and_uno_depth() -> None:
    """An operator has exactly two axes and a U-NO five or seven layers."""
    with pytest.raises(ValueError, match="exactly two operator axes"):
        learning.models.factory.validate_model_params(
            "fno", {**_KIND_PARAMS["fno"], "n_modes": [8, 8, 8]}, require_channels=False, operator_dimensionality=3
        )
    with pytest.raises(ValueError, match="supports exactly 5 or 7 layers"):
        _validate("uno", n_layers=3)


def test_model_factory_uses_only_supplied_concrete_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build on explicit CPU without querying CUDA or resolving a policy token."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("model factory queried CUDA availability"))
    model = learning.models.factory.build_model(configs.resolve(configs.direct_config()), device=torch.device("cpu"))
    assert {parameter.device for parameter in model.parameters()} == {torch.device("cpu")}


_KIND_PARAMS: dict[str, dict[str, Any]] = {
    "fno": {"n_modes": [2, 2], "hidden_channels": 4, "n_layers": 2},
    "uno": {"modes_x": 8, "modes_y": 8, "hidden_channels": 4, "n_layers": 5},
    "rno": {"n_modes": [2, 2], "hidden_channels": 4, "n_layers": 2, "candidate_activation": "tanh"},
    "urno": {"modes_x": 8, "modes_y": 8, "hidden_channels": 4, "n_layers": 5},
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


def test_builders_pass_domain_padding_and_uno_sizes_its_channel_mlps_from_the_hidden_width() -> None:
    """FNO, U-NO and RNO receive the padding; U-NO lifting and projection widths follow their ratios like the FNO's."""
    common = {"in_channels": 3, "out_channels": 2, "hidden_channels": 4, "positional_embedding": None, "domain_padding": 0.1}
    fno = learning.models.factory.build_fno(n_modes=[2, 2], n_layers=1, **common)
    rno = learning.models.factory.build_rno(n_modes=[2, 2], candidate_activation="tanh", **common)
    uno = learning.models.factory.build_uno(n_layers=5, modes_x=8, modes_y=8, lifting_channel_ratio=3, projection_channel_ratio=1.5, **common)
    default_uno = learning.models.factory.build_uno(n_layers=5, modes_x=8, modes_y=8, **common)

    assert [getattr(model.domain_padding, "domain_padding", None) for model in (fno, rno, uno)] == [0.1, 0.1, 0.1]
    assert [model.positional_embedding for model in (fno, rno, uno)] == [None, None, None]
    assert (uno.lifting.fcs[0].out_channels, uno.projection.fcs[0].out_channels) == (12, 6)
    assert (default_uno.lifting.fcs[0].out_channels, default_uno.projection.fcs[0].out_channels) == (8, 8)


@pytest.mark.parametrize("kind", ["fno", "uno", "rno", "urno"])
def test_every_kind_trains_with_group_norm_and_a_full_width_channel_mlp_and_names_both(kind: str) -> None:
    """The base values add no norm and halve the channel MLP; group_norm puts one group behind both paths of every Fourier block."""
    raw = configs.transient_stage_a_only_config(model_kind=kind)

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
            torch.testing.assert_close(prediction, model(inputs))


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
    ],
)
def test_settings_no_model_of_the_plan_uses_are_refused(kind: str, override: dict[str, Any], message: str) -> None:
    """
    Refuse other norms, a channel MLP whose width rounds to no channel, and skips, sequences or cells a kind cannot run.

    A U-shaped decoder layer reads its horizontal skip beside its input, and only the linear channel MLP skip maps that
    doubled width back.
    """
    with pytest.raises(ValueError, match=message):
        _validate(kind, **override)


@pytest.mark.parametrize(
    ("n_layers", "coarsening", "factors"),
    [
        (5, 2, [1, 0.5, 1, 1, 2]),
        (5, 4, [0.5, 0.5, 1, 2, 2]),
        (7, 2, [1, 0.5, 1, 1, 1, 1, 2]),
        (7, 4, [1, 0.5, 0.5, 1, 1, 2, 2]),
        (7, 8, [0.5, 0.5, 0.5, 1, 2, 2, 2]),
    ],
)
def test_a_coarsening_gives_one_symmetric_schedule_that_stays_on_its_coarsest_grid(n_layers: int, coarsening: int, factors: list[float]) -> None:
    """As many doublings as halvings on both axes, a layer in between for the U-RNO's memory, and the default schedules at their own coarsening."""
    factory = learning.models.factory
    schedule = factory.coarsened_uno_scalings(n_layers, coarsening)

    assert schedule == [[factor, factor] for factor in factors]
    assert factory.resolve_uno_scalings(n_layers, schedule) == schedule
    assert factory.resolve_urno_recurrent_layers(n_layers, schedule)
    if (n_layers, coarsening) in {(5, 2), (7, 4)}:
        assert factory.resolve_uno_scalings(n_layers, None) == schedule


@pytest.mark.parametrize(("n_layers", "coarsening"), [(5, 8), (7, 3), (7, 1), (6, 2)])
def test_a_coarsening_no_schedule_reaches_is_refused(n_layers: int, coarsening: int) -> None:
    """Five layers cannot halve three times, stay and return; other factors and depths name no schedule."""
    with pytest.raises(ValueError, match=rf"coarsening {coarsening} .* {n_layers} layers"):
        learning.models.factory.coarsened_uno_scalings(n_layers, coarsening)


@pytest.mark.parametrize(("task", "kind"), [("steady_flow", "uno"), ("transient_drying", "urno")])
def test_inner_modes_must_fit_the_padded_coarsest_grid(task: str, kind: str) -> None:
    """
    At an eighth, 5 % padding leaves 34 of 251 rows: 34 inner modes fit there, 35 would be cut without notice.

    10 % padding leaves 60 of 401 columns, whose 31 spectral bins hold 61 inner modes but not 62. The third halving, block 2,
    is the first layer that needs that grid.
    """
    schedule = learning.models.factory.coarsened_uno_scalings(7, 8)
    params = {"modes_y": 68, "modes_x": 68, "n_layers": 7, "mode_ratio": 0.5, "uno_scalings": schedule, "domain_padding": 0.05}
    config = {"task": task, "model": {"kind": kind, "params": params}}
    learning.models.factory.validate_transient_model_spatial_shape(config, (251, 401))
    params["modes_y"] = 70
    with pytest.raises(ValueError, match="block 2 modes_y=35 exceeds"):
        learning.models.factory.validate_transient_model_spatial_shape(config, (251, 401))
    params |= {"modes_y": 68, "modes_x": 122, "domain_padding": 0.1}
    learning.models.factory.validate_transient_model_spatial_shape(config, (251, 401))
    params["modes_x"] = 124
    with pytest.raises(ValueError, match="block 2 modes_x=62 exceeds"):
        learning.models.factory.validate_transient_model_spatial_shape(config, (251, 401))


def test_the_last_layer_is_checked_on_the_input_grid_it_returns_to() -> None:
    """17 rows pass through 17, 8, 16 and 32 rows; the last halving gives 17 rows again, not 16, and holds 17 modes."""
    schedule = [[scale, scale] for scale in (1.0, 0.5, 2.0, 2.0, 0.5)]
    params = {"modes_y": 17, "modes_x": 8, "n_layers": 5, "mode_ratio": 0.4, "uno_scalings": schedule, "domain_padding": 0.0}
    config = {"task": "steady_flow", "model": {"kind": "uno", "params": params}}
    learning.models.factory.validate_transient_model_spatial_shape(config, (17, 20))
    params["modes_y"] = 18
    with pytest.raises(ValueError, match="block 0 modes_y=18 exceeds"):
        learning.models.factory.validate_transient_model_spatial_shape(config, (17, 20))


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
        learning.models.factory.validate_transient_model_spatial_shape(config, (8, points))


def test_transient_spectral_admission_uses_full_y_x_axes() -> None:
    """Admit full-axis modes, beyond half of either axis, and reject values beyond the Train grid."""
    config = {
        "task": "transient_drying",
        "model": {"kind": "fno", "params": {"n_modes": [11, 17]}},
    }
    learning.models.factory.validate_transient_model_spatial_shape(config, (11, 17))
    config["model"]["params"]["n_modes"] = [12, 8]
    with pytest.raises(ValueError, match="modes_y"):
        learning.models.factory.validate_transient_model_spatial_shape(config, (11, 17))
    config["model"]["params"]["n_modes"] = [5, 18]
    with pytest.raises(ValueError, match="modes_x"):
        learning.models.factory.validate_transient_model_spatial_shape(config, (11, 17))


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        ([[1, 1], [0.5, 0.5], [1, 1], [2, 2], [2, 2]], "multiply to 1 on each axis"),
        ([[1, 1], [0.5, 1], [1, 1], [1, 1], [1, 2]], "multiply to 1 on each axis"),
        # Layers 3 and 6 share the coarsest grid, but the products of these factors round and would tell them apart.
        ([[1, 1], [0.5, 0.5], [1, 1], [1.1, 1.5], [1 / 1.1, 2 / 3], [1, 1], [2, 2]], r"one of \[0\.5, 1\.0, 2\.0\]"),
    ],
    ids=["refines-too-far", "refines-the-other-axis", "factors-that-round"],
)
def test_a_u_shaped_schedule_uses_exact_factors_and_returns_to_its_input_grid(schedule: list[list[float]], message: str) -> None:
    """Refuse factors other than 0.5, 1 and 2 and products other than 1."""
    with pytest.raises(ValueError, match=message):
        _validate("uno", n_layers=len(schedule), uno_scalings=schedule)


def test_a_model_may_leave_its_training_grid_when_its_modes_fit() -> None:
    """The decision records both shapes; an evaluation grid that cannot hold the retained modes is refused before inference."""
    config = {"task": "transient_drying", "model": {"kind": "rno", "params": {"n_modes": [5, 5]}}}
    assess = learning.models.factory.assess_transient_model_spatial_compatibility

    assert assess(config, training_shape=(16, 24), evaluation_shape=(32, 48)) == {
        "decision": "SUPPORTED_WITH_CONTRACT",
        "training_shape": [16, 24],
        "evaluation_shape": [32, 48],
    }
    with pytest.raises(ValueError, match="modes_y=5 exceeds"):
        assess(config, training_shape=(16, 24), evaluation_shape=(4, 6))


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


def test_rno_uses_tanh_candidate_cells_with_unchanged_state_dict_keys() -> None:
    """Convert every block cell while keeping the library parameter layout."""
    model = _build_rno(positional_embedding="grid")
    blocks = [module for module in model.modules() if isinstance(module, rno_cell.rno_block.RNOBlock)]
    assert len(blocks) == 2
    assert all(type(block.cell) is rno_cell.TanhCandidateRNOCell for block in blocks)
    plain = neuralop.models.RNO(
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
    assert list(model.state_dict()) == list(plain.state_dict())
    with pytest.raises(RuntimeError, match="found TanhCandidateRNOCell"):
        rno_cell.use_tanh_candidate_cells(model, n_layers=2)
    with pytest.raises(RuntimeError, match="found 2"):
        rno_cell.use_tanh_candidate_cells(plain, n_layers=3)


def test_tanh_candidate_cell_keeps_hidden_state_bounded() -> None:
    """Hold |h| <= max(1, |h0|) at every step even under large random inputs."""
    cell = next(module for module in _build_rno(n_layers=1).modules() if isinstance(module, rno_cell.TanhCandidateRNOCell))
    hidden = 3.0 * torch.randn(2, 4, 6, 6)
    with torch.no_grad():
        for _ in range(256):
            previous = hidden
            hidden = cell(10.0 * torch.randn(2, 4, 6, 6), previous)
            assert bool((hidden.abs() <= previous.abs().clamp(min=1.0) + 1e-6).all())


def test_tanh_candidate_cell_is_the_library_forward_with_only_the_activation_swapped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gates, reset and update stay the library's; only SELU becomes tanh."""
    cell = next(module for module in _build_rno(n_layers=1).modules() if isinstance(module, rno_cell.TanhCandidateRNOCell))
    inputs, hidden = torch.randn(2, 4, 6, 6), torch.randn(2, 4, 6, 6)
    with torch.no_grad():
        ours = cell(inputs, hidden)
        monkeypatch.setattr(rno_cell.rno_block.F, "selu", torch.tanh)
        library = rno_cell.rno_block.RNOCell.forward(cell, inputs, hidden)
    assert torch.equal(ours, library)


def test_rno_production_step_carry_equals_the_full_sequence_recurrence() -> None:
    """
    Carry a padded RNO state through the production step, truncation and snapshot selection.

    ``predict_step`` per step with a detach at every step must reproduce the library's
    own sequence pass, and per-sample snapshot selection must return the states
    the library reaches after each sample's own step count, domain padding included.
    """
    model = _build_rno(domain_padding=0.25).eval()
    sequence = torch.randn(2, 5, 3, 8, 8)
    with torch.no_grad():
        full, full_hidden = model(sequence, return_hidden_states=True)
        _, early_hidden = model(sequence[:, :3], return_hidden_states=True)
        hidden = None
        snapshots: dict[int, object | None] = {0: None}
        for step in range(sequence.shape[1]):
            prediction, hidden = rollout.predict_step(model, sequence[:, step], model_kind="rno", hidden=hidden)
            hidden = rollout.detach_hidden(hidden)
            snapshots[step + 1] = hidden
    torch.testing.assert_close(prediction, full)
    selected = rollout.select_hidden_per_sample(snapshots, [3, 5])
    assert isinstance(selected, list)
    for carried, early, late in zip(selected, early_hidden, full_hidden, strict=True):
        torch.testing.assert_close(model.domain_padding.unpad(carried), torch.stack([early[0], late[1]]))


def test_rno_label_omits_the_single_admitted_candidate_activation() -> None:
    """The required tanh candidate names no alternative, so it is no label switch."""
    config = {"model": {"kind": "rno", "params": _KIND_PARAMS["rno"]}}
    assert learning.models.naming.architecture_label(config) == "rno_m2x2_h4_l2_p0p1"


@pytest.mark.parametrize("model_kind", ["fno", "uno", "rno", "urno"])
def test_every_transient_model_gives_the_same_gradient_for_k_x_1_and_1_x_k(model_kind: str) -> None:
    """
    One update of k = 3 units in one microbatch or in three of one gives the same gradient on CPU.

    The loop divides each unit loss by the planned k, so the memory batch is execution only
    exactly when no layer couples the samples of a microbatch; the RNO and U-RNO read a two-step sequence.
    """
    config = configs.resolve(configs.transient_stage_a_only_config(model_kind=model_kind))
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
