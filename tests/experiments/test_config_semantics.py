"""Protect configuration semantics with complete test-owned requests.

Responsibilities:
  - Check explicit request resolution, scientific identity, resume compatibility, and invalid
    semantics
  - Check that a config file that is no YAML is a config error naming its file
  - Check that saved loss and physics blocks state exactly their keys and that the transient task refuses the physics monitor
  - Check that transient ``loss.physics.enabled`` is a boolean, requested or saved
  - Check that every ``model_inputs`` switch is a boolean or named choice and another run
  - Check the admitted shares of units on coarser grids and that every grid must tile the stored one and hold the modes
  - Check the admitted shares of the model steps

Design principles:
  - Runtime/reporting changes stay distinct from scientific changes

This module does NOT:
  - Select production defaults or execute training
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from support import configs

from src import common, domain, experiments, learning

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_SYNTHETIC_UNITS_PER_UPDATE = 3


@pytest.mark.parametrize("model_kind", ["fno", "uno"])
def test_minimal_direct_config_resolves_and_preserves_user_values(
    model_kind: str,
) -> None:
    """Resolve representative model families without a production YAML fixture."""
    raw = configs.direct_config(model_kind=model_kind)
    raw["training"]["units_per_update"] = _SYNTHETIC_UNITS_PER_UPDATE
    raw["optimizer"]["lr"] = 4.321e-3

    resolved = configs.resolve(raw)
    task = domain.tasks.registry.get_task("steady_flow")

    assert resolved["model"]["kind"] == model_kind
    assert resolved["model"]["params"]["in_channels"] == task.in_channels
    assert resolved["model"]["params"]["out_channels"] == task.out_channels
    assert resolved["data"]["train_dataset"] == "synthetic_train"
    assert resolved["data"]["material_ood_datasets"] == ["synthetic_ood"]
    assert resolved["training"]["units_per_update"] == _SYNTHETIC_UNITS_PER_UPDATE
    assert resolved["optimizer"]["lr"] == pytest.approx(4.321e-3)
    assert resolved["evaluation"]["objective"]["id"] == "normalized_group_macro_rmse"


def test_training_requires_an_exact_dataset_id() -> None:
    """Reject implicit selection from whatever Dataset packages happen to exist."""
    raw = configs.direct_config()
    raw["data"].pop("train_dataset")

    with pytest.raises((TypeError, ValueError), match="train_dataset"):
        configs.resolve(raw)


def test_persistent_workers_need_worker_processes() -> None:
    """Refuse keeping worker processes alive when the request starts none."""
    raw = configs.direct_config()
    raw["data"].update(num_workers=0, persistent_workers=True)

    with pytest.raises(experiments.config.loader.ConfigError, match=r"^data\.persistent_workers requires data\.num_workers > 0\.$"):
        configs.resolve(raw)


def test_minimal_physics_config_preserves_explicit_semantics() -> None:
    """Propagate explicitly supplied formulation and weight values unchanged."""
    raw = configs.direct_config(physics_enabled=True)
    physics = raw["loss"]["physics"]
    physics["derivatives"] = {"kind": "spectral"}
    physics["momentum_weight"]["target"] = 4.0e-3
    physics["continuity_weight"]["target"] = 5.0e-3
    physics["boundary_weight"]["target"] = 6.0e-3

    resolved = configs.resolve(raw)

    assert resolved["loss"]["physics"]["derivatives"] == {"kind": "spectral"}
    assert resolved["loss"]["physics"]["momentum_weight"]["target"] == pytest.approx(4.0e-3)
    assert resolved["loss"]["physics"]["continuity_weight"]["target"] == pytest.approx(5.0e-3)
    assert resolved["loss"]["physics"]["boundary_weight"]["target"] == pytest.approx(6.0e-3)


def test_scientific_change_updates_name_and_resume_identity() -> None:
    """Treat an explicit physics-weight change as continuation-incompatible."""
    first_raw = configs.direct_config(physics_enabled=True)
    second_raw = copy.deepcopy(first_raw)
    second_raw["loss"]["physics"]["continuity_weight"]["target"] = 7.0e-3
    first = configs.resolve(first_raw)
    second = configs.resolve(second_raw)

    assert first["run"]["name"] == second["run"]["name"]  # Unoccupied readable labels; exact identities remain distinct.
    assert learning.training.checkpoint.config_digest(first) != (learning.training.checkpoint.config_digest(second))
    with pytest.raises(ValueError, match=r"loss\.physics\.continuity_weight\.target"):
        experiments.run.validate_resume_config(second, first)


def test_reporting_and_data_worker_changes_preserve_training_identity() -> None:
    """Exclude reporting, paths, devices, and loader workers from model science and resume semantics, and run labels from model science."""
    original = configs.resolve(configs.direct_config())
    operational = copy.deepcopy(original)
    operational["run"]["device"] = "cuda"
    operational["data"].update(
        {
            "num_workers": 17,
            "pin_memory": not original["data"]["pin_memory"],
            "persistent_workers": not original["data"]["persistent_workers"],
        }
    )
    operational["paths"]["output_root"] = "/relocated/output"
    operational["tracking"]["wandb"]["project"] = "reporting-only"

    experiments.run.validate_resume_config(operational, original)
    operational["run"]["name"] = "relabeled-run"
    assert learning.training.checkpoint.config_digest(operational) == learning.training.checkpoint.config_digest(original)


def test_objective_change_is_resume_incompatible() -> None:
    """Bind model selection semantics to persisted continuation identity."""
    first = configs.resolve(configs.direct_config())
    changed_raw = configs.direct_config()
    changed_raw["evaluation"]["objective"] = {"id": "physical_relative_h1"}
    second = configs.resolve(changed_raw)

    assert learning.training.checkpoint.config_digest(first) != learning.training.checkpoint.config_digest(second)
    with pytest.raises(ValueError, match=r"evaluation\.objective"):
        experiments.run.validate_resume_config(second, first)


@pytest.mark.parametrize(
    ("scheduler", "match"),
    [
        ({"kind": "cosine", "factor": 0.5}, r"scheduler must state exactly \['kind'\]"),
        ({"kind": "reduce_on_plateau", "factor": 0.5}, r"scheduler must state exactly \['factor', 'kind', 'patience'\]"),
        ({"kind": "cosine_annealing"}, r"Unknown scheduler kind"),
        (None, r"scheduler must be a mapping"),  # never trained at a constant rate
    ],
    ids=["cosine-factor", "plateau-without-patience", "unknown", "null"],
)
def test_the_scheduler_states_exactly_the_keys_of_its_kind(scheduler: dict[str, Any] | None, match: str) -> None:
    """The cosine takes only its kind and the plateau comparison kind exactly factor and patience."""
    raw = configs.direct_config()
    raw["scheduler"] = {"kind": "reduce_on_plateau", "factor": 0.5, "patience": 3}
    assert configs.resolve(copy.deepcopy(raw))["scheduler"] == raw["scheduler"]
    raw["scheduler"] = scheduler

    with pytest.raises(experiments.config.loader.ConfigError, match=match):
        configs.resolve(raw)


@pytest.mark.parametrize(
    ("build", "path", "match"),
    [
        (configs.direct_config, ("run", "deterministic"), r"run must state exactly .*Missing key\(s\): \['deterministic'\]"),
        (configs.direct_config, ("model", "params", "positional_embedding"), r"model\.params is missing required key.*positional_embedding"),
        (configs.direct_config, ("model", "params", "domain_padding"), r"model\.params is missing required key.*domain_padding"),
        (configs.direct_config, ("data", "flow_reference"), r"data must state exactly .*Missing key\(s\): \['flow_reference'\]"),
        (configs.direct_config, ("scheduler",), r"config must state exactly .*Missing key\(s\): \['scheduler'\]"),
        (configs.transient_config, ("data", "spatial_stride"), r"data must state exactly .*Missing key\(s\): \['spatial_stride'\]"),
        (configs.transient_config, ("model", "output"), r"model must state exactly .*Missing key\(s\): \['output'\]"),
        (configs.transient_config, ("loss", "data", "weight"), r"loss\.data must state exactly .*Missing key\(s\): \['weight'\]"),
        (configs.transient_config, ("loss", "physics"), r"loss must state exactly .*Missing key\(s\): \['physics'\]"),
        (configs.transient_config, ("model_inputs", "kinetics"), r"model_inputs.*kinetics"),
        (configs.direct_config, ("training", "length"), r"training must state exactly .*Missing key\(s\): \['length'\]"),
        (configs.transient_config, ("training", "normal_share"), r"training must state exactly .*Missing key\(s\): \['normal_share'\]"),
        (
            configs.transient_config,
            ("training", "rollout", "lr_scale"),
            r"training\.rollout must state exactly .*Missing key\(s\): \['lr_scale'\]",
        ),
    ],
)
def test_values_without_a_code_default_are_required_and_named_by_path(
    build: Callable[[], dict[str, Any]],
    path: tuple[str, ...],
    match: str,
) -> None:
    """Refuse a request that leaves a training-relevant value to a code default, naming its config path."""
    raw = build()
    node = raw
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]

    with pytest.raises(experiments.config.loader.ConfigError, match=match):
        configs.resolve(raw)


@pytest.mark.parametrize(("switch", "value", "channels"), [("pressure", False, -1), ("equilibrium_distance", True, 1), ("kinetics", "rates", 0)])
def test_every_input_switch_sets_the_channel_count_and_is_another_run(switch: str, value: object, channels: int) -> None:
    """A switch changes the channel count it implies and the resume identity, also where the count stays the same."""
    raw = configs.transient_config()
    base = configs.resolve(copy.deepcopy(raw))
    raw["model_inputs"][switch] = value
    changed = configs.resolve(raw)

    assert changed["model"]["params"]["in_channels"] == base["model"]["params"]["in_channels"] + channels
    assert learning.training.checkpoint.config_digest(changed) != learning.training.checkpoint.config_digest(base)
    with pytest.raises(ValueError, match=rf"model_inputs\.{switch}"):
        experiments.run.validate_resume_config(changed, base)


@pytest.mark.parametrize(
    ("build", "section", "key", "value", "refused_by", "refusal"),
    [
        (
            configs.direct_config,
            "data",
            "flow_reference",
            "permeability",
            configs.transient_config,
            r"data must state exactly .*Unknown key\(s\): \['flow_reference'\]",
        ),
        (configs.transient_config, "model", "output", "state", configs.direct_config, r"model must state exactly .*\['output'\]"),
    ],
    ids=["flow-reference", "output"],
)
def test_a_representation_key_is_another_run_of_its_own_task(
    build: Callable[[], dict[str, Any]], section: str, key: str, value: str, refused_by: Callable[[], dict[str, Any]], refusal: str
) -> None:
    """Another value changes the run identity and refuses the resume; unknown values and a config of the other task that sets it are refused."""
    base = configs.resolve(build())
    raw = build()
    raw[section][key] = value
    changed = configs.resolve(copy.deepcopy(raw))
    assert learning.training.checkpoint.config_digest(changed) != learning.training.checkpoint.config_digest(base)
    with pytest.raises(ValueError, match=rf"{section}\.{key}"):
        experiments.run.validate_resume_config(changed, base)

    raw[section][key] = "velocity"
    with pytest.raises(experiments.config.loader.ConfigError, match=rf"{section}\.{key} must be one of"):
        configs.resolve(raw)
    other = refused_by()
    other[section][key] = value
    with pytest.raises(experiments.config.loader.ConfigError, match=refusal):
        configs.resolve(other)


def test_an_input_switch_is_exactly_a_boolean() -> None:
    """Text that reads like yes is refused instead of switching the channel on."""
    raw = configs.transient_config()
    raw["model_inputs"]["pressure"] = "yes"
    with pytest.raises(experiments.config.loader.ConfigError, match=r"model_inputs\.pressure must be true or false"):
        configs.resolve(raw)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda physics: physics.pop("chi"), r"loss\.physics must state exactly .*Missing key\(s\): \['chi'\]"),
        (lambda physics: physics.update(time_scheme="midpoint"), r"loss\.physics\.time_scheme must be one of"),
        (lambda physics: physics.update(chi=2), r"loss\.physics\.chi must be the integer 0 or 1"),
        (lambda physics: physics.update(start_h=3.0), r"loss\.physics\.start_h must map model steps"),
        (lambda physics: physics["start_h"].update(dt_4p0=1), r"loss\.physics\.start_h must map model steps"),
        (lambda physics: physics["start_h"].update(dt_4=-1.0), r"start_h\.dt_4 must be a finite non-negative number, got -1\.0"),
        (lambda physics: physics["start_h"].update(dt_1=True), r"start_h\.dt_1 must be a finite non-negative number, got True"),
        (lambda physics: physics.update(start_h={"dt_2": 3}), r"missing \['dt_1'\]"),
        (lambda physics: physics["start_h"].update(dt_1=None), r"null at every trained model step"),
        (lambda physics: [value.update(target=0) for key, value in physics.items() if key.endswith("_weight")], r"every term weight 0"),
    ],
    ids=["missing-chi", "scheme", "chi", "start-number", "step-name", "negative-start", "boolean-start", "missing-step", "no-start", "no-weight"],
)
def test_enabled_transient_physics_states_every_setting_with_admitted_values(change: Callable[[dict[str, Any]], Any], match: str) -> None:
    """A complete transient physics block resolves with the trained step's hour; a missing or inadmissible setting is refused by its path."""
    raw = configs.transient_config()
    raw["loss"]["physics"] = configs.transient_physics()
    assert configs.resolve(copy.deepcopy(raw))["loss"]["physics"] == {**configs.transient_physics(), "start_h": {"dt_1": 0.0}}
    change(raw["loss"]["physics"])
    with pytest.raises(experiments.config.loader.ConfigError, match=match):
        configs.resolve(raw)


def test_the_transient_physics_start_hours_resolve_to_the_trained_steps_as_floats() -> None:
    """Untrained steps are dropped and an integer hour resolves to its float, so neither makes another run identity."""
    raw = configs.transient_config()
    raw["data"]["time_steps_h"] = [2.0, 1.0]
    raw["loss"]["physics"] = configs.transient_physics() | {"start_h": {"dt_8": 9, "dt_2": None, "dt_1": 2}}
    start_h = configs.resolve(raw)["loss"]["physics"]["start_h"]
    assert list(start_h.items()) == [("dt_1", 2.0), ("dt_2", None)]
    assert type(start_h["dt_1"]) is float


def test_a_steady_physics_block_refuses_the_transient_start_time() -> None:
    """The start time is a transient setting only: steady physics refuses it as an unknown key instead of ignoring it."""
    raw = configs.direct_config(physics_enabled=True)
    raw["loss"]["physics"]["start_h"] = 2.0
    with pytest.raises(experiments.config.loader.ConfigError, match=r"loss\.physics must state exactly .*Unknown key\(s\): \['start_h'\]"):
        configs.resolve(raw)


def test_a_saved_config_without_a_base_owned_key_is_refused() -> None:
    """A saved resolved config that lacks a key the code leaves to the base is refused instead of read with a fallback."""
    saved = configs.resolve(configs.direct_config())
    del saved["optimizer"]["weight_decay"]

    with pytest.raises(experiments.config.loader.ConfigError, match=r"optimizer must state exactly .*Missing key\(s\): \['weight_decay'\]"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


def _transient_physics_config() -> dict[str, Any]:
    """Return the transient request with an enabled physics block."""
    raw = configs.transient_config()
    raw["loss"]["physics"] = configs.transient_physics()
    return raw


@pytest.mark.parametrize(
    ("build", "change", "match"),
    [
        (
            _transient_physics_config,
            lambda physics: physics["heat_weight"]["warmup"].update(bogus=1),
            r"loss\.physics\.heat_weight\.warmup must state exactly",
        ),
        (
            lambda: configs.direct_config(physics_enabled=True),
            lambda physics: physics["derivatives"].pop("kind"),
            r"loss\.physics\.derivatives must state exactly",
        ),
    ],
    ids=["transient-warmup-key", "steady-derivative-kind"],
)
def test_a_saved_physics_block_states_exactly_its_nested_keys(
    build: Callable[[], dict[str, Any]], change: Callable[[dict[str, Any]], Any], match: str
) -> None:
    """Saved-config admission refuses an unknown warm-up key and a missing derivative kind by their path, never by a KeyError."""
    saved = configs.resolve(build())
    change(saved["loss"]["physics"])
    with pytest.raises(experiments.config.loader.ConfigError, match=match):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


@pytest.mark.parametrize("build", [configs.direct_config, configs.transient_config], ids=["steady", "transient"])
def test_a_saved_loss_states_exactly_data_and_physics(build: Callable[[], dict[str, Any]]) -> None:
    """Saved-config admission refuses an extra loss key in either task, as the request schema does, instead of discarding it."""
    saved = configs.resolve(build())
    saved["loss"]["invented_term"] = {"weight": 1.0}
    with pytest.raises(experiments.config.loader.ConfigError, match=r"^loss must state exactly \['data', 'physics'\].*\['invented_term'\]"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


def test_transient_physics_enabled_is_exactly_a_boolean() -> None:
    """``enabled: 0`` equals ``False`` but is no boolean: requested or saved, the transient task refuses it instead of reading it as disabled."""
    raw = configs.transient_config()
    saved = configs.resolve(copy.deepcopy(raw))
    raw["loss"]["physics"]["enabled"] = 0
    saved["loss"]["physics"]["enabled"] = 0
    for admit in (lambda: configs.resolve(raw), lambda: experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)):
        with pytest.raises(experiments.config.loader.ConfigError, match=r"^loss\.physics\.enabled must be a boolean, got 0\.$"):
            admit()


@pytest.mark.parametrize(("build", "refused"), [(configs.direct_config, False), (configs.transient_config, True)], ids=["steady", "transient"])
def test_an_enabled_physics_monitor_is_refused_for_the_transient_task(build: Callable[[], dict[str, Any]], refused: bool) -> None:
    """The steady physics monitor resolves and is admitted when saved; for the transient task an enabled one is refused either way."""
    raw = build()
    saved = configs.resolve(copy.deepcopy(raw))
    raw["tracking"]["wandb"]["monitor"]["enabled"] = True
    saved["tracking"]["wandb"]["monitor"]["enabled"] = True
    for admit in (lambda: configs.resolve(raw), lambda: experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)):
        if not refused:
            admit()
            continue
        with pytest.raises(experiments.config.loader.ConfigError, match=r"tracking\.wandb\.monitor\.enabled.*'transient_drying'"):
            admit()


def test_a_config_file_that_is_no_yaml_is_a_config_error_naming_the_file(tmp_path: Path) -> None:
    """A file that is no YAML is a contract error, a ``ValueError`` like every other config defect, naming its file and parser cause."""
    path = tmp_path / "config.yaml"
    path.write_text("run: [unclosed\n", encoding="utf-8")

    with pytest.raises(experiments.config.loader.ConfigError) as refused:
        experiments.config.loader.load_yaml(path)
    assert str(path) in str(refused.value)
    assert isinstance(refused.value.__cause__, yaml.YAMLError)


@pytest.mark.parametrize("value", [3, 0])
def test_a_train_subset_is_null_or_a_power_of_two(value: object) -> None:
    """A learning-curve point is a power-of-two Train prefix per material; any other value is refused."""
    raw = configs.direct_config()
    raw["data"]["train_subset"] = value
    with pytest.raises(experiments.config.loader.ConfigError, match=r"data\.train_subset must be null or a power of two"):
        configs.resolve(raw)


@pytest.mark.parametrize(
    ("shares", "match"),
    [
        ({}, r"^data\.coarse_shares must be null or a mapping"),
        ({"every_4th": 0.5}, r"^data\.coarse_shares\.every_4th must be named stride_<k>"),
        ({"stride_2": 0.5}, r"^data\.coarse_shares\.stride_2 .* above data\.spatial_stride 2"),
        ({"stride_4": 0.5}, r"^data\.coarse_shares\.stride_4 .* one of \(2, 5, 10, 25\)"),
        ({"stride_5": 0.0}, r"^data\.coarse_shares\.stride_5 must be a share in \(0, 1\], got 0\.0"),
        ({"stride_5": True}, r"^data\.coarse_shares\.stride_5 must be a share in \(0, 1\], got True"),
        ({"stride_5": 0.6, "stride_10": 0.5}, r"^data\.coarse_shares must sum to at most 1, got 1\.1"),
    ],
    ids=["empty", "name", "own-grid", "not-stored", "zero", "boolean", "sum"],
)
def test_coarse_shares_name_coarser_grids_with_shares_of_the_units(shares: dict[str, Any], match: str) -> None:
    """At stride 2 the 5th and 10th stored nodes give coarser grids, resolved in ascending order; every other name or share is refused by its path."""
    raw = configs.direct_config()
    raw["data"].update(spatial_stride=2, coarse_shares={"stride_10": 0.3, "stride_5": 0.7})
    assert list(configs.resolve(copy.deepcopy(raw))["data"]["coarse_shares"].items()) == [("stride_5", 0.7), ("stride_10", 0.3)]
    raw["data"]["coarse_shares"] = shares
    with pytest.raises(experiments.config.loader.ConfigError, match=match):
        configs.resolve(raw)


@pytest.mark.parametrize(
    ("steps", "shares", "match"),
    [
        ([0.25, 1.0], {"dt_1": 1.0}, r"exactly the steps of data\.time_steps_h"),
        ([0.25, 1.0], {"dt_0p25": 0.2, "dt_1": 0.3, "dt_2": 0.5}, r"exactly the steps of data\.time_steps_h"),
        ([0.25, 1.0], {"dt_0p25": 0.0, "dt_1": 1.0}, r"^data\.time_step_shares\.dt_0p25 must be a share in \(0, 1\), got 0\.0"),
        ([0.25, 1.0], {"dt_0p25": 0.5, "dt_1": 0.4}, r"^data\.time_step_shares must sum to 1, got 0\.9"),
        ([1.0], {"dt_1": 1.0}, r"^data\.time_step_shares must be null with the single model step"),
    ],
    ids=["missing", "foreign", "range", "sum", "single"],
)
def test_time_step_shares_give_every_step_of_the_list_its_share(steps: list[float], shares: dict[str, float], match: str) -> None:
    """Shares resolve in the order of their steps; any other set of names or values is refused, and by steady flow the key."""
    raw = configs.transient_config()
    raw["training"]["units_per_update"] = 16  # one rollout window of 4 h at the step 0.25 h
    raw["data"].update(time_steps_h=[4, 1, 0.25], time_step_shares={"dt_4": 0.7, "dt_1": 0.2, "dt_0p25": 0.1})
    resolved = configs.resolve(copy.deepcopy(raw))["data"]["time_step_shares"]
    assert list(resolved.items()) == [("dt_0p25", 0.1), ("dt_1", 0.2), ("dt_4", 0.7)]
    raw["data"].update(time_steps_h=steps, time_step_shares=shares)
    with pytest.raises(experiments.config.loader.ConfigError, match=match):
        configs.resolve(raw)
    steady = configs.direct_config()
    steady["data"]["time_step_shares"] = None
    with pytest.raises(experiments.config.loader.ConfigError, match="time_step_shares"):
        configs.resolve(steady)


def test_a_run_refuses_a_coarser_grid_that_drops_a_boundary_or_cuts_its_modes() -> None:
    """The run's grid of 11 x 21 nodes holds 6 modes along y, every 5th node of it only 3; of 13 rows every 5th misses the last."""
    raw = configs.direct_config()
    raw["model"]["params"].update(n_modes=[6, 5], domain_padding=None)

    def validate(shares: dict[str, float] | None, rows: int = 11) -> None:
        raw["data"]["coarse_shares"] = shares
        experiments.run.validate_training_grids(configs.resolve(copy.deepcopy(raw)), (rows, 21))

    validate(None)
    validate({"stride_2": 0.5})
    with pytest.raises(ValueError, match=r"does not fit the training grid \(3, 5\): FNO modes_y=6 exceeds admitted Y axis 3"):
        validate({"stride_2": 0.5, "stride_5": 0.1})
    with pytest.raises(ValueError, match=r"spatial_stride=5 does not tile the canonical 13 x 21 grid"):
        validate({"stride_5": 0.5}, rows=13)


def test_a_train_subset_runs_in_its_own_dataset_directory(tmp_path: Path) -> None:
    """Runs on a Train subset of one Dataset never share a directory with the full Dataset or another subset."""
    raw = configs.direct_config()
    raw["data"]["train_subset"] = 4
    subset = configs.resolve(raw)
    full = configs.resolve(configs.direct_config())
    assert subset["run"]["layout"]["dataset"] == "synthetic_train__train-4"
    assert full["run"]["layout"]["dataset"] == "synthetic_train"
    run_dir = common.paths.resolve_config_run_dir
    assert run_dir(subset, output_root=tmp_path) != run_dir(full, output_root=tmp_path)


@pytest.mark.parametrize("build", [configs.direct_config, configs.transient_config], ids=["steady", "transient"])
def test_an_unknown_training_key_is_refused(build: Callable[[], dict[str, Any]]) -> None:
    """Refuse a training key outside the schema instead of ignoring it."""
    raw = build()
    raw["training"]["invented_switch"] = False

    with pytest.raises(experiments.config.loader.ConfigError, match=r"training must state exactly .*invented_switch"):
        configs.resolve(raw)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda config: config.pop("task"), "task"),
        (
            lambda config: config["model"].update({"kind": "unsupported"}),
            "Unknown model identifier",
        ),
        (
            lambda config: config["training"].update({"units_per_update": 0}),
            "positive",
        ),
        (
            lambda config: config["data"].update({"batch_size": 16}),
            r"data must state exactly .*\['batch_size'\]",
        ),
        (
            lambda config: config["run"].update({"seed": True}),
            "integer",
        ),
        (
            lambda config: config["training"].pop("units_per_update"),
            r"training must state exactly .*Missing key\(s\): \['units_per_update'\]",
        ),
        (
            lambda config: config["data"].update({"train_dataset": "01_generation/raw/batch/case.h5"}),
            "single non-empty path component",
        ),
    ],
)
def test_invalid_config_fails_at_the_public_resolver(
    mutation: Callable[[dict[str, Any]], object],
    match: str,
) -> None:
    """Reject one representative invalid value from each important branch."""
    raw = configs.direct_config()
    mutation(raw)

    with pytest.raises((TypeError, ValueError), match=match):
        configs.resolve(raw)


@pytest.mark.parametrize("build", [configs.direct_config, configs.transient_config])
def test_a_data_loss_that_states_more_than_its_weight_is_refused(build: Callable[[], dict[str, Any]]) -> None:
    """Refuse a config of either task that names a loss instead of training the state MSE under another name."""
    raw = build()
    raw["loss"]["data"]["kind"] = "mse"

    with pytest.raises(experiments.config.loader.ConfigError, match=r"loss\.data must state exactly"):
        configs.resolve(raw)


@pytest.mark.parametrize(
    ("path", "value"),
    [(("momentum_weight", "target"), "1.0e3"), (("boundary_weight", "warmup", "budget_share"), 1.5), (("interior_crop",), "2")],
)
def test_physics_numbers_reject_text_and_out_of_range_values(path: tuple[str, ...], value: object) -> None:
    """Reject YAML text such as an unsigned exponent and a warm-up beyond the budget instead of coercing them."""
    raw = configs.direct_config(physics_enabled=True)
    node: Any = raw["loss"]["physics"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value

    with pytest.raises(experiments.config.loader.ConfigError, match=r"loss\.physics\." + r"\.".join(path)):
        configs.resolve(raw)


def test_resolved_task_contract_rejects_a_drifted_contract() -> None:
    """Fail closed when persisted task semantics differ from the registered task."""
    resolved = configs.resolve(configs.direct_config())
    resolved["task_contract"]["digest"] = "0" * 64

    with pytest.raises(
        experiments.config.loader.ConfigError,
        match="does not exactly match registered task",
    ):
        experiments.config.loader.validate_resolved_task_contract(resolved)


def test_saved_run_config_round_trips_with_its_digest(tmp_path: Path) -> None:
    """The same config reloads from its saved YAML, validates and keeps its digest."""
    resolved = configs.resolve(configs.direct_config())
    path = tmp_path / "config.yaml"

    experiments.config.loader.save_yaml(resolved, path)

    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert common.serialization.canonical_json_sha256(saved) == common.serialization.canonical_json_sha256(resolved)
    experiments.config.loader.validate_resolved_config(saved)
