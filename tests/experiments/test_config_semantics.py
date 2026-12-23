"""Protect configuration semantics with complete test-owned requests.

Responsibilities:
  - Check explicit request resolution, scientific identity, resume compatibility, and invalid
    semantics
  - Check that a config file that is no YAML is a config error naming its file
  - Check that saved loss and physics blocks state exactly their keys and that the transient task refuses the physics monitor
  - Check that transient ``loss.physics.enabled`` is a boolean, requested or saved
  - Check that every ``model_inputs`` switch is another run and that the former input profile is refused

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


@pytest.mark.parametrize(("key", "value"), [("ood_datasets", ["synthetic_ood"]), ("train_ratio", 0.8), ("ood_fraction", 0.2)])
def test_steady_membership_keys_are_dataset_owned(key: str, value: object) -> None:
    """Reject run-owned steady split keys; membership comes from the Dataset partition."""
    raw = configs.direct_config()
    raw["data"][key] = value

    with pytest.raises(experiments.config.loader.ConfigError, match=key):
        configs.resolve(raw)


@pytest.mark.parametrize("build", [configs.direct_config, configs.transient_stage_a_only_config], ids=["steady", "transient"])
def test_persistent_workers_need_worker_processes_in_both_tasks(build: Callable[[], dict[str, Any]]) -> None:
    """Refuse keeping worker processes alive when the request starts none, with one message for both tasks."""
    raw = build()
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


def test_derivatives_reject_an_extension_key() -> None:
    """Refuse the removed derivative `extension` key; spectral derivatives always use Fourier continuation."""
    raw = configs.direct_config(physics_enabled=True)
    raw["loss"]["physics"]["derivatives"] = {"kind": "spectral", "extension": "none"}

    with pytest.raises(experiments.config.loader.ConfigError, match=r"loss\.physics\.derivatives.*extension"):
        configs.resolve(raw)


def test_saved_config_rejects_a_derivative_extension_key() -> None:
    """Refuse the removed derivative `extension` key when a saved resolved config is validated."""
    saved = configs.resolve(configs.direct_config(physics_enabled=True))
    saved["loss"]["physics"]["derivatives"]["extension"] = "none"

    with pytest.raises(experiments.config.loader.ConfigError, match=r"loss\.physics\.derivatives.*extension"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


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


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("device", "cuda"),
        ("output_root", "/mnt/relocated-synthetic-output"),
    ],
)
def test_runtime_location_changes_preserve_scientific_and_resume_identity(
    field: str,
    replacement: str,
) -> None:
    """Exclude device and output location from run naming and resume semantics."""
    first = configs.resolve(configs.direct_config())
    second = copy.deepcopy(first)
    if field == "device":
        second["run"]["device"] = replacement
    else:
        second["paths"]["output_root"] = replacement

    assert second["run"]["name"] == first["run"]["name"]
    assert learning.training.checkpoint.config_digest(second) == learning.training.checkpoint.config_digest(first)
    experiments.run.validate_resume_config(second, first)


def test_reporting_and_data_worker_changes_preserve_training_identity() -> None:
    """Exclude run labels, reporting, paths, devices, and loader workers from model science."""
    original = configs.resolve(configs.direct_config())
    operational = copy.deepcopy(original)
    operational["run"].update(
        {
            "name": "relabeled-run",
            "device": "cuda",
        }
    )
    operational["data"].update(
        {
            "num_workers": 17,
            "pin_memory": not original["data"]["pin_memory"],
            "persistent_workers": not original["data"]["persistent_workers"],
        }
    )
    operational["paths"] = {"output_root": "/relocated/output"}
    operational["tracking"] = {"wandb": {"enabled": False, "project": "reporting-only"}}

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


@pytest.mark.parametrize("build", [configs.direct_config, configs.transient_stage_a_only_config], ids=["steady", "transient"])
def test_a_single_stage_run_states_its_budget_epochs(build: Callable[[], dict[str, Any]]) -> None:
    """Refuse a steady or A0 request without its budget in epochs of the full Train set."""
    raw = build()
    raw["training"].pop("budget_epochs")

    with pytest.raises((TypeError, ValueError), match=r"budget_epochs|Transient training keys"):
        configs.resolve(raw)


@pytest.mark.parametrize("build", [configs.direct_config, configs.transient_stage_a_only_config], ids=["steady", "transient"])
def test_a_single_stage_run_refuses_the_former_duration_key(build: Callable[[], dict[str, Any]]) -> None:
    """Refuse the former ``epochs`` key beside the budget."""
    raw = build()
    raw["training"]["epochs"] = 4

    refusal = r"training contains unknown key.*epochs|training\.epochs does not apply|Transient training keys"
    with pytest.raises((TypeError, ValueError), match=refusal):
        configs.resolve(raw)


@pytest.mark.parametrize(
    ("scheduler", "match"),
    [
        ({"kind": "cosine", "min_lr": 1.0e-5}, r"scheduler contains unknown key.*min_lr"),
        ({"kind": "cosine", "factor": 0.5}, r"scheduler kind 'cosine' takes exactly \['kind'\]"),
        ({"kind": "cosine", "patience": 3}, r"scheduler kind 'cosine' takes exactly \['kind'\]"),
        ({"kind": "reduce_on_plateau", "factor": 0.5, "patience": 3, "min_lr": 1.0e-5}, r"scheduler contains unknown key.*min_lr"),
        ({"kind": "reduce_on_plateau", "factor": 0.5}, r"scheduler kind 'reduce_on_plateau' takes exactly"),
        ({"kind": "cosine_annealing"}, r"Unknown scheduler kind"),
        ({"kind": ["cosine"]}, r"Unknown scheduler kind"),
    ],
    ids=["cosine-floor", "cosine-factor", "cosine-patience", "plateau-floor", "plateau-without-patience", "unknown", "list-kind"],
)
def test_the_scheduler_states_exactly_its_kind_keys_and_no_floor(scheduler: dict[str, Any], match: str) -> None:
    """The cosine takes only its kind, the plateau comparison kind exactly factor and patience, and neither a floor."""
    raw = configs.direct_config()
    raw["scheduler"] = scheduler

    with pytest.raises(experiments.config.loader.ConfigError, match=match):
        configs.resolve(raw)


def test_the_plateau_comparison_kind_resolves_without_a_floor() -> None:
    """The halve-on-plateau variant resolves with factor and patience only."""
    raw = configs.direct_config()
    raw["scheduler"] = {"kind": "reduce_on_plateau", "factor": 0.5, "patience": 3}

    assert configs.resolve(raw)["scheduler"] == {"kind": "reduce_on_plateau", "factor": 0.5, "patience": 3}


@pytest.mark.parametrize(
    ("build", "path", "match"),
    [
        (configs.direct_config, ("run", "deterministic"), r"run\.deterministic must be boolean"),
        (configs.direct_config, ("model", "params", "positional_embedding"), r"model\.params is missing required key.*positional_embedding"),
        (configs.direct_config, ("model", "params", "domain_padding"), r"model\.params is missing required key.*domain_padding"),
        (configs.direct_config, ("data", "train_subset"), r"data\.train_subset is required"),
        (configs.transient_stage_a_only_config, ("data", "spatial_stride"), r"data\.spatial_stride is required"),
        (configs.transient_stage_a_only_config, ("data", "train_subset"), r"data\.train_subset"),
        (configs.transient_stage_a_only_config, ("model", "params", "domain_padding"), r"model\.params is missing required key.*domain_padding"),
        (configs.direct_config, ("optimizer", "betas"), r"Config must state optimizer\.betas;"),
        (configs.transient_stage_a_only_config, ("loss", "data", "weight"), r"Config must state loss\.data\.weight;"),
        (configs.transient_stage_a_only_config, ("loss", "physics"), r"Config must state loss\.physics\.enabled;"),
        (configs.transient_stage_a_only_config, ("model_inputs", "kinetics"), r"Config must state model_inputs\.kinetics;"),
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
    raw = configs.transient_stage_a_only_config()
    base = configs.resolve(copy.deepcopy(raw))
    raw["model_inputs"][switch] = value
    changed = configs.resolve(raw)

    assert changed["model"]["params"]["in_channels"] == base["model"]["params"]["in_channels"] + channels
    assert learning.training.checkpoint.config_digest(changed) != learning.training.checkpoint.config_digest(base)
    with pytest.raises(ValueError, match=rf"model_inputs\.{switch}"):
        experiments.run.validate_resume_config(changed, base)


def test_a_config_with_the_former_input_profile_is_refused_requested_or_saved() -> None:
    """The former ``input_profile`` root key is no input selection, and an admitted switch keeps its type."""
    raw = configs.transient_stage_a_only_config()
    saved = configs.resolve(copy.deepcopy(raw))
    raw["model_inputs"]["pressure"] = "yes"
    with pytest.raises(experiments.config.loader.ConfigError, match=r"model_inputs\.pressure must be true or false"):
        configs.resolve(raw)

    for config in (raw, saved):
        del config["model_inputs"]
        config["input_profile"] = "canonical_physics_complete"
    with pytest.raises(experiments.config.loader.ConfigError, match="input_profile"):
        configs.resolve(raw)
    with pytest.raises(experiments.config.loader.ConfigError, match="input_profile"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda physics: physics.pop("chi"), r"missing loss\.physics keys: \['chi'\]"),
        (lambda physics: physics.update(momentum_weight=physics["heat_weight"]), r"loss\.physics contains unknown key"),
        (lambda physics: physics.update(time_scheme="midpoint"), r"loss\.physics\.time_scheme must be one of"),
        (lambda physics: physics.update(chi=2), r"loss\.physics\.chi must be the integer 0 or 1"),
        (lambda physics: physics.pop("start_h"), r"missing loss\.physics keys: \['start_h'\]"),
        (lambda physics: physics.update(start_h=True), r"loss\.physics\.start_h must be a finite non-negative number, got True"),
        (lambda physics: physics.update(start_h=-1.0), r"loss\.physics\.start_h must be a finite non-negative number, got -1\.0"),
        (lambda physics: physics.update(start_h=float("inf")), r"loss\.physics\.start_h must be a finite non-negative number, got inf"),
        (lambda physics: physics.update(start_h=10**309), r"loss\.physics\.start_h must be a finite non-negative number, got 10{309}\."),
    ],
    ids=["missing-chi", "unknown-key", "scheme", "chi", "missing-start", "bool-start", "negative-start", "infinite-start", "beyond-float-start"],
)
def test_enabled_transient_physics_states_every_setting_with_admitted_values(change: Callable[[dict[str, Any]], Any], match: str) -> None:
    """A complete transient physics block resolves unchanged; a missing or unknown key, scheme, chi or start time is refused by its path."""
    raw = configs.transient_stage_a_only_config()
    raw["loss"]["physics"] = configs.transient_physics()
    assert configs.resolve(copy.deepcopy(raw))["loss"]["physics"] == configs.transient_physics()
    change(raw["loss"]["physics"])
    with pytest.raises(experiments.config.loader.ConfigError, match=match):
        configs.resolve(raw)


@pytest.mark.parametrize("start_h", [2, 1.5], ids=["int", "float"])
def test_the_transient_physics_start_time_resolves_to_a_float(start_h: float) -> None:
    """An integer or float start time is admitted and resolves to the float of its value, requested or saved."""
    raw = configs.transient_stage_a_only_config()
    raw["loss"]["physics"] = configs.transient_physics(start_h=start_h)
    resolved = configs.resolve(raw)
    for physics in (resolved, experiments.config.loader.validate_resolved_config(resolved, verify_layout_identity=False)):
        assert type(physics["loss"]["physics"]["start_h"]) is float
        assert physics["loss"]["physics"]["start_h"] == float(start_h)


def test_a_saved_config_without_the_start_time_is_refused_by_its_path() -> None:
    """A saved resolved config whose enabled transient physics lacks start_h is refused like a request, never read with a default."""
    saved = configs.resolve(_transient_physics_config())
    del saved["loss"]["physics"]["start_h"]

    with pytest.raises(experiments.config.loader.ConfigError, match=r"missing loss\.physics keys: \['start_h'\]"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


def test_a_steady_physics_block_refuses_the_transient_start_time() -> None:
    """The start time is a transient setting only: steady physics refuses it as an unknown key instead of ignoring it."""
    raw = configs.direct_config(physics_enabled=True)
    raw["loss"]["physics"]["start_h"] = 2.0
    with pytest.raises(experiments.config.loader.ConfigError, match=r"loss\.physics must state exactly .*got .*'start_h'"):
        configs.resolve(raw)


def test_an_explicit_null_scheduler_trains_without_one() -> None:
    """A null scheduler states the whole section and disables it, while an omitted one is rejected."""
    raw = configs.direct_config()
    raw["scheduler"] = None
    assert configs.resolve(raw)["scheduler"] is None

    del raw["scheduler"]
    with pytest.raises(experiments.config.loader.ConfigError, match=r"Config must state scheduler\.kind;"):
        configs.resolve(raw)


def test_a_saved_config_without_a_base_owned_key_is_refused() -> None:
    """A saved resolved config that lacks a key the code leaves to the base is refused instead of read with a fallback."""
    saved = configs.resolve(configs.direct_config())
    del saved["optimizer"]["weight_decay"]

    with pytest.raises(experiments.config.loader.ConfigError, match=r"Config must state optimizer\.weight_decay;"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


def _transient_physics_config() -> dict[str, Any]:
    """Return the stage-A-only transient request with an enabled physics block."""
    raw = configs.transient_stage_a_only_config()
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


@pytest.mark.parametrize("build", [configs.direct_config, configs.transient_stage_a_only_config], ids=["steady", "transient"])
def test_a_saved_loss_states_exactly_data_and_physics(build: Callable[[], dict[str, Any]]) -> None:
    """Saved-config admission refuses an extra loss key in either task, as the request schema does, instead of discarding it."""
    saved = configs.resolve(build())
    saved["loss"]["invented_term"] = {"weight": 1.0}
    with pytest.raises(experiments.config.loader.ConfigError, match=r"^loss must state exactly \['data', 'physics'\], got \['data', 'invented_term'"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


def test_a_saved_loss_with_a_non_string_key_is_refused_by_its_path() -> None:
    """A YAML integer key under ``loss`` is a schema violation named by its path, not a ``TypeError`` from ordering unlike keys."""
    saved = configs.resolve(configs.transient_stage_a_only_config())
    saved["loss"][7] = {}
    refusal = r"^loss must state exactly \['data', 'physics'\], got \[7, 'data', 'physics'\]\.$"
    with pytest.raises(experiments.config.loader.ConfigError, match=refusal):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


def test_transient_physics_enabled_is_exactly_a_boolean() -> None:
    """``enabled: 0`` equals ``False`` but is no boolean: requested or saved, the transient task refuses it instead of reading it as disabled."""
    raw = configs.transient_stage_a_only_config()
    saved = configs.resolve(copy.deepcopy(raw))
    raw["loss"]["physics"]["enabled"] = 0
    saved["loss"]["physics"]["enabled"] = 0
    for admit in (lambda: configs.resolve(raw), lambda: experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)):
        with pytest.raises(experiments.config.loader.ConfigError, match=r"^loss\.physics\.enabled must be a boolean, got 0\.$"):
            admit()


@pytest.mark.parametrize(
    ("build", "refused"), [(configs.direct_config, False), (configs.transient_stage_a_only_config, True)], ids=["steady", "transient"]
)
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


def test_a_saved_config_without_its_train_dataset_is_a_config_error() -> None:
    """A saved config that lost data.train_dataset is refused by that path, not by a KeyError before the data keys are checked."""
    saved = configs.resolve(configs.direct_config())
    del saved["data"]["train_dataset"]

    with pytest.raises(experiments.config.loader.ConfigError, match=r"data\.train_dataset"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


def test_a_steady_config_refuses_a_transient_stage_schedule() -> None:
    """A transient schedule would name a steady run after another budget than it trains; requested or saved, it is refused."""
    raw = configs.direct_config()
    raw["training"]["stage_schedule"] = {"mode": "matched_a1_b", "budget_unit": "supervised_transitions", "a0_budget_epochs": 5}
    with pytest.raises(experiments.config.loader.ConfigError, match=r"transient training key.*stage_schedule"):
        configs.resolve(raw)

    saved = configs.resolve(configs.direct_config())
    saved["training"]["stage_schedule"] = {"mode": "stage_a_only", "budget_unit": "units", "budget_epochs": saved["training"]["budget_epochs"]}
    with pytest.raises(experiments.config.loader.ConfigError, match=r"transient training key.*stage_schedule"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


def test_a_steady_config_with_a_null_transient_training_key_resolves_saves_and_reloads(tmp_path: Path) -> None:
    """A null transient key states nothing: the config the writer saves from it loads again."""
    raw = configs.direct_config()
    raw["training"]["teacher_handoff"] = None
    path = tmp_path / "config.yaml"
    experiments.config.loader.save_yaml(configs.resolve(raw), path)

    experiments.config.loader.validate_resolved_config(experiments.config.loader.load_yaml(path))


def test_a_config_file_that_is_no_yaml_is_a_config_error_naming_the_file(tmp_path: Path) -> None:
    """A file that is no YAML is a contract error, a ``ValueError`` like every other config defect, naming its file and parser cause."""
    path = tmp_path / "config.yaml"
    path.write_text("run: [unclosed\n", encoding="utf-8")

    with pytest.raises(experiments.config.loader.ConfigError) as refused:
        experiments.config.loader.load_yaml(path)
    assert str(path) in str(refused.value)
    assert isinstance(refused.value.__cause__, yaml.YAMLError)


@pytest.mark.parametrize("value", [3, 0, True, 2.0])
def test_a_train_subset_is_null_or_a_power_of_two(value: object) -> None:
    """A learning-curve point is a power-of-two Train prefix per material; any other value is refused."""
    raw = configs.direct_config()
    raw["data"]["train_subset"] = value
    with pytest.raises(experiments.config.loader.ConfigError, match=r"data\.train_subset must be null or a power of two"):
        configs.resolve(raw)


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


@pytest.mark.parametrize("build", [configs.direct_config, configs.transient_stage_a_only_config], ids=["steady", "transient"])
def test_an_unknown_training_key_is_refused(build: Callable[[], dict[str, Any]]) -> None:
    """Refuse a training key outside the schema instead of ignoring it."""
    raw = build()
    raw["training"]["invented_switch"] = False

    with pytest.raises(experiments.config.loader.ConfigError, match=r"training contains unknown key.*invented_switch"):
        configs.resolve(raw)


# The retired single-role names, built from parts so that the repository search for them stays empty.
_RETIRED_ROLE = "additional" + "_evaluation"


@pytest.mark.parametrize("build", [configs.direct_config, configs.transient_stage_a_only_config], ids=["steady", "transient"])
@pytest.mark.parametrize(
    ("section", "old", "new"),
    [("data", f"{_RETIRED_ROLE}_datasets", "material_ood_datasets")],
    ids=["datasets"],
)
def test_renamed_ood_keys_are_refused_under_their_old_names(build: Callable[[], dict[str, Any]], section: str, old: str, new: str) -> None:
    """Refuse the former OOD key names instead of reading them as aliases."""
    raw = build()
    raw[section][old] = raw[section].pop(new, [] if section == "data" else 1)

    with pytest.raises(experiments.config.loader.ConfigError, match=rf"{section} contains unknown key.*{old}"):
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
            r"data contains unknown key.*batch_size",
        ),
        (
            lambda config: config["run"].update({"seed": True}),
            "integer",
        ),
        (
            lambda config: config["training"].pop("units_per_update"),
            r"training\.units_per_update",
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


@pytest.mark.parametrize(
    ("build", "data", "match"),
    [
        (configs.direct_config, {"kind": "huber", "weight": 1.0}, r"loss\.data\.kind 'huber' is not allowed"),
        (configs.direct_config, {"kind": "relative_h1", "weight": 1.0}, r"loss\.data\.kind 'relative_h1' is not allowed"),
        (configs.transient_stage_a_only_config, {"kind": "mse", "weight": 1.0, "state_aux_weight": 0.1}, r"loss\.data contains unknown key"),
    ],
    ids=("huber", "relative-h1", "state-aux"),
)
def test_data_losses_other_than_the_state_mse_or_h1_are_refused(build: Callable[[], dict[str, Any]], data: dict[str, Any], match: str) -> None:
    """Refuse a Huber, relative-H1 or auxiliary-state loss, requested or in a saved run config, instead of training or reading another loss."""
    raw = build()
    raw["loss"]["data"] = data

    with pytest.raises(experiments.config.loader.ConfigError, match=match):
        configs.resolve(raw)
    saved = configs.resolve(build())
    saved["loss"]["data"] = data
    with pytest.raises(experiments.config.loader.ConfigError, match=r"loss\.data"):
        experiments.config.loader.validate_resolved_config(saved, verify_layout_identity=False)


@pytest.mark.parametrize(("section", "option", "value"), [("model", "nonnegative_water", False), ("training", "start_state_noise", 0.5)])
def test_steady_flow_refuses_the_transient_training_options(section: str, option: str, value: object) -> None:
    """Steady flow has neither grain water nor start states, so naming the option is an error, not a no-op."""
    raw = configs.direct_config()
    raw[section][option] = value

    with pytest.raises(experiments.config.loader.ConfigError, match=option):
        configs.resolve(raw)


def test_superseded_physics_selectors_fail_closed() -> None:
    """Reject a pointwise-continuity selector instead of dropping its meaning."""
    raw = configs.direct_config(physics_enabled=True)
    raw["loss"]["physics"]["continuity"] = "div_velocity"

    with pytest.raises(
        experiments.config.loader.ConfigError,
        match=r"loss\.physics contains unknown key\(s\): \['continuity'\]",
    ):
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


def test_duplicate_metric_identifier_is_rejected() -> None:
    """Prevent an objective from resolving against an ambiguous declaration."""
    resolved = configs.resolve(configs.direct_config())
    raw = configs.direct_config()
    metrics = copy.deepcopy(resolved["evaluation"]["metrics"])
    for metric in metrics:
        metric.pop("direction", None)
    metrics[1]["id"] = metrics[0]["id"]
    raw["evaluation"]["metrics"] = metrics

    with pytest.raises(ValueError, match="Duplicate evaluation metric id"):
        configs.resolve(raw)


def test_a_metric_id_is_bounded_by_the_longest_history_key_the_loop_builds_from_it() -> None:
    """The longest admitted id fills the history's key bound with a component key; one character more fails at validation, not mid-training."""
    component = learning.metrics.metrics.UNAVAILABLE_CASE_VALUES
    longest = "m" * experiments.config.loader._MAX_METRIC_ID_LENGTH
    learning.training.history._admit_scalars({f"id/{longest}/component/{component}": 1.0})
    with pytest.raises(ValueError, match="bounded non-empty strings"):
        learning.training.history._admit_scalars({f"id/{longest}m/component/{component}": 1.0})

    raw = configs.direct_config()
    metrics = configs.resolve(configs.direct_config())["evaluation"]["metrics"]
    raw["evaluation"]["metrics"] = [{key: value for key, value in metric.items() if key != "direction"} for metric in metrics]
    raw["evaluation"]["metrics"][1]["id"] = longest
    configs.resolve(copy.deepcopy(raw))
    raw["evaluation"]["metrics"][1]["id"] = f"{longest}m"
    with pytest.raises(experiments.config.loader.ConfigError, match=r"evaluation\.metrics\[1\]\.id"):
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
