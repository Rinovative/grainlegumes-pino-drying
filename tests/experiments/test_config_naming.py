"""Protect config sources, model labels, config-name validation, pair keys, trial leaves and run names.

Responsibilities:
  - Check the (task, family, name) source derived from canonical, Optuna and external config paths
  - Check model labels, the config-name rule, pair keys, trial leaves and run names, including the epoch-budget tokens of seed groups and studies
  - Check that the token tables of configs/README.md document exactly the code's name tokens
  - Check that revisions and the derived layout reach the resolved config as a pure function of its inputs
  - Check that the live layout identity is recomputed only when validation requests it

Design principles:
  - Names are pure functions of the resolved config, its source and its revision

This module does NOT:
  - Allocate runs, check occupancy or exercise the Optuna lifecycle
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import pytest
from support import configs

from src import common, learning
from src.experiments.config import experiments_config_defaults as config_defaults
from src.experiments.config import experiments_config_loader as loader
from src.experiments.config import experiments_config_naming as naming
from src.experiments.config import experiments_config_transient_plan as plan_service

_TREE = "configs/03_learning"
_CONFIGS_README = Path(__file__).resolve().parents[2] / "configs" / "README.md"


def _readme_block(heading: str) -> str:
    """Return the text of the collapsible block of configs/README.md titled ``heading``."""
    return _CONFIGS_README.read_text(encoding="utf-8").split(f"<summary><strong>{heading}</strong></summary>", 1)[1].split("</details>", 1)[0]


def _readme_rows(heading: str) -> list[dict[str, str]]:
    """Return the body rows of the table in the block titled ``heading``, each cell keyed by its column header."""
    rows = ([cell.strip() for cell in line.strip().strip("|").split("|")] for line in _readme_block(heading).splitlines() if line.startswith("|"))
    header, _rule, *body = rows
    return [dict(zip(header, row, strict=True)) for row in body]


def _fd_config() -> dict[str, Any]:
    """Return a resolved physics-enabled config using central finite differences."""
    return configs.resolve(configs.direct_config(physics_enabled=True))


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        (
            f"{_TREE}/steady_flow/experiments/architecture_comparison/fno_m4x5_h8_l2.yaml",
            ("steady_flow", "architecture_comparison", "fno_m4x5_h8_l2"),
        ),
        (f"{_TREE}/transient_drying/optuna/uno_a0_search.yaml", ("transient_drying", "optuna", "uno_a0_search")),
    ],
)
def test_canonical_paths_name_task_family_and_stem(tmp_path: Path, relative: str, expected: tuple[str, str, str]) -> None:
    """The canonical tree alone decides task, family and name; the file need not exist."""
    assert naming.config_source_from_path(tmp_path / relative) == naming.ConfigSource(*expected)


def test_external_yaml_takes_its_task_from_the_yaml(tmp_path: Path) -> None:
    """A YAML outside the canonical tree is the explicit external family, labelled by its stem."""
    experiment = configs.write_yaml(tmp_path / "request.yaml", {"task": "steady_flow"})
    study = configs.write_yaml(tmp_path / "study.yaml", {"experiment": {"task": "transient_drying"}, "search_space": {}})
    taskless = configs.write_yaml(tmp_path / "taskless.yaml", {"model": {}})

    assert naming.config_source_from_path(experiment) == naming.ConfigSource("steady_flow", "external", "request")
    assert naming.config_source_from_path(study) == naming.ConfigSource("transient_drying", "external", "study")
    with pytest.raises(loader.ConfigError, match="must declare a task"):
        naming.config_source_from_path(taskless)
    with pytest.raises(FileNotFoundError):
        naming.config_source_from_path(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    "relative",
    [
        f"{_TREE}/steady_flow/base.yaml",
        f"{_TREE}/steady_flow/experiments/plain.yaml",
        f"{_TREE}/steady_flow/experiments/family/nested/plain.yaml",
        f"{_TREE}/steady_flow/experiments/optuna/plain.yaml",
        f"{_TREE}/steady_flow/experiments/external/plain.yaml",
        f"{_TREE}/steady_flow/experiments/family/plain.yml",
        f"{_TREE}/steady_flow/optuna/nested/study.yaml",
        f"{_TREE}/steady_flow/optuna/study.json",
        f"{_TREE}/steady_flow/shared.yaml",
        f"{_TREE}/{_TREE}/steady_flow/experiments/family/plain.yaml",
    ],
)
def test_other_shapes_below_the_canonical_tree_are_rejected(tmp_path: Path, relative: str) -> None:
    """Base files, missing or nested families, reserved families and repeated trees are not executable configs."""
    with pytest.raises(loader.ConfigError, match=r"must be configs/03_learning|ambiguous"):
        naming.config_source_from_path(tmp_path / relative)


def test_only_a_study_file_may_live_in_the_optuna_directory(tmp_path: Path) -> None:
    """An experiment placed under optuna/ is refused instead of skipping the name check; a study keeps its exemption."""
    optuna_dir = tmp_path / _TREE / "steady_flow" / "optuna"
    study = configs.write_yaml(optuna_dir / "study.yaml", {"experiment": {"task": "steady_flow"}, "search_space": {}})
    experiment = configs.write_yaml(optuna_dir / "wrong_name.yaml", configs.direct_config())

    assert naming.config_source_from_path(study) == naming.ConfigSource("steady_flow", "optuna", "study")
    assert naming.config_source_from_path(study).authored is None
    with pytest.raises(loader.ConfigError, match=r"experiments/<family>/"):
        naming.config_source_from_path(experiment)
    unfiled_experiment = naming.ConfigSource("steady_flow", "optuna", "any", {"optimizer": {"lr": 0.001}})
    with pytest.raises(loader.ConfigError, match="must be 'fno_m4x5_h8_l2_p0p1__lr-1em3'"):
        naming.validate_config_name(unfiled_experiment, configs.resolve(configs.direct_config()))


def test_model_label_marks_physics_and_derivative_family() -> None:
    """Plain models use the architecture label; physics adds the pi- prefix and the fd or spec suffix."""
    plain = configs.resolve(configs.direct_config())
    assert naming.model_label(plain) == "fno_m4x5_h8_l2_p0p1"
    assert naming.model_family(plain) == "fno"

    finite_difference = _fd_config()
    assert naming.model_label(finite_difference) == "pi-fno_m4x5_h8_l2_p0p1__fd"
    assert naming.model_family(finite_difference) == "pi-fno"

    raw = configs.direct_config(model_kind="uno", physics_enabled=True)
    raw["loss"]["physics"]["derivatives"] = {"kind": "spectral"}
    spectral = configs.resolve(raw)
    # modes_x=4, modes_y=5: Y before X, as the FNO n_modes [4, 5] read in fno_m4x5.
    assert naming.model_label(spectral).startswith("pi-uno_m5x4_h8_l5_p0p1_s")
    assert naming.model_label(spectral).endswith("__spec")


def test_configs_readme_documents_every_name_token() -> None:
    """The tables in configs/README.md name every setting token and every stage token with the stages that have it, and no other."""
    a0_tokens = {token for token in naming._TOKENS if token.startswith("a0")}
    shared = {row["Token"].strip("`") for row in _readme_rows("Setting tokens")}
    assert shared == set(naming._TOKENS) - a0_tokens

    generated = a0_tokens | set(naming._PAIR_TOKENS)
    heading = "Stage tokens of a transient matched plan"
    documented = {
        f"{stage}{row['Token'].strip('`').removeprefix('<stage>')}"
        for row in _readme_rows(heading)
        for stage in re.findall(r"`(a0|b|a1)`", row["Stages"])
    }
    assert documented == generated
    # The block's examples of a stage token, such as `bws`, are tokens the code generates.
    examples = set(re.findall(r"`([^`]+)`", _readme_block(heading).split("\n|", 1)[0]))
    assert examples
    assert examples <= generated


def test_model_label_names_domain_padding_and_every_deviating_model_switch() -> None:
    """The label carries the padding (none is p0) and each non-default model parameter, in the display label too."""
    raw = configs.direct_config()
    raw["model"]["params"]["domain_padding"] = None
    raw["model"]["params"]["channel_mlp_skip"] = "linear"
    raw["model"]["params"]["lifting_channel_ratio"] = 4
    config = configs.resolve(raw)

    expected = "fno_m4x5_h8_l2_p0__channel-mlp-skip-linear__lifting-channel-ratio-4"
    assert naming.model_label(config) == expected
    assert learning.models.naming.architecture_label(config) == expected


def _name(raw: dict[str, Any], authored: dict[str, Any]) -> str:
    """Return the config name of a file that authors only ``authored``, for the complete request ``raw`` it resolves to."""
    return naming.config_name(loader.deep_merge(config_defaults.get_task_defaults(raw["task"]), raw), authored)


def test_steady_config_name_shows_every_authored_leaf_in_table_order() -> None:
    """Each leaf the file sets has its token; unnamed leaves add nothing; a multi-leaf token needs all of its leaves."""
    raw = configs.direct_config(physics_enabled=True)
    authored = {
        "run": {"seed": 3, "device": "cuda"},
        "tracking": {"wandb": {"mode": "online"}},
        "data": {"evaluation_batch_size": 4, "num_workers": 4, "train_dataset": "x", "mirror": True},
        "scheduler": {"kind": "reduce_on_plateau", "factor": 0.5, "patience": 20},
        "training": {"budget_epochs": 300, "units_per_update": 16, "memory_batch": 4, "weight_average": 0.999},
        "optimizer": {"lr": 0.000388361, "weight_decay": 0.0001, "betas": [0.9, 0.999]},
        "loss": {
            "data": {"kind": "relative_l2"},
            "physics": {
                "enabled": True,
                "derivatives": {"kind": "physical"},
                "interior_crop": 2,
                "momentum_weight": {"target": 1.0, "warmup": {"kind": "linear", "budget_share": 1 / 6}},
                "continuity_weight": {"target": 1000.0, "warmup": {"budget_share": 0.5}},
                "boundary_weight": {"target": 100.0, "warmup": {"budget_share": 0.5}},
            },
        },
    }

    # Budget, k and the scheduler kind name the seed group of every run, so the config name never repeats them.
    assert _name(raw, authored) == (
        "pi-fno_m4x5_h8_l2_p0p1__fd__crop-2__w-1-1e3-100__wu-0p167-0p5-0p5__loss-relative-l2__mir-yes__lr-3p88em4__wd-1em4__betas-0p9-0p999__schf-0p5__schp-20"
        "__ema-0p999"
    )
    assert _name(raw, {"scheduler": None}) == "pi-fno_m4x5_h8_l2_p0p1__fd"
    all_equal = {"loss": {"physics": {term: {"target": 5.0} for term in ("momentum_weight", "continuity_weight", "boundary_weight")}}}
    assert _name(raw, all_equal) == "pi-fno_m4x5_h8_l2_p0p1__fd__w-5"
    assert _name(raw, {}) == "pi-fno_m4x5_h8_l2_p0p1__fd"


def test_transient_physics_name_shows_scheme_chi_start_and_the_six_weights_in_term_order() -> None:
    """A transient PI file names its scheme, chi and start time, and w and wu show heat, vapour, surface, internal, total water and boundary."""
    raw = configs.transient_stage_a_only_config()
    raw["loss"]["physics"] = configs.transient_physics(
        targets={"heat": 0.0, "vapour": 1.0, "boundary": 3.0}, time_scheme="backward_euler", start_h=1.5
    )
    authored = {"loss": {"physics": raw["loss"]["physics"]}}
    assert _name(raw, authored).endswith("__fd__crop-1__ts-backward-euler__chi-1__t0-1p5__w-0-1-0p5-0p5-0p5-3__wu-0p5")


def test_the_input_switches_a_file_sets_are_part_of_its_name_and_inherited_ones_are_not() -> None:
    """A file that sets switches against the base shows each as a short token; one that inherits them all shows none."""
    raw = configs.transient_stage_a_only_config()
    assert _name(raw, {}) == naming.model_label(configs.resolve(raw))
    switches = {"pressure": False, "equilibrium_distance": True, "kinetics": "rates"}
    raw["model_inputs"] = switches
    assert _name(raw, {"model_inputs": switches}).endswith("__pres-no__eqd-yes__kin-rates")


def test_name_values_round_and_a_halving_scaling_reads_05() -> None:
    """A float shows three significant digits; a U-NO scaling of 0.5 reads 05, and a layer that scales its axes differently names both."""
    raw = configs.direct_config()

    assert _name(raw, {"optimizer": {"lr": 0.0003881}}).endswith("__lr-3p88em4")

    def label(scalings: list[list[float]]) -> str:
        params = {"modes_x": 4, "modes_y": 5, "hidden_channels": 8, "n_layers": 5, "domain_padding": 0.1, "mode_ratio": 0.4951}
        params["uno_scalings"] = scalings
        return learning.models.naming.architecture_label({"model": {"kind": "uno", "params": params}})

    assert "_s1-05-1-1-2_r0p495" in label([[1, 1], [0.5, 0.5], [1, 1], [1, 1], [2, 2]])
    assert "_s05x1-1-1-1-2x1_" in label([[0.5, 1], [1, 1], [1, 1], [1, 1], [2, 1]])  # [y, x]: halve y only


def test_a_partly_set_multi_leaf_token_is_refused_naming_the_missing_leaf() -> None:
    """A token that shows several leaves together never fills one from a default: the file sets all of them or none."""
    raw = configs.direct_config(physics_enabled=True)

    with pytest.raises(loader.ConfigError, match=r"part of name token 'w' but not 'loss\.physics\.continuity_weight\.target'"):
        _name(raw, {"loss": {"physics": {"momentum_weight": {"target": 1.0}}}})


def test_transient_plan_name_shows_shared_and_a0_leaves_but_leaves_b_and_a1_to_the_pair_key() -> None:
    """A matched plan's config name carries the shared and A0-prefixed leaves; its B/A1 leaves never enter it (they name the pair folder)."""
    raw = configs.transient_matched_config()
    # Only B has a curriculum; it names the pair folder like B's other leaves.
    curriculum = {"lengths_h": [2, 4, 8, 16, 32], "milestone_fractions": [0.0, 0.2, 0.4, 0.6, 0.8]}
    b_a1 = {
        "b": {"sampling": {"mode": "rollout_window", "window_stride_h": 16}, "curriculum": curriculum, "lr_scale": 0.5, "memory_batch": 1},
        "a1": {"lr_scale": 0.5, "memory_batch": 16},
    }
    a0 = {"budget_epochs": 100, "memory_batch": 16, "start_state_noise": 0.5, "sampling": {"mode": "trajectory", "rollout_length_h": 32}}
    authored = {
        "loss": {"data": {"kind": "h1"}},
        "data": {"spatial_stride": 2},
        "model": {"nonnegative_water": True},
        "optimizer": {"lr": 0.001},
        "training": {"mode": "matched_a1_b", "a0": a0, **b_a1},
    }
    expected = "fno_m4x5_h8_l2_p0p1__loss-h1__stride-2__nnw-yes__lr-1em3__a0smp-trajectory__a0rl-32__a0ssn-0p5"

    assert _name(raw, authored) == expected
    assert _name(raw, {key: value for key, value in authored.items() if key != "training"} | {"training": {"mode": "matched_a1_b", **b_a1}}) == (
        "fno_m4x5_h8_l2_p0p1__loss-h1__stride-2__nnw-yes__lr-1em3"
    )


def test_an_authored_leaf_no_token_shows_is_refused_by_its_key() -> None:
    """The name is complete: a leaf outside the token table and the exclusion list stops the config, including a stage marker key."""
    raw = configs.direct_config()

    with pytest.raises(loader.ConfigError, match=r"add a name token for optimizer\.mystery"):
        _name(raw, {"optimizer": {"lr": 0.001, "mystery": 1}})
    with pytest.raises(loader.ConfigError, match=r"add a name token for training\.matched_a1_b\.role"):
        _name(raw, {"training": {"matched_a1_b": {"role": "b"}}})
    with pytest.raises(loader.ConfigError, match=r"add a name token for evaluation\.metrics"):
        _name(raw, {"evaluation": {"metrics": []}})
    single_stage = configs.transient_stage_a_only_config()
    unsampled = {"temporal": {"temporal_conditioning": {"kind": "none"}}, "training": {"budget_epochs": 4}}
    assert _name(single_stage, unsampled) == "fno_m4x5_h8_l2_p0p1__tcond-none"
    with pytest.raises(loader.ConfigError, match=r"add a name token for temporal\.sampling\.mode"):
        _name(single_stage, {"temporal": {"sampling": {"mode": "trajectory"}}})


def _maintained_style_tree(root: Path, raw: dict[str, Any]) -> Path:
    """Write a test task base with all shared sections and return the path of the experiment file that sets only model and lr."""
    shared = {key: value for key, value in raw.items() if key not in {"task", "model"}}
    shared["optimizer"] = {key: value for key, value in raw["optimizer"].items() if key != "lr"}
    configs.write_yaml(root / _TREE / raw["task"] / "base.yaml", shared)
    authored = {"model": raw["model"], "optimizer": {"lr": raw["optimizer"]["lr"]}, "task": raw["task"], "base": "../../base.yaml"}
    name = _name(raw, {key: value for key, value in authored.items() if key not in {"task", "base"}})
    return configs.write_yaml(root / _TREE / raw["task"] / "experiments" / "group" / f"{name}.yaml", authored)


def test_a_maintained_config_file_must_carry_the_name_of_the_leaves_it_sets(tmp_path: Path) -> None:
    """The loader derives the expected name from the file alone: a changed base never renames it, a wrong stem is refused by its expected name."""
    raw = configs.direct_config()
    path = _maintained_style_tree(tmp_path, raw)
    assert path.stem == "fno_m4x5_h8_l2_p0p1__lr-1em3"

    assert loader.load_and_resolve_config(path)["run"]["layout"]["config_name"] == path.stem
    base_path = tmp_path / _TREE / "steady_flow" / "base.yaml"
    base = loader.load_yaml(base_path)
    base["training"]["units_per_update"] += 1
    base["optimizer"]["weight_decay"] += 0.5
    base["training"]["budget_epochs"] += 1
    configs.write_yaml(base_path, base)
    assert loader.load_and_resolve_config(path)["run"]["layout"]["config_name"] == path.stem

    renamed = path.with_name("request.yaml")
    renamed.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(loader.ConfigError, match=r"must be 'fno_m4x5_h8_l2_p0p1__lr-1em3'"):
        loader.load_and_resolve_config(renamed)


def test_studies_and_unfiled_sources_are_not_name_checked() -> None:
    """Only a file's own leaves can be named: studies and in-memory sources keep any name; every other family is checked."""
    raw = configs.direct_config()
    config = configs.resolve(raw)
    authored = {"optimizer": {"lr": 0.001}}

    for source in (naming.ConfigSource("steady_flow", "optuna", "any"), naming.ConfigSource("steady_flow", "tests", "any")):
        naming.validate_config_name(source, config)
    with pytest.raises(loader.ConfigError, match=r"must be 'fno_m4x5_h8_l2_p0p1__lr-1em3'"):
        naming.validate_config_name(naming.ConfigSource("steady_flow", "tests", "any", authored), config)


def test_an_external_yaml_with_a_wrong_name_is_refused_even_by_a_relative_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A YAML outside the canonical tree needs its computed name; a relative path to a maintained file is still recognised as one."""
    path = configs.write_yaml(tmp_path / "request.yaml", configs.direct_config())

    with pytest.raises(loader.ConfigError, match=r"must be 'fno_m4x5_h8_l2_p0p1__"):
        loader.load_and_resolve_config(path)
    maintained = configs.write_config(tmp_path, configs.direct_config(), canonical_root=tmp_path)
    monkeypatch.chdir(tmp_path)
    assert naming.config_source_from_path(maintained.relative_to(tmp_path)).family == configs.TEST_FAMILY


def test_worst_case_names_stay_within_one_path_component() -> None:
    """A long U-NO that sets the usual hyperparameters, or a plan that sets every stage leaf, keeps its names and run names within one component."""
    uno = configs.direct_config(model_kind="uno", physics_enabled=True)
    uno["model"]["params"].update({"modes_x": 128, "modes_y": 160, "hidden_channels": 128, "n_layers": 7, "mode_ratio": 0.4951318201313778})
    uno["model"]["params"]["uno_scalings"] = [[1.0, 1.0], [0.5, 0.5], [0.5, 0.5], [1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [2.0, 2.0]]
    steady = _name(
        uno,
        {
            "loss": {
                "data": {"kind": "relative_l2"},
                "physics": {
                    "interior_crop": 12,
                    "momentum_weight": {"target": 0.00123, "warmup": {"budget_share": 0.123}},
                    "continuity_weight": {"target": 4560.0, "warmup": {"budget_share": 0.234}},
                    "boundary_weight": {"target": 0.789, "warmup": {"budget_share": 0.345}},
                },
            },
            "optimizer": {"lr": 0.000532, "weight_decay": 0.0001},
            "training": {"budget_epochs": 300, "units_per_update": 16},
        },
    )
    assert steady.endswith("__crop-12__w-1p23em3-4p56e3-0p789__wu-0p123-0p234-0p345__loss-relative-l2__lr-5p32em4__wd-1em4")

    plan = configs.transient_matched_config(model_kind="uno")
    plan["model"] = uno["model"]
    transient = _name(plan, {"optimizer": {"lr": 0.000532}, "training": {"a0": {"sampling": {"mode": "one_step_transition"}}}})
    assert transient.endswith("__lr-5p32em4__a0smp-one-step-transition")
    b, a1 = _plan_children(b_scale=0.5, a1_scale=0.25)
    b_sampling = {"mode": "rollout_window", "window_stride_h": 32, "window_offset_h": 0}
    b["temporal"]["sampling"].update(b_sampling)  # the pair key shows the values B trains with
    authored = {"training": {"b": {"sampling": b_sampling}}}
    pair = naming.pair_key(b, a1, authored)
    assert pair.startswith("b-a1__rollout-4__lrs-b-0p5__lrs-a1-0p25__bsmp-rollout-window__bws-32__bwo-0")

    seed_group = "__seed-29__ep-1000__k-32__sch-reduce-on-plateau"
    steady_suffix = f"{seed_group}__rev-wave-2026-11-09"
    transient_suffix = f"{seed_group}__rev-x__{pair}__a1"
    for logical in (steady, steady + steady_suffix, transient, transient + transient_suffix):
        common.paths.validate_logical_name(logical, label="worst-case name")

    # The limit case: a B curriculum of dozens of unequally spaced entries outgrows one path component of the pair folder.
    lengths = list(range(1, 41))
    long_curriculum = {"lengths_h": lengths, "milestone_fractions": [index / 41 for index in range(40)]}
    b["training"]["curriculum"] = long_curriculum
    with pytest.raises(loader.ConfigError, match=r"pair key must not exceed 255 UTF-8 bytes.*got \d+ bytes"):
        naming.pair_key(b, a1, {"training": {"b": {"curriculum": long_curriculum}}})


def test_a_name_beyond_the_component_limit_is_a_resolve_time_error_with_its_byte_count() -> None:
    """The limit case (a very long revision label on a plausible name) stays an error at load, naming the byte count."""
    raw = configs.direct_config()
    requested = loader.apply_training_overrides(raw, revision="r" * 250)

    with pytest.raises(loader.ConfigError, match=r"must not exceed 255 UTF-8 bytes.*got \d+ bytes"):
        loader.resolve_config(requested, source=configs.source_for(raw))


def test_a_composed_run_name_beyond_the_component_limit_is_a_label_whose_path_components_stay_bounded() -> None:
    """B's run name joins config, seed group, pair key and stage; above 255 bytes it still loads, since no path component exceeds the limit."""
    raw = configs.transient_matched_config()
    stages = configs.resolve_plan(loader.apply_training_overrides(raw, revision="r" * 170)).stages
    assert max(len(stage["run"]["name"].encode()) for stage in stages) > 255
    for stage in stages:
        saved = loader.validate_resolved_config(stage, verify_layout_identity=False)
        root = Path(saved["paths"]["output_root"])
        assert all(len(part.encode()) <= 255 for part in common.paths.resolve_config_run_dir(saved).relative_to(root).parts)


def _plan_children(*, b_scale: float = 1.0, a1_scale: float = 1.0) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the resolved B and A1 children of a matched plan with explicit pair settings."""
    raw = configs.transient_matched_config()
    raw["training"]["b"]["lr_scale"] = b_scale
    raw["training"]["a1"]["lr_scale"] = a1_scale
    plan = configs.resolve_plan(raw)
    return dict(plan.b), dict(plan.a1)


def test_pair_key_names_rollout_and_one_shared_learning_rate_scale() -> None:
    """Equal B and A1 scales share one lrs token; the rollout is B's window length; no budget, which A0's K in the seed group sets."""
    b, a1 = _plan_children(b_scale=0.5, a1_scale=0.5)

    assert naming.pair_key(b, a1, None) == "b-a1__rollout-4__lrs-0p5"
    assert b["run"]["layout"]["pair"] == a1["run"]["layout"]["pair"] == naming.pair_key(b, a1, None)


def test_pair_key_separates_unequal_learning_rate_scales() -> None:
    """Different B and A1 scales are named separately."""
    b, a1 = _plan_children(b_scale=1.0, a1_scale=0.25)

    assert naming.pair_key(b, a1, None) == "b-a1__rollout-4__lrs-b-1__lrs-a1-0p25"


def test_pair_key_shows_fractional_hour_durations_with_all_their_digits() -> None:
    """Two window strides that differ only in the fourth digit are two pair folders, like two model steps."""
    keys = []
    for stride in (1.001, 1.002):
        b, a1 = _plan_children(b_scale=0.5, a1_scale=0.5)
        authored = {"training": {"b": {"sampling": {"mode": "rollout_window", "rollout_length_h": 4, "window_stride_h": stride}}}}
        b["temporal"]["sampling"].update(authored["training"]["b"]["sampling"])
        keys.append(naming.pair_key(b, a1, authored))

    assert keys == [f"b-a1__rollout-4__lrs-0p5__bsmp-rollout-window__bws-{token}" for token in ("1p001", "1p002")]


def test_pair_key_requires_the_b_child_first() -> None:
    """The key reads B's window, so swapped children are refused."""
    b, a1 = _plan_children()

    with pytest.raises(ValueError, match="B child first"):
        naming.pair_key(a1, b, None)


def test_pair_key_adds_one_token_per_authored_b_a1_leaf_the_fixed_part_does_not_show() -> None:
    """The fixed part shows B's rollout and both scales; other authored B/A1 leaves but memory batches follow in table order; a partial one fails."""
    b, a1 = _plan_children(b_scale=0.5, a1_scale=0.5)
    authored = {
        "optimizer": {"lr": 0.001},
        "training": {
            "b": {
                "sampling": {"mode": "rollout_window", "rollout_length_h": 4, "window_stride_h": 16},
                "curriculum": {"lengths_h": [3, 6], "milestone_fractions": [0.0, 0.25]},
                "lr_scale": 0.5,
                "memory_batch": 1,
            },
            "a1": {"lr_scale": 0.5, "memory_batch": 16},
        },
    }
    # The values are those B trains with, here the ones this file resolves to.
    b["temporal"]["sampling"].update(authored["training"]["b"]["sampling"])
    b["training"]["curriculum"] = authored["training"]["b"]["curriculum"]

    assert naming.pair_key(b, a1, authored) == ("b-a1__rollout-4__lrs-0p5__bcur-3-6-at-0-0p25__bsmp-rollout-window__bws-16")
    with pytest.raises(loader.ConfigError, match=r"part of name token 'bcur' but not 'training\.b\.curriculum\.milestone_fractions'"):
        naming.pair_key(b, a1, {"training": {"b": {"curriculum": {"lengths_h": [3, 6]}}}})


def test_editing_a_b_leaf_of_a_plan_file_keeps_the_config_name_and_the_a0_folder(tmp_path: Path) -> None:
    """The config folder holds A0: a B setting of the plan file changes only the pair folder, so a later B edit still finds its A0."""
    raw = configs.transient_matched_config()
    name = configs.source_for(raw).name
    shared = {key: value for key, value in raw.items() if key not in {"task", "model"}}
    shared["optimizer"] = {key: value for key, value in raw["optimizer"].items() if key != "lr"}
    configs.write_yaml(tmp_path / _TREE / raw["task"] / "base.yaml", shared)
    path = tmp_path / _TREE / raw["task"] / "experiments" / "group" / f"{name}.yaml"

    def resolve(b_leaves: dict[str, Any]) -> Any:
        authored = {"task": raw["task"], "base": "../../base.yaml", "model": raw["model"], "optimizer": {"lr": raw["optimizer"]["lr"]}}
        configs.write_yaml(path, {**authored, "training": {"b": b_leaves}})
        return plan_service.resolve_matched_a1_b_plan(loader.load_authored_config(path), source=naming.config_source_from_path(path))

    first = resolve({"memory_batch": 1})
    second = resolve({"memory_batch": 1, "lr_scale": 0.5})

    assert first.a0["run"]["layout"]["config_name"] == second.a0["run"]["layout"]["config_name"] == name
    assert common.paths.resolve_config_run_dir(first.a0) == common.paths.resolve_config_run_dir(second.a0)
    assert first.b["run"]["layout"]["pair"] == "b-a1__rollout-4__lrs-1"
    assert second.b["run"]["layout"]["pair"] == "b-a1__rollout-4__lrs-b-0p5__lrs-a1-1"


def _plan_file(root: Path, raw: dict[str, Any], b_leaves: dict[str, Any] | None = None) -> Path:
    """Write ``raw`` as a plan file that sets the model, the learning rate and ``b_leaves`` over a base holding the rest."""
    path = configs.write_config(root, raw)
    if b_leaves is not None:
        configs.write_yaml(path, {**loader.load_yaml(path), "training": {"b": b_leaves}})
    return path


def _train_plan(path: Path, **overrides: Any) -> plan_service.MatchedA1BPlan:
    """Resolve a plan file with CLI overrides as ``train`` does."""
    requested = loader.apply_training_overrides(loader.load_authored_config(path), **overrides)
    return plan_service.resolve_matched_a1_b_plan(requested, source=naming.config_source_from_path(path))


def test_the_pair_key_names_the_values_b_trains_with_when_a_cli_override_rewrites_authored_leaves(tmp_path: Path) -> None:
    """--rollout-length-h rewrites the window stride and curriculum a plan file authors; the pair folder names what B trains with in hours."""
    raw = configs.transient_matched_config()
    path = _plan_file(tmp_path, raw, {key: raw["training"]["b"][key] for key in ("sampling", "curriculum")})

    assert _train_plan(path).b["run"]["layout"]["pair"] == "b-a1__rollout-4__lrs-1__bcur-2-4__bsmp-rollout-window__bws-4__bwo-0"
    assert _train_plan(path, rollout_length_h=2).b["run"]["layout"]["pair"] == "b-a1__rollout-2__lrs-1__bcur-2__bsmp-rollout-window__bws-2__bwo-0"


@pytest.mark.parametrize(
    ("leaf", "value", "token"),
    [
        ("curriculum", {"milestone_fractions": [0.0, 0.25]}, "bcur-2-4-at-0-0p25"),
        ("curriculum", {"lengths_h": [2], "milestone_fractions": [0.0]}, "bcur-2"),
        ("sampling", {"window_stride_h": 2}, "bws-2"),
        ("sampling", {"window_offset_h": 2}, "bwo-2"),
    ],
    ids=["curriculum-spacing", "curriculum-end", "window-stride", "window-offset"],
)
def test_an_inherited_b_value_the_rollout_does_not_imply_names_the_pair_so_an_override_never_shares_its_folder(
    tmp_path: Path, leaf: str, value: dict[str, Any], token: str
) -> None:
    """A same-horizon --rollout-length-h rewrites an inherited curriculum or stride; the run without it names that value, so the folders differ."""
    raw = configs.transient_matched_config()
    raw["training"]["b"][leaf].update(value)  # in the base the plan file inherits from
    path = _plan_file(tmp_path, raw)

    inherited, overridden = _train_plan(path).b["run"]["layout"], _train_plan(path, rollout_length_h=4).b["run"]["layout"]
    assert inherited["branch_id"] != overridden["branch_id"]
    assert (inherited["pair"], overridden["pair"]) == (f"b-a1__rollout-4__lrs-1__{token}", "b-a1__rollout-4__lrs-1")


def test_a_window_key_a_trajectory_plan_sets_but_its_override_drops_is_a_config_error_naming_it(tmp_path: Path) -> None:
    """--rollout-length-h gives trajectory sampling only a rollout length; a window stride the file still sets is refused by its path."""
    raw = configs.transient_matched_config(model_kind="rno")
    path = _plan_file(tmp_path, raw, {"sampling": {"mode": "trajectory", "window_stride_h": 4}})

    with pytest.raises(loader.ConfigError, match=r"training\.b\.sampling\.window_stride_h"):
        _train_plan(path, rollout_length_h=2)


def test_trial_leaf_formats_number_label_and_sorted_values() -> None:
    """Zero-padded number, model label, then one name-value token per sampled parameter sorted by name."""
    config = configs.resolve(configs.direct_config())
    values = {"lr": 0.00038836, "batch_size": 16, "warmup": True, "momentum_weight": 123456.7, "scheduler": "Plateau X", "budget": 3655.0}

    assert naming.trial_leaf(7, config, {}) == "0007__fno_m4x5_h8_l2_p0p1"
    assert naming.trial_leaf(7, config, values) == (
        "0007__fno_m4x5_h8_l2_p0p1__batch_size-16__budget-3p655e3__lr-3p88em4__momentum_weight-1p23e5__scheduler-plateau-x__warmup-yes"
    )
    assert naming.trial_leaf(12345, config, {}).startswith("12345__")
    with pytest.raises(ValueError, match="non-negative integer"):
        naming.trial_leaf(-1, config, {})
    with pytest.raises(ValueError, match="finite"):
        naming.trial_leaf(1, config, {"lr": float("nan")})


_LAYOUT = {
    "config_name": "fno_m4x5_h8_l2",
    "seed": 9,
    "revision": None,
    "budget_epochs": 40,
    "units_per_update": 16,
    "schedule": "cosine",
    "stage": "single",
    "pair": None,
    "trial": None,
}


def test_run_name_follows_steady_stage_pair_revision_and_trial() -> None:
    """Every run names budget, k and schedule; staged runs append pair and stage; a revision stays last; trials use study and number."""
    group = "seed-9__ep-40__k-16__sch-cosine"
    pair = "b-a1__rollout-4__lrs-1"
    study = {**_LAYOUT, "family": "optuna", "config_name": "fno_search", "trial": "0003__fno_m4x5_h8_l2"}

    assert naming.run_name(_LAYOUT) == f"fno_m4x5_h8_l2__{group}"
    assert naming.run_name({**_LAYOUT, "revision": "fixed"}) == f"fno_m4x5_h8_l2__{group}__rev-fixed"
    assert naming.run_name({**_LAYOUT, "stage": "a0"}) == f"fno_m4x5_h8_l2__{group}__a0"
    assert naming.run_name({**_LAYOUT, "stage": "a1", "pair": pair, "revision": "fixed"}) == f"fno_m4x5_h8_l2__{group}__rev-fixed__{pair}__a1"
    assert naming.parent_label({**_LAYOUT, "family": "tests", "revision": "fixed"}) == f"tests__fno_m4x5_h8_l2__{group}__rev-fixed"
    assert naming.run_name(study) == "fno_search__trial-0003"
    assert naming.parent_label({**study, "revision": "fixed"}) == "optuna__fno_search__ep-40__rev-fixed__seed-9"


@pytest.mark.parametrize("change", [{"budget_epochs": 80}, {"units_per_update": 4}, {"schedule": "reduce-on-plateau"}])
def test_another_budget_k_or_schedule_is_another_run_name(change: dict[str, Any]) -> None:
    """A run never changes its budget, k or schedule: each names the run, so another value is another run beside the first."""
    assert naming.run_name({**_LAYOUT, **change}) != naming.run_name(_LAYOUT)
    with pytest.raises(ValueError, match="positive integer"):
        common.paths.seed_group_name({**_LAYOUT, "units_per_update": 0})


def test_a_seed_group_beyond_the_component_limit_is_refused_where_it_becomes_a_directory() -> None:
    """A saved revision fits as a label but not inside the seed-group directory, which saved-config validation refuses as a config error."""
    saved = configs.resolve(configs.direct_config())
    saved["run"]["revision"] = saved["run"]["layout"]["revision"] = "r" * 240

    with pytest.raises(ValueError, match=r"seed group must not exceed 255 UTF-8 bytes.*got \d+ bytes"):
        common.paths.resolve_config_run_dir(saved)
    with pytest.raises(loader.ConfigError, match=r"seed group must not exceed 255 UTF-8 bytes"):
        loader.validate_resolved_config(saved, verify_layout_identity=False)


def test_resolved_layout_is_a_pure_function_of_config_source_and_revision(tmp_path: Path) -> None:
    """The same inputs give the same layout; only the revision and the source change it."""
    raw = configs.direct_config()
    source = configs.source_for(raw)
    first = loader.resolve_config(copy.deepcopy(raw), source=source, output_root=tmp_path)
    second = loader.resolve_config(copy.deepcopy(raw), source=source, output_root=tmp_path)
    revised = loader.resolve_config(loader.apply_training_overrides(raw, revision="fixed-loss"), source=source, output_root=tmp_path)

    assert first["run"] == second["run"]
    assert first["run"]["layout"] == {
        "task": "steady_flow",
        "dataset": "synthetic_train",
        "family": "tests",
        "config_name": source.name,
        "model_label": "fno_m4x5_h8_l2_p0p1",
        "seed": 17,
        "revision": None,
        "budget_epochs": raw["training"]["budget_epochs"],
        "units_per_update": raw["training"]["units_per_update"],
        "schedule": "cosine",
        "stage": "single",
        "pair": None,
        "trial": None,
        "a0_id": first["run"]["layout"]["a0_id"],
        "branch_id": None,
    }
    group = f"seed-17__ep-{raw['training']['budget_epochs']}__k-{raw['training']['units_per_update']}__sch-cosine"
    assert first["run"]["name"] == f"{source.name}__{group}"
    assert revised["run"]["revision"] == revised["run"]["layout"]["revision"] == "fixed-loss"
    assert revised["run"]["name"] == f"{source.name}__{group}__rev-fixed-loss"
    assert revised["run"]["layout"]["a0_id"] == first["run"]["layout"]["a0_id"]
    assert common.paths.resolve_config_run_dir(revised) == common.paths.resolve_config_run_dir(first).with_name(f"{group}__rev-fixed-loss")


def test_resolver_rejects_a_mismatching_source_task_and_config_name() -> None:
    """The source task must equal the config task and a source with its file's leaves must carry the name they derive."""
    raw = configs.direct_config()
    label = configs.source_for(raw).name
    authored = {"model": raw["model"], "optimizer": {"lr": raw["optimizer"]["lr"]}}

    with pytest.raises(loader.ConfigError, match="Task config path mismatch"):
        loader.resolve_config(copy.deepcopy(raw), source=naming.ConfigSource("transient_drying", "tests", label))
    loader.resolve_config(copy.deepcopy(raw), source=naming.ConfigSource("steady_flow", "tests", label, authored))
    with pytest.raises(loader.ConfigError, match=rf"must be {label!r}"):
        loader.resolve_config(copy.deepcopy(raw), source=naming.ConfigSource("steady_flow", "tests", "other", authored))


def test_saved_layout_must_match_its_config_for_execution() -> None:
    """Execution rejects a layout whose dataset, revision or model label contradicts the saved config."""
    config = configs.resolve(configs.direct_config())
    loader.validate_resolved_config(config)

    for key, value, message in (
        ("dataset", "other_dataset", "seed, revision, epoch budget"),
        ("revision", "x", "seed, revision, epoch budget"),
        ("budget_epochs", 5, "seed, revision, epoch budget"),
        ("units_per_update", 5, "units per update and schedule"),
        ("schedule", "constant", "units per update and schedule"),
        ("model_label", "fno_m9x9_h8_l2", "Model label contradicts"),
    ):
        tampered = copy.deepcopy(config)
        tampered["run"]["layout"][key] = value
        with pytest.raises(loader.ConfigError, match=message):
            loader.validate_resolved_config(tampered)


def test_layout_identity_is_recomputed_only_when_verification_is_requested() -> None:
    """An initial-stage identity that the running implementation does not reproduce fails execution but not structural validation."""
    config = configs.resolve(configs.direct_config())
    drifted = copy.deepcopy(config)
    drifted["run"]["layout"]["a0_id"] = "f" * 16

    with pytest.raises(loader.ConfigError, match="Initial run layout identity"):
        loader.validate_resolved_config(drifted)
    structural = loader.validate_resolved_config(drifted, verify_layout_identity=False)
    assert structural["run"]["layout"]["a0_id"] == "f" * 16
    drifted["run"]["layout"]["dataset"] = "other_dataset"
    with pytest.raises(loader.ConfigError, match="seed, revision, epoch budget"):
        loader.validate_resolved_config(drifted, verify_layout_identity=False)
