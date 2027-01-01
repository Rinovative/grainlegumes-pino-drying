"""Protect config sources, model labels, config-name validation, trial leaves and run names.

Responsibilities:
  - Check the (task, family, name) source derived from canonical and external config paths
  - Check model labels, the config-name rule, trial leaves and run names, including the length tokens of seed groups and studies
  - Check that the token table of configs/README.md documents exactly the code's name tokens
  - Check that revisions and the derived layout reach the resolved config as a pure function of its inputs
  - Check that the live model label is recomputed only when validation requests it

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
            f"{_TREE}/steady_flow/experiments/comparison/fno_m4x5_h8_l2.yaml",
            ("steady_flow", "comparison", "fno_m4x5_h8_l2"),
        ),
        (f"{_TREE}/transient_drying/networks/uno.yaml", ("transient_drying", "networks", None)),
    ],
)
def test_canonical_paths_name_task_family_and_stem(tmp_path: Path, relative: str, expected: tuple[str, str, str | None]) -> None:
    """The canonical tree alone decides task, family and name, a network file taking its name when it is resolved; the file need not exist."""
    assert naming.config_source_from_path(tmp_path / relative) == naming.ConfigSource(*expected)


def test_external_yaml_takes_its_task_from_the_yaml(tmp_path: Path) -> None:
    """A YAML outside the canonical tree is the explicit external family, labelled by its stem."""
    experiment = configs.write_yaml(tmp_path / "request.yaml", {"task": "steady_flow"})
    taskless = configs.write_yaml(tmp_path / "taskless.yaml", {"model": {}})

    assert naming.config_source_from_path(experiment) == naming.ConfigSource("steady_flow", "external", "request")
    with pytest.raises(loader.ConfigError, match="must declare a task"):
        naming.config_source_from_path(taskless)
    with pytest.raises(FileNotFoundError):
        naming.config_source_from_path(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    "relative",
    [
        f"{_TREE}/steady_flow/base.yaml",
        f"{_TREE}/steady_flow/experiments/plain.yaml",
        f"{_TREE}/steady_flow/physics.yaml",
        f"{_TREE}/steady_flow/experiments/optuna/plain.yaml",
        f"{_TREE}/steady_flow/experiments/networks/plain.yaml",
        f"{_TREE}/steady_flow/experiments/family/plain.yml",
        f"{_TREE}/steady_flow/search.yaml",
        f"{_TREE}/{_TREE}/steady_flow/experiments/family/plain.yaml",
    ],
)
def test_other_shapes_below_the_canonical_tree_are_rejected(tmp_path: Path, relative: str) -> None:
    """Base, physics and search files, a missing or reserved family, another suffix and a repeated tree are no experiments."""
    with pytest.raises(loader.ConfigError, match=r"must be configs/03_learning|ambiguous"):
        naming.config_source_from_path(tmp_path / relative)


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
    assert naming.model_label(spectral) == "pi-uno_m5x4_h8_u1-2_p0p1_r0p5__spec"


def test_configs_readme_documents_every_name_token() -> None:
    """The table in configs/README.md names every config-name token and no other."""
    assert {row["Token"].strip("`") for row in _readme_rows("Setting tokens")} == set(naming._TOKENS)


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


@pytest.fixture
def unshortened(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a name show every token, however long it gets."""
    monkeypatch.setattr(naming, "_LONGEST_CONFIG_NAME", 1000)


@pytest.mark.usefixtures("unshortened")
def test_steady_config_name_shows_every_authored_leaf_in_table_order() -> None:
    """Each leaf the file sets has its token; unnamed leaves add nothing; a multi-leaf token needs all of its leaves."""
    raw = configs.direct_config(physics_enabled=True)
    authored = {
        "run": {"seed": 3, "device": "cuda"},
        "tracking": {"wandb": {"mode": "online"}},
        "data": {
            "evaluation_batch_size": 4,
            "num_workers": 4,
            "train_dataset": "x",
            "mirror": True,
            "flow_reference": "permeability",
        },
        "scheduler": {"kind": "reduce_on_plateau", "factor": 0.5, "patience": 20},
        "training": {"length": 300, "units_per_update": 16, "memory_batch": 4, "weight_average": 0.999},
        "optimizer": {"lr": 0.000388361, "weight_decay": 0.0001, "betas": [0.9, 0.999]},
        "loss": {
            "data": {"weight": 0.5},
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

    # Length, k and the scheduler kind name the seed group of every run, so the config name never repeats them.
    assert _name(raw, authored) == (
        "pi-fno_m4x5_h8_l2_p0p1__fd__crop-2__w-1-1e3-100__wu-0p167-0p5-0p5__lw-0p5__fref-permeability__mir-yes"
        "__lr-3p88em4__wd-1em4__betas-0p9-0p999__schf-0p5__schp-20__ema-0p999"
    )
    assert _name(raw, {"scheduler": {"kind": "cosine"}}) == "pi-fno_m4x5_h8_l2_p0p1__fd"
    all_equal = {"loss": {"physics": {term: {"target": 5.0} for term in ("momentum_weight", "continuity_weight", "boundary_weight")}}}
    assert _name(raw, all_equal) == "pi-fno_m4x5_h8_l2_p0p1__fd__w-5"
    assert _name(raw, {}) == "pi-fno_m4x5_h8_l2_p0p1__fd"


@pytest.mark.usefixtures("unshortened")
def test_transient_physics_name_shows_scheme_chi_start_and_the_six_weights_in_term_order() -> None:
    """A transient PI file names its scheme, chi and start hours, and w and wu show heat, vapour, surface, internal, total water and boundary."""
    raw = configs.transient_config()
    raw["loss"]["physics"] = configs.transient_physics(targets={"heat": 0.0, "vapour": 1.0, "boundary": 3.0}, time_scheme="backward_euler")
    raw["loss"]["physics"]["start_h"] = {"dt_10": None, "dt_2": 1.2345, "dt_0p25": 3}
    authored = {"loss": {"physics": raw["loss"]["physics"]}}
    assert _name(raw, authored).endswith("__fd__crop-1__ts-backward-euler__chi-1__t0-0p25x3-2x1p2345-10xoff__w-0-1-0p5-0p5-0p5-3__wu-0p5")


def test_the_input_switches_a_file_sets_are_part_of_its_name_and_inherited_ones_are_not() -> None:
    """A file that sets switches against the base shows each as a short token; one that inherits them all shows none."""
    raw = configs.transient_config()
    assert _name(raw, {}) == naming.model_label(configs.resolve(raw))
    switches = {"pressure": False, "equilibrium_distance": True, "kinetics": "rates"}
    raw["model_inputs"] = switches
    assert _name(raw, {"model_inputs": switches}).endswith("__pres-no__eqd-yes__kin-rates")


def test_name_values_round_and_a_u_shape_reads_its_three_numbers() -> None:
    """A float shows three significant digits; a U shape names its halvings, its middle layers and, only when it has them, its end layers."""
    raw = configs.direct_config()

    assert _name(raw, {"optimizer": {"lr": 0.0003881}}).endswith("__lr-3p88em4")
    # The keys of the grid and step shares are values too: the name shows both, ascending.
    assert _name(raw, {"data": {"coarse_shares": {"stride_10": 0.2, "stride_2": 0.5}}}).endswith("__cg-2x0p5-10x0p2")
    shares = {"dt_10": 0.5, "dt_2": 0.3, "dt_0p25": 0.2}
    assert _name(raw, {"data": {"time_step_shares": shares}}).endswith("__dts-0p25x0p2-2x0p3-10x0p5")
    assert _name(raw, {"data": {"coarse_shares": None}}).endswith("__cg-none")

    shape = {"modes_x": 4, "modes_y": 5, "hidden_channels": 8, "halvings": 2, "middle_layers": 3, "domain_padding": 0.1, "mode_ratio": 0.4951}
    for end_layers, token in ((False, "_u2-3_"), (True, "_u2-3-e_")):
        label = learning.models.naming.architecture_label({"model": {"kind": "uno", "params": {**shape, "end_layers": end_layers}}})
        assert label == f"uno_m5x4_h8{token}p0p1_r0p495"


def test_a_partly_set_multi_leaf_token_is_refused_naming_the_missing_leaf() -> None:
    """A token that shows several leaves together never fills one from a default: the file sets all of them or none."""
    raw = configs.direct_config(physics_enabled=True)

    with pytest.raises(loader.ConfigError, match=r"part of name token 'w' but not 'loss\.physics\.continuity_weight\.target'"):
        _name(raw, {"loss": {"physics": {"momentum_weight": {"target": 1.0}}}})


@pytest.mark.usefixtures("unshortened")
def test_a_drying_name_shows_its_sampling_noise_share_and_rollout_part() -> None:
    """Every drying training leaf has its token, durations in hours; the memory batches of both parts add nothing."""
    authored = {
        "loss": {"data": {"weight": 0.5}},
        "data": {"spatial_stride": 2},
        "model": {"output": "state", "nonnegative_water": True},
        "optimizer": {"lr": 0.001},
        "temporal": {"temporal_conditioning": {"kind": "none"}, "sampling": {"mode": "trajectory", "rollout_length_h": 32}},
        "training": {
            "memory_batch": 16,
            "start_state_noise": 0.5,
            "normal_share": 0.25,
            "rollout": {"length_h": 48, "lr_scale": 0.5, "memory_batch": 1},
        },
    }

    assert _name(configs.transient_config(), authored) == (
        "fno_m4x5_h8_l2_p0p1__lw-0p5__stride-2__out-state__nnw-yes__lr-1em3__tcond-none__smp-trajectory__win-32__ssn-0p5__ns-0p25__roll-48__rlr-0p5"
    )


def test_an_authored_leaf_no_token_shows_is_refused_by_its_key() -> None:
    """The name is complete: a leaf outside the token table and the exclusion list stops the config."""
    raw = configs.direct_config()

    with pytest.raises(loader.ConfigError, match=r"add a name token for optimizer\.mystery"):
        _name(raw, {"optimizer": {"lr": 0.001, "mystery": 1}})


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

    assert configs.resolve_file(path)["run"]["layout"]["config_name"] == path.stem
    base_path = tmp_path / _TREE / "steady_flow" / "base.yaml"
    base = loader.load_yaml(base_path)
    base["training"]["units_per_update"] += 1
    base["optimizer"]["weight_decay"] += 0.5
    base["training"]["length"] += 1
    configs.write_yaml(base_path, base)
    assert configs.resolve_file(path)["run"]["layout"]["config_name"] == path.stem

    renamed = path.with_name("request.yaml")
    renamed.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(loader.ConfigError, match=r"must be 'fno_m4x5_h8_l2_p0p1__lr-1em3'"):
        configs.resolve_file(renamed)
    network = configs.write_yaml(tmp_path / _TREE / "steady_flow/networks/fno.yaml", loader.load_yaml(path) | {"base": "../base.yaml"})
    layout = configs.resolve_file(network)["run"]["layout"]
    assert (layout["family"], layout["config_name"]) == ("networks", path.stem)  # a network file is named by its kind and derives the rest


def test_an_external_yaml_with_a_wrong_name_is_refused_even_by_a_relative_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A YAML outside the canonical tree needs its computed name; a relative path to a maintained file is still recognised as one."""
    path = configs.write_yaml(tmp_path / "request.yaml", configs.direct_config())

    with pytest.raises(loader.ConfigError, match=r"must be 'fno_m4x5_h8_l2_p0p1_"):
        configs.resolve_file(path)
    maintained = configs.write_config(tmp_path, configs.direct_config(), canonical_root=tmp_path)
    monkeypatch.chdir(tmp_path)
    assert naming.config_source_from_path(maintained.relative_to(tmp_path)).family == configs.TEST_FAMILY


def test_a_name_beyond_the_component_limit_is_a_resolve_time_error_with_its_byte_count() -> None:
    """The limit case (a very long revision label on a plausible name) stays an error at load, naming the byte count."""
    raw = configs.direct_config()
    requested = loader.apply_training_overrides(raw, revision="r" * 250)

    with pytest.raises(loader.ConfigError, match=r"must not exceed 255 UTF-8 bytes.*got \d+ bytes"):
        loader.resolve_config(requested, source=configs.source_for(raw))


def test_a_trial_is_named_by_its_padded_number_and_its_model_label() -> None:
    """The number sorts the folders of a study; the drawn values stay in the saved config."""
    config = configs.resolve(configs.direct_config())

    assert naming.trial_leaf(7, config) == "0007__fno_m4x5_h8_l2_p0p1"
    with pytest.raises(ValueError, match="non-negative integer"):
        naming.trial_leaf(-1, config)


def test_a_name_too_long_to_read_ends_in_the_digest_of_the_settings_its_file_sets() -> None:
    """The label stays and a changed setting changes the name; a file with few settings keeps its tokens."""
    raw = configs.direct_config()
    authored = {
        "optimizer": {"lr": 0.001, "weight_decay": 0.0001, "betas": [0.9, 0.999]},
        "scheduler": {"factor": 0.5, "patience": 20},
        "training": {"weight_average": 0.999},
        "data": {"mirror": True, "flow_reference": "permeability"},
    }
    long = _name(raw, authored)

    assert re.fullmatch(r"fno_m4x5_h8_l2_p0p1_[0-9a-f]{8}", long)
    assert _name(raw, {**authored, "optimizer": {**authored["optimizer"], "lr": 0.002}}) != long


_LAYOUT = {
    "config_name": "fno_m4x5_h8_l2",
    "seed": 9,
    "revision": None,
    "length": 640000,
    "units_per_update": 16,
    "schedule": "cosine",
    "trial": None,
}


def test_run_name_follows_the_seed_group_the_revision_and_the_trial() -> None:
    """Every run names length, k and schedule; a revision stays last; trials use study and number."""
    group = "seed-9__n-640000__k-16__sch-cosine"
    study = {**_LAYOUT, "family": "optuna", "config_name": "fno_search", "trial": "0003__fno_m4x5_h8_l2"}

    assert naming.run_name(_LAYOUT) == f"fno_m4x5_h8_l2__{group}"
    assert naming.run_name({**_LAYOUT, "revision": "fixed"}) == f"fno_m4x5_h8_l2__{group}__rev-fixed"
    assert naming.run_name(study) == "fno_search__trial-0003"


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
        "length": raw["training"]["length"],
        "units_per_update": raw["training"]["units_per_update"],
        "schedule": "cosine",
        "trial": None,
    }
    group = f"seed-17__n-{raw['training']['length']}__k-{raw['training']['units_per_update']}__sch-cosine"
    assert first["run"]["name"] == f"{source.name}__{group}"
    assert revised["run"]["revision"] == revised["run"]["layout"]["revision"] == "fixed-loss"
    assert revised["run"]["name"] == f"{source.name}__{group}__rev-fixed-loss"
    assert loader.allocation_digest(revised) == loader.allocation_digest(first)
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
        ("dataset", "other_dataset", "seed, revision, length"),
        ("revision", "x", "seed, revision, length"),
        ("length", 5, "seed, revision, length"),
        ("units_per_update", 5, "units per update and schedule"),
        ("schedule", "reduce-on-plateau", "units per update and schedule"),
        ("model_label", "fno_m9x9_h8_l2", "Model label contradicts"),
    ):
        tampered = copy.deepcopy(config)
        tampered["run"]["layout"][key] = value
        with pytest.raises(loader.ConfigError, match=message):
            loader.validate_resolved_config(tampered)


def test_the_model_label_is_recomputed_only_when_verification_is_requested() -> None:
    """A label that the running naming functions do not reproduce fails execution but not structural validation."""
    config = configs.resolve(configs.direct_config())
    drifted = copy.deepcopy(config)
    drifted["run"]["layout"]["model_label"] = "fno_m9x9_h8_l2"

    structural = loader.validate_resolved_config(drifted, verify_layout_identity=False)
    assert structural["run"]["layout"]["model_label"] == "fno_m9x9_h8_l2"
    drifted["run"]["layout"]["dataset"] = "other_dataset"
    with pytest.raises(loader.ConfigError, match="seed, revision, length"):
        loader.validate_resolved_config(drifted, verify_layout_identity=False)
