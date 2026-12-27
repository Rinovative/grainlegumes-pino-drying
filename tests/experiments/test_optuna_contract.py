"""Protect Optuna semantics with artificial configs and controlled fake trials.

Responsibilities:
  - Check search admission, exact types, the sampler and pruner built, the trial budget, transient A0 study admission, and package identity
  - Check that the median pruner starts after trained trials only, never counting a repeated trial
  - Check that the signature binds the sampler and its seed, the pruner's start point and the Optuna version, that a base
    outside its own search space is refused, and that a physics twin equals its supervised experiment outside physics
  - Check that values which fail only together are refused with the study: a depth and its coarsening, a width and its
    channel MLP expansion, and the largest modes with a schedule and mode ratio on the bound Dataset's grid
  - Check that every maintained study embeds its architecture's experiment and exports a best config that the documented
    train command admits

Design principles:
  - Invalid searches and physical-package drift fail before study allocation

This module does NOT:
  - Sample third-party outcome goldens or run production optimization
"""

from __future__ import annotations

import copy
import re
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import optuna
import pytest
import yaml
from support import configs, optuna_trials
from support.synthetic_task import admitted_manifest

from src import common, datasets, experiments
from src.experiments.cli import cli_config_preflight
from src.experiments.config import experiments_config_naming as naming
from src.experiments.config import experiments_config_preflight as preflight

if TYPE_CHECKING:
    from collections.abc import Callable

_REPOSITORY = Path(__file__).resolve().parents[2]
_STUDY_PATHS = sorted((_REPOSITORY / "configs/03_learning").glob("*/optuna/*.yaml"))

optuna_runtime = experiments.tuning.optuna
search_space = experiments.tuning.search_space


def _load_a0_study(tmp_path: Path) -> optuna_runtime.OptunaStudyConfig:
    """Load a test-owned transient A0 study against an exact test-owned Dataset ID."""
    path = configs.write_yaml(tmp_path / "synthetic-a0-study.yaml", configs.optuna_transient_a0_config())
    return optuna_runtime.load_optuna_study_config(path, train_dataset="synthetic_transient_train")


def _write_study(
    tmp_path: Path,
    payload: dict[str, Any] | None = None,
) -> Path:
    """Write one compact test-owned study request."""
    selected = copy.deepcopy(payload or configs.optuna_config())
    selected["experiment"]["data"]["train_dataset"] = "synthetic_train"
    return configs.write_yaml(tmp_path / "synthetic-study.yaml", selected)


def test_minimal_optuna_config_resolves_without_production_files(
    tmp_path: Path,
) -> None:
    """Resolve complete study and search policy from artificial YAML."""
    configured = configs.optuna_config()
    study_path = _write_study(tmp_path, configured)
    study = optuna_runtime.load_optuna_study_config(study_path)

    assert study.study["name"] == study_path.stem
    assert (study.base_config["run"]["layout"]["family"], study.base_config["run"]["layout"]["config_name"]) == ("optuna", study_path.stem)
    assert study.study.items() >= configured["study"].items()
    assert study.base_config["data"]["train_dataset"] == "synthetic_train"
    assert study.base_config["run"]["seed"] == (configured["experiment"]["run"]["seed"])


def test_epoch_override_is_applied_before_optuna_resolution_and_signature(
    tmp_path: Path,
) -> None:
    """Bind a study's total epoch override to its scientific signature."""
    payload = configs.optuna_config()
    path = _write_study(tmp_path, payload)
    default = optuna_trials.with_configured_identities(optuna_runtime.load_optuna_study_config(path))
    shortened = optuna_trials.with_configured_identities(optuna_runtime.load_optuna_study_config(path, epochs=2, train_dataset="synthetic_ood"))
    dataset_changed = optuna_trials.with_configured_identities(optuna_runtime.load_optuna_study_config(path, train_dataset="synthetic_ood"))

    # The override sets the budget K, which this study's trials train whole.
    assert (shortened.study["full_budget_epochs"], shortened.base_config["training"]["budget_epochs"]) == (2, 2)
    assert shortened.base_config["data"]["train_dataset"] == "synthetic_ood"
    default_signature = optuna_runtime.build_study_signature(default)["digest"]
    assert optuna_runtime.build_study_signature(shortened)["digest"] != default_signature
    assert optuna_runtime.build_study_signature(dataset_changed)["digest"] != default_signature
    assert payload["experiment"]["training"]["budget_epochs"] != 2


def test_a_trial_trains_the_study_fraction_of_the_budget_and_the_study_identity_binds_both(tmp_path: Path) -> None:
    """Half of K = 4 is a 2-epoch trial; the whole of K = 2 trains as long but is another study, and a fraction that splits an epoch is refused."""
    payload = configs.optuna_config()
    payload["study"]["budget_fraction"] = 0.5
    half = optuna_trials.with_configured_identities(optuna_runtime.load_optuna_study_config(_write_study(tmp_path, payload), epochs=4))
    whole = optuna_trials.with_configured_identities(optuna_runtime.load_optuna_study_config(_write_study(tmp_path), epochs=2))

    assert (half.study["full_budget_epochs"], half.study["budget_fraction"], half.base_config["training"]["budget_epochs"]) == (4, 0.5, 2)
    assert whole.base_config["training"]["budget_epochs"] == 2
    assert optuna_runtime.build_study_signature(half)["payload"]["trial_budget"] == {
        "full_budget_epochs": 4,
        "budget_fraction": 0.5,
        "budget_epochs": 2,
    }
    assert optuna_runtime.build_study_signature(half)["digest"] != optuna_runtime.build_study_signature(whole)["digest"]
    with pytest.raises(ValueError, match="choose K so that the trial budget is whole"):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, payload), epochs=3)
    for fraction in (0.0, 1.5, None):
        payload["study"]["budget_fraction"] = fraction
        with pytest.raises(ValueError, match=r"budget_fraction must be a number in \(0, 1\]"):
            optuna_runtime.load_optuna_study_config(_write_study(tmp_path, payload))


def test_a_trial_run_identity_names_the_trial_budget_its_k_and_the_schedule_its_study_binds(tmp_path: Path) -> None:
    """A trial's seed group and identity carry the study's trial budget, the sampled k and the bound schedule; another k is another run."""
    payload = configs.optuna_config()
    payload["study"]["budget_fraction"] = 0.5
    payload["search_space"]["training.units_per_update"] = _UNITS_PER_UPDATE
    study = optuna_trials.with_configured_identities(optuna_runtime.load_optuna_study_config(_write_study(tmp_path, payload), epochs=4))
    signature = optuna_runtime.build_study_signature(study)["payload"]

    def trial_layout(k: int) -> dict[str, Any]:
        trial = optuna.trial.FixedTrial({"hidden_channels": 8, "learning_rate": 1.0e-3, "units_per_update": k})
        # Optuna's trial number is a read-only property, which the driver's protocol states as an attribute.
        return optuna_runtime._prepare_trial_config(study, cast("Any", trial), sampler_seed=0, search_signature="signature")[0]["run"]["layout"]

    layout = trial_layout(4)
    schedule = common.names.text_token(signature["scientific_base_config"]["scheduler"]["kind"])
    assert (layout["budget_epochs"], layout["units_per_update"], layout["schedule"]) == (signature["trial_budget"]["budget_epochs"], 4, schedule)
    assert common.paths.seed_group_name(layout) == f"seed-{study.base_config['run']['seed']}__ep-2__k-4__sch-{schedule}"
    assert trial_layout(2)["a0_id"] != layout["a0_id"]


def test_a_study_revision_is_bounded_by_the_study_directory_not_by_a_seed_group_trials_never_use(tmp_path: Path) -> None:
    """Trials live below their study: a revision that fills the study directory name loads; one character more is a config error."""
    path = _write_study(tmp_path)
    layout = optuna_runtime.load_optuna_study_config(path).base_config["run"]["layout"]
    revision = "r" * (255 - len(common.paths.study_group_name(layout["config_name"], layout["budget_epochs"], "")))
    assert len(common.paths.seed_group_name({**layout, "revision": revision})) > 255  # the seed group would not fit one component

    study = optuna_runtime.load_optuna_study_config(path, revision=revision)
    study_dir = common.paths.resolve_config_run_dir(study.base_config).parents[1]
    assert study_dir.name == common.paths.study_group_name(layout["config_name"], layout["budget_epochs"], revision)
    with pytest.raises(ValueError, match=r"study directory must not exceed 255 UTF-8 bytes"):
        optuna_runtime.load_optuna_study_config(path, revision=f"{revision}r")


@pytest.mark.parametrize(
    ("spec", "error", "match"),
    [
        ({"kind": "float", "low": True, "high": 1.0}, TypeError, "finite number"),
        ({"kind": "float", "low": 1.0, "high": 0.5}, ValueError, "low < high"),
        ({"kind": "unsupported", "low": 0.1, "high": 1.0}, ValueError, "must be one of"),
    ],
)
def test_invalid_search_spec_fails_before_sampling(spec: dict[str, Any], error: type[Exception], match: str) -> None:
    """Reject representative type, range, and kind errors in the parser."""
    with pytest.raises(error, match=match):
        search_space.parse_search_space({"optimizer.lr": {"name": "rate", **spec}})


def test_unapproved_search_path_is_rejected_during_load(
    tmp_path: Path,
) -> None:
    """Prevent a study from sampling task-owned objective semantics."""
    configured = configs.optuna_config()
    configured["search_space"]["evaluation.objective.id"] = {
        "name": "objective",
        "kind": "categorical",
        "values": ["normalized_group_macro_rmse"],
    }

    with pytest.raises(ValueError, match="not approved"):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, configured))


@pytest.mark.parametrize(
    ("task", "term_path", "admitted"),
    [
        ("steady_flow", "momentum_weight.target", True),
        ("steady_flow", "heat_weight.target", False),
        ("transient_drying", "heat_weight.target", True),
        ("transient_drying", "internal_water_weight.warmup.budget_share", True),
        ("transient_drying", "momentum_weight.target", False),
        ("transient_drying", "vapour_weight.target", False),
    ],
    ids=["steady-own-term", "steady-drying-term", "drying-own-term", "drying-own-warmup", "drying-steady-term", "drying-switched-off-term"],
)
def test_a_study_searches_the_active_physics_weights_of_its_own_task_only(tmp_path: Path, task: str, term_path: str, admitted: bool) -> None:
    """Each task admits the target and warm-up of its own terms; another task's term and a switched-off term (target 0) are refused."""
    steady = task == "steady_flow"
    payload = configs.optuna_config(physics_enabled=True) if steady else configs.optuna_transient_a0_config()
    if not steady:
        payload["experiment"]["loss"]["physics"] = configs.transient_physics(targets={"vapour": 0.0})
    high = 0.9 if "warmup" in term_path else 1.0e3  # a warm-up share lies in 0 to 1
    payload["search_space"][f"loss.physics.{term_path}"] = {"name": "weight", "kind": "float", "low": 1.0e-3, "high": high}
    path = configs.write_yaml(tmp_path / "physics-study.yaml", payload)
    train_dataset = "synthetic_train" if steady else "synthetic_transient_train"

    if admitted:
        study = optuna_runtime.load_optuna_study_config(path, train_dataset=train_dataset)
        assert f"loss.physics.{term_path}" in {parameter.path for parameter in study.search_space}
        return
    with pytest.raises(ValueError, match="not approved"):
        optuna_runtime.load_optuna_study_config(path, train_dataset=train_dataset)


@pytest.mark.parametrize(("key", "value"), [("seed", 1.0), ("n_trials", True), ("n_warmup_steps", 1.0)])
def test_study_scalars_require_exact_types(tmp_path: Path, key: str, value: object) -> None:
    """Reject scalar coercion before creating sampler or storage state."""
    configured = configs.optuna_config()
    configured["study"][key] = value

    with pytest.raises(TypeError):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, configured))


def test_an_authored_study_storage_is_refused(tmp_path: Path) -> None:
    """Every study keeps its SQLite database in its own directory, so the study lock there binds every invocation."""
    configured = configs.optuna_config()
    configured["study"]["storage"] = "sqlite:///elsewhere.db"

    with pytest.raises(ValueError, match=r"study must state exactly .*'storage'"):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, configured))


def test_an_invocation_builds_the_sampler_and_pruner_the_study_signature_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass the fixed sampler and pruner settings, the study's seed and its start point to Optuna as the signature states them."""
    runtime_environment = {"torch": "2.5.0", "sif_sha256": None}
    monkeypatch.setattr(optuna_runtime.learning.training.checkpoint, "numerical_environment_identity", lambda: dict(runtime_environment))
    configured = configs.optuna_config()
    loaded = optuna_runtime.load_optuna_study_config(_write_study(tmp_path, configured))
    captured: dict[str, Any] = {}

    def capture(name: str) -> Callable[..., str]:
        return lambda **settings: captured.update({name: settings}) or f"built {name}"

    user_attrs: dict[str, Any] = {}
    enqueued: list[dict[str, Any]] = []
    fake_study = SimpleNamespace(
        direction=SimpleNamespace(name="MINIMIZE"),
        user_attrs=user_attrs,
        trials=[],
        set_user_attr=user_attrs.__setitem__,
        enqueue_trial=enqueued.append,
        optimize=lambda *_args, **_kwargs: None,
    )

    def create_study(**settings: Any) -> Any:
        captured["create_study"] = settings
        return fake_study

    def capture_objective(config: Any, *, sampler_seed: int, search_signature: str) -> Callable[[Any], float]:
        captured["trial_sampler_seed"] = sampler_seed
        captured["trial_signature"] = search_signature
        captured["trial_device"] = config.base_config["run"]["device"]
        return lambda _trial: 0.0

    monkeypatch.setattr(optuna.samplers, "TPESampler", capture("sampler"))
    monkeypatch.setattr(optuna.pruners, "MedianPruner", capture("pruner"))
    monkeypatch.setattr(optuna, "create_study", create_study)
    monkeypatch.setattr(optuna_runtime, "create_objective", capture_objective)
    monkeypatch.setattr(datasets.packages.manifest, "load_package_manifest", admitted_manifest)

    result = optuna_runtime.run_optuna_study(
        loaded,
        n_trials=1,
        output_root=tmp_path / "outputs",
    )

    assert result is fake_study
    # A new study stores no trial yet; its sampler seed derives from the study seed and that count, which the invocation
    # records, and its trials record the same derived seed. TPE never steers away from a trial left running.
    assert captured["sampler"] == {
        "seed": common.random.derive_subseed(loaded.study["seed"], "optuna_sampler_after_0_trials") % 2**32,
        "multivariate": True,
        "constant_liar": False,
        "n_startup_trials": 5,
    }
    assert captured["trial_sampler_seed"] == captured["sampler"]["seed"]
    assert [record["stored_trials"] for key, record in user_attrs.items() if key.startswith("invocation/")] == [0]
    assert captured["pruner"] == {
        "n_startup_trials": 5,
        "n_min_trials": 5,
        "n_warmup_steps": configured["study"]["n_warmup_steps"],
        "interval_steps": 1,
    }
    signed = user_attrs["semantic_signature_payload"]
    assert signed["sampler"] == {
        "kind": "tpe",
        **captured["sampler"],
        "seed": loaded.study["seed"],
        "invocation_seed": "derived_from_seed_and_stored_trial_count",
        "optuna_version": optuna.__version__,
    }
    assert signed["pruner"] == {"kind": "median", **captured["pruner"]}
    assert user_attrs["numerical_environment"] == {**runtime_environment, "device_model": "cpu"}
    # Every trial of the invocation states the concrete device the invocation resolved and the study's signature.
    assert (captured["trial_device"], captured["trial_signature"]) == ("cpu", user_attrs["semantic_signature"])
    # The configured base is the new study's first trial.
    assert enqueued == [
        {"hidden_channels": loaded.base_config["model"]["params"]["hidden_channels"], "learning_rate": loaded.base_config["optimizer"]["lr"]}
    ]
    assert captured["create_study"]["sampler"] == "built sampler"
    assert captured["create_study"]["pruner"] is not None  # the median pruner stands behind the study's own start-up count


@pytest.mark.parametrize(
    "change",
    [
        lambda study, _patch: study.update({"seed": study["seed"] + 1}),
        lambda study, _patch: study.update({"n_warmup_steps": study["n_warmup_steps"] + 1}),
        lambda _study, patch: patch.setattr(optuna_runtime.metadata, "version", lambda _name: "0.0.1"),
    ],
    ids=["sampler", "pruner", "optuna-version"],
)
def test_the_signature_binds_sampler_pruner_and_the_optuna_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Callable[[dict[str, Any], pytest.MonkeyPatch], None]
) -> None:
    """Another effective sampler or pruner setting, or another Optuna release, is another study that cannot reopen this one."""
    loaded = optuna_trials.with_configured_identities(optuna_runtime.load_optuna_study_config(_write_study(tmp_path)))
    baseline = optuna_runtime.build_study_signature(loaded)["digest"]
    changed = copy.deepcopy(loaded.study)
    change(changed, monkeypatch)

    assert optuna_runtime.build_study_signature(replace(loaded, study=changed))["digest"] != baseline


def test_a_base_value_outside_its_own_search_space_is_refused(tmp_path: Path) -> None:
    """The embedded base is the study's first trial, so the loader refuses a base its own space cannot sample."""
    configured = configs.optuna_config()
    configured["experiment"]["model"]["params"]["hidden_channels"] = 16

    with pytest.raises(ValueError, match="must contain its resolved base value 16"):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, configured))


def _configured_experiment(study_path: Path) -> Path:
    """Return the maintained experiment of a study's architecture."""
    architecture = study_path.stem.removesuffix("_search").removesuffix("_a0")
    (experiment_path,) = (study_path.parents[1] / "experiments/architecture_comparison").glob(f"{architecture}_m*.yaml")
    return experiment_path


@pytest.mark.parametrize("study_path", _STUDY_PATHS, ids=lambda path: path.stem)
def test_every_maintained_study_embeds_its_configured_experiment_as_its_base(study_path: Path) -> None:
    """The base trial is the configured experiment of the study's architecture at the trial budget, in every scientific value."""
    loader = experiments.config.loader
    study = optuna_runtime.load_optuna_study_config(study_path, train_dataset="synthetic_dataset")
    experiment_path = _configured_experiment(study_path)
    authored = loader.apply_training_overrides(
        loader.apply_authored_base(loader.load_yaml(experiment_path), origin=experiment_path), train_dataset="synthetic_dataset"
    )
    trial, _ = optuna_runtime._trial_experiment(authored, study.study["budget_fraction"])
    configured = loader.resolve_config(trial, source=naming.config_source_from_path(experiment_path))

    identity = optuna_runtime.learning.training.checkpoint.effective_config_identity_payload
    assert identity(study.base_config) == identity(configured)


def test_a_study_that_is_no_physics_twin_names_no_twin_not_even_null(tmp_path: Path) -> None:
    """Any twin_of key, an explicit null included, is refused on a study that also searches non-physics values."""
    configured = configs.optuna_config()
    configured["study"]["twin_of"] = None

    with pytest.raises(ValueError, match="no other study names one"):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, configured))


def _physics_twin_study(tmp_path: Path, *, twin_k: int, names_twin: bool = True) -> Path:
    """Write a supervised experiment and a study that searches only one physics weight on it, with its own k."""
    supervised = configs.write_config(tmp_path, configs.direct_config())
    payload = configs.optuna_config(physics_enabled=True)
    payload["experiment"]["training"]["units_per_update"] = twin_k
    payload["search_space"] = {"loss.physics.momentum_weight.target": {"name": "momentum", "kind": "float", "low": 1.0e-3, "high": 1.0e-2}}
    if names_twin:
        payload["study"]["twin_of"] = supervised.relative_to(tmp_path / "external", walk_up=True).as_posix()
    return _write_study(tmp_path / "external", payload)


@pytest.mark.parametrize(
    ("twin_k", "names_twin", "match"),
    [
        (2, True, None),
        (4, True, r"differs from its supervised experiment .* outside loss\.physics in: \['training'\]"),
        (2, False, "must name its supervised experiment in study.twin_of"),
    ],
    ids=["equal-twin", "another-k", "unnamed-twin"],
)
def test_a_physics_twin_equals_its_supervised_experiment_outside_physics(tmp_path: Path, twin_k: int, names_twin: bool, match: str | None) -> None:
    """A study that searches only physics weights names its supervised experiment and differs from it only in loss.physics, k included."""
    path = _physics_twin_study(tmp_path, twin_k=twin_k, names_twin=names_twin)
    if match is None:
        assert optuna_runtime.load_optuna_study_config(path).base_config["training"]["units_per_update"] == twin_k
        return
    with pytest.raises(ValueError, match=match):
        optuna_runtime.load_optuna_study_config(path)


def test_the_drying_physics_study_searches_its_four_active_weights_two_decades_either_side_and_prunes_after_the_warm_up() -> None:
    """The PI-U-NO study loads as the twin of its supervised experiment and varies the heat, surface-water, internal-water and boundary weights."""
    study = optuna_runtime.load_optuna_study_config(
        _REPOSITORY / "configs/03_learning/transient_drying/optuna/pi-uno_a0_search.yaml", train_dataset="synthetic_dataset"
    )
    weights = {term: weight for term, weight in study.base_config["loss"]["physics"].items() if term.endswith("_weight")}
    active = {term: weight["target"] for term, weight in weights.items() if weight["target"] != 0}
    searched = {parameter.path: parameter for parameter in study.search_space}

    assert set(active) == {"heat_weight", "surface_water_weight", "internal_water_weight", "boundary_weight"}
    assert set(searched) == {f"loss.physics.{term}.target" for term in active}
    for term, target in active.items():
        parameter = searched[f"loss.physics.{term}.target"]
        assert parameter.log
        assert (parameter.low, parameter.high) == pytest.approx((target / 100, target * 100))
    warmup_points = 20 * max(weight["warmup"]["budget_share"] for weight in weights.values())
    assert study.study["n_warmup_steps"] > warmup_points


def test_a_study_states_the_pruners_start_point_as_one_of_the_validation_points(tmp_path: Path) -> None:
    """The start point has no default and lies below the 20 validation points."""
    configured = configs.optuna_config()
    configured["study"]["n_warmup_steps"] = 20
    with pytest.raises(ValueError, match=r"n_warmup_steps counts validation points and must be below 20"):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, configured))
    del configured["study"]["n_warmup_steps"]
    with pytest.raises(ValueError, match="study must state exactly"):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, configured))


def test_median_pruning_starts_after_five_trainings_and_never_counts_a_reused_duplicate(tmp_path: Path) -> None:
    """Four trained trials and two duplicates (complete with a reused value) do not start pruning; a fifth trained trial does."""
    configured = configs.optuna_config()
    configured["study"]["n_warmup_steps"] = 4
    loaded = optuna_runtime.load_optuna_study_config(_write_study(tmp_path, configured))
    study = optuna.create_study(direction="minimize", pruner=optuna_runtime._build_pruner(loaded.study))
    complete = optuna.trial.TrialState.COMPLETE

    def worse_trial_is_pruned() -> bool:
        trial = study.ask()
        trial.report(2.0, step=4)
        pruned = trial.should_prune()
        study.tell(trial, state=optuna.trial.TrialState.FAIL)
        return pruned

    for _ in range(4):
        study.add_trial(optuna.trial.create_trial(state=complete, value=1.0, intermediate_values={4: 1.0}))
    for _ in range(2):
        study.add_trial(optuna.trial.create_trial(state=complete, value=1.0, user_attrs={"duplicate_of": "trials/0000"}))
    assert not worse_trial_is_pruned()

    study.add_trial(optuna.trial.create_trial(state=complete, value=1.0, intermediate_values={4: 1.0}))
    assert worse_trial_is_pruned()


def test_transient_study_tunes_its_plans_a0_alone_at_the_study_fraction(tmp_path: Path) -> None:
    """The trial is the plan's A0 alone over half of A0's budget; a plan without its B part, or a single-stage experiment, could not be exported."""
    payload = configs.optuna_transient_a0_config(model_kind="rno")
    payload["study"]["budget_fraction"] = 0.5
    plan = payload["experiment"]["training"]

    loaded = optuna_runtime.load_optuna_study_config(configs.write_yaml(tmp_path / "a0-study.yaml", payload))

    training = loaded.base_config["training"]
    assert (loaded.study["full_budget_epochs"], training["budget_epochs"]) == (plan["a0"]["budget_epochs"], plan["a0"]["budget_epochs"] // 2)
    assert (training["stage"], training["comparison_arm"], training["stage_schedule"]["mode"]) == ("a", "a0", "stage_a_only")
    assert training["units_per_update"] == plan["units_per_update"]
    assert loaded.base_config["temporal"]["sampling"]["mode"] == plan["a0"]["sampling"]["mode"]
    assert "curriculum" not in training  # teacher-forced A0 draws no rollout horizon
    del plan["b"]["memory_batch"]
    with pytest.raises(ValueError, match=r"training\.b keys must be exactly"):
        optuna_runtime.load_optuna_study_config(configs.write_yaml(tmp_path / "incomplete-plan-study.yaml", payload))
    payload["experiment"] = configs.transient_stage_a_only_config()
    with pytest.raises(ValueError, match="tunes the A0 of a matched plan"):
        optuna_runtime.load_optuna_study_config(configs.write_yaml(tmp_path / "single-stage-study.yaml", payload))


@pytest.mark.parametrize("task", ["steady_flow", "transient_drying"])
def test_study_identity_binds_manifest_evidence_through_the_one_reader(task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind the same manifest identity fields and payload digests for both tasks, read under the configured storage root."""
    steady = task == "steady_flow"
    config = (optuna_runtime.load_optuna_study_config(_write_study(tmp_path)) if steady else _load_a0_study(tmp_path)).base_config
    captured: list[tuple[str, Path]] = []

    def load_manifest(task: str, dataset_id: str, *, storage_root: Path) -> dict[str, Any]:
        captured.append((task, storage_root))
        return admitted_manifest(task, dataset_id)

    monkeypatch.setattr(datasets.packages.manifest, "load_package_manifest", load_manifest)

    identities = optuna_runtime._configured_dataset_identities(config)

    additional = config["data"]["material_ood_datasets"]
    root = common.paths.storage_root_for_datasets_root(config["paths"]["dataset_root"])
    assert captured == [(task, root)] * (1 + len(additional))
    assert [item["dataset_id"] for item in identities["material_ood"]] == additional
    assert identities["train"]["payload_sha256"] == "a" * 64
    assert identities["train"]["derived_payload_sha256"] == ("c" * 64 if task == "transient_drying" else None)
    assert identities["train"]["source_case_identity_digest"] == common.serialization.canonical_json_sha256(
        [{"case_id": "case_a"}, {"case_id": "case_b"}]
    )


def test_dry_run_and_real_study_share_one_signature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sign the dry-run description and the real invocation identically, Dataset evidence included."""
    loaded = _load_a0_study(tmp_path)
    monkeypatch.setattr(datasets.packages.manifest, "load_package_manifest", admitted_manifest)
    signatures: list[dict[str, Any]] = []
    build = optuna_runtime.build_study_signature

    def recording_build(config: optuna_runtime.OptunaStudyConfig) -> dict[str, Any]:
        signatures.append(build(config))
        return signatures[-1]

    def stop_after_signature() -> None:
        message = "stop before study storage"
        raise RuntimeError(message)

    monkeypatch.setattr(optuna_runtime, "build_study_signature", recording_build)
    monkeypatch.setattr(optuna_runtime.learning.training.checkpoint, "numerical_environment_identity", stop_after_signature)
    with pytest.raises(RuntimeError, match="stop before study storage"):
        optuna_runtime.run_optuna_study(loaded, n_trials=1, output_root=tmp_path / "outputs")

    described = optuna_runtime.describe_optuna_study_config(loaded)["semantic_signature"]

    assert signatures[0] == described
    assert described["payload"]["dataset_roles"]["roles"]["train"]["dataset_digest"] == "d" * 64


def test_study_run_binds_its_physical_dataset_before_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail an invocation before creating study state when its Dataset package is absent."""
    loaded = optuna_runtime.load_optuna_study_config(_write_study(tmp_path))
    output_root = tmp_path / "outputs"

    def missing_package(*_args: Any, **_kwargs: Any) -> Any:
        message = "synthetic Dataset package is absent"
        raise FileNotFoundError(message)

    monkeypatch.setattr(datasets.packages.manifest, "load_package_manifest", missing_package)

    with pytest.raises(FileNotFoundError, match="synthetic Dataset package is absent"):
        optuna_runtime.run_optuna_study(loaded, n_trials=1, output_root=output_root)

    assert not output_root.exists()


def test_transient_study_signature_binds_physical_package_identity(tmp_path: Path) -> None:
    """Change study identity when validated physical Dataset evidence changes."""
    loaded = _load_a0_study(tmp_path)
    first = replace(loaded, dataset_identities={"train": {"dataset_digest": "a" * 64}, "material_ood": []})
    second = replace(loaded, dataset_identities={"train": {"dataset_digest": "b" * 64}, "material_ood": []})

    first_signature = optuna_runtime.build_study_signature(first)
    second_signature = optuna_runtime.build_study_signature(second)

    assert first_signature["digest"] != second_signature["digest"]
    assert first_signature["payload"]["dataset_roles"]["binding"] == "validated_physical_packages"


def _best_values(study: optuna_runtime.OptunaStudyConfig) -> dict[str, Any]:
    """Return one value per sampled parameter that differs from the study's authored choice where the space allows."""
    return {parameter.name: parameter.values[-1] if parameter.kind == "categorical" else parameter.high for parameter in study.search_space}


def _study_paths(study_dir: Path) -> optuna_runtime._OptunaStudyPaths:
    """Return the paths of a study directory below a test-owned root."""
    study_dir.mkdir(parents=True, exist_ok=True)
    return optuna_runtime._OptunaStudyPaths(study_dir, study_dir / "trials", "sqlite:///s.db", study_dir / "s.db")


def _copied_as_its_header_says(text: str, root: Path) -> Path:
    """Write an exported best config below ``root`` at the path its header names, on the task's maintained base."""
    target = re.search(r"copy to (configs/\S+\.yaml) to train it", text.splitlines()[0])
    assert target is not None
    relative = Path(target.group(1).replace("<group>", "shortlist"))
    (root / relative).parent.mkdir(parents=True)
    base = relative.parents[2] / "base.yaml"
    shutil.copy(_REPOSITORY / base, root / base)
    (root / relative).write_text(text, encoding="utf-8")
    return root / relative


def _exported(study: optuna_runtime.OptunaStudyConfig, best: dict[str, Any], study_dir: Path) -> str:
    """Return the text of the experiment a study exports for its best trial."""
    paths = _study_paths(study_dir)
    summary = {"study_name": "s", "best_trial_number": 7, "best_objective": 0.25, "best_parameters": best}
    optuna_runtime._publish_study_lifecycle_summary(paths, summary, study)
    return (paths.study_dir / "best_config.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize("study_path", _STUDY_PATHS, ids=lambda path: path.stem)
def test_the_best_config_of_every_maintained_study_trains_as_documented(study_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """
    A study at K = 20 exports a complete config; copied as its header says, the train command admits it at K/2, drying with A0 alone.

    It is the architecture's maintained experiment, its B and A1 included, with the best trial's values and the study's K.
    """
    loader = experiments.config.loader
    study = optuna_runtime.load_optuna_study_config(study_path, epochs=20, train_dataset="synthetic_dataset")
    best = _best_values(study)

    text = _exported(study, best, tmp_path / "study__ep-5")

    assert text.startswith("# Best trial 7 of study study__ep-5, objective 0.25;")
    config_path = _copied_as_its_header_says(text, tmp_path)
    stages = ["--train-stages", "a0"] if study.base_config["task"] == "transient_drying" else []
    status = cli_config_preflight.main(["train", str(config_path), "--train-dataset", "synthetic_dataset", "--epochs", "10", *stages])
    printed = capsys.readouterr()
    assert (status, printed.err) == (0, "")
    assert printed.out.split("\t")[3].startswith(f"{config_path.stem}__seed-{study.base_config['run']['seed']}__ep-10__")

    expected = loader.apply_epoch_budget(loader.load_authored_config(_configured_experiment(study_path)), 20)
    overrides = {parameter.path: best[parameter.name] for parameter in study.search_space}
    for path, value in search_space.resolve_search_overrides(study.base_config, overrides).items():
        # The trials' single A0 stage holds a memory window in ``temporal``, the plan under its A0.
        search_space.set_config_path(expected, path.replace("temporal.", "training.a0."), value)
    assert loader.load_authored_config(config_path) == expected


_UNITS_PER_UPDATE = {"name": "units_per_update", "kind": "categorical", "values": [2, 4]}


def test_best_config_of_an_external_steady_study_states_its_budget_a_rounded_rate_and_whole_weight_groups(tmp_path: Path) -> None:
    """
    An external study exports against the task's base.yaml, and the copy loads under the name its header states.

    The rate alone is rounded to two digits, the --epochs budget is stated, and a name token that shows several leaves is
    exported with all of them.
    """
    payload = configs.optuna_config(physics_enabled=True)
    for term in ("momentum_weight", "continuity_weight", "boundary_weight"):
        del payload["experiment"]["loss"]["physics"][term]  # omitted defaults: the study states none of them
    payload["search_space"]["loss.physics.momentum_weight.target"] = {"name": "momentum", "kind": "float", "low": 0.5, "high": 2.0}
    study = optuna_runtime.load_optuna_study_config(_write_study(tmp_path / "external", payload), epochs=6)

    text = _exported(study, {"hidden_channels": 12, "learning_rate": 3.883614530748613e-4, "momentum": 1.2345678}, tmp_path / "study")

    exported = yaml.safe_load(text)
    assert exported["training"]["budget_epochs"] == study.study["full_budget_epochs"] == 6
    assert exported["optimizer"]["lr"] == 3.9e-4
    assert "__lr-3p9em4" in text.splitlines()[0]
    physics = exported["loss"]["physics"]
    resolved = study.base_config["loss"]["physics"]
    assert physics["momentum_weight"]["target"] == 1.2345678
    for term in ("continuity_weight", "boundary_weight"):
        assert physics[term]["target"] == resolved[term]["target"]
    assert {term: physics[term]["warmup"]["budget_share"] for term in resolved if term.endswith("_weight")} == {
        term: resolved[term]["warmup"]["budget_share"] for term in resolved if term.endswith("_weight")
    }
    config_path = _copied_as_its_header_says(text, tmp_path)
    assert preflight.inspect_config(config_path, train_dataset="synthetic_train").family == "experiment"


def _trial_config(study: optuna_runtime.OptunaStudyConfig, values: dict[str, Any]) -> dict[str, Any]:
    """Return the resolved config of one trial that samples ``values``."""
    bound = optuna_trials.with_configured_identities(study)
    return optuna_runtime._prepare_trial_config(bound, cast("Any", optuna.trial.FixedTrial(values)), sampler_seed=0, search_signature="signature")[0]


def _coarsening_study(depths: list[int], coarsenings: list[int]) -> dict[str, Any]:
    """Return a steady U-NO study over depth, coarsening, norm and channel MLP width whose base states the default 5-layer schedule."""
    payload = configs.optuna_config(model_kind="uno")
    payload["experiment"]["model"]["params"]["uno_scalings"] = [[1, 1], [0.5, 0.5], [1, 1], [1, 1], [2, 2]]
    payload["search_space"] |= {
        "model.params.n_layers": {"name": "n_layers", "kind": "categorical", "values": depths},
        "model.params.coarsening": {"name": "coarsening", "kind": "categorical", "values": coarsenings},
        "model.params.norm": {"name": "norm", "kind": "categorical", "values": [None, "group_norm"]},
        "model.params.channel_mlp_expansion": {"name": "expansion", "kind": "categorical", "values": [0.5, 1.0]},
    }
    return payload


def test_a_searched_coarsening_reaches_the_trial_and_the_export_as_the_explicit_schedule_of_the_sampled_depth(tmp_path: Path) -> None:
    """The base trial is the coarsening its stated schedule has; a trial and the exported best config hold uno_scalings alone."""
    study = optuna_runtime.load_optuna_study_config(_write_study(tmp_path / "external", _coarsening_study([5, 7], [2, 4])))
    base = optuna_runtime._base_trial_parameters(study)
    values = {"hidden_channels": 8, "learning_rate": 1.0e-3, "n_layers": 7, "coarsening": 4, "norm": "group_norm", "expansion": 1.0}
    expected = [[1, 1], [0.5, 0.5], [0.5, 0.5], [1, 1], [1, 1], [2, 2], [2, 2]]

    assert (base["n_layers"], base["coarsening"], base["norm"], base["expansion"]) == (5, 2, None, 0.5)
    trial = _trial_config(study, values)
    exported = yaml.safe_load(_exported(study, values, tmp_path / "study"))["model"]["params"]
    for params in (trial["model"]["params"], exported):
        assert (params["uno_scalings"], params["norm"], params["channel_mlp_expansion"]) == (expected, "group_norm", 1.0)
        assert "coarsening" not in params
    assert "_s1-05-05-1-1-2-2_" in trial["run"]["layout"]["trial"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda payload: payload["search_space"]["model.params.coarsening"].update(values=[2, 8]), "coarsening 8 .* 5 layers"),
        (lambda payload: payload["experiment"]["model"]["params"].update(uno_scalings=[[0.5, 0.5], [1, 1], [1, 1], [1, 1], [2, 2]]), "coarsening"),
        (lambda payload: payload["experiment"]["model"]["params"].pop("uno_scalings"), "uno_scalings"),
        (lambda payload: payload["experiment"]["model"]["params"].update(coarsening=2), r"unknown key.*coarsening"),
        (lambda payload: payload["search_space"]["model.params.norm"].update(values=[None, "batch_norm"]), "norm"),
    ],
    ids=["unbuildable-depth", "base-schedule-of-no-coarsening", "unstated-base-schedule", "coarsening-outside-the-search", "other-norm"],
)
def test_a_coarsening_study_that_cannot_build_every_pair_or_name_its_base_is_refused(
    tmp_path: Path, change: Callable[[dict[str, Any]], object], match: str
) -> None:
    """Every searched depth must reach every searched coarsening, and the base must state a schedule a coarsening gives."""
    payload = _coarsening_study([5, 7], [2, 4])
    change(payload)

    with pytest.raises((KeyError, ValueError), match=match):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, payload))


def test_every_searched_expansion_must_leave_the_smallest_searched_width_a_channel(tmp_path: Path) -> None:
    """Width 4 keeps two channels at the base's 0.5 and width 8 one at 0.1, but their pair rounds to none, which 0.2 does not."""
    payload = configs.optuna_config()
    payload["search_space"]["model.params.hidden_channels"]["values"] = [8, 4]
    expansion = {"name": "expansion", "kind": "categorical", "values": [0.5, 0.2]}
    payload["search_space"]["model.params.channel_mlp_expansion"] = expansion
    optuna_runtime.load_optuna_study_config(_write_study(tmp_path, payload))
    expansion["values"] = [0.5, 0.1]

    with pytest.raises(ValueError, match=r"candidate 0\.1 for 'model\.params\.channel_mlp_expansion' violates") as refused:
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path, payload))
    assert "got 0.1 at hidden_channels 4" in str(refused.value.__cause__)


@pytest.mark.parametrize(
    ("searched", "fits"),
    [
        ({"model.params.modes_y": {"name": "modes_y", "kind": "categorical", "values": [16, 20]}}, True),
        ({"model.params.modes_y": {"name": "modes_y", "kind": "categorical", "values": [16, 24]}}, False),
        ({"model.params.mode_ratio": {"name": "mode_ratio", "kind": "float", "low": 0.5, "high": 0.7}}, False),
    ],
    ids=["fitting-modes", "modes-beyond-an-eighth", "ratio-beyond-an-eighth"],
)
def test_a_study_checks_its_largest_modes_with_every_schedule_and_ratio_on_the_bound_grid_before_its_storage_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, searched: dict[str, Any], fits: bool
) -> None:
    """
    At an eighth of the padded 64 rows 10 are left: 20 modes ask for 10 there, 24 for 12 and a ratio of 0.7 for 11.

    Every value alone fits the base, a quarter at 16 modes and ratio 0.5. The 127 x 127 grid of the bound Dataset at stride 2
    decides, in the dry run and before an invocation creates anything.
    """

    def manifest(task: str, dataset_id: str, **_roots: Path) -> dict[str, Any]:
        return admitted_manifest(task, dataset_id) | {"grid": {"shape": [127, 127], "axes_sha256": "e" * 64}}

    monkeypatch.setattr(datasets.packages.manifest, "load_package_manifest", manifest)
    payload = _coarsening_study([7], [4, 8])
    payload["experiment"]["data"]["spatial_stride"] = 2
    schedule = [[1, 1], [0.5, 0.5], [0.5, 0.5], [1, 1], [1, 1], [2, 2], [2, 2]]
    payload["experiment"]["model"]["params"] |= {"n_layers": 7, "uno_scalings": schedule, "modes_x": 16, "modes_y": 16}
    payload["search_space"] |= searched
    study = optuna_runtime.load_optuna_study_config(_write_study(tmp_path, payload))

    if fits:
        optuna_runtime.describe_optuna_study_config(study)
        return
    with pytest.raises(ValueError, match=r"does not fit the training grid \(64, 64\).*block 2 modes_y"):
        optuna_runtime.describe_optuna_study_config(study)
    with pytest.raises(ValueError, match="does not fit the training grid"):
        optuna_runtime.run_optuna_study(study, n_trials=1, output_root=tmp_path / "outputs")
    assert not (tmp_path / "outputs").exists()


def _window_study(tmp_path: Path, *, steps: list[float] | None = None, values: list[int] | None = None) -> Path:
    """Write an A0 study over the recurrent training window whose base window is 16 h."""
    payload = configs.optuna_transient_a0_config(model_kind="rno")
    experiment = payload["experiment"]
    experiment["data"]["time_steps_h"] = steps or [1.0]
    for stage in ("a0", "b"):
        experiment["training"][stage]["sampling"] = {"mode": "trajectory", "rollout_length_h": 16.0}
    experiment["training"]["b"]["curriculum"] = {"lengths_h": [16.0], "milestone_fractions": [0.0]}
    window = {"name": "window_h", "kind": "categorical", "values": values or [4, 8, 16, 32, 64]}
    payload["search_space"]["temporal.sampling.rollout_length_h"] = window
    return configs.write_yaml(tmp_path / "window-study.yaml", payload)


def test_a_searched_memory_window_reaches_the_trial_and_a0s_exported_sampling(tmp_path: Path) -> None:
    """A recurrent A0 study samples the hours of its training window; the export states them where the matched plan reads them."""
    study = optuna_runtime.load_optuna_study_config(_window_study(tmp_path))
    values = {"hidden_channels": 8, "learning_rate": 1.0e-3, "window_h": 64}

    assert optuna_runtime._base_trial_parameters(study)["window_h"] == 16
    trial = _trial_config(study, values)
    assert trial["temporal"]["sampling"] == {"mode": "trajectory", "rollout_length_h": 64.0}
    assert trial["run"]["layout"]["trial"].endswith("__window_h-64")
    assert trial["run"]["layout"]["a0_id"] != _trial_config(study, {**values, "window_h": 32})["run"]["layout"]["a0_id"]
    exported = yaml.safe_load(_exported(study, values, tmp_path / "study"))
    assert exported["training"]["a0"]["sampling"] == {"mode": "trajectory", "rollout_length_h": 64.0}
    assert "temporal" not in exported


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"values": [12, 16]}, r"memory window .*\[12\]"),
        ({"steps": [8.0], "values": [4, 16]}, "candidate 4 .* violates"),
    ],
    ids=["other-hours", "no-whole-call"],
)
def test_a_memory_window_outside_the_plan_or_the_model_step_is_refused(tmp_path: Path, kwargs: dict[str, Any], match: str) -> None:
    """Only 4, 8, 16, 32 and 64 h are searched, each a whole number of calls of every model step."""
    with pytest.raises(ValueError, match=match):
        optuna_runtime.load_optuna_study_config(_window_study(tmp_path, **kwargs))


def test_a_stateless_model_has_no_memory_window_to_search(tmp_path: Path) -> None:
    """An FNO trains one-step transitions in A0, so the window is no search path of its study."""
    payload = configs.optuna_transient_a0_config(model_kind="fno")
    payload["search_space"]["temporal.sampling.rollout_length_h"] = {"name": "window_h", "kind": "categorical", "values": [16, 32]}

    with pytest.raises(ValueError, match="not approved"):
        optuna_runtime.load_optuna_study_config(configs.write_yaml(tmp_path / "fno-study.yaml", payload))


def test_best_config_of_an_a0_study_puts_a_searched_k_at_the_plan_level_and_its_budget_at_a0(tmp_path: Path) -> None:
    """A searched units-per-update exports once for all stages, the --epochs budget the trials derive from under A0."""
    payload = configs.optuna_transient_a0_config()
    payload["search_space"]["training.units_per_update"] = _UNITS_PER_UPDATE
    study = optuna_runtime.load_optuna_study_config(
        configs.write_yaml(tmp_path / "external" / "a0-study.yaml", payload), epochs=6, train_dataset="synthetic_transient_train"
    )
    best = {"hidden_channels": 12, "learning_rate": 0.002, "units_per_update": 4}

    training = yaml.safe_load(_exported(study, best, tmp_path / "study"))["training"]

    assert training["a0"]["budget_epochs"] == study.study["full_budget_epochs"] == 6
    assert training["units_per_update"] == 4
    assert "units_per_update" not in training["a0"]
    # The study's experiment is its plan, so A0's own settings stay under the A0 stage, without a curriculum.
    assert training["a0"]["sampling"] == payload["experiment"]["training"]["a0"]["sampling"]
    assert "curriculum" not in training["a0"]


def test_a_study_without_the_task_base_is_refused_when_it_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The task base the export needs is checked at the start of the study, not after its trials."""
    monkeypatch.setattr(optuna_runtime, "_task_base_path", lambda _task: tmp_path / "missing" / "base.yaml")

    with pytest.raises(ValueError, match="task base"):
        optuna_runtime.load_optuna_study_config(_write_study(tmp_path))


def test_best_config_follows_the_summary_and_a_build_error_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The summary stays the commit record: a failed build keeps both files, and a missing best trial deletes a stale config."""
    study = optuna_runtime.load_optuna_study_config(
        _REPOSITORY / "configs/03_learning/steady_flow/optuna/fno_search.yaml", train_dataset="synthetic_dataset"
    )
    paths = _study_paths(tmp_path / "study")
    best_path, summary_path = paths.study_dir / "best_config.yaml", paths.study_dir / "study_summary.json"
    best = {"study_name": "s", "best_trial_number": 1, "best_objective": 0.5, "best_parameters": _best_values(study)}
    optuna_runtime._publish_study_lifecycle_summary(paths, best, study)
    before = (best_path.read_bytes(), summary_path.read_bytes())

    def failing_build(*_args: object) -> str:
        message = "synthetic build error"
        raise RuntimeError(message)

    with monkeypatch.context() as patch:
        patch.setattr(optuna_runtime, "_best_experiment_yaml", failing_build)
        with pytest.raises(RuntimeError, match="synthetic build error"):
            optuna_runtime._publish_study_lifecycle_summary(paths, {**best, "best_trial_number": 2}, study)
    assert (best_path.read_bytes(), summary_path.read_bytes()) == before

    optuna_runtime._publish_study_lifecycle_summary(paths, {**best, "best_trial_number": None, "best_objective": None, "best_parameters": {}}, study)
    assert not best_path.exists()
    assert summary_path.is_file()


def test_transient_optuna_rejects_noncentral_declared_objective(tmp_path: Path) -> None:
    """Keep Optuna selection bound to the TaskSpec drying group-macro metric."""
    loaded = _load_a0_study(tmp_path)
    config = copy.deepcopy(loaded.base_config)
    alternate = next(metric for metric in config["evaluation"]["metrics"] if metric["id"] == "normalized_rmse_T")
    config["evaluation"]["objective"] = copy.deepcopy(alternate)
    config = experiments.config.loader.finalize_run_layout(config)

    with pytest.raises(ValueError, match="TaskSpec-owned normalized drying group-macro"):
        optuna_runtime._validate_transient_study_policy(config, loaded.search_space)
