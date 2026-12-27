"""Protect Optuna persistence, resume, pruning, and terminal-state behavior.

Responsibilities:
  - Check study persistence, resume, pruning at eligible points, signatures, and transient trial placement
  - Check that a reopened study optimizes with a sampler reseeded from its stored trial count, reproducibly, instead of
    repeating its first stream, and that a second invocation of a running study is refused before it opens the study
  - Check that a reopened study fails the trials a hard abort left running, refuses another device model or pruner start
    point or a missing signature, and runs only what is left of its allocation, its configured base first
  - Check that one trial driver publishes the same terminal record, Optuna attribute and trial line for both tasks, and
    advises an interrupted trial the reopen of its study, never a restart of the trial
  - Check that a diverged trial is pruned with a violated constraint, for which the study's sampler ranks it behind worse
    feasible trials, and an ineligible one without a value
  - Check that the study report counts every trial status, takes its best from completed trainings (a duplicate's stored
    value included), evaluates parameter importance on trained trials only and sums its invocations' seconds
  - Check that a failed run preparation and its Optuna trial keep one agreeing end state
  - Check that a finished trial frees its checkpoint files while its summary keeps the best digest
  - Check that a trial repeating an existing experiment is reused or pruned without training, a completed owner's value
    only once the completed-run admission accepts that owner
  - Check that a study records its Slurm source binding independently of its trials and is continued only in that tree
  - Check that a study records its root as the owner of the job's log links

Design principles:
  - Scientific signatures and trial failures retain exact lifecycle meaning
  - Trial tests replace only data, model and training boundaries; the trial driver and run lifecycle stay real

This module does NOT:
  - Select production search spaces or contact a live study service
  - Validate completed trials against real artifacts; the integration lifecycles own that
"""

from __future__ import annotations

import copy
import functools
import hashlib
import importlib
import json
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import optuna
import pytest
import torch
from support import configs, optuna_trials
from support.synthetic_task import admitted_manifest
from torch.utils.data import DataLoader, TensorDataset

from src import common, datasets, domain, experiments, learning

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

optuna_runtime = experiments.tuning.optuna
_TASK = domain.tasks.registry.get_task("steady_flow")
_OBJECTIVE_ID = next(metric.id for metric in _TASK.default_metrics if metric.kind == "group_macro_rmse")
_TASKS = ("steady_flow", "transient_drying")
# What an invocation hands each of its trials: the derived sampler seed and the study's signature digest.
_INVOCATION: dict[str, Any] = {"sampler_seed": 1234, "search_signature": "signature"}


class _Trial:
    """Implement the small trial surface needed by reporter and failure tests."""

    def __init__(self, *, number: int = 0, prune: bool = False) -> None:
        self.number = number
        self.prune = prune
        self.attrs: dict[str, Any] = {}
        self.reports: list[tuple[float, int]] = []
        self.constraints: dict[str, float] = {}

    def suggest_categorical(
        self,
        name: str,
        choices: Sequence[Any],
    ) -> Any:
        del name
        return choices[0]

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        log: bool = False,
    ) -> float:
        del name, high, log
        return low

    def report(self, value: float, step: int) -> None:
        self.reports.append((value, step))

    def set_user_attr(self, key: str, value: Any) -> None:
        self.attrs[key] = value

    def set_constraint(self, key: str, value: float) -> None:
        self.constraints[key] = value

    def should_prune(self) -> bool:
        return self.prune


_STUDY_ID = "steady_flow/synthetic_train/synthetic_lifecycle__ep-10"  # the lifecycle study trains 10 epochs


def _load(tmp_path: Path) -> optuna_runtime.OptunaStudyConfig:
    """Load one artificial study with external tracking disabled."""
    path = configs.write_yaml(
        tmp_path / "synthetic-lifecycle.yaml",
        _optuna_payload_with_dataset(),
    )
    loaded = optuna_runtime.load_optuna_study_config(path)
    base = copy.deepcopy(loaded.base_config)
    base["tracking"]["wandb"]["mode"] = "disabled"
    return replace(loaded, base_config=base)


def _optuna_payload_with_dataset() -> dict[str, Any]:
    """Set one exact synthetic Dataset ID in test-owned input."""
    payload = configs.optuna_config()
    payload["experiment"]["data"]["train_dataset"] = "synthetic_train"
    return payload


@pytest.fixture
def _steady_datasets_admitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a steady study bind its artificial Dataset IDs as admitted packages."""
    monkeypatch.setattr(datasets.packages.manifest, "load_package_manifest", admitted_manifest)


def test_signature_excludes_runtime_location_but_covers_science(
    tmp_path: Path,
) -> None:
    """Separate study continuation identity from invocation-only settings."""
    loaded = optuna_trials.with_configured_identities(_load(tmp_path))
    signature = optuna_runtime.build_study_signature(loaded)
    baseline = signature["digest"]

    operational_base = copy.deepcopy(loaded.base_config)
    operational_base["run"]["device"] = "cuda"
    operational_base["paths"]["output_root"] = str(tmp_path / "elsewhere")
    operational_study = copy.deepcopy(loaded.study)
    operational_study.update({"name": "renamed_display", "n_trials": 99})
    operational = replace(
        loaded,
        base_config=operational_base,
        study=operational_study,
    )
    assert optuna_runtime.build_study_signature(operational)["digest"] == baseline

    scientific_base = copy.deepcopy(loaded.base_config)
    scientific_base["optimizer"]["lr"] = 2.0e-3
    scientific_base = experiments.config.loader.finalize_run_layout(scientific_base)
    scientific = replace(loaded, base_config=scientific_base)
    assert optuna_runtime.build_study_signature(scientific)["digest"] != baseline

    changed_space = list(loaded.search_space)
    changed_space[0] = replace(
        changed_space[0],
        values=(*changed_space[0].values, 16),
    )
    changed = replace(loaded, search_space=tuple(changed_space))
    assert optuna_runtime.build_study_signature(changed)["digest"] != baseline


def _point(point: int, value: float | None, *, epoch: int = 1) -> dict[str, float]:
    """Return the validation metrics of one point: eligible with its objective, or not eligible without one."""
    metrics = {"validation/point": float(point), "validation/eligible": float(value is not None), "epoch": float(epoch)}
    return metrics if value is None else {**metrics, f"id/{_OBJECTIVE_ID}": value}


def test_reporter_reports_at_the_validation_point_index_and_prunes_immediately() -> None:
    """Report the objective keyed by the point index, refuse an eligible point without a finite one, and stop on the pruning point."""
    trial = _Trial(prune=True)
    reporter = optuna_runtime.OptunaPointReporter(trial=trial, objective_id=_OBJECTIVE_ID, direction="minimize")
    with pytest.raises(RuntimeError, match="must carry a finite"):
        reporter(_point(1, float("nan")))
    # Points 1 and 2 were skipped (one group crossed them) and point 3 was not eligible: no report and no pruning decision.
    reporter(_point(3, None))
    with pytest.raises(optuna.TrialPruned, match="validation point 4"):
        reporter(_point(4, 0.5, epoch=2))
    # The pruner sees the point index, never the epoch.
    assert trial.reports == [(0.5, 4)]
    assert (reporter.best_value, reporter.best_point) == (0.5, 4)


@pytest.mark.usefixtures("_steady_datasets_admitted")
def test_existing_unbound_study_fails_before_trial_allocation(
    tmp_path: Path,
) -> None:
    """Refuse a study whose creation did not publish its signature, naming the folder to delete."""
    loaded = optuna_runtime.with_runtime_overrides(
        _load(tmp_path),
        device="cpu",
        output_root=tmp_path,
    )
    study_name = loaded.study["name"]
    study_dir = optuna_runtime._study_dir(loaded)
    study_dir.mkdir(parents=True)
    storage = f"sqlite:///{study_dir / (study_name + '.db')}"
    optuna.create_study(
        study_name=f"steady_flow/synthetic_train/{study_dir.name}",
        direction="minimize",
        storage=storage,
    ).ask()

    with pytest.raises(
        ValueError,
        match="has no semantic signature: its creation did not finish",
    ):
        optuna_runtime.run_optuna_study(loaded, n_trials=1)
    assert not list(study_dir.glob("trial_*"))


def test_epoch_budget_names_the_study_directory_and_database_identity(tmp_path: Path) -> None:
    """Another trial epoch budget is another study unit; the same budget reopens it and a revision label stays last."""
    path = configs.write_yaml(tmp_path / "synthetic-lifecycle.yaml", _optuna_payload_with_dataset())
    short = optuna_runtime.load_optuna_study_config(path, epochs=2)
    again = optuna_runtime.load_optuna_study_config(path, epochs=2)
    longer = optuna_runtime.load_optuna_study_config(path, epochs=5)
    revised = optuna_runtime.load_optuna_study_config(path, epochs=5, revision="fix")
    name = short.study["name"]

    assert optuna_runtime._study_dir(short).name == f"{name}__ep-2"
    assert optuna_runtime._study_dir(again) == optuna_runtime._study_dir(short)
    assert optuna_runtime._study_dir(longer).name == f"{name}__ep-5"
    assert optuna_runtime._study_dir(revised).name == f"{name}__ep-5__rev-fix"
    assert len({optuna_runtime._database_study_id(config) for config in (short, longer, revised)}) == 3
    assert optuna_runtime._database_study_id(short).endswith(f"/{name}__ep-2")


def _slurm_job_in(monkeypatch: pytest.MonkeyPatch, tree: str, *, transition: str = "none") -> None:
    """Run the test as the Slurm ML job that starts in the source tree whose commit is ``tree`` repeated."""
    provenance = {
        "job_id": "12345",
        "partition": "standard",
        "cpus_per_task": 2,
        "requested_memory": "4G",
        "requested_wall_time": "00:10:00",
        "allocated_mem_per_node": "4096",
        "mode": "cpu",
        "gres": "none",
        "source_commit": tree * 40,
        "source_worktree_sha256": "1" * 64,
        "source_transition": transition,
        "config_sha256": "c" * 64,
        "sif_path": "/workspace/runtime/containers/grainlegumes-pino-drying.sif",
        "sif_sha256": "d" * 64,
    }
    monkeypatch.setenv("ML_SLURM_PROVENANCE", json.dumps(provenance))


@pytest.mark.usefixtures("_steady_datasets_admitted")
def test_study_keeps_its_source_binding_from_creation_without_any_trial_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A study records its job's tree at creation and every reopen and is continued only in that tree unless switched explicitly.

    Its root, never a trial folder, is also named as the owner of the job's log links.
    """
    loaded = optuna_runtime.with_runtime_overrides(_load(tmp_path), device="cpu", output_root=tmp_path)
    study_dir = optuna_runtime._study_dir(loaded)
    sessions = study_dir / experiments.source_binding.STUDY_SESSIONS_FILENAME

    def crashing_factory(_config: optuna_runtime.OptunaStudyConfig, **_invocation: Any) -> Callable[[Any], float]:
        def objective(_trial: Any) -> float:
            message = "crash before the first trial session"
            raise RuntimeError(message)

        return objective

    monkeypatch.setattr(optuna_runtime, "create_objective", crashing_factory)
    _slurm_job_in(monkeypatch, "a")
    owners_file = tmp_path / "owners"
    monkeypatch.setenv("JOB_LOG_OWNERS_FILE", str(owners_file))
    with pytest.raises(RuntimeError, match="crash before the first trial session"):
        optuna_runtime.run_optuna_study(loaded, n_trials=1)

    assert owners_file.read_text(encoding="utf-8").splitlines() == [str(study_dir.resolve())]
    assert [entry["slurm"]["source_commit"] for entry in json.loads(sessions.read_text(encoding="utf-8"))["sessions"]] == ["a" * 40]
    assert experiments.source_binding.bound_source_tree_id(
        experiments.source_binding.existing_study_run_dirs(loaded.base_config), study=study_dir
    ) == ("a" * 12 + "-" + "1" * 12)
    _slurm_job_in(monkeypatch, "b")
    with pytest.raises(experiments.run.SourceBindingError, match="bound to source tree"):
        optuna_runtime.run_optuna_study(loaded, n_trials=1)
    monkeypatch.delenv("ML_SLURM_PROVENANCE")
    with pytest.raises(experiments.run.SourceBindingError, match=r"scripts/slurm_ml\.sh"):
        optuna_runtime.run_optuna_study(loaded, n_trials=1)
    assert len(json.loads(sessions.read_text(encoding="utf-8"))["sessions"]) == 1

    _slurm_job_in(monkeypatch, "b", transition="explicit")
    with pytest.raises(RuntimeError, match="crash before the first trial session"):
        optuna_runtime.run_optuna_study(loaded, n_trials=1)
    recorded = json.loads(sessions.read_text(encoding="utf-8"))["sessions"]
    assert [(entry["slurm"]["source_commit"], entry["slurm"]["source_transition"]) for entry in recorded] == [
        ("a" * 40, "none"),
        ("b" * 40, "explicit"),
    ]


def _stored_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[optuna_runtime.OptunaStudyConfig, dict[str, str | None], Path]:
    """
    Return a 10-epoch study stored in SQLite below ``tmp_path``, the numerical environment and its HPO implementation file.

    The study reads the returned environment and the HPO code of that file, so a test changes either in place.
    """
    environment: dict[str, str | None] = {
        "python": "3.12.1",
        "torch": "2.5.0",
        "neuraloperator_implementation_sha256": "a" * 64,
        "sif_sha256": "b" * 64,
        "device_model": "NVIDIA RTX 6000 Ada Generation",
    }
    monkeypatch.setattr(
        optuna_runtime.learning.training.checkpoint,
        "numerical_environment_identity",
        lambda: {key: value for key, value in environment.items() if key != "device_model"},
    )
    # The study runs on the CPU but admits the device model the environment names, as on a GPU node.
    monkeypatch.setattr(optuna_runtime, "_device_model", lambda _resolution: environment["device_model"])
    # Two trials reach a pruning decision when one completed trial starts the pruner.
    monkeypatch.setattr(optuna_runtime, "_MEDIAN_PRUNER_SETTINGS", {"n_startup_trials": 0, "n_min_trials": 1, "interval_steps": 5})
    optuna_source = tmp_path / "implementation" / "tuning.py"
    optuna_source.parent.mkdir(parents=True)
    optuna_source.write_text('def objective_policy():\n    return "minimize"\n', encoding="utf-8")
    hpo_projection = common.code_identity.CodeProjection(name="test_hpo", files=("tuning.py",))
    monkeypatch.setattr(optuna_runtime, "_hpo_implementation_sha256", lambda _task_id: hpo_projection.sha256(optuna_source.parent))
    loaded = _load(tmp_path)
    base = copy.deepcopy(loaded.base_config)
    base["training"]["budget_epochs"] = 10
    base = experiments.config.loader.finalize_run_layout(base)
    settings = copy.deepcopy(loaded.study)
    settings["name"] = "synthetic_lifecycle"
    settings["full_budget_epochs"] = 10
    settings["n_trials"] = 10
    settings["n_warmup_steps"] = 5
    loaded = optuna_runtime.with_runtime_overrides(
        replace(loaded, base_config=base, study=settings),
        device="cpu",
        output_root=tmp_path,
    )
    return loaded, environment, optuna_source


@pytest.mark.usefixtures("_steady_datasets_admitted")
def test_sqlite_study_persists_states_and_resumes_new_trials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve completed history while adding failed and pruned trial states."""
    loaded, environment, optuna_source = _stored_study(tmp_path, monkeypatch)

    def synthetic_factory(
        config: optuna_runtime.OptunaStudyConfig,
        **_invocation: Any,
    ) -> Callable[[Any], float]:
        def objective(trial: Any) -> float:
            experiments.tuning.search_space.suggest_trial_overrides(trial, config.search_space)
            if trial.number == 1:
                return float("nan")  # Optuna records a trial without a finite value as failed and goes on
            reporter = optuna_runtime.OptunaPointReporter(trial=trial, objective_id=_OBJECTIVE_ID, direction="minimize")
            values = (0.10, 0.09) if trial.number == 0 else (1.0, 0.9)
            for epoch, point, value in zip((5, 10), (10, 20), values, strict=True):
                reporter(_point(point, value, epoch=epoch))
            assert reporter.best_value is not None
            return reporter.best_value

        return objective

    monkeypatch.setattr(
        optuna_runtime,
        "create_objective",
        synthetic_factory,
    )
    first = optuna_runtime.run_optuna_study(loaded, n_trials=2)
    first_evidence = (
        first.trials[0].state,
        first.trials[0].value,
        dict(first.trials[0].intermediate_values),
    )
    resumed = optuna_runtime.run_optuna_study(loaded, n_trials=1)

    assert [trial.number for trial in resumed.trials] == [0, 1, 2]
    assert [trial.state for trial in resumed.trials] == [
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.FAIL,
        optuna.trial.TrialState.PRUNED,
    ]
    assert first_evidence == (
        resumed.trials[0].state,
        resumed.trials[0].value,
        dict(resumed.trials[0].intermediate_values),
    )
    assert resumed.trials[0].intermediate_values == {10: 0.10, 20: 0.09}
    assert resumed.trials[2].intermediate_values == {10: 1.0}

    study_dir = optuna_runtime._study_dir(loaded)
    summary = json.loads((study_dir / "study_summary.json").read_text(encoding="utf-8"))
    assert [trial["number"] for trial in summary["trials"]] == [0, 1, 2]
    assert summary["training_seed"] == loaded.base_config["run"]["seed"]
    assert summary["sampler"]["seed"] == loaded.study["seed"]
    assert (study_dir / "best_config.yaml").is_file()
    # Trials ended outside the trial driver count by their Optuna state; the study's seconds sum both ended invocations.
    assert {status: count for status, count in summary["trial_counts"].items() if count} == {"completed": 1, "failed": 1, "pruned": 1}
    invocations = [value for key, value in resumed.user_attrs.items() if key.startswith("invocation/")]
    # Each invocation records the stored trial count its sampler seed derives from beside its seconds.
    assert sorted(record["stored_trials"] for record in invocations) == [0, 2]
    assert summary["unrecorded_invocations"] == 0
    assert summary["study_seconds"] == pytest.approx(sum(record["seconds"] for record in invocations))
    assert summary["study_seconds"] > summary["elapsed_seconds"]

    def unexpected_factory(
        _config: optuna_runtime.OptunaStudyConfig,
        **_invocation: Any,
    ) -> Callable[[Any], float]:
        def objective(_trial: Any) -> float:
            message = "unexpected synthetic bug"
            raise RuntimeError(message)

        return objective

    monkeypatch.setattr(optuna_runtime, "create_objective", unexpected_factory)
    with pytest.raises(RuntimeError, match="unexpected synthetic bug"):
        optuna_runtime.run_optuna_study(loaded, n_trials=1)

    def stored() -> optuna.Study:
        return optuna.load_study(study_name=_STUDY_ID, storage=f"sqlite:///{study_dir / 'synthetic_lifecycle.db'}")

    assert [trial.number for trial in stored().trials] == [0, 1, 2, 3]
    assert stored().trials[-1].state == optuna.trial.TrialState.FAIL

    def refused(changed: optuna_runtime.OptunaStudyConfig, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            optuna_runtime.run_optuna_study(changed, n_trials=1)
        assert len(stored().trials) == 4

    drifted = copy.deepcopy(loaded.base_config)
    drifted["optimizer"]["lr"] = 2.0e-3
    refused(replace(loaded, base_config=experiments.config.loader.finalize_run_layout(drifted)), "semantic signature mismatch")
    refused(replace(loaded, study={**loaded.study, "n_warmup_steps": loaded.study["n_warmup_steps"] + 1}), "semantic signature mismatch")

    assert stored().user_attrs["numerical_environment"] == environment
    # One GPU type per study: reopening it on another GPU model is refused like another numerical environment.
    for key, changed_value in (("torch", "2.5.1"), ("sif_sha256", None), ("device_model", "Tesla V100-SXM2-32GB")):
        recorded, environment[key] = environment[key], changed_value
        refused(loaded, "numerical_environment")
        environment[key] = recorded

    optuna_source.write_text('def objective_policy():\n    return "maximize"\n', encoding="utf-8")
    refused(loaded, "semantic signature mismatch")


@pytest.mark.usefixtures("_steady_datasets_admitted")
def test_a_reopened_study_reseeds_its_sampler_from_its_stored_trials_and_the_same_invocations_reproduce_its_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reopened study samples with a sampler reseeded from its stored trials, repeating no earlier stream; equal invocations reseed equally.

    Every invocation optimizes with the SDK sampler built with, and hands its trials, the seed derived from the study seed and the stored
    trial count.
    """
    trial_seeds: list[int] = []
    # Every sampler the SDK constructor built, with its seed; kept alive, so their identities stay unique.
    built: list[tuple[int | None, optuna.samplers.BaseSampler]] = []
    optimized_with: list[optuna.samplers.BaseSampler] = []

    class RecordingSampler(optuna.samplers.TPESampler):
        """The SDK's TPE sampler, recording each instance with the seed it is constructed with."""

        def __init__(self, *, seed: int | None = None, **settings: Any) -> None:
            super().__init__(seed=seed, **settings)
            built.append((seed, self))

    def recording_factory(config: optuna_runtime.OptunaStudyConfig, *, sampler_seed: int, **_invocation: Any) -> Callable[[Any], float]:
        trial_seeds.append(sampler_seed)

        def objective(trial: Any) -> float:
            optimized_with.append(trial.study.sampler)
            # The study's best experiment config names the sampled parameters; which values TPE draws is not asserted.
            experiments.tuning.search_space.suggest_trial_overrides(trial, config.search_space)
            return 1.0

        return objective

    monkeypatch.setattr(optuna.samplers, "TPESampler", RecordingSampler)
    monkeypatch.setattr(optuna_runtime, "create_objective", recording_factory)
    for root in ("first", "second"):
        loaded, _environment, _implementation = _stored_study(tmp_path / root, monkeypatch)
        for _ in range(2):
            optuna_runtime.run_optuna_study(loaded, n_trials=1)

    seed = _load(tmp_path).study["seed"]
    derived = [common.random.derive_subseed(seed, f"optuna_sampler_after_{stored}_trials") % 2**32 for stored in (0, 1)]
    assert derived[0] != derived[1]
    assert trial_seeds == derived * 2
    # Each invocation's trial is sampled by the very instance the SDK constructor built with that invocation's seed: the
    # reopened study's reseeded sampler, not one its creation or its load built and discarded.
    seeds = {id(sampler): sampler_seed for sampler_seed, sampler in built}
    assert [seeds.get(id(sampler), "not built by the SDK constructor") for sampler in optimized_with] == derived * 2


@pytest.mark.usefixtures("_steady_datasets_admitted")
def test_a_second_invocation_of_a_running_study_is_refused_before_it_opens_the_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One invocation runs a study at a time: while another holds the study's lock, a second one stops before the study exists."""
    loaded, _environment, _implementation = _stored_study(tmp_path, monkeypatch)
    study_dir = optuna_runtime._study_dir(loaded)
    held, release = threading.Event(), threading.Event()

    def running_invocation() -> None:
        with common.locking.exclusive_file_lock(study_dir / optuna_runtime._STUDY_LOCK_FILENAME, blocking=False):
            held.set()
            release.wait(timeout=30)

    holder = threading.Thread(target=running_invocation)
    holder.start()
    try:
        assert held.wait(timeout=10)
        with pytest.raises(RuntimeError, match="'synthetic_lifecycle' is already run by another invocation") as refused:
            optuna_runtime.run_optuna_study(loaded, n_trials=1)
    finally:
        release.set()
        holder.join()
    assert type(refused.value) is RuntimeError
    assert not (study_dir / "synthetic_lifecycle.db").exists()


def _sampling_factory(config: optuna_runtime.OptunaStudyConfig, **_invocation: Any) -> Callable[[Any], float]:
    """Return an objective that samples the search space, fails trial 1 without ending the study, prunes trial 2 and completes the others."""

    def objective(trial: Any) -> float:
        experiments.tuning.search_space.suggest_trial_overrides(trial, config.search_space)
        if trial.number == 1:
            return float("nan")
        if trial.number == 2:
            raise optuna.TrialPruned
        return 1.0

    return objective


@pytest.mark.usefixtures("_steady_datasets_admitted")
def test_a_reopened_study_fails_the_trials_a_hard_abort_left_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A trial a killed invocation left RUNNING is failed before the next trial is sampled."""
    loaded, _environment, _implementation = _stored_study(tmp_path, monkeypatch)
    monkeypatch.setattr(optuna_runtime, "create_objective", _sampling_factory)
    optuna_runtime.run_optuna_study(loaded, n_trials=1)
    study_dir = optuna_runtime._study_dir(loaded)
    # A hard abort: the killed invocation's trial stays RUNNING.
    optuna.load_study(study_name=_STUDY_ID, storage=f"sqlite:///{study_dir / 'synthetic_lifecycle.db'}").ask()

    reopened = optuna_runtime.run_optuna_study(loaded, n_trials=1)

    states = optuna.trial.TrialState
    assert [trial.state for trial in reopened.trials] == [states.COMPLETE, states.FAIL, states.PRUNED]


@pytest.mark.usefixtures("_steady_datasets_admitted")
def test_study_n_trials_is_its_total_allocation_and_its_configured_base_runs_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With 3 of 5 trials done a rerun runs exactly the 2 left and then none; trial 0 is the configured base.

    The report counts the allocation's finished, pruned and failed trials.
    """
    loaded, _environment, _implementation = _stored_study(tmp_path, monkeypatch)
    loaded = replace(loaded, study={**loaded.study, "n_trials": 5})
    monkeypatch.setattr(optuna_runtime, "create_objective", _sampling_factory)

    first = optuna_runtime.run_optuna_study(loaded, n_trials=3)

    assert len(first.trials) == 3
    assert first.trials[0].params == {
        "hidden_channels": loaded.base_config["model"]["params"]["hidden_channels"],
        "learning_rate": loaded.base_config["optimizer"]["lr"],
    }
    assert len(optuna_runtime.run_optuna_study(loaded).trials) == 5
    assert len(optuna_runtime.run_optuna_study(loaded).trials) == 5
    summary = json.loads((optuna_runtime._study_dir(loaded) / "study_summary.json").read_text(encoding="utf-8"))
    assert summary["allocation"] == {"total": 5, "finished": 3, "pruned": 1, "failed": 1, "remaining": 0}


class _AnyScalingState(dict[str, Any]):
    """Answer every transient scaling key the run lifecycle copies into its completion evidence."""

    def __missing__(self, key: str) -> None:
        del key


class _SyntheticAdapter:
    """Stand in for the transient A0 training adapter whose controller a completed run records; teacher-forced A0 has no curriculum."""

    curriculum_state = None

    def controller_state(self) -> dict[str, Any]:
        return dict.fromkeys(experiments.run._TERMINAL_CONTROLLER_KEYS)


def _trial_study(task: str, tmp_path: Path) -> optuna_runtime.OptunaStudyConfig:
    """Load a compact test-owned study of either task on the CPU below a test-owned output root."""
    payload = _optuna_payload_with_dataset() if task == "steady_flow" else configs.optuna_transient_a0_config()
    loaded = optuna_runtime.load_optuna_study_config(configs.write_yaml(tmp_path / f"{task}-study.yaml", payload))
    return optuna_trials.with_configured_identities(optuna_runtime.with_runtime_overrides(loaded, device="cpu", output_root=tmp_path / "outputs"))


def _capture_run_dirs(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Return the list the real trial preparation appends each prepared trial's run directory to."""
    prepare = optuna_runtime._prepare_trial_config
    run_dirs: list[Path] = []

    def capturing(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        config, context = prepare(*args, **kwargs)
        run_dirs.append(common.paths.resolve_config_run_dir(config))
        return config, context

    monkeypatch.setattr(optuna_runtime, "_prepare_trial_config", capturing)
    return run_dirs


def _install_trial_harness(task: str, monkeypatch: pytest.MonkeyPatch, train: Callable[..., dict[str, Any]]) -> list[Path]:
    """Replace data, model and training boundaries; the trial driver and the shared run lifecycle stay real.

    Returns the run directories the trial driver prepares, in order.
    """
    channels = 3 if task == "steady_flow" else 4
    scaling = SimpleNamespace(
        state_dict=_AnyScalingState,
        physical_state=SimpleNamespace(scale=torch.ones(channels)),
        spatial_shape=(16, 16),
        digest="d" * 64,
        to=lambda _device: None,
    )
    # Both tasks form relative H1 metrics on the Train grid spacing.
    monkeypatch.setattr(experiments.run, "_grid_spacing", lambda *_args: (0.003, 0.003))
    if task != "steady_flow":
        monkeypatch.setattr(learning.models.factory, "validate_transient_model_spatial_shape", lambda *_args: None)
        monkeypatch.setattr(experiments.run.transient_adapter, "build_transient_training_adapter", lambda *_args, **_kwargs: _SyntheticAdapter())
    loaders = {
        "scaling": scaling,
        "scaling_artifact": {"synthetic": True},
        "split_indices": {},
        # A fresh unit sampler, as every run start gets; the replaced training never draws from it.
        "train": DataLoader(
            TensorDataset(torch.zeros(1)),
            batch_sampler=datasets.runtime.units.UnitSampler(unit_kind="case", cases=(0,), keys=None, units_per_update=1, memory_batch=1, seed=0),
        ),
        # The training loaders hold no held-out role: the run must not ask for one.
        "eval": None,
        "spatial_view": {},
    }

    def create_loaders(*_args: Any, split_persist_callback: Callable[[dict[str, Any]], None], **_kwargs: Any) -> dict[str, Any]:
        split_persist_callback({})
        return loaders

    monkeypatch.setattr(experiments.run, "configure_reproducibility", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(experiments.run, "seed_process", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(experiments.config.loader, "create_dataloaders_from_config", create_loaders)
    monkeypatch.setattr(learning.models.factory, "build_model", lambda *_args, **_kwargs: torch.nn.Linear(1, 1))
    monkeypatch.setattr(learning.losses.factory, "build_training_loss", lambda *_args, **_kwargs: SimpleNamespace(set_scaling=lambda _scaling: None))
    monkeypatch.setattr(learning.metrics.metrics, "build_evaluation_metrics", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(learning.training.optim, "build_optimizer", lambda *_args: SimpleNamespace())
    monkeypatch.setattr(learning.training.optim, "build_scheduler", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(learning.training.checkpoint, "build_checkpoint_identity", lambda *_args, **_kwargs: {"effective_config_digest": "synthetic"})
    monkeypatch.setattr(experiments.tracking, "build_monitor_membership", lambda *_args: None)
    monkeypatch.setattr(learning.training.loop, "train_loop", train)
    return _capture_run_dirs(monkeypatch)


def _report(kwargs: Mapping[str, Any], point: int, value: float | None, *, epoch: int = 1, ends_epoch: bool = False) -> None:
    """Record one validation point in the run's history, then hand it to the event callback, as the loop does.

    A point without a value is not eligible and carries no objective. ``ends_epoch`` also records the
    epoch, as the event of an epoch end, a budget end or a divergence does. No transient one-step view
    accompanies the objective: it is a diagnostic, never a criterion of a trial.
    """
    objective_id = experiments.config.loader.get_resolved_objective(kwargs["config"])["id"]
    training = {"train/loss_total": 1.0, "epoch": float(epoch), "global_step": float(point)}
    metrics = {
        **training,
        "validation/point": float(point),
        "validation/eligible": float(value is not None),
        "checkpoint/new_best": float(value is not None),
        **({} if value is None else {f"id/{objective_id}": value}),
    }
    kwargs["epoch_state_callback"](epoch, training if ends_epoch else None, metrics)
    kwargs["event_callback"](point, metrics)


def _publish_best(digests: list[str], kwargs: Mapping[str, Any], epoch: int) -> None:
    """Rename the best of ``epoch`` into place, as the loop does before that epoch is reported, and keep its digest."""
    best = common.paths.resolve_best_checkpoint_file(kwargs["save_dir"])
    torch.save({"best_epoch": epoch, "best_metric": 0.5 / epoch, "completed_epoch": epoch, "global_step": epoch}, best)
    digests.append(hashlib.sha256(best.read_bytes()).hexdigest())


def _never_trains(_digests: list[str], **_kwargs: Any) -> dict[str, Any]:
    pytest.fail("a trial that failed before running must not train")


_PRUNED_WORK = {"gradient_predictions": 6, "optimizer_steps": 3, "units": 6, "update_distinct_cases": 6}


def _pruned(digests: list[str], **kwargs: Any) -> dict[str, Any]:
    _publish_best(digests, kwargs, 1)
    # A trial never resumes, so the loop makes every event's work durable before it reports the point that the study prunes.
    kwargs["attempt_work"].durable = {**_PRUNED_WORK, "train_seconds": 0.5}
    _report(kwargs, 1, 0.5, ends_epoch=True)
    pytest.fail("the pruned report must stop training")


def _nonfinite(_digests: list[str], **_kwargs: Any) -> dict[str, Any]:
    # A divergence ends training normally; a non-finite diagnostic (here the physics monitor) is a numerical failure.
    message = "Physics monitor 'momentum' is non-finite: nan."
    raise FloatingPointError(message)


def _allocator_oom(digests: list[str], **kwargs: Any) -> dict[str, Any]:
    _publish_best(digests, kwargs, 1)
    _report(kwargs, 1, 0.5, ends_epoch=True)
    message = "CUDA out of memory. Tried to allocate 2.00 GiB"
    raise RuntimeError(message)


def _system_exit(_digests: list[str], **_kwargs: Any) -> dict[str, Any]:
    raise SystemExit(3)


def _failure_after_an_unreported_best(digests: list[str], **kwargs: Any) -> dict[str, Any]:
    _publish_best(digests, kwargs, 1)
    _report(kwargs, 1, 0.5)
    _publish_best(digests, kwargs, 2)
    message = "synthetic failure after an unreported best"
    raise RuntimeError(message)


def _completes(digests: list[str], **kwargs: Any) -> dict[str, Any]:
    """Publish the epoch-1 best, overrun the run's budget by one unit, report its budget-end point and return the completed result."""
    epochs = int(kwargs["config"]["training"]["budget_epochs"])
    budget = kwargs["budget"]
    _publish_best(digests, kwargs, 1)
    # The last group overruns the budget; the overrun is still point 20, reported once. Each earlier epoch end has its record.
    budget.record_group(units=budget.total + 1, supervised_transitions=budget.total + 1, train_seconds=1.0)
    for epoch in range(1, epochs):
        kwargs["epoch_state_callback"](epoch, {"train/loss_total": 1.0, "epoch": float(epoch), "global_step": float(epoch)}, None)
    _report(kwargs, budget.record_validation(), 0.5, epoch=epochs, ends_epoch=True)
    return {
        "budget": budget.state_dict(),
        "status": "completed",
        "training_outcome": {"status": "completed", "budget_progress": 1.0, "eligible_points": 1, "divergence": None},
        "objective": experiments.config.loader.get_resolved_objective(kwargs["config"]),
        "best_metric": 0.5,
        "best_epoch": 1,
        "completed_epoch": epochs,
        "global_step": epochs,
        "terminal_epoch": epochs,
        "terminal_metrics": {},
        "training_work": {"optimizer_steps": epochs, "gradient_predictions": epochs},
        "best_checkpoint_path": common.paths.resolve_best_checkpoint_file(kwargs["save_dir"]),
    }


def _exhaust_host_memory(_seed: int, **_stage: Any) -> dict[str, int]:
    message = "synthetic host allocation failure before the run started"
    raise MemoryError(message)


def _trial_lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """Return the per-trial console lines of stdout and stderr."""
    return [line for line in "\n".join(capsys.readouterr()).splitlines() if line.startswith("trial ")]


# The terminal publication is the shared trial driver; each outcome runs once, and the tasks alternate so that both task
# entry points reach it.
@pytest.mark.parametrize(
    ("task", "scenario", "expected_status", "expected_error", "reported_point", "recorded_epochs"),
    [
        pytest.param("transient_drying", None, "oom_pruned", optuna.TrialPruned, None, 0, id="host-oom-before-running"),
        pytest.param("steady_flow", _pruned, "pruned", optuna.TrialPruned, 1, 1, id="pruned-after-an-epoch"),
        pytest.param("transient_drying", _nonfinite, "nonfinite_pruned", optuna.TrialPruned, None, 0, id="nonfinite"),
        pytest.param("steady_flow", _allocator_oom, "oom_pruned", optuna.TrialPruned, 1, 1, id="oom-after-an-epoch"),
        pytest.param("steady_flow", _system_exit, "interrupted", SystemExit, None, 0, id="interrupted"),
        pytest.param("transient_drying", _failure_after_an_unreported_best, "failed", RuntimeError, 1, 0, id="failed-after-an-unreported-best"),
    ],
)
def test_every_trial_outcome_publishes_one_terminal_record_for_both_tasks(
    task: str,
    scenario: Callable[..., dict[str, Any]] | None,
    expected_status: str,
    expected_error: type[BaseException],
    reported_point: int | None,
    recorded_epochs: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both tasks map an outcome to one status, record the best reported point, keep their history and print one trial line."""
    study = _trial_study(task, tmp_path)
    run_dirs = _install_trial_harness(task, monkeypatch, functools.partial(scenario or _never_trains, []))
    if scenario is None:
        monkeypatch.setattr(experiments.run, "build_seed_plan", _exhaust_host_memory)

    def cuda_query_forbidden() -> bool:
        pytest.fail("CPU cleanup must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "is_initialized", cuda_query_forbidden)
    trial = _Trial(prune=expected_status == "pruned")
    with pytest.raises(expected_error) as raised:
        optuna_runtime.run_trial(study, trial, **_INVOCATION)

    (run_dir,) = run_dirs
    summary = experiments.run.read_run_summary(run_dir)
    assert summary["status"] == trial.attrs["terminal_status"] == expected_status
    assert {"started_at", "ended_at", "operational_timing", "error_type", "error"} <= summary.keys()
    # An attempt that reached running publishes its end entry; a refusal before running records no attempt.
    assert summary.get("duration_coverage") == (None if scenario is None else "complete")
    # The best is the reported one, never a later best file whose point the study did not see.
    assert (summary["best_point"], summary["best_metric"]) == (reported_point, None if reported_point is None else 0.5)
    assert summary.get("training_work") == (_PRUNED_WORK if expected_status == "pruned" else None)
    assert not common.paths.resolve_best_checkpoint_file(run_dir).exists()
    assert "last_checkpoint_sha256" not in summary
    # The history keeps exactly the records written before the trial ended; one that ended before its first record has none.
    history = learning.training.history.history_path(run_dir)
    if reported_point is None:
        assert not history.exists()
    else:
        persisted = json.loads(history.read_text(encoding="utf-8"))
        assert [record["validation/point"] for record in persisted["validations"]] == [float(reported_point)]
        assert len(persisted["epochs"]) == recorded_epochs
    if expected_status == "nonfinite_pruned":
        assert "non-finite value" in str(raised.value)
    printed = "\n".join(capsys.readouterr())
    lines = [line for line in printed.splitlines() if line.startswith("trial ")]
    assert len(lines) == 1
    assert expected_status in lines[0]
    # The rerun of the command reopens the study, so only an interrupted or failed trial is advised one.
    assert ("rerun the same command" in printed) is (expected_status in {"interrupted", "failed"})


def test_a_refused_sample_still_ends_with_a_status_and_one_trial_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Trial setup runs inside the guarded attempt, so a refused sample is a failed trial with its one line."""
    study = _trial_study("transient_drying", tmp_path)

    def refuse(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        message = "synthetic refused sample"
        raise ValueError(message)

    monkeypatch.setattr(optuna_runtime, "_prepare_trial_config", refuse)
    trial = _Trial(number=4)
    with pytest.raises(ValueError, match="synthetic refused sample"):
        optuna_runtime.run_trial(study, trial, **_INVOCATION)

    assert trial.attrs["terminal_status"] == "failed"
    lines = _trial_lines(capsys)
    assert len(lines) == 1
    assert lines[0].startswith("trial   4  failed")


@pytest.mark.parametrize("task", _TASKS)
def test_completed_trial_summary_keeps_its_best_digest_while_the_file_goes_and_names_no_last(
    task: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A trial is never resumed and writes no last, so its summary keeps only the best digest while the best file is deleted.

    Training gets only Train and validation; the summary reports the recorded values of the best point and names no held-out role.
    """
    study = _trial_study(task, tmp_path)
    digests: list[str] = []
    epochs = int(study.base_config["training"]["budget_epochs"])
    received: dict[str, Any] = {}

    def train(**kwargs: Any) -> dict[str, Any]:
        received.update(kwargs)
        return _completes(digests, **kwargs)

    run_dirs = _install_trial_harness(task, monkeypatch, train)
    trial = _Trial()

    assert optuna_runtime.run_trial(study, trial, **_INVOCATION) == pytest.approx(0.5)

    (run_dir,) = run_dirs
    assert "ood_loaders" not in received
    summary_text = common.paths.resolve_run_summary_path(run_dir).read_text(encoding="utf-8")
    assert not any(f"{role}/" in summary_text for role in ("id_test", "material_ood", "parameter_ood"))
    summary = experiments.run.read_run_summary(run_dir)
    assert summary["status"] == trial.attrs["terminal_status"] == "completed"
    assert summary["best_checkpoint_sha256"] == digests[-1]
    assert (summary["best_point"], summary["best_metric"]) == (20, 0.5)
    assert summary["selected_metrics"] == {f"selected/id/{summary['objective']['id']}": 0.5}
    assert summary["terminal_budget"]["validated_point"] == 20
    assert summary["terminal_budget"]["units"] == summary["terminal_budget"]["total"] + 1
    # The work the study report shows per trial: the committed updates, the measured seconds and the trial's k.
    assert trial.attrs["work"] == {
        "optimizer_steps": epochs,
        "train_seconds": summary["attempted_train_seconds"],
        "units_per_update": study.base_config["training"]["units_per_update"],
    }
    assert set(summary["sampled_parameters"]) == {"hidden_channels", "learning_rate"}
    assert set(summary["overrides"]) == {"model.params.hidden_channels", "optimizer.lr"}
    # The invocation's derived seed, not the study seed, and the study's signature.
    assert trial.attrs["sampler_seed"] == summary["sampler_seed"] == _INVOCATION["sampler_seed"]
    assert summary["search_signature"] == _INVOCATION["search_signature"]
    assert "last_checkpoint" not in summary
    assert "last_checkpoint_sha256" not in summary
    assert not common.paths.resolve_best_checkpoint_file(run_dir).exists()
    assert common.paths.resolve_run_config_path(run_dir).is_file()
    lines = _trial_lines(capsys)
    assert len(lines) == 1
    assert "completed" in lines[0]


def _ends_early(outcome: str, value: float | None, digests: list[str], **kwargs: Any) -> dict[str, Any]:
    """Validate one point, eligible with ``value`` or not, and end training as ``outcome``: diverged at a third of the budget, else at its end."""
    budget = kwargs["budget"]
    diverged = outcome == "diverged"
    if value is not None:
        _publish_best(digests, kwargs, 1)
    spent = max(1, budget.total // 3) if diverged else budget.total
    budget.record_group(units=spent, supervised_transitions=spent, train_seconds=1.0)
    _report(kwargs, budget.record_validation(), value, ends_epoch=True)
    return {
        "budget": budget.state_dict(),
        "status": outcome,
        "training_outcome": {
            "status": outcome,
            "budget_progress": budget.progress,
            "eligible_points": int(value is not None),
            "divergence": {"kind": "synthetic"} if diverged else None,
        },
        "objective": experiments.config.loader.get_resolved_objective(kwargs["config"]),
        "best_metric": value,
        "best_epoch": None if value is None else 1,
        "completed_epoch": 1,
        "global_step": 1,
        "terminal_epoch": 1,
        "terminal_metrics": {},
        "training_work": {"optimizer_steps": 1, "gradient_predictions": 1},
        "best_checkpoint_path": None if value is None else common.paths.resolve_best_checkpoint_file(kwargs["save_dir"]),
    }


# The suggestions of the fake trial, so an Optuna trial of the in-memory study samples what the fake trial would.
_FIRST_CHOICES = {"hidden_channels": 8, "learning_rate": 1.0e-4}


def _optimize_one(study_config: optuna_runtime.OptunaStudyConfig) -> optuna.trial.FrozenTrial:
    """Run one real Optuna trial of the first choices through the trial driver and return its stored record."""

    def objective(trial: optuna.Trial) -> float:
        # Optuna's trial number is a read-only property, which the driver's protocol states as an attribute.
        return optuna_runtime.run_trial(study_config, cast("Any", trial), **_INVOCATION)

    study = optuna.create_study(direction="minimize")
    study.enqueue_trial(_FIRST_CHOICES)
    study.optimize(objective, n_trials=1)
    return study.trials[-1]


# The outcome mapping is the shared trial driver: each outcome runs once, the tasks alternate.
@pytest.mark.parametrize(
    ("task", "outcome", "value", "lifecycle"),
    [
        pytest.param("steady_flow", "diverged", 0.4, "completed", id="diverged-after-an-eligible-point"),
        pytest.param("transient_drying", "diverged", None, "unsuccessful", id="diverged-without-an-eligible-point"),
        pytest.param("steady_flow", "no_eligible_checkpoint", None, "unsuccessful", id="no-eligible-point"),
    ],
)
def test_a_diverged_or_ineligible_trial_is_pruned_under_its_own_status(
    task: str,
    outcome: str,
    value: float | None,
    lifecycle: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A diverged trial is pruned with a violated constraint and an ineligible one without a value; both keep the run's own end state."""
    study_config = _trial_study(task, tmp_path)
    run_dirs = _install_trial_harness(task, monkeypatch, functools.partial(_ends_early, outcome, value, []))

    stored = _optimize_one(study_config)
    (run_dir,) = run_dirs

    assert stored.state == optuna.trial.TrialState.PRUNED
    assert stored.user_attrs["terminal_status"] == outcome
    assert stored.constraints == ({"diverged": 1.0} if outcome == "diverged" else {})
    assert list(stored.intermediate_values.values()) == ([] if value is None else [value])
    assert stored.user_attrs["work"]["units_per_update"] == study_config.base_config["training"]["units_per_update"]
    summary = experiments.run.read_run_summary(run_dir)
    assert (summary["status"], summary["training_outcome"]["status"]) == (lifecycle, outcome)
    # The stage's end, a divergence included, recorded its one validation point and its epoch.
    persisted = json.loads(learning.training.history.history_path(run_dir).read_text(encoding="utf-8"))
    assert [record["validation/point"] for record in persisted["validations"]] == [float(summary["terminal_budget"]["validated_point"])]
    assert [record["epoch"] for record in persisted["epochs"]] == [1.0]
    # Both are normal study outcomes: one line on stdout.
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("trial ")]
    assert len(lines) == 1
    assert outcome in lines[0]


def test_the_study_sampler_ranks_a_diverged_trial_behind_worse_feasible_ones() -> None:
    """After a diverged trial with the lowest value the study's sampler goes on exactly as after a feasible one with the highest."""
    space: dict[str, optuna.distributions.BaseDistribution] = {"x": optuna.distributions.FloatDistribution(0.0, 1.0)}
    pruned = functools.partial(optuna.trial.create_trial, state=optuna.trial.TrialState.PRUNED, distributions=space)
    startup = optuna_runtime._TPE_SETTINGS["n_startup_trials"]
    feasible = [pruned(params={"x": value / startup}, intermediate_values={1: value}) for value in range(1, startup)]

    def proposals(value: float, constraints: dict[str, float]) -> list[float]:
        study = optuna.create_study(direction="minimize", sampler=optuna_runtime._build_sampler(0))
        study.add_trials([*feasible, pruned(params={"x": 1.0}, intermediate_values={1: value}, constraints=constraints)])
        return [study.ask(space).params["x"] for _ in range(5)]

    ranked_last = proposals(startup, {})
    assert proposals(0.0, {"diverged": 1.0}) == ranked_last
    assert proposals(0.0, {}) != ranked_last  # without the constraint the same trial leads the ranking


def _study_report(study: optuna.Study, config: Any = None, *, include_importance: bool = False) -> dict[str, Any]:
    """Return the report of ``study`` under a study config, by default a minimal stand-in that names only what the report copies."""
    if config is None:
        study_settings = {"name": "s", "seed": 1, "n_warmup_steps": 1, "n_trials": 6}
        config = SimpleNamespace(
            study={**study_settings, "full_budget_epochs": 4, "budget_fraction": 0.5},
            base_config={"task": "steady_flow", "model": {"kind": "fno"}, "run": {"seed": 3}, "training": {"budget_epochs": 2}},
        )
    return optuna_runtime._study_lifecycle_summary(
        study,
        config=config,
        objective={"direction": study.direction.name.lower()},
        requested_trials=len(study.trials),
        reopened=False,
        status="completed",
        elapsed_seconds=3.0,
        include_importance=include_importance,
    )


def test_study_report_counts_every_status_and_takes_the_best_from_completed_trainings() -> None:
    """Duplicates, diverged and ineligible trials count apart; the best so far follows completed trainings; the seconds sum ended invocations."""
    study = optuna.create_study(direction="minimize")
    distribution: dict[str, optuna.distributions.BaseDistribution] = {"lr": optuna.distributions.FloatDistribution(1.0e-4, 1.0e-2)}
    work = {"optimizer_steps": 12, "train_seconds": 3.5, "units_per_update": 4}
    for status, value, state, constraints in (
        ("completed", 0.5, optuna.trial.TrialState.COMPLETE, None),
        ("duplicate", 0.5, optuna.trial.TrialState.COMPLETE, None),
        ("diverged", None, optuna.trial.TrialState.PRUNED, {"diverged": 1.0}),
        ("no_eligible_checkpoint", None, optuna.trial.TrialState.PRUNED, None),
        ("completed", 0.3, optuna.trial.TrialState.COMPLETE, None),
        ("duplicate_pruned", None, optuna.trial.TrialState.PRUNED, None),
    ):
        study.add_trial(
            optuna.trial.create_trial(
                state=state,
                value=value,
                params={"lr": 1.0e-3},
                distributions=distribution,
                user_attrs={"terminal_status": status, **({"work": work} if status != "duplicate" else {"duplicate_of": "trials/t0"})},
                constraints=constraints,
            )
        )
    study.set_user_attr("invocation/first", {"stored_trials": 0, "seconds": 2.0})
    study.set_user_attr("invocation/second", {"stored_trials": 2, "seconds": 3.0})
    study.set_user_attr("invocation/running", {"stored_trials": 4, "seconds": None})

    report = _study_report(study)

    assert {status: count for status, count in report["trial_counts"].items() if count} == {
        "completed": 2,
        "duplicate": 1,
        "diverged": 1,
        "no_eligible_checkpoint": 1,
        "duplicate_pruned": 1,
    }
    assert (report["best_trial_number"], report["best_objective"]) == (4, 0.3)
    assert [trial["best_objective_so_far"] for trial in report["trials"]] == [0.5, 0.5, 0.5, 0.5, 0.3, 0.3]
    assert [trial["work"] for trial in report["trials"]][:2] == [work, None]
    assert (report["study_seconds"], report["unrecorded_invocations"]) == (5.0, 1)


def test_a_duplicate_keeps_the_best_of_an_owner_whose_optuna_trial_did_not_complete(tmp_path: Path) -> None:
    """The owner's run was published but its Optuna trial crashed: the duplicate's stored value is the best and its config is written.

    A later trial of the same value keeps the earlier best.
    """
    study_config = optuna_runtime.with_runtime_overrides(_load(tmp_path), output_root=tmp_path)
    distributions: dict[str, optuna.distributions.BaseDistribution] = {
        "hidden_channels": optuna.distributions.CategoricalDistribution((_FIRST_CHOICES["hidden_channels"],)),
        "learning_rate": optuna.distributions.FloatDistribution(1.0e-4, 1.0e-2, log=True),
    }
    study = optuna.create_study(direction="minimize")
    for state, value, attrs in (
        (optuna.trial.TrialState.FAIL, None, {}),
        (optuna.trial.TrialState.COMPLETE, 0.4, {"terminal_status": "duplicate", "duplicate_of": "trials/t0"}),
        (optuna.trial.TrialState.COMPLETE, 0.4, {"terminal_status": "completed"}),
    ):
        study.add_trial(optuna.trial.create_trial(state=state, value=value, params=_FIRST_CHOICES, distributions=distributions, user_attrs=attrs))

    report = _study_report(study, study_config)

    assert (report["best_trial_number"], report["best_objective"], report["best_parameters"]) == (1, 0.4, _FIRST_CHOICES)
    assert [trial["best_objective_so_far"] for trial in report["trials"]] == [None, 0.4, 0.4]
    assert [report["trial_counts"][status] for status in ("failed", "duplicate", "completed")] == [1, 1, 1]
    paths = optuna_runtime._resolve_study_paths(study_config)
    paths.study_dir.mkdir(parents=True)
    optuna_runtime._publish_study_lifecycle_summary(paths, report, study_config)
    assert (paths.study_dir / "best_config.yaml").read_text(encoding="utf-8").startswith("# Best trial 1 of study ")


def test_parameter_importance_reads_only_the_trials_that_trained(monkeypatch: pytest.MonkeyPatch) -> None:
    """A duplicate completes with a stored value but trained nothing, so it neither counts towards nor enters the importance input."""
    minimum = optuna_runtime._PARAMETER_IMPORTANCE_MIN_COMPLETED_TRIALS
    distribution: dict[str, optuna.distributions.BaseDistribution] = {"lr": optuna.distributions.FloatDistribution(1.0e-4, 1.0e-2)}
    study = optuna.create_study(direction="maximize")

    def add(value: float, **attrs: str) -> None:
        params = {"lr": 1.0e-4 * (1.0 + value)}
        user_attrs = {"terminal_status": "completed", **attrs}
        study.add_trial(optuna.trial.create_trial(value=value, params=params, distributions=distribution, user_attrs=user_attrs))

    for number in range(minimum - 1):
        add(float(number))
    add(0.5, terminal_status="duplicate", duplicate_of="trials/t0")
    inputs: list[optuna.Study] = []

    def importances(view: optuna.Study) -> dict[str, float]:
        inputs.append(view)
        return {"lr": 1.0}

    # Optuna exposes the module through a lazy proxy that its first use replaces, so patch the loaded module itself.
    monkeypatch.setattr(importlib.import_module("optuna.importance"), "get_param_importances", importances)

    assert _study_report(study, include_importance=True)["parameter_importance"]["status"] == "not_computed"
    add(float(minimum))
    assert _study_report(study, include_importance=True)["parameter_importance"]["values"] == {"lr": 1.0}
    (view,) = inputs
    assert view.direction == optuna.study.StudyDirection.MAXIMIZE
    trained = [(trial.value, trial.params) for trial in study.trials if "duplicate_of" not in trial.user_attrs]
    assert [(trial.value, trial.params) for trial in view.trials] == trained


def test_a_host_oom_while_preparing_a_trial_run_publishes_the_trial_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fresh-run preparation classifies its failure with the trial's resolver, so the summary and Optuna agree."""
    study = _trial_study("steady_flow", tmp_path)
    run_dirs = _capture_run_dirs(monkeypatch)

    def exhaust_host_memory(*_args: Any) -> None:
        message = "synthetic host allocation failure while saving the run config"
        raise MemoryError(message)

    monkeypatch.setattr(experiments.config.loader, "save_yaml", exhaust_host_memory)
    trial = _Trial()
    with pytest.raises(optuna.TrialPruned):
        optuna_runtime.run_trial(study, trial, **_INVOCATION)

    (run_dir,) = run_dirs
    assert experiments.run.read_run_summary(run_dir)["status"] == trial.attrs["terminal_status"] == "oom_pruned"


def test_an_allocator_text_counts_only_in_a_runtime_error() -> None:
    """A W&B setup error that quotes the same text ends the trial failed, not out of memory."""
    for error, status in ((RuntimeError, "oom_pruned"), (experiments.tracking.TrackingInitializationError, "failed")):
        assert optuna_runtime._trial_terminal_status(error("CUDA out of memory"), optuna.TrialPruned) == status


def _run_with_heavy_files(tmp_path: Path, *, trial: bool) -> Path:
    """Allocate a running Optuna trial (best checkpoint only) or normal run (both checkpoints) with its split and normalizer."""
    config, _context = optuna_runtime._prepare_trial_config(_duplicate_study(tmp_path), _Trial(), **_INVOCATION)
    if trial:
        run_dir = experiments.run.prepare_fresh_run(config, run_dir=optuna_runtime._trial_run_dir(config))
    else:
        config["run"]["layout"]["trial"] = None
        run_dir = experiments.run.prepare_fresh_run(config, run_dir=tmp_path / "outputs" / "normal-run")
    experiments.run.transition_run_status(run_dir, "running")
    for path in (
        common.paths.resolve_split_indices_path(run_dir),
        common.paths.resolve_normalizer_path(run_dir),
        common.paths.resolve_best_checkpoint_file(run_dir),
    ):
        path.write_bytes(b"heavy")
    if not trial:
        common.paths.resolve_last_checkpoint_file(run_dir).write_bytes(b"heavy")
    return run_dir


@pytest.mark.parametrize(
    ("trial", "status", "files_remain"),
    [
        pytest.param(True, "completed", False, id="trial-completed"),
        pytest.param(True, "interrupted", False, id="trial-interrupted"),
        pytest.param(False, "completed", True, id="normal-run-completed"),
    ],
)
def test_run_lifecycle_frees_checkpoints_with_the_final_state_of_a_trial_only(
    trial: bool,
    status: str,
    files_remain: bool,
    tmp_path: Path,
) -> None:
    """The state transition that publishes a trial's final state deletes its checkpoints; nothing else does."""
    run_dir = _run_with_heavy_files(tmp_path, trial=trial)

    assert experiments.run.transition_run_status(run_dir, status)["status"] == status

    assert common.paths.resolve_best_checkpoint_file(run_dir).exists() is files_remain
    assert common.paths.resolve_last_checkpoint_file(run_dir).exists() is (not trial)
    assert common.paths.resolve_normalizer_path(run_dir).exists()


def _a0_study(tmp_path: Path) -> optuna_runtime.OptunaStudyConfig:
    """Load the maintained transient A0 study against an exact test-owned Dataset identity."""
    loaded = optuna_runtime.load_optuna_study_config(
        "configs/03_learning/transient_drying/optuna/fno_a0_search.yaml",
        train_dataset="synthetic_transient_train",
    )
    return optuna_trials.with_configured_identities(optuna_runtime.with_runtime_overrides(loaded, output_root=tmp_path))


def test_trial_layout_is_pure_and_nests_no_output_root(tmp_path: Path) -> None:
    """A trial directory follows its study, number and sampled values and is not allocated by preparing it."""
    study = _a0_study(tmp_path)
    study_dir = common.paths.resolve_study_dir(
        "transient_drying", "synthetic_transient_train", study.study["name"], study.base_config["training"]["budget_epochs"], output_root=tmp_path
    )

    config, _context = optuna_runtime._prepare_trial_config(study, _Trial(number=7), **_INVOCATION)

    layout = config["run"]["layout"]
    assert Path(config["paths"]["output_root"]) == tmp_path
    assert (layout["family"], layout["config_name"], layout["stage"], layout["pair"]) == ("optuna", study.study["name"], "single", None)
    assert layout["trial"].startswith(f"0007__{layout['model_label']}__")
    assert config["run"]["name"] == f"{study.study['name']}__trial-0007"
    assert layout["budget_epochs"] == study.base_config["training"]["budget_epochs"]
    assert study_dir.name == f"{study.study['name']}__ep-{layout['budget_epochs']}"
    assert common.paths.resolve_config_run_dir(config) == study_dir / "trials" / layout["trial"]
    assert not study_dir.exists()  # Preparing a trial config allocates nothing.


def _publish_trial(study: optuna_runtime.OptunaStudyConfig, number: int, *, outcome: str | None) -> Path:
    """Allocate and register one trial directory whose run completed with a stored value and ``outcome``, or left it unfinished."""
    config, _context = optuna_runtime._prepare_trial_config(study, _Trial(number=number), **_INVOCATION)
    run_dir = experiments.run.prepare_fresh_run(config, run_dir=optuna_runtime._trial_run_dir(config))
    experiments.run.transition_run_status(run_dir, "running")
    if outcome is not None:
        experiments.run.transition_run_status(
            run_dir,
            "completed",
            updates={
                "best_metric": 0.5,
                "objective": dict(config["evaluation"]["objective"]),
                "completed_epoch": int(config["training"]["budget_epochs"]),
                "training_outcome": {
                    "status": outcome,
                    "budget_progress": 1.0 if outcome == "completed" else 0.5,
                    "eligible_points": 1,
                    "divergence": {"kind": "synthetic"} if outcome == "diverged" else None,
                },
            },
        )
    return run_dir


def _duplicate_study(tmp_path: Path, *, epochs: int | None = None) -> optuna_runtime.OptunaStudyConfig:
    """Load the artificial study under a test-owned output root, optionally with another epoch budget."""
    study = optuna_trials.with_configured_identities(optuna_runtime.with_runtime_overrides(_load(tmp_path), output_root=tmp_path / "outputs"))
    if epochs is None:
        return study
    base = copy.deepcopy(study.base_config)
    base["training"]["budget_epochs"] = epochs
    return replace(study, study={**study.study, "full_budget_epochs": epochs}, base_config=experiments.config.loader.finalize_run_layout(base))


def _admit_owners(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Admit each completed owner by its summary alone, since these owners hold no artifacts; return the admitted run paths."""
    admitted: list[Path] = []

    def admit(run_dir: Path) -> dict[str, Any]:
        admitted.append(Path(run_dir).resolve())
        return {"summary": experiments.run.read_run_summary(run_dir)}

    monkeypatch.setattr(experiments.run, "validate_completed_run", admit)
    return admitted


def _refuse_training(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test as soon as a duplicate allocates a run, trains or resolves its device."""

    def fail(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("a duplicate trial must not allocate, train or resolve its device")

    monkeypatch.setattr(optuna_runtime.experiments.run, "prepare_fresh_run", fail)
    monkeypatch.setattr(optuna_runtime.experiments.run, "execute_prepared_run", fail)
    monkeypatch.setattr(optuna_runtime.learning.device, "resolve_device", fail)


def test_run_trial_answers_a_repeated_trial_before_allocating_or_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The trial entry point returns an admitted completed twin's value without allocating a run or contacting the device."""
    study = _duplicate_study(tmp_path)
    original = _publish_trial(study, 0, outcome="completed")
    admitted = _admit_owners(monkeypatch)
    repeated = _Trial(number=1)
    _refuse_training(monkeypatch)

    assert optuna_runtime.run_trial(study, repeated, **_INVOCATION) == pytest.approx(0.5)
    assert admitted == [original.resolve()]
    assert repeated.attrs["duplicate_of"] == original.relative_to(tmp_path / "outputs").as_posix()
    assert repeated.attrs["terminal_status"] == "duplicate"
    assert [line.split()[2] for line in _trial_lines(capsys)] == ["duplicate"]


def test_a_repeat_of_a_completed_trial_its_admission_refuses_fails_untrained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A completed owner that fails the completed-run admission (here: no split, normalizer or history) supplies no value."""
    study = _duplicate_study(tmp_path)
    _publish_trial(study, 0, outcome="completed")
    repeated = _Trial(number=1)
    config, _context = optuna_runtime._prepare_trial_config(study, _Trial(number=1), **_INVOCATION)
    _refuse_training(monkeypatch)

    with pytest.raises(experiments.run.RunLifecycleError, match="not loadable"):
        optuna_runtime.run_trial(study, repeated, **_INVOCATION)

    assert repeated.attrs["terminal_status"] == "failed"
    assert not optuna_runtime._trial_run_dir(config).exists()


@pytest.mark.parametrize("owner_outcome", [None, "diverged"], ids=["unfinished-owner", "diverged-owner"])
def test_duplicate_trial_that_cannot_reuse_its_owner_is_pruned_without_training(
    owner_outcome: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeat of an unfinished or diverged trial is pruned as a duplicate, the latter as infeasible as its owner; nothing is allocated."""
    study = _duplicate_study(tmp_path)
    original = _publish_trial(study, 0, outcome=owner_outcome)
    admitted = _admit_owners(monkeypatch)
    repeated = _Trial(number=1)
    config, _context = optuna_runtime._prepare_trial_config(study, _Trial(number=1), **_INVOCATION)

    with pytest.raises(optuna.TrialPruned, match="not trained again"):
        optuna_runtime.run_trial(study, repeated, **_INVOCATION)

    assert repeated.attrs["terminal_status"] == "duplicate_pruned"
    assert repeated.attrs["duplicate_of"] == original.relative_to(tmp_path / "outputs").as_posix()
    assert repeated.constraints == ({} if owner_outcome is None else {"diverged": 1.0})
    # Only a completed owner (here the diverged one, which kept its best eligible point) passes the admission first.
    assert admitted == ([] if owner_outcome is None else [original.resolve()])
    assert "work" not in repeated.attrs
    assert not optuna_runtime._trial_run_dir(config).exists()


def test_trial_of_another_epoch_budget_is_not_a_duplicate(tmp_path: Path) -> None:
    """Identical values under another study epoch budget are another experiment: the trial trains itself."""
    _publish_trial(_duplicate_study(tmp_path), 0, outcome="completed")
    other = _duplicate_study(tmp_path, epochs=4)
    trial = _Trial(number=1)
    config, _context = optuna_runtime._prepare_trial_config(other, trial, **_INVOCATION)
    original, _ = optuna_runtime._prepare_trial_config(_duplicate_study(tmp_path), _Trial(number=0), **_INVOCATION)

    assert experiments.config.loader.allocation_digest(config) != experiments.config.loader.allocation_digest(original)
    assert optuna_runtime._duplicate_trial_outcome(config, trial) is None


def test_new_trial_identity_is_not_a_duplicate_and_registers_as_a_trial(tmp_path: Path) -> None:
    """A trial whose science is unclaimed is trained; once allocated its identity is owned by the trial kind."""
    study = _duplicate_study(tmp_path)
    trial = _Trial(number=0)
    config, _context = optuna_runtime._prepare_trial_config(study, trial, **_INVOCATION)

    assert optuna_runtime._duplicate_trial_outcome(config, trial) is None
    _publish_trial(study, 0, outcome=None)

    entry = experiments.registry.lookup(config)
    assert entry is not None
    assert entry.kind == "trial"
