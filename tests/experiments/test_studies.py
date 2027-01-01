"""Protect the bookkeeping of a study: which draw comes next, what an end counts for and what the summary says.

Responsibilities:
  - Follow the draws of a study over invocations on both kinds of cards, with a kill, an error and a missing room in between
  - Check value and constraint of a trial, the seconds of another card and the networks part 2 starts from
  - Check that a draw whose physics loss would never count trains nothing
  - Check that a changed identity, a second invocation, an unknown card and an unfinished part 1 are refused

Design principles:
  - Training and scoring are replaced by scripted ends; the draws, configs, database and summary are the real ones
  - The maintained search files are the input, with a number of trials, a judgement and card factors of this module

This module does NOT:
  - Train or score a network. The integration tests run one small study of each task
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import optuna
import pytest

from src import common, datasets, experiments
from src.experiments.tuning import experiments_tuning_space as spaces
from src.experiments.tuning import experiments_tuning_study as studies

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

_TRIALS = {"length_share": 0.125, "part_1": 6, "start_share": 0.34, "part_2": 2, "part_2_networks": 3}
_DEVICE = cast("Any", SimpleNamespace(requested_policy="auto", device_type="cuda", metadata=SimpleNamespace(cuda_device_name="card")))
_ADA = studies.Card(_DEVICE, gpu=studies.REFERENCE_CARD)
_V100 = studies.Card(_DEVICE, factor=3.0, gpu=studies.REFERENCE_CARD, largest=False)
_JOB = {
    **dict.fromkeys(("job_id", "partition", "requested_memory", "requested_wall_time", "allocated_mem_per_node", "gres", "config_sha256"), "none"),
    "cpus_per_task": 2,
    "mode": "cpu",
    "sif_path": "image.sif",
    "sif_sha256": "d" * 64,
}


def _prediction(error: float, seconds: float, **changes: Any) -> dict[str, Any]:
    """Return one scored prediction as the scoring gives it."""
    return {"stride": 1, "step_h": 1.0, "mean_error": error / 2, "final_q95": error, "seconds": seconds, **changes}


def _scored(error: float = 0.4, seconds: float = 0.03) -> tuple[str, list[dict[str, Any]]]:
    """Return the end of a trial with one scored prediction."""
    return "scored", [_prediction(error, seconds)]


class _Script:
    """Stand in for training and scoring: one scripted end per trial, a scored one after the last, and the configs the trials got."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replace the training, the card and the reading of Dataset manifests."""
        self.ends: list[Any] = []
        self.configs: list[dict[str, Any]] = []
        self.card = _ADA
        monkeypatch.setattr(studies, "_train_and_score", self._train_and_score)
        monkeypatch.setattr(studies, "_card", lambda _study, _policy: self.card)
        monkeypatch.setattr(datasets.packages.manifest, "load_package_manifest", lambda *_args, **_options: {"dataset_digest": "d"})

    def _train_and_score(self, _study: studies.Study, config: dict[str, Any], _card: studies.Card, _context: Any) -> Any:
        self.configs.append(config)
        end = self.ends.pop(0) if self.ends else _scored()
        if callable(end):
            end = end()
        if isinstance(end, BaseException):
            raise end
        return end

    def run(self, study: studies.Study, ends: Iterable[Any] = (), *, card: studies.Card = _ADA, n_trials: int | None = None) -> dict[str, int]:
        """Run one invocation with these ends."""
        self.ends, self.card = list(ends), card
        return studies.run_study(study, n_trials=n_trials)


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Script:
    """Script the trials of studies below a storage root of their own."""
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    return _Script(monkeypatch)


def _study(family: str = "uno", **changes: Any) -> studies.Study:
    """Return a small drying study."""
    space = spaces.load_search_space("transient_drying")
    judgement = {**dict.fromkeys(space.judgement, 0.0), "limit_points": 0.49, "measure": "final_q95"}
    factors = {"V100": dict.fromkeys(space.grid_cost, 3.0)}
    space = replace(space, trials=_TRIALS, judgement=judgement, card_seconds=factors)
    study = studies.Study(space, family, physics=False, part=1, length_share=Fraction(1, 8), train_dataset="data")
    return replace(study, **changes)


def _summary(study: studies.Study) -> dict[str, Any]:
    """Return the published summary of a study."""
    return json.loads((study.folder / studies.SUMMARY_FILENAME).read_text(encoding="utf-8"))


def _trained(config: dict[str, Any]) -> dict[str, Any]:
    """Return what a trial trains, without its name and its place."""
    return {**config, "run": config["run"]["seed"]}


def test_every_draw_gets_one_outcome_over_invocations_on_both_cards(script: _Script) -> None:
    """A draw without an outcome is repeated first with the same config, one that needs an Ada only there, and none is lost or counted twice."""
    study = _study()
    # Both common start draws: one scored, one without room on this card; then one that diverges, all on a V100.
    drawn = script.run(study, [_scored(), ("waiting_for_ada", []), ("diverged", [])], card=_V100, n_trials=3)
    assert drawn == {"total": 6, "drawn": 3, "scored": 1, "without_value": 1, "waiting_for_ada": 1, "remaining": 4}
    waiting = script.configs[1]
    assert waiting["run"]["device"] == "auto"  # as asked for: a run refuses a device that was resolved from another request

    # A killed invocation leaves its trial running and its checkpoint behind.
    stored = optuna.load_study(study_name=study.name, storage=f"sqlite:///{study.folder / study.name}.db")
    left = stored.ask()
    killed = spaces.suggest(left, study.space, study.family, physics=False, part=1)
    for key, value in (("status", "scored"), ("predictions", _scored()[1])):  # killed right before its value was stored
        left.set_user_attr(key, value)
    leaf = study.folder / "trials/0003__left"
    leaf.mkdir(parents=True)
    checkpoints = [leaf / name for name in ("best_checkpoint.pt", ".best_checkpoint.pt.staged")]
    for checkpoint in checkpoints:
        checkpoint.touch()

    with pytest.raises(ValueError, match="broken"):
        script.run(study, [ValueError("broken")], card=_V100)
    assert not any(checkpoint.exists() for checkpoint in checkpoints)
    broken = script.configs[3]
    assert _trained(broken) == _trained(studies.trial_config(study, killed, 9, device="cuda"))
    drawn = script.run(study, card=_V100)
    assert _trained(script.configs[4]) == _trained(broken)
    assert drawn == {"total": 6, "drawn": 6, "scored": 4, "without_value": 1, "waiting_for_ada": 1, "remaining": 1}

    drawn = script.run(study, [("no_room", [])])
    assert _trained(script.configs[-1]) == _trained(waiting)
    assert drawn == {"total": 6, "drawn": 6, "scored": 4, "without_value": 2, "waiting_for_ada": 0, "remaining": 0}
    count = len(script.configs)
    script.run(study)
    assert len(script.configs) == count

    summary = _summary(study)
    statuses = [trial["status"] for trial in summary["trials"]]
    assert statuses == ["scored", "waiting_for_ada", "diverged", "killed", "failed", "scored", "scored", "scored", "no_room"]
    assert [trial["start"] for trial in summary["trials"]] == [True, True, *[False] * 6, True]
    assert [trial["number"] for trial in summary["trials"] if trial["predictions"]] == [0, 5, 6, 7]
    # Every invocation seeds its sampler anew, so none draws what an earlier one drew.
    assert len({json.dumps(trial["params"], sort_keys=True) for trial in summary["trials"]}) == drawn["drawn"]


def test_a_draw_whose_physics_loss_would_never_count_trains_nothing(script: _Script) -> None:
    """Finds draws of the 8 h step alone that the study with physics loss trains without it, or leaves open."""
    study = _study(physics=True)
    steps = {f"step_{hours}": spaces.Range(values=(int(hours == 8),)) for hours in (1, 2, 4, 8)}
    parts = {**study.space.parts, 1: {"uno": {**study.space.parts[1]["uno"], **steps}}}
    physics = {**study.space.physics, "start_h": {**study.space.physics["start_h"], "dt_8": None}}

    drawn = script.run(replace(study, space=replace(study.space, parts=parts, physics=physics)))

    assert drawn == {"total": 6, "drawn": 6, "scored": 0, "without_value": 6, "waiting_for_ada": 0, "remaining": 0}
    assert {trial["status"] for trial in _summary(study)["trials"]} == {"no_physics_loss"}
    assert script.configs == []


def test_value_and_constraint_follow_from_the_predictions_and_the_limit() -> None:
    """The fastest prediction within the limit decides, without one the most accurate; what is not finite or far off counts as 100 points."""

    def judged(*errors_and_seconds: tuple[float, float]) -> tuple[float, float, int] | None:
        return studies.verdict([{"full_error": error, "seconds": seconds} for error, seconds in errors_and_seconds], 0.5)

    assert judged((0.1, 3.0), (0.5, 2.0), (0.6, 1.0)) == (2.0, 0.0, 1)
    assert judged((0.9, 1.0), (0.7, 6.0), (0.7, 5.0), (float("inf"), 0.1)) == (5.0, pytest.approx(0.2), 2)
    assert judged((250.0, 1.0)) == (1.0, 99.5, 0)
    assert judged((float("nan"), 1.0), (float("inf"), 1.0)) is None


def test_a_trial_stores_what_it_is_judged_by(script: _Script) -> None:
    """Seconds are those of the Ada, the judged error is divided by the ratio of the network, and TPE sees value and constraint."""
    study = _study()
    study = replace(study, space=replace(study.space, judgement={**study.space.judgement, "constant": 0.5, "uno": 0.25, "per_log_seconds": 0.1}))
    ends = [("scored", [_prediction(0.9, 0.3), _prediction(0.8, 0.6, stride=2)]), ("scored", [_prediction(float("inf"), 0.3)])]
    script.run(study, ends, card=_V100, n_trials=2)

    ratio = 2.718281828459045**0.75
    trials = _summary(study)["trials"]
    first, second = trials[0]["predictions"]
    assert (first["seconds"], first["gpu"], first["final_q95"]) == (pytest.approx(0.1), studies.REFERENCE_CARD, 0.9)
    assert first["full_error"] == pytest.approx(0.9 / (ratio * 0.1**0.1))
    assert second["full_error"] == pytest.approx(0.8 / (ratio * 0.2**0.1))
    # The first prediction is faster, but expected above the limit.
    assert (trials[0]["value"], trials[0]["best_objective_so_far"]) == (pytest.approx(0.2), pytest.approx(0.2))
    assert [(trial["status"], trial["chosen"]) for trial in trials] == [("scored", 1), ("no_finite_error", None)]
    stored = optuna.load_study(study_name=study.name, storage=f"sqlite:///{study.folder / study.name}.db")
    assert [trial.constraints["error"] for trial in stored.trials] == [pytest.approx(second["full_error"] - study.limit), 100 - study.limit]


def test_both_studies_of_an_architecture_start_from_the_same_draws(script: _Script) -> None:
    """The study without physics loss makes the start draws of the other one without the names of the physics loss."""
    supervised, informed = _study("rno"), _study("rno", physics=True)
    for study in (supervised, informed):
        script.run(study, n_trials=2)

    names = spaces.asked_ranges(supervised.space, "rno", physics=False, part=1)
    plain, physical = ([trial["params"] for trial in _summary(study)["trials"]] for study in (supervised, informed))
    assert plain == [{name: draw[name] for name in names} for draw in physical]
    assert all("heat_weight" in draw for draw in physical)
    assert [config["loss"]["physics"]["enabled"] for config in script.configs[:2]] == [False, False]
    assert {config["run"]["layout"]["trial"][:4] for config in script.configs} == {"0000", "0001"}


def test_part_2_draws_from_the_best_networks_of_the_finished_part_1(script: _Script) -> None:
    """The fastest networks within the limit come first, then the most accurate; a trial trains one of them with the settings of part 2."""
    first = _study()
    second = replace(first, part=2)
    script.run(first, n_trials=2, ends=[_scored(0.45, 0.3), _scored(0.2, 0.5)])
    with pytest.raises(ValueError, match="finished part 1"):
        script.run(second)
    assert not second.folder.exists()
    script.run(first, ends=[("diverged", []), _scored(0.8, 0.1), _scored(0.6, 0.2), _scored(0.7, 0.1)])

    with pytest.raises(ValueError, match="another datasets"):
        script.run(replace(second, drying_dataset="other"))

    script.configs.clear()
    drawn = script.run(second)

    summary = _summary(second)
    networks = {network["trial"]: network["values"] for network in summary["networks"]}
    assert (list(networks), drawn["remaining"], len(script.configs)) == ([0, 1, 4], 0, 2)
    for trial, config in zip(summary["trials"], script.configs, strict=True):
        own = dict(trial["params"])
        values = {**networks[own.pop("network")], **own}
        assert _trained(config) == _trained(studies.trial_config(second, values, 0, device="cuda"))
        assert config["optimizer"]["weight_decay"] == own["weight_decay"]


def test_a_study_goes_on_only_as_the_one_it_was_and_once_at_a_time(script: _Script) -> None:
    """Another limit is another study, named as such; a second invocation is refused while the first one trains."""
    study = _study()

    def second() -> Any:
        with ThreadPoolExecutor() as other, pytest.raises(RuntimeError, match="Another invocation"):
            other.submit(studies.run_study, study).result()
        return _scored()

    script.run(study, [second], n_trials=1)
    changed = replace(study, space=replace(study.space, judgement={**study.space.judgement, "limit_points": 0.6}))
    with pytest.raises(ValueError, match="another judgement"):
        script.run(changed)
    with pytest.raises(ValueError, match="another sampler"):
        script.run(replace(study, space=replace(study.space, trials={**_TRIALS, "part_1": 7, "start_share": 0.29})))
    assert script.run(replace(study, revision="wider"), n_trials=1)["drawn"] == 1
    assert script.run(study, n_trials=1)["drawn"] == 2


def test_a_study_stays_in_the_source_tree_of_its_jobs(script: _Script, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each job records its tree and names the study as owner of its logs; another tree goes on only after an explicit switch."""
    owners, study = tmp_path / "owners", _study()
    monkeypatch.setenv("JOB_LOG_OWNERS_FILE", str(owners))

    def run_in(tree: str, transition: str) -> None:
        source = {"source_commit": tree * 40, "source_worktree_sha256": tree * 64, "source_transition": transition}
        monkeypatch.setenv("ML_SLURM_PROVENANCE", json.dumps({**_JOB, **source}))
        script.run(study, n_trials=1)

    run_in("a", "none")
    with pytest.raises(experiments.run.SourceBindingError, match="bound to source tree"):
        run_in("b", "none")
    assert len(_summary(study)["trials"]) == 1
    run_in("b", "explicit")
    assert len(_summary(study)["trials"]) == 2
    assert owners.read_text(encoding="utf-8").splitlines() == [str(study.folder.resolve())] * 2


@pytest.mark.parametrize(
    ("policy", "name", "expected"),
    [
        ("cuda", "NVIDIA RTX 6000 Ada Generation", (1.0, studies.REFERENCE_CARD, True)),
        ("cuda", "Tesla V100S-PCIE-32GB", (3.0, studies.REFERENCE_CARD, False)),
        ("cpu", None, (1.0, None, True)),
        ("auto", None, None),
        ("cuda", "NVIDIA RTX A6000", None),
    ],
    ids=["ada", "v100", "asked-processor", "fallback-processor", "unknown-card"],
)
def test_a_study_runs_only_where_its_seconds_are_known(policy: str, name: str | None, expected: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A V100 counts by its factor, and a processor only when it was asked for."""
    device = SimpleNamespace(metadata=SimpleNamespace(cuda_device_name=name))
    monkeypatch.setattr(studies.learning.device, "resolve_device", lambda _policy, **_options: device)
    if expected is None:
        with pytest.raises(ValueError, match="A study runs on"):
            studies._card(_study(), policy)
        return
    card = studies._card(_study(), policy)
    assert (card.factor, card.gpu, card.largest) == expected


def test_the_command_names_a_study_of_the_maintained_search_file(tmp_path: Path) -> None:
    """The options give name and folder; a flow study needs the drying Dataset its networks are scored on, a drying study takes none."""
    root = common.paths.get_project_root() / "configs/03_learning"
    flow, drying = (root / task / "search.yaml" for task in ("steady_flow", "transient_drying"))
    options: dict[str, Any] = {"family": "fno", "train_dataset": "data"}
    study = studies.load_study(flow, physics=True, part=2, length_share="1/4", drying_dataset="dry", revision="b", **options)
    assert study.name == "fno_physics_part-2_share-1-4"
    assert study.folder.relative_to(common.paths.get_experiments_root()).as_posix() == f"steady_flow/data/optuna/{study.name}__rev-b"
    assert studies.load_study(drying, length_share="1", **options).name == "fno_part-1_share-1"
    copied = tmp_path / "search.yaml"
    copied.write_text(flow.read_text(encoding="utf-8"), encoding="utf-8")
    refused = [(flow, {}, "--drying-dataset"), (drying, {"drying_dataset": "dry"}, "takes none"), (flow, {"family": "rno"}, "--architecture")]
    refused += [(copied, {}, "started from"), (drying, {"length_share": "9/8"}, "--length-share")]
    refused += [(drying, {"train_dataset": None}, "--train-dataset")]
    for path, changes, reason in refused:
        with pytest.raises(experiments.config.loader.ConfigError, match=reason):
            studies.load_study(path, **{**options, **changes})
