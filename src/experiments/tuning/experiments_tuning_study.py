"""Search the fastest network of one architecture whose expected error lies within the limit of its track.

Responsibilities:
  - Name a study, its folder and everything that may not change while it runs, and refuse an existing study that differs
  - Give every draw one outcome over any sequence of invocations: repeat a draw without one, count a draw with one
  - Train each trial through the shared run lifecycle, with memory batches that fit the card, and score it on every grid and step
  - Turn the scored predictions of a trial into its value and its constraint
  - Choose the networks of part 1 that part 2 starts from
  - Publish ``study_summary.json`` after every trial

Design principles:
  - The value of a trial follows from its stored predictions and the limit alone, and memory never decides it: only a network that
    does not fit the largest card one item at a time ends without a value
  - Which draw comes next follows from the stored trials alone, so a killed invocation needs no repair
  - Trials choose by the choosing half of the validation; the confirming half and every test role stay unread
  - A trial's checkpoint lives until it is scored and never longer

This module does NOT:
  - State ranges, sizes, limits or costs, or build a config from a draw. ``search.yaml`` and the search space do
  - Train, score, prune or resume a run itself, or detect two draws that mean the same training

Notes:
  How a trial ends:
    - ``scored`` has a value; ``_WITHOUT_VALUE`` names the ends that have none and count with the constraint of a trial 100 points off
    - In a study with physics loss, a draw whose config trains without it ends as ``no_physics_loss`` and trains nothing
    - Any other end leaves the draw open: a later trial repeats it and names it in ``repeats``
    - A draw that does not fit a smaller card waits for the largest one (``waiting_for_ada``)

"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from importlib import metadata
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import optuna
from optuna.trial import TrialState

from src import common, datasets, experiments, learning
from src.analysis.evaluation import evaluation_score_runs as score_runs
from src.experiments.config import experiments_config_loader as config_loader
from src.experiments.config import experiments_config_naming as config_naming

from . import experiments_tuning_space as spaces

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SUMMARY_FILENAME: Final = "study_summary.json"
REFERENCE_CARD: Final = "RTX 6000 Ada"  # the largest card, for which every stored second holds
WAITING_FOR_ADA: Final = "waiting_for_ada"
_SCORED: Final = "scored"
_NO_PHYSICS_LOSS: Final = "no_physics_loss"
_WITHOUT_VALUE: Final = ("diverged", "no_eligible_checkpoint", "no_finite_error", "no_room", _NO_PHYSICS_LOSS)
_WORST_ERROR: Final = 100.0  # points; an error above it, or none, counts as this much
_LOCK_FILENAME: Final = "study.lock"
_IDENTITY: Final = "identity"
_BULKY: Final = ("base", "physics", "start_draws", "networks", "code")  # of the identity, left out of the summary
_SAMPLER_SEED: Final = 11


@dataclass(frozen=True, slots=True)
class Study:
    """One study: an architecture with or without physics loss, a part of the search and the Datasets it trains and is scored on."""

    space: spaces.SearchSpace
    family: str
    physics: bool
    part: Literal[1, 2]
    length_share: Fraction
    train_dataset: str
    drying_dataset: str | None = None  # whose validation cases a flow network is scored on
    revision: str | None = None

    @property
    def name(self) -> str:
        """Return ``<architecture>[_physics]_part-<n>_share-<n|n-d>``."""
        loss = "_physics" if self.physics else ""
        return f"{self.family}{loss}_part-{self.part}_share-{str(self.length_share).replace('/', '-')}"

    @property
    def folder(self) -> Path:
        """Return the folder of the study below its task and Dataset."""
        dataset = config_loader.layout_dataset({"data": {**self.space.base["data"], "train_dataset": self.train_dataset}})
        return common.paths.resolve_study_dir(self.space.task, dataset, self.name, self.revision)

    @property
    def draws(self) -> int:
        """Return how many draws the study makes."""
        return self.space.trials[f"part_{self.part}"]

    @property
    def limit(self) -> float:
        """Return the largest admitted error after a whole training, in points."""
        return self.space.judgement["limit_points"]


@dataclass(frozen=True, slots=True)
class Card:
    """The device of an invocation: what its prediction seconds are divided by, whose seconds they then are, and whether a larger card exists."""

    device: learning.device.DeviceResolution
    factor: float = 1.0
    gpu: str | None = None
    largest: bool = True


def load_study(
    path: Path | str,
    *,
    family: str,
    physics: bool = False,
    part: Literal[1, 2] = 1,
    length_share: str | None = None,
    train_dataset: str | None = None,
    drying_dataset: str | None = None,
    revision: str | None = None,
) -> Study:
    """
    Return the study that the maintained search file at ``path`` and the options name, without reading storage.

    Raises
    ------
    ConfigError
        If ``path`` is not the search file of a task, or an option names no study of it.

    """
    source = Path(path).expanduser().resolve()
    root = Path(common.paths.get_project_root(), *config_naming.CONFIG_TREE).resolve()
    if source.name != spaces.SEARCH_FILENAME or source.parent.parent != root or not source.is_file():
        reason = f"A study is started from {'/'.join(config_naming.CONFIG_TREE)}/<task>/{spaces.SEARCH_FILENAME}, got {path}."
        raise config_loader.ConfigError(reason)
    space = spaces.load_search_space(source.parent.name)
    share = Fraction(length_share if length_share is not None else str(space.trials["length_share"]))
    dataset = train_dataset or space.base["data"]["train_dataset"]
    message: str | None = None
    if family not in space.grid_cost:
        message = f"--architecture must be one of {sorted(space.grid_cost)}, got {family!r}."
    elif not 0 < share <= 1:
        message = f"--length-share must lie in (0, 1], got {share}."
    elif dataset is None:
        message = "A study needs --train-dataset, because the base config of the task names none."
    elif (space.task == "steady_flow") is (drying_dataset is None):
        message = "A flow study needs --drying-dataset, on whose validation cases its networks are scored; a drying study takes none."
    if message is not None:
        raise config_loader.ConfigError(message)
    for label, value in (("--train-dataset", dataset), ("--drying-dataset", drying_dataset), ("--revision", revision)):
        if value is not None:
            common.paths.validate_logical_name(value, label=label)
    return Study(space, family, physics, part, share, cast("str", dataset), drying_dataset, revision)


def study_identity(study: Study) -> dict[str, Any]:
    """
    Return everything that decides the draws of a study and their values, as JSON gives it back.

    A study of part 2 holds the networks it starts from. The card is no part of it.
    """
    space, family, task = study.space, study.family, study.space.task
    manifest = datasets.packages.manifest.load_package_manifest
    storage_root = common.paths.get_storage_root()
    used = {task: study.train_dataset, "transient_drying": study.drying_dataset or study.train_dataset}
    judgement = {name: term for name, term in space.judgement.items() if name == family or name not in space.grid_cost}
    ranges = spaces.asked_ranges(space, family, physics=study.physics, part=study.part)
    here = Path(__file__)
    identity: dict[str, Any] = {
        "task": task,
        "architecture": family,
        "physics_loss": study.physics,
        "part": study.part,
        "length_share": str(study.length_share),
        "ranges": {name: drawn.values or [drawn.low, drawn.high, drawn.step, drawn.log] for name, drawn in ranges.items()},
        "reference_length": space.reference_length,
        "grid_cost": {str(grid): cost for grid, cost in space.grid_cost[family].items()},
        "judgement": judgement,
        "card_seconds": {card: factors[family] for card, factors in space.card_seconds.items()},
        "plateau": space.plateau,
        "fixed": space.fixed[family],
        "base": {section: settings for section, settings in space.base.items() if section != "tracking"},
        "physics": space.physics if study.physics else None,
        "datasets": {f"{kind}/{name}": manifest(kind, name, storage_root=storage_root)["dataset_digest"] for kind, name in used.items()},
        "sampler": {
            "kind": "tpe",
            "optuna": metadata.version("optuna"),
            "draws": study.draws,
            "random_draws": round(space.trials["start_share"] * study.draws),
        },
        "code": {
            "training": learning.training.checkpoint.scientific_implementation_digest(task),
            "search": common.serialization.python_implementation_sha256(here.parent, (here.name, Path(spaces.__file__).name)),
            **score_runs.code_identity(),
        },
    }
    if study.part == 1:
        identity["start_draws"] = [{name: draw[name] for name in ranges} for draw in spaces.start_draws(space, family)]
    else:
        identity["networks"] = _networks_of_part_1(study)
    return json.loads(json.dumps(identity))


def verdict(predictions: Sequence[Mapping[str, Any]], limit: float) -> tuple[float, float, int] | None:
    """
    Return value and constraint of a trial and the place of the prediction that decides them, ``None`` when none has a finite error.

    That prediction is the fastest one whose expected error lies within the limit, else the most accurate one. The value is its seconds,
    the constraint its expected error minus the limit.
    """
    ranked = []
    for place, own in enumerate(predictions):
        if math.isfinite(own["full_error"]):
            outside = own["full_error"] > limit
            ranked.append((outside, own["full_error"] if outside else own["seconds"], own["seconds"], place))
    if not ranked:
        return None
    place = min(ranked)[-1]
    return predictions[place]["seconds"], min(predictions[place]["full_error"], _WORST_ERROR) - limit, place


def _database(study: Study) -> Path:
    """Return the database that holds the trials of a study."""
    return study.folder / f"{study.name}.db"


def _differing(recorded: Mapping[str, Any], expected: Mapping[str, Any]) -> str:
    """Return the names in which two identities differ, an empty text for none."""
    return ", ".join(sorted(key for key in {*recorded, *expected} if recorded.get(key) != expected.get(key)))


def scored_trials(study: Study) -> list[dict[str, Any]] | None:
    """
    Return the scored trials of a finished study, ``None`` for one that is not finished: ``trial`` number, ``values`` and ``predictions`` of each.

    The values of a trial of part 2 hold those of the network it trains. The code of the study may be older, as whoever goes on from a trial
    trains its network anew.

    Raises
    ------
    ValueError
        If the study was run with another identity than the search file and the Datasets give it now; the message names what differs.

    """
    path = _database(study)
    stored = optuna.load_study(study_name=study.name, storage=f"sqlite:///{path}") if path.is_file() else None
    trials = [] if stored is None else stored.get_trials(deepcopy=False)
    if stored is None or _allocation(study, trials)["remaining"]:
        return None
    recorded, expected = ({**identity, "code": None} for identity in (stored.user_attrs[_IDENTITY], study_identity(study)))
    if differing := _differing(recorded, expected):
        message = f"The study in {study.folder} was run with another {differing} than the search file and the options give it now."
        raise ValueError(message)
    networks = {network["trial"]: network["values"] for network in recorded.get("networks", ())}
    found = []
    for trial in (trial for trial in trials if _status(trial) == _SCORED):
        own = dict(trial.params)
        values = {**networks.get(own.pop("network", None), {}), **own}
        found.append({"trial": trial.number, "values": values, "predictions": trial.user_attrs["predictions"]})
    return found


def _networks_of_part_1(study: Study) -> list[dict[str, Any]]:
    """Return trial number and drawn values of the networks part 2 starts from: the fastest within the limit, then the most accurate."""
    first = replace(study, part=1)
    if (trials := scored_trials(first)) is None:
        message = f"Part 2 starts from the finished part 1 of the same study, which {_database(first)} does not hold yet."
        raise ValueError(message)
    ranked = []
    for trial in trials:
        seconds, excess, _place = cast("tuple[float, float, int]", verdict(trial["predictions"], study.limit))
        ranked.append(((excess > 0, seconds if excess <= 0 else excess), {"trial": trial["trial"], "values": trial["values"]}))
    ranked.sort(key=lambda entry: entry[0])
    if not ranked:
        message = f"No trial of part 1 in {first.folder} has a value, so part 2 has no network to start from."
        raise ValueError(message)
    return [network for _rank, network in ranked[: study.space.trials["part_2_networks"]]]


def _card(study: Study, policy: str | None) -> Card:
    """Resolve the device of an invocation, refusing one whose seconds nobody can compare unless the processor was asked for by name."""
    requested = policy or study.space.base["run"]["device"]
    resolution = learning.device.resolve_device(requested, path="device")
    name = resolution.metadata.cuda_device_name
    if name is None and requested == "cpu":
        return Card(resolution)
    if name is not None and REFERENCE_CARD in name:
        return Card(resolution, gpu=REFERENCE_CARD)
    for card, factors in study.space.card_seconds.items():
        if name is not None and card in name:
            return Card(resolution, factor=factors[study.family], gpu=REFERENCE_CARD, largest=False)
    message = (
        f"A study runs on an {REFERENCE_CARD}, a card of card_seconds ({', '.join(study.space.card_seconds)}) or with --device cpu, not on {name}."
    )
    raise ValueError(message)


def trial_config(study: Study, values: Mapping[str, Any], number: int, *, device: str) -> dict[str, Any]:
    """Return the resolved config of one trial with the study's length share and the training seed of the base config."""
    space = study.space
    seed = space.base["run"]["seed"]
    drawn = {"length_share": float(study.length_share), "seed": seed, "train_dataset": study.train_dataset}
    authored = spaces.experiment(space, study.family, values, physics=study.physics, **drawn)
    config = config_loader.apply_authored_base(config_loader.apply_training_overrides(authored, revision=study.revision), origin=space.path)
    config["run"]["device"] = device
    config["tracking"]["wandb"]["workflow"] = "optuna_trial"
    source = config_naming.ConfigSource(space.task, common.paths.OPTUNA_FAMILY, study.name)
    return config_loader.resolve_config(config, source=source, trial=number)


def _score(study: Study, config: Mapping[str, Any], run_dir: Path, card: Card) -> list[dict[str, Any]]:
    """Return errors, seconds and those of one case on two cores of a trained network on every stored grid it fits on, times every trained step."""
    steps = config["data"]["time_steps_h"] if study.space.task == "transient_drying" else [None]
    grids = spaces.fitting_grids(study.space, config["model"])
    predictions = list(product(grids, steps))
    scored = score_runs.score_predictions(
        run_dir, predictions, role="validation", drying_dataset=study.drying_dataset, device_policy=card.device.device_type
    )
    found, call_seconds = [], score_runs.two_core_seconds(run_dir, grids)
    for (stride, step_h), (_path, score) in zip(predictions, scored, strict=True):
        errors = {name: float(score.record["values"][name]) for name in ("mean_error", "final_q95")}
        # A processor has no prediction seconds of its own: there the duration of the scoring stands in.
        seconds = score.record["run"]["prediction_seconds"] if card.gpu else score.record["wall_seconds"] / len(score.cases)
        calls = 1.0 if step_h is None else float(score.cases["calls"].mean())  # of a drying, as in the seconds of its score
        found.append({"stride": stride, "step_h": step_h, **errors, "seconds": float(seconds), "two_core_seconds": calls * call_seconds[stride]})
    return found


def _train_and_score(study: Study, config: dict[str, Any], card: Card, context: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Train one trial, score its best state and delete that; return how it ended and its predictions with the seconds of this card."""
    run, memory, run_dir = experiments.run, experiments.memory, common.paths.resolve_config_run_dir(config)
    no_room = "no_room" if card.largest else WAITING_FOR_ADA
    try:
        if not memory.fit_memory(config, card.device.device):
            return no_room, []
        run.prepare_fresh_run(config, run_dir=run_dir, summary_extra=context)
        result = run.execute_prepared_run(config, run_dir=run_dir, summary_extra=context, device_resolution=card.device)
        ended = result["training_outcome"]["status"]
        return (_SCORED, _score(study, config, run_dir, card)) if ended == "completed" else (ended, [])
    except RuntimeError as error:
        if not memory.out_of_memory(error):
            raise
        return no_room, []
    finally:
        common.paths.resolve_best_checkpoint_file(run_dir).unlink(missing_ok=True)
        memory.free_memory()


def _judged(study: Study, config: Mapping[str, Any], own: Mapping[str, Any], card: Card) -> dict[str, Any]:
    """Return one prediction with the seconds of the reference card and the error expected after a whole training."""
    seconds = own["seconds"] / card.factor
    error = own[study.space.judgement["measure"]]
    full = spaces.expected_error(study.space, config, error, seconds, length_share=float(study.length_share))
    return {**own, "seconds": seconds, "full_error": full, "gpu": card.gpu}


def _run_trial(study: Study, stored: optuna.Study, trial: optuna.Trial, identity: Mapping[str, Any], card: Card) -> str:
    """Draw, train, score and close one trial; an error closes it too, leaves its draw open and goes on to the caller."""
    began, status, predictions = time.monotonic(), "failed", []
    try:
        values: dict[str, Any] = {}
        if study.part == 2:  # noqa: PLR2004 -- the second of two parts
            networks = {network["trial"]: network["values"] for network in identity["networks"]}
            values = {**networks[trial.suggest_categorical("network", list(networks))]}
        values |= spaces.suggest(trial, study.space, study.family, physics=study.physics, part=study.part)
        config = trial_config(study, values, trial.number, device=card.device.requested_policy)
        trial.set_user_attr("run_name", config["run"]["name"])
        if study.physics and not config["loss"]["physics"]["enabled"]:  # it would count as a trial with a physics loss it does not have
            status = _NO_PHYSICS_LOSS
        else:
            context = {"study_name": stored.study_name, "trial_number": trial.number, "sampled_parameters": values}
            ended, found = _train_and_score(study, config, card, context)
            status, predictions = ended, [_judged(study, config, own, card) for own in found]
    except (KeyboardInterrupt, SystemExit):
        status = "interrupted"
        raise
    finally:
        judged = verdict(predictions, study.limit)
        if status == _SCORED and judged is None:
            status = "no_finite_error"
        for key, attribute in (("status", status), ("trial_seconds", time.monotonic() - began), ("predictions", predictions)):
            trial.set_user_attr(key, attribute)
        if status == _SCORED and judged is not None:
            trial.set_constraint("error", judged[1])
            stored.tell(trial, judged[0])
        elif status in _WITHOUT_VALUE:
            trial.set_constraint("error", _WORST_ERROR - study.limit)
            stored.tell(trial, state=TrialState.PRUNED)
        else:
            stored.tell(trial, state=TrialState.FAIL)
    return status


def _status(trial: optuna.trial.FrozenTrial) -> str:
    """Return how a stored trial ended; one that Optuna failed without the study's own word was killed."""
    if not trial.state.is_finished():
        return trial.state.name.lower()
    status = trial.user_attrs.get("status", "killed")
    return "killed" if trial.state == TrialState.FAIL and status in (_SCORED, *_WITHOUT_VALUE) else status


def _open_draws(trials: Sequence[optuna.trial.FrozenTrial]) -> list[optuna.trial.FrozenTrial]:
    """Return the trials whose draw has no outcome yet and that no later trial repeats, oldest first."""
    repeated = {trial.user_attrs.get("repeats") for trial in trials}
    return [trial for trial in trials if trial.state == TrialState.FAIL and trial.number not in repeated]


def _allocation(study: Study, trials: Sequence[optuna.trial.FrozenTrial]) -> dict[str, int]:
    """Count the draws of a study: a repeat is no draw of its own, and one without an outcome remains."""
    statuses = Counter(map(_status, trials))
    scored, without_value = statuses[_SCORED], sum(statuses[status] for status in _WITHOUT_VALUE)
    return {
        "total": study.draws,
        "drawn": sum("repeats" not in trial.user_attrs for trial in trials),
        "scored": scored,
        "without_value": without_value,
        WAITING_FOR_ADA: sum(_status(trial) == WAITING_FOR_ADA for trial in _open_draws(trials)),
        "remaining": max(study.draws - scored - without_value, 0),
    }


def _enqueue_next(study: Study, stored: optuna.Study, identity: Mapping[str, Any], card: Card) -> bool:
    """
    Prepare the next draw this card can make and return whether there is one.

    First comes an open draw, but on a smaller card none that waits for the largest one, then a common start draw, then a new one,
    for which nothing is prepared.
    """
    trials = stored.get_trials(deepcopy=False)
    if any(trial.state == TrialState.WAITING for trial in trials):  # prepared by an invocation that was killed before it asked
        return True
    for trial in _open_draws(trials):
        if card.largest or _status(trial) != WAITING_FOR_ADA:
            marks = {"repeats": trial.number, **{key: value for key, value in trial.user_attrs.items() if key == "start"}}
            stored.enqueue_trial({**trial.system_attrs.get("fixed_params", {}), **trial.params}, user_attrs=marks)
            return True
    started = {trial.user_attrs.get("start") for trial in trials}
    for index, draw in enumerate(identity.get("start_draws", ())):
        if index not in started:
            stored.enqueue_trial(draw, user_attrs={"start": index})
            return True
    return _allocation(study, trials)["drawn"] < study.draws


def _publish_summary(study: Study, stored: optuna.Study, identity: Mapping[str, Any]) -> dict[str, int]:
    """Publish what the overview, part 2 and a person read of the stored trials and return the allocation."""
    trials = stored.get_trials(deepcopy=False)
    fastest: float | None = None
    records = []
    for trial in trials:
        predictions = trial.user_attrs["predictions"] if _status(trial) == _SCORED else []
        judged = verdict(predictions, study.limit)
        if judged is not None and judged[1] <= 0:
            fastest = judged[0] if fastest is None else min(fastest, judged[0])
        records.append(
            {
                "number": trial.number,
                "status": _status(trial),
                "value": None if judged is None else judged[0],
                "best_objective_so_far": fastest,
                "params": trial.params,
                "run_name": trial.user_attrs.get("run_name"),
                "predictions": predictions,
                "chosen": None if judged is None else judged[2],
                "start": "start" in trial.user_attrs,
            }
        )
    allocation = _allocation(study, trials)
    summary = {
        "study_name": study.name,
        "error_limit_points": study.limit,
        "identity": {key: value for key, value in identity.items() if key not in _BULKY},
        "allocation": allocation,
        "trial_counts": dict(Counter(map(_status, trials))),
        "trial_seconds": math.fsum(trial.user_attrs.get("trial_seconds", 0.0) for trial in trials),  # without the killed ones, whose time is unknown
        "trials": records,
        **({"networks": identity["networks"]} if "networks" in identity else {}),
    }
    common.serialization.atomic_write_json(study.folder / SUMMARY_FILENAME, summary)
    return allocation


def _open_study(study: Study, identity: Mapping[str, Any]) -> optuna.Study:
    """Create the study or admit one of the same identity and source tree; under its lock, a trial that still runs was killed."""
    folder, binding = study.folder, experiments.source_binding
    binding.admit_continuation(binding.existing_study_run_dirs(folder), study=folder)
    stored = optuna.create_study(storage=f"sqlite:///{_database(study)}", study_name=study.name, direction="minimize", load_if_exists=True)
    recorded = stored.user_attrs.get(_IDENTITY)
    if recorded is None:  # new, or killed before its first trial
        stored.set_user_attr(_IDENTITY, dict(identity))
    elif differing := _differing(recorded, identity):
        message = f"The study in {folder} was started with another {differing}. Start a separate one with --revision LABEL."
        raise ValueError(message)
    for trial in stored.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        stored.tell(trial.number, state=TrialState.FAIL)
    for checkpoint in folder.glob(f"{common.paths.STUDY_TRIALS_DIRNAME}/*/*{common.paths.RUN_BEST_CHECKPOINT_FILENAME}*"):
        checkpoint.unlink()
    common.paths.record_job_log_owner(folder)
    binding.record_study_session(folder)
    return stored


def _run_invocation(study: Study, identity: Mapping[str, Any], card: Card, n_trials: int | None) -> dict[str, int]:
    """Open the study and run the draws this card can make, at most ``n_trials`` trials."""
    stored = _open_study(study, identity)
    count = len(stored.get_trials(deepcopy=False))
    stored.sampler = optuna.samplers.TPESampler(
        n_startup_trials=identity["sampler"]["random_draws"],
        multivariate=False,
        constant_liar=False,
        seed=common.random.derive_subseed(_SAMPLER_SEED, f"{study.name}_after_{count}_trials") % 2**32,
    )
    say = experiments.console.study_event
    allocation = _publish_summary(study, stored, identity)
    say(study.name, f"opened on {card.device.metadata.cuda_device_name or 'the processor'} in {study.folder}", allocation)
    done = 0
    while (n_trials is None or done < n_trials) and _enqueue_next(study, stored, identity, card):
        trial, status = stored.ask(), "failed"
        try:
            status = _run_trial(study, stored, trial, identity, card)
        finally:
            allocation = _publish_summary(study, stored, identity)
            say(study.name, f"trial {trial.number} {status}", allocation)
        done += 1
    waits = allocation[WAITING_FOR_ADA]
    say(study.name, "ended" + (f"; {waits} draws do not fit this card and wait for an {REFERENCE_CARD}" if waits else ""), allocation)
    return allocation


def run_study(study: Study, *, n_trials: int | None = None, device: str | None = None) -> dict[str, int]:
    """
    Run the draws a study still lacks, at most ``n_trials`` trials, and return how many of its draws stand where.

    Parameters
    ----------
    study : Study
        A study of :func:`load_study`, new or existing.
    n_trials : int | None, optional
        Limit of this invocation; all that are left by default.
    device : str | None, optional
        Runtime device policy instead of the one of the base config. The processor only runs when asked for as ``cpu``.

    Raises
    ------
    RuntimeError
        If another invocation runs the study.
    ValueError
        If the card has no known speed, the existing study has another identity, or part 1 of a part 2 is not finished.

    Notes
    -----
    Any error of a trial but a missing room ends the invocation; the next one repeats its draw first.

    """
    card = _card(study, device)
    identity = study_identity(study)
    try:
        with common.locking.exclusive_file_lock(study.folder / _LOCK_FILENAME, blocking=False):
            return _run_invocation(study, identity, card, n_trials)
    except common.locking.FileLockUnavailableError as error:
        message = f"Another invocation runs the study in {study.folder}; start this one after it ends."
        raise RuntimeError(message) from error


def describe_study(study: Study) -> dict[str, Any]:
    """Return name, folder, number of draws and readable identity of a study without creating anything."""
    identity = {key: value for key, value in study_identity(study).items() if key not in _BULKY}
    return {"study_name": study.name, "folder": str(study.folder), "draws": study.draws, "identity": identity}
