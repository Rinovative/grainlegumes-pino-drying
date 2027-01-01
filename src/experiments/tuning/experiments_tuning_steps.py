"""Say which training comes next in every step between the studies: the pilot, its judgement, the full trainings and the comparison.

Responsibilities:
  - Name the trainings of a step, the state of each and why it is there, and write the config of every missing one
  - Fit how much a whole training still improves a short one, and check the fit on networks it does not know
  - Order the full trainings of a study, swap the faster winner that holds the limit to the other side of the physics loss and try values
    beyond a bound
  - Name what is missing with the command that makes it

Design principles:
  - Every answer follows from the persisted runs, scores and studies alone, so a repeated call gives it again and jobs may end in any order
  - Whether a training exists is the answer of the run registry for its resolved config, and a prediction is chosen by the verdict of a trial
  - A network whose full trainings have begun finishes its seeds, whatever the other results say by then
  - A full training differs from its trial or draw in length and seed alone, so a study counts only with the identity it was run with
  - Only scores on the choosing half of the validation are opened, and an error that is not finite never holds the limit

This module does NOT:
  - Start, continue or score a training, or change ``search.yaml`` or an existing config
  - State a number of the plan or build a config from drawn values. ``search.yaml`` and the search space do
  - Compare architectures or pairs of networks. The overview does

Notes:
  Networks a study can win with:
    Its trials, and what follows from every network that holds the limit once it is trained: the networks beyond its bounds and, from the
    other side of the physics loss, the swapped one, which is never swapped back. They are derived anew in every call.

"""

from __future__ import annotations

import math
import shlex
from collections import Counter
from dataclasses import dataclass, replace
from itertools import product
from statistics import fmean
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import pandas as pd
import yaml

from src import common, experiments
from src.analysis.evaluation import evaluation_overview as overviews
from src.experiments.config import experiments_config_loader as config_loader
from src.experiments.config import experiments_config_naming as config_naming

from . import experiments_tuning_space as spaces
from . import experiments_tuning_study as studies

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

_CHAIN: Final = ("ladder", "swap", "edge", "compare")  # each needs the ones before it
STEPS: Final = ("reference", "drawn", "judgement", *_CHAIN)
MISSING, RUNNING, INTERRUPTED, UNSCORED = "missing", "running", "interrupted", "not scored"
FINISHED, NO_RESULT = "finished", "no result"
_ENDED: Final = (FINISHED, NO_RESULT)
_UNTRAINED: Final = (MISSING, RUNNING, INTERRUPTED)  # a running one too, because its status stays when its job is killed
_STATES: Final = {"completed": FINISHED, "unsuccessful": NO_RESULT, "failed": INTERRUPTED, "interrupted": INTERRUPTED}  # any other status runs
_ERRORS: Final = ("final_q95", "mean_error")  # what a short training may be judged by
_NO_TERMS: Final = ("limit_points", "measure")  # of the block judgement
_PASSED: Final = 0.5  # largest miss of the judgement relative to that of guessing the mean of the architecture
_WHOLE: Final = 1.0


@dataclass(frozen=True, slots=True, eq=False)
class Network:
    """One network of a step: where it comes from, its drawn values and, where they exist, its predictions after the short training."""

    label: str
    family: str
    physics: bool
    drawn: Mapping[str, Any]
    short: Sequence[Mapping[str, Any]] = ()
    origin: Network | None = None  # of a swapped one, the network on the other side of the physics loss

    @property
    def name(self) -> str:
        """Return the network with its architecture and physics loss."""
        return f"{'pi-' if self.physics else ''}{self.family} {self.label}"


@dataclass(frozen=True, slots=True, eq=False)
class Training:
    """One network at one length and seed: the content of its config file, its resolved config and what storage holds of it."""

    network: Network
    share: float
    seed: int
    authored: Mapping[str, Any]
    config: Mapping[str, Any]
    state: str = MISSING
    run_dir: Path | None = None
    unscored: tuple[tuple[int, float | None], ...] = ()  # grid and step of every missing score
    predictions: Sequence[Mapping[str, Any]] = ()  # of a finished one alone


Lines = list[tuple[Training, str]]  # trainings, each with a remark


@dataclass(frozen=True, slots=True)
class Plan:
    """What a step says: its trainings with a remark each, in words what it found or misses, and for the judgement a table per network."""

    step: str
    trainings: Lines
    notes: list[str]
    table: pd.DataFrame | None = None


@dataclass(frozen=True, slots=True)
class _Full:
    """What the full trainings of a network say: what their mean reaches, whether it holds the limit and whether the last one has to end yet."""

    trainings: Sequence[Training]
    reached: Mapping[str, Any] | None
    holds: bool
    due: bool

    @property
    def begun(self) -> bool:
        """Return whether the first full training exists."""
        return self.trainings[0].state != MISSING

    @property
    def remark(self) -> str:
        """Return in words where the network stands."""
        return "next" if self.due else "holds the limit" if self.holds else "dropped"


@dataclass(frozen=True, slots=True)
class _Outcome:
    """Where the ladder of a study stands: the network that goes on and whether it holds the limit, or whether a training is due."""

    winner: Network | None
    holds: bool
    due: bool
    trainings: Lines


@dataclass(frozen=True, slots=True)
class _Evidence:
    """A network trained short and in full: all its predictions after both, and those two at the place that decides the full training."""

    network: Network
    config: Mapping[str, Any]
    trained: tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]
    short: Mapping[str, Any]
    full: float


def _deciding(predictions: Sequence[Mapping[str, Any]], limit: float) -> Mapping[str, Any] | None:
    """Return the prediction a network counts by, ``None`` where no error is finite."""
    judged = studies.verdict(predictions, limit)
    return None if judged is None else predictions[judged[2]]


def _means(trainings: Sequence[Training]) -> list[dict[str, Any]]:
    """Return the predictions of a network as the means over its seeds, none where a seed has no result."""
    merged = []
    for same in zip(*(training.predictions for training in trainings), strict=all(training.predictions for training in trainings)):
        means = {name: fmean(own[name] for own in same) for name in (*_ERRORS, "seconds")}
        merged.append({**same[0], **means, "full_error": means["final_q95"]})
    return merged


def _evidence(network: Network, short: Sequence[Mapping[str, Any]], full: Sequence[Training], limit: float) -> _Evidence | None:
    """Return what a network says about the terms of the judgement, ``None`` where an error is not finite."""
    whole = _means(full)
    if (reached := _deciding(whole, limit)) is None:
        return None
    at = next((own for own in short if (own["stride"], own["step_h"]) == (reached["stride"], reached["step_h"])), None)
    if at is None or not all(math.isfinite(at[measure]) for measure in _ERRORS):
        return None
    return _Evidence(network, full[0].config, (short, whole), at, reached["full_error"])


def _fitted(space: spaces.SearchSpace, evidence: Sequence[_Evidence], measure: str) -> spaces.SearchSpace:
    """Return the space with the terms of ``judgement`` fitted by least squares, the smallest ones where several fit alike."""
    names = [name for name in space.judgement if name not in _NO_TERMS]
    held = [spaces.held_terms(own.config, own.short["seconds"]) for own in evidence]
    design = np.array([[own.get(name, 0.0) for name in names] for own in held])
    terms = np.linalg.lstsq(design, np.log([own.short[measure] / own.full for own in evidence]), rcond=None)[0]
    return replace(space, judgement={**space.judgement, "measure": measure, **dict(zip(names, terms.tolist(), strict=True))})


def _typical(misses: Iterable[float]) -> float:
    """Return the root mean square."""
    return math.sqrt(fmean(miss**2 for miss in misses))


class _Track:
    """The persisted results of one task and its Datasets, read once, and the rules of the steps over them."""

    def __init__(self, study: studies.Study) -> None:
        """Read the scores of all runs of the track on the choosing half of the validation; one without a compared time is no score."""
        self.study, self.space, self.limit = study, study.space, study.limit
        self.share, self.base_seed = float(study.length_share), study.space.base["run"]["seed"]
        self.overview = overviews.load_overview(common.paths.get_storage_root(), role="validation")
        rows = overviews.plain_rows(self.overview, study.space.task)
        rows = rows[rows["trial"].isna() & (rows["dataset"] == (study.drying_dataset or study.train_dataset)) & rows["seconds"].notna()]
        self.scores: dict[str, dict[tuple[int, float | None], dict[str, Any]]] = {}
        for row in rows.to_dict("records"):
            values = {"final_q95": row["error"], "mean_error": row["mean_error"], "seconds": row["seconds"]}
            self.scores.setdefault(row["run"], {})[row["stride"], row["step"]] = {"stride": row["stride"], "step_h": row["step"], **values}
        self._trainings: dict[tuple[Any, ...], Training] = {}
        self._pools: dict[str, dict[bool, dict[str, Network]]] = {}
        self._judge: spaces.SearchSpace | None = None

    # Trainings and what storage holds of them

    def training(self, network: Network, share: float, seed: int) -> Training:
        """
        Return one training and its state.

        The config file of a network states the whole length and the base seed; the options of ``train`` give the others.
        """
        key = (network.family, network.physics, tuple(sorted(network.drawn.items())), share, seed)
        if key not in self._trainings:
            options: dict[str, Any] = {"physics": network.physics, "seed": self.base_seed, "train_dataset": self.study.train_dataset}
            authored, own = (
                spaces.experiment(self.space, network.family, network.drawn, length_share=length, **options) for length in (_WHOLE, share)
            )
            authored[config_loader.AUTHORED_BASE_KEY] = f"../../{config_loader.AUTHORED_BASE_FILENAME}"
            folder = self.space.path.parent / config_naming.EXPERIMENTS_DIRNAME / _CHAIN[0]  # the name is the same in the folder of any step
            raw = config_loader.apply_authored_base(authored, origin=folder / "config.yaml")
            raw = config_loader.apply_training_overrides(raw, length=own["training"]["length"], seed=seed)
            leaves = {name: value for name, value in authored.items() if name not in {"task", config_loader.AUTHORED_BASE_KEY}}
            config = config_loader.resolve_config(raw, source=config_naming.ConfigSource(self.space.task, folder.name, None, leaves))
            self._trainings[key] = self._found(Training(network, share, seed, authored, config))
        return replace(self._trainings[key], network=network)

    def _found(self, training: Training) -> Training:
        """Return a training with what the registry, its run and its scores say of it."""
        config, entry = training.config, experiments.registry.lookup(training.config)
        if entry is None:
            return training
        begun = common.paths.resolve_run_summary_path(entry.target).is_file()
        state = _STATES.get(experiments.run.read_run_summary(entry.target)["status"], RUNNING) if begun else RUNNING
        found = replace(training, state=state, run_dir=entry.target)
        if state != FINISHED:
            return found
        scored = self.scores.get(config_loader.allocation_digest(config), {})
        needed: list[tuple[int, float | None]] = list(
            product(spaces.fitting_grids(self.space, config["model"]), config["data"].get("time_steps_h", [None]))
        )
        if unscored := tuple(prediction for prediction in needed if prediction not in scored):
            return replace(found, state=UNSCORED, unscored=unscored)
        return replace(found, predictions=[scored[prediction] for prediction in needed])

    def _full(self, network: Network) -> _Full:
        """
        Apply the rule of the seeds: the first one may drop a network, the mean over all must hold the limit.

        A seed without a result ends it too; what the ones before reached still ranks the network where none holds the limit.
        """
        trainings: list[Training] = []
        reached, holds = None, False
        for seed in self.space.seeds["choosing"]:
            trainings.append(self.training(network, _WHOLE, seed))
            mean = _deciding(_means(trainings), self.limit)  # none before the last training has ended, or where it has no result
            reached, holds = mean or reached, mean is not None and mean["full_error"] <= self.limit
            if mean is None or mean["full_error"] > self.space.ladder["drop_above"] * self.limit:
                break
        return _Full(trainings, reached, holds, due=trainings[-1].state not in _ENDED)

    def _expected(self, own: Mapping[str, Any], config: Mapping[str, Any], judge: spaces.SearchSpace) -> float:
        """Return the error a prediction after the short training is expected to have after a whole one."""
        return spaces.expected_error(judge, config, own[judge.judgement["measure"]], own["seconds"], length_share=self.share)

    def _judged(self, own: Sequence[Mapping[str, Any]], config: Mapping[str, Any], judge: spaces.SearchSpace) -> Mapping[str, Any] | None:
        """Return the prediction a short training counts by with its expected error, as a study judges a trial."""
        return _deciding([{**one, "full_error": self._expected(one, config, judge)} for one in own], self.limit)

    # The pilot and its judgement

    def reference(self, family: str) -> Lines:
        """Return the trainings of the maintained network: every length, further seeds short and in full, further learning rates short."""
        pilot, (first, *further) = self.space.pilot, self.space.seeds["pilot"]
        network = Network("reference", family, physics=False, drawn=spaces.reference_draw(self.space, family))
        shortest = float(min(pilot["lengths"]))
        wanted = [(network, float(length), first) for length in pilot["lengths"]]
        wanted += [(network, length, seed) for seed in further for length in (shortest, _WHOLE)]
        for factor in pilot["lr_factors"]:
            values = {**network.drawn, "lr": network.drawn["lr"] * factor}
            wanted.append((replace(network, label=f"reference, learning rate x {factor}", drawn=values), shortest, first))
        return [(self.training(*own), "") for own in wanted]

    def drawn(self, family: str) -> Lines:
        """Return the short and the full training of every drawn network."""
        draws = enumerate(spaces.pilot_draws(self.space, family), start=1)
        networks = [Network(f"drawn {number}", family, physics, values) for number, (physics, values) in draws]
        return [(self.training(network, share, self.base_seed), "") for network in networks for share in (self.share, _WHOLE)]

    def _pilot(self) -> tuple[list[_Evidence], list[str], list[str]]:
        """Return the evidence of the pilot, its networks without a finite error, and the commands of the steps that lack a needed training."""
        evidence, without, waiting = [], [], []
        for family, step in product(self.space.networks, ("reference", "drawn")):
            by_network: dict[str, dict[tuple[float, int], Training]] = {}
            for training, _remark in getattr(self, step)(family):
                by_network.setdefault(training.network.label, {})[training.share, training.seed] = training
            for own in by_network.values():
                both = [(own[self.share, seed], own[_WHOLE, seed]) for share, seed in own if share == self.share and (_WHOLE, seed) in own]
                if any(training.state not in _ENDED for pair in both for training in pair):
                    waiting.append(self.command(step))
                elif both:
                    short, full = zip(*both, strict=True)
                    found = _evidence(short[0].network, _means(short), full, self.limit)
                    evidence += [found] if found else []
                    without += [] if found else [short[0].network.name]
        return evidence, without, list(dict.fromkeys(waiting))

    def judgement(self) -> Plan:
        """Fit the terms on the finished pilot, check them for both errors and return the block for ``search.yaml`` with a table per network."""
        evidence, without, waiting = self._pilot()
        notes = [f"Without a finite error, not used: {', '.join(without)}."] if without else []
        counts = Counter(own.network.family for own in evidence)
        few = [family for family in self.space.networks if counts[family] <= 1]
        if waiting or few:
            missing = [f"The judgement needs every short and full training of the pilot: {command}" for command in waiting]
            return Plan("judgement", [], notes + (missing or [f"The check needs two networks with a finite error of {', '.join(few)}."]))
        full = [math.log(own.full) for own in evidence]
        others = [[one for one in evidence if one is not own] for own in evidence]
        alike = [[math.log(one.full) for one in rest if one.network.family == own.network.family] for own, rest in zip(evidence, others, strict=True)]
        guessed = _typical(fmean(errors) - own for errors, own in zip(alike, full, strict=True))
        expected, misses = {}, {}
        for measure in _ERRORS:
            fits = [_fitted(self.space, rest, measure) for rest in others]
            expected[measure] = [self._expected(own.short, own.config, fit) for own, fit in zip(evidence, fits, strict=True)]
            misses[measure] = _typical(math.log(error) - own for error, own in zip(expected[measure], full, strict=True))
            passed = "passed" if misses[measure] <= _PASSED * guessed else "NOT passed"
            miss = f"typical miss of ln(full error) {misses[measure]:.3f}, guessing the mean of the others {guessed:.3f}"
            notes.append(f"Check by {measure}: {passed}, {miss} (at most {_PASSED:g} of it passes).")
        best = min(_ERRORS, key=misses.__getitem__)
        block = _fitted(self.space, evidence, best).judgement
        notes.append(f"For search.yaml, after a look at the table:\n{yaml.safe_dump({'judgement': block}, sort_keys=False)}")
        table = []
        for own, error in zip(evidence, expected[best], strict=True):
            errors = {"Short": own.short[best], "Expected": error, "Full": own.full}
            table.append({"Network": own.network.name, **errors, "95 % error short > full on every trained grid": self._by_grid(own)})
        return Plan("judgement", [], notes, pd.DataFrame(table))

    @staticmethod
    def _by_grid(own: _Evidence) -> str:
        """Return the 95 % error after both lengths on every grid the network trained on, at the model step that decides."""
        data = own.config["data"]
        strides = [data["spatial_stride"], *(int(name.removeprefix("stride_")) for name in data["coarse_shares"] or {})]
        at = [{one["stride"]: one["final_q95"] for one in trained if one["step_h"] == own.short["step_h"]} for trained in own.trained]
        return ", ".join(f"{stride}: {at[0][stride]:.3g} > {at[1][stride]:.3g}" for stride in strides)

    # The full trainings after the search

    def _trials(self, family: str, *, physics: bool) -> tuple[list[Network], str | None]:
        """Return the scored trials of both parts of a study as networks, and the command of its first part that is not finished, if any."""
        networks: list[Network] = []
        for part in (1, 2):
            study = replace(self.study, family=family, physics=physics, part=cast("Any", part))
            if (trials := studies.scored_trials(study)) is None:  # part 2 cannot start before part 1 is finished
                named = f"--architecture {family}{' --physics' if physics else ''} --part {part} {self._options()}"
                return networks, f"./scripts/slurm_ml.sh optuna {self._shown(self.space.path)} {named}"
            networks += [Network(f"part {part}, trial {own['trial']}", family, physics, own["values"], own["predictions"]) for own in trials]
        return networks, None

    def _edges(self, network: Network) -> list[tuple[Training | None, str]]:
        """Return per name at an arbitrary bound the short training beyond it, or in words why there is none."""
        found: list[tuple[Training | None, str]] = []
        for name in spaces.at_edge(self.space, network.family, network.drawn):
            result: tuple[Training | None, str] = (None, f"{name}: no value lies beyond its bound")
            for values in spaces.beyond_edge(self.space, network.family, network.drawn, name):
                changed = next(f"{key} {value:.4g}" for key, value in values.items() if network.drawn.get(key) != value)
                beyond = replace(network, label=f"{network.label}; {changed}", drawn=values, origin=None)
                try:
                    training = self.training(beyond, self.share, self.base_seed)
                except config_loader.ConfigError:  # beyond what a config admits; the next value lies nearer
                    continue
                same = training.authored == self.training(network, _WHOLE, self.base_seed).authored
                why = "the modes do not fit on that grid" if name.startswith("grid_") else "the config stays the same"
                result = (None, f"{changed}: {why}") if same else (training, "")
                break
            found.append(result)
        return found

    def _swapped(self, network: Network, other: Network) -> Network:
        """Return a network on the other side of the physics loss; the values of the physics loss it lacks come from ``other``."""
        names = [
            {name for part in (1, 2) for name in spaces.asked_ranges(self.space, network.family, physics=physics, part=cast("Any", part))}
            for physics in (False, True)
        ]
        of_loss = names[1] - names[0]
        own = {name: value for name, value in network.drawn.items() if name not in of_loss}
        gained = {} if network.physics else {name: value for name, value in other.drawn.items() if name in of_loss}
        label = f"{network.label} of {'pi-' if network.physics else ''}{network.family}"
        return Network(label, network.family, not network.physics, own | gained, origin=network)

    def _keeps_loss(self, network: Network) -> bool:
        """Return whether a network trains with the physics loss it is named for; at model steps where that never counts it trains without."""
        return not network.physics or self.training(network, _WHOLE, self.base_seed).config["loss"]["physics"]["enabled"]

    def _digest(self, network: Network) -> str:
        """Return what tells two networks apart, the identity of their whole training with the base seed."""
        return config_loader.allocation_digest(self.training(network, _WHOLE, self.base_seed).config)

    def _pool(self, family: str) -> dict[bool, dict[str, Network]]:
        """
        Return by side of the physics loss the networks of its finished study and those that follow from the ones that hold the limit.

        These are the ones beyond a bound with a scored short training and the ones swapped from the other side whose full trainings have begun.
        A swapped one is never swapped back. Its values of the physics loss may come from any network of the other side whose full trainings
        have begun, because the winner of a study need not hold the limit.
        """
        if family in self._pools:
            return self._pools[family]
        pools: dict[bool, dict[str, Network]] = {}
        for physics in (False, True):
            trials, unfinished = self._trials(family, physics=physics)
            if unfinished is None:
                pools[physics] = {self._digest(network): network for network in trials}
        while True:
            holding = {physics: [network for network in pool.values() if self._full(network).holds] for physics, pool in pools.items()}
            found = [
                replace(training.network, short=training.predictions)
                for network in (network for networks in holding.values() for network in networks)
                for training, _why in self._edges(network)
                if training is not None and training.predictions
            ]
            begun = {physics: [network for network in pool.values() if self._full(network).begun] for physics, pool in pools.items()}
            pairs = [(own, other) for physics in holding for own in holding[physics] if not own.origin for other in begun.get(not physics, ())]
            swapped = (self._swapped(own, other) for own, other in pairs)
            found += [network for network in swapped if self._keeps_loss(network) and self._full(network).begun]
            new = {digest: network for network in found if (digest := self._digest(network)) not in pools[network.physics]}
            if not new:
                self._pools[family] = pools
                return pools
            for digest, network in new.items():
                pools[network.physics][digest] = network

    def judge(self) -> tuple[spaces.SearchSpace | None, list[str]]:
        """Return the space with the terms fitted on every network trained short and in full by now, or what it needs before."""
        if self._judge is None:
            if not any(term for name, term in self.space.judgement.items() if name not in _NO_TERMS):
                return None, [f"{self._shown(self.space.path)} holds no fitted judgement yet: {self.command('judgement')}"]
            evidence, _without, waiting = self._pilot()
            if waiting:
                return None, [f"The terms need every short and full training of the pilot: {command}" for command in waiting]
            for network in (network for family in self.space.networks for pool in self._pool(family).values() for network in pool.values()):
                ended = [training for training in self._full(network).trainings if training.predictions]
                found = _evidence(network, network.short, ended, self.limit) if ended else None
                evidence += [found] if found else []
            self._judge = _fitted(self.space, evidence, self.space.judgement["measure"])
        return self._judge, []

    def _walk(self, networks: Iterable[Network], judge: spaces.SearchSpace) -> _Outcome:
        """
        Return where the ladder of a study stands.

        Networks expected within the limit train in full, the fastest first, until none is faster than the fastest one that holds the limit. One
        that has begun ends its seeds, whatever holds by then, before another one begins. If none holds, the trial its study expects to be most
        accurate trains too, by the same rule of the seeds and also as one network more than ``ladder.networks``, and the network with the most
        accurate full trainings goes on. A swapped network counts once it has ended.
        """
        full = {network: own for network in networks if not ((own := self._full(network)).due and network.origin)}
        pool = list(full)
        expected = {network: self._judged(network.short, own.trainings[0].config, judge) for network, own in full.items()}

        def seconds(network: Network) -> float:
            """Return the time of a network by its full training, before that by its short one."""
            return (full[network].reached or expected[network] or {"seconds": 0.0})["seconds"]

        begun = [network for network in pool if full[network].begun]
        holding = min((network for network in begun if full[network].holds), key=seconds, default=None)
        due = [network for network in begun if full[network].due]
        if not due and sum(bool(network.short) for network in begun) < self.space.ladder["networks"]:
            bound = math.inf if holding is None else seconds(holding)
            within = [network for network, own in expected.items() if own is not None and own["full_error"] <= self.limit]
            due = sorted((network for network in within if not full[network].begun and seconds(network) < bound), key=seconds)[:1]
        if not due and holding is None:
            # By the terms of search.yaml, as the study itself judged: refitted ones could name another trial after every training.
            errors = [
                (self._expected(own, full[network].trainings[0].config, self.space), place)
                for place, network in enumerate(pool)
                for own in network.short
            ]
            place = min((own for own in errors if math.isfinite(own[0])), default=(0.0, None))[1]
            due = [] if place is None or full[pool[place]].begun else [pool[place]]

        finite = [(own.reached["full_error"], place) for place, own in enumerate(full.values()) if own.begun and own.reached is not None]
        winner = None if due else holding or (pool[min(finite)[1]] if finite else None)
        lines = []
        for network in sorted((network for network in pool if full[network].begun or network in due), key=seconds):
            own, short = full[network], expected[network]
            remark = own.remark if network is not winner else "winner" if own.holds else "does not hold the limit, goes on"
            remark += f"; expected {short['full_error']:.3g}" if short else ""
            lines += [(training, remark) for training in own.trainings]
        return _Outcome(winner, holding is not None, bool(due), lines)

    def _outcomes(self, family: str) -> dict[bool, _Outcome]:
        """Return where the ladder of each finished study of an architecture stands, nothing without a judgement."""
        judge, _missing = self.judge()
        return {} if judge is None else {physics: self._walk(pool.values(), judge) for physics, pool in self._pool(family).items()}

    def ladder(self, family: str) -> tuple[Lines, list[str]]:
        """Return the full trainings of the studies of an architecture, those of at most one new network in each."""
        unfinished = [self._trials(family, physics=physics)[1] for physics in (False, True) if physics not in self._pool(family)]
        notes = [f"A ladder needs both parts of its study: {command}" for command in unfinished]
        outcomes = self._outcomes(family).items()
        without = [physics for physics, own in outcomes if not own.due and own.winner is None]
        notes += [f"{'pi-' if physics else ''}{family}: No network has a finite error, so none goes on." for physics in without]
        return [line for _physics, outcome in outcomes for line in outcome.trainings], notes

    def swap(self, family: str) -> tuple[Lines, list[str]]:
        """
        Return the trainings of the swaps of an architecture: the faster winner that holds the limit trains on the other side of the physics loss.

        The winner of the other study need not hold the limit. A network is swapped once, and never one that came by a swap, nor one trained at
        model steps where the physics loss never counts. A swap that has begun ends, whatever network wins by then.
        """
        outcomes = self._outcomes(family)
        won = {physics: own.winner for physics, own in outcomes.items() if own.winner is not None}
        holding = [network for physics, network in won.items() if outcomes[physics].holds]
        swaps = {digest: network for pool in self._pool(family).values() for digest, network in pool.items() if network.origin}
        notes = []
        if not holding:
            notes.append(f"{family}: No swap, because no winner holds the limit.")
        elif len(won) <= 1:
            notes.append(f"{family}: No swap, because the other study has no network with a finite error.")
        else:
            faster = min(holding, key=lambda network: (self._full(network).reached or {})["seconds"])
            if not faster.origin and all(network.origin is not faster for network in swaps.values()):
                planned = self._swapped(faster, won[not faster.physics])
                if self._keeps_loss(planned):
                    swaps[self._digest(planned)] = planned
                else:
                    notes.append(f"{family}: No swap, because the physics loss never counts at the model steps of {faster.name}.")
        return [(training, full.remark) for full in map(self._full, swaps.values()) for training in full.trainings], notes

    def edge(self, family: str) -> tuple[Lines, list[str]]:
        """Return the short trainings beyond every arbitrary bound a winner of an architecture lies on, and those a former winner has begun."""
        judge, _missing = self.judge()
        lines, notes = [], []
        for physics, outcome in self._outcomes(family).items():
            if judge is None or outcome.winner is None or not outcome.holds:
                continue
            edges = self._edges(outcome.winner)
            notes += [f"{outcome.winner.name}: {why}." for training, why in edges if training is None]
            notes += [] if edges else [f"{outcome.winner.name}: No value lies on an arbitrary bound."]
            former = [network for network in self._pool(family)[physics].values() if network is not outcome.winner and self._full(network).holds]
            begun = [own for network in former for own, _why in self._edges(network) if own is not None and own.state not in (MISSING, *_ENDED)]
            for training in [*(training for training, _why in edges if training is not None), *begun]:
                own = self._judged(training.predictions, training.config, judge)
                lines.append((training, f"expected {own['full_error']:.3g} in {own['seconds']:.3g} s" if own else ""))
        return lines, notes

    def compare(self, family: str) -> tuple[Lines, list[str]]:
        """Return the final trainings of the network of each study."""
        won = [(outcome.winner, outcome.holds) for outcome in self._outcomes(family).values() if outcome.winner is not None]
        seeds = self.space.seeds["comparison"]
        return [(self.training(own, _WHOLE, seed), "" if holds else "does not hold the limit") for own, holds in won for seed in seeds], []

    def _open_step(self, step: str, family: str) -> str | None:
        """Return the first step before this one that has not ended for an architecture."""
        outcomes = self._outcomes(family)
        if step != _CHAIN[0] and (len(outcomes) <= 1 or any(outcome.due for outcome in outcomes.values())):
            return _CHAIN[0]
        earlier = _CHAIN[1 : _CHAIN.index(step)] if step != _CHAIN[0] else ()
        return next((name for name in earlier if any(own.state not in _ENDED for own, _remark in getattr(self, name)(family)[0])), None)

    def plan(self, step: str) -> Plan:
        """Return what a step says for every architecture."""
        if step == "judgement":
            return self.judgement()
        if step not in _CHAIN:
            return Plan(step, [line for family in self.space.networks for line in getattr(self, step)(family)], [])
        judge, notes = self.judge()
        lines: Lines = []
        for family in self.space.networks if judge is not None else ():
            if earlier := self._open_step(step, family):
                notes.append(f"{family}: The step {earlier} comes first: {self.command(earlier)}")
                continue
            own, said = getattr(self, step)(family)
            lines += own
            notes += said
        return Plan(step, lines, notes)

    # Commands and config files

    @staticmethod
    def _shown(path: Path) -> str:
        """Return a path of the repository relative to it."""
        return path.resolve().relative_to(common.paths.get_project_root().resolve()).as_posix()

    def _options(self) -> str:
        """Return the options that name the studies: the Datasets, the length of the short trainings where it is not the default, the revision."""
        options = ["--train-dataset", self.study.train_dataset]
        options += ["--drying-dataset", self.study.drying_dataset] if self.study.drying_dataset else []
        options += ["--length-share", str(self.study.length_share)] if self.share != self.space.trials["length_share"] else []
        options += ["--revision", self.study.revision] if self.study.revision else []
        return shlex.join(options)

    def command(self, step: str) -> str:
        """Return the command that runs a step with the options of this one."""
        return f"python -m src.experiments.cli.cli_next_trainings {self._shown(self.space.path)} {step} {self._options()}"

    def commands(self, plan: Plan) -> tuple[list[str], dict[Path, Training]]:
        """
        Return the commands that start, continue and score trainings, and the new config files; a network keeps the file of an earlier step.

        A training with a last checkpoint goes on in its run folder, whatever config began it. The commands of running trainings come last, below
        a sentence on when they apply. One command makes the missing scores of all runs on a grid at a step.

        Raises
        ------
        ConfigError
            If the name of a new file is taken by another network, as a name rounds its numbers.

        """
        root = self.space.path.parent / config_naming.EXPERIMENTS_DIRNAME
        commands: list[str] = []
        running = ["If the job of a running training was killed, this continues it; train refuses while another job holds the run."]
        files: dict[Path, Training] = {}
        unscored: dict[tuple[int, float | None], list[str]] = {}
        for training, _remark in plan.trainings:
            for prediction in training.unscored:
                unscored.setdefault(prediction, []).append(str(training.run_dir))
            if training.state not in _UNTRAINED:
                continue
            own_commands = running if training.state == RUNNING else commands
            if training.run_dir is not None and common.paths.resolve_last_checkpoint_file(training.run_dir).is_file():
                own_commands.append(f"./scripts/slurm_ml.sh train --resume {shlex.quote(str(training.run_dir))}")
                continue
            name = f"{training.config['run']['layout']['config_name']}.yaml"
            same = [path for path in sorted(root.glob(f"*/{name}")) if config_loader.load_yaml(path) == training.authored]
            path = same[0] if same else root / plan.step / name
            if not same and (path.exists() or files.setdefault(path, training).authored != training.authored):
                message = f"{path} belongs to another network than {training.network.name}, whose values differ beyond the digits of the name."
                raise config_loader.ConfigError(message)
            options = f"--length {training.config['training']['length']} --seed {training.seed}"
            own_commands.append(f"./scripts/slurm_ml.sh train {self._shown(path)} {options}")
        for (stride, step_h), run_dirs in sorted(unscored.items()):
            own = f" --step-h {step_h:g}" if step_h is not None else f" --drying-dataset {self.study.drying_dataset}"
            commands.append(f"./scripts/slurm_ml.sh score {shlex.join(run_dirs)} --role validation --stride {stride}{own}")
        return commands + (running if len(running) > 1 else []), files

    def table(self, plan: Plan) -> pd.DataFrame:
        """Return the trainings of a step as a table; error and time are those of the prediction each counts by."""
        rows = []
        for training, remark in plan.trainings:
            own = _deciding(_means([training]), self.limit) or {"full_error": None, "seconds": None, "stride": None, "step_h": None}
            shown = {"95 % error": own["full_error"], "Seconds": own["seconds"], "Grid": own["stride"], "Step [h]": own["step_h"]}
            named = {"Network": training.network.name, "Length": training.share, "Seed": training.seed, "State": training.state}
            rows.append(named | shown | {"Remark": remark})
        return pd.DataFrame(rows, dtype=object)


def next_trainings(
    path: Path | str,
    step: str,
    *,
    train_dataset: str,
    drying_dataset: str | None = None,
    length_share: str | None = None,
    revision: str | None = None,
    dry_run: bool = False,
) -> str:
    """
    Write the configs a step still lacks and return its table with the commands that come next.

    Parameters
    ----------
    path : Path | str
        Search file of the task.
    step : str
        One of :data:`STEPS`.
    train_dataset, drying_dataset : str
        Datasets of the studies; the second is needed for the flow alone.
    length_share : str | None, optional
        Length of the short trainings, by default that of the studies.
    revision : str | None, optional
        Label of the studies, where they carry one.
    dry_run : bool, optional
        Write nothing.

    Raises
    ------
    ConfigError
        If the search file or an option names no study, or a config name is taken by another network.
    ValueError
        If a finished study was run with another identity than the search file and the Datasets give it now.

    """
    options: dict[str, Any] = {"train_dataset": train_dataset, "drying_dataset": drying_dataset, "length_share": length_share, "revision": revision}
    track = _Track(studies.load_study(path, family="fno", **options))  # the FNO is an architecture of every task; the steps take them all
    plan = track.plan(step)
    commands, files = track.commands(plan)
    for file, training in files.items() if not dry_run else ():
        role = f"# Role: {training.network.name} of the step {step}, written by cli_next_trainings. Edit: never; its name and its run follow from it."
        content = yaml.safe_dump(config_loader.ordered_sections(training.authored), sort_keys=False)
        common.serialization.atomic_write_text(file, f"{role}\n\n{content}")
    table = track.table(plan) if plan.table is None else plan.table
    runs = {str(training.run_dir) for training, _remark in plan.trainings if training.unscored}
    issues = [issue for issue in track.overview.issues if any(run in issue for run in runs)]
    shown = [] if table.empty else [table.to_string(index=False, na_rep="", float_format="{:.3g}".format)]
    return "\n".join([*shown, *plan.notes, *issues, *commands]) or f"Nothing is missing in the step {step}."
