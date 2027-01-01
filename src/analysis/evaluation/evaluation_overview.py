"""Compare all finished networks of both tracks in tables, from the small files of the runs alone.

Responsibilities:
  - Read configs, summaries, run scores, study summaries, chain timings and heating plans below an experiments root into one overview
  - Hold one row per run and prediction setting, whose columns are declared in one list (``COLUMNS``)
  - Tell from the configs which runs belong together: the seeds of one network, its short and full trainings, and in words the parts
    of the training in which two networks differ
  - Order networks by the rule of the research plan and reduce them to the table of each question of the plan

Design principles:
  - A network is the digest of every setting of its resolved config but the seed, so two networks that differ in any are never merged
  - Values stand beside each other only where nothing else differs: a short and a full training, a pair of networks at equal seeds, one
    network on several grids
  - Networks and their prediction settings are chosen on the first half of the validation; the best pair, the effect of a part and that of
    the number of cases are read on its second half; every other role is a result
  - An effect is clear beside the spread between the seeds of all repeated networks, not beside that of its own few pairs
  - Seconds carry one name only on one kind of hardware: those of a prediction come from one card, and a chain timed on another card,
    processor or node size is a method of its own
  - Nothing is dropped silently: an unreadable file or a time from another card is an issue, a run without a partner and a pair without
    all its scores are named, and a missing or infinite value never wins
  - A question whose files do not exist yet raises ``MissingEvidenceError``, which names them and the command that writes them

This module does NOT:
  - Open checkpoints, artifacts, Datasets or saved splits, or run a network or a solver
  - Define the score, a study or a verdict; it reads what their producers wrote
  - Draw figures or build widgets
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import pandas as pd

from src import common, experiments, learning
from src.analysis.presentation import analysis_display_labels as display_labels
from src.analysis.presentation import analysis_visual_semantics as visual_semantics
from src.experiments.config import experiments_config_naming as config_naming
from src.experiments.tuning import experiments_tuning_space as spaces

from . import evaluation_chain_tempo as chain_tempo
from . import evaluation_heating_plans as heating_plans
from . import evaluation_run_discovery as run_discovery
from . import evaluation_score_runs as score_runs
from . import evaluation_scores as scores
from .evaluation_heating_methods import meets_limits

if TYPE_CHECKING:
    from collections.abc import Callable, Container, Iterable, Sequence, Sized
    from pathlib import Path

FLOW: Final = "steady_flow"
DRYING: Final = "transient_drying"
TRACKS: Final[Mapping[str, str]] = {FLOW: "Airflow", DRYING: "Drying"}
# The owner's limits for the 95 % value of the final error, in points of wet-basis moisture; the chain has that of the scores.
LIMITS: Final[Mapping[str, float]] = {FLOW: 0.1, DRYING: 0.49}
CHAIN_LIMIT: Final = scores.LIMIT_POINTS
_FINITE: Final = math.nextafter(math.inf, 0.0)  # bound of an error that chooses nothing; a failed point stays outside
ALL_MATERIALS: Final = "All together"  # in place of a material
_ROLE: Final = "validation"  # its first half, what networks and their prediction settings are chosen by
_CONFIRMING: Final = "confirmation"  # its second half, by which the best pair is chosen and a part is judged; the other roles are test results
_GPU: Final = "RTX 6000 Ada"  # the one card whose prediction seconds are compared
_SIMULATED_LUCK: Final[Mapping[str, float]] = {FLOW: 2.0, DRYING: 1.6}  # ratio of two winners' seconds that luck of the search can give
_SPEED_PAIRS: Final = (("uno", "fno"), ("urno", "rno"), ("rno", "fno"), ("urno", "uno"))
_CLOSE: Final = 1.1  # a time below this multiple of the fastest counts as equally fast
_CLEAR: Final = 2.0  # standard errors from no effect
_MINIMUM_SPREAD: Final = 3  # pairs from which on a spread is named
_BEST_TRIALS: Final = 10
_VALUE_GROUPS: Final = 4  # groups of a searched number whose errors are compared
_FEWEST_CASES: Final = 5  # cases that still dry below which an error over the hours says little
_METHODS: Final[Mapping[str, str]] = {"networks": "Networks", "solver": "Own solver", "comsol": "COMSOL"}
_HARDWARE: Final[Mapping[str, str]] = {"two_cores": "2 cores", "gpu": "GPU", "node": "all cores of a node"}
# How a tried network ends without an error
_NO_RESULT: Final = frozenset({"diverged", "no_eligible_checkpoint", "no_finite_error", "no_room", "no_physics_loss"})
_LEARNING_RATE: Final = "optimizer.lr"
_LENGTH: Final = "training.length"
_SUBSET: Final = "data.train_subset"
_NO_SETTING: Final = ("identity_contract_sha256", "producer", "task_contract", "evaluation")  # digests of code and contracts, metrics of the task
_LEFT_OUT: Final = ("run.seed", "model.params.in_channels", "model.params.out_channels")  # the seed, and what follows from other settings
# The part of the training a setting belongs to, by the start of its path; any other setting is a part of its own.
_PARTS: Final[Mapping[str, str]] = {
    "loss.physics": "physics loss",
    "training.normal_share": "rollout",
    "training.rollout": "rollout",
    "data.coarse_shares": "grids",
    "data.spatial_stride": "grids",
    "data.time_step": "model steps",  # the steps and their shares
    _SUBSET: "training cases",
    _LENGTH: "training length",
    "training.units_per_update": "update size",
    "model.params.hidden_channels": "width",
    "model.params.modes": "modes",
    "model.params.n_modes": "modes",
    **{f"model.params.{name}": "layers" for name in ("n_layers", "halvings", "middle_layers", "end_layers")},
    _LEARNING_RATE: "learning rate",
}
_OWN_QUESTION: Final = frozenset({"training length", "training cases"})  # parts a question of its own compares
_START_HOURS: Final = "loss.physics.start_h."  # from when on the physics loss counts, one for every trained step
# How the new value of a part reads, and the unit of the old one; any other part reads as its name and value.
_FORMS: Final[Mapping[str, tuple[str, str]]] = {
    "grids": ("{verb} on grid stride {value}", ""),
    "model steps": ("{verb} with {value} h steps", " h"),
    "rollout": ("{value}", ""),
}
_WORDS: Final[Mapping[str, str]] = {  # names of settings and searched values that do not read as words
    "hidden_channels": "width",
    "n_layers": "layers",
    "lr": "learning rate",
    "update": "update size [power of two]",
    "memory_window": "memory window [h, power of two]",
    "rollout_share": "rollout share [eighths]",
    "rollout_length": "rollout length [8 h]",
    "rollout_length_h": "memory window [h]",
    "length_h": "rollout length [h]",
    "lr_scale": "learning rate at the start of the rollout",
    "rollout_lr_scale": "learning rate at the start of the rollout",
    "mirror": "mirrored cases",
}
_STUDY_COMMAND: Final = "./scripts/slurm_ml.sh optuna configs/03_learning/{task}/search.yaml --architecture <architecture>"
_COMPARE_COMMAND: Final = "python -m src.experiments.cli.cli_next_trainings configs/03_learning/{task}/search.yaml compare --train-dataset <Dataset>"
PAIR_COMMAND: Final = f"python -m src.experiments.cli.cli_score_runs <drying run> --flow-run <flow run> --role {_CONFIRMING}"
_ERRORS: Final = (OSError, RuntimeError, ValueError, TypeError, LookupError)


class MissingEvidenceError(LookupError):
    """The files that answer a question do not exist yet; the text names them and what writes them."""


def _require(evidence: Sized, message: str) -> None:
    """Raise with the message where there is nothing to answer a question with."""
    if not len(evidence):
        raise MissingEvidenceError(message)


@dataclass(frozen=True, slots=True)
class _Source:
    """What the columns of one row are read from: config and work of its run, and the values of one prediction by name."""

    config: Mapping[str, Any]
    work: Mapping[str, Any]
    prediction: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Column:
    """One declared column: its key in the rows, its heading in a table, the one place that reads it and the part of the training it shows."""

    key: str
    heading: str
    read: Callable[[_Source], Any]
    part: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Network:
    """One network apart from its seed: every setting of its training by path, its family (``pi-uno``) and what the columns show by part."""

    settings: Mapping[str, Any]
    family: str
    shown: Mapping[str, Any]


@dataclass(frozen=True, slots=True, eq=False)
class Study:
    """One Optuna study: its name ``<dataset>/<study folder>``, task and summary, and the runs its trials left by name."""

    name: str
    task: str
    summary: run_discovery.StudySummary
    runs: Mapping[str, run_discovery.SavedRun]


@dataclass(frozen=True, slots=True, eq=False)
class Overview:
    """
    All that the small files of the runs say.

    ``rows`` holds one row per run and score and one per trial with a prediction: the declared columns and beside them ``task``,
    ``identity`` (the network), ``version`` (the network whatever its length and learning rate), ``family``, ``run`` (the digest of its
    config, as names can repeat between Datasets), ``code`` (that of the training code), ``dataset``, ``role``, ``check``, ``flow_run``,
    ``flow_stride``, ``limit``, ``holds`` and ``reached``. The ``error`` of a trial is the one expected after a whole training and
    ``reached`` its 95 % value as it is; of a run both are that value. ``scored`` holds the score of a row by its label,
    ``training_hours`` the GPU hours of every finished training of both tracks, trials included and ``None`` where not recorded,
    ``timings`` and ``plans`` the measurements and heating plans by file.
    """

    rows: pd.DataFrame
    networks: Mapping[str, Network]
    scored: Mapping[Any, scores.ScoredRun]
    studies: tuple[Study, ...]
    training_hours: tuple[float | None, ...]
    timings: Mapping[Path, Mapping[str, Any]]
    plans: Mapping[Path, Mapping[str, Any]]
    issues: tuple[str, ...]


def _setting(source: _Source, path: str) -> Any:
    """Return one value of the config by its path, ``None`` where the config has none."""
    value: Any = source.config
    for name in path.split("."):
        value = value.get(name) if isinstance(value, Mapping) else None
    return value


def _modes(source: _Source) -> str | None:
    """Return the modes along y and x."""
    modes = _setting(source, "model.params.n_modes") or [_setting(source, f"model.params.modes_{axis}") for axis in "yx"]
    return None if None in modes else "\N{MULTIPLICATION SIGN}".join(map(str, modes))


def _layers(source: _Source) -> str | None:
    """Return the number of layers, of a U shape with its halvings, middle layers and end layers as the run name writes them."""
    if (halvings := _setting(source, "model.params.halvings")) is None:
        return None if (layers := _setting(source, "model.params.n_layers")) is None else str(layers)
    middle, ends = (_setting(source, f"model.params.{name}") for name in ("middle_layers", "end_layers"))
    layers = len(learning.models.factory.resolve_u_shape(halvings, middle, ends).levels)
    return f"{layers} ({halvings}-{middle}{'-e' if ends else ''})"


def _grid_shares(config: Mapping[str, Any]) -> dict[int, float]:
    """Return the strides a network trains on, the finest first, with their shares."""
    coarser = {int(name.removeprefix("stride_")): share for name, share in (config["data"]["coarse_shares"] or {}).items()}
    shares = {config["data"]["spatial_stride"]: round(1.0 - math.fsum(coarser.values()), 9), **coarser}
    return {stride: share for stride, share in sorted(shares.items()) if share > 0.0}


def _drawn_grid_shares(params: Mapping[str, Any]) -> dict[int, float]:
    """Return the strides and shares a trial drew as weights ``grid_<stride>``, none where all weights are 0, which stands for every grid."""
    weights = {int(name.removeprefix("grid_")): weight for name, weight in params.items() if name.startswith("grid_") and weight}
    return {stride: weight / sum(weights.values()) for stride, weight in sorted(weights.items())}


def _shares_text(shares: Mapping[int, float]) -> str:
    """Return strides with their shares as text."""
    return str(*shares) if len(shares) == 1 else ", ".join(f"{stride}\N{NO-BREAK SPACE}({share:.0%})" for stride, share in shares.items())


def _steps(source: _Source) -> str | None:
    """Return the model steps the network trains on, in hours."""
    steps = _setting(source, "data.time_steps_h")
    return None if steps is None else ", ".join(f"{step:g}" for step in sorted(steps))


COLUMNS: Final = (
    Column("network", "Network", lambda source: visual_semantics.architecture_label(source.config["model"]["kind"])),
    Column("physics", "Physics loss", lambda source: _setting(source, "loss.physics.enabled"), "physics loss"),
    Column("length", "Training length", lambda source: _setting(source, _LENGTH), "training length"),
    Column("seed", "Seed", lambda source: _setting(source, "run.seed")),
    Column("stride", "Predicted grid", lambda source: source.prediction.get("stride")),
    Column("step", "Predicted step [h]", lambda source: source.prediction.get("step_h")),
    Column("error", "95 % error [points]", lambda source: source.prediction.get("final_q95")),
    Column("share", "Share within 0.5", lambda source: source.prediction.get("share_within")),
    Column("mean_error", "Mean error [points]", lambda source: source.prediction.get("mean_error")),
    Column("invalid", "Invalid cases", lambda source: source.prediction.get("invalid_cases")),
    Column("seconds", "Seconds per case", lambda source: source.prediction.get("prediction_seconds")),
    Column("train_cases", "Train cases", lambda source: source.work["train_cases"], "training cases"),
    Column("width", "Width", lambda source: _setting(source, "model.params.hidden_channels"), "width"),
    Column("modes", "Modes y\N{MULTIPLICATION SIGN}x", _modes, "modes"),
    Column("layers", "Layers", _layers, "layers"),
    Column("grids", "Trained grids", lambda source: _shares_text(_grid_shares(source.config)), "grids"),
    Column("steps", "Trained steps [h]", _steps, "model steps"),
    Column("rollout", "Rollout", lambda source: display_labels.rollout_display_label(source.config), "rollout"),
    Column("lr", "Learning rate", lambda source: _setting(source, _LEARNING_RATE), "learning rate"),
    Column("update", "Update size", lambda source: _setting(source, "training.units_per_update"), "update size"),
    Column("parameters", "Parameters", lambda source: source.work["trainable_parameters"]),
    Column("hours", "Training [h]", lambda source: None if (spent := source.work["optimisation_seconds"]) is None else spent / 3600.0),
    Column("device", "Device", lambda source: source.work["device"]),
    Column("study", "Study", lambda source: source.prediction.get("study")),
    Column("trial", "Trial", lambda source: source.prediction.get("trial")),
)
_FURTHER: Final = {
    "holds": "Holds the limit",
    "label": "Network",
    "seeds": "Seeds",
    "unscored": "Runs without a score",
    "two_core_seconds": "Seconds per case, one at a time on 2 cores",
    "reaches": "Holds",
    "mean_error_range": "Mean error (95 % interval) [points]",
    "final_mean": "Mean final error [points]",
    "final_median": "Median final error [points]",
}
HEADINGS: Final[Mapping[str, str]] = {column.key: column.heading for column in COLUMNS} | _FURTHER
_PREDICTION: Final = ("dataset", "stride", "step")  # what tells the predictions of one run apart
_NAMES: Final = (
    *("task", "identity", "version", "family", "run", "code", "dataset", "role", "check", "flow_run", "flow_stride"),
    *("limit", "holds", "reached"),
)
_MEANS: Final = ("error", "seconds", "share", "mean_error", "hours")  # what a network has as the mean over its seeds
_JUDGED: Final = ("error", "holds", "share", "invalid")
_OVER_CASES: Final = ("mean_error_range", "final_mean", "final_median")


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    """Return the leaves of nested mappings by their dotted path."""
    if not isinstance(node, Mapping):
        return {prefix: node}
    return {path: value for key, child in node.items() for path, value in _flatten(child, f"{prefix}.{key}" if prefix else str(key)).items()}


def _network_settings(run: run_discovery.SavedRun) -> dict[str, Any]:
    """
    Return every setting that makes the network of a run but its seed.

    These are the settings of the identity that resume and admission use; code digests are no setting.
    """
    payload = learning.training.checkpoint.effective_config_identity_payload(run.config)
    settings = _flatten({name: value for name, value in payload.items() if name not in _NO_SETTING})
    settings["objective"] = payload["evaluation"]["objective"]["id"]
    if not run.config["loss"]["physics"]["enabled"]:  # weights that are not used tell no networks apart
        settings = {path: value for path, value in settings.items() if not path.startswith("loss.physics.")} | {"loss.physics.enabled": False}
    return {path: value for path, value in settings.items() if path not in _LEFT_OUT}


def _digest(settings: Mapping[str, Any], without: Container[str] = ()) -> str:
    """Return the digest of all settings but the named ones."""
    return common.serialization.canonical_json_sha256({path: value for path, value in settings.items() if path not in without})


def words(name: str) -> str:
    """Return a searched value or a setting, by its path, in words."""
    last = name.removeprefix("params:").removesuffix(".target").rpartition(".")[2]
    return _WORDS.get(last, last.replace("_", " "))


def _value_text(value: Any) -> str:
    """Return one value of a setting as text."""
    if isinstance(value, list | tuple):
        return ", ".join(map(_value_text, value))
    return f"{value:g}" if isinstance(value, float) else f"{value:,}" if isinstance(value, int) else "none" if value is None else str(value)


def _change(name: str, before: Any, after: Any, *, both: bool = True, verb: str = "trained") -> str:
    """Return a change in words: ``with`` or ``without`` the thing, else its new value and, with ``both``, what it stands instead of."""
    if after in (None, False) or (after is True and before in (None, False)):
        return f"{'with' if after else 'without'} {name}"
    form, unit = _FORMS.get(name, ("", ""))
    text = form.format(verb=verb, value=_value_text(after)) if form else f"{name} {_value_text(after)}"
    if before in (None, False):
        return f"with {text}"
    return f"{text} instead of {_value_text(before)}{unit}" if both else text


def changed_parts(first: Network, second: Network, *, both: bool = True) -> dict[str, str]:
    """
    Return in words, by part of the training, what the second network has where it differs from the first, with ``both`` instead of what.

    Equal computing time gives another mix of grids another length, so beside other grids the length is no part of its own but stands in
    their text. So do shares and start hours of steps that one of them does not train in that of the steps.
    """
    parts: dict[str, dict[str, None]] = {}
    other_steps = first.shown.get("model steps") != second.shown.get("model steps")
    for path in sorted({*first.settings, *second.settings}):
        before, after = first.settings.get(path), second.settings.get(path)
        if before == after:
            continue
        name = part = next((part for start, part in _PARTS.items() if path.startswith(start)), words(path))
        if other_steps and path.startswith(_START_HOURS) and (path in first.settings) != (path in second.settings):
            name = part = "model steps"  # the start hour of a step that one of them does not train
        if first.shown.get(part) == second.shown.get(part):  # no column shows the part, or not this change of it
            name = words(path)
        else:
            before, after = first.shown[part], second.shown[part]
        parts.setdefault(part, {})[_change(name, before, after, both=both)] = None
    changes = {part: ", ".join(texts) for part, texts in parts.items()}
    if {"grids", "training length"} <= changes.keys():
        changes["grids"] += f", {changes.pop('training length')}"
    return changes


def network_labels(overview: Overview, identities: Iterable[str]) -> dict[str, str]:
    """Return one name per network: its architecture and, only where names meet, its size, then what sets it apart from the first, then a number."""
    names = {identity: visual_semantics.architecture_label(overview.networks[identity].family) for identity in identities}

    def size(group: Sequence[Network]) -> list[str]:
        sizes = [" {modes} modes, width {width}, {layers} layers".format_map(network.shown) for network in group]
        return sizes if len(set(sizes)) > 1 else [""] * len(sizes)

    def apart(group: Sequence[Network]) -> list[str]:
        changes = [changed_parts(group[0], network, both=False) for network in group]
        return ["" if not parts else f" · {', '.join(parts.values() if len(parts) == 1 else parts)}" for parts in changes]

    def number(group: Sequence[Network]) -> list[str]:
        return [f" ({place})" if place > 1 else "" for place in range(1, len(group) + 1)]

    for refine in (size, apart, number):
        for name in [name for name, count in Counter(names.values()).items() if count > 1]:
            group = [identity for identity, own in names.items() if own == name]
            texts = refine([overview.networks[identity] for identity in group])
            names |= {identity: name + text for identity, text in zip(group, texts, strict=True)}
    return names


def _identify(run: run_discovery.SavedRun, networks: dict[str, Network]) -> dict[str, Any]:
    """Return what names a run in the rows, and register its network."""
    settings, family = _network_settings(run), config_naming.model_family(run.config)
    source = _Source(run.config, run_discovery.work_row(run.summary), {})
    shown = {column.part: column.read(source) for column in COLUMNS if column.part is not None}
    networks.setdefault(identity := _digest(settings), Network(settings, family, shown))
    named = {"task": run.config["task"], "identity": identity, "version": _digest(settings, (_LENGTH, _LEARNING_RATE)), "family": family}
    return named | {"run": learning.training.checkpoint.config_digest(run.config), "code": run.config["producer"]["training_sha256"]}


def _row(run: run_discovery.SavedRun, limit: float, values: Mapping[str, Any], **names: Any) -> dict[str, Any]:
    """Return the declared columns of one prediction of a run with its names, those of a plain validation score by default."""
    source = _Source(run.config, run_discovery.work_row(run.summary), values)
    plain = {"dataset": None, "role": _ROLE, "check": "", "flow_run": None, "flow_stride": None, "limit": limit}
    row = {column.key: column.read(source) for column in COLUMNS} | plain
    return row | {"holds": row["error"] is not None and row["error"] <= limit, "reached": row["error"]} | names


def _compared_seconds(seconds: float | None, gpu: str | None) -> float | None:
    """Return prediction seconds measured on the compared card, ``None`` for any other."""
    return seconds if _GPU in (gpu or "") else None


def _add_airflow(rows: Sequence[dict[str, Any]], networks: Mapping[str, Network]) -> None:
    """Give every score on a predicted airflow the grid of that airflow and the seconds of both networks, none where one of them has none."""
    flows = {row["run"]: networks[row["identity"]] for row in rows if row["task"] == FLOW}
    # A pair is chosen by these seconds, so a flow network has those of its plain validation score alone.
    plain = [row for row in rows if (row["role"], row["check"], row["flow_run"], row["trial"]) == (_ROLE, "", None, None)]
    spent = {(row["run"], row["stride"]): row["seconds"] for row in plain if row["seconds"] is not None}
    for row in (row for row in rows if row["flow_run"] is not None):
        if row["flow_stride"] is None and row["flow_run"] in flows:
            row["flow_stride"] = flows[row["flow_run"]].settings["data.spatial_stride"]
        airflow = spent.get((row["flow_run"], row["flow_stride"]))
        row["seconds"] = None if airflow is None or row["seconds"] is None else row["seconds"] + airflow


def _score_rows(run: run_discovery.SavedRun, issues: list[str], role: str | None) -> list[tuple[dict[str, Any], scores.ScoredRun | None]]:
    """
    Return row and score of every score of a run, those on one role alone if it is named; an unreadable one is an issue.

    A run without a plain validation score has one row without an error.
    """
    rows: list[tuple[dict[str, Any], scores.ScoredRun | None]] = []
    limit = LIMITS[run.config["task"]]
    for path in sorted(common.paths.resolve_scores_dir(run.run_dir).glob("*.json" if role is None else f"*__{role}*.json")):
        try:
            scored = scores.load_run_score(path)
            identity = scored.record["identity"]
            flow = identity.get("flow_run") or {}
            # Grids are settings of a prediction, the solver beside a network changes none of its numbers, and an airflow makes a pair.
            named = {name: name.rpartition("-")[::2] for name in identity.get("checks", ())}
            grids = {kind: int(value) for kind, value in named.values() if kind in {"stride", "flow-stride"}}
            checks = ", ".join(name for name, (kind, _value) in named.items() if name != "solver" and kind not in {"flow", *grids})
            stride = grids.get("stride", run.config["data"]["spatial_stride"])  # that of the training unless the score names another
            gpu = scored.record["run"]["gpu"]
            if (seconds := _compared_seconds(scored.record["run"]["prediction_seconds"], gpu)) is None:
                command = f"./scripts/slurm_ml.sh --gres gpu:rtx6000ada:1 score {run.run_dir} --role {identity['role']}"
                again = f"move its three files away and score it again with its options, `{command}`"
                issues.append(f"{path}: Without a time, as it has no prediction seconds of an {_GPU} (scored on {gpu or 'no GPU'}); {again}.")
            values = {**scored.record["values"], "prediction_seconds": seconds, "step_h": identity["step_h"], "stride": stride}
            row = _row(run, CHAIN_LIMIT if flow else limit, values)
            row |= {"role": identity["role"], "check": checks, "dataset": path.name.partition(f"__{identity['role']}")[0]}
            row |= {"flow_run": flow.get("effective_config_digest"), "flow_stride": grids.get("flow-stride")}
            rows.append((row, scored))
        except _ERRORS as error:
            issues.append(f"{path}: {type(error).__name__}: {error}")
    if not any((row["role"], row["check"], row["flow_run"]) == (_ROLE, "", None) for row, _scored in rows):
        rows.append((_row(run, limit, {}), None))
    return rows


def _json_files(runs: Sequence[run_discovery.SavedRun], folder: Callable[[Path], Path], issues: list[str]) -> dict[Path, Mapping[str, Any]]:
    """Return the JSON files directly below one folder of every run by path; one that cannot be read is an issue."""
    found = {}
    for path in (path for run in runs for path in sorted(folder(run.run_dir).glob("*.json"))):
        try:
            found[path] = json.loads(path.read_text(encoding="utf-8"))
        except _ERRORS as error:
            issues.append(f"{path}: {type(error).__name__}: {error}")
    return found


def _read_studies(root: Path, trials: Sequence[run_discovery.SavedRun], issues: list[str]) -> tuple[Study, ...]:
    """Return every study below the experiments root with the runs of its trials."""
    folders: dict[Path, dict[str, run_discovery.SavedRun]] = {}
    for run in trials:  # <study>/trials/<trial>
        folders.setdefault(run.run_dir.parent.parent, {})[run.config["run"]["name"]] = run
    studies = []
    for path in sorted(root.glob(f"*/*/{common.paths.OPTUNA_FAMILY}/*/study_summary.json")):
        try:
            summary = run_discovery.read_study_summary(path)
            task, dataset = path.relative_to(root).parts[:2]
            studies.append(Study(f"{dataset}/{path.parent.name}", task, summary, folders.get(path.parent, {})))
            untimed = [own for trial in summary.trials for own in trial.predictions if _compared_seconds(own.seconds, own.gpu) is None]
            if untimed:
                issues.append(f"{path}: {len(untimed)} predictions of trials have no seconds of an {_GPU}, so they stand without a time.")
        except _ERRORS as error:
            issues.append(f"{path}: {type(error).__name__}: {error}")
    return tuple(studies)


def load_overview(storage_root: Path | str, *, role: str | None = None) -> Overview:
    """
    Read every finished run, study, chain timing and heating plan of both tracks below a storage root.

    A run counts once it is completed; a trial of a study counts by the summary of the study and has a row for the prediction its study
    judges it by. ``issues`` names each file that could not be read and each score without a compared time. With a ``role`` named, one of
    ``evaluation_score_runs.ROLES``, no score on another one is opened, nor any timing or heating plan, because these hold results of several.
    """
    if role not in {None, *score_runs.ROLES}:
        message = f"An overview reads the scores of one role of {list(score_runs.ROLES)} or of all, got {role!r}."
        raise ValueError(message)
    root = common.paths.get_experiments_root(storage_root=storage_root)
    saved, unread = run_discovery.read_saved_runs(root)
    issues = [f"{issue.path}: {issue.reason}" for issue in unread]
    runs = [run for run in saved if run.config["run"]["layout"]["trial"] is None and run.summary.get("status") == "completed"]
    studies = _read_studies(root, [run for run in saved if run.config["run"]["layout"]["trial"] is not None], issues)
    records: list[tuple[dict[str, Any], scores.ScoredRun | None]] = []
    networks: dict[str, Network] = {}
    for run in runs:
        try:
            names = _identify(run, networks)
            records += [(names | row, scored) for row, scored in _score_rows(run, issues, role)]
        except _ERRORS as error:
            issues.append(f"{run.run_dir}: {type(error).__name__}: {error}")
    for study in studies:
        for trial in study.summary.trials:
            if (own := trial.chosen) is None or (trained := study.runs.get(trial.run_name or "")) is None:
                continue
            values: dict[str, Any] = {**dataclasses.asdict(own), "final_q95": own.full_error}
            values |= {"prediction_seconds": _compared_seconds(own.seconds, own.gpu), "study": study.name, "trial": trial.number}
            try:
                row = _row(trained, study.summary.error_limit_points, values, reached=own.final_q95)
                records.append((_identify(trained, networks) | row, None))
            except _ERRORS as error:
                issues.append(f"{trained.run_dir}: {type(error).__name__}: {error}")
    _add_airflow([row for row, _scored in records], networks)
    # Objects keep a missing whole number missing instead of turning its column into decimals.
    columns = list(dict.fromkeys((*(column.key for column in COLUMNS), *_NAMES)))
    rows = pd.DataFrame([row for row, _scored in records], columns=columns, dtype=object).astype({"holds": bool})
    finished = [run.summary for run in saved if run.summary.get("status") in experiments.run.FINISHED_RUN_STATUSES]
    spent = [item["elapsed_seconds"] if item["runtime_device"]["device_type"] == "cuda" else None for item in finished]
    hours = tuple(None if seconds is None else seconds / 3600.0 for seconds in spent)
    drying = [run for run in runs if run.config["task"] == DRYING and role is None]
    timings = _json_files(drying, lambda run_dir: common.paths.resolve_analysis_root(run_dir) / "tempo", issues)
    plans = _json_files(drying, common.paths.resolve_heating_plans_dir, issues)
    by_label = {label: scored for label, (_row_of, scored) in enumerate(records) if scored is not None}
    return Overview(rows, networks, by_label, studies, hours, timings, plans, tuple(issues))


def best_first(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Return the rows in the order of the plan's rule, from their ``error``, ``seconds`` and ``holds``.

    Within the limit the fastest comes first, and among those less than 10 % slower than it the most accurate; the rule is then
    applied again to the rest. After them stand the rows within the limit without a time, then the others by their error, an infinite
    or missing one last.
    """
    error, seconds = (frame[key].to_numpy(dtype=float) for key in ("error", "seconds"))
    holds = frame["holds"].to_numpy(dtype=bool)
    timed = [int(row) for row in np.argsort(seconds, kind="stable") if holds[row] and np.isfinite(seconds[row])]
    order: list[int] = []
    while timed:
        chosen = min((row for row in timed if row == timed[0] or seconds[row] < _CLOSE * seconds[timed[0]]), key=lambda row: error[row])
        timed.remove(chosen)
        order.append(chosen)
    rest = sorted(set(range(len(frame))) - set(order), key=lambda row: (not holds[row], np.isnan(error[row]), error[row], row))
    return frame.iloc[order + rest]


def plain_rows(overview: Overview, task: str) -> pd.DataFrame:
    """Return the rows of a track networks are chosen by: on validation, without checks and pairs with a flow network, each prediction once."""
    rows = overview.rows
    rows = rows[(rows["task"] == task) & (rows["role"] == _ROLE) & (rows["check"] == "") & rows["flow_run"].isna()]
    return rows.drop_duplicates(["run", "study", *_PREDICTION])


def _seeded(rows: pd.DataFrame, task: str, purpose: Literal["choosing", "comparison"]) -> pd.Series:
    """Return which runs have a seed that the search file of a track names for a purpose: to choose networks or to compare them."""
    return rows["seed"].isin(spaces.load_search_space(task).seeds[purpose])


def _missing(task: str) -> str:
    """Return the sentence that names the command for what the comparison misses."""
    options = " --drying-dataset <drying Dataset>" if task == FLOW else ""
    return f"`{_COMPARE_COMMAND.format(task=task)}{options}` prints the commands that train and score what is missing."


def _comparing_runs(overview: Overview) -> pd.DataFrame:
    """Return the first row of every run of both tracks that compares networks, by run."""
    runs = overview.rows[overview.rows["trial"].isna()].drop_duplicates("run").set_index("run")
    return pd.concat([own[_seeded(own, str(task), "comparison")] for task, own in runs.groupby("task", sort=False)] or [runs])


def _by_comparing_runs(overview: Overview, identity: Mapping[str, Any]) -> bool:
    """Return whether a timing or a set of plans comes from a flow and a drying network whose runs both compare networks."""
    runs = _comparing_runs(overview).index
    return all(identity[run] and identity[run]["effective_config_digest"] in runs for run in ("flow_run", "drying_run"))


def _finished(overview: Overview, task: str) -> pd.DataFrame:
    """Return the plain rows with an error of the runs that compare networks. The seeds that chose a network would flatter it."""
    rows = plain_rows(overview, task)
    rows = rows[rows["trial"].isna() & rows["error"].notna() & _seeded(rows, task, "comparison")]
    _require(rows, f"No {task} network has a validation score at a seed of the comparison yet. {_missing(task)}")
    return rows


def _choosing(overview: Overview, task: str) -> pd.DataFrame:
    """Return the plain rows with an error of the runs by which networks were chosen."""
    rows = plain_rows(overview, task)
    return rows[rows["trial"].isna() & rows["error"].notna() & _seeded(rows, task, "choosing")]


def _by_network(rows: pd.DataFrame) -> pd.DataFrame:
    """Reduce rows to one per network and prediction setting, best first: means over its seeds, their invalid cases together, and every seed."""
    reduced = []
    for _key, group in rows.groupby(["identity", *_PREDICTION], sort=False, dropna=False):
        means = {key: float(group[key].astype(float).mean(skipna=False)) for key in _MEANS}
        shared, invalid = group.iloc[0].to_dict(), group["invalid"]
        every: dict[str, Any] = {"seeds": tuple(group["seed"]), "errors": tuple(group["error"]), "rows": tuple(group.index)}
        every |= {"invalid": int(invalid.sum()) if invalid.notna().all() else None, "holds": means["error"] <= shared["limit"]}
        every["device"] = "; ".join(dict.fromkeys("; ".join(filter(None, group["device"])).split("; "))) or None  # every card of its hours
        every["scored"] = group["seed"][group["error"].notna()].nunique()
        reduced.append(shared | means | every)
    return best_first(pd.DataFrame(reduced, dtype=object))


def _at_best(rows: pd.DataFrame) -> pd.DataFrame:
    """Reduce rows to one per network, best first: at its best prediction setting among those with a score of the most of its seeds."""
    settings = _by_network(rows)
    return settings[settings["scored"] == settings.groupby("identity")["scored"].transform("max")].drop_duplicates("identity")


def _scored_on(overview: Overview, task: str, role: str) -> pd.DataFrame:
    """Return the scores on one role of the runs that compare networks, those with a check included, without pairs with a flow network."""
    rows = overview.rows
    rows = rows[(rows["task"] == task) & (rows["role"] == role) & rows["flow_run"].isna() & rows["trial"].isna() & rows["error"].notna()]
    return rows[_seeded(rows, task, "comparison")].drop_duplicates(["run", *_PREDICTION, "check"])


def _at_settings(rows: pd.DataFrame, networks: pd.DataFrame) -> pd.DataFrame:
    """Return the rows without a check of the given networks, each at the prediction setting it has there."""
    keys = ["identity", *_PREDICTION]
    wanted = set(networks[keys].itertuples(index=False, name=None))
    plain = rows[rows["check"] == ""]
    return plain.loc[[key in wanted for key in plain[keys].itertuples(index=False, name=None)]]


def _undecided(task: str, names: Iterable[str]) -> str:
    """Return the sentence that names what has no score on the second half of the validation and the command that writes it."""
    command = f"python -m src.experiments.cli.cli_score_runs <run> --role {_CONFIRMING}"
    command += " --drying-dataset <drying Dataset>" if task == FLOW else ""
    return (
        f"Without a score on the second half of the validation, which decides here: {'; '.join(names)}. `{command}`, with the grid, model step "
        "and check of its score on the first half, writes it."
    )


def _lacking(first: Iterable[int], second: Iterable[int]) -> str:
    """Return the seeds scored on the first half of the validation alone as an addition to a name, empty where there is none."""
    seeds = sorted({*first} - {*second})
    return f" (seed {', '.join(map(str, seeds))})" if seeds else ""


def _over_cases(overview: Overview, labels: Sequence[Any]) -> dict[str, Any]:
    """Return the mean error with its 95 % interval and mean and median of the final error over the cases, each first averaged over the scores."""
    cases = pd.concat([overview.scored[label].cases for label in labels]).groupby("case_id", sort=False)
    means = cases[["mean", "final"]].mean()
    if len(labels) == 1:  # a score holds its own interval
        low, high = overview.scored[labels[0]].record["values"]["mean_error_interval"]
    else:
        low, high = scores.bootstrap_mean(means["mean"].to_numpy(), cases["material"].first().tolist())[1:]
    error = _range_text(float(means["mean"].mean()), low, high, form=".3g")
    return {"mean_error_range": error, "final_mean": float(means["final"].mean()), "final_median": float(means["final"].median())}


def _with_cases(overview: Overview, rows: pd.DataFrame, labels: Iterable[Sequence[Any]]) -> pd.DataFrame:
    """Return rows with the values of :func:`_over_cases` of the scores that ``labels`` names for each."""
    return rows.join(pd.DataFrame([_over_cases(overview, own) for own in labels], index=rows.index, columns=list(_OVER_CASES)))


def _range_text(mean: float, low: float, high: float, *, form: str) -> str:
    """Return a mean with its range, alone where there is none."""
    return f"{mean:{form}} ({low:{form}} to {high:{form}})" if math.isfinite(low) else f"{mean:{form}}"


def compared_networks(overview: Overview, task: str) -> pd.DataFrame:
    """
    Return the networks trained at several seeds of the comparison on the most cases, each at its best prediction setting, best first.

    Those scored at every seed of the comparison (``complete``) stand before all others, which show an interim state and decide nothing.
    """
    networks = _at_best(_finished(overview, task))
    several = networks[(networks["seeds"].map(len) > 1) & (networks["train_cases"] == networks["train_cases"].max())]
    _require(several, f"No {task} network has a score at more than one seed of the comparison yet. {_missing(task)}")
    several = several.assign(complete=several["scored"] == len(spaces.load_search_space(task).seeds["comparison"]))
    several = several.sort_values("complete", ascending=False, kind="stable")
    return several.assign(label=several["identity"].map(network_labels(overview, several["identity"])))


def all_networks(overview: Overview, task: str, *, by_network: bool = False, holds: bool | None = None, **values: Any) -> pd.DataFrame:
    """
    Return every run and scored trial of a track at each prediction setting, best first, only those with the ``values`` of columns not None.

    All hold to the limit of the track here, a trial too; ``searched`` tells trials from runs. With ``by_network`` a row is a network at its
    best setting after its longest training, with its ``seeds`` and how many of its runs are ``unscored``.
    """
    rows = plain_rows(overview, task)
    rows = rows.assign(limit=LIMITS[task], holds=rows["error"].astype(float) <= LIMITS[task], searched=rows["trial"].notna())
    for key, value in values.items():
        rows = rows if value is None else rows[rows[key] == value]
    if by_network and len(rows):
        length = rows["length"].astype(float)
        rows = rows[length == length.groupby([rows["version"], rows["lr"]]).transform("max")]
        unscored = rows["error"].isna().groupby(rows["identity"]).sum()
        rows = _at_best(rows)
        rows = rows.assign(unscored=rows["identity"].map(unscored))
    rows = rows if holds is None else rows[rows["holds"] == holds]
    _require(rows, f"No finished {task} run matches. `./scripts/slurm_ml.sh train <config>` trains one.")
    return best_first(rows)


def _full_trainings(overview: Overview, task: str) -> dict[Any, str]:
    """
    Return by the label of its row the scored network that trains the trial of a study in full, for every trial that has one.

    The two differ in their length alone, and the longest counts.
    """
    rows, runs = plain_rows(overview, task), _choosing(overview, task)
    trials = rows[rows["trial"].notna()].reset_index()
    pairs = trials.merge(runs, on=["version", "lr"], suffixes=("", "_full")).sort_values("length_full")
    pairs = pairs[pairs["length_full"] > pairs["length"]]
    return dict(zip(pairs["index"], pairs["identity_full"], strict=True))


def _length_factor(name: str, pairs: pd.DataFrame) -> dict[str, Any]:
    """Return the mean factor of pairs, the spread around it and the one that guessing their mean full error leaves, as factors."""
    ratio, own = np.log(pairs["full"] / pairs["short"]), np.log(pairs["full"])
    around, guess = (float(np.exp(values.std())) if len(pairs) >= _MINIMUM_SPREAD else None for values in (ratio, own))
    row = {"Network": name, "Pairs": len(pairs), "Factor full/short": float(np.exp(ratio.mean()))}
    return row | {"Spread around the factor": around, "Spread when guessing the mean": guess}


def _without_partner(overview: Overview, rows: pd.DataFrame) -> str:
    """Name the runs that are ``alone`` in one line: networks, told from those with a partner, by seed, and of a study all trials but the others."""
    runs, trials = rows[rows["trial"].isna()].sort_values("alone", kind="stable"), rows[rows["trial"].notna()]
    labels, names = network_labels(overview, dict.fromkeys(runs["identity"])), []
    for name, own in runs[runs["alone"]].groupby("identity", sort=False):
        names.append(f"{labels[str(name)]} (seed {', '.join(map(str, sorted(set(own['seed']))))})")
    for study, own in trials.groupby("study", sort=False):
        others = ", ".join(map(str, sorted(own["trial"][~own["alone"]])))
        names += [f"all trials of {study}{f' but {others}' if others else ''}"] if own["alone"].any() else []
    return "; ".join(names)


def short_against_full(overview: Overview, task: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Pair the shortest and the longest training of every network at the same prediction setting and validation Dataset.

    Two plain runs pair when they differ in the length alone, a trial pairs with the mean of its full training (:func:`_full_trainings`)
    over the seeds that choose, as it has none of them itself. The table holds for all pairs and per family, which is the index, their
    number, the geometric mean of full over short error (the factor), both as the trainings reached them, the spread around it and that of
    the full errors around their own mean, which guessing that mean leaves, both as factors of one standard deviation. Beside it stand the
    pairs with ``family``, ``short`` and ``full`` error, and the runs in no pair by name.
    """
    rows = plain_rows(overview, task)
    finite = rows[np.isfinite(rows["reached"].astype(float))].sort_values("length", kind="stable")
    runs = finite[finite["trial"].isna()]
    ends = {"short": ("reached", "first"), "full": ("reached", "last"), "short_run": ("run", "first"), "full_run": ("run", "last")}
    networks = runs.groupby(["version", "lr", "seed", *_PREDICTION], sort=False, dropna=False)
    plain = networks.agg(family=("family", "first"), lengths=("length", "nunique"), **ends)
    trials = finite.assign(identity=pd.Series(_full_trainings(overview, task), dtype=object)).dropna(subset="identity").astype({"step": float})
    setting = ["identity", "stride", "step"]
    full = _choosing(overview, task).astype({"reached": float, "step": float}).groupby(setting, sort=False, dropna=False)
    trials = trials.merge(full.agg(reached_full=("reached", "mean"), run_full=("run", tuple)).reset_index(), on=setting)
    trained = trials[["family", "reached", "reached_full", "run", "run_full"]].set_axis(["family", *ends], axis=1)
    trained = trained[np.isfinite(trained["full"])]
    pairs = pd.concat([plain[plain["lengths"] > 1], trained], ignore_index=True).astype({"short": float, "full": float})
    _require(pairs, f"No {task} network has finite errors at two lengths yet. `./scripts/slurm_ml.sh train <config> --length <length>` adds one.")
    table = {"all": _length_factor("All networks", pairs)}
    table |= {str(family): _length_factor(visual_semantics.architecture_label(str(family)), own) for family, own in pairs.groupby("family")}
    rows = rows.assign(alone=~rows["run"].isin([*pairs["short_run"], *pairs["full_run"].explode()]))  # one run, or those of every seed
    return pd.DataFrame(table, dtype=object).T, pairs[["family", "short", "full"]], _without_partner(overview, rows)


def search(overview: Overview, task: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Return one row per study of a track and, per study, its scored trials best first.

    A trial holds its number, the ``error`` expected after a whole training and the ``limit`` of its study, ``seconds`` on the card and
    ``two_core_seconds`` on the processor, prediction setting, ``holds``, ``family`` and its sampled values, named by ``params:<name>``. A
    study has no best trial while every error is infinite.
    """
    table, trials = [], {}
    for study in (study for study in overview.studies if study.task == task):
        family = next((config_naming.model_family(run.config) for run in study.runs.values()), study.name)
        limit = study.summary.error_limit_points
        records = [
            {"trial": trial.number, "error": own.full_error, "seconds": _compared_seconds(own.seconds, own.gpu), "limit": limit}
            | {"two_core_seconds": own.two_core_seconds, "stride": own.stride, "step": own.step_h, "holds": own.full_error <= limit, "family": family}
            | {f"params:{name}": value for name, value in trial.params.items()}
            for trial in study.summary.trials
            if (own := trial.chosen) is not None
        ]
        row = {"Study": study.name, "Trials": len(study.summary.trials), "Limit [points]": limit, "With a prediction": len(records)}
        if records:
            trials[study.name] = ordered = best_first(pd.DataFrame(records, dtype=object))
            row |= {"Within the limit": int(ordered["holds"].sum()), "Share within": float(ordered["holds"].mean())}
            if math.isfinite((best := ordered.iloc[0])["error"]):
                row |= {"Best trial": best["trial"], "Its error [points]": best["error"], "Its seconds per case": best["seconds"]}
        table.append(row)
    _require(trials, f"No {task} study has a trial with a measured prediction yet. `{_STUDY_COMMAND.format(task=task)}` runs one.")
    return pd.DataFrame(table, dtype=object), trials


def _winners(overview: Overview, task: str) -> pd.DataFrame:
    """Return the best network with every seed of the comparison of every family, no row while there is none with a finite error."""
    try:
        networks = compared_networks(overview, task)
    except MissingEvidenceError:
        return overview.rows.iloc[:0]
    return networks[networks["complete"] & np.isfinite(networks["error"].astype(float))].drop_duplicates("family")


def all_trials(overview: Overview, task: str) -> pd.DataFrame:
    """Return the scored trials of every study of a track as :func:`search` does, with their ``study`` and whether their network won (``won``)."""
    trials = pd.concat([rows.assign(study=study) for study, rows in search(overview, task)[1].items()], ignore_index=True)
    identities, partners = set(_winners(overview, task)["identity"]), _full_trainings(overview, task)
    won = overview.rows.loc[[label for label, identity in partners.items() if identity in identities], ["study", "trial"]]
    return trials.assign(won=pd.MultiIndex.from_frame(trials[["study", "trial"]]).isin(list(won.itertuples(index=False, name=None))))


def setting_strengths(trials: pd.DataFrame) -> pd.Series:
    """
    Return how strongly every searched setting of the trials relates to their error, the strongest first, by its ``params:`` name.

    The measure is the share of the spread of the errors' ranks that groups of the setting explain, corrected for their number: 0 is no
    relation, 1 a full one, of whatever form. A name or one of few numbers is a group, more numbers form groups of equal size. A setting
    that never changes is left out.
    """
    ranks, strengths = trials["error"].astype(float).rank(), {}
    for name, values in trials.filter(like="params:").items():
        if (levels := values.map(str).nunique()) == 1:
            continue
        numbers = levels > _VALUE_GROUPS and values.map(pd.api.types.is_number).all()
        groups = (pd.qcut(values.astype(float), _VALUE_GROUPS, labels=False, duplicates="drop") if numbers else values).map(str)
        left = ranks - ranks.groupby(groups).transform("mean")
        strengths[name] = 1.0 - (left**2).sum() / max(len(ranks) - groups.nunique(), 1) / (ranks.var() or 1.0)
    return pd.Series(strengths, dtype=float).sort_values(ascending=False, kind="stable")


def best_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Return the best trials of one study with their sampled values in words."""
    best = trials.head(_BEST_TRIALS)
    shown = shown_table(best, ("trial", "error", "seconds", "two_core_seconds", "stride", "step", "holds"))
    return pd.concat([shown, best.filter(like="params:").rename(columns=words)], axis=1)


def full_training(overview: Overview, task: str) -> dict[str, pd.DataFrame]:
    """
    Return per study its networks below the limit of the short training, the fastest first, with the error of their full training.

    A network without a full training is one the plan has not reached yet; one that was trained in full stands there whatever was expected
    of it. The full error is the mean over the seeds that chose it of the 95 % value at the best prediction setting
    (:func:`_full_trainings` names the partner).
    """
    trials = overview.rows[(overview.rows["task"] == task) & overview.rows["trial"].notna()]
    partners = _full_trainings(overview, task)
    finished = _at_best(_choosing(overview, task)).set_index("identity") if partners else trials
    tables = {}
    for study, group in trials[trials["holds"] | trials.index.isin(list(partners))].groupby("study", sort=False):
        records, named = [], HEADINGS["error"].lower()
        for label, trial in group.sort_values("seconds", key=lambda values: values.astype(float)).iterrows():
            full: Any = finished.loc[partners[label]] if label in partners else {"error": None, "seeds": (), "holds": None}
            errors = {f"Short: {named}": trial["reached"], f"Expected: {named}": trial["error"], f"Full: {named}": full["error"]}
            own = {"Trial": trial["trial"], "Seconds per case": trial["seconds"]}
            records.append({**own, **errors, "Seeds": len(full["seeds"]), "Holds the limit": full["holds"]})
        tables[str(study)] = pd.DataFrame(records, dtype=object)
    _require(tables, f"No {task} study has a trial below its limit yet. `{_STUDY_COMMAND.format(task=task)}` runs one.")
    return tables


def winners(overview: Overview, networks: pd.DataFrame) -> pd.DataFrame:
    """
    Return networks with several seeds as a table: the means over the seeds, every seed's error and what sets a network apart.

    Beside the 95 % value stand the mean error with its interval over the cases and mean and median of the final error.
    """
    records = networks.to_dict("records")
    first = {row["family"]: overview.networks[row["identity"]] for row in reversed(records)}
    each = [", ".join(f"{seed}: {error:.3g}" for seed, error in sorted(zip(row["seeds"], row["errors"], strict=True))) for row in records]
    apart = [", ".join(changed_parts(first[row["family"]], overview.networks[row["identity"]]).values()) for row in records]
    table = shown_table(_with_cases(overview, networks, networks["rows"]), ("label", *_JUDGED, *_OVER_CASES, "seconds", "stride", "step"))
    return table.assign(**{"Error of each seed": each, "Differs from the first of its kind": apart})


def architecture_speeds(overview: Overview, task: str) -> pd.DataFrame:
    """
    Compare the seconds of the winners between architectures, and say whether a ratio is clear beside the luck of the search.

    Every search leaves one winner, that of its family; one that lacks a seed, misses the limit or has no time is not compared. A ratio is
    the geometric mean over the sides, without and with physics loss, that both architectures have. It is clear beyond the larger of two
    factors: two standard errors, after the winners of all searches of the track with the mean effect of the physics loss taken out, and
    the factor simulated searches gave. With a single architecture on both sides chance cannot be estimated, and nothing is clear.
    """
    networks = compared_networks(overview, task)
    won = networks[networks["complete"]].drop_duplicates("family")
    logs = won[won["holds"].astype(bool)].set_index("family")["seconds"].astype(float).map(math.log).to_dict()
    kinds = {family.removeprefix("pi-") for family in won["family"]}
    sides = pd.DataFrame([{kind: logs.get(f"{side}{kind}", math.nan) for kind in sorted(kinds)} for side in ("", "pi-")])
    chance = float(sides.diff().iloc[1].std()) / math.sqrt(2.0)  # of one search; the difference of its two sides has twice its variance
    table = []
    for own, other in (pair for pair in _SPEED_PAIRS if kinds.issuperset(pair)):
        gaps = (sides[own] - sides[other]).dropna()
        needed = max(_SIMULATED_LUCK[task], math.exp(_CLEAR * chance * math.sqrt(2.0 / len(gaps)))) if len(gaps) and chance >= 0.0 else math.nan
        ratio = math.exp(gaps.mean())
        name = f"{visual_semantics.architecture_label(own)} against {visual_semantics.architecture_label(other)}"
        table.append({"Compared": name, "Pairs of winners": len(gaps), "Ratio of the seconds": ratio, "Clear from a factor of": needed})
        table[-1]["Difference"] = "clear" if max(ratio, 1.0 / ratio) > needed else "not clear"
    _require(table, f"The {task} winners of two architectures that are compared by their speed do not exist yet.")
    return pd.DataFrame(table, dtype=object)


def _matrices(rows: pd.DataFrame, down: str, across: str, levels: Sequence[Iterable[Any]]) -> dict[str, pd.DataFrame]:
    """Return error and seconds as matrices over two columns with the given levels; a pair without a row is missing."""
    index, columns = map(list, levels)
    pairs = rows.set_index([down, across])[["error", "seconds"]].astype(float).reindex(pd.MultiIndex.from_product([index, columns]))
    return {key: pd.DataFrame(pairs[key].to_numpy().reshape(len(index), len(columns)), index, columns) for key in ("error", "seconds")}


def flow_drying_pairs(overview: Overview) -> dict[str, pd.DataFrame]:
    """
    Return the chain of every flow network with every drying network on the second half of the validation, both best first.

    ``error`` and ``seconds`` are matrices with a row per flow and a column per drying network of the pairs with a score on either half. A
    cell is the mean over all seeds the search files name for the comparison, from the scores on the second half whose two runs have the same
    seed, each network at the setting that is best in its own scores on the first half. A pair where a seed has no such score or several, or a
    network lacks a seed on the first half, is missing, and ``absent`` holds the ``reason``. ``chosen`` is the first pair within the limit that
    has a time, in at most one row, with the identities (``flow_identity``, ``identity``) and settings.
    """
    runs = _comparing_runs(overview)
    rows = overview.rows[overview.rows["run"].isin(runs.index) & overview.rows["flow_run"].isin(runs.index) & (overview.rows["check"] == "")]
    rows = rows[rows["role"].isin([_ROLE, _CONFIRMING])]
    confirmed = rows[rows["role"] == _CONFIRMING]
    _require(confirmed, f"No pair of networks is scored on the second half of the validation yet. `{PAIR_COMMAND}` writes it.")
    rows = rows.assign(flow_identity=rows["flow_run"].map(runs["identity"]), flow_seed=rows["flow_run"].map(runs["seed"]))
    seeds = sorted({seed for task in (FLOW, DRYING) for seed in spaces.load_search_space(task).seeds["comparison"]})
    flow_best, best = (_at_best(_finished(overview, task)).set_index("identity") for task in (FLOW, DRYING))
    reduced, absent = [], []
    for (flow, drying), scored in rows.groupby(["flow_identity", "identity"], sort=False):
        setting = [flow_best["stride"].get(flow), *(best[key].get(drying) for key in _PREDICTION)]
        own = scored[(scored["role"] == _CONFIRMING) & (scored["seed"] == scored["flow_seed"])]
        own = own[(own[["flow_stride", *_PREDICTION]] == setting).all(axis=1)]
        found, first = Counter(own["seed"]), {*flow_best["seeds"].get(flow, ())} & {*best["seeds"].get(drying, ())}
        faults = {"no first-half score": [seed for seed in seeds if seed not in first]}
        faults |= {"no score": [seed for seed in seeds if not found[seed]], "several scores": [seed for seed in seeds if found[seed] > 1]}
        if reason := " and ".join(f"{name} of seed {', '.join(map(str, of))}" for name, of in faults.items() if of):
            absent.append({"flow_identity": flow, "identity": drying, "reason": reason})
        else:
            reduced.append(_by_network(own))
    pairs = best_first(pd.concat(reduced, ignore_index=True)) if reduced else rows.iloc[:0]
    left = pd.DataFrame(absent, columns=["flow_identity", "identity", "reason"])
    flows, dryings = (network_labels(overview, dict.fromkeys([*pairs[key], *left[key]])) for key in ("flow_identity", "identity"))
    pairs, left = (frame.assign(flow=frame["flow_identity"].map(flows), drying=frame["identity"].map(dryings)) for frame in (pairs, left))
    chosen = pairs[pairs["holds"].astype(bool) & np.isfinite(pairs["seconds"].astype(float))].head(1)
    return _matrices(pairs, "flow", "drying", (flows.values(), dryings.values())) | {"chosen": chosen, "absent": left}


def _has_logarithm(errors: pd.Series) -> pd.Series:
    """Return which errors are above zero and finite."""
    return errors.astype(float).between(0.0, math.inf, inclusive="neither")


def _pairs(own: pd.DataFrame, reference: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Return the seeds for which both have a finite error, and every other seed by name with the reason.

    A row has the error and the number of invalid cases of both: ``own``, ``reference``, ``own_invalid`` and ``reference_invalid``.
    """
    named = (("own", own), ("reference", reference))
    sides = {name: rows.drop_duplicates("seed").set_index("seed")[["error", "invalid"]].astype(float) for name, rows in named}
    both = pd.concat({name: rows["error"] for name, rows in sides.items()}, axis=1).sort_index()
    paired = _has_logarithm(both["own"]) & _has_logarithm(both["reference"])
    reasons = np.select([both["reference"].isna(), both["own"].isna()], ["no reference", "only the reference"], "error zero or infinite")
    left = "; ".join(f"{seed}: {reason}" for seed, reason, pair in zip(both.index, reasons, paired.tolist(), strict=True) if not pair)
    return both.assign(**{f"{name}_invalid": rows["invalid"] for name, rows in sides.items()}).loc[paired], left


def _seed_variance(rows: pd.DataFrame) -> float:
    """Return the variance of the logarithm of the error between the seeds of one network, pooled over all in the rows; NaN without a repeated one."""
    finite = rows[_has_logarithm(rows["error"])]
    logs, networks = finite["error"].astype(float).map(math.log), finite["identity"]
    freedom = len(logs) - networks.nunique()
    return float(((logs - logs.groupby(networks).transform("mean")) ** 2).sum() / freedom) if freedom else math.nan


def _predicted_otherwise(row: Mapping[Any, Any], best: Mapping[Any, Any]) -> dict[str, str]:
    """Return by part what a score has where its model step, grid or check is not that of the best prediction."""
    others = (("model steps", "step"), ("grids", "stride"))
    parts = {part: _change(part, best[key], row[key], verb="predicted") for part, key in others if row[key] != best[key]}
    for name in filter(None, row["check"].split(", ")):
        erased = name.startswith("reset-")
        parts["memory" if erased else name] = f"memory erased every {name.removeprefix('reset-')} h" if erased else name
    return parts


def part_effects(overview: Overview, task: str, reference: str) -> pd.DataFrame:
    """
    Compare a reference network (its ``identity``) with every variant of it, run by run at equal seeds on the second half of the validation.

    A variant is the same network predicted in one other way, or another network at the prediction setting of the reference, the best on the
    first half. It differs in one part, or in several that each are the single change of another variant compared here. Training length and
    number of cases are not among the parts, as each has its own question.

    A row has the ``part`` or parts, in words what ``differs``, the ``ratios`` of the errors by seed, their geometric mean ``ratio`` with its
    ``standard_error`` as a share, the range of two standard errors ``low`` to ``high``, whether the effect is ``clear``, the ``unpaired``
    seeds, the mean numbers of invalid cases per paired run (``reference_invalid``, ``invalid``) and the variant's ``mean_error_range``. The
    standard error comes from the spread between the seeds of every repeated network of the track. ``attrs["undecided"]`` names the scores
    that only the first half has, by variant and seed, empty if there is none.
    """
    chosen = _at_best(_finished(overview, task)).set_index("identity", drop=False)
    (best,), deciding = chosen.loc[[reference]].to_dict("records"), _scored_on(overview, task, _CONFIRMING)
    own = _at_settings(deciding, chosen.loc[[reference]])
    setting = f"grid stride {best['stride']}" + (f" with {best['step']:g} h steps" if task == DRYING else "")
    named = f"the reference {visual_semantics.architecture_label(best['family'])}, predicted on {setting}{_lacking(best['seeds'], own['seed'])}"
    rows = pd.concat([_scored_on(overview, task, _ROLE), deciding])
    variants: list[tuple[dict[str, str], bool, pd.DataFrame]] = []  # parts, whether it was trained otherwise, and its scores on both halves
    for _key, group in rows[rows["dataset"] == best["dataset"]].groupby(["identity", *_PREDICTION, "check"], sort=False, dropna=False):
        row = group.iloc[0].to_dict()
        parts, predicted = changed_parts(overview.networks[reference], overview.networks[row["identity"]]), _predicted_otherwise(row, best)
        if not (parts and predicted) and not parts.keys() & _OWN_QUESTION:
            variants.append((parts or predicted, bool(parts), group))
    alone = [
        (text, part, _CONFIRMING in set(own["role"]))
        for parts, trained, own in variants
        if trained and len(parts) == 1
        for part, text in parts.items()
    ]
    tried, single = {text for text, _part, _decided in alone}, {text: part for text, part, decided in alone if decided}
    shown = [(parts, both) for parts, trained, both in variants if len(parts) == 1 or (trained and tried >= {*parts.values()})]
    lacking = [(parts, _lacking(both["seed"], both.loc[both["role"] == _CONFIRMING, "seed"])) for parts, both in shown]
    left = [named] if _lacking(best["seeds"], own["seed"]) else []
    left += [", ".join(parts.values()) + seeds for parts, seeds in lacking if seeds]
    undecided = _undecided(task, left) if left else ""
    _require(own, undecided)
    variance, effects = _seed_variance(_at_settings(deciding, chosen)), []
    for parts, both in shown:
        scored = both[both["role"] == _CONFIRMING]
        if not len(scored) or (len(parts) > 1 and not single.keys() >= {*parts.values()}):
            continue
        pairs, unpaired = _pairs(scored, own)
        logs = np.log(pairs["own"] / pairs["reference"])
        mean, spread = float(logs.mean()), math.sqrt(2.0 * variance / len(logs)) if len(logs) else math.nan
        verdict = "not clear" if not abs(mean) > _CLEAR * spread else "worse" if mean > 0.0 else "better"
        name = "all parts together" if len(parts) > 1 and parts.keys() >= {*single.values()} else " + ".join(parts)
        effect = {"part": name, "differs": ", ".join(parts.values()), "pairs": len(logs), "ratio": math.exp(mean), "standard_error": spread}
        effect |= {"ratios": tuple(np.exp(logs)), "low": math.exp(mean - _CLEAR * spread), "high": math.exp(mean + _CLEAR * spread)}
        effect |= {"reference_invalid": pairs["reference_invalid"].mean(), "invalid": pairs["own_invalid"].mean()}
        effect |= {"mean_error_range": _over_cases(overview, scored.index.tolist())["mean_error_range"]}
        effects.append(effect | {"clear": {0: "no pair", 1: "one pair"}.get(len(logs), verdict), "unpaired": unpaired})
    missing = f"No scored {task} network differs from the reference in one part alone yet. `./scripts/slurm_ml.sh train <config> --seed <seed>` "
    missing += "trains one with that change, at the same seeds."
    _require(effects, undecided or missing)
    table = pd.DataFrame(effects).sort_values(["part", "ratio"], ignore_index=True)
    table.attrs["undecided"] = undecided
    return table


def training_cases(overview: Overview, task: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return the error over the number of training cases, of each architecture for its network with the most numbers.

    Errors are those on the second half of the validation, at the prediction setting that is best on the first half. The table holds per
    network and number the means over the seeds; its ``attrs["undecided"]`` names the scores that only the first half has, by number and
    seed, empty if there is none. The frame has a row per ``material``, ``ALL_MATERIALS`` among them,
    family (``group``) and number of cases per material (``x``), with the error of every seed (``values``) and their mean (``centre``).
    """
    rows = _finished(overview, task)
    rows = rows.assign(curve=[_digest(overview.networks[identity].settings, (_SUBSET,)) for identity in rows["identity"]])
    rows = rows.assign(numbers=rows.groupby("curve")["train_cases"].transform("nunique"))
    most = rows[rows["numbers"] > 1].sort_values("numbers", ascending=False, kind="stable").drop_duplicates("family")
    commands = "`data.train_subset` in a config sets the number, `./scripts/slurm_ml.sh train <config> --seed <seed>` trains it, and "
    commands += "`./scripts/slurm_ml.sh score <run> --role validation` scores it."
    _require(most, f"No {task} network has scores at several numbers of training cases yet. {commands}")
    chosen = _at_best(rows[rows["curve"].isin(most["curve"])]).sort_values(["family", "train_cases"])
    decided = _at_settings(_scored_on(overview, task, _CONFIRMING), chosen)
    names = [
        f"{visual_semantics.architecture_label(row['family'])} with {row['train_cases']} Train cases{lacking}"
        for row in chosen.to_dict("records")
        if (lacking := _lacking(row["seeds"], decided.loc[decided["identity"] == row["identity"], "seed"]))
    ]
    undecided = _undecided(task, names) if names else ""
    _require(decided, undecided)
    best = _by_network(decided).sort_values(["family", "train_cases"])
    means = []
    for row in best.to_dict("records"):
        seeds = [overview.scored[label].record["materials"] for label in row["rows"]]
        errors = {ALL_MATERIALS: row["errors"], **{name: tuple(materials[name]["final_q95"] for materials in seeds) for name in seeds[0]}}
        place = {"group": row["family"], "x": round(row["train_cases"] / len(seeds[0]))}
        means += [{"material": name, "values": values, "centre": float(np.mean(values)), **place} for name, values in errors.items()]
    table = shown_table(best.assign(label=best["family"].map(visual_semantics.architecture_label)), ("label", "train_cases", "seeds", *_JUDGED))
    table.attrs["undecided"] = undecided
    return table, pd.DataFrame(means)


def errors_over_hours(overview: Overview, networks: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Return the error at every full hour over the cases and seeds of each given network of :func:`compared_networks`, by its name.

    A frame has the ``hour``, the 95 % value (``q95``) and ``median`` of |e(h)| over the cases COMSOL still dries at that hour and
    their number ``running``, counted once for all seeds. It ends where fewer than five cases still dry.
    """
    curves = {}
    for network in networks.to_dict("records"):
        courses = [course for label in network["rows"] for course in overview.scored[label].hourly.values()]
        hours = np.arange(1.0, max(int(course[0, -1]) for course in courses) + 1)
        errors = pd.DataFrame([np.interp(hours, course[0], course[1], right=np.nan) for course in courses], columns=hours)
        running = errors.notna().sum() // len(network["rows"])
        q95 = [scores.case_quantile(errors[hour].dropna()) for hour in hours]
        frame = pd.DataFrame({"hour": hours, "q95": q95, "median": errors.median().to_numpy(), "running": running.to_numpy()})
        curves[network["label"]] = frame[frame["running"] >= _FEWEST_CASES]
    return curves


def trained_on_predicted_on(overview: Overview, task: str) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Return per family error and seconds on every predicted grid (a column) of networks named with the grids they trained on (a row).

    These are its winner, the mean over the seeds, and the common start trials of its studies that never trained on the full grid. All cells
    of a row are one network at one model step, that of its best prediction, and its seeds; every error is the 95 % value. A start trial that
    ended without an error has no value in any cell and its end in the name.
    """
    cells: list[tuple[Any, ...]] = []
    for best in _winners(overview, task).to_dict("records"):
        name, rows = f"Winner, trained on {best['grids']}", _finished(overview, task)
        rows = rows[(rows["identity"] == best["identity"]) & (rows["dataset"] == best["dataset"]) & rows["step"].isin([best["step"]])]
        own_seeds = [own for own in _by_network(rows).to_dict("records") if sorted(own["seeds"]) == sorted(best["seeds"])]
        cells += [(best["family"], name, own["stride"], own["error"], own["seconds"]) for own in own_seeds]
    for study in (study for study in overview.studies if study.task == task):
        family = f"{'pi-' if study.summary.identity['physics_loss'] else ''}{study.summary.identity['architecture']}"
        for trial in (trial for trial in study.summary.trials if trial.start):
            run, chosen = study.runs.get(trial.run_name or ""), trial.chosen
            shares = _drawn_grid_shares(trial.params) if run is None else _grid_shares(run.config)  # one without room can have left no run
            if not shares or 1 in shares or (chosen is None and trial.status not in _NO_RESULT):
                continue
            name = f"Trial {trial.number} of {study.name}, trained on {_shares_text(shares)}"
            if chosen is None:
                cells.append((family, f"{name}: {words(trial.status)}", None, None, None))
                continue
            alike = [own for own in trial.predictions if own.step_h == chosen.step_h]
            cells += [(family, name, own.stride, own.final_q95, _compared_seconds(own.seconds, own.gpu)) for own in alike]
    missing = f"No {task} network has a finite error at several seeds yet, nor is there a scored start trial trained on coarser grids alone."
    _require(cells, f"{missing} {_missing(task)}")
    table = pd.DataFrame(cells, columns=["family", "network", "stride", "error", "seconds"])
    return {
        str(family): _matrices(own, "network", "stride", (dict.fromkeys(own["network"]), sorted(set(own["stride"].dropna())) or [1]))
        for family, own in table.groupby("family", sort=False)
    }


def _case_seconds(point: Mapping[str, Any] | None) -> dict[str, float]:
    """Return the median seconds of every timed case of a timing point, none without a point."""
    return {case["case_id"]: float(np.median(case["seconds"])) for case in (point["cases"] if point else ()) if case["seconds"]}


def pay_off(overview: Overview) -> pd.DataFrame:
    """
    Return from how many cases on the best pair of networks pays against COMSOL coarse and the project's own solver, per role timed.

    The number is (work before) / (time per case of the opponent - time per case of the networks), an hour on one GPU counting as one on a
    whole node; it is missing where the networks are not faster. The work is the data and either the training of the timed pair, one seed
    each, or every finished training of both tracks, missing as soon as one of them has no recorded hours. A row speaks of one timed pair of
    runs, opponents timed by the same code, and one kind of node the own solver was timed on: two cores of COMSOL and the core hours of the
    data count by their share of its cores, and without one they are missing. A pair of the seeds that chose it does not count. Both sides
    have their fastest setting within the limit on validation, on a held-out role whatever its finite error, and the mean seconds of the
    cases that are timed on both. A held-out role chooses nothing, so an opponent timed there with several settings is missing.
    """
    chosen = flow_drying_pairs(overview)["chosen"]
    _require(chosen, "No pair of networks holds the limit with a time on the second half of the validation yet, so none can pay.")
    pair, runs = chosen.iloc[0], _comparing_runs(overview)
    wanted = [pair[key] for key in ("flow_identity", "identity", "flow_stride", "stride", "step")]
    hours, table = overview.training_hours, []
    known = [spent for spent in hours if spent is not None]
    unknown = len(hours) - len(known)
    everything = None if unknown else math.fsum(known)
    for timing in overview.timings.values():
        identity, upfront = timing["identity"], timing["upfront"]
        if identity["method"] != "networks" or identity["flow_run"] is None or _GPU not in (identity["gpu"] or ""):
            continue
        timed = runs.reindex([identity[run]["effective_config_digest"] for run in ("flow_run", "drying_run")])
        if timed["identity"].tolist() != wanted[:2]:
            continue
        own = [overview.networks[name].settings["data.spatial_stride"] for name in wanted[:2]]
        grids = [identity["setting"][key] or stride for key, stride in zip(("flow_stride", "stride"), own, strict=True)]
        if [*grids, identity["setting"]["step_h"]] != wanted[2:]:
            continue
        others = [other for other in overview.timings.values() if all(other["identity"][key] == identity[key] for key in ("role", "cases", "code"))]
        coarse = [point for other in others for point in other["points"] if point["method"] == "COMSOL coarse"]
        nodes: dict[tuple[float, str | None], list[Any]] = {}  # timing points of the own solver by cores and processor
        for other in (other for other in others if other["identity"]["resource"] == "node"):
            nodes.setdefault((other["hardware"]["cores"], other["identity"]["cpu_model"]), []).extend(other["points"])
        bound, trained = CHAIN_LIMIT if identity["role"] == _ROLE else _FINITE, upfront["training_card_hours"]
        named = {"Role": display_labels.token_display_label(identity["role"]), "Seed": " and ".join(map(str, dict.fromkeys(timed["seed"])))}
        for (cores, processor), solved in (nodes or {(math.nan, None): []}).items():
            data = upfront["generation_core_hours"] / cores
            for against, points, share in (("COMSOL coarse", coarse, 2.0 / cores), (_METHODS["solver"], solved, 1.0)):
                several = identity["role"] != _ROLE and len({point["setting"] for point in points}) > 1  # no choice on a held-out role
                ours, theirs = (chain_tempo.fastest_within(side, bound) for side in (timing["points"], [] if several else points))
                both = pd.DataFrame({"own": _case_seconds(ours), "other": _case_seconds(theirs)}, dtype=float).dropna()
                spent, replaced = both["own"].mean(), both["other"].mean() * share
                saved = (replaced - spent) / 3600.0
                row = named | {"Against": against, "Opponent setting": theirs and theirs["setting"], "Paired cases": len(both)}
                for label, work in (("the pair", trained), ("all trainings", everything)):
                    row[f"Pays from case, {label}"] = math.ceil((data + work) / saved) if work is not None and saved > 0.0 else None
                row |= {"Networks [GPU s per case]": spent, "Opponent [node s per case]": replaced, "Times faster": replaced / spent}
                row |= {"Data [node h]": data, "Training of the pair [GPU h]": trained, "All trainings [GPU h]": everything}
                row |= {"Trainings without hours": unknown}
                table.append(row | {"Cores of the node": cores, "Processor of the node": processor})
    command = "python -m src.experiments.cli.cli_chain_tempo networks <drying run> --flow-run <flow run> --resource gpu"
    _require(table, f"The best pair ({pair['flow']} with {pair['drying']}) is not timed on an {_GPU} yet. `{command}` measures it.")
    return pd.DataFrame(table, dtype=object)


def chain_methods(overview: Overview) -> pd.DataFrame:
    """
    Return every timed setting of every method of the chain, best first, with its role, error, share within the limit and seconds.

    Networks stand there as a pair of runs that compare networks, not with COMSOL's airflow.

    ``kind`` is networks, own solver or COMSOL; ``name`` also tells COMSOL's settings apart, and the ``hardware`` where a method has several
    or its ``machine`` is named: another card than the compared one, or a processor or node size beside others. A setting is ``eligible`` as
    the best of its method when it has a time and holds the limit, on a held-out role, which chooses nothing, with any finite error and as
    the only setting of its method; the networks have one where all their timings there are of one pair of networks at one grid and step.
    ``method`` is the name without hardware, ``resource`` that of the timing, ``evidence`` its cases and code, ``timed`` the seconds of every
    timed case and ``process_seconds`` the time of COMSOL's whole process per case.
    """
    records, runs = [], _comparing_runs(overview)["identity"]
    for measurement in overview.timings.values():
        identity, kind = measurement["identity"], _METHODS[measurement["identity"]["method"]]
        if identity["method"] == "networks" and not _by_comparing_runs(overview, identity):
            continue
        card, processor, bound = identity["gpu"], identity["cpu_model"], CHAIN_LIMIT if identity["role"] == _ROLE else _FINITE
        machine = card or (processor and f"{measurement['hardware']['cores']} cores of {processor}")  # None for COMSOL, which does not record it
        hardware = machine if card and _GPU not in card else _HARDWARE[identity["resource"]]
        place = {"kind": kind, "role": display_labels.token_display_label(identity["role"]), "machine": machine, "hardware": hardware}
        for point in measurement["points"]:
            error, share, invalid = (point["values"][key] for key in ("final_q95", "share_within", "invalid_cases"))
            method = point["method"] if kind == "COMSOL" else kind
            records.append(place | {"name": method, "method": method, "resource": identity["resource"], "setting": point["setting"]})
            records[-1] |= {"evidence": json.dumps([identity["cases"], identity["code"]], sort_keys=True), "timed": _case_seconds(point)}
            records[-1] |= {"process_seconds": point.get("process_seconds_per_case")}  # COMSOL alone has a process of its own per case
            records[-1] |= {"choice": point["setting"]}
            if identity["method"] == "networks":  # their points differ in the batch alone, which changes no error
                pair = [runs[identity[run]["effective_config_digest"]] for run in ("flow_run", "drying_run")]
                records[-1] |= {"choice": json.dumps([pair, identity["setting"]], sort_keys=True)}
            records[-1] |= {"error": error, "holds": error <= CHAIN_LIMIT, "share": share, "invalid": invalid}
            records[-1] |= {"seconds": point["seconds_per_case"], "eligible": error <= bound and point["seconds_per_case"] is not None}
    command = "python -m src.experiments.cli.cli_chain_tempo networks <drying run> --flow-run <flow run>"
    _require(records, f"The chain is not timed at a seed of the comparison yet. `{command}` measures it.")
    rows = pd.DataFrame(records, dtype=object)
    several = rows["machine"].notna() & (rows.groupby("hardware")["machine"].transform("nunique") > 1)
    rows["hardware"] = rows["hardware"].mask(several, rows["machine"])
    choices = rows.groupby(["role", "name", "hardware"])["choice"].transform("nunique")
    rows["eligible"] &= (rows["role"] == display_labels.token_display_label(_ROLE)) | (choices == 1)
    named = (rows["hardware"] == rows["machine"]) | (rows.groupby("name")["hardware"].transform("nunique") > 1)
    return best_first(rows.assign(name=rows["name"].mask(named, rows["name"] + " (" + rows["hardware"] + ")")))


def one_case_and_many(rows: pd.DataFrame) -> pd.DataFrame:
    """
    Return per method its seconds for one case alone and per case of many, from the rows of :func:`chain_methods` on one role.

    One case runs alone on two cores. Many run on the best hardware of a method, the networks on the compared card and the own solver on a
    whole node. Each time is that of the fastest eligible setting there, missing where none is timed. Beside it stands its ratio to that of
    the networks over the cases timed on both, missing between other cases, other code or two different processors. A time that has such a
    ratio goes before a faster one without.
    """

    def fastest(method: str, resource: str | None, networks: Mapping[str, Any]) -> dict[str, Any]:
        own = rows[rows["eligible"].astype(bool) & (rows["method"] == method) & (rows["resource"] == resource)]
        own = own[own["machine"].str.contains(_GPU, regex=False).astype(bool)] if resource == "gpu" else own
        other, elsewhere = own["evidence"] != networks.get("evidence"), own["machine"].notna() & (own["machine"] != networks.get("machine"))
        own = own.assign(other=other, elsewhere=elsewhere, seconds=own["seconds"].astype(float))
        records: list[Any] = own.sort_values(["other", "elsewhere", "seconds"], kind="stable").to_dict("records")
        return records[0] if records else {}

    def times(own: Mapping[str, Any], networks: Mapping[str, Any]) -> float | None:
        if not own or not networks or own["evidence"] != networks["evidence"]:
            return None
        both = pd.DataFrame({"own": own["timed"], "networks": networks["timed"]}, dtype=float).dropna()
        return both["own"].mean() / both["networks"].mean() if len(both) else None

    alone, crowd = (fastest(_METHODS["networks"], resource, {}) for resource in ("two_cores", "gpu"))
    table = []
    for method, best_hardware in ((_METHODS["networks"], "gpu"), (_METHODS["solver"], "node"), ("COMSOL coarse", None), ("COMSOL fine", None)):
        one, many = fastest(method, "two_cores", alone), fastest(method, best_hardware, crowd)
        comparable = one.get("machine") in {None, alone.get("machine")}  # COMSOL's processor is not recorded
        row = {"Method": method, "One case alone on 2 cores [s]": one.get("seconds"), "Many cases, per case [s]": many.get("seconds")}
        row |= {"One case: times the networks": times(one, alone) if comparable else None, "Many cases: times the networks": times(many, crowd)}
        row |= {"Whole process of one case, start and files included [s]": one.get("process_seconds")}
        table.append(row | {"Setting for one case": one.get("setting"), "Setting for many cases": many.get("setting")})
    return pd.DataFrame(table, dtype=object)


def held_out_scores(overview: Overview) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return the verdicts on the held-out roles and every score behind them, each with its airflow, setting and check.

    A verdict is the mean over the scores of a network at all seeds of the comparison, in a pair those whose two runs have the same seed. It
    holds when the mean share of the cases within 0.5 points reaches 95 %. A network that lacks a seed has none. The project's own solver
    stands beside a single score that has it.
    """
    rows = overview.rows[~overview.rows["role"].isin([_ROLE, _CONFIRMING])]
    _require(rows, "No held-out role is scored yet. `python -m src.experiments.cli.cli_score_runs <run> --role id_test --with-solver` writes it.")
    rows = best_first(rows).sort_values(["task", "role"], kind="stable")
    labels = {name: label for _task, group in rows.groupby("task") for name, label in network_labels(overview, group["identity"]).items()}
    runs = overview.rows.drop_duplicates("run").set_index("run")
    flows = {run: runs.loc[run] for run in rows["flow_run"].dropna() if run in runs.index}
    names = network_labels(overview, dict.fromkeys(flow["identity"] for flow in flows.values()))
    airflow = [names[flows[run]["identity"]] if run in flows else "COMSOL" if run is None else "another network" for run in rows["flow_run"]]
    grids = ["" if stride is None else f", grid {stride}" for stride in rows["flow_stride"]]
    named = np.where(rows["task"] == FLOW, "own", [name + grid for name, grid in zip(airflow, grids, strict=True)])
    rows = rows.assign(label=rows["identity"].map(labels), airflow=named)

    def shown(own: pd.DataFrame, labels: Iterable[Sequence[Any]], first: Sequence[str], last: Sequence[str]) -> pd.DataFrame:
        keys = ("label", *first, "stride", "step", "error", *last, *_OVER_CASES, "seconds")
        table = shown_table(_with_cases(overview, own, labels), keys)
        table.insert(0, "Track", own["task"].map(TRACKS))
        table.insert(1, "Role", own["role"].map(display_labels.token_display_label))
        table.insert(2, "Airflow", own["airflow"])
        if (own["check"] != "").any():
            table.insert(3, "Check", own["check"])
        return table

    same_seed = [run is None or (run in flows and flows[run]["seed"] == seed) for run, seed in zip(rows["flow_run"], rows["seed"], strict=True)]
    means = []
    setting = ["task", "role", "airflow", "check", "identity", *_PREDICTION]
    once = rows[same_seed].drop_duplicates(["run", *setting])  # a score with the own solver can stand beside a plain one
    for _key, group in once.groupby(setting, sort=False, dropna=False):
        if sorted(group["seed"]) == sorted(spaces.load_search_space(str(group["task"].iloc[0])).seeds["comparison"]):
            (mean,) = _by_network(group).to_dict("records")
            means.append(mean | {"reaches": round(mean["share"], 9) >= scores.CASE_QUANTILE})  # the mean of equal shares can round off
    verdicts = pd.DataFrame(means, dtype=object)
    if means:
        verdicts = best_first(verdicts).sort_values(["task", "role"], kind="stable")
        verdicts = shown(verdicts, verdicts["rows"], (), ("share", "reaches", "invalid"))
    table = shown(rows, [[label] for label in rows.index], ("seed",), ("share", "invalid"))
    for index in rows.index:
        own = overview.scored[index].cases.filter(regex="^solver_").rename(columns=lambda name: name.removeprefix("solver_"))
        if len(own.columns):
            solver = scores.summarize_cases(own)
            table.loc[index, "Own solver: 95 % error"] = solver["final_q95"]
            table.loc[index, "Own solver: share within 0.5"] = solver["share_within"]
            table.loc[index, "Own solver: invalid cases"] = solver["invalid_cases"]
    return verdicts, table


def _charged(load: Mapping[str, Any], method: str) -> float:
    """Return the energy a method pays for one load: one that breaks a limit pays that of the constant plan."""
    run = load["methods"][method]
    return float((run if run["meets_limits"] else load["methods"]["constant_10K"])["energy_kwh"])


def _plans_name(path: Path, plans: Mapping[str, Any], taken: Container[str]) -> str:
    """Return role and settings of a plan file in words, with the digest of its file where the name is taken."""
    settings, role = plans["settings"], display_labels.token_display_label(plans["role"])
    weather = "weather known" if settings["weather"] == "known" else f"every {settings['interval_h']:g} h"
    reserves = ", ".join(f"{method} {100 * share:g} %" for method, share in sorted(settings["reserve"].items()))
    name = f"{role} · {weather} · {settings['drafts']} drafts · reserve {reserves}"
    return name if name not in taken else f"{name} ({path.stem.removeprefix('plans-')})"


def _plan_savings(plans: Mapping[str, Any], judged: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return per method that chose the plans its row of the table, and per method and days allowed its savings in percent, from the judged loads."""
    records, rows = [], []
    for method, label in (("network", _METHODS["networks"]), ("solver", _METHODS["solver"])):
        if method not in judged["violated"]:
            continue
        row = {"Chosen by": label, "Loads": len(judged["loads"]), "Feasible": judged["feasible"]}
        for plan, other in (("fixed plan", "fixed"), ("constant 10 K", "constant_10K")):
            saving = judged["savings"].get(f"{method}_against_{other}")  # none without a feasible load
            numbers = [100.0 * saving["all"][key] for key in ("mean", "low", "high")] if saving else None
            row[f"Saving against {plan} [%]"] = numbers and _range_text(*numbers, form=".1f")
        row |= {"Violated": judged["violated"][method], "Planning seconds per load": plans["seconds"][method] / len(plans["loads"])}
        row["Planned on"] = plans["hardware"]["network"] if method == "network" else f"{plans['hardware']['solver_processes']} processes"
        share = judged["share_of_solver"] if method == "network" else None
        row["Share of the own solver's saving (reference) [%]"] = None if share is None else 100.0 * share
        records.append(row)
        for deadline in sorted({load["deadline_h"] for load in judged["loads"] if load["feasible"]}):
            loads = [load for load in judged["loads"] if load["feasible"] and load["deadline_h"] == deadline]
            values = tuple(100.0 * (1.0 - _charged(load, method) / _charged(load, "fixed")) for load in loads)
            saving = judged["savings"][f"{method}_against_fixed"][f"{deadline:g}"]
            places = {place: 100.0 * saving[key] for place, key in (("centre", "mean"), ("low", "low"), ("high", "high"))}
            rows.append({"group": label, "strong": method == "network", "x": deadline / 24.0, "values": values, **places})
    return records, rows


def heating_by_days(overview: Overview) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Return what the heating plans save when all loads have the same number of days, judged by the project's own solver alone.

    These plans come from runs that compare networks and were made with one deadline for every load (``plan --deadline-h``), which COMSOL
    does not judge. Files belong together when nothing but the deadline tells them apart. Table and frames are those of
    :func:`heating_savings`, a row per number of ``Days allowed``, without an outcome.
    """
    together: dict[str, list[tuple[float, Path, Mapping[str, Any]]]] = {}
    for path, plans in overview.plans.items():
        deadlines = {load["deadline_h"] for load in plans["loads"]}
        if "settings" not in plans or len(deadlines) != 1 or not _by_comparing_runs(overview, plans["identity"]):  # a verdict has no settings
            continue
        alike = {name: value for name, value in plans["identity"].items() if name != "deadlines_h"}
        key = json.dumps([plans["role"], plans["settings"], alike, sorted(load["case_id"] for load in plans["loads"])], sort_keys=True)
        together.setdefault(key, []).append((*deadlines, path, plans))
    table: list[dict[str, Any]] = []
    frames: dict[str, pd.DataFrame] = {}
    for files in together.values():
        name, rows = _plans_name(*files[0][1:], frames), []
        for deadline, _path, plans in sorted(files, key=lambda own: own[0]):
            loads = heating_plans.checked_loads(plans)
            for load in loads:
                runs = load["methods"].items()
                load["methods"] = {who: run | {"meets_limits": meets_limits(run["time_h"], run["mould_share"], deadline)} for who, run in runs}
            records, own_rows = _plan_savings(plans, {"loads": loads, **heating_plans.compare_loads(loads)})
            table += [{"Plans": name, "Days allowed": deadline / 24.0, **record} for record in records]
            rows += own_rows
        frames[name] = pd.DataFrame(rows, columns=["group", "strong", "x", "values", "centre", "low", "high"])
    command = "python -m src.experiments.cli.cli_heating_plans plan <drying run> <flow run> --role <role> --deadline-h 72"
    _require(
        table,
        f"No heating plans of a pair at a seed of the comparison give all loads the same number of days yet. `{command}` makes them for 3 days.",
    )
    return pd.DataFrame(table, dtype=object), frames


def heating_savings(overview: Overview) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Return what the chosen heating plans of the runs that compare networks save, from COMSOL's verdicts, those of the ID test first.

    The table has a row per verdict and method that chooses plans, with its mean savings and their range of two standard errors, violations
    and planning seconds per load, that of the networks also the share of the solver's saving, which is a reference and no upper bound. A
    frame has the savings against the fixed plan of one verdict in percent, a row per method (``group``) and days allowed (``x``): the
    mean (``centre``) with its range ``low`` to ``high`` and that of every feasible load (``values``).
    """
    table: list[dict[str, Any]] = []
    deadlines: dict[str, pd.DataFrame] = {}
    for path, plans in sorted(overview.plans.items(), key=lambda item: item[1].get("role") != "id_test"):
        verdict = overview.plans.get(path.with_name(f"{path.stem}__verdict.json"))
        if verdict is None or not _by_comparing_runs(overview, plans["identity"]):
            continue
        name = _plans_name(path, plans, deadlines)
        records, rows = _plan_savings(plans, verdict)
        outcomes = (
            verdict.get("outcome") if record["Chosen by"] == _METHODS["networks"] else None for record in records
        )  # unseen materials have none
        table += [{"Plans": name, **record, "Outcome": outcome} for record, outcome in zip(records, outcomes, strict=True)]
        deadlines[name] = pd.DataFrame(rows)
    command = "python -m src.experiments.cli.cli_heating_plans"
    _require(
        table,
        f"No heating plans of a pair at a seed of the comparison are judged yet. `{command}` with `plan`, `export` and `judge` writes a verdict.",
    )
    return pd.DataFrame(table, dtype=object), deadlines


def shown_table(rows: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Return the named columns of rows under their headings; a grid or step is a name, not a measured number, and seeds are counted."""
    named = {key: rows[key].map("{:g}".format, na_action="ignore") for key in ("stride", "step") if key in keys}
    named |= {"seeds": rows["seeds"].map(len)} if "seeds" in keys else {}
    return rows[list(keys)].assign(**named).rename(columns=HEADINGS)
