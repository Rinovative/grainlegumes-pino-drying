"""Derive config sources, model labels, config names, trial leaves and run names.

Responsibilities:
  - Derive the (task, family, name) source of an experiment YAML from its location
  - Derive the model label from the resolved architecture and physics-loss settings
  - Derive the config name: the model label plus a token for every leaf the config file authors; durations show in hours
    and the model steps as one ascending ``dt`` token; a longer name is the model label and a digest of these leaves
  - Name network files by it, require every other config file to carry it and refuse an authored leaf no token shows
  - Derive trial leaves and run names

Design principles:
  - Every name is a pure function of the resolved config, its source and its layout; a config name reads the file's own leaves plus the model label
  - The model label reads the merged model parameters and the physics switch, so a base change of a model parameter renames every config
  - Length, k and schedule name every run's seed group, authored or inherited, so the config name never repeats them
  - A config YAML outside the canonical tree is an explicit ``external`` family, never guessed, and is name-checked like a maintained file
  - Readable names locate runs; exact scientific identity stays in saved metadata

This module does NOT:
  - Compose directories or check what already exists. ``common.paths`` owns layout paths
  - Resolve configs, finalize layouts or validate scientific settings. The loader owns those
  - Name a study or choose what it draws. The tuning package does
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from src import common, learning

from . import experiments_config_loader as loader

CONFIG_TREE = ("configs", "03_learning")
EXPERIMENTS_DIRNAME = "experiments"
EXTERNAL_FAMILY = "external"
NETWORKS_FAMILY = "networks"
_PHYSICS_PREFIX = "pi-"
_DERIVATIVE_SUFFIXES = {"physical": "fd", "spectral": "spec"}
_CONFIG_SUFFIX = ".yaml"
_EXPERIMENT_SHAPE_PARTS = 4
_NETWORK_SHAPE_PARTS = 3  # networks stand directly below the task
_TRIAL_NUMBER_DIGITS = 4
_LONGEST_CONFIG_NAME = 100  # a file or folder name holds 255 bytes, and other names are built around this one
_NAME_DIGEST_DIGITS = 8
_VALUE_SIGNIFICANT_FORMAT = ".3g"
_MODEL_STEPS_LABEL = "dt"
_COARSE_SHARES = "data.coarse_shares"
_STEP_SHARES = "data.time_step_shares"
_START_HOURS = "loss.physics.start_h"


@dataclass(frozen=True, slots=True)
class ConfigSource:
    """Identify where a config comes from: its task, family and config name, ``None`` where resolution derives the name from ``authored``."""

    task: str
    family: str
    name: str | None
    authored: Mapping[str, Any] | None = field(default=None, compare=False, repr=False)  # the file's own leaves, without ``task`` and ``base``


def _authored_leaves(path: Path) -> dict[str, Any]:
    """Return a config file's own mapping before the task base is merged, without ``task`` and ``base``."""
    return {key: value for key, value in loader.load_yaml(path).items() if key not in {"task", loader.AUTHORED_BASE_KEY}}


def _external_source(path: Path) -> ConfigSource:
    """Admit a YAML outside the canonical config tree as the explicit external family."""
    if not path.is_file():
        message = f"Config file not found: {path}"
        raise FileNotFoundError(message)
    with path.open(encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    task = payload.get("task") if isinstance(payload, Mapping) else None
    if not isinstance(task, str):
        message = f"Config {path} lies outside configs/03_learning and must declare a task."
        raise loader.ConfigError(message)
    try:
        return ConfigSource(
            common.paths.validate_logical_name(task, label="config task"),
            EXTERNAL_FAMILY,
            common.paths.validate_logical_name(path.stem, label="config file stem"),
            _authored_leaves(path),
        )
    except ValueError as error:
        raise loader.ConfigError(str(error)) from error


def config_source_from_path(path: Path | str) -> ConfigSource:
    """Derive a config's (task, family, name) from its location.

    Parameters
    ----------
    path : Path | str
        YAML path. Canonical shapes below ``configs/03_learning`` are
        ``<task>/networks/<kind>.yaml`` and ``<task>/experiments/<family>/<name>.yaml``.

    Returns
    -------
    ConfigSource
        The canonical task, family (``networks`` for its directory) and
        file stem; a network file's config name is derived when it is resolved. A YAML
        outside ``configs/03_learning`` is the ``external`` family with the task
        declared inside the YAML; its name is checked like a maintained file's.

    Raises
    ------
    ConfigError
        If the path lies inside the canonical tree but has any other shape (for
        example ``base.yaml``, nested families or a reserved family name), or an external
        YAML declares no task.

    """
    source_path = Path(path).expanduser().resolve()
    parts = source_path.parts
    markers = [index for index in range(len(parts)) if tuple(parts[index : index + len(CONFIG_TREE)]) == CONFIG_TREE]
    if not markers:
        return _external_source(source_path)
    if len(markers) != 1:
        message = f"Config path contains an ambiguous repeated configs/03_learning marker: {path}"
        raise loader.ConfigError(message)
    relative = parts[markers[0] + len(CONFIG_TREE) :]
    reserved = False
    if len(relative) == _EXPERIMENT_SHAPE_PARTS and relative[1] == EXPERIMENTS_DIRNAME:
        task, family, filename = relative[0], relative[2], relative[3]
        reserved = family in {common.paths.OPTUNA_FAMILY, EXTERNAL_FAMILY, NETWORKS_FAMILY}
    elif len(relative) == _NETWORK_SHAPE_PARTS and relative[1] == NETWORKS_FAMILY:
        task, family, filename = relative
    else:
        task = family = filename = ""
    if not filename.endswith(_CONFIG_SUFFIX) or reserved:
        message = (
            f"Config {path} must be configs/03_learning/<task>/{NETWORKS_FAMILY}/<kind>.yaml or "
            f"configs/03_learning/<task>/{EXPERIMENTS_DIRNAME}/<family>/<name>.yaml "
            f"(family not {common.paths.OPTUNA_FAMILY!r}, {EXTERNAL_FAMILY!r} or {NETWORKS_FAMILY!r})."
        )
        raise loader.ConfigError(message)
    try:
        stem = common.paths.validate_logical_name(filename.removesuffix(_CONFIG_SUFFIX), label="config file stem")
        return ConfigSource(
            common.paths.validate_logical_name(task, label="config directory task"),
            common.paths.validate_logical_name(family, label="config family"),
            None if family == NETWORKS_FAMILY else stem,
            _authored_leaves(source_path) if source_path.is_file() else None,
        )
    except ValueError as error:
        raise loader.ConfigError(str(error)) from error


def model_family(config: Mapping[str, Any]) -> str:
    """Return the network and physics-loss family used as the W&B model tag: ``pi-<kind>`` or ``<kind>``."""
    kind = config["model"]["kind"]
    return f"{_PHYSICS_PREFIX}{kind}" if config["loss"]["physics"]["enabled"] else str(kind)


def model_label(config: Mapping[str, Any]) -> str:
    """Return the run-navigation label of the resolved architecture and physics loss.

    Parameters
    ----------
    config : Mapping[str, Any]
        Resolved experiment with ``model`` and ``loss.physics``.

    Returns
    -------
    str
        The architecture label (including domain padding and non-default model
        switches), prefixed ``pi-`` with a ``__fd`` (finite differences) or
        ``__spec`` (spectral) suffix when the physics loss is enabled.

    Raises
    ------
    ConfigError
        If an enabled physics loss declares an unnamed derivative kind.

    """
    try:
        label = learning.models.naming.architecture_label(config)
    except ValueError as error:  # a boolean or non-numeric domain_padding, mode or width has no label
        message = f"model: {error}"
        raise loader.ConfigError(message) from error
    physics = config["loss"]["physics"]
    if not physics["enabled"]:
        return label
    kind = physics["derivatives"]["kind"]
    suffix = _DERIVATIVE_SUFFIXES.get(kind)
    if suffix is None:
        message = f"Physics loss derivative kind {kind!r} has no model-label suffix; expected one of {sorted(_DERIVATIVE_SUFFIXES)}."
        raise loader.ConfigError(message)
    return f"{_PHYSICS_PREFIX}{label}__{suffix}"


_PHYSICS_TERMS = tuple(f"{term}_weight" for term in learning.losses.factory.STEADY_PHYSICS_TERMS)
_TRANSIENT_PHYSICS_TERMS = tuple(f"{term}_weight" for term in learning.losses.factory.TRANSIENT_PHYSICS_TERMS)
# The table of name tokens, in name order: token -> the authored leaves whose values it shows.
_TOKENS: dict[str, tuple[str, ...]] = {
    "crop": ("loss.physics.interior_crop",),
    "ts": ("loss.physics.time_scheme",),
    "chi": ("loss.physics.chi",),
    "t0": (_START_HOURS,),  # every model step and the hour its physics loss starts, ascending: t0-1x3-8xoff
    "w": tuple(f"loss.physics.{term}.target" for term in _PHYSICS_TERMS),
    "wu": tuple(f"loss.physics.{term}.warmup.budget_share" for term in _PHYSICS_TERMS),
    "lw": ("loss.data.weight",),
    "stride": ("data.spatial_stride",),
    "cg": (_COARSE_SHARES,),  # stride and share of every coarser training grid, ascending: cg-2x0p5-5x0p2
    _MODEL_STEPS_LABEL: ("data.time_steps_h",),  # the model steps in hours, ascending: dt-0p25-1
    "dts": (_STEP_SHARES,),  # every model step and its share of the transitions, ascending: dts-1x0p2-4x0p8
    "sub": ("data.train_subset",),
    "fref": ("data.flow_reference",),
    "mir": ("data.mirror",),
    "out": ("model.output",),
    "nnw": ("model.nonnegative_water",),
    "lr": ("optimizer.lr",),
    "wd": ("optimizer.weight_decay",),
    "betas": ("optimizer.betas",),
    "eps": ("optimizer.second_moment_floor",),
    "schf": ("scheduler.factor",),
    "schp": ("scheduler.patience",),
    "ema": ("training.weight_average",),
    "det": ("run.deterministic",),
    "pres": ("model_inputs.pressure",),
    "eqd": ("model_inputs.equilibrium_distance",),
    "kin": ("model_inputs.kinetics",),
    "tcond": ("temporal.temporal_conditioning.kind",),
    "obj": ("evaluation.objective.id",),
    "smp": ("temporal.sampling.mode",),
    "win": ("temporal.sampling.rollout_length_h",),  # in hours: win-32 is a 32 h memory window
    "ssn": ("training.start_state_noise",),
    "ns": ("training.normal_share",),
    "roll": ("training.rollout.length_h",),  # in hours: roll-32 is a 32 h self-fed window
    "rlr": ("training.rollout.lr_scale",),
}
# Authored leaves no token shows; each reason is why the config name need not show it.
_UNNAMED = (
    # The seed group names every run's length, k and schedule (n-<N>__k-<k>__sch-<kind>), authored or not.
    "training.length",
    "training.units_per_update",
    "scheduler",  # its kind; a plateau's factor and patience keep their tokens
    "model",  # the model label shows the architecture and every deviating parameter
    "loss.physics.enabled",  # the pi- prefix
    "loss.physics.derivatives",  # the __fd/__spec suffix
    *(f"loss.physics.{term}.warmup.kind" for term in (*_PHYSICS_TERMS, *_TRANSIENT_PHYSICS_TERMS)),  # one admitted kind
    "optimizer.kind",  # one admitted kind
    "run.seed",  # the run directory carries seed-N
    "run.revision",  # the run directory carries rev-<label>
    "run.device",  # hardware
    "tracking",  # observation only
    "data.train_dataset",  # the run path carries the Dataset
    "data.material_ood_datasets",  # evaluation roles of the same Dataset selection
    "data.num_workers",  # loader throughput only
    "data.pin_memory",
    "data.persistent_workers",
    "data.evaluation_batch_size",  # evaluation memory only; metrics accumulate over the whole role
    "training.memory_batch",  # memory split of one update; changes only floating-point rounding
    "training.rollout.memory_batch",
)


def _tokens(task: str) -> dict[str, tuple[str, ...]]:
    """Return the name tokens of ``task``: ``w`` and ``wu`` show the task's physics weights in its term order."""
    if task != "transient_drying":
        return _TOKENS
    weights = {
        "w": tuple(f"loss.physics.{term}.target" for term in _TRANSIENT_PHYSICS_TERMS),
        "wu": tuple(f"loss.physics.{term}.warmup.budget_share" for term in _TRANSIENT_PHYSICS_TERMS),
    }
    return {token: weights.get(token, paths) for token, paths in _TOKENS.items()}


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    """Return the dotted leaf paths of a mapping; lists, null and the mappings whose keys are values are leaves, {} states nothing."""
    if not isinstance(node, Mapping) or prefix in {_COARSE_SHARES, _STEP_SHARES, _START_HOURS}:
        return {prefix: node}
    return {path: value for key, child in node.items() for path, value in _flatten(child, f"{prefix}.{key}" if prefix else str(key)).items()}


def _token_text(token: str, values: list[Any], paths: tuple[str, ...]) -> str:
    """Render leaf values as one name value; equal values show once.

    The model steps, their shares and start hours and the coarser grids show in ascending order, whatever order the file lists
    them in. Durations in hours (leaves ending in ``_h``, the model steps included) show all their digits, so two different
    durations never share a name; other non-integral values keep three significant digits.
    """
    if token == _MODEL_STEPS_LABEL:
        return "-".join(common.names.number_token(step) for step in sorted(float(step) for step in values[0]))
    render = _hours_token if all(path.endswith("_h") for path in paths) else _value_token
    if paths[0] in {_COARSE_SHARES, _STEP_SHARES, _START_HOURS} and isinstance(values[0], Mapping):
        # stride_<k> and dt_<token> sort by their number, which a step writes as a name token: 0p25, 1, 10.
        by_number = [(str(name).rpartition("_")[2], value) for name, value in values[0].items()]
        by_number.sort(key=lambda part: float(part[0].replace("p", ".").replace("em", "e-")))
        return "-".join(f"{number}x{'off' if value is None else render(value)}" for number, value in by_number)
    parts = [render(item) for value in values for item in (value if isinstance(value, list) else [value])]
    return parts[0] if len(values) > 1 and len(set(parts)) == 1 else "-".join(parts)


def _token_texts(tokens: Mapping[str, tuple[str, ...]], leaves: Mapping[str, Any]) -> list[str]:
    """Return ``<token>-<value>`` for every token one of whose leaves the file authors; a multi-leaf token needs all of its leaves."""
    texts = []
    for token, paths in tokens.items():
        if any(path in leaves for path in paths):
            missing = next((path for path in paths if path not in leaves), None)
            if missing is not None:
                message = f"Config sets part of name token {token!r} but not {missing!r}: set all of {', '.join(paths)} together."
                raise loader.ConfigError(message)
            texts.append(f"{token}-{_token_text(token, [leaves[path] for path in paths], paths)}")
    return texts


def config_name(config: Mapping[str, Any], authored: Mapping[str, Any]) -> str:
    """Return the model label followed by ``__<token>-<value>`` for every leaf the config file authors.

    ``config`` supplies the model label; ``authored`` is the file's own mapping (before the task base is
    merged, without ``task`` and ``base``). The tokens are the keys of ``_TOKENS`` and ``configs/README.md``
    lists them. A name of more than 100 characters is ``<model label>_<first 8 digits of the SHA-256 of authored>``
    instead, because it is one component of a path.

    Raises
    ------
    ConfigError
        If the file authors a leaf that no token shows and that ``_UNNAMED`` does not exclude, or part of a multi-leaf token.

    """
    leaves = _flatten(authored)
    tokens = _tokens(str(config["task"]))
    covered = {path for paths in tokens.values() for path in paths}
    for path in leaves:
        if path not in covered and not any(path == name or path.startswith(f"{name}.") for name in _UNNAMED):
            message = f"Config sets {path!r}, which no config-name token shows: add a name token for {path} in experiments_config_naming."
            raise loader.ConfigError(message)
    label = model_label(config)
    name = "__".join([label, *_token_texts(tokens, leaves)])
    if len(name) <= _LONGEST_CONFIG_NAME:
        return name
    return f"{label}_{common.serialization.canonical_json_sha256(authored)[:_NAME_DIGEST_DIGITS]}"


def named_source(source: ConfigSource, config: Mapping[str, Any]) -> ConfigSource:
    """Return the source with the config name its authored leaves derive.

    A source without a name (a network file) takes the derived one; a file that carries
    its own name, an external YAML included, must state exactly that. Sources without authored leaves
    (studies and in-memory sources) keep their name.

    Raises
    ------
    ConfigError
        If the file's name differs from :func:`config_name`, or the derived one exceeds one path component.

    """
    if source.authored is None:
        return source
    expected = config_name(config, source.authored)
    if source.name is None:
        try:
            return replace(source, name=common.paths.validate_logical_name(expected, label="config name"))
        except ValueError as error:
            raise loader.ConfigError(str(error)) from error
    if source.name != expected:
        message = (
            f"Config name {source.name!r} ({source.family}/{source.name}{_CONFIG_SUFFIX}) must be {expected!r}: the model label, "
            "then one token per setting the file sets, or their digest where that is too long (configs/README.md). Rename the file."
        )
        raise loader.ConfigError(message)
    return source


def _hours_token(value: float) -> str:
    """Render a duration in hours with all its digits, so two different durations never share a name."""
    return common.names.number_token(float(value))


def _value_token(value: object) -> str:
    """Render a name value; a non-integral float keeps three significant digits, an integral one stays exact (the digest decides identity)."""
    if isinstance(value, float) and not value.is_integer():
        return common.names.number_token(float(format(value, _VALUE_SIGNIFICANT_FORMAT)))
    return common.names.text_token(value)


def trial_leaf(trial_number: int, config: Mapping[str, Any]) -> str:
    """Return a trial's directory name ``<NNNN>__<model label>``; its saved config and the study summary hold the drawn values."""
    if type(trial_number) is not int or trial_number < 0:
        message = f"Trial number must be a non-negative integer, got {trial_number!r}."
        raise ValueError(message)
    return f"{trial_number:0{_TRIAL_NUMBER_DIGITS}d}__{model_label(config)}"


def run_name(layout: Mapping[str, Any]) -> str:
    """Return the run name of a saved layout.

    Every run is ``<config>__seed-<n>__n-<length>__k-<k>__sch-<schedule>[__rev-<r>]``
    (:func:`common.paths.seed_group_name`); trials are ``<study>__trial-<NNNN>`` (their
    directory keeps the descriptive trial leaf).
    """
    if layout["trial"] is not None:
        number = str(layout["trial"]).split("__", 1)[0]
        return f"{layout['config_name']}__trial-{number}"
    return f"{layout['config_name']}__{common.paths.seed_group_name(layout)}"
