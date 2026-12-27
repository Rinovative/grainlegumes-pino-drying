"""Derive config sources, model labels, pair keys, trial leaves and run names.

Responsibilities:
  - Derive the (task, family, name) source of an experiment or Optuna YAML from its location
  - Derive the model label from the resolved architecture and physics-loss settings
  - Derive the config name: the model label plus a token for every shared, single-stage and A0 leaf the config file authors;
    durations show in hours and the model steps as one ascending ``dt`` token
  - Require every config file's name to equal the derived name and refuse an authored leaf no token shows
  - Derive B/A1 pair keys (rollout, learning rates, then a token per authored B/A1 leaf with the value its stage trains
    with, and per inherited B window or curriculum value the rollout does not imply), Optuna trial leaves and run and parent names

Design principles:
  - Every name is a pure function of the resolved config, its source and its layout; a config name reads the file's own leaves plus the model label
  - The model label reads the merged model parameters and the physics switch, so a base change of a model parameter renames every config
  - B/A1 settings name the pair folder, never the config folder that holds A0, so editing them keeps A0 findable
  - Budget, k and schedule name every run's seed group, authored or inherited, so the config name never repeats them
  - A config YAML outside the canonical tree is an explicit ``external`` family, never guessed, and is name-checked like a maintained file
  - Readable names locate runs; exact scientific identity stays in saved metadata

This module does NOT:
  - Compose directories or check what already exists. ``common.paths`` owns layout paths
  - Resolve configs, finalize layouts or validate scientific settings. The loader owns those
  - Choose which parameters a study samples. The search-space owner does
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src import common, learning

from . import experiments_config_loader as loader

CONFIG_TREE = ("configs", "03_learning")
EXPERIMENTS_DIRNAME = "experiments"
EXTERNAL_FAMILY = "external"
_PHYSICS_PREFIX = "pi-"
_DERIVATIVE_SUFFIXES = {"physical": "fd", "spectral": "spec"}
_CONFIG_SUFFIX = ".yaml"
_EXPERIMENT_SHAPE_PARTS = 4
_OPTUNA_SHAPE_PARTS = 3
_TRIAL_NUMBER_DIGITS = 4
_VALUE_SIGNIFICANT_FORMAT = ".3g"
_MODEL_STEPS_LABEL = "dt"


@dataclass(frozen=True, slots=True)
class ConfigSource:
    """Identify where a config comes from: its task, family folder and file stem."""

    task: str
    family: str
    name: str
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
    mapping = payload if isinstance(payload, Mapping) else {}
    nested = mapping.get("experiment")
    task = mapping.get("task", nested.get("task") if isinstance(nested, Mapping) else None)
    if not isinstance(task, str):
        message = f"Config {path} lies outside configs/03_learning and must declare a task."
        raise loader.ConfigError(message)
    try:
        return ConfigSource(
            common.paths.validate_logical_name(task, label="config task"),
            EXTERNAL_FAMILY,
            common.paths.validate_logical_name(path.stem, label="config file stem"),
            None if isinstance(nested, Mapping) else _authored_leaves(path),  # a study file has no experiment leaves of its own
        )
    except ValueError as error:
        raise loader.ConfigError(str(error)) from error


def config_source_from_path(path: Path | str) -> ConfigSource:
    """Derive a config's (task, family, name) from its location.

    Parameters
    ----------
    path : Path | str
        YAML path. Canonical shapes below ``configs/03_learning`` are
        ``<task>/experiments/<family>/<name>.yaml`` and ``<task>/optuna/<name>.yaml``.

    Returns
    -------
    ConfigSource
        The canonical task, family (``optuna`` for studies) and file stem. A YAML
        outside ``configs/03_learning`` is the ``external`` family with the task
        declared inside the YAML; its name is checked like a maintained file's.

    Raises
    ------
    ConfigError
        If the path lies inside the canonical tree but has any other shape (for
        example ``base.yaml``, nested families or a reserved family name), a file
        in the optuna directory has no ``experiment`` block, or an external YAML declares no task.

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
        reserved = family in {common.paths.OPTUNA_FAMILY, EXTERNAL_FAMILY}
    elif len(relative) == _OPTUNA_SHAPE_PARTS and relative[1] == common.paths.OPTUNA_FAMILY:
        task, family, filename = relative[0], common.paths.OPTUNA_FAMILY, relative[2]
    else:
        task = family = filename = ""
    if not filename.endswith(_CONFIG_SUFFIX) or reserved:
        message = (
            f"Config {path} must be configs/03_learning/<task>/{EXPERIMENTS_DIRNAME}/<family>/<name>.yaml "
            f"(family not {common.paths.OPTUNA_FAMILY!r} or {EXTERNAL_FAMILY!r}) or "
            f"configs/03_learning/<task>/{common.paths.OPTUNA_FAMILY}/<name>.yaml."
        )
        raise loader.ConfigError(message)
    if family == common.paths.OPTUNA_FAMILY and source_path.is_file() and not isinstance(loader.load_yaml(source_path).get("experiment"), Mapping):
        message = (
            f"Config {path} is no study (no experiment block); experiments live under {EXPERIMENTS_DIRNAME}/<family>/, not in the optuna directory."
        )
        raise loader.ConfigError(message)
    try:
        return ConfigSource(
            common.paths.validate_logical_name(task, label="config directory task"),
            common.paths.validate_logical_name(family, label="config family"),
            common.paths.validate_logical_name(filename.removesuffix(_CONFIG_SUFFIX), label="config file stem"),
            _authored_leaves(source_path) if family != common.paths.OPTUNA_FAMILY and source_path.is_file() else None,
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
# Leaves of one matched-plan stage by token suffix; A0's budget epochs name the seed group instead.
# Durations are in hours, so their tokens show hours (``a0rl-32`` is a 32 h window, ``bws-0p5`` a 0.5 h stride).
_STAGE_LEAVES = {
    "cur": ("curriculum.lengths_h", "curriculum.milestone_fractions"),
    "smp": ("sampling.mode",),
    "rl": ("sampling.rollout_length_h",),
    "ws": ("sampling.window_stride_h",),
    "wo": ("sampling.window_offset_h",),
    "lrs": ("lr_scale",),
}


def _stage_tokens(*stages: str) -> dict[str, tuple[str, ...]]:
    """Return the token of every leaf a stage has, prefixed by its stage; only B self-feeds rollouts, so only B has a curriculum."""
    return {
        f"{stage}{suffix}": tuple(f"training.{stage}.{leaf}" for leaf in leaves)
        for stage in stages
        for suffix, leaves in _STAGE_LEAVES.items()
        if suffix != "cur" or stage == "b"
    }


# The pair key's fixed part already shows these B/A1 leaves.
_PAIR_SHOWN = ("training.b.sampling.rollout_length_h", "training.b.lr_scale", "training.a1.lr_scale")
# The tables of name tokens, in name order: token -> the authored leaves whose values it shows. The config name takes the
# shared, single-stage and A0 tokens; the pair folder takes the B/A1 tokens, so editing a B/A1 setting never renames the config that holds A0.
_PAIR_TOKENS: dict[str, tuple[str, ...]] = {token: paths for token, paths in _stage_tokens("b", "a1").items() if not set(paths) & set(_PAIR_SHOWN)}
_TOKENS: dict[str, tuple[str, ...]] = {
    "crop": ("loss.physics.interior_crop",),
    "ts": ("loss.physics.time_scheme",),
    "chi": ("loss.physics.chi",),
    "t0": ("loss.physics.start_h",),
    "w": tuple(f"loss.physics.{term}.target" for term in _PHYSICS_TERMS),
    "wu": tuple(f"loss.physics.{term}.warmup.budget_share" for term in _PHYSICS_TERMS),
    "loss": ("loss.data.kind",),
    "lw": ("loss.data.weight",),
    "stride": ("data.spatial_stride",),
    _MODEL_STEPS_LABEL: ("data.time_steps_h",),  # the model steps in hours, ascending: dt-0p25-1
    "sub": ("data.train_subset",),
    "fref": ("data.flow_reference",),
    "inlet": ("data.inlet_pressure",),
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
    **_stage_tokens("a0"),
    "a0ssn": ("training.a0.start_state_noise",),
}
# Authored leaves no token shows; each reason is why the config name need not show it.
_UNNAMED = (
    # The seed group names every run's budget, k and schedule (ep-<E>__k-<k>__sch-<kind>), authored or not.
    "training.budget_epochs",
    "training.a0.budget_epochs",
    "training.units_per_update",
    "scheduler",  # its kind; a plateau's factor and patience keep their tokens
    "model",  # the model label shows the architecture and every deviating parameter
    "loss.physics.enabled",  # the pi- prefix
    "loss.physics.derivatives",  # the __fd/__spec suffix
    *(f"loss.physics.{term}.warmup.kind" for term in (*_PHYSICS_TERMS, *_TRANSIENT_PHYSICS_TERMS)),  # one admitted kind
    "optimizer.kind",  # one admitted kind
    "training.mode",  # the matched plan's one admitted protocol
    "training.stage_schedule",  # stage markers derived from the plan or the study mode
    "training.stage",
    "training.comparison_arm",
    "training.teacher_handoff",
    *_PAIR_SHOWN,  # the pair key's fixed part
    "training.a1.units_per_update",  # A1's own folder in the pair (a1k-<k>), so another value keeps B's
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
    # Memory split of one update (steady, stage-A-only and each matched stage); changes only floating-point rounding.
    "training.memory_batch",
    *(f"training.{stage}.memory_batch" for stage in ("a0", "b", "a1")),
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
    """Return the dotted leaf paths of a mapping; lists and null are leaves, an empty mapping states nothing."""
    if not isinstance(node, Mapping):
        return {prefix: node}
    return {path: value for key, child in node.items() for path, value in _flatten(child, f"{prefix}.{key}" if prefix else str(key)).items()}


def _equally_spaced(fractions: Any, count: int) -> bool:
    """Return whether curriculum milestones are the ``count`` equally spaced ones from 0, as ``--rollout-length-h`` writes them."""
    return list(fractions) == [i / count for i in range(count)]


def _token_text(token: str, values: list[Any], paths: tuple[str, ...]) -> str:
    """Render leaf values as one name value: a curriculum shows its fractions only when not equally spaced, equal values show once.

    The model steps show in their canonical ascending order, whatever order the file lists them in. Durations in hours
    (leaves ending in ``_h``, the model steps included) show all their digits, so two different durations never share a
    name; other non-integral values keep three significant digits.
    """
    if token == _MODEL_STEPS_LABEL:
        return "-".join(common.names.number_token(step) for step in sorted(float(step) for step in values[0]))
    if token.endswith("cur"):
        lengths, fractions = values
        text = "-".join(map(_hours_token, lengths))
        return text + ("" if _equally_spaced(fractions, len(lengths)) else "-at-" + "-".join(map(_value_token, fractions)))
    render = _hours_token if all(path.endswith("_h") for path in paths) else _value_token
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


def complete_token_groups(authored: Mapping[str, Any], effective: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``authored`` plus every leaf of each multi-leaf name token it partly sets, taken from the ``effective`` config."""
    completed = copy.deepcopy(dict(authored))
    leaves = _flatten(authored)
    for paths in _tokens(str(effective["task"])).values():
        if len(paths) > 1 and any(path in leaves for path in paths):
            for path in paths:
                *parents, leaf = path.split(".")
                node, source = completed, effective
                for key in parents:
                    node, source = node.setdefault(key, {}), source[key]
                node[leaf] = copy.deepcopy(source[leaf])
    return completed


def config_name(config: Mapping[str, Any], authored: Mapping[str, Any]) -> str:
    """Return the model label followed by ``__<token>-<value>`` for every leaf the config file authors.

    ``config`` supplies the model label; ``authored`` is the file's own mapping (before the task base is
    merged, without ``task`` and ``base``). The tokens are the keys of ``_TOKENS`` and ``configs/README.md``
    lists them. B/A1 leaves of a matched plan are not part of the name: ``pair_key`` shows them.

    Raises
    ------
    ConfigError
        If the file authors a leaf that no token shows and that ``_UNNAMED`` does not exclude, or part of a multi-leaf token.

    """
    leaves = _flatten(authored)
    tokens = _tokens(str(config["task"]))
    covered = {path for paths in (*tokens.values(), *_PAIR_TOKENS.values()) for path in paths}
    for path in leaves:
        if path not in covered and not any(path == name or path.startswith(f"{name}.") for name in _UNNAMED):
            message = f"Config sets {path!r}, which no config-name token shows: add a name token for {path} in experiments_config_naming."
            raise loader.ConfigError(message)
    return "__".join([model_label(config), *_token_texts(tokens, leaves)])


def validate_config_name(source: ConfigSource, config: Mapping[str, Any]) -> None:
    """Require a config file's name to equal the name its authored leaves derive.

    Sources without their file's leaves (Optuna studies, which sample the architecture, and in-memory
    sources) are exempt. An external YAML is checked like a maintained file.

    Raises
    ------
    ConfigError
        If the name differs from :func:`config_name`.

    """
    if source.authored is None:
        return
    expected = config_name(config, source.authored)
    if source.name != expected:
        message = (
            f"Config name {source.name!r} ({source.family}/{source.name}{_CONFIG_SUFFIX}) must be {expected!r}: the model label, "
            "then one token per setting the file sets (configs/README.md). Rename the file."
        )
        raise loader.ConfigError(message)


def _named_when_inherited(name: str, values: list[Any], rollout: object) -> bool:
    """Return whether an inherited B window or curriculum value differs from the one B's rollout implies, which ``--rollout-length-h`` writes.

    No override changes the sampling mode or A1's sampling (A0's, which the config name shows), so those tokens follow the file alone.
    """
    if name == "bws":
        return values != [rollout]
    if name == "bwo":
        return values != [0]
    if name == "bcur":
        lengths, fractions = values
        return lengths[-1] != rollout or not _equally_spaced(fractions, len(lengths))
    return False


def pair_key(b_config: Mapping[str, Any], a1_config: Mapping[str, Any], authored: Mapping[str, Any] | None) -> str:
    """Return the directory key of one matched B/A1 pair.

    Parameters
    ----------
    b_config, a1_config : Mapping[str, Any]
        Resolved B and A1 children of one matched plan. B carries the rollout window;
        both carry their ``lr_scale``. Their budgets follow from A0's K, which the seed group names.
    authored : Mapping[str, Any] | None
        The plan file's own mapping (``ConfigSource.authored``); ``None`` for a source without a file.
        It selects the tokens; their values come from the resolved children.

    Returns
    -------
    str
        ``b-a1__rollout-<L>__lrs-<x>`` with B's rollout length ``L`` in hours; unequal learning-rate scales
        read ``lrs-b-<x>__lrs-a1-<y>``. One ``__<token>-<value>`` follows for every other B/A1 leaf
        the file authors (``_PAIR_TOKENS``), with the value its stage trains with, a CLI override such as
        ``--rollout-length-h`` included, so the pair folder, not the config folder holding A0, shows them.
        An inherited B window or curriculum gets its token too unless B's rollout implies it (stride equal
        to the rollout, offset 0, a curriculum ending at the rollout at equally spaced milestones): these
        are the values ``--rollout-length-h`` writes, so a run whose override rewrote an inherited value
        never shares the pair folder of a run that kept it.

    Raises
    ------
    ConfigError
        If the file sets part of a multi-leaf token or a leaf its stage trains without, or the key exceeds
        one path component.

    """
    protocol = {"b": b_config["training"]["matched_a1_b"], "a1": a1_config["training"]["matched_a1_b"]}
    if protocol["b"]["role"] != "b" or protocol["a1"]["role"] != "a1":
        message = "A pair key requires the resolved B child first and the resolved A1 child second."
        raise ValueError(message)
    number = common.names.number_token
    scale_b, scale_a1 = protocol["b"]["lr_scale"], protocol["a1"]["lr_scale"]
    scales = number(scale_b) if scale_b == scale_a1 else f"b-{number(scale_b)}__lrs-a1-{number(scale_a1)}"
    rollout = b_config["temporal"]["sampling"]["rollout_length_h"]
    fixed = f"b-a1__rollout-{number(rollout)}__lrs-{scales}"
    trained: dict[str, Any] = {}
    for stage, config in (("b", b_config), ("a1", a1_config)):
        trained |= _flatten(config.get("temporal", {}).get("sampling", {}), f"training.{stage}.sampling")
        trained |= _flatten(config["training"].get("curriculum", {}), f"training.{stage}.curriculum")
    authored_leaves = _flatten(authored or {})
    shown: dict[str, Any] = {}
    for token, paths in _PAIR_TOKENS.items():
        set_paths = [path for path in paths if path in authored_leaves]
        dropped = next((path for path in set_paths if path not in trained), None)
        if dropped is not None:
            message = f"The plan file sets {dropped!r}, but its stage trains without it: --rollout-length-h leaves trajectory sampling its length."
            raise loader.ConfigError(message)
        if set_paths:
            shown |= {path: trained[path] for path in set_paths}
        elif all(path in trained for path in paths) and _named_when_inherited(token, [trained[path] for path in paths], rollout):
            shown |= {path: trained[path] for path in paths}
    key = "__".join([fixed, *_token_texts(_PAIR_TOKENS, shown)])
    try:
        return common.paths.validate_logical_name(key, label="pair key")
    except ValueError as error:
        raise loader.ConfigError(str(error)) from error


def _hours_token(value: float) -> str:
    """Render a duration in hours with all its digits, so two different durations never share a name."""
    return common.names.number_token(float(value))


def _value_token(value: object) -> str:
    """Render a name value; a non-integral float keeps three significant digits, an integral one stays exact (the digest decides identity)."""
    if isinstance(value, float) and not value.is_integer():
        return common.names.number_token(float(format(value, _VALUE_SIGNIFICANT_FORMAT)))
    return common.names.text_token(value)


def trial_leaf(trial_number: int, config: Mapping[str, Any], sampled_params: Mapping[str, Any]) -> str:
    """Return an Optuna trial directory name from its number, model label and sampled values.

    Parameters
    ----------
    trial_number : int
        Native zero-based Optuna trial number, zero-padded to four digits.
    config : Mapping[str, Any]
        The trial's resolved config, whose model label names the sampled architecture.
    sampled_params : Mapping[str, Any]
        Sampled search-space parameters that are not ``model.params`` values, by
        parameter name; the model label already carries the architecture.

    Returns
    -------
    str
        ``<NNNN>__<model label>__<name>-<value>...`` with tokens sorted by parameter name.

    """
    if type(trial_number) is not int or trial_number < 0:
        message = f"Trial number must be a non-negative integer, got {trial_number!r}."
        raise ValueError(message)
    values = [f"{name}-{_value_token(value)}" for name, value in sorted(sampled_params.items())]
    return "__".join([f"{trial_number:0{_TRIAL_NUMBER_DIGITS}d}", model_label(config), *values])


def run_name(layout: Mapping[str, Any]) -> str:
    """Return the run name of a saved layout.

    Every run is ``<config>__seed-<n>__ep-<epochs>__k-<k>__sch-<schedule>[__rev-<r>]``
    (:func:`common.paths.seed_group_name`); transient stages append the pair (B/A1) and
    the stage; trials are ``<study>__trial-<NNNN>`` (their directory keeps the
    descriptive trial leaf).
    """
    if layout["trial"] is not None:
        number = str(layout["trial"]).split("__", 1)[0]
        return f"{layout['config_name']}__trial-{number}"
    parts = [layout["config_name"], common.paths.seed_group_name(layout)]
    if layout["pair"] is not None:
        parts.append(layout["pair"])
    if layout["stage"] != "single":
        parts.append(layout["stage"])
    return "__".join(parts)


def parent_label(layout: Mapping[str, Any]) -> str:
    """Return the label shared by every stage of one seed group: family, config and seed group.

    A seed group carries its budget, k and schedule, so another value is another parent.
    A trial's group is its study directory name followed by the training seed.
    """
    if layout["trial"] is not None:
        group = common.paths.study_group_name(layout["config_name"], layout["budget_epochs"], layout["revision"])
        return f"{layout['family']}__{group}__seed-{layout['seed']}"
    return f"{layout['family']}__{layout['config_name']}__{common.paths.seed_group_name(layout)}"
