"""Parse YAML-defined Optuna search spaces and apply trial overrides.

Responsibilities:
  - Parse exact categorical and linear or logarithmic float parameter schemas
  - Validate approved dotted paths, supported values, and base-value containment
  - Request typed Optuna suggestions and apply them to isolated config copies
  - Turn a sampled U-shaped coarsening into the explicit schedule of the sampled depth

Design principles:
  - Search dimensions are explicit, finite where required, and independently auditable
  - Trial overrides cannot mutate task, objective, path, seed, or derived channel identity
  - Parsing and config application remain independent of model implementations

This module does NOT:
  - Create studies or execute trials. ``experiments.tuning.optuna`` owns lifecycle
  - Construct models or optimizers. Learning factories own runtime objects
"""

from __future__ import annotations

import copy
import itertools
import math
import operator
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

from src.learning.losses import learning_losses_factory as loss_factory
from src.learning.models import learning_models_factory as model_factory

SearchKind = Literal["categorical", "float"]

_COMMON_SEARCH_PATH_KINDS: dict[str, frozenset[SearchKind]] = {
    "training.units_per_update": frozenset({"categorical"}),
    "optimizer.lr": frozenset({"categorical", "float"}),
    "optimizer.weight_decay": frozenset({"categorical", "float"}),
}
_MODEL_SEARCH_PATH_KINDS: dict[str, dict[str, frozenset[SearchKind]]] = {
    "fno": {
        "model.params.n_modes.0": frozenset({"categorical"}),
        "model.params.n_modes.1": frozenset({"categorical"}),
        "model.params.hidden_channels": frozenset({"categorical"}),
        "model.params.n_layers": frozenset({"categorical"}),
    },
    "uno": {
        "model.params.modes_x": frozenset({"categorical"}),
        "model.params.modes_y": frozenset({"categorical"}),
        "model.params.hidden_channels": frozenset({"categorical"}),
        "model.params.n_layers": frozenset({"categorical"}),
        "model.params.mode_ratio": frozenset({"categorical", "float"}),
    },
    "rno": {
        "model.params.n_modes.0": frozenset({"categorical"}),
        "model.params.n_modes.1": frozenset({"categorical"}),
        "model.params.hidden_channels": frozenset({"categorical"}),
        "model.params.n_layers": frozenset({"categorical"}),
    },
}
# The keys a parameter of each kind must state; a float may also state ``log``.
_SPEC_KEYS = {"categorical": frozenset({"name", "kind", "values"}), "float": frozenset({"name", "kind", "low", "high"})}
_DEPTH_PATH = "model.params.n_layers"
# A coarsening exists only in a search space: a trial and its config hold the ``uno_scalings`` it gives at the trial's depth.
COARSENING_PATH = "model.params.coarsening"
_SCALINGS_PATH = "model.params.uno_scalings"
_EXPANSION_PATH = "model.params.channel_mlp_expansion"
_MODEL_SEARCH_PATH_KINDS["uno"][COARSENING_PATH] = frozenset({"categorical"})
_MODEL_SEARCH_PATH_KINDS["urno"] = _MODEL_SEARCH_PATH_KINDS["uno"]  # the U-RNO has exactly the U-NO's parameters
for _paths in (_MODEL_SEARCH_PATH_KINDS[kind] for kind in ("fno", "uno", "rno")):  # settings of every Fourier block
    _paths |= {"model.params.norm": frozenset({"categorical"}), _EXPANSION_PATH: frozenset({"categorical"})}
# Values that can fail only together: a schedule belongs to one depth, and a small expansion may leave a narrow model no channel.
_CHECKED_TOGETHER = {_DEPTH_PATH: COARSENING_PATH, _EXPANSION_PATH: "model.params.hidden_channels"}
# The modes a layer asks of its grid follow from the searched modes, and in a U shape from its schedule and mode ratio.
_MODE_PATHS = frozenset({"model.params.n_modes.0", "model.params.n_modes.1", "model.params.modes_y", "model.params.modes_x"})
_SCHEDULE_PATHS = frozenset({_DEPTH_PATH, COARSENING_PATH, "model.params.mode_ratio"})
# The hours of the window a recurrent model trains with one gradient, and the ones the plan compares.
MEMORY_WINDOW_PATH = "temporal.sampling.rollout_length_h"
_MEMORY_WINDOWS_H = frozenset({4, 8, 16, 32, 64})


def _physics_search_paths(config: Mapping[str, Any]) -> dict[str, frozenset[SearchKind]]:
    """Return the target and warm-up share of every physics term the config's task has; a term with target 0 is off and has none."""
    terms = loss_factory.TRANSIENT_PHYSICS_TERMS if config.get("task") == "transient_drying" else loss_factory.STEADY_PHYSICS_TERMS
    kinds: frozenset[SearchKind] = frozenset({"categorical", "float"})
    physics = config["loss"]["physics"]
    active = [term for term in terms if physics[f"{term}_weight"]["target"] != 0]
    return {f"loss.physics.{term}_weight.{leaf}": kinds for term in active for leaf in ("target", "warmup.budget_share")}


class TrialLike(Protocol):
    """Minimal Optuna trial interface used by the search-space parser."""

    def suggest_categorical(self, name: str, choices: Sequence[Any]) -> Any:
        """Suggest one value from categorical choices."""
        ...

    def suggest_float(self, name: str, low: float, high: float, *, log: bool = False) -> float:
        """Suggest a floating-point value."""
        ...


@dataclass(frozen=True)
class SearchSpaceParameter:
    """
    One YAML-defined Optuna search parameter.

    Parameters
    ----------
    path : str
        Dotted path in the resolved experiment config to override
    name : str
        Optuna parameter name stored in the study
    kind : SearchKind
        Suggestion type: categorical or float
    values : tuple[Any, ...]
        Categorical choices, used for categorical parameters
    low : float
        Lower bound of a float parameter
    high : float
        Upper bound of a float parameter
    log : bool
        Whether a float parameter is sampled on a log scale

    Notes
    -----
    Instances are immutable parsed transport records. Path admission against a
    resolved model/task contract occurs separately in
    :func:`validate_search_space_paths`.

    """

    path: str
    name: str
    kind: SearchKind
    values: tuple[Any, ...] = ()
    low: float = math.nan
    high: float = math.nan
    log: bool = False


def _require_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    """Validate and return a mapping value."""
    if not isinstance(value, Mapping):
        msg = f"{label} must be a mapping, got: {type(value).__name__}"
        raise TypeError(msg)
    return cast("Mapping[str, Any]", value)


def _require_sequence(value: Any, *, label: str) -> Sequence[Any]:
    """Validate and return a non-string sequence value."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        msg = f"{label} must be a sequence, got: {value!r}"
        raise TypeError(msg)
    if not value:
        msg = f"{label} must not be empty"
        raise ValueError(msg)
    return value


def _require_nonempty_string(value: Any, *, label: str) -> str:
    """Return a non-empty string without coercing another scalar type."""
    if not isinstance(value, str) or not value.strip():
        msg = f"{label} must be a non-empty string, got: {value!r}"
        raise TypeError(msg)
    return value


def _parse_kind(value: Any, *, path: str) -> SearchKind:
    """Parse one exact YAML search parameter kind."""
    kind = _require_nonempty_string(value, label=f"search_space.{path}.kind")
    if kind not in _SPEC_KEYS:
        msg = f"search_space.{path}.kind must be one of {sorted(_SPEC_KEYS)}, got: {kind!r}"
        raise ValueError(msg)
    return cast("SearchKind", kind)


def _require_finite_number(value: Any, *, label: str) -> float:
    """Return one finite YAML number while rejecting booleans and strings."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{label} must be a finite number, got: {value!r}"
        raise TypeError(msg)
    if isinstance(value, float) and not math.isfinite(value):
        msg = f"{label} must be finite, got: {value!r}"
        raise ValueError(msg)
    return value


def _parse_float_spec(spec: Mapping[str, Any], *, path: str) -> tuple[float, float, bool]:
    """Parse one float domain without scalar coercion: finite ordered bounds, positive ones for log sampling."""
    low = _require_finite_number(spec["low"], label=f"search_space.{path}.low")
    high = _require_finite_number(spec["high"], label=f"search_space.{path}.high")
    if low >= high:
        msg = f"search_space.{path} requires low < high, got low={low!r}, high={high!r}"
        raise ValueError(msg)

    log = spec.get("log", False)
    if type(log) is not bool:
        msg = f"search_space.{path}.log must be a boolean, got: {log!r}"
        raise TypeError(msg)
    if log and (low <= 0 or high <= 0):
        msg = f"search_space.{path} log sampling requires positive bounds"
        raise ValueError(msg)
    return low, high, log


def parse_search_space(raw_search_space: Any) -> tuple[SearchSpaceParameter, ...]:
    """
    Parse a YAML search_space block.

    Parameters
    ----------
    raw_search_space : Any
        Raw search_space value loaded from YAML

    Returns
    -------
    tuple[SearchSpaceParameter, ...]
        Validated search-space parameters

    Raises
    ------
    TypeError
        If the search_space block or a spec has the wrong type
    ValueError
        If a domain, choice, bound, or parameter name is invalid.
    KeyError
        If a kind-specific required key is absent.

    """
    mapping = _require_mapping(raw_search_space, label="search_space")
    if not mapping:
        msg = "search_space must contain at least one parameter"
        raise ValueError(msg)

    parameters: list[SearchSpaceParameter] = []
    for raw_path, raw_spec in mapping.items():
        path = _require_nonempty_string(raw_path, label="search_space parameter path")
        spec = _require_mapping(raw_spec, label=f"search_space.{path}")
        if "kind" not in spec:
            msg = f"search_space.{path}.kind is required"
            raise KeyError(msg)
        kind = _parse_kind(spec["kind"], path=path)
        missing_keys = sorted(_SPEC_KEYS[kind].difference(spec))
        if missing_keys:
            msg = f"search_space.{path} is missing required key(s): {missing_keys}."
            raise KeyError(msg)
        unknown_keys = sorted(set(spec).difference(_SPEC_KEYS[kind], {"log"} if kind == "float" else ()))
        if unknown_keys:
            msg = f"search_space.{path} contains key(s) invalid for {kind}: {unknown_keys}."
            raise ValueError(msg)
        name = _require_nonempty_string(spec["name"], label=f"search_space.{path}.name")

        if kind == "categorical":
            values = tuple(
                copy.deepcopy(value)
                for value in _require_sequence(
                    spec["values"],
                    label=f"search_space.{path}.values",
                )
            )
            for value in values:
                if value is not None and type(value) not in {bool, int, float, str}:
                    msg = f"search_space.{path}.values must contain only supported scalar choices"
                    raise TypeError(msg)
                if isinstance(value, float) and not math.isfinite(value):
                    msg = f"search_space.{path}.values must contain only finite choices"
                    raise ValueError(msg)
            if len(set(values)) != len(values):
                msg = f"search_space.{path}.values must be unique"
                raise ValueError(msg)
            parameters.append(SearchSpaceParameter(path=path, name=name, kind=kind, values=values))
            continue

        low, high, log = _parse_float_spec(spec, path=path)
        parameters.append(SearchSpaceParameter(path=path, name=name, kind=kind, low=low, high=high, log=log))

    names = [parameter.name for parameter in parameters]
    duplicate_names = sorted({name for name in names if names.count(name) > 1})
    if duplicate_names:
        msg = f"search_space contains duplicate parameter name(s): {duplicate_names}."
        raise ValueError(msg)
    return tuple(parameters)


def _resolved_path_value(config: dict[str, Any], path: str) -> Any:
    """Return the current value at one validated dotted config path."""
    current: Any = config
    for token in path.split("."):
        current = _descend(current, token, full_path=path)
    return current


def base_parameter_value(config: dict[str, Any], path: str) -> Any:
    """
    Return the value a resolved base config has at one search path.

    The base value of a searched coarsening is the one whose schedule the config states as ``uno_scalings``; a config that
    states none raises ``KeyError``, and a schedule that no coarsening gives raises ``ValueError``.
    """
    if path != COARSENING_PATH:
        return _resolved_path_value(config, path)
    scalings = _resolved_path_value(config, _SCALINGS_PATH)
    coarsening = round(1 / min(itertools.accumulate((pair[0] for pair in scalings), operator.mul)))
    if model_factory.coarsened_uno_scalings(_resolved_path_value(config, _DEPTH_PATH), coarsening) != scalings:
        msg = f"A searched coarsening requires a base uno_scalings that a coarsening gives, got {scalings}."
        raise ValueError(msg)
    return coarsening


def resolve_search_overrides(config: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Return overrides as a config holds them: a coarsening as the schedule of the trial's depth, a memory window as float hours."""
    resolved = dict(overrides)
    if COARSENING_PATH in resolved:
        n_layers = resolved.get(_DEPTH_PATH, config["model"]["params"]["n_layers"])
        resolved[_SCALINGS_PATH] = model_factory.coarsened_uno_scalings(n_layers, resolved.pop(COARSENING_PATH))
    if MEMORY_WINDOW_PATH in resolved:
        resolved[MEMORY_WINDOW_PATH] = float(resolved[MEMORY_WINDOW_PATH])
    return resolved


def _candidates(parameter: SearchSpaceParameter) -> tuple[Any, ...]:
    """Return a parameter's choices or its two endpoints."""
    return parameter.values if parameter.kind == "categorical" else (parameter.low, parameter.high)


def candidate_overrides(parameter: SearchSpaceParameter, search_space: Sequence[SearchSpaceParameter]) -> list[dict[str, Any]]:
    """
    Return the overrides that check one parameter's endpoints or choices on the base config, one candidate each.

    Values that can fail only together are checked together: every searched depth with every searched coarsening and every
    searched channel MLP expansion with every searched width.
    """
    partner = next((other for other in search_space if other.path == _CHECKED_TOGETHER.get(parameter.path)), None)
    if partner is None:
        return [{parameter.path: candidate} for candidate in _candidates(parameter)]
    return [{parameter.path: candidate, partner.path: value} for candidate in _candidates(parameter) for value in _candidates(partner)]


def largest_mode_overrides(search_space: Sequence[SearchSpaceParameter]) -> list[dict[str, Any]]:
    """
    Return the largest searched modes with every searched depth, coarsening and mode ratio, one combination each.

    They ask the most of a training grid: a grid that holds them holds the modes of every trial.
    """
    searched = {parameter.path: _candidates(parameter) for parameter in search_space}
    largest = {path: max(values) for path, values in searched.items() if path in _MODE_PATHS}
    schedules = {path: values for path, values in searched.items() if path in _SCHEDULE_PATHS}
    return [{**largest, **dict(zip(schedules, values, strict=True))} for values in itertools.product(*schedules.values())]


def _parameter_contains_value(parameter: SearchSpaceParameter, value: Any) -> bool:
    """
    Test whether a parsed domain contains the resolved base value.

    This admission rule guarantees the embedded base experiment is itself a
    member of the declared study.
    """
    if parameter.kind == "categorical":
        return value in parameter.values
    return isinstance(value, (int, float)) and not isinstance(value, bool) and parameter.low <= value <= parameter.high


def validate_search_space_paths(
    config: dict[str, Any],
    search_space: Sequence[SearchSpaceParameter],
) -> None:
    """
    Validate approved search paths, parameter kinds, and base-value containment.

    Parameters
    ----------
    config : dict[str, Any]
        Fully resolved experiment base config.
    search_space : Sequence[SearchSpaceParameter]
        Parsed semantic override definitions.

    Raises
    ------
    ValueError
        If a path is unapproved for the model/physics mode, its parameter kind is
        unsupported, structural UNO depth is invalid, or the resolved base value
        lies outside the declared domain.

    Notes
    -----
    Requiring the base point makes every study configuration internally coherent
    and prevents a search recipe from describing a different model than it embeds.

    """
    model = _require_mapping(config.get("model"), label="config.model")
    model_kind = _require_nonempty_string(model.get("kind"), label="config.model.kind")
    model_paths = _MODEL_SEARCH_PATH_KINDS.get(model_kind)
    if model_paths is None:
        msg = f"No maintained Optuna search policy exists for model kind {model_kind!r}."
        raise ValueError(msg)

    allowed = {**_COMMON_SEARCH_PATH_KINDS, **model_paths}
    loss = _require_mapping(config.get("loss"), label="config.loss")
    physics = _require_mapping(loss.get("physics"), label="config.loss.physics")
    if physics.get("enabled") is True:
        allowed.update(_physics_search_paths(config))
    if model_factory.carries_hidden_state(model_kind):
        allowed[MEMORY_WINDOW_PATH] = frozenset({"categorical"})

    for parameter in search_space:
        tokens = parameter.path.split(".")
        if not tokens or any(token == "" for token in tokens):
            msg = f"Invalid override path: {parameter.path!r}"
            raise ValueError(msg)
        allowed_kinds = allowed.get(parameter.path)
        if allowed_kinds is None:
            msg = f"Search-space path {parameter.path!r} is not approved for model={model_kind!r}, physics_enabled={physics.get('enabled') is True}."
            raise ValueError(msg)
        if parameter.kind not in allowed_kinds:
            msg = f"Search-space path {parameter.path!r} does not support kind {parameter.kind!r}. Allowed kinds are {sorted(allowed_kinds)}."
            raise ValueError(msg)
        if model_kind in model_factory.UNO_SCHEDULE_KINDS and parameter.path == _DEPTH_PATH:
            unsupported_depths = sorted(set(parameter.values).difference({5, 7}))
            if unsupported_depths:
                msg = f"UNO search-space depths must be structurally supported values 5 or 7, got {unsupported_depths}."
                raise ValueError(msg)
        if parameter.path == MEMORY_WINDOW_PATH and not _MEMORY_WINDOWS_H.issuperset(parameter.values):
            msg = f"A searched memory window must be {sorted(_MEMORY_WINDOWS_H)} h, got {sorted(set(parameter.values) - _MEMORY_WINDOWS_H)}."
            raise ValueError(msg)
        base_value = base_parameter_value(config, parameter.path)
        if not _parameter_contains_value(parameter, base_value):
            msg = f"Search-space parameter {parameter.path!r} must contain its resolved base value {base_value!r}."
            raise ValueError(msg)


def suggest_trial_overrides(trial: TrialLike, search_space: Sequence[SearchSpaceParameter]) -> dict[str, Any]:
    """
    Sample a trial and return config-path overrides.

    Parameters
    ----------
    trial : TrialLike
        Optuna trial or compatible object
    search_space : Sequence[SearchSpaceParameter]
        Parsed search-space parameters

    Returns
    -------
    dict[str, Any]
        Mapping from config dotted paths to sampled override values

    """
    return {
        parameter.path: trial.suggest_categorical(parameter.name, list(parameter.values))
        if parameter.kind == "categorical"
        else trial.suggest_float(parameter.name, float(parameter.low), float(parameter.high), log=parameter.log)
        for parameter in search_space
    }


def _descend(container: Any, token: str, *, full_path: str) -> Any:
    """
    Descend one validated dotted-path token without creating structure.

    Mappings require an existing key and lists require an in-range decimal
    index. Error messages retain the complete original path for YAML diagnostics.
    """
    if isinstance(container, MutableMapping):
        if token not in container:
            msg = f"Override path {full_path!r} does not exist at key {token!r}"
            raise KeyError(msg)
        return container[token]
    if isinstance(container, list):
        if not token.isdigit():
            msg = f"Override path {full_path!r} expected a list index, got {token!r}"
            raise TypeError(msg)
        index = int(token)
        if index >= len(container):
            msg = f"Override path {full_path!r} list index {index} is out of range"
            raise IndexError(msg)
        return container[index]
    msg = f"Override path {full_path!r} cannot descend into {type(container).__name__}"
    raise TypeError(msg)


def _assign(container: Any, token: str, value: Any, *, full_path: str) -> None:
    """
    Assign one terminal path token without creating keys or extending lists.

    The caller owns value copying. Missing keys, non-numeric list tokens,
    out-of-range indices, and scalar descent fail with full-path context.
    """
    if isinstance(container, MutableMapping):
        if token not in container:
            msg = f"Override path {full_path!r} does not exist at key {token!r}"
            raise KeyError(msg)
        container[token] = value
        return
    if isinstance(container, list):
        if not token.isdigit():
            msg = f"Override path {full_path!r} expected a list index, got {token!r}"
            raise TypeError(msg)
        index = int(token)
        if index >= len(container):
            msg = f"Override path {full_path!r} list index {index} is out of range"
            raise IndexError(msg)
        container[index] = value
        return
    msg = f"Override path {full_path!r} cannot assign into {type(container).__name__}"
    raise TypeError(msg)


def set_config_path(config: dict[str, Any], path: str, value: Any) -> None:
    """
    Set a value in a resolved config by dotted path.

    Parameters
    ----------
    config : dict[str, Any]
        Resolved experiment config to mutate
    path : str
        Dotted path. Numeric tokens index into lists, e.g. model.params.n_modes.0
    value : Any
        Value deep-copied into the existing terminal node.

    Raises
    ------
    ValueError
        If ``path`` is empty or contains an empty token.
    KeyError
        If a mapping token does not already exist.
    TypeError
        If a token cannot descend into or index the current container.
    IndexError
        If a list token is outside the existing list.

    Notes
    -----
    This function mutates ``config`` but never creates schema structure. Callers
    must revalidate the resulting resolved config.

    """
    tokens = path.split(".")
    if not tokens or any(token == "" for token in tokens):
        msg = f"Invalid override path: {path!r}"
        raise ValueError(msg)

    current: Any = config
    for token in tokens[:-1]:
        current = _descend(current, token, full_path=path)
    _assign(current, tokens[-1], copy.deepcopy(value), full_path=path)


def apply_trial_overrides(config: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """
    Return a config copy with trial overrides applied.

    Parameters
    ----------
    config : dict[str, Any]
        Resolved base experiment config
    overrides : Mapping[str, Any]
        Mapping from dotted search paths to override values, applied as
        :func:`resolve_search_overrides` returns them

    Returns
    -------
    dict[str, Any]
        New resolved config copy with overrides applied

    """
    trial_config = copy.deepcopy(config)
    for path, value in resolve_search_overrides(config, overrides).items():
        set_config_path(trial_config, path, value)
    return trial_config


def search_space_summary(search_space: Sequence[SearchSpaceParameter]) -> list[dict[str, Any]]:
    """
    Build a serializable summary of parsed search parameters.

    Parameters
    ----------
    search_space : Sequence[SearchSpaceParameter]
        Parsed search-space parameters

    Returns
    -------
    list[dict[str, Any]]
        Human-readable search-space summary

    """
    summary: list[dict[str, Any]] = []
    for parameter in search_space:
        item: dict[str, Any] = {
            "path": parameter.path,
            "name": parameter.name,
            "kind": parameter.kind,
        }
        if parameter.kind == "categorical":
            item["values"] = list(parameter.values)
        else:
            item.update({"low": parameter.low, "high": parameter.high, "log": parameter.log})
        summary.append(item)
    return summary
