"""Validate and resolve the typed scientific parameter registry.

Responsibilities:
  - Validate exact schemas for all supported parameter kinds
  - Enforce finite domains, units, coupled-set integrity, and OOD separation
  - Resolve the narrow maintained derivation identifiers

Design principles:
  - Every scientific value has one typed owner
  - Unknown keys, unresolved values and executable expressions fail closed

This module does NOT:
  - Define material-family roles or VP2 block membership
  - Sample designs, generate fields, or evaluate arbitrary expressions
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

from . import generation_contracts_profiles as profile_service

PARAMETER_KINDS: Final = (
    "fixed",
    "interval",
    "categorical",
    "parameter_set",
    "derived",
)
# A ``phase`` interval is one full period on a linear scale: its two ends are the same state, and no value lies outside it.
INTERVAL_TRANSFORMS: Final = ("linear", "log", "logit", "phase")
DERIVATION_IDENTIFIERS: Final = (
    "complement_of_one",
    "identity",
    "product",
    "sum",
)

_SCIENTIFIC_METADATA_KEYS: Final = frozenset(
    {
        "nominal",
        "distribution",
        "classification",
        "profile_applicability",
        "atomic_record",
        "provenance",
        "ood_provenance",
    }
)
_CLASSIFICATIONS: Final = ("sampled", "fixed", "derived", "coupled_record")
_MINIMUM_OOD_GAP_FRACTION: Final = 0.15
_MINIMUM_OOD_WIDTH_FRACTION: Final = 0.25
# An interval with ``factors`` is the product of two independent factors, each uniform in the transform space of the entry.
_PRODUCT_FACTOR_COUNT: Final = 2


_KIND_KEYS: Final = MappingProxyType(
    {
        "fixed": (frozenset({"kind", "unit", "value"}), frozenset()),
        "interval": (
            frozenset({"kind", "unit", "lower", "upper", "transform"}),
            frozenset({"block", "ood_group", "ood", "factors"}),
        ),
        "categorical": (
            frozenset({"kind", "unit", "choices"}),
            frozenset({"ood_group", "ood_choices"}),
        ),
        "parameter_set": (
            frozenset({"kind", "components", "units", "sets"}),
            frozenset({"ood_group"}),
        ),
        "derived": (
            frozenset({"kind", "unit", "derivation", "sources"}),
            frozenset(),
        ),
    }
)


def _mapping(value: Any, *, label: str) -> dict[str, Any]:
    """Return one isolated string-keyed mapping."""
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        message = f"{label} must be a mapping with string keys."
        raise TypeError(message)
    return copy.deepcopy(dict(value))


def _exact_keys(
    value: Mapping[str, Any],
    *,
    required: frozenset[str],
    optional: frozenset[str],
    label: str,
) -> None:
    """Require all mandatory keys and reject every undeclared key."""
    missing = sorted(required.difference(value))
    unknown = sorted(set(value).difference(required | optional))
    if missing or unknown:
        message = f"{label} keys are invalid: missing={missing}, unknown={unknown}."
        raise ValueError(message)


def _unit(value: Any, *, label: str) -> str:
    """Return one explicit safe unit declaration."""
    if not isinstance(value, str) or not value or value.strip() != value or any(character in value for character in ("\x00", "\n", "\r")):
        message = f"{label} must be explicit non-empty single-line text."
        raise ValueError(message)
    return value


def _finite(value: Any, *, label: str) -> float:
    """Return one finite real value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        message = f"{label} must be one finite real value."
        raise ValueError(message)
    return float(value)


def _name_sequence(value: Any, *, label: str, minimum: int = 1) -> tuple[str, ...]:
    """Return one unique ordered sequence of non-empty names."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        message = f"{label} must be an ordered name sequence."
        raise TypeError(message)
    names = tuple(value)
    if len(names) < minimum or any(not isinstance(name, str) or not name for name in names) or len(names) != len(set(names)):
        message = f"{label} must contain at least {minimum} unique non-empty names."
        raise ValueError(message)
    return names


def _validate_block_metadata(entry: dict[str, Any], *, label: str) -> None:
    """Validate optional sampling-block and OOD-group labels."""
    for key in ("block", "ood_group"):
        if key in entry and (not isinstance(entry[key], str) or not entry[key]):
            message = f"{label}.{key} must be non-empty text."
            raise ValueError(message)


def _transform_coordinate(value: float, transform: str) -> float:
    """Map a physical value to the registry transform coordinate."""
    if transform in {"linear", "phase"}:
        return value
    if transform == "log":
        if value <= 0:
            message = "Log-transformed values must be strictly positive."
            raise ValueError(message)
        return math.log(value)
    if not 0 < value < 1:
        message = "Logit-transformed values must lie strictly inside (0, 1)."
        raise ValueError(message)
    return math.log(value / (1.0 - value))


def _validate_interval_domain(lower: float, upper: float, transform: str, *, label: str) -> None:
    """Validate one ordered transform-compatible interval."""
    if lower > upper:
        message = f"{label}.lower must not exceed {label}.upper."
        raise ValueError(message)
    if transform == "log" and lower <= 0:
        message = f"{label} log interval must be strictly positive."
        raise ValueError(message)
    if transform == "logit" and not 0 < lower <= upper < 1:
        message = f"{label} logit interval must lie inside (0, 1)."
        raise ValueError(message)


def _validate_interval_ood(entry: dict[str, Any], *, label: str) -> None:
    """Require every OOD tail to have the binding transformed separation."""
    if "ood" not in entry:
        return
    if entry["transform"] == "phase":
        message = f"{label} spans one full period, so no value lies outside it and it takes no ood."
        raise ValueError(message)
    raw_intervals = entry["ood"]
    if not isinstance(raw_intervals, list) or not raw_intervals:
        message = f"{label}.ood must be a non-empty list of disjoint intervals."
        raise TypeError(message)
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_intervals):
        ood = _mapping(raw, label=f"{label}.ood[{index}]")
        _exact_keys(
            ood,
            required=frozenset({"lower", "upper"}),
            optional=frozenset({"hard_boundary"}),
            label=f"{label}.ood[{index}]",
        )
        hard_boundary = ood.get("hard_boundary", False)
        if not isinstance(hard_boundary, bool):
            message = f"{label}.ood[{index}].hard_boundary must be boolean."
            raise TypeError(message)
        normalized.append(
            {
                "lower": _finite(ood["lower"], label=f"{label}.ood[{index}].lower"),
                "upper": _finite(ood["upper"], label=f"{label}.ood[{index}].upper"),
                "hard_boundary": hard_boundary,
            }
        )
    entry["ood"] = normalized
    transform = str(entry.get("transform", "linear"))
    id_lower = float(entry["lower"])
    id_upper = float(entry["upper"])
    id_lower_t = _transform_coordinate(id_lower, transform)
    id_upper_t = _transform_coordinate(id_upper, transform)
    id_width = id_upper_t - id_lower_t
    previous_upper: float | None = None
    for index, interval in enumerate(normalized):
        lower = interval["lower"]
        upper = interval["upper"]
        _validate_interval_domain(lower, upper, transform, label=f"{label}.ood[{index}]")
        if previous_upper is not None and lower <= previous_upper:
            message = f"{label}.ood intervals must be strictly ordered and mutually disjoint."
            raise ValueError(message)
        previous_upper = upper
        if not (upper < id_lower or lower > id_upper):
            message = f"{label}.ood[{index}] must be disjoint from ID with a nonzero gap."
            raise ValueError(message)
        lower_t = _transform_coordinate(lower, transform)
        upper_t = _transform_coordinate(upper, transform)
        gap = id_lower_t - upper_t if upper < id_lower else lower_t - id_upper_t
        width = upper_t - lower_t
        if gap < _MINIMUM_OOD_GAP_FRACTION * id_width:
            message = f"{label}.ood[{index}] transformed gap must be at least {_MINIMUM_OOD_GAP_FRACTION:g} of ID width."
            raise ValueError(message)
        # The generation config loader admits hard_boundary only on a listed tail that ends at its configured hard limit.
        if width < _MINIMUM_OOD_WIDTH_FRACTION * id_width and not interval["hard_boundary"]:
            message = f"{label}.ood[{index}] transformed width must be at least {_MINIMUM_OOD_WIDTH_FRACTION:g} of ID width."
            raise ValueError(message)


def _validate_interval_factors(entry: dict[str, Any], *, label: str) -> None:
    """Validate the two positive factors of a product coordinate; its support must be exactly the range of their product."""
    if "factors" not in entry:
        return
    raw = entry["factors"]
    if entry["transform"] not in {"linear", "log"} or not isinstance(raw, list) or len(raw) != _PRODUCT_FACTOR_COUNT:
        message = f"{label}.factors must be two intervals of a linear or log coordinate."
        raise ValueError(message)
    factors: list[dict[str, float]] = []
    for index, item in enumerate(raw):
        item_label = f"{label}.factors[{index}]"
        factor = _mapping(item, label=item_label)
        _exact_keys(factor, required=frozenset({"lower", "upper"}), optional=frozenset(), label=item_label)
        bounds = {edge: _finite(factor[edge], label=f"{item_label}.{edge}") for edge in ("lower", "upper")}
        if not 0.0 < bounds["lower"] < bounds["upper"]:
            message = f"{item_label} must be positive and strictly ordered."
            raise ValueError(message)
        factors.append(bounds)
    for edge in ("lower", "upper"):
        product = factors[0][edge] * factors[1][edge]
        if not math.isclose(float(entry[edge]), product, rel_tol=1e-12, abs_tol=0.0):
            message = f"{label}.{edge} must equal the product {product!r} of the {edge} factor bounds."
            raise ValueError(message)
    entry["factors"] = factors


def _validate_scientific_metadata(entry: dict[str, Any], *, label: str) -> None:
    """Validate optional scientific metadata beside runtime semantics."""
    if entry["kind"] == "categorical":
        if "nominal" in entry and entry["nominal"] not in (entry["choices"] or ()):
            message = f"{label}.nominal must be one of its choices."
            raise ValueError(message)
    elif "nominal" in entry:
        entry["nominal"] = _finite(entry["nominal"], label=f"{label}.nominal")
    if "distribution" in entry and (not isinstance(entry["distribution"], str) or not entry["distribution"]):
        message = f"{label}.distribution must be non-empty text."
        raise ValueError(message)
    if entry.get("classification") not in _CLASSIFICATIONS:
        message = f"{label}.classification must be one of {list(_CLASSIFICATIONS)}."
        raise ValueError(message)
    profiles = _name_sequence(entry.get("profile_applicability"), label=f"{label}.profile_applicability")
    if any(profile not in profile_service.available_profiles() for profile in profiles):
        message = f"{label}.profile_applicability contains an unknown profile."
        raise ValueError(message)
    entry["profile_applicability"] = list(profiles)
    if "atomic_record" in entry and (not isinstance(entry["atomic_record"], str) or not entry["atomic_record"]):
        message = f"{label}.atomic_record must be non-empty text."
        raise ValueError(message)
    if "provenance" in entry:
        entry["provenance"] = _mapping(entry["provenance"], label=f"{label}.provenance")


def _validate_coupled_sets(
    value: Any,
    *,
    components: tuple[str, ...],
    label: str,
) -> list[dict[str, Any]]:
    """Validate a non-empty list of complete uniquely identified coupled parameter sets."""
    if not isinstance(value, list) or not value:
        message = f"{label} must be a non-empty list of complete identified sets."
        raise TypeError(message)
    result: list[dict[str, Any]] = []
    identities: set[str] = set()
    for index, raw in enumerate(value):
        item = _mapping(raw, label=f"{label}[{index}]")
        _exact_keys(item, required=frozenset({"id", "values"}), optional=frozenset(), label=f"{label}[{index}]")
        identity = item["id"]
        if not isinstance(identity, str) or not identity or identity in identities:
            message = f"{label}[{index}].id must be unique non-empty text."
            raise ValueError(message)
        identities.add(identity)
        values = _mapping(item["values"], label=f"{label}[{index}].values")
        if set(values) != set(components):
            message = f"{label}[{index}].values must define exactly {list(components)}."
            raise ValueError(message)
        normalized = {name: _finite(values[name], label=f"{label}[{index}].values.{name}") for name in components}
        result.append({"id": identity, "values": normalized})
    return result


def _validate_entry(name: str, value: Any) -> dict[str, Any]:
    """Validate one exact typed registry entry."""
    label = f"parameter_registry.{name}"
    entry = _mapping(value, label=label)
    kind = entry.get("kind")
    if kind not in PARAMETER_KINDS:
        message = f"{label}.kind must be one of {list(PARAMETER_KINDS)}, got {kind!r}."
        raise ValueError(message)
    required, optional = _KIND_KEYS[kind]
    optional = optional | _SCIENTIFIC_METADATA_KEYS
    _exact_keys(entry, required=required, optional=optional, label=label)
    _validate_block_metadata(entry, label=label)
    _validate_scientific_metadata(entry, label=label)

    if kind != "parameter_set":
        entry["unit"] = _unit(entry["unit"], label=f"{label}.unit")
    if kind == "fixed":
        entry["value"] = _finite(entry["value"], label=f"{label}.value")
    elif kind == "interval":
        transform = entry["transform"]
        if transform not in INTERVAL_TRANSFORMS:
            message = f"{label}.transform must be one of {list(INTERVAL_TRANSFORMS)}."
            raise ValueError(message)
        entry["lower"] = _finite(entry["lower"], label=f"{label}.lower")
        entry["upper"] = _finite(entry["upper"], label=f"{label}.upper")
        _validate_interval_domain(entry["lower"], entry["upper"], transform, label=label)
        _validate_interval_factors(entry, label=label)
        _validate_interval_ood(entry, label=label)
    elif kind == "categorical":
        choices = entry["choices"]
        if not isinstance(choices, list) or not choices:
            message = f"{label}.choices must be a non-empty list."
            raise ValueError(message)
        if len({_choice_identity(choice) for choice in choices}) != len(choices):
            message = f"{label}.choices contains duplicates."
            raise ValueError(message)
        entry["choices"] = copy.deepcopy(choices)
        if "ood_choices" in entry:
            ood_choices = entry["ood_choices"]
            if not isinstance(ood_choices, list) or any(
                _choice_identity(choice) in {_choice_identity(item) for item in choices} for choice in ood_choices
            ):
                message = f"{label}.ood_choices must be a disjoint list."
                raise ValueError(message)
            entry["ood_choices"] = copy.deepcopy(ood_choices)
    elif kind == "parameter_set":
        components = _name_sequence(entry["components"], label=f"{label}.components")
        units = _mapping(entry["units"], label=f"{label}.units")
        if set(units) != set(components):
            message = f"{label}.units must define exactly {list(components)}."
            raise ValueError(message)
        entry["components"] = list(components)
        entry["units"] = {name: _unit(units[name], label=f"{label}.units.{name}") for name in components}
        entry["sets"] = _validate_coupled_sets(entry["sets"], components=components, label=f"{label}.sets")
    else:
        derivation = entry["derivation"]
        if derivation not in DERIVATION_IDENTIFIERS:
            message = f"{label}.derivation must be one of {list(DERIVATION_IDENTIFIERS)}."
            raise ValueError(message)
        sources = _name_sequence(entry["sources"], label=f"{label}.sources")
        expected_sources = 2 if derivation in {"product", "sum"} else 1
        if len(sources) != expected_sources:
            message = f"{label}.sources must contain exactly {expected_sources} value(s) for {derivation!r}."
            raise ValueError(message)
        entry["sources"] = list(sources)
    return entry


def _choice_identity(value: Any) -> str:
    """Return a stable identity for one finite scalar or string choice."""
    if isinstance(value, str) and value:
        return f"str:{value}"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        message = f"Categorical choices must be non-empty strings or finite numbers, got {value!r}."
        raise ValueError(message)
    return f"number:{float(value):.17g}"


def validate_parameter_registry(value: Any) -> dict[str, dict[str, Any]]:
    """Validate one complete typed parameter registry given as a string-keyed mapping."""
    registry = _mapping(value, label="parameter_registry")
    if not registry:
        message = "parameter_registry must not be empty."
        raise ValueError(message)
    return {name: _validate_entry(name, entry) for name, entry in registry.items()}


def effective_dimension(entry: Mapping[str, Any]) -> int:
    """Return the numerical design dimension owned by one registry entry."""
    return int(entry["kind"] == "interval")


def transformed_coordinate(value: float, entry: Mapping[str, Any]) -> float:
    """Return one registry-owned transformed coordinate for separation checks."""
    transform = str(entry.get("transform", "linear"))
    return _transform_coordinate(float(value), transform)


def resolve_derived_values(
    registry: Mapping[str, Mapping[str, Any]],
    values: Mapping[str, Any],
    *,
    defer_missing: bool = False,
) -> dict[str, Any]:
    """Resolve maintained scalar derivations without evaluating expressions."""
    resolved = copy.deepcopy(dict(values))
    pending = {name for name, entry in registry.items() if entry["kind"] == "derived" and name not in resolved}
    while pending:
        progress = False
        for name in tuple(sorted(pending)):
            entry = registry[name]
            sources = tuple(entry["sources"])
            if any(source not in resolved for source in sources):
                continue
            numbers = [float(resolved[source]) for source in sources]
            if not all(math.isfinite(number) for number in numbers):
                message = f"Derived parameter {name!r} received a non-finite source."
                raise ValueError(message)
            derivation = entry["derivation"]
            if derivation == "complement_of_one":
                result = 1.0 - numbers[0]
            elif derivation == "identity":
                result = numbers[0]
            elif derivation == "product":
                result = numbers[0] * numbers[1]
            elif derivation == "sum":
                result = numbers[0] + numbers[1]
            else:
                continue
            if not math.isfinite(result):
                message = f"Derived parameter {name!r} is non-finite."
                raise ValueError(message)
            resolved[name] = result
            pending.remove(name)
            progress = True
        if not progress:
            if defer_missing:
                break
            details = {name: list(registry[name]["sources"]) for name in sorted(pending)}
            message = f"Derived parameters have unresolved or cyclic sources: {details}."
            raise ValueError(message)
    return resolved
