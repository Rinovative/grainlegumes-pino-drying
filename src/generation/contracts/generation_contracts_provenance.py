"""Validate central scientific sources and effective parameter provenance.

Responsibilities:
  - Validate one source register with unique keys
  - Require a known evidence class and known sources of every provenance record
  - Expand source references for resolved inspection without duplicating citations

Design principles:
  - Scientific interpretation is explicit in canonical provenance records
  - Descriptive text (method, verification, applicability, note) is carried unchanged
  - Atomic-record components inherit their complete record provenance

This module does NOT:
  - Search for evidence, invent derivations, or change scientific values
  - Decide material roles, sampling supports, or parameter-OOD applicability
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, Final

EVIDENCE_CLASSES: Final = (
    "literature_direct",
    "literature_fit",
    "literature_transfer",
    "literature_convention_conversion",
    "official_industry_target",
    "project_baseline",
    "engineering_estimate",
    "engineering_conversion",
    "engineering_inversion",
    "calibration_prior",
    "hierarchical_engineering_prior",
    "synthetic_design",
    "derived",
    "coupled_record",
)
REPRODUCED_VERIFICATION: Final = "mathematically_reproduced"
SOURCE_REQUIRED_EVIDENCE_CLASSES: Final = frozenset(
    {
        "coupled_record",
        "literature_convention_conversion",
        "literature_direct",
        "literature_fit",
        "literature_transfer",
        "official_industry_target",
    }
)
_SOURCE_KEYS: Final = {"source_key", "citation", "identifier", "canonical_locator", "alternate_locators", "source_type"}


def _mapping(value: Any, *, label: str) -> dict[str, Any]:
    """Return one isolated mapping with string keys."""
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        message = f"{label} must be a mapping with string keys."
        raise TypeError(message)
    return copy.deepcopy(dict(value))


def _exact_keys(value: Mapping[str, Any], *, required: set[str], optional: set[str], label: str) -> None:
    """Require all declared keys and reject unknown provenance structure."""
    missing = sorted(required.difference(value))
    unknown = sorted(set(value).difference(required | optional))
    if missing or unknown:
        message = f"{label} keys are invalid: missing={missing}, unknown={unknown}."
        raise ValueError(message)


def validate_source_registry(value: Any) -> dict[str, dict[str, Any]]:
    """Validate one central source registry and return it keyed by source key."""
    config = _mapping(value, label="generation source registry")
    _exact_keys(
        config,
        required={"schema_kind", "sources"},
        optional=set(),
        label="generation source registry",
    )
    if config["schema_kind"] != "generation_sources":
        message = "Unsupported generation source-registry schema."
        raise ValueError(message)
    raw_sources = config["sources"]
    if not isinstance(raw_sources, list) or not raw_sources:
        message = "generation source registry.sources must be a non-empty list."
        raise TypeError(message)
    sources: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(raw_sources):
        label = f"generation source registry.sources[{index}]"
        source = _mapping(raw, label=label)
        _exact_keys(source, required=_SOURCE_KEYS, optional=set(), label=label)
        source_key = str(source["source_key"])
        if source_key in sources:
            message = f"Duplicate scientific source key {source_key!r}."
            raise ValueError(message)
        sources[source_key] = source
    return sources


def resolve_provenance(
    value: Any,
    *,
    sources: Mapping[str, Mapping[str, Any]],
    label: str,
) -> dict[str, Any]:
    """Return one provenance record of a known evidence class with its complete referenced source records."""
    provenance = _mapping(value, label=label)
    _exact_keys(
        provenance,
        required={"evidence", "source_refs"},
        optional={"method", "verification", "applicability", "note"},
        label=label,
    )
    evidence, source_refs = provenance["evidence"], provenance["source_refs"]
    if evidence not in EVIDENCE_CLASSES:
        message = f"{label}.evidence must be one of {list(EVIDENCE_CLASSES)}, got {evidence!r}."
        raise ValueError(message)
    if not isinstance(source_refs, list):
        message = f"{label}.source_refs must be a list of source keys."
        raise TypeError(message)
    unknown_sources = sorted(set(source_refs).difference(sources))
    if unknown_sources:
        message = f"{label}.source_refs contains unknown keys {unknown_sources}."
        raise ValueError(message)
    if not source_refs and evidence in SOURCE_REQUIRED_EVIDENCE_CLASSES:
        message = f"{label}.source_refs must identify evidence for {evidence!r}."
        raise ValueError(message)
    provenance["sources"] = [copy.deepcopy(dict(sources[source_ref])) for source_ref in source_refs]
    return provenance
