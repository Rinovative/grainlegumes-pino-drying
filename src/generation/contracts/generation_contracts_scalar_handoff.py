"""Define the exact transient scalar handoff from a case to COMSOL.

Responsibilities:
  - Build the ordered 14-field runtime handoff from the sampled values and units of a case
  - Format scalars and COMSOL parameter expressions without losing precision

Design principles:
  - Only case-dependent values actually supplied at runtime enter the handoff
  - One canonical order is reused without fixed-value or derived aliases

This module does NOT:
  - Sample scientific values, generate schedules, or execute COMSOL
  - Verify the rendered `scalars.csv`; its bytes are bound by the input identities of the case
  - Define learned Dataset scalar views or mutable production inventories

Notes:
  Schema ownership:
    - Ordered field names and units come from `generation_contracts_profiles`; this module adds case-dependent ownership labels.

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from . import generation_contracts_profiles as profiles

if TYPE_CHECKING:
    from collections.abc import Mapping

SCALAR_HANDOFF_OWNER: Final = "case_dependent"
_UNSAFE_LIST_CHARACTERS = frozenset({",", "\n", "\r", "\x00"})


@dataclass(frozen=True, slots=True)
class ScalarHandoffEntry:
    """One scalar value in canonical handoff order."""

    name: str
    value: float
    unit: str
    owner: str

    def as_dict(self) -> dict[str, str | float]:
        """Return the portable persisted entry representation."""
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "owner": self.owner,
        }


def _finite_scalar(value: Any, *, name: str) -> float:
    """Coerce one non-Boolean finite scalar."""
    if isinstance(value, bool):
        message = f"Scalar handoff value {name!r} must be numeric, not Boolean."
        raise TypeError(message)
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        message = f"Scalar handoff value {name!r} is not numeric."
        raise TypeError(message) from error
    if not math.isfinite(number):
        message = f"Scalar handoff value {name!r} must be finite."
        raise ValueError(message)
    return number


def format_scalar_number(value: Any) -> str:
    """Format one finite scalar with locale-independent round-trip precision."""
    return format(_finite_scalar(value, name="serialized_value"), ".17g")


def format_comsol_parameter(entry: ScalarHandoffEntry) -> str:
    """Format one runtime parameter without ambiguous list syntax."""
    number = format_scalar_number(entry.value)
    for label, token in (("name", entry.name), ("unit", entry.unit), ("value", number)):
        if not token or any(character in token for character in _UNSAFE_LIST_CHARACTERS):
            message = f"COMSOL scalar {label} contains unsafe list syntax: {token!r}."
            raise ValueError(message)
    if any(character in entry.name for character in "[]") or any(character in entry.unit for character in "[]"):
        message = "COMSOL scalar names and units cannot contain square brackets."
        raise ValueError(message)
    return number if entry.unit == "1" else f"{number}[{entry.unit}]"


def build_transient_scalar_entries(
    values: Mapping[str, Any],
    units: Mapping[str, str],
) -> tuple[ScalarHandoffEntry, ...]:
    """Build the canonical transient runtime handoff from resolved case mappings."""
    entries: list[ScalarHandoffEntry] = []
    for name, unit in zip(profiles.TRANSIENT_SCALAR_INPUT_FIELDS, profiles.TRANSIENT_SCALAR_INPUT_UNITS, strict=True):
        if name not in values:
            message = f"Required scalar handoff value {name!r} is unresolved."
            raise ValueError(message)
        if units.get(name) != unit:
            message = f"Scalar handoff unit of {name!r} must be {unit!r}, got {units.get(name)!r}."
            raise ValueError(message)
        entries.append(ScalarHandoffEntry(name=name, value=_finite_scalar(values[name], name=name), unit=unit, owner=SCALAR_HANDOFF_OWNER))
    return tuple(entries)
