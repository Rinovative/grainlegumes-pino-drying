"""Exact transient scalar handoff from a case to COMSOL.

Responsibilities:
  - Check the ordered runtime fields with their units and owner, and the refusal of a missing, non-finite or wrongly united value
  - Check the round-trip number format and the refusal of ambiguous COMSOL list syntax

Design principles:
  - The sampled values of a case are the one source of its handoff

This module does NOT:
  - Generate schedules or execute the COMSOL builder
"""

from __future__ import annotations

from typing import Any

import pytest

from src.generation.contracts import generation_contracts_profiles as profiles
from src.generation.contracts import generation_contracts_scalar_handoff as scalar_handoff

_EXPECTED_UNITS = {
    "T_amb": "K",
    "T_init": "K",
    "eps_bed_ref": "1",
    "rho_bu_dry_ref": "kg/m^3",
    "k_gr": "W/(m*K)",
    "cp_gr_dry": "J/(kg*K)",
    "X_target_wb": "1",
    "r_surf_0": "1/s",
    "r_int_surf": "1",
    "f_surf": "1",
    "E_a": "J/mol",
    "A_osw": "1",
    "B_osw": "1/K",
    "C_osw": "1",
}
_VALUES = {name: float(index) + 0.125 for index, name in enumerate(_EXPECTED_UNITS, start=1)}


def test_the_handoff_holds_the_registered_fields_in_order_with_their_sampled_values() -> None:
    """Protect the exact 14-field runtime handoff; a further sampled value stays out of it."""
    entries = scalar_handoff.build_transient_scalar_entries({"dT_init": 3.0, **_VALUES}, {"dT_init": "K", **_EXPECTED_UNITS})

    assert tuple(_EXPECTED_UNITS) == profiles.TRANSIENT_SCALAR_INPUT_FIELDS
    assert [entry.as_dict() for entry in entries] == [
        {"name": name, "value": _VALUES[name], "unit": unit, "owner": "case_dependent"} for name, unit in _EXPECTED_UNITS.items()
    ]
    assert scalar_handoff.format_scalar_number(0.1) == "0.10000000000000001"


@pytest.mark.parametrize(
    ("values", "units", "message"),
    [
        ({name: value for name, value in _VALUES.items() if name != "E_a"}, _EXPECTED_UNITS, "'E_a' is unresolved"),
        ({**_VALUES, "E_a": float("nan")}, _EXPECTED_UNITS, "'E_a' must be finite"),
        (_VALUES, {**_EXPECTED_UNITS, "E_a": "kJ/mol"}, "unit of 'E_a' must be 'J/mol'"),
    ],
    ids=("missing", "nan", "unit"),
)
def test_the_handoff_refuses_an_unusable_sampled_value(values: dict[str, Any], units: dict[str, str], message: str) -> None:
    """Refuse a value COMSOL would read wrongly or not at all."""
    with pytest.raises(ValueError, match=message):
        scalar_handoff.build_transient_scalar_entries(values, units)


@pytest.mark.parametrize(("name", "unit"), [("bad,name", "K"), ("valid_name", "bad\nunit"), ("valid_name", "bad[unit]")])
def test_comsol_parameter_format_rejects_ambiguous_list_syntax(name: str, unit: str) -> None:
    """Reject tokens that could alter COMSOL list or unit parsing."""
    entry = scalar_handoff.ScalarHandoffEntry(name=name, value=1.25, unit=unit, owner="case_dependent")
    with pytest.raises(ValueError, match=r"unsafe list syntax|square brackets"):
        scalar_handoff.format_comsol_parameter(entry)
