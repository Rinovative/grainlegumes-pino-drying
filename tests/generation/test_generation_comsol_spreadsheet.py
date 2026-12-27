"""COMSOL Spreadsheet parsing and mapping regressions.

Responsibilities:
  - Check spreadsheet numeric rows, units, metadata, and temporal grouping admission

Design principles:
  - Malformed headers and incomplete state groups fail clearly

This module does NOT:
  - Invoke COMSOL or publish converted scientific packages
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from src.generation.contracts import generation_contracts_comsol_spreadsheet as spreadsheet

if TYPE_CHECKING:
    from pathlib import Path

_TEMPORAL_UNITS = {"t": "h", "x": "m", "y": "m", "T": "K", "mt.phi": "1", "w_surf": "kg/m^3", "w_int": "kg/m^3"}


def _wide_header(times: tuple[float, ...]) -> list[str]:
    """Return compact native COMSOL temporal descriptors."""
    return [f"{source} ({unit}) @ t={state_time:g}" for state_time in times for source, unit in _TEMPORAL_UNITS.items()]


def test_real_steady_spreadsheet_retains_every_numeric_row(tmp_path: Path) -> None:
    """Reproduce the real percent-prefixed header and row-count failure."""
    header = "x (m),y (m),Kxx (m^2),Kxy (m^2),Kyy (m^2),eps_bed,p_in_bc (Pa),p (Pa),u (m/s),v (m/s)"
    units = {"x": "m", "y": "m", "Kxx": "m^2", "Kxy": "m^2", "Kyy": "m^2", "eps_bed": "1", "p_in_bc": "Pa", "p": "Pa", "u": "m/s", "v": "m/s"}
    path = tmp_path / "stationary_fields.csv"
    path.write_text(
        f"""% Model,model.mph
% Version,COMSOL 6.4.0.293
% Date,"Aug 12 2026, 05:58"
% Dimension,2
% Nodes,3
% Expressions,10
% Description,"x-coordinate,y-coordinate,..."
% Length unit,m
% {header}
0,0,1e-9,0,2e-9,0.35,750,0,0.5,0
0.003,0,1.1e-9,0,2.1e-9,0.36,751,1,0.6,0
0.006,0,1.2e-9,0,2.2e-9,0.37,752,2,0.7,0
""",
        encoding="utf-8",
    )

    table = spreadsheet.read_comsol_spreadsheet(path, delimiter=",", expected_units=units)

    assert table.raw_header == tuple(header.split(","))
    assert table.canonical_header == tuple(units)
    assert (table.metadata["Nodes"], table.metadata["Expressions"]) == (3, 10)
    assert table.values is not None
    assert table.shape == table.values.shape == (3, 10)
    np.testing.assert_array_equal(table.values[0], [0, 0, 1e-9, 0, 2e-9, 0.35, 750, 0, 0.5, 0])
    np.testing.assert_array_equal(table.values[-1], [0.006, 0, 1.2e-9, 0, 2.2e-9, 0.37, 752, 2, 0.7, 0])


def test_unit_normalization_preserves_expression_parentheses_and_conflicts() -> None:
    """Strip only exact declared units and preserve dimensionless expressions."""
    columns = (  # raw header, declared source, declared unit, canonical header
        ("comp1.maxop_bed(comp1.T) (K)", "comp1.maxop_bed(comp1.T)", "K", "comp1.maxop_bed(comp1.T)"),
        ("comp1.minop_bed(comp1.mt.phi)", "comp1.minop_bed(comp1.mt.phi)", "1", "comp1.minop_bed(comp1.mt.phi)"),
        ("mt.phi (1)", "mt.phi", "1", "mt.phi"),
        ("x (cm)", "x", "m", "x (cm)"),
    )
    raw, sources, units, canonical = zip(*columns, strict=True)
    assert spreadsheet.canonicalize_header(raw, expected_units=dict(zip(sources, units, strict=True))) == canonical


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("% Nodes,2\n% Expressions,1\n% x (m)\n0\n1\n2\n", "Nodes metadata"),
        ("% Nodes,3\n% Expressions,2\n% x (m)\n0\n1\n2\n", "Expressions metadata"),
        ('% Description,"x-coordinate,y-coordinate"\n0,1\n2,3\n', "Could not identify"),
        ("% x (m)\n0\n% unexpected\n1\n", "Unexpected comment record"),
    ],
    ids=["row-count", "width", "no-column-header", "comment-after-data"],
)
def test_a_spreadsheet_that_contradicts_its_own_records_is_refused(tmp_path: Path, content: str, match: str) -> None:
    path = tmp_path / "invalid.csv"
    path.write_text(f"% Model,model.mph\n{content}", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        spreadsheet.read_comsol_spreadsheet(path, delimiter=",", expected_units={"x": "m"})


@pytest.mark.parametrize(
    ("header", "repeated_temporal_descriptors", "admitted"),
    [("T (K) @ t=27,T (K) @ t=27", True, True), ("T (K) @ t=27,T (K) @ t=27", False, False), ("x (m),x (m)", True, False)],
    ids=["temporal_descriptor_admitted", "temporal_descriptor_by_default", "plain_name"],
)
def test_header_admits_repeated_temporal_descriptors_only_on_request(
    tmp_path: Path, header: str, repeated_temporal_descriptors: bool, admitted: bool
) -> None:
    """A temporal caller may leave repeated temporal descriptors to temporal grouping; every other repeated header name fails closed."""
    path = tmp_path / "repeated.csv"
    path.write_text(f"% Model,model.mph\n% {header}\n0,1\n", encoding="utf-8")

    def read() -> spreadsheet.ComsolSpreadsheetTable:
        return spreadsheet.read_comsol_spreadsheet(path, delimiter=",", repeated_temporal_descriptors=repeated_temporal_descriptors)

    if admitted:
        assert read().raw_header == ("T (K) @ t=27", "T (K) @ t=27")
        return
    with pytest.raises(ValueError, match="duplicate fields"):
        read()


def test_temporal_descriptor_preserves_expression_and_header_precision() -> None:
    """Parse only the trailing declared unit and temporal suffix."""
    source = "comp1.some_expression(a(b))"
    descriptor = spreadsheet.parse_temporal_column_descriptor(f"{source} (kg/s) @ t=50.601", expected_units={source: "kg/s"})
    assert (descriptor.source, descriptor.unit, descriptor.state_time) == (source, "kg/s", 50.601)
    assert descriptor.state_time_text_atol == pytest.approx(0.0005)


@pytest.mark.parametrize(
    ("header", "match"),
    [
        (_wide_header((0.0,))[:-1], "incomplete"),
        (_wide_header((1.0, 0.0)), "strictly increasing"),
        (["T (degC) @ t=0"], "exact declared unit"),
        (["T (K) @ t=broken"], "Malformed"),
    ],
    ids=["missing-column", "decreasing-times", "other-unit", "malformed-time"],
)
def test_temporal_grouping_rejects_malformed_or_incomplete_states(header: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        spreadsheet.group_temporal_columns(header, expected_units=_TEMPORAL_UNITS)
