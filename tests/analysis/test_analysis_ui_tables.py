"""Protect the numeric fills, their key and the index display of styled analysis tables.

Responsibilities:
  - Check that a table is shaded only where its caller opts in, with a key naming the shading, once per grouped table
  - Check that a constant numeric column keeps a pale fill unless the caller switches it off
  - Check that text and boolean cells are never filled and that the fill can be limited to named columns
  - Check that a positional index is hidden and that no index name forms a header row of its own
  - Check that markup in a cell, a row or column label or the row heading is written as text, never interpreted
  - Check that the numbers of one column (one row of a row-local table) share one notation, decided from all its values, that
    both notations round a tie by one decimal rule and that a pandas missing value reads blank

Design principles:
  - The fill and the index are read from the rendered HTML, the only interface the notebooks see

This module does NOT:
  - Check table layout or the row-local colour matrix
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from src.analysis.ui import analysis_ui_tables as tables

if TYPE_CHECKING:
    import ipywidgets as widgets


def _html(box: widgets.VBox) -> str:
    """Return the table HTML of a styled-table widget."""
    return str(cast("Any", box.children[1]).value)


def _heading(box: widgets.VBox) -> str:
    """Return the heading HTML of a styled-table widget."""
    return str(cast("Any", box.children[0]).value)


def _all_html(widget: Any) -> str:
    """Return the HTML of every HTML widget inside ``widget``."""
    return "".join(_all_html(child) for child in widget.children) if hasattr(widget, "children") else str(widget.value)


def test_constant_numeric_columns_are_filled_pale_only_when_shade_constant_holds() -> None:
    """A varying column is always filled; a constant one only with ``shade_constant``."""
    table = pd.DataFrame({"varying": [1.0, 2.0, 3.0], "constant": [5.0, 5.0, 5.0]})
    shaded = _html(tables.styled_dataframe(table, title="t", shade_columns=tuple(table.columns)))
    plain = _html(tables.styled_dataframe(table, title="t", shade_constant=False, shade_columns=tuple(table.columns)))
    rules = [html.split("</style>")[0] for html in (shaded, plain)]  # Styler lists the filled cells as CSS selectors
    assert [rule.count("_col0") for rule in rules] == [len(table)] * 2
    assert [rule.count("_col1") for rule in rules] == [len(table), 0]


def test_only_the_named_columns_are_filled_and_an_empty_cell_stays_empty() -> None:
    """``shade_columns`` limits the fill to its columns; a text cell among the numbers is neither filled nor printed as nan."""
    table = pd.DataFrame({"unit": [1.0, 2.0, 3.0], "ratio": [0.5, "", 2.0]})
    rule = _html(tables.styled_dataframe(table, title="t", shade_columns=("ratio",))).split("</style>")[0]
    assert (rule.count("_col0"), rule.count("_col1")) == (0, 2)
    assert "nan" not in _html(tables.styled_dataframe(table, title="t", shade_columns=("ratio",)))


def test_a_single_row_has_nothing_to_compare_and_stays_unshaded_without_a_key() -> None:
    """A column shades against its own values, so a one-row table (one run, one dataset) carries no fill and no key."""
    single = tables.styled_dataframe(pd.DataFrame({"rmse": [0.1], "mae": [0.05]}), title="t", shade_columns=("rmse", "mae"))
    assert "background-color" not in _html(single)
    assert "Shading" not in _heading(single)


def test_a_column_of_tiny_values_is_not_taken_for_a_constant_one() -> None:
    """Values near 1e-9 differ by a factor of four, so they are filled even without ``shade_constant``."""
    tiny = pd.DataFrame({"tiny": [2.0e-9, 8.0e-9]})
    rule = _html(tables.styled_dataframe(tiny, title="t", shade_constant=False, shade_columns=("tiny",))).split("</style>")[0]
    assert rule.count("_col0") == len(tiny)


def test_a_table_is_shaded_only_where_its_caller_opts_in_with_a_key_and_never_in_text_or_boolean_cells() -> None:
    """By default nothing is filled and no key shows; named columns are filled and keyed, their text and boolean cells never."""
    table = pd.DataFrame({"rmse": [0.1, 0.3], "available": [True, False], "case": ["41", "1"]})
    plain = tables.styled_dataframe(table, title="t")
    assert "background-color" not in _html(plain)
    assert "Shading" not in _heading(plain)
    shaded = tables.styled_dataframe(table, title="t", shade_columns=tuple(table.columns))
    rule = _html(shaded).split("</style>")[0]
    assert (rule.count("_col0"), rule.count("_col1"), rule.count("_col2")) == (2, 0, 0)
    assert "Shading" in _heading(shaded)
    groups = [(name, pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 1.0]}, index=["p", "q"])) for name in ("first", "second")]
    assert _all_html(tables.grouped_styled_dataframes(groups, title="t", row_local=True)).count("Shading") == 1


def test_the_numbers_of_one_column_share_one_notation_decided_from_all_its_values() -> None:
    """Seconds near 1e4 stay positional together, tiny values go scientific together, whole numbers are written whole; text and gaps pass."""
    seconds = [9605.4, 10110.2]
    assert list(map(tables.number_format(seconds), seconds)) == ["9610", "10100"]  # three significant digits, never 9605 beside 1.01e+04
    tiny = [4.8e-3, 1.0e-5, -2.0e-3]
    assert list(map(tables.number_format(tiny), tiny)) == ["4.80e\N{MINUS SIGN}03", "1.00e\N{MINUS SIGN}05", "\N{MINUS SIGN}2.00e\N{MINUS SIGN}03"]
    counts = [249700, 1024]
    assert list(map(tables.number_format(counts), counts)) == ["249,700", "1,024"]
    write = tables.number_format([0.5, "unavailable", None])
    assert [write(value) for value in (0.5, "unavailable", None, float("nan"))] == ["0.500", "unavailable", "", ""]


def test_a_row_local_table_writes_each_row_in_its_own_notation_and_a_plain_one_each_column() -> None:
    """A row-local table's rows are the quantities (runs across), so each row is decided on its own; other tables decide per column."""
    table = pd.DataFrame({"A": [9605.4, 1.0e-5], "B": [10110.2, 2.0e-5]}, index=["time", "tiny"])
    local = _html(tables.styled_dataframe(table, title="t", row_local=True))
    assert "9610" in local
    assert "10100" in local
    assert "1.00e\N{MINUS SIGN}05" in local
    assert "e+04" not in local
    plain = _html(tables.styled_dataframe(table, title="t"))
    assert "9610" not in plain  # column A holds 9605 and 1e-5: the whole column is scientific
    assert "9.61e+03" in plain
    assert "1.00e\N{MINUS SIGN}05" in plain


def test_both_notations_round_a_tie_by_the_decimal_rule_of_significant() -> None:
    """1.285e-5 and 0.1285 are stored a hair above their decimals; both round the decimal half to even (1.28), never the binary float (1.29)."""
    html = _html(tables.styled_dataframe(pd.DataFrame({"tiny": [1.285e-5], "plain": [0.1285]}), title="t"))
    assert "1.28e\N{MINUS SIGN}05" in html
    assert "0.128" in html
    assert "1.29" not in html
    assert "0.129" not in html


def test_a_pandas_missing_value_of_a_nullable_column_reads_blank() -> None:
    """``pd.NA`` in a nullable integer or float column is missing like NaN: a blank cell, never «<NA>»; the other cells keep their notation."""
    table = pd.DataFrame({"count": pd.array([249700, None], dtype="Int64"), "rmse": pd.array([0.5, None], dtype="Float64")})
    html = _html(tables.styled_dataframe(table, title="t"))
    assert "NA>" not in html
    assert "NA&gt;" not in html
    assert "249,700" in html
    assert "0.500" in html


def test_a_positional_index_is_hidden_and_no_index_name_forms_a_header_row_of_its_own() -> None:
    """Row positions 0..n-1 are incidental; named row labels stay visible, but neither axis name gets a header cell."""
    positional = _html(tables.styled_dataframe(pd.DataFrame({"rmse": [0.1, 0.3]}, index=[3, 7]), title="t"))
    assert "row_heading" not in positional
    named = pd.DataFrame({"rmse": [0.1, 0.3]}, index=pd.Index(["FNO", "U-NO"], name="label"))
    for table in (named, named.transpose()):  # a transposed table carries the index name on its columns
        html = _html(tables.styled_dataframe(table, title="t"))
        assert "FNO" in html
        assert ">label</th>" not in html


def test_markup_in_a_cell_or_a_heading_reads_as_text() -> None:
    """A custom run name «FNO <pilot>» as row label, column title and cell, and markup in the row heading, are written literally."""
    name = "FNO <pilot>"
    html = _html(tables.styled_dataframe(pd.DataFrame({name: [name, 0.5]}, index=[name, "U-NO"]), title="t", row_heading="Run <i>"))
    assert "<pilot>" not in html
    assert "<i>" not in html
    assert html.count("FNO &lt;pilot&gt;") == 3
    assert "Run &lt;i&gt;" in html
    assert "0.500" in html
