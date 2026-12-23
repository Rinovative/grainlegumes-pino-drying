"""Protect the shared number and text name tokens that compose readable path names.

Responsibilities:
  - Check number tokens for integers, decimals, signs, fixed precision, exponent form, decimal-context independence and rejected values
  - Check text tokens for booleans, numbers and free text

Design principles:
  - Tokens are deterministic and path-safe so that names never depend on runtime state

This module does NOT:
  - Compose complete names or validate path components
"""

from __future__ import annotations

import decimal
import math

import pytest

from src import common


@pytest.mark.parametrize(
    ("value", "precision", "expected"),
    [
        (4, None, "4"),
        (1.0, None, "1"),
        (0.495, None, "0p495"),
        (-0.5, None, "minus0p5"),
        (0.49513182, 3, "0p495"),
        (2.0, 3, "2"),
        (0.0005, 4, "0p0005"),
    ],
)
def test_number_token_strips_trailing_zeros_and_replaces_dot_and_sign(value: float, precision: int | None, expected: str) -> None:
    """Numbers become dot-free, sign-free tokens with optional fixed precision."""
    assert common.names.number_token(value, precision=precision) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (3.88e-4, "3p88em4"),
        (1e-05, "1em5"),
        (1.2e-10, "1p2em10"),
        (0.001, "1em3"),
        (-3.88e-4, "minus3p88em4"),
        (0.01, "0p01"),
        (0.05, "0p05"),
        (168, "168"),
        (999, "999"),
        (0.0, "0"),
        (1000, "1e3"),
        (10000.0, "1e4"),
        (2500.0, "2p5e3"),
        (-2500, "minus2p5e3"),
        (1e16, "1e16"),
        (1.5e16, "1p5e16"),
    ],
)
def test_number_token_writes_small_and_large_magnitudes_in_exponent_form(value: float, expected: str) -> None:
    """Below 0.01, from 1000 or in exponent text a number reads mantissa, ``e`` or ``em`` and an unpadded exponent; in between it stays positional."""
    assert common.names.number_token(value) == expected


def test_number_token_exponent_form_ignores_the_decimal_context() -> None:
    """A reduced decimal precision neither merges nearby exponent tokens nor changes the caller's context."""
    with decimal.localcontext(prec=2) as context:
        before = repr(context)
        assert [common.names.number_token(value) for value in (0.00391, 0.00392)] == ["3p91em3", "3p92em3"]
        assert repr(context) == before


@pytest.mark.parametrize("value", [math.nan, True, "3"])
def test_number_token_rejects_non_finite_and_non_numbers(value: object) -> None:
    """Booleans, text and non-finite floats never become ambiguous name tokens."""
    with pytest.raises(ValueError, match="finite numbers"):
        common.names.number_token(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, "yes"), (False, "no"), (0.25, "0p25"), ("Soft Gating!", "soft-gating"), ("", "none")],
)
def test_text_token_is_lexical(value: object, expected: str) -> None:
    """Switch values render as lowercase hyphenated tokens, numbers as number tokens."""
    assert common.names.text_token(value) == expected
