"""Protect the shared number and text name tokens that compose readable path names.

Responsibilities:
  - Check number tokens for integers, decimals, signs, fixed precision, exponent form and rejected values
  - Check text tokens for booleans, numbers and free text

Design principles:
  - Tokens are deterministic and path-safe so that names never depend on runtime state

This module does NOT:
  - Compose complete names or validate path components
"""

from __future__ import annotations

import math

import pytest

from src import common


@pytest.mark.parametrize(
    ("value", "precision", "expected"),
    [
        (4, None, "4"),
        (1.0, None, "1"),
        (-0.5, None, "minus0p5"),
        (0.49513182, 3, "0p495"),
        (0.0005, 4, "0p0005"),
        (0.0, None, "0"),
        (0.01, None, "0p01"),
        (999, None, "999"),
        (3.88e-4, None, "3p88em4"),
        (-1e-05, None, "minus1em5"),
        (0.001, None, "1em3"),
        (1000, None, "1e3"),
        (2500.0, None, "2p5e3"),
        (1.5e16, None, "1p5e16"),
    ],
)
def test_number_token_replaces_dot_and_sign_and_shortens_small_and_large_magnitudes(value: float, precision: int | None, expected: str) -> None:
    """Below 0.01 and from 1000 a number reads mantissa, ``e`` or ``em`` and exponent unless its precision is fixed; in between it is positional."""
    assert common.names.number_token(value, precision=precision) == expected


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
