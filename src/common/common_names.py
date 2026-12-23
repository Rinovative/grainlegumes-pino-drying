"""Render numbers and text as compact, path-safe name tokens.

Responsibilities:
  - Render finite numeric settings as lexical tokens without dots or signs
  - Render switch values and labels as lowercase hyphenated text tokens

Design principles:
  - Tokens are deterministic pure functions of their input
  - Tokens are readable name parts, never scientific identity
  - Non-finite or non-numeric numbers fail instead of producing ambiguous names

This module does NOT:
  - Compose, validate, or bound complete path components. ``paths`` owns that
  - Decide which settings appear in a name. Naming owners in their domains do
"""

import decimal
import math
import re

# Magnitudes below the floor or from the ceiling on read in exponent form, so a learning rate or a large weight keeps its digits short.
_POSITIONAL_FLOOR = 0.01
_POSITIONAL_CEILING = 1000


def _exponent_text(text: str) -> str:
    """Rewrite a shortest-digit number text as ``<mantissa>e<exponent>`` without zero padding or ``+``."""
    # Construction and as_tuple() are exact, whereas Decimal arithmetic such as normalize() rounds under the caller's context.
    parts = decimal.Decimal(text).as_tuple()
    digits = "".join(map(str, parts.digits))
    exponent = int(parts.exponent) + len(digits) - 1
    significant = digits.rstrip("0")
    mantissa = significant[0] + (f".{significant[1:]}" if len(significant) > 1 else "")
    return f"{'-' if parts.sign else ''}{mantissa}e{exponent}"


def number_token(value: object, *, precision: int | None = None) -> str:
    """Render a finite numeric setting as a safe compact name token.

    Parameters
    ----------
    value : object
        Finite ``int`` or ``float``; booleans are rejected.
    precision : int | None, optional
        Fixed number of decimals applied before trailing zeros are stripped.

    Returns
    -------
    str
        Token without trailing zeros where ``.`` becomes ``p`` and ``-`` becomes
        ``minus``, for example ``0.495`` -> ``0p495``. Without ``precision`` a
        nonzero magnitude below 0.01 or of 1000 or more, or a value whose ``str`` is in
        exponent form, reads as the shortest mantissa, ``e`` or ``em`` for a negative
        exponent, and the exponent: ``3.88e-4`` -> ``3p88em4``, ``0.001`` -> ``1em3``,
        ``1000`` -> ``1e3``, ``2500.0`` -> ``2p5e3``, ``-1e4`` -> ``minus1e4``; 0.01 to below
        1000 stays positional (``999`` -> ``999``).

    Raises
    ------
    ValueError
        If ``value`` is not a finite number.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        message = f"Name numbers must be finite numbers, got {value!r}."
        raise ValueError(message)
    text = format(value, f".{precision}f") if precision is not None else str(value)
    if precision is None and ("e" in text or 0 < abs(value) < _POSITIONAL_FLOOR or abs(value) >= _POSITIONAL_CEILING):
        text = _exponent_text(text)
    elif "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", "p").replace("e-", "em").replace("-", "minus")


def text_token(value: object) -> str:
    """Render a switch value lexically; scientific identity retains the exact value.

    Booleans become ``yes``/``no`` and numbers use :func:`number_token`. Other
    values are lowercased, runs outside ``[a-z0-9-]`` collapse to one hyphen, and
    an empty result becomes ``none``.
    """
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return number_token(value)
    return re.sub(r"[^a-z0-9-]+", "-", str(value).lower()).strip("-") or "none"
