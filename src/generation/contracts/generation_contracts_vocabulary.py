"""Define immutable design and Dataset-membership vocabulary.

Responsibilities:
  - Declare the typed ID-membership identifiers
  - Own the design kinds of a material and their canonical order

Design principles:
  - Vocabulary has no case-planning or runtime dependencies
  - Resolved configuration reuses these values without duplicating them

This module does NOT:
  - Load configuration, assign membership, or plan cases
"""

from __future__ import annotations

from typing import Literal, TypeAlias

IdMembership: TypeAlias = Literal["train", "validation", "id_test"]  # noqa: UP040 -- public runtime aliases must remain their concrete typing or class objects

ID_MEMBERSHIPS: tuple[IdMembership, ...] = ("train", "validation", "id_test")
# A Source batch's sampling regime is its design kind: one fixed Sobol design per material for the first three, and for
# parameter_ood the twins of the test design, whose cases it directly follows.
DESIGN_KINDS = ("train", "validation", "test", "parameter_ood")
