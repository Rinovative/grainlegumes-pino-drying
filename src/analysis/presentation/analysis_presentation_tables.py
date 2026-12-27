"""Own the generic pair of analysis table rows and their typed scientific metadata.

Responsibilities:
  - Pair one pandas row table with one immutable metadata record that travels beside it
  - Give every analysis table family one shared, explicit container instead of ``DataFrame.attrs``
  - Detach incoming rows (a caller's frame, a read Parquet table) from incidental pandas ``attrs`` before a table pairs them
  - Detach a nested scientific document (provenance, run config and summary, scaling, split, manifest) once into a
    read-only snapshot that every table of a run can share by reference
  - Hold a record's documents as snapshots and its small typed maps as read-only copies, whoever constructs the record

Design principles:
  - The pair carries no pandas behavior: pandas operations act on ``rows`` and a derivation re-pairs its rows explicitly
  - The metadata type is covariant, so a table of a specific record is usable where a table of a base record is expected
  - Frozen metadata does not make the rows immutable; session admission and payload guards keep their own authority
  - A pair compares by identity, never by comparing frames
  - Detached rows share the caller's data and never change the caller's frame or its attrs
  - A snapshot refuses ordinary mutation of its mappings and lists at every depth and stays a ``dict`` or ``list`` for
    equality and JSON encoding; every other value is shared as it is

This module does NOT:
  - Define the record types of a table family, which their owning packages declare
  - Validate, persist or delegate any row or metadata content
  - Copy a snapshot: a copy or deep copy is the snapshot itself, and a changed document is built from plain copies of the
    changed branches and snapshotted again
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, NoReturn, Self

import pandas as pd


@dataclass(frozen=True, slots=True, eq=False)
class AnalysisTable[M]:
    """One row table and the typed metadata record that describes it; the checker infers ``M`` covariant from the frozen field."""

    rows: pd.DataFrame
    metadata: M


def detached_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """
    Return incoming rows as a new frame without pandas ``attrs``, for a table to pair, leaving the caller's frame unchanged.

    Pandas deep-copies a frame's ``attrs`` into every column it hands out, so incidental attrs of a caller's or a read frame
    would travel with the table and could fail any column access. The constructor shares the caller's data, which pandas
    copies on write, and starts with empty attrs without copying the caller's.

    Raises
    ------
    TypeError
        If ``rows`` is no pandas DataFrame.

    """
    if not isinstance(rows, pd.DataFrame):
        msg = f"Analysis table rows must be a pandas DataFrame, got {type(rows).__name__}."
        raise TypeError(msg)
    return pd.DataFrame(rows)


def _refuse(self: object, *_args: object, **_kwargs: object) -> NoReturn:
    """Refuse an in-place change of a snapshot; bound as each mutating method."""
    msg = (
        f"{type(self).__name__} is a read-only snapshot of a shared scientific document; copy the changed branches into plain "
        "containers and pass the result to snapshot_document()."
    )
    raise TypeError(msg)


class _SnapshotDict(dict[Any, Any]):
    """Read-only ``dict`` of snapshotted values, which a copy shares."""

    __slots__ = ()

    def __copy__(self) -> Self:
        """Return the snapshot itself."""
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> Self:
        """Return the snapshot itself."""
        return self

    __setitem__ = __delitem__ = update = pop = popitem = clear = setdefault = __ior__ = _refuse


class _SnapshotList(list[Any]):
    """Read-only ``list`` of snapshotted values, which a copy shares."""

    __slots__ = ()

    def __copy__(self) -> Self:
        """Return the snapshot itself."""
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> Self:
        """Return the snapshot itself."""
        return self

    __setitem__ = __delitem__ = append = extend = insert = remove = pop = clear = sort = reverse = __iadd__ = __imul__ = _refuse


def _snapshot(value: Any) -> Any:
    """Return the read-only form of one mapping, list or tuple, or any other value as it is; an existing snapshot is reused."""
    if isinstance(value, _SnapshotDict | _SnapshotList):
        return value
    if isinstance(value, Mapping):
        return _SnapshotDict((key, _snapshot(item)) for key, item in value.items())
    if isinstance(value, list):
        return _SnapshotList(_snapshot(item) for item in value)
    if type(value) is tuple:
        return tuple(_snapshot(item) for item in value)
    return value


def snapshot_document(document: Mapping[str, Any]) -> Mapping[str, Any]:
    """Detach a nested scientific document (a provenance, run config, split or manifest) into a read-only snapshot tables may share."""
    snapshot: Mapping[str, Any] = _snapshot(document)
    return snapshot


def detach_record_fields(record: object, *, documents: Iterable[str] = (), maps: Iterable[str] = ()) -> None:
    """
    Replace the named fields of a frozen record by their read-only forms, from the record's ``__post_init__``.

    A document field, or each document of a tuple field, becomes its snapshot (:func:`snapshot_document`), reused when it
    is one already; a small flat typed map becomes a read-only copy. ``None`` stays. So no record shares a container its
    constructor's caller can still change, whoever constructs it, ``dataclasses.replace`` included.
    """
    for name in documents:
        object.__setattr__(record, name, _snapshot(getattr(record, name)))
    for name in maps:
        if (value := getattr(record, name)) is not None:
            object.__setattr__(record, name, MappingProxyType(dict(value)))
