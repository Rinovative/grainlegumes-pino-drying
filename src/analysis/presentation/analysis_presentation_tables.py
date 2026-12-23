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
  - A snapshot refuses ordinary mutation at every depth, so a shared document cannot change for every table at once; it
    stays a ``dict`` or ``list`` for equality, JSON encoding and the existing list-versus-tuple shape checks
  - Fail closed through one whitelist: immutable leaves are shared, every other object (arrays, dataclass instances,
    Enum members, runtime handles) is refused

This module does NOT:
  - Define the record types of a table family, which their owning packages declare
  - Validate, persist or delegate any row or metadata content
  - Pickle a snapshot or copy it into a new object: a copy or deep copy is the snapshot itself, and a changed document
    is built from plain copies of the changed branches and snapshotted again

Notes:
  Whitelist, applied at every depth:
    - A dataclass instance is refused first, whatever it subclasses: its fields could hold mutable state.
    - Containers: mappings, lists, plain tuples, sets and frozensets. Mapping keys and set members are shared as they are,
      so each must be a leaf.
    - Leaves, shared unchanged: None, bool, int, float, complex, str and bytes of exactly these types, numpy scalars except
      structured ones, PurePath, date (datetime and pandas Timestamp included) and time, each only of a type numpy,
      pathlib, datetime or pandas defines, since a subclass defined elsewhere may carry mutable instance state. No
      maintained document holds an Enum member, whose value could be a mutable container, so Enum members are refused.
    - A snapshot mapping or list of exactly the snapshot type is reused, never copied again.

"""

import dataclasses
import datetime
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePath
from types import MappingProxyType, NoneType
from typing import Any, NoReturn, Self

import numpy as np
import pandas as pd

_EXACT_LEAVES = frozenset({NoneType, bool, int, float, complex, str, bytes})  # leaves only as exactly these types
_LEAF_FAMILIES = (np.generic, PurePath, datetime.date, datetime.time)  # leaves together with their library subclasses
_LEAF_LIBRARIES = frozenset({"numpy", "pathlib", "datetime", "pandas"})  # a subclass defined elsewhere may add mutable state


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


class _SnapshotDict(dict[Hashable, Any]):
    """Read-only ``dict`` holding snapshotted values."""

    __slots__ = ()

    def __new__(cls, items: Iterable[tuple[Hashable, Any]] = (), /) -> Self:
        """Fill the new mapping once from already snapshotted items."""
        instance = super().__new__(cls)
        dict.update(instance, items)
        return instance

    def __init__(self, _items: object = (), /) -> None:
        """Keep the content fixed by ``__new__``."""

    def __copy__(self) -> Self:
        """Return the snapshot itself: it cannot change, so a copy may share it."""
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> Self:
        """Return the snapshot itself: every value inside is immutable, so a deep copy may share it."""
        return self

    __setitem__ = __delitem__ = update = pop = popitem = clear = setdefault = __ior__ = _refuse


class _SnapshotList(list[Any]):
    """Read-only ``list`` holding snapshotted values."""

    __slots__ = ()

    def __new__(cls, items: Iterable[Any] = (), /) -> Self:
        """Fill the new list once from already snapshotted items."""
        instance = super().__new__(cls)
        list.extend(instance, items)
        return instance

    def __init__(self, _items: object = (), /) -> None:
        """Keep the content fixed by ``__new__``."""

    def __copy__(self) -> Self:
        """Return the snapshot itself: it cannot change, so a copy may share it."""
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> Self:
        """Return the snapshot itself: every value inside is immutable, so a deep copy may share it."""
        return self

    __setitem__ = __delitem__ = append = extend = insert = remove = pop = clear = sort = reverse = __iadd__ = __imul__ = _refuse


def _is_leaf(value: object) -> bool:
    """Return whether ``value`` is an immutable leaf of the whitelist (module notes)."""
    if type(value) in _EXACT_LEAVES:
        return True
    if isinstance(value, np.void) or dataclasses.is_dataclass(value):  # a structured scalar can write through to its array
        return False
    return isinstance(value, _LEAF_FAMILIES) and type(value).__module__.partition(".")[0] in _LEAF_LIBRARIES


def _refusal(value: object) -> TypeError:
    """Return the refusal of an object outside the whitelist."""
    msg = (
        f"{type(value).__name__} cannot be part of a scientific document snapshot, which holds only containers and immutable "
        "leaves and only leaves as mapping keys and set members; keep runtime objects in their owner's own field."
    )
    return TypeError(msg)


def _require_leaves(members: Iterable[object]) -> None:
    """Refuse a mapping key or set member that is no immutable leaf, since the snapshot shares it as it is."""
    for member in members:
        if not _is_leaf(member):
            raise _refusal(member)


def _snapshot(value: Any) -> Any:
    """Return the read-only form of one value within the whitelist (module notes)."""
    if type(value) in {_SnapshotDict, _SnapshotList}:
        return value
    if dataclasses.is_dataclass(value):
        raise _refusal(value)
    if isinstance(value, Mapping):
        _require_leaves(value)
        return _SnapshotDict((key, _snapshot(item)) for key, item in value.items())
    if isinstance(value, list):
        return _SnapshotList(_snapshot(item) for item in value)
    if type(value) is tuple:
        items = tuple(_snapshot(item) for item in value)
        return value if all(new is old for new, old in zip(items, value, strict=True)) else items
    if isinstance(value, set | frozenset):
        _require_leaves(value)
        return frozenset(value)
    if _is_leaf(value):
        return value
    raise _refusal(value)


def snapshot_document(document: Mapping[str, Any]) -> Mapping[str, Any]:
    """
    Detach a nested scientific document once into a read-only snapshot that tables may share by reference.

    Parameters
    ----------
    document : Mapping[str, Any]
        Provenance, run config or summary, scaling or split evidence, cut evidence, Dataset manifest or batch identity,
        built from containers and leaves of the whitelist (module notes).

    Returns
    -------
    Mapping[str, Any]
        A ``dict`` whose mappings and lists are read-only at every depth; plain tuples stay tuples, sets become
        frozensets and leaves are shared. A snapshot passed in, or held as a child, is reused unchanged.

    Raises
    ------
    TypeError
        If ``document`` is no mapping or holds an object outside the whitelist at any depth.

    """
    if not isinstance(document, Mapping):
        raise _refusal(document)
    snapshot: Mapping[str, Any] = _snapshot(document)
    return snapshot


def detach_record_fields(record: object, *, documents: Iterable[str] = (), maps: Iterable[str] = ()) -> None:
    """
    Replace the named fields of a frozen record by their read-only forms, from the record's ``__post_init__``.

    A document field, or each document of a tuple field, becomes its snapshot (:func:`snapshot_document`), reused when it
    is one already; a small flat typed map becomes a read-only copy. ``None`` stays. So no record shares a container its
    constructor's caller can still change, whoever constructs it, ``dataclasses.replace`` included.

    Raises
    ------
    TypeError
        If a document holds an object outside the snapshot whitelist.

    """
    for name in documents:
        value = getattr(record, name)
        if isinstance(value, tuple):
            object.__setattr__(record, name, tuple(snapshot_document(entry) for entry in value))
        elif value is not None:
            object.__setattr__(record, name, snapshot_document(value))
    for name in maps:
        if (value := getattr(record, name)) is not None:
            object.__setattr__(record, name, MappingProxyType(dict(value)))
