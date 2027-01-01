"""Resolve configured COMSOL template paths and adjacent digest sidecars.

Responsibilities:
  - Validate one repository-relative configured COMSOL template path
  - Derive and parse the adjacent SHA-256 sidecar
  - Bind the expected digest to the exact template bytes
  - Read the global parameters of a template from its dmodel.xml model tree
  - Read the named expressions and Global Equations ODEs from a resolved template's dmodel.xml model tree

Design principles:
  - Profile YAML owns the concrete path while code owns validation
  - Path containment and byte identity fail closed
  - Sidecar updates are explicit user actions
  - Formulas are parsed only from a template whose bytes match the resolved digest
  - An unreadable model tree, a malformed serialized COMSOL list or a repeated required ODE parameter is refused, never skipped

This module does NOT:
  - Map profile identifiers to files or paths
  - Load profile YAML, update sidecars, or execute COMSOL
  - Decide which template formulas a profile requires; the Generation configuration owns that comparison
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from src import common

_SHA256_PATTERN: Final = re.compile(r"[0-9a-f]{64}")
# A serialized COMSOL string vector of single-element rows: "<count>|1,'<text>'|1,'<text>'...".
_COMSOL_STRING_LIST: Final = re.compile(r"([0-9]+)((?:\|1,'[^']*')*)")
_COMSOL_STRING_ITEM: Final = re.compile(r"\|1,'([^']*)'")
_GLOBAL_EQUATION_PARAMETERS: Final = ("name", "equation", "initialValueU", "initialValueUt")


@dataclass(frozen=True, slots=True)
class ResolvedTemplateIdentity:
    """Bind one configured template locator to its verified byte identity."""

    relative_path: str
    absolute_path: Path
    sidecar_path: Path
    sha256: str


def _safe_relative_path(value: Any, *, label: str, suffix: str | None = None) -> tuple[str, Path]:
    """Return one normalized repository-relative path with no traversal."""
    if not isinstance(value, str) or not value or value.strip() != value or any(character in value for character in ("\x00", "\n", "\r")):
        message = f"{label} must be non-empty text."
        raise ValueError(message)
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path == Path():
        message = f"{label} must be one repository-relative path without '..'."
        raise ValueError(message)
    normalized = path.as_posix()
    if normalized != value or (suffix is not None and path.suffix.lower() != suffix):
        message = f"{label} must be one normalized repository-relative {suffix or 'file'} path."
        raise ValueError(message)
    return normalized, path


def _contained_regular_file(path: Path, *, root: Path, label: str) -> Path:
    """Require one regular file whose resolved target remains in the repository."""
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as error:
        message = f"{label} is missing: {path}"
        raise FileNotFoundError(message) from error
    if not resolved.is_relative_to(root):
        message = f"{label} escapes the repository through its resolved path: {path}"
        raise ValueError(message)
    if not path.is_file():
        message = f"{label} must be a regular file: {path}"
        raise ValueError(message)
    return resolved


def _sidecar_digest(sidecar_path: Path) -> str:
    """Read one digest-only adjacent template identity sidecar."""
    try:
        digest = sidecar_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as error:
        message = f"Could not read COMSOL template identity sidecar: {sidecar_path}"
        raise ValueError(message) from error
    if _SHA256_PATTERN.fullmatch(digest) is None:
        message = f"COMSOL template identity sidecar must contain one lowercase SHA-256 digest: {sidecar_path}"
        raise ValueError(message)
    return digest


def _comsol_string_list(value: str | None, *, label: str) -> tuple[str, ...]:
    """Parse one serialized COMSOL string vector whose declared count matches its rows."""
    match = None if value is None else _COMSOL_STRING_LIST.fullmatch(value)
    items = () if match is None else tuple(_COMSOL_STRING_ITEM.findall(match.group(2)))
    if match is None or int(match.group(1)) != len(items):
        message = f"{label} is not a serialized COMSOL string list: {value!r}"
        raise ValueError(message)
    return items


def _read_model_tree(template: ResolvedTemplateIdentity) -> ET.Element:
    """Parse the ``dmodel.xml`` model tree of one template whose bytes still match the resolved digest."""
    path = template.absolute_path
    if common.serialization.cached_file_sha256(path) != template.sha256:
        message = f"COMSOL template changed after its SHA-256 was resolved, expected {template.sha256}: {path}"
        raise ValueError(message)
    try:
        with zipfile.ZipFile(path) as archive:
            # The template is a repository file bound by its sidecar digest, not foreign input.
            return ET.fromstring(archive.read("dmodel.xml"))  # noqa: S314
    # LookupError covers both a missing dmodel.xml member (KeyError) and a declared encoding Python does not know;
    # NotImplementedError covers a zip feature zipfile lacks, such as the member's compression method.
    except (OSError, LookupError, NotImplementedError, zipfile.BadZipFile, ET.ParseError) as error:
        message = f"COMSOL template has no readable dmodel.xml model tree: {path}"
        raise ValueError(message) from error


def read_template_parameters(template: ResolvedTemplateIdentity) -> dict[str, str]:
    """Return the expression of every global parameter of one resolved template, whose bytes must match its digest."""
    # The other expression lists of the model tree, such as variables, sit outside this node; parameter groups sit deeper in it.
    declared = _read_model_tree(template).findall(".//ModelParam[@tag='param']/expressions")
    return {element.get("name", ""): element.get("expr", "") for element in declared}


def read_template_newton_settings(template: ResolvedTemplateIdentity) -> dict[str, str]:
    """Return the set properties of the fully coupled feature below the time-dependent solver of one resolved template, by COMSOL's names."""
    properties = _read_model_tree(template).findall(".//SolverFeature[@op='Time']//SolverFeature[@op='FullyCoupled']/propertyValue[@value]")
    return {element.get("name", "").removeprefix("p:"): element.get("value", "") for element in properties}


def read_template_formulas(template: ResolvedTemplateIdentity) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[dict[str, str], ...]]]:
    """
    Read the named expressions and Global Equations ODEs of one resolved COMSOL template.

    Parameters
    ----------
    template : ResolvedTemplateIdentity
        Resolved template whose ``.mph`` archive, with the model tree in ``dmodel.xml``, is parsed after its bytes were
        checked against the resolved SHA-256, so the formulas belong to that identity.

    Returns
    -------
    tuple[dict[str, tuple[str, ...]], dict[str, tuple[dict[str, str], ...]]]
        Every unescaped ``expr`` per ``expressions`` name, and every Global Equations definition per
        dependent-variable name with its ``equation``, ``initialValueU`` and ``initialValueUt`` texts, both in
        document order so that callers see duplicates.

    Raises
    ------
    ValueError
        If the bytes differ from the resolved digest, the file is not a zip archive, has no ``dmodel.xml`` that
        zipfile can read and XML can parse (an unknown compression method or encoding included), or a Global
        Equations feature does not carry each of its four required parameters exactly once, carries a malformed
        list, or lists of different lengths.
    OSError
        If the file cannot be opened or hashed.

    """
    path = template.absolute_path
    model = _read_model_tree(template)
    expressions: dict[str, list[str]] = {}
    for element in model.iter("expressions"):
        expressions.setdefault(element.get("name", ""), []).append(element.get("expr", ""))
    equations: dict[str, list[dict[str, str]]] = {}
    for feature in model.iter("PhysicsFeature"):
        if feature.get("op") != "GlobalEquations":
            continue
        label = f"Global Equations {feature.get('tag')!r} in {path}"
        columns: list[tuple[str, ...]] = []
        for name in _GLOBAL_EQUATION_PARAMETERS:
            # A repeated required parameter could hide a malformed or different value; other parameters stay unchecked.
            occurrences = feature.findall(f"param[@param='{name}']")
            if len(occurrences) != 1:
                message = f"{label} must carry parameter {name!r} exactly once, found {len(occurrences)}."
                raise ValueError(message)
            columns.append(_comsol_string_list(occurrences[0].get("value"), label=f"{label} parameter {name!r}"))
        if len({len(column) for column in columns}) != 1:
            message = f"{label} has lists of different lengths for {list(_GLOBAL_EQUATION_PARAMETERS)}."
            raise ValueError(message)
        for name, *texts in zip(*columns, strict=True):
            equations.setdefault(name, []).append(dict(zip(_GLOBAL_EQUATION_PARAMETERS[1:], texts, strict=True)))
    return (
        {name: tuple(texts) for name, texts in expressions.items()},
        {name: tuple(definitions) for name, definitions in equations.items()},
    )


def validate_template_relative_path(value: Any, *, label: str = "COMSOL template path") -> str:
    """
    Validate one persisted repository-relative COMSOL template locator.

    Parameters
    ----------
    value : Any
        Candidate repository-relative path.
    label : str, optional
        Context used by validation errors.

    Returns
    -------
    str
        Normalized repository-relative MPH path.

    Raises
    ------
    ValueError
        If the value is empty, absolute, traversing, non-normalized, or not an
        MPH path.

    """
    relative_path, _path = _safe_relative_path(
        value,
        label=label,
        suffix=".mph",
    )
    return relative_path


def resolve_template_identity(
    configured_path: Any,
    *,
    repository_root: Path | str | None = None,
) -> ResolvedTemplateIdentity:
    """
    Resolve and validate one configured COMSOL template identity.

    Parameters
    ----------
    configured_path : Any
        Repository-relative ``.mph`` path authored by one profile YAML.
    repository_root : Path | str | None, optional
        Repository root used to resolve the configured path.

    Returns
    -------
    ResolvedTemplateIdentity
        Safe path, mechanically adjacent sidecar, and verified byte digest.

    Raises
    ------
    FileNotFoundError
        If the template or adjacent sidecar is missing.
    ValueError
        If a path, sidecar, or byte digest violates the template contract.

    """
    relative_path = validate_template_relative_path(
        configured_path,
        label="Configured COMSOL template",
    )
    relative = Path(relative_path)
    root_value = common.paths.get_project_root() if repository_root is None else Path(repository_root).expanduser()
    root = root_value.resolve(strict=True)
    if not root.is_dir():
        message = f"COMSOL template repository root must be a directory: {root}"
        raise NotADirectoryError(message)
    absolute_path = root / relative
    _contained_regular_file(
        absolute_path,
        root=root,
        label="Configured COMSOL template",
    )
    sidecar_path = absolute_path.with_suffix(".sha256")
    _contained_regular_file(
        sidecar_path,
        root=root,
        label="Adjacent COMSOL template identity sidecar",
    )
    expected = _sidecar_digest(sidecar_path)
    actual = common.serialization.file_sha256(absolute_path)
    if actual != expected:
        message = f"COMSOL template SHA-256 mismatch for {relative_path!r}: expected {expected}, got {actual}."
        raise ValueError(message)
    return ResolvedTemplateIdentity(
        relative_path=relative_path,
        absolute_path=absolute_path,
        sidecar_path=sidecar_path,
        sha256=expected,
    )
