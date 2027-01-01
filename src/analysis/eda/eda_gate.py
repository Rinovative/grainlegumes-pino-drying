"""Tabulate the numbers that decide whether a Dataset lets the production set start, beside their limits.

Responsibilities:
  - Judge each known material over its natural designs together (Train, validation and test), without its parameter-OOD twins: the
    solved of the attempted cases, which are those that reached COMSOL, the mass balance (water in drying, air in airflow) and, in
    drying, the energy balance and the share of humid cases
  - Show after these rows, without a verdict, each material and role of the Dataset, and in every row the cases whose inputs were
    refused before COMSOL, and in drying the cases without their target, their share of the transitions and the shortest case
  - Name every missed limit of a known material and every limit that its evidence cannot decide: a missing status or QA record,
    an undefined value or a group without a case

Design principles:
  - The limits are the decided ones of docs/08_scientific_decisions.md and stand in the first row of the table
  - A missed limit is marked and blocks nothing: the table is read by a person
  - A case without a value is counted as unknown, and it leaves a limit open only while it could decide it; a share of
    transitions has no partial value, so it is unknown as a whole
  - The numbers come from the retained status and QA record of each selected Source case; no scientific array is opened

This module does NOT:
  - Judge a material as the replacement stop does, whose confidence bound can pass where the solved share fails
  - Compute or validate per-case QA values, which Generation owns
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pandas as pd

from src import common, generation

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

# docs/08_scientific_decisions.md, «Gate before the production set»: the largest shares of failed and humid cases and the largest
# balances of one case.
_MAXIMUM_FAILED: Final = 0.1
_MAXIMUM_HUMID: Final = 0.05
_MAXIMUM_MASS_PERCENT: Final = 0.5
_MAXIMUM_ENERGY_PERCENT: Final = 1.5
# A case is humid when more cells than this exceed the humidity limit of its QA record (HUMID_PHI) in one stored state.
_HUMID_CELLS: Final = 5
_HUMID_COLUMN: Final = f"More than {_HUMID_CELLS} cells above humidity {generation.publication.storage.HUMID_PHI} at once"
_LIMITS: Final = {
    "Material": "limit (docs/08)",
    "Role": "",
    "Solved of attempted": f"at least {1 - _MAXIMUM_FAILED:.0%}",
    "Inputs refused": "",
    "Without target": "",
    "Their share of transitions": "",
    _HUMID_COLUMN: f"at most {_MAXIMUM_HUMID:.0%}",
    "Shortest case [h]": "",
    "Largest water balance gap [%]": f"at most {_MAXIMUM_MASS_PERCENT}",
    "Largest energy balance residual from hour 1 [%]": f"at most {_MAXIMUM_ENERGY_PERCENT}",
    "Largest air balance gap [%]": f"at most {_MAXIMUM_MASS_PERCENT}",
    "Missed": "",
    "Unknown": "",
}


def _case_values(relative: str, *, profile: str, storage_root: Path | str) -> dict[str, Any]:
    """Return the retained status and QA values of one selected Source case; what was not recorded is absent."""
    path = common.paths.resolve_generation_result_evidence_directory((Path(storage_root) / relative).parent) / "status.json"
    status = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    record = status.get("case_qa")
    return status if record is None else {**status, **generation.publication.storage.validate_case_qa(record, profile=profile)["values"]}


def _count(flags: Sequence[bool]) -> str:
    """Return how many of the cases are flagged."""
    return f"{sum(flags)} of {len(flags)}"


def _cell(values: Sequence[Any], show: Callable[[list[Any]], str]) -> str:
    """Show one number over the cases with a value and count the others; without any value it is unknown."""
    known = [value for value in values if value is not None]
    return (show(known) + (f", {len(values) - len(known)} unknown" if len(known) < len(values) else "")) if known else "unknown"


def _verdict(flags: Sequence[bool | None], maximum: float) -> str | None:
    """Judge the share of flagged cases against its limit; it is unknown without a case or while cases without a value could decide it."""
    flagged, allowed = flags.count(True), maximum * len(flags)
    if flagged > allowed:
        return "missed"
    return "unknown" if not flags or flagged + flags.count(None) > allowed else None


def _balance_verdict(values: Sequence[float | None], maximum: float) -> str | None:
    """Judge a balance, which no case may exceed."""
    return _verdict([None if value is None else value > maximum for value in values], 0.0)


def _airflow_numbers(cases: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], dict[str, str | None]]:
    """Return the cells of one group of steady cases by column and the verdict on each limit."""
    air = [case.get("air_balance_gap_percent") for case in cases]
    cells = {"Largest air balance gap [%]": _cell(air, lambda known: f"{max(known):.3f}")}
    return cells, {"air balance": _balance_verdict(air, _MAXIMUM_MASS_PERCENT)}


def _drying_numbers(cases: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], dict[str, str | None]]:
    """Return the cells of one group of transient cases by column and the verdict on each limit; a balance counts only cases with their target."""
    unfinished = [None if (reached := case.get("target_reached")) is None else not reached for case in cases]
    steps: list[Any] = [case.get("n_regular_steps") for case in cases]
    transitions = 0 if None in steps or None in unfinished else sum(steps)  # the share of some cases would read as that of all
    humid = [None if (cells := case.get("phi_humid_cells_max")) is None else cells > _HUMID_CELLS for case in cases]
    water, energy = (
        [None if (value := case.get(name)) is None else abs(value) for case in cases if case.get("target_reached") is not False]
        for name in ("water_balance_gap_percent", "energy_closure_percent")
    )
    cells = {
        "Without target": _cell(unfinished, _count),
        "Their share of transitions": (
            f"{100 * sum(count for count, flag in zip(steps, unfinished, strict=True) if flag) / transitions:.0f} %" if transitions else "unknown"
        ),
        _HUMID_COLUMN: _cell(humid, _count),
        "Shortest case [h]": _cell([case.get("t_stop_exact") for case in cases], lambda known: f"{min(known):.1f}"),
        "Largest water balance gap [%]": _cell(water, lambda known: f"{max(known):.3f}"),
        "Largest energy balance residual from hour 1 [%]": _cell(energy, lambda known: f"{max(known):.2f}"),
    }
    return cells, {
        "humidity": _verdict(humid, _MAXIMUM_HUMID),
        "water balance": _balance_verdict(water, _MAXIMUM_MASS_PERCENT),
        "energy balance": _balance_verdict(energy, _MAXIMUM_ENERGY_PERCENT),
    }


def gate_table(manifest: Mapping[str, Any], *, storage_root: Path | str) -> pd.DataFrame:
    """
    Tabulate one published Dataset beside the limits of the gate before the production set.

    Parameters
    ----------
    manifest : Mapping[str, Any]
        Admitted manifest of a Dataset with fixed case roles.
    storage_root : Path | str
        Storage root that holds the Source cases of the Dataset.

    Returns
    -------
    pandas.DataFrame
        The limits in the first row, then one judged row per known material over its natural designs (role ``natural``), then
        one row per material and role without a verdict. The rows follow the order of the Dataset's cases, and a design that it
        requested and holds no case of comes last. What its Source attempted beyond them has no row. A steady Dataset has the
        solved share and the air balance, because a stationary solve has no target, humidity or time series.

    """
    view, material_roles = manifest["dataset_view"], manifest["case_partition"]["material_roles"]
    numbers = _drying_numbers if view == "transient_drying" else _airflow_numbers
    cases: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in manifest["source_case_identities"]:
        values = _case_values(entry["source"]["case_hdf5_relative"], profile=view, storage_root=storage_root)
        cases.setdefault((entry["source"]["material_family"], entry["design"]["design_kind"]), []).append(values)
    for group in ((material, kind) for material, kinds in manifest["selection"].get("target_counts", {}).items() for kind in kinds):
        cases.setdefault(group, [])
    decided = [item for outcome in manifest["source_outcomes"] for item in outcome["candidates"] if item["outcome"] != "pending"]
    natural: dict[str, list[tuple[str, str]]] = {}
    for material, kind in cases:
        if material_roles[material] == "id" and kind != "parameter_ood":
            natural.setdefault(material, []).append((material, kind))
    judged = [(material, "natural", groups) for material, groups in natural.items()]
    described = []
    for material, kind in cases:
        role = "ood" if material_roles[material] == "ood" else {"test": "id_test"}.get(kind, kind)
        described.append((material, role, [(material, kind)]))
    rows = []
    for material, role, groups in (*judged, *described):
        candidates = [item for item in decided if (item["material_family"], item["sampling_regime"]) in groups]
        solved = [item["outcome"] == "successful" for item in candidates if item["failure_stage"] != "inputs"]  # the rest never reached COMSOL
        cells, verdicts = numbers([case for group in groups for case in cases[group]])
        verdicts = {"solved": _verdict([not value for value in solved], _MAXIMUM_FAILED), **verdicts} if role == "natural" else {}
        missed, unknown = (", ".join(name for name, verdict in verdicts.items() if verdict == mark) for mark in ("missed", "unknown"))
        counts = {"Solved of attempted": _cell(solved, _count), "Inputs refused": str(len(candidates) - len(solved))}
        rows.append({"Material": material, "Role": role, **counts, **cells, "Missed": missed, "Unknown": unknown})
    return pd.DataFrame([{name: _LIMITS[name] for name in rows[0]}, *rows])
