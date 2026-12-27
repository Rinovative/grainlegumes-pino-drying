"""Tabulate the numbers that decide whether a Dataset lets the production set start, beside their limits.

Responsibilities:
  - Count per material and role of the Dataset the solved of the attempted cases, which are those that reached COMSOL, and apart from
    them the cases whose inputs were refused before it, read from the Dataset's own outcome evidence
  - Count the transient cases that end without their target, their share of the transitions and the humid cases
  - Report the shortest case and the largest water and energy balance residual, and name every missed limit of a row
  - Name every limit of a row that its evidence cannot decide: a missing status or QA record, an undefined value, a group without a
    case, or for the unfinished cases a Dataset with another horizon than the one the limit refers to

Design principles:
  - The limits are the decided ones of docs/08_scientific_decisions.md and stand in the first row of the table
  - A missed limit is marked and blocks nothing: the table is read by a person
  - A case without a value is counted as unknown, and it leaves a limit open only while it could decide it; a share of
    transitions has no partial value, so it is unknown as a whole
  - The numbers come from the retained status and QA record of each selected Source case and the horizon from the Dataset's case
    index; no scientific array is opened

This module does NOT:
  - Judge a material as the replacement stop does, whose confidence bound can pass where the solved share fails
  - Compute or validate per-case QA values, which Generation owns
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pandas as pd

from src import common, datasets, generation

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

# docs/08_scientific_decisions.md, «Gate before the production set»: the largest shares of failed, unfinished and humid cases.
_MAXIMUM_FAILED: Final = 0.1
_MAXIMUM_UNFINISHED: Final = 0.2
_MAXIMUM_HUMID: Final = 0.05
_MAXIMUM_WATER_PERCENT: Final = 0.5
_MAXIMUM_ENERGY_PERCENT: Final = 1.5
# The horizon to which the limit for the unfinished cases refers.
_HORIZON_HOURS: Final = 168.0
# A case is humid when more cells than this exceed the humidity limit of its QA record (HUMID_PHI) in one stored state.
_HUMID_CELLS: Final = 5
_LIMITS: Final = {
    "Material": "limit (docs/08)",
    "Role": "",
    "Solved of attempted": f"at least {1 - _MAXIMUM_FAILED:.0%}",
    "Inputs refused": "",
    f"Without target after {_HORIZON_HOURS:g} h": f"at most {_MAXIMUM_UNFINISHED:.0%}",
    "Their share of transitions": "",
    f"More than {_HUMID_CELLS} cells above humidity {generation.publication.storage.HUMID_PHI} at once": f"at most {_MAXIMUM_HUMID:.0%}",
    "Shortest case [h]": "",
    "Largest water balance gap [%]": f"at most {_MAXIMUM_WATER_PERCENT}",
    "Largest energy balance residual from hour 1 [%]": f"at most {_MAXIMUM_ENERGY_PERCENT}",
    "Missed": "",
    "Unknown": "",
}


def _case_values(relative: str, *, storage_root: Path | str) -> dict[str, Any]:
    """Return the retained status and QA values of one selected transient Source case; what was not recorded is absent."""
    path = common.paths.resolve_generation_result_evidence_directory((Path(storage_root) / relative).parent) / "status.json"
    status = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    record = status.get("case_qa")
    return status if record is None else {**status, **generation.publication.storage.validate_case_qa(record, profile="transient_drying")["values"]}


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


def _transient_numbers(cases: Sequence[Mapping[str, Any]], *, full_horizon: bool) -> tuple[list[str], dict[str, str | None]]:
    """Return the transient cells of one group in column order and the verdict on each limit; a balance counts only cases with their target."""
    unfinished = [None if (reached := case.get("target_reached")) is None or not full_horizon else not reached for case in cases]
    steps: list[Any] = [case.get("n_regular_steps") for case in cases]
    transitions = 0 if None in steps or None in unfinished else sum(steps)  # the share of some cases would read as that of all
    humid = [None if (cells := case.get("phi_humid_cells_max")) is None else cells > _HUMID_CELLS for case in cases]
    water, energy = (
        [None if (value := case.get(name)) is None else abs(value) for case in cases if case.get("target_reached") is not False]
        for name in ("water_balance_gap_percent", "energy_closure_percent")
    )
    cells = [
        _cell(unfinished, _count),
        f"{100 * sum(count for count, flag in zip(steps, unfinished, strict=True) if flag) / transitions:.0f} %" if transitions else "unknown",
        _cell(humid, _count),
        _cell([case.get("t_stop_exact") for case in cases], lambda known: f"{min(known):.1f}"),
        _cell(water, lambda known: f"{max(known):.3f}"),
        _cell(energy, lambda known: f"{max(known):.2f}"),
    ]
    return cells, {
        "unfinished": _verdict(unfinished, _MAXIMUM_UNFINISHED),
        "humidity": _verdict(humid, _MAXIMUM_HUMID),
        "water balance": _verdict([None if value is None else value > _MAXIMUM_WATER_PERCENT for value in water], 0.0),
        "energy balance": _verdict([None if value is None else value > _MAXIMUM_ENERGY_PERCENT for value in energy], 0.0),
    }


def gate_table(manifest: Mapping[str, Any], *, storage_root: Path | str) -> pd.DataFrame:
    """
    Tabulate one published Dataset per material and role beside the limits of the gate before the production set.

    Parameters
    ----------
    manifest : Mapping[str, Any]
        Admitted manifest of a Dataset with fixed case roles.
    storage_root : Path | str
        Storage root that holds the Dataset and its Source cases.

    Returns
    -------
    pandas.DataFrame
        The limits in the first row, then one row per material and role in the order of the Dataset's cases, and last each design
        that it requested and holds no case of. What its Source attempted beyond them has no row. A steady Dataset has the
        solved share alone, because a stationary solve has no target, humidity or balance series.

    """
    transient, material_roles = manifest["dataset_view"] == "transient_drying", manifest["case_partition"]["material_roles"]
    cases: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in manifest["source_case_identities"]:
        values = _case_values(entry["source"]["case_hdf5_relative"], storage_root=storage_root) if transient else {}
        cases.setdefault((entry["source"]["material_family"], entry["design"]["design_kind"]), []).append(values)
    for group in ((material, kind) for material, kinds in manifest["selection"].get("target_counts", {}).items() for kind in kinds):
        cases.setdefault(group, [])
    decided = [item for outcome in manifest["source_outcomes"] for item in outcome["candidates"] if item["outcome"] != "pending"]
    datasets_root = common.paths.get_datasets_root(storage_root=storage_root)
    path = common.paths.resolve_dataset_path(manifest["dataset_view"], manifest["dataset_id"], dataset_root=datasets_root)
    full_horizon = transient and datasets.packages.trajectory.load_transient_case_index(path)["configured_regular_horizon"]["value"] == _HORIZON_HOURS
    columns = [name for name in _LIMITS if transient or name in {"Material", "Role", "Solved of attempted", "Inputs refused", "Missed", "Unknown"}]
    rows = [[_LIMITS[name] for name in columns]]
    for (material, kind), group_cases in cases.items():
        role = "ood" if material_roles[material] == "ood" else {"test": "id_test"}.get(kind, kind)
        candidates = [item for item in decided if (item["material_family"], item["sampling_regime"]) == (material, kind)]
        solved = [item["outcome"] == "successful" for item in candidates if item["failure_stage"] != "inputs"]  # the rest never reached COMSOL
        cells, verdicts = _transient_numbers(group_cases, full_horizon=full_horizon) if transient else ([], {})
        verdicts = {"solved": _verdict([not value for value in solved], _MAXIMUM_FAILED), **verdicts}
        marks = [", ".join(name for name, verdict in verdicts.items() if verdict == mark) for mark in ("missed", "unknown")]
        rows.append([material, role, _cell(solved, _count), str(len(candidates) - len(solved)), *cells, *marks])
    return pd.DataFrame(rows, columns=columns)
