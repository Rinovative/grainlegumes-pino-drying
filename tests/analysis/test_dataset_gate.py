"""The gate table of one Dataset: every number beside its limit, and a missed or undecidable limit marked.

Responsibilities:
  - Check each limit once with one hand-made case or decision that misses it, in the row of a known material, beside twins and a
    foreign material that miss every limit and get no verdict
  - Check that a known material is judged over its natural designs together, that balances count only cases that reached the target
    and that the solved share counts the decided cases that reached COMSOL, beside the number of those whose inputs were refused
  - Check that the rows are the materials and roles of the Dataset, not all that its Source attempted
  - Check that a missing status or QA record, an undefined value and an empty group show as unknown, neither as a pass nor as a miss,
    and that unknown cases leave a limit undecided only while they could decide it
  - Check that a share of transitions without a transition, or with a missing count, is unknown and never zero
  - Check that a steady Dataset is judged by its solved share and its air balance alone

Design principles:
  - The manifest and the status files hold only what the table reads, so every number is known by hand

This module does NOT:
  - Publish a Dataset, run COMSOL or check the producer of the per-case QA
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from src import common
from src.analysis.eda import eda_gate as gate
from src.generation.publication import generation_publication_storage as storage_service

if TYPE_CHECKING:
    from pathlib import Path

_FINE = {"hours": 40.0, "reached": True, "steps": 40, "phi_humid_cells_max": 0.0, "water": 0.01, "energy": -0.2}
_OPEN = {**_FINE, "reached": False, "hours": 168.0, "steps": 168}
_BAD = {**_FINE, "phi_humid_cells_max": 9.0, "water": 9.0, "energy": 9.0}
_ROLES = {"lentil": "id", "rapeseed": "ood"}
_CASE_LIMITS = "humidity, water balance, energy balance"


def _dataset(root: Path, groups: dict[tuple[str, str], tuple[list[dict[str, Any]], list[str]]], *, task: str = "transient_drying") -> dict[str, Any]:
    """Return a manifest of ``groups`` (material and design kind to its cases and the outcomes of its other candidates), and write the statuses.

    A case with ``status`` or ``qa`` false has no status file or no QA record in it. The outcome ``refused`` is a failure before COMSOL.
    """
    identities, candidates, requested = [], [], {material: {} for material in _ROLES}
    units = storage_service._TRANSIENT_QA_UNITS if task == "transient_drying" else storage_service._INLET_QA_UNITS
    for (material, kind), (cases, others) in groups.items():
        requested[material][kind] = len(cases) + len(others)
        for number, case in enumerate(cases, start=1):
            relative = f"{material}/{kind}_{number}/result/case.h5"
            evidence = common.paths.resolve_generation_result_evidence_directory((root / relative).parent)
            evidence.mkdir(parents=True)
            recorded = {"water_balance_gap_percent": case["water"], "energy_closure_percent": case["energy"], **case}
            values = {name: recorded.get(name, 0.0) for name in units}
            status = {"target_reached": case["reached"], "t_stop_exact": case["hours"], "n_regular_steps": case["steps"]}
            if case.get("qa", True):
                status["case_qa"] = {"values": values, "units": units}
            if case.get("status", True):
                (evidence / "status.json").write_text(json.dumps(status), encoding="utf-8")
            identities.append({"source": {"material_family": material, "case_hdf5_relative": relative}, "design": {"design_kind": kind}})
        for outcome in ["successful"] * len(cases) + others:
            stage = {"failed": "solver", "refused": "inputs"}.get(outcome)
            decision = {"outcome": "failed" if stage else outcome, "failure_stage": stage}
            candidates.append({"material_family": material, "sampling_regime": kind, **decision})
    return {
        "dataset_view": task,
        "case_partition": {"material_roles": _ROLES},
        "selection": {"kind": "design_order", "source_names": ["source"], "target_counts": requested},
        "source_case_identities": identities,
        "source_outcomes": [{"candidates": candidates}],
    }


@pytest.mark.parametrize(
    ("case", "others", "missed", "unknown"),
    [
        ({}, [], "", ""),
        ({}, ["failed"], "solved", ""),
        ({}, ["refused"], "", ""),  # COMSOL solved all that it got
        ({"phi_humid_cells_max": 6.0}, [], "humidity", ""),
        ({"phi_humid_cells_max": 5.0, "phi_max": 1.2}, [], "", ""),  # the peak alone makes no case humid
        ({"water": 0.51}, [], "water balance", ""),
        ({"energy": -1.6}, [], "energy balance", ""),
        ({"energy": -1.5}, [], "", ""),
        ({**_OPEN, "water": 5.0, "energy": 5.0}, [], "", ""),  # without its target: no balance counts and no limit applies
        ({"water": None, "energy": 9.0}, [], "energy balance", "water balance"),
        ({"phi_humid_cells_max": None}, [], "", "humidity"),
        ({"qa": False}, [], "", _CASE_LIMITS),
        ({"status": False}, [], "", _CASE_LIMITS),
    ],
)
def test_each_missed_or_unknown_limit_is_marked_for_its_known_material_alone(
    tmp_path: Path, case: dict[str, Any], others: list[str], missed: str, unknown: str
) -> None:
    """One case or decision beside three good ones misses or leaves open exactly its own limits; bad twins and foreign cases get no verdict."""
    groups = {
        ("lentil", "train"): ([_FINE] * 3, []),
        ("lentil", "test"): ([{**_FINE, **case}], others),
        ("lentil", "parameter_ood"): ([_BAD], ["failed"]),
        ("rapeseed", "test"): ([_BAD], ["failed"]),
    }
    limits, lentil, *described = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    assert (lentil["Material"], lentil["Role"], lentil["Missed"], lentil["Unknown"]) == ("lentil", "natural", missed, unknown)
    assert [(row["Material"], row["Role"], row["Missed"], row["Unknown"]) for row in described] == [
        ("lentil", "train", "", ""),
        ("lentil", "id_test", "", ""),
        ("lentil", "parameter_ood", "", ""),
        ("rapeseed", "ood", "", ""),
    ]
    assert "docs/08" in limits["Material"]


def test_a_known_material_is_judged_over_its_natural_designs_together(tmp_path: Path) -> None:
    """Nine of ten natural cases keep the solved share, although the test design alone misses it; each number is counted over all of them."""
    slow = {**_OPEN, "water": 9.0, "energy": 9.0}
    fast = {**_FINE, "hours": 3.0, "water": 0.05, "energy": -0.7}
    groups = {
        ("lentil", "train"): ([_FINE] * 7, []),
        ("lentil", "validation"): ([slow], []),
        ("lentil", "test"): ([fast], ["refused", "failed"]),
        ("lentil", "parameter_ood"): ([], ["failed"] * 3),
    }
    _limits, judged, *described = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    assert list(judged.values()) == ["lentil", "natural", "9 of 10", "1", "1 of 9", "34 %", "0 of 9", "3.0", "0.050", "0.70", "", ""]
    assert [row["Solved of attempted"] for row in described] == ["7 of 7", "1 of 1", "1 of 2", "0 of 3"]


def test_a_case_without_its_status_is_counted_as_unknown_and_leaves_open_only_the_limits_it_could_decide(tmp_path: Path) -> None:
    """One unknown of twenty cases cannot lift a humid share of none above 5 %, but any balance."""
    groups = {("lentil", "train"): ([*[_FINE] * 19, {**_FINE, "status": False}], [])}
    _limits, row, _train = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    cells = ["0 of 19, 1 unknown", "unknown", "0 of 19, 1 unknown", "40.0, 1 unknown", "0.010, 1 unknown", "0.20, 1 unknown"]
    assert list(row.values()) == ["lentil", "natural", "20 of 20", "0", *cells, "", "water balance, energy balance"]


@pytest.mark.parametrize(("fine", "slow", "share"), [(0, 0, "unknown"), (0, 40, "100 %"), (40, None, "unknown")])
def test_a_share_of_transitions_needs_a_transition_and_the_count_of_every_case(tmp_path: Path, fine: int, slow: int | None, share: str) -> None:
    """Stops before the first regular interval leave nothing to share, and an unfinished case without its count would read as 0 %."""
    groups = {("lentil", "train"): ([{**_FINE, "steps": fine}, {**_OPEN, "steps": slow}], [])}
    _limits, row, _train = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    assert (row["Without target"], row["Their share of transitions"]) == ("1 of 2", share)


@pytest.mark.parametrize(
    ("others", "solved", "refused", "missed", "unknown"),
    [
        (["failed"] * 2, "0 of 2", "0", "solved", ""),
        (["refused"] * 2, "unknown", "2", "", "solved, "),
        (["pending"], "unknown", "0", "", "solved, "),
    ],
)
def test_a_material_without_a_case_stays_visible_as_unknown(
    tmp_path: Path, others: list[str], solved: str, refused: str, missed: str, unknown: str
) -> None:
    """Cases that all failed, were refused or are pending leave their material without one: nothing is known of it, not even a share of zero."""
    groups = {("lentil", "test"): ([], others)}
    _limits, row, _test = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    assert list(row.values()) == ["lentil", "natural", solved, refused, *["unknown"] * 6, missed, f"{unknown}{_CASE_LIMITS}"]


def test_the_rows_are_the_materials_and_roles_of_the_dataset_not_those_of_its_source(tmp_path: Path) -> None:
    """An exact selection of lentil test cases judges those alone, although its Source also solved a lentil train design and another material."""
    manifest = _dataset(tmp_path, {("lentil", "test"): ([_FINE], ["failed"])})
    manifest["selection"] = {"kind": "exact"}
    manifest["source_outcomes"][0]["candidates"] += [
        {"material_family": material, "sampling_regime": kind, "outcome": "successful", "failure_stage": None}
        for material, kind in (("lentil", "train"), ("chickpea", "test"))
    ]
    _limits, *rows = gate.gate_table(manifest, storage_root=tmp_path).to_dict("records")
    assert [(row["Role"], row["Solved of attempted"]) for row in rows] == [("natural", "1 of 2"), ("id_test", "1 of 2")]


@pytest.mark.parametrize(
    ("gap", "shown", "missed", "unknown"),
    [(0.5, "0.500", "solved", ""), (0.51, "0.510", "solved, air balance", ""), (None, "0.200, 1 unknown", "solved", "air balance")],
)
def test_a_steady_dataset_is_judged_by_its_solved_share_and_its_air_balance(
    tmp_path: Path, gap: float | None, shown: str, missed: str, unknown: str
) -> None:
    """A stationary solve has no target, humidity or time series; its airflow record alone gives the largest gap of its cases."""
    cases = [{**_FINE, "air_balance_gap_percent": value} for value in (gap, 0.2)]
    manifest = _dataset(tmp_path, {("lentil", "train"): (cases, ["failed", "refused"])}, task="steady_flow")
    _limits, row, _train = gate.gate_table(manifest, storage_root=tmp_path).to_dict("records")
    assert list(row.items()) == [
        ("Material", "lentil"),
        ("Role", "natural"),
        ("Solved of attempted", "2 of 3"),
        ("Inputs refused", "1"),
        ("Largest air balance gap [%]", shown),
        ("Missed", missed),
        ("Unknown", unknown),
    ]
