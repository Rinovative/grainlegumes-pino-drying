"""The gate table of one Dataset: every number beside its limit, and a missed or undecidable limit marked.

Responsibilities:
  - Check each limit once with one hand-made case or decision that misses it, beside a group that keeps every limit
  - Check that balances count only cases that reached the target, and that the solved share counts the decided cases that reached COMSOL,
    beside the number of those whose inputs were refused before it
  - Check that the rows are the materials and roles of the Dataset, not all that its Source attempted
  - Check that a missing status or QA record, an undefined value and an empty group show as unknown, neither as a pass nor as a miss,
    and that unknown cases leave a limit undecided only while they could decide it
  - Check that a share of transitions without a transition, or with a missing count, is unknown and never zero
  - Check that a Dataset simulated for another horizon than 168 h leaves the limit for unfinished cases unknown
  - Check that a steady Dataset shows its solved share alone, without reading a case

Design principles:
  - The manifest and the status files hold only what the table reads, so every number is known by hand
  - The horizon stands in for the Dataset's case index, whose reader has its own tests

This module does NOT:
  - Publish a Dataset, run COMSOL or check the producer of the per-case QA
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from src import common
from src.analysis.eda import eda_gate as gate
from src.datasets.packages import dataset_packages_trajectory as trajectory
from src.generation.publication import generation_publication_storage as storage_service

if TYPE_CHECKING:
    from pathlib import Path

_FINE = {"hours": 40.0, "reached": True, "steps": 40, "phi_humid_cells_max": 0.0, "water": 0.01, "energy": -0.2}
_OPEN = {**_FINE, "reached": False, "hours": 168.0, "steps": 168}
_ROLES = {"lentil": "id", "rapeseed": "ood"}
_CASE_LIMITS = "unfinished, humidity, water balance, energy balance"


@pytest.fixture(autouse=True)
def horizon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """Record a horizon of 168 h in the case index of the Dataset ``gate``; a test changes ``value``."""
    recorded = {"value": 168.0}

    def case_index(path: Path) -> dict[str, Any]:
        assert path == tmp_path / "02_datasets/transient_drying/gate/dataset.json"
        return {"configured_regular_horizon": recorded}

    monkeypatch.setattr(trajectory, "load_transient_case_index", case_index)
    return recorded


def _dataset(root: Path, groups: dict[tuple[str, str], tuple[list[dict[str, Any]], list[str]]], *, task: str = "transient_drying") -> dict[str, Any]:
    """Return a manifest of ``groups`` (material and design kind to its cases and the outcomes of its other candidates), and write the statuses.

    A case with ``status`` or ``qa`` false has no status file or no QA record in it. The outcome ``refused`` is a failure before COMSOL.
    """
    identities, candidates, requested = [], [], {material: {} for material in _ROLES}
    for (material, kind), (cases, others) in groups.items():
        requested[material][kind] = len(cases) + len(others)
        for number, case in enumerate(cases, start=1):
            relative = f"{material}/{kind}_{number}/result/case.h5"
            evidence = common.paths.resolve_generation_result_evidence_directory((root / relative).parent)
            evidence.mkdir(parents=True)
            values = {name: case.get(name, 0.0) for name in storage_service._TRANSIENT_QA_UNITS}
            values |= {"water_balance_gap_percent": case["water"], "energy_closure_percent": case["energy"]}
            status = {"target_reached": case["reached"], "t_stop_exact": case["hours"], "n_regular_steps": case["steps"]}
            if case.get("qa", True):
                status["case_qa"] = {"values": values, "units": storage_service._TRANSIENT_QA_UNITS}
            if case.get("status", True):
                (evidence / "status.json").write_text(json.dumps(status), encoding="utf-8")
            identities.append({"source": {"material_family": material, "case_hdf5_relative": relative}, "design": {"design_kind": kind}})
        for outcome in ["successful"] * len(cases) + others:
            stage = {"failed": "solver", "refused": "inputs"}.get(outcome)
            decision = {"outcome": "failed" if stage else outcome, "failure_stage": stage}
            candidates.append({"material_family": material, "sampling_regime": kind, **decision})
    return {
        "dataset_id": "gate",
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
        (_OPEN, [], "unfinished", ""),
        ({"phi_humid_cells_max": 6.0}, [], "humidity", ""),
        ({"phi_humid_cells_max": 5.0, "phi_max": 1.2}, [], "", ""),  # the peak alone makes no case humid
        ({"water": 0.51}, [], "water balance", ""),
        ({"energy": -1.6}, [], "energy balance", ""),
        ({"energy": -1.5}, [], "", ""),
        ({**_OPEN, "water": 5.0, "energy": 5.0}, [], "unfinished", ""),
        ({"water": None, "energy": 9.0}, [], "energy balance", "water balance"),
        ({"phi_humid_cells_max": None}, [], "", "humidity"),
        ({"qa": False}, [], "", "humidity, water balance, energy balance"),
        ({"status": False}, [], "", _CASE_LIMITS),
    ],
)
def test_each_missed_or_unknown_limit_is_marked_in_its_group_alone(
    tmp_path: Path, case: dict[str, Any], others: list[str], missed: str, unknown: str
) -> None:
    """One case or decision beside three good ones misses or leaves open exactly its own limits; the foreign material keeps all of them."""
    groups = {("lentil", "test"): ([_FINE] * 3 + [{**_FINE, **case}], others), ("rapeseed", "test"): ([_FINE], [])}
    limits, lentil, rapeseed = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    assert (lentil["Material"], lentil["Role"], lentil["Missed"], lentil["Unknown"]) == ("lentil", "id_test", missed, unknown)
    assert (rapeseed["Material"], rapeseed["Role"], rapeseed["Missed"], rapeseed["Unknown"]) == ("rapeseed", "ood", "", "")
    assert "docs/08" in limits["Material"]


def test_the_numbers_of_one_group_are_counted_over_its_cases(tmp_path: Path) -> None:
    """The unfinished case is one of four, holds 160 of 280 transitions and enters no balance; the shortest case counts in any state."""
    slow = {**_OPEN, "steps": 160, "water": 9.0, "energy": 9.0}
    fast = {**_FINE, "hours": 3.0, "water": 0.05, "energy": -0.7}
    groups = {("lentil", "train"): ([_FINE, slow, fast, _FINE], ["refused", "failed", "refused"])}
    _limits, row = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    assert list(row.values()) == ["lentil", "train", "4 of 5", "2", "1 of 4", "57 %", "0 of 4", "3.0", "0.050", "0.70", "solved, unfinished", ""]


def test_a_case_without_its_status_is_counted_as_unknown_and_leaves_open_only_the_limits_it_could_decide(tmp_path: Path) -> None:
    """One unknown of six cases cannot lift an unfinished share of none above 20 %, but the humid share above 5 % and any balance."""
    groups = {("lentil", "train"): ([*[_FINE] * 5, {**_FINE, "status": False}], [])}
    _limits, row = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    cells = ["0 of 5, 1 unknown", "unknown", "0 of 5, 1 unknown", "40.0, 1 unknown", "0.010, 1 unknown", "0.20, 1 unknown"]
    assert list(row.values()) == ["lentil", "train", "6 of 6", "0", *cells, "", "humidity, water balance, energy balance"]


@pytest.mark.parametrize(("fine", "slow", "share"), [(0, 0, "unknown"), (0, 40, "100 %"), (40, None, "unknown")])
def test_a_share_of_transitions_needs_a_transition_and_the_count_of_every_case(tmp_path: Path, fine: int, slow: int | None, share: str) -> None:
    """Stops before the first regular interval leave nothing to share, and an unfinished case without its count would read as 0 %."""
    groups = {("lentil", "train"): ([{**_FINE, "steps": fine}, {**_OPEN, "steps": slow}], [])}
    _limits, row = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    assert (row["Without target after 168 h"], row["Their share of transitions"]) == ("1 of 2", share)


@pytest.mark.parametrize(
    ("others", "solved", "refused", "missed", "unknown"),
    [
        (["failed"] * 2, "0 of 2", "0", "solved", ""),
        (["refused"] * 2, "unknown", "2", "", "solved, "),
        (["pending"], "unknown", "0", "", "solved, "),
    ],
)
def test_a_group_without_a_case_stays_visible_as_unknown(
    tmp_path: Path, others: list[str], solved: str, refused: str, missed: str, unknown: str
) -> None:
    """Twins that all failed, were refused or are pending leave their group without a case: nothing is known of it, not even a share of zero."""
    groups = {("lentil", "test"): ([_FINE], []), ("lentil", "parameter_ood"): ([], others)}
    _limits, _test, row = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    assert list(row.values()) == ["lentil", "parameter_ood", solved, refused, *["unknown"] * 6, missed, f"{unknown}{_CASE_LIMITS}"]


def test_the_rows_are_the_materials_and_roles_of_the_dataset_not_those_of_its_source(tmp_path: Path) -> None:
    """An exact selection of lentil test cases has one row, although its Source also solved a lentil train design and another material."""
    manifest = _dataset(tmp_path, {("lentil", "test"): ([_FINE], ["failed"])})
    manifest["selection"] = {"kind": "exact"}
    manifest["source_outcomes"][0]["candidates"] += [
        {"material_family": material, "sampling_regime": kind, "outcome": "successful", "failure_stage": None}
        for material, kind in (("lentil", "train"), ("chickpea", "test"))
    ]
    _limits, *rows = gate.gate_table(manifest, storage_root=tmp_path).to_dict("records")
    assert [(row["Material"], row["Role"], row["Solved of attempted"]) for row in rows] == [("lentil", "id_test", "1 of 2")]


def test_a_shorter_horizon_leaves_the_limit_for_unfinished_cases_unknown(tmp_path: Path, horizon: dict[str, float]) -> None:
    """A smoke run of 4 h says nothing about 168 h, whether its cases reached their target or its end; every other number stays."""
    horizon["value"] = 4.0
    groups = {("lentil", "test"): ([{**_FINE, "hours": 3.0}, {**_OPEN, "hours": 4.0, "steps": 4}], [])}
    _limits, row = gate.gate_table(_dataset(tmp_path, groups), storage_root=tmp_path).to_dict("records")
    assert list(row.values()) == ["lentil", "id_test", "2 of 2", "0", "unknown", "unknown", "0 of 2", "3.0", "0.010", "0.20", "", "unfinished"]


def test_a_steady_dataset_shows_its_solved_share_alone(tmp_path: Path) -> None:
    """A stationary solve has no target, humidity or balance series, so its case files stay unread."""
    manifest = _dataset(tmp_path / "unread", {("lentil", "parameter_ood"): ([_FINE], ["failed", "refused"])}, task="steady_flow")
    _limits, row = gate.gate_table(manifest, storage_root=tmp_path / "missing").to_dict("records")
    assert list(row.items()) == [
        ("Material", "lentil"),
        ("Role", "parameter_ood"),
        ("Solved of attempted", "1 of 2"),
        ("Inputs refused", "1"),
        ("Missed", "solved"),
        ("Unknown", ""),
    ]
