"""Replay stored fake-COMSOL cases with declared variants.

Responsibilities:
  - Check what COMSOL receives for every variant kind and that everything else is the parent's
  - Check the published result, the refusals before the first solve, a failed run and the restart

Design principles:
  - One lentil Source per session, copied per test; its fake COMSOL records what it received and solves on the requested mesh

This module does NOT:
  - Run real COMSOL or judge the physics of a variant
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml
from support.generation_fixtures import FakeSource, build_fake_source, copy_fake_source, synthetic_transient_dmodel, write_synthetic_template

from src.generation import generation_replay as replay
from src.generation.cases import generation_cases_case as case_service
from src.generation.cli import cli_generation_replay
from src.generation.contracts import generation_contracts_templates as templates

if TYPE_CHECKING:
    from pathlib import Path

_CASE = "lentil/case_0001"
_MESH = {"nx": 9, "ny": 6}  # the parent grid is 17 x 11
# Records the arguments and tables, fails on the mesh named in FAIL_NX, then lets the shared fake solve on the requested mesh.
_RECORDING_COMSOL = r"""#!/usr/bin/env python3
import csv, json, os, pathlib, runpy, shutil, sys

here, arguments = pathlib.Path(__file__).parent, sys.argv[1:]
if "-pname" in arguments:
    received = here / "received" / str(os.getpid())
    received.mkdir(parents=True)
    names, values = (arguments[arguments.index(flag) + 1].split(",") for flag in ("-pname", "-plist"))
    parameters = dict(zip(names, values))
    (received / "parameters.json").write_text(json.dumps(parameters))
    for received_file in (*pathlib.Path().glob("*.csv"), pathlib.Path("case.json")):
        shutil.copy(received_file, received / received_file.name)
    if parameters["Nx"] == os.environ.get("FAIL_NX"):
        raise SystemExit(7)
    with open("fields.csv", newline="") as stream:
        header, *rows = csv.reader(stream, delimiter=";")
    for column, nodes in ((header.index("x"), int(parameters["Nx"])), (header.index("y"), int(parameters["Ny"]))):
        axis = sorted({float(row[column]) for row in rows})
        kept = set(axis[:: (len(axis) - 1) // (nodes - 1)])
        rows = [row for row in rows if float(row[column]) in kept]
    with open("fields.csv", "w", newline="") as stream:
        csv.writer(stream, delimiter=";", lineterminator="\n").writerows([header, *rows])
runpy.run_path(str(here / "shared_fake.py"), run_name="__main__")
"""


_NEWTON = (
    '<SolverFeature op="Time" tag="t1"><SolverFeature op="FullyCoupled" tag="fc1"><propertyValue name="p:maxiter" value="{maxiter}"/>'
    '<propertyValue name="p:jtech" value="{jtech}"/><propertyValue name="p:dtech" value="const"/><propertyValue name="p:damp" value="{damp}"/>'
    "</SolverFeature></SolverFeature>"
)


@dataclass(frozen=True, slots=True)
class _Replays:
    """One copied Source with a configuration file that every call writes anew."""

    source: FakeSource
    root: Path

    @property
    def case_directory(self) -> Path:
        return self.source.storage / "01_generation/transient_drying" / self.source.source_name / "materials" / _CASE

    def plan(self, variants: dict[str, Any], *, source: str | None = None, case: str = _CASE) -> replay.ReplayPlan:
        path = self.root / "trial.yaml"
        content = {"source": source or self.source.source_name, "runs": [{"cases": [case], "variants": variants}]}
        path.write_text(yaml.safe_dump(content), encoding="utf-8")
        return replay.load_replay_plan(path)

    def run(self, plan: replay.ReplayPlan) -> dict[str, str]:
        states = replay.run_replays(plan, workers=2, storage_root=self.source.storage, work_root=self.root / "work")
        return {state.run.variant: state.state for state in states}

    def received(self) -> list[Path]:
        return list((self.source.solver_directory / "received").glob("*"))

    def result(self, variant: str) -> Path:
        return self.source.storage / "01_generation/replays/trial" / _CASE / variant

    def parent_tables(self) -> dict[str, bytes]:
        payload = json.loads((self.case_directory / "inputs/case.json").read_text(encoding="utf-8"))
        return case_service.render_input_files(case_service.read_case_inputs(self.case_directory / "inputs", payload), payload["input_contract"])


@pytest.fixture(scope="session")
def transient_source(tmp_path_factory: pytest.TempPathFactory) -> FakeSource:
    root = tmp_path_factory.mktemp("transient-source")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        monkeypatch.setenv("GENERATION_GIT_COMMIT", "a" * 40)
        monkeypatch.setenv("STORAGE_ROOT", str(root / "scientific-storage"))
        monkeypatch.setenv("PROJECT_ROOT", str(root / "project"))
        return build_fake_source(root, simulation_profile="transient_drying", designs={"train": 1, "validation": 1, "test": 1})


@pytest.fixture
def replays(transient_source: FakeSource, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Replays:
    source = copy_fake_source(transient_source, tmp_path)
    solver = source.solver_directory / "fake_comsol.py"
    shutil.copy(solver, source.solver_directory / "shared_fake.py")
    solver.write_text(_RECORDING_COMSOL, encoding="utf-8")
    monkeypatch.setenv("PROJECT_ROOT", str(source.project))
    monkeypatch.setenv("STORAGE_ROOT", str(source.storage))
    monkeypatch.setenv("PATH", str(source.solver_directory), prepend=":")
    monkeypatch.setenv("GENERATION_GIT_COMMIT", "b" * 40)
    return _Replays(source, tmp_path)


def _table(data: bytes) -> dict[str, np.ndarray]:
    header, *rows = csv.reader(io.StringIO(data.decode()), delimiter=";")
    return dict(zip(header, np.array(rows, dtype=np.float64).T, strict=True))


def test_mesh_and_tolerance_reach_comsol_as_parameters_on_the_parent_tables(replays: _Replays, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(templates, "read_template_parameters", lambda _template: {"rel_tol": "0.003"})
    variants = {"coarse": {"mesh": _MESH, "relative_tolerance": 0.01}, "pressure": {"inlet_pressure_factor": 0.5}}
    assert replays.run(replays.plan(variants)) == {"coarse": "done", "pressure": "done"}
    received = {json.loads((item / "parameters.json").read_text())["Nx"]: item for item in replays.received()}
    # The pressure variant runs with the command of a campaign case: the parent mesh and no tolerance.
    normal, coarse = (json.loads((received[nodes] / "parameters.json").read_text()) for nodes in ("17", "9"))
    assert "rel_tol" not in normal
    assert coarse == {**normal, "Nx": "9", "Ny": "6", "rel_tol": "0.01"}
    parent = replays.parent_tables()
    assert {name: (received["9"] / name).read_bytes() for name in parent} == parent
    changed = {name: (received["17"] / name).read_bytes() for name in parent}
    fields, parent_fields = _table(changed.pop("fields.csv")), _table(parent.pop("fields.csv"))
    np.testing.assert_array_equal(fields.pop("p_in_bc"), 0.5 * parent_fields.pop("p_in_bc"))
    np.testing.assert_equal(fields, parent_fields)
    assert changed == parent

    arrays, record = replay.load_replay_result(replays.result("coarse"))
    np.testing.assert_allclose(arrays["x"], np.unique(parent_fields["x"])[::2])
    np.testing.assert_array_equal(arrays["times_h"], [0.0, 1.0, 1.5])
    assert arrays["w_int"].shape == (3, 6, 9)
    assert arrays["p"].shape == (6, 9)
    assert arrays["T"][2, 0, 0] == pytest.approx(296.0 - 0.15)
    assert record["parent"]["case"] == _CASE
    assert record["variant"] == variants["coarse"]
    assert record["target_reached"]
    assert 0.0 < record["drying_time_h"] < 1.0
    assert record["simulated_end_h"] == 1.5
    assert record["wall_seconds"].items() >= {"airflow": 3.5, "drying": 7.25, "both": 10.75}.items()
    assert record["comsol_version"] == "COMSOL 6.4.0.293"
    assert record["code"] == {"git_commit": "b" * 40, "source_tree": None}
    states = replays.result("coarse") / "states.h5"
    states.write_bytes(states.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="digest"):
        replay.load_replay_result(replays.result("coarse"))


def test_the_full_newton_solver_is_a_template_of_the_same_model_beside_the_parents(replays: _Replays) -> None:
    """
    Finds a solver variant that runs the parent's template, one of another model or one with the parent's Newton settings.

    Also a continued configuration that mixes two templates, a scratch identity that still names the parent's template, and a mesh refused
    for nodes off the parent grid.
    """
    plan, storage = replays.plan({"newton": {"solver": "full_newton", "mesh": _MESH}}), replays.source.storage
    solver = replay._frozen_campaign(plan, storage=storage).template.absolute_path.with_name("transient_drying_full_newton_template.mph")
    model = synthetic_transient_dmodel()
    newton = model.replace("</Model>", _NEWTON.format(maxiter=25, jtech="onevery", damp=1) + "</Model>")
    slow = model.replace("</Model>", _NEWTON.format(maxiter=5, jtech="once", damp=0.7) + "</Model>")
    for dmodel, refusal in ((newton.replace("w_int", "w_surf"), "does not hold the model"), (slow, "does not hold the full_newton settings")):
        write_synthetic_template(solver, dmodel=dmodel, note="wrong")
        with pytest.raises(ValueError, match=refusal):
            replays.run(plan)
    assert replays.received() == []
    write_synthetic_template(solver, dmodel=newton, note="full Newton")
    digest = hashlib.sha256(solver.read_bytes()).hexdigest()
    assert replays.run(plan) == {"newton": "done"}
    assert replay.load_replay_result(replays.result("newton"))[1]["template_sha256"] == digest
    assert json.loads((replays.received()[0] / "case.json").read_text(encoding="utf-8"))["template"]["sha256"] == digest
    write_synthetic_template(solver, dmodel=newton, note="built again")
    more = replays.plan({"newton": {"solver": "full_newton", "mesh": _MESH}, "fine": {"solver": "full_newton"}})
    with pytest.raises(ValueError, match="ran another full_newton template"):
        replays.run(more)
    between = replays.plan({"between": {"mesh": {"nx": 6, "ny": 4}}})
    assert list(replay.admit_parents(between, between.runs, storage=storage)) == [_CASE]


def _outside_air(replays: _Replays) -> tuple[np.ndarray, dict[str, Any]]:
    payload = json.loads((replays.case_directory / "inputs/case.json").read_text(encoding="utf-8"))
    return np.array(payload["schedule_diagnostics"]["source_air_temperature_K"]), payload


def test_a_heater_plan_gives_comsol_the_table_a_planner_sees_and_changes_nothing_else(replays: _Replays) -> None:
    outside, payload = _outside_air(replays)
    rises = np.linspace(0.0, 30.0, outside.size)
    assert replays.run(replays.plan({"network": {"heating": {"rise_K": rises.tolist()}}})) == {"network": "done"}
    parent = replays.parent_tables()
    tables = {name: (replays.received()[0] / name).read_bytes() for name in parent}
    schedule, parent_schedule = _table(tables.pop("schedule.csv")), _table(parent.pop("schedule.csv"))
    assert tables == parent
    knots = np.array([time in schedule["t"] and time >= 1.0 for time in range(outside.size)])
    rows = np.isin(schedule["t"], np.flatnonzero(knots))
    cap = payload["sampled_values"]["heater.inlet_cap"]
    np.testing.assert_array_equal(schedule["T_in_bc"][rows], np.maximum(outside, np.minimum(outside + rises, cap))[knots])
    inlet = replay.case_inlets(replays.source.source_name, [_CASE], storage=replays.source.storage)[_CASE]
    planned = inlet.table(inlet.outside_temperature, inlet.humidity_ratio, rises)
    np.testing.assert_array_equal(planned, np.column_stack([schedule[name] for name in ("t", "T_in_bc", "omega_in_bc")]))
    np.testing.assert_array_equal(schedule["omega_in_bc"][rows], parent_schedule["omega_in_bc"][rows])
    # The ramp starts from the parent's grain, whatever the heater does.
    assert [column[0] for column in schedule.values()] == [column[0] for column in parent_schedule.values()]


@pytest.mark.parametrize(
    ("variant", "options", "fault", "message"),
    [
        ({"relative_tolerance": 0.01}, {}, None, "rel_tol"),
        ({"mesh": {"nx": 9, "ny": 12}}, {}, None, "coarser than the parent"),
        ({"solver": "full_newton"}, {}, None, "is missing"),
        ({"heating": {"rise_K": [3.0]}}, {}, None, "one rise for each"),
        ({"mesh": _MESH}, {"source": "lentil-9"}, None, "campaign-run"),
        ({"mesh": _MESH}, {"case": "lentil/case_0099"}, None, "no case"),
        ({"mesh": _MESH}, {}, "missing", "inputs"),
        ({"mesh": _MESH}, {}, "changed", "hash or size"),
    ],
)
def test_an_impossible_replay_is_refused_before_any_solve(
    replays: _Replays, variant: dict[str, Any], options: dict[str, str], fault: str | None, message: str
) -> None:
    store = replays.case_directory / "inputs/inputs.h5"
    if fault == "missing":
        store.unlink()
    elif fault == "changed":
        data = bytearray(store.read_bytes())
        data[-1] ^= 1
        store.write_bytes(data)
    with pytest.raises((FileNotFoundError, ValueError), match=message):
        replays.run(replays.plan({"trial": variant}, **options))
    assert replays.received() == []


@pytest.mark.parametrize(
    ("runs", "message"),
    [
        ("- {cases: [lentil/case_0001], variants: {a: {mash: {nx: 9, ny: 6}}}}", "mash"),
        ("- {cases: [lentil/case_0001], variants: {a: {}}}", "at least one"),
        ("- {cases: [lentil/case_0001], variants: {a: {solver: fast}}}", "one of"),
        ("- {cases: [lentil/case_0001], variants: {a: {inlet_pressure_factor: 1.0}}}", "change"),
        ("- {cases: [lentil/case_0001, lentil/case_0001], variants: {a: {inlet_pressure_factor: 0.9}}}", "once"),
        ("- {cases: [lentil/case_0001], variants: {a: {inlet_pressure_factor: 0.9}, a: {inlet_pressure_factor: 0.8}}}", "a"),
        ("- {cases: [lentil/case_0001], variants: {a: {heating: {rise_K: 3.0}}}}", "a list with one rise per knot"),
        (
            "- {cases: [lentil/case_0001], variants: {a: {inlet_pressure_factor: 0.9}}}\n"
            "  - {cases: [lentil/case_0002], variants: {a: {inlet_pressure_factor: 0.8}}}",
            "two different settings",
        ),
    ],
)
def test_the_loader_refuses_what_the_contract_does_not_name(tmp_path: Path, runs: str, message: str) -> None:
    path = tmp_path / "trial.yaml"
    path.write_text(f"source: any\nruns:\n  {runs}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        replay.load_replay_plan(path)


def test_a_failed_run_is_recorded_and_only_it_runs_again(
    replays: _Replays, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = replays.plan({"coarse": {"mesh": _MESH}, "pressure": {"inlet_pressure_factor": 0.95}})
    arguments = [str(replays.root / "trial.yaml"), "--storage-root", str(replays.source.storage)]
    monkeypatch.setenv("FAIL_NX", "9")
    assert replays.run(plan) == {"coarse": "failed", "pressure": "done"}
    assert cli_generation_replay.main([*arguments, "--list"]) == 0
    assert "exited with status 7" in capsys.readouterr().out
    assert cli_generation_replay.main([*arguments, "--module"]) == 0
    assert capsys.readouterr().out == "Comsol/test-fixture\n"  # of the parent campaign, not of the current site configuration
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    command = [*arguments, "--workers", "1", "--work-root", str(replays.root / "work")]
    assert cli_generation_replay.main(command) == 2
    monkeypatch.delenv("FAIL_NX")
    assert cli_generation_replay.main(command) == 0
    assert len(replays.received()) == 4
    assert list((replays.root / "work").iterdir()) == []
    with pytest.raises(ValueError, match="new name"):
        replays.run(replays.plan({"pressure": {"inlet_pressure_factor": 0.9}}))
