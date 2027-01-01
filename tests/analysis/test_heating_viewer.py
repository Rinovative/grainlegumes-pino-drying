"""Protect the viewer of the heating plans: nothing later shown as known, true limits, fixed scales, and few reads.

Responsibilities:
  - Compare the pictures of a load with those of the same load whose later weather, plans and states differ
  - Tie plan, drafts and limits to what the files hold for the hour, and COMSOL's course to the replay it is read from
  - Drive the panel over runs, loads, methods, hours and content, and draw the frames of its GIF export

Design principles:
  - The files are synthetic and written once; pictures are read through the identifiers of their artists
  - Image and GIF encoding are no contract here; the GIF writer has its own tests

This module does NOT:
  - Plan or judge loads, or check colours and positions
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.collections import QuadMesh
from support.heating_files import HOPELESS, REPLAYED, RUN, write_heating_files

from src import analysis, common
from src.analysis.evaluation import evaluation_heating_viewer as viewer
from src.analysis.evaluation.evaluation_plot import evaluation_plot_heating as plots

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from matplotlib.figure import Figure

EVERYTHING: dict[str, Any] = {"maps": tuple(plots.MAPS), "extras": tuple(plots.EXTRAS)}


@pytest.fixture(scope="module")
def _files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, viewer.CaseBed]:
    """Write the files once and return their storage root with the bed of the loads."""
    root = tmp_path_factory.mktemp("heating")
    return root, write_heating_files(root)


@pytest.fixture
def reads(_files: tuple[Path, viewer.CaseBed], monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Put the invented bed in place of the published Source cases and return the cases and replays in the order they are read."""
    read, load_result = list[str](), viewer.replay.load_replay_result
    monkeypatch.setattr(viewer, "read_case_bed", lambda source, _root: (read.append(source["case_id"]), _files[1])[1])
    monkeypatch.setattr(viewer.replay, "load_replay_result", lambda path: (read.append(path.name), load_result(path))[1])
    return read


@pytest.fixture
def storage(_files: tuple[Path, viewer.CaseBed], reads: list[str]) -> Path:  # noqa: ARG001 -- the invented bed
    """Return the storage root of the files."""
    return _files[0]


@pytest.fixture
def replayed(storage: Path) -> viewer.OpenedLoad:
    """Open the load whose network plan has a replay."""
    return viewer.OpenedLoad(viewer.read_plan_files(storage)[0], REPLAYED, storage)


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """Close the figures of a test."""
    yield
    plt.close("all")


def _artists(figure: Figure) -> dict[str, np.ndarray]:
    """Return the drawn points of every marked line and scatter and the values of every marked map."""
    found: dict[str, np.ndarray] = {}
    for index, axis in enumerate(figure.axes):
        drawn: list[tuple[Any, Any]] = [(line, line.get_xydata()) for line in axis.lines]
        drawn += [(item, item.get_offsets() if item.get_array() is None else item.get_array()) for item in axis.collections]
        found |= {f"{index}/{number}/{item.get_gid()}": np.ma.filled(values, np.nan) for number, (item, values) in enumerate(drawn) if item.get_gid()}
    return found


def _marked(figure: Figure, gid: str) -> list[np.ndarray]:
    """Return the drawn points of every artist marked ``gid``."""
    return [values for key, values in _artists(figure).items() if key.endswith(f"/{gid}")]


def _meshes(figure: Figure) -> list[Any]:
    """Return the maps and the colour bars of a picture."""
    return [item for axis in figure.axes for item in axis.collections if isinstance(item, QuadMesh)]


def _frame(figure: Figure) -> tuple[Any, ...]:
    """Return the size, the axis limits and the colour bands of a picture."""
    limits = [(*axis.get_xlim(), *axis.get_ylim()) for axis in figure.axes]
    return tuple(figure.get_size_inches()), limits, [tuple(mesh.norm.boundaries) for mesh in _meshes(figure)]


def _later_changed(load: plots.HeatingLoad, hour: float) -> plots.HeatingLoad:
    """Return ``load`` with other weather, heating, decisions, states and ends after ``hour``."""
    methods, arrays = {}, dict(load.arrays)
    for method, item in load.record["methods"].items():
        ends = {name: {**item[name], "time_h": 1.0} for name in ("predicted", "solver") if name in item}
        decisions = [decision if decision["hour"] <= hour else {**decision, "end_h": 1.0} for decision in item.get("decisions", [])]
        methods[method] = item | ends | ({"decisions": decisions} if decisions else {})
        times = {"inlet": load.arrays["hours"]} | dict.fromkeys(("forecast", "chosen", "draft"), np.array([each["hour"] for each in decisions]))
        for name, values in load.of(method).items():
            if name != "times":
                late = times.get(name.split("_")[0], load.arrays[f"{method}__times"]) > hour
                other = ~values if values.dtype == bool else 0.9 * values
                arrays[f"{method}__{name}"] = np.where(late.reshape(-1, *[1] * (values.ndim - 1)), other, values)
    for name in ("outside_T", "outside_humidity"):
        arrays[name] = np.where(load.arrays["hours"] > hour, 0.9 * load.arrays[name], load.arrays[name])
    return replace(load, record={**load.record, "methods": methods}, arrays=arrays)


@pytest.mark.parametrize("method", ["network", "fixed"])
def test_a_picture_shows_nothing_later_as_known(replayed: viewer.OpenedLoad, method: str) -> None:
    """Finds a curve, map, draft or number of the status line that is taken from after the hour."""
    loads = replayed.load, _later_changed(replayed.load, 77.0)
    drawn, other = (plots.plot_hour(load, method, 77.0, comsol=replayed.comsol(method), **EVERYTHING) for load in loads)
    expected, actual = _artists(drawn), _artists(other)
    assert expected.keys() == actual.keys()
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values, err_msg=name)
    assert [text.get_text() for text in other.texts] == [text.get_text() for text in drawn.texts]
    for known in ("outside", "driven", "wet_end"):
        assert _marked(drawn, known)
        assert all(values[:, 0].max() <= 77.0 for values in _marked(drawn, known))


@pytest.mark.parametrize(("hour", "row"), [(0.0, 0), (71.0, 2), (72.0, 3)])
def test_plan_and_drafts_are_those_of_the_file_for_the_last_decision(replayed: viewer.OpenedLoad, hour: float, row: int) -> None:
    """Finds a decision taken one too early or too late, an inlet that is derived or outlasts the plan, and a latest end after the deadline."""
    load = replace(replayed.load, record={**replayed.load.record, "deadline_h": 60.0})
    run, decision, hours = load.of("network"), load.record["methods"]["network"]["decisions"][row], load.arrays["hours"]
    figure = plots.plot_hour(load, "network", hour, **EVERYTHING)
    ahead = hours >= hour
    until_end = ahead & (hours <= decision["end_h"])
    (planned,), drafts, (_temperature, humidity) = (_marked(figure, gid) for gid in ("planned", "draft", "assumed"))
    np.testing.assert_allclose(planned[:, 1], run["chosen_inlet_T"][row][until_end] - 273.15, atol=1e-4)
    np.testing.assert_allclose([line[:, 1] for line in drafts], run["draft_inlet_T"][row][:, until_end] - 273.15, atol=1e-4)
    np.testing.assert_allclose(humidity[:, 1], 100.0 * run["forecast_humidity"][row][ahead], rtol=1e-6)

    (late,), (admissible,), (chosen,), (latest,) = (_marked(figure, gid) for gid in ("not admissible", "admissible", "chosen", "latest"))
    ends, drawn = run["draft_end"][row], np.concatenate([admissible, late])
    assert set(drawn[drawn[:, 0] <= 168.0][:, 0]) == set(ends[ends <= 168.0].astype(float))
    assert len(admissible) == run["draft_admissible"][row].sum()
    assert tuple(chosen[0]) == (decision["end_h"], decision["energy_kwh"])
    assert np.abs(drawn - chosen).max(axis=1).min() < 1e-3
    assert latest[0, 0] == pytest.approx(60.0 - 0.1 * max(60.0 - decision["hour"], 0.0))
    (latest,) = _marked(plots.plot_hour(load, "solver", 0.0, **EVERYTHING), "latest")
    assert latest[0, 0] == pytest.approx(48.0)  # each method keeps its own reserve


@pytest.mark.parametrize("method", list(plots.METHODS))
def test_the_status_judges_the_whole_bed_and_keeps_a_missed_deadline(replayed: viewer.OpenedLoad, method: str) -> None:
    """Finds a limit read from the kept nodes, a deadline a late but dry bed is forgiven, and an end that is not the one of the shown course."""
    load, last = replayed.load, float(replayed.load.arrays[f"{method}__times"][-1])
    end = load.record["methods"][method]["predicted" if method == "network" else "solver"]["time_h"]

    def status(deadline: float, share: float, hour: float = last) -> str:
        arrays = {**load.arrays, f"{method}__mould_max": np.full(load.arrays[f"{method}__times"].size, share)}
        return plots._status(replace(load, record={**load.record, "deadline_h": deadline}, arrays=arrays), method, hour)

    assert "deadline missed" in status(end - 0.1, 0.5)
    assert "limits kept" in status(end - 0.1, 0.5, hour=end - 4.0)
    assert "limits kept" in status(end + 0.1, 0.999)
    assert "mould possible" in status(end + 0.1, 1.0)
    assert "deadline missed, mould possible" in status(end - 0.1, 1.0)


def test_a_diverged_course_has_its_picture_and_its_row(replayed: viewer.OpenedLoad) -> None:
    """Finds a picture or a table that fails on the values the planner stores for a bed whose prediction was lost."""
    load, arrays = replayed.load, dict(replayed.load.arrays)
    for name in ("wet_end", "mould_max", "moisture"):  # its last state
        arrays[f"network__{name}"] = arrays[f"network__{name}"].copy()
        arrays[f"network__{name}"][-1] = math.inf if name == "wet_end" else math.nan
    lost = {**load.record["methods"]["network"], "solver": {"time_h": math.inf, "energy_kwh": 1.0, "mould_share": math.inf}}
    load = replace(load, record={**load.record, "methods": {**load.record["methods"], "network": lost}}, arrays=arrays, judged=None)
    figure = plots.plot_hour(load, "network", float(arrays["network__times"][-1]))
    assert "diverged" in figure.texts[-1].get_text()
    assert plots._result_cells(load, "network")[-1] == "deadline missed, mould possible"


def test_comsol_course_reads_the_replay_at_the_nodes_of_the_course_file(replayed: viewer.OpenedLoad) -> None:
    """Finds swapped axes, wrong nodes and mixed-up water compartments: the invented replay is the network's course dried a little slower."""
    course, own = replayed.comsol("network"), replayed.load.of("network")
    assert course is not None
    assert course["moisture"].shape[1:] == own["moisture"].shape[1:]
    for name in plots.MAPS:
        np.testing.assert_allclose(course[name][0], own[name][0], atol=1e-3)
    late = (int(np.argmax(times == 76.0)) for times in (course["times"], own["times"]))
    assert np.corrcoef(*(states["moisture"][index].ravel() for states, index in zip((course, own), late, strict=True)))[0, 1] > 0.98
    assert np.all(np.diff(course["mould"], axis=0) >= 0.0)
    assert course["wet_end"][0] == pytest.approx(own["wet_end"][0], abs=0.1)


@pytest.mark.parametrize(
    ("case", "method", "columns"),
    [(REPLAYED, "solver", 2), ("case_0007", "network", 1), (REPLAYED, "fixed", 1), (HOPELESS, "solver", 1)],
    ids=["replay", "no-replay", "no-decisions", "never-dry"],
)
def test_every_kind_of_load_gives_its_pictures(storage: Path, case: str, method: str, columns: int) -> None:
    """Finds an exception for a missing replay, a method without decisions, few drafts and a target that is never reached, and an overfull default."""
    opened = viewer.OpenedLoad(viewer.read_plan_files(storage)[0], case, storage)
    load, comsol = opened.load, opened.comsol(method)
    default, full = (plots.plot_hour(load, method, 60.0, comsol=comsol, **content) for content in ({}, EVERYTHING))
    assert len(default.axes) == 2 + 2 * columns  # every map has its colour bar
    assert len(full.axes) == (3 if method == "fixed" else 4) + 2 * 3 * columns
    figure = plots.plot_methods(load, (method,))
    assert {line.get_gid() for axis in figure.axes for line in axis.lines if line.get_gid()} == {method}
    (table,) = (table for axis in figure.axes for table in axis.tables)
    ends = [table[row, 1].get_text().get_text() for row in range(1, len(plots.METHODS) + 1)]
    assert all(end.startswith("not") is (case == HOPELESS) for end in ends)


def test_opened_loads_and_shared_replays_are_read_once(storage: Path, reads: list[str]) -> None:
    """Finds a load read again after another one was shown, and a replay read once per method that drove its plan."""
    selection = viewer._Selection(viewer.read_plan_files(storage), storage)
    for case in (REPLAYED, HOPELESS, REPLAYED):
        selection.case_id = case
        assert (selection.opened().comsol("network") is None) is (case == HOPELESS)
        assert selection.opened().comsol("solver") is selection.opened().comsol("network")
    assert reads == [REPLAYED, "network", HOPELESS]


def _widgets(root: Any) -> dict[str, Any]:
    """Return the described widgets below ``root``."""
    found = {root.description: root} if getattr(root, "description", "") else {}
    for child in getattr(root, "children", ()):
        found |= _widgets(child)
    return found


@pytest.fixture
def view(storage: Path, unencoded_figures: list[Figure]) -> tuple[dict[str, Any], list[Figure], dict[str, Any]]:
    """Return the controls of the hour view on the load with a replay, the figures it shows and its export state."""
    selection, state = viewer._Selection(viewer.read_plan_files(storage), storage), {}
    selection.case_id = REPLAYED
    panel = viewer._hour_view(selection, export_state=state, export_plot_name="hour", export_title="Hour")
    return _widgets(panel.widget), unencoded_figures, state


def test_controls_step_through_the_decisions_and_switch_the_load(view: tuple[dict[str, Any], list[Figure], dict[str, Any]]) -> None:
    """Finds a step to a wrong hour, an hour range left from the last load, and more than one drawing per change."""
    controls, shown, state = view
    controls["Next decision"].click()
    controls["Next decision"].click()
    assert (controls["Hour [h]"].value, len(shown)) == (48, 3)
    assert state["filename_stem"].endswith(f"{REPLAYED}__network__t_48h")
    assert controls["Hour [h]"].max < 168
    controls["Load"].value = HOPELESS
    assert (controls["Hour [h]"].max, len(shown)) == (168, 4)
    controls["Plans"].value = 1  # holds the replayed load only
    assert (controls["Load"].value, len(shown)) == (REPLAYED, 5)


def test_the_gif_exports_what_is_shown_with_fixed_scales(
    view: tuple[dict[str, Any], list[Figure], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finds an axis, a colour scale or a size that follows the hour, and an export of another course or content than the shown one."""
    controls, shown, _state = view
    calls: list[Mapping[str, Any]] = []
    monkeypatch.setattr(analysis.ui.gif, "export_gif", lambda _status, **call: calls.append(call))
    controls["Hour [h]"].value = 60
    for name in ("mould", "T"):
        controls[plots.MAPS[name]].value = True
    for label in plots.EXTRAS.values():
        controls[label].value = True
    controls["Export GIF"].click()
    (call,) = calls
    assert call["times"] == [*np.arange(0.0, call["times"][-1] + 1.0, 4.0)]
    expected = _frame(shown[-1])
    assert call["size_in"] == pytest.approx(expected[0])
    figure, draw = call["prepare"]()
    for time in (0.0, call["times"][-1]):
        assert draw(time) is figure
        assert _frame(figure) == expected


def test_the_plans_of_all_runs_are_listed_judged_ones_first(storage: Path, tmp_path: Path) -> None:
    """Finds a run whose plans are missing, a panel that opens on an unjudged file, and files that read alike in the choice."""
    files = viewer.read_plan_files(storage)
    assert [file.verdict is not None for file in files] == [True, False]
    assert all(file.label.startswith("ID test") for file in files)
    assert files[0].label != files[1].label
    assert [load["deadline_h"] for load in files[0].loads] == [96.0, 120.0, 168.0]
    for name in ("uno_m64x64__seed-9__a0", "uno_m64x64__seed-10__a0", "pi-uno_m64x64__seed-9__a0"):
        run = (tmp_path / RUN).with_name(name)
        folder = common.paths.resolve_heating_plans_dir(run)
        folder.mkdir(parents=True)
        common.paths.resolve_run_config_path(run).touch()
        content = {**files[1].record, "identity": {"drying_run": {"scientific_run_name": name}}}
        (folder / "plans-ba9876543210.json").write_text(json.dumps(content), encoding="utf-8")
    networks = {file.label.partition(" · ID test")[0] for file in viewer.read_plan_files(tmp_path)}
    assert networks == {"PI-U-NO", "U-NO · seed-9", "U-NO · seed-10"}


def test_a_closed_panel_has_read_json_alone(storage: Path, tmp_path: Path, reads: list[str], unencoded_figures: list[Figure]) -> None:
    """Finds a Source case or the configuration of the run read before the panel opens, and a crash without any plans."""
    panel = viewer.heating_plan_panel(storage)  # the configuration is no valid YAML
    assert reads == []
    _widgets(panel)["Heating plans - Open"].click()
    assert (reads, len(unencoded_figures)) == (["case_0007"], 1)
    assert "cli_heating_plans" in getattr(viewer.heating_plan_panel(tmp_path), "value", "")
