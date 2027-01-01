"""Show the heating plans of all drying runs in a notebook: step through a load, export it as a GIF, compare its methods.

Responsibilities:
  - List the plan files of every drying run with their verdicts, and read the course of one load when it is opened
  - Reduce COMSOL's replay of a driven plan to the wet end, the maps and the used time to mould on the nodes of the course file
  - Build the panel with the choice of plan file, load, method, hour and content, and with the PDF and the GIF export

Design principles:
  - The list of plans and loads needs the JSON files alone; a load, its Source case and a replay are read when they are shown, and the
    loads opened last stay in memory
  - A replay is known from the verdict, which names its configuration and the variant of every method
  - COMSOL's wet end is taken on the full grid, its maps on the nodes the methods store

This module does NOT:
  - Plan, judge or replay a load
  - Draw figures; ``evaluation_plot_heating`` does
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from src import analysis, common, domain, generation
from src.analysis.evaluation import evaluation_transient_artifact as transient_artifact
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.analysis.evaluation.evaluation_plot import evaluation_plot_heating as plots
from src.analysis.presentation import analysis_display_labels as display_labels
from src.analysis.presentation import analysis_moisture_display as moisture_display
from src.analysis.presentation import analysis_visual_semantics as visual_semantics
from src.datasets.packages import dataset_packages_generated_batch as generated_batch
from src.generation import generation_replay as replay

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    import ipywidgets as widgets
    from matplotlib.figure import Figure

    from src.analysis.ui.analysis_ui_controls import ChannelChecks
    from src.analysis.ui.analysis_ui_panel import ViewPanel

_DRYING: Final = "transient_drying"
_VERDICT_SUFFIX: Final = "__verdict"
_ROLE_LABELS: Final = {"confirmation": "Validation, second half", "id_test": "ID test", "material_ood": "Material OOD"}
_NO_FILES: Final = "No heating plans yet: write them with `python -m src.experiments.cli.cli_heating_plans plan <drying run> <flow run> …`."


@dataclass(frozen=True, slots=True, eq=False)
class PlanFile:
    """One call of ``plan``: its file, its label in the choice, its content, and the verdict on COMSOL's replays once there is one."""

    path: Path
    label: str
    record: Mapping[str, Any]
    verdict: Mapping[str, Any] | None

    @property
    def loads(self) -> list[Mapping[str, Any]]:
        """Return the loads by deadline, material and case, those that no known plan dries within the limits last."""
        return sorted(self.record["loads"], key=lambda load: (not load["feasible"], load["deadline_h"], load["material"], load["case_id"]))


@dataclass(frozen=True, slots=True, eq=False)
class CaseBed:
    """What the pictures need of the Source case of a load: its conditioning, and its target in points with the fraction limit."""

    static: np.ndarray
    scalars: np.ndarray
    target: float
    limit: float


def _entry(content: Mapping[str, Any], case_id: str) -> Mapping[str, Any]:
    """Return the entry of one load in a plan file or a verdict."""
    return next(load for load in content["loads"] if load["case_id"] == case_id)


def _run_name(record: Mapping[str, Any]) -> str:
    """Return the name of the drying run of a plan file."""
    return record["identity"]["drying_run"]["scientific_run_name"]


def _family(record: Mapping[str, Any]) -> str:
    """Return the model family of a plan file, which begins the name of its run."""
    return _run_name(record).partition("_")[0]


def read_plan_files(storage_root: Path | str) -> list[PlanFile]:
    """Return the plan files of all drying runs below a storage root, judged ones first and the ID test before validation."""
    paths, unique = common.paths, display_labels.unique_display_labels
    configs = sorted((paths.get_experiments_root(storage_root=storage_root) / _DRYING).rglob(paths.RUN_CONFIG_FILENAME))
    found = [path for config in configs for path in sorted(paths.resolve_heating_plans_dir(config.parent).glob("plans-*.json"))]
    records = {path: json.loads(path.read_text(encoding="utf-8")) for path in found}
    plans = [path for path in found if not path.stem.endswith(_VERDICT_SUFFIX)]
    runs = {path.parent: records[path] for path in plans}
    architectures = [visual_semantics.architecture_label(_family(run)) for run in runs.values()]
    networks = unique(architectures, [(_run_name(run), str(at)) for at, run in runs.items()])
    heads = {at: f"{network} · " if len(runs) > 1 else "" for at, network in zip(runs, networks, strict=True)}
    labels = unique([heads[path.parent] + _settings_text(records[path]) for path in plans], [(path.stem,) for path in plans])
    verdicts = [records.get(path.with_name(f"{path.stem}{_VERDICT_SUFFIX}.json")) for path in plans]
    files = [PlanFile(path, label, records[path], verdict) for path, label, verdict in zip(plans, labels, verdicts, strict=True)]
    return sorted(files, key=lambda file: (file.verdict is None, file.record["role"] != "id_test"))


def _settings_text(record: Mapping[str, Any]) -> str:
    """Return the role and the settings of a plan file, its deadline where all loads share one."""
    settings, deadlines = record["settings"], {load["deadline_h"] for load in record["loads"]}
    weather = "weather known" if settings["weather"] == "known" else f"every {settings['interval_h']:g} h"
    reserves = ", ".join(f"{method} {100 * share:g} %" for method, share in sorted(settings["reserve"].items()))
    parts = [_ROLE_LABELS[record["role"]], weather, f"{settings['drafts']} drafts", f"reserve {reserves}"]
    return " · ".join([*parts, *(f"deadline {hours:g} h" for hours in deadlines if len(deadlines) == 1)])


def read_case_bed(source: Mapping[str, Any], storage_root: Path | str) -> CaseBed:
    """Return the bed of the Source case a load names by its selector."""
    admitted = generation.publication.catalog.resolve_raw_case_reference(_DRYING, source, storage_root=storage_root)
    case = generated_batch.interpret_admitted_transient_source_case(admitted, task=domain.tasks.registry.get_task(_DRYING))
    stored, completion = case["stored_case"], case["completion"]
    # The copy lets go of the stored states.
    return CaseBed(stored.static.copy(), stored.scalars, 100.0 * completion["target_moisture_wb"], completion["target_wet_fraction_limit"])


def comsol_course(states: Mapping[str, np.ndarray], bed: CaseBed, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Return COMSOL's course from the ``states`` of a replay: times, the wet end of the full grid and the maps on the nodes ``x`` and ``y``."""
    fields = np.stack([states[name] for name in transient_artifact.STATE_ORDER], axis=1)
    wet_end = [rollout.wet_end_points(state, static=bed.static, scalars=bed.scalars, limit=bed.limit) for state in fields]
    rows, columns = (np.abs(states[name][:, None] - nodes).argmin(axis=0) for name, nodes in (("y", y), ("x", x)))
    temperature, humidity, surface, internal = np.moveaxis(fields[:, :, rows][..., columns].astype(np.float64), 1, 0)
    share = float(bed.scalars[transient_artifact.SCALAR_ORDER.index("f_surf")])
    density = bed.static[transient_artifact.STATIC_ORDER.index("rho_bu_dry")][rows][:, columns]
    times = states["times_h"]
    return {
        "times": times,
        "wet_end": np.asarray(wet_end, dtype=np.float64),
        "moisture": moisture_display.wet_basis_percent(share * surface + (1.0 - share) * internal, density),
        "T": temperature,
        "mould": np.stack([domain.drying_measures.mould_lag_used(temperature, humidity, times, time) for time in times]),
    }


class OpenedLoad:
    """One load of a plan file with its course, and COMSOL's course of a driven plan from its first use on."""

    def __init__(self, file: PlanFile, case_id: str, storage_root: Path | str) -> None:
        """Read the course file and the Source case of the load."""
        record, judged = _entry(file.record, case_id), None
        if file.verdict is not None:
            judged = _entry(file.verdict, case_id)["methods"]
            replays = common.paths.resolve_generation_replay_directory(file.verdict["replays"], storage_root=storage_root)
            self._replays = replays / record["source"]["material_family"] / record["source"]["case_id"]
        with np.load(file.path.with_suffix("") / f"{case_id}.npz") as stored:
            arrays = dict(stored)
        self._bed = read_case_bed(record["source"], storage_root)
        self.load = plots.HeatingLoad(record, arrays, self._bed.target, file.record["settings"]["reserve"], _family(file.record), judged)
        self._courses: dict[str, dict[str, np.ndarray] | None] = {}

    def comsol(self, method: str) -> dict[str, np.ndarray] | None:
        """Return COMSOL's course of the plan ``method`` drove, ``None`` without its replay; methods with the same plan share one."""
        if self.load.judged is None:
            return None
        variant = self.load.judged[method]["variant"]
        if variant not in self._courses:
            directory = self._replays / variant
            states = replay.load_replay_result(directory)[0] if directory.is_dir() else None  # the verdict outlives COMSOL's states
            self._courses[variant] = None if states is None else comsol_course(states, self._bed, self.load.arrays["x"], self.load.arrays["y"])
        return self._courses[variant]


class _Selection:
    """The plan file and the load that the views of one panel share, with the loads opened last."""

    def __init__(self, files: Sequence[PlanFile], storage_root: Path | str) -> None:
        self.files, self._storage_root = files, storage_root
        self.file, self.case_id = files[0], str(files[0].loads[0]["case_id"])
        self._opened = analysis.ui.panel.ViewCache()

    def options(self, file: PlanFile) -> list[tuple[str, str]]:
        """Return the loads of a file as options of the load choice."""
        return [
            (f"{load['deadline_h']:g} h · {plots.load_name(load)}{'' if load['feasible'] else ' · not feasible'}", load["case_id"])
            for load in file.loads
        ]

    def opened(self) -> OpenedLoad:
        """Return the chosen load, read unless it is among those opened last."""
        key = self.file.path, self.case_id
        if key not in self._opened:
            self._opened.put(key, OpenedLoad(self.file, self.case_id, self._storage_root))
        return self._opened.get(key)

    def row(self, view: Callable[[], ViewPanel], refresh: Callable[[], None]) -> widgets.Widget:
        """Return the row that chooses the plan file and the load; ``refresh`` draws the chosen load in ``view``."""
        controls = analysis.ui.controls
        choices = [(file.label, index) for index, file in enumerate(self.files)]
        file_choice = controls.dropdown(choices, description="Plans", value=self.files.index(self.file))
        texts = [label for file in self.files for label, _case in self.options(file)]
        load_choice = controls.dropdown(self.options(self.file), description="Load", value=self.case_id, width_texts=texts)

        def file_chosen(change: Mapping[str, Any]) -> None:
            with view().batch():
                self.file = self.files[change["new"]]
                kept = self.case_id
                options = self.options(self.file)
                load_choice.options = options  # selects the first load
                load_choice.value = kept if kept in dict(options).values() else options[0][1]
                self.case_id = str(load_choice.value)
                view().request(refresh)

        def load_chosen(change: Mapping[str, Any]) -> None:
            if change["new"] is not None:
                self.case_id = str(change["new"])
                view().request(refresh)

        file_choice.observe(file_chosen, names="value")
        load_choice.observe(load_chosen, names="value")
        return analysis.ui.panel.row(file_choice, load_choice)


def _checks(options: Mapping[str, str], title: str, checked: Sequence[str]) -> ChannelChecks:
    """Return one checkbox per entry of ``options`` with only ``checked`` on."""
    checks = analysis.ui.controls.ChannelChecks(tuple(options), labels=options, title=title)
    checks.rebind(tuple(options), labels=options, checked=checked)
    return checks


def _hour_view(selection: _Selection, *, export_state: dict[str, Any], export_plot_name: str, export_title: str) -> ViewPanel:
    """Return the view that steps through one load with one method and exports it as a GIF."""
    ui = analysis.ui
    export: dict[str, Any] = {"export_state": export_state, "export_plot_name": export_plot_name, "export_title": export_title}
    status = ui.controls.StatusLine()
    built: list[ViewPanel] = []

    def request(render: Callable[[], None]) -> None:
        built[0].request(render)

    methods = ui.controls.choice_group([(label, method) for method, label in plots.METHODS.items()], description="Method")
    hour = ui.navigation.CountControl(value=0, minimum=0, maximum=1, description="Hour [h]", on_change=lambda _hour: request(refresh))
    following = ui.controls.action_button("Next decision", kind="export")
    maps = _checks(plots.MAPS, "Maps", ("moisture",))
    extras = _checks(plots.EXTRAS, "Also show", ())
    fps = ui.controls.int_field("fps", value=ui.gif.DEFAULT_FPS, minimum=1, maximum=10)
    button = ui.controls.action_button("Export GIF", kind="export")
    button.tooltip = "Export the whole course of the load as it is shown; every scale stays fixed"

    def run() -> dict[str, np.ndarray]:
        """Return the arrays of the shown method, none for a method the plan file was written without."""
        return selection.opened().load.of(str(methods.value))

    def stem(part: str) -> str:
        return "__".join(("heating", selection.file.path.stem, selection.case_id, str(methods.value), part))

    def content() -> dict[str, Any]:
        """Return what the picture shows beside load, method and hour."""
        return {"comsol": selection.opened().comsol(str(methods.value)), "maps": maps.selected, "extras": extras.selected}

    def render() -> None:
        if not run() or not maps.selected:
            missing = "Select at least one map." if run() else "This plan file was written without this method."
            ui.viewers.clear_view(built[0], missing, **export)
            return

        def draw() -> Figure:
            return plots.plot_hour(selection.opened().load, str(methods.value), float(hour.value), **content())

        if ui.viewers.render_view(built[0], draw, **export):
            export_state["filename_stem"] = stem(f"t_{hour.value}h")

    def refresh() -> None:
        """Read the chosen load, fit the controls to the course of the chosen method and draw once."""
        try:
            shown = run()
        except Exception as error:  # noqa: BLE001 -- UI boundary shows the failure in place
            following.disabled = True
            ui.viewers.fail_view(built[0], error, **export)
            return
        with built[0].batch():
            if shown:
                hour.slider.max = math.ceil(shown["times"][-1])
                hour.disabled = False  # sets the step buttons for the new end
            following.disabled = extras.boxes["best_drafts"].disabled = extras.boxes["drafts"].disabled = "forecast_T" not in shown
            built[0].request(render)

    def step_on(_button: object) -> None:
        decisions = selection.opened().load.record["methods"][methods.value]["decisions"]
        later = [decision["hour"] for decision in decisions if decision["hour"] > hour.value]
        if later:
            hour.slider.value = int(later[0])
        else:
            status.set("No later decision: the bed is dry or the week is over.")

    def export_course() -> None:
        shown = run()
        if not shown or not maps.selected:
            status.set("[GIF] Choose a method of this plan file and at least one map.", "warning")
            return
        load, method, chosen = selection.opened().load, str(methods.value), content()
        geometry = plots.hour_geometry(load, method, chosen["maps"], chosen["extras"], compared=chosen["comsol"] is not None)

        def prepare() -> tuple[Figure, Callable[[float], Figure]]:
            figure, _grid = ui.plot_layout.map_figure(geometry)
            return figure, lambda time: plots.plot_hour(load, method, time, **chosen, figure=figure)

        ui.gif.export_gif(
            status,
            stem=stem("t-all"),
            times=[float(time) for time in shown["times"]],
            size_in=(geometry.figure_width, geometry.figure_height),
            prepare=prepare,
            fps=int(fps.value),
            progress_label="Course of the load",
            advice="Choose a load that dries sooner.",
        )

    guard = ui.controls.BusyGuard([button], status)
    following.on_click(step_on)
    button.on_click(lambda _button: guard.run(export_course, busy_text="[GIF] Exporting …"))
    methods.observe(lambda _change: request(refresh), names="value")
    for checks in (maps, extras):
        checks.observe(lambda: request(refresh))
    rows = [
        selection.row(lambda: built[0], refresh),
        ui.panel.row(methods),
        ui.panel.row(maps.widget, extras.widget),
        ui.panel.row(hour.widget, following, fps, button),
    ]
    built.append(ui.panel.ViewPanel(rows, status=status, slot=ui.panel.PlotSlot()))
    request(refresh)
    return built[0]


def _methods_view(selection: _Selection, *, export_state: dict[str, Any], export_plot_name: str, export_title: str) -> ViewPanel:
    """Return the view that shows all methods of one load beside each other."""
    ui = analysis.ui
    export: dict[str, Any] = {"export_state": export_state, "export_plot_name": export_plot_name, "export_title": export_title}
    built: list[ViewPanel] = []
    methods = _checks(plots.METHODS, "Methods", tuple(plots.METHODS))

    def render() -> None:
        if ui.viewers.render_view(built[0], lambda: plots.plot_methods(selection.opened().load, methods.selected), **export):
            export_state["filename_stem"] = f"heating__{selection.file.path.stem}__{selection.case_id}__methods"

    methods.observe(lambda: built[0].request(render))
    rows = [selection.row(lambda: built[0], render), ui.panel.row(methods.widget)]
    built.append(ui.panel.ViewPanel(rows, slot=ui.panel.PlotSlot()))
    built[0].request(render)
    return built[0]


def heating_plan_panel(storage_root: Path | str) -> widgets.Widget:
    """
    Return the panel of the heating plans of all drying runs, or one line that says how to write some.

    Parameters
    ----------
    storage_root : Path | str
        Storage root with the drying runs, their plan files, the Source cases and COMSOL's replays.

    Returns
    -------
    ipywidgets.Widget
        A collapsed panel with the views «Load hour by hour» and «Methods of a load»; nothing but the JSON files is read before it opens.

    """
    ui, files = analysis.ui, read_plan_files(storage_root)
    if not files:
        return ui.panel.text_html(_NO_FILES)
    selection, export_state = _Selection(files, storage_root), dict[str, Any]()
    views = (("Load hour by hour", _hour_view, "heating_hour"), ("Methods of a load", _methods_view, "heating_methods"))
    section = ui.notebook.view_section([(title, partial(view, selection), name) for title, view, name in views], export_state=export_state)
    panel = ui.notebook.LazyPanel([section], ["Heating plans"], open_label="Heating plans - Open", export_state=export_state)
    return cast("widgets.Widget", panel.widget)
