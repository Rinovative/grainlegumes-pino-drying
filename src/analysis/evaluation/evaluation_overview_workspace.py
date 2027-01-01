"""Show the overview of all finished networks in a notebook, one function per question of the research plan.

Responsibilities:
  - Turn each question into one widget: its controls, its picture and its tables
  - Say in one line which files are missing and what writes them where a question cannot be answered yet
  - Sum up what was read, with every file that could not be read

Design principles:
  - Every number comes from ``evaluation_overview``; this module only chooses columns, titles, labels and what a picture stresses
  - The default picture answers its question alone; whatever else is useful stands behind a control
  - A change of a control redraws its own section alone, and a failure stays in its place

This module does NOT:
  - Read files, define an order or compute a statistic
  - Draw into axes; the plot builders do
"""

from __future__ import annotations

import html
import textwrap
from typing import TYPE_CHECKING, Any, Final

import ipywidgets as widgets
import numpy as np
import pandas as pd

from src.analysis import ui
from src.analysis.presentation import analysis_display_labels as display_labels
from src.analysis.presentation import analysis_visual_semantics as visual_semantics

from . import evaluation_overview as overview
from . import evaluation_start_trials as start_trials
from .evaluation_plot import evaluation_plot_overview as plots

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.figure import Figure

_SECONDS: Final = overview.HEADINGS["seconds"]
_ERROR: Final = overview.HEADINGS["error"]
_EXPECTED: Final = "95 % error expected after a whole training [points]"  # of a trial
_STRONGEST: Final = 4  # searched settings the default picture of a study shows
_STRONGEST_PAIRS: Final = 10  # pairs of settings a table shows
_PLACES: Final = 7  # values from which on a searched setting is an axis of numbers
_BESIDE_POINT: Final = 22  # characters of a line beside a point; a method named with its processor needs several
_EVERY: Final = ("All", None)
_SHOWN: Final = (("Error", "error"), ("Seconds", "seconds"))  # what a matrix shows
_CELLS: Final = {"True": "yes", "False": "no", "inf": "\N{INFINITY}"}  # how a table writes them


def _table(frame: pd.DataFrame, title: str) -> widgets.VBox:
    """Return a table with its heading; its cells stay objects, so a whole number stays whole beside a missing one."""
    cells = {name: [_CELLS.get(str(cell), cell) for cell in column] for name, column in frame.items()}
    return ui.tables.styled_dataframe(pd.DataFrame(cells, dtype=object), title=title, heading_level=3)


def _line(text: str) -> widgets.HTML:
    """Return a text that wraps to the width of the page."""
    return widgets.HTML(f"<p>{html.escape(text)}</p>")


def _figure(build: Callable[..., Figure], *frames: Any, **look: Any) -> Figure | widgets.HTML:
    """Return a figure, or where it has nothing to draw the line that says so, which leaves the tables beside it."""
    try:
        return build(*frames, **look)
    except plots.NothingToDrawError as error:
        return _line(f"There is no plot: {error}")


def _section[T](
    read: Callable[[], T], draw: Callable[..., Sequence[Any]], controls: Callable[[T], dict[str, widgets.Widget]] = lambda _data: {}
) -> widgets.VBox:
    """Return what ``draw`` makes of the data ``read`` once and the values of the controls by name, or the line that says what is missing."""
    try:
        data = read()
    except overview.MissingEvidenceError as error:
        return widgets.VBox((ui.style.stylesheet_widget(), _line(str(error))))
    chosen: dict[str, Any] = controls(data)
    view = ui.panel.ViewPanel([ui.panel.row(*chosen.values())] if chosen else [], slot=ui.panel.PlotSlot())

    def answer(**values: Any) -> Sequence[Any]:
        try:
            return draw(data, **values)
        except overview.MissingEvidenceError as error:
            return [_line(str(error))]

    def render() -> None:
        ui.viewers.render_view(view, answer, kwargs={name: control.value for name, control in chosen.items()})

    for control in chosen.values():
        control.observe(lambda _change: view.request(render), names="value")
    render()
    return widgets.VBox((ui.style.stylesheet_widget(), view.widget))


def _points(rows: pd.DataFrame, x: pd.Series, best: str) -> pd.DataFrame:
    """Return rows, best first, as points of their error over ``x``: strong within the limit, and the first one named if it is finite."""
    names = [best if place == 0 and np.isfinite(float(error)) else None for place, error in enumerate(rows["error"])]
    return pd.DataFrame({"x": x, "y": rows["error"], "group": rows["family"], "strong": rows["holds"], "name": names})


def _levels(setting: pd.Series) -> pd.Series:
    """Return a searched setting as categories where a few values repeat or are no numbers, else as it is."""
    few = setting.nunique() < min(len(setting), _PLACES) or not setting.map(pd.api.types.is_number).all()
    return setting.astype("category") if few else setting


def _limit(value: float) -> plots.Reference:
    """Return a limit as the reference line of a plot."""
    return f"Limit {value:g}", value


def _reference(networks: pd.DataFrame) -> widgets.Dropdown:
    """Return the choice of the reference among compared networks, the best first."""
    return ui.controls.dropdown(list(zip(networks["label"], networks["identity"], strict=True)), description="Reference")


def summary(runs: overview.Overview) -> widgets.VBox:
    """Return how many runs, studies and other files were read, and every file that could not be read with its reason."""
    records = []
    for task, track in overview.TRACKS.items():
        own, plain = runs.rows[runs.rows["task"] == task], overview.plain_rows(runs, task)
        finished, scored = own[own["trial"].isna()], plain[plain["trial"].isna() & plain["error"].notna()]
        records.append({"Track": track, "Finished runs": finished["run"].nunique(), "of them scored": scored["run"].nunique()})
        records[-1] |= {"Networks": finished["identity"].nunique(), "Studies": sum(study.task == task for study in runs.studies)}
        records[-1] |= {"Trials with a prediction": int(own["trial"].notna().sum()), "Versions of the training code": finished["code"].nunique()}
    read = _table(pd.DataFrame(records, dtype=object), "What was read")
    unread = [_table(pd.DataFrame({"File and reason": runs.issues}), f"Could not be read ({len(runs.issues)})")] if runs.issues else []
    return widgets.VBox((ui.style.stylesheet_widget(), read, *unread))


def all_networks(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return every network, or run and scored trial, of a track with its error against its seconds, filtered and sorted as chosen."""
    keys = [column.key for column in overview.COLUMNS]
    keys.insert(keys.index("error") + 1, "holds")

    def controls(rows: pd.DataFrame) -> dict[str, widgets.Widget]:
        choice, both = ui.controls.dropdown, (_EVERY, ("yes", True), ("no", False))
        kinds = (("Single runs", False), ("Trials of the search", True))
        return {
            "by_network": ui.controls.choice_group([("Networks", True), ("Every run", False)], description="Points"),
            "network": choice([_EVERY, *((name, name) for name in sorted(set(rows["network"])))], description="Network"),
            "physics": choice(both, description="Physics loss"),
            "searched": choice([_EVERY, *kinds], description="Trainings", value=bool(rows["searched"].all())),
            "holds": choice(both, description="Holds the limit"),
            "sort": choice([("Best first", None), *((overview.HEADINGS[key], key) for key in keys)], description="Sort by"),
            "count": choice([("25", 25), ("100", 100), _EVERY], description="Rows"),
        }

    def draw(_rows: pd.DataFrame, *, by_network: bool, sort: str | None, count: int | None, **filters: Any) -> list[Any]:
        rows = overview.all_networks(runs, task, by_network=by_network, **filters)
        one, setting = ("network", "at its best setting") if by_network else ("run", "and prediction setting")
        figure = _figure(
            plots.plot_relations,
            {_SECONDS: _points(rows, rows["seconds"], visual_semantics.architecture_label(rows["family"].iloc[0]))},
            y_label=_ERROR,
            title=f"{overview.TRACKS[task]}: error against time, one point per {one}",
            limit=_limit(overview.LIMITS[task]),
            note="Coloured: holds the limit; ringed: the best",
        )
        shown = (rows if sort is None else rows.sort_values(sort)).head(count or len(rows))
        columns = [name for key in keys for name in (("seeds", "unscored") if by_network and key == "seed" else (key,))]
        return [figure, _table(overview.shown_table(shown, columns), f"{overview.TRACKS[task]}: {len(rows)} rows, one per {one} {setting}")]

    return _section(lambda: overview.all_networks(runs, task), draw, controls)


def short_against_full(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return how well the error of a short training tells that of the full one, and which runs could not be compared."""

    def controls(data: tuple[pd.DataFrame, pd.DataFrame, str]) -> dict[str, widgets.Widget]:
        return {"family": ui.controls.dropdown(list(zip(data[0]["Network"], data[0].index, strict=True)), description="Network")}

    def draw(data: tuple[pd.DataFrame, pd.DataFrame, str], *, family: str) -> list[Any]:
        table, pairs, alone = data
        mean, spread = table.loc[family, ["Factor full/short", "Spread around the factor"]].astype(float).fillna(1.0)
        points = pairs.rename(columns={"short": "x", "full": "y", "family": "group"}).assign(strong=True, name=None)
        figure = _figure(
            plots.plot_relations,
            {"95 % error of the short training [points]": points if family == "all" else points[points["group"] == family]},
            y_label="95 % error of the full training [points]",
            title=f"{overview.TRACKS[task]}: short against full training",
            factor=(mean, spread),
            note=f"Solid: mean factor {mean:.2f}, grey: its spread; dashed: equal errors",
        )
        left = _line(f"Without a partner that differs in the length alone, or without a finite error: {alone}.") if alone else None
        return [figure, _table(table, f"{overview.TRACKS[task]}: factor from the short to the full training"), left]

    return _section(lambda: overview.short_against_full(runs, task), draw, controls)


def search(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return the chosen study of a track: its trials over time, the settings that matter for the error and its best trials."""

    def controls(data: tuple[pd.DataFrame, dict[str, pd.DataFrame]]) -> dict[str, widgets.Widget]:
        names = dict.fromkeys(name for rows in data[1].values() for name in overview.setting_strengths(rows).index)
        options = [("Four strongest", _STRONGEST), _EVERY, *((overview.words(name), name) for name in names)]
        return {"study": ui.controls.dropdown(list(data[1]), description="Study"), "setting": ui.controls.dropdown(options, description="Settings")}

    def draw(data: tuple[pd.DataFrame, dict[str, pd.DataFrame]], *, study: str, setting: str | int | None) -> list[Any]:
        table, rows = data[0], data[1][study]
        settings = [setting] if isinstance(setting, str) else list(overview.setting_strengths(rows).index[:setting])
        over_time = {_SECONDS: _points(rows, rows["seconds"], f"Trial {rows['trial'].iloc[0]}")}
        over_settings = {overview.words(name).capitalize(): _points(rows, _levels(rows[name]), "") for name in settings if name in rows}
        look: dict[str, Any] = {"y_label": _EXPECTED, "limit": _limit(rows["limit"].iloc[0])}
        note = "Coloured: holds the limit; ringed: the best trial"
        return [
            _figure(plots.plot_relations, over_time, title=f"{study}: error against time", front=True, note=note, **look),
            _figure(plots.plot_relations, over_settings, title=f"{study}: error over the settings, the strongest first", **look),
            _table(overview.best_trials(rows), f"{study}: best trials"),
            _table(table, f"{overview.TRACKS[task]}: studies"),
        ]

    return _section(lambda: overview.search(runs, task), draw, controls)


def all_trials(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return every trial of every study of a track in one picture."""

    def draw(rows: pd.DataFrame) -> list[Any]:
        names = [visual_semantics.architecture_label(family) if won else None for family, won in zip(rows["family"], rows["won"], strict=True)]
        limits = rows[["family", "limit"]].drop_duplicates().itertuples(index=False, name=None)
        figure = _figure(
            plots.plot_relations,
            {_SECONDS: pd.DataFrame({"x": rows["seconds"], "y": rows["error"], "group": rows["family"], "strong": True, "name": names})},
            y_label=_EXPECTED,
            title=f"{overview.TRACKS[task]}: all trials of the search",
            group_limits=list(limits),
            note="Diamond: physics loss; ringed: winner; right of the frame: limit of each study",
        )
        return [figure]

    return _section(lambda: overview.all_trials(runs, task), draw)


def full_training(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return per study which networks are trained in full, the fastest first, and what came out."""
    return _section(lambda: overview.full_training(runs, task), lambda tables: [_table(table, study) for study, table in tables.items()])


def winners(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return the networks with several seeds, their means and every seed, and how the speed of the architectures compares."""

    def controls(_networks: pd.DataFrame) -> dict[str, widgets.Widget]:
        return {"every": ui.controls.choice_group([("Best of each architecture", False), ("All", True)], description="Networks")}

    def draw(networks: pd.DataFrame, *, every: bool) -> list[Any]:
        names = {"errors": "values", "error": "centre", "family": "group", "holds": "strong"}
        figure = _figure(
            plots.plot_value_groups,
            (networks if every else networks.drop_duplicates("family")).rename(columns=names).assign(low=np.nan, high=np.nan),
            x_label=_ERROR,
            title=f"{overview.TRACKS[task]}: networks with several seeds",
            reference=_limit(overview.LIMITS[task]),
            note="Fastest within the limit first, after it networks that lack a seed; small: single seeds; grey: misses the limit",
        )
        return [figure, _table(overview.winners(runs, networks), f"{overview.TRACKS[task]}: mean over the seeds, complete and fastest first")]

    title = f"{overview.TRACKS[task]}: seconds of the winners by architecture"
    speeds = _section(lambda: overview.architecture_speeds(runs, task), lambda table: [_table(table, title)])
    return widgets.VBox((_section(lambda: overview.compared_networks(runs, task), draw, controls), speeds))


def flow_drying_pairs(runs: overview.Overview) -> widgets.VBox:
    """Return the chain for every pair of an airflow and a drying network, and the pairs that do not count with the reason."""

    def draw(pairs: dict[str, pd.DataFrame], *, show: str) -> list[Any]:
        error, best = pairs["error"], next(pairs["chosen"][["flow", "drying"]].itertuples(index=False, name=None), None)
        framed = f"; framed: the best pair, {pairs['seconds'].loc[best]:.2g} s per case" if best else ""
        figure = plots.plot_value_matrix(
            pairs[show],
            strong=error <= overview.CHAIN_LIMIT,
            x_label="Drying network",
            y_label="Airflow network",
            title=f"Pairs of an airflow and a drying network: {overview.HEADINGS[show].lower()}",
            best=best,
            note=f"Grey: above the limit of {overview.CHAIN_LIMIT:g} points{framed}",
        )
        absent = "; ".join(f"{row['flow']} with {row['drying']} ({row['reason']})" for row in pairs["absent"].to_dict("records"))
        why = "Not compared, by the scores at equal seeds and the best setting of both networks"
        left = f"{why}: {absent}. `{overview.PAIR_COMMAND}` with that setting writes a missing score."
        return [figure, _line(left) if absent else None]

    return _section(lambda: overview.flow_drying_pairs(runs), draw, lambda _pairs: {"show": ui.controls.choice_group(_SHOWN, description="Show")})


def part_effects(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return what each changed part does to the error of the chosen reference network, and what the common start trials of the search say."""
    track = overview.TRACKS[task]

    def draw(_networks: pd.DataFrame, *, reference: str) -> list[Any]:
        effects = overview.part_effects(runs, task, reference)
        names = {"differs": "label", "ratios": "values", "ratio": "centre", "part": "group"}
        figure = _figure(
            plots.plot_value_groups,
            effects.rename(columns=names).assign(strong=effects["clear"].isin(["better", "worse"])),
            x_label="Error ratio to the reference",
            title=f"{track}: effect of one part",
            reference=("No effect", 1.0),
            note="Below 1 the change is better; bar: two standard errors; grey: not clear",
        )
        named = {"part": "Part", "differs": "Change", "pairs": "Paired seeds", "ratio": "Error ratio"}
        named |= {"standard_error": "Standard error", "clear": "Effect", "unpaired": "Seeds without a partner"}
        named |= {"reference_invalid": "Invalid cases per run, reference", "invalid": "Invalid cases per run, changed"}
        named |= {"mean_error_range": overview.HEADINGS["mean_error_range"]}
        table = _table(effects[list(named)].rename(columns=named), f"{track}: runs paired by seed, on the second half of the validation")
        return [figure, table, _line(effects.attrs["undecided"]) if effects.attrs["undecided"] else None]

    def draw_physics(effects: pd.DataFrame) -> list[Any]:
        named = {"label": "Network", "pairs": "Pairs", "ratio": "Error with over without", "low": "Low", "high": "High", "clear": "Effect"}
        named |= {"unpaired": "Start trials without a partner"}
        return [_table(effects[list(named)].rename(columns=named), f"{track}: physics loss at equal settings, from the common start trials")]

    def draw_settings(effects: tuple[pd.DataFrame, pd.DataFrame]) -> list[Any]:
        (singles, pairs), named = effects, {"ratio": "Error ratio", "low": "Low", "high": "High"}
        alone = singles.rename(columns={"setting": "Setting", **named, "clear": "Effect"})
        joint = pairs.head(_STRONGEST_PAIRS).rename(columns={"first": "Setting", "second": "With", **named, "noticeable": "Noticeable"})
        tested = (
            f"From {pairs.attrs['trials']} start trials of the architectures with both studies: {pairs.attrs['architectures']}; "
            f"{singles.attrs['without']} without an error are left out. {pairs.attrs['tested']} pairs of settings were tested, and the strongest "
            "stand below. With so few trials only strong joint effects can show."
        )
        titles = (f"{track}: each setting alone, high against low in its range", f"{track}: two settings together, beyond their single effects")
        return [_line(tested), _table(alone, titles[0]), _table(joint, titles[1])]

    parts = _section(lambda: overview.compared_networks(runs, task), draw, lambda networks: {"reference": _reference(networks)})
    physics = _section(lambda: start_trials.physics_effect(runs, task), draw_physics)
    return widgets.VBox((parts, physics, _section(lambda: start_trials.setting_effects(runs, task), draw_settings)))


def training_cases(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return the error over the number of training cases."""

    def controls(data: tuple[pd.DataFrame, pd.DataFrame]) -> dict[str, widgets.Widget]:
        names = dict.fromkeys(data[1]["material"])
        labels = [(name if name == overview.ALL_MATERIALS else display_labels.material_display_label(name), name) for name in names]
        return {"material": ui.controls.dropdown(labels, description="Material")}

    def draw(data: tuple[pd.DataFrame, pd.DataFrame], *, material: str) -> list[Any]:
        table, means = data
        figure = _figure(
            plots.plot_means,
            means[means["material"] == material].assign(low=np.nan, high=np.nan, strong=True),
            x_label="Training cases per material",
            y_label=_ERROR,
            title=f"{overview.TRACKS[task]}: error over the number of training cases",
            reference=_limit(overview.LIMITS[task]),
            note="Second half of the validation; line: mean over the seeds; small: single seeds",
        )
        left = _line(table.attrs["undecided"]) if table.attrs["undecided"] else None
        return [figure, _table(table, f"{overview.TRACKS[task]}: number of training cases, on the second half of the validation"), left]

    return _section(lambda: overview.training_cases(runs, task), draw, controls)


def errors_over_hours(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return the error over the hours of the best networks or of one."""
    values = {"q95": _ERROR, "median": "Median error [points]"}

    def controls(networks: pd.DataFrame) -> dict[str, widgets.Widget]:
        options = [("Best three", 3), ("Best six", 6), *((label, label) for label in networks["label"])]
        value = ui.controls.choice_group([("95 % value", "q95"), ("Median", "median")], description="Value")
        return {"chosen": ui.controls.dropdown(options, description="Networks"), "value": value}

    def draw(networks: pd.DataFrame, *, chosen: str | int, value: str) -> list[Any]:
        shown = networks[networks["label"] == chosen] if isinstance(chosen, str) else networks.head(chosen)
        first = shown.iloc[0]
        best = first["label"] if isinstance(chosen, int) and first["complete"] and np.isfinite(float(first["error"])) else None
        figure = _figure(
            plots.plot_error_over_hours,
            {name: frame.assign(value=frame[value], strong=name == best) for name, frame in overview.errors_over_hours(runs, shown).items()},
            dict(zip(shown["label"], shown["family"], strict=True)),
            y_label=values[value],
            title=f"{overview.TRACKS[task]}: error over the hours",
            limit=_limit(overview.LIMITS[task]) if value == "q95" else None,
            note=f"{'Thick: the best network; over' if best else 'Over'} the cases that still dry and all seeds",
        )
        return [figure]

    return _section(lambda: overview.compared_networks(runs, task), draw, controls)


def trained_on_predicted_on(runs: overview.Overview, task: str) -> widgets.VBox:
    """Return how the winner and the start trials of an architecture do on grids they were and were not trained on."""

    def controls(families: dict[str, dict[str, pd.DataFrame]]) -> dict[str, widgets.Widget]:
        options = [(visual_semantics.architecture_label(family), family) for family in families]
        return {"family": ui.controls.dropdown(options, description="Network"), "show": ui.controls.choice_group(_SHOWN, description="Show")}

    def draw(families: dict[str, dict[str, pd.DataFrame]], *, family: str, show: str) -> list[Any]:
        figure = plots.plot_value_matrix(
            families[family][show],
            strong=families[family]["error"] <= overview.LIMITS[task],
            x_label="Predicted grid stride",
            y_label="Network",
            title=f"{overview.TRACKS[task]}, {visual_semantics.architecture_label(family)}: trained and predicted grids",
            note=f"{overview.HEADINGS[show]}; grey: above the limit of {overview.LIMITS[task]:g} points",
        )
        return [figure]

    return _section(lambda: overview.trained_on_predicted_on(runs, task), draw, controls)


def test_results(runs: overview.Overview) -> widgets.VBox:
    """Return the chain against COMSOL and the project's own solver, when its best pair pays, and the scores on the held-out roles."""

    def controls(rows: pd.DataFrame) -> dict[str, widgets.Widget]:
        settings = ui.controls.choice_group([("Best of each method", False), ("All", True)], description="Settings")
        roles = sorted(set(rows["role"]))
        return {"every": settings, **({"role": ui.controls.dropdown(roles, description="Role")} if len(roles) > 1 else {})}

    def draw(rows: pd.DataFrame, *, every: bool, role: str | None = None) -> list[Any]:
        shown = rows if role is None else rows[rows["role"] == role]
        best = shown.index.isin(shown[shown["eligible"]].sort_values("seconds", kind="stable").drop_duplicates("name").index)
        names = shown["name"].map(lambda name: textwrap.fill(str(name), _BESIDE_POINT, break_on_hyphens=False)).where(best, None)
        points = shown.rename(columns={"seconds": "x", "error": "y", "kind": "group"})
        figure = _figure(
            plots.plot_relations,
            {_SECONDS: points.assign(strong=every | best, name=names)},
            y_label=_ERROR,
            title=f"Whole chain, {shown['role'].iloc[0]}: error against time",
            limit=_limit(overview.CHAIN_LIMIT),
            note="Ringed: each method at its fastest setting, on validation within the limit",
        )
        headings = {"name": "Method", "setting": "Setting"}
        table = overview.shown_table(shown, (*headings, "error", "holds", "share", "invalid", "seconds")).rename(columns=headings)
        both = _table(overview.one_case_and_many(shown), "One case and many cases: every method at its fastest setting, blank where not timed")
        return [figure, both, _table(table, "Whole chain: every timed setting, best first")]

    def draw_held_out(tables: tuple[pd.DataFrame, pd.DataFrame]) -> list[Any]:
        verdicts, every = tables
        over_seeds = (
            _table(verdicts, "Held-out roles: mean over all seeds; holds when 95 % of the cases lie within 0.5 points") if len(verdicts) else None
        )
        return [over_seeds, _table(every, "Held-out roles: single seeds")]

    held_out = _section(lambda: overview.held_out_scores(runs), draw_held_out)
    title = "Pay-off of the best pair, an hour on one GPU counted as one on a whole node"
    pays = _section(lambda: overview.pay_off(runs), lambda table: [_table(table, title)])
    return widgets.VBox((_section(lambda: overview.chain_methods(runs), draw, controls), pays, held_out))


def heating_savings(runs: overview.Overview) -> widgets.VBox:
    """Return what the chosen heating plans save by the days allowed: judged by COMSOL, and for all loads at each number of days by the own solver."""

    def section(read: Callable[..., tuple[pd.DataFrame, dict[str, pd.DataFrame]]], title: str, heading: str) -> widgets.VBox:
        def controls(data: tuple[pd.DataFrame, dict[str, pd.DataFrame]]) -> dict[str, widgets.Widget]:
            return {"plans": ui.controls.dropdown(list(data[1]), description="Plans"), "single": ui.controls.checkbox("Single loads", value=False)}

        def draw(data: tuple[pd.DataFrame, dict[str, pd.DataFrame]], *, plans: str, single: bool) -> list[Any]:
            rows = data[1][plans]
            figure = _figure(
                plots.plot_means,
                rows.assign(values=rows["values"].map(lambda loads: loads if single else ())),
                x_label="Days allowed",
                y_label="Saving against the fixed plan [%]",
                title=title,
                reference=("No saving", 0.0),
                note=f"{plans}; bar: two standard errors",
            )
            return [figure, _table(data[0], heading)]

        return _section(lambda: read(runs), draw, controls)

    by_solver = "All loads at each number of days, judged by the own solver"
    by_comsol = section(overview.heating_savings, "Heating plans: saving by the days allowed", "Heating plans judged by COMSOL")
    return widgets.VBox((by_comsol, section(overview.heating_by_days, by_solver, by_solver)))
