"""Protect how the Evaluation views name runs, roles, cases and table columns.

Responsibilities:
  - Check that a run label prefers a compact run-name token over a long Dataset alias, and that the run-level views of a
    single steady model name the run by its label, never by the role of a context
  - Check that compared runs are labelled by the fewest leading facets they differ in that tell them apart, the stage before
    the seed in either run order, a run lacking another's token by that token («without rev-1»), the facets they share forming
    the subtitle and the left-out ones the run key, which a custom-named run gets no line in, that a custom name stays exact
    while an automatic label meeting it takes a separating facet, and that a table writes subtitle and run key under its title
  - Check that a transient frame name and a series of several runs name each run and role once, by display names, and that a
    dataset reads as its material and role in one unit («Chickpea, ID»)
  - Check that table keys read as headings with display units and basis, that a shown table names role, material, family,
    work-unit and status tokens, leaves a missing cell blank and keeps an identity exact
  - Check that the configuration shows the training Dataset short with its exact identity among the details
  - Check that a generation case id reads as its case number
  - Check that the summary and work tables write a physics-informed run as PI-U-NO, name the units of the physical group
    errors, show work counts as whole numbers, seconds as measured whatever their stored type, and leave out a role the row
    label already names
  - Check that the configuration table of either task shows every setting once in its place under its group, one
    spectral-modes row, tokens as names, absent values as a dash or no row, and each setting in one notation across its runs

Design principles:
  - Inputs are small synthetic runs, frames and rows; the views' builders run unchanged

This module does NOT:
  - Check plot geometry, colours or the numbers of any metric
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ipywidgets as widgets
import pandas as pd
import pytest
from support import configs
from support.steady_evaluation import edited, steady_frame

from src import analysis
from src.analysis.evaluation import evaluation_panel as panel
from src.analysis.evaluation import evaluation_tables
from src.analysis.evaluation import evaluation_workspace as workspace
from src.analysis.presentation import analysis_display_labels as display_labels

_DEMO = "lentil-train32-val8-test8+chickpea-train32-val8-test8+kidney-bean-ood16__ref-range__sobol-seed-9200"
_SMOKE = "lentil-train2-val1-test1+chickpea-train2-val1-test1+kidney-bean-train2-val1-test1__ref-range__sobol-seed-9250"


def _discovered_a0(run_name: str, dataset_id: str) -> Any:
    """Return the fields of a discovered FNO A0 run of seed 9 that its short label reads (a stand-in for the discovery record)."""
    run_dir = Path("/runs") / dataset_id / "a0"
    return SimpleNamespace(
        model_family="fno",
        model_label="fno_m64x80",
        stage="A0",
        seed=9,
        pair_label=None,
        config_label="architecture_comparison/fno_m64x80",
        dataset_id=dataset_id,
        run_name=run_name,
        run_dir=run_dir,
        evaluation_step=None,
        key=str(run_dir),  # the catalog key of a run without an evaluated step
    )


def test_two_a0_runs_on_different_datasets_are_told_apart_by_their_compact_run_name_token() -> None:
    """The run names differ in one token where the Dataset aliases differ at length: the label takes that token, not the alias."""
    runs = (
        _discovered_a0("fno_m64x80__seed-9__ep-100__k-16__a0", _DEMO),
        _discovered_a0("fno_m64x80__seed-9__ep-2__k-16__a0", _SMOKE),
    )

    assert workspace._run_labels(runs) == ("FNO · A0 · seed 9 · ep-100", "FNO · A0 · seed 9 · ep-2")


def _compared(*names: tuple[str, str | None]) -> list[Any]:
    """Return compared runs of seed 9 by (run name, stage), each family from its name's head and in a directory of its own."""
    runs = [_discovered_a0(name, _DEMO) for name, _stage in names]
    for index, (run, (name, stage)) in enumerate(zip(runs, names, strict=True)):
        run.model_family, run.stage, run.run_dir, run.key = name.split("_", 1)[0], stage, Path(f"/runs/{index}"), f"/runs/{index}"
    return runs


@pytest.mark.parametrize(
    ("names", "labels", "subtitle"),
    [
        (
            (("fno_m16_h32__seed-9__ep-100__a0", "A0"), ("fno_m16_h64__seed-9__ep-100__a0", "A0"), ("uno_m16_h32__seed-9__ep-100__a0", "A0")),
            ("FNO h32", "FNO h64", "U-NO"),
            "A0 · seed 9 · ep-100",
        ),
        (
            (
                ("fno_m16__seed-9__ep-100__a0", "A0"),
                ("fno_m16__seed-9__ep-100__b-a1__rollout-32__lrs-1__b", "B"),
                ("fno_m16__seed-9__ep-100__b-a1__rollout-32__lrs-1__a1", "A1"),
            ),
            ("A0", "B", "A1"),
            "FNO · seed 9 · ep-100\nB: rollout-32 lrs-1\nA1: rollout-32 lrs-1",
        ),
        (
            (("fno_m16__lr-3p9em4__seed-9__ep-100__k-16__a0", "A0"), ("fno_m16__lr-5p3em4__seed-9__ep-100__k-32__a0", "A0")),
            ("lr-3p9em4", "lr-5p3em4"),
            "FNO · A0 · seed 9 · ep-100\nlr-3p9em4: k-16\nlr-5p3em4: k-32",
        ),
        ((("fno_m16__seed-9__rev-1__a0", "A0"), ("fno_m16__seed-9__a0", "A0")), ("rev-1", "without rev-1"), "FNO · A0 · seed 9"),
    ],
    ids=["architecture-detail", "stages", "learning-rate", "lacked-token"],
)
def test_compared_labels_name_the_fewest_leading_differing_facets_and_the_subtitle_the_shared_ones_and_the_run_key(
    names: tuple[tuple[str, str | None], ...], labels: tuple[str, ...], subtitle: str
) -> None:
    """
    The width of two FNO, the stage of A0, B and A1, the learning rate of two A0: in the labels; what all share: once, in the subtitle.

    A differing facet the labels leave out (the B/A1 protocol, k) stands once in the run key under the shared line, one line per
    run that has it. A run that differs only by lacking another's token is labelled by that token («without rev-1»).
    """
    runs = _compared(*names)
    assert workspace._run_labels(runs, compared=True) == labels
    assert workspace._comparison_facets(runs)[1] == subtitle


def test_a_custom_run_name_replaces_its_label_and_gives_its_run_no_run_key_line() -> None:
    """The first of two A0 differing in learning rate and k is named «Baseline»: the other keeps its short label and its key line."""
    runs = _compared(("fno_m16__lr-3p9em4__seed-9__ep-100__k-16__a0", "A0"), ("fno_m16__lr-5p3em4__seed-9__ep-100__k-32__a0", "A0"))
    names = {runs[0].run_dir: "Baseline"}
    assert workspace._run_labels(runs, compared=True, names=names) == ("Baseline", "lr-5p3em4")
    assert workspace._comparison_facets(runs, names)[1] == "FNO · A0 · seed 9 · ep-100\nlr-5p3em4: k-32"


@pytest.mark.parametrize("dataset", [_DEMO, _DEMO.rsplit("__", 1)[0]], ids=["alike-in-every-facet", "facet-tokens-all-shared"])
def test_a_custom_name_stays_exact_and_an_automatic_label_meeting_it_takes_a_separating_facet(dataset: str) -> None:
    """
    Two FNO A0 alike in every label facet are both «FNO»; the first is named «FNO», so only the second takes a facet.

    The second trains on the first's Dataset or on one whose tokens the first's all hold, which alone would leave it bare.
    """
    runs = _compared(("fno_m16__seed-9__ep-100__a0", "A0"), ("fno_m16__seed-9__ep-100__a0", "A0"))
    runs[1].dataset_id = dataset
    labels = workspace._run_labels(runs, compared=True, names={runs[0].run_dir: "FNO"})
    assert labels[0] == "FNO"
    assert labels[1].startswith("FNO · ")


def test_the_stage_leads_the_seed_in_compared_labels_whatever_the_order_of_the_runs() -> None:
    """An FNO without a stage and an FNO A0 differ in stage and seed: either order labels them «seed 9» and «A0 · seed 10»."""
    runs = _compared(("fno_m16__seed-9__ep-100", None), ("fno_m16__seed-10__ep-100__a0", "A0"))
    runs[1].seed = 10
    assert workspace._run_labels(runs, compared=True) == ("seed 9", "A0 · seed 10")
    assert workspace._run_labels(runs[::-1], compared=True) == ("A0 · seed 10", "seed 9")


def test_a_table_writes_the_subtitle_and_run_key_under_its_title_as_a_figure_does() -> None:
    """Inside a comparison's subtitle a table and grouped tables write each line once under their title; outside it, none."""
    table = pd.DataFrame({"error": [1.0, 2.0]}, index=["lr-3p9em4", "lr-5p3em4"])
    tables = analysis.ui.tables
    with analysis.ui.figure_layout.figure_subtitle("A0 · seed 9\nlr-3p9em4: k-16"):
        single = str(tables.styled_dataframe(table, title="Summary").children[0].value)  # type: ignore[attr-defined]
        grouped = tables.grouped_styled_dataframes([("A", table), ("B", table)], title="Outliers")
    assert "</h2><p" in single
    assert "A0 · seed 9<br>lr-3p9em4: k-16</p>" in single
    grouped_html = [str(widget.value) for widget in _html_widgets(grouped)]
    assert sum("lr-3p9em4: k-16" in html for html in grouped_html) == 1
    assert "seed 9" not in str(tables.styled_dataframe(table, title="Summary").children[0].value)  # type: ignore[attr-defined]


def _html_widgets(widget: widgets.Widget) -> list[widgets.HTML]:
    """Return every HTML widget below ``widget``, depth first."""
    found = [widget] if isinstance(widget, widgets.HTML) else []
    for child in getattr(widget, "children", ()):
        found += _html_widgets(child)
    return found


def _role_frame(directory: Path, case_ids: tuple[int, int], *, split_role: str) -> evaluation_tables.SteadyTable:
    """Return one two-case steady frame of one run's split role with the given case identities."""
    directory.mkdir()
    frame, _grid = steady_frame(directory)
    frame.rows["case_index"] = list(case_ids)
    return edited(frame, lambda provenance: provenance.update(split_role=split_role), dataset_role=split_role)


def _configured(frame: evaluation_tables.SteadyTable, config: dict[str, Any]) -> evaluation_tables.SteadyTable:
    """Return ``frame`` carrying ``config`` as the completed run's configuration."""
    return edited(frame, completed_run_config=analysis.presentation.tables.snapshot_document(config))


def test_the_run_level_views_of_a_single_steady_model_name_the_run_by_its_label(tmp_path: Path) -> None:
    """One run with an ID and a material-OOD context: the break-even names the run by its label, never by a context's role."""
    label = "FNO · seed 9"
    contexts = [
        panel.EvaluationContext(key="id", label="ID", datasets={label: _role_frame(tmp_path / "id", (1, 2), split_role="eval")}),
        panel.EvaluationContext(
            key="material_ood", label="Material OOD", datasets={label: _role_frame(tmp_path / "ood", (3, 4), split_role="material_ood")}
        ),
    ]
    live = analysis.evaluation.session.EvaluationSession({context.key: context.datasets[label] for context in contexts})
    registry = panel._build_sections(panel._SteadyScope(contexts, session=live, comparison=False, refused_roles={}), comparison=False)

    shown = {title: factory for title, factory, _stem in registry["runtime"][0]}["Break-even"]()
    with analysis.ui.figure_layout.figure_subtitle("seed 9\nFNO: k-16"):  # as inside a comparison panel
        keyed = {title: factory for title, factory, _stem in registry["runtime"][0]}["Break-even"]()

    assert isinstance(shown, widgets.HTML)  # the fixture records no training work, so the message names the run and what it lacks
    assert f"{label} (no " in shown.value
    assert "ID (no " not in shown.value
    assert isinstance(keyed, widgets.HTML)
    assert "seed 9<br>FNO: k-16" in keyed.value  # the subtitle and run key follow the message, as under every table


def test_transient_frames_and_their_series_name_each_run_and_role_once_by_display_name() -> None:
    """A frame name is the run label and the role's display name; a series of several runs names its run, then material and role once."""
    runs = {}
    rows = []
    for run in ("FNO · B · seed 9", "FNO · A1 · seed 9"):
        for role, material in (("id", "lentil"), ("material_ood", "kidney_bean")):
            frame = analysis.evaluation.workflow._frame_name(run, role)
            runs[frame] = run
            rows.append({"frame": frame, "material_family": material, "dataset_role": role, "model_kind": "fno", "checkpoint_sha256": run})

    labels = list(analysis.evaluation.plots.transient._summary_series(pd.DataFrame(rows), runs))

    assert labels == [
        "FNO · B · seed 9 · Lentil, ID",
        "FNO · B · seed 9 · Kidney bean, Material OOD",
        "FNO · A1 · seed 9 · Lentil, ID",
        "FNO · A1 · seed 9 · Kidney bean, Material OOD",
    ]


def test_a_dataset_reads_its_material_and_role_as_one_unit() -> None:
    """«Kidney bean, Material OOD»: the material's display name, a comma and the role's display name, which every view shares."""
    assert display_labels.material_role_display_label("kidney_bean", "material_ood") == "Kidney bean, Material OOD"
    assert analysis.presentation.dataset_selection.dataset_label("chickpea", "id") == "Chickpea, ID"


@pytest.mark.parametrize(
    ("key", "heading"),
    [
        ("normalized_rmse_w_surf", "Normalized RMSE w_surf (water density) [-]"),  # dimensionless, on the stored water-density basis
        ("physical_rmse_w_gr [kg/m^3]", "Physical RMSE w_gr (water density) [kg/m³]"),
        ("physical_relative_l2_T", "Physical relative L2 T [-]"),
        ("physical_relative_l2_unavailable_cases", "Physical relative L2 unavailable cases"),  # a count has no unit
        ("solver_speedup Σ comsol_solver_s", "Solver speedup Σ COMSOL solver [s]"),
        ("optimisation_seconds", "Optimization time [s]"),  # the spelling of the configuration headings
        ("normalized_drying_group_macro_rmse", "Drying group macro RMSE [-]"),
    ],
)
def test_table_keys_read_as_headings_with_display_units(key: str, heading: str) -> None:
    """Words in sentence case with acronyms, a field key as one symbol with its basis, a unit in display form, a declared heading as declared."""
    assert display_labels.table_heading(key) == heading


def test_a_summary_row_with_an_availability_reason_keeps_its_metric_and_leaves_missing_cells_blank() -> None:
    """The row names why it lacks values once; a metric it has stays shown, a missing one is blank, never ``None`` or ``nan``."""
    row = {
        "frame": "FNO · ID",
        "material_family": "lentil",
        "mode": "autonomous_full",
        "requested_horizon": "full",
        "scope": "cumulative",
        "contributing_record_count": 3,
        "contributing_case_count": 3,
        "unavailable_case_count": 0,
        "finite_value_count": 5,
        "required_value_count": 8,
        "normalized_drying_group_macro_rmse": None,
        **{f"normalized_rmse_{field}": math.nan for field in analysis.evaluation.transient_artifact.STATE_ORDER},
        "physical_relative_l2": math.nan,
        "physical_relative_h1": None,
    }
    row["normalized_rmse_T"] = 0.25
    session = SimpleNamespace(dataset_dataframe=lambda: pd.DataFrame([row]))

    shown = analysis.evaluation.plots.run_summary.display_table(panel._transient_summary_table(session)).iloc[0]  # type: ignore[arg-type]

    assert shown["Availability"] == "unavailable (5 finite of 8 required values)"
    assert shown["Normalized RMSE T [-]"] == 0.25
    assert shown["Normalized RMSE w_surf (water density) [-]"] == ""
    assert shown["Drying group macro RMSE [-]"] == ""
    assert shown["Physical relative H1 [-]"] == ""


def test_a_shown_work_table_names_its_tokens_and_keeps_the_run_name_exact() -> None:
    """Budget unit, unit kind, status and time coverage tokens read as words; the run name, an identity, stays exactly as stored."""
    work = pd.DataFrame(
        {
            "budget_unit": ["supervised_transitions"],
            "unit_kind": ["transition"],
            "status": ["no_eligible_checkpoint"],
            "time_coverage": ["unknown_attempts"],
            "run_name": ["fno__seed-9"],
        }
    )

    shown = analysis.evaluation.plots.run_summary.display_table(work)

    assert shown.to_dict("records") == [
        {
            "Budget unit": "Supervised transitions",
            "Unit kind": "Transition",
            "Status": "No eligible checkpoint",
            "Time coverage": "Unknown attempts",
            "Run name": "fno__seed-9",
        }
    ]


def test_the_configuration_shows_the_training_dataset_short_and_its_exact_identity_in_the_details(tmp_path: Path) -> None:
    """The configured training Dataset reads short in the data group; its exact identity stands whole among the evidence details."""
    frame, _grid = steady_frame(tmp_path)
    frame = _configured(frame, {"model": {"kind": "fno", "params": {}}, "data": {"train_dataset": _DEMO}, "loss": {"physics": {"enabled": False}}})

    row = analysis.evaluation.plots.run_summary.build_architecture_table({"FNO": frame}).loc["FNO"].to_dict()

    assert row["Data · Configured training Dataset"] == display_labels.compact_identity_label(_DEMO)
    assert len(row["Data · Configured training Dataset"]) < len(_DEMO)
    assert row["Runtime/evidence · Configured training Dataset ID"] == _DEMO


def test_the_optimizer_betas_read_as_an_ordered_pair_not_a_product(tmp_path: Path) -> None:
    """AdamW's two decay rates read «(0.9, 0.999)»; «x» stays reserved for spatial sizes such as the spectral modes."""
    frame, _grid = steady_frame(tmp_path)
    frame = _configured(
        frame,
        {"model": {"kind": "fno", "params": {}}, "optimizer": {"kind": "adamw", "betas": [0.9, 0.999]}, "loss": {"physics": {"enabled": False}}},
    )

    row = analysis.evaluation.plots.run_summary.build_architecture_table({"FNO": frame}).loc["FNO"].to_dict()

    assert row["Optimization · Betas"] == "(0.9, 0.999)"


def test_a_shown_table_names_role_material_and_family_tokens_and_keeps_its_numbers() -> None:
    """The builders keep raw tokens; the shown table writes their display names and a flag as Yes or No, the count unchanged."""
    table = pd.DataFrame(
        {"dataset_role": ["material_ood"], "material_family": ["kidney_bean"], "model_kind": ["uno"], "physics_enabled": [True], "sample_count": [16]}
    )

    shown = analysis.evaluation.plots.run_summary.display_table(table)

    assert shown.to_dict("records") == [
        {"Role": "Material OOD", "Material": "Kidney bean", "Model family": "U-NO", "Physics loss": "Yes", "Cases": 16}
    ]


def test_a_physics_informed_run_reads_pi_family_in_the_steady_summary_and_work_tables(tmp_path: Path) -> None:
    """The family of a physics-informed U-NO run reads «PI-U-NO» as in the configuration view; a data-loss run keeps «U-NO»."""
    plots = analysis.evaluation.plots.run_summary
    families = {}
    for physics_enabled in (True, False):
        frame = _role_frame(tmp_path / str(physics_enabled), (1, 2), split_role="eval")
        summary = analysis.presentation.tables.snapshot_document({**(frame.metadata.completed_run_summary or {}), "model_kind": "uno"})
        frame = edited(
            frame,
            lambda provenance, physics_enabled=physics_enabled: provenance["model"].update(kind="uno", physics_enabled=physics_enabled),
            completed_run_summary=summary,
        )
        families[physics_enabled] = (
            plots.display_table(plots.build_run_summary_table({"Run": frame}))["Model family"].tolist(),
            plots.display_table(plots.build_frame_work_table({"Run": frame}, lambda _label, _frame: 0.1))["Model family"].tolist(),
        )

    assert families == {True: (["PI-U-NO"], ["PI-U-NO"]), False: (["U-NO"], ["U-NO"])}


def test_the_physical_group_errors_of_the_summary_name_their_units(tmp_path: Path) -> None:
    """Pressure reads in Pa and velocity in m/s, as the physical field errors do; the normalized group errors stay dimensionless."""
    plots = analysis.evaluation.plots.run_summary
    frame, _grid = steady_frame(tmp_path)

    headings = set(plots.display_table(plots.build_run_summary_table({"Run": frame})).columns)

    assert {"Physical group RMSE pressure [Pa]", "Physical group RMSE velocity [m/s]"} <= headings
    assert {"Normalized group RMSE pressure [-]", "Normalized group RMSE velocity [-]"} <= headings


def test_the_work_table_shows_counts_as_whole_numbers_and_every_other_quantity_in_one_notation() -> None:
    """A count of 249 700 transitions reads «249,700», never «2.497e+05», a large count exactly; seconds and fractions take three digits."""
    work = pd.DataFrame(
        {
            "optimizer_steps": [249700.0],
            "supervised_transitions": [249700],
            "full_set_transitions": [2**53 + 1],
            "overrun": [0.25],
            "total_seconds": [1234.5678],
            "attempted_seconds": [4321.0],
        },
        index=pd.Index(["Run"]),
    )

    html = analysis.evaluation.plots.run_summary.show_work_table(work).children[1].value  # type: ignore[attr-defined]

    assert html.count("249,700") == 2
    assert "9,007,199,254,740,993" in html
    assert "e+05" not in html
    assert "1230" in html
    assert "0.250" in html
    assert "4320" in html  # seconds are no count: three digits like every other measured quantity


def test_a_quantity_of_the_work_table_reads_in_one_notation_across_its_runs() -> None:
    """Seconds of 9605 and 10 110 stand as three digits in one row, never «9605» beside «1.011e+04»."""
    work = pd.DataFrame({"total_seconds": [9605.4, 10110.2], "supervised_transitions": [100, 250000]}, index=pd.Index(["Run A", "Run B"]))

    html = analysis.evaluation.plots.run_summary.show_work_table(work).children[1].value  # type: ignore[attr-defined]

    assert "9610" in html
    assert "10100" in html
    assert "e+" not in html


def test_integer_typed_seconds_of_the_work_table_read_like_float_seconds() -> None:
    """Seconds are a measurement: stored whole (4321, 4322) they take three digits as float seconds do, never the count format «4,321»."""
    for seconds in ([4321, 4322], [4321.0, 4322.0]):
        work = pd.DataFrame({"total_seconds": seconds, "optimizer_steps": [100, 200]}, index=pd.Index(["Run A", "Run B"]))

        html = analysis.evaluation.plots.run_summary.show_work_table(work).children[1].value  # type: ignore[attr-defined]

        assert html.count(">4320<") == len(seconds), seconds
        assert "4,32" not in html, seconds


def test_the_runtime_table_writes_its_speedups_with_three_digits_and_the_multiplication_sign(tmp_path: Path) -> None:
    """A speed-up cell of the steady runtime table is the ratio of sums of the timing report, three digits and the sign."""
    frame, _grid = steady_frame(tmp_path)
    ratio = analysis.evaluation.plots.run_summary.build_runtime_table({"ID": frame}).filter(like=" [-]").to_numpy(dtype=float)[0, 0]

    html = analysis.evaluation.plots.run_summary.plot_runtime_table(datasets={"ID": frame}).children[1].value  # type: ignore[attr-defined]

    assert f"{analysis.ui.plot_layout.significant(float(ratio))}\N{MULTIPLICATION SIGN}" in html


def test_the_runtime_table_leaves_out_the_role_only_when_every_row_label_already_names_it(tmp_path: Path) -> None:
    """Rows labelled «ID» need no Role column; a run label that does not name the role keeps it, and a mixed table blanks the repeat."""
    plots = analysis.evaluation.plots.run_summary
    frame, _grid = steady_frame(tmp_path)

    named = plots.plot_runtime_table(datasets={"ID": frame}).children[1].value  # type: ignore[attr-defined]
    unnamed = plots.plot_runtime_table(datasets={"FNO · seed 9": frame}).children[1].value  # type: ignore[attr-defined]
    mixed = plots.plot_runtime_table(datasets={"ID": frame, "FNO · seed 9": frame}).children[1].value  # type: ignore[attr-defined]

    assert ">Role<" not in named
    assert ">Role<" in unnamed
    assert ">Role<" in mixed
    assert mixed.count(">ID<") == 2  # the «ID» row label and the role of the run-labelled row, not a third repeat


def test_the_summary_table_leaves_out_the_role_when_every_dataset_label_already_ends_in_it(tmp_path: Path) -> None:
    """Rows labelled «Lentil, ID» need no Role column; a run label that does not name the role keeps it."""
    plots = analysis.evaluation.plots.run_summary
    frame, _grid = steady_frame(tmp_path)

    named = plots.plot_run_summary_table(datasets={"Lentil, ID": frame}).children[1].value  # type: ignore[attr-defined]
    unnamed = plots.plot_run_summary_table(datasets={"FNO · seed 9": frame}).children[1].value  # type: ignore[attr-defined]

    assert ">Role<" not in named
    assert ">Role<" in unnamed


_ARCHITECTURE = {"hidden_channels": 32, "n_layers": 4, "in_channels": 7, "out_channels": 3}
_PHYSICS = {
    "derivatives": {"kind": "physical"},
    "momentum_weight": {"target": 0.1, "warmup": {"kind": "linear", "budget_share": 0.2}},
    "continuity_weight": {"target": 0.0, "warmup": {"kind": "linear", "budget_share": 0.2}},
    "boundary_weight": {"target": 0.5, "warmup": {"kind": "linear", "budget_share": 0.0}},
    "interior_crop": 2,
}


def test_a_steady_configuration_shows_every_setting_once_in_its_place_under_its_group(tmp_path: Path) -> None:
    """
    Only run «B» trains with the physics loss: its physics settings stand under their group, before the evidence, each row in its place.

    The builder records a run's settings in first-seen order, so «B»'s physics settings follow «A»'s evidence and the parameter
    counts stand between the architecture and the data; the shown table puts every setting once under its group, in group order.
    """
    frames = {}
    for label, physics, digests in (("A", False, ("a", "b")), ("B", True, ("e", "f"))):
        (tmp_path / label).mkdir()
        frame, _grid = steady_frame(tmp_path / label)

        def own_run(provenance: dict[str, Any], label: str = label, physics: bool = physics, digests: tuple[str, str] = digests) -> None:
            provenance["model"].update(architecture=dict(_ARCHITECTURE), physics_enabled=physics)
            provenance["run"].update(name=f"steady-{label}", effective_config_digest=digests[0] * 64, best_checkpoint_sha256=digests[1] * 64)

        config = {
            "model": {"kind": "fno", "params": dict(_ARCHITECTURE)},
            "optimizer": {"kind": "adamw"},
            "loss": {"physics": dict(_PHYSICS) if physics else {}},
            "run": {"seed": 9},
        }
        frames[label] = _configured(edited(frame, own_run), config)
    plots = analysis.evaluation.plots.run_summary

    shown = plots.display_configuration_table(plots.build_architecture_table(frames))

    assert list(shown.columns) == ["A", "B"]
    assert [(row, *values) for row, values in zip(shown.index, shown.to_numpy().tolist(), strict=True)] == [
        ("Architecture · Model family", "FNO", "PI-FNO"),
        ("Architecture · Hidden channels", "32", "32"),
        ("Architecture · Layers", "4", "4"),
        ("Data · Input channels", "7", "7"),
        ("Data · Output channels", "3", "3"),
        ("Optimization · Optimizer", "AdamW", "AdamW"),
        ("Physics-informed loss · Enabled", "No", "Yes"),
        ("Physics-informed loss · Momentum residual weight", "\N{EN DASH}", "0.100"),
        ("Physics-informed loss · Momentum residual schedule", "\N{EN DASH}", "linear: 0 → target over 20 % of the budget; target thereafter"),
        ("Physics-informed loss · Flux-balance continuity weight", "\N{EN DASH}", "disabled (target 0)"),
        ("Physics-informed loss · Flux-balance continuity schedule", "\N{EN DASH}", "disabled (target weight 0)"),
        ("Physics-informed loss · Pressure-boundary weight", "\N{EN DASH}", "0.500"),
        ("Physics-informed loss · Pressure-boundary schedule", "\N{EN DASH}", "linear: target active from epoch 0"),
        ("Physics-informed loss · Derivative operator", "\N{EN DASH}", "Physical"),
        ("Physics-informed loss · Interior crop", "\N{EN DASH}", "2"),  # an integer setting only «B» has stays whole
        ("Runtime/evidence · Total parameters", "8", "8"),
        ("Runtime/evidence · Trainable parameters", "8", "8"),
        ("Runtime/evidence · Seed", "9", "9"),
        ("Runtime/evidence · Config digest", "a" * 64, "e" * 64),
        ("Runtime/evidence · Checkpoint digest", "b" * 64, "f" * 64),
    ]


def test_a_transient_physics_configuration_shows_its_own_terms() -> None:
    """A transient PI run lists its six weights and schedules, never the steady momentum, continuity and pressure rows."""
    row: dict[str, Any] = {}
    physics = configs.transient_physics(targets={"heat": 0.0})
    analysis.evaluation.plots.run_summary._add_physics_configuration(
        row, {"task": "transient_drying", "loss": {"physics": physics}}, physics_enabled=True
    )
    names = ("Heat", "Vapour", "Surface water", "Internal water", "Total water", "Boundary")
    assert [key for key in row if key.endswith(" weight")] == [f"Physics-informed loss · {name} weight" for name in names]


def test_a_transient_configuration_keeps_its_leading_run_rows_and_every_setting_in_place() -> None:
    """The transient builder's columns (the run rows first, then the architecture and data settings) show once each, in this order."""
    plots = analysis.evaluation.plots.run_summary
    parameters = {"hidden_channels": 8, "n_layers": 4, "in_channels": 12, "out_channels": 4}
    raw = pd.DataFrame.from_records(
        [
            {
                "Run": run,
                "model_kind": "fno",
                "Architecture label": "FNO h8",
                "Stage": stage,
                "Seed": 9,
                **dict(plots.architecture_items(parameters)),
                **plots.channel_items(parameters),
            }
            for run, stage in (("FNO · A0", "A0"), ("FNO · B", "B"))
        ]
    ).set_index("Run")

    shown = plots.display_configuration_table(raw)

    assert list(shown.columns) == ["FNO · A0", "FNO · B"]
    assert [(row, *values) for row, values in zip(shown.index, shown.to_numpy().tolist(), strict=True)] == [
        ("Model family", "FNO", "FNO"),
        ("Architecture label", "FNO h8", "FNO h8"),
        ("Stage", "A0", "B"),
        ("Seed", "9", "9"),
        ("Architecture · Hidden channels", "8", "8"),
        ("Architecture · Layers", "4", "4"),
        ("Data · Input channels", "12", "12"),
        ("Data · Output channels", "4", "4"),
    ]


def test_every_run_shows_one_spectral_modes_row_whatever_the_architecture_stores() -> None:
    """A grid pair stored as one list or as x and y modes reads «Spectral modes» in one form; an unnamed key reads in sentence case."""
    plots = analysis.evaluation.plots.run_summary

    stored_as_list = dict(plots.architecture_items({"n_modes": [64, 80], "rno_skip": "soft-gating"}))
    stored_as_pair = dict(plots.architecture_items({"modes_x": 64, "modes_y": 80, "mode_ratio": 0.5}))

    assert stored_as_list["Architecture · Spectral modes"] == stored_as_pair["Architecture · Spectral modes"] == "64 x 80"
    assert not {key for key in stored_as_pair if "modes x" in key or "modes y" in key}
    assert "Architecture · RNO skip" in stored_as_list
    assert "Architecture · U-NO mode ratio" in stored_as_pair


def test_the_configuration_shows_tokens_as_names_and_absent_values_as_a_dash_or_no_row() -> None:
    """A row every run lacks is omitted; a value only some runs lack reads as a dash; a stored token reads as its name, a flag as Yes or No."""
    raw = pd.DataFrame(
        {
            "Architecture · Positional embedding": [None, None],
            "Architecture · Channel-MLP skip": [None, "linear"],
            "Optimization · Optimizer": ["adamw", "adamw"],
            "Optimization · Data loss": ["mse", "mse"],
            "Runtime/evidence · Requested device": ["cuda", "cpu"],
            "Physics-informed loss · Enabled": [True, False],
        },
        index=pd.Index(["A", "B"], name="label"),
    )

    shown = analysis.evaluation.plots.run_summary.display_configuration_table(raw)

    assert {key: list(row) for key, row in shown.iterrows()} == {
        "Architecture · Channel-MLP skip": ["\N{EN DASH}", "Linear"],
        "Optimization · Optimizer": ["AdamW", "AdamW"],
        "Optimization · Data loss": ["MSE", "MSE"],
        "Runtime/evidence · Requested device": ["CUDA", "CPU"],
        "Physics-informed loss · Enabled": ["Yes", "No"],
    }  # no row for the positional embedding, which no run has


def test_the_configuration_writes_each_setting_across_its_runs_so_adjacent_parameter_counts_stay_exact(tmp_path: Path) -> None:
    """Trainable counts of 249 700 and 249 701 read whole beside a learning rate of 0.0001, never both «2.50e+05»: a setting is one quantity."""
    frames = {}
    for label, count in (("A", 249700), ("B", 249701)):
        (tmp_path / label).mkdir()
        frame, _grid = steady_frame(tmp_path / label)

        def own_run(provenance: dict[str, Any], label: str = label, count: int = count) -> None:
            provenance["model"]["parameter_counts"] = {"total": count, "trainable": count}
            provenance["run"].update(name=f"steady-{label}", effective_config_digest=label.lower() * 64)

        config = {"model": {"kind": "fno", "params": {}}, "optimizer": {"kind": "adamw", "lr": 0.0001}, "loss": {"physics": {"enabled": False}}}
        frames[label] = _configured(edited(frame, own_run), config)

    html = analysis.evaluation.plots.run_summary.plot_architecture_table(datasets=frames).children[1].value  # type: ignore[attr-defined]

    assert (html.count(">249,700<"), html.count(">249,701<")) == (2, 2)  # the total and the trainable count of each run, exactly
    assert "e+05" not in html
    assert ">1.00e\N{MINUS SIGN}04<" in html


def test_a_frame_names_only_its_three_stored_roles_and_any_other_or_missing_role_reads_unspecified() -> None:
    """The stored split roles read as the shared role labels; an unknown value, a missing one and ``pd.NA`` are never given a label."""
    record = evaluation_tables.SteadyEvaluationMetadata(task_id="steady_flow", output_fields=(), output_units=(), provenance_complete=False)
    shown = {}
    for role in ("eval", "material_ood", "parameter_ood", "legacy_role", None, pd.NA):
        frame = analysis.presentation.tables.AnalysisTable(pd.DataFrame(), replace(record, dataset_role=role))
        shown[str(role)] = analysis.evaluation.dataframe.dataset_role(frame)
    assert shown == {
        "eval": "ID",
        "material_ood": "Material OOD",
        "parameter_ood": "Parameter OOD",
        "legacy_role": "unspecified",
        "None": "unspecified",
        "<NA>": "unspecified",
    }


def test_a_generation_case_id_reads_as_its_case_number_and_any_other_id_stays_whole() -> None:
    """``case_0048`` reads ``case 48``, the form of every case title; an id of another form is never cut."""
    assert display_labels.case_display_label("case_0048") == "case 48"
    assert display_labels.case_display_label("lentil__case_0048__ab12") == "lentil__case_0048__ab12"
