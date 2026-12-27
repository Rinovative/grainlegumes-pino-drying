"""Protect the identity, availability and scale text of the steady evaluation views.

Responsibilities:
  - Check that case tables and case-map captions name a case by its display case number, its material and its role, and the
    compared models by their short labels
  - Check that every affected panel states its support counts and that the parity fits are the RMSE and R² of the case means
  - Check that the contour note of the permeability overlay names only the drawn red lines, at percentiles of |error|
  - Check that table row headings and comparison map titles name what the rows and columns are, that the pressure summary marks
    one run's material by shape, and that the profile drawer draws each role in the line style of its role style
  - Check that error and residual maps share the scale of the concatenated values of each dataset's runs, named in the note, that
    a dataset without a finite value is unavailable beside the drawn ones, and that same-unit error bars share one power of ten,
    a bar only within two powers of its tick step
  - Check that the worst-case tables shade only their error columns, headed as in the summary at three significant digits, and
    that a magnitude outlier view adds a row of the ranked |u|
  - Check that coincident short spectral traces mark bins of their own with band edges keyed by their channel, and that a sparse
    heatmap grid binds every run and dataset to its panel

Design principles:
  - Small synthetic steady frames from the shared support fixture, compared by display contract rather than pixels

This module does NOT:
  - Recompute metrics, rankings or colour scales; the steady evaluation tests own those values
"""

from __future__ import annotations

import re
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import QuadMesh
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from support.steady_evaluation import edited, steady_frame

from src import analysis, common
from src.analysis.evaluation import evaluation_datasets as dataset_cuts
from src.analysis.presentation import analysis_error_diagnostics as error_diagnostics

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from matplotlib.figure import Figure

    from src.analysis.evaluation.evaluation_tables import SteadyTable

_PLOTS = analysis.evaluation.plots
_SUPPORT_LINE = re.compile(r".+: \d+ (of \d+ cases, \d+ unavailable|cases? below the reference floor, left out)")


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """Close every figure a test opened."""
    yield
    plt.close("all")


def _peer(frame: SteadyTable, *, trainable: int = 16) -> SteadyTable:
    """Return the fixture's cases as another run with ``trainable`` parameters."""

    def peer_run(provenance: dict[str, Any]) -> None:
        provenance["run"].update({"name": "steady-peer", "effective_config_digest": "f" * 64, "best_checkpoint_sha256": "1" * 64})
        provenance["model"].update({"parameter_counts": {"total": trainable, "trainable": trainable}, "architecture": {"modes": 8}})

    return edited(frame, peer_run)


def _refit(frame: SteadyTable, folder: Path, factor: float, *, residual: float = 1.0) -> SteadyTable:
    """Return the fixture's cases as another run predicting ``factor`` times every reference field and ``residual`` times its momentum residual."""
    peer = _peer(frame)
    folder.mkdir()
    table = (peer.metadata.artifact_provenance or {})["outputs"]["parquet"]["path"]
    shutil.copyfile(Path(frame.metadata.artifact_root or "") / table, folder / table)
    for position, source in enumerate(frame.rows["npz_path"]):
        with np.load(source) as payload:
            arrays = dict(payload)
        arrays["pred"] = factor * arrays["gt"]
        arrays["err"] = arrays["pred"] - arrays["gt"]
        arrays["Rx"], arrays["Ry"] = residual * arrays["Rx"], residual * arrays["Ry"]
        path = folder / Path(source).name
        np.savez_compressed(path, **arrays)
        peer.rows.loc[peer.rows.index[position], "npz_path"] = str(path)
    payloads = [{"path": Path(path).name, "sha256": common.serialization.cached_file_sha256(Path(path))} for path in peer.rows["npz_path"]]
    return edited(peer, lambda provenance: provenance["outputs"].update(npz=payloads), artifact_root=str(folder))


def _pressure_fit(frame: SteadyTable) -> tuple[float, float]:
    """Return the RMSE and R² of the pressure case means of ``frame``, computed here from its stored reference and prediction."""
    means = []
    for path in frame.rows["npz_path"]:
        with np.load(path) as payload:
            means.append((float(np.mean(payload["gt"][0])), float(np.mean(payload["pred"][0]))))
    reference, prediction = np.asarray(means).T
    residual = prediction - reference
    return float(np.sqrt(np.mean(residual**2))), float(1.0 - np.sum(residual**2) / np.sum((reference - np.mean(reference)) ** 2))


def _models_of(frames: Mapping[str, SteadyTable], dataset: str) -> dataset_cuts.DisplayFrames:
    """Label ``frames`` as the models of one dataset."""
    return dataset_cuts.DisplayFrames(frames, {key: (dataset, key) for key in frames})


def _compared(frame: SteadyTable, root: Path, cells: Mapping[tuple[str, str], tuple[float, float]]) -> dataset_cuts.DisplayFrames:
    """Return per (dataset, model) cell a run refitted by its (prediction, residual) factors, keyed «model · dataset»; ID is eval, else OOD."""
    frames, labels = {}, {}
    for (dataset, model), (factor, residual) in cells.items():
        role = "eval" if dataset == "ID" else "material_ood"
        digest = model.lower() * 64

        def own_run(provenance: dict[str, Any], role: str = role, model: str = model, digest: str = digest) -> None:
            provenance["split_role"] = role
            provenance["run"].update({"name": f"run {model}", "effective_config_digest": digest, "best_checkpoint_sha256": digest})

        run = edited(_refit(frame, root / f"{model}_{dataset}", factor, residual=residual), own_run, dataset_role=role)
        frames[f"{model} · {dataset}"], labels[f"{model} · {dataset}"] = run, (dataset, model)
    return dataset_cuts.DisplayFrames(frames, labels)


def _drawn_maps(figure: Figure, count: int) -> list[Any]:
    """Return the mesh of each of the first ``count`` axes of a map figure (its maps, row by row), ``None`` where a map is unavailable."""
    return [next((item for item in axis.collections if isinstance(item, QuadMesh)), None) for axis in figure.axes[:count]]


def _scale_note(figure: Figure) -> str:
    """Return the colour-scale note under the title of a map figure."""
    return next(text.get_text() for text in figure.texts if text.get_text().startswith("Colour scales:"))


def test_the_outlier_tables_write_whole_case_numbers_and_shade_only_their_error_columns(tmp_path: Path) -> None:
    """
    Case numbers of four digits stay whole (never 1.4e+03), and every row of the reference case carries its marker.

    With ``top_k`` 2 of two cases the reference is already among the ranked rows; its own row still follows them, last. The error
    columns carry the summary table's headings and three significant digits; they alone are shaded, never an input parameter.
    """
    frame, _grid = steady_frame(tmp_path)
    frame.rows["case_index"] = [1400, 1310]
    samples = _PLOTS.samples_outliers
    with analysis.ui.figure_layout.figure_subtitle("seed 9\nB: fd"):
        table = samples.plot_outlier_table(datasets=_models_of({"A": frame}, "lentil, ID"), top_k=2)
    assert "lentil, ID" in table.children[0].value
    assert "seed 9<br>B: fd" in table.children[0].value  # the comparison's subtitle and run key under the title
    pages = [child.value for child in table.children if "<table" in child.value]
    fields = analysis.evaluation.presentation.display_fields(frame)
    reference = analysis.evaluation.presentation.reference_case_position(frame)
    for page, field in zip(pages, fields, strict=True):
        ranked = samples._outlier_positions(frame, field, top_k=2)[:-1]
        assert reference in ranked
        expected = [f"{frame.rows['case_index'].iloc[position]}{' (Ref)' if position == reference else ''}" for position in (*ranked, reference)]
        assert re.findall(r'class="data row\d+ col0" >([^<]*)</td>', page) == expected  # the Case column, top to bottom
        headings = re.findall(r'class="col_heading level0 col\d+" >([^<]*)</th>', page)
        assert "normalized rmse" in headings[1].casefold()
        assert headings[1].endswith("[-]")
        assert headings[2] == analysis.presentation.display_labels.table_heading("physical_relative_l2")
        for column in (1, 2):
            cells = [cell for cell in re.findall(rf'class="data row\d+ col{column}" >([^<]*)</td>', page) if cell]
            assert {len(re.sub(r"\D", "", cell.split("e")[0]).lstrip("0")) for cell in cells} == {3}
        shaded = {int(column) for column in re.findall(r"_row\d+_col(\d+) \{\n  background-color: rgba", page)}
        assert shaded
        assert shaded <= {1, 2}  # the parameters stand from column 3 on


def test_every_case_map_names_the_display_case_number_its_dataset_and_the_compared_models(tmp_path: Path) -> None:
    """
    The overview, the outlier view, the permeability overlay and the model comparison caption a case alike.

    The number is the one the case navigator and the outlier table show (``case_index``), never the generation case ID. One labelled
    model ends the title as its label, two as «A vs B», three none; a bare mapping names none.
    """
    frame, _grid = steady_frame(tmp_path)
    frame.rows["source_case_id"] = ["case_0577", "case_0578"]  # the generation case IDs of the display cases 1 and 2
    samples = _PLOTS.samples_outliers
    named = dataset_cuts.DisplayFrames({"lentil, ID": frame}, {"lentil, ID": ("lentil, ID", "FNO · B · seed 9")})
    models = _models_of({"A": frame, "B": _peer(frame), "C": _peer(frame)}, "ID")
    comparison = samples.plot_pressure_velocity_comparison(datasets=models, models=("A", "B"), row_position=1)
    for figure, suffix in (
        (samples.plot_sample_prediction_overview(datasets=named, row_position=1), " (FNO · B · seed 9)"),
        (samples.plot_sample_prediction_overview(datasets={"lentil, ID": frame}, row_position=1), ""),
        (samples.plot_linked_outlier_cases(datasets=named, channel="p", selection_index=0), " (FNO · B · seed 9)"),
        (samples.plot_permeability_error_overlay(datasets=named, row_position=1), " (FNO · B · seed 9)"),
        (comparison, " (A vs B)"),
        (samples.plot_pressure_velocity_comparison(datasets=models, row_position=1), ""),
    ):
        assert figure.get_suptitle().endswith(f"Lentil, ID — Case 2{suffix}")  # the stored «eval» role reads ID
    assert comparison.axes[0].get_title() == "Reference"


def _one_cell(values: np.ndarray) -> np.ndarray:
    """Return an exact field but for one cell with an error of 1."""
    field = np.zeros_like(values)
    field.flat[0] = 1.0
    return field


def _three_at_the_top(values: np.ndarray) -> np.ndarray:
    """Return a negative ramp from 0 to -0.5 whose last three cells hold -1, so the 95th percentile of its magnitude is that maximum."""
    field = np.linspace(0.0, -0.5, values.size).reshape(values.shape)
    field.flat[-3:] = -1.0
    return field


@pytest.mark.parametrize(
    ("error", "sentence"),
    [
        (np.zeros_like, None),
        (_one_cell, r"red line: \|e\| of \$p\$ at its 75th and 95th percentile, both 0 Pa"),
        (_three_at_the_top, r"red line: \|e\| of \$p\$ at its 75th percentile, ([0-9.]+) Pa"),
    ],
    ids=["exact", "shared-level", "top-level-undrawn"],
)
def test_the_contour_note_names_only_the_red_lines_that_are_drawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Any, sentence: str | None
) -> None:
    """
    The note names the levels of |error| whose red line is drawn: none for an exact prediction, a value both percentiles share once.

    An exact prediction has the one level 0, which draws no line; one erroneous cell puts both percentiles at 0, whose line circles
    it; three cells at the maximum put the 95th percentile there, where no line is drawn, so only the 75th is named.
    """
    frame, _grid = steady_frame(tmp_path)
    samples = _PLOTS.samples_outliers
    real_error_values = samples._error_values
    shown: list[np.ndarray] = []

    def synthetic(*args: Any, **kwargs: Any) -> Any:
        result = real_error_values(*args, **kwargs)
        shown.append(error(np.asarray(result.map_values, dtype=float)))
        return replace(result, map_values=shown[-1])

    monkeypatch.setattr(samples, "_error_values", synthetic)
    note = _scale_note(samples.plot_permeability_error_overlay(datasets={"lentil, ID": frame}, row_position=0, channel="p"))
    if sentence is None:
        assert note.endswith("arrows mark values outside")  # no contour sentence
        return
    match = re.search(f"; {sentence}$", note)
    assert match, note
    if match.groups():
        assert float(match[1]) == pytest.approx(np.quantile(np.abs(shown[-1]), 0.75), rel=5e-3)


def test_an_unavailable_error_map_draws_no_red_line_and_adds_no_contour_sentence(tmp_path: Path) -> None:
    """The first fixture case lies below the pressure reference floor, so its relative error map is unavailable: no red line, no sentence."""
    frame, _grid = steady_frame(tmp_path)
    figure = _PLOTS.samples_outliers.plot_permeability_error_overlay(
        datasets={"lentil, ID": frame}, row_position=0, channel="p", error_mode="Relative [%]"
    )
    assert any(text.get_text().startswith("Unavailable: ") for text in figure.axes[2].texts)  # the error panel says why
    assert _scale_note(figure).endswith("arrows mark values outside")
    assert not [item for axis in figure.axes for item in axis.collections if hasattr(item, "levels") and not cast("Any", item).filled]


def test_the_mean_error_line_keeps_three_significant_digits_in_its_unit_and_power_of_ten() -> None:
    """Trailing zeros stay, a number is never written as «1.23e+03», a bar's power of ten stays, and a map without a value reads n/a."""
    mean_error_text = _PLOTS.layout.mean_error_text
    power = "10\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT FOUR}"
    assert mean_error_text(np.array([0.01, -0.01]), unit="Pa") == "mean |e| = 0.0100 Pa"
    assert mean_error_text(np.array([0.0999999]), unit="Pa") == "mean |e| = 0.100 Pa"
    assert mean_error_text(np.array([1234.0]), unit="Pa") == "mean |e| = 1230 Pa"
    assert mean_error_text(np.array([6.7e-4]), unit="m/s", exponent=-4) == f"mean |e| = 6.70 \N{MULTIPLICATION SIGN} {power} m/s"
    assert mean_error_text(np.array([0.31]), unit=None) == f"mean {error_diagnostics.NORMALIZED_ERROR_SYMBOL} = 0.310"
    assert mean_error_text(None, unit="Pa") == "mean |e| n/a"


def test_support_counts_and_fit_statistics_stand_at_their_panels(tmp_path: Path) -> None:
    """
    Every affected panel carries its expected support lines; the parity fits are the RMSE and R² of each model's case means.

    The first case's pressure reference lies below its floor: each model shows 1 of 2 cases in the relative norms, and its pressure
    row of local errors leaves 1 case out. Model A predicts twice the reference and model B 1.1 times it, so the two fits differ; the
    RMSE is written in its unit with three significant digits, R² with four decimals.
    """
    frame, _grid = steady_frame(tmp_path)
    shown = _models_of({"A": frame, "B": _refit(frame, tmp_path / "refit", 1.1)}, "lentil, ID")
    support = [f"{model}: 1 of 2 cases, 1 unavailable" for model in ("A", "B")]
    below_floor = [f"{model}: 1 case below the reference floor, left out" for model in ("A", "B")]
    behavior = _PLOTS.error_behavior
    for figure, expected in (
        (behavior.plot_global_error_metrics(datasets=shown), {2: support, 5: support}),  # the CDF panel of each norm
        (behavior.plot_predictive_error_distributions(datasets=shown), {0: support, 1: below_floor}),  # casewise row, pressure row
    ):
        captions = {
            index: [text.get_text() for text in axis.texts if _SUPPORT_LINE.fullmatch(text.get_text())] for index, axis in enumerate(figure.axes)
        }
        assert {index: lines for index, lines in captions.items() if lines} == expected
    parity = behavior.plot_mean_field_bias(datasets=shown)
    fits = [text.get_text() for text in parity.axes[0].texts if "RMSE" in text.get_text()]  # the pressure row of the one dataset
    expected_fits = {model: _pressure_fit(shown[model]) for model in ("A", "B")}
    assert expected_fits["A"] != pytest.approx(expected_fits["B"])
    for text, (model, (rmse, r2)) in zip(fits, expected_fits.items(), strict=True):
        match = re.fullmatch(rf"{model}: RMSE\(\$p\$\) = ([0-9.]+) Pa, R² = (-?[0-9]+\.[0-9]{{4}})", text)
        assert match is not None, text
        assert float(match[1]) == pytest.approx(rmse, rel=5e-3)
        assert float(match[2]) == pytest.approx(r2, abs=5e-5)


def test_one_shared_capacity_is_one_tick_with_its_exact_count(tmp_path: Path) -> None:
    """Two runs of one architecture share one capacity: a padded axis whose one tick is that count."""
    frame, _grid = steady_frame(tmp_path)
    figure = _PLOTS.sensitivity_capacity.plot_capacity_accuracy(datasets=_models_of({"A": frame, "B": _peer(frame, trainable=8)}, "ID"))
    (axis,) = figure.axes
    assert list(axis.get_xticks()) == [8]
    assert [text.get_text() for text in axis.get_xticklabels()] == ["8"]
    low, high = axis.get_xlim()
    assert low < 8 < high


def test_table_row_headings_and_comparison_map_titles_name_what_they_show(tmp_path: Path) -> None:
    """The physics table heads datasets «Dataset» and the models of one dataset «Model»; only the maps of models name their dataset."""
    frame, _grid = steady_frame(tmp_path)
    physical = _PLOTS.physical_consistency
    datasets = dataset_cuts.DisplayFrames({"lentil, ID": frame}, {"lentil, ID": ("lentil, ID", "A")})
    models = _models_of({"A": frame, "B": _peer(frame)}, "lentil, ID")
    for shown, heading, other in ((datasets, "Dataset", "Model"), (models, "Model", "Dataset")):
        html = physical.plot_physical_consistency_summary_table(datasets=shown).children[-1].value
        assert f">{heading}</th>" in html
        assert f">{other}</th>" not in html
    for plot in (physical.plot_brinkman_residual, physical.plot_spatial_residuals, _PLOTS.error_behavior.plot_std_error_maps):
        assert "lentil, ID" in plot(datasets=models, max_cases=2).get_suptitle(), plot.__name__
    assert "lentil, ID" not in _PLOTS.error_behavior.plot_std_error_maps(datasets=datasets, max_cases=2).get_suptitle()


def test_the_real_profile_drawer_draws_the_mean_profile_of_each_role_in_its_line_style() -> None:
    """The profile is the mean flux balance over the height; the ID and the material-OOD profile take the line styles of their role styles."""
    heights = np.linspace(0.0, 1.0, 5)
    grid = SimpleNamespace(coordinates=np.stack(np.meshgrid(np.linspace(0.0, 2.0, 3), heights)))
    summary = cast("Any", SimpleNamespace(grid=grid, flux_balance_mean=np.geomspace(1e-3, 1e-2, heights.size)))
    semantics = analysis.presentation.visual_semantics
    styles = [semantics.series_style(architecture="fno", material="lentil", role=role) for role in ("id", "material_ood")]
    _figure, axis = plt.subplots()
    for style in styles:
        _PLOTS.physical_consistency._plot_profile(axis, summary, style)
    lines = axis.get_lines()
    drawn = [line.get_linestyle() for line in lines]
    assert drawn == [Line2D([], [], linestyle=style.linestyle).get_linestyle() for style in styles]  # as Matplotlib normalizes each
    assert len(set(drawn)) == len(styles)
    np.testing.assert_allclose(np.asarray(lines[0].get_xdata(), dtype=float), summary.flux_balance_mean)
    np.testing.assert_allclose(np.asarray(lines[0].get_ydata(), dtype=float), heights)


@pytest.mark.parametrize(("families", "marker"), [(["chickpea"], "s"), (["chickpea", "lentil"], "o")], ids=["one-material", "pooled"])
def test_the_pressure_summary_of_one_run_marks_its_material_by_shape_and_a_series_of_several_by_a_circle(
    tmp_path: Path, families: list[str], marker: str
) -> None:
    """One run is coloured by material, and its points still carry the material's shape; a series of several materials keeps the circle."""
    frame, _grid = steady_frame(tmp_path)
    frame = edited(frame, lambda provenance: provenance["selection"].update(material_families=families))
    figure = _PLOTS.physical_consistency.plot_pressure_boundary_summary(datasets=_models_of({"A": frame}, "ID"), max_cases=2)
    assert [line.get_marker() for line in figure.axes[0].lines] == [marker]


def test_coincident_short_spectral_traces_never_mark_one_bin_twice_and_key_their_bands_by_channel() -> None:
    """
    Four channels with one median over 6 to 11 valid bins each mark bins of their own, and every band is keyed by its channel.

    Every q10-q90 band is its two edges, thinner lines in its curve's style and its channel's colour with the channel's marker open
    at its median's bins.
    """
    spectral = _PLOTS.spectral_fidelity
    keys = ("p", "u", "v", "velocity_magnitude")
    marks = spectral._channel_marks(cast("Any", [SimpleNamespace(key=key) for key in keys]))
    assert len({mark[0] for mark in marks.values()}) == len(keys)
    colors = [to_rgba(f"C{index}") for index in range(len(keys))]
    for bins in range(6, 12):
        _figure, axis = plt.subplots()
        values = np.outer((1.0, 2.0, 3.0), np.ones(bins))  # three cases, one median for every channel
        for key, color in zip(keys, colors, strict=True):
            spectral._plot_band(axis, np.arange(1.0, bins + 1.0), values, color=color, linestyle="--", linewidth=1.0, marks=marks[key])
        medians = [line for line in axis.lines if line.get_markerfacecolor() != "none"]
        marked = [set(range(start, bins, step)) for start, step in (cast("tuple[int, int]", line.get_markevery()) for line in medians)]
        assert all(marked), bins
        assert sum(map(len, marked)) == len(set().union(*marked)), bins
        for median, color, key in zip(medians, colors, keys, strict=True):
            edges = [line for line in axis.lines if line.get_markerfacecolor() == "none" and to_rgba(line.get_color())[:3] == color[:3]]
            assert len(edges) == 2, key
            for edge in edges:
                assert (edge.get_linestyle(), edge.get_marker(), edge.get_markevery()) == ("--", marks[key][0], median.get_markevery())
                assert edge.get_linewidth() < median.get_linewidth()


def test_a_sparse_heatmap_grid_puts_every_run_and_dataset_in_place(tmp_path: Path) -> None:
    """
    Run B has only the second dataset: every header and matrix stands at its run and dataset, the parameter labels on each row's first panel.

    The parameter's order sets the sign of every correlation: +1 for A on ID and B on OOD, -1 for A on OOD, so a swapped run or
    dataset puts a matrix of the other sign in its place.
    """
    frame, _grid = steady_frame(tmp_path)
    cells = {"A · ID": ("ID", "A", frame, (0.1, 0.2)), "A · OOD": ("OOD", "A", frame, (0.2, 0.1)), "B · OOD": ("OOD", "B", _peer(frame), (0.1, 0.2))}
    frames = {}
    for key, (dataset, _model, source, parameter) in cells.items():
        role = "eval" if dataset == "ID" else "material_ood"
        cut = edited(source, lambda provenance, role=role: provenance.update(split_role=role), dataset_role=role)
        cut.rows["parameters_bed.structure.coarse_len_rel"] = parameter
        frames[key] = cut
    shown = dataset_cuts.DisplayFrames(frames, {key: (dataset, model) for key, (dataset, model, _source, _parameter) in cells.items()})
    figure = _PLOTS.sensitivity_capacity.plot_metadata_error_heatmap(datasets=shown, max_cases=2)
    panels = {(spec.rowspan.start, spec.colspan.start): axis for axis in figure.axes if (spec := axis.get_subplotspec()) is not None and axis.images}
    signs = {place: set(np.sign(np.asarray(axis.images[0].get_array())).flat) for place, axis in panels.items()}
    assert signs == {(0, 0): {1.0}, (0, 1): {-1.0}, (1, 1): {1.0}}
    assert [panels[place].get_title() for place in ((0, 0), (0, 1), (1, 1))] == ["ID", "OOD", ""]
    headers = {place: [text.get_text() for text in axis.texts if text.get_text() in {"A", "B"}] for place, axis in panels.items()}
    assert headers == {(0, 0): ["A"], (0, 1): [], (1, 1): ["B"]}
    parameters = [label.get_text() for label in panels[0, 0].get_yticklabels()]
    assert parameters
    assert [label.get_text() for label in panels[1, 1].get_yticklabels()] == parameters


def test_error_maps_share_the_scale_of_the_concatenated_values_of_each_dataset_and_name_it(tmp_path: Path) -> None:
    """
    The runs on one dataset share the boundaries of their concatenated finite errors, never one run's own; the note names that rule.

    B's errors are twice A's on each dataset, so A's own scale differs from the shared one; OOD's errors are about 100 times ID's.
    """
    frame, _grid = steady_frame(tmp_path)
    shown = _compared(frame, tmp_path, {("ID", "A"): (1.01, 1.0), ("ID", "B"): (1.02, 1.0), ("OOD", "A"): (2.0, 1.0), ("OOD", "B"): (3.0, 1.0)})
    assert _PLOTS.error_behavior.dataset_scale_groups({"x": frame, "y": frame}) == [["x"], ["y"]]  # a bare mapping is keyed by dataset
    figure = _PLOTS.error_behavior.plot_mean_error_maps(datasets=shown, max_cases=2, error_mode="MAE", display_spatial_stride=1)
    meshes = _drawn_maps(figure, 4)  # the pressure row: A and B on ID, then on OOD
    error_boundaries = analysis.presentation.field_maps.error_boundaries
    for runs in (meshes[:2], meshes[2:]):
        values = [np.ma.compressed(mesh.get_array()) for mesh in runs]
        pooled = error_boundaries(np.concatenate(values), signed=False)
        assert not np.array_equal(pooled, error_boundaries(values[0], signed=False))
        for mesh in runs:
            np.testing.assert_array_equal(mesh.norm.boundaries, pooled)
    note = _scale_note(figure)
    assert note.startswith("Colour scales: 0 to the 95th percentile")
    assert "one per field and dataset, shared by its runs" in note


@pytest.mark.parametrize("builder", ["plot_brinkman_residual", "plot_spatial_residuals"])
def test_a_residual_builder_shares_one_scale_over_the_runs_of_a_dataset_beside_a_single_run_dataset(tmp_path: Path, builder: str) -> None:
    """
    ID's two runs share the scale of their concatenated finite residuals; OOD's one run, with 100 times A's residual, has its own scale.

    B's residual is three times A's, so A's own scale differs from the shared one; the note names the rule and the grouping.
    """
    frame, _grid = steady_frame(tmp_path)
    shown = _compared(frame, tmp_path, {("ID", "A"): (2.0, 1.0), ("ID", "B"): (2.0, 3.0), ("OOD", "A"): (2.0, 100.0)})
    figure = getattr(_PLOTS.physical_consistency, builder)(datasets=shown, max_cases=2)
    meshes = _drawn_maps(figure, 3)
    values = [np.ma.compressed(mesh.get_array()) for mesh in meshes]
    error_boundaries = analysis.presentation.field_maps.error_boundaries
    pooled = error_boundaries(np.concatenate(values[:2]), signed=False)
    assert not np.array_equal(pooled, error_boundaries(values[0], signed=False))
    for mesh in meshes[:2]:
        np.testing.assert_array_equal(mesh.norm.boundaries, pooled)
    np.testing.assert_array_equal(meshes[2].norm.boundaries, error_boundaries(values[2], signed=False))
    assert all(bar.get_ylabel().endswith("[-]") for bar in figure.axes[3:6])
    if builder == "plot_spatial_residuals":
        assert figure.axes[-1].get_ylim() == figure.axes[0].get_ylim()  # the profile panel stands on the height range of the maps
    note = _scale_note(figure)
    assert note.startswith("Colour scales: 0 to the 95th percentile")
    assert "one per field and dataset, shared by its runs" in note


@pytest.mark.parametrize(
    ("package", "builder", "factors"),
    [
        ("physical_consistency", "plot_brinkman_residual", (2.0, np.nan)),
        ("physical_consistency", "plot_spatial_residuals", (2.0, np.nan)),
        ("error_behavior", "plot_mean_error_maps", (np.nan, 1.0)),
    ],
)
def test_a_dataset_without_a_finite_value_is_unavailable_beside_the_drawn_datasets(
    tmp_path: Path, package: str, builder: str, factors: tuple[float, float]
) -> None:
    """OOD's one run has no finite residual or prediction in any case: its map says so, and ID's two runs are still drawn."""
    frame, _grid = steady_frame(tmp_path)
    shown = _compared(frame, tmp_path, {("ID", "A"): (1.01, 1.0), ("ID", "B"): (1.02, 3.0), ("OOD", "A"): factors})
    figure = getattr(getattr(_PLOTS, package), builder)(datasets=shown, max_cases=2)
    assert [mesh is not None for mesh in _drawn_maps(figure, 3)] == [True, True, False]
    assert "Unavailable: no finite values" in [text.get_text() for text in figure.axes[2].texts]


def test_same_unit_mean_error_bars_of_every_dataset_and_row_share_one_power_of_ten(tmp_path: Path) -> None:
    """
    Every error bar of one unit takes the one power of ten its finest bar needs, over the datasets and the field rows.

    OOD's errors are ten times ID's, so on their own some m/s bars read plain and others in a power of ten; each dataset keeps its own
    scale, and each mean line is written in the power of its bar.
    """
    frame, _grid = steady_frame(tmp_path)
    shown = _compared(frame, tmp_path, {("ID", "A"): (1.002, 1.0), ("OOD", "A"): (1.02, 1.0)})
    figure = _PLOTS.error_behavior.plot_mean_error_maps(datasets=shown, max_cases=2, display_spatial_stride=1)
    powers: dict[str, set[str]] = {}
    for mesh in _drawn_maps(figure, 8):  # the p, u, v and |u| rows of ID and OOD
        power, unit = cast("re.Match[str]", re.fullmatch(r"\[(?:(10\S+) )?(.+)\]", mesh.colorbar.ax.get_ylabel())).groups()
        powers.setdefault(unit, set()).add(power or "")
        (line,) = (text.get_text() for text in mesh.axes.texts if text.get_text().startswith("mean "))
        assert (f"\N{MULTIPLICATION SIGN} {power} {unit}" in line) if power else ("\N{MULTIPLICATION SIGN}" not in line), (line, power)
    assert all(len(found) == 1 for found in powers.values()), powers
    assert powers["m/s"] != {""}  # the finest velocity bar needs a power, which the plainer ones take


@pytest.mark.parametrize(
    ("sizes", "shared"), [({"u": 0.01, "v": 0.005}, True), ({"u": 0.02, "v": 1.0e-12}, False)], ids=["plain-beside-a-factor", "beyond-two-powers"]
)
def test_error_bars_of_rows_with_one_unit_share_a_power_of_ten_only_within_two_powers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sizes: dict[str, float], shared: bool
) -> None:
    """
    The u and v error bars (m/s) share the finer row's power where their tick steps lie within two powers of it, else each keeps its own.

    A plain 0.001 m/s step beside a 0.0005 m/s one reads 10 beside 5 in 10⁻⁴ m/s, never 0.010 beside 5 in 10⁻⁴; 0.02 m/s beside
    1e-12 m/s keeps its plain decimals instead of 200000000000 in 10⁻¹³ m/s. Each mean line is written in the power of its own bar.
    """
    frame, _grid = steady_frame(tmp_path)
    samples = _PLOTS.samples_outliers
    real_error_values = samples._error_values

    def sized(*args: Any, **kwargs: Any) -> Any:
        result = real_error_values(*args, **kwargs)
        values = np.asarray(result.map_values)
        ramp = np.linspace(0.0, 1.0, values.size).reshape(values.shape)
        return replace(result, map_values={"p": 1.0, **sizes}[kwargs["field"].key] * ramp)

    monkeypatch.setattr(samples, "_error_values", sized)
    figure = samples.plot_sample_prediction_overview(datasets={"lentil, ID": frame}, row_position=0, error_mode="MAE")
    powers = []
    for error_map in figure.axes[5:9:3]:  # the error maps of the u and the v row, the last of three columns
        bar = next(item for item in error_map.collections if isinstance(item, QuadMesh)).colorbar
        assert bar is not None
        (mean,) = (text.get_text() for text in error_map.texts if text.get_text().startswith("mean |e|"))
        power = match[1] if (match := re.search(r"\[(10\S*) m/s\]", bar.ax.get_ylabel())) else None
        assert (f"\N{MULTIPLICATION SIGN} {power} m/s" in mean) if power else ("\N{MULTIPLICATION SIGN}" not in mean), (power, mean)
        powers.append(power)
    assert powers[1] is not None
    assert (powers[0] == powers[1]) is shared


def test_a_magnitude_outlier_view_adds_a_row_of_the_ranked_speed_after_the_learned_fields(tmp_path: Path) -> None:
    """The |u| ranking channel adds a last row headed |u| mapping the case's reference and predicted speed."""
    frame, _grid = steady_frame(tmp_path)
    samples = _PLOTS.samples_outliers
    fields = analysis.evaluation.presentation.display_fields(frame)
    speed = next(field for field in fields if field.is_magnitude)
    figure = samples.plot_linked_outlier_cases(datasets={"lentil, ID": frame}, channel="U", selection_index=0, display_spatial_stride=1)
    labels = [text.get_text() for axis in figure.axes for text in axis.texts if text.get_gid() == "channel-row-label"]
    assert len(labels) == len(fields)  # the learned fields, then |u|
    assert labels[-1] == analysis.ui.figure_layout.bold_label(speed.matplotlib_label)
    position = samples._outlier_positions(frame, speed, top_k=5)[0]
    components = [list(frame.metadata.output_fields).index(key) for key in speed.component_fields]
    with np.load(frame.rows["npz_path"].iloc[position]) as payload:
        expected = [np.hypot(*payload[source][components]) for source in ("gt", "pred")]
    first = 3 * (len(fields) - 1)
    for mesh, values in zip(_drawn_maps(figure, first + 2)[first:], expected, strict=True):
        np.testing.assert_allclose(np.ma.getdata(mesh.get_array()).reshape(values.shape), values)
