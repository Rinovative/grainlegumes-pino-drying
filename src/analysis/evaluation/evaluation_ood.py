"""Compare parameter-OOD twins with their ID-test partners, and network with solver outside the training range.

Responsibilities:
  - Reduce a held-out frame to one row per case: its primary error, the recorded reason of a missing one and, in drying, the
    error of its time to target
  - Pair every twin with its partner by the Dataset manifest alone and give each twin without a usable pair its reason
  - Assign every OOD unit to one of five groups by its registry record and summarise the pairs per material and group
  - Join the moisture scores of a network and of the project's own solver per unit, with the paired differences and the design's distances
  - Offer the pair table and the pair plot as panel entries, which name a role that is not loaded and why it was refused

Design principles:
  - The primary error of a case is the group-macro objective of the comparisons, reduced over that case alone
  - A manifest must carry the Dataset digest the artifact records
  - A case without a value keeps its row, so an evaluated case never reads as one that was not evaluated
  - A few pairs carry no statement about a single quantity, so quantities are named but never ranked

This module does NOT:
  - Load artifacts, admit or refuse roles, or open a role that no loaded frame holds
  - Store a pair or a group in an artifact
  - Draw figures; ``evaluation_plot_ood`` does
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import cache, lru_cache, partial
from html import escape
from typing import TYPE_CHECKING, Any, Final

import ipywidgets as widgets
import pandas as pd
import yaml

from src import analysis, common, datasets
from src.analysis.generation_inputs import generation_input_material_distance as material_distance
from src.analysis.generation_inputs import generation_input_table_schema as table_schema
from src.analysis.presentation import analysis_display_labels as display_labels

from . import evaluation_dataframe as dataframe
from . import evaluation_scores as scores
from . import evaluation_session
from . import evaluation_transient_metrics as metrics

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from .evaluation_tables import SteadyTable
    from .evaluation_transient_session import TransientEvaluationSession

GROUPS: Final = ("Material", "Kinetics", "Operation", "Bed", "Inlet")
QUANTITIES: Final = {"error": "normalized group-macro RMSE [-]", "hours": "absolute error of the time to target [h]"}  # by case column
PARTNER_MISSING: Final = "partner missing or without a finite value"
TWIN_INVALID: Final = "twin without a finite value"
TARGET_NOT_REACHED: Final = "target not reached"  # by the reference or by a prediction that stayed finite
TARGET_LOST: Final = "prediction_lost_before_the_target"  # a recorded reason like those of a missing error
_SIDES: Final = {"Network": "", "Solver": "solver_"}  # the two methods of a score with their column prefix
_SCORED: Final = ("valid", "mean", "final", "predicted_drying_time_h", "reference_drying_time_h")
_DISTANCES: Final = {"Mean": "Distance to Train", "Mean, permeability and porosity": "Distance to Train, permeability and porosity"}
_DRYING: Final = "transient_drying"
_ROLES: Final = ("id", "parameter_ood")  # of the partners and of their twins
_KINETIC_QUANTITIES: Final = frozenset({"r_surf_0", "r_int_surf", "f_surf", "E_a"})
# The group of every other quantity by its registry ``ood_group``; the initial moisture is a state of the filled bed.
_REGISTRY_GROUPS: Final = {"material_properties": "Material", "initial_moisture": "Bed", "bed": "Bed", "operation": "Operation"}


@cache
def _registry() -> Mapping[str, Mapping[str, Any]]:
    """Return the maintained parameter registry, the one source of the units' groups."""
    path = common.paths.get_project_root() / "configs/01_generation/physical_model/registry.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["parameters"]


def unit_group(unit: str) -> str:
    """Return the one group of ``GROUPS`` of an OOD unit, a registry quantity or a coupled record; another name raises ``ValueError``."""
    for name, entry in _registry().items():
        if "ood_group" in entry and unit in {name, entry.get("atomic_record")}:
            if name in _KINETIC_QUANTITIES:
                return "Kinetics"
            return "Inlet" if name.startswith("pressure_bc.") else _REGISTRY_GROUPS[entry["ood_group"]]
    message = f"{unit!r} is no OOD unit of the parameter registry."
    raise ValueError(message)


def unit_label(unit: str) -> str:
    """Return the display name of an OOD unit: its table category and label, or the words of a coupled record."""
    spec = table_schema.parameter_row_spec(unit)
    return spec.label.capitalize() if spec.section == table_schema.UNCATEGORIZED_SECTION else f"{spec.category} · {spec.label}"


def _case_rows(dataset: Mapping[str, Any], columns: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
    """Return the case ``columns`` by case ID beside the training Dataset, which alone supplies both roles, and its recorded digest."""
    (source,) = dataset["source_identities"]
    return pd.DataFrame(columns).set_index("case_id").assign(dataset=source["dataset_id"], digest=source["dataset_digest"])


def steady_cases(frame: SteadyTable) -> pd.DataFrame:
    """Return ``error``, the ``reason`` of a missing one, ``dataset`` and ``digest`` of every case of a steady frame by its case ID."""
    rows, dataset = frame.rows, dataframe.require_complete_provenance(frame)["dataset"]
    cuts = [evaluation_session.cut_metadata(frame, rows.iloc[[position]]).normalized_group_macro_rmse or {} for position in range(len(rows))]
    case_ids = [case for cases in dataset["case_ids_by_source"] for case in cases]
    return _case_rows(dataset, {"case_id": case_ids, "error": [cut["value"] for cut in cuts], "reason": [cut["unavailable_reason"] for cut in cuts]})


def _hours_reasons(rows: pd.DataFrame, prefix: str = "") -> pd.Series:
    """Return per row why its drying time has no error: ``TARGET_LOST``, else ``TARGET_NOT_REACHED`` by a side; missing where it has one."""
    reference, predicted = (rows[f"{prefix}{side}_target_status"] for side in ("reference", "predicted"))
    unreached = (reference == "not_reached") | (predicted == "not_reached")
    return pd.Series(None, index=rows.index, dtype=object).mask(unreached, TARGET_NOT_REACHED).mask(predicted == "nonfinite", TARGET_LOST)


def transient_cases(session: TransientEvaluationSession, frame_name: str) -> pd.DataFrame:
    """Return the columns of :func:`steady_cases`, ``hours`` and ``hours_reason`` for the complete rollouts of a drying frame, from its case rows."""
    table = session.case_dataframe(modes=("autonomous_full",))
    rows = table.loc[(table["frame"] == frame_name) & (table["requested_horizon"] == "full") & (table["scope"] == "cumulative")]
    names = {metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE: "error", "target_time_error_mae": "hours", "unavailable_reason": "reason"}
    dataset = session.canonical_frames[frame_name].metadata.artifact_provenance["dataset"]
    return _case_rows(dataset, rows[["case_id", *names]].rename(columns=names).assign(hours_reason=_hours_reasons(rows)))


@lru_cache(maxsize=4)
def _manifest(task: str, dataset_id: str, digest: str) -> Mapping[str, Any]:
    """Return the manifest of a published Dataset, which must be the one the artifact was evaluated on."""
    manifest = datasets.packages.load_package_manifest_evidence(task, dataset_id)
    if manifest["dataset_digest"] != digest:
        message = f"The published Dataset {dataset_id!r} is not the one the artifact was evaluated on."
        raise ValueError(message)
    return manifest


def run_pairs(task: str, tested: pd.DataFrame, moved: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return the twin pairs of a run's ID-test and parameter-OOD cases for every error of ``QUANTITIES`` they have."""
    manifest = _manifest(task, tested["dataset"].iloc[0], tested["digest"].iloc[0])
    return {quantity: twin_pairs(manifest, tested, moved, quantity) for quantity in QUANTITIES if quantity in tested}


def twin_pairs(manifest: Mapping[str, Any], tested: pd.DataFrame, moved: pd.DataFrame, quantity: str) -> pd.DataFrame:
    """
    Pair every parameter-OOD twin of a Dataset with its ID-test partner and compare one error of both.

    Parameters
    ----------
    manifest : Mapping[str, Any]
        Dataset manifest, whose twin record alone names the partner by its Source case.
    tested, moved : pandas.DataFrame
        Evaluated ID-test and parameter-OOD cases by case ID with the column ``quantity`` and the recorded reason of a missing value, for
        ``error`` in ``reason`` and for ``hours`` in ``hours_reason``.
    quantity : str
        Column to compare, one of ``QUANTITIES``.

    Returns
    -------
    pandas.DataFrame
        One row per twin: ``material_family``, ``group`` and display name of the ``moved_quantity``, the display names of
        ``twin`` and ``partner``, ``twin_error`` and ``partner_error``, their ``difference`` (twin minus partner) and
        ``reason``, empty for a pair, else why there is none with what the evaluation recorded. ``TARGET_NOT_REACHED`` is a reason of its
        own; a prediction lost before the target is a value that is not finite.

    """
    entries = {entry["package_case_id"]: entry for entry in manifest["source_case_identities"]}
    places = {case: tuple(entry["source"][key] for key in ("source_name", "material_family", "case_id")) for case, entry in entries.items()}
    partners = {places[case]: case for case in manifest["case_partition"]["id_test"]}
    twin_errors, partner_errors = moved[quantity].astype(float), tested[quantity].astype(float)
    recorded = "reason" if quantity == "error" else f"{quantity}_reason"
    rows = []
    for case in manifest["case_partition"]["parameter_ood"]:
        (source, material, name), twin = places[case], entries[case]["design"]["twin"]
        partner = partners.get((source, material, twin["base_case_id"]))
        own, base = twin_errors.get(case, math.nan), partner_errors.get(partner, math.nan)
        lost, base_lost = not math.isfinite(own), not math.isfinite(base)
        cause, base_cause = moved[recorded].get(case), tested[recorded].get(partner)
        checks = {
            f"{TARGET_NOT_REACHED} by the partner": base_lost and base_cause == TARGET_NOT_REACHED,
            PARTNER_MISSING: base_lost,
            "twin not evaluated": case not in moved.index,
            f"{TARGET_NOT_REACHED} by the twin": lost and cause == TARGET_NOT_REACHED,
            TWIN_INVALID: lost,
        }
        reason = next((text for text, failed in checks.items() if failed), "")
        detail = {PARTNER_MISSING: base_cause, TWIN_INVALID: cause}.get(reason)
        if isinstance(detail, str):
            reason += f": {display_labels.token_display_label(detail)}"
        rows.append(
            {
                "material_family": material,
                "group": unit_group(twin["unit"]),
                "moved_quantity": unit_label(twin["unit"]),
                "twin": display_labels.case_display_label(name),
                "partner": display_labels.case_display_label(twin["base_case_id"] or "none"),
                "twin_error": own,
                "partner_error": base,
                "difference": math.nan if reason else own - base,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def pair_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return per material and group the pairs, the median and range of their difference, and the twins without a pair by kind."""
    invalid = pairs["reason"].str.startswith(TWIN_INVALID)
    counted = pairs.assign(group=pd.Categorical(pairs["group"], GROUPS), invalid=invalid, unpaired=(pairs["reason"] != "") & ~invalid)
    statistics = {"Pairs": "count", "Median difference": "median", "Smallest": "min", "Largest": "max"}
    columns = {name: ("difference", statistic) for name, statistic in statistics.items()}
    columns |= {"Twin invalid, partner valid": ("invalid", "sum"), "Without a pair": ("unpaired", "sum")}
    return counted.groupby(["material_family", "group"], observed=True).agg(**columns).reset_index()


def _scored_cases(score: scores.ScoredRun, prefix: str) -> pd.DataFrame:
    """Return the final error of the valid cases and the error of the drying time of one method of a score, for :func:`twin_pairs`."""
    rows = score.cases.set_index("case_id")
    hours = (rows[f"{prefix}predicted_drying_time_h"].astype(float) - rows[f"{prefix}reference_drying_time_h"].astype(float)).abs()
    error = rows[f"{prefix}final"].where(rows[f"{prefix}valid"].astype(bool))
    return pd.DataFrame({"error": error, "reason": None, "hours": hours, "hours_reason": _hours_reasons(rows, prefix)})


def _design_distances(dataset_ids: Sequence[str]) -> dict[str, dict[str, float]]:
    """Return per material the design distances to Train of the maintained plans that name one of the Datasets."""
    found: dict[str, dict[str, float]] = {}
    for path in sorted((common.paths.get_project_root() / "configs/02_datasets" / _DRYING).glob("*.yaml")):
        if datasets.dataset_plan.load_dataset_plan(path)["name"] in dataset_ids:
            summary = material_distance.plan_material_distances(path).summary
            found |= {str(material): {name: row[column] for column, name in _DISTANCES.items()} for material, row in summary.iterrows()}
    return found


def score_units(path: Path) -> pd.DataFrame:
    """
    Compare the network and the project's own solver of its task per material, and per moved quantity of the parameter-OOD role.

    Parameters
    ----------
    path : Path
        JSON of a score with solver columns (``score_runs.score_run`` with ``with_solver``).

    Returns
    -------
    pandas.DataFrame
        One row per unit: its cases and per method the share within the limit and the 95 % value of the final error. Parameter-OOD twins
        add per method the number of pairs and the median of twin minus partner for the final error and the error of the drying time, and
        the twins that have no such time because their own reference or prediction did not reach the target, with or without a partner.
        The partners come from the ID-test score beside ``path`` with the same checks; without that file no twin has a pair. Material OOD
        adds the design's distances to Train.

    Raises
    ------
    ValueError
        If the ID-test score is of other Datasets, checkpoint or code, or the Dataset was published again since.

    """
    score = scores.load_run_score(path)
    role, sources = score.record["identity"]["role"], score.record["identity"]["cases"]["datasets"]
    pairs: dict[tuple[str, str], pd.DataFrame] = {}
    case_ids = score.cases["case_id"].tolist()
    units = ["all"] * len(case_ids)
    if role == "parameter_ood":

        def bound(record: Mapping[str, Any]) -> dict[str, Any]:
            """Return what the scores of both roles share."""
            identity = record["identity"]
            return {**identity, "role": None, "cases": identity["cases"]["datasets"], "flow_cases": None}

        partner = path.with_name(path.name.replace("__parameter_ood", "__id_test"))
        tested = scores.load_run_score(partner) if partner.is_file() else replace(score, cases=score.cases.iloc[:0])
        if bound(tested.record) != bound(score.record):
            message = f"{partner} is no ID-test score of the same Datasets, checkpoint and code as {path}."
            raise ValueError(message)
        manifest = _manifest(_DRYING, sources[0]["dataset_id"], sources[0]["dataset_digest"])
        for side, prefix in _SIDES.items():
            for quantity in QUANTITIES:
                found = twin_pairs(manifest, _scored_cases(tested, prefix), _scored_cases(score, prefix), quantity)
                pairs[side, quantity] = found.set_axis(manifest["case_partition"]["parameter_ood"], axis=0).loc[case_ids]
        units = pairs["Network", "error"]["moved_quantity"].tolist()
    distances = _design_distances([source["dataset_id"] for source in sources]) if role == "material_ood" else {}
    rows = []
    for (material, unit), cases in score.cases.assign(unit=units).groupby(["material", "unit"], sort=False):
        label = display_labels.material_display_label(str(material))
        row: dict[str, Any] = {"Material": label, "Unit": unit, "Cases": len(cases)}
        for side, prefix in _SIDES.items():
            values = scores.summarize_cases(cases[[f"{prefix}{name}" for name in _SCORED]].set_axis(list(_SCORED), axis=1))
            row |= {f"{side}: share within": values["share_within"], f"{side}: q95 [points]": values["final_q95"]}
            if pairs:
                errors, hours = (pairs[side, quantity].loc[cases["case_id"]] for quantity in QUANTITIES)
                for name, own in (("points", errors["difference"]), ("h", hours["difference"])):
                    row |= {f"{side}: pairs [{name}]": int(own.count()), f"{side}: twin - partner [{name}]": own.median()}
                row[f"{side}: {TARGET_NOT_REACHED}"] = int((_hours_reasons(cases, prefix) == TARGET_NOT_REACHED).sum())
        rows.append(row | distances.get(label, {}))
    return pd.DataFrame(rows)


def _pair_tables(runs: Mapping[str, Mapping[str, pd.DataFrame]]) -> widgets.VBox:
    """Show per run and error the numbers of every group and, collapsed below them, every twin with its partner, both errors and its reason."""
    display, table, shown = analysis.evaluation.plots.run_summary.display_table, analysis.ui.tables.styled_dataframe, []
    for run, by_error in runs.items():
        for quantity, pairs in by_error.items():
            title = f"Twin minus partner, {QUANTITIES[quantity]}{f' · {run}' if len(runs) > 1 else ''}"
            listed = table(display(pairs), title="Pairs", heading_level=3)
            rows = listed.children[1]
            rows.value = f"<details><summary>{len(pairs)} twins with their partners and both errors</summary>{rows.value}</details>"
            shown += [table(display(pair_summary(pairs)), title=title), listed]
    return widgets.VBox(shown)


def view_entries[T](
    task: str,
    frames: Mapping[str, Mapping[str, T]],
    build: Callable[[T], pd.DataFrame],
    *,
    refused: Mapping[str, str],
    models: Sequence[str] = (),
) -> list[tuple[str, Callable[..., Any], str]]:
    """
    Return the panel entries of the out-of-distribution section, or none for validation frames.

    ``frames`` gives the frames of every role by run label; ``build`` reduces one to its cases when a view opens. Where one of
    the two roles is not loaded, an entry names it with the reason the workflow ``refused`` it for. ``models`` end the figure
    title (``layout.models_suffix``).
    """

    def show(title: str, draw: Callable[..., Any]) -> Any:
        label = display_labels.evaluation_role_display_label
        missing = [f"{label(role)} ({refused[role]})" if role in refused else label(role) for role in _ROLES if role not in frames]
        if missing:
            message = f"<b>{title} unavailable.</b> No artifact is loaded for {escape(' and '.join(missing))}."
            return widgets.HTML(message + analysis.ui.tables.subtitle_html())
        tested, moved = (frames[role] for role in _ROLES)
        return draw({run: run_pairs(task, build(tested[run]), build(moved[run])) for run in tested})

    plot = partial(analysis.evaluation.plots.ood.plot_twin_pairs, models=models)
    views: dict[str, Callable[..., Any]] = {"Twins and their partners (table)": _pair_tables, "Twins and their partners": plot}
    return [] if "validation" in frames else [(title, partial(show, title, draw), title) for title, draw in views.items()]
