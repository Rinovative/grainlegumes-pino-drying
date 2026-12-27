"""Compare parameter-OOD twins with their ID-test partners.

Responsibilities:
  - Reduce a held-out frame to one row per case: its primary error, the recorded reason of a missing one and, in drying, the
    error of its time to target
  - Pair every twin with its partner by the Dataset manifest alone and give each twin without a usable pair its reason
  - Assign every OOD unit to one of five groups by its registry record and summarise the pairs per material and group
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
from functools import cache, lru_cache, partial
from html import escape
from typing import TYPE_CHECKING, Any, Final

import ipywidgets as widgets
import pandas as pd
import yaml

from src import analysis, common, datasets
from src.analysis.generation_inputs import generation_input_table_schema as table_schema
from src.analysis.presentation import analysis_display_labels as display_labels

from . import evaluation_dataframe as dataframe
from . import evaluation_session
from . import evaluation_transient_metrics as metrics

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from .evaluation_tables import SteadyTable
    from .evaluation_transient_session import TransientEvaluationSession

GROUPS: Final = ("Material", "Kinetics", "Operation", "Bed", "Inlet")
QUANTITIES: Final = {"error": "normalized group-macro RMSE [-]", "hours": "absolute error of the time to target [h]"}  # by case column
PARTNER_MISSING: Final = "partner missing or without a finite value"
TWIN_INVALID: Final = "twin without a finite value"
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


def transient_cases(session: TransientEvaluationSession, frame_name: str) -> pd.DataFrame:
    """Return the columns of :func:`steady_cases` and ``hours`` for the complete rollouts of a drying frame, as its case rows hold them."""
    table = session.case_dataframe(modes=("autonomous_full",))
    rows = table.loc[(table["frame"] == frame_name) & (table["requested_horizon"] == "full") & (table["scope"] == "cumulative")]
    names = {metrics.NORMALIZED_DRYING_GROUP_MACRO_RMSE: "error", "target_time_error_mae": "hours", "unavailable_reason": "reason"}
    dataset = session.canonical_frames[frame_name].metadata.artifact_provenance["dataset"]
    return _case_rows(dataset, rows[["case_id", *names]].rename(columns=names))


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
        Evaluated ID-test and parameter-OOD cases by case ID with the column ``quantity`` and the ``reason`` of a missing ``error``.
    quantity : str
        Column to compare, one of ``QUANTITIES``.

    Returns
    -------
    pandas.DataFrame
        One row per twin: ``material_family``, ``group`` and display name of the ``moved_quantity``, the display names of
        ``twin`` and ``partner``, ``twin_error`` and ``partner_error``, their ``difference`` (twin minus partner) and
        ``reason``, empty for a pair, else why there is none and, for the primary error, what the evaluation recorded.

    """
    entries = {entry["package_case_id"]: entry for entry in manifest["source_case_identities"]}
    places = {case: tuple(entry["source"][key] for key in ("source_name", "material_family", "case_id")) for case, entry in entries.items()}
    partners = {places[case]: case for case in manifest["case_partition"]["id_test"]}
    twin_errors, partner_errors = moved[quantity].astype(float), tested[quantity].astype(float)
    rows = []
    for case in manifest["case_partition"]["parameter_ood"]:
        (source, material, name), twin = places[case], entries[case]["design"]["twin"]
        partner = partners.get((source, material, twin["base_case_id"]))
        own, base = twin_errors.get(case, math.nan), partner_errors.get(partner, math.nan)
        checks = {PARTNER_MISSING: not math.isfinite(base), "twin not evaluated": case not in moved.index, TWIN_INVALID: not math.isfinite(own)}
        reason = next((text for text, failed in checks.items() if failed), "")
        recorded = tested["reason"].get(partner) if reason == PARTNER_MISSING else moved["reason"].get(case)
        if quantity == "error" and isinstance(recorded, str):  # it is the reason of the missing error, not of a missing time
            reason += f": {display_labels.token_display_label(recorded)}"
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
