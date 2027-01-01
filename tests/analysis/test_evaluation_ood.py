"""Protect the comparison of parameter-OOD twins with their ID-test partners.

Responsibilities:
  - Check that pairs come from the Dataset manifest and the ID-test role alone, that every twin without a usable pair is counted
    with its reason, and the numbers of a group with and without pairs
  - Check the table of a network and the solver per unit: shares, paired differences, twins that never dry and the design's distance
  - Check that every eligible OOD unit of both profiles belongs to exactly one of the five groups
  - Check that a case without a value keeps its row and its recorded reason, also in a comparison of steps, and that a
    republished Dataset is refused
  - Check that the views show both errors of every pair, name a role that is not loaded with the reason it was refused for, and
    do not exist for validation frames

Design principles:
  - Manifests and errors are hand-made and small; only the units come from the maintained registry

This module does NOT:
  - Check the visual result of the figures or the admission of artifacts and manifests
"""

from __future__ import annotations

import json
import math
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text

from src import analysis, common, datasets, generation
from src.analysis.evaluation import evaluation_ood as ood
from src.analysis.evaluation import evaluation_panel as panel
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract
from src.analysis.evaluation import evaluation_scores as scores
from src.analysis.evaluation import evaluation_transient_session as session_module
from tests.support.steady_evaluation import edited, steady_frame
from tests.support.transient_evaluation import production_frame, sequence_record

if TYPE_CHECKING:
    from pathlib import Path

    from src.analysis.evaluation.evaluation_tables import SteadyTable


def _entry(case: str, *, material: str = "lentil", base: str | None = None, unit: str | None = None) -> dict[str, Any]:
    """Return one Source case identity; a ``unit`` makes it the twin of the Source case ``base``."""
    design = {} if unit is None else {"twin": {"base_case_id": base, "unit": unit, "tail": "high", "value": 1.0}}
    source = {"source_name": "source", "material_family": material, "case_id": case}
    return {"package_case_id": f"{material}-{case}", "source": source, "design": design}


def _manifest(*entries: dict[str, Any], id_test: tuple[str, ...], parameter_ood: tuple[str, ...]) -> dict[str, Any]:
    return {"source_case_identities": list(entries), "case_partition": {"id_test": list(id_test), "parameter_ood": list(parameter_ood)}}


def _cases(errors: dict[str, float], reasons: dict[str, str]) -> pd.DataFrame:
    """Return evaluated cases by case ID with their error and the recorded ``reasons`` of missing ones."""
    return pd.DataFrame({"error": errors, "reason": {case: reasons.get(case) for case in errors}})


def test_twins_pair_by_the_manifest_and_every_unusable_one_is_counted_with_its_reason() -> None:
    """Two materials share the Source case IDs, so the partner is looked up in the twin's material, and only among the ID-test cases."""
    twins = {"case_0011": "case_0001", "case_0012": None, "case_0013": "case_0002", "case_0014": "case_0003", "case_0015": "case_0001"}
    manifest = _manifest(
        *(_entry(f"case_000{number}") for number in (1, 2, 3)),
        _entry("case_0001", material="chickpea"),
        *(_entry(case, base=base, unit="kappa_mean") for case, base in {**twins, "case_0016": "case_0001"}.items()),
        _entry("case_0011", material="chickpea", base="case_0001", unit="E_a"),
        id_test=("lentil-case_0001", "lentil-case_0002", "lentil-case_0003", "chickpea-case_0001"),
        parameter_ood=(*(f"lentil-{case}" for case in twins), "lentil-case_0016", "chickpea-case_0011"),
    )
    tested = _cases(
        {"lentil-case_0001": 0.1, "lentil-case_0002": math.nan, "chickpea-case_0001": 0.5}, {"lentil-case_0002": "no_common_time_after_origin"}
    )
    # case_0003 has a finite value among the parameter-OOD cases alone, and the twin case_0016 was not evaluated.
    errors = {**{f"lentil-{case}": 0.4 for case in twins}, "lentil-case_0015": math.nan, "chickpea-case_0011": 0.7, "lentil-case_0003": 0.2}
    moved = _cases(errors, {"lentil-case_0015": "counterpart_missing_in_frame"})
    pairs = ood.twin_pairs(manifest, tested, moved, "error")
    shown = pairs.set_index(["material_family", "twin"])
    assert dict(shown["difference"].dropna()) == pytest.approx({("lentil", "case 11"): 0.3, ("chickpea", "case 11"): 0.2})
    assert dict(shown["reason"]) == {
        ("lentil", "case 11"): "",
        ("lentil", "case 12"): ood.PARTNER_MISSING,
        ("lentil", "case 13"): f"{ood.PARTNER_MISSING}: No common time after origin",
        ("lentil", "case 14"): ood.PARTNER_MISSING,
        ("lentil", "case 15"): f"{ood.TWIN_INVALID}: Counterpart missing in frame",
        ("lentil", "case 16"): "twin not evaluated",
        ("chickpea", "case 11"): "",
    }
    summary = ood.pair_summary(pairs).set_index(["material_family", "group"])
    counts = ["Pairs", "Twin invalid, partner valid", "Without a pair"]
    assert list(summary.loc[("lentil", "Bed"), counts]) == [1, 1, 4]
    assert list(summary.loc[("chickpea", "Kinetics"), counts]) == [1, 0, 0]
    # A missing time has the reason its case holds, whatever the error of the case, and not that of the error.
    unreached, lost = ood.TARGET_NOT_REACHED, ood.TARGET_LOST
    known = tested.assign(hours=[1.0, math.nan, math.nan], hours_reason=np.array([None, lost, unreached], dtype=object))
    own = moved.assign(hours=math.nan, hours_reason=np.array([unreached, *[None] * 3, lost, None, None], dtype=object))
    ends, late = ood.twin_pairs(manifest, known, own, "hours")["reason"].tolist(), "Prediction lost before the target"
    missing = [ood.PARTNER_MISSING, f"{ood.PARTNER_MISSING}: {late}", ood.PARTNER_MISSING]
    assert ends == [f"{unreached} by the twin", *missing, f"{ood.TWIN_INVALID}: {late}", "twin not evaluated", f"{unreached} by the partner"]
    # A lost prediction stays lost beside a reference that does not reach the target either.
    sides = {"reference_target_status": ["not_reached", "not_reached"], "predicted_target_status": ["nonfinite", "reached"]}
    assert ood._hours_reasons(pd.DataFrame(sides)).tolist() == [lost, unreached]


def _write_score(path: Path, role: str, final: dict[str, tuple[float, float | None]], materials: tuple[str, ...], **identity: Any) -> None:
    """
    Write a score of a network with the ``final`` error and drying time per case, beside a solver with 0.1 points and 10 h everywhere.

    A drying time of ``None`` is a target not reached, NaN a prediction lost before it.
    """
    rows = []
    for (case, (error, hours)), material in zip(final.items(), materials, strict=True):
        status = "not_reached" if hours is None else "nonfinite" if math.isnan(hours) else "reached"
        network = {"valid": math.isfinite(error), "mean": 1.0, "final": error if math.isfinite(error) else 9.0, "predicted_drying_time_h": hours}
        solver = {"valid": True, "mean": 0.1, "final": 0.1, "predicted_drying_time_h": 10.0}
        ends = {"reference_drying_time_h": 10.0, "reference_target_status": "reached"}
        network, solver = network | ends | {"predicted_target_status": status}, solver | ends | {"predicted_target_status": "reached"}
        sides = {f"{prefix}{key}": value for prefix, side in (("", network), ("solver_", solver)) for key, value in side.items()}
        rows.append({"case_id": case, "material": material, **sides})
    source = {"dataset_id": "data", "dataset_digest": "digest"} | identity
    scores.write_run_score(path, {"identity": {"role": role, "cases": {"datasets": [source]}}}, pd.DataFrame(rows), {})


def test_a_score_with_the_solver_gives_per_unit_both_methods_and_their_differences_to_the_partners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    One twin errs by 0.6 points more than its partner, one is invalid, one never dries and one is lost after a valid reference.

    Without the ID-test score no twin has a pair, and the one that never dries is counted all the same.
    """
    twins = [f"lentil-case_001{number}" for number in range(1, 5)]
    entries = [_entry(f"case_001{number}", base="case_0001", unit="kappa_mean") for number in range(1, 5)]
    manifest = _manifest(_entry("case_0001"), *entries, id_test=("lentil-case_0001",), parameter_ood=tuple(twins))
    monkeypatch.setattr(ood, "_manifest", lambda *_identity: manifest)
    moved = tmp_path / "data__parameter_ood__solver.json"
    final = ((0.8, 13.0), (math.nan, math.nan), (0.4, None), (0.6, math.nan))
    _write_score(moved, "parameter_ood", dict(zip(twins, final, strict=True)), ("lentil",) * 4)
    (row,) = ood.score_units(moved).to_dict("records")
    assert (row["Network: pairs [points]"], row[f"Network: {ood.TARGET_NOT_REACHED}"]) == (0, 1)
    partner = tmp_path / "data__id_test__solver.json"
    _write_score(partner, "id_test", {"lentil-case_0001": (0.2, 11.0)}, ("lentil",))
    (row,) = ood.score_units(moved).to_dict("records")
    assert (row["Cases"], row["Network: share within"], row["Network: q95 [points]"]) == (4, 0.25, math.inf)
    assert (row["Network: pairs [points]"], row["Network: twin - partner [points]"]) == (3, pytest.approx(0.4))
    assert (row["Network: pairs [h]"], row["Network: twin - partner [h]"], row[f"Network: {ood.TARGET_NOT_REACHED}"]) == (1, 2.0, 1)
    assert (row["Solver: share within"], row["Solver: pairs [points]"], row["Solver: twin - partner [points]"]) == (1.0, 4, 0.0)
    _write_score(partner, "id_test", {"lentil-case_0001": (0.2, 11.0)}, ("lentil",), dataset_digest="other")
    with pytest.raises(ValueError, match="no ID-test score"):
        ood.score_units(moved)

    plan = common.paths.get_project_root() / "configs/02_datasets/transient_drying/lentil_chickpea__ood_kidney_bean.yaml"
    distance = pd.DataFrame({"Mean": [2.0], "Mean, permeability and porosity": [1.5]}, index=["Kidney bean"])
    monkeypatch.setattr(ood.material_distance, "plan_material_distances", {plan: SimpleNamespace(summary=distance)}.__getitem__)
    foreign = tmp_path / "data__material_ood__solver.json"
    name = datasets.dataset_plan.load_dataset_plan(plan)["name"]
    _write_score(foreign, "material_ood", {"a": (0.2, 10.0), "b": (0.7, 10.0)}, ("kidney_bean",) * 2, dataset_id=name)
    (row,) = ood.score_units(foreign).to_dict("records")
    assert (row["Material"], row["Network: share within"], row["Distance to Train"]) == ("Kidney bean", 0.5, 2.0)


def test_the_summary_gives_the_median_and_the_range_and_neither_without_a_pair() -> None:
    rows = [("Inlet", 0.1, ""), ("Inlet", 0.9, ""), ("Inlet", -0.2, ""), ("Bed", math.nan, ood.PARTNER_MISSING), ("Bed", math.nan, ood.TWIN_INVALID)]
    pairs = pd.DataFrame(rows, columns=["group", "difference", "reason"]).assign(material_family="lentil")
    bed, inlet = ood.pair_summary(pairs).to_dict("records")
    assert (inlet["Pairs"], inlet["Median difference"], inlet["Smallest"], inlet["Largest"]) == (3, 0.1, -0.2, 0.9)
    assert (bed["Pairs"], bed["Twin invalid, partner valid"], bed["Without a pair"]) == (0, 1, 1)
    assert all(math.isnan(bed[name]) for name in ("Median difference", "Smallest", "Largest"))


@pytest.mark.parametrize(
    ("task", "material", "kinetics"),
    [
        ("steady_flow", set(), set()),
        ("transient_drying", {"density_calibration", "k_gr", "cp_gr_dry", "isotherm_factor"}, {"two_compartment_kinetics", "E_a"}),
    ],
)
def test_every_eligible_unit_of_a_profile_has_exactly_one_group(task: str, material: set[str], kinetics: set[str]) -> None:
    """The units are the ones the maintained plans take in turn: tails, the inlet form and the coupled records."""
    path = common.paths.get_project_root() / "configs/02_datasets" / task / "smoke.yaml"
    authored = datasets.dataset_plan.authored_campaign(datasets.dataset_plan.load_dataset_plan(path))
    campaign = generation.cases.config.load_campaign_config(path, authored_value=authored)
    batch = next(batch for batch in campaign.batches if batch.sampling_regime == "parameter_ood")
    members: dict[str, set[str]] = {group: set() for group in ood.GROUPS}
    for unit in batch.scientific_values["parameter_ood"]["eligible_units"]:
        members[ood.unit_group(unit["unit_id"])].add(unit["unit_id"])  # a sixth group would raise
    assert (members["Material"], members["Kinetics"], members["Inlet"]) == (material, kinetics, {"pressure_bc.form"})
    assert "airflow.superficial_velocity" in members["Operation"]
    assert {name.split(".")[0] for name in members["Operation"]} <= {"airflow", "weather", "heater", "dT_init"}
    assert {"kappa_mean", "bed.structure.coarse_len_rel", "porosity.texture_amp"} <= members["Bed"]
    assert ("initial_moisture.mean_db" in members["Bed"]) == (task == "transient_drying")


def test_a_quantity_that_is_no_ood_unit_has_no_group() -> None:
    with pytest.raises(ValueError, match="no OOD unit"):
        ood.unit_group("eps_bed_ref")


def test_a_dataset_published_again_since_the_evaluation_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets.packages, "load_package_manifest_evidence", lambda *_identity: {"dataset_digest": "new"})
    with pytest.raises(ValueError, match="not the one"):
        ood._manifest("steady_flow", "dataset", "old")


def test_the_steady_error_of_a_case_is_its_own_objective_and_a_nonfinite_prediction_has_a_reason_instead(tmp_path: Path) -> None:
    """The second case of the fixture doubles every field and with it the error."""
    frame, _grid = steady_frame(tmp_path)
    cases = ood.steady_cases(frame)
    assert list(cases.index) == ["case-a", "case-b"]
    assert cases["error"]["case-b"] == pytest.approx(2.0 * cases["error"]["case-a"])
    fields = frame.metadata.output_fields
    lost = validity_contract.build_field_prediction_validity(np.full((len(fields), 5, 6), np.nan), channels=fields)
    frame.rows.loc[1, "prediction_validity"] = json.dumps(lost)
    cases = ood.steady_cases(frame)
    assert list(cases["error"].isna()) == [False, True]
    assert cases["reason"]["case-b"] == "full_prediction_support_contains_nonfinite_values"


def test_the_time_to_target_has_an_error_only_where_both_sides_reach_it_and_else_the_reason(tmp_path: Path) -> None:
    """The prediction lost after the end of its reference keeps the finite error of the case."""
    reached, lost = (sequence_record("autonomous_full", "full", case_id=name) for name in ("reached", "lost"))
    for record in (reached, lost):
        record.target.update(reference_reached=True, reference_time_to_target=3.0)
    lost.target.update(predicted_available=False, predicted_reached=False, predicted_time_to_target=None)
    records = (reached, sequence_record("autonomous_full", "full", case_id="censored"), lost)
    session = session_module.TransientEvaluationSession({"ID": production_frame(records, artifact_root=str(tmp_path / "artifact"))})
    cases = ood.transient_cases(session, "ID")
    assert cases["error"].notna().all()
    assert cases["hours"]["reached"] == 2.0  # predicted after 1 h, reached after 3 h
    assert math.isnan(cases["hours"]["censored"])
    assert cases["hours_reason"].dropna().to_dict() == {"censored": ood.TARGET_NOT_REACHED, "lost": ood.TARGET_LOST}
    session.close()


def _rollout(case_id: str, step: float, hours: float) -> Any:
    """Return the full rollout of one ID case evaluated at ``step`` over ``hours``."""
    record = sequence_record("autonomous_full", "full", case_id=case_id, length=round(hours / step) + 1)
    record.dataset_role = "id"
    record.identity.update(dataset_role="id", evaluation_step={"time_step_h": step, "step_mode": "trained_step", "stored_interval_h": 1.0})
    record.physical_times = step * np.arange(len(record.physical_times))
    return record


def test_a_case_without_a_common_time_across_steps_stays_with_its_reason(tmp_path: Path) -> None:
    """The 2 h and 3 h chains of a 4 h case share only the origin, those of a 6 h case its end as well."""
    frames = {
        f"{step:g} h": production_frame((_rollout("short", step, 4.0), _rollout("long", step, 6.0)), artifact_root=str(tmp_path / f"{step:g}"))
        for step in (2.0, 3.0)
    }
    session = session_module.TransientEvaluationSession(frames)
    cases = ood.transient_cases(session, "2 h")
    assert dict(cases["error"].notna()) == {"short": False, "long": True}
    assert cases["reason"]["short"] == "no_common_time_after_origin"
    session.close()


def _steady_views(frames: dict[str, SteadyTable], *, refused: dict[str, str]) -> list[tuple[str, Any, str]]:
    """Return the out-of-distribution entries of a steady comparison panel over one run's frames by role."""
    contexts = [panel.EvaluationContext(key=role, label=role, datasets={"Run": frame}) for role, frame in frames.items()]
    with analysis.evaluation.session.EvaluationSession(frames) as live:  # the entries read the frames, not the session
        scope = panel._SteadyScope(contexts, session=live, comparison=True, refused_roles=refused)
        return panel._build_sections(scope, comparison=True)["out_of_distribution"][0]


def test_the_views_show_both_errors_of_every_pair_and_draw_its_difference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The twin of case 2 has half its error, which doubles from the first to the second case of the fixture; the other twin has no partner."""
    frame, _grid = steady_frame(tmp_path)
    names = ("case-a", "case-b", "twin-a", "twin-b")
    twins = edited(
        frame,
        lambda provenance: (provenance.update(split_role="parameter_ood"), provenance["dataset"].update(case_ids_by_source=[names[2:]])),
        dataset_role="parameter_ood",
    )
    entries = [_entry("case_0001"), _entry("case_0002"), _entry("case_0011", base="case_0002", unit="kappa_mean")]
    entries.append(_entry("case_0012", base=None, unit="pressure_bc.form"))
    entries = [{**entry, "package_case_id": name} for entry, name in zip(entries, names, strict=True)]
    monkeypatch.setattr(ood, "_manifest", lambda *_identity: _manifest(*entries, id_test=names[:2], parameter_ood=names[2:]))
    table, figure = (draw() for _title, draw, _name in _steady_views({"id": frame, "parameter_ood": twins}, refused={}))
    rows = re.findall(r"<tr>(.*?)</tr>", "".join(box.children[1].value for box in table.children), flags=re.DOTALL)
    own, base = ood.steady_cases(frame)["error"]
    shown = ["case 11", "case 2", *(f">{analysis.ui.plot_layout.significant(value)}<" for value in (own, base, own - base))]
    assert any(all(text in row for text in shown) for row in rows), rows
    assert any("case 12" in row and ood.PARTNER_MISSING in row for row in rows), rows
    assert sum(len(points.get_offsets()) for points in figure.axes[0].collections) == 1
    plt.close("all")


def test_a_panel_without_a_pair_stays_empty_and_its_twins_are_counted() -> None:
    """The errors of two runs pair, their times to target do not; a figure without any pair has no legend and does not fail."""
    paired = pd.DataFrame({"material_family": ["lentil"], "group": ["Bed"], "moved_quantity": ["Scale"], "difference": [0.1], "reason": [""]})
    lost = paired.assign(difference=math.nan, reason=ood.TWIN_INVALID)
    draw = analysis.evaluation.plots.ood.plot_twin_pairs
    figure = draw({run: {"error": paired, "hours": lost} for run in ("A", "B")})
    assert [sum(np.shape(points.get_offsets())[0] for points in axis.collections) for axis in figure.axes] == [1, 1, 0, 0]
    assert any("2 of 4" in artist.get_text() for artist in figure.artists if isinstance(artist, Text))
    assert draw({"A": {"error": lost}}).axes[0].get_legend() is None  # the key of a single panel stands inside it
    plt.close("all")


def test_a_refused_role_is_named_with_the_reason_of_the_workflow(tmp_path: Path) -> None:
    """Both panels pass the reason on; the fixtures' Datasets are not published, so a view that opened a manifest would fail."""
    refused = {"parameter_ood": "not ready in B"}
    frame, _grid = steady_frame(tmp_path)
    records = (sequence_record("autonomous_full", "full"),)
    session = session_module.TransientEvaluationSession({"Run": production_frame(records, artifact_root=str(tmp_path / "artifact"))})
    transient = panel._build_transient_sections(
        session=session,
        comparison=True,
        selection_state=None,
        training_histories=dict,
        refused_roles=refused,
    )["out_of_distribution"][0]
    messages = [draw().value for _title, draw, _name in (*_steady_views({"id": frame}, refused=refused), *transient)]
    assert len(messages) == 4
    assert all("Parameter OOD" in message and "not ready in B" in message for message in messages), messages
    session.close()


def test_a_role_that_is_not_loaded_is_named_without_opening_a_frame_and_validation_has_no_view() -> None:
    def build(_frame: None) -> pd.DataFrame:
        pytest.fail("a view opened a frame")

    entries = ood.view_entries("steady_flow", {"parameter_ood": {"Run": None}}, build, refused={})
    assert ["for ID." in draw().value for _title, draw, _name in entries] == [True, True]
    assert ood.view_entries("steady_flow", {"validation": {"Run": None}}, build, refused={}) == []
