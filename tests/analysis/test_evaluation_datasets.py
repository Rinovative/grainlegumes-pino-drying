"""Protect the (material, role) dataset path of steady, comparison, and transient evaluation.

Responsibilities:
  - Check that a cut frame recomputes the objective of the artifact contract on its rows, and that a pooled choice is one cut per
    material whose pooled value is the equal-weight mean of the materials' objectives
  - Check role and material admission: unavailable materials, refused roles, and case-matched comparison cuts
  - Check that transient inventories take the declared case role and resolve choices to frames and cases
  - Check that a session builds each cut and summary once, refuses a changed payload when it is next opened, a table it does
    not bind and every use once closed
  - Check that a cut records its own membership and aggregate and keeps the provenance of its source

Design principles:
  - The expected objective is computed by hand from per-case errors, so a row-weighted pooled value fails
  - Frames are small synthetic steady tables built from the real case statistics and metric columns

This module does NOT:
  - Load artifacts from disk or draw any view
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import torch
from support.steady_evaluation import steady_frame

from src import analysis, domain, learning
from src.analysis.evaluation import evaluation_dataframe as dataframe
from src.analysis.evaluation import evaluation_datasets as datasets
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract
from src.analysis.evaluation import evaluation_session
from src.analysis.evaluation import evaluation_transient_session as transient_session
from src.analysis.evaluation.evaluation_plot import evaluation_plot_series as series
from src.analysis.presentation import dataset_selection as selection

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.analysis.evaluation.evaluation_tables import SteadyTable

_TASK = domain.tasks.steady_flow.STEADY_FLOW
_SCALES = dict.fromkeys(_TASK.output_names, 1.0)
_FLOORS = {field: _TASK.reference_floor(field) for field in _TASK.output_names}
_SPACING = (0.25, 0.5)
_REFERENCE = np.linspace(1.0, 2.0, len(_TASK.output_names) * 6 * 7).reshape(len(_TASK.output_names), 6, 7)
_PRESSURE_WEIGHT = 0.5  # Two output groups weigh equally; the velocity group has no error here.
_tables = analysis.presentation.tables


def _source_index(case_id: str) -> int:
    """Give every case id one fixed source index, so models that share a case share its saved source membership."""
    return int.from_bytes(case_id.encode(), "big")


def _frame(cases: Sequence[tuple[str, str, float]], *, split_role: str = "eval") -> SteadyTable:
    """Build one steady role table; every case has a constant pressure error and an exact velocity."""
    contracts = analysis.artifacts.contracts
    rows: list[dict[str, object]] = []
    for case_id, material, error in cases:
        prediction = _REFERENCE.copy()
        prediction[0] += error
        sums = learning.metrics.metrics.field_statistics(
            torch.from_numpy(prediction[None]),
            torch.from_numpy(_REFERENCE[None]),
            grid_spacing=_SPACING,
        )[0]
        row: dict[str, object] = {
            "simulation_case_id": case_id,
            "material_family": material,
            "source_index": _source_index(case_id),
            "npz_path": f"{case_id}.npz",  # names the case in the role's prediction validity
            "prediction_validity": json.dumps(validity_contract.build_field_prediction_validity(prediction, channels=_TASK.output_names)),
        }
        for index, field in enumerate(_TASK.output_names):
            row.update(zip(contracts.case_statistic_columns(field), sums[index].tolist(), strict=True))
        row.update(
            contracts.case_metric_values(
                sums, fields=_TASK.output_names, output_groups=_TASK.output_groups, train_scales=_SCALES, reference_floors=_FLOORS
            )
        )
        rows.append(row)
    frame = pd.DataFrame(rows)
    groups = contracts.output_group_payload(_TASK.output_groups)
    aggregate = contracts.aggregate_normalized_group_macro_rmse(frame, output_groups=groups, train_scales=_SCALES, reference_floors=_FLOORS)
    cut_selection = {
        "effective_ordered_source_indices_sha256": contracts.ordered_indices_sha256(frame["source_index"].tolist()),
        "effective_case_count": len(frame),
    }
    provenance = {
        "evaluator": {"output_groups": groups},
        "split_role": split_role,
        "selection": cut_selection,
        "producer": {"analysis_sha256": "0" * 64},
    }
    metadata = analysis.evaluation.tables.SteadyEvaluationMetadata(
        task_id=_TASK.id,
        output_fields=_TASK.output_names,
        output_units=tuple(field.unit for field in _TASK.outputs),
        provenance_complete=True,
        artifact_provenance=_tables.snapshot_document(provenance),
        train_scales=MappingProxyType(dict(_SCALES)),
        reference_floors=MappingProxyType(dict(_FLOORS)),
        dataset_role=split_role,
        normalized_group_macro_rmse=_tables.snapshot_document(aggregate),
    )
    return _tables.AnalysisTable(frame, metadata)


def _objective(frame: SteadyTable) -> float:
    return (frame.metadata.normalized_group_macro_rmse or {})["value"]


def test_steady_inventory_reads_the_role_from_the_split_and_the_materials_from_the_rows() -> None:
    frames = {"id": _frame([("a", "lentil", 1.0), ("b", "chickpea", 1.0)]), "ood": _frame([("c", "lentil", 1.0)], split_role="parameter_ood")}

    inventory = datasets.steady_inventory(frames)

    assert inventory.poolable
    assert [(item.key, item.label) for item in inventory.items] == [
        (("chickpea", "id"), "Chickpea, ID"),
        (("lentil", "id"), "Lentil, ID"),
        (("lentil", "parameter_ood"), "Lentil, Parameter OOD"),
    ]
    with pytest.raises(ValueError, match="one frame per role"):
        datasets.steady_inventory({"first": frames["id"], "second": frames["id"]})
    bare = _tables.AnalysisTable(
        pd.DataFrame({"simulation_case_id": ["a"], "material_family": ["lentil"]}), replace(frames["id"].metadata, dataset_role=None)
    )
    with pytest.raises(ValueError, match="explicit split role"):
        datasets.steady_inventory({"bare": bare})
    cuts = selection.resolve_choices(inventory, [("lentil", "id")], pooled=False)
    with pytest.raises(ValueError, match="one frame per role"):
        datasets.steady_frames({"first": frames["id"], "second": frames["id"]}, cuts)


def test_steady_cuts_union_to_the_rows_keep_run_attributes_and_leave_the_source_untouched() -> None:
    frame = _frame([("a", "lentil", 1.0), ("b", "chickpea", 3.0), ("c", "chickpea", 3.0), ("d", "kidney_bean", 2.0)])
    objective_before = _objective(frame)
    choices = selection.resolve_choices(
        datasets.steady_inventory({"id": frame}), [("lentil", "id"), ("chickpea", "id"), ("kidney_bean", "id")], pooled=False
    )

    cuts = datasets.steady_frames({"id": frame}, choices)

    assert list(cuts) == ["Chickpea, ID", "Kidney bean, ID", "Lentil, ID"]
    assert sum(len(cut.rows) for cut in cuts.values()) == len(frame.rows)
    assert set(pd.concat(cut.rows for cut in cuts.values())["simulation_case_id"]) == set(frame.rows["simulation_case_id"])
    for cut in cuts.values():
        assert cut.metadata.source_artifact_provenance == frame.metadata.artifact_provenance
        assert cut.metadata.train_scales == frame.metadata.train_scales
    assert _objective(frame) == objective_before


def test_a_pooled_choice_is_one_cut_per_material_and_its_value_the_mean_of_their_objectives() -> None:
    # One lentil case with error 1 and three chickpea cases with error 3: the row-weighted mean square is 7, the artifact objective
    # of the whole frame sqrt((1 + 9) / 2), and only the mean of the per-material values weights both materials equally: (1 + 3) / 2.
    frame = _frame([("l1", "lentil", 1.0), ("c1", "chickpea", 3.0), ("c2", "chickpea", 3.0), ("c3", "chickpea", 3.0)])
    inventory = datasets.steady_inventory({"id": frame})

    pooled = datasets.steady_frames({"id": frame}, selection.resolve_choices(inventory, [item.key for item in inventory.items], pooled=True))

    assert list(pooled) == ["Chickpea, ID", "Lentil, ID"]  # no cut holds the rows of both materials
    assert [set(cut.rows["material_family"]) for cut in pooled.values()] == [{"chickpea"}, {"lentil"}]
    assert set(pooled.labels.values()) == {("ID, all materials", "")}  # one series of one dataset panel and one model
    pooled_value, per_material = series.material_mean(list(pooled), lambda key: [_objective(pooled[key])])
    np.testing.assert_allclose(per_material[:, 0], [_PRESSURE_WEIGHT * 3.0, _PRESSURE_WEIGHT * 1.0])
    assert pooled_value[0] == pytest.approx(_PRESSURE_WEIGHT * 2.0)
    assert pooled_value[0] != pytest.approx(_PRESSURE_WEIGHT * math.sqrt(7.0))
    assert pooled_value[0] != pytest.approx(_objective(frame))


def test_steady_cut_of_an_unknown_role_or_material_or_an_unavailable_choice_is_refused() -> None:
    frame = _frame([("a", "lentil", 1.0)])
    inventory = datasets.steady_inventory(
        {"id": frame}, unavailable=[(selection.DatasetItem(("rapeseed", "id"), "rapeseed", "id", "rapeseed, ID"), "fehlt")]
    )
    unavailable = selection.resolve_choices(inventory, [("rapeseed", "id")], pooled=False)
    ood_lentil = selection.DatasetItem(("lentil", "material_ood"), "lentil", "material_ood", "x")
    other_role = [selection.DatasetChoice("material_ood", (ood_lentil,), True, "x")]
    other_material = [selection.DatasetChoice("id", (selection.DatasetItem(("rapeseed", "id"), "rapeseed", "id", "r"),), True, "y")]

    for choices, match in ((unavailable, "unavailable"), (other_role, "holds role"), (other_material, "holds no cases")):
        with pytest.raises(ValueError, match=match):
            datasets.steady_frames({"id": frame}, choices)


def test_comparison_inventory_keeps_unshared_materials_and_refused_roles_visible_with_reasons() -> None:
    run_a = _frame([("l1", "lentil", 1.0), ("c1", "chickpea", 1.0), ("p1", "field_pea", 1.0)])
    run_b = _frame([("l1", "lentil", 2.0), ("k1", "kidney_bean", 2.0), ("p2", "field_pea", 2.0)])

    inventory = datasets.comparison_inventory({"id": {"run a": run_a, "run b": run_b}}, refused={"parameter_ood": "Rolle ist nicht verfügbar"})

    assert [item.label for item in inventory.items] == ["Lentil, ID"]
    reasons = {item.label: reason for item, reason in inventory.unavailable}
    assert reasons["Chickpea, ID"] == "no shared cases in run b"
    assert reasons["Kidney bean, ID"] == "no shared cases in run a"
    assert reasons["Field pea, ID"] == "no shared cases in run a, run b"  # both hold it, but no case is shared
    assert reasons["Parameter OOD"] == "Rolle ist nicht verfügbar"
    with pytest.raises(ValueError, match="both refused and loaded"):
        datasets.comparison_inventory({"id": {"run a": run_a}}, refused={"id": "x"})
    with pytest.raises(ValueError, match="was given for role"):
        datasets.comparison_inventory({"material_ood": {"run a": run_a}}, refused={})


def test_comparison_cut_keeps_the_shared_cases_per_material_and_recomputes_each_objective() -> None:
    run_a = _frame([("l1", "lentil", 1.0), ("l2", "lentil", 3.0), ("c1", "chickpea", 5.0), ("c2", "chickpea", 7.0)])
    run_b = _frame([("l2", "lentil", 3.0), ("l3", "lentil", 9.0), ("c1", "chickpea", 5.0), ("c3", "chickpea", 1.0)])
    frames_by_model = {"run a": run_a, "run b": run_b}
    inventory = datasets.comparison_inventory({"id": frames_by_model}, refused={})
    pooled = selection.resolve_choices(inventory, [item.key for item in inventory.items], pooled=True)

    cuts = datasets.comparison_frames(frames_by_model, pooled[0])

    assert list(cuts) == [f"{model} · {material}, ID" for model in ("run a", "run b") for material in ("Chickpea", "Lentil")]
    assert dict(cuts.labels) == {key: (pooled[0].label, key.split(" · ")[0]) for key in cuts}
    for key, cut in cuts.items():
        assert list(cut.rows["simulation_case_id"]) == (["c1"] if "Chickpea" in key else ["l2"])
        assert _objective(cut) == pytest.approx(_PRESSURE_WEIGHT * (5.0 if "Chickpea" in key else 3.0))
    lentil = selection.resolve_choices(inventory, [("lentil", "id")], pooled=False)[0]  # a single dataset: a frame per model, keyed by it alone
    assert dict(datasets.comparison_frames(frames_by_model, lentil).labels) == {run: (lentil.label, run) for run in frames_by_model}
    with pytest.raises(ValueError, match="at least one model"):
        datasets.comparison_frames({}, pooled[0])


def test_cuts_carry_their_effective_membership_to_the_comparison_admission_and_keep_the_source_provenance() -> None:
    run_a = _frame([("l1", "lentil", 1.0), ("l2", "lentil", 3.0), ("c1", "chickpea", 5.0)])
    run_b = _frame([("l2", "lentil", 3.0), ("l3", "lentil", 9.0), ("c1", "chickpea", 5.0)])
    frames_by_model = {"run a": run_a, "run b": run_b}
    inventory = datasets.comparison_inventory({"id": frames_by_model}, refused={})
    pooled = selection.resolve_choices(inventory, [item.key for item in inventory.items], pooled=True)
    with pytest.raises(dataframe.ComparisonCompatibilityError):  # the original memberships differ
        dataframe.validate_comparison(frames_by_model, verify_grid=False)

    cuts = datasets.comparison_frames(frames_by_model, pooled[0])

    dataframe.validate_comparison(cuts, verify_grid=False)
    for key, cut in cuts.items():
        material = "chickpea" if "Chickpea" in key else "lentil"
        provenance = cut.metadata.artifact_provenance or {}
        assert cut.metadata.source_artifact_provenance == frames_by_model[cuts.labels[key][1]].metadata.artifact_provenance
        assert provenance["selection"]["effective_case_count"] == len(cut.rows) == 1
        assert provenance["selection"]["material_families"] == [material]


def _two_material_frame(tmp_path: Path) -> SteadyTable:
    """Return the steady fixture table with its second case moved to a second material."""
    frame, _grid = steady_frame(tmp_path)
    frame.rows.loc[1, "material_family"] = "chickpea"
    return frame


def _separate_choices(frame: SteadyTable) -> tuple[selection.DatasetChoice, ...]:
    inventory = datasets.steady_inventory({"id": frame})
    return selection.resolve_choices(inventory, [item.key for item in inventory.items], pooled=False)


def _lentil(frame: SteadyTable) -> list[selection.DatasetChoice]:
    return [choice for choice in _separate_choices(frame) if choice.label == "Lentil, ID"]


def test_separate_material_cuts_of_one_live_run_are_comparable_and_draw_from_the_live_session(tmp_path: Path) -> None:
    frame = _two_material_frame(tmp_path)
    with evaluation_session.EvaluationSession({"id": frame}) as live:
        cuts = datasets.steady_frames({"id": frame}, _separate_choices(frame), session=live)

        dataframe.validate_comparison(cuts, session=live)
        for cut in cuts.values():
            assert live.full_summary(cut).sample_count == len(cut.rows) == 1
    run_a = _frame([("l1", "lentil", 1.0), ("c1", "chickpea", 1.0)])
    run_b = _frame([("l2", "lentil", 1.0), ("c1", "chickpea", 1.0)])
    lentil = {}
    for run, source in (("run a", run_a), ("run b", run_b)):
        choices = selection.resolve_choices(datasets.steady_inventory({"id": source}), [("lentil", "id")], pooled=False)
        lentil[run] = datasets.steady_frames({"id": source}, choices)["Lentil, ID"]
    with pytest.raises(dataframe.ComparisonCompatibilityError, match="membership"):  # one choice, different cases
        dataframe.validate_comparison(lentil, verify_grid=False)


def test_a_whole_frame_and_a_cut_of_one_role_are_refused_together() -> None:
    run_a = _frame([("l1", "lentil", 1.0), ("c1", "chickpea", 1.0)])
    run_b = _frame([("l1", "lentil", 2.0), ("c1", "chickpea", 2.0)])
    choices = selection.resolve_choices(datasets.steady_inventory({"id": run_b}), [("lentil", "id")], pooled=False)
    cut_b = datasets.steady_frames({"id": run_b}, choices)["Lentil, ID"]

    with pytest.raises(dataframe.ComparisonCompatibilityError, match="'eval'"):
        dataframe.validate_comparison({"run a": run_a, "run b": cut_b}, verify_grid=False)


def test_a_comparison_refuses_validation_beside_a_held_out_role() -> None:
    validation, held_out = (_frame([("l1", "lentil", 1.0)], split_role=role) for role in ("validation", "eval"))

    with pytest.raises(dataframe.ComparisonCompatibilityError, match=r"[Vv]alidation cases are never .* beside held-out cases.*eval"):
        dataframe.validate_comparison({"Validation": validation, "ID": held_out}, verify_grid=False)
    dataframe.validate_comparison({"run a": validation, "run b": validation}, verify_grid=False)


def test_a_changed_payload_is_refused_when_it_is_next_opened_while_a_cached_summary_stays(tmp_path: Path) -> None:
    """A session keeps what it built from the loaded bytes, opens no other bytes, and serves neither a foreign table nor anything once closed."""
    frame, _grid = steady_frame(tmp_path)
    with evaluation_session.EvaluationSession({"id": frame}) as live:
        summary = live.full_summary(frame)
        path = Path(str(frame.rows.iloc[0]["npz_path"]))
        path.write_bytes(path.read_bytes() + b"changed")

        assert live.full_summary(frame) is summary
        with pytest.raises(ValueError, match="payload digest changed"):
            live.load_case(frame, 0)
        with pytest.raises(ValueError, match="not bound"):
            live.full_summary(_tables.AnalysisTable(frame.rows, frame.metadata))
    with pytest.raises(evaluation_session.EvaluationSessionClosedError):
        live.full_summary(frame)


def test_a_cut_records_the_aggregate_and_the_prediction_validity_of_its_own_rows(tmp_path: Path) -> None:
    frame = _two_material_frame(tmp_path)

    cut = datasets.steady_frames({"id": frame}, _lentil(frame))["Lentil, ID"]

    provenance = cut.metadata.artifact_provenance or {}
    assert provenance["aggregate"] == cut.metadata.normalized_group_macro_rmse != frame.metadata.normalized_group_macro_rmse
    assert provenance["evaluation"] == {"prediction_validity": validity_contract.table_role_prediction_validity(cut.rows)}
    assert provenance["evaluation"]["prediction_validity"]["case_count"] == len(cut.rows) == 1
    assert cut.metadata.completed_run_summary == frame.metadata.completed_run_summary  # the run stays the source's


def test_a_live_session_builds_each_cut_once_names_it_per_call_and_redraws_reuse_its_summary(tmp_path: Path) -> None:
    frame = _two_material_frame(tmp_path)
    lentil = _lentil(frame)
    with evaluation_session.EvaluationSession({"id": frame}) as live:
        first = datasets.steady_frames({"id": frame}, lentil, model="run a", session=live)
        summary = live.full_summary(first["Lentil, ID"])
        assert summary.sample_count == 1

        second = datasets.steady_frames({"id": frame}, lentil, model="run b", session=live)

        assert second["Lentil, ID"] is first["Lentil, ID"]
        assert live.full_summary(second["Lentil, ID"]) is summary
        assert [drawn.labels["Lentil, ID"] for drawn in (first, second)] == [("Lentil, ID", "run a"), ("Lentil, ID", "run b")]
        every_material = live.cut(frame, [True] * len(frame.rows))  # same membership as its source, still a cut of its own
        assert every_material is not frame
        assert live.full_summary(every_material).sample_count == len(frame.rows)


def _entry(frame_name: str, case_id: str, material: str, artifact_role: str, assigned: str | None) -> transient_session.TransientCaseInventoryEntry:
    return transient_session.TransientCaseInventoryEntry(
        frame_name=frame_name,
        case_id=case_id,
        case_label=case_id,
        material_family=material,
        dataset_role=artifact_role,  # type: ignore[arg-type]
        dataset_name="dataset",
        source_dataset_ids=("dataset",),
        membership_digests=(),
        artifact_root=Path("artifact"),
        artifact_identity_sha256="0" * 64,
        dataset_identity={},
        evaluation_assignment=None if assigned is None else {"role": assigned},
    )


def test_transient_inventory_takes_the_declared_case_role_and_resolves_choices_to_frames_and_cases() -> None:
    entries = (
        _entry("ID", "c1", "lentil", "id", None),
        _entry("ID", "c2", "chickpea", "id", "id"),
        _entry("OOD", "c3", "lentil", "material_ood", "parameter_ood"),
        _entry("OOD", "c4", "lentil", "material_ood", "parameter_ood"),
    )
    session = SimpleNamespace(case_inventory=lambda: entries)

    inventory = datasets.transient_inventory(session, refused={"material_ood": "Rolle ist nicht verfügbar"})  # type: ignore[arg-type]

    assert not inventory.poolable
    assert [item.key for item in inventory.items] == [("chickpea", "id"), ("lentil", "id"), ("lentil", "parameter_ood")]
    assert [(item.label, reason) for item, reason in inventory.unavailable] == [("Material OOD", "Rolle ist nicht verfügbar")]
    choices = selection.resolve_choices(inventory, [("lentil", "parameter_ood"), ("lentil", "id")], pooled=False)

    contexts = datasets.transient_contexts(session, choices)  # type: ignore[arg-type]

    # A context's label captions the aggregate maps and scoped rollouts: the display material and the declared role, one unit.
    assert [(context.label, context.frame_names, context.case_ids) for context in contexts] == [
        ("Lentil, ID", ("ID",), ("c1",)),
        ("Lentil, Parameter OOD", ("OOD",), ("c3", "c4")),
    ]
    with pytest.raises(ValueError, match="unavailable"):
        datasets.transient_contexts(session, selection.resolve_choices(inventory, [("", "material_ood")], pooled=False))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="both refused and loaded"):
        datasets.transient_inventory(session, refused={"id": "Rolle ist nicht verfügbar"})  # type: ignore[arg-type]
