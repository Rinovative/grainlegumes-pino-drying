"""Protect consolidated completion and target-attainment presentation semantics.

Responsibilities:
  - Check completion denominators, omissions, case details, and censoring classification
  - Check that completion records enter only through the validator Evaluation uses
  - Check the spatial map scale semantic a field gets (diverging only for a quantity signed by meaning)

Design principles:
  - Eligible cases define each dataset's denominator without changing raw evidence

This module does NOT:
  - Determine solver stopping policy or generate completion evidence
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import domain
from src.analysis.eda import eda_tables
from src.analysis.eda import eda_transient as transient
from src.analysis.eda.plots import eda_plot_transient as plots
from src.datasets.contracts import dataset_contracts_transient as contract


def _case_row(*, reached: bool, position: int) -> dict[str, object]:
    """Return one minimal valid transient semantic row; a reached case crosses 0.05 at 23.75 h and stops at 24 h."""
    state_names = tuple(field.name for field in contract.TRANSIENT_STEP_CONTRACT.dynamic_state)
    states = {name: np.full((2, 2, 2), position + index + 1.0, dtype=np.float32) for index, name in enumerate(state_names)}
    final_wet_fraction = 0.04 if reached else min(0.98, 0.70 + 0.02 * position)
    stop = 24.0 if reached else 168.0
    return {
        "state_trajectories": states,
        "static_fields": {
            "x": np.asarray([[0.0, 1.0], [0.0, 1.0]]),
            "y": np.asarray([[0.0, 0.0], [1.0, 1.0]]),
        },
        "boundary_intervals": {},
        "scalar_conditioning": {},
        "time": {
            "regular_state_hours": np.asarray((0.0, 168.0)),
            "stored_interval_hours": 168.0,
            "configured_horizon_hours": 168.0,
            "classification_tolerance_hours": 1.0e-9,
        },
        "exact_stop": None,
        "meta": {
            "material_family": "lentil",
            "dataset_role": "training",
            "case_family": "id",
        },
        "completion": {
            "target_reached": reached,
            "right_censored": not reached,
            "physical_duration_hours": stop,
            "time_to_target_hours": 23.75 if reached else None,
            "stop_offset_hours": 0.25 if reached else None,
            "wet_fraction_series": {"time_hours": np.asarray((0.0, stop)), "f_wet_dm": np.asarray((1.0, final_wet_fraction))},
            "final_wet_fraction": final_wet_fraction,
            "target_wet_fraction_limit": 0.05,
            "physical_duration_availability": "available",
            "target_wet_fraction_limit_availability": "available",
            "final_bulk_moisture_wb": 0.10 if reached else 0.28,
            "target_moisture_wb": 0.12,
        },
        "runtime": {
            "stationary_airflow_solver_seconds": 2.0,
            "transient_drying_solver_seconds": 7.0,
            "scientific_solver_seconds": 9.0,
            "comsol_process_seconds": 12.0,
            "queue_wait_seconds": 1.0,
            "licence_wait_seconds": 0.5,
            "generation_compute_end_to_end_seconds": 13.0,
            "complete_execution_seconds": 14.0,
        },
    }


def _frame(
    outcomes: tuple[bool, ...],
    *,
    total: int | None = None,
    failed: int = 0,
    exclusions: dict[str, int] | None = None,
) -> eda_tables.EDATable:
    """Build one small validated table with explicit discovery accounting."""
    rows = [_case_row(reached=reached, position=position) for position, reached in enumerate(outcomes)]
    columns = (
        "state_trajectories",
        "static_fields",
        "boundary_intervals",
        "scalar_conditioning",
        "time",
        "exact_stop",
        "meta",
        "completion",
        "runtime",
    )
    frame = pd.DataFrame(
        rows,
        columns=columns,
        index=pd.Index(
            [f"case_{position + 1:04d}" for position in range(len(rows))],
            name="sample_id",
        ),
    )
    task = domain.tasks.registry.get_task("transient_drying")
    metadata = eda_tables.EDAMetadata(
        task_id=task.id,
        task_contract_digest=task.contract_digest,
        field_names=(),
        field_units={},
        field_representations={},
        total_discovered_case_count=len(rows) if total is None else total,
        failed_case_count=failed,
        incomplete_case_count=0,
        exclusion_reasons=dict(exclusions or {}),
        case_accounting_scope="test_owned_discovery",
    )
    return eda_tables.EDATable(frame, metadata)


@pytest.mark.parametrize(
    ("field", "unit", "values", "semantic"),
    [
        ("Kxx", "-", (-7.4, -6.9), "LINEAR_SEQUENTIAL"),  # log10 permeability channel: negative, but not signed by meaning
        ("p", "Pa", (0.0, 600.0), "LINEAR_POSITIVE"),
        ("Kxx", "m^2", (1.0e-11, 2.0e-11), "LOG_POSITIVE"),
        ("Kxy", "m^2", (1.0e-12, 2.0e-12), "LINEAR_SIGNED"),
        ("delta_T", "K", (1.0, 2.0), "LINEAR_SIGNED"),
        ("u", "m/s", (0.1, 0.2), "LINEAR_SIGNED"),  # centred visual semantic
    ],
)
def test_a_map_scale_is_diverging_only_for_a_quantity_signed_by_meaning(field: str, unit: str, values: tuple[float, float], semantic: str) -> None:
    scale = plots.spatial_field_scale(field, unit, "physical", np.asarray(values))
    assert scale.semantic.name == semantic


def test_outcomes_use_eligible_denominator_and_report_omissions_separately() -> None:
    """Each dataset has its own denominator of evaluable cases; what is left out counts apart, never as an outcome."""
    lentil = _frame((True, True, True, False), total=6, failed=1, exclusions={"invalid_or_corrupt": 1})
    analysis = transient.completion_target_analysis({"Lentil · Natural": lentil, "Chickpea · Parameter Ood": _frame((True, False))})
    rows, other = (group for _name, group in analysis.outcomes.groupby("dataset", sort=False))
    assert tuple(rows["outcome"]) == ("Reached target", "Right-censored")
    assert rows["eligible_case_count"].eq(4).all()
    np.testing.assert_allclose(rows["percentage"], (75.0, 25.0))
    assert tuple(rows["count"]) == (3, 1)
    assert other["eligible_case_count"].eq(2).all()
    np.testing.assert_allclose(other["percentage"], (50.0, 50.0))
    omission = analysis.omissions.iloc[0]
    assert omission["omitted_case_count"] == 2
    assert omission["omission_reasons"] == {
        "invalid_or_corrupt": 1,
        "failed_simulation": 1,
    }


def test_a_completion_record_the_evaluation_validator_refuses_is_omitted_from_the_denominator() -> None:
    """A record whose time to target misses the crossing of its own series is no outcome; the empty denominator has no percentage."""
    frame = _frame((True,))
    completion = frame.rows.loc["case_0001", "completion"]
    assert isinstance(completion, dict)
    completion |= {"time_to_target_hours": 22.75, "stop_offset_hours": 1.25}

    analysis = transient.completion_target_analysis({"Lentil · Natural": frame})
    assert analysis.outcomes["eligible_case_count"].eq(0).all()
    assert analysis.outcomes["count"].eq(0).all()
    assert analysis.outcomes["percentage"].isna().all()
    omission = analysis.omissions.iloc[0]
    assert omission["omitted_case_count"] == 1
    assert omission["omission_reasons"] == {"invalid_completion_evidence": 1}


def test_cases_keep_authoritative_moisture_wet_fraction_gap_and_runtimes() -> None:
    """Retain exact direct quantities and the validated signed derived gap of every selected eligible case."""
    frames = {"Lentil · Natural": _frame((True, False)), "Chickpea · Parameter OOD": _frame((False,))}
    cases = transient.completion_target_analysis(frames).cases
    assert cases["dataset"].tolist() == ["Lentil · Natural"] * 2 + ["Chickpea · Parameter OOD"]
    wet = cases.iloc[1]
    assert wet["final_wet_fraction"] > 0.5
    assert wet["target_wet_fraction_limit"] == pytest.approx(0.05)
    assert wet["final_target_gap"] == pytest.approx(wet["final_wet_fraction"] - wet["target_wet_fraction_limit"])
    assert wet["final_bulk_moisture_wb"] == pytest.approx(0.28)
    assert wet["target_moisture_wb"] == pytest.approx(0.12)
    assert wet["comsol_process_seconds"] == pytest.approx(12.0)
    assert wet["complete_execution_seconds"] == pytest.approx(14.0)


def test_batches_of_one_material_share_a_color_and_every_row_names_its_dataset() -> None:
    """Bars of one material share its color and differ by the hatch of their batch; the one legend belongs to the figure."""
    frames = {label: _frame((True, False)) for label in ("A", "B")}
    styles = plots.batch_styles({"A": "chickpea", "B": "chickpea"}, roles={"A": "id", "B": "material_ood"})
    figure = plots.plot_completion_target_analysis(datasets=frames, styles=styles)
    try:
        outcome, times, _moisture, wet = figure.axes[:4]
        bars = outcome.patches
        assert len({bar.get_facecolor() for bar in bars}) == 1
        assert len({bar.get_hatch() for bar in bars}) == len(frames)  # the bar analogue of the line style
        labels = list(frames)
        assert [tick.get_text() for tick in times.get_yticklabels()] == labels
        assert [tick.get_text() for tick in wet.get_xticklabels()] == labels
        assert len(figure.legends) == 1
    finally:
        plt.close(figure)


def test_right_censored_case_is_classified_and_plotted() -> None:
    """Classify a horizon stop without target attainment and still build the figure."""
    frame = _frame((False,))
    time = frame.rows.loc["case_0001", "time"]
    completion = frame.rows.loc["case_0001", "completion"]
    assert isinstance(time, dict)
    assert isinstance(completion, dict)
    time["regular_state_hours"] = np.asarray((0.0, 85.0))
    time["stored_interval_hours"] = 85.0
    completion["physical_duration_hours"] = 85.0
    completion["final_wet_fraction"] = 0.7
    completion["wet_fraction_series"] = {"time_hours": np.asarray((0.0, 85.0)), "f_wet_dm": np.asarray((1.0, 0.7))}

    analysis = transient.completion_target_analysis({"Drying · Lentil · ID": frame})
    figure = plots.plot_completion_target_analysis(
        datasets={"Drying · Lentil · ID": frame}, styles=plots.batch_styles({"Drying · Lentil · ID": None})
    )
    plt.close(figure)

    assert analysis.cases.iloc[0]["terminal_time_kind"] == "right_censoring_time"
