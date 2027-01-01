"""Protect the numerics and structure of the training, study and break-even plots.

Responsibilities:
  - Check validation positions on the epoch axis, the selected-checkpoint star and the line where the rollout part begins
  - Check that both training-curve axes are log only over a positive decade
  - Check the study counts per outcome group and the best-so-far step line
  - Check the break-even pairing and n* against hand values, including «never», with n* kept on its side of the integer before
    its first cheaper case and each clock in three significant digits under its own symbol and unit

Design principles:
  - Inputs are tiny synthetic records; expected numbers are computed by hand in the tests

This module does NOT:
  - Read run directories or study files; the run-discovery tests cover the readers
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.text import Text

from src.analysis.evaluation import evaluation_run_discovery as discovery
from src.analysis.evaluation.evaluation_plot import evaluation_plot_series as series
from src.analysis.evaluation.evaluation_plot import evaluation_plot_training as training
from src.analysis.ui import analysis_ui_figure_layout as figure_layout


@pytest.fixture(autouse=True)
def _close_figures() -> Any:
    """Close every figure a test opened."""
    yield
    plt.close("all")


def _values(array_like: Any) -> np.ndarray:
    """Return matplotlib's ``ArrayLike`` artist data as a float array."""
    return np.asarray(array_like, dtype=float)


def _history(name: str, *, rollout_start: float | None = None, last_eligible: float = 1.0) -> discovery.TrainingHistory:
    """Return a two-epoch history of 10 steps per epoch, validated mid epoch 2 (the best) and at its end (eligible as given)."""
    return discovery.TrainingHistory(
        run_name=name,
        model_family="fno",
        rollout_start=rollout_start,
        objective_id="rmse",
        objective_direction="minimize",
        selected_point=10,
        epochs=({"epoch": 1.0, "global_step": 10.0, "train/loss_total": 1.0}, {"epoch": 2.0, "global_step": 20.0, "train/loss_total": 0.5}),
        validations=(
            {"epoch": 2.0, "global_step": 14.0, "validation/point": 10.0, "validation/eligible": 1.0, "id/rmse": 0.2},
            {"epoch": 2.0, "global_step": 20.0, "validation/point": 20.0, "validation/eligible": last_eligible, "id/rmse": 0.3},
        ),
    )


def test_validations_sit_at_their_epoch_share() -> None:
    """A validation 4 of 10 steps into epoch 2 sits at 1.4; one at the epoch end at 2."""
    np.testing.assert_allclose(training.validation_positions(_history("run")), [1.4, 2.0])


def test_training_curves_mark_the_selected_checkpoint_and_the_rollout_part_and_refuse_no_history() -> None:
    """The star sits at the selected point; a line in the run's colour marks where its rollout part begins, on both panels and only there."""
    histories = {"Normal": _history("normal"), "Rollout": _history("rollout", rollout_start=1.5)}
    figure = training.plot_training_curves(histories)

    loss_axis, objective_axis = figure.axes[:2]
    stars = [line for line in objective_axis.get_lines() if line.get_marker() == "*"]
    assert [(float(_values(line.get_xdata())[0]), float(_values(line.get_ydata())[0])) for line in stars] == [(1.4, 0.2), (1.4, 0.2)]
    normal_loss, rollout_loss = (line for line in loss_axis.get_lines() if line.get_gid() != figure_layout.REFERENCE_GID)
    assert normal_loss.get_color() != rollout_loss.get_color()  # two runs, as in the evaluation views
    for axis in (loss_axis, objective_axis):
        (switch,) = [line for line in axis.get_lines() if line.get_gid() == figure_layout.REFERENCE_GID]
        assert (list(_values(switch.get_xdata())), switch.get_color()) == ([1.5, 1.5], rollout_loss.get_color())
    assert objective_axis.get_ylabel().startswith("RMSE [-]\n")  # the shared metric label with its unit, not the raw id

    with pytest.raises(ValueError, match="No training history"):
        training.plot_training_curves({})


def test_training_curves_take_the_evaluation_colour_and_line_style_of_each_run() -> None:
    """Given comparison styles, two runs take the styles the evaluation views give them; a missing label is refused."""
    histories = {"First": _history("first"), "Second": _history("second")}
    styles = series.resolve_styles([training._entity(label, family, label) for label, family in (("First", "fno"), ("Second", "pi-fno"))])
    figure = training.plot_training_curves(histories, styles=styles)

    drawn = [(line.get_color(), line.get_linestyle()) for line in figure.axes[0].get_lines()]
    assert drawn == [(styles[label].color, styles[label].linestyle) for label in histories]
    with pytest.raises(ValueError, match="lack the histories"):
        training.plot_training_curves(histories, styles=series.SeriesStyles({"First": styles["First"]}))


@pytest.mark.parametrize(
    ("values", "scale"),
    [((2.0e-5, 1.5e-5), "linear"), ((1.0e-4, 1.0e-5), "log"), ((2.0e-5, 0.0), "linear")],
    ids=["below a decade", "exactly a decade", "zero"],
)
def test_both_training_curve_axes_take_one_decade_rule(values: tuple[float, float], scale: str) -> None:
    """The loss and the validation axis are log only over a positive decade or more."""
    first, second = values
    history = replace(
        _history("run"),
        epochs=({"epoch": 1.0, "global_step": 10.0, "train/loss_total": first}, {"epoch": 2.0, "global_step": 20.0, "train/loss_total": second}),
        validations=(
            {"epoch": 2.0, "global_step": 14.0, "validation/point": 10.0, "validation/eligible": 1.0, "id/rmse": first},
            {"epoch": 2.0, "global_step": 20.0, "validation/point": 20.0, "validation/eligible": 1.0, "id/rmse": second},
        ),
    )
    figure = training.plot_training_curves({"run": history})

    assert [axis.get_yscale() for axis in figure.axes[:2]] == [scale, scale]


def test_a_break_even_note_keeps_each_crossing_on_its_side_of_the_integer_and_the_clocks_three_digits() -> None:
    """Crossings at 9.96 and 10.0 read apart, each with its own first cheaper case; each clock keeps its symbol, unit and trailing zeros."""
    near, exact = (
        training.break_even_cost(
            _entity(label, family),
            comsol_case_seconds={"a": 2.0},
            surrogate_case_seconds={"a": 1.0},
            training_seconds=seconds,
            train_cases=cases,
            clocks="",
        )
        for label, family, seconds, cases in (("Near", "fno", 1.96, 4), ("Exact", "uno", 0.0, 5))  # n* = (8 + 1.96) / 1 and (10 + 0) / 1
    )
    note = " ".join(" ".join(text.get_text() for text in training.plot_break_even([near, exact]).findobj(Text)).split())

    crossings = re.findall(r"\$n\^\*\$ = ([^\s,;]+)\D*?\bfrom case (\d+)(?![.\d])", note)  # each whole n* and the first case cheaper from it
    assert crossings == [("9.96", "10"), ("10.0", "11")]
    clocks = re.findall(r"\$t_\\mathrm\{([cs])\}\$ = (\S+) ([^\s,;)]+)", note)  # each clock symbol with its whole number and whole unit
    assert sorted(clocks) == [("c", "2.00", "s")] * 2 + [("s", "1.00", "s")] * 2  # t_c and t_s of both panels, trailing zeros kept


def test_training_curves_draw_only_eligible_validations_and_count_the_others() -> None:
    """A finite objective at an ineligible validation is unbound evidence: it gets no point and the note counts it."""
    figure = training.plot_training_curves({"run": _history("run", last_eligible=0.0)})

    (curve,) = [line for line in figure.axes[1].get_lines() if line.get_marker() == "o"]
    np.testing.assert_allclose(_values(curve.get_xdata()), [1.4])
    assert any("1 ineligible validation" in text.get_text() for text in figure.findobj(Text))


def _summary(trials: list[tuple[int, str, float | None, float | None]]) -> discovery.StudySummary:
    """Return a study summary whose counts are the trials' statuses."""
    counts: dict[str, int] = {}
    for _number, status, _value, _best in trials:
        counts[status] = counts.get(status, 0) + 1
    return discovery.StudySummary("study", counts, tuple(discovery.StudyTrial(*trial) for trial in trials), 0.49)


def test_study_counts_group_outcomes_and_the_step_line_follows_the_best_so_far() -> None:
    """An end without a value and one that is repeated are groups of their own, a trial that still runs stays apart."""
    summary = _summary(
        [
            (0, "scored", 0.9, None),
            (1, "scored", 0.5, 0.5),
            (2, "no_room", None, 0.5),
            (3, "killed", None, 0.5),
            (4, "scored", 0.4, 0.4),
            (5, "diverged", None, 0.4),
            (6, "running", None, 0.4),
        ]
    )
    grouped, other = training.study_counts(summary)
    assert grouped == {"Scored": 3, "Without a value": 2, "Repeated": 1}
    assert other == {"running": 1}

    figure = training.plot_study_curve(summary)
    (step,) = figure.axes[0].get_lines()
    np.testing.assert_allclose(_values(step.get_ydata()), [0.5, 0.5, 0.5, 0.4, 0.4, 0.4])
    assert sum(len(_values(collection.get_offsets())) for collection in figure.axes[0].collections) == 3  # trials with a value


def _entity(label: str, family: str) -> series.SeriesEntity:
    """Return the series entity of one model run."""
    return series.SeriesEntity(label=label, family=family, physics_enabled=False, role="id", materials=(), run_key=label)


def test_break_even_pairs_cases_and_matches_the_hand_value() -> None:
    """t_c and t_s are paired means; n* = (t_c x train + C_train) / (t_c - t_s); a slower surrogate never breaks even."""
    cost = training.break_even_cost(
        _entity("FNO", "fno"),
        comsol_case_seconds={"a": 100.0, "b": 140.0, "c": 500.0},
        surrogate_case_seconds={"a": 1.0, "b": 3.0, "d": 9.0},
        training_seconds=3600.0,
        train_cases=10,
        clocks="test clocks",
    )
    assert (cost.paired_cases, cost.unpaired_cases) == (2, 2)
    assert (cost.comsol_seconds, cost.surrogate_seconds) == (120.0, 2.0)
    assert math.isclose(cost.break_even_cases or math.nan, (120.0 * 10 + 3600.0) / (120.0 - 2.0))

    slow = training.break_even_cost(
        _entity("U-NO", "uno"),
        comsol_case_seconds={"a": 1.0},
        surrogate_case_seconds={"a": 1.0},
        training_seconds=0.0,
        train_cases=1,
        clocks="test clocks",
    )
    assert slow.break_even_cases is None

    figure = training.plot_break_even([cost, slow])
    panels = [axis for axis in figure.axes if axis.lines]
    assert len(panels) == 2
    note = " ".join(" ".join(text.get_text() for text in figure.findobj(Text)).split())
    assert "1.00 h" in note  # the 3600 s of training
    assert "10 train cases" in note
    (marker,) = [line for line in panels[0].get_lines() if line.get_linestyle() == ":"]
    assert math.isclose(float(_values(marker.get_xdata())[0]), cost.break_even_cases or math.nan)

    with pytest.raises(ValueError, match="both a COMSOL and a surrogate"):
        training.break_even_cost(
            _entity("FNO", "fno"), comsol_case_seconds={"a": 1.0}, surrogate_case_seconds={"b": 1.0}, training_seconds=0.0, train_cases=1, clocks=""
        )
