"""Justify every value set before the first training: one decision table per task from the measured component checks.

Responsibilities:
  - State every line of the plan with its value per task, kind, range, reason and the training step that checks it
  - Name every threshold once and apply it in exactly one rule
  - Set the measured number, what its rule selects and whether that survives leaving out a single case beside the planned value
  - State the same for settings the code fixes, with what follows where the rule finds another option

Design principles:
  - A fixed value holds for every run; a prior is a start value with a range that a training step confirms or moves
  - The planned value never changes with the measurement: a rule that selects something else is shown and makes the row provisional
  - A change is recommended only for a measured alternative that passes the rule, at every model step that is compared
  - A rule reads the medians over the cases of a table with one row per case, so that it can be repeated without each single case
  - A number without a finite value supports no choice, and a diagnosis informs without supporting or contradicting the plan
  - A planned model step without a transition is named as such and leaves its row open; no rule passes over it
  - Values that depend on the wall treatment stay provisional unless the Dataset has the slip wall

This module does NOT:
  - Measure anything, change a configuration, or persist results

Notes:
  Status: ``confirmed`` (fixed, and its rule or derivation agrees), ``provisional`` (a prior with a measurement, a rule that
  disagrees or can choose nothing, or a value that waits for the slip wall), ``set by training, step Sx`` (no check on reference
  fields can decide it).
  Fourier check: how well the modes of one layer represent the targets directly. It is no limit of the network, whose skip
  connections carry and whose nonlinearities create higher frequencies, so its two rows leave the choice to training.

"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, cast

import numpy as np
import pandas as pd

from . import component_checks_drying as drying
from . import component_checks_solvers as solvers
from . import component_checks_spectral as spectral

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

# Crop at which the derivative backends of the flow are compared.
FC_CROP: Final = 2
# A crop suffices when the floor of its term is at most this share of the response to the 1 % error.
CROP_SHARE_MAX: Final = 0.01
# A larger crop or padding that lowers the number by less than this share has no further effect.
NO_EFFECT_RELATIVE: Final = 0.10
# Modes represent a target directly when they miss at most this share of its variation; information, no criterion of the plan.
MODES_ERROR_MAX: Final = 0.01
STRIDE_FLOOR_MAX: Final = 1e-3
# A physics term whose floor exceeds its response to the 1 % error cannot see that error.
TERM_SHARE_MAX: Final = 1.0
# The start hours in which fewer cases than this have a transition are named beside what the rule selects.
CASES_MIN: Final = 3
# An input variant is worth its change only if it lowers the surrogate's w_surf error by at least this share.
INPUT_GAIN_MIN: Final = 0.10
PRESSURE_SHARE_MAX: Final = 0.02
GRAIN_WATER_SHARE_MIN: Final = 0.10
# A longer step may lose this share of the change over the step and of the drying time, the size of the 1 % error above.
STEP_LOSS_MAX: Final = 0.01
MIRROR_DIFFERENCE_MAX: Final = 1e-5
# Air along the wall at half the bed's mean speed slips; a wall velocity below the smaller share is none, through the wall as along it.
WALL_SLIP_MIN: Final = 0.5
WALL_ZERO_MAX: Final = 1e-3

# Whether the recorded template has a slip wall, None when that is unknown, and the air along and through the wall over the bed's mean.
Walls = tuple[bool | None, float, float]
CONFIRMED: Final = "confirmed"
PROVISIONAL: Final = "provisional"
OPEN: Final = "set by training, step"
_PADDING: Final = 0.05
_MODES: Final = {"steady": "64 x 64", "drying": "40 x 64"}
_STEADY_CROP: Final = 0
_LONGEST_STEP_H: Final = 4.0


class PlanRow(NamedTuple):
    """
    Hold one line of the plan.

    A task without the line has None as its value; a line that no training checks has an empty step; a line whose reason needs
    an equation or more than a few words has it in the derivations.
    """

    name: str
    kind: str
    steady: str | None
    drying: str | None
    allowed: str = "-"
    step: str = ""
    reason: str = ""


_PLAN: Final = (
    PlanRow("Wall in COMSOL", "fixed", "slip, no air through it", "slip, no air through it"),
    PlanRow("Mirror left and right", "fixed", "on", "on"),
    PlanRow("Inputs and outputs", "fixed", "p, u, v and p_in divided by the mean inlet pressure P", None),
    PlanRow("Isotherm inputs", "fixed", None, "w_eq, dw_eq/dT, dw_eq/dphi instead of A, B, C"),
    PlanRow("Scaling of the material scalars", "fixed", None, "standardised in the space of the draw"),
    PlanRow("Derivative in the physics loss", "fixed", "finite differences", "finite differences", "Fourier rejected"),
    PlanRow("Interior crop of the physics loss", "fixed", str(_STEADY_CROP), str(drying.MAINTAINED.crop), "0 to 4 checked"),
    PlanRow("Time scheme of the physics loss", "fixed", None, drying.MAINTAINED.time_scheme, "-", "", "Backward Euler is first order in time."),
    PlanRow("Start of the physics loss", "fixed", None, f"{drying.PHYSICS_START_H:g} h", "-", "", "Worst weighted term of the step from each hour."),
    PlanRow("Terms of the physics loss", "fixed", None, "without vapour and total water", "-", "", "Total water is the sum of the water terms."),
    PlanRow("Grain water", "fixed", None, "per volume", "dry basis rejected", "", "Surrogate fitted on one material and tested on the other."),
    PlanRow("Network output", "fixed", "field", None, "-", "", "The steady flow has no earlier state to change from."),
    PlanRow("Network output", "fixed", None, "change per step", "-", "S3", "Zero then means that nothing changes; short runs test the state."),
    PlanRow("Spatial stride", "fixed", None, "1 (full grid)", "-", "", "Error of the interpolation back to the full grid, worst state and time."),
    PlanRow("Optimizer, precision, seeds", "fixed", "AdamW, float32, 9/19/29", "AdamW, float32, 9/19/29", "-", "", "The same for every run."),
    PlanRow("Domain padding", "prior", f"{_PADDING:g}", f"{_PADDING:g}", "0 to 0.1", "S3"),
    PlanRow("Fourier modes, along x across", "prior", _MODES["steady"], None, "48 to 128", "S3 and S6"),
    PlanRow("Fourier modes, along x across", "prior", None, _MODES["drying"], "20 x 32 to 60 x 96", "S3 and S6"),
    PlanRow("Width", "prior", "32", "32", "16, 24, 32, 48", "S3 and S6", "16 costs half of 24; 64 fills 91 to 92 % of the memory."),
    PlanRow("Layers", "prior", "7", None, "5 or 7", "S3 and S6", "Tested apart from the coarsening in the U, 1/2, 1/4 or 1/8."),
    PlanRow("Layers", "prior", None, "7", "5 or 7", "S6", "Tested apart from the coarsening in the U, 1/2, 1/4 or 1/8."),
    PlanRow("Update size", "prior", "16 cases", None, "2 to 32", "S3 and S6", "Smaller is noisy, larger leaves few updates per epoch."),
    PlanRow("Update size", "prior", None, "16 transitions", "2 to 32; RNO 1 to 16 trajectories", "S3 and S6", "Small is noisy, large is slow."),
    PlanRow("Learning rate", "prior", "5e-4", "5e-4", "1e-4 to 1e-2", "S3 and S6", "Value of the demo; a test before S1 shows where it diverges."),
    PlanRow("Weight decay", "prior", "1e-4", "1e-4", "1e-5 to 1e-3", "S3", "From practically off to ten times the usual value."),
    PlanRow("Physics weights", "prior", "calibrated on Train", "calibrated on Train", "factor 0.01 to 100", "S6", "From off to above the data."),
    PlanRow("Pressure field as input", "prior", None, "left out", "with or without", "S3"),
    PlanRow("Distance to equilibrium", "prior", None, "given", "with or without", "S3", "It drives the exchange; a network could also form it."),
    PlanRow("Kinetics", "prior", None, "as drawn", "raw or rates", "S3", "The rates are f r and (1 - f) r_is r instead of r, r_is and f."),
    PlanRow("Lower limit of the grain water", "prior", None, "none", "without or with", "S3", "It acts only on wrong rollouts and adds water there."),
    PlanRow("Noise on the start state", "prior", None, "as large as the one-step error", "without or with; if it wins 0.5 and 2 times", "S3"),
    PlanRow("Model step", "prior", None, "1 h", "1, 2, 4 h, single and mixed", "S3", "A step sees only start, end and mean of the inlet."),
    PlanRow("Rollout horizon", "prior", None, "growing from 2 to 32 h", "8, 16, 32 h", "S4", "32 h fill up to 85 % of the memory, longest case."),
    PlanRow("Memory window", "prior", None, "32 h", "4, 8, 16, 32, 64 h; RNO and U-RNO", "S6", "The slowest exchange in the grain takes 16 to 24 h."),
)
_FOURIER: Final = "Diagnosis, no limit of the network: skip connections and nonlinearities can carry and create higher frequencies."
_DERIVATIONS: Final = {
    "Wall in COMSOL": "The no-slip layer is far thinner than a cell. A tight slip wall moved the drying time of four COMSOL cases by at most 0.03 h.",
    "Mirror left and right": "Under x -> L_x - x with u -> -u and K_xy -> -K_xy every term of the equations keeps its value and both side walls "
    "are alike, so a mirrored case is a new exact case. Checked with the classical solver.",
    "Inputs and outputs": "-grad p + div tau - mu K^-1 u = 0 is linear and every other boundary value is zero, so (p, u, v) = P (p*, u*, v*) "
    "with starred fields that do not depend on P: one scale fewer to learn, exact at any P.",
    "Isotherm inputs": "A, B and C act only through w_eq = rho_bd 0.01 (A + B (T - 273.15)) (phi / (1 - phi))^C in m_evap = f r (w_surf - w_eq). "
    "They are fixed per material, so Train shows one point per material, while its states cover the range of w_eq.",
    "Scaling of the material scalars": "z = (g(s) - mean g) / std g over Train with g(s) = ln s for r_surf_0, r_int_surf, k_gr and cp_gr_dry and "
    "g(s) = ln(s / (1 - s)) for f_surf and g(s) = s for E_a. The draw is uniform in g(s), so z fills its Train range evenly.",
    "Derivative in the physics loss": "fd: finite differences, fc: Fourier continuation. The lower floor leaves more of an error visible.",
    "Interior crop of the physics loss": "Cells left out along every edge, where derivatives are one-sided and a no-slip layer is not resolved.",
    "Domain padding": f"Without it the modes bridge the jump between the edges. {_FOURIER}",
    "Fourier modes, along x across": f"The bed is 1.2 m wide and 0.75 m high, so equal counts resolve it more coarsely across. {_FOURIER}",
    "Pressure field as input": "The equations see p only in p_ref + p, in X_v = phi p_sat / (p_ref + p) and in rho_g. The density is nearly "
    "proportional to (p_ref + p) / T, as the vapour lowers it by an amount that does not depend on p, so the relative effect of p is about "
    "p / p_ref, an approximation and no strict bound; the physics loss keeps p.",
    "Noise on the start state": "The error is that of the trained network on Train; more noise would exceed the change over a step.",
}
_WALL_ROWS: Final = ("Wall in COMSOL", "Interior crop of the physics loss", "Domain padding", "Fourier modes, along x across")
# Name of the wall by whether the air slips along it, None when nothing proves either, and what the rows that depend on it add.
_WALLS: Final[dict[bool | None, tuple[str, str]]] = {
    True: ("slip wall", ""),
    False: ("former no-slip wall", " This Dataset has the former no-slip wall; the value for the slip wall comes with the new demo."),
    None: ("unresolved wall", " The wall of this Dataset is unresolved; the value belongs to the slip wall."),
}


class Evidence(NamedTuple):
    """Hold the measured number, its threshold and whether the rule supports the planned value; None when the number cannot tell."""

    measured: str
    threshold: str = "-"
    holds: bool | None = True


def select_smallest(values: pd.Series, negligible: float = 0.0) -> Any:
    """Return the smallest option whose value is negligible or no longer lowered noticeably by any other tested option."""
    return values.index[values <= max(negligible, float(values.min()) * (1.0 + NO_EFFECT_RELATIVE))].min()


def select_first(values: pd.Series, limit: float) -> Any:
    """Return the first option in table order whose value stays within the limit, or None."""
    return next(iter(values.index[values <= limit]), None)


def select_start(share: pd.Series) -> Any:
    """Return the first start hour from which no later one leaves the limit of a visible term, or None."""
    return select_first(share[::-1].cummax()[::-1], TERM_SHARE_MAX)


def select_longest(loss: pd.Series) -> Any:
    """Return the longest model step up to which every step was measured and stays within the loss limit, or None."""
    return next(iter(loss.index[np.logical_and.accumulate(loss <= STEP_LOSS_MAX)][::-1]), None)


def select_terms(share: pd.Series) -> str | None:
    """Return the names of the visible terms, or None."""
    return ", ".join(sorted(share.index[share <= TERM_SHARE_MAX])) or None


def select_form(share: pd.Series) -> Any:
    """Return the form of the boundary term, that of the loss first, that sees the error and stays near the lowest at every step, or None."""
    forms = pd.DataFrame({form: share.xs(form, level="form") for form in drying.BOUNDARY_FORMS})
    seen = forms.where(forms <= TERM_SHARE_MAX)
    near = seen.le(seen.min(axis=1) * (1.0 + NO_EFFECT_RELATIVE), axis=0).all()
    return next(iter(near.index[near]), None)


# Every rule reads the medians over the cases; the text beside it is its threshold in the table.
_CUTOFF: Final = f"; directions below {spectral.BASIS_CUTOFF:g} of the largest singular value left out"
_NEAR: Final = f"within {NO_EFFECT_RELATIVE:.0%} of the lowest"
_PADDING_RULE: Final = (select_smallest, f"smallest {_NEAR}{_CUTOFF}")
_MODES_RULE: Final = (partial(select_first, limit=MODES_ERROR_MAX), f"fewest with <= {MODES_ERROR_MAX:.2%}{_CUTOFF}")
_CROP_RULE: Final = (partial(select_smallest, negligible=CROP_SHARE_MAX), f"smallest with <= {CROP_SHARE_MAX:g} or {_NEAR}")
_LOWER_RULE: Final = (pd.Series.idxmin, "the lower one")
_START_RULE: Final = (select_start, f"first hour from which every measured median stays <= {TERM_SHARE_MAX:g}")
_BY_HOUR: Final = f"hours with a case above {TERM_SHARE_MAX:g}, median floor over response of the worst weighted term (cases above it of those there)"
_TERM_RULE: Final = (select_terms, f"weighed if <= {TERM_SHARE_MAX:g}")
_STEP_RULE: Final = (select_longest, f"longest step up to which both losses stay <= {STEP_LOSS_MAX:.0%}")
# Named where only the start hours other than full ones miss the limit of the inlet; the row chooses neither. The numbers are of one training.
_WAYS_OUT: Final = (
    "either full hours alone as start states (24 December 2026, small U-NO, two seeds: no disadvantage, field error 0.29 against 0.32) "
    "or one more inlet value per step"
)
_SIMPLE_RULE: Final = (lambda values: select_first(values, float(values.min()) * (1.0 + NO_EFFECT_RELATIVE)), f"first {_NEAR}")
_VISIBLE_RULE: Final = (partial(select_first, limit=TERM_SHARE_MAX), f"first with <= {TERM_SHARE_MAX:g}")
_FORM_RULE: Final = (select_form, f"first {_NEAR} of those <= {TERM_SHARE_MAX:g}, at every step")
_WHOLE_RULE: Final = (
    lambda share: "eight equal parts" if (share <= TERM_SHARE_MAX).all() else None,
    f"whole term <= {TERM_SHARE_MAX:g} at every step",
)


def _named(option: Any) -> str:
    """Return an option as the tables write it."""
    return "none" if option is None else option if isinstance(option, str) else f"{option:g}"


def _ranged(table: pd.DataFrame, form: str) -> str:
    """Return the median over the cases and its range for every option of a case by option table as text, or that no case has a number."""
    columns = table.agg(["median", "min", "max"]).items()
    spans = {key: [f"{value:{form}}" for value in part] if part.notna().all() else None for key, part in columns}
    return ", ".join(f"{_named(key)}: " + (f"{span[0]} ({span[1]} to {span[2]})" if span else "not measured") for key, span in spans.items())


def _part(table: pd.DataFrame, key: Any, level: Any) -> pd.DataFrame:
    """Return the columns with one key on the given levels, without these levels."""
    return cast("pd.DataFrame", table.xs(key, axis=1, level=level))


def _choice(measured: str, table: pd.DataFrame, rule: tuple[Callable[[pd.Series], Any], str], *planned: Any) -> Evidence:
    """
    Return the evidence of a rule on the medians of a case by option table; ``planned`` holds the picks that support the plan.

    Without ``planned`` the pick is information only. A rule that finds nothing, as it does without a finite median, neither supports
    nor contradicts the plan. The rule is repeated without each single case, and a pick that then changes is marked as sensitive.
    """
    select, threshold = rule
    medians = [table.median(), *(table.drop(index=case).median() for case in table.index if len(table) > 1)]
    chosen, *others = (select(values) if np.isfinite(values).any() else None for values in medians)
    changed = " or ".join(sorted(map(_named, {*others} - {chosen})))
    note = f"; sensitive: {changed} without one of the cases" if changed else ""
    if not planned:
        return Evidence(f"{measured}; smallest setting that meets the threshold, for information: {_named(chosen)}{note}", threshold, None)
    found = "nothing can be chosen" if chosen is None else f"rule gives {_named(chosen)}"
    return Evidence(f"{measured}; {found}{note}", threshold, None if chosen is None else chosen in planned)


def _start_evidence(measured: str, starts: pd.DataFrame) -> Evidence:
    """
    Return the evidence of the first hour of the physics loss from a case by start hour table of the worst share.

    The text gives every hour in which a case exceeds the limit, with the median and how many of the cases that have a transition there do. A
    case has transitions in every hour up to its last one, so the hours on few cases are the late ones. No hour at all is no evidence.
    """
    table = pd.DataFrame({"median": starts.median(), "above": (starts > TERM_SHARE_MAX).sum(), "cases": starts.count()})
    hours = [f"hour {row.Index:g}: {row.median:.3g} ({row.above} of {row.cases})" for row in table[table["above"] > 0].itertuples()]
    few = table.index[table["cases"] < CASES_MIN]
    text = ", ".join(hours) or f"none, largest median {table['median'].max():.2g}"
    text += f"; from hour {few[0]:g} on fewer than {CASES_MIN} cases" if few.size else ""
    return _choice(f"{measured}: {text if len(table) else 'no transition'}", starts, _START_RULE, drying.PHYSICS_START_H)


def _bounded(measured: str, value: float, limit: float, *, least: bool = False) -> Evidence:
    """Return the evidence of a value that has to stay at most, or with ``least`` at least, at its limit."""
    return Evidence(measured, f"{'>=' if least else '<='} {limit:g}", value >= limit if least else value <= limit)


def _variant_evidence(overview: pd.DataFrame, variant: str, *, planned: bool) -> Evidence:
    """Return the evidence of one input variant; ``planned`` states whether the plan adopts it."""
    mean, low, high = overview[["mean", "min", "max"]].to_dict("index")[variant, "w_surf"].values()
    limit = 1.0 - INPUT_GAIN_MIN
    note = "; sensitive: the draws lie on both sides" if low <= limit < high else ""
    text = f"surrogate w_surf error x {mean:.2f} ({low:.2f} to {high:.2f}); rule: {'adopt' if mean <= limit else 'leave out'}{note}"
    return Evidence(text, f"adopt if <= {limit:g}", (mean <= limit) == planned)


def _shared_evidence(task: str, approximation: pd.DataFrame, solver: pd.DataFrame, walls: Walls) -> dict[str, Evidence]:
    """Return the evidence both tasks have in common, each from the task's own measurement."""
    mirror, modes, (recorded, along, through) = float(solver["mirror"].max(skipna=False)), _MODES[task], walls
    paddings, pairs = _part(approximation, modes, "modes"), _part(approximation, _PADDING, "padding")
    # Without the recorded template only air that stands still along the wall proves the no-slip layer; air too slow for slip proves neither.
    slips, stands = along >= WALL_SLIP_MIN and through <= WALL_ZERO_MAX, along <= WALL_ZERO_MAX
    slip = recorded if recorded is not None else bool(slips) if slips or stands else None
    wall = f"{_WALLS[slip][0]} by {'its velocities' if recorded is None else 'the recorded template'}; "
    wall += f"at the wall nodes |v| is {along:.2g} and |u|, through the wall, {through:.2g} of the bed's mean |v|"
    by_padding = f"error of the direct spectral approximation with {modes} modes by padding {_ranged(paddings, '.3%')}"
    by_modes = f"error of the direct spectral approximation at padding {_PADDING:g} by modes {_ranged(pairs, '.3%')}"
    return {
        "Wall in COMSOL": Evidence(wall, f"recorded template, else along >= {WALL_SLIP_MIN:g} and through <= {WALL_ZERO_MAX:g}", slip),
        "Mirror left and right": _bounded(f"largest relative difference {mirror:.1e}", mirror, MIRROR_DIFFERENCE_MAX),
        "Optimizer, precision, seeds": Evidence("decided"),
        "Domain padding": _choice(by_padding, paddings, _PADDING_RULE),
        "Fourier modes, along x across": _choice(by_modes, pairs, _MODES_RULE),
    }


def _table(task: Literal["steady", "drying"], evidence: dict[str, Evidence]) -> pd.DataFrame:
    """Join the planned rows of a task with their evidence; a row without evidence is derived, or open if a training step checks it."""
    rows, slip = [], evidence["Wall in COMSOL"].holds
    for row in _PLAN:
        value = getattr(row, task)
        if value is None:
            continue
        measured, threshold, support = evidence.get(row.name, Evidence("needs training", holds=None) if row.step else Evidence("derived"))
        # Medians and maxima make this a NumPy value, which no identity check recognises.
        holds, note = None if support is None else bool(support), _WALLS[slip][1] if row.name in _WALL_ROWS else ""
        measured += "; differs from the plan" if holds is False else ""
        reason = (row.reason or _DERIVATIONS[row.name]) + (f" To be confirmed or moved in {row.step}." if row.step and holds is not None else "")
        agreed = CONFIRMED if row.kind == "fixed" and holds and not note else PROVISIONAL
        status = f"{OPEN} {row.step}" if holds is None and row.step else agreed
        rows.append((row.name, row.kind, value, row.allowed, measured, threshold, reason + note, status))
    return pd.DataFrame(rows, columns=["name", "kind", "value", "range", "measured", "threshold", "reason", "status"]).set_index("name")


def steady_decisions(*, shares: pd.DataFrame, approximation: pd.DataFrame, solver: pd.DataFrame, walls: Walls) -> pd.DataFrame:
    """
    Return the decision table of the steady flow.

    Parameters
    ----------
    shares : pandas.DataFrame
        :func:`component_checks_steady.crop_shares` of both backends.
    approximation : pandas.DataFrame
        :func:`component_checks_spectral.approximation_errors` of the outputs.
    solver : pandas.DataFrame
        :func:`component_checks_solvers.flow_solver_errors`.
    walls : Walls
        :func:`component_checks_sources.recorded_slip` of the cases' templates and
        :func:`component_checks_steady.wall_velocity_shares` of the outputs.

    Returns
    -------
    pandas.DataFrame
        Index ``name``; columns ``kind``, ``value``, ``range``, ``measured``, ``threshold``, ``reason`` and ``status``.

    """
    crops, backends = _part(shares, "fd", "backend"), _part(shares, FC_CROP, "crop")
    evidence = {
        **_shared_evidence("steady", approximation, solver, walls),
        "Derivative in the physics loss": _choice(
            f"momentum floor over response at crop {FC_CROP} {_ranged(backends, '.2g')}", backends, _LOWER_RULE, "fd"
        ),
        "Interior crop of the physics loss": _choice(
            f"momentum floor over response by crop {_ranged(crops, '.2g')}", crops, _CROP_RULE, _STEADY_CROP
        ),
    }
    return _table("steady", evidence)


def _drying_loss_evidence(physics: pd.DataFrame) -> dict[str, Evidence]:
    """Return the evidence of derivative, crop, time scheme, start and terms of the drying physics loss from its term floors."""
    shares, plan = drying.case_shares(physics), drying.MAINTAINED

    def worst(level: str, names: list[str]) -> pd.DataFrame:
        """Return per case the largest share of the named terms for both options of one setting."""
        other = [field for field in plan._fields if field != level]
        table = _part(shares, tuple(getattr(plan, field) for field in other), other)
        return table.loc[:, table.columns.get_level_values("term").isin(names)].T.groupby(level=level).max().T

    crops = _part(shares, (plan.backend, plan.time_scheme, "heat"), ("backend", "time_scheme", "term"))
    terms = _part(shares, tuple(plan), plan._fields)
    backends, schemes = worst("backend", list(terms.columns)), worst("time_scheme", list(drying.WEIGHTED_TERMS))
    text = "floor over response"
    return {
        "Derivative in the physics loss": _choice(f"largest {text} {_ranged(backends, '.3g')}", backends, _LOWER_RULE, plan.backend),
        "Interior crop of the physics loss": _choice(f"heat {text} by crop {_ranged(crops, '.2g')}", crops, _CROP_RULE, plan.crop),
        "Time scheme of the physics loss": _choice(f"largest weighted {text} {_ranged(schemes, '.2g')}", schemes, _LOWER_RULE, plan.time_scheme),
        "Start of the physics loss": _start_evidence(_BY_HOUR, drying.start_shares(physics)),
        "Terms of the physics loss": _choice(f"{text} {_ranged(terms, '.2g')}", terms, _TERM_RULE, ", ".join(sorted(drying.WEIGHTED_TERMS))),
    }


def _step_evidence(inlet: pd.DataFrame, ranges: pd.DataFrame) -> Evidence:
    """Return the evidence of the model step from what longer steps lose of the inlet and of the drying time."""
    # A step that no case has or can rebuild keeps its empty column, so that no longer one is chosen past it.
    lost = inlet.pivot_table(index="case", columns="step_h", values="loss", aggfunc="max").reindex(columns=drying.MODEL_STEPS_H)
    read = ranges.filter(like="drying_time_loss_").set_axis(list(drying.MODEL_STEPS_H), axis=1)
    longer = [step for step in drying.MODEL_STEPS_H if step >= _LONGEST_STEP_H]
    left_out = int((~inlet["rebuilt"]).sum())
    note = f"; {left_out} of {len(inlet)} steps left out, as no physical inlet of the assumed shape has their three numbers" if left_out else ""
    text = f"change over a step missed by start, end and mean of the inlet at the worst start, by step in h {_ranged(lost, '.2%')}"
    # Full and other start hours are compared by a quantile, as the worst of the many others lies above that of the few full ones by chance alone.
    tails: dict[Any, float] = solvers.inlet_loss_overview(inlet)["90 %"].dropna().to_dict()
    kinds = ", ".join(f"{tail:.2%} ({step_h:g} h, {start})" for (step_h, start), tail in tails.items())
    first = _choice(f"{text}; 90 % of the steps stay below {kinds}{note}", lost, _STEP_RULE, *longer)
    between = [f"{step_h:g}" for step_h in lost if tails.get((step_h, "other"), 0.0) > STEP_LOSS_MAX >= tails.get((step_h, "full hour"), np.inf)]
    ways = f"; at {' and '.join(between)} h only the other start hours miss the limit in over a tenth of the steps: {_WAYS_OUT}" if between else ""
    second = _choice(f"Error of the drying time from steps ending with the case, by step in h {_ranged(read, '.2%')}", read, _STEP_RULE, *longer)
    change = float(ranges.filter(like="change_ratio_").median().max())
    text = f"{first.measured}{ways}. {second.measured}. For information, the change over two model steps is {change:.2f} x that over one"
    missed = any(table[step_h].isna().all() for table in (lost, read) for step_h in drying.LOSS_STEPS_H)
    return Evidence(text, first.threshold, None if missed else first.holds and second.holds)


def transient_decisions(
    *,
    physics: pd.DataFrame,
    approximation: pd.DataFrame,
    variants: pd.DataFrame,
    ranges: pd.DataFrame,
    inlet: pd.DataFrame,
    stride: pd.DataFrame,
    solver: pd.DataFrame,
    walls: Walls,
) -> pd.DataFrame:
    """
    Return the decision table of the transient drying.

    Parameters
    ----------
    physics : pandas.DataFrame
        :func:`component_checks_drying.physics_term_floors` of every case at the maintained model step.
    approximation : pandas.DataFrame
        :func:`component_checks_spectral.approximation_errors` of the increments.
    variants : pandas.DataFrame
        :func:`component_checks_drying.input_variant_errors`.
    ranges : pandas.DataFrame
        :func:`component_checks_drying.case_ranges` rows.
    inlet : pandas.DataFrame
        :func:`component_checks_solvers.step_inlet_losses` of every case.
    stride : pandas.DataFrame
        :func:`component_checks_spectral.stride_floor` of every case.
    solver : pandas.DataFrame
        :func:`component_checks_solvers.drying_solver_errors` of every case.
    walls : Walls
        :func:`component_checks_sources.recorded_slip` of the cases' templates and
        :func:`component_checks_steady.wall_velocity_shares` of the airflow input.

    Returns
    -------
    pandas.DataFrame
        Same columns as :func:`steady_decisions`.

    """
    overview = drying.variant_overview(variants)
    coarse = stride[(stride["stride"] > 1) & (stride["status"] == "admissible")].groupby("stride")["max_normalized_rmse"].max()
    full = "full-grid error by stride " + ", ".join(f"{step}: {value:.2g}" for step, value in coarse.items())
    pressure, lowest = float(ranges["pressure_share"].max()), float(ranges["grain_water_min_share"].min())
    water = f"smallest grain water {float(ranges['grain_water_min'].min()):.0f} kg/m^3, {lowest:.0%} of the initial mean w_surf"
    evidence = {
        **_shared_evidence("drying", approximation, solver, walls),
        **_drying_loss_evidence(physics),
        "Grain water": _variant_evidence(overview, "water per dry mass", planned=False),
        "Distance to equilibrium": _variant_evidence(overview, "distance to equilibrium", planned=True),
        "Kinetics": _variant_evidence(overview, "sorption rates", planned=False),
        "Spatial stride": Evidence(full, f"coarser only if <= {STRIDE_FLOOR_MAX:g}", not (coarse <= STRIDE_FLOOR_MAX).any()),
        "Model step": _step_evidence(inlet, ranges),
        "Pressure field as input": _bounded(f"gauge pressure at most {pressure:.2%} of the reference pressure", pressure, PRESSURE_SHARE_MAX),
        "Lower limit of the grain water": _bounded(water, lowest, GRAIN_WATER_SHARE_MIN, least=True),
    }
    return _table("drying", evidence)


# Settings the code fixes: number in the list of docs/05_training.md, today's value and what follows where the rule finds another option,
# empty where none is measured.
_SETTINGS: Final = {
    "Outlet in the physics loss": ("64", "squared mean", "Take the mean of the squares, point by point."),
    "Edges of the boundary term": ("67", "eight equal parts", ""),
    "Time of the boundary term": ("66", "end of step", "Take the mean of both ends."),
    "Physics loss at longer steps": ("66", f"from {drying.PHYSICS_START_H:g} h on", "Start the physics loss of that step at its named hour."),
    "Padding fill, inputs": ("25", "zeros", "A fill the library lacks: a trained pair before it is built."),
    "Padding fill, outputs": ("25", "zeros", "A fill the library lacks: a trained pair before it is built."),
}


def _settings(evidence: dict[str, Evidence]) -> pd.DataFrame:
    """Return the table of the measured settings; a rule that finds no option recommends none and leaves the setting open."""
    rows = []
    for name, (measured, threshold, holds) in evidence.items():
        number, value, change = _SETTINGS[name]
        follows = "open" if holds is None else "stays" if holds else change
        rows.append((name, number, value, measured, threshold, follows, CONFIRMED if holds else PROVISIONAL))
    return pd.DataFrame(rows, columns=["name", "setting", "value", "measured", "threshold", "follows", "status"]).set_index("name")


def _fill_settings(fills: Mapping[str, pd.DataFrame]) -> dict[str, Evidence]:
    """Return the evidence of the padding fill for the inputs and the outputs of a task."""
    found = {}
    for part, table in fills.items():
        whole, edge = (_part(table, region, "region") for region in ("whole", "edge"))
        text = f"RMS error in Train deviations {_ranged(whole, '.2g')}; edge band {_ranged(edge, '.2g')}"
        found[f"Padding fill, {part}"] = _choice(text, whole, _SIMPLE_RULE, "zeros")
    return found


def steady_settings(*, outlet: pd.DataFrame, fills: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Return the measured settings of the steady flow.

    Parameters
    ----------
    outlet : pandas.DataFrame
        :func:`component_checks_steady.outlet_forms`.
    fills : Mapping[str, pandas.DataFrame]
        :func:`component_checks_spectral.padding_fill_errors` of the ``inputs`` and the ``outputs``.

    Returns
    -------
    pandas.DataFrame
        Index ``name``; columns ``setting``, ``value``, ``measured``, ``threshold``, ``follows`` and ``status``.

    """
    floor, response, share = (_part(outlet, name, "quantity") for name in ("floor", "response", "share"))
    text = f"floor {_ranged(floor, '.2g')}; response to 1 % of the inlet pressure without a mean {_ranged(response, '.2g')}"
    found = {"Outlet in the physics loss": _choice(f"{text}; floor over response {_ranged(share, '.2g')}", share, _VISIBLE_RULE, "squared mean")}
    return _settings(found | _fill_settings(fills))


def transient_settings(*, physics: pd.DataFrame, boundary: pd.DataFrame, fills: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Return the measured settings of the transient drying.

    Parameters
    ----------
    physics : pandas.DataFrame
        :func:`component_checks_drying.physics_term_floors` of every case and step of :data:`component_checks_drying.LOSS_STEPS_H`.
    boundary : pandas.DataFrame
        :func:`component_checks_drying.boundary_term_floors` of every case.
    fills
        As in :func:`steady_settings`.

    Returns
    -------
    pandas.DataFrame
        Same columns as :func:`steady_settings`.

    """
    ended, whole, names = boundary["form"] == drying.BOUNDARY_FORMS[0], boundary["edge"] == "all", ["floor", "response", "share"]
    # A planned step without a transition keeps its empty columns, so that no rule passes over it.
    planned = pd.MultiIndex.from_product([names, drying.LOSS_STEPS_H, drying.BOUNDARY_FORMS], names=[None, "step_h", "form"])
    sizes = boundary[whole].pivot_table(index="case", columns=["step_h", "form"], values=names, aggfunc="median").reindex(columns=planned)
    floor, response, share = (_part(sizes, (name, drying.BOUNDARY_FORMS[0]), [0, "form"]) for name in names)
    seen = f"by step in h, floor {_ranged(floor, '.2g')}; response to the 1 % error {_ranged(response, '.2g')}"
    # The edges only inform: their changes by the error can cancel in the term, and no other division of it is measured.
    parts = boundary[ended & ~whole]
    shares = parts.groupby(["case", "edge", "step_h"])["share"].median().reset_index()
    edges = shares.pivot_table(index="case", columns="edge", values="share", aggfunc="max").reindex(columns=[*drying.EDGE_TERMS])
    floors = parts.pivot_table(index="step_h", columns="edge", values="floor", aggfunc="median")
    carried = floors.div(floors.sum(axis=1), axis=0).min().dropna()
    largest = f"{carried.idxmax()} carries at least {carried.max():.0%} of the floor" if carried.size else "no edge has a floor to attribute"
    beside = f"for information, by edge at the worst step {_ranged(edges, '.2g')}; {largest}"
    forms = _part(sizes, "share", 0)
    ends = "; ".join(f"at {step_h:g} h {_ranged(_part(forms, step_h, 'step_h'), '.2g')}" for step_h in drying.LOSS_STEPS_H)
    late = {step_h: drying.start_shares(physics[physics["step_h"] == step_h]).loc[:, drying.PHYSICS_START_H :] for step_h in drying.LOSS_STEPS_H}
    begins = [_start_evidence(f"step {step_h:g} h", starts) for step_h, starts in late.items()]
    held = [begin.holds for begin in begins]
    found = {
        "Edges of the boundary term": _choice(
            f"{seen}; floor over response {_ranged(share, '.2g')}; {beside}", share, _WHOLE_RULE, "eight equal parts"
        ),
        "Time of the boundary term": _choice(f"floor over response {ends}", forms, _FORM_RULE, "end of step"),
        "Physics loss at longer steps": Evidence(
            f"{_BY_HOUR}; {'; '.join(begin.measured for begin in begins)}", begins[0].threshold, None if None in held else all(held)
        ),
    }
    return _settings(found | _fill_settings(fills))
