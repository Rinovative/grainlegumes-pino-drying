"""Justify every value set before the first training: one decision table per task from the measured component checks.

Responsibilities:
  - State every line of the plan with its values per task, kind, further values, reason and the step of the plan that decides it
  - Name every threshold once and apply it in exactly one rule
  - Set the measured number, what its rule selects and whether that survives leaving out a single case beside the planned value
  - Join the evidence of every training grid, for the terms of the drying loss of every grid at every model step, into one row
  - State the same for settings the code fixes, with what follows where the rule finds another option

Design principles:
  - A fixed value holds for every run; a prior names the values among which a step of the plan chooses, a proposal those whose numbers
    the plan leaves open until the demo has measured memory and time
  - The planned value never changes with the measurement: a rule that selects something else is shown and makes the row provisional
  - A rule is applied on each training grid and at each model step; a value is confirmed only when all of them support it, and the row
    names those that do not
  - What one grid or one model step alone shows is named as such and confirms nothing
  - A change is recommended only for a measured alternative that passes the rule, at every model step and grid that is compared
  - A rule reads the medians over the cases of a table with one row per case, so that it can be repeated without each single case
  - A number without a finite value supports no choice, and a diagnosis informs without supporting or contradicting the plan
  - A planned model step without a transition is named as such and leaves its row open; no rule passes over it
  - Values that depend on the wall treatment stay provisional unless the Dataset has the slip wall

This module does NOT:
  - Measure anything, change a configuration, or persist results

Notes:
  Status: ``confirmed`` (fixed, and its rule or derivation agrees, or the plan decides it), ``provisional`` (a prior with a
  measurement, a rule that disagrees, can choose nothing or was applied to one grid or model step alone, or a value that waits for the
  slip wall), or, where no check on reference fields can decide it, the step of the plan that does: ``search part 1``,
  ``search part 2``, ``pilot``, ``comparison``.
  Fourier check: how well the modes of one layer represent the targets directly. It is no limit of the network, whose skip
  connections carry and whose nonlinearities create higher frequencies, so the row of the modes leaves the choice to training. The
  padding is fixed by it, as no training compares its sizes, and stays provisional: it takes the full grid alone, as the tenth one does
  not hold the modes at which the paddings are compared.

"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, cast

import numpy as np
import pandas as pd

from . import component_checks_drying as drying
from . import component_checks_solvers as solvers
from . import component_checks_sources as sources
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
_PADDING: Final = 0.06
# The middle one of the tested mode pairs, at which the paddings are compared.
_MODES: Final = "40 x 64"
_STEADY_CROP: Final = 0
# The steps of the plan that decide a prior.
PART_1: Final = "search part 1"
PART_2: Final = "search part 2"
PILOT: Final = "pilot"
COMPARISON: Final = "comparison"
# Values of the plan that both tasks share.
_MODES_TESTED: Final = f"30 x 48, {_MODES}, 60 x 96"
_RATES: Final = "3e-4, 1e-3, 3e-3"
_GRIDS: Final = "full, half, every 5th and every 10th node"
_LENGTH: Final = "L; the reference network of the pilot also 2 L"
_NETWORKS: Final = "per architecture 1 reference on the half grid (3 seeds, 3 learning rates) and 12 drawn"
_TRIALS: Final = "160 in part 1, 40 in part 2 on its 10 best networks"
_LADDER: Final = "all of L, average of 2 seeds; after 1 seed only what is more than 10 % above the limit goes; at most 16 networks per search"
_CLOSING: Final = "5 seeds; 8, 32 and 128 of 512 cases per material, ablation"
_STARTS: Final = ", ".join(
    f"{drying.PHYSICS_START_H[step]:g} h at {step:g} h" if step in drying.PHYSICS_START_H else f"none at {step:g} h" for step in drying.MODEL_STEPS_H
)


class PlanRow(NamedTuple):
    """
    Hold one line of the plan.

    A task without the line has None as its value, a value that nothing names yet is ``open``; ``allowed`` holds the values checked for a fixed
    one and, for a prior, those the plan names beyond its outermost value; a line that no training decides has an empty step, else the step of
    the plan that decides it; a line whose reason needs an equation or more than a few words has it in the derivations.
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
    PlanRow("Start of the physics loss", "fixed", None, _STARTS, "-", "", "Worst weighted term of the step from each hour, per model step."),
    PlanRow("Terms of the physics loss", "fixed", None, "without vapour and total water", "-", "", "Total water is the sum of the water terms."),
    PlanRow("Grain water", "fixed", None, "per volume", "dry basis rejected", "", "Surrogate fitted on one material and tested on the other."),
    PlanRow("Network output", "fixed", "field", None, "-", "", "The steady flow has no earlier state to change from."),
    PlanRow("Lower limit of the grain water", "fixed", None, "none", "-", "", "A limit acts only on wrong rollouts and adds water there."),
    PlanRow("Domain padding", "fixed", f"{_PADDING:g}", f"{_PADDING:g}", "0 to 0.3 checked"),
    PlanRow("Optimizer, precision, seeds", "fixed", "AdamW, float32, own seeds per selection", "AdamW, float32, own seeds per selection"),
    PlanRow("Training length", "prior", _LENGTH, _LENGTH, "about 1.5 L", PILOT),
    PlanRow("Length of a short training", "prior", "1/8, 1/4, 1/2 or all of L", "1/8, 1/4, 1/2 or all of L", "-", PILOT),
    PlanRow("Networks of the pilot", "fixed", _NETWORKS, _NETWORKS, "-", "", "They show chance, and how well a short error tells the full one."),
    PlanRow("Error limit", "prior", "0.1 points", "0.49 points", "10 % lower", PILOT, "For a short training times its error over that after L."),
    PlanRow("Trials of a search", "prior", _TRIALS, _TRIALS, "-", PILOT, "At 1/8 of L; fewer where a short training is longer, for equal work."),
    PlanRow("Fourier modes, along x across", "proposal", _MODES_TESTED, _MODES_TESTED, "-", PART_1),
    PlanRow("Width", "proposal", "16, 32, 48", "16, 32, 48", "-", PART_1, "64 fills 91 to 92 % of the memory."),
    PlanRow("Layers of the FNO", "proposal", "open", "open", "-", PART_1, "Each layer adds capacity and time."),
    PlanRow("Layers of the RNO", "prior", None, "1, 2, 3", "-", PART_1, "Each layer adds one memory."),
    PlanRow("Halvings of U-NO and U-RNO", "prior", "1 or 2", "1 or 2", "-", PART_1, "A coarser stage sees more of the bed at once."),
    PlanRow("Layers on the coarsest grid", "prior", "1, 2, 3", "1, 2, 3", "-", PART_1, "The U-RNO keeps its memory in them."),
    PlanRow("Own-grid layers at both ends", "prior", "without or with", "without or with", "-", PART_1, "They cost the most time per layer."),
    PlanRow("Learning rate", "proposal", _RATES, _RATES, "-", PART_1, "The pilot first finds the highest usable rate."),
    PlanRow("Update size", "proposal", "8, 16, 32 cases", None, "-", PART_1, "Smaller is noisy, larger leaves few updates."),
    PlanRow(
        "Update size",
        "proposal",
        None,
        "16, 32 transitions; RNO, U-RNO 1, 2, 4 trajectories",
        "-",
        PART_1,
        "One size for the whole training; an update of the rollout part holds a whole window.",
    ),
    PlanRow("Memory of RNO and U-RNO", "proposal", None, "8, 16, 32 h", "-", PART_1, "The slowest exchange in the grain takes 16 to 24 h."),
    PlanRow("Shares of the training grids", "prior", _GRIDS, _GRIDS, "every 25th node", PART_1, "Errors count on the full grid."),
    PlanRow(
        "Shares of the model steps",
        "prior",
        None,
        "1, 2, 4 and 8 h, one alone allowed",
        "-",
        PART_1,
        "A step sees only start, end and mean of the inlet.",
    ),
    PlanRow("Rollout share", "prior", None, "0 to 75 % of the training", "90 %", PART_1, "The rollout part goes on from the normal part."),
    PlanRow("Rollout length", "prior", None, "multiples of 8 h from 16 to 96 h", "-", PART_1, "A case of the final data runs 79 h on average."),
    PlanRow(
        "Physics terms and weights",
        "prior",
        "momentum, flux balance, boundary: each off or weighted",
        "heat, surface and internal water, boundary: each off or weighted",
        "-",
        PART_1,
        "A search with the physics loss keeps at least one term on.",
    ),
    PlanRow("Schedule of the learning rate", "prior", "cosine or plateau", "cosine or plateau", "-", PART_2, "Plateau halves a stalling rate."),
    PlanRow("Weight decay", "proposal", "1e-5 or 1e-3", "1e-5 or 1e-3", "-", PART_2, "A tenth and ten times the usual value."),
    PlanRow("Weight average", "prior", "without or with", "without or with", "-", PART_2, "Validation keeps the better weights."),
    PlanRow("Noise on the start state", "proposal", None, "0, 1/2 and 1 one-step error", "-", PART_2),
    PlanRow("Learning rate of the rollout", "proposal", None, "0.1, 0.3, 1 times the first", "-", PART_2, "The rollout continues a trained network."),
    PlanRow("Data loss", "fixed", "MSE", "MSE", "H1 rejected", "", "H1 showed no gain in trained pairs of both tracks on the demo data."),
    PlanRow("Width of the channel MLP", "proposal", "half or whole", "half or whole", "-", PART_2, "The wider one costs more time."),
    PlanRow("Mode share on the coarsest grid", "proposal", "open", "open", "-", PART_2, "That grid holds fewer waves."),
    PlanRow("Warm-up of the physics loss", "proposal", "open", "open", "-", PART_2, "The weights ramp up over a share of the length."),
    PlanRow("Reference of the velocity", "prior", "P, without or with the permeability", None, "-", PART_2, "With it u and v scale exactly with K."),
    PlanRow("Inlet pressure as input", "fixed", "on every row", None, "on the inlet row alone", "", "Lower error in trained pairs on coarse grids."),
    PlanRow("Network output", "prior", None, "change per step or state", "-", PART_2, "A change of zero means that nothing changes."),
    PlanRow("Pressure field as input", "prior", None, "without or with", "-", PART_2),
    PlanRow("Distance to equilibrium", "prior", None, "without or with", "-", PART_2, "It drives the exchange; a network could also form it."),
    PlanRow("Kinetics", "prior", None, "as drawn or as rates", "-", PART_2, "The rates are f r and (1 - f) r_is r instead of r, r_is and f."),
    PlanRow("Ladder of full trainings", "fixed", _LADDER, _LADDER, "-", "", "From the fastest network under the short limit on."),
    PlanRow("Comparison of the winners", "fixed", "5 new seeds, all of L", "5 new seeds, all of L", "-", "", "Without the luck of the search."),
    PlanRow("Closing", "fixed", _CLOSING, f"{_CLOSING}, memory cleared at every step", "-", "", "It can no longer change the chosen network."),
    PlanRow("Parts the ablation removes", "prior", "open", "open", "-", COMPARISON, "Only parts that the best network has."),
)
# The fixed values that neither a measurement nor an equation gives.
_DECIDED: Final = (
    "Optimizer, precision, seeds",
    "Networks of the pilot",
    "Data loss",
    "Inlet pressure as input",
    "Ladder of full trainings",
    "Comparison of the winners",
    "Closing",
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
    "Noise on the start state": "The error is that of the demo's U-NO, 0.17 Train deviations of the change over one step.",
    "Optimizer, precision, seeds": "Every selection has its own seeds, so that no run confirms the choice it made: what was selected is reported "
    "with new seeds, and with and without the physics loss share them.",
    "Training length": "L is 921 600 cases of the flow and 1 280 000 transitions of the drying. Every full training gets longer if the error of the "
    "reference network still falls clearly at 2 L.",
    "Length of a short training": "The shortest length that predicts the error after all of L well enough, for equal work in search part 1.",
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
_BY_HOUR: Final = "start hour of the physics loss by the median floor over response of the worst weighted term, per model step and grid"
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


def _by_grid(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return the part of a table on each training grid under the name of the grid."""
    return {grid: table.loc[[stride]].droplevel("stride") for stride, grid in sources.TRAINING_GRIDS.items()}


def _on_every_grid(parts: Mapping[str, pd.DataFrame], measure: Callable[[pd.DataFrame], dict[str, Evidence]]) -> dict[str, Evidence]:
    """
    Return the evidence ``measure`` finds in every part of a table, one line of text per part: a training grid, or one at one model step.

    A row supports the plan only where every part does and contradicts it only where every part does. Where they disagree, its last line names
    the parts that do not support it, as nothing shows that what the rule selects in one of them passes in the others.
    """
    found = {name: measure(part) for name, part in parts.items()}
    joined = {}
    for row in next(iter(found.values())):
        evidence = {name: rows[row] for name, rows in found.items()}
        verdicts = {None if part.holds is None else bool(part.holds) for part in evidence.values()}
        lines = [f"{name}: {part.measured}" for name, part in evidence.items()]
        if len(verdicts) > 1:
            lines.append(f"planned value not supported on the {' and the '.join(name for name, part in evidence.items() if not part.holds)}")
        joined[row] = Evidence("\n".join(lines), next(iter(evidence.values())).threshold, verdicts.pop() if len(verdicts) == 1 else None)
    return joined


def _in_part(name: str, evidence: Evidence) -> Evidence:
    """Return the evidence of one grid or model step alone: its text names the part, and what holds there leaves the plan open."""
    return evidence._replace(measured=f"{name} alone: {evidence.measured}", holds=None if evidence.holds else evidence.holds)


def _start_evidence(physics: pd.DataFrame) -> Evidence:
    """
    Return the evidence of the start hour of the physics loss, at every model step the latest one of the training grids.

    One line per step gives what the rule selects on each grid and, as the hours on few cases are the late ones, from which hour on fewer
    than :data:`CASES_MIN` cases have a transition. A step on a grid without a transition selects nothing. A step without a planned start
    never counts, which agrees with no hour that holds on every grid.
    """
    floors, lines, held = _by_grid(physics), [f"{_BY_HOUR}:"], []
    for step_h in drying.MODEL_STEPS_H:
        planned = drying.PHYSICS_START_H.get(step_h)
        shares = {grid: drying.start_shares(rows[rows["step_h"] == step_h]) for grid, rows in floors.items()}
        found = " | ".join(_choice(grid, part, _START_RULE, planned).measured for grid, part in shares.items())
        first = {grid: select_start(part.median()) for grid, part in shares.items()}
        later = None if None in first.values() else max(first.values())
        named = [grid for grid, hour in first.items() if hour == later]
        grids = "every grid" if len(named) == len(first) else f"the {' and the '.join(named)}"
        counts = next(iter(shares.values())).count()
        few = f"; from hour {counts.index[counts < CASES_MIN][0]:g} on fewer than {CASES_MIN} cases" if (counts < CASES_MIN).any() else ""
        result = f"none on {grids}" if later is None else f"latest hour {later:g}, by {grids}"
        lines.append(f"step {step_h:g} h, planned {_named(planned)}: {found}; {result}{few}")
        held.append(later is None if planned is None else None if later is None else bool(later == planned))
    holds = False if False in held else None if None in held else True
    return Evidence("\n".join(lines), _START_RULE[1], holds)


def _bounded(measured: str, value: float, limit: float, *, least: bool = False) -> Evidence:
    """Return the evidence of a value that has to stay at most, or with ``least`` at least, at its limit."""
    return Evidence(measured, f"{'>=' if least else '<='} {limit:g}", value >= limit if least else value <= limit)


def _variant_evidence(overview: pd.DataFrame, variant: str, *, planned: bool | None = None) -> Evidence:
    """Return the evidence of one input variant; ``planned`` states whether the plan adopts it, None that training compares both."""
    mean, low, high = overview[["mean", "min", "max"]].to_dict("index")[variant, "w_surf"].values()
    limit = 1.0 - INPUT_GAIN_MIN
    note = "; sensitive: the draws lie on both sides" if low <= limit < high else ""
    text = f"surrogate w_surf error x {mean:.2f} ({low:.2f} to {high:.2f}); rule: {'adopt' if mean <= limit else 'leave out'}{note}"
    return Evidence(text, f"adopt if <= {limit:g}", None if planned is None else (mean <= limit) == planned)


def _mirror_evidence(solver: pd.DataFrame) -> dict[str, Evidence]:
    """Return the evidence of the mirror symmetry from the classical solutions of the mirrored cases on one grid."""
    worst = float(solver["mirror"].max())
    return {"Mirror left and right": _bounded(f"largest relative difference {worst:.1e}", worst, MIRROR_DIFFERENCE_MAX)}


def _shared_evidence(approximation: pd.DataFrame, solver: pd.DataFrame, walls: Walls, *, where: str) -> dict[str, Evidence]:
    """Return the evidence both tasks have in common, each from the task's own measurement, the approximation taken ``where`` alone."""
    recorded, along, through = walls
    paddings, pairs = _part(approximation, _MODES, "modes"), _part(approximation, _PADDING, "padding")
    # Without the recorded template only air that stands still along the wall proves the no-slip layer; air too slow for slip proves neither.
    slips, stands = along >= WALL_SLIP_MIN and through <= WALL_ZERO_MAX, along <= WALL_ZERO_MAX
    slip = recorded if recorded is not None else bool(slips) if slips or stands else None
    wall = f"{_WALLS[slip][0]} by {'its velocities' if recorded is None else 'the recorded template'}; "
    wall += f"at the wall nodes |v| is {along:.2g} and |u|, through the wall, {through:.2g} of the bed's mean |v|"
    by_padding = f"error of the direct spectral approximation with {_MODES} modes by padding {_ranged(paddings, '.3%')}"
    by_modes = f"error of the direct spectral approximation at padding {_PADDING:g} by modes {_ranged(pairs, '.3%')}"
    return {
        "Wall in COMSOL": Evidence(wall, f"recorded template, else along >= {WALL_SLIP_MIN:g} and through <= {WALL_ZERO_MAX:g}", slip),
        **_on_every_grid(_by_grid(solver.set_index(["stride", "case"])), _mirror_evidence),
        **dict.fromkeys(_DECIDED, Evidence("decided")),
        "Domain padding": _in_part(where, _choice(by_padding, paddings, _PADDING_RULE, _PADDING)),
        "Fourier modes, along x across": _in_part(where, _choice(by_modes, pairs, _MODES_RULE)),
    }


def _table(task: Literal["steady", "drying"], evidence: dict[str, Evidence]) -> pd.DataFrame:
    """Join the planned rows of a task with their evidence; a row without evidence is derived, or open if a step of the plan decides it."""
    rows, slip = [], evidence["Wall in COMSOL"].holds
    for row in _PLAN:
        value = getattr(row, task)
        if value is None:
            continue
        measured, threshold, support = evidence.get(row.name, Evidence("needs training", holds=None) if row.step else Evidence("derived"))
        # Medians and maxima make this a NumPy value, which no identity check recognises.
        holds, note = None if support is None else bool(support), _WALLS[slip][1] if row.name in _WALL_ROWS else ""
        measured += "; differs from the plan" if holds is False else ""
        reason = (row.reason or _DERIVATIONS[row.name]) + (f" Decided by {row.step}." if row.step and holds is not None else "")
        agreed = CONFIRMED if row.kind == "fixed" and holds and not note else PROVISIONAL
        status = row.step if holds is None and row.step else agreed
        rows.append((row.name, row.kind, value, row.allowed, measured, threshold, reason + note, status))
    return pd.DataFrame(rows, columns=["name", "kind", "value", "range", "measured", "threshold", "reason", "status"]).set_index("name")


def _flow_loss_evidence(shares: pd.DataFrame) -> dict[str, Evidence]:
    """Return the evidence of derivative and crop of the flow physics loss from its floor shares on one grid."""
    crops, backends = _part(shares, "fd", "backend"), _part(shares, FC_CROP, "crop")
    by_backend, by_crop = f"at crop {FC_CROP} {_ranged(backends, '.2g')}", f"by crop {_ranged(crops, '.2g')}"
    return {
        "Derivative in the physics loss": _choice(f"momentum floor over response {by_backend}", backends, _LOWER_RULE, "fd"),
        "Interior crop of the physics loss": _choice(f"momentum floor over response {by_crop}", crops, _CROP_RULE, _STEADY_CROP),
    }


def steady_decisions(*, shares: pd.DataFrame, approximation: pd.DataFrame, solver: pd.DataFrame, walls: Walls) -> pd.DataFrame:
    """
    Return the decision table of the steady flow.

    Parameters
    ----------
    shares : pandas.DataFrame
        :func:`component_checks_steady.crop_shares` of both backends, the ``stride`` of each training grid as the outer index level.
    approximation : pandas.DataFrame
        :func:`component_checks_spectral.approximation_errors` of the outputs on the full grid.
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
    loss = _on_every_grid(_by_grid(shares), _flow_loss_evidence)
    return _table("steady", _shared_evidence(approximation, solver, walls, where="full grid") | loss)


def _drying_loss_evidence(shares: pd.DataFrame) -> dict[str, Evidence]:
    """Return the evidence of derivative, crop, time scheme and terms of the drying physics loss from its floor shares on one grid at one step."""
    plan = drying.MAINTAINED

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
        "Terms of the physics loss": _choice(f"{text} {_ranged(terms, '.2g')}", terms, _TERM_RULE, ", ".join(sorted(drying.WEIGHTED_TERMS))),
    }


def _grid_evidence(stride: pd.DataFrame) -> dict[str, Evidence]:
    """Return what the interpolation from one training grid to the full grid loses of the states and of their change over every model step."""
    lost, steps = stride.pivot_table(index="case", columns="step_h", values="max_normalized_rmse", aggfunc="max"), [0.0, *drying.MODEL_STEPS_H]
    text = "for information, largest interpolation error of the states, as step 0, and of their change by model step in h"
    return {"Shares of the training grids": Evidence(f"{text} {_ranged(lost.reindex(columns=steps), '.2g')}", holds=None)}


def _step_evidence(inlet: pd.DataFrame, ranges: pd.DataFrame, *, time_step_h: float) -> Evidence:
    """Return the evidence of the model step from what longer steps lose of the inlet and of the drying time; the longest one has to pass."""
    # A step that no case has or can rebuild keeps its empty column, so that no longer one is chosen past it.
    lost = inlet.pivot_table(index="case", columns="step_h", values="loss", aggfunc="max").reindex(columns=drying.MODEL_STEPS_H)
    read, longest = ranges.filter(like="drying_time_loss_").set_axis(list(drying.MODEL_STEPS_H), axis=1), drying.MODEL_STEPS_H[-1]
    left_out = solvers.left_out_steps(inlet)
    text = f"change over a step missed by start, end and mean of the inlet at the worst start, by step in h {_ranged(lost, '.2%')}"
    # Full and other start hours are compared by a quantile, as the worst of the many others lies above that of the few full ones by chance alone.
    tails: dict[Any, float] = solvers.inlet_loss_overview(inlet)["90 %"].dropna().to_dict()
    kinds = ", ".join(f"{tail:.2%} ({step_h:g} h, {start})" for (step_h, start), tail in tails.items())
    text = f"{sources.TRAINING_GRIDS[solvers.INLET_STRIDE]}: {text}; 90 % of the steps stay below {kinds}{f'; {left_out}' if left_out else ''}"
    first = _choice(text, lost, _STEP_RULE, longest)
    between = [f"{step_h:g}" for step_h in lost if tails.get((step_h, "other"), 0.0) > STEP_LOSS_MAX >= tails.get((step_h, "full hour"), np.inf)]
    ways = f"; at {' and '.join(between)} h only the other start hours miss the limit in over a tenth of the steps: {_WAYS_OUT}" if between else ""
    second = _choice(f"Error of the drying time from steps ending with the case, by step in h {_ranged(read, '.2%')}", read, _STEP_RULE, longest)
    change = float(ranges.filter(like="change_ratio_").median().max())
    text = f"{first.measured}{ways}. {second.measured}. For information, two steps of {time_step_h:g} h change {change:.2f} x as much as one"
    missed = any(table[step_h].isna().all() for table in (lost, read) for step_h in drying.MODEL_STEPS_H)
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
    time_step_h: float,
) -> pd.DataFrame:
    """
    Return the decision table of the transient drying.

    Parameters
    ----------
    physics : pandas.DataFrame
        :func:`component_checks_drying.physics_term_floors` of every case and every step of
        :data:`component_checks_drying.MODEL_STEPS_H`, the ``stride`` of each training grid as the outer index level.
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
        :func:`component_checks_solvers.drying_mirror_differences` of every case.
    walls : Walls
        :func:`component_checks_sources.recorded_slip` of the cases' templates and
        :func:`component_checks_steady.wall_velocity_shares` of the airflow input.
    time_step_h : float
        The one model step in h of ``approximation``, ``variants`` and the changes in ``ranges``.

    Returns
    -------
    pandas.DataFrame
        Same columns as :func:`steady_decisions`.

    """
    overview, where = drying.variant_overview(variants), f"full grid at {time_step_h:g} h steps"
    shares = {grid: drying.case_shares(floors) for grid, floors in _by_grid(physics).items()}
    by_step = {f"{grid} at {step_h:g} h steps": _part(table, step_h, "step_h") for grid, table in shares.items() for step_h in drying.MODEL_STEPS_H}
    # Every grid and model step takes its states from the stored ones of the full grid, so these two extremes bound them all.
    pressure, lowest = float(ranges["pressure_share"].max()), float(ranges["grain_water_min_share"].min())
    gauge = f"gauge pressure at most {pressure:.2%} of the reference pressure; rule: {'leave out' if pressure <= PRESSURE_SHARE_MAX else 'give'}"
    water = f"smallest stored grain water {float(ranges['grain_water_min'].min()):.0f} kg/m^3, {lowest:.0%} of the initial mean w_surf"
    evidence = {
        **_shared_evidence(approximation, solver, walls, where=where),
        **_on_every_grid(by_step, _drying_loss_evidence),
        "Start of the physics loss": _start_evidence(physics),
        "Grain water": _in_part(where, _variant_evidence(overview, "water per dry mass", planned=False)),
        "Distance to equilibrium": _in_part(where, _variant_evidence(overview, "distance to equilibrium")),
        "Kinetics": _in_part(where, _variant_evidence(overview, "sorption rates")),
        **_on_every_grid(_by_grid(stride.set_index(["stride", "case"])), _grid_evidence),
        "Shares of the model steps": _step_evidence(inlet, ranges, time_step_h=time_step_h),
        "Pressure field as input": Evidence(gauge, f"leave out if <= {PRESSURE_SHARE_MAX:g}", None),
        "Lower limit of the grain water": _bounded(water, lowest, GRAIN_WATER_SHARE_MIN, least=True),
    }
    return _table("drying", evidence)


# Settings the code fixes: number in the list of docs/05_training.md, today's value and what follows where the rule finds another option,
# empty where none is measured.
_SETTINGS: Final = {
    "Outlet in the physics loss": ("64", "squared mean", "Take the mean of the squares, point by point."),
    "Edges of the boundary term": ("67", "eight equal parts", ""),
    "Time of the boundary term": ("66", "end of step", "Take the mean of both ends."),
    "Padding fill, inputs": ("25", "zeros", "None: trained networks were as accurate with zeros as with the edge value."),
    "Padding fill, outputs": ("25", "zeros", "None: trained networks were as accurate with zeros as with the edge value."),
}


def _settings(evidence: dict[str, Evidence]) -> pd.DataFrame:
    """Return the table of the measured settings; a rule that finds no option recommends none and leaves the setting open."""
    rows = []
    for name, (measured, threshold, holds) in evidence.items():
        number, value, change = _SETTINGS[name]
        follows = "open" if holds is None else "stays" if holds else change
        rows.append((name, number, value, measured, threshold, follows, CONFIRMED if holds else PROVISIONAL))
    return pd.DataFrame(rows, columns=["name", "setting", "value", "measured", "threshold", "follows", "status"]).set_index("name")


def _fill_settings(fills: Mapping[str, pd.DataFrame], *, where: str) -> dict[str, Evidence]:
    """Return the evidence of the padding fill for the inputs and the outputs of a task, measured ``where`` alone."""
    found = {}
    for part, table in fills.items():
        whole, edge = (_part(table, region, "region") for region in ("whole", "edge"))
        text = f"RMS error in Train deviations {_ranged(whole, '.2g')}; edge band {_ranged(edge, '.2g')}"
        found[f"Padding fill, {part}"] = _in_part(where, _choice(text, whole, _SIMPLE_RULE, "zeros"))
    return found


def _outlet_evidence(outlet: pd.DataFrame) -> dict[str, Evidence]:
    """Return the evidence of the outlet term of the flow physics loss from its two forms on one grid."""
    floor, response, share = (_part(outlet, name, "quantity") for name in ("floor", "response", "share"))
    text = f"floor {_ranged(floor, '.2g')}; response to 1 % of the inlet pressure without a mean {_ranged(response, '.2g')}"
    return {"Outlet in the physics loss": _choice(f"{text}; floor over response {_ranged(share, '.2g')}", share, _VISIBLE_RULE, "squared mean")}


def steady_settings(*, outlet: pd.DataFrame, fills: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Return the measured settings of the steady flow.

    Parameters
    ----------
    outlet : pandas.DataFrame
        :func:`component_checks_steady.outlet_forms`, the ``stride`` of each training grid as the outer index level.
    fills : Mapping[str, pandas.DataFrame]
        :func:`component_checks_spectral.padding_fill_errors` of the ``inputs`` and the ``outputs``.

    Returns
    -------
    pandas.DataFrame
        Index ``name``; columns ``setting``, ``value``, ``measured``, ``threshold``, ``follows`` and ``status``.

    """
    return _settings(_on_every_grid(_by_grid(outlet), _outlet_evidence) | _fill_settings(fills, where="full grid"))


def _boundary_evidence(boundary: pd.DataFrame) -> dict[str, Evidence]:
    """Return the evidence of the boundary term of the drying physics loss and of the time it is taken at from its floors on one grid."""
    ended, whole, names = boundary["form"] == drying.BOUNDARY_FORMS[0], boundary["edge"] == "all", ["floor", "response", "share"]
    # A planned step without a transition keeps its empty columns, so that no rule passes over it.
    planned = pd.MultiIndex.from_product([names, drying.MODEL_STEPS_H, drying.BOUNDARY_FORMS], names=[None, "step_h", "form"])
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
    ends = "; ".join(f"at {step_h:g} h {_ranged(_part(forms, step_h, 'step_h'), '.2g')}" for step_h in drying.MODEL_STEPS_H)
    text = f"{seen}; floor over response {_ranged(share, '.2g')}; {beside}"
    return {
        "Edges of the boundary term": _choice(text, share, _WHOLE_RULE, "eight equal parts"),
        "Time of the boundary term": _choice(f"floor over response {ends}", forms, _FORM_RULE, "end of step"),
    }


def transient_settings(*, boundary: pd.DataFrame, fills: Mapping[str, pd.DataFrame], time_step_h: float) -> pd.DataFrame:
    """
    Return the measured settings of the transient drying.

    Parameters
    ----------
    boundary : pandas.DataFrame
        :func:`component_checks_drying.boundary_term_floors` of every case, the ``stride`` of each training grid as the outer index level.
    fills
        As in :func:`steady_settings`.
    time_step_h : float
        The one model step in h of ``fills``.

    Returns
    -------
    pandas.DataFrame
        Same columns as :func:`steady_settings`.

    """
    fill = _fill_settings(fills, where=f"full grid at {time_step_h:g} h steps")
    return _settings(_on_every_grid(_by_grid(boundary), _boundary_evidence) | fill)
