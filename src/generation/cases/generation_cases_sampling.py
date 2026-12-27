"""Generate deterministic design-of-experiments values from one fixed scrambled Sobol design per batch.

Responsibilities:
  - Draw the points of one scrambled Sobol sequence over all profile-active block dimensions of a design, under the scramble
    of the design's candidates whose columns before the airflow block have the smallest largest pair correlation
  - Draw a coordinate that merges two factors from the distribution of their product, the two fine lengths of a texture jointly
  - Apply typed registry transforms, coupled selections, categorical OOD choices, and parameter OOD tails and records, which
    the cases of one unit take in turn
  - Resolve a parameter-OOD case as the twin of its base point of the test design: the base's values with one unit outside
    its range, and a record of the base case, the unit, its tail and the drawn value
  - Condition the inlet tilt coordinate so that the tilt keeps at most half the drawn inlet steepness
  - Persist the design seed, digest, block columns, point index, and selection evidence
  - Canonicalize and apply one declared intervention to resolved primitives and report one primitive's feasible range at fixed companions
  - Resolve one authored point of a point-list batch: authored values over registry nominals, its named OOD selection, and
    the same value-level admission as an intervention, with the selected band

Design principles:
  - Point i of a design is the i-th point of its sequence (no skip, leap or row permutation), so designs are prefix-stable
  - A design of the former recipe is a record only: no function here draws from it
  - Every per-case random stream derives from the design seed and the point index, never from the batch or campaign position
  - A twin keeps every value of its base; a unit that leaves one of them no support is an infeasible draw at this point
  - Coupled sets, family identity, and seeds are metadata rather than dimensions
  - Case values are independent of process ordering, concurrency, and resume
  - Sampling and intervention checks share one conditioning chain, so a feasible override is exactly a value sampling could produce
  - The quantities of the weather and the heater are drawn independently of each other; no plan is conditioned or redrawn
  - The intervention replay runs the generator's own inlet admissibility on the merged values; only the generator refuses
    what depends on the node row
  - An intervention keeps the case seed, never reconditions a companion, and changes only its primitives and their derived dependents
  - A point is checked, never conditioned: an infeasible authored value or nominal companion is refused by name, and its
    OOD tail, choice or record is named by the author instead of drawn or allocated round-robin; a null or unconfigured
    name is refused, never replaced by a draw

This module does NOT:
  - Define material ranges, invent unresolved values, or generate spatial fields
  - Evaluate arbitrary expressions or select a simulation profile
"""

from __future__ import annotations

import copy
import hashlib
import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol

import numpy as np
from scipy.stats import qmc

from src import common
from src.generation.contracts import generation_contracts_materials as materials
from src.generation.contracts import generation_contracts_registry as registry_service

from . import generation_cases_fields as fields_service
from . import generation_cases_seeding as seeding

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    # A chained conditioning step receives one parameter's conditional interval and returns its value.
    _Choose = Callable[[str, float, float], float]

# The one design recipe: scrambled Sobol, one sequence over all block dimensions in block order, point i is the i-th point.
DESIGN_RECIPE: Final = "scrambled_sobol_single_sequence_v3"
# The recipe before the scramble choice, the merged coordinates, the random inlet shape and the twins: its Sources are read, never drawn from.
FORMER_DESIGN_RECIPE: Final = "scrambled_sobol_single_sequence"
SOBOL_DESIGN_RECIPES: Final = frozenset({DESIGN_RECIPE, FORMER_DESIGN_RECIPE})
# Each design takes, of this many scrambles derived from its seed, the one whose first points have the smallest largest pair
# correlation before the airflow block. The late columns are left out, because some of their pairs correlate by 0.375
# or more under every scramble of a drying design and would decide alone.
SCRAMBLE_CANDIDATES: Final = 64
SCRAMBLE_POINTS: Final = 128
_CORRELATION_DECIMALS: Final = 6
# The authored recipe: point i of a support batch is the i-th authored point of that batch, its values frozen in the plan.
POINT_LIST_DESIGN_RECIPE: Final = "authored_point_list"
# The one selector key a point's OOD unit takes, by unit kind.
_POINT_SELECTORS: Final = {"interval": "band", "categorical": "choice", "complete_atomic_record": "record"}
# Relative slack for comparing an intervention value with a support edge computed in floating point.
_SUPPORT_RELATIVE_TOLERANCE: Final = 1e-12
_RANGE_BISECTION_STEPS: Final = 64
_QUANTILE_BISECTION_STEPS: Final = 64
# The inlet tilt coordinate maps, without redraw, onto its support narrowed to the generator's bound (``inlet_tilt_bound``).
_LINEAR_AMP: Final = "pressure_bc.linear_amp"


class _SamplingConfig(Protocol):
    """Describe the resolved batch surface consumed by case sampling."""

    @property
    def scientific_values(self) -> dict[str, Any]:
        """Return the resolved scientific configuration."""
        ...

    @property
    def case_indices(self) -> tuple[int, ...]:
        """Return batch case indices in canonical order."""
        ...

    @property
    def seed_base(self) -> int | None:
        """Return the resolved batch seed when sampling is executable."""
        ...

    @property
    def batch_name(self) -> str:
        """Return the human-readable batch name."""
        ...

    def case_id(self, case_index: int) -> str:
        """Return the canonical case identifier for one batch member."""
        ...

    def case_assignment(self, case_index: int) -> dict[str, Any]:
        """Return one isolated resolved case assignment."""
        ...


@dataclass(frozen=True, slots=True)
class CaseSample:
    """One resolved case-level scientific sample and complete DOE evidence; ``base_values`` are those of a twin's base case, else ``None``."""

    values: dict[str, Any]
    units: dict[str, str]
    coupled_selections: dict[str, str]
    block_provenance: dict[str, dict[str, Any]]
    ood_provenance: dict[str, Any]
    base_values: dict[str, Any] | None


class InterventionError(ValueError):
    """Refuse one declared intervention; the subclass names the contract it violates."""


class UnknownInterventionParameterError(InterventionError):
    """An intervention names no sampled primitive of the batch's active blocks."""


class InfeasibleInterventionError(InterventionError):
    """An intervention value lies outside its registry support or its conditional support at fixed companions."""


class InterventionScopeError(InterventionError):
    """An intervention changed a value that is neither a declared primitive nor one of its derived dependents."""


def design_points(*, seed: int, dimensions: int, count: int) -> np.ndarray:
    """Return the first ``count`` points of one fixed scrambled Sobol design, ``(count, dimensions)``.

    Scrambled Sobol balance holds for power-of-two prefixes; a plan count is one, while replacements may extend a design
    by any number of points, so SciPy's balance warning is silenced here.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        msg = "Design point count must be a positive integer."
        raise ValueError(msg)
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions < 1:
        msg = "Design dimensions must be a positive integer."
        raise ValueError(msg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return qmc.Sobol(d=dimensions, scramble=True, rng=seed).random(count)


def largest_pair_correlation(points: np.ndarray) -> float:
    """Return the largest absolute Pearson correlation between two coordinates of a ``(count, dimensions)`` design, 0 for one coordinate.

    It is rounded, so that neither a comparison nor a record depends on the last bits of a CPU's arithmetic.
    """
    correlation = np.atleast_2d(np.corrcoef(points, rowvar=False))
    return round(float(np.max(np.abs(correlation - np.eye(len(correlation))))), _CORRELATION_DECIMALS)


@lru_cache(maxsize=256)
def select_scramble(design_seed: int, dimensions: int, judged: int) -> tuple[int, int, float, float]:
    """
    Return the scramble of one design: its candidate index, its seed and its largest pair correlation in the judged and in all columns.

    The candidates are ``SCRAMBLE_CANDIDATES`` seeds derived from the design seed; the first one with the smallest largest
    pair correlation over the first ``judged`` columns wins. It is judged on the first ``SCRAMBLE_POINTS`` points whatever
    count a plan requests, so point i stays the same point in every plan.
    """
    seeds = [seeding.derive_seed(design_seed, "scramble_candidate", str(index)) for index in range(SCRAMBLE_CANDIDATES)]
    designs = [design_points(seed=seed, dimensions=dimensions, count=SCRAMBLE_POINTS) for seed in seeds]
    values = [largest_pair_correlation(points[:, :judged]) for points in designs]
    index = values.index(min(values))
    return index, seeds[index], values[index], largest_pair_correlation(designs[index])


def _array_sha256(value: np.ndarray) -> str:
    """Return a stable shape-, dtype-, and byte-bound array digest."""
    contiguous = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(b"|")
    digest.update(",".join(str(length) for length in contiguous.shape).encode("ascii"))
    digest.update(b"|")
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def _design_sha256(points: np.ndarray, scramble: Mapping[str, Any]) -> str:
    """Return the digest that binds the first points of a design together with the record of its scramble choice."""
    return common.serialization.canonical_json_sha256({"points_sha256": _array_sha256(points), "scramble": dict(scramble)})


def build_sampling_plan(
    *,
    registry: Mapping[str, Mapping[str, Any]],
    case_count: int,
    design_seed: int,
    blocks: tuple[str, ...],
    block_parameters: Mapping[str, tuple[str, ...]],
) -> dict[str, Any]:
    """Bind one design over the profile-active blocks: its recipe, seed, chosen scramble, block columns and the digest of its first points.

    The scramble is judged on the columns before the airflow block, or on all columns of a design without any (steady flow).
    """
    dimensions = materials.sampling_block_dimensions(
        registry,
        blocks=blocks,
        block_parameters=block_parameters,
    )
    columns: dict[str, dict[str, Any]] = {}
    start = 0
    for block in blocks:
        columns[block] = {
            "parameters": list(block_parameters[block]),
            "effective_dimension": dimensions[block],
            "columns": [start, start + dimensions[block]],
        }
        start += dimensions[block]
    judged = (columns["airflow"]["columns"][0] if "airflow" in columns else 0) or start
    candidate_index, scramble_seed, judged_correlation, correlation = select_scramble(design_seed, start, judged)
    scramble = {
        "seed": scramble_seed,
        "candidate_index": candidate_index,
        "candidate_count": SCRAMBLE_CANDIDATES,
        "judged_point_count": SCRAMBLE_POINTS,
        "judged_column_count": judged,
        "largest_pair_correlation": {"judged_columns": judged_correlation, "all_columns": correlation},
    }
    return {
        "recipe": DESIGN_RECIPE,
        "design_seed": design_seed,
        "scramble": scramble,
        "dimensions": start,
        "digest_point_count": case_count,
        "design_sha256": _design_sha256(design_points(seed=scramble_seed, dimensions=start, count=case_count), scramble),
        "blocks": columns,
    }


def build_point_list_plan(
    *,
    design_seed: int,
    blocks: tuple[str, ...],
    block_parameters: Mapping[str, tuple[str, ...]],
    points: list[dict[str, Any]],
    point_list_sha256: str,
) -> dict[str, Any]:
    """Bind one support batch of an authored point list: its recipe, seed, list digest, block parameters and canonical points in order."""
    return {
        "recipe": POINT_LIST_DESIGN_RECIPE,
        "design_seed": design_seed,
        "point_list_sha256": point_list_sha256,
        "blocks": {block: {"parameters": list(block_parameters[block])} for block in blocks},
        "points": copy.deepcopy(points),
    }


def _interval_value(entry: Mapping[str, Any], coordinate: float, *, bounds: Mapping[str, Any]) -> float:
    """Map one unit coordinate through a selected registry-owned interval."""
    lower = float(bounds["lower"])
    upper = float(bounds["upper"])
    transform = str(entry["transform"])
    if transform in {"linear", "phase"}:
        return lower + coordinate * (upper - lower)
    if transform == "log":
        return math.exp(math.log(lower) + coordinate * (math.log(upper) - math.log(lower)))
    if transform == "logit":
        lower_t = math.log(lower / (1.0 - lower))
        upper_t = math.log(upper / (1.0 - upper))
        transformed = lower_t + coordinate * (upper_t - lower_t)
        return 1.0 / (1.0 + math.exp(-transformed))
    msg = f"Unsupported interval transform {transform!r}."
    raise ValueError(msg)


def _product_value(entry: Mapping[str, Any], coordinate: float, factors: list[Mapping[str, float]]) -> float:
    """Return the quantile ``coordinate`` of the product of two independent factors, each uniform in the entry's transform space."""
    (a, b), (c, d) = ((float(factor["lower"]), float(factor["upper"])) for factor in factors)
    if entry["transform"] == "log":
        # The logarithm of the product is the sum of two uniforms, whose density is a trapezoid with this closed-form quantile.
        short, long = sorted((max(math.log(b / a), 0.0), math.log(d / c)))
        edge_mass = short / (2.0 * long)
        if coordinate < edge_mass:
            offset = math.sqrt(2.0 * short * long * coordinate)
        elif coordinate > 1.0 - edge_mass:
            offset = short + long - math.sqrt(2.0 * short * long * (1.0 - coordinate))
        else:
            offset = coordinate * long + 0.5 * short
        return a * c * math.exp(offset)
    low, high = a * c, b * d
    for _ in range(_QUANTILE_BISECTION_STEPS):
        product = 0.5 * (low + high)
        # Below ``inner`` the first factor admits the whole second factor, above ``outer`` none of it.
        inner, outer = min(max(product / d, a), b), min(max(product / c, a), b)
        mass = ((d - c) * (inner - a) + product * math.log(outer / inner) - c * (outer - inner)) / ((b - a) * (d - c))
        low, high = (product, high) if mass < coordinate else (low, product)
    return 0.5 * (low + high)


def _fine_length_y_factors(registry: Mapping[str, Mapping[str, Any]], pair: tuple[str, str], length_x: float) -> list[Mapping[str, float]]:
    """Return the factors of a texture's fine length along y given the one along x: the common factor is uniform where x admits it."""
    shared, stretch_x = registry[pair[0]]["factors"]
    admitted = {"lower": max(shared["lower"], length_x / stretch_x["upper"]), "upper": min(shared["upper"], length_x / stretch_x["lower"])}
    return [admitted, registry[pair[1]]["factors"][1]]


def _tail_ids(name: str, count: int) -> list[str]:
    """Return the one-based ids ``NAME__tail_K`` of a scalar unit's ``count`` configured OOD tails, in authored order."""
    return [f"{name}__tail_{number}" for number in range(1, count + 1)]


def _selected_interval(
    name: str,
    entry: Mapping[str, Any],
    *,
    use_ood: bool,
    unit_case: int = 0,
    selector: Mapping[str, Any] | None = None,
) -> tuple[Mapping[str, Any], dict[str, Any] | None]:
    """Select one scalar OOD tail and report its separation: for a design case the tails in turn, for a point the one its ``selector`` band names.

    ``unit_case`` is the zero-based number of the case within its unit, so a two-tailed unit alternates, the lower tail first.
    """
    if not use_ood:
        return entry, None
    intervals = entry.get("ood", [])
    if not intervals:
        msg = f"Selected scalar OOD unit {name!r} has no configured tails."
        raise ValueError(msg)
    if selector is None:
        index = unit_case % len(intervals)
    else:
        index = _named_index(_tail_ids(name, len(intervals)), selector.get("band"), label=f"OOD band of {name!r}")
    bounds = intervals[index]
    transform = str(entry.get("transform", "linear"))
    id_lower = registry_service.transformed_coordinate(float(entry["lower"]), entry)
    id_upper = registry_service.transformed_coordinate(float(entry["upper"]), entry)
    tail_lower = registry_service.transformed_coordinate(float(bounds["lower"]), entry)
    tail_upper = registry_service.transformed_coordinate(float(bounds["upper"]), entry)
    gap = id_lower - tail_upper if float(bounds["upper"]) < float(entry["lower"]) else tail_lower - id_upper
    id_width = id_upper - id_lower
    fractions = {"transformed_gap_fraction": gap / id_width, "transformed_width_fraction": (tail_upper - tail_lower) / id_width} if id_width else {}
    return bounds, {
        "selection_kind": "scalar_interval",
        "tail_id": f"{name}__tail_{index + 1}",
        "tail_index": index,
        "transform": transform,
        "id_interval": [float(entry["lower"]), float(entry["upper"])],
        "ood_interval": [float(bounds["lower"]), float(bounds["upper"])],
        "transformed_gap": gap,
        **fractions,  # a single natural value has no width to relate its tail to
        "transform_space_distance": gap,
        "hard_boundary": bool(bounds.get("hard_boundary", False)),
    }


def _remap_interval(
    entry: Mapping[str, Any],
    coordinate: float,
    *,
    lower: float,
    upper: float,
    label: str,
) -> float:
    """Map one existing DOE coordinate through a non-empty conditional interval."""
    if lower > upper:
        msg = f"Conditional support for {label!r} is empty: lower={lower}, upper={upper}."
        raise seeding.InfeasibleDrawError(msg)
    return _interval_value(entry, coordinate, bounds={"lower": lower, "upper": upper})


def _remap_chooser(registry: Mapping[str, Mapping[str, Any]], coordinates: Mapping[str, float], kept: Mapping[str, Any]) -> _Choose:
    """Return the sampling chooser: map the DOE coordinate through its conditional interval, or refuse the kept base value of a twin outside it."""

    def choose(name: str, lower: float, upper: float) -> float:
        if name not in kept:
            return _remap_interval(registry[name], coordinates[name], lower=lower, upper=upper, label=name)
        if not lower <= kept[name] <= upper:
            message = f"The twin's unit leaves the base value {name}={kept[name]!r} no support: lower={lower}, upper={upper}."
            raise seeding.InfeasibleDrawError(message)
        return float(kept[name])

    return choose


def _condition_initial_moisture_values(
    values: dict[str, Any],
    *,
    choose: _Choose,
    bounds: Mapping[str, Mapping[str, Any]],
    family_bounds: Mapping[str, float],
    field_constraint: Mapping[str, Any],
    natural_support_departure_allowed: bool,
) -> None:
    """Enforce the supplied natural or high-tail field guard without clipping."""
    mean_name = "initial_moisture.mean_db"
    amplitude_name = "initial_moisture.amplitude_db"
    mean_bounds = bounds[mean_name]
    amplitude_bounds = bounds[amplitude_name]
    amplitude_lower = float(amplitude_bounds["lower"])
    field_upper: float | None
    if natural_support_departure_allowed:
        field_lower = float(field_constraint["minimum_db"])
        field_upper = None
        mean_upper = float(mean_bounds["upper"])
    else:
        field_lower = float(family_bounds["lower"])
        field_upper = float(family_bounds["upper"])
        mean_upper = min(float(mean_bounds["upper"]), field_upper - amplitude_lower)
    mean = choose(mean_name, max(float(mean_bounds["lower"]), field_lower + amplitude_lower), mean_upper)
    if natural_support_departure_allowed:
        amplitude_upper = min(float(amplitude_bounds["upper"]), mean - field_lower)
    else:
        if field_upper is None:
            message = "Natural initial-moisture support requires a finite upper bound."
            raise RuntimeError(message)
        amplitude_upper = min(float(amplitude_bounds["upper"]), mean - field_lower, field_upper - mean)
    amplitude = choose(amplitude_name, amplitude_lower, amplitude_upper)
    values[mean_name] = mean
    values[amplitude_name] = amplitude


def _condition_airflow_values(values: dict[str, Any], *, choose: _Choose, bounds: Mapping[str, Mapping[str, Any]], length_x: float) -> None:
    """Narrow the inlet tilt amplitude inside its support to the generator's bound, so its slope keeps at most half the drawn steepness."""
    reach = fields_service.inlet_tilt_bound(float(values["pressure_bc.steepness"]), length_x)
    values[_LINEAR_AMP] = choose(_LINEAR_AMP, max(float(bounds[_LINEAR_AMP]["lower"]), -reach), min(float(bounds[_LINEAR_AMP]["upper"]), reach))


def _select_coupled(
    name: str,
    entry: Mapping[str, Any],
    *,
    seed_base: int,
    point_index: int,
    nominal: bool = False,
) -> dict[str, Any]:
    """Select one complete coupled record from a label-derived stream, or for a point its one record as the nominal."""
    candidates = entry["sets"]
    if nominal:
        if len(candidates) != 1:
            msg = f"Coupled set {name!r} has {len(candidates)} records, so a point has no unambiguous nominal record."
            raise InfeasibleInterventionError(msg)
        return copy.deepcopy(candidates[0])
    rng = np.random.default_rng(seeding.derive_seed(seed_base, "coupled_selection", name, str(point_index), "id"))
    return copy.deepcopy(candidates[int(rng.integers(0, len(candidates)))])


def _ood_key(entry: Mapping[str, Any]) -> str | None:
    """Return the configured OOD inventory key for one typed entry."""
    return {"interval": "ood", "categorical": "ood_choices"}.get(str(entry["kind"]))


def eligible_ood_units(
    family_contract: Mapping[str, Any],
    *,
    groups: tuple[str, ...],
) -> tuple[dict[str, str], ...]:
    """Return profile-projected OOD units in canonical registry order."""
    registry = family_contract["parameter_registry"]
    units: list[dict[str, str]] = []
    for name, entry in registry.items():
        group = entry.get("ood_group")
        key = _ood_key(entry)
        if group in groups and key is not None and bool(entry.get(key)):
            units.append(
                {
                    "unit_id": name,
                    "ood_group": str(group),
                    "unit_kind": str(entry["kind"]),
                }
            )
    for name, contract in family_contract["coupled_ood_records"].items():
        group = contract["ood_group"]
        if group in groups and contract["records"]:
            units.append(
                {
                    "unit_id": name,
                    "ood_group": str(group),
                    "unit_kind": "complete_atomic_record",
                }
            )
    identifiers = [unit["unit_id"] for unit in units]
    if len(identifiers) != len(set(identifiers)):
        message = "Profile-projected OOD inventory contains duplicate unit identifiers."
        raise ValueError(message)
    return tuple(units)


def ood_tail_index(family_contract: Mapping[str, Any], assignment: Mapping[str, Any]) -> int:
    """Return the zero-based tail or record that one parameter-OOD assignment takes; a unit's cases take them in turn."""
    unit, registry = assignment["ood_unit_id"], family_contract["parameter_registry"]
    tails = registry[unit][str(_ood_key(registry[unit]))] if unit in registry else family_contract["coupled_ood_records"][unit]["records"]
    return int(assignment["ood_unit_case_index"]) % len(tails)


def ood_tail_id(family_contract: Mapping[str, Any], assignment: Mapping[str, Any]) -> str:
    """Return the id of the tail or record that one parameter-OOD assignment takes, as its case records it in ``active_record_id``."""
    unit, index = assignment["ood_unit_id"], ood_tail_index(family_contract, assignment)
    if unit in family_contract["coupled_ood_records"]:
        return str(family_contract["coupled_ood_records"][unit]["records"][index]["id"])
    return f"{unit}__{'record' if family_contract['parameter_registry'][unit]['kind'] == 'categorical' else 'tail'}_{index + 1}"


def allocate_ood_units(
    eligible_units: tuple[Mapping[str, str], ...],
    *,
    case_count: int,
    first_point: int = 0,
) -> tuple[dict[str, str], ...]:
    """Allocate slots ``first_point`` onwards in turn over the ``n`` given units, so slot i always gets unit i mod n."""
    if isinstance(case_count, bool) or not isinstance(case_count, int) or case_count < 1:
        message = "Parameter-OOD allocation requires a positive integer case count."
        raise ValueError(message)
    if not eligible_units:
        message = "Parameter-OOD allocation has no profile-eligible configured units."
        raise ValueError(message)
    return tuple(copy.deepcopy(dict(eligible_units[index % len(eligible_units)])) for index in range(first_point, first_point + case_count))


def _ood_selections(
    family_contract: Mapping[str, Any],
    assignment: Mapping[str, Any],
    *,
    policy: Mapping[str, Any],
    groups: tuple[str, ...],
) -> tuple[str, ...]:
    """Validate and return the one unit preallocated to this OOD case."""
    group = assignment["ood_group"]
    if group is None:
        return ()
    if group not in groups:
        message = f"Assigned OOD group {group!r} is not active for this profile."
        raise ValueError(message)
    by_identifier = {unit["unit_id"]: unit for unit in policy["eligible_units"]}
    # A frozen plan sorts the registry's names, so only the units are compared; their order acts in the frozen assignments alone.
    if {unit["unit_id"]: unit for unit in eligible_ood_units(family_contract, groups=groups)} != by_identifier:
        message = "Resolved parameter-OOD eligibility changed after campaign planning."
        raise ValueError(message)
    selected = assignment.get("ood_unit_id")
    if selected not in by_identifier:
        message = f"Assigned parameter-OOD unit {selected!r} is not profile eligible."
        raise ValueError(message)
    if by_identifier[selected]["ood_group"] != group:
        message = f"Assigned parameter-OOD unit {selected!r} disagrees with group {group!r}."
        raise ValueError(message)
    if assignment.get("ood_units_per_case") != 1:
        message = "Each parameter-OOD case must activate exactly one eligible unit."
        raise ValueError(message)
    return (str(selected),)


def _non_numerical_values(
    registry: Mapping[str, Mapping[str, Any]],
    *,
    selected_ood: frozenset[str],
    seed_base: int,
    point_index: int,
    selector: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, Any]]]:
    """Resolve fixed, categorical, and complete coupled registry values, with the OOD evidence of a selected categorical unit.

    A point (``selector`` is its OOD selector, empty for an ID point) takes its named OOD choice, an ID categorical's
    nominal and a coupled set's one record instead of seeded draws.
    """
    values: dict[str, Any] = {}
    selections: dict[str, str] = {}
    ood_details: dict[str, dict[str, Any]] = {}
    for name, entry in registry.items():
        kind = entry["kind"]
        if kind == "fixed":
            values[name] = float(entry["value"])
        elif kind == "categorical":
            choices = entry.get("ood_choices", []) if name in selected_ood else entry["choices"]
            if not choices:
                msg = f"Categorical parameter {name!r} has no selectable values."
                raise ValueError(msg)
            if selector is not None:
                named = selector.get("choice") if name in selected_ood else entry.get("nominal")
                index = _named_index(list(choices), named, label=f"{'OOD choice' if name in selected_ood else 'Nominal'} of {name!r}")
            else:
                rng = np.random.default_rng(seeding.derive_seed(seed_base, "categorical_selection", name, str(point_index)))
                index = int(rng.integers(0, len(choices)))
            values[name] = copy.deepcopy(choices[index])
            if name in selected_ood:
                # Categories have no transform space; an OOD choice lies at the discrete-metric distance one from every ID choice.
                ood_details[name] = {
                    "selection_kind": "categorical_choice",
                    "record_index": index,
                    "id_choices": copy.deepcopy(entry["choices"]),
                    "realized_value": copy.deepcopy(values[name]),
                    "transform_space_distance": 1.0,
                    "distance_normalization": "discrete_metric_one_per_category_change",
                }
        elif kind == "parameter_set":
            record = _select_coupled(name, entry, seed_base=seed_base, point_index=point_index, nominal=selector is not None)
            selections[name] = str(record["id"])
            overlap = set(values).intersection(record["values"])
            if overlap:
                msg = f"Coupled parameter set {name!r} conflicts with independently resolved values {sorted(overlap)}."
                raise ValueError(msg)
            values.update(record["values"])
    return values, selections, ood_details


def _block_values(
    registry: Mapping[str, Mapping[str, Any]],
    block: str,
    row: np.ndarray,
    *,
    parameters: tuple[str, ...],
    selected_ood: frozenset[str],
    unit_case: int,
    base: Mapping[str, Any],
    family_bounds: Mapping[str, float],
    initial_moisture_field_constraint: Mapping[str, Any],
    length_x: float,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Map one physical block row through typed and jointly constrained supports; a twin keeps the values of its ``base`` case beside its unit."""
    values: dict[str, Any] = {}
    coordinates_by_name: dict[str, float] = {}
    bounds_by_name: dict[str, Mapping[str, Any]] = {}
    ood_details: dict[str, dict[str, Any]] = {}
    column = 0
    for name in parameters:
        entry = registry[name]
        dimension = registry_service.effective_dimension(entry)
        coordinates = row[column : column + dimension]
        column += dimension
        if entry["kind"] == "interval":
            coordinate = float(coordinates[0])
            bounds, detail = _selected_interval(name, entry, use_ood=name in selected_ood, unit_case=unit_case)
            coordinates_by_name[name] = coordinate
            bounds_by_name[name] = bounds
            if "factors" in entry and name not in selected_ood:
                values[name] = _product_value(entry, coordinate, entry["factors"])
            else:
                values[name] = _interval_value(entry, coordinate, bounds=bounds)
            if detail is not None:
                ood_details[name] = detail
        elif dimension != 0:
            msg = f"Registry parameter {name!r} owns an unsupported numerical dimension."
            raise RuntimeError(msg)
    expected = materials.sampling_block_dimensions(
        registry,
        blocks=(block,),
        block_parameters={block: parameters},
    )[block]
    if column != expected:
        msg = f"Sampling block {block!r} consumed {column} coordinates; expected {expected}."
        raise RuntimeError(msg)
    for pair in materials.FINE_LENGTH_PAIRS:
        if pair[1] in coordinates_by_name and selected_ood.isdisjoint(pair):
            # Both natural lengths contain the common factor, so y follows its distribution given x.
            factors = _fine_length_y_factors(registry, pair, values[pair[0]])
            values[pair[1]] = _product_value(registry[pair[1]], coordinates_by_name[pair[1]], factors)
    kept = {name: copy.deepcopy(base[name]) for name in values if name in base and name not in selected_ood}
    values.update(kept)
    choose = _remap_chooser(registry, coordinates_by_name, kept)
    if block == "initial_moisture":
        _condition_initial_moisture_values(
            values,
            choose=choose,
            bounds=bounds_by_name,
            family_bounds=family_bounds,
            field_constraint=initial_moisture_field_constraint,
            natural_support_departure_allowed=bool(selected_ood.intersection(materials.INITIAL_MOISTURE_LEVEL_PARAMETERS)),
        )
    elif block == "airflow":
        _condition_airflow_values(values, choose=choose, bounds=bounds_by_name, length_x=length_x)
    for name, detail in ood_details.items():
        detail["realized_value"] = copy.deepcopy(values[name])
    return values, ood_details


def _coupled_transform_space_distance(
    registry: Mapping[str, Mapping[str, Any]],
    values: Mapping[str, float],
) -> tuple[float, dict[str, float | None]]:
    """Return normalized distance from one complete record to its ID support."""
    component_distances: dict[str, float | None] = {}
    squared = 0.0
    for component, value in values.items():
        entry = registry[component]
        if entry["kind"] != "interval":
            component_distances[component] = None
            continue
        lower_t = registry_service.transformed_coordinate(float(entry["lower"]), entry)
        upper_t = registry_service.transformed_coordinate(float(entry["upper"]), entry)
        value_t = registry_service.transformed_coordinate(float(value), entry)
        width = upper_t - lower_t
        distance = max(lower_t - value_t, value_t - upper_t, 0.0) / width
        component_distances[component] = distance
        squared += distance * distance
    result = math.sqrt(squared)
    if not math.isfinite(result) or result <= 0.0:
        msg = "Complete coupled OOD record has no positive normalized transform-space distance."
        raise ValueError(msg)
    return result, component_distances


def _apply_coupled_ood_records(
    family_contract: Mapping[str, Any],
    *,
    selected_ood: frozenset[str],
    values: dict[str, Any],
    selections: dict[str, str],
    unit_case: int = 0,
    selector: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Apply selected complete density or kinetics records atomically: for a design case in turn, for a point the one its ``selector`` names."""
    details: dict[str, dict[str, Any]] = {}
    for name, contract in family_contract["coupled_ood_records"].items():
        if name not in selected_ood:
            continue
        records = contract["records"]
        if not records:
            msg = f"Selected coupled OOD unit {name!r} has no records."
            raise ValueError(msg)
        if selector is None:
            index = unit_case % len(records)
        else:
            index = _named_index([str(record["id"]) for record in records], selector.get("record"), label=f"OOD record of {name!r}")
        record = records[index]
        components = tuple(contract["components"])
        before = {component: copy.deepcopy(values[component]) for component in components}
        values.update(copy.deepcopy(record["values"]))
        selections[name] = str(record["id"])
        supports = dict(family_contract["parameter_registry"])
        if "natural_packing_support" in contract:
            # The reference porosity of a density record is one fixed registry value; its natural range is the packing band.
            supports["eps_bed_ref"] = {"kind": "interval", "transform": "linear", **contract["natural_packing_support"]}
        transform_space_distance, component_distances = _coupled_transform_space_distance(supports, record["values"])
        details[name] = {
            "selection_kind": "complete_coupled_record",
            "record_id": record["id"],
            "record_index": index,
            "components": list(components),
            "id_row_values": before,
            "ood_record_values": copy.deepcopy(record["values"]),
            "transform_space_distance": transform_space_distance,
            "component_transform_space_distances": component_distances,
            "distance_normalization": "component_distance_to_id_support_divided_by_component_id_width",
            "metadata": copy.deepcopy(record["metadata"]),
        }
    return details


def _units(registry: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Return stable scalar and coupled-component units."""
    units: dict[str, str] = {}
    for name, entry in registry.items():
        if entry["kind"] == "parameter_set":
            units.update(entry["units"])
        else:
            units[name] = str(entry["unit"])
    return units


def _design_row(sampling: Mapping[str, Any], *, point_index: int) -> np.ndarray:
    """Return point ``point_index`` of a batch's design after checking the digest of its plan's points and scramble record."""
    if sampling["recipe"] != DESIGN_RECIPE:
        message = f"Design recipe {sampling['recipe']!r} is not the current {DESIGN_RECIPE!r}; its Source can be read but not sampled or continued."
        raise ValueError(message)
    if isinstance(point_index, bool) or not isinstance(point_index, int) or point_index < 0:
        message = "Design point index must be a non-negative integer."
        raise ValueError(message)
    scramble, digest_count = sampling["scramble"], int(sampling["digest_point_count"])
    points = design_points(seed=int(scramble["seed"]), dimensions=int(sampling["dimensions"]), count=max(digest_count, point_index + 1))
    if _design_sha256(points[:digest_count], scramble) != sampling["design_sha256"]:
        message = "Sampling design digest changed: its scramble record was altered, or the Sobol implementation no longer reproduces its points."
        raise RuntimeError(message)
    return points[point_index]


def _within(value: float, lower: float, upper: float) -> bool:
    """Return whether one value lies in a closed support up to floating-point slack at its edges."""
    slack = _SUPPORT_RELATIVE_TOLERANCE * max(1.0, abs(lower), abs(upper))
    return lower - slack <= value <= upper + slack


def _named_index(candidates: list[Any], value: Any, *, label: str) -> int:
    """Return the position of the configured candidate a point names; a boolean or an unconfigured name is refused."""
    if isinstance(value, bool) or value not in candidates:
        message = f"{label} {value!r} is not configured; configured: {candidates}."
        raise InfeasibleInterventionError(message)
    return candidates.index(value)


def _typed_value(name: str, value: Any) -> float:
    """Return one primitive value in canonical JSON form, a real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        message = f"{name!r} needs a real value, got {value!r}."
        raise InterventionError(message)
    return float(value)


def _require_support(name: str, entry: Mapping[str, Any], value: float) -> None:
    """Refuse one typed primitive value outside the support ``[lower, upper]`` of ``entry``."""
    if not math.isfinite(value) or not _within(value, float(entry["lower"]), float(entry["upper"])):
        message = f"{name}={value!r} lies outside its support [{entry['lower']}, {entry['upper']}]."
        raise InfeasibleInterventionError(message)


def _canonical_intervention_value(name: str, entry: Mapping[str, Any], value: Any) -> float:
    """Validate one intervention value against its registry ID support and return its canonical JSON form."""
    typed = _typed_value(name, value)
    _require_support(name, entry, typed)
    return typed


def _require_conditional_support(
    values: Mapping[str, Any],
    *,
    scientific_values: Mapping[str, Any],
    bounds: Mapping[str, Mapping[str, Any]] | None = None,
    natural_support_departure_allowed: bool = False,
) -> None:
    """Replay the sampling chains on resolved values, then the generator's inlet admissibility; refuse what either refuses.

    A value outside its conditional interval at fixed companions is refused up to the support slack of ``_within``. The merged
    values then pass the generator's own ``require_inlet_shape_admissible``, so every intervention admitted here passes it in
    ``_pressure_boundary``. Left to the generators are refusals that depend on a drawn field or on the node row.
    A point passes its selected ``bounds`` (the registry with its scalar OOD unit's tail) and the initial-moisture guard of
    its OOD unit.
    """
    family_contract = scientific_values["material"]
    blocks = scientific_values["sampling"]["blocks"]
    support = family_contract["parameter_registry"] if bounds is None else bounds

    def check(name: str, lower: float, upper: float) -> float:
        value = float(values[name])
        if lower > upper or not _within(value, lower, upper):
            message = f"{name}={value!r} lies outside its conditional support [{lower}, {upper}] at fixed companions."
            raise InfeasibleInterventionError(message)
        return value

    replay: dict[str, Any] = {}
    if "initial_moisture" in blocks:
        _condition_initial_moisture_values(
            replay,
            choose=check,
            bounds=support,
            family_bounds=family_contract.get("initial_moisture_bounds", {}),
            field_constraint=family_contract.get("initial_moisture_field_constraint", {}),
            natural_support_departure_allowed=natural_support_departure_allowed,
        )
    registry = family_contract["parameter_registry"]
    for pair in materials.FINE_LENGTH_PAIRS:
        # Steady flow has the lengths of the bed only, and an OOD tail of one length frees the other.
        if all(name in registry and support[name] is registry[name] for name in pair):
            admitted, stretch_y = _fine_length_y_factors(registry, pair, float(values[pair[0]]))
            check(pair[1], admitted["lower"] * stretch_y["lower"], admitted["upper"] * stretch_y["upper"])
    if "airflow" in blocks:
        length_x = float(scientific_values["grid"]["Lx"])
        _condition_airflow_values(dict(values), choose=check, bounds=support, length_x=length_x)
        try:
            fields_service.require_inlet_shape_admissible(values, length_x=length_x)
        except ValueError as error:
            message = f"The values leave the generator's inlet admissibility: {error}"
            raise InfeasibleInterventionError(message) from error


def canonical_intervention(intervention: Mapping[str, Any], *, scientific_values: Mapping[str, Any]) -> dict[str, Any]:
    """
    Return one intervention in canonical JSON form after the registry ID-support check of every declared primitive.

    Raises
    ------
    UnknownInterventionParameterError
        If a name is no sampled primitive of the batch's active blocks.
    InterventionError
        If a value has the wrong type; ``InfeasibleInterventionError`` if it leaves its registry support.

    """
    registry = scientific_values["material"]["parameter_registry"]
    active = {str(name) for plan in scientific_values["sampling"]["blocks"].values() for name in plan["parameters"]}
    return {
        name: _canonical_intervention_value(name, _sampled_entry(registry, active, name), copy.deepcopy(intervention[name]))
        for name in sorted(intervention)
    }


def _sampled_entry(registry: Mapping[str, Mapping[str, Any]], active: Collection[str], name: str) -> Mapping[str, Any]:
    """Return the registry entry of one settable primitive of the active blocks; a fixed, derived, record-owned or inactive name is refused."""
    entry = registry.get(name)
    if entry is None or name not in active or entry["kind"] != "interval":
        message = f"{name!r} is no sampled primitive of this batch's active blocks (fixed, derived, record-owned, inactive or unknown)."
        raise UnknownInterventionParameterError(message)
    return entry


def _canonical_selector(
    ood: Mapping[str, Any] | None,
    *,
    family_contract: Mapping[str, Any],
    groups: tuple[str, ...],
    authored: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return one point's OOD selector after its eligibility and form check: a scalar unit's band, a categorical choice or a record.

    The selector value must be one configured candidate (a null, a mistyped or an unknown value is refused), and the
    canonical selector holds that configured candidate, so only configured values reach the list digest.
    """
    if ood is None:
        return None
    eligible = {unit["unit_id"]: unit["unit_kind"] for unit in eligible_ood_units(family_contract, groups=groups)}
    unit = ood.get("unit")
    key = _POINT_SELECTORS.get(eligible[unit]) if isinstance(unit, str) and unit in eligible else None
    if key is None:
        message = f"OOD unit {unit!r} is no profile-eligible unit with a point form (a scalar band, a categorical choice or a coupled record)."
        raise InfeasibleInterventionError(message)
    if set(ood) != {"unit", key}:
        message = f"OOD unit {unit!r} takes exactly the one selector {key!r}, got {sorted(set(ood) - {'unit'})}."
        raise InterventionError(message)
    if key == "record":
        candidates: list[Any] = [str(record["id"]) for record in family_contract["coupled_ood_records"][unit]["records"]]
    else:
        entry = family_contract["parameter_registry"][unit]
        candidates = list(entry["ood_choices"]) if key == "choice" else _tail_ids(str(unit), len(entry["ood"]))
    named = candidates[_named_index(candidates, ood[key], label=f"OOD {key} of {unit!r}")]
    if key == "band" and unit not in authored:
        message = f"Scalar OOD unit {unit!r} needs its value in the point's values."
        raise InterventionError(message)
    overridden = sorted(set(family_contract["coupled_ood_records"].get(unit, {}).get("components", ())).intersection(authored))
    if overridden:
        message = f"The point overrides {overridden}, components of the selected record of {unit!r}."
        raise InterventionError(message)
    return {"unit": unit, key: copy.deepcopy(named)}


def canonical_point(
    point: Mapping[str, Any],
    *,
    family_contract: Mapping[str, Any],
    block_parameters: Mapping[str, tuple[str, ...]],
    groups: tuple[str, ...],
) -> dict[str, Any]:
    """
    Return one authored point as its canonical values and selector: every active block primitive authored or at its nominal.

    Parameters
    ----------
    point : Mapping[str, Any]
        Structurally valid authored point with ``values`` and an optional ``ood`` selector.
    family_contract : Mapping[str, Any]
        Profile-projected material contract whose registry owns kinds and nominals.
    block_parameters : Mapping[str, tuple[str, ...]]
        Active sampling blocks and their primitives.
    groups : tuple[str, ...]
        Profile-active OOD groups.

    Returns
    -------
    dict[str, Any]
        ``values`` (every active primitive, typed) and ``ood`` (the canonical selector or ``None``).

    Raises
    ------
    InterventionError
        If a value names no settable primitive or has the wrong type, an omitted primitive has no nominal, or the selector
        names an ineligible unit, takes the wrong or several selectors, names no configured band, choice or record (null
        included), lacks its scalar value or overrides its record; the support checks run when the point is sampled.

    """
    registry = family_contract["parameter_registry"]
    active = tuple(name for names in block_parameters.values() for name in names)
    values = {}
    for name, value in point["values"].items():
        _sampled_entry(registry, active, name)
        values[name] = _typed_value(name, value)
    selector = _canonical_selector(point.get("ood"), family_contract=family_contract, groups=groups, authored=values)
    for name in (name for name in active if name not in values and registry[name]["kind"] == "interval"):
        nominal = registry[name].get("nominal")
        if nominal is None:
            message = f"{name!r} has no configured nominal; set it in the point's values."
            raise InterventionError(message)
        values[name] = _typed_value(name, nominal)
    return {"values": dict(sorted(values.items())), "ood": selector}


def _apply_intervention(
    values: Mapping[str, Any],
    intervention: Mapping[str, Any],
    *,
    scientific_values: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the resolved values with every declared primitive replaced after support and conditional-support checks."""
    merged = {**values, **canonical_intervention(intervention, scientific_values=scientific_values)}
    _require_conditional_support(merged, scientific_values=scientific_values)
    return merged


def require_intervention_scope(
    registry: Mapping[str, Mapping[str, Any]],
    base: Mapping[str, Any],
    intervened: Mapping[str, Any],
    *,
    declared: frozenset[str],
) -> None:
    """Refuse resolved values whose differences from the base reach beyond the declared primitives and their derived dependents."""
    allowed = set(declared)
    grown = True
    while grown:
        dependents = {
            name for name, entry in registry.items() if entry["kind"] == "derived" and name not in allowed and allowed.intersection(entry["sources"])
        }
        allowed.update(dependents)
        grown = bool(dependents)
    changed = sorted(name for name in set(base) | set(intervened) if name not in allowed and base.get(name) != intervened.get(name))
    if changed:
        message = f"Intervention {sorted(declared)} also changed {changed}, which are neither declared nor derived from it."
        raise InterventionScopeError(message)


def _support_edge(feasible: Callable[[float], bool], *, inside: float, outside: float) -> float:
    """Return the feasible value closest to ``outside`` on the segment from the feasible ``inside`` by bisection."""
    if feasible(outside):
        return outside
    for _ in range(_RANGE_BISECTION_STEPS):
        middle = 0.5 * (inside + outside)
        if middle in {inside, outside}:
            break
        if feasible(middle):
            inside = middle
        else:
            outside = middle
    return inside


def feasible_range(
    config: _SamplingConfig,
    case_index: int,
    name: str,
    *,
    background: Mapping[str, Any] | None = None,
) -> tuple[float, float]:
    """
    Return the lowest and highest feasible value of one interval primitive for one case, at fixed companions.

    Parameters
    ----------
    config, case_index
        The batch and member whose resolved values are the companions.
    name : str
        Sampled interval primitive of an active block.
    background : Mapping[str, Any] | None, optional
        Intervention applied before the range is taken, for example a reference whose other rows sit at their nominal.

    Returns
    -------
    tuple[float, float]
        The feasible edges inside the registry ID support.

    Raises
    ------
    InterventionError
        If ``background`` is refused or ``name`` is no interval primitive of the batch.

    Notes
    -----
    The edges are found by bisection between the case's own value and each registry edge, accepting a value exactly when the
    intervention itself would be accepted, so they assume the feasible set at fixed companions is one interval, which holds for
    the monotone chain bounds.

    """
    sample = sample_case(config, case_index, intervention=background)
    scientific = config.scientific_values
    registry = scientific["material"]["parameter_registry"]
    active = {str(item) for plan in scientific["sampling"]["blocks"].values() for item in plan["parameters"]}
    entry = _sampled_entry(registry, active, name)

    # The predicate is the full intervention path, so an edge also satisfies the initial-moisture generation bounds.
    def feasible(value: float) -> bool:
        try:
            sample_case(config, case_index, intervention={**(background or {}), name: value})
        except InfeasibleInterventionError:
            return False
        return True

    start = float(sample.values[name])
    return (
        _support_edge(feasible, inside=start, outside=float(entry["lower"])),
        _support_edge(feasible, inside=start, outside=float(entry["upper"])),
    )


_Resolved = tuple[dict[str, Any], dict[str, str], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]


def _design_values(
    scientific_values: Mapping[str, Any],
    *,
    seed_base: int,
    point_index: int,
    selected: frozenset[str] = frozenset(),
    unit_case: int = 0,
    base: Mapping[str, Any] = MappingProxyType({}),
) -> _Resolved:
    """Resolve point ``point_index`` of a Sobol design: values, coupled selections, OOD evidence and per-block design provenance.

    A twin selects one OOD unit, which takes the tail or record of its case number ``unit_case``, and keeps the other values
    of ``base``, the natural case of the same point; it is an infeasible draw where the unit leaves one of them no support.
    """
    family_contract = scientific_values["material"]
    registry = family_contract["parameter_registry"]
    values, coupled_selections, ood_details = _non_numerical_values(
        registry,
        selected_ood=selected,
        seed_base=seed_base,
        point_index=point_index,
    )
    sampling = scientific_values["sampling"]
    point = _design_row(sampling, point_index=point_index)
    block_provenance: dict[str, dict[str, Any]] = {}
    family_bounds = family_contract.get("initial_moisture_bounds", {})
    initial_moisture_field_constraint = family_contract.get("initial_moisture_field_constraint", {})
    for block, plan in sampling["blocks"].items():
        start, stop = (int(column) for column in plan["columns"])
        row = point[start:stop]
        parameters = tuple(str(name) for name in plan["parameters"])
        numerical_block_parameters = {name for name in parameters if registry_service.effective_dimension(registry[name]) > 0}
        overlap = set(values).intersection(numerical_block_parameters)
        if overlap:
            message = f"Block {block!r} conflicts with coupled or fixed values {sorted(overlap)}."
            raise ValueError(message)
        block_values, block_ood_details = _block_values(
            registry,
            block,
            row,
            parameters=parameters,
            selected_ood=selected,
            unit_case=unit_case,
            base=base,
            family_bounds=family_bounds,
            initial_moisture_field_constraint=initial_moisture_field_constraint,
            length_x=float(scientific_values["grid"]["Lx"]),
        )
        values.update(block_values)
        ood_details.update(block_ood_details)
        block_provenance[block] = {
            "design_recipe": sampling["recipe"],
            "design_seed": sampling["design_seed"],
            "design_sha256": sampling["design_sha256"],
            "design_index": point_index,
            "columns": [start, stop],
            "unit_point": row.tolist(),
        }
    coupled_ood_details = _apply_coupled_ood_records(
        family_contract, selected_ood=selected, values=values, selections=coupled_selections, unit_case=unit_case
    )
    ood_details.update(coupled_ood_details)
    return values, coupled_selections, ood_details, block_provenance


def _point_values(scientific_values: Mapping[str, Any], *, seed_base: int, point_index: int, selected: frozenset[str]) -> _Resolved:
    """Resolve and check authored point ``point_index`` of a point-list batch, with its named OOD selection and point provenance.

    Every primitive must lie in its support (the selected tail for a scalar OOD unit), and the merged values must pass the
    intervention replay of the conditioning chains and the generator's inlet admissibility; nothing is conditioned or redrawn.
    """
    family_contract = scientific_values["material"]
    registry = family_contract["parameter_registry"]
    sampling = scientific_values["sampling"]
    point = sampling["points"][point_index]
    # Every OOD selection below is named by this selector (empty for an ID point), never drawn from a seed.
    selector = point["ood"] or {}
    unit = next(iter(selected), None)
    if selector.get("unit") != unit:
        message = f"Point {point_index} names OOD unit {selector.get('unit')!r}, but its assignment selects {sorted(selected)}."
        raise ValueError(message)
    values, coupled_selections, ood_details = _non_numerical_values(
        registry, selected_ood=selected, seed_base=seed_base, point_index=point_index, selector=selector
    )
    overlap = set(values).intersection(point["values"])
    if overlap:
        message = f"Point values conflict with coupled or fixed values {sorted(overlap)}."
        raise ValueError(message)
    bounds: dict[str, Mapping[str, Any]] = dict(registry)
    if unit is not None and unit in registry and registry[unit]["kind"] == "interval":
        tail, detail = _selected_interval(unit, registry[unit], use_ood=True, selector=selector)
        bounds[unit] = {**registry[unit], **tail}
        ood_details[unit] = {**(detail or {}), "realized_value": point["values"][unit]}
    for name, value in point["values"].items():
        _require_support(name, bounds[name], _typed_value(name, value))
    values.update(copy.deepcopy(point["values"]))
    ood_details.update(
        _apply_coupled_ood_records(family_contract, selected_ood=selected, values=values, selections=coupled_selections, selector=selector)
    )
    _require_conditional_support(
        values,
        scientific_values=scientific_values,
        bounds=bounds,
        natural_support_departure_allowed=bool(selected.intersection(materials.INITIAL_MOISTURE_LEVEL_PARAMETERS)),
    )
    provenance = {
        "design_recipe": sampling["recipe"],
        "design_seed": sampling["design_seed"],
        "point_list_sha256": sampling["point_list_sha256"],
        "design_index": point_index,
        "list_position": point["list_position"],
    }
    return values, coupled_selections, ood_details, {block: dict(provenance) for block in sampling["blocks"]}


def _twin_record(policy: Mapping[str, Any], detail: Mapping[str, Any], *, point_index: int, unit: str, tail: str) -> dict[str, Any]:
    """Return what pairs a twin with its base case: the base point, the unit, its tail and drawn value.

    ``base_case_id`` is the original case of that point, or ``None`` for a point after the originals of the test design. Whether
    the base case succeeded is known only once it is decided, so the Dataset records the pairing.
    """
    design = policy["base_design"]
    return {
        "base_design_kind": design["design_kind"],
        "base_design_index": point_index,
        "base_case_id": f"case_{design['case_index_start'] + point_index:04d}" if point_index < design["case_count"] else None,
        "unit": unit,
        "tail": tail,
        "value": copy.deepcopy(detail["realized_value"] if "realized_value" in detail else detail["ood_record_values"]),
    }


def sample_case(config: _SamplingConfig, case_index: int, *, intervention: Mapping[str, Any] | None = None) -> CaseSample:
    """
    Resolve one deterministic case from point ``design_index`` of its batch's design; a parameter-OOD case is the twin of that test point.

    A non-empty ``intervention`` (primitive name to value) replaces those primitives after the base values and coupled
    records are resolved and before derived values are, keeping the case seed and every other value; see ``InterventionError``.
    """
    config.case_id(case_index)
    assignment = config.case_assignment(case_index)
    if config.seed_base is None:
        message = f"Batch {config.batch_name!r} has no executable sampling seed."
        raise ValueError(message)
    point_index = int(assignment["design_index"])
    family_contract = config.scientific_values["material"]
    registry = family_contract["parameter_registry"]
    policy = config.scientific_values["parameter_ood"]
    policy_groups = tuple(policy["groups"])
    selected = frozenset(
        _ood_selections(
            family_contract,
            assignment,
            policy=policy,
            groups=policy_groups,
        )
    )
    twin_base: dict[str, Any] | None = None
    if config.scientific_values["sampling"]["recipe"] == POINT_LIST_DESIGN_RECIPE:
        resolved = _point_values(config.scientific_values, seed_base=config.seed_base, point_index=point_index, selected=selected)
    else:
        resolved = _design_values(config.scientific_values, seed_base=config.seed_base, point_index=point_index)
        if selected:
            twin_base = registry_service.resolve_derived_values(registry, resolved[0], defer_missing=True)
            resolved = _design_values(
                config.scientific_values,
                seed_base=config.seed_base,
                point_index=point_index,
                selected=selected,
                unit_case=assignment["ood_unit_case_index"],
                base=twin_base,
            )
    values, coupled_selections, ood_details, block_provenance = resolved
    if intervention:
        if selected:
            message = "Interventions apply to natural-support cases only."
            raise InterventionError(message)
        base_values = registry_service.resolve_derived_values(registry, values, defer_missing=True)
        values = _apply_intervention(values, intervention, scientific_values=config.scientific_values)
    values = registry_service.resolve_derived_values(
        registry,
        values,
        defer_missing=True,
    )
    if intervention:
        require_intervention_scope(registry, base_values, values, declared=frozenset(intervention))
    if "initial_moisture_bounds" in family_contract:
        try:
            materials.initial_moisture_generation_bounds(
                family_contract,
                values,
                active_ood_unit=next(iter(selected), None),
            )
        except ValueError as error:
            if not intervention:
                raise
            message = f"Intervention leaves the initial-moisture generation bounds: {error}"
            raise InfeasibleInterventionError(message) from error
    selected_units = sorted(selected)
    twin: dict[str, Any] | None = None
    if selected_units:
        if len(selected_units) != 1:
            message = "Parameter-OOD provenance requires exactly one active coordinate or complete record."
            raise ValueError(message)
        active_unit_id = selected_units[0]
        active_detail = ood_details[active_unit_id]
        transform_space_distance = active_detail.get("transform_space_distance")
        if isinstance(transform_space_distance, bool) or not isinstance(transform_space_distance, (int, float)):
            message = f"Parameter-OOD unit {active_unit_id!r} has no numeric transform-space distance."
            raise ValueError(message)
        active_record_id = active_detail.get(
            "record_id",
            active_detail.get("tail_id"),
        )
        if active_record_id is None and "record_index" in active_detail:
            record_number = int(active_detail["record_index"]) + 1
            active_record_id = f"{active_unit_id}__record_{record_number}"
        if twin_base is not None:
            twin = _twin_record(policy, active_detail, point_index=point_index, unit=active_unit_id, tail=str(active_record_id))
    else:
        active_unit_id = None
        active_record_id = None
        transform_space_distance = 0.0
    return CaseSample(
        values=values,
        units=_units(registry),
        coupled_selections=coupled_selections,
        block_provenance=block_provenance,
        ood_provenance={
            "group": assignment["ood_group"],
            "active_ood_group": assignment["ood_group"],
            "selected_units": selected_units,
            "active_unit_id": active_unit_id,
            "active_record_id": active_record_id,
            "units_per_case": assignment["ood_units_per_case"],
            "transform_space_distance": float(transform_space_distance),
            "natural_support_state": ("natural" if not selected_units else "parameter_ood"),
            "selections": ood_details,
            "twin": twin,
        },
        base_values=twin_base,
    )
