"""Generate deterministic design-of-experiments values from one fixed scrambled Sobol design per batch.

Responsibilities:
  - Draw the points of one scrambled Sobol sequence over all profile-active block dimensions of a design, under the scramble
    of the design's candidates whose columns before the airflow block have the smallest largest pair correlation
  - Draw a coordinate that merges two factors from the distribution of their product, the two fine lengths of a texture jointly
  - Apply typed registry transforms, coupled selections, categorical OOD choices, and parameter OOD tails and records, which
    the cases of one unit take in turn
  - Condition the inlet tilt coordinate so that the tilt keeps at most half the drawn inlet steepness
  - Condition the feature-width and feature-count coordinates of a plateau inlet OOD case onto its flank support and its fitting plateaus
  - Persist the design seed, digest, block columns, point index, and selection evidence
  - Canonicalize and apply one declared field-test intervention to resolved primitives and report one primitive's feasible range at fixed companions
  - Resolve one authored point of a point-list batch: authored values over registry nominals, its named OOD selection, and
    the same value-level admission as an intervention, with the selected band and the plateau flank and count limits

Design principles:
  - Point i of a design is the i-th point of its sequence (no skip, leap or row permutation), so designs are prefix-stable
  - A design of the former recipe is a record only: no function here draws from it
  - Every per-case random stream derives from the design seed and the point index, never from the batch or campaign position
  - Coupled sets, family identity, and seeds are metadata rather than dimensions
  - Case values are independent of process ordering, concurrency, and resume
  - Sampling and intervention checks share one conditioning chain, so a feasible override is exactly a value sampling could produce
  - The intervention replay runs the generators' own value-level checks on the merged values (schedule temporal resolution
    on the knot clock, component weights and the float64 resolution of the amplitudes, inlet admissibility) and compares
    the amplitude edges exactly; only the generators refuse what depends on a drawn schedule or the node row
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
from typing import TYPE_CHECKING, Any, Final, Protocol

import numpy as np
from scipy.stats import beta as beta_distribution
from scipy.stats import qmc

from src import common
from src.generation.contracts import generation_contracts_materials as materials
from src.generation.contracts import generation_contracts_registry as registry_service

from . import generation_cases_fields as fields_service
from . import generation_cases_schedule as schedule_service
from . import generation_cases_seeding as seeding

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    # A chained conditioning step receives one parameter's conditional interval and returns its value.
    _Choose = Callable[[str, float, float], float]

# The one design recipe: scrambled Sobol, one sequence over all block dimensions in block order, point i is the i-th point.
DESIGN_RECIPE: Final = "scrambled_sobol_single_sequence_v2"
# The recipe before the scramble choice, the merged coordinates and the named OOD units: its Sources are read, never drawn from.
FORMER_DESIGN_RECIPE: Final = "scrambled_sobol_single_sequence"
SOBOL_DESIGN_RECIPES: Final = frozenset({DESIGN_RECIPE, FORMER_DESIGN_RECIPE})
# Each design takes, of this many scrambles derived from its seed, the one whose first points have the smallest largest pair
# correlation before the airflow block. The late columns are left out, because one of their pairs correlates by about 0.75
# under every scramble and would decide alone.
SCRAMBLE_CANDIDATES: Final = 64
SCRAMBLE_POINTS: Final = 128
_CORRELATION_DECIMALS: Final = 6
# The authored recipe: point i of a support batch is the i-th authored point of that batch, its values frozen in the plan.
POINT_LIST_DESIGN_RECIPE: Final = "authored_point_list"
# The one selector key a point's OOD unit takes, by unit kind; a simplex unit has no point form.
_POINT_SELECTORS: Final = {"interval": "band", "integer": "band", "categorical": "choice", "complete_atomic_record": "record"}
# Primitive kinds an intervention may set; fixed, derived, categorical and coupled entries are never set directly.
_INTERVENABLE_KINDS: Final = frozenset({"interval", "integer", "simplex"})
# Relative slack for comparing an intervention value with a support edge computed in floating point.
_SUPPORT_RELATIVE_TOLERANCE: Final = 1e-12
# The amplitude edges close the inlet envelopes that the schedule generator checks exactly on every attempt, and the chain
# is their only value-level authority, so the replay compares these two without slack.
_EXACT_EDGE_PARAMETERS: Final = frozenset({"T_in_amp", "omega_in_amp"})
_RANGE_BISECTION_STEPS: Final = 64
_QUANTILE_BISECTION_STEPS: Final = 64
# The plateau inlet OOD unit (a categorical width) conditions the feature-width coordinate onto its flank support and the
# feature-count coordinate onto the plateaus that fit side by side, each W + 4 sigma_flank wide, so plateaus never touch.
_PLATEAU_WIDTH: Final = "pressure_bc.plateau_width"
_FEATURE_SIGMA: Final = "pressure_bc.feature_sigma"
_FEATURE_COUNT: Final = "pressure_bc.feature_count"
_PLATEAU_FLANK_MAX: Final = "pressure_bc.plateau_flank_max"
_PLATEAU_FLANK_SIGMAS: Final = 4.0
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
    """One resolved case-level scientific sample and complete DOE evidence."""

    values: dict[str, Any]
    units: dict[str, str]
    coupled_selections: dict[str, str]
    block_provenance: dict[str, dict[str, Any]]
    ood_provenance: dict[str, Any]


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
    if transform == "linear":
        return lower + coordinate * (upper - lower)
    if transform == "log":
        return math.exp(math.log(lower) + coordinate * (math.log(upper) - math.log(lower)))
    if transform == "logit":
        lower_t = math.log(lower / (1.0 - lower))
        upper_t = math.log(upper / (1.0 - upper))
        transformed = lower_t + coordinate * (upper_t - lower_t)
        return 1.0 / (1.0 + math.exp(-transformed))
    if transform == "phase":
        return (lower + coordinate * (upper - lower)) % (2.0 * math.pi)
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


def _integer_value(coordinate: float, *, bounds: Mapping[str, Any]) -> int:
    """Map one unit coordinate onto a selected inclusive integer interval."""
    lower = int(bounds["lower"])
    upper = int(bounds["upper"])
    width = upper - lower + 1
    return lower + min(math.floor(coordinate * width), width - 1)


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
    return bounds, {
        "selection_kind": "scalar_interval",
        "tail_id": f"{name}__tail_{index + 1}",
        "tail_index": index,
        "transform": transform,
        "id_interval": [float(entry["lower"]), float(entry["upper"])],
        "ood_interval": [float(bounds["lower"]), float(bounds["upper"])],
        "transformed_gap": gap,
        "transform_space_distance": gap,
        "transformed_gap_fraction": gap / id_width,
        "transformed_width_fraction": (tail_upper - tail_lower) / id_width,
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
        raise ValueError(msg)
    return _interval_value(entry, coordinate, bounds={"lower": lower, "upper": upper})


def _remap_chooser(registry: Mapping[str, Mapping[str, Any]], coordinates: Mapping[str, float]) -> _Choose:
    """Return the sampling chooser: map each DOE coordinate through its conditional interval."""

    def choose(name: str, lower: float, upper: float) -> float:
        return _remap_interval(registry[name], coordinates[name], lower=lower, upper=upper, label=name)

    return choose


def _condition_operation_values(
    values: dict[str, Any],
    *,
    choose: _Choose,
    bounds: Mapping[str, Mapping[str, Any]],
    fixed: Mapping[str, Any],
) -> None:
    """Condition the complete exact-amplitude schedule inside physical support, one chained parameter at a time."""
    temperature_base_bounds = bounds["T_in_base"]
    temperature_amplitude_bounds = bounds["T_in_amp"]
    humidity_base_bounds = bounds["omega_in_base"]
    humidity_amplitude_bounds = bounds["omega_in_amp"]
    ambient_bounds = bounds["T_amb"]
    temperature_amplitude_lower = float(temperature_amplitude_bounds["lower"])
    humidity_amplitude_lower = float(humidity_amplitude_bounds["lower"])
    pressure = float(fixed["p_ref"])

    minimum_source_humidity = float(humidity_base_bounds["lower"]) + humidity_amplitude_lower
    minimum_source_temperature = float(
        schedule_service.humidity_ratio_dew_point_temperature(
            np.asarray([minimum_source_humidity], dtype=np.float64),
            pressure=pressure,
        )[0]
    )
    maximum_feasible_temperature_base = min(
        float(temperature_base_bounds["upper"]),
        float(fixed["T_in_max"]) - temperature_amplitude_lower,
    )
    ambient = choose(
        "T_amb",
        max(float(ambient_bounds["lower"]), minimum_source_temperature),
        min(
            float(ambient_bounds["upper"]),
            maximum_feasible_temperature_base - temperature_amplitude_lower,
        ),
    )
    values["T_amb"] = ambient

    temperature_base = choose(
        "T_in_base",
        max(
            float(temperature_base_bounds["lower"]),
            float(fixed["T_in_min"]) + temperature_amplitude_lower,
            ambient + temperature_amplitude_lower,
        ),
        maximum_feasible_temperature_base,
    )
    temperature_amplitude = choose(
        "T_in_amp",
        temperature_amplitude_lower,
        min(
            float(temperature_amplitude_bounds["upper"]),
            temperature_base - float(fixed["T_in_min"]),
            float(fixed["T_in_max"]) - temperature_base,
            temperature_base - ambient,
        ),
    )
    values["T_in_base"] = temperature_base
    values["T_in_amp"] = temperature_amplitude

    temperature_minimum = temperature_base - temperature_amplitude
    temperature_maximum = temperature_base + temperature_amplitude
    inlet_humidity_minimum = float(
        schedule_service.relative_humidity_to_humidity_ratio(
            np.asarray([float(fixed["phi_operational_min"])], dtype=np.float64),
            np.asarray([temperature_maximum], dtype=np.float64),
            pressure=pressure,
        )[0]
    )
    inlet_humidity_maximum = float(
        schedule_service.relative_humidity_to_humidity_ratio(
            np.asarray([float(fixed["phi_operational_max"])], dtype=np.float64),
            np.asarray([temperature_minimum], dtype=np.float64),
            pressure=pressure,
        )[0]
    )
    source_humidity_maximum = float(
        schedule_service.relative_humidity_to_humidity_ratio(
            np.ones(1, dtype=np.float64),
            np.asarray([ambient], dtype=np.float64),
            pressure=pressure,
        )[0]
    )
    humidity_operational_lower = max(float(fixed["omega_min"]), inlet_humidity_minimum)
    humidity_operational_upper = min(
        float(fixed["omega_max"]),
        inlet_humidity_maximum,
        source_humidity_maximum,
    )
    humidity_base = choose(
        "omega_in_base",
        max(
            float(humidity_base_bounds["lower"]),
            humidity_operational_lower + humidity_amplitude_lower,
        ),
        min(
            float(humidity_base_bounds["upper"]),
            humidity_operational_upper - humidity_amplitude_lower,
        ),
    )
    humidity_amplitude = choose(
        "omega_in_amp",
        humidity_amplitude_lower,
        min(
            float(humidity_amplitude_bounds["upper"]),
            humidity_base - humidity_operational_lower,
            humidity_operational_upper - humidity_base,
        ),
    )
    values["omega_in_base"] = humidity_base
    values["omega_in_amp"] = humidity_amplitude

    duration_name = "schedule.event_duration_rel"
    width_name = "schedule.event_width_rel"
    duration_bounds = bounds[duration_name]
    width_bounds = bounds[width_name]
    width_lower = float(width_bounds["lower"])
    duration_lower = max(float(duration_bounds["lower"]), 2.0 * width_lower)
    duration = choose(duration_name, duration_lower, float(duration_bounds["upper"]))
    width = choose(width_name, width_lower, min(float(width_bounds["upper"]), 0.5 * duration))
    values[duration_name] = duration
    values[width_name] = width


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


def _simplex_value(
    entry: Mapping[str, Any],
    coordinates: np.ndarray,
    *,
    ood_index: int | None,
    seed: int,
) -> tuple[dict[str, float], float | None]:
    """Map two coordinates through the binding truncated Dirichlet simplex."""
    components = tuple(entry["components"])
    alpha = np.asarray(entry["alpha"], dtype=np.float64)
    clipped = np.clip(np.asarray(coordinates, dtype=np.float64), np.finfo(np.float64).eps, 1.0 - np.finfo(np.float64).eps)
    first = float(beta_distribution.ppf(clipped[0], alpha[0], np.sum(alpha[1:])))
    second_fraction = float(beta_distribution.ppf(clipped[1], alpha[1], alpha[2]))
    id_weights = np.asarray(
        [first, (1.0 - first) * second_fraction, (1.0 - first) * (1.0 - second_fraction)],
        dtype=np.float64,
    )
    minimum = float(entry["minimum_each"])
    maximum = float(entry["maximum_each"])
    if np.any((id_weights < minimum) | (id_weights > maximum)):
        random = np.random.default_rng(seed)
        for _ in range(10000):
            candidate = random.dirichlet(alpha)
            if np.all((candidate >= minimum) & (candidate <= maximum)):
                id_weights = candidate
                break
        else:
            msg = "Could not draw a feasible truncated Dirichlet simplex vector."
            raise RuntimeError(msg)
    if ood_index is None:
        return ({name: float(id_weights[index]) for index, name in enumerate(components)}, None)
    values = entry.get("ood_values", [])
    if not values:
        msg = "Selected simplex OOD unit has no configured OOD vector."
        raise ValueError(msg)
    selected = copy.deepcopy(values[ood_index % len(values)])
    ood_weights = np.asarray([selected[name] for name in components], dtype=np.float64)
    gap = float(np.linalg.norm(ood_weights - id_weights))
    if not math.isfinite(gap) or gap <= 0.0:
        msg = "Selected simplex OOD vector has no simplex-coordinate separation from its ID block row."
        raise ValueError(msg)
    return selected, gap


def _select_coupled(
    name: str,
    entry: Mapping[str, Any],
    *,
    seed_base: int,
    point_index: int,
    use_ood: bool,
    nominal: bool = False,
) -> dict[str, Any]:
    """Select one complete coupled record from a label-derived stream, or for a point its one ID record as the nominal."""
    if entry["kind"] != "parameter_set":
        message = f"Coupled selection {name!r} must be one parameter_set."
        raise ValueError(message)
    candidates = entry.get("ood_sets", []) if use_ood else entry["sets"]
    if not candidates:
        msg = f"Selected coupled unit {name!r} has no {'OOD' if use_ood else 'ID'} records."
        raise ValueError(msg)
    if nominal:
        if len(candidates) != 1:
            msg = f"Coupled set {name!r} has {len(candidates)} ID records, so a point has no unambiguous nominal record."
            raise InfeasibleInterventionError(msg)
        return copy.deepcopy(candidates[0])
    rng = np.random.default_rng(seeding.derive_seed(seed_base, "coupled_selection", name, str(point_index), "ood" if use_ood else "id"))
    return copy.deepcopy(candidates[int(rng.integers(0, len(candidates)))])


def _ood_key(entry: Mapping[str, Any]) -> str | None:
    """Return the configured OOD inventory key for one typed entry."""
    return {
        "interval": "ood",
        "integer": "ood",
        "categorical": "ood_choices",
        "simplex": "ood_values",
        "parameter_set": "ood_sets",
    }.get(str(entry["kind"]))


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


def named_ood_units(family_contract: Mapping[str, Any], *, groups: tuple[str, ...], names: Sequence[str]) -> tuple[dict[str, str], ...]:
    """Return the OOD units ``names`` in the order named; a name that is no profile-eligible unit of the material is refused."""
    eligible = {unit["unit_id"]: unit for unit in eligible_ood_units(family_contract, groups=groups)}
    unknown = [name for name in names if name not in eligible]
    if unknown:
        message = f"Parameter-OOD units {unknown} are not profile eligible; eligible: {list(eligible)}."
        raise ValueError(message)
    return tuple(eligible[name] for name in names)


def allocate_ood_units(
    eligible_units: tuple[Mapping[str, str], ...],
    *,
    case_count: int,
    first_point: int = 0,
) -> tuple[dict[str, str], ...]:
    """Allocate design points ``first_point`` onwards in turn over the ``n`` given units, so point i always gets unit i mod n."""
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
    planned = policy["eligible_units"]
    if list(named_ood_units(family_contract, groups=groups, names=[unit["unit_id"] for unit in planned])) != planned:
        message = "Resolved parameter-OOD eligibility changed after campaign planning."
        raise ValueError(message)
    by_identifier = {unit["unit_id"]: unit for unit in planned}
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
    nominal and a coupled set's one ID record instead of seeded draws.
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
            record = _select_coupled(
                name, entry, seed_base=seed_base, point_index=point_index, use_ood=name in selected_ood, nominal=selector is not None
            )
            selections[name] = str(record["id"])
            overlap = set(values).intersection(record["values"])
            if overlap:
                msg = f"Coupled parameter set {name!r} conflicts with independently resolved values {sorted(overlap)}."
                raise ValueError(msg)
            values.update(record["values"])
    return values, selections, ood_details


def _plateau_count_support(bounds: Mapping[str, Any], *, width: float, sigma: float, length_x: float) -> tuple[int, int]:
    """Return the authored feature counts whose plateaus, each ``width + 4 sigma`` wide, fit side by side on the inlet (at least the lower bound)."""
    fitting = math.floor(length_x / (width + _PLATEAU_FLANK_SIGMAS * sigma))
    lower = int(bounds["lower"])
    return lower, max(lower, min(int(bounds["upper"]), fitting))


def _block_values(
    registry: Mapping[str, Mapping[str, Any]],
    block: str,
    row: np.ndarray,
    *,
    parameters: tuple[str, ...],
    selected_ood: frozenset[str],
    unit_case: int,
    seed_base: int,
    point_index: int,
    fixed: Mapping[str, Any],
    family_bounds: Mapping[str, float],
    initial_moisture_field_constraint: Mapping[str, Any],
    resolved: Mapping[str, Any],
    length_x: float,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Map one physical block row through typed and jointly constrained supports, given the values ``resolved`` before it."""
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
        if entry["kind"] in {"interval", "integer"}:
            coordinate = float(coordinates[0])
            bounds, detail = _selected_interval(name, entry, use_ood=name in selected_ood, unit_case=unit_case)
            coordinates_by_name[name] = coordinate
            bounds_by_name[name] = bounds
            if "factors" in entry and name not in selected_ood:
                values[name] = _product_value(entry, coordinate, entry["factors"])
            elif entry["kind"] == "interval":
                values[name] = _interval_value(entry, coordinate, bounds=bounds)
            else:
                values[name] = _integer_value(coordinate, bounds=bounds)
            if detail is not None:
                ood_details[name] = detail
        elif entry["kind"] == "simplex":
            ood_index = unit_case % max(1, len(entry.get("ood_values", []))) if name in selected_ood else None
            simplex_values, transform_space_distance = _simplex_value(
                entry,
                coordinates,
                ood_index=ood_index,
                seed=seeding.derive_seed(seed_base, "truncated_dirichlet", name, str(point_index)),
            )
            values[name] = simplex_values
            if ood_index is not None:
                ood_details[name] = {
                    "selection_kind": "complete_simplex",
                    "record_index": ood_index,
                    "values": copy.deepcopy(values[name]),
                    "transform_space_distance": transform_space_distance,
                }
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
            # Both natural lengths contain the common factor, so y follows its distribution given x; beside an OOD length it keeps its marginal.
            factors = _fine_length_y_factors(registry, pair, values[pair[0]])
            values[pair[1]] = _product_value(registry[pair[1]], coordinates_by_name[pair[1]], factors)
    if _PLATEAU_WIDTH in selected_ood and _FEATURE_SIGMA in coordinates_by_name:
        # The plateau OOD unit reuses the feature-width coordinate for its flank sigma, on the lower part of that support.
        values[_FEATURE_SIGMA] = _remap_interval(
            registry[_FEATURE_SIGMA],
            coordinates_by_name[_FEATURE_SIGMA],
            lower=float(bounds_by_name[_FEATURE_SIGMA]["lower"]),
            upper=float(registry[_PLATEAU_FLANK_MAX]["value"]),
            label=_FEATURE_SIGMA,
        )
        # Without redraw, the count coordinate maps onto the authored counts whose plateaus fit side by side on the inlet.
        lower, upper = _plateau_count_support(
            bounds_by_name[_FEATURE_COUNT], width=float(resolved[_PLATEAU_WIDTH]), sigma=values[_FEATURE_SIGMA], length_x=length_x
        )
        values[_FEATURE_COUNT] = _integer_value(coordinates_by_name[_FEATURE_COUNT], bounds={"lower": lower, "upper": upper})
    if block == "operation":
        _condition_operation_values(
            values,
            choose=_remap_chooser(registry, coordinates_by_name),
            bounds=bounds_by_name,
            fixed=fixed,
        )
    elif block == "initial_moisture":
        _condition_initial_moisture_values(
            values,
            choose=_remap_chooser(registry, coordinates_by_name),
            bounds=bounds_by_name,
            family_bounds=family_bounds,
            field_constraint=initial_moisture_field_constraint,
            natural_support_departure_allowed=bool(selected_ood.intersection(materials.INITIAL_MOISTURE_LEVEL_PARAMETERS)),
        )
    elif block == "airflow":
        _condition_airflow_values(values, choose=_remap_chooser(registry, coordinates_by_name), bounds=bounds_by_name, length_x=length_x)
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


def _typed_value(name: str, entry: Mapping[str, Any], value: Any) -> Any:
    """Return one primitive value in canonical JSON form: a complete real simplex, a real integer or a real number."""
    if entry["kind"] == "simplex":
        components = tuple(str(component) for component in entry["components"])
        if (
            not isinstance(value, dict)
            or set(value) != set(components)
            or any(isinstance(weight, bool) or not isinstance(weight, (int, float)) for weight in value.values())
        ):
            message = f"Simplex {name!r} must set exactly the components {list(components)} to real numbers."
            raise InterventionError(message)
        return {component: float(value[component]) for component in components}
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (entry["kind"] == "integer" and not isinstance(value, int)):
        message = f"{name!r} needs a {'integer' if entry['kind'] == 'integer' else 'real'} value, got {value!r}."
        raise InterventionError(message)
    return int(value) if entry["kind"] == "integer" else float(value)


def _require_support(name: str, entry: Mapping[str, Any], value: Any) -> None:
    """Refuse one typed primitive value outside its support: per simplex component, else ``[lower, upper]`` of ``entry``."""
    if entry["kind"] == "simplex":
        lower, upper = float(entry["minimum_each"]), float(entry["maximum_each"])
        if not all(math.isfinite(weight) and _within(weight, lower, upper) for weight in value.values()):
            message = f"Simplex {name!r}={value} leaves its support [{lower}, {upper}] per component."
            raise InfeasibleInterventionError(message)
    elif not math.isfinite(value) or not _within(value, float(entry["lower"]), float(entry["upper"])):
        message = f"{name}={value!r} lies outside its support [{entry['lower']}, {entry['upper']}]."
        raise InfeasibleInterventionError(message)


def _canonical_intervention_value(name: str, entry: Mapping[str, Any], value: Any) -> Any:
    """Validate one intervention value against its registry ID support and return its canonical JSON form."""
    typed = _typed_value(name, entry, value)
    _require_support(name, entry, typed)
    return typed


def _require_conditional_support(
    values: Mapping[str, Any],
    *,
    scientific_values: Mapping[str, Any],
    bounds: Mapping[str, Mapping[str, Any]] | None = None,
    natural_support_departure_allowed: bool = False,
) -> None:
    """Replay the sampling chains on resolved values, then the generators' value-level checks; refuse what either refuses.

    A value outside its conditional interval at fixed companions is refused up to the support slack of ``_within``, except
    the amplitude edges ``T_in_amp`` and ``omega_in_amp``, which are compared exactly because the schedule generator checks
    their envelopes exactly. The merged values then pass the generators' own value-level checks (``validate_component_weights``,
    ``validate_temporal_resolution`` on the schedule knot clock, ``validate_amplitude_resolution``,
    ``require_inlet_shape_admissible``), so every intervention admitted here passes them in ``generate_schedule`` and
    ``_pressure_boundary``. Left to the generators are refusals that depend on a drawn schedule attempt or on the node row.
    A point passes its selected ``bounds`` (the registry with its scalar OOD unit's tail) and the initial-moisture guard of
    its OOD unit.
    """
    family_contract = scientific_values["material"]
    blocks = scientific_values["sampling"]["blocks"]
    support = family_contract["parameter_registry"] if bounds is None else bounds

    def check(name: str, lower: float, upper: float) -> float:
        value = float(values[name])
        inside = lower <= value <= upper if name in _EXACT_EDGE_PARAMETERS else _within(value, lower, upper)
        if lower > upper or not inside:
            message = f"{name}={value!r} lies outside its conditional support [{lower}, {upper}] at fixed companions."
            raise InfeasibleInterventionError(message)
        return value

    replay: dict[str, Any] = {}
    if "operation" in blocks:
        _condition_operation_values(replay, choose=check, bounds=support, fixed=scientific_values["scientific_fixed_values"])
        # The schedule knots follow common.schedule_time when it is authored, as at case input preparation.
        try:
            schedule_service.validate_temporal_resolution(values, scientific_values.get("schedule_time", scientific_values["time"]))
            schedule_service.validate_component_weights(values["schedule.component_weights"])
            schedule_service.validate_amplitude_resolution(values)
        except ValueError as error:
            message = f"The values leave the schedule generator's value-level checks: {error}"
            raise InfeasibleInterventionError(message) from error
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
    if entry is None or name not in active or entry["kind"] not in _INTERVENABLE_KINDS:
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
    """Return one point's OOD selector after its eligibility and form check: a scalar unit's band, a plateau choice or a record.

    The selector value must be one configured candidate (a null, a mistyped or an unknown value is refused), and the
    canonical selector holds that configured candidate, so only configured values reach the list digest.
    """
    if ood is None:
        return None
    eligible = {unit["unit_id"]: unit["unit_kind"] for unit in eligible_ood_units(family_contract, groups=groups)}
    unit = ood.get("unit")
    key = _POINT_SELECTORS.get(eligible[unit]) if isinstance(unit, str) and unit in eligible else None
    if key is None:
        message = f"OOD unit {unit!r} is no profile-eligible unit with a point form (a scalar band, a plateau choice or a coupled record)."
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
    values = {name: _typed_value(name, _sampled_entry(registry, active, name), copy.deepcopy(point["values"][name])) for name in point["values"]}
    selector = _canonical_selector(point.get("ood"), family_contract=family_contract, groups=groups, authored=values)
    for name in (name for name in active if name not in values and registry[name]["kind"] in _INTERVENABLE_KINDS):
        nominal = registry[name].get("nominal")
        if registry[name]["kind"] == "integer" and isinstance(nominal, float) and nominal.is_integer():
            nominal = int(nominal)
        if nominal is None:
            message = f"{name!r} has no configured nominal; set it in the point's values."
            raise InterventionError(message)
        values[name] = _typed_value(name, registry[name], copy.deepcopy(nominal))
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
    Return the lowest and highest feasible value of one interval or integer primitive for one case, at fixed companions.

    Parameters
    ----------
    config, case_index
        The batch and member whose resolved values are the companions.
    name : str
        Sampled interval or integer primitive of an active block.
    background : Mapping[str, Any] | None, optional
        Intervention applied before the range is taken, for example a reference whose other rows sit at their nominal.

    Returns
    -------
    tuple[float, float]
        The feasible edges inside the registry ID support; integers return their registry bounds, which no chain conditions.

    Raises
    ------
    InterventionError
        If ``background`` is refused or ``name`` is no interval or integer primitive of the batch.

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
    entry = registry.get(name)
    if entry is None or name not in active or entry["kind"] not in {"interval", "integer"}:
        message = f"Feasible ranges exist for interval and integer primitives only, not {name!r}."
        raise UnknownInterventionParameterError(message)
    if entry["kind"] == "integer":
        return float(entry["lower"]), float(entry["upper"])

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


def _design_values(scientific_values: Mapping[str, Any], *, seed_base: int, point_index: int, selected: frozenset[str], unit_case: int) -> _Resolved:
    """Resolve point ``point_index`` of a Sobol design: values, coupled selections, OOD evidence and per-block design provenance.

    A selected OOD unit takes the tail or record of its case number ``unit_case``, whatever point gives the coordinates.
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
            seed_base=seed_base,
            point_index=point_index,
            fixed=scientific_values["scientific_fixed_values"],
            family_bounds=family_bounds,
            initial_moisture_field_constraint=initial_moisture_field_constraint,
            resolved=values,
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

    Every primitive must lie in its support (the selected tail for a scalar OOD unit), a plateau point inside its flank
    and fitting-count limits, and the merged values must pass the intervention replay of the conditioning chains and the
    generators' value-level checks; nothing is conditioned or redrawn.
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
    if unit is not None and unit in registry and registry[unit]["kind"] in {"interval", "integer"}:
        tail, detail = _selected_interval(unit, registry[unit], use_ood=True, selector=selector)
        bounds[unit] = {**registry[unit], **tail}
        ood_details[unit] = {**(detail or {}), "realized_value": point["values"][unit]}
    for name, value in point["values"].items():
        _require_support(name, bounds[name], _typed_value(name, registry[name], value))
    values.update(copy.deepcopy(point["values"]))
    if _PLATEAU_WIDTH in selected and _FEATURE_SIGMA in values:
        sigma, count = float(values[_FEATURE_SIGMA]), int(values[_FEATURE_COUNT])
        _require_support(_FEATURE_SIGMA, {**bounds[_FEATURE_SIGMA], "upper": float(values[_PLATEAU_FLANK_MAX])}, sigma)
        width, length_x = float(values[_PLATEAU_WIDTH]), float(scientific_values["grid"]["Lx"])
        lower, upper = _plateau_count_support(bounds[_FEATURE_COUNT], width=width, sigma=sigma, length_x=length_x)
        if not lower <= count <= upper:
            message = f"{_FEATURE_COUNT}={count} leaves [{lower}, {upper}], the counts whose plateaus of width {width} m fit side by side."
            raise InfeasibleInterventionError(message)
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


def sample_case(config: _SamplingConfig, case_index: int, *, intervention: Mapping[str, Any] | None = None) -> CaseSample:
    """
    Resolve one deterministic case from point ``design_index`` of its batch's design.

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
    if config.scientific_values["sampling"]["recipe"] == POINT_LIST_DESIGN_RECIPE:
        resolved = _point_values(config.scientific_values, seed_base=config.seed_base, point_index=point_index, selected=selected)
    else:
        unit_case = assignment.get("ood_unit_case_index", 0)  # a natural case is dealt no unit, so the number selects nothing
        resolved = _design_values(
            config.scientific_values, seed_base=config.seed_base, point_index=point_index, selected=selected, unit_case=unit_case
        )
    values, coupled_selections, ood_details, block_provenance = resolved
    if "schedule.component_weights" in values:
        simplex = values["schedule.component_weights"]
        if not isinstance(simplex, dict):
            message = "schedule.component_weights did not resolve to a complete simplex mapping."
            raise TypeError(message)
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
        },
    )
