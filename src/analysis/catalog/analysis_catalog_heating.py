"""Draw the catalog entries of the heating plans on one invented load.

Responsibilities:
  - Invent a load in the format of the heating plan files: weather, decisions with their drafts, and the course of every method
  - Declare the catalog entries of the hour view and of the comparison of the methods

Design principles:
  - A drying front moves up a bed 1.2 m wide and 0.75 m high, faster in drier inlet air; the weather follows the domain functions
  - The courses are stored like real ones: the network's by its own faster model, every other one by the model of the check

This module does NOT:
  - Claim physical results: every number is invented
  - Write files or build the catalog panel
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from src import domain
from src.analysis.evaluation import evaluation_heating_viewer as viewer
from src.analysis.evaluation import evaluation_transient_artifact as transient_artifact
from src.analysis.evaluation.evaluation_plot import evaluation_plot_heating as plots

from .analysis_catalog_entries import CatalogPlot

if TYPE_CHECKING:
    from matplotlib.figure import Figure

HOURS: Final = np.arange(169.0)
RESERVE: Final = {"network": 0.1, "solver": 0.2}  # of the time left, per method that plans
TARGET: Final = 14.0  # points
_DRIED: Final = 11.0
_WIDTH_M, _HEIGHT_M = 1.2, 0.75
_INTERVAL_H: Final = 24
_KEPT_H: Final = 4
_START_HOUR: Final = 9.0
_START_K: Final = 285.0  # of the bed, from which the inlet air warms up in the first hour
_INLET_CAP_K: Final = 313.15
_PRESSURE_PA: Final = 101325.0
_DENSITY: Final = 780.0  # dry bulk density in kg/m³
_SURFACE_SHARE: Final = 0.3
_BEST_DRAFTS: Final = 20
_FULL_HEATING_K: Final = 15.0
_PACES: Final = {"network": 1.015, "solver": 1.005}  # how fast the bed dries in the model a method plans with, against the check
_COMSOL_PACE: Final = 0.995


@dataclass(slots=True, eq=False)
class InventedLoad:
    """One load as its files hold it; ``humidity_ratio`` in kg/kg, ``start`` in points and the ``pace`` of the grain set how hard it is to dry."""

    material: str
    case_id: str
    deadline_h: float
    humidity_ratio: float = 0.0078
    start: float = 18.0
    pace: float = 1.0
    drafts: int = 300
    record: dict[str, Any] = field(init=False)
    arrays: dict[str, np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        """Invent the entry of the plan file and the course file."""
        temperature, humidity = weather = self._weather()
        x, y = self.nodes(0.025)
        arrays = {"hours": HOURS, "outside_T": temperature, "outside_humidity": humidity, "x": x, "y": y}
        damp = humidity > domain.drying_measures.DAMP_AIR_HUMIDITY
        rises = {"constant_10K": np.full(HOURS.size, 10.0), "fixed": np.where(damp, 11.0, 0.0)}
        methods: dict[str, dict[str, Any]] = {method: {} for method in (*_PACES, *rises)}
        for seed, (method, entry) in enumerate(methods.items()):
            own_pace = _PACES.get(method, 1.0)
            if method in _PACES:
                rises[method], entry["decisions"], decided = self._decide(np.random.default_rng(seed), own_pace, RESERVE[method])
                arrays |= {f"{method}__{name}": np.stack(values) for name, values in decided.items()}
            courses = {pace: self._states(rises[method], pace, x, y) for pace in {own_pace, 1.0}}
            entry.update({"rise_K": rises[method].tolist(), "solver": courses[1.0]["result"]})
            if method in _PACES:
                entry["predicted"] = courses[own_pace]["result"]
            shown = courses[own_pace if method == "network" else 1.0]
            arrays |= {f"{method}__{name}": shown[name] for name in ("times", "wet_end", "energy", "T", "moisture", "mould")}
            arrays[f"{method}__mould_max"] = 1.05 * shown["mould"].max(axis=(1, 2))  # the whole bed has a damper cell than the kept nodes
            arrays[f"{method}__inlet_T"] = self._inlet(weather, rises[method])
        source = {"material_family": self.material, "case_id": self.case_id}
        feasible = any(math.isfinite(entry["solver"]["time_h"]) for entry in methods.values())
        record = {"case_id": self.case_id, "material": self.material, "source": source, "deadline_h": self.deadline_h, "feasible": feasible}
        self.record = {**record, "methods": methods}
        self.arrays = {name: item if item.dtype == bool else item.astype(np.float32) for name, item in arrays.items()}

    @staticmethod
    def nodes(spacing: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the nodes ``x`` and ``y`` of the bed with a spacing in m."""
        return np.arange(0.0, _WIDTH_M + 1e-9, spacing), np.arange(0.0, _HEIGHT_M + 1e-9, spacing)

    def _weather(self, hour: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return the outside temperature in K and relative humidity, as assumed at ``hour`` or as they were."""
        temperature = 288.0 + 5.0 * np.cos(2.0 * np.pi * (HOURS + _START_HOUR - 15.0) / 24.0) + 2.5 * np.sin(HOURS / 23.0)
        ratio = self.humidity_ratio * (1.0 + 0.12 * np.cos((HOURS - 51.0) / 18.0))
        if hour is not None:
            temperature, ratio = domain.heating_plan.assumed_weather(temperature, ratio, hour, start_hour=_START_HOUR, pressure=_PRESSURE_PA)
        return temperature, np.minimum(domain.heating_plan.relative_humidity(temperature, ratio, pressure=_PRESSURE_PA), 0.97)

    @staticmethod
    def _inlet(weather: tuple[np.ndarray, np.ndarray], rise: np.ndarray) -> np.ndarray:
        """Return the inlet temperature under one plan or one per row of ``rise``."""
        return np.where(HOURS > 0.0, np.minimum(weather[0] + rise, _INLET_CAP_K), _START_K)

    def _course(self, weather: tuple[np.ndarray, np.ndarray], rise: np.ndarray, pace: float) -> tuple[np.ndarray, np.ndarray]:
        """Return how far the front has come and the energy at the full hours, for one plan or one per row of ``rise``."""
        heated = np.maximum(self._inlet(weather, rise) - weather[0], 0.0)[..., :-1]
        dry = 1.0 - weather[1][:-1] * np.exp(-0.06 * heated)
        before = np.zeros((*rise.shape[:-1], 1))
        steps = 0.0158 * self.pace * pace * dry, 0.08 + 0.12 * heated
        progress, energy = (np.concatenate((before, np.cumsum(step, axis=-1)), axis=-1) for step in steps)
        return progress, energy

    @staticmethod
    def _wet_share(progress: np.ndarray, height: np.ndarray | float) -> np.ndarray:
        """Return the share of the moisture still to remove at ``height`` in m, once the front has come as far as ``progress``."""
        return 1.0 / (1.0 + np.exp((_HEIGHT_M * (1.3 * progress - 0.15) - height) / 0.07))

    def _wet_end(self, progress: np.ndarray) -> np.ndarray:
        """Return the moisture of the wet end in points, that of the height with a twentieth of the bed above it."""
        return _DRIED + (self.start - _DRIED) * self._wet_share(progress, _HEIGHT_M - 0.037)

    def _end(self, progress: np.ndarray, energy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the interpolated end in h of every row, infinite without one, and the energy up to it."""
        ends = np.asarray([np.interp(-TARGET, -self._wet_end(row), HOURS, right=np.inf) for row in progress])
        return ends, np.asarray([np.interp(end, HOURS, row) for end, row in zip(ends, energy, strict=True)])

    def _decide(self, rng: np.random.Generator, pace: float, reserve: float) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, list[np.ndarray]]]:
        """Return the driven rise, and the decisions with their arrays: every day the cheapest draft in time, else full heating."""
        levels = rng.uniform(0.0, 14.0, (self.drafts, 1)) + rng.uniform(-4.0, 4.0, (self.drafts, 7))
        swing = rng.uniform(-4.0, 4.0, (self.drafts, 1)) * np.cos(2.0 * np.pi * (HOURS + _START_HOUR - 3.0) / 24.0)
        plans = np.clip(levels[:, np.minimum(HOURS // 24, 6).astype(int)] + swing, 0.0, 15.0)
        driven, decisions, rows = np.zeros(HOURS.size), [], dict[str, list[np.ndarray]]()
        for hour in range(0, HOURS.size - 1, _INTERVAL_H):
            if self._wet_end(self._course(self._weather(), driven, pace)[0])[hour] <= TARGET:
                break
            # The drafts, the running plan and last full heating, which is no candidate.
            weather = self._weather(hour)
            rises = np.where(hour > HOURS, driven, np.vstack((plans, driven, np.full(HOURS.size, _FULL_HEATING_K))))
            progress, energy = self._course(weather, rises, pace)
            ends, energies = self._end(progress, energy)
            if hour == 0:
                ends[self.drafts] = energies[self.drafts] = np.nan  # no plan runs yet
            admissible = ends[:-1] <= self.deadline_h - reserve * max(self.deadline_h - hour, 0.0)
            order = np.lexsort((energies[:-1], ~admissible))[: admissible.sum()]
            chosen = int(order[0]) if order.size else self.drafts + 1
            driven, best = rises[chosen], np.full((_BEST_DRAFTS, HOURS.size), np.nan)
            new = order[order < self.drafts][:_BEST_DRAFTS]
            best[: len(new)] = self._inlet(weather, rises[new])
            row = {
                "forecast_T": weather[0],
                "forecast_humidity": weather[1],
                "chosen_inlet_T": self._inlet(weather, driven),
                "draft_inlet_T": best,
                "draft_end": ends[:-1],
                "draft_energy": energies[:-1],
                "draft_admissible": admissible,
                "chosen_wet_end": np.where((hour <= HOURS) & (ends[chosen] >= HOURS), self._wet_end(progress[chosen]), np.nan),
            }
            for name, values in row.items():
                rows.setdefault(name, []).append(values)
            decision = {"hour": hour, "kept": chosen == self.drafts, "end_h": float(ends[chosen]), "energy_kwh": float(energies[chosen])}
            decisions.append({**decision, "mould_share": 0.3, "meets_limits": bool(ends[chosen] <= self.deadline_h)})
        return driven, decisions, rows

    def _states(self, rise: np.ndarray, pace: float, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Return the result of a driven plan and its states every fourth hour up to the first at or after its end, with fields on ``x`` and ``y``."""
        weather = self._weather()
        (progress, energy), inlet = self._course(weather, rise, pace), self._inlet(weather, rise)
        end, spent = (float(values[0]) for values in self._end(progress[None], energy[None]))
        times = np.arange(0.0, _KEPT_H * math.ceil(min(end, HOURS[-1]) / _KEPT_H) + 0.5, _KEPT_H)
        at = times.astype(int)
        share = self._wet_share(progress[at, None, None], y[None, :, None] + 0.04 * np.cos(np.pi * x / _WIDTH_M))
        temperature = inlet[at, None, None] + share * (weather[0].mean() - 1.0 - inlet[at, None, None])
        dried = (weather[1] * np.exp(-0.06 * (inlet - weather[0])))[at, None, None]
        phi = dried + share * (0.80 + 7.0 * self.humidity_ratio - dried)
        mould = np.stack([domain.drying_measures.mould_lag_used(temperature, phi, times, time) for time in times])
        fields = {"T": temperature, "phi": phi, "moisture": _DRIED + (self.start - _DRIED) * share, "mould": mould}
        result = {"time_h": end, "energy_kwh": spent, "mould_share": 1.05 * float(mould[-1].max())}
        return {"result": result, "times": times, "wet_end": self._wet_end(progress[at]), "energy": np.minimum(energy[at], spent), **fields}

    def comsol_states(self, method: str, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        """Return the states COMSOL would publish for the driven plan of ``method`` on the nodes ``x`` and ``y``."""
        course = self._states(np.asarray(self.record["methods"][method]["rise_K"]), _COMSOL_PACE, x, y)
        water = _DENSITY * course["moisture"] / (100.0 - course["moisture"])
        surface = 0.9 * water  # the surface dries first
        internal = (water - _SURFACE_SHARE * surface) / (1.0 - _SURFACE_SHARE)
        return {"times_h": course["times"], "x": x, "y": y, "T": course["T"], "phi": course["phi"], "w_surf": surface, "w_int": internal}


def invented_bed(x: np.ndarray, y: np.ndarray) -> viewer.CaseBed:
    """Return the bed of every invented load on the nodes of COMSOL's grid."""
    static = np.full((len(transient_artifact.STATIC_ORDER), y.size, x.size), _DENSITY)
    return viewer.CaseBed(static, np.full(len(transient_artifact.SCALAR_ORDER), _SURFACE_SHARE), TARGET, 0.05)


@lru_cache(maxsize=1)
def _load() -> tuple[plots.HeatingLoad, dict[str, np.ndarray]]:
    """Return the load of the entries and COMSOL's course of the network's plan."""
    invented = InventedLoad("lentil", "case_0012", 120.0)
    x, y = invented.arrays["x"], invented.arrays["y"]
    load = plots.HeatingLoad(invented.record, invented.arrays, TARGET, RESERVE, "pi-uno", None)
    return load, viewer.comsol_course(invented.comsol_states("network", x, y), invented_bed(x, y), x, y)


def _draw_hour() -> Figure:
    """Draw the third day of the network's plan with COMSOL beside it."""
    load, comsol = _load()
    return plots.plot_hour(load, "network", 53.0, comsol=comsol)


def _draw_methods() -> Figure:
    """Draw the four methods of the load."""
    return plots.plot_methods(_load()[0])


_BUILDERS: Final = "src.analysis.evaluation.evaluation_plot.evaluation_plot_heating"
ENTRIES: Final[tuple[CatalogPlot, ...]] = (
    CatalogPlot("map-plus-lines_06", "Heating plan at one hour", (f"{_BUILDERS}.plot_hour",), _draw_hour),
    CatalogPlot("time-series_10", "Heating methods of a load", (f"{_BUILDERS}.plot_methods",), _draw_methods),
)
