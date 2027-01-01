"""
Scientific field, moisture, permeability, physics, and task contracts.

Provides:
- drying_measures: energy, damp-air and dry-air exposure, and moisture gap of a drying case
- heating_plan: inlet temperature of a heater plan, humidity rules and the weather a planner assumes
- moist_air: moist-air properties of the transient template
- moisture: canonical dry-basis, wet-basis, and bulk-moisture conversions
- permeability: permeability representations and validation
- physics: boundary, derivative, and Brinkman operator services
- tasks: registered scientific task specifications
- time_axis: physical time axis, model-step counts, and piecewise-linear schedules
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import domain_drying_measures as drying_measures
    from . import domain_heating_plan as heating_plan
    from . import domain_moist_air as moist_air
    from . import domain_moisture as moisture
    from . import domain_permeability as permeability
    from . import domain_time_axis as time_axis
    from . import physics, tasks

_MODULES = {
    "drying_measures": "domain_drying_measures",
    "heating_plan": "domain_heating_plan",
    "moist_air": "domain_moist_air",
    "moisture": "domain_moisture",
    "permeability": "domain_permeability",
    "physics": "physics",
    "tasks": "tasks",
    "time_axis": "domain_time_axis",
}
__all__ = ["drying_measures", "heating_plan", "moist_air", "moisture", "permeability", "physics", "tasks", "time_axis"]


def __getattr__(name: str) -> object:
    """Resolve one declared public name on first access."""
    module_name = _MODULES.get(name)
    if module_name is None:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    module = import_module(f"{__name__}.{module_name}")
    globals()[name] = module
    return module
