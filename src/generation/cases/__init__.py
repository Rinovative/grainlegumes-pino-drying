"""
Deterministic Generation case planning, sampling, fields, and schedules.

Provides:
- case: scientific case identities and input-bundle construction
- config: resolved campaign and batch configuration
- fields: deterministic spatial field generation
- input_generation: canonical batch-oriented input-only generation
- admission: fail-closed raw-input admission for inspection
- sampling: case-level parameter sampling and OOD allocation
- schedule: deterministic transient boundary schedules
- selection: deterministic selected-success and replacement-deficit accounting
- seeding: stable seed derivation and the error of an infeasible draw
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import generation_cases_admission as admission
    from . import generation_cases_case as case
    from . import generation_cases_config as config
    from . import generation_cases_fields as fields
    from . import generation_cases_input as input_generation
    from . import generation_cases_sampling as sampling
    from . import generation_cases_schedule as schedule
    from . import generation_cases_seeding as seeding
    from . import generation_cases_selection as selection

_MODULES = {
    "case": "generation_cases_case",
    "config": "generation_cases_config",
    "fields": "generation_cases_fields",
    "input_generation": "generation_cases_input",
    "admission": "generation_cases_admission",
    "sampling": "generation_cases_sampling",
    "schedule": "generation_cases_schedule",
    "selection": "generation_cases_selection",
    "seeding": "generation_cases_seeding",
}
__all__ = [
    "admission",
    "case",
    "config",
    "fields",
    "input_generation",
    "sampling",
    "schedule",
    "seeding",
    "selection",
]


def __getattr__(name: str) -> object:
    """Resolve one declared public name on first access."""
    module_name = _MODULES.get(name)
    if module_name is None:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    module = import_module(f"{__name__}.{module_name}")
    globals()[name] = module
    return module
