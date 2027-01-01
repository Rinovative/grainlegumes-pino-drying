"""
Search of the fastest network of an architecture.

Provides:
- space: the one search space of a task and the config of a draw from it
- steps: the trainings that come next between the studies, from the pilot to the comparison
- study: one study over a search space, its trials and its summary
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import experiments_tuning_space as space
    from . import experiments_tuning_steps as steps
    from . import experiments_tuning_study as study

_MODULES = {
    "space": "experiments_tuning_space",
    "steps": "experiments_tuning_steps",
    "study": "experiments_tuning_study",
}
__all__ = ["space", "steps", "study"]


def __getattr__(name: str) -> object:
    """Resolve one declared public name on first access."""
    module_name = _MODULES.get(name)
    if module_name is None:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    module = import_module(f"{__name__}.{module_name}")
    globals()[name] = module
    return module
