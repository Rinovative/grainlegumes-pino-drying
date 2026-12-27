"""
Training-free component checks on published reference fields.

Provides:
- drying: drying physics-term floors, the parts of the boundary term, input variants of a pointwise surrogate, and state ranges
- increments: Train-fitted scaled-increment statistics, group-weighted loss shares, and stored time steps
- plots: static figures of residual, derivative, sensitivity, balance, and mode tables, and of the measured column
- sources: read-only membership-filtered steady and transient reference-case loading
- solvers: classical solvers against the references and a measured column, the mirror symmetry of both tasks, and the inlet a step loses
- spectral: direct Fourier representation of the targets, padding fills, and spatial-stride floors
- steady: Darcy-Brinkman residual variants, backend comparison, crops, and sensitivity
- summary: decision table per task with value, measured number, threshold, reason, and status, and the settings the code fixes
- timing: physics-loss cost per derivative backend and device
- transient: water-mass and sorption balance closures and persistence gaps
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import component_checks_drying as drying
    from . import component_checks_increments as increments
    from . import component_checks_plots as plots
    from . import component_checks_solvers as solvers
    from . import component_checks_sources as sources
    from . import component_checks_spectral as spectral
    from . import component_checks_steady as steady
    from . import component_checks_summary as summary
    from . import component_checks_timing as timing
    from . import component_checks_transient as transient

_MODULES = {
    "drying": "component_checks_drying",
    "increments": "component_checks_increments",
    "plots": "component_checks_plots",
    "solvers": "component_checks_solvers",
    "sources": "component_checks_sources",
    "spectral": "component_checks_spectral",
    "steady": "component_checks_steady",
    "summary": "component_checks_summary",
    "timing": "component_checks_timing",
    "transient": "component_checks_transient",
}
__all__ = ["drying", "increments", "plots", "solvers", "sources", "spectral", "steady", "summary", "timing", "transient"]


def __getattr__(name: str) -> object:
    """Resolve one declared public name on first access."""
    module_name = _MODULES.get(name)
    if module_name is None:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    module = import_module(f"{__name__}.{module_name}")
    globals()[name] = module
    return module
