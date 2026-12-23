"""
Generation-input discovery, diagnostics, presentation, and notebook views.

Provides:
- diagnostics: immutable scientific diagnostics over admitted generation inputs
- labels: canonical-metadata-driven compact dataset presentation labels
- material_distance: distance of a plan's materials from its Train materials per property
- panel: lazy generation-input EDA panel with view-local controls
- plots: generation-input scientific tables and figures
- presentation: ordered generation-input section and view registry
- selection: shared canonical Dataset A/B and Case A/B session state
- sources: manifest-driven input-batch grouping and lazy admission
- tables: typed metadata records and table aliases of generation-input diagnostic tables
- template_comparison: paired comparison of two campaigns on the same designs
- workspace: typed plain-summary and separate-panel notebook preparation
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import generation_input_diagnostics as diagnostics
    from . import generation_input_labels as labels
    from . import generation_input_material_distance as material_distance
    from . import generation_input_panel as panel
    from . import generation_input_presentation as presentation
    from . import generation_input_selection as selection
    from . import generation_input_sources as sources
    from . import generation_input_tables as tables
    from . import generation_input_template_comparison as template_comparison
    from . import generation_input_workspace as workspace
    from . import plots

_MODULES = {
    "diagnostics": "generation_input_diagnostics",
    "labels": "generation_input_labels",
    "material_distance": "generation_input_material_distance",
    "panel": "generation_input_panel",
    "plots": "plots",
    "presentation": "generation_input_presentation",
    "selection": "generation_input_selection",
    "sources": "generation_input_sources",
    "tables": "generation_input_tables",
    "template_comparison": "generation_input_template_comparison",
    "workspace": "generation_input_workspace",
}
__all__ = [
    "diagnostics",
    "labels",
    "material_distance",
    "panel",
    "plots",
    "presentation",
    "selection",
    "sources",
    "tables",
    "template_comparison",
    "workspace",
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
