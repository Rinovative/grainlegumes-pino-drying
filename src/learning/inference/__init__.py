"""
Saved-run steady and transient inference reconstruction.

Provides:
- airflow: steady-run airflow of one Generation case of either task against its COMSOL reference
- context: steady model, Train scaling, split, and dataloader reconstruction
- grid: grid of a prediction, its points of full-grid fields and their bilinear restoration, for both tasks
- transient: explicit transient-drying model and physical rollout service
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import learning_inference as context
    from . import learning_inference_airflow as airflow
    from . import learning_inference_grid as grid
    from . import learning_inference_transient as transient

_MODULES = {
    "airflow": "learning_inference_airflow",
    "context": "learning_inference",
    "grid": "learning_inference_grid",
    "transient": "learning_inference_transient",
}
__all__ = ["airflow", "context", "grid", "transient"]


def __getattr__(name: str) -> object:
    """Resolve one declared public name on first access."""
    module_name = _MODULES.get(name)
    if module_name is None:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    module = import_module(f"{__name__}.{module_name}")
    globals()[name] = module
    return module
