"""
Classical numerical solvers of both tasks, the fair baseline for accuracy against cost.

Provides:
- drying: implicit finite volumes for the transient drying equations on a given velocity field
- flow: linear finite elements for the steady Darcy flow
- workers: thread count of processes that run a solver, and the exceptions of a failed solve

Imported as ``from src.analysis import classical_solvers``; it is deliberately not listed in ``src.analysis``'s surface,
because both analysis code projections hash that initializer, while only the transient one, whose artifacts run the solvers
as a pipeline condition, holds this package.
"""

from . import classical_solvers_drying as drying
from . import classical_solvers_flow as flow
from . import classical_solvers_workers as workers

__all__ = ["drying", "flow", "workers"]
