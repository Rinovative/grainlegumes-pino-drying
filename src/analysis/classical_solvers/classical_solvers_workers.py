"""Give the processes that run a solver their thread count, and name what a failed solve raises.

Responsibilities:
  - Set the thread count of every numerical library for processes started inside a block, with further environment variables
  - Name the exceptions by which a solver reports that it has no result

Design principles:
  - A numerical library reads its thread count when it loads, so only a fresh process follows the environment set here
  - The environment of the calling process is restored, whatever happens inside the block

This module does NOT:
  - Start a process or choose how many run at once
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Iterator

SOLVER_FAILURES: Final = (RuntimeError, ValueError)  # no convergence or a singular matrix; reversed air, a stride off the grid or a non-finite result
# The thread counts of OpenMP, which PyTorch follows, and of the BLAS libraries of PyTorch, NumPy and SciPy.
_THREAD_VARIABLES: Final = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@contextmanager
def worker_environment(threads: int = 1, **variables: str) -> Iterator[None]:
    """Give processes started inside ``threads`` threads per numerical library and further environment variables."""
    previous = dict(os.environ)
    os.environ.update(dict.fromkeys(_THREAD_VARIABLES, str(threads)), **variables)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(previous)
