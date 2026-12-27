"""Load one current-schema steady artifact case for every evaluation plot and viewer.

Responsibilities:
  - Read an NPZ payload only from bytes whose digest equals the recorded one, and match its case identity to its table row
  - Keep the non-finite prediction values of a NONFINITE case as gaps instead of failing presentation
  - Expose coordinates, learned outputs, permeability, pressure boundary, and residuals uniformly

Design principles:
  - One reader serves static figures, widgets, outliers, and W&B renderers
  - The artifact writer checks the payload content; the digest binds it, so the reader does not check it again
  - Learned output fields remain separate from optional derived artifact fields
  - Full-grid residual arrays remain distinct from cropped scalar diagnostics

This module does NOT:
  - Admit raw Parquet tables or validate cross-artifact provenance compatibility
  - Read transient sequence payloads
  - Aggregate cases or answer plot-specific scientific questions
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.analysis.artifacts import contracts

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .evaluation_session import EvaluationSession
    from .evaluation_tables import SteadyTable

_CASE_IDENTITY = ("case_index", "source_index", "split_local_index")
_RESIDUAL_NAMES = ("Rx", "Ry", "flux_balance")


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """
    Store one steady artifact case.

    Parameters
    ----------
    case_index, source_index : int
        Exact identities shared by the Parquet row and the NPZ payload.
    fields, units : tuple[str, ...]
        Learned TaskSpec output fields and physical units in declared order.
    prediction, reference, error : numpy.ndarray
        Learned-output arrays with shape ``(field, y, x)``; ``error`` is prediction minus reference.
    coordinates : numpy.ndarray
        Physical coordinate grids with shape ``(2, y, x)``.
    coordinate_units : tuple[str, str]
        Units of the x and y coordinates.
    residuals : Mapping[str, numpy.ndarray]
        Dimensionless residuals: full-grid ``Rx``/``Ry`` maps and the per-row ``flux_balance`` profile.
    permeability : numpy.ndarray
        Physical permeability components in square metres.
    permeability_names : tuple[str, ...]
        Names aligned with the permeability channel axis.
    pressure_boundary : numpy.ndarray
        Pressure boundary field with shape ``(1, y, x)``.

    Notes
    -----
    The dataclass is frozen and slotted, but contained arrays and mappings remain
    caller-visible objects and are not made deeply immutable.

    """

    case_index: int
    source_index: int
    fields: tuple[str, ...]
    units: tuple[str, ...]
    prediction: np.ndarray
    reference: np.ndarray
    error: np.ndarray
    coordinates: np.ndarray
    coordinate_units: tuple[str, str]
    residuals: Mapping[str, np.ndarray]
    permeability: np.ndarray
    permeability_names: tuple[str, ...]
    pressure_boundary: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        """
        Return the shared spatial grid shape.

        Returns
        -------
        tuple[int, int]
            Grid height followed by grid width.

        """
        return int(self.prediction.shape[-2]), int(self.prediction.shape[-1])


def coordinate_units(frame: SteadyTable) -> tuple[str, str]:
    """Return the units of the x and y coordinate inputs the table's record declares."""
    units = dict(zip(frame.metadata.input_fields or (), frame.metadata.input_units or (), strict=True))
    return units["x"], units["y"]


def read_case(frame: SteadyTable, row_position: int) -> EvaluationCase:
    """
    Read one NPZ case by its row position, without any cache.

    Parameters
    ----------
    frame : SteadyTable
        Evaluation table with complete provenance.
    row_position : int
        Zero-based position in exact saved artifact membership order.

    Returns
    -------
    EvaluationCase
        Learned fields, coordinates and steady-flow diagnostics as float64 arrays.

    Raises
    ------
    IndexError
        If ``row_position`` lies outside the frame membership.
    ValueError
        If the payload is unreadable, its digest differs from the recorded one, or it holds another case than its row.

    """
    rows, metadata = frame.rows, frame.metadata
    if not 0 <= row_position < len(rows):
        msg = f"row_position {row_position} is outside [0, {len(rows)})."
        raise IndexError(msg)
    row = rows.iloc[row_position]
    path = Path(row.loc["npz_path"])
    payload = contracts.verified_case_payload(metadata.artifact_root or "", metadata.artifact_provenance or {}, path)
    with np.load(payload, allow_pickle=False) as stored:
        for name in _CASE_IDENTITY:
            if int(stored[name]) != int(row.loc[name]):
                msg = f"Artifact NPZ {name} does not match its Parquet row."
                raise ValueError(msg)

        def values(name: str) -> np.ndarray:
            """Return one stored array as float64."""
            return np.asarray(stored[name], dtype=float)

        learned = slice(len(metadata.output_fields))  # derived fields follow the learned ones
        return EvaluationCase(
            case_index=int(row.loc["case_index"]),
            source_index=int(row.loc["source_index"]),
            fields=metadata.output_fields,
            units=metadata.output_units,
            prediction=values("pred")[learned],
            reference=values("gt")[learned],
            error=values("err")[learned],
            coordinates=values("coordinates"),
            coordinate_units=coordinate_units(frame),
            residuals={name: values(name) for name in _RESIDUAL_NAMES},
            permeability=values("kappa"),
            permeability_names=tuple(stored["kappa_names"].tolist()),
            pressure_boundary=values("p_in_bc"),
        )


def load_case(frame: SteadyTable, row_position: int, *, session: EvaluationSession | None = None) -> EvaluationCase:
    """
    Load one case through a supplied session or the uncached reader.

    Parameters
    ----------
    frame : SteadyTable
        Admitted evaluation artifact table with exact saved membership.
    row_position : int
        Zero-based position in persisted frame order.
    session : EvaluationSession | None, optional
        Live session that binds ``frame`` and owns selected-case reuse.

    Returns
    -------
    EvaluationCase
        Physical case. Session-owned results are immutable.

    Raises
    ------
    IndexError, ValueError
        As :func:`read_case`, and ValueError if the supplied session does not bind ``frame``.
    EvaluationSessionClosedError
        If the supplied session ended.

    """
    return read_case(frame, row_position) if session is None else session.load_case(frame, row_position)


def grid_spacing(case: EvaluationCase) -> tuple[float, float]:
    """
    Return positive median physical x/y grid spacing for spectral frequencies.

    Differences are taken along the declared Cartesian x and y axes. Degenerate
    or non-finite coordinates fail instead of silently falling back to pixels.
    The only unit-spacing fallback applies to an axis with no differences.
    """
    x_values, y_values = case.coordinates
    dx_values = np.abs(np.diff(x_values, axis=1)).ravel()
    dy_values = np.abs(np.diff(y_values, axis=0)).ravel()
    dx = float(np.nanmedian(dx_values)) if dx_values.size else 1.0
    dy = float(np.nanmedian(dy_values)) if dy_values.size else 1.0
    if not np.isfinite(dx) or not np.isfinite(dy) or dx <= 0.0 or dy <= 0.0:
        msg = "Artifact coordinates do not define positive finite grid spacing."
        raise ValueError(msg)
    return dx, dy
