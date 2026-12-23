"""Read the datasets and the completion evidence of one Source-format case.h5 for the field-test gate and analysis.

Responsibilities:
  - Return one required dataset or one named-field dataset of a case.h5, refusing a missing one with ``KeyError``
  - Return a transient case's completion evidence: physical duration (the stored axis end, as the published status's
    ``t_stop_exact``), final dry-mass fraction above target, its limit, the configured horizon and the reached flag of
    its stored f_wet_dm series

Design principles:
  - One reader returns the reached flag for the gate comparison and the stop, final fraction and limit the analysis
    admits as a completion record; the analysis endpoint code digest covers it
  - Reached is the domain's stored-series crossing: the first crossing of the stored global f_wet_dm through
    ``f_wet_dm_max`` on every stored regular state, then the exact stop, also when the case is wet again afterwards;
    the final fraction is a recorded value, never the reached flag
  - Read only; the Generation writer owns and validates the case.h5 format

This module does NOT:
  - Compare cases, measure endpoints, or validate a case.h5 beyond the members it reads
  - Define the crossing rule or the stored axis (``domain.time_axis`` owns both)
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import h5py
import numpy as np

from src import domain


@dataclass(frozen=True, slots=True)
class CaseCompletion:
    """Completion evidence of one transient case.h5; ``reached`` is the first crossing of its stored f_wet_dm series."""

    physical_duration_hours: float
    wet_fraction_final: float
    fraction_limit: float
    horizon: float
    reached: bool


def dataset(handle: h5py.File, name: str) -> h5py.Dataset:
    """Return one required dataset of a case.h5."""
    item = handle.get(name)
    if not isinstance(item, h5py.Dataset):
        message = f"{handle.filename} lacks the dataset {name!r}."
        raise KeyError(message)
    return item


def named_values(handle: h5py.File, name: str, *, axis: int = 0) -> dict[str, np.ndarray]:
    """Return one named-field dataset as float64 arrays by its JSON ``field_names``, which index ``axis``."""
    item = dataset(handle, name)
    values = np.moveaxis(np.asarray(item[()], dtype=np.float64), axis, 0)
    return dict(zip(json.loads(str(item.attrs["field_names"])), values, strict=True))


def completion(handle: h5py.File) -> CaseCompletion | None:
    """
    Return the completion evidence of a transient case.h5, or None for a case without a final status (steady).

    The global f_wet_dm rows are the stored series on ``time``, then ``exact_stop/time`` when the case stores one.

    Raises
    ------
    KeyError
        If a dataset the evidence needs is missing.
    ValueError
        If the stored series and its axis do not form one crossing series (``domain.time_axis.first_crossing``).

    """
    if not isinstance(handle.get("final_status/values"), h5py.Dataset):
        return None
    final = named_values(handle, "final_status/values")
    raw = dataset(handle, "provenance/scientific_config_json")[()]
    config = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
    limit, wet = float(config["scientific_fixed_values"]["f_wet_dm_max"]), float(final["f_wet_dm_final"])
    exact_stop = float(dataset(handle, "exact_stop/time")[0]) if "exact_stop" in handle else None
    series = named_values(handle, "global/values", axis=-1)["f_wet_dm"]
    times = dataset(handle, "time")[()]
    reached = domain.time_axis.stored_series_crossing(times, exact_stop, series, limit)[1]
    # The stored axis end, as the published status's t_stop_exact: COMSOL's t_final may lie a roundoff before it.
    duration = float(times[-1]) if exact_stop is None else exact_stop
    return CaseCompletion(duration, wet, limit, float(config["time"]["stop"]), reached)
