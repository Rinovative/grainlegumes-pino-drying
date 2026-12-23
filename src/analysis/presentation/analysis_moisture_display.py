"""Present grain-moisture water densities as wet-basis moisture content in percent.

Responsibilities:
  - Label the moisture fields shown as wet-basis moisture in the active label style, with their absolute unit and difference unit
  - Give every named field's displayed unit and channel-control text; a control names the percent basis (% w.b.), a plot
    label leaves it to the symbol
  - Convert water densities with the dry bulk density to wet-basis percent, negative water with its sign
  - Keep negative moisture out of the values a colour scale is built from, and name the companion or the fixed range that sets
    the limits of a map without a physically valid cell
  - Reduce the cells valid in a given mask to one bulk wet-basis percent
  - Name the basis of metrics computed on water densities, which keep the symbols w_*, beside the wet-basis states

Design principles:
  - Physical water takes the domain conversion; the domain refuses negative water, so only a model output's signed value
    and signed bulk sum are formed here, by the same mass ratio
  - Model output may hold negative or non-finite water: negative water shows as negative moisture, never clipped; a cell
    of non-finite water or without positive dry plus water mass becomes NaN, and none raises
  - Differences of wet-basis percent are percentage points, never percent
  - The wet-basis and percentage-point tokens are the shared field-label tokens, so every display spells them alike

This module does NOT:
  - Change the canonical w_* field labels or units, which views without the dry bulk density keep in kg/m^3
  - Convert normalized errors, metrics or persisted arrays
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from src import domain

from . import analysis_field_labels as field_labels

if TYPE_CHECKING:
    from collections.abc import Sequence

ABSOLUTE_UNIT: Final = field_labels.WET_BASIS_PERCENT_UNIT
DIFFERENCE_UNIT: Final = field_labels.PERCENTAGE_POINT_UNIT
FALLBACK_SCALE: Final = (0.0, 100.0)  # % w.b., every physical moisture: the colour range where no shown cell holds one
_PERCENT: Final = 100.0


def is_moisture_field(field: str) -> bool:
    """Return whether ``field`` is a water density shown as wet-basis moisture."""
    return field_labels.field_display_metadata(field).wet_basis is not None


def display_name(field: str, *, mathtext: bool = False, control: bool = False) -> str:
    """
    Return a water density's wet-basis label in the active style, else the field's shared label.

    ``control`` gives the plain moisture words in every style, and a ``control`` text keeps the symbol of every other
    field. The words start with a capital letter like every label.
    """
    wet_basis = field_labels.field_display_metadata(field).wet_basis
    if wet_basis is None:
        return field_labels.field_label(field, mathtext=mathtext, control=control)
    if control:
        return wet_basis.name
    return field_labels.field_label(field, mathtext=mathtext, wet_basis=True)


def moisture_unit(*, difference: bool, control: bool = False) -> str:
    """Return ``%`` (``% w.b.`` in the name style and for ``control`` texts) for wet-basis values and ``pp`` for differences."""
    return DIFFERENCE_UNIT if difference else field_labels.percent_unit(ABSOLUTE_UNIT, control=control)


def field_display_unit(field: str, unit: str, *, difference: bool = False, control: bool = False) -> str:
    """Return the displayed unit of one named field: the wet-basis percent or ``pp`` for a water density, else its field-aware token."""
    if is_moisture_field(field):
        return moisture_unit(difference=difference, control=control)
    return field_labels.display_unit(unit, field=field, quantity_kind="difference" if difference else "absolute", control=control)


def channel_label(field: str, label: str, unit: str) -> str:
    """Return a channel control's text: the plain moisture words or ``label``, with the displayed unit of the field's values."""
    return f"{display_name(field, control=True) if is_moisture_field(field) else label} [{field_display_unit(field, unit, control=True)}]"


def density_basis_note(fields: Sequence[str]) -> str | None:
    """Return the note naming the basis of metrics over water densities when ``fields`` hold one, else ``None``."""
    if not any(is_moisture_field(field) for field in fields):
        return None
    return "w: errors of the stored water density [kg/m³]; the state views show it as wet-basis moisture X_wb [% w.b.]"


def wet_basis_percent(water: Sequence[float] | np.ndarray, rho_bu_dry: np.ndarray) -> np.ndarray:
    """
    Return ``100 X_wb`` of water densities over a broadcast dry bulk density, negative where the water is negative.

    A cell is NaN where the water is non-finite or dry plus water mass is not positive. The dry bulk density is input
    evidence and must be finite and positive in every cell; the domain conversion raises otherwise.
    """
    values = np.asarray(water, dtype=np.float64)
    density = np.broadcast_to(np.asarray(rho_bu_dry, dtype=np.float64), values.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        valid = np.isfinite(values) & (values > -density)
        signed = values / (density + values)  # the domain conversion admits physical water only
    # Negative and masked cells enter the domain conversion as dry so it still validates the density of every cell.
    converted = domain.moisture.wet_basis_moisture(np.where(valid & (values >= 0.0), values, 0.0), np.ascontiguousarray(density))
    return np.where(valid, _PERCENT * np.where(values < 0.0, signed, converted), np.nan)


def scale_values(field: str, shown: np.ndarray) -> np.ndarray:
    """Return the displayed values a colour scale is built from: negative moisture is NaN, so it never moves the limits."""
    return np.where(shown >= 0.0, shown, np.nan) if is_moisture_field(field) else shown


def scale_support(field: str, *shown: np.ndarray) -> np.ndarray:
    """
    Return the values that set a colour scale: the finite ``scale_values`` of the first of ``shown`` that holds any.

    A map of negative moisture alone thus takes the limits of its companion, the next of ``shown``. Moisture without one valid
    cell in any of them takes ``FALLBACK_SCALE``; any other field without a finite value has no values.
    """
    for values in shown:
        valid = scale_values(field, values)
        if (cells := np.isfinite(valid)).any():
            return valid[cells]
    return np.asarray(FALLBACK_SCALE if is_moisture_field(field) else (), dtype=np.float64)


def bulk_wet_basis_percent(water: np.ndarray, rho_bu_dry: np.ndarray, valid: np.ndarray) -> float:
    """Return ``100 Σw/(Σρ_bu,dry + Σw)`` of the signed water over the ``valid`` cells, NaN without any or without positive total mass."""
    selected = np.asarray(valid, dtype=bool)
    density = np.broadcast_to(np.asarray(rho_bu_dry, dtype=np.float64), selected.shape)[selected]
    signed_water = np.asarray(water, dtype=np.float64)[selected]
    domain.moisture.dry_basis_moisture(np.maximum(signed_water, 0.0), density)  # validates the density of every cell
    water_mass = float(np.sum(signed_water))
    total_mass = float(np.sum(density)) + water_mass
    return _PERCENT * (water_mass / total_mass) if total_mass > 0.0 else float("nan")
