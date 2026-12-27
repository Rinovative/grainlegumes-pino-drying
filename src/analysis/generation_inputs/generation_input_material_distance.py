"""Measure how far the materials of a Dataset plan lie from its Train materials.

Responsibilities:
  - Draw a fixed number of natural cases of every material of one transient Dataset plan through the Generation sampler
  - Reduce every case to the values of its material properties, each in the space it is drawn in
  - Return per property the distance of a material's mean from the Train mean in units of the Train spread, and per material
    their mean, over all properties and over the two the airflow network sees, maximum and number with the target moisture
    beside them

Design principles:
  - The drawn values carry the sampling law, conditional ranges and packing scatter included; no moment is written by hand
  - The distances are distances of the design, never of single cases: they need no Source and generate no field
  - The Train spread holds the spread between the Train materials and inside them, each material weighing one
  - The isotherm enters as the logarithm of its equilibrium moisture, because its fitted coefficients have no meaning on their own

This module does NOT:
  - Assign material roles, name distance classes, or compare generated fields
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd

from src import datasets, domain, generation
from src.analysis.generation_inputs import generation_input_table_schema as table_schema
from src.analysis.presentation import analysis_display_labels as display_labels

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

_SAMPLED_PROPERTIES: Final = (
    *("kappa_mean", "rho_bu_dry_ref", "k_gr", "cp_gr_dry", "initial_moisture.mean_db"),
    *("r_surf_0", "r_int_surf", "f_surf", "E_a"),
)
_AIRFLOW_PROPERTIES: Final = ("Permeability · Scale", "Porosity · Mean of the bed")  # all that the airflow network sees of a material
# The isotherm is compared at these relative humidities and at a temperature inside the inlet range of the heated operation.
_ISOTHERM_HUMIDITIES: Final = (0.3, 0.6, 0.85)
_ISOTHERM_TEMPERATURE_K: Final = 308.15
_TRANSIENT_TASK: Final = "transient_drying"
_CASES_PER_MATERIAL: Final = 128
# A property whose Train standard deviation lies below this share of its magnitude is constant over Train up to rounding.
_SPREAD_FLOOR: Final = 1.0e-9
_UNAVAILABLE: Final = "unavailable"


@dataclass(frozen=True, slots=True)
class MaterialDistances:
    """Distances from Train per property (rows) and material (columns), and their summary with one row per material."""

    distances: pd.DataFrame
    summary: pd.DataFrame


def drawn_properties(batch: generation.cases.config.GenerationConfig) -> pd.DataFrame:
    """
    Return the material properties of every case of one natural transient batch, as the sampler draws them.

    Parameters
    ----------
    batch : GenerationConfig
        Transient batch of one material without an active OOD unit.

    Returns
    -------
    pandas.DataFrame
        One row per case and one column per property: the sampled scalars in the space they are drawn in, the mean porosity
        of the bed, and the logarithm of the equilibrium moisture at three relative humidities.

    """
    material = batch.scientific_values["material"]
    rows = []
    for case_index in batch.case_indices:
        values = generation.cases.sampling.sample_case(batch, case_index).values  # noqa: PD011 -- the values of a CaseSample are a mapping
        row = {}
        for name in _SAMPLED_PROPERTIES:
            spec = table_schema.parameter_row_spec(name)
            entry = material["parameter_registry"][name]
            row[f"{spec.category} · {spec.label}"] = generation.contracts.registry.transformed_coordinate(values[name], entry)
        packing = generation.cases.fields.packing_reference(
            values,
            coupling=material["porosity_coupling"],
            active_ood_unit=None,
            packing_scatter_seed=generation.cases.case.case_subseeds(batch, case_index)["packing_scatter"],
        )
        row["Porosity · Mean of the bed"] = packing["eps_reference"]
        equilibrium = domain.moisture.oswin_equilibrium_dry_basis_moisture(
            _ISOTHERM_HUMIDITIES, _ISOTHERM_TEMPERATURE_K, a_osw=values["A_osw"], b_osw=values["B_osw"], c_osw=values["C_osw"]
        )
        for humidity, moisture in zip(_ISOTHERM_HUMIDITIES, np.log(equilibrium), strict=True):
            row[f"Sorption · Equilibrium moisture at RH {humidity:g}"] = float(moisture)
        rows.append(row)
    return pd.DataFrame(rows)


def material_distances(samples: Mapping[str, pd.DataFrame], *, train: Sequence[str]) -> MaterialDistances:
    """
    Return the distance of every material from the Train materials per property, in Train standard deviations.

    Parameters
    ----------
    samples : Mapping[str, pandas.DataFrame]
        Drawn property values by material, one row per case, with the same number of cases for every material.
    train : Sequence[str]
        Materials whose pooled cases give the Train mean and standard deviation.

    Returns
    -------
    MaterialDistances
        Absolute distances of the material means, ``"unavailable"`` for a property that does not vary over the Train cases,
        and per material the mean, the maximum and the number of the distances that are available, with a second mean over
        the permeability and the porosity alone, which are all the airflow network sees of a material.

    Raises
    ------
    ValueError
        If no Train material is named or one has no drawn cases.

    """
    if not train or not set(train) <= set(samples):
        message = f"Train materials {list(train)} must name at least one of the drawn materials {list(samples)}."
        raise ValueError(message)
    pooled = pd.concat([samples[material] for material in train])
    mean, spread = pooled.mean(), pooled.std(ddof=0)
    varying = pooled.columns[spread > _SPREAD_FLOOR * mean.abs().clip(lower=1.0)]
    distances = pd.DataFrame({material: ((drawn.mean() - mean).abs() / spread)[varying] for material, drawn in samples.items()})
    summary = pd.DataFrame({"Mean": distances.mean(), "Maximum": distances.max(), "Contributing properties": distances.count()})
    summary.insert(1, "Mean, permeability and porosity", distances.reindex(_AIRFLOW_PROPERTIES).mean())
    return MaterialDistances(distances.astype(object).reindex(pooled.columns, fill_value=_UNAVAILABLE), summary)


def plan_material_distances(plan_path: Path) -> MaterialDistances:
    """Return the distances of all materials of one transient Dataset plan from its ID materials, under their display names."""
    plan = datasets.dataset_plan.load_dataset_plan(plan_path)
    if plan["task"] != _TRANSIENT_TASK:
        message = f"Material distances need a {_TRANSIENT_TASK} plan, because a steady contract holds no drying property: {plan_path}."
        raise ValueError(message)
    authored = datasets.dataset_plan.authored_campaign(plan)
    designs = {material: {"test": _CASES_PER_MATERIAL} for material in plan["materials"]}
    authored["sampling"] = {"seed_base": authored["sampling"]["seed_base"], "designs": designs}
    campaign = generation.cases.config.load_campaign_config(plan_path, authored_value=authored)
    batches = {batch.material_family: batch for batch in campaign.batches}
    result = material_distances(
        {material: drawn_properties(batches[material]) for material in plan["materials"]},
        train=[material for material, spec in plan["materials"].items() if spec["role"] == "id"],
    )
    targets = {material: batch.scientific_values["material"]["parameter_registry"]["X_target_wb"]["value"] for material, batch in batches.items()}
    summary = result.summary.assign(**{"Target moisture, wet basis [-]": pd.Series(targets)})
    names = {material: display_labels.material_display_label(material) for material in plan["materials"]}
    return MaterialDistances(result.distances.rename(columns=names), summary.rename(index=names))
