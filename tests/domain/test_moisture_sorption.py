"""Exact modified-Oswin moisture-equilibrium and granular-water contracts.

Responsibilities:
  - Check modified-Oswin forward/inverse round trips and explicit clipping
  - Check the equilibrium-water slopes of the network inputs against automatic differentiation and outside the clip
  - Check that the isotherm record of the kidney bean returns the intact-bean values measured by its source
  - Check that granular water rejects unphysical states except for model-output evaluation

Design principles:
  - Equilibrium values are compared numerically and invalid clipping contracts fail

This module does NOT:
  - Fit material sorption coefficients or run drying solves
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml

from src import common, domain


def test_modified_oswin_forward_inverse_round_trip() -> None:
    """Recover the original RH field through the maintained exact inverse."""
    relative_humidity = np.asarray([[0.2, 0.45], [0.7, 0.9]], dtype=np.float64)
    temperature = np.asarray([[293.15, 298.15], [303.15, 308.15]], dtype=np.float64)
    moisture = domain.moisture.oswin_equilibrium_dry_basis_moisture(
        relative_humidity,
        temperature,
        a_osw=12.06202053,
        b_osw=-0.0573838,
        c_osw=0.34338283,
    )
    reconstructed = domain.moisture.oswin_equilibrium_relative_humidity(
        moisture,
        temperature,
        a_osw=12.06202053,
        b_osw=-0.0573838,
        c_osw=0.34338283,
    )

    np.testing.assert_allclose(reconstructed, relative_humidity, rtol=2.0e-15, atol=2.0e-15)


def test_the_kidney_bean_isotherm_returns_the_measured_equilibrium_of_intact_beans() -> None:
    """The record meets Campos et al. (2016, Table 1, control) at 20 degC and 0.5 and 0.7; their damaged-bean fit misses both."""
    path = common.paths.get_project_root() / "configs/01_generation/physical_model/materials/kidney_bean.yaml"
    record = yaml.safe_load(path.read_text(encoding="utf-8"))["oswin"]["components"]
    equilibrium = domain.moisture.oswin_equilibrium_dry_basis_moisture(
        np.asarray([0.5, 0.7]),
        293.15,
        a_osw=record["A_osw_ref"],
        b_osw=record["B_osw_ref"],
        c_osw=record["C_osw"],
    )

    np.testing.assert_allclose(equilibrium, [0.1320, 0.1926], rtol=0.0, atol=0.003)


def test_modified_oswin_clipping_is_explicit() -> None:
    """Apply solver clipping only when the caller supplies its exact bounds."""
    clipped = domain.moisture.oswin_equilibrium_dry_basis_moisture(
        np.asarray([0.0, 1.0]),
        298.15,
        a_osw=12.0,
        b_osw=-0.05,
        c_osw=0.4,
        clip_bounds=(1.0e-6, 0.999),
    )
    np.testing.assert_array_equal(np.isfinite(clipped), np.ones(clipped.shape, dtype=bool))
    with pytest.raises(ValueError, match="below 1"):
        domain.moisture.oswin_equilibrium_dry_basis_moisture(
            1.0,
            298.15,
            a_osw=12.0,
            b_osw=-0.05,
            c_osw=0.4,
        )


def test_equilibrium_water_derivatives_match_automatic_differentiation_and_hold_the_bound_values_outside_the_clip() -> None:
    """Inside the clip bounds both slopes are the derivatives of ``w_eq``; beyond them all three fields keep the bound's value."""
    coefficients = {"a_osw": 12.06202053, "b_osw": -0.0573838, "c_osw": 0.34338283}
    phi = torch.tensor([1.0e-3, 0.2, 0.55, 0.9, 0.998], dtype=torch.float64, requires_grad=True)
    temperature = torch.tensor([288.15, 293.15, 303.15, 313.15, 333.15], dtype=torch.float64, requires_grad=True)
    water, temperature_slope, humidity_slope = domain.moisture.equilibrium_water_fields(phi, temperature, 650.0, **coefficients)
    expected_temperature, expected_humidity = torch.autograd.grad(water.sum(), (temperature, phi))
    torch.testing.assert_close(temperature_slope, expected_temperature, rtol=1.0e-12, atol=0.0)
    torch.testing.assert_close(humidity_slope, expected_humidity, rtol=1.0e-12, atol=0.0)

    outside = domain.moisture.equilibrium_water_fields(np.asarray([-0.1, 0.0, 1.0, 1.2]), 300.0, 650.0, **coefficients)
    lower, upper = domain.moisture.PHI_CLIP_BOUNDS
    at_bounds = domain.moisture.equilibrium_water_fields(np.asarray([lower, lower, upper, upper]), 300.0, 650.0, **coefficients)
    np.testing.assert_array_equal(outside, at_bounds)
    assert np.isfinite(outside).all()


def test_granular_water_content_rejects_unphysical_states_unless_evaluating_model_output() -> None:
    """Physical callers reject negative water; model-output evaluation applies the same weighting and keeps NaN."""
    surface = np.asarray([0.2, -0.1, np.nan])
    internal = np.asarray([0.4, -0.1, 0.4])
    with pytest.raises(ValueError, match="non-negative"):
        domain.moisture.granular_water_content(surface, internal, 0.25)
    weighted = domain.moisture.granular_water_content(surface, internal, 0.25, require_physical_states=False)
    np.testing.assert_allclose(weighted[:2], [0.35, -0.1])
    assert np.isnan(weighted[2])
    with pytest.raises(ValueError, match="f_surf"):
        domain.moisture.granular_water_content(surface, internal, 1.0, require_physical_states=False)
