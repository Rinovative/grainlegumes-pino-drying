"""Verify component checks: membership, residual diagnostics, derivatives, spectra, strides, increments, timing, and criteria.

Responsibilities:
  - Bind steady per-case reductions and the term decomposition to the domain residual
  - Check the 2/3 trace part and the pointwise-divergence scaling on manufactured fields
  - Check float64 coordinate rebuilding, boundary bands, edge profiles, and perturbations
  - Check transient field integrals, global and sorption closures, and validity counts
  - Check the physics-setting inventory of authored steady configurations
  - Check the Train/validation membership filter, its refusal of test and OOD roles, that only selected
    cases reach the steady reference, transient cases and balances, and that no other Source is opened
  - Check that both scalings and the input surrogate are fitted on Train cases when validation is shown
  - Check that a zero scale hides no loss: zero for none, infinity for one, in every kind of check
  - Check manufactured-field derivative errors, mode truncation, stride views, increment statistics, and timing rows
  - Check the evidence of the decision tables: best approximation against the installed layer, physics-term floors, input
    surrogate, state ranges, losses of longer steps, and solver tables
  - Check that every loss term of the drying is measured on the transitions the training runtime lists, also after shorter cases have
    ended, and that a case too short for a step or a planned step without a transition neither fails nor decides
  - Check that the notebook shows a drying panel or table only when the reader admits the cases it uses, and the measured column always
  - Check the measured rapeseed column: the digitised points against the axes of the figure, and the solution with the present record
  - Check every rule of the decision tables, its repetition without single cases, and the status of the rows
  - Check that a check on a coarse grid sees its training points alone, how the evidence of the grids and model steps makes one row, that
    one grid or step alone confirms nothing, and the start hour of the physics loss per model step
  - Check that cases of two campaigns with the same short label stay apart, and that the wall comes from the recorded template
  - Check every measurement of the settings the code fixes and the rules of their two tables
  - Check that the figures draw the numbers of their tables: relative closures only under net removal, the worst error per mode count,
    and residual maps on one locked scale with arrows only where values lie beyond it

Design principles:
  - Small synthetic grids with analytic answers; no research Datasets
  - Dataset runtimes are replaced by recording stand-ins at the factory boundary; the compact published test package stands
    where the files a reader opens or the statistics of a fit are the contract

This module does NOT:
  - Re-test domain derivative operators or Brinkman equations covered in tests/domain
  - Measure real timings or real reference fields
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import re
import zipfile
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import matplotlib as mpl

mpl.use("Agg")
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from IPython.display import Markdown
from matplotlib.colors import BoundaryNorm
from neuralop.layers.spectral_convolution import SpectralConv
from pandas.io.formats.style import Styler
from support.scaling import spatial_view, tensorizer_spec, transient_scaling

from src import common, datasets, domain, experiments, generation, learning
from src.analysis.component_checks import component_checks_drying as drying
from src.analysis.component_checks import component_checks_increments as increments
from src.analysis.component_checks import component_checks_plots as plots
from src.analysis.component_checks import component_checks_solvers as solvers
from src.analysis.component_checks import component_checks_sources as sources
from src.analysis.component_checks import component_checks_spectral as spectral
from src.analysis.component_checks import component_checks_steady as steady
from src.analysis.component_checks import component_checks_summary as summary
from src.analysis.component_checks import component_checks_timing as timing
from src.analysis.component_checks import component_checks_transient as transient

if TYPE_CHECKING:
    from collections.abc import Iterator

_VISCOSITY = domain.physics.contracts.AIR_DYNAMIC_VISCOSITY
_INLET_PRESSURE = 3.0
_PERMEABILITY = 1e-8
_FD = steady.backend_by_label("fd")
_PLAN_SEEDS = {"weather": 918273, "heater": 564738}


def _reference(height: int = 12, width: int = 16, *, cases: int = 2) -> sources.SteadyReference:
    """Return uniform Darcy flow between a prescribed inlet and a zero outlet on a 2 m x 1 m bed."""
    task = domain.tasks.registry.get_task("steady_flow")
    y_values = torch.linspace(0.0, 1.0, height, dtype=torch.float32)
    x_values = torch.linspace(0.0, 2.0, width, dtype=torch.float32)
    y_grid, x_grid = torch.meshgrid(y_values, x_values, indexing="ij")
    by_input = {
        "x": x_grid,
        "y": y_grid,
        "Kxx": torch.full_like(x_grid, math.log10(_PERMEABILITY)),
        "Kxy": torch.zeros_like(x_grid),
        "Kyy": torch.full_like(x_grid, math.log10(_PERMEABILITY)),
        "eps_bed": torch.full_like(x_grid, 0.5),
        "p_in_bc": torch.where(y_grid == 0.0, _INLET_PRESSURE, 0.0),
    }
    by_output = {
        "p": _INLET_PRESSURE * (1.0 - y_grid),
        "u": torch.zeros_like(x_grid),
        "v": torch.full_like(x_grid, _PERMEABILITY * _INLET_PRESSURE / _VISCOSITY),
    }
    inputs = torch.stack([by_input[name] for name in task.input_names]).expand(cases, -1, -1, -1).clone()
    outputs = torch.stack([by_output[name] for name in task.output_names]).expand(cases, -1, -1, -1).clone()
    return sources.SteadyReference(
        dataset_id="synthetic",
        membership="train",
        case_ids=tuple(f"lentil__case_{index:04d}__digest" for index in range(cases)),
        material_families=("lentil",) * cases,
        template_sha256=("0" * 64,) * cases,
        input_fields=tuple(task.input_names),
        output_fields=tuple(task.output_names),
        inputs=inputs,
        outputs=outputs,
    )


def _with_outputs(reference: sources.SteadyReference, **fields: torch.Tensor) -> sources.SteadyReference:
    """Return a reference copy whose named output channels are replaced."""
    outputs = reference.outputs.clone()
    for name, value in fields.items():
        outputs[:, reference.output_fields.index(name)] = value
    return dataclasses.replace(reference, outputs=outputs)


def _fields(reference: sources.SteadyReference) -> steady.SteadyResidualFields:
    """Evaluate float64 FD residual fields of a reference."""
    inputs, outputs = reference.tensors(torch.float64)
    return steady.evaluate_residual_fields(inputs, outputs, input_fields=reference.input_fields, output_fields=reference.output_fields, backend=_FD)


def test_uniform_darcy_flow_has_zero_terms_and_reductions_bind_the_domain_loss() -> None:
    """
    Evaluate exact Darcy flow, then a state with a sinusoidal cross velocity.

    The exact state leaves only float32 rounding in momentum; the perturbed state
    reproduces the domain momentum MSE at every crop, and the pressure and drag
    parts equal -grad(p)/G and -mu K^-1 u / G.
    """
    reference = _reference()
    exact = steady.residual_rows(_fields(reference), crop=1)
    assert np.allclose(exact["momentum"], 0.0, atol=1e-10)
    for name in ("trace_rms", "pointwise_divergence", "porous_divergence", "flux_balance", "boundary"):
        assert np.allclose(exact[name], 0.0, atol=1e-20)

    x_grid = reference.inputs[:, reference.input_fields.index("x")].to(torch.float64)
    perturbed = _with_outputs(reference, u=(1e-3 * torch.sin(math.pi * x_grid)).to(torch.float32))
    inputs, outputs = perturbed.tensors(torch.float64)
    fields = _fields(perturbed)
    for crop in (0, 2):
        domain_loss = domain.physics.brinkman.evaluate_steady_2d_brinkman(
            inputs,
            outputs,
            input_fields=perturbed.input_fields,
            output_fields=perturbed.output_fields,
            derivatives=_FD.build(),
            boundary=domain.physics.contracts.PRESSURE_BOUNDARY_KIND,
            interior_crop=crop,
        )
        assert steady.residual_rows(fields, crop)["momentum"].mean() == pytest.approx(domain_loss.momentum_mse.item(), rel=1e-12)
    gradient = fields.scales.pressure_gradient[:, None, None]
    velocity_x = outputs[:, perturbed.output_fields.index("u")]
    velocity_y = outputs[:, perturbed.output_fields.index("v")]
    assert torch.allclose(fields.drag[:, 0], -_VISCOSITY * velocity_x / _PERMEABILITY / gradient, rtol=1e-6, atol=1e-12)
    assert torch.allclose(fields.drag[:, 1], -_VISCOSITY * velocity_y / _PERMEABILITY / gradient, rtol=1e-6)
    assert torch.allclose(fields.pressure[:, 1], torch.ones_like(fields.pressure[:, 1]), rtol=1e-5)


def test_trace_part_is_contained_in_the_viscous_term_of_a_divergent_field() -> None:
    """
    For u = v = x y the symmetric stress part gives div(tau) = mu / eps in both components.

    The 2/3 trace part adds -(2/3) mu / eps per component, so the viscous term, which
    contains it, is mu / (3 eps).
    """
    reference = _reference()
    x_grid = reference.inputs[:, reference.input_fields.index("x")]
    y_grid = reference.inputs[:, reference.input_fields.index("y")]
    velocity = x_grid * y_grid
    fields = _fields(_with_outputs(reference, p=torch.zeros_like(x_grid), u=velocity, v=velocity))
    interior = (slice(None), slice(None), slice(2, -2), slice(2, -2))
    gradient = fields.scales.pressure_gradient[:, None, None, None]
    symmetric = _VISCOSITY / 0.5 / gradient
    assert torch.allclose(fields.viscous[interior], (symmetric / 3.0).expand_as(fields.viscous[interior]), rtol=1e-4)
    assert torch.allclose(fields.trace[interior], (-2.0 * symmetric / 3.0).expand_as(fields.trace[interior]), rtol=1e-4)


def test_pointwise_divergence_is_scaled_by_the_darcy_velocity_over_the_bed_height() -> None:
    """A linear v = c y has div(u) = c everywhere, reported as c L_y / U."""
    reference = _reference()
    y_grid = reference.inputs[:, reference.input_fields.index("y")]
    slope = 2e-4
    fields = _fields(_with_outputs(reference, v=slope * y_grid))
    velocity = fields.scales.velocity[:, None, None]
    assert torch.allclose(fields.divergence, (slope * 1.0 / velocity).expand_as(fields.divergence), rtol=1e-5)


def test_float64_coordinates_rebuild_uniform_grids_and_reject_nonuniform_ones() -> None:
    """Rebuilt float64 grids are exactly uniform within one float32 ulp of the stored values; a distorted grid fails closed."""
    reference = _reference()
    inputs, _ = reference.tensors(torch.float64)
    x_index = reference.input_fields.index("x")
    assert inputs.dtype == torch.float64
    ulp = torch.finfo(torch.float32).eps * 2.0
    assert (inputs[:, x_index] - reference.inputs[:, x_index].to(torch.float64)).abs().max().item() <= ulp
    assert torch.allclose(torch.diff(inputs[:, x_index], dim=-1), torch.full((2, 12, 15), 2.0 / 15.0, dtype=torch.float64), rtol=1e-12)
    distorted = reference.inputs[:, x_index].clone()
    distorted[..., 3] += 1e-3
    with pytest.raises(ValueError, match="not a uniform grid"):
        sources.uniform_float64_coordinate(distorted, axis=-1)


def test_boundary_bands_and_edge_profiles_follow_cell_distance() -> None:
    """Corners lie in band zero, the centre in the interior band, and constant fields give constant profiles."""
    distance = steady.edge_distance((41, 41))
    bands = steady.band_index((41, 41))
    assert distance[0, 0] == 0
    assert distance[20, 20] == 20
    assert steady.BAND_LABELS[bands[20, 20]] == ">=17"
    assert steady.BAND_LABELS[bands[4, 20]] == "3-4"
    profiles = steady.edge_profiles(np.full((2, 41, 41), 3.0), max_distance=4)
    assert set(profiles["edge"]) == set(steady.EDGES)
    assert np.allclose(profiles["rms"], 3.0)


def test_perturbations_are_seeded_scaled_and_expose_the_flux_balance_blind_spot() -> None:
    """Smooth errors have the requested relative RMS per seed; a uniform velocity scaling leaves the flux balance at zero."""
    reference = _reference(height=16, width=20)
    smooth = steady.Perturbation("smooth", ("v",), 0.01)
    _, first = steady.perturb_outputs(reference, smooth, dtype=torch.float64, seed=7)
    _, again = steady.perturb_outputs(reference, smooth, dtype=torch.float64, seed=7)
    _, other = steady.perturb_outputs(reference, smooth, dtype=torch.float64, seed=8)
    channel = reference.output_fields.index("v")
    base = reference.outputs[:, channel].to(torch.float64)
    error = first[:, channel] - base
    relative = error.square().mean(dim=(-2, -1)).sqrt() / base.square().mean(dim=(-2, -1)).sqrt()
    assert torch.equal(first, again)
    assert not torch.equal(first, other)
    assert torch.allclose(relative, torch.full_like(relative, 0.01), rtol=1e-6)

    inputs, scaled = steady.perturb_outputs(reference, steady.Perturbation("velocity_scale", (), 0.01), dtype=torch.float64, seed=0)
    fields = steady.evaluate_residual_fields(inputs, scaled, input_fields=reference.input_fields, output_fields=reference.output_fields, backend=_FD)
    rows = steady.residual_rows(fields, crop=1)
    assert np.allclose(rows["flux_balance"], 0.0, atol=1e-24)
    assert np.allclose(rows["momentum"], 0.01**2, rtol=1e-3)
    with pytest.raises(ValueError, match="unknown output fields"):
        steady.perturb_outputs(reference, steady.Perturbation("noise", ("T",), 0.01), dtype=torch.float64, seed=0)


def test_sensitivity_reports_ratios_against_the_reference_floor() -> None:
    """A pressure offset leaves momentum unchanged and shifts inlet and outlet by one percent of the inlet pressure."""
    reference = _with_outputs(_reference(), u=1e-4 * torch.ones(2, 12, 16))
    frame = steady.evaluate_sensitivity(
        reference,
        settings=(("fd", 1),),
        perturbations=(steady.Perturbation("pressure_offset", (), 0.01),),
        seeds=(1,),
        dtype=torch.float64,
    )
    assert len(frame) == 2
    assert np.allclose(frame["momentum_ratio"], 1.0)
    assert np.allclose(frame["boundary"], 2 * 0.01**2, rtol=1e-5)
    assert frame["seed"].isna().all()


def test_the_floor_share_is_the_floor_over_the_response_per_case_and_seed_and_a_vanishing_response_is_not_visible() -> None:
    """F over |L - F| for a larger and a smaller L; no response, or one of rounding size, gives infinity even beside a zero floor."""
    floor, value = np.array([2.0, 2.0, 0.0, 1.0, 0.0, 3e-14]), np.array([6.0, 1.5, 1.0, 1.0, 0.0, 9e-14])
    assert steady.floor_share(floor, value).tolist() == [0.5, 4.0, 0.0, math.inf, math.inf, math.inf]

    reference = _with_outputs(_reference(), u=1e-4 * torch.ones(2, 12, 16))
    rows = steady.evaluate_sensitivity(reference, settings=(("fd", 0), ("fd", 1)), seeds=(1, 2, 3), dtype=torch.float64)
    smooth = rows[rows["perturbation"] == steady.CROP_PERTURBATION.label]
    single = smooth["momentum_reference"] / (smooth["momentum"] - smooth["momentum_reference"]).abs()
    expected = smooth.assign(single=single).pivot_table(index="case", columns="crop", values="single", aggfunc="median")
    assert steady.crop_shares(rows)["fd"].to_numpy() == pytest.approx(expected.to_numpy())


def _transient_case(*, phi: float = 0.5, steps: int = 3) -> sources.TransientReferenceCase:
    """Return a uniform 6 x 7 transient case on a 0.6 m x 0.5 m bed with exact COMSOL globals."""
    height, width = 6, 7
    y_grid, x_grid = np.meshgrid(np.linspace(0.0, 0.5, height), np.linspace(0.0, 0.6, width), indexing="ij")
    temperature = 300.0
    w_eq = 600.0 * domain.moisture.oswin_equilibrium_dry_basis_moisture(
        phi, temperature, a_osw=12.0, b_osw=-0.05, c_osw=0.35, clip_bounds=(1e-6, 0.999)
    )
    shape = (steps, height, width)
    states = {
        "T": np.full(shape, temperature, dtype=np.float32),
        "phi": np.full(shape, phi, dtype=np.float32),
        "w_surf": np.full(shape, float(w_eq) * 0.9, dtype=np.float32),
        "w_int": np.full(shape, float(w_eq) * 0.9, dtype=np.float32),
    }
    times = np.arange(steps, dtype=np.float64)
    grain = np.full(steps, 0.8 * 0.3 * float(w_eq) * 0.9)
    return sources.TransientReferenceCase(
        dataset_id="synthetic",
        case_id="lentil__case_0001__digest",
        material_family="lentil",
        membership="train",
        time_hours=times,
        stored_interval_h=1.0,
        states=states,
        static={
            "x": x_grid,
            "y": y_grid,
            "u": np.zeros((height, width)),
            "v": np.full((height, width), 0.2),
            "p": np.zeros((height, width)),
            "eps_bed": np.full((height, width), 0.4),
            "rho_bu_dry": np.full((height, width), 600.0),
        },
        inlet_schedule=domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, steps - 1.0]), np.array([[temperature, 0.01], [temperature, 0.01]])),
        scalars={
            "r_surf_0": 1e-5,
            "r_int_surf": 0.2,
            "f_surf": 0.4,
            "E_a": 25000.0,
            "A_osw": 12.0,
            "B_osw": -0.05,
            "C_osw": 0.35,
            "k_gr": 0.3,
            "cp_gr_dry": 1500.0,
        },
        global_series={
            "t": times,
            "m_w_gr": grain,
            "m_v_gas": np.full(steps, 1e-3),
            "m_dot_evap": np.zeros(steps),
            "m_dot_v_in": np.full(steps, 2e-3),
            "m_dot_v_out": np.full(steps, 2e-3),
            "mt_mass_balance": np.zeros(steps),
            "M_v_in": 2e-3 * transient.SECONDS_PER_HOUR * times,
            "M_v_out": 2e-3 * transient.SECONDS_PER_HOUR * times,
            "f_wet_dm": np.linspace(1.0, 0.0, steps),
        },
        constants={
            "Lz": 0.8,
            "M_v": 0.018,
            "p_ref": 101325.0,
            "phi_clip_min": 1e-6,
            "phi_clip_max": 0.999,
            "T_kin_ref": 308.15,
            "cp_w": 4180.0,
            "h_fg": 2.45e6,
            "D_v_air": 2.5e-5,
            "U_wall": 0.5,
            "f_wet_dm_max": 0.05,
        },
        T_amb=temperature,
        exact_stop_time=None,
        template_sha256="0" * 64,
    )


def test_field_integrals_use_trapezoidal_quadrature_and_the_case_thickness() -> None:
    """Uniform fields integrate to value times area times Lz; sub-equilibrium surface water takes up vapour (signed sorption)."""
    case = _transient_case()
    integrals = transient.field_integrals(case)
    water = 0.4 * float(case.states["w_surf"][0, 0, 0]) + 0.6 * float(case.states["w_int"][0, 0, 0])
    density = 0.018 * 0.5 * generation.cases.schedule.saturation_vapor_pressure(np.asarray(300.0)) / (8.314462618 * 300.0)
    area = 0.6 * 0.5
    assert integrals["grain_water_kg"].to_numpy() == pytest.approx(np.full(3, 0.8 * area * water), rel=1e-6)
    assert integrals["gas_vapour_kg"].to_numpy() == pytest.approx(np.full(3, 0.8 * area * 0.4 * density), rel=1e-6)
    assert integrals["inlet_advective_kg_per_s"].to_numpy() == pytest.approx(np.full(3, 0.8 * 0.6 * 0.2 * density), rel=1e-6)
    equilibrium = domain.moisture.oswin_equilibrium_dry_basis_moisture(0.5, 300.0, a_osw=12.0, b_osw=-0.05, c_osw=0.35, clip_bounds=(1e-6, 0.999))
    w_eq = 600.0 * float(equilibrium)
    rate = 1e-5 * math.exp(-25000.0 / 8.314462618 * (1.0 / 300.0 - 1.0 / 308.15))  # the surface rate at 300 K, 0.77 of that at 35 degC
    rewetting = 0.4 * rate * (float(case.states["w_surf"][0, 0, 0]) - w_eq)
    assert rewetting < 0.0
    assert integrals["evaporation_kg_per_s"].to_numpy() == pytest.approx(np.full(3, 0.8 * area * rewetting), rel=1e-5)
    assert np.all(integrals["validity_invalid_points"] == 0)


def test_global_balance_closes_with_cumulative_masses_where_sampled_rates_miss_and_reports_a_leak_with_its_sign() -> None:
    """
    Close the total balance with M_v_in and M_v_out over two hourly intervals and an irregular exact stop at 2.4 h.

    An outflow pulse between stored rows removes 0.5 kg in the first interval: the cumulative masses carry it and
    close, the sampled-rate comparison misses it. The summary normalizes by the net removed vapour, and an outflow
    without matching storage loss appears as a positive total closure.
    """
    times = np.array([0.0, 1.0, 2.0, 2.4])
    case = dataclasses.replace(_transient_case(steps=4), time_hours=times)
    inflow = 2e-3 * transient.SECONDS_PER_HOUR * times
    case.global_series.update(
        t=times,
        m_v_gas=case.global_series["m_v_gas"] + np.array([0.5, 0.0, 0.0, 0.0]),
        M_v_in=inflow,
        M_v_out=inflow + np.array([0.0, 0.5, 0.5, 0.5]),
    )
    balance = transient.global_balance(case)
    assert balance["end_h"].tolist() == [1.0, 2.0, 2.4]
    assert np.allclose(balance[["total_closure_kg", "grain_closure_kg_trapezoid", "gas_closure_kg_trapezoid"]], 0.0, atol=1e-12)
    assert balance["net_inflow_kg"].to_numpy() == pytest.approx([-0.5, 0.0, 0.0], abs=1e-12)
    assert balance["total_rate_closure_kg_trapezoid"].to_numpy() == pytest.approx([-0.5, 0.0, 0.0], abs=1e-12)
    summary = transient.evaluate_case(case).summary
    assert summary["net_vapour_removed_kg"] == pytest.approx(0.5)
    assert summary["total_closure"] == pytest.approx(0.0, abs=1e-12)
    assert summary["total_rate_closure_trapezoid"] == pytest.approx(-1.0)
    case.global_series["M_v_out"] = case.global_series["M_v_out"] + np.array([0.0, 0.0, 0.0, 1e-3])
    assert transient.global_balance(case)["total_closure_kg"].to_numpy() == pytest.approx([0.0, 0.0, 1e-3], abs=1e-12)
    missing = {**case.global_series, "t": case.global_series["t"] + 0.5}
    shifted = dataclasses.replace(case, global_series=missing)
    with pytest.raises(ValueError, match="missing from the COMSOL global series"):
        transient.compare_with_global(shifted, transient.field_integrals(shifted))


def test_sorption_residual_vanishes_for_a_crank_nicolson_exchange_step() -> None:
    """A Crank-Nicolson internal step satisfies the trapezoidal residual exactly and not the left-endpoint one."""
    case = _transient_case()
    rate = 0.2 * 1e-5 * math.exp(-25000.0 / 8.314462618 * (1.0 / 300.0 - 1.0 / 308.15))
    step = transient.SECONDS_PER_HOUR
    surface = float(case.states["w_surf"][0, 0, 0])
    internal = [surface + 1000.0]
    for _ in range(2):
        internal.append((internal[-1] * (1.0 - 0.5 * rate * step) + rate * step * surface) / (1.0 + 0.5 * rate * step))
    case.states["w_int"][:] = np.asarray(internal, dtype=np.float64)[:, None, None]
    residuals = transient.sorption_residuals(case)
    trapezoid = residuals[residuals["rule"] == "trapezoid"]["internal_relative"].to_numpy()
    left = residuals[residuals["rule"] == "left"]["internal_relative"].to_numpy()
    assert np.all(trapezoid < 1e-4)
    assert np.all(left > 1e-3)


def test_supersaturated_reference_states_are_counted_against_the_validity_rule() -> None:
    """Relative humidity above one is counted; only values beyond the validity tolerance are flagged as invalid."""
    case = _transient_case(phi=0.5)
    case.states["phi"][1, 2, 3] = 1.02
    case.states["phi"][2, 2, 3] = 1.12
    integrals = transient.field_integrals(case)
    assert integrals["phi_outside_unit_interval"].tolist() == [0, 1, 1]
    assert integrals["validity_invalid_points"].tolist() == [0, 0, 1]
    assert integrals["phi_max"].iloc[2] == pytest.approx(1.12, rel=1e-6)


def test_balance_availability_reads_generation_and_dataset_contracts() -> None:
    """Pore-gas vapour and boundary fluxes are COMSOL globals that the Dataset contract does not carry."""
    table = transient.balance_term_availability().set_index("term")
    assert table.loc["pore-gas vapour m_v_gas", "comsol_global_series"]
    assert not table.loc["pore-gas vapour m_v_gas", "dataset_term"]
    assert table.loc["inlet flux m_dot_v_in", "dataset_has_required_fields"]
    assert not table.loc["COMSOL balance mt_mass_balance", "dataset_has_required_fields"]


def test_physics_setting_inventory_reads_networks_and_physics(tmp_path: Path) -> None:
    """Enabled physics blocks are listed with their derivative and crop, omitted keys take the loader defaults; disabled ones are skipped."""
    root = tmp_path / "steady_flow"
    (root / "networks").mkdir(parents=True)
    physics = {
        "enabled": True,
        "derivatives": {"kind": "physical"},
        "interior_crop": 3,
        "momentum_weight": {"target": 2.0},
        "continuity_weight": {"target": 5.0},
        "boundary_weight": {"target": 7.0},
    }
    (root / "base.yaml").write_text(yaml.safe_dump({"loss": {"physics": {**physics, "enabled": False}}}), encoding="utf-8")
    (root / "physics.yaml").write_text(yaml.safe_dump({"loss": {"physics": physics}}), encoding="utf-8")
    (root / "networks" / "plain.yaml").write_text(yaml.safe_dump({"task": "steady_flow", "base": "../base.yaml"}), encoding="utf-8")
    (root / "networks" / "minimal.yaml").write_text(yaml.safe_dump({"task": "steady_flow", "loss": {"physics": {"enabled": True}}}), encoding="utf-8")
    table = steady.maintained_physics_settings(root).set_index("config")
    assert list(table.index) == ["networks/minimal.yaml", "physics.yaml"]
    assert table.loc["physics.yaml", "interior_crop"] == 3
    defaults = experiments.config.defaults.get_task_defaults("steady_flow")["loss"]["physics"]
    assert table.loc["networks/minimal.yaml", "derivative"] == defaults["derivatives"]["kind"]
    assert table.loc["networks/minimal.yaml", "interior_crop"] == defaults["interior_crop"]
    assert table.loc["networks/minimal.yaml", "momentum_weight"] == pytest.approx(defaults["momentum_weight"]["target"])


def test_backend_tables_cover_every_backend_crop_and_band() -> None:
    """Backend evaluation feeds one decomposition row per case, backend and crop, and one band row per case, backend and band."""
    reference = _reference()
    fields = steady.evaluate_backends(reference, backends=(_FD,), dtype=torch.float64)
    terms = steady.momentum_term_table(fields, case_ids=reference.case_ids, crops=(0, 1))
    bands = steady.residual_band_table(fields, case_ids=reference.case_ids)
    assert len(terms) == 2 * 2
    assert len(bands) == 2 * len(steady.BAND_LABELS)
    assert list(steady.band_overview(bands).index) == list(steady.BAND_LABELS)
    assert reference.extent(0) == pytest.approx((0.0, 2.0, 0.0, 1.0))


def test_a_vanishing_scale_gives_zero_for_no_loss_and_infinity_for_a_loss_and_missing_data_stay_undefined() -> None:
    """
    Evaluate terms and cases whose normalizing quantity is zero.

    An unchanged zero term keeps the sensitivity ratio one and a new one is infinite, evaporation where COMSOL has none is an
    infinite difference in the case summary, an equation without storage and without a residual closes, and two backends that
    both see no slope agree. A trajectory that removes no water keeps absolute closures with NaN relative closures, and a grid
    without an interior band gives NaN derivative differences.
    """
    assert steady.relative_to([0.0, 2.0, -1.0, 1.0], [0.0, 0.0, 0.0, 4.0]).tolist() == [0.0, math.inf, math.inf, 0.25]
    reference = _reference()
    frame = steady.evaluate_sensitivity(
        reference, settings=(("fd", 1),), perturbations=(steady.Perturbation("pressure_offset", (), 0.01),), seeds=(1,), dtype=torch.float64
    )
    assert (frame["flux_balance_ratio"] == 1.0).all()
    assert np.isinf(frame["boundary_ratio"]).all()

    diagnostics = transient.evaluate_case(_transient_case())
    closure = diagnostics.summary["grain_closure_trapezoid"]
    assert isinstance(closure, float)
    assert math.isnan(closure)
    assert diagnostics.balance["grain_closure_kg_trapezoid"].abs().max() == 0.0
    assert diagnostics.summary["evaporation_max_relative_difference"] == math.inf
    assert diagnostics.summary["sorption_internal_trapezoid_median"] == 0.0

    comparison = steady.compare_derivatives(reference, others=("fc",))
    assert comparison["relative_difference"].isna().all()
    assert list(steady.derivative_overview(comparison).columns) == list(steady.BAND_LABELS)
    wide = steady.compare_derivatives(_reference(36, 40), others=("fc",))
    assert (wide.loc[wide["field"] == "u", "relative_difference"] == 0.0).all()


def test_stored_times_match_the_nearest_global_row_within_tolerance() -> None:
    """A stored time a hair above its COMSOL row still pairs with that row."""
    case = _transient_case()
    shifted = dataclasses.replace(case, time_hours=case.time_hours + np.array([0.0, 1e-9, 0.0]))
    comparison = transient.compare_with_global(shifted, transient.field_integrals(shifted))
    assert comparison["grain_water_comsol"].to_numpy() == pytest.approx(case.global_series["m_w_gr"])


def test_negative_stored_water_is_counted_without_aborting() -> None:
    """A negative interpolated water value is counted, flagged by the validity rule, and integrated as zero."""
    case = _transient_case()
    case.states["w_int"][2, 2, 3] = -1e-6
    integrals = transient.field_integrals(case)
    assert integrals["negative_water_points"].tolist() == [0, 0, 1]
    assert integrals["validity_invalid_points"].tolist() == [0, 0, 1]
    assert integrals["grain_water_kg"].iloc[2] < integrals["grain_water_kg"].iloc[1]


def test_transient_plots_accept_more_cases_than_categorical_colours() -> None:
    """More cases than palette colours fall back to neutral unlabelled lines instead of failing; the first panel title counts them."""
    balance = transient.global_balance(_transient_case())
    balance["net_inflow_kg"] = -1.0
    for column in ("grain_closure_kg_trapezoid", "gas_closure_kg_trapezoid", "total_closure_kg"):
        balance[column] = 1e-3
    count = len(plots.SERIES_COLORS) + 1
    figure = plots.plot_transient_balances({f"case {index}": balance for index in range(count)})
    assert len(figure.axes[0].get_lines()) >= count
    assert count in [int(number) for number in re.findall(r"\d+", figure.axes[0].get_title())]  # the count stands in for a key per case
    plt.close(figure)


def test_balance_figure_relates_closures_only_to_positive_net_removal_and_keeps_every_closure_in_kg() -> None:
    """Net uptake and zero net removal give no relative closure, never one from a clipped denominator; the kg row keeps them."""
    frame = pd.DataFrame({"end_h": [1.0, 2.0, 3.0], "net_inflow_kg": [-2.0, 0.5, 0.0]})
    for column in ("grain_closure_kg_trapezoid", "gas_closure_kg_trapezoid", "total_closure_kg"):
        frame[column] = 1e-3
    figure = plots.plot_transient_balances({"a": frame})
    rows = [[np.asarray(axis.get_lines()[0].get_ydata(), dtype=float) for axis in figure.axes[start : start + 3]] for start in (0, 3)]
    np.testing.assert_allclose(rows[0], [[5e-4, np.nan, np.nan]] * 3)
    np.testing.assert_allclose(rows[1], [[1e-3] * 3] * 3)
    plt.close(figure)


def test_mode_curves_draw_the_worst_error_over_the_cases_per_field_and_padding() -> None:
    """One curve per field and padding holds the largest error of every mode count."""
    rows = [
        {"field": field, "axis": axis, "padding": padding, "modes_y": modes, "modes_x": modes, "relative_l2": scale * (1.0 + padding) / modes}
        for field, scale in (("T", 1.0), ("p", 3.0), ("p", 2.0))
        for axis in ("y", "x")
        for padding in (0.0, 0.1)
        for modes in (2, 4)
    ]
    figure = plots.plot_mode_curves(pd.DataFrame(rows), pd.DataFrame({"modes_y": [4], "modes_x": [4]}), title="States")
    drawn = [np.asarray(line.get_ydata(), dtype=float) for line in figure.axes[0].get_lines() if line.get_marker() == "o"]
    np.testing.assert_allclose(drawn, [[scale / 2, scale / 4] for scale in (1.0, 1.1, 3.0, 3.3)])
    plt.close(figure)


def test_residual_maps_show_every_backend_on_the_locked_scale_and_mark_values_beyond_it() -> None:
    """Both maps share the locked boundaries, so they compare; an exact zero or a value above 1 shows an arrow, values inside show none."""
    backends = [backend.label for backend in steady.DERIVATIVE_BACKENDS[:2]]
    base = _fields(_reference(4, 6))
    inside = 10.0 ** np.random.default_rng(0).uniform(-4.5, -0.5, size=(2, 2, 4, 6))
    with_zero, with_top = inside.copy(), inside.copy()
    with_zero[1, :, 0, 0] = 0.0  # one exact zero residual of the drawn case
    with_top[1, 0, 0, 0] = 3.0
    for residual, extend in ((inside, "neither"), (with_zero, "min"), (with_top, "max")):
        fields = [dataclasses.replace(base, backend=label, residual=torch.from_numpy(residual)) for label in backends]
        figure = plots.plot_residual_maps(fields, case_index=1, case_label="case 1", extent=(0.0, 0.6, 0.0, 0.4))
        images = [image for axis in figure.axes for image in axis.images]
        assert [image.colorbar.extend for image in images if image.colorbar is not None] == [extend] * len(backends)
        assert all(isinstance(image.norm, BoundaryNorm) and np.allclose(image.norm.boundaries, plots.MAP_BOUNDARIES) for image in images)
        plt.close(figure)


def test_membership_filter_resolves_roles_before_the_case_limit_and_refuses_test_and_ood() -> None:
    """Train and validation (its choosing half) resolve in stored order and are cut after filtering; other roles fail closed."""
    partition = {"train": ["t1", "t2", "t3"], "validation": ["lentil__1", "lentil__2"], "id_test": ["e1"], "parameter_ood": ["p1"], "ood": ["o1"]}
    assert sources.select_membership_cases(partition, "train", dataset_id="d", max_cases=2) == ("t1", "t2")
    assert sources.select_membership_cases(partition, "validation", dataset_id="d", max_cases=4) == ("lentil__1",)
    materials = {"train": ["lentil__1", "lentil__2", "lentil__3", "chickpea__1", "chickpea__2"]}
    balanced = sources.select_membership_cases(materials, "train", dataset_id="d", max_cases=3)
    assert balanced == ("lentil__1", "lentil__2", "chickpea__1")
    for role in ("id_test", "ood", "material_ood", "unknown"):
        with pytest.raises(ValueError, match="test and OOD cases stay unseen"):
            sources.select_membership_cases(partition, role, dataset_id="d")
    for absent in (None, {**partition, "validation": []}):
        with pytest.raises(ValueError, match="has no validation membership"):
            sources.select_membership_cases(absent, "validation", dataset_id="d")


_PARTITION_IDS: dict[str, list[str]] = {
    role: [f"lentil__case_{role}{index}__digest" for index in range(count)] for role, count in (("train", 3), ("validation", 2), ("id_test", 1))
}
_STORED_IDS = tuple(case_id for role in ("validation", "train", "id_test") for case_id in _PARTITION_IDS[role])


def test_steady_reference_reads_only_the_leading_membership_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the first two Train cases are read from the Dataset; validation and test rows stay unread."""
    reference = _reference(cases=len(_STORED_IDS))
    read: list[str] = []

    class FakeSteady:
        manifest_binding = SimpleNamespace(case_partition=_PARTITION_IDS)
        identity = SimpleNamespace(dataset_id="synthetic", sample_ids=_STORED_IDS)

        def __getitem__(self, index: int) -> dict[str, object]:
            read.append(_STORED_IDS[index])
            meta = {"case_id": _STORED_IDS[index], "material_family": "lentil", "template_sha256": f"{index}" * 64}
            return {"x": reference.inputs[index], "y": reference.outputs[index], "meta": meta}

    monkeypatch.setattr(datasets.runtime.steady, "SteadyFlowDataset", FakeSteady)
    monkeypatch.setattr(datasets.runtime.factory, "create_dataset", lambda _request: FakeSteady())
    loaded = sources.load_steady_reference("synthetic", membership="train", max_cases=2)
    assert loaded.case_ids == tuple(read) == tuple(_PARTITION_IDS["train"][:2])
    assert loaded.template_sha256 == ("2" * 64, "3" * 64)
    assert loaded.membership == "train"


class _FakeTrajectories:
    """Canonical-HDF5 runtime stand-in that serves one synthetic case under every stored ID and records reads."""

    def __init__(self) -> None:
        self.payload = {
            "cases": [{"package_case_id": case_id, "source_relative_path": f"{case_id}.h5", "material_family": "lentil"} for case_id in _STORED_IDS]
        }
        self.source_root = Path("/nonexistent")
        self.read: list[str] = []
        self.closed = False

    def read_stored_case(self, case_id: str) -> datasets.contracts.transient.StoredTransientCase:
        self.read.append(case_id)
        case, step = _transient_case(), datasets.contracts.transient.TRANSIENT_STEP_CONTRACT
        return datasets.contracts.transient.StoredTransientCase(
            package_case_id=case_id,
            states=np.stack([case.states[field.name] for field in step.dynamic_state], axis=1),
            state_time=case.time_hours,
            stored_interval_h=case.stored_interval_h,
            static=np.stack([case.static[field.name] for field in step.static_spatial_conditioning]).astype(np.float32),
            scalars=np.array([case.scalars.get(field.name, 0.0) for field in step.scalar_conditioning], dtype=np.float32),
            T_amb=290.0,
            schedule=case.inlet_schedule,
            exact_stop_time=None,
            exact_stop_state=None,
        )

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("consumer", ["reference_cases", "balances"])
def test_transient_cases_and_balances_read_only_the_leading_membership_cases(monkeypatch: pytest.MonkeyPatch, consumer: str) -> None:
    """Reference cases and balance diagnostics open and read only the first validation case and its source, and close the runtime."""
    runtime, case = _FakeTrajectories(), _transient_case()
    balance_sources: list[str] = []
    opened: list[tuple[str, ...] | None] = []

    def read_balances(path: Path) -> tuple[dict[str, np.ndarray], dict[str, float], str]:
        balance_sources.append(path.stem)
        return case.global_series, case.constants, "a" * 64

    monkeypatch.setattr(datasets.packages, "load_package_manifest_evidence", lambda *_args, **_kwargs: {"case_partition": _PARTITION_IDS})
    monkeypatch.setattr(datasets.runtime.factory, "create_hdf5_source_dataset", lambda request: opened.append(request.case_ids) or runtime)
    monkeypatch.setattr(sources, "_read_source_balances", read_balances)
    if consumer == "reference_cases":
        cases = list(sources.iter_transient_reference_cases("synthetic", membership="validation", max_cases=1))
        assert [(item.membership, item.template_sha256) for item in cases] == [("validation", "a" * 64)]
    else:
        cases = transient.evaluate_dataset("synthetic", membership="validation", max_cases=1)
        assert [item.case_id for item in cases] == _PARTITION_IDS["validation"][:1]
    assert runtime.read == balance_sources == _PARTITION_IDS["validation"][:1]
    assert opened == [tuple(_PARTITION_IDS["validation"][:1])]
    assert runtime.closed


def test_only_the_sources_of_the_selected_cases_are_opened(transient_package: dict[str, Any]) -> None:
    """Without the Source files of its held-out cases a published Dataset still gives its Train cases; validation names its missing file."""
    root, dataset_id, partition = (transient_package[key] for key in ("root", "train_dataset", "case_partition"))
    manifest = datasets.packages.load_package_manifest_evidence("transient_drying", dataset_id, storage_root=root)
    for entry in manifest["source_case_identities"]:
        if entry["package_case_id"] not in partition["train"]:
            (root / entry["source"]["case_hdf5_relative"]).unlink()
    cases = sources.iter_transient_reference_cases(dataset_id, membership="train", storage_root=root)
    assert [case.case_id for case in cases] == partition["train"]
    with pytest.raises(FileNotFoundError, match="No such file"):
        next(sources.iter_transient_reference_cases(dataset_id, membership="validation", storage_root=root))


def test_a_refused_dataset_gives_the_reason_of_the_reader_and_any_other_error_passes(transient_package: dict[str, Any]) -> None:
    """A Source changed after publication or missing is refused in the words of the reader, which do not advise to republish the Dataset."""
    root, dataset_id, member = (transient_package[key] for key in ("root", "train_dataset", "case_partition"))
    manifest = datasets.packages.load_package_manifest_evidence("transient_drying", dataset_id, storage_root=root)
    entry = next(entry for entry in manifest["source_case_identities"] if entry["package_case_id"] == member["train"][0])
    source = root / entry["source"]["case_hdf5_relative"]

    def read() -> list[sources.TransientReferenceCase]:
        """Read the Train cases as the notebook does."""
        return list(sources.iter_transient_reference_cases(dataset_id, membership="train", storage_root=root))

    assert sources.refusal(read) is None
    source.write_bytes(source.read_bytes() + b"changed")
    changed = sources.refusal(read)
    source.unlink()
    for reason, words in ((changed, "changed after Dataset admission"), (sources.refusal(read), "No such file")):
        assert reason is not None
        assert words in reason
        assert datasets.contracts.transient.REPUBLISH_GUIDANCE not in reason
    with pytest.raises(ZeroDivisionError):
        sources.refusal(lambda: 1 / 0)


@pytest.mark.parametrize("refused", ["validation", "train"])
def test_the_drying_panels_need_the_shown_cases_admitted_and_the_drying_tables_the_train_cases(monkeypatch: pytest.MonkeyPatch, refused: str) -> None:
    """
    With validation shown, its refusal leaves out both panels alone and that of Train both tables alone, each time in the words of the reader.

    The changed Source belongs to a case that only the larger selection of the surrogate reads. The measured column needs no Dataset, so it
    keeps a panel of its own when the panel that holds it is left out.
    """
    notebook = json.loads((Path(__file__).resolve().parents[2] / "notebooks/03_component_checks.ipynb").read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    shown: list[object] = []
    namespace: dict[str, Any] = {}

    def read(_dataset_id: str, *, membership: str, max_cases: int, **_options: object) -> Iterator[sources.TransientReferenceCase]:
        """Refuse the larger selection of one membership as the reader does and give one case of every other."""
        if (membership, max_cases) == (refused, namespace["SURROGATE_CASES"]):
            message = f"A Source of the {membership} cases changed."
            raise ValueError(message)
        return iter([_drying_case("lentil")])

    monkeypatch.setattr("IPython.display.display", shown.append)
    monkeypatch.setattr(sources, "iter_transient_reference_cases", read)
    monkeypatch.setattr(increments, "fit_train_scaling", lambda *_args, **_options: transient_scaling(spatial_view((21, 21)), state_std=2.0))
    # The numbers have their own tests; here every evidence and both tables are one stand-in.
    table = pd.DataFrame({"measured": [1.0]})
    for name in ("transient_decisions", "transient_settings"):
        monkeypatch.setattr(summary, name, lambda **_evidence: table)
    evidence = ("drying_physics", "drying_approximation", "step_inlet", "stride_errors", "drying_mirror", "boundary_by_step", "padding_fills")
    stand_ins = {**dict.fromkeys(evidence, lambda *_args: table), "drying_inputs": lambda *_args: (table, table)}
    for cell in ("component-checks-setup", "component-checks-transient-panel", "a66f39e2", "component-checks-summary-drying", "824997a1"):
        source = cells[cell].replace('MEMBERSHIP = "train"', 'MEMBERSHIP = "validation"')
        exec(compile(source, cell, "exec"), namespace)  # noqa: S102 -- execute only maintained notebook code
        namespace |= stand_ins
    panels, tables = (sum(isinstance(item, kind) for item in shown) for kind in (widgets.VBox, Styler))
    assert (panels, tables) == ((1, 2) if refused == "validation" else (2, 0))
    assert sum(f"A Source of the {refused} cases changed." in str(item.data) for item in shown if isinstance(item, Markdown)) == 2


def test_the_drying_scaling_is_the_one_of_the_train_cases_when_validation_is_shown(transient_package: dict[str, Any]) -> None:
    """The scaling counts and names the Train cases, all or the leading ones, and the scan divides the increments of the validation case by it."""
    root, dataset_id, partition = (transient_package[key] for key in ("root", "train_dataset", "case_partition"))
    model_inputs = {"pressure": True, "equilibrium_distance": False, "kinetics": "drawn"}
    config = {"data": {"spatial_stride": 1}, "model_inputs": model_inputs, "temporal": {"temporal_conditioning": {"kind": "none"}}}
    leading, scaling = (increments.fit_train_scaling(dataset_id, config=config, storage_root=root, max_cases=limit) for limit in (1, None))
    for fitted, members in ((leading, partition["train"][:1]), (scaling, partition["train"])):
        assert fitted.train_membership_digest == common.serialization.canonical_json_sha256(members)
        assert fitted.train_case_count == len(members)

    train = sources.iter_transient_reference_cases(dataset_id, membership="train", storage_root=root)
    means = [case.states["T"].astype(np.float64).mean() for case in train]
    assert float(scaling.group("state").mean[0]) == pytest.approx(np.mean(means), rel=1e-6)

    shown = list(sources.iter_transient_reference_cases(dataset_id, membership="validation", storage_root=root))
    settings = pd.DataFrame({"model": ["fno"], "modes_y": [4], "modes_x": [4]})
    tables = increments.scan_transient_cases(shown, scaling=scaling, spatial_stride=1, time_step_h=1.0, settings=settings)
    assert tables.spectral["case"].unique().tolist() == partition["validation"]
    change = np.diff(shown[0].states["T"].astype(np.float64), axis=0)
    assert tables.increments.loc["T", "rms"] == pytest.approx(np.sqrt(np.square(change).mean()) / float(scaling.state_scale[0]), rel=1e-3)


def test_the_steady_scaling_is_the_one_of_the_train_cases_when_validation_is_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    """The recorded digest names the Train cases, and an extreme validation case changes its own truncation errors only."""
    normalization, fitted = datasets.preprocessing.normalization, []
    fit = normalization.fit_steady_scaling
    monkeypatch.setattr(normalization, "fit_steady_scaling", lambda *args, **options: fitted.append(fit(*args, **options)) or fitted[-1])
    train = _reference()
    x, y = (train.inputs[:, train.input_fields.index(name)] for name in ("x", "y"))
    train = _with_outputs(train, u=1e-3 * torch.sin(5.0 * x + y), v=0.2 + 0.05 * torch.cos(3.0 * x))
    shown = dataclasses.replace(train, membership="validation", case_ids=("lentil__v1__digest", "lentil__v2__digest"))
    extreme = dataclasses.replace(shown, outputs=shown.outputs * torch.tensor([1.0, 50.0])[:, None, None, None])
    settings = pd.DataFrame({"model": ["fno"], "modes_y": [4], "modes_x": [4]})
    tables = [spectral.steady_truncation_errors(reference, settings, train=train) for reference in (shown, extreme)]
    plain, beside_extreme = (table[table["case"] == shown.case_ids[0]] for table in tables)
    pd.testing.assert_frame_equal(beside_extreme, plain)
    digest = common.serialization.canonical_json_sha256(list(train.case_ids))
    assert [scaling.train_membership_digest for scaling in fitted] == [digest, digest]
    with pytest.raises(ValueError, match="Train cases only"):
        spectral.steady_truncation_errors(shown, settings, train=shown)


def test_the_input_surrogate_is_fitted_on_train_cases_and_tested_on_the_shown_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    """With validation shown nothing of a validation case reaches a fit, every test sample is one, and the ranges list only them."""
    materials = ("lentil", "chickpea")
    train = [_drying_case(material, seed=seed) for seed, material in enumerate(materials)]
    shown = [dataclasses.replace(_drying_case(material, seed=seed), membership="validation") for seed, material in enumerate(materials, start=2)]
    pairs: set[tuple[int, int]] = set()

    def record(fitted: dict[str, np.ndarray], tested: dict[str, np.ndarray], _variant: object, *, seed: int) -> np.ndarray:
        """Note which cases are fitted and which are tested."""
        pairs.update(itertools.product(fitted["case"], tested["case"]))
        return np.full(len(drying.STATE), 1.0 + seed)

    monkeypatch.setattr(drying, "_surrogate_error", record)
    _errors, ranges = drying.scan_inputs([*train, *shown], membership="validation", time_step_h=1.0)
    assert pairs == {(0, 3), (1, 2)}
    assert list(ranges.index) == [case.case_id for case in shown]


def test_manufactured_fields_bound_backend_errors_and_crop_removes_edge_bands() -> None:
    """Float64 does not raise either backend's error, every error is finite, and a crop column keeps only its bands."""
    errors = steady.manufactured_derivative_errors((0.0, 0.4, 0.0, 0.25), (41, 61))
    assert np.isfinite(errors["relative_error"]).all()
    overview = steady.manufactured_overview(errors)
    crop0 = overview["crop 0"].astype(float)
    for backend in ("fd", "fc"):
        assert crop0[(backend, "float64")] <= crop0[(backend, "float32")] * (1 + 1e-3)
    kept = errors[(errors["backend"] == "fc") & (errors["dtype"] == "float64") & ~errors["band"].isin(["0", "1"])]
    weighted = kept.assign(weight=kept["relative_error"] ** 2 * kept["points"]).groupby(["field", "direction"])[["weight", "points"]].sum()
    fc_crop2 = float(overview["crop 2"].astype(float)[("fc", "float64")])
    assert fc_crop2 == pytest.approx(float(np.sqrt(weighted["weight"] / weighted["points"]).max()))
    assert fc_crop2 < crop0[("fc", "float64")]


def _unit_layer(modes: tuple[int, int]) -> SpectralConv:
    """Return the installed spectral layer with one channel and unit weights."""
    layer = SpectralConv(1, 1, modes, bias=False)
    layer.weight.tensor.data.fill_(1.0)
    return layer


def test_mode_truncation_is_the_installed_layer_and_never_grows_with_more_modes() -> None:
    """Truncation passes on what the layer does with unit weights, all modes reproduce the field, and more modes never lose more."""
    single = torch.randn(1, 1, 20, 30, generator=torch.Generator().manual_seed(2))
    for modes in ((8, 10), (7, 10), (20, 30)):
        assert torch.allclose(spectral.truncate_to_modes(single, modes, padding=0.0).float(), _unit_layer(modes)(single).detach(), atol=1e-5)
    field = torch.randn(1, 2, 24, 36, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    errors = spectral.truncation_errors(field, ("a", "b"), mode_counts=(4, 8, 16, 23), paddings=(0.0,), mode_pairs=[("all", (24, 36))])
    assert errors.loc[errors["axis"] == "config", ["relative_l2", "edge_relative"]].to_numpy() == pytest.approx(0.0, abs=1e-12)
    for (_, axis), group in errors[errors["axis"] != "config"].groupby(["field", "axis"]):
        curve = group.sort_values(f"modes_{axis}")["relative_l2"].to_numpy()
        assert np.all(np.diff(curve) <= 1e-12)
    zero = spectral.truncation_errors(torch.zeros(1, 1, 12, 16), ("z",), mode_counts=(4,), paddings=(0.1,))
    assert (zero[["relative_l2", "edge_relative"]].to_numpy() == 0.0).all()


def test_truncation_keeps_each_sample_mean_so_zero_padding_shows_its_jump() -> None:
    """Constant samples of different values lose energy under zero padding; without padding the kept DC mode reproduces them."""
    fields = torch.stack([torch.full((1, 12, 16), 1.0), torch.full((1, 12, 16), 3.0)])
    errors = spectral.truncation_errors(fields, ("c",), mode_counts=(4,), paddings=(0.0, 0.1))
    assert (errors.loc[errors["padding"] == 0.1, ["relative_l2", "edge_relative"]].to_numpy() > 0.0).all()
    assert errors.loc[errors["padding"] == 0.0, ["relative_l2", "edge_relative"]].to_numpy() == pytest.approx(0.0, abs=1e-12)


def test_stride_floor_restores_linear_fields_from_every_training_grid_and_has_no_row_for_a_step_beyond_the_case() -> None:
    """Fields linear over the bed, the grain water per dry mass of a rough bed, come back; a 2 h case has its states and 1 h changes alone."""
    y_grid, x_grid = np.meshgrid(np.linspace(0.0, 1.0, 11), np.linspace(0.0, 1.0, 21), indexing="ij")
    linear, density = np.stack([(step + 1.0) * x_grid + 2.0 * y_grid for step in range(3)]), np.random.default_rng(0).uniform(600.0, 900.0, (11, 21))
    states = {name: (linear * (density if name.startswith("w_") else 1.0)).astype(np.float32) for name in drying.STATE}
    floor = spectral.stride_floor(dataclasses.replace(_transient_case(), states=states, static={"rho_bu_dry": density}), time_steps_h=(1.0, 8.0))
    assert set(floor[["stride", "step_h"]].itertuples(index=False, name=None)) == set(itertools.product(sources.TRAINING_GRIDS, (0.0, 1.0)))
    assert (floor.loc[floor["stride"] == 1, "max_normalized_rmse"] == 0.0).all()
    assert floor["max_normalized_rmse"].max() < 1e-5


def test_increments_of_a_quarter_hour_case_span_the_model_step_and_a_step_beyond_the_case_is_refused() -> None:
    """On a 0.25 h clock a 0.5 h model step spans two stored intervals; a case shorter than the step has no pair."""
    quarter = dataclasses.replace(_transient_case(), time_hours=np.arange(3) * 0.25, stored_interval_h=0.25)
    assert spectral.model_step_stride(quarter, 0.5) == 2
    with pytest.raises(ValueError, match="no pair"):
        spectral.model_step_stride(quarter, 1.0)
    with pytest.raises(ValueError, match="whole multiple"):
        spectral.model_step_stride(quarter, 0.3)


def test_increment_statistics_count_zeros_and_group_weighted_loss_shares_and_flag_nonuniform_steps() -> None:
    """Exact zeros, the maximum and the shares of the group-weighted state loss are exact; an irregular step is not uniform."""
    task = domain.tasks.registry.get_task("transient_drying")
    channels = task.metric_names
    first = torch.tensor([[[0.0, 0.5]], [[0.1, 0.1]], [[0.2, 0.2]], [[0.0, 0.0]]])
    second = torch.tensor([[[2.0, 0.0]], [[0.1, 0.1]], [[0.2, 0.2]], [[0.0, 0.0]]])
    loss = learning.losses.factory.build_data_loss(task)
    stats = increments.scaled_increment_statistics([torch.stack((first, second))], channels=channels, loss=loss)
    assert stats.loc["T", "zero_fraction"] == 0.5
    assert stats.loc["T", "max"] == 2.0
    assert stats.loc["phi", "q50"] == pytest.approx(0.1, rel=1e-6)
    # Mean squares 1.0625, 0.01, 0.04 and 0 under the weights 1/3, 1/3, 1/6 and 1/6.
    weighted = {"T": 1.0625 / 3, "phi": 0.01 / 3, "w_surf": 0.04 / 6, "w_int": 0.0}
    total = sum(weighted.values())
    assert stats["loss_share"].to_dict() == pytest.approx({name: value / total for name, value in weighted.items()}, rel=1e-6)
    steps = increments.time_step_table({"regular": np.array([0.0, 1.0, 2.0]), "irregular": np.array([0.0, 1.0, 2.5])})
    assert steps["uniform"].to_dict() == {"regular": True, "irregular": False, "all cases": False}


def test_timing_without_cuda_reports_unavailable_gpu_rows_and_measured_cpu_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a GPU the CUDA rows say unavailable instead of substituting hardware; CPU rows carry a positive time."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    reference = _reference()
    frame = timing.time_physics_loss(
        reference.inputs,
        reference.outputs,
        input_fields=reference.input_fields,
        output_fields=reference.output_fields,
        backends=steady.DERIVATIVE_BACKENDS,
        crop=1,
        warmups=0,
        repeats=1,
    )
    gpu, cpu = frame[frame["device"] == "cuda"], frame[frame["device"] == "cpu"]
    assert set(gpu["backend"]) == set(cpu["backend"]) == {"fd", "fc"}
    assert (gpu["status"] == "unavailable").all()
    assert (cpu["status"] == "measured").all()
    assert (cpu["median_ms"].astype(float) > 0).all()


def test_best_approximation_reproduces_the_padded_modes_and_ignores_scale_and_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A mode of the padded period is represented exactly only at its padding; a ramp needs padding, and an affine change cancels."""
    height, width, padding = 24, 40, 0.1
    period = round(1.2 * (width - 1))
    wave = torch.cos(2.0 * math.pi * 3.0 * torch.arange(width) / period + 0.4).expand(height, width)
    ramp = torch.linspace(0.0, 1.0, width, dtype=torch.float64).expand(height, width)
    fields = torch.stack([wave.to(torch.float64), ramp, 7.0 * ramp + 300.0])[None]
    errors = spectral.truncation_errors(fields, ("wave", "ramp", "scaled"), mode_counts=(8,), paddings=(0.0, padding), mode_pairs=[("8x8", (8, 8))])
    assert errors.loc[errors["axis"] != "config", "best_l2"].isna().all()
    best = errors[errors["axis"] == "config"].pivot_table(index="padding", columns="field", values="best_l2").to_dict()
    assert best["wave"][padding] == pytest.approx(0.0, abs=1e-6)
    assert best["wave"][0.0] > 1e-2
    assert best["ramp"][padding] < 0.2 * best["ramp"][0.0]
    assert best["scaled"] == pytest.approx(best["ramp"], rel=1e-6)
    # The table per case holds its worst field: the ramp for the first case, the wave alone for the second.
    monkeypatch.setattr(spectral, "APPROXIMATION_MODES", ((8, 8), (24, 40)))
    table = spectral.approximation_errors({"ramp": fields, "wave": fields[:, [0, 0, 0]]}, ("a", "b", "c"))
    assert list(table.columns) == [(modes, pad) for modes in ("8 x 8", "24 x 40") for pad in spectral.APPROXIMATION_PADDINGS]
    assert table["8 x 8", 0.0].to_dict() == pytest.approx({"ramp": max(best["ramp"][0.0], best["wave"][0.0]), "wave": best["wave"][0.0]})
    assert table["24 x 40", 0.0].to_numpy() == pytest.approx(0.0, abs=1e-6)


def test_best_approximation_spans_exactly_the_fields_the_installed_layer_can_output() -> None:
    """
    Every output of a padded layer is reproduced, the space is no larger than its outputs span, and the discarded sign of a wave is not reached.

    An even mode count keeps the highest y frequency with one sign only: of cos(2 pi (-4 y + x)) and cos(2 pi (4 y + x)) only the first.
    """
    shape, modes, padding = (12, 16), (4, 6), 0.2
    noise = torch.randn(80, 1, 15, 21, generator=torch.Generator().manual_seed(0))
    outputs = _unit_layer(modes)(noise).detach()[..., 1:-2, 2:-3].to(torch.float64)
    assert float(spectral._best_approximation_error(outputs, modes, padding=padding)) < 1e-10 * float(outputs.square().mean())
    nodes = math.prod(shape)
    impulses = torch.eye(nodes, dtype=torch.float64).reshape(1, nodes, *shape)
    dimension = nodes - nodes * float(spectral._best_approximation_error(impulses, modes, padding=padding).sum())
    assert dimension == pytest.approx(int(torch.linalg.matrix_rank(outputs.flatten(1), rtol=1e-5)))

    y, x = torch.meshgrid(torch.arange(24.0) / 24.0, torch.arange(40.0) / 40.0, indexing="ij")
    waves = torch.stack([torch.cos(2.0 * math.pi * (4.0 * sign * y + x)) for sign in (-1.0, 1.0)])[None]
    errors = spectral.truncation_errors(waves, ("kept", "discarded"), mode_counts=(), paddings=(0.0,), mode_pairs=[("8x8", (8, 8))])
    assert errors.set_index("field")["best_l2"].to_dict() == pytest.approx({"kept": 0.0, "discarded": 1.0}, abs=1e-3)


def _drying_case(material: str, *, steps: int = 8, seed: int = 0) -> sources.TransientReferenceCase:
    """Return a 21 x 21 case whose states change linearly in time from random fields; the pressure falls from 1 % of the reference pressure."""
    generator = np.random.default_rng(seed)
    y_grid, x_grid = np.meshgrid(np.linspace(0.0, 0.5, 21), np.linspace(0.0, 0.6, 21), indexing="ij")
    levels = {"T": (300.0, 5.0), "phi": (0.5, 0.05), "w_surf": (100.0, 10.0), "w_int": (120.0, 10.0)}
    hours = np.arange(steps, dtype=np.float64)
    states = {
        name: (level + spread * generator.random((21, 21)) + 0.02 * spread * hours[:, None, None]).astype(np.float32)
        for name, (level, spread) in levels.items()
    }
    static = {name: np.full((21, 21), value) for name, value in (("u", 0.0), ("v", 0.2), ("eps_bed", 0.4), ("rho_bu_dry", 1.0))}
    static |= {"x": x_grid, "y": y_grid, "p": 1013.25 * (1.0 - 2.0 * y_grid)}
    inlet = np.array([[305.0, 0.01], [305.0, 0.01]])
    return dataclasses.replace(
        _transient_case(steps=steps),
        case_id=f"{material}__case_{seed:04d}__digest",
        material_family=material,
        time_hours=hours,
        states=states,
        static=static,
        inlet_schedule=domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, steps - 1.0]), inlet),
    )


def _calm_bed(steps: int, *, warm: tuple[int, ...] = (), seed: int = 0) -> sources.TransientReferenceCase:
    """Return a bed in equilibrium with its inlet that is 1 K warmer at the given hours alone, where no term sees the 1 % error."""
    calm = _transient_case(steps=steps)
    omega = float(generation.cases.schedule.relative_humidity_to_humidity_ratio(np.array(0.5), np.array(300.0), pressure=101325.0))
    states = {name: values / 0.9 if name.startswith("w_") else values.copy() for name, values in calm.states.items()}
    states["T"][list(warm)] += 1.0
    inlet = domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, steps - 1.0]), np.array([[300.0, omega], [300.0, omega]]))
    return dataclasses.replace(calm, case_id=f"lentil__case_{seed:04d}__digest", states=states, inlet_schedule=inlet)


def test_physics_floors_vanish_at_equilibrium_and_every_start_hour_up_to_the_end_of_the_case_is_covered() -> None:
    """A uniform bed in equilibrium has no interior floor and sees the 1 % error; the single starts end with the last transition of the case."""
    settings = (drying.MAINTAINED._replace(crop=1), drying.MAINTAINED._replace(time_scheme="backward_euler"))
    floors = drying.physics_term_floors(_calm_bed(8), time_step_h=1.0, settings=settings)
    assert floors.loc[floors["term"] != "boundary", "floor"].max() < 1e-10
    assert floors.loc[floors["term"].isin(["surface_water", "internal_water"]), "share"].max() < 1e-3
    spread = floors[floors["sample"] == "spread"]
    assert spread["start_h"].min() == drying.PHYSICS_START_H[1.0]
    assert {column[:4] for column in drying.case_shares(floors).dropna(axis=1).columns} == {(1.0, *setting) for setting in settings}
    assert drying.start_shares(floors).columns.tolist() == [*np.arange(7.0)]


def test_a_start_off_the_chain_of_a_longer_step_counts_for_the_hour_from_which_the_physics_loss_sees_the_error() -> None:
    """
    A bed in equilibrium that is 1 K warmer at 2 and 3 h alone fails a 4 h step from these hours, which the chain 0, 4, 8 h never visits.

    With four starts per hour the worst of them counts for the hour.
    """
    floors = drying.physics_term_floors(_calm_bed(13, warm=(2, 3)), time_step_h=4.0, settings=())
    for rows, blind in ((floors, [2.0, 3.0]), (floors.assign(start_h=floors["start_h"] / 4.0), [0.0])):
        shares = drying.start_shares(rows)
        assert shares.columns[(shares > summary.TERM_SHARE_MAX).any()].tolist() == blind
        assert summary.select_start(shares.median()) == blind[-1] + 1.0


def test_every_loss_term_is_measured_on_the_transitions_training_forms_also_after_the_shorter_cases_have_ended() -> None:
    """
    For two cases of 9 h and one of 17 h both tables hold the pairs of the offset chains that the training runtime lists, at every model step.

    The longest bed is 1 K warmer at 12 h alone: only steps into and out of this hour fail, and they move the start hour of every step behind it.
    """
    cases, steps = [_calm_bed(10), _calm_bed(10, seed=1), _calm_bed(18, warm=(12,), seed=2)], drying.MODEL_STEPS_H
    physics = pd.concat([drying.physics_term_floors(case, time_step_h=step_h, settings=()) for step_h in steps for case in cases], ignore_index=True)
    boundary = pd.concat([drying.boundary_term_floors(case) for case in cases], ignore_index=True)
    chains = datasets.runtime.transient.expand_item_references(
        [(index, case.time_hours.size) for index, case in enumerate(cases)],
        stored_interval_h=1.0,
        sampling=datasets.contracts.transient.EVALUATION_SAMPLING,
        time_steps_h=steps,
        chain_view="every_offset",
    )
    trained = {(cases[chain.case_index].case_id, chain.time_step_h, float(start)) for chain in chains for start in chain.positions[:-1]}
    for table, started in ((physics, lambda _step_h: 0.0), (boundary, drying.physics_start_h)):
        expected = {key for key in trained if key[2] >= started(key[1])}
        assert set(table[["case", "step_h", "start_h"]].itertuples(index=False, name=None)) == expected

    evidence = summary._start_evidence(_on_grids(physics))
    assert evidence.holds is False
    # Every step before 8 h misses the hours into and out of 12 h; the 8 h step only the one into it, from 4 h.
    assert evidence.measured.count("rule gives 13; sensitive: 0 without one of the cases") == 3 * len(sources.TRAINING_GRIDS)
    assert re.findall(r"from hour (\d+) on fewer than 3 cases", evidence.measured) == ["9", "8", "6", "2"]
    for step_h, blind in zip(steps, ([11.0, 12.0], [10.0, 12.0], [8.0, 12.0], [4.0]), strict=True):
        table = drying.start_table(_on_grids(physics[physics["step_h"] == step_h]))
        for grid in sources.TRAINING_GRIDS.values():
            assert table.index[table[grid] > summary.TERM_SHARE_MAX].tolist() == blind
        assert table.loc[blind, "cases"].tolist() == [1] * len(blind)


def test_a_case_too_short_for_a_model_step_adds_nothing_to_the_tables_of_the_longer_ones() -> None:
    """A 3 h case has no 4 h step and from a physics start hour on no step at all; the table of a longer case beside it stays as it is."""
    longer, short = _drying_case("lentil", steps=9), _drying_case("lentil", steps=4, seed=1)
    for table in (
        lambda case: drying.physics_term_floors(case, time_step_h=4.0),
        lambda case: drying.boundary_term_floors(case).query("step_h > 1.0"),
    ):
        alone = table(longer).reset_index(drop=True)
        pd.testing.assert_frame_equal(pd.concat([table(short), alone], ignore_index=True), alone)


def test_the_edges_of_the_boundary_term_average_to_the_term_of_the_loss_and_both_ends_to_the_mean_of_their_squares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    At every stored start and step the mean over edges and equations is the boundary term of the loss; a uniform warm bed misses the inlet humidity.

    Under an inlet humidity ratio that rises over the case this miss is known at every hour, for the bed as it is and with a uniform error of 1 %,
    and unequal at the two ends of a step, which both carry the error.
    """
    case = _drying_case("lentil", steps=22)
    whole = drying.boundary_term_floors(case).query('edge == "all" and form == "end of step"')
    for step_h in drying.MODEL_STEPS_H:
        start = drying.physics_start_h(step_h)
        floors = drying.physics_term_floors(case, time_step_h=step_h, settings=()).query('term == "boundary" and start_h >= @start')
        term, total = (rows.sort_values(["seed", "start_h"]) for rows in (floors, whole[whole["step_h"] == step_h]))
        assert total["start_h"].tolist() == term["start_h"].tolist() == [*np.arange(start, 22.0 - step_h)] * len(drying.ERROR_SEEDS)
        assert total[["floor", "share"]].to_numpy() == pytest.approx(term[["floor", "share"]].to_numpy())

    # Bed, ambient air and inlet air have 300 K; the humidity ratio of the inlet is not that of the pore air.
    amplitude, physics, hours = drying.ERROR_AMPLITUDE, drying.physics, torch.arange(8, dtype=torch.float64)
    monkeypatch.setattr(drying, "_error_shapes", lambda shape, _seed: torch.full((len(drying.STATE), *shape), amplitude, dtype=torch.float64))
    inlet = domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, 7.0]), np.array([[300.0, 0.01], [300.0, 0.017]]))
    uniform = dataclasses.replace(_transient_case(steps=8), inlet_schedule=inlet)
    fixed, warm = physics.drying_fixed_values(uniform.constants), torch.full_like(hours, 300.0)

    def squares(phi: float) -> np.ndarray:
        """Return the squared scaled miss at every hour for one relative humidity of the pore air."""
        incoming = physics.inlet_vapour_density(warm, 0.01 + 0.001 * hours, fixed)
        missed = domain.moist_air.vapour_density(torch.full_like(hours, phi), warm, fixed.M_v) - incoming
        return (0.2 * missed / (1e-5 * 600.0 * 0.5)).square().numpy()

    given, wrong = squares(0.5), squares(0.5 * (1.0 + amplitude))
    rows = drying.boundary_term_floors(uniform)
    table = rows[rows["step_h"] == 1.0].pivot_table(index="start_h", columns=["form", "edge"], values=["floor", "response", "share"])
    assert table.index.tolist() == [3.0, 4.0, 5.0, 6.0]
    for form, ends in (("end of step", [slice(4, None)]), ("both ends", [slice(3, -1), slice(4, None)])):
        floor, value = (np.mean([part[end] for end in ends], axis=0) for part in (given, wrong))
        for edge, parts in (("inlet_vapour", 1), ("all", len(drying.EDGE_TERMS))):
            assert table["floor", form, edge].to_numpy() == pytest.approx(floor / parts)
            assert table["response", form, edge].to_numpy() == pytest.approx(np.abs(value - floor) / parts)
            assert table["share", form, edge].to_numpy() == pytest.approx(floor / np.abs(value - floor))
        assert table["floor"][form].drop(columns=["inlet_vapour", "all"]).to_numpy() == pytest.approx(0.0, abs=1e-20)


def test_the_padding_fills_continue_a_field_by_zeros_its_edge_value_or_its_mirror_image() -> None:
    """
    For rows that are constant along the flow a hand-made continuation and one transform across it give what the kept modes lose.

    The mirror image continues three half waves as a mode of the padded width of 2 (20 - 1) nodes, so nothing is lost; only zeros tear a constant.
    """
    rows = {"constant": np.ones(20), "half waves": np.cos(3.0 * np.pi * np.arange(20) / 19.0), "ramp": np.linspace(0.0, 1.0, 20)}
    samples = {name: torch.from_numpy(row).expand(1, 1, 24, 20) for name, row in rows.items()}
    errors = spectral.padding_fill_errors(samples, modes=(8, 8), padding=0.5).to_dict()
    for name, row in rows.items():
        continued = {"edge value": (np.full(6, row[0]), np.full(12, row[-1])), "mirror": (row[6:0:-1], row[-2:-14:-1])}
        for fill, (before, after) in continued.items():
            spectrum = np.fft.rfft(np.concatenate([before, row, after]))
            spectrum[5:] = 0.0
            lost = np.fft.irfft(spectrum, 38)[6:-12] - row
            assert errors["whole", fill][name] == pytest.approx(np.sqrt(np.square(lost).mean()), abs=1e-9)
    assert errors["whole", "mirror"]["half waves"] < 1e-9
    assert errors["whole", "edge value"]["half waves"] > 0.05
    assert errors["edge", "zeros"]["constant"] > errors["whole", "zeros"]["constant"] > 0.05


def test_the_drying_fields_of_the_shared_checks_are_those_the_network_sees_and_learns() -> None:
    """Inputs start with the states in Train deviations and hold the model step over the grid; outputs are the increments in these deviations."""
    case, scaling = _drying_case("lentil", steps=10), transient_scaling(spatial_view((21, 21)), state_std=2.0)
    inputs, changes = spectral.encoded_transitions(case, scaling=scaling, time_step_h=2.0)
    states, channels = torch.from_numpy(np.stack([case.states[name] for name in drying.STATE], axis=1)), tensorizer_spec().model_channel_names
    starts = [2, 4, 5, 7]
    assert inputs.shape == (len(starts), len(channels), 21, 21)
    assert torch.allclose(inputs[:, :4], states[starts] / 2.0)
    assert (inputs[:, channels.index("dt")] == 2.0).all()
    assert torch.allclose(changes, (states[[start + 2 for start in starts]] - states[starts]) / 2.0)


def test_only_the_point_by_point_outlet_answers_an_error_without_a_mean() -> None:
    """At an outlet of 1 % of the inlet pressure both forms have one floor; a wave of 1 % adds half its square to the mean of the squares alone."""
    reference = _reference()
    pressure = reference.outputs[:, reference.output_fields.index("p")].clone()
    pressure[:, -1] = 0.01 * _INLET_PRESSURE
    table = steady.outlet_forms(_with_outputs(reference, p=pressure))
    assert table["floor"].to_numpy() == pytest.approx(1e-4, rel=1e-5)
    assert table["response"].iloc[0].to_dict() == pytest.approx({"squared mean": 0.0, "point by point": 0.5e-4}, abs=1e-12)
    assert table["share"].iloc[0].to_dict() == pytest.approx({"squared mean": math.inf, "point by point": 2.0}, rel=1e-5)


def test_input_scan_pools_both_materials_and_leaves_a_variant_without_a_change_at_ratio_one() -> None:
    """Every variant is fitted both ways per draw; with unit dry density water per dry mass is the plain input, so its ratio is one."""
    cases = [_drying_case(material, seed=seed) for seed, material in enumerate(("lentil", "lentil", "chickpea", "chickpea"))]
    errors, ranges = drying.scan_inputs(cases, membership="train", time_step_h=1.0)
    assert len(errors) == len(drying.INPUT_VARIANTS) * 2 * drying.SURROGATE_DRAWS * len(drying.STATE)
    assert set(zip(errors["train"], errors["test"], strict=True)) == {("lentil", "chickpea"), ("chickpea", "lentil")}
    assert errors.loc[errors["variant"] == "water per dry mass", "ratio"].to_numpy() == pytest.approx(1.0)
    assert np.isfinite(errors["ratio"]).all()
    assert list(ranges.index) == [case.case_id for case in cases]
    assert ranges["pressure_share"].to_numpy() == pytest.approx(0.01)
    assert ranges["change_ratio_w_int"].to_numpy() == pytest.approx(2.0, rel=1e-3)
    assert ranges["grain_water_min"].to_numpy() == pytest.approx([case.states["w_surf"].min() for case in cases])


def test_the_drying_time_read_from_longer_steps_is_compared_with_the_stored_series() -> None:
    """
    The limit 0.05 is crossed at 7.5 h; steps of 2, 4 and 8 h that end with the 9 h case read it off their own line.

    A case that stays wet gives no number, nor does one that is shorter than the step.
    """
    case = _drying_case("lentil", steps=10)
    wet = np.array([1.0, 1.0, 0.9, 0.8, 0.5, 0.3, 0.1, 0.06, 0.04, 0.0])
    row = drying.case_ranges(dataclasses.replace(case, global_series={**case.global_series, "f_wet_dm": wet}), time_step_h=1.0)
    read = [7.0 + 2.0 * 0.01 / 0.06, 5.0 + 4.0 * 0.25 / 0.3, 1.0 + 8.0 * 0.95]
    losses = [row[f"drying_time_loss_{step}h"] for step in (1, 2, 4, 8)]
    assert losses == pytest.approx([0.0, *(abs(value - 7.5) / 7.5 for value in read)])
    row = drying.case_ranges(dataclasses.replace(case, global_series={**case.global_series, "f_wet_dm": wet + 0.1}), time_step_h=1.0)
    assert math.isnan(cast("float", row["drying_time_loss_4h"]))
    short = _drying_case("lentil", steps=6)
    row = drying.case_ranges(dataclasses.replace(short, global_series={**short.global_series, "f_wet_dm": wet[4:]}), time_step_h=1.0)
    assert np.isfinite(cast("float", row["drying_time_loss_4h"]))
    assert math.isnan(cast("float", row["drying_time_loss_8h"]))


def _equilibrium_water(sample: dict[str, np.ndarray]) -> np.ndarray:
    """Return the checked isotherm's equilibrium water at every sampled point."""
    dry_basis = domain.moisture.oswin_equilibrium_dry_basis_moisture(
        sample["state"][..., 1], sample["state"][..., 0], a_osw=12.0, b_osw=-0.05, c_osw=0.35, clip_bounds=(1e-6, 0.999)
    )
    return sample["rho"] * dry_basis


def test_each_input_variant_changes_only_its_own_surrogate_inputs() -> None:
    """The distance is appended, dry basis divides the water columns by the density, and the rates replace the three kinetic scalars at the end."""
    case = _drying_case("lentil")
    sample = drying.sample_nodes(
        dataclasses.replace(case, static={**case.static, "rho_bu_dry": np.full((21, 21), 600.0)}), time_step_h=1.0, draw=0, case_index=0
    )
    plain, unit = drying._surrogate_inputs(sample, drying.InputVariant())
    water, equilibrium, common = slice(6, 12), slice(12, 15), slice(0, 22)
    assert (unit == 1.0).all()
    assert _equilibrium_water(sample) == pytest.approx(plain[:, equilibrium])

    distance, _ = drying._surrogate_inputs(sample, drying.InputVariant(distance=True))
    assert distance[:, : plain.shape[1]] == pytest.approx(plain)
    assert distance[:, plain.shape[1] :] == pytest.approx(plain[:, 6:9] - plain[:, equilibrium])

    dry, unit = drying._surrogate_inputs(sample, drying.InputVariant(dry_basis=True))
    assert dry[:, water] == pytest.approx(plain[:, water] / 600.0)
    assert unit[0].tolist() == [1.0, 1.0, 600.0, 600.0]

    rates, _ = drying._surrogate_inputs(sample, drying.InputVariant(rates=True))
    hourly = 1e-5 * 3600.0
    assert rates[:, common] == pytest.approx(plain[:, common])
    assert rates[0, common.stop :] == pytest.approx([0.4 * hourly, 0.6 * 0.2 * hourly])


def test_variants_share_split_offsets_and_weights_so_that_an_inert_added_input_changes_nothing() -> None:
    """A distance that is the same at every node carries no information; the fit with it is the plain fit."""
    samples = [drying.sample_nodes(_drying_case("lentil", seed=seed), time_step_h=1.0, draw=0, case_index=seed) for seed in range(4)]
    fitted = {key: np.concatenate([sample[key] for sample in samples]) for key in samples[0]}
    fitted["state"][..., 2] = _equilibrium_water(fitted) + 5.0
    tested = drying.sample_nodes(_drying_case("chickpea", seed=9), time_step_h=1.0, draw=0, case_index=9)
    plain, distance = (drying._surrogate_error(fitted, tested, drying.InputVariant(distance=given), seed=1) for given in (False, True))
    assert distance == pytest.approx(plain, rel=1e-6)


def test_nothing_of_a_held_out_case_reaches_the_fit_but_the_choice_of_the_ridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the largest ridge always taken, extreme inputs and changes of one case leave the fit alone exactly when that case is held out."""
    monkeypatch.setattr(drying, "_RIDGE_TOLERANCE", math.inf)
    samples = [drying.sample_nodes(_drying_case("lentil", seed=seed), time_step_h=1.0, draw=0, case_index=seed) for seed in range(4)]
    tested = drying.sample_nodes(_drying_case("chickpea", seed=9), time_step_h=1.0, draw=0, case_index=9)

    def error(extreme: int | None) -> np.ndarray:
        """Return the error on the other material when one case has inputs and changes far outside those of the others."""
        parts = [
            {**sample, **({"local": 1e3 * sample["local"], "change": 1e2 * sample["change"]} if case == extreme else {})}
            for case, sample in enumerate(samples)
        ]
        fitted = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        return drying._surrogate_error(fitted, tested, drying.InputVariant(), seed=1)

    unchanged = [case for case in range(4) if error(case) == pytest.approx(error(None), rel=1e-9)]
    assert len(unchanged) == 1


def test_solver_tables_reproduce_plug_flow_and_report_a_mirrored_drying_case() -> None:
    """The flow solver returns the exact plug flow, both mirror a case on every training grid, and the drying table has one finite row per setting."""
    flow, mirrored = solvers.flow_solver_errors(_reference(21, 31)), solvers.drying_mirror_differences(_drying_case("lentil"))
    assert list(flow["stride"]) == [*sources.TRAINING_GRIDS] * 2
    assert flow[["p", "velocity", "mirror"]].to_numpy().max() < 1e-6
    assert list(mirrored["stride"]) == [*sources.TRAINING_GRIDS]
    assert mirrored["mirror"].max(skipna=False) < summary.MIRROR_DIFFERENCE_MAX
    table = solvers.drying_solver_errors(_drying_case("lentil"))
    assert len(table) == len(solvers.classical_solvers.drying.SETTINGS)
    assert np.isfinite(table[["T", "phi", "w_surf", "w_int", "balance_gap"]].to_numpy()).all()
    assert table["balance_gap"].max() < 1e-3


def test_the_digitised_points_agree_with_the_axes_of_the_figure() -> None:
    """The first circle lies on the tick of 6 % at a quarter of the way to 20 cm, the fifth just below that of 13 % a third past 40 cm."""
    assert len(solvers.MEASURED_MOISTURE) == 12
    for index, by_hand in ((0, (5.5, 6.05)), (4, (46.2, 12.95))):
        assert (np.abs(np.subtract(solvers.MEASURED_MOISTURE[index], by_hand)) <= (0.5, 0.1)).all()


def test_the_measured_column_is_met_by_the_present_rapeseed_record() -> None:
    """The solution has the front, the bottom and the difference of a finer one, and the ends of a support move what they act on."""
    profiles, table = solvers.measured_column()
    assert ["measured", *profiles] == list(table.index)
    # On half the node distance and a twelfth of the step the three numbers are 44.67 cm, 6.743 % and 0.491 points.
    bottom, front, difference = table.to_numpy()[1]
    assert front == pytest.approx(44.67, abs=0.1)
    assert bottom == pytest.approx(6.743, abs=0.005)
    assert difference == pytest.approx(0.491, abs=0.005)
    slow, fast, light, heavy = (profiles[label] for label in profiles.columns[1:])
    steepness = [np.gradient(profile, profiles.index).max() for profile in (slow, profiles["nominal"], fast)]
    assert steepness == sorted(steepness)
    assert table["front_cm"].iloc[4] > front > table["front_cm"].iloc[5]
    assert (light <= heavy + 1e-3).all()


def _swinging_case(hours: int = 4, *, interval_h: float = 1.0) -> sources.TransientReferenceCase:
    """Return a case whose inlet temperature swings by 15 K from one full hour to the next, so that the inlet has a kink at every full hour."""
    swing = np.stack([np.where(np.arange(hours + 1) % 2 == 0, 300.0, 315.0), np.full(hours + 1, 0.01)], axis=1)
    schedule, steps = domain.time_axis.PiecewiseLinearSchedule(np.arange(hours + 1.0), swing), round(hours / interval_h) + 1
    case = _drying_case("lentil", steps=steps)
    return dataclasses.replace(case, time_hours=np.arange(steps) * interval_h, stored_interval_h=interval_h, inlet_schedule=schedule)


def _rebuilt_inlet(schedule: domain.time_axis.PiecewiseLinearSchedule, start_h: float, step_h: float) -> domain.time_axis.PiecewiseLinearSchedule:
    """Return the inlet of a model step that is rebuilt from its three numbers, for a step that has one."""
    inlet = solvers._step_inlet(schedule, start_h, step_h, pressure=101325.0)
    assert inlet is not None
    return inlet


def test_a_step_loses_what_the_inlet_does_between_its_start_and_end() -> None:
    """
    An inlet that swings every hour costs a 4 h step, although the state may return, and no 2 h step from a full hour.

    Such a step holds one knot, which the mean gives, and loses as little as a 1 h step between hourly nodes.

    The first step knows the start ramp: a ramp to the first node and a straight line after it are rebuilt exactly.
    """
    case = _swinging_case()
    losses = solvers.step_inlet_losses(case).groupby("step_h")["loss"].max()
    assert max(losses[1.0], losses[2.0]) < 1e-6
    assert losses[4.0] > 1e-3
    ramp = domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, 0.25, 2.0]), np.array([[290.0, 0.006], [310.0, 0.01], [306.0, 0.008]]))
    rebuilt = _rebuilt_inlet(ramp, 0.0, 2.0)
    assert rebuilt.at(np.linspace(0.0, 2.0, 9)) == pytest.approx(ramp.at(np.linspace(0.0, 2.0, 9)))
    later = _rebuilt_inlet(case.inlet_schedule, 1.0, 2.0)
    assert later.at(np.linspace(0.0, 2.0, 9)) == pytest.approx(case.inlet_schedule.at(np.linspace(1.0, 3.0, 9)))
    longer = _rebuilt_inlet(case.inlet_schedule, 0.0, 4.0)
    assert longer.at([0.0, 4.0]) == pytest.approx(case.inlet_schedule.at([0.0, 4.0]))
    assert longer.mean(0.0, 4.0) == pytest.approx(case.inlet_schedule.mean(0.0, 4.0), rel=1e-12)


def test_the_inlet_loss_takes_full_and_other_start_hours_of_training_in_their_shares() -> None:
    """
    Of the 29 hourly steps that training forms on 8 h with quarter-hour states, eight are taken: two from a full hour and six from between.

    Every fourth step of the list, which even picks in the order of time would take, starts at a full hour. A shorter list is taken whole.
    """
    case = _swinging_case(8, interval_h=0.25)
    rows = solvers.step_inlet_losses(case)
    for step_h in drying.MODEL_STEPS_H:
        trained = case.time_hours[drying.training_transitions(case, step_h)[:, 0]]
        taken = rows.loc[rows["step_h"] == step_h, "start_h"]
        assert taken.is_unique
        assert set(taken) <= set(trained)
        assert len(taken) == min(8, trained.size)
        assert abs((taken % 1.0 == 0.0).mean() - (trained % 1.0 == 0.0).mean()) <= 1.0 / len(taken)
    hourly = rows[rows["step_h"] == 1.0]
    assert sorted(hourly["start_h"]) == [0.0, 0.25, 1.5, 2.75, 4.0, 4.25, 5.5, 6.75]
    assert rows["full_hour"].tolist() == (rows["start_h"] % 1.0 == 0.0).tolist()

    table = solvers.inlet_loss_overview(rows).to_dict("index")
    for full, name in ((True, "full hour"), (False, "other")):
        losses = hourly.loc[hourly["full_hour"] == full, "loss"]
        assert table[1.0, name] == pytest.approx({"median": losses.median(), "90 %": losses.quantile(0.9), "steps": losses.size})


def test_an_inlet_kink_on_the_full_hour_costs_a_start_at_the_half_hour_so_that_no_model_step_passes() -> None:
    """
    A 1 h step from a full hour sees the whole inlet, one from the half hour has the kink inside and misses the limit.

    A 2 h step sees it from a full hour alone. The row decides on all starts, so no step passes with half-hour starts and 2 h pass without
    them.
    """
    ranges = _transient_tables()["ranges"]
    rows = solvers.step_inlet_losses(_swinging_case(interval_h=0.5))
    losses = rows.set_index(["step_h", "start_h"])["loss"]
    assert losses[1.0, 1.0] < 1e-6
    assert losses[1.0, 1.5] > summary.STEP_LOSS_MAX
    assert losses[2.0, 1.0] < 1e-6
    assert losses[2.0, 0.5] > summary.STEP_LOSS_MAX
    row = summary._step_evidence(rows, ranges, time_step_h=1.0)
    assert "nothing can be chosen; at 1 and 2 h only the other start hours miss the limit" in row.measured
    assert row.holds is None
    hourly = summary._step_evidence(solvers.step_inlet_losses(_swinging_case()), ranges, time_step_h=1.0)
    assert "rule gives 2." in hourly.measured


def _generated_inlet() -> domain.time_axis.PiecewiseLinearSchedule:
    """Return the first eight hours of a generated plan: a 10 min start ramp in rows of one minute, then hourly knots of weather and heater."""
    service, fixed = generation.cases.schedule, {"p_ref": 101325.0, "weather_timescale": 35.0, "weather_saturation_limit": 0.95}
    weather = {"T_mean": 291.15, "rh_mean": 0.72, "day_half_range": 5.5, "day_to_day_std": 1.7, "start_hour": 12.0}
    heater = {"rise_mean": 8.0, "rise_std": 5.0, "timescale": 4.0, "inlet_cap": 308.15}
    values = {**{f"weather.{name}": value for name, value in weather.items()}, **{f"heater.{name}": value for name, value in heater.items()}}
    plan = service.generate_schedule(values, {"regular_times": [float(hour) for hour in range(9)], "interval": 1.0}, fixed, seeds=_PLAN_SEEDS)
    built = service.build_comsol_boundary_schedule(
        plan,
        {"duration_h": 1.0 / 6.0},
        initial_temperature=290.0,
        initial_dry_basis_moisture=np.full((2, 2), 0.18),
        bed_y_coordinates=np.array([[0.0, 0.0], [0.1, 0.1]]),
        oswin_parameters={"A_osw": 12.06202053, "B_osw": -0.0573838, "C_osw": 0.34338283},
        pressure=101325.0,
    )
    table = np.asarray(built.values)
    return domain.time_axis.PiecewiseLinearSchedule(table[:, 0], table[:, 1:])


def test_the_first_model_step_rebuilds_the_start_ramp_of_the_generated_schedule_from_its_three_numbers() -> None:
    """
    Between hourly knots the start, the end and the mean give the whole first hour back, whose humidity ratio bends over ten rows.

    A longer first step has knots after the ramp, which its three numbers leave open, so it is the parabola of every other such step.
    """
    schedule = _generated_inlet()
    assert schedule.times_h[:12] == pytest.approx([*(np.arange(11) / 60.0), 1.0])
    rebuilt = _rebuilt_inlet(schedule, 0.0, 1.0)
    minutes = np.linspace(0.0, 1.0, 121)
    assert rebuilt.at(minutes) == pytest.approx(schedule.at(minutes), rel=1e-9)
    longer = _rebuilt_inlet(schedule, 0.0, 4.0)
    assert longer.at([0.0, 4.0]) == pytest.approx(schedule.at([0.0, 4.0]))
    assert longer.mean(0.0, 4.0) == pytest.approx(schedule.mean(0.0, 4.0), rel=1e-9)
    assert np.diff(longer.at(np.linspace(0.0, 4.0, 9)), n=3, axis=0) == pytest.approx(0.0, abs=1e-9)


def test_a_step_whose_rebuilt_inlet_is_no_physical_air_is_reported_and_left_out() -> None:
    """
    The given inlet is physical; the step has no loss, and the row of the model step counts it and decides on the others.

    Its temperature has a flat dip between equal ends, and the parabola with its mean goes half as deep again.
    """
    hours = np.arange(9.0)
    values = np.stack([np.array([*[300.0] * 5, *[291.0] * 3, 300.0]), np.full(hours.size, 0.012)], axis=1)
    assert 0.0 < generation.cases.schedule.derived_relative_humidity_extrema(*values.T, pressure=101325.0)[1] < 0.96
    schedule = domain.time_axis.PiecewiseLinearSchedule(hours, values)
    case = dataclasses.replace(_drying_case("lentil", steps=hours.size), inlet_schedule=schedule)
    inlet = solvers.step_inlet_losses(case)
    assert inlet.loc[~inlet["rebuilt"], ["step_h", "start_h"]].to_numpy().tolist() == [[4.0, 4.0]]
    assert inlet["loss"].isna().tolist() == (~inlet["rebuilt"]).tolist()
    ranges = pd.DataFrame([drying.case_ranges(case, time_step_h=1.0)]).set_index("case")
    assert f"1 of {len(inlet)} steps" in summary._step_evidence(inlet, ranges, time_step_h=1.0).measured


def test_both_inlets_of_a_step_start_from_one_state_on_the_volumes_of_the_solver() -> None:
    """
    A later start loses what two runs lose that never stop, and a checkerboard that the volumes average out leaves every loss alone.

    A restart from the stored grid would count the smoothing of a warm spot and the lost checkerboard as changes over the step.
    """
    plain, nodes = _swinging_case(6), np.arange(21)
    heights, schedule = {"T": 5.0, "phi": 0.05, "w_surf": 10.0, "w_int": 10.0}, plain.inlet_schedule

    def bed(pattern: np.ndarray) -> sources.TransientReferenceCase:
        """Return the case with uniform states plus one pattern."""
        states = {
            name: (values.mean() + heights[name] * np.broadcast_to(pattern, values.shape)).astype(np.float32) for name, values in plain.states.items()
        }
        return dataclasses.replace(plain, states=states)

    board = np.where(np.add.outer(nodes, nodes) % 2 == 0, 1.0, -1.0)
    smooth, rough = (solvers.step_inlet_losses(bed(pattern))["loss"].to_numpy() for pattern in (0.0 * board, board))
    assert smooth.max() > 0.1
    assert rough == pytest.approx(smooth, rel=1e-2)

    hat = 1.0 - np.abs(nodes - 10) / 10
    spot = bed(np.outer(hat, hat))
    part, before = _rebuilt_inlet(schedule, 2.0, 4.0), np.array([0.0, 1.0])
    times, nodal = np.concatenate((before, 2.0 + part.times_h)), np.concatenate((schedule.at(before), part.at(part.times_h)))
    problem, widths = solvers.drying_problem(spot), np.array([0.25, 0.5, 0.25])
    runs = [dataclasses.replace(problem, schedule=inlet) for inlet in (schedule, domain.time_axis.PiecewiseLinearSchedule(times, nodal))]
    solve = solvers.classical_solvers.drying.solve_drying
    full, other = (solve(run, end_h=6.0, step_h=0.25, stride=10).states[..., ::10, ::10].astype(np.float64) for run in runs)
    missed, change = (np.sqrt(np.einsum("cyx,y,x->c", np.square(gap), widths, widths)) for gap in (other[6] - full[6], full[6] - full[2]))
    losses = solvers.step_inlet_losses(spot).set_index(["step_h", "start_h"])["loss"]
    assert losses[4.0, 2.0] == pytest.approx((missed / change).max(), rel=2e-3)


def test_two_campaigns_that_share_a_material_and_a_case_number_stay_two_cases() -> None:
    """Every table keys its rows by the full package ID, so no pivot merges the two and leaving one out keeps the other; labels are for display."""
    ids = ("lentil__case_0001__0a1b", "lentil__case_0001__9f8e")
    reference = dataclasses.replace(_reference(21, 31), case_ids=ids)
    sensitivity = steady.evaluate_sensitivity(reference, settings=(("fd", 0),), perturbations=(steady.CROP_PERTURBATION,), seeds=(1,))
    assert tuple(steady.crop_shares(sensitivity).index) == ids
    assert tuple(solvers.flow_solver_errors(reference)["case"].unique()) == ids

    cases = [dataclasses.replace(_drying_case("lentil", seed=seed), case_id=case_id) for seed, case_id in enumerate(ids)]
    physics = pd.concat([drying.physics_term_floors(case, time_step_h=1.0, settings=(drying.MAINTAINED,)) for case in cases])
    _errors, ranges = drying.scan_inputs(cases, membership="train", time_step_h=1.0)
    assert tuple(drying.case_shares(physics).index) == tuple(drying.start_shares(physics).index) == tuple(ranges.index) == ids
    restored = partial(spectral.stride_floor, time_steps_h=(1.0,))
    for table in (solvers.step_inlet_losses, solvers.drying_solver_errors, solvers.drying_mirror_differences, restored):
        assert tuple(pd.concat([table(case) for case in cases])["case"].unique()) == ids

    labels = plots.case_labels([*ids, "chickpea__case_0001__0a1b"])
    assert len(set(labels.values())) == 3
    shown = plots.with_case_labels(ranges)
    assert list(shown.index) == list(plots.with_case_labels(ranges.T).columns) == list(plots.with_case_labels(ranges.reset_index())["case"])
    assert list(shown.index) == list(labels.values())[:2]


_CASES = ["a", "b", "c"]


def _on_grids(full: pd.DataFrame, others: dict[int, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Return the tables of every training grid as one, by default the full grid's on all of them."""
    return pd.concat({stride: (others or {}).get(stride, full) for stride in sources.TRAINING_GRIDS}, names=["stride"])


def _approximation(planned: float = 0.006) -> pd.DataFrame:
    """Return errors of three cases at which 40 x 64 modes and padding 0.06 are the smallest sufficient setting, with the error ``planned``."""
    columns = pd.MultiIndex.from_product([("30 x 48", "40 x 64"), (0.0, 0.025, 0.06, 0.1)], names=["modes", "padding"])
    values = [0.1, 0.05, 0.02, 0.02, 0.08, 0.02, planned, 0.0058]
    return pd.DataFrame(np.outer([0.9, 1.0, 1.1], values), index=_CASES, columns=columns)


def _steady_shares(uncropped: float) -> pd.DataFrame:
    """Return momentum floor shares of three cases, ``uncropped`` being the median without a crop."""
    columns = pd.MultiIndex.from_product([("fc", "fd"), (0, 1, 2)], names=["backend", "crop"])
    return pd.DataFrame(np.outer([0.9, 1.0, 1.1], [0.5, 0.1, 0.05, uncropped, 1e-3, 9e-4]), index=_CASES, columns=columns)


def _mirrored(*failing: int) -> pd.DataFrame:
    """Return the mirror difference of one case on every training grid, none or, on the ``failing`` ones, a whole variation."""
    return pd.DataFrame([{"case": "a", "stride": stride, "mirror": float(stride in failing)} for stride in sources.TRAINING_GRIDS])


def _steady_table(**changes: Any) -> pd.DataFrame:
    """Return the steady decisions on evidence at which every rule agrees with the plan, apart from the changes."""
    evidence = {
        "shares": _on_grids(_steady_shares(0.005)),
        "approximation": _approximation(),
        "solver": _mirrored(),
        "walls": (None, 0.98, 0.0),
    }
    return summary.steady_decisions(**{**evidence, **changes})


def test_selection_rules_take_the_smallest_sufficient_value() -> None:
    """
    A negligible value or no further gain ends the search, and the first passing one in order of cost wins, or none.

    A start hour counts only if no later one leaves the limit, and a step only if every shorter one was measured and stays within it.
    """
    assert summary.select_smallest(pd.Series({0: 0.009, 1: 1e-4}), negligible=0.01) == 0
    assert summary.select_smallest(pd.Series({0: 5.0, 1: 0.067, 2: 0.0525, 3: 0.0514})) == 2
    assert summary.select_first(pd.Series({"a": 0.02, "b": 0.009, "c": 0.001}), 0.01) == "b"
    assert summary.select_first(pd.Series({"a": 0.02}), 0.01) is None
    assert summary.select_start(pd.Series({0.0: 9.0, 1.0: 0.5, 2.0: 1.2, 3.0: 0.4, 4.0: 0.6})) == 3.0
    assert summary.select_longest(pd.Series({1.0: 0.0, 2.0: 0.005, 4.0: 0.02, 8.0: 0.001})) == 2.0
    assert summary.select_longest(pd.Series({1.0: 0.0, 2.0: math.nan, 4.0: 0.001})) == 1.0
    assert summary.select_longest(pd.Series({1.0: 0.5})) is None
    assert sources.membership_caption("train", ["a", "b"]) == "train membership · 2 cases"


def test_a_choice_that_flips_without_a_single_case_is_marked_as_sensitive() -> None:
    """One low case carries the median below the limit: the pick stands and names the other pick; equal cases leave no mark."""
    table = pd.DataFrame({"few": [0.002, 0.009, 0.02], "many": [0.001, 0.001, 0.001]}, index=_CASES)
    rule = (lambda median: summary.select_first(median, 0.01), "limit")
    sensitive = summary._choice("floors", table, rule, "few")
    assert sensitive.holds
    assert "rule gives few; sensitive: many without one of the cases" in sensitive.measured
    assert "sensitive" not in summary._choice("floors", table.assign(few=0.002), rule, "few").measured
    assert summary._choice("floors", table.iloc[[2]], rule, "few") == ("floors; rule gives many", "limit", False)


def test_an_infinite_share_is_no_candidate_and_without_a_finite_one_nothing_is_chosen() -> None:
    """Where no response is visible every share is infinite: the rows say that nothing can be chosen and are not confirmed, also with slip."""
    blind = _steady_table(shares=_on_grids(_steady_shares(0.005) * math.inf))
    rows = ["Derivative in the physics loss", "Interior crop of the physics loss"]
    assert (blind.loc[rows, "measured"].str.count("nothing can be chosen") == len(sources.TRAINING_GRIDS)).all()
    assert (blind.loc[rows, "status"] == summary.PROVISIONAL).all()
    crops = pd.DataFrame({0: math.inf, 1: [0.5, 0.6, math.inf], 2: 0.55}, index=_CASES)
    chosen = summary._choice("floors", crops, summary._CROP_RULE, 1)
    assert chosen.holds
    assert "rule gives 1; sensitive: 2 without" in chosen.measured
    # In a rule that looks at all later hours an infinite one still blocks the earlier ones.
    assert summary.select_start(pd.Series({0.0: 0.5, 1.0: math.inf, 2.0: 0.4})) == 2.0


def test_steady_decisions_confirm_fixed_values_only_with_slip_and_an_agreeing_rule() -> None:
    """With slip and a small floor the crop is confirmed; the former wall or another selected crop makes it provisional and visible."""
    agreeing = _steady_table()
    status, fixed = agreeing["status"], agreeing["kind"] == "fixed"
    # The padding is measured on the full grid alone.
    assert list(agreeing.index[fixed & (status != summary.CONFIRMED)]) == ["Domain padding"]
    assert status[~fixed].isin([summary.PART_1, summary.PART_2, summary.PILOT, summary.COMPARISON]).all()
    assert not agreeing["measured"].str.contains("differs").any()

    # The notebook's medians are NumPy numbers, whose comparisons are no Python booleans.
    walls = (None, *np.median(np.zeros((8, 2)), axis=0))
    differing = {"approximation": _approximation(0.02), "solver": _mirrored(*sources.TRAINING_GRIDS)}
    former = _steady_table(shares=_on_grids(_steady_shares(0.6)), walls=walls, **differing)
    changed = ["Wall in COMSOL", "Mirror left and right", "Interior crop of the physics loss", "Domain padding"]
    assert (former.loc[changed, "status"] == summary.PROVISIONAL).all()
    assert former.loc[changed, "measured"].str.endswith("differs from the plan").all()
    text = former["measured"].to_dict()
    assert text["Interior crop of the physics loss"].count("rule gives 1") == len(sources.TRAINING_GRIDS)
    assert former["value"].to_dict()["Interior crop of the physics loss"] == "0"
    assert former["reason"].str.contains("former no-slip wall").sum() == 4
    assert steady.wall_velocity_shares(np.array([[0.1, 1.0, 1.0, 0.1]]), np.array([[0.0, 1.0, 1.0, 0.0]])) == pytest.approx((0.0, 0.2))


def test_the_fourier_check_of_one_grid_confirms_no_padding_and_leaves_the_modes_to_training() -> None:
    """Both rows name the grid and the model step they rest on; another selected padding contradicts the plan, the modes are information alone."""
    for planned, padding, modes in ((0.006, "0.06", "40 x 64"), (0.05, "0.1", "none")):
        approximation = _approximation(planned)
        tables = (_steady_table(approximation=approximation), summary.transient_decisions(**_transient_tables(approximation=approximation)))
        for table, where in zip(tables, ("full grid", "full grid at 1 h steps"), strict=True):
            fixed, tested = (table.to_dict("index")[name] for name in ("Domain padding", "Fourier modes, along x across"))
            assert fixed["measured"].startswith(f"{where} alone: ")
            assert f"rule gives {padding}" in fixed["measured"]
            assert fixed["measured"].endswith("differs from the plan") == (padding != fixed["value"])
            assert tested["measured"].endswith(f"for information: {modes}")
            assert (fixed["status"], tested["status"]) == (summary.PROVISIONAL, summary.PART_1)


def test_a_rule_that_holds_on_some_grids_only_leaves_its_row_provisional_and_names_the_other_grid() -> None:
    """Whichever grid fails, a fixed value is not confirmed and not contradicted, and a setting recommends no change that one grid alone supports."""
    setting, supported = "Outlet in the physics loss", _steady_shares(0.005)
    for stride, failing in ((1, "full grid"), (10, "tenth grid")):
        table = _steady_table(shares=_on_grids(supported, {stride: _steady_shares(0.6)}), solver=_mirrored(stride))
        for found in (table.to_dict("index")[row] for row in ("Interior crop of the physics loss", "Mirror left and right")):
            assert found["measured"].endswith(f"\nplanned value not supported on the {failing}")
            assert [line.split(":")[0] for line in found["measured"].split("\n")[:4]] == list(sources.TRAINING_GRIDS.values())
            assert found["status"] == summary.PROVISIONAL
        outlet = _on_grids(_outlet_forms(0.5, 0.0), {stride: _outlet_forms(math.inf, 0.0)})
        changed = summary.steady_settings(outlet=outlet, fills=_fills()).to_dict("index")[setting]
        assert (changed["follows"], changed["status"]) == ("open", summary.PROVISIONAL)


def test_the_physics_loss_starts_per_model_step_at_the_latest_hour_of_the_grids() -> None:
    """
    Every step has its own planned hour, the latest grid counting; at 8 h the plan is that no hour holds.

    Another hour contradicts that step's plan, at 8 h any hour does, and a planned step without a visible hour on one grid leaves the row open.
    """

    def row(grid: int, **changes: tuple[float, float, float]) -> dict[Any, Any]:
        """Return the start row with one grid's hours of some steps, ``h<step>`` naming the step, changed."""
        visible = {float(name.removeprefix("h")): hours for name, hours in changes.items()}
        physics = _on_grids(_physics_steps(), {grid: _physics_steps(visible)})
        return summary.transient_decisions(**_transient_tables(physics=physics)).to_dict("index")["Start of the physics loss"]

    agreeing = row(2)
    assert agreeing["status"] == summary.CONFIRMED
    assert "step 4 h, planned 12: " in agreeing["measured"]
    assert "step 8 h, planned none: " in agreeing["measured"]
    late = row(10, h2=(5.0, 5.0, 5.0))["measured"]
    assert "latest hour 5, by the tenth grid" in late
    assert late.endswith("differs from the plan")
    never = row(2, h1=(math.inf, math.inf, math.inf))
    assert "none on the half grid" in never["measured"]
    assert (never["status"], "differs" in never["measured"]) == (summary.PROVISIONAL, False)
    every = {"physics": _on_grids(_physics_steps({8.0: (12.0, 12.0, 12.0)}))}
    shown = summary.transient_decisions(**_transient_tables(**every)).to_dict("index")["Start of the physics loss"]["measured"]
    assert shown.endswith("differs from the plan")


def test_a_thinned_case_holds_every_second_node_and_its_terms_are_those_of_the_loss_there() -> None:
    """Both end points stay, coordinates and drying fields included; the half-grid floor is the loss the domain gives for hand-thinned tensors."""
    reference = _reference(31, 41)
    reference = _with_outputs(reference, u=1e-3 * torch.sin(5.0 * reference.inputs[:, reference.input_fields.index("x")]))
    loss = domain.physics.brinkman.evaluate_steady_2d_brinkman(
        *(fields[..., ::2, ::2] for fields in reference.tensors(torch.float64)),
        input_fields=reference.input_fields,
        output_fields=reference.output_fields,
        derivatives=_FD.build(),
        boundary=domain.physics.contracts.PRESSURE_BOUNDARY_KIND,
        interior_crop=0,
    )
    options: dict[str, Any] = {"backends": (_FD,), "crops": (0,), "dtypes": (torch.float64,)}
    floors = sources.on_training_grids((reference,), lambda case: steady.summarize_reference_residuals(case, **options))
    means = floors["momentum"].groupby("stride").mean()
    assert list(means.index) == list(sources.TRAINING_GRIDS)
    assert means[2] == pytest.approx(loss.momentum_mse.item(), rel=1e-9)
    assert means[1] != pytest.approx(means[2], rel=1e-3)

    case = _drying_case("lentil")
    half = sources.at_stride(case, 2)
    for whole, thinned in ((case.states, half.states), (case.static, half.static)):
        assert all(np.array_equal(thinned[name], field[..., ::2, ::2]) for name, field in whole.items())
    assert (half.static["x"][-1, -1], half.static["y"][-1, -1]) == (0.6, 0.5)


@pytest.mark.parametrize(
    ("walls", "wall", "status"),
    [
        ((True, 0.3, 0.0), "slip wall by the recorded template", summary.CONFIRMED),
        ((False, 0.98, 0.0), "former no-slip wall by the recorded template", summary.PROVISIONAL),
        ((None, 0.98, 0.0), "slip wall by its velocities", summary.CONFIRMED),
        ((None, 0.3, 0.0), "unresolved wall by its velocities", summary.PROVISIONAL),
        ((None, 0.98, 0.01), "unresolved wall by its velocities", summary.PROVISIONAL),
    ],
)
def test_the_wall_is_the_recorded_one_and_unresolved_where_the_velocities_prove_nothing(walls: summary.Walls, wall: str, status: str) -> None:
    """The template decides against the velocities; slow air along a tight wall or a leak is no proof of the former no-slip wall."""
    table = _steady_table(walls=walls)
    assert table["measured"].to_dict()["Wall in COMSOL"].startswith(f"{wall};")
    assert table["status"].to_dict()["Wall in COMSOL"] == table["status"].to_dict()["Interior crop of the physics loss"] == status
    assert table["reason"].str.contains("former no-slip wall").any() == wall.startswith("former")


def test_the_recorded_wall_is_read_from_the_one_template_with_that_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Slip and no slip come from the model tree; another condition, an unknown digest or cases of several templates give None."""
    maintained = {}
    for condition in ("Slip", "NoSlip", "MovingWall"):
        path = tmp_path / f"{condition}.mph"
        with zipfile.ZipFile(path, "w") as archive:
            wall = f'<PhysicsFeature tag="wallbc1"><param param="BoundaryCondition" value="1|1,\'{condition}\'"/></PhysicsFeature>'
            archive.writestr("dmodel.xml", f'<model><PhysicsFeature tag="init1"/>{wall}</model>')
        maintained[condition] = SimpleNamespace(absolute_path=path, sha256=condition)
    monkeypatch.setattr(generation.cases.config, "discover_profile_template_identities", lambda: maintained)
    recorded = [("Slip", "Slip"), ("NoSlip",), ("MovingWall",), ("unknown",), ("Slip", "NoSlip")]
    assert [sources.recorded_slip(digests) for digests in recorded] == [True, False, None, None, None]


def _physics_steps(
    visible_from: dict[float, tuple[float, float, float]] | None = None, *, trapezoid_heat: dict[float, float] | None = None, total_water: float = 3.0
) -> pd.DataFrame:
    """
    Return floor shares of three cases at which every rule selects the planned drying values, for every model step and setting.

    The starts of a step before the hour of each case in ``visible_from`` are blind, by default those before the planned hour of the step (all
    where none is planned). ``trapezoid_heat`` holds the heat share of the planned time scheme at the steps where it is another one.
    """
    crops: dict[int, float] = dict(zip(steady.LOSS_CROPS, (100.0, 5.0, 1.0, 0.95, 0.93), strict=True))
    rows = []
    for step_h in drying.MODEL_STEPS_H:
        hours = (visible_from or {}).get(step_h, (drying.PHYSICS_START_H.get(step_h, math.inf),) * 3)
        heat = (trapezoid_heat or {}).get(step_h, 0.02)
        for case, first in zip(_CASES, hours, strict=True):
            for setting in drying.PHYSICS_SETTINGS:
                shares = {"heat": heat * crops[setting.crop], "vapour": 6.0 if setting.backend == "fc" else 3.0, "total_water": total_water}
                shares |= {"surface_water": 0.01, "internal_water": 0.01, "boundary": 0.01}
                if setting.time_scheme == "backward_euler":
                    shares |= {"heat": 0.01, "surface_water": 0.2}
                key = {"case": case, "step_h": step_h, "seed": 0, **setting._asdict()}
                rows += [{**key, "sample": "spread", "start_h": 3.0, "term": term, "share": share} for term, share in shares.items()]
            key = {"case": case, "step_h": step_h, "seed": 0, **drying.MAINTAINED._asdict(), "sample": "every", "term": "heat"}
            rows += [{**key, "start_h": float(hour), "share": 1.5 if hour < first else 0.1} for hour in range(14)]
    return pd.DataFrame(rows)


def _transient_tables(**changes: Any) -> dict[str, Any]:
    """Return drying evidence at which every rule agrees with the plan."""
    ratios = {"water per dry mass": 1.0, "distance to equilibrium": 0.75, "sorption rates": 1.1}
    variants = pd.DataFrame([{"variant": name, "state": "w_surf", "ratio": ratio} for name, ratio in ratios.items()])
    ranges = pd.DataFrame({"pressure_share": 0.016, "grain_water_min": 28.0, "grain_water_min_share": 0.23, "change_ratio_T": 1.9}, index=_CASES)
    ranges = ranges.assign(**{f"drying_time_loss_{step:g}h": 0.001 * step for step in drying.MODEL_STEPS_H})
    step = {"start_h": 0.0, "full_hour": True, "rebuilt": True, "loss": 1e-3}
    steps = [{"case": case, "step_h": step_h, **step} for case in _CASES for step_h in drying.MODEL_STEPS_H]
    stride = pd.DataFrame(itertools.product(_CASES, sources.TRAINING_GRIDS, (0.0, *drying.MODEL_STEPS_H)), columns=["case", "stride", "step_h"])
    evidence = {
        "physics": _on_grids(_physics_steps()),
        "approximation": _approximation(),
        "variants": variants,
        "ranges": ranges,
        "inlet": pd.DataFrame(steps),
        "stride": stride.assign(max_normalized_rmse=0.01 * stride["stride"] * (1.0 + stride["step_h"])),
    }
    return {**evidence, "solver": _mirrored(), "walls": (None, 0.98, 0.0), "time_step_h": 1.0, **changes}


def _by_option(name: str, **options: float) -> pd.DataFrame:
    """Return a table of three equal cases with one column per option."""
    return pd.DataFrame([list(options.values())] * 3, index=_CASES, columns=pd.Index([key.replace("_", " ") for key in options], name=name))


def _fills() -> dict[str, pd.DataFrame]:
    """Return errors of the padding fills at which their rule keeps the zeros."""
    fill = pd.concat({region: _by_option("fill", zeros=0.1, edge_value=0.1, mirror=0.1) for region in ("whole", "edge")}, axis=1, names=["region"])
    return {"inputs": fill, "outputs": fill}


def _outlet_forms(squared_mean: float, point_by_point: float) -> pd.DataFrame:
    """Return the outlet table of three cases with one share per form."""
    none = _by_option("form", squared_mean=0.0, point_by_point=0.0)
    shares = _by_option("form", squared_mean=squared_mean, point_by_point=point_by_point)
    return pd.concat({"floor": none, "response": none, "share": shares}, axis=1, names=["quantity"])


def test_steady_settings_recommend_a_change_only_where_a_measured_alternative_passes_the_rule() -> None:
    """Evidence of every grid confirms its row; a contradiction turns its own row alone, which stays open without an alternative that passes."""
    agreeing = {"outlet": _on_grids(_outlet_forms(0.5, 0.0)), "fills": _fills()}
    table = summary.steady_settings(**agreeing)
    # The fills are measured on the full grid alone.
    assert list(table["status"]) == [summary.CONFIRMED, summary.PROVISIONAL, summary.PROVISIONAL]
    assert list(table["follows"]) == ["stays", "open", "open"]

    contradictions = [
        ("Outlet in the physics loss", True, {"outlet": _on_grids(_outlet_forms(math.inf, 0.0))}),
        ("Outlet in the physics loss", False, {"outlet": _on_grids(_outlet_forms(math.inf, 2.0))}),
        ("Padding fill, inputs", True, {"fills": {**_fills(), "inputs": _fills()["inputs"] * np.array([1.0, 1.0, 0.5] * 2)}}),
    ]
    for name, alternative, change in contradictions:
        changed = summary.steady_settings(**{**agreeing, **change})["follows"]
        assert list(changed.index[changed != table["follows"]]) == [name]
        assert (changed.to_dict()[name] != "open") == alternative


def test_drying_settings_are_decided_at_every_model_step() -> None:
    """
    One failing step is not pooled away, and a form of the boundary term that is near the lowest at some steps only is no alternative.

    The boundary term is judged as a whole: blind edges alone decide nothing, and a blind term stays open although each of its edges passes. A
    planned step without a transition leaves its rows open.
    """
    steps = drying.MODEL_STEPS_H
    parts = itertools.product(_CASES, steps, drying.BOUNDARY_FORMS, [*drying.EDGE_TERMS, "all"])
    columns = ["case", "step_h", "form", "edge", "floor", "response", "share"]
    boundary = pd.DataFrame([(*key, 0.1, 0.5, 0.2) for key in parts], columns=columns)

    def settings(table: pd.DataFrame) -> pd.DataFrame:
        """Return the settings from a table that is the same on every grid."""
        return summary.transient_settings(boundary=_on_grids(table), fills={}, time_step_h=1.0)

    agreeing = settings(boundary)
    assert (agreeing["status"] == summary.CONFIRMED).all()
    assert agreeing["measured"].to_dict()["Time of the boundary term"].count("both ends") == len(sources.TRAINING_GRIDS) * len(steps)

    ended, whole, longest = boundary["form"] == "end of step", boundary["edge"] == "all", boundary["step_h"] == 4.0
    both = ~ended & whole

    def shares(table: pd.DataFrame, *changes: tuple[pd.Series, float]) -> pd.DataFrame:
        """Return the table with other shares where a condition holds."""
        for where, value in changes:
            table = table.assign(share=table["share"].mask(where, value))
        return table

    # The rows that a table turns, whether each of them names a change, and what a row says.
    edges, time = "Edges of the boundary term", "Time of the boundary term"
    contradictions = [
        ({}, shares(boundary, (~whole, math.inf)), "12% of the floor"),
        ({edges: False, time: True}, shares(boundary, (ended & whole & longest, math.inf)), "4: inf"),
        ({edges: False, time: False}, shares(boundary, (whole & longest, 2.0)), "nothing can be chosen"),
        ({time: True}, shares(boundary, (both & longest, 0.1)), "rule gives both ends"),
        ({time: False}, shares(boundary, (both & longest, 0.1), (both & (boundary["step_h"] == 1.0), 0.4)), "nothing can be chosen"),
        ({edges: False, time: False}, boundary[~longest], "4: not measured"),
    ]
    for turned, change, words in contradictions:
        changed = settings(change)
        provisional = changed[changed["status"] == summary.PROVISIONAL]
        assert (provisional["follows"] != "open").to_dict() == turned
        assert changed["measured"].str.contains(words, regex=False).any()


def test_a_setting_of_the_drying_loss_is_confirmed_only_where_every_model_step_supports_it_on_every_grid() -> None:
    """A time scheme that fails for 8 h steps on the tenth grid alone is not confirmed, and neither is one without a sample there."""
    failing, unmeasured = _physics_steps(trapezoid_heat={8.0: 0.5}), _physics_steps().query("step_h < 8 or sample == 'every'")
    for tenth, words in ((failing, "rule gives backward_euler"), (unmeasured, "not measured")):
        table = summary.transient_decisions(**_transient_tables(physics=_on_grids(_physics_steps(), {10: tenth})))
        found = table.to_dict("index")["Time scheme of the physics loss"]
        assert found["status"] == summary.PROVISIONAL
        assert words in found["measured"]
        assert found["measured"].endswith("\nplanned value not supported on the tenth grid at 8 h steps")


def test_transient_decisions_follow_every_rule_and_name_each_disagreement() -> None:
    """Agreeing evidence confirms every fixed value it can decide; each contradicting table turns exactly its own row."""
    agreeing = summary.transient_decisions(**_transient_tables())
    # These two rest on one grid and model step alone.
    unconfirmed = agreeing.index[(agreeing["kind"] == "fixed") & (agreeing["status"] != summary.CONFIRMED)]
    assert list(unconfirmed) == ["Grain water", "Domain padding"]
    steps = {"Network output": summary.PART_2, "Shares of the training grids": summary.PART_1, "Training length": summary.PILOT}
    steps |= {"Parts the ablation removes": summary.COMPARISON}
    assert {name: agreeing["status"].to_dict()[name] for name in steps} == steps
    assert not agreeing["measured"].str.contains("differs|sensitive").any()

    plain = _transient_tables()
    contradictions = {
        "Start of the physics loss": {"physics": _on_grids(_physics_steps({1.0: (4.0, 4.0, 3.0)}))},
        "Time scheme of the physics loss": {"physics": _on_grids(_physics_steps(trapezoid_heat=dict.fromkeys(drying.MODEL_STEPS_H, 0.5)))},
        "Terms of the physics loss": {"physics": _on_grids(_physics_steps(total_water=0.8))},
        "Grain water": {"variants": plain["variants"].assign(ratio=[0.5, 0.75, 1.1])},
        "Lower limit of the grain water": {"ranges": plain["ranges"].assign(grain_water_min_share=0.05)},
    }
    for name, change in contradictions.items():
        table = summary.transient_decisions(**_transient_tables(**change))
        assert list(table.index[table["measured"].str.endswith("differs from the plan")]) == [name]
        assert table["status"].to_dict()[name] == summary.PROVISIONAL
    start = summary.transient_decisions(**_transient_tables(**contradictions["Start of the physics loss"]))["measured"].to_dict()
    assert "full grid; rule gives 4; sensitive: 3 without one of the cases" in start["Start of the physics loss"]
    # The interpolation error of each grid stands beside its model step.
    grids = summary.transient_decisions(**_transient_tables(stride=plain["stride"].query("step_h < 8")))["measured"].to_dict()
    assert re.findall(r"4: ([\d.]+) \(.*\), 8: not measured", grids["Shares of the training grids"]) == ["0.05", "0.1", "0.25", "0.5"]

    # Without a sample of a planned model step the row says so and leaves the step to the search, whatever the shorter ones lose.
    inlet, ranges = plain["inlet"].query("step_h < 4.0"), plain["ranges"].assign(drying_time_loss_4h=math.nan, drying_time_loss_8h=math.nan)
    for change in ({"inlet": inlet, "ranges": ranges}, {"inlet": inlet}, {"ranges": ranges}):
        row = summary.transient_decisions(**_transient_tables(**change)).to_dict("index")["Shares of the model steps"]
        assert "4: not measured" in row["measured"]
        assert row["status"] == summary.PART_1

    # The step stays provisional either way, so its measurement has to say that it no longer supports the plan; a switch whose two values
    # training compares gets the choice of its rule as information.
    beyond = plain["ranges"].assign(pressure_share=0.03, drying_time_loss_2h=0.02)
    ratios = plain["variants"].assign(ratio=[1.0, 0.95, 0.5])
    table = summary.transient_decisions(**_transient_tables(ranges=beyond, variants=ratios))
    assert list(table.index[table["measured"].str.endswith("differs from the plan")]) == ["Shares of the model steps"]
    assert table["status"].to_dict()["Shares of the model steps"] == summary.PROVISIONAL
    switches = ["Pressure field as input", "Distance to equilibrium", "Kinetics"]
    for shown, picks in ((agreeing, ["leave out", "adopt", "leave out"]), (table, ["give", "leave out", "adopt"])):
        assert [text.rsplit("rule: ", 1)[1] for text in shown.loc[switches, "measured"]] == picks
        assert (shown.loc[switches, "status"] == summary.PART_2).all()
