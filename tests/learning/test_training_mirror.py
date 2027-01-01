"""Protect the left-right reflection of training units.

Responsibilities:
  - Check that the steady and the drying residuals of a reflected field are the reflected residuals of the field
  - Check that a marked unit reaches the loss reflected as a whole, inputs and targets alike, and an unmarked one unchanged

Design principles:
  - Fields without any left-right symmetry, in float64, so a wrong sign or a kept flip shows far above rounding

This module does NOT:
  - Test which units are drawn; the unit sampler tests own it
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from src import datasets, domain
from src.datasets.runtime.dataset_runtime_units import UnitGroup
from src.domain.physics import domain_physics_transient_drying as drying
from src.learning.training import learning_training_loop as loop
from src.learning.training import learning_training_mirror as mirroring
from src.learning.transient import learning_transient_adapter as adapter_module

_STEADY = domain.tasks.registry.get_task("steady_flow")
_CONTRACT = datasets.contracts.transient.TRANSIENT_STEP_CONTRACT
_STATE = tuple(field.name for field in _CONTRACT.dynamic_state)
_STATIC = tuple(field.name for field in _CONTRACT.static_spatial_conditioning)
_SHAPE = (12, 14)
_SPACING = (0.01, 0.02)
_FIXED = {
    "cp_w": 4180.0,
    "h_fg": 2418200.0,
    "D_v_air": 2.811e-05,
    "M_v": 0.01801528,
    "U_wall": 3.69,
    "p_ref": 101325.0,
    "phi_clip_min": 1e-06,
    "phi_clip_max": 0.999,
    "T_kin_ref": 308.15,
}
_CASE_CONSTANTS = {
    "r_surf_0": 1e-4,
    "r_int_surf": 0.2,
    "f_surf": 0.3,
    "E_a": 25000.0,
    "A_osw": 10.0,
    "B_osw": -0.05,
    "C_osw": 0.4,
    "k_gr": 0.15,
    "cp_gr_dry": 1500.0,
    "T_amb": 295.0,
}


def _grid() -> tuple[torch.Tensor, torch.Tensor]:
    """Return the float64 coordinate fields ``(x, y)``."""
    axes = (torch.arange(points, dtype=torch.float64) * step for points, step in zip(_SHAPE, _SPACING, strict=True))
    y, x = torch.meshgrid(*axes, indexing="ij")
    return x, y


def _field(index: int) -> torch.Tensor:
    """Return one smooth field in [-1, 1] without left-right symmetry, different for every index."""
    x, y = _grid()
    return torch.sin((4.0 + index) * x + 0.3 * index + (3.0 + 0.5 * index) * y)


def _mirrored(values: torch.Tensor, fields: tuple[str, ...]) -> torch.Tensor:
    """Return every row of ``values`` reflected."""
    return mirroring.mirror_rows(values, list(range(values.shape[0])), fields=fields)


def _assert_close(value: torch.Tensor, expected: torch.Tensor, *, tolerance: float = 1.0e-9) -> None:
    """Require agreement relative to the largest expected magnitude, which must not vanish."""
    scale = float(expected.abs().max())
    assert scale > 0.0
    assert float((value - expected).abs().max()) <= tolerance * scale


@pytest.mark.parametrize(("derivative", "tolerance"), [("physical", 1.0e-9), ("spectral", 1.0e-5)])
def test_the_steady_residuals_of_a_mirrored_field_are_the_mirrored_residuals(derivative: str, tolerance: float) -> None:
    """
    The x momentum residual flips its sign with x; the y momentum residual, flux balance and boundary terms do not.

    The library builds the spectral wavenumbers in float32, which bounds that backend's agreement.
    """
    x, y = _grid()
    fields = {
        "x": x,
        "y": y,
        "Kxx": -8.0 + 0.1 * _field(1),
        "Kxy": 0.3 * _field(2),
        "Kyy": -8.2 + 0.1 * _field(3),
        "eps_bed": 0.4 + 0.05 * _field(4),
        "p_in_bc": 100.0 + 10.0 * _field(5),
        "p": 50.0 + 20.0 * _field(6),
        "u": 0.01 * _field(7),
        "v": 0.02 + 0.01 * _field(8),
    }
    inputs, outputs = (torch.stack([fields[name] for name in names]).unsqueeze(0) for names in (_STEADY.input_names, _STEADY.output_names))

    def evaluate(x_values: torch.Tensor, y_values: torch.Tensor) -> domain.physics.brinkman.BrinkmanDiagnostics:
        return domain.physics.brinkman.evaluate_steady_2d_brinkman(
            x_values,
            y_values,
            input_fields=_STEADY.input_names,
            output_fields=_STEADY.output_names,
            derivatives=domain.physics.derivatives.build_derivative_operator(derivative),
            boundary=domain.physics.contracts.PRESSURE_BOUNDARY_KIND,
            interior_crop=2,
        )

    original = evaluate(inputs, outputs)
    mirrored = evaluate(_mirrored(inputs, _STEADY.input_names), _mirrored(outputs, _STEADY.output_names))

    _assert_close(mirrored.momentum.x, -original.momentum.x.flip(-1), tolerance=tolerance)
    _assert_close(mirrored.momentum.y, original.momentum.y.flip(-1), tolerance=tolerance)
    _assert_close(mirrored.flux_balance, original.flux_balance)
    _assert_close(mirrored.boundary_mse, original.boundary_mse)


def _drying_residuals(start: torch.Tensor, end: torch.Tensor, static: torch.Tensor) -> tuple[drying.DryingTerms, drying.DryingBoundaryResiduals]:
    """Return the interior and edge residuals of one 1 h transition ``[4, Y, X]`` under static fields ``[7, Y, X]``."""
    fixed = drying.drying_fixed_values(_FIXED)
    operator = domain.physics.derivatives.build_derivative_operator("physical")
    first, state = (drying.DryingState(**{name: value[None, index] for index, name in enumerate(_STATE)}) for value in (start, end))
    case = drying.DryingCase(
        **{name: static[None, _STATIC.index(name)] for name in ("eps_bed", "rho_bu_dry", "u", "v", "p")},
        **{name: torch.full((1, 1, 1), value, dtype=torch.float64) for name, value in _CASE_CONSTANTS.items()},
    )
    rates = drying.DryingState(**{name: (getattr(state, name) - getattr(first, name)) / 3600.0 for name in _STATE})
    spacing = _SPACING[::-1]
    interior = drying.interior_storage(state, rates, case, fixed, chi=1) + drying.interior_operator(state, case, fixed, operator, *spacing)
    temperature, omega = (torch.full((1, 1, 1), value, dtype=torch.float64) for value in (306.0, 0.009))
    return interior, drying.boundary_residuals(state, case, fixed, operator, *spacing, T_in=temperature, omega_in=omega)


def test_the_drying_residuals_of_a_mirrored_transition_are_the_mirrored_residuals() -> None:
    """Every interior equation flips, and the two side walls, whose conditions are the same, exchange their residuals."""
    x, y = _grid()
    levels = ((300.0, 1.0), (0.5, 0.1), (100.0, 5.0), (110.0, 5.0))
    start, end = (torch.stack([level + size * _field(first + index) for index, (level, size) in enumerate(levels)]) for first in (1, 5))
    fields = {
        "x": x,
        "y": y,
        "u": 0.02 * _field(9),
        "v": 0.1 + 0.02 * _field(10),
        "p": 20.0 * _field(11),
        "eps_bed": 0.4 + 0.05 * _field(12),
        "rho_bu_dry": 600.0 + 20.0 * _field(13),
    }
    static = torch.stack([fields[name] for name in _STATIC])

    interior, edges = _drying_residuals(start, end, static)
    flipped = (_mirrored(start[None], _STATE)[0], _mirrored(end[None], _STATE)[0], _mirrored(static[None], _STATIC)[0])
    mirrored_interior, mirrored_edges = _drying_residuals(*flipped)

    for item in dataclasses.fields(interior):
        _assert_close(getattr(mirrored_interior, item.name), getattr(interior, item.name).flip(-1))
    for name in ("wall_heat", "wall_vapour"):
        # A wall's flux residual points along x, so the exchanged residual also changes its sign.
        _assert_close(getattr(mirrored_edges, f"left_{name}"), -getattr(edges, f"right_{name}"))
        _assert_close(getattr(mirrored_edges, f"right_{name}"), -getattr(edges, f"left_{name}"))
    for item in dataclasses.fields(edges):
        if "wall" not in item.name:
            _assert_close(getattr(mirrored_edges, item.name), getattr(edges, item.name).flip(-1))


class _Recorder(torch.nn.Module):
    """Record what a loss receives and return one zero loss per unit."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[dict[str, Any]] = []

    def unit_components(self, prediction: torch.Tensor, **evidence: Any) -> dict[str, torch.Tensor]:
        """Keep the evidence of one microbatch."""
        self.seen.append(evidence)
        return {"total": prediction.new_zeros(prediction.shape[0])}


def _group(mirrored: tuple[bool, ...], *, key: tuple[float, int] | None = None) -> UnitGroup:
    """Return one group of units with the given mirror decisions."""
    positions = tuple(range(len(mirrored)))
    return UnitGroup(
        items=positions,
        keys=(key,) * len(positions),
        lengths=(1 if key is None else key[1],) * len(positions),
        size=len(positions),
        weights=(1.0,) * len(positions),
        cases=positions,
        microbatches=(positions,),
        mirrored=mirrored,
    )


def test_a_marked_steady_case_reaches_the_loss_mirrored_and_an_unmarked_one_unchanged() -> None:
    """The decision follows the group position, so a one-case microbatch mirrors exactly its own case."""
    generator = torch.Generator().manual_seed(4)
    x, y = (torch.randn(2, len(names), *_SHAPE, generator=generator) for names in (_STEADY.input_names, _STEADY.output_names))
    loss = _Recorder()
    task = loop._SteadyUnits(None, torch.device("cpu"))
    task.begin_group(_group((False, True)), self_fed=False)
    for position in (0, 1):
        batch = {"x": x[position : position + 1], "y": y[position : position + 1]}
        list(task.unit_losses(torch.nn.Identity(), batch, loss, positions=(position,)))

    unchanged, reflected = loss.seen
    assert torch.equal(unchanged["x"], x[:1])
    assert torch.equal(unchanged["y"], y[:1])
    signs = {"x": None, "y": None, "Kxy": -1.0, "u": -1.0}
    for values, original, names in ((reflected["x"], x, _STEADY.input_names), (reflected["y"], y, _STEADY.output_names)):
        for channel, name in enumerate(names):
            sign = signs.get(name, 1.0)
            expected = original[1, channel] if sign is None else sign * original[1, channel].flip(-1)
            assert torch.equal(values[0, channel], expected), name


def test_a_marked_trajectory_is_mirrored_over_all_its_steps_and_its_airflow() -> None:
    """State, every next state and the static fields flip together; boundary and scalar evidence without an x profile stays."""
    generator = torch.Generator().manual_seed(5)
    shapes = {"state": (2, 4, 3, 5), "next_state": (2, 6, 4, 3, 5), "static": (2, 7, 3, 5), "boundary": (2, 6, 7), "scalars": (2, 9)}
    raw = {key: torch.randn(shape, generator=generator) for key, shape in shapes.items()}
    seen: list[dict[str, torch.Tensor]] = []

    def tensorize(batch: dict[str, torch.Tensor]) -> None:
        seen.append(batch)
        message = "the physical batch is all this test reads"
        raise RuntimeError(message)

    adapter: Any = object.__new__(adapter_module.TransientTrainingAdapter)
    adapter.start_noise = adapter.memory_window_h = None
    adapter.tensorizer = SimpleNamespace(scaling=SimpleNamespace(device=torch.device("cpu")), tensorize=tensorize)
    adapter.begin_group(_group((False, True), key=(1.0, 6)), self_fed=False)
    with pytest.raises(RuntimeError, match="all this test reads"):
        next(adapter.unit_losses(torch.nn.Identity(), raw, _Recorder(), positions=(0, 1)))

    (batch,) = seen
    assert all(torch.equal(batch[key][0], raw[key][0]) for key in raw)
    assert torch.equal(batch["state"][1], raw["state"][1].flip(-1))
    assert torch.equal(batch["next_state"][1], raw["next_state"][1].flip(-1))
    assert torch.equal(batch["static"][1], _mirrored(raw["static"][1:], _STATIC)[0])
    airflow = _STATIC.index("u")
    assert torch.equal(batch["static"][1, airflow], -raw["static"][1, airflow].flip(-1))
    assert all(torch.equal(batch[key], raw[key]) for key in ("boundary", "scalars"))
