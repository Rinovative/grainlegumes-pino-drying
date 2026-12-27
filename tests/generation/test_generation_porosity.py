"""Fixed Kozeny-Carman coupling and bounded packing-scatter invariants.

Responsibilities:
  - Check invalid support rejection and bounded packing-scatter quantiles

Design principles:
  - One uniform draw preserves mirrored truncated-scatter coupling

This module does NOT:
  - Fit packing distributions or solve permeability fields
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from src.generation.contracts import generation_contracts_porosity as porosity


def test_empty_or_invalid_supports_fail_closed() -> None:
    """Reject empty ID intersections, an OOD interval on the wrong physical side, and one that maps outside the global guards."""
    coefficient = porosity.derive_reference_coefficient(1.0e-8, 0.42)

    def permeability(epsilon: float) -> float:
        return coefficient * porosity.kozeny_carman_response(epsilon)

    def resolve(eps_bed_ref: float, natural: tuple[float, float], **tails: Any) -> None:
        porosity.resolve_porosity_coupling(
            material_family="synthetic",
            material_kappa_nominal=permeability(eps_bed_ref),
            eps_bed_ref=eps_bed_ref,
            authored_permeability_support={"lower": permeability(natural[0]), "upper": permeability(natural[1])},
            packing_porosity_mean_support={"lower": 0.35, "upper": 0.45},
            eps_min_global=0.2,
            eps_max_global=0.8,
            **tails,
        )

    with pytest.raises(ValueError, match="empty KC-compatible intersection"):
        resolve(0.52, (0.50, 0.55))
    for (lower, upper), message in (
        ((0.36, 0.38), "not below natural support"),
        ((0.10, 0.15), "lower permeability OOD interval .* outside global guards .* natural porosity support"),
    ):
        with pytest.raises(ValueError, match=message):
            resolve(0.42, (0.40, 0.46), authored_kappa_ood=[{"lower": permeability(lower), "upper": permeability(upper)}])


def test_truncated_scatter_uses_one_uniform_draw_and_mirrored_quantiles() -> None:
    """Protect open truncation, symmetry, and the one uniform draw of the seed's own stream."""
    draw = porosity.truncated_standard_normal_quantile(random.Random(17).random())  # noqa: S311 - reproduces the scientific stream
    assert porosity.draw_truncated_standard_normal(17) == draw

    for unit_coordinate in (0.01, 0.25, 0.5):
        left = porosity.truncated_standard_normal_quantile(unit_coordinate)
        right = porosity.truncated_standard_normal_quantile(1.0 - unit_coordinate)
        assert porosity.PACKING_SCATTER_TRUNCATION_LOWER < left <= right < porosity.PACKING_SCATTER_TRUNCATION_UPPER
        assert left + right == pytest.approx(0.0, abs=2.0e-14)
