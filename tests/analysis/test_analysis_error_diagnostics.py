"""Protect fixed physical-state error scales and selected map semantics.

Responsibilities:
  - Check train-bound fixed scales, normalized error maps, and unavailable invalid diagnostics

Design principles:
  - Physical-state scales retain field and fitted-scaler provenance

This module does NOT:
  - Fit normalizers or select training objectives
"""

import numpy as np
import pytest
from support.transient_evaluation import scaling_state

from src.analysis.presentation import analysis_error_diagnostics as diagnostics


def _steady_scale(
    scale: float = 2.0, dataset: str = "train-dataset", fit_split: str = "train", sha256: str = "a" * 64
) -> diagnostics.ReferenceScale | str:
    """Return the pressure scale read from a steady provenance with the given saved normalizer."""
    provenance = {
        "normalizer": {
            "output_scales": {"p": scale},
            "fit_split": fit_split,
            "normalization": "case_equal_train_channel_scaling",
            "sha256": sha256,
        },
        "dataset": {"name": dataset},
    }
    return diagnostics.steady_reference_scale(provenance, field="p", unit="Pa")


def _normalized(
    reference: list[float],
    prediction: list[float],
    scale: diagnostics.ReferenceScale | str,
    *,
    field: str = "p",
    support: list[bool] | None = None,
) -> diagnostics.SelectedErrorMap:
    """Return the normalized absolute error map of a one-row field in Pa."""
    return diagnostics.selected_error_map(
        np.array([reference]),
        np.array([prediction]),
        mode=diagnostics.NORMALIZED_ABSOLUTE_ERROR,
        field=field,
        physical_unit="Pa",
        scale=scale,
        support=None if support is None else np.array([support]),
    )


def test_a_normalized_error_divides_by_the_train_scale_whatever_the_reference_and_leaves_unsupported_cells_nan() -> None:
    """One train-only scale yields the same dimensionless error at shifted references; a cell outside the support is never zero."""
    scale = _steady_scale()
    for reference, prediction in (([10.0, 20.0], [11.0, 22.0]), ([110.0, 120.0], [111.0, 122.0])):
        values = _normalized(reference, prediction, scale).map_values
        assert values is not None
        np.testing.assert_allclose(values, [[0.5, 1.0]])
    supported = _normalized([1.0, 1.0, 1.0], [2.0, 99.0, 3.0], scale, support=[True, False, True]).map_values
    assert supported is not None
    np.testing.assert_allclose(supported, [[0.5, np.nan, 1.0]], equal_nan=True)


def test_the_absolute_and_the_relative_mode_keep_their_meanings() -> None:
    """MAE is |error|; the relative map is |error| over the reference RMS in percent, and unavailable below the field's floor."""
    reference = np.array([[3.0, 4.0]])
    prediction = np.array([[4.0, 2.0]])
    mae = diagnostics.selected_error_map(reference, prediction, mode="MAE", field="p", physical_unit="Pa")
    relative = diagnostics.selected_error_map(reference, prediction, mode="Relative [%]", field="p", physical_unit="Pa", reference_floor=1.0)
    assert mae.map_values is not None
    assert relative.map_values is not None
    np.testing.assert_array_equal(mae.map_values, [[1.0, 2.0]])
    np.testing.assert_allclose(relative.map_values, np.array([[1.0, 2.0]]) / np.sqrt(12.5) * 100.0, rtol=1e-10)

    below = diagnostics.selected_error_map(0.1 * reference, prediction, mode="Relative [%]", field="p", physical_unit="Pa", reference_floor=1.0)
    assert below.map_values is None
    assert "floor" in str(below.reason)


@pytest.mark.parametrize("other", [{"dataset": "other"}, {"sha256": "b" * 64}], ids=["other train dataset", "other fitted scaler"])
def test_scales_of_another_training_dataset_or_fitted_scaler_cannot_be_compared(other: dict[str, str]) -> None:
    """The training dataset and the saved scaler identity take part in the comparison, also at an equal numeric scale."""
    first, second = _steady_scale(), _steady_scale(**other)  # type: ignore[arg-type]
    assert isinstance(first, diagnostics.ReferenceScale)
    assert isinstance(second, diagnostics.ReferenceScale)
    with pytest.raises(ValueError, match="incompatible"):
        diagnostics.require_common_reference_scale((first, second))


def test_an_invalid_scale_or_a_nonfinite_prediction_leaves_the_map_unavailable() -> None:
    """No map without a positive scale fitted on Train and of the same field, nor of a non-finite prediction."""
    scale = _steady_scale()
    assert isinstance(_steady_scale(fit_split="test"), str)
    missing = _normalized([1.0], [2.0], _steady_scale(scale=0.0))
    assert missing.map_values is None
    assert missing.reason is not None
    invalid = _normalized([1.0], [np.nan], scale)
    assert invalid.map_values is None
    assert "Non-finite" in str(invalid.reason)
    mismatched = _normalized([1.0], [2.0], scale, field="u")
    assert mismatched.map_values is None
    assert "different physical field" in str(mismatched.reason)


def test_transient_scale_reads_the_saved_group_scale_with_identity_checks() -> None:
    """State fields and w_gr use their group's saved Train scale; derived fields and foreign identities stay unavailable."""
    state = scaling_state(membership_digest="b" * 64)
    temperature = diagnostics.transient_reference_scale(state, field="T", unit="K", dataset_identity="b" * 64)
    assert isinstance(temperature, diagnostics.ReferenceScale)
    np.testing.assert_allclose(temperature.value, 2.0)
    grain = diagnostics.transient_reference_scale(state, field="w_gr", unit="1", dataset_identity="b" * 64)
    assert isinstance(grain, diagnostics.ReferenceScale)
    assert grain.source == "saved_run_normalizer.groups.grain_moisture"
    contradicted = diagnostics.transient_reference_scale(state, field="T", unit="K", dataset_identity="b" * 64, expected_scaler_identity="c" * 64)
    assert isinstance(contradicted, str)
    assert "contradicts" in contradicted
    foreign = diagnostics.transient_reference_scale(state, field="T", unit="K", dataset_identity="c" * 64)
    assert isinstance(foreign, str)
    assert "membership" in foreign
    derived = diagnostics.transient_reference_scale(state, field="X_db", unit="1", dataset_identity="b" * 64)
    assert isinstance(derived, str)
    assert "derived" in derived
