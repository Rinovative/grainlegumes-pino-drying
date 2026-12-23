"""Time to target from a fake-COMSOL Source through the Dataset completion record into Evaluation and the field tests.

Responsibilities:
  - Check that the completion record's time to target is the interpolated first crossing of the stored series
  - Check that Evaluation admits that record and scores a prediction on the same times with the same rule
  - Check that the field-test reader builds the same completion of the same Source as the Dataset
  - Check that a case becoming wet again after its first crossing is reached there, while a right-censored record that
    ends at or below the limit is refused
  - Check that admission refuses a final wet fraction that contradicts the last sample of the stored series
  - Check that a published stop is the stored axis end, not COMSOL's slightly earlier t_final, so a crossing at the last
    stored time gives a zero stop offset that the completion record admits
  - Check that the Source interpreter admits each completion record it builds, so a Source whose final wet fraction
    contradicts its stored series fails with its case named

Design principles:
  - The fake solver's short rollout stores 0, 1 and 2 h and an exact stop at 2.5 h with f_wet_dm 1, 0.08, 0.08 and
    0.04, so the limit 0.05 is crossed at 2.375 h, 0.125 h before the stop; the hand-built record repeats that case

This module does NOT:
  - Run licensed COMSOL, train models, or test the crossing rule's branches (the time-axis tests own them)
"""

from __future__ import annotations

import json
import re
import shutil
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import h5py
import numpy as np
import pytest

from src import domain, generation
from src.analysis import field_tests
from src.analysis.evaluation import evaluation_prediction_validity as validity_contract
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.datasets.contracts import dataset_contracts_transient as transient_contract
from src.datasets.packages import dataset_packages_generated_batch as generated_batch
from src.datasets.packages import dataset_packages_trajectory as trajectory

if TYPE_CHECKING:
    from pathlib import Path

_CONTEXT_FIELDS = ("final_bulk_moisture_wb", "target_moisture_wb")


def test_completion_record_and_prediction_share_the_interpolated_first_crossing(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reference is the crossing at 2.375 h, the stop stays 2.5 h, and a prediction of the same series scores the same time."""
    admitted = generation.publication.catalog.resolve_raw_case_reference(
        "transient_drying", transient_package["source_selectors"][0], storage_root=transient_package["root"]
    )
    canonical = generated_batch.interpret_admitted_transient_source_case(admitted, task=domain.tasks.registry.get_task("transient_drying"))
    completion = canonical["completion"]
    series = completion["wet_fraction_series"]
    np.testing.assert_array_equal(series["time_hours"], [0.0, 1.0, 2.0, 2.5])
    assert (completion["target_reached"], completion["right_censored"], completion["physical_duration_hours"]) == (True, False, 2.5)
    assert completion["time_to_target_hours"] == pytest.approx(2.375, rel=0.0, abs=1e-12)
    assert completion["stop_offset_hours"] == pytest.approx(0.125, rel=0.0, abs=1e-12)

    reference = {name: value for name, value in completion.items() if name not in _CONTEXT_FIELDS}
    limit = completion["target_wet_fraction_limit"]
    admitted_reference = rollout._admit_canonical_target_completion(reference, expected_limit=limit)  # pyright: ignore[reportPrivateUsage]
    assert admitted_reference.time_to_target_hours == completion["time_to_target_hours"]
    with pytest.raises(ValueError, match="disagree"):
        rollout._admit_canonical_target_completion(  # pyright: ignore[reportPrivateUsage]
            {**reference, "time_to_target_hours": 2.5, "stop_offset_hours": 0.0}, expected_limit=limit
        )

    # A prediction whose wet fraction equals the stored series on the same times reaches the target at the same time.
    monkeypatch.setattr(rollout, "wet_fraction_series", lambda *_args, **_kwargs: np.asarray(series["f_wet_dm"], dtype=np.float64))
    predicted = rollout.predicted_target_evidence(
        np.zeros((series["time_hours"].size, 4, 1, 1)),
        series["time_hours"],
        static=np.zeros(1),
        scalars=np.zeros(7),
        target_wet_basis=completion["target_moisture_wb"],
        target_fraction_limit=limit,
        prediction_status=validity_contract.VALID,
    )
    assert (predicted["predicted_reached"], predicted["predicted_time_to_target"]) == (True, completion["time_to_target_hours"])


def test_the_field_test_reader_builds_the_dataset_completion_of_the_same_source(transient_package: dict[str, Any]) -> None:
    """Both build the record with one builder on the stored hours and the exact stop, so time to target and stop agree."""
    admitted = generation.publication.catalog.resolve_raw_case_reference(
        "transient_drying", transient_package["source_selectors"][0], storage_root=transient_package["root"]
    )
    canonical = generated_batch.interpret_admitted_transient_source_case(admitted, task=domain.tasks.registry.get_task("transient_drying"))
    completion = canonical["completion"]

    measured = field_tests.endpoints.read_case_fields(admitted.hdf5_path).completion

    assert measured is not None
    assert (measured.time_to_target, measured.final_time, measured.fraction_limit) == (
        completion["time_to_target_hours"],
        completion["physical_duration_hours"],
        completion["target_wet_fraction_limit"],
    )


def test_a_case_wet_again_after_its_first_crossing_is_reached_there_and_a_censored_record_must_end_above_the_limit() -> None:
    """f_wet_dm 0.08, 0.04, 0.08 at 0, 1, 2 h crosses 0.05 at 0.75 h; the final 0.08 is a recorded value, not the status."""
    rewetted = transient_contract.build_completion_record(
        np.asarray([0.0, 1.0, 2.0]), None, np.asarray([0.08, 0.04, 0.08]), limit=0.05, physical_duration_hours=2.0, final_wet_fraction=0.08
    )
    admitted = transient_contract.admit_completion_record(rewetted)
    assert (admitted.target_reached, admitted.right_censored, admitted.final_wet_fraction) == (True, False, 0.08)
    assert admitted.time_to_target_hours == pytest.approx(0.75, rel=0.0, abs=1e-12)
    # The series stays above 0.05 to its last sample, so the case is censored, while its final wet fraction, equal to that
    # sample within the Final-Status tolerance, lies at the limit: a censored record ending there is refused.
    with pytest.raises(ValueError, match="right-censored completion record must end above"):
        transient_contract.build_completion_record(
            np.asarray([0.0, 1.0, 2.0]),
            None,
            np.asarray([0.08, 0.06, 0.05 + 5.0e-10]),
            limit=0.05,
            physical_duration_hours=2.0,
            final_wet_fraction=0.05,
        )


def test_admission_refuses_a_final_wet_fraction_that_contradicts_the_last_stored_sample() -> None:
    """The final status and the series are separate COMSOL exports, equal within Generation's 1e-6 relative tolerance."""
    record = {
        "physical_duration_hours": 2.5,
        "time_to_target_hours": 2.375,
        "target_reached": True,
        "right_censored": False,
        "stop_offset_hours": 0.125,
        "wet_fraction_series": {"time_hours": np.asarray([0.0, 1.0, 2.0, 2.5]), "f_wet_dm": np.asarray([1.0, 0.08, 0.08, 0.04])},
        "final_wet_fraction": 0.04,
        "target_wet_fraction_limit": 0.05,
        "physical_duration_availability": "available",
        "target_wet_fraction_limit_availability": "available",
    }
    for final in (0.04, 0.04 * (1.0 + 5.0e-7)):
        rollout._admit_canonical_target_completion({**record, "final_wet_fraction": final}, expected_limit=0.05)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match="last sample"):
        rollout._admit_canonical_target_completion({**record, "final_wet_fraction": 0.01}, expected_limit=0.05)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("exact_stop", [None, 1.5], ids=["at_a_regular_stop_tick", "at_an_exact_stop"])
def test_a_final_status_time_before_the_stored_end_publishes_the_stored_end_and_a_zero_stop_offset(exact_stop: float | None, tmp_path: Path) -> None:
    """
    COMSOL's t_final half a time tolerance before the last stored time, which publication admits, never becomes the stop.

    The series reaches the limit 0.05 exactly at its last stored time, so its first crossing is that time: the status
    publishes that time as t_stop_exact, which the completion record admits with a stop offset of exactly zero, while
    COMSOL's t_final would give a negative offset that the record refuses. The field-test reader of the case.h5, which
    keeps COMSOL's t_final, takes the same stored end as its duration.
    """
    storage, profiles = generation.publication.storage, generation.contracts.profiles
    contract = {"start": 0.0, "stop": 4.0, "interval": 1.0, "regular_times": [0.0, 1.0, 2.0, 3.0, 4.0]}
    config = cast("Any", SimpleNamespace(scientific_values={"time": contract, "scientific_fixed_values": {"f_wet_dm_max": 0.05}}))
    regular = np.asarray([0.0, 1.0, 2.0] if exact_stop is None else [0.0, 1.0])
    end = float(regular[-1]) if exact_stop is None else exact_stop
    t_final = end - 0.5 * storage.time_classification_tolerance(contract)
    series = np.asarray([1.0, 0.08, 0.05])
    global_values = np.zeros((3, len(profiles.GLOBAL_FIELD_NAMES)))
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("t")] = [0.0, 1.0, end]
    global_values[:, profiles.GLOBAL_FIELD_NAMES.index("f_wet_dm")] = series
    final_status = np.zeros((1, len(profiles.FINAL_STATUS_FIELDS)))
    final_status[0, [profiles.FINAL_STATUS_FIELDS.index(name) for name in ("t_final", "f_wet_dm_final")]] = [t_final, 0.05]
    status = storage._status(  # pyright: ignore[reportPrivateUsage]
        config,
        transient_time=regular,
        exact_stop_time=exact_stop,
        post_horizon_time=None,
        final_status=final_status,
        global_values=global_values,
        runtime_seconds=1.0,
        diagnostics=[],
        case_qa={},
    )
    assert 0.0 < end - t_final < storage.time_classification_tolerance(contract)
    assert (status["target_reached"], status["t_stop_exact"]) == (True, end)

    def record(duration: float) -> dict[str, Any]:
        return transient_contract.build_completion_record(
            regular, exact_stop, series, limit=0.05, physical_duration_hours=duration, final_wet_fraction=status["f_wet_dm_final"]
        )

    published = record(status["t_stop_exact"])
    assert (published["time_to_target_hours"], published["stop_offset_hours"]) == (end, 0.0)
    with pytest.raises(ValueError, match="stop_offset_hours is outside its physical range"):
        record(t_final)

    case_path = tmp_path / "case.h5"
    with h5py.File(case_path, "w") as handle:
        handle.create_dataset("time", data=regular)
        if exact_stop is not None:
            handle.create_dataset("exact_stop/time", data=[exact_stop])
        handle.create_dataset("final_status/values", data=final_status[0]).attrs["field_names"] = json.dumps(list(profiles.FINAL_STATUS_FIELDS))
        handle.create_dataset("global/values", data=global_values).attrs["field_names"] = json.dumps(list(profiles.GLOBAL_FIELD_NAMES))
        handle.create_dataset("provenance/scientific_config_json", data=json.dumps({**config.scientific_values}))
    with h5py.File(case_path, "r") as handle:
        completion = generation.field_tests.outputs.completion(handle)
    assert completion is not None
    assert (completion.physical_duration_hours, completion.reached) == (end, True)


def test_source_interpreter_refuses_a_final_wet_fraction_off_its_stored_series_by_case(transient_package: dict[str, Any], tmp_path: Path) -> None:
    """
    A Source whose final status and timing agree on 0.01 while its stored series ends at 0.04 fails, naming its case.

    Every check of the interpreter itself passes; only the completion-record validator, which Evaluation and EDA apply
    later, refuses the record, so the interpreter applies it before anything consumes the record.
    """
    admitted = generation.publication.catalog.resolve_raw_case_reference(
        "transient_drying", transient_package["source_selectors"][0], storage_root=transient_package["root"]
    )
    source = tmp_path / "case.h5"
    shutil.copyfile(admitted.hdf5_path, source)
    with h5py.File(source, "r+") as handle:
        final_status = trajectory.require_hdf5_dataset(handle, "final_status/values")
        final_status[generation.contracts.profiles.FINAL_STATUS_FIELDS.index("f_wet_dm_final")] = 0.01
    with pytest.raises(ValueError, match=rf"{re.escape(admitted.case.case_id)}.*last sample"):
        generated_batch._interpret_transient_case(  # pyright: ignore[reportPrivateUsage]
            admitted.case,
            task=domain.tasks.registry.get_task("transient_drying"),
            hdf5_path=source,
            profile_name="transient_drying",
            metadata={},
            source={},
            timing={**admitted.load_timing().as_dict(), "final_wet_fraction": 0.01},
        )
