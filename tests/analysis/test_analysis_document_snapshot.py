"""Test the read-only snapshot of nested scientific documents that analysis tables share by reference.

Responsibilities:
  - Check that a snapshot is detached from its input, refuses mutation at every depth and keeps dict, list and tuple shapes
  - Check that an existing snapshot and a snapshotted child are reused instead of copied
  - Check the whitelist: non-finite floats and numpy scalars pass, arrays, dataclass instances, Enum members and non-leaf keys
    are refused
  - Check that every table record, whoever builds it, holds snapshots and read-only maps detached from its plain inputs

Design principles:
  - Small test-owned documents; one case per whitelist branch

This module does NOT:
  - Test the table pair or the producers and readers of the records, which own their contracts
"""

import copy
import dataclasses
import datetime
import enum
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.analysis.artifacts import analysis_artifact_tables as artifact_tables
from src.analysis.eda import eda_tables
from src.analysis.evaluation import evaluation_tables
from src.analysis.generation_inputs import generation_input_tables
from src.analysis.presentation import analysis_presentation_tables as tables


def test_snapshot_is_detached_read_only_at_every_depth_and_keeps_its_shapes() -> None:
    """A nested document becomes a detached snapshot whose mappings and lists refuse every in-place change."""
    source: dict[str, Any] = {"run": {"name": "a", "seeds": [1, 2]}, "split": ("id", "ood"), "tags": {"x"}}
    snapshot = tables.snapshot_document(source)
    source["run"]["seeds"].append(3)

    assert snapshot["run"]["seeds"] == [1, 2]
    assert isinstance(snapshot["run"]["seeds"], list)
    assert snapshot["split"] == ("id", "ood")
    assert snapshot["tags"] == frozenset({"x"})
    assert json.loads(json.dumps({key: value for key, value in snapshot.items() if key != "tags"})) == {
        "run": {"name": "a", "seeds": [1, 2]},
        "split": ["id", "ood"],
    }
    with pytest.raises(TypeError, match="read-only snapshot"):
        snapshot["run"]["name"] = "b"  # type: ignore[index]
    with pytest.raises(TypeError, match="read-only snapshot"):
        snapshot["run"]["seeds"].append(4)
    with pytest.raises(TypeError, match="read-only snapshot"):
        snapshot.update({"x": 1})  # type: ignore[attr-defined]


def test_snapshot_and_snapshotted_children_are_reused() -> None:
    """Snapshotting, copying or deep-copying a snapshot returns it, and a new document reuses an already snapshotted child."""
    child = tables.snapshot_document({"k": [1.0]})
    parent = tables.snapshot_document({"child": child, "other": 1})

    assert tables.snapshot_document(parent) is parent
    assert parent["child"] is child
    assert copy.copy(parent) is parent
    assert copy.deepcopy({"shared": parent})["shared"] is parent


def test_snapshot_keeps_non_finite_and_numpy_scalars_and_refuses_objects_outside_the_whitelist() -> None:
    """Leaves pass unchanged; arrays, dataclass instances, Enum members, non-leaf keys and a non-mapping document are refused."""

    @dataclass(frozen=True)
    class Handle:
        value: int

    class Marker(enum.Enum):
        """No maintained document holds an Enum member, whose value may be a mutable container."""

        NAME = "name"
        LIST = [1]  # noqa: RUF012 -- the mutable value a shared member would expose

    class Day(datetime.date):
        """A subclass defined outside the leaf libraries, whose instances carry a writable attribute dictionary."""

    snapshot = tables.snapshot_document({"rmse": float("nan"), "count": np.int64(3), "at": pd.Timestamp("2026-01-01")})
    assert math.isnan(snapshot["rmse"])
    assert snapshot["count"] == 3
    assert snapshot["at"] == pd.Timestamp("2026-01-01")

    refused: tuple[Any, ...] = ({"a": np.zeros(2)}, {"a": Handle(1)}, {"a": Marker.NAME}, {"a": Marker.LIST}, {"a": Day(2026, 1, 1)}, {("a", "b"): 1})
    for document in refused:
        with pytest.raises(TypeError, match="cannot be part of a scientific document snapshot"):
            tables.snapshot_document(document)
    with pytest.raises(TypeError, match="cannot be part of a scientific document snapshot"):
        tables.snapshot_document([1, 2])  # type: ignore[arg-type]


def test_every_record_holds_snapshots_and_read_only_maps_detached_from_the_plain_containers_it_is_built_from() -> None:
    """Whoever builds a record, its documents and typed maps refuse in-place changes and a later change of its plain inputs reaches none."""
    document: dict[str, Any] = {"run": {"seeds": [1]}}
    units = {"T": "K"}
    records: tuple[Any, ...] = (
        artifact_tables.RawSteadyMetadata(artifact_provenance=document),
        evaluation_tables.SteadyEvaluationMetadata(
            task_id="task",
            output_fields=("T",),
            output_units=("K",),
            provenance_complete=False,
            artifact_provenance=document,
            train_scales={"T": 1.0},
            reference_floors={"T": 1.0},
            normalized_group_macro_rmse=document,
            completed_run_config=document,
            completed_run_summary=document,
            source_artifact_provenance=document,
        ),
        evaluation_tables.TransientEvaluationMetadata(
            artifact_provenance=document,
            unavailable_horizons=(document,),
            scaling_state=document,
            completed_run_config=document,
            completed_run_summary=document,
            physical_split=document,
            field_metadata={"T": {"unit": "K"}},
            field_units=units,
        ),
        eda_tables.EDAMetadata(
            task_id="task",
            task_contract_digest="digest",
            field_names=("T",),
            field_units=units,
            field_representations=units,
            field_roles=units,
            field_categories={"dynamic_state": ("T",)},
            exclusion_reasons={"bounded_prefix": 1},
            generated_batch_identity=document,
            dataset_manifest=document,
            source_physical_field_units=units,
        ),
        generation_input_tables.CampaignOutcomeMetadata(parameter_units=units),
    )
    document["run"]["seeds"].append(2)
    units["T"] = "degC"

    held: list[tuple[str, str, Any]] = []
    for record in records:
        for field in dataclasses.fields(record):
            value = getattr(record, field.name)
            held.extend(
                (type(record).__name__, field.name, item) for item in (value if isinstance(value, tuple) else (value,)) if isinstance(item, Mapping)
            )
    assert len(held) == 25  # every document and typed map field set above, the one unavailable-horizon entry included
    for record_name, field_name, mapping in held:
        assert "degC" not in mapping.values(), (record_name, field_name)
        with pytest.raises(TypeError):
            mapping["added"] = 1
        if "run" in mapping:
            assert mapping["run"]["seeds"] == [1], (record_name, field_name)
            with pytest.raises(TypeError, match="read-only snapshot"):
                mapping["run"]["seeds"].append(3)
