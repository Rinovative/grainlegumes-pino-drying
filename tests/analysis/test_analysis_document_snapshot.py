"""Test the read-only snapshot of nested scientific documents that analysis tables share by reference.

Responsibilities:
  - Check that a snapshot is detached from its input, refuses mutation at every depth and keeps dict, list and tuple shapes
  - Check that every table record, whoever builds it, holds snapshots and read-only maps detached from its plain inputs

Design principles:
  - Small test-owned documents

This module does NOT:
  - Test the table pair or the producers and readers of the records, which own their contracts
"""

import dataclasses
import json
from collections.abc import Mapping
from typing import Any

import pytest

from src.analysis.artifacts import analysis_artifact_tables as artifact_tables
from src.analysis.eda import eda_tables
from src.analysis.evaluation import evaluation_tables
from src.analysis.generation_inputs import generation_input_tables
from src.analysis.presentation import analysis_presentation_tables as tables


def test_snapshot_is_detached_read_only_at_every_depth_and_keeps_its_shapes() -> None:
    """A nested document becomes a detached snapshot whose mappings and lists refuse every in-place change."""
    source: dict[str, Any] = {"run": {"name": "a", "seeds": [1, 2]}, "split": ("id", ["ood"])}
    snapshot = tables.snapshot_document(source)
    source["run"]["seeds"].append(3)

    assert snapshot["run"]["seeds"] == [1, 2]
    assert isinstance(snapshot["run"]["seeds"], list)
    assert snapshot["split"] == ("id", ["ood"])
    assert json.loads(json.dumps(snapshot)) == {"run": {"name": "a", "seeds": [1, 2]}, "split": ["id", ["ood"]]}
    with pytest.raises(TypeError, match="read-only snapshot"):
        snapshot["run"]["name"] = "b"  # type: ignore[index]
    with pytest.raises(TypeError, match="read-only snapshot"):
        snapshot["split"][1].append(4)
    with pytest.raises(TypeError, match="read-only snapshot"):
        snapshot.update({"x": 1})  # type: ignore[attr-defined]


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
    assert len(held) == 23  # every document and typed map field set above, the one unavailable-horizon entry included
    for record_name, field_name, mapping in held:
        assert "degC" not in mapping.values(), (record_name, field_name)
        with pytest.raises(TypeError):
            mapping["added"] = 1
        if "run" in mapping:
            assert mapping["run"]["seeds"] == [1], (record_name, field_name)
            with pytest.raises(TypeError, match="read-only snapshot"):
                mapping["run"]["seeds"].append(3)
