"""Stored case-input container, canonical CSV rendering, and identity contracts.

Responsibilities:
  - Check the rendered CSV text against written-out tables, its round-trip numbers, and the refusal of a non-finite value
  - Check that the writer stores only the input container, whose rendered CSV bytes reproduce the recorded identities, and what the
    case ids are computed from
  - Check that a changed container, a rendered mismatch, case inputs without a container, and a case of another schema are refused
  - Check that raw publication evidence refuses a container changed after admission

Design principles:
  - Identity comes from the rendered canonical CSV bytes, never from HDF5 serialization bytes

This module does NOT:
  - Launch COMSOL or test scientific sampling semantics
"""

from __future__ import annotations

import copy
import hashlib
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
from support.generation_fixtures import lentil_generation_config

from src import common, generation
from src.generation.runtime import generation_runtime_batch as runtime_batch

if TYPE_CHECKING:
    from pathlib import Path

case_service = generation.cases.case
_REGENERATE = r"no regular inputs\.h5.*regenerate"


def test_the_rendered_tables_are_the_canonical_comsol_text() -> None:
    """Write x fastest (column-major), one row per scalar and per knot, and every number with 17 significant digits."""
    fields = {
        "a": np.array([[-0.0, 5e-324, 0.1], [1.7976931348623157e308, 1e22, 1 / 3]]),
        "b": np.arange(6, dtype=np.float32).reshape(2, 3),
    }
    content = case_service.StoredCaseInputs(fields=fields, scalars=(("k_gr", 0.1, "W/(m*K)"),), schedule=np.array([[0.0, 293.15], [0.5, 300.0]]))
    contract = {
        "spatial": {"filename": "fields.csv", "delimiter": ",", "columns": ["b", "a"]},
        "scalar": {"filename": "scalars.csv", "delimiter": ";", "columns": ["name", "value", "unit"]},
        "schedule": {"filename": "schedule.csv", "delimiter": ";", "columns": ["t", "T"]},
    }
    rendered = case_service.render_input_files(content, contract)
    rows = (
        (0, "-0"),
        (3, "1.7976931348623157e+308"),
        (1, "4.9406564584124654e-324"),
        (4, "1e+22"),
        (2, "0.10000000000000001"),
        (5, "0.33333333333333331"),
    )
    assert {name: data.decode() for name, data in rendered.items()} == {
        "fields.csv": "b,a\n" + "".join(f"{b},{a}\n" for b, a in rows),
        "scalars.csv": "name;value;unit\nk_gr;0.10000000000000001;W/(m*K)\n",
        "schedule.csv": "t;T\n0;293.14999999999998\n0.5;300\n",
    }
    fields["a"][0, 0] = np.nan
    with pytest.raises(ValueError, match="'serialized_value' must be finite"):
        case_service.render_input_files(content, contract)


def test_a_case_stores_its_container_alone_and_its_ids_follow_its_science(generation_config_factory: Any, tmp_path: Path) -> None:
    """The stored container renders the recorded CSV identities into the work directory; the ids bind the listed fields and no commit."""
    config = lentil_generation_config(generation_config_factory, "transient_drying", natural_count=1)
    bundle = case_service.generate_case_input_bundle(config, 1, tmp_path / "case")
    payload, store = bundle.case_payload, case_service.measure_input_store(bundle.directory)
    assert {path.name for path in bundle.directory.iterdir()} == {"case.json", "inputs.h5"}
    assert payload["git_commit"] == "a" * 40

    digest = common.serialization.canonical_json_sha256
    drawn = ("case_input_config_digest", "material_family", "sampling_regime", "ood", "case_index", "seed_evidence", "block_provenance")
    case_input_id = digest({key: payload[key] for key in (*drawn, "sampled_values", "coupled_selections", "input_files")})
    solved = {key: payload[key] for key in ("simulation_profile", "export_contract_sha256", "steady_flow_conditioning_digest")}
    assert payload["case_input_id"] == case_input_id
    assert payload["simulation_case_id"] == digest({**solved, "case_input_id": case_input_id, "template_sha256": payload["template"]["sha256"]})

    work, refused = tmp_path / "work", tmp_path / "refused"
    work.mkdir()
    refused.mkdir()
    paths = case_service.materialize_case_inputs(bundle.directory, work, payload, store_identity=store)
    written = {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size} for path in paths}
    assert written == payload["input_files"]
    other = copy.deepcopy(payload)
    other["input_files"]["schedule.csv"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="do not render the canonical input identities"):
        case_service.materialize_case_inputs(bundle.directory, refused, other, store_identity=store)
    assert list(refused.iterdir()) == []


def test_a_changed_container_is_refused(generation_config_factory: Any, tmp_path: Path) -> None:
    """The recorded digest refuses other bytes, and without one the rendered identity refuses another value."""
    config = lentil_generation_config(generation_config_factory, "steady_flow", natural_count=1)
    bundle = case_service.generate_case_input_bundle(config, 1, tmp_path / "case")
    recorded = case_service.measure_input_store(bundle.directory)
    case_service.read_case_inputs(bundle.directory, bundle.case_payload, store_identity=recorded)
    with h5py.File(bundle.directory / "inputs.h5", "r+") as handle:
        dataset = handle["fields/Kxx"]
        assert isinstance(dataset, h5py.Dataset)
        dataset[0, 0] = 2.0 * dataset[0, 0]
    for store_identity, message in ((recorded, "recorded storage integrity"), (None, "do not render the canonical input identities")):
        with pytest.raises(ValueError, match=message):
            case_service.read_case_inputs(bundle.directory, bundle.case_payload, store_identity=store_identity)


def _published(factory: Any, storage: Path) -> tuple[Any, Any]:
    """Publish the one input case of a steady batch; return the batch and its admitted reference."""
    config = lentil_generation_config(factory, "steady_flow", storage_root=storage, natural_count=1)
    batch = generation.cases.input_generation.generate_input_cases(config, 1, storage_root=storage)
    return batch, generation.cases.input_generation.admit_configured_input_references(config, storage_root=storage)[1]


def test_case_inputs_without_their_store_are_refused_with_the_regeneration_instruction(generation_config_factory: Any, tmp_path: Path) -> None:
    """Refuse an input generation and a case directory whose inputs.h5 is missing."""
    batch, reference = _published(generation_config_factory, tmp_path / "storage")
    (reference.case_directory / "inputs.h5").unlink()
    with pytest.raises(FileNotFoundError, match=_REGENERATE):
        generation.cases.admission.admit_input_batch_source(batch.metadata_directory, validation_depth="evidence")
    with pytest.raises(FileNotFoundError, match=_REGENERATE):
        generation.cases.admission.admit_input_case(reference.case_directory, source_id="no-store", label="case without its store")


def test_a_case_of_another_schema_is_refused_with_the_regeneration_instruction(tmp_path: Path) -> None:
    """Refuse a case record of an unknown schema before any other field is read."""
    common.serialization.atomic_write_json(tmp_path / "case.json", {"schema_kind": "generation_source_case"})
    (tmp_path / "inputs.h5").write_bytes(b"stand-in")
    with pytest.raises(ValueError, match=r"'generation_source_case' is not .* regenerate the case"):
        generation.cases.admission.admit_input_case(tmp_path, source_id="other-schema", label="case of another schema")


def test_raw_publication_refuses_a_container_changed_after_admission(generation_config_factory: Any, tmp_path: Path) -> None:
    """Re-check the stored container against its admitted reference before it becomes raw publication evidence."""
    _batch, reference = _published(generation_config_factory, tmp_path / "storage")
    evidence = runtime_batch._raw_publication_from_reference(reference)
    assert [artifact.relative_path for artifact in evidence.artifacts] == ["case.json", "inputs.h5"]
    store = reference.case_directory / "inputs.h5"
    store.write_bytes(store.read_bytes() + b"changed")
    with pytest.raises(RuntimeError, match="changed after admission"):
        runtime_batch._raw_publication_from_reference(reference)
