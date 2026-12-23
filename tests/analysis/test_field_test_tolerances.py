"""Protect the yardstick's wiring from validation Sources to the steady airflow service and the transient rollout.

Responsibilities:
  - Check that one steady run admits its validation Sources in one catalog call and predicts them in one airflow
    service call, in validation order, without the one-case paths
  - Check that each served reference is still compared with its Source ``case.h5`` fields
  - Check that a transient run opens its package step-independently, checks the saved validation identity and assembles
    only its validation cases at the model step, so a short Train case cannot stop the table while a short validation
    case refuses it by name before any rollout, and that its predictions declare the step as their clock's interval
  - Check that the yardstick times both sides to target with the D1 crossing: a Source from its admitted completion
    record, a prediction on its chain, so identical series contribute nothing, and a prediction that never reaches the
    target is censored at its last chain time and enters only as a bound
  - Check that a change of a module that computes a frozen endpoint refuses a frozen tolerance table: the Dataset
    completion record, the Evaluation modules and moisture conversion that time a prediction and the table builder's
    mapping of that evidence decide every duration, the shared case metric and the steady task's reference floors every
    steady relative L2

Design principles:
  - Test-owned fakes stand in for the run, split, manifest, catalog, reader, runtime, service and rollout; the contract is
    the wiring of ``steady_validation_pairs`` and ``transient_validation_pairs``, not admission or inference, which
    their own tests cover; the D1 cases read a written Source-format ``case.h5`` and build the table from the pairs
  - Code identity is checked on a tiny test-owned copy of the endpoint projection's members, as the projection tests do

This module does NOT:
  - Admit real Generation cases or run a model
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
from support import field_test_fixtures as fixtures

from src import datasets, domain
from src.analysis import field_tests

if TYPE_CHECKING:
    from pathlib import Path

_TOLERANCES = field_tests.tolerances
_CASE_IDS = ("lentil__case_0001__a", "lentil__case_0002__b")
_SHAPE = (2, 3)
_VALIDATION = ("lentil__case_0003__v", "lentil__case_0004__v")


def _source(index: int) -> dict[str, str]:
    """Return the Source identity of one validation member."""
    return {
        "task": "steady_flow",
        "campaign_name": "source",
        "campaign_digest": "a" * 64,
        "material_family": "lentil",
        "case_id": f"case_000{index + 1}",
        "case_input_id": f"input-{index}",
        "simulation_case_id": f"simulation-{index}",
        "case_hdf5_sha256": str(index) * 64,
    }


def _fields(index: int) -> dict[str, np.ndarray]:
    """Return the u, v, p reference fields of one validation member."""
    return {name: np.full(_SHAPE, float(index + offset)) for offset, name in enumerate(("u", "v", "p"))}


def _patch_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, served_offset: float = 0.0) -> dict[str, list[Any]]:
    """Replace the run, split, manifest, catalog, reader and airflow service with recording fakes."""
    calls: dict[str, list[Any]] = {"resolve": [], "predict": []}
    paths = {tmp_path / f"{case_id}.h5": index for index, case_id in enumerate(_CASE_IDS)}
    part = SimpleNamespace(dataset_id="validation-dataset", case_ids=_CASE_IDS)
    manifest = {
        "source_task": "steady_flow",
        "source_case_identities": [{"package_case_id": case_id, "source": _source(index)} for index, case_id in enumerate(_CASE_IDS)],
    }
    completed = {"run_dir": str(tmp_path / "run"), "effective_config_digest": "c" * 64, "selected_checkpoint_sha256": "d" * 64}

    def resolve(task: str, sources: list[dict[str, str]], *, storage_root: Any) -> tuple[Any, ...]:
        calls["resolve"].append((task, sources, storage_root))
        return tuple(SimpleNamespace(hdf5_path=path) for path in paths)

    def predict(_steady: Any, *, task: str, picks: list[dict[str, str]], storage_root: Any) -> Any:
        calls["predict"].append((task, picks, storage_root))
        for index in range(len(picks)):
            reference = torch.from_numpy(np.stack(list(_fields(index).values())) + served_offset * index).float()
            yield SimpleNamespace(fields=("u", "v", "p"), reference=reference, prediction=2.0 * reference)

    def one_case(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("the steady yardstick used a one-case path")

    def read_case_fields(path: Path) -> Any:
        return field_tests.endpoints.CaseFields(task="steady_flow", fields=_fields(paths[path]))

    split = SimpleNamespace(task="steady_flow", role=lambda _name: part)
    monkeypatch.setattr(_TOLERANCES.experiments.run, "validate_evaluable_run", lambda _run_dir: completed)
    monkeypatch.setattr(_TOLERANCES.learning.inference.context, "load_steady_model", lambda **_kwargs: object())
    monkeypatch.setattr(_TOLERANCES.datasets.preprocessing.splits, "read_saved_split", lambda _run_dir: split)
    monkeypatch.setattr(_TOLERANCES.datasets.packages, "load_package_manifest_evidence", lambda *_args, **_kwargs: manifest)
    monkeypatch.setattr(_TOLERANCES.generation.publication.catalog, "resolve_raw_case_references", resolve)
    monkeypatch.setattr(_TOLERANCES.generation.publication.catalog, "resolve_raw_case_reference", one_case)
    monkeypatch.setattr(_TOLERANCES.endpoints, "read_case_fields", read_case_fields)
    monkeypatch.setattr(_TOLERANCES.learning.inference.airflow, "predict_cases_airflow", predict)
    monkeypatch.setattr(_TOLERANCES.learning.inference.airflow, "predict_case_airflow", one_case)
    return calls


def test_steady_run_admits_and_predicts_its_validation_cases_in_one_call_each(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One run makes one catalog admission and one airflow service call, and pairs each case with its own prediction."""
    calls = _patch_run(monkeypatch, tmp_path)

    pairs = list(_TOLERANCES.steady_validation_pairs(tmp_path / "run", storage_root=tmp_path))

    assert [len(calls["resolve"]), len(calls["predict"])] == [1, 1]
    assert calls["resolve"][0][1] == [{key: _source(index)[key] for key in _TOLERANCES._SOURCE_SELECTOR_KEYS} for index in range(len(_CASE_IDS))]
    task, picks, _storage = calls["predict"][0]
    assert task == "steady_flow"
    assert picks == [{"source_name": "source", "material_family": "lentil", "case_id": f"case_000{index + 1}"} for index in range(len(_CASE_IDS))]
    assert [pair.case_id for pair in pairs] == list(_CASE_IDS)
    for index, pair in enumerate(pairs):
        expected = {name: 2.0 * value for name, value in _fields(index).items()}
        assert pair.run["path"] == "run"
        for name in ("u", "v", "p"):
            np.testing.assert_allclose(pair.prediction.fields[name], expected[name])
        np.testing.assert_allclose(pair.prediction.fields["speed"], np.hypot(expected["u"], expected["v"]))


def test_steady_run_still_compares_each_served_reference_with_its_case_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A served reference of the second case that differs from its Source case.h5 fields is refused."""
    _patch_run(monkeypatch, tmp_path, served_offset=1.0)

    pairs = _TOLERANCES.steady_validation_pairs(tmp_path / "run", storage_root=tmp_path)

    assert next(pairs).case_id == _CASE_IDS[0]
    with pytest.raises(ValueError, match=r"differs from its Source case\.h5"):
        next(pairs)


def _stored(case_id: str, count: int, states: np.ndarray | None = None) -> Any:
    """Return one stored case of ``count`` hourly states (zeros unless given); a single state is followed by its exact stop at 0.5 h."""
    stop = None if count > 1 else 0.5
    values = np.zeros((count, 4, *_SHAPE), dtype=np.float32) if states is None else states[:count].astype(np.float32)
    return datasets.contracts.transient.StoredTransientCase(
        package_case_id=case_id,
        states=values,
        state_time=np.arange(count, dtype=np.float64),
        stored_interval_h=1.0,
        static=np.ones((7, *values.shape[-2:]), dtype=np.float32),
        scalars=np.ones(8, dtype=np.float32),
        T_amb=290.0,
        schedule=domain.time_axis.PiecewiseLinearSchedule(np.array([0.0, 10.0]), np.array([[300.0, 0.01], [310.0, 0.012]])),
        exact_stop_time=stop,
        exact_stop_state=None if stop is None else np.zeros((4, *values.shape[-2:]), dtype=np.float32),
    )


class _StoredCases(datasets.runtime.transient.TransientPhysicalDataset):
    """A stored-case runtime over test-owned cases that records the cases it reads and its closing."""

    def __init__(self, cases: dict[str, Any]) -> None:
        """Bind the cases and their index records; the fake has no index file to admit."""
        self.cases = cases
        self.reads: list[str] = []
        self.closed = False
        records = [{"package_case_id": case_id, "stored_state_count": len(case.state_time)} for case_id, case in cases.items()]
        self.payload = {"stored_interval_h": 1.0, "cases": records}

    def read_stored_case(self, package_case_id: str) -> Any:
        self.reads.append(package_case_id)
        return self.cases[package_case_id]

    def close(self) -> None:
        self.closed = True


def _patch_transient_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    counts: dict[str, int],
    *,
    reference: field_tests.endpoints.CaseFields | None = None,
    fractions: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Replace a 1 h run, its split, manifest, catalog, reader, runtime and rollout with fakes over cases of ``counts`` states.

    Every validation Source reads as ``reference`` and stores its states, which the fake rollout predicts exactly; the
    predicted wet fraction is ``fractions`` (by default falling from 1 to 0 over the chain).
    """
    if reference is None:
        completion = field_tests.endpoints.Completion(time_to_target=1.5, final_time=2.0, horizon=10.0, fraction_limit=0.05, target_wet_basis=0.12)
        states = np.zeros((3, 4, *_SHAPE), dtype=np.float32)
        reference = field_tests.endpoints.CaseFields(task="transient_drying", times=np.arange(3.0), states=states, completion=completion)
    runtime = _StoredCases({case_id: _stored(case_id, count, reference.states) for case_id, count in counts.items()})
    seen: dict[str, Any] = {"runtime": runtime, "requests": [], "identity": []}
    part = SimpleNamespace(dataset_id="package", case_ids=_VALIDATION, dataset={"dataset_id": "package"})
    manifest = {
        "source_task": "transient_drying",
        "source_case_identities": [{"package_case_id": case_id, "source": _source(index)} for index, case_id in enumerate(_VALIDATION)],
    }
    completed = {"run_dir": str(tmp_path / "run"), "effective_config_digest": "c" * 64, "selected_checkpoint_sha256": "d" * 64, "split_indices": {}}

    def create_dataset(request: Any) -> Any:
        seen["requests"].append(request)
        return runtime

    def resolve(_task: str, sources: list[dict[str, str]], **_kwargs: Any) -> tuple[Any, ...]:
        return tuple(SimpleNamespace(hdf5_path=tmp_path / f"{index}.h5") for index in range(len(sources)))

    def rollout(_context: Any, case: Any) -> Any:
        return SimpleNamespace(states=torch.from_numpy(case.reference_states[1:])[None])

    split = SimpleNamespace(task="transient_drying", role=lambda _name: part)
    evaluation = SimpleNamespace(represented_shape=_SHAPE, spatial_stride=1)
    inference = _TOLERANCES.learning.inference.transient
    monkeypatch.setattr(_TOLERANCES.experiments.run, "validate_evaluable_run", lambda _run_dir: completed)
    monkeypatch.setattr(_TOLERANCES.artifact_transient, "resolve_transient_artifact_spatial_representations", lambda _completed: (None, evaluation))
    monkeypatch.setattr(inference, "load_transient_inference_context", lambda **_kwargs: SimpleNamespace(trained_steps_h=(1.0,)))
    monkeypatch.setattr(inference, "rollout_prepared_transient_autonomous", rollout)
    monkeypatch.setattr(_TOLERANCES.datasets.preprocessing.splits, "admit_split", lambda _indices: split)
    monkeypatch.setattr(
        _TOLERANCES.datasets.preprocessing.splits, "require_source_identity", lambda *args, **kwargs: seen["identity"].append((*args, kwargs))
    )
    monkeypatch.setattr(_TOLERANCES.datasets.packages, "load_package_manifest_evidence", lambda *_args, **_kwargs: manifest)
    monkeypatch.setattr(_TOLERANCES.generation.publication.catalog, "resolve_raw_case_references", resolve)
    monkeypatch.setattr(_TOLERANCES.datasets.runtime.factory, "create_dataset", create_dataset)
    monkeypatch.setattr(_TOLERANCES.endpoints, "read_case_fields", lambda _path: reference)
    monkeypatch.setattr(_TOLERANCES.rollout, "prepare_transient_evaluation_case", lambda _context, case: SimpleNamespace(request=case))
    predicted = (lambda states: np.linspace(1.0, 0.0, len(states))) if fractions is None else (lambda _states: fractions)
    monkeypatch.setattr(_TOLERANCES.rollout, "wet_fraction_series", lambda states, **_kwargs: predicted(states))
    return seen


def test_a_transient_run_needs_the_model_step_only_on_its_validation_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Train case shorter than the 1 h step cannot stop the table; a short validation case refuses it by name before any rollout."""
    seen = _patch_transient_run(monkeypatch, tmp_path, {"lentil__case_0001__t": 1, _VALIDATION[0]: 3, _VALIDATION[1]: 3})

    pairs = list(_TOLERANCES.transient_validation_pairs(tmp_path / "run", storage_root=tmp_path))

    (request,) = seen["requests"]
    assert (request.time_steps_h, request.chain_view, request.case_ids) == (None, "every_offset", None)  # the whole package, step-independent
    runtime = seen["runtime"]
    assert seen["identity"] == [(runtime, {"dataset_id": "package"}, {"role": "validation", "case_ids": _VALIDATION})]
    assert runtime.reads == list(_VALIDATION)  # the short Train case is never assembled at the step
    assert [(pair.case_id, pair.time_step_h) for pair in pairs] == [(case_id, 1.0) for case_id in _VALIDATION]
    np.testing.assert_array_equal(pairs[0].prediction.times, [0.0, 1.0, 2.0])
    assert pairs[0].prediction.interval_h == 1.0  # the rollout's clock is the step's chain, which the table puts on the step grid
    assert runtime.closed

    seen = _patch_transient_run(monkeypatch, tmp_path, {_VALIDATION[0]: 3, _VALIDATION[1]: 1})
    with pytest.raises(ValueError, match=r"end before one model step of 1\.0 h: \['lentil__case_0004__v'\]"):
        list(_TOLERANCES.transient_validation_pairs(tmp_path / "run", storage_root=tmp_path))
    assert seen["runtime"].reads == []
    assert seen["runtime"].closed


@pytest.mark.parametrize(
    ("predicted", "time_to_target", "duration", "entry"),
    [
        # The review's example: one series on both sides crosses 0.05 at 1.5 h on both, so it adds nothing to the yardstick.
        ((0.08, 0.06, 0.04), pytest.approx(1.5), (0.0, False), {"tolerance": 0.0, "contributors": 2}),
        # A prediction that never reaches 0.05 is censored at its last chain time, 2 h: 0.5 h after the Source, a bound only.
        ((0.08, 0.06, 0.06), None, (pytest.approx(0.5), True), None),
    ],
)
def test_the_yardstick_times_both_sides_to_target_with_the_d1_crossing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, predicted: tuple[float, ...], time_to_target: Any, duration: Any, entry: dict[str, Any] | None
) -> None:
    """The Source stops at its stored hour 2 h, after its D1 crossing at 1.5 h; the stop never stands in for the target time."""
    kwargs = fixtures.case_kwargs("transient_drying", 0, times=np.arange(3.0), wet_fractions=np.array([0.08, 0.06, 0.04]))
    reference = field_tests.endpoints.read_case_fields(fixtures.write_case_h5(tmp_path / "source.h5", **kwargs))
    _patch_transient_run(monkeypatch, tmp_path, dict.fromkeys(_VALIDATION, 3), reference=reference, fractions=np.array(predicted))

    pairs = list(_TOLERANCES.transient_validation_pairs(tmp_path / "run", storage_root=tmp_path))
    table = _TOLERANCES.build_tolerance_table("transient_drying", pairs)

    source, prediction = reference.completion, pairs[0].prediction.completion
    assert source is not None
    assert prediction is not None
    assert (source.time_to_target, source.final_time) == (pytest.approx(1.5), 2.0)
    assert (prediction.time_to_target, prediction.final_time) == (time_to_target, 2.0)
    measured = field_tests.endpoints.endpoints(reference, pairs[0].prediction)[field_tests.endpoints.DURATION]
    assert (measured.value, measured.censored) == duration
    assert table["entries"].get(field_tests.endpoints.DURATION) == entry


@pytest.mark.parametrize(
    "dependency",
    [
        pytest.param("datasets/contracts/dataset_contracts_transient.py", id="dataset-completion-record"),
        pytest.param("analysis/evaluation/evaluation_transient_rollout.py", id="evaluation-predicted-target"),
        pytest.param("analysis/evaluation/evaluation_transient_metrics.py", id="evaluation-cell-weights"),
        pytest.param("domain/domain_moisture.py", id="predicted-wet-basis-moisture"),
        pytest.param("analysis/field_tests/field_tests_tolerances.py", id="tolerance-prediction-mapping"),
        pytest.param("learning/metrics/learning_metrics.py", id="steady-relative-l2"),
        pytest.param("domain/tasks/domain_task_steady_flow.py", id="steady-reference-floor"),
    ],
)
def test_a_change_of_a_duration_dependency_refuses_the_frozen_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dependency: str) -> None:
    """A table frozen under one endpoint identity is admitted until a module that computes a frozen endpoint changes."""
    projection = field_tests.endpoints.ENDPOINT_PROJECTION
    root = tmp_path / "src"
    for member in projection.members():
        (root / member).parent.mkdir(parents=True, exist_ok=True)
        (root / member).write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(field_tests.endpoints, "ENDPOINT_PROJECTION", SimpleNamespace(sha256=lambda: projection.sha256(root)))
    path = tmp_path / "tolerances.json"
    _TOLERANCES.freeze_tolerances(path, _TOLERANCES.build_tolerance_table("steady_flow", fixtures.validation_pairs("steady_flow")))
    assert _TOLERANCES.load_frozen_tolerances(path).tolerances

    (root / dependency).write_text("value = 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="other endpoint code"):
        _TOLERANCES.load_frozen_tolerances(path)
