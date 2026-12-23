"""Apply a completed steady run to Generation cases of either task and compare their airflow with COMSOL.

Responsibilities:
  - Admit successful Generation cases of either task by Source, material and case ID as one exact selection of the
    Dataset planner, for one case or a batch
  - Convert each into steady model inputs and reference fields with the steady Dataset builder's own conversion
  - Refuse cases whose coordinate grid or stationary conditioning differs from the run's Train Dataset
  - Predict each case's airflow on the full canonical grid with the run's model and Train scaling, refusing non-finite values
  - Return reference, prediction and error in u, v, p with the relative L2 per field of the shared case metric
  - Time the predicting model call and, on request, warmed repetitions between device synchronizations

Design principles:
  - Admission, case ID, grid identity, conditioning check, field transforms, scaling, metric and floors are their
    owners'; this module only wires them per case
  - A batch is admitted and checked against the Train evidence once, before any prediction; the planner already
    requires one grid and one stationary conditioning of every case of a selection, so the Train check of the batch
    covers each case, and a per-case prediction refusal leaves the other admitted cases predictable
  - Inference follows the steady artifact generator: the full canonical grid whatever the training stride, encoded
    inputs, a forward in evaluation mode, decoded states
  - Channels are selected by field name, never by position

This module does NOT:
  - Load the run: ``learning.inference.context.load_steady_model`` owns that, once for many cases
  - Select a spatial view: a consumer such as the transient inference selects its own grid
  - Run the transient model or chain steady and transient inference
  - Publish artifacts, plots or any other file

Notes:
  Output contract:
    reference, prediction and error are finite CPU float32 tensors [3, Y, X] in the order u, v, p, in m/s and Pa,
    on the case's full canonical Generation grid, like the steady artifacts.
    ``prediction.unsqueeze(0)`` is one batch item of the transient inference's ``external_airflow``.
  Train evidence:
    The run's Train scaling binds the Train Dataset by ID and manifest digest. Its manifest records the grid; its
    first source case, re-admitted through the planner, carries the stationary conditioning the planner required of
    every Train case.
  The selection requests are only admitted, never published; their Dataset name satisfies the request schema.

"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final

import torch

from src import datasets, domain, learning
from src.datasets.packages import dataset_packages_selection as selection

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    from src.datasets.packages.dataset_packages_planning import PreparedPackage
    from src.generation.publication.generation_publication_catalog import AdmittedRawCase

    from .learning_inference import SteadyModelContext

AIRFLOW_FIELDS: Final = ("u", "v", "p")
_SELECTION_NAME: Final = "steady_airflow_case"


@dataclass(frozen=True, slots=True)
class CaseAirflow:
    """
    Hold the steady airflow of one Generation case beside its COMSOL reference.

    Attributes
    ----------
    run_name : str
        Scientific name of the steady run that predicted the airflow.
    package_case_id : str
        The Dataset builder's case ID of the Generation case.
    source_identity : Mapping[str, Any]
        The Generation catalog's exact identity of the case, including task, Source, material, case ID and HDF5 hash.
    fields : tuple[str, ...]
        Channel names of the arrays, ``AIRFLOW_FIELDS``.
    reference, prediction, error : torch.Tensor
        COMSOL fields, steady prediction and prediction minus reference, CPU float32 ``[3, Y, X]`` in physical units.
    relative_l2 : Mapping[str, float | None]
        Relative L2 per field, ``None`` where the reference lies below the field's floor.
    cold_model_seconds : float
        Wall seconds of the predicting model call between device synchronizations.
    warmed_model_seconds : tuple[float, ...]
        Wall seconds of each timed repeated model call, empty unless repetitions were requested.

    """

    run_name: str
    package_case_id: str
    source_identity: Mapping[str, Any]
    fields: tuple[str, ...]
    reference: torch.Tensor
    prediction: torch.Tensor
    error: torch.Tensor
    relative_l2: Mapping[str, float | None]
    cold_model_seconds: float
    warmed_model_seconds: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class AdmittedAirflowCase:
    """One Generation case admitted for steady airflow: its raw case, Dataset builder case ID and exact Source identity."""

    admitted: AdmittedRawCase
    package_case_id: str
    source_identity: Mapping[str, Any]


def _admit_selection(task: str, references: Sequence[Mapping[str, str]], *, storage_root: Path | str | None) -> PreparedPackage:
    """Admit exact successful Generation cases as one unpublished steady-view selection of the Dataset planner."""
    request = {
        "schema_kind": selection.SELECTION_SCHEMA_KIND,
        "source_task": task,
        "dataset_name": _SELECTION_NAME,
        "dataset_view": datasets.preprocessing.normalization.STEADY_TASK,
        "selection": {"kind": "exact"},
        "source_cases": [dict(reference) for reference in references],
    }
    return datasets.packages.planning.prepare_dataset_selection(request, storage_root=storage_root)


def _conditioning_digest(prepared: PreparedPackage) -> str:
    """Return the stationary-conditioning digest the planner validated for every case of the selection."""
    return str(prepared.cases[0].case.metadata_payload()["steady_flow_conditioning_digest"])


def _require_train_evidence(steady: SteadyModelContext, case: PreparedPackage, *, storage_root: Path | str | None) -> None:
    """Refuse a selection whose grid or stationary conditioning is not that of the Train Dataset the run's scaling binds."""
    train = steady.scaling.dataset_identity
    manifest = datasets.packages.load_package_manifest_evidence(
        datasets.preprocessing.normalization.STEADY_TASK, str(train["dataset_id"]), storage_root=storage_root
    )
    if manifest["dataset_digest"] != train["dataset_digest"]:
        msg = f"Train Dataset {train['dataset_id']!r} of run {steady.run_name} no longer has the manifest digest the run recorded."
        raise RuntimeError(msg)
    if dict(manifest["grid"]) != dict(case.grid):
        msg = f"Case grid {dict(case.grid)} differs from the grid {manifest['grid']} run {steady.run_name} was trained on."
        raise ValueError(msg)
    reference = {key: manifest["source_case_identities"][0]["source"][key] for key in selection.SOURCE_REFERENCE_ORDER}
    if _conditioning_digest(_admit_selection(manifest["source_task"], [reference], storage_root=storage_root)) != _conditioning_digest(case):
        msg = f"Case stationary conditioning (T_flow_ref, p_ref, p_out) differs from that of run {steady.run_name}'s Train Dataset."
        raise ValueError(msg)


def _timed_forward(steady: SteadyModelContext, encoded_inputs: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Run one model call between device synchronizations and return its output and wall seconds."""
    if steady.device.type == "cuda":
        torch.cuda.synchronize(steady.device)
    started = perf_counter()
    output = steady.model(encoded_inputs)
    if steady.device.type == "cuda":
        torch.cuda.synchronize(steady.device)
    return output, perf_counter() - started


def predict_admitted_airflow(steady: SteadyModelContext, case: AdmittedAirflowCase, *, warmup_passes: int = 0, repetitions: int = 0) -> CaseAirflow:
    """
    Predict one admitted case on its full canonical grid and compare it with its COMSOL airflow.

    The first model call is the prediction and its cold time; ``warmup_passes`` untimed and ``repetitions`` timed
    further calls of the same encoded input measure the warmed model-only time.

    Raises
    ------
    ValueError
        If the run predicts non-finite airflow for the case.

    """
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (warmup_passes, repetitions)):
        msg = "Airflow timing requires non-negative integer warmup passes and repetitions."
        raise ValueError(msg)
    steady_task = domain.tasks.registry.get_task(datasets.preprocessing.normalization.STEADY_TASK)
    _shape, inputs, outputs, _metadata, _source, _fingerprint = datasets.packages.generated_batch.interpret_admitted_source_case(
        case.admitted, package_case_id=case.package_case_id, task=steady_task
    )
    model_inputs = inputs[[steady_task.input_names.index(name) for name in steady.input_names]].unsqueeze(0).to(steady.device)
    steady.model.eval()
    with torch.no_grad():
        state_reference = steady.scaling.state_reference(model_inputs)
        encoded_inputs = steady.scaling.encode_inputs(model_inputs, reference=state_reference)
        encoded, cold_seconds = _timed_forward(steady, encoded_inputs)
        for _ in range(warmup_passes):
            _timed_forward(steady, encoded_inputs)
        warmed = tuple(_timed_forward(steady, encoded_inputs)[1] for _ in range(repetitions))
        decoded = steady.scaling.decode_state(encoded, reference=state_reference)[0].cpu()
    if not bool(torch.isfinite(decoded).all()):
        msg = f"Run {steady.run_name} predicts non-finite airflow for case {case.package_case_id}."
        raise ValueError(msg)
    prediction = decoded[[steady.output_names.index(name) for name in AIRFLOW_FIELDS]]
    reference = outputs[[steady_task.output_names.index(name) for name in AIRFLOW_FIELDS]]
    sums = learning.metrics.metrics.field_statistics(prediction.unsqueeze(0), reference.unsqueeze(0))[0]
    relative_l2 = {
        name: learning.metrics.metrics.case_relative_norm(sums[index], norm="l2", floor=steady_task.reference_floor(name))
        for index, name in enumerate(AIRFLOW_FIELDS)
    }
    return CaseAirflow(
        run_name=steady.run_name,
        package_case_id=case.package_case_id,
        source_identity=copy.deepcopy(case.source_identity),
        fields=AIRFLOW_FIELDS,
        reference=reference,
        prediction=prediction,
        error=prediction - reference,
        relative_l2=relative_l2,
        cold_model_seconds=cold_seconds,
        warmed_model_seconds=warmed,
    )


def admit_cases_airflow(
    steady: SteadyModelContext,
    *,
    task: str,
    picks: Sequence[Mapping[str, str]],
    storage_root: Path | str | None = None,
) -> tuple[AdmittedAirflowCase, ...]:
    """
    Admit Generation cases for steady airflow as one exact selection checked against the run's Train evidence.

    Every run-level incompatibility is refused here, before any prediction: a run without u, v, p outputs, a pick that
    is not one successful case offering the steady view, cases whose grids or stationary conditioning differ from each
    other or from the run's Train Dataset (``ValueError``), and a changed Train Dataset manifest (``RuntimeError``).
    """
    missing = [name for name in AIRFLOW_FIELDS if name not in steady.output_names]
    if missing:
        msg = f"Run {steady.run_name} predicts no airflow field {missing}; its outputs are {list(steady.output_names)}."
        raise ValueError(msg)
    prepared = _admit_selection(task, datasets.packages.select_exact_cases(task, picks, storage_root=storage_root), storage_root=storage_root)
    _require_train_evidence(steady, prepared, storage_root=storage_root)
    return tuple(
        AdmittedAirflowCase(admitted=admitted, package_case_id=str(entry["package_case_id"]), source_identity=entry["source"])
        for admitted, entry in zip(prepared.cases, prepared.source_case_identities, strict=True)
    )


def predict_cases_airflow(
    steady: SteadyModelContext,
    *,
    task: str,
    picks: Sequence[Mapping[str, str]],
    storage_root: Path | str | None = None,
) -> Iterator[CaseAirflow]:
    """
    Predict the steady airflow of Generation cases and compare each with the case's COMSOL airflow, in pick order.

    All picks are admitted by :func:`admit_cases_airflow` before the first prediction; the forward pass and the
    non-finite refusal then run per case as the iterator advances, so a refusal ends the iteration. A caller that
    continues after a refused case predicts each admitted case with :func:`predict_admitted_airflow`.

    Parameters
    ----------
    steady : SteadyModelContext
        Completed steady run from ``learning.inference.context.load_steady_model``.
    task : str
        Generation task of the cases, ``"steady_flow"`` or ``"transient_drying"``.
    picks : Sequence[Mapping[str, str]]
        Each case's Generation Source, material and case folder as ``source_name``, ``material_family`` and ``case_id``.
    storage_root : Path | str | None, optional
        Storage root holding the Generation cases, the run's Train Dataset and its Sources; defaults to the central
        resolution.

    Returns
    -------
    Iterator[CaseAirflow]
        Reference, prediction, error and relative L2 in the order u, v, p on the full canonical grid, per pick.

    Raises
    ------
    ValueError
        If a pick is not one successful case offering the steady view, the cases' coordinate grids or stationary
        conditioning differ from each other or from the run's Train Dataset, the run predicts no u, v, p, or it
        predicts non-finite values for a case.
    RuntimeError
        If the run's Train Dataset manifest changed since training.

    """
    admitted = admit_cases_airflow(steady, task=task, picks=picks, storage_root=storage_root)
    return (predict_admitted_airflow(steady, case) for case in admitted)


def predict_case_airflow(
    steady: SteadyModelContext,
    *,
    task: str,
    source_name: str,
    material_family: str,
    case_id: str,
    storage_root: Path | str | None = None,
) -> CaseAirflow:
    """Predict the steady airflow of one Generation case; ``predict_cases_airflow`` with one pick, with its errors."""
    pick = {"source_name": source_name, "material_family": material_family, "case_id": case_id}
    (airflow,) = predict_cases_airflow(steady, task=task, picks=[pick], storage_root=storage_root)
    return airflow
