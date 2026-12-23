"""Compare rollout variants of one finished transient network on its validation cases, without training.

Responsibilities:
  - Plan a named variant on a case's stored clock: trained model steps with the hour each runs until or as far as it fits, and a
    memory length, as windows of one step each, cut where a step or the memory ends
  - Run the windows through the one autonomous rollout, each continuing the state and the hidden state of the window before
    it, or without a hidden state where the variant erases the memory
  - Reduce each variant and case to one row: state errors on the common full hours in Train scales, drying time, validity, cost
  - Measure the step-doubling difference of a case, one 2 h step against two 1 h steps from the same state
  - Write one JSON per call, named after its variants, with the identity of run, checkpoint, code and Dataset and the rows

Design principles:
  - Only trained steps on the network's recorded validation cases; no argument names a held-out role
  - Every variant is planned once on every case before the network is loaded, so a refusal costs no inference
  - A plan counts stored intervals, never hours, so every admitted spelling of a trained step gives the same calls

This module does NOT:
  - Own a rollout loop, a request check, the stop at non-finite values, the error sums, the drying-time rule or the physical bounds
  - Replace the canonical artifact of one step or measure warmed timings
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from src import common, domain, experiments, learning
from src.analysis.artifacts import analysis_artifact_contracts as contracts
from src.analysis.artifacts import analysis_artifact_plan as artifact_plan
from src.analysis.artifacts import analysis_artifact_transient as artifact_transient
from src.learning.models import learning_models_factory as model_factory

from . import evaluation_prediction_validity as validity_contract
from . import evaluation_transient_rollout as rollout
from . import evaluation_transient_validity as transient_validity
from .evaluation_transient_artifact import STATE_ORDER

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from src.datasets.contracts.dataset_contracts_transient import StoredTransientCase
    from src.learning.inference import learning_inference_transient as inference

type _PreparedSteps = Mapping[float, rollout.PreparedTransientEvaluationCase]
_TASK = "transient_drying"
_HOURS = r"[0-9]+(?:\.[0-9]+)?"
_ENTRY = rf"{_HOURS}(?::{_HOURS})?"
_VARIANT = re.compile(rf"(?P<schedule>{_ENTRY}(?:,{_ENTRY})*(?:,end={_HOURS})?)(?:,memory=(?P<memory>{_HOURS}))?")
_DOUBLED_STEPS_H = (1.0, 2.0)  # the fine and the coarse step of the step-doubling difference


@dataclass(frozen=True, slots=True)
class RolloutWindow:
    """Hold ``calls`` model calls from index ``origin`` of one step's zero-offset chain; ``fresh`` starts them without a hidden state."""

    step_h: float
    origin: int
    calls: int
    fresh: bool


def plan_variant(completed: Mapping[str, Any], text: str, clock: domain.time_axis.RegularClock) -> tuple[RolloutWindow, ...]:
    """
    Return the rollout windows of the variant ``STEP[:UNTIL],...[,end=STEP][,memory=HOURS]`` for a case on ``clock``.

    Each entry continues where the one before it stopped. Without ``UNTIL`` its step runs as far as it fits into the case, and
    ``end=STEP`` is a last such entry, so ``4,end=1`` covers with 1 h steps what 4 h steps leave of a case. ``1,memory=16``
    drops the hidden state every 16 h.

    Parameters
    ----------
    completed : Mapping[str, Any]
        Evidence of the admitted completed run, whose trained steps stand in for the named ones.
    text : str
        The named variant.
    clock : domain.time_axis.RegularClock
        Stored regular clock of the case.

    Returns
    -------
    tuple[RolloutWindow, ...]
        Windows of one step each in time order, cut where the step or the memory ends.

    Raises
    ------
    ValueError
        If the text is malformed, names an untrained step or the memory length of a network without a hidden state, an entry
        leaves its step's chain, whether or not the case has room for it, or the case ends before the first call.

    """
    match = _VARIANT.fullmatch(text)
    if match is None:
        msg = f"A rollout variant reads STEP[:UNTIL],...[,end=STEP][,memory=HOURS] in hours, got {text!r}."
        raise ValueError(msg)
    memory = 0 if match["memory"] is None else clock.stride(domain.time_axis.positive_hours(float(match["memory"]), label="memory length"))
    kind = completed["config"]["model"]["kind"]
    if memory and not model_factory.carries_hidden_state(kind):
        msg = f"Variant {text!r} erases a memory, but a {kind} network has none."
        raise ValueError(msg)
    last, span = clock.count - 1, memory or clock.count  # an unlimited memory spans the whole case
    windows: list[RolloutWindow] = []
    begin = start = 0  # begin and end count by the schedule, start and stop on this case, which can end inside an entry
    for entry in match["schedule"].replace("end=", "").split(","):
        named, _, until = entry.partition(":")
        step = artifact_plan.evaluation_step(completed, float(named))
        if step.step_mode != "trained_step":
            msg = f"Variant {text!r} uses a step outside the trained steps {list(artifact_plan.trained_time_steps(completed))} h."
            raise ValueError(msg)
        stride = clock.stride(step.time_step_h)
        end = clock.stride(float(until)) if until else max(begin, last - last % stride)
        stop = start + max(0, min(end, last) - start) // stride * stride
        if end < begin or any(position % stride for position in (begin, end, memory)) or (start < last and start % stride):
            msg = (
                f"Variant {text!r} leaves the chain of its {named} h step on a case of {clock.extent_h:g} h: the hours it starts and stops "
                "taking that step must ascend and, like the memory length, be whole multiples of it."
            )
            raise ValueError(msg)
        for first, after in pairwise((start, *range(start - start % span + span, stop, span), stop)):
            if first < after:
                windows.append(RolloutWindow(step.time_step_h, first // stride, (after - first) // stride, fresh=first % span == 0))
        begin, start = end, stop
    if not windows:
        msg = f"A case of {clock.extent_h:g} h ends before one step of variant {text!r}."
        raise ValueError(msg)
    return tuple(windows)


def prepare_steps(context: inference.TransientInferenceContext, stored: StoredTransientCase, steps_h: Iterable[float]) -> _PreparedSteps:
    """Return one stored validation case prepared once on the zero-offset chain of each trained step."""
    prepared = {}
    for step in steps_h:
        case = rollout.assemble_transient_evaluation_case(stored, time_step_h=step, step_mode="trained_step", dataset_role="validation", metadata={})
        prepared[step] = rollout.prepare_transient_evaluation_case(context, case)
    return prepared


def _run_window(prepared: _PreparedSteps, window: RolloutWindow, state: torch.Tensor, hidden: object | None) -> inference.TransientRolloutResult:
    """Run one window from ``state`` and ``hidden``; the rollout's stop leaves its last state non-finite, as evidence or uncomputed (NaN)."""
    service = learning.inference.transient
    request = service.window_transient_prepared_request(prepared[window.step_h].request, origin=window.origin, length=window.calls, state=state)
    return service.rollout_prepared_transient_autonomous_diagnostic(request.context, request, initial_hidden=None if window.fresh else hidden)


def rollout_variant(prepared: _PreparedSteps, windows: Sequence[RolloutWindow]) -> rollout.FullAutonomousRollout:
    """
    Roll one case through ``windows``, each from the state the one before it reached, up to the first that ends non-finite.

    The result ends with that window; its timing sums calls and seconds and names the step of the first window.
    """
    initial = state = prepared[windows[0].step_h].reference_states[:, 0]
    hidden: object | None = None
    results: list[inference.TransientRolloutResult] = []
    for window in windows:
        results.append(_run_window(prepared, window, state, hidden))
        # A copy made outside inference mode is an ordinary tensor, which the next request can admit.
        state, hidden = results[-1].states[:, -1].clone(), results[-1].final_hidden
        if not state.isfinite().all():
            break
    states, scaled, decoded, available = (
        torch.cat([getattr(result, name) for result in results], dim=1)[0].cpu().numpy()
        for name in ("states", "scaled_deltas", "decoded_deltas", "prediction_available")
    )
    timings = [result.timing for result in results]
    timing = replace(timings[0], model_seconds=sum(part.model_seconds for part in timings), model_calls=sum(part.model_calls for part in timings))
    return rollout.FullAutonomousRollout(np.concatenate((initial.cpu().numpy(), states)), scaled, decoded, available, timing)


def _scaled_rmse(prediction: torch.Tensor, target: torch.Tensor, scales: np.ndarray) -> np.ndarray:
    """Return each state's root mean square difference over all rows and cells in Train scales."""
    metrics = learning.metrics.metrics
    sums = dict(zip(metrics.CASE_STATISTICS, metrics.field_statistics(prediction, target).sum(axis=0).T, strict=True))
    return np.sqrt(sums["squared_error"] / sums["count"]) / scales


def _step_doubling_difference(prepared: _PreparedSteps, scales: np.ndarray) -> float | None:
    """
    Return the difference of one 2 h step and two 1 h steps from the same state in Train scales, averaged over the four states.

    Both start at every second hour from the reference state there and from one hidden state, which the two 1 h steps
    carry on. The first branch that ends non-finite ends the case without a difference, as does a step that is not prepared.
    """
    fine_h, coarse_h = _DOUBLED_STEPS_H
    if not prepared.keys() >= {fine_h, coarse_h}:
        return None
    ends: dict[float, list[torch.Tensor]] = {fine_h: [], coarse_h: []}
    hidden: object | None = None
    for index in range(prepared[coarse_h].case.transition_count):
        state, shared = prepared[coarse_h].reference_states[:, index], hidden
        for window in (RolloutWindow(coarse_h, index, 1, fresh=False), RolloutWindow(fine_h, 2 * index, 2, fresh=False)):
            result = _run_window(prepared, window, state, shared)
            if not result.states[:, -1].isfinite().all():
                return None
            ends[window.step_h].append(result.states[:, -1])
            hidden = result.final_hidden  # the two 1 h steps run last
    return float(_scaled_rmse(torch.cat(ends[fine_h]), torch.cat(ends[coarse_h]), scales).mean())


def case_rows(
    context: inference.TransientInferenceContext,
    stored: StoredTransientCase,
    plans: Mapping[str, Sequence[RolloutWindow]],
    completion: Mapping[str, Any],
) -> Iterator[dict[str, Any]]:
    """
    Yield one table row per variant of one stored case.

    Parameters
    ----------
    context : TransientInferenceContext
        Loaded network of the run.
    stored : StoredTransientCase
        Stored case on the Evaluation grid.
    plans : Mapping[str, Sequence[RolloutWindow]]
        Windows of every named variant; the full hours all of them reach are the common hours every error is taken on.
    completion : Mapping[str, Any]
        The canonical completion of the case: target limit, target moisture and reference drying time.

    Yields
    ------
    dict[str, Any]
        Rows in variant order. A missing value is ``None``: an error of a variant with a non-finite value or without a
        common hour, and a drying time that is not reached or cannot be classified.

    """
    scales = np.array(list(contracts.output_scales(context.scaling, output_fields=STATE_ORDER).values()))
    steps = {window.step_h for windows in plans.values() for window in windows}
    steps.update(step for step in _DOUBLED_STEPS_H if step in context.trained_steps_h and stored.clock.chains(step))
    prepared = prepare_steps(context, stored, steps)
    reached = {
        label: np.concatenate([prepared[window.step_h].case.stored_positions[window.origin + 1 :][: window.calls] for window in windows])
        for label, windows in plans.items()
    }
    common_hours = np.arange(0, stored.clock.count, domain.time_axis.steps_in(1.0, stored.stored_interval_h, label="one hour"))
    for positions in reached.values():
        common_hours = np.intersect1d(common_hours, positions)
    # The difference is measured first, so the first variant's seconds do not carry the network's first calls.
    difference = _step_doubling_difference(prepared, scales)
    reference_time = completion["time_to_target_hours"]
    for label, windows in plans.items():
        result = rollout_variant(prepared, windows)
        times = stored.state_time[[0, *reached[label]]][: len(result.predicted)]
        validity = transient_validity.build_prediction_validity(
            scaled_model_outputs=result.scaled_deltas,
            decoded_physical_increments=result.decoded_deltas,
            reconstructed_states=result.predicted[1:],
            prediction_available=result.prediction_available,
            physical_times=times,
            mode="autonomous_full",
            origin_index=0,
        )
        drying_time = rollout.predicted_target_evidence(
            result.predicted,
            times,
            static=stored.static,
            scalars=stored.scalars,
            target_wet_basis=completion["target_moisture_wb"],
            target_fraction_limit=completion["target_wet_fraction_limit"],
            prediction_status=validity["status"],
        )["predicted_time_to_target"]
        errors = [None] * len(STATE_ORDER)
        if validity["status"] != validity_contract.NONFINITE and common_hours.size:
            predicted = result.predicted[1:][np.isin(reached[label], common_hours)]
            errors = _scaled_rmse(torch.from_numpy(predicted), torch.from_numpy(stored.states[common_hours]), scales).tolist()
        yield {
            "variant": label,
            "case_id": stored.package_case_id,
            "common_hours": common_hours.size,
            **{f"normalized_rmse_{name}": error for name, error in zip(STATE_ORDER, errors, strict=True)},
            "drying_time_h": drying_time,
            "reference_drying_time_h": reference_time,
            "drying_time_error_h": None if drying_time is None or reference_time is None else drying_time - reference_time,
            "physically_valid": validity["status"] == validity_contract.VALID,
            "invalid_since_h": None if validity["first_invalid"] is None else validity["first_invalid"]["physical_time"],
            "model_calls": result.timing.model_calls,
            "model_seconds": result.timing.model_seconds,
            "step_doubling_difference": difference,
        }


def build_rollout_variants(run_dir: Path | str, variants: Sequence[str], *, device_policy: str = "auto") -> tuple[Path, list[dict[str, Any]]]:
    """
    Roll the named variants of one completed transient run over its recorded validation cases and write their rows.

    Parameters
    ----------
    run_dir : pathlib.Path | str
        Completed transient run, whose Dataset lies below the current storage root.
    variants : Sequence[str]
        Variants in the notation of :func:`plan_variant`.
    device_policy : {"auto", "cuda", "cpu"}, optional
        Runtime device policy.

    Returns
    -------
    tuple[pathlib.Path, list[dict[str, Any]]]
        The JSON, whose name spells the variants, so only a call of the same variants replaces it, and its rows.

    Raises
    ------
    ValueError
        If a variant is malformed or the run or one of its validation cases cannot answer it.

    """
    variants = tuple(dict.fromkeys(variants))
    with experiments.run.evaluable_run_lease(run_dir) as completed:
        step = artifact_plan.default_evaluation_steps(completed)[0]  # the smallest trained step
        role = artifact_plan.artifact_plan_from_completed(completed, run_dir=run_dir, time_step_h=step.time_step_h).role("validation")
        _training, grid = artifact_transient.resolve_transient_artifact_spatial_representations(completed)
        storage_root = common.paths.get_storage_root().resolve()
        device = learning.device.resolve_device(device_policy, path="device_policy").device
        opened = artifact_transient.load_role_datasets(role, storage_root=storage_root, spatial_representation=grid, time_step_h=step.time_step_h)
        planned = []
        rows: list[dict[str, Any]] = []
        try:
            for spec in artifact_transient.case_materialization_specs(opened, evaluation_step=step):
                clock = domain.time_axis.RegularClock(spec.dataset.stored_interval_h, int(spec.case_record["stored_state_count"]))
                planned.append((spec, {text: plan_variant(completed, text, clock) for text in variants}))
            sources = artifact_plan.generation_case_sources(role, task=_TASK, storage_root=storage_root)
            context = learning.inference.transient.build_transient_inference_context(
                completed=completed, device=device, evaluation_spatial_shape=grid.represented_shape
            )
            for spec, plans in planned:
                stored, case_id = spec.dataset.read_stored_case(spec.package_case_id), spec.package_case_id
                canonical, _runtime = artifact_transient.canonical_case_evidence(
                    stored, package_case_id=case_id, case_record=spec.case_record, generation_sources=sources, spatial_representation=grid
                )
                rows += case_rows(context, stored, plans, canonical["completion"])
        finally:
            for dataset in opened:
                dataset.close()
        code = Path(__file__)
        document = {
            "run_name": completed["scientific_run_name"],
            "selected_checkpoint_sha256": completed["selected_checkpoint_sha256"],
            "analysis_sha256": contracts.analysis_producer(_TASK)["analysis_sha256"],
            "rollout_variants_sha256": common.serialization.python_implementation_sha256(code.parent, (code.name,)),
            "dataset": role.dataset_provenance(),
            "variants": list(variants),
            "rows": rows,
        }
        name = "__".join(variants).translate(str.maketrans(":,.", "-_p", "="))  # path-safe, and distinct for distinct variants
        path = common.paths.resolve_rollout_variants_dir(completed["run_dir"]) / f"{name}.json"
        return common.serialization.atomic_write_json(path, document), rows
