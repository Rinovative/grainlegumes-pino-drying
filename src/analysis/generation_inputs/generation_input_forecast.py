"""Forecast with the project's own solvers which planned drying cases finish within the horizon, and compare with COMSOL.

Responsibilities:
  - Solve every planned case of a transient Dataset plan up to the target or the horizon and write one row per case once per campaign digest
  - Count the rows per material and design kind and compare them by case with a Source or a built Dataset

Design principles:
  - Planner, inputs, initial state and target rule are those of Generation and the Dataset; the solver is what differs from COMSOL
  - Every worker process has one thread per numerical library; a refused or failed case is recorded and the others continue

This module does NOT:
  - Run COMSOL, publish inputs or write below the Generation or Dataset folders
"""

from __future__ import annotations

import json
import multiprocessing
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import pandas as pd

from src import common, datasets, domain, experiments, generation
from src.analysis import classical_solvers
from src.analysis.evaluation import evaluation_transient_artifact as sequence_artifact
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.domain.physics import domain_physics_transient_drying as physics

from . import generation_input_diagnostics as diagnostics

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_TASK: Final = "transient_drying"
_SETTING_NAME: Final = "accurate"
_KEY: Final = ("material", "design_kind", "case_id", "case_input_id", "finished", "reason")
_COLUMNS: Final = (*_KEY, "drying_time_h", "wet_fraction_end", "water_balance_gap", "seconds")
_SOLVED: Final = ("true", "false")  # the values of ``finished`` with a result; the others are "refused" and "failed"


def resolve_campaign(plan_path: Path | str) -> tuple[dict[str, Any], generation.cases.config.CampaignConfig]:
    """Return a transient Dataset plan and the Generation campaign that a run of it resolves."""
    plan = datasets.dataset_plan.load_dataset_plan(plan_path)
    if plan["task"] != _TASK:
        message = f"A drying forecast needs a {_TASK} Dataset plan, got {plan['task']!r}."
        raise ValueError(message)
    return plan, generation.cases.config.load_campaign_config(plan_path, authored_value=datasets.dataset_plan.authored_campaign(plan))


def _solve(record: diagnostics.GenerationInputDiagnostics, science: Mapping[str, Any]) -> dict[str, Any]:
    """Return the result columns of one case from its input diagnostics: airflow, then drying to the target or the horizon."""
    fields, scalars, schedule = record.fields, record.scalars, cast("np.ndarray", record.schedule)
    x, y = fields["x"][0], fields["y"][:, 0]
    permeability = (fields["Kxx"], fields["Kxy"], fields["Kyy"])
    pressure, u, v = classical_solvers.flow.solve_flow(classical_solvers.flow.FlowProblem(x, y, *permeability, fields["p_in_bc"][0]))
    air = {"p": pressure, "u": u, "v": v}
    grain = {name: scalars[name] for name in sequence_artifact.SCALAR_ORDER}
    initial = np.stack([np.full_like(fields["phi_eq"], scalars["T_init"]), fields["phi_eq"], fields["w_gr0"], fields["w_gr0"]])
    inlet = domain.time_axis.PiecewiseLinearSchedule(schedule[:, 0], schedule[:, 1:])
    bed = {**air, "eps_bed": fields["eps_bed"], "rho_bu_dry": fields["rho_bu_dry"]}
    fixed = physics.drying_fixed_values(science["scientific_fixed_values"])
    problem = classical_solvers.drying.DryingProblem(x, y, bed, grain, scalars["T_amb"], inlet, fixed, initial)
    setting = classical_solvers.drying.SETTINGS[_SETTING_NAME]
    solver = classical_solvers.drying.VolumeSolver(problem, stride=setting["stride"])
    static = np.stack([{**fields, **air}[name] for name in sequence_artifact.STATIC_ORDER])
    values, target = np.array(list(grain.values())), scalars["X_target_wb"]
    limit, clock = science["scientific_fixed_values"]["f_wet_dm_max"], science["time"]

    def wet_fraction(state: np.ndarray) -> float:
        return float(rollout.wet_fraction_series(state[None], static=static, scalars=values, target_wet_basis=target)[0])

    # The target is judged at the Dataset's output times, as the first crossing on them.
    every = domain.time_axis.steps_in(clock["interval"], setting["step_h"], label="output interval")
    begin = state = solver.start()
    times, wet, boundary = [0.0], [wet_fraction(initial.astype(np.float32))], np.zeros(2)
    for number, (state, passed) in enumerate(solver.run(begin, end_h=clock["stop"], step_h=setting["step_h"]), start=1):
        boundary += passed
        if number % every:
            continue
        full = solver.fine(state)
        if not np.isfinite(full).all():
            message = "The solver returned non-finite values."
            raise ValueError(message)
        times.append(number * setting["step_h"])
        wet.append(wet_fraction(full))
        if wet[-1] <= limit:
            break
    hours, reached = domain.time_axis.first_crossing(times, wet, limit)
    lost = solver.water(begin) - solver.water(state)
    # The water-balance gap is the measure of ``classical_solvers.drying.solve_drying``, up to the end of this solve.
    gap = float(abs(boundary[1] - boundary[0] - lost) / abs(lost)) if lost else None
    return {"finished": "true" if reached else "false", "drying_time_h": hours, "wet_fraction_end": wet[-1], "water_balance_gap": gap}


def _forecast_case(batch: generation.cases.config.GenerationConfig, case_index: int) -> dict[str, Any]:
    """Return the row of one planned case; its input bundle lives only as long as it is read."""
    began = perf_counter()
    row: dict[str, Any] = dict.fromkeys(_COLUMNS)
    row |= {"material": batch.material_family, "design_kind": batch.sampling_regime, "case_id": batch.case_id(case_index)}
    try:
        with tempfile.TemporaryDirectory(prefix="drying-forecast-") as folder:
            bundle = generation.cases.case.generate_case_input_bundle(batch, case_index, Path(folder) / row["case_id"])
            purpose = str(batch.scientific_values["campaign_purpose"])
            admitted = generation.cases.admission.admit_input_case(
                bundle.directory,
                source_id="input-forecast",
                label=bundle.case_id,
                batch_storage_name=batch.batch_storage_name,
                campaign_purpose=purpose,
            )
            record = diagnostics.build_case_diagnostics(admitted)
        row["case_input_id"] = bundle.case_input_id
        row |= _solve(record, batch.scientific_values)
    except generation.cases.case.TwinInputsRefusedError as error:
        row |= {"finished": "refused", "reason": str(error)}
    except Exception as error:  # noqa: BLE001 -- a case that fails is recorded with its reason and the others continue
        row |= {"finished": "failed", "reason": f"{type(error).__name__}: {error}"}
    return row | {"seconds": round(perf_counter() - began, 2)}


def solve_cases(cases: Sequence[tuple[generation.cases.config.GenerationConfig, int]], *, workers: int, commit: str) -> list[dict[str, Any]]:
    """Return one row per case, given as batch and case index, in their order; ``workers`` processes use one core each."""
    context = multiprocessing.get_context("spawn")  # a fresh process loads BLAS and OpenMP under the thread count set here
    recorded = {generation.contracts.source.GIT_COMMIT_ENVIRONMENT_VARIABLE: commit}  # generated inputs record it
    with classical_solvers.workers.worker_environment(1, **recorded), ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return list(pool.map(_forecast_case, *zip(*cases, strict=True)))


def count_cases(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Count the rows per material and design kind, then per material; the unfinished share is that of the solved cases."""
    groups: dict[tuple[str, str], Counter[str]] = {}
    for row in rows:
        for kind in (row["design_kind"], "all"):
            groups.setdefault((row["material"], kind), Counter())[row["finished"]] += 1
    materials = list(dict.fromkeys(material for material, _kind in groups))
    table = []
    for (material, kind), counts in sorted(groups.items(), key=lambda item: (materials.index(item[0][0]), item[0][1] == "all")):
        solved = counts["true"] + counts["false"]
        share = counts["false"] / solved if solved else None
        row = {"material": material, "design_kind": kind, "planned": counts.total(), "refused": counts["refused"], "failed": counts["failed"]}
        table.append(row | {"unfinished": counts["false"], "unfinished_share": share})
    return table


def _comsol_result(storage: Path, relative: str | None) -> dict[str, Any]:
    """Return COMSOL's target evidence of one case from its retained status; both values are ``None`` without a result."""
    missing = {"finished": None, "drying_time_h": None}
    if relative is None:
        return missing
    path = common.paths.resolve_generation_result_evidence_directory((storage / relative).parent) / "status.json"
    status = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if status.get("target_reached") is None:
        return missing
    if not status["target_reached"]:
        return {"finished": "false", "drying_time_h": None}
    # The stop lies ``stop_offset_hours`` after the first crossing, the time to target of the Dataset.
    return {"finished": "true", "drying_time_h": status["t_stop_exact"] - status["case_qa"]["values"]["stop_offset_hours"]}


def read_comsol_cases(path: Path | str) -> dict[tuple[str, str], dict[str, Any]]:
    """Return the input identity and target evidence of every case of a built Dataset or a Source, by material and case ID."""
    folder = Path(path).resolve()
    entries: Sequence[Mapping[str, Any]]
    if (folder / common.paths.DATASET_MANIFEST_FILENAME).is_file():
        manifest = datasets.packages.manifest.read_dataset_manifest(folder, task=_TASK, dataset_id=folder.name)
        storage = common.paths.storage_root_for_datasets_root(folder.parents[1])
        entries = [entry["source"] for entry in manifest["source_case_identities"]]
    else:
        storage = folder.parents[2]
        entries = generation.publication.catalog.list_campaign_cases(_TASK, folder.name, storage_root=storage)
    return {
        (entry["material_family"], entry["case_id"]): {
            "case_input_id": entry["case_input_id"],
            **_comsol_result(storage, entry["case_hdf5_relative"]),
        }
        for entry in entries
    }


def compare_cases(
    rows: Sequence[Mapping[str, Any]], comsol: Mapping[tuple[str, str], Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Join a forecast with COMSOL's results by material and case ID.

    Returns
    -------
    tuple[list[dict[str, Any]], list[dict[str, Any]]]
        Every case that is not compared or disagrees, with its ``issue``; and per material the median and largest absolute
        difference of the drying time over the cases that both finish.

    """
    forecast = {(row["material"], row["case_id"]): row for row in rows}
    listed: list[dict[str, Any]] = []
    gaps: dict[str, list[float]] = {}
    for key in sorted({*forecast, *comsol}):
        ours, theirs = forecast.get(key, {"finished": None}), comsol.get(key, {"finished": None})
        if ours["finished"] not in _SOLVED:
            issue = "no forecast"
        elif theirs["finished"] is None:
            issue = "no COMSOL result"
        elif ours["case_input_id"] != theirs["case_input_id"]:
            issue = "different inputs"
        elif ours["finished"] != theirs["finished"]:
            issue = "disagree"
        else:
            if ours["finished"] == "true":
                gaps.setdefault(key[0], []).append(abs(ours["drying_time_h"] - theirs["drying_time_h"]))
            continue
        # A disagreement is tolerable only when the side that finishes does so in the last hour, so the times stand beside it.
        sides = {"forecast_finished": ours["finished"], "comsol_finished": theirs["finished"]}
        sides |= {"forecast_h": ours.get("drying_time_h"), "comsol_h": theirs.get("drying_time_h")}
        listed.append({"material": key[0], "case_id": key[1], "issue": issue, **sides})
    times = [
        {"material": material, "both_finished": len(values), "median_difference_h": float(np.median(values)), "largest_difference_h": max(values)}
        for material, values in gaps.items()
    ]
    return listed, times


def forecast_plan(plan_path: Path | str, *, workers: int, compare: Path | str | None = None) -> dict[str, Any]:
    """
    Forecast every planned case of a transient Dataset plan and, on request, compare it with COMSOL.

    Parameters
    ----------
    plan_path : Path | str
        Dataset plan YAML.
    workers : int
        Number of solver processes.
    compare : Path | str | None, optional
        Folder of a built Dataset or of a Source of the plan. An existing forecast of the plan is then read, not solved again.

    Returns
    -------
    dict[str, Any]
        ``directory`` of the forecast below the experiments root, its ``counts``, and the ``listed`` cases and drying
        ``times`` of :func:`compare_cases`, ``None`` without ``compare``.

    Raises
    ------
    FileExistsError
        If the plan's campaign digest already has a forecast and no comparison is requested.

    """
    plan, campaign = resolve_campaign(plan_path)
    run = common.paths.get_experiments_root() / _TASK / plan["name"]
    directory = common.paths.resolve_analysis_root(run) / "forecast" / campaign.campaign_digest[:12]
    if directory.exists():
        if compare is None:
            message = f"This plan digest already has a forecast, which is never replaced: {directory}"
            raise FileExistsError(message)
        texts = dict.fromkeys(("case_id", "case_input_id", "finished"), str)
        rows = cast("list[dict[str, Any]]", pd.read_csv(directory / "forecast.csv", dtype=texts).to_dict("records"))
    else:
        code = experiments.identity.source_repository_evidence()
        # A launcher that runs from a frozen source tree without Git has already named the commit.
        named = os.environ.get(generation.contracts.source.GIT_COMMIT_ENVIRONMENT_VARIABLE)
        commit = generation.contracts.source.validate_git_commit(named or code["commit"])
        cases = [(batch, case_index) for batch in campaign.batches for case_index in batch.case_indices]
        rows = solve_cases(cases, workers=workers, commit=commit)
        directory.mkdir(parents=True)
        common.serialization.atomic_write_bytes(directory / "forecast.csv", pd.DataFrame(rows, columns=_COLUMNS).to_csv(index=False).encode())
        record = {
            "plan": plan["name"],
            "campaign_digest": campaign.campaign_digest,
            "solver": {"setting": _SETTING_NAME, **classical_solvers.drying.SETTINGS[_SETTING_NAME]},
            "code": {"commit": commit, "dirty": code["dirty"]},
            "counts": count_cases(rows),
        }
        common.serialization.atomic_write_json(directory / "forecast.json", record)
    listed, times = (None, None) if compare is None else compare_cases(rows, read_comsol_cases(compare))
    return {"directory": directory, "counts": count_cases(rows), "listed": listed, "times": times}
