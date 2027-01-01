"""Write a small synthetic storage root that holds a finished run of every kind the overview notebook shows.

Responsibilities:
  - Write runs of both tracks with resolved configs, summaries and run scores: seeds that chose and that compare, short and full trainings,
    single changed parts, training subsets, checks, pairs with flow networks and held-out roles
  - Write studies with their trials, a chain timing and heating plans with their verdict

Design principles:
  - Configs come from the production resolver and scores from the production writer; files of long computations are plain JSON
  - Errors and times follow simple rules of size, step and training length, so every table has a plausible order

This module does NOT:
  - Write checkpoints, artifacts or Datasets, or train anything
"""

from __future__ import annotations

import zlib
from itertools import product
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd

from src import common, experiments, learning
from src.analysis.evaluation import evaluation_scores as scores
from src.experiments.config import experiments_config_naming as config_naming
from src.experiments.tuning import experiments_tuning_space as spaces
from src.experiments.tuning import experiments_tuning_study as studies

from . import configs

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

FLOW: Final = "steady_flow"
DRYING: Final = "transient_drying"
DATASET: Final = "demo_drying"
ADA: Final = "NVIDIA RTX 6000 Ada Generation"
FULL: Final = 640_000
SHORT: Final = 80_000
_SEEDS: Final = spaces.load_search_space(FLOW).seeds  # both tracks have the same ones
SEEDS: Final = _SEEDS["comparison"]
CHOOSING: Final = _SEEDS["choosing"][0]  # of the full trainings that chose
_TRIAL, *_, _PILOT = _SEEDS["pilot"]  # of every trial, and one that neither chooses nor compares
MATERIALS: Final = ("lentil", "chickpea", "kidney_bean")
_CASES: Final = 4  # per material
_TRAIN_CASES: Final = 256  # per material
_ERROR: Final = {"fno": 1.25, "uno": 1.0, "rno": 1.1, "urno": 0.9}  # points relative to the U-NO's
_TRACK_ERROR: Final = {FLOW: 0.055, DRYING: 0.30}
_EXPECTED: Final = 0.8  # error after a whole training over that of a trial
_SAME_NETWORK: Final = {3: 3.9e-4, 5: 3.92e-4}  # trials of the network of ``authored``; the rate of the second one alone differs


def _noise(*names: object) -> np.random.Generator:
    """Return a generator that depends on the names alone."""
    return np.random.default_rng(zlib.crc32(repr(names).encode()))


def authored(task: str, kind: str, *, seed: int = SEEDS[0], length: int = FULL, physics: bool = False, **sizes: Any) -> dict[str, Any]:
    """Return an authored request of either track with a network of ordinary size, a drying run without a rollout part."""
    if task == FLOW:
        config = configs.direct_config(model_kind=kind, physics_enabled=physics)
        config["run"]["seed"] = seed
    else:
        config = configs.transient_config(model_kind=kind, seed=seed)
        config["training"]["normal_share"] = 1.0
        config["data"]["time_steps_h"] = [1.0, 2.0, 4.0]
        if kind in {"rno", "urno"}:  # the memory window must hold two of the longest steps
            config["temporal"]["sampling"] = {"mode": "trajectory", "rollout_length_h": 24.0}
        if physics:
            config["loss"]["physics"] = configs.transient_physics()
    shape = {"halvings": 2, "middle_layers": 3, "end_layers": False, "modes_x": 64, "modes_y": 64}
    size = shape if kind in {"uno", "urno"} else {"n_layers": 3, "n_modes": [64, 80]}
    config["model"]["params"] |= {"hidden_channels": 32} | size | sizes
    config["data"]["mirror"] = True
    config["training"]["length"] = length
    config["optimizer"]["lr"] = 3.9e-4
    return config


def resolved(raw: dict[str, Any], family: str, **data: Any) -> dict[str, Any]:
    """Resolve a request with other values in its ``data`` section, as a config of the given family."""
    raw["data"] |= data
    source = config_naming.ConfigSource(raw["task"], family, configs.source_for(raw).name)
    return configs.config_loader.resolve_config(raw, source=source)


def score_error(config: Mapping[str, Any], *, step_h: float | None) -> float:
    """Return the error in points that the rules of this fixture give a network."""
    params, kind, data = config["model"]["params"], config["model"]["kind"], config["data"]
    error = _TRACK_ERROR[config["task"]] * _ERROR[kind] * (32 / params["hidden_channels"]) ** 0.4
    error *= (FULL / config["training"]["length"]) ** 0.3 * (0.9 if config["loss"]["physics"]["enabled"] else 1.0)
    error *= ((data["train_subset"] or _TRAIN_CASES) / _TRAIN_CASES) ** -0.35
    error *= 1.0 + 0.04 * ((step_h or 1.0) - 1.0) + (0.0 if data["mirror"] else 0.15) + (0.02 if data["coarse_shares"] else 0.0)
    error *= 1.0 + abs(np.log(config["optimizer"]["lr"] / 3.9e-4)) * 0.4
    return float(error * _noise(f"{error:.6g}", config["run"]["seed"], step_h).lognormal(0.0, 0.06))  # no other setting of a config moves it


def score_seconds(config: Mapping[str, Any], *, step_h: float | None, stride: int | None = None) -> float:
    """Return the seconds per case that the rules of this fixture give a network, on another grid by its number of points."""
    params = config["model"]["params"]
    layers = params["n_layers"] if "n_layers" in params else 2 * params["halvings"] + params["middle_layers"]
    seconds = 0.004 * (params["hidden_channels"] / 32) ** 1.2 * layers / 5 / (stride or 1) ** 2
    return seconds if step_h is None else 100.0 * seconds / step_h


def write_run(root: Path, config: Mapping[str, Any], *, status: str = "completed") -> Path:
    """Write the config and the summary of one run in its declared directory."""
    run_dir = common.paths.resolve_config_run_dir(config, output_root=root)
    run_dir.mkdir(parents=True)
    experiments.config.loader.save_yaml(dict(config), run_dir / common.paths.RUN_CONFIG_FILENAME)
    params, steady = config["model"]["params"], config["task"] == FLOW
    seconds = 0.03 * config["training"]["length"] * params["hidden_channels"] / 32 * (0.1 if steady else 1.0)
    budget = learning.training.budget.TrainingBudget(unit="units" if steady else "supervised_transitions", total=config["training"]["length"])
    summary = {
        "task": config["task"],
        "run_name": config["run"]["name"],
        "status": status,
        "model_kind": config["model"]["kind"],
        "model_parameter_counts": {"trainable": 2_000 * params["hidden_channels"] ** 2},
        "terminal_budget": {**budget.state_dict(), "train_seconds": seconds},
        "training_units": {"train_cases": len(MATERIALS) * (config["data"]["train_subset"] or _TRAIN_CASES)},
        "runtime_sessions": [{"device_type": "cuda", "cuda_device_name": "NVIDIA RTX A6000"}],
        "runtime_device": {"device_type": "cuda"},
        "elapsed_seconds": 1.1 * seconds,
    }
    common.serialization.atomic_write_json(run_dir / common.paths.RUN_SUMMARY_FILENAME, summary)
    return run_dir


def _courses(name: str, error: float, invalid: int = 0) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Return the rows and hourly errors of all cases, the largest final error being ``error`` points; the first ``invalid`` have no wet end."""
    rows, hourly, generator = [], {}, _noise(name, "cases")
    finals = generator.uniform(0.2, 0.9, len(MATERIALS) * _CASES)
    finals *= error / finals.max()
    for position, final in enumerate(finals):
        material, hours = MATERIALS[position % len(MATERIALS)], np.arange(40 + 9 * position)
        truth = 14.0 + 8.0 * np.exp(-hours / 30.0)
        wet_end = truth + final * np.sin(0.5 * np.pi * hours / hours[-1]) ** 0.5
        reference = scores.Course(tuple(hours.tolist()), tuple(truth.tolist()), float(hours[-1]))
        ends = (None,) * len(hours) if position < invalid else tuple(wet_end.tolist())
        predicted = scores.Course(tuple(hours.tolist()), ends, float(hours[-1]) + final)
        case_id = f"{material}__case_{position:04d}"
        row, hourly[case_id] = scores.score_case(predicted, reference)
        rows.append({"case_id": case_id, "material": material, **row})
    return pd.DataFrame(rows), hourly


def write_score(
    run_dir: Path,
    config: Mapping[str, Any],
    *,
    step_h: float | None = None,
    role: str = "validation",
    checks: tuple[str, ...] = (),
    flow_config: Mapping[str, Any] | None = None,
    factor: float = 1.0,
    dataset: str = DATASET,
    invalid: int = 0,
    stride: int | None = None,
    flow_stride: int | None = None,
    gpu: str | None = ADA,
    pace: float = 1.0,
) -> Path:
    """Write one score of a run as the score command does, with ``pace`` times the seconds per case of the scored network alone."""
    if config["task"] == DRYING and step_h is None:
        step_h = min(config["data"]["time_steps_h"])
    if flow_config is not None:
        checks = (*checks, f"flow-{learning.training.checkpoint.config_digest(flow_config)[:12]}")
    checks += tuple(f"{name}-{value}" for name, value in (("stride", stride), ("flow-stride", flow_stride)) if value is not None)
    cases, hourly = _courses(f"{config['run']['name']}{role}{checks}", factor * score_error(config, step_h=step_h), invalid)
    if "solver" in checks:
        own, _errors = _courses(f"{role}solver", 0.12)
        cases = cases.join(own.drop(columns=["case_id", "material"]).add_prefix("solver_"))
    stem = "__".join((dataset, role, *([] if step_h in {None, 1.0} else [f"step-{step_h:g}"]), *checks))
    identity = {"run_name": config["run"]["name"], "role": role, "step_h": step_h, "checks": list(checks)}
    if flow_config is not None:
        digest = learning.training.checkpoint.config_digest(flow_config)
        identity["flow_run"] = {"scientific_run_name": flow_config["run"]["name"], "effective_config_digest": digest}
    path = common.paths.resolve_scores_dir(run_dir) / f"{stem}.json"
    speed = {"prediction_seconds": gpu and pace * score_seconds(config, step_h=step_h, stride=stride), "gpu": gpu}
    scores.write_run_score(path, {"identity": identity, "run": {"seed": config["run"]["seed"], **speed}}, cases, hourly)
    return path


def _train(root: Path, config: Mapping[str, Any], *, every_step: bool = False, coarse_factor: float = 1.0) -> Path:
    """
    Write a run with its validation scores, on request one per trained step, the one at 4 h with ``coarse_factor`` times its error.

    A full training at a seed of the comparison also has the score on the second half of the validation at its largest scored step, one on
    fewer cases, which may predict best at another, at each.
    """
    run_dir, steps = write_run(root, config), config["data"]["time_steps_h"] if every_step else [None]
    for step_h in steps:
        write_score(run_dir, config, step_h=step_h, factor=coarse_factor if step_h == 4.0 else 1.0)
    if config["run"]["seed"] in SEEDS and config["training"]["length"] == FULL:
        for step_h in steps if config["data"]["train_subset"] else steps[-1:]:
            write_score(run_dir, config, step_h=step_h, role="confirmation", factor=coarse_factor)
    return run_dir


def write_study(root: Path, task: str, kind: str, *, physics: bool = False, trials: int = 8) -> Path:
    """
    Write a study as its producer does: every trial with all its scored combinations of grid and step, whose error grows with the stride.

    It holds the network of :func:`authored` twice (``_SAME_NETWORK``), a first trial without a finite error and a failed last one. The first
    three are common start trials, of which the second trained on coarser grids alone. A whole training is expected to have 0.8 of the error.
    """
    folder, records, limit = root, [], 1.8 * _TRACK_ERROR[task] * 1.2
    for number in range(trials):
        draw, same = _noise(kind, number), number in _SAME_NETWORK  # both studies of an architecture share their start trials
        lr = _SAME_NETWORK[number] if same else float(10 ** draw.uniform(-4, -2.5))
        width = 32 if same else int(draw.choice([16, 24, 32, 48]))
        middle = 3 if same else int(draw.choice([1, 3]))
        raw = authored(task, kind, seed=_TRIAL, length=SHORT, physics=physics, hidden_channels=width, middle_layers=middle)
        raw["optimizer"]["lr"] = lr
        raw["data"]["coarse_shares"] = {"stride_2": 0.6, "stride_5": 0.4} if number == 1 else None
        params = {"width": width, "middle_layers": middle, "lr": lr}
        source = config_naming.ConfigSource(task, "optuna", f"{kind}{'_physics' if physics else ''}_part-1_share-1-8")
        config = configs.config_loader.resolve_config(raw, source=source, trial=number)
        folder = write_run(root, config).parent.parent
        record: dict[str, Any] = {"number": number, "status": "scored", "value": 0.1, "best_objective_so_far": 0.1, "start": number < 3}
        record |= {"params": params, "run_name": config["run"]["name"], "predictions": []}
        if number in {0, trials - 1}:
            record |= {"status": "failed" if number else "no_finite_error", "value": None}
        else:
            for stride, step_h in product((1, 2, 5), [None] if task == FLOW else [1.0, 2.0, 4.0]):
                error, seconds = 1.6 ** (stride - 1) * score_error(config, step_h=step_h), score_seconds(config, step_h=step_h, stride=stride)
                errors = {"mean_error": 0.4 * error, "final_q95": error, "full_error": _EXPECTED * error}
                times = {"seconds": seconds, "two_core_seconds": 30.0 * seconds, "gpu": "RTX 6000 Ada"}
                record["predictions"].append({"stride": stride, "step_h": step_h, **errors, **times})
            judged = studies.verdict(record["predictions"], limit)
            assert judged is not None
            record["chosen"] = judged[-1]
        records.append(record)
    counts = {"scored": trials - 2, "no_finite_error": 1, "failed": 1}
    ranges = {"width": [16, 48, 8, False], "middle_layers": [1, 3], "lr": [1e-4, 10**-2.5, None, True]}
    datasets = {config["data"]["train_dataset"]: "digest"}
    identity = {"architecture": kind, "physics_loss": physics, "ranges": ranges, "judgement": {"measure": "final_q95"}, "datasets": datasets}
    payload = {"study_name": folder.name, "error_limit_points": limit, "identity": identity, "trials": records, "trial_counts": counts}
    path = folder / "study_summary.json"
    common.serialization.atomic_write_json(path, payload)
    return path


def _search(root: Path, task: str, *, physics: bool = False) -> tuple[dict[str, Any], Path]:
    """Write a study of the U-NO and full trainings of the network of :func:`authored` with a seed of the pilot and with one that chose, returned."""
    write_study(root, task, "uno", physics=physics)
    pilot, chose = (configs.resolve(authored(task, "uno", seed=seed, physics=physics)) for seed in (_PILOT, CHOOSING))
    _train(root, pilot)
    return chose, _train(root, chose)


def write_timing(
    run_dir: Path,
    method: str,
    points: Mapping[str, tuple[str, Sequence[float | None], float]],
    *,
    pair: Sequence[Mapping[str, Any]],
    resource: str = "two_cores",
    role: str = "id_test",
    gpu: str = ADA,
    node: tuple[int, str] = (32, "processor A"),
) -> Path:
    """Write a chain timing of a flow and a drying config, whose ``points`` give method, seconds of every case (or None) and error by setting."""
    listed = []
    for setting, (name, seconds, error) in points.items():
        spent = [value for value in seconds if value]  # of three repetitions, the last of which takes ten times as long
        cases = [{"case_id": f"case_{place}", "seconds": [value, value, 10.0 * value] if value else []} for place, value in enumerate(seconds)]
        listed.append({"method": name, "setting": setting, "seconds_per_case": sum(spent) / len(spent) if spent else None, "cases": cases})
        listed[-1]["values"] = {"final_q95": error, "share_within": 1.0 if error <= scores.LIMIT_POINTS else 0.7, "invalid_cases": 0}
    networks = method == "networks"
    identity = {"method": method, "role": role, "resource": resource, "cases": role, **_run_identities(pair)}
    identity |= {} if networks else {"flow_run": None}
    identity |= {"setting": {"step_h": 4.0, "stride": None, "flow_stride": None} if networks else [], "gpu": gpu if resource == "gpu" else None}
    identity |= {"cpu_model": None if method == "comsol" else node[1], "code": "c"}
    upfront = {"generation_core_hours": 3200.0, "training_card_hours": 60.0} if networks else None
    record = {"identity": identity, "hardware": {"cores": node[0] if resource == "node" else 2}, "upfront": upfront, "points": listed}
    name = "__".join(map(str, (DATASET, role, method, resource, *node, gpu)))
    return common.serialization.atomic_write_json(common.paths.resolve_analysis_root(run_dir) / "tempo" / f"{name}.json", record)


def _run_identities(pair: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """Return how a timing and a set of plans name the runs of a flow and a drying config."""
    digests = (learning.training.checkpoint.config_digest(config) for config in pair)
    return {name: {"effective_config_digest": digest} for name, digest in zip(("flow_run", "drying_run"), digests, strict=True)}


def write_heating(
    run_dir: Path, *, pair: Sequence[Mapping[str, Any]], key: str = "0123456789ab", weather: str = "so_far", role: str = "id_test"
) -> Path:
    """Write a pair's plans of 32 loads and COMSOL's verdict on them, in which one plan breaks a limit; return the verdict's path."""
    draw, loads, savings = _noise(key), [], {}
    factors = {"network": 0.80, "solver": 0.77, "constant_10K": 1.12, "fixed": 1.0}
    for position in range(32):
        deadline, base = (96.0, 120.0, 144.0, 168.0)[position % 4], draw.uniform(300, 500)
        methods: dict[str, dict[str, Any]] = {}
        for method, factor in factors.items():
            energy = base * factor * draw.normal(1.0, 0.05) * (1.0 if method == "fixed" else 1.1 - deadline / 1200)
            methods[method] = {"time_h": deadline - 5, "energy_kwh": energy, "mould_share": 0.4, "variant": method}
            methods[method]["meets_limits"] = not (method == "network" and position == 7)
        load = {"case_id": f"case_{position}", "material": MATERIALS[position % 3], "deadline_h": deadline, "feasible": position != 5}
        loads.append(load | {"methods": methods})
    for own, other in (("network", "fixed"), ("network", "constant_10K"), ("solver", "fixed"), ("solver", "constant_10K"), ("network", "solver")):
        savings[f"{own}_against_{other}"] = by_deadline = {}
        for name in ("all", 96, 120, 144, 168):
            runs = [load["methods"] for load in loads if load["feasible"] and name in {"all", load["deadline_h"]}]
            ratios = [run[own if run[own]["meets_limits"] else "constant_10K"]["energy_kwh"] / run[other]["energy_kwh"] for run in runs]
            values = 1.0 - np.array(ratios)
            error = values.std(ddof=1) / len(values) ** 0.5
            numbers = {"mean": values.mean(), "low": values.mean() - 2.0 * error, "high": values.mean() + 2.0 * error, "standard_error": error}
            by_deadline[str(name)] = {name: float(value) for name, value in numbers.items()} | {"loads": len(values)}
    folder = common.paths.resolve_heating_plans_dir(run_dir)
    settings = {"interval_h": 24, "drafts": 1000, "reserve": {"network": 0.1, "solver": 0.05}, "weather": weather, "step_h": 4.0}
    plans = {"identity": _run_identities(pair), "role": role, "settings": settings, "seconds": {"network": 340.0, "solver": 88_000.0}, "loads": loads}
    common.serialization.atomic_write_json(folder / f"plans-{key}.json", plans | {"hardware": {"network": ADA, "solver_processes": 32}})
    violated = {"network": 1, "solver": 0, "constant_10K": 0, "fixed": 0}
    verdict = {"loads": loads, "savings": savings, "share_of_solver": 0.67, "violated": violated, "feasible": 31}
    verdict |= {} if role == "material_ood" else {"outcome": "saves"}
    return common.serialization.atomic_write_json(folder / f"plans-{key}__verdict.json", verdict)


def write_storage(storage_root: Path) -> Path:
    """Write the whole storage root and return its experiments root."""
    root = storage_root / "03_experiments"
    winners: dict[tuple[str, str, bool], list[tuple[dict[str, Any], Path]]] = {}
    kinds: dict[str, tuple[tuple[str, bool], ...]] = {FLOW: (("fno", False), ("uno", False), ("fno", True), ("uno", True))}
    kinds[DRYING] = (*kinds[FLOW][:2], ("rno", False), ("urno", False), ("uno", True), ("urno", True))
    for task, families in kinds.items():
        for kind, physics in families:
            for seed in SEEDS:
                config = configs.resolve(authored(task, kind, seed=seed, physics=physics))
                winners.setdefault((task, kind, physics), []).append((config, _train(root, config, every_step=task == DRYING)))
            _train(root, configs.resolve(authored(task, kind, length=SHORT, physics=physics)))
            if (task, kind, physics) == (FLOW, "uno", False):
                for width in (16, 48):  # two further networks at both lengths
                    for length in (SHORT, FULL):
                        _train(root, configs.resolve(authored(task, kind, length=length, hidden_channels=width)))
    parts = {"unmirrored": ("mirror", False), "one_step": ("time_steps_h", [1.0]), "grids": ("coarse_shares", {"stride_2": 0.5, "stride_5": 0.2})}
    for family, (name, value) in parts.items():
        for seed in SEEDS:  # the networks trained on several grids miss the limit at the step the others predict best with
            config = resolved(authored(DRYING, "uno", seed=seed), family, **{name: value})
            _train(root, config, every_step=True, coarse_factor=1.7 if family == "grids" else 1.0)
    for physics in (False, True):
        for subset in (32, 128):
            for seed in SEEDS[:2]:
                _train(root, resolved(authored(DRYING, "uno", seed=seed, physics=physics), f"cases_{subset}", train_subset=subset), every_step=True)
    (flow_chose, _run_dir), (drying_chose, run_dir) = _search(root, FLOW), _search(root, DRYING)
    write_heating(run_dir, pair=(flow_chose, drying_chose), key="cccccccccccc")
    _search(root, DRYING, physics=True)
    for config, run_dir in winners[DRYING, "rno", False]:
        for hours, factor in ((4, 1.6), (16, 1.05)):
            write_score(run_dir, config, step_h=4.0, role="confirmation", checks=(f"reset-{hours}",), factor=factor)
    plain = winners[DRYING, "uno", False]
    for (config, run_dir), stride in zip([*plain, plain[0]], (*[2] * len(plain), 5), strict=True):  # every seed on every 2nd node, one on every 5th
        write_score(run_dir, config, step_h=4.0, stride=stride, factor=1.7)
    for (task, kind, physics), runs in winners.items():
        for (place, (config, run_dir)), flow in ((run, key) for run in enumerate(runs) for key in winners if (task, key[0]) == (DRYING, FLOW)):
            # RNO meets PI-FNO only with another seed; U-NO misses the limit with FNO at the step it predicts best with, but not at 1 h.
            crossed, slow = ((kind, physics, *flow[1:]) == pair for pair in (("rno", False, "fno", True), ("uno", False, "fno", False)))
            flow_config, _path = winners[flow][(place + crossed) % len(runs)]
            factor = 1.0 + 3.0 * score_error(flow_config, step_h=None)
            pair: dict[str, Any] = {"role": "confirmation", "flow_config": flow_config}
            write_score(run_dir, config, step_h=4.0, **pair, factor=2.0 * factor if slow else factor)
            if slow:
                write_score(run_dir, config, step_h=1.0, **pair, factor=factor)
        if (kind, physics) == ("uno", True):
            for role, factor in (("id_test", 1.0), ("material_ood", 2.4)):
                write_score(runs[0][1], runs[0][0], role=role, checks=("solver",), factor=factor)
    best = winners[DRYING, "uno", True][0][1]
    chain = "PI-U-NO + PI-U-NO"
    own: dict[str, Any] = {"pair": (winners[FLOW, "uno", True][0][0], winners[DRYING, "uno", True][0][0])}
    write_timing(best, "networks", {"4 h, batch 1": (chain, [0.31], 0.36), "4 h, batch 32": (chain, [0.04], 0.36)}, resource="gpu", **own)
    write_timing(best, "networks", {"4 h, batch 1": (chain, [6.2], 0.36), "1 h, batch 1": (chain, [22.0], 0.31)}, **own)
    solver = {"airflow 1, drying 5, 0.25 h": ("solver", [41.0], 0.06), "airflow 5, drying 25, 2 h": ("solver", [1.4], 0.74)}
    write_timing(best, "solver", solver, **own)
    write_timing(best, "comsol", {"as generated": ("COMSOL fine", [900.0], 0.0), "mesh_coarse": ("COMSOL coarse", [140.0], 0.12)}, **own)
    write_heating(best, **own)
    write_heating(best, **own, key="ba9876543210", weather="known", role="material_ood")
    return root
