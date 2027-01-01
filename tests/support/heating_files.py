"""Write the heating plan files of a synthetic drying run with three loads, its verdict and one replay of COMSOL.

Responsibilities:
  - Write a judged and an unjudged plan file with their course files, and the result of one replay, where a storage root holds them
  - Return the bed of the loads in place of their published Source cases

Design principles:
  - The invented loads of the plot catalog are the one source of the numbers; only the files are written here
  - One load has a replay that two methods share, one has a verdict without its replay, and one cannot be dried within the week
  - The configuration of the run is no valid YAML, so a viewer that parses it fails

This module does NOT:
  - Plan, solve or judge a load, or publish a Source
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from src import common
from src.analysis.catalog import analysis_catalog_heating as catalog
from src.generation import generation_replay as replay

if TYPE_CHECKING:
    from pathlib import Path

    from src.analysis.evaluation.evaluation_heating_viewer import CaseBed

REPLAYS: Final = "heating_plans_demo"
REPLAYED: Final = "case_0012"
HOPELESS: Final = "case_0031"
RUN: Final = "03_experiments/transient_drying/dataset/architecture_comparison/pi-uno_m64x64/seed-9/a0"
_SPACING_M: Final = 0.0125  # COMSOL's nodes, twice as dense as those of the course files


def _write_plans(folder: Path, key: str, loads: list[catalog.InventedLoad], **settings: Any) -> Path:
    """Write one plan file and its course files."""
    record = {
        "identity": {"drying_run": {"scientific_run_name": "pi-uno_m64x64__fd__seed-9__a0"}},
        "role": "id_test",
        "settings": {"interval_h": 24, "drafts": loads[-1].drafts, "reserve": catalog.RESERVE, "weather": "so_far", "step_h": 4.0} | settings,
        "loads": [load.record for load in loads],
    }
    (folder / f"plans-{key}").mkdir(parents=True)
    for load in loads:
        np.savez(folder / f"plans-{key}" / f"{load.case_id}.npz", allow_pickle=False, **load.arrays)
    path = folder / f"plans-{key}.json"
    path.write_text(json.dumps(record), encoding="utf-8")  # an end that is not reached is ``Infinity``
    return path


def _judged(load: catalog.InventedLoad) -> dict[str, Any]:
    """Return COMSOL's results of a load, each a little later and dearer than the project's own solver says; both planners drove one plan."""
    methods = {}
    for method, item in load.record["methods"].items():
        own = item["solver"]
        result = {"time_h": 1.004 * own["time_h"], "energy_kwh": 1.004 * own["energy_kwh"], "mould_share": own["mould_share"]}
        variant = "network" if method == "solver" else method.lower()
        methods[method] = {**result, "meets_limits": result["time_h"] <= load.deadline_h, "variant": variant}
    return {**{key: load.record[key] for key in ("case_id", "material", "deadline_h", "feasible")}, "methods": methods}


def write_heating_files(storage: Path, *, drafts: int = 40) -> CaseBed:
    """Write the files of the drying run ``RUN`` below ``storage`` and return the bed of its loads on COMSOL's nodes."""
    loads = [
        catalog.InventedLoad("chickpea", HOPELESS, 168.0, humidity_ratio=0.0102, start=19.0, pace=0.45, drafts=12),  # fewer than are shown
        catalog.InventedLoad("lentil", REPLAYED, 120.0, drafts=drafts),
        catalog.InventedLoad("kidney_bean", "case_0007", 96.0, humidity_ratio=0.0070, start=17.0, drafts=drafts),
    ]
    folder = common.paths.resolve_heating_plans_dir(storage / RUN)
    path = _write_plans(folder, "0123456789ab", loads)
    _write_plans(folder, "ba9876543210", loads[1:2], weather="known")
    verdict = {"loads": [_judged(load) for load in loads], "replays": REPLAYS}
    path.with_name(f"{path.stem}__verdict.json").write_text(json.dumps(verdict), encoding="utf-8")
    common.paths.resolve_run_config_path(storage / RUN).write_text("model: [", encoding="utf-8")

    x, y = loads[1].nodes(_SPACING_M)
    parent = common.paths.resolve_generation_replay_directory(REPLAYS, storage_root=storage) / "lentil" / REPLAYED
    parent.mkdir(parents=True)
    replay._publish(parent / "network", loads[1].comsol_states("network", x, y), {})
    return catalog.invented_bed(x, y)
