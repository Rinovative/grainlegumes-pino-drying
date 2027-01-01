"""Check the drying forecast: one row per planned case, its counts, its written product and its comparison with COMSOL.

Responsibilities:
  - Run a small synthetic plan whose cases finish, stay unfinished, fail in the solver and are refused, up to the written product
  - Check that a written forecast is refused again and read for a comparison with a Source or a built Dataset
  - Check which cases a comparison lists and what it measures over the others

Design principles:
  - The synthetic plan has a 41 x 26 grid and a horizon of 4 h; COMSOL's side is a retained status per case

This module does NOT:
  - Check the solvers themselves, the planner or the publication of a Dataset or Source
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml

from src import datasets, generation
from src.analysis import classical_solvers
from src.analysis.evaluation import evaluation_transient_rollout as rollout
from src.analysis.generation_inputs import generation_input_forecast as forecast

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_LAYERS = ("sources", "registry", "common", "operations", "bed_fields", "profile", "execution")


def _plan(factory: Callable[..., tuple[Path, Path]], tmp_path: Path) -> Path:
    """Write a Dataset plan of one lentil case per design kind over the synthetic layers, with a horizon of 4 h."""
    layers = factory(grid_overrides={"nx": 41, "ny": 26})[0].parent  # square cells that the solver's stride of 5 tiles
    common_config = yaml.safe_load((layers / "common.yaml").read_text(encoding="utf-8"))
    common_config["time"]["stop"] = 4.0
    (layers / "common.yaml").write_text(yaml.safe_dump(common_config), encoding="utf-8")
    plan = {
        "schema_kind": "dataset_plan",
        "task": "transient_drying",
        "materials": {"lentil": {"role": "id", "train": 1, "validation": 1, "test": 1, "parameter_ood": 1}},
        "generation": {"seed_base": 41, "minimum_success_rate": 0.8, **{f"{name}_config": str(layers / f"{name}.yaml") for name in _LAYERS}},
    }
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    return path


def _comsol_case(storage: Path, case_id: str, input_id: str, *, stop_h: float | None) -> dict[str, Any]:
    """Return one listed COMSOL case and retain its status; its target lies 0.5 h before the stop, ``None`` means not reached."""
    relative = f"cases/{case_id}/result/case.h5"
    evidence = (storage / relative).parent / "evidence"
    evidence.mkdir(parents=True)
    status = {"target_reached": stop_h is not None, "t_stop_exact": stop_h or 4.0, "case_qa": {"values": {"stop_offset_hours": 0.5}}}
    (evidence / "status.json").write_text(json.dumps(status), encoding="utf-8")
    return {"material_family": "lentil", "case_id": case_id, "case_input_id": input_id, "case_hdf5_relative": relative}


def test_every_planned_case_is_one_row_counted_by_outcome_written_once_and_compared_with_its_source(
    generation_config_factory: Callable[..., tuple[Path, Path]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The train case dries, the validation case stays wet, the test case fails in the solver and the twin is refused."""
    path = _plan(generation_config_factory, tmp_path)
    regimes: list[str] = []
    bundle_of, flow_of = generation.cases.case.generate_case_input_bundle, classical_solvers.flow.solve_flow
    wet_of, dried = rollout.wet_fraction_series, iter((1.0, 0.5, 0.0))

    def bundle(config: Any, case_index: int, destination: Path) -> Any:
        regimes.append(config.sampling_regime)
        if config.sampling_regime == "parameter_ood":
            message = "no support"
            raise generation.cases.case.TwinInputsRefusedError(message)
        return bundle_of(config, case_index, destination)

    def flow(problem: Any) -> np.ndarray:
        if regimes[-1] == "test":
            message = "singular matrix"
            raise RuntimeError(message)
        return flow_of(problem)

    def wet(states: np.ndarray, **bed: Any) -> np.ndarray:
        return np.array([next(dried)]) if regimes[-1] == "train" else wet_of(states, **bed)

    # The pool's cases run here, so that the fakes reach them.
    monkeypatch.setattr(forecast, "ProcessPoolExecutor", lambda **_options: nullcontext(SimpleNamespace(map=map)))
    monkeypatch.setattr(generation.cases.case, "generate_case_input_bundle", bundle)
    monkeypatch.setattr(classical_solvers.flow, "solve_flow", flow)
    monkeypatch.setattr(rollout, "wet_fraction_series", wet)
    result = forecast.forecast_plan(path, workers=1)

    written = json.loads((result["directory"] / "forecast.json").read_text(encoding="utf-8"))
    assert written["counts"] == result["counts"]
    total = result["counts"][-1]
    assert [total[name] for name in ("design_kind", "planned", "refused", "failed", "unfinished", "unfinished_share")] == ["all", 4, 1, 1, 1, 0.5]
    with pytest.raises(FileExistsError, match="never replaced"):
        forecast.forecast_plan(path, workers=1)

    rows = forecast.pd.read_csv(result["directory"] / "forecast.csv", dtype={"case_id": str, "finished": str}).to_dict("records")
    train, validation, test, twin = rows
    assert [row["finished"] for row in rows] == ["true", "false", "failed", "refused"]
    assert train["drying_time_h"] == pytest.approx(1.9)  # 0.5 at 1 h, 0 at 2 h, limit 0.05
    assert validation["wet_fraction_end"] > 0.05
    assert validation["water_balance_gap"] < 1e-3
    assert "singular matrix" in test["reason"]
    assert twin["reason"] == "no support"

    source = tmp_path / "storage/01_generation/transient_drying/source"
    listed = [_comsol_case(tmp_path / "storage", row["case_id"], row["case_input_id"], stop_h=3.0) for row in (train, validation)]
    monkeypatch.setattr(generation.publication.catalog, "list_campaign_cases", lambda *_args, **_options: listed)
    monkeypatch.setattr(forecast, "solve_cases", lambda *_args, **_options: pytest.fail("an existing forecast was solved again"))
    compared = forecast.forecast_plan(path, workers=1, compare=source)
    expected = [(validation["case_id"], "disagree"), (test["case_id"], "no forecast"), (twin["case_id"], "no forecast")]
    assert [(row["case_id"], row["issue"]) for row in compared["listed"]] == expected
    assert compared["listed"][0]["comsol_h"] == 2.5
    assert compared["times"][0]["largest_difference_h"] == pytest.approx(2.5 - 1.9)


def test_comparison_lists_every_case_without_a_matching_result() -> None:
    """A case on one side only, without a COMSOL result or with other inputs is listed; the others give the time differences."""

    def side(finished: str | None, hours: float | None = None, inputs: str = "same") -> dict[str, Any]:
        return {"finished": finished, "drying_time_h": hours, "case_input_id": inputs}

    ours = {"a": side("true", 10.0), "b": side("true", 20.0), "c": side("false"), "d": side("true", 1.0), "e": side("true", 1.0)}
    theirs = {"a": side("true", 11.0), "b": side("true", 24.0), "d": side(None), "e": side("true", 1.0, "other"), "f": side("false")}
    rows = [{"material": "lentil", "case_id": name, **row} for name, row in ours.items()]
    listed, times = forecast.compare_cases(rows, {("lentil", name): row for name, row in theirs.items()})
    issues = {row["case_id"]: row["issue"] for row in listed}
    assert issues == {"c": "no COMSOL result", "d": "no COMSOL result", "e": "different inputs", "f": "no forecast"}
    assert times == [{"material": "lentil", "both_finished": 2, "median_difference_h": 2.5, "largest_difference_h": 4.0}]


def test_a_built_dataset_gives_the_time_to_target_of_its_source_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cases of a Dataset folder lie in its storage root, and their time to target is the stop minus its offset."""
    folder = tmp_path / "02_datasets/transient_drying/name"
    folder.mkdir(parents=True)
    (folder / "dataset_manifest.json").write_text("{}", encoding="utf-8")
    entries = [{"source": _comsol_case(tmp_path, "case_0001", "id", stop_h=3.0)}]
    monkeypatch.setattr(datasets.packages.manifest, "read_dataset_manifest", lambda *_args, **_options: {"source_case_identities": entries})
    assert forecast.read_comsol_cases(folder) == {("lentil", "case_0001"): {"case_input_id": "id", "finished": "true", "drying_time_h": 2.5}}
