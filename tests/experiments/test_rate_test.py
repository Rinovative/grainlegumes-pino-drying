"""Protect the learning-rate test: the rising rate, the cut of the curve, its reading and the file it leaves.

Responsibilities:
  - Test one tiny flow network on a synthetic Dataset through the command and check rates, output and nothing else in the storage
  - Check that a non-finite update ends the test and counts as the break
  - Check that the budget covers 200 updates of the longest item, whichever items the first epoch draws
  - Check break and steepest fall on a synthetic loss curve

Design principles:
  - Loaders, network, loss, optimizer and update loop are the real ones

This module does NOT:
  - Judge the learning rate of a real network
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
import torch
from support import configs
from support.synthetic_task import build_synthetic_selection_provenance, save_steady_package

from src import datasets, domain, experiments, learning
from src.experiments.cli import cli_rate_test

if TYPE_CHECKING:
    from pathlib import Path

rate_test = experiments.rate_test


@pytest.fixture
def tested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Write one tiny config on a synthetic flow Dataset below a storage root of its own; return it and the path of its curve."""
    task = domain.tasks.registry.get_task("steady_flow")
    ids = [f"lentil__case_{index:04d}__{index:012x}" for index in range(1, 5)]
    provenance = build_synthetic_selection_provenance(dataset_name="tiny", sample_ids=ids, material_role="id")
    dataset_id, _ = datasets.contracts.identity.package_identity_from_provenance(provenance)
    y, x = torch.meshgrid(torch.linspace(0, 1, 12), torch.linspace(0, 1, 12), indexing="ij")
    fields = {"x": x, "y": y, "Kxx": x - 12, "Kyy": y - 12, "Kxy": 0.1 * x * y, "eps_bed": 0.3 + 0.1 * x, "p_in_bc": 2 - x}
    fields |= {"p": 1 - y, "u": 1e-4 * (x + y), "v": 1e-4 * (1 + x * y)}
    inputs, outputs = (torch.stack([fields[name] for name in names]) for names in (task.input_names, task.output_names))
    sources = [entry["source"] for entry in provenance["source_case_identities"]]
    payload = datasets.contracts.identity.build_training_dataset_payload(
        task=task,
        dataset_id=dataset_id,
        sample_ids=ids,
        source_selection_identity={"schema_kind": "dataset_source_selection", "source_cases": provenance["source_case_identities"]},
        source_metadata=[{key: source[key] for key in ("case_id", "simulation_case_id", "material_family")} for source in sources],
        source_provenance=provenance,
        inputs=torch.stack([inputs * (1 + 0.01 * index) for index in range(4)]),
        outputs=torch.stack([outputs * (1 + 0.1 * index) for index in range(4)]),
    )
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path))
    save_steady_package(tmp_path / "02_datasets", payload)
    raw = configs.direct_config()
    raw["data"].update(train_dataset=dataset_id, material_ood_datasets=[], pin_memory=False)
    config = configs.write_config(tmp_path / "project", raw)
    # The test seeds the process and sets its numerics, which later tests must not see.
    monkeypatch.setattr(experiments.run, "configure_reproducibility", lambda *_args, **_kwargs: experiments.run.build_seed_plan(1))
    return config, tmp_path / "03_experiments/steady_flow" / dataset_id / f"analysis/rate_test/{configs.TEST_FAMILY}__{config.stem}.csv"


def _command(tested: tuple[Path, Path]) -> pd.DataFrame:
    """Run the command on the CPU and return the curve of the config."""
    config, curve = tested
    with torch.random.fork_rng(devices=[]):
        assert cli_rate_test.main([str(config), "--train-dataset", curve.parents[2].name, "--device", "cpu"]) == 0
    return pd.read_csv(curve)


def test_the_rate_rises_geometrically_and_only_the_curve_is_written(
    tested: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    train, trained = learning.training.loop.train_update_groups, []

    def recording(model: Any, part: Any, optimizer: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if not trained:
            optimizer.register_step_pre_hook(lambda used, *_: trained.append(used.param_groups[0]["lr"]))
            assert kwargs["budget"].progress == 0.5  # past the ramp of the physics loss, which would otherwise look like a break
        return train(model, part, optimizer, *args, **kwargs)

    monkeypatch.setattr(learning.training.loop, "train_update_groups", recording)
    before = {path for path in tmp_path.rglob("*") if path.is_file()}
    curve = _command(tested)
    assert curve["rate"].tolist() == pytest.approx(trained[: len(curve)])
    assert (curve["rate"].iloc[1:].to_numpy() / curve["rate"].iloc[:-1].to_numpy()).tolist() == pytest.approx([1e6 ** (1 / 199)] * (len(curve) - 1))
    written = {path for path in tmp_path.rglob("*") if path.is_file()} - before
    # the fitted Train scaling is cached by the shared loaders, as for every training
    assert {path for path in written if "scaling_cache" not in path.parts} == {tested[1]}
    assert str(tested[1]) in capsys.readouterr().out


def test_a_non_finite_loss_ends_the_test_as_its_break(tested: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    backward, calls = learning.training.loop._backward_microbatch, []

    def failing(*args: Any, **kwargs: Any) -> tuple[int, int]:
        calls.append(None)
        if len(calls) == 6:
            raise FloatingPointError
        return backward(*args, **kwargs)

    monkeypatch.setattr(learning.training.loop, "_backward_microbatch", failing)
    curve = _command(tested)
    assert (len(curve), len(calls), math.isnan(curve["loss"].iloc[-1])) == (6, 6, True)
    assert rate_test.curve_rates(curve)[2] == pytest.approx(curve["rate"].iloc[5])


def test_the_budget_holds_the_longest_item_also_when_the_first_epoch_leaves_it_out() -> None:
    """With step shares the first epoch may draw only one-call trajectories, and a later one the trajectory of eight calls."""
    sampler = datasets.runtime.units.UnitSampler(
        unit_kind="trajectory",
        cases=[0, 0],
        keys=[(1.0, 8), (8.0, 1)],
        units_per_update=1,
        memory_batch=1,
        seed=1,
        transitions=[8, 1],
        time_step_shares={1.0: 0.1, 8.0: 0.9},
    )
    sampler.begin_epoch(0)
    assert {length for group in sampler.groups(100) for length in group.lengths} == {1}
    budget = rate_test._test_budget({"task": "transient_drying"}, sampler)
    assert budget.total - budget.units >= rate_test.UPDATES * 8


def test_break_and_steepest_fall_of_a_known_curve() -> None:
    losses = [10.0] * 50 + [10.0 - 0.3 * step for step in range(30)] + [1.3] * 40
    steepest, minimum, broken = rate_test.curve_rates(rate_test.rate_curve(losses))
    rates = [1e-6 * 1e6 ** (index / 199) for index in range(200)]
    assert (rates[70] <= (steepest or 0) <= rates[80], minimum, broken) == (True, pytest.approx(rates[119]), None)
    # one outlier of 30 lifts the mean from 1.4 to about 4.3, below four times its minimum; a second one to about 6.9 breaks it
    curve = rate_test.rate_curve([*losses, 30.0, 30.0, 1.3])
    assert (len(curve), rate_test.curve_rates(curve)[2]) == (122, pytest.approx(rates[121]))
