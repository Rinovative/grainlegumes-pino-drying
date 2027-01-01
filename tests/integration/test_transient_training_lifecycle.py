"""Exercise a compact transient package-to-runtime training boundary.

Responsibilities:
  - Exercise compact transient packages, scaling, the lifecycle of a run with both parts, its exact length, and model optimizer paths
  - Compare a run interrupted in its rollout part, of an FNO inside a window the first update split and of a U-RNO, and resumed
    with another memory batch, with an uninterrupted one: group by group and in its final weights
  - Exercise a physics-informed run: interrupted, it is refused to resume under other fixed values and resumes under the
    Dataset's; one whose predicted states are refused once its physics weights are positive diverges with its committed loss state
  - Exercise a run whose gradient turns non-finite in its rollout part: it ends there, and its best checkpoint counts
  - Exercise mirroring, start-state noise, the water bound and averaged weights together: a run interrupted in either part
    ends in the state of an uninterrupted one
  - Exercise the rollout variants of a finished U-RNO on its validation cases through the command

Design principles:
  - Persisted PT data and explicit conditioning survive canonical source removal

This module does NOT:
  - Train production campaigns or replace focused unit contracts
  - Test the refusals of a resume that both tasks share; the steady lifecycle and the run allocation tests own them
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import pytest
import torch
import yaml
from support import configs
from support.generation_fixtures import successful_source_case
from support.scaling import tensorizer_spec
from support.transient_package import assert_same_stored_case
from torch.optim.adamw import AdamW

from src import analysis, common, datasets, experiments, generation, learning
from src.datasets.packages import dataset_packages_selection as selection
from src.domain.physics import domain_physics_transient_drying as drying
from src.experiments import experiments_wandb_schema as wandb_schema
from src.experiments.cli import cli_rollout_variants
from src.learning.inference import learning_inference_transient as transient_inference
from src.learning.transient import learning_transient_adapter as transient_adapter
from src.learning.transient import learning_transient_start_noise as start_noise

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping
    from pathlib import Path

pytestmark = pytest.mark.integration
# The package's two Train cases hold two hourly transitions each: one pass over them.
_PASS = 4
# FNO width of the interrupted lifecycles: four modes and channels on the 16 x 16 grid keep real updates on both sides.
_SMALL_WIDTH = 4
_CUDA_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA integration lifecycle requires an available CUDA device.",
)


@pytest.mark.usefixtures("_dataset_producer_evidence")
def test_steady_selection_reuses_matching_sources_and_rejects_fixed_conditioning_mismatch(
    generation_config_factory: Any,
    fake_comsol: Path,
    tmp_path: Path,
) -> None:
    """Keep package-fixed steady physics equal across independently authored Sources."""
    storage = tmp_path / "scientific-storage"
    selector_keys = (
        "campaign_name",
        "campaign_digest",
        "material_family",
        "case_id",
        "case_input_id",
        "simulation_case_id",
        "case_hdf5_sha256",
    )

    def admitted_selector(*, count: int, changed_fixed_value: bool = False) -> dict[str, str]:
        config_path, _ = generation_config_factory(
            simulation_profile="steady_flow",
            executable=fake_comsol,
            natural_count=count,
        )
        if changed_fixed_value:
            common_path = config_path.parent / "common.yaml"
            common_config = yaml.safe_load(common_path.read_text(encoding="utf-8"))
            common_config["scientific_fixed_values"]["T_flow_ref"]["value"] = 301.65
            common_path.write_text(yaml.safe_dump(common_config, sort_keys=False), encoding="utf-8")
            authored = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            authored["revision"] = "warm-flow"
            config_path.write_text(yaml.safe_dump(authored, sort_keys=False), encoding="utf-8")
        campaign = generation.cases.config.load_campaign_config(config_path)
        generation.lifecycle.create_campaign(campaign, storage_root=storage)
        batch = campaign.batches[0]
        inputs = generation.cases.input_generation.generate_input_cases(batch, len(batch.case_indices), storage_root=storage)
        successful_source_case(campaign.source_name, batch, batch.case_indices[0], storage, tmp_path / "work")
        run_id = generation.campaign.campaign_run_id(campaign, git_commit="a" * 40)
        run_dir = generation.publication.campaign_evidence.campaign_run_directory(run_id, storage_root=storage)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_manifest = generation.campaign._new_campaign_manifest(
            campaign,
            run_id=run_id,
            requested_commit="a" * 40,
            run_directory=run_dir,
            scheduler_log_directory=tmp_path / "logs",
            storage_root=storage,
            input_sources={
                batch.batch_name: {
                    "input_generation_id": inputs.input_generation_id,
                    "source_git_commit": "a" * 40,
                    "case_indices": list(batch.case_indices),
                }
            },
        )
        common.serialization.atomic_write_json(
            generation.publication.campaign_evidence.campaign_run_manifest_path(run_id, storage_root=storage), run_manifest
        )
        rows = generation.publication.catalog.list_campaign_cases("steady_flow", campaign.source_name, storage_root=storage)
        successful = next(row for row in rows if row["outcome"] == "successful")
        return {key: successful[key] for key in selector_keys}

    first = admitted_selector(count=1)
    second = admitted_selector(count=2)
    changed = admitted_selector(count=2, changed_fixed_value=True)

    def request(name: str, sources: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "schema_kind": "dataset_selection_request",
            "source_task": "steady_flow",
            "dataset_name": name,
            "dataset_view": "steady_flow",
            "selection": {"kind": "exact"},
            "source_cases": sources,
        }

    matching = request("steady_matching_sources", [first, second])
    published = datasets.packages.build_dataset_selection(matching, storage_root=storage)
    assert published["status"] == "complete"
    reused = datasets.packages.build_dataset_selection(matching, storage_root=storage)
    assert reused["status"] == "reused"
    assert reused["dataset_id"] == published["dataset_id"]
    with pytest.raises(ValueError, match="incompatible package-fixed stationary conditioning"):
        datasets.packages.build_dataset_selection(
            request("steady_mismatched_sources", [first, changed]),
            storage_root=storage,
        )


def _assert_item_equal(left: Any, right: Any) -> None:
    """Require exact physical parity through one nested transient item."""
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0.0, atol=0.0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_item_equal(left[key], right[key])
    else:
        assert left == right


def _close_loader_dataset(loader: Any) -> None:
    """Close one test-owned transient Dataset behind a DataLoader."""
    loader.dataset.close()


def test_transient_package_pt_runtime_and_scaling_lifecycle(transient_package: dict[str, Any]) -> None:
    """Keep package provenance, PT equivalence, roles and scaling connected."""
    root = transient_package["root"]
    id_dataset_id = transient_package["train_dataset"]
    one_step = datasets.contracts.transient.TransientSamplingSpec(mode="one_step_transition")
    rollout = datasets.contracts.transient.TransientSamplingSpec(mode="rollout_window", rollout_length_h=2.0)
    # The package stores a state every hour, so a 1 h model step reads every stored pair and the 2 h window as two calls.
    hourly = (1.0,)
    index_path = common.paths.resolve_dataset_path("transient_drying", id_dataset_id, dataset_root=root / "02_datasets")
    canonical = datasets.runtime.transient.TransientPhysicalDataset(index_path, sampling=one_step, time_steps_h=hourly, source_root=root)
    sharded = datasets.runtime.transient.TransientPTShardDataset(index_path, sampling=one_step, time_steps_h=hourly, source_root=root)
    sampled_canonical = datasets.runtime.transient.TransientPhysicalDataset(
        index_path,
        sampling=one_step,
        time_steps_h=hourly,
        source_root=root,
        spatial_stride=3,
    )
    sampled_sharded = datasets.runtime.transient.TransientPTShardDataset(
        index_path,
        sampling=one_step,
        time_steps_h=hourly,
        source_root=root,
        spatial_stride=3,
    )
    window = datasets.runtime.transient.TransientPTShardDataset(index_path, sampling=rollout, time_steps_h=hourly, source_root=root)
    try:
        _assert_item_equal(canonical[0], sharded[0])
        sampled_hdf5_item = sampled_canonical[0]
        sampled_pt_item = sampled_sharded[0]
        _assert_item_equal(sampled_hdf5_item, sampled_pt_item)
        assert sampled_hdf5_item["state"].shape[-2:] == (6, 6)
        assert sampled_hdf5_item["static"].shape[-2:] == (6, 6)
        assert sampled_hdf5_item["next_state"].shape[-2:] == (6, 6)
        assert torch.equal(sampled_hdf5_item["state"], canonical[0]["state"][:, ::3, ::3])
        assert sharded.storage_backend == "pt_shards"
        assert window[0]["next_state"].shape[0] == 2
    finally:
        canonical.close()
        sharded.close()
        sampled_canonical.close()
        sampled_sharded.close()
        window.close()
    tensorizer = tensorizer_spec()
    loaders = datasets.runtime.transient_training.create_transient_training_loaders(
        train_dataset_id=id_dataset_id,
        material_ood_dataset_ids=[],
        tensorizer=tensorizer,
        train_sampling=one_step,
        time_steps_h=hourly,
        loader_settings=datasets.runtime.factory.LoaderSettings(batch_size=1, num_workers=0),
        units_per_update=2,
        memory_batch=1,
        model_sha256="a" * 64,
        storage_root=str(root),
        train_subset=None,
    )
    try:
        assert loaders.scaling.spatial_shape == (16, 16)
        assert loaders.split["roles"]["train"]["case_ids"] == transient_package["case_partition"]["train"]
        assert loaders.split["roles"]["id_test"]["case_ids"] == transient_package["case_partition"]["id_test"]
        assert loaders.split["dataset_identity"]["train"]["dataset_id"] == id_dataset_id
    finally:
        for value in (loaders.train, loaders.evaluation):
            _close_loader_dataset(value)

    campaign = transient_package["source_campaign"]
    target_counts = {"lentil": {"train": 2, "validation": 1, "test": 1}}  # one of the two test cases stays out
    ranked = selection.select_ordered_cases("transient_drying", [campaign], target_counts, storage_root=root)
    method = {"kind": "design_order", "source_names": [campaign], "target_counts": target_counts}
    ranked_request = {
        "schema_kind": "dataset_selection_request",
        "source_task": "transient_drying",
        "dataset_name": "transient_ranked_lifecycle",
        "dataset_view": "transient_drying",
        "selection": method,
        "source_cases": [],
    }
    published_ranked = datasets.packages.build_dataset_selection(ranked_request, storage_root=root)
    assert published_ranked["status"] == "complete"
    manifest = datasets.packages.load_package_manifest("transient_drying", published_ranked["dataset_id"], storage_root=root)
    assert manifest["selection"] == method
    assert [entry["source"]["case_input_id"] for entry in manifest["source_case_identities"]] == [reference["case_input_id"] for reference in ranked]
    reused_ranked = datasets.packages.build_dataset_selection(ranked_request, storage_root=root)
    assert reused_ranked["dataset_id"] == published_ranked["dataset_id"]
    assert reused_ranked["status"] == "reused"


def _authored_config(
    transient_package: Mapping[str, Any],
    name: str,
    *,
    model_kind: str = "fno",
    device: str = "cpu",
    passes: int = 2,
    units_per_update: int = 2,
    lr_scale: float = 1.0,
    width: int = _SMALL_WIDTH,
    physics: dict[str, Any] | None = None,
    options: bool = False,
) -> Path:
    """
    Write the compact config ``name`` with ``width`` hidden channels, whose two parts train ``passes`` passes each.

    The rollout part feeds the network its own predictions over the whole two-hour cases. The FNO keeps ``width`` Fourier modes
    per axis; the U-RNO keeps 8, the floor of its inner modes. ``options`` turns on mirroring, start-state noise, the water
    bound and averaged weights and lets the network predict the next state.
    """
    raw = configs.transient_config(model_kind=model_kind, seed=9)
    if options:
        raw["data"]["mirror"] = raw["model"]["nonnegative_water"] = True
        raw["model"]["output"] = "state"
        raw["training"].update(weight_average=0.5, start_state_noise=0.5)
    if physics is not None:
        raw["loss"]["physics"] = physics
    raw["run"].update(device=device, deterministic=False)
    raw["data"].update(train_dataset=transient_package["train_dataset"], material_ood_datasets=[])
    raw["training"].update(length=2 * passes * _PASS, normal_share=0.5, units_per_update=units_per_update)
    raw["training"]["rollout"].update(length_h=2.0, lr_scale=lr_scale)
    sizes = {"n_modes": [width, width], "n_layers": 1} if model_kind == "fno" else {"modes_x": 8, "modes_y": 8}
    raw["model"]["params"].update({**sizes, "hidden_channels": width, "lifting_channel_ratio": 1, "projection_channel_ratio": 1})
    if model_kind != "fno":
        raw["temporal"]["sampling"]["rollout_length_h"] = 2.0
    return configs.write_config(transient_package["root"] / name, raw)  # a canonical tree of its own


def _interrupt(context: pytest.MonkeyPatch, part_name: str) -> None:
    """Interrupt a training when ``part_name`` starts its second stretch; here every committed group ends one and writes the last checkpoint."""
    real_groups, calls = learning.training.loop.train_update_groups, []

    def interrupting(model: Any, part: Any, *args: Any, **kwargs: Any) -> Any:
        calls.extend([part.name] if part.name == part_name else [])
        if len(calls) == 2:
            message = "synthetic interruption after the first committed group"
            raise KeyboardInterrupt(message)
        return real_groups(model, part, *args, **kwargs)

    context.setattr(learning.training.loop, "LAST_CHECKPOINT_INTERVAL_SECONDS", 0.0)
    context.setattr(learning.training.loop, "train_update_groups", interrupting)


def _interrupted_run(config_path: Path, output_root: Path, part_name: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Train ``config_path`` until its interruption after the first group of ``part_name``; return the run's directory."""
    with monkeypatch.context() as context:
        _interrupt(context, part_name)
        with pytest.raises(KeyboardInterrupt):
            experiments.run.run_experiment(config_path, output_root=output_root)
    (summary_path,) = output_root.rglob("config.yaml")
    assert experiments.run.read_run_summary(summary_path.parent)["status"] == "interrupted"
    assert _saved(summary_path.parent, "last")["training_part"] == part_name
    return summary_path.parent


def _saved(run_dir: Path, role: str) -> dict[str, Any]:
    """Return the ``best`` or ``last`` checkpoint of a run."""
    return torch.load(run_dir / f"{role}_checkpoint.pt", map_location="cpu", weights_only=False)


def _files(directory: Path) -> dict[Path, bytes]:
    """Return the bytes of every file below ``directory``."""
    return {path: path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()}


def _assert_curated_series_are_produced(run_dir: Path, *, cuda: bool = False) -> None:
    """Find every curated W&B source key in the run's local history and every projected ``selected/`` key in its selected metrics."""
    config = experiments.run.validate_completed_run(run_dir)["config"]
    evaluation = config["evaluation"]
    definitions = experiments.tracking.automatic_history_metric_definitions(
        evaluation["metrics"],
        objective_id=str(evaluation["objective"]["id"]),
        physics_training_enabled=config["loss"]["physics"]["enabled"],
        physics_monitor_enabled=False,
        cuda_enabled=cuda,
        task_id="transient_drying",
        weight_average_enabled=config["training"]["weight_average"] is not None,
    )
    persisted = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    produced = set().union(*persisted["epochs"], *persisted["validations"])
    selected = experiments.run.read_run_summary(run_dir)["selected_metrics"]
    assert {definition.source_key for definition in definitions} <= produced
    selected_keys = {wandb_schema.selected_summary_key(definition.source_key) for definition in definitions} - {None}
    assert selected_keys <= set(selected)


@pytest.mark.parametrize(("model_kind", "device"), [pytest.param("fno", "cuda", marks=_CUDA_REQUIRED), ("urno", "cpu")])
def test_transient_run_lifecycle(transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, model_kind: str, device: str) -> None:
    """Run one public lifecycle of both parts from persisted source cases: an FNO on CUDA, a U-RNO with its hidden states on CPU."""
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    config_path = _authored_config(transient_package, f"technical_{model_kind}", model_kind=model_kind, device=device, passes=1, width=8)

    run_dir = experiments.run.run_experiment(config_path, device=device, output_root=root / f"technical_{model_kind}_runs")["run_dir"]

    completed = experiments.run.validate_completed_run(run_dir)
    summary = completed["summary"]
    assert summary["status"] == "completed"
    # The run commits exactly its length, half of it in each part, and ends at point 10.
    budget = summary["terminal_budget"]
    assert (budget["unit"], budget["switch"], budget["total"]) == ("supervised_transitions", _PASS, 2 * _PASS)
    assert (budget["supervised_transitions"], budget["validated_point"]) == (2 * _PASS, 10)
    assert completed["last_checkpoint"]["training_part"] == "rollout"
    _assert_curated_series_are_produced(run_dir, cuda=device == "cuda")
    if model_kind == "urno":
        _assert_rollout_variants_of_the_validation_cases(run_dir, completed)
    _assert_the_completed_run_rolls_out(transient_package, run_dir=run_dir, config=completed["config"])


def _assert_rollout_variants_of_the_validation_cases(run_dir: Path, completed: Mapping[str, Any]) -> None:
    """Roll variants of a recurrent run through the CLI: its validation cases alone, and one file per choice of variants with the run's identity."""
    command = ["--run-dir", str(run_dir), "--device", "cpu"]
    with pytest.raises(SystemExit):
        cli_rollout_variants.main([*command, "--variant", "1", "--split", "id"])  # no option names a held-out role
    assert cli_rollout_variants.main([*command, "--variant", "2"]) == 1  # the run was trained at 1 h
    assert not (run_dir / "analysis").exists()
    texts = ["1", "1,memory=1"]
    assert cli_rollout_variants.main([*command, "--variant", "1"]) == 0
    assert cli_rollout_variants.main([*command, *(f"--variant={text}" for text in texts)]) == 0
    folder = run_dir / "analysis" / "rollout-variants"
    assert sorted(path.name for path in (run_dir / "analysis").rglob("*")) == ["1.json", "1__1_memory1.json", "rollout-variants"]
    document = json.loads((folder / "1__1_memory1.json").read_text(encoding="utf-8"))
    rows = document.pop("rows")
    validation = datasets.preprocessing.splits.admit_split(completed["split_indices"]).validation.case_ids
    assert [(row["case_id"], row["variant"]) for row in rows] == [(case_id, text) for case_id in validation for text in texts]
    assert all(row["model_calls"] == row["common_hours"] == 2 and row["reference_drying_time_h"] is not None for row in rows)
    assert all(row["end_h"] == row["drying_status_h"] and row["fan_kwh"] > 0.0 for row in rows)  # the measures of its own course
    assert document["dataset"]["role"] == "validation"
    assert document["variants"] == texts
    assert document["run_name"] == completed["scientific_run_name"]
    assert document["selected_checkpoint_sha256"] == completed["selected_checkpoint_sha256"]
    assert set(document) == {"run_name", "selected_checkpoint_sha256", "analysis_sha256", "rollout_variants_sha256", "dataset", "variants"}


@pytest.mark.parametrize("model_kind", ["fno", "urno"])
def test_a_physics_informed_run_trains_the_drying_residuals_with_the_dataset_fixed_values(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, model_kind: str
) -> None:
    """
    A run trains every residual term on CPU in both parts and ramps its weights over the whole length; the loss state holds the fixed values.

    It is interrupted after its first committed group. A resume under other fixed values than its checkpoint holds is refused
    and leaves it unchanged, and one under the Dataset's values completes it.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    physics = configs.transient_physics(warmup_share=1.0)
    config_path = _authored_config(transient_package, f"physics_{model_kind}", model_kind=model_kind, physics=physics)
    fixed = datasets.packages.reproduction.dataset_scientific_fixed_values("transient_drying", transient_package["train_dataset"], storage_root=root)
    run_dir = _interrupted_run(config_path, root / f"physics_{model_kind}_runs", "normal", monkeypatch)
    before = _files(run_dir)
    with monkeypatch.context() as other_values:
        other = {**fixed, "h_fg": 1.01 * fixed["h_fg"]}
        other_values.setattr(datasets.packages.reproduction, "dataset_scientific_fixed_values", lambda *_args, **_kwargs: dict(other))
        with pytest.raises((ValueError, RuntimeError), match="other fixed physical values"):
            experiments.run.run_experiment(run_dir / "config.yaml", resume=run_dir)
    assert _files(run_dir) == before
    assert experiments.run.run_experiment(run_dir / "config.yaml", resume=run_dir)["result"]["status"] == "completed"

    terms = learning.losses.factory.TRANSIENT_PHYSICS_TERMS
    epochs = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))["epochs"]
    # Every term has the target 0.5, so each epoch's last group applied one weight to all of them.
    applied = [{epoch[f"physics/train/{term}_weight"] for term in terms} for epoch in epochs]
    assert [len(weights) for weights in applied] == [1] * 4
    ramp = [weight for (weight,) in applied]
    assert ramp == sorted(set(ramp))
    assert ramp[-1] < 0.5
    # Both trajectories form the U-RNO's one group per pass, so its first pass is the group at the ramp's zero.
    assert (ramp[0] == 0.0) is (model_kind == "urno")
    assert all(epochs[-1][f"physics/train/loss_{term}"] > 0.0 for term in terms)
    _assert_curated_series_are_produced(run_dir)
    saved = _saved(run_dir, "best")["loss_state_dict"]["_extra_state"]["fixed_values"]
    assert saved == {key: fixed[key] for key in saved}
    assert set(saved) < set(fixed)


def test_a_physics_informed_run_diverging_in_its_second_group_keeps_its_loss_state(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A refusal of the predicted states in the second group, the first with positive physics weights, ends the run as a divergence.

    The failed group never commits, so the terminal last checkpoint keeps the warm-up position of the first group, whose
    weights were zero, and no rollout part follows.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    config_path = _authored_config(transient_package, "diverging_physics", physics=configs.transient_physics(warmup_share=1.0))

    def refused(*_args: Any, **_kwargs: Any) -> Any:
        # No residual is evaluated while every warm-up weight is zero, so the first call comes in the second group.
        message = "synthetic refusal of the predicted states"
        raise drying.DryingDomainError(message)

    monkeypatch.setattr(drying, "boundary_residuals", refused)
    run_dir = experiments.run.run_experiment(config_path, output_root=root / "diverging_physics_runs")["run_dir"]

    outcome = experiments.run.read_run_summary(run_dir)["training_outcome"]
    assert outcome["status"] == "diverged"
    assert "refused the predicted states: synthetic refusal" in outcome["divergence"]
    last = _saved(run_dir, "last")
    assert (last["training_part"], last["global_step"], float(last["loss_state_dict"]["progress"])) == ("normal", 1, 0.0)


def test_a_divergence_in_the_rollout_part_ends_the_run_at_its_last_committed_group(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A non-finite gradient in the first group of the rollout part's second epoch ends the run at the end of that part's first.

    The failed group never commits, so the sampler returns to the state of that epoch's end, and the best checkpoint counts.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    config_path = _authored_config(transient_package, "diverging_rollout")
    adapter_type = transient_adapter.TransientTrainingAdapter
    begin, real_losses, self_fed_groups = adapter_type.begin_group, adapter_type.unit_losses, []

    def counting(adapter: Any, group: Any, *, self_fed: bool) -> None:
        self_fed_groups.extend([group] if self_fed else [])
        begin(adapter, group, self_fed=self_fed)

    def spoiling(adapter: Any, *args: Any, **kwargs: Any) -> Iterator[Any]:
        for share in real_losses(adapter, *args, **kwargs):
            # Each update of two transitions trains one case, so the third group of the part opens its second epoch.
            if len(self_fed_groups) == 3:
                share.components["total"].register_hook(lambda gradient: gradient * math.nan)
            yield share

    monkeypatch.setattr(adapter_type, "begin_group", counting)
    monkeypatch.setattr(adapter_type, "unit_losses", spoiling)
    run_dir = experiments.run.run_experiment(config_path, output_root=root / "diverging_rollout_runs")["run_dir"]

    completed = experiments.run.validate_completed_run(run_dir)
    summary, last = completed["summary"], completed["last_checkpoint"]
    assert (summary["training_outcome"]["status"], last["training_part"]) == ("diverged", "rollout")
    assert "gradients are non-finite" in summary["training_outcome"]["divergence"]
    sampler = last["train_sampler_state_dict"]
    # Two epochs of the normal part and one of the rollout part, of two groups each.
    assert (sampler["epoch"], sampler["committed"], last["global_step"]) == (2, 2, 6)
    # The summary the producer writes is its checkpoint's: readers check its digest instead of the values.
    assert (summary["global_step"], summary["completed_epoch"]) == (last["global_step"], last["completed_epoch"])
    assert summary["terminal_budget"] == last["budget_state_dict"]
    assert summary["terminal_budget"]["supervised_transitions"] == 3 * _PASS


def _averaged_weights_win(context: pytest.MonkeyPatch) -> None:
    """Give every averaged model an objective below any real one that falls with its updates, so the average always wins."""
    build, evaluate = learning.training.optim.build_weight_average, learning.training.loop.eval_one_epoch
    averages: list[Any] = []

    def building(*args: Any) -> Any:
        averages.append(build(*args))
        return averages[-1]

    def evaluating(model: torch.nn.Module, *args: Any, **kwargs: Any) -> dict[str, float]:
        metrics = evaluate(model, *args, **kwargs)
        updates = [int(average.n_averaged) for average in averages if average.module is model]
        return {**metrics, "normalized_drying_group_macro_rmse": 1.0e-6 / updates[0]} if updates else metrics

    context.setattr(learning.training.optim, "build_weight_average", building)
    context.setattr(learning.training.loop, "eval_one_epoch", evaluating)


def test_with_every_option_a_run_interrupted_in_either_part_resumes_exactly(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A run interrupted after the first group of either part ends in the state of an uninterrupted one.

    Weights, optimizer, average, mirror decisions and noise stream agree. The noise is fitted once, on the Train cases, and drawn
    in the normal part alone, whose averaged winner starts the rollout part.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    config_path = _authored_config(transient_package, "options", options=True)
    _averaged_weights_win(monkeypatch)
    fit, fitted = start_noise.fit_increment_std, []

    def fitting(cases: Iterable[Any], **kwargs: Any) -> Any:
        seen = list(cases)
        fitted.append([case.package_case_id for case in seen])
        return fit(seen, **kwargs)

    with monkeypatch.context() as observed:
        observed.setattr(start_noise, "fit_increment_std", fitting)
        whole_dir = experiments.run.run_experiment(config_path, output_root=root / "options_whole")["run_dir"]
    assert fitted == [transient_package["case_partition"]["train"]]
    whole, best = _saved(whole_dir, "last"), _saved(whole_dir, "best")
    # The average starts anew with the rollout part, so the winner stays the one of all four updates of the normal part.
    assert (best["best_weights"], best["global_step"], whole["global_step"]) == ("averaged", 4, 8)

    for part_name in ("normal", "rollout"):
        run_dir = _interrupted_run(config_path, root / f"options_{part_name}", part_name, monkeypatch)
        if part_name == "rollout":
            assert torch.equal(_saved(run_dir, "last")["adapter_state_dict"]["start_state_noise"], whole["adapter_state_dict"]["start_state_noise"])
        assert experiments.run.run_experiment(config_path, output_root=root / f"options_{part_name}")["result"]["status"] == "completed"
        resumed = _saved(run_dir, "last")
        for key in ("model", "optimizer", "weight_average", "train_sampler", "loss", "adapter"):
            _assert_item_equal(whole[f"{key}_state_dict"], resumed[f"{key}_state_dict"])
        for key in ("best_metric", "best_weights", "objective_history"):
            assert whole[key] == resumed[key]
    validations = json.loads((whole_dir / "history.json").read_text(encoding="utf-8"))["validations"]
    recorded = {"weight_average/objective_current", "weight_average/objective_averaged", "id/bounds/w_surf/clamped_cells"}
    assert all(recorded <= set(record) for record in validations)
    _assert_curated_series_are_produced(whole_dir)


@pytest.mark.parametrize("model_kind", ["fno", "urno"])
def test_a_run_interrupted_in_its_rollout_part_and_resumed_with_another_memory_batch_trains_like_an_uninterrupted_one(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, model_kind: str
) -> None:
    """
    One config under two output roots gives two runs of one identity, one of them interrupted after the rollout part's first group.

    Group by group both train the same units at the same length in the same part at the same learning rates; the memory batch only
    splits each group, so both end with the same weights. The FNO's normal part carries a pair from its first epoch into the
    second; every self-fed group holds both cases whole, the two windows of two transitions the FNO needs to reach its three, and
    the larger memory batch joins them.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    recurrent = model_kind == "urno"
    config_path = _authored_config(
        transient_package, f"parity_{model_kind}", model_kind=model_kind, width=8, units_per_update=2 if recurrent else 3, lr_scale=0.5
    )
    roots = {name: root / f"parity_{model_kind}_{name}" for name in ("whole", "resumed")}
    real_groups, real_begin = learning.training.loop.train_update_groups, transient_adapter.TransientTrainingAdapter.begin_group
    groups: list[tuple[Any, ...]] = []
    rates: list[float] = []
    optimizers: list[Any] = []

    def recording_groups(model: Any, part: Any, optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        optimizers[:] = [optimizer]
        return real_groups(model, part, optimizer, *args, **kwargs)

    def recording_begin(adapter: Any, group: Any, *, self_fed: bool) -> None:
        real_begin(adapter, group, self_fed=self_fed)
        groups.append((group.items, group.lengths, self_fed))
        rates.extend(param_group["lr"] for param_group in optimizers[0].param_groups)

    monkeypatch.setattr(learning.training.loop, "train_update_groups", recording_groups)
    monkeypatch.setattr(transient_adapter.TransientTrainingAdapter, "begin_group", recording_begin)
    run_dirs = {"whole": experiments.run.run_experiment(config_path, output_root=roots["whole"])["run_dir"]}
    whole_groups, whole_rates = groups.copy(), rates.copy()
    groups.clear()
    rates.clear()
    run_dirs["resumed"] = _interrupted_run(config_path, roots["resumed"], "rollout", monkeypatch)
    interrupted_at = len(groups)
    # The same config with another memory batch, an execution setting outside identity, continues the run.
    base_path = config_path.parents[2] / "base.yaml"  # the task base the config file extends holds its training section
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    assert base["training"]["rollout"]["memory_batch"] == 1
    base["training"]["rollout"]["memory_batch"] = 2
    base_path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    experiments.run.run_experiment(config_path, output_root=roots["resumed"])

    assert groups == whole_groups
    assert groups[interrupted_at][1:] == ((2, 2), True)  # what the resumed run starts with
    assert rates == pytest.approx(whole_rates, rel=1e-12)
    # The rollout part's own cosine starts at lr_scale times the start rate of the normal part, whose cosine had fallen.
    start_rate = whole_rates[0]
    assert whole_rates[[self_fed for *_, self_fed in groups].index(True) * (len(rates) // len(groups))] == pytest.approx(0.5 * start_rate)
    summaries = {name: experiments.run.validate_completed_run(run_dir)["summary"] for name, run_dir in run_dirs.items()}
    budgets = {name: {**summary["terminal_budget"], "train_seconds": None} for name, summary in summaries.items()}
    assert budgets["resumed"] == budgets["whole"]
    assert summaries["resumed"]["training_work"] == summaries["whole"]["training_work"]
    # Another memory batch may change the weights by float32 rounding, far below the step of one group (about the learning rate, 1e-3).
    whole, resumed = (
        {key: value for key, value in _saved(run_dirs[name], "last")["model_state_dict"].items() if isinstance(value, torch.Tensor)}
        for name in ("whole", "resumed")
    )
    torch.testing.assert_close(resumed, whole, rtol=0.0, atol=1e-6)
    # The training curve names the switch after the two passes of the normal part.
    selected = experiments.run.validate_evaluable_run(run_dirs["resumed"])["selected_checkpoint_sha256"]
    assert analysis.evaluation.run_discovery.training_history(run_dirs["resumed"], expected_checkpoint_sha256=selected).rollout_start == 2.0


def _resolved_direct_model_config(
    root: Path,
    *,
    train_dataset: str,
    model_kind: str,
) -> dict[str, Any]:
    """Derive and shrink a test-owned architecture-specific config for one update."""
    raw = configs.transient_config(model_kind=model_kind, seed=9)
    resolved = configs.resolve(raw)
    resolved["run"].update({"device": "cuda", "deterministic": False})
    resolved["data"].update(
        {
            "train_dataset": train_dataset,
            "material_ood_datasets": [],
            "evaluation_batch_size": 1,
        }
    )
    resolved["training"].update({"units_per_update": 2, "memory_batch": 1})
    if model_kind == "uno":
        resolved["model"]["params"].update({"modes_x": 8, "modes_y": 8, "hidden_channels": 4, "end_layers": True})
    elif model_kind == "rno":
        resolved["temporal"]["sampling"] = {"mode": "trajectory", "rollout_length_h": 2.0}
        resolved["model"]["params"].update({"n_modes": [8, 8], "hidden_channels": 4, "n_layers": 1})
    else:
        msg = f"Unsupported direct lifecycle model kind {model_kind!r}."
        raise ValueError(msg)
    resolved["paths"].update(
        {
            "storage_root": str(root),
            "dataset_root": str(common.paths.get_datasets_root(storage_root=root)),
            "output_root": str(root / "03_experiments"),
        }
    )
    return resolved


def _run_direct_cuda_update(config: dict[str, Any], *, root: Path) -> torch.nn.Module:
    tensorizer = tensorizer_spec()
    sampling = datasets.contracts.transient.TransientSamplingSpec.from_mapping(config["temporal"]["sampling"])
    loaders = datasets.runtime.transient_training.create_transient_training_loaders(
        train_dataset_id=str(config["data"]["train_dataset"]),
        material_ood_dataset_ids=config["data"]["material_ood_datasets"],
        train_subset=None,
        tensorizer=tensorizer,
        train_sampling=sampling,
        time_steps_h=tuple(config["data"]["time_steps_h"]),
        loader_settings=datasets.runtime.factory.LoaderSettings(batch_size=1, num_workers=0),
        units_per_update=config["training"]["units_per_update"],
        memory_batch=config["training"]["memory_batch"],
        model_sha256="a" * 64,
        storage_root=str(root),
    )
    device = learning.device.resolve_device("cuda").device
    try:
        adapter = transient_adapter.build_transient_training_adapter(
            config,
            scaling=loaders.scaling,
            device=device,
        )
        model = learning.models.factory.build_model(config, device=device)
        loss = learning.losses.factory.build_training_loss(config)
        optimizer = AdamW(model.parameters(), lr=1.0e-3)
        before = [parameter.detach().clone() for parameter in model.parameters() if parameter.requires_grad]
        # The same epoch setup and update path the training loop runs; a budget of 10 puts a validation point after every transition,
        # so the stretch returns after its first update group.
        part = learning.training.loop.TrainingPart("normal", 0, 10, loaders.train)
        part.sampler.begin_epoch(0)
        metrics = learning.training.loop.train_update_groups(
            model,
            part,
            optimizer,
            loss,
            device,
            adapter,
            budget=learning.training.budget.TrainingBudget(unit="supervised_transitions", total=10),
            adapter=adapter,
        )
        assert metrics["optimizer_steps"] == 1
        # One group of at most k=2 units, split into memory microbatches of one.
        assert 1 <= metrics["units"] <= 2
        assert metrics["train/microbatches"] == metrics["units"]
        assert metrics["gradient_predictions"] >= metrics["units"]
        assert torch.isfinite(torch.tensor(metrics["train/loss_total"])).item()
        assert any(not torch.equal(previous, current.detach()) for previous, current in zip(before, model.parameters(), strict=False))
        return model
    finally:
        for value in (loaders.train, loaders.evaluation):
            _close_loader_dataset(value)


@_CUDA_REQUIRED
def test_transient_uno_and_rno_cuda_optimizer_lifecycle(transient_package: dict[str, Any]) -> None:
    """Update real UNO and official single-step recurrent RNO parameters on CUDA."""
    root = transient_package["root"]
    shared = {"train_dataset": transient_package["train_dataset"]}
    uno = _resolved_direct_model_config(root, **shared, model_kind="uno")
    _run_direct_cuda_update(uno, root=root)
    rno = _resolved_direct_model_config(root, **shared, model_kind="rno")
    _run_direct_cuda_update(rno, root=root)


def _assert_the_completed_run_rolls_out(transient_package: dict[str, Any], *, run_dir: Path, config: dict[str, Any]) -> None:
    """Load the just-completed run for inference and roll it out over one stored window."""
    root = transient_package["root"]
    device = learning.device.resolve_device(config["run"]["device"]).device
    context = transient_inference.build_transient_inference_context(completed=experiments.run.validate_evaluable_run(run_dir), device=device)
    sampling = datasets.contracts.transient.TransientSamplingSpec(mode="rollout_window", rollout_length_h=2.0)
    index_path = common.paths.resolve_dataset_path("transient_drying", transient_package["train_dataset"], dataset_root=root / "02_datasets")
    # The inference window is read at the run's own model steps.
    dataset = datasets.runtime.transient.TransientPTShardDataset(
        index_path, sampling=sampling, time_steps_h=tuple(config["data"]["time_steps_h"]), source_root=root
    )
    try:
        item = dataset[0]
    finally:
        dataset.close()
    state = item["state"].unsqueeze(0).to(context.device)
    static = item["static"].unsqueeze(0).to(context.device)
    boundary = item["boundary"].unsqueeze(0).to(context.device)
    scalars = item["scalars"].unsqueeze(0).to(context.device)
    time = item["time"]
    t_n = time["t_n"].unsqueeze(0).to(context.device)
    t_next = time["t_n_plus_1"].unsqueeze(0).to(context.device)
    dt = time["dt"].unsqueeze(0).to(context.device)
    request = transient_inference.prepare_transient_request(
        context, state=state, static=static, boundary=boundary, scalars=scalars, t_n=t_n, t_next=t_next, dt=dt, step_h=context.trained_steps_h[0]
    )
    rollout = transient_inference.rollout_prepared_transient_autonomous_diagnostic(context, request)
    assert rollout.states.shape == (1, 2, 4, 16, 16)
    assert torch.isfinite(rollout.states).all()


def test_zz_transient_pt_survives_canonical_source_removal(transient_package: dict[str, Any]) -> None:
    """Read the PT shards after test-owned canonical HDF5 removal."""
    root = transient_package["root"]
    dataset_id = transient_package["train_dataset"]
    sources = tuple(transient_package["source_root"].rglob("case.h5"))
    assert sources
    for source in sources:
        source.unlink()
    expected = transient_package["expected_case"]
    shards = datasets.packages.transient_shards
    receipt = shards.load_transient_shard_receipt(dataset_id, storage_root=root)
    stored = {
        case["case_record"]["package_case_id"]: case
        for shard_index in range(len(receipt["shards"]))
        for case in shards.load_transient_shard_payload(dataset_id, shard_index, storage_root=root)["cases"]
    }
    assert_same_stored_case(shards.stored_case_from_shard(stored[expected.package_case_id]), expected)
