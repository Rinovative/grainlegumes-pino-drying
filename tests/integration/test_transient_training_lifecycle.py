"""Exercise a compact transient package-to-runtime training boundary.

Responsibilities:
  - Exercise compact transient packages, scaling, A0/B/A1 lifecycle, A0 budget identity, and model optimizer paths
  - Exercise best-checkpoint payload kinds and the refusal of non-completed B runs for evaluation
  - Exercise the plan's refusal to continue a B that its persisted state, a pinned input or the job's GPU type or image
    refuses: it names the reason and leaves B unchanged
  - Exercise the receipt a resumed B publishes at its end: an A1 without it is refused, and A1 writes only its own copy
  - Exercise an A1 that failed after its terminal last checkpoint, which the same command continues to its end
  - Compare an interrupted B of an FNO and of a U-RNO, resumed with another memory batch, with an uninterrupted B: group by
    group and in its final weights
  - Exercise an A1 with its own k beside a finished pair: A0 and B are found again unchanged, and its resume, its artifact
    lineage and the run catalog bind it to B's parent record
  - Exercise a physics-informed A0 -> {B, A1}: an interrupted A0 is refused to resume under other fixed values and resumes
    under the Dataset's; an A0 whose predicted states are refused once its physics weights are positive diverges with its
    committed loss state, and a fresh B under other fixed values than its handoff fails at the restore
  - Exercise a B whose gradient or loss turns non-finite in the first group of its second epoch: it validates and publishes
    the receipt its A1 trains on
  - Exercise mirroring, start-state noise, the water bound and averaged weights together: B and A1 start from A0's averaged
    winner with its saved optimizer state, and an interrupted A0 and B end in the state of uninterrupted ones
  - Exercise the rollout variants of a finished U-RNO on its validation cases through the command
  - Exercise one real A0 Optuna trial whose study signature equals the dry run's and whose trial and history validate

Design principles:
  - Persisted PT data and explicit conditioning survive canonical source removal

This module does NOT:
  - Train production campaigns or replace focused unit contracts
"""

from __future__ import annotations

import copy
import json
import math
from typing import TYPE_CHECKING, Any

import pytest
import torch
import yaml
from support import configs, optuna_trials, run_state
from support.generation_fixtures import successful_source_case
from support.scaling import tensorizer_spec
from support.transient_package import assert_same_stored_case
from torch.optim.adamw import AdamW

from src import analysis, common, datasets, experiments, generation, learning
from src.analysis.artifacts import analysis_artifact_transient as artifact_transient
from src.datasets.packages import dataset_packages_selection as selection
from src.domain.physics import domain_physics_transient_drying as drying
from src.experiments import experiments_matched_budget as matched_budget
from src.experiments import experiments_wandb_schema as wandb_schema
from src.experiments.cli import cli_rollout_variants, cli_train
from src.experiments.config import experiments_config_transient_plan as transient_plan
from src.learning.inference import learning_inference_transient as transient_inference
from src.learning.transient import learning_transient_adapter as transient_adapter
from src.learning.transient import learning_transient_handoff as handoff
from src.learning.transient import learning_transient_start_noise as start_noise

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

pytestmark = pytest.mark.integration
_LR_SCALE = 0.5
# K of the interrupted B: its K x N transitions outlast its first group (at most two windows of two transitions),
# and the resumed B still finishes in seconds.
_INTERRUPTED_K = 3
# K and FNO width of the scaled-schedule lifecycle: two passes still leave B work after its first group, and four modes and
# channels on the 16 x 16 grid keep real updates on both sides of its interruption.
_SCALED_K = 2
_SCALED_WIDTH = 4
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
    rollout = datasets.contracts.transient.TransientSamplingSpec.from_mapping(
        {"mode": "rollout_window", "rollout_length_h": 2.0, "window_stride_h": 1.0, "window_offset_h": 0.0}
    )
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


def _authored_plan(
    *,
    train_dataset: str,
    destination: Path,
    model_kind: str = "fno",
    device: str = "cuda",
    budget_epochs: int = 1,
    lr_scale: float = 1.0,
    width: int = 8,
    physics: dict[str, Any] | None = None,
    horizons_h: Sequence[float] = (2.0,),
    options: bool = False,
) -> Path:
    """
    Write one compact test-owned authored A0/B/A1 plan with ``width`` hidden channels; B adds ``horizons_h`` in equal budget shares.

    The FNO keeps ``width`` Fourier modes per axis and trains on windows; the U-RNO keeps the 8 modes its schedule needs at
    least and trains on whole trajectories. ``options`` turns on mirroring, start-state noise, the water bound and averaged
    weights and lets the network predict the next state.
    """
    raw = configs.transient_matched_config(model_kind=model_kind, seed=9)
    if options:
        raw["data"]["mirror"] = raw["model"]["nonnegative_water"] = True
        raw["model"]["output"] = "state"
        raw["training"]["weight_average"] = 0.5
        raw["training"]["a0"]["start_state_noise"] = 0.5
    if physics is not None:
        raw["loss"]["physics"] = physics
    raw["run"].update({"device": device, "deterministic": False})
    raw["data"].update(
        {
            "train_dataset": train_dataset,
            "material_ood_datasets": [],
        }
    )
    raw["training"]["units_per_update"] = 2
    sizes = {"n_modes": [width, width], "n_layers": 1} if model_kind == "fno" else {"modes_x": 8, "modes_y": 8}
    raw["model"]["params"].update({**sizes, "hidden_channels": width, "lifting_channel_ratio": 1, "projection_channel_ratio": 1})
    raw["tracking"]["wandb"]["mode"] = "disabled"
    raw["training"]["a0"]["budget_epochs"] = budget_epochs  # the one K: A0's passes and B's K x N transitions
    windows = {"mode": "rollout_window", "rollout_length_h": 2.0, "window_stride_h": 1.0, "window_offset_h": 0.0}
    raw["training"]["b"].update(
        {
            "lr_scale": lr_scale,
            "sampling": windows if model_kind == "fno" else {"mode": "trajectory", "rollout_length_h": 2.0},
            "curriculum": {"lengths_h": list(horizons_h), "milestone_fractions": [index / len(horizons_h) for index in range(len(horizons_h))]},
        }
    )
    raw["training"]["a1"].update({"lr_scale": lr_scale})
    return configs.write_config(destination.parent / destination.stem, raw)  # a canonical tree below the destination stem


def _assert_curated_series_are_produced(run_dir: Path, *, cuda: bool) -> None:
    """Find every curated W&B source key in the stage's local history and every projected ``selected/`` key in its selected metrics."""
    config = experiments.run.validate_completed_run(run_dir)["config"]
    evaluation = config["evaluation"]
    definitions = experiments.tracking.automatic_history_metric_definitions(
        evaluation["metrics"],
        objective_id=str(evaluation["objective"]["id"]),
        physics_training_enabled=config["loss"]["physics"]["enabled"],
        physics_monitor_enabled=False,
        cuda_enabled=cuda,
        task_id="transient_drying",
        rollout_curriculum="curriculum" in config["training"],  # only the self-fed Stage B fills the curriculum series
        weight_average_enabled=config["training"]["weight_average"] is not None,
    )
    persisted = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    produced = set().union(*persisted["epochs"], *persisted["validations"])
    selected = experiments.run.read_run_summary(run_dir)["selected_metrics"]
    assert {definition.source_key for definition in definitions} <= produced
    selected_keys = {wandb_schema.selected_summary_key(definition.source_key) for definition in definitions} - {None}
    assert selected_keys <= set(selected)


@pytest.mark.parametrize(("model_kind", "device"), [pytest.param("fno", "cuda", marks=_CUDA_REQUIRED), ("urno", "cpu")])
def test_transient_a0_b_a1_lifecycle(transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, model_kind: str, device: str) -> None:
    """Run one public A0/B/A1 lifecycle from persisted source cases: an FNO on CUDA, a U-RNO with its hidden states on CPU."""
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    plan_path = _authored_plan(
        train_dataset=transient_package["train_dataset"],
        destination=root / f"technical_{model_kind}.yaml",
        model_kind=model_kind,
        device=device,
    )

    outcome = experiments.run.run_experiment(plan_path, device=device, output_root=root / "03_experiments")
    a0_dir = outcome["stage_runs"]["a0"]
    b_dir = outcome["stage_runs"]["b"]
    a1_dir = outcome["stage_runs"]["a1"]
    a0 = experiments.run.validate_completed_run(a0_dir)
    b = experiments.run.validate_completed_run(b_dir)
    a1 = experiments.run.validate_completed_run(a1_dir)
    a_summary = experiments.run.read_run_summary(a0_dir)
    b_summary = experiments.run.read_run_summary(b_dir)
    a1_summary = experiments.run.read_run_summary(a1_dir)
    resolution = outcome["device_resolution"]

    assert outcome["run_dir"] == a1_dir
    # Each stage is its own leaf below the shared branch directory.
    assert (a0_dir.name, b_dir.name, a1_dir.name) == ("a0", "b", "a1")
    assert (a0["best_checkpoint"]["payload_kind"], b["best_checkpoint"]["payload_kind"], a1["best_checkpoint"]["payload_kind"]) == (
        "full",
        "evaluation",
        "evaluation",
    )
    assert (a0_dir / "history.json").is_file()
    manifest = handoff.validate_stage_a_handoff(
        a0_dir / handoff.HANDOFF_DIRECTORY,
        target_config=b["config"],
        expected_source_run_name=a0["config"]["run"]["name"],
    )
    assert manifest["model_kind"] == model_kind
    assert b_summary["status"] == "completed"
    # Only B draws rollout horizons, so only B derives a curriculum seed and records a terminal curriculum.
    assert a_summary["seed_plan"] == a1_summary["seed_plan"] == {key: value for key, value in b_summary["seed_plan"].items() if key != "curriculum_b"}
    assert "curriculum_b" in b_summary["seed_plan"]
    assert "terminal_curriculum" not in a_summary
    assert "terminal_curriculum" not in a1_summary
    # A0 trains K passes in units, B K x N supervised transitions (K = 1 here), A1 exactly B's receipt; each ends at point 20.
    a0_budget, b_budget, a1_budget = (summary["terminal_budget"] for summary in (a_summary, b_summary, a1_summary))
    assert a0_budget["unit"] == "units"
    assert a0_budget["units"] >= a0_budget["total"]
    assert b_budget["unit"] == a1_budget["unit"] == "supervised_transitions"
    assert b_budget["total"] == b_summary["training_units"]["full_set_transitions"] > 0
    assert b_budget["supervised_transitions"] >= b_budget["total"]
    assert a1_budget["total"] == b_budget["supervised_transitions"]
    assert a1_budget["supervised_transitions"] >= a1_budget["total"]
    assert a0_budget["validated_point"] == b_budget["validated_point"] == a1_budget["validated_point"] == 20
    # The pair's one GPU model is B's, recorded in its receipt, and A1 trained on it.
    receipt = json.loads((b_dir / "b_train_budget_receipt.json").read_text(encoding="utf-8"))
    assert receipt["device"] == handoff.device_evidence(resolution.as_dict())
    assert b_summary["terminal_controller"]["best_within_budget_metric"] == b_summary["best_metric"]
    assert b_summary["terminal_controller"]["best_within_budget_epoch"] + 1 == b_summary["best_epoch"]
    assert b_summary["global_step"] == b_summary["terminal_controller"]["post_handoff_optimizer_steps"] >= 1
    assert a_summary["global_step"] >= 1
    assert b_summary["terminal_curriculum"]["draw_index"] > 0
    assert b_summary["terminal_curriculum"]["max_horizon_h"] == 2.0
    assert receipt["time_steps_h"] == [1.0]
    assert len(json.loads((b_dir / "history.json").read_text(encoding="utf-8"))["epochs"]) == 1
    assert (b_dir / "teacher_handoff_manifest.json").is_file()
    assert (b_dir / "b_train_budget_receipt.json").is_file()
    assert a1_summary["status"] == "completed"
    assert a1_summary["terminal_controller"]["matched_receipt_sha256"] is not None
    for stage_dir in (a0_dir, b_dir, a1_dir):
        _assert_curated_series_are_produced(stage_dir, cuda=device == "cuda")
    assert a1["config"]["training"]["teacher_handoff"]["source_run_name"] == a0["config"]["run"]["name"]
    assert b["config"]["training"]["teacher_handoff"]["source_run_name"] == a0["config"]["run"]["name"]
    if model_kind == "urno":
        _assert_rollout_variants_of_the_validation_cases(a0_dir, a0)
    _assert_the_completed_a0_rolls_out(transient_package, a0_dir=a0_dir, config=a0["config"])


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


def test_a0_optuna_trial_records_the_dry_run_signature_and_validates_its_history(
    transient_package: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-trial A0 study binds the Dataset evidence of its dry run; its trial is admitted with its epoch history."""
    monkeypatch.setenv("STORAGE_ROOT", str(transient_package["root"]))
    request = configs.optuna_transient_a0_config()
    request["study"]["n_trials"] = 1
    request["experiment"]["data"]["train_dataset"] = transient_package["train_dataset"]
    request["experiment"]["training"]["a0"]["budget_epochs"] = 1
    request["search_space"] = {"optimizer.lr": {"name": "learning_rate", "kind": "float", "low": 1.0e-3, "high": 2.0e-3, "log": True}}

    completed = optuna_trials.run_one_trial_study(request, directory=tmp_path)

    (completed["run_dir"] / "history.json").unlink()
    with pytest.raises(experiments.run.RunLifecycleError, match="history"):
        experiments.run.validate_completed_run(completed["run_dir"])


def _saved_learning_rates(run_dir: Path) -> tuple[float, float]:
    """Return the optimizer group rate and the schedule's start rate saved in one leaf's last checkpoint."""
    checkpoint = torch.load(run_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert checkpoint["scheduler_state_dict"]["kind"] == "cosine"
    return float(checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"]), float(checkpoint["scheduler_state_dict"]["start_rate"])


def _adam_steps(optimizer_state: Mapping[str, Any]) -> set[float]:
    """Return the distinct AdamW step counters of one optimizer state."""
    return {float(parameter_state["step"]) for parameter_state in optimizer_state["state"].values()}


def _assert_evaluation_refused(run_dir: Path, status: str) -> None:
    """Refuse a really published non-completed run for execution and saved-artifact evaluation."""
    assert experiments.run.read_run_summary(run_dir)["status"] == status
    resume_message = rf"{status}.*Resume the run to completion"
    with pytest.raises(experiments.run.RunLifecycleError, match=resume_message):
        experiments.run.validate_evaluable_run(run_dir)
    with pytest.raises(experiments.run.RunLifecycleError, match=resume_message):
        analysis.evaluation.artifact_loader.load_run_artifacts(run_dir)


def _interrupt_training(*_args: Any, **_kwargs: Any) -> Any:
    """Stand in for the training loop and raise the interruption a user signal produces."""
    message = "synthetic interruption"
    raise KeyboardInterrupt(message)


def _exhausted_memory(*_args: Any, **_kwargs: Any) -> Any:
    """Stand in for the first step after the terminal checkpoints, here one that exhausts host memory."""
    message = "DefaultCPUAllocator: can't allocate memory"
    raise MemoryError(message)


def _contradicted_split(*_args: Any, **_kwargs: Any) -> Any:
    """Stand in for the split resolution of a Dataset that changed since a run saved its split."""
    message = "Saved split does not match the current Dataset manifests, partition, evaluation membership or item expansion."
    raise ValueError(message)


def _files(directory: Path) -> dict[Path, bytes]:
    """Return the bytes of every file below ``directory``."""
    return {path: path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()}


def _assert_refused(run_dir: Path, capsys: pytest.CaptureFixture[str], command: Sequence[str], reason: str) -> None:
    """Run ``command``, which must fail to continue ``run_dir``, name ``reason`` and leave every file below it unchanged."""
    before = _files(run_dir)
    capsys.readouterr()
    assert cli_train.main(list(command)) == 1
    assert reason in capsys.readouterr().err
    assert _files(run_dir) == before


def _stage_dir(plan_path: Path, output_root: Path, stage: transient_plan.MatchedStageName) -> Path:
    """Return the leaf of one stage of an authored plan below ``output_root``."""
    raw = experiments.config.loader.load_authored_config(plan_path)
    source = experiments.config.naming.config_source_from_path(plan_path)
    plan = transient_plan.resolve_matched_a1_b_plan(raw, source=source, output_root=output_root)
    return common.paths.resolve_config_run_dir(plan.stage(stage), output_root=output_root)


def _interrupting_the_second_group() -> Callable[..., Any]:
    """Return the training loop's group training, interrupted at its second call, after the first committed group."""
    real_groups = learning.training.loop.train_update_groups
    calls = [0]

    def interrupt_the_second_group(*args: Any, **kwargs: Any) -> Any:
        # Each call trains up to the next stage event, and the first event publishes the last checkpoint.
        calls[0] += 1
        if calls[0] == 2:
            message = "synthetic interruption after the first committed group"
            raise KeyboardInterrupt(message)
        return real_groups(*args, **kwargs)

    return interrupt_the_second_group


def _a1_trains_on_the_receipt_b_published(
    plan_path: Path, output_root: Path, b_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Train A1 on the receipt B published when its saved config continued it to its end.

    Without the receipt A1's plan is refused and starts no A1. A1 writes only its own copy. An A1 that failed after its
    terminal last checkpoint is continued by the same command, which then only finalizes it, and keeps the failure in its
    status history.
    """
    b_receipt = b_dir / matched_budget.RECEIPT_NAME
    published = b_receipt.read_bytes()
    plan_a1 = (str(plan_path), "--train-stages", "a1")
    b_receipt.unlink()
    _assert_refused(b_dir.parent, capsys, plan_a1, "B budget receipt is absent")  # B's leaf and the place of A1's
    b_receipt.write_bytes(published)
    b_leaf = _files(b_dir)
    with monkeypatch.context() as interruption:
        interruption.setattr(learning.training.loop, "train_update_groups", _interrupting_the_second_group())
        with pytest.raises(KeyboardInterrupt):
            experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root, train_stages=("a1",))
    a1_dir = _stage_dir(plan_path, output_root, "a1")
    assert (a1_dir / matched_budget.RECEIPT_NAME).read_bytes() == published
    with monkeypatch.context() as exhausted:
        exhausted.setattr(learning.training.history, "best_validation", _exhausted_memory)
        capsys.readouterr()
        assert cli_train.main(list(plan_a1)) == 1
    assert "can't allocate memory" in capsys.readouterr().err
    failed = experiments.run.read_run_summary(a1_dir)
    assert failed["status"] == "failed"
    assert cli_train.main(list(plan_a1)) == 0
    completed = experiments.run.validate_completed_run(a1_dir)["summary"]
    assert completed["training_work"] == failed["training_work"]
    assert [entry["status"] for entry in completed["status_history"]][-3:] == ["failed", "running", "completed"]
    assert (a1_dir / matched_budget.RECEIPT_NAME).read_bytes() == published
    assert _files(b_dir) == b_leaf


def _physics_plan(transient_package: Mapping[str, Any], name: str, *, model_kind: str = "fno") -> tuple[Path, dict[str, Any]]:
    """Write the compact physics-informed CPU plan ``name`` (two A0 passes, all of them warm-up); return it and the Dataset's fixed values."""
    root = transient_package["root"]
    plan_path = _authored_plan(
        train_dataset=transient_package["train_dataset"],
        destination=root / f"{name}.yaml",
        model_kind=model_kind,
        device="cpu",
        budget_epochs=2,
        width=4,
        physics=configs.transient_physics(warmup_share=1.0),
    )
    fixed = datasets.packages.reproduction.dataset_scientific_fixed_values("transient_drying", transient_package["train_dataset"], storage_root=root)
    return plan_path, fixed


def _other_fixed_values(context: pytest.MonkeyPatch, fixed: Mapping[str, Any]) -> None:
    """Let the training Dataset record another h_fg than the one its runs were trained with."""
    other = {**fixed, "h_fg": 1.01 * fixed["h_fg"]}
    context.setattr(datasets.packages.reproduction, "dataset_scientific_fixed_values", lambda *_args, **_kwargs: dict(other))


@pytest.mark.parametrize("model_kind", ["fno", "urno"])
def test_physics_informed_a0_b_a1_trains_the_drying_residuals_with_the_dataset_fixed_values(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, model_kind: str
) -> None:
    """
    A PI plan trains every residual term on CPU: A0 ramps its weights, B and A1 apply the targets, the loss state holds the fixed values.

    A0 is interrupted after its first committed group; its resume under other fixed values than its checkpoint holds is
    refused and leaves it unchanged, and its resume under the Dataset's values completes it.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    plan_path, fixed = _physics_plan(transient_package, f"physics_{model_kind}", model_kind=model_kind)
    output_root = root / "03_experiments"
    with monkeypatch.context() as interruption:
        interruption.setattr(learning.training.loop, "train_update_groups", _interrupting_the_second_group())
        with pytest.raises(KeyboardInterrupt):
            experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root, train_stages=("a0",))
    a0_dir = _stage_dir(plan_path, output_root, "a0")
    before = _files(a0_dir)
    with monkeypatch.context() as other_values:
        _other_fixed_values(other_values, fixed)
        with pytest.raises((ValueError, RuntimeError), match="other fixed physical values"):
            experiments.run.run_experiment(a0_dir / "config.yaml", resume=a0_dir)
    assert _files(a0_dir) == before
    assert experiments.run.run_experiment(a0_dir / "config.yaml", resume=a0_dir)["result"]["status"] == "completed"
    outcome = experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root, train_stages=("b", "a1"))
    terms = learning.losses.factory.TRANSIENT_PHYSICS_TERMS
    for stage in ("a0", "b", "a1"):
        stage_dir = outcome["stage_runs"][stage]
        assert experiments.run.read_run_summary(stage_dir)["status"] == "completed"
        epochs = json.loads((stage_dir / "history.json").read_text(encoding="utf-8"))["epochs"]
        # Every term has the target 0.5, so each epoch's last group applied one weight to all of them.
        (first,), (final,) = ({epoch[f"physics/train/{term}_weight"] for term in terms} for epoch in (epochs[0], epochs[-1]))
        if stage == "a0":
            assert 0.0 <= first < final < 0.5
            # Both trajectories form the U-RNO's one group per pass, so its first pass is the group at the ramp's zero.
            assert (first == 0.0) is (model_kind == "urno")
        else:
            assert first == final == 0.5
        assert all(epochs[-1][f"physics/train/loss_{term}"] > 0.0 for term in terms)
        _assert_curated_series_are_produced(stage_dir, cuda=False)
        best = torch.load(common.paths.resolve_best_checkpoint_file(stage_dir), map_location="cpu", weights_only=False)
        saved = best["loss_state_dict"]["_extra_state"]["fixed_values"]
        assert saved == {key: fixed[key] for key in saved}
        assert set(saved) < set(fixed)


def _averaged_weights_win(context: pytest.MonkeyPatch) -> None:
    """Give every averaged model an objective below any real one that falls with its updates, so the average wins and the last point is the best."""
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


def test_with_every_option_b_and_a1_start_from_the_averaged_winner_and_a0_and_b_resume_exactly(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    B and A1 start from the averaged weights A0's best holds, with the optimizer state saved beside them, and add no noise.

    An A0 and a B interrupted after their first group end in the state of uninterrupted ones: weights, optimizer, average,
    mirror decisions and noise stream. The noise is fitted on the Train cases.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    plan_path = _authored_plan(
        train_dataset=transient_package["train_dataset"],
        destination=root / "options_fno.yaml",
        device="cpu",
        budget_epochs=2,
        width=4,
        options=True,
    )
    _averaged_weights_win(monkeypatch)
    fit, train_groups = start_noise.fit_increment_std, learning.training.loop.train_update_groups
    fitted: list[list[str]] = []
    first_states: dict[str, dict[str, Any]] = {}

    def fitting(cases: Iterable[Any], **kwargs: Any) -> Any:
        seen = list(cases)
        fitted.append([case.package_case_id for case in seen])
        return fit(seen, **kwargs)

    def recording(model: torch.nn.Module, loader: Any, optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()["state"]}
        first_states.setdefault(kwargs["adapter"].spec.controller.arm, copy.deepcopy(state))
        return train_groups(model, loader, optimizer, *args, **kwargs)

    def saved(run_dir: Path, role: str) -> dict[str, Any]:
        return torch.load(run_dir / f"{role}_checkpoint.pt", map_location="cpu", weights_only=False)

    def resumed_after_its_first_group(stage: transient_plan.MatchedStageName) -> Path:
        with monkeypatch.context() as interruption:
            interruption.setattr(learning.training.loop, "train_update_groups", _interrupting_the_second_group())
            with pytest.raises(KeyboardInterrupt):
                experiments.run.run_experiment(plan_path, device="cpu", output_root=root / "options_resumed", train_stages=(stage,))
        run_dir = _stage_dir(plan_path, root / "options_resumed", stage)
        assert saved(run_dir, "last")["global_step"] == 1
        assert experiments.run.run_experiment(run_dir / "config.yaml", resume=run_dir)["result"]["status"] == "completed"
        return run_dir

    with monkeypatch.context() as observed:
        observed.setattr(start_noise, "fit_increment_std", fitting)
        observed.setattr(learning.training.loop, "train_update_groups", recording)
        stages = experiments.run.run_experiment(plan_path, device="cpu", output_root=root / "options_full")["stage_runs"]
    assert fitted == [transient_package["case_partition"]["train"]]  # A0 alone fits the noise

    winner, terminal = saved(stages["a0"], "best"), saved(stages["a0"], "last")
    assert winner["best_weights"] == "averaged"
    # The last point is the best, so the last checkpoint holds the current weights beside which the average won.
    assert winner["global_step"] == terminal["global_step"]
    weights = {name for name, value in winner["model_state_dict"].items() if torch.is_tensor(value)}
    assert not any(torch.equal(winner["model_state_dict"][name], terminal["model_state_dict"][name]) for name in weights)
    for arm in ("B", "A1"):
        assert all(torch.equal(first_states[arm]["model"][name], winner["model_state_dict"][name]) for name in weights)
        _assert_item_equal(first_states[arm]["optimizer"], winner["optimizer_state_dict"]["state"])

    for stage in ("a0", "b"):
        full, resumed = saved(stages[stage], "last"), saved(resumed_after_its_first_group(stage), "last")
        for key in ("model", "optimizer", "weight_average", "train_sampler", "loss"):
            _assert_item_equal(full[f"{key}_state_dict"], resumed[f"{key}_state_dict"])
        for key in ("best_metric", "best_weights", "objective_history"):
            assert full[key] == resumed[key]
        if stage == "a0":
            assert torch.equal(full["adapter_state_dict"]["start_state_noise"], resumed["adapter_state_dict"]["start_state_noise"])
    assert "start_state_noise_a0" in experiments.run.read_run_summary(stages["a0"])["seed_plan"]
    assert set(terminal["train_sampler_state_dict"]["mirrored"]) == {True, False}
    for stage, stage_dir in stages.items():
        last = saved(stage_dir, "last")
        assert ("start_state_noise" in last["adapter_state_dict"]) is (stage == "a0")
        assert last["train_sampler_state_dict"]["mirrored"]
        assert saved(stage_dir, "best")["best_weights"] == last["best_weights"] == "averaged"
        validations = json.loads((stage_dir / "history.json").read_text(encoding="utf-8"))["validations"]
        recorded = {"weight_average/objective_current", "weight_average/objective_averaged", "id/bounds/w_surf/clamped_cells"}
        assert all(recorded <= set(record) for record in validations)
        _assert_curated_series_are_produced(stage_dir, cuda=False)


def test_a_physics_informed_a0_diverging_in_its_second_group_keeps_its_loss_state_and_b_refuses_other_values(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A refusal of the predicted states in A0's second group, the first with positive physics weights, ends A0 as a divergence.

    The failed group never commits, so A0's terminal last checkpoint keeps the warm-up position of the first group, whose
    weights were zero, and the fixed values; the diverged A0 still branches, and a fresh B under other fixed values than
    its handoff holds fails at the restore of that handoff.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    plan_path, fixed = _physics_plan(transient_package, "diverging_physics_fno")
    output_root = root / "03_experiments"

    def refused(*_args: Any, **_kwargs: Any) -> Any:
        # No residual is evaluated while every warm-up weight is zero, so the first call comes in the second group.
        message = "synthetic refusal of the predicted states"
        raise drying.DryingDomainError(message)

    with monkeypatch.context() as refusal:
        refusal.setattr(drying, "boundary_residuals", refused)
        a0_dir = experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root, train_stages=("a0",))["run_dir"]
    outcome = experiments.run.read_run_summary(a0_dir)["training_outcome"]
    assert outcome["status"] == "diverged"
    assert "refused the predicted states: synthetic refusal" in outcome["divergence"]
    last = torch.load(a0_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert (last["global_step"], float(last["loss_state_dict"]["current_epoch"])) == (1, 0.0)
    assert last["loss_state_dict"]["_extra_state"]["fixed_values"] == {
        key: fixed[key] for key in last["loss_state_dict"]["_extra_state"]["fixed_values"]
    }
    with monkeypatch.context() as other_values:
        _other_fixed_values(other_values, fixed)
        with pytest.raises((ValueError, RuntimeError), match="other fixed physical values"):
            experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root, train_stages=("b",))
    b_summary = experiments.run.read_run_summary(_stage_dir(plan_path, output_root, "b"))
    assert b_summary["status"] == "failed"
    assert "other fixed physical values" in b_summary["error"]


@pytest.mark.parametrize(("spoiled", "reason"), [("gradient", "gradients are non-finite"), ("loss", "non-finite before backward")])
def test_a_b_diverging_in_the_first_group_of_its_next_epoch_ends_at_its_last_committed_group_and_publishes_its_receipt(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, spoiled: str, reason: str
) -> None:
    """
    A non-finite gradient, like a non-finite loss, in the first group of B's second epoch ends B at the end of its first.

    The failed group had drawn its rollout horizons, but it never commits: sampler and curriculum return to the state of the
    first epoch's end, which its history record and the best checkpoint hold. The diverged B publishes the receipt on which
    A1 trains.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    plan_path = _authored_plan(
        train_dataset=transient_package["train_dataset"],
        destination=root / "diverging_b.yaml",
        device="cpu",
        budget_epochs=_SCALED_K,
        width=_SCALED_WIDTH,
    )
    real_losses = transient_adapter.TransientTrainingAdapter.unit_losses

    def spoiling(adapter: Any, *args: Any, **kwargs: Any) -> Iterator[Any]:
        controller = adapter.spec.controller
        for share in real_losses(adapter, *args, **kwargs):
            # One group of both windows is an epoch of B, so the group after its first committed one opens the second epoch.
            if (controller.arm, controller.post_handoff_optimizer_steps) == ("B", 1):
                if spoiled == "gradient":
                    share.components["total"].register_hook(lambda gradient: gradient * math.nan)
                else:
                    share.components["total"] = share.components["total"] * math.nan
            yield share

    with monkeypatch.context() as divergence:
        divergence.setattr(transient_adapter.TransientTrainingAdapter, "unit_losses", spoiling)
        stages = experiments.run.run_experiment(plan_path, device="cpu", output_root=root / "03_experiments")["stage_runs"]

    b, a1 = (experiments.run.validate_completed_run(stages[stage]) for stage in ("b", "a1"))
    outcome, last = b["summary"]["training_outcome"], b["last_checkpoint"]
    assert (outcome["status"], reason in outcome["divergence"]) == ("diverged", True)
    sampler = last["train_sampler_state_dict"]
    assert (sampler["epoch"], sampler["cursor"], last["global_step"]) == (0, sampler["size"], 1)
    assert last["adapter_state_dict"]["curriculum"] == b["best_checkpoint"]["adapter_state_dict"]["curriculum"]
    receipt = json.loads((stages["b"] / matched_budget.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["b_status"] == "diverged"
    assert receipt["last_checkpoint_sha256"] == b["summary"]["last_checkpoint_sha256"]
    assert receipt["b_validations"] == [
        [entry["validation/point"], entry["budget/supervised_transitions"]]
        for entry in json.loads((stages["b"] / "history.json").read_text(encoding="utf-8"))["validations"]
    ]
    # The summary the producer writes is its checkpoint's: readers check its digest instead of the values.
    assert (b["summary"]["global_step"], b["summary"]["completed_epoch"]) == (last["global_step"], last["completed_epoch"])
    assert b["summary"]["terminal_budget"] == last["budget_state_dict"]
    assert a1["summary"]["terminal_budget"]["supervised_transitions"] == receipt["supervised_transitions"] > 0


def test_matched_b_restarts_its_schedule_at_the_scaled_a0_start_rate(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    A fresh B starts its own cosine at lr_scale times A0's start rate and keeps A0's Adam step counters; a resume continues it.

    The matched A0 handoff best keeps full training state without schedule state. B is
    interrupted after its first committed group, refused for evaluation while interrupted,
    resumed on its full identity to the end of its budget, and then never extended. While its
    A0 was trained by other training code, a Dataset contradicts its saved split, its last
    checkpoint does not restore, its history is another run's, its summary has an earlier schema,
    or the job runs on another GPU type, in another image or with other packages, the plan names
    that reason and leaves B unchanged. B continued to its end by its saved config publishes its
    receipt, an interrupted continuation none; A1 trains on that receipt and writes only its own copy.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    plan_path = _authored_plan(
        train_dataset=transient_package["train_dataset"],
        destination=root / "scaled_fno.yaml",
        device="cpu",
        budget_epochs=_SCALED_K,
        lr_scale=_LR_SCALE,
        width=_SCALED_WIDTH,
    )
    output_root = root / "03_experiments"
    a0_dir = experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root, train_stages=("a0",))["run_dir"]
    teacher = torch.load(a0_dir / handoff.HANDOFF_DIRECTORY / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    assert teacher["payload_kind"] == "full"
    assert teacher["scheduler_state_dict"] is None
    start_rate = float(experiments.config.loader.load_yaml(common.paths.resolve_run_config_path(a0_dir))["optimizer"]["lr"])
    _assert_curated_series_are_produced(a0_dir, cuda=False)  # the CPU run of a real A0 checks the producers where no GPU is needed

    with monkeypatch.context() as interruption:
        interruption.setattr(learning.training.loop, "train_update_groups", _interrupting_the_second_group())
        with pytest.raises(KeyboardInterrupt):
            experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root, train_stages=("b",))
    b_dir = _stage_dir(plan_path, output_root, "b")
    _assert_evaluation_refused(b_dir, "interrupted")
    # The first group ran at the scaled stage start rate (p = 0), whatever rate A0's cosine had reached at its best; the
    # checkpoint holds that start rate and the cosine rate at the fraction of K x N transitions the group committed.
    b_last = torch.load(b_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    progress = b_last["budget_state_dict"]["supervised_transitions"] / b_last["budget_state_dict"]["total"]
    assert 0.0 < progress < 1.0
    scaled = start_rate * _LR_SCALE
    assert _saved_learning_rates(b_dir) == pytest.approx((scaled * (1.0 + math.cos(math.pi * progress)) / 2.0, scaled), rel=1e-3)
    assert b_last["global_step"] == 1
    assert _adam_steps(b_last["optimizer_state_dict"]) == {step + 1 for step in _adam_steps(teacher["optimizer_state_dict"])}
    # B counts its own work from zero; A0's committed groups are not carried across the handoff.
    first_work = experiments.run.read_run_summary(b_dir)["training_work"]
    assert first_work["optimizer_steps"] == 1
    assert first_work["gradient_predictions"] > 0

    plan_b = (str(plan_path), "--train-stages", "b")

    with monkeypatch.context() as drift:
        # An A0 trained by other training code is no valid teacher for continuing B, whether its plan or its saved config does.
        run_state.drift_training_code(drift, "transient_drying")
        for command in (plan_b, ("--resume", str(b_dir))):
            _assert_refused(b_dir, capsys, command, "training_transient_drying implementation changed")
    summary_path = common.paths.resolve_run_summary_path(b_dir)
    recorded = summary_path.read_bytes()
    summary = json.loads(recorded)
    summary["runtime_sessions"][0].update(device_type="cuda", cuda_device_name="NVIDIA RTX 6000 Ada Generation")
    common.serialization.atomic_write_json(summary_path, summary)
    _assert_refused(b_dir, capsys, plan_b, "Run it on that GPU type")
    # An attempt history of an earlier summary schema.
    common.serialization.atomic_write_json(summary_path, {key: value for key, value in json.loads(recorded).items() if key != "duration_contract"})
    _assert_refused(b_dir, capsys, plan_b, "earlier summary schema")
    summary_path.write_bytes(recorded)
    environment = learning.training.checkpoint.numerical_environment_identity()
    # A0 is read in another image, but B continues only in its own; with another package version A0 is not read either.
    for key in ("sif_sha256", "numpy"):
        with monkeypatch.context() as job:
            job.setattr(learning.training.checkpoint, "numerical_environment_identity", lambda key=key: {**environment, key: "0" * 64})
            _assert_refused(b_dir, capsys, plan_b, f"differs in {key}")
    with monkeypatch.context() as changed:
        changed.setattr(datasets.preprocessing.splits, "resolve_split", _contradicted_split)
        _assert_refused(b_dir, capsys, plan_b, "Saved split does not match the current Dataset")
    # A history of another run, and a last checkpoint whose loss state holds an unexpected key, which only the full restore finds.
    history_path = learning.training.history.history_path(b_dir)
    history = history_path.read_bytes()
    common.serialization.atomic_write_json(history_path, {**json.loads(history), "run_name": "another_run"})
    _assert_refused(b_dir, capsys, plan_b, "Training history schema, task, run")
    history_path.write_bytes(history)
    last_path = b_dir / "last_checkpoint.pt"
    restorable = last_path.read_bytes()
    common.serialization.atomic_torch_save({**b_last, "loss_state_dict": {**b_last["loss_state_dict"], "unexpected": torch.zeros(1)}}, last_path)
    _assert_refused(b_dir, capsys, plan_b, "Unexpected key")
    last_path.write_bytes(restorable)
    with monkeypatch.context() as interruption:
        interruption.setattr(learning.training.loop, "train_loop", _interrupt_training)
        with pytest.raises(KeyboardInterrupt):
            experiments.run.run_experiment(b_dir / "config.yaml", resume=b_dir)
    _assert_evaluation_refused(b_dir, "interrupted")
    assert not (b_dir / matched_budget.RECEIPT_NAME).exists()  # an unfinished B has no receipt
    resumed = experiments.run.run_experiment(b_dir / "config.yaml", resume=b_dir)

    assert resumed["result"]["status"] == "completed"
    summary = experiments.run.read_run_summary(b_dir)
    assert summary["training_outcome"]["status"] == "completed"
    budget = summary["terminal_budget"]
    assert budget["supervised_transitions"] >= budget["total"] == _SCALED_K * summary["training_units"]["full_set_transitions"]
    assert summary["training_work"]["optimizer_steps"] > first_work["optimizer_steps"]
    # The resume continues B's own cosine from its saved start rate and never rescales it.
    assert _saved_learning_rates(b_dir)[1] == pytest.approx(start_rate * _LR_SCALE)
    experiments.run.validate_completed_run(b_dir)
    # The finished B has spent its budget: it is never extended.
    with pytest.raises(experiments.run.RunLifecycleError, match="never extended"):
        experiments.run.run_experiment(b_dir / "config.yaml", resume=b_dir)
    # Continued to its end by its saved config, B published its receipt, the one A1 trains on.
    _a1_trains_on_the_receipt_b_published(plan_path, output_root, b_dir, monkeypatch, capsys)
    # Its training curve continues from the A0 handoff; without its history the admission itself refuses the stage.
    selected = experiments.run.validate_evaluable_run(b_dir)["selected_checkpoint_sha256"]
    history = analysis.evaluation.run_discovery.stage_history(b_dir, expected_checkpoint_sha256=selected)
    assert isinstance(history, analysis.evaluation.run_discovery.StageHistory)
    a0_name = experiments.config.loader.load_yaml(common.paths.resolve_run_config_path(a0_dir))["run"]["name"]
    assert (history.stage, history.pipeline, history.start_epoch) == ("B", a0_name, teacher["best_epoch"])
    learning.training.history.history_path(b_dir).unlink()
    with pytest.raises(experiments.run.RunLifecycleError, match="history"):
        analysis.evaluation.run_discovery.stage_history(b_dir, expected_checkpoint_sha256=selected)


@pytest.mark.parametrize("model_kind", ["fno", "urno"])
def test_an_interrupted_b_resumed_with_another_memory_batch_trains_like_an_uninterrupted_b(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch, model_kind: str
) -> None:
    """
    B interrupted after its first committed group and resumed with another memory batch trains like an uninterrupted B.

    One plan under two output roots gives two B leaves of one identity. Group by group both draw the same units at the
    same committed progress and the same curriculum horizons and origins, train at the same learning rates, and commit
    the same supervised transitions; the memory batch only splits each group, so both end with the same weights. The U-RNO
    rebuilds its hidden states within every group, so nothing of them needs to survive the interruption.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    plan_path = _authored_plan(
        train_dataset=transient_package["train_dataset"],
        destination=root / f"parity_{model_kind}.yaml",
        model_kind=model_kind,
        device="cpu",
        budget_epochs=_INTERRUPTED_K,
        horizons_h=(1.0, 2.0),  # a 1 h horizon in a 2 h window also draws later origins, where the U-RNO starts from a warm state
    )
    output_roots = {"whole": root / "parity_whole", "resumed": root / "parity_resumed"}
    for output_root in output_roots.values():
        experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root, train_stages=("a0",))
    real_groups = learning.training.loop.train_update_groups
    real_begin = transient_adapter.TransientTrainingAdapter.begin_group
    draws: dict[str, list[tuple[Any, ...]]] = {"whole": [], "resumed": []}
    rates: dict[str, list[float]] = {"whole": [], "resumed": []}
    state: dict[str, Any] = {"run": "whole", "calls": 0, "interrupt_at": None, "optimizer": None}

    def recording_groups(*args: Any, **kwargs: Any) -> Any:
        state["calls"] += 1
        if state["calls"] == state["interrupt_at"]:
            message = "synthetic interruption after the first committed group"
            raise KeyboardInterrupt(message)
        state["optimizer"] = args[2]
        return real_groups(*args, **kwargs)

    def recording_begin(adapter: Any, group: Any, *, progress: float) -> None:
        real_begin(adapter, group, progress=progress)
        draws[state["run"]].append((group.items, progress, adapter._group_draws))
        rates[state["run"]].extend(param_group["lr"] for param_group in state["optimizer"].param_groups)

    with monkeypatch.context() as recording:
        recording.setattr(learning.training.loop, "train_update_groups", recording_groups)
        recording.setattr(transient_adapter.TransientTrainingAdapter, "begin_group", recording_begin)
        whole = experiments.run.run_experiment(plan_path, device="cpu", output_root=output_roots["whole"], train_stages=("b",))["run_dir"]
        state.update(run="resumed", calls=0, interrupt_at=2)
        with pytest.raises(KeyboardInterrupt):
            experiments.run.run_experiment(plan_path, device="cpu", output_root=output_roots["resumed"], train_stages=("b",))
        resumed = _stage_dir(plan_path, output_roots["resumed"], "b")
        assert 0 < len(draws["resumed"]) < len(draws["whole"])
        # The same authored plan with another B memory batch, an execution setting outside identity, continues the leaf.
        base_path = plan_path.parents[2] / "base.yaml"  # the task base the plan file extends holds its training section
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        assert base["training"]["b"]["memory_batch"] == 1
        base["training"]["b"]["memory_batch"] = 2
        base_path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
        state["interrupt_at"] = None
        experiments.run.run_experiment(plan_path, device="cpu", output_root=output_roots["resumed"], train_stages=("b",))

    assert draws["resumed"] == draws["whole"]
    assert any(origin for _, _, units in draws["whole"][1:] for windows in units for _, origin in windows)  # a warm start after the resume
    assert rates["resumed"] == pytest.approx(rates["whole"], rel=1e-12)
    b_dirs = {"whole": whole, "resumed": resumed}
    summaries = {name: experiments.run.read_run_summary(run_dir) for name, run_dir in b_dirs.items()}
    assert [session["memory_batch"] for session in summaries["resumed"]["runtime_sessions"]] == [1, 2]
    budgets = {name: {key: value for key, value in summaries[name]["terminal_budget"].items() if key != "train_seconds"} for name in b_dirs}
    assert budgets["resumed"] == budgets["whole"]
    assert summaries["resumed"]["training_work"] == summaries["whole"]["training_work"]
    assert summaries["resumed"]["terminal_curriculum"] == summaries["whole"]["terminal_curriculum"]
    last = {name: torch.load(run_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False) for name, run_dir in b_dirs.items()}
    # Another memory batch may change the weights by float32 rounding, far below the step of one group (about the learning rate, 1e-3).
    states = {name: {key: value for key, value in last[name]["model_state_dict"].items() if isinstance(value, torch.Tensor)} for name in b_dirs}
    torch.testing.assert_close(states["resumed"], states["whole"], rtol=0.0, atol=1e-6)


def test_an_a1_with_its_own_k_replays_the_finished_b_and_joins_its_comparison(
    transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A finished plan whose A1 gets another k finds its A0 and B again and trains a second A1 beside the first on B's receipt.

    The second A1 spends the same transitions in fewer updates. Interrupted after its first group it continues from its own
    saved config, and its artifact lineage and the run catalog bind it to B's parent record like the first.
    """
    root = transient_package["root"]
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    plan_path = _authored_plan(
        train_dataset=transient_package["train_dataset"],
        destination=root / "own_k.yaml",
        device="cpu",
        budget_epochs=_SCALED_K,
        width=_SCALED_WIDTH,
    )
    output_root = root / "own_k_runs"
    leaves = experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root)["stage_runs"]
    finished = {stage: _files(leaves[stage]) for stage in ("a0", "b")}
    base_path = plan_path.parents[2] / "base.yaml"  # the task base the plan file extends holds its training section
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    base["training"]["a1"]["units_per_update"] = 4  # all four units of an epoch, against the plan's 2
    base_path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")

    with monkeypatch.context() as interruption:
        interruption.setattr(learning.training.loop, "train_update_groups", _interrupting_the_second_group())
        with pytest.raises(KeyboardInterrupt):
            experiments.run.run_experiment(plan_path, device="cpu", output_root=output_root)
    own = _stage_dir(plan_path, output_root, "a1")
    assert own == leaves["a1"].with_name("a1k-4")
    assert experiments.run.read_run_summary(own)["status"] == "interrupted"
    experiments.run.run_experiment(own / "config.yaml", resume=own, train_stages=("a1",))

    assert {stage: _files(leaves[stage]) for stage in finished} == finished
    completed = {run_dir: experiments.run.validate_completed_run(run_dir) for run_dir in (leaves["b"], leaves["a1"], own)}
    shared_work, own_work = (completed[run_dir]["summary"]["training_work"] for run_dir in (leaves["a1"], own))
    assert own_work["gradient_predictions"] == shared_work["gradient_predictions"]
    assert own_work["optimizer_steps"] < shared_work["optimizer_steps"]
    manifests = [artifact_transient._lineage(run)["matched_compute_manifest"] for run in completed.values()]
    assert len({(manifest["parent_experiment_sha256"], manifest["b_train_budget_receipt"]["receipt_sha256"]) for manifest in manifests}) == 1
    # The Evaluation admits the second A1 from its own folder and loads the network it selected.
    with experiments.run.evaluable_run_lease(own) as admitted:
        assert admitted["config"]["training"]["units_per_update"] == 4
    context = transient_inference.build_transient_inference_context(
        completed=experiments.run.validate_evaluable_run(own), device=learning.device.resolve_device("cpu").device
    )
    assert context.trained_steps_h == (1.0,)
    catalog = analysis.evaluation.run_discovery.discover_evaluation_runs(output_root)
    assert catalog.issues == ()
    (pair,) = (group for group in catalog.groups if len(group.children) > 1)
    assert {child.run_dir for child in pair.children} == {run_dir.resolve() for run_dir in completed}


def _resolved_direct_model_config(
    root: Path,
    *,
    train_dataset: str,
    model_kind: str,
) -> dict[str, Any]:
    """Derive and shrink a test-owned architecture-specific single-stage A0 config for one update."""
    raw = configs.transient_stage_a_only_config(model_kind=model_kind, seed=9)
    raw["training"]["budget_epochs"] = raw["training"]["stage_schedule"]["budget_epochs"] = 1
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
    resolved["tracking"]["wandb"]["mode"] = "disabled"
    if model_kind == "uno":
        resolved["model"]["params"].update(
            {
                "modes_x": 8,
                "modes_y": 8,
                "hidden_channels": 4,
                "n_layers": 5,
                "uno_scalings": [[1.0, 1.0], [0.5, 0.5], [1.0, 1.0], [1.0, 1.0], [2.0, 2.0]],
            }
        )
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
            curriculum_seed=None,  # a teacher-forced A0 draws no rollout horizon
        )
        model = learning.models.factory.build_model(config, device=device)
        loss = learning.losses.factory.build_training_loss(config)
        optimizer = AdamW(model.parameters(), lr=1.0e-3)
        before = [parameter.detach().clone() for parameter in model.parameters() if parameter.requires_grad]
        # The same epoch setup and update path the training loop runs; a 20-unit budget puts a validation point after every unit,
        # so the stretch returns after its first update group.
        learning.training.loop.train_unit_sampler(loaders.train).begin_epoch(0)
        metrics = learning.training.loop.train_update_groups(
            model,
            loaders.train,
            optimizer,
            loss,
            device,
            adapter,
            budget=learning.training.budget.StageBudget(unit="units", total=20),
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


def _assert_the_completed_a0_rolls_out(transient_package: dict[str, Any], *, a0_dir: Path, config: dict[str, Any]) -> None:
    """Load the just-completed A0 run for inference and roll it out over one stored window."""
    root = transient_package["root"]
    device = learning.device.resolve_device(config["run"]["device"]).device
    context = transient_inference.build_transient_inference_context(completed=experiments.run.validate_evaluable_run(a0_dir), device=device)
    sampling = datasets.contracts.transient.TransientSamplingSpec.from_mapping(
        {"mode": "rollout_window", "rollout_length_h": 2.0, "window_stride_h": 1.0, "window_offset_h": 0.0}
    )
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
