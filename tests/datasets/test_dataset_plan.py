"""Protect the ordinary Dataset plan and CLI handoffs.

Responsibilities:
  - Preserve the authored plan, its derived designs and domain, and the role boundary between Sources and Datasets
  - Check the computed Dataset name, the power-of-two counts, the role and key schema, the Dataset-only revision and the
    explicit new Source that reuses its label
  - Check that a design point keeps its seeds and coordinates in every plan that requests it
  - Pin the design points, twins and seeds of the two production plans, and check that no other plan shares a design with them
  - Check that both tasks move every parameter-OOD point outside natural support, over the groups their Dataset view declares
  - Verify preview, staged continuation, publication of either task without the driver's own log, and the public CLI allocation boundary
  - Verify that a login-node run freezes the source and submits its own driver job
  - Verify that the driver ends as a plain summary or one plain failure report, never a JSON dump or traceback,
    while preview and launcher output stay JSON, and that the summary counts the twin pairs of the Dataset itself

Design principles:
  - Exercise maintained plan and partition services with a tiny test-owned plan; the maintained Dataset plan YAMLs are read only for
    their designs
  - Replace only Generation and Dataset publication boundaries

This module does NOT:
  - Admit Sources, run COMSOL, publish scientific data, or create Slurm jobs
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from src import common, datasets, generation
from src.datasets import dataset_packages as cli
from src.datasets import dataset_plan
from src.datasets.packages import dataset_packages_builder as builder
from src.datasets.packages import dataset_packages_manifest as manifests
from src.generation import generation_controller
from src.generation.runtime import generation_runtime_host as host

if TYPE_CHECKING:
    from collections.abc import Callable


_PHYSICAL_MODEL = "configs/01_generation/physical_model"
_PRODUCTION_PLAN = "lentil_chickpea_kidney_bean__ood_field_pea_rapeseed_sunflower_seed"
# Per production plan one digest over what fixes its cases: of every batch the recipe, seed, scramble, coordinates and count of the design,
# and of every case its design point, its seed and, for a twin, its unit and tail. The drawn values stay out: a range may still change.
_PRODUCTION_DESIGNS = {
    "steady_flow": "d5eb34d97201278e01ef0821aa7233d0b397ef13e3cfbd25ccea72e8f7a0b54c",
    "transient_drying": "90fc8f12f0d0169c63df85b14c40eba7695b90636ad23ba9b77782b5cb9662cd",
}


def _base_plan(task: str = "transient_drying") -> dict[str, Any]:
    """Return a fresh test-owned Dataset plan; it only references the maintained Generation configs the loader reads."""
    return {
        "schema_kind": "dataset_plan",
        "task": task,
        "materials": {
            "lentil": {"role": "id", "train": 1, "validation": 1, "test": 1},
            "chickpea": {"role": "id", "train": 1, "validation": 1, "test": 1},
        },
        "generation": {
            "seed_base": 41,
            "minimum_success_rate": 0.8,
            "sources_config": f"{_PHYSICAL_MODEL}/sources.yaml",
            "registry_config": f"{_PHYSICAL_MODEL}/registry.yaml",
            "common_config": f"{_PHYSICAL_MODEL}/common.yaml",
            "operations_config": f"{_PHYSICAL_MODEL}/fixed_bed.yaml",
            "bed_fields_config": f"{_PHYSICAL_MODEL}/bed_fields.yaml",
            "profile_config": f"{_PHYSICAL_MODEL}/profiles/{task}.yaml",
            "execution_config": "configs/01_generation/execution.yaml",
        },
    }


def _write_plan(tmp_path: Path, mutate: Callable[[dict[str, Any]], object] | None = None, *, task: str = "transient_drying") -> Path:
    """Write the test-owned base plan, optionally mutated, and return its path."""
    plan = _base_plan(task)
    if mutate is not None:
        mutate(plan)
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def plan_path(tmp_path: Path) -> Path:
    """Return the unmodified test-owned transient plan file."""
    return _write_plan(tmp_path)


def _campaign(plan: dict[str, Any], path: Path) -> Any:
    """Resolve the Generation campaign the plan authors."""
    return generation.cases.config.load_campaign_config(path, authored_value=dataset_plan.authored_campaign(plan))


def _pood_and_ood(authored: dict[str, Any]) -> None:
    """Give lentil parameter-OOD twins and hold chickpea out as material OOD."""
    authored["materials"] = {
        "lentil": {"role": "id", "train": 4, "validation": 2, "test": 2, "parameter_ood": 1},
        "chickpea": {"role": "ood", "test": 8},
    }


def test_loader_derives_designs_and_domain_and_projects_only_the_physical_source(plan_path: Path, tmp_path: Path) -> None:
    """The plan yields its design counts per kind and its domain; material and case roles stay in the Dataset, not in the Source campaign."""
    original_bytes = plan_path.read_bytes()
    plan = dataset_plan.load_dataset_plan(plan_path)
    assert plan["designs"] == {"lentil": {"train": 1, "validation": 1, "test": 1}, "chickpea": {"train": 1, "validation": 1, "test": 1}}
    assert plan["domain_profile"] == "reference_range"
    assert plan_path.read_bytes() == original_bytes
    extended = dataset_plan.load_dataset_plan(_write_plan(tmp_path, _pood_and_ood))
    assert extended["designs"] == {"lentil": {"train": 4, "validation": 2, "test": 2, "parameter_ood": 1}, "chickpea": {"test": 8}}
    assert extended["domain_profile"] == "reference_and_parameter_extension"
    campaign = dataset_plan.authored_campaign(extended)
    assert campaign["sampling"] == {"seed_base": 41, "designs": extended["designs"]}
    assert campaign["materials"] == ["lentil", "chickpea"]
    assert not {"name", "dataset_name", "selection", "roles", "split", "domain_profile"} & campaign.keys()


def test_dataset_name_is_computed_from_design_counts_domain_and_seed(tmp_path: Path) -> None:
    """The name states the resolved content: design counts, held-out materials, domain and the Generation seed."""

    def mutate(authored: dict[str, Any]) -> None:
        _pood_and_ood(authored)
        authored["generation"]["seed_base"] = 123

    path = _write_plan(tmp_path, mutate)
    name = dataset_plan.load_dataset_plan(path)["name"]
    assert name == "lentil-train4-val2-test2-pood1+chickpea-ood8__ref-param-ext__sobol3-seed-123"
    # Only a horizon that deviates from the configured one is named, so an override equal to it adds no token.
    common_config = yaml.safe_load((common.paths.get_project_root() / f"{_PHYSICAL_MODEL}/common.yaml").read_text(encoding="utf-8"))
    configured_hours = generation.cases.config.physical_horizon_hours(common_config["time"])
    assert dataset_plan.load_dataset_plan(path, duration_hours=configured_hours)["name"] == name
    assert dataset_plan.load_dataset_plan(path, duration_hours=4)["name"] == f"{name}__h-4"


@pytest.mark.parametrize("count", [3, 0, 2.0])
def test_every_design_count_must_be_a_power_of_two(tmp_path: Path, count: object) -> None:
    """Counts 1, 2, 4, ... keep each Sobol prefix balanced; any other count or a non-integer is refused."""
    path = _write_plan(tmp_path, lambda authored: authored["materials"]["lentil"].update(validation=count))
    with pytest.raises(ValueError, match=r"materials\.lentil\.validation must be an integer power of two"):
        dataset_plan.load_dataset_plan(path)


@pytest.mark.parametrize(
    ("specification", "message"),
    [
        ({"role": "id", "train": 1, "test": 1}, "requires"),
        ({"role": "ood", "test": 1, "parameter_ood": 1}, "admits"),
        ({"train": 1, "validation": 1, "test": 1}, "role must be id or ood"),
    ],
)
def test_material_roles_admit_only_their_design_kinds(tmp_path: Path, specification: dict[str, Any], message: str) -> None:
    """An ID material needs Train, validation and test and may add parameter OOD; an OOD material takes only its test design."""
    path = _write_plan(tmp_path, lambda authored: authored["materials"].update(lentil=specification))
    with pytest.raises(ValueError, match=message):
        dataset_plan.load_dataset_plan(path)


def test_minimum_success_rate_is_a_required_policy_that_changes_neither_identity_nor_the_execution_overrides(tmp_path: Path) -> None:
    """The rate changes neither name nor seeds; only an explicit cap is an override, the campaign derives the default from the rate."""

    def with_rate(rate: object) -> dict[str, Any]:
        return dataset_plan.load_dataset_plan(_write_plan(tmp_path, lambda authored: authored["generation"].update(minimum_success_rate=rate)))

    strict, tolerant = with_rate(1.0), with_rate(0.6)
    assert strict["name"] == tolerant["name"]
    campaigns = [dataset_plan.authored_campaign(plan) for plan in (strict, tolerant)]
    assert [campaign["minimum_success_rate"] for campaign in campaigns] == [1.0, 0.6]
    assert campaigns[0]["sampling"] == campaigns[1]["sampling"]
    preview = dataset_plan.preview_dataset_plan(tolerant)
    assert (preview["minimum_success_rate"], preview["execution_overrides"]) == (0.6, {})
    assert dataset_plan.effective_execution_overrides({"max_admission_cases": 5}) == {"max_admission_cases": 5}
    with pytest.raises(ValueError, match="positive integer"):
        dataset_plan.effective_execution_overrides({"max_admission_cases": 0})
    with pytest.raises(ValueError, match="minimum_success_rate"):
        with_rate(1.5)


def test_revision_names_the_dataset_and_only_a_new_source_names_the_source(plan_path: Path) -> None:
    """A revision keeps a second Dataset on the default Source; a new Source takes the same label and keeps seeds, batches and campaign digest."""
    base = dataset_plan.load_dataset_plan(plan_path)
    revised = dataset_plan.load_dataset_plan(plan_path, revision="fix")
    fresh = dataset_plan.load_dataset_plan(plan_path, revision="fix", new_source=True)
    source = dataset_plan.derive_source_name(base)

    assert revised["name"] == fresh["name"] == f"{base['name']}__rev-fix"
    assert dataset_plan.authored_campaign(revised) == dataset_plan.authored_campaign(base)
    first, second = _campaign(base, plan_path), _campaign(fresh, plan_path)
    assert first.source_name == first.campaign_name == source == dataset_plan.derive_source_name(revised)
    assert second.source_name == dataset_plan.derive_source_name(fresh) == f"{source}__rev-fix"
    assert (second.campaign_name, second.campaign_digest) == (first.campaign_name, first.campaign_digest)
    for old, new in zip(first.batches, second.batches, strict=True):
        assert (new.batch_id, new.seed_base, new.case_indices, new.assignments) == (old.batch_id, old.seed_base, old.case_indices, old.assignments)
        assert new.batch_storage_name == old.batch_storage_name.replace(first.source_name, second.source_name) != old.batch_storage_name

    for revision, new_source in ((None, True), ("nested/label", False)):
        with pytest.raises(ValueError, match="Revision"):
            dataset_plan.load_dataset_plan(plan_path, revision=revision, new_source=new_source)


def test_plan_schema_rejects_unknown_and_missing_keys(tmp_path: Path) -> None:
    """The plan computes its names, domain and roles, so any other key is refused, as is a missing one."""
    for mutate, message in (
        (lambda authored: authored.update(name="authored-name"), "plan must use exactly the fields"),
        (lambda authored: authored["generation"].update(source_name="authored"), "generation must use exactly the fields"),
        (lambda authored: authored["generation"].pop("seed_base"), "generation must use exactly the fields"),
    ):
        with pytest.raises(ValueError, match=message):
            dataset_plan.load_dataset_plan(_write_plan(tmp_path, mutate))


@pytest.mark.parametrize("task", ["steady_flow", "transient_drying"])
def test_both_tasks_move_each_parameter_ood_point_outside_natural_support(tmp_path: Path, task: str) -> None:
    """Twins stand at the one ID material that asks for them, over the groups the task's Dataset view declares; each case moves its own unit."""
    path = _write_plan(tmp_path, lambda authored: authored["materials"]["chickpea"].update(test=2, parameter_ood=2), task=task)
    campaign = _campaign(dataset_plan.load_dataset_plan(path), path)
    assert campaign.designs["lentil"] == {"train": 1, "validation": 1, "test": 1}
    (batch,) = (batch for batch in campaign.batches if batch.sampling_regime == "parameter_ood")
    assert (batch.material_family, batch.scientific_values["natural_support_state"]) == ("chickpea", "parameter_ood")
    declared = datasets.contracts.views.get_view(task).parameter_ood_blocks
    assert declared
    assert sorted(batch.scientific_values["parameter_ood"]["groups"]) == sorted(declared)  # the registry order of the groups carries no meaning
    allocation = batch.scientific_values["parameter_ood"]["case_allocation"]
    assert [entry["case_index"] for entry in allocation] == list(batch.case_indices)
    assert len({entry["unit_id"] for entry in allocation}) == 2
    for entry in allocation:
        provenance = generation.cases.sampling.sample_case(batch, entry["case_index"]).ood_provenance
        assert (provenance["natural_support_state"], provenance["active_unit_id"]) == ("parameter_ood", entry["unit_id"])


def test_a_design_point_keeps_its_seeds_and_coordinates_in_every_plan(tmp_path: Path) -> None:
    """Point i of a design is the same case in a small and a large plan, whatever the other materials and design kinds request."""

    def batches(mutate: Callable[[dict[str, Any]], object]) -> dict[tuple[str, str], Any]:
        path = _write_plan(tmp_path, mutate)
        campaign = _campaign(dataset_plan.load_dataset_plan(path), path)
        return {(batch.material_family, batch.sampling_regime): batch for batch in campaign.batches}

    first, second = batches(lambda authored: authored["materials"].pop("chickpea")), batches(_pood_and_ood)
    for kind in ("train", "validation", "test"):
        one, four = first[("lentil", kind)], second[("lentil", kind)]
        design = one.scientific_values["sampling"]
        for key in ("design_seed", "scramble"):
            assert design[key] == four.scientific_values["sampling"][key]
        assert one.case_seed(one.case_indices[0]) == four.case_seed(four.case_indices[0])
        seed = design["scramble"]["seed"]
        prefix = generation.cases.sampling.design_points(seed=seed, dimensions=design["dimensions"], count=len(four.case_indices))
        assert (generation.cases.sampling.design_points(seed=seed, dimensions=design["dimensions"], count=1) == prefix[:1]).all()


@pytest.mark.parametrize("task", sorted(_PRODUCTION_DESIGNS))
def test_the_designs_of_the_production_plans_stay_fixed(monkeypatch: pytest.MonkeyPatch, task: str) -> None:
    """No change of code, registry or plan moves a design point, a twin or a seed of the production set, which is generated once.

    Renew a digest only for a deliberate change of the production design (seed base, counts, coordinates, OOD units or their
    tails), and only before that production set exists: record the decision in docs/08_scientific_decisions.md, run this test
    and copy the digest it reports as the left side into ``_PRODUCTION_DESIGNS``. A changed range needs no new digest.
    """
    # The COMSOL template computes the physics of a case and takes no part in its design, so its formula check is left out.
    monkeypatch.setattr(generation.cases.config, "_validate_transient_template_formulas", lambda _template: None)
    path = common.paths.get_project_root() / "configs/02_datasets" / task / f"{_PRODUCTION_PLAN}.yaml"
    evidence = []
    for batch in _campaign(dataset_plan.load_dataset_plan(path), path).batches:
        science, tail_id = batch.scientific_values, generation.cases.sampling.ood_tail_id
        twins = {case: [item["ood_unit_id"], tail_id(science["material"], item)] for case, item in batch.assignments.items() if item["ood_unit_id"]}
        cases = [[case, item["design_index"], batch.case_seed(case), twins.get(case)] for case, item in batch.assignments.items()]
        evidence.append([batch.material_family, batch.sampling_regime, science["sampling"], cases])
    assert common.serialization.canonical_json_sha256(evidence) == _PRODUCTION_DESIGNS[task]


def test_no_maintained_plan_repeats_a_design_of_a_production_plan() -> None:
    """A reduced, smoke or pilot plan has other designs (material, kind and the seed its scramble derives from) than either production plan."""
    recipe, design_seed = generation.cases.sampling.DESIGN_RECIPE, generation.cases.seeding.design_seed
    designs: dict[bool, set[tuple[str, str, int]]] = {True: set(), False: set()}
    paths = sorted((common.paths.get_project_root() / "configs/02_datasets").glob("*/*.yaml"))
    for path in paths:
        plan = dataset_plan.load_dataset_plan(path)
        seed_base = plan["generation"]["seed_base"]
        drawn = {(material, "test" if kind == "parameter_ood" else kind) for material, kinds in plan["designs"].items() for kind in kinds}
        designs[path.stem == _PRODUCTION_PLAN] |= {(*design, design_seed(seed_base, *design, recipe=recipe)) for design in drawn}
    assert [path.stem for path in paths].count(_PRODUCTION_PLAN) == 2
    assert designs[False]
    assert not designs[True] & designs[False]


def test_steady_plan_requires_matching_profile(tmp_path: Path) -> None:
    """Refuse a time horizon the steady task does not have, and a task that contradicts its Generation profile."""
    with pytest.raises(ValueError, match=r"--duration-hours.*'steady_flow'"):
        dataset_plan.load_dataset_plan(_write_plan(tmp_path, task="steady_flow"), duration_hours=4)
    mismatched = _write_plan(tmp_path, lambda authored: authored.update(task="transient_drying"), task="steady_flow")
    with pytest.raises(ValueError, match="does not simulate the plan task"):
        dataset_plan.load_dataset_plan(mismatched)


_TREE_ID = "a" * 12 + "-" + "b" * 12
_INVOCATION = ("python", "-m", "src.datasets.dataset_packages", "run", "plan.yaml", "--max-admission-cases", "6")


def test_live_run_submits_its_driver_from_the_campaign_tree_before_any_generation(plan_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run started on the login node validates its driver job, resolves its campaign and submits the driver from that campaign's tree."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    campaign_plan = SimpleNamespace(kind="campaign", identity="source~transient_drying~lentil-chickpea__abc")
    submission = host.SubmittedLauncher("4711", _TREE_ID, Path("/runtime/logs/datasets/dataset-transient_drying-4711.log"))
    plan = dataset_plan.load_dataset_plan(plan_path)
    submitted: list[dict[str, Any]] = []

    class Controller:
        def authored_campaign_plan(self, _path: str, campaign: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
            assert campaign == dataset_plan.authored_campaign(plan)
            # Without an explicit cap the campaign derives its cap from the plan rate, so no override carries one.
            assert kwargs == {"scientific_overrides": None, "execution_overrides": {}}
            return campaign_plan

        def submit_run_tree(self, plan: SimpleNamespace, **kwargs: Any) -> host.SubmittedLauncher:
            submitted.append({"plan": plan, **kwargs})
            return submission

    def submit(driver_partition: str) -> dict[str, Any]:
        return dataset_plan.submit_dataset_plan(
            plan_path,
            plan,
            invocation=_INVOCATION,
            continue_with_current_code=True,
            driver_partition=driver_partition,
            driver_time="12:00:00",
        )

    monkeypatch.setattr(dataset_plan, "_controller", lambda: pytest.fail("the source was admitted with an invalid driver job"))
    with pytest.raises(ValueError, match="partition must be one of"):
        submit("rsm")
    monkeypatch.setattr(dataset_plan, "_controller", Controller)

    assert submit("long") == {"status": "SUBMITTED", "job_id": "4711", "tree_id": _TREE_ID, "log_path": str(submission.log_path)}
    assert submitted == [
        {
            "plan": campaign_plan,
            "module": "src.datasets.dataset_packages",
            "arguments": list(_INVOCATION[3:]),
            "continue_with_current_code": True,
            "job": host.LauncherJob(name="dataset-transient_drying", log_area="datasets", partition="long", wall_time="12:00:00"),
        }
    ]


@pytest.mark.parametrize(("task", "complete"), [("transient_drying", False), ("transient_drying", True), ("steady_flow", True)])
def test_a_run_publishes_the_plan_only_from_a_complete_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str, complete: bool) -> None:
    """A staged Source publishes nothing and names the command that continues; a complete one publishes the plan's task, designs and roles once."""
    monkeypatch.setenv("SLURM_JOB_ID", "test-allocation")
    plan_path = _write_plan(tmp_path, task=task)
    hours = 4 if task == "transient_drying" else None
    plan = dataset_plan.load_dataset_plan(plan_path, duration_hours=hours)
    execution = {"node_jobs": 1, "max_admission_cases": 6, "cores_per_case": 8}
    generation_calls: list[dict[str, Any]] = []
    publication_calls: list[dict[str, Any]] = []
    folder, driver_log = tmp_path / "published", tmp_path / "driver.log"
    driver_log.write_text("running\n", encoding="utf-8")
    monkeypatch.setattr(host, "current_job_log_files", lambda: (driver_log,))

    class Controller:
        def run_authored_campaign(self, path: str, campaign: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
            generation_calls.append({"path": path, "campaign": campaign, **kwargs})
            return SimpleNamespace(result="OK" if complete else "STAGED", run_id="source-run", source_name="lentil-chickpea__abc")

    def publish(request: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        publication_calls.append({"request": request, **kwargs})
        folder.mkdir()
        return {"dataset_id": "dataset-id", "manifest_path": folder / "dataset_manifest.json"}

    monkeypatch.setattr(dataset_plan, "_controller", Controller)
    monkeypatch.setattr(builder, "build_dataset_selection", publish)

    result = dataset_plan.run_dataset_plan(plan_path, plan, invocation=_INVOCATION, execution_overrides=execution)

    assert generation_calls == [
        {
            "path": str(plan_path),
            "campaign": dataset_plan.authored_campaign(plan),
            "scientific_overrides": {"duration_hours": hours} if hours else None,
            "execution_overrides": execution,
        }
    ]
    if not complete:
        assert result == {"status": "STAGED", "source_run": "source-run", "dataset": None, "next": shlex.join(_INVOCATION)}
        assert publication_calls == []
        return
    assert (result["status"], result["dataset"]["dataset_id"]) == ("OK", "dataset-id")
    assert list(folder.iterdir()) == []  # the driver's log grows until its job ends, so it never enters the published folder
    (publication,) = publication_calls
    request = publication["request"]
    assert (request["source_task"], request["dataset_view"], request["dataset_name"]) == (task, task, plan["name"])
    assert request["selection"] == {"kind": "design_order", "source_names": ["lentil-chickpea__abc"], "target_counts": plan["designs"]}
    assert request["source_cases"] == []
    assert publication["material_roles"] == {"lentil": "id", "chickpea": "id"}
    assert publication["plan_invocation"] == list(_INVOCATION)


def _cli(monkeypatch: pytest.MonkeyPatch, *arguments: object) -> int:
    """Run the Dataset CLI with the given arguments."""
    monkeypatch.setattr(sys, "argv", ["dataset_packages", *map(str, arguments)])
    return cli.main()


def test_cli_preview_and_run_preserve_readonly_and_allocation_boundaries(
    tmp_path: Path, plan_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise the documented CLI without admitting any scientific stage: the login node submits, the tree driver needs its allocation."""
    storage = tmp_path / "not-created"
    monkeypatch.setenv("STORAGE_ROOT", str(storage))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SOURCE_TREE_ID", raising=False)
    monkeypatch.setattr(dataset_plan, "_controller", lambda: pytest.fail("CLI admitted Generation"))
    monkeypatch.setattr(builder, "build_dataset_selection", lambda **_kwargs: pytest.fail("CLI published Dataset"))
    plan = dataset_plan.load_dataset_plan(plan_path)
    name, source = plan["name"], dataset_plan.derive_source_name(plan)
    execution = {"node_jobs": 1, "max_admission_cases": 6, "cores_per_case": 8}
    options = [item for key, value in execution.items() for item in (f"--{key.replace('_', '-')}", value)]
    arguments = ("run", plan_path, "--revision", "smoke", "--duration-hours", 4, *options)

    assert _cli(monkeypatch, *arguments, "--dry-run") == 0
    first, _, rest = capsys.readouterr().out.partition("\n")
    footprint, preview = json.loads(first), json.loads(rest)
    assert footprint["identity"] == f"source~transient_drying~{source}__h-4"
    # The override requests one node job; the other node-job resources come from the configured execution values.
    assert footprint["scheduler_footprint"]["node_jobs"] == 1
    assert footprint["scheduler_footprint"]["cores_per_node_job"] >= 8
    # The --duration-hours 4 horizon is part of the computed name, before the revision.
    assert (preview["dataset"], preview["source_name"]) == (f"{name}__h-4__rev-smoke", f"{source}__h-4")
    assert preview["directory"] == f"02_datasets/transient_drying/{preview['dataset']}"
    assert (preview["materials"], preview["generation_seed_base"]) == (plan["materials"], plan["generation"]["seed_base"])
    assert (preview["domain_profile"], preview["selection"], preview["partition"]) == ("reference_range", {"kind": "design_order"}, "design_kind")
    assert (preview["physical_duration_hours_override"], preview["execution_overrides"]) == (4, execution)
    assert "new_source" not in preview

    submissions: list[dict[str, Any]] = []

    def submit(_path: Path, plan: dict[str, Any], **kwargs: Any) -> dict[str, str]:
        submissions.append({"dataset": plan["name"], "source": dataset_plan.derive_source_name(plan), **kwargs})
        return {"status": "SUBMITTED", "job_id": "4711"}

    monkeypatch.setattr(dataset_plan, "submit_dataset_plan", submit)
    assert _cli(monkeypatch, *arguments, "--driver-partition", "long", "--driver-time", "12:00:00") == 0
    assert json.loads(capsys.readouterr().out) == {"status": "SUBMITTED", "job_id": "4711"}
    (submission,) = submissions
    assert (submission["driver_partition"], submission["driver_time"]) == ("long", "12:00:00")
    assert (submission["dataset"], submission["source"]) == (f"{name}__h-4__rev-smoke", f"{source}__h-4")
    assert submission["execution_overrides"] == execution
    assert not submission["continue_with_current_code"]

    monkeypatch.setattr(common.paths, "source_tree_id", lambda *_args, **_kwargs: _TREE_ID)
    monkeypatch.setattr(dataset_plan, "load_dataset_plan", lambda *_args, **_kwargs: plan)
    with pytest.raises(RuntimeError, match="CPU Slurm allocation"):
        _cli(monkeypatch, *arguments)
    assert len(submissions) == 1
    assert not storage.exists()


def test_cli_new_source_needs_a_revision_and_names_the_source_under_it(
    plan_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--new-source`` alone is a usage error; with ``--revision`` the preview shows the new Source that is simulated afresh."""
    with pytest.raises(SystemExit) as refusal:
        _cli(monkeypatch, "run", plan_path, "--dry-run", "--new-source")
    assert refusal.value.code == 2
    assert "--new-source requires --revision" in capsys.readouterr().err

    assert _cli(monkeypatch, "run", plan_path, "--dry-run", "--revision", "fix", "--new-source") == 0
    preview = json.loads(capsys.readouterr().out.partition("\n")[2])
    assert preview["dataset"].endswith("__rev-fix")
    assert preview["source_name"] == f"{dataset_plan.derive_source_name(dataset_plan.load_dataset_plan(plan_path))}__rev-fix"
    assert preview["source_name"] in preview["new_source"]


def _as_driver(monkeypatch: pytest.MonkeyPatch, plan_path: Path, run: Callable[..., dict[str, Any]]) -> int:
    """Run the CLI as the driver job inside a source tree for the small test-owned plan, whose run is ``run``."""
    tree_plan = dataset_plan.load_dataset_plan(plan_path)
    with monkeypatch.context() as patch:
        patch.setattr(dataset_plan, "load_dataset_plan", lambda *_args, **_kwargs: tree_plan)
        patch.setattr(common.paths, "source_tree_id", lambda *_args, **_kwargs: _TREE_ID)
        patch.setattr(dataset_plan, "run_dataset_plan", run)
        return _cli(patch, "run", plan_path)


def test_cli_reports_expected_failures_as_one_plain_report_with_the_unchanged_exit_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, plan_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An expected failure of the driver or the plan ends as FAILED, with Next where one exists, and no stdout; an unexpected error raises."""
    failure = generation_controller.GenerationControllerError("campaign failed", exit_code=2)
    failure.stage, failure.next_command = "campaign submission", "./scripts/generation status source~example"

    def fail(error: Exception) -> Callable[..., dict[str, Any]]:
        def run(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise error

        return run

    assert _as_driver(monkeypatch, plan_path, fail(failure)) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == ["FAILED: campaign submission: campaign failed", f"Next: {failure.next_command}"]
    with pytest.raises(KeyError):
        _as_driver(monkeypatch, plan_path, fail(KeyError("unexpected")))

    invalid = _write_plan(tmp_path, lambda authored: authored.pop("materials"))
    assert _cli(monkeypatch, "run", invalid) == 1
    (diagnostic,) = capsys.readouterr().err.splitlines()
    assert diagnostic.startswith("FAILED: Dataset plan: ")


def test_cli_driver_summarizes_the_published_dataset_or_the_incomplete_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, plan_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The finished driver states the Dataset path, its cases per role and each failure with its replacement; a staged one the next command."""
    storage = tmp_path / "storage"
    published = {
        "dataset_id": "example-dataset",
        "dataset_view": "transient_drying",
        "dependency_storage_root": str(storage),
        "manifest_path": str(storage / "02_datasets/transient_drying/example-dataset/dataset_manifest.json"),
        "source_case_count": 10,
        "case_count": 10,
        "regular_state_count": 608,
    }

    def candidate(number: int, parent: str | None, stage: str | None = None, reason: str | None = None) -> dict[str, Any]:
        origin, outcome = "primary" if parent is None else "replacement", "successful" if stage is None else "failed"
        identity = {"material_family": "lentil", "case_id": f"case_{number:04d}", "origin": origin, "parent_failed_case_id": parent}
        return {**identity, "outcome": outcome, "failure_stage": stage, "reason_code": reason}

    # The first replacement failed too: each failed case names the next case of its slot. Distinct counts per role, so none can stand in for another.
    chain = [candidate(1, None, "solver", "stalled"), candidate(3, "case_0001", "conversion", "negative_water_state"), candidate(4, "case_0001")]
    roles = {"train": 4, "validation": 2, "id_test": 1, "parameter_ood": 0, "ood": 3}
    manifest = {
        "case_partition": {**{role: ["case"] * count for role, count in roles.items()}, "material_roles": {"lentil": "id", "chickpea": "ood"}},
        "source_case_identities": [],
        "source_outcomes": [{"candidates": chain}],
    }
    monkeypatch.setattr(manifests, "load_package_manifest_evidence", lambda *_args, **_kwargs: manifest)

    assert _as_driver(monkeypatch, plan_path, lambda *_args, **_kwargs: {"status": "OK", "source_run": "run", "dataset": published}) == 0
    lines = capsys.readouterr().out.splitlines()
    fields = {label: value for label, _, value in (line.strip().partition(": ") for line in lines)}
    assert "example-dataset" in fields["DATASET COMPLETE"]
    assert fields["Published"] == "02_datasets/transient_drying/example-dataset"
    assert re.findall(r"\d+", fields["Contents"]) == ["10", "10", "608"]
    assert {role: int(count) for role, count in re.findall(r"([a-z_]+) (\d+)", fields["Split"])} == roles
    assert dict(re.findall(r"(\w+)=(\w+)", fields["Split"])) == {"lentil": "id", "chickpea": "ood"}
    assert re.findall(r"case_\d+|stalled|negative_water_state", "\n".join(lines)) == [
        *("case_0001", "stalled", "case_0003"),
        *("case_0003", "negative_water_state", "case_0004"),
    ]
    assert re.fullmatch(r"\d+ s", fields["Duration"])

    staged = {"status": "STAGED", "source_run": "source~example", "dataset": None, "next": "python -m src.datasets.dataset_packages run plan.yaml"}
    assert _as_driver(monkeypatch, plan_path, lambda *_args, **_kwargs: staged) == 0
    status, continuation = capsys.readouterr().out.splitlines()[:2]
    assert status.startswith("DATASET STAGED: ")
    assert "source~example" in status
    assert continuation == f"Next: {staged['next']}"


def test_the_run_summary_counts_the_pairs_of_the_dataset_itself_and_says_what_is_known_of_the_others(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Of the five slots of one unit and tail the Dataset holds one pair; only the slot recorded as exhausted has no test point left."""

    def candidate(number: int, outcome: str, *, exhausted: bool = False) -> dict[str, Any]:
        identity = {"material_family": "lentil", "case_id": f"case_{number:04d}", "origin": "primary", "target_slot": number}
        evidence = {"parent_failed_case_id": None, "outcome": outcome, "selected": outcome == "successful"}
        failure = {"failure_stage": "inputs", "reason_code": "refused"}
        return {**identity, **evidence, **failure, "ood_unit": "kappa_cv", "ood_tail": "kappa_cv__tail_1", "exhausted": exhausted}

    def member(number: int, base: int | None = None) -> dict[str, Any]:
        source = {"source_name": "source", "material_family": "lentil", "case_id": f"case_{number:04d}"}
        return {"source": source, "design": {} if base is None else {"twin": {"base_case_id": f"case_{base:04d}"}}}

    # Slot 3 is the pair with case 1; the base case 2 of slot 4 and the twin of slot 5 are only in the Source.
    solved = [candidate(number, "successful") for number in (3, 4, 5)]
    manifest = {
        "case_partition": None,
        "source_case_identities": [member(1), member(3, base=1), member(4, base=2)],
        "source_outcomes": [{"source_name": "source", "candidates": [*solved, candidate(6, "failed", exhausted=True), candidate(7, "pending")]}],
    }
    monkeypatch.setattr(manifests, "load_package_manifest_evidence", lambda *_args, **_kwargs: manifest)
    published = {
        "dataset_id": "pairs",
        "dataset_view": "steady_flow",
        "dependency_storage_root": str(tmp_path),
        "manifest_path": str(tmp_path / "02_datasets/steady_flow/pairs/dataset_manifest.json"),
        "source_case_count": 3,
        "sample_count": 3,
        "transition_count": 0,
    }
    summary = cli.format_run_summary({"status": "OK", "source_run": "run", "dataset": published}, seconds=1.0)
    (line,) = [line for line in summary.splitlines() if "kappa_cv__tail_1" in line]
    counted = re.findall(r"(\d+) (of \d+|no test point left|not in this Dataset|not decided)", line)
    assert counted == [("1", "of 5"), ("1", "no test point left"), ("2", "not in this Dataset"), ("1", "not decided")]


def test_controller_factory_freezes_the_live_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The run's Generation controller works from an admission that froze the live source, uncommitted changes included."""
    layout = host.HostLayout(tmp_path / "repo", tmp_path / "storage", tmp_path / "runtime", tmp_path / "venv", {})
    admission = host.SourceAdmission("a" * 40, "b" * 64, "snapshot.json", "c" * 64, _TREE_ID, layout.runtime / "sources" / _TREE_ID)
    frozen: list[bool] = []

    def admit_source(_layout: host.HostLayout, *, freeze: bool) -> host.SourceAdmission:
        frozen.append(freeze)
        return admission

    monkeypatch.setattr(host.HostLayout, "resolve", classmethod(lambda _cls, _repository: layout))
    monkeypatch.setattr(host, "admit_source", admit_source)
    controller = dataset_plan._controller()

    assert frozen == [True]
    assert isinstance(controller.port, host.GenerationHost)
    assert controller.port.admission is admission
