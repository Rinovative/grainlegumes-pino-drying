"""Authored point-list Sources: admission, identity, frozen-plan binding and the finite roster lifecycle.

Responsibilities:
  - Check every accepted point form (ID, scalar band, plateau choice, coupled record) once and each refusal family once,
    from an authored value and from a campaign file (a repeated key, a value its profile does not sample)
  - Check the point-list identity (recipe, list digest in the Source name, seed key), the reattachment of independently
    loaded lists, and the frozen reader's refusals of a tampered list, batch, seed or recipe and of an off-roster reservation
  - Check that a point list refuses a plan rate and an explicit cap below its roster size, records an equal explicit cap,
    and without an explicit cap records its size as the cap and dispatches every point
  - Check that a successful roster completes, and that a failed point beside a successful one is decided without a
    manual decision and ends blocked, without replacement, with ``point_list_point_failed`` only once its node jobs ended
  - Check that a refused input realization stops input generation with its original error and decides no point, while an
    earlier point of its batch keeps its reservation

Design principles:
  - One transient test-owned campaign directory per module serves every admission case through its authored value
  - Lifecycle cases run the steady fake pipeline: real feeder, decisions and fake COMSOL, fake Slurm

This module does NOT:
  - Run COMSOL or check the Dataset, field-test or EDA refusal of point-list Sources
"""

from __future__ import annotations

import copy
import datetime
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NoReturn

import pytest
import yaml
from support import generation_fixtures
from support.fake_slurm import COMMIT, FakeSlurm, bind_worker, submit
from support.generation_fixtures import successful_source_case

from src import common, generation
from src.generation import generation_campaign as campaign_runtime
from src.generation import generation_campaign_lifecycle as lifecycle
from src.generation.cases import generation_cases_config as config_service
from src.generation.cases import generation_cases_fields as fields_service
from src.generation.cases import generation_cases_sampling as sampling_service
from src.generation.contracts import generation_contracts_source as source_service
from src.generation.publication import generation_publication_campaign_evidence as campaign_evidence

if TYPE_CHECKING:
    from pathlib import Path

_ID = {"material": "lentil", "values": {}}
_SCALAR = {"material": "lentil", "values": {"kappa_cv": 0.9}, "ood": {"unit": "kappa_cv", "band": "kappa_cv__tail_1"}}
_PLATEAU = {"material": "lentil", "values": {"pressure_bc.feature_count": 2}, "ood": {"unit": "pressure_bc.plateau_width", "choice": 0.2}}
_RECORD = {"material": "lentil", "values": {}, "ood": {"unit": "two_compartment_kinetics", "record": "slow_internal_limited"}}
_STALLED = "stalled: 0.00 h of 1 h simulated after 900 s solving"
_ROSTER = [_ID, {**_ID, "values": {"kappa_cv": 0.3}}, {**_ID, "values": {"kappa_cv": 0.35}}]


@pytest.fixture(scope="module")
def transient_campaign(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict[str, Any]]:
    """Write one transient lentil campaign directory with a second material; return its project root, configuration path and authored value."""
    root = tmp_path_factory.mktemp("point-list")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("PROJECT_ROOT", str(root / "project"))
        path, _template = generation_fixtures.make_generation_config_factory(root / "project")(simulation_profile="transient_drying")
    # A second loadable material lets a campaign name a material that no point uses.
    (root / "project/configs/01_generation/physical_model/materials/lentil_farm.yaml").write_text(
        yaml.safe_dump(generation_fixtures._production_yaml("physical_model/materials/lentil_farm.yaml"), sort_keys=False), encoding="utf-8"
    )
    return root / "project", path, yaml.safe_load(path.read_text(encoding="utf-8"))


def _point_list(points: list[Any], **sampling: Any) -> dict[str, Any]:
    """Return a point-list sampling section with a test-owned seed base."""
    return {"kind": "point_list", "seed_base": 7, "points": copy.deepcopy(points), **sampling}


def _load(transient_campaign: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch, sampling: Any, **options: Any) -> Any:
    """Load the module campaign with ``sampling`` as its authored sampling section."""
    project, path, authored = transient_campaign
    monkeypatch.setenv("PROJECT_ROOT", str(project))
    return config_service.load_campaign_config(path, authored_value={**authored, "sampling": sampling}, **options)


def test_every_point_form_runs_through_the_real_derivation_with_its_named_selection(
    transient_campaign: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """ID points keep nominals, a scalar point its band, a plateau point its choice and a record point its record; order is identity."""
    campaign = _load(transient_campaign, monkeypatch, _point_list([_SCALAR, _ID, _PLATEAU, _RECORD]))
    digest = campaign.point_list["sha256"]
    assert campaign.design_recipe == sampling_service.POINT_LIST_DESIGN_RECIPE
    assert campaign.campaign_name == f"lentil-4__ref-param-ext__points-{digest[:12]}-seed-7"
    assert campaign.designs == {"lentil": {"test": 1, "parameter_ood": 3}}
    assert [(row["list_position"], row["sampling_regime"], row["design_index"], row["case_index"]) for row in campaign.point_list["assignment"]] == [
        (0, "parameter_ood", 0, 2),
        (1, "test", 0, 1),
        (2, "parameter_ood", 1, 3),
        (3, "parameter_ood", 2, 4),
    ]
    natural, extension = campaign.batches
    registry = natural.scientific_values["material"]["parameter_registry"]
    nominal = sampling_service.sample_case(natural, 1)
    assert nominal.values["T_in_base"] == registry["T_in_base"]["nominal"]
    assert nominal.ood_provenance["natural_support_state"] == "natural"
    assert nominal.block_provenance["operation"]["list_position"] == 1
    samples = [sampling_service.sample_case(extension, index) for index in extension.case_indices]
    assert [(sample.ood_provenance["active_unit_id"], sample.ood_provenance["active_record_id"]) for sample in samples] == [
        ("kappa_cv", "kappa_cv__tail_1"),
        ("pressure_bc.plateau_width", "pressure_bc.plateau_width__record_5"),
        ("two_compartment_kinetics", "slow_internal_limited"),
    ]
    assert (samples[0].values["kappa_cv"], samples[1].values["pressure_bc.plateau_width"]) == (0.9, 0.2)
    assert extension.seed_base != natural.seed_base
    reordered = _load(transient_campaign, monkeypatch, _point_list([_ID, _SCALAR, _PLATEAU, _RECORD]))
    assert reordered.point_list["sha256"] != digest
    assert reordered.campaign_digest != campaign.campaign_digest


_REFUSALS: dict[str, tuple[Any, str]] = {
    "other kind": ({"kind": "sobol", "seed_base": 7, "designs": {"lentil": {"test": 1}}}, "sampling.kind must be absent"),
    "designs beside points": (_point_list([_ID], designs={"lentil": {"test": 1}}), "keys are invalid"),
    "empty list": (_point_list([]), "non-empty ordered list"),
    "unknown point key": (_point_list([{**_ID, "weight": 1}]), "keys are invalid"),
    "foreign material": (_point_list([{**_ID, "material": "chickpea"}]), "not a campaign material"),
    "boolean": (_point_list([{**_ID, "values": {"kappa_cv": True}}]), "needs a real value"),
    "numeric string": (_point_list([{**_ID, "values": {"kappa_cv": "0.4"}}]), "needs a real value"),
    "non-finite": (_point_list([{**_ID, "values": {"kappa_cv": float("inf")}}]), "outside its support"),
    "real for integer": (_point_list([{**_ID, "values": {"pressure_bc.feature_count": 2.0}}]), "needs a integer value"),
    "simplex keys": (_point_list([{**_ID, "values": {"schedule.component_weights": {"smooth": 1.0}}}]), "must set exactly the components"),
    "simplex weight outside its support": (
        _point_list([{**_ID, "values": {"schedule.component_weights": {"smooth": 0.85, "event": 0.1, "trend": 0.05}}}]),
        r"leaves its support \[0\.05, 0\.8\] per component",
    ),
    "simplex sum": (
        _point_list([{**_ID, "values": {"schedule.component_weights": {"smooth": 0.5, "event": 0.3, "trend": 0.3}}}]),
        "sum to one",
    ),
    "unknown name": (_point_list([{**_ID, "values": {"kappa_unknown": 1.0}}]), "no sampled primitive"),
    "fixed name": (_point_list([{**_ID, "values": {"eps_bed_ref": 0.4}}]), "no sampled primitive"),
    "derived name": (_point_list([{**_ID, "values": {"r_surf": 1e-4}}]), "no sampled primitive"),
    "outside ID support": (_point_list([{**_ID, "values": {"kappa_cv": 0.9}}]), r"kappa_cv=0\.9 lies outside its support"),
    "unknown band": (_point_list([{**_SCALAR, "ood": {"unit": "kappa_cv", "band": "kappa_cv__tail_2"}}]), "OOD band"),
    "null band": (_point_list([{**_SCALAR, "ood": {"unit": "kappa_cv", "band": None}}]), r"OOD band of 'kappa_cv' None is not configured"),
    "selector of another kind": (_point_list([{**_SCALAR, "ood": {"unit": "kappa_cv", "choice": 0.9}}]), "exactly the one selector"),
    "several selectors": (_point_list([{**_SCALAR, "ood": {**_SCALAR["ood"], "choice": 0.9}}]), "exactly the one selector"),
    "ineligible unit": (_point_list([{**_ID, "ood": {"unit": "rho_bu_dry_ref", "band": "x"}}]), "no profile-eligible unit"),
    "unknown record": (_point_list([{**_RECORD, "ood": {"unit": "two_compartment_kinetics", "record": "missing"}}]), "OOD record"),
    "null record": (
        _point_list([{**_RECORD, "ood": {"unit": "two_compartment_kinetics", "record": None}}]),
        r"OOD record of 'two_compartment_kinetics' None is not configured",
    ),
    "record override": (_point_list([{**_RECORD, "values": {"r_surf_0": 8e-5}}]), "overrides"),
    "scalar selector without value": (_point_list([{**_SCALAR, "values": {}}]), "needs its value"),
    "outside the band": (_point_list([{**_SCALAR, "values": {"kappa_cv": 1.2}}]), r"kappa_cv=1\.2 lies outside its support"),
    "unknown choice": (_point_list([{**_PLATEAU, "ood": {"unit": "pressure_bc.plateau_width", "choice": 0.21}}]), "OOD choice"),
    "date as choice": (
        _point_list([{**_PLATEAU, "ood": {"unit": "pressure_bc.plateau_width", "choice": datetime.date(2026, 1, 1)}}]),
        r"OOD choice of 'pressure_bc\.plateau_width' datetime\.date\(2026, 1, 1\) is not configured",
    ),
    "infeasible nominal companion": (
        _point_list([{"material": "lentil", "values": {"omega_in_base": 0.0145}, "ood": {"unit": "omega_in_base", "band": "omega_in_base__tail_1"}}]),
        r"omega_in_amp=0\.0015 lies outside its conditional support",
    ),
    "plateaus that do not fit": (
        _point_list([{**_PLATEAU, "values": {}, "ood": {"unit": "pressure_bc.plateau_width", "choice": 0.3}}]),
        "feature_count=3",
    ),
    "plateau flank beyond its maximum": (
        _point_list([{**_PLATEAU, "values": {**_PLATEAU["values"], "pressure_bc.feature_sigma": 0.08}}]),
        r"pressure_bc\.feature_sigma=0\.08 lies outside its support \[0\.01, 0\.06\]",
    ),
    "plateau without contribution": (
        _point_list([{**_PLATEAU, "values": {**_PLATEAU["values"], "pressure_bc.cos_share": 1.0}}]),
        "Plateau case without plateau contribution",
    ),
}


_STRUCTURAL = frozenset({"other kind", "designs beside points", "empty list", "unknown point key", "foreign material"})


@pytest.mark.parametrize("name", list(_REFUSALS))
def test_a_point_list_outside_its_contract_is_refused_by_the_loader(
    transient_campaign: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Every refusal is a configuration error of the one loader; a point's error names its index and the parameter."""
    sampling, match = _REFUSALS[name]
    with pytest.raises(config_service.GenerationConfigError, match=match) as refusal:
        _load(transient_campaign, monkeypatch, sampling)
    assert name in _STRUCTURAL or str(refusal.value).startswith("campaign.sampling.points[0] (lentil): ")


def test_material_membership_and_a_missing_nominal_are_refused(
    transient_campaign: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """--materials would change point membership, every campaign material needs a point, and an omitted primitive needs a nominal."""
    with pytest.raises(config_service.GenerationConfigError, match=r"run\.materials is refused"):
        _load(transient_campaign, monkeypatch, _point_list([_ID]), scientific_overrides={"materials": ["lentil"]})
    _project, path, authored = transient_campaign
    with pytest.raises(config_service.GenerationConfigError, match=r"campaign\.materials \['lentil_farm'\] have no point"):
        config_service.load_campaign_config(path, authored_value={**authored, "materials": ["lentil", "lentil_farm"], "sampling": _point_list([_ID])})
    batch = _load(transient_campaign, monkeypatch, _point_list([_ID])).batches[0]
    material = copy.deepcopy(batch.scientific_values["material"])
    del material["parameter_registry"]["kappa_cv"]["nominal"]
    blocks = {block: tuple(plan["parameters"]) for block, plan in batch.scientific_values["sampling"]["blocks"].items()}
    with pytest.raises(sampling_service.InterventionError, match="'kappa_cv' has no configured nominal"):
        sampling_service.canonical_point(
            _ID, family_contract=material, block_parameters=blocks, groups=tuple(batch.scientific_values["parameter_ood"]["groups"])
        )


def test_a_campaign_file_that_repeats_a_key_or_sets_a_value_its_profile_does_not_sample_is_refused(generation_config_factory: Any) -> None:
    """YAML would silently keep the last of two equal keys, so the file is refused; a steady point cannot set a transient-only primitive."""
    config_path, _template = generation_config_factory(simulation_profile="steady_flow")
    authored = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    header = yaml.safe_dump({key: value for key, value in authored.items() if key != "sampling"}, sort_keys=False)
    points = "  points:\n    - material: lentil\n      values:\n        kappa_cv: 0.3\n        kappa_cv: 0.5\n"
    config_path.write_text(f"{header}sampling:\n  kind: point_list\n  seed_base: 7\n{points}", encoding="utf-8")
    with pytest.raises(config_service.GenerationConfigError, match=r"repeats the mapping keys \['kappa_cv'\]"):
        config_service.load_campaign_config(config_path)
    with pytest.raises(config_service.GenerationConfigError, match=r"points\[0\] \(lentil\): 'T_in_base' is no sampled primitive"):
        config_service.load_campaign_config(
            config_path, authored_value={**authored, "sampling": _point_list([{**_ID, "values": {"T_in_base": 305.15}}])}
        )


def test_a_point_list_with_a_plan_rate_is_refused(transient_campaign: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    """A finite roster has no rate stop, so an in-memory authored value that pre-registers a minimum success rate is refused."""
    project, path, authored = transient_campaign
    monkeypatch.setenv("PROJECT_ROOT", str(project))
    with pytest.raises(config_service.GenerationConfigError, match="finite roster without a rate stop"):
        config_service.load_campaign_config(path, authored_value={**authored, "sampling": _point_list([_ID]), "minimum_success_rate": 0.5})


def test_an_explicit_cap_below_the_roster_size_is_refused_and_an_equal_or_larger_one_is_recorded(
    transient_campaign: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A point list admits every point: an explicit cap below its roster size is refused, an equal or larger one is recorded as given."""
    with pytest.raises(config_service.GenerationConfigError, match=r"at least its roster size 3, got 2\."):
        _load(transient_campaign, monkeypatch, _point_list(_ROSTER), execution_overrides={"max_admission_cases": 2})
    for cap in (3, 5):
        campaign = _load(transient_campaign, monkeypatch, _point_list(_ROSTER), execution_overrides={"max_admission_cases": cap})
        assert campaign.execution_values["submission"]["max_admission_cases"] == cap


def test_the_frozen_plan_binds_the_point_list_and_refuses_every_inconsistency(
    transient_campaign: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Equal lists reattach, a changed one is another Source, and the reader and the reservations refuse what the derivation does not give."""
    monkeypatch.setenv("GENERATION_GIT_COMMIT", "a" * 40)
    points = [_ID, _SCALAR, {**_ID, "values": {"kappa_cv": 0.3}}]
    campaign = _load(transient_campaign, monkeypatch, _point_list(points))
    storage = tmp_path / "storage"
    root = lifecycle.create_campaign(campaign, storage_root=storage)
    assert lifecycle.create_campaign(_load(transient_campaign, monkeypatch, _point_list(points)), storage_root=storage) == root
    changed = _load(transient_campaign, monkeypatch, _point_list([*points[:2], {**_ID, "values": {"kappa_cv": 0.31}}]))
    assert (changed.designs, changed.source_name != campaign.source_name) == (campaign.designs, True)
    with pytest.raises(ValueError, match="conflicts with its frozen task or success targets"):
        lifecycle.create_campaign(
            replace(changed, campaign_name=campaign.campaign_name, campaign_digest=campaign.campaign_digest), storage_root=storage
        )
    plan_path = common.paths.resolve_generation_campaign_plan_path(root)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["design_recipe"] == sampling_service.POINT_LIST_DESIGN_RECIPE
    assert plan["point_list"]["canonical"] == campaign.point_list["canonical"]
    assert [point["values"] for point in plan["point_list"]["authored"]] == [{}, {"kappa_cv": 0.9}, {"kappa_cv": 0.3}]
    frozen = lifecycle.campaign_from_frozen_run(
        {
            "campaign_run_id": campaign_runtime.campaign_run_id(campaign, git_commit=COMMIT),
            "remote_storage_root": str(storage),
            "campaign_name": campaign.campaign_name,
            "source_name": campaign.source_name,
            "simulation_profile": campaign.profile.id,
            "campaign_digest": campaign.campaign_digest,
            "campaign_id": campaign.campaign_id,
            "execution_config_digest": common.serialization.canonical_json_sha256(plan["execution_values"]),
            "selected_batch_names": [batch.batch_name for batch in campaign.batches],
            "campaign_config": plan["source_files"][0]["relative_path"],
        },
        require_executable=False,
    )
    assert frozen.point_list == campaign.point_list

    def reserve(**request: Any) -> dict[str, Any]:
        return lifecycle.reserve_candidate(
            campaign.profile.id,
            campaign.source_name,
            "lentil",
            sample={},
            derived_seeds={},
            batch_id=campaign.batches[0].batch_id,
            storage_root=storage,
            **request,
        )

    assert reserve(origin="primary", design_key="test:1", candidate_position=1, target_slot=1, expected_case_id="case_0001")["case_id"] == "case_0001"
    for request in (
        {"origin": "primary", "design_key": "test:9", "candidate_position": 1, "target_slot": 1},
        {"origin": "primary", "design_key": "test:2", "candidate_position": 2, "target_slot": 2},
        {"origin": "replacement", "design_key": "replacement-1", "candidate_position": 1, "target_slot": 1, "expected_case_id": "case_0002"},
    ):
        with pytest.raises(ValueError, match="point-list reservation"):
            reserve(**request)
    assert [
        row["reservation"]["case_id"] for row in lifecycle.candidate_records(campaign.profile.id, campaign.source_name, storage_root=storage)
    ] == ["case_0001"]

    # The ID support batch (list positions 0 and 2) is the first frozen batch.
    tampered = copy.deepcopy(plan)
    tampered["point_list"]["canonical"][0]["values"]["kappa_cv"] = 0.5
    unauthored = copy.deepcopy(plan)
    unauthored["point_list"]["authored"] = []
    reordered = copy.deepcopy(plan)
    reordered["batches"][0]["scientific_values"]["sampling"]["points"].reverse()
    reordered["point_list"]["assignment"] = config_service.point_list_assignment(reordered["batches"])
    reseeded = copy.deepcopy(plan)
    reseeded["batches"][0]["seed_base"] += 1
    redesigned = copy.deepcopy(plan)
    redesigned["batches"][0]["scientific_values"]["sampling"]["design_seed"] += 1
    for broken, match in (
        (tampered, "disagrees with its digest"),
        (
            {key: value for key, value in plan.items() if key != "design_recipe"},
            f"Source {campaign.source_name!r} records no supported design recipe",
        ),
        (unauthored, "authored point list"),
        (reordered, "disagrees with the support batch"),
        (reseeded, "disagrees with the support batch"),
        (redesigned, "disagrees with the support batch"),
    ):
        plan_path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            lifecycle.load_campaign_plan(campaign.profile.id, campaign.source_name, storage_root=storage)


def _steady_campaign(generation_config_factory: Any, fake_comsol: Path, points: list[dict[str, Any]]) -> Any:
    """Load a steady point-list Source of ``points`` whose one node job holds two one-core cases.

    The execution configuration's own cap (1) is below every multi-point roster, so a roster admitted whole shows its own cap.
    """
    config_path, _template = generation_config_factory(
        simulation_profile="steady_flow",
        executable=fake_comsol,
        node_jobs=1,
        cores_per_node=2,
        timeout=1.0,
        max_admission_cases=1,
        license_retry_enabled=False,
    )
    authored = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    authored["sampling"] = _point_list(points)
    config_path.write_text(yaml.safe_dump(authored, sort_keys=False), encoding="utf-8")
    return config_service.load_campaign_config(config_path)


def _steady_roster(generation_config_factory: Any, fake_comsol: Path, world: FakeSlurm, points: list[dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
    """Submit a steady point-list Source of ``points`` as tickets of one node job; return the campaign and its first run record."""
    campaign = _steady_campaign(generation_config_factory, fake_comsol, points)
    return campaign, submit(campaign, world)


def _end_step(world: FakeSlurm, run_id: str, case_id: str, state: str, exit_code: str) -> None:
    """Add the terminal step accounting of the latest dispatch of ``case_id``."""
    manifest = campaign_evidence.load_campaign_run(run_id, storage_root=world.storage)
    record = [item for item in manifest["submissions"] if item["case"]["case_id"] == case_id][-1]
    world.add_step(record["job_id"], int(record["ticket_seq"]) - 1, record["step_name"], state, exit_code)


def _fail_first_point(
    roster: tuple[Any, dict[str, Any]], world: FakeSlurm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, message: str, failure: dict[str, Any]
) -> str:
    """Publish case_0002 as successful and end case_0001 with ``CaseExecutionError(message, **failure)``; return the run id."""
    campaign, first = roster
    run_id = first["campaign_run_id"]
    successful_source_case(campaign.source_name, campaign.batches[0], 2, world.storage, tmp_path / "work")
    _end_step(world, run_id, "case_0002", "COMPLETED", "0:0")

    def failing(*_args: Any, **_kwargs: Any) -> NoReturn:
        raise generation.runtime.CaseExecutionError(message, work_directory=tmp_path / "work", **failure)

    with monkeypatch.context() as step:
        bind_worker(step, first, index=1, step="0", cpus="1")
        step.setattr(source_service, "required_git_commit", lambda: COMMIT)
        step.setattr(campaign_runtime.cluster_service, "run_campaign_case", failing)
        with pytest.raises(generation.runtime.CaseExecutionError):
            campaign_runtime.run_campaign_case_job(
                run_id, first["submissions"][0]["case"]["batch_name"], 1, storage_root=world.storage, work_root=tmp_path / "work"
            )
    _end_step(world, run_id, "case_0001", "FAILED", "1:0")
    return run_id


def test_a_successful_roster_completes_and_seals_its_points(
    generation_config_factory: Any, fake_comsol: Path, world: FakeSlurm, tmp_path: Path
) -> None:
    """Every point succeeds: ordinary completion and sealing of exactly the listed points."""
    campaign, first = _steady_roster(generation_config_factory, fake_comsol, world, [_ID])
    successful_source_case(campaign.source_name, campaign.batches[0], 1, world.storage, tmp_path / "work")
    _end_step(world, first["campaign_run_id"], "case_0001", "COMPLETED", "0:0")
    assert campaign_runtime.feed_campaign(first["campaign_run_id"], storage_root=world.storage)["state"] == "complete"
    pool = lifecycle.load_selected_pool("steady_flow", campaign.source_name, storage_root=world.storage)
    assert [row["case_id"] for row in pool["selected"]] == ["case_0001"]


def test_a_roster_without_an_explicit_cap_records_its_size_and_dispatches_every_point(
    generation_config_factory: Any, fake_comsol: Path, world: FakeSlurm
) -> None:
    """Without an explicit cap the roster size replaces the execution configuration's smaller cap; every point is dispatched."""
    campaign, first = _steady_roster(generation_config_factory, fake_comsol, world, _ROSTER)
    assert (campaign.execution_values["submission"]["max_admission_cases"], first["submission_config"]["max_admission_cases"]) == (3, 3)
    run = campaign_evidence.load_campaign_run(first["campaign_run_id"], storage_root=world.storage)
    assert [(item["case"]["case_id"], item["status"]) for item in run["submissions"]] == [
        ("case_0001", "dispatched"),
        ("case_0002", "dispatched"),
        ("case_0003", "dispatched"),
    ]


def test_a_submission_cap_override_is_checked_before_writing_and_a_valid_one_is_kept(
    generation_config_factory: Any, fake_comsol: Path, world: FakeSlurm
) -> None:
    """A submission cap override follows the loader's rule: refused before writing when invalid, raising the run's cap when larger."""
    campaign = _steady_campaign(generation_config_factory, fake_comsol, _ROSTER)
    campaign_plan = common.paths.resolve_generation_campaign_plan_path(
        common.paths.resolve_generation_campaign_directory(campaign.profile.id, campaign.source_name, storage_root=world.storage)
    )
    for cap in (True, 3.5):
        with pytest.raises(ValueError, match="override must be a positive integer"):
            submit(campaign, world, max_admission_cases=cap)
    with pytest.raises(config_service.GenerationConfigError, match=r"at least its roster size 3, got 2\."):
        submit(campaign, world, max_admission_cases=2)
    assert not campaign_plan.exists()
    first = submit(campaign, world)
    world.set_state(first["node_jobs"][0]["job_id"], "COMPLETED")
    continued = submit(campaign, world, max_admission_cases=5)
    assert [epoch["submission_config"]["max_admission_cases"] for epoch in lifecycle.execution_epochs(continued)] == [3, 5]


def test_a_refused_input_realization_stops_input_generation_and_decides_no_point(
    generation_config_factory: Any, fake_comsol: Path, world: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A field refusal of a later point surfaces unchanged and decides nothing; the earlier point of its batch keeps its reservation."""
    campaign = _steady_campaign(generation_config_factory, fake_comsol, [_ID, {**_ID, "values": {"kappa_cv": 0.3}}])
    refusal = fields_service.PorositySupportError("test-owned field refusal of list position 1", retryable=False)
    realize = fields_service.generate_spatial_fields

    def refuse_second_point(simulation_profile: str, grid: Any, values: dict[str, Any], **options: Any) -> Any:
        if values["kappa_cv"] == 0.3:
            raise refusal
        return realize(simulation_profile, grid, values, **options)

    monkeypatch.setattr(fields_service, "generate_spatial_fields", refuse_second_point)
    with pytest.raises(fields_service.PorositySupportError) as stopped:
        submit(campaign, world)
    assert (stopped.type, str(stopped.value)) == (fields_service.PorositySupportError, str(refusal))
    records = lifecycle.candidate_records("steady_flow", campaign.source_name, storage_root=world.storage)
    assert [(row["reservation"]["case_id"], row["decision"]) for row in records] == [("case_0001", None)]


@pytest.mark.parametrize(
    ("message", "failure", "reason"),
    [
        (_STALLED, {"runtime_reason": "stalled"}, "stalled"),
        (
            "required export exports/field.csv is missing",
            {"failure_stage": "exports", "missing_or_invalid_artifacts": ("exports/field.csv",)},
            "CaseExecutionError",
        ),
    ],
    ids=["stalled", "missing export"],
)
def test_a_failed_point_is_decided_by_itself_and_blocks_the_run_only_once_its_node_jobs_ended(
    generation_config_factory: Any,
    fake_comsol: Path,
    world: FakeSlurm,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    message: str,
    failure: dict[str, Any],
    reason: str,
) -> None:
    """A terminal solver or validation outcome is the point's failure; the run is blocked by it only once its drained node job ended."""
    roster = _steady_roster(generation_config_factory, fake_comsol, world, [_ID, {**_ID, "values": {"kappa_cv": 0.3}}])
    campaign = roster[0]
    run_id = _fail_first_point(roster, world, tmp_path, monkeypatch, message=message, failure=failure)
    assert campaign_runtime.feed_campaign(run_id, storage_root=world.storage)["state"] != "blocked"
    records = lifecycle.candidate_records("steady_flow", campaign.source_name, storage_root=world.storage)
    assert [(row["reservation"]["origin"], row["decision"]["outcome"]) for row in records] == [("primary", "failed"), ("primary", "successful")]
    assert records[0]["decision"]["reason_code"] == reason

    draining = campaign_runtime.feed_campaign(run_id, storage_root=world.storage)
    assert draining["state"] != "blocked"
    assert [(job["draining"], job["stop_ticket_seq"] is not None) for job in draining["node_jobs"]] == [(True, True)]
    status = campaign_runtime.campaign_status(run_id, storage_root=world.storage)
    assert (status["open_node_jobs"], status["point_list_stop"]) == (1, None)
    world.set_state(draining["node_jobs"][0]["job_id"], "COMPLETED")

    blocked = campaign_runtime.feed_campaign(run_id, storage_root=world.storage)
    assert blocked["state"] == "blocked"
    assert [item["case"]["case_id"] for item in blocked["submissions"]] == ["case_0001", "case_0002"]
    status = campaign_runtime.campaign_status(run_id, storage_root=world.storage)
    assert (status["open_node_jobs"], status["success_rate_stop"], status["admission_cap_stop"]) == (0, None, None)
    assert status["point_list_stop"].startswith(lifecycle.POINT_LIST_FAILURE_REASON)
    assert f"case_0001 (point 0, {reason})" in status["point_list_stop"]
    assert not common.paths.resolve_generation_selected_pool_path(
        common.paths.resolve_generation_campaign_directory("steady_flow", campaign.source_name, storage_root=world.storage)
    ).exists()
    with pytest.raises(lifecycle.NoReplacementError):
        lifecycle.materialize_replacement_batch(campaign, campaign.batches[0].batch_id, storage_root=world.storage)
    with pytest.raises(ValueError, match="rate amendment"):
        lifecycle.amend_minimum_success_rate(
            "steady_flow", campaign.source_name, "lentil", minimum_success_rate=0.5, reason="x", storage_root=world.storage
        )
