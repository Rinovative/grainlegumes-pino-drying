"""Exercise Generation controller decisions against isolated service evidence.

Responsibilities:
  - Check that a campaign is prepared, submitted and continued in order, and when a failure or a deficit stops its driver
  - Check that a complete, blocked or cancelled campaign holds the driver until its node jobs ended, the settled ones within one bound
  - Check that a public run freezes the source, including uncommitted changes, and submits its controller as a driver job from the login node
  - Check that scientific and resource options reach every service call and the continuation, and storage containment
  - Check that the public minimum-success-rate amendment is a read-only admission delegating to the service operation
  - Check the documented stage lines, the one plain report of an expected failure, and that logs follow the campaign as soon as it exists
  - Check that the runtime log of a scheduled operation summarizes a returned JSON object and keeps every other output raw

Design principles:
  - Service effects and ordering are asserted through isolated controller boundaries
  - A failing board leaves the outcome of a run unchanged

This module does NOT:
  - Simulate COMSOL numerics or replace persisted-data validation
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn

import pytest

from src import common
from src.generation import generation_campaign_status as status_service
from src.generation import generation_run as run_service
from src.generation.cases import generation_cases_config as config_service
from src.generation.cli import cli_generation_controller as public_cli
from src.generation.generation_controller import GenerationController, GenerationControllerError, RunPlan
from src.generation.runtime import generation_runtime_host as host_service
from src.generation.runtime.generation_runtime_host import GenerationCommandError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_DIGEST = "b" * 64
_CONFIG = "configs/02_datasets/steady_flow/test.yaml"
_CANONICAL = "source~steady_flow~lentil-d1__reference-range__lhs-s9910"
_QUIESCENT = "completed_with_failures"
_ALLOCATED = {"SLURM_JOB_ID": "865511", "SLURM_CPUS_PER_TASK": "2", "SLURMD_NODENAME": "hpc119"}


def _admission(
    tree: Path | None = None, *, commit: str = "c" * 40, snapshot_path: str = "/test/snapshot.json", uncommitted: bool = False
) -> host_service.SourceAdmission:
    """Return a test-owned admission whose frozen tree is ``tree``."""
    return host_service.SourceAdmission(
        commit, _DIGEST, snapshot_path, _DIGEST, f"{commit[:12]}-{_DIGEST[:12]}", tree or Path("/test/tree"), uncommitted
    )


def _canonical_plan(**payload: Any) -> RunPlan:
    """Return the run plan of the canonical campaign, with extra payload fields."""
    value = {"run_kind": "campaign", "identity": _CANONICAL, "config_path": _CONFIG, **payload}
    return RunPlan("campaign", _CANONICAL, _CONFIG, "steady_flow_id_dataset", "steady_flow", value)


def _canonical_status(
    campaign_state: str,
    case_states: tuple[str, ...],
    *,
    decisions: tuple[str | None, ...] | None = None,
    **fields: Any,
) -> str:
    """Represent the current source status returned by campaign-status, without a pending or running dispatch unless given."""
    cases = [
        {"material": "lentil", "case_id": f"case_{index:04d}", "state": state, "classified_state": state, "terminal_decision": decision}
        for index, (state, decision) in enumerate(zip(case_states, decisions or (None,) * len(case_states), strict=True), start=1)
    ]
    counts = {"successful": case_states.count("successful"), "replacement_deficit": fields.pop("replacement_deficit", 0)}
    value = {"campaign_run_id": _CANONICAL, "campaign_state": campaign_state, "counts": counts, "cases": cases}
    return json.dumps({**value, "pending_jobs": 0, "running_jobs": 0, "node_job_intent": None, **fields})


def _state(state: str = _QUIESCENT) -> str:
    """Represent one submit-campaign or resume-campaign response."""
    return json.dumps({"campaign_run_id": _CANONICAL, "state": state})


def _settling(open_node_jobs: int, **fields: Any) -> str:
    """Represent a status with no pending or running dispatch and ``open_node_jobs`` node jobs still open."""
    return json.dumps({"campaign_run_id": _CANONICAL, "pending_jobs": 0, "running_jobs": 0, "open_node_jobs": open_node_jobs, **fields})


@dataclass
class FakePort:
    """Return controlled service evidence and retain observable operation order."""

    storage: Path
    responses: dict[str, list[str | GenerationCommandError]] = field(default_factory=dict)
    repository: Path = Path("test-repository")
    commit: str = "c" * 40
    calls: list[tuple[str, tuple[str, ...], bool | None]] = field(default_factory=list)
    attached: list[Path] = field(default_factory=list)

    def attach_logs(self, campaign_directory: Path) -> None:
        """Record the campaign the driver's logs are linked into."""
        self.attached.append(campaign_directory)

    def choose_tree(self, **_kwargs: Any) -> NoReturn:
        """Refuse tree selection: controller tests run as the process inside the tree."""
        pytest.fail("unexpected tree choice")

    def submit_tree(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        """Refuse launcher submission: controller tests run as the process inside the tree."""
        pytest.fail("unexpected launcher submission")

    def config_file(self, value: str) -> tuple[Path, str]:
        """Return the configured fixture path without touching a repository."""
        relative = value.removeprefix(str(self.repository) + "/")
        return self.repository / relative, relative

    def comsol_version(self, module: str, executable: str) -> str:
        """Return fixed native runtime identity."""
        assert (module, executable) == ("Comsol/v6.4", "comsol")
        return "COMSOL Multiphysics 6.4.0.293"

    def verify_execution(self) -> None:
        """Treat the isolated worker boundary as ready."""

    def call(self, operation: str, *arguments: str, scheduled: bool | None = None, **_kwargs: Any) -> str:
        """Return one queued response or the default persisted service state."""
        self.calls.append((operation, arguments, scheduled))
        queued = self.responses.get(operation)
        if queued:
            value = queued.pop(0)
            if isinstance(value, GenerationCommandError):
                raise value
            return value
        if operation == "validate-config":
            resources = {
                "cluster": {"cores_per_case": 4, "cores_per_node": 32, "node_jobs": 2, "node_job_wall_time": "08:00:00"},
                "submission": {"max_admission_cases": 2, "poll_interval_seconds": 1},
                "site": {"partition": "standard", "comsol_module": "Comsol/v6.4", "python_executable": "python3", "comsol_executable": "comsol"},
            }
            return json.dumps({"campaign_purpose": "steady_flow_id_dataset", "execution_resources": resources})
        if operation == "prepare-campaign-inputs":
            # The real input preparation creates the campaign directory; the controller attaches its logs only once it exists.
            _campaign_directory(self.storage).mkdir(parents=True, exist_ok=True)
            return "canonical-inputs\t1\t0"
        if operation == "campaign-status":
            return _settling(0)  # once the queued statuses are used up the campaign is complete and its node jobs have settled
        return _state("complete")

    def operations(self) -> list[str]:
        """Return the called service operations in order."""
        return [name for name, _arguments, _scheduled in self.calls]


def _campaign_directory(storage: Path) -> Path:
    """Return the directory of the canonical campaign."""
    parts = common.paths.campaign_run_parts(_CANONICAL)
    assert parts is not None
    return common.paths.resolve_generation_campaign_directory(*parts, storage_root=storage)


@pytest.fixture
def port(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakePort:
    """Give each test an isolated durable storage root and a driver that polls without waiting."""
    monkeypatch.setattr("src.generation.generation_controller.time.sleep", lambda _: None)
    storage = tmp_path / "storage"
    storage.mkdir()
    return FakePort(storage)


def _advance_clock_per_read(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Let each settle-window clock read advance by ``seconds``."""
    ticks = iter(range(10_000))
    monkeypatch.setattr("src.generation.generation_controller.time.monotonic", lambda: next(ticks) * seconds)


# -- campaign continuation --


@pytest.mark.parametrize(
    ("state", "status"),
    [
        ("active", _canonical_status("active", ("running", "never_started"), running_jobs=1)),
        ("scheduler_unknown", _canonical_status("scheduler_unknown", ("pending", "never_started"), node_job_intent="0123456789abcdef")),
    ],
    ids=["active", "scheduler_unknown"],
)
def test_canonical_campaign_prepares_submits_and_resumes_in_order(port: FakePort, state: str, status: str) -> None:
    """The public controller advances one stable source campaign; an unknown scheduler state stays with the service owner."""
    port.responses = {"submit-campaign": [_state(state)], "campaign-status": [status]}
    result = GenerationController(port).run(_canonical_plan(), _CONFIG)
    assert (result.run_id, result.result) == (_CANONICAL, "OK")
    assert port.operations() == [
        "validate-config",
        "prepare-campaign-inputs",
        "submit-campaign",
        "campaign-status",
        "resume-campaign",
        "campaign-status",
    ]


def test_canonical_campaign_returns_at_recorded_fresh_admission_cap(port: FakePort, capsys: pytest.CaptureFixture[str]) -> None:
    """The public run command exits once the admitted cases are successful and the cap holds the others."""
    port.responses["submit-campaign"] = [_state("staged")]
    port.responses["campaign-status"] = [_canonical_status("staged", ("successful", "never_started", "never_started"))]
    assert GenerationController(port).run(_canonical_plan(), _CONFIG).result == "STAGED"
    assert "GENERATION STAGED" in capsys.readouterr().out
    assert "resume-campaign" not in port.operations()


def test_canonical_campaign_fails_on_an_undecided_failure_that_persists_through_the_settle_window(
    port: FakePort, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed first source case is reconciled until the settle window passes, then reported with the fail-case route."""
    _advance_clock_per_read(monkeypatch, 61.0)
    undecided = _canonical_status(_QUIESCENT, ("failed", "never_started"))
    port.responses = {"submit-campaign": [_state()], "campaign-status": [undecided] * 3, "resume-campaign": [_state()] * 2}
    with pytest.raises(GenerationControllerError, match="lentil case_0001") as failure:
        GenerationController(port).run(_canonical_plan(), _CONFIG)
    instruction = re.search(r"`([^`]*fail-case[^`]*)`", str(failure.value))
    assert instruction is not None
    assert instruction[1] == f"./scripts/generation fail-case {_CANONICAL} MATERIAL CASE_ID --reason-code CODE --detail TEXT"
    assert "rerun the same command" in str(failure.value)  # docs/03_generation.md: record the failure, then rerun the same command
    assert port.operations()[-3:] == ["campaign-status", "resume-campaign", "campaign-status"]


def test_canonical_campaign_survives_a_failure_that_disappears_within_the_settle_window(port: FakePort, monkeypatch: pytest.MonkeyPatch) -> None:
    """A status right after a job's end can predate its evidence: only a failure that stays undecided for one whole window stops the driver.

    The window starts again after each status without one, and a failure with a recorded decision is none.
    """
    _advance_clock_per_read(monkeypatch, 50.0)
    cases = ("failed", "successful", "successful")
    stale = _canonical_status(_QUIESCENT, cases)
    decided = _canonical_status(_QUIESCENT, cases, decisions=("failed", "successful", "successful"))
    port.responses["submit-campaign"] = [_state()]
    port.responses["campaign-status"] = [stale, stale, decided, stale, stale, decided]
    port.responses["resume-campaign"] = [_state()] * 5
    assert GenerationController(port).run(_canonical_plan(), _CONFIG).result == "OK"
    # The driver runs every feed in its own job, one call per poll.
    assert [scheduled for operation, _arguments, scheduled in port.calls if operation == "resume-campaign"] == [False] * 6


def test_canonical_campaign_fails_on_an_unfillable_deficit_with_the_success_rate_stop(port: FakePort, monkeypatch: pytest.MonkeyPatch) -> None:
    """A decided failure whose slot no replacement can fill ends the driver once reconciliation plans nothing more, naming the stop."""
    _advance_clock_per_read(monkeypatch, 61.0)
    stop = "Stopped: lentil (test): k/n 1/2. Lower s with amend-replacements."
    cases = ("failed", "successful")
    unfilled = _canonical_status(_QUIESCENT, cases, decisions=cases, replacement_deficit=1, success_rate_stop=stop)
    port.responses = {"submit-campaign": [_state()], "campaign-status": [unfilled] * 3, "resume-campaign": [_state()] * 2}
    with pytest.raises(GenerationControllerError, match=r"has 1 unfilled success slot.*" + re.escape(stop)):
        GenerationController(port).run(_canonical_plan(), _CONFIG)
    assert port.operations()[-3:] == ["campaign-status", "resume-campaign", "campaign-status"]


@pytest.mark.parametrize("field", ["success_rate_stop", "admission_cap_stop", "point_list_stop"])
def test_blocked_campaign_names_its_stop_and_its_restart_preserves_admission_and_scientific_flags(port: FakePort, field: str) -> None:
    """A blocked campaign reports its success-rate, cap or point-list stop from its status; its continuation keeps the original constraints."""
    plan = _canonical_plan(scientific_overrides={"materials": ["lentil"], "duration_hours": 4, "revision": "producer-fix"})
    stop = "Stopped: lentil (test): k/n 1/4."
    port.responses = {"submit-campaign": [_state("blocked")], "campaign-status": [_settling(0, **{field: stop})]}
    with pytest.raises(GenerationControllerError, match="blocked") as failure:  # the sibling stops name another state
        GenerationController(port).run(plan, _CONFIG, max_admission_cases=2)
    assert stop in str(failure.value)
    submission = next(arguments for operation, arguments, _scheduled in port.calls if operation == "submit-campaign")
    assert submission[-2:] == ("--max-admission-cases", "2")
    assert failure.value.next_command is not None
    continuation = shlex.split(failure.value.next_command)
    assert continuation[:3] == ["./scripts/generation", "run", _CONFIG]
    # Every flag-value pair, each once in any order: a repeated flag would leave the CLI to refuse or override one of its values.
    assert sorted(zip(continuation[3::2], continuation[4::2], strict=True)) == [
        ("--duration-hours", "4"),
        ("--materials", "lentil"),
        ("--max-admission-cases", "2"),
        ("--revision", "producer-fix"),
    ]


def test_normal_resource_flags_reach_inspection_submission_and_restart(port: FakePort) -> None:
    """One recorded request governs actual inspection, feeding and continuation."""
    overrides = {"node_jobs": 1, "cores_per_case": 8, "case_timeout_seconds": 1500, "no_retry": True, "max_admission_cases": 4}
    port.responses["submit-campaign"] = [_state("license_wait_exhausted")]
    with pytest.raises(GenerationControllerError, match="licence wait budget") as failure:
        GenerationController(port).run(_canonical_plan(execution_overrides=overrides), _CONFIG, max_admission_cases=4)
    flags = "--node-jobs 1 --cores-per-case 8 --case-timeout-seconds 1500 --no-retry --max-admission-cases 4"
    for operation in ("validate-config", "prepare-campaign-inputs", "submit-campaign"):
        arguments = " ".join(next(args for op, args, _scheduled in port.calls if op == operation))
        assert flags in arguments
        assert arguments.count("--max-admission-cases") == 1
    assert failure.value.next_command == f"./scripts/generation run {_CONFIG} {flags}"


def test_authored_campaign_carries_its_mapping_and_overrides_through_every_command(port: FakePort) -> None:
    """An authored campaign runs through the existing commands without a second YAML and reports its Source."""
    authored = {"schema_kind": "generation_source_campaign", "revision": "readable-source"}
    overrides: dict[str, Any] = {"execution_overrides": {"node_jobs": 1}, "scientific_overrides": {"duration_hours": 4.0}}
    port.responses["resolve-generation-run"] = [json.dumps(_canonical_plan(authored_value=authored, **overrides).payload)]
    result = GenerationController(port).run_authored_campaign("configs/02_datasets/plan.yaml", authored, **overrides)
    assert (result.result, result.source_name) == ("OK", _CANONICAL.split("~")[2])
    carrying = ["resolve-generation-run", "validate-config", "prepare-campaign-inputs", "submit-campaign"]
    assert port.operations()[:4] == carrying
    for _operation, arguments, _scheduled in port.calls[:4]:
        assert json.loads(arguments[arguments.index("--authored-value-json") + 1]) == authored
        assert arguments[arguments.index("--node-jobs") + 1] == "1"
        assert arguments[arguments.index("--duration-hours") + 1] == "4.0"


def test_completed_campaign_waits_until_its_node_jobs_have_ended(port: FakePort) -> None:
    """A complete campaign whose node job still runs is reconciled again before the driver reports success."""
    port.responses["campaign-status"] = [_settling(1)]
    assert GenerationController(port).run(_canonical_plan(), _CONFIG).result == "OK"
    assert port.operations()[-3:] == ["campaign-status", "resume-campaign", "campaign-status"]


@pytest.mark.parametrize("state", ["complete", "blocked"])
def test_a_settled_campaign_whose_node_job_never_ends_stops_the_driver_after_the_settle_bound(
    port: FakePort, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """The driver polls a complete and a blocked campaign for the same bound, then stops naming the state."""
    _advance_clock_per_read(monkeypatch, 900.0)
    port.responses = {"submit-campaign": [_state(state)], "campaign-status": [_settling(1)] * 2, "resume-campaign": [_state(state)]}
    with pytest.raises(GenerationControllerError, match=f"is {state} but node jobs or dispatches did not settle within 1800 s"):
        GenerationController(port).run(_canonical_plan(), _CONFIG)
    assert port.operations()[-3:] == ["campaign-status", "resume-campaign", "campaign-status"]


def test_a_cancelled_campaign_is_polled_until_its_node_jobs_ended_and_then_needs_an_explicit_continuation(port: FakePort) -> None:
    """The driver of a cancelled campaign ends only after its node job did."""
    state = "cancel_requested"
    port.responses = {"submit-campaign": [_state(state)], "campaign-status": [_settling(1)], "resume-campaign": [_state(state)]}
    with pytest.raises(GenerationControllerError, match=f"explicit continuation from state '{state}'"):
        GenerationController(port).run(_canonical_plan(), _CONFIG)
    assert port.operations()[-3:] == ["campaign-status", "resume-campaign", "campaign-status"]


# -- status, readiness and reports --


def test_canonical_status_and_cancel_accept_structured_handle(port: FakePort) -> None:
    """Status prints the readable summary, or on request the whole payload as JSON; status and cancellation admit the canonical run handle."""
    status = {"campaign_run_id": _CANONICAL, "campaign_state": "active"}
    port.responses["campaign-status"] = [json.dumps(status)] * 2
    controller = GenerationController(port)
    assert controller.status(_CANONICAL) == status_service.format_campaign_status_summary(status)
    assert json.loads(controller.status(_CANONICAL, as_json=True)) == status
    controller.cancel(_CANONICAL)
    assert port.operations() == ["campaign-status", "campaign-status", "cancel-campaign"]


def test_preflight_checks_execution_readiness_without_starting_work(port: FakePort) -> None:
    """Readiness reads the resource contract, the node launcher and the COMSOL version, and submits nothing."""
    result = GenerationController(port).preflight(_canonical_plan())
    assert result.startswith("PREFLIGHT COMPLETE")
    fields = dict(re.findall(r"(\w+)=(.+?)(?= \w+=|$)", result))
    assert fields == {"plan": _CANONICAL, "kind": "campaign", "host": "shared-filesystem", "COMSOL": "COMSOL Multiphysics 6.4.0.293"}
    assert port.operations() == ["validate-config"]


def test_each_stage_prints_its_line_and_its_duration(port: FakePort, capsys: pytest.CaptureFixture[str]) -> None:
    """The documented driver log: ``[n/N] STAGE`` when a stage starts and ``[n/N] STAGE done in DURATION`` when it ends."""
    GenerationController(port).run(_canonical_plan(), _CONFIG)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[")]
    assert len(lines) == 8
    assert _CANONICAL in lines[0]  # the first stage starts with the resolved plan instead of its name
    for number, (start, end) in enumerate(zip(lines[::2], lines[1::2], strict=True), start=1):
        stage = re.fullmatch(rf"\[{number}/4\] (.+) done in \d+ s", end)
        assert stage is not None, end
        assert start.startswith(f"[{number}/4] ") if number == 1 else start == f"[{number}/4] {stage[1]}"


def test_a_board_that_cannot_be_rendered_is_reported_once_and_changes_no_outcome(
    port: FakePort, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Presentation never stops a paid run: the driver polls on to completion."""

    def broken(*_args: Any, **_kwargs: Any) -> NoReturn:
        message = "render broke"
        raise ValueError(message)

    monkeypatch.setattr(status_service.CampaignBoard, "observe", broken)
    port.responses["submit-campaign"] = [_state("active")]
    port.responses["campaign-status"] = [_canonical_status("active", ("running",), running_jobs=1)] * 2
    port.responses["resume-campaign"] = [_state("active")]
    assert GenerationController(port).run(_canonical_plan(), _CONFIG).result == "OK"
    assert capsys.readouterr().err.splitlines() == ["status board unavailable: render broke"]


@pytest.mark.parametrize("failing", ["prepare-campaign-inputs", "submit-campaign"])
def test_logs_are_attached_once_the_campaign_exists_also_when_its_submission_fails(port: FakePort, failing: str) -> None:
    """A failure after the campaign exists still attaches the logs; a failure before it neither attaches nor creates the campaign."""
    port.responses[failing] = [GenerationCommandError(failing, 3, "boom")]
    with pytest.raises(GenerationCommandError):
        GenerationController(port).run(_canonical_plan(), _CONFIG)
    campaign = _campaign_directory(port.storage)
    assert port.attached == ([] if failing == "prepare-campaign-inputs" else [campaign])
    assert campaign.is_dir() is (failing == "submit-campaign")


def test_an_expected_failure_carries_its_stage_and_continuation_for_the_one_plain_report(port: FakePort, capsys: pytest.CaptureFixture[str]) -> None:
    """The error, not the controller, reports the failure: FAILED with the stage and message, then the command that continues."""
    port.responses["submit-campaign"] = [_state("license_wait_exhausted")]
    with pytest.raises(GenerationControllerError) as failure:
        GenerationController(port).run(_canonical_plan(), _CONFIG, max_admission_cases=1)
    error = failure.value
    assert error.stage == "campaign submission and reconciliation"
    assert error.report().splitlines() == [  # documented: FAILED: STAGE: MESSAGE, then Next: COMMAND
        f"FAILED: {error.stage}: {error}",
        f"Next: ./scripts/generation run {_CONFIG} --max-admission-cases 1",
    ]
    assert "FAILED" not in capsys.readouterr().err


@pytest.mark.parametrize("step", ["plan resolution", "preflight"])
def test_a_failure_before_a_run_carries_its_stage_and_the_dry_run_that_checks_the_config_again(
    port: FakePort, capsys: pytest.CaptureFixture[str], step: str
) -> None:
    """Plan resolution and preflight name the dry run that checks the config again."""
    controller = GenerationController(port)
    operation = "resolve-generation-run" if step == "plan resolution" else "validate-config"
    port.responses[operation] = [GenerationCommandError(operation, 2, "invalid config")]
    with pytest.raises(GenerationCommandError):
        controller.plan(_CONFIG) if step == "plan resolution" else controller.preflight(_canonical_plan())
    assert capsys.readouterr().err.splitlines()[:2] == [f"FAILED: {step}", f"Next: ./scripts/generation run {_CONFIG} --dry-run"]


def test_a_failing_status_suggests_no_dry_run(port: FakePort, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Status only reads, so a failed plan resolution there names no dry run of a run as the next command."""
    (tmp_path / _CONFIG).parent.mkdir(parents=True)
    (tmp_path / _CONFIG).touch()
    port.repository = tmp_path
    port.responses["resolve-generation-run"] = [GenerationCommandError("resolve-generation-run", 2, "invalid config")]
    with pytest.raises(GenerationCommandError):
        GenerationController(port).status(_CONFIG)
    assert "Next:" not in capsys.readouterr().err


def test_an_unexpected_failure_is_still_reported_by_the_controller_before_its_traceback(port: FakePort, capsys: pytest.CaptureFixture[str]) -> None:
    """Only expected controller errors move to the CLI report; anything else keeps the stage report and then raises."""
    port.responses["submit-campaign"] = [GenerationCommandError("submit-campaign", 3, "boom")]
    with pytest.raises(GenerationCommandError):
        GenerationController(port).run(_canonical_plan(), _CONFIG)
    failed, identity, following, *_traceback = capsys.readouterr().err.splitlines()
    assert failed == "FAILED: campaign submission and reconciliation"
    assert identity.endswith(_CANONICAL)
    assert following == f"Next: ./scripts/generation run {_CONFIG}"


# -- public commands --


@pytest.mark.parametrize(
    ("options", "partition", "wall_time"),
    [
        ([], "standard", "06:00:00"),
        (["--driver-partition", "long", "--driver-time", "1-12:00:00"], "long", "1-12:00:00"),
    ],
)
def test_public_run_freezes_the_dirty_source_and_submits_its_controller_as_a_driver_job(
    monkeypatch: pytest.MonkeyPatch,
    generation_config_factory: Any,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    partition: str,
    wall_time: str,
) -> None:
    """A run on the login node admits uncommitted changes, resolves the plan, and submits the controller from the tree instead of running it."""
    config_path, _template = generation_config_factory(simulation_profile="transient_drying", natural_count=4)
    repository = config_path.parents[3]
    relative = config_path.relative_to(repository).as_posix()
    campaign_name = config_service.load_campaign_config(config_path).source_name
    commit = "a" * 40
    admissions: list[bool] = []
    submissions: list[dict[str, Any]] = []

    def admit(_layout: object, *, freeze: bool) -> host_service.SourceAdmission:
        admissions.append(freeze)
        return _admission(repository, commit=commit, uncommitted=True)

    def resolve(_host: host_service.GenerationHost, operation: str, config: str, _commit_option: str, requested_commit: str, **_kwargs: Any) -> str:
        assert (operation, requested_commit) == ("resolve-generation-run", commit)
        return json.dumps(run_service.resolve_generation_run(config, source_commit=commit, repository_root=repository).to_payload())

    def submit(controller: GenerationController, plan: RunPlan, **values: Any) -> host_service.SubmittedLauncher:
        assert isinstance(controller.port, host_service.GenerationHost)
        submissions.append({"identity": plan.identity, **values})
        return host_service.SubmittedLauncher("4711", "tree-id", Path("/logs/generation-4711.log"))

    monkeypatch.chdir(repository)
    monkeypatch.delenv("SOURCE_TREE_ID", raising=False)
    monkeypatch.setattr(public_cli.host_service.HostLayout, "resolve", lambda _repository: SimpleNamespace(repository=repository))
    monkeypatch.setattr(public_cli.host_service, "admit_source", admit)
    monkeypatch.setattr(host_service.GenerationHost, "call", resolve)
    monkeypatch.setattr(GenerationController, "submit_run_tree", submit)
    monkeypatch.setattr(GenerationController, "run", lambda *_args, **_kwargs: pytest.fail("the login node ran the controller"))

    assert public_cli.main(["run", relative, *options]) == 0
    assert admissions == [True]
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"status": "SUBMITTED", "job_id": "4711", "tree_id": "tree-id", "log_path": "/logs/generation-4711.log"}
    assert f"Source: shared HEAD {commit} (snapshot carries uncommitted changes)" in captured.err
    assert submissions == [
        {
            "identity": f"source~transient_drying~{campaign_name}",
            "module": "src.generation.cli.cli_generation_controller",
            "arguments": ["run", relative, *options],
            "continue_with_current_code": False,
            "job": host_service.LauncherJob("generation-transient_drying", "generation", partition, wall_time),
        }
    ]


@pytest.mark.parametrize(
    ("option", "named"),
    [("--driver-partition=rsm", "rsm"), ("--driver-time=00:00:00", "00:00:00"), ("--revision=Upper", "'Upper'")],
    ids=["partition", "time", "revision"],
)
def test_public_run_refuses_a_malformed_option_before_any_source_is_frozen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], option: str, named: str
) -> None:
    """Driver settings and the revision label are checked on the login node before admission, so a typo never freezes a snapshot."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SOURCE_TREE_ID", raising=False)
    monkeypatch.setattr(host_service, "admit_source", lambda *_args, **_kwargs: pytest.fail("the source was admitted"))
    assert public_cli.main(["run", "campaign.yaml", option]) == 2
    assert named in capsys.readouterr().err


def _run_in_source_tree(monkeypatch: pytest.MonkeyPatch, directory: Path, options: list[str], run: Callable[..., Any]) -> tuple[int, list[Any]]:
    """Run the public command as the driver job in its tree with ``run`` as its controller; return its exit status and the planned options."""
    planned: list[tuple[str, ...]] = []

    class Controller:
        def __init__(self, _port: object) -> None:
            self.run = run

        def plan(self, _config: str, *, scientific_arguments: tuple[str, ...] = ()) -> RunPlan:
            planned.append(scientific_arguments)
            return _canonical_plan()

        def submit_run_tree(self, *_args: Any, **_kwargs: Any) -> NoReturn:
            pytest.fail("a driver job submitted itself again")

    monkeypatch.chdir(directory)
    monkeypatch.setenv("SOURCE_TREE_ID", "a" * 12 + "-" + "b" * 12)
    monkeypatch.setattr(public_cli.host_service.HostLayout, "resolve", lambda _repository: object())
    monkeypatch.setattr(public_cli.host_service, "admit_source", lambda *_args, **_kwargs: _admission(uncommitted=True))
    monkeypatch.setattr(public_cli.controller_service, "GenerationController", Controller)
    return public_cli.main(["run", _CONFIG, *options]), planned


def test_public_run_inside_a_source_tree_runs_the_controller(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The driver job re-enters the same command from its tree, where the run executes instead of being submitted again."""
    runs: list[tuple[str, int | None]] = []

    def run(_plan: RunPlan, config: str, *, max_admission_cases: int | None = None) -> None:
        runs.append((config, max_admission_cases))

    options = ["--max-admission-cases", "2", "--driver-time", "06:00:00"]
    assert _run_in_source_tree(monkeypatch, tmp_path, options, run) == (0, [("--max-admission-cases", "2")])
    assert runs == [(_CONFIG, 2)]


def test_public_run_reports_an_expected_failure_as_one_plain_report_with_its_exit_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command prints the stage report instead of the bare message and returns the error's own exit status."""
    failure = GenerationControllerError("campaign failed", exit_code=3)
    failure.stage, failure.next_command = "campaign submission and reconciliation", "./scripts/generation run campaign.yaml"

    def run(*_args: Any, **_kwargs: Any) -> NoReturn:
        raise failure

    assert _run_in_source_tree(monkeypatch, tmp_path, [], run)[0] == 3
    assert capsys.readouterr().err.splitlines()[-2:] == [f"FAILED: {failure.stage}: campaign failed", f"Next: {failure.next_command}"]


def test_public_amend_replacements_delegates_without_freezing_the_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rate amendments admit the source read-only, like fail-case, and pass every field to the service operation."""
    calls: list[tuple[str, tuple[str, ...], bool | None]] = []
    admissions: list[bool] = []

    def admit(_layout: object, *, freeze: bool) -> host_service.SourceAdmission:
        admissions.append(freeze)
        return _admission(tmp_path)

    def call(_host: host_service.GenerationHost, operation: str, *arguments: str, scheduled: bool | None = None, **_kwargs: Any) -> str:
        calls.append((operation, arguments, scheduled))
        return json.dumps({"minimum_success_rate": 0.8}) + "\n"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        public_cli.host_service.HostLayout, "resolve", lambda _repository: SimpleNamespace(repository=tmp_path, storage=tmp_path / "storage")
    )
    monkeypatch.setattr(public_cli.host_service, "admit_source", admit)
    monkeypatch.setattr(host_service.GenerationHost, "call", call)
    arguments = (_CANONICAL, "--material", "lentil", "--minimum-success-rate", "0.8", "--reason", "after first failure")
    assert public_cli.main(["amend-replacements", *arguments]) == 0
    assert json.loads(capsys.readouterr().out) == {"minimum_success_rate": 0.8}
    assert admissions == [False]
    assert calls == [("amend-replacement-pool", (*arguments, "--storage-root", str(tmp_path / "storage")), False)]


def _route_public_plan_through_service_cli(monkeypatch: pytest.MonkeyPatch, config_path: Path) -> None:
    """Run the public command from the test repository and resolve its plan through the service parser and planner."""
    from src.generation.cli import cli_generation as service_cli  # noqa: PLC0415 -- exact public/service boundary under test

    repository = config_path.parents[3]
    monkeypatch.chdir(repository)
    monkeypatch.setattr(host_service.HostLayout, "resolve", lambda _repository: SimpleNamespace(repository=repository))
    monkeypatch.setattr(host_service, "admit_source", lambda *_args, **_kwargs: _admission(repository, commit="a" * 40))

    def resolve(_host: Any, operation: str, *arguments: str, **kwargs: Any) -> str:
        assert operation == "resolve-generation-run"
        assert kwargs["scheduled"] is False
        parsed = service_cli._build_parser().parse_args([operation, *arguments])
        plan = run_service.resolve_generation_run(
            parsed.config,
            source_commit=parsed.git_commit,
            repository_root=repository,
            scientific_overrides=service_cli._scientific_overrides(parsed),
            execution_overrides=service_cli._execution_overrides(parsed),
        )
        return json.dumps(plan.to_payload())

    monkeypatch.setattr(host_service.GenerationHost, "call", resolve)
    monkeypatch.setattr(GenerationController, "preflight", lambda _controller, plan: f"PREFLIGHT COMPLETE: plan={plan.identity}")


def test_public_normal_resource_dry_run_resolves_exact_budget(
    monkeypatch: pytest.MonkeyPatch, generation_config_factory: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """The normal public command resolves scientific and resource flags together, then reports the readiness check on stderr."""
    path, _ = generation_config_factory(simulation_profile="transient_drying", natural_count=4, timeout=600, node_job_wall_time="02:00:00")
    _route_public_plan_through_service_cli(monkeypatch, path)
    options = (
        "--materials lentil --duration-hours 4 --node-jobs 1 --max-admission-cases 4 --cores-per-case 8 "
        "--case-timeout-seconds 1500 --no-retry --driver-time 1-00:00:00 --dry-run"
    )
    assert public_cli.main(["run", str(path), *options.split()]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert f"PREFLIGHT COMPLETE: plan={payload['identity']}" in captured.err
    assert payload["scientific_overrides"] == {"materials": ["lentil"], "duration_hours": 4.0}
    assert payload["execution_overrides"] == {
        "node_jobs": 1,
        "max_admission_cases": 4,
        "cores_per_case": 8,
        "case_timeout_seconds": 1500.0,
        "no_retry": True,
    }
    assert payload["execution_values"]["cluster"]["node_jobs"] == 1
    assert payload["execution_values"]["runtime"]["license_wait"]["enabled"] is False
    # The first stdout line carries the Slurm footprint of this run: one 24-core node job with three 8-core case steps of 1G plus 1G overhead.
    assert len(captured.out.splitlines()) == 1
    assert payload["scheduler_footprint"] == {
        "node_jobs": 1,
        "cores_per_node_job": 24,
        "node_job_memory": "4G",
        "node_job_wall_time": "02:00:00",
        "driver_cpus": 2,
        "driver_time": "1-00:00:00",
    }


def test_public_revision_reaches_the_resolved_campaign_and_its_continuation(
    monkeypatch: pytest.MonkeyPatch, generation_config_factory: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """``run --revision`` is a scientific override: it names the resolved Source and its continuation, and changes no seed or digest."""
    path, _ = generation_config_factory(simulation_profile="transient_drying", natural_count=2)
    _route_public_plan_through_service_cli(monkeypatch, path)
    payloads: list[Mapping[str, Any]] = []
    for options in ([], ["--revision", "producer-fix"]):
        assert public_cli.main(["run", str(path), *options, "--dry-run"]) == 0
        payloads.append(json.loads(capsys.readouterr().out))
    plain, revised = payloads
    assert (plain["scientific_overrides"], revised["scientific_overrides"]) == ({}, {"revision": "producer-fix"})
    assert revised["identity"] == f"{plain['identity']}__rev-producer-fix"
    assert revised["input_identity"] == plain["input_identity"]
    assert [unit["input_identity"] for unit in revised["units"]] == [unit["input_identity"] for unit in plain["units"]]


# -- host boundary --


def test_host_admits_only_physical_task_storage_inside_sibling_root(tmp_path: Path) -> None:
    """An isolated storage namespace reaches children without aliases or overlap."""
    repository = tmp_path / "repo"
    (repository / ".git").mkdir(parents=True)
    task_storage = tmp_path / "storage" / "vp2-test-retained"
    task_storage.mkdir(parents=True)
    interpreter = tmp_path / "runtime" / "venvs" / "native" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("#!/bin/sh\n", encoding="utf-8")
    interpreter.chmod(0o755)
    layout = host_service.HostLayout.resolve(repository, environment={"STORAGE_ROOT": str(task_storage)})
    assert layout.storage == task_storage
    assert host_service._child_environment(layout, _admission(commit="a" * 40))["STORAGE_ROOT"] == str(task_storage)
    alias = tmp_path / "storage" / "alias"
    alias.symlink_to(task_storage, target_is_directory=True)
    with pytest.raises(ValueError, match="physical absolute path"):
        host_service.HostLayout.resolve(repository, environment={"STORAGE_ROOT": str(alias)})
    with pytest.raises(ValueError, match="contained in sibling storage"):
        host_service.HostLayout.resolve(repository, environment={"STORAGE_ROOT": str(tmp_path / "runtime")})


def _host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], script: str = "") -> tuple[host_service.GenerationHost, Path]:
    """Return a host on node hpc119 with ``environment`` and its node worker, which runs ``script``."""
    repository = tmp_path / "repository"
    worker = repository / "scripts/generation_node.sh"
    worker.parent.mkdir(parents=True)
    worker.write_text(f"#!/bin/sh\n{script}\n")
    worker.chmod(0o755)
    monkeypatch.setattr(host_service.socket, "gethostname", lambda: "hpc119.ice.example")
    layout = host_service.HostLayout(repository, tmp_path / "storage", tmp_path / "runtime", tmp_path / "venv", environment)
    return host_service.GenerationHost(layout, _admission(repository)), worker


@pytest.mark.parametrize(
    ("environment", "allocated"),
    [(_ALLOCATED, True), ({}, False), ({**_ALLOCATED, "SLURMD_NODENAME": "login"}, False)],
    ids=["allocated", "no-allocation", "other-node"],
)
def test_scheduled_host_reuses_only_its_actual_allocated_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], allocated: bool
) -> None:
    """A two-CPU driver must not request a larger nested Slurm step."""
    host, worker = _host(tmp_path, monkeypatch, environment)
    repository = worker.parents[1]
    seen: list[tuple[str, ...]] = []

    def scheduled(
        command: tuple[str, ...], working_directory: Path, child_environment: Any, output_path: str, _operation: str
    ) -> tuple[int, str, str]:
        seen.append(command)
        assert Path(output_path).is_relative_to(host.layout.logs)
        assert working_directory == repository
        assert child_environment["GENERATION_SOURCE_SHA256"] == _DIGEST
        assert child_environment["GENERATION_NATIVE_VENV"] == str(host.layout.native_venv)
        assert child_environment["PROJECT_ROOT"] == str(repository)
        return 0, "prepared", ""

    monkeypatch.setattr(host_service, "_run_scheduled", scheduled)
    assert host.call("prepare-campaign-inputs", "plan.yaml", scheduled=True) == "prepared"
    (command,) = seen
    direct = (str(worker), str(repository), "cli", "prepare-campaign-inputs", "plan.yaml")
    if allocated:
        assert command == direct
    else:
        assert (command[0], command[-5:]) == ("srun", direct)
        assert {"--cpus-per-task=4", "--mem=16G"} <= set(command)


@pytest.mark.parametrize(
    ("output", "status"),
    [('{"campaign_run_id": "run", "state": "active"}\n', 0), ("canonical-inputs\t6\t0\n", 0), ('{"state": "failed"}\n', 23)],
    ids=["json", "text", "failed-run"],
)
def test_scheduled_run_prints_a_returned_json_object_as_one_line_without_a_file_and_keeps_all_other_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], output: str, status: int
) -> None:
    """A successful JSON object is one driver-log line and no file, the driver gets it byte for byte; other output stays in a file."""
    (tmp_path / "payload").write_text(output)
    script = f"cat {tmp_path / 'payload'}\n" + (f"echo 'source guard rejected' >&2\nexit {status}" if status else "")
    host, _worker = _host(tmp_path, monkeypatch, _ALLOCATED, script)
    if status:
        with pytest.raises(GenerationCommandError, match="source guard rejected") as failure:
            host.call("resume-campaign", scheduled=True)
        assert failure.value.returncode == status
    else:
        assert host.call("resume-campaign", scheduled=True) == output
    captured = capsys.readouterr()
    if output.startswith("{") and not status:
        digest = hashlib.sha256(output.encode()).hexdigest()[:12]
        # The receipt line is documented (docs/03_generation.md, log table): OPERATION, size, digest and the step's state.
        assert captured.err == f"resume-campaign: JSON result returned to the driver ({len(output)} bytes, sha256 {digest}) state=active\n"
        assert captured.out == ""  # stdout stays the step's own result
        assert not list(host.layout.logs.glob("python-resume-campaign.*"))
    else:
        (log,) = host.layout.logs.glob("python-resume-campaign.*.out")
        assert log.read_text() == output
        assert "JSON result returned" not in captured.err


@pytest.mark.parametrize(("stderr_text", "kept"), [("", []), ("warning from the step", [".err"])], ids=["silent", "with-stderr"])
def test_a_successful_srun_step_leaves_no_summarized_out_and_no_empty_err_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stderr_text: str, kept: list[str]
) -> None:
    """On the srun path the summarized .out is gone and an empty .err is removed; an .err with text stays for linking."""
    srun = tmp_path / "bin/srun"
    srun.parent.mkdir()
    srun.write_text(
        '#!/bin/sh\nwhile [ "${1#--}" != "$1" ]; do case "$1" in --error=*) err="${1#--error=}";; esac; shift; done\nexec "$@" 2>>"$err"\n'
    )
    srun.chmod(0o755)
    script = f"echo '{stderr_text}' | grep . >&2\necho '{{\"state\": \"active\"}}'"
    host, _worker = _host(tmp_path, monkeypatch, {"PATH": f"{srun.parent}:{os.environ['PATH']}"}, script)
    assert host.call("resume-campaign", scheduled=True) == '{"state": "active"}\n'
    assert sorted(path.suffix for path in host.layout.logs.glob("python-resume-campaign.*")) == kept


def test_the_driver_job_is_submitted_with_an_unbuffered_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The driver's log is read while it runs, so its Python must not hold output in a block buffer."""
    layout = host_service.HostLayout(tmp_path / "repo", tmp_path / "storage", tmp_path / "runtime", tmp_path / "venv", {})
    monkeypatch.setattr(host_service, "_run_checked", lambda *_args, **_kwargs: "")
    plan = host_service._launch_plan(layout, _admission(tmp_path / "tree"), module="src.module", arguments=["run"], explicit_transition=False)
    assert plan.environment["PYTHONUNBUFFERED"] == "1"
