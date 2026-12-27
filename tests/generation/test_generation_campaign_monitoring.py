"""Per-case campaign reconciliation and human monitoring contracts.

Responsibilities:
  - Check that two active steps of one case, or a published result that belongs to other inputs, stop the reconciliation
  - Check the status fields of a successful case and that its missing or unreadable required evidence fails closed
  - Check the summary: every case state, its counts, and the latest terminal cases
  - Check the driver's live board: its cadence and its marks for failed, replaced, and stuck cases
  - Check the per-case time window the status takes from the persisted resolved configuration

Design principles:
  - Unknown scheduler state stays distinct from scientific failure
  - Summary tests check selection, bounds, and omitted evidence rather than exact layout
  - The board shows no percentage and no estimate, only the solver evidence it was given

This module does NOT:
  - Submit cases to a real scheduler or manufacture solver progress
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pytest
from support.fake_slurm import NODE_ID, dispatch_record, feed, make_campaign, submit

from src import common, generation
from src.generation import generation_campaign_status as status_service
from src.generation.runtime import generation_runtime_cluster as cluster

if TYPE_CHECKING:
    from pathlib import Path


def test_two_active_steps_of_one_case_stop_the_reconciliation(generation_config_factory: Any, tmp_path: Path) -> None:
    """Two live Slurm steps that claim one case would solve it twice; no state of the campaign is derived from them."""
    config_path, _template = generation_config_factory(natural_count=1)
    campaign = generation.cases.config.load_campaign_config(config_path)
    task = cluster.campaign_tasks(campaign)[0]
    manifest: dict[str, Any] = {"submissions": []}
    for job_id in ("701", "702"):
        dispatch_record(manifest, campaign, task, {"token": NODE_ID, "job_id": job_id, "next_ticket_seq": 1})
    scheduler = {"active": {"701-1": ["701-1", "RUNNING"], "702-2": ["702-2", "PENDING"]}, "accounted": {}}

    with pytest.raises(RuntimeError, match="Conflicting active Slurm step ownership"):
        generation.campaign._reconciled(manifest, campaign, scheduler, storage_root=tmp_path)


def test_a_published_case_that_fails_its_integrity_check_stops_the_feed(generation_config_factory: Any, world: Any) -> None:
    """A published result that belongs to other inputs stops the feed; taken for a missing one, the interrupted case would be solved again."""
    campaign = make_campaign(generation_config_factory)
    world.finish_dispatches(submit(campaign, world), "NODE_FAIL")
    processed = generation.runtime.processed_case_directory(campaign.batches[0], 1, storage_root=world.storage)
    processed.mkdir()
    (processed / "_SUCCESS").touch()
    (processed / "provenance.json").write_text(json.dumps({"input_generation_id": "other-inputs"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="disagrees with the processed publication"):
        feed(campaign, world)


def _processed_case(factory: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, profile: str, **evidence: Any) -> tuple[Any, Any, Path]:
    """Return the batch, the first task and the processed directory of a small campaign, with ``evidence`` as its JSON sidecars."""
    config_path, _template = factory(simulation_profile=profile)
    campaign = generation.cases.config.load_campaign_config(config_path)
    task = cluster.campaign_tasks(campaign)[0]
    processed = tmp_path / "processed" / task.case_id
    directory = common.paths.resolve_generation_result_evidence_directory(processed)
    directory.mkdir(parents=True)
    for name, payload in evidence.items():
        (directory / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(generation.campaign.batch_runtime, "processed_case_directory", lambda *_args, **_kwargs: processed)
    return campaign.batch(task.batch_name), task, processed


def test_successful_transient_status_reads_its_final_bulk_moisture_from_the_canonical_case(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bulk moisture comes from the HDF5 payload, not from the wet fraction of the status; an unreadable payload fails closed."""
    qa_units = generation.publication.storage._TRANSIENT_QA_UNITS
    qa_values = {**dict.fromkeys(qa_units), "phi_max": 1.042}
    status = {
        "t_stop_exact": 60.3223,
        "f_wet_dm_final": 0.0129802,
        "runtime_s": 812.5,
        "case_qa": {"values": qa_values, "units": qa_units},
        "units": {"t_stop_exact": "h", "f_wet_dm_final": "1"},
    }
    batch, task, processed = _processed_case(generation_config_factory, monkeypatch, tmp_path, "transient_drying", status=status)
    canonical = processed / common.paths.GENERATION_RESULT_HDF5_FILENAME
    canonical.write_bytes(b"not an HDF5 file")
    with pytest.raises(RuntimeError, match="bulk-moisture"):
        generation.campaign._successful_status_summary(batch, task, storage_root=tmp_path)

    monkeypatch.setattr(generation.campaign.storage_service, "read_transient_final_bulk_moisture", lambda path: 0.118 if path == canonical else -1.0)
    summary = generation.campaign._successful_status_summary(batch, task, storage_root=tmp_path)
    target = batch.scientific_values["material"]["parameter_registry"]["X_target_wb"]["nominal"]
    assert (summary["simulated_end_time"], summary["simulated_end_time_unit"]) == (60.3223, "h")
    assert (summary["final_bulk_moisture_wb"], summary["target_moisture_wb"]) == (0.118, target)
    assert summary["case_qa"] == {**qa_values, "runtime_s": 812.5}


def test_successful_case_without_processed_status_fails_closed(
    generation_config_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A validated success always publishes its processed status, so its absence is a defect, never an empty projection."""
    batch, task, _processed = _processed_case(generation_config_factory, monkeypatch, tmp_path, "steady_flow")
    with pytest.raises(ValueError, match=rf"Could not load processed status of successful case {task.case_id}"):
        generation.campaign._successful_status_summary(batch, task, storage_root=tmp_path)


@pytest.mark.parametrize(
    ("recorded_at", "flags", "completed_at", "shown_flags"),
    [("2026-08-20T10:15:30+02:00", 3, "2026-08-20T08:15:30+00:00", 3), ("2026-08-20T10:15:30", "three", None, None)],
    ids=["valid", "malformed"],
)
def test_display_values_of_a_successful_case_show_in_utc_or_as_missing(
    generation_config_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recorded_at: str,
    flags: object,
    completed_at: str | None,
    shown_flags: int | None,
) -> None:
    """A malformed completion time or flag count is missing on the display and never fails a validated case."""
    sidecars = {"status": {"quality_flag_count": flags}, "processing_provenance": {"recorded_at": recorded_at}}
    batch, task, _processed = _processed_case(generation_config_factory, monkeypatch, tmp_path, "steady_flow", **sidecars)
    summary = generation.campaign._successful_status_summary(batch, task, storage_root=tmp_path)
    assert (summary["completed_at"], summary["quality_flag_count"]) == (completed_at, shown_flags)


def _summary_case(index: int, state: str, **extra: Any) -> dict[str, Any]:
    """Return one synthetic lentil row of the campaign status."""
    return {"case_id": f"case_{index:04d}", "batch_name": "transient_drying__lentil__natural", "material": "lentil", "state": state, **extra}


def test_summary_renders_every_case_state_without_raw_machine_evidence() -> None:
    """Count every case, name each actionable one, executing before waiting, and keep bulky diagnostics in canonical evidence."""
    waiting, executing = ({"availability": "available", "phase": phase} for phase in ("acquiring_comsol_license", "transient_drying"))
    failure = {"classified_state": "failed", "evidence_path": "/storage/01_generation/attempts/case_0003/attempt.json"}
    status = {
        "campaign_run_id": "mixed__0123456789abcdef",
        "campaign_state": "running",
        "success_rate_stop": "Stopped by the minimum success rate s: chickpea (natural): k/n 0/2",
        "cases": [
            _summary_case(1, "active", latest_job_id="610083", node="hpc113", runtime_progress=waiting),
            _summary_case(2, "active", latest_job_id="610084", node="hpc114", runtime_progress=executing),
            _summary_case(3, "failed", automatic_continuation_allowed=False, license_wait={"solver_started": True}, **failure),
            _summary_case(4, "scheduler_pending", latest_job_id="4102"),
            _summary_case(5, "successful", completed_at="2026-08-20T10:00:00+00:00"),
            {**_summary_case(6, "never_started"), "material": "chickpea"},
        ],
    }

    rendered = status_service.format_campaign_status_summary(status)

    shown = ("610083", "hpc113", "case_0003", "case_0004", "case_0005", "chickpea", "k/n 0/2", "1 without a recorded decision")
    assert [text for text in shown if text not in rendered] == []
    assert rendered.index("case_0002") < rendered.index("case_0001")
    (counts,) = (line for line in rendered.splitlines() if line.startswith("Cases:"))
    assert {name: int(number) for name, number in re.findall(r"(\w+)=(\d+)", counts)} == {
        "successful": 1,
        "running": 2,
        "scheduler_pending": 1,
        "not_admitted": 1,
        "failed": 1,
        "total": 6,
    }
    hidden = ("case_0006", "solver_started", "automatic_continuation_allowed", "/storage/", "{")
    assert [text for text in hidden if text in rendered] == []


@pytest.mark.parametrize(
    ("state", "bucket"),
    [
        ("successful", "successful"),
        ("active", "running"),
        ("scheduler_unknown", "scheduler_pending"),
        (None, "scheduler_pending"),
        ("never_started", "not_admitted"),
        ("timed_out", "failed"),
    ],
)
def test_case_states_map_to_one_summary_bucket(state: str | None, bucket: str) -> None:
    """Never count scheduler gaps or a missing state as failures."""
    assert status_service._case_bucket({"state": state}) == bucket


def test_scheduler_unknown_projects_as_nonterminal_pending_work() -> None:
    """Keep missing scheduler visibility explicit without inventing failure."""
    public = generation.campaign._public_task_view({"case_id": "case_0001", "state": "scheduler_unknown"}, None)
    assert (public["state"], public["classified_state"], public["terminal_decision"]) == ("scheduler_pending", "scheduler_unknown", None)


@pytest.mark.parametrize(("state", "field"), [("successful", "completed_at"), ("failed", "failed_at")])
def test_summary_shows_the_latest_three_terminal_cases_newest_first(state: str, field: str) -> None:
    """Cases without a usable time, here a missing one and one without its offset, follow the timed ones by identity."""
    times = {4: "2026-01-01T09:00:00", 3: None, 1: "2026-01-01T00:02:00+00:00", 2: "2026-01-01T00:05:00+00:00"}  # the newest stands last
    cases = [_summary_case(index, state, **{field: time}) for index, time in times.items()]
    rendered = status_service.format_campaign_status_summary({"campaign_run_id": "terminal", "campaign_state": "running", "cases": cases})
    assert list(dict.fromkeys(re.findall(r"case_\d{4}", rendered))) == ["case_0002", "case_0001", "case_0003"]


def _board_case(material: str, case_id: str, state: str, **extra: Any) -> dict[str, Any]:
    """Return one case of the canonical status with only the fields the live board reads."""
    return {
        "material": material,
        "batch_name": f"transient_drying__{material}__natural",
        "case_id": case_id,
        "state": state,
        "classified_state": state,
        "terminal_decision": None,
        "runtime_progress": {"availability": "unavailable", "reason": "no_job"},
        **extra,
    }


def _board_running(case_id: str, solver_hours: float, *, start_hours: float = 0.0) -> dict[str, Any]:
    runtime = {
        "availability": "available",
        "phase": "transient_drying",
        "parser_state": "available",
        "simulated_time_seconds": solver_hours * 3600,
        "step_size_seconds": 40.0,
        "time_failures": 3,
        "nonlinear_failures": 0,
        "age_seconds": 12.0,
        "stale": False,
    }
    return _board_case("lentil", case_id, "running", runtime_progress=runtime, physical_start_hours=start_hours)


_BOARD_ROW = re.compile(r"(?P<material>[a-z]+)\s+(?P<case_id>case_\d{4})\s+(?P<group>[a-z]+)\s+(?P<fields>.*)")


def _board_rows(text: str) -> dict[tuple[str, str], tuple[str, str]]:
    """Parse the case rows of a board into ``(material, case_id) -> (group, fields)``, independent of the column padding."""
    matches = (_BOARD_ROW.fullmatch(line) for line in text.splitlines())
    return {(row["material"], row["case_id"]): (row["group"], row["fields"]) for row in matches if row is not None}


def _board_counts(text: str) -> dict[str, int]:
    """Parse the header of a board into its group counts and the total after ``of``: whole-token integers, each name once."""
    header = text.splitlines()[0].split()
    assert header[0] == "Board", header
    pairs = header[1 : header.index("elapsed")]
    names, numbers = pairs[0::2], pairs[1::2]
    assert len(names) == len(numbers) == len(set(names)), pairs  # every count once, each with its own number
    return dict(zip(names, map(int, numbers), strict=True))


_TRANSITION = re.compile(r"case (?P<material>[a-z]+)/(?P<case_id>case_\d{4}): (?P<change>\w+(?: -> \w+)?) \((?P<details>.*)\)")


def _transition(line: str) -> tuple[str, str, str, list[str]]:
    """Parse one transition line without its timestamp into material, case ID, change and the ``; ``-separated details."""
    match = _TRANSITION.fullmatch(line)
    assert match is not None, line
    return match["material"], match["case_id"], match["change"], match["details"].split("; ")


def test_campaign_status_carries_each_case_window_from_the_persisted_resolved_config(
    generation_config_factory: Any, world: Any, tmp_path: Path
) -> None:
    """The status takes each case's window from its batch's persisted resolved config.

    Input generation admits only windows that start at zero, so the non-zero start is read from a test-written resolved config.
    """
    config_path, _template = generation_config_factory(simulation_profile="transient_drying", natural_count=1, node_jobs=1)
    campaign = generation.cases.config.load_campaign_config(config_path)
    run_id = submit(campaign, world)["campaign_run_id"]
    (case,) = generation.campaign.campaign_status(run_id, storage_root=world.storage)["cases"]
    meta = generation.campaign.batch_runtime.batch_meta_directory(campaign.batches[0], storage_root=world.storage)
    persisted = json.loads((meta / "resolved_generation_config.json").read_text(encoding="utf-8"))["time"]
    assert (case["physical_start_hours"], case["physical_horizon_hours"]) == (persisted["start"], persisted["stop"] - persisted["start"])
    resolved = generation.campaign.batch_runtime.batch_meta_directory(campaign.batches[0], storage_root=tmp_path) / "resolved_generation_config.json"
    resolved.parent.mkdir(parents=True)
    resolved.write_text(json.dumps({"time": {"start": 24.0, "stop": 30.0}}), encoding="utf-8")
    window = generation.campaign._persisted_time_window(campaign.batches[0], storage_root=tmp_path)
    assert window == {"physical_start_hours": 24.0, "physical_horizon_hours": 6.0}


def test_board_shows_every_case_state_in_its_own_words() -> None:
    """Running reads simulated time past the window's start, a failure its typed reason and its slot's next replacement; nothing is estimated."""
    unverified = "completed_without_valid_case_evidence"
    stalled = "stalled: 0.98 h of 168 h simulated after 900 s solving"
    cases = [
        _board_case("chickpea", "case_0001", "successful", elapsed="00:20:00", final_bulk_moisture_wb=0.117, target_moisture_wb=0.12),
        _board_case("chickpea", "case_0002", "failed", failure_reason="solver_error", failure_detail="COMSOL exited with status 7"),
        _board_case("chickpea", "case_0003", "failed", reason=unverified, terminal_decision="successful"),
        _board_case("chickpea", "case_0004", "failed", reason=unverified, terminal_decision="failed"),
        _board_case("lentil", "case_0001", "failed", failure_reason="stalled", failure_detail=stalled, terminal_decision="failed"),
        _board_running("case_0002", 28.0, start_hours=24.0),
        _board_case("lentil", "case_0003", "never_started"),
        _board_case("lentil", "case_0004", "failed", failure_reason="timed_out", terminal_decision="failed", parent_failed_case_id="case_0001"),
        _board_case("lentil", "case_0005", "scheduler_pending", parent_failed_case_id="case_0001"),
    ]
    status = {"campaign_run_id": "run", "campaign_state": "active", "node_jobs": None, "cases": cases}
    text = status_service.CampaignBoard(started=0.0, verify_seconds=120.0).observe(status, now=300.0)
    assert text is not None
    assert _board_counts(text) == {"done": 1, "running": 1, "waiting": 2, "failed": 4, "verifying": 1, "of": 9}
    assert text.splitlines()[0].endswith(f"elapsed {common.console.format_duration(300.0)}")
    assert _board_rows(text) == {
        ("chickpea", "case_0001"): ("done", f"bulk_moisture=11.7% wb  target=12.0% wb  took {common.console.format_duration(1200.0)}"),
        ("chickpea", "case_0002"): ("failed", "solver_error: COMSOL exited with status 7  no decision recorded"),
        ("chickpea", "case_0003"): ("verifying", "step ended, result not yet visible"),
        ("chickpea", "case_0004"): ("failed", f"{unverified}  decision recorded"),
        ("lentil", "case_0001"): ("failed", f"{stalled}  replaced by case_0004"),
        ("lentil", "case_0002"): ("running", "simulated 4 h  step 40 s  Tfail 3  NLfail 0  updated 12 s ago"),
        ("lentil", "case_0003"): ("waiting", "not started yet"),
        ("lentil", "case_0004"): ("failed", "timed_out  replaced by case_0005"),
        ("lentil", "case_0005"): ("waiting", "queued in Slurm"),
    }


def test_board_reprints_with_one_line_per_changed_case_and_is_otherwise_one_line_per_running_case_a_minute() -> None:
    """A state, a recorded decision and the end of a verifying window reprint the board; advancing solver evidence alone does not."""
    board = status_service.CampaignBoard(started=0.0, verify_seconds=120.0)

    def observe(now: float, *cases: dict[str, Any]) -> str | None:
        return board.observe({"campaign_run_id": "run", "campaign_state": "active", "cases": list(cases)}, now=now)

    def changes(text: str | None) -> tuple[str, str, str, list[str]]:
        assert text is not None
        printed, change = text.split("\n\n")
        assert printed.startswith("Board")
        return _transition(change.partition("  ")[2])

    running = _board_running("case_0001", 1.0)
    unverified = _board_case("lentil", "case_0002", "failed", reason="completed_without_valid_case_evidence")
    first = observe(0.0, running, unverified)
    assert first is not None
    assert "case lentil/" not in first  # the first sighting is the board itself, not a change
    assert observe(59.0, _board_running("case_0001", 0.5), unverified) is None
    compact = observe(60.0, running, unverified)
    assert compact is not None
    stamp, *fields = compact.split("  ")
    assert datetime.fromisoformat(stamp).utcoffset() is not None
    assert fields == ["lentil/case_0001", "simulated 1 h", "step 40 s", "Tfail 3", "NLfail 0", "updated 12 s ago"]

    reason, verifying = "completed_without_valid_case_evidence", "was step ended, result not yet visible"
    assert changes(observe(120.0, running, unverified)) == (
        "lentil",
        "case_0002",
        "verifying -> failed",
        [reason, "no decision recorded", verifying],
    )
    decided = {**unverified, "terminal_decision": "failed"}
    assert changes(observe(130.0, running, decided)) == (
        "lentil",
        "case_0002",
        "failed",
        [reason, "decision recorded", f"was {reason}", "no decision recorded"],
    )
    done = _board_case("lentil", "case_0002", "successful", elapsed="00:01:00")
    took = f"took {common.console.format_duration(60.0)}"
    assert changes(observe(140.0, running, done)) == ("lentil", "case_0002", "failed -> done", [took, f"was {reason}", "decision recorded"])

    # The mark needs over ten minutes of unchanged solver evidence (last changed at 60 s), not only an unchanged board.
    for now, marked in ((660.0, False), (721.0, True)):
        text = observe(now, running, done)
        assert text is not None
        assert text.endswith("no progress for 11 min") is marked
    moved = observe(781.0, _board_running("case_0001", 1.5), done)
    assert moved is not None
    assert "no progress" not in moved
