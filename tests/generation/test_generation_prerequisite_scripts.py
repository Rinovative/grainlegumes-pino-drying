"""Native Generation worker source, environment, and scratch contracts.

Responsibilities:
  - Check allocation requirements, spooled workers, source-tree binding, version admission, and scratch
  - Check that interrupted, killed or failed case steps never start late and leave only scratch the sweep reclaims
  - Check that workers verify a Git-less frozen source tree against its snapshot and refuse any drift

Design principles:
  - Workers run from a read-only source tree with explicit storage, runtime, and native-environment roots
  - Source admission never needs Git: a failing Git stub is installed and its call log must stay empty
  - Each test runs a private copy of one session-frozen tree, so a tampered or rewritten copy reaches no other test
  - Case scratch lives below RUNTIME_ROOT/work; the node-local TMPDIR serves only the COMSOL version probe

This module does NOT:
  - Contact real Slurm or launch licensed production solves
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest
from support.fake_git import FAKE_GIT_HEAD
from support.source_tree import FrozenProject, tampered

_CAMPAIGN_RUN_ID = "source~steady_flow~lentil-350+chickpea-350+kidney-bean-350__ref-range__lhs-seed-9300"
_CANONICAL_CAMPAIGN_RUN_ID = "source~transient_drying~lentil-50+chickpea-50+kidney-bean-20__ref-range__lhs-seed-9200"
_MALFORMED_CAMPAIGN_RUN_ID = "source~transient_drying~bad/name"
_NODE_ARGUMENTS = ("campaign-case", _CAMPAIGN_RUN_ID, "batch", "1", "2")


def test_native_provisioning_requires_slurm() -> None:
    """Refuse environment creation outside a scheduler allocation."""
    environment = os.environ.copy()
    environment.pop("SLURM_JOB_ID", None)
    script = Path(__file__).resolve().parents[2] / "scripts/provision_native.sh"
    result = subprocess.run(["bash", str(script)], env=environment, capture_output=True, text=True, check=False)  # noqa: S603, S607 -- test-owned executable and controlled argument vector; no shell interpolation
    assert result.returncode == 2
    assert "Slurm allocation" in result.stderr


def _write_executable(path: Path, contents: str) -> None:
    path.write_text("#!/bin/bash\nset -euo pipefail\n" + contents, encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def native_worker(frozen_baseline: tuple[FrozenProject, dict[str, str]], tmp_path: Path) -> tuple[Path, dict[str, str], Path]:
    """Take a private copy of a Git-less source tree and prepare inert site commands and a logging venv."""
    frozen_project, receipt = frozen_baseline
    tree = Path(receipt["tree_path"])
    assert receipt["git_commit"] == FAKE_GIT_HEAD
    assert not (tree / ".git").exists()
    failing_git, _git_log = frozen_project.failing_git()
    binary = tmp_path / "bin"
    binary.mkdir()
    command_log = tmp_path / "commands.log"
    _write_executable(binary / "module", 'printf "module <%s>\\n" "$*" >> "$COMMAND_LOG"\n')
    _write_executable(binary / "comsol", 'printf "COMSOL Multiphysics 6.4.0.293\\n"\n')
    # FAKE_SQUEUE_CREATE models a job on another node that creates its marked root while the queue is read.
    # FAKE_SQUEUE_ACTIVE lists the jobs of every view; FAKE_SQUEUE_HIDDEN the jobs (suspended, or in a partition an inherited
    # filter excludes) that only a view over all states and partitions without inherited SQUEUE_* filters lists.
    # FAKE_SQUEUE_STATUS is its exit status after the answer, so a failed read may still print an admissible answer.
    _write_executable(
        binary / "squeue",
        'if [[ -n "${FAKE_SQUEUE_CREATE:-}" ]]; then\n'
        '  mkdir -p -- "${FAKE_SQUEUE_CREATE}"\n'
        '  printf "%s" "${FAKE_SQUEUE_CREATE_MARKER}" > "${FAKE_SQUEUE_CREATE}/.generation-worker-workspace.json"\n'
        '  : > "${FAKE_SQUEUE_CREATE}.lock"\n'
        "fi\n"
        'printf "%s" "${FAKE_SQUEUE_ACTIVE:-}"\n'
        'if [[ " $* " == *" --all "* && " $* " == *" -t all "* && -z "${!SQUEUE_*}" ]]; then\n'
        '  printf "%s" "${FAKE_SQUEUE_HIDDEN:-}"\n'
        "fi\n"
        'exit "${FAKE_SQUEUE_STATUS:-0}"\n',
    )
    # FAKE_INIT, FAKE_CASE and FAKE_RECEIPT hold shell code a test runs at worker-root initialization (the root is $4), as
    # the case worker and as the interruption receipt. Cleanup removes only an empty root, as the real one refuses a root
    # whose case scratch remains.
    _write_executable(
        frozen_project.venv / "bin" / "python",
        'printf "python <%s>\\n" "$*" >> "$COMMAND_LOG"\n'
        'case "${3:-}" in\n'
        '  initialize-worker-workspace) eval "${FAKE_INIT:-}" ;;\n'
        '  run-campaign-case) eval "${FAKE_CASE:-}" ;;\n'
        '  record-worker-interruption) eval "${FAKE_RECEIPT:-}" ;;\n'
        '  cleanup-worker-workspace) rmdir -- "$4" ;;\n'
        "esac\n",
    )
    # The node-local TMPDIR holds only the COMSOL version probe; case scratch must never land there.
    node_tmp = tmp_path / "node-tmp"
    node_tmp.mkdir()
    environment = {
        **frozen_project.tree_environment(receipt, git_binary=failing_git),
        "COMMAND_LOG": str(command_log),
        "SLURM_JOB_ID": "12345",
        "SLURM_CPUS_PER_TASK": "2",
        "TMPDIR": str(node_tmp),
        "GENERATION_COMSOL_MODULE": "Comsol/v6.4",
        "GENERATION_PYTHON_EXECUTABLE": "python3",
        "GENERATION_COMSOL_EXECUTABLE": "comsol",
        "GENERATION_ATTEMPT_INDEX": "1",
        "GENERATION_CAMPAIGN_RUN_ID": _CAMPAIGN_RUN_ID,
    }
    environment["PATH"] = f"{binary}{os.pathsep}{environment['PATH']}"
    return tree, environment, command_log


def _case_scratch(environment: dict[str, str]) -> Path:
    """Return the parent of case worker scratch: a fixed directory below the runtime root on the project filesystem."""
    return Path(environment["RUNTIME_ROOT"]) / "work"


def _worker_marker(directory: Path, **fields: str) -> str:
    """Return the marker text initialize-worker-workspace writes for a worker root, with ``fields`` replaced."""
    named_job = re.match(r"vp2-generation-([0-9]+)[.-]", directory.name)
    marker = {
        "schema_kind": "generation_worker_workspace",
        "run_id": _CAMPAIGN_RUN_ID,
        "work_directory": str(directory),
        "created_at": "2026-12-12T00:00:00+00:00",
        "hostname": "compute-node",
        "creator_pid": 4242,
        "slurm_job_id": named_job.group(1) if named_job else None,
        "slurm_array_task_id": None,
        **fields,
    }
    return json.dumps(marker)


def _worker_root(scratch: Path, name: str, *, marked: bool = True, locked: bool = True) -> Path:
    """Create a worker root as a killed worker leaves it: unpublished payload, its own marker and a free lifetime lock."""
    directory = scratch / name
    directory.mkdir()
    (directory / "payload.dat").write_text("unpublished", encoding="utf-8")
    if marked:
        (directory / ".generation-worker-workspace.json").write_text(_worker_marker(directory), encoding="utf-8")
    if locked:
        Path(f"{directory}.lock").write_text("", encoding="utf-8")
    return directory


def _run_node(tree: Path, environment: dict[str, str], *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run the tree's node launcher with the given mode and arguments."""
    return subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        ["/bin/bash", str(tree / "scripts" / "generation_node.sh"), str(tree), *arguments],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def _start_case(tree: Path, environment: dict[str, str]) -> subprocess.Popen[str]:
    """Start one campaign case step in its own session, so the test can signal the script alone and reap all it started."""
    return subprocess.Popen(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        ["/bin/bash", str(tree / "scripts" / "generation_node.sh"), str(tree), *_NODE_ARGUMENTS],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )


def _await_log(process: subprocess.Popen[str], command_log: Path, text: str) -> None:
    """Wait until the command log holds ``text`` while the case step still runs."""
    deadline = time.monotonic() + 60
    while not (command_log.exists() and text in command_log.read_text(encoding="utf-8")):
        assert process.poll() is None, process.communicate()
        assert time.monotonic() < deadline, f"no {text!r} in the command log"
        time.sleep(0.05)


def _reap_session(process: subprocess.Popen[str]) -> None:
    """Kill whatever the case step left in its session, so a failing test leaves no fake worker on the login node."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.communicate()


@pytest.mark.parametrize(
    ("script", "arguments", "expected_cli"),
    [
        ("campaign-case", (_CAMPAIGN_RUN_ID, "batch", "1", "2"), "run-campaign-case"),
        ("campaign-case", (_CANONICAL_CAMPAIGN_RUN_ID, "transient_drying__lentil__natural", "1", "2"), "run-campaign-case"),
    ],
)
def test_spooled_worker_uses_shared_source_native_modules_and_cleans_scratch(
    native_worker: tuple[Path, dict[str, str], Path],
    tmp_path: Path,
    script: str,
    arguments: tuple[str, ...],
    expected_cli: str,
) -> None:
    """Run the worker from Slurm's spool path with only shared source beside it; its scratch goes below RUNTIME_ROOT/work."""
    repository, environment, command_log = native_worker
    environment["GENERATION_CAMPAIGN_RUN_ID"] = arguments[0]
    scratch = _case_scratch(environment)
    assert not scratch.exists()
    spooled = tmp_path / "slurm_script"
    shutil.copy2(repository / "scripts/generation_node.sh", spooled)
    result = subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        ["/bin/bash", str(spooled), str(repository), script, *arguments],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Preflight" not in result.stdout
    commands = command_log.read_text(encoding="utf-8")
    assert "module <load Comsol/v6.4>" in commands
    assert expected_cli in commands
    assert "cleanup-worker-workspace" in commands
    # The name may carry a step ID inherited from the test's own Slurm step; the naming has its own test below.
    assert re.search(rf"{expected_cli} .* --work-root {re.escape(str(scratch))}/vp2-generation-12345[-.]\S+>", commands), commands
    assert scratch.is_dir()
    assert not tuple(scratch.iterdir())
    assert not tuple(Path(environment["TMPDIR"]).iterdir())


@pytest.mark.parametrize("unsafe", ["symlink", "read-only"])
def test_case_worker_refuses_an_unsafe_scratch_parent(native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path, unsafe: str) -> None:
    """A RUNTIME_ROOT/work that is a symlink or not writable is a missing prerequisite; no worker workspace starts."""
    tree, environment, command_log = native_worker
    scratch = _case_scratch(environment)
    if unsafe == "symlink":
        target = tmp_path / "elsewhere"
        target.mkdir()
        scratch.symlink_to(target)
    else:
        scratch.mkdir(mode=0o555)
    try:
        result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    finally:
        if not scratch.is_symlink():
            scratch.chmod(0o755)
    assert result.returncode != 0
    assert f"prerequisite missing: user-owned writable scratch parent: {scratch} (blocks compute)" in result.stderr
    assert "initialize-worker-workspace" not in command_log.read_text(encoding="utf-8")
    assert not tuple(Path(environment["TMPDIR"]).iterdir())


def test_case_worker_refuses_a_scratch_parent_inside_storage_before_creating_it(
    native_worker: tuple[Path, dict[str, str], Path], frozen_baseline: tuple[FrozenProject, dict[str, str]]
) -> None:
    """A runtime root inside STORAGE_ROOT would put case scratch on persistent storage; nothing is created or swept there."""
    tree, environment, command_log = native_worker
    project = frozen_baseline[0]
    runtime = project.storage / "runtime"
    project.runtime.rename(runtime)
    try:
        moved = runtime / "sources" / tree.name
        environment.update({"RUNTIME_ROOT": str(runtime), "PROJECT_ROOT": str(moved), "GENERATION_NATIVE_VENV": str(runtime / "venvs/native")})
        result = _run_node(moved, environment, *_NODE_ARGUMENTS)
        work_created = (runtime / "work").exists()
    finally:
        runtime.rename(project.runtime)  # back where the fixture unfreezes the tree
    assert result.returncode != 0
    assert f"prerequisite missing: scratch parent outside STORAGE_ROOT, the source tree, / and HOME: {runtime / 'work'}" in result.stderr
    assert not work_created
    assert "initialize-worker-workspace" not in command_log.read_text(encoding="utf-8")


def test_worker_start_sweeps_only_own_marked_scratch_of_finished_jobs(
    native_worker: tuple[Path, dict[str, str], Path],
) -> None:
    """Remove marked worker roots whose job ended and whose lifetime lock is free; leave every other directory alone.

    The parent is shared by node jobs on all nodes, so a root of a job still in the user's queue survives wherever it runs.
    """
    repository, environment, _command_log = native_worker
    scratch = _case_scratch(environment)
    scratch.mkdir()
    stale_case = _worker_root(scratch, "vp2-generation-111.AAAAAA")
    active = _worker_root(scratch, "vp2-generation-222.CCCCCC")
    unmarked = _worker_root(scratch, "vp2-generation-333.DDDDDD", marked=False)
    foreign = _worker_root(scratch, "other-444.EEEEEE")
    without_lock = _worker_root(scratch, "vp2-generation-555.FFFFFF", locked=False)
    # A worker that started after the queue snapshot still holds its lifetime lock and must survive.
    starting = _worker_root(scratch, "vp2-generation-666.GGGGGG")
    holder = subprocess.Popen(["flock", "-x", f"{starting}.lock", "sleep", "60"])  # noqa: S603, S607 -- test-owned helper process
    try:
        for _ in range(100):
            probe = subprocess.run(["flock", "-n", "-x", f"{starting}.lock", "true"], check=False)  # noqa: S603, S607
            if probe.returncode != 0:
                break
            time.sleep(0.05)
        environment["FAKE_SQUEUE_ACTIVE"] = "222\n"
        result = subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
            [
                "/bin/bash",
                str(repository / "scripts" / "generation_node.sh"),
                str(repository),
                "campaign-case",
                _CAMPAIGN_RUN_ID,
                "batch",
                "1",
                "2",
            ],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
    finally:
        holder.kill()
        holder.wait()
    assert result.returncode == 0, result.stderr
    assert not stale_case.exists()
    assert not Path(f"{stale_case}.lock").exists()
    assert active.exists()
    assert unmarked.exists()
    assert foreign.exists()
    assert without_lock.exists()
    assert starting.exists()
    assert str(stale_case) in result.stderr
    assert str(active) not in result.stderr
    assert str(starting) not in result.stderr


def test_a_root_created_after_the_listing_survives_without_a_cluster_wide_lock(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """Keep a marked root whose free lock and missing queue entry would admit removal, because it appeared after the listing.

    A job starting on another node after the roots were listed is not in the queue snapshot only if the snapshot came first,
    and flock on this node cannot see its lock; listing before reading the queue keeps such a root out of the sweep.
    """
    tree, environment, _command_log = native_worker
    scratch = _case_scratch(environment)
    scratch.mkdir()
    late = scratch / "vp2-generation-777.HHHHHH"
    environment["FAKE_SQUEUE_CREATE"] = str(late)
    environment["FAKE_SQUEUE_CREATE_MARKER"] = _worker_marker(late)
    environment["FAKE_SQUEUE_ACTIVE"] = "222\n"
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    assert (late / ".generation-worker-workspace.json").exists()


@pytest.mark.parametrize("inherited", [{}, {"SQUEUE_PARTITION": "gpu"}], ids=["suspended", "inherited-filter"])
def test_sweep_keeps_roots_of_jobs_outside_the_default_queue_view(
    native_worker: tuple[Path, dict[str, str], Path], inherited: dict[str, str]
) -> None:
    """A suspended job, or one an inherited SQUEUE_* filter hides, still owns its roots: the sweep reads the complete queue."""
    tree, environment, _command_log = native_worker
    for name in [name for name in environment if name.startswith("SQUEUE_")]:
        del environment[name]
    environment.update(inherited)
    scratch = _case_scratch(environment)
    scratch.mkdir()
    hidden = _worker_root(scratch, "vp2-generation-888.AAAAAA")
    stale = _worker_root(scratch, "vp2-generation-111.BBBBBB")
    environment["FAKE_SQUEUE_ACTIVE"] = "222\n"
    environment["FAKE_SQUEUE_HIDDEN"] = "888\n"
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    assert hidden.exists()
    assert not stale.exists()


@pytest.mark.parametrize(
    ("answer", "status"),
    [("JOBID\n222\n", 0), ("222\n\n333\n", 0), ("222\n\n", 0), ("\n", 0), ("222", 0), ("222\n", 1)],
    ids=["header", "blank-line", "trailing-blank-line", "blank-only", "missing-final-newline", "failed-squeue"],
)
def test_sweep_is_skipped_when_a_queue_line_is_not_a_job_id(native_worker: tuple[Path, dict[str, str], Path], answer: str, status: int) -> None:
    """A failed queue read, or an answer that is not one newline-ended job ID per line, proves no job ended: nothing goes.

    Only the empty answer and lines of digits each ended by one newline are admitted; real squeue ends every record so.
    """
    tree, environment, _command_log = native_worker
    scratch = _case_scratch(environment)
    scratch.mkdir()
    stale = _worker_root(scratch, "vp2-generation-111.AAAAAA")
    environment["FAKE_SQUEUE_ACTIVE"] = answer
    environment["FAKE_SQUEUE_STATUS"] = str(status)
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode == 0, result.stderr
    assert stale.exists()
    assert "sweep skipped" in result.stderr


@pytest.mark.parametrize(
    "marker",
    [
        '{"schema_kind": "generation_worker_workspace"',
        {"schema_kind": "generation_case_workspace"},
        {"work_directory": "{scratch}/vp2-generation-111.ZZZZZZ"},
        {"slurm_job_id": "112"},
    ],
    ids=["malformed", "foreign-kind", "other-root", "other-job"],
)
def test_sweep_keeps_a_root_whose_marker_is_malformed_or_foreign(
    native_worker: tuple[Path, dict[str, str], Path], marker: str | dict[str, str]
) -> None:
    """Only a marker naming the worker schema, the root's own path and the job in its name authorizes removal."""
    tree, environment, _command_log = native_worker
    scratch = _case_scratch(environment)
    scratch.mkdir()
    kept = _worker_root(scratch, "vp2-generation-111.AAAAAA")
    text = marker if isinstance(marker, str) else _worker_marker(kept, **{key: value.format(scratch=scratch) for key, value in marker.items()})
    (kept / ".generation-worker-workspace.json").write_text(text, encoding="utf-8")
    removed = _worker_root(scratch, "vp2-generation-333.CCCCCC")
    environment["FAKE_SQUEUE_ACTIVE"] = "222\n"
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    assert kept.exists()
    assert not removed.exists()


def test_sweep_never_recreates_a_lock_that_vanished_after_its_checks(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """A lock removed after the sweep checked it, as by a concurrent sweeper, is not recreated, and its root is skipped.

    The marker check is the sweep's last step before it opens the lock, so a python3 wrapper removes the lock right there.
    """
    tree, environment, _command_log = native_worker
    scratch = _case_scratch(environment)
    scratch.mkdir()
    root = _worker_root(scratch, "vp2-generation-111.AAAAAA")
    real_python = shutil.which("python3", path=environment["PATH"])
    assert real_python is not None
    _write_executable(
        Path(environment["PATH"].split(os.pathsep)[0]) / "python3",
        f'for argument in "$@"; do [[ "${{argument}}" != {shlex.quote(str(root))} ]] || rm -f -- {shlex.quote(f"{root}.lock")}; done\n'
        f'exec {shlex.quote(real_python)} "$@"\n',
    )
    environment["FAKE_SQUEUE_ACTIVE"] = "222\n"
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    assert root.exists()
    assert list(scratch.iterdir()) == [root]


def test_a_kill_before_the_marker_leaves_scratch_that_a_later_sweep_reclaims(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """A worker killed before its marker exists leaves its lock, alone or beside an unmarked root; both go once the job left.

    The unmarked root holds at most the marker's interrupted atomic write, so the sweep removes it without recursion.
    """
    tree, environment, _command_log = native_worker
    scratch = _case_scratch(environment)
    environment["FAKE_INIT"] = ': > "$4/..generation-worker-workspace.json.k1ll3d.tmp"; kill -KILL "$PPID"'
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == -signal.SIGKILL
    (root,) = (path for path in scratch.iterdir() if path.is_dir())
    assert Path(f"{root}.lock").is_file()
    assert not (root / ".generation-worker-workspace.json").exists()
    del environment["FAKE_INIT"]
    environment["SLURM_JOB_ID"] = "12346"
    environment["FAKE_SQUEUE_ACTIVE"] = "12345\n"
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    assert root.is_dir()
    assert Path(f"{root}.lock").is_file()
    # A kill between the lock and its root leaves the lock alone.
    (scratch / "vp2-generation-111.AAAAAA.lock").write_text("", encoding="utf-8")
    environment["FAKE_SQUEUE_ACTIVE"] = "222\n"
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    assert not tuple(scratch.iterdir())


def test_a_failed_cleanup_keeps_the_lock_until_a_later_sweep_removes_both(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """A root whose cleanup fails keeps its marker and lock, so a sweep removes the two once the job left the queue.

    A removal the sweep itself cannot finish keeps them as well, because the marker goes last.
    """
    tree, environment, _command_log = native_worker
    scratch = _case_scratch(environment)
    # Case scratch remains beside the worker's own marker, so the cleanup refuses the root.
    environment["FAKE_INIT"] = (
        'printf \'{"schema_kind": "generation_worker_workspace", "work_directory": "%s", "slurm_job_id": "%s"}\' "$4" "$SLURM_JOB_ID"'
        ' > "$4/.generation-worker-workspace.json"; mkdir "$4/vp2-case-held"; : > "$4/vp2-case-held/payload.dat"'
    )
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode != 0
    assert "Owned worker scratch cleanup failed" in result.stderr
    (root,) = (path for path in scratch.iterdir() if path.is_dir())
    assert Path(f"{root}.lock").is_file()
    del environment["FAKE_INIT"]
    environment["SLURM_JOB_ID"] = "12346"
    held = root / "vp2-case-held"
    held.chmod(0o500)  # its payload cannot be unlinked, so the first sweep fails part-way
    try:
        assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    finally:
        held.chmod(0o700)
    assert (root / ".generation-worker-workspace.json").is_file()
    assert Path(f"{root}.lock").is_file()
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    assert not tuple(scratch.iterdir())


@pytest.mark.parametrize(("recipient", "init_status"), [("script", 0), ("step", 0), ("script", 1)], ids=["script", "step", "script-init-fails"])
def test_term_during_workspace_initialization_never_starts_the_case_worker(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path, recipient: str, init_status: int
) -> None:
    """A TERM that arrives while the worker root is being marked ends the step with 143 before its case worker starts.

    Slurm signals every process of the step, so the marking process may die as well, and a marking that fails after the
    signal ends the step through its own error; either way the step and its interruption receipt report the signal's status,
    and the root and lock go.
    """
    tree, environment, command_log = native_worker
    gate = tmp_path / "init-gate"
    environment["INIT_GATE"] = str(gate)
    environment["FAKE_INIT"] = f'until [[ -e "$INIT_GATE" ]]; do sleep 0.05; done; exit {init_status}'
    process = _start_case(tree, environment)
    try:
        _await_log(process, command_log, "initialize-worker-workspace")
        if recipient == "script":
            process.send_signal(signal.SIGTERM)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        gate.touch()
        process.communicate(timeout=60)
    finally:
        _reap_session(process)
    assert process.returncode == 143
    commands = command_log.read_text(encoding="utf-8")
    assert "run-campaign-case" not in commands
    assert f"record-worker-interruption {_CAMPAIGN_RUN_ID} --signal TERM --exit-code 143 " in commands
    assert not tuple(_case_scratch(environment).iterdir())


def test_a_second_signal_never_starts_cleanup_before_the_case_worker_exits(native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path) -> None:
    """TERM reaches the case worker; a further signal while the step waits for it does not start cleanup before it exits.

    The fake worker holds on after its TERM, ignoring the forwarded second one, until the test opens its exit gate.
    """
    tree, environment, command_log = native_worker
    environment["EXIT_GATE"] = str(tmp_path / "exit-gate")
    environment["FAKE_CASE"] = (
        'trap \'trap "" TERM; printf "worker-term\\n" >> "$COMMAND_LOG"; until [[ -e "$EXIT_GATE" ]]; do sleep 0.05; done; '
        'printf "worker-exit\\n" >> "$COMMAND_LOG"; exit 143\' TERM\n'
        'printf "worker-ready\\n" >> "$COMMAND_LOG"\n'
        "while :; do sleep 0.05; done\n"
    )
    process = _start_case(tree, environment)
    try:
        _await_log(process, command_log, "worker-ready")
        process.send_signal(signal.SIGTERM)
        _await_log(process, command_log, "worker-term")
        time.sleep(0.2)  # the step is back in its wait for the worker
        process.send_signal(signal.SIGTERM)
        time.sleep(1)  # a cleanup started by the second signal would run now, while the worker is still held
        Path(environment["EXIT_GATE"]).touch()
        process.communicate(timeout=60)
    finally:
        _reap_session(process)
    lines = command_log.read_text(encoding="utf-8").splitlines()
    cleanup = next(index for index, line in enumerate(lines) if "cleanup-worker-workspace" in line)
    assert process.returncode == 143
    assert lines.index("worker-exit") < cleanup
    assert not tuple(_case_scratch(environment).iterdir())


@pytest.mark.parametrize("recipient", ["script", "step"])
def test_a_signal_during_the_exit_handler_keeps_the_recorded_interruption(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path, recipient: str
) -> None:
    """A TERM that arrives while the exit handler writes the receipt of a recorded INT ends neither the receipt nor the cleanup.

    The step still ends with the INT's status. Slurm signals every process of the step, so the receipt's Python child must
    ignore the TERM as well: the fake receipt holds until the test opens its gate after the TERM, then logs its completion.
    """
    tree, environment, command_log = native_worker
    gate = tmp_path / "receipt-gate"
    environment["RECEIPT_GATE"] = str(gate)
    environment["FAKE_CASE"] = 'trap "exit 143" TERM; printf "worker-ready\\n" >> "$COMMAND_LOG"; while :; do sleep 0.05; done'
    environment["FAKE_RECEIPT"] = 'until [[ -e "$RECEIPT_GATE" ]]; do sleep 0.05; done; printf "receipt-written\\n" >> "$COMMAND_LOG"'
    process = _start_case(tree, environment)
    try:
        _await_log(process, command_log, "worker-ready")
        process.send_signal(signal.SIGINT)
        _await_log(process, command_log, "record-worker-interruption")
        if recipient == "script":
            process.send_signal(signal.SIGTERM)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        gate.touch()
        _stdout, stderr = process.communicate(timeout=60)
    finally:
        _reap_session(process)
    assert process.returncode == 130, stderr
    lines = command_log.read_text(encoding="utf-8").splitlines()
    receipt_call = f"record-worker-interruption {_CAMPAIGN_RUN_ID} --signal INT --exit-code 130 "
    receipt = next(index for index, line in enumerate(lines) if receipt_call in line)
    cleanup = next(index for index, line in enumerate(lines) if "cleanup-worker-workspace" in line)
    assert lines[receipt + 1 : cleanup] == ["receipt-written"]
    assert not tuple(_case_scratch(environment).iterdir())


@pytest.mark.parametrize(
    ("run_id", "environment_override"),
    [
        # The same malformed ID in argv and environment, so only the identity syntax guard can refuse it.
        (_MALFORMED_CAMPAIGN_RUN_ID, {"GENERATION_CAMPAIGN_RUN_ID": _MALFORMED_CAMPAIGN_RUN_ID}),
        (_CANONICAL_CAMPAIGN_RUN_ID, {"GENERATION_CAMPAIGN_RUN_ID": _CAMPAIGN_RUN_ID}),
        (_CANONICAL_CAMPAIGN_RUN_ID, {"SLURM_CPUS_PER_TASK": "1"}),
    ],
)
def test_canonical_worker_rejects_malformed_identity_environment_and_allocation(
    native_worker: tuple[Path, dict[str, str], Path], run_id: str, environment_override: dict[str, str]
) -> None:
    """The real shell wrapper keeps canonical identity and Slurm guards intact."""
    repository, environment, command_log = native_worker
    environment["GENERATION_CAMPAIGN_RUN_ID"] = _CANONICAL_CAMPAIGN_RUN_ID
    environment.update(environment_override)
    result = subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        ["/bin/bash", str(repository / "scripts" / "generation_node.sh"), str(repository), "campaign-case", run_id, "batch", "1", "2"],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "Campaign case identity or Slurm allocation is inconsistent." in result.stderr
    assert "CASE START" not in result.stdout
    assert not command_log.exists()


def test_worker_admits_a_git_less_tree_without_calling_git(
    native_worker: tuple[Path, dict[str, str], Path], frozen_baseline: tuple[FrozenProject, dict[str, str]], tmp_path: Path
) -> None:
    """A tree without Git metadata passes the worker validation although every Git call would fail."""
    tree, environment, command_log = native_worker
    frozen_project, _receipt = frozen_baseline
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode == 0, result.stderr
    assert "run-campaign-case" in command_log.read_text(encoding="utf-8")
    assert not (frozen_project.root / "failing-bin/git-calls.log").exists()
    reported = _run_node(tree, environment, "node-worker", str(_node_directory(tmp_path)), "2")
    assert f"{tree}@{FAKE_GIT_HEAD}:{environment['GENERATION_SOURCE_SHA256']}" in reported.stdout
    assert not (frozen_project.root / "failing-bin/git-calls.log").exists()


@pytest.mark.parametrize(
    ("tamper", "expected"),
    [("scripts/source_fingerprint.py", "does not match"), ("src/module.py", "does not match")],
)
def test_worker_rejects_a_changed_tree_before_python_or_comsol(native_worker: tuple[Path, dict[str, str], Path], tamper: str, expected: str) -> None:
    """Fail closed when one byte of the frozen tree differs from its snapshot."""
    tree, environment, command_log = native_worker
    tampered(tree, tamper)
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode != 0
    assert expected in result.stderr
    assert "source tree verified against its snapshot" in result.stderr
    assert not command_log.exists()


def test_worker_rejects_an_added_tree_file(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """A file that the snapshot does not list is drift, not harmless extra content."""
    tree, environment, command_log = native_worker
    (tree / "src/extra.py").parent.chmod(0o755)
    (tree / "src/extra.py").write_text("VALUE = 2\n", encoding="utf-8")
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode != 0
    assert "Source membership differs" in result.stderr
    assert not command_log.exists()


@pytest.mark.parametrize(
    ("variable", "value", "expected"),
    [
        ("GENERATION_GIT_COMMIT", "c" * 40, "source commit " + "c" * 40),
        ("GENERATION_GIT_COMMIT", "short", "exact launch commit"),
        ("GENERATION_SOURCE_SHA256", "d" * 64, "matching the submission fingerprint"),
        ("GENERATION_SOURCE_SHA256", "not-a-digest", "GENERATION_SOURCE_SHA256 launch fingerprint"),
    ],
)
def test_worker_rejects_mismatched_launch_commit_or_fingerprint(
    native_worker: tuple[Path, dict[str, str], Path], variable: str, value: str, expected: str
) -> None:
    """The snapshot's commit and fingerprint must equal the values admitted at submission."""
    tree, environment, command_log = native_worker
    environment[variable] = value
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode != 0
    assert expected in result.stderr
    assert not command_log.exists()


def test_comsol_version_rejects_zero_exit_with_invalid_launcher_output(
    native_worker: tuple[Path, dict[str, str], Path],
) -> None:
    """Do not report a ready solver when its launcher prints an error and exits zero."""
    repository, environment, _command_log = native_worker
    fake_comsol = Path(environment["PATH"].split(os.pathsep)[0]) / "comsol"
    _write_executable(fake_comsol, 'printf "Invalid Configuration Location\\n"\n')
    result = subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        [
            "/bin/bash",
            "-c",
            'source "$1"; generation_comsol_version comsol',
            "bash",
            str(repository / "scripts" / "generation_prerequisites.sh"),
        ],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "invalid v6.4 evidence" in result.stderr
    assert not tuple(Path(environment["TMPDIR"]).iterdir())


@pytest.mark.parametrize(
    ("variable", "value", "branch"),
    [
        ("STORAGE_ROOT", None, "physical STORAGE_ROOT"),
        ("STORAGE_ROOT", "relative/storage", "physical STORAGE_ROOT"),
        ("STORAGE_ROOT", "{tmp}/other-storage", "physical STORAGE_ROOT"),
        ("RUNTIME_ROOT", None, "physical RUNTIME_ROOT"),
        ("SOURCE_TREE_ID", "f" * 12 + "-" + "f" * 12, "as REPOSITORY and PROJECT_ROOT"),
        ("PROJECT_ROOT", "{tmp}/elsewhere", "as REPOSITORY and PROJECT_ROOT"),
        ("GENERATION_NATIVE_VENV", "{tmp}/other-venv", "native Generation venv"),
    ],
)
def test_worker_rejects_roots_that_are_not_explicit_and_consistent(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path, variable: str, value: str | None, branch: str
) -> None:
    """Storage, runtime, tree identity and the native environment are explicit; nothing is inferred beside the tree."""
    tree, environment, command_log = native_worker
    if value is None:
        del environment[variable]
    else:
        environment[variable] = value.format(tmp=tmp_path)
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode != 0
    assert branch in result.stderr  # the refusal names the root check that rejected the setting
    if variable == "GENERATION_NATIVE_VENV":
        # The venv refusal names the one venv it accepts, compared as a whole path apart from closing punctuation.
        venvs = [path.rstrip(".,;:)") for path in re.findall(r"native Generation venv (\S+)", result.stderr)]
        assert venvs == ["RUNTIME_ROOT/venvs/native"]
    assert not command_log.exists()


def test_worker_rejects_a_tree_outside_the_runtime_source_root(
    native_worker: tuple[Path, dict[str, str], Path], frozen_baseline: tuple[FrozenProject, dict[str, str]]
) -> None:
    """A copy of the tree elsewhere is not the tree the launcher admitted."""
    tree, environment, command_log = native_worker
    copy = frozen_baseline[0].root / "copied" / tree.name
    shutil.copytree(tree, copy, symlinks=True)
    environment["PROJECT_ROOT"] = str(copy)
    result = _run_node(copy, environment, *_NODE_ARGUMENTS)
    assert result.returncode != 0
    assert "as REPOSITORY and PROJECT_ROOT" in result.stderr
    assert not command_log.exists()


def test_worker_requires_an_executable_native_python(
    native_worker: tuple[Path, dict[str, str], Path], frozen_baseline: tuple[FrozenProject, dict[str, str]]
) -> None:
    """The native venv must provide an executable interpreter before any project Python runs."""
    tree, environment, command_log = native_worker
    (frozen_baseline[0].venv / "bin/python").chmod(0o644)
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode != 0
    assert "native Generation venv" in result.stderr
    assert not command_log.exists()


def _node_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "node-directory"
    (directory / "tickets").mkdir(parents=True)
    return directory


def test_node_worker_mode_runs_the_python_worker_in_the_foreground(native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path) -> None:
    """The launcher admits the tree, then hands the node directory and core count to the generic worker."""
    tree, environment, command_log = native_worker
    directory = _node_directory(tmp_path)
    result = _run_node(tree, environment, "node-worker", str(directory), "2")
    assert result.returncode == 0, result.stderr
    assert "check=source-tree status=pass" in result.stdout
    assert f"run-node-worker {directory} --cores 2" in command_log.read_text(encoding="utf-8")


def test_node_worker_mode_returns_the_worker_status(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path, frozen_baseline: tuple[FrozenProject, dict[str, str]]
) -> None:
    """A non-zero worker status (invalid ticket, error) is the status of the Slurm batch script."""
    tree, environment, _command_log = native_worker
    _write_executable(frozen_baseline[0].venv / "bin" / "python", "exit 3\n")
    assert _run_node(tree, environment, "node-worker", str(_node_directory(tmp_path)), "2").returncode == 3


@pytest.mark.parametrize(
    ("arguments", "environment_override"),
    [
        (("{node}",), {}),
        (("{node}", "4"), {}),
        (("{node}", "0"), {}),
        (("{node}", "02"), {}),  # numerically the allocation of 2, so only the core-count syntax guard refuses it
        (("relative/node", "2"), {}),
        (("{tmp}/missing", "2"), {}),
        (("{node}", "2"), {"SLURM_ARRAY_TASK_ID": "1"}),
    ],
)
def test_node_worker_mode_rejects_inconsistent_directory_and_allocation(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path, arguments: tuple[str, ...], environment_override: dict[str, str]
) -> None:
    """Directory, core count, and Slurm allocation must agree before any project Python runs."""
    tree, environment, command_log = native_worker
    directory = _node_directory(tmp_path)
    environment.update(environment_override)
    result = _run_node(tree, environment, "node-worker", *(argument.format(node=directory, tmp=tmp_path) for argument in arguments))
    assert result.returncode == 2
    assert "Node worker" in result.stderr or "Usage" in result.stderr
    assert not command_log.exists()


def test_node_worker_mode_rejects_a_symlinked_directory(native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path) -> None:
    """The node directory itself must not be a symlink."""
    tree, environment, command_log = native_worker
    link = tmp_path / "node-link"
    link.symlink_to(_node_directory(tmp_path))
    assert _run_node(tree, environment, "node-worker", str(link), "2").returncode == 2
    assert not command_log.exists()


def test_node_worker_mode_forwards_term_to_the_python_worker_and_returns_its_status(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path, frozen_baseline: tuple[FrozenProject, dict[str, str]]
) -> None:
    """TERM to the batch script reaches the Python worker process, and the script waits for it and passes its status on."""
    tree, environment, command_log = native_worker
    _write_executable(
        frozen_baseline[0].venv / "bin" / "python",
        '[[ "${1:-}" == -c ]] && exit 0\n'  # the node start's venv check, not the worker
        'trap \'printf "TERM-received\\n" >> "$COMMAND_LOG"; exit 143\' TERM\nprintf "ready\\n" >> "$COMMAND_LOG"\nwhile :; do sleep 0.05; done\n',
    )
    process = subprocess.Popen(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        ["/bin/bash", str(tree / "scripts" / "generation_node.sh"), str(tree), "node-worker", str(_node_directory(tmp_path)), "2"],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,  # its own process group, so cleanup also reaches workers the script started
    )
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not (command_log.exists() and "ready" in command_log.read_text(encoding="utf-8")):
            assert process.poll() is None, process.communicate()
            time.sleep(0.05)
        process.send_signal(15)
        process.communicate(timeout=30)
    finally:
        # A failing run must not leave the looping fake worker behind on the login node.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
    assert process.returncode == 143
    assert "TERM-received" in command_log.read_text(encoding="utf-8")


def test_node_job_reports_its_preflight_once_and_its_case_steps_check_silently(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path
) -> None:
    """The node worker prints the complete preflight report at node start; the case steps of that job print nothing while the checks pass."""
    tree, environment, _command_log = native_worker
    node = _run_node(tree, environment, "node-worker", str(_node_directory(tmp_path)), "2")
    assert node.returncode == 0, node.stderr
    for check in ("source-tree", "command:module", "command:mktemp", "python-version:", "comsol-version:", "Generation-venv-runtime"):
        assert f"check={check}" in node.stdout
    assert node.stdout.count("check=comsol-version:") == 1
    step = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert step.returncode == 0, step.stderr
    assert "Preflight" not in step.stdout
    assert "Preflight" not in step.stderr


def test_case_step_stays_loud_about_a_failing_check_although_passing_checks_are_silent(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """A missing prerequisite is reported on stderr and ends the step before its Python worker starts."""
    tree, environment, command_log = native_worker
    environment["GENERATION_COMSOL_EXECUTABLE"] = "missing-comsol"
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode != 0
    assert "prerequisite missing: missing-comsol" in result.stderr
    assert "Preflight" not in result.stdout
    assert "run-campaign-case" not in command_log.read_text(encoding="utf-8")


def test_case_step_scratch_names_the_step_inside_a_node_job(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """A campaign case that runs as a step of a node job keeps its scratch attributable to job and step; without a step the name is unchanged."""
    tree, environment, command_log = native_worker
    environment["SLURM_STEP_ID"] = "5"
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    scratch = re.escape(str(_case_scratch(environment)))
    assert re.search(rf"initialize-worker-workspace {scratch}/vp2-generation-12345-5\.[A-Za-z0-9]{{6}} ", command_log.read_text(encoding="utf-8"))
    command_log.unlink()
    del environment["SLURM_STEP_ID"]
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    assert re.search(rf"initialize-worker-workspace {scratch}/vp2-generation-12345\.[A-Za-z0-9]{{6}} ", command_log.read_text(encoding="utf-8"))


def test_worker_start_sweeps_stale_scratch_of_step_named_roots(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """The sweep recognizes job-step scratch names: a finished job's root goes, an active node job's root stays."""
    tree, environment, _command_log = native_worker
    scratch = _case_scratch(environment)
    scratch.mkdir()
    roots = {name: _worker_root(scratch, name) for name in ("vp2-generation-111-3.AAAAAA", "vp2-generation-222-4.BBBBBB")}
    environment["FAKE_SQUEUE_ACTIVE"] = "222\n"
    assert _run_node(tree, environment, *_NODE_ARGUMENTS).returncode == 0
    assert not roots["vp2-generation-111-3.AAAAAA"].exists()
    assert roots["vp2-generation-222-4.BBBBBB"].exists()
