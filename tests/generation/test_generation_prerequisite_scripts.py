"""Native Generation worker source, environment, and scratch contracts.

Responsibilities:
  - Check allocation requirements, spooled workers, source-tree binding, version admission, and scratch
  - Check that a TERM reaches the case worker and that a node job sweeps the scratch of jobs that left the queue
  - Check that a Slurm job verifies its Git-less frozen source tree against its snapshot and refuses any drift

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
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from support.fake_git import FAKE_GIT_HEAD
from support.source_tree import FrozenProject, tampered

if TYPE_CHECKING:
    from collections.abc import Iterator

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
    # FAKE_SQUEUE_ACTIVE lists the jobs of every view; FAKE_SQUEUE_HIDDEN the jobs (suspended, or in a partition an inherited
    # filter excludes) that only a view over all states and partitions without inherited SQUEUE_* filters lists.
    _write_executable(
        binary / "squeue",
        'printf "%s" "${FAKE_SQUEUE_ACTIVE:-}"\n'
        'if [[ " $* " == *" --all "* && " $* " == *" -t all "* && -z "${!SQUEUE_*}" ]]; then\n'
        '  printf "%s" "${FAKE_SQUEUE_HIDDEN:-}"\n'
        "fi\n"
        'exit "${FAKE_SQUEUE_STATUS:-0}"\n',
    )
    # FAKE_CASE holds the shell code that a test runs as the case worker.
    _write_executable(
        frozen_project.venv / "bin" / "python",
        'printf "python <%s>\\n" "$*" >> "$COMMAND_LOG"\nif [[ "${3:-}" == run-campaign-case ]]; then eval "${FAKE_CASE:-}"; fi\n',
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
        "FAKE_SQUEUE_ACTIVE": "12345\n",
    }
    environment["PATH"] = f"{binary}{os.pathsep}{environment['PATH']}"
    return tree, environment, command_log


def _case_scratch(environment: dict[str, str]) -> Path:
    """Return the parent of case worker scratch: a fixed directory below the runtime root on the project filesystem."""
    return Path(environment["RUNTIME_ROOT"]) / "work"


def _job_scratch(scratch: Path, name: str) -> Path:
    """Create the scratch folder of one job as a killed case step leaves it."""
    payload = scratch / name / "vp2-case-abcdef/payload.dat"
    payload.parent.mkdir(parents=True)
    payload.write_text("unpublished", encoding="utf-8")
    return scratch / name


def _run_node(tree: Path, environment: dict[str, str], *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run the tree's node launcher with the given mode and arguments."""
    return subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        ["/bin/bash", str(tree / "scripts" / "generation_node.sh"), str(tree), *arguments],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def _node_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "node-directory"
    (directory / "tickets").mkdir(parents=True)
    return directory


def _run_node_worker(tree: Path, environment: dict[str, str], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Run the node launcher as the batch script of one node job."""
    return _run_node(tree, environment, "node-worker", str(_node_directory(tmp_path)), "2")


@contextlib.contextmanager
def _running_node(tree: Path, environment: dict[str, str], *arguments: str) -> Iterator[subprocess.Popen[str]]:
    """Run the node launcher in its own session and kill whatever is left of it, so no fake worker stays on the login node."""
    process = subprocess.Popen(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        ["/bin/bash", str(tree / "scripts" / "generation_node.sh"), str(tree), *arguments],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        yield process
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate()


def _await_log(process: subprocess.Popen[str], command_log: Path, text: str) -> None:
    """Wait until the command log holds ``text`` while the launcher still runs."""
    deadline = time.monotonic() + 60
    while not (command_log.exists() and text in command_log.read_text(encoding="utf-8")):
        assert process.poll() is None, process.communicate()
        assert time.monotonic() < deadline, f"no {text!r} in the command log"
        time.sleep(0.05)


def test_spooled_case_step_uses_shared_source_native_modules_and_job_scratch(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path
) -> None:
    """Run the step from Slurm's spool path with only shared source beside it; its scratch root is the job's folder below RUNTIME_ROOT/work."""
    repository, environment, command_log = native_worker
    spooled = tmp_path / "slurm_script"
    shutil.copy2(repository / "scripts/generation_node.sh", spooled)
    result = subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        ["/bin/bash", str(spooled), str(repository), *_NODE_ARGUMENTS],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Preflight" not in result.stdout + result.stderr  # a step stays silent while its checks pass
    commands = command_log.read_text(encoding="utf-8")
    assert "module <load Comsol/v6.4>" in commands
    assert re.search(rf"run-campaign-case .* --work-root {re.escape(str(_case_scratch(environment)))}/vp2-generation-12345>", commands), commands
    assert "record-worker-interruption" not in commands
    assert not tuple(Path(environment["TMPDIR"]).iterdir())


def test_node_job_sweeps_the_scratch_of_jobs_that_left_the_queue(native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path) -> None:
    """Only folders of jobs that no queue view lists go; the parent is shared by node jobs on all nodes.

    A suspended job, or one an inherited SQUEUE_* filter hides, still owns its folder.
    """
    tree, environment, _command_log = native_worker
    scratch = _case_scratch(environment)
    dead = _job_scratch(scratch, "vp2-generation-111")
    kept = [_job_scratch(scratch, name) for name in ("vp2-generation-222", "vp2-generation-888", "other-444")]
    environment.update({"FAKE_SQUEUE_ACTIVE": "12345\n222\n", "FAKE_SQUEUE_HIDDEN": "888\n", "SQUEUE_PARTITION": "gpu"})
    result = _run_node_worker(tree, environment, tmp_path)
    assert result.returncode == 0, result.stderr
    assert not dead.exists()
    assert str(dead) in result.stderr
    assert sorted(scratch.iterdir()) == sorted(kept)  # the job's own empty folder is gone as well


@pytest.mark.parametrize(("answer", "status"), [("222\n", 0), ("12345\n222\n", 1)], ids=["own-job-missing", "failed-squeue"])
def test_sweep_is_skipped_when_the_queue_answer_is_not_trustworthy(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path, answer: str, status: int
) -> None:
    """A failed queue read, or an answer without the running job itself, proves no job ended: nothing goes."""
    tree, environment, _command_log = native_worker
    folder = _job_scratch(_case_scratch(environment), "vp2-generation-111")
    environment.update({"FAKE_SQUEUE_ACTIVE": answer, "FAKE_SQUEUE_STATUS": str(status)})
    result = _run_node_worker(tree, environment, tmp_path)
    assert result.returncode == 0, result.stderr
    assert folder.exists()
    assert "sweep skipped" in result.stderr


def test_a_scratch_parent_inside_storage_is_refused_and_never_swept(native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path) -> None:
    """Case scratch on persistent storage, here through a link, is a missing prerequisite; nothing there is created or deleted."""
    tree, environment, _command_log = native_worker
    inside = Path(environment["STORAGE_ROOT"]) / "work"
    folder = _job_scratch(inside, "vp2-generation-111")
    scratch = _case_scratch(environment)
    scratch.symlink_to(inside)
    result = _run_node_worker(tree, environment, tmp_path)
    assert f"prerequisite missing: writable scratch parent outside STORAGE_ROOT and the source tree: {scratch} (blocks compute)" in result.stderr
    assert list(inside.iterdir()) == [folder]


def test_term_reaches_the_case_worker_and_the_step_waits_for_its_orderly_stop(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """The step forwards TERM, waits until its worker has exited, then records the interruption and ends with 143."""
    tree, environment, command_log = native_worker
    environment["FAKE_CASE"] = (
        'trap \'sleep 0.5; printf "worker-exit\\n" >> "$COMMAND_LOG"; exit 0\' TERM\n'
        'printf "worker-ready\\n" >> "$COMMAND_LOG"\n'
        "while :; do sleep 0.05; done\n"
    )
    with _running_node(tree, environment, *_NODE_ARGUMENTS) as process:
        _await_log(process, command_log, "worker-ready")
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=60)
    assert process.returncode == 143
    lines = command_log.read_text(encoding="utf-8").splitlines()
    assert lines[-2] == "worker-exit"
    assert f"record-worker-interruption {_CAMPAIGN_RUN_ID} --signal TERM --exit-code 143 " in lines[-1]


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
    result = _run_node(repository, environment, "campaign-case", run_id, "batch", "1", "2")
    assert result.returncode == 2
    assert "Campaign case identity or Slurm allocation is inconsistent." in result.stderr
    assert "CASE START" not in result.stdout
    assert not command_log.exists()


def test_node_job_admits_a_git_less_tree_reports_its_preflight_and_starts_the_worker(
    native_worker: tuple[Path, dict[str, str], Path], frozen_baseline: tuple[FrozenProject, dict[str, str]], tmp_path: Path
) -> None:
    """The node start verifies the tree without Git and prints every check once, then hands directory and cores to the Python worker."""
    tree, environment, command_log = native_worker
    result = _run_node_worker(tree, environment, tmp_path)
    assert result.returncode == 0, result.stderr
    assert f"{tree}@{FAKE_GIT_HEAD}:{environment['GENERATION_SOURCE_SHA256']}" in result.stdout
    assert not (frozen_baseline[0].root / "failing-bin/git-calls.log").exists()
    for check in ("source-tree", "command:module", "python-version:", "comsol-version:", "Generation-venv-imports"):
        assert f"check={check}" in result.stdout
    assert result.stdout.count("check=comsol-version:") == 1
    assert f"run-node-worker {tmp_path / 'node-directory'} --cores 2" in command_log.read_text(encoding="utf-8")


def test_node_job_rejects_a_changed_tree_before_python_or_comsol(native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path) -> None:
    """Fail closed when one byte of the frozen tree differs from its snapshot."""
    tree, environment, command_log = native_worker
    tampered(tree, "src/module.py")
    result = _run_node_worker(tree, environment, tmp_path)
    assert result.returncode != 0
    assert "source tree verified against its snapshot" in result.stderr
    assert not command_log.exists()


@pytest.mark.parametrize(
    ("variable", "value", "expected"),
    [
        ("GENERATION_GIT_COMMIT", "c" * 40, "source commit " + "c" * 40),
        ("GENERATION_SOURCE_SHA256", "d" * 64, "matching the submission fingerprint"),
    ],
)
def test_node_job_rejects_a_mismatched_launch_commit_or_fingerprint(
    native_worker: tuple[Path, dict[str, str], Path], tmp_path: Path, variable: str, value: str, expected: str
) -> None:
    """The snapshot's commit and fingerprint must equal the values admitted at submission."""
    tree, environment, command_log = native_worker
    environment[variable] = value
    result = _run_node_worker(tree, environment, tmp_path)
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
    assert not command_log.exists()


@pytest.mark.parametrize(
    ("arguments", "environment_override"),
    [
        (("{node}", "4"), {}),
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
    assert "Node worker" in result.stderr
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
    with _running_node(tree, environment, "node-worker", str(_node_directory(tmp_path)), "2") as process:
        _await_log(process, command_log, "ready")
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=30)
    assert process.returncode == 143
    assert "TERM-received" in command_log.read_text(encoding="utf-8")


def test_case_step_stays_loud_about_a_failing_check_although_passing_checks_are_silent(native_worker: tuple[Path, dict[str, str], Path]) -> None:
    """A missing prerequisite is reported on stderr and ends the step before its Python worker starts."""
    tree, environment, command_log = native_worker
    environment["GENERATION_COMSOL_EXECUTABLE"] = "missing-comsol"
    result = _run_node(tree, environment, *_NODE_ARGUMENTS)
    assert result.returncode != 0
    assert "prerequisite missing: missing-comsol" in result.stderr
    assert "Preflight" not in result.stdout
    assert "run-campaign-case" not in command_log.read_text(encoding="utf-8")
