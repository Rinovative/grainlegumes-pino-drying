"""Exercise shared ML submission and worker contracts without contacting Slurm.

Responsibilities:
  - Check submission arguments, resource admission, and worker dispatch, and that an option the preflight refuses is never submitted
  - Check that every job runs from a frozen source tree: current or bound tree choice, explicit transition, and Git-free worker verification
  - Check that a learning-rate test reads its config like a training, takes no other option and runs the current code
  - Check that the Apptainer executor admits exactly the frozen-tree overlap with the runtime root
  - Check that the job's Slurm logs are named once, reach the executor, and are linked into the recorded folders without changing its exit status

Design principles:
  - Fake executors exercise worker boundaries without contacting Slurm
  - The source freezing tool runs for real against a disposable Git checkout; only Slurm, the queue and Apptainer are inert

This module does NOT:
  - Submit real jobs or load production datasets
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from support.fake_git import install_failing_git
from support.source_tree import tampered


@dataclass(frozen=True)
class _Harness:
    repo: Path
    storage: Path
    runtime: Path
    environment: dict[str, str]
    sbatch_capture: Path
    executor_capture: Path
    provenance_capture: Path
    preflight_capture: Path
    sbatch_environment_capture: Path
    job_log_capture: Path

    @property
    def trees(self) -> Path:
        """Return the runtime root of frozen source trees."""
        return self.runtime / "sources"


def _unfreeze(trees: Path) -> None:
    """Restore owner write access to frozen trees so the temporary folder can be removed."""
    for current, directories, _files in os.walk(trees):
        for name in directories:
            path = Path(current) / name
            if not path.is_symlink():
                path.chmod(stat.S_IMODE(path.stat().st_mode) | stat.S_IWUSR)


@pytest.fixture
def harness(request: pytest.FixtureRequest) -> _Harness:
    """Build a disposable Git checkout with inert sbatch, queue and Apptainer boundaries."""
    temporary = TemporaryDirectory(prefix="slurm-ml-test-", dir="/tmp")
    tmp_path = Path(temporary.name)

    def cleanup() -> None:
        _unfreeze(tmp_path / "project" / "runtime" / "sources")
        temporary.cleanup()

    request.addfinalizer(cleanup)  # noqa: PT021 -- clean the checkout if fixture setup fails
    source_scripts = Path(__file__).resolve().parents[2] / "scripts"
    repo = tmp_path / "project" / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    storage = repo.parent / "storage"
    runtime = repo.parent / "runtime"
    storage.mkdir()
    (runtime / "containers").mkdir(parents=True)
    (runtime / "containers" / "grainlegumes-pino-drying.sif").write_bytes(b"test image")
    for name in ("slurm_ml.sh", "slurm_ml_worker.sh", "source_fingerprint.py"):
        shutil.copy2(source_scripts / name, scripts / name)
    # The fake executor must hide host GPUs as the CPU Apptainer path does; its preflight answer ends in the bound tree.
    executor = scripts / "apptainer_exec.sh"
    executor.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'if [[ "${1:-}" == python && "${3:-}" == src.experiments.cli.cli_config_preflight ]]; then\n'
        '  printf \'%s\\0\' "$@" > "${PREFLIGHT_CAPTURE}"\n'
        '  [[ -z "${PREFLIGHT_STATUS:-}" ]] || exit "${PREFLIGHT_STATUS}"\n'
        '  if [[ "$4" == optuna ]]; then\n'
        '    printf \'optuna\\tsteady_flow\\tconfig.yaml\\tstudy\\t%s%s\\n\' "${PREFLIGHT_BOUND_TREE:--}" "${PREFLIGHT_EXTRA:-}"\n'
        "  else\n"
        '    printf \'experiment\\tsteady_flow\\tconfig.yaml\\trun\\t%s%s\\n\' "${PREFLIGHT_BOUND_TREE:--}" "${PREFLIGHT_EXTRA:-}"\n'
        "  fi\n"
        "else\n"
        '  printf \'%s\\0\' "$@" > "${EXECUTOR_CAPTURE}"\n'
        '  printf \'%s\' "${APPTAINERENV_ML_SLURM_PROVENANCE:-}" > "${PROVENANCE_CAPTURE}"\n'
        '  printf \'%s\' "${JOB_LOG_FILES:-}" > "${JOB_LOG_CAPTURE}"\n'
        '  if [[ "${1:-}" == python && "${2:-}" == -m && "${3:-}" == src.experiments.cli.cli_probe ]]; then\n'
        '    CUDA_VISIBLE_DEVICES="" ML_SLURM_PROVENANCE="${APPTAINERENV_ML_SLURM_PROVENANCE}" \\\n'
        '      PYTHONPATH="${SOURCE_REPO}" "${TEST_PYTHON}" -m "$3" "$4"\n'
        "  fi\n"
        "fi\n",
        encoding="utf-8",
    )
    executor.chmod(0o755)
    (repo / "config.yaml").write_text("task: steady_flow\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)  # noqa: S603, S607 -- test-owned executable and controlled argument vector; no shell interpolation
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)  # noqa: S603, S607 -- test-owned executable and controlled argument vector; no shell interpolation
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.invalid"], check=True)  # noqa: S603, S607 -- test-owned executable and controlled argument vector; no shell interpolation
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)  # noqa: S603, S607 -- test-owned executable and controlled argument vector; no shell interpolation
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "fixture"], check=True)  # noqa: S603, S607 -- test-owned executable and controlled argument vector; no shell interpolation
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\0\' "$@" > "${SBATCH_CAPTURE}"\nenv -0 > "${SBATCH_ENVIRONMENT_CAPTURE}"\nprintf \'12345\\n\'\n',
        encoding="utf-8",
    )
    sbatch.chmod(0o755)
    # The queue is empty, so a launch prunes old trees.
    squeue = bin_dir / "squeue"
    squeue.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    squeue.chmod(0o755)
    sbatch_capture = tmp_path / "sbatch.args"
    executor_capture = tmp_path / "executor.args"
    provenance_capture = tmp_path / "provenance.json"
    preflight_capture = tmp_path / "preflight.args"
    sbatch_environment_capture = tmp_path / "sbatch.env"
    job_log_capture = tmp_path / "job-log-files"
    environment = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STORAGE_ROOT": str(storage),
        "RUNTIME_ROOT": str(runtime),
        "SBATCH_CAPTURE": str(sbatch_capture),
        "EXECUTOR_CAPTURE": str(executor_capture),
        "PROVENANCE_CAPTURE": str(provenance_capture),
        "PREFLIGHT_CAPTURE": str(preflight_capture),
        "SBATCH_ENVIRONMENT_CAPTURE": str(sbatch_environment_capture),
        "JOB_LOG_CAPTURE": str(job_log_capture),
        "SOURCE_REPO": str(Path(__file__).resolve().parents[2]),
        "TEST_PYTHON": sys.executable,
    }
    return _Harness(
        repo,
        storage,
        runtime,
        environment,
        sbatch_capture,
        executor_capture,
        provenance_capture,
        preflight_capture,
        sbatch_environment_capture,
        job_log_capture,
    )


def _args(path: Path) -> list[str]:
    """Decode exact argument boundaries captured by an inert shell executable."""
    return [part.decode() for part in path.read_bytes().split(b"\0") if part]


def _submit(harness: _Harness, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Call the real submit wrapper against the inert sbatch executable."""
    return subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        [str(harness.repo / "scripts" / "slurm_ml.sh"), *arguments],
        cwd=harness.repo,
        env=harness.environment,
        text=True,
        capture_output=True,
        check=False,
    )


def _resources(mode: str) -> list[str]:
    """Return one small test-owned CPU or GPU allocation request."""
    partition = "standard" if mode == "cpu" else "gpu"
    return ["--mode", mode, "--partition", partition, "--cpus-per-task", "2", "--mem", "4G", "--time", "00:10:00"]


def _sbatch_environment(harness: _Harness) -> dict[str, str]:
    """Decode the environment the inert sbatch received, which the job inherits through ``--export=ALL``."""
    entries = [part.decode() for part in harness.sbatch_environment_capture.read_bytes().split(b"\0") if part]
    return dict(entry.split("=", 1) for entry in entries)


def _submitted_tree(harness: _Harness) -> Path:
    """Return the frozen source tree the last submission runs from."""
    return Path(_sbatch_environment(harness)["PROJECT_ROOT"])


def _worker_arguments(harness: _Harness) -> list[str]:
    """Return the positional worker arguments of the last submission."""
    submission = _args(harness.sbatch_capture)
    start = next(index for index, value in enumerate(submission) if value.endswith("/scripts/slurm_ml_worker.sh"))
    return submission[start + 1 :]


def _run_worker(
    harness: _Harness,
    *,
    gpu: bool,
    environment_override: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Replay a Slurm-spooled worker copy of the submitted tree inside a fake allocation without any working Git."""
    submitted = _sbatch_environment(harness)
    tree = Path(submitted["PROJECT_ROOT"])
    spooled_worker = harness.runtime / "slurm_script"
    shutil.copy2(tree / "scripts" / "slurm_ml_worker.sh", spooled_worker)
    failing_git = install_failing_git(harness.runtime.parent.parent / "failing-bin")
    environment = {
        **{key: value for key, value in harness.environment.items() if key != "ML_SOURCE_TRANSITION"},
        **{key: submitted[key] for key in ("PROJECT_ROOT", "SOURCE_TREE_ID", "STORAGE_ROOT", "RUNTIME_ROOT", "ML_JOB_LOG_TEMPLATES")},
        "PATH": f"{failing_git.parent}{os.pathsep}{harness.environment['PATH']}",
        "SLURM_JOB_ID": "12345",
        "SLURM_JOB_PARTITION": "gpu" if gpu else "standard",
        "SLURM_CPUS_PER_TASK": "2",
    }
    if "ML_SOURCE_TRANSITION" in submitted:
        environment["ML_SOURCE_TRANSITION"] = submitted["ML_SOURCE_TRANSITION"]
    environment.pop("SLURM_JOB_GPUS", None)
    environment.pop("SLURM_STEP_GPUS", None)
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    if gpu:
        environment.update({"SLURM_JOB_GPUS": "0", "CUDA_VISIBLE_DEVICES": "0"})
    environment.update(environment_override or {})
    return subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        [str(spooled_worker), *_worker_arguments(harness)],
        cwd=tree,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def _git_calls(harness: _Harness) -> str:
    """Return the Git invocations a replayed worker attempted; the stub fails every one of them."""
    log = harness.runtime.parent.parent / "failing-bin" / "git-calls.log"
    return log.read_text(encoding="utf-8") if log.exists() else ""


def test_cpu_submission_preserves_training_arguments(harness: _Harness) -> None:
    """CPU Slurm construction has no GRES and forwards every training override unchanged."""
    result = _submit(
        harness,
        *_resources("cpu"),
        "train",
        "config.yaml",
        "--length",
        "5",
        "--train-dataset",
        "synthetic_train",
        "--seed",
        "19",
        "--revision",
        "fixed-loss",
    )

    assert result.returncode == 0, result.stderr
    assert "Slurm job ID: 12345" in result.stdout
    arguments = _args(harness.sbatch_capture)
    assert "--gres" not in " ".join(arguments)
    assert f"--output={harness.runtime}/logs/ml/train-%j.out" in arguments
    assert f"--error={harness.runtime}/logs/ml/train-%j.err" in arguments
    assert arguments[-11:] == [
        "/workspace/repo/config.yaml",
        "--length",
        "5",
        "--train-dataset",
        "synthetic_train",
        "--seed",
        "19",
        "--revision",
        "fixed-loss",
        "--device",
        "cpu",
    ]
    assert _args(harness.preflight_capture) == [
        "python",
        "-m",
        "src.experiments.cli.cli_config_preflight",
        "train",
        "/workspace/repo/config.yaml",
        "--length",
        "5",
        "--train-dataset",
        "synthetic_train",
        "--seed",
        "19",
        "--revision",
        "fixed-loss",
    ]
    worker_result = _run_worker(harness, gpu=False)
    assert worker_result.returncode == 0, worker_result.stderr
    assert _args(harness.executor_capture) == [
        "python",
        "-m",
        "src.experiments.cli.cli_train",
        *arguments[-11:],
    ]
    provenance = json.loads(harness.provenance_capture.read_text(encoding="utf-8"))
    assert provenance["mode"] == "cpu"
    assert provenance["job_id"] == "12345"
    assert provenance["gres"] == "none"
    assert provenance["source_transition"] == "none"
    assert _git_calls(harness) == ""
    assert provenance["sif_path"] == "/workspace/runtime/containers/grainlegumes-pino-drying.sif"
    assert provenance["sif_sha256"] == hashlib.sha256(b"test image").hexdigest()
    commit, fingerprint = _live_state(harness)
    assert (provenance["source_commit"], provenance["source_worktree_sha256"]) == (commit, fingerprint)


def test_config_combined_with_resume_is_rejected_before_submission(harness: _Harness) -> None:
    """Only the saved-config form takes --resume; a CONFIG continues by rerunning it, so the combination exits 2."""
    result = _submit(harness, *_resources("cpu"), "train", "config.yaml", "--resume", str(harness.storage / "run"))

    assert result.returncode == 2
    assert "--resume takes a run directory instead of CONFIG" in result.stderr
    assert not harness.sbatch_capture.exists()


def test_gpu_submission_uses_named_gres_and_worker_forwards_strict_cuda(harness: _Harness) -> None:
    """Slurm selects a named GPU; no host physical index enters the request."""
    result = _submit(harness, *_resources("gpu"), "--gres", "gpu:rtx6000ada:1", "train", "config.yaml")

    assert result.returncode == 0, result.stderr
    assert _args(harness.preflight_capture) == [
        "python",
        "-m",
        "src.experiments.cli.cli_config_preflight",
        "train",
        "/workspace/repo/config.yaml",
    ]
    arguments = _args(harness.sbatch_capture)
    assert "--gres=gpu:rtx6000ada:1" in arguments
    assert not any(argument.startswith("--gpu-bind") for argument in arguments)
    assert arguments[-3:] == ["/workspace/repo/config.yaml", "--device", "cuda"]
    worker_result = _run_worker(harness, gpu=True)
    assert worker_result.returncode == 0, worker_result.stderr
    assert _args(harness.executor_capture) == [
        "--gpu",
        "python",
        "-m",
        "src.experiments.cli.cli_train",
        "/workspace/repo/config.yaml",
        "--device",
        "cuda",
    ]
    assert json.loads(harness.provenance_capture.read_text(encoding="utf-8"))["gres"] == "gpu:rtx6000ada:1"


def test_resume_only_submission_binds_the_run_owned_config(harness: _Harness) -> None:
    """The saved-run form hashes the run's own config and gives the training CLI the run alone, because that CLI refuses both together."""
    run_dir = harness.storage / "saved run with spaces"
    run_dir.mkdir()
    config = run_dir / "config.yaml"
    config.write_text("resolved: true\n", encoding="utf-8")

    result = _submit(
        harness,
        *_resources("cpu"),
        "train",
        "--resume",
        str(run_dir),
    )

    assert result.returncode == 0, result.stderr
    assert _worker_arguments(harness)[5:] == ["train", "--resume", "/workspace/storage/saved run with spaces", "--device", "cpu"]
    assert _args(harness.preflight_capture) == [
        "python",
        "-m",
        "src.experiments.cli.cli_config_preflight",
        "train",
        "/workspace/storage/saved run with spaces/config.yaml",
        "--resume",
        "/workspace/storage/saved run with spaces",
    ]
    worker_result = _run_worker(harness, gpu=False)
    assert worker_result.returncode == 0, worker_result.stderr
    assert _args(harness.executor_capture) == [
        "python",
        "-m",
        "src.experiments.cli.cli_train",
        "--resume",
        "/workspace/storage/saved run with spaces",
        "--device",
        "cpu",
    ]
    provenance = json.loads(harness.provenance_capture.read_text(encoding="utf-8"))
    assert provenance["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()


def test_optuna_submission_preserves_arguments_and_worker_dispatch(harness: _Harness) -> None:
    """A study uses the shared allocation, here a GPU one; its preflight gets the options that name it, the job also the trial limit."""
    named = ["--architecture", "uno", "--physics", "--part", "2", "--length-share", "1/4", "--train-dataset", "flow", "--drying-dataset", "dry"]
    result = _submit(harness, *_resources("gpu"), "--gres", "gpu:rtx6000ada:1", "optuna", "config.yaml", *named, "--n-trials", "2")
    assert result.returncode == 0, result.stderr
    assert _args(harness.preflight_capture)[2:] == ["src.experiments.cli.cli_config_preflight", "optuna", "/workspace/repo/config.yaml", *named]
    assert "--gres=gpu:rtx6000ada:1" in _args(harness.sbatch_capture)
    worker_result = _run_worker(harness, gpu=True)
    assert worker_result.returncode == 0, worker_result.stderr
    command = ["src.experiments.cli.cli_optuna", "/workspace/repo/config.yaml", *named, "--n-trials", "2", "--device", "cuda"]
    assert _args(harness.executor_capture) == ["--gpu", "python", "-m", *command]


def test_rate_test_submission_reads_its_config_like_train_and_runs_the_current_code(harness: _Harness) -> None:
    """The learning-rate test shares the preflight of a training but never runs in the tree of the config's existing runs."""
    request = ["rate-test", str(harness.repo / "config.yaml"), "--train-dataset", "synthetic_train"]
    harness.environment["PREFLIGHT_BOUND_TREE"] = _OTHER_TREE
    result = _submit(harness, *_resources("cpu"), *request)
    assert result.returncode == 0, result.stderr
    assert "(current code)" in result.stdout
    command = ["/workspace/repo/config.yaml", *request[2:]]
    assert _args(harness.preflight_capture)[2:] == ["src.experiments.cli.cli_config_preflight", "train", *command]
    assert _run_worker(harness, gpu=False).returncode == 0
    assert _args(harness.executor_capture)[2:] == ["src.experiments.cli.cli_rate_test", *command, "--device", "cpu"]

    harness.sbatch_capture.unlink()
    refused = _submit(harness, *_resources("cpu"), *request, "--seed", "2")
    assert (refused.returncode, harness.sbatch_capture.exists()) == (2, False)


@pytest.mark.parametrize(
    ("operation", "before", "options", "command"),
    [
        ("score", [], ["--role", "validation", "--reset-every", "4h", "--with-solver"], ["cli_score_runs", "--device", "cpu"]),
        ("rollout-variants", ["--run-dir"], ["--variant", "1:8,4,end=1"], ["cli_rollout_variants", "--device", "cpu", "--run-dir"]),
        ("chain-tempo", ["networks"], ["--flow-run", "STORAGE/flow", "--resource", "no/path"], ["cli_chain_tempo", "networks"]),
        ("heating-plans", ["plan"], ["--role", "confirmation", "--reserve", "solver=0.1"], ["cli_heating_plans", "plan", "--device", "cpu"]),
    ],
)
def test_a_submission_on_finished_runs_translates_their_folders_and_leaves_the_options_to_the_command(
    harness: _Harness, operation: str, before: list[str], options: list[str], command: list[str]
) -> None:
    """Finds a wrong command module, a device the command does not take, a run folder that keeps its host path and a value taken for one."""
    given = [option.replace("STORAGE", str(harness.storage)) for option in options]
    result = _submit(harness, *_resources("cpu"), operation, *before, str(harness.storage / "run one"), *given)
    assert result.returncode == 0, result.stderr
    assert _run_worker(harness, gpu=False).returncode == 0
    module, *first = command
    passed = [option.replace("STORAGE", "/workspace/storage") for option in options]
    assert _args(harness.executor_capture)[2:] == [f"src.experiments.cli.{module}", *first, "/workspace/storage/run one", *passed]


def test_artifact_submission_preserves_arguments_and_worker_dispatch(harness: _Harness) -> None:
    """Artifact selection and publication flags reach the existing Python CLI."""
    run_dir = harness.storage / "run with spaces"
    result = _submit(
        harness,
        *_resources("cpu"),
        "artifacts",
        "--run-dir",
        str(run_dir),
        "--run-dir",
        str(harness.storage / "second"),
        "--rebuild",
        "--airflow-run-dir",
        str(harness.storage / "steady run"),
    )
    assert result.returncode == 0, result.stderr
    worker_result = _run_worker(harness, gpu=False)
    assert worker_result.returncode == 0, worker_result.stderr
    assert _args(harness.executor_capture) == [
        "python",
        "-m",
        "src.experiments.cli.cli_build_artifacts",
        "--run-dir",
        "/workspace/storage/run with spaces",
        "--run-dir",
        "/workspace/storage/second",
        "--rebuild",
        "--airflow-run-dir",
        "/workspace/storage/steady run",
        "--device",
        "cpu",
    ]


@pytest.mark.parametrize(
    ("operation", "arguments"),
    [
        ("optuna", ["config.yaml", "--resume", "run"]),
        ("score", ["/workspace/storage/../runtime/run"]),
        ("score", []),
        ("score", ["--role", "validation", "/workspace/storage/run"]),  # its parser would take the run, but no check saw it
        ("chain-tempo", ["solver", "."]),
        ("rollout-variants", ["--run-dir=/workspace/storage/run", "--variant", "1"]),
        ("heating-plans", ["judge", "/workspace/storage/plans.json", "replays.yaml"]),  # reads files only and needs no job
        ("artifacts", ["--task", "steady_flow", "--device", "cuda"]),
        ("artifacts", ["--run-dir", "/workspace/storage/../runtime/run"]),
        ("artifacts", ["--rebuild"]),
        ("artifacts", ["--run-dir", "/workspace/storage/run", "--airflow-run-dir", "/workspace/runtime/steady"]),
        ("artifacts", ["--airflow-run-dir", "/workspace/storage/steady"]),  # a run locator, not a selection
    ],
)
def test_invalid_shared_ml_arguments_fail_before_submission(
    harness: _Harness,
    operation: str,
    arguments: list[str],
) -> None:
    """Wrong device and invalid durable-path arguments never reach Slurm."""
    result = _submit(harness, *_resources("cpu"), operation, *arguments)
    assert result.returncode != 0
    assert not harness.sbatch_capture.exists()


@pytest.mark.parametrize(
    "arguments",
    [
        [*_resources("cpu"), "--gres", "gpu:v100:1", "train", "config.yaml"],
        [*_resources("gpu"), "--gres", "gpu:0:1", "train", "config.yaml"],
        [*_resources("cpu"), "train", "--resume"],
        [*_resources("cpu"), "optuna", "config.yaml", "--n-trials", "0"],
    ],
)
def test_invalid_resource_or_launcher_arguments_fail_before_submission(harness: _Harness, arguments: list[str]) -> None:
    """Reject mismatched resources, malformed resume and an unusable trial count before any sbatch call."""
    result = _submit(harness, *arguments)

    assert result.returncode != 0
    assert not harness.sbatch_capture.exists()


def test_an_option_the_preflight_refuses_is_never_submitted(harness: _Harness) -> None:
    """The launcher hands every option it does not own to the preflight as written, whose refusal ends the launch."""
    harness.environment["PREFLIGHT_STATUS"] = "2"

    result = _submit(harness, *_resources("cpu"), "train", "config.yaml", "--unknown", "5e-1")

    assert result.returncode == 2
    assert _args(harness.preflight_capture)[-2:] == ["--unknown", "5e-1"]
    assert not harness.sbatch_capture.exists()


def _allocation(harness: _Harness) -> list[str]:
    """Return the resource arguments of the last submission, without the job name and paths."""
    prefixes = ("--partition=", "--cpus-per-task=", "--mem=", "--time=", "--gres=")
    return sorted(argument for argument in _args(harness.sbatch_capture) if argument.startswith(prefixes))


@pytest.mark.parametrize(
    ("arguments", "mode", "expected"),
    [
        (
            ["train", "config.yaml"],
            "gpu",
            ["--cpus-per-task=4", "--gres=gpu:rtx6000ada:1", "--mem=32G", "--partition=gpu", "--time=04:00:00"],
        ),
        (
            ["artifacts", "--task", "steady_flow"],
            "gpu",
            ["--cpus-per-task=4", "--gres=gpu:rtx6000ada:1", "--mem=32G", "--partition=gpu", "--time=02:00:00"],
        ),
        (["probe"], "cpu", ["--cpus-per-task=4", "--mem=16G", "--partition=standard", "--time=00:10:00"]),
        (
            ["--mode", "cpu", "--time", "01:00:00", "artifacts", "--task", "steady_flow"],
            "cpu",
            ["--cpus-per-task=4", "--mem=16G", "--partition=standard", "--time=01:00:00"],
        ),
    ],
)
def test_omitted_resource_options_take_the_operation_and_mode_defaults(
    harness: _Harness, arguments: list[str], mode: str, expected: list[str]
) -> None:
    """Every omitted resource option resolves to its default and an explicit one wins."""
    result = _submit(harness, *arguments)

    assert result.returncode == 0, result.stderr
    assert _allocation(harness) == expected
    assert _worker_arguments(harness)[0] == mode


def test_overlapping_roots_fail_before_submission(harness: _Harness) -> None:
    """Runtime logs cannot be placed inside source or durable storage."""
    harness.environment["RUNTIME_ROOT"] = str(harness.repo / "runtime")

    result = _submit(harness, *_resources("cpu"), "probe")

    assert result.returncode != 0
    assert "must not overlap" in result.stderr
    assert not harness.sbatch_capture.exists()


def test_storage_path_traversal_fails_before_submission(harness: _Harness) -> None:
    """Container paths cannot escape durable storage through parent segments."""
    result = _submit(
        harness,
        *_resources("cpu"),
        "train",
        "--resume",
        "/workspace/storage/../runtime/run",
    )

    assert result.returncode != 0
    assert not harness.sbatch_capture.exists()


@pytest.mark.parametrize("revision", ["", ".dot", "a/b", "x" * 65])
def test_revision_label_must_be_a_safe_name_before_submission(harness: _Harness, revision: str) -> None:
    """A revision becomes a directory suffix, so unsafe labels never reach Slurm."""
    result = _submit(harness, *_resources("cpu"), "train", "config.yaml", "--revision", revision)

    assert result.returncode != 0
    assert "--revision" in result.stderr
    assert not harness.sbatch_capture.exists()


def test_worker_refuses_a_saved_config_that_changed_after_submission(harness: _Harness) -> None:
    """A saved run config lies outside the frozen tree, so its bytes are compared with the submitted ones."""
    run_dir = harness.storage / "run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text("resolved: true\n", encoding="utf-8")
    assert _submit(harness, *_resources("cpu"), "train", "--resume", str(run_dir)).returncode == 0
    (run_dir / "config.yaml").write_text("resolved: false\n", encoding="utf-8")

    result = _run_worker(harness, gpu=False)

    assert result.returncode != 0
    assert "config changed after submission" in result.stderr
    assert not harness.executor_capture.exists()


def test_probe_uses_same_apptainer_executor_without_dataset_access(harness: _Harness) -> None:
    """Acceptance probes traverse the same worker and executor as training."""
    assert _submit(harness, *_resources("cpu"), "probe").returncode == 0
    result = _run_worker(harness, gpu=False)

    assert result.returncode == 0, result.stderr
    assert _args(harness.executor_capture) == ["python", "-m", "src.experiments.cli.cli_probe", "cpu"]
    header = result.stdout.splitlines()[:3]
    assert header[0].startswith("job 12345 | partition standard | gres none")
    assert "2 CPUs" in header[0]
    assert "4G" in header[0]
    assert "00:10:00" in header[0]
    assert _submitted_tree(harness).name in header[1]
    assert re.search(r"commit [0-9a-f]{12}$", header[1])
    assert "grainlegumes-pino-drying.sif" in header[2]
    assert re.search(r"sha256 [0-9a-f]{12}$", header[2])
    assert "/" not in header[2]
    assert not result.stdout.startswith(("Slurm job:", "SIF SHA256:"))


_OTHER_TREE = "aaaaaaaaaaaa-bbbbbbbbbbbb"


def _live_state(harness: _Harness) -> tuple[str, str]:
    """Return commit and source fingerprint of the live checkout the launcher freezes."""
    commit = subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector
        ["git", "-C", str(harness.repo), "rev-parse", "HEAD"],  # noqa: S607 -- Git resolved from PATH
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    fingerprint = subprocess.run(  # noqa: S603 -- test-owned interpreter and controlled argument vector
        [sys.executable, str(harness.repo / "scripts" / "source_fingerprint.py"), str(harness.repo)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return commit, fingerprint


def _train(harness: _Harness, *extra: str) -> subprocess.CompletedProcess[str]:
    """Submit one CPU training job of the fixture config."""
    return _submit(harness, *_resources("cpu"), "train", "config.yaml", *extra)


def test_new_unit_runs_from_a_frozen_tree_of_the_current_code(harness: _Harness) -> None:
    """A unit without history freezes the current checkout and submits the tree's worker."""
    result = _train(harness)

    assert result.returncode == 0, result.stderr
    commit, fingerprint = _live_state(harness)
    environment = _sbatch_environment(harness)
    tree = _submitted_tree(harness)
    assert tree == harness.trees / f"{commit[:12]}-{fingerprint[:12]}"
    assert environment["SOURCE_TREE_ID"] == tree.name
    assert environment["STORAGE_ROOT"] == str(harness.storage)
    assert environment["RUNTIME_ROOT"] == str(harness.runtime)
    assert "ML_SOURCE_TRANSITION" not in environment
    submission = _args(harness.sbatch_capture)
    assert f"--chdir={tree}" in submission
    assert str(tree / "scripts" / "slurm_ml_worker.sh") in submission
    assert _worker_arguments(harness)[2] == hashlib.sha256((tree / "config.yaml").read_bytes()).hexdigest()
    assert not (tree / ".git").exists()
    assert stat.S_IMODE(tree.stat().st_mode) & 0o222 == 0
    assert (harness.storage / "source_snapshots" / tree.name / "snapshot.json").is_file()
    assert f"Source tree: {tree.name} (current code)" in result.stdout


def test_container_repository_path_is_accepted_and_read_from_the_tree(harness: _Harness) -> None:
    """A config named by its container path resolves to the frozen tree, not the checkout, for the submitted digest."""
    result = _submit(harness, *_resources("cpu"), "train", "/workspace/repo/config.yaml")

    assert result.returncode == 0, result.stderr
    assert _worker_arguments(harness)[2] == hashlib.sha256((_submitted_tree(harness) / "config.yaml").read_bytes()).hexdigest()
    assert _args(harness.sbatch_capture)[-3:] == ["/workspace/repo/config.yaml", "--device", "cpu"]


def test_launcher_prunes_unused_old_trees_before_freezing(harness: _Harness) -> None:
    """Pruning removes a tree nobody used for a day and keeps the freshly frozen one."""
    stale = harness.trees / _OTHER_TREE
    stale.mkdir(parents=True)
    old = time.time() - 2 * 86400
    os.utime(stale, (old, old))

    assert _submit(harness, *_resources("cpu"), "probe").returncode == 0

    assert not stale.exists()
    assert _submitted_tree(harness).is_dir()


def test_existing_unit_continues_in_its_bound_tree_after_the_code_changed(harness: _Harness) -> None:
    """The bound tree is reused, or restored from its snapshot once pruned, and the authored config comes from it."""
    assert _train(harness).returncode == 0
    first_tree = _submitted_tree(harness)
    first_arguments = _worker_arguments(harness)
    original_config = (harness.repo / "config.yaml").read_bytes()
    (harness.repo / "new-source.py").write_text("changed = True\n", encoding="utf-8")
    (harness.repo / "config.yaml").write_text("task: steady_flow\nchanged: true\n", encoding="utf-8")
    harness.environment["PREFLIGHT_BOUND_TREE"] = first_tree.name

    reused = _train(harness)

    assert reused.returncode == 0, reused.stderr
    assert _submitted_tree(harness) == first_tree
    assert "ML_SOURCE_TRANSITION" not in _sbatch_environment(harness)
    assert f"Source tree: {first_tree.name} (bound to the unit)" in reused.stdout
    assert _worker_arguments(harness) == first_arguments
    assert hashlib.sha256(original_config).hexdigest() == _worker_arguments(harness)[2]
    assert not (first_tree / "new-source.py").exists()

    _unfreeze(harness.trees)
    shutil.rmtree(first_tree)
    restored = _train(harness)

    assert restored.returncode == 0, restored.stderr
    assert _submitted_tree(harness) == first_tree
    assert (first_tree / "config.yaml").read_bytes() == original_config
    assert not (first_tree / "new-source.py").exists()
    assert _worker_arguments(harness) == first_arguments


def test_bound_tree_without_snapshot_fails_before_submission(harness: _Harness) -> None:
    """A unit whose recorded tree cannot be restored never silently runs other code."""
    harness.environment["PREFLIGHT_BOUND_TREE"] = _OTHER_TREE

    result = _train(harness)

    assert result.returncode == 1
    assert f"Cannot restore the source tree {_OTHER_TREE}" in result.stderr
    assert not harness.sbatch_capture.exists()


def test_continue_with_current_code_switches_the_tree_and_marks_the_transition(harness: _Harness) -> None:
    """The flag moves a bound unit, here a study, to the current code; the marker reaches the job and its provenance."""
    study = (*_resources("cpu"), "optuna", "config.yaml")
    assert _submit(harness, *study).returncode == 0
    first_tree = _submitted_tree(harness)
    (harness.repo / "new-source.py").write_text("changed = True\n", encoding="utf-8")
    harness.environment["PREFLIGHT_BOUND_TREE"] = first_tree.name

    result = _submit(harness, *study, "--continue-with-current-code")

    assert result.returncode == 0, result.stderr
    tree = _submitted_tree(harness)
    assert tree != first_tree
    assert (tree / "new-source.py").is_file()
    assert _sbatch_environment(harness)["ML_SOURCE_TRANSITION"] == "explicit"
    assert f"explicit transition from {first_tree.name}" in result.stdout
    assert "--continue-with-current-code" not in _args(harness.sbatch_capture)
    assert "--continue-with-current-code" not in _args(harness.preflight_capture)
    worker_result = _run_worker(harness, gpu=False)
    assert worker_result.returncode == 0, worker_result.stderr
    provenance = json.loads(harness.provenance_capture.read_text(encoding="utf-8"))
    assert provenance["source_transition"] == "explicit"
    assert provenance["source_commit"] == _live_state(harness)[0]
    assert worker_result.stdout.splitlines()[1].endswith("| continued with current code")
    assert _git_calls(harness) == ""


@pytest.mark.parametrize("bound", ["new-unit", "unchanged-code"])
def test_continue_with_current_code_is_not_a_transition_without_a_different_bound_tree(harness: _Harness, bound: str) -> None:
    """A new unit, or a unit already in the current tree, records no transition."""
    if bound == "unchanged-code":
        assert _train(harness).returncode == 0
        harness.environment["PREFLIGHT_BOUND_TREE"] = _submitted_tree(harness).name
    result = _train(harness, "--continue-with-current-code")

    assert result.returncode == 0, result.stderr
    assert "ML_SOURCE_TRANSITION" not in _sbatch_environment(harness)
    assert "explicit transition" not in result.stdout
    worker_result = _run_worker(harness, gpu=False)
    assert worker_result.returncode == 0, worker_result.stderr
    assert json.loads(harness.provenance_capture.read_text(encoding="utf-8"))["source_transition"] == "none"


def test_ambient_transition_marker_never_reaches_a_job(harness: _Harness) -> None:
    """Only the launcher's own decision sets the marker, never the login environment."""
    harness.environment["ML_SOURCE_TRANSITION"] = "explicit"

    assert _train(harness).returncode == 0

    assert "ML_SOURCE_TRANSITION" not in _sbatch_environment(harness)


def test_artifacts_and_probe_always_run_the_current_code(harness: _Harness) -> None:
    """A downstream execution is new work and never inherits a bound tree."""
    assert _submit(harness, *_resources("cpu"), "probe").returncode == 0
    first_tree = _submitted_tree(harness)
    (harness.repo / "new-source.py").write_text("changed = True\n", encoding="utf-8")
    harness.environment["PREFLIGHT_BOUND_TREE"] = first_tree.name

    assert _submit(harness, *_resources("cpu"), "artifacts", "--run-dir", str(harness.storage / "run")).returncode == 0

    assert _submitted_tree(harness) != first_tree
    assert "ML_SOURCE_TRANSITION" not in _sbatch_environment(harness)


def test_continue_with_current_code_is_rejected_where_no_unit_continues(harness: _Harness) -> None:
    """Downstream operations have no bound unit to switch."""
    result = _submit(harness, *_resources("cpu"), "artifacts", "--task", "steady_flow", "--continue-with-current-code")

    assert result.returncode == 2
    assert "applies only to train and optuna" in result.stderr
    assert not harness.sbatch_capture.exists()


@pytest.mark.parametrize(
    ("variable", "value", "message"),
    [
        ("PREFLIGHT_BOUND_TREE", "not-a-tree", "invalid source tree"),
        ("PREFLIGHT_EXTRA", "\textra", "invalid summary"),
    ],
)
def test_preflight_summary_must_end_in_exactly_one_valid_tree_field(harness: _Harness, variable: str, value: str, message: str) -> None:
    """The launcher parses the five-field preflight summary strictly."""
    harness.environment[variable] = value

    result = _train(harness)

    assert result.returncode == 1
    assert message in result.stderr
    assert not harness.sbatch_capture.exists()


def test_worker_rejects_a_tampered_tree(harness: _Harness) -> None:
    """A queued job must run the exact frozen bytes."""
    assert _train(harness).returncode == 0
    tampered(_submitted_tree(harness), "config.yaml")

    result = _run_worker(harness, gpu=False)

    assert result.returncode != 0
    assert "failed verification against its snapshot" in result.stderr
    assert not harness.executor_capture.exists()


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"SOURCE_TREE_ID": "cccccccccccc-dddddddddddd"}, id="tree-id"),
        pytest.param({"STORAGE_ROOT": ""}, id="unset-storage"),
        pytest.param({"ML_SOURCE_TRANSITION": "implicit"}, id="transition"),
    ],
)
def test_worker_requires_explicit_tree_roots_and_a_known_transition(harness: _Harness, override: dict[str, str]) -> None:
    """A tree never infers its roots, and its identity must agree with its location."""
    assert _train(harness).returncode == 0

    result = _run_worker(harness, gpu=False, environment_override=override)

    assert result.returncode != 0
    assert not harness.executor_capture.exists()


def test_worker_rejects_the_live_checkout_as_project_root(harness: _Harness) -> None:
    """Only RUNTIME_ROOT/sources/<tree id> is an admissible repository for a job."""
    assert _train(harness).returncode == 0

    result = _run_worker(harness, gpu=False, environment_override={"PROJECT_ROOT": str(harness.repo)})

    assert result.returncode != 0
    assert "must be the source tree" in result.stderr
    assert not harness.executor_capture.exists()


def test_job_log_names_are_defined_once_appended_to_and_reach_the_executor(harness: _Harness) -> None:
    """The sbatch log templates, the append mode and the job's own log paths all come from one definition."""
    assert _train(harness).returncode == 0
    stdout_template = f"{harness.runtime}/logs/ml/train-%j.out"
    stderr_template = f"{harness.runtime}/logs/ml/train-%j.err"
    arguments = _args(harness.sbatch_capture)
    assert {f"--output={stdout_template}", f"--error={stderr_template}", "--open-mode=append"} <= set(arguments)

    worker_result = _run_worker(harness, gpu=False)

    assert worker_result.returncode == 0, worker_result.stderr
    assert harness.job_log_capture.read_text(encoding="utf-8").split("\n") == [
        f"{harness.runtime}/logs/ml/train-12345.out",
        f"{harness.runtime}/logs/ml/train-12345.err",
    ]


@pytest.fixture
def executor_roots(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Provide storage, runtime and an inert apptainer for the real executor script."""
    storage = tmp_path / "storage"
    runtime = tmp_path / "runtime"
    storage.mkdir()
    (runtime / "containers").mkdir(parents=True)
    (runtime / "containers" / "grainlegumes-pino-drying.sif").write_bytes(b"test image")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    apptainer = bin_dir / "apptainer"
    apptainer.write_text('#!/usr/bin/env bash\nprintf \'%s\\0\' "$@" > "${APPTAINER_CAPTURE}"\n', encoding="utf-8")
    apptainer.chmod(0o755)
    return storage, runtime, bin_dir


_FROZEN_TREE = "0123456789ab-fedcba987654"


def _run_executor(
    tmp_path: Path, roots: tuple[Path, Path, Path], *arguments: str, project_root: Path | None = None, **environment: str
) -> subprocess.CompletedProcess[str]:
    """Run the real executor from a frozen tree, or ``project_root``, outside any allocation unless ``environment`` names one."""
    storage, runtime, bin_dir = roots
    project_root = project_root or runtime / "sources" / _FROZEN_TREE
    project_root.mkdir(parents=True, exist_ok=True)
    return subprocess.run(  # noqa: S603 -- test-owned executable and controlled argument vector; no shell interpolation
        [str(Path(__file__).resolve().parents[2] / "scripts" / "apptainer_exec.sh"), *arguments, "python", "-V"],
        env={
            **{key: value for key, value in os.environ.items() if key not in {"JOB_LOG_FILES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS"}},
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "PROJECT_ROOT": str(project_root),
            "STORAGE_ROOT": str(storage),
            "RUNTIME_ROOT": str(runtime),
            "APPTAINER_CAPTURE": str(tmp_path / "apptainer.args"),
            **environment,
        },
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("relative_root", "admitted"),
    [
        (f"runtime/sources/{_FROZEN_TREE}", True),
        ("runtime/sources/current", False),
        (f"runtime/sources/{_FROZEN_TREE}/scripts", False),
        (f"runtime/other/{_FROZEN_TREE}", False),
        (f"storage/sources/{_FROZEN_TREE}", False),
    ],
)
def test_apptainer_executor_admits_only_a_frozen_tree_below_the_runtime_sources(
    tmp_path: Path, executor_roots: tuple[Path, Path, Path], relative_root: str, admitted: bool
) -> None:
    """The repository may overlap the runtime root only as RUNTIME_ROOT/sources/<commit12>-<fingerprint12>."""
    project_root = tmp_path / relative_root
    capture = tmp_path / "apptainer.args"

    result = _run_executor(tmp_path, executor_roots, project_root=project_root, SOURCE_TREE_ID=_FROZEN_TREE)

    if not admitted:
        assert result.returncode == 1
        assert "must not overlap" in result.stderr
        assert not capture.exists()
        return
    assert result.returncode == 0, result.stderr
    arguments = _args(capture)
    assert f"{project_root}:/workspace/repo:ro" in arguments
    assert "PROJECT_ROOT=/workspace/repo" in arguments
    assert "STORAGE_ROOT=/workspace/storage" in arguments
    assert "RUNTIME_ROOT=/workspace/runtime" in arguments
    assert not any("SOURCE_TREE_ID" in argument for argument in arguments)


def test_apptainer_executor_refuses_gpu_mode_without_a_gpu_allocation(tmp_path: Path, executor_roots: tuple[Path, Path, Path]) -> None:
    """A GPU job whose allocation holds no GPU ends before the container starts."""
    result = _run_executor(tmp_path, executor_roots, "--gpu", SLURM_JOB_ID="999", CUDA_VISIBLE_DEVICES="0")

    assert result.returncode == 1
    assert "requires a Slurm GPU allocation" in result.stderr
    assert not (tmp_path / "apptainer.args").exists()


@pytest.mark.parametrize("container_status", [0, 3])
def test_apptainer_executor_keeps_temporary_files_on_node_scratch_and_removes_them(
    tmp_path: Path, executor_roots: tuple[Path, Path, Path], container_status: int
) -> None:
    """Container temporaries go to a private node-scratch directory that is gone after exit, whatever the status; no job logs, no warning."""
    _storage, runtime, bin_dir = executor_roots
    (bin_dir / "apptainer").write_text(
        f'#!/usr/bin/env bash\nprintf \'%s\\0\' "$@" > "${{APPTAINER_CAPTURE}}"\nexit {container_status}\n', encoding="utf-8"
    )
    node_scratch = tmp_path / "node-scratch"
    node_scratch.mkdir()

    result = _run_executor(tmp_path, executor_roots, TMPDIR=str(node_scratch))

    assert (result.returncode, result.stderr) == (container_status, "")
    arguments = _args(tmp_path / "apptainer.args")
    binds = [argument for argument in arguments if argument.endswith(":/workspace/tmp:rw")]
    assert len(binds) == 1
    assert Path(binds[0].removesuffix(":/workspace/tmp:rw")).parent == node_scratch
    assert "TMPDIR=/workspace/tmp" in arguments
    assert not any(argument.startswith("HOME=") for argument in arguments)
    assert not tuple(node_scratch.iterdir())
    assert not (runtime / "apptainer" / "tmp").exists()


@pytest.mark.parametrize("queue_readable", [True, False])
def test_apptainer_executor_removes_scratch_left_by_ended_jobs_only(
    tmp_path: Path, executor_roots: tuple[Path, Path, Path], queue_readable: bool
) -> None:
    """Scratch of a killed job goes once it is an hour old and its job left the queue; nothing goes when the queue is unreadable."""
    squeue = executor_roots[2] / "squeue"
    squeue.write_text("#!/usr/bin/env bash\nprintf '111\\n'\n" if queue_readable else "#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    squeue.chmod(0o755)
    node_scratch = tmp_path / "node-scratch"
    node_scratch.mkdir()
    an_hour_and_more = time.time() - 7200
    leftovers = {name: node_scratch / name for name in ("vp2-apptainer.222.a", "vp2-apptainer.111.b", "vp2-apptainer.333.c", "vp2-apptainer.local.d")}
    for name, path in leftovers.items():
        path.mkdir()
        if name != "vp2-apptainer.333.c":
            os.utime(path, (an_hour_and_more, an_hour_and_more))

    result = _run_executor(tmp_path, executor_roots, TMPDIR=str(node_scratch), SLURM_JOB_ID="999")

    assert result.returncode == 0, result.stderr
    removed = {"vp2-apptainer.222.a"} if queue_readable else set()
    assert {path.name for path in node_scratch.iterdir()} == set(leftovers) - removed


def _make_job_logs(runtime: Path) -> tuple[Path, Path]:
    """Create the stdout and stderr logs of one finished test job below the runtime root."""
    logs = runtime / "logs" / "ml"
    logs.mkdir(parents=True)
    paths = (logs / "train-77.out", logs / "train-77.err")
    for path in paths:
        path.write_text(path.name, encoding="utf-8")
    return paths


def _run_executor_after_job(
    tmp_path: Path, roots: tuple[Path, Path, Path], *, owners: list[str], job_logs: list[Path]
) -> subprocess.CompletedProcess[str]:
    """Run the real executor around a fake container that records ``owners`` as job log owners and exits with status 3."""
    (roots[2] / "apptainer").write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\0\' "$@" > "${APPTAINER_CAPTURE}"\n'
        'for argument in "$@"; do\n'
        '  [[ "${argument}" == *:/workspace/tmp:rw ]] && scratch="${argument%:/workspace/tmp:rw}"\n'
        "done\n"
        'printf \'%s\\n\' "${APPTAINER_OWNERS}" > "${scratch}/job-log-owners"\n'
        "exit 3\n",
        encoding="utf-8",
    )
    node_scratch = tmp_path / "node-scratch"
    node_scratch.mkdir()
    logs = "\n".join(str(path) for path in job_logs)
    return _run_executor(tmp_path, roots, TMPDIR=str(node_scratch), APPTAINER_OWNERS="\n".join(owners), JOB_LOG_FILES=logs)


def _warnings(result: subprocess.CompletedProcess[str], tmp_path: Path) -> list[str]:
    """Return the executor's warnings and require that the container status and the scratch cleanup survived them."""
    assert result.returncode == 3, result.stderr
    assert not tuple((tmp_path / "node-scratch").iterdir())
    assert all(line.startswith("Warning: ") for line in result.stderr.splitlines())
    return result.stderr.splitlines()


def test_apptainer_executor_links_the_recorded_job_logs_once_and_keeps_the_container_status(
    tmp_path: Path, executor_roots: tuple[Path, Path, Path]
) -> None:
    """Each recorded folder gets both logs as the same files; an earlier attempt's link, an empty log and a vanished one are silent."""
    storage, runtime, _ = executor_roots
    stdout_log, stderr_log = _make_job_logs(runtime)
    empty_log = runtime / "logs" / "ml" / "train-77.empty"
    empty_log.touch()
    first, second = storage / "runs" / "one", storage / "runs" / "two"
    for owner in (first, second):
        owner.mkdir(parents=True)
    (first / "logs").mkdir()
    (first / "logs" / stderr_log.name).hardlink_to(stderr_log)

    result = _run_executor_after_job(
        tmp_path,
        executor_roots,
        owners=["/workspace/storage/runs/one", "/workspace/storage/runs/two", "/workspace/storage/runs/one"],
        job_logs=[stdout_log, stderr_log, empty_log, empty_log.with_suffix(".missing")],
    )

    assert _warnings(result, tmp_path) == []
    for owner in (first, second):
        assert sorted(path.name for path in (owner / "logs").iterdir()) == ["train-77.err", "train-77.out"]
        assert all((owner / "logs" / log.name).samefile(log) for log in (stdout_log, stderr_log))
    assert "JOB_LOG_OWNERS_FILE=/workspace/tmp/job-log-owners" in _args(tmp_path / "apptainer.args")


def test_apptainer_executor_leaves_a_different_file_at_the_link_target_alone(tmp_path: Path, executor_roots: tuple[Path, Path, Path]) -> None:
    """A foreign file keeps its place and bytes with one warning; the job's other log is still linked."""
    storage, runtime, _ = executor_roots
    stdout_log, stderr_log = _make_job_logs(runtime)
    (storage / "run" / "logs").mkdir(parents=True)
    foreign = storage / "run" / "logs" / stdout_log.name
    foreign.write_text("not the job log", encoding="utf-8")

    result = _run_executor_after_job(tmp_path, executor_roots, owners=["/workspace/storage/run"], job_logs=[stdout_log, stderr_log])

    assert len(_warnings(result, tmp_path)) == 1
    assert foreign.read_text(encoding="utf-8") == "not the job log"
    assert (foreign.parent / stderr_log.name).samefile(stderr_log)
