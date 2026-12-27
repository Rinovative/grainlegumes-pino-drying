#!/bin/bash -l
set -Eeuo pipefail

if (( $# < 2 )); then
  printf 'Usage: %s SOURCE_TREE cli|campaign-case|node-worker [ARGS...]\n' "$0" >&2
  exit 2
fi

REPOSITORY_ROOT="$1"
MODE="$2"
shift 2
PREREQUISITE_HELPER="${REPOSITORY_ROOT}/scripts/generation_prerequisites.sh"
PYTHON_MODULE=src.generation.cli.cli_generation

if [[ ! -f "${PREREQUISITE_HELPER}" ]]; then
  printf 'Generation node prerequisite helper is missing.\n' >&2
  exit 1
fi
# shellcheck source=generation_prerequisites.sh
source "${PREREQUISITE_HELPER}"

# A Slurm job verifies its frozen source tree once, before importing any project Python. A case step runs inside a node job
# that did so: it checks only its roots and repeats the environment checks silently; a failing check still ends the step.
case "${MODE}" in
  campaign-case)
    GENERATION_PREFLIGHT_QUIET=1
    generation_validate_worker_roots "${REPOSITORY_ROOT}"
    ;;
  cli) generation_validate_worker_repository "${REPOSITORY_ROOT}" "${GENERATION_GIT_COMMIT:-}" >&2 ;;
  *) generation_validate_worker_repository "${REPOSITORY_ROOT}" "${GENERATION_GIT_COMMIT:-}" ;;
esac

if [[ ! "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ \
  || ! "${SLURM_CPUS_PER_TASK:-}" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Generation node requires a Slurm CPU allocation.\n' >&2
  exit 2
fi

cd "${REPOSITORY_ROOT}"

# A long case needs tens of GB while it runs, more than a node's /tmp holds; its scratch lives on the project filesystem.
SCRATCH_PARENT="${RUNTIME_ROOT}/work"
JOB_SCRATCH="${SCRATCH_PARENT}/vp2-generation-${SLURM_JOB_ID}"

run_python() {
  "${GENERATION_NATIVE_VENV}/bin/python" -m "${PYTHON_MODULE}" "$@"
}

validate_case_environment() {
  local variable_name value
  for variable_name in GENERATION_COMSOL_MODULE \
    GENERATION_PYTHON_EXECUTABLE GENERATION_COMSOL_EXECUTABLE; do
    value="${!variable_name:-}"
    if [[ -z "${value}" || "${value}" == *$'\n'* || "${value}" == *$'\r'* ]]; then
      printf '%s must be supplied by the resolved execution plan.\n' "${variable_name}" >&2
      return 2
    fi
  done
  generation_require_command "CPU compute-node" module "compute bootstrap"
  if ! module load "${GENERATION_COMSOL_MODULE}"; then
    generation_prerequisite_failed \
      "CPU compute-node" "COMSOL module ${GENERATION_COMSOL_MODULE}" "compute"
  fi
  generation_require_command \
    "CPU compute-node" "${GENERATION_PYTHON_EXECUTABLE}" "case materialization and HDF5 admission"
  generation_run_check \
    "CPU compute-node" "python-version:${GENERATION_PYTHON_EXECUTABLE}" "compute" \
    "${GENERATION_PYTHON_EXECUTABLE}" --version
  generation_require_command "CPU compute-node" "${GENERATION_COMSOL_EXECUTABLE}" "compute"
  generation_run_check \
    "CPU compute-node" "comsol-version:${GENERATION_COMSOL_EXECUTABLE}" "compute" \
    generation_comsol_version "${GENERATION_COMSOL_EXECUTABLE}"
  generation_run_check \
    "CPU compute-node" "Generation-venv-imports" "case materialization and HDF5 conversion/admission" \
    "${GENERATION_NATIVE_VENV}/bin/python" -c "import h5py, numpy, scipy, yaml; import ${PYTHON_MODULE}"
}

# A killed job (time limit, OOM, KILL) leaves its scratch. Remove this user's scratch folders of jobs that left the queue.
# The folders are listed before the cluster-wide queue is read, so a folder of a running job always finds its job there.
sweep_dead_job_scratch() {
  local active folder
  local -a folders=("${SCRATCH_PARENT}"/vp2-generation-*)
  # Every partition and job state, without inherited SQUEUE_* filters: a suspended or filtered job still owns its folder.
  active="$(unset -v "${!SQUEUE_@}"; squeue --all -t all -h -u "$(id -un)" -o %A 2>/dev/null)" || active=""
  active=$'\n'"${active}"$'\n'
  if [[ "${active}" != *$'\n'"${SLURM_JOB_ID}"$'\n'* ]]; then
    printf 'Stale scratch sweep skipped: the Slurm queue does not list this job.\n' >&2
    return 0
  fi
  for folder in "${folders[@]}"; do
    if [[ "${folder##*/}" =~ ^vp2-generation-([0-9]+)$ && -d "${folder}" && ! -L "${folder}" && -O "${folder}" \
      && "${active}" != *$'\n'"${BASH_REMATCH[1]}"$'\n'* ]]; then
      if rm -rf -- "${folder}"; then
        printf 'Removed scratch of finished job %s: %s\n' "${folder##*-}" "${folder}" >&2
      else
        printf 'Could not remove scratch of finished job %s: %s\n' "${folder##*-}" "${folder}" >&2
      fi
    fi
  done
}

# Everything this script deletes lies directly below SCRATCH_PARENT, so its place is checked once, before the first deletion.
prepare_job_scratch() {
  local canonical
  canonical="$(realpath -m -- "${SCRATCH_PARENT}")/"
  if [[ "${canonical}" == "${STORAGE_ROOT%/}"/* || "${canonical}" == "${REPOSITORY_ROOT%/}"/* ]] \
    || ! mkdir -p -- "${JOB_SCRATCH}"; then
    generation_prerequisite_missing "CPU compute-node" \
      "writable scratch parent outside STORAGE_ROOT and the source tree: ${SCRATCH_PARENT}" "compute"
    return 1
  fi
  sweep_dead_job_scratch
}

CASE_RUN_ID=""
CASE_COMMAND=()
CHILD_PID=""
INTERRUPTION_SIGNAL=""

handle_case_signal() {
  INTERRUPTION_SIGNAL="$1"
  if [[ -n "${CHILD_PID}" ]]; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
  fi
}

on_case_exit() {
  local status="$?"
  trap - EXIT
  # The receipt must finish: from here INT and TERM are ignored, and its Python child inherits the ignored dispositions, so a
  # signal that Slurm sends to every process of the step does not stop it. Slurm's KILL after KillWait still bounds this handler.
  trap '' INT TERM
  set +e
  # A recorded interruption sets the status of every exit path, also of a command that failed after the signal.
  if [[ -n "${INTERRUPTION_SIGNAL}" ]]; then
    status="$(( 128 + $(kill -l "${INTERRUPTION_SIGNAL}") ))"
  fi
  if [[ -n "${INTERRUPTION_SIGNAL}" ]]; then
    run_python record-worker-interruption "${CASE_RUN_ID}" \
      --signal "${INTERRUPTION_SIGNAL}" --exit-code "${status}" \
      --storage-root "${STORAGE_ROOT}" \
      || printf 'Could not persist worker interruption receipt.\n' >&2
  fi
  exit "${status}"
}

run_case_worker() {
  local worker_status=0
  validate_case_environment
  # From here a TERM or INT only records the interruption, and every exit runs the handler.
  trap 'handle_case_signal INT' INT
  trap 'handle_case_signal TERM' TERM
  trap on_case_exit EXIT
  # A signal that arrived before the launch ends the step here, and the case worker never starts.
  if [[ -z "${INTERRUPTION_SIGNAL}" ]]; then
    # Python starts directly in the background (not through run_python): a backgrounded shell function is a subshell,
    # and the trap's TERM would stop that subshell while the case worker kept running without its orderly stop.
    # The worker creates the case's one scratch directory below the job's folder and removes it.
    "${GENERATION_NATIVE_VENV}/bin/python" "${CASE_COMMAND[@]}" --storage-root "${STORAGE_ROOT}" --work-root "${JOB_SCRATCH}" &
    CHILD_PID="$!"
    # A signal between the check above and the PID capture found no worker to forward to.
    if [[ -n "${INTERRUPTION_SIGNAL}" ]]; then
      kill -TERM "${CHILD_PID}" 2>/dev/null || true
    fi
    set +e
    # A trapped signal ends wait early with a status above 128 while the worker still runs; the step waits for its real exit.
    while :; do
      wait "${CHILD_PID}"
      worker_status="$?"
      if ! kill -0 "${CHILD_PID}" 2>/dev/null; then
        break
      fi
    done
    set -e
    CHILD_PID=""
  fi
  exit "${worker_status}"
}

NODE_DIRECTORY=""
NODE_CORES=""
NODE_CHILD_PID=""

handle_node_signal() {
  if [[ -n "${NODE_CHILD_PID}" ]]; then
    kill -"$1" "${NODE_CHILD_PID}" 2>/dev/null || true
  fi
}

# The worker runs in the foreground of this batch script; Slurm's B: signal and scancel reach only this shell, so the
# trap hands TERM and INT on to the Python worker, which stops launching and forwards TERM to its running steps.
run_node_worker_mode() {
  local worker_status=0
  # The one preflight report of this node job. A subshell keeps the loaded COMSOL module out of the worker, and a failing
  # check does not stop the worker: each case step repeats the checks and fails on its own.
  ( validate_case_environment && prepare_job_scratch ) \
    || printf 'Node job preflight: a check failed (see above); each case step repeats it and fails on its own.\n' >&2
  trap 'handle_node_signal TERM' TERM
  trap 'handle_node_signal INT' INT
  # Not run_python: a backgrounded shell function runs in a subshell, and a TERM aimed at that subshell never reaches Python.
  "${GENERATION_NATIVE_VENV}/bin/python" -m "${PYTHON_MODULE}" run-node-worker "${NODE_DIRECTORY}" --cores "${NODE_CORES}" &
  NODE_CHILD_PID="$!"
  set +e
  while :; do
    wait "${NODE_CHILD_PID}"
    worker_status="$?"
    # A trapped signal ends wait early with a status above 128 while the worker still runs; wait again for its own status.
    if ! kill -0 "${NODE_CHILD_PID}" 2>/dev/null; then
      break
    fi
  done
  NODE_CHILD_PID=""
  trap - TERM INT
  # Its steps removed their own scratch; what a killed step left stays for the sweep of a later node job.
  rmdir -- "${JOB_SCRATCH}" 2>/dev/null
  exit "${worker_status}"
}

case "${MODE}" in
  cli)
    if (( $# < 1 )); then
      printf 'Generation Python mode requires a CLI command.\n' >&2
      exit 2
    fi
    run_python "$@"
    ;;
  campaign-case)
    if (( $# != 4 )); then
      printf 'Usage: %s SOURCE_TREE campaign-case CAMPAIGN_RUN_ID BATCH_NAME CASE_INDEX CORES_PER_CASE\n' "$0" >&2
      exit 2
    fi
    CASE_RUN_ID="$1"
    BATCH_NAME="$2"
    CASE_INDEX="$3"
    CORES_PER_CASE="$4"
    if [[ ! "${CASE_RUN_ID}" =~ ^source~[a-z0-9]+(_[a-z0-9]+)*~[a-z0-9]+([-_+][a-z0-9]+)*(__[a-z0-9]+([-_+][a-z0-9]+)*)*$ ]]; then
      printf 'Campaign case identity or Slurm allocation is inconsistent.\n' >&2
      exit 2
    fi
    if [[ "${GENERATION_CAMPAIGN_RUN_ID:-}" != "${CASE_RUN_ID}" \
      || ! "${BATCH_NAME}" =~ ^[A-Za-z0-9._-]+$ \
      || ! "${CASE_INDEX}" =~ ^[1-9][0-9]*$ \
      || ! "${CORES_PER_CASE}" =~ ^[1-9][0-9]*$ \
      || ! "${GENERATION_ATTEMPT_INDEX:-}" =~ ^[1-9][0-9]*$ \
      || "${SLURM_CPUS_PER_TASK}" -ne "${CORES_PER_CASE}" \
      || -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
      printf 'Campaign case identity or Slurm allocation is inconsistent.\n' >&2
      exit 2
    fi
    printf -v CASE_ID 'case_%04d' "${CASE_INDEX}"
    CASE_NODE="${SLURMD_NODENAME:-${HOSTNAME:-unavailable}}"
    CASE_STARTED_AT="$(date +%Y-%m-%dT%H:%M:%S%:z 2>/dev/null || printf unavailable)"
    printf 'CASE START campaign_run_id=%s batch=%s case=%s case_index=%s job=%s step=%s dispatch=%s node=%s cores=%s started_at=%s\n' \
      "${CASE_RUN_ID}" "${BATCH_NAME}" "${CASE_ID}" "${CASE_INDEX}" \
      "${SLURM_JOB_ID}" "${SLURM_STEP_ID:-unavailable}" "${GENERATION_DISPATCH_KEY:-unavailable}" "${CASE_NODE}" "${CORES_PER_CASE}" "${CASE_STARTED_AT}"
    CASE_COMMAND=(-m "${PYTHON_MODULE}" run-campaign-case "${CASE_RUN_ID}" "${BATCH_NAME}" "${CASE_INDEX}")
    run_case_worker
    ;;
  node-worker)
    if (( $# != 2 )); then
      printf 'Usage: %s SOURCE_TREE node-worker NODE_DIRECTORY CORES\n' "$0" >&2
      exit 2
    fi
    NODE_DIRECTORY="$1"
    NODE_CORES="$2"
    if [[ "${NODE_DIRECTORY}" != /* \
      || "${NODE_DIRECTORY}" == *$'\n'* || "${NODE_DIRECTORY}" == *$'\r'* \
      || -L "${NODE_DIRECTORY}" || ! -d "${NODE_DIRECTORY}/tickets" \
      || ! "${NODE_CORES}" =~ ^[1-9][0-9]*$ \
      || "${SLURM_CPUS_PER_TASK}" -ne "${NODE_CORES}" \
      || -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
      printf 'Node worker directory or Slurm allocation is inconsistent.\n' >&2
      exit 2
    fi
    run_node_worker_mode
    ;;
  *)
    printf 'Unsupported Generation node mode: %s\n' "${MODE}" >&2
    exit 2
    ;;
esac
