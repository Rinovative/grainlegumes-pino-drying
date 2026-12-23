#!/bin/bash -l
set -Eeuo pipefail

if (( $# < 2 )); then
  printf 'Usage: %s SOURCE_TREE cli|campaign-case|field-test-step|node-worker [ARGS...]\n' "$0" >&2
  exit 2
fi

REPOSITORY_ROOT="$1"
MODE="$2"
shift 2
PREREQUISITE_HELPER="${REPOSITORY_ROOT}/scripts/generation_prerequisites.sh"
PYTHON_MODULE=src.generation.cli.cli_generation

if [[ ! -f "${PREREQUISITE_HELPER}" || -L "${PREREQUISITE_HELPER}" || ! -r "${PREREQUISITE_HELPER}" ]]; then
  printf 'Generation node prerequisite helper is missing or unsafe.\n' >&2
  exit 1
fi

# A case step repeats the checks that the node worker reported once at node start: its passing checks stay silent,
# a failing check is still reported on stderr and ends the step.
if [[ "${MODE}" == campaign-case || "${MODE}" == field-test-step ]]; then
  export GENERATION_PREFLIGHT_QUIET=1
fi

# Admit the frozen source tree, its roots, and the native venv before importing any project Python.
if [[ "${MODE}" == cli ]]; then
  /bin/bash "${PREREQUISITE_HELPER}" validate-worker-repository \
    "${REPOSITORY_ROOT}" "${GENERATION_GIT_COMMIT:-}" "${BASH_SOURCE[0]}" >&2
else
  /bin/bash "${PREREQUISITE_HELPER}" validate-worker-repository \
    "${REPOSITORY_ROOT}" "${GENERATION_GIT_COMMIT:-}" "${BASH_SOURCE[0]}"
fi
# shellcheck source=generation_prerequisites.sh
source "${PREREQUISITE_HELPER}"

if [[ ! "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ \
  || ! "${SLURM_CPUS_PER_TASK:-}" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Generation node requires a Slurm CPU allocation.\n' >&2
  exit 2
fi

cd "${REPOSITORY_ROOT}"

run_python() {
  "${GENERATION_NATIVE_VENV}/bin/python" -m "${PYTHON_MODULE}" "$@"
}

validate_source_after_python() {
  local status="$1"
  if ! GENERATION_PREFLIGHT_QUIET=1 /bin/bash "${PREREQUISITE_HELPER}" validate-worker-repository \
    "${REPOSITORY_ROOT}" "${GENERATION_GIT_COMMIT}" "${BASH_SOURCE[0]}" >&2; then
    if (( status == 0 )); then
      status=1
    fi
  fi
  return "${status}"
}

run_python_mode() {
  local status=0
  if (( $# < 1 )); then
    printf 'Generation Python mode requires a CLI command.\n' >&2
    return 2
  fi
  run_python "$@" || status=$?
  validate_source_after_python "${status}"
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
  generation_require_command "CPU compute-node" mktemp "case scratch creation"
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
  generation_validate_native_venv \
    "CPU compute-node" "${GENERATION_NATIVE_VENV}" \
    "case materialization and HDF5 conversion/admission"
}

WORKER_WORKSPACE_MARKER=".generation-worker-workspace.json"

# Nothing reclaims worker scratch after a job ends, and a killed worker (time limit, OOM, KILL) never runs its trap.
# Remove only this user's worker scratch whose job no longer exists in the queue; skip the sweep when the queue is unknown.
# A worker creates its lock before its root and removes it after the root, so the locks lead to everything a kill or a failed
# cleanup leaves: a lock alone, a lock beside an unmarked root, or a lock beside a marked root.
# The parent is shared by node jobs on every node: the locks are listed before the cluster-wide queue is read, so every lock
# that exists at the listing belongs to a job that the later queue snapshot still shows while it runs. The worker's lifetime
# lock is the second guard: on the compute nodes' NFS mount flock becomes a server-side POSIX lock that conflicts across nodes.
sweep_stale_worker_scratch() {
  local scratch_parent="$1" active_jobs lock root marker job_id published
  local -a locks=("${scratch_parent%/}"/vp2-generation-*.lock)
  # Every partition and job state, without inherited SQUEUE_* filters: a suspended or filtered job still owns its roots.
  # Admitted are only the empty answer (no jobs) and lines of one job ID each ended by a newline, as squeue ends its records;
  # the sentinel follows a successful squeue only and keeps the trailing newlines that command substitution would strip.
  if ! active_jobs="$(unset -v "${!SQUEUE_@}"; squeue --all -t all -h -u "$(id -un)" -o %A 2>/dev/null && printf x)" \
    || [[ ! "${active_jobs%x}" =~ ^([0-9]+$'\n')*$ ]]; then
    printf 'Stale worker scratch sweep skipped: the Slurm queue is unavailable or not one job ID per line.\n' >&2
    return 0
  fi
  active_jobs=$'\n'"${active_jobs%x}"
  for lock in "${locks[@]}"; do
    root="${lock%.lock}"
    marker="${root}/${WORKER_WORKSPACE_MARKER}"
    if [[ ! -f "${lock}" || -L "${lock}" || ! -O "${lock}" || ! "${root##*/}" =~ ^vp2-generation-([0-9]+)[.-] ]]; then
      continue
    fi
    job_id="${BASH_REMATCH[1]}"
    if [[ "${active_jobs}" == *$'\n'"${job_id}"$'\n'* ]] || [[ -L "${root}" || -e "${root}" && ( ! -d "${root}" || ! -O "${root}" ) ]]; then
      continue
    fi
    published=false
    if [[ -e "${marker}" || -L "${marker}" ]]; then
      # Only the marker this root's own worker wrote authorizes recursive removal: the worker schema, this path and the job.
      if [[ ! -f "${marker}" || -L "${marker}" ]] || ! python3 -I -c 'import json, sys
marker = json.load(open(sys.argv[1], encoding="utf-8"))
expected = {"schema_kind": "generation_worker_workspace", "work_directory": sys.argv[2], "slurm_job_id": sys.argv[3]}
sys.exit(not isinstance(marker, dict) or any(marker.get(key) != value for key, value in expected.items()))' \
        "${marker}" "${root}" "${job_id}" 2>/dev/null; then
        continue
      fi
      published=true
    fi
    (
      # Opened read-only, never created: a lock another sweeper removed does not reappear, and a missing lock skips the root.
      { exec 9<"${lock}"; } 2>/dev/null || exit 0
      # On NFS a read-only descriptor gets only a shared lock, which still fails while the worker holds its exclusive one.
      flock -n -s 9 || exit 0
      if [[ -d "${root}" ]]; then
        # The marker goes last, so a removal cut short leaves a marked root or an empty unmarked one for the next sweep.
        if [[ "${published}" == true ]]; then
          find "${root}" -mindepth 1 -maxdepth 1 ! -name "${WORKER_WORKSPACE_MARKER}" -exec rm -rf -- {} + && rm -f -- "${marker}" || exit 1
        fi
        # Unmarked, a root holds at most the marker's interrupted atomic write (".<name>.<random>.tmp", the sibling naming of
        # common_serialization.atomic_path_write); any other content makes rmdir fail and keeps the root with its lock.
        rm -f -- "${root}/.${WORKER_WORKSPACE_MARKER}".*.tmp && rmdir -- "${root}" || exit 1
      fi
      rm -f -- "${lock}"
      printf 'Removed stale worker scratch of finished job %s: %s\n' "${job_id}" "${root}" >&2
    ) || printf 'Could not remove stale worker scratch: %s\n' "${root}" >&2
  done
}

CASE_RUN_ID=""
CASE_COMMAND=()
WORK_ROOT=""
WORKER_LOCK=""
MARKER_READY=false
CHILD_PID=""
INTERRUPTION_SIGNAL=""

cleanup_case_worker() {
  local cleanup_status=0
  if [[ "${MARKER_READY}" == true ]]; then
    run_python cleanup-worker-workspace "${WORK_ROOT}" \
      --campaign-run-id "${CASE_RUN_ID}" --storage-root "${STORAGE_ROOT}" || cleanup_status=$?
  elif [[ -n "${WORK_ROOT}" ]]; then
    rmdir -- "${WORK_ROOT}" || cleanup_status=$?
  fi
  # A root that remains keeps its lock, so a later sweep still finds it and removes the two together.
  if [[ -n "${WORKER_LOCK}" && ! -e "${WORK_ROOT}" ]]; then
    rm -f -- "${WORKER_LOCK}"
  fi
  return "${cleanup_status}"
}

handle_case_signal() {
  INTERRUPTION_SIGNAL="$1"
  if [[ -n "${CHILD_PID}" ]]; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
  fi
}

on_case_exit() {
  local status="$?" cleanup_status=0
  trap - EXIT
  # The receipt and the cleanup must finish: from here INT and TERM are ignored, and the Python children of both inherit the
  # ignored dispositions, so a signal that Slurm sends to every process of the step stops neither. A first signal that arrives
  # only now, after the worker exited, is ignored as well: the step ends with the worker's status after a finished cleanup.
  # Slurm's KILL after KillWait still bounds this handler.
  trap '' INT TERM
  set +e
  # A recorded interruption sets the status of every exit path, also of a command that failed after the signal.
  if [[ -n "${INTERRUPTION_SIGNAL}" ]]; then
    status="$(( 128 + $(kill -l "${INTERRUPTION_SIGNAL}") ))"
  fi
  # Interruption receipts belong to campaigns; a field-test step's interruption is its own outcome evidence.
  if [[ -n "${INTERRUPTION_SIGNAL}" && "${MODE}" == campaign-case ]]; then
    run_python record-worker-interruption "${CASE_RUN_ID}" \
      --signal "${INTERRUPTION_SIGNAL}" --exit-code "${status}" \
      --storage-root "${STORAGE_ROOT}" \
      || printf 'Could not persist worker interruption receipt.\n' >&2
  fi
  cleanup_case_worker
  cleanup_status="$?"
  set -e
  if (( cleanup_status != 0 )); then
    printf 'Owned worker scratch cleanup failed: %s\n' "${WORK_ROOT}" >&2
    if (( status == 0 )); then
      status="${cleanup_status}"
    fi
  fi
  exit "${status}"
}

run_case_worker() {
  local scratch_parent canonical_parent prefix worker_status=0
  validate_case_environment
  # A long case needs tens of GB while it runs, more than a node's /tmp holds; its scratch lives on the project filesystem.
  scratch_parent="${RUNTIME_ROOT}/work"
  # The work-root boundaries of resolve_work_root hold for the parent before anything below it is created or swept.
  canonical_parent="$(realpath -m -- "${scratch_parent}")"
  if [[ "${canonical_parent}/" == "${STORAGE_ROOT%/}"/* || "${canonical_parent}/" == "${REPOSITORY_ROOT%/}"/* \
    || "${canonical_parent}" == / || "${canonical_parent}" == "$(realpath -m -- ~)" ]]; then
    generation_prerequisite_missing "CPU compute-node" \
      "scratch parent outside STORAGE_ROOT, the source tree, / and HOME: ${scratch_parent}" "compute"
  fi
  mkdir -p -- "${scratch_parent}" || true
  if [[ "${scratch_parent}" != /* || -L "${scratch_parent}" || ! -d "${scratch_parent}" \
    || ! -O "${scratch_parent}" || ! -w "${scratch_parent}" ]]; then
    generation_prerequisite_missing \
      "CPU compute-node" "user-owned writable scratch parent: ${scratch_parent}" "compute"
  fi
  sweep_stale_worker_scratch "${scratch_parent}"
  # A case step inside a node job shares its job ID with every other step; the step ID keeps the scratch root attributable.
  prefix="vp2-generation-${SLURM_JOB_ID}"
  if [[ "${SLURM_STEP_ID:-}" =~ ^[0-9]+$ ]]; then
    prefix+="-${SLURM_STEP_ID}"
  fi
  # Set before anything is created: from here a TERM or INT only records the interruption, and every exit runs the cleanup.
  trap 'handle_case_signal INT' INT
  trap 'handle_case_signal TERM' TERM
  trap on_case_exit EXIT
  # The lock comes before its root and outlives it (see the sweep); its exclusive name also reserves the root's name.
  WORKER_LOCK="$(mktemp --suffix=.lock "${scratch_parent%/}/${prefix}.XXXXXX")"
  # Held until this worker and every child inheriting the descriptor exit; the sweep never removes a locked scratch.
  exec {WORKER_LOCK_FD}>"${WORKER_LOCK}"
  flock -x "${WORKER_LOCK_FD}"
  mkdir -m 700 -- "${WORKER_LOCK%.lock}"
  WORK_ROOT="${WORKER_LOCK%.lock}"

  run_python initialize-worker-workspace "${WORK_ROOT}" \
    --campaign-run-id "${CASE_RUN_ID}" --storage-root "${STORAGE_ROOT}" >/dev/null
  MARKER_READY=true

  # A signal that arrived before the launch ends the step here, and the case worker never starts.
  if [[ -z "${INTERRUPTION_SIGNAL}" ]]; then
    # Python starts directly in the background (not through run_python): a backgrounded shell function is a subshell,
    # and the trap's TERM would stop that subshell while the case worker kept running without its orderly stop.
    "${GENERATION_NATIVE_VENV}/bin/python" "${CASE_COMMAND[@]}" --storage-root "${STORAGE_ROOT}" --work-root "${WORK_ROOT}" &
    CHILD_PID="$!"
    # A signal between the check above and the PID capture found no worker to forward to.
    if [[ -n "${INTERRUPTION_SIGNAL}" ]]; then
      kill -TERM "${CHILD_PID}" 2>/dev/null || true
    fi
    set +e
    # A trapped signal ends wait early with a status above 128 while the worker still runs; cleanup waits for its real exit.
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
  ( validate_case_environment ) || printf 'Node job preflight: a check failed (see above); each case step repeats it and fails on its own.\n' >&2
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
  set -e
  NODE_CHILD_PID=""
  trap - TERM INT
  validate_source_after_python "${worker_status}" || exit "$?"
}

case "${MODE}" in
  cli)
    run_python_mode "$@"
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
  field-test-step)
    if (( $# != 5 )); then
      printf 'Usage: %s SOURCE_TREE field-test-step TASK TEST_ID MEMBER_ID ATTEMPT CORES\n' "$0" >&2
      exit 2
    fi
    # A field-test step is never a campaign case (the runner refuses campaign identity) and writes only its own field-test record.
    if [[ ! "$1" =~ ^[a-z0-9]+(_[a-z0-9]+)*$ \
      || ! "$2" =~ ^[a-z0-9]+([-_][a-z0-9]+)*$ \
      || ! "$3" =~ ^[a-z0-9]+([-_][a-z0-9]+)*$ \
      || ! "$4" =~ ^[1-9][0-9]*$ \
      || ! "$5" =~ ^[1-9][0-9]*$ \
      || "${SLURM_CPUS_PER_TASK}" -ne "$5" \
      || -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
      printf 'Field-test step identity or Slurm allocation is inconsistent.\n' >&2
      exit 2
    fi
    CASE_RUN_ID="field-test~$1~$2"
    printf 'FIELD TEST STEP task=%s test=%s member=%s attempt=%s job=%s step=%s node=%s cores=%s\n' \
      "$1" "$2" "$3" "$4" "${SLURM_JOB_ID}" "${SLURM_STEP_ID:-unavailable}" "${SLURMD_NODENAME:-${HOSTNAME:-unavailable}}" "$5"
    CASE_COMMAND=(-m src.generation.cli.cli_field_test run-member "$1" "$2" "$3" "$4" --cores "$5")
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
