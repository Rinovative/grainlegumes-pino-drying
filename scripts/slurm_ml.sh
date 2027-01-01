#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  scripts/slurm_ml.sh [RESOURCES] train CONFIG [--length N] [--train-dataset ID] [--seed N] [--revision LABEL] [--continue-with-current-code]
  scripts/slurm_ml.sh [RESOURCES] train --resume RUN_DIR [--continue-with-current-code]
  scripts/slurm_ml.sh [RESOURCES] rate-test CONFIG --train-dataset ID
  scripts/slurm_ml.sh [RESOURCES] optuna configs/03_learning/TASK/search.yaml --architecture NAME [--physics] [--part 1|2] [--length-share 1/N]
      [--train-dataset ID] [--drying-dataset ID] [--revision LABEL] [--n-trials N] [--dry-run] [--continue-with-current-code]
  scripts/slurm_ml.sh [RESOURCES] artifacts [artifact CLI options]
  scripts/slurm_ml.sh [RESOURCES] score RUN_DIR... [score CLI options]
  scripts/slurm_ml.sh [RESOURCES] rollout-variants --run-dir RUN_DIR --variant SCHEDULE [--variant SCHEDULE ...]
  scripts/slurm_ml.sh [RESOURCES] chain-tempo networks|solver RUN_DIR [chain tempo CLI options]
  scripts/slurm_ml.sh [RESOURCES] heating-plans plan DRYING_RUN_DIR FLOW_RUN_DIR --role ROLE [heating plan CLI options]
  scripts/slurm_ml.sh [RESOURCES] probe

Training and Optuna never evaluate ID test or OOD and build no artifacts, and a study scores its trials on validation
cases only; artifacts, score, chain-tempo and heating-plans are the only, explicit evaluation of held-out roles. artifacts
evaluates only the roles named by repeated --split id|material_ood|parameter_ood|validation (validation is not held out:
build it first and alone, before any held-out role is released); the others take one --role.
rate-test trains the network of CONFIG (drying: its normal part) for 200 updates with a rising learning rate and reports
where it breaks; it creates no run. chain-tempo times the networks or the project's own solver on the allocated hardware,
which must hold the --resource it names. heating-plans runs its plan step alone, as the other steps need no job.

RESOURCES are all optional: [--mode cpu|gpu] [--partition PARTITION] [--cpus-per-task N] [--mem SIZE] [--time HH:MM:SS] [--gres gpu:TYPE:1].
Defaults: mode gpu (probe: cpu); 4 CPUs; cpu: partition standard, 16G; gpu: partition gpu,
32G, gres gpu:rtx6000ada:1; time 04:00:00 (train, optuna), 00:10:00 (probe), 02:00:00 (the others).
GPU TYPE is v100, rtxa6000, or rtx6000ada; a run may use any, a study v100 or rtx6000ada. The probe checks the
allocated container and ML CLIs without opening datasets or starting workloads.
Rerunning train CONFIG continues an interrupted run automatically; a finished
run is never extended, and another --length trains a separate run beside it;
train --resume RUN_DIR continues one saved run from its own config.
Rerunning optuna with the same options runs the trials the study still lacks.
LABEL (--revision) names a deliberately separate run after its science changed
(e.g. code or config content): [A-Za-z0-9][A-Za-z0-9._-]{0,63}.
N (--length) counts training cases (steady) or supervised transitions (drying, both parts together).
Every job runs from a frozen, read-only copy of the code under runtime/sources/.
A job that continues an existing run or study uses the copy the unit last ran in;
--continue-with-current-code (train and optuna only) switches it to the current
code and is recorded as an explicit source transition. A job with new units only,
every other operation always use the current code.
EOF
}

fail() {
  printf '%s\n' "$2" >&2
  exit "$1"
}

SCRIPT_DIRECTORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIRECTORY}/.." && pwd -P)"
STORAGE_ROOT="$(realpath -m -- "${STORAGE_ROOT:-${PROJECT_ROOT}/../storage}")"
RUNTIME_ROOT="$(realpath -m -- "${RUNTIME_ROOT:-${PROJECT_ROOT}/../runtime}")"
LIVE_WORKER="${SCRIPT_DIRECTORY}/slurm_ml_worker.sh"
EXECUTOR="${SCRIPT_DIRECTORY}/apptainer_exec.sh"

mode=""
partition=""
cpus=""
memory=""
wall_time=""
gres=""
while (( $# > 0 )); do
  case "$1" in
    --mode|--partition|--cpus-per-task|--mem|--time|--gres)
      (( $# >= 2 )) || fail 2 "$1 requires a value."
      option="$1"
      value="$2"
      shift 2
      case "${option}" in
        --mode) mode="${value}" ;;
        --partition) partition="${value}" ;;
        --cpus-per-task) cpus="${value}" ;;
        --mem) memory="${value}" ;;
        --time) wall_time="${value}" ;;
        --gres) gres="${value}" ;;
      esac
      ;;
    train|rate-test|optuna|artifacts|score|rollout-variants|chain-tempo|heating-plans|probe)
      operation="$1"
      shift
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      usage
      fail 2 "Unsupported resource option or operation: $1"
      ;;
  esac
done

[[ -n "${operation:-}" ]] || fail 2 "Choose train, rate-test, optuna, artifacts, score, rollout-variants, chain-tempo, heating-plans, or probe."
# Defaults for every omitted resource option; an explicit option always wins.
case "${operation}" in
  probe) mode="${mode:-cpu}"; wall_time="${wall_time:-00:10:00}" ;;
  train|optuna) mode="${mode:-gpu}"; wall_time="${wall_time:-04:00:00}" ;;
  *) mode="${mode:-gpu}"; wall_time="${wall_time:-02:00:00}" ;;
esac
cpus="${cpus:-4}"
case "${mode}" in
  cpu) partition="${partition:-standard}"; memory="${memory:-16G}" ;;
  gpu) partition="${partition:-gpu}"; memory="${memory:-32G}"; gres="${gres:-gpu:rtx6000ada:1}" ;;
esac
[[ "${mode}" == cpu || "${mode}" == gpu ]] || fail 2 "--mode must be cpu or gpu."
[[ "${partition}" =~ ^[A-Za-z][A-Za-z0-9_-]*$ ]] || fail 2 "--partition requires one Slurm partition name."
[[ "${cpus}" =~ ^[1-9][0-9]*$ ]] || fail 2 "--cpus-per-task must be a positive integer."
[[ "${memory}" =~ ^[1-9][0-9]*[MGT]$ ]] || fail 2 "--mem must be a positive Slurm M, G, or T quantity."
[[ "${wall_time}" =~ ^([0-9]+-)?[0-9]{1,2}:[0-5][0-9]:[0-5][0-9]$ ]] || fail 2 "--time must be HH:MM:SS or D-HH:MM:SS."
if [[ "${mode}" == cpu ]]; then
  [[ -z "${gres}" ]] || fail 2 "CPU mode must not request a GPU GRES."
else
  [[ "${gres}" =~ ^gpu:(v100|rtxa6000|rtx6000ada):1$ ]] || fail 2 "GPU mode requires --gres gpu:v100:1, gpu:rtxa6000:1, or gpu:rtx6000ada:1."
fi
[[ -x "${LIVE_WORKER}" && -x "${EXECUTOR}" ]] || fail 1 "The Slurm worker and Apptainer executor must be executable."
[[ -d "${STORAGE_ROOT}" && -r "${STORAGE_ROOT}" && -w "${STORAGE_ROOT}" ]] || fail 1 "Storage root must exist and be readable and writable: ${STORAGE_ROOT}"
paths_overlap() {
  [[ "$1/" == "$2/"* || "$2/" == "$1/"* ]]
}
if paths_overlap "${PROJECT_ROOT}" "${STORAGE_ROOT}" \
  || paths_overlap "${PROJECT_ROOT}" "${RUNTIME_ROOT}" \
  || paths_overlap "${STORAGE_ROOT}" "${RUNTIME_ROOT}"; then
  fail 2 "Repository, storage, and runtime roots must not overlap."
fi
[[ -f "${RUNTIME_ROOT}/containers/grainlegumes-pino-drying.sif" ]] || fail 1 "Maintained SIF is missing from ${RUNTIME_ROOT}/containers."

translate_path() {
  local requested="$1"
  local resolved=""
  if [[ "${requested}" == /workspace/repo/* ]]; then
    resolved="$(realpath -m -- "${PROJECT_ROOT}/${requested#/workspace/repo/}")"
  elif [[ "${requested}" == /workspace/storage/* ]]; then
    resolved="$(realpath -m -- "${STORAGE_ROOT}/${requested#/workspace/storage/}")"
  elif [[ "${requested}" == /* ]]; then
    resolved="$(realpath -m -- "${requested}")"
  elif [[ -e "${PWD}/${requested}" ]]; then
    resolved="$(realpath -m -- "${PWD}/${requested}")"
  else
    resolved="$(realpath -m -- "${PROJECT_ROOT}/${requested}")"
  fi
  if [[ "${resolved}" == "${PROJECT_ROOT}/"* ]]; then
    printf '/workspace/repo/%s' "${resolved#"${PROJECT_ROOT}/"}"
  elif [[ "${resolved}" == "${STORAGE_ROOT}/"* ]]; then
    printf '/workspace/storage/%s' "${resolved#"${STORAGE_ROOT}/"}"
  else
    fail 2 "Path must remain below the repository or storage root: ${requested}"
  fi
}

semantic_args=()
preflight_args=()
config_host=""
config_container=""
config_sha="none"
bound_tree="-"
continue_with_current_code=false
task="probe"
# train and optuna continue units; every other operation, rate-test with its config included, runs the current code.
trains_units=false
[[ "${operation}" != train && "${operation}" != optuna ]] || trains_units=true
device=cuda
[[ "${mode}" != cpu ]] || device=cpu
reject_source_choice() {
  fail 2 "--continue-with-current-code applies only to train and optuna; ${operation} always runs the current code."
}
# Read the tab-separated preflight summary of the expected family into family, task, canonical_path, run_label and bound_tree.
read_preflight() {
  local extra=""
  IFS=$'\t' read -r family task canonical_path run_label bound_tree extra <<< "$2"
  [[ "${family}" == "$1" && -n "${task}" && -n "${canonical_path}" && -n "${run_label}" && -n "${bound_tree}" && -z "${extra:-}" ]] || fail 1 "${operation} config preflight returned an invalid summary."
  [[ "${task}" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || fail 1 "${operation} config preflight returned an unsafe task name."
  [[ "${bound_tree}" == - || "${bound_tree}" =~ ^[0-9a-f]{12}-[0-9a-f]{12}$ ]] || fail 1 "${operation} config preflight returned an invalid source tree."
}
if [[ "${operation}" == probe ]]; then
  [[ "${1:-}" != --continue-with-current-code ]] || reject_source_choice
  (( $# == 0 )) || fail 2 "probe accepts no arguments."
elif [[ "${operation}" == train || "${operation}" == rate-test || "${operation}" == optuna ]]; then
  (( $# > 0 )) || fail 2 "${operation} requires one config."
  if [[ "${operation}" == train && "$1" == --resume ]]; then
    (( $# >= 2 )) || fail 2 "--resume requires a run directory."
    resume_container="$(translate_path "$2")"
    [[ "${resume_container}" == /workspace/storage/* ]] || fail 2 "--resume must name a run below durable storage."
    config_requested="${2%/}/config.yaml"
    config_container="${resume_container%/}/config.yaml"
    # The training CLI reads the saved config of the run itself and refuses a config beside --resume.
    semantic_args+=("--resume" "${resume_container}")
    preflight_args+=("--resume" "${resume_container}")
    shift 2
  else
    config_requested="$1"
    shift
    config_container="$(translate_path "${config_requested}")"
    semantic_args+=("${config_container}")
  fi
  if [[ "${config_container}" == /workspace/repo/* ]]; then
    config_host="${PROJECT_ROOT}/${config_container#/workspace/repo/}"
  else
  config_host="${STORAGE_ROOT}/${config_container#/workspace/storage/}"
  fi
  [[ -f "${config_host}" && -r "${config_host}" ]] || fail 2 "${operation} config must be a readable file: ${config_requested}"
  config_host="$(realpath -e -- "${config_host}")"
  [[ "${config_host}" == "${PROJECT_ROOT}/"* || "${config_host}" == "${STORAGE_ROOT}/"* ]] || fail 2 "Config must remain below the repository or storage root."
  # The preflight below judges every option before submission; the launcher keeps only what the preflight does not know.
  while (( $# > 0 )); do
    case "${operation} $1" in
      *" --resume="*|*" --revision="*|*" --n-trials="*) fail 2 "Pass the value of ${1%%=*} as a separate argument." ;;
      *" --resume")
        fail 2 "--resume takes a run directory instead of CONFIG (train --resume RUN_DIR); rerun CONFIG without --resume to continue a run."
        ;;
      *" --continue-with-current-code")
        [[ "${trains_units}" == true ]] || reject_source_choice
        continue_with_current_code=true
        ;;
      "optuna --dry-run") semantic_args+=("$1") ;;
      "optuna --n-trials")
        [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || fail 2 "--n-trials must be a positive integer."
        semantic_args+=("$1" "$2")
        shift
        ;;
      *)
        [[ "$1" != --revision || "${2:-}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] \
          || fail 2 "--revision requires a label of the form [A-Za-z0-9][A-Za-z0-9._-]{0,63}."
        semantic_args+=("$1")
        preflight_args+=("$1")
        ;;
    esac
    shift
  done
  # The rate test knows no other option, and a job would refuse one only after waiting in the queue.
  [[ "${operation}" != rate-test || ( ${#preflight_args[@]} -eq 2 && "${preflight_args[0]}" == --train-dataset ) ]] \
    || fail 2 "rate-test takes CONFIG --train-dataset ID and no further option."
  semantic_args+=("--device" "${device}")
  # The rate test reads its config as train does.
  workflow=train
  expected_family=experiment
  if [[ "${operation}" == optuna ]]; then
    workflow=optuna
    expected_family=optuna
  fi
  preflight="$("${EXECUTOR}" python -m src.experiments.cli.cli_config_preflight "${workflow}" "${config_container}" "${preflight_args[@]}")" || fail 2 "${operation} config preflight failed."
  read_preflight "${expected_family}" "${preflight}"
elif [[ "${operation}" != artifacts ]]; then
  (( $# > 0 )) || fail 2 "${operation} requires a run directory."
  task="${operation}"
  # A given --device follows the default one and wins; the parser of the command judges every option.
  case "${operation}" in
    chain-tempo)  # its --resource names the hardware
      [[ "$1" == networks || "$1" == solver ]] || fail 2 "chain-tempo runs networks and solver as jobs; comsol and compare only read files."
      semantic_args+=("$1")
      shift
      ;;
    heating-plans)
      [[ "$1" == plan ]] || fail 2 "heating-plans runs plan alone as a job; compare, export and judge only read files."
      semantic_args+=("plan" "--device" "${device}")
      shift
      ;;
    *) semantic_args+=("--device" "${device}") ;;
  esac
  [[ "${operation}" == rollout-variants || "${1:--}" != -* ]] || fail 2 "${operation} takes its run directories before every option."
  names_run=true  # whether a value is a run directory: those before every option, and the one of --run-dir or --flow-run
  while (( $# > 0 )); do
    value="$1"
    case "$1" in
      --continue-with-current-code) reject_source_choice ;;
      --run-dir=*|--flow-run=*) fail 2 "Pass the value of ${1%%=*} as a separate argument." ;;
      --run-dir|--flow-run) names_run=true ;;
      -*) names_run=false ;;
      *)
        if [[ "${names_run}" == true ]]; then
          value="$(translate_path "$1")"
          [[ "${value}" == /workspace/storage/* ]] || fail 2 "A run must be below durable storage: $1"
        fi
        ;;
    esac
    semantic_args+=("${value}")
    shift
  done
else
  (( $# > 0 )) || fail 2 "artifacts requires artifact CLI options."
  task="artifacts"
  selection_seen=false
  while (( $# > 0 )); do
    case "$1" in
      --task|--run-name|--case-id|--split)
        (( $# >= 2 )) || fail 2 "$1 requires a value."
        [[ -n "$2" ]] || fail 2 "$1 requires a value."
        [[ "$1" != --task ]] || selection_seen=true
        semantic_args+=("$1" "$2")
        shift 2
        ;;
      --runs-root|--run-dir|--dataset-root|--output-root|--airflow-run-dir)
        (( $# >= 2 )) || fail 2 "$1 requires a path."
        option="$1"
        value="$(translate_path "$2")"
        [[ "${value}" == /workspace/storage/* ]] || fail 2 "$1 must be below durable storage."
        [[ "${option}" != --runs-root && "${option}" != --run-dir ]] || selection_seen=true
        semantic_args+=("${option}" "${value}")
        shift 2
        ;;
      --rebuild|--one-case)
        semantic_args+=("$1")
        shift
        ;;
      --continue-with-current-code) reject_source_choice ;;
      *) fail 2 "Unsupported artifact argument: $1" ;;
    esac
  done
  [[ "${selection_seen}" == true ]] || fail 2 "artifacts requires --task, --runs-root, or --run-dir."
  semantic_args+=("--device" "${device}")
fi

# Every job runs from a frozen read-only source tree instead of this checkout; the launcher is the only step that needs Git.
source_script="${PROJECT_ROOT}/scripts/source_fingerprint.py"
snapshots_root="${STORAGE_ROOT}/source_snapshots"
trees_root="${RUNTIME_ROOT}/sources"
[[ -f "${source_script}" ]] || fail 1 "Source freezing helper is missing: ${source_script}"
python3 "${source_script}" --prune "${trees_root}" > /dev/null || fail 1 "Pruning unused source trees failed."

# A job that continues an existing unit runs in the tree that unit last ran in; a job with new units only and all other operations use the current code.
if [[ "${trains_units}" == true && "${bound_tree}" != - && "${continue_with_current_code}" == false ]]; then
  receipt="$(python3 "${source_script}" "${PROJECT_ROOT}" --materialize-snapshot "${snapshots_root}/${bound_tree}/snapshot.json" "${trees_root}")" \
    || fail 1 "Cannot restore the source tree ${bound_tree} this ${operation} unit last ran in (its snapshot or base commit is unavailable or differs). Start a new unit with --revision, or use --continue-with-current-code if the science is unchanged."
  tree_origin="bound to the unit"
else
  receipt="$(python3 "${source_script}" "${PROJECT_ROOT}" --materialize "${snapshots_root}" "${trees_root}")" \
    || fail 1 "Cannot freeze the current source state."
  tree_origin="current code"
fi
read -r tree_id tree_path < <(
  python3 -c 'import json, sys
receipt = json.load(sys.stdin)
print(receipt["tree_id"], receipt["tree_path"])' <<<"${receipt}"
) || fail 1 "Cannot read the source tree receipt."
[[ "${tree_id}" =~ ^[0-9a-f]{12}-[0-9a-f]{12}$ && "${tree_path}" == "${trees_root}/${tree_id}" ]] || fail 1 "The source tree receipt is invalid."
[[ "${bound_tree}" == - || "${tree_origin}" != "bound to the unit" || "${tree_id}" == "${bound_tree}" ]] || fail 1 "Restored source tree ${tree_id} differs from the bound tree ${bound_tree}."

# Switching a bound unit to different code is a deliberate, recorded transition.
source_transition=none
if [[ "${continue_with_current_code}" == true && "${bound_tree}" != - && "${bound_tree}" != "${tree_id}" ]]; then
  source_transition=explicit
  tree_origin="current code, explicit transition from ${bound_tree}"
fi

# The authored config is read from the tree; a saved run config below storage stays where it is.
if [[ -n "${config_container}" ]]; then
  if [[ "${config_container}" == /workspace/repo/* ]]; then
    [[ "${canonical_path}" != /* && "${canonical_path}" != .. && "${canonical_path}" != ../* && "${canonical_path}" != */../* ]] \
      || fail 1 "The ${operation} config does not resolve to a repository-relative path: ${canonical_path}"
    config_host="$(realpath -e -- "${tree_path}/${canonical_path}")" || fail 1 "The ${operation} config is missing from source tree ${tree_id}: ${canonical_path}"
    [[ "${config_host}" == "${tree_path}/"* ]] || fail 1 "The ${operation} config leaves source tree ${tree_id}: ${canonical_path}"
  fi
  config_sha="$(sha256sum -- "${config_host}")"
  config_sha="${config_sha%% *}"
fi

worker="${tree_path}/scripts/slurm_ml_worker.sh"
[[ -x "${worker}" ]] || fail 1 "Source tree ${tree_id} lacks an executable Slurm worker."
log_directory="${RUNTIME_ROOT}/logs/ml"
mkdir -p -- "${log_directory}"
# The one definition of the log names: sbatch expands %j, and the job links the files into its run and study folders.
stdout_template="${log_directory}/${operation}-%j.out"
stderr_template="${log_directory}/${operation}-%j.err"
job_name="ml-${operation}-${task}"
job_name="${job_name:0:80}"

# --open-mode=append: the site default truncates, and a requeue would also truncate the hard links of the logs.
submission=(
  sbatch --parsable --nodes=1 --ntasks=1
  "--cpus-per-task=${cpus}" "--mem=${memory}" "--time=${wall_time}"
  "--partition=${partition}" "--job-name=${job_name}"
  "--chdir=${tree_path}" --export=ALL
  "--output=${stdout_template}" "--error=${stderr_template}" --open-mode=append
)
if [[ "${mode}" == gpu ]]; then
  submission+=("--gres=${gres}")
fi
submission+=("${worker}" "${mode}" "${gres:-none}" "${config_sha}" "${memory}" "${wall_time}" "${operation}" "${semantic_args[@]}")
# The job inherits this environment: explicit roots for the tree, and the transition marker only when the switch is explicit.
if [[ "${source_transition}" == explicit ]]; then
  job_environment=("ML_SOURCE_TRANSITION=explicit")
else
  job_environment=(-u ML_SOURCE_TRANSITION)
fi
job_environment+=("PROJECT_ROOT=${tree_path}" "SOURCE_TREE_ID=${tree_id}" "STORAGE_ROOT=${STORAGE_ROOT}" "RUNTIME_ROOT=${RUNTIME_ROOT}")
job_environment+=("ML_JOB_LOG_TEMPLATES=${stdout_template}"$'\n'"${stderr_template}")
job_reference="$(env "${job_environment[@]}" "${submission[@]}")" || fail 1 "Slurm ML submission failed."
[[ "${job_reference}" =~ ^[0-9]+(;[A-Za-z0-9._-]+)?$ ]] || fail 1 "Slurm returned an invalid job reference: ${job_reference}"
job_id="${job_reference%%;*}"
printf 'Slurm job ID: %s\nMode: %s\nOperation: %s\nSource tree: %s (%s)\nStdout: %s\nStderr: %s\n' \
  "${job_id}" "${mode}" "${operation}" "${tree_id}" "${tree_origin}" "${stdout_template//%j/${job_id}}" "${stderr_template//%j/${job_id}}"
