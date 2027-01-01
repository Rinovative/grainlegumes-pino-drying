#!/usr/bin/env bash
set -euo pipefail

# The worker runs from the frozen source tree RUNTIME_ROOT/sources/SOURCE_TREE_ID submitted by scripts/slurm_ml.sh.
# Its roots are explicit: a tree never infers storage or runtime from its own location, and no Git is needed here.
for variable_name in PROJECT_ROOT STORAGE_ROOT RUNTIME_ROOT SOURCE_TREE_ID; do
  [[ -n "${!variable_name:-}" ]] || { printf '%s must be set by the submission for a frozen source tree.\n' "${variable_name}" >&2; exit 1; }
done
PROJECT_ROOT="$(realpath -m -- "${PROJECT_ROOT}")"
STORAGE_ROOT="$(realpath -m -- "${STORAGE_ROOT}")"
RUNTIME_ROOT="$(realpath -m -- "${RUNTIME_ROOT}")"
[[ "${SOURCE_TREE_ID}" =~ ^[0-9a-f]{12}-[0-9a-f]{12}$ \
  && "${PROJECT_ROOT##*/}" == "${SOURCE_TREE_ID}" \
  && "${PROJECT_ROOT}" == "${RUNTIME_ROOT}/sources/${SOURCE_TREE_ID}" ]] || {
  printf 'PROJECT_ROOT must be the source tree RUNTIME_ROOT/sources/SOURCE_TREE_ID (%s), got %s.\n' "${SOURCE_TREE_ID}" "${PROJECT_ROOT}" >&2
  exit 1
}
source_transition="${ML_SOURCE_TRANSITION:-none}"
[[ "${source_transition}" == none || "${source_transition}" == explicit ]] || { printf 'ML_SOURCE_TRANSITION must be explicit when set.\n' >&2; exit 2; }

# Arguments of the submission: MODE GRES CONFIG_SHA MEMORY TIME OPERATION [CLI arguments...]
mode="$1"
gres="$2"
expected_config_sha="$3"
requested_memory="$4"
requested_time="$5"
operation="$6"
shift 6

[[ -n "${SLURM_JOB_ID:-}" ]] || { printf 'ML worker requires a Slurm allocation.\n' >&2; exit 1; }
[[ "${mode}" == gpu ]] || unset CUDA_VISIBLE_DEVICES
# The tree has no Git metadata: its bytes, paths and modes are checked against the durable snapshot named like it.
verification="$(python3 "${PROJECT_ROOT}/scripts/source_fingerprint.py" --verify-tree "${PROJECT_ROOT}" "${STORAGE_ROOT}/source_snapshots")" || {
  printf 'Source tree failed verification against its snapshot: %s\n' "${PROJECT_ROOT}" >&2
  exit 1
}
sif_path="${RUNTIME_ROOT}/containers/grainlegumes-pino-drying.sif"
sif_sha="$(sha256sum -- "${sif_path}")"
sif_sha="${sif_sha%% *}"

# A config below storage lies outside the verified tree, so its bytes are compared with the submitted ones.
if [[ "${operation}" == train || "${operation}" == rate-test || "${operation}" == optuna ]]; then
  config="$1"
  [[ "${config}" != --resume ]] || config="$2/config.yaml"
  if [[ "${config}" == /workspace/repo/* ]]; then
    config_host="${PROJECT_ROOT}/${config#/workspace/repo/}"
  else
    config_host="${STORAGE_ROOT}/${config#/workspace/storage/}"
  fi
  config_sha="$(sha256sum -- "${config_host}")"
  [[ "${config_sha%% *}" == "${expected_config_sha}" ]] || {
    printf 'ML config changed after submission.\n' >&2
    exit 1
  }
fi

# Three header lines; the full digests are persisted with the run in the provenance JSON below.
transition_note=""
[[ "${source_transition}" == explicit ]] && transition_note=" | continued with current code"
printf 'job %s | partition %s | gres %s (CUDA %s) | %s CPUs | %s | %s\nsource %s | commit %s%s\nimage %s | sha256 %s\n' \
  "${SLURM_JOB_ID}" "${SLURM_JOB_PARTITION}" "${gres}" "${CUDA_VISIBLE_DEVICES:-none}" "${SLURM_CPUS_PER_TASK}" "${requested_memory}" "${requested_time}" \
  "${SOURCE_TREE_ID}" "${SOURCE_TREE_ID%%-*}" "${transition_note}" "${sif_path##*/}" "${sif_sha:0:12}"

provenance="$(python3 - "${mode}" "${gres}" "${verification}" "${source_transition}" "${expected_config_sha}" "${sif_sha}" "${requested_memory}" "${requested_time}" <<'PY'
import json
import os
import sys

mode, gres, verification, source_transition, config_sha, sif_sha, memory, wall_time = sys.argv[1:]
source = json.loads(verification)
print(json.dumps({
    "job_id": os.environ["SLURM_JOB_ID"],
    "partition": os.environ.get("SLURM_JOB_PARTITION", ""),
    "cpus_per_task": int(os.environ["SLURM_CPUS_PER_TASK"]),
    "requested_memory": memory,
    "requested_wall_time": wall_time,
    "allocated_mem_per_node": os.environ.get("SLURM_MEM_PER_NODE", ""),
    "mode": mode,
    "gres": gres,
    "source_commit": source["git_commit"],
    "source_worktree_sha256": source["source_fingerprint_sha256"],
    "source_transition": source_transition,
    "config_sha256": config_sha,
    "sif_path": "/workspace/runtime/containers/grainlegumes-pino-drying.sif",
    "sif_sha256": sif_sha,
}, separators=(",", ":"), sort_keys=True))
PY
)"
export APPTAINERENV_ML_SLURM_PROVENANCE="${provenance}"
if [[ -z "${WANDB_API_KEY:-}" && -r "${HOME}/wandb_key.txt" ]]; then
  WANDB_API_KEY="$(tr -d '\r\n' < "${HOME}/wandb_key.txt")"
fi
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  export APPTAINERENV_WANDB_API_KEY="${WANDB_API_KEY}"
fi

# Slurm expands %j only in its own file names: the job's log files (host paths, one per line) are linked into the run and study folders by the executor.
JOB_LOG_FILES="${ML_JOB_LOG_TEMPLATES:-}"
export JOB_LOG_FILES="${JOB_LOG_FILES//%j/${SLURM_JOB_ID}}"

executor="${PROJECT_ROOT}/scripts/apptainer_exec.sh"
[[ -x "${executor}" ]] || { printf 'Maintained Apptainer executor is unavailable.\n' >&2; exit 1; }
container_args=()
[[ "${mode}" == gpu ]] && container_args+=(--gpu)
if [[ "${operation}" == train ]]; then
  exec "${executor}" "${container_args[@]}" python -m src.experiments.cli.cli_train "$@"
fi
if [[ "${operation}" == rate-test ]]; then
  exec "${executor}" "${container_args[@]}" python -m src.experiments.cli.cli_rate_test "$@"
fi
if [[ "${operation}" == score ]]; then
  exec "${executor}" "${container_args[@]}" python -m src.experiments.cli.cli_score_runs "$@"
fi
if [[ "${operation}" == optuna ]]; then
  exec "${executor}" "${container_args[@]}" python -m src.experiments.cli.cli_optuna "$@"
fi
if [[ "${operation}" == artifacts ]]; then
  exec "${executor}" "${container_args[@]}" python -m src.experiments.cli.cli_build_artifacts "$@"
fi
exec "${executor}" "${container_args[@]}" python -m src.experiments.cli.cli_probe "${mode}"
