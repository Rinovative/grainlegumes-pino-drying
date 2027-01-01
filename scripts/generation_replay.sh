#!/bin/bash -l
#SBATCH --job-name=generation-replay
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=328G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@120
# Usage from any directory of the login node: scripts/generation_replay.sh CONFIG, a file of this checkout
# It freezes the source, which needs Git, and submits itself from the frozen copy, so a later edit cannot reach the job.
# The resources fit 16 cases side by side at 2 cores and 20 GB each, as in a Generation node job; WORKERS follows from them.
set -Eeuo pipefail
WORKERS=16

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  if (( $# != 1 )); then
    printf 'Usage: scripts/generation_replay.sh CONFIG\n' >&2
    exit 2
  fi
  REPOSITORY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
  STORAGE_ROOT="$(realpath -e -- "${STORAGE_ROOT:-${REPOSITORY_ROOT}/../storage}")"
  RUNTIME_ROOT="$(realpath -e -- "${RUNTIME_ROOT:-${REPOSITORY_ROOT}/../runtime}")"
  CONFIG="$(realpath -e --relative-to="${REPOSITORY_ROOT}" -- "$1")"
  if [[ "${CONFIG}" == ../* ]]; then
    printf 'CONFIG must lie in this checkout, because the job reads it from the frozen copy: %s\n' "$1" >&2
    exit 2
  fi
  RECEIPT="$(python3 "${REPOSITORY_ROOT}/scripts/source_fingerprint.py" "${REPOSITORY_ROOT}" \
    --materialize "${STORAGE_ROOT}/source_snapshots" "${RUNTIME_ROOT}/sources")"
  read -r SOURCE_TREE_ID GENERATION_GIT_COMMIT PROJECT_ROOT < <(
    python3 -c 'import json, sys
receipt = json.load(sys.stdin)
print(receipt["tree_id"], receipt["git_commit"], receipt["tree_path"])' <<<"${RECEIPT}"
  )
  export STORAGE_ROOT RUNTIME_ROOT SOURCE_TREE_ID GENERATION_GIT_COMMIT PROJECT_ROOT
  LOGS="${RUNTIME_ROOT}/logs/generation"
  mkdir -p -- "${LOGS}"
  exec sbatch --chdir="${PROJECT_ROOT}" --export=ALL --output="${LOGS}/replay-%j.out" --error="${LOGS}/replay-%j.err" \
    "${PROJECT_ROOT}/scripts/generation_replay.sh" "${CONFIG}"
fi

export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
: "${PROJECT_ROOT:?submit with scripts/generation_replay.sh}" "${SOURCE_TREE_ID:?}" "${STORAGE_ROOT:?}" "${RUNTIME_ROOT:?}" "${GENERATION_GIT_COMMIT:?}"
python3 "${PROJECT_ROOT}/scripts/source_fingerprint.py" --verify-tree "${PROJECT_ROOT}" "${STORAGE_ROOT}/source_snapshots"
cd "${PROJECT_ROOT}"
REPLAY=("${RUNTIME_ROOT}/venvs/native/bin/python" -m src.generation.cli.cli_generation_replay "$1")
COMSOL_MODULE="$("${REPLAY[@]}" --module)"
module load "${COMSOL_MODULE}"

# Python replaces this shell, so Slurm's TERM before the time limit reaches it and ends the running solves in order.
exec "${REPLAY[@]}" --workers "${WORKERS}" --work-root "${RUNTIME_ROOT}/work/vp2-generation-${SLURM_JOB_ID}"
