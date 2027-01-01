# Setup and execution

The project runs on the OST ICE cluster. The login node is for editing, configuration, inspection and Slurm submission; Generation, Dataset assembly, training and evaluation run in Slurm allocations.

[Documentation index](README.md)

## Project layout

| Folder | Content |
| --- | --- |
| `repo/` | Git checkout: code, configuration, notebooks and docs. Commands in these guides run from here. |
| `storage/` | Research data: `01_generation/` (physical Sources), `02_datasets/<task>/<dataset>/` (published Datasets), `03_experiments/` (runs, checkpoints, predictions), `04_evidence/` (scripts, tables, logs and code states behind the preliminary tests and the results of the parameter field test, never a Source; its `README.md` is the index), `source_snapshots/` (exact source bytes shared by Generation, Datasets and ML). |
| `runtime/` | Environments (`venvs/native`), the ML container (`containers/grainlegumes-pino-drying.sif`), frozen source trees (`sources/`), caches, temporary files and job logs (`logs/`). |

`STORAGE_ROOT` and `RUNTIME_ROOT` override the default sibling locations; `PROJECT_ROOT` overrides the repository root. Open the project root in VS Code Remote SSH.

### Storage map

Every name in `storage/` is computed from content or mirrors a config file, never from the order in which runs started; different content under an existing name is refused.

<details>
<summary>Storage tree, naming levels and identity</summary>

Hidden `.state/` folders hold locks, staging and identity registries only, one per stage (`01_generation/.state/`, `02_datasets/.state/`, `03_experiments/.state/`); a Generation campaign keeps none of its own. Lock files are empty anchors, are never deleted during operation and go with their folder. A Generation campaign holds exactly three entries, the human files first: `cases.csv`, `materials/` and `_record/` (machine records and `logs/`); the `_record/` folders of a material and of a case stay with them.

```text
storage/
  01_generation/
    <task>/<campaign>/                                 lentil-32-8-8+chickpea-32-8-8-32+kidney-bean-16__ref-param-ext__sobol3-seed-2100: design sizes per material, domain, sampling, seed; `__h-<hours>` only for a horizon that deviates from the configured one
      cases.csv                                        derived one-row-per-candidate view, written when the campaign completes
      materials/<material>/case_NNNN/                  inputs/, result/ (+ evidence/); _record/ with reservation.json, decision.json, attempts/
      materials/<material>/_record/<regime>/           design manifests and resolved generation config
      materials/<material>/_record/amendments/         the material's minimum success rate amendments (amendment_NNNN.json)
      _record/                                         campaign_plan.json, selected_pool.json, logs/ (hard links of the campaign's driver, node-job and helper logs), execution/ (scheduler ledger, epochs, Slurm progress, licence waits, reconciliation)
    .state/                                            locks/ (empty anchors named TASK~CAMPAIGN~...) and staging/TASK~CAMPAIGN/ of every campaign
  02_datasets/
    <task>/<dataset>/                                  lentil-train32-val8-test8+chickpea-train32-val8-test8-pood32+kidney-bean-ood16__ref-param-ext__sobol3-seed-2100
  03_experiments/
    <task>/<dataset>[__train-<N>]/<family>/<config_name>/seed-N__n-L__k-k__sch-S[__rev-<label>]/   one experiment (train-N only with data.train_subset); family = networks or the folder below experiments/
    <task>/<dataset>[__train-<N>]/optuna/<study>[__rev-<label>]/trials/<NNNN>__<model label>/   study = <architecture>[_physics]_part-<1|2>_share-<share>
  04_evidence/                                         preliminary tests before the production data: plan/, earlier/, logs/, literature/, archives of the deleted demo data and its code; README.md is the index, SHA256SUMS the checksums
    field_test/<task>/<test_id>/                       results of the finished parameter field test: roster, planning, analysis
  source_snapshots/<commit12>-<fp12>/                  exact source bytes (commit, diff, untracked files) shared by Generation, Datasets and ML
runtime/
  sources/<commit12>-<fp12>/                           frozen read-only execution copies; reconstructible cache, removed only when no queued or running job uses them, nobody touched them for 24 hours and no launcher holds their lock
```

| Level | Name from | Details |
| --- | --- | --- |
| Generation campaign | Plan content: materials and design sizes, domain, sampling seed | [Source storage](03_generation.md#source-storage) |
| Dataset | Realized membership: per-material Train/validation/test counts (or `ood<n>`), domain, sampling seed | [What a Dataset contains](04_datasets.md#what-a-dataset-contains) |
| Experiment run | Config path, Dataset, seed, length, units per update, schedule, optional revision | [Results layout](05_training.md#results-layout) |
| Optuna study and trial | Architecture, physics loss, part of the search and length share; trial number and model label | [Optuna and tracking](05_training.md#optuna-and-tracking) |

Same name, changed science: add `--revision LABEL` ([Revision rule](07_reproducibility_and_validation.md#revision-rule)). Identical content never exists twice: Datasets and runs are bound to their identity in `02_datasets/.state/identities/` and `03_experiments/.state/identities/`.

</details>

## Environments

| Environment | Used for | Defined by |
| --- | --- | --- |
| Native Python 3.12 (`runtime/venvs/native`) | Generation, Dataset assembly, light checks | `pyproject.toml`, `uv.lock` |
| Native COMSOL 6.4 (`module load Comsol/v6.4`) | Steady-flow and transient solves as case steps inside node jobs | `simulation/<task>/<task>_template.mph` |
| Apptainer image (`runtime/containers/grainlegumes-pino-drying.sif`) | Training, Optuna, evaluation artifacts | `container/Apptainer.def`, `uv.lock` |

The provisioner creates the native environment only. The ML image must already exist at `runtime/containers/grainlegumes-pino-drying.sif` (built or placed, see the image build below) before the probe: `scripts/slurm_ml.sh` refuses to submit without it. Provision the native environment inside a CPU allocation, then probe the environment and the ML container:

```bash
srun --partition standard --cpus-per-task 2 --mem 8G --time 01:00:00 \
  bash scripts/provision_native.sh
../runtime/venvs/native/bin/python --version
./scripts/generation --help
./scripts/slurm_ml.sh --mode cpu --partition standard --cpus-per-task 2 \
  --mem 4G --time 00:10:00 probe
```

<details>
<summary>Provisioner rules and image build</summary>

The provisioner takes no argument and installs the locked dependencies with `uv` 0.11.7 only into an absent `runtime/venvs/native`; it refuses an existing environment (remove the old one to reprovision). No script builds the ML image: build it with Apptainer from `container/Apptainer.def` (its `%files` paths `pyproject.toml` and `uv.lock` are relative to the repository root) and place it at `runtime/containers/grainlegumes-pino-drying.sif`, or place an existing image there.

</details>

## Start a workflow

| Workflow | Start command (from `repo/`) | Notebooks | Guide |
| --- | --- | --- | --- |
| Dataset (normal entry) | `../runtime/venvs/native/bin/python -m src.datasets.dataset_packages run PLAN [--dry-run]` | `01`, `02` | [Datasets](04_datasets.md#normal-workflow) |
| Source-only campaign | `./scripts/generation run CONFIG` | `01` | [Generation](03_generation.md#campaign-driver) |
| Training | `./scripts/slurm_ml.sh ... train CONFIG --train-dataset DATASET_ID` | `03`, `04` | [Training](05_training.md#one-run-in-two-parts) |
| Learning-rate test | `./scripts/slurm_ml.sh ... rate-test CONFIG --train-dataset DATASET_ID` | none | [Learning-rate test](05_training.md#learning-rate-test) |
| Evaluation | notebooks on a compute-node kernel | `05`, `06`, `07` | [Evaluation](06_evaluation.md) |

`--dry-run` is off by default: without it `run` submits the driver job. Every `scripts/generation` command (`run`, `status`, `cancel`, `inputs`, `fail-case`, `amend-replacements`) with its options and defaults is in [Generation](03_generation.md#campaign-driver); resource defaults of `slurm_ml.sh` are in [ML jobs](#ml-jobs).

## ML jobs

`scripts/slurm_ml.sh` submits training, learning-rate tests, Optuna, moisture scores, rollout variants, whole-chain times, heating plans, artifact generation and container probes to Slurm and runs them in the Apptainer image. All resource options are optional and an explicit option always wins; the command below equals `./scripts/slurm_ml.sh train CONFIG --train-dataset DATASET_ID`.

```bash
./scripts/slurm_ml.sh --mode gpu --partition gpu --cpus-per-task 4 --mem 32G \
  --time 04:00:00 --gres gpu:rtx6000ada:1 train CONFIG --train-dataset DATASET_ID
```

<details>
<summary>Options, defaults, frozen trees, single command in the image, W&B key, job logs</summary>

| Option | Meaning | Default when omitted |
| --- | --- | --- |
| `--mode cpu\|gpu` | CPU or GPU job; sets `--device cpu` or strict `--device cuda` | `gpu`; `probe`: `cpu` |
| `--partition` | Slurm partition | `gpu` in GPU mode, `standard` in CPU mode |
| `--cpus-per-task` | CPUs | 4 |
| `--mem` | Memory (`<int>M`, `G` or `T`) | `32G` in GPU mode, `16G` in CPU mode |
| `--time` | Wall limit `[D-]HH:MM:SS` | `04:00:00` for `train` and `optuna`, `00:10:00` for `probe`, `02:00:00` for every other operation |
| `--gres gpu:TYPE:1` | GPU type `v100`, `rtxa6000` or `rtx6000ada` (GPU mode only; CPU mode refuses it) | `gpu:rtx6000ada:1` in GPU mode, none in CPU mode |
| `train`, `rate-test`, `optuna`, `artifacts`, `score`, `rollout-variants`, `chain-tempo`, `heating-plans`, `probe` | Operation and its CLI arguments | required, no default |
| `--continue-with-current-code` | `train` and `optuna` only: continue an existing run or study with the current code instead of the code it last ran in; the code-identity checks still apply ([Training](05_training.md#continue-and-resume)) | off: the run or study continues in the code it last ran in |

For `train`, `rate-test` and `optuna` the wrapper runs a preflight before submission, which refuses an unknown or invalid option (`rate-test` reads its config as `train` does, takes `--train-dataset` alone and always runs the current code); the other operations have their own argument validation and no configuration preflight. Every job runs from a frozen, read-only copy of the code, `runtime/sources/COMMIT12-FINGERPRINT12/`, restored from the snapshot in `storage/source_snapshots/`; later edits in `repo/` do not reach submitted jobs ([Source snapshots and frozen trees](07_reproducibility_and_validation.md#source-snapshots-and-frozen-trees)). `probe` checks the container and the ML CLIs without opening Datasets.

To run a single command inside the image, for example a preflight, use `scripts/apptainer_exec.sh [--gpu] [--] COMMAND [ARGUMENT ...]`; `COMMAND` is required. `--gpu` is off by default (CPU run); with it the call needs a Slurm GPU allocation with `CUDA_VISIBLE_DEVICES`. `PROJECT_ROOT`, `STORAGE_ROOT` and `RUNTIME_ROOT` default to the repository root and its sibling `storage/` and `runtime/`.

```bash
./scripts/apptainer_exec.sh python -m src.experiments.cli.cli_config_preflight train \
  configs/03_learning/transient_drying/networks/fno.yaml --train-dataset DATASET_ID
```

`cli_config_preflight WORKFLOW CONFIG` (`WORKFLOW` is `train` or `optuna`, both required) takes for `train` the overrides `--length`, `--train-dataset`, `--revision`, `--seed` and `--resume`; none has a default, an omitted one leaves the configuration value in force, and a `--resume` of a saved run refuses every other override. For `optuna` it takes the options that name a study ([Optuna and tracking](05_training.md#optuna-and-tracking)).

`cli_next_trainings` names the trainings that come before and after the studies, writes their configs and prints the commands to start or score them; it submits nothing and runs in the native environment ([Steps between the studies](05_training.md#steps-between-the-studies)).

Online W&B tracking needs `WANDB_API_KEY` in the environment or a readable `~/wandb_key.txt`; the worker passes it into the container.

Only the launcher uses `repo/` and Git; the worker verifies the tree against its snapshot without Git and records source commit, worktree digest, source tree and image digest with the job. Logs go to `runtime/logs/ml/<operation>-<jobid>.out` and `runtime/logs/ml/<operation>-<jobid>.err` (for example `train-<jobid>.out`, `artifacts-<jobid>.out`), written in append mode so a requeue never truncates them. Linking into run folders and empty files: [Reading the job log](05_training.md#reading-the-job-log). A link that cannot be made is a warning at the end of the `.err`; a job killed outright (SIGKILL, node loss) cannot link and leaves its logs in `runtime/logs/` only.

</details>

## Notebooks

One notebook per step, in workflow order. Each guide names its notebooks where they are used.

<details>
<summary>Notebook table</summary>

| Notebook | Step | Use |
| --- | --- | --- |
| [`01_eda_generation_inputs`](../notebooks/01_eda_generation_inputs.ipynb) | [Generation](03_generation.md) | Prepared Generation inputs before COMSOL: parameters, fields, schedules, design coverage, failures by parameter |
| [`02_eda_datasets`](../notebooks/02_eda_datasets.ipynb) | [Datasets](04_datasets.md) | Completed cases and Datasets of both tasks: states, static fields, schedules, target attainment, solver timing, numbers of the gate before the production set |
| [`03_component_checks`](../notebooks/03_component_checks.ipynb) | [Training](05_training.md) | Training-free component priors and physics checks on the COMSOL reference fields of one Train or validation membership |
| [`04_training_pipeline`](../notebooks/04_training_pipeline.ipynb) | [Training](05_training.md) | Training configurations, data roles, objectives, stage dependencies and saved runs (inspection only) |
| [`05_eval_overview`](../notebooks/05_eval_overview.ipynb) | [Evaluation](06_evaluation.md#overview-of-all-networks) | All finished runs of a track, compared by question |
| [`06_eval_comparison_models`](../notebooks/06_eval_comparison_models.ipynb) | [Evaluation](06_evaluation.md) | Two or more compatible saved runs |
| [`07_eval_single_model`](../notebooks/07_eval_single_model.ipynb) | [Evaluation](06_evaluation.md) | One saved run, and the heating plans of all drying runs |

</details>

## Notebooks on compute nodes

Notebooks are viewers and light orchestration; scientific cells need a kernel on an allocated compute node. Selecting an interpreter or opening a notebook on the login node does not move a running kernel. Check the kernel before running scientific cells; if its host cannot be verified, leave scientific cells unexecuted and use the CLI path inside an allocation.

<details>
<summary>Kernel check cell</summary>

```python
import os
import socket
import sys

print({
    "kernel_host": socket.getfqdn(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "python": sys.executable,
})
```

Compare host and job ID with the active allocation (`squeue --me`) and confirm the interpreter.

</details>
