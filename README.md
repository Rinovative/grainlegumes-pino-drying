# GrainLegumes-PINO-Drying: Neural Operators for Porous-Bed Airflow and Drying
### *Specialization Project 2 (VP2) – MSE Data Science, Spring 2026*

**Master of Science in Engineering – Major Data Science**  
**Eastern Switzerland University of Applied Sciences (OST)**  
**Author:** Rino M. Albertin  
**Supervisor:** Prof. Dr. Christoph Würsch

---

## 📌 Project Overview

Drying grain legumes in a fixed bed couples airflow, heat transport and moisture exchange between air and grain. This project studies **neural operators** as fast surrogates for the two-dimensional COMSOL reference model of that process.

The project extends [GrainLegumes-PINO-Airflow (VP1)](https://github.com/Rinovative/grainlegumes-pino-airflow) from steady airflow to transient drying. A steady Darcy–Brinkman solution supplies the airflow field; the transient model then evolves four coupled state fields over physical time:

$$
(T,\ \varphi,\ w_\mathrm{surf},\ w_\mathrm{int})_n,\ \text{airflow, porosity, material, inlet schedule}\ \longmapsto\ (T,\ \varphi,\ w_\mathrm{surf},\ w_\mathrm{int})_{n+1}
$$

with temperature $T$, relative gas humidity $\varphi$, surface grain moisture $w_\mathrm{surf}$ and internal grain moisture $w_\mathrm{int}$. Applied repeatedly, the learned step produces autonomous rollouts over the complete drying horizon.

The central research question is:

> How accurately and how stably can neural operators reproduce transient drying trajectories in heterogeneous porous beds, and how does the training protocol affect long autonomous rollouts?

<details>
<summary><strong>🎯 Research design and scope</strong></summary>

The project uses two learning tasks on one shared physical model:

1. **Steady flow**  
   The operator maps permeability κ, porosity ε and inlet pressure to pressure and velocity, `(κ, ε, p_bc) → (p, u, v)`. Supervised and physics-informed (PINO) variants carry the VP1 methodology into the new data pipeline.

2. **Transient drying**  
   The operator predicts the increment of the four state fields over one model step (optionally the next state itself). FNO, U-NO, RNO and U-RNO share one input contract, whose channels the config selects.

A drying training is one run in two parts: the first trains single steps from stored states (teacher forcing), the second goes on from the best state of the first with autonomous, self-fed rollouts ([one run in two parts](docs/05_training.md#one-run-in-two-parts)).

Material roles, parameter and material out-of-distribution designs and the reduced demo set are in the [maintained plans](docs/04_datasets.md#the-maintained-plans). The model is a two-dimensional porous continuum without resolved grains; airflow and drying are coupled sequentially.

</details>

<details>
<summary><strong>🧩 Pipeline</strong></summary>

- **Physical simulation:** scrambled Sobol designs, fixed per material and design kind (or an authored point list for chosen cases), set material properties, heterogeneous permeability and porosity fields, initial moisture and time-dependent inlet temperature and humidity. COMSOL 6.4 solves the steady airflow and the transient drying model for each case through Slurm. Every case retains its inputs, solver outcome, timing and provenance, including failed attempts. Material parameters carry their literature evidence in versioned configuration.
- **Datasets:** one Dataset plan requests physical cases, selects successful ones and fixes Train/validation/ID-test membership before any model is trained. Published Datasets are immutable and identified by their content; PyTorch shards provide the tensor representation shared by all architectures. Exact source snapshots allow a Dataset to be inspected and rebuilt.
- **Neural operators:** **FNO** and **U-NO** for both tasks, built on the `neuraloperator` library; **RNO** (recurrent neural operator) for transient sequences, with hidden state carried through a rollout; **U-RNO**, the project's U-NO with that memory on its coarsest layers, for transient sequences; **physics-informed losses** for steady flow: dimensionless Darcy–Brinkman residual, cross-section flux-balance and pressure-boundary terms with physical-grid or spectral derivatives.
- **Training framework:** architecture-first YAML configurations, validated before submission; train-only fitted scaling, reused unchanged for validation, test and inference; drying runs with a teacher-forced and a self-fed part under one budget of supervised transitions (optimisation time is reported separately); exact checkpoint continuation from saved configuration and state; Optuna studies that search the fastest network of each architecture within an error limit; a command that names the trainings before, between and after them ([steps](docs/05_training.md#steps-between-the-studies)); and Weights & Biases tracking.
- **Exploration and evaluation:** **EDA notebooks** for Generation inputs and completed cases (fields, schedules, parameter coverage, target attainment and solver timing); a **component-check notebook** with training-free priors from Train reference fields (derivative backend, crop, Fourier modes and padding, training stride, group-weighted loss shares of the scaled increments, and the physics residuals and balances of the references); **evaluation artifacts** with saved reference and predicted sequences for teacher-forced, autonomous and rolling-origin protocols; **evaluation notebooks** for one run or a comparison of compatible runs (physical-time and horizon error, field maps, physical plausibility, target time and surrogate speedup); explicit PDF export of the selected figure.

</details>

## 📄 Project Report

The [VP1 airflow report](docs/Albertin_2026_PINO_Airflow_PorousMedia.pdf) documents the steady methodology and results on which this project builds. Its [corrigendum](docs/Albertin_2026_PINO_Airflow_PorousMedia_corrigendum.md) lists what is wrong in the report and what this project does instead.

## 📊 Visualization

<p align="center">
  <img src="docs/figures/model_comparison_pressure.png" width="950" alt="VP1 steady pressure predictions compared with the reference solution">
</p>

<p align="center">
<em>
VP1 pressure-field comparison of supervised and physics-informed neural operators against the reference solution.
</em>
</p>

<details>
<summary><strong>Outlier-case inspection</strong></summary>

<p align="center">
  <img src="docs/figures/App_OutlierCase482PI-UNO.png" width="950" alt="VP1 PI-U-NO outlier-case diagnostic">
</p>

<p align="center">
<em>
VP1 field-level diagnostic of the best physics-informed model (PI-U-NO) on a challenging outlier case.
</em>
</p>

</details>

## 🧭 Data Flow Overview

```mermaid
flowchart LR
    P["Dataset plan"] --> G["Generation (COMSOL, Slurm)"]
    G --> S[("Source")]
    S --> D["Dataset (manifest, shards)"]
    D --> T["Training"]
    C["configs/03_learning"] --> T
    T --> R[("Artifacts")]
    R --> N["Notebooks"]
```

A Dataset fixes membership before architectures are compared. Each run records its configuration and seed.

## ⚙️ Execution on ICE

The maintained deployment is the OST ICE cluster: **Python 3.12** with native **COMSOL 6.4** for Generation, **Slurm** for all computation and **Apptainer** for training and evaluation. Open the project root in VS Code Remote SSH; code, research data and environments live in separate sibling folders. `pyproject.toml` and `uv.lock` define the dependencies; [container/Apptainer.def](container/Apptainer.def) defines the ML image. Details are in [Setup and execution](docs/01_setup_and_execution.md).

<details>
<summary><strong>1. Set up the project</strong></summary>

Create the project root, clone into `repo/`, provision the native environment inside a CPU allocation and probe the environment and the ML container. The probe needs the image `runtime/containers/grainlegumes-pino-drying.sif` first: `slurm_ml.sh` refuses to submit without it and no script builds it, so build it from `container/Apptainer.def` or place an existing one there ([image build](docs/01_setup_and_execution.md#environments)):

```bash
mkdir -p grainlegumes-pino-drying/{storage,runtime}
cd grainlegumes-pino-drying
git clone https://github.com/Rinovative/grainlegumes-pino-drying.git repo
cd repo
srun --partition standard --cpus-per-task 2 --mem 8G --time 01:00:00 \
  bash scripts/provision_native.sh
../runtime/venvs/native/bin/python --version
./scripts/generation --help
./scripts/slurm_ml.sh --mode cpu --partition standard --cpus-per-task 2 \
  --mem 4G --time 00:10:00 probe
```

</details>

2. Preview the Dataset plan (writes nothing), then run it on the login node: the run freezes the source and submits its own CPU driver job; rerun the identical command until it publishes ([Datasets](docs/04_datasets.md#normal-workflow)):

```bash
../runtime/venvs/native/bin/python -m src.datasets.dataset_packages run \
  configs/02_datasets/transient_drying/lentil_chickpea__ood_kidney_bean.yaml --dry-run
../runtime/venvs/native/bin/python -m src.datasets.dataset_packages run \
  configs/02_datasets/transient_drying/lentil_chickpea__ood_kidney_bean.yaml
```

3. Train one architecture on the published Dataset (the share `training.normal_share` of `training.length` teacher-forced, the rest self-fed; `--length` replaces the length, see [Training](docs/05_training.md#one-run-in-two-parts)):

```bash
./scripts/slurm_ml.sh --mode gpu --partition gpu --cpus-per-task 4 \
  --mem 32G --time 04:00:00 --gres gpu:rtx6000ada:1 train \
  configs/03_learning/transient_drying/networks/fno.yaml \
  --train-dataset DATASET_ID
```

`DATASET_ID` is the computed Dataset name printed by the preview (the directory below `storage/02_datasets/<task>/`). The resource options above are optional and show the GPU defaults; every default of `slurm_ml.sh` is in [ML jobs](docs/01_setup_and_execution.md#ml-jobs), and `--dry-run` of the Dataset command is off by default ([run options](docs/04_datasets.md#small-runs-and-run-options)).

4. Build the evaluation artifacts of each completed run and each held-out role you want to evaluate; training builds none, and the notebooks only read published artifacts ([Build artifacts](docs/06_evaluation.md#build-artifacts)):

```bash
./scripts/slurm_ml.sh artifacts --run-dir RUN_DIRECTORY --split id --split material_ood
```

5. Open `notebooks/05_eval_overview.ipynb` to compare all finished runs, then `notebooks/06_eval_comparison_models.ipynb` or `notebooks/07_eval_single_model.ipynb` on a compute-node kernel.

The [documentation index](docs/README.md) lists all guides in reading order; the [register of scientific decisions](docs/08_scientific_decisions.md) gives every scientific choice with its reason on one page.

## 📂 Repository Structure

The checkout lives in `repo/`. The sibling `storage/` holds physical Sources, Datasets and Experiments, each level named from its content ([storage map](docs/01_setup_and_execution.md#storage-map)); `runtime/` holds environments, containers, caches and job logs.

<details>
<summary><strong>Show repository structure</strong></summary>

```text
.
├── .github/workflows/
│   └── quality.yml               # Lint, format, type, notebook and test checks
├── configs/
│   ├── README.md                 # Which config you edit for what, and how often
│   ├── 01_generation/
│   │   ├── execution.yaml        # Slurm resources, timeouts, retention
│   │   ├── physical_model/       # Grid, parameters, materials, operation, task profiles, bibliography
│   │   ├── replays/              # Stored drying cases solved again with one variant (mesh, solver, tolerance, inlet pressure, heating)
│   │   └── transient_drying_corner_test.yaml  # Point-list Source of the transient corner test
│   ├── 02_datasets/              # Dataset plans per task (materials, roles, design counts, seed)
│   └── 03_learning/
│       ├── steady_flow/          # Shared base.yaml, networks, physics loss and search space
│       └── transient_drying/     # Shared base.yaml, networks, physics loss and search space
├── container/
│   └── Apptainer.def             # ML container definition
├── docs/                         # Documentation index (README.md), guides 01–08, VP1 report and corrigendum, figures
├── notebooks/
│   ├── 01_eda_generation_inputs.ipynb    # Generation inputs before COMSOL
│   ├── 02_eda_datasets.ipynb             # Completed cases and Datasets
│   ├── 03_component_checks.ipynb         # Training-free component priors and physics checks of reference fields
│   ├── 04_training_pipeline.ipynb        # Training plans and saved runs
│   ├── 05_eval_overview.ipynb            # All finished runs of a track
│   ├── 06_eval_comparison_models.ipynb   # Compatible saved runs
│   ├── 07_eval_single_model.ipynb        # One saved run, and its heating plans
│   └── xx_plot_standard.ipynb            # Development reference: plot catalog on synthetic inputs
├── scripts/
│   ├── provision_native.sh       # Native environment from uv.lock
│   ├── generation                # Generation CLI entry point
│   ├── generation_node.sh        # Node-side Generation entry for Slurm jobs
│   ├── generation_replay.sh      # Stored drying cases solved again with one variant: submits itself from a frozen source tree
│   ├── generation_prerequisites.sh  # Shared prerequisite diagnostics for Generation scripts
│   ├── slurm_ml.sh               # Slurm wrapper for training, studies and everything that runs on a finished network
│   ├── slurm_ml_worker.sh        # Job-side ML worker: verifies the tree, runs the operation
│   ├── apptainer_exec.sh         # Run a command inside the ML container
│   ├── source_fingerprint.py     # Source snapshots and restore
│   └── check_notebooks.py        # Notebook structure and cleared-state check
├── simulation/
│   ├── steady_flow/              # COMSOL airflow template and digest
│   └── transient_drying/         # COMSOL drying templates (data, full Newton solver) and digests
├── src/
│   ├── common/                   # Paths, identity and shared persistence
│   ├── domain/                   # Fields, equations and task contracts
│   ├── generation/               # Case sampling, COMSOL execution and Sources
│   ├── datasets/                 # Dataset selection, splits and PT shards
│   ├── experiments/              # Configuration, run orchestration and tracking
│   ├── learning/                 # Models, losses, training and inference
│   └── analysis/                 # EDA, evaluation artifacts and presentation
├── tests/                        # Contract and lifecycle tests per subsystem
├── LICENSE.md
├── README.md
├── pyproject.toml                # Package and dependency definition
└── uv.lock                       # Locked dependencies
```

</details>

## 📄 License

This project is released under the [Apache License 2.0](LICENSE.md).

## 📚 References

- R. M. Albertin, **GrainLegumes-PINO-Airflow**, VP1 project report, OST, 2026. [PDF](docs/Albertin_2026_PINO_Airflow_PorousMedia.pdf)
- Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, and A. Anandkumar, **“Fourier Neural Operator for Parametric Partial Differential Equations”**, ICLR, 2021. [arXiv:2010.08895](https://arxiv.org/abs/2010.08895)
- M. A. Rahman, Z. E. Ross, and K. Azizzadenesheli, **“U-NO: U-shaped Neural Operators”**, 2022. [arXiv:2204.11127](https://arxiv.org/abs/2204.11127)
- M. Liu-Schiaffini, C. E. Singer, N. Kovachki, S. C. Leung, H. J. Bae, K. Azizzadenesheli, and A. Anandkumar, **“Tipping Point Forecasting in Non-Stationary Dynamics on Function Spaces”**, 2023. [arXiv:2308.08794](https://arxiv.org/abs/2308.08794)
- Z. Li, H. Zheng, N. Kovachki, D. Jin, H. Chen, B. Liu, K. Azizzadenesheli, and A. Anandkumar, **“Physics-Informed Neural Operator for Learning Partial Differential Equations”**, 2021. [arXiv:2111.03794](https://arxiv.org/abs/2111.03794)
- J. Kossaifi et al., **“A Library for Learning Neural Operators”**, 2024. [arXiv:2412.10354](https://arxiv.org/abs/2412.10354)
- Material and transport evidence: [Physical model and parameters](docs/02_physical_model.md) and `configs/01_generation/physical_model/sources.yaml`.
