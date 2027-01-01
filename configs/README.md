# Configurations

Every YAML file starts with a `# Role:` line that says what it controls and when you edit it. This page lists the files by how often you change them.

## What you edit

| Edit | Files | Controls | Guide |
| --- | --- | --- | --- |
| For every Dataset | `02_datasets/<task>/*.yaml` | Materials with their role (`id` or `ood`) and power-of-two counts per design kind (Train, validation, test, parameter OOD), the Generation `seed_base` and minimum success rate of one Dataset; case roles follow from the material role and the design kind (a test design is `id_test` for an ID material and `ood` for an OOD material), the domain profile and the Dataset name are computed; a run halves the validation cases per material into the half that chooses and the half that confirms ([Datasets](../docs/04_datasets.md#fixed-designs-and-case-roles)); `smoke.yaml` is the acceptance smoke and never edited | [Datasets](../docs/04_datasets.md) |
| Occasionally | `03_learning/<task>/networks/<kind>.yaml` | One complete experiment without physics loss per network, which `train` takes as it is: sizes, learning rate, sampling and memory batches that differ from the task base | [Training](../docs/05_training.md) |
| Rarely | `03_learning/<task>/physics.yaml` | The physics loss of the task: terms, derivatives, crop, warm-up and weights, which the component checks read and into which a physics study's selected weights go | [Training](../docs/05_training.md) |
| For an experiment of its own | `03_learning/<task>/experiments/<family>/<config name>.yaml` ([naming](#reading-a-config-name)); `cli_next_trainings` writes the folders `reference`, `drawn`, `ladder`, `swap`, `edge` and `compare`, whose files are never edited | The same content as a network file, under the computed name | [Training](../docs/05_training.md) |
| When a search range changes | `03_learning/<task>/search.yaml` | The one search space of the task, which every `optuna` study takes: the ranges of both parts of the search, common ones and those of each network, the size of a study, the error limit and how a short training is judged, the cost of each grid, the speed of the cards and the bounds that are justified for sure; `pilot`, `ladder` and `seeds` hold the numbers of the [steps between the studies](../docs/05_training.md#steps-between-the-studies). A range must hold the value of `networks/<kind>.yaml`; what a drawn value means in a config is stated in `src/experiments/tuning/experiments_tuning_space.py` | the comments in the file, [Optuna and tracking](../docs/05_training.md#optuna-and-tracking) |
| Occasionally | `03_learning/<task>/base.yaml` | Values every experiment and study of the task shares: seed, data, units per update, loss, optimizer, scheduler, training length, tracking | [Training](../docs/05_training.md) |
| When ranges, materials or OOD units change, before a production campaign | `01_generation/transient_drying_corner_test.yaml` | The transient corner test as a point-list Source campaign: per material a slow corner (coldest and most humid week, heater off, wettest bed, slowest kinetics) and a fast corner (hottest week, strongest and most rapidly changing heating), both at the lowest and the highest velocity, the slow one also at both ends of the permeability variation and at the steepest inlet profile, and six points with one OOD unit each; lentil adds the slow OOD kinetics and chickpea the loose OOD density, two records that the twins of the reduced plan do not reach, and kidney bean the largest ID spread of the heater rise; field pea, rapeseed and sunflower seed run the two corners at both velocities only (54 points in total). Every fast corner is expected to reach its target well before 168 h | [Point lists](../docs/03_generation.md#point-lists) |
| When cluster use changes | `01_generation/execution.yaml` | Slurm resources, timeouts, retries and retention of the Generation node jobs; no physics | [Generation](../docs/03_generation.md) |
| Only with new physical evidence or a deliberate model change | `01_generation/physical_model/` | The simulated physics: grid and time (`common.yaml`), parameter definitions (`registry.yaml`), bibliography (`sources.yaml`), weather, heater and start temperature (`fixed_bed.yaml`), bed and field statistics (`bed_fields.yaml`), one record per material (`materials/`), COMSOL template and exported fields per task (`profiles/`) | [Physical model](../docs/02_physical_model.md) |

## How the files combine

- A Generation campaign of chosen cases authors `sampling.kind: point_list` with its points instead of Sobol design sizes ([Point lists](../docs/03_generation.md#point-lists)); omitted values come from the `nominal` entries of `physical_model/`, which therefore also define such points.
- A Dataset plan names the Generation files it uses (six `physical_model/` files plus `execution.yaml`) and adds only what defines the Dataset; material records are found by family name in `physical_model/materials/`. A change in `physical_model/` reaches the Sources generated afterwards whose campaign uses the changed setting (a material record only those that list the material).
- An experiment names its task base with `base:` (every maintained file does; the loader also accepts a complete mapping without it) and states only what differs from it, such as the model, `optimizer.lr` and the physics settings; a test rejects a restated base value or a restated registered model default (`model_defaults`). A trial of a study stands on the same base, with the drawn values, the block `fixed` of `search.yaml` and, with physics loss, `physics.yaml` over it.
- Each file lists first what you change (model sizes, `optimizer.lr`, physics weights), then the rest.
- Values set in no file of the chain come from the code defaults of the keys the base does not state (`run.revision`; steady flow also the whole `loss.physics` block and `tracking.wandb.monitor.enabled` and `max_cases`; transient drying also `data.pin_memory`, `optimizer.betas` and `optimizer.second_moment_floor`) and from the model factory (the channel ratios and skip types of the FNO, U-NO, RNO and U-RNO, the FNO `implementation`, the RNO flags and the `memory` of the RNO and U-RNO, `carried`, which their network files state all the same); the evaluation metrics are always those of the task. The resolved run configuration records all of these. The U-NO and U-RNO `mode_ratio` (0.5) is a constructor fallback that the saved parameters do not hold.
- The drying physics loss starts at an hour of its own for each model step (`physics.yaml`), and its weights are calibrated on the U-NO for all networks.
- The run folder's config name is always computed from the values. A network file is named by its kind and takes the computed name when it is resolved; a file below `experiments/<family>/` must carry it as its stem (any other name is rejected). The family of a run is `networks` for a network file, else the folder below `experiments/`.
- The loader checks every experiment YAML, also one outside `configs/03_learning/` (the loader takes any path; `scripts/slurm_ml.sh` refuses a config outside the repository and storage roots); the trials of a study have no file and are exempt. Family and name appear in the run path.

<details>
<summary><strong>Naming enforcement and name length</strong></summary>

- The name is the model label, then one `__<token>-<value>` for every token whose settings the file itself sets (the file without `task` and `base`), except the settings the exclusion list below names; the task base supplies no token, so a value changed in `base.yaml` changes no suffix (it can change the model label, see the next bullet). A token that shows several leaves (`w`: the three target weights, `wu`: the three warm-up shares) needs all of them set together.
- A name that would be longer than 100 characters is `<model label>_<digest>` instead, with the first eight digits of the SHA-256 of the settings the file sets. The rule holds for every config, and a file with another name is refused with the right one, like any other.
- The model label reads the merged model parameters and the physics switch, so a base change of a model parameter renames each config whose label it changes; that is correct, because the model changes. [Reading a config name](#reading-a-config-name) lists every part of the model label and every token with the config key it shows; a maintained physics-informed config states `loss.physics.derivatives.kind` itself (a test; the loader's default is `physical`).
- A leaf that is neither shown by a token nor on the short exclusion list of that module (seed, revision, device, Dataset selection, loader and tracking settings, memory batches, the single admitted optimizer and warm-up kinds; length, units per update and scheduler kind go to the seed group) is refused with the key named.
- The run name adds the seed group; the stored identity digest decides a run's identity, never a name.
- Each path component (config name, seed group, study and trial folders) is at most 255 bytes, tested for every maintained config and a worst-case config; one that exceeds it is rejected at load with the byte count. The composed run name is a label (W&B display name, records), never one path component, and has no byte limit.

</details>

## Command-line options

Options override a file for one run without changing it; each is documented with its default in the guide of its workflow. An omitted option that overrides a config key leaves the config value in force: `--train-dataset` falls back to `data.train_dataset`, and a config that leaves it `null` needs the option. The other overrides of a config key in `train` do the same. The options of `optuna` name a study of `search.yaml` ([Optuna and tracking](../docs/05_training.md#optuna-and-tracking)). Through `scripts/slurm_ml.sh`, `--mode` sets the device of `train`, `rate-test`, `optuna`, `score` and `artifacts` (default `gpu`, passed as `--device cuda`; `cpu` as `--device cpu`) whatever `run.device` says. The resolved run configuration records the values used.

- Training, learning-rate tests, Optuna, scores, artifacts and probe (`scripts/slurm_ml.sh <resources> train|rate-test|optuna|score|artifacts|probe`, with `--mode`, `--partition`, `--cpus-per-task`, `--mem`, `--time`, `--gres`, all optional): [Training](../docs/05_training.md) and [Setup and execution](../docs/01_setup_and_execution.md#ml-jobs).
- Generation (`./scripts/generation run CONFIG`, `CONFIG` a Source campaign YAML): [Generation](../docs/03_generation.md).
- Dataset runs (`../runtime/venvs/native/bin/python -m src.datasets.dataset_packages run PLAN`, from `repo/`): [Datasets](../docs/04_datasets.md).

## Reading a config name

A config name reads `<model label>__<token>-<value>__...`. For example `pi-fno_m128x205_h64_l3_p0p1__fd__w-0p1-10-10__wu-0p167__lr-3p9em4` is a physics-informed FNO with 128 Fourier modes along y and 205 along x, 64 hidden channels, 3 layers and 10 % domain padding, finite-difference physics derivatives, physics target weights 0.1, 10 and 10 that ramp up over the first sixth of the budget, and learning rate 3.9e-4. Numbers write `p` for the decimal point and `minus` for a sign; a nonzero magnitude below 0.01 or of 1000 or more reads in exponent form, the shortest mantissa, `e` (`em` for a negative exponent) and the exponent without leading zeros (`3p9em4` is 3.9e-4, `1em3` is 0.001, `1e4` is 10000, `2p5e3` is 2500), integers included, while 0.01 to below 1000 stays positional (`0p01`, `0p495`, `168`, `999`). A list joins its values with `-`, and a boolean reads `yes` or `no`. Setting values are rounded to three significant digits and an integral value stays exact; two configs whose values render to the same name collide, and the second is refused at allocation. Model-label numbers (except the U-NO mode ratio, three decimals) and every value in hours (a leaf ending in `_h`: `t0`, the `dt` model steps, `win`, `roll`) skip that three-digit rounding and keep all their digits. The tables follow the name order. `_TOKENS` in `src/experiments/config/experiments_config_naming.py` is authoritative, and a test keeps the token table equal to it.

### Model label

| Part | Meaning | Config key |
| --- | --- | --- |
| `pi-` | physics loss on | `loss.physics.enabled` |
| `fno`, `uno`, `rno`, `urno` | model kind | `model.kind` |
| `m<Y>x<X>` | Fourier modes along y and x | `model.params.n_modes` (FNO, RNO); `model.params.modes_y`, `modes_x` (U-NO, U-RNO) |
| `h<N>` | hidden channels | `model.params.hidden_channels` |
| `l<N>` | FNO and RNO only: layers | `model.params.n_layers` |
| `u<H>-<M>`, `u<H>-<M>-e` | U-NO and U-RNO only: halvings and middle layers of the U shape, `-e` with one more layer each on the own grid at entrance and exit (`u2-3` has 7 layers, `u2-3-e` 9) | `model.params.halvings`, `middle_layers`, `end_layers` |
| `p<D>` | mean domain padding per side as a share of the bed length (`p0p1` is 10 %, `p0` none) | `model.params.domain_padding` |
| `r<R>` | U-NO and U-RNO only: mode ratio, three decimals | `model.params.mode_ratio` |
| `__<param>-<value>` | any other model parameter that differs from the model factory default, `_` written as `-`, such as `__memory-erased` (not a `null` value, the channel counts or the RNO `candidate_activation`) | `model.params.<param>` |
| `__fd`, `__spec` | physics derivatives: finite differences on the grid (second-order centred inside, third-order one-sided at the edges), or spectral with Fourier continuation | `loss.physics.derivatives.kind` (`physical`, `spectral`) |

<details>
<summary><strong>Setting tokens</strong></summary>

| Token | Meaning | Config key |
| --- | --- | --- |
| `crop` | physics interior crop in grid cells | `loss.physics.interior_crop` |
| `ts` | transient physics time scheme (`trapezoid`, `backward-euler`) | `loss.physics.time_scheme` |
| `chi` | transient vapour storage with (1) or without (0) its temperature part | `loss.physics.chi` |
| `t0` | transient physics start time in hours per model step, ascending, `off` where the step never counts (`t0-1x3-4x12-8xoff`): transitions of a step starting before its hour add zero to every physics term | `loss.physics.start_h` |
| `w` | physics target weights in the task's term order: steady momentum, continuity and boundary; transient heat, vapour, surface water, internal water, total water and boundary; one number when all rendered values are equal | `loss.physics.<term>.target` |
| `wu` | physics warm-up as a share of the training length (`wu-0p2` ramps over its first fifth), same rule | `loss.physics.<term>.warmup.budget_share` |
| `lw` | data loss weight | `loss.data.weight` |
| `stride` | grid stride of training, scaling fit and checkpoint selection | `data.spatial_stride` |
| `cg` | stride and share of every coarser grid that Train items are drawn on, ascending (`cg-2x0p5-5x0p2`: half on every 2nd, a fifth on every 5th stored node) | `data.coarse_shares` |
| `dt` | transient model steps in hours, ascending whatever order the file lists them in (`dt-0p25-1` trains on 0.25 h and 1 h steps) | `data.time_steps_h` |
| `dts` | every model step and its share of the supervised transitions, ascending (`dts-1x0p2-4x0p8`: 20 % on 1 h, 80 % on 4 h steps) | `data.time_step_shares` |
| `sub` | Train subset per ID material | `data.train_subset` |
| `fref` | steady per-case reference the flow is learned relative to (`pressure`, `permeability`) | `data.flow_reference` |
| `mir` | left-right mirroring of the drawn Train units | `data.mirror` |
| `out` | what the transient network predicts (`increment`, `state`) | `model.output` |
| `nnw` | transient hard bound of non-negative grain water | `model.nonnegative_water` |
| `lr` | learning rate | `optimizer.lr` |
| `wd` | weight decay | `optimizer.weight_decay` |
| `betas` | AdamW betas | `optimizer.betas` |
| `eps` | second-moment floor | `optimizer.second_moment_floor` |
| `schf` | plateau factor | `scheduler.factor` |
| `schp` | plateau patience in validation points | `scheduler.patience` |
| `ema` | decay of the averaged weights | `training.weight_average` |
| `det` | deterministic algorithms | `run.deterministic` |
| `pres` | whether the transient network sees the pressure field | `model_inputs.pressure` |
| `eqd` | whether the transient network sees the distance of the surface water to equilibrium | `model_inputs.equilibrium_distance` |
| `kin` | transient kinetics as drawn scalars (`drawn`) or as the two rates of the equations at 35 °C, the reference temperature `T_kin_ref` (`rates`); the activation energy `E_a` is an input beside either, while `isotherm_factor` and `dT_init` are none and act through the equilibrium water and the start state | `model_inputs.kinetics` |
| `tcond` | transient temporal conditioning | `temporal.temporal_conditioning.kind` |
| `obj` | selection objective | `evaluation.objective.id` |
| `smp` | items of the drying's normal part (`one-step-transition`, `trajectory`) | `temporal.sampling.mode` |
| `win` | memory window of a recurrent network in the normal part in hours (`win-32` is a 32 h window) | `temporal.sampling.rollout_length_h` |
| `ssn` | strength of the start-state noise in the normal part | `training.start_state_noise` |
| `ns` | share of the length that the normal part trains (`ns-1`: no rollout part) | `training.normal_share` |
| `roll` | self-fed window of the rollout part in hours | `training.rollout.length_h` |
| `rlr` | start rate of the rollout part as a factor on `optimizer.lr` | `training.rollout.lr_scale` |

The length (`training.length`), the units per update (`training.units_per_update`) and the scheduler kind (`scheduler.kind`) have no config-name token: the seed group of every training run names them, authored or inherited (see below; an Optuna trial lives in its study folder instead).

</details>

The run name adds the seed group `__seed-<N>__n-<L>__k-<k>__sch-<schedule>` (the length in cases, in drying in supervised transitions; units per update; `cosine` or `reduce-on-plateau`) and an optional `__rev-<label>` ([Results layout](../docs/05_training.md#results-layout)); Optuna trial folders are explained under [Optuna and tracking](../docs/05_training.md#optuna-and-tracking).

## Keys a config chain must state

The code holds no default for what a task's `base.yaml` owns: a chain (the experiment or trial merged over its base) that omits one of these keys, or states a key no section has, is rejected with the section's path and the keys concerned. Two model parameters are the exception: `norm` and `channel_mlp_expansion` stand in both bases with neuraloperator's defaults (`null`, 0.5), which the model factory also holds, so that a name shows only another value. Everything else in a base is optional and falls back as described above.

<details>
<summary><strong>Required keys per task</strong></summary>

| Keys | Steady flow | Transient drying |
| --- | --- | --- |
| Task and model | `task`, `model.kind`, the family's sizes (FNO `n_modes`, `hidden_channels`, `n_layers`; U-NO `modes_x`, `modes_y`, `hidden_channels`, `halvings`, `middle_layers`, `end_layers`), `model.params.positional_embedding`, `model.params.domain_padding` | the same, the RNO's `n_modes`, `hidden_channels`, `n_layers` and `candidate_activation`, `model.output` (`increment` or `state`) and `model.nonnegative_water`; the U-RNO states the U-NO's sizes |
| Run | `run.seed`, `run.device`, `run.deterministic` | the same |
| Data | `data.train_dataset` (`null` needs `--train-dataset`), `data.material_ood_datasets` (`[]` for none), `data.train_subset`, `data.evaluation_batch_size`, `data.num_workers`, `data.pin_memory`, `data.persistent_workers`, `data.spatial_stride` (1: full grid), `data.coarse_shares` (`null`: every item on that grid), `data.flow_reference` (`pressure` or `permeability`, [Scaling and grid](../docs/05_training.md#scaling-and-grid)), `data.mirror` | the same without `data.pin_memory` and `data.flow_reference` (the latter refused), plus `data.time_steps_h` (model steps in hours) and `data.time_step_shares` (`null`: every item of every step); steady flow refuses both |
| Transient inputs | none | `model_inputs.pressure`, `model_inputs.equilibrium_distance`, `model_inputs.kinetics` ([Inputs, scaling and grid](../docs/05_training.md#inputs-scaling-and-grid)), `temporal.temporal_conditioning`, `temporal.sampling` (`mode: one_step_transition`; the RNO and U-RNO `mode: trajectory` with `rollout_length_h`) |
| Loss | `loss.data.weight` | `loss.data.weight`, `loss.physics.enabled`; with `enabled: true` also `derivatives.kind`, `interior_crop`, `time_scheme`, `chi`, `start_h` (hours, or `null` for never, per model step named as in `data.time_step_shares`, for every trained step; other steps are dropped) and the six `<term>_weight` blocks with `target` and `warmup` (`kind`, `budget_share`), none of which has a code default |
| Objective | `evaluation.objective.id` | the same |
| Optimizer | `optimizer.kind`, `optimizer.lr`, `optimizer.weight_decay`, `optimizer.betas`, `optimizer.second_moment_floor` | `optimizer.kind`, `optimizer.lr`, `optimizer.weight_decay` |
| Scheduler | `scheduler.kind` (`cosine`; `reduce_on_plateau` adds `factor` and `patience`) | the same |
| Training | `training.length` (cases), `training.units_per_update`, `training.memory_batch`, `training.weight_average` (`null`: none) | the same with `training.length` in supervised transitions, plus `training.normal_share` (in (0, 1]; 1: no rollout part), `training.start_state_noise` (0: none) and `training.rollout` with `length_h`, `lr_scale` and `memory_batch`, stated also without a rollout part |
| Tracking | `tracking.wandb.mode`, `tracking.wandb.workflow` | `tracking.wandb.mode`, `tracking.wandb.workflow`, `tracking.wandb.monitor.enabled`, `tracking.wandb.monitor.max_cases` |

</details>

## Seeds

| Seed | Where | Value |
| --- | --- | --- |
| Generation `seed_base` | `02_datasets/<task>/*.yaml` | one per plan: airflow 1000 (production), 1100 (reduced), 1200 (smoke); drying 2000 (production), 2100 (reduced), 2200 (smoke), 2300 (`pilot.yaml`) and 2400 (corner test), so no case of one plan enters the Dataset of another; every design seed derives from it, the design recipe, the material and the design kind (parameter-OOD twins take the test design), so there is no split seed |
| Learning `run.seed` | `03_learning/<task>/base.yaml` | 11; `train --seed N` keeps the config name (and with it the W&B group `<family>/<config name>`) and the layout parent and lands in `seed-N__n-L__k-k__sch-S` |
| Reference network of the pilot, full trainings that choose, comparison and everything after it | `03_learning/<task>/search.yaml`, block `seeds` | 12 and 13 after `run.seed`; 21 and 22; 31 to 35. The tens digit is the step: 1 for pilot and search, 2 for ladder, swap and edge, 3 for the comparison. A seed named twice is refused, because a result that chose a network would flatter it in the next step |
| Sampler of a study | `src/experiments/tuning/experiments_tuning_study.py` | 11, derived per study and number of stored trials, so a continued study draws anew; its trials train with `run.seed` |
