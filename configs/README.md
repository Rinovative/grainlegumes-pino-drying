# Configurations

Every YAML file starts with a `# Role:` line that says what it controls and when you edit it. This page lists the files by how often you change them.

## What you edit

| Edit | Files | Controls | Guide |
| --- | --- | --- | --- |
| For every Dataset | `02_datasets/<task>/*.yaml` | Materials with their role (`id` or `ood`) and power-of-two counts per design kind (Train, validation, test, parameter OOD), the Generation `seed_base` and minimum success rate of one Dataset; case roles follow from the material role and the design kind (a test design is `id_test` for an ID material and `ood` for an OOD material), the domain profile and the Dataset name are computed; `smoke.yaml` is the acceptance smoke and never edited | [Datasets](../docs/04_datasets.md) |
| For every experiment | `03_learning/<task>/experiments/<family>/<config name>.yaml` ([naming](#reading-a-config-name)) | Model, loss and the training values that differ from the task base | [Training](../docs/05_training.md) |
| For every study | `03_learning/<task>/optuna/<study>.yaml` | Trial count, trial budget as a fraction of K, the pruner's start point, the fixed experiment values and the search space of one Optuna study | [Training](../docs/05_training.md) |
| Occasionally | `03_learning/<task>/base.yaml` | Values every experiment and study of the task shares: seed, data, units per update, loss, optimizer, scheduler, training budget, tracking | [Training](../docs/05_training.md) |
| When ranges, materials or OOD units change, before a production campaign | `01_generation/transient_drying_corner_test.yaml` | The transient corner test as a point-list Source campaign: per material a slow corner (coldest and most humid week, heater off, wettest bed, slowest kinetics) and a fast corner (hottest week, strongest and most rapidly changing heating), both at the lowest and the highest velocity, the slow one also at both ends of the permeability variation and at the steepest inlet profile, and six points with one OOD unit each; lentil adds the slow OOD kinetics and chickpea the loose OOD density, two records that the twins of the reduced plan do not reach, and kidney bean the largest ID spread of the heater rise; field pea, rapeseed and sunflower seed run the two corners at both velocities only (54 points in total). Every fast corner is expected to reach its target well before 168 h | [Point lists](../docs/03_generation.md#point-lists) |
| When cluster use changes | `01_generation/execution.yaml` | Slurm resources, timeouts, retries and retention of the Generation node jobs; no physics | [Generation](../docs/03_generation.md) |
| Only with new physical evidence or a deliberate model change | `01_generation/physical_model/` | The simulated physics: grid and time (`common.yaml`), parameter definitions (`registry.yaml`), bibliography (`sources.yaml`), weather, heater and start temperature (`fixed_bed.yaml`), bed and field statistics (`bed_fields.yaml`), one record per material (`materials/`), COMSOL template and exported fields per task (`profiles/`) | [Physical model](../docs/02_physical_model.md) |

## How the files combine

- A Generation campaign of chosen cases authors `sampling.kind: point_list` with its points instead of Sobol design sizes ([Point lists](../docs/03_generation.md#point-lists)); omitted values come from the `nominal` entries of `physical_model/`, which therefore also define such points.
- A Dataset plan names the Generation files it uses (six `physical_model/` files plus `execution.yaml`) and adds only what defines the Dataset; material records are found by family name in `physical_model/materials/`. A change in `physical_model/` reaches the Sources generated afterwards whose campaign uses the changed setting (a material record only those that list the material).
- An experiment or study names its task base with `base:` (every maintained file does; the loader also accepts a complete mapping without it) and states only what differs from it, such as the model, `optimizer.lr` and the physics settings; a test rejects a restated base value or a restated registered model default (`model_defaults`). The study's `experiment` block holds the search base values and the trial-only `tracking.wandb.workflow: optuna_trial`; its trials train `study.budget_fraction` of the budget K the chain states. A transient A0 study's experiment is the architecture's whole matched A0 -> {B, A1} plan on `base.yaml`: the study trains A0 alone, and its exported best config is again a whole plan.
- Each file lists first what you change (model sizes, `optimizer.lr`, physics weights; in a study `n_trials` and `search_space` before the experiment block), then the rest.
- Values set in no file of the chain come from the code defaults of the keys the base does not state (`run.revision`; steady flow also the whole `loss.physics` block and `tracking.wandb.monitor.enabled` and `max_cases`; transient drying also `data.pin_memory`, `temporal.sampling`, `optimizer.betas`, `optimizer.second_moment_floor` and the single-stage `training` constants) and from the model factory (the channel ratios and skip types of the FNO, U-NO, RNO and U-RNO, the FNO `implementation`, the RNO depth of 4 and flags); the evaluation metrics are always those of the task. The resolved run configuration records all of these. The U-NO and U-RNO `mode_ratio` (0.5) and, without `uno_scalings`, the scalings derived from its 5 or 7 layers are constructor fallbacks that the saved parameters do not hold.
- An experiment's folder below `experiments/` is its family and its file stem is its config name, which the loader computes and enforces (any other name is rejected). In the family `architecture_comparison` steady flow has a supervised and a physics-informed config per architecture (FNO, U-NO), transient drying a supervised and a physics-informed matched-plan config per architecture (FNO, U-NO, RNO, U-RNO); the four transient physics-informed configs share one physics block (term set, start weights and the 2 h physics start time of decision 245, calibrated on the U-NO). `scheduler_comparison` and `screening` serve the first steps of the experiment plan in both tasks, and the transient family `output_comparison` holds the U-NO that predicts the next state instead of the increment ([Steps](#steps-of-the-experiment-plan)).
- The loader checks every experiment YAML, also one outside `configs/03_learning/` (the loader takes any path; `scripts/slurm_ml.sh` refuses a config outside the repository and storage roots); Optuna studies and in-memory sources without a file are exempt, and the `optuna/` directory holds only studies (a file with an `experiment` block) and refuses an experiment. Family and name appear in the run path, and the stem of a study file is its study name.

<details>
<summary><strong>Naming enforcement and name length</strong></summary>

- The name is the model label, then one `__<token>-<value>` for every token whose shared, single-stage or A0 settings the file itself sets (the file without `task` and `base`), except the settings the exclusion list below names; the task base supplies no token, so a value changed in `base.yaml` changes no suffix (it can change the model label, see the next bullet). A token that shows several leaves (`w`: the three target weights, `wu`: the three warm-up shares) needs all of them set together.
- The model label reads the merged model parameters and the physics switch, so a base change of a model parameter renames each config whose label it changes; that is correct, because the model changes. [Reading a config name](#reading-a-config-name) lists every part of the model label and every token with the config key it shows; a maintained physics-informed config states `loss.physics.derivatives.kind` itself (a test; the loader's default is `physical`).
- The B/A1 leaves a matched plan file sets (except their memory batches, which no name shows) are not in the config name, because the config folder also holds A0 and a B edit must not rename it: they name the B/A1 pair folder instead.
- A leaf that is neither shown by a token nor on the short exclusion list of that module (seed, revision, device, Dataset selection, loader and tracking settings, memory batches, the single admitted optimizer and warm-up kinds, stage markers; budget epochs, units per update and scheduler kind go to the seed group) is refused with the key named.
- The run name adds seed, A0 epoch budget and the B/A1 pair; the stored identity digest decides a run's identity, never a name.
- Each path component (config name, seed group, pair folder, stage, study and trial folders) is at most 255 bytes, tested for every maintained config and a worst-case config; one that exceeds it is rejected at load with the byte count. The composed run name is a label (W&B display name, records), never one path component, and has no byte limit.

</details>

## Steps of the experiment plan

`CONFIG` is a file of the named family, `D` the Dataset and `K` the task's epoch budget: the one of `base.yaml` until S2 has chosen it, so every command states `--epochs`. The commands run through `scripts/slurm_ml.sh <resources>`. Drying commands add `--train-stages a0` where only A0 is trained.

| Step | Family | Command |
| --- | --- | --- |
| S1 schedule | `scheduler_comparison` (plateau); the cosine arm is the U-NO of `architecture_comparison` | `train CONFIG --train-dataset D --seed 9` and `19`, `--epochs` K/2; drying A0 alone |
| S2 budget | the U-NO with the schedule that won S1: cosine in `architecture_comparison`, plateau in `scheduler_comparison` | `train CONFIG --train-dataset D --seed 9` and `19`, `--epochs` K (its runs at K/2 are those of S1; twice K if it still gains); drying A0 alone |
| S3 screening | `screening`: 32 factorial runs and one centre file, listed in its `design.csv` | `train CONFIG --train-dataset D --epochs` K/8 rounded to a multiple of 3, at least 3 (one third of it for the steps 1, 2 and 4 h, see below); the centre file four times with `--seed 9`, `19`, `29`, `39`; drying A0 alone |
| S3 output (drying) | `output_comparison` (next state); the increment arm is the U-NO of `architecture_comparison` | `train CONFIG --train-dataset D --train-stages a0 --seed 9` and `19`, `--epochs` K/2 |
| S4 rollout (drying) | U-NO and PI-U-NO of `architecture_comparison` | `train CONFIG --train-dataset D --epochs` K/2 `--rollout-length-h` 8, 16 or 32 |
| S5 networks (drying) | `architecture_comparison` | `train CONFIG --train-dataset D --train-stages a0,b --epochs` K/2 |
| S6 exact values | `optuna/*.yaml`: the supervised studies (in drying of the networks S5 keeps), then the physics-weight studies of their twins; between them the best trials as configs in `shortlist` | `optuna STUDY --train-dataset D --epochs` K; a trial trains K/4 and the study refuses a broken number of passes, so round K up to a multiple of 4. Then the best trials of these supervised studies (4 steady, 8 drying in total) as `train CONFIG --train-dataset D --epochs` K/2 of the same K; drying A0 alone. How a trial becomes a config: [Study rules](../docs/05_training.md#optuna-and-tracking) |
| S7 final models, S8 learning curve | the selected configs in `architecture_comparison`; S8 copies with `data.train_subset` | `train CONFIG --train-dataset D --seed 9`, `19` and `29`, `--epochs` K |

<details>
<summary><strong>The screening design</strong></summary>

- `design.csv` has one row per run: the config name, one column per factor with its level, the seed and whether it is a centre run. The 32 factorial rows form a two-level design of resolution IV: every factor is low and high 16 times, and no main effect mixes with another one or with a two-factor interaction; the interactions the plan expects (9 in steady flow, 13 in drying) lie in different columns, each shared with interactions it does not expect. Everything that is no factor equals the maintained U-NO, with physics its twin. A test holds the files, the table and these two experiments together, so never edit one file alone. The files of seed 19 state `run.seed: 19`.
- **Mixed model steps.** A pass over the steps 1, 2 and 4 h holds more units than one at 1 h: with hourly states and an estimated mean duration of 79 h, a pass at 1 h holds about 5 060 transitions for the 64 Train cases of the reduced plan and 30 300 for the 384 of the production plan, over 1, 2 and 4 h about 14 900 and 89 500; 100 passes at 1 h are then 0.5 and 3.0 million transitions against 1.06 million in the December demo, whose states lay 15 min apart. Equal updates at the same k need 0.339 times the epochs. `--epochs` is a whole number: take K/8 rounded to a multiple of 3 (at least 3) for the 1 h runs and a third of it for the mixed ones, which then make 2 % fewer updates.
- **Coarsening** (steady flow) depends on the depth: 1/2 against 1/4 with 5 layers, 1/4 against 1/8 with 7. An eighth of the unpadded grid keeps 32 rows, so the four runs with 1/8 and 96 modes set `mode_ratio` to 1/3 (32 inner modes) instead of 0.495 (47).
- **`flow_reference`** (steady flow) is a factor like the others: the 16 files with `permeability` set `data.flow_reference`. The physics weights of the 8 of them that also have physics still hold the values calibrated for `pressure` and are calibrated anew before S3 ([Scaling and grid](../docs/05_training.md#scaling-and-grid) says why).
- **`inlet_pressure`** (steady flow) is one too: the 16 files with `full_height` set `data.inlet_pressure`. Every run of the screening trains on the full Train set.
- **Drying files** are complete matched plans because the loader requires B and A1, of which the screening trains neither; with a 4 h step B's curriculum starts at 4 h instead of 2 h, which is less than one call.
- **Noise** 0.17 is the one-step error of the demo U-NO in units of the increment's Train standard deviation (0.15 to 0.19 over the four states at 1 h).

</details>

<details>
<summary><strong>Where the study ranges differ from the plan</strong></summary>

The plan names its ranges per task, not per architecture. The studies of S6 search them except in these points. Weight decay, padding and normalization are decided in S3, so no study searches them.

- **Modes.** A study's space must hold the value its architecture is configured with. The drying FNO, U-NO and U-RNO therefore end at 64 modes along the flow instead of 60, which covers the planned end; across the flow the steady FNO keeps 160 beyond the planned 128 and the RNO 24 below the planned 32. The steady U-NO ends at 126 along the flow instead of 128, because its last layer gets 126 rows of the unpadded grid.
- **Widths and depths.** The planned 16 to 48 channels and 5 or 7 layers are the U-NO's. The FNO searches 32 and 64 channels: it is configured wider than the U-NO on purpose, at 64, the most its GPU probes admit. It has 3 or 4 layers in steady flow and 3 in drying. The RNO searches 16 and 24 channels with 2 or 3 layers, because 32 channels or 4 layers exceed the 85 % of the GPU memory a study may use.
- **Memory window of the RNO.** It ends at 32 h instead of 64 h. 32 h take 20 to 21 GiB per trajectory on a 48 GB card, so 64 h should exceed the 85 %; this is extrapolated, not measured. The U-RNO keeps 64 h until its own probe.
- **Coarsening 1/8.** The U-NO and U-RNO studies search 1/2 and 1/4 with 5 or 7 layers. Whether 1/8 joins them is decided after S3. It needs 7 layers, so such a study fixes the depth at 7, searches the coarsenings 2, 4 and 8 and cuts the modes to what an eighth of the grid holds; its comment names the values.

</details>

## Command-line options

Options override a file for one run without changing it; each is documented with its default in the guide of its workflow. An omitted option that overrides a config key leaves the config value in force: `--train-dataset` falls back to `data.train_dataset`, and a config that leaves it `null` needs the option. The other overrides of a config key in `train` and `optuna` do the same; `--train-stages` (all stages) and `--n-trials` (the trials left of `study.n_trials`) are invocation controls with their own defaults ([Training](../docs/05_training.md)). Through `scripts/slurm_ml.sh`, `--mode` sets the device of `train`, `optuna` and `artifacts` (default `gpu`, passed as `--device cuda`; `cpu` as `--device cpu`) whatever `run.device` says. The resolved run configuration records the values used.

- Training, Optuna, artifacts and probe (`scripts/slurm_ml.sh <resources> train|optuna|artifacts|probe`, with `--mode`, `--partition`, `--cpus-per-task`, `--mem`, `--time`, `--gres`, all optional): [Training](../docs/05_training.md) and [Setup and execution](../docs/01_setup_and_execution.md#ml-jobs).
- Generation (`./scripts/generation run CONFIG`, `CONFIG` a Source campaign YAML): [Generation](../docs/03_generation.md).
- Dataset runs (`../runtime/venvs/native/bin/python -m src.datasets.dataset_packages run PLAN`, from `repo/`): [Datasets](../docs/04_datasets.md).

## Reading a config name

A config name reads `<model label>__<token>-<value>__...`. For example `pi-fno_m128x160_h64_l3_p0p1__fd__w-0p1-10-10__wu-0p167__lr-3p9em4` is a physics-informed FNO with 128 Fourier modes along y and 160 along x, 64 hidden channels, 3 layers and 10 % domain padding, finite-difference physics derivatives, physics target weights 0.1, 10 and 10 that ramp up over the first sixth of the budget, and learning rate 3.9e-4. Numbers write `p` for the decimal point and `minus` for a sign; a nonzero magnitude below 0.01 or of 1000 or more reads in exponent form, the shortest mantissa, `e` (`em` for a negative exponent) and the exponent without leading zeros (`3p9em4` is 3.9e-4, `1em3` is 0.001, `1e4` is 10000, `2p5e3` is 2500), integers included, while 0.01 to below 1000 stays positional (`0p01`, `0p495`, `168`, `999`). A list joins its values with `-`, and a boolean reads `yes` or `no`. Setting and stage values (also those of the pair folder) are rounded to three significant digits and an integral value stays exact; two configs whose values render to the same name collide, and the second is refused at allocation. Model-label numbers (except the U-NO mode ratio, three decimals), every value in hours (a leaf ending in `_h`: `t0`, the `dt` model steps, rollout lengths, window strides and offsets and the curriculum lengths, but not its milestone fractions) and the fixed `rollout` and `lrs` values of a pair folder skip that three-digit rounding and keep all their digits. The tables follow the name order. `_TOKENS`, `_PAIR_TOKENS` and `_STAGE_LEAVES` in `src/experiments/config/experiments_config_naming.py` are authoritative, and a test keeps the token tables equal to them.

### Model label

| Part | Meaning | Config key |
| --- | --- | --- |
| `pi-` | physics loss on | `loss.physics.enabled` |
| `fno`, `uno`, `rno`, `urno` | model kind | `model.kind` |
| `m<Y>x<X>` | Fourier modes along y and x | `model.params.n_modes` (FNO, RNO); `model.params.modes_y`, `modes_x` (U-NO, U-RNO) |
| `h<N>` | hidden channels | `model.params.hidden_channels` |
| `l<N>` | layers | `model.params.n_layers` |
| `p<D>` | domain padding per side (`p0p1` is 10 %, `p0` none) | `model.params.domain_padding` |
| `s<...>` | U-NO and U-RNO only: the spatial scaling of each layer (0.5, 1 or 2), joined with `-`; 0.5 drops the `p` (`05`); `<Y>x<X>` when the two axes differ | `model.params.uno_scalings` |
| `r<R>` | U-NO and U-RNO only: mode ratio, three decimals | `model.params.mode_ratio` |
| `__<param>-<value>` | any other model parameter that differs from the model factory default, `_` written as `-` (not a `null` value, the channel counts or the RNO `candidate_activation`) | `model.params.<param>` |
| `__fd`, `__spec` | physics derivatives: finite differences on the grid (second-order centred inside, third-order one-sided at the edges), or spectral with Fourier continuation | `loss.physics.derivatives.kind` (`physical`, `spectral`) |

<details>
<summary><strong>Setting tokens</strong></summary>

| Token | Meaning | Config key |
| --- | --- | --- |
| `crop` | physics interior crop in grid cells | `loss.physics.interior_crop` |
| `ts` | transient physics time scheme (`trapezoid`, `backward-euler`) | `loss.physics.time_scheme` |
| `chi` | transient vapour storage with (1) or without (0) its temperature part | `loss.physics.chi` |
| `t0` | transient physics start time in hours: transitions starting earlier add zero to every physics term | `loss.physics.start_h` |
| `w` | physics target weights in the task's term order: steady momentum, continuity and boundary; transient heat, vapour, surface water, internal water, total water and boundary; one number when all rendered values are equal | `loss.physics.<term>.target` |
| `wu` | physics warm-up as a share of the stage budget (`wu-0p2` ramps over its first fifth), same rule | `loss.physics.<term>.warmup.budget_share` |
| `loss` | data loss kind | `loss.data.kind` |
| `lw` | data loss weight | `loss.data.weight` |
| `stride` | grid stride of training, scaling fit and checkpoint selection | `data.spatial_stride` |
| `dt` | transient model steps in hours, ascending whatever order the file lists them in (`dt-0p25-1` trains on 0.25 h and 1 h steps) | `data.time_steps_h` |
| `sub` | Train subset per ID material | `data.train_subset` |
| `fref` | steady per-case reference the flow is learned relative to (`pressure`, `permeability`) | `data.flow_reference` |
| `inlet` | rows on which the steady network sees the inlet pressure (`inlet-row`, `full-height`) | `data.inlet_pressure` |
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

The budget epochs (`training.budget_epochs`, `training.a0.budget_epochs`), the units per update (`training.units_per_update`) and the scheduler kind (`scheduler.kind`) have no config-name token: the seed group of every training run names them, authored or inherited (see below; an Optuna trial lives in its study folder instead).

</details>

<details>
<summary><strong>Stage tokens of a transient matched plan</strong></summary>

A stage token is the stage prefix plus a suffix, for example `a0smp` or `bws`. A0 tokens follow the setting tokens in the config name; B and A1 tokens name the pair folder. Durations are in hours, and so are their token values: a0rl-32 is a 32 h window, bws-0p5 a 0.5 h stride.

| Token | Meaning | Config key | Stages |
| --- | --- | --- | --- |
| `<stage>cur` | curriculum lengths in hours, then `-at-` and the milestone fractions when these are not equally spaced (only B draws self-fed rollouts) | `training.<stage>.curriculum.lengths_h`, `milestone_fractions` | `b` |
| `<stage>smp` | sampling mode | `training.<stage>.sampling.mode` | `a0`, `b`, `a1` |
| `<stage>rl` | rollout length in hours | `training.<stage>.sampling.rollout_length_h` | `a0`, `a1` (B: `rollout` below) |
| `<stage>ws` | window stride in hours | `training.<stage>.sampling.window_stride_h` | `a0`, `b`, `a1` |
| `<stage>wo` | window offset in hours | `training.<stage>.sampling.window_offset_h` | `a0`, `b`, `a1` |
| `<stage>lrs` | learning-rate scale | `training.<stage>.lr_scale` | `a0` (B and A1: the pair folder's `lrs` below) |
| `<stage>ssn` | strength of the start-state noise | `training.<stage>.start_state_noise` | `a0` |

The Stages column lists the tokens the code defines. A plan file authors only A0 `budget_epochs`, `sampling`, `start_state_noise` and `memory_batch`, B `sampling`, `curriculum`, `lr_scale` and `memory_batch`, and A1 `lr_scale`, `memory_batch` and `units_per_update`: A1 takes A0's sampling and A0 has no `lr_scale`, so the plan loader rejects those keys ([Training](../docs/05_training.md)).

</details>

<details>
<summary><strong>Pair folder</strong></summary>

The B/A1 pair folder sits beside `a0/` in the seed-group folder and reads `b-a1__rollout-<L>__lrs-<X>`, for example `b-a1__rollout-32__lrs-1__bsmp-rollout-window__bws-32__bwo-0` (59 bytes). It names no budget: B's K x N supervised transitions follow from A0's `budget_epochs` K, which the seed group names, and A1's from B's receipt. `rollout` is B's rollout length in hours `training.b.sampling.rollout_length_h` (or `--rollout-length-h`), and `lrs` the shared `lr_scale` of B and A1 (the token the stage tables give `lr_scale`), written `lrs-b-<X>__lrs-a1-<Y>` when they differ. Then follow the B/A1 tokens the plan file sets, and the B window stride, window offset or curriculum it inherits when that value differs from the one B's rollout implies (stride = rollout, offset 0, a curriculum that ends at the rollout with equally spaced milestones), so a `--rollout-length-h` run that rewrites an inherited value never shares a pair folder with the run that keeps it:

| Token | Meaning | Config key |
| --- | --- | --- |
| `b<suffix>`, `a1<suffix>` | the stage tokens above | `training.b.<leaf>`, `training.a1.<leaf>` |

An A1 whose own `training.a1.units_per_update` differs from the plan's k adds no token here: it has its own folder `a1k-<k>` in the pair folder, beside `b/` and `a1/`. The seed group keeps naming the k of A0 and B, so another k of A1 finds both again.

</details>

The run name adds the seed group `__seed-<N>__ep-<E>__k-<k>__sch-<schedule>` (budget epochs, A0's in a transient run; units per update; `cosine` or `reduce-on-plateau`), an optional `__rev-<label>`, the pair folder and the stage's folder, `a1k-<k>` for an A1 with its own k ([Results layout](../docs/05_training.md#results-layout)); Optuna trial folders are explained under [Optuna and tracking](../docs/05_training.md#optuna-and-tracking).

## Keys a config chain must state

The code holds no default for what a task's `base.yaml` owns: a chain (the experiment or study merged over its base) that omits one of these keys, or states a key no section has, is rejected with the section's path and the keys concerned. Two model parameters are the exception: `norm` and `channel_mlp_expansion` stand in both bases with neuraloperator's defaults (`null`, 0.5), which the model factory also holds, so that a name shows only another value. Everything else in a base is optional and falls back as described above.

<details>
<summary><strong>Required keys per task</strong></summary>

| Keys | Steady flow | Transient drying |
| --- | --- | --- |
| Task and model | `task`, `model.kind`, the family's sizes (FNO `n_modes`, `hidden_channels`, `n_layers`; U-NO `modes_x`, `modes_y`, `hidden_channels`, `n_layers`), `model.params.positional_embedding`, `model.params.domain_padding` | the same, the RNO's `n_modes`, `hidden_channels` and `candidate_activation`, `model.output` (`increment` or `state`) and `model.nonnegative_water`; the U-RNO states the U-NO's sizes |
| Run | `run.seed`, `run.device`, `run.deterministic` | the same |
| Data | `data.train_dataset` (`null` needs `--train-dataset`), `data.material_ood_datasets` (`[]` for none), `data.train_subset`, `data.evaluation_batch_size`, `data.num_workers`, `data.pin_memory`, `data.persistent_workers`, `data.spatial_stride` (1: full grid), `data.flow_reference` (`pressure` or `permeability`, [Scaling and grid](../docs/05_training.md#scaling-and-grid)), `data.inlet_pressure` (`inlet_row` or `full_height`, same section), `data.mirror` | the same without `data.pin_memory`, `data.flow_reference` and `data.inlet_pressure` (the last two refused), plus `data.time_steps_h` (model steps in hours; steady flow refuses it) |
| Transient inputs | none | `model_inputs.pressure`, `model_inputs.equilibrium_distance`, `model_inputs.kinetics` ([Inputs, scaling and grid](../docs/05_training.md#inputs-scaling-and-grid)), `temporal.temporal_conditioning` |
| Loss | `loss.data.kind`, `loss.data.weight` | `loss.data.kind`, `loss.data.weight`, `loss.physics.enabled`; with `enabled: true` also `derivatives.kind`, `interior_crop`, `time_scheme`, `chi`, `start_h` and the six `<term>_weight` blocks with `target` and `warmup` (`kind`, `budget_share`), none of which has a code default |
| Objective | `evaluation.objective.id` | the same |
| Optimizer | `optimizer.kind`, `optimizer.lr`, `optimizer.weight_decay`, `optimizer.betas`, `optimizer.second_moment_floor` | `optimizer.kind`, `optimizer.lr`, `optimizer.weight_decay` |
| Scheduler | `scheduler.kind` (`cosine`; `reduce_on_plateau` adds `factor` and `patience` and serves only the scheduler comparison) | the same |
| Training | `training.budget_epochs`, `training.units_per_update`, `training.memory_batch`, `training.weight_average` (`null`: none) | matched plan: `training.mode`, `training.units_per_update`, `training.weight_average`, `training.a0` with `budget_epochs` (K, one for every architecture) and `start_state_noise` (0: none), `training.b` with `sampling`, `curriculum` and `lr_scale`, `training.a1` with `lr_scale` and `units_per_update` (`null`: the plan's k); each experiment adds `training.a0.sampling`, which A1 takes, and `memory_batch` under `a0`, `b` and `a1` (an A0 study too, with the experiment's values, although it trains A0 alone), and only B has a curriculum |
| Tracking | `tracking.wandb.mode`, `tracking.wandb.workflow` | `tracking.wandb.mode`, `tracking.wandb.workflow`, `tracking.wandb.monitor.enabled`, `tracking.wandb.monitor.max_cases` |

An Optuna study states exactly `study.seed`, `study.n_trials`, `study.budget_fraction` and the pruner's start point `study.n_warmup_steps`, and `tracking.wandb.workflow: optuna_trial` in its experiment; a study that searches only `loss.physics` values also names its supervised experiment in `study.twin_of`. Each `search_space` entry states `name` and `kind` and, by kind, `values` (`categorical`) or `low` and `high`, optionally with `log: true` (`float`). The path `model.params.coarsening` (U-NO and U-RNO) exists only there: a trial's config and the exported best config hold the `uno_scalings` it gives ([Study rules](../docs/05_training.md#optuna-and-tracking)).

</details>

## Seeds

| Seed | Where | Value |
| --- | --- | --- |
| Generation `seed_base` | `02_datasets/<task>/*.yaml` | 9200 (transient) and 9300 (steady) in the production plans, 9260 and 9360 in the reduced and smoke plans, 9250 in the transient pilot plan `pilot.yaml`, so no case of another plan enters a production Dataset; every design seed derives from it, the design recipe, the material and the design kind (parameter-OOD twins take the test design), so there is no split seed |
| Learning `run.seed` | `03_learning/<task>/base.yaml` | 9 (19 in the screening files whose design row says so); the replicate runs use 9, 19 and 29 through `train --seed N`, which keeps the config name (and with it the W&B group `<family>/<config name>`) and the layout parent and lands in `seed-N__ep-E__k-k__sch-S` |
| Optuna `study.seed` | `03_learning/<task>/optuna/*.yaml` | 9 |
