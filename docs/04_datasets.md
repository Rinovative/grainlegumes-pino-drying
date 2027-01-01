# Datasets

A Dataset is the fixed set of physical cases a model is trained and evaluated on. For both tasks, one Dataset plan requests a number of points from fixed Sobol designs per material and design kind, runs Generation, selects successful cases, fixes the case roles from the design kinds and publishes the tensor payload. Training configurations only reference the published Dataset; run seeds never repartition it.

[Documentation index](README.md)

## Normal workflow

Steady flow has three plans and transient drying four under `configs/02_datasets/<task>/` (see *The maintained plans*). The examples use the reduced transient plan `configs/02_datasets/transient_drying/lentil_chickpea__ood_kidney_bean.yaml`; every plan runs the same way.

1. Preview the effective plan. The preview writes nothing and starts no solver work; it prints the computed Dataset name (`dataset`) and its `directory` below `storage/`:

   ```bash
   ../runtime/venvs/native/bin/python -m src.datasets.dataset_packages run \
     configs/02_datasets/transient_drying/lentil_chickpea__ood_kidney_bean.yaml --dry-run
   ```

2. Run the same command without `--dry-run` on the login node. It freezes the source (see [Generation](03_generation.md)), submits its own driver job and prints the job as JSON (`status`, `job_id`, `tree_id`, `log_path`):

   ```bash
   ../runtime/venvs/native/bin/python -m src.datasets.dataset_packages run \
     configs/02_datasets/transient_drying/lentil_chickpea__ood_kidney_bean.yaml
   ```

3. Rerun the identical command until it publishes; each run submits a new driver that continues the campaign.
4. Inspect the publication (`inspect` takes the task directory and the Dataset name):

   ```bash
   ../runtime/venvs/native/bin/python -m src.datasets.dataset_packages inspect transient_drying DATASET_ID
   ```

   It lists the ordered Source cases, the case roles, the original plan command with its overrides, and the Source plans, code snapshot and environment the Dataset came from. Use the plain Dataset name in the training configuration (`data.train_dataset`) or with `--train-dataset`; the task comes from the configuration.

Notebooks: [`01_eda_generation_inputs`](../notebooks/01_eda_generation_inputs.ipynb) shows the prepared inputs and failures by parameter while a plan runs; [`02_eda_datasets`](../notebooks/02_eda_datasets.ipynb) shows completed cases and published Datasets, and one table per Dataset with the numbers of the [gate before the production set](08_scientific_decisions.md#datasets-and-splits) beside their limits.

<details>
<summary>Driver job, log and summary</summary>

- Do not start the command inside an allocation; freezing is refused there. The freeze always includes uncommitted changes of the checkout: they are bound as an exact snapshot ([source snapshots](07_reproducibility_and_validation.md#source-snapshots-and-frozen-trees)), so no option is needed to admit them.
- The driver job runs from the frozen source tree in a fixed modest CPU allocation (2 CPUs, `8G`; `--driver-partition standard` or `long`, `--driver-time 06:00:00`) and writes `runtime/logs/datasets/dataset-TASK-JOB_ID.log`. It runs the COMSOL cases as job steps of its Generation node jobs ([Generation](03_generation.md#campaign-driver)) and assembles the Dataset afterwards; its two CPUs stay free for coordination. Its wall limit is independent of the node jobs and of the physical horizon.
- The driver log shows numbered stage lines (`[n/N] <stage>`, then `... done in <duration>`) and, while cases run, a live board on a state change and one compact line per running case every minute: the state, simulated time, solver step and failure counts and the time since the last update (no percentage, no estimate), and for a failed case its reason and replacement.
- The driver log stays in `runtime/logs/datasets/` and is hard-linked into the Generation campaign's `<campaign>/_record/logs/`, never into the Dataset folder, which is immutable after publication.
- Every case that changes its group first gets one timestamped line `case <material>/<case>: <old> -> <new> (<reason>)`; a failed case whose detail (reason, decision or replacement) changes gets the line `case <material>/<case>: failed (<new>; was <old>)`.
- The log ends with a summary: `DATASET COMPLETE` with the published folder, contents, split and failures, or `STAGED` when cases are still pending, or `FAILED: <stage>: <message>` with the command to run `Next:`. The Dataset and its tensor payload are published once enough cases have succeeded.

</details>

## Forecast before a release

The project's own solvers predict, for every case a transient plan will simulate, whether the bed reaches its target within the horizon, before COMSOL runs. The command resolves the planned cases like a Dataset run, parameter-OOD twins and held-out materials included, builds each case's inputs in the node's temporary folder, and solves the airflow on the full grid and the drying with the `accurate` setting of `classical_solvers.drying`. It belongs in a CPU allocation: a case takes about 10 to 30 s and 0.7 GB per worker.

```bash
srun --partition=standard --cpus-per-task=32 --mem=48G --time=01:00:00 \
  ../runtime/venvs/native/bin/python -m src.experiments.cli.cli_forecast_drying \
  configs/02_datasets/transient_drying/lentil_chickpea__ood_kidney_bean.yaml --workers 32
```

It prints per material and design kind the planned, refused, failed and unfinished cases and the unfinished share of the solved ones, and writes `forecast.csv` (one row per case) and `forecast.json` (plan name, campaign digest, solver setting, code commit, counts) to `storage/03_experiments/transient_drying/<dataset>/analysis/forecast/<campaign digest, 12 characters>/`. A forecast is never replaced: the same digest is refused.

With `--compare FOLDER`, the folder of a built Dataset or of a Source of the same plan, an existing forecast is read (else solved first) and joined with COMSOL by material and case ID. The output lists, with the drying times of both sides, every case where the two disagree on reaching the target, that lacks a result on one side or whose inputs differ, and per material the median and largest absolute difference of the drying time over the cases both finish.

## The maintained plans

A plan names each material with its role and the number of points it takes from each of the material's designs.

<details>
<summary>Plan keys</summary>

The loader accepts exactly these keys:

```yaml
# Role: <one line>. Edit: <one line>.
schema_kind: dataset_plan
task: steady_flow
materials:  # Plan order = name order. Counts per design kind, each a power of two; an OOD material draws from its own test design.
  lentil: {role: id, train: 512, validation: 128, test: 128, parameter_ood: 128}
  kidney_bean: {role: ood, test: 128}
generation:
  seed_base: 1000
  minimum_success_rate: 0.9
  sources_config: configs/01_generation/physical_model/sources.yaml
  # registry_config, common_config, operations_config, bed_fields_config, profile_config, execution_config
```

A material with role `id` needs `train`, `validation` and `test` and may add `parameter_ood`; a material with role `ood` takes only `test`. Every count is an integer power of two (1, 2, 4, …). The domain profile is derived: `reference_range`, or `reference_and_parameter_extension` when any material has `parameter_ood`.

A plan names no OOD units: the `parameter_ood` cases take every eligible unit of the registry in turn (see *Parameter OOD, twins and balance* below).

</details>

Counts read Train/validation/test/parameter OOD.

| Plan (s = 0.9 throughout) | Transient | Steady |
| --- | --- | --- |
| `smoke.yaml`: acceptance smoke ([Reproducibility and validation](07_reproducibility_and_validation.md#acceptance-smoke)) | `seed_base` 2200: lentil and chickpea 1/1/1/1 each; kidney_bean OOD 2 | `seed_base` 1200: same counts |
| `lentil_chickpea__ood_kidney_bean.yaml`: reduced set (demo size) | `seed_base` 2100: lentil 32/8/8, chickpea 32/8/8/32; kidney_bean OOD 16 | `seed_base` 1100: lentil 512/64/128, chickpea 512/64/128/32; kidney_bean OOD 128 |
| `lentil_chickpea_kidney_bean__ood_field_pea_rapeseed_sunflower_seed.yaml` (production plan) | `seed_base` 2000: lentil, chickpea, kidney_bean 512/128/128/128 each; field_pea, rapeseed, sunflower_seed OOD 128 each; 3072 cases | `seed_base` 1000: lentil, chickpea, kidney_bean 512/128/128/128 each; field_pea, rapeseed, sunflower_seed OOD 128 each; 3072 cases |
| `pilot.yaml`: transient-only pilot before the production set | `seed_base` 2300: lentil, chickpea, kidney_bean 2/1/1 each (no parameter OOD) | none |

The minimum success rate s and its evidence are in [Failed solves](08_scientific_decisions.md#datasets-and-splits). Names are computed ([Names and identity](#names-and-identity)).

### Fixed designs and case roles

Every material has one design each for `train`, `validation` and `test` per task; the designs are fixed scrambled Sobol sequences ([Sampling](02_physical_model.md#sampling)). The design kind `parameter_ood` has no sequence of its own: its cases are twins of the test design. A count N requests points 0 to N − 1. The first n requested design points of a material are the same points in every Dataset plan with the same design definition and seed base; the realized membership follows the recorded outcomes, so a failed point is replaced by a later candidate. Every maintained plan and the transient corner test has its own seed base, so no design point of a smoke, reduced or pilot plan is a production case, and nothing learned from them has seen a production test case; a test checks that the seed bases differ.

Case roles follow from the design kinds, not from a random split:

```mermaid
flowchart LR
  D1[train design] --> R1[train] --> C1[fitting and scaling]
  D2[validation design] --> R2[validation]
  R2 -->|first half per material| C2[selection and scheduler]
  R2 -->|second half| C4[confirmation of the chosen network]
  D3[test design of ID material] --> R3[id_test] --> C3[evaluation only]
  D3 -->|twins with one unit outside its range| R4[parameter_ood] --> C3
  D5[test design of OOD material] --> R5[ood] --> C3
```

Train keeps the stored order: a Train subset of size N is the first N cases of the published Train membership of each material (primaries in design order, then replacements), so Train subsets of one Dataset are nested and form a learning curve (`data.train_subset`, see *Evaluation Datasets and Train subsets*). Roles apply to whole cases, before a run forms temporal pairs from them.

The Dataset knows one `validation` role; a run's split halves it per ID material in stored order. The first ⌈n/2⌉ of the n validation cases are the split's `validation` role, which alone chooses checkpoints and trials; the rest are its `confirmation` role, seen by no choice and held out like the test roles ([Run scores](06_evaluation.md#run-scores)). With one validation case per material, as in the smoke and pilot plans, nothing is left to confirm. The validation points during training read only the first 16 cases per material of the choosing half (all of them where it holds fewer), for both tasks; the split's `validation` role still names the whole half, on which a finished run is scored.

<details>
<summary>Parameter OOD, twins and balance</summary>

A parameter-OOD case shows how much an error grows when one quantity leaves its range, so it is a pair with a test case that differs in this quantity alone. Case i of a material is the twin of its test design point i mod n_test and moves unit i mod n of the n eligible units outside its range: every coordinate with an OOD tail, the inlet form and the coupled records (`density_calibration`, `two_compartment_kinetics`; transient only), in registry order. That is 18 units in steady flow and 40 in transient drying, so the 128 cases per material of the production plans give 7 to 8 pairs per unit in steady flow and 3 to 4 in transient drying. The reduced plans have 32 twins of chickpea alone, so the units run before the production set: every unit in steady flow and the first 32 of the 40 in transient drying (16 cases at each of two materials would reach only 16). The cases of a unit with two tails or records take them in turn, the lower (loose, slow) one first. What a twin shares with its base case, and which transient unit leaves some base cases no support, is in [Sampling](02_physical_model.md#sampling).

A twin counts only with its partner, a successful case of the test design; while that case is undecided, a solved twin waits and is neither selected nor replaced. A twin that fails, whose inputs are refused before a solve or whose base case failed is replaced by the same unit and tail on the next test point that a successful case, original or replacement, solved and that has no twin of this unit and tail yet, so the published pairs stay balanced over units and tails. Where no such point is left, the Source completes without that pair and the Dataset holds one twin less than its name requests. `inspect` counts per material, unit and tail the pairs of which the Dataset itself holds both cases, out of the twin slots of its Source, and says what the Source shows of each missing one: no test point left (only for a slot recorded as exhausted), not in this Dataset, or not decided. The driver's closing summary names the missing ones. A count at which the turns over test points and units would repeat a base point, unit and tail is refused.

The manifest carries the pairing in the design evidence of each twin (`source_case_identities[].design.twin`), and the case metadata repeats it as `twin` beside the case parameters: `base_design_kind` and `base_design_index`, `base_case_id` (the Source's case ID of the successful base case), `unit`, `tail` and `value` (the drawn value). A plan's Dataset holds every twin together with its base case; `base_case_id` is empty only for a twin of a failed base case that an `exact` selection names. The outcome evidence names the unit and tail of every twin candidate (`ood_unit`, `ood_tail`) and marks a slot without a further test point (`exhausted`). A twin whose base case is still undecided cannot be admitted yet, and a case whose reservation records another OOD selection than its generated payload is refused.

Scrambled Sobol points have their balance properties for power-of-two prefixes, which the counts enforce. Replacements take further points of the same design, so a design with failures holds points 0 to N − 1 without the failed ones plus the next points, and its balance property no longer holds exactly.

</details>

### Failed cases and replacements

Each count is both the number of design points requested and the target number of successful cases of that material and design kind. A terminally failed candidate is replaced as long as the material's success rate can still reach `generation.minimum_success_rate` s; rule, bound and commands are in [Generation](03_generation.md#replacements).

<details>
<summary>Dataset-side summary and the solver-success population</summary>

- Replacement is the next unused point of the same design (N, N + 1, …; for a twin the next solved test point not yet used with its unit and tail), ordered by `candidate_position`; it records `parent_failed_case_id`. The one-sided 95 % Clopper–Pearson bound is `beta.ppf(0.95, k + 1, n - k)` (k successes of n decided candidates, 1 while all succeeded); once n ≥ 1 and it falls below s, the material stops (at s = 0.9 two failures without a success: bound 0.78).
- s is one number with 0 < s ≤ 1 per material, part of the authored plan; it changes neither the Dataset name nor the seeds. Lowering it is `amend-replacements … --material M --minimum-success-rate S --reason TEXT`; a lowering applies to the material as a whole. `fail-case` declares other failures ([Generation](03_generation.md#failures-and-continuation)).
- Without `--max-admission-cases` the admission limit is derived: 181 for the reduced transient plan and 1802 for the reduced steady plan.
- A blocked campaign names the material, k/n, the bound and s, with two ways out: a new Source (`--new-source --revision LABEL`) or `amend-replacements` and the same plan command. Combining the cases of the old and the new Source needs the selection `exact` (see *Case selection*), because `design_order` rejects more than one Source.

The Dataset describes the solver-success population, selected from the sampled design plus its replacements, not the full original design domain. Replacing failures does not undo the selection by success, so the failures are reported rather than hidden. The manifest binds this evidence (`source_outcomes`): per contributing Source and original batch its minimum success rate with every later lowering and its reason and the final k, n and whether the batch stopped, the counts of original-candidate failures per material, and a table of every candidate (origin, target slot, parent failed case, outcome, failure stage, class and reason code). `inspect` prints the original-candidate failure rate per material and k/n against s. Rates and counts belong in any report of results obtained on the Dataset. To see where in the design the failures lie, each completed Source writes `cases.csv` (one row per candidate with its outcome, typed reason, runtime and every sampled parameter), and the section «Failures by parameter» of [Generation-input EDA](../notebooks/01_eda_generation_inputs.ipynb) plots every terminal candidate at its sampled values per material, coloured by reason; both show recorded association, not cause.

</details>

### Case selection

`design_order` takes the requested successes of each material and design kind from the Source alone; `exact` lists source cases explicitly.

<details>
<summary>design_order and exact</summary>

`design_order` chooses from cases that already succeeded. For each material and design kind it requires enough successes, orders them as Generation does (the design's original points by point index, then its replacements by `candidate_position`) and takes the requested number, for twins less the slots without a further test point. A Source holds at most as many successes per design as its success target, which a plan sets to the requested count, so the selection takes every success of the Source that fills a slot. No seed takes part: the membership, its order and the case roles follow from the Source alone. A plan always requests the whole designs of its Source. A hand-written request names the Source and the counts, never the cases, which are resolved from the Source once; it may take a part of the designs, but not with twins: a part of the test or the twin design could take a twin without its base case, so a request with `parameter_ood` for less than both complete designs of a material is refused. `exact` selection instead lists the source cases explicitly and may combine Sources; a twin it lists without its base case counts as no pair. A Dataset never holds the same physical input or simulation twice. Both selections admit only Sources of the current Sobol design, because a Dataset takes its case roles from the design kinds: a Source whose frozen `design_recipe` is not `scrambled_sobol_single_sequence_v3` is refused with `ValueError` naming the Source and its recipe before any of its cases is listed or read, whether a pick, a case reference or a `design_order` request names it. A Source plan that records no recipe is already refused by Generation's frozen-plan reader, also with a `ValueError` naming the Source.

</details>

## Small runs and run options

A small run uses its own plan, such as `smoke.yaml`: its plan states its own small counts, so it never needs a count override. Explicit options change execution, or the transient horizon, without editing the plan. Repeat the same complete command, overrides included, to continue a run.

<details>
<summary>Options and example</summary>

The smoke plan with a four-hour horizon on one node job:

```bash
../runtime/venvs/native/bin/python -m src.datasets.dataset_packages run \
  configs/02_datasets/transient_drying/smoke.yaml \
  --duration-hours 4 --node-jobs 1 --max-admission-cases 20 --cores-per-case 8 --dry-run
```

| Option | Effect | Default when omitted |
| --- | --- | --- |
| `PLAN` | Dataset plan YAML | required, no default |
| `--dry-run` | Read-only effective plan; no Source admission, no scientific writes | off: the run submits its driver job |
| `--duration-hours H` | Physical horizon of a transient-drying plan; changes the physical output domain and must contain a whole number of output intervals (1 h in the maintained `common.yaml`, so whole hours there; any other value is refused). A steady-flow plan has no horizon and refuses it at plan admission | none: the horizon `time` of `configs/01_generation/physical_model/common.yaml` applies |
| `--revision LABEL` | Appends `__rev-LABEL` to the computed Dataset name, for a deliberately separate Dataset of the same plan; the Source keeps its default name (a compatible completed default Source is reused, an absent or incomplete one is prepared or resumed under it). The label uses lowercase letters and digits joined by single `-`, `_` or `+` | none: no revision token in the name |
| `--new-source` | Only together with `--revision LABEL` (else exit 2): the Source is `<default Source name>__rev-LABEL` and its cases are simulated afresh with licensed COMSOL. Use it when the producer science changed; the preview then says that the Source is simulated afresh | off: the default Source is reused |
| `--max-admission-cases N` | Distinct fresh solver candidates, recorded and fixed as given; without it the campaign records no cap and derives it from the sum over the original batches of the count plus the failures it tolerates at the batch's current minimum success rate, so it grows when a rate is lowered ([Generation](03_generation.md#replacements)) | none: derived from the plan rates as described |
| `--node-jobs N` | Concurrent node jobs (1 to 4; a per-user cluster-share cap; the COMSOL batch licence counts once per user); with `--cores-per-case` it caps the concurrent cases ([Generation](03_generation.md)) | `run.node_jobs` of `configs/01_generation/execution.yaml` |
| `--cores-per-case N` | CPUs per case | `run.cores_per_case` of `execution.yaml` |
| `--case-timeout-seconds S` | Solver runtime limit (integer seconds) | `run.timeout_seconds` of `execution.yaml` |
| `--no-retry` | Turns the licence wait off | off: `rules.license_wait.enabled` of `execution.yaml` (`true`) applies |
| `--driver-partition P` | Driver job partition (`standard` or `long`); not part of the Dataset identity | `standard` |
| `--driver-time T` | Driver job wall limit `[D-]HH:MM:SS`; the 2 CPUs and `8G` are fixed; not part of the Dataset identity | `06:00:00` |
| `--continue-with-current-code` | Continue an existing campaign with the current code instead of the source tree it is bound to (recorded as a new execution epoch) | off: an existing campaign continues in its bound source tree |

`inspect TASK DATASET_ID` takes two required arguments and two options: `--storage-root PATH` (default: the project's sibling `storage/`, or `STORAGE_ROOT`) and `--json` (default: off, a readable report; with it the complete inspection evidence as JSON).

Seeds, counts, grid and solver settings stay as authored. The run above is named `lentil-train1-val1-test1-pood1+chickpea-train1-val1-test1-pood1+kidney-bean-ood2__ref-param-ext__sobol3-seed-2200__h-4`, so it never collides with the smoke Dataset at the configured horizon.

</details>

## What a Dataset contains

```text
storage/02_datasets/<task>/<dataset>/
  dataset_manifest.json       # ordered Sources, representation, material roles, case roles, payload digests
  dataset.json                # transient: case index (Source locators, stored clock, schedule digest)
  transient_pt_shards/        # transient: stored cases, the training payload
    receipt.json              # shard files with SHA-256, size and time, and the place of every case, bound by the manifest
    shard_*.pt
  dataset.pt                  # steady flow: tensor payload
storage/02_datasets/.state/   # build locks and the identity registry (identities/)
```

The payload file names are fixed; the Dataset name only names the directory.

<details>
<summary>Manifest, publication and receipt</summary>

The manifest owns the selection, exact Source evidence with each case's design kind and point, the Source outcome evidence (replacement policy and all candidate outcomes), material roles and the case roles derived from them (`case_partition`: `train`, `validation`, `id_test`, `parameter_ood`, `ood`), and the counts of its view: `sample_count` and `transition_count` (always 0) for steady flow, `case_count` and `regular_state_count` (the stored regular states of all cases) for transient drying. A steady-flow Dataset stores all its cases in one tensor payload; a transient Dataset stores cases, not samples (see *Transient stored cases*).

For both tasks the manifest and the complete payload (index and shards, or the tensor payload) are built and validated in a staging folder under `.state/` and published together in one atomic rename: a Dataset folder is complete or absent, and an interrupted build leaves nothing published. The shards are built before the manifest, which binds the payload digest (`payload_sha256`) and, for transient drying, the digest of the shard receipt (`derived_payload_sha256`, `null` for steady flow); the one manifest validator refuses changed payload or receipt bytes for both tasks. Nothing is added to a published folder afterwards: the Dataset driver's log stays in `runtime/logs/` and the campaign's `_record/logs/`. The receipt records each shard's file name, SHA-256, size and modification time and the shard and position of every case. A plan that finds its Dataset published hashes the payload and admits every shard by the receipt (see *Readers* below) before it reuses it; a damaged Dataset is refused, never repaired. A lost Dataset that is published again holds the same payload and shards, but its receipt digest is new, because the files carry new times.

</details>

### Transient stored cases

A transient Dataset fixes no model step: it stores every regular state of each case with its physical time and the case's inlet schedule, and one Dataset serves every model step that is a whole multiple of its stored interval (all times in hours).

<details>
<summary>Case index, PT shards, readers and the runtime view</summary>

- **Case index** (`dataset.json`, schema `dataset_transient_case_index`): the Dataset's configured horizon and stored interval (`stored_interval_h`), `case_count`, `regular_state_count`, and per case its Source locator and hashes, identities, material, `stored_state_count` (regular states, the exact stop excluded), `stored_interval_h`, `t_stop_exact`, `irregular_stop_time` and `inlet_schedule_sha256` (digest of the schedule nodes). Every Source of a Dataset shares one horizon and one stored interval of at least one minute (finer clocks are refused, so distinct model steps stay distinguishable in float32); its stored times must be a regular clock from zero at the configured interval, and its schedule nodes must increase strictly and cover every stored time and the exact stop. That the exact stop lies strictly between the last regular time and the next time of that clock is checked by Generation when it publishes the Source.
- **PT shards** (`shard_*.pt`): one entry per case with `states` (float32 `[S, 4, Y, X]`), `state_time` (float64 `[S]`), `static`, `scalars` (float32 `[9]`: `r_surf_0`, `r_int_surf`, `f_surf`, `E_a`, `A_osw`, `B_osw`, `C_osw`, `k_gr`, `cp_gr_dry`), `T_amb`, `schedule_nodes` (float64 `[K, 3]`: `t`, `T_in_bc`, `omega_in_bc`, the startup-ramp node included, so a stored time needs no schedule row of its own), the exact stop (time and state, or both empty) and its index record. Under `views` a case repeats its states, static fields and exact-stop state on every 2nd, 5th, 10th and 25th node (the last holds 11 x 17 nodes), each contiguous in the file, so an item on a coarser grid reads only its own bytes; this takes about 30 % more storage. A stride that does not tile the grid is left out. The views are exact copies of the strided full grid; the Source HDF5 stays the authority. Shards hold no pairs and no boundary rows.
- **Readers**: `read_stored_transient_case` (canonical Source HDF5) and `stored_case_from_shard` (PT shard) both return the step-independent `StoredTransientCase` in a spatial view; the exact stop is diagnostic and never a regular state. The values of a case (finite, schedule order and coverage) are checked when it is read from its Source for publication. A shard reader checks files only: the receipt's bytes against the manifest, and each shard's size and modification time against the receipt. A shard whose size or time differs, for example after a copy without its times, is hashed once per process and refused unless its bytes match the recorded SHA-256; copy a Dataset with its times (`cp -p`, `rsync -a`) to avoid that.
- **Runtime view**: a model-facing transient view names its model steps (`time_steps_h`), each a whole multiple of the Dataset's stored interval. A case takes part at every step it has a transition of, in Train and in validation, whose means are taken per step over the cases that have it; the start line of a training counts the shorter ones, and a step without any case is refused. A stored view serves the run's grid when its stride is stored, any other stride is cut out of the full grid. The Train loader reads two microbatches ahead in a background thread. Every stored regular state with a target one step later is the origin of a training pair; windows and whole trajectories run along one offset chain of a step, never across chains, and validation and evaluation trajectories use the chain from 0 h. Boundary rows (the seven step fields: inlet temperature and humidity ratio at both ends, `T_amb`, and the exact step means of both inlet primitives) are computed from the case's schedule nodes for the pair actually formed.
- **Another schema**: an index or receipt of another schema or transient contract is refused with the instruction to republish; republication reads the admitted Source HDF5 files and needs no COMSOL.

</details>

### Names and identity

The Dataset name is computed from the resolved plan, never authored; identical content under another name is refused. The revision rule is in [Reproducibility and validation](07_reproducibility_and_validation.md#revision-rule).

<details>
<summary>Name format, Source name and identity digest</summary>

The name is `<material>-train<a>-val<b>-test<c>[-pood<d>]` for each ID material (its Train, validation, test and optional parameter-OOD counts) or `<material>-ood<n>` for a held-out material, joined by `+` in plan order, then `__<domain>` (`ref-range` for `reference_range`, `ref-param-ext` for `reference_and_parameter_extension`), the design recipe with its seed base as `__sobol3-seed-<seed_base>`, for transient drying a `--duration-hours` horizon that differs from the one configured in the common config as `__h-<hours>` (`4` as `h-4`; a decimal point is written `p`, so 4.5 would be `h-4p5`, valid only where the output interval divides it; the configured horizon belongs to the simulation definition and adds no token), and optionally `__rev-<label>`. A different count, horizon or plan therefore changes the name. The counts are those the plan requests, for every role; the manifest and `inspect` state the real number of cases, which is lower for twins where test points ran out. The steady production plan is named `lentil-train512-val128-test128-pood128+chickpea-train512-val128-test128-pood128+kidney-bean-train512-val128-test128-pood128+field-pea-ood128+rapeseed-ood128+sunflower-seed-ood128__ref-param-ext__sobol3-seed-1000` (211 bytes, below the 255-byte path-component limit; transient 208).

The physical Source name is computed from the plan the same way Generation names an unrevised campaign: `<material>-<n>...` per material in registry order with its design sizes in design-kind order (`-<test>` for an OOD material, `-<train>-<validation>-<test>[-<parameter_ood>]` for an ID material), joined by `+`, then `__<domain>`, the same recipe and seed token and for transient drying `__h-<hours>` only when the horizon differs from the configured one (`...__h-4` for `--duration-hours 4`), never authored. The Source name is shorter than the Dataset name because Generation appends material, design kind and replacement number to it in its batch locators, which must also fit one path component (production plan, steady: Source name 154 bytes, longest locator 216). A deviating horizon is therefore another Source with the same seeds and needs no revision. `--revision LABEL` names only the Dataset and keeps this Source name (a compatible completed Source is reused). With `--new-source` as well the Source becomes that name plus `__rev-LABEL` and owns its own solver runs instead of continuing the default Source. The label changes only the Source name and storage locator: Generation seeds, batch identities and the scientific campaign digest stay those of the plan without it.

Dataset identity under the revision rule:

- The same name with identical content reuses the publication after admitting it like a full load (payload bytes and, for transient drying, every PT shard); a damaged publication is refused, never rebuilt in place.
- Different content under an occupied name is refused; pass `--revision LABEL` to keep a deliberately separate Dataset (for example after a converter fix). Changed producer science additionally needs `--new-source`, because only that simulates a Source again.
- Identical content under another name is refused (`Identical Dataset content already exists as <task>/<name>; use that name`), so a Dataset exists once. A `--revision` label alone does not make identical content new.

The internal scientific digest binds the ordered Source cases with their design provenance (Generation `seed_base`, design recipe, design kind, point position and replacement origin of every case, and hence the counts), grid, channel and conversion contracts, material roles and the case roles derived from the design kinds, and the recorded conversion digest. There is no split seed: the same Source cases with the same material roles always give the same membership. The Source's campaign digest binds `seed_base`, the design kinds and counts per material, the design recipe and the allocation of the parameter-OOD twins over the registry's units. The converter implementation is recorded evidence: reading a Dataset never compares it with the running converter, and a converter fix that changes the conversion projection is a new Dataset (`--revision`; see [Code identity](07_reproducibility_and_validation.md#code-identity)). Names, file paths and Git HEAD are provenance, not identity. A registry below `02_datasets/.state/identities/` maps each digest to its Dataset directory; an entry whose directory no longer exists is replaced. Physical Sources carry no Dataset roles, and the Source name never contains a role; a revision label appears in the Source name only with `--new-source`. Details are in [Reproducibility and validation](07_reproducibility_and_validation.md).

</details>

### Evaluation Datasets and Train subsets

A Dataset declares the held-out roles `material_ood` (held-out material families, optionally more Datasets via `data.material_ood_datasets`) and `parameter_ood`, which the explicit artifact step evaluates separately; training never evaluates them. `data.train_subset` trains on the first N Train cases per ID material.

<details>
<summary>OOD roles and the Train subset</summary>

Besides validation (which training evaluates for checkpoint selection), confirmation (the other half of the Dataset's validation cases, which training never evaluates) and ID-test, a run's split holds two separate OOD roles, the same way for both tasks; training evaluates neither ID-test nor either OOD role, and each of these three is evaluated once released by the explicit artifact step ([Build artifacts](06_evaluation.md#build-artifacts)); confirmation has no artifact and is evaluated by `cli_score_runs --role confirmation` alone ([Run scores](06_evaluation.md#run-scores)). `material_ood` holds the training Dataset's `ood` cases (held-out material families) plus the `ood` cases of every Dataset listed in `data.material_ood_datasets`; `parameter_ood` holds only the training Dataset's `parameter_ood` cases (its ID materials outside the parameter support). An empty role is not evaluated: it produces no metrics, analysis folder or W&B panel. The run's split records each Dataset of a role as its own part with its identity, cases, membership digest and evaluation assignment ([Reproducibility and validation](07_reproducibility_and_validation.md#runs-and-publication)). For both tasks, a `material_ood` case whose material the Train cases use is rejected (this family-holdout rule does not apply to `parameter_ood`, which holds ID materials by design), a Train, validation or ID-test case from a parameter-OOD design is rejected, and no two roles or parts may share a physical source case (the same case input or simulation). When a run is reopened for inference or artifacts, each split part must match the current manifest's identity and fixed partition (the `validation` and `confirmation` parts hold exactly their half of the validation cases, a `material_ood` part holds exactly its Dataset's `ood` cases, the `parameter_ood` part exactly the training Dataset's `parameter_ood` cases).

`data.train_subset` (`null` in both task base configs) trains on all Train cases; a power of two N trains on the first N cases of the published Train membership of every ID material (primaries in design order, then replacements), so a failed first point makes the subset of size one hold a later success. The Train scaling is fitted on that subset only, the split records `train_subset` and the subset membership, and the run's Dataset directory becomes `<dataset>__train-<N>` (runs and Optuna studies alike), so learning-curve runs on one Dataset never share a directory.

</details>
