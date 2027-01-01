# Generation

> **Normal entry point:** a Dataset plan run ([Datasets](04_datasets.md#normal-workflow)) resolves its `generation` block into one Source campaign.
> This guide explains what runs inside it, how cases fail and are replaced, and what a Source stores.
> Physics and sampling: [Physical model](02_physical_model.md). Learning data: [Datasets](04_datasets.md).
> Notebook: [`01_eda_generation_inputs`](../notebooks/01_eda_generation_inputs.ipynb) shows the prepared inputs, design coverage and failures by parameter.

[Documentation index](README.md)

## Campaign driver

A Dataset plan run is the campaign entry: it resolves the plan's `generation` block into one physical Source campaign and runs it through the driver and node jobs below. Sources carry no Train, validation, test or OOD roles. `./scripts/generation run CONFIG` starts the same driver for a campaign YAML (`schema_kind: generation_source_campaign`) without a Dataset; the repository ships one, the point-list Source of the transient corner test `configs/01_generation/transient_drying_corner_test.yaml` ([Point lists](#point-lists)). The resolved plan records the overrides and the effective values.

```mermaid
flowchart LR
  A["Login node: run or plan"] --> B["Freeze source"]
  B --> C["Driver job"]
  C --> D["Node jobs"]
  D --> E["Case steps"]
  E --> F["Slurm accounting"]
  F --> G{"Decision"}
  G -->|successful| C
  G -->|failed| H["Replacement"]
  H --> C
  G -.->|"unclassified"| I["fail-case"]
  I --> G
```

On the login node `run` freezes the source and submits the controller as its own CPU Slurm job (2 CPUs, 8 GB, `--driver-partition` `standard` or `long`, `--driver-time` default 06:00:00) that runs from the frozen tree, then prints the submission. `--dry-run` prints the resolved plan and checks execution readiness (node launcher, native imports and the COMSOL module) without starting work or freezing the source.

<details>
<summary>Printed submission</summary>

```json
{
  "job_id": "4711",
  "log_path": "RUNTIME/logs/generation/generation-transient_drying-4711.log",
  "status": "SUBMITTED",
  "tree_id": "COMMIT12-FINGERPRINT12"
}
```

</details>

Options of `run`: `--materials`, `--duration-hours`, `--revision`, `--max-admission-cases`, `--node-jobs`, `--cores-per-case`, `--case-timeout-seconds`, `--no-retry`, `--driver-partition`, `--driver-time`, `--continue-with-current-code`, `--dry-run`.

<details>
<summary>Options</summary>

| Option | Effect | Default when omitted |
| --- | --- | --- |
| `CONFIG` | Campaign YAML | required, no default |
| `--materials` | Material families (a subset of the campaign's; their design sizes stay as authored) | none: the campaign config's `materials` apply |
| `--duration-hours` | Physical output horizon; regular output intervals must stay exact. The inlet schedule keeps its knots: without an authored `schedule_time` a shorter horizon records the configured clock as `schedule_time`; authored `schedule_time` knots keep their clock and provenance, and a horizon past them is refused | none: the `time` horizon of `configs/01_generation/physical_model/common.yaml` applies |
| `--revision LABEL` | Source campaigns only: names the Source `SOURCE_NAME__rev-LABEL` beside the existing one when its science changed ([Revision rule](07_reproducibility_and_validation.md#revision-rule)) | none: no revision (unless the campaign config authors `revision`) |
| `--max-admission-cases` | Distinct fresh solver candidates, recorded and fixed; input preparation still covers the full design ([Replacements](#replacements)) | none: a standalone Sobol campaign records `run.max_admission_cases` of `execution.yaml` (4), a point-list run its roster size; a Dataset plan run derives it from the plan rates; a value below 1, or for a point list below its roster size, is refused |
| `--node-jobs` | Node-job slots the run may use (1 to 4; a per-user cap on the shared `standard` nodes); with `--cores-per-case` k it caps the concurrent cases at slots × floor(`site.cores_per_node`/k) | `run.node_jobs` of `execution.yaml` (3) |
| `--cores-per-case` | CPUs per case (k) | `run.cores_per_case` of `execution.yaml` (2) |
| `--case-timeout-seconds` | Solver runtime limit | `run.timeout_seconds` of `execution.yaml` (25200) |
| `--no-retry` | No licence wait: the first refused checkout fails the case | off: `rules.license_wait.enabled` of `execution.yaml` (`true`) applies |
| `--driver-partition` | Partition of the driver job (`standard`, `long`) | `standard` |
| `--driver-time` | Time limit `[D-]HH:MM:SS` of the driver job; the production campaign takes roughly 28 to 45 h with three node jobs, by the number of cases and the nodes and runs with `--driver-time 4-00:00:00` (see «Core count and timeout» under Driver and node jobs) | `06:00:00` |
| `--continue-with-current-code` | Continue an existing campaign with the current code instead of its bound source tree ([Source snapshots and frozen trees](07_reproducibility_and_validation.md#source-snapshots-and-frozen-trees)); refused with `--dry-run` | off: an existing campaign continues in its bound source tree |
| `--dry-run` | Print the plan and check readiness; start nothing | off: the run starts |

</details>

<details>
<summary><strong>Driver and node jobs</strong></summary>

- **Node-job slots:** one Slurm job per slot (`gen-seat-1` to `gen-seat-4`, Slurm singleton per user). A run uses the slots 1 to `run.node_jobs`; all Generation runs of the user share the four slots, so concurrent runs together hold at most four node jobs. Slurm picks a `standard` node with at least `site.cores_per_node` cores; node jobs are not exclusive, so the remaining CPUs of a larger node stay available to other jobs.
- **Node worker:** a generic worker inside each node job starts the cases as job steps of `cores_per_case` cores each, `site.cores_per_node // run.cores_per_case` at a time (32 // 2 = 16 with the shipped `execution.yaml`), and refills a free slot as soon as a step ends.
- **Dispatch:** the driver dispatches each case as a ticket into a node job and records the dispatch in `_record/execution/run.json` before the ticket exists. It reconciles every dispatch from the step's own Slurm accounting (state, exit code, times, node), so an out-of-memory or failed step is attributed to its case and a step that never started is dispatched again without consuming an attempt.
- **End of a node job:** when no case remains, the driver ends each node job with a stop ticket; an orphaned node job ends after 15 idle minutes.
- **Driver lifetime:** it runs until the campaign is complete, staged at its admission cap, or stopped by an error; its log is the `log_path`. Node jobs and `run.json` survive the driver, so rerunning the same command adopts the open node jobs and continues the campaign after an error or after the driver's time limit. A Slurm query (`squeue`, `sacct`, `sinfo`) that fails or does not answer is repeated every 30 s; a failure counts as an error when no repeat can start within 10 min, also in `status` and `cancel`.
- **Monitoring and cancel:** `status` (one line per node job) and `cancel RUN_ID [--force]` run on the login node at any time; `--force` is off by default (graceful cancellation). A cancellation is persisted before its `scancel` calls, so no later feed dispatches a case; an incomplete one says to run the same command again, and the driver ends once all node jobs have ended.
- **Core count and timeout:** `run.cores_per_case` is 2 (k = 2). It was chosen on 2026-12-11 from a measurement on the final transient template at k = 2, 4 and 8: k = 2 gives 16.8 % more cases per node-hour than k = 4 with equal results. A case with 2 cores takes 1.71 times as long as with 4. The longest corner case of the template acceptance took 5522 s with 4 cores (about 2.6 h with 2); with 15 min output a case that runs to the 168 h simulation cap was projected at about 10100 s with 4 cores, so about 4.8 h with 2, and `run.timeout_seconds` is 25200 s (7 h). The production cases last 79 h in the mean (own solver). The 54 corner cases on the current template (27 December 2026, 16 at a time on each of two nodes) took 0.8 to 2.9 h of COMSOL each (median 2.0 h); a linear fit gives 41 min plus 31 s per simulated hour, so about 1.4 h for the mean production case. With 48 cases at a time that is an estimated 28 to 29 h for the 1008 planned cases by the node, and up to 31 h with 5 % replacements. It runs with `--driver-time 4-00:00:00` (the CLI default stays 06:00:00); rerunning `run` adopts the open node jobs after the driver's time limit.

Case states as `status` reports them:

```mermaid
stateDiagram-v2
  [*] --> never_started
  never_started --> scheduler_pending: dispatched
  scheduler_pending --> running: step started
  scheduler_pending --> scheduler_pending: step never started, dispatched again
  running --> successful
  running --> failed
  [*] --> failed: inputs of a twin refused
  running --> never_started: no licence seat within the wait
  failed --> never_started: replacement takes the slot
  successful --> [*]
  note right of failed
    reason_code: stalled, timed_out,
    solver_error, negative_water_state,
    transient_early_end,
    transient_final_status_out_of_range,
    transient_target_disagreement,
    twin_inputs_refused
    or unclassified
  end note
  note right of never_started
    after an exhausted licence wait the
    campaign settles as license_wait_exhausted
    and a rerun dispatches the case again
  end note
```

`unclassified` stays failed until `fail-case` declares it. `license_wait_exhausted` settles the campaign, not a single case.

</details>

<details>
<summary><strong>Execution settings, timeout and stall rule</strong></summary>

`configs/01_generation/execution.yaml` sets:

| Setting | Value | Meaning |
| --- | --- | --- |
| Case timeout `run.timeout_seconds` | 25200 s (7 h) | The orderly stop starts 300 s earlier (after 6 h 55 min); the clock starts when COMSOL solves. The Slurm step of a case has the timeout plus the licence wait (3600 s) plus 600 s for publication |
| Stall rule `rules.stall_stop` | `minimum_simulated_seconds` 900 s (0.25 h), `check_after_seconds` 1800 s | Stops a transient case whose COMSOL simulated time is still below the minimum after 1800 s of solving |
| `site.cores_per_node` | 32 | CPUs of one node job, a whole 32-core `standard` node or most of a 36-core one. A whole free node can wait in the queue (more than a day on 12 November 2026); a pending job holds no licence, so submit large runs when whole nodes are idle (`sinfo -p standard -N`) |
| `run.cores_per_case` k | 2 | Sixteen cases run at a time per node job |
| `run.node_jobs` | 3, at most 4 | Node-job slots this run uses (96 cores at 3, 128 at 4); all Generation runs of the user share the four slots, and the batch licence does not limit them (see [Retention and licence](#retention-and-licence)) |
| `node_job.memory_per_case` | 20G, provisional | The largest observed transient case peak was 15.8 GB |
| `node_job.node_job_wall_time` | `72:00:00`, at most 72:00:00 | Wall limit of a node job; the loader rejects a larger value. It also requires more than the case timeout with the licence wait (rounded up) plus the 600 s publication margin plus the node worker's 120 s step start wait, the remaining time the worker requires before it starts a case (29520 s at the 25200 s timeout and the 3600 s wait). That is a minimum: the node job's startup before its first case (environment and COMSOL version checks) is not time-bounded and comes on top, so choose the wall time well above it |
| Derived `concurrent_cases_per_node` | floor(`site.cores_per_node`/k) | Computed by the loader |
| Derived `node_job_memory` | floor(`site.cores_per_node`/k) × `memory_per_case` + `node_memory_overhead` | A configuration that would exceed `node_memory_limit` is rejected instead of lowering the concurrency; at 32 cores, k = 2 needs 16 × 20G + 8G = 328G, so a node job fits only the `standard` nodes with 514 GB, eight of nine in December 2026 (k = 4 would need 168G, which the 32-core nodes with 256 GB also hold) |

Without `stall_stop` only the timeout applies. The admission cap counts candidates, not allocations: continuations can request further allocations.

**Timeout.** The 7 h limit follows the projected case of the final template that runs to the 168 h simulation cap at k = 2 (about 4.8 h, see «Core count and timeout» above). It costs time only for cases that progress but never finish and keeps slowly converging cases in the data.

**Stall rule.**

- Transient cases only (the profile with a time horizon). A stationary steady solve never reports a simulated time, so a steady case builds no stall rule even though the shared execution file sets one, records `stall_progress` as null, and only the timeout bounds it.
- The stop is orderly, escalates after the same reserve and is recorded as a solver failure with the typed reason `stalled`, not as a timeout. Detail, for example: `stalled: 0.02 h of 168 h simulated after 1800 s solving (threshold: 0.25 h simulated after 1800 s)`.
- An unknown simulated time never triggers it; the timeout stays the backstop for slow cases that still progress.
- The check time is 1800 s. A survey of 12 December 2026 over 702 template test runs (several template candidates and core counts on four CPU types: Gold 6154, 6246R, 6254 and 6346) found every run that reached 0.25 h simulated within 1373 s of solving; on the final template at 2 cores per case (16 runs on a Gold 6346) the maximum was 642 s. In the transient Demo of December 2026 (36-core nodes) every case had simulated at least 6.4 h at the check. Checking after 1800 s therefore lies above every observed crossing on every node type and still stops a stuck case early, freeing its cores.
- The minimum is 0.25 h, not 1 h (since 28 November 2026): in field test 223 and the Demo of 23 November 2026 cases with a slow start stood at 0.71 to 1.6 h simulated at the check and complete within the timeout, depending on the CPU type (the field-test base case chickpea case_0027 stopped in 16 of 17 attempts on a Gold 6246R and in 20 of 98 on a Gold 6346, where it completed in about 2300 s of drying solve). The old minimum made the Dataset's case membership depend on the node; 0.25 h still lies far above every stuck case.
- The 0.25 h minimum with the 1800 s check is the default for newly resolved Sources. The stall rule is a data policy, not a resource: a campaign continuation whose execution file sets another minimum or check time than the Source froze is refused («changes frozen execution policy outside the resource allowlist»), also with `--continue-with-current-code`. The transient Demo Source of December 2026 froze the 900 s minimum with the 1800 s check; the two Demo Sources of 23 November 2026 (3600 s) no longer exist.
- A stall is not always reproducible (one case stalled in 1 of its 10 measured runs); a stalled case is replaced, not retried.

**Calibration.** Every case records in `runtime/timing.json` (and its evidence copy) `stall_progress`: the rule's `minimum_simulated_seconds` and `reached_after_seconds`, the solving time, on the clock of `check_after_seconds`, at which COMSOL's simulated time was first seen at or above that minimum. `reached_after_seconds` is null when the minimum was not seen (for example because the case stalled or its solver ended before stop control started); `stall_progress` itself is null without a stall rule and for every steady case. A separate uncached reader of the solver output records it after each poll, so the value is accurate to the poll interval and never changes a stop decision. The timing reader exposes both values with the component availability `stall_progress`. The recorded values can inform a check time chosen by hand for future Sources; a continuation keeps its Source's frozen rule.

</details>

## Input-only generation and status

`inputs` prepares selected physical inputs of a campaign YAML without COMSOL through the Slurm input path (a Dataset plan run prepares its own inputs first). It accepts optional batch and case filters (all batches and all cases without them); actual execution freezes the source like `run`, with or without uncommitted changes. `status RUN_ID` prints a readable summary of the solver campaign, with `--json` the complete status.

```bash
./scripts/generation inputs CAMPAIGN_YAML \
  --only-batch transient_drying__lentil__train \
  --case-start 1 --case-count 10 --dry-run
```

<details>
<summary><strong>Selection flags and inspection</strong></summary>

| Option | Effect | Default when omitted |
| --- | --- | --- |
| `CONFIG` | Campaign YAML | required, no default |
| `--only-batch NAME` | Prepare one batch | none: all batches |
| `--only-regime KIND` | Filter batches by design kind (`train`, `validation`, `test` or `parameter_ood`) | none: all design kinds |
| `--case-count N` | Number of cases per selected batch | none: all cases of each selected batch |
| `--case-start N` | First case of the selection; only together with `--case-count` | none: the first configured member of the batch |
| `--dry-run` | Resolve and report the selection without preparing inputs | off: inputs are prepared |

`--storage-root` and `--git-commit` are supplied by the controller and refused as options. Ten cases from a fifty-point design keep that design's seeds and positions. Inspect prepared inputs in `notebooks/01_eda_generation_inputs.ipynb`.

</details>

## Counts and case identity

Case IDs are material-local (`case_0001`, …) and follow candidate positions, not completion order. A retry keeps its ID and appends attempt evidence; an explicit replacement receives a new ID and keeps its parent design and seeds. A Source seals its selected pool when its success target is met; a short Source stays incomplete.

<details>
<summary><strong>Count definitions</strong></summary>

| Count | Meaning |
| --- | --- |
| Original design size | Points taken from the start of one fixed design (material and design kind) |
| Prepared inputs | Cases with generated and admitted physical inputs |
| Fresh admitted candidates | Distinct candidates charged to the admission limit |
| Attempts | Recorded execution and recovery attempts; can exceed the candidates |
| Successful candidates | Validated physical output with content hashes and a successful terminal decision |
| Source selected pool | Sealed successful cases in original-design order, replacements after primaries |
| Dataset selected count | Successful cases chosen by the Dataset |
| Training count | Dataset members assigned to Train |

</details>

**Interventions.** `sample_case(..., intervention=...)` and `generate_case_input_bundle` can change declared sampled interval primitives of a case. Each value must lie in its support and, for a conditioned primitive, in its conditional support at the case's other values; derived values are recomputed and nothing else may change. The merged values then pass the generator's own check of the inlet profile (`require_inlet_shape_admissible` in `generation_cases_fields.py`), so left to the generators are only refusals that depend on a drawn field or on the node row. An unknown name is refused, an out-of-support value is infeasible. `feasible_range` returns the conditional range of one primitive at a background. `prepare_bundle_work_directory` (`generation_runtime_preparation.py`) prepares such a bundle for a COMSOL run without a Source, for example the same case with another heater plan.

## Failures and continuation

Failures end in a retry, a replacement or a stop that names its next step.

| # | Failure | Handling |
| --- | --- | --- |
| 1 | Spatial inputs: texture violates the mean-porosity support | Retry a complete stochastic realization with up to 32 deterministic seed plans; the packing scatter seed stays fixed. Structural and coupling failures stop at once |
| 3 | Licence capacity | Not a case failure: the step tries again every 60 s for up to 3600 s; without a seat by then the campaign drains its node jobs and settles as `license_wait_exhausted`, and a rerun continues it |
| 4 | Solve the runtime stopped itself; transient conversion that finds a negative water state, an early end, a final wet fraction outside its physical range or a final status on the other side of the target than its stored series or off its last value | Decided automatically with the typed reason `stalled`, `timed_out`, `solver_error`, `negative_water_state`, `transient_early_end`, `transient_final_status_out_of_range` or `transient_target_disagreement`; the replacement is planned once every original candidate of the material, over all its design kinds, is terminal ([Replacements](#replacements)) |
| 5 | Other export, conversion and validation failures, unclassified solver failures | No automatic retry: the driver stops with the `fail-case` instruction. Inspect the evidence and declare the case failed; its replacement is solved again with COMSOL |
| 6 | Controller or publication errors | Automatic feeding stops; rerun the same campaign after inspection. The rerun solves the case again with COMSOL; nothing is reused from the retained output |
| 7 | Infeasible inputs of a parameter-OOD twin: its values, bed, inlet or startup state are not admissible on the seed plan that its base case accepted, or its unit leaves a value of the base case no support (the `initial_moisture.amplitude_db` tail over a dry bed) | Never retried: the twin gets a reservation and at once the failed decision `twin_inputs_refused` (stage `inputs`), but no inputs and no dispatch, and its slot goes on to the next solved test point ([Replacements](#replacements)). A structural or configuration error of its inputs stops the input preparation instead, as do infeasible inputs of a natural case or of an authored point. A continuation refuses every other case that lacks its inputs |

<details>
<summary><strong>Licence wait and typed solver reasons</strong></summary>

**Licence capacity (class 3).**

- A case step whose COMSOL finds no free seat waits in place: it starts COMSOL again every 60 s, the last time at the limit, until the solver runs or `rules.license_wait.maximum_wait_seconds` (3600 s) have passed. A COMSOL that is still loading or meshing at the limit keeps 300 s from its launch to start solving. The wait counts towards the step's time limit, not towards the case timeout.
- An exhausted wait is no failed attempt: no solve began, so the dispatch is recorded as `not_started` with its reason. The campaign dispatches nothing more, lets the running cases finish, drains its node jobs and settles as `license_wait_exhausted`. Running the same config again dispatches every such case, also one whose wait ran out during the drain; a wait that runs out after that stops the campaign again.
- With `rules.license_wait.enabled: false` (or `--no-retry`) a refused checkout is an ordinary solver failure: the attempt is recorded as `failed`.

**Typed reasons (class 4).**

- `stalled` (the stall rule), `timed_out` (the case timeout) or `solver_error` (COMSOL exited non-zero, except by a signal, for example a memory-limit kill, which stays unclassified and is declared by hand). An attempt that the runtime did not classify reads `unclassified`.
- The attempt stores it as its `reason_code` with a human `detail` that names the solver progress of the task and the solving time, and keeps the exception type in its evidence:
  - transient: simulated hours of the horizon, `solver_error: COMSOL exited with status 1 at 0.98 h of 168 h simulated after 120 s solving`;
  - steady: the last stationary nonlinear iteration, `solver_error: COMSOL exited with status 1 at nonlinear iteration 37 after 120 s solving`;
  - `no progress reported` only when the solver output holds none (a transient case that ends during its initial stationary airflow solve also names that iteration).
- `negative_water_state` (transient only): a grain water state `w_surf` or `w_int` is below zero in any regular state, in the exact stop state or in the post-horizon state the conversion otherwise excludes. The rule is strict, without tolerance, and values are never clipped: the conversion fails before any HDF5 is written, so the case is never published. The `validation` attempt (stage `conversion`, not retryable) keeps the numbers in `evidence.negative_water_state`, because compact retention deletes the exports: per compartment the `unit` (kg/m^3), the `minimum`, the `negative_value_count` over all stored states and the `negative_state_count`, plus `first_negative_time_h`, `last_negative_time_h`, `minimum_time_h`, `stored_state_count` (regular and exact stop states only) and `post_horizon_state_checked`; the counts, minima and times include the post-horizon state when one was checked. Its `detail` is a summary rounded to 6 significant digits that names a checked post-horizon state separately; the exact values are in the attempt evidence. For example `negative_water_state: grain water states go below zero (w_surf minimum -0.5 kg/m^3, 1 negative cell values in 1 states; w_int minimum 17.2 kg/m^3, 0 negative cell values in 0 states) from t=172.289 h to t=172.289 h, lowest at t=172.289 h, over 169 stored states and the post-horizon state at t=172.289 h; the case is neither clipped nor published.`
- Once the step of the case's latest dispatch has terminal Slurm accounting and no dispatch of the case is active, the next feed records the failed decision with that reason and detail. That feed returns without draining a node job; once every original candidate of the batch is terminal, a following feed plans the replacement, unless the batch's minimum success rate has stopped it (see [Replacements](#replacements)).

</details>

Record an inspected failure:

```bash
./scripts/generation fail-case "$CAMPAIGN_RUN_ID" MATERIAL case_0001 \
  --reason-code nonconvergence --detail "inspected terminal solver evidence"
```

`fail-case` takes `RUN_ID`, `MATERIAL`, `CASE_ID`, `--reason-code` and `--detail`, all required without a default. It accepts original and replacement candidates and shares one decision path with the automatic decision. Terminal decisions are immutable: repeating the same decision is idempotent, a conflicting one fails. The command waits for a running feed; if that feed has just decided the candidate, the recorded decision stands and a different reason or detail is refused.

<details>
<summary><strong>Decision rules, status and driver reconciliation</strong></summary>

- A replacement is checked against its own one-case batch, not its parent batch.
- The feed records the success decision of every validly published case, with the hash of its `case.h5`; the case step never does, so a step that ends with a scratch-cleanup error loses nothing.
- An interrupted case step (`cancel`, the end of its node job or another TERM) is no failed attempt and decides nothing: the next feed solves the case again, after a `cancel` once the same config is run again.
- Resume uses the frozen campaign, validated artifacts and exact scheduler evidence; missing scheduler evidence blocks duplicate admission.
- `status` reports each case's recorded `terminal_decision` (`successful`, `failed` or `null`).
- While no job is pending or running, the driver (`run`, and the Dataset command that wraps it) keeps reconciling with `resume-campaign` before it acts on a failure, because a status read right after the jobs ended can predate their evidence on the driver's node (shared-filesystem caching) and their reconciliation. Every poll runs one such feed in the driver's own job, which also generates the inputs of planned replacements. `resume-campaign` prints one JSON summary line with the state, the submission-record counts and the dispatches this resume reclassified as not started; the full manifest stays in the campaign's execution record `_record/execution/run.json`.
- The driver stops only if the condition has held for two minutes:
  - a failed case with `terminal_decision` `null`: the message names the cases and the `fail-case` route; rerun the same command after recording them;
  - a success deficit that no planned replacement covers because a stopped batch admits none: the message names the batch with k/n, its bound and s, and the ways out under [Replacements](#replacements).
- A recorded failure whose slot is covered by a replacement never stops the run.

</details>

## Replacements

Once every original candidate of the material, over all its design kinds, is terminal, each terminal failure takes the next unused point of its own design (a twin the next solved test point), and a failed replacement frees its target slot for the next one. The material's minimum success rate $s$ bounds this. With $k$ successful and $n$ decided candidates of the material (all design kinds, originals and replacements alike), the one-sided 95 % Clopper–Pearson upper bound of the success rate is

$$U(k,n)=\mathrm{Beta}^{-1}(0.95;\,k+1,\,n-k)\quad(k<n),\qquad U(n,n)=1 .$$

Once $n\ge1$ and $U(k,n)<s$, every batch of the material is stopped: it admits no fresh candidate of its own, neither original nor replacement, while its running cases finish and other materials continue. Implemented as `beta.ppf(0.95, k + 1, n - k)` in `src/generation/cases/generation_cases_selection.py` (L41 and L115–122).

- **Dataset plans** set $s$ as `generation.minimum_success_rate` ([Datasets](04_datasets.md)). The frozen `campaign_plan.json` holds it for every material; a rerun must repeat it exactly and a different value is refused. $s$ changes neither the Source name nor the seeds.
- **Campaigns without a plan** use $s=1$, so their first recorded failure stops the material until $s$ is lowered.
- **Blocked campaign:** when every admitted candidate is decided and a stopped batch is below its count, the campaign drains its node jobs and ends `blocked`, as it does for the admission cap below and a point list. The driver then waits at most 1800 s for the node jobs to end, as after a completion, and stops with the reason. `status` and the driver name the batch with k/n, the bound and $s$, and the two ways out: fix the cause and start a new Source (`./scripts/generation run CONFIG --revision LABEL`; a Dataset plan run needs `--revision LABEL --new-source`, see [Revision rule](07_reproducibility_and_validation.md#revision-rule)), or lower $s$ and rerun the same command.

```bash
./scripts/generation amend-replacements "$CAMPAIGN_RUN_ID" --material MATERIAL \
  --minimum-success-rate 0.8 --reason "first failure inspected; accept a lower success rate"
```

`RUN_ID`, `--material`, `--minimum-success-rate` and `--reason` are all required; none has a default. `--minimum-success-rate` must lie at or below the material's current $s$; repeating the current value is idempotent, a higher one is refused. Like `fail-case`, the command reads the live checkout, freezes no source and starts no job.

<details>
<summary><strong>Replacement mechanics, amendments and admission cap</strong></summary>

- **Points:** a batch of N points holds points 0 to N − 1, and its replacements take points N, N + 1, … in `candidate_position` order. They are prefix-stable and every per-case seed still derives from the design seed and the point index. Each replacement keeps its target slot and `parent_failed_case_id`. A parameter-OOD twin keeps the unit and tail of the slot, so the accepted cases stay balanced over both, and takes the next test point that a successful case, original or replacement, solved and that has no twin of this unit and tail yet, from the slot's test point on around these points. Every continuation replays these points from the recorded reservations in their order and refuses a replacement on any other. Originals come before replacements in the selected pool, and every failure stays in the Source as a candidate. Replacements are fresh admissions. A replacement's identity binds its parent batch science, design point, seeds, failed case and slot, but not the code fingerprint or the plan bytes, so it stays stable under code changes like a primary's.
- **Twins and their base cases:** a twin fills its slot only beside a successful base case. Twins do not wait for their base cases to run: both run together, and the pairs are checked once every original of the material is decided. Until its base case is decided, the slot of a solved twin waits: it counts for no selection, takes no replacement and is not dropped. A solved twin whose base case failed stays in the Source as a success outside the selected pool, and its slot is replaced like that of a failed twin, after the replacement of the base case, because that one can become a base too. A failed base case thus costs its own replacement and one more solve for each of its twins: 4 in transient drying (production and reduced plan), 1 in steady production and at most 1 in the steady reduced plan. A slot without a further test point is dropped: the campaign completes without it, and the Dataset report names the missing pair ([Datasets](04_datasets.md#fixed-designs-and-case-roles)). `status` counts both per batch and in total, the solved twins of failed base cases as `unpaired` and the dropped slots as `exhausted`; `successful` stays the number of cases that the solver solved.
- **Counts:** $k$ and $n$ count the batch's material over all its design kinds; undecided candidates, licence waits and cases without a decision do not count. A twin with refused inputs is a decided failure like any other, although it never took an admission; a solved twin of a failed base case counts as a success, because the rate judges the solver.
- **Evaluation:** every feed evaluates the stop from the recorded decisions, so a success recorded meanwhile lifts a stop at once and never blocks. A decision recorded while a replacement is planned that stops its batch or closes its deficit ends planning for that batch only, and the feed goes on.
- **One value per material:** the stop is decided per material, and every original batch of a material reads the same $s$, the rate of the material's latest amendment record in `materials/MATERIAL/_record/amendments/`, without one the plan's rate ($s=1$ without a plan).
- **Amendment records:** a lowering publishes the material's next numbered amendment record (`amendment_NNNN.json` with rate and reason) atomically under the controller lock and never rewrites an earlier one, so every design of the material reads either the old or the new $s$, never a mix; a sealed selected pool refuses it.
- **Admission cap:**
  - A Dataset plan run without `--max-admission-cases` records `max_admission_cases: null` and derives its cap at every feed: each original batch's count plus the failures it tolerates at its current $s$, so a lowered $s$ raises it; `status` shows it as `max_admission_cases=N (plan rates)`.
  - An explicit `--max-admission-cases` (or a `max_admission_cases` override) is recorded and stays as given, even when it equals that default; a standalone Sobol campaign without one records the execution configuration's value.
  - A point-list run without an explicit cap records its roster size, and an explicit cap below that size is refused, so it admits every point ([Point lists](#point-lists)).
  - A rerun may not lower the effective cap (a derived one at the current rates), also not when it switches between an explicit and a derived cap.
  - When an explicit cap holds back a candidate that a remaining success slot needs after a recorded failure, and every admitted candidate is decided, the campaign ends `blocked`; `status` and the driver name the cap: rerun the same command with a larger `--max-admission-cases`.

</details>

## Point lists

A Source can run an authored, ordered point list instead of its Sobol design, for chosen corners or single cases. Its points take the real derivation, node jobs and publication of a Sobol case.

```yaml
sampling:
  kind: point_list          # absent: the Sobol shape (seed_base plus designs); every other kind is refused
  seed_base: 7
  points:
    - {material: lentil, values: {weather.rh_mean: 0.95, heater.rise_mean: 0.0}, ood: {unit: weather.rh_mean, band: weather.rh_mean__tail_2}}
    - {material: lentil, values: {}, ood: {unit: pressure_bc.form, choice: sawtooth}}
    - {material: lentil, values: {}, ood: {unit: two_compartment_kinetics, record: slow_internal_limited}}
    - {material: lentil, values: {airflow.superficial_velocity: 0.05, initial_moisture.mean_db: 0.27}}
```

- **Schema.** `kind: point_list` requires `seed_base` and a non-empty `points` list and refuses `designs`; the campaign `materials` must be exactly the point materials, and `--materials` is refused. A point has `material`, `values` (may be empty) and optionally `ood`. `values` maps flat registry names to finite numbers in registry units; booleans, numeric strings, fixed, derived, record-owned, inactive and unknown names are refused. An omitted primitive takes its registry `nominal`; a missing one is refused, so the author sets the value. A campaign file that repeats a mapping key is refused, as is every other generation configuration file (the run configuration and each layer it loads), because YAML would keep only the last value.
- **OOD forms.** At most one unit per point: a scalar unit names its one-based tail `NAME__tail_K` and carries its value in `values`, the inlet form names a configured `choice`, a coupled unit a complete configured `record` whose components the point must not set. Ineligible units, a null or unknown tail, choice or record, a wrong or second selector are refused; a point's OOD selection is always named, never drawn.
- **Admission** is value-level, as for an intervention: every point is sampled once in `load_campaign_config` with the ID support or its selected tail, the conditioning chains as checks and the generator's inlet admissibility. Nothing is conditioned: an infeasible authored value or nominal companion (for example the nominal `initial_moisture.mean_db` under the largest moisture amplitude) is refused by name, and the author sets it. Input realization is not preflighted: a field or start-rule refusal stops input generation with the original error and records no terminal roster decision for that point, while earlier points of its batch can already hold their reservations.
- **Derivation and identity.** A material's ID points form its internal `test` batch and its OOD points its `parameter_ood` batch, in list order, with zero-based design indices and the usual material-local `case_NNNN` IDs. The batch seed derives from the seed base, the recipe `authored_point_list`, the material and the support batch, and every case seed from it and the design index. The canonical list (every primitive authored or nominal, the named selector) has a digest that enters the seed key, the batch and input identities, the campaign digest and the Source name (`lentil-4__ref-param-ext__points-<12 hex>-seed-7`); point order is identity. `campaign_plan.json` freezes the authored and canonical lists and the assignment of each list position to its batch, design index and case. The plan reader refuses a digest or recipe that disagrees; a reservation must be the primary of one frozen point, with its canonical design key and frozen case ID.
- **Lifecycle.** A finite roster: no replacement, no rate stop (a `minimum_success_rate` is refused) and no `amend-replacements`. Every point is admitted: without `--max-admission-cases` the run records the roster size as its admission cap, not the execution configuration's `run.max_admission_cases`, and an explicit cap below the roster size is refused. All points successful: ordinary completion and sealing. A terminal solver or validation outcome of a point (stalled, timed out, solver error, a missing required export or another non-retryable case error) becomes its recorded failure by itself; operational attempts retry and an interrupted point is solved again as for a Sobol case. Once every point is decided and one failed, the run drains its node jobs and settles `blocked`, and `status` and the driver name `point_list_point_failed` with the failed points. Successful case publications stay, no selected pool is sealed. Operational retries and resume keep the same frozen case.

## Replays

A replay solves a published transient case again on its stored inputs with one declared variant, for example on a coarser mesh. Nothing is drawn: the inputs come from the case's `inputs.h5` and `case.json` after their digests were checked, the science, template and cores per case from the frozen campaign plan. The result lies outside every Source and Dataset.

```yaml
source: SOURCE_NAME         # one published transient Source
runs:                       # every entry applies its variants to its cases
  - cases: [lentil/case_0041, chickpea/case_0041]
    variants:
      mesh_15mm: {mesh: {nx: 81, ny: 51}, solver: full_newton, relative_tolerance: 0.03}
      less_pressure: {inlet_pressure_factor: 0.95}
  - cases: [lentil/case_0042]
    variants:
      network: {heating: {rise_K: [0.0, 1.5, 3.2, …]}}    # one rise per inlet knot, 169 for hourly knots over 168 h
```

| Variant key | What changes |
| --- | --- |
| `mesh` | Node counts of the COMSOL mesh and of the export grid, for the airflow and the drying stage, coarser than the parent grid. The nodes need not coincide: the input tables stay on the parent grid and COMSOL interpolates them, and the evaluation interpolates the states back. |
| `solver` | `full_newton`: the drying solver takes up to 25 Newton iterations per step instead of 5, with a new Jacobian in each and damping 1 instead of 0.7. A coarse mesh stalls with the settings of the data. COMSOL reads them from the model file alone, so the variant runs the template `transient_drying_full_newton_template.mph` beside the one of the data. |
| `relative_tolerance` | Template parameter `rel_tol` of the drying solver. A template that does not declare it refuses the replay. |
| `inlet_pressure_factor` | Factor on the stored inlet-pressure profile at every node. |
| `heating` | Heater plan `rise_K`: the rise in K at every knot of the stored inlet schedule, linear between the knots. The inlet temperature is the outside air plus the rise, up to the inlet cap of the case; the cap limits the heater, not the weather, so warmer outside air passes unheated. The humidity ratio and the start-up ramp of the case stay. |

The keys combine freely. The loader refuses an unknown key, a variant that changes nothing, a repeated case and a variant name with two meanings; a heater plan belongs to the weather of its case, so one name may hold another plan in every case. An unknown Source or case, missing inputs, a digest mismatch, a heater plan with another number of knots, an unsuitable mesh, an undeclared `rel_tol`, a solver template of another model or with other Newton settings, or one that differs from that of finished replays of the same file ends the command before the first solve.

The solver template is a copy of `transient_drying_template.mph` with four settings of `Fully Coupled 1.1` below the time-dependent solver changed: maximum number of iterations 25, Jacobian update «On every iteration», nonlinear method «Constant (Newton)» and damping factor 1. Its parameters, named expressions and Global Equations must equal those of the parent's template, so every change of that file needs a new copy and its `.sha256`.

`generation.replay.case_inlets(source, cases, storage=...)` gives a planner the outside air and the heater of stored cases; `CaseInlet.table` is the inlet table a replay of a heater plan gives COMSOL.

```bash
# State of every run; starts nothing
../runtime/venvs/native/bin/python -m src.generation.cli.cli_generation_replay configs/01_generation/replays/demo_coarse_mesh.yaml --list
# Solve every run without a result, 16 at a time, in one Slurm job; the login node freezes the source and submits the frozen script
scripts/generation_replay.sh configs/01_generation/replays/demo_coarse_mesh.yaml
```

The job loads the COMSOL module of the parent campaign (`--module` prints it), not the one configured today. A run has the licence wait, stall rule and time limit of a campaign case. A failed run writes its reason to `VARIANT.failed.json` and the others continue; the command ends with exit status 2 when a run is not done. The same command runs only what has no result, failed runs included. A finished result is never replaced: a changed variant needs a new name.

Each result lies in `storage/01_generation/replays/CONFIG_NAME/MATERIAL/CASE_ID/VARIANT/` and appears there complete:

- `states.h5`: `times_h` (the exact stop is the last time), the nodes `x` and `y`, `T`, `phi`, `w_surf` and `w_int` as `(time, y, x)`, and the airflow `u`, `v` and `p` as `(y, x)`.
- `result.json`: the parent (Source, case, input digests), the variant, the template digest, whether and when the case reached the drying target, the simulated end, the solver seconds of the airflow stage, the drying stage and both, the seconds of the COMSOL process, cores, node, COMSOL version, the commit and source tree of the code and the digest of `states.h5`.

`generation.replay.load_replay_result(directory)` returns the arrays and the record after checking that digest.

## Logs

Every Generation and Dataset job writes its log under `runtime/logs/`, submitted with `--open-mode=append`, so a rerun or requeue appends and never truncates a linked log. Once the campaign directory exists, the logs are also hard-linked under their own names into the campaign's `_record/logs/`: a link is the same file, so it grows while the job writes and survives a cleanup of `runtime/logs/`. Nothing is copied, moved or deleted.

<details>
<summary><strong>Log files, linking and log formats</strong></summary>

| Log | In `runtime/logs/` | Linked into the campaign |
| --- | --- | --- |
| Driver of `run` | `generation/generation-TASK-JOB.log` | as soon as input preparation has created the campaign, also when preparation or `submit-campaign` then fails |
| Dataset driver | `datasets/dataset-TASK-JOB.log` | as the Generation driver; never into the Dataset folder, which nothing changes after its atomic publication ([Datasets](04_datasets.md)) |
| Node job | `generation/node-JOB.out`, `generation/node-JOB.err` | when the node worker starts (the `.out` link grows with the file) and again when it ends, which links an `.err` that holds text by then; Slurm teardown lines written after the worker process exits, and the interpreter's own report of an uncaught `KeyboardInterrupt` or `SystemExit`, are written after the final link and stay in `runtime/logs/` |
| Helper step | `generation/python-OPERATION.XXXXXXXX.out` (and `.err` when it ran through `srun`) | when the step ends, or when the campaign becomes known for steps that ran before it existed; a successful step whose output is one JSON object (the result the driver receives) writes no file and prints only `OPERATION: JSON result returned to the driver (N bytes, sha256 …)` with its `state` to the driver log, any other output and every failed step keep the raw output in the file |

A job finds its own log from the same `--output`/`--error` template the pipeline gave its `sbatch` call, with `%j` replaced by `SLURM_JOB_ID`: `generation/node-%j.out` and `.err` for a node job, `AREA/NAME-%j.log` for a driver, where `NAME` is its `SLURM_JOB_NAME`; the code that builds those arguments owns the templates. Only an existing regular file is linked, and an `.err` file that is empty at that moment is not. A link never creates the campaign folder and never fails a job: a missing folder or a file-system error is one warning on stderr, and a different file under the same name in `_record/logs/` stays and is reported.

- **Driver log:** each stage starts with `[n/N] STAGE` and ends with `[n/N] STAGE done in DURATION`.
  - While cases run, a live board (counts, elapsed time, one line per node job and per case) appears at the first poll and at every state change; otherwise a running case gets one compact line every 60 s (`TIMESTAMP  MATERIAL/case_NNNN  simulated 56.8 h  step 4.176 h  Tfail 2  NLfail 2  updated 10 s ago`, with `no progress for N min` once its solver evidence stayed unchanged for over 10 minutes), and a finished case shows its moisture and target.
  - A case that changes its group first gets one line `TIMESTAMP  case MATERIAL/case_NNNN: OLD -> NEW (REASON)` (a case that leaves `failed` or `verifying` adds `; was REASON`; a failed case whose detail (reason, decision or replacement) changes gets `TIMESTAMP  case MATERIAL/case_NNNN: failed (NEW; was OLD)`), so a case that failed and then settled to done is traceable.
  - The board estimates no remaining time and shows no percentage, because a drying case ends at its target moisture, mostly long before the horizon; a board that cannot be rendered prints `status board unavailable: MESSAGE` once per distinct message and changes nothing else.
  - A failure ends with `FAILED: STAGE: MESSAGE` and, when a command continues the run, `Next: COMMAND`: the rerun of a started campaign (`status` for an authored campaign), and the `--dry-run` of the same config for a failed plan resolution or preflight of a run (none for an authored campaign or a `status`).
- **Node log:** one preflight report per node job, whose first check is the source tree (each case step repeats the environment checks, not the tree check, and reports only a failing one), `CASE START …` and `CASE END MATERIAL case_NNNN STATUS at TIMESTAMP after DURATION` per case step (a failed step, or one interrupted by `cancel`, the end of its node job or another TERM, ends `failed` or `interrupted` and appends `: REASON`; a stall, which only a transient case can have, names the threshold and the simulated time reached, and any other runtime stop names the solver progress of its task as above), the plain line `MATERIAL case_NNNN stopped: REASON` of a failed step in `node-JOB.err` (followed by a JSON failure record only when the runtime did not classify the stop as stalled, timed out or a solver error; Slurm adds its own `srun: error: … Exited with exit code` line), and `Node worker ended: …` at the end.
- **Progress:** a running case shows its simulated time past the start of its physical window (`simulated 1 h`), the solver step, the time and nonlinear failure counts and the age of that evidence; the solver reporter writes on every change it sees and at least every 300 s as a heartbeat when nothing changed, so the compact line may repeat values with a growing `updated N s ago`. `status` reports `physical_start_hours` and `physical_horizon_hours` (stop minus start) per case from the `time` section of its batch's persisted `MATERIAL/_record/REGIME/resolved_generation_config.json`; a running case always has that file.
- **Failed cases:** the board shows the typed reason and detail, then `replaced by case_NNNN` for the case that took the slot (from the replacement's `parent_failed_case_id` in `status`), `decision recorded`, or `no decision recorded`. A case whose step ended `COMPLETED` but whose result evidence the driver cannot see yet (`completed_without_valid_case_evidence`, typically the cross-node file-system lag) shows as `verifying` with `step ended, result not yet visible` for the driver's 120 s settle window, and as failed only afterwards; the header counts it as `verifying N` while there is one.

</details>

## Source storage

Sources live under `storage/01_generation/TASK/SOURCE_NAME/`. A campaign holds exactly three entries: the derived `cases.csv` view, `materials/` and `_record/`; machine records sit in the reserved `_record/` folders. The execution handle is `source~TASK~SOURCE_NAME`. Exact source bytes and frozen trees: [Source snapshots and frozen trees](07_reproducibility_and_validation.md#source-snapshots-and-frozen-trees).

**Transient time axes.** A transient `case.h5` keeps the three clocks of [Inlet](02_physical_model.md#inlet) apart. `time` and `transient/fields` hold the regular output states of `common.time` (COMSOL's `dt_out` and `t_max`); `schedule/values` holds the inlet table COMSOL interpolated: the schedule knots plus the startup-ramp nodes, never a row per output time. Its `boundary_handoff` attribute declares the knot grid (`canonical_regular_grid`) and, when `common.schedule_time` gives the knots their own clock, the output grid (`regular_output_grid` with the policy `common.time.regular_times_with_separate_schedule_time_support`, and a `temporal_provenance` attribute for both clocks). The table and its handoff are checked where the case inputs are generated and admitted; the conversion takes them over by digest. The classification of output states and the exact-stop check follow the output clock alone. An irregular exact stop is admitted only strictly after the last regular state and before the next output tick, so a stop after a skipped regular state fails the case. A case reaches the target at the first crossing of its stored `f_wet_dm` series through `f_wet_dm_max` (`target_reached` in `status.json`, also when the case is wet again afterwards; `right_censored` is its negation; [Stop at the drying target](02_physical_model.md#stop-at-the-drying-target)). Only a reached case whose final wet fraction is at or below the limit may end before the horizon tick; every other case, unreached or wet again, must end there: its last stored state must be the regular state at `time.stop` (within the time classification tolerance), never an exact stop, and the reported `t_final` does not decide it; `hit_t_max` follows the same rule. Any other end with exit code 0 fails the conversion with the blocking code `transient_early_end` before any HDF5 is written; a final-status `f_wet_dm_final` that lies outside $[0,\ 1+4\cdot 2^{-52}]$ (`FRACTION_ROUNDOFF`, the publication module's roundoff bound that the Dataset completion admission imports for its fractions; timing admission refuses a negative one) fails it first, at any end, with `transient_final_status_out_of_range`, never clipped, while a stored series outside $[0, 1]$ only draws the advisory `physical_range_unexpected`; a case whose final-status `f_wet_dm_final` and the last value of its stored series lie on different sides of the limit, or differ beyond the Final-Status consistency tolerance (relative `1e-6`, absolute `1e-9`, the publication module's constants that the Dataset completion admission imports), fails it there instead, at any end, with `transient_target_disagreement`, since `status.json` keeps COMSOL's final value (the Dataset compares it exactly with `case.h5`) and that status would contradict its own series or fail the Dataset's completion admission. Timing admission refuses a published unreached status that does not end at the horizon (from its `t_last_regular` and `has_exact_stop_state`) or whose final wet fraction meets the limit, so only a horizon end is right-censored. The maintained configuration (1 h output clock, `schedule_time` with 1 h knots, 10 min ramp) writes the table `0, 1/60, …, 10/60, 1, 2, …, 168` h with the separate-clock policy `common.time.regular_times_with_separate_schedule_time_support`, a `regular_output_grid` of 169 nodes (0 to 168 h at 1 h) and the `temporal_provenance` attribute; a configuration without `schedule_time` would use the output clock as knots and the coincident-clock policy `common.time.regular_times_unchanged`.

<details>
<summary>Source tree</summary>

```text
01_generation/
  TASK/SOURCE_NAME/
    cases.csv                 # derived one-row-per-candidate view, written when the Source completes
    materials/
      MATERIAL/
        case_NNNN/
          inputs/             # case.json, inputs.h5 (spatial maps; transient: scalars and schedule), input_reference.json; none for a twin with refused inputs
          result/             # case.h5, provenance.json, _SUCCESS
          result/evidence/    # execution_provenance, processing_provenance, status, timing, solver.log
          _record/
            reservation.json  # the only reservation copy, published atomically with its case directory
            decision.json     # immutable terminal decision
            attempts/         # attempt_NNNN.json classified attempts; run_NNNN/ failure bundles
        _record/REGIME/       # input_generation_manifest, resolved_generation_config
        _record/amendments/   # amendment_NNNN.json: the material's minimum success rate amendments
    _record/
      campaign_plan.json      # frozen plan with its seed_key
      selected_pool.json      # sealed success membership (absent until the target is met)
      logs/                   # hard links of the campaign's driver, node-job and helper logs (see Logs)
      execution/              # run.json, epochs/, slurm/, interruptions/, license/, node_jobs/
  .state/                     # the stage's only state; no task or campaign folder keeps any
    locks/                    # empty lock anchors, one file per lock (names below)
    staging/TASK~SOURCE_NAME/ # MATERIAL/reservation-staging/ and MATERIAL/REGIME/{publications,input-transactions}/
```

</details>

<details>
<summary><strong>Source name, seeds and identity</strong></summary>

The printed Source name is the catalogue selector. The name is computed from the original designs: per material in registry order its slug followed by its design sizes in design-kind order (`MATERIAL-TEST` for a material with a test design alone, `MATERIAL-TRAIN-VALIDATION-TEST[-PARAMETER_OOD]` for the ID designs), joined by `+`, then `__DOMAIN` (`ref-range`, or `ref-param-ext` when any material has parameter-OOD cases), the design recipe with its seed base (`__sobol3-seed-SEED`) and for transient drying the physical horizon `__h-HOURS` only when `--duration-hours` makes it differ from the horizon configured in the common config, for example `lentil-1-1-1-1+chickpea-1-1-1-1+kidney-bean-2__ref-param-ext__sobol3-seed-2200` and the same name with `__h-4`; a deviating horizon keeps the seeds but is another Source.

Internal scientific digests establish compatibility. A compatible repeated request reuses its Source; different science under the same name fails before writing, and the message names the fix ([Revision rule](07_reproducibility_and_validation.md#revision-rule)).

Each design's seed derives from the seed base, the design recipe, the material and the design kind only (parameter-OOD twins take the test design and its seed), and every per-case seed from the design seed and the point index, so point i of a design is the same design point in every campaign with the same design definition and seed base, and the same physical case when the effective physical configuration is the same too (a changed `--duration-hours` is another horizon; see the nesting rule in [Sampling](02_physical_model.md#sampling); [Datasets](04_datasets.md#fixed-designs-and-case-roles); the designs themselves: [Sampling](02_physical_model.md#sampling)). The design is one scrambled Sobol sequence over all sampled block dimensions (recipe `scrambled_sobol_single_sequence_v3`) under the best of 64 scrambles derived from the design seed; each batch records its design seed, the chosen scramble with its largest pair correlations, the dimension count, its block columns and one digest of its points and its scramble record. A Source of the former recipe `scrambled_sobol_single_sequence` can be read, but not sampled, replaced or continued. The campaign's `seed_key` frozen in `campaign_plan.json` (a digest of the task, the design sizes per material and design kind, the domain profile, the design recipe with its seed base and the campaign purpose) keys candidate reservations and the campaign identity. The name and the storage layout are not inputs, so renaming a Source keeps its random fields.

</details>

<details>
<summary><strong>Layout rules, locks and atomic publication</strong></summary>

Each case stores its COMSOL inputs as one HDF5 file `inputs/inputs.h5`: one float64 map per spatial column under `fields/` (column order in its `columns` attribute), and for transient drying the `scalars` (name, value, unit) and `schedule` tables. COMSOL gets `fields.csv`, `scalars.csv` and `schedule.csv` rendered from it into its work directory; each rendered file must match the sha256 and size that `case.json` records under `input_files` before COMSOL starts, and these CSV hashes, not the HDF5 bytes, are the case identity. The transient COMSOL call passes in one `-pname`/`-plist` vector the fourteen case scalars (`T_init` and `E_a` among them), the grid and time plan (`Nx`, `Ny`, `Lx`, `Ly`, `Lz`, `dt_out`, `t_max`) and the thirteen template parameters that `common.scientific_fixed_values` owns (`p_out`, `p_ref`, `cp_w`, `h_fg`, `d_wall`, `k_wall`, `h_ext`, `D_v_air`, `M_v`, `f_wet_dm_max`, `T_flow_ref`, `T_kin_ref` and the stop grid `t_stop_grid`, each as value and configured unit), so the configuration, not the template's own copy, sets them; the template stops a run at the first multiple of `t_stop_grid` (1 h, a whole multiple of the output interval, which the loader enforces) at which `f_wet_dm <= f_wet_dm_max` holds, and derives `U_wall` from `d_wall`, `k_wall` and `h_ext`. The sha256 and size of `inputs.h5` itself are storage integrity in `input_generation_manifest.json`. Open `inputs.h5` in VS Code with the H5Web extension to view the maps and tables. A case directory with CSV files instead of `inputs.h5` predates this layout and is refused; regenerate its inputs. The stored `inputs.h5` is the authoritative input: campaigns, Datasets and resumes reuse it, and regenerating the same case is bit-identical only on the same CPU type ([Reproducibility](07_reproducibility_and_validation.md#source-snapshots-and-frozen-trees)).

Human files come first: a campaign holds exactly three entries, the derived `cases.csv` view, `materials/` (each material with its cases, each case with its `inputs/` and `result/`) and `_record/`. Machine records sit in the reserved `_record/` folders at campaign, material and case level (a material's `_record/` stays with it below `materials/MATERIAL/`), and the campaign's job logs in `_record/logs/`. A material holds only its case directories and its `_record/`: every reader recognizes `_record` explicitly and still rejects any other entry beside the cases, a symbolic link, a missing case number or an incomplete case. Controller and scheduler logs live under `runtime/logs/` with hard links in the campaign's `_record/logs/` (see [Logs](#logs)).

A lock file name joins its identity with `~`, which no task, Source, material or regime name contains, so names cannot collide: `TASK~SOURCE_NAME~controller.lock` and `TASK~SOURCE_NAME~submission.lock` per campaign, `TASK~SOURCE_NAME~MATERIAL~REGIME~inputs.lock` per input batch and `TASK~SOURCE_NAME~MATERIAL~REGIME~case_NNNN.lock` per case. A name that would exceed the 255-byte path-component limit is refused, never shortened. A deleted campaign leaves only empty anchors behind.

Operational records below `_record/execution/` are keyed by `MATERIAL-REGIME`, the regime being the design kind or a replacement batch's `KIND_replacement_NNNN` (for example `license/lentil-train/case_0001/`), which must be unique among the frozen batches of one Source.

Each atomic publication is one rename of a complete directory: a case appears with its `_record/reservation.json` (staged in `.state/staging/`), `inputs/` and `result/` are each renamed into the existing case, and an attempt bundle `run_NNNN/` is renamed inside `_record/attempts/`. Every immutable JSON record (plan, epoch, reservation, attempt, decision, amendment, selected pool) is written to a hidden sibling and then hard-linked to its name: the link never replaces an existing record, and a second writer must hold identical bytes. Locks, reservation, result and input staging stay in the stage's single `01_generation/.state/` (staging by task and Source, then material and regime), never inside a campaign folder, so every rename and link stays on one file system. Inputs and results have separate recovery boundaries:

- **Inputs:** an input generation stages its new cases and batch metadata in its transaction, the staged `input_generation_manifest.json` last and before any final path changes, renames each new `inputs/` into its case and only then publishes the manifest, the one commit point. The next input generation of that batch settles an interrupted transaction under its input lock: without a staged manifest it is abandoned staging and is deleted; with one it is completed (missing renames, admission of the staged batch, then the manifest), unless that same manifest is already published, in which case it is finished and is deleted. A published manifest that is incomplete or invalid is always refused.
- **Replacements of a stopped feeder:** the next feed, also that of a restarted driver, goes on from what it finds. A replacement with its manifest is only admitted, and what is left of its transaction stays unread in staging. For one reserved without it the feed completes the staged inputs or generates them again. One not yet reserved is planned again from the decisions recorded by then. Inputs generated again must match the reservation bit for bit, so without a staged manifest the feed needs the CPU type of the stopped feeder ([Reproducibility](07_reproducibility_and_validation.md#source-snapshots-and-frozen-trees)); on another one it is refused with the name of the case until a rerun lands on that type. `fail-case` cannot decide such a case, because it has no attempt.
- **Results:** the conversion reads a written `case.h5` back once (identity attributes, names, units, shapes, finite values) before it takes its name; from then on its SHA-256 is the check. A staged `result/` holds its `_SUCCESS` before it is renamed into the case; an existing `result/` is never replaced.

</details>

<details>
<summary><strong>Stored records</strong></summary>

| Record | Content |
| --- | --- |
| `_record/campaign_plan.json` | Immutable effective science, design recipe, original design sizes per material and design kind, seeds and `seed_key`, per-batch design seeds and point digests, configuration content, physical mapping, producer identity, model reference and hash; a plan whose case assignments differ from those its scientific digest binds is refused |
| `_record/execution/run.json` | Mutable ledger: node jobs (seat, token, allocation, draining, next ticket), dispatch records (submission index, node job, ticket, step name, attempt, status) and the admitted source binding |
| `_record/execution/node_jobs/TOKEN/` | Node directory of one node job: `tickets/`, worker `receipts/`, `control/cancel`, `node.json`, `node_exit.json` |
| `materials/MATERIAL/_record/REGIME/resolved_generation_config.json` | Batch document validated by input admission and batch publication; its `time` section gives the physical start and horizon `status` reports per case |
| `materials/MATERIAL/_record/amendments/` | Append-only lowerings of the material's minimum success rate, one atomic numbered record each, with rate and reason |
| `_record/execution/epochs/` | Ordered execution-resource and source admission history |
| `case_NNNN/_record/reservation.json` | Durable allocation; the case directory appears only with it |
| `_record/execution/slurm/` | Phase and counters per dispatch (`JOB-SUBMISSION_INDEX.json`, for example `7001-3.json`) for live status |
| `_record/execution/interruptions/` | Worker-interruption receipts per dispatch (`JOB-SUBMISSION_INDEX.json`) |
| `_record/execution/license/` | Per case below `MATERIAL-REGIME/case_NNNN/`: how the licence wait of each dispatch ended (`JOB-SUBMISSION_INDEX.json`: seconds waited, checkouts, solver started or not) |
| `01_generation/.state/` (stage level, outside every campaign) | Lock anchors in `locks/` and staging in `staging/TASK~SOURCE_NAME/` (reservations, publications, input transactions), named by task, Source, material and regime |
| `case_NNNN/inputs/` | Case definition, sampled and derived parameters, seeds, rejection evidence, input reference and hashes in `case.json`; the spatial, scalar and schedule inputs in `inputs.h5` |
| `case_NNNN/_record/attempts/attempt_NNNN.json`, `case_NNNN/_record/decision.json` | Append-only classified attempts (a solver attempt's `reason_code` is `stalled`, `timed_out`, `solver_error` or `unclassified`; a conversion that found a negative water state records `negative_water_state` with its undershoot numbers in `evidence.negative_water_state`, an early end `transient_early_end` with `t_final_h` and `horizon_h` in `evidence.transient_early_end`, a final wet fraction outside its physical range `transient_final_status_out_of_range` with `f_wet_dm_final`, `lower_bound` and `upper_bound` in `evidence.transient_final_status_out_of_range`, a final status on the other side of the target than its stored series or off its last value `transient_target_disagreement` with `f_wet_dm_series_last`, `f_wet_dm_final` and `f_wet_dm_max` in `evidence.transient_target_disagreement`) and immutable terminal decisions (that of a twin with refused inputs holds its assignment and no case identities) |
| `case_NNNN/_record/attempts/run_NNNN/` | Evidence bundle of one failed execution: receipt and retained payload with its SHA-256 inventory |
| `result/evidence/status.json`, `timing.json` | Execution outcome and measured timing boundaries |
| `result/provenance.json` | Content inventory (paths relative to `result/`) and conversion provenance |
| `result/evidence/` provenance files | Execution environment and arguments, processing provenance |
| `result/case.h5`, `result/_SUCCESS` | Canonical physical output and hash-bound publication markers |
| `_record/selected_pool.json` | Sealed successful Source membership and artifact hashes |
| `_record/logs/` | Hard links of the campaign's job logs; the originals stay in `runtime/logs/` (see Logs) |
| `cases.csv` | Derived view, rewritten atomically and byte-identically whenever the campaign settles complete: one row per candidate in material and case order with `material`, `case_id`, `origin` (`original` or `replacement`), `outcome`, `reason_code`, `detail`, `duration_s`, for a transient campaign `simulated_end_h` and `final_bulk_moisture_wb` (a steady one has no time axis and shows neither), every parameter that the frozen plan's registry classifies as sampled as its own column (in registry order; no constants such as `T_flow_ref`, `p_ref`, `p_out`, `eps_min_global`, `eps_max_global`, no derived values), and `solver_log`, the campaign-relative path of the last failed attempt's retained COMSOL log (`stdout.log`); empty cells where a value does not apply (a failed attempt may have written no record, a parameter that is fixed in a material's registry is empty for that material). A successful row reads what admission requires of it, for both tasks: the `status.json` and `timing.json` of its evidence and, for a transient case, its canonical final bulk moisture; an unreadable one stops the rendering with an error that names the case and the file, and a successful case without its processed status is refused the same way when the campaign status is read |
| `source_snapshots/` (storage root, outside `01_generation/`) | Exact admitted source bytes shared by Generation, Datasets and ML |

Lock and staging records coordinate concurrent workers; inputs, decisions, outputs and snapshots are provenance.

</details>

## Retention and licence

`retention: compact` keeps grid, horizon, output fields and validation unchanged and limits stored execution payloads. COMSOL always runs with `-usebatchlic` (separate batch licence pool, never the GUI features of users at OST workstations).

<details>
<summary><strong>Retention, licence and cleanup</strong></summary>

**Retention.**

- Successful cases keep canonical HDF5, solver log, timing, execution and processing provenance and publication evidence; COMSOL exports and the solved `.mph` model are omitted. Full retention keeps both in `result/evidence/`.
- Failed attempts of every failure stage, conversion and publication included, keep status, stop, timing, provenance, the transient time-stepping history `runtime/solver_steps.csv` (step, simulated time and step size in seconds, solver counts, time-step and nonlinear failures) and the logs: a log above 1 MiB keeps a bounded head and tail copy plus the complete log as `NAME.log.gz`; the omitted exports, converted HDF5 and solved model are recorded. Full retention keeps them.
- A failed attempt never carries a success marker.

**Licence.**

- COMSOL always runs with `-usebatchlic`: it uses the separate batch licence pool (COMSOLBATCH, CFDBATCH, HEATTRANSFERBATCH, two seats each for CFD and heat transfer) and never the GUI features COMSOL, CFD and HEATTRANSFER of users at OST workstations.
- A batch seat counts once per user and per model: the licence server groups checkouts by user and model hash. One Generation with one template therefore holds one CFDBATCH and one HEATTRANSFERBATCH seat (the pool has two of each) whatever `node_jobs` is, across several node jobs and hosts (measured 27 and 28 October 2026 across five hosts at once, probe job 873137, no licence error), and at most two distinct flow models of one user can run at once. The licence does not limit the number of node jobs; the limit is the cluster.
- Every user running COMSOL (batch or GUI) also holds one of the five COMSOLUSER seats, again once per user across hosts (the five hosts of probe 873137 held one), so Generation costs GUI users one COMSOLUSER seat while it runs; with four other users in the GUI this fills the pool.

**Scratch.**

- COMSOL also runs with `-autosave off -recoverydir WORK/comsol/recovery -tmpdir WORK/comsol/tmp` before the `batch` target, so recovery files and temporaries stay inside the case workspace instead of `~/.comsol` and are removed with it.
- Node jobs request `--signal=B:TERM@120`; the node worker forwards TERM to each running case step (`scancel --signal=TERM JOB.STEP`), whose case worker stops COMSOL and removes its scratch before the time limit; a forced cancellation or an out-of-memory kill leaves it behind. A signal that arrives only after the case worker has ended is ignored: the step ends with the worker's status.
- Each case has one directory `vp2-case-*` in its node job's folder `RUNTIME_ROOT/work/vp2-generation-JOBID/` on the project filesystem, not on the node's `TMPDIR`: a long case needs 14 to 30 GB while it runs and the node's `/tmp` holds 70 GB (eight long cases filled it on 2026-12-09). Three node jobs can hold up to about 1.4 TB there at once. The COMSOL version probe of the node preflight still uses the node's `TMPDIR`.
- At its start each node job removes the folders `vp2-generation-JOBID` of the same user whose job is no longer in the Slurm queue (`sweep_dead_job_scratch` in `scripts/generation_node.sh`) and logs each removal to its error log. It reads the queue over all partitions and job states and removes nothing when the answer does not list the node job itself.

</details>

## Timing fields

Retained timing is the measured execution time of a case, without queue time; physical simulation hours are unrelated to wall-clock time.

<details>
<summary><strong>Timing fields</strong></summary>

| Field | Boundary |
| --- | --- |
| `comsol_stationary_airflow_seconds`, `comsol_transient_drying_seconds` | COMSOL's top-level `Solution time` per solver block |
| `comsol_scientific_solver_seconds` | Sum of the required solver-phase records |
| `comsol_process_seconds` | Wall time of the COMSOL process wrapper |
| `export_conversion_seconds` | Export validation and conversion |
| `license_wait_seconds` | Time lost to refused licence checkouts before the COMSOL start that solved the case |
| `publication_seconds` | Staging of the result up to its publication |
| `complete_execution_s` | Complete case execution, without queue time |

Missing or ambiguous solver records stay unavailable with diagnostics. Startup, model loading and meshing have no separate clocks; queue wait and the Generation-to-Dataset duration are not measured by the case timer. Physical simulation hours are unrelated to wall-clock time.

</details>
