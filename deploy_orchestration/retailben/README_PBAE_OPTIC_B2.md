# PBAE Pilot Runner for B2 (RetailBen): PDDL + OPTIC-CLP

This README documents `pbae_pilot_runner.py`. The script generates one planning-based service-agentification ordering for each B2 runtime condition. It uses live measurements from the RetailBen experiment runner to build policy-specific PDDL planning problems, invokes OPTIC-CLP, and selects one sequence per runtime using the same coverage and cumulative quality-exposure quantities used by the SBESO pilot.

> **Pilot versus final evaluation.** The pilot uses measured architecture-state medians and point-estimate admission decisions. Its selected sequences are then frozen and replayed by the existing main 60-policy pipeline, which should apply the main experiment's full statistical acceptance predicates and run counts. The pilot output is not a replacement for that final replay.

## 1. What the runner does

For each selected runtime condition, the runner:

1. Measures the original all-microservice baseline.
2. Measures every possible agentified-service subset for the active B2 service scope.
3. Converts these measured states into numeric quality values and compiles a PDDL domain/problem for each selected acceptance policy.
4. Runs OPTIC-CLP once per policy and parses complete service-order plans from the planner output.
5. Validates each parsed plan against the measured state transitions and that policy's admission decisions.
6. Replays every unique OPTIC-generated sequence against the full 60-policy grid using the SBESO trajectory evaluator.
7. Selects the single candidate with the best aggregate scalar score for that runtime and writes it to `pbae_optic_B2_orderings.json`.

The result is **one selected ordering per runtime**, not a Pareto archive. The sequence for C1 can differ from C2, and so on, because the architecture measurements and policy decisions are runtime-specific.

## 2. B2 service scope

The default configuration uses the ten services specified for B2:

| ID | Service | Service endpoint | Agent endpoint |
|---|---|---|---|
| s1 | Notification | `notification_service:8011` | `notification_agent:8011` |
| s2 | Pricing | `pricing_service:8002` | `pricing_agent:8002` |
| s3 | Payment | `payment_service:8007` | `payment_agent:8007` |
| s4 | Cart | `shopping_cart_service:8003` | `shopping_cart_agent:8003` |
| s5 | Subscription | `subscription_service:8010` | `subscription_agent:8010` |
| s6 | Inventory | `inventory_service:8001` | `inventory_agent:8001` |
| s7 | Catalog | `product_catalog_service:8008` | `product_catalog_agent:8008` |
| s8 | Procurement | `procurement_service:8009` | `procurement_agent:8009` |
| s9 | Shipment | `shipment_service:8006` | `shipment_agent:8006` |
| s10 | Order | `order_service:8000` | `order_agent:8000` |

The Notification port defaults to `8011` and can be overridden with `--notification-port`.

### Nine-service compatibility mode

Earlier B2 CRI/GRO runner versions excluded Notification and used only `s2`–`s10`. To reproduce that scope, pass `--exclude-notification`. Do this **only if the main 60-policy runner also excludes s1**. The PBAE ordering must contain exactly the same services as the pipeline that consumes it.

The script records the selected scope in the output metadata and isolates the measurement cache and planner log by scope. Use a separate `--out-dir` when maintaining independent ten-service and nine-service result sets.

## 3. Runtime conditions

The runner uses the following eight runtime configurations:

| Runtime | Model | Temperature | Concurrency |
|---|---|---:|---:|
| C1 | `llama3.2:3b` | 0.0 | 20 |
| C2 | `llama3.2:3b` | 0.0 | 100 |
| C3 | `llama3.2:3b` | 0.8 | 20 |
| C4 | `llama3.2:3b` | 0.8 | 100 |
| C5 | `llama3:8b` | 0.0 | 20 |
| C6 | `llama3:8b` | 0.0 | 100 |
| C7 | `llama3:8b` | 0.8 | 20 |
| C8 | `llama3:8b` | 0.8 | 100 |

## 4. The 60 acceptance policies

Each policy is defined by a latency-inflation threshold, a minimum QA quality score, and a fixed failure-rate SLO:

- Latency threshold, \(\epsilon_L\): 40%, 50%, ..., 150% (12 values).
- QA threshold, \(\tau_{QA}\): 90, 92.5, 95, 97.5, and 100 (5 values).
- Failure-rate threshold, \(\epsilon_{SLO}\): 2 percentage points (fixed).

This gives \(12 \times 5 = 60\) policies. Their identifiers have the form `L90_QA100`.

For a measured candidate architecture \(Y\), the pilot admission rule is:

\[
 dL(Y) \leq \epsilon_L,
 \qquad
 100 - QA_{abs}(Y) \geq \tau_{QA},
 \qquad
 dF(Y) \leq 2\text{ pp}.
\]

Here, \(QA_{abs}(Y)\) is the candidate's absolute QA-inconsistency rate converted to percentage points. The `dL`, `dQA`, and `dF` values stored with each state are baseline-relative changes; `dQA` and `dF` are in percentage points. The failure predicate is inclusive (`<= 2 pp`) in this B2 runner.

The experiment runner supplies the raw p95 latency, QA-inconsistency rate, and failure rate. The pilot calculates the baseline-relative deltas and applies the above gate locally.

## 5. Architecture states and live measurements

An architecture state is a subset \(X\) of services that have been agentified. A state with no agentified services is the original microservice baseline; a state containing `s2` and `s4`, for example, means those two services are represented by agents while the other services remain microservices.

With ten services, the runner measures:

\[
 2^{10} = 1,024
\]

states per runtime, including the baseline. With `--exclude-notification`, it measures \(2^9 = 512\) states per runtime. The measurements are exhaustive over subsets because any subset can be a predecessor state for some service-ordering trajectory.

For each runtime/state pair, the `Evaluator`:

- Computes the service and agent endpoint lists from the state.
- Deploys the corresponding architecture using the configured deployment script.
- Invokes the B2 experiment-runner module.
- Parses p95 latency, QA-inconsistency rate, and failure rate from its JSON output.
- Stores raw measurements in a JSONL cache and calculates medians and baseline-relative deltas.

A cached state is reused instead of being measured again when enough runs are already available. The default is one pilot run per state (`--runs-per-state 1`); it can be increased for more stable pilot estimates. The `evaluations_*.jsonl` files are separated by service scope and keyed by runtime and canonical state.

### Experiment-runner interface

The runner invokes the configured module using `python -m <runner-module>` and preserves the B2 positional argument contract used by the direct B2 runner. It forwards the migration-order label, `Full` predicate mode, step indicator, comma-separated microservice and agent endpoints, permissive pilot thresholds, governance/target/temporal-propagation settings, ranked-service argument, temperature, model, and concurrency.

The default target is `order_service`; it can be changed with `--target`. By default, the ranked-services positional argument is a zero-score list in the active service order. To forward a real ranked-services list, pass `--ranked-services-json` with a JSON array shaped as `[[service_endpoint, score], ...]`, containing every endpoint in the active scope exactly once.

The deployment and shutdown scripts default to `./deploy-local.sh` and `./shutdown-local.sh`. The runner shuts down the last deployed state at the end of each runtime, including when processing exits through an exception after deployment.

## 6. SBESO-derived quality exposure

The PBAE planner uses the same state-quality function as SBESO. For a measured architecture state \(X\):

\[
Q(X) = w_L\frac{dL(X)}{S_L}
     + w_{QA}\frac{dQA(X)}{S_{QA}}
     + w_F\frac{dF(X)}{S_F}.
\]

The default normalization scales are:

- \(S_L=150\) percentage points of latency inflation;
- \(S_{QA}=10\) percentage points of QA-inconsistency increase;
- \(S_F=2\) percentage points of failure-rate increase.

The default quality weights are \(w_L=w_{QA}=w_F=1/3\). The runner normalizes the three weights to sum to one if custom values are supplied. The deltas are signed, so a measured improvement relative to baseline can contribute a negative component to \(Q(X)\).

For one policy trajectory with \(N\) service decisions, let \(X_t\) be the committed architecture after decision \(t\). The path exposure is:

\[
J_{path}(\theta,\pi) = \frac{1}{N}\sum_{t=1}^{N}Q(X_t).
\]

The mean cumulative quality exposure for a sequence is the average over the 60 policies:

\[
\overline J_{path}(\pi) = \frac{1}{60}\sum_{\theta\in\Theta}
J_{path}(\theta,\pi).
\]

**Accepted transition:** the candidate becomes the committed architecture and the step charges \(Q(\text{candidate})\).

**Rejected transition:** the candidate is not committed; the architecture remains at the predecessor and the step charges \(Q(\text{predecessor})\). The rejected candidate is still measured and used to determine admission, but it is not treated as a committed state for the path-cost calculation.

This is the same trajectory-exposure convention used by the B2 SBESO pilot.

## 7. PDDL model

The script separates the PDDL into a reusable runtime-specific problem and a policy-specific action domain. This lets the same measured architecture qualities be reused across the policy runs.

### 7.1 Domain types, predicates, and numeric fluents

The generated domain declares two types:

- `service`: the service identifiers in the active scope (`s1`–`s10` by default);
- `arch`: every possible architecture subset, named `a0000`, `a0001`, and so on.

It declares these predicates:

- `(at ?a - arch)`: the current committed architecture;
- `(remaining ?s - service)`: the service has not yet been considered;
- `(done ?s - service)`: the service has received its accept/reject decision.

It declares these numeric functions:

- `(quality ?a - arch)`: the precomputed \(Q(X)\) value for a state;
- `(path-cost)`: the cumulative committed-state quality cost along the plan;
- `(agent-count)`: the number of accepted service transformations.

### 7.2 Grounded accept/reject actions

For every service \(s\) and every predecessor state \(X\) that does not already contain \(s\), the script forms the candidate state \(Y=X\cup\{s\}\). It applies the current policy's pilot gate to the measured metrics of \(Y\), then writes exactly one applicable action for that transition:

- `accept-service-...` if \(Y\) passes the policy;
- `reject-service-...` if \(Y\) fails the policy.

Both action variants require the planner to be at predecessor architecture \(X\) and the service to be marked `remaining`.

An **accept** action removes `(at X)`, adds `(at Y)`, removes `(remaining s)`, adds `(done s)`, increments `(agent-count)` by one, and increases `(path-cost)` by \(Q(Y)\).

A **reject** action removes `(remaining s)`, adds `(done s)`, leaves `(at X)` unchanged, and increases `(path-cost)` by \(Q(X)\).

Because the domain is generated separately for each policy, the applicable accept/reject variant is already determined by that policy's measured gate outcome. The planner therefore searches for the sequence of service decisions; it does not estimate or simulate stochastic runtime behavior inside PDDL.

For ten services, each policy-specific domain has:

\[
N\,2^{N-1}=10\times512=5,120
\]

grounded transition actions. For the nine-service compatibility scope, the count is \(9\times256=2,304\).

The domain uses STRIPS actions and numeric fluents, with the transitions grounded in advance. It avoids conditional effects and negative preconditions.

### 7.3 Problem initial state, goal, and metric

For each runtime, the problem initial state places the planner at the all-microservice architecture (`a0000`), marks every service as `remaining`, sets `(path-cost)` and `(agent-count)` to zero, and initializes `(quality aXXXX)` for every measured architecture subset.

The goal requires every service to be `done`. Thus, every complete plan contains exactly one accept/reject action per service and represents a complete permutation.

OPTIC minimizes the following numeric metric:

\[
M_{PDDL}=w_{path}\,path\text{-}cost
+w_{coverage}\,(N-agent\text{-}count).
\]

For a single policy, dividing this metric by \(N\) gives the corresponding weighted objective:

\[
w_{coverage}(1-C_{Ag})+w_{path}J_{path}.
\]

The constant factor \(N\) does not change which sequence minimizes the metric. This is how the PDDL plan metric aligns with the two SBESO quantities while giving OPTIC the single scalar metric it requires.

## 8. OPTIC planning and best-order selection across 60 policies

The selection procedure is deliberately two-stage.

### Stage A — policy-specific plan generation

For each runtime condition and each of the 60 policies:

1. Write a policy-grounded PDDL domain using the measured candidate-state admission results.
2. Use the runtime-specific problem file containing all state-quality values.
3. Invoke OPTIC-CLP as `<optic-command> <domain.pddl> <problem.pddl>`.
4. Parse complete plan action sequences from the combined standard output and standard error.
5. Validate that the plan has exactly \(N\) actions, visits services exactly once, follows the correct predecessor-to-candidate bitmask transition, and uses the accept/reject action variant consistent with the policy gate.
6. Add each valid sequence to a de-duplicated candidate pool and record the policy that produced it.

OPTIC is invoked without `-N` so that it can continue cost-improving search rather than stopping after the first plan. It is treated as an anytime planner: if the per-policy timeout is reached, any complete valid plans already returned are retained. If a policy run yields no complete valid plan, the script raises an error for that runtime/policy rather than silently inventing an ordering.

### Stage B — full-grid replay and one-order selection

The unique candidate sequences collected from the planner are each replayed through **all 60 policies**, even when `--policy-ids` was used to restrict the planner runs for a smoke test.

For each candidate sequence \(\pi\), the runner calculates:

- mean final agentification coverage \(\overline C_{Ag}(\pi)\);
- mean cumulative quality exposure \(\overline J_{path}(\pi)\).

It then calculates the PBAE scalar selection score:

\[
J_{PBAE}(\pi)=
 w_{coverage}(1-\overline C_{Ag}(\pi))
 +w_{path}\overline J_{path}(\pi).
\]

The default weights are \(w_{coverage}=0.5\) and \(w_{path}=0.5\). The script normalizes them to sum to one if custom values are provided.

The selected ordering is the candidate with the lowest scalar score. Ties are resolved by (1) higher mean final coverage, (2) lower mean cumulative quality exposure, and (3) lexicographic order of the sequence's service indices. The output also records `source_policy_ids`, identifying which policy-specific OPTIC runs returned the selected sequence.

The important consequence is that the final best ordering is **not simply the plan returned for the reference policy**. It is selected after evaluating the union of planner-generated candidates against the complete policy grid.

### Scope of the optimality claim

The output is the best aggregate-scoring ordering among the complete valid plans returned by the OPTIC runs. It is not a proof of global optimality over all \(N!\) permutations. With ten services there are \(10!=3,628,800\) possible orderings; OPTIC explores the PDDL search space within its anytime search and configured timeout.

## 9. Running the pilot

### Requirements

- Python 3 and NumPy (`pip install numpy`).
- OPTIC-CLP installed and accessible in `PATH`, or pass its executable path via `--optic-command`.
- The B2 experiment-runner module importable from the configured Python environment.
- Working B2 deployment and shutdown scripts.
- The endpoint names and ports in `SERVICE_ROWS` must match the deployment environment.

### Full run: all eight runtimes, all 60 policies

```bash
python pbae_pilot_runner_b2.py \
  --notification-port 8011 \
  --optic-command optic-clp \
  --runner-module <your.B2.runner.module> \
  --experiment-cwd ../.. \
  --out-dir pbae_optic_B2_results
```

`--runner-module` is required. `--optic-command` defaults to `optic-clp`, and `--notification-port` defaults to `8011`.

### Smoke test: one runtime and one planner policy

```bash
python pbae_pilot_runner_b2.py \
  --runtime-ids C1 \
  --policy-ids L90_QA100 \
  --runs-per-state 1 \
  --planner-timeout-seconds 120 \
  --optic-command optic-clp \
  --runner-module <your.B2.runner.module> \
  --experiment-cwd ../.. \
  --out-dir pbae_optic_B2_smoke
```

This reduces the number of policy-specific OPTIC calls to one for C1, but it still measures all architecture subsets for C1. Any sequence generated by that one policy is still replayed across the full 60-policy grid before it is selected. This is a smoke test, not the complete 60-policy planner candidate-generation procedure.

### Nine-service scope matching older CRI/GRO runs

```bash
python pbae_pilot_runner_b2.py \
  --exclude-notification \
  --runner-module <your.B2.runner.module> \
  --experiment-cwd ../.. \
  --out-dir pbae_optic_B2_s2_s10_results
```

Use this only if the main execution pipeline excludes Notification too.

## 10. Command-line options

| Option | Default | Purpose |
|---|---|---|
| `--out-dir` | `pbae_optic_B2_results` | Output directory. |
| `--runtime-ids` | all C1–C8 | Restrict execution to selected runtime IDs, e.g. `C1,C2`. |
| `--policy-ids` | all 60 | Restrict policy-specific OPTIC runs, e.g. `L90_QA100`; selected plans are still replayed over all 60 policies. |
| `--optic-command` | `optic-clp` | OPTIC executable or command prefix. Do not append `-N`. |
| `--planner-timeout-seconds` | `120` | Timeout per policy-specific OPTIC run; complete plans returned before timeout are retained. |
| `--experiment-timeout-seconds` | `7200` | Timeout for one experiment-runner invocation. |
| `--runs-per-state` | `1` | Pilot measurements per architecture state and runtime. |
| `--rate-scale` | `fraction` | Whether returned QA/failure rates are fractions or percentages. |
| `--latency-scale` | `150.0` | Normalization scale for latency inflation in \(Q(X)\). |
| `--qa-scale` | `10.0` | Normalization scale for QA degradation in percentage points. |
| `--failure-scale` | `2.0` | Normalization scale for failure degradation in percentage points. |
| `--w-l`, `--w-qa`, `--w-f` | `1/3` each | Weights for the three quality-cost components; normalized internally. |
| `--w-coverage` | `0.5` | Weight for one minus mean final coverage in the PBAE scalar score. |
| `--w-path` | `0.5` | Weight for mean cumulative quality exposure in the PBAE scalar score. |
| `--fresh` | off | Remove prior output, cache, planner log, and PDDL files before running. |
| `--rerun-completed` | off | Recompute runtimes already present in the output JSON. |
| `--keep-pddl` | off | Retain one problem file per runtime and one domain file per runtime/policy. |
| `--deploy-script` | `./deploy-local.sh` | Deployment script. |
| `--shutdown-script` | `./shutdown-local.sh` | Shutdown script. |
| `--runner-module` | required | Import path of the B2 experiment-runner module. |
| `--experiment-cwd` | `../..` | Working directory for the experiment runner. |
| `--target` | `order_service` | Target argument passed to the B2 experiment runner. |
| `--migration-order-label` | `Ranked` | Migration-order label passed to the experiment runner. |
| `--ranked-services-json` | zero-score list | Optional JSON `[[endpoint, score], ...]` passed to the runner. |
| `--notification-port` | `8011` | Notification service/agent port for s1. |
| `--exclude-notification` | off | Switch to the older nine-service `s2`–`s10` scope. |

The SBESO quality weights and PBAE scalar weights are each normalized to sum to one. All scales and weights are stored in the output metadata.

## 11. Output files

For the default ten-service scope, the output directory contains:

| File | Description |
|---|---|
| `pbae_optic_B2_orderings.json` | Main result: one selected ordering per completed runtime, including its full 60-policy replay. |
| `evaluations_s1_s10.jsonl` | Cached raw per-run measurements for every runtime/state pair. |
| `planner_runs_s1_s10.jsonl` | One JSONL record per runtime/policy planner run, including timeout/return status and parsed candidate sequences. |
| `pddl/domain_current.pddl` | Most recently written policy-specific domain when `--keep-pddl` is off. |
| `pddl/problem_current.pddl` | Most recently written runtime-specific problem when `--keep-pddl` is off. |
| `pddl/domain_Cx_<policy>.pddl` | Per-runtime/per-policy domains when `--keep-pddl` is on. |
| `pddl/problem_Cx.pddl` | Per-runtime problem files when `--keep-pddl` is on. |

For the nine-service scope, cache and planner log filenames use the `_s2_s10` suffix.

### Main JSON structure

At the top level, the result contains `meta` and `runtimes`. Each completed runtime contains:

- `runtime`: model, temperature, and concurrency configuration;
- `baseline_medians`: raw baseline p95, QA rate, and failure rate;
- `search`: OPTIC run counts, timeout counts, candidate counts, selection score, weights, and per-policy planner summaries;
- `n_best_orderings`: always `1`;
- `best_ordering`: selected sequence, objective values, scalar score, and all 60 policy replay records;
- `sequence_service_ids` and `sequence_service_names`: convenience fields copied from `best_ordering` for downstream loaders.

The main downstream field is `runtimes.Cx.sequence_service_ids`. It is a complete ordered list of service IDs for that runtime and can be passed to the frozen-order 60-policy execution runner. The corresponding service names are included for readability.

A policy replay record contains the final state, final coverage, accepted/rejected counts, mean committed path quality cost, and one decision record per service. Each decision records the service being considered, predecessor state, candidate state, decision, committed state, and candidate degradation metrics.

## 12. Resuming, inspecting, and troubleshooting

- **Resume measurements:** rerunning without `--fresh` loads the existing scope-specific JSONL cache and only measures architecture states that do not yet have the requested number of runs.
- **Resume completed runtimes:** existing runtime results are skipped unless `--rerun-completed` is set.
- **Clean restart:** use `--fresh` to delete the current output JSON, relevant cache and planner log, and generated PDDL files in the output directory.
- **Inspect PDDL:** use `--keep-pddl`; otherwise the current domain/problem files are overwritten as the loop advances.
- **Planner not found:** install OPTIC-CLP or provide its full path with `--optic-command`.
- **No complete plan parsed:** check the OPTIC output, PDDL files, and per-policy gate/action construction. The runner raises an error if a policy yields no complete, gate-consistent service permutation.
- **Planner timeout:** a timed-out run may still contribute complete plans emitted before timeout. The timeout and return status are recorded in `planner_runs_*.jsonl` and the output search statistics.
- **Output scope mismatch:** use a separate output directory when switching between ten-service and nine-service scopes.
- **Runner metric parsing error:** check that its JSON output exposes p95 latency, QA-inconsistency rate, and failure rate under one of the field names accepted by `payload_metrics`.

## 13. Interpretation and limitations

1. **One best sequence, not a Pareto set.** PBAE's output deliberately reduces the set of OPTIC-generated candidate plans to one sequence per runtime using a weighted scalar objective. SBESO, in contrast, retains a set of non-dominated service sequences.
2. **The scalarization is explicit.** The default equal weighting of coverage loss and path exposure is a modeling choice. Different `--w-coverage` and `--w-path` values can select a different ordering; report the values used with any results.
3. **Candidate-limited optimality.** The selected plan is best among the complete, valid plans OPTIC returned within the configured search/time budget. It is not a proof that no better permutation exists in the full \(N!\) sequence space.
4. **Pilot admission is point-estimate based.** Final statistical acceptance and all final-run replication should be performed by the main 60-policy pipeline after the orderings are frozen.
5. **A policy subset changes candidate generation.** `--policy-ids` is intended for smoke testing. It limits which policy-specific PDDL planning problems are solved, but candidate plans are still scored under all 60 policies. Use the default (all policies) for the full PBAE pilot.
6. **Sample ordering JSON files are fixtures.** Any sample JSON created for integration testing is synthetic and must not be treated as output from a live OPTIC run or as empirical evidence.

---

## Function reference

| Function / class | Responsibility |
|---|---|
| `configure_service_scope()` | Selects the ten-service default or nine-service compatibility scope and rebuilds service IDs/state-space sizes. |
| `state_key()`, `mask_for_state()`, `state_for_mask()`, `arch_name()` | Convert service subsets to canonical IDs, integer bitmasks, and PDDL architecture constants. |
| `config_for_state()` | Maps an agentified subset to the remaining microservice endpoints and agent endpoints. |
| `deploy()`, `shutdown()` | Invoke architecture deployment and cleanup scripts. |
| `parse_payload()`, `payload_metrics()` | Extract runner JSON and parse p95 latency, QA-inconsistency rate, and failure rate. |
| `deltas()`, `median_raw()`, `median_delta()` | Compute baseline-relative degradation and median measurements. |
| `ranked_services_arg()`, `run_experiment()` | Build the runner's ranked-services positional argument and invoke the B2 experiment-runner module. |
| `Evaluator._runs()` | Deploy and measure a state, using the runtime/state cache when possible. |
| `Evaluator.measure_baseline()` | Measure the original all-microservice baseline. |
| `Evaluator.record()` | Return the cached or measured record for one architecture state, including coverage and degradation deltas. |
| `load_cache()` | Load the JSONL architecture measurement cache. |
| `pilot_admitted()` | Apply the latency, QA, and failure predicates for one policy using pilot point estimates. |
| `quality_penalty()` | Calculate the normalized weighted SBESO state-quality value \(Q(X)\). |
| `evaluate_ordering()` | Replay a complete service sequence over all 60 policies and aggregate coverage/path metrics. |
| `aggregate_score()` | Calculate the weighted scalar PBAE selection score over the full-grid replay metrics. |
| `write_domain()` | Compile the measured predecessor/candidate transitions into policy-specific accept/reject PDDL actions. |
| `build_problem()` | Write the runtime-specific PDDL initial state, all state-quality values, goal, and numeric metric. |
| `verify_plan_actions()` | Validate a parsed plan's number/order of services, architecture transitions, and gate-consistent action types. |
| `parse_optic_plans()` | Extract complete service permutations from OPTIC output. |
| `resolve_optic_command()` | Resolve the configured OPTIC executable or command prefix. |
| `run_optic()` | Invoke OPTIC-CLP and return combined output, exit status, and timeout status. |
| `atomic_write_json()` | Write the main JSON result safely through a temporary file and rename. |
| `run()` | Orchestrate scope setup, runtime processing, exhaustive state measurement, per-policy PDDL/OPTIC calls, candidate scoring, result serialization, and cleanup. |
| `parse_args()` | Define CLI flags, defaults, and validation/weight normalization. |
