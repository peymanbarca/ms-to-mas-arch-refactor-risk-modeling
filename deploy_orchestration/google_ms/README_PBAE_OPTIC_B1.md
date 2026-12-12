# PBAE Pilot Runner for B1 (Google Online Boutique)

`pbae_pilot_runner.py` implements **Planning-Based Architecture Evolution (PBAE)** for Benchmark 1 using **PDDL** and the **OPTIC-CLP** temporal/numeric planner. Its purpose is to obtain one runtime-specific service-agentification ordering, freeze that ordering, and pass it to the existing B1 main runner for the full 60-policy experiment.

The runner measures the B1 architecture state space, compiles the measured results into policy-grounded PDDL planning problems, invokes OPTIC, validates the resulting plans, and selects one aggregate-best ordering for each runtime condition.

> **Pilot vs. main experiment:** This script uses pilot measurements and point-estimate admission decisions to discover the order. It does not replace the main runner's final repeated-run/statistical acceptance procedure. The selected ordering should be replayed through the existing full B1 pipeline under its final predicates.

---

## 1. B1 configuration

### 1.1 Services

The runner uses the following nine service/agent pairs:

| ID | Service | Service endpoint | Agent endpoint |
|---|---|---|---|
| s1 | Currency | `currency_service:5053` | `currency_agent:5053` |
| s2 | Catalog | `product_catalog_service:5055` | `product_catalog_agent:5055` |
| s3 | Ad | `ad_service:5057` | `ad_agent:5057` |
| s4 | Cart | `cart_service:5054` | `cart_agent:5054` |
| s5 | Recommend | `recommendation_service:5058` | `recommendation_agent:5058` |
| s6 | Shipping | `shipping_service:5051` | `shipping_agent:5051` |
| s7 | Email | `email_service:5056` | `email_agent:5056` |
| s8 | Payment | `payment_service:5052` | `payment_agent:5052` |
| s9 | Checkout | `checkout_service:5050` | `checkout_agent:5050` |

An architecture state is the set of services currently agentified. For example, `{s1, s4, s9}` means that Currency, Cart, and Checkout are running as agents while the other six remain microservices.

### 1.2 Runtime matrix

The runner uses the same eight runtime conditions as the B1 SBESO pilot:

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

PBAE is run independently for each runtime, so the selected ordering can differ across C1–C8.

### 1.3 Search spaces

There are two related search spaces:

- **Architecture states:** all subsets of the nine services, including the all-microservice baseline: `2^9 = 512` states.
- **Possible complete orderings:** all permutations of the nine services: `9! = 362,880` sequences.

The runner measures all 512 architecture states for each runtime. OPTIC searches policy-specific PDDL problems over valid sequences; it does not enumerate all 362,880 permutations explicitly.

---

## 2. The 60 acceptance policies

Each policy is a pair `theta = (epsilon_L, tau_QA)` with a fixed failure-rate threshold:

- `epsilon_L`: 40%, 50%, ..., 150% (12 values, step 10%).
- `tau_QA`: 90, 92.5, 95, 97.5, and 100 (5 values, step 2.5).
- `epsilon_SLO`: 2 percentage points for every policy.

This gives `12 * 5 = 60` policies. Their IDs follow the pattern `L<latency>_QA<quality>`, such as `L90_QA100`.

For a measured candidate architecture, the pilot admission rule is:

\[
\begin{aligned}
 dL &\leq \epsilon_L,\\
 100 - QA_{abs} &\geq \tau_{QA},\\
 dF &< 2\text{ pp},
\end{aligned}
\]

where:

- `dL` is p95-latency inflation relative to the all-microservice baseline, in percent.
- `QA_abs` is the absolute QA inconsistency rate in percentage points (not the increase over baseline).
- `dF` is the increase in failure rate relative to baseline, in percentage points.

The QA quality score used by the pilot gate is `100 - median absolute QA inconsistency rate`. The gate uses pilot medians/point estimates. In particular, the failure predicate is strict (`dF < epsilon_SLO`) in this B1 implementation.

---

## 3. End-to-end procedure

For each runtime condition, the runner performs the following workflow.

1. **Measure the baseline.** Deploy the all-microservice architecture and run the B1 experiment runner to obtain the baseline p95 latency, QA inconsistency rate, and failure rate.
2. **Measure all architecture subsets.** Enumerate the 511 non-empty subsets. Each subset represents the candidate architecture obtained by agentifying that service set. Measurements are cached by `(runtime, state)`.
3. **Calculate degradation and quality cost.** Convert raw measurements into baseline-relative `dL`, `dQA`, and `dF`, and calculate `Q(X)` for every architecture state.
4. **Build the runtime PDDL problem.** The problem initializes the baseline state and embeds the measured quality value for all 512 states.
5. **Generate one policy-grounded PDDL domain per selected acceptance policy.** For every possible predecessor-state/service transition, the domain contains an `accept` or `reject` action, as determined by the measured candidate metrics and that policy's gate.
6. **Run OPTIC for every policy.** OPTIC searches a complete service ordering under that policy's gate and minimizes the PDDL metric. The default run processes all 60 policies.
7. **Parse and validate plans.** The runner extracts complete action sequences from OPTIC output and rejects any sequence that violates the expected architecture-state transition or the policy's admission decision.
8. **Deduplicate candidate sequences.** If the same service permutation is found under multiple policies, it is kept once and its source policy IDs are recorded.
9. **Replay every candidate under all 60 policies.** Candidate plans are re-evaluated with the SBESO trajectory evaluator, regardless of which policy originally generated the plan.
10. **Select one best ordering per runtime.** Compute the aggregate PBAE score for every candidate and choose the lowest-scoring sequence. The ordering and its full policy replay are written to the output JSON.

The final choice is therefore **not necessarily just the plan returned for `L90_QA100` or any other single reference policy**. It is the best aggregate-scoring sequence among the unique OPTIC plans collected for that runtime and replayed under the complete policy grid.

---

## 4. Measurement and quality-cost model

### 4.1 Architecture measurements

The experiment runner is invoked through the same positional interface as the B1 SBESO pilot. For each state, the deployment configuration is split into:

- microservice endpoints for services not in the agentified set;
- agent endpoints for services in the agentified set.

The runner parses p95 latency, QA inconsistency rate, and failure rate from the returned JSON. It calculates degradation relative to the runtime's baseline:

\[
 dL(X)=100\frac{p95(X)-p95(X_0)}{p95(X_0)},
\]

\[
 dQA(X)=QA(X)-QA(X_0),\qquad dF(X)=F(X)-F(X_0),
\]

where the rate differences are expressed in percentage points. The default `--rate-scale fraction` assumes QA and failure rates are returned between 0 and 1; use `--rate-scale percent` if the experiment runner returns percentages between 0 and 100.

### 4.2 SBESO committed-state quality penalty

PBAE uses the same underlying quality penalty as the B1 SBESO pilot:

\[
Q(X)=w_L\frac{dL(X)}{S_L}
+w_{QA}\frac{dQA(X)}{S_{QA}}
+w_F\frac{dF(X)}{S_F}.
\]

Default scales and weights are:

| Term | Scale | Default weight |
|---|---:|---:|
| Latency | `S_L = 150` percent | `w_L = 1/3` |
| QA inconsistency | `S_QA = 10` pp | `w_QA = 1/3` |
| Failure rate | `S_F = 2` pp | `w_F = 1/3` |

The three quality weights are normalized to sum to one by argument parsing. The scales and weights can be changed with `--latency-scale`, `--qa-scale`, `--failure-scale`, `--w-l`, `--w-qa`, and `--w-f`.

### 4.3 Path exposure for an ordering

For a particular policy and sequence, let `X_t` be the committed architecture after the t-th service decision. If the candidate service is admitted, `X_t` becomes the candidate architecture. If it is rejected, the committed architecture remains the predecessor.

The path exposure for that policy is:

\[
J_{path}(\theta,\pi)=\frac{1}{N}\sum_{t=1}^{N}Q(X_t),\quad N=9.
\]

The rejected candidate is measured to make its admission decision, but is not charged as a committed state. Instead, the predecessor's `Q(X)` is charged for that step. This is the same rollback/committed-state convention used in the B1 SBESO evaluator.

For an ordering evaluated under all 60 policies, the runner computes:

- mean final coverage across the 60 policies;
- mean number of accepted services;
- mean cumulative quality exposure across the 60 policies;
- minimum and maximum final coverage;
- minimum and maximum policy path cost;
- all per-policy decisions and final states.

---

## 5. PDDL formulation

The PDDL formulation makes every possible service decision explicit. Each policy has its own domain because whether a transition is an `accept` or `reject` depends on that policy's thresholds.

### 5.1 Domain predicates and numeric fluents

The generated domain declares:

**Predicates**

- `(at ?a - arch)`: the currently committed architecture state.
- `(remaining ?s - service)`: a service has not yet been considered in the sequence.
- `(done ?s - service)`: the service has received its accept/reject decision.

**Numeric fluents**

- `(quality ?a - arch)`: measured `Q(X)` for an architecture state.
- `(path-cost)`: sum of committed-state quality charges accumulated over the plan.
- `(agent-count)`: number of services accepted so far.

The domain defines constants for services `s1`–`s9` and architecture states `a000`–`a511`.

### 5.2 Grounded accept/reject actions

For each service `s` and each predecessor state `X` that does not already contain `s`, the domain generates the corresponding transition to `Y = X union {s}`. The gate is evaluated using the measured metrics of `Y` under the policy being planned.

If `Y` is admitted, the domain creates an action of the form:

`(accept-service-sX-aPREDECESSOR-aCANDIDATE)`

Its effects:

- move the current state from predecessor `X` to candidate `Y`;
- mark service `s` as done and no longer remaining;
- add `Q(Y)` to `(path-cost)`;
- increment `(agent-count)` by one.

If `Y` is rejected, the domain creates the corresponding `reject-service` action. Its effects:

- leave `(at X)` unchanged;
- mark service `s` as done and no longer remaining;
- add `Q(X)` to `(path-cost)`.

Thus both actions progress the sequence by consuming one remaining service. Only the accept action changes the architecture state and increments agent count.

The actions are fully grounded and use STRIPS-style positive preconditions. This avoids the conditional effects and negative preconditions that this OPTIC-oriented domain is designed not to rely on. With nine services, there are `9 * 2^8 = 2,304` possible predecessor/service transitions in a policy domain; each transition has one accept or reject variant according to that policy's measured gate.

### 5.3 Runtime problem

The problem initializer:

- sets the current architecture to `a000` (the all-microservice baseline);
- marks all nine services as `remaining`;
- initializes `Q(a000)` through `Q(a511)` from the measured architecture records;
- sets `path-cost` and `agent-count` to zero.

The goal requires every service to be marked `done`. Therefore, every complete plan contains one decision for every service and defines a complete permutation of all nine services.

### 5.4 Numeric plan metric

OPTIC minimizes the generated metric:

\[
J_{PDDL}=w_{path}\cdot pathCost
+w_{coverage}\cdot(N-agentCount).
\]

For one policy, `pathCost` is the sum of the nine committed-state `Q(X_t)` charges, and `N - agentCount` is the number of services not admitted. Since both terms are scaled by the same constant `N` relative to their corresponding per-policy averages, this metric has the same ordering preference as:

\[
w_{coverage}(1-C_{Ag})+w_{path}J_{path}.
\]

The default planner weights are `w_coverage = 0.5` and `w_path = 0.5`. They are normalized to sum to one. Set them using `--w-coverage` and `--w-path`.

OPTIC requires a single numeric plan metric. This is why PBAE uses a weighted scalarization of the two SBESO quantities rather than returning a Pareto set as SBESO does.

---

## 6. How the best ordering is selected across all 60 policies

For each runtime:

1. The runner builds a PDDL problem containing the measured quality of all architecture states.
2. It generates a separate policy-grounded domain for each policy and invokes OPTIC.
3. The parser extracts each complete plan as a service permutation. `verify_plan_actions` checks that every action starts from the current architecture, adds exactly the service being considered when accepted, and matches the measured gate result for that policy.
4. All parsed unique permutations are inserted into the runtime's candidate pool. A candidate also records the policy ID(s) from which it was found.
5. Each unique candidate permutation is replayed under the complete `POLICIES` list (all 60 policies), not merely its source policy.
6. For candidate sequence `pi`, the aggregate score is:

\[
Score(\pi)=w_{coverage}\left(1-\overline C_{Ag}(\pi)\right)
+w_{path}\,\overline J_{path}(\pi),
\]

where both means are computed over all 60 policy replays.
7. The ordering with the lowest score is selected. Tie-breaking is deterministic: higher mean final coverage, then lower mean path exposure, then lexicographically smaller service-index sequence.

The selected record includes `source_policy_ids`, identifying which policy-specific OPTIC run(s) produced that permutation.

**Interpretation:** The result is the best aggregate ordering among the candidate plans actually returned and parsed from OPTIC for that runtime. OPTIC is run as a cost-improving/anytime planner, but its timeout and finite candidate pool mean the result is not a proof of global optimality over all 362,880 permutations.

---

## 7. Functions and responsibilities

| Function | Responsibility |
|---|---|
| `state_key` | Convert an agentified service set to a canonical `s1+s2+...` state key. |
| `mask_for_state` | Encode a service subset as an integer bit mask. |
| `state_for_mask` | Convert a bit mask back to the corresponding service set. |
| `arch_name` | Produce PDDL architecture identifiers such as `a000` and `a511`. |
| `config_for_state` | Split a state into microservice endpoints and agent endpoints for deployment. |
| `deploy` / `shutdown` | Invoke the deployment and shutdown shell scripts with the selected architecture and runtime model/temperature. |
| `parse_payload` | Extract the last JSON object from experiment-runner stdout. |
| `payload_metrics` | Read and validate p95 latency, QA inconsistency, and failure-rate metrics. |
| `as_pp` / `as_runner_rate` | Convert rate values between fractional and percentage-point representations. |
| `deltas` | Calculate baseline-relative `dL`, `dQA`, and `dF`. |
| `median_raw` / `median_delta` | Compute per-state median raw metrics and degradation values across pilot runs. |
| `run_experiment` | Invoke the configured B1 experiment-runner module using the existing positional argument contract. |
| `Evaluator._runs` | Load cached runs or deploy and measure a state until `runs_per_state` is satisfied. |
| `Evaluator.measure_baseline` | Measure the all-microservice baseline for the runtime. |
| `Evaluator.record` | Return the cached/measured metrics, service list, coverage, and degradation for an architecture state. |
| `load_cache` | Load the append-only JSONL state-measurement cache. |
| `pilot_admitted` | Apply the pilot latency, QA-quality, and failure predicates for a policy. |
| `quality_penalty` | Calculate the normalized weighted SBESO state cost `Q(X)`. |
| `evaluate_ordering` | Replay a service sequence under all 60 policies and produce coverage, path-exposure, and decision summaries. |
| `aggregate_score` | Calculate the weighted PBAE score used to select one ordering. |
| `pddl_number` | Format finite numeric fluent values for PDDL. |
| `write_domain` | Generate the grounded policy-specific accept/reject PDDL domain from measured transitions. |
| `build_problem` | Generate the runtime PDDL problem with the initial state, all 512 quality values, goal, and plan metric. |
| `verify_plan_actions` | Validate that a parsed OPTIC action sequence is complete and agrees with the policy's gates and state transitions. |
| `parse_optic_plans` | Extract unique complete service permutations from OPTIC output. |
| `resolve_optic_command` | Resolve the OPTIC executable or command prefix. |
| `run_optic` | Execute OPTIC with a per-policy timeout and capture stdout/stderr, including output returned before a timeout. |
| `atomic_write_json` | Write the result JSON atomically to avoid leaving a partially written result file. |
| `run` | Orchestrate runtime measurement, PDDL generation, OPTIC runs, candidate replay, selection, logging, and cleanup. |
| `parse_args` | Define and validate command-line configuration and normalize objective/quality weights. |

---

## 8. Execution

### 8.1 Requirements

- Python 3 with NumPy (`pip install numpy`).
- OPTIC-CLP installed separately and available on `PATH`, or provide its executable path using `--optic-command`.
- The B1 experiment runner module accessible from the configured working directory.
- Working deployment and shutdown scripts, normally `./deploy-local.sh` and `./shutdown-local.sh`.
- Access to the B1 services, agents, and the model runtimes specified in the script.

The default OPTIC command is `optic-clp`. The script invokes it with the domain and problem file paths. Do **not** add OPTIC's `-N` option: the implementation is intended to allow cost-improving search to continue until the timeout rather than stopping at the first solution.

### 8.2 Full pilot: all 8 runtimes and 60 policies

```bash
python pbae_pilot_runner_b1.py \\
    --optic-command optic-clp \\
    --runner-module refactored_architecture.google_ms.exp_runner_auto \\
    --experiment-cwd ../.. \\
    --out-dir pbae_optic_B1_results
```

The defaults are:

- all eight runtimes C1–C8;
- all 60 policy-specific planning problems per runtime;
- one pilot experiment run per architecture state;
- 120 seconds per OPTIC invocation;
- 7,200 seconds experiment-runner timeout;
- `checkout_service` as the target argument passed to the runner;
- 0.5 coverage weight and 0.5 path-exposure weight.

### 8.3 Smoke test: one runtime and one policy

A small test can be used to validate connectivity, runner arguments, PDDL generation, and plan parsing before the full pilot:

```bash
python pbae_pilot_runner_b1.py \\
    --runtime-ids C1 \\
    --policy-ids L90_QA100 \\
    --runs-per-state 1 \\
    --planner-timeout-seconds 120 \\
    --optic-command optic-clp \\
    --runner-module refactored_architecture.google_ms.exp_runner_auto \\
    --experiment-cwd ../.. \\
    --out-dir pbae_optic_B1_smoke
```

`--policy-ids` reduces the policy-specific OPTIC problems used to construct the candidate pool. However, every candidate ordering produced by the smoke test is still replayed across the full 60-policy grid for scoring and reporting. Therefore, a smoke-test ordering is not equivalent to a full 60-policy planner search.

### 8.4 Useful options

| Argument | Default | Meaning |
|---|---|---|
| `--out-dir` | `pbae_optic_B1_results` | Output directory. |
| `--runtime-ids` | all | Comma-separated subset such as `C1,C2`. |
| `--policy-ids` | all | Comma-separated policy subset for a planner smoke test. |
| `--optic-command` | `optic-clp` | OPTIC executable or command prefix. Do not add `-N`. |
| `--planner-timeout-seconds` | `120` | Per-policy planner timeout. Complete plans emitted before timeout are retained. |
| `--experiment-timeout-seconds` | `7200` | Timeout for one experiment-runner process. |
| `--runs-per-state` | `1` | Pilot measurements per architecture state. |
| `--rate-scale` | `fraction` | Whether returned QA/failure rates are fractions or percentages. |
| `--latency-scale` | `150` | Normalization scale for latency degradation. |
| `--qa-scale` | `10` | Normalization scale for QA degradation in pp. |
| `--failure-scale` | `2` | Normalization scale for failure degradation in pp. |
| `--w-l`, `--w-qa`, `--w-f` | `1/3` each | Weights within the quality penalty `Q(X)`. |
| `--w-coverage` | `0.5` | Weight on `1 - mean_final_coverage` in the PBAE scalar score. |
| `--w-path` | `0.5` | Weight on mean cumulative path exposure in the PBAE scalar score. |
| `--fresh` | off | Delete previous result, measurement cache, planner log, and generated PDDL before running. |
| `--rerun-completed` | off | Recompute runtimes already present in the output JSON. |
| `--keep-pddl` | off | Retain every runtime/policy PDDL domain and runtime problem for inspection. |
| `--deploy-script` | `./deploy-local.sh` | Deployment script. |
| `--shutdown-script` | `./shutdown-local.sh` | Shutdown script. |
| `--runner-module` | `refactored_architecture.google_ms.exp_runner_auto` | Python module invoked with `python -m`. |
| `--experiment-cwd` | `../..` | Working directory for the experiment runner. |
| `--target` | `checkout_service` | Target argument passed to the experiment runner. |
| `--migration-order-label` | `Ranked` | Migration-order label passed to the experiment runner. |

The quality weights and PBAE scalarization weights are normalized to sum to one during argument parsing. At least one weight in each group must be positive.

---

## 9. Output files and JSON schema

For the default output directory, the runner writes:

| File | Purpose |
|---|---|
| `pbae_optic_B1_orderings.json` | Main result: one selected ordering per completed runtime, including metadata and policy-level replay. |
| `evaluations.jsonl` | Cached raw measurements keyed by runtime and architecture state; used to resume incomplete runs. |
| `planner_runs.jsonl` | One record per runtime/policy planner execution, including timeout/return code and parsed candidate sequences. |
| `pddl/domain_current.pddl` | Most recently generated policy-grounded domain when `--keep-pddl` is not enabled. |
| `pddl/problem_current.pddl` | Most recently generated runtime problem when `--keep-pddl` is not enabled. |
| `pddl/domain_<runtime>_<policy>.pddl` | Per-policy domain retained with `--keep-pddl`. |
| `pddl/problem_<runtime>.pddl` | Per-runtime problem retained with `--keep-pddl`. |

The main JSON has a `meta` object and a `runtimes` object keyed by C1–C8. Each runtime entry contains:

- `runtime`: model, temperature, and concurrency;
- `baseline_medians`: baseline raw metrics;
- `search`: planner and candidate-pool statistics, selection weights and source policy IDs, plus per-policy planner results;
- `n_best_orderings`: always `1` for a completed runtime;
- `best_ordering`: the selected sequence, objective values, scalar score, source policy IDs, and full 60-policy trajectory replay;
- `sequence_service_ids` and `sequence_service_names`: convenience fields for downstream loaders.

The `best_ordering` includes `sequence_indices`, `sequence_service_ids`, `sequence_service_names`, `ordering_signature`, `objectives`, mean/minimum/maximum coverage and path-cost summaries, `pbae_selection_score`, `source_policy_ids`, and `per_policy`. Each per-policy record includes the final state, accepted/rejected counts, final coverage, mean committed path cost, and one decision record per service.

### Compact ordering extraction

For a downstream runner that only needs the sequence, the two convenience arrays can be read directly from each runtime entry:

```python
import json

with open("pbae_optic_B1_orderings.json", encoding="utf-8") as f:
    data = json.load(f)

for runtime_id, runtime_data in data["runtimes"].items():
    order_ids = runtime_data["sequence_service_ids"]
    order_names = runtime_data["sequence_service_names"]
    print(runtime_id, order_ids, order_names)
```

---

## 10. Caching, resumption, and cleanup

- Raw architecture measurements are cached in `evaluations.jsonl` under `(runtime, state)`.
- Existing cached runs are reused. If the number of cached runs is below `--runs-per-state`, the runner collects the missing runs.
- Completed runtime results already present in the output JSON are skipped unless `--rerun-completed` is set.
- `--fresh` clears the previous output JSON, measurement cache, planner log, and generated PDDL files in the output directory.
- After each runtime, the runner attempts to shut down the last deployed architecture, including when a runtime fails during planning or scoring.
- JSON writes use a temporary file followed by replacement to reduce the chance of a partially written result.

For reproducible experiments, use a separate output directory for different measurement settings (for example, different `--runs-per-state`, rate scale, cost scales, or weights). A cache should not be reused across incompatible experimental configurations.

---

## 11. Interpretation and limitations

1. **Pilot estimates:** The PDDL gate decisions are built from the pilot medians/point estimates. They may differ from the main pipeline's final multi-run statistical admission result.
2. **Candidate-pool optimality:** The selected ordering is the best aggregate-scoring candidate among complete plans parsed from the OPTIC runs. It is not a mathematical guarantee of global optimality over all `9!` permutations.
3. **Anytime planning and timeouts:** OPTIC is invoked without `-N` so it can continue cost improvement. If it times out but its output contains one or more complete, valid plans, those plans are retained. If no complete gate-consistent plan can be parsed for a policy, the runner raises an error rather than silently inventing a plan.
4. **Scalarization:** The two SBESO quantities are retained, but selection requires a single PBAE metric. The default 0.5/0.5 weights encode the trade-off between coverage and path exposure; changing them can change the selected sequence.
5. **Measurement cost:** Every one of the 512 architecture states is measured per runtime. At the default eight runtimes, this is up to 4,096 runtime/state combinations, with `--runs-per-state` independent experiments per state (some can be served from cache).
6. **No reuse of main-run statistical outcomes:** The pilot's policy decisions are for ordering discovery only. After the best order is frozen, run the main pipeline under the final acceptance procedure for all 60 policies.

---

## 12. Troubleshooting

**`Could not find OPTIC executable`**  
Install/build OPTIC-CLP and make `optic-clp` available on `PATH`, or pass its full path with `--optic-command /path/to/optic-clp`.

**`OPTIC produced no complete, gate-consistent plan`**  
Inspect the matching runtime/policy output in the terminal and `planner_runs.jsonl`. Confirm that the generated PDDL is accepted by the installed OPTIC build, that the planner has enough time, and that the experiment-runner measurements are finite and complete. Use `--keep-pddl` to inspect domain and problem files.

**Experiment runner exits non-zero or reports missing metrics**  
Verify `--runner-module`, `--experiment-cwd`, and the positional argument contract. Confirm that the returned JSON contains p95 latency, QA inconsistency rate, and failure rate using one of the metric names accepted by `payload_metrics`.

**Rate units appear implausible**  
Check whether QA and failure rates are fractions or percentages and set `--rate-scale` accordingly. Latency inflation and rate differences are stored as percent and percentage points respectively.

**A runtime is skipped**  
The runner skips runtime IDs already present in the output JSON unless `--rerun-completed` is specified. Use `--fresh` only when you intend to delete the previous results and measurement cache.

---

## 13. Recommended pilot-to-main workflow

1. Run a small smoke test (`--runtime-ids C1 --policy-ids L90_QA100`) to validate the deployment, experiment runner, PDDL writer, OPTIC executable, and plan parser.
2. Run the full PBAE pilot for C1–C8 with all 60 policy-specific planning problems.
3. Inspect `search` statistics, `source_policy_ids`, selected scores, and candidate plan logs. Retain PDDL with `--keep-pddl` when auditing planner behavior.
4. Freeze the `sequence_service_ids` selected for each runtime.
5. Feed those fixed runtime-specific sequences to the existing B1 main runner and execute all 60 policies with the main pipeline's final statistical acceptance predicates and intended replication count.
6. Use the main runner's `runs.csv` and `steps.csv`—not the pilot's point-estimate replay—as the source for the final predecessor-state, marginal-cost, and admission analyses.
