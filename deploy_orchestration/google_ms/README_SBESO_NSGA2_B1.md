# SBESO Pilot Runner for B1 (Google Online Boutique)

## 1. Purpose

`sbseo_nsga2_pilot_run.py` implements the **Search-Based Evolution Sequence Optimization (SBESO)** pilot for Benchmark 1 (Google Online Boutique) using a permutation-based **NSGA-II** search.

The purpose of the pilot is to discover promising service-agentification sequences separately for each runtime condition. The resulting sequences are frozen and replayed by the existing B1 execution pipeline under the same 60 acceptance policies used for CRI and GRO.

SBESO is a multi-objective sequence optimizer. Consequently, its output for a runtime is an **approximate Pareto set of non-dominated orderings**, not necessarily one unique best ordering. Each ordering represents a different trade-off between final agentification coverage and cumulative quality exposure.

The runner evaluates candidate service subsets using the live deployment and experiment-runner pipeline. It does not synthesize architecture measurements.

## 2. B1 service model

The search chromosome is a permutation of all nine B1 services:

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

A chromosome contains each service exactly once. Therefore, the ordering search space contains

\[
9! = 362{,}880
\]

possible permutations.

The deployment helper constructs an architecture state from the accepted service IDs: an accepted service is represented by its agent endpoint, while a service not yet accepted remains on its microservice endpoint.

## 3. Runtime conditions

The search is performed independently under all eight B1 runtime conditions:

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

Each runtime has its own baseline measurements, architecture-state cache, NSGA-II runs, and Pareto archive. Results are written in canonical C1–C8 order.

## 4. The 60 acceptance policies

Each ordering is evaluated over a fixed grid of 60 policies. Every policy has:

- Latency inflation threshold \(\epsilon_L\): 40%, 50%, ..., 150% (12 values).
- Minimum QA quality score \(\tau_{QA}\): 90, 92.5, 95, 97.5, or 100 (5 values).
- Failure-rate increase threshold \(\epsilon_{SLO}\): fixed at 2 percentage points.

The policy set is the Cartesian product of the 12 latency thresholds and five QA thresholds:

\[
|\Theta|=12\times5=60.
\]

### 4.1 Pilot admission predicates

For a candidate architecture state, the pilot computes the baseline-relative metrics:

\[
 dL = 100\frac{p95_{candidate}-p95_{baseline}}{p95_{baseline}},
\]

\[
 dQA = QA_{candidate,pp}-QA_{baseline,pp}, \qquad
 dF = F_{candidate,pp}-F_{baseline,pp}.
\]

Here, `dL` is expressed in percent and `dQA` and `dF` in percentage points. The QA admission score is computed from the candidate's **absolute** QA inconsistency rate:

\[
 QA_{score}=100-QA_{candidate,pp}.
\]

The pilot admits a candidate when all three predicates hold:

\[
 dL\leq\epsilon_L,
 \qquad QA_{score}\geq\tau_{QA},
 \qquad dF<\epsilon_{SLO}.
\]

The latency and QA limits are inclusive; the failure predicate is strict (`<`) in this B1 SBESO pilot implementation.

The pilot uses point estimates derived from the configured number of repetitions (three runs per architecture state by default). These are **not** the final distribution-free confidence-interval admission decisions used by the full evaluation pipeline. The frozen SBESO orderings must be replayed using the main runner's final statistical predicates.

## 5. Architecture-state measurement and caching

An architecture state is identified by the set of agentified service IDs. Since the order in which a state was reached does not change the set of deployed services, the pilot caches measurements by `(runtime, canonical_state)`.

For each runtime, the runner:

1. Deploys and measures the all-microservice baseline (`state = empty`).
2. Deploys each previously unseen candidate architecture state as it is requested by ordering replay.
3. Invokes the configured B1 experiment runner for the requested number of repetitions.
4. Parses p95 latency, QA inconsistency rate, and failure rate from its JSON output.
5. Computes medians and baseline-relative deltas.
6. Saves raw measurements to `evaluations.jsonl` so repeated states are not measured unnecessarily and interrupted work can resume.

The deployment interface is the configured `deploy-local.sh` and `shutdown-local.sh` script pair. Experiment execution uses the Python module provided by `--runner-module` and the positional argument contract retained from the existing B1 experiment runner.

## 6. SBESO objectives

Every candidate ordering is replayed sequentially under all 60 policies. SBESO optimizes two objectives.

### Objective 1: maximize mean final agentification coverage

For policy \(\theta\), let \(X_N^\theta\) be the final committed architecture after the nine service decisions. Its agentification coverage is

\[
 C_{Ag}(X_N^\theta)=\frac{|X_N^\theta|}{9}.
\]

The sequence-level objective is the mean over all 60 policies:

\[
 f_1(\pi) = -\frac{1}{60}\sum_{\theta\in\Theta}C_{Ag}(X_N^\theta),
\]

which is minimized by NSGA-II; equivalently, SBESO maximizes mean final coverage.

### Objective 2: minimize mean cumulative quality exposure

The committed-state quality penalty is a weighted normalized sum of the three degradation metrics:

\[
 Q(X)=w_L\frac{dL(X)}{S_L}
      +w_{QA}\frac{dQA(X)}{S_{QA}}
      +w_F\frac{dF(X)}{S_F}.
\]

The default normalization scales are:

- \(S_L=150\) percentage points of latency inflation,
- \(S_{QA}=10\) QA percentage points,
- \(S_F=2\) failure percentage points.

The default weights are equal:

\[
 w_L=w_{QA}=w_F=\frac{1}{3}.
\]

For policy \(\theta\), let \(X_t^\theta\) be the **committed** architecture after decision \(t\). The normalized path exposure is

\[
 J_{path}(\pi,\theta)=\frac{1}{9}\sum_{t=1}^{9}Q(X_t^\theta).
\]

The sequence-level second objective is

\[
 f_2(\pi)=\frac{1}{60}\sum_{\theta\in\Theta}J_{path}(\pi,\theta),
\]

which NSGA-II minimizes.

### 6.1 How a rejection contributes to path exposure

At each step, the next service is added to the currently committed set to form a candidate state. The candidate is measured and tested against the current policy.

- **Accepted:** the candidate becomes the new committed architecture.
- **Rejected:** the candidate is not committed; the architecture remains at its predecessor state.

The path cost for that step is calculated from the committed architecture after the decision. Thus, after a rejection, the predecessor state's quality penalty is counted again for that step. The rejected candidate is measured for the gate but is **not** charged as a committed trajectory state.

For a given ordering, this replay produces 60 final coverages and 60 normalized path costs. Their means define the two sequence objectives.

## 7. NSGA-II sequence search

### 7.1 Chromosome representation

Each individual is a permutation of the nine service indices. The algorithm preserves permutation validity throughout crossover and mutation; each offspring still contains every service exactly once.

### 7.2 Initialization and independent seeds

The runner performs multiple independent NSGA-II runs. Defaults are:

- Population size: 20 unique permutations per seed.
- Generations: 10 offspring generations per seed.
- Independent seeds: 3, beginning at seed 1.

The evaluated-ordering dictionary is shared across seeds for a runtime. If a permutation has already been evaluated in an earlier seed, its replay results are reused rather than recomputed.

### 7.3 Parent selection and variation

The implementation includes the standard NSGA-II mechanisms directly; it does not require `pymoo`:

1. **Fast non-dominated sorting** ranks the population by the two sequence objectives.
2. **Crowding distance** estimates diversity within each Pareto front.
3. **Binary tournament selection** compares rank first, then crowding distance.
4. **Ordered crossover (OX)** exchanges a segment between two parent permutations and fills remaining positions in the other parent's relative order.
5. **Swap/insertion mutation** randomly swaps two service positions or removes one service and reinserts it at another position.
6. **Elitist environmental selection** ranks the combined parent and offspring population, keeps complete best fronts, and uses crowding distance to truncate the last front when necessary.

Default crossover probability is 0.9. Default mutation probability is 0.2 per offspring.

### 7.4 Evaluation and Pareto archive construction

Each newly encountered permutation is replayed once across all 60 policies. Its objective values are stored as

\[
\big(f_1(\pi),f_2(\pi)\big).
\]

After all seed runs complete, the runner performs non-dominated sorting over **all unique permutations evaluated across all seeds and generations**, rather than only the final population of the last seed. The first front is returned as the approximate Pareto archive.

A sequence is non-dominated if no other evaluated sequence has at least as good a value on both objectives and a strictly better value on at least one objective. The archive is sorted for presentation by descending mean final coverage, then ascending mean cumulative quality exposure.

The result is an approximation over the evaluated permutations, not a proof of global optimality over all 362,880 possible orderings.

## 8. Main execution procedure

For each selected runtime condition, the main procedure is:

1. Load existing cached state measurements and any previously completed runtime results.
2. Initialize the runtime-specific evaluator.
3. Measure the all-microservice baseline (or reuse its cached repetitions).
4. Run the configured number of independent NSGA-II seeds.
5. For each initial or offspring permutation not yet evaluated:
   - replay the sequence over all 60 policies;
   - measure each missing candidate architecture state;
   - cache measurements;
   - calculate mean coverage and mean cumulative quality exposure.
6. Update NSGA-II populations using rank and crowding-distance selection.
7. Compute the first non-dominated front over all unique evaluated sequences.
8. Write the runtime baseline, search statistics, and Pareto ordering records to JSON.
9. Shut down the last deployed architecture, even when a runtime's search raises an exception.

A runtime can be selected independently using `--runtime-ids`. Completed runtime results are skipped unless `--rerun-completed` is supplied.

## 9. Function reference

| Function / component | Responsibility |
|---|---|
| `state_key` | Converts a service-ID set to a stable canonical cache key. |
| `config_for_state` | Splits B1 endpoints into microservices and agents for deployment. |
| `deploy`, `shutdown` | Invoke the deployment and cleanup scripts for an architecture state. |
| `parse_payload` | Extracts the experiment runner's JSON object from stdout, including when other text surrounds it. |
| `payload_metrics` | Extracts p95 latency, QA inconsistency rate, and failure rate. |
| `as_pp`, `as_runner_rate`, `deltas` | Convert rate units and calculate baseline-relative degradations. |
| `median_raw`, `median_delta` | Aggregate repeated measurements using medians. |
| `run_experiment` | Calls the B1 experiment-runner module using the existing positional interface. |
| `Evaluator._runs` | Deploys and measures a state only when its cached repetitions are insufficient. |
| `Evaluator.measure_baseline` | Measures the all-microservice baseline for a runtime. |
| `Evaluator.record` | Returns cached or newly measured metrics for an architecture state. |
| `load_cache` | Loads per-runtime/per-state raw observations from `evaluations.jsonl`. |
| `pilot_admitted` | Applies the pilot's latency, absolute-QA-score, and failure predicates. |
| `quality_penalty` | Calculates the weighted normalized committed-state quality cost. |
| `evaluate_ordering` | Replays one permutation across the complete 60-policy grid and calculates its two objectives. |
| `dominates_obj`, `fast_non_dominated_sort` | Compute Pareto dominance and non-dominated fronts. |
| `crowding_distance`, `ranks_and_crowding` | Estimate within-front diversity and return rank/distance maps. |
| `tournament` | Selects a parent by rank, then crowding distance. |
| `ordered_crossover` | Produces valid permutation offspring using OX. |
| `mutate_permutation` | Applies swap or insertion mutation. |
| `environmental_selection` | Performs elitist parent-plus-offspring population selection. |
| `create_offspring` | Builds the next generation using tournament, crossover, and mutation. |
| `sequence_pareto_front` | Extracts the first non-dominated front from all evaluated sequences. |
| `run_nsga2` | Executes independent seeds and constructs the approximate runtime Pareto archive. |
| `atomic_write_json` | Writes result JSON through a temporary file and atomic replacement. |
| `run` | Orchestrates runtime selection, baseline measurement, search, output, resume, and cleanup. |
| `parse_args` | Defines and validates command-line options. |

## 10. Running the pilot

### 10.1 Requirements

- Python 3.10+ (the script uses modern type annotations).
- NumPy.
- Access to the B1 microservice/agent deployment environment.
- The B1 deploy and shutdown scripts.
- The B1 experiment-runner Python module and its dependencies.

The NSGA-II operators, ranking, and crowding-distance calculations are implemented in the script, so `pymoo` is not required.

Install the explicit Python dependency if needed:

```bash
pip install numpy
```

### 10.2 Full eight-runtime search

```bash
python sbseo_nsga2_b1.py \
    --runner-module refactored_architecture.google_ms.exp_runner_auto \
    --experiment-cwd ../.. \
    --out-dir sbeso_nsga2_B1_results
```

The defaults run C1–C8, with population size 20, 10 generations, 3 seeds, and 3 measurement repetitions per architecture state.

### 10.3 One-runtime smoke test

```bash
python sbseo_nsga2_b1.py \
    --runtime-ids C1 \
    --pop-size 4 \
    --n-gen 1 \
    --n-seeds 1 \
    --runs-per-state 1 \
    --runner-module refactored_architecture.google_ms.exp_runner_auto \
    --experiment-cwd ../.. \
    --out-dir sbeso_nsga2_B1_smoke
```

A small smoke-test configuration checks the execution path but is not a recommended research search budget.

### 10.4 Useful options

| Option | Default | Description |
|---|---:|---|
| `--out-dir` | `sbeso_nsga2_b1_results` | Directory for the JSON archive and measurement cache. |
| `--runtime-ids` | all | Comma-separated runtime subset, e.g. `C1,C2`. |
| `--pop-size` | 20 | Population size per independent seed (minimum 4). |
| `--n-gen` | 10 | Number of offspring generations per seed. |
| `--n-seeds` | 3 | Number of independent evolutionary runs. |
| `--seed` | 1 | First seed; later seeds are consecutive. |
| `--crossover-prob` | 0.9 | Probability of ordered crossover. |
| `--mutation-prob` | 0.2 | Probability of applying swap/insertion mutation to an offspring. |
| `--runs-per-state` | 3 | Pilot measurement repetitions for each architecture state. |
| `--slo-pp` | 2.0 | Failure-rate increase limit in percentage points. |
| `--rate-scale` | `fraction` | Whether the experiment runner returns QA/failure rates as fractions or percentages. |
| `--latency-scale` | 150.0 | Normalization scale for latency inflation in path cost. |
| `--qa-scale` | 10.0 | Normalization scale for QA degradation in percentage points. |
| `--failure-scale` | 2.0 | Normalization scale for failure degradation in percentage points. |
| `--w-l`, `--w-qa`, `--w-f` | each 1/3 | Quality-cost weights; normalized to sum to one. |
| `--fresh` | off | Deletes the existing JSON output and measurement cache before running. |
| `--rerun-completed` | off | Recomputes runtimes already present in the output JSON. |
| `--deploy-script` | `./deploy-local.sh` | Deployment helper path. |
| `--shutdown-script` | `./shutdown-local.sh` | Shutdown helper path. |
| `--runner-module` | `refactored_architecture.google_ms.exp_runner_auto` | B1 experiment-runner module invoked with `python -m`. |
| `--experiment-cwd` | `../..` | Working directory for the experiment-runner process. |
| `--target` | `checkout_service` | Target argument forwarded to the experiment runner. |
| `--migration-order-label` | `Ranked` | Migration-order label forwarded to the experiment runner. |
| `--timeout-seconds` | 7200 | Timeout for one experiment-runner invocation. |

## 11. Output files and JSON structure

The output directory contains:

- `sbeso_nsga2_B1_orderings.json`: runtime-specific Pareto orderings, search statistics, baselines, and policy-level replay summaries.
- `evaluations.jsonl`: raw per-run observations indexed by runtime and architecture state.

The JSON has a top-level `meta` object and a `runtimes` object keyed by C1–C8. Each runtime entry contains:

- `runtime`: model, temperature, and concurrency settings;
- `baseline_medians`: baseline p95 latency, QA inconsistency rate, and failure rate;
- `search`: NSGA-II configuration and search statistics;
- `n_pareto_orderings`: number of returned non-dominated sequences;
- `pareto_orderings`: the actual sequence records.

Each `pareto_orderings` record includes:

- `sequence_indices`, `sequence_service_ids`, `sequence_service_names`;
- `objectives`: negative mean final coverage and mean cumulative quality exposure;
- `mean_final_coverage` and `mean_final_agentified_services`;
- min/max final coverage and min/max policy path cost;
- `per_policy`: the full 60-policy replay, including final state, accepted/rejected counts, path cost, and nine per-step decision records;
- `pareto_order_index`, `ordering_signature`, and human-readable `search_objectives`.

Example of the runtime-level structure:

```json
{
  "meta": {
    "benchmark": "B1 (Google Online Boutique)",
    "method": "SBESO",
    "algorithm": "NSGA-II"
  },
  "runtimes": {
    "C1": {
      "runtime": {
        "runtime": "C1",
        "model": "llama3.2:3b",
        "temperature": 0.0,
        "concurrency": 20
      },
      "baseline_medians": {},
      "search": {},
      "n_pareto_orderings": 0,
      "pareto_orderings": []
    }
  }
}
```

The empty values above are placeholders to illustrate the schema only.

## 12. Choosing and freezing orderings for the main pipeline

For each runtime, use the `sequence_service_ids` from each record in `pareto_orderings`. The archive may contain more than one ordering because NSGA-II preserves non-dominated trade-offs between coverage and path cost.

The first record is sorted by highest mean final coverage and then lowest cumulative quality exposure, but this is only a presentation order. **It is not a separately optimized single-objective winner.** If the main pipeline needs every SBESO Pareto ordering, replay every sequence in the archive. If it requires exactly one sequence per runtime, define and report a separate selection rule (for example, minimum weighted objective or a coverage-first lexicographic rule) and apply it consistently; do not interpret the first archive entry as a unique optimum without that rule.

After freezing the orderings, run the main B1 policy-grid runner with its full evaluation repetitions and statistical predicates. The pilot's point-estimate decisions are used only to score candidate sequences during optimization; the final pipeline should independently decide admission for every candidate state.

## 13. Interpretation and limitations

1. **Approximate search:** The returned front is non-dominated among unique permutations evaluated by the configured NSGA-II runs. It does not establish global optimality over all 362,880 orderings.
2. **Pilot measurements:** The default is three runs per architecture state. Increasing `--runs-per-state` improves pilot estimates but also increases execution cost.
3. **Point-estimate gates:** Pilot admission uses medians and does not replace the main runner's final statistical predicates or 30-run evaluation protocol.
4. **Runtime dependence:** The Pareto archive is generated independently for each runtime. Do not reuse one runtime's orderings as if they were optimized for another runtime.
5. **Cache scope:** Architecture-state measurements are cached per runtime and state. A cached measurement is reusable across orderings under the same runtime because it describes the same architecture state.
6. **Quality-cost interpretation:** The path objective charges the committed state after every service decision. A rejected service therefore repeats the predecessor state's exposure for that step; it does not charge the rejected candidate as committed.
7. **Synthetic fixtures:** Any sample JSON generated for runner-integration tests is synthetic unless produced by executing this pilot runner against the live deployment and experiment runner. Such fixtures must not be reported as experimental SBESO results.

## 14. Suggested workflow

1. Run a one-runtime smoke test and verify deployment, metric extraction, and cache writes.
2. Run the full pilot for C1–C8 with the chosen population, generation, seed, and measurement-repetition settings.
3. Inspect `search.n_unique_orderings_evaluated`, `search.n_pareto_orderings`, and each Pareto sequence's coverage/path-cost values.
4. Freeze either the full per-runtime Pareto set or a single sequence selected through an explicitly documented downstream rule.
5. Feed the frozen sequence(s) into the existing B1 main runner and evaluate them under the final 60-policy procedure.
6. Preserve the pilot JSON and `evaluations.jsonl` alongside the main-run results for provenance and reproducibility.
