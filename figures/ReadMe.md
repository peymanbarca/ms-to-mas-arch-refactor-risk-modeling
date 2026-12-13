# Analyze marginal costs, tradeoff points (admission flips), state dependency (RQ1 and RQ2)


- B1 (Google online boutique)
```bash

# 1.Complexity-ranked CRI order (CRI)
## Execute under the same 60 policies, using the full 30-run statistical evaluation.


# Analyze execution results and trajectories for RQ1 and RQ2
#(calculate marginal-cost state dependency, admission flips, and tradeoff-point classifications)
cd marginal_cost_state_dependency_tradeoff_points_analysis/B1/cri_ordering

python3 tables_analysis.py --runs ../../../deploy_orchestration/google_ms/cri_policy_grid_results_30rep/runs.csv --steps ../../../deploy_orchestration/google_ms/cri_policy_grid_results_30rep/steps.csv --out tables_out --benchmark B1


# 2. Gated-Random-based order (GRO)
## Execute under the same 60 policies, using the full 30-run statistical evaluation.

# Analyze execution results and trajectories for RQ1 and RQ2
#(calculate marginal-cost state dependency, admission flips, and tradeoff-point classifications)
cd marginal_cost_state_dependency_tradeoff_points_analysis/B1/random_ordering

python3 tables_analysis.py --runs ../../../deploy_orchestration/google_ms/random_order_grid_results_30rep/runs.csv --steps ../../../deploy_orchestration/google_ms/random_order_grid_results_30rep/steps.csv --out tables_out --benchmark B1



# 3. Constraint-aware planning-based order (PBAE)

## 3.1 Pilot PBAE search to find optimized ordering
## 3.2. Freeze the orderings and execute every frozen ordering under the same 60 policies, using the full 30-run statistical evaluation.
## 3.3. Analyze execution results and trajectories for RQ1 and RQ2


# 4. Search-based optimization-based NSGA-ii ordering (SBESO)

## 4.1 Pilot SBESO search to find optimized ordering
## 4.2. Freeze the orderings and execute every frozen ordering under the same 60 policies, using the full 30-run statistical evaluation.
## 4.3. Analyze execution results and trajectories for RQ1 and RQ2


```

- B2 (RetailBen)
```bash

# 1.Complexity-ranked CRI order (CRI)

cd marginal_cost_state_dependency_tradeoff_points_analysis/B2/cri_ordering

python3 tables_analysis.py --runs ../../../deploy_orchestration/retailben/cri_policy_grid_results_30rep/runs.csv --steps ../../../deploy_orchestration/retailben/cri_policy_grid_results_30rep/steps.csv --out tables_out --benchmark B2

# 2. Gated-Random-based order (GRO)
cd marginal_cost_state_dependency_tradeoff_points_analysis/B2/random_ordering

python3 tables_analysis.py --runs ../../../deploy_orchestration/retailben/random_order_grid_results_30rep/runs.csv --steps ../../../deploy_orchestration/retailben/random_order_grid_results_30rep/steps.csv --out tables_out --benchmark B1

# 3. Constraint-aware planning-based order (PBAE)


# 4. Search-based optimization-based NSGA-ii ordering (SBESO)


```

- B3 (DSB Social)
```bash
```


### Plot marginal cost and its state dependency across all benchmarks

```bash

# Complexity-ranked CRI order
python3 plot_marginal_cost_states.py --csv marginal_cost_state_dependency_tradeoff_points_analysis/B1/cri_ordering/tables_out/table_VI.csv marginal_cost_state_dependency_tradeoff_points_analysis/B2/cri_ordering/tables_out/table_VI.csv --labels B1 B2 --out generated_figs

# Random-based order
python3 plot_marginal_cost_states.py --csv marginal_cost_state_dependency_tradeoff_points_analysis/B1/random_ordering/tables_out/table_VI.csv marginal_cost_state_dependency_tradeoff_points_analysis/B2/random_ordering/tables_out/table_VI.csv --labels B1_random B2_random --out generated_figs

```


--------------------------------------------------------

# Run Optimization Scripts

## Pareto analysis

- Exact Pareto filtering and obtain Pareto frontier
```bash

python3 architecture_opt_pareto_filter.py --input raw_results/agentification_strategy_arch_pool_tradeoffs_experiment_data.json

```

- Exact Pareto filtering and obtain and plot Pareto frontier
```bash

python3 architecture_opt_pareto_filter_plot.py --input raw_results/agentification_strategy_arch_pool_tradeoffs_experiment_data.json

```

- Calculate comparisons of strategies contribution to the Pareto frontier
  
```bash

cd pareto_output && python3 calculate_agentification_strategies_metrics.py --raw ../raw_results/agentification_strategy_arch_pool_tradeoffs_experiment_data.json --pareto pareto_fronts.json --outdir table_iii_output

```

## Alternative optimization analysis

- Obtain results of alternative optimization methods 
  
```bash

python3 architecture_opt_alternative.py \
    --raw raw_results/agentification_strategy_arch_pool_tradeoffs_experiment_data.json \
    --pareto pareto_output/pareto_fronts.json \
    --outdir alternative_optimization_output \
    --weight-step 0.1 \
    --delta-l 1.0 \
    --delta-qa 0.1 \
    --slo-epsilon 2.0 \
    --ignore-slo-constraint

```

- Calculate comparisons of alternative optimization with the Pareto frontier
  
```bash

cd alternative_optimization_output && python3 calculate_alternative_opt_metrics.py \
    --raw ../raw_results/agentification_strategy_arch_pool_tradeoffs_experiment_data.json \
    --pareto ../pareto_output/pareto_fronts.json \
    --lex lexicographic_selections.csv \
    --weighted weighted_sum_selections.csv \
    --outdir table_iv_output

```


## Direct search-based Pareto analysis (NSGA-III)


### Run NSGA-III algorithm to obtain direct search-based optimized architectures


### Analyze and plot NSGA-III direct search-based optimized architectures

-B1

```bash

cd direct_search_pareto_output/b1 &&  python3 compare_direct_vs_original_b1.py ../../pareto_output/pareto_fronts.json ../../../deploy_orchestration/google_ms/direct_optimization_results/direct_nsga3_B1_architectures.json


cd direct_search_pareto_output/b1 &&  python3 plot_direct_pareto_b1.py ../../../deploy_orchestration/google_ms/direct_optimization_results/direct_nsga3_B1_architectures.json

```

-B2

```bash

cd direct_search_pareto_output/b2 &&  python3 compare_direct_vs_original_b2.py ../../pareto_output/pareto_fronts.json ../../../deploy_orchestration/retailben/direct_optimization_results/direct_nsga3_B2_architectures.json


cd direct_search_pareto_output/b2 &&  python3 plot_direct_pareto_b2.py ../../../deploy_orchestration/retailben/direct_optimization_results/direct_nsga3_B2_architectures.json

```

-B3

```bash

cd direct_search_pareto_output/b3 &&  python3 compare_direct_vs_original_b3.py ../../pareto_output/pareto_fronts.json ../../../deploy_orchestration/dsb_social/direct_optimization_results/direct_nsga3_B3_architectures.json


cd direct_search_pareto_output/b3 &&  python3 plot_direct_pareto_b3.py ../../../deploy_orchestration/dsb_social/direct_optimization_results/direct_nsga3_B3_architectures.json

```

Plot multiple benchmarks direct optimization results

```bash

    python3 plot_direct_pareto_multi.py \
        ../deploy_orchestration/google_ms/direct_optimization_results/direct_nsga3_B1_architectures.json \
        ../deploy_orchestration/retailben/direct_optimization_results/direct_nsga3_B2_architectures.json \
        ../deploy_orchestration/dsb_social/direct_optimization_results/direct_nsga3_B3_architectures.json \
        --out-prefix generated_figs/direct_pareto_multi --dpi 300

````

