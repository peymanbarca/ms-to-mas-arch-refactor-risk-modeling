#!/usr/bin/env python3
"""Pilot SBESO sequence search for B2 (RetailBen) using NSGA-II.

This adapts the uploaded Direct-NSGA-III B2 runner, preserving its:
  * B2 RetailBen service/agent endpoint definitions and runtime matrix;
  * deploy-local.sh / shutdown-local.sh interface;
  * exp_runner_auto positional argument contract and JSON metric parser;
  * baseline-relative metric calculations and per-(runtime, service-subset) cache.

Unlike Direct-NSGA-III, the chromosome is a PERMUTATION of all ten B2
services. Each candidate ordering is replayed under the same 60 acceptance
policies for its runtime condition. The two SBESO objectives are:
  1. maximize mean final agentification coverage over the 60 policies;
  2. minimize mean cumulative quality exposure along the accepted trajectory.

The second objective is the mean area-under-the-trajectory measure:
  J_path = mean_theta [ (1/N) * sum_t Q_rho(X_t) ],
where X_t is the committed architecture after the t-th service decision
(accepted candidate or unchanged predecessor after rejection), and
Q is a weighted normalized sum of dL, dQA and dF. Rejected candidate
architectures are still measured and used for admission, but are not treated
as committed states in the trajectory-exposure objective.

IMPORTANT PILOT SEMANTICS:
  * The search uses pilot medians / point estimates for acceptance decisions.
  * It does NOT replace the final statistical acceptance predicates. Freeze
    the resulting orderings, then replay them with the existing full runner.
  * The returned Pareto set is the approximate non-dominated set of UNIQUE
    permutations evaluated by the NSGA-II runs, not a proof of global
    optimality over all 10! orderings.

Outputs:
  sbeso_nsga2_B2_orderings.json  Runtime-conditioned Pareto orderings,
                                 policy-level trajectory summaries, and stats.
  evaluations.jsonl              Cached raw per-run architecture measurements.

Requires: numpy. The NSGA-II operators and nondominated sorting are implemented
here directly, so pymoo is not required.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# ---------------------------------------------------------------- B2 definition
# The uploaded B2 direct-search runner makes the notification service port explicit
# because the original service-list row was truncated. Supply --notification-port
# to make the deployment endpoints unambiguous.
SERVICE_ROWS = [
    ("s1", "notification_service:8011", "notification_agent:8011", "Notification"),
    ("s2", "pricing_service:8002", "pricing_agent:8002", "Pricing"),
    ("s3", "payment_service:8007", "payment_agent:8007", "Payment"),
    ("s4", "shopping_cart_service:8003", "shopping_cart_agent:8003", "Cart"),
    ("s5", "subscription_service:8010", "subscription_agent:8010", "Subscription"),
    ("s6", "inventory_service:8001", "inventory_agent:8001", "Inventory"),
    ("s7", "product_catalog_service:8008", "product_catalog_agent:8008", "Catalog"),
    ("s8", "procurement_service:8009", "procurement_agent:8009", "Procurement"),
    ("s9", "shipment_service:8006", "shipment_agent:8006", "Shipment"),
    ("s10", "order_service:8000", "order_agent:8000", "Order"),
]
BASE_SERVICE_ROWS = list(SERVICE_ROWS)
SERVICE_IDS = [row[0] for row in SERVICE_ROWS]
SERVICE_NAMES = {row[0]: row[3] for row in SERVICE_ROWS}
ROW_BY_ID = {row[0]: row for row in SERVICE_ROWS}
N_SERVICES = len(SERVICE_IDS)
ALL_PERMUTATIONS = math.factorial(N_SERVICES)
ALL_SERVICES: list[str] = []


def configure_services(notification_port: int | None, include_notification: bool = True) -> None:
    """Configure either the 10-service direct-search scope or the active 9-service scope."""
    global SERVICE_ROWS, SERVICE_IDS, SERVICE_NAMES, ROW_BY_ID, N_SERVICES, ALL_PERMUTATIONS, ALL_SERVICES
    rows = list(BASE_SERVICE_ROWS)
    if include_notification:
        if notification_port is None:
            raise ValueError("notification_port is required when Notification s1 is included")
        rows[0] = (
            "s1", f"notification_service:{notification_port}",
            f"notification_agent:{notification_port}", "Notification"
        )
    else:
        # The older B2 CRI/GRO replay scripts define the active benchmark as s2..s10.
        rows = rows[1:]
    SERVICE_ROWS = rows
    SERVICE_IDS = [row[0] for row in SERVICE_ROWS]
    SERVICE_NAMES = {row[0]: row[3] for row in SERVICE_ROWS}
    ROW_BY_ID = {row[0]: row for row in SERVICE_ROWS}
    N_SERVICES = len(SERVICE_IDS)
    ALL_PERMUTATIONS = math.factorial(N_SERVICES)
    ALL_SERVICES = [row[1] for row in SERVICE_ROWS]


def ranked_services_arg(args: argparse.Namespace) -> list:
    """Return the ranked-service positional argument expected by the B2 runner."""
    if args.ranked_services_json:
        ranked = json.loads(Path(args.ranked_services_json).read_text(encoding="utf-8"))
        if not isinstance(ranked, list):
            raise ValueError("--ranked-services-json must contain a JSON list")
        return ranked
    # The direct B2 runner uses this same neutral placeholder by default. SBESO
    # optimizes the permutation itself; this argument is retained for the runner's
    # positional interface and does not define the SBESO sequence chromosome.
    return [[row[1], 0.0] for row in SERVICE_ROWS]

REQUESTS_PER_EXPERIMENT = 5000
RUNTIMES = [
    {"runtime": "C1", "model": "llama3.2:3b", "temperature": 0.0, "concurrency": 20},
    {"runtime": "C2", "model": "llama3.2:3b", "temperature": 0.0, "concurrency": 100},
    {"runtime": "C3", "model": "llama3.2:3b", "temperature": 0.8, "concurrency": 20},
    {"runtime": "C4", "model": "llama3.2:3b", "temperature": 0.8, "concurrency": 100},
    {"runtime": "C5", "model": "llama3:8b", "temperature": 0.0, "concurrency": 20},
    {"runtime": "C6", "model": "llama3:8b", "temperature": 0.0, "concurrency": 100},
    {"runtime": "C7", "model": "llama3:8b", "temperature": 0.8, "concurrency": 20},
    {"runtime": "C8", "model": "llama3:8b", "temperature": 0.8, "concurrency": 100},
]

PREDICATE_MODE = "Full"
GOVERNANCE_POLICY = "No"
TEMPORAL_PROPAGATION = False

LATENCY_THRESHOLDS = [float(x) for x in range(40, 151, 10)]
QA_THRESHOLDS = [90.0, 92.5, 95.0, 97.5, 100.0]
SLO_FAILURE_PP = 2.0
POLICIES = [
    {"policy_id": f"L{int(eps_l)}_QA{qa:g}", "epsilon_L": eps_l,
     "tau_QA": qa, "epsilon_SLO": SLO_FAILURE_PP}
    for eps_l in LATENCY_THRESHOLDS for qa in QA_THRESHOLDS
]
assert len(POLICIES) == 60


# ------------------------------------------------------------- deployment / runner
def state_key(state: Iterable[str]) -> str:
    state_set = set(state)
    return "+".join(s for s in SERVICE_IDS if s in state_set)


def config_for_state(state: Iterable[str]) -> tuple[list[str], list[str]]:
    state_set = set(state)
    services = [endpoint for sid, endpoint, _, _ in SERVICE_ROWS if sid not in state_set]
    agents = [agent for sid, _, agent, _ in SERVICE_ROWS if sid in state_set]
    return services, agents


def deploy(services: list[str], agents: list[str], runtime: dict, script: str) -> None:
    args = [f"services={','.join(services)}", f"agents={','.join(agents)}",
            f"model={runtime['model']}", f"temperature={runtime['temperature']}"]
    print("\n🚀 Deploying:", args, flush=True)
    subprocess.run([script] + args, check=True)


def shutdown(services: list[str], agents: list[str], runtime: dict, script: str) -> None:
    if not Path(script).exists():
        print(f"⚠️ {script} not found; skipping shutdown.", flush=True)
        return
    args = [f"services={','.join(services)}", f"agents={','.join(agents)}",
            f"model={runtime['model']}", f"temperature={runtime['temperature']}"]
    subprocess.run([script] + args, check=True)


def parse_payload(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                if isinstance(obj, dict):
                    found.append(obj)
            except json.JSONDecodeError:
                continue
    if not found:
        raise ValueError("B2 experiment runner emitted no JSON object. stdout tail:\n" + text[-3000:])
    return found[-1]


def payload_metrics(payload: dict[str, Any]) -> dict[str, float]:
    details = payload.get("details")
    if not isinstance(details, dict):
        result = payload.get("result")
        details = result.get("details") if isinstance(result, dict) else None
    if not isinstance(details, dict):
        details = payload

    def pick(keys: tuple[str, ...], label: str) -> float:
        for key in keys:
            if key in details and details[key] is not None:
                try:
                    value = float(details[key])
                    if math.isfinite(value):
                        return value
                except (TypeError, ValueError):
                    pass
        raise KeyError(f"Missing numeric {label}; available metric keys: {list(details)}")

    return {
        "p95_latency": pick(("p95_latency", "latency_p95", "p95"), "p95_latency"),
        "qa_inconsistency_rate": pick(
            ("qa_inconsistency_rate", "qa_failure_rate", "inconsistency_rate"),
            "qa_inconsistency_rate"),
        "failure_rate": pick(("failure_rate", "slo_failure_rate", "request_failure_rate"),
                              "failure_rate"),
    }


def as_pp(value: float, rate_scale: str) -> float:
    return value * 100.0 if rate_scale == "fraction" else value


def as_runner_rate(pp: float, rate_scale: str) -> float:
    return pp / 100.0 if rate_scale == "fraction" else pp


def deltas(raw: dict[str, float], baseline: dict[str, float], rate_scale: str) -> dict[str, float]:
    if baseline["p95_latency"] <= 0:
        raise ValueError(f"Invalid baseline p95 latency: {baseline['p95_latency']}")
    return {
        "dL": 100.0 * (raw["p95_latency"] - baseline["p95_latency"]) / baseline["p95_latency"],
        "dQA": as_pp(raw["qa_inconsistency_rate"], rate_scale)
               - as_pp(baseline["qa_inconsistency_rate"], rate_scale),
        "dF": as_pp(raw["failure_rate"], rate_scale)
              - as_pp(baseline["failure_rate"], rate_scale),
    }


def median_raw(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(statistics.median(row[key] for row in rows))
            for key in ("p95_latency", "qa_inconsistency_rate", "failure_rate")}


def median_delta(rows: list[dict[str, float]], baseline: dict[str, float],
                 rate_scale: str) -> dict[str, float]:
    delta_rows = [deltas(row, baseline, rate_scale) for row in rows]
    return {key: float(statistics.median(row[key] for row in delta_rows))
            for key in ("dL", "dQA", "dF")}


def run_experiment(*, services: list[str], agents: list[str], runtime: dict,
                   step: int, args: argparse.Namespace) -> dict[str, Any]:
    # Same positional interface as the uploaded Direct-NSGA-III runner.
    # The runner is used only to measure architecture subsets; SBESO applies
    # the 60 acceptance policies in the Python trajectory evaluator below.
    cmd = [
        sys.executable, "-m", args.runner_module,
        args.migration_order_label, PREDICATE_MODE, str(step),
        ",".join(services), ",".join(agents),
        str(1e9), str(as_runner_rate(100.0, args.rate_scale)),
        str(as_runner_rate(args.slo_pp, args.rate_scale)),
        GOVERNANCE_POLICY, args.target, "N/A", str(TEMPORAL_PROPAGATION),
        str(ranked_services_arg(args)), str(runtime["temperature"]), str(runtime["model"]),
        str(runtime["concurrency"]),
    ]
    print(f"🧪 Measuring architecture ({len(agents)} agents)", flush=True)
    proc = subprocess.run(cmd, cwd=args.experiment_cwd, capture_output=True,
                          text=True, check=False, timeout=args.timeout_seconds)
    if proc.returncode != 0:
        raise RuntimeError(
            f"B2 experiment runner exited with code {proc.returncode}.\n"
            f"stdout tail:\n{proc.stdout[-2500:]}\nstderr tail:\n{proc.stderr[-2500:]}")
    if proc.stderr.strip():
        print("⚠️ exp_runner stderr tail:\n" + proc.stderr[-1500:], flush=True)
    payload = parse_payload(proc.stdout)
    payload_metrics(payload)
    return payload


# ---------------------------------------------------------------- live evaluator
class Evaluator:
    """Deploys/measures one runtime's architecture subsets and caches each state."""

    def __init__(self, runtime: dict, args: argparse.Namespace,
                 cache: dict, cache_file):
        self.runtime = runtime
        self.args = args
        self.cache = cache
        self.cache_file = cache_file
        self.baseline: dict[str, float] | None = None
        self.deployed: frozenset[str] | None = None
        self.records: dict[frozenset[str], dict[str, Any]] = {}
        self.new_state_measurements = 0

    def _runs(self, state: frozenset[str]) -> list[dict[str, float]]:
        rid = self.runtime["runtime"]
        key = (rid, state_key(state))
        runs = list(self.cache.get(key, []))
        if len(runs) >= self.args.runs_per_state:
            return runs

        services, agents = config_for_state(state)
        if self.deployed != state:
            deploy(services, agents, self.runtime, self.args.deploy_script)
            self.deployed = state

        while len(runs) < self.args.runs_per_state:
            payload = run_experiment(
                services=services, agents=agents, runtime=self.runtime,
                step=0 if not state else 1, args=self.args)
            runs.append(payload_metrics(payload))

        self.cache[key] = runs
        self.cache_file.write(json.dumps({"runtime": rid, "state": key[1], "runs": runs}) + "\n")
        self.cache_file.flush()
        self.new_state_measurements += 1
        return runs

    def measure_baseline(self) -> dict[str, float]:
        self.baseline = median_raw(self._runs(frozenset()))
        print(f"Baseline medians: p95={self.baseline['p95_latency']:.5f}s, "
              f"QA-rate={self.baseline['qa_inconsistency_rate']}, "
              f"failure-rate={self.baseline['failure_rate']}", flush=True)
        return self.baseline

    def record(self, state: frozenset[str]) -> dict[str, Any]:
        if not state:
            if self.baseline is None:
                raise RuntimeError("measure_baseline() must be called before evaluating states")
            return {
                "state": "", "service_ids": [], "services": [], "n_agentified": 0,
                "coverage": 0.0, "dL": 0.0, "dQA": 0.0, "dF": 0.0,
                "p95_latency": self.baseline["p95_latency"],
                "qa_inconsistency_rate": self.baseline["qa_inconsistency_rate"],
                "failure_rate": self.baseline["failure_rate"],
                "n_runs": len(self.cache.get((self.runtime["runtime"], ""), [])),
            }
        if state in self.records:
            return self.records[state]
        if self.baseline is None:
            raise RuntimeError("measure_baseline() must be called before evaluating states")

        runs = self._runs(state)
        raw = median_raw(runs)
        delta = median_delta(runs, self.baseline, self.args.rate_scale)
        ids = [sid for sid in SERVICE_IDS if sid in state]
        rec = {
            "state": state_key(state), "service_ids": ids,
            "services": [SERVICE_NAMES[sid] for sid in ids],
            "agent_endpoints": [ROW_BY_ID[sid][2] for sid in ids],
            "n_agentified": len(ids), "coverage": len(ids) / N_SERVICES,
            **delta, **raw, "n_runs": len(runs),
        }
        self.records[state] = rec
        print(f"   {rec['state']:<30} C={rec['coverage']:.2f} "
              f"dL={delta['dL']:.2f}% dQA={delta['dQA']:.3f}pp "
              f"dF={delta['dF']:.3f}pp", flush=True)
        return rec

    def deployed_state(self) -> frozenset[str] | None:
        return self.deployed


def load_cache(path: Path) -> dict:
    cache: dict = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cache[(rec["runtime"], rec["state"])] = rec["runs"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid cache record at {path}:{line_number}: {exc}") from exc
    return cache


# ------------------------------------------------------- SBESO gate and objectives
def pilot_admitted(rec: dict[str, Any], policy: dict[str, float], args: argparse.Namespace) -> bool:
    """B2 point-estimate gate, aligned with the current CRI/GRO policy runner.

    The B2 runner admits dF <= epsilon_SLO (not strict <), and the QA
    predicate is equivalently candidate absolute QA inconsistency <= 100-tau_QA.
    The final pipeline must still reapply its full statistical gate.
    """
    qa_score = 100.0 - as_pp(rec["qa_inconsistency_rate"], args.rate_scale)
    return (
        rec["dL"] <= policy["epsilon_L"]
        and qa_score >= policy["tau_QA"]
        and rec["dF"] <= policy["epsilon_SLO"]
    )


def quality_penalty(rec: dict[str, Any], args: argparse.Namespace) -> float:
    """Weighted normalized signed quality cost of a committed architecture state."""
    return (
        args.w_l * (rec["dL"] / args.latency_scale)
        + args.w_qa * (rec["dQA"] / args.qa_scale)
        + args.w_f * (rec["dF"] / args.failure_scale)
    )


def evaluate_ordering(order: tuple[int, ...], evaluator: Evaluator,
                      args: argparse.Namespace) -> dict[str, Any]:
    """Replay one permutation under all 60 policies for this runtime."""
    per_policy: list[dict[str, Any]] = []
    coverage_values: list[float] = []
    path_values: list[float] = []
    accepted_counts: list[int] = []

    order_ids = [SERVICE_IDS[i] for i in order]

    for policy in POLICIES:
        accepted: frozenset[str] = frozenset()
        path_total = 0.0
        decisions: list[dict[str, Any]] = []
        n_accepted = 0
        n_rejected = 0

        for step_index, sid in enumerate(order_ids, start=1):
            candidate = frozenset(set(accepted) | {sid})
            candidate_rec = evaluator.record(candidate)
            admit = pilot_admitted(candidate_rec, policy, args)
            predecessor = accepted
            if admit:
                accepted = candidate
                n_accepted += 1
                decision = "accepted"
            else:
                n_rejected += 1
                decision = "rejected"

            # Integrate committed-state quality after this decision. On rejection,
            # the architecture stays at the predecessor state (rollback).
            committed_rec = evaluator.record(accepted)
            step_penalty = quality_penalty(committed_rec, args)
            path_total += step_penalty
            decisions.append({
                "step": step_index,
                "service_id": sid,
                "predecessor_state": state_key(predecessor),
                "candidate_state": state_key(candidate),
                "decision": decision,
                "committed_state": state_key(accepted),
                "candidate_dL": candidate_rec["dL"],
                "candidate_dQA": candidate_rec["dQA"],
                "candidate_dF": candidate_rec["dF"],
            })

        final_rec = evaluator.record(accepted)
        final_coverage = final_rec["coverage"]
        normalized_path_cost = path_total / N_SERVICES
        coverage_values.append(final_coverage)
        path_values.append(normalized_path_cost)
        accepted_counts.append(n_accepted)
        per_policy.append({
            "policy_id": policy["policy_id"],
            "epsilon_L": policy["epsilon_L"],
            "tau_QA": policy["tau_QA"],
            "epsilon_SLO": policy["epsilon_SLO"],
            "final_state": state_key(accepted),
            "final_service_ids": [s for s in SERVICE_IDS if s in accepted],
            "final_coverage": final_coverage,
            "accepted_count": n_accepted,
            "rejected_count": n_rejected,
            "mean_committed_path_quality_cost": normalized_path_cost,
            "decisions": decisions,
        })

    mean_coverage = float(statistics.mean(coverage_values))
    mean_path_cost = float(statistics.mean(path_values))
    objectives = (-mean_coverage, mean_path_cost)
    return {
        "sequence_indices": list(order),
        "sequence_service_ids": order_ids,
        "sequence_service_names": [SERVICE_NAMES[sid] for sid in order_ids],
        "objectives": {"negative_mean_final_coverage": objectives[0],
                       "mean_cumulative_quality_exposure": objectives[1]},
        "mean_final_coverage": mean_coverage,
        "mean_final_agentified_services": float(statistics.mean(accepted_counts)),
        "mean_cumulative_quality_exposure": mean_path_cost,
        "min_final_coverage": float(min(coverage_values)),
        "max_final_coverage": float(max(coverage_values)),
        "min_policy_path_cost": float(min(path_values)),
        "max_policy_path_cost": float(max(path_values)),
        "per_policy": per_policy,
    }


# ------------------------------------------------------------- NSGA-II operators
def dominates_obj(a: tuple[float, float], b: tuple[float, float], eps: float = 1e-12) -> bool:
    return (a[0] <= b[0] + eps and a[1] <= b[1] + eps
            and (a[0] < b[0] - eps or a[1] < b[1] - eps))


def fast_non_dominated_sort(sequences: list[tuple[int, ...]],
                            evaluations: dict[tuple[int, ...], dict[str, Any]]
                            ) -> list[list[tuple[int, ...]]]:
    """Standard NSGA-II fast non-dominated sorting for a set of unique sequences."""
    unique = list(dict.fromkeys(sequences))
    dominates_set: dict[tuple[int, ...], list[tuple[int, ...]]] = {s: [] for s in unique}
    dominated_count: dict[tuple[int, ...], int] = {s: 0 for s in unique}
    first_front: list[tuple[int, ...]] = []

    for i, p in enumerate(unique):
        fp = tuple(evaluations[p]["_fitness"])
        for q in unique[i + 1:]:
            fq = tuple(evaluations[q]["_fitness"])
            if dominates_obj(fp, fq):
                dominates_set[p].append(q)
                dominated_count[q] += 1
            elif dominates_obj(fq, fp):
                dominates_set[q].append(p)
                dominated_count[p] += 1
        if dominated_count[p] == 0:
            first_front.append(p)

    fronts: list[list[tuple[int, ...]]] = []
    current = first_front
    while current:
        fronts.append(current)
        next_front: list[tuple[int, ...]] = []
        for p in current:
            for q in dominates_set[p]:
                dominated_count[q] -= 1
                if dominated_count[q] == 0:
                    next_front.append(q)
        current = next_front
    return fronts


def crowding_distance(front: list[tuple[int, ...]],
                      evaluations: dict[tuple[int, ...], dict[str, Any]]) -> dict[tuple[int, ...], float]:
    distances = {seq: 0.0 for seq in front}
    if len(front) <= 2:
        return {seq: math.inf for seq in front}

    for objective_index in range(2):
        ordered = sorted(front, key=lambda seq: evaluations[seq]["_fitness"][objective_index])
        distances[ordered[0]] = math.inf
        distances[ordered[-1]] = math.inf
        low = evaluations[ordered[0]]["_fitness"][objective_index]
        high = evaluations[ordered[-1]]["_fitness"][objective_index]
        span = high - low
        if abs(span) <= 1e-15:
            continue
        for index in range(1, len(ordered) - 1):
            seq = ordered[index]
            if math.isinf(distances[seq]):
                continue
            before = evaluations[ordered[index - 1]]["_fitness"][objective_index]
            after = evaluations[ordered[index + 1]]["_fitness"][objective_index]
            distances[seq] += (after - before) / span
    return distances


def ranks_and_crowding(population: list[tuple[int, ...]],
                       evaluations: dict[tuple[int, ...], dict[str, Any]]
                       ) -> tuple[dict[tuple[int, ...], int], dict[tuple[int, ...], float]]:
    fronts = fast_non_dominated_sort(population, evaluations)
    ranks: dict[tuple[int, ...], int] = {}
    distances: dict[tuple[int, ...], float] = {}
    for rank, front in enumerate(fronts):
        ranks.update({seq: rank for seq in front})
        distances.update(crowding_distance(front, evaluations))
    return ranks, distances


def tournament(population: list[tuple[int, ...]], ranks: dict[tuple[int, ...], int],
                distances: dict[tuple[int, ...], float], rng: random.Random) -> tuple[int, ...]:
    a, b = rng.sample(population, 2)
    if ranks[a] < ranks[b]:
        return a
    if ranks[b] < ranks[a]:
        return b
    if distances[a] > distances[b]:
        return a
    if distances[b] > distances[a]:
        return b
    return a if rng.random() < 0.5 else b


def ordered_crossover(parent_a: tuple[int, ...], parent_b: tuple[int, ...],
                      rng: random.Random) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Order crossover (OX), preserving valid permutations."""
    n = len(parent_a)
    if n < 2:
        return parent_a, parent_b
    left, right = sorted(rng.sample(range(n), 2))

    def make_child(primary: tuple[int, ...], secondary: tuple[int, ...]) -> tuple[int, ...]:
        child: list[int | None] = [None] * n
        child[left:right + 1] = primary[left:right + 1]
        used = set(primary[left:right + 1])
        fill_positions = list(range((right + 1) % n, n)) + list(range(0, (right + 1) % n))
        fill_values = [gene for gene in secondary[(right + 1) % n:] + secondary[:(right + 1) % n]
                       if gene not in used]
        for pos, gene in zip(fill_positions, fill_values):
            child[pos] = gene
        result = tuple(int(gene) for gene in child if gene is not None)
        if len(result) != n or len(set(result)) != n:
            raise RuntimeError("OX produced an invalid permutation")
        return result

    return make_child(parent_a, parent_b), make_child(parent_b, parent_a)


def mutate_permutation(sequence: tuple[int, ...], rng: random.Random) -> tuple[int, ...]:
    """Apply one random swap or insertion mutation."""
    values = list(sequence)
    if len(values) < 2:
        return sequence
    i, j = rng.sample(range(len(values)), 2)
    if rng.random() < 0.5:
        values[i], values[j] = values[j], values[i]
    else:
        gene = values.pop(i)
        values.insert(j, gene)
    return tuple(values)


def environmental_selection(candidates: list[tuple[int, ...]], pop_size: int,
                             evaluations: dict[tuple[int, ...], dict[str, Any]]) -> list[tuple[int, ...]]:
    candidates = list(dict.fromkeys(candidates))
    fronts = fast_non_dominated_sort(candidates, evaluations)
    selected: list[tuple[int, ...]] = []
    for front in fronts:
        remaining = pop_size - len(selected)
        if remaining <= 0:
            break
        if len(front) <= remaining:
            selected.extend(front)
        else:
            distances = crowding_distance(front, evaluations)
            selected.extend(sorted(front, key=lambda seq: distances[seq], reverse=True)[:remaining])
            break
    return selected


def create_offspring(population: list[tuple[int, ...]], pop_size: int,
                     evaluations: dict[tuple[int, ...], dict[str, Any]],
                     rng: random.Random, crossover_prob: float,
                     mutation_prob: float) -> list[tuple[int, ...]]:
    ranks, distances = ranks_and_crowding(population, evaluations)
    offspring: list[tuple[int, ...]] = []
    offspring_seen: set[tuple[int, ...]] = set()
    parent_set = set(population)
    attempts = 0
    max_attempts = max(100, pop_size * 100)

    while len(offspring) < pop_size and attempts < max_attempts:
        attempts += 1
        p1 = tournament(population, ranks, distances, rng)
        p2 = tournament(population, ranks, distances, rng)
        if rng.random() < crossover_prob:
            c1, c2 = ordered_crossover(p1, p2, rng)
        else:
            c1, c2 = p1, p2
        for child in (c1, c2):
            if rng.random() < mutation_prob:
                child = mutate_permutation(child, rng)
            if child not in offspring_seen and child not in parent_set:
                offspring.append(child)
                offspring_seen.add(child)
            if len(offspring) >= pop_size:
                break

    # If variation repeatedly produces duplicates, fill remaining slots randomly.
    while len(offspring) < pop_size:
        child = tuple(rng.sample(range(N_SERVICES), N_SERVICES))
        if child not in offspring_seen and child not in parent_set:
            offspring.append(child)
            offspring_seen.add(child)
    return offspring


def sequence_pareto_front(evaluations: dict[tuple[int, ...], dict[str, Any]]) -> list[tuple[int, ...]]:
    sequences = list(evaluations)
    if not sequences:
        return []
    return fast_non_dominated_sort(sequences, evaluations)[0]


def run_nsga2(evaluator: Evaluator, args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run NSGA-II for multiple seeds; archive all unique non-dominated sequences."""
    rng_seeds = [args.seed + i for i in range(args.n_seeds)]
    evaluations: dict[tuple[int, ...], dict[str, Any]] = {}
    seed_stats: list[dict[str, Any]] = []

    def evaluate_once(seq: tuple[int, ...]) -> None:
        if seq in evaluations:
            return
        summary = evaluate_ordering(seq, evaluator, args)
        f1 = -summary["mean_final_coverage"]
        f2 = summary["mean_cumulative_quality_exposure"]
        summary["_fitness"] = [float(f1), float(f2)]
        evaluations[seq] = summary
        print(f"   ORDER {','.join(summary['sequence_service_ids'])} "
              f"coverage={summary['mean_final_coverage']:.4f} "
              f"path_cost={f2:.6f}", flush=True)

    for run_index, seed in enumerate(rng_seeds, start=1):
        rng = random.Random(seed)
        population: list[tuple[int, ...]] = []
        population_seen: set[tuple[int, ...]] = set()
        while len(population) < args.pop_size:
            candidate = tuple(rng.sample(range(N_SERVICES), N_SERVICES))
            if candidate not in population_seen:
                population.append(candidate)
                population_seen.add(candidate)
        for seq in population:
            evaluate_once(seq)

        generation_stats: list[dict[str, Any]] = []
        for generation in range(1, args.n_gen + 1):
            offspring = create_offspring(
                population, args.pop_size, evaluations, rng,
                args.crossover_prob, args.mutation_prob)
            for seq in offspring:
                evaluate_once(seq)
            population = environmental_selection(population + offspring, args.pop_size, evaluations)
            front = fast_non_dominated_sort(population, evaluations)[0]
            front_summaries = [evaluations[seq] for seq in front]
            generation_stats.append({
                "generation": generation,
                "population_size": len(population),
                "front_size": len(front),
                "best_mean_coverage": max(x["mean_final_coverage"] for x in front_summaries),
                "best_mean_path_cost": min(x["mean_cumulative_quality_exposure"] for x in front_summaries),
                "unique_sequences_evaluated_so_far": len(evaluations),
            })
            print(f"Seed {seed} Gen {generation}/{args.n_gen}: "
                  f"population_front={len(front)} unique_orders={len(evaluations)}", flush=True)

        seed_front = fast_non_dominated_sort(population, evaluations)[0]
        seed_stats.append({
            "seed": seed,
            "final_population_size": len(population),
            "final_population_pareto_size": len(seed_front),
            "generations": generation_stats,
        })

    pareto_sequences = sequence_pareto_front(evaluations)
    pareto_sequences.sort(key=lambda seq: (
        -evaluations[seq]["mean_final_coverage"],
        evaluations[seq]["mean_cumulative_quality_exposure"],
        seq,
    ))

    pareto_records: list[dict[str, Any]] = []
    for idx, seq in enumerate(pareto_sequences, start=1):
        record = {k: v for k, v in evaluations[seq].items() if k != "_fitness"}
        record["pareto_order_index"] = idx
        record["ordering_signature"] = " -> ".join(record["sequence_service_ids"])
        record["search_objectives"] = {
            "mean_final_coverage_maximize": record["mean_final_coverage"],
            "mean_cumulative_quality_exposure_minimize": record["mean_cumulative_quality_exposure"],
        }
        pareto_records.append(record)

    stats = {
        "algorithm": "SBESO-NSGA-II",
        "objective_directions": ["maximize mean final coverage", "minimize mean cumulative quality exposure"],
        "objective_definition": {
            "f1": "-mean over 60 policies of final agentification coverage",
            "f2": "mean over 60 policies of (1/N) * sum_t Q(committed_state_t)",
            "Q": "wL*(dL/latency_scale) + wQA*(dQA/qa_scale) + wF*(dF/failure_scale)",
            "rejected_candidate": "measured for gate decision; rolled back and not counted as committed-state exposure",
        },
        "population_size": args.pop_size,
        "generations_per_seed": args.n_gen,
        "n_independent_seeds": args.n_seeds,
        "seeds": rng_seeds,
        "crossover": "ordered crossover (OX)",
        "crossover_probability": args.crossover_prob,
        "mutation": "random swap or insertion",
        "mutation_probability_per_offspring": args.mutation_prob,
        "n_unique_orderings_evaluated": len(evaluations),
        "n_pareto_orderings": len(pareto_records),
        "n_unique_architecture_states_measured_this_runtime": evaluator.new_state_measurements,
        "n_unique_nonempty_architecture_states_touched": len(evaluator.records),
        "search_space_size": ALL_PERMUTATIONS,
        "fraction_of_ordering_space_evaluated": len(evaluations) / ALL_PERMUTATIONS,
        "seed_runs": seed_stats,
    }
    return pareto_records, stats


# ------------------------------------------------------------------------ output
def json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(data, indent=2, default=json_default), encoding="utf-8")
    temp_path.replace(path)


def run(args: argparse.Namespace) -> None:
    try:
        import numpy  # noqa: F401
    except ImportError:
        raise SystemExit("numpy is required: pip install numpy")

    if not args.runner_module:
        raise SystemExit("--runner-module is required: provide the Python module of your B2 RetailBen experiment runner")
    if not args.exclude_notification and args.notification_port is None:
        raise SystemExit("--notification-port is required when s1 Notification is included; alternatively use --exclude-notification for the s2..s10 scope")
    configure_services(args.notification_port, include_notification=not args.exclude_notification)

    # The B2 CRI/GRO wrapper uses the same failure-SLO value (2 pp by default)
    # and an inclusive boundary. Keep every generated policy aligned with CLI.
    global POLICIES
    POLICIES = [{**policy, "epsilon_SLO": float(args.slo_pp)} for policy in POLICIES]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "sbeso_nsga2_B2_orderings.json"
    cache_path = out_dir / "evaluations.jsonl"

    if args.fresh:
        for path in (output_path, cache_path):
            if path.exists():
                path.unlink()

    runtime_list = RUNTIMES
    if args.runtime_ids:
        wanted = {part.strip() for part in args.runtime_ids.split(",") if part.strip()}
        known = {runtime["runtime"] for runtime in RUNTIMES}
        unknown = wanted - known
        if unknown:
            raise ValueError(f"Unknown runtime IDs: {sorted(unknown)}")
        runtime_list = [runtime for runtime in RUNTIMES if runtime["runtime"] in wanted]

    cache = load_cache(cache_path)
    if cache:
        print(f"Loaded {len(cache)} cached runtime/state records from {cache_path}", flush=True)

    if output_path.exists():
        results = json.loads(output_path.read_text(encoding="utf-8"))
    else:
        results = {}
    results["meta"] = {
        "benchmark": "B2 (RetailBen)",
        "method": "SBESO",
        "notification_port": args.notification_port if not args.exclude_notification else None,
        "notification_service_included": not args.exclude_notification,
        "ranked_services_argument": args.ranked_services_json or "neutral zero-score placeholder (same default as uploaded B2 direct runner)",
        "algorithm": "NSGA-II",
        "algorithm_implementation": "Permutation-based NSGA-II with OX, swap/insertion mutation, fast non-dominated sorting and crowding distance",
        "services": [{"id": row[0], "name": row[3], "service_endpoint": row[1], "agent_endpoint": row[2]}
                     for row in SERVICE_ROWS],
        "runtime_conditions": RUNTIMES,
        "acceptance_policies": POLICIES,
        "n_policies": len(POLICIES),
        "pilot_runs_per_architecture": args.runs_per_state,
        "pilot_acceptance_semantics": "point-estimate gate using pilot medians; final statistical acceptance must be reapplied by the full B2 pipeline",
        "acceptance_predicates": {
            "latency": "median dL <= epsilon_L",
            "qa": "candidate absolute QA inconsistency (pp) <= 100 - tau_QA",
            "failure": "median dF <= epsilon_SLO (pp), matching the B2 CRI/GRO runner",
        },
        "quality_exposure_normalization": {
            "latency_scale_percent": args.latency_scale,
            "qa_scale_pp": args.qa_scale,
            "failure_scale_pp": args.failure_scale,
            "weights": {"latency": args.w_l, "qa": args.w_qa, "failure": args.w_f},
        },
        "population_size": args.pop_size,
        "generations_per_seed": args.n_gen,
        "independent_seeds": args.n_seeds,
        "search_space_size": ALL_PERMUTATIONS,
        "generated_unix": time.time(),
        "runner_module": args.runner_module,
        "experiment_cwd": args.experiment_cwd,
        "requests_per_experiment_assumed": REQUESTS_PER_EXPERIMENT,
    }
    results.setdefault("runtimes", {})

    cache_file = cache_path.open("a", encoding="utf-8")
    try:
        for runtime in runtime_list:
            rid = runtime["runtime"]
            if rid in results["runtimes"] and not args.rerun_completed:
                print(f"Skipping {rid}: result already exists (use --rerun-completed to regenerate).", flush=True)
                continue

            print("\n" + "=" * 88 + f"\nSBESO NSGA-II — {rid}: {runtime}\n" + "=" * 88, flush=True)
            evaluator = Evaluator(runtime, args, cache, cache_file)
            try:
                baseline = evaluator.measure_baseline()
                pareto_orderings, search_stats = run_nsga2(evaluator, args)
                results["runtimes"][rid] = {
                    "runtime": runtime,
                    "baseline_medians": baseline,
                    "search": search_stats,
                    "n_pareto_orderings": len(pareto_orderings),
                    "pareto_orderings": pareto_orderings,
                }
                # Preserve canonical C1..C8 ordering in JSON.
                results["runtimes"] = {
                    key: results["runtimes"][key]
                    for key in [r["runtime"] for r in RUNTIMES]
                    if key in results["runtimes"]
                }
                atomic_write_json(output_path, results)
                print(f"\n{rid}: {search_stats['n_unique_orderings_evaluated']} unique orderings evaluated; "
                      f"{len(pareto_orderings)} non-dominated sequences saved.", flush=True)
            finally:
                deployed = evaluator.deployed_state()
                if deployed is not None:
                    try:
                        shutdown(*config_for_state(deployed), runtime, args.shutdown_script)
                    except Exception as exc:
                        print(f"⚠️ Runtime cleanup failed for {rid}: {exc}", flush=True)
    finally:
        cache_file.close()

    # Save latest metadata even if selected runtimes were skipped.
    atomic_write_json(output_path, results)
    print(f"\nSBESO orderings JSON: {output_path}", flush=True)
    print(f"Architecture measurement cache: {cache_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="sbeso_nsga2_b2_results")
    parser.add_argument("--runtime-ids", default="", help="Optional subset, e.g. C1,C2; default runs C1..C8")
    parser.add_argument("--pop-size", type=int, default=20, help="NSGA-II population size per independent seed")
    parser.add_argument("--n-gen", type=int, default=10, help="Number of offspring generations per seed")
    parser.add_argument("--n-seeds", type=int, default=3, help="Independent evolutionary search seeds")
    parser.add_argument("--seed", type=int, default=1, help="First random seed; subsequent seeds are consecutive")
    parser.add_argument("--crossover-prob", type=float, default=0.9)
    parser.add_argument("--mutation-prob", type=float, default=0.2,
                        help="Probability of applying one swap/insertion mutation per offspring")
    parser.add_argument("--runs-per-state", type=int, default=3,
                        help="Pilot runs per architecture subset; final validation should use the full runner")
    parser.add_argument("--slo-pp", type=float, default=SLO_FAILURE_PP)
    parser.add_argument("--rate-scale", choices=("fraction", "percent"), default="fraction")
    parser.add_argument("--latency-scale", type=float, default=150.0,
                        help="Normalization scale for dL in the cumulative path cost")
    parser.add_argument("--qa-scale", type=float, default=10.0,
                        help="Normalization scale for dQA in percentage points")
    parser.add_argument("--failure-scale", type=float, default=2.0,
                        help="Normalization scale for dF in percentage points")
    parser.add_argument("--w-l", type=float, default=1.0 / 3.0)
    parser.add_argument("--w-qa", type=float, default=1.0 / 3.0)
    parser.add_argument("--w-f", type=float, default=1.0 / 3.0)
    parser.add_argument("--fresh", action="store_true", help="Delete JSON output and raw measurement cache")
    parser.add_argument("--rerun-completed", action="store_true",
                        help="Regenerate runtime results even if their output already exists")
    parser.add_argument("--deploy-script", default="./deploy-local.sh")
    parser.add_argument("--shutdown-script", default="./shutdown-local.sh")
    parser.add_argument("--notification-port", type=int, default=None,
                        help="Port of the B2 s1 notification_service / notification_agent pair; required unless --exclude-notification is used")
    parser.add_argument("--exclude-notification", action="store_true",
                        help="Use the nine active services s2..s10, matching the earlier B2 CRI/GRO policy runners that exclude Notification s1")
    parser.add_argument("--ranked-services-json", default=None,
                        help="Optional JSON list [[service_endpoint, score], ...] forwarded to the runner; "
                             "default is a neutral zero-score list in B2 service order")
    parser.add_argument("--runner-module", default="refactored_architecture.retailben.exp_runner_auto",
                        help="Python module of the B2 RetailBen experiment runner; required for live runs")
    parser.add_argument("--experiment-cwd", default="../..")
    parser.add_argument("--target", default="order_service")
    parser.add_argument("--migration-order-label", default="Ranked")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    args = parser.parse_args()

    if args.pop_size < 4:
        parser.error("--pop-size must be >= 4")
    if args.n_gen < 1 or args.n_seeds < 1 or args.runs_per_state < 1:
        parser.error("--n-gen, --n-seeds and --runs-per-state must be >= 1")
    if not (0.0 <= args.crossover_prob <= 1.0 and 0.0 <= args.mutation_prob <= 1.0):
        parser.error("crossover and mutation probabilities must be between 0 and 1")
    if min(args.latency_scale, args.qa_scale, args.failure_scale) <= 0:
        parser.error("quality normalization scales must be positive")
    if min(args.w_l, args.w_qa, args.w_f) < 0:
        parser.error("quality weights must be non-negative")
    weight_sum = args.w_l + args.w_qa + args.w_f
    if weight_sum <= 0:
        parser.error("at least one quality weight must be positive")
    # Normalize weights so their sum is one; store the effective weights in output.
    args.w_l /= weight_sum
    args.w_qa /= weight_sum
    args.w_f /= weight_sum
    if args.slo_pp <= 0:
        parser.error("--slo-pp must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
