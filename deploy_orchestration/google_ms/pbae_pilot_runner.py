#!/usr/bin/env python3
"""PBAE pilot runner for B1 (Google Online Boutique) using OPTIC + PDDL.

This implementation keeps the B1 service/agent endpoints, runtime matrix,
deployment/shutdown interface, experiment-runner positional contract, metric
parser, baseline-relative degradation calculations, 60 acceptance policies,
and SBESO trajectory-cost definition.

Planning formulation
--------------------
For each runtime, this runner first measures every architecture subset
(2^9 = 512 states, including the microservice baseline). The measured state
records are then compiled into a STRIPS + numeric-fluent PDDL problem for each
of the 60 acceptance policies.

An OPTIC plan consists of exactly one accept-service or reject-service action
per service. Each action chooses the next service in the ordering. An accepted
candidate changes the current architecture and incurs Q(candidate); a rejected
candidate leaves the architecture unchanged and incurs Q(predecessor). This is
the same committed-state exposure rule used by the B1 SBESO pilot.

OPTIC solves one policy-specific planning problem at a time. The candidate
sequences returned by all policy problems are then replayed under the complete
60-policy grid. One sequence is selected per runtime by the weighted scalar
form of the two SBESO quantities:

  score = w_coverage * (1 - mean_final_coverage)
        + w_path     * mean_cumulative_quality_exposure

Both terms are averaged/normalized exactly as in the SBESO runner. The
weights make explicit the scalarization needed by a single-metric planner;
default weights are 0.5/0.5. Change them with --w-coverage and --w-path.

Important pilot semantics
-------------------------
* Feasibility decisions use pilot medians / point estimates, not the final
  30-run confidence-interval admission test used in the main pipeline.
* The planner's 60 policy-specific plans form the candidate pool. Each
  candidate is re-evaluated over all 60 policies before selecting the final
  per-runtime ordering.
* OPTIC is an anytime cost-improving planner. The selected ordering is the
  best aggregate-scoring plan found among returned OPTIC plans before the
  configured timeout; it is not a proof of the globally best ordering among
  all 9! permutations.
* The exact SBESO two-objective cost quantities are preserved, but a single
  PBAE plan requires the documented weighted-sum scalarization.


Use:
python3 pbae_pilot_runner.py \
    --runs-per-state 1 \
    --planner-timeout-seconds 120 \
    --optic-command /path/to/optic-clp \
    --runner-module refactored_architecture.google_ms.exp_runner_auto \
    --experiment-cwd ../.. \
    --out-dir pbae_optic_B1_results

Outputs (in --out-dir)
----------------------
  pbae_optic_B1_orderings.json  One selected ordering per completed runtime.
  evaluations.jsonl             Cached raw per-run architecture measurements.
  pddl/domain_current.pddl      Current policy-grounded domain (overwritten
                                between policies unless --keep-pddl is used).
  pddl/problem_current.pddl     Runtime problem containing measured Q(X) values.
  pddl/                         Retained per-policy domains and per-runtime
                                problems when --keep-pddl is supplied.
  planner_runs.jsonl            Policy-level planner outcomes and plan counts.

Requires: numpy. OPTIC-CLP must be installed separately (default executable:
optic-clp). Invoke it as `optic-clp domain.pddl problem.pddl` without -N so it
continues cost-improving search after the first solution.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# ---------------------------------------------------------------- B1 definition
SERVICE_ROWS = [
    ("s1", "currency_service:5053", "currency_agent:5053", "Currency"),
    ("s2", "product_catalog_service:5055", "product_catalog_agent:5055", "Catalog"),
    ("s3", "ad_service:5057", "ad_agent:5057", "Ad"),
    ("s4", "cart_service:5054", "cart_agent:5054", "Cart"),
    ("s5", "recommendation_service:5058", "recommendation_agent:5058", "Recommend"),
    ("s6", "shipping_service:5051", "shipping_agent:5051", "Shipping"),
    ("s7", "email_service:5056", "email_agent:5056", "Email"),
    ("s8", "payment_service:5052", "payment_agent:5052", "Payment"),
    ("s9", "checkout_service:5050", "checkout_agent:5050", "Checkout"),
]
SERVICE_IDS = [row[0] for row in SERVICE_ROWS]
SERVICE_NAMES = {row[0]: row[3] for row in SERVICE_ROWS}
ROW_BY_ID = {row[0]: row for row in SERVICE_ROWS}
N_SERVICES = len(SERVICE_ROWS)
N_ARCH_STATES = 1 << N_SERVICES
ALL_PERMUTATIONS = math.factorial(N_SERVICES)

# Same CRI ranking vector and runner argument as the B1 SBESO pilot.
FANOUT = [0, 0, 0, 0, 1, 1, 1, 1, 6]
BC = [0, 0, 0, 0, 0, 0, 0, 0, 0.56]
C_CYC = [8, 12, 17, 17, 16, 21, 23, 41, 65]
C_COG = [4, 6, 14, 17, 12, 14, 25, 36, 50]


def _norm(values: list[float], index: int) -> float:
    total = sum(values)
    return values[index] / total if total else 0.0


RANKED_SERVICES = [
    [row[1], 0.2 * _norm(FANOUT, i) + 0.2 * _norm(BC, i)
     + 0.2 * _norm(C_CYC, i) + 0.2 * _norm(C_COG, i)]
    for i, row in enumerate(SERVICE_ROWS)
]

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
LATENCY_THRESHOLDS = [float(value) for value in range(40, 151, 10)]
QA_THRESHOLDS = [90.0, 92.5, 95.0, 97.5, 100.0]
SLO_FAILURE_PP = 2.0
POLICIES = [
    {"policy_id": f"L{int(eps_l)}_QA{qa:g}", "epsilon_L": eps_l,
     "tau_QA": qa, "epsilon_SLO": SLO_FAILURE_PP}
    for eps_l in LATENCY_THRESHOLDS for qa in QA_THRESHOLDS
]
assert len(POLICIES) == 60


def state_key(state: Iterable[str]) -> str:
    state_set = set(state)
    return "+".join(sid for sid in SERVICE_IDS if sid in state_set)


def mask_for_state(state: Iterable[str]) -> int:
    state_set = set(state)
    return sum((1 << i) for i, sid in enumerate(SERVICE_IDS) if sid in state_set)


def state_for_mask(mask: int) -> frozenset[str]:
    return frozenset(SERVICE_IDS[i] for i in range(N_SERVICES) if mask & (1 << i))


def arch_name(mask: int) -> str:
    return f"a{mask:03d}"


def config_for_state(state: Iterable[str]) -> tuple[list[str], list[str]]:
    state_set = set(state)
    services = [endpoint for sid, endpoint, _, _ in SERVICE_ROWS if sid not in state_set]
    agents = [agent for sid, _, agent, _ in SERVICE_ROWS if sid in state_set]
    return services, agents


def deploy(services: list[str], agents: list[str], runtime: dict, script: str) -> None:
    command_args = [f"services={','.join(services)}", f"agents={','.join(agents)}",
                    f"model={runtime['model']}", f"temperature={runtime['temperature']}"]
    print("\n🚀 Deploying:", command_args, flush=True)
    subprocess.run([script] + command_args, check=True)


def shutdown(services: list[str], agents: list[str], runtime: dict, script: str) -> None:
    if not Path(script).exists():
        print(f"⚠️ {script} not found; skipping shutdown.", flush=True)
        return
    command_args = [f"services={','.join(services)}", f"agents={','.join(agents)}",
                    f"model={runtime['model']}", f"temperature={runtime['temperature']}"]
    subprocess.run([script] + command_args, check=True)


def parse_payload(stdout: str) -> dict[str, Any]:
    text_value = stdout.strip()
    try:
        obj = json.loads(text_value)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    for index, character in enumerate(text_value):
        if character == "{":
            try:
                obj, _ = decoder.raw_decode(text_value[index:])
                if isinstance(obj, dict):
                    found.append(obj)
            except json.JSONDecodeError:
                continue
    if not found:
        raise ValueError("exp_runner_auto.py emitted no JSON object. stdout tail:\n" + text_value[-3000:])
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
                    continue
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
    command = [
        sys.executable, "-m", args.runner_module,
        args.migration_order_label, PREDICATE_MODE, str(step),
        ",".join(services), ",".join(agents),
        str(1e9), str(as_runner_rate(100.0, args.rate_scale)),
        str(as_runner_rate(args.slo_pp, args.rate_scale)),
        GOVERNANCE_POLICY, args.target, "N/A", str(TEMPORAL_PROPAGATION),
        str(RANKED_SERVICES), str(runtime["temperature"]), str(runtime["model"]),
        str(runtime["concurrency"]),
    ]
    print(f"🧪 Measuring architecture ({len(agents)} agents)", flush=True)
    process = subprocess.run(command, cwd=args.experiment_cwd, capture_output=True,
                             text=True, check=False, timeout=args.experiment_timeout_seconds)
    if process.returncode != 0:
        raise RuntimeError(
            f"B1 experiment runner exited with code {process.returncode}.\n"
            f"stdout tail:\n{process.stdout[-2500:]}\nstderr tail:\n{process.stderr[-2500:]}")
    if process.stderr.strip():
        print("⚠️ experiment-runner stderr tail:\n" + process.stderr[-1500:], flush=True)
    payload = parse_payload(process.stdout)
    payload_metrics(payload)
    return payload


class Evaluator:
    """Deploys and measures B1 architecture subsets, caching every state."""

    def __init__(self, runtime: dict, args: argparse.Namespace, cache: dict, cache_file):
        self.runtime = runtime
        self.args = args
        self.cache = cache
        self.cache_file = cache_file
        self.baseline: dict[str, float] | None = None
        self.deployed: frozenset[str] | None = None
        self.records: dict[frozenset[str], dict[str, Any]] = {}
        self.new_state_measurements = 0

    def _runs(self, state: frozenset[str]) -> list[dict[str, float]]:
        runtime_id = self.runtime["runtime"]
        key = (runtime_id, state_key(state))
        runs = list(self.cache.get(key, []))
        if len(runs) >= self.args.runs_per_state:
            return runs
        services, agents = config_for_state(state)
        if self.deployed != state:
            deploy(services, agents, self.runtime, self.args.deploy_script)
            self.deployed = state
        while len(runs) < self.args.runs_per_state:
            payload = run_experiment(services=services, agents=agents, runtime=self.runtime,
                                     step=0 if not state else 1, args=self.args)
            runs.append(payload_metrics(payload))
        self.cache[key] = runs
        self.cache_file.write(json.dumps({"runtime": runtime_id, "state": key[1], "runs": runs}) + "\n")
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
                "state": "", "service_ids": [], "services": [], "agent_endpoints": [],
                "n_agentified": 0, "coverage": 0.0, "dL": 0.0, "dQA": 0.0, "dF": 0.0,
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
        record = {
            "state": state_key(state), "service_ids": ids,
            "services": [SERVICE_NAMES[sid] for sid in ids],
            "agent_endpoints": [ROW_BY_ID[sid][2] for sid in ids],
            "n_agentified": len(ids), "coverage": len(ids) / N_SERVICES,
            **delta, **raw, "n_runs": len(runs),
        }
        self.records[state] = record
        print(f"   {record['state']:<30} C={record['coverage']:.2f} "
              f"dL={delta['dL']:.2f}% dQA={delta['dQA']:.3f}pp "
              f"dF={delta['dF']:.3f}pp", flush=True)
        return record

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
                    record = json.loads(line)
                    cache[(record["runtime"], record["state"])] = record["runs"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid cache record at {path}:{line_number}: {exc}") from exc
    return cache


# ----------------------------------------------------- SBESO admission and cost

def pilot_admitted(record: dict[str, Any], policy: dict[str, float], args: argparse.Namespace) -> bool:
    """Same pilot point-estimate acceptance rule as the B1 SBESO runner."""
    qa_score = 100.0 - as_pp(record["qa_inconsistency_rate"], args.rate_scale)
    return (
        record["dL"] <= policy["epsilon_L"]
        and qa_score >= policy["tau_QA"]
        and record["dF"] < policy["epsilon_SLO"]
    )


def quality_penalty(record: dict[str, Any], args: argparse.Namespace) -> float:
    """Q(X): same weighted, normalized signed quality cost used by SBESO."""
    return (
        args.w_l * (record["dL"] / args.latency_scale)
        + args.w_qa * (record["dQA"] / args.qa_scale)
        + args.w_f * (record["dF"] / args.failure_scale)
    )


def evaluate_ordering(order: tuple[int, ...], evaluator: Evaluator,
                      args: argparse.Namespace) -> dict[str, Any]:
    """Replay one plan over all 60 policies using the SBESO trajectory rules."""
    per_policy: list[dict[str, Any]] = []
    coverage_values: list[float] = []
    path_values: list[float] = []
    accepted_counts: list[int] = []
    order_ids = [SERVICE_IDS[index] for index in order]

    for policy in POLICIES:
        accepted: frozenset[str] = frozenset()
        path_total = 0.0
        decisions: list[dict[str, Any]] = []
        n_accepted = 0
        n_rejected = 0
        for step_index, service_id in enumerate(order_ids, start=1):
            candidate = frozenset(set(accepted) | {service_id})
            candidate_record = evaluator.record(candidate)
            admit = pilot_admitted(candidate_record, policy, args)
            predecessor = accepted
            if admit:
                accepted = candidate
                n_accepted += 1
                decision = "accepted"
            else:
                n_rejected += 1
                decision = "rejected"
            committed_record = evaluator.record(accepted)
            step_penalty = quality_penalty(committed_record, args)
            path_total += step_penalty
            decisions.append({
                "step": step_index,
                "service_id": service_id,
                "predecessor_state": state_key(predecessor),
                "candidate_state": state_key(candidate),
                "decision": decision,
                "committed_state": state_key(accepted),
                "candidate_dL": candidate_record["dL"],
                "candidate_dQA": candidate_record["dQA"],
                "candidate_dF": candidate_record["dF"],
            })
        final_record = evaluator.record(accepted)
        final_coverage = final_record["coverage"]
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
            "final_service_ids": [sid for sid in SERVICE_IDS if sid in accepted],
            "final_coverage": final_coverage,
            "accepted_count": n_accepted,
            "rejected_count": n_rejected,
            "mean_committed_path_quality_cost": normalized_path_cost,
            "decisions": decisions,
        })

    mean_coverage = float(statistics.mean(coverage_values))
    mean_path_cost = float(statistics.mean(path_values))
    return {
        "sequence_indices": list(order),
        "sequence_service_ids": order_ids,
        "sequence_service_names": [SERVICE_NAMES[sid] for sid in order_ids],
        "objectives": {
            "negative_mean_final_coverage": -mean_coverage,
            "mean_cumulative_quality_exposure": mean_path_cost,
        },
        "mean_final_coverage": mean_coverage,
        "mean_final_agentified_services": float(statistics.mean(accepted_counts)),
        "mean_cumulative_quality_exposure": mean_path_cost,
        "min_final_coverage": float(min(coverage_values)),
        "max_final_coverage": float(max(coverage_values)),
        "min_policy_path_cost": float(min(path_values)),
        "max_policy_path_cost": float(max(path_values)),
        "per_policy": per_policy,
    }


def aggregate_score(ordering_record: dict[str, Any], args: argparse.Namespace) -> float:
    """Scalarized SBESO objective used to select one PBAE ordering."""
    return (
        args.w_coverage * (1.0 - ordering_record["mean_final_coverage"])
        + args.w_path * ordering_record["mean_cumulative_quality_exposure"]
    )


# --------------------------------------------------------------- PDDL / OPTIC

def pddl_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"PDDL numeric values must be finite, got {value}")
    # Avoid scientific notation; OPTIC's parser is happier with fixed decimals.
    return f"{value:.10f}"


def write_domain(path: Path, policy: dict[str, float], evaluator: Evaluator,
                 args: argparse.Namespace) -> None:
    """Write a policy-grounded STRIPS/numeric PDDL domain.

    Actions are fully grounded for each (service, predecessor, candidate)
    transition. This avoids conditional effects and negative preconditions,
    which are not supported by the OPTIC implementation targeted here.
    Exactly one of the accept/reject action variants is emitted per transition.
    """
    lines = [
        "(define (domain pbae-b1)",
        "  (:requirements :strips :typing :numeric-fluents)",
        "  (:types service arch)",
        "  (:constants",
        "    " + " ".join(SERVICE_IDS) + " - service",
        "    " + " ".join(arch_name(mask) for mask in range(N_ARCH_STATES)) + " - arch",
        "  )",
        "  (:predicates",
        "    (at ?a - arch)",
        "    (remaining ?s - service)",
        "    (done ?s - service)",
        "  )",
        "  (:functions (quality ?a - arch) (path-cost) (agent-count))",
    ]
    for service_index, service_id in enumerate(SERVICE_IDS):
        bit = 1 << service_index
        for predecessor_mask in range(N_ARCH_STATES):
            if predecessor_mask & bit:
                continue
            candidate_mask = predecessor_mask | bit
            candidate_record = evaluator.record(state_for_mask(candidate_mask))
            admitted = pilot_admitted(candidate_record, policy, args)
            action_prefix = "accept" if admitted else "reject"
            action_name = (
                f"{action_prefix}-service-{service_id}-"
                f"{arch_name(predecessor_mask)}-{arch_name(candidate_mask)}"
            )
            if admitted:
                effect_lines = [
                    f"      (not (at {arch_name(predecessor_mask)}))",
                    f"      (at {arch_name(candidate_mask)})",
                    f"      (not (remaining {service_id}))",
                    f"      (done {service_id})",
                    f"      (increase (path-cost) (quality {arch_name(candidate_mask)}))",
                    "      (increase (agent-count) 1)",
                ]
            else:
                effect_lines = [
                    f"      (not (remaining {service_id}))",
                    f"      (done {service_id})",
                    f"      (increase (path-cost) (quality {arch_name(predecessor_mask)}))",
                ]
            lines.extend([
                f"  (:action {action_name}",
                "    :parameters ()",
                "    :precondition (and",
                f"      (at {arch_name(predecessor_mask)})",
                f"      (remaining {service_id})",
                "    )",
                "    :effect (and",
                *effect_lines,
                "    )",
                "  )",
            ])
    lines.append(")")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_problem(runtime_id: str, evaluator: Evaluator,
                  args: argparse.Namespace, path: Path) -> None:
    problem_name = f"pbae_b1_{runtime_id.lower()}"
    lines = [
        f"(define (problem {problem_name})",
        "  (:domain pbae-b1)",
        "  (:init",
        f"    (at {arch_name(0)})",
    ]
    lines.extend(f"    (remaining {sid})" for sid in SERVICE_IDS)

    # State quality values use the exact SBESO Q(X) function.
    for mask in range(N_ARCH_STATES):
        record = evaluator.record(state_for_mask(mask))
        q_value = quality_penalty(record, args)
        lines.append(f"    (= (quality {arch_name(mask)}) {pddl_number(q_value)})")

    lines.extend([
        "    (= (path-cost) 0.0)",
        "    (= (agent-count) 0.0)",
        "  )",
        "  (:goal (and " + " ".join(f"(done {sid})" for sid in SERVICE_IDS) + "))",
        "  (:metric minimize (+",
        f"    (* {pddl_number(args.w_path)} (path-cost))",
        f"    (* {pddl_number(args.w_coverage)} (- {N_SERVICES} (agent-count)))",
        "  ))",
        ")",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


ACTION_RE = re.compile(
    r"\(\s*(accept|reject)-service-(s[1-9])-(a\d{3})-(a\d{3})\s*\)",
    flags=re.IGNORECASE,
)


def verify_plan_actions(actions: list[tuple[str, str, str, str]], policy: dict[str, float],
                        evaluator: Evaluator, args: argparse.Namespace) -> tuple[int, ...] | None:
    """Check a parsed OPTIC plan against state transitions and pilot gates."""
    if len(actions) != N_SERVICES:
        return None
    current_mask = 0
    seen: set[str] = set()
    sequence_indices: list[int] = []
    service_index_map = {sid: i for i, sid in enumerate(SERVICE_IDS)}

    for action_name, service_id, from_name, to_name in actions:
        if service_id not in service_index_map or service_id in seen:
            return None
        predecessor_mask = int(from_name[1:])
        candidate_mask = int(to_name[1:])
        service_index = service_index_map[service_id]
        expected_candidate = current_mask | (1 << service_index)
        if predecessor_mask != current_mask or candidate_mask != expected_candidate:
            return None
        candidate_record = evaluator.record(state_for_mask(candidate_mask))
        admitted = pilot_admitted(candidate_record, policy, args)
        action_accepts = action_name.lower() == "accept"
        if action_accepts != admitted:
            return None
        if admitted:
            current_mask = candidate_mask
        seen.add(service_id)
        sequence_indices.append(service_index)

    if len(seen) != N_SERVICES or seen != set(SERVICE_IDS):
        return None
    return tuple(sequence_indices)


def parse_optic_plans(text_value: str, policy: dict[str, float], evaluator: Evaluator,
                      args: argparse.Namespace) -> list[tuple[int, ...]]:
    """Extract complete service permutations from one OPTIC run's output."""
    matches = [
        (match.group(1).lower(), match.group(2).lower(), match.group(3).lower(), match.group(4).lower())
        for match in ACTION_RE.finditer(text_value)
    ]
    plans: list[tuple[int, ...]] = []
    index = 0
    while index + N_SERVICES <= len(matches):
        block = matches[index:index + N_SERVICES]
        sequence = verify_plan_actions(block, policy, evaluator, args)
        if sequence is not None:
            plans.append(sequence)
            index += N_SERVICES
        else:
            index += 1
    return list(dict.fromkeys(plans))


def resolve_optic_command(command_text: str) -> list[str]:
    parts = shlex.split(command_text)
    if not parts:
        raise ValueError("--optic-command cannot be empty")
    executable = parts[0]
    if Path(executable).exists():
        resolved = str(Path(executable).resolve())
    else:
        resolved = shutil.which(executable)
    if not resolved:
        raise FileNotFoundError(
            f"Could not find OPTIC executable {executable!r}. Install OPTIC-CLP or pass "
            "--optic-command /path/to/optic-clp."
        )
    return [resolved] + parts[1:]


def run_optic(command_prefix: list[str], domain_path: Path, problem_path: Path,
              timeout_seconds: int) -> tuple[str, int | None, bool]:
    command = command_prefix + [str(domain_path), str(problem_path)]
    try:
        process = subprocess.run(command, capture_output=True, text=True,
                                 check=False, timeout=timeout_seconds)
        output = (process.stdout or "") + "\n" + (process.stderr or "")
        return output, process.returncode, False
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return stdout + "\n" + stderr, None, True


# ------------------------------------------------------------------------ cache / output

def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pddl_dir = output_dir / "pddl"
    pddl_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "pbae_optic_B1_orderings.json"
    cache_path = output_dir / "evaluations.jsonl"
    planner_runs_path = output_dir / "planner_runs.jsonl"
    domain_path = pddl_dir / "domain_current.pddl"

    if args.fresh:
        for path in (output_path, cache_path, planner_runs_path):
            if path.exists():
                path.unlink()
        for pattern in ("problem_*.pddl", "domain_*.pddl", "domain_current.pddl"):
            for file_path in pddl_dir.glob(pattern):
                file_path.unlink()

    command_prefix = resolve_optic_command(args.optic_command)

    runtime_list = RUNTIMES
    if args.runtime_ids:
        wanted = {value.strip().upper() for value in args.runtime_ids.split(",") if value.strip()}
        known = {runtime["runtime"] for runtime in RUNTIMES}
        unknown = wanted - known
        if unknown:
            raise ValueError(f"Unknown runtime IDs: {sorted(unknown)}")
        runtime_list = [runtime for runtime in RUNTIMES if runtime["runtime"] in wanted]

    policies_to_plan = POLICIES
    if args.policy_ids:
        wanted_policies = {value.strip().upper() for value in args.policy_ids.split(",") if value.strip()}
        policy_map = {policy["policy_id"].upper(): policy for policy in POLICIES}
        unknown = wanted_policies - set(policy_map)
        if unknown:
            raise ValueError(f"Unknown policy IDs: {sorted(unknown)}")
        policies_to_plan = [policy_map[key] for key in sorted(wanted_policies)]

    cache = load_cache(cache_path)
    if cache:
        print(f"Loaded {len(cache)} cached runtime/state records from {cache_path}", flush=True)

    if output_path.exists() and not args.fresh:
        results = json.loads(output_path.read_text(encoding="utf-8"))
    else:
        results = {}
    results["meta"] = {
        "benchmark": "B1 (Google Online Boutique)",
        "method": "PBAE",
        "planner": "OPTIC-CLP",
        "planner_command": command_prefix,
        "planning_strategy": "One policy-specific PDDL plan per acceptance policy; all candidate plans re-evaluated under the full 60-policy grid; select one aggregate-best ordering per runtime.",
        "services": [{"id": row[0], "name": row[3], "service_endpoint": row[1], "agent_endpoint": row[2]}
                     for row in SERVICE_ROWS],
        "runtime_conditions": RUNTIMES,
        "acceptance_policies": POLICIES,
        "n_policies": len(POLICIES),
        "planner_policies_this_run": [policy["policy_id"] for policy in policies_to_plan],
        "pilot_runs_per_architecture": args.runs_per_state,
        "pilot_acceptance_semantics": "Point-estimate gate using pilot medians; main runner must reapply its final statistical gate.",
        "acceptance_predicates": {
            "latency": "median dL <= epsilon_L",
            "qa": "100 - median absolute QA inconsistency rate (pp) >= tau_QA",
            "failure": "median dF < epsilon_SLO (pp)",
        },
        "sbeso_quality_exposure": {
            "definition": "Q(X) = wL*(dL/latency_scale) + wQA*(dQA/qa_scale) + wF*(dF/failure_scale)",
            "latency_scale_percent": args.latency_scale,
            "qa_scale_pp": args.qa_scale,
            "failure_scale_pp": args.failure_scale,
            "weights": {"latency": args.w_l, "qa": args.w_qa, "failure": args.w_f},
            "rejected_candidate": "Measured for admission; trajectory stays at predecessor and charges Q(predecessor).",
        },
        "pbae_scalarization": {
            "formula": "w_coverage*(1 - mean_final_coverage) + w_path*mean_cumulative_quality_exposure",
            "w_coverage": args.w_coverage,
            "w_path": args.w_path,
            "note": "OPTIC requires a single plan metric; this weighted scalarization combines the two SBESO quantities.",
        },
        "search_space_size": ALL_PERMUTATIONS,
        "architecture_state_space_size_including_baseline": N_ARCH_STATES,
        "architecture_states_measured_per_runtime": N_ARCH_STATES,
        "requests_per_experiment_assumed": REQUESTS_PER_EXPERIMENT,
        "runner_module": args.runner_module,
        "experiment_cwd": args.experiment_cwd,
        "generated_unix": time.time(),
    }
    results.setdefault("runtimes", {})

    cache_file = cache_path.open("a", encoding="utf-8")
    planner_log = planner_runs_path.open("a", encoding="utf-8")
    try:
        for runtime in runtime_list:
            runtime_id = runtime["runtime"]
            if runtime_id in results["runtimes"] and not args.rerun_completed:
                print(f"Skipping {runtime_id}: result already exists (use --rerun-completed).", flush=True)
                continue

            print("\n" + "=" * 88 + f"\nPBAE / OPTIC — {runtime_id}: {runtime}\n" + "=" * 88, flush=True)
            evaluator = Evaluator(runtime, args, cache, cache_file)
            try:
                baseline = evaluator.measure_baseline()

                # Complete state measurement is needed because any subset can be
                # a predecessor architecture for some permutation and policy.
                print(f"Measuring all {N_ARCH_STATES - 1} non-empty architecture subsets for {runtime_id}...", flush=True)
                for mask in range(1, N_ARCH_STATES):
                    evaluator.record(state_for_mask(mask))

                plan_candidates: dict[tuple[int, ...], set[str]] = {}
                policy_stats: list[dict[str, Any]] = []
                if args.keep_pddl:
                    problem_path = pddl_dir / f"problem_{runtime_id}.pddl"
                else:
                    problem_path = pddl_dir / "problem_current.pddl"
                build_problem(runtime_id, evaluator, args, problem_path)

                for policy in policies_to_plan:
                    policy_token = policy["policy_id"].lower().replace(".", "_")
                    if args.keep_pddl:
                        domain_for_policy = pddl_dir / f"domain_{runtime_id}_{policy_token}.pddl"
                    else:
                        domain_for_policy = domain_path
                    write_domain(domain_for_policy, policy, evaluator, args)
                    planner_output, return_code, timed_out = run_optic(
                        command_prefix, domain_for_policy, problem_path, args.planner_timeout_seconds)
                    plans = parse_optic_plans(planner_output, policy, evaluator, args)
                    if not plans:
                        tail = planner_output[-4000:]
                        raise RuntimeError(
                            f"OPTIC produced no complete, gate-consistent plan for {runtime_id}/{policy['policy_id']} "
                            f"(return_code={return_code}, timed_out={timed_out}).\nOutput tail:\n{tail}"
                        )
                    for sequence in plans:
                        plan_candidates.setdefault(sequence, set()).add(policy["policy_id"])
                    policy_record = {
                        "runtime": runtime_id,
                        "policy_id": policy["policy_id"],
                        "return_code": return_code,
                        "timed_out": timed_out,
                        "n_complete_plans_parsed": len(plans),
                        "candidate_sequences": [[SERVICE_IDS[i] for i in seq] for seq in plans],
                    }
                    planner_log.write(json.dumps(policy_record) + "\n")
                    planner_log.flush()
                    policy_stats.append({
                        "policy_id": policy["policy_id"],
                        "return_code": return_code,
                        "timed_out": timed_out,
                        "n_complete_plans_parsed": len(plans),
                    })
                    print(f"   {policy['policy_id']}: {len(plans)} complete plan(s) parsed" +
                          (" [timeout; using best returned plan(s)]" if timed_out else ""), flush=True)

                # Score each unique OPTIC-generated plan using the full 60-policy
                # SBESO trajectory evaluator, then choose one best plan per runtime.
                scored: list[tuple[float, tuple[int, ...], dict[str, Any]]] = []
                for sequence in plan_candidates:
                    ordering_record = evaluate_ordering(sequence, evaluator, args)
                    score = aggregate_score(ordering_record, args)
                    ordering_record["pbae_selection_score"] = score
                    scored.append((score, sequence, ordering_record))
                if not scored:
                    raise RuntimeError(f"No OPTIC plans were collected for runtime {runtime_id}.")
                scored.sort(key=lambda item: (
                    item[0],
                    -item[2]["mean_final_coverage"],
                    item[2]["mean_cumulative_quality_exposure"],
                    item[1],
                ))
                best_score, best_sequence, best_record = scored[0]
                best_record["source_policy_ids"] = sorted(plan_candidates[best_sequence])
                best_record["ordering_signature"] = " -> ".join(best_record["sequence_service_ids"])

                results["runtimes"][runtime_id] = {
                    "runtime": runtime,
                    "baseline_medians": baseline,
                    "search": {
                        "planner": "OPTIC-CLP",
                        "n_policy_planning_problems": len(policies_to_plan),
                        "n_policy_planning_problems_timed_out": sum(1 for row in policy_stats if row["timed_out"]),
                        "n_optic_plan_outputs_parsed": sum(row["n_complete_plans_parsed"] for row in policy_stats),
                        "n_unique_candidate_orderings": len(plan_candidates),
                        "n_candidate_orderings_replayed_under_all_60_policies": len(scored),
                        "n_architecture_states_measured": len(evaluator.records) + 1,
                        "search_space_size": ALL_PERMUTATIONS,
                        "selected_score": best_score,
                        "selected_source_policy_ids": sorted(plan_candidates[best_sequence]),
                        "selection_weights": {"coverage": args.w_coverage, "path": args.w_path},
                        "policy_runs": policy_stats,
                    },
                    "n_best_orderings": 1,
                    "best_ordering": best_record,
                    # Convenience fields for a lightweight downstream loader.
                    "sequence_service_ids": best_record["sequence_service_ids"],
                    "sequence_service_names": best_record["sequence_service_names"],
                }
                results["runtimes"] = {
                    key: results["runtimes"][key]
                    for key in [runtime_item["runtime"] for runtime_item in RUNTIMES]
                    if key in results["runtimes"]
                }
                atomic_write_json(output_path, results)
                print(f"\n{runtime_id}: selected {' -> '.join(best_record['sequence_service_ids'])}; "
                      f"coverage={best_record['mean_final_coverage']:.4f}, "
                      f"path_cost={best_record['mean_cumulative_quality_exposure']:.6f}, "
                      f"scalar_score={best_score:.6f}", flush=True)
            finally:
                deployed = evaluator.deployed_state()
                if deployed is not None:
                    try:
                        shutdown(*config_for_state(deployed), runtime, args.shutdown_script)
                    except Exception as exc:
                        print(f"⚠️ Runtime cleanup failed for {runtime_id}: {exc}", flush=True)
    finally:
        cache_file.close()
        planner_log.close()

    atomic_write_json(output_path, results)
    print(f"\nPBAE ordering JSON: {output_path}", flush=True)
    print(f"Architecture measurement cache: {cache_path}", flush=True)
    print(f"Planner execution log: {planner_runs_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="pbae_optic_B1_results")
    parser.add_argument("--runtime-ids", default="", help="Optional subset, e.g. C1,C2; default runs C1..C8")
    parser.add_argument("--policy-ids", default="",
                        help="Optional comma-separated subset for a planner smoke test, e.g. L90_QA100")
    parser.add_argument("--optic-command", default="optic-clp",
                        help="OPTIC-CLP executable or command prefix; do not add -N (which skips cost optimization)")
    parser.add_argument("--planner-timeout-seconds", type=int, default=120,
                        help="Per-policy OPTIC timeout; returned complete plans are kept if timeout occurs")
    parser.add_argument("--experiment-timeout-seconds", type=int, default=7200)
    parser.add_argument("--runs-per-state", type=int, default=1,
                        help="Pilot measurements per architecture subset; final pipeline uses its full run count")
    parser.add_argument("--slo-pp", type=float, default=SLO_FAILURE_PP)
    parser.add_argument("--rate-scale", choices=("fraction", "percent"), default="fraction")
    parser.add_argument("--latency-scale", type=float, default=150.0)
    parser.add_argument("--qa-scale", type=float, default=10.0)
    parser.add_argument("--failure-scale", type=float, default=2.0)
    parser.add_argument("--w-l", type=float, default=1.0 / 3.0)
    parser.add_argument("--w-qa", type=float, default=1.0 / 3.0)
    parser.add_argument("--w-f", type=float, default=1.0 / 3.0)
    parser.add_argument("--w-coverage", type=float, default=0.5,
                        help="Weight on (1 - mean final coverage) in the single PBAE plan metric")
    parser.add_argument("--w-path", type=float, default=0.5,
                        help="Weight on mean cumulative SBESO quality exposure in the single PBAE plan metric")
    parser.add_argument("--fresh", action="store_true", help="Delete prior output, planner log and measurement cache")
    parser.add_argument("--rerun-completed", action="store_true", help="Recompute runtimes already present in output JSON")
    parser.add_argument("--keep-pddl", action="store_true", help="Keep every per-policy problem PDDL for inspection")
    parser.add_argument("--deploy-script", default="./deploy-local.sh")
    parser.add_argument("--shutdown-script", default="./shutdown-local.sh")
    parser.add_argument("--runner-module", default="refactored_architecture.google_ms.exp_runner_auto")
    parser.add_argument("--experiment-cwd", default="../..")
    parser.add_argument("--target", default="checkout_service")
    parser.add_argument("--migration-order-label", default="Ranked")
    args = parser.parse_args()

    if args.runs_per_state < 1 or args.planner_timeout_seconds < 1 or args.experiment_timeout_seconds < 1:
        parser.error("runs-per-state and timeout values must be >= 1")
    if min(args.latency_scale, args.qa_scale, args.failure_scale) <= 0:
        parser.error("quality normalization scales must be positive")
    if min(args.w_l, args.w_qa, args.w_f) < 0 or (args.w_l + args.w_qa + args.w_f) <= 0:
        parser.error("SBESO quality weights must be non-negative and at least one positive")
    quality_weight_sum = args.w_l + args.w_qa + args.w_f
    args.w_l /= quality_weight_sum
    args.w_qa /= quality_weight_sum
    args.w_f /= quality_weight_sum
    if args.w_coverage < 0 or args.w_path < 0 or (args.w_coverage + args.w_path) <= 0:
        parser.error("PBAE objective weights must be non-negative and at least one positive")
    objective_weight_sum = args.w_coverage + args.w_path
    args.w_coverage /= objective_weight_sum
    args.w_path /= objective_weight_sum
    if args.slo_pp <= 0:
        parser.error("--slo-pp must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
