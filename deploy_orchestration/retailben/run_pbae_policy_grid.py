#!/usr/bin/env python3
"""Run the live B2/RetailBen 60-policy grid under PBAE migration orders per runtime.

Adapted from the B2 random-order runner. The active B2 set is s2..s10
(Notification s1 is excluded). For each runtime (C1..C8), the ordering is read
from the PBAE JSON file, and all 60 (epsilon_L, tau_QA) policies are run
independently for that ordering and runtime configuration.

Outputs: runs.csv, steps.csv, endpoints.csv, endpoint_runs.csv, orderings.csv,
and run_manifest.json. CSV degradations: dL in %, dQA and dF in percentage
points. All measurements come from the live exp_runner_auto.py pipeline.

The wrapper assumes 5,000 requests per experiment because the original B2
runner constructs its metrics with total_trials=5000. Verify that the actual
exp_runner_auto.py implementation sends 5,000 requests.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Active B2 services, in the explicit ranked list order supplied by the user.
# Notification (s1) is omitted because it is commented out in the B2 runner.
SERVICE_ROWS = [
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
SERVICE_IDS = [row[0] for row in SERVICE_ROWS]
SERVICE_ID_SET = set(SERVICE_IDS)
ALL_B2_KNOWN_IDS = {"s1", *SERVICE_ID_SET}
ALL_SERVICES = [row[1] for row in SERVICE_ROWS]
ROW_BY_ID = {row[0]: row for row in SERVICE_ROWS}

# Metric-table order from the supplied B2 source. This differs from SERVICE_ROWS.
METRIC_ENDPOINT_ORDER = [
    "pricing_service:8002", "product_catalog_service:8008",
    "inventory_service:8001", "shopping_cart_service:8003",
    "payment_service:8007", "order_service:8000",
    "subscription_service:8010", "procurement_service:8009",
    "shipment_service:8006",
]
FANOUT = [0, 2, 1, 0, 1, 7, 1, 1, 1]
BC = [0, 0.05, 0.22, 0, 0, 0.7, 0.016, 0, 0]
C_CYC = [10, 22, 10, 18, 10, 16, 12, 36, 33]
C_COG = [8, 18, 14, 14, 6, 28, 10, 26, 30]
WEIGHTS = (0.2, 0.2, 0.2, 0.2, 0.2)

if not (len(METRIC_ENDPOINT_ORDER) == len(FANOUT) == len(BC) == len(C_CYC) == len(C_COG)):
    raise ValueError("B2 metric arrays have inconsistent lengths")
if set(METRIC_ENDPOINT_ORDER) != set(ALL_SERVICES):
    raise ValueError("Metric endpoint order does not match the active B2 service set")


def normalized(values: list[float], index: int) -> float:
    total = sum(values)
    return values[index] / total if total else 0.0


SCORE_BY_ENDPOINT = {}
for i, endpoint in enumerate(METRIC_ENDPOINT_ORDER):
    SCORE_BY_ENDPOINT[endpoint] = (
        WEIGHTS[0] * normalized(FANOUT, i)
        + WEIGHTS[1] * normalized(BC, i)
        + WEIGHTS[2] * normalized(C_CYC, i)
        + WEIGHTS[3] * normalized(C_COG, i)
        + WEIGHTS[4] * 0.0
    )
SERVICE_SCORE = {sid: SCORE_BY_ENDPOINT[endpoint]
                 for sid, endpoint, _agent, _name in SERVICE_ROWS}

LATENCY_THRESHOLDS = list(range(40, 151, 10))
QA_THRESHOLDS = [90.0, 92.5, 95.0, 97.5, 100.0]
EPSILON_SLO_PP = 2.0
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


def load_pbae_orders_by_runtime(
    orderings_path: str | Path,
    runtime_ids: list[str],
) -> dict[str, list[list[str]]]:
    """Load per-runtime PBAE orderings from JSON, filtering s1 to match active B2 s2..s10."""
    path = Path(orderings_path)
    if not path.exists():
        raise FileNotFoundError(f"PBAE orderings JSON not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    runtimes_block = data.get("runtimes")
    if not isinstance(runtimes_block, dict):
        raise ValueError(f"Invalid JSON in {path}: missing 'runtimes' object.")

    orders_by_runtime: dict[str, list[list[str]]] = {}
    for rid in runtime_ids:
        rt_entry = runtimes_block.get(rid)
        if not isinstance(rt_entry, dict):
            raise KeyError(f"Runtime '{rid}' not found in {path}['runtimes'].")

        raw_seq = rt_entry.get("sequence_service_ids")
        if not isinstance(raw_seq, list) or not raw_seq:
            raise ValueError(
                f"No 'sequence_service_ids' found for runtime '{rid}' in {path}."
            )

        seq = [str(sid) for sid in raw_seq]
        unknown = set(seq) - ALL_B2_KNOWN_IDS
        if unknown or len(seq) != len(set(seq)):
            raise ValueError(
                f"Invalid or duplicate service IDs for runtime '{rid}' in {path}: {seq}"
            )
        active_seq = [sid for sid in seq if sid in SERVICE_ID_SET]
        if set(active_seq) != SERVICE_ID_SET or len(active_seq) != len(SERVICE_IDS):
            raise ValueError(
                f"Ordering for runtime '{rid}' does not cover active B2 services "
                f"{SERVICE_IDS}: got {active_seq}"
            )
        orders_by_runtime[rid] = [active_seq]

    return orders_by_runtime


def ranked_services_for(order: list[str]) -> list[list[Any]]:
    """Return [service endpoint, risk score] pairs in the PBAE migration order."""
    return [[ROW_BY_ID[sid][1], SERVICE_SCORE[sid]] for sid in order]


def state_key(state: set[str] | frozenset[str]) -> str:
    """Canonical state is independent of the migration path."""
    return "+".join(sid for sid in SERVICE_IDS if sid in state)


def config_for_state(state: set[str] | frozenset[str]) -> tuple[list[str], list[str]]:
    services = [endpoint for sid, endpoint, _agent, _name in SERVICE_ROWS if sid not in state]
    agents = [agent for sid, _endpoint, agent, _name in SERVICE_ROWS if sid in state]
    return services, agents


def deploy(services: list[str], agents: list[str], runtime: dict, script: str, cwd: str) -> None:
    command = [script, f"services={','.join(services)}", f"agents={','.join(agents)}",
               f"model={runtime['model']}", f"temperature={runtime['temperature']}"]
    print("\n🚀 Deploying:", command, flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def shutdown(services: list[str], agents: list[str], runtime: dict, script: str, cwd: str) -> None:
    script_path = Path(cwd) / script
    if not script_path.exists() and not Path(script).is_absolute():
        print(f"⚠️ {script} not found under {cwd}; skipping shutdown", flush=True)
        return
    command = [script, f"services={','.join(services)}", f"agents={','.join(agents)}",
               f"model={runtime['model']}", f"temperature={runtime['temperature']}"]
    print("\n🧹 Shutting down:", command, flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def parse_payload(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    found = []
    for i, char in enumerate(text):
        if char == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                if isinstance(obj, dict):
                    found.append(obj)
            except json.JSONDecodeError:
                continue
    if not found:
        raise ValueError("exp_runner_auto.py emitted no JSON object; stdout tail:\n" + text[-3000:])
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
            if details.get(key) is not None:
                try:
                    value = float(details[key])
                    if math.isfinite(value):
                        return value
                except (TypeError, ValueError):
                    continue
        raise KeyError(f"Missing {label}; metric keys found: {list(details)}")

    return {
        "p95_latency": pick(("p95_latency", "latency_p95", "p95"), "p95_latency"),
        "qa_inconsistency_rate": pick(("qa_inconsistency_rate", "qa_failure_rate", "inconsistency_rate"), "qa_inconsistency_rate"),
        "failure_rate": pick(("failure_rate", "slo_failure_rate", "request_failure_rate"), "failure_rate"),
    }


def as_pp(value: float, rate_scale: str) -> float:
    return value * 100.0 if rate_scale == "fraction" else value


def as_runner_rate(value_pp: float, rate_scale: str) -> float:
    return value_pp / 100.0 if rate_scale == "fraction" else value_pp


def deltas(raw: dict[str, float], baseline: dict[str, float], rate_scale: str) -> dict[str, float]:
    if baseline["p95_latency"] <= 0:
        raise ValueError(f"Invalid baseline p95 latency: {baseline['p95_latency']}")
    return {
        "dL": 100.0 * (raw["p95_latency"] - baseline["p95_latency"]) / baseline["p95_latency"],
        "dQA": as_pp(raw["qa_inconsistency_rate"], rate_scale) - as_pp(baseline["qa_inconsistency_rate"], rate_scale),
        "dF": as_pp(raw["failure_rate"], rate_scale) - as_pp(baseline["failure_rate"], rate_scale),
    }


def run_experiment(*, services: list[str], agents: list[str], runtime: dict, step: int,
                   target: str, previous: str, epsilon_l_absolute: float,
                   allowed_qa_pp: float, rate_scale: str,
                   ranked_services: list[list[Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Call RetailBen's exp_runner_auto.py using its existing positional CLI."""
    command = [
        sys.executable, args.runner_script, args.migration_order_label,
        PREDICATE_MODE, str(step), ",".join(services), ",".join(agents),
        str(epsilon_l_absolute), str(as_runner_rate(allowed_qa_pp, rate_scale)),
        str(as_runner_rate(EPSILON_SLO_PP, rate_scale)), GOVERNANCE_POLICY,
        target, previous, str(TEMPORAL_PROPAGATION), str(ranked_services),
        str(runtime["temperature"]), str(runtime["model"]), str(runtime["concurrency"]),
    ]
    print(f"\n🧪 RetailBen exp_runner step={step}, target={target}, runtime={runtime['runtime']}", flush=True)
    proc = subprocess.run(command, cwd=args.experiment_cwd, capture_output=True,
                          text=True, check=False, timeout=args.timeout_seconds)
    if proc.returncode != 0:
        raise RuntimeError(
            f"exp_runner_auto.py exited {proc.returncode}\nstdout:\n{proc.stdout[-2500:]}\n"
            f"stderr:\n{proc.stderr[-2500:]}"
        )
    if proc.stderr.strip():
        print("⚠️ exp_runner stderr:\n" + proc.stderr[-1500:], flush=True)
    payload = parse_payload(proc.stdout)
    payload_metrics(payload)
    return payload


class CsvSink:
    def __init__(self, path: Path, fields: list[str], append: bool = False):
        has_header = append and path.exists() and path.stat().st_size > 0
        self.file = path.open("a" if append else "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=fields, extrasaction="ignore")
        if not has_header:
            self.writer.writeheader()
        self.file.flush()

    def write(self, row: dict[str, Any]) -> None:
        self.writer.writerow(row)
        self.file.flush()

    def close(self) -> None:
        self.file.close()


RUN_FIELDS = ["runtime", "model", "temperature", "concurrency", "order_id", "order_sequence",
              "state", "run", "dL", "dQA", "dF", "p95_latency", "qa_inconsistency_rate",
              "failure_rate", "requests_per_experiment", "measurement_role", "source_order_id"]
STEP_FIELDS = ["runtime", "model", "temperature", "concurrency", "order_id", "order_sequence",
               "policy", "epsilon_L", "tau_QA", "epsilon_SLO", "t", "batch", "service_name",
               "service_endpoint", "prev", "candidate", "accepted_online", "decision_type",
               "decision_reason", "dL", "dQA", "dF", "p95_latency", "qa_inconsistency_rate",
               "failure_rate", "allowed_QA_degradation_pp", "n_state_runs"]
ENDPOINT_RUN_FIELDS = ["runtime", "model", "temperature", "concurrency", "order_id", "order_sequence",
                       "policy", "epsilon_L", "tau_QA", "epsilon_SLO", "endpoint_run", "final_state",
                       "n_agentified_services", "final_services", "final_agents", "dL", "dQA", "dF",
                       "p95_latency", "qa_inconsistency_rate", "failure_rate", "requests_per_experiment"]
ENDPOINT_FIELDS = ["runtime", "model", "temperature", "concurrency", "order_id", "order_sequence",
                   "policy", "epsilon_L", "tau_QA", "epsilon_SLO", "final_state", "n_agentified_services",
                   "final_services", "final_agents", "endpoint_dL", "endpoint_dQA", "endpoint_dF",
                   "endpoint_p95_latency", "endpoint_qa_inconsistency_rate", "endpoint_failure_rate",
                   "endpoint_runs"]
ORDER_FIELDS = ["runtime", "order_id", "order_sequence", "position", "service_id", "service_name",
                "service_endpoint", "agent_endpoint", "risk_score"]


def median_raw(rows: list[dict[str, float]]) -> dict[str, float]:
    return {k: float(statistics.median(row[k] for row in rows))
            for k in ("p95_latency", "qa_inconsistency_rate", "failure_rate")}


def median_delta(rows: list[dict[str, float]], baseline: dict[str, float], scale: str) -> dict[str, float]:
    run_deltas = [deltas(row, baseline, scale) for row in rows]
    return {k: float(statistics.median(row[k] for row in run_deltas)) for k in ("dL", "dQA", "dF")}


def accept(summary: dict[str, float], epsilon_l: float, tau_qa: float,
           baseline_qa_pp: float) -> tuple[bool, str]:
    failed = []
    if summary["dL"] > epsilon_l:
        failed.append("LATENCY")
    if baseline_qa_pp + summary["dQA"] > 100.0 - tau_qa:
        failed.append("QA")
    if summary["dF"] > EPSILON_SLO_PP:
        failed.append("FAILURE")
    return not failed, ("ALL_PREDICATES_SATISFIED" if not failed else "+".join(failed))


def write_orderings(path: Path, orders_by_runtime: dict[str, list[list[str]]], append: bool = False) -> None:
    has_header = append and path.exists() and path.stat().st_size > 0
    with path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ORDER_FIELDS)
        if not has_header:
            writer.writeheader()
        for rid, orders in orders_by_runtime.items():
            for order_id, order in enumerate(orders, start=1):
                sequence = ">".join(order)
                for position, sid in enumerate(order, start=1):
                    _sid, endpoint, agent, name = ROW_BY_ID[sid]
                    writer.writerow({
                        "runtime": rid,
                        "order_id": order_id,
                        "order_sequence": sequence,
                        "position": position,
                        "service_id": sid,
                        "service_name": name,
                        "service_endpoint": endpoint,
                        "agent_endpoint": agent,
                        "risk_score": SERVICE_SCORE[sid],
                    })


def run_grid(args: argparse.Namespace) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runtime_list = RUNTIMES
    if args.runtime_ids:
        wanted = set(args.runtime_ids.split(","))
        unknown = wanted - {r["runtime"] for r in RUNTIMES}
        if unknown:
            raise ValueError(f"Unknown runtime IDs: {sorted(unknown)}")
        runtime_list = [r for r in RUNTIMES if r["runtime"] in wanted]

    policies = [(l, q) for l in LATENCY_THRESHOLDS for q in QA_THRESHOLDS]
    if args.policy_limit is not None:
        policies = policies[:args.policy_limit]
    if not policies:
        raise ValueError("No policies selected")

    orders_by_runtime = load_pbae_orders_by_runtime(
        orderings_path=args.orderings_json,
        runtime_ids=[r["runtime"] for r in runtime_list],
    )
    for r in runtime_list:
        rid = r["runtime"]
        rt_orders = orders_by_runtime[rid]
        print(f"B2 PBAE orders for {rid} ({len(rt_orders)} ordering):", flush=True)
        for oid, order in enumerate(rt_orders, start=1):
            names = [ROW_BY_ID[sid][3] for sid in order]
            print(f"  P{oid}: {'>'.join(order)} ({' > '.join(names)})", flush=True)
    write_orderings(out / "orderings.csv", orders_by_runtime, append=args.append)

    sinks = {
        "runs": CsvSink(out / "runs.csv", RUN_FIELDS, args.append),
        "steps": CsvSink(out / "steps.csv", STEP_FIELDS, args.append),
        "endpoints": CsvSink(out / "endpoints.csv", ENDPOINT_FIELDS, args.append),
        "endpoint_runs": CsvSink(out / "endpoint_runs.csv", ENDPOINT_RUN_FIELDS, args.append),
    }
    manifest = {
        "created_unix": time.time(),
        "benchmark": "B2_RetailBen",
        "method": "PBAE",
        "orderings_json": str(Path(args.orderings_json)),
        "requests_per_experiment_assumed": REQUESTS_PER_EXPERIMENT,
        "active_services": [{"id": sid, "endpoint": endpoint, "agent": agent,
                             "name": name, "risk_score": SERVICE_SCORE[sid]}
                            for sid, endpoint, agent, name in SERVICE_ROWS],
        "notification_s1_included": False,
        "latency_thresholds_pct": LATENCY_THRESHOLDS,
        "minimum_QA_thresholds_pct": QA_THRESHOLDS,
        "failure_threshold_pp": EPSILON_SLO_PP,
        "runs_per_state": args.runs_per_state,
        "endpoint_replicates": args.endpoint_replicates,
        "rate_scale": args.rate_scale,
        "cache_scope": args.cache_scope,
        "runtimes": runtime_list,
        "policies_per_order_runtime": len(policies),
        "migration_order_kind": "pbae_json",
        "migration_order_label_sent_to_runner": args.migration_order_label,
        "temporal_propagation": TEMPORAL_PROPAGATION,
        "orders_by_runtime": {
            rid: [
                {
                    "order_id": i,
                    "order_sequence": ">".join(o),
                    "service_ids": o,
                    "service_names": [ROW_BY_ID[s][3] for s in o],
                }
                for i, o in enumerate(rt_orders, start=1)
            ]
            for rid, rt_orders in orders_by_runtime.items()
        },
        "gate": "median dL <= epsilon_L; baseline QA pp + median dQA <= 100-tau_QA; median dF <= 2 pp",
        "note": "Verify exp_runner_auto.py sends 5000 requests; Notification s1 is excluded.",
    }
    manifest_name = "run_manifest.json" if not args.append else f"run_manifest_{int(time.time())}.json"
    (out / manifest_name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    try:
        for runtime in runtime_list:
            rid = runtime["runtime"]
            orders = orders_by_runtime[rid]
            meta = {"runtime": rid, "model": runtime["model"],
                    "temperature": runtime["temperature"], "concurrency": runtime["concurrency"]}
            print("\n" + "=" * 88 + f"\nRUNTIME {rid}: {runtime}\n" + "=" * 88, flush=True)

            # One common baseline per runtime, shared by the PBAE ordering in that runtime.
            deploy(ALL_SERVICES.copy(), [], runtime, args.deploy_script, args.deploy_cwd)
            baseline_rows = []
            baseline_ranked = ranked_services_for(orders[0])
            for _ in range(args.runs_per_state):
                payload = run_experiment(
                    services=ALL_SERVICES.copy(), agents=[], runtime=runtime, step=0,
                    target=args.baseline_target, previous="N/A", epsilon_l_absolute=1e9,
                    allowed_qa_pp=100.0, rate_scale=args.rate_scale,
                    ranked_services=baseline_ranked, args=args)
                baseline_rows.append(payload_metrics(payload))
            baseline = median_raw(baseline_rows)
            baseline_qa_pp = as_pp(baseline["qa_inconsistency_rate"], args.rate_scale)
            for rep, raw in enumerate(baseline_rows, start=1):
                sinks["runs"].write({**meta, "order_id": "", "order_sequence": "",
                    "state": "", "run": rep, **deltas(raw, baseline, args.rate_scale), **raw,
                    "requests_per_experiment": REQUESTS_PER_EXPERIMENT, "measurement_role": "BASELINE",
                    "source_order_id": ""})
            print(f"Baseline: p95={baseline['p95_latency']:.5f}s, QA={baseline['qa_inconsistency_rate']}, "
                  f"failure={baseline['failure_rate']}", flush=True)

            runtime_cache: dict[frozenset[str], list[dict[str, float]]] = {frozenset(): baseline_rows}
            cache_source_order: dict[frozenset[str], int | str] = {frozenset(): "BASELINE"}
            last_services, last_agents = ALL_SERVICES.copy(), []

            for order_id, order in enumerate(orders, start=1):
                order_sequence = ">".join(order)
                ranked = ranked_services_for(order)
                order_meta = {**meta, "order_id": order_id, "order_sequence": order_sequence}
                state_cache = runtime_cache if args.cache_scope == "runtime" else {frozenset(): baseline_rows}
                source_cache = cache_source_order if args.cache_scope == "runtime" else {frozenset(): "BASELINE"}
                print("\n" + "-" * 88 + f"\n{rid} / ORDER {order_id}: {order_sequence}\n" + "-" * 88, flush=True)

                for epsilon_l, tau_qa in policies:
                    policy = f"CRI_L{epsilon_l}_QA{tau_qa:.1f}"
                    committed: set[str] = set()
                    previous_decision = "N/A"
                    print(f"\n--- {rid} / order {order_id} / {policy} ---", flush=True)

                    for step, sid in enumerate(order, start=1):
                        _sid, endpoint, _agent, service_name = ROW_BY_ID[sid]
                        previous_state = frozenset(committed)
                        candidate = frozenset(committed | {sid})
                        candidate_services, candidate_agents = config_for_state(candidate)
                        needs_measurement = candidate not in state_cache or args.no_state_cache

                        if needs_measurement:
                            deploy(candidate_services, candidate_agents, runtime,
                                   args.deploy_script, args.deploy_cwd)
                            observations = []
                            for rep in range(1, args.runs_per_state + 1):
                                payload = run_experiment(
                                    services=candidate_services, agents=candidate_agents,
                                    runtime=runtime, step=step, target=endpoint.split(":")[0],
                                    previous=previous_decision,
                                    epsilon_l_absolute=baseline["p95_latency"] * (1.0 + epsilon_l / 100.0),
                                    allowed_qa_pp=100.0 - tau_qa, rate_scale=args.rate_scale,
                                    ranked_services=ranked, args=args)
                                raw = payload_metrics(payload)
                                observations.append(raw)
                                sinks["runs"].write({
                                    **order_meta, "state": state_key(candidate), "run": rep,
                                    **deltas(raw, baseline, args.rate_scale), **raw,
                                    "requests_per_experiment": REQUESTS_PER_EXPERIMENT,
                                    "measurement_role": "PBAE_ORDER_CANDIDATE",
                                    "source_order_id": order_id})
                            state_cache[candidate] = observations
                            source_cache[candidate] = order_id
                        else:
                            observations = state_cache[candidate]
                            if args.cache_scope == "runtime" and source_cache.get(candidate) != order_id:
                                for rep, raw in enumerate(observations, start=1):
                                    sinks["runs"].write({
                                        **order_meta, "state": state_key(candidate), "run": rep,
                                        **deltas(raw, baseline, args.rate_scale), **raw,
                                        "requests_per_experiment": REQUESTS_PER_EXPERIMENT,
                                        "measurement_role": "REUSED_RUNTIME_CACHE",
                                        "source_order_id": source_cache.get(candidate, "UNKNOWN")})

                        run_deltas = [deltas(raw, baseline, args.rate_scale) for raw in observations]
                        summary = {key: float(statistics.median(d[key] for d in run_deltas))
                                   for key in ("dL", "dQA", "dF")}
                        raw_median = median_raw(observations)
                        accepted, reason = accept(summary, epsilon_l, tau_qa, baseline_qa_pp)
                        sinks["steps"].write({
                            **order_meta, "policy": policy,
                            "epsilon_L": epsilon_l, "tau_QA": tau_qa, "epsilon_SLO": EPSILON_SLO_PP,
                            "t": step, "batch": sid, "service_name": service_name,
                            "service_endpoint": endpoint, "prev": state_key(previous_state),
                            "candidate": state_key(candidate), "accepted_online": accepted,
                            "decision_type": "PBAE_ORDER_GATE", "decision_reason": reason,
                            **summary, **raw_median,
                            "allowed_QA_degradation_pp": 100.0 - tau_qa,
                            "n_state_runs": len(observations)})

                        if accepted:
                            committed.add(sid)
                            previous_decision = "ACCEPTED"
                        else:
                            previous_decision = "REJECTED"
                        print(f"step {step:02d} {sid}/{service_name}: {'ACCEPT' if accepted else 'REJECT'} "
                              f"{reason}; dL={summary['dL']:.2f}%, dQA={summary['dQA']:.3f}pp, "
                              f"dF={summary['dF']:.3f}pp; committed={state_key(committed)}", flush=True)

                    # Fresh independent experiment of each policy's final endpoint.
                    final_state = frozenset(committed)
                    final_services, final_agents = config_for_state(final_state)
                    last_services, last_agents = final_services, final_agents
                    deploy(final_services, final_agents, runtime, args.deploy_script, args.deploy_cwd)
                    endpoint_rows = []
                    for rep in range(1, args.endpoint_replicates + 1):
                        payload = run_experiment(
                            services=final_services, agents=final_agents, runtime=runtime,
                            step=len(SERVICE_ROWS) + 1, target=args.endpoint_target,
                            previous=previous_decision,
                            epsilon_l_absolute=baseline["p95_latency"] * (1.0 + epsilon_l / 100.0),
                            allowed_qa_pp=100.0 - tau_qa, rate_scale=args.rate_scale,
                            ranked_services=ranked, args=args)
                        raw = payload_metrics(payload)
                        endpoint_rows.append(raw)
                        sinks["endpoint_runs"].write({
                            **order_meta, "policy": policy,
                            "epsilon_L": epsilon_l, "tau_QA": tau_qa, "epsilon_SLO": EPSILON_SLO_PP,
                            "endpoint_run": rep, "final_state": state_key(final_state),
                            "n_agentified_services": len(final_state),
                            "final_services": ";".join(final_services),
                            "final_agents": ";".join(final_agents),
                            **deltas(raw, baseline, args.rate_scale), **raw,
                            "requests_per_experiment": REQUESTS_PER_EXPERIMENT})
                    endpoint_delta = median_delta(endpoint_rows, baseline, args.rate_scale)
                    endpoint_raw = median_raw(endpoint_rows)
                    sinks["endpoints"].write({
                        **order_meta, "policy": policy,
                        "epsilon_L": epsilon_l, "tau_QA": tau_qa, "epsilon_SLO": EPSILON_SLO_PP,
                        "final_state": state_key(final_state),
                        "n_agentified_services": len(final_state),
                        "final_services": ";".join(final_services),
                        "final_agents": ";".join(final_agents),
                        "endpoint_dL": endpoint_delta["dL"],
                        "endpoint_dQA": endpoint_delta["dQA"],
                        "endpoint_dF": endpoint_delta["dF"],
                        "endpoint_p95_latency": endpoint_raw["p95_latency"],
                        "endpoint_qa_inconsistency_rate": endpoint_raw["qa_inconsistency_rate"],
                        "endpoint_failure_rate": endpoint_raw["failure_rate"],
                        "endpoint_runs": len(endpoint_rows)})
                    print(f"ENDPOINT {rid}/P{order_id}/{policy}: {state_key(final_state)}, "
                          f"dL={endpoint_delta['dL']:.2f}%, dQA={endpoint_delta['dQA']:.3f}pp, "
                          f"dF={endpoint_delta['dF']:.3f}pp", flush=True)

            try:
                shutdown(last_services, last_agents, runtime, args.shutdown_script, args.deploy_cwd)
            except Exception as exc:
                print(f"⚠️ Runtime cleanup failed for {rid}: {exc}", flush=True)
    finally:
        for sink in sinks.values():
            sink.close()

    print("\nCompleted B2 PBAE policy grid. Outputs:")
    for name in ("runs.csv", "steps.csv", "endpoints.csv", "endpoint_runs.csv", "orderings.csv", manifest_name):
        print(f"  {out / name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--orderings-json",
        default="pbae_optic_B2_results/pbae_optic_B2_orderings_compact.json",
        help="Path to PBAE JSON file containing per-runtime sequence_service_ids",
    )
    parser.add_argument("--out-dir", default="B2_pbae_order_grid_results")
    parser.add_argument("--runtime-ids", default="", help="Optional subset: C1,C2,...,C8")
    parser.add_argument("--policy-limit", type=int, default=None, help="First N policies per order; smoke tests only")
    parser.add_argument("--runs-per-state", type=int, default=1)
    parser.add_argument("--endpoint-replicates", type=int, default=1)
    parser.add_argument("--rate-scale", choices=("fraction", "percent"), default="fraction")
    parser.add_argument("--cache-scope", choices=("order", "runtime"), default="order")
    parser.add_argument("--no-state-cache", action="store_true")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--migration-order-label", default="Ranked",
                        help="First positional argument required by the existing B2 runner")
    parser.add_argument("--deploy-script", default="./deploy-local.sh")
    parser.add_argument("--shutdown-script", default="./shutdown-local.sh")
    parser.add_argument("--deploy-cwd", default=".")
    parser.add_argument("--runner-script", default="exp_runner_auto.py")
    parser.add_argument("--experiment-cwd", default="../../refactored_architecture/retailben")
    parser.add_argument("--baseline-target", default="order_service")
    parser.add_argument("--endpoint-target", default="order_service")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    args = parser.parse_args()
    if args.runs_per_state < 1 or args.endpoint_replicates < 1:
        parser.error("--runs-per-state and --endpoint-replicates must be >= 1")
    if args.policy_limit is not None and args.policy_limit < 1:
        parser.error("--policy-limit must be >= 1")
    if args.timeout_seconds < 1:
        parser.error("--timeout-seconds must be positive")
    return args


if __name__ == "__main__":
    run_grid(parse_args())