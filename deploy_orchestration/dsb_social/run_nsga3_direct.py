#!/usr/bin/env python3
"""Direct NSGA-III search over hybrid architectures of B3 (social-network benchmark).

Direct search-based optimization baseline of the paper: instead of governed incremental migration,
NSGA-III searches the 2^N - 1 = 4,095 non-empty hybrid service/agent configurations of B3 (N = 12)
directly, with no intermediate acceptance gates. Every candidate architecture is deployed and measured
live (deploy script + python3 -m <runner module>); nothing is synthesized.

Problem (paper Eq. 8), for each runtime condition rho (C1..C8):
    minimize  [ dL_p95(A), dQA(A), -C_Ag(A) ]
    s.t.      dF(A) < eps_SLO            (eps_SLO = 2 pp by default)
with x in {0,1}^12 (x_i = 1: service s_i is agentified), x != 0. dL is the % p95-latency inflation vs the
microservice baseline A_MS, dQA the QA inconsistency increase in pp, dF the failure-rate increase in pp,
C_Ag = |X| / N. Each architecture is measured --runs-per-state times (medians are used) and each unique
architecture is measured once per runtime (cached), so the search never repeats a state.

REQUIRED for live runs: --runner-module (the module of your B3 experiment runner, invoked as
python3 -m <module> with the same positional contract as the B1/B2 runners).

python3 run_nsga3_direct.py --runner-module <your B3 runner module> \
    --direct-set final-population --out-dir direct_optimization_results


Outputs (in --out-dir):
  direct_nsga3_B3_architectures.json  Final optimized architectures per runtime: the approximated Pareto
                                      set (non-dominated feasible architectures among everything evaluated),
                                      baseline, and search statistics. Compatible with
                                      compare_direct_vs_original_b1.py (--benchmark B3).
  fig5b_B3_direct_nsga3.png / .pdf    Figure 5b for B3: only the NSGA-III Pareto sets, one panel per runtime
                                      (x = QA deviation, y = latency inflation, colour = coverage).
  evaluations.jsonl                   Raw per-run measurements of every deployed architecture. Re-running into
                                      the same --out-dir resumes from it. --fresh discards it.

Requires: numpy, matplotlib, pymoo (pip install pymoo matplotlib numpy).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------- B3 definition
# (id, service endpoint, agent endpoint, display name) in the order s1..s12 given for B3.
SERVICE_ROWS = [
    ("s1", "media_service:9091", "media_agent:9091", "Media"),
    ("s2", "user_mention_service:9093", "user_mention_agent:9093", "UserMention"),
    ("s3", "unique_id_service:9090", "unique_id_agent:9090", "UniqueId"),
    ("s4", "url_shorten_service:9092", "url_shorten_agent:9092", "UrlShorten"),
    ("s5", "social_graph_service:9097", "social_graph_agent:9097", "SocialGraph"),
    ("s6", "post_storage_service:9096", "post_storage_agent:9096", "PostStorage"),
    ("s7", "user_timeline_service:9098", "user_timeline_agent:9098", "UserTimeline"),
    ("s8", "home_timeline_service:9099", "home_timeline_agent:9099", "HomeTimeline"),
    ("s9", "write_home_timeline_service:8999", "write_home_timeline_agent:8999", "WriteHomeTimeline"),
    ("s10", "user_service:9094", "user_agent:9094", "User"),
    ("s11", "text_service:9095", "text_agent:9095", "Text"),
    ("s12", "compose_post_service:9100", "compose_post_agent:9100", "ComposePost"),
]
SERVICE_IDS = [r[0] for r in SERVICE_ROWS]
N_SERVICES = len(SERVICE_ROWS)
SEARCH_SPACE_SIZE = 2 ** N_SERVICES - 1
ALL_SERVICES = [r[1] for r in SERVICE_ROWS]
ROW_BY_ID = {r[0]: r for r in SERVICE_ROWS}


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


# ------------------------------------------------------------- deployment / runner
def state_key(state) -> str:
    return "+".join(s for s in SERVICE_IDS if s in state)


def config_for_state(state) -> tuple[list[str], list[str]]:
    services = [endpoint for sid, endpoint, _, _ in SERVICE_ROWS if sid not in state]
    agents = [agent for sid, _, agent, _ in SERVICE_ROWS if sid in state]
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
        raise ValueError("experiment runner emitted no JSON object. stdout tail:\n" + text[-3000:])
    return found[-1]


def payload_metrics(payload: dict[str, Any]) -> dict[str, float]:
    details = payload.get("details")
    if not isinstance(details, dict):
        result = payload.get("result")
        details = result.get("details") if isinstance(result, dict) else None
    if not isinstance(details, dict):
        details = payload

    def pick(keys: tuple[str, ...], label: str) -> float:
        for k in keys:
            if k in details and details[k] is not None:
                try:
                    x = float(details[k])
                    if math.isfinite(x):
                        return x
                except (TypeError, ValueError):
                    pass
        raise KeyError(f"Missing numeric {label}; available metric keys: {list(details)}")

    return {
        "p95_latency": pick(("p95_latency", "latency_p95", "p95"), "p95_latency"),
        "qa_inconsistency_rate": pick(("qa_inconsistency_rate", "qa_failure_rate", "inconsistency_rate"), "qa_inconsistency_rate"),
        "failure_rate": pick(("failure_rate", "slo_failure_rate", "request_failure_rate"), "failure_rate"),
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
        "dQA": as_pp(raw["qa_inconsistency_rate"], rate_scale) - as_pp(baseline["qa_inconsistency_rate"], rate_scale),
        "dF": as_pp(raw["failure_rate"], rate_scale) - as_pp(baseline["failure_rate"], rate_scale),
    }


def median_raw(rows: list[dict[str, float]]) -> dict[str, float]:
    return {k: float(statistics.median(r[k] for r in rows)) for k in
            ("p95_latency", "qa_inconsistency_rate", "failure_rate")}


def median_delta(rows, baseline, scale) -> dict[str, float]:
    ds = [deltas(r, baseline, scale) for r in rows]
    return {k: float(statistics.median(d[k] for d in ds)) for k in ("dL", "dQA", "dF")}


def ranked_services_arg(args) -> list:
    """Placeholder [endpoint, score] list in the runner's format (unused by direct search itself)."""
    if args.ranked_services_json:
        return json.loads(Path(args.ranked_services_json).read_text(encoding="utf-8"))
    return [[r[1], 0.0] for r in SERVICE_ROWS]


def run_experiment(*, services, agents, runtime, step, args) -> dict[str, Any]:
    # Same positional contract as the existing runner. Direct search has no incremental step or
    # acceptance gate, so the gates are opened (as for the baseline run) and the runner only measures.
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
    print(f"🧪 Running experiment runner ({len(agents)} agents)", flush=True)
    proc = subprocess.run(cmd, cwd=args.experiment_cwd, capture_output=True,
                          text=True, check=False, timeout=args.timeout_seconds)
    if proc.returncode != 0:
        raise RuntimeError(
            f"experiment runner exited with code {proc.returncode}.\n"
            f"stdout tail:\n{proc.stdout[-2500:]}\nstderr tail:\n{proc.stderr[-2500:]}")
    if proc.stderr.strip():
        print("⚠️ runner stderr tail:\n" + proc.stderr[-1500:], flush=True)
    payload = parse_payload(proc.stdout)
    payload_metrics(payload)
    return payload


# --------------------------------------------------------------- live evaluator
class Evaluator:
    """Deploys + measures architectures for one runtime, caching every state."""

    def __init__(self, runtime: dict, args, cache: dict, cache_file):
        self.runtime = runtime
        self.args = args
        self.cache = cache
        self.cache_file = cache_file
        self.baseline: dict[str, float] | None = None
        self.deployed: frozenset | None = None
        self.records: dict[frozenset, dict] = {}

    def _runs(self, state: frozenset) -> list[dict[str, float]]:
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
            payload = run_experiment(services=services, agents=agents, runtime=self.runtime,
                                     step=0 if not state else 1, args=self.args)
            runs.append(payload_metrics(payload))
        self.cache[key] = runs
        self.cache_file.write(json.dumps({"runtime": rid, "state": key[1], "runs": runs}) + "\n")
        self.cache_file.flush()
        return runs

    def measure_baseline(self) -> dict[str, float]:
        self.baseline = median_raw(self._runs(frozenset()))
        print(f"Baseline medians: p95={self.baseline['p95_latency']:.5f}s, "
              f"QA-rate={self.baseline['qa_inconsistency_rate']}, "
              f"failure-rate={self.baseline['failure_rate']}", flush=True)
        return self.baseline

    def record(self, state: frozenset) -> dict:
        if state in self.records:
            return self.records[state]
        assert self.baseline is not None and state
        runs = self._runs(state)
        raw = median_raw(runs)
        d = median_delta(runs, self.baseline, self.args.rate_scale)
        ids = [s for s in SERVICE_IDS if s in state]
        rec = {
            "state": state_key(state), "service_ids": ids,
            "services": [ROW_BY_ID[s][3] for s in ids],
            "agent_endpoints": [ROW_BY_ID[s][2] for s in ids],
            "n_agentified": len(ids), "coverage": len(ids) / N_SERVICES,
            **d, **raw, "n_runs": len(runs),
        }
        self.records[state] = rec
        print(f"   {rec['state']:<46} C={rec['coverage']:.2f} dL={d['dL']:.2f}% "
              f"dQA={d['dQA']:.3f}pp dF={d['dF']:.3f}pp", flush=True)
        return rec


def load_cache(path: Path) -> dict:
    cache: dict = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    cache[(rec["runtime"], rec["state"])] = rec["runs"]  # last record wins
    return cache


# ------------------------------------------------------------ dominance helpers
def feasible(rec: dict, args) -> bool:
    return rec["dF"] <= args.slo_pp if args.slo_inclusive else rec["dF"] < args.slo_pp


def dominates(b: dict, a: dict) -> bool:
    le = b["dL"] <= a["dL"] and b["dQA"] <= a["dQA"] and b["coverage"] >= a["coverage"]
    lt = b["dL"] < a["dL"] or b["dQA"] < a["dQA"] or b["coverage"] > a["coverage"]
    return le and lt


def pareto_front(items: list[dict]) -> list[dict]:
    return [a for i, a in enumerate(items)
            if not any(dominates(b, a) for j, b in enumerate(items) if j != i)]


def front_ranks(items: list[dict]) -> list[int]:
    """Non-dominated sorting rank within the set (1 = non-dominated within the set)."""
    ranks, remaining, k = {}, list(range(len(items))), 1
    while remaining:
        cur = [i for i in remaining
               if not any(dominates(items[j], items[i]) for j in remaining if j != i)]
        for i in cur:
            ranks[i] = k
        remaining = [i for i in remaining if i not in ranks]
        k += 1
    return [ranks[i] for i in range(len(items))]


def slim(rec: dict) -> dict:
    keys = ("state", "service_ids", "services", "n_agentified", "coverage", "dL", "dQA", "dF",
            "p95_latency", "qa_inconsistency_rate", "failure_rate", "n_runs", "front_rank_within_direct")
    return {k: rec[k] for k in keys if k in rec}


# ---------------------------------------------------------------------- NSGA-III
def run_nsga3(ev: Evaluator, args) -> tuple[list[dict], dict]:
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.core.problem import Problem
    from pymoo.core.repair import Repair
    from pymoo.operators.crossover.pntx import TwoPointCrossover
    from pymoo.operators.mutation.bitflip import BitflipMutation
    from pymoo.operators.sampling.rnd import BinaryRandomSampling
    from pymoo.optimize import minimize
    from pymoo.util.ref_dirs import get_reference_directions

    searched: dict[frozenset, dict] = {}
    slack = 0.0 if args.slo_inclusive else 1e-9

    class HybridArchitectureProblem(Problem):
        def __init__(self):
            super().__init__(n_var=N_SERVICES, n_obj=3, n_ieq_constr=1, xl=0, xu=1, vtype=bool)

        def _evaluate(self, X, out, *a, **k):
            F, G = [], []
            for row in X:
                state = frozenset(SERVICE_IDS[i] for i, b in enumerate(row) if b)
                if not state:  # excluded by the repair operator; defensive only
                    F.append([0.0, 0.0, 0.0]); G.append([1.0]); continue
                rec = ev.record(state)
                searched[state] = rec
                F.append([rec["dL"], rec["dQA"], -rec["coverage"]])
                G.append([rec["dF"] - args.slo_pp + slack])
            out["F"] = np.array(F, dtype=float)
            out["G"] = np.array(G, dtype=float)

    class NonEmptyRepair(Repair):
        def __init__(self, seed):
            super().__init__()
            self.rng = np.random.default_rng(seed)

        def _do(self, problem, X, **kwargs):
            X = np.array(X, dtype=bool, copy=True)
            for i in np.where(~X.any(axis=1))[0]:
                X[i, self.rng.integers(X.shape[1])] = True
            return X

    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=args.n_partitions)
    pop_size = args.pop_size or len(ref_dirs)
    algorithm = NSGA3(ref_dirs=ref_dirs, pop_size=pop_size, sampling=BinaryRandomSampling(),
                      crossover=TwoPointCrossover(), mutation=BitflipMutation(),
                      repair=NonEmptyRepair(args.seed), eliminate_duplicates=True)
    res = minimize(HybridArchitectureProblem(), algorithm, ("n_gen", args.n_gen),
                   seed=args.seed, verbose=False)

    feas = [r for r in searched.values() if feasible(r, args)]
    n_final_pop = None
    if args.direct_set == "final-population":
        # Feasible members of the final NSGA-III population (not filtered to the set's own
        # non-dominated front); front_rank_within_direct = 1 marks members non-dominated within the set.
        pop_states = []
        for x in res.pop.get("X"):
            st = frozenset(SERVICE_IDS[i] for i, b in enumerate(x) if b)
            if st in searched:
                pop_states.append(st)
        n_final_pop = len(pop_states)
        members = [searched[s] for s in dict.fromkeys(pop_states) if feasible(searched[s], args)]
    else:
        members = pareto_front(feas)
    members.sort(key=lambda r: (r["coverage"], r["dL"], r["dQA"]))
    ranks = front_ranks(members)
    front = [dict(r, front_rank_within_direct=k) for r, k in zip(members, ranks)]
    stats = {"algorithm": "NSGA-III", "n_ref_dirs": int(len(ref_dirs)), "pop_size": int(pop_size),
             "n_gen": args.n_gen, "seed": args.seed, "search_space_size": SEARCH_SPACE_SIZE,
             "n_unique_evaluated": len(searched),
             "fraction_of_space_evaluated": len(searched) / SEARCH_SPACE_SIZE,
             "n_feasible": len(feas), "direct_set": args.direct_set, "n_final_population": n_final_pop,
             "n_direct": len(front), "n_pareto": sum(1 for k in ranks if k == 1)}
    return front, stats


# ------------------------------------------------------------------------ figure
def rt_label(rt: dict) -> str:
    m = "S" if "3b" in rt["model"] else "L"
    t = "L" if float(rt["temperature"]) <= 0.0 else "H"
    u = "L" if int(rt["concurrency"]) <= 20 else "H"
    return f"$M_{m}$, $T_{t}$, $U_{u}$"


def make_figure(results: dict, png: Path, pdf: Path, ncols: int = 8) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    rids = list(results["runtimes"].keys())
    if not rids:
        print("⚠️ No runtime results to plot.")
        return
    cmap = LinearSegmentedColormap.from_list("purples_trunc", plt.cm.Purples(np.linspace(0.18, 1.0, 256)))
    norm = Normalize(0.0, 1.0)
    ncols_eff = min(ncols, len(rids))
    nrows = math.ceil(len(rids) / ncols_eff)
    fig, axes = plt.subplots(nrows, ncols_eff, figsize=(max(2.45 * ncols_eff + 1.3, 11.5), 2.7 * nrows + 1.5),
                             squeeze=False, layout="constrained")
    flat = axes.ravel()
    for ax, rid in zip(flat, rids):
        entry = results["runtimes"][rid]
        direct = entry["pareto_set"]
        if direct:
            ax.scatter([r["dQA"] for r in direct], [r["dL"] for r in direct], c=[r["coverage"] for r in direct],
                       cmap=cmap, norm=norm, s=40, marker="o", edgecolors="#4a3a78", linewidths=0.4, zorder=3)
            xs, ys = [r["dQA"] for r in direct], [r["dL"] for r in direct]
            px = max(0.08 * (max(xs) - min(xs)), 0.15)
            py = max(0.08 * (max(ys) - min(ys)), 1.0)
            ax.set_xlim(min(xs) - px, max(xs) + px)
            ax.set_ylim(min(ys) - py, max(ys) + py)
        ax.set_title(f"{rt_label(entry['runtime'])}\nB3", fontsize=8)
        ax.set_xlabel("QA deviation (pp)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25, linewidth=0.4)
        ax.text(0.98, 0.02, f"|direct|={len(direct)}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=5.5, color="gray")
    for ax in flat[len(rids):]:
        ax.set_visible(False)
    for r in range(nrows):
        axes[r, 0].set_ylabel("Latency inflation (%)", fontsize=7)
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=cmap(0.6), markeredgecolor="#4a3a78",
                      markersize=5.5, label="Direct search-based optimization (NSGA-III)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=1, fontsize=7, frameon=False)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=flat.tolist(), location="right",
                      fraction=0.012, pad=0.01)
    cb.set_label("Agentification coverage", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.supxlabel(r"Runtime setting: $M_S$ = Small Model (3B), $M_L$ = Large Model (8B), "
                  r"$T_L$ = Low Temperature, $T_H$ = High Temperature, "
                  r"$U_L$ = Low Concurrency, $U_H$ = High Concurrency", fontsize=7)
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"Figure written: {png}, {pdf}", flush=True)


# -------------------------------------------------------------------------- main
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not serializable: {type(o)}")


def run(args: argparse.Namespace) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "direct_nsga3_B3_architectures.json"
    png, pdf = out / "fig5b_B3_direct_nsga3.png", out / "fig5b_B3_direct_nsga3.pdf"

    if args.plot_only:
        make_figure(json.loads(json_path.read_text(encoding="utf-8")), png, pdf, args.fig_cols)
        return
    if not args.runner_module:
        sys.exit("--runner-module is required: give the module of your B3 experiment runner.")

    try:
        import pymoo
        pymoo_version = pymoo.__version__
    except ImportError:
        sys.exit("pymoo is required: pip install pymoo matplotlib numpy")

    runtime_list = RUNTIMES
    if args.runtime_ids:
        wanted = set(args.runtime_ids.split(","))
        unknown = wanted - {r["runtime"] for r in RUNTIMES}
        if unknown:
            raise ValueError(f"Unknown runtime IDs: {sorted(unknown)}")
        runtime_list = [r for r in RUNTIMES if r["runtime"] in wanted]

    cache_path = out / "evaluations.jsonl"
    if args.fresh and cache_path.exists():
        cache_path.unlink()
    cache = load_cache(cache_path)
    if cache:
        print(f"Resuming from {len(cache)} cached architecture measurements in {cache_path}", flush=True)

    results: dict[str, Any] = {}
    if json_path.exists() and not args.fresh:
        results = json.loads(json_path.read_text(encoding="utf-8"))  # keep runtimes finished earlier
    results["meta"] = {
        "benchmark": "B3 (Social Network)", "algorithm": "NSGA-III", "pymoo_version": pymoo_version,
        "direct_set_definition": (
            "feasible members of the final NSGA-III population; front_rank_within_direct = 1 marks members "
            "non-dominated within the set" if args.direct_set == "final-population" else
            "non-dominated feasible architectures among everything evaluated"),
        "objectives": ["dL_p95 (%) [min]", "dQA (pp) [min]", "agentification coverage C_Ag [max]"],
        "constraint": {"dF_pp": args.slo_pp, "operator": "<=" if args.slo_inclusive else "<"},
        "n_services": N_SERVICES, "search_space_size": SEARCH_SPACE_SIZE,
        "services": [{"id": r[0], "name": r[3], "service": r[1], "agent": r[2]} for r in SERVICE_ROWS],
        "runs_per_architecture": args.runs_per_state, "rate_scale": args.rate_scale,
        "requests_per_experiment_assumed": REQUESTS_PER_EXPERIMENT, "generated_unix": time.time(),
    }
    results.setdefault("runtimes", {})

    cache_file = cache_path.open("a", encoding="utf-8")
    try:
        for runtime in runtime_list:
            rid = runtime["runtime"]
            print("\n" + "=" * 88 + f"\nRUNTIME {rid}: {runtime}\n" + "=" * 88, flush=True)
            ev = Evaluator(runtime, args, cache, cache_file)
            baseline = ev.measure_baseline()
            front, stats = run_nsga3(ev, args)
            print(f"{rid}: {stats['n_unique_evaluated']} unique architectures evaluated "
                  f"({stats['fraction_of_space_evaluated']:.0%} of {SEARCH_SPACE_SIZE}), "
                  f"{stats['n_feasible']} feasible; direct set ({stats['direct_set']}): "
                  f"{stats['n_direct']} architectures, {stats['n_pareto']} non-dominated within it", flush=True)
            results["runtimes"][rid] = {"runtime": runtime, "baseline": baseline, "search": stats,
                                        "pareto_set": [slim(r) for r in front]}
            order = [r["runtime"] for r in RUNTIMES if r["runtime"] in results["runtimes"]]
            results["runtimes"] = {k: results["runtimes"][k] for k in order}
            json_path.write_text(json.dumps(results, indent=2, default=_json_default), encoding="utf-8")
            try:
                last = ev.deployed if ev.deployed is not None else frozenset()
                shutdown(*config_for_state(last), runtime, args.shutdown_script)
            except Exception as exc:
                print(f"⚠️ Runtime cleanup failed: {exc}", flush=True)
    finally:
        cache_file.close()

    print(f"\nArchitectures JSON: {json_path}", flush=True)
    make_figure(results, png, pdf, args.fig_cols)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="direct_nsga3_b3_results")
    p.add_argument("--runtime-ids", default="", help="Optional subset: C1,C2,...,C8")
    p.add_argument("--n-partitions", type=int, default=6,
                   help="Das-Dennis divisions for 3 objectives (6 -> 28 reference directions)")
    p.add_argument("--pop-size", type=int, default=None,
                   help="Population size (default: number of reference directions)")
    p.add_argument("--n-gen", type=int, default=20, help="NSGA-III generations")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--direct-set", choices=("nondominated", "final-population"), default="nondominated",
                   help="What counts as the direct (approximated Pareto) set. nondominated (default): the "
                        "non-dominated feasible architectures among everything evaluated. final-population: "
                        "the feasible members of the final NSGA-III population (about --pop-size "
                        "architectures; includes members dominated within the set, flagged by "
                        "front_rank_within_direct > 1)")
    p.add_argument("--runs-per-state", type=int, default=1,
                   help="Independent 5000-request runs per architecture (paper uses R=30)")
    p.add_argument("--slo-pp", type=float, default=2.0, help="Failure-rate SLO eps_SLO in pp")
    p.add_argument("--slo-inclusive", action="store_true",
                   help="Accept dF <= eps_SLO (default: strict dF < eps_SLO, as in Eq. 8)")
    p.add_argument("--rate-scale", choices=("fraction", "percent"), default="fraction",
                   help="Scale returned for QA/failure rates; default assumes 0..1 fractions")
    p.add_argument("--fresh", action="store_true",
                   help="Discard cached measurements and earlier results in --out-dir")
    p.add_argument("--plot-only", action="store_true",
                   help="Only redraw the figure from the existing JSON in --out-dir")
    p.add_argument("--fig-cols", type=int, default=8, help="Panels per row in the figure")
    p.add_argument("--deploy-script", default="./deploy-local.sh")
    p.add_argument("--shutdown-script", default="./shutdown-local.sh")
    p.add_argument("--runner-module", default=None,
                   help="Python module of the B3 experiment runner, invoked as "
                        "python3 -m <module>; required for live runs")
    p.add_argument("--experiment-cwd", default="../..")
    p.add_argument("--target", default="compose_post_service",
                   help="Target argument forwarded to the runner (orchestrator service, as for baseline runs; compose_post_service by default)")
    p.add_argument("--migration-order-label", default="Ranked",
                   help="Migration-order positional argument forwarded to the runner (unused by the search)")
    p.add_argument("--ranked-services-json", default=None,
                   help="Optional JSON file with the [[endpoint, score], ...] list the runner expects; "
                        "default is a zero-score placeholder in service order")
    p.add_argument("--timeout-seconds", type=int, default=7200)
    a = p.parse_args()
    if a.runs_per_state < 1 or a.n_gen < 1 or a.n_partitions < 1 or a.fig_cols < 1:
        p.error("--runs-per-state, --n-gen, --n-partitions and --fig-cols must be >= 1")
    return a


if __name__ == "__main__":
    run(parse_args())
