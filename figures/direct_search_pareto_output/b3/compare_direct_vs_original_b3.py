#!/usr/bin/env python3
"""Compare the original Pareto set P_Pareto with the direct NSGA-III approximated Pareto set (B1).

Inputs
  original : pareto_fronts.json  (groups[] with benchmark, runtime_condition such as "$M_S,T_L,U_L$",
             pareto_set[] of {candidate_uid, strategy, qa_deviation, latency_degradation,
             agentification_coverage}); the original set contains the CRI and fixed-role endpoints.
  direct   : direct_nsga3_B1_architectures.json written by run_nsga3_direct_b1.py
             (runtimes{C1..C8}.pareto_set[] with dL, dQA, coverage).

The original file stores objective values only (no service sets), so an architecture shared by both sets
cannot be recognised by its services. A direct-search point is therefore said to OVERLAP a reference point
when they have the same agentification coverage and their latency and QA values differ by at most
--tol-latency (% points, default 1.0) and --tol-qa (pp, default 0.1), the delta margins of the paper's
lexicographic selection. Matching is one-to-one (closest pairs first). Use --tol-latency 0 --tol-qa 0 for
exact objective equality. Original and direct runs are separate measurements, so exact equality is
unlikely on real data.

Per runtime (rho1..rho8) it reports, with objectives (dL min, dQA min, coverage max) and strict dominance
(no worse in all three, strictly better in one; identical vectors do not dominate):
  N_overlap          direct points matching an original Pareto member (Eq. 30)
  N_nondominated     direct points not dominated by the original set; overlapping points count as
                     non-dominated (they are the same point up to tolerance)           (Eq. 30)
  N_dominated        direct points dominated by an original member                     (Eq. 30)
  N_new_nondominated non-dominated direct points that do not overlap an original member
  ref_dominated_by_direct, ref_matched, ref_unmatched_nondominated   (what direct search does to P_Pareto)
  union front        Pareto front of P_Pareto U P_direct: size and how many members come from each
  hypervolume        HV of each set and of the union on min-max normalised objectives (reference point
                     1 + --hv-ref-offset), plus the relative gain of the union over the original set
  alignment          d_Pareto (Eq. 27-29, normalised Euclidean distance to the nearest original member)
                     of the direct points: mean/median/max; and the reverse (original -> direct) mean
Normalisation (min-max) is taken over the union of both sets within each runtime. The original set is
assumed to already satisfy the failure-rate SLO; the direct set satisfies it by construction.

Usage
  python3 compare_direct_vs_original_b3.py ../../pareto_output/pareto_fronts.json ../../../deploy_orchestration/dsb_social/direct_optimization_results/direct_nsga3_B3_architectures.json
  python3 compare_direct_vs_original_b3.py pareto_fronts.json direct.json --out-dir comparison \
          --tol-latency 1 --tol-qa 0.1
Outputs: comparison_metrics_B3.json (per-runtime metrics, per-point classification, totals) and
comparison_metrics_B3.csv (one row per runtime plus TOTAL). Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

COV_DECIMALS = 9
OBJ_KEYS = ("dL", "dQA", "cov")


# ----------------------------------------------------------------------------- loading
def norm_label(label: str) -> str:
    """'$M_S,T_L,U_L$' / '$M_{S}, T_{L}, U_{L}$' -> 'M_S,T_L,U_L'."""
    s = re.sub(r"[\$\{\}\\\s]", "", label)
    return s


def runtime_label(rt: dict) -> str:
    m = "S" if "3b" in rt["model"] else "L"
    t = "L" if float(rt["temperature"]) <= 0.0 else "H"
    u = "L" if int(rt["concurrency"]) <= 20 else "H"
    return f"M_{m},T_{t},U_{u}"


def _pt(uid, strategy, dL, dQA, cov, **extra) -> dict:
    return {"uid": uid, "strategy": strategy, "dL": float(dL), "dQA": float(dQA),
            "cov": round(float(cov), COV_DECIMALS), **extra}


def load_original(path: str, benchmark: str) -> dict[str, dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for g in data["groups"]:
        if g.get("benchmark") != benchmark:
            continue
        pts = [_pt(m.get("candidate_uid") or m.get("candidate_id"), m.get("strategy", ""),
                   m["latency_degradation"], m["qa_deviation"], m["agentification_coverage"])
               for m in g["pareto_set"]]
        out[norm_label(g["runtime_condition"])] = {"label": g["runtime_condition"], "points": pts,
                                                   "candidate_count": g.get("candidate_count")}
    return out


def load_direct(path: str) -> tuple[dict[str, dict], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for rid, entry in data["runtimes"].items():
        pts = [_pt(f"direct:{rid}:{a['state']}", "NSGAIII", a["dL"], a["dQA"], a["coverage"],
                   state=a["state"], services=a.get("services"), dF=a.get("dF"))
               for a in entry["pareto_set"]]
        out[norm_label(runtime_label(entry["runtime"]))] = {"runtime_id": rid, "runtime": entry["runtime"],
                                                            "points": pts}
    return out, data.get("meta", {})


# ----------------------------------------------------------------------------- geometry
def dominates(b: dict, a: dict) -> bool:
    """b dominates a: no worse in dL, dQA (min) and coverage (max), strictly better in at least one."""
    le = b["dL"] <= a["dL"] and b["dQA"] <= a["dQA"] and b["cov"] >= a["cov"]
    lt = b["dL"] < a["dL"] or b["dQA"] < a["dQA"] or b["cov"] > a["cov"]
    return le and lt


def pareto_front(items: list[dict]) -> list[dict]:
    return [a for i, a in enumerate(items)
            if not any(dominates(b, a) for j, b in enumerate(items) if j != i)]


def match_overlap(ref: list[dict], direct: list[dict], tol_l: float, tol_qa: float) -> dict[int, int]:
    """One-to-one matching direct index -> reference index (same coverage, within tolerances)."""
    cand = []
    for i, d in enumerate(direct):
        for j, r in enumerate(ref):
            if abs(d["cov"] - r["cov"]) > 10 ** -COV_DECIMALS:
                continue
            dl, dq = abs(d["dL"] - r["dL"]), abs(d["dQA"] - r["dQA"])
            if dl <= tol_l + 1e-12 and dq <= tol_qa + 1e-12:
                cand.append((dl + dq, i, j))
    cand.sort()
    used_i, used_j, match = set(), set(), {}
    for _, i, j in cand:
        if i not in used_i and j not in used_j:
            used_i.add(i); used_j.add(j); match[i] = j
    return match


def normaliser(points: list[dict]):
    lo = {k: min(p[k] for p in points) for k in OBJ_KEYS}
    hi = {k: max(p[k] for p in points) for k in OBJ_KEYS}

    def f(p: dict) -> tuple[float, float, float]:
        def n(k, v):
            rng = hi[k] - lo[k]
            return 0.0 if rng <= 0 else (v - lo[k]) / rng
        # minimisation form: dL, dQA, (1 - coverage)
        return (n("dL", p["dL"]), n("dQA", p["dQA"]), 1.0 - n("cov", p["cov"]))
    return f


def hv2d(points: list[tuple[float, float]], r: tuple[float, float]) -> float:
    pts = sorted(p for p in points if p[0] < r[0] and p[1] < r[1])
    area, best_y = 0.0, r[1]
    for k, (x, y) in enumerate(pts):
        if y < best_y:
            nx = pts[k + 1][0] if k + 1 < len(pts) else r[0]
            # sweep: rectangle from x to the next x at the running-min y
            best_y = y
        # handled below by the explicit staircase pass
    # explicit staircase
    area, prev_y = 0.0, r[1]
    stair = []
    for x, y in pts:
        if y < prev_y:
            stair.append((x, y)); prev_y = y
    for k, (x, y) in enumerate(stair):
        nx = stair[k + 1][0] if k + 1 < len(stair) else r[0]
        area += (nx - x) * (r[1] - y)
    return area


def hv3d(points: list[tuple[float, float, float]], r: tuple[float, float, float]) -> float:
    pts = [p for p in points if p[0] < r[0] and p[1] < r[1] and p[2] < r[2]]
    if not pts:
        return 0.0
    zs = sorted({p[2] for p in pts}) + [r[2]]
    vol = 0.0
    for k in range(len(zs) - 1):
        active = [(p[0], p[1]) for p in pts if p[2] <= zs[k]]
        vol += hv2d(active, (r[0], r[1])) * (zs[k + 1] - zs[k])
    return vol


def dist(a: tuple, b: tuple) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ----------------------------------------------------------------------------- metrics
def compare(ref: list[dict], direct: list[dict], tol_l: float, tol_qa: float, hv_off: float) -> dict:
    for i, r in enumerate(ref):
        r["_i"] = i
    match = match_overlap(ref, direct, tol_l, tol_qa)  # direct idx -> ref idx
    matched_ref = set(match.values())

    classes, dominated_by = [], {}
    for i, d in enumerate(direct):
        if i in match:
            classes.append("overlap")
            continue
        dom = [r["uid"] for r in ref if dominates(r, d)]
        classes.append("dominated" if dom else "new_nondominated")
        if dom:
            dominated_by[i] = dom
    n_overlap = len(match)
    n_dominated = classes.count("dominated")
    n_new = classes.count("new_nondominated")

    # What direct search does to the original set.
    ref_dominated = [r for j, r in enumerate(ref)
                     if j not in matched_ref and any(dominates(d, r) for d in direct)]
    ref_unmatched_nd = [r for j, r in enumerate(ref)
                        if j not in matched_ref and not any(dominates(d, r) for d in direct)]

    # Union front: original set + direct points that are not duplicates of an original member.
    pool = [dict(r, _src="original") for r in ref] + \
           [dict(d, _src="direct") for i, d in enumerate(direct) if i not in match]
    union = pareto_front(pool)
    n_from_ref = sum(1 for u in union if u["_src"] == "original")
    n_from_dir = sum(1 for u in union if u["_src"] == "direct")

    # Normalised objective space over everything seen in this runtime.
    allpts = ref + direct
    nz = normaliser(allpts)
    rpoint = (1.0 + hv_off,) * 3
    nref, ndir = [nz(p) for p in ref], [nz(p) for p in direct]
    nunion = [nz(u) for u in union]
    hv_ref, hv_dir, hv_union = hv3d(nref, rpoint), hv3d(ndir, rpoint), hv3d(nunion, rpoint)

    d_dir = [min(dist(nd, nr) for nr in nref) for nd in ndir]       # Eq. 27-29 (direct -> original)
    d_ref = [min(dist(nr, nd) for nd in ndir) for nr in nref]       # reverse (IGD-like)
    by_strat: dict[str, dict] = {}
    for j, r in enumerate(ref):
        s = by_strat.setdefault(r["strategy"], {"n": 0, "matched_by_direct": 0, "dominated_by_direct": 0})
        s["n"] += 1
        s["matched_by_direct"] += j in matched_ref
        s["dominated_by_direct"] += r in ref_dominated

    points = []
    for i, d in enumerate(direct):
        points.append({"state": d.get("state"), "services": d.get("services"), "coverage": d["cov"],
                       "dL": d["dL"], "dQA": d["dQA"], "dF": d.get("dF"), "class": classes[i],
                       "matched_original": ref[match[i]]["uid"] if i in match else None,
                       "dominated_by": dominated_by.get(i),
                       "alignment_distance": d_dir[i]})
    n_dir = len(direct)
    return {
        "n_original": len(ref), "n_direct": n_dir,
        "N_overlap": n_overlap,
        "N_nondominated": n_overlap + n_new,
        "N_dominated": n_dominated,
        "N_new_nondominated": n_new,
        "frac_direct_overlap": n_overlap / n_dir if n_dir else None,
        "frac_direct_dominated": n_dominated / n_dir if n_dir else None,
        "frac_direct_new_nondominated": n_new / n_dir if n_dir else None,
        "ref_matched": len(matched_ref),
        "ref_dominated_by_direct": len(ref_dominated),
        "ref_unmatched_nondominated": len(ref_unmatched_nd),
        "union_front_size": len(union),
        "union_from_original": n_from_ref, "union_from_direct_new": n_from_dir,
        "union_share_direct_new": n_from_dir / len(union) if union else None,
        "hv_original": hv_ref, "hv_direct": hv_dir, "hv_union": hv_union,
        "hv_gain_union_vs_original": (hv_union - hv_ref) / hv_ref if hv_ref > 0 else None,
        "hv_direct_over_original": hv_dir / hv_ref if hv_ref > 0 else None,
        "alignment_direct_mean": statistics.fmean(d_dir) if d_dir else None,
        "alignment_direct_median": statistics.median(d_dir) if d_dir else None,
        "alignment_direct_max": max(d_dir) if d_dir else None,
        "alignment_original_to_direct_mean": statistics.fmean(d_ref) if d_ref else None,
        "original_by_strategy": by_strat,
        "direct_points": points,
    }


CSV_COLS = ["runtime", "label", "n_original", "n_direct", "N_overlap", "N_nondominated", "N_dominated",
            "N_new_nondominated", "frac_direct_overlap", "frac_direct_dominated", "frac_direct_new_nondominated",
            "ref_matched", "ref_dominated_by_direct", "ref_unmatched_nondominated", "union_front_size",
            "union_from_original", "union_from_direct_new", "union_share_direct_new", "hv_original",
            "hv_direct", "hv_union", "hv_gain_union_vs_original", "hv_direct_over_original",
            "alignment_direct_mean", "alignment_direct_median", "alignment_direct_max",
            "alignment_original_to_direct_mean"]
SUM_COLS = ["n_original", "n_direct", "N_overlap", "N_nondominated", "N_dominated", "N_new_nondominated",
            "ref_matched", "ref_dominated_by_direct", "ref_unmatched_nondominated", "union_front_size",
            "union_from_original", "union_from_direct_new"]
MEAN_COLS = ["hv_original", "hv_direct", "hv_union", "hv_gain_union_vs_original", "hv_direct_over_original",
             "alignment_direct_mean", "alignment_direct_median", "alignment_direct_max",
             "alignment_original_to_direct_mean"]


def fmt(v) -> str:
    if v is None:
        return "-"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("original_json", help="pareto_fronts.json (original Pareto sets)")
    p.add_argument("direct_json", help="direct_nsga3_B2_architectures.json")
    p.add_argument("--benchmark", default="B3")
    p.add_argument("--out-dir", default=None, help="Default: next to the direct JSON")
    p.add_argument("--tol-latency", type=float, default=1.0, help="Overlap tolerance on dL, %% points (default 1.0)")
    p.add_argument("--tol-qa", type=float, default=0.1, help="Overlap tolerance on dQA, pp (default 0.1)")
    p.add_argument("--hv-ref-offset", type=float, default=0.1,
                   help="Hypervolume reference point = 1 + offset in normalised space (default 0.1)")
    a = p.parse_args()

    original = load_original(a.original_json, a.benchmark)
    direct, direct_meta = load_direct(a.direct_json)
    out_dir = Path(a.out_dir) if a.out_dir else Path(a.direct_json).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    synthetic = bool(direct_meta.get("synthetic"))
    if synthetic:
        print("⚠️  The direct-search JSON is flagged SYNTHETIC; these metrics are NOT experimental results.",
              file=sys.stderr)

    results: dict[str, dict] = {}
    for key, d in direct.items():
        if key not in original:
            print(f"⚠️  No original Pareto set for runtime {d['runtime_id']} ({key}); skipped.", file=sys.stderr)
            continue
        res = compare(original[key]["points"], d["points"], a.tol_latency, a.tol_qa, a.hv_ref_offset)
        res.update(runtime=d["runtime_id"], label=original[key]["label"], runtime_config=d["runtime"])
        results[d["runtime_id"]] = res
    for key, o in original.items():
        if key not in direct:
            print(f"⚠️  Original runtime {o['label']} has no NSGA-III result; skipped.", file=sys.stderr)
    if not results:
        sys.exit("No matching runtimes between the two files.")
    results = dict(sorted(results.items()))

    rows = [{c: r.get(c) for c in CSV_COLS} for r in results.values()]
    total = {"runtime": "TOTAL", "label": "sum (counts) / mean (HV, distances)"}
    for c in SUM_COLS:
        total[c] = sum(r[c] for r in results.values())
    for c in MEAN_COLS:
        vals = [r[c] for r in results.values() if r[c] is not None]
        total[c] = statistics.fmean(vals) if vals else None
    nd = total["n_direct"]
    total["frac_direct_overlap"] = total["N_overlap"] / nd if nd else None
    total["frac_direct_dominated"] = total["N_dominated"] / nd if nd else None
    total["frac_direct_new_nondominated"] = total["N_new_nondominated"] / nd if nd else None
    total["union_share_direct_new"] = (total["union_from_direct_new"] / total["union_front_size"]
                                       if total["union_front_size"] else None)
    rows.append({c: total.get(c) for c in CSV_COLS})

    meta = {"benchmark": a.benchmark, "original_json": a.original_json, "direct_json": a.direct_json,
            "tol_latency_pct": a.tol_latency, "tol_qa_pp": a.tol_qa, "hv_ref_offset": a.hv_ref_offset,
            "overlap_definition": "same coverage and |dL diff| <= tol_latency and |dQA diff| <= tol_qa, "
                                  "one-to-one nearest-first matching",
            "normalisation": "min-max over the union of both sets within each runtime",
            "synthetic_inputs": synthetic}
    if synthetic:
        meta["notice"] = "SYNTHETIC DATA - NOT MEASURED (direct-search input is flagged synthetic)."
    stem = f"comparison_metrics_{a.benchmark}"
    (out_dir / f"{stem}.json").write_text(
        json.dumps({"meta": meta, "runtimes": results, "total": total}, indent=2), encoding="utf-8")
    with (out_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)

    cols = ["runtime", "n_original", "n_direct", "N_overlap", "N_nondominated", "N_dominated",
            "N_new_nondominated", "ref_dominated_by_direct", "union_front_size", "hv_gain_union_vs_original",
            "alignment_direct_mean"]
    print("  ".join(f"{c[:14]:>14}" for c in cols))
    for r in rows:
        print("  ".join(f"{fmt(r.get(c)):>14}" for c in cols))
    print(f"\nWrote {out_dir / (stem + '.json')} and {out_dir / (stem + '.csv')}")


if __name__ == "__main__":
    main()
