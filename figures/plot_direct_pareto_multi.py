#!/usr/bin/env python3
"""Plot Figure 5b (direct NSGA-III search) for B1, B2 and B3 in one figure: 3 rows x 8 columns.

Row 1 = B1, row 2 = B2, row 3 = B3 (one direct_nsga3_B*_architectures.json each). One column per
runtime condition (rho1..rho8 = C1..C8). Each panel: x = QA deviation (pp), y = latency inflation (%),
colour = agentification coverage (shared colour bar). Only the direct NSGA-III set
(`runtimes[*].pareto_set`) is plotted. Any number of JSON files can be given; each becomes one row, in the
order given (rows are labelled from meta.benchmark).

Usage:
    python3 plot_direct_pareto_multi.py \
        ../deploy_orchestration/google_ms/direct_optimization_results/direct_nsga3_B1_architectures.json \
        ../deploy_orchestration/retailben/direct_optimization_results/direct_nsga3_B2_architectures.json \
        ../deploy_orchestration/dsb_social/direct_optimization_results/direct_nsga3_B3_architectures.json \
        --out-prefix generated_figs --dpi 300

Requires: numpy, matplotlib.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

NCOLS = 8


def rt_label(rt: dict) -> str:
    m = "S" if "3b" in rt["model"] else "L"
    t = "L" if float(rt["temperature"]) <= 0.0 else "H"
    u = "L" if int(rt["concurrency"]) <= 20 else "H"
    return f"$M_{m}$, $T_{t}$, $U_{u}$"


def load(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if "runtimes" not in d or not d["runtimes"]:
        raise SystemExit(f"{path}: no 'runtimes' results found.")
    return d


def bench_tag(results: dict, fallback: str) -> str:
    b = str(results.get("meta", {}).get("benchmark", fallback))
    return b.split()[0]


def make_figure(datasets: list[tuple[str, dict]], out_prefix: Path, dpi: int, save_pdf: bool) -> None:
    cmap = LinearSegmentedColormap.from_list("purples_trunc", plt.cm.Purples(np.linspace(0.18, 1.0, 256)))
    norm = Normalize(0.0, 1.0)
    nrows = len(datasets)
    fig, axes = plt.subplots(nrows, NCOLS, figsize=(2.45 * NCOLS + 1.3, 2.75 * nrows + 1.5),
                             squeeze=False, layout="constrained")

    for r, (tag, results) in enumerate(datasets):
        rids = list(results["runtimes"].keys())[:NCOLS]
        for c in range(NCOLS):
            ax = axes[r, c]
            if c >= len(rids):
                ax.set_visible(False)
                continue
            entry = results["runtimes"][rids[c]]
            direct = entry["pareto_set"]
            xs = [m["dQA"] for m in direct]
            ys = [m["dL"] for m in direct]
            if direct:
                ax.scatter(xs, ys, c=[m["coverage"] for m in direct], cmap=cmap, norm=norm, s=40,
                           marker="o", edgecolors="#4a3a78", linewidths=0.4, zorder=3)
                px = max(0.08 * (max(xs) - min(xs)), 0.05)
                py = max(0.08 * (max(ys) - min(ys)), 1.0)
                ax.set_xlim(min(xs) - px, max(xs) + px)
                ax.set_ylim(min(ys) - py, max(ys) + py)
            ax.set_title(rt_label(entry["runtime"]) if r == 0 else "", fontsize=9, fontweight="bold")
            ax.set_xlabel("QA deviation (pp)", fontsize=8, fontweight="bold")
            ax.tick_params(labelsize=6)
            ax.grid(alpha=0.25, linewidth=0.4)
            ax.text(0.98, 0.02, f"|direct|={len(direct)}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=5.5, color="gray")
        axes[r, 0].set_ylabel(f"{tag}\nLatency inflation (%)", fontsize=9, fontweight="bold")

    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=cmap(0.6), markeredgecolor="#4a3a78",
                      markersize=5.5, label="Direct search-based optimization (NSGA-III)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=1, fontsize=10, frameon=True)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes.ravel().tolist(), location="right",
                      fraction=0.012, pad=0.01)
    cb.set_label("Agentification coverage", fontsize=8, fontweight="bold")
    cb.ax.tick_params(labelsize=8)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.supxlabel(r"Runtime setting: $M_S$ = Small Model (3B), $M_L$ = Large Model (8B), "
                  r"$T_L$ = Low Temperature, $T_H$ = High Temperature, "
                  r"$U_L$ = Low Concurrency, $U_H$ = High Concurrency", fontsize=10)

    png = out_prefix.with_suffix(".png")
    fig.savefig(png, dpi=dpi)
    written = [str(png)]
    if save_pdf:
        pdf = out_prefix.with_suffix(".pdf")
        fig.savefig(pdf)
        written.append(str(pdf))
    plt.close(fig)
    print("Wrote " + " and ".join(written))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json_paths", nargs="+",
                   help="direct_nsga3_B*_architectures.json files, one row each (e.g. B1 B2 B3, in that order)")
    p.add_argument("--out-prefix", default=None,
                   help="Output path without extension (default: fig5b_direct_nsga3_all next to the first JSON)")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--pdf", action="store_true", help="Also write a PDF")
    a = p.parse_args()

    datasets = []
    for i, path in enumerate(a.json_paths, start=1):
        res = load(path)
        datasets.append((bench_tag(res, f"B{i}"), res))

    prefix = Path(a.out_prefix) if a.out_prefix else Path(a.json_paths[0]).parent / "fig5b_direct_nsga3_all"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    make_figure(datasets, prefix, a.dpi, a.pdf)


if __name__ == "__main__":
    main()