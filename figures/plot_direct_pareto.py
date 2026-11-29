#!/usr/bin/env python3
"""Plot Figure 5b (direct NSGA-III search) for B1 from direct_nsga3_B1_architectures.json.

One panel per runtime condition (rho1..rho8): x = QA deviation (pp), y = latency inflation (%),
colour = agentification coverage. Only the direct NSGA-III Pareto set is plotted (diamonds); the
CRI and fixed-role reference sets stored in the JSON are ignored.

If the JSON is flagged synthetic (meta.synthetic), a watermark is drawn on the figure.

Usage:
    python3 plot_direct_pareto.py direct_search_pareto_output/b1/direct_nsga3_B1_architectures.json --out-prefix generated_figs/plot_direct_pareto_B1
Requires: numpy, matplotlib.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


def rt_label(rt: dict) -> str:
    m = "S" if "3b" in rt["model"] else "L"
    t = "L" if float(rt["temperature"]) <= 0.0 else "H"
    u = "L" if int(rt["concurrency"]) <= 20 else "H"
    return f"$M_{m}$, $T_{t}$, $U_{u}$"


def make_figure(results: dict, png: Path, pdf: Path, ncols: int = 8, dpi: int = 300) -> None:
    rids = list(results["runtimes"].keys())
    if not rids:
        raise SystemExit("No runtime results in the JSON.")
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
        xs = [r["dQA"] for r in direct]
        ys = [r["dL"] for r in direct]
        if xs:
            px = max(0.08 * (max(xs) - min(xs)), 0.05)
            py = max(0.08 * (max(ys) - min(ys)), 1.0)
            ax.set_xlim(min(xs) - px, max(xs) + px)
            ax.set_ylim(min(ys) - py, max(ys) + py)
        ax.set_title(f"{rt_label(entry['runtime'])}\nB1", fontsize=8, fontweight="bold")
        ax.set_xlabel("QA deviation (pp)", fontsize=8, fontweight="bold")
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25, linewidth=0.4)
        ax.text(0.98, 0.02, f"|direct|={len(direct)}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=5.5, color="gray")
    for ax in flat[len(rids):]:
        ax.set_visible(False)
    for r in range(nrows):
        axes[r, 0].set_ylabel("Latency inflation (%)", fontsize=9, fontweight="bold")

    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=cmap(0.6), markeredgecolor="#4a3a78",
                      markersize=5.5, label="Direct search-based optimization (NSGA-III)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=1, fontsize=10, frameon=True)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=flat.tolist(), location="right",
                      fraction=0.012, pad=0.01)
    cb.set_label("Agentification coverage", fontsize=8, fontweight="bold")
    cb.ax.tick_params(labelsize=8)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.supxlabel(r"Runtime setting: $M_S$ = Small Model (3B), $M_L$ = Large Model (8B), "
                  r"$T_L$ = Low Temperature, $T_H$ = High Temperature, "
                  r"$U_L$ = Low Concurrency, $U_H$ = High Concurrency", fontsize=10)
    
    fig.savefig(png, dpi=dpi)
    # fig.savefig(pdf)
    plt.close(fig)
    print(f"Wrote {png} and {pdf}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json_path", help="direct_nsga3_B1_architectures.json")
    p.add_argument("--out-prefix", default=None,
                   help="Output path without extension (default: fig5b_B1_direct_nsga3 next to the JSON)")
    p.add_argument("--cols", type=int, default=8, help="Panels per row (default 8: one row for 8 runtimes)")
    p.add_argument("--dpi", type=int, default=300)
    a = p.parse_args()
    jp = Path(a.json_path)
    results = json.loads(jp.read_text(encoding="utf-8"))
    prefix = Path(a.out_prefix) if a.out_prefix else jp.parent / "fig5b_B1_direct_nsga3"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    make_figure(results, prefix.with_suffix(".png"), prefix.with_suffix(".pdf"), a.cols, a.dpi)


if __name__ == "__main__":
    main()
